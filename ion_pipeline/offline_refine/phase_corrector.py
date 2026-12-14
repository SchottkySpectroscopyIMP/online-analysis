#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
offline_refine/phase_corrector.py
基于零均值共模磁场相位曲线 Ψ(t) 的全离子时域相位反补偿、
高分辨相干频谱重提取、多离子解叠检验、残余非共模慢漂质量评估，
以及修正前/后同网格局部 STFT 线性谱导出模块。
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, spectrogram

from offline_refine.field_tracker import (
    FieldTrackConfig,
    FieldTrackResult,
    _extract_single_peak_fine_series,
    build_common_mode_psi,
    compute_nearest_neighbor_gaps,
    demodulate_and_decimate_zero_phase,
)


@dataclass
class PhaseCorrectConfig:
    multion_sigma_thresh_hz: float = 140.0
    single_span_hz: float = 2000.0
    multion_min_span_hz: float = 3000.0
    subpeak_smooth_hz: float = 4.0
    subpeak_min_dist_hz: float = 25.0
    subpeak_min_snr: float = 8.0
    stft_win_ms: float = 50.0
    stft_overlap_ratio: float = 0.75
    plot_zoom_hz: float = 0.0
    # 残余非共模慢漂/跃变质量指标参数
    res_smooth_ms: float = 50.0
    anomaly_rms_hz: float = 10.0     # 单离子去晃动后 50ms 平滑残差 RMS >= 10 Hz 标为异常漂移
    anomaly_ptp_hz: float = 35.0     # 或平滑残差峰峰值 >= 35 Hz 标为异常漂移
    compute_raw_comparison: bool = True  # 全域批处理开启 --fast 时置 False；但只要在 keep_spectra_indices 中仍强制计算 raw


@dataclass
class RefinedPeakResult:
    index: int
    valid: int
    orig_pos: float
    orig_sigma: float
    orig_err_pos: float
    corr_pos: float
    corr_sigma: float
    corr_err_pos: float
    raw_peak_snr: float
    corr_peak_snr: float
    snr_gain: float
    is_ref: bool
    is_multion: bool
    exist_state: int
    exist_time: float
    res_slow_rms_hz: float = np.nan
    res_slow_ptp_hz: float = np.nan
    is_anomalous_drift: bool = False
    sub_peaks_hz: List[float] = field(default_factory=list)
    # 局部相干谱与 STFT 缓存（仅对 keep_spectra_indices 填充）
    f_rel_hz: Optional[np.ndarray] = None
    psd_raw_coh: Optional[np.ndarray] = None
    psd_corr_coh: Optional[np.ndarray] = None
    stft_t: Optional[np.ndarray] = None
    stft_f_hz: Optional[np.ndarray] = None
    stft_raw_psd: Optional[np.ndarray] = None    # (F_sub, T) 线性功率谱
    stft_corr_psd: Optional[np.ndarray] = None   # (F_sub, T) 线性功率谱
    stft_raw_db: Optional[np.ndarray] = None     # (F_sub, T) dB，供诊断绘图使用
    stft_corr_db: Optional[np.ndarray] = None    # (F_sub, T) dB，供诊断绘图使用


def _gaussian_model(x: np.ndarray, amp: float, mu: float, sigma: float, bg: float) -> np.ndarray:
    return bg + amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _coherent_psd(z: np.ndarray, fs_bb: float) -> Tuple[np.ndarray, np.ndarray]:
    n = len(z)
    if n < 16:
        return np.array([0.0]), np.array([0.0])
    win = np.hanning(n)
    spec = np.fft.fftshift(np.fft.fft(z * win, n=n))
    psd = (np.abs(spec) ** 2) / (fs_bb * float(np.sum(win ** 2)))
    f_rel = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / fs_bb))
    return f_rel, psd


def _fit_or_moment_peak(
    f_rel: np.ndarray,
    psd: np.ndarray,
    fit_half_window_hz: float,
    is_multion: bool,
) -> Tuple[float, float, float, float]:
    df = float(f_rel[1] - f_rel[0]) if len(f_rel) > 1 else 1.0
    smooth_bins = max(1.0, 2.0 / max(df, 1e-6))
    psd_sm = gaussian_filter1d(psd, sigma=smooth_bins)

    in_win = np.abs(f_rel) <= fit_half_window_hz
    bg_mask = ~in_win & (np.abs(f_rel) <= 0.45 * (f_rel[-1] - f_rel[0]))
    bg_vals = psd[bg_mask] if np.sum(bg_mask) >= 20 else psd
    bg_med = float(np.median(bg_vals))
    bg_std = max(float(np.median(np.abs(bg_vals - bg_med))) * 1.4826, 1e-30)

    win_idx = np.where(in_win)[0]
    if len(win_idx) < 5:
        return 0.0, np.nan, np.nan, 0.0

    pk_local = int(np.argmax(psd_sm[win_idx]))
    pk_idx = int(win_idx[pk_local])
    mu_init = float(f_rel[pk_idx])
    peak_snr = float((psd_sm[pk_idx] - bg_med) / bg_std)

    sub_f = f_rel[win_idx]
    sub_net = np.maximum(psd[win_idx] - (bg_med + 3.0 * bg_std), 0.0)
    if float(np.sum(sub_net)) <= 1e-30:
        near_fb = np.abs(sub_f - mu_init) <= min(150.0, fit_half_window_hz)
        sub_f_m = sub_f[near_fb]
        sub_net_m = np.maximum(psd[win_idx][near_fb] - bg_med, 0.0)
    elif not is_multion:
        near = np.abs(sub_f - mu_init) <= min(200.0, fit_half_window_hz)
        sub_f_m = sub_f[near]
        sub_net_m = sub_net[near]
    else:
        sub_f_m = sub_f
        sub_net_m = sub_net

    w_sum = float(np.sum(sub_net_m))
    if w_sum <= 1e-30:
        return mu_init, np.nan, np.nan, peak_snr

    mu_mom = float(np.sum(sub_f_m * sub_net_m) / w_sum)
    var_mom = float(np.sum(((sub_f_m - mu_mom) ** 2) * sub_net_m) / w_sum)
    sig_mom = float(np.sqrt(max(var_mom, df ** 2)))
    n_eff = max((w_sum ** 2) / max(float(np.sum(sub_net_m ** 2)), 1e-30), 1.0)
    err_mom = float(sig_mom / np.sqrt(n_eff))

    if is_multion or peak_snr < 5.0:
        return mu_mom, sig_mom, err_mom, peak_snr

    fit_half = max(min(4.0 * sig_mom, fit_half_window_hz), 30.0)
    f_mask = np.abs(f_rel - mu_init) <= fit_half
    xf = f_rel[f_mask]
    yf = psd[f_mask]
    if len(xf) < 7:
        return mu_mom, sig_mom, err_mom, peak_snr

    p0 = [max(float(np.max(yf) - bg_med), 1e-30), mu_init, np.clip(sig_mom, 1.0, 150.0), bg_med]
    bounds = (
        [0.0, mu_init - fit_half, max(0.3 * df, 0.2), 0.0],
        [np.inf, mu_init + fit_half, 300.0, np.inf],
    )
    try:
        popt, pcov = curve_fit(_gaussian_model, xf, yf, p0=p0, bounds=bounds, maxfev=4000)
        err_mu = float(np.sqrt(pcov[1, 1])) if np.isfinite(pcov[1, 1]) and pcov[1, 1] > 0 else err_mom
        if np.isfinite(popt[1]) and np.isfinite(popt[2]) and err_mu < fit_half:
            return float(popt[1]), float(popt[2]), err_mu, peak_snr
    except Exception:
        pass

    return mu_mom, sig_mom, err_mom, peak_snr


def _detect_resolved_subpeaks(
    f_rel: np.ndarray,
    psd: np.ndarray,
    f0: float,
    half_win_hz: float,
    cfg: PhaseCorrectConfig,
) -> List[float]:
    df = float(f_rel[1] - f_rel[0]) if len(f_rel) > 1 else 1.0
    sm_bins = max(1.0, cfg.subpeak_smooth_hz / max(df, 1e-6))
    psd_sm = gaussian_filter1d(psd, sigma=sm_bins)

    in_win = np.abs(f_rel) <= half_win_hz
    bg_mask = ~in_win & (np.abs(f_rel) <= 0.45 * (f_rel[-1] - f_rel[0]))
    bg_vals = psd_sm[bg_mask] if np.sum(bg_mask) >= 20 else psd_sm
    bg_med = float(np.median(bg_vals))
    bg_std = max(float(np.median(np.abs(bg_vals - bg_med))) * 1.4826, 1e-30)

    win_idx = np.where(in_win)[0]
    if len(win_idx) < 10:
        return []

    snr_curve = (psd_sm[win_idx] - bg_med) / bg_std
    min_dist = max(2, int(round(cfg.subpeak_min_dist_hz / max(df, 1e-6))))
    pks, _ = find_peaks(
        snr_curve,
        height=cfg.subpeak_min_snr,
        prominence=max(4.0, 0.5 * cfg.subpeak_min_snr),
        distance=min_dist,
    )
    return [float(f0 + f_rel[win_idx[k]]) for k in pks]


def _compute_residual_slow_drift(
    z_corr_active: np.ndarray,
    fs_bb: float,
    search_radius_hz: float,
    smooth_ms: float = 50.0,
) -> Tuple[float, float]:
    """利用去晃动后的活跃段基带波形评估单离子残余非共模慢漂强度 (rms_hz, ptp_hz)。"""
    ft_cfg = FieldTrackConfig()
    _, df_res, _ = _extract_single_peak_fine_series(
        z_corr_active, fs_bb, search_radius_hz=max(50.0, search_radius_hz), cfg=ft_cfg
    )
    valid = np.isfinite(df_res)
    win_pts = max(3, int(round(smooth_ms / ft_cfg.fine_hop_ms)))
    if int(np.sum(valid)) < max(15, win_pts):
        return np.nan, np.nan

    y = df_res - float(np.nanmedian(df_res[valid]))
    y_zero = np.where(valid, y, 0.0)
    w_mask = valid.astype(np.float64)
    num = uniform_filter1d(y_zero, size=win_pts, mode="nearest")
    den = uniform_filter1d(w_mask, size=win_pts, mode="nearest")
    ok = valid & (den > 0.5)
    if int(np.sum(ok)) < 10:
        return np.nan, np.nan

    sm = num[ok] / den[ok]
    return float(np.std(sm)), float(np.ptp(sm))


def _compute_local_stft(
    z: np.ndarray,
    fs_bb: float,
    cfg: PhaseCorrectConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回 (t_stft, f_stft, sxx_linear, sxx_db)，直接保留无损线性功率谱。"""
    nperseg = max(32, int(round(cfg.stft_win_ms * 1e-3 * fs_bb)))
    nperseg = min(nperseg, len(z))
    noverlap = int(round(nperseg * cfg.stft_overlap_ratio))
    nfft = max(512, 1 << int(np.ceil(np.log2(nperseg * 2))))
    f_stft, t_stft, sxx = spectrogram(
        z,
        fs=fs_bb,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        return_onesided=False,
        mode="psd",
    )
    f_stft = np.fft.fftshift(f_stft)
    sxx = np.fft.fftshift(sxx, axes=0)
    sxx_db = 10.0 * np.log10(np.maximum(sxx, 1e-30))
    return t_stft, f_stft, sxx, sxx_db


def _compute_local_stft_db(
    z: np.ndarray,
    fs_bb: float,
    cfg: PhaseCorrectConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """向后兼容包装器（供 diagnose_harmonics.py 等脚本调用）。"""
    t_stft, f_stft, _, sxx_db = _compute_local_stft(z, fs_bb, cfg)
    return t_stft, f_stft, sxx_db


def correct_injection_peaks(
    peaks: List[dict],
    iq_data: np.ndarray,
    fs: float,
    rf_center_freq: float,
    total_time: float,
    track_res: FieldTrackResult,
    cfg: Optional[PhaseCorrectConfig] = None,
    keep_spectra_indices: Optional[List[int]] = None,
    target_indices: Optional[List[int]] = None,
) -> List[RefinedPeakResult]:
    if cfg is None:
        cfg = PhaseCorrectConfig()

    keep_set = set(keep_spectra_indices) if keep_spectra_indices is not None else set()
    target_set = set(target_indices) if target_indices is not None else None
    ref_set = set(track_res.ref_indices)
    nn_gaps = compute_nearest_neighbor_gaps(peaks)

    psi_all = build_common_mode_psi(track_res.t_fine, track_res.delta_fine, len(iq_data), fs)

    results: List[RefinedPeakResult] = []
    for idx, p in enumerate(peaks):
        if target_set is not None and idx not in target_set:
            continue

        f0 = float(p["peak_pos"])
        orig_sig = float(p.get("sigma", 0.0))
        orig_err = float(p.get("err_pos", np.nan))
        valid = int(p.get("valid", 1))
        st = int(p.get("exist_state", 0))
        exist_t = float(p.get("exist_time", total_time))
        is_multi = orig_sig > cfg.multion_sigma_thresh_hz

        span_hz = max(3.0 * orig_sig + 1200.0, cfg.multion_min_span_hz) if is_multi else cfg.single_span_hz
        target_fs = max(2.5 * span_hz, 4000.0)
        bb_freq = f0 - rf_center_freq

        z_corr, fs_bb = demodulate_and_decimate_zero_phase(
            iq_data=iq_data,
            fs=fs,
            bb_freq_hz=bb_freq,
            rf_freq_hz=f0,
            psi_rad_per_hz=psi_all,
            target_fs_hz=target_fs,
        )

        # 只要需要导出 STFT .npz 或开启修正前对比，就强制计算同参数未修正基带波形 z_raw
        need_raw = cfg.compute_raw_comparison or (idx in keep_set)
        z_raw = None
        if need_raw:
            z_raw, _ = demodulate_and_decimate_zero_phase(
                iq_data=iq_data,
                fs=fs,
                bb_freq_hz=bb_freq,
                rf_freq_hz=f0,
                psi_rad_per_hz=None,
                target_fs_hz=target_fs,
            )

        n_bb = len(z_corr)
        i_start, i_end = 0, n_bb
        if st == 1 and 0.05 < exist_t < total_time - 0.02:
            i_end = min(n_bb, max(16, int(round(exist_t * fs_bb))))
        elif st == 2 and 0.05 < exist_t < total_time - 0.02:
            t_birth = max(0.0, total_time - exist_t)
            i_start = min(n_bb - 16, max(0, int(round(t_birth * fs_bb))))

        z_corr_act = z_corr[i_start:i_end]
        f_rel, psd_corr_c = _coherent_psd(z_corr_act, fs_bb)

        if is_multi:
            fit_win = max(2.5 * orig_sig + 400.0, 1000.0)
        else:
            fit_win = min(350.0, max(100.0, 0.42 * float(nn_gaps[idx])))

        mu_corr, sig_corr, err_corr, corr_snr = _fit_or_moment_peak(
            f_rel, psd_corr_c, fit_win, is_multion=is_multi
        )

        psd_raw_c = None
        raw_snr = np.nan
        snr_gain = np.nan
        if z_raw is not None:
            _, psd_raw_c = _coherent_psd(z_raw[i_start:i_end], fs_bb)
            _, _, _, raw_snr = _fit_or_moment_peak(f_rel, psd_raw_c, fit_win, is_multion=is_multi)
            snr_gain = float(corr_snr / max(raw_snr, 1e-6))

        sub_peaks = _detect_resolved_subpeaks(f_rel, psd_corr_c, f0, fit_win, cfg)

        res_rms, res_ptp = np.nan, np.nan
        is_anom = False
        if (not is_multi) and (valid == 1):
            res_rms, res_ptp = _compute_residual_slow_drift(
                z_corr_act,
                fs_bb,
                search_radius_hz=min(160.0, fit_win),
                smooth_ms=cfg.res_smooth_ms,
            )
            if (np.isfinite(res_rms) and res_rms >= cfg.anomaly_rms_hz) or (
                np.isfinite(res_ptp) and res_ptp >= cfg.anomaly_ptp_hz
            ):
                is_anom = True

        item = RefinedPeakResult(
            index=idx,
            valid=valid,
            orig_pos=f0,
            orig_sigma=orig_sig,
            orig_err_pos=orig_err,
            corr_pos=f0 + mu_corr,
            corr_sigma=sig_corr,
            corr_err_pos=err_corr,
            raw_peak_snr=raw_snr,
            corr_peak_snr=corr_snr,
            snr_gain=snr_gain,
            is_ref=(idx in ref_set),
            is_multion=is_multi,
            exist_state=st,
            exist_time=exist_t,
            res_slow_rms_hz=res_rms,
            res_slow_ptp_hz=res_ptp,
            is_anomalous_drift=is_anom,
            sub_peaks_hz=sub_peaks,
        )

        if idx in keep_set:
            plot_half = cfg.plot_zoom_hz if cfg.plot_zoom_hz > 0 else min(max(fit_win * 1.4, 900.0), 0.46 * fs_bb)
            plot_mask = np.abs(f_rel) <= plot_half
            item.f_rel_hz = f_rel[plot_mask]
            item.psd_corr_coh = psd_corr_c[plot_mask]
            if psd_raw_c is not None:
                item.psd_raw_coh = psd_raw_c[plot_mask]

            st_t, st_f, st_corr_lin, st_corr_db = _compute_local_stft(z_corr, fs_bb, cfg)
            st_mask = np.abs(st_f) <= plot_half
            item.stft_t = st_t
            item.stft_f_hz = st_f[st_mask]
            item.stft_corr_psd = st_corr_lin[st_mask, :].astype(np.float32)
            item.stft_corr_db = st_corr_db[st_mask, :]

            if z_raw is not None:
                _, _, st_raw_lin, st_raw_db = _compute_local_stft(z_raw, fs_bb, cfg)
                item.stft_raw_psd = st_raw_lin[st_mask, :].astype(np.float32)
                item.stft_raw_db = st_raw_db[st_mask, :]

        results.append(item)

    return results
