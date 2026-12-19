#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
offline_refine/field_tracker.py (v7 - Multi-ROI Rigid-Template XCorr + Closed-Loop Spectral Autofocus)
全自动通用共模磁场晃动追踪模块（零固定工频硬编码、零单注入手工调参）：
  Stage 1: 全谱 ROI 合并 + .npz 联合 δ-空间归一化互相关 + Viterbi 粗寻迹（剥离大尺度漂移）
  Stage 2: 统一 Multi-ROI 刚性模板互相关（10ms/2ms, detrend=False）+ 逐帧动态置信度加权 +
           两轮模板锐化 + 跨 ROI 一致性重加权 + Viterbi 全局精寻迹
  Stage 3: 闭环频谱自聚焦（Closed-Loop Autofocus）：自动从数据提取候选周期谱线，
           系统评估 (慢漂基底截止 × 前 m 条窄带纹波 × 纹波幅值补偿) 组合在基带 ROI 上的
           真实相干频谱锐度（Rényi-2 能量集中度），自动锁定全局最优通带并落盘审计记录。
"""

import inspect
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, resample_poly, spectrogram, welch


@dataclass
class FieldTrackConfig:
    # 1. 全谱 ROI 自动合并（近邻双峰与多离子宽簇共同构成刚性“频谱条形码”）
    roi_merge_gap_hz: float = 2500.0
    max_rois_coarse: int = 16
    max_rois_fine: int = 10
    roi_max_half_span_hz: float = 1800.0

    # 2. Stage 1: .npz 全局粗寻迹
    coarse_max_drift_hz: float = 1500.0
    coarse_slew_ref_hz_per_s: float = 8000.0
    coarse_smooth_weight: float = 0.025
    coarse_iters: int = 2

    # 3. Stage 2: .data 高时间分辨率 Multi-ROI 刚性模板互相关 + Viterbi 精寻迹
    fine_win_ms: float = 10.0               # 10 ms 窗（仅为 50 Hz 半周期，避免衰减快变纹波）
    fine_hop_ms: float = 2.0                # 2 ms 步长 (500 Hz 采样率)
    fine_fft_n: int = 2048                  # 兼容 phase_corrector 残差诊断接口
    fine_frame_snr_min: float = 4.5         # 兼容 phase_corrector 残差诊断接口
    fine_max_res_init_hz: float = 240.0
    fine_max_res_polish_hz: float = 140.0
    fine_grid_step_hz: float = 1.5
    fine_slew_ref_hz_per_s: float = 45000.0 # 放行快变工频满幅真实斜率
    fine_smooth_weight: float = 0.004       # 轻度连续性惩罚：拦断层瞬移，不压扁波峰
    fine_max_jump_hz: float = 120.0
    fine_max_iters: int = 2
    fine_converge_hz: float = 4.0
    roi_cons_scale_hz: float = 12.0
    roi_cons_reject_hz: float = 35.0

    # 4. Stage 3: 闭环频谱自聚焦（Autofocus）参数——完全频率无关
    autofocus_low_cuts_hz: Tuple[float, ...] = (8.0, 12.0, 16.0, 22.0)
    autofocus_ripple_min_hz: float = 16.0
    autofocus_ripple_max_hz: float = 135.0
    autofocus_max_ripple_lines: int = 3
    autofocus_ripple_guard_hz: float = 3.5
    autofocus_ripple_gains: Tuple[float, ...] = (1.0, 1.15)
    autofocus_parsimony_per_line: float = 0.98  # 每增加 1 条高频窄带须带来 >=2% 真实锐度收益
    filter_taper_hz: float = 2.0
    hampel_spike_hz: float = 45.0


@dataclass
class FieldTrackResult:
    mode: str
    ref_indices: List[int]
    t_coarse: np.ndarray
    delta_coarse: np.ndarray
    t_fine: np.ndarray
    delta_fine: np.ndarray
    n_ref_fine: np.ndarray
    f_ref_mid: float
    drift_rms_hz: float
    drift_ptp_hz: float
    aligned_offsets_hz: dict = field(default_factory=dict)
    # 完整处理审计与合理性体检字段
    filter_mode: str = "none"
    filter_bands_hz: str = ""
    cm_noise_ratio: float = np.nan
    spec_entropy: float = np.nan


def check_raw_data_exists(parsed, data_dir: str, prefix: str) -> None:
    """显式检查对应 .data 文件（含跨文件 seq_next）是否存在，缺失时给出明确路径提示。"""
    seqs = [parsed.seq_curr]
    seq_next = getattr(parsed, "seq_next", None)
    if seq_next is not None and seq_next != parsed.seq_curr:
        seqs.append(seq_next)

    missing = []
    for seq in seqs:
        candidates = [
            os.path.join(data_dir, f"{prefix}_{seq}.data"),
            os.path.join(data_dir, f"{prefix}_{int(seq)}.data"),
            os.path.join(data_dir, f"{prefix}_{int(seq):04d}.data"),
        ]
        if not any(os.path.isfile(p) for p in candidates):
            missing.append(candidates[0])

    if missing:
        raise FileNotFoundError(
            "找不到以下原始 .data 文件（请检查 --data-dir 与 --prefix 拼写）：\n  "
            + "\n  ".join(missing)
        )


def load_injection_iq(parsed, cache, data_dir: str, prefix: str) -> Tuple[np.ndarray, float, float]:
    """复用 core.decay_analyzer._load_injection_iq_segment 读取单次注入原始 IQ 波形。"""
    check_raw_data_exists(parsed, data_dir, prefix)

    from core import decay_analyzer as da

    loader = getattr(da, "_load_injection_iq_segment", None)
    if loader is None:
        raise RuntimeError("core.decay_analyzer 中未找到 _load_injection_iq_segment")

    sig = inspect.signature(loader)
    params = list(sig.parameters.keys())
    kwargs = {}
    if "parsed" in params:
        kwargs["parsed"] = parsed
    if "cache" in params:
        kwargs["cache"] = cache

    res = loader(**kwargs) if len(kwargs) == len(params) else loader(parsed, cache)
    if res is None:
        raise RuntimeError(f"无法加载注入 {getattr(parsed, 'filename', parsed)} 的原始 IQ 数据")

    if isinstance(res, dict):
        return (
            np.asarray(res["iq"], dtype=np.complex64),
            float(res["fs"]),
            float(res["rf_center_freq"]),
        )

    iq = None
    scalars = []
    for item in res:
        if isinstance(item, np.ndarray) and np.iscomplexobj(item):
            iq = item.astype(np.complex64, copy=False)
        elif np.isscalar(item) and isinstance(item, (int, float, np.number)):
            scalars.append(float(item))

    if iq is None:
        raise RuntimeError("无法从 _load_injection_iq_segment 返回值中解析复数 IQ 波形")

    fs = None
    rf_center = None
    for val in scalars:
        if 1e5 <= val <= 5e7 and fs is None:
            fs = val
        elif val > 5e7 and rf_center is None:
            rf_center = val

    if fs is None or rf_center is None:
        bud = cache.get(parsed.seq_curr)
        bud_obj = bud[0] if isinstance(bud, tuple) else bud
        if fs is None:
            fs = float(getattr(bud_obj, "sampling_rate", 5.0e6))
        if rf_center is None:
            rf_center = float(getattr(bud_obj, "center_frequency", 308.0e6))

    return iq, fs, rf_center


def compute_nearest_neighbor_gaps(peaks: List[dict]) -> np.ndarray:
    """仅以 valid==1 的真实可见峰作为邻峰计算最小间距（供下游精修拟合窗保护使用）。"""
    n = len(peaks)
    if n <= 1:
        return np.full(n, 1e9, dtype=np.float64)
    pos = np.array([float(p["peak_pos"]) for p in peaks], dtype=np.float64)
    valid = np.array([int(p.get("valid", 1)) == 1 for p in peaks], dtype=bool)
    gaps = np.full(n, 1e9, dtype=np.float64)
    for i in range(n):
        diffs = np.abs(pos - pos[i])
        diffs[i] = 1e9
        diffs[~valid] = 1e9
        gaps[i] = float(np.min(diffs))
    return gaps


def _parabolic_offset(y_m1: float, y_0: float, y_p1: float) -> float:
    denom = y_m1 - 2.0 * y_0 + y_p1
    if denom >= -1e-18:
        return 0.0
    return float(np.clip(0.5 * (y_m1 - y_p1) / denom, -0.5, 0.5))


def _group_peaks_into_rois(
    peaks: List[dict],
    wf_snrs: np.ndarray,
    merge_gap_hz: float,
) -> List[dict]:
    """将全谱 valid==1 可见峰聚类为若干局部频段 ROI（近邻双峰与多离子宽簇自然合并成条形码）。"""
    valid_items = []
    for i, p in enumerate(peaks):
        if int(p.get("valid", 1)) != 1:
            continue
        f0 = float(p["peak_pos"])
        sig = max(float(p.get("sigma", 80.0)), 60.0)
        snr = max(float(wf_snrs[i]) if i < len(wf_snrs) else 1.0, 0.5)
        valid_items.append((f0, sig, snr, i))

    if not valid_items:
        return []

    valid_items.sort(key=lambda x: x[0])
    rois: List[dict] = []

    curr_indices = [valid_items[0][3]]
    curr_lo = valid_items[0][0] - 2.5 * valid_items[0][1]
    curr_hi = valid_items[0][0] + 2.5 * valid_items[0][1]
    curr_snrs = [valid_items[0][2]]
    curr_sigs = [valid_items[0][1]]

    for f0, sig, snr, idx in valid_items[1:]:
        lo_i = f0 - 2.5 * sig
        hi_i = f0 + 2.5 * sig
        if lo_i <= curr_hi + merge_gap_hz:
            curr_indices.append(idx)
            curr_hi = max(curr_hi, hi_i)
            curr_lo = min(curr_lo, lo_i)
            curr_snrs.append(snr)
            curr_sigs.append(sig)
        else:
            rois.append(
                {
                    "indices": curr_indices,
                    "f_center": 0.5 * (curr_lo + curr_hi),
                    "half_width": max(0.5 * (curr_hi - curr_lo), 400.0),
                    "max_snr": float(max(curr_snrs)),
                    "weight": float(np.log1p(sum(curr_snrs))),
                    "has_narrow": any(s < 140.0 for s in curr_sigs),
                }
            )
            curr_indices = [idx]
            curr_lo, curr_hi = lo_i, hi_i
            curr_snrs = [snr]
            curr_sigs = [sig]

    rois.append(
        {
            "indices": curr_indices,
            "f_center": 0.5 * (curr_lo + curr_hi),
            "half_width": max(0.5 * (curr_hi - curr_lo), 400.0),
            "max_snr": float(max(curr_snrs)),
            "weight": float(np.log1p(sum(curr_snrs))),
            "has_narrow": any(s < 140.0 for s in curr_sigs),
        }
    )

    rois.sort(key=lambda r: (r["weight"] * (1.2 if r["has_narrow"] else 1.0)), reverse=True)
    return rois


def _viterbi_track(
    score_mat: np.ndarray,
    grid_vals: np.ndarray,
    step_scale: float,
    smooth_weight: float,
    max_jump_bins: int,
) -> np.ndarray:
    """在全局 2D 相似度矩阵 score_mat(T, K) 上执行 Viterbi 动态规划 + 亚网格抛物线精修。"""
    n_t, n_k = score_mat.shape
    if n_t == 0 or n_k == 0:
        return np.zeros(n_t, dtype=np.float64)
    if n_k == 1:
        return np.full(n_t, float(grid_vals[0]), dtype=np.float64)

    grid_step = float(grid_vals[1] - grid_vals[0])
    scale_bins = max(step_scale / max(grid_step, 1e-18), 1.0)
    r_jump = min(max(2, int(max_jump_bins)), n_k - 1)

    offsets = np.arange(-r_jump, r_jump + 1, dtype=np.float64)
    pen = smooth_weight * ((offsets / scale_bins) ** 2)

    dp_prev = score_mat[0].astype(np.float64).copy()
    backptr = np.zeros((n_t, n_k), dtype=np.int32)
    idx_k = np.arange(n_k, dtype=np.int32)

    for t in range(1, n_t):
        best_val = np.full(n_k, -1e18, dtype=np.float64)
        best_prev = idx_k.copy()

        for j, d in enumerate(range(-r_jump, r_jump + 1)):
            p_cost = pen[j]
            if d == 0:
                cand = dp_prev - p_cost
                mask = cand > best_val
                best_val[mask] = cand[mask]
                best_prev[mask] = idx_k[mask]
            elif d > 0:
                cand = dp_prev[:-d] - p_cost
                sub_best = best_val[d:]
                mask = cand > sub_best
                sub_best[mask] = cand[mask]
                best_prev[d:][mask] = idx_k[:-d][mask]
            else:
                ad = -d
                cand = dp_prev[ad:] - p_cost
                sub_best = best_val[:-ad]
                mask = cand > sub_best
                sub_best[mask] = cand[mask]
                best_prev[:-ad][mask] = idx_k[ad:][mask]

        dp_prev = best_val + score_mat[t]
        backptr[t] = best_prev

    path_idx = np.zeros(n_t, dtype=np.int32)
    path_idx[-1] = int(np.argmax(dp_prev))
    for t in range(n_t - 2, -1, -1):
        path_idx[t] = backptr[t + 1, path_idx[t + 1]]

    track = np.zeros(n_t, dtype=np.float64)
    for t in range(n_t):
        k = int(path_idx[t])
        off = 0.0
        if 0 < k < n_k - 1:
            ym, y0, yp = float(score_mat[t, k - 1]), float(score_mat[t, k]), float(score_mat[t, k + 1])
            if y0 >= ym and y0 >= yp:
                off = _parabolic_offset(ym, y0, yp)
        track[t] = float(grid_vals[k]) + off * grid_step

    return track


def _batch_norm_xcorr(frames: np.ndarray, template: np.ndarray, max_lag: int) -> np.ndarray:
    """批量计算每帧与模板在 [-max_lag, +max_lag] 内的归一化互相关矩阵。"""
    n_t, n_b = frames.shape
    t0 = template - float(np.mean(template))
    t_norm = float(np.linalg.norm(t0))
    if t_norm < 1e-12:
        return np.zeros((n_t, 2 * max_lag + 1), dtype=np.float64)

    f0 = frames - np.mean(frames, axis=1, keepdims=True)
    f_norm = np.maximum(np.linalg.norm(f0, axis=1, keepdims=True), 1e-12)

    n_fft = 1 << int(np.ceil(np.log2(n_b + 2 * max_lag + 1)))
    F = np.fft.rfft(f0, n=n_fft, axis=1)
    T_conj = np.conj(np.fft.rfft(t0, n=n_fft))
    cc_full = np.fft.irfft(F * T_conj[None, :], n=n_fft, axis=1)

    cc = np.concatenate([cc_full[:, -max_lag:], cc_full[:, : max_lag + 1]], axis=1)
    cc /= f_norm * t_norm
    return cc


def _align_frames_by_shifts(frames: np.ndarray, shift_bins: np.ndarray) -> np.ndarray:
    n_t, n_b = frames.shape
    x = np.arange(n_b, dtype=np.float64)
    aligned = np.empty_like(frames)
    for ti in range(n_t):
        aligned[ti] = np.interp(x + float(shift_bins[ti]), x, frames[ti], left=0.0, right=0.0)
    return aligned


def _stage1_coarse_viterbi_track(
    freqs: np.ndarray,
    times_center: np.ndarray,
    psd_raw: np.ndarray,
    log_base: np.ndarray,
    rois: List[dict],
    cfg: FieldTrackConfig,
) -> np.ndarray:
    """Stage 1: .npz 级全谱 ROI 联合互相关 + Viterbi 粗寻迹。"""
    n_t = psd_raw.shape[0]
    if not rois or n_t < 2:
        return np.zeros(n_t, dtype=np.float64)

    df_bin = float(freqs[1] - freqs[0])
    f_mid = float(np.median(freqs))
    dt_med = float(np.median(np.diff(times_center))) if n_t > 1 else 0.05
    base_lin = np.exp(log_base)

    d_max = cfg.coarse_max_drift_hz / f_mid
    d_step = df_bin / f_mid
    n_half = max(4, int(round(d_max / d_step)))
    delta_grid = np.linspace(-n_half * d_step, n_half * d_step, 2 * n_half + 1)

    roi_slices = []
    for roi in rois[: cfg.max_rois_coarse]:
        fc = roi["f_center"]
        pad = roi["half_width"] + cfg.coarse_max_drift_hz + 500.0
        l_bin = max(0, int(np.searchsorted(freqs, fc - pad)))
        r_bin = min(len(freqs), int(np.searchsorted(freqs, fc + pad)))
        max_lag = int(np.ceil((d_max * fc) / df_bin)) + 2
        if r_bin - l_bin < 2 * max_lag + 8:
            continue
        ratio = psd_raw[:, l_bin:r_bin] / np.maximum(base_lin[l_bin:r_bin][None, :], 1e-30) - 1.0
        log_ex = np.log1p(np.maximum(ratio, 0.0))
        roi_slices.append((fc, roi["weight"], max_lag, log_ex))

    if not roi_slices:
        return np.zeros(n_t, dtype=np.float64)

    delta_track = np.zeros(n_t, dtype=np.float64)
    step_scale_delta = (cfg.coarse_slew_ref_hz_per_s * dt_med) / f_mid
    max_jump_bins = max(4, int(round((1200.0 / f_mid) / d_step)))

    for it in range(max(1, cfg.coarse_iters)):
        score_sum = np.zeros((n_t, len(delta_grid)), dtype=np.float64)
        w_sum = 0.0

        for fc, w_roi, max_lag, log_ex in roi_slices:
            if it == 0:
                template = np.mean(log_ex, axis=0)
            else:
                shift_bins = (delta_track * fc) / df_bin
                template = np.mean(_align_frames_by_shifts(log_ex, shift_bins), axis=0)

            cc = _batch_norm_xcorr(log_ex, template, max_lag)
            lag_deltas = (np.arange(-max_lag, max_lag + 1, dtype=np.float64) * df_bin) / fc
            for ti in range(n_t):
                score_sum[ti] += w_roi * np.interp(delta_grid, lag_deltas, cc[ti], left=0.0, right=0.0)
            w_sum += w_roi

        score_global = score_sum / max(w_sum, 1e-12)
        delta_track = _viterbi_track(
            score_mat=score_global,
            grid_vals=delta_grid,
            step_scale=step_scale_delta,
            smooth_weight=cfg.coarse_smooth_weight,
            max_jump_bins=max_jump_bins,
        )
        delta_track -= float(np.mean(delta_track))

    return delta_track


def _factor_two_stage_decimation(total_decim: int) -> Tuple[int, int]:
    best_d1 = 1
    root = int(round(np.sqrt(total_decim)))
    for d in range(root, 1, -1):
        if total_decim % d == 0:
            best_d1 = d
            break
    return best_d1, total_decim // best_d1


def demodulate_and_decimate_zero_phase(
    iq_data: np.ndarray,
    fs: float,
    bb_freq_hz: float,
    rf_freq_hz: float,
    psi_rad_per_hz: Optional[np.ndarray],
    target_fs_hz: float,
    lowpass_half_bw_hz: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """沿给定共模相位轨迹 Ψ(t) 对 5 MHz IQ 做动态下变频 + 严格零相位两级多相降采样。"""
    n = len(iq_data)
    t = np.arange(n, dtype=np.float64) / fs

    phase = (2.0 * np.pi * bb_freq_hz) * t
    if psi_rad_per_hz is not None:
        phase = phase + rf_freq_hz * psi_rad_per_hz
    phase_mod = np.mod(phase, 2.0 * np.pi).astype(np.float32)

    mixed = iq_data * (np.cos(phase_mod) - 1j * np.sin(phase_mod)).astype(np.complex64)

    total_decim = max(1, int(round(fs / target_fs_hz)))
    d1, d2 = _factor_two_stage_decimation(total_decim)
    y = mixed.astype(np.complex128)
    if d1 > 1:
        y = resample_poly(y, up=1, down=d1)
    if d2 > 1:
        y = resample_poly(y, up=1, down=d2)
    fs_out = fs / float(d1 * d2)
    return y, fs_out


def build_common_mode_psi(t_grid: np.ndarray, delta_grid: np.ndarray, n_samples: int, fs: float) -> np.ndarray:
    """将零均值相对频漂 δ_tilde(t) 保形三次插值到 5 MHz 采样点并积分得到 Ψ(t) (rad/Hz)。"""
    t_full = np.arange(n_samples, dtype=np.float64) / fs
    if len(t_grid) < 2 or np.allclose(delta_grid, 0.0):
        return np.zeros(n_samples, dtype=np.float64)
    interp = PchipInterpolator(t_grid, delta_grid, extrapolate=True)
    t_clamped = np.clip(t_full, float(t_grid[0]), float(t_grid[-1]))
    delta_full = interp(t_clamped)
    delta_full -= float(np.mean(delta_full))
    return 2.0 * np.pi * cumulative_trapezoid(delta_full, dx=1.0 / fs, initial=0.0)


def _extract_single_peak_fine_series(
    z_bb: np.ndarray,
    fs_bb: float,
    search_radius_hz: float,
    cfg: Optional[FieldTrackConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """供 phase_corrector.py 计算修正后单离子残余慢漂质量指标 (res_slow_rms_hz / res_slow_ptp_hz)。"""
    if cfg is None:
        cfg = FieldTrackConfig()

    fine_win_ms = float(getattr(cfg, "fine_win_ms", 10.0))
    fine_hop_ms = float(getattr(cfg, "fine_hop_ms", 2.0))
    fine_fft_n = int(getattr(cfg, "fine_fft_n", 2048))
    snr_min = float(getattr(cfg, "fine_frame_snr_min", 4.5))

    win_n = max(16, int(round(fine_win_ms * 1e-3 * fs_bb)))
    hop_n = max(2, int(round(fine_hop_ms * 1e-3 * fs_bb)))
    n = len(z_bb)
    if n < win_n:
        return np.array([0.5 * n / fs_bb]), np.array([np.nan]), np.array([0.0])

    starts = np.arange(0, n - win_n + 1, hop_n, dtype=np.int64)
    t_centers = (starts + 0.5 * win_n) / fs_bb
    n_fft = max(fine_fft_n, 1 << int(np.ceil(np.log2(win_n * 8))))
    window = np.hanning(win_n)

    freqs_fft = np.fft.fftshift(np.fft.fftfreq(n_fft, d=1.0 / fs_bb))
    df_fft = float(freqs_fft[1] - freqs_fft[0])

    search_idx = np.where(np.abs(freqs_fft) <= search_radius_hz)[0]
    bg_mask = (np.abs(freqs_fft) > search_radius_hz) & (np.abs(freqs_fft) <= 0.44 * fs_bb)
    bg_idx = np.where(bg_mask)[0]

    idx_mat = starts[:, None] + np.arange(win_n, dtype=np.int64)[None, :]
    segs = z_bb[idx_mat] * window[None, :]
    specs = np.abs(np.fft.fftshift(np.fft.fft(segs, n=n_fft, axis=1), axes=1)) ** 2

    sub_specs = specs[:, search_idx]
    pk_locals = np.argmax(sub_specs, axis=1)
    pks = search_idx[pk_locals]

    bg_vals = specs[:, bg_idx] if len(bg_idx) >= 16 else specs
    bg_med = np.median(bg_vals, axis=1)
    bg_mad = np.median(np.abs(bg_vals - bg_med[:, None]), axis=1) * 1.4826
    bg_std = np.maximum(bg_mad, 1e-30)

    pk_vals = specs[np.arange(len(starts)), pks]
    snr_arr = (pk_vals - bg_med) / bg_std

    df_res = np.full(len(starts), np.nan, dtype=np.float64)
    for i in range(len(starts)):
        if snr_arr[i] < snr_min:
            continue
        k = int(pks[i])
        off = 0.0
        if 0 < k < n_fft - 1:
            off = _parabolic_offset(
                float(specs[i, k - 1]), float(specs[i, k]), float(specs[i, k + 1])
            )
        df_res[i] = float(freqs_fft[k]) + off * df_fft

    return t_centers, df_res, snr_arr


def _hampel_clean(delta: np.ndarray, f_ref_mid: float, spike_hz: float = 45.0) -> np.ndarray:
    """3 点 Hampel 去孤立单帧尖刺（不削平正常周期波峰）。"""
    if len(delta) < 5:
        return delta - float(np.mean(delta))
    d_clean = delta.copy()
    med3 = median_filter(d_clean, size=3, mode="nearest")
    bad = np.abs(d_clean - med3) * f_ref_mid > spike_hz
    d_clean[bad] = med3[bad]
    d_clean -= float(np.mean(d_clean))
    return d_clean


def _apply_spectral_filter_with_ripple_gain(
    t_grid: np.ndarray,
    delta_clean: np.ndarray,
    f_low_cut: float,
    ripple_centers: List[float],
    ripple_guard_hz: float = 3.5,
    ripple_gain: float = 1.0,
    taper_hz: float = 2.0,
) -> np.ndarray:
    """镜像延拓 + 余弦渐变零相位多频带频域滤波（支持慢漂基底 + 任意数量窄带周期纹波 + 增益补偿）。"""
    n = len(delta_clean)
    if n < 16:
        return delta_clean.copy()

    dt = float(np.median(np.diff(t_grid)))
    if dt <= 0.0:
        return delta_clean.copy()

    pad = min(256, n - 1)
    d_pad = np.pad(delta_clean, (pad, pad), mode="reflect")
    n_pad = len(d_pad)
    ff = np.fft.rfftfreq(n_pad, d=dt)
    spec = np.fft.rfft(d_pad)

    # 1. 慢漂基底掩模 [0, f_low_cut]
    H_slow = np.zeros_like(ff, dtype=np.float64)
    H_slow[ff <= f_low_cut] = 1.0
    if taper_hz > 0.0:
        m_hi = (ff > f_low_cut) & (ff <= f_low_cut + taper_hz)
        H_slow[m_hi] = 0.5 * (1.0 + np.cos(np.pi * (ff[m_hi] - f_low_cut) / taper_hz))

    # 2. 窄带周期纹波掩模
    H_rip = np.zeros_like(ff, dtype=np.float64)
    for fc in ripple_centers:
        lo = max(f_low_cut + 0.5, fc - ripple_guard_hz)
        hi = fc + ripple_guard_hz
        if hi <= lo:
            continue
        m_b = np.zeros_like(ff, dtype=np.float64)
        m_b[(ff >= lo) & (ff <= hi)] = 1.0
        if taper_hz > 0.0:
            le = max(0.0, lo - taper_hz)
            m_lo = (ff >= le) & (ff < lo)
            m_b[m_lo] = 0.5 * (1.0 - np.cos(np.pi * (ff[m_lo] - le) / max(lo - le, 1e-6)))
            he = hi + taper_hz
            m_rhi = (ff > hi) & (ff <= he)
            m_b[m_rhi] = 0.5 * (1.0 + np.cos(np.pi * (ff[m_rhi] - hi) / max(he - hi, 1e-6)))
        H_rip = np.maximum(H_rip, m_b)

    H = np.maximum(H_slow, ripple_gain * H_rip)
    d_filt = np.fft.irfft(spec * H, n=n_pad)[pad : pad + n]
    d_filt -= float(np.mean(d_filt))
    return d_filt


def _extract_top_ripple_candidates(
    t_grid: np.ndarray,
    delta_raw: np.ndarray,
    f_ref_mid: float,
    cfg: FieldTrackConfig,
) -> Tuple[List[float], float]:
    """
    频率无关地从 Welch 谱中提取候选窄带周期纹波中心频率列表（宽进，交给闭环自聚焦裁决），
    同时返回原始追踪曲线在 [0.2, 120 Hz] 内的归一化频谱熵。
    """
    n = len(delta_raw)
    if n < 64:
        return [], np.nan

    dt = float(np.median(np.diff(t_grid)))
    fs = 1.0 / max(dt, 1e-6)
    f_cap = min(cfg.autofocus_ripple_max_hz, 0.45 * fs)

    hz = (delta_raw - float(np.mean(delta_raw))) * f_ref_mid
    nper = min(512, max(128, int(round(1.0 * fs))))
    ff, psd = welch(
        hz, fs=fs, window="hann", nperseg=nper, noverlap=nper // 2, nfft=max(2048, nper * 4)
    )
    psd_db = 10.0 * np.log10(np.maximum(psd, 1e-20))
    df = float(ff[1] - ff[0])

    # 归一化频谱熵 (体检指标)
    m_ent = (ff > 0.2) & (ff <= min(120.0, f_cap))
    if np.any(m_ent):
        p_norm = psd[m_ent] / max(float(np.sum(psd[m_ent])), 1e-30)
        spec_entropy = float(-np.sum(p_norm * np.log(np.maximum(p_norm, 1e-30))) / np.log(len(p_norm)))
    else:
        spec_entropy = np.nan

    # 18 Hz 宽窗滑动中位底噪，突出窄带周期谱线
    med_bins = max(9, int(round(18.0 / max(df, 1e-6))) | 1)
    local_bg_db = median_filter(psd_db, size=med_bins, mode="nearest")
    excess_db = psd_db - local_bg_db

    m = (ff >= cfg.autofocus_ripple_min_hz) & (ff <= f_cap)
    idx_s = np.where(m)[0]
    if len(idx_s) < 5:
        return [], spec_entropy

    pks, _ = find_peaks(
        excess_db[idx_s],
        height=3.5,
        prominence=2.5,
        distance=max(2, int(round(5.0 / max(df, 1e-6)))),
        width=(1, max(3, int(round(7.0 / max(df, 1e-6))))),
    )
    if len(pks) == 0:
        return [], spec_entropy

    order = np.argsort(excess_db[idx_s[pks]])[::-1][: cfg.autofocus_max_ripple_lines]
    return [float(ff[idx_s[pks[k]]]) for k in order], spec_entropy


def _eval_autofocus_sharpness(
    roi_bb_list: List[Tuple[np.ndarray, float, float, float]],
    t_fine: np.ndarray,
    delta_base_on_fine: np.ndarray,
    delta_cand: np.ndarray,
) -> float:
    """
    在基带 ROI 复数波形上直接评估候选共模轨迹的真实物理相干谱锐度（Rényi-2 能量集中度）。
    兼容单离子与紧邻双峰：去晃动越精准、带外噪声越少，能量越集中在极少数极窄频点，得分越高。
    """
    d_diff = delta_cand - delta_base_on_fine
    d_diff -= float(np.mean(d_diff))
    interp_d = PchipInterpolator(t_fine, d_diff, extrapolate=True)
    t0, t1 = float(t_fine[0]), float(t_fine[-1])

    score_total = 0.0
    w_total = 0.0
    for z_bb, fs_bb, fc, w_roi in roi_bb_list:
        n = len(z_bb)
        if n < 64:
            continue
        t_bb = np.arange(n, dtype=np.float64) / fs_bb
        d_bb = interp_d(np.clip(t_bb, t0, t1))
        psi_diff = 2.0 * np.pi * cumulative_trapezoid(d_bb, dx=1.0 / fs_bb, initial=0.0)
        z_corr = z_bb * np.exp(-1j * (fc * psi_diff))

        win = np.hanning(n)
        psd = np.abs(np.fft.fft(z_corr * win)) ** 2
        bg = float(np.median(psd))
        net = np.maximum(psd - 3.0 * bg, 0.0)
        s_net = float(np.sum(net))
        if s_net <= 1e-30:
            sharp = 0.0
        else:
            sharp = float(np.sum(net ** 2) / (s_net ** 2))
        score_total += w_roi * sharp
        w_total += w_roi

    return score_total / max(w_total, 1e-12)


def _compute_noise_ratio(
    t_grid: np.ndarray,
    delta_clean: np.ndarray,
    bands_hz: List[Tuple[float, float]],
    taper_hz: float,
) -> float:
    n = len(delta_clean)
    if n < 16 or not bands_hz:
        return np.nan
    dt = float(np.median(np.diff(t_grid)))
    ff = np.fft.rfftfreq(n, d=dt)
    p_raw = np.abs(np.fft.rfft(delta_clean * np.hanning(n))) ** 2
    in_mask = np.zeros(len(ff), dtype=bool)
    for lo, hi in bands_hz:
        in_mask |= (ff >= max(0.0, lo - taper_hz)) & (ff <= hi + taper_hz)
    tot_p = float(np.sum(p_raw[1:]))
    return float(np.sum(p_raw[1:][~in_mask[1:]]) / tot_p) if tot_p > 1e-30 else 0.0


def _autofocus_select_best_filter(
    roi_bb_list: List[Tuple[np.ndarray, float, float, float]],
    t_fine: np.ndarray,
    delta_base_on_fine: np.ndarray,
    delta_raw: np.ndarray,
    f_ref_mid: float,
    cfg: FieldTrackConfig,
) -> Tuple[np.ndarray, str, str, float, float]:
    """
    Stage 3 闭环频谱自聚焦：
    系统评估 (慢漂基底截止 × 前 m 条候选窄带周期谱线 × 纹波幅值补偿) 的真实物理相干谱锐度，
    零先验、零人工调参锁定全局最优滤波结果。
    """
    delta_clean = _hampel_clean(delta_raw, f_ref_mid, spike_hz=cfg.hampel_spike_hz)
    cand_ripples, spec_entropy = _extract_top_ripple_candidates(t_fine, delta_clean, f_ref_mid, cfg)

    # 若无基带 ROI 可用于闭环评估，回退至宽带 85 Hz
    if not roi_bb_list:
        d_fb = _apply_spectral_filter_with_ripple_gain(
            t_fine, delta_clean, 85.0, [], taper_hz=cfg.filter_taper_hz
        )
        nr = _compute_noise_ratio(t_fine, delta_clean, [(0.0, 85.0)], cfg.filter_taper_hz)
        return d_fb, "autofocus_fallback_bb85", "0.0-85.0", nr, spec_entropy

    # 候选 0：宽带 85 Hz 兜底（轻度惩罚 0.96，避免无意义放行空带噪声）
    d_bb85 = _apply_spectral_filter_with_ripple_gain(
        t_fine, delta_clean, 85.0, [], taper_hz=cfg.filter_taper_hz
    )
    sc0 = _eval_autofocus_sharpness(roi_bb_list, t_fine, delta_base_on_fine, d_bb85)
    best_adj = sc0 * 0.96
    best_delta = d_bb85
    best_desc = "0.0-85.0(bb)"
    best_bands: List[Tuple[float, float]] = [(0.0, 85.0)]

    guard = cfg.autofocus_ripple_guard_hz
    for f_low in cfg.autofocus_low_cuts_hz:
        # m = 0：纯慢漂基底（无高频周期纹波）
        d_c = _apply_spectral_filter_with_ripple_gain(
            t_fine, delta_clean, f_low, [], taper_hz=cfg.filter_taper_hz
        )
        sc = _eval_autofocus_sharpness(roi_bb_list, t_fine, delta_base_on_fine, d_c)
        if sc > best_adj:
            best_adj = sc
            best_delta = d_c
            best_desc = f"0.0-{f_low:.1f}"
            best_bands = [(0.0, f_low)]

        # m = 1..K：叠加前 m 条最显著窄带候选纹波 × 增益补偿
        for m in range(1, len(cand_ripples) + 1):
            rips = sorted(cand_ripples[:m])
            penalty = cfg.autofocus_parsimony_per_line ** m
            for rg in cfg.autofocus_ripple_gains:
                d_c = _apply_spectral_filter_with_ripple_gain(
                    t_fine,
                    delta_clean,
                    f_low,
                    rips,
                    ripple_guard_hz=guard,
                    ripple_gain=rg,
                    taper_hz=cfg.filter_taper_hz,
                )
                sc = _eval_autofocus_sharpness(roi_bb_list, t_fine, delta_base_on_fine, d_c)
                adj = sc * penalty
                if adj > best_adj:
                    best_adj = adj
                    best_delta = d_c
                    rip_s = ";".join(f"{max(f_low, fc - guard):.1f}-{fc + guard:.1f}" for fc in rips)
                    best_desc = f"0.0-{f_low:.1f};{rip_s}(g={rg:.2f})"
                    best_bands = [(0.0, f_low)] + [(max(f_low, fc - guard), fc + guard) for fc in rips]

    noise_ratio = _compute_noise_ratio(t_fine, delta_clean, best_bands, cfg.filter_taper_hz)
    return best_delta, "autofocus_sparse_grid", best_desc, noise_ratio, spec_entropy


def _stage2_multi_roi_xcorr_autofocus(
    iq_data: np.ndarray,
    fs: float,
    rf_center_freq: float,
    f_mid: float,
    rois_fine: List[dict],
    t_init: np.ndarray,
    delta_init: np.ndarray,
    cfg: FieldTrackConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str, str, float, float]:
    """
    Stage 2 + Stage 3：
    Multi-ROI 刚性模板互相关（detrend=False）+ 逐帧置信度加权 + 两轮模板锐化 +
    跨 ROI 一致性重加权 + 闭环频谱自聚焦（Autofocus）。
    """
    t_curr = t_init.copy()
    delta_curr = delta_init.copy()
    t_fine = t_curr
    n_active_rois = np.zeros(len(t_curr), dtype=np.int32)

    roi_cons_weights = np.ones(len(rois_fine), dtype=np.float64)
    last_roi_bb_list: List[Tuple[np.ndarray, float, float, float]] = []
    last_delta_base_on_fine = np.zeros_like(t_curr)
    last_delta_total_raw = delta_curr.copy()

    for it in range(max(1, cfg.fine_max_iters)):
        psi_curr = build_common_mode_psi(t_curr, delta_curr, len(iq_data), fs)
        d_res_max = (cfg.fine_max_res_init_hz if it == 0 else cfg.fine_max_res_polish_hz) / f_mid
        d_res_step = cfg.fine_grid_step_hz / f_mid
        n_half = max(10, int(round(d_res_max / d_res_step)))
        delta_res_grid = np.linspace(-n_half * d_res_step, n_half * d_res_step, 2 * n_half + 1)

        t_fine_ref = None
        score_sum = None
        w_sum_t = None
        n_act_t = None
        per_roi_cc_interp = []
        per_roi_w_t = []
        per_roi_idx = []
        curr_roi_bb_list: List[Tuple[np.ndarray, float, float, float]] = []

        for r_i, roi in enumerate(rois_fine):
            if roi_cons_weights[r_i] < 0.05:
                continue
            fc = roi["f_center"]
            half_span = min(roi["half_width"] + 550.0, cfg.roi_max_half_span_hz)
            target_fs = max(2.6 * half_span, 4500.0)

            z_bb, fs_bb = demodulate_and_decimate_zero_phase(
                iq_data=iq_data,
                fs=fs,
                bb_freq_hz=fc - rf_center_freq,
                rf_freq_hz=fc,
                psi_rad_per_hz=psi_curr,
                target_fs_hz=target_fs,
            )
            nperseg = max(32, int(round(cfg.fine_win_ms * 1e-3 * fs_bb)))
            hop = max(2, int(round(cfg.fine_hop_ms * 1e-3 * fs_bb)))
            if len(z_bb) < nperseg:
                continue

            nfft = max(2048, 1 << int(np.ceil(np.log2(nperseg * 8))))
            # 关键修复：detrend=False，绝不挖除位于 0 Hz 基带中心的孤立单离子信号！
            f_stft, t_stft, sxx = spectrogram(
                z_bb,
                fs=fs_bb,
                window="hann",
                nperseg=nperseg,
                noverlap=nperseg - hop,
                nfft=nfft,
                detrend=False,
                return_onesided=False,
                mode="psd",
            )
            f_stft = np.fft.fftshift(f_stft)
            sxx = np.fft.fftshift(sxx, axes=0).T

            keep = np.abs(f_stft) <= min(half_span, 0.42 * fs_bb)
            f_sub = f_stft[keep]
            sxx_sub = sxx[:, keep]
            df_stft = float(f_sub[1] - f_sub[0])
            max_lag = int(np.ceil((d_res_max * fc) / df_stft)) + 2
            if sxx_sub.shape[1] < 2 * max_lag + 8:
                continue

            bg_q25 = np.percentile(sxx_sub, 25, axis=1, keepdims=True)
            log_ex = np.log1p(np.maximum(sxx_sub / np.maximum(bg_q25, 1e-30) - 1.0, 0.0))

            frame_peak = np.max(log_ex, axis=1)
            frame_bg = np.median(log_ex, axis=1)
            frame_prom = frame_peak - frame_bg
            active_m = frame_prom > max(0.8, 0.35 * float(np.percentile(frame_prom, 90)))
            if int(np.sum(active_m)) < 5:
                continue

            template = np.mean(log_ex[active_m], axis=0)
            cc = _batch_norm_xcorr(log_ex, template, max_lag)
            lag_deltas = (np.arange(-max_lag, max_lag + 1, dtype=np.float64) * df_stft) / fc

            cc_prom = np.maximum(np.max(cc, axis=1) - np.median(cc, axis=1), 0.0)
            w_frame = np.where(active_m & (cc_prom > 0.08), roi["weight"] * roi_cons_weights[r_i] * cc_prom, 0.0)

            # 仅把活跃占比 >= 20% 的主要 ROI 存入内存列表，供 Stage 3 闭环自聚焦评估
            if float(np.mean(active_m)) >= 0.20:
                curr_roi_bb_list.append((z_bb, fs_bb, fc, roi["weight"] * roi_cons_weights[r_i]))

            if t_fine_ref is None:
                t_fine_ref = t_stft
                n_tf = len(t_fine_ref)
                score_sum = np.zeros((n_tf, len(delta_res_grid)), dtype=np.float64)
                w_sum_t = np.zeros(n_tf, dtype=np.float64)
                n_act_t = np.zeros(n_tf, dtype=np.int32)

            n_tf = len(t_fine_ref)
            idx_map = (
                np.arange(n_tf)
                if len(t_stft) == n_tf
                else np.clip(np.searchsorted(t_stft, t_fine_ref), 0, len(t_stft) - 1)
            )
            cc_on_grid = np.zeros((n_tf, len(delta_res_grid)), dtype=np.float64)
            w_on_grid = np.zeros(n_tf, dtype=np.float64)
            for ti in range(n_tf):
                src_i = int(idx_map[ti])
                wf = float(w_frame[src_i])
                if wf > 0.0:
                    row_cc = np.interp(delta_res_grid, lag_deltas, cc[src_i], left=0.0, right=0.0)
                    cc_on_grid[ti] = row_cc
                    w_on_grid[ti] = wf
                    score_sum[ti] += wf * row_cc
                    w_sum_t[ti] += wf
                    n_act_t[ti] += 1

            per_roi_cc_interp.append(cc_on_grid)
            per_roi_w_t.append(w_on_grid)
            per_roi_idx.append(r_i)

        if score_sum is None or t_fine_ref is None or np.all(w_sum_t <= 1e-12):
            break

        t_fine = t_fine_ref
        n_active_rois = n_act_t
        score_global = score_sum / np.maximum(w_sum_t[:, None], 1e-12)

        dt_fine = float(np.median(np.diff(t_fine))) if len(t_fine) > 1 else (cfg.fine_hop_ms * 1e-3)
        step_scale_delta = (cfg.fine_slew_ref_hz_per_s * dt_fine) / f_mid
        max_jump_bins = max(8, int(round((cfg.fine_max_jump_hz / f_mid) / d_res_step)))

        delta_res = _viterbi_track(
            score_mat=score_global,
            grid_vals=delta_res_grid,
            step_scale=step_scale_delta,
            smooth_weight=cfg.fine_smooth_weight,
            max_jump_bins=max_jump_bins,
        )

        # 若活跃 ROI >= 3，首轮后评估各 ROI 与全局一致性，自动降权剧烈个体方便面 ROI
        if it == 0 and len(per_roi_idx) >= 3:
            res_mads = np.full(len(rois_fine), np.inf, dtype=np.float64)
            for local_k, r_i in enumerate(per_roi_idx):
                w_k = per_roi_w_t[local_k]
                act_k = w_k > 0.0
                if int(np.sum(act_k)) < 25:
                    continue
                pk_k = delta_res_grid[np.argmax(per_roi_cc_interp[local_k][act_k], axis=1)]
                diff_hz = (pk_k - delta_res[act_k]) * f_mid
                diff_hz -= float(np.median(diff_hz))
                res_mads[r_i] = float(np.median(np.abs(diff_hz)) * 1.4826)
            fin_m = np.isfinite(res_mads)
            if int(np.sum(fin_m)) >= 3:
                new_w = 1.0 / (1.0 + (res_mads / cfg.roi_cons_scale_hz) ** 2)
                new_w = np.where(res_mads > cfg.roi_cons_reject_hz, 0.05, new_w)
                new_w = np.where(fin_m, new_w, 1.0)
                if int(np.sum(new_w > 0.2)) >= 2:
                    roi_cons_weights = new_w

        interp_base = PchipInterpolator(t_curr, delta_curr, extrapolate=True)
        delta_base_on_fine = interp_base(np.clip(t_fine, float(t_curr[0]), float(t_curr[-1])))
        delta_total_raw = delta_base_on_fine + delta_res

        # 保存本轮基带列表与未滤波轨迹供循环结束后的闭环自聚焦使用
        last_roi_bb_list = curr_roi_bb_list
        last_delta_base_on_fine = delta_base_on_fine
        last_delta_total_raw = delta_total_raw

        # 循环内部仅做轻度 3 点 Hampel 去尖刺，绝不提前截断高频周期纹波
        t_curr = t_fine
        delta_curr = _hampel_clean(delta_total_raw, f_mid, spike_hz=cfg.hampel_spike_hz)

        res_p98_hz = float(np.percentile(np.abs(delta_res), 98) * f_mid) if len(delta_res) > 0 else 0.0
        if res_p98_hz < cfg.fine_converge_hz:
            break

    # Stage 3：闭环频谱自聚焦（在已缓存的基带 ROI 波形上自动搜索最优基底+周期纹波滤波组合）
    # 取权重最高的最多 4 个 ROI 做自聚焦评估，兼顾全局代表性与运行速度
    eval_rois = sorted(last_roi_bb_list, key=lambda x: x[3], reverse=True)[:4]
    delta_final, f_mode, f_bands, f_nr, f_ent = _autofocus_select_best_filter(
        roi_bb_list=eval_rois,
        t_fine=t_fine,
        delta_base_on_fine=last_delta_base_on_fine,
        delta_raw=last_delta_total_raw,
        f_ref_mid=f_mid,
        cfg=cfg,
    )

    return t_fine, delta_final, n_active_rois, f_mode, f_bands, f_nr, f_ent


def track_injection_field_drift(
    freqs: np.ndarray,
    times_rel: np.ndarray,
    psd_raw: np.ndarray,
    log_base: np.ndarray,
    peaks: List[dict],
    wf_snrs: np.ndarray,
    iq_data: np.ndarray,
    fs: float,
    rf_center_freq: float,
    cfg: Optional[FieldTrackConfig] = None,
) -> FieldTrackResult:
    """端到端执行全自动共模磁场追踪（Stage 1 粗轨 -> Stage 2 Multi-ROI 互相关 -> Stage 3 闭环自聚焦）。"""
    if cfg is None:
        cfg = FieldTrackConfig()

    f_mid = float(np.median(freqs))
    dt_npz = float(np.median(np.diff(times_rel))) if len(times_rel) > 1 else 0.05
    t_coarse_center = times_rel + 0.5 * dt_npz

    rois = _group_peaks_into_rois(peaks, wf_snrs, merge_gap_hz=cfg.roi_merge_gap_hz)
    if not rois:
        z = np.zeros(len(t_coarse_center), dtype=np.float64)
        return FieldTrackResult(
            mode="none",
            ref_indices=[],
            t_coarse=t_coarse_center,
            delta_coarse=z,
            t_fine=t_coarse_center.copy(),
            delta_fine=z.copy(),
            n_ref_fine=np.zeros(len(t_coarse_center), dtype=np.int32),
            f_ref_mid=f_mid,
            drift_rms_hz=0.0,
            drift_ptp_hz=0.0,
        )

    delta_coarse = _stage1_coarse_viterbi_track(
        freqs=freqs,
        times_center=t_coarse_center,
        psd_raw=psd_raw,
        log_base=log_base,
        rois=rois,
        cfg=cfg,
    )

    rois_fine = rois[: cfg.max_rois_fine]
    t_fine, delta_fine, n_f, f_mode, f_bands, f_nr, f_ent = _stage2_multi_roi_xcorr_autofocus(
        iq_data=iq_data,
        fs=fs,
        rf_center_freq=rf_center_freq,
        f_mid=f_mid,
        rois_fine=rois_fine,
        t_init=t_coarse_center,
        delta_init=delta_coarse,
        cfg=cfg,
    )

    ref_indices = sorted({idx for r in rois_fine for idx in r["indices"]})
    df_hz = delta_fine * f_mid
    return FieldTrackResult(
        mode="multi_roi_xcorr_autofocus",
        ref_indices=ref_indices,
        t_coarse=t_coarse_center,
        delta_coarse=delta_coarse,
        t_fine=t_fine,
        delta_fine=delta_fine,
        n_ref_fine=n_f,
        f_ref_mid=f_mid,
        drift_rms_hz=float(np.std(df_hz)),
        drift_ptp_hz=float(np.ptp(df_hz)),
        filter_mode=f_mode,
        filter_bands_hz=f_bands,
        cm_noise_ratio=f_nr,
        spec_entropy=f_ent,
    )
