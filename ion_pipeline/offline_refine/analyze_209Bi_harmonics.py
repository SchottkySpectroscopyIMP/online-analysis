#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
offline_refine/analyze_209Bi_harmonics.py
复用已完成的共模磁场轨迹 (drift_times / drift_delta) 与原始 .data 文件，
批量解调主束 209Bi80+ 的三个清晰谐波 (h=385, 386, 387)，完成三项核心物理验证：
  1. 跨谐波比例缩放检验：比较 Δf_h(t)/h 在 h=385, 386, 387 上的相位同步度与 2.35–3.05 Hz 振幅比，
     排除腔体/接收机单频点干扰；
  2. 同发多峰相位鉴别（四极铁 vs 六极铁）：在去晃动后劈开的多根 209Bi80+ 细线间计算
     2.35–3.05 Hz 互谱相位差 Δφ（≈0° 指向六极铁 ∝ x^2，≈180° 指向四极铁 ∝ x）；
  3. 低发射度主束 vs 弹核碎裂产物对照：统计主束 209Bi80+ 出现 ~2.695 Hz 调制的概率与深度。

支持多进程按 .data 文件序号 (seq_curr) 分组复用 PreprocessingCache，全批 162 枪约 1 分钟跑完。
"""

import argparse
import csv
import glob
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import csd, find_peaks, spectrogram


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_THIS_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from core.decay_analyzer import PreprocessingCache
from core.io_guard import parse_injection_filename
from offline_refine.field_tracker import (
    build_common_mode_psi,
    demodulate_and_decimate_zero_phase,
    load_injection_iq,
)


COL_H385 = "#2e7d32"   # 森林绿
COL_H386 = "#e67e00"   # 亮琥珀橙
COL_H387 = "#0057b8"   # 皇家蓝
COL_SUB2 = "#d32f2f"   # 绯红（h=387 第二根子线）


def _parabolic_peak(f_arr: np.ndarray, y_arr: np.ndarray, idx: int) -> float:
    if 0 < idx < len(y_arr) - 1:
        ym, y0, yp = float(y_arr[idx - 1]), float(y_arr[idx]), float(y_arr[idx + 1])
        denom = ym - 2.0 * y0 + yp
        if denom < -1e-30:
            off = float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5))
            return float(f_arr[idx]) + off * float(f_arr[1] - f_arr[0])
    return float(f_arr[idx])


def _compute_stft_and_coh(
    z_bb: np.ndarray,
    fs_bb: float,
    f_center: float,
    half_span_hz: float,
    win_ms: float = 40.0,
    hop_ms: float = 12.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """计算局部 STFT (T, F) 与整段相干高分辨功率谱。"""
    nperseg = max(64, int(round(win_ms * 1e-3 * fs_bb)))
    hop = max(8, int(round(hop_ms * 1e-3 * fs_bb)))
    nfft = max(1024, 1 << int(np.ceil(np.log2(nperseg * 4))))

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
    sxx = np.fft.fftshift(sxx, axes=0).T  # (T, F)
    keep = np.abs(f_stft) <= min(half_span_hz, 0.45 * fs_bb)
    freqs_abs = f_center + f_stft[keep]
    psd_2d = sxx[:, keep].astype(np.float32)

    n = len(z_bb)
    nfft_coh = 1 << int(np.ceil(np.log2(max(n, 1024))))
    win = np.hanning(n)
    spec = np.fft.fftshift(np.fft.fft(z_bb * win, n=nfft_coh))
    f_coh = np.fft.fftshift(np.fft.fftfreq(nfft_coh, d=1.0 / fs_bb))
    keep_c = np.abs(f_coh) <= min(half_span_hz, 0.45 * fs_bb)
    coh_freqs = f_center + f_coh[keep_c]
    coh_psd = (np.abs(spec[keep_c]) ** 2 / max(float(np.sum(win ** 2)), 1e-30)).astype(np.float32)
    return freqs_abs, t_stft, psd_2d, coh_freqs, coh_psd


def _track_dominant_ridge(
    freqs: np.ndarray,
    psd: np.ndarray,
    f_seed: float,
    half_win_hz: float = 95.0,
) -> Tuple[np.ndarray, float]:
    """在修正后 STFT 的给定种子峰周围追踪单条亮线瞬时频率，同时返回中位 SNR。"""
    mask = np.abs(freqs - f_seed) <= half_win_hz
    f_sub = freqs[mask]
    p_sub = psd[:, mask]
    log_sub = np.log10(np.maximum(p_sub, 1e-30))
    bg_med = np.median(psd, axis=1)

    n_t = psd.shape[0]
    track = np.zeros(n_t, dtype=np.float64)
    snrs = np.zeros(n_t, dtype=np.float64)
    prev = f_seed
    for t in range(n_t):
        y = log_sub[t]
        k = int(np.argmax(y - 8e-5 * ((f_sub - prev) ** 2)))
        track[t] = _parabolic_peak(f_sub, y, k)
        snrs[t] = float(p_sub[t, k] / max(bg_med[t], 1e-30))
        prev = track[t]
    return track, float(np.median(snrs))


def _detect_resolved_subpeaks(
    freqs: np.ndarray,
    psd_corr: np.ndarray,
    min_sep_hz: float = 75.0,
    snr_db_min: float = 6.0,
) -> List[float]:
    """在修正后时间平均谱中检测劈开的独立 209Bi80+ 子峰中心频率（按强度降序）。"""
    avg_p = np.mean(psd_corr, axis=0)
    avg_db = 10.0 * np.log10(np.maximum(avg_p, 1e-30))
    med_db = float(np.median(avg_db))
    df_b = float(freqs[1] - freqs[0])
    pks, _ = find_peaks(
        avg_db,
        height=med_db + snr_db_min,
        prominence=3.5,
        distance=max(2, int(round(min_sep_hz / max(df_b, 1e-6)))),
    )
    if len(pks) == 0:
        return [float(freqs[int(np.argmax(avg_p))])]
    order = pks[np.argsort(avg_db[pks])[::-1]]
    return [float(freqs[k]) for k in order]


def _fft_amp(sig: np.ndarray, dt_s: float) -> Tuple[np.ndarray, np.ndarray]:
    y = sig - float(np.mean(sig))
    win = np.hanning(len(y))
    nfft = max(4096, 1 << int(np.ceil(np.log2(len(y) * 8))))
    spec = np.abs(np.fft.rfft(y * win, n=nfft))
    ff = np.fft.rfftfreq(nfft, d=dt_s)
    return ff, 2.0 * spec / float(np.sum(win))


def _band_peak_info(ff: np.ndarray, amp: np.ndarray, f_lo: float = 2.35, f_hi: float = 3.05) -> Tuple[float, float]:
    m = (ff >= f_lo) & (ff <= f_hi)
    if not np.any(m):
        return np.nan, np.nan
    idx = np.where(m)[0]
    k = idx[int(np.argmax(amp[idx]))]
    return float(ff[k]), float(amp[k])


def _cross_phase_deg_in_band(x: np.ndarray, y: np.ndarray, dt_s: float, f_lo: float = 2.35, f_hi: float = 3.05) -> float:
    """计算两条轨迹在 [f_lo, f_hi] 频带内互谱峰值处的相位差 (deg, 范围 [-180, 180])。"""
    x0 = x - float(np.mean(x))
    y0 = y - float(np.mean(y))
    fs = 1.0 / max(dt_s, 1e-6)
    nper = min(len(x0), max(64, int(round(2.0 * fs))))
    ff, pxy = csd(x0, y0, fs=fs, window="hann", nperseg=nper, noverlap=nper // 2, nfft=max(2048, nper * 4))
    m = (ff >= f_lo) & (ff <= f_hi)
    if not np.any(m):
        return np.nan
    idx = np.where(m)[0]
    k = idx[int(np.argmax(np.abs(pxy[idx])))]
    return float(np.degrees(np.angle(pxy[k])))


def _discover_jobs_from_out_dir(out_dir: str) -> List[dict]:
    """从 corrected_v7/ 目录自动收集所有注入及其对应的 drift_times/drift_delta 来源 .npz。"""
    summary_csv = os.path.join(out_dir, "_refine_summary.csv")
    stft_root = os.path.join(out_dir, "stft_npz")
    wide_root = os.path.join(out_dir, "wide_stft_npz")

    drift_lookup: Dict[str, str] = {}
    for root in (wide_root, stft_root):
        if os.path.isdir(root):
            for p in sorted(glob.glob(os.path.join(root, "**", "*.npz"), recursive=True)):
                bn = os.path.basename(p)
                if bn.endswith("_wide.npz"):
                    stem = bn[:-9]
                elif "_p" in bn and bn.endswith(".npz"):
                    stem = bn.rsplit("_p", 1)[0]
                else:
                    stem = os.path.splitext(bn)[0]
                if stem not in drift_lookup:
                    drift_lookup[stem] = p

    jobs: List[dict] = []
    if os.path.isfile(summary_csv):
        with open(summary_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("status", "ok") != "ok":
                    continue
                npz_fn = row.get("npz_file") or row.get("csv_file") or ""
                stem = os.path.splitext(os.path.basename(npz_fn))[0]
                drift_npz = drift_lookup.get(stem, "")
                if not drift_npz:
                    continue
                parsed = parse_injection_filename(npz_fn if npz_fn.endswith(".npz") else f"{stem}.npz")
                if parsed is None:
                    continue
                jobs.append(
                    {
                        "stem": stem,
                        "parsed": parsed,
                        "seq_curr": int(parsed.seq_curr),
                        "drift_npz": drift_npz,
                        "filter_bands_hz": row.get("filter_bands_hz", ""),
                    }
                )
    else:
        for stem, drift_npz in sorted(drift_lookup.items()):
            parsed = parse_injection_filename(f"{stem}.npz")
            if parsed is None:
                continue
            jobs.append(
                {
                    "stem": stem,
                    "parsed": parsed,
                    "seq_curr": int(parsed.seq_curr),
                    "drift_npz": drift_npz,
                    "filter_bands_hz": "",
                }
            )
    return jobs


def _process_seq_group(
    seq_curr: int,
    group_jobs: List[dict],
    data_dir: str,
    prefix: str,
    harmonics_cfg: Dict[int, float],
    half_span_hz: float,
    t_start: float,
    out_fig_dir: str,
    out_npz_dir: str,
    save_npz: bool,
    make_plots: bool,
    dpi: int,
) -> List[dict]:
    """同一 .data 文件序号下的所有注入共享 PreprocessingCache，避免重复读取大文件。"""
    cache = PreprocessingCache(data_dir=data_dir, prefix=prefix)
    results: List[dict] = []

    try:
        for job in group_jobs:
            stem = job["stem"]
            parsed = job["parsed"]
            try:
                with np.load(job["drift_npz"], allow_pickle=False) as d_ref:
                    drift_t = np.asarray(d_ref["drift_times"], dtype=np.float64)
                    drift_delta = np.asarray(d_ref["drift_delta"], dtype=np.float64)

                iq_data, fs, rf_center = load_injection_iq(parsed, cache, data_dir, prefix)
                psi = build_common_mode_psi(drift_t, drift_delta, len(iq_data), fs)

                target_fs = max(12000.0, 2.8 * half_span_hz)
                harm_data = {}
                for h, f_c in sorted(harmonics_cfg.items()):
                    bb_f = f_c - rf_center
                    z_raw, fs_bb = demodulate_and_decimate_zero_phase(
                        iq_data, fs, bb_f, f_c, psi_rad_per_hz=None, target_fs_hz=target_fs
                    )
                    z_cor, _ = demodulate_and_decimate_zero_phase(
                        iq_data, fs, bb_f, f_c, psi_rad_per_hz=psi, target_fs_hz=target_fs
                    )
                    f_a, t_a, psd_r, cf_a, coh_r = _compute_stft_and_coh(z_raw, fs_bb, f_c, half_span_hz)
                    _, _, psd_c, _, coh_c = _compute_stft_and_coh(z_cor, fs_bb, f_c, half_span_hz)

                    subpeaks = _detect_resolved_subpeaks(f_a, psd_c, min_sep_hz=75.0, snr_db_min=6.0)
                    tr_main, snr_main = _track_dominant_ridge(f_a, psd_c, subpeaks[0], half_win_hz=95.0)

                    harm_data[h] = {
                        "f_center": f_c,
                        "freqs": f_a,
                        "times": t_a,
                        "psd_raw": psd_r,
                        "psd_corr": psd_c,
                        "coh_freqs": cf_a,
                        "coh_raw": coh_r,
                        "coh_corr": coh_c,
                        "subpeaks": subpeaks,
                        "track_main": tr_main,
                        "snr_main": snr_main,
                    }

                t_arr = harm_data[387]["times"]
                dt_s = float(np.median(np.diff(t_arr)))
                tm = t_arr >= t_start
                if int(np.sum(tm)) < 30:
                    tm = np.ones(len(t_arr), dtype=bool)
                t_s = t_arr[tm]

                # 折算到基频的残余频漂 Δf_h(t) / h
                df_rev = {}
                amp_band = {}
                f_band = {}
                fft_curves = {}
                for h in (385, 386, 387):
                    tr = harm_data[h]["track_main"][tm]
                    tr0 = tr - float(np.mean(tr))
                    df_rev[h] = tr0 / float(h)
                    ff_h, amp_h = _fft_amp(tr0, dt_s)
                    fft_curves[h] = (ff_h, amp_h)
                    fp, ap = _band_peak_info(ff_h, amp_h, 2.35, 3.05)
                    f_band[h], amp_band[h] = fp, ap

                r_387_386 = float(np.corrcoef(df_rev[387], df_rev[386])[0, 1])
                r_387_385 = float(np.corrcoef(df_rev[387], df_rev[385])[0, 1])
                ratio_387_386 = float(amp_band[387] / max(amp_band[386], 1e-9))
                ratio_387_385 = float(amp_band[387] / max(amp_band[385], 1e-9))

                # 同发多峰相位鉴别（检查 h=387 劈开的多根 209Bi80+ 细线）
                sp387 = harm_data[387]["subpeaks"]
                n_sub_387 = len(sp387)
                sub_sep_hz = np.nan
                sub_phase_deg = np.nan
                sub_corr = np.nan
                tr_sub2 = None
                if n_sub_387 >= 2:
                    f_left, f_right = min(sp387[:4]), max(sp387[:4])
                    sub_sep_hz = float(f_right - f_left)
                    tr_l, _ = _track_dominant_ridge(harm_data[387]["freqs"], harm_data[387]["psd_corr"], f_left, half_win_hz=60.0)
                    tr_r, _ = _track_dominant_ridge(harm_data[387]["freqs"], harm_data[387]["psd_corr"], f_right, half_win_hz=60.0)
                    tr_sub2 = (f_left, tr_l, f_right, tr_r)
                    sub_corr = float(np.corrcoef(tr_l[tm] - np.mean(tr_l[tm]), tr_r[tm] - np.mean(tr_r[tm]))[0, 1])
                    sub_phase_deg = _cross_phase_deg_in_band(tr_l[tm], tr_r[tm], dt_s, 2.35, 3.05)

                npz_rel = ""
                if save_npz and out_npz_dir:
                    seq_sub = f"{seq_curr:04d}"
                    os.makedirs(os.path.join(out_npz_dir, seq_sub), exist_ok=True)
                    out_npz = os.path.join(out_npz_dir, seq_sub, f"{stem}_209Bi_3harm.npz")
                    payload = {"drift_times": drift_t, "drift_delta": drift_delta}
                    for h in (385, 386, 387):
                        payload[f"h{h}_frequencies"] = harm_data[h]["freqs"]
                        payload[f"h{h}_times"] = harm_data[h]["times"]
                        payload[f"h{h}_psd_raw"] = harm_data[h]["psd_raw"]
                        payload[f"h{h}_psd_corr"] = harm_data[h]["psd_corr"]
                        payload[f"h{h}_track_corr"] = harm_data[h]["track_main"]
                    np.savez_compressed(out_npz, **payload)
                    npz_rel = f"{seq_sub}/{stem}_209Bi_3harm.npz"

                if make_plots and out_fig_dir:
                    png_path = os.path.join(out_fig_dir, f"209Bi_3harm_{stem}.png")
                    _plot_three_harmonics_figure(
                        stem=stem,
                        harm_data=harm_data,
                        t_s=t_s,
                        tm=tm,
                        df_rev=df_rev,
                        fft_curves=fft_curves,
                        r_387_386=r_387_386,
                        r_387_385=r_387_385,
                        ratio_387_386=ratio_387_386,
                        ratio_387_385=ratio_387_385,
                        tr_sub2=tr_sub2,
                        sub_phase_deg=sub_phase_deg,
                        sub_corr=sub_corr,
                        out_png=png_path,
                        dpi=dpi,
                    )

                results.append(
                    {
                        "stem": stem,
                        "seq_curr": seq_curr,
                        "n_sub_h387": n_sub_387,
                        "h385_snr": round(harm_data[385]["snr_main"], 1),
                        "h386_snr": round(harm_data[386]["snr_main"], 1),
                        "h387_snr": round(harm_data[387]["snr_main"], 1),
                        "h387_std_hz": round(float(np.std(harm_data[387]["track_main"][tm])), 2),
                        "h385_f_band_hz": round(f_band[385], 3),
                        "h385_a_band_hz": round(amp_band[385], 2),
                        "h386_f_band_hz": round(f_band[386], 3),
                        "h386_a_band_hz": round(amp_band[386], 2),
                        "h387_f_band_hz": round(f_band[387], 3),
                        "h387_a_band_hz": round(amp_band[387], 2),
                        "r_387_386": round(r_387_386, 4),
                        "r_387_385": round(r_387_385, 4),
                        "amp_ratio_387_386": round(ratio_387_386, 3),
                        "amp_ratio_387_385": round(ratio_387_385, 3),
                        "sub_sep_hz": round(sub_sep_hz, 1) if np.isfinite(sub_sep_hz) else "",
                        "sub_corr": round(sub_corr, 4) if np.isfinite(sub_corr) else "",
                        "sub_phase_deg": round(sub_phase_deg, 1) if np.isfinite(sub_phase_deg) else "",
                        "filter_bands_hz": job["filter_bands_hz"],
                        "npz_rel": npz_rel,
                        "status": "ok",
                    }
                )
            except Exception as exc:
                results.append({"stem": stem, "seq_curr": seq_curr, "status": f"err: {exc}"})
    finally:
        cache.close_all()

    return results


def _plot_three_harmonics_figure(
    stem: str,
    harm_data: dict,
    t_s: np.ndarray,
    tm: np.ndarray,
    df_rev: dict,
    fft_curves: dict,
    r_387_386: float,
    r_387_385: float,
    ratio_387_386: float,
    ratio_387_385: float,
    tr_sub2,
    sub_phase_deg: float,
    sub_corr: float,
    out_png: str,
    dpi: int = 135,
) -> None:
    plt.rcParams["axes.unicode_minus"] = False
    fig = plt.figure(figsize=(16.0, 11.2), dpi=dpi, constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.2, 1.05, 1.05])

    # Row 1: h=385, 386, 387 修正后局部瀑布图
    for col_i, h in enumerate((385, 386, 387)):
        ax = fig.add_subplot(gs[0, col_i])
        hd = harm_data[h]
        cor_db = 10.0 * np.log10(np.maximum(hd["psd_corr"], 1e-30))
        vmin, vmax = float(np.percentile(cor_db, 15)), float(np.percentile(cor_db, 99.8))
        f_rel = hd["freqs"] - hd["f_center"]
        ext = [float(f_rel[0]), float(f_rel[-1]), float(hd["times"][0]), float(hd["times"][-1])]
        ax.imshow(cor_db, aspect="auto", origin="lower", extent=ext, vmin=vmin, vmax=vmax, cmap="viridis")
        ax.plot(hd["track_main"][tm] - hd["f_center"], t_s, color="#ffeb3b", lw=0.9, ls="--", alpha=0.85, label="Tracked Main")
        ax.set_title(f"h={h} After De-jittering (f0={hd['f_center']*1e-6:.4f} MHz, sub={len(hd['subpeaks'])})", fontsize=9.8)
        ax.set_xlabel("f - f0 (Hz)")
        if col_i == 0:
            ax.set_ylabel("Time (s)")
        ax.legend(fontsize=7.5, loc="upper right")

    # Row 2 (左 2 列): 跨谐波折算至基频的瞬时频漂 Δf_h(t)/h 叠合验证
    ax_rev = fig.add_subplot(gs[1, :2])
    ax_rev.plot(t_s, df_rev[387] * 1e3, color=COL_H387, lw=1.4, alpha=0.95, label="h=387: Δf/387 (mHz)")
    ax_rev.plot(t_s, df_rev[386] * 1e3, color=COL_H386, lw=1.2, ls="--", alpha=0.90, label=f"h=386: Δf/386 (r={r_387_386:+.3f})")
    ax_rev.plot(t_s, df_rev[385] * 1e3, color=COL_H385, lw=1.1, ls=":", alpha=0.90, label=f"h=385: Δf/385 (r={r_387_385:+.3f})")
    ax_rev.axhline(0.0, color="gray", ls=":", lw=0.7)
    ax_rev.set_title(
        f"Cross-Harmonic Scaling: Δf_h(t)/h Overlap | Amp Ratios(2.4–3.0Hz): "
        f"A387/A386={ratio_387_386:.2f} (th=1.003), A387/A385={ratio_387_385:.2f} (th=1.005)",
        fontsize=9.6,
    )
    ax_rev.set_xlabel("Time (s)")
    ax_rev.set_ylabel("Scaled Δf_rev(t) (mHz)")
    ax_rev.grid(True, alpha=0.3)
    ax_rev.legend(fontsize=8.2, loc="upper right", ncol=3)

    # Row 2 (右 1 列): h=387 同发多峰相位鉴别（四极铁 vs 六极铁）
    ax_sub = fig.add_subplot(gs[1, 2])
    if tr_sub2 is not None:
        f_l, tr_l, f_r, tr_r = tr_sub2
        ax_sub.plot(t_s, tr_l[tm] - np.mean(tr_l[tm]), color=COL_H387, lw=1.35, label=f"Left ({f_l - harm_data[387]['f_center']:+.0f} Hz)")
        ax_sub.plot(t_s, tr_r[tm] - np.mean(tr_r[tm]), color=COL_SUB2, lw=1.25, ls="--", label=f"Right ({f_r - harm_data[387]['f_center']:+.0f} Hz)")
        ax_sub.set_title(f"h=387 Multi-Ion Phase (r={sub_corr:+.3f}, Δφ={sub_phase_deg:+.1f}°)", fontsize=9.8)
    else:
        tr_m = harm_data[387]["track_main"][tm]
        ax_sub.plot(t_s, tr_m - np.mean(tr_m), color=COL_H387, lw=1.35, label="Single h=387 peak")
        ax_sub.set_title("h=387 Single Peak Residual (No Resolved Sibling)", fontsize=9.8)
    ax_sub.set_xlabel("Time (s)")
    ax_sub.set_ylabel("Δf (Hz)")
    ax_sub.grid(True, alpha=0.3)
    ax_sub.legend(fontsize=7.8, loc="upper right")

    # Row 3 (通栏): 三谐波 0–12 Hz FFT 调制谱对比
    ax_fft = fig.add_subplot(gs[2, :])
    ax_fft.axvspan(2.35, 3.05, color="#ff9800", alpha=0.14, label="Locked 2.695±0.21 Hz Band")
    for h, col, ls in ((387, COL_H387, "-"), (386, COL_H386, "--"), (385, COL_H385, "-.")):
        ff_h, amp_h = fft_curves[h]
        ax_fft.plot(ff_h, amp_h, color=col, lw=1.55 if h == 387 else 1.35, ls=ls, label=f"209Bi80+ h={h}")
    ax_fft.set_xlim(0.0, 12.0)
    ax_fft.set_title("Modulation Amplitude Spectrum (0–12 Hz) Across Three Harmonics of Primary Beam 209Bi80+", fontsize=10.2)
    ax_fft.set_xlabel("Modulation Frequency (Hz)")
    ax_fft.set_ylabel("Peak Sine Amplitude (Hz)")
    ax_fft.grid(True, alpha=0.3)
    ax_fft.legend(fontsize=8.5, loc="upper right", ncol=4)

    fig.suptitle(f"209Bi80+ Three-Harmonic (h=385, 386, 387) Verification — {stem}", fontsize=12.5, fontweight="bold")
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="复用 v7 共模轨迹批量验证主束 209Bi80+ 三谐波 (h=385, 386, 387)")
    parser.add_argument("--out-dir", required=True, help="run_refine.py 输出目录（含 _refine_summary.csv 与 stft_npz/）")
    parser.add_argument("--data-dir", required=True, help="原始 .data 文件目录")
    parser.add_argument("--prefix", default="PY84ch1", help="原始 .data 文件前缀（默认 PY84ch1）")
    parser.add_argument("--res-dir", default="", help="本脚本结果输出目录（默认 <out-dir>/bi209_harmonics）")
    parser.add_argument("--f-h385", type=float, default=307633500.0, help="209Bi80+ h=385 中心频率 (Hz)")
    parser.add_argument("--f-h386", type=float, default=308432500.0, help="209Bi80+ h=386 中心频率 (Hz)")
    parser.add_argument("--f-h387", type=float, default=309231500.0, help="209Bi80+ h=387 中心频率 (Hz)")
    parser.add_argument("--half-span-hz", type=float, default=2000.0, help="每谐波解调半宽 (Hz，默认 ±2000)")
    parser.add_argument("--t-start", type=float, default=0.45, help="稳态分析起始时刻 (s)")
    parser.add_argument("--workers", type=int, default=4, help="并行进程数（按 .data 序号分组）")
    parser.add_argument("--max-jobs", type=int, default=0, help="最多处理多少次注入（0=全部）")
    parser.add_argument("--no-plots", action="store_true", help="仅导出统计 CSV，不画 PNG")
    parser.add_argument("--save-npz", action="store_true", help="同时保存三谐波便携 .npz")
    parser.add_argument("--dpi", type=int, default=135, help="输出 PNG 分辨率")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    res_dir = os.path.abspath(args.res_dir) if args.res_dir else os.path.join(out_dir, "bi209_harmonics")
    fig_dir = os.path.join(res_dir, "plots")
    npz_dir = os.path.join(res_dir, "npz")
    os.makedirs(res_dir, exist_ok=True)
    if not args.no_plots:
        os.makedirs(fig_dir, exist_ok=True)
    if args.save_npz:
        os.makedirs(npz_dir, exist_ok=True)

    jobs = _discover_jobs_from_out_dir(out_dir)
    if args.max_jobs > 0:
        jobs = jobs[: args.max_jobs]
    if not jobs:
        print(f"[ERR] 未在 {out_dir} 下找到可复用的注入 drift .npz")
        return

    grouped: Dict[int, List[dict]] = defaultdict(list)
    for j in jobs:
        grouped[j["seq_curr"]].append(j)

    harmonics_cfg = {385: args.f_h385, 386: args.f_h386, 387: args.f_h387}
    print(
        f"[INFO] 209Bi80+ 三谐波验证 | 待处理={len(jobs)} 枪 ({len(grouped)} 个 .data 文件) | "
        f"workers={args.workers} | h385={args.f_h385/1e6:.4f}, h386={args.f_h386/1e6:.4f}, h387={args.f_h387/1e6:.4f} MHz"
    )

    all_rows: List[dict] = []
    if args.workers <= 1:
        for seq_curr, g_jobs in sorted(grouped.items()):
            rows = _process_seq_group(
                seq_curr, g_jobs, args.data_dir, args.prefix, harmonics_cfg,
                args.half_span_hz, args.t_start, fig_dir, npz_dir,
                args.save_npz, not args.no_plots, args.dpi,
            )
            all_rows.extend(rows)
            print(f"  [seq {seq_curr:04d}] 完成 {len(rows)} 枪")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(
                    _process_seq_group,
                    seq_curr, g_jobs, args.data_dir, args.prefix, harmonics_cfg,
                    args.half_span_hz, args.t_start, fig_dir, npz_dir,
                    args.save_npz, not args.no_plots, args.dpi,
                ): seq_curr
                for seq_curr, g_jobs in sorted(grouped.items())
            }
            for fut in as_completed(futs):
                seq_curr = futs[fut]
                rows = fut.result()
                all_rows.extend(rows)
                print(f"  [seq {seq_curr:04d}] 完成 {len(rows)} 枪")

    all_rows.sort(key=lambda r: r.get("stem", ""))
    ok_rows = [r for r in all_rows if r.get("status") == "ok"]
    if ok_rows:
        csv_path = os.path.join(res_dir, "_209Bi_harmonics_summary.csv")
        fieldnames = list(ok_rows[0].keys())
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_rows)
        print(f"\n[DONE] 成功 {len(ok_rows)}/{len(all_rows)} 枪 | 汇总表已保存至: {csv_path}")
    else:
        print(f"[WARN] 无成功记录，错误示例: {all_rows[:3]}")


if __name__ == "__main__":
    main()
