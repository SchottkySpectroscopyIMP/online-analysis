#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
offline_refine/analyze_raw_df_demo.py
零算法依赖验证脚本：直接读取 plot_wide_window_compare.py (--save-wide-npz) 生成的 *_wide.npz，
从“未修正原始 STFT (psd_arrays_raw)”盲追踪各离子瞬时频率，计算峰位差 Δf_raw(t) 与其 FFT 调制谱，
并与修正后峰位差 Δf_corr(t) 及共模轨迹 dF_cm(t) 交叉对比。

自动兼容两种拓扑：
  1. 双 Au(0)+ + Hg(0)+（如 0075_trigger_8）：同步校验 Au1-Au2 与 Hg-Au2 的相位锁相与主频；
  2. 单 Au(0)+ + Hg(0)+（常规注入）：直接对比 RAW/CORR 的 Hg-Au 及其与 dF_cm(t) 的独立性。
"""

import argparse
import csv
import glob
import os
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


# 高对比度冷暖配色（白底清晰、全子图语义统一）
COL_AU_DIFF = "#0057b8"   # 皇家蓝（冷色，与亮橙形成最强互补对比）
COL_HG_DIFF = "#e67e00"   # 亮琥珀橙（暖色）
COL_REF_AU  = "#00acc1"   # 青蓝（笔直参考线）
COL_CORR    = "#1f1f1f"   # 深炭黑虚线（修正后对照）
COL_CM      = "#78909c"   # 低饱和灰蓝（背景共模 dF_cm）


def _parabolic_peak(f_arr: np.ndarray, y_arr: np.ndarray, idx: int) -> float:
    if 0 < idx < len(y_arr) - 1:
        ym, y0, yp = float(y_arr[idx - 1]), float(y_arr[idx]), float(y_arr[idx + 1])
        denom = ym - 2.0 * y0 + yp
        if denom < -1e-30:
            off = float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5))
            return float(f_arr[idx]) + off * float(f_arr[1] - f_arr[0])
    return float(f_arr[idx])


def _track_band_centroid(
    freqs: np.ndarray,
    psd: np.ndarray,
    f_lo: float,
    f_hi: float,
    half_win: float = 120.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """完全仅基于传入 psd 矩阵追踪单频带质心轨迹，同时返回逐帧峰值信噪比。"""
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    f_sub = freqs[mask]
    p_sub = psd[:, mask]
    log_sm = gaussian_filter1d(np.log10(np.maximum(p_sub, 1e-30)), sigma=2.2, axis=1)
    bg_med = np.median(psd, axis=1)
    n_t = psd.shape[0]

    f_cent = np.zeros(n_t, dtype=np.float64)
    snr = np.zeros(n_t, dtype=np.float64)
    for t in range(n_t):
        k = int(np.argmax(log_sm[t]))
        fc0 = float(f_sub[k])
        snr[t] = float(np.max(p_sub[t]) / max(bg_med[t], 1e-30))
        m = np.abs(f_sub - fc0) <= half_win
        w = np.maximum(p_sub[t, m] - 3.0 * bg_med[t], 0.0)
        if np.sum(w) > 0:
            f_cent[t] = float(np.sum(f_sub[m] * w) / np.sum(w))
        else:
            f_cent[t] = _parabolic_peak(f_sub, np.log10(np.maximum(p_sub[t], 1e-30)), k)
    return f_cent, snr


def _track_single_ridge(
    freqs: np.ndarray,
    psd: np.ndarray,
    f_lo: float,
    f_hi: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """完全仅基于传入 psd 矩阵追踪单条窄峰脊线（带轻度帧间连续性）。"""
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    f_sub = freqs[mask]
    p_sub = psd[:, mask]
    log_sub = np.log10(np.maximum(p_sub, 1e-30))
    bg_med = np.median(psd, axis=1)
    n_t = psd.shape[0]

    out = np.zeros(n_t, dtype=np.float64)
    snr = np.zeros(n_t, dtype=np.float64)
    prev = None
    for t in range(n_t):
        y = log_sub[t]
        if prev is not None:
            k = int(np.argmax(y - 5e-5 * ((f_sub - prev) ** 2)))
        else:
            k = int(np.argmax(y))
        out[t] = _parabolic_peak(f_sub, y, k)
        snr[t] = float(p_sub[t, k] / max(bg_med[t], 1e-30))
        prev = out[t]
    return out, snr


def _track_two_ridges_simultaneous(
    freqs: np.ndarray,
    psd: np.ndarray,
    f_lo: float,
    f_hi: float,
    sep_lo: float,
    sep_hi: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    完全不使用 drift_delta：在每一帧内全局搜索满足 sep_lo <= f2 - f1 <= sep_hi
    的最优双峰组合，并做 3 点抛物线亚像素精修。
    """
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    f_sub = freqs[mask]
    log_sub = np.log10(np.maximum(psd[:, mask], 1e-30))
    n_t, n_k = log_sub.shape
    df_b = float(f_sub[1] - f_sub[0])
    d_min = max(1, int(round(sep_lo / df_b)))
    d_max = max(d_min + 1, int(round(sep_hi / df_b)))

    f1 = np.zeros(n_t, dtype=np.float64)
    f2 = np.zeros(n_t, dtype=np.float64)
    for t in range(n_t):
        y = log_sub[t]
        best_s = -1e18
        best_pair = (0, min(d_min, n_k - 1))
        for k1 in range(0, n_k - d_min):
            k2_lo = k1 + d_min
            k2_hi = min(n_k, k1 + d_max + 1)
            scores = y[k1] + y[k2_lo:k2_hi]
            j = int(np.argmax(scores))
            if scores[j] > best_s:
                best_s = float(scores[j])
                best_pair = (k1, k2_lo + j)
        f1[t] = _parabolic_peak(f_sub, y, best_pair[0])
        f2[t] = _parabolic_peak(f_sub, y, best_pair[1])
    return f1, f2


def _detect_au_topology(
    freqs: np.ndarray,
    psd_corr: np.ndarray,
    t_mask: np.ndarray,
    au_lo: float,
    au_hi: float,
) -> List[float]:
    """在修正后平均谱的 Au(0)+ 频带内检测有几条独立亮峰（1 条或 2 条）。"""
    mask = (freqs >= au_lo) & (freqs <= au_hi)
    f_sub = freqs[mask]
    avg_db = 10.0 * np.log10(np.maximum(np.mean(psd_corr[t_mask][:, mask], axis=0), 1e-30))
    med_db = float(np.median(10.0 * np.log10(np.maximum(np.mean(psd_corr[t_mask], axis=0), 1e-30))))
    df_b = float(f_sub[1] - f_sub[0])
    pks, _ = find_peaks(avg_db, height=med_db + 7.0, prominence=4.0, distance=int(round(120.0 / df_b)))
    if len(pks) == 0:
        return []
    # 取最强的最多 2 条并按频率升序排列
    top = np.sort(pks[np.argsort(avg_db[pks])[-2:]])
    return [float(f_sub[k]) for k in top]


def _fft_amplitude_spectrum(sig: np.ndarray, dt_s: float) -> Tuple[np.ndarray, np.ndarray]:
    y = sig - float(np.mean(sig))
    win = np.hanning(len(y))
    nfft = max(4096, 1 << int(np.ceil(np.log2(len(y) * 8))))
    spec = np.abs(np.fft.rfft(y * win, n=nfft))
    ff = np.fft.rfftfreq(nfft, d=dt_s)
    amp = 2.0 * spec / float(np.sum(win))
    return ff, amp


def _top_mod_peaks(ff: np.ndarray, amp: np.ndarray, f_min: float = 0.25, f_max: float = 12.0, n: int = 3):
    m = (ff >= f_min) & (ff <= f_max)
    f_s, a_s = ff[m], amp[m]
    if len(f_s) < 5:
        return []
    dist = max(2, int(round(0.25 / max(float(f_s[1] - f_s[0]), 1e-6))))
    pks, _ = find_peaks(a_s, distance=dist)
    if len(pks) == 0:
        return []
    order = pks[np.argsort(a_s[pks])[::-1][:n]]
    return [(float(f_s[k]), float(a_s[k])) for k in order]


def analyze_single_wide_npz(
    npz_path: str,
    out_png: str,
    f_ref_base: float = 309250000.0,
    t_start: float = 0.45,
    au_band: Tuple[float, float] = (309252850.0, 309254050.0),
    hg_band: Tuple[float, float] = (309255800.0, 309256850.0),
    dpi: int = 140,
) -> Optional[dict]:
    stem = os.path.splitext(os.path.basename(npz_path))[0].replace("_wide", "")
    with np.load(npz_path, allow_pickle=False) as d:
        freqs = np.asarray(d["frequencies"], dtype=np.float64)
        times = np.asarray(d["times"], dtype=np.float64)
        psd_corr = np.asarray(d["psd_arrays"], dtype=np.float64)
        psd_raw = np.asarray(d["psd_arrays_raw"], dtype=np.float64)
        drift_t = np.asarray(d["drift_times"], dtype=np.float64)
        drift_delta = np.asarray(d["drift_delta"], dtype=np.float64)

    dt = float(np.median(np.diff(times)))
    t_mask = times >= t_start
    if int(np.sum(t_mask)) < 30:
        t_mask = np.ones(len(times), dtype=bool)
    t_s = times[t_mask]

    f_center = 0.5 * (freqs[0] + freqs[-1])
    df_cm = np.interp(times, drift_t, drift_delta * f_center)
    cm_s = df_cm[t_mask]

    # 检测 Au(0)+ 频带内是双峰还是单峰，以及 Hg(0)+ 是否存在
    au_peaks = _detect_au_topology(freqs, psd_corr, t_mask, au_band[0], au_band[1])
    if not au_peaks:
        print(f"[SKIP] {stem}: Au(0)+ 频带内未检出显著亮峰")
        return None

    f_hg_raw, snr_hg = _track_band_centroid(freqs, psd_raw, hg_band[0], hg_band[1], half_win=120.0)
    f_hg_cor, _ = _track_band_centroid(freqs, psd_corr, hg_band[0] + 150.0, hg_band[1] - 150.0, half_win=120.0)
    has_hg = float(np.median(snr_hg[t_mask])) > 4.0

    is_dual_au = len(au_peaks) == 2 and (120.0 <= (au_peaks[1] - au_peaks[0]) <= 450.0)

    if is_dual_au:
        sep = au_peaks[1] - au_peaks[0]
        sep_lo, sep_hi = max(100.0, sep - 80.0), sep + 80.0
        f_au1_raw, f_au2_raw = _track_two_ridges_simultaneous(freqs, psd_raw, au_band[0], au_band[1], sep_lo, sep_hi)
        f_au1_cor, f_au2_cor = _track_two_ridges_simultaneous(
            freqs, psd_corr, au_peaks[0] - 160.0, au_peaks[1] + 160.0, sep_lo, sep_hi
        )
        # 自动选更笔直的一条 Au 峰作为参考峰（标准差更小者）
        if np.std(f_au2_cor[t_mask]) <= np.std(f_au1_cor[t_mask]):
            au_ref_raw, au_ref_cor, ref_lbl = f_au2_raw, f_au2_cor, "Au2"
            au_wig_raw, au_wig_cor, wig_lbl = f_au1_raw, f_au1_cor, "Au1"
        else:
            au_ref_raw, au_ref_cor, ref_lbl = f_au1_raw, f_au1_cor, "Au1"
            au_wig_raw, au_wig_cor, wig_lbl = f_au2_raw, f_au2_cor, "Au2"

        d_au_raw = (au_wig_raw - au_ref_raw)[t_mask]
        d_au_cor = (au_wig_cor - au_ref_cor)[t_mask]
        d_hg_raw = (f_hg_raw - au_ref_raw)[t_mask] if has_hg else None
        d_hg_cor = (f_hg_cor - au_ref_cor)[t_mask] if has_hg else None
        primary_raw = d_au_raw
        primary_lbl = f"RAW Δf({wig_lbl} - {ref_lbl})"
    else:
        if not has_hg:
            print(f"[SKIP] {stem}: 仅检出单条 Au(0)+ 且无 Hg(0)+，无法构建峰位差")
            return None
        f_au_raw, _ = _track_single_ridge(freqs, psd_raw, au_band[0], au_band[1])
        f_au_cor, _ = _track_single_ridge(freqs, psd_corr, au_peaks[0] - 180.0, au_peaks[0] + 180.0)
        d_hg_raw = (f_hg_raw - f_au_raw)[t_mask]
        d_hg_cor = (f_hg_cor - f_au_cor)[t_mask]
        d_au_raw, d_au_cor = None, None
        primary_raw = d_hg_raw
        primary_lbl = "RAW Δf(Hg - Au)"

    # 计算 FFT 调制谱
    ff_cm, amp_cm = _fft_amplitude_spectrum(cm_s, dt)
    ff_pri, amp_pri = _fft_amplitude_spectrum(primary_raw, dt)
    top_pri = _top_mod_peaks(ff_pri, amp_pri, f_min=0.25, f_max=12.0, n=3)
    top_hg = []
    if d_hg_raw is not None:
        ff_hg, amp_hg = _fft_amplitude_spectrum(d_hg_raw, dt)
        top_hg = _top_mod_peaks(ff_hg, amp_hg, f_min=0.25, f_max=12.0, n=3)

    # --- 绘图 ---
    plt.rcParams["axes.unicode_minus"] = False
    fig = plt.figure(figsize=(15.5, 11.5), dpi=dpi, constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.15, 1.05])

    # Panel 1a: Raw STFT + 盲追踪轨迹
    ax0 = fig.add_subplot(gs[0, 0])
    raw_db = 10.0 * np.log10(np.maximum(psd_raw, 1e-30))
    cor_db = 10.0 * np.log10(np.maximum(psd_corr, 1e-30))
    vmin, vmax = float(np.percentile(raw_db, 15)), float(np.percentile(cor_db, 99.8))
    f_khz = (freqs - f_ref_base) * 1e-3
    ext = [float(f_khz[0]), float(f_khz[-1]), float(times[0]), float(times[-1])]
    ax0.imshow(raw_db, aspect="auto", origin="lower", extent=ext, vmin=vmin, vmax=vmax, cmap="viridis")
    if is_dual_au:
        ax0.plot((au_wig_raw[t_mask] - f_ref_base) * 1e-3, t_s, color="#ff4d4d", lw=1.0, ls="--", label=f"Raw {wig_lbl}")
        ax0.plot((au_ref_raw[t_mask] - f_ref_base) * 1e-3, t_s, color="#00e5ff", lw=1.0, ls="--", label=f"Raw {ref_lbl} (ref)")
    else:
        ax0.plot((f_au_raw[t_mask] - f_ref_base) * 1e-3, t_s, color="#00e5ff", lw=1.0, ls="--", label="Raw Au(0)+")
    if has_hg:
        ax0.plot((f_hg_raw[t_mask] - f_ref_base) * 1e-3, t_s, color="#ffd54f", lw=1.0, ls="--", label="Raw Hg(0)+")
    ax0.set_xlim(max(ext[0], 2.7), min(ext[1], 7.0))
    ax0.set_title("1a. Raw Uncorrected STFT + Blindly Tracked Trajectories")
    ax0.set_xlabel(f"f - {f_ref_base*1e-6:.3f} MHz (kHz)")
    ax0.set_ylabel("Time (s)")
    ax0.legend(fontsize=8, loc="upper right")

    # Panel 1b: 未修正原始瞬时频率叠画
    ax1 = fig.add_subplot(gs[0, 1])
    if is_dual_au:
        ax1.plot(t_s, au_ref_raw[t_mask] - np.mean(au_ref_raw[t_mask]), color=COL_REF_AU, lw=1.1, alpha=0.9, label=f"Raw {ref_lbl} (ref)")
        ax1.plot(t_s, au_wig_raw[t_mask] - np.mean(au_wig_raw[t_mask]), color=COL_AU_DIFF, lw=1.05, alpha=0.88, label=f"Raw {wig_lbl}")
    else:
        ax1.plot(t_s, f_au_raw[t_mask] - np.mean(f_au_raw[t_mask]), color=COL_AU_DIFF, lw=1.1, alpha=0.9, label="Raw Au(0)+")
    if has_hg:
        ax1.plot(t_s, f_hg_raw[t_mask] - np.mean(f_hg_raw[t_mask]), color=COL_HG_DIFF, lw=1.05, alpha=0.85, label="Raw Hg(0)+")
    ax1.set_title("1b. Uncorrected Instantaneous Frequencies f_raw(t) - <f_raw>")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Relative Freq Shift (Hz)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8, loc="upper right")

    # Panel 2a & 2b
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1], sharex=ax2)

    r_raw_corr = np.nan
    r_cross = np.nan

    if is_dual_au:
        r_raw_corr = float(np.corrcoef(d_au_raw, d_au_cor)[0, 1])
        ax2.plot(t_s, d_au_raw - np.mean(d_au_raw), color=COL_AU_DIFF, lw=1.4, alpha=0.95, zorder=3,
                 label=f"RAW: ({wig_lbl} - {ref_lbl}) [std={np.std(d_au_raw):.1f} Hz]")
        ax2.plot(t_s, d_au_cor - np.mean(d_au_cor), color=COL_CORR, lw=1.1, ls="--", alpha=0.85, zorder=4,
                 label=f"CORR: ({wig_lbl} - {ref_lbl}) [std={np.std(d_au_cor):.1f} Hz]")
        ax2.set_title(f"2a. Uncorrected vs Corrected Diff: {wig_lbl} - {ref_lbl} (r = {r_raw_corr:.3f})")

        if has_hg:
            r_cross = float(np.corrcoef(d_au_raw, d_hg_raw)[0, 1])
            ax3.plot(t_s, d_hg_raw - np.mean(d_hg_raw), color=COL_HG_DIFF, lw=1.4, alpha=0.92, zorder=2,
                     label=f"RAW: (Hg - {ref_lbl}) [std={np.std(d_hg_raw):.1f} Hz]")
            ax3.plot(t_s, d_hg_cor - np.mean(d_hg_cor), color=COL_CORR, lw=1.0, ls="--", alpha=0.72, zorder=3,
                     label=f"CORR: (Hg - {ref_lbl}) [std={np.std(d_hg_cor):.1f} Hz]")
            ax3.plot(t_s, d_au_raw - np.mean(d_au_raw), color=COL_AU_DIFF, lw=1.55, alpha=0.95, zorder=4,
                     label=f"RAW: ({wig_lbl} - {ref_lbl}) [r={r_cross:+.3f}]")
            ax3.set_title(f"2b. Raw (Hg - {ref_lbl}) vs Raw ({wig_lbl} - {ref_lbl}): High-Contrast Phase Sync")
        else:
            r_cm = float(np.corrcoef(cm_s, d_au_raw)[0, 1])
            ax3.plot(t_s, cm_s - np.mean(cm_s), color=COL_CM, lw=1.1, alpha=0.75, label="Common-mode dF_cm(t)")
            ax3.plot(t_s, d_au_raw - np.mean(d_au_raw), color=COL_AU_DIFF, lw=1.4, alpha=0.95,
                     label=f"RAW: ({wig_lbl} - {ref_lbl}) [r_cm={r_cm:+.3f}]")
            ax3.set_title("2b. Raw Peak Diff vs Common-Mode dF_cm(t)")
    else:
        r_raw_corr = float(np.corrcoef(d_hg_raw, d_hg_cor)[0, 1])
        r_cm = float(np.corrcoef(cm_s, d_hg_raw)[0, 1])
        ax2.plot(t_s, d_hg_raw - np.mean(d_hg_raw), color=COL_HG_DIFF, lw=1.4, alpha=0.95, zorder=3,
                 label=f"RAW: (Hg - Au) [std={np.std(d_hg_raw):.1f} Hz]")
        ax2.plot(t_s, d_hg_cor - np.mean(d_hg_cor), color=COL_CORR, lw=1.1, ls="--", alpha=0.85, zorder=4,
                 label=f"CORR: (Hg - Au) [std={np.std(d_hg_cor):.1f} Hz]")
        ax2.set_title(f"2a. Uncorrected vs Corrected Diff: Hg - Au (r = {r_raw_corr:.3f})")

        ax3.plot(t_s, cm_s - np.mean(cm_s), color=COL_CM, lw=1.1, alpha=0.75, zorder=2, label="Common-mode dF_cm(t)")
        ax3.plot(t_s, d_hg_raw - np.mean(d_hg_raw), color=COL_HG_DIFF, lw=1.5, alpha=0.95, zorder=4,
                 label=f"RAW: (Hg - Au) [r_cm={r_cm:+.3f}]")
        ax3.set_title("2b. Raw (Hg - Au) vs Common-Mode dF_cm(t)")

    y_lim_2a = max(60.0, float(np.percentile(np.abs(primary_raw - np.mean(primary_raw)), 99)) * 1.45)
    ax2.set_ylim(-y_lim_2a, y_lim_2a)
    if is_dual_au and has_hg:
        ax3.set_ylim(-y_lim_2a, y_lim_2a)
    for ax in (ax2, ax3):
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Δf(t) - <Δf> (Hz)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.2, loc="upper right")

    # Panel 3: FFT 调制谱
    ax4 = fig.add_subplot(gs[2, :])
    ax4.plot(ff_cm, amp_cm, color=COL_CM, lw=1.2, alpha=0.6, label="Common-mode dF_cm(t)")
    if is_dual_au:
        ax4.plot(ff_pri, amp_pri, color=COL_AU_DIFF, lw=1.8, alpha=0.95, label=f"{primary_lbl} [Algorithm-Free]")
        if has_hg:
            ax4.plot(ff_hg, amp_hg, color=COL_HG_DIFF, lw=1.6, ls="--", alpha=0.95, label=f"RAW Δf(Hg - {ref_lbl}) [Algorithm-Free]")
    else:
        ax4.plot(ff_pri, amp_pri, color=COL_HG_DIFF, lw=1.8, alpha=0.95, label=f"{primary_lbl} [Algorithm-Free]")

    ymax_fft = max(
        float(np.max(amp_cm[ff_cm <= 12.0])),
        float(np.max(amp_pri[ff_pri <= 12.0])),
    ) * 1.25
    for idx_p, (fp, ap) in enumerate(top_pri[:2]):
        ax4.axvline(fp, color="#b71c1c", ls=":", lw=1.0, alpha=0.8)
        ha = "right" if idx_p == 1 and abs(fp - top_pri[0][0]) < 0.8 and fp < top_pri[0][0] else "left"
        ax4.text(fp, ap + 0.06 * ymax_fft, f" {fp:.2f} Hz ", color="#b71c1c", fontsize=9, ha=ha, fontweight="bold")

    ax4.set_xlim(0.0, 12.0)
    ax4.set_ylim(0.0, ymax_fft)
    top_str = ", ".join([f"{f:.2f} Hz (A={a:.1f} Hz)" for f, a in top_pri[:2]])
    ax4.set_title(f"3. FFT Modulation Spectrum (0–12 Hz) | Dominant Raw Δf Peaks: {top_str}")
    ax4.set_xlabel("Modulation Frequency (Hz)")
    ax4.set_ylabel("Peak Sine Amplitude (Hz)")
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=9, loc="upper right")

    fig.suptitle(f"Algorithm-Free Raw Peak Difference Δf_raw(t) — {stem}", fontsize=12.5, fontweight="bold")
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)

    row = {
        "stem": stem,
        "topology": "dual_Au_Hg" if (is_dual_au and has_hg) else ("dual_Au" if is_dual_au else "single_Au_Hg"),
        "raw_diff_std_hz": round(float(np.std(primary_raw)), 2),
        "r_raw_vs_corr": round(r_raw_corr, 4) if np.isfinite(r_raw_corr) else "",
        "r_au_vs_hg": round(r_cross, 4) if np.isfinite(r_cross) else "",
        "f1_hz": round(top_pri[0][0], 3) if len(top_pri) >= 1 else "",
        "a1_hz": round(top_pri[0][1], 2) if len(top_pri) >= 1 else "",
        "f2_hz": round(top_pri[1][0], 3) if len(top_pri) >= 2 else "",
        "a2_hz": round(top_pri[1][1], 2) if len(top_pri) >= 2 else "",
        "png": out_png,
    }
    print(
        f"[OK] {stem} ({row['topology']}) | std={row['raw_diff_std_hz']} Hz | "
        f"r(raw,corr)={row['r_raw_vs_corr']} | top FFT: {top_str} -> {out_png}"
    )
    return row


def main():
    parser = argparse.ArgumentParser(description="从 *_wide.npz 直接提取未修正峰位差 Δf_raw(t) 与 FFT 调制主频")
    parser.add_argument("--wide-npz", default="", help="单个 *_wide.npz 路径")
    parser.add_argument("--wide-dir", default="", help="批量扫描包含 *_wide.npz 的根目录（递归查找）")
    parser.add_argument("--out-dir", default="./raw_df_analysis", help="输出 PNG 与汇总 CSV 目录")
    parser.add_argument("--t-start", type=float, default=0.45, help="分析起始时刻 (s，默认 0.45 跳过衰变瞬态)")
    parser.add_argument("--max-plots", type=int, default=0, help="批量模式下最多处理多少个文件 (0=全部)")
    parser.add_argument("--dpi", type=int, default=140, help="输出图像 DPI")
    args = parser.parse_args()

    if args.wide_npz:
        files = [os.path.abspath(args.wide_npz)]
    elif args.wide_dir:
        files = sorted(glob.glob(os.path.join(os.path.abspath(args.wide_dir), "**", "*_wide.npz"), recursive=True))
    else:
        parser.error("请提供 --wide-npz 或 --wide-dir")

    if args.max_plots > 0:
        files = files[: args.max_plots]

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    summary_rows = []
    for p in files:
        stem = os.path.splitext(os.path.basename(p))[0].replace("_wide", "")
        out_png = os.path.join(out_dir, f"raw_df_{stem}.png")
        res = analyze_single_wide_npz(p, out_png, t_start=args.t_start, dpi=args.dpi)
        if res is not None:
            summary_rows.append(res)

    if summary_rows:
        csv_out = os.path.join(out_dir, "_raw_df_fft_summary.csv")
        with open(csv_out, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\n[DONE] 共完成 {len(summary_rows)} 个事例，主频汇总表已保存至: {csv_out}")


if __name__ == "__main__":
    main()
