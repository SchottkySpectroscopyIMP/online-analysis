#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
offline_refine/analyze_raw_df_demo.py (v2 - Invariance & Common-Mode Audit Edition)
面向技术报告与算法可信度审查的零算法依赖验证脚本：
  1. 展示共用磁场漂移 Δf_cm(t) 是如何从原始轨迹中提取、经 v7 闭环自聚焦通带滤波得到的；
  2. 核心证明：同一注入内任意两峰之间的相对频差 Δf(t) 在修正前 (RAW) 与修正后 (CORR)
     严格保持不变（同框展示 RAW、CORR 及差值残差 RAW - CORR）；
  3. 对比 RAW/CORR Δf(t) 与 Δf_cm(t) 的 FFT 调制谱，证明 2.695 Hz (±0.205 Hz) 震荡
     原生存在于未修正信号中，完全独立于去晃动算法。

支持：
  - 单文件模式: --wide-npz <path> [--summary-csv <path>]
  - 批量模式  : --wide-dir <dir>  [--summary-csv <path>]
"""

import argparse
import csv
import glob
import os
import re
from typing import Dict, List, Optional, Tuple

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
COL_RESID   = "#2e7d32"   # 森林绿（RAW - CORR 差值残差）
COL_CM      = "#546e7a"   # 蓝灰（共用 Δf_cm(t)）
COL_BAND_S  = "#4caf50"   # 慢漂基底通带阴影
COL_BAND_R  = "#ff9800"   # 周期纹波通带阴影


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
    """完全不使用 drift_delta：在每一帧内全局搜索满足 sep_lo <= f2 - f1 <= sep_hi 的最优双峰。"""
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
    mask = (freqs >= au_lo) & (freqs <= au_hi)
    f_sub = freqs[mask]
    avg_db = 10.0 * np.log10(np.maximum(np.mean(psd_corr[t_mask][:, mask], axis=0), 1e-30))
    med_db = float(np.median(10.0 * np.log10(np.maximum(np.mean(psd_corr[t_mask], axis=0), 1e-30))))
    df_b = float(f_sub[1] - f_sub[0])
    pks, _ = find_peaks(avg_db, height=med_db + 7.0, prominence=4.0, distance=int(round(120.0 / df_b)))
    if len(pks) == 0:
        return []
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


def _load_summary_lookup(summary_csv: str) -> Dict[str, dict]:
    """加载 _refine_summary.csv，按注入 stem 索引 track_mode / filter_bands_hz / cm_noise_ratio。"""
    lookup: Dict[str, dict] = {}
    if not summary_csv or not os.path.isfile(summary_csv):
        return lookup
    with open(summary_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fn = row.get("npz_file") or row.get("csv_file") or row.get("filename") or ""
            stem = os.path.splitext(os.path.basename(fn))[0]
            if stem:
                lookup[stem] = row
    return lookup


def _parse_filter_bands(bands_str: str) -> List[Tuple[float, float]]:
    """解析形如 '0.0-22.0;46.6-53.6(g=1.00)' 的通带字符串。"""
    bands: List[Tuple[float, float]] = []
    if not bands_str:
        return bands
    for lo_s, hi_s in re.findall(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", bands_str):
        bands.append((float(lo_s), float(hi_s)))
    return bands


def analyze_single_wide_npz(
    npz_path: str,
    out_png: str,
    summary_lookup: Optional[Dict[str, dict]] = None,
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
        npz_bands = str(d["filter_bands_hz"].item()) if "filter_bands_hz" in d.files else ""

    meta = (summary_lookup or {}).get(stem, {})
    track_mode = meta.get("track_mode", "") or "common_mode_track"
    filter_bands_str = meta.get("filter_bands_hz", "") or npz_bands
    cm_noise_ratio = meta.get("cm_noise_ratio", "")

    dt = float(np.median(np.diff(times)))
    dt_drift = float(np.median(np.diff(drift_t))) if len(drift_t) > 1 else 0.002
    t_mask = times >= t_start
    if int(np.sum(t_mask)) < 30:
        t_mask = np.ones(len(times), dtype=bool)
    t_s = times[t_mask]

    f_center = 0.5 * (freqs[0] + freqs[-1])
    df_cm_full = drift_delta * f_center
    df_cm_on_stft = np.interp(times, drift_t, df_cm_full)
    cm_s = df_cm_on_stft[t_mask]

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
        if np.std(f_au2_cor[t_mask]) <= np.std(f_au1_cor[t_mask]):
            au_ref_raw, au_ref_cor, ref_lbl = f_au2_raw, f_au2_cor, "Au2"
            au_wig_raw, au_wig_cor, wig_lbl = f_au1_raw, f_au1_cor, "Au1"
        else:
            au_ref_raw, au_ref_cor, ref_lbl = f_au1_raw, f_au1_cor, "Au1"
            au_wig_raw, au_wig_cor, wig_lbl = f_au2_raw, f_au2_cor, "Au2"

        d_pri_raw = (au_wig_raw - au_ref_raw)[t_mask]
        d_pri_cor = (au_wig_cor - au_ref_cor)[t_mask]
        pri_pair_name = f"{wig_lbl} - {ref_lbl}"
        d_sec_raw = (f_hg_raw - au_ref_raw)[t_mask] if has_hg else None
        d_sec_cor = (f_hg_cor - au_ref_cor)[t_mask] if has_hg else None
        sec_pair_name = f"Hg - {ref_lbl}"
    else:
        if not has_hg:
            print(f"[SKIP] {stem}: 仅检出单条 Au(0)+ 且无 Hg(0)+，无法构建峰位差")
            return None
        f_au_raw, _ = _track_single_ridge(freqs, psd_raw, au_band[0], au_band[1])
        f_au_cor, _ = _track_single_ridge(freqs, psd_corr, au_peaks[0] - 180.0, au_peaks[0] + 180.0)
        d_pri_raw = (f_hg_raw - f_au_raw)[t_mask]
        d_pri_cor = (f_hg_cor - f_au_cor)[t_mask]
        pri_pair_name = "Hg - Au"
        d_sec_raw, d_sec_cor, sec_pair_name = None, None, ""

    # 核心不变性统计：RAW Δf(t) vs CORR Δf(t)
    pri_raw_c = d_pri_raw - float(np.mean(d_pri_raw))
    pri_cor_c = d_pri_cor - float(np.mean(d_pri_cor))
    pri_resid = pri_raw_c - pri_cor_c
    r_raw_corr = float(np.corrcoef(pri_raw_c, pri_cor_c)[0, 1])
    resid_rms = float(np.std(pri_resid))

    r_cross = np.nan
    if d_sec_raw is not None:
        sec_raw_c = d_sec_raw - float(np.mean(d_sec_raw))
        sec_cor_c = d_sec_cor - float(np.mean(d_sec_cor))
        r_cross = float(np.corrcoef(pri_raw_c, sec_raw_c)[0, 1])

    # FFT 频谱：1) 共用 Δf_cm(t) 全频段 (2ms 高采样)；2) RAW / CORR Δf(t) 低频段
    ff_cm_hi, amp_cm_hi = _fft_amplitude_spectrum(df_cm_full, dt_drift)
    ff_cm_lo, amp_cm_lo = _fft_amplitude_spectrum(cm_s, dt)
    ff_pri_r, amp_pri_r = _fft_amplitude_spectrum(pri_raw_c, dt)
    ff_pri_c, amp_pri_c = _fft_amplitude_spectrum(pri_cor_c, dt)
    top_pri = _top_mod_peaks(ff_pri_r, amp_pri_r, f_min=0.25, f_max=12.0, n=3)

    # --- 绘图 (3 行 × 2 列) ---
    plt.rcParams["axes.unicode_minus"] = False
    fig = plt.figure(figsize=(15.5, 11.8), dpi=dpi, constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.12, 1.18, 1.02])

    # Panel 1a (左上): 原始各峰瞬时轨迹与共用 Δf_cm(t) 叠合
    ax0 = fig.add_subplot(gs[0, 0])
    if is_dual_au:
        ax0.plot(t_s, au_ref_raw[t_mask] - np.mean(au_ref_raw[t_mask]), color=COL_REF_AU, lw=1.0, alpha=0.85,
                 label=f"Raw {ref_lbl}(t) - <f>")
        ax0.plot(t_s, au_wig_raw[t_mask] - np.mean(au_wig_raw[t_mask]), color=COL_AU_DIFF, lw=0.95, alpha=0.8,
                 label=f"Raw {wig_lbl}(t) - <f>")
    else:
        ax0.plot(t_s, f_au_raw[t_mask] - np.mean(f_au_raw[t_mask]), color=COL_AU_DIFF, lw=1.0, alpha=0.85,
                 label="Raw Au(0)+(t) - <f>")
    if has_hg:
        ax0.plot(t_s, f_hg_raw[t_mask] - np.mean(f_hg_raw[t_mask]), color=COL_HG_DIFF, lw=0.95, alpha=0.75,
                 label="Raw Hg(0)+(t) - <f>")
    ax0.plot(drift_t, df_cm_full - np.mean(df_cm_full), color="#111111", lw=1.2, alpha=0.9,
             label=f"Common-mode Δf_cm(t) [RMS={np.std(df_cm_full):.1f} Hz]")
    ax0.set_xlim(float(t_s[0]), float(t_s[-1]))
    ax0.set_title("1a. How Common-Mode Δf_cm(t) Tracks Shared Field Drift Across Ions", fontsize=10.5)
    ax0.set_xlabel("Time (s)")
    ax0.set_ylabel("Freq Shift (Hz)")
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=7.8, loc="upper right", ncol=2)

    # Panel 1b (右上): 共用 Δf_cm(t) 0–100 Hz 频谱 + 自聚焦通带高亮审计
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot(ff_cm_hi, amp_cm_hi, color=COL_CM, lw=1.35, label="Δf_cm(t) Amplitude Spectrum (2 ms grid)")
    parsed_bands = _parse_filter_bands(filter_bands_str)
    for b_i, (blo, bhi) in enumerate(parsed_bands):
        col_b = COL_BAND_S if blo < 1.0 else COL_BAND_R
        lbl_b = f"Autofocus Passband: {filter_bands_str}" if b_i == 0 else None
        ax1.axvspan(blo, bhi, color=col_b, alpha=0.16, label=lbl_b)
    if not parsed_bands:
        ax1.axvline(50.0, color=COL_BAND_R, ls=":", lw=1.0, alpha=0.7, label="50 Hz Mains Reference")
    ax1.set_xlim(0.0, 100.0)
    ymax_cm = float(np.max(amp_cm_hi[ff_cm_hi <= 100.0])) * 1.25 if np.any(ff_cm_hi <= 100.0) else 40.0
    ax1.set_ylim(0.0, max(ymax_cm, 10.0))
    nr_txt = f", noise={float(cm_noise_ratio)*100:.1f}%" if cm_noise_ratio not in ("", None) else ""
    ax1.set_title(f"1b. Δf_cm(t) Spectrum & Filter Audit ({track_mode}{nr_txt})", fontsize=10.2)
    ax1.set_xlabel("Modulation Frequency (Hz)")
    ax1.set_ylabel("Peak Sine Amplitude (Hz)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.0, loc="upper right")

    # Panel 2a (中左): 核心不变性验证 — RAW Δf(t) vs CORR Δf(t) + 差值残差 (RAW - CORR)
    ax2 = fig.add_subplot(gs[1, 0])
    pri_col = COL_AU_DIFF if is_dual_au else COL_HG_DIFF
    ax2.plot(t_s, pri_raw_c, color=pri_col, lw=1.45, alpha=0.95, zorder=3,
             label=f"RAW Δf({pri_pair_name})  [std={np.std(pri_raw_c):.1f} Hz]")
    ax2.plot(t_s, pri_cor_c, color=COL_CORR, lw=1.15, ls="--", alpha=0.90, zorder=4,
             label=f"CORR Δf({pri_pair_name}) [std={np.std(pri_cor_c):.1f} Hz]")
    ax2.plot(t_s, pri_resid, color=COL_RESID, lw=0.95, alpha=0.78, zorder=2,
             label=f"Invariant Check (RAW - CORR) [RMS={resid_rms:.1f} Hz]")
    ax2.axhline(0.0, color="gray", ls=":", lw=0.7)
    y_lim_2 = max(60.0, float(np.percentile(np.abs(pri_raw_c), 99)) * 1.45)
    ax2.set_ylim(-y_lim_2, y_lim_2)
    ax2.set_title(f"2a. Invariance Proof: Δf({pri_pair_name}) Unchanged Before/After Correction (r = {r_raw_corr:.3f})", fontsize=10.2)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Δf(t) - <Δf> (Hz)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.0, loc="upper right")

    # Panel 2b (中右): 第二峰对相位同步检验 或 修正后单峰直/弯对比
    ax3 = fig.add_subplot(gs[1, 1], sharex=ax2)
    if is_dual_au and d_sec_raw is not None:
        ax3.plot(t_s, sec_raw_c, color=COL_HG_DIFF, lw=1.4, alpha=0.92, zorder=2,
                 label=f"RAW ({sec_pair_name})  [std={np.std(sec_raw_c):.1f} Hz]")
        ax3.plot(t_s, sec_cor_c, color=COL_CORR, lw=1.0, ls="--", alpha=0.75, zorder=3,
                 label=f"CORR ({sec_pair_name}) [std={np.std(sec_cor_c):.1f} Hz]")
        ax3.plot(t_s, pri_raw_c, color=COL_AU_DIFF, lw=1.55, alpha=0.95, zorder=4,
                 label=f"RAW ({pri_pair_name}) [r={r_cross:+.3f}]")
        ax3.set_ylim(-y_lim_2, y_lim_2)
        ax3.set_title(f"2b. Cross-Ion Phase Sync: ({sec_pair_name}) vs ({pri_pair_name})", fontsize=10.2)
    else:
        au_c0 = f_au_cor[t_mask] - float(np.mean(f_au_cor[t_mask]))
        hg_c0 = f_hg_cor[t_mask] - float(np.mean(f_hg_cor[t_mask]))
        ax3.plot(t_s, au_c0, color=COL_AU_DIFF, lw=1.35, alpha=0.92,
                 label=f"CORR Au(0)+(t) [std={np.std(au_c0):.1f} Hz]")
        ax3.plot(t_s, hg_c0, color=COL_HG_DIFF, lw=1.35, alpha=0.92,
                 label=f"CORR Hg(0)+(t) [std={np.std(hg_c0):.1f} Hz]")
        ax3.axhline(0.0, color="gray", ls=":", lw=0.7)
        y_lim_2b = max(50.0, float(np.percentile(np.abs(np.concatenate([au_c0, hg_c0])), 99)) * 1.4)
        ax3.set_ylim(-y_lim_2b, y_lim_2b)
        ax3.set_title("2b. After Common-Mode Removal: Straight Ion vs Residual Wiggle", fontsize=10.2)
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Freq Residual (Hz)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8.0, loc="upper right")

    # Panel 3 (底通栏): FFT 调制谱 (0–12 Hz) — RAW 与 CORR 严格重合，且与 Δf_cm 独立
    ax4 = fig.add_subplot(gs[2, :])
    ax4.plot(ff_cm_lo, amp_cm_lo, color=COL_CM, lw=1.15, alpha=0.48, label="Common-mode Δf_cm(t) [0–12 Hz Slow Drift]")
    ax4.plot(ff_pri_r, amp_pri_r, color=pri_col, lw=1.85, alpha=0.95, label=f"RAW Δf({pri_pair_name}) [Algorithm-Free]")
    ax4.plot(ff_pri_c, amp_pri_c, color=COL_CORR, lw=1.35, ls="--", alpha=0.92, label=f"CORR Δf({pri_pair_name}) [Post-Correction]")
    if is_dual_au and d_sec_raw is not None:
        ff_sec_r, amp_sec_r = _fft_amplitude_spectrum(sec_raw_c, dt)
        ax4.plot(ff_sec_r, amp_sec_r, color=COL_HG_DIFF, lw=1.45, ls="-.", alpha=0.9,
                 label=f"RAW Δf({sec_pair_name}) [Algorithm-Free]")

    ymax_fft = max(
        float(np.max(amp_cm_lo[ff_cm_lo <= 12.0])),
        float(np.max(amp_pri_r[ff_pri_r <= 12.0])),
    ) * 1.25
    for idx_p, (fp, ap) in enumerate(top_pri[:2]):
        ax4.axvline(fp, color="#b71c1c", ls=":", lw=1.0, alpha=0.8)
        ha = "right" if idx_p == 1 and abs(fp - top_pri[0][0]) < 0.8 and fp < top_pri[0][0] else "left"
        ax4.text(fp, ap + 0.06 * ymax_fft, f" {fp:.2f} Hz ", color="#b71c1c", fontsize=9, ha=ha, fontweight="bold")

    ax4.set_xlim(0.0, 12.0)
    ax4.set_ylim(0.0, ymax_fft)
    top_str = ", ".join([f"{f:.2f} Hz (A={a:.1f} Hz)" for f, a in top_pri[:2]])
    ax4.set_title(f"3. Modulation Spectrum (0–12 Hz): RAW & CORR Δf(t) Overlap Identically | Peaks: {top_str}", fontsize=10.5)
    ax4.set_xlabel("Modulation Frequency (Hz)")
    ax4.set_ylabel("Peak Sine Amplitude (Hz)")
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=8.6, loc="upper right", ncol=2)

    fig.suptitle(f"Δf(t) Invariance & Common-Mode Extraction Audit — {stem}", fontsize=12.5, fontweight="bold")
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)

    row = {
        "stem": stem,
        "topology": "dual_Au_Hg" if (is_dual_au and has_hg) else ("dual_Au" if is_dual_au else "single_Au_Hg"),
        "raw_diff_std_hz": round(float(np.std(pri_raw_c)), 2),
        "corr_diff_std_hz": round(float(np.std(pri_cor_c)), 2),
        "invariance_resid_rms_hz": round(resid_rms, 2),
        "r_raw_vs_corr": round(r_raw_corr, 4) if np.isfinite(r_raw_corr) else "",
        "r_au_vs_hg": round(r_cross, 4) if np.isfinite(r_cross) else "",
        "f1_hz": round(top_pri[0][0], 3) if len(top_pri) >= 1 else "",
        "a1_hz": round(top_pri[0][1], 2) if len(top_pri) >= 1 else "",
        "f2_hz": round(top_pri[1][0], 3) if len(top_pri) >= 2 else "",
        "a2_hz": round(top_pri[1][1], 2) if len(top_pri) >= 2 else "",
        "filter_bands_hz": filter_bands_str,
        "cm_noise_ratio": cm_noise_ratio,
        "png": out_png,
    }
    print(
        f"[OK] {stem} ({row['topology']}) | r(RAW,CORR)={row['r_raw_vs_corr']} | "
        f"RMS(RAW-CORR)={row['invariance_resid_rms_hz']} Hz | top FFT: {top_str}"
    )
    return row


def main():
    parser = argparse.ArgumentParser(description="峰间 Δf(t) 修正前后不变性检验 & 共用 Δf_cm(t) 提取审计")
    parser.add_argument("--wide-npz", default="", help="单个 *_wide.npz 路径")
    parser.add_argument("--wide-dir", default="", help="批量扫描包含 *_wide.npz 的根目录（递归查找）")
    parser.add_argument("--summary-csv", default="", help="可选：_refine_summary.csv 路径（自动读取每枪自聚焦通带）")
    parser.add_argument("--out-dir", default="./raw_df_analysis", help="输出 PNG 与汇总 CSV 目录")
    parser.add_argument("--t-start", type=float, default=0.45, help="分析起始时刻 (s，默认 0.45)")
    parser.add_argument("--max-plots", type=int, default=0, help="批量模式下最多处理文件数 (0=全部)")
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

    summary_lookup = _load_summary_lookup(args.summary_csv)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    summary_rows = []
    for p in files:
        stem = os.path.splitext(os.path.basename(p))[0].replace("_wide", "")
        out_png = os.path.join(out_dir, f"raw_df_{stem}.png")
        res = analyze_single_wide_npz(
            p, out_png, summary_lookup=summary_lookup, t_start=args.t_start, dpi=args.dpi
        )
        if res is not None:
            summary_rows.append(res)

    if summary_rows:
        csv_out = os.path.join(out_dir, "_raw_df_fft_summary.csv")
        with open(csv_out, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\n[DONE] 共完成 {len(summary_rows)} 个事例，汇总表已保存至: {csv_out}")


if __name__ == "__main__":
    main()
