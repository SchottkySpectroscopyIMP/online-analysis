#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
offline_refine/analyze_raw_df_demo.py (v3 - Universal Invariance & Common-Mode Audit Edition)
普适版零算法依赖验证脚本（自动适配任意频段、任意核素与任意峰数）：
  1. 自动从 *_wide.npz 的修正后宽窗谱中检出全部持续亮峰（自动区分紧邻双峰与独立单峰）；
  2. 自动选取修正后最稳定的峰作为参考峰 Ref，构建主/次峰位差 Δf(t)；
  3. 核心证明：同一注入内两峰之间的相对频差 Δf(t) 在修正前 (RAW) 与修正后 (CORR)
     严格保持不变（同框展示 RAW、CORR 及差值残差 RAW - CORR）；
  4. 对比 RAW/CORR Δf(t) 与共用 Δf_cm(t) 的 FFT 调制谱，定位原生非共模震荡主频。

支持：
  - 单文件模式: --wide-npz <path> [--summary-csv <path>] [--refined-csv <path>]
  - 批量模式  : --wide-dir <dir>  [--summary-csv <path>] [--refined-csv <path>]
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
from scipy.signal import find_peaks


# 高对比度冷暖配色（白底清晰、全子图语义统一）
COL_PRI_DIFF = "#0057b8"   # 皇家蓝（主峰对）
COL_SEC_DIFF = "#e67e00"   # 亮琥珀橙（次峰对）
COL_REF_ION  = "#00acc1"   # 青蓝（基准直峰）
COL_CORR     = "#1f1f1f"   # 深炭黑虚线（修正后对照）
COL_RESID    = "#2e7d32"   # 森林绿（RAW - CORR 差值残差）
COL_CM       = "#546e7a"   # 蓝灰（共用 Δf_cm(t)）
COL_BAND_S   = "#4caf50"   # 慢漂基底通带阴影
COL_BAND_R   = "#ff9800"   # 周期纹波通带阴影
EXTRA_COLORS = ["#8e24aa", "#d81b60", "#00897b", "#6d4c41"]


def _parabolic_peak(f_arr: np.ndarray, y_arr: np.ndarray, idx: int) -> float:
    if 0 < idx < len(y_arr) - 1:
        ym, y0, yp = float(y_arr[idx - 1]), float(y_arr[idx]), float(y_arr[idx + 1])
        denom = ym - 2.0 * y0 + yp
        if denom < -1e-30:
            off = float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5))
            return float(f_arr[idx]) + off * float(f_arr[1] - f_arr[0])
    return float(f_arr[idx])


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
    if len(f_sub) < 3:
        n_t = psd.shape[0]
        return np.full(n_t, 0.5 * (f_lo + f_hi), dtype=np.float64), np.zeros(n_t, dtype=np.float64)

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
        for k1 in range(0, max(1, n_k - d_min)):
            k2_lo = k1 + d_min
            k2_hi = min(n_k, k1 + d_max + 1)
            if k2_lo >= k2_hi:
                continue
            scores = y[k1] + y[k2_lo:k2_hi]
            j = int(np.argmax(scores))
            if scores[j] > best_s:
                best_s = float(scores[j])
                best_pair = (k1, k2_lo + j)
        f1[t] = _parabolic_peak(f_sub, y, best_pair[0])
        f2[t] = _parabolic_peak(f_sub, y, best_pair[1])
    return f1, f2


def _detect_wide_peaks(
    freqs: np.ndarray,
    psd_corr: np.ndarray,
    t_mask: np.ndarray,
    min_sep_hz: float = 110.0,
    min_snr_db: float = 7.0,
    max_peaks: int = 6,
) -> List[float]:
    """在修正后宽窗平均谱上自动检出全部显著持续亮峰，按频率升序返回。"""
    avg_psd = np.mean(psd_corr[t_mask], axis=0)
    avg_db = 10.0 * np.log10(np.maximum(avg_psd, 1e-30))
    med_db = float(np.median(avg_db))
    df_b = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    dist_bins = max(2, int(round(min_sep_hz / max(df_b, 1e-6))))

    pks, _ = find_peaks(
        avg_db,
        height=med_db + min_snr_db,
        prominence=max(3.5, 0.55 * min_snr_db),
        distance=dist_bins,
    )
    if len(pks) == 0:
        return []

    # 按峰高取前 max_peaks 个，再按频率升序排列
    if len(pks) > max_peaks:
        pks = pks[np.argsort(avg_db[pks])[-max_peaks:]]
    pks = np.sort(pks)
    return [_parabolic_peak(freqs, avg_db, int(k)) for k in pks]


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
    with open(summary_csv, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fn = row.get("npz_file") or row.get("csv_file") or row.get("filename") or ""
            stem = os.path.splitext(os.path.basename(fn))[0]
            if stem:
                lookup[stem] = row
    return lookup


def _load_refined_ion_lookup(refined_csv: str) -> Dict[str, List[Tuple[float, str]]]:
    """可选：从 *_refined.csv 加载各注入的 (freq_hz, ion_label) 列表用于自动命名。"""
    lookup: Dict[str, List[Tuple[float, str]]] = {}
    if not refined_csv or not os.path.isfile(refined_csv):
        return lookup
    with open(refined_csv, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fn = (row.get("filename") or "").strip()
            ion = (row.get("ion") or "").strip()
            if not fn or not ion or ion.lower() == "nan":
                continue
            stem = os.path.splitext(os.path.basename(fn))[0]
            f_val = row.get("peak_pos_corr") or row.get("peak_pos") or ""
            try:
                f_hz = float(f_val)
            except ValueError:
                continue
            if np.isfinite(f_hz):
                lookup.setdefault(stem, []).append((f_hz, ion))
    return lookup


def _assign_peak_labels(
    peak_freqs: List[float],
    ion_hints: Optional[List[Tuple[float, str]]] = None,
    match_tol_hz: float = 350.0,
) -> List[str]:
    """根据可选的 refined CSV 离子名自动命名；同名多峰自动编号为 Ion#1, Ion#2；无匹配则命名为 P1, P2..."""
    raw_names: List[str] = []
    for i, fp in enumerate(peak_freqs):
        best_ion = ""
        best_d = match_tol_hz
        if ion_hints:
            for fh, ion_str in ion_hints:
                d = abs(fp - fh)
                if d < best_d:
                    best_d = d
                    best_ion = ion_str
        raw_names.append(best_ion if best_ion else f"P{i + 1}")

    # 若同一离子名对应多个近邻峰（例如双 Au），自动追加序号区分
    counts: Dict[str, int] = {}
    for name in raw_names:
        counts[name] = counts.get(name, 0) + 1
    seen: Dict[str, int] = {}
    final_names: List[str] = []
    for name in raw_names:
        if counts[name] > 1:
            seen[name] = seen.get(name, 0) + 1
            final_names.append(f"{name}#{seen[name]}")
        else:
            final_names.append(name)
    return final_names


def _parse_filter_bands(bands_str: str) -> List[Tuple[float, float]]:
    bands: List[Tuple[float, float]] = []
    if not bands_str:
        return bands
    for lo_s, hi_s in re.findall(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", bands_str):
        bands.append((float(lo_s), float(hi_s)))
    return bands


def _track_all_detected_peaks(
    freqs: np.ndarray,
    psd_raw: np.ndarray,
    psd_corr: np.ndarray,
    peak_freqs: List[float],
    raw_drift_pad_hz: float,
    doublet_max_sep_hz: float = 450.0,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    对检出的所有峰自动分组：
    - 相邻间距 <= doublet_max_sep_hz 的紧邻双峰，采用联合双脊线追踪（防交叉跳锁）；
    - 其余独立峰，采用邻峰保护的自适应单脊线追踪。
    """
    n_p = len(peak_freqs)
    f_min_all, f_max_all = float(freqs[0]), float(freqs[-1])
    raw_tracks: List[np.ndarray] = [np.empty(0)] * n_p
    cor_tracks: List[np.ndarray] = [np.empty(0)] * n_p

    i = 0
    while i < n_p:
        # 检查是否与下一个峰构成紧邻双峰
        if i + 1 < n_p and (peak_freqs[i + 1] - peak_freqs[i]) <= doublet_max_sep_hz:
            fp1, fp2 = peak_freqs[i], peak_freqs[i + 1]
            sep = fp2 - fp1
            sep_lo = max(80.0, sep - 80.0)
            sep_hi = sep + 80.0

            left_gap = (fp1 - peak_freqs[i - 1]) if i > 0 else 1e9
            right_gap = (peak_freqs[i + 2] - fp2) if (i + 2 < n_p) else 1e9

            pad_cor_l = min(180.0, 0.42 * left_gap)
            pad_cor_r = min(180.0, 0.42 * right_gap)
            pad_raw_l = min(raw_drift_pad_hz, 0.45 * left_gap)
            pad_raw_r = min(raw_drift_pad_hz, 0.45 * right_gap)

            r1, r2 = _track_two_ridges_simultaneous(
                freqs, psd_raw,
                max(f_min_all, fp1 - pad_raw_l), min(f_max_all, fp2 + pad_raw_r),
                sep_lo, sep_hi,
            )
            c1, c2 = _track_two_ridges_simultaneous(
                freqs, psd_corr,
                max(f_min_all, fp1 - pad_cor_l), min(f_max_all, fp2 + pad_cor_r),
                sep_lo, sep_hi,
            )
            raw_tracks[i], raw_tracks[i + 1] = r1, r2
            cor_tracks[i], cor_tracks[i + 1] = c1, c2
            i += 2
        else:
            fp = peak_freqs[i]
            left_gap = (fp - peak_freqs[i - 1]) if i > 0 else 1e9
            right_gap = (peak_freqs[i + 1] - fp) if (i + 1 < n_p) else 1e9

            pad_cor_l = min(220.0, 0.42 * left_gap)
            pad_cor_r = min(220.0, 0.42 * right_gap)
            pad_raw_l = min(raw_drift_pad_hz, 0.45 * left_gap)
            pad_raw_r = min(raw_drift_pad_hz, 0.45 * right_gap)

            r_tr, _ = _track_single_ridge(
                freqs, psd_raw, max(f_min_all, fp - pad_raw_l), min(f_max_all, fp + pad_raw_r)
            )
            c_tr, _ = _track_single_ridge(
                freqs, psd_corr, max(f_min_all, fp - pad_cor_l), min(f_max_all, fp + pad_cor_r)
            )
            raw_tracks[i] = r_tr
            cor_tracks[i] = c_tr
            i += 1

    return raw_tracks, cor_tracks


def analyze_single_wide_npz(
    npz_path: str,
    out_png: str,
    summary_lookup: Optional[Dict[str, dict]] = None,
    ion_lookup: Optional[Dict[str, List[Tuple[float, str]]]] = None,
    t_start: float = 0.45,
    min_peak_sep_hz: float = 110.0,
    min_peak_snr_db: float = 7.0,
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

    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.0125
    dt_drift = float(np.median(np.diff(drift_t))) if len(drift_t) > 1 else 0.002
    t_mask = times >= t_start
    if int(np.sum(t_mask)) < 30:
        t_mask = np.ones(len(times), dtype=bool)
    t_s = times[t_mask]

    f_center = 0.5 * (freqs[0] + freqs[-1])
    df_cm_full = drift_delta * f_center
    df_cm_on_stft = np.interp(times, drift_t, df_cm_full)
    cm_s = df_cm_on_stft[t_mask]

    # 1. 全宽窗自动检出所有持续亮峰
    peak_freqs = _detect_wide_peaks(
        freqs, psd_corr, t_mask, min_sep_hz=min_peak_sep_hz, min_snr_db=min_peak_snr_db
    )
    if len(peak_freqs) < 2:
        print(f"[SKIP] {stem}: 宽窗内仅检出 {len(peak_freqs)} 个显著持续峰，无法构建峰位差")
        return None

    labels = _assign_peak_labels(peak_freqs, (ion_lookup or {}).get(stem))

    # 2. 自适应追踪全部峰的 RAW 与 CORR 轨迹
    raw_drift_pad_hz = max(350.0, float(np.max(np.abs(df_cm_full))) + 180.0)
    raw_tracks, cor_tracks = _track_all_detected_peaks(
        freqs, psd_raw, psd_corr, peak_freqs, raw_drift_pad_hz=raw_drift_pad_hz
    )

    # 3. 自动选择修正后最笔直（std 最小）的峰作为基准峰 Ref
    cor_stds = [float(np.std(tr[t_mask])) for tr in cor_tracks]
    ref_idx = int(np.argmin(cor_stds))
    ref_lbl = labels[ref_idx]
    ref_raw = raw_tracks[ref_idx]
    ref_cor = cor_tracks[ref_idx]

    # 其余峰按与基准峰的残差起伏大小降序排列，选出主峰对与次峰对
    other_indices = [i for i in range(len(peak_freqs)) if i != ref_idx]
    other_indices.sort(key=lambda i: float(np.std((cor_tracks[i] - ref_cor)[t_mask])), reverse=True)

    pri_idx = other_indices[0]
    pri_lbl = labels[pri_idx]
    d_pri_raw = (raw_tracks[pri_idx] - ref_raw)[t_mask]
    d_pri_cor = (cor_tracks[pri_idx] - ref_cor)[t_mask]
    pri_pair_name = f"{pri_lbl} - {ref_lbl}"

    has_sec = len(other_indices) >= 2
    sec_idx = other_indices[1] if has_sec else -1
    sec_lbl = labels[sec_idx] if has_sec else ""
    d_sec_raw = (raw_tracks[sec_idx] - ref_raw)[t_mask] if has_sec else None
    d_sec_cor = (cor_tracks[sec_idx] - ref_cor)[t_mask] if has_sec else None
    sec_pair_name = f"{sec_lbl} - {ref_lbl}" if has_sec else ""

    # 4. 核心不变性统计：RAW Δf(t) vs CORR Δf(t)
    pri_raw_c = d_pri_raw - float(np.mean(d_pri_raw))
    pri_cor_c = d_pri_cor - float(np.mean(d_pri_cor))
    pri_resid = pri_raw_c - pri_cor_c
    r_raw_corr = float(np.corrcoef(pri_raw_c, pri_cor_c)[0, 1]) if np.std(pri_raw_c) > 0 and np.std(pri_cor_c) > 0 else np.nan
    resid_rms = float(np.std(pri_resid))

    r_cross = np.nan
    sec_raw_c = None
    sec_cor_c = None
    if has_sec and d_sec_raw is not None and d_sec_cor is not None:
        sec_raw_c = d_sec_raw - float(np.mean(d_sec_raw))
        sec_cor_c = d_sec_cor - float(np.mean(d_sec_cor))
        if np.std(pri_raw_c) > 0 and np.std(sec_raw_c) > 0:
            r_cross = float(np.corrcoef(pri_raw_c, sec_raw_c)[0, 1])

    # 5. FFT 频谱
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
    plot_order = [ref_idx] + other_indices[:3]
    color_map = {ref_idx: COL_REF_ION, pri_idx: COL_PRI_DIFF}
    if has_sec:
        color_map[sec_idx] = COL_SEC_DIFF
    for k_extra, idx_p in enumerate(other_indices[2:4]):
        color_map[idx_p] = EXTRA_COLORS[k_extra % len(EXTRA_COLORS)]

    for idx_p in plot_order:
        tr_c = raw_tracks[idx_p][t_mask] - float(np.mean(raw_tracks[idx_p][t_mask]))
        ax0.plot(t_s, tr_c, color=color_map[idx_p], lw=0.95, alpha=0.82, label=f"Raw {labels[idx_p]} - <f>")
    ax0.plot(drift_t, df_cm_full - np.mean(df_cm_full), color="#111111", lw=1.2, alpha=0.9,
             label=f"Common-mode Δf_cm(t) [RMS={np.std(df_cm_full):.1f} Hz]")
    ax0.set_xlim(float(t_s[0]), float(t_s[-1]))
    ax0.set_title(f"1a. Common-Mode Δf_cm(t) vs Raw Peak Tracks ({len(peak_freqs)} peaks)", fontsize=10.5)
    ax0.set_xlabel("Time (s)")
    ax0.set_ylabel("Freq Shift (Hz)")
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=7.8, loc="upper right", ncol=2)

    # Panel 1b (右上): 共用 Δf_cm(t) 0–100 Hz 频谱 + 自聚焦通带高亮审计
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot(ff_cm_hi, amp_cm_hi, color=COL_CM, lw=1.35, label="Δf_cm(t) Amplitude Spectrum")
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

    # Panel 2a (中左): 核心不变性验证 — RAW Δf(t) vs CORR Δf(t) + 差值残差
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(t_s, pri_raw_c, color=COL_PRI_DIFF, lw=1.45, alpha=0.95, zorder=3,
             label=f"RAW Δf({pri_pair_name}) [std={np.std(pri_raw_c):.1f} Hz]")
    ax2.plot(t_s, pri_cor_c, color=COL_CORR, lw=1.15, ls="--", alpha=0.90, zorder=4,
             label=f"CORR Δf({pri_pair_name}) [std={np.std(pri_cor_c):.1f} Hz]")
    ax2.plot(t_s, pri_resid, color=COL_RESID, lw=0.95, alpha=0.78, zorder=2,
             label=f"Invariant Check (RAW - CORR) [RMS={resid_rms:.1f} Hz]")
    ax2.axhline(0.0, color="gray", ls=":", lw=0.7)
    y_lim_2 = max(60.0, float(np.percentile(np.abs(pri_raw_c), 99)) * 1.45)
    ax2.set_ylim(-y_lim_2, y_lim_2)
    r_str = f"{r_raw_corr:.3f}" if np.isfinite(r_raw_corr) else "nan"
    ax2.set_title(f"2a. Invariance Proof: Δf({pri_pair_name}) Before/After Correction (r = {r_str})", fontsize=10.2)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Δf(t) - <Δf> (Hz)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.0, loc="upper right")

    # Panel 2b (中右): 若 >=3 峰，展示次峰对跨离子相位同步；若仅 2 峰，展示修正后两峰各自残差对比
    ax3 = fig.add_subplot(gs[1, 1], sharex=ax2)
    if has_sec and sec_raw_c is not None and sec_cor_c is not None:
        ax3.plot(t_s, sec_raw_c, color=COL_SEC_DIFF, lw=1.4, alpha=0.92, zorder=2,
                 label=f"RAW ({sec_pair_name}) [std={np.std(sec_raw_c):.1f} Hz]")
        ax3.plot(t_s, sec_cor_c, color=COL_CORR, lw=1.0, ls="--", alpha=0.75, zorder=3,
                 label=f"CORR ({sec_pair_name}) [std={np.std(sec_cor_c):.1f} Hz]")
        ax3.plot(t_s, pri_raw_c, color=COL_PRI_DIFF, lw=1.55, alpha=0.95, zorder=4,
                 label=f"RAW ({pri_pair_name}) [r={r_cross:+.3f}]")
        y_lim_2b = max(y_lim_2, float(np.percentile(np.abs(sec_raw_c), 99)) * 1.45)
        ax3.set_ylim(-y_lim_2b, y_lim_2b)
        ax3.set_title(f"2b. Cross-Ion Phase Sync: ({sec_pair_name}) vs ({pri_pair_name})", fontsize=10.2)
    else:
        ref_c0 = ref_cor[t_mask] - float(np.mean(ref_cor[t_mask]))
        pri_c0 = cor_tracks[pri_idx][t_mask] - float(np.mean(cor_tracks[pri_idx][t_mask]))
        ax3.plot(t_s, ref_c0, color=COL_REF_ION, lw=1.35, alpha=0.92,
                 label=f"CORR {ref_lbl} [std={np.std(ref_c0):.1f} Hz]")
        ax3.plot(t_s, pri_c0, color=COL_PRI_DIFF, lw=1.35, alpha=0.92,
                 label=f"CORR {pri_lbl} [std={np.std(pri_c0):.1f} Hz]")
        ax3.axhline(0.0, color="gray", ls=":", lw=0.7)
        y_lim_2b = max(50.0, float(np.percentile(np.abs(np.concatenate([ref_c0, pri_c0])), 99)) * 1.4)
        ax3.set_ylim(-y_lim_2b, y_lim_2b)
        ax3.set_title("2b. After Common-Mode Removal: Straight Ref vs Residual Wiggle", fontsize=10.2)
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Freq Residual (Hz)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8.0, loc="upper right")

    # Panel 3 (底通栏): FFT 调制谱 (0–12 Hz)
    ax4 = fig.add_subplot(gs[2, :])
    ax4.plot(ff_cm_lo, amp_cm_lo, color=COL_CM, lw=1.15, alpha=0.48, label="Common-mode Δf_cm(t) [0–12 Hz]")
    ax4.plot(ff_pri_r, amp_pri_r, color=COL_PRI_DIFF, lw=1.85, alpha=0.95, label=f"RAW Δf({pri_pair_name}) [Algorithm-Free]")
    ax4.plot(ff_pri_c, amp_pri_c, color=COL_CORR, lw=1.35, ls="--", alpha=0.92, label=f"CORR Δf({pri_pair_name}) [Post-Correction]")
    if has_sec and sec_raw_c is not None:
        ff_sec_r, amp_sec_r = _fft_amplitude_spectrum(sec_raw_c, dt)
        ax4.plot(ff_sec_r, amp_sec_r, color=COL_SEC_DIFF, lw=1.45, ls="-.", alpha=0.9,
                 label=f"RAW Δf({sec_pair_name}) [Algorithm-Free]")

    ymax_fft = max(
        float(np.max(amp_cm_lo[ff_cm_lo <= 12.0])) if np.any(ff_cm_lo <= 12.0) else 10.0,
        float(np.max(amp_pri_r[ff_pri_r <= 12.0])) if np.any(ff_pri_r <= 12.0) else 10.0,
    ) * 1.25
    for idx_p, (fp, ap) in enumerate(top_pri[:2]):
        ax4.axvline(fp, color="#b71c1c", ls=":", lw=1.0, alpha=0.8)
        ha = "right" if idx_p == 1 and abs(fp - top_pri[0][0]) < 0.8 and fp < top_pri[0][0] else "left"
        ax4.text(fp, ap + 0.06 * ymax_fft, f" {fp:.2f} Hz ", color="#b71c1c", fontsize=9, ha=ha, fontweight="bold")

    ax4.set_xlim(0.0, 12.0)
    ax4.set_ylim(0.0, max(ymax_fft, 5.0))
    top_str = ", ".join([f"{f:.2f} Hz (A={a:.1f} Hz)" for f, a in top_pri[:2]])
    ax4.set_title(f"3. Modulation Spectrum (0–12 Hz): RAW & CORR Δf(t) Overlap | Peaks: {top_str}", fontsize=10.5)
    ax4.set_xlabel("Modulation Frequency (Hz)")
    ax4.set_ylabel("Peak Sine Amplitude (Hz)")
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=8.6, loc="upper right", ncol=2)

    fig.suptitle(f"Δf(t) Invariance & Common-Mode Audit — {stem}", fontsize=12.5, fontweight="bold")
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)

    row = {
        "stem": stem,
        "n_peaks": len(peak_freqs),
        "ref_peak": ref_lbl,
        "pri_pair": pri_pair_name,
        "sec_pair": sec_pair_name,
        "raw_diff_std_hz": round(float(np.std(pri_raw_c)), 2),
        "corr_diff_std_hz": round(float(np.std(pri_cor_c)), 2),
        "invariance_resid_rms_hz": round(resid_rms, 2),
        "r_raw_vs_corr": round(r_raw_corr, 4) if np.isfinite(r_raw_corr) else "",
        "r_pri_vs_sec": round(r_cross, 4) if np.isfinite(r_cross) else "",
        "f1_hz": round(top_pri[0][0], 3) if len(top_pri) >= 1 else "",
        "a1_hz": round(top_pri[0][1], 2) if len(top_pri) >= 1 else "",
        "f2_hz": round(top_pri[1][0], 3) if len(top_pri) >= 2 else "",
        "a2_hz": round(top_pri[1][1], 2) if len(top_pri) >= 2 else "",
        "filter_bands_hz": filter_bands_str,
        "cm_noise_ratio": cm_noise_ratio,
        "png": out_png,
    }
    print(
        f"[OK] {stem} ({len(peak_freqs)} peaks, pri={pri_pair_name}) | "
        f"r(RAW,CORR)={row['r_raw_vs_corr']} | RMS(RAW-CORR)={row['invariance_resid_rms_hz']} Hz | top FFT: {top_str}"
    )
    return row


def main():
    parser = argparse.ArgumentParser(description="普适版：峰间 Δf(t) 修正前后不变性检验 & 共用 Δf_cm(t) 提取审计")
    parser.add_argument("--wide-npz", default="", help="单个 *_wide.npz 路径")
    parser.add_argument("--wide-dir", default="", help="批量扫描包含 *_wide.npz 的根目录（递归查找）")
    parser.add_argument("--summary-csv", default="", help="可选：_refine_summary.csv 路径（自动读取每枪自聚焦通带）")
    parser.add_argument("--refined-csv", default="", help="可选：*_refined.csv 路径（自动为检出的峰匹配离子名称）")
    parser.add_argument("--out-dir", default="./raw_df_analysis", help="输出 PNG 与汇总 CSV 目录")
    parser.add_argument("--t-start", type=float, default=0.45, help="分析起始时刻 (s，默认 0.45)")
    parser.add_argument("--min-peak-sep", type=float, default=110.0, help="自动寻峰最小峰距 (Hz，默认 110)")
    parser.add_argument("--min-peak-snr-db", type=float, default=7.0, help="自动寻峰最小相对底噪高度 (dB，默认 7.0)")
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
    ion_lookup = _load_refined_ion_lookup(args.refined_csv)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    summary_rows = []
    for p in files:
        stem = os.path.splitext(os.path.basename(p))[0].replace("_wide", "")
        out_png = os.path.join(out_dir, f"raw_df_{stem}.png")
        res = analyze_single_wide_npz(
            p,
            out_png,
            summary_lookup=summary_lookup,
            ion_lookup=ion_lookup,
            t_start=args.t_start,
            min_peak_sep_hz=args.min_peak_sep,
            min_peak_snr_db=args.min_peak_snr_db,
            dpi=args.dpi,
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
