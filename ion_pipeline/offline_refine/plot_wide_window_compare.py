#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
offline_refine/plot_wide_window_compare.py
普适版：复用 run_refine.py 已追踪出的共模磁场轨迹 (drift_times, drift_delta)，
根据 *_refined.csv 自动推导统一宽频窗、离子列表、配色及相对偏移，
从原始 .data 一次性解调并批量绘制修正前/后 STFT 瀑布图与高分辨相干谱对比，并可选保存宽窗 .npz。
"""

import argparse
import glob
import math
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from scipy.ndimage import gaussian_filter1d

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.decay_analyzer import PreprocessingCache
from core.io_guard import parse_injection_filename
from offline_refine.field_tracker import (
    build_common_mode_psi,
    demodulate_and_decimate_zero_phase,
    load_injection_iq,
)
from offline_refine.phase_corrector import (
    PhaseCorrectConfig,
    _coherent_psd,
    _compute_local_stft,
)


# 通用高对比度配色循环（适配深色 viridis 瀑布图与白底相干谱）
DEFAULT_PALETTE = [
    "#ff4d4d",  # 亮红
    "#00e5ff",  # 青蓝
    "#ffd54f",  # 琥珀黄
    "#69f0ae",  # 亮绿
    "#ea80fc",  # 淡紫
    "#ffab40",  # 亮橙
    "#80d8ff",  # 天蓝
    "#f48fb1",  # 粉红
]


def _finite_float(row: dict, key: str, default: float = np.nan) -> float:
    val = row.get(key, default)
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(row: dict, key: str, default: int = 0) -> int:
    val = row.get(key, default)
    try:
        if pd.isna(val) or str(val).strip() == "":
            return default
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _get_row_freq(row: dict, prefer_corr: bool = True) -> float:
    if prefer_corr:
        fc = _finite_float(row, "peak_pos_corr")
        if np.isfinite(fc):
            return fc
    return _finite_float(row, "peak_pos")


def _get_row_ion_label(row: dict, fallback_idx: int = 0) -> str:
    val = row.get("ion", "")
    if pd.isna(val):
        return f"peak_{fallback_idx}"
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return f"peak_{fallback_idx}"
    return s


def _build_ion_metadata(df: pd.DataFrame) -> Tuple[List[str], Dict[str, Dict[str, str]], Dict[str, float]]:
    """
    从 refined CSV 自动提取全部离子，按中位频率升序排列，
    自动分配颜色与中位频率（用于推算未入表离子的预期参考位置）。
    """
    if "ion" not in df.columns:
        return [], {}, {}

    tmp = df.copy()
    tmp["_ion_clean"] = tmp["ion"].fillna("").astype(str).str.strip()
    tmp = tmp[(tmp["_ion_clean"] != "") & (tmp["_ion_clean"].str.lower() != "nan")]
    if tmp.empty:
        return [], {}, {}

    freq_series = (
        pd.to_numeric(tmp["peak_pos_corr"], errors="coerce")
        if "peak_pos_corr" in tmp.columns
        else pd.Series(np.nan, index=tmp.index)
    )
    if "peak_pos" in tmp.columns:
        freq_series = freq_series.fillna(pd.to_numeric(tmp["peak_pos"], errors="coerce"))
    tmp["_freq_use"] = freq_series

    medians = tmp.groupby("_ion_clean")["_freq_use"].median().dropna()
    ion_order = medians.sort_values().index.tolist()
    ion_medians = {ion: float(medians[ion]) for ion in ion_order}

    ion_styles: Dict[str, Dict[str, str]] = {}
    for idx, ion in enumerate(ion_order):
        ion_styles[ion] = {
            "short": ion,
            "color": DEFAULT_PALETTE[idx % len(DEFAULT_PALETTE)],
        }
    return ion_order, ion_styles, ion_medians


def _auto_frequency_window(
    df: pd.DataFrame,
    f_min_arg: Optional[float],
    f_max_arg: Optional[float],
    f_ref_base_arg: Optional[float],
    pad_hz: float,
) -> Tuple[float, float, float]:
    """根据 CSV 中的 peak_pos_corr / peak_pos 自动推导统一宽窗 [f_min, f_max] 与横轴参考基频。"""
    vals = []
    for col in ("peak_pos_corr", "peak_pos"):
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(s) > 0:
                vals.append(s.to_numpy(dtype=np.float64))
    if not vals:
        raise ValueError("CSV 中缺少有效的 peak_pos 或 peak_pos_corr 数值，无法自动确定频率窗口。")

    all_f = np.concatenate(vals)
    all_f = all_f[np.isfinite(all_f)]
    if len(all_f) == 0:
        raise ValueError("CSV 中没有有限的频率值，无法自动确定频率窗口。")

    data_min = float(np.min(all_f))
    data_max = float(np.max(all_f))

    f_min = float(f_min_arg) if f_min_arg is not None else math.floor((data_min - pad_hz) / 100.0) * 100.0
    f_max = float(f_max_arg) if f_max_arg is not None else math.ceil((data_max + pad_hz) / 100.0) * 100.0
    if f_max <= f_min:
        f_max = f_min + max(2000.0, 2.0 * pad_hz)

    if f_ref_base_arg is not None:
        f_ref_base = float(f_ref_base_arg)
    else:
        # 向下取整到 10 kHz，使横轴 kHz 读数清晰美观
        f_ref_base = math.floor(f_min / 10000.0) * 10000.0

    return f_min, f_max, f_ref_base


def _infer_prefix(data_dir: str, sample_names: List[str], explicit_prefix: str = "") -> str:
    if explicit_prefix.strip():
        return explicit_prefix.strip()
    for fn in sample_names[:30]:
        m = re.search(r"(PY\d+ch\d+)", str(fn), flags=re.IGNORECASE)
        if m:
            return m.group(1)
    if os.path.isdir(data_dir):
        for fn in os.listdir(data_dir):
            if fn.endswith(".data"):
                return re.sub(r"_\d+\.data$", "", fn)
    raise ValueError("无法自动推断 .data 文件前缀，请通过 --prefix 手动指定（如 --prefix PY84ch1）")


def _parse_name_compat(name: str, prefix: str):
    base = os.path.basename(name.strip())
    stem = os.path.splitext(base)[0]
    probes = [base]
    if not base.endswith(".npz"):
        probes.extend([stem + ".npz", stem + "_spectrogram.npz"])
    for p in probes:
        try:
            res = parse_injection_filename(p, prefix=prefix)
        except TypeError:
            res = parse_injection_filename(p)
        if res is not None:
            return res
    return None


def _resolve_stft_npz(stft_rel: object, out_dir: str) -> Optional[str]:
    if pd.isna(stft_rel):
        return None
    rel = str(stft_rel).strip()
    if not rel or rel.lower() == "nan":
        return None
    if os.path.isabs(rel) and os.path.isfile(rel):
        return rel
    full = os.path.join(out_dir, *rel.replace("\\", "/").split("/"))
    return full if os.path.isfile(full) else None


def _load_drift_from_rows(rows: List[dict], out_dir: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """从该次注入任意一个已保存的 stft_npz 中读取共模磁场轨迹 (drift_times, drift_delta)。"""
    for r in rows:
        p = _resolve_stft_npz(r.get("stft_npz_file"), out_dir)
        if p is None:
            continue
        try:
            with np.load(p, allow_pickle=False) as d:
                if "drift_times" in d.files and "drift_delta" in d.files:
                    return (
                        np.asarray(d["drift_times"], dtype=np.float64),
                        np.asarray(d["drift_delta"], dtype=np.float64),
                    )
        except Exception:
            continue
    return None, None


def _process_and_plot_wide_injection(
    task_idx: int,
    filename: str,
    seq_curr: int,
    rows: List[dict],
    iq_data: np.ndarray,
    fs: float,
    rf_center: float,
    drift_t: np.ndarray,
    drift_delta: np.ndarray,
    f_min_hz: float,
    f_max_hz: float,
    f_ref_base_hz: float,
    ion_order: List[str],
    ion_styles: Dict[str, Dict[str, str]],
    ion_medians: Dict[str, float],
    stft_win_ms: float,
    fig_dir: str,
    wide_npz_root: Optional[str],
    dpi: int,
) -> Tuple[int, str, str, str]:
    """
    在工作线程中执行宽窗零相位解调、STFT/相干谱计算、可选宽窗 .npz 存盘以及线程安全 OO 绘图。
    """
    t0 = time.perf_counter()
    f_center = 0.5 * (f_min_hz + f_max_hz)
    half_span = 0.5 * (f_max_hz - f_min_hz)
    # 留足多相滤波通带余量
    target_fs = max(2.6 * (f_max_hz - f_min_hz), 20000.0)
    total_time = len(iq_data) / fs

    # 1. 构建全注入统一共模相位曲线 Ψ(t)，一次解调覆盖整个宽窗
    psi_all = build_common_mode_psi(drift_t, drift_delta, len(iq_data), fs)
    bb_freq = f_center - rf_center

    z_corr, fs_bb = demodulate_and_decimate_zero_phase(
        iq_data=iq_data,
        fs=fs,
        bb_freq_hz=bb_freq,
        rf_freq_hz=f_center,
        psi_rad_per_hz=psi_all,
        target_fs_hz=target_fs,
    )
    z_raw, _ = demodulate_and_decimate_zero_phase(
        iq_data=iq_data,
        fs=fs,
        bb_freq_hz=bb_freq,
        rf_freq_hz=f_center,
        psi_rad_per_hz=None,
        target_fs_hz=target_fs,
    )

    # 2. 计算修正前/后同网格局部 STFT
    stft_cfg = PhaseCorrectConfig(stft_win_ms=stft_win_ms, stft_overlap_ratio=0.75)
    st_t, st_f_rel, st_corr_lin, st_corr_db = _compute_local_stft(z_corr, fs_bb, stft_cfg)
    _, _, st_raw_lin, st_raw_db = _compute_local_stft(z_raw, fs_bb, stft_cfg)

    st_mask = np.abs(st_f_rel) <= half_span
    st_f_abs = f_center + st_f_rel[st_mask]
    st_corr_lin_sub = st_corr_lin[st_mask, :]
    st_raw_lin_sub = st_raw_lin[st_mask, :]
    st_corr_db_sub = st_corr_db[st_mask, :]
    st_raw_db_sub = st_raw_db[st_mask, :]

    # 3. 计算整段宽窗相干高分辨功率谱
    coh_f_rel, coh_corr = _coherent_psd(z_corr, fs_bb)
    _, coh_raw = _coherent_psd(z_raw, fs_bb)
    coh_mask = np.abs(coh_f_rel) <= half_span
    coh_f_abs = f_center + coh_f_rel[coh_mask]
    coh_corr_sub = coh_corr[coh_mask]
    coh_raw_sub = coh_raw[coh_mask]

    # 整理当前注入的峰（按频率升序），并检测短寿命衰变/产生事件
    sorted_rows = sorted(rows, key=lambda r: _get_row_freq(r, prefer_corr=True))
    present_ions: Dict[str, List[dict]] = defaultdict(list)
    for idx_r, r in enumerate(sorted_rows):
        lbl = _get_row_ion_label(r, fallback_idx=idx_r)
        present_ions[lbl].append(r)

    # 查找短寿命峰（exist_state == 1 衰变，或 exist_state == 2 产生）用于叠加截断相干谱
    short_overlays = []
    transition_lines = []  # (t_event, label, color)
    for idx_r, r in enumerate(sorted_rows):
        st = _safe_int(r, "exist_state", 0)
        t_ex = _finite_float(r, "exist_time")
        f_c = _get_row_freq(r, prefer_corr=True)
        lbl = _get_row_ion_label(r, fallback_idx=idx_r)
        col = ion_styles.get(lbl, {"color": DEFAULT_PALETTE[idx_r % len(DEFAULT_PALETTE)]})["color"]

        if st in (1, 2) and np.isfinite(t_ex) and 0.04 < t_ex < 0.80 * total_time and np.isfinite(f_c):
            if st == 1:
                i_start, i_end = 0, min(len(z_corr), max(32, int(round(t_ex * fs_bb))))
                t_mark = t_ex
                ev_str = f"{lbl} decay t={t_mark:.3f}s"
                win_str = f"0..{t_mark:.3f}s"
            else:
                t_birth = max(0.0, total_time - t_ex)
                i_start, i_end = min(len(z_corr) - 32, max(0, int(round(t_birth * fs_bb)))), len(z_corr)
                t_mark = t_birth
                ev_str = f"{lbl} birth t={t_mark:.3f}s"
                win_str = f"{t_mark:.3f}..{total_time:.3f}s"

            transition_lines.append((t_mark, ev_str, col))
            if i_end - i_start >= 32:
                sf_rel, spsd = _coherent_psd(z_corr[i_start:i_end], fs_bb)
                sf_abs = f_center + sf_rel
                sm = np.abs(sf_abs - f_c) <= 600.0
                if np.any(sm):
                    df_s = float(sf_abs[1] - sf_abs[0]) if len(sf_abs) > 1 else 1.0
                    spsd_sm = gaussian_filter1d(spsd[sm], sigma=max(0.8, 1.5 / max(df_s, 1e-6)))
                    short_overlays.append(
                        (
                            (sf_abs[sm] - f_ref_base_hz) * 1e-3,
                            10.0 * np.log10(np.maximum(spsd_sm, 1e-30)),
                            f"After {lbl} active ({win_str})",
                        )
                    )

    # 4. 可选保存宽窗 .npz（键名兼容 run_refine.py）
    stem = os.path.splitext(os.path.basename(filename))[0]
    if wide_npz_root:
        seq_dir = os.path.join(wide_npz_root, f"{int(seq_curr):04d}")
        os.makedirs(seq_dir, exist_ok=True)
        npz_out = os.path.join(seq_dir, f"{stem}_wide.npz")
        tmp_npz = npz_out + ".tmp.npz"
        np.savez_compressed(
            tmp_npz,
            frequencies=st_f_abs.astype(np.float64),
            times=st_t.astype(np.float64),
            psd_arrays=st_corr_lin_sub.T.astype(np.float32),
            psd_arrays_raw=st_raw_lin_sub.T.astype(np.float32),
            coh_frequencies=coh_f_abs.astype(np.float64),
            coh_psd_corr=coh_corr_sub.astype(np.float32),
            coh_psd_raw=coh_raw_sub.astype(np.float32),
            drift_times=drift_t.astype(np.float64),
            drift_delta=drift_delta.astype(np.float64),
            f_min_hz=np.float64(f_min_hz),
            f_max_hz=np.float64(f_max_hz),
        )
        os.replace(tmp_npz, npz_out)

    # 5. 使用线程安全的 OO Figure 接口绘制宽窗对比图
    fig = Figure(figsize=(16.5, 11.0), constrained_layout=True)
    canvas = FigureCanvasAgg(fig)
    gs = fig.add_gridspec(3, 2, height_ratios=[0.85, 2.2, 1.35])

    # --- 顶部通栏：共模磁场频漂轨迹 ---
    ax_top = fig.add_subplot(gs[0, :])
    df_cm_hz = drift_delta * f_center
    ax_top.plot(drift_t, df_cm_hz, color="tab:blue", lw=1.2, label="Common-mode dF_cm(t)")
    ax_top.axhline(0.0, color="gray", ls=":", lw=0.8)

    for t_mark, ev_str, col in transition_lines:
        ax_top.axvline(t_mark, color=col, ls="--", lw=1.1, label=ev_str)

    r0 = rows[0]
    d_rms = _finite_float(r0, "drift_rms_hz")
    d_ptp = _finite_float(r0, "drift_ptp_hz")
    t_mode = str(r0.get("track_mode", ""))
    ax_top.set_ylabel("dF_cm (Hz)", fontsize=9)
    ax_top.set_xlabel("Time (s)", fontsize=9)
    ax_top.set_title(
        f"Common-Mode Field Drift | mode={t_mode} | RMS={d_rms:.1f} Hz | PTP={d_ptp:.1f} Hz | T={total_time:.3f} s",
        fontsize=9.5,
    )
    ax_top.legend(fontsize=8, loc="upper right")
    ax_top.grid(True, alpha=0.3)

    # --- 中排左/右：修正前 vs 修正后统一宽窗 STFT 瀑布图 ---
    ax_raw = fig.add_subplot(gs[1, 0])
    ax_cor = fig.add_subplot(gs[1, 1], sharex=ax_raw, sharey=ax_raw)

    f_st_khz = (st_f_abs - f_ref_base_hz) * 1e-3
    extent = [float(f_st_khz[0]), float(f_st_khz[-1]), float(st_t[0]), float(st_t[-1])]

    vmin = float(np.percentile(st_raw_db_sub, 15))
    vmax = float(np.percentile(st_corr_db_sub, 99.8))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin, vmax = float(np.nanmin(st_corr_db_sub)), float(np.nanmax(st_corr_db_sub)) + 1.0

    ax_raw.imshow(st_raw_db_sub.T, aspect="auto", origin="lower", extent=extent, vmin=vmin, vmax=vmax, cmap="viridis")
    ax_cor.imshow(st_corr_db_sub.T, aspect="auto", origin="lower", extent=extent, vmin=vmin, vmax=vmax, cmap="viridis")

    for t_mark, _, _ in transition_lines:
        ax_raw.axhline(t_mark, color="white", ls=":", lw=1.0, alpha=0.85)
        ax_cor.axhline(t_mark, color="white", ls=":", lw=1.0, alpha=0.85)

    t_top_lbl = float(st_t[-1]) * 0.965

    # 标注本次注入所有已入表峰
    for idx_r, rr in enumerate(sorted_rows):
        lbl = _get_row_ion_label(rr, fallback_idx=idx_r)
        style = ion_styles.get(lbl, {"short": lbl, "color": DEFAULT_PALETTE[idx_r % len(DEFAULT_PALETTE)]})
        fo = _finite_float(rr, "peak_pos")
        fc = _finite_float(rr, "peak_pos_corr", fo)
        if np.isfinite(fo):
            xo = (fo - f_ref_base_hz) * 1e-3
            if extent[0] <= xo <= extent[1]:
                ax_raw.axvline(xo, color=style["color"], ls="--", lw=0.9, alpha=0.8)
                ax_raw.text(
                    xo, t_top_lbl, style["short"], color=style["color"], fontsize=8, ha="center", va="top",
                    bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.55),
                )
        if np.isfinite(fc):
            xc = (fc - f_ref_base_hz) * 1e-3
            if extent[0] <= xc <= extent[1]:
                ax_cor.axvline(xc, color=style["color"], ls="--", lw=0.9, alpha=0.85)
                ax_cor.text(
                    xc, t_top_lbl, style["short"], color=style["color"], fontsize=8, ha="center", va="top",
                    bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.55),
                )

    # 自动推算并标注未入表离子的预期参考位置（基于全局中位频差）
    anchor_ion = None
    anchor_freq = np.nan
    for cand in ion_order:
        if cand in present_ions and cand in ion_medians:
            f_a = _get_row_freq(present_ions[cand][0], prefer_corr=True)
            if np.isfinite(f_a):
                anchor_ion = cand
                anchor_freq = f_a
                break

    if anchor_ion is not None:
        for miss_ion in ion_order:
            if miss_ion in present_ions or miss_ion not in ion_medians:
                continue
            f_exp = anchor_freq + (ion_medians[miss_ion] - ion_medians[anchor_ion])
            x_exp = (f_exp - f_ref_base_hz) * 1e-3
            if extent[0] <= x_exp <= extent[1]:
                short_m = ion_styles[miss_ion]["short"]
                ax_raw.axvline(x_exp, color="white", ls=":", lw=0.75, alpha=0.4)
                ax_cor.axvline(x_exp, color="white", ls=":", lw=0.75, alpha=0.45)
                ax_cor.text(
                    x_exp, t_top_lbl, f"({short_m}?)", color="lightgray", fontsize=7.5, ha="center", va="top",
                    bbox=dict(boxstyle="round,pad=0.12", fc="black", ec="none", alpha=0.45),
                )

    x_label_str = f"Frequency - {f_ref_base_hz * 1e-6:.3f} MHz (kHz)"
    ax_raw.set_title("Before De-jittering (Unified Wide STFT)", fontsize=10)
    ax_raw.set_xlabel(x_label_str, fontsize=9)
    ax_raw.set_ylabel("Time (s)", fontsize=9)

    ax_cor.set_title("After Phase De-jittering (Unified Wide STFT)", fontsize=10)
    ax_cor.set_xlabel(x_label_str, fontsize=9)
    ax_cor.set_ylabel("Time (s)", fontsize=9)

    # --- 底排通栏：宽窗高分辨相干功率谱对比 (dB) ---
    ax_coh = fig.add_subplot(gs[2, :])
    f_coh_khz = (coh_f_abs - f_ref_base_hz) * 1e-3
    df_coh = float(coh_f_abs[1] - coh_f_abs[0]) if len(coh_f_abs) > 1 else 1.0
    sm_bins = max(1.0, 2.0 / max(df_coh, 1e-6))

    coh_raw_db = 10.0 * np.log10(np.maximum(gaussian_filter1d(coh_raw_sub, sigma=sm_bins), 1e-30))
    coh_cor_db = 10.0 * np.log10(np.maximum(gaussian_filter1d(coh_corr_sub, sigma=sm_bins), 1e-30))

    ax_coh.plot(f_coh_khz, coh_raw_db, color="gray", alpha=0.65, lw=0.85, label="Before (full-window coherent PSD)")
    ax_coh.plot(f_coh_khz, coh_cor_db, color="tab:red", alpha=0.92, lw=1.05, label="After (full-window coherent PSD)")

    max_overlay_db = -1e9
    for ov_f_khz, ov_db, ov_lbl in short_overlays:
        ax_coh.plot(ov_f_khz, ov_db, color="darkorange", alpha=0.9, lw=1.0, label=ov_lbl)
        max_overlay_db = max(max_overlay_db, float(np.max(ov_db)))

    info_chunks = []
    for idx_r, rr in enumerate(sorted_rows):
        lbl = _get_row_ion_label(rr, fallback_idx=idx_r)
        style = ion_styles.get(lbl, {"short": lbl, "color": DEFAULT_PALETTE[idx_r % len(DEFAULT_PALETTE)]})
        fc = _get_row_freq(rr, prefer_corr=True)
        sig0 = _finite_float(rr, "sigma")
        sig1 = _finite_float(rr, "sigma_corr")
        err1 = _finite_float(rr, "err_pos_corr")
        gain = _finite_float(rr, "snr_gain")
        is_anom = _safe_int(rr, "is_anomalous_drift", 0)
        tag = "[ANOM]" if is_anom else ""
        if np.isfinite(fc):
            xc = (fc - f_ref_base_hz) * 1e-3
            if extent[0] <= xc <= extent[1]:
                ax_coh.axvline(xc, color=style["color"], ls="--", lw=0.9, alpha=0.8)
        info_chunks.append(f"{style['short']}{tag}: sig {sig0:.0f}->{sig1:.2f}Hz, err={err1:.2f}Hz, SNRx{gain:.1f}")

    ax_coh.set_xlim(extent[0], extent[1])
    y_lo = float(np.percentile(coh_raw_db, 5)) - 2.0
    y_hi = float(max(np.max(coh_cor_db), max_overlay_db)) + 3.0
    if np.isfinite(y_lo) and np.isfinite(y_hi) and y_hi > y_lo:
        ax_coh.set_ylim(y_lo, y_hi)

    ax_coh.set_xlabel(x_label_str, fontsize=9)
    ax_coh.set_ylabel("Coherent PSD (dB, 2 Hz smooth)", fontsize=9)
    ax_coh.set_title(" | ".join(info_chunks), fontsize=8.5)
    ax_coh.legend(fontsize=8, loc="upper right")
    ax_coh.grid(True, alpha=0.3)

    # 总标题：自动展示前 2 对不同离子的修正前后频差
    pair_parts = []
    distinct_reps = []
    seen_lbls = set()
    for idx_r, rr in enumerate(sorted_rows):
        lbl = _get_row_ion_label(rr, fallback_idx=idx_r)
        if lbl not in seen_lbls:
            seen_lbls.add(lbl)
            distinct_reps.append((lbl, rr))

    if len(distinct_reps) >= 2:
        ref_lbl, r_ref = distinct_reps[0]
        for other_lbl, r_oth in distinct_reps[1:3]:
            df0 = _finite_float(r_oth, "peak_pos") - _finite_float(r_ref, "peak_pos")
            df1 = _finite_float(r_oth, "peak_pos_corr") - _finite_float(r_ref, "peak_pos_corr")
            if np.isfinite(df0) and np.isfinite(df1):
                pair_parts.append(f"dF({other_lbl}-{ref_lbl}): {df0:.1f} -> {df1:.2f} Hz ({df1 - df0:+.1f} Hz)")
            elif np.isfinite(df1):
                pair_parts.append(f"dF({other_lbl}-{ref_lbl}): {df1:.2f} Hz")

    pair_str = (" | " + " | ".join(pair_parts)) if pair_parts else ""
    fig.suptitle(f"[{task_idx:03d}] {stem}{pair_str}", fontsize=11)

    os.makedirs(fig_dir, exist_ok=True)
    png_path = os.path.join(fig_dir, f"{task_idx:03d}_{stem}.png")
    canvas.print_figure(png_path, dpi=dpi)
    fig.clear()

    elapsed = time.perf_counter() - t0
    return task_idx, filename, png_path, f"OK ({elapsed:.2f}s)"


def _merge_pngs_to_pdf(png_paths: List[str], pdf_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(os.path.abspath(pdf_path)), exist_ok=True)
    with PdfPages(pdf_path) as pdf:
        for p in png_paths:
            img = plt.imread(p)
            h, w = img.shape[:2]
            fig = plt.figure(figsize=(w / 150.0, h / 150.0), dpi=150)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.imshow(img)
            ax.axis("off")
            pdf.savefig(fig, dpi=150)
            plt.close(fig)
    print(f"[INFO] 多页宽窗对比 PDF 已生成: {pdf_path} (共 {len(png_paths)} 页)")


def main():
    parser = argparse.ArgumentParser(description="普适宽窗对比图：根据 *_refined.csv 自动确定频段与离子标注")
    parser.add_argument("--out-dir", required=True, help="run_refine.py 的 --out-dir 根目录（含 *_refined.csv 与 stft_npz/）")
    parser.add_argument("--data-dir", required=True, help="原始 .data 目录")
    parser.add_argument("--refined-csv", default="", help="可选：显式指定 *_refined.csv（默认自动在 --out-dir 查找）")
    parser.add_argument("--prefix", default="", help="可选：.data 前缀（默认自动推断，如 PY82ch1 / PY84ch1）")
    parser.add_argument("--fig-dir", default="", help="输出 PNG 目录（默认 <out-dir>/qa_wide_plots）")
    parser.add_argument("--pdf", default="", help="可选：合并输出单个多页 PDF 的路径")
    parser.add_argument("--save-wide-npz", action="store_true", help="同时将宽窗 STFT/相干谱保存至 <out-dir>/wide_stft_npz/")
    parser.add_argument("--f-min", type=float, default=None, help="可选：统一宽窗下界 (Hz，默认根据 CSV 自动推导)")
    parser.add_argument("--f-max", type=float, default=None, help="可选：统一宽窗上界 (Hz，默认根据 CSV 自动推导)")
    parser.add_argument("--f-ref-base", type=float, default=None, help="可选：横轴参考基频 (Hz，默认自动取整)")
    parser.add_argument("--pad-hz", type=float, default=1000.0, help="自动推导宽窗时左右各留的余量 (Hz，默认 1000)")
    parser.add_argument("--stft-win-ms", type=float, default=50.0, help="STFT 窗长 (ms，默认 50)")
    parser.add_argument("--dpi", type=int, default=140, help="PNG 分辨率 (默认 140)")
    parser.add_argument("--workers", type=int, default=4, help="并发解调与绘图线程数 (默认 4)")
    parser.add_argument("--only-paired", action="store_true", help="仅绘制包含 >=2 种离子的配对注入")
    parser.add_argument("--only-unpaired", action="store_true", help="仅绘制仅含 1 种离子的未配对注入")
    parser.add_argument("--max-plots", type=int, default=0, help="最多绘制多少次注入 (0 表示全部)")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    data_dir = os.path.abspath(args.data_dir)

    if args.refined_csv:
        csv_path = os.path.abspath(args.refined_csv)
    else:
        cands = sorted(glob.glob(os.path.join(out_dir, "*_refined.csv")))
        if not cands:
            raise FileNotFoundError(f"在 {out_dir} 中未找到 *_refined.csv，请通过 --refined-csv 手动指定")
        csv_path = cands[0]

    fig_dir = os.path.abspath(args.fig_dir) if args.fig_dir else os.path.join(out_dir, "qa_wide_plots")
    wide_npz_root = os.path.join(out_dir, "wide_stft_npz") if args.save_wide_npz else None

    df = pd.read_csv(csv_path)
    if "filename" not in df.columns or "stft_npz_file" not in df.columns:
        raise ValueError(f"CSV 缺少 filename 或 stft_npz_file 列: {csv_path}")

    prefix = _infer_prefix(data_dir, df["filename"].dropna().astype(str).tolist(), args.prefix)
    f_min_hz, f_max_hz, f_ref_base_hz = _auto_frequency_window(
        df, args.f_min, args.f_max, args.f_ref_base, args.pad_hz
    )
    ion_order, ion_styles, ion_medians = _build_ion_metadata(df)

    span_khz = (f_max_hz - f_min_hz) * 1e-3
    if span_khz > 50.0:
        print(
            f"[WARN] 自动推导的宽窗跨度较大 ({span_khz:.1f} kHz)，"
            "若 CSV 混入了远距离不同谐波，建议手动指定 --f-min 与 --f-max。"
        )

    # 筛选待处理注入
    raw_tasks = []
    for fname, grp in df.groupby("filename", sort=False):
        rows = grp.to_dict(orient="records")
        distinct_ions = {_get_row_ion_label(r, i) for i, r in enumerate(rows)}
        is_paired = len(distinct_ions) >= 2
        if args.only_paired and not is_paired:
            continue
        if args.only_unpaired and is_paired:
            continue
        parsed = _parse_name_compat(str(fname), prefix)
        if parsed is None:
            print(f"[WARN] 跳过无法解析文件名的注入: {fname}")
            continue
        raw_tasks.append((str(fname), parsed, rows))

    if args.max_plots > 0:
        raw_tasks = raw_tasks[: args.max_plots]

    total = len(raw_tasks)
    if total == 0:
        print("[WARN] 没有符合条件的注入可处理。")
        return

    raw_tasks.sort(
        key=lambda x: (
            int(x[1].seq_curr),
            int(x[1].seq_next) if x[1].seq_next is not None else int(x[1].seq_curr),
            int(x[1].trigger_index) if x[1].trigger_index is not None else 999999,
            x[0],
        )
    )

    seq_groups: Dict[int, List[Tuple[int, str, object, List[dict]]]] = defaultdict(list)
    for task_idx, (fname, parsed, rows) in enumerate(raw_tasks, start=1):
        seq_groups[int(parsed.seq_curr)].append((task_idx, fname, parsed, rows))

    print(
        f"[INFO] CSV={os.path.basename(csv_path)} | Prefix={prefix} | Total={total} injections across "
        f"{len(seq_groups)} .data files | Ions={ion_order} | "
        f"Window=[{f_min_hz*1e-6:.6f}, {f_max_hz*1e-6:.6f}] MHz (span={span_khz:.2f} kHz, base={f_ref_base_hz*1e-6:.3f} MHz) "
        f"| workers={args.workers} | save_wide_npz={args.save_wide_npz}"
    )
    os.makedirs(fig_dir, exist_ok=True)

    cache = PreprocessingCache(data_dir=data_dir, prefix=prefix, max_size=3)
    results_map: Dict[int, str] = {}
    done_cnt = 0
    skip_cnt = 0
    t_all = time.perf_counter()

    max_in_flight = max(2, args.workers + 1)

    try:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            in_flight = set()

            def _drain_some(wait_all: bool = False):
                nonlocal done_cnt, skip_cnt
                if not in_flight:
                    return
                if wait_all:
                    done_set, _ = wait(in_flight)
                    in_flight.clear()
                else:
                    done_set, not_done = wait(in_flight, return_when=FIRST_COMPLETED)
                    in_flight.clear()
                    in_flight.update(not_done)

                for fut in done_set:
                    t_idx, fn, png_p, msg = fut.result()
                    done_cnt += 1
                    if png_p:
                        results_map[t_idx] = png_p
                    else:
                        skip_cnt += 1
                    print(f"  [{done_cnt:3d}/{total}] {os.path.basename(fn)} -> {msg}")

            for seq_curr in sorted(seq_groups.keys()):
                for task_idx, fname, parsed, rows in seq_groups[seq_curr]:
                    drift_t, drift_delta = _load_drift_from_rows(rows, out_dir)
                    if drift_t is None or drift_delta is None:
                        done_cnt += 1
                        skip_cnt += 1
                        print(f"  [{done_cnt:3d}/{total}] {os.path.basename(fname)} -> SKIP (missing drift in stft_npz)")
                        continue

                    try:
                        iq_data, fs, rf_center = load_injection_iq(parsed, cache, data_dir, prefix)
                    except Exception as exc:
                        done_cnt += 1
                        skip_cnt += 1
                        print(f"  [{done_cnt:3d}/{total}] {os.path.basename(fname)} -> ERROR loading IQ: {exc}")
                        continue

                    fut = pool.submit(
                        _process_and_plot_wide_injection,
                        task_idx,
                        fname,
                        seq_curr,
                        rows,
                        iq_data,
                        fs,
                        rf_center,
                        drift_t,
                        drift_delta,
                        f_min_hz,
                        f_max_hz,
                        f_ref_base_hz,
                        ion_order,
                        ion_styles,
                        ion_medians,
                        args.stft_win_ms,
                        fig_dir,
                        wide_npz_root,
                        args.dpi,
                    )
                    in_flight.add(fut)
                    if len(in_flight) >= max_in_flight:
                        _drain_some(wait_all=False)

                cache.prune_below(seq_curr + 1)

            _drain_some(wait_all=True)
    finally:
        cache.close_all()

    ordered_pngs = [results_map[k] for k in sorted(results_map.keys())]
    print(
        f"\n[DONE] 宽窗批量对比完成: 成功 {len(ordered_pngs)} 张, 跳过/失败 {skip_cnt} 张 | "
        f"总耗时 {time.perf_counter() - t_all:.1f} s -> {fig_dir}"
    )
    if wide_npz_root:
        print(f"  -> 宽窗 .npz 目录: {wide_npz_root}")

    if args.pdf and ordered_pngs:
        _merge_pngs_to_pdf(ordered_pngs, os.path.abspath(args.pdf))


if __name__ == "__main__":
    main()
