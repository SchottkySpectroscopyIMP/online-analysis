#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
offline_refine/plot_wide_window_compare.py
方案 A：复用 run_refine.py 已追踪出的共模磁场轨迹 (drift_times, drift_delta)，
从原始 .data 一次性解调覆盖 204Au79(1)+ / 204Au79(0)+ / 204Hg79(0)+ 的统一宽频窗，
批量绘制每次注入三峰同框的修正前/后 STFT 瀑布图与高分辨相干谱对比，并可选保存宽窗 .npz。
"""

import argparse
import glob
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


# 相对 204Au79(1)+ 的经验频差偏移 (Hz)，仅用于在未入表时画预期位置淡参考线
EXPECTED_OFFSET_FROM_ISO_HZ = {
    "204Au79(0)+": 1568.0,
    "204Hg79(0)+": 4602.0,
}

ION_STYLE = {
    "204Au79(1)+": {"short": "Au(1)+", "color": "#ff4d4d"},
    "204Au79(0)+": {"short": "Au(0)+", "color": "#00e5ff"},
    "204Hg79(0)+": {"short": "Hg(0)+", "color": "#ffd54f"},
}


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
    # 留足多相滤波通带余量（fs=5 MHz -> 20 kHz 为精确整数 250 倍降采样）
    target_fs = max(2.6 * (f_max_hz - f_min_hz), 20000.0)
    total_time = len(iq_data) / fs

    # 1. 构建全注入统一共模相位曲线 Ψ(t)，一次解调覆盖全部三种峰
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

    # 若存在短寿命 204Au79(1)+，额外算一段仅覆盖其真实存活期的相干谱用于局部叠加显示
    ion_map = {str(r.get("ion", "")): r for r in rows}
    iso_short_f_khz = None
    iso_short_db = None
    if "204Au79(1)+" in ion_map:
        r_iso = ion_map["204Au79(1)+"]
        t_iso = _finite_float(r_iso, "exist_time")
        f_iso_c = _finite_float(r_iso, "peak_pos_corr", _finite_float(r_iso, "peak_pos"))
        if np.isfinite(t_iso) and 0.04 < t_iso < 0.80 * total_time and np.isfinite(f_iso_c):
            i_end = min(len(z_corr), max(32, int(round(t_iso * fs_bb))))
            sf_rel, spsd = _coherent_psd(z_corr[:i_end], fs_bb)
            sf_abs = f_center + sf_rel
            sm = np.abs(sf_abs - f_iso_c) <= 600.0
            if np.any(sm):
                df_s = float(sf_abs[1] - sf_abs[0]) if len(sf_abs) > 1 else 1.0
                spsd_sm = gaussian_filter1d(spsd[sm], sigma=max(0.8, 1.5 / max(df_s, 1e-6)))
                iso_short_f_khz = (sf_abs[sm] - f_ref_base_hz) * 1e-3
                iso_short_db = 10.0 * np.log10(np.maximum(spsd_sm, 1e-30))

    # 4. 可选保存三峰合一宽窗 .npz（键名兼容 run_refine.py）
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

    # 5. 使用线程安全的 OO Figure 接口绘制三峰同框对比图
    fig = Figure(figsize=(16.5, 11.0), constrained_layout=True)
    canvas = FigureCanvasAgg(fig)
    gs = fig.add_gridspec(3, 2, height_ratios=[0.85, 2.2, 1.35])

    # --- 顶部通栏：共模磁场频漂轨迹 ---
    ax_top = fig.add_subplot(gs[0, :])
    df_cm_hz = drift_delta * f_center
    ax_top.plot(drift_t, df_cm_hz, color="tab:blue", lw=1.2, label="Common-mode dF_cm(t)")
    ax_top.axhline(0.0, color="gray", ls=":", lw=0.8)

    t_iso_decay = np.nan
    if "204Au79(1)+" in ion_map:
        t_iso_decay = _finite_float(ion_map["204Au79(1)+"], "exist_time")
        if np.isfinite(t_iso_decay) and 0.0 < t_iso_decay < total_time:
            ax_top.axvline(t_iso_decay, color="tab:red", ls="--", lw=1.1, label=f"Au(1)+ decay t={t_iso_decay:.3f}s")
            ax_top.axvspan(0.0, t_iso_decay, color="tab:red", alpha=0.08)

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

    # --- 中排左/右：修正前 vs 修正后统一 7.2 kHz 宽窗 STFT 瀑布图 ---
    ax_raw = fig.add_subplot(gs[1, 0])
    ax_cor = fig.add_subplot(gs[1, 1], sharex=ax_raw, sharey=ax_raw)

    f_st_khz = (st_f_abs - f_ref_base_hz) * 1e-3
    extent = [float(f_st_khz[0]), float(f_st_khz[-1]), float(st_t[0]), float(st_t[-1])]

    # 强制共用同一色标，直观对比能量聚焦效果
    vmin = float(np.percentile(st_raw_db_sub, 15))
    vmax = float(np.percentile(st_corr_db_sub, 99.8))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin, vmax = float(np.nanmin(st_corr_db_sub)), float(np.nanmax(st_corr_db_sub)) + 1.0

    ax_raw.imshow(st_raw_db_sub.T, aspect="auto", origin="lower", extent=extent, vmin=vmin, vmax=vmax, cmap="viridis")
    ax_cor.imshow(st_corr_db_sub.T, aspect="auto", origin="lower", extent=extent, vmin=vmin, vmax=vmax, cmap="viridis")

    # 标注衰变时间横线
    if np.isfinite(t_iso_decay) and 0.0 < t_iso_decay < total_time:
        ax_raw.axhline(t_iso_decay, color="white", ls=":", lw=1.0, alpha=0.85)
        ax_cor.axhline(t_iso_decay, color="white", ls=":", lw=1.0, alpha=0.85)

    # 标注各入表离子位置 + 未入表离子的预期参考位置
    f_iso_ref_orig = _finite_float(ion_map.get("204Au79(1)+", {}), "peak_pos")
    f_iso_ref_corr = _finite_float(ion_map.get("204Au79(1)+", {}), "peak_pos_corr", f_iso_ref_orig)
    t_top_lbl = float(st_t[-1]) * 0.965

    for ion_key in ("204Au79(1)+", "204Au79(0)+", "204Hg79(0)+"):
        style = ION_STYLE[ion_key]
        if ion_key in ion_map:
            rr = ion_map[ion_key]
            fo = _finite_float(rr, "peak_pos")
            fc = _finite_float(rr, "peak_pos_corr", fo)
            if np.isfinite(fo):
                xo = (fo - f_ref_base_hz) * 1e-3
                ax_raw.axvline(xo, color=style["color"], ls="--", lw=0.9, alpha=0.8)
                ax_raw.text(xo, t_top_lbl, style["short"], color=style["color"], fontsize=8, ha="center", va="top",
                            bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.55))
            if np.isfinite(fc):
                xc = (fc - f_ref_base_hz) * 1e-3
                ax_cor.axvline(xc, color=style["color"], ls="--", lw=0.9, alpha=0.85)
                ax_cor.text(xc, t_top_lbl, style["short"], color=style["color"], fontsize=8, ha="center", va="top",
                            bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.55))
        elif ion_key in EXPECTED_OFFSET_FROM_ISO_HZ and np.isfinite(f_iso_ref_corr):
            # 未入表离子：在预期位置画淡虚线方便排查漏检弱峰
            x_exp = (f_iso_ref_corr + EXPECTED_OFFSET_FROM_ISO_HZ[ion_key] - f_ref_base_hz) * 1e-3
            if extent[0] <= x_exp <= extent[1]:
                ax_raw.axvline(x_exp, color="white", ls=":", lw=0.75, alpha=0.4)
                ax_cor.axvline(x_exp, color="white", ls=":", lw=0.75, alpha=0.45)
                ax_cor.text(x_exp, t_top_lbl, f"({style['short']}?)", color="lightgray", fontsize=7.5, ha="center", va="top",
                            bbox=dict(boxstyle="round,pad=0.12", fc="black", ec="none", alpha=0.45))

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

    if iso_short_f_khz is not None and iso_short_db is not None:
        ax_coh.plot(
            iso_short_f_khz,
            iso_short_db,
            color="darkorange",
            alpha=0.9,
            lw=1.0,
            label=f"After Au(1)+ active window (0..{t_iso_decay:.3f}s)",
        )

    # 标注各入表离子精修指标
    info_chunks = []
    for ion_key in ("204Au79(1)+", "204Au79(0)+", "204Hg79(0)+"):
        if ion_key not in ion_map:
            continue
        rr = ion_map[ion_key]
        style = ION_STYLE[ion_key]
        fc = _finite_float(rr, "peak_pos_corr", _finite_float(rr, "peak_pos"))
        sig0 = _finite_float(rr, "sigma")
        sig1 = _finite_float(rr, "sigma_corr")
        err1 = _finite_float(rr, "err_pos_corr")
        gain = _finite_float(rr, "snr_gain")
        is_anom = _safe_int(rr, "is_anomalous_drift", 0)
        tag = "[ANOM]" if is_anom else ""
        if np.isfinite(fc):
            xc = (fc - f_ref_base_hz) * 1e-3
            ax_coh.axvline(xc, color=style["color"], ls="--", lw=0.9, alpha=0.8)
        info_chunks.append(f"{style['short']}{tag}: sig {sig0:.0f}->{sig1:.2f}Hz, err={err1:.2f}Hz, SNRx{gain:.1f}")

    ax_coh.set_xlim(extent[0], extent[1])
    y_lo = float(np.percentile(coh_raw_db, 5)) - 2.0
    y_hi = float(max(np.max(coh_cor_db), np.max(iso_short_db) if iso_short_db is not None else -1e9)) + 3.0
    if np.isfinite(y_lo) and np.isfinite(y_hi) and y_hi > y_lo:
        ax_coh.set_ylim(y_lo, y_hi)

    ax_coh.set_xlabel(x_label_str, fontsize=9)
    ax_coh.set_ylabel("Coherent PSD (dB, 2 Hz smooth)", fontsize=9)
    ax_coh.set_title(" | ".join(info_chunks), fontsize=8.5)
    ax_coh.legend(fontsize=8, loc="upper right")
    ax_coh.grid(True, alpha=0.3)

    # 总标题：展示配对频差变化
    pair_str = ""
    if "204Au79(0)+" in ion_map and "204Au79(1)+" in ion_map:
        r_gs = ion_map["204Au79(0)+"]
        r_iso = ion_map["204Au79(1)+"]
        df0 = _finite_float(r_gs, "peak_pos") - _finite_float(r_iso, "peak_pos")
        df1 = _finite_float(r_gs, "peak_pos_corr") - _finite_float(r_iso, "peak_pos_corr")
        if np.isfinite(df0) and np.isfinite(df1):
            pair_str = f" | dF(Au_gs-Au_iso): {df0:.1f} -> {df1:.2f} Hz ({df1 - df0:+.1f} Hz)"
    if "204Hg79(0)+" in ion_map and "204Au79(1)+" in ion_map:
        r_hg = ion_map["204Hg79(0)+"]
        r_iso = ion_map["204Au79(1)+"]
        df_hg = _finite_float(r_hg, "peak_pos_corr") - _finite_float(r_iso, "peak_pos_corr")
        if np.isfinite(df_hg):
            pair_str += f" | dF(Hg-Au_iso): {df_hg:.2f} Hz"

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
    parser = argparse.ArgumentParser(description="方案 A：复用共模频漂一次性解调并绘制三峰同框修正前后对比图")
    parser.add_argument("--out-dir", required=True, help="run_refine.py 的 --out-dir 根目录（含 *_refined.csv 与 stft_npz/）")
    parser.add_argument("--data-dir", required=True, help="原始 .data 目录")
    parser.add_argument("--refined-csv", default="", help="可选：显式指定 *_refined.csv（默认自动在 --out-dir 查找）")
    parser.add_argument("--prefix", default="", help="可选：.data 前缀（默认自动推断，如 PY84ch1）")
    parser.add_argument("--fig-dir", default="", help="输出 PNG 目录（默认 <out-dir>/qa_wide_plots）")
    parser.add_argument("--pdf", default="", help="可选：合并输出单个多页 PDF 的路径")
    parser.add_argument("--save-wide-npz", action="store_true", help="同时将三峰合一宽窗 STFT/相干谱保存至 <out-dir>/wide_stft_npz/")
    parser.add_argument("--f-min", type=float, default=309250400.0, help="统一宽窗下界 (Hz，默认 309250400)")
    parser.add_argument("--f-max", type=float, default=309257600.0, help="统一宽窗上界 (Hz，默认 309257600)")
    parser.add_argument("--f-ref-base", type=float, default=309250000.0, help="横轴显示的基准参考频率 (Hz，默认 309250000)")
    parser.add_argument("--stft-win-ms", type=float, default=50.0, help="STFT 窗长 (ms，默认 50)")
    parser.add_argument("--dpi", type=int, default=140, help="PNG 分辨率 (默认 140)")
    parser.add_argument("--workers", type=int, default=4, help="并发解调与绘图线程数 (默认 4)")
    parser.add_argument("--only-paired", action="store_true", help="仅绘制同时含 204Au79(1)+ 与 204Au79(0)+ 的注入")
    parser.add_argument("--only-unpaired", action="store_true", help="仅绘制未配对注入（排查去晃动后浮现的弱子核/Hg 峰）")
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

    # 筛选待处理注入，并按 seq_curr 分组以顺序复用 .data 缓存
    raw_tasks = []
    for fname, grp in df.groupby("filename", sort=False):
        rows = grp.to_dict(orient="records")
        ions = {str(r.get("ion", "")) for r in rows}
        is_paired = {"204Au79(1)+", "204Au79(0)+"} <= ions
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

    # 按 seq_curr、trigger_index 排序，保证 .data 顺次读取零重复 I/O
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
        f"{len(seq_groups)} .data files | Window=[{args.f_min*1e-6:.6f}, {args.f_max*1e-6:.6f}] MHz "
        f"| workers={args.workers} | save_wide_npz={args.save_wide_npz}"
    )
    os.makedirs(fig_dir, exist_ok=True)

    cache = PreprocessingCache(data_dir=data_dir, prefix=prefix, max_size=3)
    results_map: Dict[int, str] = {}
    done_cnt = 0
    skip_cnt = 0
    t_all = time.perf_counter()

    # 限制同时在飞任务数，控制内存峰值（每条 5 s IQ 约 200 MB）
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
                        # 主线程顺序读取 IQ，确保 PreprocessingCache 绝对线程安全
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
                        args.f_min,
                        args.f_max,
                        args.f_ref_base,
                        args.stft_win_ms,
                        fig_dir,
                        wide_npz_root,
                        args.dpi,
                    )
                    in_flight.add(fut)
                    if len(in_flight) >= max_in_flight:
                        _drain_some(wait_all=False)

                # 当前 seq_curr 的 IQ 已全部读完，立即淘汰旧 .data 缓存释放内存
                cache.prune_below(seq_curr + 1)

            _drain_some(wait_all=True)
    finally:
        cache.close_all()

    ordered_pngs = [results_map[k] for k in sorted(results_map.keys())]
    print(
        f"\n[DONE] 三峰同框批量对比完成: 成功 {len(ordered_pngs)} 张, 跳过/失败 {skip_cnt} 张 | "
        f"总耗时 {time.perf_counter() - t_all:.1f} s -> {fig_dir}"
    )
    if wide_npz_root:
        print(f"  -> 三峰合一宽窗 .npz 目录: {wide_npz_root}")

    if args.pdf and ordered_pngs:
        _merge_pngs_to_pdf(ordered_pngs, os.path.abspath(args.pdf))


if __name__ == "__main__":
    main()
