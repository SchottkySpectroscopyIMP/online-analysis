#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
offline_refine/diagnose_refine.py
单次注入离线磁场去晃动与多离子解叠诊断脚本。

用法示例（在 ion_pipeline 根目录下运行）：
  python -m offline_refine.diagnose_refine \
      --npz C:/Users/van4w/Desktop/gtr-test/8226_TestModePY84_26-03-27_11-27-43/test_npz/8226_PY84ch1_2109-2110_trigger_2026-03-28T18-46-08_spectrogram.npz \
      --data-dir C:/Users/van4w/Desktop/gtr-test/8226_TestModePY84_26-03-27_11-27-43/ \
      --peak-idx 6 12 16 18 23 \
      --output refine_2109-2110.png
"""

import argparse
import csv
import os
import re
import sys
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np

# 确保 ion_pipeline 根目录在 sys.path 中
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.baseline import estimate_baseline_brpls
from core.decay_analyzer import DecayAnalyzerConfig, PreprocessingCache, analyze_injection_peaks
from core.io_guard import parse_injection_filename
from core.reconstruct import reconstruct_ion_spectrum
from offline_refine.field_tracker import (
    FieldTrackConfig,
    load_injection_iq,
    track_injection_field_drift,
)
from offline_refine.phase_corrector import (
    PhaseCorrectConfig,
    RefinedPeakResult,
    correct_injection_peaks,
)


def _resolve_data_dir_and_prefix(data_dir_arg: str, npz_path: str, explicit_prefix: str = ""):
    path = os.path.abspath(data_dir_arg)
    prefix = explicit_prefix.strip()
    if os.path.isfile(path) or path.lower().endswith(".data"):
        data_dir = os.path.dirname(path)
        if not prefix:
            prefix = re.sub(r"_\d+\.data$", "", os.path.basename(path))
    else:
        data_dir = path

    if not prefix:
        m = re.search(r"(PY\d+ch\d+)", os.path.basename(npz_path), flags=re.IGNORECASE)
        if m:
            prefix = m.group(1)
    if not prefix and os.path.isdir(data_dir):
        for fn in os.listdir(data_dir):
            if fn.endswith(".data"):
                prefix = re.sub(r"_\d+\.data$", "", fn)
                break
    if not prefix:
        raise ValueError("无法自动推断 .data 文件前缀，请通过 --prefix 手动指定（如 --prefix PY84ch1）")
    return data_dir, prefix


def _load_npz_step2(npz_path: str):
    with np.load(npz_path) as data:
        freqs = np.asarray(data["frequencies"], dtype=np.float64)
        times = np.asarray(data["times"], dtype=np.float64)
        psd_raw = np.asarray(data["psd_arrays"], dtype=np.float64)

    if len(freqs) == psd_raw.shape[1] + 1:
        freqs = freqs[:-1]
    if len(times) == psd_raw.shape[0] + 1:
        times = times[:-1]

    avg_psd = np.mean(psd_raw, axis=0).astype(np.float64)
    log_psd = np.log(np.maximum(avg_psd, 1e-30))
    log_base = estimate_baseline_brpls(log_psd, lam=1.0e8, downsample_factor=16)
    res = reconstruct_ion_spectrum(log_psd, log_base)
    pure_log = res[1] if isinstance(res, tuple) else res
    return freqs, times, psd_raw, pure_log, log_base


def _load_peaks_from_csv(csv_path: str) -> List[dict]:
    peaks = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            peaks.append(
                {
                    "peak_pos": float(row["peak_pos"]),
                    "err_pos": float(row.get("err_pos", np.nan)),
                    "sigma": float(row["sigma"]),
                    "valid": int(float(row.get("valid", 1))),
                    "exist_state": int(float(row.get("exist_state", 0))),
                    "exist_time": float(row.get("exist_time", 0.0)),
                }
            )
    return peaks


def _select_plot_indices(
    peaks: List[dict],
    ref_indices: List[int],
    manual_indices: Optional[List[int]] = None,
    max_rows: int = 6,
) -> List[int]:
    if manual_indices:
        return [i for i in manual_indices if 0 <= i < len(peaks)][:max_rows]

    chosen = []
    # 1. 选 2 个纯净参考单离子
    for idx in ref_indices[:2]:
        if idx not in chosen:
            chosen.append(idx)
    # 2. 选最多 2 个衰变/产生离子
    for i, p in enumerate(peaks):
        if int(p.get("exist_state", 0)) in (1, 2) and i not in chosen:
            chosen.append(i)
            if len(chosen) >= 4:
                break
    # 3. 选最多 2 个多离子重叠宽峰（例如 sigma 200~1500 Hz）
    multi_cands = [
        (float(p["sigma"]), i)
        for i, p in enumerate(peaks)
        if int(p.get("valid", 1)) == 1 and float(p["sigma"]) > 140.0 and i not in chosen
    ]
    multi_cands.sort()  # 先看中等展宽（如 ~200 Hz），再看大宽峰
    for _, i in multi_cands[:2]:
        chosen.append(i)

    return chosen[:max_rows]


def print_refine_table(track_res, refined: List[RefinedPeakResult]):
    print("\n" + "=" * 126)
    print(
        f"Field Tracking Mode: {track_res.mode} | Ref Ions ({len(track_res.ref_indices)}): {track_res.ref_indices} | "
        f"Drift RMS: {track_res.drift_rms_hz:.1f} Hz | Drift PTP: {track_res.drift_ptp_hz:.1f} Hz"
    )
    print("-" * 126)
    header = (
        f"{'#':>2} | {'orig_pos (Hz)':>14} | {'corr_pos (Hz)':>14} | {'Δf(Hz)':>7} | "
        f"{'sig0':>6} -> {'sig1':>6} | {'err0':>6} -> {'err1':>6} | {'SNR×':>5} | {'tag':>5} | {'sub_peaks'}"
    )
    print(header)
    print("-" * 126)
    for r in refined:
        tag = "REF" if r.is_ref else ("MULTI" if r.is_multion else f"st={r.exist_state}")
        df_shift = r.corr_pos - r.orig_pos
        err0_str = f"{r.orig_err_pos:6.2f}" if np.isfinite(r.orig_err_pos) else "   nan"
        err1_str = f"{r.corr_err_pos:6.2f}" if np.isfinite(r.corr_err_pos) else "   nan"
        sig1_str = f"{r.corr_sigma:6.1f}" if np.isfinite(r.corr_sigma) else "   nan"
        sub_str = f"{len(r.sub_peaks_hz)}" if len(r.sub_peaks_hz) > 1 else ""
        print(
            f"{r.index:2d} | {r.orig_pos:14.2f} | {r.corr_pos:14.2f} | {df_shift:+7.1f} | "
            f"{r.orig_sigma:6.1f} -> {sig1_str} | {err0_str} -> {err1_str} | "
            f"{r.snr_gain:5.2f} | {tag:>5} | {sub_str}"
        )
    print("=" * 126 + "\n")


def plot_refine_diagnostics(
    npz_path: str,
    track_res,
    refined: List[RefinedPeakResult],
    plot_indices: List[int],
    old_t_rel: Optional[np.ndarray] = None,
    old_delta_cm: Optional[np.ndarray] = None,
    output_path: str = "",
    show: bool = True,
):
    n_rows = len(plot_indices)
    fig = plt.figure(figsize=(17, 2.8 + 3.0 * max(n_rows, 1)), constrained_layout=True)
    gs = fig.add_gridspec(1 + max(n_rows, 1), 3, height_ratios=[1.1] + [1.5] * max(n_rows, 1))

    # 顶部通栏：旧版共模 vs 新版纯净粗轨 vs .data 精细轨迹
    ax_top = fig.add_subplot(gs[0, :])
    f_mid = track_res.f_ref_mid
    if old_t_rel is not None and old_delta_cm is not None:
        ax_top.plot(
            old_t_rel,
            old_delta_cm * f_mid,
            color="lightgray",
            linewidth=1.1,
            linestyle="--",
            label="Old pipeline Δf_cm (contaminated by wide peaks)",
        )
    ax_top.plot(
        track_res.t_coarse,
        track_res.delta_coarse * f_mid,
        color="tab:orange",
        linewidth=1.3,
        alpha=0.85,
        label="Stage 0: Pure-ref .npz coarse Δf (Hz)",
    )
    ax_top.plot(
        track_res.t_fine,
        track_res.delta_fine * f_mid,
        color="tab:blue",
        linewidth=1.4,
        label=f"Stage 2: .data fine Δf (RMS={track_res.drift_rms_hz:.1f} Hz, PTP={track_res.drift_ptp_hz:.1f} Hz)",
    )
    ax_top.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
    ax_top.set_ylabel("Δf_cm (Hz)")
    ax_top.set_xlabel("Time (s)")
    ax_top.legend(fontsize=8, loc="upper right")
    ax_top.grid(True, alpha=0.3)
    ax_top.set_title(
        f"{os.path.basename(npz_path)} | Mode={track_res.mode} | Pure Refs={track_res.ref_indices}",
        fontsize=11,
    )

    ref_map = {r.index: r for r in refined}
    for row_i, idx in enumerate(plot_indices):
        r = ref_map[idx]

        # 左列：修正前 vs 去晃动后的高分辨相干功率谱叠加
        ax_sp = fig.add_subplot(gs[1 + row_i, 0])
        if r.f_rel_hz is not None:
            ax_sp.plot(r.f_rel_hz, r.psd_raw_coh, color="tab:gray", alpha=0.65, linewidth=0.9, label="Before (raw)")
            ax_sp.plot(r.f_rel_hz, r.psd_corr_coh, color="tab:red", alpha=0.9, linewidth=1.1, label="After (de-jittered)")
            for sp_f in r.sub_peaks_hz:
                ax_sp.axvline(sp_f - r.orig_pos, color="tab:green", linestyle=":", linewidth=0.9, alpha=0.8)
            ax_sp.legend(fontsize=7.5, loc="upper right")
        ax_sp.set_xlabel(f"Δf from {r.orig_pos*1e-6:.6f} MHz (Hz)", fontsize=8)
        ax_sp.set_ylabel("Coherent PSD", fontsize=8)
        ax_sp.set_title(
            f"#{idx} σ: {r.orig_sigma:.1f}→{r.corr_sigma:.1f} Hz | err: {r.orig_err_pos:.2f}→{r.corr_err_pos:.2f} Hz | "
            f"SNR×{r.snr_gain:.2f} | sub={len(r.sub_peaks_hz)}",
            fontsize=8.5,
        )
        ax_sp.grid(True, alpha=0.3)

        # 中列：修正前局部高分辨 STFT 瀑布图
        ax_w0 = fig.add_subplot(gs[1 + row_i, 1])
        ax_w1 = fig.add_subplot(gs[1 + row_i, 2])
        if r.stft_raw_db is not None and r.stft_corr_db is not None:
            vmin = np.percentile(r.stft_raw_db, 10)
            vmax = np.percentile(r.stft_corr_db, 99.7)
            if vmax <= vmin:
                vmax = vmin + 1.0
            extent = [r.stft_f_hz[0], r.stft_f_hz[-1], r.stft_t[0], r.stft_t[-1]]

            ax_w0.imshow(r.stft_raw_db.T, aspect="auto", origin="lower", extent=extent, vmin=vmin, vmax=vmax, cmap="viridis")
            ax_w0.axvline(0.0, color="white", linestyle="--", linewidth=0.7, alpha=0.6)
            ax_w0.set_title(f"#{idx} Before De-jittering (STFT)", fontsize=8.5)
            ax_w0.set_xlabel("Δf (Hz)", fontsize=8)
            ax_w0.set_ylabel("Time (s)", fontsize=8)

            ax_w1.imshow(r.stft_corr_db.T, aspect="auto", origin="lower", extent=extent, vmin=vmin, vmax=vmax, cmap="viridis")
            ax_w1.axvline(r.corr_pos - r.orig_pos, color="cyan", linestyle="--", linewidth=0.8, alpha=0.8)
            ax_w1.set_title(f"#{idx} After Phase De-jittering (STFT)", fontsize=8.5)
            ax_w1.set_xlabel("Δf (Hz)", fontsize=8)
            ax_w1.set_ylabel("Time (s)", fontsize=8)

    if output_path:
        fig.savefig(output_path, dpi=150)
        print(f"[INFO] 离线精修诊断图已保存至: {output_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Offline single-injection magnetic field de-jittering diagnostic tool")
    parser.add_argument("--npz", required=True, help="Path to *_spectrogram.npz")
    parser.add_argument("--data-dir", required=True, help="Directory containing raw .data files")
    parser.add_argument("--prefix", default="", help="Optional .data filename prefix (e.g. PY84ch1)")
    parser.add_argument("--csv", default="", help="Optional existing online pipeline .csv (skips re-running decay_analyzer)")
    parser.add_argument("--peak-idx", type=int, nargs="*", default=None, help="Optional peak indices to visualize")
    parser.add_argument("--sigma-max", type=float, default=135.0, help="Max sigma (Hz) for pure single-ion reference")
    parser.add_argument("--output", default="", help="Optional output PNG path")
    parser.add_argument("--no-show", action="store_true", help="Do not open interactive matplotlib window")
    parser.add_argument("--stft-win-ms", type=float, default=50.0, help="Diagnostic STFT window length in ms")
    parser.add_argument("--zoom-hz", type=float, default=0.0, help="Optional half-span zoom (Hz) for spectrum/STFT plots")
    args = parser.parse_args()

    data_dir, prefix = _resolve_data_dir_and_prefix(args.data_dir, args.npz, args.prefix)
    npz_name = os.path.basename(args.npz)
    try:
        parsed = parse_injection_filename(npz_name, prefix=prefix)
    except TypeError:
        parsed = parse_injection_filename(npz_name)
    if parsed is None:
        raise ValueError(f"无法解析注入文件名: {args.npz} (prefix={prefix})")

    print(f"[INFO] Resolved data_dir={data_dir} | prefix={prefix} | seq_curr={parsed.seq_curr}")
    freqs, times, psd_raw, pure_log, log_base = _load_npz_step2(args.npz)
    times_rel = times - times[0]
    cache = PreprocessingCache(data_dir=data_dir, prefix=prefix, max_size=3)

    old_delta_cm = None
    try:
        # 1. 加载原始 IQ（含前置路径校验）
        iq_data, fs, rf_center = load_injection_iq(parsed, cache, data_dir, prefix)
        total_time = len(iq_data) / fs
        print(f"[INFO] Loaded raw IQ: {len(iq_data)} samples | fs={fs*1e-6:.3f} MHz | f_center={rf_center*1e-6:.3f} MHz | T={total_time:.6f} s")

        # 2. 获取候选峰（测试期默认直接跑一次 analyze_injection_peaks，批量期可直接读 --csv）
        if args.csv and os.path.isfile(args.csv):
            peaks = _load_peaks_from_csv(args.csv)
            # 从瀑布图快速估算每个峰的粗 SNR 用于权重
            base_lin = np.exp(log_base)
            wf_snrs = np.zeros(len(peaks), dtype=np.float64)
            for i, p in enumerate(peaks):
                bi = int(np.clip(np.searchsorted(freqs, p["peak_pos"]), 0, len(freqs) - 1))
                wf_snrs[i] = max(float(np.mean(psd_raw[:, bi]) / max(base_lin[bi], 1e-30) - 1.0), 1.0)
            print(f"[INFO] Loaded {len(peaks)} peaks from CSV: {args.csv}")
        else:
            da_cfg = DecayAnalyzerConfig()
            peaks, diag = analyze_injection_peaks(
                parsed=parsed,
                freqs=freqs,
                pure_signal_log=pure_log,
                psd_arrays_raw=psd_raw,
                times_arr=times,
                log_baseline=log_base,
                cache=cache,
                cfg=da_cfg,
                return_diagnostics=True,
            )
            times_rel = diag["times_rel"]
            total_time = float(diag.get("total_time", total_time))
            old_delta_cm = diag.get("global_delta_cm")
            wf_states = diag.get("wf_states", [])
            wf_snrs = np.array([float(s.get("active_snr", 0.0)) for s in wf_states], dtype=np.float64)

        # 3. 磁场共模晃动追踪（全自动 ROI + δ-空间互相关 + Viterbi 寻迹）
        track_cfg = FieldTrackConfig()
        track_res = track_injection_field_drift(
            freqs=freqs,
            times_rel=times_rel,
            psd_raw=psd_raw,
            log_base=log_base,
            peaks=peaks,
            wf_snrs=wf_snrs,
            iq_data=iq_data,
            fs=fs,
            rf_center_freq=rf_center,
            cfg=track_cfg,
        )

        # 4. 全离子时域相位反补偿与高分辨重提取（Stage 3）
        plot_indices = _select_plot_indices(peaks, track_res.ref_indices, manual_indices=args.peak_idx)
        corr_cfg = PhaseCorrectConfig(multion_sigma_thresh_hz=args.sigma_max + 5.0)
        refined = correct_injection_peaks(
            peaks=peaks,
            iq_data=iq_data,
            fs=fs,
            rf_center_freq=rf_center,
            total_time=total_time,
            track_res=track_res,
            cfg=corr_cfg,
            keep_spectra_indices=plot_indices,
        )
    finally:
        cache.close_all()

    print_refine_table(track_res, refined)
    plot_refine_diagnostics(
        npz_path=args.npz,
        track_res=track_res,
        refined=refined,
        plot_indices=plot_indices,
        old_t_rel=times_rel,
        old_delta_cm=old_delta_cm,
        output_path=args.output,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
