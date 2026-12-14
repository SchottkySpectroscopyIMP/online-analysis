#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
offline_refine/diagnose_harmonics.py
用同一条全局共模相位曲线 Ψ(t) 核查目标离子在相邻谐波 (h-2, h-1, h, h+1, h+2) 上的去晃动表现，
用于区分“真实环内离子动量/轨道跳变”与“单频点局域伪影”。

用法示例（在 ion_pipeline 根目录下运行）：
  1) 核查 #24 的其他谐波：
     python -m offline_refine.diagnose_harmonics \
         --npz C:/Users/van4w/Desktop/gtr-test/8226_TestModePY84_26-03-27_11-27-43/test_npz/8226_PY84ch1_2109-2110_trigger_2026-03-28T18-46-08_spectrogram.npz \
         --data-dir C:/Users/van4w/Desktop/gtr-test/8226_TestModePY84_26-03-27_11-27-43/ \
         --target-freq 308725028 --label Peak24 --output harmonics_peak24.png

  2) 核查 #18 左侧圈红峰 (-2800 Hz) 的其他谐波：
     python -m offline_refine.diagnose_harmonics \
         --npz C:/Users/van4w/Desktop/gtr-test/8226_TestModePY84_26-03-27_11-27-43/test_npz/8226_PY84ch1_2109-2110_trigger_2026-03-28T18-46-08_spectrogram.npz \
         --data-dir C:/Users/van4w/Desktop/gtr-test/8226_TestModePY84_26-03-27_11-27-43/ \
         --target-freq 308699320 --label Peak18_red --output harmonics_peak18_red.png
"""

import argparse
import os
import sys
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.decay_analyzer import DecayAnalyzerConfig, PreprocessingCache, analyze_injection_peaks
from core.io_guard import parse_injection_filename
from offline_refine.diagnose_refine import _load_npz_step2, _resolve_data_dir_and_prefix
from offline_refine.field_tracker import (
    FieldTrackConfig,
    build_common_mode_psi,
    demodulate_and_decimate_zero_phase,
    load_injection_iq,
    track_injection_field_drift,
)
from offline_refine.phase_corrector import PhaseCorrectConfig, _coherent_psd, _compute_local_stft_db


def _auto_estimate_harmonic_order(
    f0: float,
    freqs: np.ndarray,
    psd_raw: np.ndarray,
    log_base: np.ndarray,
    h_min: int = 385,
    h_max: int = 415,
) -> Tuple[int, List[Tuple[float, int]]]:
    """在 .npz 平均超额谱中扫描候选谐波阶数 h，寻找 h±1, h±2 处信号最强的阶数。"""
    avg_ratio = np.mean(psd_raw, axis=0) / np.maximum(np.exp(log_base), 1e-30) - 1.0
    f_lo, f_hi = float(freqs[0]), float(freqs[-1])
    scores = []

    for h in range(h_min, h_max + 1):
        f_rev = f0 / float(h)
        s = 0.0
        for m in (-2, -1, 1, 2):
            fm = f0 + m * f_rev
            if not (f_lo + 1000.0 <= fm <= f_hi - 1000.0):
                continue
            l_i = int(np.searchsorted(freqs, fm - 350.0))
            r_i = int(np.searchsorted(freqs, fm + 350.0))
            if r_i > l_i:
                local_max = float(np.max(avg_ratio[l_i:r_i]))
                s += max(np.log1p(max(local_max, 0.0)), 0.0)
        scores.append((s, h))

    scores.sort(reverse=True)
    best_s, best_h = scores[0]
    if best_s < 0.3:
        return 400, scores[:5]
    return best_h, scores[:5]


def _snap_to_dejittered_peak(
    iq_data: np.ndarray,
    fs: float,
    rf_center: float,
    f_init: float,
    psi_all: np.ndarray,
    snap_radius_hz: float = 300.0,
) -> float:
    """在去晃动后的相干谱中，将输入频率精准对齐到 ±snap_radius_hz 内的真实峰心。"""
    z_c, fs_bb = demodulate_and_decimate_zero_phase(
        iq_data=iq_data,
        fs=fs,
        bb_freq_hz=f_init - rf_center,
        rf_freq_hz=f_init,
        psi_rad_per_hz=psi_all,
        target_fs_hz=4000.0,
    )
    f_rel, psd_c = _coherent_psd(z_c, fs_bb)
    mask = np.abs(f_rel) <= snap_radius_hz
    if not np.any(mask):
        return f_init
    idx = np.where(mask)[0]
    pk = idx[int(np.argmax(psd_c[idx]))]
    return float(f_init + f_rel[pk])


def main():
    parser = argparse.ArgumentParser(description="Check adjacent harmonics of a target peak after common-mode de-jittering")
    parser.add_argument("--npz", required=True, help="Path to *_spectrogram.npz")
    parser.add_argument("--data-dir", required=True, help="Directory containing raw .data files")
    parser.add_argument("--prefix", default="", help="Optional .data filename prefix")
    parser.add_argument("--target-freq", type=float, required=True, help="Target RF frequency in Hz (e.g. 308725028)")
    parser.add_argument("--label", default="Target", help="Label for plot title")
    parser.add_argument("--harmonic-order", type=int, default=0, help="Optional fixed harmonic order h (0 = auto-detect)")
    parser.add_argument("--orders", type=int, nargs="*", default=[-2, -1, 0, 1, 2], help="Relative harmonic offsets m")
    parser.add_argument("--zoom-hz", type=float, default=400.0, help="Half-span zoom in Hz (default: 400)")
    parser.add_argument("--stft-win-ms", type=float, default=180.0, help="STFT window length in ms (default: 180)")
    parser.add_argument("--output", default="harmonics_check.png", help="Output PNG path")
    parser.add_argument("--no-show", action="store_true", help="Do not open interactive window")
    args = parser.parse_args()

    data_dir, prefix = _resolve_data_dir_and_prefix(args.data_dir, args.npz, args.prefix)
    npz_name = os.path.basename(args.npz)
    try:
        parsed = parse_injection_filename(npz_name, prefix=prefix)
    except TypeError:
        parsed = parse_injection_filename(npz_name)
    if parsed is None:
        raise ValueError(f"无法解析注入文件名: {args.npz}")

    freqs, times, psd_raw, pure_log, log_base = _load_npz_step2(args.npz)
    cache = PreprocessingCache(data_dir=data_dir, prefix=prefix, max_size=3)

    try:
        iq_data, fs, rf_center = load_injection_iq(parsed, cache, data_dir, prefix)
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
        wf_snrs = np.array([float(s.get("active_snr", 0.0)) for s in diag.get("wf_states", [])], dtype=np.float64)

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
            cfg=FieldTrackConfig(),
        )
        psi_all = build_common_mode_psi(track_res.t_fine, track_res.delta_fine, len(iq_data), fs)

        # 1. 对齐到目标峰的真实去晃动峰心
        f0 = _snap_to_dejittered_peak(iq_data, fs, rf_center, args.target_freq, psi_all, snap_radius_hz=300.0)
        print(f"[INFO] Target {args.label}: input={args.target_freq:.2f} Hz -> snapped f0={f0:.2f} Hz")

        # 2. 自动或手动确定谐波阶数 h0
        if args.harmonic_order > 0:
            h0 = args.harmonic_order
            print(f"[INFO] Using manual harmonic order h0 = {h0}")
        else:
            h0, top_h = _auto_estimate_harmonic_order(f0, freqs, psd_raw, log_base)
            top_str = ", ".join(f"h={h}(score={s:.2f})" for s, h in top_h)
            print(f"[INFO] Auto-detected harmonic order h0 = {h0} | top candidates: {top_str}")

        f_rev = f0 / float(h0)
        print(f"[INFO] Implied f_rev = {f_rev*1e-3:.6f} kHz")

        # 3. 逐阶提取修正前/后的 STFT 与相干谱
        f_iq_lo = rf_center - 0.48 * fs
        f_iq_hi = rf_center + 0.48 * fs
        p_cfg = PhaseCorrectConfig(stft_win_ms=args.stft_win_ms)
        rows = []

        print("\n" + "=" * 90)
        print(f"{'m':>3} | {'h':>4} | {'f_m (MHz)':>12} | {'raw_snr':>8} | {'corr_snr':>8} | {'status'}")
        print("-" * 90)

        for m in args.orders:
            h_m = h0 + m
            f_m = f0 * (float(h_m) / float(h0))
            if not (f_iq_lo <= f_m <= f_iq_hi):
                print(f"{m:+3d} | {h_m:4d} | {f_m*1e-6:12.6f} | {'---':>8} | {'---':>8} | OUT_OF_BAND")
                continue

            target_fs = max(3.5 * args.zoom_hz, 4000.0)
            z_raw, fs_bb = demodulate_and_decimate_zero_phase(
                iq_data=iq_data,
                fs=fs,
                bb_freq_hz=f_m - rf_center,
                rf_freq_hz=f_m,
                psi_rad_per_hz=None,
                target_fs_hz=target_fs,
            )
            z_corr, _ = demodulate_and_decimate_zero_phase(
                iq_data=iq_data,
                fs=fs,
                bb_freq_hz=f_m - rf_center,
                rf_freq_hz=f_m,
                psi_rad_per_hz=psi_all,
                target_fs_hz=target_fs,
            )

            f_rel, psd_r = _coherent_psd(z_raw, fs_bb)
            _, psd_c = _coherent_psd(z_corr, fs_bb)
            zoom_m = np.abs(f_rel) <= args.zoom_hz

            # 简单估算局部峰值 SNR
            bg_m = (np.abs(f_rel) > args.zoom_hz) & (np.abs(f_rel) <= 0.45 * fs_bb)
            bg_r_med = float(np.median(psd_r[bg_m]))
            bg_r_std = max(float(np.median(np.abs(psd_r[bg_m] - bg_r_med))) * 1.4826, 1e-30)
            bg_c_med = float(np.median(psd_c[bg_m]))
            bg_c_std = max(float(np.median(np.abs(psd_c[bg_m] - bg_c_med))) * 1.4826, 1e-30)
            snr_r = float((np.max(psd_r[zoom_m]) - bg_r_med) / bg_r_std)
            snr_c = float((np.max(psd_c[zoom_m]) - bg_c_med) / bg_c_std)

            st_t, st_f, st_raw = _compute_local_stft_db(z_raw, fs_bb, p_cfg)
            _, _, st_corr = _compute_local_stft_db(z_corr, fs_bb, p_cfg)
            st_mask = np.abs(st_f) <= args.zoom_hz

            print(f"{m:+3d} | {h_m:4d} | {f_m*1e-6:12.6f} | {snr_r:8.1f} | {snr_c:8.1f} | OK")
            rows.append(
                {
                    "m": m,
                    "h": h_m,
                    "f_m": f_m,
                    "snr_r": snr_r,
                    "snr_c": snr_c,
                    "f_rel": f_rel[zoom_m],
                    "psd_r": psd_r[zoom_m],
                    "psd_c": psd_c[zoom_m],
                    "st_t": st_t,
                    "st_f": st_f[st_mask],
                    "st_raw": st_raw[st_mask, :],
                    "st_corr": st_corr[st_mask, :],
                }
            )
        print("=" * 90 + "\n")
    finally:
        cache.close_all()

    if not rows:
        print("[WARN] No harmonics within IQ bandwidth.")
        return

    n_rows = len(rows)
    fig = plt.figure(figsize=(16, 2.7 * n_rows + 1.0), constrained_layout=True)
    gs = fig.add_gridspec(n_rows, 3)

    for i, r in enumerate(rows):
        ax0 = fig.add_subplot(gs[i, 0])
        ax1 = fig.add_subplot(gs[i, 1])
        ax2 = fig.add_subplot(gs[i, 2])

        vmin = np.percentile(r["st_raw"], 15)
        vmax = np.percentile(r["st_corr"], 99.7)
        if vmax <= vmin:
            vmax = vmin + 1.0
        ext = [r["st_f"][0], r["st_f"][-1], r["st_t"][0], r["st_t"][-1]]

        ax0.imshow(r["st_raw"].T, aspect="auto", origin="lower", extent=ext, vmin=vmin, vmax=vmax, cmap="viridis")
        ax0.axvline(0.0, color="white", linestyle="--", linewidth=0.7, alpha=0.6)
        ax0.set_title(f"m={r['m']:+d} (h={r['h']}, {r['f_m']*1e-6:.6f} MHz) | Before", fontsize=9)
        ax0.set_xlabel("Δf (Hz)", fontsize=8)
        ax0.set_ylabel("Time (s)", fontsize=8)

        ax1.imshow(r["st_corr"].T, aspect="auto", origin="lower", extent=ext, vmin=vmin, vmax=vmax, cmap="viridis")
        ax1.axvline(0.0, color="cyan", linestyle="--", linewidth=0.7, alpha=0.7)
        ax1.set_title(f"m={r['m']:+d} (h={r['h']}) | After De-jittering (win={args.stft_win_ms:.0f}ms)", fontsize=9)
        ax1.set_xlabel("Δf (Hz)", fontsize=8)
        ax1.set_ylabel("Time (s)", fontsize=8)

        ax2.plot(r["f_rel"], r["psd_r"], color="gray", alpha=0.6, linewidth=0.8, label=f"Before (SNR={r['snr_r']:.1f})")
        ax2.plot(r["f_rel"], r["psd_c"], color="tab:red", alpha=0.9, linewidth=1.0, label=f"After (SNR={r['snr_c']:.1f})")
        ax2.axvline(0.0, color="black", linestyle=":", linewidth=0.7)
        ax2.set_title(f"m={r['m']:+d} Coherent PSD (±{args.zoom_hz:.0f} Hz)", fontsize=9)
        ax2.set_xlabel("Δf (Hz)", fontsize=8)
        ax2.legend(fontsize=7.5, loc="upper right")
        ax2.grid(True, alpha=0.3)

    fig.suptitle(
        f"{args.label} Harmonic Check | f0={f0*1e-6:.6f} MHz | h0={h0} | f_rev={f_rev*1e-3:.4f} kHz",
        fontsize=11.5,
    )
    if args.output:
        fig.savefig(args.output, dpi=150)
        print(f"[INFO] 谐波核查图已保存至: {args.output}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
