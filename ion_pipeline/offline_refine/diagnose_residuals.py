#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
offline_refine/diagnose_residuals.py
扣掉全局共模磁场漂移 Δf_cm(t) 之后，分析各单峰（及可选指定频点）残余频漂的跨峰相关性与主成分结构。

用法示例（在 ion_pipeline 根目录下运行）：
  python -m offline_refine.diagnose_residuals \
      --npz C:/Users/van4w/Desktop/gtr-test/8226_TestModePY84_26-03-27_11-27-43/test_npz/8226_PY84ch1_2109-2110_trigger_2026-03-28T18-46-08_spectrogram.npz \
      --data-dir C:/Users/van4w/Desktop/gtr-test/8226_TestModePY84_26-03-27_11-27-43/ \
      --t-min 0.2 \
      --output resid_corr_2109-2110.png
"""

import argparse
import os
import sys
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.decay_analyzer import DecayAnalyzerConfig, PreprocessingCache, analyze_injection_peaks
from core.io_guard import parse_injection_filename
from offline_refine.diagnose_refine import _load_npz_step2, _resolve_data_dir_and_prefix
from offline_refine.field_tracker import (
    FieldTrackConfig,
    _extract_single_peak_fine_series,
    build_common_mode_psi,
    compute_nearest_neighbor_gaps,
    demodulate_and_decimate_zero_phase,
    load_injection_iq,
    track_injection_field_drift,
)


def _smooth_nan_series(y: np.ndarray, win_pts: int) -> np.ndarray:
    """对含 NaN 的残差序列做滑动均值平滑（仅在有效掩码内计算，不向暗区泄露）。"""
    out = np.full_like(y, np.nan, dtype=np.float64)
    valid = np.isfinite(y)
    if np.sum(valid) < max(3, win_pts):
        return out
    y_zero = np.where(valid, y, 0.0)
    w_mask = valid.astype(np.float64)
    num = uniform_filter1d(y_zero, size=win_pts, mode="nearest")
    den = uniform_filter1d(w_mask, size=win_pts, mode="nearest")
    ok = valid & (den > 0.5)
    out[ok] = num[ok] / den[ok]
    return out


def _pairwise_corr_matrix(mat: np.ndarray, min_overlap: int = 40) -> Tuple[np.ndarray, np.ndarray]:
    """计算 N 条含 NaN 时序在各自公共有效段上的两两皮尔逊相关系数矩阵与重叠帧数。"""
    n = mat.shape[0]
    corr = np.full((n, n), np.nan, dtype=np.float64)
    ovlp = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        for j in range(i, n):
            m = np.isfinite(mat[i]) & np.isfinite(mat[j])
            cnt = int(np.sum(m))
            ovlp[i, j] = ovlp[j, i] = cnt
            if i == j:
                corr[i, j] = 1.0 if cnt >= min_overlap else np.nan
            elif cnt >= min_overlap:
                xi = mat[i, m] - np.mean(mat[i, m])
                xj = mat[j, m] - np.mean(mat[j, m])
                denom = float(np.linalg.norm(xi) * np.linalg.norm(xj))
                val = float(np.dot(xi, xj) / denom) if denom > 1e-12 else np.nan
                corr[i, j] = corr[j, i] = val
    return corr, ovlp


def _print_corr_table(title: str, labels: List[str], corr: np.ndarray):
    print(f"\n{title}")
    header = " " * 9 + "".join(f"{lb:>8}" for lb in labels)
    print(header)
    print("-" * len(header))
    for i, lb in enumerate(labels):
        row_s = f"{lb:>8} "
        for j in range(len(labels)):
            v = corr[i, j]
            row_s += f"{v:8.3f}" if np.isfinite(v) else f"{'nan':>8}"
        print(row_s)


def main():
    parser = argparse.ArgumentParser(description="Analyze cross-peak correlation of post-dejitter residuals")
    parser.add_argument("--npz", required=True, help="Path to *_spectrogram.npz")
    parser.add_argument("--data-dir", required=True, help="Directory containing raw .data files")
    parser.add_argument("--prefix", default="", help="Optional .data filename prefix")
    parser.add_argument("--t-min", type=float, default=0.20, help="Start time (s) for correlation stats (default: 0.20)")
    parser.add_argument("--smooth-ms", type=float, default=50.0, help="Slow-drift smoothing window in ms (default: 50)")
    parser.add_argument(
        "--extra-freqs",
        type=float,
        nargs="*",
        default=None,
        help="Optional extra RF frequencies (Hz) to include, e.g. isolated line near #18 (-3000 Hz)",
    )
    parser.add_argument("--output", default="resid_corr.png", help="Output diagnostic PNG path")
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

        # 构建最终共模相位曲线 Ψ(t)
        psi_all = build_common_mode_psi(track_res.t_fine, track_res.delta_fine, len(iq_data), fs)
        nn_gaps = compute_nearest_neighbor_gaps(peaks)

        # 收集待检验目标：全部参考单峰 + 可选额外频点
        targets = []
        for p_idx in track_res.ref_indices:
            f0 = float(peaks[p_idx]["peak_pos"]) + float(track_res.aligned_offsets_hz.get(p_idx, 0.0))
            safe_r = min(140.0, max(60.0, 0.40 * float(nn_gaps[p_idx])))
            targets.append((f"#{p_idx}", f0, safe_r))

        if args.extra_freqs:
            for k, fx in enumerate(args.extra_freqs):
                targets.append((f"X{k}", float(fx), 120.0))

        t_axis = None
        raw_res_list = []
        smooth_res_list = []
        labels = []
        win_pts = max(3, int(round(args.smooth_ms / track_cfg.fine_hop_ms)))

        for lb, f_track, search_r in targets:
            z_corr, fs_bb = demodulate_and_decimate_zero_phase(
                iq_data=iq_data,
                fs=fs,
                bb_freq_hz=f_track - rf_center,
                rf_freq_hz=f_track,
                psi_rad_per_hz=psi_all,
                target_fs_hz=track_cfg.bb_fs_target_hz,
            )
            t_c, df_res, _ = _extract_single_peak_fine_series(z_corr, fs_bb, search_r, track_cfg)
            if t_axis is None:
                t_axis = t_c
            elif len(t_c) != len(t_axis):
                idx_m = np.clip(np.searchsorted(t_c, t_axis), 0, len(t_c) - 1)
                df_res = df_res[idx_m]

            # 在 t >= t_min 有效段去中位数偏置
            m_stat = np.isfinite(df_res) & (t_axis >= args.t_min)
            if np.sum(m_stat) < 20:
                continue
            df_res = df_res - float(np.nanmedian(df_res[m_stat]))
            df_sm = _smooth_nan_series(df_res, win_pts)

            labels.append(lb)
            raw_res_list.append(df_res)
            smooth_res_list.append(df_sm)
    finally:
        cache.close_all()

    raw_mat = np.vstack(raw_res_list)
    sm_mat = np.vstack(smooth_res_list)
    mask_t = t_axis >= args.t_min

    # 1. 打印单峰残差统计（t >= t_min）
    print("\n" + "=" * 92)
    print(f"Residual Correlation Diagnostics | t >= {args.t_min:.2f} s | Smooth = {args.smooth_ms:.0f} ms")
    print("-" * 92)
    sm_rms_arr = []
    for i, lb in enumerate(labels):
        r_raw = raw_mat[i, mask_t]
        r_sm = sm_mat[i, mask_t]
        m1 = np.isfinite(r_raw)
        m2 = np.isfinite(r_sm)
        raw_rms = float(np.std(r_raw[m1])) if np.any(m1) else np.nan
        sm_rms = float(np.std(r_sm[m2])) if np.any(m2) else np.nan
        sm_ptp = float(np.ptp(r_sm[m2])) if np.any(m2) else np.nan
        sm_rms_arr.append(sm_rms if np.isfinite(sm_rms) else 0.0)
        print(
            f"  {lb:>4} | active={int(np.sum(m1)):4d}/{int(np.sum(mask_t))} | "
            f"raw_rms={raw_rms:6.2f} Hz | slow_rms={sm_rms:6.2f} Hz | slow_ptp={sm_ptp:6.2f} Hz"
        )

    # 2. 打印两两相关系数矩阵（原始 + 慢漂平滑）
    corr_raw, _ = _pairwise_corr_matrix(raw_mat[:, mask_t])
    corr_sm, _ = _pairwise_corr_matrix(sm_mat[:, mask_t])
    _print_corr_table("[1] Raw Residual Pearson Correlation (t >= t_min):", labels, corr_raw)
    _print_corr_table(f"[2] Smoothed ({args.smooth_ms:.0f} ms) Slow-Drift Correlation (t >= t_min):", labels, corr_sm)

    # 3. 慢漂残差公共段 PCA（检验是否存在第二股全局磁铁扰动）
    common_t = mask_t & np.all(np.isfinite(sm_mat), axis=0)
    if np.sum(common_t) >= 30 and len(labels) >= 3:
        X = sm_mat[:, common_t]
        X = X - np.mean(X, axis=1, keepdims=True)
        _, svals, _ = np.linalg.svd(X, full_matrices=False)
        evr = (svals ** 2) / max(float(np.sum(svals ** 2)), 1e-18)
        print(
            f"\n[3] Common-Window PCA ({int(np.sum(common_t))} frames, "
            f"t in [{t_axis[common_t][0]:.2f}, {t_axis[common_t][-1]:.2f}] s):"
        )
        print("    Explained variance ratio: " + ", ".join(f"PC{k+1}={v*100:.1f}%" for k, v in enumerate(evr[:4])))
    print("=" * 92 + "\n")

    # 4. 绘图（4 面板）
    fig = plt.figure(figsize=(15, 11), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[0.9, 1.3, 1.4])

    # 面板 1：全局主共模 Δf_cm(t)
    ax0 = fig.add_subplot(gs[0, :])
    ax0.plot(track_res.t_fine, track_res.delta_fine * track_res.f_ref_mid, color="tab:blue", linewidth=1.2)
    ax0.axvline(args.t_min, color="gray", linestyle="--", linewidth=0.9, label=f"t_min={args.t_min}s")
    ax0.set_title(f"{os.path.basename(npz_name)} | Global Common-Mode Δf_cm(t)", fontsize=11)
    ax0.set_ylabel("Δf_cm (Hz)")
    ax0.set_xlabel("Time (s)")
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8)

    # 面板 2：全部单峰慢漂残差叠加（高亮慢漂最大的前 3 个峰）
    ax1 = fig.add_subplot(gs[1, :])
    top_order = np.argsort(sm_rms_arr)[::-1]
    top_set = set(top_order[: min(3, len(labels))])
    for i, lb in enumerate(labels):
        if i in top_set:
            ax1.plot(t_axis, sm_mat[i], linewidth=1.8, label=f"{lb} (slow_rms={sm_rms_arr[i]:.1f} Hz)")
        else:
            ax1.plot(t_axis, sm_mat[i], linewidth=0.9, alpha=0.45, linestyle="--", label=f"{lb} ({sm_rms_arr[i]:.1f} Hz)")
    ax1.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
    ax1.axvline(args.t_min, color="gray", linestyle="--", linewidth=0.9)
    ax1.set_title(f"Post-Dejitter Slow-Drift Residuals ({args.smooth_ms:.0f} ms smoothed)", fontsize=10.5)
    ax1.set_ylabel("Residual Δf (Hz)")
    ax1.set_xlabel("Time (s)")
    ax1.legend(fontsize=8, ncol=3, loc="upper right")
    ax1.grid(True, alpha=0.3)

    # 面板 3：残差最大的前 2 个峰直接叠加对照
    ax2 = fig.add_subplot(gs[2, 0])
    if len(top_order) >= 2:
        i1, i2 = int(top_order[0]), int(top_order[1])
        r_pair = corr_sm[i1, i2]
        ax2.plot(t_axis, sm_mat[i1], color="tab:red", linewidth=1.6, label=f"{labels[i1]} (rms={sm_rms_arr[i1]:.1f} Hz)")
        ax2.plot(t_axis, sm_mat[i2], color="tab:green", linewidth=1.6, label=f"{labels[i2]} (rms={sm_rms_arr[i2]:.1f} Hz)")
        ax2.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
        ax2.axvline(args.t_min, color="gray", linestyle="--", linewidth=0.9)
        ax2.set_title(f"Top-2 Drifting Peaks: {labels[i1]} vs {labels[i2]} (r = {r_pair:+.3f})", fontsize=10)
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Residual Δf (Hz)")
        ax2.legend(fontsize=8.5)
        ax2.grid(True, alpha=0.3)

    # 面板 4：慢漂相关系数矩阵热力图
    ax3 = fig.add_subplot(gs[2, 1])
    im = ax3.imshow(corr_sm, vmin=-1.0, vmax=1.0, cmap="coolwarm")
    ax3.set_xticks(range(len(labels)))
    ax3.set_yticks(range(len(labels)))
    ax3.set_xticklabels(labels, fontsize=8.5, rotation=45)
    ax3.set_yticklabels(labels, fontsize=8.5)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = corr_sm[i, j]
            if np.isfinite(v):
                ax3.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="black")
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    ax3.set_title(f"Smoothed Residual Correlation Matrix (t >= {args.t_min}s)", fontsize=10)

    if args.output:
        fig.savefig(args.output, dpi=150)
        print(f"[INFO] 残差相关性诊断图已保存至: {args.output}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
