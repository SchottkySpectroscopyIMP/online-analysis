#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 3 验证脚本：测试加速版 BrPLS 本底估计、FFT-Ricker 谱重构、Debug 文件输出与双图可视化
"""

import argparse
import os
import sys
import time
import numpy as np

from core.baseline import estimate_baseline_brpls
from core.reconstruct import (
    Step2DebugConfig,
    reconstruct_ion_spectrum,
    save_step2_debug_artifacts,
)


def plot_step2_debug(
    freqs: np.ndarray,
    log_psd: np.ndarray,
    log_baseline: np.ndarray,
    pure_signal_log: np.ndarray,
    title_stem: str,
    save_png_path: str,
    show_plot: bool = True,
) -> None:
    """绘制上下 sharex 对比图：上图 avg_spec(蓝) + baseline(橙)，下图 reconstruct 净信号。"""
    import matplotlib

    # 若无图形界面环境或指定不弹窗，自动切换至无头后端防止报错
    if not show_plot or (sys.platform != "win32" and not os.environ.get("DISPLAY")):
        matplotlib.use("Agg")
        show_plot = False

    import matplotlib.pyplot as plt

    ln_to_db = 10.0 / np.log(10.0)
    freq_mhz = freqs * 1e-6
    avg_db = log_psd * ln_to_db
    base_db = log_baseline * ln_to_db
    recon_db = pure_signal_log * ln_to_db

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(13, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.2, 1.0]},
    )

    # 上图：原始单帧平均谱（蓝）与 BrPLS 估计本底（橙）
    ax_top.plot(freq_mhz, avg_db, color="tab:blue", lw=0.8, alpha=0.85, label="Avg Spectrum")
    ax_top.plot(freq_mhz, base_db, color="tab:orange", lw=1.6, label="BrPLS Baseline")
    ax_top.set_ylabel("PSD [dB]")
    ax_top.set_title(f"Step 2 Baseline & Spectrum Reconstruction — {title_stem}")
    ax_top.grid(True, ls="--", alpha=0.4)
    ax_top.legend(loc="upper right")

    # 下图：去本底后的重构纯离子信号谱
    ax_bot.plot(freq_mhz, recon_db, color="tab:green", lw=1.0, label="Reconstructed Net Signal")
    ax_bot.axhline(0.0, color="gray", ls=":", lw=0.9)
    ax_bot.set_xlabel("Frequency [MHz]")
    ax_bot.set_ylabel("Net Signal [dB]")
    ax_bot.grid(True, ls="--", alpha=0.4)
    ax_bot.legend(loc="upper right")

    # 关闭 MHz 坐标轴科学计数法偏移，确保放大到 100 Hz 级窄峰时完整显示频率数值
    ax_bot.ticklabel_format(axis="x", style="plain", useOffset=False)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(save_png_path)), exist_ok=True)
    fig.savefig(save_png_path, dpi=200)
    print(f"  [Plot 已保存]  preview_png  -> {os.path.abspath(save_png_path)}")

    if show_plot:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="测试 Phase 3 本底估计、谱重构与可视化")
    parser.add_argument("--npz", required=True, help="单个注入 .npz 文件路径")
    parser.add_argument("--lam", type=float, default=1e8, help="BrPLS 平滑因子 (推荐 1e8 ~ 1e9)")
    parser.add_argument("--downsample", type=int, default=16, help="BrPLS 降采样加速倍率 (1=全分辨率)")
    parser.add_argument("--k-high", type=float, default=8.0, help="CWT 种子高阈值")
    parser.add_argument("--k-low", type=float, default=1.8, help="CWT 边界低阈值")
    parser.add_argument("--debug-dir", type=str, default="./debug_phase3", help="Debug 中间文件与图像输出目录")
    parser.add_argument("--no-show", action="store_true", help="仅保存 PNG 图像，不弹出交互窗口")
    args = parser.parse_args()

    file_stem = os.path.splitext(os.path.basename(args.npz))[0]
    with np.load(args.npz) as loader:
        psd_arrays = loader["psd_arrays"]
        freqs_raw = loader["frequencies"]
        freqs = freqs_raw[:-1] if len(freqs_raw) == psd_arrays.shape[1] + 1 else freqs_raw

    avg_psd = np.mean(psd_arrays, axis=0).astype(np.float64)
    log_psd = np.log(np.maximum(avg_psd, 1e-30))

    t0 = time.perf_counter()
    log_baseline = estimate_baseline_brpls(
        log_psd,
        lam=args.lam,
        downsample_factor=args.downsample,
    )
    t_base = time.perf_counter() - t0

    t1 = time.perf_counter()
    rebuilt_log_psd, pure_signal_log = reconstruct_ion_spectrum(
        log_psd,
        log_baseline,
        k_high=args.k_high,
        k_low=args.k_low,
    )
    t_recon = time.perf_counter() - t1

    nonzero_bins = int(np.count_nonzero(pure_signal_log))
    max_snr_db = float(np.max(pure_signal_log) * 10.0 / np.log(10.0)) if nonzero_bins > 0 else 0.0

    print(f"文件: {os.path.basename(args.npz)} (点数: {len(avg_psd)})")
    print(f"  BrPLS 本底估计耗时 (downsample={args.downsample}): {t_base * 1000:.2f} ms")
    print(f"  FFT-Ricker 谱重构耗时: {t_recon * 1000:.2f} ms")
    print(f"  检出非零信号频点数: {nonzero_bins} | 最大净峰高度: {max_snr_db:.2f} dB")

    debug_cfg = Step2DebugConfig(
        enabled=True,
        debug_dir=args.debug_dir,
        save_avg_spec=True,
        save_baseline=True,
        save_reconstruct=True,
    )
    saved = save_step2_debug_artifacts(
        debug_cfg=debug_cfg,
        file_stem=file_stem,
        freqs=freqs,
        avg_psd=avg_psd,
        log_psd=log_psd,
        log_baseline=log_baseline,
        pure_signal_log=pure_signal_log,
        rebuilt_log_psd=rebuilt_log_psd,
    )
    for k, p in saved.items():
        print(f"  [Debug 已保存] {k:<12} -> {os.path.abspath(p)}")

    png_path = os.path.join(args.debug_dir, f"preview_{file_stem}.png")
    plot_step2_debug(
        freqs=freqs,
        log_psd=log_psd,
        log_baseline=log_baseline,
        pure_signal_log=pure_signal_log,
        title_stem=file_stem,
        save_png_path=png_path,
        show_plot=not args.no_show,
    )


if __name__ == "__main__":
    main()
