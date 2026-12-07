#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 3 验证脚本：测试加速版 BrPLS 本底估计、FFT-Ricker 谱重构及 Debug 文件输出
"""

import argparse
import os
import time
import numpy as np

from core.baseline import estimate_baseline_brpls
from core.reconstruct import (
    Step2DebugConfig,
    reconstruct_ion_spectrum,
    save_step2_debug_artifacts,
)


def main():
    parser = argparse.ArgumentParser(description="测试 Phase 3 本底估计与谱重构")
    parser.add_argument("--npz", required=True, help="单个注入 .npz 文件路径")
    parser.add_argument("--lam", type=float, default=1e8, help="BrPLS 平滑因子 (推荐 1e8 ~ 1e9)")
    parser.add_argument("--downsample", type=int, default=16, help="BrPLS 降采样加速倍率 (1=全分辨率)")
    parser.add_argument("--k-high", type=float, default=8.0, help="CWT 种子高阈值")
    parser.add_argument("--k-low", type=float, default=1.8, help="CWT 边界低阈值")
    parser.add_argument("--debug-dir", type=str, default="./debug_phase3", help="Debug 中间文件输出目录")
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


if __name__ == "__main__":
    main()
