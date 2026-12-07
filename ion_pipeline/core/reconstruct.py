#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 3b - 多尺度 Ricker 小波谱重构与 Step 2 Debug 产物输出接口
"""

import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage, signal


@dataclass
class Step2DebugConfig:
    """Step 2 中间过程文件输出开关配置（用于在线/离线 Debug）。"""
    enabled: bool = False
    debug_dir: str = "./debug_outputs"
    save_avg_spec: bool = False      # 单帧平均频谱: avg_spec_<stem>.npz
    save_baseline: bool = False      # 本底谱: baseline_<stem>.npz
    save_reconstruct: bool = False   # 重构净信号谱: reconstruct_<stem>.npz


def _ricker_wavelet(points: int, scale: float) -> np.ndarray:
    """解析 Ricker (Mexican Hat) 小波核，与历史 scipy.signal.ricker 数学定义完全一致。"""
    a = float(scale)
    norm = 2.0 / (np.sqrt(3.0 * a) * (np.pi ** 0.25))
    wsq = a * a
    vec = np.arange(0, points, dtype=np.float64) - (points - 1.0) / 2.0
    tsq = vec * vec
    return norm * (1.0 - tsq / wsq) * np.exp(-tsq / (2.0 * wsq))


def _cwt_ricker_fft(data: np.ndarray, scales: Sequence[float]) -> np.ndarray:
    """
    基于 fftconvolve 的连续小波变换（Ricker 小波），
    兼容所有 NumPy / SciPy 版本且比时域循环卷积更快。
    """
    x = np.asarray(data, dtype=np.float64)
    n_pts = len(x)
    out = np.empty((len(scales), n_pts), dtype=np.float64)

    for idx, width in enumerate(scales):
        win_len = int(min(10.0 * float(width), n_pts))
        win_len = max(3, win_len)
        wavelet = _ricker_wavelet(win_len, float(width))[::-1]
        out[idx] = signal.fftconvolve(x, wavelet, mode="same")

    return out


def reconstruct_ion_spectrum(
    log_psd: np.ndarray,
    log_baseline: np.ndarray,
    k_high: float = 8.0,
    k_low: float = 1.8,
    smooth_len: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    多尺度小波特征融合与双门限滞后区域生长重建（在对数空间运行）。

    参数:
        log_psd:      自然对数单帧平均谱 np.log(avg_psd)
        log_baseline: 自然对数本底谱
        k_high:       种子判定严格阈值（默认 8.0，与 looper_reconstruct_8224.py 一致）
        k_low:        峰翼生长宽松阈值（默认 1.8，与 looper_reconstruct_8224.py 一致）
        smooth_len:   掩模边界高斯平滑核长度
    返回:
        rebuilt_log_psd: 重构后的完整对数谱（无信号区贴合本底，有信号区保留平滑峰形）
        pure_signal_log: 纯离子信号对数谱 (rebuilt_log_psd - log_baseline，无信号区严格为 0)
    """
    y_log = np.asarray(log_psd, dtype=np.float64)
    b_log = np.asarray(log_baseline, dtype=np.float64)
    residual = y_log - b_log

    # 1. 细尺度（捕获窄离子峰）+ 宽尺度（捕获展宽主峰）多尺度特征提取
    scales_fine = np.linspace(2.0, 10.0, 5)
    scales_wide = np.geomspace(10.0, 100.0, 15)

    cwt_fine = _cwt_ricker_fft(residual, scales_fine)
    cwt_wide = _cwt_ricker_fft(residual, scales_wide)

    energy_fine = np.max(np.maximum(cwt_fine, 0.0), axis=0)
    energy_wide = np.max(np.maximum(cwt_wide, 0.0), axis=0)
    energy_dist = 0.8 * energy_wide + 0.2 * energy_fine

    # 2. 双重滤波压制孤立单点毛刺
    energy_dist = ndimage.median_filter(energy_dist, size=5)
    energy_dist = ndimage.gaussian_filter1d(energy_dist, sigma=4.0)

    # 3. 稳健分位数噪声估计与滞后双门限区域生长
    base_level = float(np.percentile(energy_dist, 50))
    noise_floor = float(np.percentile(energy_dist, 75)) - base_level
    if noise_floor <= 1e-12:
        return b_log.copy(), np.zeros_like(b_log)

    high_mask = energy_dist > (base_level + float(k_high) * noise_floor)
    # 快速短路：若全谱无任何点超过高阈值，直接判定无离子信号
    if not np.any(high_mask):
        return b_log.copy(), np.zeros_like(b_log)

    low_mask = energy_dist > (base_level + float(k_low) * noise_floor)
    labels, n_islands = ndimage.label(low_mask)
    final_mask = np.zeros_like(low_mask, dtype=np.float64)
    for island_id in range(1, n_islands + 1):
        island_slice = (labels == island_id)
        if np.any(high_mask[island_slice]):
            final_mask[island_slice] = 1.0

    # 4. 掩模边缘平滑渐变与重构
    s_len = max(5, int(smooth_len))
    kernel = signal.windows.gaussian(s_len, std=s_len / 6.0)
    final_mask = signal.fftconvolve(final_mask, kernel / kernel.sum(), mode="same")
    final_mask = np.clip(final_mask, 0.0, 1.0)
    final_mask[final_mask < 1e-6] = 0.0

    denoised_log = signal.savgol_filter(y_log, window_length=7, polyorder=2)
    pure_signal_log = final_mask * (denoised_log - b_log)
    rebuilt_log_psd = b_log + pure_signal_log

    return rebuilt_log_psd, pure_signal_log


def _atomic_savez(target_path: str, **arrays) -> None:
    """原子保存 .npz 文件（先写 .tmp 再 rename），防止双 NAS 并发读取到半成品。"""
    os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
    tmp_path = target_path + ".tmp.npz"
    np.savez(tmp_path, **arrays)
    os.replace(tmp_path, target_path)


def save_step2_debug_artifacts(
    debug_cfg: Optional[Step2DebugConfig],
    file_stem: str,
    freqs: np.ndarray,
    avg_psd: Optional[np.ndarray] = None,
    log_psd: Optional[np.ndarray] = None,
    log_baseline: Optional[np.ndarray] = None,
    pure_signal_log: Optional[np.ndarray] = None,
    rebuilt_log_psd: Optional[np.ndarray] = None,
) -> Dict[str, str]:
    """
    根据 Step2DebugConfig 按需落盘单帧平均谱、本底谱与重构谱，返回实际写入的路径字典。
    """
    saved_paths: Dict[str, str] = {}
    if debug_cfg is None or not debug_cfg.enabled:
        return saved_paths

    if debug_cfg.save_avg_spec and avg_psd is not None:
        out_path = os.path.join(debug_cfg.debug_dir, "avg_spec", f"avg_spec_{file_stem}.npz")
        _atomic_savez(
            out_path,
            frequencies=freqs,
            psd=avg_psd,
            log_psd=log_psd if log_psd is not None else np.log(np.maximum(avg_psd, 1e-30)),
        )
        saved_paths["avg_spec"] = out_path

    if debug_cfg.save_baseline and log_baseline is not None:
        out_path = os.path.join(debug_cfg.debug_dir, "baseline", f"baseline_{file_stem}.npz")
        _atomic_savez(
            out_path,
            frequencies=freqs,
            baseline=np.exp(log_baseline),
            log_baseline=log_baseline,
        )
        saved_paths["baseline"] = out_path

    if debug_cfg.save_reconstruct and pure_signal_log is not None:
        out_path = os.path.join(debug_cfg.debug_dir, "reconstruct", f"reconstruct_{file_stem}.npz")
        _atomic_savez(
            out_path,
            frequencies=freqs,
            psd_log=pure_signal_log,
            rebuilt_log_psd=rebuilt_log_psd if rebuilt_log_psd is not None else pure_signal_log,
        )
        saved_paths["reconstruct"] = out_path

    return saved_paths
