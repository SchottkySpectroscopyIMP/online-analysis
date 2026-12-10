#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 3a - 高速 Bayesian Asymmetrically Reweighted Penalized Least Squares (BrPLS)
基于五对角带状 LAPACK 求解器 (solveh_banded) 与物理平滑尺度不变降采样加速。
"""

import warnings
import numpy as np
import scipy.special as sp
from scipy.interpolate import CubicSpline
from scipy.linalg import solveh_banded


def _build_penalty_bands(length: int, lam: float) -> np.ndarray:
    """
    构造 lambda * (D^T D) 的下三角带状存储矩阵 ab (shape: (3, length))，
    适配 scipy.linalg.solveh_banded(..., lower=True):
      ab[0, i] = A[i, i]     (主对角线)
      ab[1, i] = A[i+1, i]   (第一下副对角线)
      ab[2, i] = A[i+2, i]   (第二下副对角线)
    """
    if length < 4:
        raise ValueError(f"序列长度过短 ({length})，无法构造二阶差分惩罚矩阵。")

    ab = np.zeros((3, length), dtype=np.float64)

    # 主对角线: [1, 5, 6, 6, ..., 6, 5, 1] * lam
    ab[0, 0] = 1.0 * lam
    ab[0, 1] = 5.0 * lam
    if length > 4:
        ab[0, 2:-2] = 6.0 * lam
    ab[0, -2] = 5.0 * lam
    ab[0, -1] = 1.0 * lam

    # 第一下副对角线: [-2, -4, -4, ..., -4, -2] * lam
    ab[1, 0] = -2.0 * lam
    if length > 3:
        ab[1, 1:-2] = -4.0 * lam
    ab[1, -2] = -2.0 * lam

    # 第二下副对角线: [1, 1, ..., 1] * lam
    ab[2, :-2] = 1.0 * lam

    return ab


def _brpls_banded_1d(
    y: np.ndarray,
    lam: float = 1e6,
    ratio: float = 1e-6,
    nitermax: int = 50,
) -> np.ndarray:
    """
    在 1D 序列上运行带状矩阵加速的精确 BrPLS 算法。
    数学公式与原 nonparams_est.py 中的 BrPLS 完全一致，并修复了指数溢出与循环变量覆盖问题。
    """
    y = np.asarray(y, dtype=np.float64)
    length = len(y)
    if length < 4:
        return y.copy()

    base_bands = _build_penalty_bands(length, float(lam))
    work_bands = base_bands.copy()

    beta = 0.5
    w = np.ones(length, dtype=np.float64)
    z = y.copy()

    sqrt_half_pi = np.sqrt(np.pi / 2.0)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(nitermax):
            for _ in range(nitermax):
                work_bands[0, :] = base_bands[0, :] + w
                work_bands[1, :] = base_bands[1, :]
                work_bands[2, :] = base_bands[2, :]

                zt = solveh_banded(
                    work_bands,
                    w * y,
                    lower=True,
                    overwrite_ab=True,
                    overwrite_b=True,
                    check_finite=False,
                )

                d = y - zt
                pos_mask = d > 0.0
                neg_mask = d < 0.0
                d_m = float(np.mean(d[pos_mask])) if np.any(pos_mask) else 1e-6
                d_sigma = float(np.sqrt(np.mean(d[neg_mask] ** 2))) if np.any(neg_mask) else 1e-6
                d_m = max(d_m, 1e-12)
                d_sigma = max(d_sigma, 1e-12)

                u = d / d_sigma - d_sigma / d_m
                # 防止强离子峰处 exp(u^2 / 2) 溢出产生 NaN，u > 25 时权重严格趋近于 0
                u_safe = np.minimum(u, 25.0)
                ratio_factor = (beta / max(1.0 - beta, 1e-12)) * sqrt_half_pi * (d_sigma / d_m)
                term = ratio_factor * (1.0 + sp.erf(u_safe * inv_sqrt2)) * np.exp(0.5 * (u_safe ** 2))
                w = np.where(u > 25.0, 0.0, 1.0 / (1.0 + term))

                z_norm = np.linalg.norm(z)
                if z_norm > 0.0 and (np.linalg.norm(z - zt) / z_norm) < ratio:
                    z = zt
                    break
                z = zt

            w_mean = float(np.mean(w))
            if abs(beta + w_mean - 1.0) < ratio:
                break
            beta = float(np.clip(1.0 - w_mean, 1e-6, 1.0 - 1e-6))

    return z


def estimate_baseline_brpls(
    spectrum_1d: np.ndarray,
    lam: float = 1e8,
    ratio: float = 1e-6,
    nitermax: int = 50,
    downsample_factor: int = 16,
) -> np.ndarray:
    """
    高速 BrPLS 本底估计主接口。

    参数:
        spectrum_1d:       输入 1D 频谱（强烈建议传入自然对数谱 log_psd）
        lam:               全分辨率下的平滑因子（点数 ~210k 时推荐 1e8 ~ 1e9；若传入旧版 1e6 也可）
        ratio:             收敛容差
        nitermax:          内外层最大迭代次数
        downsample_factor: 降采样加速倍率（默认 16，可将 210k 点压缩至 ~13k 点，
                           平滑因子自动按 k^4 缩放以保证物理频宽完全一致；设为 1 则全分辨率求解）
    返回:
        baseline_1d:       与 spectrum_1d 等长、同 dtype 的平滑本底数组
    """
    y = np.asarray(spectrum_1d, dtype=np.float64)
    n_pts = len(y)
    factor = max(1, int(downsample_factor))

    if factor == 1 or n_pts < factor * 32:
        z = _brpls_banded_1d(y, lam=lam, ratio=ratio, nitermax=nitermax)
        return z.astype(spectrum_1d.dtype, copy=False)

    # 分块均值降采样：保持局部对数期望无偏
    n_bins = n_pts // factor
    trim_len = n_bins * factor
    y_main = y[:trim_len].reshape(n_bins, factor).mean(axis=1)
    x_coarse = (np.arange(n_bins, dtype=np.float64) + 0.5) * factor - 0.5

    if trim_len < n_pts:
        y_tail = float(np.mean(y[trim_len:]))
        x_tail = 0.5 * (trim_len + n_pts - 1)
        y_coarse = np.append(y_main, y_tail)
        x_coarse = np.append(x_coarse, x_tail)
    else:
        y_coarse = y_main

    # 连续泛函积分尺度不变性：步长放大 k 倍时，二阶差分平滑权重按 k^4 缩放
    lam_coarse = max(float(lam) / (factor ** 4), 1.0)
    z_coarse = _brpls_banded_1d(y_coarse, lam=lam_coarse, ratio=ratio, nitermax=nitermax)

    # 三次样条插值恢复至原始全分辨率网格（边界采用自然边界条件避免翘尾）
    cs = CubicSpline(x_coarse, z_coarse, bc_type="natural", extrapolate=True)
    z_full = cs(np.arange(n_pts, dtype=np.float64))
    return z_full.astype(spectrum_1d.dtype, copy=False)
