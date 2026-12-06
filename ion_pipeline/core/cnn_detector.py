#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 2 - 通用平移不变离子信号 CNN 检测器（支持 PY82 / PY84 跨 Q 值、跨中心频率通用）
"""

from functools import lru_cache
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import oaconvolve, savgol_coeffs

# 物理去本底窗口宽度 (Hz)：远宽于单离子峰(~600Hz底座)，远窄于高Q腔宽(PY84 ~31kHz)
DEFAULT_BG_BANDWIDTHS_HZ: Tuple[float, ...] = (1500.0, 4500.0, 12000.0)
DEFAULT_DF_HZ: float = 4.0e6 / 209715.0  # 默认频点间隔 (~19.07 Hz)


@lru_cache(maxsize=32)
def _cached_savgol_kernel(win_len: int, polyorder: int = 2) -> np.ndarray:
    """缓存二阶 Savitzky-Golay 卷积核（对称核），避免每次重复计算。"""
    return savgol_coeffs(win_len, polyorder=polyorder).astype(np.float32)


def load_spectrum_from_npz(npz_path: str) -> Tuple[np.ndarray, float]:
    """
    从 .npz 文件读取线性单帧平均谱和频率步长 df_hz。
    """
    with np.load(npz_path) as loader:
        if "psd_arrays" in loader:
            avg_psd = np.mean(loader["psd_arrays"], axis=0).astype(np.float32)
        elif "psd" in loader:
            avg_psd = np.asarray(loader["psd"], dtype=np.float32)
        else:
            raise KeyError(f"{npz_path} 缺少 'psd_arrays' 或 'psd' 字段")

        if "frequencies" in loader and len(loader["frequencies"]) >= 2:
            freqs = loader["frequencies"]
            df_hz = float(abs(freqs[1] - freqs[0]))
        else:
            df_hz = DEFAULT_DF_HZ

    return avg_psd, df_hz


def preprocess_spectrum(
    avg_psd: np.ndarray,
    df_hz: float = DEFAULT_DF_HZ,
    bg_bandwidths_hz: Sequence[float] = DEFAULT_BG_BANDWIDTHS_HZ,
    snr_scale: float = 3.0,
) -> np.ndarray:
    """
    将 1D 线性平均谱转换为剥离谐振腔包络（含高Q腔顶曲率）的多尺度局部 SNR 特征。
    返回形状: (len(bg_bandwidths_hz), L), dtype=float32
    """
    psd = np.asarray(avg_psd, dtype=np.float32)
    n_pts = len(psd)
    # 对数域 (dB)：乘性腔体增益转为加性光滑背景
    db = (10.0 * np.log10(np.maximum(psd, 1e-18))).astype(np.float32)

    channels = []
    step = max(1, n_pts // 50000)

    for bw_hz in bg_bandwidths_hz:
        # 将物理带宽换算为奇数点数窗口
        w = int(round(float(bw_hz) / max(df_hz, 1e-6)))
        w = max(5, min(w, n_pts if n_pts % 2 == 1 else n_pts - 1))
        if w % 2 == 0:
            w += 1

        # 二阶 Savitzky-Golay (oaconvolve 加速) + 边缘复制填充，彻底消除腔顶曲率与边界伪影
        kernel = _cached_savgol_kernel(w, polyorder=2)
        padded = np.pad(db, pad_width=w // 2, mode="edge")
        trend = oaconvolve(padded, kernel, mode="valid").astype(np.float32)
        residual = db - trend

        # 稳健局部噪声估计 (MAD -> sigma)
        sample = residual[::step]
        med = float(np.median(sample))
        mad = float(np.median(np.abs(sample - med)))
        sigma = mad / 0.6745 + 1e-6

        snr = (residual - med) / sigma
        ch = np.arcsinh(snr / snr_scale).astype(np.float32)
        channels.append(ch)

    return np.stack(channels, axis=0)


class UniversalSpectrumCNN(nn.Module):
    """
    严格平移不变的 1D CNN：
    - 第一层 kernel=11 (~210 Hz) 精准匹配 ~100 Hz sigma 单离子峰
    - Global Max + Top-K Mean + Avg 三路全局池化，彻底消除绝对频率记忆
    """

    def __init__(
        self,
        in_channels: int = len(DEFAULT_BG_BANDWIDTHS_HZ),
        topk: int = 8,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.topk = topk

        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=11, stride=2, padding=5, bias=False),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=4, stride=4),

            nn.Conv1d(16, 32, kernel_size=9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=4, stride=4),

            nn.Conv1d(32, 64, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=4, stride=4),

            nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
        )

        self.classifier = nn.Sequential(
            nn.Linear(128 * 3, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.features(x)
        max_pool = feat_map.max(dim=-1).values
        avg_pool = feat_map.mean(dim=-1)
        k = min(self.topk, feat_map.size(-1))
        topk_pool = torch.topk(feat_map, k=k, dim=-1).values.mean(dim=-1)

        pooled = torch.cat([max_pool, topk_pool, avg_pool], dim=1)
        return self.classifier(pooled).squeeze(-1)


class IonCNNDetector:
    """面向下游流水线与盲测脚本的统一推理封装。"""

    def __init__(
        self,
        checkpoint_path: str,
        threshold: Optional[float] = None,
        device: str = "cpu",
        num_threads: int = 1,
    ):
        if device == "cpu" and num_threads > 0:
            torch.set_num_threads(num_threads)

        self.device = torch.device(device)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        self.config: Dict = ckpt.get("config", {})
        self.bg_bandwidths_hz: Tuple[float, ...] = tuple(
            self.config.get("bg_bandwidths_hz", DEFAULT_BG_BANDWIDTHS_HZ)
        )
        self.snr_scale: float = float(self.config.get("snr_scale", 3.0))
        self.topk: int = int(self.config.get("topk", 8))
        self.threshold: float = (
            float(threshold)
            if threshold is not None
            else float(self.config.get("recommended_threshold", 0.35))
        )

        self.model = UniversalSpectrumCNN(
            in_channels=len(self.bg_bandwidths_hz),
            topk=self.topk,
            dropout=0.0,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict_from_psd(self, avg_psd: np.ndarray, df_hz: float = DEFAULT_DF_HZ) -> Tuple[bool, float]:
        feats = preprocess_spectrum(avg_psd, df_hz, self.bg_bandwidths_hz, self.snr_scale)
        tensor = torch.from_numpy(feats).unsqueeze(0).to(self.device)
        prob = float(torch.sigmoid(self.model(tensor)).item())
        return (prob >= self.threshold), prob

    def predict_from_npz(self, npz_path: str) -> Tuple[bool, float]:
        avg_psd, df_hz = load_spectrum_from_npz(npz_path)
        return self.predict_from_psd(avg_psd, df_hz)
