#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 4b - Step 3 精细离子信息与衰变时间提取模块（定版重构）

核心机制：
1. 对数域寻峰 + 线性域矩估计（同次注入内稳定与合并离子采用统一的整注入加权频率口径）；
2. 基于等时性环共模关系 df/f = (1/gamma_t^2) * dB/B 的留二法共模晃动合并、
   回弹兜底合并，以及单离子连续慢漂脊线合并（<= 1.2 kHz）；
3. 基于局部静默邻域 98% 截尾均值/标准差的无偏瀑布图净功率提取，
   配合可见性校验（不可见弱离子标记 valid=0）与 BIC 单变点 + 单侧物理归零状态机；
4. 尊重白兔系统原生采样时钟的局部 IQ 下变频包络解调（自动屏蔽 t=0 注入瞬态尖峰），
   单离子采用局部 erf 拟合，真子母核配对采用共享 t0 的双曲线联合 erf 拟合；
   拟合失败时诚实回退至瀑布图变点与帧步长误差 spec_dt。
"""

import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.optimize import curve_fit
from scipy.signal import butter, filtfilt, find_peaks, sosfiltfilt
from scipy.special import erf

try:
    from external.preprocessing import Preprocessing
except ImportError:
    from preprocessing import Preprocessing

from core.io_guard import ParsedInjectionName


@dataclass
class DecayAnalyzerConfig:
    # Step 3a: 平均重构谱寻峰
    peak_snr_factor: float = 6.0

    # Step 3b: 共模磁场晃动与单离子连续慢漂合并（实测晃动在几百 Hz 量级）
    drift_search_hz: float = 3000.0        # 单帧追踪峰位漂移的半宽 (Hz)
    drift_ref_frame_snr: float = 3.5       # 参与共模频漂投票的单帧最低 SNR
    jitter_max_freq_diff: float = 600.0   # 磁场晃动/连续慢漂合并允许的最大频差 (Hz)
    jitter_min_cm_shift_hz: float = 120.0  # 认定发生显著共模磁场偏移的最小频移 (Hz)
    jitter_rebound_max_dur: float = 1.2    # 回弹型晃动的最大持续时长 (s)
    jitter_overlap_max_ratio: float = 0.35 # 共模晃动分裂双峰的最大时间重叠比例
    slow_drift_bridge_snr: float = 1.5     # 慢漂桥接频段在瀑布图上的最低可见 SNR
    slow_drift_valley_ratio: float = 0.12  # 频谱谷底粘连比例门槛（相对较矮峰高）

    # Step 3c: 瀑布图可见性校验与 BIC 单变点检测
    min_waterfall_frame_snr: float = 2.7   # 瀑布图可见性门槛：活跃段单帧平均 SNR
    min_waterfall_roll3_snr: float = 3.3   # 瀑布图可见性门槛：3帧滑动平均峰值 SNR
    min_bic_gain: float = 15.0             # 单变点相对常数模型的最小 BIC 增益
    min_step_snr: float = 5.0              # 阶跃高度的最小统计显著性 (t-stat)
    bg_return_max_snr: float = 1.8         # 单侧物理归零门槛：非活跃段平均 SNR 基线
    bg_return_ratio: float = 0.22          # 单侧物理归零门槛：非活跃段/活跃段幅值比上限
    min_segment_frames: int = 2            # 候选变点距首尾的最少帧数

    # Step 3d: 真子母核配对与 IQ 包络精修
    freq_delta_thresh: float = 8000.0      # 8 kHz 频差界限
    normal_time_window: float = 0.10       # 普通频差允许的最大时间差 (s)
    strict_time_window: float = 0.02       # 大频差(>8 kHz)下允许的最大时间差 (s)
    envelope_bw: float = 900.0             # 默认包络提取带宽 (Hz)
    envelope_bw_min: float = 800.0         # 自适应包络带宽下限 (Hz，需覆盖几百 Hz 晃动)
    envelope_bw_max: float = 1200.0        # 自适应包络带宽上限 (Hz)
    fit_half_window_s: float = 0.6         # 时域 erf 拟合的局部半宽 (s)
    iq_guard_start_s: float = 0.00         # 注入起始瞬态保护区 (s)，屏蔽 t=0 踢轨尖峰
    iq_guard_end_s: float = 0.00           # 注入末尾保护区 (s)
    min_fit_amp_snr: float = 5.0           # erf 拟合幅值统计显著性下限 (A / err_A)

    # 二级衰变链开关（实验中概率极低，默认关闭）
    enable_state3: bool = False


_BUTTER_CACHE: Dict[Tuple[float, float, int], np.ndarray] = {}
_BUTTER_LOCK = threading.Lock()


def _get_butter_sos(bw: float, fs_val: float, order: int = 4) -> np.ndarray:
    key = (round(float(bw), 2), float(fs_val), int(order))
    with _BUTTER_LOCK:
        sos = _BUTTER_CACHE.get(key)
        if sos is None:
            nyq = 0.5 * fs_val
            wn = min(max((bw / 2.0) / nyq, 1e-6), 0.999)
            sos = butter(order, wn, btype="low", output="sos")
            _BUTTER_CACHE[key] = sos
        return sos


def _to_baseband_freq(peak_freq: float, rf_center_freq: float, fs_val: float) -> float:
    """将射频绝对频率 (Hz) 转换为原始 IQ 数据的基带频偏 (Hz)。"""
    if rf_center_freq > 0.0 and abs(peak_freq - rf_center_freq) <= fs_val:
        return float(peak_freq - rf_center_freq)
    return float(peak_freq)


def _adaptive_bw(sigma_hz: float, cfg: DecayAnalyzerConfig) -> float:
    """按单离子峰宽自适应选择包络带宽，同时保留足够通带容纳几百 Hz 磁场晃动。"""
    if sigma_hz > 0:
        return float(np.clip(8.0 * sigma_hz, cfg.envelope_bw_min, cfg.envelope_bw_max))
    return float(cfg.envelope_bw)


def extract_envelope(
    data: np.ndarray,
    peak_freq: float,
    bw: float,
    fs_val: float,
    rf_center_freq: float = 0.0,
    order: int = 4,
) -> np.ndarray:
    """基带频率校准 + 下变频 + SOS 零相位 Butterworth 低通滤波提取时域包络。"""
    if data is None or len(data) < 16 or fs_val <= 0:
        return np.array([], dtype=np.float64)
    n = len(data)
    bb_freq = _to_baseband_freq(peak_freq, rf_center_freq, fs_val)
    t = np.arange(n, dtype=np.float64) / fs_val
    shifted = data * np.exp(-1j * 2.0 * np.pi * bb_freq * t)
    sos = _get_butter_sos(bw, fs_val, order=order)
    # 填充至少 10 ms（覆盖 >5 倍滤波器过渡时间），彻底消除切片边界振铃
    padlen = min(max(int(0.01 * fs_val), 3 * (2 * sos.shape[0] + 1)), n - 1)
    real_filt = sosfiltfilt(sos, np.real(shifted), padlen=padlen)
    imag_filt = sosfiltfilt(sos, np.imag(shifted), padlen=padlen)
    return np.hypot(real_filt, imag_filt)

def _extract_local_envelope(
    raw_iq: np.ndarray,
    fs: float,
    rf_center_freq: float,
    peak_freq: float,
    bw: float,
    center_t: float,
    half_win_s: float,
    guard_start_s: float = 0.03,
    guard_end_s: float = 0.01,
    pad_s: float = 0.04,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    仅对 [center_t - half_win_s, center_t + half_win_s] 局部 IQ 切片下变频，
    同时强制避开注入开头 guard_start_s 的踢轨瞬态区（防止滤波振铃污染包络）。
    """
    n_total = len(raw_iq)
    if n_total < 32 or fs <= 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    total_time = n_total / fs
    safe_start = guard_start_s if center_t > guard_start_s + 0.02 else 0.0
    safe_end = max(safe_start + 0.05, total_time - guard_end_s)

    t_lo = max(safe_start, center_t - half_win_s)
    t_hi = min(safe_end, center_t + half_win_s)
    if t_hi <= t_lo + 0.02:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    # 滤波填充区同样不越过 safe_start，杜绝 t=0 尖峰进入 filtfilt
    i_pad_lo = max(int(np.ceil(safe_start * fs)), int(np.floor((t_lo - pad_s) * fs)))
    i_pad_hi = min(int(np.floor(safe_end * fs)), int(np.ceil((t_hi + pad_s) * fs)))
    if i_pad_hi - i_pad_lo < 32:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    seg = raw_iq[i_pad_lo:i_pad_hi]
    env_pad = extract_envelope(seg, peak_freq, bw, fs, rf_center_freq=rf_center_freq)
    if len(env_pad) == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    t_pad = np.arange(i_pad_lo, i_pad_hi, dtype=np.float64) / fs
    keep = (t_pad >= t_lo) & (t_pad <= t_hi)
    if np.count_nonzero(keep) < 16:
        return t_pad, env_pad
    return t_pad[keep], env_pad[keep]


def _refine_step_time_from_envelope(
    t_sub: np.ndarray,
    env_sub: np.ndarray,
    approx_time: float,
    is_falling: bool,
    search_half_width: float = 0.25,
) -> float:
    """在局部 10 kHz 包络序列上用累积和极值精修初始阶跃时刻。"""
    mask = (t_sub >= approx_time - search_half_width) & (t_sub <= approx_time + search_half_width)
    if np.count_nonzero(mask) < 10:
        return approx_time
    t_win = t_sub[mask]
    e_win = env_sub[mask]
    csum = np.cumsum(e_win - np.mean(e_win))
    idx = int(np.argmax(csum)) if is_falling else int(np.argmin(csum))
    return float(t_win[idx])


def compute_precise_single_decay(
    raw_data: np.ndarray,
    fs: float,
    rf_center_freq: float,
    peak_freq: float,
    exist_state: int,
    approx_time: float,
    spec_dt: float,
    cfg: DecayAnalyzerConfig,
    envelope_bw: float = 900.0,
    return_trace: bool = False,
) -> Union[Tuple[float, float], Tuple[float, float, Dict]]:
    """局部窗口单信号包络 erf 阶跃边缘拟合（exist_state==1 消失沿；2 生成沿）。"""
    default_err = 1.0 / (2.0 * max(envelope_bw, 1.0))
    fallback_err = max(float(spec_dt), 0.01)
    total_time = len(raw_data) / fs if fs > 0 else 0.0
    t_fb = float(np.clip(approx_time, 0.0, total_time))
    trace: Dict = {"mode": "single", "freq": peak_freq, "bw": envelope_bw, "fit_ok": False}

    t_loc, env_loc = _extract_local_envelope(
        raw_data,
        fs,
        rf_center_freq,
        peak_freq,
        envelope_bw,
        approx_time,
        cfg.fit_half_window_s,
        guard_start_s=cfg.iq_guard_start_s,
        guard_end_s=cfg.iq_guard_end_s,
    )
    if len(t_loc) < 16:
        trace.update({"t_event": t_fb, "err_event": fallback_err})
        return (t_fb, fallback_err, trace) if return_trace else (t_fb, fallback_err)

    # 按奈奎斯特独立采样率 (~2 * bw) 降采样，消除低通滤波后过采样导致的协方差低估
    target_fs = max(2.0 * envelope_bw, 1000.0)   # pair 函数中用 bw_eff 替代 envelope_bw
    ds = max(1, int(fs / target_fs))
    t_sub = t_loc[::ds]
    env_sub = env_loc[::ds]
    if len(t_sub) < 16:
        t_sub, env_sub = t_loc, env_loc

    dt_sub = float(t_sub[1] - t_sub[0]) if len(t_sub) >= 2 else (1.0 / max(fs, 1.0))
    is_falling = (exist_state == 1)

    if is_falling:
        def step_func(t, A, B, t0, sigma_t):
            return 0.5 * A * (1.0 - erf((t - t0) / (np.sqrt(2.0) * sigma_t))) + B
    else:
        def step_func(t, A, B, t0, sigma_t):
            return 0.5 * A * (1.0 + erf((t - t0) / (np.sqrt(2.0) * sigma_t))) + B

    t_min_win = float(t_sub[0])
    t_max_win = float(t_sub[-1])
    win_span = max(t_max_win - t_min_win, 1e-4)

    max_dev = max(0.25, 3.0 * spec_dt)
    refined_approx = _refine_step_time_from_envelope(
        t_sub, env_sub, approx_time, is_falling, search_half_width=min(max_dev, 0.45 * win_span)
    )
    clamped_approx = float(np.clip(refined_approx, t_min_win + dt_sub, t_max_win - dt_sub))

    t0_min = max(t_min_win + dt_sub, approx_time - max_dev)
    t0_max = min(t_max_win - dt_sub, approx_time + max_dev)
    if t0_min >= t0_max:
        t0_min, t0_max = t_min_win + dt_sub, t_max_win - dt_sub

    sigma_min = max(0.5 * dt_sub, 1e-4)
    sigma_init = max(2.0 * dt_sub, 0.002)

    pre_vals = env_sub[t_sub < clamped_approx]
    post_vals = env_sub[t_sub >= clamped_approx]
    if len(pre_vals) >= 5 and len(post_vals) >= 5:
        high_val = float(np.mean(pre_vals if is_falling else post_vals))
        low_val = float(np.mean(post_vals if is_falling else pre_vals))
        amp_init = max(high_val - low_val, 1e-6)
        base_init = low_val
    else:
        amp_init = max(float(np.ptp(env_sub)), 1e-6)
        base_init = float(np.min(env_sub))

    p0 = [
        amp_init,
        base_init,
        float(np.clip(clamped_approx, t0_min + 1e-6, t0_max - 1e-6)),
        sigma_init,
    ]
    bounds = (
        [0.0, -np.inf, t0_min, sigma_min],
        [np.inf, np.inf, t0_max, 0.15],
    )

    trace.update({"t": t_sub, "env": env_sub, "approx_t": approx_time, "refined_t": clamped_approx})

    try:
        popt, pcov = curve_fit(step_func, t_sub, env_sub, p0=p0, bounds=bounds, maxfev=2500)
        t_event = float(popt[2])
        diag_cov = np.diag(pcov)
        err_amp = float(np.sqrt(max(diag_cov[0], 0.0))) if np.isfinite(diag_cov[0]) else float("inf")
        err_fit = float(np.sqrt(max(diag_cov[2], 0.0))) if np.isfinite(diag_cov[2]) else float("inf")
        amp_snr = float(popt[0] / max(err_amp, 1e-12))

        hit_boundary = (abs(t_event - t0_min) < 1e-5) or (abs(t_event - t0_max) < 1e-5)
        fit_bad = (
            (not np.isfinite(err_fit))
            or (err_fit > max(0.15, 2.0 * spec_dt))
            or hit_boundary
            or (amp_snr < cfg.min_fit_amp_snr)
        )
        if fit_bad:
            trace.update({"fit_ok": False, "t_event": t_fb, "err_event": fallback_err})
            return (t_fb, fallback_err, trace) if return_trace else (t_fb, fallback_err)

        fit_curve = step_func(t_sub, *popt)
        sigma_total = float(np.sqrt(err_fit ** 2 + default_err ** 2))
        t_event = float(np.clip(t_event, 0.0, total_time))
        trace.update({"fit_ok": True, "fit_curve": fit_curve, "t_event": t_event, "err_event": sigma_total})
        return (t_event, sigma_total, trace) if return_trace else (t_event, sigma_total)
    except Exception:
        trace.update({"fit_ok": False, "t_event": t_fb, "err_event": fallback_err})
        return (t_fb, fallback_err, trace) if return_trace else (t_fb, fallback_err)


def compute_precise_pair_decay(
    raw_data: np.ndarray,
    fs: float,
    rf_center_freq: float,
    parent_freq: float,
    daughter_freq: float,
    approx_t: float,
    spec_dt: float,
    cfg: DecayAnalyzerConfig,
    envelope_bw_parent: float = 900.0,
    envelope_bw_daughter: float = 900.0,
    return_trace: bool = False,
) -> Union[Tuple[float, float], Tuple[float, float, Dict]]:
    """
    真子母核配对的共享 t0 双曲线联合 erf 拟合。
    允许母核与子核拥有各自独立的幅值 (Ap, Ad) 和底噪 (Bp, Bd)，消除幅值不对称偏差。
    """
    bw_eff = min(envelope_bw_parent, envelope_bw_daughter)
    default_err = 1.0 / (2.0 * max(bw_eff, 1.0))
    fallback_err = max(float(spec_dt), 0.01)
    total_time = len(raw_data) / fs if fs > 0 else 0.0
    t_fb = float(np.clip(approx_t, 0.0, total_time))
    trace: Dict = {
        "mode": "pair",
        "parent_freq": parent_freq,
        "daughter_freq": daughter_freq,
        "fit_ok": False,
    }

    tp, ep = _extract_local_envelope(
        raw_data,
        fs,
        rf_center_freq,
        parent_freq,
        envelope_bw_parent,
        approx_t,
        cfg.fit_half_window_s,
        guard_start_s=cfg.iq_guard_start_s,
        guard_end_s=cfg.iq_guard_end_s,
    )
    td, ed = _extract_local_envelope(
        raw_data,
        fs,
        rf_center_freq,
        daughter_freq,
        envelope_bw_daughter,
        approx_t,
        cfg.fit_half_window_s,
        guard_start_s=cfg.iq_guard_start_s,
        guard_end_s=cfg.iq_guard_end_s,
    )
    if len(tp) < 16 or len(td) < 16:
        trace.update({"t_event": t_fb, "err_event": fallback_err})
        return (t_fb, fallback_err, trace) if return_trace else (t_fb, fallback_err)

    n_common = min(len(tp), len(td))
    t_loc = tp[:n_common]
    ep = ep[:n_common]
    ed = ed[:n_common]

    # 按奈奎斯特独立采样率 (~2 * bw) 降采样，消除低通滤波后过采样导致的协方差低估
    target_fs = max(2.0 * bw_eff, 1000.0)   # pair 函数中用 bw_eff 替代 envelope_bw
    ds = max(1, int(fs / target_fs))
    t_sub = t_loc[::ds]
    ep_sub = ep[::ds]
    ed_sub = ed[::ds]
    if len(t_sub) < 16:
        t_sub, ep_sub, ed_sub = t_loc, ep, ed

    dt_sub = float(t_sub[1] - t_sub[0]) if len(t_sub) >= 2 else (1.0 / max(fs, 1.0))
    t_min_win = float(t_sub[0])
    t_max_win = float(t_sub[-1])
    win_span = max(t_max_win - t_min_win, 1e-4)

    sp = max(float(np.std(ep_sub)), 1e-12)
    sd = max(float(np.std(ed_sub)), 1e-12)
    ep_min = float(np.min(ep_sub))
    ed_min = float(np.min(ed_sub))
    ep_norm = (ep_sub - ep_min) / sp
    ed_norm = (ed_sub - ed_min) / sd

    max_dev = max(0.25, 3.0 * spec_dt)
    comb_rising = ed_norm - ep_norm
    refined_t = _refine_step_time_from_envelope(
        t_sub, comb_rising, approx_t, is_falling=False, search_half_width=min(max_dev, 0.45 * win_span)
    )
    clamped_t = float(np.clip(refined_t, t_min_win + dt_sub, t_max_win - dt_sub))

    t0_min = max(t_min_win + dt_sub, approx_t - max_dev)
    t0_max = min(t_max_win - dt_sub, approx_t + max_dev)
    if t0_min >= t0_max:
        t0_min, t0_max = t_min_win + dt_sub, t_max_win - dt_sub

    sigma_min = max(0.5 * dt_sub, 1e-4)
    sigma_init = max(2.0 * dt_sub, 0.002)

    y_concat = np.concatenate([ep_norm, ed_norm])
    n_sub = len(t_sub)

    def coupled_model(_dummy_x, Ap, Bp, Ad, Bd, t0, sigma_t):
        z = erf((t_sub - t0) / (np.sqrt(2.0) * sigma_t))
        yp = 0.5 * Ap * (1.0 - z) + Bp
        yd = 0.5 * Ad * (1.0 + z) + Bd
        return np.concatenate([yp, yd])

    p0 = [
        max(float(np.ptp(ep_norm)), 0.1),
        float(np.percentile(ep_norm, 10)),
        max(float(np.ptp(ed_norm)), 0.1),
        float(np.percentile(ed_norm, 10)),
        float(np.clip(clamped_t, t0_min + 1e-6, t0_max - 1e-6)),
        sigma_init,
    ]
    bounds = (
        [0.0, -np.inf, 0.0, -np.inf, t0_min, sigma_min],
        [np.inf, np.inf, np.inf, np.inf, t0_max, 0.15],
    )

    trace.update({"t": t_sub, "env_p": ep_sub, "env_d": ed_sub, "approx_t": approx_t, "refined_t": clamped_t})

    try:
        popt, pcov = curve_fit(
            coupled_model, np.arange(2 * n_sub, dtype=np.float64), y_concat, p0=p0, bounds=bounds, maxfev=3000
        )
        t_event = float(popt[4])
        diag_cov = np.diag(pcov)
        err_ap = float(np.sqrt(max(diag_cov[0], 0.0))) if np.isfinite(diag_cov[0]) else float("inf")
        err_ad = float(np.sqrt(max(diag_cov[2], 0.0))) if np.isfinite(diag_cov[2]) else float("inf")
        err_fit = float(np.sqrt(max(diag_cov[4], 0.0))) if np.isfinite(diag_cov[4]) else float("inf")
        max_amp_snr = max(float(popt[0] / max(err_ap, 1e-12)), float(popt[2] / max(err_ad, 1e-12)))

        hit_boundary = (abs(t_event - t0_min) < 1e-5) or (abs(t_event - t0_max) < 1e-5)
        fit_bad = (
            (not np.isfinite(err_fit))
            or (err_fit > max(0.15, 2.0 * spec_dt))
            or hit_boundary
            or (max_amp_snr < cfg.min_fit_amp_snr)
        )
        if fit_bad:
            trace.update({"fit_ok": False, "t_event": t_fb, "err_event": fallback_err})
            return (t_fb, fallback_err, trace) if return_trace else (t_fb, fallback_err)

        z_fit = erf((t_sub - popt[4]) / (np.sqrt(2.0) * popt[5]))
        fit_p = (0.5 * popt[0] * (1.0 - z_fit) + popt[1]) * sp + ep_min
        fit_d = (0.5 * popt[2] * (1.0 + z_fit) + popt[3]) * sd + ed_min

        sigma_total = float(np.sqrt(err_fit ** 2 + default_err ** 2))
        t_event = float(np.clip(t_event, 0.0, total_time))
        trace.update({
            "fit_ok": True,
            "fit_p": fit_p,
            "fit_d": fit_d,
            "t_event": t_event,
            "err_event": sigma_total,
        })
        return (t_event, sigma_total, trace) if return_trace else (t_event, sigma_total)
    except Exception:
        trace.update({"fit_ok": False, "t_event": t_fb, "err_event": fallback_err})
        return (t_fb, fallback_err, trace) if return_trace else (t_fb, fallback_err)


def _detect_candidate_peaks(
    f_arr: np.ndarray,
    p_log: np.ndarray,
    p_arr_raw: np.ndarray,
    b_log: np.ndarray,
    snr_factor: float = 6.0,
) -> Tuple[List[Dict], np.ndarray]:
    """在平均重构谱上做对数空间寻峰 + 线性空间矩估计。"""
    log_diff = np.asarray(p_log, dtype=np.float64)
    log_diff_smooth = gaussian_filter1d(log_diff, sigma=1.0)

    non_zero = log_diff[log_diff != 0.0]
    if len(non_zero) >= 50:
        ref_noise = non_zero
    else:
        avg_raw_log = np.log(np.maximum(np.mean(p_arr_raw, axis=0), 1e-30))
        ref_noise = avg_raw_log - b_log

    log_median = float(np.median(ref_noise))
    log_mad = float(np.median(np.abs(ref_noise - log_median)))
    log_sigma = log_mad / 0.6745 + 1e-8
    log_threshold = log_median + float(snr_factor) * log_sigma

    seeds, _ = find_peaks(log_diff_smooth, height=log_threshold, distance=15)
    weights_raw = np.exp(log_diff) - 1.0
    if len(seeds) == 0:
        return [], weights_raw

    linear_baseline = max(float(np.exp(log_median) - 1.0), 0.0)
    n_pts = len(weights_raw)
    df = float(np.median(np.diff(f_arr))) if n_pts >= 2 else 1.0

    candidates: List[Dict] = []
    used_indices = np.zeros(n_pts, dtype=bool)

    for seed in seeds:
        if used_indices[seed]:
            continue

        l_idx, r_idx = 0, n_pts - 1
        window = 5
        for i in range(seed, window - 1, -1):
            if np.mean(weights_raw[i - window + 1 : i + 1]) <= linear_baseline:
                l_idx = i
                break
        for i in range(seed, n_pts - window + 1):
            if np.mean(weights_raw[i : i + window]) <= linear_baseline:
                r_idx = i
                break

        used_indices[l_idx : r_idx + 1] = True

        wi = np.maximum(weights_raw[l_idx : r_idx + 1], 0.0)
        fi = f_arr[l_idx : r_idx + 1]
        sum_w = float(np.sum(wi))
        if sum_w <= 0.0 or len(wi) < 2:
            continue

        mu = float(np.sum(fi * wi) / sum_w)
        var = float(np.sum(wi * ((fi - mu) ** 2)) / sum_w)
        sigma = float(np.sqrt(max(var, 0.0)))
        if sigma <= 0.0:
            sigma = df / 2.0

        max_wi = float(np.max(wi))
        n_eff = max(sum_w / max(max_wi, 1e-12), 1.1)

        candidates.append(
            {
                "peak_pos": mu,
                "err_pos": sigma / np.sqrt(n_eff),
                "sigma": sigma,
                "err_sigma": sigma / np.sqrt(2.0 * n_eff),
                "height_ratio": max_wi,
                "height_ion": max_wi,
                "_l_idx": int(l_idx),
                "_r_idx": int(r_idx),
                "_sum_w": sum_w,
            }
        )

    candidates.sort(key=lambda x: x["peak_pos"])
    return candidates, weights_raw


def _extract_cluster_waterfall_series(
    f_arr: np.ndarray,
    p_arr_raw: np.ndarray,
    b_log: np.ndarray,
    member_peaks: List[Dict],
    peak_mask_global: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """
    提取单个峰或合并峰簇在并集频段（±3*sigma）内的无偏线性净功率时序 y_net(t)。
    使用静默邻域的 98% 截尾均值扣本底，消除右偏 PSD 噪声下 sum - median 造成的正偏置，
    并用截尾标准差标定单帧噪声 sigma_bg。
    """
    n_frames, n_freqs = p_arr_raw.shape
    min_f = min(p["peak_pos"] - 3.0 * max(p["sigma"], 30.0) for p in member_peaks)
    max_f = max(p["peak_pos"] + 3.0 * max(p["sigma"], 30.0) for p in member_peaks)
    max_sig = max(max(p["sigma"], 30.0) for p in member_peaks)

    bg_l_outer = max(0, int(np.searchsorted(f_arr, min_f - 12.0 * max_sig)))
    bg_r_outer = min(n_freqs, int(np.searchsorted(f_arr, max_f + 12.0 * max_sig)))

    local_freqs = f_arr[bg_l_outer:bg_r_outer]
    b_lin_win = np.exp(b_log[bg_l_outer:bg_r_outer])
    r_win = p_arr_raw[:, bg_l_outer:bg_r_outer] / np.maximum(b_lin_win[None, :], 1e-30) - 1.0

    # 信号区并集掩码（不重复累加相邻峰的重叠频点）
    sig_mask = np.zeros(len(local_freqs), dtype=bool)
    excl_mask = np.zeros(len(local_freqs), dtype=bool)
    for p in member_peaks:
        mu_k = p["peak_pos"]
        sig_k = max(p["sigma"], 30.0)
        sig_mask |= np.abs(local_freqs - mu_k) <= 3.0 * sig_k
        excl_mask |= np.abs(local_freqs - mu_k) <= 4.0 * sig_k

    if not np.any(sig_mask):
        mid = len(local_freqs) // 2
        sig_mask[mid] = True

    n_sig = int(np.count_nonzero(sig_mask))
    y_sig = np.sum(r_win[:, sig_mask], axis=1)

    quiet_mask = (~excl_mask) & (~peak_mask_global[bg_l_outer:bg_r_outer])
    n_quiet = int(np.count_nonzero(quiet_mask))

    if n_quiet >= max(12, n_sig):
        r_quiet = r_win[:, quiet_mask]
        # 逐帧排序后截去最高 2% 极端离群点，保留 98% 真实噪声分布的均值与标准差
        r_sorted = np.sort(r_quiet, axis=1)
        hi_cut = max(1, int(np.floor(0.98 * n_quiet)))
        r_trim = r_sorted[:, :hi_cut]
        frame_bg_mean = np.mean(r_trim, axis=1)
        y_net = y_sig - frame_bg_mean * float(n_sig)

        sigma_bin = float(np.std(r_trim - frame_bg_mean[:, None]))
        sigma_bg = max(sigma_bin * np.sqrt(float(n_sig)), 1e-8)
    else:
        y_net = y_sig - float(np.percentile(y_sig, 20))
        dy = np.diff(y_net)
        sigma_bg = max(float(np.std(dy)) / np.sqrt(2.0), 1e-8)

    return y_net.astype(np.float64), float(sigma_bg)


def _track_peak_relative_drift(
    f_arr: np.ndarray,
    p_arr_raw: np.ndarray,
    b_log: np.ndarray,
    peak: Dict,
    search_hz: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """追踪单个峰在每一帧的相对频移 delta_k(t) = (f_k(t) - f_k_med) / f_k_med 与单帧峰值 SNR。"""
    n_frames, n_freqs = p_arr_raw.shape
    mu = peak["peak_pos"]

    l_win = max(0, int(np.searchsorted(f_arr, mu - search_hz)))
    r_win = min(n_freqs, int(np.searchsorted(f_arr, mu + search_hz)))
    if r_win - l_win < 5:
        return np.zeros(n_frames, dtype=np.float64), np.zeros(n_frames, dtype=np.float64)

    f_win = f_arr[l_win:r_win]
    b_lin = np.exp(b_log[l_win:r_win])
    r_win = p_arr_raw[:, l_win:r_win] / np.maximum(b_lin[None, :], 1e-30) - 1.0
    r_smooth = gaussian_filter1d(r_win, sigma=1.0, axis=1)

    med_r = np.median(r_smooth, axis=1, keepdims=True)
    mad_r = np.median(np.abs(r_smooth - med_r), axis=1)
    sigma_r = np.maximum(mad_r / 0.6745, 1e-8)

    max_idx = np.argmax(r_smooth, axis=1)
    max_val = r_smooth[np.arange(n_frames), max_idx]
    frame_snr = (max_val - med_r[:, 0]) / sigma_r

    n_w = len(f_win)
    df = float(f_win[1] - f_win[0]) if n_w >= 2 else 1.0
    f_tracked = f_win[max_idx].astype(np.float64)
    interior = (max_idx > 0) & (max_idx < n_w - 1)
    if np.any(interior):
        rows = np.where(interior)[0]
        idx_c = max_idx[rows]
        y_l = r_smooth[rows, idx_c - 1]
        y_c = r_smooth[rows, idx_c]
        y_r = r_smooth[rows, idx_c + 1]
        denom = y_l - 2.0 * y_c + y_r
        valid_d = np.abs(denom) > 1e-12
        offset = np.zeros_like(denom)
        offset[valid_d] = 0.5 * (y_l[valid_d] - y_r[valid_d]) / denom[valid_d]
        offset = np.clip(offset, -0.5, 0.5)
        f_tracked[rows] += offset * df

    active = frame_snr >= 3.0
    f_ref = float(np.median(f_tracked[active])) if np.any(active) else mu
    delta_rel = (f_tracked - f_ref) / max(f_ref, 1.0)
    return delta_rel, frame_snr


def _weighted_median_per_frame(
    delta_tracks: np.ndarray,
    snr_tracks: np.ndarray,
    exclude_indices: Set[int],
    min_ref_snr: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算排除 exclude_indices 后的逐帧加权中位数共模相对频移 delta_cm(t) 及有效参考离子数。
    物理依据：df/f = (1 / gamma_t^2) * dB/B 对同次注入的所有离子严格相同。
    """
    n_peaks, n_frames = delta_tracks.shape
    delta_cm = np.zeros(n_frames, dtype=np.float64)
    n_ref_active = np.zeros(n_frames, dtype=np.int32)

    keep_rows = [k for k in range(n_peaks) if k not in exclude_indices]
    if not keep_rows:
        return delta_cm, n_ref_active

    d_sub = delta_tracks[keep_rows, :]
    s_sub = snr_tracks[keep_rows, :]

    for t in range(n_frames):
        mask = s_sub[:, t] >= min_ref_snr
        cnt = int(np.count_nonzero(mask))
        n_ref_active[t] = cnt
        if cnt == 0:
            continue
        vals = d_sub[mask, t]
        weights = s_sub[mask, t] ** 2
        order = np.argsort(vals)
        vals_s = vals[order]
        w_s = weights[order]
        cdf = np.cumsum(w_s)
        idx = int(np.searchsorted(cdf, 0.5 * cdf[-1]))
        delta_cm[t] = float(vals_s[min(idx, len(vals_s) - 1)])

    return delta_cm, n_ref_active


def _classify_single_changepoint(
    y_net: np.ndarray,
    sigma_bg: float,
    cfg: DecayAnalyzerConfig,
) -> Dict:
    """瀑布图可见性校验 + BIC 单变点检测 + 单侧物理归零状态机。"""
    n_frames = len(y_net)
    snr_seq = y_net / max(sigma_bg, 1e-8)

    if n_frames < 2 * cfg.min_segment_frames + 1:
        mean_snr = float(np.mean(snr_seq)) if n_frames > 0 else 0.0
        vis = mean_snr >= cfg.min_waterfall_frame_snr
        return {
            "valid": 1 if vis else 0,
            "exist_state": 0,
            "change_frame": None,
            "step_snr": 0.0,
            "bic_gain": 0.0,
            "active_snr": mean_snr,
            "inactive_snr": mean_snr,
        }

    cs1 = np.concatenate([[0.0], np.cumsum(y_net)])
    cs2 = np.concatenate([[0.0], np.cumsum(y_net ** 2)])
    total_sum = cs1[-1]
    total_sq = cs2[-1]

    rss0 = max(total_sq - (total_sum ** 2) / n_frames, 1e-30)

    t_lo = max(cfg.min_segment_frames, 2)
    t_hi = n_frames - t_lo
    taus = np.arange(t_lo, t_hi + 1)

    n1 = taus.astype(np.float64)
    n2 = (n_frames - taus).astype(np.float64)
    s1 = cs1[taus]
    s2 = total_sum - s1
    sq1 = cs2[taus]
    sq2 = total_sq - sq1

    rss1_arr = np.maximum((sq1 - (s1 ** 2) / n1) + (sq2 - (s2 ** 2) / n2), 1e-30)
    best_i = int(np.argmin(rss1_arr))
    tau_best = int(taus[best_i])
    rss1_best = float(rss1_arr[best_i])

    mu1 = float(s1[best_i] / n1[best_i])
    mu2 = float(s2[best_i] / n2[best_i])
    snr1 = mu1 / max(sigma_bg, 1e-8)
    snr2 = mu2 / max(sigma_bg, 1e-8)

    bic_gain = float(n_frames * np.log(rss0 / rss1_best) - 2.0 * np.log(max(n_frames, 2)))
    sigma_resid = float(np.sqrt(rss1_best / max(n_frames - 2, 1)))
    sigma_eff = max(sigma_bg, sigma_resid)
    step_snr = float(abs(mu1 - mu2) / (sigma_eff * np.sqrt(1.0 / n1[best_i] + 1.0 / n2[best_i])))

    roll3_max = float(np.max(uniform_filter1d(snr_seq, size=min(3, n_frames))))

    if bic_gain >= cfg.min_bic_gain and step_snr >= cfg.min_step_snr:
        if mu1 > mu2:
            active_vis = (snr1 >= cfg.min_waterfall_frame_snr) and (roll3_max >= cfg.min_waterfall_roll3_snr)
            zero_snr_cap = max(cfg.bg_return_max_snr, 0.08 * snr1)
            zero_ret = (snr2 <= zero_snr_cap) and (mu2 <= cfg.bg_return_ratio * mu1)
            if active_vis and zero_ret:
                return {
                    "valid": 1,
                    "exist_state": 1,
                    "change_frame": tau_best,
                    "step_snr": step_snr,
                    "bic_gain": bic_gain,
                    "active_snr": snr1,
                    "inactive_snr": snr2,
                }
        else:
            active_vis = (snr2 >= cfg.min_waterfall_frame_snr) and (roll3_max >= cfg.min_waterfall_roll3_snr)
            zero_snr_cap = max(cfg.bg_return_max_snr, 0.08 * snr2)
            zero_ret = (snr1 <= zero_snr_cap) and (mu1 <= cfg.bg_return_ratio * mu2)
            if active_vis and zero_ret:
                return {
                    "valid": 1,
                    "exist_state": 2,
                    "change_frame": tau_best,
                    "step_snr": step_snr,
                    "bic_gain": bic_gain,
                    "active_snr": snr2,
                    "inactive_snr": snr1,
                }

    mean_all_snr = float(np.mean(snr_seq))
    is_visible = (mean_all_snr >= cfg.min_waterfall_frame_snr) and (roll3_max >= cfg.min_waterfall_roll3_snr)
    return {
        "valid": 1 if is_visible else 0,
        "exist_state": 0,
        "change_frame": None,
        "step_snr": step_snr,
        "bic_gain": bic_gain,
        "active_snr": mean_all_snr,
        "inactive_snr": mean_all_snr,
    }





def _detect_and_merge_split_clusters(
    candidates: List[Dict],
    y_series_list: List[np.ndarray],
    sigma_bg_list: List[float],
    delta_tracks: np.ndarray,
    snr_tracks: np.ndarray,
    spec_dt: float,
    f_arr: np.ndarray,
    weights_raw: np.ndarray,
    p_arr_raw: np.ndarray,
    b_log: np.ndarray,
    peak_mask_global: np.ndarray,
    cfg: DecayAnalyzerConfig,
) -> Tuple[List[Dict], List[np.ndarray], List[float], List[Dict]]:
    """
    识别并合并以下三类同一离子的分裂峰（仅限于 |df| <= jitter_max_freq_diff = 1200 Hz）：
    1. 留二法共模磁场晃动分裂（df/f = (1/gamma_t^2) * dB/B）；
    2. 物理回弹型晃动（A -> B -> A，衰变不可逆）；
    3. 单离子连续慢漂斜脊分裂（频谱谷底粘连或瀑布图桥接发亮 + 时间交替）。
    合并后的频率采用与稳定离子一致的整注入能量加权平均，并按并集频段重提无偏瀑布图时序。
    """
    n = len(candidates)
    if n <= 1:
        for idx, c in enumerate(candidates):
            c["_member_indices"] = [idx]
            c["_member_freqs"] = [c["peak_pos"]]
            c["_member_y"] = [y_series_list[idx]]
        return candidates, y_series_list, sigma_bg_list, []

    active_masks = [
        (y_series_list[i] / max(sigma_bg_list[i], 1e-8)) >= max(cfg.min_waterfall_frame_snr, 1.5)
        for i in range(n)
    ]

    parent_uf = list(range(n))

    def find_uf(x: int) -> int:
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    def union_uf(a: int, b: int) -> None:
        ra, rb = find_uf(a), find_uf(b)
        if ra != rb:
            parent_uf[rb] = ra

    merge_events: List[Dict] = []

    for i in range(n):
        if np.count_nonzero(active_masks[i]) < 2:
            continue
        for j in range(i + 1, n):
            if np.count_nonzero(active_masks[j]) < 2:
                continue

            fi = candidates[i]["peak_pos"]
            fj = candidates[j]["peak_pos"]
            df_ij = fj - fi
            if abs(df_ij) > cfg.jitter_max_freq_diff:
                continue

            mi = active_masks[i]
            mj = active_masks[j]
            only_i = mi & (~mj)
            only_j = mj & (~mi)
            both = mi & mj
            min_active = min(int(np.count_nonzero(mi)), int(np.count_nonzero(mj)))
            if min_active < 2:
                continue

            overlap_ratio = float(np.count_nonzero(both)) / float(min_active)
            is_merged = False
            reason = ""

            # 判据 1 & 2：互斥型共模磁场晃动 / 物理回弹
            if overlap_ratio <= cfg.jitter_overlap_max_ratio and np.count_nonzero(only_i) >= 2 and np.count_nonzero(only_j) >= 2:
                delta_cm, n_ref = _weighted_median_per_frame(
                    delta_tracks, snr_tracks, exclude_indices={i, j}, min_ref_snr=cfg.drift_ref_frame_snr
                )
                cm_i = delta_cm[only_i & (n_ref >= 1)]
                cm_j = delta_cm[only_j & (n_ref >= 1)]
                if len(cm_i) >= 2 and len(cm_j) >= 2:
                    expected_hz = float(np.median(cm_j) - np.median(cm_i)) * fi
                    tol_hz = max(3.0 * np.hypot(candidates[i]["sigma"], candidates[j]["sigma"]), 300.0)
                    if abs(expected_hz) >= cfg.jitter_min_cm_shift_hz and abs(df_ij - expected_hz) <= tol_hz:
                        is_merged = True
                        reason = f"common_mode(df={df_ij:.1f}Hz, cm={expected_hz:.1f}Hz)"

                if not is_merged:
                    idx_i = np.where(only_i)[0]
                    idx_j = np.where(only_j)[0]
                    j_in_i = (idx_i[0] < idx_j[0]) and (idx_j[-1] < idx_i[-1]) and ((idx_j[-1] - idx_j[0] + 1) * spec_dt <= cfg.jitter_rebound_max_dur)
                    i_in_j = (idx_j[0] < idx_i[0]) and (idx_i[-1] < idx_j[-1]) and ((idx_i[-1] - idx_i[0] + 1) * spec_dt <= cfg.jitter_rebound_max_dur)
                    if j_in_i or i_in_j:
                        is_merged = True
                        reason = f"rebound(df={df_ij:.1f}Hz)"

            if is_merged:
                union_uf(i, j)
                merge_events.append({"pair": (i, j), "freqs": (fi, fj), "reason": reason})

    clusters: Dict[int, List[int]] = {}
    for idx in range(n):
        clusters.setdefault(find_uf(idx), []).append(idx)

    merged_candidates: List[Dict] = []
    merged_y_list: List[np.ndarray] = []
    merged_sig_list: List[float] = []
    n_pts = len(f_arr)
    df_bin = float(np.median(np.diff(f_arr))) if n_pts >= 2 else 1.0

    for members in clusters.values():
        members = sorted(members)
        if len(members) == 1:
            k = members[0]
            c = dict(candidates[k])
            c["_member_indices"] = [k]
            c["_member_freqs"] = [c["peak_pos"]]
            c["_member_y"] = [y_series_list[k]]
            merged_candidates.append(c)
            merged_y_list.append(y_series_list[k])
            merged_sig_list.append(sigma_bg_list[k])
        else:
            # 整次注入并集频段的能量加权平均频率（与未分裂稳定离子保持完全一致的口径）
            l_min = int(min(candidates[k]["_l_idx"] for k in members))
            r_max = int(max(candidates[k]["_r_idx"] for k in members))
            fi = f_arr[l_min : r_max + 1]
            wi = np.maximum(weights_raw[l_min : r_max + 1], 0.0)
            sum_w = float(np.sum(wi))
            if sum_w > 0.0:
                mu = float(np.sum(fi * wi) / sum_w)
                var = float(np.sum(wi * ((fi - mu) ** 2)) / sum_w)
                sigma = float(np.sqrt(max(var, 0.0))) or (df_bin / 2.0)
                max_wi = float(np.max(wi))
                n_eff = max(sum_w / max(max_wi, 1e-12), 1.1)
            else:
                ws = np.array([candidates[k]["_sum_w"] for k in members], dtype=np.float64)
                ps = np.array([candidates[k]["peak_pos"] for k in members], dtype=np.float64)
                mu = float(np.sum(ps * ws) / max(np.sum(ws), 1e-12))
                sigma = float(np.max([candidates[k]["sigma"] for k in members]))
                max_wi = float(np.max([candidates[k]["height_ratio"] for k in members]))
                n_eff = 2.0

            member_objs = [candidates[k] for k in members]
            y_comb, sig_comb = _extract_cluster_waterfall_series(
                f_arr, p_arr_raw, b_log, member_objs, peak_mask_global
            )

            merged_candidates.append(
                {
                    "peak_pos": mu,
                    "err_pos": sigma / np.sqrt(n_eff),
                    "sigma": sigma,
                    "err_sigma": sigma / np.sqrt(2.0 * n_eff),
                    "height_ratio": max_wi,
                    "height_ion": max_wi,
                    "_l_idx": l_min,
                    "_r_idx": r_max,
                    "_sum_w": sum_w,
                    "_member_indices": members,
                    "_member_freqs": [candidates[k]["peak_pos"] for k in members],
                    "_member_y": [y_series_list[k] for k in members],
                }
            )
            merged_y_list.append(y_comb)
            merged_sig_list.append(sig_comb)

    order = np.argsort([c["peak_pos"] for c in merged_candidates])
    merged_candidates = [merged_candidates[i] for i in order]
    merged_y_list = [merged_y_list[i] for i in order]
    merged_sig_list = [merged_sig_list[i] for i in order]
    return merged_candidates, merged_y_list, merged_sig_list, merge_events


def _select_edge_frequency(peak: Dict, change_frame: int, exist_state: int) -> float:
    """对于合并后的峰簇，在时域下变频精修跳变沿时选择紧邻跳变沿活跃侧的实际峰频。"""
    member_freqs = peak.get("_member_freqs", [peak["peak_pos"]])
    member_y = peak.get("_member_y", [])
    if len(member_freqs) <= 1 or len(member_y) != len(member_freqs):
        return float(peak["peak_pos"])

    n_frames = len(member_y[0])
    win = 4
    if exist_state == 1:
        lo = max(0, change_frame - win)
        hi = max(lo + 1, change_frame)
    else:
        lo = min(max(0, change_frame), max(0, n_frames - 1))
        hi = min(n_frames, lo + win)

    scores = [float(np.mean(y[lo:hi])) for y in member_y]
    return float(member_freqs[int(np.argmax(scores))])


def _compute_active_height_ion(
    p_arr_raw: np.ndarray,
    b_log: np.ndarray,
    peak: Dict,
    exist_state: int,
    change_frame: Optional[int],
) -> float:
    """在离子真实存在的帧区间内重算线性峰高 height_ion。"""
    n_frames, n_freqs = p_arr_raw.shape
    l_idx = max(0, min(peak["_l_idx"], n_freqs - 1))
    r_idx = max(l_idx + 1, min(peak["_r_idx"] + 1, n_freqs))

    if exist_state == 1 and change_frame is not None and change_frame > 0:
        seg = p_arr_raw[:change_frame, l_idx:r_idx]
    elif exist_state == 2 and change_frame is not None and change_frame < n_frames:
        seg = p_arr_raw[change_frame:, l_idx:r_idx]
    else:
        return float(peak["height_ratio"])

    mean_seg = np.mean(seg, axis=0)
    b_slice = b_log[l_idx:r_idx]
    return float(np.exp(np.max(np.log(np.maximum(mean_seg, 1e-30)) - b_slice)) - 1.0)


class PreprocessingCache:
    """线程安全的 LRU 缓存：复用同一 .data 文件的包头、中心频率与触发索引。"""

    def __init__(self, data_dir: str, prefix: str, max_size: int = 3):
        self.data_dir = data_dir
        self.prefix = prefix
        self.max_size = max(1, int(max_size))
        self._cache: OrderedDict[int, Tuple[Preprocessing, threading.Lock]] = OrderedDict()
        self._global_lock = threading.Lock()

    def get(self, seq_num: int) -> Tuple[Optional[Preprocessing], Optional[threading.Lock]]:
        with self._global_lock:
            if seq_num in self._cache:
                self._cache.move_to_end(seq_num)
                return self._cache[seq_num]

            data_path = os.path.join(self.data_dir, f"{self.prefix}_{seq_num}.data")
            if not os.path.exists(data_path):
                return None, None

            bud = Preprocessing(data_path, puyuan_new=True, abs_trigger=False, verbose=False)
            lock = threading.Lock()
            self._cache[seq_num] = (bud, lock)
            self._cache.move_to_end(seq_num)

            while len(self._cache) > self.max_size:
                _, (old_bud, _) = self._cache.popitem(last=False)
                close_fn = getattr(old_bud, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass

            return bud, lock

    def prune_below(self, min_keep_seq: int) -> None:
        with self._global_lock:
            to_remove = [k for k in self._cache if k < min_keep_seq]
            for k in to_remove:
                old_bud, _ = self._cache.pop(k)
                close_fn = getattr(old_bud, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass

    def close_all(self) -> None:
        with self._global_lock:
            while self._cache:
                _, (old_bud, _) = self._cache.popitem(last=False)
                close_fn = getattr(old_bud, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass


def _load_injection_iq_segment(
    parsed: ParsedInjectionName,
    cache: PreprocessingCache,
) -> Tuple[Optional[np.ndarray], float, float]:
    """提取单次注入的完整时域复信号 IQ 序列，返回 (raw_iq, sampling_rate_hz, rf_center_freq_hz)。"""
    bud_curr, lock_curr = cache.get(parsed.seq_curr)
    if bud_curr is None or lock_curr is None:
        return None, 0.0, 0.0

    fs = float(bud_curr.sampling_rate)
    rf_center_freq = float(getattr(bud_curr, "center_frequency", 0.0))
    total_triggers = len(bud_curr.trigger_timestamp)
    if fs <= 0 or total_triggers <= 0:
        return None, 0.0, 0.0

    if parsed.is_cross_file or parsed.trigger_index is None:
        trig_idx = total_triggers - 1
    else:
        trig_idx = parsed.trigger_index

    if trig_idx < 0 or trig_idx >= total_triggers:
        return None, 0.0, 0.0

    start_sample = max(0, int(bud_curr.trigger_timestamp[trig_idx] * bud_curr.data_len))
    if not parsed.is_cross_file and trig_idx < total_triggers - 1:
        end_sample = int(bud_curr.trigger_timestamp[trig_idx + 1] * bud_curr.data_len)
    else:
        end_sample = bud_curr.n_sample

    slice_len = end_sample - start_sample
    if slice_len <= 0:
        return None, 0.0, 0.0

    with lock_curr:
        _, raw_curr = bud_curr.load(size=slice_len, offset=start_sample, draw=False)
    segments = [np.asarray(raw_curr)]

    if parsed.is_cross_file and parsed.seq_next is not None and parsed.seq_next > parsed.seq_curr:
        for mid_seq in range(parsed.seq_curr + 1, parsed.seq_next):
            bud_mid, lock_mid = cache.get(mid_seq)
            if bud_mid is not None and lock_mid is not None and bud_mid.n_sample > 0:
                with lock_mid:
                    _, raw_mid = bud_mid.load(size=bud_mid.n_sample, offset=0, draw=False)
                segments.append(np.asarray(raw_mid))

        bud_next, lock_next = cache.get(parsed.seq_next)
        if bud_next is not None and lock_next is not None:
            end_next = (
                int(bud_next.trigger_timestamp[0] * bud_next.data_len)
                if len(bud_next.trigger_timestamp) > 0
                else bud_next.n_sample
            )
            if end_next > 0:
                with lock_next:
                    _, raw_next = bud_next.load(size=end_next, offset=0, draw=False)
                segments.append(np.asarray(raw_next))

    raw_iq = np.concatenate(segments) if len(segments) > 1 else segments[0]
    if len(raw_iq) < 32:
        return None, 0.0, 0.0
    return raw_iq, fs, rf_center_freq


def analyze_injection_peaks(
    parsed: ParsedInjectionName,
    freqs: np.ndarray,
    pure_signal_log: np.ndarray,
    psd_arrays_raw: np.ndarray,
    times_arr: np.ndarray,
    log_baseline: np.ndarray,
    cache: PreprocessingCache,
    cfg: DecayAnalyzerConfig = DecayAnalyzerConfig(),
    return_diagnostics: bool = False,
) -> Union[List[Dict], Tuple[List[Dict], Dict]]:
    """
    Step 3 主入口：结合重构谱、瀑布图共模漂移/慢漂合并与原始 .data 基带包络，
    提取全部离子的 13 项标准物理参数。
    """
    diag: Dict = {}
    n_frames, n_freqs = psd_arrays_raw.shape
    if len(times_arr) >= 2:
        spec_dt = float(np.median(np.diff(times_arr)))
        spec_duration = float(times_arr[-1] - times_arr[0]) + spec_dt
    else:
        spec_dt = 0.05
        spec_duration = n_frames * spec_dt

    # 1. 平均重构谱寻峰
    candidates, weights_raw = _detect_candidate_peaks(
        f_arr=freqs,
        p_log=pure_signal_log,
        p_arr_raw=psd_arrays_raw,
        b_log=log_baseline,
        snr_factor=cfg.peak_snr_factor,
    )
    if not candidates:
        return ([], diag) if return_diagnostics else []

    # 2. 全局峰掩码 + 各候选峰无偏瀑布图时序与逐帧相对频移追踪
    peak_mask_global = np.zeros(n_freqs, dtype=bool)
    for c in candidates:
        l_m = max(0, int(np.searchsorted(freqs, c["peak_pos"] - 3.5 * max(c["sigma"], 30.0))))
        r_m = min(n_freqs, int(np.searchsorted(freqs, c["peak_pos"] + 3.5 * max(c["sigma"], 30.0))))
        peak_mask_global[l_m:r_m] = True

    y_series_list: List[np.ndarray] = []
    sigma_bg_list: List[float] = []
    delta_tracks = np.zeros((len(candidates), n_frames), dtype=np.float64)
    snr_tracks = np.zeros((len(candidates), n_frames), dtype=np.float64)

    for idx, c in enumerate(candidates):
        y_net, s_bg = _extract_cluster_waterfall_series(freqs, psd_arrays_raw, log_baseline, [c], peak_mask_global)
        y_series_list.append(y_net)
        sigma_bg_list.append(s_bg)
        d_rel, s_tr = _track_peak_relative_drift(freqs, psd_arrays_raw, log_baseline, c, cfg.drift_search_hz)
        delta_tracks[idx] = d_rel
        snr_tracks[idx] = s_tr

    global_delta_cm, global_n_ref = _weighted_median_per_frame(
        delta_tracks, snr_tracks, exclude_indices=set(), min_ref_snr=cfg.drift_ref_frame_snr
    )

    # 3. 磁场晃动与单离子慢漂分裂峰合并
    peaks, merged_y_list, merged_sig_list, merge_events = _detect_and_merge_split_clusters(
        candidates=candidates,
        y_series_list=y_series_list,
        sigma_bg_list=sigma_bg_list,
        delta_tracks=delta_tracks,
        snr_tracks=snr_tracks,
        spec_dt=spec_dt,
        f_arr=freqs,
        weights_raw=weights_raw,
        p_arr_raw=psd_arrays_raw,
        b_log=log_baseline,
        peak_mask_global=peak_mask_global,
        cfg=cfg,
    )

    # 4. 瀑布图可见性校验 + BIC 单变点分类
    wf_states: List[Dict] = []
    need_iq_refinement = False
    for idx, p in enumerate(peaks):
        st_info = _classify_single_changepoint(merged_y_list[idx], merged_sig_list[idx], cfg)
        wf_states.append(st_info)

        p["valid"] = int(st_info["valid"])
        p["exist_state"] = int(st_info["exist_state"])
        p["pair_num"] = 0
        p["is_stable"] = (p["exist_state"] == 0)

        cf = st_info["change_frame"]
        if p["valid"] == 1 and p["exist_state"] in (1, 2) and cf is not None:
            need_iq_refinement = True
            p["height_ion"] = _compute_active_height_ion(psd_arrays_raw, log_baseline, p, p["exist_state"], cf)
            p["_approx_t"] = float(times_arr[cf] - times_arr[0]) if len(times_arr) > cf else (cf * spec_dt)
            p["_edge_freq"] = _select_edge_frequency(p, cf, p["exist_state"])
        else:
            p["_approx_t"] = None
            p["_edge_freq"] = float(p["peak_pos"])

    # 5. 加载原始 .data IQ 波形并尊重白兔系统原生总时长
    raw_iq_data, fs, rf_center_freq = _load_injection_iq_segment(parsed, cache)
    if raw_iq_data is not None and fs > 0:
        total_time = float(len(raw_iq_data) / fs)
    else:
        if need_iq_refinement:
            raise RuntimeError(f"无法从原始 .data 加载注入 {parsed.filename} 的 IQ 波形")
        total_time = float(spec_duration)

    if total_time <= 0:
        return ([], diag) if return_diagnostics else []

    # 6. 真子母核配对（仅在 valid==1 且已排除晃动/慢漂分裂后的离子之间进行）
    pair_counter = 0
    matched_children: Set[int] = set()
    node_pairs: List[Tuple[int, int, float, int]] = []

    parent_indices = [i for i, p in enumerate(peaks) if p["valid"] == 1 and p["exist_state"] == 1]
    for i in parent_indices:
        t_parent_end = peaks[i]["_approx_t"]
        if t_parent_end is None:
            continue
        freq_parent = peaks[i]["peak_pos"]

        best_child_idx = None
        min_time_diff = float("inf")
        for j, p_child in enumerate(peaks):
            if j == i or j in matched_children:
                continue
            if p_child["valid"] != 1 or p_child["exist_state"] != 2 or p_child["_approx_t"] is None:
                continue

            time_diff = abs(t_parent_end - p_child["_approx_t"])
            delta_freq = abs(freq_parent - p_child["peak_pos"])
            allowed_win = cfg.strict_time_window if delta_freq > cfg.freq_delta_thresh else cfg.normal_time_window

            if time_diff < allowed_win and time_diff < min_time_diff:
                min_time_diff = time_diff
                best_child_idx = j

        if best_child_idx is not None:
            pair_counter += 1
            approx_mid = 0.5 * (t_parent_end + peaks[best_child_idx]["_approx_t"])
            node_pairs.append((i, best_child_idx, approx_mid, pair_counter))
            matched_children.add(best_child_idx)

    # 7. 时域 IQ 包络精修
    pair_exact_dict: Dict[int, Tuple[float, float]] = {}
    env_traces: Dict[int, Dict] = {}

    for idx_p, idx_d, approx_t, p_num in node_pairs:
        p_par = peaks[idx_p]
        p_dau = peaks[idx_d]
        p_par["pair_num"] = p_num
        p_dau["pair_num"] = p_num

        bw_p = _adaptive_bw(p_par["sigma"], cfg)
        bw_d = _adaptive_bw(p_dau["sigma"], cfg)
        res = compute_precise_pair_decay(
            raw_iq_data,
            fs,
            rf_center_freq,
            p_par["_edge_freq"],
            p_dau["_edge_freq"],
            approx_t,
            spec_dt=spec_dt,
            cfg=cfg,
            envelope_bw_parent=bw_p,
            envelope_bw_daughter=bw_d,
            return_trace=return_diagnostics,
        )
        if return_diagnostics:
            t_ev, err_ev, tr = res
            env_traces[idx_p] = tr
            env_traces[idx_d] = tr
        else:
            t_ev, err_ev = res

        pair_exact_dict[idx_p] = (t_ev, err_ev)
        pair_exact_dict[idx_d] = (t_ev, err_ev)

    for idx, p in enumerate(peaks):
        st = p["exist_state"]
        if p["valid"] == 0 or st == 0:
            p["exist_time"] = total_time
            p["err_exist_time"] = 0.0
            p["is_stable"] = True

        elif st == 1:
            if idx in pair_exact_dict:
                t_decay, err_decay = pair_exact_dict[idx]
            else:
                bw = _adaptive_bw(p["sigma"], cfg)
                res = compute_precise_single_decay(
                    raw_iq_data,
                    fs,
                    rf_center_freq,
                    p["_edge_freq"],
                    exist_state=1,
                    approx_time=float(p["_approx_t"]),
                    spec_dt=spec_dt,
                    cfg=cfg,
                    envelope_bw=bw,
                    return_trace=return_diagnostics,
                )
                if return_diagnostics:
                    t_decay, err_decay, tr = res
                    env_traces[idx] = tr
                else:
                    t_decay, err_decay = res

            p["exist_time"] = float(np.clip(t_decay, 0.0, total_time))
            p["err_exist_time"] = float(err_decay)
            p["is_stable"] = False

        elif st == 2:
            if idx in pair_exact_dict:
                t_birth, err_birth = pair_exact_dict[idx]
            else:
                bw = _adaptive_bw(p["sigma"], cfg)
                res = compute_precise_single_decay(
                    raw_iq_data,
                    fs,
                    rf_center_freq,
                    p["_edge_freq"],
                    exist_state=2,
                    approx_time=float(p["_approx_t"]),
                    spec_dt=spec_dt,
                    cfg=cfg,
                    envelope_bw=bw,
                    return_trace=return_diagnostics,
                )
                if return_diagnostics:
                    t_birth, err_birth, tr = res
                    env_traces[idx] = tr
                else:
                    t_birth, err_birth = res

            t_birth = float(np.clip(t_birth, 0.0, total_time))
            p["exist_time"] = max(0.0, total_time - t_birth)
            p["err_exist_time"] = float(err_birth)
            p["is_stable"] = True

        p["filename"] = parsed.filename

    if return_diagnostics:
        diag = {
            "total_time": total_time,
            "spec_dt": spec_dt,
            "times_rel": (times_arr - times_arr[0]) if len(times_arr) > 0 else np.arange(n_frames) * spec_dt,
            "global_delta_cm": global_delta_cm,
            "global_n_ref": global_n_ref,
            "merge_events": merge_events,
            "merged_y_list": merged_y_list,
            "merged_sig_list": merged_sig_list,
            "wf_states": wf_states,
            "env_traces": env_traces,
            "member_freqs_list": [p.get("_member_freqs", [p["peak_pos"]]) for p in peaks],
        }

    for p in peaks:
        for k in list(p.keys()):
            if k.startswith("_"):
                p.pop(k, None)

    return (peaks, diag) if return_diagnostics else peaks
