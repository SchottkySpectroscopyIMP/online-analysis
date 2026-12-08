#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 4b - Step 3 精细离子信息与衰变时间提取模块
整合瀑布图初筛、基带校准 IQ 包络解调、子母核配对（含二级衰变链 exist_state=3）与 erf 阶跃精确拟合。
"""

import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
from scipy.signal import butter, filtfilt, find_peaks
from scipy.special import erf

try:
    from external.preprocessing import Preprocessing
except ImportError:
    from preprocessing import Preprocessing

from core.io_guard import ParsedInjectionName


@dataclass
class DecayAnalyzerConfig:
    peak_snr_factor: float = 6.0
    freq_delta_thresh: float = 8000.0    # 8 kHz 频差界限
    normal_time_window: float = 0.05     # 普通频差允许的最大时间差 (s)
    strict_time_window: float = 0.005    # 大频差(>8 kHz)下严格允许的最大时间差 (s)
    envelope_bw: float = 1500.0          # 包络提取带宽 (Hz)


_BUTTER_CACHE: Dict[Tuple[float, float, int], Tuple[np.ndarray, np.ndarray]] = {}
_BUTTER_LOCK = threading.Lock()


def _get_butter_coeffs(bw: float, fs_val: float, order: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    key = (float(bw), float(fs_val), int(order))
    with _BUTTER_LOCK:
        coeffs = _BUTTER_CACHE.get(key)
        if coeffs is None:
            nyq = 0.5 * fs_val
            wn = min(max((bw / 2.0) / nyq, 1e-6), 0.999)
            coeffs = butter(order, wn, btype="low")
            _BUTTER_CACHE[key] = coeffs
        return coeffs


def _to_baseband_freq(peak_freq: float, rf_center_freq: float, fs_val: float) -> float:
    """
    将频谱上的射频绝对频率 (Hz) 转换为原始 IQ 数据的基带频率偏移 (Hz)。
    防止 rf_center_freq 非 fs_val 整数倍时直接用射频频率下变频引发混叠失真。
    """
    if rf_center_freq > 0.0 and abs(peak_freq - rf_center_freq) <= fs_val:
        return float(peak_freq - rf_center_freq)
    return float(peak_freq)


def extract_envelope(
    data: np.ndarray,
    peak_freq: float,
    bw: float,
    fs_val: float,
    rf_center_freq: float = 0.0,
    order: int = 4,
) -> np.ndarray:
    """基带频率校准 + 下变频 + 零相位 Butterworth 低通滤波提取指定频率处的时域包络。"""
    if data is None or len(data) < 4 or fs_val <= 0:
        return np.array([], dtype=np.float64)
    n = len(data)
    bb_freq = _to_baseband_freq(peak_freq, rf_center_freq, fs_val)
    t = np.arange(n, dtype=np.float64) / fs_val
    shifted = data * np.exp(-1j * 2.0 * np.pi * bb_freq * t)
    b, a = _get_butter_coeffs(bw, fs_val, order=order)
    real_filt = filtfilt(b, a, np.real(shifted))
    imag_filt = filtfilt(b, a, np.imag(shifted))
    return np.hypot(real_filt, imag_filt)


def is_decayed_in_window(env: np.ndarray, fs: float, start_idx: int, threshold_ratio: float = 0.3) -> bool:
    """判断离子在 start_idx 生成后，在后续观测窗口内是否再次发生衰变消失。"""
    n = len(env)
    tail_len = max(1, int(0.05 * fs))
    if n == 0 or start_idx >= n - tail_len:
        return False

    start_idx_stable = max(0, start_idx + int(0.01 * fs))
    end_idx_stable = min(n, start_idx + int(0.10 * fs))
    if start_idx_stable >= end_idx_stable:
        return False

    baseline_high = float(np.mean(env[start_idx_stable:end_idx_stable]))
    if baseline_high <= 0:
        return False

    tail_signal = float(np.mean(env[-tail_len:]))
    return tail_signal < (baseline_high * threshold_ratio)


def compute_precise_chain_decay(
    raw_data: np.ndarray,
    raw_times: np.ndarray,
    fs: float,
    rf_center_freq: float,
    parent_freq: float,
    daughter_freq: float,
    approx_t: float,
    envelope_bw: float = 1500.0,
) -> Tuple[float, float]:
    """基于母核消失与子核生成的差分包络过零点计算精确衰变节点时刻 t。"""
    default_err = 1.0 / (2.0 * envelope_bw)
    if len(raw_data) < 4 or len(raw_times) < 2:
        return approx_t, default_err

    parent_env = extract_envelope(raw_data, parent_freq, envelope_bw, fs, rf_center_freq=rf_center_freq)
    daughter_env = extract_envelope(raw_data, daughter_freq, envelope_bw, fs, rf_center_freq=rf_center_freq)
    diff_env = daughter_env - parent_env

    t_min_bound = float(raw_times[0]) + 0.01
    t_max_bound = float(raw_times[-1]) - 0.01
    if t_min_bound >= t_max_bound:
        return approx_t, default_err

    t_start = max(t_min_bound, approx_t - 0.3)
    t_end = min(t_max_bound, approx_t + 0.3)
    if t_start > t_end:
        t_start, t_end = t_min_bound, t_max_bound

    search_indices = np.where((raw_times >= t_start) & (raw_times <= t_end))[0]
    if len(search_indices) == 0:
        return approx_t, default_err

    diff_in_search = diff_env[search_indices]
    decision_window = max(1, min(int(0.006 * fs), len(diff_in_search) - 1))

    zero_cross_idx = None
    for i in range(1, len(diff_in_search) - decision_window):
        has_prior_negative = np.any(diff_in_search[:i] <= 0.0)
        sustained_positive = (diff_in_search[i] > 0.0) and (np.mean(diff_in_search[i : i + decision_window]) > 0.0)
        if has_prior_negative and sustained_positive:
            zero_cross_idx = search_indices[i]
            break

    if zero_cross_idx is None:
        neg_indices = np.where(diff_in_search <= 0.0)[0]
        if len(neg_indices) > 0:
            last_neg = neg_indices[-1]
            after_neg = diff_in_search[last_neg:]
            rel_idx = last_neg + int(np.argmin(np.abs(after_neg)))
        else:
            rel_idx = int(np.argmin(np.abs(diff_in_search)))
        zero_cross_idx = search_indices[rel_idx]

    decay_time_raw = float(raw_times[zero_cross_idx])

    pre_mask = (raw_times >= max(float(raw_times[0]), decay_time_raw - 0.15)) & (raw_times < decay_time_raw - 0.05)
    post_mask = (raw_times > decay_time_raw + 0.05) & (raw_times <= min(decay_time_raw + 0.15, float(raw_times[-1])))
    if np.any(pre_mask) and np.any(post_mask):
        sigma_noise = float(np.sqrt((np.std(diff_env[pre_mask]) ** 2 + np.std(diff_env[post_mask]) ** 2) / 2.0))
    else:
        fallback_len = max(1, min(int(0.01 * fs), len(diff_in_search)))
        sigma_noise = float(np.std(diff_in_search[:fallback_len]))

    fit_hw = max(2, int(0.001 * fs))
    start_fit = max(0, zero_cross_idx - fit_hw)
    end_fit = min(len(raw_times), zero_cross_idx + fit_hw)
    if end_fit - start_fit > 2:
        slope_k, _ = np.polyfit(raw_times[start_fit:end_fit], diff_env[start_fit:end_fit], 1)
        slope_k = abs(float(slope_k)) if abs(float(slope_k)) > 1e-6 else 1.0
    else:
        slope_k = 1.0

    sigma_stat = sigma_noise / slope_k
    sigma_total = float(np.sqrt(sigma_stat ** 2 + default_err ** 2))
    return decay_time_raw, sigma_total


def _refine_step_time_from_envelope(
    t_sub: np.ndarray,
    env_sub: np.ndarray,
    approx_time: float,
    is_falling: bool,
    search_half_width: float = 0.5,
) -> float:
    """在 10 kHz 包络序列上用累积和极值精修初始阶跃时刻，防止粗估偏差导致 curve_fit 撞墙。"""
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
    raw_times: np.ndarray,
    fs: float,
    rf_center_freq: float,
    peak_freq: float,
    exist_state: int,
    approx_time: float,
    envelope_bw: float = 1500.0,
    env_cached: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """单信号包络 erf 阶跃边缘拟合（exist_state==1 消失沿；2/3 生成沿）。"""
    default_err = 1.0 / (2.0 * envelope_bw)
    if len(raw_data) < 4 or len(raw_times) < 2:
        return approx_time, default_err

    env = (
        env_cached
        if (env_cached is not None and len(env_cached) == len(raw_data))
        else extract_envelope(raw_data, peak_freq, envelope_bw, fs, rf_center_freq=rf_center_freq)
    )
    if len(env) == 0:
        return approx_time, default_err

    ds = max(1, int(fs / 10000))
    t_sub = raw_times[::ds]
    env_sub = env[::ds]
    if len(t_sub) < 5:
        t_sub, env_sub = raw_times, env

    dt_sub = float(t_sub[1] - t_sub[0]) if len(t_sub) >= 2 else (1.0 / max(fs, 1.0))
    is_falling = (exist_state == 1)

    if is_falling:
        def step_func(t, A, B, t0, sigma_t):
            return 0.5 * A * (1.0 - erf((t - t0) / (np.sqrt(2.0) * sigma_t))) + B
    else:
        def step_func(t, A, B, t0, sigma_t):
            return 0.5 * A * (1.0 + erf((t - t0) / (np.sqrt(2.0) * sigma_t))) + B

    t_min_axis = float(raw_times[0])
    t_max_axis = float(raw_times[-1])
    total_span = max(t_max_axis - t_min_axis, 1e-4)

    refined_approx = _refine_step_time_from_envelope(t_sub, env_sub, approx_time, is_falling, search_half_width=0.5)
    clamped_approx = float(np.clip(refined_approx, t_min_axis, t_max_axis))

    t0_min = max(t_min_axis, clamped_approx - 0.5)
    t0_max = min(t_max_axis, clamped_approx + 0.5)
    if t0_min >= t0_max:
        t0_min, t0_max = t_min_axis, t_max_axis

    sigma_min = max(0.5 * dt_sub, 1e-4)
    sigma_init = max(2.0 * dt_sub, 0.003)
    p0 = [
        max(float(np.ptp(env_sub)), 1e-6),
        float(np.min(env_sub)),
        float(np.clip(clamped_approx, t0_min + 1e-6, t0_max - 1e-6)),
        sigma_init,
    ]
    bounds = (
        [0.0, -np.inf, t0_min, sigma_min],
        [np.inf, np.inf, t0_max, 0.1],
    )

    try:
        popt, pcov = curve_fit(step_func, t_sub, env_sub, p0=p0, bounds=bounds, maxfev=1500)
        t_event = float(popt[2])
        diag_cov = np.diag(pcov)
        err_fit = float(np.sqrt(max(diag_cov[2], 0.0))) if np.isfinite(diag_cov[2]) else float("inf")

        # 健全性校验：若拟合误差发散或 t_event 死死卡在搜索边界，则回退到包络跳变粗估
        hit_boundary = (abs(t_event - t0_min) < 1e-5 and t0_min > t_min_axis) or (
            abs(t_event - t0_max) < 1e-5 and t0_max < t_max_axis
        )
        if not np.isfinite(err_fit) or err_fit > 0.25 * total_span or hit_boundary:
            return clamped_approx, max(default_err, 5.0 * dt_sub)

        sigma_total = float(np.sqrt(err_fit ** 2 + default_err ** 2))
        return t_event, sigma_total
    except Exception:
        return clamped_approx, max(default_err, 5.0 * dt_sub)


def extract_peaks_log_detect(
    f_arr: np.ndarray,
    p_log: np.ndarray,
    p_arr_raw: np.ndarray,
    p_time_interval: float,
    b_log: np.ndarray,
    snr_factor: float = 6.0,
) -> List[Dict]:
    """
    在对数空间寻峰并利用瀑布图累积和初步判断存在状态，在线性空间做矩估计求物理峰参。
    """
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
    if len(seeds) == 0:
        return []

    weights_raw = np.exp(log_diff) - 1.0
    linear_baseline = max(float(np.exp(log_median) - 1.0), 0.0)
    n_pts = len(weights_raw)
    n_frames = p_arr_raw.shape[0]

    results: List[Dict] = []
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
        if sigma == 0.0:
            sigma = float(np.mean(np.diff(f_arr))) / 2.0

        max_wi = float(np.max(wi))
        n_eff = max(sum_w / max(max_wi, 1e-12), 1.1)

        l_jdx, r_jdx = np.searchsorted(f_arr, [mu - 6.0 * sigma, mu + 6.0 * sigma])
        l_jdx = max(0, int(l_jdx))
        r_jdx = min(n_pts, max(l_jdx + 1, int(r_jdx)))

        pj_raw = np.sum(p_arr_raw[:, l_jdx:r_jdx], axis=-1)
        if n_frames >= 4:
            pj_cumsum = np.cumsum(pj_raw - np.mean(pj_raw))
            d2 = np.diff(np.diff(pj_cumsum))
            d2_std = float(np.std(d2))
            tdx_change = int(np.argmax(np.abs(d2))) + 1
            zscore_change = float(np.max(np.abs(d2))) / d2_std if d2_std > 1e-12 else 0.0
        else:
            pj_cumsum = np.zeros(n_frames)
            tdx_change = n_frames // 2
            zscore_change = 0.0

        if zscore_change < 3.0 or tdx_change <= 0 or tdx_change >= n_frames:
            height_ion = max_wi
            exist_state, exist_time_points = 0, n_frames
        else:
            b_slice = b_log[l_jdx:r_jdx]
            pre_mean = np.mean(p_arr_raw[:tdx_change, l_jdx:r_jdx], axis=0)
            post_mean = np.mean(p_arr_raw[tdx_change:, l_jdx:r_jdx], axis=0)
            temp_0 = float(np.exp(np.max(np.log(np.maximum(pre_mean, 1e-30)) - b_slice)) - 1.0)
            temp_1 = float(np.exp(np.max(np.log(np.maximum(post_mean, 1e-30)) - b_slice)) - 1.0)

            peak_win = {tdx_change - 1, tdx_change, tdx_change + 1}
            if temp_0 > temp_1 and (int(np.argmax(pj_cumsum)) in peak_win):
                height_ion = temp_0
                exist_state, exist_time_points = 1, tdx_change
            elif temp_0 < temp_1 and (int(np.argmin(pj_cumsum)) in peak_win):
                height_ion = temp_1
                exist_state, exist_time_points = 2, n_frames - tdx_change
            else:
                height_ion = max_wi
                exist_state, exist_time_points = 0, n_frames

        results.append(
            {
                "peak_pos": mu,
                "err_pos": sigma / np.sqrt(n_eff),
                "sigma": sigma,
                "err_sigma": sigma / np.sqrt(2.0 * n_eff),
                "height_ratio": max_wi,
                "height_ion": height_ion,
                "exist_state": exist_state,
                "exist_time": exist_time_points * p_time_interval,
            }
        )

    return sorted(results, key=lambda x: x["peak_pos"])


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
    if len(raw_iq) < 4:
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
) -> List[Dict]:
    """Step 3 主入口：结合重构谱与原始 .data 基带校准包络提取全部离子的 13 项物理参数。"""
    if len(times_arr) >= 2:
        spec_dt = float(times_arr[1] - times_arr[0])
        spec_duration = float(times_arr[-1] - times_arr[0])
        p_time_interval = spec_dt if spec_dt > 0 else 1e-3
    else:
        spec_duration = 0.0
        p_time_interval = 1e-3

    peaks = extract_peaks_log_detect(
        f_arr=freqs,
        p_log=pure_signal_log,
        p_arr_raw=psd_arrays_raw,
        p_time_interval=p_time_interval,
        b_log=log_baseline,
        snr_factor=cfg.peak_snr_factor,
    )
    if not peaks:
        return []

    raw_iq_data, fs, rf_center_freq = _load_injection_iq_segment(parsed, cache)
    if raw_iq_data is None or fs <= 0:
        raise RuntimeError(f"无法从原始 .data 加载注入 {parsed.filename} 的 IQ 波形")

    sample_duration = len(raw_iq_data) / fs
    if parsed.is_cross_file:
        total_time = spec_duration if (0 < spec_duration <= sample_duration * 1.2) else sample_duration
    else:
        total_time = spec_duration if spec_duration > 0 else sample_duration
    if total_time <= 0:
        return []

    raw_iq_times = np.arange(len(raw_iq_data), dtype=np.float64) / fs
    if raw_iq_times[-1] > 0:
        raw_iq_times = raw_iq_times * (total_time / float(raw_iq_times[-1]))

    for p in peaks:
        p["pair_num"] = 0
        p["valid"] = 1
        p["is_stable"] = False

    pair_counter = 0
    node_t1_pairs: List[Tuple[int, int, float, int]] = []
    matched_children = set()

    for parent_state, child_state in ((1, 2), (2, 3)):
        parent_indices = [i for i, p in enumerate(peaks) if p["exist_state"] == parent_state]
        for i in parent_indices:
            p_parent = peaks[i]
            t_parent_end = p_parent.get("exist_time", total_time / 2.0)
            freq_parent = p_parent["peak_pos"]

            best_child_idx = None
            min_time_diff = float("inf")

            for j, p_child in enumerate(peaks):
                if p_child["exist_state"] == child_state and j not in matched_children and i != j:
                    t_child_start = p_child.get("start_time", total_time - p_child.get("exist_time", 0.0))
                    freq_child = p_child["peak_pos"]

                    time_diff = abs(t_parent_end - t_child_start)
                    delta_freq = abs(freq_parent - freq_child)
                    allowed_win = (
                        cfg.strict_time_window if delta_freq > cfg.freq_delta_thresh else cfg.normal_time_window
                    )

                    if time_diff < allowed_win and time_diff < min_time_diff:
                        min_time_diff = time_diff
                        best_child_idx = j

            if best_child_idx is not None:
                pair_counter += 1
                node_t1_pairs.append((i, best_child_idx, t_parent_end, pair_counter))
                matched_children.add(best_child_idx)

    t1_exact_dict: Dict[int, Tuple[float, float]] = {}
    for idx_parent, idx_child, approx_t1, p_num in node_t1_pairs:
        p_parent = peaks[idx_parent]
        p_child = peaks[idx_child]
        p_parent["pair_num"] = p_num
        p_child["pair_num"] = p_num

        t1, err_t1 = compute_precise_chain_decay(
            raw_iq_data,
            raw_iq_times,
            fs,
            rf_center_freq,
            p_parent["peak_pos"],
            p_child["peak_pos"],
            approx_t1,
            envelope_bw=cfg.envelope_bw,
        )
        t1_exact_dict[idx_parent] = (t1, err_t1)
        p_child["_exact_birth"] = (t1, err_t1)

    for idx, p in enumerate(peaks):
        st = p["exist_state"]

        if st == 0:
            p["exist_time"] = total_time
            p["err_exist_time"] = 0.0
            p["is_stable"] = True

        elif st == 1:
            if idx in t1_exact_dict:
                t_decay, err_decay = t1_exact_dict[idx]
            else:
                app_t = p.get("exist_time", total_time / 2.0)
                t_decay, err_decay = compute_precise_single_decay(
                    raw_iq_data,
                    raw_iq_times,
                    fs,
                    rf_center_freq,
                    p["peak_pos"],
                    1,
                    app_t,
                    envelope_bw=cfg.envelope_bw,
                )
            p["exist_time"] = float(np.clip(t_decay, 0.0, total_time))
            p["err_exist_time"] = err_decay
            p["is_stable"] = False

        elif st in (2, 3):
            if "_exact_birth" in p:
                t_birth, err_birth = p["_exact_birth"]
            else:
                app_birth = total_time - p.get("exist_time", total_time / 2.0)
                app_birth = float(np.clip(app_birth, 0.01, max(0.02, total_time - 0.01)))
                t_birth, err_birth = compute_precise_single_decay(
                    raw_iq_data,
                    raw_iq_times,
                    fs,
                    rf_center_freq,
                    p["peak_pos"],
                    3,
                    app_birth,
                    envelope_bw=cfg.envelope_bw,
                )

            t_birth = float(np.clip(t_birth, 0.0, total_time))
            env_sub = extract_envelope(
                raw_iq_data, p["peak_pos"], cfg.envelope_bw, fs, rf_center_freq=rf_center_freq
            )
            start_idx = int(np.clip(t_birth * fs, 0, max(0, len(env_sub) - 1)))
            has_decayed = is_decayed_in_window(env_sub, fs, start_idx)

            if has_decayed:
                app_death = float(np.clip(t_birth + 0.5, min(t_birth + 0.01, total_time), total_time))
                t_death, err_death = compute_precise_single_decay(
                    raw_iq_data,
                    raw_iq_times,
                    fs,
                    rf_center_freq,
                    p["peak_pos"],
                    1,
                    app_death,
                    envelope_bw=cfg.envelope_bw,
                    env_cached=env_sub,
                )
                t_death = float(np.clip(t_death, t_birth, total_time))
                p["exist_state"] = 3
                p["exist_time"] = max(0.0, t_death - t_birth)
                p["err_exist_time"] = float(np.sqrt(err_birth ** 2 + err_death ** 2))
                p["is_stable"] = False
            else:
                p["exist_time"] = max(0.0, total_time - t_birth)
                p["err_exist_time"] = err_birth
                p["is_stable"] = True

        p["filename"] = parsed.filename
        p.pop("_exact_birth", None)

    return peaks
