#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
offline_refine/field_tracker.py
全自动“先寻迹、再修正”共模磁场晃动追踪模块（全局全单峰对齐版）：
  Stage 1: 全谱 ROI 联合 δ-空间互相关 + Viterbi 粗寻迹（免疫跳锁，剥离大晃动）
  Stage 2: 自动全局搜集全部 valid==1 单峰（不漏单峰、绝不混入宽簇）->
           短窗补零 FFT 抛物线精修 -> 活跃时段交替全局刻度对齐 -> 融合平均 dB/B(t)
           （若极端高流强注入单峰不足 2 个，自动无缝回退到宽峰 ROI 互相关精追踪）
"""

import inspect
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter
from scipy.signal import butter, resample_poly, sosfiltfilt, spectrogram


@dataclass
class FieldTrackConfig:
    # 1. Stage 1: .npz 全局粗寻迹（全谱 ROI 联合互相关 + Viterbi）
    roi_merge_gap_hz: float = 2500.0
    max_rois_coarse: int = 16
    coarse_max_drift_hz: float = 1500.0
    coarse_slew_ref_hz_per_s: float = 8000.0
    coarse_smooth_weight: float = 0.025
    coarse_iters: int = 2

    # 2. 全局单峰自动识别（基于单注入自身 sigma 分布自适应标定，不设数量上限）
    single_sigma_upper_bound_hz: float = 150.0  # 用于估计单粒子典型峰宽的粗上界
    single_sigma_rel_low: float = 0.50          # 纳入 [0.5, 1.5] * σ_single 内的全部单峰
    single_sigma_rel_high: float = 1.50
    single_sigma_abs_min_hz: float = 35.0
    single_sigma_abs_max_hz: float = 135.0
    min_single_peaks_for_align: int = 2         # 少于 2 个单峰时自动回退到宽峰 ROI 互相关

    # 3. Stage 2a: 全单峰全局对齐精追踪（覆盖 50 Hz 电源工频纹波）
    bb_fs_target_hz: float = 4000.0
    fine_win_ms: float = 12.0                   # 12 ms 窗 + 2 ms 步长，兼顾 50 Hz 纹波与频域锐度
    fine_hop_ms: float = 2.0
    fine_fft_n: int = 2048                      # 4000 / 2048 ≈ 1.95 Hz 网格 + 抛物线亚 Hz 精修
    fine_search_init_hz: float = 260.0          # 首轮残余搜索半径
    fine_search_polish_hz: float = 120.0        # 后续轮次收窄搜索半径防串扰
    fine_frame_snr_min: float = 4.0             # 活跃帧信噪比门槛（自动掩码衰变/产生暗区）
    global_align_inner_iters: int = 4           # 交替全局刻度对齐内循环轮数
    fine_max_iters: int = 3                     # 外循环重居中最大轮数
    fine_converge_hz: float = 5.0               # 残余峰值小于 5 Hz 即收敛
    fine_frame_snr_min: float = 5.0             # 从 4.0 略收紧至 5.0，挡掉弱帧底噪尖刺
    single_spike_reject_hz: float = 70.0        # 单峰 18 ms 局域滑动中值离群剔除阈值
    fine_lowpass_hz: float = 80.0               # 严格零相位低通截止频率（保真 50 Hz 纹波，根除 >120 Hz 锯齿）

    # 4. Stage 2b: 极端无单峰时的宽峰 ROI 互相关兜底参数
    max_rois_fallback: int = 8
    roi_max_half_span_hz: float = 2000.0
    fallback_max_res_hz: float = 350.0
    fallback_grid_step_hz: float = 2.0
    fallback_slew_ref_hz_per_s: float = 45000.0
    fallback_smooth_weight: float = 0.004


@dataclass
class FieldTrackResult:
    mode: str                          # "global_single_align" | "viterbi_roi_fallback" | "none"
    ref_indices: List[int]
    t_coarse: np.ndarray
    delta_coarse: np.ndarray           # 零均值粗相对频漂 df/f
    t_fine: np.ndarray
    delta_fine: np.ndarray             # 零均值最终相对频漂 df/f (即 δ_tilde(t))
    n_ref_fine: np.ndarray             # 每个精追踪时刻的有效参考单峰数
    f_ref_mid: float                   # 参考中心频率 (Hz)，仅用于 Hz 显示换算
    drift_rms_hz: float                # 等效频漂 RMS (Hz)
    drift_ptp_hz: float                # 等效频漂峰峰值 (Hz)
    aligned_offsets_hz: dict = field(default_factory=dict)


def check_raw_data_exists(parsed, data_dir: str, prefix: str) -> None:
    """显式检查对应 .data 文件（含跨文件 seq_next）是否存在，缺失时给出明确路径提示。"""
    seqs = [parsed.seq_curr]
    seq_next = getattr(parsed, "seq_next", None)
    if seq_next is not None and seq_next != parsed.seq_curr:
        seqs.append(seq_next)

    missing = []
    for seq in seqs:
        candidates = [
            os.path.join(data_dir, f"{prefix}_{seq}.data"),
            os.path.join(data_dir, f"{prefix}_{int(seq)}.data"),
            os.path.join(data_dir, f"{prefix}_{int(seq):04d}.data"),
        ]
        if not any(os.path.isfile(p) for p in candidates):
            missing.append(candidates[0])

    if missing:
        raise FileNotFoundError(
            "找不到以下原始 .data 文件（请检查 --data-dir 与 --prefix 拼写）：\n  "
            + "\n  ".join(missing)
        )


def load_injection_iq(parsed, cache, data_dir: str, prefix: str) -> Tuple[np.ndarray, float, float]:
    """复用 core.decay_analyzer._load_injection_iq_segment 读取单次注入原始 IQ 波形。"""
    check_raw_data_exists(parsed, data_dir, prefix)

    from core import decay_analyzer as da

    loader = getattr(da, "_load_injection_iq_segment", None)
    if loader is None:
        raise RuntimeError("core.decay_analyzer 中未找到 _load_injection_iq_segment")

    sig = inspect.signature(loader)
    params = list(sig.parameters.keys())
    kwargs = {}
    if "parsed" in params:
        kwargs["parsed"] = parsed
    if "cache" in params:
        kwargs["cache"] = cache

    res = loader(**kwargs) if len(kwargs) == len(params) else loader(parsed, cache)
    if res is None:
        raise RuntimeError(f"无法加载注入 {getattr(parsed, 'filename', parsed)} 的原始 IQ 数据")

    if isinstance(res, dict):
        return (
            np.asarray(res["iq"], dtype=np.complex64),
            float(res["fs"]),
            float(res["rf_center_freq"]),
        )

    iq = None
    scalars = []
    for item in res:
        if isinstance(item, np.ndarray) and np.iscomplexobj(item):
            iq = item.astype(np.complex64, copy=False)
        elif np.isscalar(item) and isinstance(item, (int, float, np.number)):
            scalars.append(float(item))

    if iq is None:
        raise RuntimeError("无法从 _load_injection_iq_segment 返回值中解析复数 IQ 波形")

    fs = None
    rf_center = None
    for val in scalars:
        if 1e5 <= val <= 5e7 and fs is None:
            fs = val
        elif val > 5e7 and rf_center is None:
            rf_center = val

    if fs is None or rf_center is None:
        bud = cache.get(parsed.seq_curr)
        bud_obj = bud[0] if isinstance(bud, tuple) else bud
        if fs is None:
            fs = float(getattr(bud_obj, "sampling_rate", 5.0e6))
        if rf_center is None:
            rf_center = float(getattr(bud_obj, "center_frequency", 308.0e6))

    return iq, fs, rf_center


def compute_nearest_neighbor_gaps(peaks: List[dict]) -> np.ndarray:
    """仅以 valid==1 的真实可见峰作为邻峰计算最小间距。"""
    n = len(peaks)
    if n <= 1:
        return np.full(n, 1e9, dtype=np.float64)
    pos = np.array([float(p["peak_pos"]) for p in peaks], dtype=np.float64)
    valid = np.array([int(p.get("valid", 1)) == 1 for p in peaks], dtype=bool)
    gaps = np.full(n, 1e9, dtype=np.float64)
    for i in range(n):
        diffs = np.abs(pos - pos[i])
        diffs[i] = 1e9
        diffs[~valid] = 1e9
        gaps[i] = float(np.min(diffs))
    return gaps


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(mask):
        return np.nan
    v = values[mask]
    w = weights[mask]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return float(v[np.searchsorted(cdf, 0.5)])


def _parabolic_offset(y_m1: float, y_0: float, y_p1: float) -> float:
    denom = y_m1 - 2.0 * y_0 + y_p1
    if denom >= -1e-18:
        return 0.0
    return float(np.clip(0.5 * (y_m1 - y_p1) / denom, -0.5, 0.5))


def _select_all_valid_single_peaks(peaks: List[dict], cfg: FieldTrackConfig) -> List[int]:
    """
    全自动全局搜集所有 valid==1 的单离子峰（一个不落，不设数量上限）：
    先在 sigma <= 150 Hz 的有效峰中估计本次注入的单粒子典型线宽 σ_single，
    再纳入所有落在 [0.5, 1.5] * σ_single（并钳位在合理物理区间内）的有效峰。
    """
    narrow_sigs = [
        float(p["sigma"])
        for p in peaks
        if int(p.get("valid", 1)) == 1
        and cfg.single_sigma_abs_min_hz <= float(p.get("sigma", 0.0)) <= cfg.single_sigma_upper_bound_hz
    ]
    if not narrow_sigs:
        return []

    sig_typ = float(np.median(narrow_sigs))
    lo = max(cfg.single_sigma_abs_min_hz, cfg.single_sigma_rel_low * sig_typ)
    hi = min(cfg.single_sigma_abs_max_hz, cfg.single_sigma_rel_high * sig_typ)

    return [
        i
        for i, p in enumerate(peaks)
        if int(p.get("valid", 1)) == 1 and lo <= float(p.get("sigma", 0.0)) <= hi
    ]


def _group_peaks_into_rois(
    peaks: List[dict],
    wf_snrs: np.ndarray,
    merge_gap_hz: float,
) -> List[dict]:
    """将所有 valid==1 的可见峰按频率聚类为 ROI（用于 Stage 1 全局粗轨及无单峰兜底）。"""
    valid_items = []
    for i, p in enumerate(peaks):
        if int(p.get("valid", 1)) != 1:
            continue
        f0 = float(p["peak_pos"])
        sig = max(float(p.get("sigma", 80.0)), 60.0)
        snr = max(float(wf_snrs[i]) if i < len(wf_snrs) else 1.0, 0.5)
        valid_items.append((f0, sig, snr, i))

    if not valid_items:
        return []

    valid_items.sort(key=lambda x: x[0])
    rois: List[dict] = []

    curr_indices = [valid_items[0][3]]
    curr_lo = valid_items[0][0] - 2.5 * valid_items[0][1]
    curr_hi = valid_items[0][0] + 2.5 * valid_items[0][1]
    curr_snrs = [valid_items[0][2]]
    curr_sigs = [valid_items[0][1]]

    for f0, sig, snr, idx in valid_items[1:]:
        lo_i = f0 - 2.5 * sig
        hi_i = f0 + 2.5 * sig
        if lo_i <= curr_hi + merge_gap_hz:
            curr_indices.append(idx)
            curr_hi = max(curr_hi, hi_i)
            curr_lo = min(curr_lo, lo_i)
            curr_snrs.append(snr)
            curr_sigs.append(sig)
        else:
            rois.append(
                {
                    "indices": curr_indices,
                    "f_center": 0.5 * (curr_lo + curr_hi),
                    "half_width": max(0.5 * (curr_hi - curr_lo), 400.0),
                    "max_snr": float(max(curr_snrs)),
                    "weight": float(np.log1p(sum(curr_snrs))),
                    "min_sigma": float(min(curr_sigs)),
                }
            )
            curr_indices = [idx]
            curr_lo, curr_hi = lo_i, hi_i
            curr_snrs = [snr]
            curr_sigs = [sig]

    rois.append(
        {
            "indices": curr_indices,
            "f_center": 0.5 * (curr_lo + curr_hi),
            "half_width": max(0.5 * (curr_hi - curr_lo), 400.0),
            "max_snr": float(max(curr_snrs)),
            "weight": float(np.log1p(sum(curr_snrs))),
            "min_sigma": float(min(curr_sigs)),
        }
    )

    rois.sort(key=lambda r: r["weight"], reverse=True)
    return rois


def _viterbi_track(
    score_mat: np.ndarray,
    grid_vals: np.ndarray,
    step_scale: float,
    smooth_weight: float,
    max_jump_bins: int,
) -> np.ndarray:
    """在全局 2D 相似度矩阵 score_mat(T, K) 上执行 Viterbi 动态规划寻迹。"""
    n_t, n_k = score_mat.shape
    if n_t == 0 or n_k == 0:
        return np.zeros(n_t, dtype=np.float64)
    if n_k == 1:
        return np.full(n_t, float(grid_vals[0]), dtype=np.float64)

    grid_step = float(grid_vals[1] - grid_vals[0])
    scale_bins = max(step_scale / max(grid_step, 1e-18), 1.0)
    r_jump = min(max(2, int(max_jump_bins)), n_k - 1)

    offsets = np.arange(-r_jump, r_jump + 1, dtype=np.float64)
    pen = smooth_weight * ((offsets / scale_bins) ** 2)

    dp_prev = score_mat[0].astype(np.float64).copy()
    backptr = np.zeros((n_t, n_k), dtype=np.int32)
    idx_k = np.arange(n_k, dtype=np.int32)

    for t in range(1, n_t):
        best_val = np.full(n_k, -1e18, dtype=np.float64)
        best_prev = idx_k.copy()

        for j, d in enumerate(range(-r_jump, r_jump + 1)):
            p_cost = pen[j]
            if d == 0:
                cand = dp_prev - p_cost
                mask = cand > best_val
                best_val[mask] = cand[mask]
                best_prev[mask] = idx_k[mask]
            elif d > 0:
                cand = dp_prev[:-d] - p_cost
                sub_best = best_val[d:]
                mask = cand > sub_best
                sub_best[mask] = cand[mask]
                best_prev[d:][mask] = idx_k[:-d][mask]
            else:
                ad = -d
                cand = dp_prev[ad:] - p_cost
                sub_best = best_val[:-ad]
                mask = cand > sub_best
                sub_best[mask] = cand[mask]
                best_prev[:-ad][mask] = idx_k[ad:][mask]

        dp_prev = best_val + score_mat[t]
        backptr[t] = best_prev

    path_idx = np.zeros(n_t, dtype=np.int32)
    path_idx[-1] = int(np.argmax(dp_prev))
    for t in range(n_t - 2, -1, -1):
        path_idx[t] = backptr[t + 1, path_idx[t + 1]]

    track = np.zeros(n_t, dtype=np.float64)
    for t in range(n_t):
        k = int(path_idx[t])
        off = 0.0
        if 0 < k < n_k - 1:
            ym, y0, yp = float(score_mat[t, k - 1]), float(score_mat[t, k]), float(score_mat[t, k + 1])
            if y0 >= ym and y0 >= yp:
                off = _parabolic_offset(ym, y0, yp)
        track[t] = float(grid_vals[k]) + off * grid_step

    return track


def _batch_norm_xcorr(frames: np.ndarray, template: np.ndarray, max_lag: int) -> np.ndarray:
    n_t, n_b = frames.shape
    t0 = template - float(np.mean(template))
    t_norm = float(np.linalg.norm(t0))
    if t_norm < 1e-12:
        return np.zeros((n_t, 2 * max_lag + 1), dtype=np.float64)

    f0 = frames - np.mean(frames, axis=1, keepdims=True)
    f_norm = np.maximum(np.linalg.norm(f0, axis=1, keepdims=True), 1e-12)

    n_fft = 1 << int(np.ceil(np.log2(n_b + 2 * max_lag + 1)))
    F = np.fft.rfft(f0, n=n_fft, axis=1)
    T_conj = np.conj(np.fft.rfft(t0, n=n_fft))
    cc_full = np.fft.irfft(F * T_conj[None, :], n=n_fft, axis=1)

    cc = np.concatenate([cc_full[:, -max_lag:], cc_full[:, : max_lag + 1]], axis=1)
    cc /= f_norm * t_norm
    return cc


def _align_frames_by_shifts(frames: np.ndarray, shift_bins: np.ndarray) -> np.ndarray:
    n_t, n_b = frames.shape
    x = np.arange(n_b, dtype=np.float64)
    aligned = np.empty_like(frames)
    for ti in range(n_t):
        aligned[ti] = np.interp(x + float(shift_bins[ti]), x, frames[ti], left=0.0, right=0.0)
    return aligned


def _stage1_coarse_viterbi_track(
    freqs: np.ndarray,
    times_center: np.ndarray,
    psd_raw: np.ndarray,
    log_base: np.ndarray,
    rois: List[dict],
    cfg: FieldTrackConfig,
) -> np.ndarray:
    """Stage 1: .npz 全谱联合互相关 + Viterbi 全局连续粗轨迹。"""
    n_t = psd_raw.shape[0]
    if not rois or n_t < 2:
        return np.zeros(n_t, dtype=np.float64)

    df_bin = float(freqs[1] - freqs[0])
    f_mid = float(np.median(freqs))
    dt_med = float(np.median(np.diff(times_center))) if n_t > 1 else 0.05
    base_lin = np.exp(log_base)

    d_max = cfg.coarse_max_drift_hz / f_mid
    d_step = df_bin / f_mid
    n_half = max(4, int(round(d_max / d_step)))
    delta_grid = np.linspace(-n_half * d_step, n_half * d_step, 2 * n_half + 1)

    roi_slices = []
    for roi in rois[: cfg.max_rois_coarse]:
        fc = roi["f_center"]
        pad = roi["half_width"] + cfg.coarse_max_drift_hz + 500.0
        l_bin = max(0, int(np.searchsorted(freqs, fc - pad)))
        r_bin = min(len(freqs), int(np.searchsorted(freqs, fc + pad)))
        max_lag = int(np.ceil((d_max * fc) / df_bin)) + 2
        if r_bin - l_bin < 2 * max_lag + 8:
            continue
        ratio = psd_raw[:, l_bin:r_bin] / np.maximum(base_lin[l_bin:r_bin][None, :], 1e-30) - 1.0
        log_ex = np.log1p(np.maximum(ratio, 0.0))
        roi_slices.append((fc, roi["weight"], max_lag, log_ex))

    if not roi_slices:
        return np.zeros(n_t, dtype=np.float64)

    delta_track = np.zeros(n_t, dtype=np.float64)
    step_scale_delta = (cfg.coarse_slew_ref_hz_per_s * dt_med) / f_mid
    max_jump_bins = max(4, int(round((1200.0 / f_mid) / d_step)))

    for it in range(max(1, cfg.coarse_iters)):
        score_sum = np.zeros((n_t, len(delta_grid)), dtype=np.float64)
        w_sum = 0.0

        for fc, w_roi, max_lag, log_ex in roi_slices:
            if it == 0:
                template = np.mean(log_ex, axis=0)
            else:
                shift_bins = (delta_track * fc) / df_bin
                template = np.mean(_align_frames_by_shifts(log_ex, shift_bins), axis=0)

            cc = _batch_norm_xcorr(log_ex, template, max_lag)
            lag_deltas = (np.arange(-max_lag, max_lag + 1, dtype=np.float64) * df_bin) / fc
            for ti in range(n_t):
                score_sum[ti] += w_roi * np.interp(delta_grid, lag_deltas, cc[ti], left=0.0, right=0.0)
            w_sum += w_roi

        score_global = score_sum / max(w_sum, 1e-12)
        delta_track = _viterbi_track(
            score_mat=score_global,
            grid_vals=delta_grid,
            step_scale=step_scale_delta,
            smooth_weight=cfg.coarse_smooth_weight,
            max_jump_bins=max_jump_bins,
        )
        delta_track -= float(np.mean(delta_track))

    return delta_track


def _factor_two_stage_decimation(total_decim: int) -> Tuple[int, int]:
    best_d1 = 1
    root = int(round(np.sqrt(total_decim)))
    for d in range(root, 1, -1):
        if total_decim % d == 0:
            best_d1 = d
            break
    return best_d1, total_decim // best_d1


def demodulate_and_decimate_zero_phase(
    iq_data: np.ndarray,
    fs: float,
    bb_freq_hz: float,
    rf_freq_hz: float,
    psi_rad_per_hz: Optional[np.ndarray],
    target_fs_hz: float,
    lowpass_half_bw_hz: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """沿给定共模相位轨迹 Ψ(t) 对 5 MHz IQ 做动态下变频 + 严格零相位两级多相降采样。"""
    n = len(iq_data)
    t = np.arange(n, dtype=np.float64) / fs

    phase = (2.0 * np.pi * bb_freq_hz) * t
    if psi_rad_per_hz is not None:
        phase = phase + rf_freq_hz * psi_rad_per_hz
    phase_mod = np.mod(phase, 2.0 * np.pi).astype(np.float32)

    mixed = iq_data * (np.cos(phase_mod) - 1j * np.sin(phase_mod)).astype(np.complex64)

    total_decim = max(1, int(round(fs / target_fs_hz)))
    d1, d2 = _factor_two_stage_decimation(total_decim)
    y = mixed.astype(np.complex128)
    if d1 > 1:
        y = resample_poly(y, up=1, down=d1)
    if d2 > 1:
        y = resample_poly(y, up=1, down=d2)
    fs_out = fs / float(d1 * d2)
    return y, fs_out


def build_common_mode_psi(t_grid: np.ndarray, delta_grid: np.ndarray, n_samples: int, fs: float) -> np.ndarray:
    """将零均值相对频漂 δ_tilde(t) 保形三次插值到 5 MHz 采样点并积分得到 Ψ(t) (rad/Hz)。"""
    t_full = np.arange(n_samples, dtype=np.float64) / fs
    if len(t_grid) < 2 or np.allclose(delta_grid, 0.0):
        return np.zeros(n_samples, dtype=np.float64)
    interp = PchipInterpolator(t_grid, delta_grid, extrapolate=True)
    t_clamped = np.clip(t_full, float(t_grid[0]), float(t_grid[-1]))
    delta_full = interp(t_clamped)
    delta_full -= float(np.mean(delta_full))
    return 2.0 * np.pi * cumulative_trapezoid(delta_full, dx=1.0 / fs, initial=0.0)


def _extract_single_peak_fine_series(
    z_bb: np.ndarray,
    fs_bb: float,
    search_radius_hz: float,
    cfg: FieldTrackConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    对单个单离子基带波形做短窗补零 FFT + 抛物线精修，
    返回 (t_centers, df_res_hz, frame_snr)，暗区/低 SNR 帧自动置 NaN。
    """
    win_n = max(16, int(round(cfg.fine_win_ms * 1e-3 * fs_bb)))
    hop_n = max(2, int(round(cfg.fine_hop_ms * 1e-3 * fs_bb)))
    n = len(z_bb)
    if n < win_n:
        return np.array([0.5 * n / fs_bb]), np.array([np.nan]), np.array([0.0])

    starts = np.arange(0, n - win_n + 1, hop_n, dtype=np.int64)
    t_centers = (starts + 0.5 * win_n) / fs_bb
    n_fft = max(cfg.fine_fft_n, 1 << int(np.ceil(np.log2(win_n * 8))))
    window = np.hanning(win_n)

    freqs_fft = np.fft.fftshift(np.fft.fftfreq(n_fft, d=1.0 / fs_bb))
    df_fft = float(freqs_fft[1] - freqs_fft[0])

    search_idx = np.where(np.abs(freqs_fft) <= search_radius_hz)[0]
    # 在通带内搜索区外测本底（用中位数天然免疫邻峰尖刺）
    bg_mask = (np.abs(freqs_fft) > search_radius_hz) & (np.abs(freqs_fft) <= 0.44 * fs_bb)
    bg_idx = np.where(bg_mask)[0]

    # 向量化批量构造帧矩阵做一次性 FFT，大幅提速
    idx_mat = starts[:, None] + np.arange(win_n, dtype=np.int64)[None, :]
    segs = z_bb[idx_mat] * window[None, :]
    specs = np.abs(np.fft.fftshift(np.fft.fft(segs, n=n_fft, axis=1), axes=1)) ** 2

    sub_specs = specs[:, search_idx]
    pk_locals = np.argmax(sub_specs, axis=1)
    pks = search_idx[pk_locals]

    bg_vals = specs[:, bg_idx] if len(bg_idx) >= 16 else specs
    bg_med = np.median(bg_vals, axis=1)
    bg_mad = np.median(np.abs(bg_vals - bg_med[:, None]), axis=1) * 1.4826
    bg_std = np.maximum(bg_mad, 1e-30)

    pk_vals = specs[np.arange(len(starts)), pks]
    snr_arr = (pk_vals - bg_med) / bg_std

    df_res = np.full(len(starts), np.nan, dtype=np.float64)
    for i in range(len(starts)):
        if snr_arr[i] < cfg.fine_frame_snr_min:
            continue
        k = int(pks[i])
        off = 0.0
        if 0 < k < n_fft - 1:
            off = _parabolic_offset(float(specs[i, k - 1]), float(specs[i, k]), float(specs[i, k + 1]))
        df_res[i] = float(freqs_fft[k]) + off * df_fft

    # 防线 1：单峰时间连续性去毛刺（剔除孤立单帧噪声跳抓）
    valid_idx = np.where(np.isfinite(df_res))[0]
    if len(valid_idx) >= 7:
        win_m = min(9, len(valid_idx) if len(valid_idx) % 2 == 1 else len(valid_idx) - 1)
        med_local = median_filter(df_res[valid_idx], size=win_m, mode="nearest")
        bad = np.abs(df_res[valid_idx] - med_local) > cfg.single_spike_reject_hz
        df_res[valid_idx[bad]] = np.nan

    return t_centers, df_res, snr_arr


def _lowpass_zero_phase_delta(t_grid: np.ndarray, delta: np.ndarray, cutoff_hz: float) -> np.ndarray:
    """对追踪出的相对频漂 δ(t) 做 5 点去刺 + 4 阶零相位低通，保真 50 Hz 纹波并彻底清除高频毛刺。"""
    if cutoff_hz <= 0.0 or len(t_grid) < 16:
        return delta
    dt = float(np.median(np.diff(t_grid)))
    if dt <= 0.0:
        return delta
    nyq = 0.5 / dt
    if cutoff_hz >= 0.95 * nyq:
        return delta
    d_clean = median_filter(delta, size=5, mode="nearest")
    sos = butter(4, cutoff_hz / nyq, btype="low", output="sos")
    padlen = min(3 * (2 * sos.shape[0] + 1), len(d_clean) - 1)
    d_filt = sosfiltfilt(sos, d_clean, padlen=padlen)
    d_filt -= float(np.mean(d_filt))
    return d_filt

def _global_offset_aligned_fusion(
    delta_mat: np.ndarray,
    w_mat: np.ndarray,
    f_ref_mid: float,
    n_inner_iters: int = 4,
    cons_scale_hz: float = 8.0,
    cons_reject_hz: float = 25.0,
    min_active_ratio: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    全局刻度对齐 + 残差一致性自适应重加权融合：
    自动对极弱噪峰与个体非共模慢漂峰降权/剔除，确保仅严格共模的单峰驱动最终 dB/B(t)。
    """
    n_peaks, n_t = delta_mat.shape
    offsets = np.zeros(n_peaks, dtype=np.float64)
    peak_cons_w = np.ones(n_peaks, dtype=np.float64)

    for k in range(n_peaks):
        m = np.isfinite(delta_mat[k]) & (w_mat[k] > 0)
        if np.sum(m) < max(3, int(min_active_ratio * n_t)):
            peak_cons_w[k] = 0.0
        else:
            offsets[k] = _weighted_median(delta_mat[k, m], w_mat[k, m])

    # 防线 2a：用各峰活跃帧中位权重替代逐帧瑞利涨落权重，杜绝 2 峰投票反复横跳
    w_smooth = np.zeros_like(w_mat)
    for k in range(n_peaks):
        m = np.isfinite(delta_mat[k]) & (w_mat[k] > 0)
        if np.any(m):
            w_smooth[k, m] = float(np.median(w_mat[k, m]))
    w_mat = w_smooth

    # 防御：若全都被活跃比例过滤，则恢复全部非空峰
    if not np.any(peak_cons_w > 0):
        peak_cons_w[:] = 1.0

    delta_cm = np.zeros(n_t, dtype=np.float64)
    n_active = np.zeros(n_t, dtype=np.int32)

    for it in range(max(1, n_inner_iters)):
        eff_w = w_mat * peak_cons_w[:, None]
        for ti in range(n_t):
            v = delta_mat[:, ti] - offsets
            w = eff_w[:, ti]
            m = np.isfinite(v) & (w > 0)
            n_active[ti] = int(np.sum(m))
            if n_active[ti] == 1:
                delta_cm[ti] = float(v[m][0])
            elif n_active[ti] >= 2:
                med_v = _weighted_median(v[m], w[m])
                # 防线 2b：在加权中位数附近做 Cauchy 软融合，消除硬切换阶跃
                scale_d = 25.0 / max(f_ref_mid, 1.0)
                rob_w = w[m] / (1.0 + ((v[m] - med_v) / scale_d) ** 2)
                w_tot = float(np.sum(rob_w))
                delta_cm[ti] = float(np.sum(rob_w * v[m]) / w_tot) if w_tot > 1e-18 else med_v
            elif ti > 0:
                delta_cm[ti] = delta_cm[ti - 1]

        valid_t = np.where(n_active > 0)[0]
        if len(valid_t) > 0 and valid_t[0] > 0:
            delta_cm[: valid_t[0]] = delta_cm[valid_t[0]]
        delta_cm -= float(np.mean(delta_cm))

        # 更新各峰常数偏置，并从第 2 轮起计算各峰相对全局曲线的残差一致性权重
        res_mad_hz = np.full(n_peaks, np.inf, dtype=np.float64)
        for k in range(n_peaks):
            m = np.isfinite(delta_mat[k]) & (w_mat[k] > 0)
            if not np.any(m):
                continue
            diff = delta_mat[k, m] - delta_cm[m]
            offsets[k] = _weighted_median(diff, w_mat[k, m])
            res_hz = np.abs(diff - offsets[k]) * f_ref_mid
            res_mad_hz[k] = float(np.median(res_hz) * 1.4826)

        if it >= 0 and np.sum(np.isfinite(res_mad_hz)) >= 3:
            new_w = 1.0 / (1.0 + (res_mad_hz / cons_scale_hz) ** 2)
            new_w = np.where(res_mad_hz > cons_reject_hz, 0.0, new_w)
            new_w = np.where(np.isfinite(res_mad_hz), new_w, 0.0)
            # 至少保留残差最小的 2 个峰，避免极端工况权重全归零
            if np.sum(new_w > 0.05) >= 2:
                peak_cons_w = new_w

    if n_t >= 5:
        delta_cm = median_filter(delta_cm, size=3, mode="nearest")
        delta_cm -= float(np.mean(delta_cm))

    return delta_cm, offsets, n_active 

def _stage2_global_single_peak_align(
    iq_data: np.ndarray,
    fs: float,
    rf_center_freq: float,
    f_mid: float,
    peaks: List[dict],
    single_indices: List[int],
    nn_gaps: np.ndarray,
    t_init: np.ndarray,
    delta_init: np.ndarray,
    cfg: FieldTrackConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Stage 2a: 全局使用全部有效单峰，先逐单峰独立提取残余频漂，再做全局刻度对齐融合，
    迭代重居中直至残余收敛到 < 5 Hz。
    """
    t_curr = t_init.copy()
    delta_curr = delta_init.copy()
    t_fine = t_curr
    n_active = np.zeros(len(t_curr), dtype=np.int32)
    cum_offsets_hz = {idx: 0.0 for idx in single_indices}

    for it in range(max(1, cfg.fine_max_iters)):
        psi_curr = build_common_mode_psi(t_curr, delta_curr, len(iq_data), fs)
        base_search_hz = cfg.fine_search_init_hz if it == 0 else cfg.fine_search_polish_hz

        t_ref = None
        delta_rows = []
        w_rows = []

        for p_idx in single_indices:
            f0 = float(peaks[p_idx]["peak_pos"])
            # 沿上一轮已对齐的刻度基准 f0 + offset 下变频，让每条单峰精确居于 0 Hz
            f_track = f0 + cum_offsets_hz[p_idx]
            bb_freq = f_track - rf_center_freq

            # 防邻峰串扰：搜索半径严格不超过最近可见邻峰距的 40%
            safe_search = min(base_search_hz, max(60.0, 0.40 * float(nn_gaps[p_idx])))

            z_bb, fs_bb = demodulate_and_decimate_zero_phase(
                iq_data=iq_data,
                fs=fs,
                bb_freq_hz=bb_freq,
                rf_freq_hz=f_track,
                psi_rad_per_hz=psi_curr,
                target_fs_hz=cfg.bb_fs_target_hz,
            )
            t_c, df_res, snr_c = _extract_single_peak_fine_series(z_bb, fs_bb, safe_search, cfg)
            if t_ref is None:
                t_ref = t_c

            # 统一长度（理论上同一 fs_bb 长度完全一致，防御性对齐）
            if len(t_c) != len(t_ref):
                idx_m = np.clip(np.searchsorted(t_c, t_ref), 0, len(t_c) - 1)
                df_res = df_res[idx_m]
                snr_c = snr_c[idx_m]

            delta_rows.append(df_res / f_track)
            w_rows.append(np.where(np.isfinite(df_res), np.log1p(np.maximum(snr_c, 0.0)), 0.0))

        t_fine = t_ref
        delta_mat = np.vstack(delta_rows)
        w_mat = np.vstack(w_rows)

        delta_res, offsets_res, n_active = _global_offset_aligned_fusion(
            delta_mat=delta_mat,
            w_mat=w_mat,
            n_inner_iters=cfg.global_align_inner_iters,
            f_ref_mid = f_mid, 
        )

        # 累积更新每个单峰相对全局磁场基准的精确常数偏置
        for k, p_idx in enumerate(single_indices):
            f_track = float(peaks[p_idx]["peak_pos"]) + cum_offsets_hz[p_idx]
            cum_offsets_hz[p_idx] += float(offsets_res[k] * f_track)

        interp_base = PchipInterpolator(t_curr, delta_curr, extrapolate=True)
        delta_base_on_fine = interp_base(np.clip(t_fine, float(t_curr[0]), float(t_curr[-1])))
        delta_total = delta_base_on_fine + delta_res
        delta_total -= float(np.mean(delta_total))

        res_p98_hz = float(np.percentile(np.abs(delta_res), 98) * f_mid) if len(delta_res) > 0 else 0.0
        delta_total = _lowpass_zero_phase_delta(t_fine, delta_total, cfg.fine_lowpass_hz)
        t_curr = t_fine
        delta_curr = delta_total

        if res_p98_hz < cfg.fine_converge_hz:
            break

    return t_curr, delta_curr, n_active, cum_offsets_hz


def _stage2_roi_xcorr_fallback(
    iq_data: np.ndarray,
    fs: float,
    rf_center_freq: float,
    f_mid: float,
    rois_fine: List[dict],
    t_init: np.ndarray,
    delta_init: np.ndarray,
    cfg: FieldTrackConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stage 2b（兜底）：极端高流强无单离子峰时，用宽峰 ROI 互相关 + Viterbi 精追踪。"""
    t_curr = t_init.copy()
    delta_curr = delta_init.copy()

    d_res_max = cfg.fallback_max_res_hz / f_mid
    d_res_step = cfg.fallback_grid_step_hz / f_mid
    n_half = max(10, int(round(d_res_max / d_res_step)))
    delta_res_grid = np.linspace(-n_half * d_res_step, n_half * d_res_step, 2 * n_half + 1)

    t_fine = t_curr
    n_rois_used = len(rois_fine)

    for _ in range(2):
        psi_curr = build_common_mode_psi(t_curr, delta_curr, len(iq_data), fs)
        score_sum = None
        w_sum = 0.0
        t_fine_ref = None
        valid_roi_cnt = 0

        for roi in rois_fine:
            fc = roi["f_center"]
            half_span = min(roi["half_width"] + 600.0, cfg.roi_max_half_span_hz)
            target_fs = max(2.6 * half_span, 5000.0)
            z_bb, fs_bb = demodulate_and_decimate_zero_phase(
                iq_data=iq_data,
                fs=fs,
                bb_freq_hz=fc - rf_center_freq,
                rf_freq_hz=fc,
                psi_rad_per_hz=psi_curr,
                target_fs_hz=target_fs,
            )
            nperseg = max(32, int(round(cfg.fine_win_ms * 1e-3 * fs_bb)))
            hop = max(4, int(round(cfg.fine_hop_ms * 1e-3 * fs_bb)))
            if len(z_bb) < nperseg:
                continue
            nfft = max(2048, 1 << int(np.ceil(np.log2(nperseg * 8))))
            f_stft, t_stft, sxx = spectrogram(
                z_bb,
                fs=fs_bb,
                window="hann",
                nperseg=nperseg,
                noverlap=nperseg - hop,
                nfft=nfft,
                return_onesided=False,
                mode="psd",
            )
            f_stft = np.fft.fftshift(f_stft)
            sxx = np.fft.fftshift(sxx, axes=0).T
            keep = np.abs(f_stft) <= min(half_span, 0.42 * fs_bb)
            f_sub = f_stft[keep]
            sxx_sub = sxx[:, keep]
            df_stft = float(f_sub[1] - f_sub[0])
            max_lag = int(np.ceil((d_res_max * fc) / df_stft)) + 2
            if sxx_sub.shape[1] < 2 * max_lag + 8:
                continue

            bg_q25 = np.percentile(sxx_sub, 25, axis=1, keepdims=True)
            log_ex = np.log1p(np.maximum(sxx_sub / np.maximum(bg_q25, 1e-30) - 1.0, 0.0))
            cc = _batch_norm_xcorr(log_ex, np.mean(log_ex, axis=0), max_lag)
            lag_deltas = (np.arange(-max_lag, max_lag + 1, dtype=np.float64) * df_stft) / fc

            if t_fine_ref is None:
                t_fine_ref = t_stft
                score_sum = np.zeros((len(t_fine_ref), len(delta_res_grid)), dtype=np.float64)

            n_tf = len(t_fine_ref)
            w_roi = roi["weight"]
            idx_map = (
                np.arange(n_tf)
                if len(t_stft) == n_tf
                else np.clip(np.searchsorted(t_stft, t_fine_ref), 0, len(t_stft) - 1)
            )
            for ti in range(n_tf):
                score_sum[ti] += w_roi * np.interp(delta_res_grid, lag_deltas, cc[idx_map[ti]], left=0.0, right=0.0)
            w_sum += w_roi
            valid_roi_cnt += 1

        if score_sum is None or w_sum <= 1e-12:
            break

        t_fine = t_fine_ref
        n_rois_used = valid_roi_cnt
        dt_fine = float(np.median(np.diff(t_fine))) if len(t_fine) > 1 else (cfg.fine_hop_ms * 1e-3)
        delta_res = _viterbi_track(
            score_mat=score_sum / w_sum,
            grid_vals=delta_res_grid,
            step_scale=(cfg.fallback_slew_ref_hz_per_s * dt_fine) / f_mid,
            smooth_weight=cfg.fallback_smooth_weight,
            max_jump_bins=max(12, int(round((250.0 / f_mid) / d_res_step))),
        )
        interp_base = PchipInterpolator(t_curr, delta_curr, extrapolate=True)
        delta_total = interp_base(np.clip(t_fine, float(t_curr[0]), float(t_curr[-1]))) + delta_res
        delta_total -= float(np.mean(delta_total))
        t_curr, delta_curr = t_fine, delta_total

    return t_curr, delta_curr, np.full(len(t_curr), n_rois_used, dtype=np.int32)


def track_injection_field_drift(
    freqs: np.ndarray,
    times_rel: np.ndarray,
    psd_raw: np.ndarray,
    log_base: np.ndarray,
    peaks: List[dict],
    wf_snrs: np.ndarray,
    iq_data: np.ndarray,
    fs: float,
    rf_center_freq: float,
    cfg: Optional[FieldTrackConfig] = None,
) -> FieldTrackResult:
    """端到端执行：Stage 1 (.npz 全局粗轨) -> Stage 2 (全单峰全局刻度对齐精追踪 / 宽峰兜底)。"""
    if cfg is None:
        cfg = FieldTrackConfig()

    f_mid = float(np.median(freqs))
    dt_npz = float(np.median(np.diff(times_rel))) if len(times_rel) > 1 else 0.05
    t_coarse_center = times_rel + 0.5 * dt_npz

    rois = _group_peaks_into_rois(peaks, wf_snrs, merge_gap_hz=cfg.roi_merge_gap_hz)
    if not rois:
        z = np.zeros(len(t_coarse_center), dtype=np.float64)
        return FieldTrackResult(
            mode="none",
            ref_indices=[],
            t_coarse=t_coarse_center,
            delta_coarse=z,
            t_fine=t_coarse_center.copy(),
            delta_fine=z.copy(),
            n_ref_fine=np.zeros(len(t_coarse_center), dtype=np.int32),
            f_ref_mid=f_mid,
            drift_rms_hz=0.0,
            drift_ptp_hz=0.0,
        )

    # Stage 1: .npz 全谱联合互相关 + Viterbi 粗轨
    delta_coarse = _stage1_coarse_viterbi_track(
        freqs=freqs,
        times_center=t_coarse_center,
        psd_raw=psd_raw,
        log_base=log_base,
        rois=rois,
        cfg=cfg,
    )

    # Stage 2: 全局自动搜集全部 valid==1 单峰，执行全局刻度对齐精追踪
    single_indices = _select_all_valid_single_peaks(peaks, cfg)
    nn_gaps = compute_nearest_neighbor_gaps(peaks)

    if len(single_indices) >= cfg.min_single_peaks_for_align:
        t_fine, delta_fine, n_f, offsets_hz = _stage2_global_single_peak_align(
            iq_data=iq_data,
            fs=fs,
            rf_center_freq=rf_center_freq,
            f_mid=f_mid,
            peaks=peaks,
            single_indices=single_indices,
            nn_gaps=nn_gaps,
            t_init=t_coarse_center,
            delta_init=delta_coarse,
            cfg=cfg,
        )
        df_hz = delta_fine * f_mid
        return FieldTrackResult(
            mode="global_single_align",
            ref_indices=single_indices,
            t_coarse=t_coarse_center,
            delta_coarse=delta_coarse,
            t_fine=t_fine,
            delta_fine=delta_fine,
            n_ref_fine=n_f,
            f_ref_mid=f_mid,
            drift_rms_hz=float(np.std(df_hz)),
            drift_ptp_hz=float(np.ptp(df_hz)),
            aligned_offsets_hz=offsets_hz,
        )

    # 极端无单峰兜底：回退到宽峰 ROI 互相关 + Viterbi
    rois_fb = rois[: cfg.max_rois_fallback]
    t_fine, delta_fine, n_f = _stage2_roi_xcorr_fallback(
        iq_data=iq_data,
        fs=fs,
        rf_center_freq=rf_center_freq,
        f_mid=f_mid,
        rois_fine=rois_fb,
        t_init=t_coarse_center,
        delta_init=delta_coarse,
        cfg=cfg,
    )
    ref_indices = sorted({idx for r in rois_fb for idx in r["indices"]})
    df_hz = delta_fine * f_mid
    return FieldTrackResult(
        mode="viterbi_roi_fallback",
        ref_indices=ref_indices,
        t_coarse=t_coarse_center,
        delta_coarse=delta_coarse,
        t_fine=t_fine,
        delta_fine=delta_fine,
        n_ref_fine=n_f,
        f_ref_mid=f_mid,
        drift_rms_hz=float(np.std(df_hz)),
        drift_ptp_hz=float(np.ptp(df_hz)),
    )
