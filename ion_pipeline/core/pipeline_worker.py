#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 4c - 单次注入端到端流水线（Step 0 加载 -> Step 1 CNN -> Step 2 重构 -> Step 3 衰变分析 -> 原子 CSV）
"""

import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from core.baseline import estimate_baseline_brpls
from core.cnn_detector import DEFAULT_DF_HZ, IonCNNDetector
from core.decay_analyzer import DecayAnalyzerConfig, PreprocessingCache, analyze_injection_peaks
from core.io_guard import ParsedInjectionName, StateLedger, write_injection_csv_atomic
from core.reconstruct import Step2DebugConfig, reconstruct_ion_spectrum, save_step2_debug_artifacts


@dataclass
class PipelineParams:
    npz_input_dir: str
    csv_output_dir: str
    brpls_lam: float = 1e8
    brpls_downsample: int = 16
    cwt_k_high: float = 8.0
    cwt_k_low: float = 1.8
    write_empty_csv: bool = False


def process_single_injection(
    parsed: ParsedInjectionName,
    detector: IonCNNDetector,
    cache: PreprocessingCache,
    ledger: StateLedger,
    params: PipelineParams,
    decay_cfg: DecayAnalyzerConfig,
    debug_cfg: Step2DebugConfig,
) -> Tuple[str, int, float]:
    """
    处理单个完整 .npz 注入文件，返回 (状态字符串, 检出离子数, CNN概率)。
    """
    npz_path = os.path.join(params.npz_input_dir, parsed.filename)

    try:
        # Step 0: 一次读入 .npz 全部所需字段，后续全在内存中流转
        with np.load(npz_path) as loader:
            if "psd_arrays" not in loader or "frequencies" not in loader or "times" not in loader:
                raise KeyError("缺少必要字段 'psd_arrays' / 'frequencies' / 'times'")
            psd_arrays = np.asarray(loader["psd_arrays"], dtype=np.float64)
            freqs_raw = np.asarray(loader["frequencies"], dtype=np.float64)
            times_arr = np.asarray(loader["times"], dtype=np.float64)

        if psd_arrays.ndim != 2 or psd_arrays.shape[0] == 0 or psd_arrays.shape[1] == 0:
            raise ValueError(f"psd_arrays 维度异常: {psd_arrays.shape}")

        freqs = freqs_raw[:-1] if len(freqs_raw) == psd_arrays.shape[1] + 1 else freqs_raw
        df_hz = float(abs(freqs[1] - freqs[0])) if len(freqs) >= 2 else DEFAULT_DF_HZ
        avg_psd = np.mean(psd_arrays, axis=0)

        # Step 1: 通用 CNN 离子信号判定
        has_ion, cnn_prob = detector.predict_from_psd(avg_psd, df_hz=df_hz)
        if not has_ion:
            ledger.record(parsed.filename, status="NO_ION_CNN", n_ions=0, cnn_prob=cnn_prob)
            return "NO_ION_CNN", 0, cnn_prob

        # Step 2: 高速 BrPLS 本底估计 + FFT-Ricker 多尺度谱重构
        log_psd = np.log(np.maximum(avg_psd, 1e-30))
        log_baseline = estimate_baseline_brpls(
            log_psd,
            lam=params.brpls_lam,
            downsample_factor=params.brpls_downsample,
        )
        rebuilt_log_psd, pure_signal_log = reconstruct_ion_spectrum(
            log_psd=log_psd,
            log_baseline=log_baseline,
            k_high=params.cwt_k_high,
            k_low=params.cwt_k_low,
        )

        # 按需落盘 Step 2 Debug 中间文件
        save_step2_debug_artifacts(
            debug_cfg=debug_cfg,
            file_stem=parsed.stem,
            freqs=freqs,
            avg_psd=avg_psd,
            log_psd=log_psd,
            log_baseline=log_baseline,
            pure_signal_log=pure_signal_log,
            rebuilt_log_psd=rebuilt_log_psd,
        )

        if np.count_nonzero(pure_signal_log) == 0:
            if params.write_empty_csv:
                write_injection_csv_atomic(params.csv_output_dir, parsed.stem, [])
            ledger.record(parsed.filename, status="NO_PEAK_RECON", n_ions=0, cnn_prob=cnn_prob)
            return "NO_PEAK_RECON", 0, cnn_prob

        # Step 3: 精细离子参数与衰变拟合（懒加载原始 .data）
        peaks = analyze_injection_peaks(
            parsed=parsed,
            freqs=freqs,
            pure_signal_log=pure_signal_log,
            psd_arrays_raw=psd_arrays,
            times_arr=times_arr,
            log_baseline=log_baseline,
            cache=cache,
            cfg=decay_cfg,
        )

        if not peaks:
            if params.write_empty_csv:
                write_injection_csv_atomic(params.csv_output_dir, parsed.stem, [])
            ledger.record(parsed.filename, status="NO_VALID_PEAK", n_ions=0, cnn_prob=cnn_prob)
            return "NO_VALID_PEAK", 0, cnn_prob

        # 原子写入单个注入的 13 列 .csv 到 NAS B
        write_injection_csv_atomic(params.csv_output_dir, parsed.stem, peaks)
        ledger.record(parsed.filename, status="DONE", n_ions=len(peaks), cnn_prob=cnn_prob)
        return "DONE", len(peaks), cnn_prob

    except Exception as exc:
        ledger.record(parsed.filename, status="ERROR", n_ions=0, cnn_prob=0.0, note=str(exc))
        return f"ERROR: {exc}", 0, 0.0
