#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
offline_refine/run_refine.py
第一阶段（单次注入内磁场去晃动）离线批处理入口，支持两种模式：

模式 A（全域批处理，不传 --cust-csv-path）：
  扫描 --csv-dir 下所有单注入 CSV，按 .data 序号分组精修并落盘。

模式 B（自定义筛选/认核 CSV 精修，传入 --cust-csv-path）：
  1. 解析自定义大 CSV（兼容 run_pipeline 合并表或 ion_monitor.py 认核后的扩展表）；
  2. 对涉及的每次注入，自动从 --csv-dir 读取完整峰列表追踪高精度共模磁场 dB/B(t)；
  3. 仅对自定义 CSV 中指定的目标峰做相位反补偿、精修拟合与局部 STFT 导出；
  4. 输出到 --out-dir：
     - <custom_stem>_refined.csv（按原行序保留所有自定义列 + 精修列 + stft_npz_file）
     - <injection_stem>.csv（各注入独立精修表）
     - stft_npz/<injection_stem>_p<idx>.npz（目标峰去晃动 STFT 谱，键名兼容主流水线）

用法示例：
  python -m offline_refine.run_refine \
      --cust-csv-path /path/to/selected_or_pid.csv \
      --csv-dir /path/to/all_online_csv \
      --npz-dir /path/to/all_npz \
      --data-dir /path/to/raw_data \
      --out-dir /path/to/cust_refined_out \
      --workers 2
"""

import argparse
import csv
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.baseline import estimate_baseline_brpls
from core.decay_analyzer import PreprocessingCache
from core.io_guard import parse_injection_filename
from offline_refine.field_tracker import (
    FieldTrackConfig,
    load_injection_iq,
    track_injection_field_drift,
)
from offline_refine.phase_corrector import (
    PhaseCorrectConfig,
    RefinedPeakResult,
    correct_injection_peaks,
)

EXTRA_COLUMNS = [
    "peak_pos_corr",
    "err_pos_corr",
    "sigma_corr",
    "df_corr_hz",
    "snr_gain",
    "is_ref",
    "is_multion",
    "n_sub_peaks",
    "res_slow_rms_hz",
    "res_slow_ptp_hz",
    "is_anomalous_drift",
    "drift_rms_hz",
    "drift_ptp_hz",
    "track_mode",
    "stft_npz_file",
    "filter_mode",
    "filter_bands_hz",
    "cm_noise_ratio",
]

SUMMARY_COLUMNS = [
    "csv_file",
    "npz_file",
    "seq_curr",
    "seq_next",
    "n_peaks",
    "n_target_peaks",
    "n_single_valid",
    "n_ref",
    "n_anomalous",
    "drift_rms_hz",
    "drift_ptp_hz",
    "track_mode",
    "elapsed_s",
    "status",
    "error",
    "filter_mode",
    "filter_bands_hz",
    "cm_noise_ratio",
]

ANOMALY_COLUMNS = [
    "filename",
    "seq_curr",
    "peak_idx",
    "peak_pos",
    "peak_pos_corr",
    "df_corr_hz",
    "sigma",
    "sigma_corr",
    "exist_state",
    "exist_time",
    "height_ion",
    "res_slow_rms_hz",
    "res_slow_ptp_hz",
    "drift_rms_hz",
    "n_peaks_in_shot",
]


def _fmt_float(val: float, ndigits: int = 4) -> str:
    if val is None or not np.isfinite(val):
        return ""
    return f"{float(val):.{ndigits}f}"


def _atomic_write_csv(target_path: str, fieldnames: List[str], rows: List[Dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
    tmp_path = target_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, target_path)


def _append_rows_csv(target_path: str, fieldnames: List[str], rows: List[Dict]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
    file_exists = os.path.isfile(target_path) and os.path.getsize(target_path) > 0
    with open(target_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def _infer_prefix(data_dir: str, sample_names: List[str], explicit_prefix: str = "") -> str:
    if explicit_prefix.strip():
        return explicit_prefix.strip()
    for fn in sample_names[:30]:
        m = re.search(r"(PY\d+ch\d+)", fn, flags=re.IGNORECASE)
        if m:
            return m.group(1)
    if os.path.isdir(data_dir):
        for fn in os.listdir(data_dir):
            if fn.endswith(".data"):
                return re.sub(r"_\d+\.data$", "", fn)
    raise ValueError("无法自动推断 .data 文件前缀，请通过 --prefix 手动指定（如 --prefix PY84ch1）")


def _parse_name_compat(name: str, prefix: str):
    base = os.path.basename(name.strip())
    stem = os.path.splitext(base)[0]
    probes = [base]
    if not base.endswith(".npz"):
        probes.extend([stem + ".npz", stem + "_spectrogram.npz"])
    for p in probes:
        try:
            res = parse_injection_filename(p, prefix=prefix)
        except TypeError:
            res = parse_injection_filename(p)
        if res is not None:
            return res
    return None


def _resolve_npz_path(hint_name: str, raw_rows: List[Dict], npz_dir: str) -> Optional[str]:
    candidates = []
    if raw_rows and raw_rows[0].get("filename"):
        fn = os.path.basename(raw_rows[0]["filename"].strip())
        if fn:
            candidates.append(fn)
            if not fn.endswith(".npz"):
                candidates.append(fn + ".npz")

    base = os.path.basename(hint_name.strip())
    stem = os.path.splitext(base)[0]
    candidates.extend([base, stem + ".npz", stem + "_spectrogram.npz"])

    for cand in candidates:
        if not cand:
            continue
        full = os.path.join(npz_dir, cand)
        if os.path.isfile(full):
            return full
    return None


def _resolve_full_csv_path(filename_val: str, csv_dir: str) -> Optional[str]:
    if not csv_dir or not os.path.isdir(csv_dir):
        return None
    base = os.path.basename(filename_val.strip())
    stem = os.path.splitext(base)[0]
    stem_no_spec = re.sub(r"_spectrogram$", "", stem)
    for cand in (
        stem + ".csv",
        stem_no_spec + ".csv",
        stem_no_spec + "_spectrogram.csv",
    ):
        full = os.path.join(csv_dir, cand)
        if os.path.isfile(full):
            return full
    return None


def _rows_to_peaks(rows: List[Dict]) -> List[dict]:
    peaks: List[dict] = []
    for row in rows:
        peaks.append(
            {
                "peak_pos": float(row["peak_pos"]),
                "err_pos": float(row.get("err_pos", np.nan) or np.nan),
                "sigma": float(row.get("sigma", 85.0) or 85.0),
                "valid": int(float(row.get("valid", 1) or 1)),
                "exist_state": int(float(row.get("exist_state", 0) or 0)),
                "exist_time": float(row.get("exist_time", 0.0) or 0.0),
                "height_ion": float(row.get("height_ion", 0.0) or 0.0),
            }
        )
    return peaks


def _match_custom_rows_to_full_peaks(
    cust_rows: List[Dict],
    full_peaks: List[dict],
    tol_hz: float = 15.0,
) -> Tuple[List[dict], List[int]]:
    """
    将自定义 CSV 中的目标峰按 peak_pos 精准匹配回该次注入的完整峰列表，
    返回 (可能追加了未匹配峰后的 full_peaks, 与 cust_rows 一一对应的 peak_idx 列表)。
    """
    peaks_ext = list(full_peaks)
    matched_indices: List[int] = []
    full_pos = np.array([p["peak_pos"] for p in peaks_ext], dtype=np.float64) if peaks_ext else np.array([])

    for row in cust_rows:
        f_target = float(row["peak_pos"])
        idx = -1
        if len(full_pos) > 0:
            diffs = np.abs(full_pos - f_target)
            best_i = int(np.argmin(diffs))
            if float(diffs[best_i]) <= tol_hz:
                idx = best_i
        if idx < 0:
            # 兜底：若该峰不在完整 CSV 中，追加到末尾确保不丢失
            idx = len(peaks_ext)
            peaks_ext.append(_rows_to_peaks([row])[0])
            full_pos = np.append(full_pos, f_target)
        matched_indices.append(idx)

    return peaks_ext, matched_indices


def _save_peak_stft_npz(
    stft_root_dir: str,
    seq_curr: int,
    inj_stem: str,
    r: RefinedPeakResult,
    track_res,
) -> str:
    """将单个目标峰的去晃动高分辨 STFT 与相干谱按 seq_curr 分子目录保存（返回相对 out_dir 路径）。"""
    seq_subdir = f"{int(seq_curr):04d}"
    target_dir = os.path.join(stft_root_dir, seq_subdir)
    os.makedirs(target_dir, exist_ok=True)

    fname = f"{inj_stem}_p{r.index:02d}.npz"
    out_path = os.path.join(target_dir, fname)

    payload = {
        "frequencies": (r.orig_pos + r.stft_f_hz).astype(np.float64),
        "times": r.stft_t.astype(np.float64),
        "psd_arrays": r.stft_corr_psd.T.astype(np.float32),
        "coh_frequencies": (r.orig_pos + r.f_rel_hz).astype(np.float64),
        "coh_psd_corr": r.psd_corr_coh.astype(np.float32),
        "drift_times": track_res.t_fine.astype(np.float64),
        "drift_delta": track_res.delta_fine.astype(np.float64),
        "peak_pos_orig": np.float64(r.orig_pos),
        "peak_pos_corr": np.float64(r.corr_pos),
        "sigma_orig": np.float64(r.orig_sigma),
        "sigma_corr": np.float64(r.corr_sigma),
        "err_pos_corr": np.float64(r.corr_err_pos),
        "res_slow_rms_hz": np.float64(r.res_slow_rms_hz),
        "is_anomalous_drift": np.int8(1 if r.is_anomalous_drift else 0),
        "filter_mode": np.asarray(str(getattr(track_res, "filter_mode", ""))),
        "filter_bands_hz": np.asarray(str(getattr(track_res, "filter_bands_hz", ""))),
        "cm_noise_ratio": np.float64(getattr(track_res, "cm_noise_ratio", np.nan)),
    }
    if r.stft_raw_psd is not None:
        payload["psd_arrays_raw"] = r.stft_raw_psd.T.astype(np.float32)
    if r.psd_raw_coh is not None:
        payload["coh_psd_raw"] = r.psd_raw_coh.astype(np.float32)

    tmp_path = out_path + ".tmp.npz"
    np.savez_compressed(tmp_path, **payload)
    os.replace(tmp_path, out_path)
    # 统一用 POSIX 斜杠记录相对路径，Windows/Linux 下 os.path.join(out_dir, rel) 均可直接读取
    return f"stft_npz/{seq_subdir}/{fname}"


def _discover_folder_jobs(
    csv_dir: str,
    out_dir: str,
    prefix: str,
    seq_range: Optional[Tuple[int, int]],
    overwrite: bool,
) -> Tuple[Dict[int, List[dict]], int]:
    all_csvs = sorted(fn for fn in os.listdir(csv_dir) if fn.endswith(".csv") and not fn.startswith("_"))
    groups: Dict[int, List[dict]] = defaultdict(list)
    skipped = 0

    for fn in all_csvs:
        out_path = os.path.join(out_dir, fn)
        if (not overwrite) and os.path.isfile(out_path):
            skipped += 1
            continue

        parsed = _parse_name_compat(fn, prefix)
        if parsed is None:
            continue
        if seq_range is not None and not (seq_range[0] <= int(parsed.seq_curr) <= seq_range[1]):
            continue

        trig_sort = int(parsed.trigger_index) if parsed.trigger_index is not None else 999999
        groups[int(parsed.seq_curr)].append(
            {
                "mode": "folder",
                "csv_name": fn,
                "csv_path": os.path.join(csv_dir, fn),
                "out_path": out_path,
                "inj_stem": os.path.splitext(fn)[0],
                "seq_curr": int(parsed.seq_curr),
                "seq_next": int(parsed.seq_next) if parsed.seq_next is not None else int(parsed.seq_curr),
                "trig_sort": trig_sort,
                "cust_rows": None,
                "cust_row_order": None,
                "cust_fields": None,
            }
        )

    for seq in groups:
        groups[seq].sort(key=lambda x: (x["seq_next"], x["trig_sort"], x["csv_name"]))
    return groups, skipped


def _discover_custom_csv_jobs(
    cust_csv_path: str,
    csv_dir: str,
    out_dir: str,
    prefix: str,
    seq_range: Optional[Tuple[int, int]],
    overwrite: bool,
) -> Tuple[Dict[int, List[dict]], List[str], List[Tuple[int, Dict]], int]:
    """
    读取自定义大 CSV，按注入 filename 分组构建批处理任务。
    返回: (seq_groups, cust_fields, already_done_ordered_rows, skipped_injections)
    """
    with open(cust_csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cust_fields = list(reader.fieldnames or [])
        all_rows = list(reader)

    if "filename" not in cust_fields or "peak_pos" not in cust_fields:
        raise ValueError(f"自定义 CSV 必须包含 'filename' 和 'peak_pos' 列，当前列为: {cust_fields}")

    by_inj: Dict[str, List[Tuple[int, Dict]]] = defaultdict(list)
    for row_i, row in enumerate(all_rows):
        fn_raw = (row.get("filename") or "").strip()
        if not fn_raw:
            continue
        key = os.path.basename(fn_raw)
        by_inj[key].append((row_i, row))

    groups: Dict[int, List[dict]] = defaultdict(list)
    already_done_rows: List[Tuple[int, Dict]] = []
    skipped = 0

    for key, indexed_rows in by_inj.items():
        parsed = _parse_name_compat(key, prefix)
        if parsed is None:
            print(f"[WARN] 跳过无法解析文件名的注入: {key}")
            continue
        if seq_range is not None and not (seq_range[0] <= int(parsed.seq_curr) <= seq_range[1]):
            continue

        inj_stem = os.path.splitext(key)[0]
        out_csv_name = inj_stem + ".csv"
        out_path = os.path.join(out_dir, out_csv_name)

        # 断点续跑：若该注入输出已存在，则回读已精修行以汇总最终合并大表
        if (not overwrite) and os.path.isfile(out_path):
            skipped += 1
            try:
                with open(out_path, "r", encoding="utf-8-sig") as rf:
                    done_rows = list(csv.DictReader(rf))
                if len(done_rows) == len(indexed_rows):
                    for (orig_i, _), drow in zip(indexed_rows, done_rows):
                        already_done_rows.append((orig_i, drow))
                    continue
            except Exception:
                pass

        full_csv_path = _resolve_full_csv_path(key, csv_dir)
        trig_sort = int(parsed.trigger_index) if parsed.trigger_index is not None else 999999
        groups[int(parsed.seq_curr)].append(
            {
                "mode": "custom",
                "csv_name": out_csv_name,
                "csv_path": full_csv_path,
                "out_path": out_path,
                "inj_stem": inj_stem,
                "filename_key": key,
                "seq_curr": int(parsed.seq_curr),
                "seq_next": int(parsed.seq_next) if parsed.seq_next is not None else int(parsed.seq_curr),
                "trig_sort": trig_sort,
                "cust_rows": [r for _, r in indexed_rows],
                "cust_row_order": [i for i, _ in indexed_rows],
                "cust_fields": cust_fields,
            }
        )

    for seq in groups:
        groups[seq].sort(key=lambda x: (x["seq_next"], x["trig_sort"], x["csv_name"]))
    return groups, cust_fields, already_done_rows, skipped


def _process_single_job(
    job: dict,
    npz_dir: str,
    data_dir: str,
    out_dir: str,
    prefix: str,
    cache: PreprocessingCache,
    track_cfg: FieldTrackConfig,
    corr_cfg: PhaseCorrectConfig,
    save_stft: bool,
    stft_valid_only: bool = False,
) -> Tuple[Dict, List[Dict], List[Tuple[int, Dict]]]:
    """执行单次注入精修，返回 (summary_row, anomaly_rows, ordered_output_rows)。"""
    t0 = time.perf_counter()
    is_custom = job["mode"] == "custom"
    csv_name = job["csv_name"]
    summary = {
        "csv_file": csv_name,
        "npz_file": "",
        "seq_curr": job["seq_curr"],
        "seq_next": job["seq_next"],
        "n_peaks": 0,
        "n_target_peaks": 0,
        "n_single_valid": 0,
        "n_ref": 0,
        "n_anomalous": 0,
        "drift_rms_hz": "",
        "drift_ptp_hz": "",
        "track_mode": "",
        "elapsed_s": "",
        "status": "ok",
        "error": "",
        "filter_mode": "",
        "filter_bands_hz": "",
        "cm_noise_ratio": "",
    }
    anomalies: List[Dict] = []
    ordered_out_rows: List[Tuple[int, Dict]] = []

    try:
        # 1. 加载完整峰列表（用于精准追踪共模磁场 dB/B(t) 与邻峰保护）与目标行列表
        if is_custom:
            target_rows = job["cust_rows"]
            target_orders = job["cust_row_order"]
            orig_fields = list(job["cust_fields"])

            if job["csv_path"] and os.path.isfile(job["csv_path"]):
                with open(job["csv_path"], "r", encoding="utf-8-sig") as f:
                    full_rows = list(csv.DictReader(f))
                full_peaks = _rows_to_peaks(full_rows)
            else:
                full_rows = target_rows
                full_peaks = _rows_to_peaks(target_rows)

            peaks, row_to_peak_idx = _match_custom_rows_to_full_peaks(target_rows, full_peaks)
            unique_target_indices = sorted(set(row_to_peak_idx))
            hint_name = job["filename_key"]
        else:
            with open(job["csv_path"], "r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                orig_fields = list(reader.fieldnames or [])
                target_rows = list(reader)
            target_orders = list(range(len(target_rows)))
            peaks = _rows_to_peaks(target_rows)
            row_to_peak_idx = list(range(len(peaks)))
            unique_target_indices = None
            hint_name = job["csv_path"]

        out_fields = orig_fields + [c for c in EXTRA_COLUMNS if c not in orig_fields]
        if not target_rows:
            _atomic_write_csv(job["out_path"], out_fields, [])
            summary["status"] = "empty_csv"
            summary["elapsed_s"] = f"{time.perf_counter() - t0:.2f}"
            return summary, anomalies, ordered_out_rows

        npz_path = _resolve_npz_path(hint_name, target_rows, npz_dir)
        if npz_path is None:
            raise FileNotFoundError(f"在 {npz_dir} 中找不到与 {csv_name} 对应的 .npz 文件")
        npz_name = os.path.basename(npz_path)
        summary["npz_file"] = npz_name
        summary["n_peaks"] = len(peaks)
        summary["n_target_peaks"] = len(unique_target_indices) if unique_target_indices is not None else len(peaks)

        parsed = _parse_name_compat(npz_name, prefix)
        if parsed is None:
            raise ValueError(f"无法解析 .npz 文件名: {npz_name}")

        # 2. 加载 .npz 并估算 BrPLS 本底供 Stage 1 粗轨互相关使用
        with np.load(npz_path) as data:
            freqs = np.asarray(data["frequencies"], dtype=np.float64)
            times = np.asarray(data["times"], dtype=np.float64)
            psd_raw = np.asarray(data["psd_arrays"], dtype=np.float64)

        if len(freqs) == psd_raw.shape[1] + 1:
            freqs = freqs[:-1]
        if len(times) == psd_raw.shape[0] + 1:
            times = times[:-1]

        times_rel = times - times[0]
        avg_psd = np.mean(psd_raw, axis=0).astype(np.float64)
        log_psd = np.log(np.maximum(avg_psd, 1e-30))
        log_base = estimate_baseline_brpls(log_psd, lam=1.0e8, downsample_factor=16)

        base_lin = np.exp(log_base)
        wf_snrs = np.zeros(len(peaks), dtype=np.float64)
        for i, p in enumerate(peaks):
            bi = int(np.clip(np.searchsorted(freqs, p["peak_pos"]), 0, len(freqs) - 1))
            l_i = max(0, bi - 2)
            r_i = min(len(freqs), bi + 3)
            ratio = float(np.max(avg_psd[l_i:r_i] / np.maximum(base_lin[l_i:r_i], 1e-30)) - 1.0)
            wf_snrs[i] = max(ratio, float(p["height_ion"]), 1.0)

        # 3. 读取原始 .data IQ 波形，用全量峰追踪共模磁场
        iq_data, fs, rf_center = load_injection_iq(parsed, cache, data_dir, prefix)
        total_time = len(iq_data) / fs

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

        # 4. 对目标峰施加相位反补偿（--stft-valid-only 在此直接过滤 valid==0，省去无效解调与 STFT 计算）
        if save_stft:
            base_keep = unique_target_indices if unique_target_indices is not None else list(range(len(peaks)))
            keep_idx = [i for i in base_keep if int(peaks[i].get("valid", 1)) == 1] if stft_valid_only else base_keep
        else:
            keep_idx = None

        refined: List[RefinedPeakResult] = correct_injection_peaks(
            peaks=peaks,
            iq_data=iq_data,
            fs=fs,
            rf_center_freq=rf_center,
            total_time=total_time,
            track_res=track_res,
            cfg=corr_cfg,
            keep_spectra_indices=keep_idx,
            target_indices=unique_target_indices,
        )
        res_by_idx = {r.index: r for r in refined}

        # 5. 按 seq_curr 分子目录保存 STFT .npz
        stft_rel_map: Dict[int, str] = {}
        if save_stft:
            stft_dir = os.path.join(out_dir, "stft_npz")
            for idx_k, r in res_by_idx.items():
                if r.stft_corr_psd is not None and r.stft_f_hz is not None and r.stft_t is not None:
                    stft_rel_map[idx_k] = _save_peak_stft_npz(
                        stft_dir, job["seq_curr"], job["inj_stem"], r, track_res
                    )

        # 6. 组装输出行并收集异常跳变事例
        out_rows: List[Dict] = []
        n_single_valid = 0
        n_anom = 0

        for row_orig, orig_order, p_idx in zip(target_rows, target_orders, row_to_peak_idx):
            r = res_by_idx[p_idx]
            if (not r.is_multion) and (r.valid == 1):
                n_single_valid += 1
            if r.is_anomalous_drift:
                n_anom += 1
                anomalies.append(
                    {
                        "filename": npz_name,
                        "seq_curr": job["seq_curr"],
                        "peak_idx": r.index,
                        "peak_pos": _fmt_float(r.orig_pos, 3),
                        "peak_pos_corr": _fmt_float(r.corr_pos, 3),
                        "df_corr_hz": _fmt_float(r.corr_pos - r.orig_pos, 3),
                        "sigma": _fmt_float(r.orig_sigma, 2),
                        "sigma_corr": _fmt_float(r.corr_sigma, 2),
                        "exist_state": r.exist_state,
                        "exist_time": _fmt_float(r.exist_time, 6),
                        "height_ion": row_orig.get("height_ion", ""),
                        "res_slow_rms_hz": _fmt_float(r.res_slow_rms_hz, 2),
                        "res_slow_ptp_hz": _fmt_float(r.res_slow_ptp_hz, 2),
                        "drift_rms_hz": _fmt_float(track_res.drift_rms_hz, 2),
                        "n_peaks_in_shot": len(peaks),
                    }
                )

            merged = dict(row_orig)
            merged.update(
                {
                    "peak_pos_corr": _fmt_float(r.corr_pos, 4),
                    "err_pos_corr": _fmt_float(r.corr_err_pos, 4),
                    "sigma_corr": _fmt_float(r.corr_sigma, 3),
                    "df_corr_hz": _fmt_float(r.corr_pos - r.orig_pos, 3),
                    "snr_gain": _fmt_float(r.snr_gain, 2),
                    "is_ref": 1 if r.is_ref else 0,
                    "is_multion": 1 if r.is_multion else 0,
                    "n_sub_peaks": len(r.sub_peaks_hz),
                    "res_slow_rms_hz": _fmt_float(r.res_slow_rms_hz, 2),
                    "res_slow_ptp_hz": _fmt_float(r.res_slow_ptp_hz, 2),
                    "is_anomalous_drift": 1 if r.is_anomalous_drift else 0,
                    "drift_rms_hz": _fmt_float(track_res.drift_rms_hz, 2),
                    "drift_ptp_hz": _fmt_float(track_res.drift_ptp_hz, 2),
                    "track_mode": track_res.mode,
                    "stft_npz_file": stft_rel_map.get(p_idx, ""),
                    "filter_mode": getattr(track_res, "filter_mode", ""),
                    "filter_bands_hz": getattr(track_res, "filter_bands_hz", ""),
                    "cm_noise_ratio": _fmt_float(getattr(track_res, "cm_noise_ratio", np.nan), 4),
                }
            )
            out_rows.append(merged)
            ordered_out_rows.append((orig_order, merged))

        _atomic_write_csv(job["out_path"], out_fields, out_rows)

        summary.update(
            {
                "n_single_valid": n_single_valid,
                "n_ref": len(track_res.ref_indices),
                "n_anomalous": n_anom,
                "drift_rms_hz": _fmt_float(track_res.drift_rms_hz, 2),
                "drift_ptp_hz": _fmt_float(track_res.drift_ptp_hz, 2),
                "track_mode": track_res.mode,
                "elapsed_s": f"{time.perf_counter() - t0:.2f}",
                "status": "ok",
                "filter_mode": getattr(track_res, "filter_mode", ""),
                "filter_bands_hz": getattr(track_res, "filter_bands_hz", ""),
                "cm_noise_ratio": _fmt_float(getattr(track_res, "cm_noise_ratio", np.nan), 4),
            }
        )
    except Exception as exc:
        summary["status"] = "error"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["elapsed_s"] = f"{time.perf_counter() - t0:.2f}"

    return summary, anomalies, ordered_out_rows


def main():
    parser = argparse.ArgumentParser(description="Batch offline magnetic field de-jittering runner (Stage 1)")
    parser.add_argument("--cust-csv-path", default="", help="Optional custom merged/filtered CSV (e.g. from ion_monitor.py)")
    parser.add_argument("--csv-dir", default="", help="Directory of all online pipeline single-injection .csv files")
    parser.add_argument("--npz-dir", required=True, help="Directory of *_spectrogram.npz files")
    parser.add_argument("--data-dir", required=True, help="Directory of raw .data files")
    parser.add_argument("--out-dir", required=True, help="Output directory for refined .csv (and STFT .npz)")
    parser.add_argument("--prefix", default="", help="Optional .data channel prefix (e.g. PY84ch1)")
    parser.add_argument("--seq-range", type=int, nargs=2, default=None, metavar=("START", "END"), help="Inclusive seq_curr range")
    parser.add_argument("--workers", type=int, default=2, help="Number of worker threads per .data group (default: 2)")
    parser.add_argument("--fast", action="store_true", help="Skip raw un-corrected demodulation (~2x faster)")
    parser.add_argument("--overwrite", action="store_true", help="Re-process injections even if output CSV already exists")
    parser.add_argument("--save-stft", action="store_true", help="Force saving local STFT .npz (auto-enabled in --cust-csv-path mode)")
    parser.add_argument("--no-stft", action="store_true", help="Disable saving local STFT .npz even in --cust-csv-path mode")
    parser.add_argument("--stft-win-ms", type=float, default=50.0, help="STFT window length in ms when saving STFT .npz (default: 50)")
    parser.add_argument("--stft-zoom-hz", type=float, default=0.0, help="Optional half-span zoom in Hz for saved STFT .npz (0 = auto)")
    parser.add_argument("--anomaly-rms-hz", type=float, default=10.0, help="Threshold for res_slow_rms_hz anomaly flag (default: 10)")
    parser.add_argument("--anomaly-ptp-hz", type=float, default=35.0, help="Threshold for res_slow_ptp_hz anomaly flag (default: 35)")
    parser.add_argument("--stft-valid-only", action="store_true", help="Skip valid==0 peaks when saving local STFT .npz")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    is_custom_mode = bool(args.cust_csv_path.strip())
    if not is_custom_mode and not args.csv_dir.strip():
        parser.error("全域模式必须提供 --csv-dir（或提供 --cust-csv-path 进入自定义筛选模式）。")

    save_stft = (is_custom_mode or args.save_stft) and (not args.no_stft)
    seq_range = tuple(args.seq_range) if args.seq_range is not None else None

    cust_fields: List[str] = []
    merged_cust_rows: List[Tuple[int, Dict]] = []

    if is_custom_mode:
        if not os.path.isfile(args.cust_csv_path):
            raise FileNotFoundError(f"找不到自定义 CSV: {args.cust_csv_path}")
        with open(args.cust_csv_path, "r", encoding="utf-8-sig") as f:
            sample_fns = [r.get("filename", "") for _, r in zip(range(30), csv.DictReader(f))]
        prefix = _infer_prefix(args.data_dir, sample_fns, args.prefix)
        groups, cust_fields, already_done_rows, skipped = _discover_custom_csv_jobs(
            args.cust_csv_path, args.csv_dir, args.out_dir, prefix, seq_range, args.overwrite
        )
        merged_cust_rows.extend(already_done_rows)
    else:
        all_csvs = [fn for fn in os.listdir(args.csv_dir) if fn.endswith(".csv") and not fn.startswith("_")]
        if not all_csvs:
            print(f"[WARN] 目录 {args.csv_dir} 下未找到任何单注入 .csv 文件。")
            return
        prefix = _infer_prefix(args.data_dir, all_csvs, args.prefix)
        groups, skipped = _discover_folder_jobs(args.csv_dir, args.out_dir, prefix, seq_range, args.overwrite)

    total_jobs = sum(len(v) for v in groups.values())
    mode_tag = "CUSTOM-CSV" if is_custom_mode else "FULL-FOLDER"
    print(
        f"[INFO] Mode={mode_tag} | Prefix={prefix} | Pending={total_jobs} injections across {len(groups)} .data files "
    f"(skipped {skipped}) | workers={args.workers} | fast={args.fast} | "
    f"save_stft={save_stft} | stft_valid_only={args.stft_valid_only}"
    )

    summary_csv = os.path.join(args.out_dir, "_refine_summary.csv")
    anomaly_csv = os.path.join(args.out_dir, "_anomalous_peaks.csv")

    track_cfg = FieldTrackConfig()
    corr_cfg = PhaseCorrectConfig(
        stft_win_ms=args.stft_win_ms,
        plot_zoom_hz=args.stft_zoom_hz,
        anomaly_rms_hz=args.anomaly_rms_hz,
        anomaly_ptp_hz=args.anomaly_ptp_hz,
        compute_raw_comparison=not args.fast,
    )
    cache = PreprocessingCache(data_dir=args.data_dir, prefix=prefix, max_size=3)

    done_cnt = 0
    ok_cnt = 0
    err_cnt = 0
    anom_total = 0
    t_all = time.perf_counter()

    try:
        for seq_curr in sorted(groups.keys()):
            seq_jobs = groups[seq_curr]
            seq_summaries: List[Dict] = []
            seq_anomalies: List[Dict] = []

            def _handle_result(s_row, a_rows, o_rows):
                nonlocal done_cnt, ok_cnt, err_cnt, anom_total
                seq_summaries.append(s_row)
                seq_anomalies.extend(a_rows)
                if is_custom_mode:
                    merged_cust_rows.extend(o_rows)
                done_cnt += 1
                if s_row["status"] == "ok":
                    ok_cnt += 1
                elif s_row["status"] == "error":
                    err_cnt += 1
                anom_total += len(a_rows)
                print(
                    f"[{done_cnt:4d}/{total_jobs}] seq={seq_curr} | {s_row['csv_file']} | "
                    f"{s_row['status']} | mode={s_row['track_mode']} | "
                    f"tgt={s_row['n_target_peaks']}/{s_row['n_peaks']} ref={s_row['n_ref']} anom={s_row['n_anomalous']} | "
                    f"drift={s_row['drift_rms_hz']}Hz | bands={s_row.get('filter_bands_hz', '')} | {s_row['elapsed_s']}s "
                    + (f" | {s_row['error']}" if s_row["error"] else "")
                )

            if args.workers <= 1 or len(seq_jobs) == 1:
                for job in seq_jobs:
                    _handle_result(
                        *_process_single_job(
                            job, args.npz_dir, args.data_dir, args.out_dir, prefix, cache, track_cfg, corr_cfg, save_stft
                        )
                    )
            else:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    fut_map = {
                        pool.submit(
                            _process_single_job,
                            job,
                            args.npz_dir,
                            args.data_dir,
                            args.out_dir,
                            prefix,
                            cache,
                            track_cfg,
                            corr_cfg,
                            save_stft,
                        ): job
                        for job in seq_jobs
                    }
                    for fut in as_completed(fut_map):
                        _handle_result(*fut.result())

            _append_rows_csv(summary_csv, SUMMARY_COLUMNS, seq_summaries)
            _append_rows_csv(anomaly_csv, ANOMALY_COLUMNS, seq_anomalies)
            cache.prune_below(seq_curr + 1)

    except KeyboardInterrupt:
        print("\n[WARN] 收到中断信号，已完成批次已安全落盘，下次运行将自动断点续跑。")
    finally:
        cache.close_all()

    # 自定义模式下，按原自定义 CSV 行序输出汇总精修大表
    if is_custom_mode and merged_cust_rows:
        merged_cust_rows.sort(key=lambda x: x[0])
        cust_stem = os.path.splitext(os.path.basename(args.cust_csv_path))[0]
        merged_out_path = os.path.join(args.out_dir, f"{cust_stem}_refined.csv")
        out_fields = cust_fields + [c for c in EXTRA_COLUMNS if c not in cust_fields]
        _atomic_write_csv(merged_out_path, out_fields, [r for _, r in merged_cust_rows])
        print(f"  -> 合并精修总表: {os.path.abspath(merged_out_path)} ({len(merged_cust_rows)} 行)")

    elapsed_all = time.perf_counter() - t_all
    print(
        f"\n[DONE] 批处理结束: 总计 {done_cnt}/{total_jobs} | 成功 {ok_cnt} | 失败 {err_cnt} | "
        f"检出异常漂移单峰 {anom_total} 个 | 总耗时 {elapsed_all:.1f} s"
    )
    print(f"  -> 注入汇总表: {os.path.abspath(summary_csv)}")
    print(f"  -> 异常峰清单: {os.path.abspath(anomaly_csv)}")
    if save_stft:
        print(f"  -> STFT .npz目录: {os.path.abspath(os.path.join(args.out_dir, 'stft_npz'))}")


if __name__ == "__main__":
    main()
