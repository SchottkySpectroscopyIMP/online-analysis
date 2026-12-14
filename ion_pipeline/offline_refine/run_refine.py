#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
offline_refine/run_refine.py
第一阶段（单次注入内磁场去晃动）全量离线批处理入口。

特点：
1. 与在线流水线严格解耦：只读消费在线产出的单注入 .csv、对应 .npz 与原始 .data；
2. 按 .data 文件序号 (seq_curr) 分组调度并共享 PreprocessingCache，跑完即释放旧句柄；
3. 原子写入精修 .csv（保留全部原始列 + 追加 14 列精修与残余慢漂质量指标）；
4. 自动生成全局汇总 _refine_summary.csv 与异常跳变清单 _anomalous_peaks.csv，支持断点续跑。

用法示例（在 ion_pipeline 根目录下运行）：
  # 小区间试跑（例如 seq 2108 ~ 2110）
  python -m offline_refine.run_refine \
      --csv-dir /path/to/online_csv \
      --npz-dir /path/to/test_npz \
      --data-dir /path/to/raw_data \
      --out-dir /path/to/csv_refined \
      --seq-range 2108 2110 \
      --workers 2

  # 全量批处理（开启 --fast 可跳过修正前解调对比，提速约一倍）
  python -m offline_refine.run_refine \
      --csv-dir /path/to/online_csv \
      --npz-dir /path/to/test_npz \
      --data-dir /path/to/raw_data \
      --out-dir /path/to/csv_refined \
      --workers 4 --fast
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
]

SUMMARY_COLUMNS = [
    "csv_file",
    "npz_file",
    "seq_curr",
    "seq_next",
    "n_peaks",
    "n_single_valid",
    "n_ref",
    "n_anomalous",
    "drift_rms_hz",
    "drift_ptp_hz",
    "track_mode",
    "elapsed_s",
    "status",
    "error",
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
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, target_path)


def _append_rows_csv(target_path: str, fieldnames: List[str], rows: List[Dict]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
    file_exists = os.path.isfile(target_path) and os.path.getsize(target_path) > 0
    with open(target_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def _infer_prefix(data_dir: str, csv_files: List[str], explicit_prefix: str = "") -> str:
    if explicit_prefix.strip():
        return explicit_prefix.strip()
    for fn in csv_files[:20]:
        m = re.search(r"(PY\d+ch\d+)", fn, flags=re.IGNORECASE)
        if m:
            return m.group(1)
    if os.path.isdir(data_dir):
        for fn in os.listdir(data_dir):
            if fn.endswith(".data"):
                return re.sub(r"_\d+\.data$", "", fn)
    raise ValueError("无法自动推断 .data 文件前缀，请通过 --prefix 手动指定（如 --prefix PY84ch1）")


def _parse_name_compat(name: str, prefix: str):
    try:
        return parse_injection_filename(name, prefix=prefix)
    except TypeError:
        return parse_injection_filename(name)


def _resolve_npz_path(csv_path: str, raw_rows: List[Dict], npz_dir: str) -> Optional[str]:
    """优先从 CSV 的 filename 列匹配 .npz，其次按同名 stem 回退查找。"""
    candidates = []
    if raw_rows and raw_rows[0].get("filename"):
        fn = os.path.basename(raw_rows[0]["filename"].strip())
        if fn:
            candidates.append(fn)
            if not fn.endswith(".npz"):
                candidates.append(fn + ".npz")

    stem = os.path.splitext(os.path.basename(csv_path))[0]
    candidates.extend([stem + ".npz", stem + "_spectrogram.npz"])

    for cand in candidates:
        full = os.path.join(npz_dir, cand)
        if os.path.isfile(full):
            return full
    return None


def _discover_jobs(
    csv_dir: str,
    out_dir: str,
    prefix: str,
    seq_range: Optional[Tuple[int, int]],
    overwrite: bool,
) -> Tuple[Dict[int, List[dict]], int]:
    """扫描待处理单注入 CSV 并按 seq_curr 分组，自动跳过已完成的输出文件。"""
    all_csvs = sorted(
        fn
        for fn in os.listdir(csv_dir)
        if fn.endswith(".csv") and not fn.startswith("_")
    )
    groups: Dict[int, List[dict]] = defaultdict(list)
    skipped = 0

    for fn in all_csvs:
        out_path = os.path.join(out_dir, fn)
        if (not overwrite) and os.path.isfile(out_path):
            skipped += 1
            continue

        # 兼容 .csv 名称解析（parse_injection_filename 期望 .npz 结尾时自动补齐后缀）
        probe_name = fn[:-4] + ".npz"
        parsed = _parse_name_compat(probe_name, prefix)
        if parsed is None:
            probe_name = fn[:-4] + "_spectrogram.npz"
            parsed = _parse_name_compat(probe_name, prefix)
        if parsed is None:
            continue

        if seq_range is not None:
            if not (seq_range[0] <= int(parsed.seq_curr) <= seq_range[1]):
                continue

        trig_sort = int(parsed.trigger_index) if parsed.trigger_index is not None else 999999
        groups[int(parsed.seq_curr)].append(
            {
                "csv_name": fn,
                "csv_path": os.path.join(csv_dir, fn),
                "out_path": out_path,
                "seq_curr": int(parsed.seq_curr),
                "seq_next": int(parsed.seq_next) if parsed.seq_next is not None else int(parsed.seq_curr),
                "trig_sort": trig_sort,
            }
        )

    for seq in groups:
        groups[seq].sort(key=lambda x: (x["seq_next"], x["trig_sort"], x["csv_name"]))

    return groups, skipped


def _process_single_job(
    job: dict,
    npz_dir: str,
    data_dir: str,
    prefix: str,
    cache: PreprocessingCache,
    track_cfg: FieldTrackConfig,
    corr_cfg: PhaseCorrectConfig,
) -> Tuple[Dict, List[Dict]]:
    """执行单次注入的离线磁场去晃动与精修落盘，返回 (summary_row, anomaly_rows)。"""
    t0 = time.perf_counter()
    csv_name = job["csv_name"]
    summary = {
        "csv_file": csv_name,
        "npz_file": "",
        "seq_curr": job["seq_curr"],
        "seq_next": job["seq_next"],
        "n_peaks": 0,
        "n_single_valid": 0,
        "n_ref": 0,
        "n_anomalous": 0,
        "drift_rms_hz": "",
        "drift_ptp_hz": "",
        "track_mode": "",
        "elapsed_s": "",
        "status": "ok",
        "error": "",
    }
    anomalies: List[Dict] = []

    try:
        # 1. 读取在线流水线产出的单注入 CSV
        with open(job["csv_path"], "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            orig_fields = list(reader.fieldnames or [])
            raw_rows = list(reader)

        out_fields = orig_fields + [c for c in EXTRA_COLUMNS if c not in orig_fields]
        if not raw_rows:
            _atomic_write_csv(job["out_path"], out_fields, [])
            summary["status"] = "empty_csv"
            summary["elapsed_s"] = f"{time.perf_counter() - t0:.2f}"
            return summary, anomalies

        npz_path = _resolve_npz_path(job["csv_path"], raw_rows, npz_dir)
        if npz_path is None:
            raise FileNotFoundError(f"在 {npz_dir} 中找不到与 {csv_name} 对应的 .npz 文件")
        npz_name = os.path.basename(npz_path)
        summary["npz_file"] = npz_name

        parsed = _parse_name_compat(npz_name, prefix)
        if parsed is None:
            raise ValueError(f"无法解析 .npz 文件名: {npz_name}")

        # 2. 构造峰列表（直接消费在线 CSV 的几何峰参、valid 和衰变存续时间）
        peaks: List[dict] = []
        for row in raw_rows:
            peaks.append(
                {
                    "peak_pos": float(row["peak_pos"]),
                    "err_pos": float(row.get("err_pos", np.nan) or np.nan),
                    "sigma": float(row["sigma"]),
                    "valid": int(float(row.get("valid", 1) or 1)),
                    "exist_state": int(float(row.get("exist_state", 0) or 0)),
                    "exist_time": float(row.get("exist_time", 0.0) or 0.0),
                    "height_ion": float(row.get("height_ion", 0.0) or 0.0),
                }
            )
        summary["n_peaks"] = len(peaks)

        # 3. 加载 .npz（仅需快速估算 BrPLS 本底供 Stage 1 粗轨互相关使用，跳过 CWT）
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

        # 快速估算各峰在瀑布图中的粗 SNR（供 ROI 排序权重使用）
        base_lin = np.exp(log_base)
        wf_snrs = np.zeros(len(peaks), dtype=np.float64)
        for i, p in enumerate(peaks):
            bi = int(np.clip(np.searchsorted(freqs, p["peak_pos"]), 0, len(freqs) - 1))
            l_i = max(0, bi - 2)
            r_i = min(len(freqs), bi + 3)
            ratio = float(np.max(avg_psd[l_i:r_i] / np.maximum(base_lin[l_i:r_i], 1e-30)) - 1.0)
            wf_snrs[i] = max(ratio, float(p["height_ion"]), 1.0)

        # 4. 读取原始 .data IQ 波形并执行磁场去晃动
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

        refined: List[RefinedPeakResult] = correct_injection_peaks(
            peaks=peaks,
            iq_data=iq_data,
            fs=fs,
            rf_center_freq=rf_center,
            total_time=total_time,
            track_res=track_res,
            cfg=corr_cfg,
            keep_spectra_indices=None,
        )

        # 5. 组装输出行并收集异常跳变事例
        out_rows: List[Dict] = []
        n_single_valid = 0
        n_anom = 0

        for row_orig, r in zip(raw_rows, refined):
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
                }
            )
            out_rows.append(merged)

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
            }
        )
    except Exception as exc:
        summary["status"] = "error"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["elapsed_s"] = f"{time.perf_counter() - t0:.2f}"

    return summary, anomalies


def main():
    parser = argparse.ArgumentParser(description="Batch offline magnetic field de-jittering runner (Stage 1)")
    parser.add_argument("--csv-dir", required=True, help="Directory of online pipeline output .csv files")
    parser.add_argument("--npz-dir", required=True, help="Directory of *_spectrogram.npz files")
    parser.add_argument("--data-dir", required=True, help="Directory of raw .data files")
    parser.add_argument("--out-dir", required=True, help="Output directory for refined .csv and summary tables")
    parser.add_argument("--prefix", default="", help="Optional .data channel prefix (e.g. PY84ch1)")
    parser.add_argument("--seq-range", type=int, nargs=2, default=None, metavar=("START", "END"), help="Inclusive seq_curr range")
    parser.add_argument("--workers", type=int, default=2, help="Number of worker threads per .data group (default: 2)")
    parser.add_argument("--fast", action="store_true", help="Skip raw un-corrected demodulation (~2x faster, snr_gain left blank)")
    parser.add_argument("--overwrite", action="store_true", help="Re-process injections even if output CSV already exists")
    parser.add_argument("--anomaly-rms-hz", type=float, default=10.0, help="Threshold for res_slow_rms_hz anomaly flag (default: 10)")
    parser.add_argument("--anomaly-ptp-hz", type=float, default=35.0, help="Threshold for res_slow_ptp_hz anomaly flag (default: 35)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    all_csvs = [fn for fn in os.listdir(args.csv_dir) if fn.endswith(".csv") and not fn.startswith("_")]
    if not all_csvs:
        print(f"[WARN] 目录 {args.csv_dir} 下未找到任何单注入 .csv 文件。")
        return

    prefix = _infer_prefix(args.data_dir, all_csvs, args.prefix)
    seq_range = tuple(args.seq_range) if args.seq_range is not None else None
    groups, skipped = _discover_jobs(args.csv_dir, args.out_dir, prefix, seq_range, args.overwrite)

    total_jobs = sum(len(v) for v in groups.values())
    print(
        f"[INFO] Prefix={prefix} | Found {total_jobs} pending injections across {len(groups)} .data files "
        f"(skipped {skipped} already done) | workers={args.workers} | fast={args.fast}"
    )
    if total_jobs == 0:
        print("[DONE] 无需处理的新任务。")
        return

    summary_csv = os.path.join(args.out_dir, "_refine_summary.csv")
    anomaly_csv = os.path.join(args.out_dir, "_anomalous_peaks.csv")

    track_cfg = FieldTrackConfig()
    corr_cfg = PhaseCorrectConfig(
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
        sorted_seqs = sorted(groups.keys())
        for seq_curr in sorted_seqs:
            seq_jobs = groups[seq_curr]
            seq_summaries: List[Dict] = []
            seq_anomalies: List[Dict] = []

            if args.workers <= 1 or len(seq_jobs) == 1:
                for job in seq_jobs:
                    s_row, a_rows = _process_single_job(
                        job, args.npz_dir, args.data_dir, prefix, cache, track_cfg, corr_cfg
                    )
                    seq_summaries.append(s_row)
                    seq_anomalies.extend(a_rows)
                    done_cnt += 1
                    if s_row["status"] == "ok":
                        ok_cnt += 1
                    elif s_row["status"] == "error":
                        err_cnt += 1
                    anom_total += len(a_rows)
                    print(
                        f"[{done_cnt:4d}/{total_jobs}] seq={seq_curr} | {s_row['csv_file']} | "
                        f"{s_row['status']} | mode={s_row['track_mode']} | "
                        f"peaks={s_row['n_peaks']} ref={s_row['n_ref']} anom={s_row['n_anomalous']} | "
                        f"drift={s_row['drift_rms_hz']}Hz | {s_row['elapsed_s']}s"
                        + (f" | {s_row['error']}" if s_row["error"] else "")
                    )
            else:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    fut_map = {
                        pool.submit(
                            _process_single_job,
                            job,
                            args.npz_dir,
                            args.data_dir,
                            prefix,
                            cache,
                            track_cfg,
                            corr_cfg,
                        ): job
                        for job in seq_jobs
                    }
                    for fut in as_completed(fut_map):
                        s_row, a_rows = fut.result()
                        seq_summaries.append(s_row)
                        seq_anomalies.extend(a_rows)
                        done_cnt += 1
                        if s_row["status"] == "ok":
                            ok_cnt += 1
                        elif s_row["status"] == "error":
                            err_cnt += 1
                        anom_total += len(a_rows)
                        print(
                            f"[{done_cnt:4d}/{total_jobs}] seq={seq_curr} | {s_row['csv_file']} | "
                            f"{s_row['status']} | mode={s_row['track_mode']} | "
                            f"peaks={s_row['n_peaks']} ref={s_row['n_ref']} anom={s_row['n_anomalous']} | "
                            f"drift={s_row['drift_rms_hz']}Hz | {s_row['elapsed_s']}s"
                            + (f" | {s_row['error']}" if s_row["error"] else "")
                        )

            # 按 .data 批次落盘汇总表并立刻释放已跑完的 .data 文件句柄
            _append_rows_csv(summary_csv, SUMMARY_COLUMNS, seq_summaries)
            _append_rows_csv(anomaly_csv, ANOMALY_COLUMNS, seq_anomalies)
            cache.prune_below(seq_curr + 1)

    except KeyboardInterrupt:
        print("\n[WARN] 收到中断信号，已完成批次已安全落盘，下次运行将自动断点续跑。")
    finally:
        cache.close_all()

    elapsed_all = time.perf_counter() - t_all
    print(
        f"\n[DONE] 批处理结束: 总计 {done_cnt}/{total_jobs} | 成功 {ok_cnt} | 失败 {err_cnt} | "
        f"检出异常漂移单峰 {anom_total} 个 | 总耗时 {elapsed_all:.1f} s"
    )
    print(f"  -> 注入汇总表: {os.path.abspath(summary_csv)}")
    print(f"  -> 异常峰清单: {os.path.abspath(anomaly_csv)}")


if __name__ == "__main__":
    main()
