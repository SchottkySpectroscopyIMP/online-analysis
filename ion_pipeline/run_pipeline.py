#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 4d - 双 NAS 并发安全主调度器（支持离线批处理 batch 与在线实验监听 watch）
"""

import argparse
import os
import signal
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

# 限制底层 BLAS/OMP 线程数，防止多线程并行时互相抢核
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import yaml

from core.cnn_detector import IonCNNDetector
from core.decay_analyzer import DecayAnalyzerConfig, PreprocessingCache
from core.io_guard import (
    ParsedInjectionName,
    StateLedger,
    are_raw_data_files_ready,
    is_file_ready,
    parse_injection_filename,
)
from core.pipeline_worker import PipelineParams, process_single_injection
from core.reconstruct import Step2DebugConfig


class GracefulStopper:
    def __init__(self):
        self.stop_requested = False
        signal.signal(signal.SIGINT, self._on_signal)
        signal.signal(signal.SIGTERM, self._on_signal)

    def _on_signal(self, signum, frame):
        if not self.stop_requested:
            print("\n[!] 收到退出信号，将在当前 .data 批次处理完成后安全退出...")
            self.stop_requested = True


def discover_ready_groups(
    npz_dir: str,
    raw_data_dir: str,
    prefix: str,
    ledger: StateLedger,
    npz_stable_sec: float,
    raw_expected_bytes: int,
    raw_stable_sec: float,
    seq_range: Optional[Tuple[int, int]] = None,
) -> Tuple[Dict[int, List[ParsedInjectionName]], int, List[str]]:
    """
    扫描 NAS A 上的完整 .npz 文件，过滤已处理项并校验 .npz 与对应 .data 均已写完就绪，
    返回 (按 seq_curr 分组的任务字典, 未就绪文件数, 未就绪原因样本列表)。
    """
    if not os.path.isdir(npz_dir):
        return {}, 0, [f"npz_input_dir 目录不存在: {npz_dir}"]

    groups: Dict[int, List[ParsedInjectionName]] = defaultdict(list)
    pending_not_ready = 0
    not_ready_reasons: List[str] = []

    for fname in sorted(os.listdir(npz_dir)):
        parsed = parse_injection_filename(fname, prefix=prefix)
        if parsed is None:
            continue

        if seq_range is not None:
            if not (seq_range[0] <= parsed.seq_curr <= seq_range[1]):
                continue

        if ledger.is_processed(parsed.filename):
            continue

        npz_path = os.path.join(npz_dir, parsed.filename)
        if not is_file_ready(npz_path, min_bytes=128, stable_sec=npz_stable_sec):
            pending_not_ready += 1
            if len(not_ready_reasons) < 5:
                not_ready_reasons.append(f"{parsed.filename}: .npz 文件过小或仍在写入")
            continue

        raw_ok, reason = are_raw_data_files_ready(
            raw_data_dir=raw_data_dir,
            prefix=prefix,
            seq_curr=parsed.seq_curr,
            seq_next=parsed.seq_next,
            expected_bytes=raw_expected_bytes,
            stable_sec=raw_stable_sec,
        )
        if not raw_ok:
            pending_not_ready += 1
            if len(not_ready_reasons) < 5:
                not_ready_reasons.append(f"{parsed.filename}: {reason} (目录: {raw_data_dir})")
            continue

        groups[parsed.seq_curr].append(parsed)

    return groups, pending_not_ready, not_ready_reasons


def main():
    parser = argparse.ArgumentParser(description="单离子频谱分析与衰变提取双 NAS 主流水线")
    parser.add_argument("--config", type=str, default="config.yaml", help="配置文件路径")
    parser.add_argument("--mode", choices=["batch", "watch"], default="batch", help="运行模式: batch 或 watch")
    parser.add_argument("--seq-range", type=int, nargs=2, default=None, metavar=("START", "END"),
                        help="可选：仅处理指定 .data 序号区间（如 --seq-range 0 10 用于小范围试跑）")
    parser.add_argument("--debug", action="store_true", help="命令行强制开启 Step 2 Debug 中间文件输出")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths_cfg = cfg["paths"]
    cnn_cfg = cfg["step1_cnn"]
    rec_cfg = cfg["step2_reconstruct"]
    dec_cfg = cfg["step3_decay"]
    run_cfg = cfg["runtime"]
    dbg_cfg = cfg["debug"]

    os.makedirs(paths_cfg["csv_output_dir"], exist_ok=True)

    detector = IonCNNDetector(
        checkpoint_path=paths_cfg["cnn_model_path"],
        threshold=cnn_cfg.get("threshold"),
        device=cnn_cfg.get("device", "cpu"),
        num_threads=1,
    )
    ledger = StateLedger(paths_cfg["state_ledger_path"])
    cache = PreprocessingCache(
        data_dir=paths_cfg["raw_data_dir"],
        prefix=paths_cfg["channel_prefix"],
        max_size=int(run_cfg.get("data_cache_size", 3)),
    )

    params = PipelineParams(
        npz_input_dir=paths_cfg["npz_input_dir"],
        csv_output_dir=paths_cfg["csv_output_dir"],
        brpls_lam=float(rec_cfg.get("brpls_lam", 1e8)),
        brpls_downsample=int(rec_cfg.get("brpls_downsample", 16)),
        cwt_k_high=float(rec_cfg.get("cwt_k_high", 8.0)),
        cwt_k_low=float(rec_cfg.get("cwt_k_low", 1.8)),
        write_empty_csv=bool(dec_cfg.get("write_empty_csv", False)),
    )
    decay_cfg = DecayAnalyzerConfig(
        peak_snr_factor=float(dec_cfg.get("peak_snr_factor", 6.0)),
        freq_delta_thresh=float(dec_cfg.get("freq_delta_thresh", 8000.0)),
        normal_time_window=float(dec_cfg.get("normal_time_window", 0.05)),
        strict_time_window=float(dec_cfg.get("strict_time_window", 0.005)),
        envelope_bw=float(dec_cfg.get("envelope_bw", 1500.0)),
    )
    debug_enabled = bool(args.debug or dbg_cfg.get("enabled", False))
    debug_cfg = Step2DebugConfig(
        enabled=debug_enabled,
        debug_dir=dbg_cfg.get("debug_dir", "./debug_artifacts"),
        save_avg_spec=bool(dbg_cfg.get("save_avg_spec", True)),
        save_baseline=bool(dbg_cfg.get("save_baseline", True)),
        save_reconstruct=bool(dbg_cfg.get("save_reconstruct", True)),
    )

    max_workers = max(1, int(run_cfg.get("max_workers", 4)))
    seq_range = (args.seq_range[0], args.seq_range[1]) if args.seq_range else None
    stopper = GracefulStopper()

    print("=================================================================")
    print(f"离子提取流水线启动 | 模式: {args.mode.upper()} | 并发线程: {max_workers}")
    print(f"CNN 权重: {paths_cfg['cnn_model_path']} (阈值: {detector.threshold:.2f})")
    print(f"输入目录 (NAS A): {paths_cfg['npz_input_dir']}")
    print(f"输出目录 (NAS B): {paths_cfg['csv_output_dir']}")
    print(f"Debug 输出: {'开启 -> ' + debug_cfg.debug_dir if debug_enabled else '关闭'}")
    print("=================================================================")

    batch_retry_count = 0
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            while not stopper.stop_requested:
                groups, pending_not_ready, not_ready_reasons = discover_ready_groups(
                    npz_dir=paths_cfg["npz_input_dir"],
                    raw_data_dir=paths_cfg["raw_data_dir"],
                    prefix=paths_cfg["channel_prefix"],
                    ledger=ledger,
                    npz_stable_sec=float(run_cfg.get("npz_stable_sec", 2.5)),
                    raw_expected_bytes=int(run_cfg.get("raw_data_expected_bytes", 0)),
                    raw_stable_sec=float(run_cfg.get("raw_data_stable_sec", 3.0)),
                    seq_range=seq_range,
                )

                if not groups:
                    if args.mode == "batch":
                        if pending_not_ready > 0 and batch_retry_count < 2:
                            batch_retry_count += 1
                            print(f"[Info] 仍有 {pending_not_ready} 个文件未满足就绪条件，等待 3s 后复检 ({batch_retry_count}/2)...")
                            for r in not_ready_reasons:
                                print(f"       -> {r}")
                            time.sleep(3.0)
                            continue
                        if pending_not_ready > 0:
                            print(f"[Error] 仍有 {pending_not_ready} 个文件未满足就绪条件，已终止。原因示例:")
                            for r in not_ready_reasons:
                                print(f"       -> {r}")
                        else:
                            print("[Done] 离线批处理全部完成！")
                        break
                    else:
                        time.sleep(float(run_cfg.get("poll_interval_sec", 5.0)))
                        continue

                batch_retry_count = 0 

                sorted_seqs = sorted(groups.keys())
                for idx, seq_num in enumerate(sorted_seqs, 1):
                    if stopper.stop_requested:
                        break

                    items = groups[seq_num]
                    t0 = time.time()
                    stats = {"DONE": 0, "NO_ION_CNN": 0, "NO_PEAK_RECON": 0, "NO_VALID_PEAK": 0, "ERROR": 0, "IONS": 0}

                    futures = {
                        executor.submit(
                            process_single_injection,
                            item,
                            detector,
                            cache,
                            ledger,
                            params,
                            decay_cfg,
                            debug_cfg,
                        ): item
                        for item in items
                    }

                    for fut in as_completed(futures):
                        item = futures[fut]
                        status, n_ions, _ = fut.result()
                        if status.startswith("ERROR"):
                            stats["ERROR"] += 1
                            print(f"  [!] 异常 {item.filename}: {status}")
                        else:
                            stats[status] = stats.get(status, 0) + 1
                            stats["IONS"] += n_ions

                    # 淘汰旧 .data 缓存释放内存
                    cache.prune_below(seq_num)

                    elapsed = time.time() - t0
                    print(
                        f"[{idx}/{len(sorted_seqs)}] {paths_cfg['channel_prefix']}_{seq_num}.data "
                        f"(触发数: {len(items)}) | 耗时: {elapsed:5.2f}s | "
                        f"输出CSV: {stats['DONE']} (离子总数: {stats['IONS']}) | "
                        f"CNN过滤: {stats['NO_ION_CNN']} | 重构无峰: {stats['NO_PEAK_RECON'] + stats['NO_VALID_PEAK']}"
                    )

                if args.mode == "batch":
                    break

    finally:
        cache.close_all()
        summary = ledger.summary_counts()
        print(f"\n[Summary] 累计账本统计: {summary}")


if __name__ == "__main__":
    main()
