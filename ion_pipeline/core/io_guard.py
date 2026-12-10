#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 4a - 双 NAS 并发读写保护、文件名解析、原子 CSV 落盘与状态账本
"""

import csv
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# 最终输出 CSV 的标准 13 列（已按需求剔除测试用的 is_cross_file）
CSV_FIELDNAMES: List[str] = [
    "peak_pos",
    "err_pos",
    "sigma",
    "err_sigma",
    "height_ratio",
    "height_ion",
    "exist_state",
    "exist_time",
    "err_exist_time",
    "valid",
    "pair_num",
    "is_stable",
    "filename",
]


@dataclass
class ParsedInjectionName:
    filename: str
    stem: str
    seq_curr: int
    seq_next: Optional[int]
    trigger_index: Optional[int]  # 0-based trigger index within seq_curr
    is_cross_file: bool


def parse_injection_filename(filename: str, prefix: str = "PY84ch1") -> Optional[ParsedInjectionName]:
    """
    解析切注入程序生成的完整 .npz 文件名。
    自动忽略含 'incomplete' 的未闭合中间文件。
    """
    base = os.path.basename(filename)
    if not base.lower().endswith(".npz") or "incomplete" in base.lower():
        return None

    stem = os.path.splitext(base)[0]
    esc_prefix = re.escape(prefix)

    # 1. 单文件内注入: e.g. 8226_PY84ch1_0074_trigger_3_2026-03-27T12-24-50_spectrogram.npz
    m_single = re.search(rf"_{esc_prefix}_(\d+)_trigger_(\d+)_", base)
    if m_single:
        seq_num = int(m_single.group(1))
        trig_idx = int(m_single.group(2)) - 1
        return ParsedInjectionName(
            filename=base,
            stem=stem,
            seq_curr=seq_num,
            seq_next=None,
            trigger_index=max(0, trig_idx),
            is_cross_file=False,
        )

    # 2. 跨文件注入: e.g. 8226_PY84ch1_0074-0075_trigger_2026-03-27T12-25-10_spectrogram.npz
    m_cross = re.search(rf"_{esc_prefix}_(\d+)-(\d+)_", base)
    if m_cross:
        seq_curr = int(m_cross.group(1))
        seq_next = int(m_cross.group(2))
        return ParsedInjectionName(
            filename=base,
            stem=stem,
            seq_curr=seq_curr,
            seq_next=seq_next,
            trigger_index=None,
            is_cross_file=True,
        )

    return None


def is_file_ready(
    file_path: str,
    min_bytes: int = 1,
    stable_sec: float = 2.5,
) -> bool:
    """
    防读半成品校验（不加写锁，避免干扰上游 DAQ / 切注入写入）：
    检查文件存在、大小达标且 mtime 距当前已超过稳定窗口。
    """
    try:
        st = os.stat(file_path)
    except OSError:
        return False

    if st.st_size < max(1, int(min_bytes)):
        return False
    if (time.time() - st.st_mtime) < float(stable_sec):
        return False
    return True


def are_raw_data_files_ready(
    raw_data_dir: str,
    prefix: str,
    seq_curr: int,
    seq_next: Optional[int],
    expected_bytes: int = 0,
    stable_sec: float = 3.0,
) -> Tuple[bool, str]:
    """
    检查当前注入涉及的所有原始 .data 文件是否均已完整写入 NAS A。
    """
    end_seq = seq_next if (seq_next is not None and seq_next >= seq_curr) else seq_curr
    min_size = expected_bytes if expected_bytes > 0 else 1024

    for seq in range(seq_curr, end_seq + 1):
        data_path = os.path.join(raw_data_dir, f"{prefix}_{seq}.data")
        if not os.path.exists(data_path):
            return False, f"缺失原始文件 {prefix}_{seq}.data"
        if not is_file_ready(data_path, min_bytes=min_size, stable_sec=stable_sec):
            return False, f"原始文件 {prefix}_{seq}.data 仍在写入中"

    return True, "OK"


def write_injection_csv_atomic(
    csv_output_dir: str,
    file_stem: str,
    rows: List[Dict],
    fieldnames: List[str] = CSV_FIELDNAMES,
) -> str:
    """
    将单次注入的离子信息原子写入 NAS B（先写 .tmp 再 os.replace），
    确保外部随时查看或读取时绝不会读到写了一半的残缺表格。
    """
    os.makedirs(csv_output_dir, exist_ok=True)
    final_path = os.path.join(csv_output_dir, f"{file_stem}.csv")
    tmp_path = os.path.join(csv_output_dir, f".{file_stem}.{os.getpid()}.{threading.get_ident()}.tmp")

    with open(tmp_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        if rows:
            writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp_path, final_path)
    return final_path


class StateLedger:
    """
    轻量级线程安全状态账本（JSONL 追加写），
    用于记录已处理文件（含空注入），实现重启无缝断点续传与实时进度统计。
    """

    def __init__(self, ledger_path: str):
        self.ledger_path = ledger_path
        self._lock = threading.Lock()
        self._records: Dict[str, Dict] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        if not os.path.exists(self.ledger_path):
            return
        with open(self.ledger_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    fname = rec.get("filename")
                    if fname:
                        self._records[fname] = rec
                except json.JSONDecodeError:
                    continue

    def is_processed(self, filename: str) -> bool:
        with self._lock:
            rec = self._records.get(filename)
            # ERROR 状态允许在下次运行或重扫时重试
            return rec is not None and rec.get("status") != "ERROR"

    def record(self, filename: str, status: str, n_ions: int = 0, cnn_prob: float = 0.0, note: str = "") -> None:
        entry = {
            "filename": filename,
            "status": status,  # DONE | NO_ION_CNN | NO_PEAK_RECON | NO_VALID_PEAK | ERROR
            "n_ions": int(n_ions),
            "cnn_prob": round(float(cnn_prob), 5),
            "note": note,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with self._lock:
            self._records[filename] = entry
            parent = os.path.dirname(os.path.abspath(self.ledger_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(self.ledger_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                f.flush()

    def summary_counts(self) -> Dict[str, int]:
        with self._lock:
            counts: Dict[str, int] = {}
            for rec in self._records.values():
                st = rec.get("status", "UNKNOWN")
                counts[st] = counts.get(st, 0) + 1
            return counts
