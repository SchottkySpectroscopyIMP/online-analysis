#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# ================= 配置参数 =================
# INPUT_DIR = Path(
#     "/home/imsexp/OnlineDataAnalysisSystem/online-analysis/ion_pipeline/nas_results/8251_ion_csv"
# )
# OUTPUT_FILE = Path.cwd() / "8251_reconstruct_statics_ionMean_decay.csv"
INPUT_DIR = Path(
    "/home/imsexp/OnlineDataAnalysisSystem/online-analysis/ion_pipeline/nas_results/8243_ion_csv"
)
OUTPUT_FILE = Path.cwd() / "8243_reconstruct_statics_ionMean_decay.csv"
IDX_MIN = 0
IDX_MAX = 750  # 3191
MAX_WORKERS = 16  # 针对 NAS/网络挂载目录的并发读取线程数
# ===========================================

# 兼容以下两种跨文件命名格式，以及常规单文件命名格式：
# 1) 单文件 trigger:        8243_PY82ch1_0017_trigger_1_2026-04-07T22-20-00.csv
# 2) 跨文件 (含 _trigger):   8243_PY82ch1_0017-0018_trigger_2026-04-07T22-20-32.csv
# 3) 跨文件 (不含 _trigger): 8243_PY82ch1_0017-0018_2026-04-07T22-20-32.csv
# FILENAME_PATTERN = re.compile(
#     r"^8251_PY84ch1_(?:(\d{4})-(\d{4})(?:_trigger)?(?:_(\d+))?|(\d{4})_trigger(?:_(\d+))?)_(.+)\.csv$"
# )
FILENAME_PATTERN = re.compile(
    r"^8243_PY82ch1_(?:(\d{4})-(\d{4})(?:_trigger)?(?:_(\d+))?|(\d{4})_trigger(?:_(\d+))?)_(.+)\.csv$"
)


def parse_trigger_filename(name: str):
    """解析文件名，返回用于过滤和自然排序的元组；不匹配则返回 None。"""
    match = FILENAME_PATTERN.match(name)
    if not match:
        return None

    if match.group(1) is not None:
        # 跨文件分支: (\d{4})-(\d{4})(?:_trigger)?(?:_(\d+))?
        start_idx = int(match.group(1))
        end_idx = int(match.group(2))
        trig_num = int(match.group(3)) if match.group(3) is not None else 0
        is_cross = 1
    else:
        # 单文件分支: (\d{4})_trigger(?:_(\d+))?
        start_idx = int(match.group(4))
        end_idx = None
        trig_num = int(match.group(5)) if match.group(5) is not None else 0
        is_cross = 0

    timestamp = match.group(6)

    # 排序优先级：起始文件号 -> 单文件(0)/跨文件(1) -> trigger数字序号 -> 时间戳 -> 文件名
    sort_key = (start_idx, is_cross, trig_num, timestamp, name)
    return start_idx, end_idx, is_cross, sort_key


def read_single_csv(filepath: Path):
    """读取单个 CSV 文件的表头与有效数据行（保留原始浮点字符串精度）。"""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        lines = [line.rstrip("\r\n") for line in f if line.strip()]
    if not lines:
        return None, []
    return lines[0], lines[1:]


def merge_trigger_csvs():
    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(f"输入目录不存在: {INPUT_DIR}")

    matched_files = []
    single_count = 0
    cross_count = 0

    print(f"正在扫描目录: {INPUT_DIR} ...")
    with os.scandir(INPUT_DIR) as entries:
        for entry in entries:
            if not entry.is_file():
                continue
            parsed = parse_trigger_filename(entry.name)
            if parsed is None:
                continue

            start_idx, end_idx, is_cross, sort_key = parsed

            # 过滤 IDX_MIN ~ IDX_MAX 范围
            if not (IDX_MIN <= start_idx <= IDX_MAX):
                continue
            if end_idx is not None and not (IDX_MIN <= end_idx <= IDX_MAX):
                continue

            matched_files.append((sort_key, is_cross, Path(entry.path)))
            if is_cross:
                cross_count += 1
            else:
                single_count += 1

    if not matched_files:
        print("未找到符合条件的 CSV 文件，请检查目录路径或文件名格式。")
        return

    # 按自然顺序排序
    matched_files.sort(key=lambda item: item[0])
    print(
        f"共匹配到 {len(matched_files)} 个文件"
        f"（单文件 trigger: {single_count} 个，跨文件 trigger: {cross_count} 个）。"
    )

    # 多线程并发读取文件内容，降低 NAS I/O 延迟
    file_paths = [item[2] for item in matched_files]
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        results = list(executor.map(read_single_csv, file_paths))

    expected_header = None
    total_rows = 0
    empty_files = 0
    header_mismatch_files = []

    with open(OUTPUT_FILE, "w", encoding="utf-8", newline="\n") as out_f:
        for filepath, (header, data_lines) in zip(file_paths, results):
            if header is None:
                empty_files += 1
                continue

            if expected_header is None:
                expected_header = header
                out_f.write(expected_header + "\n")
            elif header != expected_header:
                header_mismatch_files.append(filepath.name)
                continue

            if data_lines:
                out_f.write("\n".join(data_lines) + "\n")
                total_rows += len(data_lines)

    print(f"合并完成！输出文件: {OUTPUT_FILE}")
    print(f"总写入数据行数: {total_rows}")
    if empty_files:
        print(f"跳过空文件数: {empty_files}")
    if header_mismatch_files:
        print(
            f"警告：以下 {len(header_mismatch_files)} 个文件表头不一致已跳过: {header_mismatch_files[:5]}"
        )


if __name__ == "__main__":
    merge_trigger_csvs()