#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 2 - 跨探测器 / 跨谐振中心零样本盲测验证脚本
"""

import argparse
import os
import time
import numpy as np
import pandas as pd

from core.cnn_detector import IonCNNDetector


def main():
    parser = argparse.ArgumentParser(description="使用通用 CNN 权重对目标批次进行盲测评估")
    parser.add_argument("--model", required=True, help="训练好的 .pth 路径")
    parser.add_argument("--csv", required=True, help="标注 CSV（需含 filename, label）")
    parser.add_argument("--data-dir", required=True, help=".npz 文件目录")
    parser.add_argument("--threshold", type=float, default=None, help="覆盖模型默认推荐阈值")
    parser.add_argument("--out-csv", type=str, default=None, help="可选：保存逐文件预测结果 CSV")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    detector = IonCNNDetector(args.model, threshold=args.threshold, device=args.device, num_threads=4)
    print(f"[Model] 已加载: {args.model} | 使用阈值: {detector.threshold:.2f}")

    df = pd.read_csv(args.csv, sep=None, engine="python")
    rows, y_true, y_prob = [], [], []
    t0 = time.time()

    for idx, row in df.iterrows():
        name = str(row["filename"]).strip()
        if not name.endswith(".npz"):
            name += ".npz"
        path = os.path.join(args.data_dir, name)
        lbl = row["label"]
        if not (os.path.isfile(path) and os.path.getsize(path) > 0 and lbl in (0, 1)):
            continue

        has_ion, prob = detector.predict_from_npz(path)
        y_true.append(int(lbl))
        y_prob.append(prob)
        rows.append({"filename": name, "true_label": int(lbl), "pred_label": int(has_ion), "prob": round(prob, 5)})

        if len(rows) % 100 == 0:
            print(f"已推理 {len(rows)} 个文件 ({time.time() - t0:.1f}s)...", end="\r")

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = (y_prob >= detector.threshold).astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    recall = tp / max(1, tp + fn)
    precision = tp / max(1, tp + fp)
    reject_rate = tn / max(1, tn + fp)

    print(f"\n\n================ 盲测统计报告 ({len(rows)} 样本, 耗时 {time.time() - t0:.1f}s) ================")
    print(f"TP: {tp} | FN(漏检): {fn} | TN(成功拦截空注入): {tn} | FP(误放): {fp}")
    print(f"Recall(召回率): {recall:.2%} | Precision: {precision:.2%} | 空注入过滤率: {reject_rate:.2%}")

    res_df = pd.DataFrame(rows)
    if fn > 0:
        print("\n[漏检样本 Top-10 (true=1, pred=0)]:")
        print(res_df[(res_df["true_label"] == 1) & (res_df["pred_label"] == 0)].sort_values("prob").head(10).to_string(index=False))
    if fp > 0:
        print("\n[误放样本 Top-10 (true=0, pred=1)]:")
        print(res_df[(res_df["true_label"] == 0) & (res_df["pred_label"] == 1)].sort_values("prob", ascending=False).head(10).to_string(index=False))

    if args.out_csv:
        res_df.to_csv(args.out_csv, index=False)
        print(f"\n[Saved] 预测明细已保存至: {os.path.abspath(args.out_csv)}")


if __name__ == "__main__":
    main()
