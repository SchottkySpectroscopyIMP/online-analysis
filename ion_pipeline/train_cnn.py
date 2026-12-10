#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 2 - 通用离子信号 CNN 训练脚本（适配物理频宽 + 二阶 Savitzky-Golay 预处理）
"""

import argparse
import os
import re
import time
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from core.cnn_detector import (
    DEFAULT_BG_BANDWIDTHS_HZ,
    UniversalSpectrumCNN,
    load_spectrum_from_npz,
    preprocess_spectrum,
)

_DATASET_SPEC_RE = re.compile(r"^(?P<csv>(?:[A-Za-z]:[/\\])?[^:|;]+)[:|;](?P<dir>.+)$")

def parse_dataset_specs(specs: List[str]) -> Tuple[List[str], List[int]]:
    """解析多个 'csv_path:data_dir' 参数，兼容 Windows 盘符 (C:/...) 与 Linux 路径。"""
    file_paths: List[str] = []
    labels: List[int] = []

    for spec in specs:
        m = _DATASET_SPEC_RE.match(spec.strip())
        if not m:
            raise ValueError(f"数据集参数格式错误，应为 'csv_path:data_dir'，收到: {spec}")
        csv_path = m.group("csv").strip()
        data_dir = m.group("dir").strip()

        df = pd.read_csv(csv_path, sep=None, engine="python")
        matched = 0
        for _, row in df.iterrows():
            name = str(row["filename"]).strip()
            if not name.endswith(".npz"):
                name += ".npz"
            full_path = os.path.join(data_dir, name)
            lbl = row["label"]
            if os.path.isfile(full_path) and os.path.getsize(full_path) > 0 and lbl in (0, 1):
                file_paths.append(full_path)
                labels.append(int(lbl))
                matched += 1
        print(f"[Dataset] {csv_path} -> 成功匹配 {matched} 个有效样本")

    return file_paths, labels

class UniversalSpectrumDataset(Dataset):
    def __init__(
        self,
        file_paths: List[str],
        labels: List[int],
        bg_bandwidths_hz: Tuple[float, ...] = DEFAULT_BG_BANDWIDTHS_HZ,
        snr_scale: float = 3.0,
        augment: bool = False,
        cache_in_ram: bool = True,
    ):
        self.file_paths = file_paths
        self.labels = labels
        self.bg_bandwidths_hz = bg_bandwidths_hz
        self.snr_scale = snr_scale
        self.augment = augment
        self.cache_in_ram = cache_in_ram
        self._cache: List[np.ndarray] = []

        if self.cache_in_ram:
            t0 = time.time()
            print(f"[Cache] 正在预加载并提取特征至内存 ({len(file_paths)} 个文件)...")
            for idx, fpath in enumerate(file_paths, 1):
                avg_psd, df_hz = load_spectrum_from_npz(fpath)
                feats = preprocess_spectrum(avg_psd, df_hz, self.bg_bandwidths_hz, self.snr_scale)
                self._cache.append(feats)
                if idx % 100 == 0 or idx == len(file_paths):
                    print(f"  进度: {idx}/{len(file_paths)}", end="\r")
            print(f"\n[Cache] 预加载完成，耗时 {time.time() - t0:.1f}s")

    def __len__(self) -> int:
        return len(self.labels)

    def _apply_augmentation(self, x: np.ndarray) -> np.ndarray:
        """物理等效的数据增强（在已去本底的 SNR 通道上操作）。"""
        x = x.copy()
        length = x.shape[-1]

        # 1. 随机循环移位：模拟谐振腔中心与离子峰在全频段任意漂移
        shift = np.random.randint(0, length)
        if shift > 0:
            x = np.roll(x, shift=shift, axis=-1)

        # 2. 50% 概率水平翻转
        if np.random.rand() < 0.5:
            x = x[:, ::-1].copy()

        # 3. 轻微幅值缩放 + 轻度高斯噪声扰动
        scale = np.random.uniform(0.85, 1.15)
        noise_std = np.random.uniform(0.0, 0.08)
        x = x * scale + np.random.normal(0.0, noise_std, size=x.shape).astype(np.float32)
        return x

    def __getitem__(self, idx: int):
        if self.cache_in_ram:
            feats = self._cache[idx]
        else:
            avg_psd, df_hz = load_spectrum_from_npz(self.file_paths[idx])
            feats = preprocess_spectrum(avg_psd, df_hz, self.bg_bandwidths_hz, self.snr_scale)

        if self.augment:
            feats = self._apply_augmentation(feats)

        return torch.from_numpy(feats), torch.tensor(self.labels[idx], dtype=torch.float32)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    f2 = 5 * precision * recall / (4 * precision + recall) if (4 * precision + recall) > 0 else 0.0
    acc = (tp + tn) / max(1, len(y_true))
    reject_rate = tn / max(1, tn + fp)

    return {
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "reject_rate": reject_rate,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * len(y)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(y.cpu().numpy())

    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_labels).astype(int)
    avg_loss = total_loss / max(1, len(y_true))
    return avg_loss, y_true, y_prob


def select_recommended_threshold(y_true: np.ndarray, y_prob: np.ndarray, min_recall: float = 0.98) -> float:
    """在验证集上扫描阈值并打印报告，优先满足目标召回率下的最高空注入过滤率。"""
    print("\n================ 验证集阈值扫描报告 ================")
    print(f"{'Thresh':>7} | {'Recall':>8} | {'Prec':>8} | {'F2':>8} | {'空注入过滤率':>12} | {'FN(漏检)':>8} | {'FP(误放)':>8}")
    print("-" * 76)

    best_th = 0.35
    best_reject = -1.0
    fallback_th = 0.35
    fallback_f2 = -1.0

    for th in np.linspace(0.10, 0.90, 17):
        m = compute_metrics(y_true, y_prob, threshold=float(th))
        print(
            f"{th:7.2f} | {m['recall']:8.2%} | {m['precision']:8.2%} | "
            f"{m['f2']:8.4f} | {m['reject_rate']:12.2%} | {m['fn']:8d} | {m['fp']:8d}"
        )
        if m["f2"] > fallback_f2:
            fallback_f2 = m["f2"]
            fallback_th = float(th)
        if m["recall"] >= min_recall and m["reject_rate"] > best_reject:
            best_reject = m["reject_rate"]
            best_th = float(th)

    chosen = best_th if best_reject >= 0 else fallback_th
    print("-" * 76)
    print(f"[推荐阈值] threshold = {chosen:.2f} (目标 Recall >= {min_recall:.0%})")
    return chosen


def main():
    parser = argparse.ArgumentParser(description="训练通用平移不变离子信号 CNN")
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        help="格式 'csv_path:data_dir'，可重复传入多个批次",
    )
    parser.add_argument("--output", type=str, default="universal_ion_cnn.pth", help="输出权重路径")
    parser.add_argument("--resume", type=str, default=None, help="可选：从已有新架构 checkpoint 继续微调")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--pos-weight", type=float, default=2.0, help="正样本权重，>1 可显著降低漏检率")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=10, help="早停耐心轮数")
    parser.add_argument("--no-ram-cache", action="store_true", help="内存受限时关闭预加载缓存")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    file_paths, labels = parse_dataset_specs(args.dataset)
    if len(file_paths) == 0:
        raise RuntimeError("未找到任何有效训练样本，请检查 CSV 与目录路径。")

    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    print(f"[Summary] 总样本: {len(labels)} (有信号=1: {n_pos}, 无信号=0: {n_neg})")

    train_files, val_files, train_labels, val_labels = train_test_split(
        file_paths, labels, test_size=args.val_ratio, random_state=42, stratify=labels
    )

    cache_ram = not args.no_ram_cache
    train_ds = UniversalSpectrumDataset(train_files, train_labels, augment=True, cache_in_ram=cache_ram)
    val_ds = UniversalSpectrumDataset(val_files, val_labels, augment=False, cache_in_ram=cache_ram)

    num_workers = 0 if cache_ram else 2
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=num_workers)

    device = torch.device(args.device)
    model = UniversalSpectrumCNN(in_channels=len(DEFAULT_BG_BANDWIDTHS_HZ), topk=8, dropout=0.3).to(device)

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[Resume] 已加载权重: {args.resume}")

    pos_weight_tensor = torch.tensor([args.pos_weight], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_f2 = -1.0
    best_state = None
    best_val_probs = None
    best_val_true = None
    no_improve = 0

    print(f"\n[Train] 设备: {device} | Epochs: {args.epochs} | Batch: {args.batch_size}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            train_loss_sum += loss.item() * len(y)

        scheduler.step()
        train_loss = train_loss_sum / len(train_ds)
        val_loss, y_true, y_prob = evaluate(model, val_loader, criterion, device)
        m = compute_metrics(y_true, y_prob, threshold=0.5)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"TrainLoss: {train_loss:.4f} | ValLoss: {val_loss:.4f} | "
            f"Recall: {m['recall']:.2%} | Prec: {m['precision']:.2%} | F2: {m['f2']:.4f}"
        )

        if m["f2"] > best_f2:
            best_f2 = m["f2"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_val_probs = y_prob
            best_val_true = y_true
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"[EarlyStop] 连续 {args.patience} 轮验证集 F2 未提升，提前停止训练。")
                break

    rec_th = select_recommended_threshold(best_val_true, best_val_probs, min_recall=0.98)
    best_metrics = compute_metrics(best_val_true, best_val_probs, threshold=rec_th)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "config": {
                "bg_bandwidths_hz": list(DEFAULT_BG_BANDWIDTHS_HZ),
                "snr_scale": 3.0,
                "topk": 8,
                "recommended_threshold": rec_th,
            },
            "val_metrics": best_metrics,
        },
        args.output,
    )
    print(f"\n[Saved] 通用模型已保存至: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
