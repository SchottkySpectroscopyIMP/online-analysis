#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_batch_refine_compare.py
严格对接 offline_refine/run_refine.py 产出的 *_refined.csv 与
stft_npz/<seq_curr:04d>/<inj_stem>_p<idx:02d>.npz，
按注入 (filename) 批量绘制修正前/后局部相干谱与 STFT 瀑布图对比。
"""

import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


ION_ORDER = {
    "204Au79(1)+": 0,
    "204Au79(0)+": 1,
    "204Hg79(0)+": 2,
}


def _finite_float(row: dict, key: str, default: float = np.nan) -> float:
    val = row.get(key, default)
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(row: dict, key: str, default: int = 0) -> int:
    val = row.get(key, default)
    try:
        if pd.isna(val) or str(val).strip() == "":
            return default
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _resolve_stft_npz(stft_rel: object, out_dir: str) -> Optional[str]:
    """按 run_refine.py 的 stft_npz_file 相对路径 (stft_npz/<seq:04d>/<stem>_p<idx:02d>.npz) 定位文件。"""
    if pd.isna(stft_rel):
        return None
    rel = str(stft_rel).strip()
    if not rel or rel.lower() == "nan":
        return None
    if os.path.isabs(rel) and os.path.isfile(rel):
        return rel
    # 兼容 POSIX 斜杠
    full = os.path.join(out_dir, *rel.replace("\\", "/").split("/"))
    return full if os.path.isfile(full) else None


def _render_single_injection(
    task_idx: int,
    filename: str,
    rows: List[dict],
    out_dir: str,
    fig_dir: str,
    zoom_hz: float,
    dpi: int,
) -> Tuple[int, str, Optional[str], str]:
    rows_sorted = sorted(
        rows,
        key=lambda r: (ION_ORDER.get(str(r.get("ion", "")), 99), _finite_float(r, "peak_pos", 0.0)),
    )

    payloads = []
    drift_t = None
    drift_delta = None
    f_ref_mid = np.nan

    for r in rows_sorted:
        npz_path = _resolve_stft_npz(r.get("stft_npz_file"), out_dir)
        item = {"row": r, "npz_path": npz_path, "data": None, "err": ""}
        if npz_path is not None:
            try:
                with np.load(npz_path, allow_pickle=False) as d:
                    data_dict = {k: d[k] for k in d.files}
                item["data"] = data_dict
                if drift_t is None and "drift_times" in data_dict and "drift_delta" in data_dict:
                    drift_t = np.asarray(data_dict["drift_times"], dtype=np.float64)
                    drift_delta = np.asarray(data_dict["drift_delta"], dtype=np.float64)
                    f_ref_mid = _finite_float(r, "peak_pos_corr", _finite_float(r, "peak_pos", 309e6))
            except Exception as e:
                item["err"] = str(e)
        else:
            item["err"] = f"Not found: {r.get('stft_npz_file', '')}"
        payloads.append(item)

    if all(p["data"] is None for p in payloads):
        return task_idx, filename, None, "SKIP (no stft_npz)"

    # 计算同注入 Au_gs - Au_iso 修正前后频差
    ion_map = {str(r.get("ion", "")): r for r in rows_sorted}
    pair_info = ""
    if "204Au79(0)+" in ion_map and "204Au79(1)+" in ion_map:
        r_gs = ion_map["204Au79(0)+"]
        r_iso = ion_map["204Au79(1)+"]
        df_orig = _finite_float(r_gs, "peak_pos") - _finite_float(r_iso, "peak_pos")
        df_corr = _finite_float(r_gs, "peak_pos_corr") - _finite_float(r_iso, "peak_pos_corr")
        if np.isfinite(df_orig) and np.isfinite(df_corr):
            pair_info = f" | dF(Au_gs-Au_iso): {df_orig:.1f} -> {df_corr:.2f} Hz ({df_corr - df_orig:+.1f} Hz)"

    n_ions = len(payloads)
    has_drift = drift_t is not None and drift_delta is not None and len(drift_t) > 1
    n_grid_rows = n_ions + (1 if has_drift else 0)
    height_ratios = ([0.85] if has_drift else []) + [1.55] * n_ions

    fig = plt.figure(figsize=(16.5, (2.2 if has_drift else 0.8) + 3.1 * n_ions), constrained_layout=True)
    gs = fig.add_gridspec(n_grid_rows, 3, height_ratios=height_ratios)

    row_offset = 0
    if has_drift:
        ax_top = fig.add_subplot(gs[0, :])
        df_cm_hz = drift_delta * f_ref_mid
        ax_top.plot(drift_t, df_cm_hz, color="tab:blue", lw=1.2, label="Common-mode dF_cm(t)")
        ax_top.axhline(0.0, color="gray", ls=":", lw=0.8)

        if "204Au79(1)+" in ion_map:
            t_iso = _finite_float(ion_map["204Au79(1)+"], "exist_time")
            if np.isfinite(t_iso) and t_iso > 0:
                ax_top.axvline(t_iso, color="tab:red", ls="--", lw=1.1, label=f"204Au(1)+ exist_t={t_iso:.3f}s")
                ax_top.axvspan(0.0, t_iso, color="tab:red", alpha=0.08)

        r0 = rows_sorted[0]
        d_rms = _finite_float(r0, "drift_rms_hz")
        d_ptp = _finite_float(r0, "drift_ptp_hz")
        t_mode = str(r0.get("track_mode", ""))
        ax_top.set_ylabel("dF_cm (Hz)", fontsize=9)
        ax_top.set_xlabel("Time (s)", fontsize=9)
        ax_top.set_title(
            f"Field Drift | mode={t_mode} | RMS={d_rms:.1f} Hz | PTP={d_ptp:.1f} Hz",
            fontsize=9.5,
        )
        ax_top.legend(fontsize=8, loc="upper right")
        ax_top.grid(True, alpha=0.3)
        row_offset = 1

    for i, p in enumerate(payloads):
        r = p["row"]
        d = p["data"]
        ion_name = str(r.get("ion", f"Ion_{i}"))

        f_orig = _finite_float(r, "peak_pos")
        f_corr = _finite_float(r, "peak_pos_corr", f_orig)
        sig0 = _finite_float(r, "sigma")
        sig1 = _finite_float(r, "sigma_corr")
        err0 = _finite_float(r, "err_pos")
        err1 = _finite_float(r, "err_pos_corr")
        snr_gain = _finite_float(r, "snr_gain")
        res_rms = _finite_float(r, "res_slow_rms_hz")
        is_anom = _safe_int(r, "is_anomalous_drift", 0)
        is_multi = _safe_int(r, "is_multion", 0)
        ex_state = _safe_int(r, "exist_state", 0)
        ex_time = _finite_float(r, "exist_time")

        flags = []
        if is_anom:
            flags.append("ANOM")
        if is_multi:
            flags.append("MULTI")
        if ex_state in (1, 2) and np.isfinite(ex_time) and ex_time <= 0.05:
            flags.append("FULL-WIN")
        flag_str = f" [{'|'.join(flags)}]" if flags else ""
        title_color = "crimson" if is_anom else ("darkorange" if (is_multi or "FULL-WIN" in flags) else "black")

        ax_coh = fig.add_subplot(gs[row_offset + i, 0])
        ax_raw = fig.add_subplot(gs[row_offset + i, 1])
        ax_cor = fig.add_subplot(gs[row_offset + i, 2])

        if d is None:
            for ax in (ax_coh, ax_raw, ax_cor):
                ax.text(0.5, 0.5, f"Missing NPZ\n{p['err']}", ha="center", va="center", transform=ax.transAxes, fontsize=8)
                ax.set_axis_off()
            ax_coh.set_title(f"{ion_name}{flag_str}", color=title_color, fontsize=9)
            continue

        # 以修正后峰位为 0 点基准（若无效则回退到 orig_pos）
        f_center = f_corr if np.isfinite(f_corr) else f_orig
        df_orig_rel = (f_orig - f_center) if np.isfinite(f_orig) else np.nan

        # --- 左列：修正前/后整段相干高分辨功率谱 ---
        if "coh_frequencies" in d and "coh_psd_corr" in d:
            coh_f = np.asarray(d["coh_frequencies"], dtype=np.float64)
            coh_df = coh_f - f_center
            mask_c = (np.abs(coh_df) <= zoom_hz) if zoom_hz > 0 else np.ones_like(coh_df, dtype=bool)
            if not np.any(mask_c):
                mask_c = np.ones_like(coh_df, dtype=bool)

            if "coh_psd_raw" in d:
                coh_raw = np.asarray(d["coh_psd_raw"], dtype=np.float64)
                ax_coh.plot(coh_df[mask_c], coh_raw[mask_c], color="gray", alpha=0.65, lw=0.9, label="Before (raw)")
            coh_cor = np.asarray(d["coh_psd_corr"], dtype=np.float64)
            ax_coh.plot(coh_df[mask_c], coh_cor[mask_c], color="tab:red", alpha=0.92, lw=1.1, label="After (corr)")

            ax_coh.axvline(0.0, color="tab:red", ls="--", lw=0.8, alpha=0.75)
            if np.isfinite(df_orig_rel):
                ax_coh.axvline(df_orig_rel, color="gray", ls=":", lw=0.9, alpha=0.85, label=f"orig ({df_orig_rel:+.1f} Hz)")
            ax_coh.legend(fontsize=7.2, loc="upper right")
            if zoom_hz > 0:
                ax_coh.set_xlim(-zoom_hz, zoom_hz)
        else:
            ax_coh.text(0.5, 0.5, "No coherent PSD", ha="center", va="center", transform=ax_coh.transAxes)

        ax_coh.set_xlabel(f"dF from {f_center * 1e-6:.6f} MHz (Hz)", fontsize=8)
        ax_coh.set_ylabel("Coherent PSD", fontsize=8)
        ax_coh.set_title(
            f"{ion_name}{flag_str} | sig:{sig0:.1f}->{sig1:.2f} | err:{err0:.1f}->{err1:.2f} Hz | "
            f"SNRx{snr_gain:.1f} | res={res_rms:.1f}Hz",
            fontsize=8.2,
            color=title_color,
        )
        ax_coh.grid(True, alpha=0.3)

        # --- 中列 & 右列：修正前/后局部 STFT 瀑布图（run_refine.py 严格按 (T, F) 保存）---
        if "frequencies" in d and "times" in d and "psd_arrays" in d:
            st_f = np.asarray(d["frequencies"], dtype=np.float64)
            st_t = np.asarray(d["times"], dtype=np.float64)
            st_df = st_f - f_center

            psd_cor_tf = np.asarray(d["psd_arrays"], dtype=np.float64)
            psd_raw_tf = np.asarray(d["psd_arrays_raw"], dtype=np.float64) if "psd_arrays_raw" in d else None

            # 防御性检查维度，正常情况严格为 (len(st_t), len(st_f))
            if psd_cor_tf.shape == (len(st_f), len(st_t)) and len(st_f) != len(st_t):
                psd_cor_tf = psd_cor_tf.T
            if psd_raw_tf is not None and psd_raw_tf.shape == (len(st_f), len(st_t)) and len(st_f) != len(st_t):
                psd_raw_tf = psd_raw_tf.T

            f_mask = (np.abs(st_df) <= zoom_hz) if zoom_hz > 0 else np.ones_like(st_df, dtype=bool)
            if not np.any(f_mask):
                f_mask = np.ones_like(st_df, dtype=bool)

            sub_df = st_df[f_mask]
            cor_db = 10.0 * np.log10(np.maximum(psd_cor_tf[:, f_mask], 1e-30))
            raw_db = 10.0 * np.log10(np.maximum(psd_raw_tf[:, f_mask], 1e-30)) if psd_raw_tf is not None else None

            vmin = float(np.percentile(raw_db if raw_db is not None else cor_db, 10))
            vmax = float(np.percentile(cor_db, 99.7))
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
                vmin, vmax = float(np.nanmin(cor_db)), float(np.nanmax(cor_db)) + 1.0

            extent = [sub_df[0], sub_df[-1], st_t[0], st_t[-1]]

            if raw_db is not None:
                ax_raw.imshow(raw_db, aspect="auto", origin="lower", extent=extent, vmin=vmin, vmax=vmax, cmap="viridis")
                if np.isfinite(df_orig_rel):
                    ax_raw.axvline(df_orig_rel, color="white", ls="--", lw=0.75, alpha=0.7)
            else:
                ax_raw.text(0.5, 0.5, "No psd_arrays_raw", ha="center", va="center", transform=ax_raw.transAxes)
            ax_raw.set_title(f"{ion_name} Before (st={ex_state}, T={ex_time:.3f}s)", fontsize=8.5)
            ax_raw.set_xlabel("dF (Hz)", fontsize=8)
            ax_raw.set_ylabel("Time (s)", fontsize=8)

            ax_cor.imshow(cor_db, aspect="auto", origin="lower", extent=extent, vmin=vmin, vmax=vmax, cmap="viridis")
            ax_cor.axvline(0.0, color="cyan", ls="--", lw=0.8, alpha=0.8)
            ax_cor.set_title(f"{ion_name} After De-jittering", fontsize=8.5)
            ax_cor.set_xlabel("dF (Hz)", fontsize=8)
            ax_cor.set_ylabel("Time (s)", fontsize=8)

            # 标注相干谱实际截取的衰变/产生时间边界
            t_total = float(st_t[-1]) if len(st_t) > 0 else np.nan
            if ex_state == 1 and np.isfinite(ex_time) and 0.05 < ex_time < t_total - 0.02:
                ax_raw.axhline(ex_time, color="white", ls=":", lw=1.0, alpha=0.9)
                ax_cor.axhline(ex_time, color="white", ls=":", lw=1.0, alpha=0.9)
            elif ex_state == 2 and np.isfinite(ex_time) and 0.05 < ex_time < t_total - 0.02:
                t_birth = max(0.0, t_total - ex_time)
                ax_raw.axhline(t_birth, color="white", ls=":", lw=1.0, alpha=0.9)
                ax_cor.axhline(t_birth, color="white", ls=":", lw=1.0, alpha=0.9)
        else:
            for ax in (ax_raw, ax_cor):
                ax.text(0.5, 0.5, "No STFT arrays", ha="center", va="center", transform=ax.transAxes)

    stem = os.path.splitext(os.path.basename(filename))[0]
    fig.suptitle(f"[{task_idx:03d}] {stem}{pair_info}", fontsize=11)

    os.makedirs(fig_dir, exist_ok=True)
    png_path = os.path.join(fig_dir, f"{task_idx:03d}_{stem}.png")
    fig.savefig(png_path, dpi=dpi)
    plt.close(fig)
    return task_idx, filename, png_path, "OK"


def _merge_pngs_to_pdf(png_paths: List[str], pdf_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(pdf_path)), exist_ok=True)
    with PdfPages(pdf_path) as pdf:
        for p in png_paths:
            img = plt.imread(p)
            h, w = img.shape[:2]
            fig = plt.figure(figsize=(w / 150.0, h / 150.0), dpi=150)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.imshow(img)
            ax.axis("off")
            pdf.savefig(fig, dpi=150)
            plt.close(fig)
    print(f"[INFO] 多页 QA 对比 PDF 已生成: {pdf_path} (共 {len(png_paths)} 页)")


def _compute_sort_key(filename: str, rows: List[dict], sort_by: str, med_pair_df: float):
    if sort_by == "drift_rms":
        d_rms = _finite_float(rows[0], "drift_rms_hz", -1.0)
        return (-d_rms, filename)
    if sort_by == "pair_outlier":
        ion_map = {str(r.get("ion", "")): r for r in rows}
        if "204Au79(0)+" in ion_map and "204Au79(1)+" in ion_map:
            df_c = _finite_float(ion_map["204Au79(0)+"], "peak_pos_corr") - _finite_float(ion_map["204Au79(1)+"], "peak_pos_corr")
            if np.isfinite(df_c) and np.isfinite(med_pair_df):
                return (0, -abs(df_c - med_pair_df), filename)
        return (1, 0.0, filename)
    return (filename,)


def main():
    parser = argparse.ArgumentParser(description="批量绘制 offline_refine.run_refine 每次注入修正前后局部频谱对比图")
    parser.add_argument("--out-dir", required=True, help="run_refine 的 --out-dir 根目录（包含 *_refined.csv 与 stft_npz/）")
    parser.add_argument("--refined-csv", default="", help="可选：显式指定 *_refined.csv（默认自动在 --out-dir 内查找）")
    parser.add_argument("--fig-dir", default="", help="输出 PNG 目录（默认 <out-dir>/qa_plots）")
    parser.add_argument("--pdf", default="", help="可选：汇总为单个多页 PDF 的输出路径")
    parser.add_argument("--zoom-hz", type=float, default=0.0, help="以精修峰位为中心的半显示宽度 (Hz；0 表示完整显示 .npz 保存范围)")
    parser.add_argument("--dpi", type=int, default=140, help="PNG 分辨率 (默认 140)")
    parser.add_argument("--workers", type=int, default=4, help="并行进程数 (默认 4)")
    parser.add_argument("--only-paired", action="store_true", help="仅绘制同时含 204Au79(1)+ 与 204Au79(0)+ 的注入")
    parser.add_argument("--only-anomalous", action="store_true", help="仅绘制含 ANOM 或 MULTI 标记的注入")
    parser.add_argument(
        "--sort-by",
        choices=["csv", "filename", "drift_rms", "pair_outlier"],
        default="csv",
        help="出图排序方式：csv(原序) / filename / drift_rms(大晃动优先) / pair_outlier(Au配对频差偏离中位数最大优先)",
    )
    parser.add_argument("--max-plots", type=int, default=0, help="最多绘制多少次注入 (0 表示全部)")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    if args.refined_csv:
        csv_path = os.path.abspath(args.refined_csv)
    else:
        cands = sorted(glob.glob(os.path.join(out_dir, "*_refined.csv")))
        if not cands:
            raise FileNotFoundError(f"在 {out_dir} 中未找到 *_refined.csv，请通过 --refined-csv 手动指定")
        csv_path = cands[0]

    fig_dir = os.path.abspath(args.fig_dir) if args.fig_dir else os.path.join(out_dir, "qa_plots")
    df = pd.read_csv(csv_path)
    if "filename" not in df.columns or "stft_npz_file" not in df.columns:
        raise ValueError(f"输入 CSV 缺少 filename 或 stft_npz_file 列: {csv_path}")

    # 预先计算配对频差中位数，供 --sort-by pair_outlier 排序使用
    pair_diffs = []
    tasks = []
    for fname, grp in df.groupby("filename", sort=False):
        rows = grp.to_dict(orient="records")
        ions = {str(r.get("ion", "")) for r in rows}
        if args.only_paired and not ({"204Au79(1)+", "204Au79(0)+"} <= ions):
            continue
        if args.only_anomalous:
            has_flag = any(
                _safe_int(r, "is_anomalous_drift", 0) > 0 or _safe_int(r, "is_multion", 0) > 0
                for r in rows
            )
            if not has_flag:
                continue

        if {"204Au79(1)+", "204Au79(0)+"} <= ions:
            imap = {str(r.get("ion", "")): r for r in rows}
            df_c = _finite_float(imap["204Au79(0)+"], "peak_pos_corr") - _finite_float(imap["204Au79(1)+"], "peak_pos_corr")
            if np.isfinite(df_c):
                pair_diffs.append(df_c)

        tasks.append((str(fname), rows))

    med_pair_df = float(np.median(pair_diffs)) if pair_diffs else np.nan
    if args.sort_by != "csv":
        tasks.sort(key=lambda item: _compute_sort_key(item[0], item[1], args.sort_by, med_pair_df))

    if args.max_plots > 0:
        tasks = tasks[: args.max_plots]

    total = len(tasks)
    if total == 0:
        print("[WARN] 没有符合条件的注入可绘制。")
        return

    print(
        f"[INFO] CSV={os.path.basename(csv_path)} | 待绘制={total} 次注入 | sort={args.sort_by} | "
        f"zoom={'full' if args.zoom_hz <= 0 else f'±{args.zoom_hz:.0f}Hz'} | workers={args.workers}"
    )
    os.makedirs(fig_dir, exist_ok=True)

    results_map: Dict[int, str] = {}
    done_cnt = 0
    skip_cnt = 0

    if args.workers <= 1:
        for idx, (fname, rows) in enumerate(tasks, start=1):
            t_idx, _, png_p, msg = _render_single_injection(
                idx, fname, rows, out_dir, fig_dir, args.zoom_hz, args.dpi
            )
            done_cnt += 1
            if png_p:
                results_map[t_idx] = png_p
            else:
                skip_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == total:
                print(f"  [{done_cnt:3d}/{total}] {os.path.basename(fname)} -> {msg}")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(_render_single_injection, idx, fname, rows, out_dir, fig_dir, args.zoom_hz, args.dpi)
                for idx, (fname, rows) in enumerate(tasks, start=1)
            ]
            for fut in as_completed(futs):
                t_idx, fname, png_p, msg = fut.result()
                done_cnt += 1
                if png_p:
                    results_map[t_idx] = png_p
                else:
                    skip_cnt += 1
                if done_cnt % 10 == 0 or done_cnt == total:
                    print(f"  [{done_cnt:3d}/{total}] {os.path.basename(fname)} -> {msg}")

    ordered_pngs = [results_map[k] for k in sorted(results_map.keys())]
    print(f"[INFO] 批量绘图完成: 成功 {len(ordered_pngs)} 张, 跳过 {skip_cnt} 张 -> {fig_dir}")

    if args.pdf and ordered_pngs:
        _merge_pngs_to_pdf(ordered_pngs, os.path.abspath(args.pdf))


if __name__ == "__main__":
    main()
