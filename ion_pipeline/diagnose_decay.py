#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单次注入衰变提取轻量化诊断脚本（接入真实 Step 2 + 局部 20 kHz 高清瀑布图）
用法示例：
  python diagnose_decay.py \
      --npz /path/to/8224_PY84ch1_0002_trigger_1_2026-03-25T11-27-16.npz \
      --data-dir /path/to/test_data \
      --span-khz 20 \
      --output diag_0002_t1.png
"""

import argparse
import os
import re
import sys
import numpy as np
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from core.io_guard import parse_injection_filename
from core.decay_analyzer import DecayAnalyzerConfig, PreprocessingCache, analyze_injection_peaks

try:
    from core.baseline import estimate_baseline_brpls
    from core.reconstruct import reconstruct_ion_spectrum
    HAS_REAL_STEP2 = True
except ImportError:
    HAS_REAL_STEP2 = False


def load_npz_and_reconstruct(npz_path: str):
    """加载 .npz 并运行与主流水线 100% 同源的 Step 2 (BrPLS + FFT-Ricker CWT)。"""
    with np.load(npz_path) as data:
        freqs = np.asarray(data["frequencies"], dtype=np.float64)
        times = np.asarray(data["times"], dtype=np.float64)
        psd_raw = np.asarray(data["psd_arrays"], dtype=np.float64)

    if len(freqs) == psd_raw.shape[1] + 1:
        freqs = freqs[:-1]
    if len(times) == psd_raw.shape[0] + 1:
        times = times[:-1]

    avg_psd = np.mean(psd_raw, axis=0).astype(np.float64)
    log_psd = np.log(np.maximum(avg_psd, 1e-30))

    if HAS_REAL_STEP2:
        log_base = estimate_baseline_brpls(log_psd, lam=1.0e8, downsample_factor=16)
        res = reconstruct_ion_spectrum(log_psd, log_base)
        pure_log = res[1] if isinstance(res, tuple) else res
        print("[INFO] Step 2: Using core.baseline (BrPLS) + core.reconstruct (CWT)")
    else:
        from scipy.ndimage import median_filter
        log_base = median_filter(log_psd, size=201)
        pure_log = np.maximum(log_psd - log_base, 0.0)
        print("[WARN] Step 2 fallback: core.baseline / core.reconstruct not found, using median_filter")

    return freqs, times, psd_raw, pure_log, log_base


def _resolve_data_dir_and_prefix(data_dir_arg: str, npz_path: str, explicit_prefix: str = ""):
    """提前解析 data_dir 与通道前缀（自动兼容 PY82ch1 / PY84ch1 等）。"""
    path = os.path.abspath(data_dir_arg)
    prefix = explicit_prefix.strip()

    if os.path.isfile(path) or path.lower().endswith(".data"):
        data_dir = os.path.dirname(path)
        if not prefix:
            prefix = re.sub(r"_\d+\.data$", "", os.path.basename(path))
    else:
        data_dir = path

    if not prefix:
        m = re.search(r"(PY\d+ch\d+)", os.path.basename(npz_path), flags=re.IGNORECASE)
        if m:
            prefix = m.group(1)

    if not prefix and os.path.isdir(data_dir):
        for fn in os.listdir(data_dir):
            if fn.endswith(".data"):
                prefix = re.sub(r"_\d+\.data$", "", fn)
                break

    if not prefix:
        raise ValueError("无法自动推断 .data 文件前缀，请通过 --prefix 手动指定（例如 --prefix PY82ch1）")

    return data_dir, prefix


def print_summary_table(peaks, diag):
    print("\n" + "=" * 118)
    print(
        f"Total Time (White Rabbit): {diag.get('total_time', 0.0):.6f} s | "
        f"Waterfall dt: {diag.get('spec_dt', 0.0)*1000:.2f} ms | "
        f"Peaks: {len(peaks)} | Split Merges: {len(diag.get('merge_events', []))}"
    )
    for ev in diag.get("merge_events", []):
        print(
            f"  [MERGED] raw peaks {ev['pair']} "
            f"({ev['freqs'][0]:.1f} Hz & {ev['freqs'][1]:.1f} Hz) -> {ev['reason']}"
        )
    print("-" * 118)
    header = (
        f"{'#':>2} | {'peak_pos (Hz)':>14} | {'sigma':>6} | {'valid':>5} | {'st':>2} | "
        f"{'pair':>4} | {'exist_time (s)':>14} | {'err_t (ms)':>10} | {'wf_snr':>6} | {'bic':>7} | {'merged'}"
    )
    print(header)
    print("-" * 118)
    wf_states = diag.get("wf_states", [])
    m_freqs = diag.get("member_freqs_list", [])
    for idx, p in enumerate(peaks):
        st_info = wf_states[idx] if idx < len(wf_states) else {}
        mf = m_freqs[idx] if idx < len(m_freqs) else [p["peak_pos"]]
        m_tag = f"YES({len(mf)})" if len(mf) > 1 else ""
        print(
            f"{idx:2d} | {p['peak_pos']:14.2f} | {p['sigma']:6.1f} | {p['valid']:5d} | "
            f"{p['exist_state']:2d} | {p['pair_num']:4d} | {p['exist_time']:14.6f} | "
            f"{p['err_exist_time']*1000:10.3f} | {st_info.get('active_snr', 0.0):6.2f} | "
            f"{st_info.get('bic_gain', 0.0):7.1f} | {m_tag}"
        )
    print("=" * 118 + "\n")


def _select_focus_indices(peaks, diag, manual_indices=None, max_rows: int = 8):
    if manual_indices:
        return [i for i in manual_indices if 0 <= i < len(peaks)][:max_rows]

    m_freqs = diag["member_freqs_list"]
    focus = []
    invis_count = 0
    for idx, p in enumerate(peaks):
        is_merged = len(m_freqs[idx]) > 1
        if p["exist_state"] in (1, 2) or is_merged:
            focus.append(idx)
        elif p["valid"] == 0 and invis_count < 3:
            focus.append(idx)
            invis_count += 1

    if not focus and len(peaks) > 0:
        focus = list(range(min(2, len(peaks))))
    return focus[:max_rows]


def plot_diagnostics(
    npz_path: str,
    freqs: np.ndarray,
    psd_raw: np.ndarray,
    log_base: np.ndarray,
    peaks: list,
    diag: dict,
    span_khz: float = 20.0,
    manual_indices=None,
    output_path: str = "",
    show: bool = True,
):
    t_rel = diag["times_rel"]
    delta_cm = diag["global_delta_cm"]
    n_ref = diag["global_n_ref"]
    f_mid = float(np.median(freqs))
    df_cm_hz = delta_cm * f_mid

    wf_states = diag["wf_states"]
    m_freqs = diag["member_freqs_list"]
    env_traces = diag["env_traces"]

    focus_indices = _select_focus_indices(peaks, diag, manual_indices=manual_indices)
    n_focus = len(focus_indices)

    fig_h = 2.6 + 2.8 * max(n_focus, 1)
    fig = plt.figure(figsize=(16, fig_h), constrained_layout=True)
    gs = fig.add_gridspec(1 + max(n_focus, 1), 3, height_ratios=[1.0] + [1.5] * max(n_focus, 1))

    ax_cm = fig.add_subplot(gs[0, :])
    ax_cm.plot(t_rel, df_cm_hz, color="tab:orange", linewidth=1.3, label="Common-mode Δf (Hz)")
    ax_cm.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    ax_cm.set_ylabel("Δf_cm (Hz)", color="tab:orange")
    ax_cm.set_xlabel("Time (s)")
    ax_cm.grid(True, alpha=0.3)
    ax_ref = ax_cm.twinx()
    ax_ref.fill_between(t_rel, 0, n_ref, color="tab:blue", alpha=0.16, label="# Ref Ions")
    ax_ref.set_ylabel("# Ref Ions", color="tab:blue")
    ax_cm.set_title(
        f"{os.path.basename(npz_path)} | Common-Mode Drift: df/f = (1/γt²)·dB/B  "
        f"(Peaks={len(peaks)}, Split Merges={len(diag.get('merge_events', []))})",
        fontsize=11,
    )

    if n_focus == 0:
        ax_empty = fig.add_subplot(gs[1, :])
        ax_empty.text(0.5, 0.5, "No peaks detected in this injection.", ha="center", va="center")
        ax_empty.axis("off")
    else:
        pair_map = {}
        for i, p in enumerate(peaks):
            if p["pair_num"] > 0:
                pair_map.setdefault(p["pair_num"], []).append(i)

        for row_i, idx in enumerate(focus_indices):
            p = peaks[idx]
            st_info = wf_states[idx]
            mf = m_freqs[idx]
            f0 = float(p["peak_pos"])

            half_span_hz = 0.5 * span_khz * 1e3
            if len(mf) > 1:
                spread = max(abs(f - f0) for f in mf)
                half_span_hz = max(half_span_hz, spread + 4000.0)

            l_bin = max(0, int(np.searchsorted(freqs, f0 - half_span_hz)))
            r_bin = min(len(freqs), int(np.searchsorted(freqs, f0 + half_span_hz)))

            # 左列：局部 20 kHz 原始分辨率瀑布图
            ax_wf = fig.add_subplot(gs[1 + row_i, 0])
            if r_bin - l_bin >= 4:
                f_slice_khz = (freqs[l_bin:r_bin] - f0) * 1e-3
                log_ex = (
                    np.log10(np.maximum(psd_raw[:, l_bin:r_bin], 1e-30))
                    - (log_base[l_bin:r_bin] / np.log(10.0))[None, :]
                )
                vmin, vmax = np.percentile(log_ex, [5, 99.5])
                if vmax <= vmin:
                    vmax = vmin + 0.1

                ax_wf.imshow(
                    log_ex,
                    aspect="auto",
                    origin="lower",
                    extent=[f_slice_khz[0], f_slice_khz[-1], t_rel[0], t_rel[-1]],
                    vmin=vmin,
                    vmax=vmax,
                    cmap="viridis",
                )
                cm_track_khz = (delta_cm * f0) * 1e-3
                ax_wf.plot(cm_track_khz, t_rel, color="orange", linestyle=":", linewidth=1.1, alpha=0.85)

                for sub_f in mf:
                    ax_wf.axvline((sub_f - f0) * 1e-3, color="white", linestyle="--", linewidth=0.9, alpha=0.7)

                if p["pair_num"] > 0:
                    for other_i in pair_map.get(p["pair_num"], []):
                        if other_i != idx:
                            df_other_khz = (peaks[other_i]["peak_pos"] - f0) * 1e-3
                            if f_slice_khz[0] <= df_other_khz <= f_slice_khz[-1]:
                                ax_wf.axvline(df_other_khz, color="cyan", linestyle="-.", linewidth=1.0, alpha=0.85)

                if st_info["change_frame"] is not None:
                    t_cf = t_rel[st_info["change_frame"]]
                    ax_wf.axhline(t_cf, color="red", linestyle="--", linewidth=1.1)

                ax_wf.set_xlim(f_slice_khz[0], f_slice_khz[-1])
            ax_wf.set_xlabel(f"Δf from {f0*1e-6:.6f} MHz (kHz)", fontsize=8)
            ax_wf.set_ylabel("Time (s)", fontsize=8)
            m_tag = f" [MERGED {len(mf)}]" if len(mf) > 1 else ""
            ax_wf.set_title(
                f"#{idx} st={p['exist_state']}, valid={p['valid']}, pair={p['pair_num']}{m_tag}",
                fontsize=9,
            )

            # 中列：无偏瀑布图净 SNR 时序
            ax_snr = fig.add_subplot(gs[1 + row_i, 1])
            y_net = diag["merged_y_list"][idx]
            s_bg = diag["merged_sig_list"][idx]
            snr_seq = y_net / max(s_bg, 1e-8)
            ax_snr.plot(t_rel, snr_seq, color="tab:blue", linewidth=1.0)
            ax_snr.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
            if st_info["change_frame"] is not None:
                t_cf = t_rel[st_info["change_frame"]]
                ax_snr.axvline(t_cf, color="red", linestyle="--", linewidth=1.2, label=f"wf step={t_cf:.3f}s")
                ax_snr.legend(fontsize=8, loc="upper right")
            ax_snr.set_xlabel("Time (s)", fontsize=8)
            ax_snr.set_ylabel("WF Net SNR", fontsize=8)
            ax_snr.set_title(
                f"WF SNR={st_info['active_snr']:.2f} | BIC={st_info['bic_gain']:.1f} | step_t={st_info['step_snr']:.1f}",
                fontsize=9,
            )
            ax_snr.grid(True, alpha=0.3)

            # 右列：窄带 IQ 包络与 erf 拟合
            ax_iq = fig.add_subplot(gs[1 + row_i, 2])
            tr = env_traces.get(idx)
            if tr is not None and "t" in tr:
                fit_tag = "FIT OK" if tr.get("fit_ok") else "FALLBACK (spec_dt)"
                if tr["mode"] == "single":
                    ax_iq.plot(tr["t"], tr["env"], color="tab:purple", alpha=0.65, linewidth=0.9, label="IQ env")
                    if tr.get("fit_ok") and "fit_curve" in tr:
                        ax_iq.plot(tr["t"], tr["fit_curve"], color="black", linewidth=1.5, label="erf fit")
                    ax_iq.axvline(
                        tr["t_event"],
                        color="red",
                        linestyle="--",
                        linewidth=1.2,
                        label=f"t={tr['t_event']:.4f}±{tr['err_event']*1e3:.2f}ms",
                    )
                elif tr["mode"] == "pair":
                    ax_iq.plot(tr["t"], tr["env_p"], color="tab:red", alpha=0.6, linewidth=0.9, label="Parent")
                    ax_iq.plot(tr["t"], tr["env_d"], color="tab:green", alpha=0.6, linewidth=0.9, label="Daughter")
                    if tr.get("fit_ok"):
                        ax_iq.plot(tr["t"], tr["fit_p"], color="darkred", linewidth=1.5)
                        ax_iq.plot(tr["t"], tr["fit_d"], color="darkgreen", linewidth=1.5)
                    ax_iq.axvline(
                        tr["t_event"],
                        color="black",
                        linestyle="--",
                        linewidth=1.2,
                        label=f"t0={tr['t_event']:.4f}±{tr['err_event']*1e3:.2f}ms",
                    )
                ax_iq.legend(fontsize=8, loc="best")
                ax_iq.set_title(f"IQ [{fit_tag}] | exist_time={p['exist_time']:.4f} s", fontsize=9)
            else:
                ax_iq.text(
                    0.5,
                    0.5,
                    "Skipped IQ fit\n(stable or valid=0)",
                    ha="center",
                    va="center",
                    transform=ax_iq.transAxes,
                )
                ax_iq.set_title(f"exist_time={p['exist_time']:.4f} s", fontsize=9)
            ax_iq.set_xlabel("Time (s)", fontsize=8)
            ax_iq.grid(True, alpha=0.3)

    if output_path:
        fig.savefig(output_path, dpi=150)
        print(f"诊断图已保存至: {output_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Single-injection decay_analyzer diagnostic tool (Real Step 2 + 20 kHz)")
    parser.add_argument("--npz", required=True, help="Path to *_spectrogram.npz")
    parser.add_argument("--data-dir", required=True, help="Directory containing raw .data files (or path to a .data file)")
    parser.add_argument("--prefix", default="", help="Optional .data filename prefix (e.g. PY82ch1 / PY84ch1)")
    parser.add_argument("--span-khz", type=float, default=20.0, help="Local waterfall frequency span in kHz (default: 20)")
    parser.add_argument("--peak-idx", type=int, nargs="*", default=None, help="Optional peak indices to inspect")
    parser.add_argument("--output", default="", help="Optional output PNG path")
    parser.add_argument("--no-show", action="store_true", help="Do not open interactive matplotlib window")
    parser.add_argument("--wf-snr", type=float, default=2.0, help="min_waterfall_frame_snr threshold")
    parser.add_argument("--bic", type=float, default=15.0, help="min_bic_gain threshold")
    args = parser.parse_args()

    data_dir, prefix = _resolve_data_dir_and_prefix(args.data_dir, args.npz, args.prefix)
    npz_name = os.path.basename(args.npz)

    # 传入推断出的 prefix（兼容 parse_injection_filename 接受或不接受 prefix 参数的两种签名）
    try:
        parsed = parse_injection_filename(npz_name, prefix=prefix)
    except TypeError:
        parsed = parse_injection_filename(npz_name)

    if parsed is None:
        raise ValueError(f"无法解析注入文件名: {args.npz} (prefix={prefix})")

    print(f"[INFO] Resolved data_dir={data_dir} | prefix={prefix} | seq_curr={parsed.seq_curr}")

    freqs, times, psd_raw, pure_log, log_base = load_npz_and_reconstruct(args.npz)
    cfg = DecayAnalyzerConfig(min_waterfall_frame_snr=args.wf_snr, min_bic_gain=args.bic)
    cache = PreprocessingCache(data_dir=data_dir, prefix=prefix, max_size=3)

    try:
        peaks, diag = analyze_injection_peaks(
            parsed=parsed,
            freqs=freqs,
            pure_signal_log=pure_log,
            psd_arrays_raw=psd_raw,
            times_arr=times,
            log_baseline=log_base,
            cache=cache,
            cfg=cfg,
            return_diagnostics=True,
        )
    finally:
        cache.close_all()

    print_summary_table(peaks, diag)
    plot_diagnostics(
        args.npz,
        freqs,
        psd_raw,
        log_base,
        peaks,
        diag,
        span_khz=args.span_khz,
        manual_indices=args.peak_idx,
        output_path=args.output,
        show=not args.no_show,
    )

if __name__ == "__main__":
    main()
