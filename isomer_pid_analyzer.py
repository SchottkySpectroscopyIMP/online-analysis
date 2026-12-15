#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Isomer & Ground-State Particle Identification (PID) GUI
- Fast chunked/local-window CSV loading for large datasets
- Real-time interactive ColorBar mapping (Exist Time) with min/max spinboxes
- Pair connection lines (exist_state == 1 -> exist_state == 2 for pair_num != 0)
- Multi-condition Event Filter (is_stable, pair_num, exist_state) synced to Scatter, Histograms, ROI & EM
- Direct manual tagging of Filtered + ROI points for precise isomer/GS labeling
- Supports both 1-Component (Single Ion) and 2-Component (GS + Isomer) Multi-Block Joint EM analysis
"""

import sys
import os
import re
import ast
import platform
import warnings
import numpy as np
import pandas as pd

import pyqtgraph as pg
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QPushButton, QMessageBox, QDoubleSpinBox, QLineEdit, QFileDialog,
    QLabel, QGroupBox, QComboBox, QCheckBox, QTextEdit,
    QStatusBar, QSplitter, QScrollArea, QFrame, QSizePolicy
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont

from sklearn.mixture import GaussianMixture

import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar

warnings.filterwarnings('ignore', category=UserWarning, module='joblib')
warnings.filterwarnings('ignore', message='.*Could not find the number of physical cores.*')


def extract_nuclide_core(ion_str):
    """Extract nuclide + charge core name, e.g. '195Os76(1)+' -> '195Os76'."""
    s = str(ion_str).strip()
    m = re.match(r'^(\d+[A-Za-z]+\d+)', s)
    return m.group(1) if m else s


def parse_half_life_seconds(val):
    """Parse half-life value (float in s or string with unit like '47 s', '6.5 m', '730 us') to seconds."""
    if pd.isna(val):
        return None
    if isinstance(val, (int, float, np.number)):
        v = float(val)
        return v if v > 0 else None
    s = str(val).strip()
    if not s or s.lower() in ('nan', 'none', 'stable', 'inf'):
        return None
    m = re.match(r'^([0-9.eE+-]+)\s*([a-zA-Z]*)$', s)
    if not m:
        return None
    num = float(m.group(1))
    unit = m.group(2).lower()
    scale = {
        '': 1.0, 's': 1.0, 'sec': 1.0,
        'ms': 1e-3, 'us': 1e-6, 'ns': 1e-9,
        'm': 60.0, 'min': 60.0,
        'h': 3600.0, 'hr': 3600.0,
        'd': 86400.0, 'y': 31557600.0
    }.get(unit, 1.0)
    return num * scale if num > 0 else None


def attach_file_index(df_subset):
    """Extract numeric file index from 'filename' column only for the active subset."""
    if 'file_idx' in df_subset.columns and not df_subset['file_idx'].isna().any():
        return df_subset
    out = df_subset.copy()
    if 'filename' in out.columns:
        extracted = out['filename'].astype(str).str.extract(r'_(\d{3,6})(?:-\d+)?_trigger')[0]
        idx_num = pd.to_numeric(extracted, errors='coerce')
        if idx_num.isna().any():
            fallback = pd.Series(np.arange(len(out)), index=out.index)
            idx_num = idx_num.fillna(fallback)
        out['file_idx'] = idx_num.astype(int)
    else:
        out['file_idx'] = np.arange(len(out), dtype=int)
    return out


def run_physics_constrained_em(sub_df, f_iso_ref, f_gs_ref, iso_name, gs_name,
                               t_half_iso_lab=3.0, t_half_gs_lab=2184.0,
                               pid_mode=0, n_components=2):
    """
    Physics-Constrained EM Classifier supporting 1-Component (Single Ion) or 2-Component (GS + Isomer).
    """
    sub = sub_df.sort_values('file_idx').reset_index(drop=True).copy()
    n = len(sub)
    f_raw = sub['peak_pos'].values.astype(float)
    f_errs = sub['err_pos'].values.astype(float) if 'err_pos' in sub.columns else np.full(n, 25.0)
    h_vals = np.maximum(sub['height_ion'].values.astype(float), 1e-3)
    log_h = np.log(h_vals)
    t_exist = np.maximum(sub['exist_time'].values.astype(float), 0.0)
    is_stable = sub['is_stable_bool'].values
    f_idxs = sub['file_idx'].values.astype(float)

    # 1. Per-event observation window inference
    t_win = np.full(n, np.nan)
    t_win[is_stable] = t_exist[is_stable]
    t_win_series = pd.Series(t_win).ffill().bfill()
    fallback_t = float(np.median(t_exist[is_stable])) if np.any(is_stable) else 4.902
    T_win_i = t_win_series.fillna(fallback_t).values

    # 2. Double-ion pileup flags only
    q85_h = pd.Series(h_vals).rolling(30, min_periods=1, center=True).quantile(0.85).values
    is_double = h_vals > 2.2 * np.maximum(q85_h, 1e-3)
    clean_mask = ~is_double
    if clean_mask.sum() < 4:
        clean_mask = np.ones(n, dtype=bool)

    sub['is_double_ion'] = is_double
    sub['is_clean_single'] = clean_mask

    # 3. Smooth intra-block baseline drift removal
    f_base = np.array([float(f_iso_ref), float(f_gs_ref)], dtype=float)
    q_track = 0.50 if n_components == 1 else 0.65

    if n >= 120 and (f_idxs.max() - f_idxs.min()) > 80:
        win_q = min(220, max(60, n // 6))
        s_clean = pd.Series(np.where(clean_mask, f_raw, np.nan))
        roll_q = s_clean.rolling(win_q, min_periods=15, center=True).quantile(q_track).ffill().bfill()
        smooth_drift = roll_q.rolling(max(25, win_q // 3), min_periods=1, center=True).mean().values
        drift_curve = smooth_drift - np.median(smooth_drift)
        slope = float((drift_curve[-1] - drift_curve[0]) / max(f_idxs[-1] - f_idxs[0], 1.0))
    elif n >= 30 and (f_idxs.max() - f_idxs.min()) > 20:
        x_c = f_idxs[clean_mask]
        y_c = f_raw[clean_mask]
        x_mid = float(np.median(x_c))
        dx = x_c - x_mid
        denom = float(np.sum(dx ** 2))
        if denom > 1e-6:
            slope = float(np.sum(dx * (y_c - np.mean(y_c))) / denom)
            max_slope = 300.0 / max(float(f_idxs.max() - f_idxs.min()), 1.0)
            slope = float(np.clip(slope, -max_slope, max_slope))
        else:
            slope = 0.0
        drift_curve = slope * (f_idxs - x_mid)
    else:
        slope = 0.0
        drift_curve = np.zeros(n, dtype=float)

    f_vals = f_raw - drift_curve
    sub['peak_pos_corr'] = f_vals
    sub['drift_corr'] = drift_curve

    f_c = f_vals[clean_mask]
    e_c = f_errs[clean_mask]
    lh_c = log_h[clean_mask]

    # ==================== 1-Component (Single Ion) Branch ====================
    if n_components == 1:
        sigma_ring = float(np.clip(np.std(f_c), 20.0, 400.0))
        delta_shift = float(np.median(f_c) - f_base[1])
        for _ in range(25):
            inv_var = 1.0 / (sigma_ring ** 2 + e_c ** 2)
            delta_shift = float(np.sum(inv_var * (f_c - f_base[1])) / max(np.sum(inv_var), 1e-12))
            sq_res = (f_c - (f_base[1] + delta_shift)) ** 2 - e_c ** 2
            sigma_ring = float(np.sqrt(np.clip(np.mean(sq_res), 15.0 ** 2, 450.0 ** 2)))

        sub['prob_isomer'] = 0.0
        sub['prob_gs'] = 1.0
        sub['pred_ion'] = gs_name

        params = {
            'n_components': 1,
            'delta_shift': delta_shift,
            'slope': slope,
            'mu_iso': f_base[1] + delta_shift,
            'mu_gs': f_base[1] + delta_shift,
            'delta_f_theo': 0.0,
            'sigma_ring': sigma_ring,
            'pi_iso': 0.0,
            'pi_gs': 1.0,
            't_half_iso_fit': np.nan,
            'h_iso_med': float(np.exp(np.median(lh_c))),
            'h_gs_med': float(np.exp(np.median(lh_c))),
            'pid_mode': pid_mode,
            'iso_name': gs_name,
            'gs_name': gs_name
        }
        return sub, params

    # ==================== 2-Component (GS + Isomer) Branch ====================
    use_height = (pid_mode == 2)
    use_lifetime = (pid_mode in (1, 2))
    delta_f_theo = abs(f_base[1] - f_base[0])

    f_med_c = float(np.median(f_c))
    shift_center = f_med_c - 0.5 * (f_base[0] + f_base[1])
    shift_grid = np.linspace(shift_center - 650.0, shift_center + 650.0, 87)
    pi_grid = [0.20, 0.45, 0.70]
    sig_init_grid = [max(delta_f_theo * 0.28, 75.0), max(delta_f_theo * 0.38, 115.0)]

    best_ll = -np.inf
    delta_shift = shift_center
    sigma_ring = sig_init_grid[1]
    pi = np.array([0.45, 0.55], dtype=float)

    for s_try in sig_init_grid:
        var_c = s_try ** 2 + e_c ** 2
        norm_const = -0.5 * np.log(2.0 * np.pi * var_c)
        for d_try in shift_grid:
            ll_0 = norm_const - 0.5 * ((f_c - (f_base[0] + d_try)) ** 2) / var_c
            ll_1 = norm_const - 0.5 * ((f_c - (f_base[1] + d_try)) ** 2) / var_c
            for p0 in pi_grid:
                m_max = np.maximum(np.log(p0) + ll_0, np.log(1.0 - p0) + ll_1)
                total_ll = float(np.sum(m_max + np.log(
                    np.exp(np.log(p0) + ll_0 - m_max) + np.exp(np.log(1.0 - p0) + ll_1 - m_max)
                )))
                if total_ll > best_ll:
                    best_ll = total_ll
                    delta_shift = float(d_try)
                    sigma_ring = float(s_try)
                    pi = np.array([p0, 1.0 - p0], dtype=float)

    h_q75 = float(np.percentile(lh_c, 75))
    h_q35 = float(np.percentile(lh_c, 35))
    mu_lh = np.array([h_q75, h_q35], dtype=float)
    sig_lh = np.array([0.45, 0.35], dtype=float)

    init_hl_iso = float(np.clip(t_half_iso_lab, 0.2, 60.0))
    lam_iso = np.log(2.0) / init_hl_iso
    lam_gs = np.log(2.0) / max(float(t_half_gs_lab), 10.0)

    max_sigma = float(np.clip(delta_f_theo * 0.52, 95.0, 320.0))

    for _ in range(120):
        log_life = np.zeros((n, 2), dtype=float)
        decay_valid = ~is_stable
        stable_valid = is_stable

        if use_lifetime:
            log_life[decay_valid, 0] = np.log(lam_iso + 1e-15) - lam_iso * t_exist[decay_valid]
            log_life[decay_valid, 1] = np.log(lam_gs + 1e-15) - lam_gs * t_exist[decay_valid]
            log_life[stable_valid, 0] = -lam_iso * T_win_i[stable_valid]
            log_life[stable_valid, 1] = -lam_gs * T_win_i[stable_valid]

        log_prob = np.zeros((n, 2), dtype=float)
        for k in range(2):
            mu_k = f_base[k] + delta_shift
            var_f = sigma_ring ** 2 + f_errs ** 2
            log_f = -0.5 * (np.log(2.0 * np.pi * var_f) + (f_vals - mu_k) ** 2 / var_f)
            log_h_lik = (
                -0.5 * (np.log(2.0 * np.pi * sig_lh[k] ** 2) + ((log_h - mu_lh[k]) / sig_lh[k]) ** 2)
                if use_height else 0.0
            )
            log_prob[:, k] = np.log(pi[k] + 1e-12) + log_f + log_h_lik + log_life[:, k]

        log_prob -= log_prob.max(axis=1, keepdims=True)
        resp = np.exp(log_prob)
        resp /= np.maximum(resp.sum(axis=1, keepdims=True), 1e-30)

        r_c = resp[clean_mask]

        pi = np.clip(r_c.mean(axis=0), 0.01, 0.99)
        pi /= pi.sum()

        inv_var = 1.0 / (sigma_ring ** 2 + e_c ** 2)
        num = np.sum(
            r_c[:, 0] * inv_var * (f_c - f_base[0]) +
            r_c[:, 1] * inv_var * (f_c - f_base[1])
        )
        den = np.sum((r_c[:, 0] + r_c[:, 1]) * inv_var)
        delta_shift = float(num / max(den, 1e-12))

        sq_res = (
            r_c[:, 0] * ((f_c - (f_base[0] + delta_shift)) ** 2 - e_c ** 2) +
            r_c[:, 1] * ((f_c - (f_base[1] + delta_shift)) ** 2 - e_c ** 2)
        )
        sigma_ring = float(np.sqrt(np.clip(np.mean(sq_res), 30.0 ** 2, max_sigma ** 2)))

        if use_height:
            for k in range(2):
                w_k = r_c[:, k]
                w_sum = max(float(np.sum(w_k)), 1e-6)
                mu_lh[k] = float(np.sum(w_k * lh_c) / w_sum)
                sig_lh[k] = float(np.sqrt(np.clip(np.sum(w_k * (lh_c - mu_lh[k]) ** 2) / w_sum, 0.15 ** 2, 1.2 ** 2)))

        if use_lifetime:
            dec_c = decay_valid & clean_mask
            stb_c = stable_valid & clean_mask
            n_dec_iso = float(np.sum(resp[dec_c, 0]))
            exposure_iso = float(np.sum(resp[dec_c, 0] * t_exist[dec_c]) + np.sum(resp[stb_c, 0] * T_win_i[stb_c]))
            if n_dec_iso > 1.0 and exposure_iso > 0.1:
                lam_est = n_dec_iso / exposure_iso
                t_hl_est = float(np.clip(np.log(2.0) / lam_est, 0.25, 60.0))
                lam_iso = np.log(2.0) / t_hl_est

    sub['prob_isomer'] = resp[:, 0]
    sub['prob_gs'] = resp[:, 1]
    sub['pred_ion'] = np.where(resp[:, 0] >= 0.5, iso_name, gs_name)

    params = {
        'n_components': 2,
        'delta_shift': delta_shift,
        'slope': slope,
        'mu_iso': f_base[0] + delta_shift,
        'mu_gs': f_base[1] + delta_shift,
        'delta_f_theo': delta_f_theo,
        'sigma_ring': sigma_ring,
        'pi_iso': float(pi[0]),
        'pi_gs': float(pi[1]),
        't_half_iso_fit': float(np.log(2.0) / lam_iso) if use_lifetime else np.nan,
        'h_iso_med': float(np.exp(mu_lh[0])),
        'h_gs_med': float(np.exp(mu_lh[1])),
        'pid_mode': pid_mode,
        'iso_name': iso_name,
        'gs_name': gs_name
    }
    return sub, params


class IsomerPIDAnalyzerGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Isomer & Ground-State PID Analyzer (Pair Lines + Filter + Multi-Block EM)")
        self.resize(2480, 1780)
        self.apply_global_font()

        self.df_data = None
        self.df_ref = None
        self.files_loaded = False
        self.roi = None
        self.scatter = None
        self.decay_scatter = None
        self.pair_curve_item = None
        self.ref_lines_and_texts = []
        self.label_items = []
        self.dynamic_labels = []
        self.last_analyzed_df = None
        self.last_analysis_meta = None
        self.ion_group_map = {}
        self.current_view_x = (0.0, 1.0)
        self.pg_cmap = pg.colormap.getFromMatplotlib('viridis')

        self.init_ui()

    def apply_global_font(self):
        curr_system = platform.system()
        if curr_system == 'Windows':
            font_family = ['Consolas', 'Microsoft YaHei UI', 'Courier New']
        elif curr_system == 'Darwin':
            font_family = ['Menlo', 'Monaco', 'PingFang SC', 'Heiti SC']
        else:
            font_family = ['Ubuntu Mono', 'DejaVu Sans Mono', 'Noto Sans CJK SC', 'WenQuanYi Zen Hei']
        font = QFont()
        font.setFamilies(font_family)
        font.setPointSize(9)
        QApplication.instance().setFont(font)

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(4, 4, 4, 4)

        main_splitter = QSplitter(Qt.Horizontal)
        main_splitter.setHandleWidth(6)
        main_layout.addWidget(main_splitter)

        # ==================== Left Area: Vertical Splitter (Top & Bottom) ====================
        left_vsplitter = QSplitter(Qt.Vertical)
        left_vsplitter.setHandleWidth(6)
        main_splitter.addWidget(left_vsplitter)

        # --- Top Panel: Local PyQtGraph Scatter + Histograms + Summary ---
        top_panel = QWidget()
        top_layout = QVBoxLayout(top_panel)
        top_layout.setContentsMargins(2, 2, 2, 2)
        top_layout.setSpacing(4)

        self.win_pg = pg.GraphicsLayoutWidget()
        top_layout.addWidget(self.win_pg, stretch=5)

        self.p_main = self.win_pg.addPlot(row=0, col=0)
        self.p_main.showGrid(x=True, y=True, alpha=0.3)
        self.p_main.setLabel('left', 'Height Ion')
        self.p_main.setTitle("Local Spectrum & ROI Selection (Red circle = Decay; Grey line = Paired state 1 -> 2)")

        self.p_hist_y = self.win_pg.addPlot(row=0, col=1)
        self.p_hist_y.setFixedWidth(120)
        self.p_hist_y.setYLink(self.p_main)
        self.p_hist_y.getAxis('left').setStyle(showValues=False)

        self.p_hist_x = self.win_pg.addPlot(row=1, col=0)
        self.p_hist_x.setFixedHeight(100)
        self.p_hist_x.setXLink(self.p_main)
        self.p_hist_x.setLabel('bottom', 'Peak Position / Frequency', units='Hz')
        self.p_hist_x.setLabel('left', 'Count')

        self.v_line = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen(color='white', style=Qt.DotLine))
        self.h_line = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen(color='white', style=Qt.DotLine))
        self.p_main.addItem(self.v_line, ignoreBounds=True)
        self.p_main.addItem(self.h_line, ignoreBounds=True)
        self.p_main.scene().sigMouseMoved.connect(self.on_mouse_moved)

        self.text_summary = QTextEdit()
        self.text_summary.setReadOnly(True)
        self.text_summary.setFixedHeight(92)
        self.text_summary.setPlaceholderText("Multi-block EM fitting summary & event counts will appear here...")
        top_layout.addWidget(self.text_summary, stretch=1)

        left_vsplitter.addWidget(top_panel)

        # --- Bottom Panel: Multi-Block Analysis Plot ---
        bottom_panel = QWidget()
        bottom_layout = QVBoxLayout(bottom_panel)
        bottom_layout.setContentsMargins(2, 2, 2, 2)
        bottom_layout.setSpacing(2)

        self.mpl_fig = Figure(figsize=(12, 6.4), dpi=110)
        self.mpl_canvas = FigureCanvas(self.mpl_fig)
        self.mpl_toolbar = NavigationToolbar(self.mpl_canvas, bottom_panel)
        bottom_layout.addWidget(self.mpl_toolbar)
        bottom_layout.addWidget(self.mpl_canvas, stretch=1)

        left_vsplitter.addWidget(bottom_panel)

        left_vsplitter.setStretchFactor(0, 1)
        left_vsplitter.setStretchFactor(1, 1)
        left_vsplitter.setSizes([450, 520])

        # ==================== Right Panel: Scrollable Controls ====================
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setMinimumWidth(450)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        control_container = QWidget()
        right_layout = QVBoxLayout(control_container)
        right_layout.setContentsMargins(6, 4, 8, 6)
        right_layout.setSpacing(6)
        scroll_area.setWidget(control_container)
        main_splitter.addWidget(scroll_area)

        main_splitter.setStretchFactor(0, 3)
        main_splitter.setStretchFactor(1, 1)
        main_splitter.setSizes([1190, 480])

        def _setup_combo(cb):
            cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(12)
            cb.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        def _setup_spin(sp, lo, hi, dec, step, val=None):
            sp.setRange(lo, hi)
            sp.setDecimals(dec)
            sp.setSingleStep(step)
            if val is not None:
                sp.setValue(val)
            sp.setMinimumWidth(90)
            sp.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        # --- Group 1: Data & Reference Files ---
        file_group = QGroupBox("1. Data & Reference Files (Fast Local Load)")
        file_layout = QGridLayout()
        file_layout.setVerticalSpacing(4)
        file_layout.setHorizontalSpacing(6)
        file_layout.setColumnStretch(0, 0)
        file_layout.setColumnStretch(1, 1)

        self.btn_refFile = QPushButton("Ref. file")
        self.linedit_refFile = QLineEdit()
        self.linedit_refFile.setReadOnly(True)
        self.linedit_refFile.setPlaceholderText("1st: Select ref .csv (auto-loads ions) ...")
        file_layout.addWidget(self.btn_refFile, 0, 0)
        file_layout.addWidget(self.linedit_refFile, 0, 1)

        self.btn_dataFile = QPushButton("Data file")
        self.linedit_dataFile = QLineEdit()
        self.linedit_dataFile.setReadOnly(True)
        self.linedit_dataFile.setPlaceholderText("2nd: Select data .csv ...")
        file_layout.addWidget(self.btn_dataFile, 1, 0)
        file_layout.addWidget(self.linedit_dataFile, 1, 1)

        self.cb_fast_local_load = QCheckBox("Load local freq window only (Fast for huge CSV)")
        self.cb_fast_local_load.setChecked(True)
        file_layout.addWidget(self.cb_fast_local_load, 2, 0, 1, 2)

        load_range_row = QHBoxLayout()
        self.spin_load_fmin = QDoubleSpinBox()
        _setup_spin(self.spin_load_fmin, 0.0, 2e9, 1, 500.0, val=306032000.0)
        self.spin_load_fmax = QDoubleSpinBox()
        _setup_spin(self.spin_load_fmax, 0.0, 2e9, 1, 500.0, val=306039000.0)
        load_range_row.addWidget(QLabel("Min:"))
        load_range_row.addWidget(self.spin_load_fmin)
        load_range_row.addWidget(QLabel("Max:"))
        load_range_row.addWidget(self.spin_load_fmax)
        file_layout.addLayout(load_range_row, 3, 0, 1, 2)

        self.btn_loadFiles = QPushButton("Load Data File")
        self.btn_loadFiles.setStyleSheet("font-weight: bold; padding: 4px;")
        file_layout.addWidget(self.btn_loadFiles, 4, 0, 1, 2)

        file_layout.addWidget(QLabel("More ref.:"), 5, 0)
        self.linedit_refIons = QLineEdit()
        self.linedit_refIons.setPlaceholderText("{'209Bi80(0)+': [306035291.89, 383, 129.56]}")
        file_layout.addWidget(self.linedit_refIons, 5, 1)

        self.btn_addRef = QPushButton("Add / Update Ref.")
        file_layout.addWidget(self.btn_addRef, 6, 0, 1, 2)

        # Exist Time ColorBar Range Control (Fixed live synchronization)
        t_ctrl_row = QHBoxLayout()
        self.spin_t_min = QDoubleSpinBox()
        _setup_spin(self.spin_t_min, -1e6, 1e6, 3, 0.1, val=0.0)
        self.spin_t_max = QDoubleSpinBox()
        _setup_spin(self.spin_t_max, -1e6, 1e6, 3, 0.1, val=5.0)
        t_ctrl_row.addWidget(QLabel("Exist Time min:"))
        t_ctrl_row.addWidget(self.spin_t_min)
        t_ctrl_row.addWidget(QLabel("max:"))
        t_ctrl_row.addWidget(self.spin_t_max)
        file_layout.addLayout(t_ctrl_row, 7, 0, 1, 2)

        file_group.setLayout(file_layout)
        right_layout.addWidget(file_group)

        # --- Group 2: Local View Selection ---
        nav_group = QGroupBox("2. Local View Selection (Ion / Harmonic / Freq)")
        nav_layout = QGridLayout()
        nav_layout.setVerticalSpacing(4)
        nav_layout.setHorizontalSpacing(6)
        nav_layout.setColumnStretch(0, 0)
        nav_layout.setColumnStretch(1, 1)

        nav_layout.addWidget(QLabel("Ion / Nuclide:"), 0, 0)
        self.combo_ion = QComboBox()
        self.combo_ion.setEditable(True)
        self.combo_ion.setInsertPolicy(QComboBox.NoInsert)
        self.combo_ion.completer().setFilterMode(Qt.MatchContains)
        self.combo_ion.completer().setCaseSensitivity(Qt.CaseInsensitive)
        _setup_combo(self.combo_ion)
        nav_layout.addWidget(self.combo_ion, 0, 1)

        nav_layout.addWidget(QLabel("Harmonic (h):"), 1, 0)
        self.combo_harmonic = QComboBox()
        _setup_combo(self.combo_harmonic)
        nav_layout.addWidget(self.combo_harmonic, 1, 1)

        nav_layout.addWidget(QLabel("Half-Span (Hz):"), 2, 0)
        self.spin_half_span = QDoubleSpinBox()
        _setup_spin(self.spin_half_span, 50.0, 1e7, 1, 100.0, val=1500.0)
        nav_layout.addWidget(self.spin_half_span, 2, 1)

        self.btn_zoom_ion = QPushButton("Zoom to Selected Ion")
        nav_layout.addWidget(self.btn_zoom_ion, 3, 0, 1, 2)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setFrameShadow(QFrame.Sunken)
        nav_layout.addWidget(sep, 4, 0, 1, 2)

        nav_layout.addWidget(QLabel("View Freq Min:"), 5, 0)
        self.spin_view_fmin = QDoubleSpinBox()
        _setup_spin(self.spin_view_fmin, 0.0, 2e9, 2, 100.0)
        nav_layout.addWidget(self.spin_view_fmin, 5, 1)

        nav_layout.addWidget(QLabel("View Freq Max:"), 6, 0)
        self.spin_view_fmax = QDoubleSpinBox()
        _setup_spin(self.spin_view_fmax, 0.0, 2e9, 2, 100.0)
        nav_layout.addWidget(self.spin_view_fmax, 6, 1)

        zoom_btn_row = QHBoxLayout()
        self.btn_zoom_freq = QPushButton("Zoom Freq Range")
        self.btn_reset_view = QPushButton("Full Loaded View")
        zoom_btn_row.addWidget(self.btn_zoom_freq)
        zoom_btn_row.addWidget(self.btn_reset_view)
        nav_layout.addLayout(zoom_btn_row, 7, 0, 1, 2)

        nav_group.setLayout(nav_layout)
        right_layout.addWidget(nav_group)

        # --- Group 3: Event Filter, Pair Lines & Manual ROI Tagging ---
        filter_group = QGroupBox("3. Event Filter, Pair Lines & Manual ROI Tagging")
        filter_layout = QGridLayout()
        filter_layout.setVerticalSpacing(4)
        filter_layout.setHorizontalSpacing(6)
        filter_layout.setColumnStretch(0, 0)
        filter_layout.setColumnStretch(1, 1)

        top_opts_row = QHBoxLayout()
        self.cb_show_pairs = QCheckBox("Show Pair Lines (state 1 -> 2)")
        self.cb_show_pairs.setChecked(True)
        self.cb_show_roi = QCheckBox("Enable Manual ROI Box (Red)")
        self.cb_show_roi.setChecked(True)
        top_opts_row.addWidget(self.cb_show_pairs)
        top_opts_row.addWidget(self.cb_show_roi)
        filter_layout.addLayout(top_opts_row, 0, 0, 1, 2)

        filter_layout.addWidget(QLabel("Filter is_stable:"), 1, 0)
        self.combo_filter_stable = QComboBox()
        self.combo_filter_stable.addItems([
            "All (TRUE & FALSE)",
            "FALSE only (Decayed / Short-lived)",
            "TRUE only (Survived full window)"
        ])
        _setup_combo(self.combo_filter_stable)
        filter_layout.addWidget(self.combo_filter_stable, 1, 1)

        filter_layout.addWidget(QLabel("Filter pair_num:"), 2, 0)
        self.combo_filter_pair = QComboBox()
        self.combo_filter_pair.addItems([
            "All (Paired & Unpaired)",
            "Paired only (pair_num != 0)",
            "Unpaired only (pair_num == 0)"
        ])
        _setup_combo(self.combo_filter_pair)
        filter_layout.addWidget(self.combo_filter_pair, 2, 1)

        filter_layout.addWidget(QLabel("Filter exist_state:"), 3, 0)
        self.combo_filter_state = QComboBox()
        self.combo_filter_state.addItems([
            "All states (0, 1, 2)",
            "state == 1 (Pre-decay / Left end)",
            "state == 2 (Post-decay / Right end)",
            "state == 0 (Single unbroken)",
            "state in {1, 2} (Decay chain states)"
        ])
        _setup_combo(self.combo_filter_state)
        filter_layout.addWidget(self.combo_filter_state, 3, 1)

        filter_btn_row = QHBoxLayout()
        self.lbl_filter_count = QLabel("Visible: 0 / 0")
        self.lbl_filter_count.setStyleSheet("color: #2ca02c; font-weight: bold;")
        self.btn_reset_filters = QPushButton("Reset Filters")
        filter_btn_row.addWidget(self.lbl_filter_count)
        filter_btn_row.addStretch(1)
        filter_btn_row.addWidget(self.btn_reset_filters)
        filter_layout.addLayout(filter_btn_row, 4, 0, 1, 2)

        sep_tag = QFrame()
        sep_tag.setFrameShape(QFrame.HLine)
        sep_tag.setFrameShadow(QFrame.Sunken)
        filter_layout.addWidget(sep_tag, 5, 0, 1, 2)

        filter_layout.addWidget(QLabel("Manual Tag Ion:"), 6, 0)
        self.combo_manual_tag_ion = QComboBox()
        self.combo_manual_tag_ion.setEditable(True)
        _setup_combo(self.combo_manual_tag_ion)
        filter_layout.addWidget(self.combo_manual_tag_ion, 6, 1)

        tag_btn_row = QHBoxLayout()
        self.btn_tag_filtered_roi = QPushButton("Tag Filtered ROI Directly")
        self.btn_tag_filtered_roi.setStyleSheet("background-color: #2ca02c; color: white; font-weight: bold; padding: 4px;")
        self.btn_clear_roi_tags = QPushButton("Clear ROI Tags")
        tag_btn_row.addWidget(self.btn_tag_filtered_roi)
        tag_btn_row.addWidget(self.btn_clear_roi_tags)
        filter_layout.addLayout(tag_btn_row, 7, 0, 1, 2)

        filter_group.setLayout(filter_layout)
        right_layout.addWidget(filter_group)

        # --- Group 4: ROI Box Bounds & Multi-Block EM Analysis ---
        pid_group = QGroupBox("4. ROI Bounds & Multi-Block EM Analysis")
        pid_layout = QGridLayout()
        pid_layout.setVerticalSpacing(4)
        pid_layout.setHorizontalSpacing(6)
        pid_layout.setColumnStretch(0, 0)
        pid_layout.setColumnStretch(1, 1)

        pid_layout.addWidget(QLabel("ROI Freq Start:"), 0, 0)
        self.spin_x0 = QDoubleSpinBox()
        _setup_spin(self.spin_x0, 0.0, 2e9, 2, 10.0)
        pid_layout.addWidget(self.spin_x0, 0, 1)

        pid_layout.addWidget(QLabel("ROI Freq End:"), 1, 0)
        self.spin_x1 = QDoubleSpinBox()
        _setup_spin(self.spin_x1, 0.0, 2e9, 2, 10.0)
        pid_layout.addWidget(self.spin_x1, 1, 1)

        pid_layout.addWidget(QLabel("ROI Height Start:"), 2, 0)
        self.spin_y0 = QDoubleSpinBox()
        _setup_spin(self.spin_y0, -100.0, 1e6, 3, 0.5)
        pid_layout.addWidget(self.spin_y0, 2, 1)

        pid_layout.addWidget(QLabel("ROI Height End:"), 3, 0)
        self.spin_y1 = QDoubleSpinBox()
        _setup_spin(self.spin_y1, -100.0, 1e6, 3, 1.0)
        pid_layout.addWidget(self.spin_y1, 3, 1)

        pid_layout.addWidget(QLabel("Components (N):"), 4, 0)
        self.combo_n_components = QComboBox()
        self.combo_n_components.addItems([
            "1 Component (Single Ion)",
            "2 Components (GS + Isomer)"
        ])
        self.combo_n_components.setCurrentIndex(1)
        _setup_combo(self.combo_n_components)
        pid_layout.addWidget(self.combo_n_components, 4, 1)

        pid_layout.addWidget(QLabel("PID Model Mode:"), 5, 0)
        self.combo_pid_mode = QComboBox()
        self.combo_pid_mode.addItems([
            "Freq-Dominant 1D EM (Equal-Lifetime / Bimodal)",
            "Freq + Lifetime EM (Short-Lived Isomer, No Height)",
            "3D Joint EM (Freq + Height + Lifetime)"
        ])
        _setup_combo(self.combo_pid_mode)
        pid_layout.addWidget(self.combo_pid_mode, 5, 1)

        pid_layout.addWidget(QLabel("Target / GS Ion:"), 6, 0)
        self.edit_gs_name = QLineEdit("209Bi80(0)+")
        pid_layout.addWidget(self.edit_gs_name, 6, 1)

        pid_layout.addWidget(QLabel("GS Ref Freq (Hz):"), 7, 0)
        self.spin_gs_freq = QDoubleSpinBox()
        _setup_spin(self.spin_gs_freq, 0.0, 2e9, 3, 1.0, val=306035291.889)
        pid_layout.addWidget(self.spin_gs_freq, 7, 1)

        pid_layout.addWidget(QLabel("GS Lab T1/2 (s):"), 8, 0)
        self.spin_gs_hl = QDoubleSpinBox()
        _setup_spin(self.spin_gs_hl, 0.01, 1e8, 2, 1.0, val=28.14)
        pid_layout.addWidget(self.spin_gs_hl, 8, 1)

        pid_layout.addWidget(QLabel("Isomer (Low f):"), 9, 0)
        self.edit_iso_name = QLineEdit("209Bi80(1)+")
        pid_layout.addWidget(self.edit_iso_name, 9, 1)

        pid_layout.addWidget(QLabel("Iso Ref Freq (Hz):"), 10, 0)
        self.spin_iso_freq = QDoubleSpinBox()
        _setup_spin(self.spin_iso_freq, 0.0, 2e9, 3, 1.0, val=306035291.889)
        pid_layout.addWidget(self.spin_iso_freq, 10, 1)

        pid_layout.addWidget(QLabel("Iso Init T1/2 (s):"), 11, 0)
        self.spin_iso_hl = QDoubleSpinBox()
        _setup_spin(self.spin_iso_hl, 0.01, 1e8, 2, 0.5, val=28.14)
        pid_layout.addWidget(self.spin_iso_hl, 11, 1)

        pid_layout.addWidget(QLabel("Segment Split:"), 12, 0)
        self.combo_split_mode = QComboBox()
        self.combo_split_mode.addItems([
            "Auto Multi-Block (Gain / Gap / Freq)",
            "Custom File Splits (Enter below)",
            "Chronological Half Split (2 Blocks)",
            "Single Region (No Split)"
        ])
        _setup_combo(self.combo_split_mode)
        pid_layout.addWidget(self.combo_split_mode, 12, 1)

        pid_layout.addWidget(QLabel("Split Files:"), 13, 0)
        self.edit_custom_splits = QLineEdit()
        self.edit_custom_splits.setPlaceholderText("Optional: e.g. 400, 698, 1950")
        pid_layout.addWidget(self.edit_custom_splits, 13, 1)

        self.btn_run_analysis = QPushButton("Run EM Analysis & Plot")
        self.btn_run_analysis.setStyleSheet("background-color: #1f77b4; color: white; font-weight: bold; padding: 6px;")
        pid_layout.addWidget(self.btn_run_analysis, 14, 0, 1, 2)

        action_row = QHBoxLayout()
        self.btn_apply_labels = QPushButton("Apply EM to Scatter")
        self.btn_apply_labels.setStyleSheet("font-weight: bold; padding: 4px;")
        self.btn_clear_labels = QPushButton("Clear All Labels")
        action_row.addWidget(self.btn_apply_labels)
        action_row.addWidget(self.btn_clear_labels)
        pid_layout.addLayout(action_row, 15, 0, 1, 2)

        # --- Folder & Filename Save Controls ---
        sep_save = QFrame()
        sep_save.setFrameShape(QFrame.HLine)
        sep_save.setFrameShadow(QFrame.Sunken)
        pid_layout.addWidget(sep_save, 16, 0, 1, 2)

        self.btn_csvFolder = QPushButton("Folder")
        self.linedit_csvFolder = QLineEdit()
        self.linedit_csvFolder.setReadOnly(True)
        self.linedit_csvFolder.setPlaceholderText("Please select save folder ...")
        pid_layout.addWidget(self.btn_csvFolder, 17, 0)
        pid_layout.addWidget(self.linedit_csvFolder, 17, 1)

        pid_layout.addWidget(QLabel("Filename:"), 18, 0)
        self.linedit_filename = QLineEdit()
        self.linedit_filename.setPlaceholderText("output_classified.csv")
        pid_layout.addWidget(self.linedit_filename, 18, 1)

        save_row = QHBoxLayout()
        self.btn_save_csv = QPushButton("Save .csv")
        self.btn_save_csv.setStyleSheet("font-weight: bold; padding: 4px;")
        self.btn_save_png = QPushButton("Save PNG")
        save_row.addWidget(self.btn_save_csv)
        save_row.addWidget(self.btn_save_png)
        pid_layout.addLayout(save_row, 19, 0, 1, 2)

        pid_group.setLayout(pid_layout)
        right_layout.addWidget(pid_group)
        right_layout.addStretch(1)

        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.coord_label = QLabel("Freq: 0.00 Hz, Height: 0.0000")
        self.status_bar.addPermanentWidget(self.coord_label)

        # Connect signals
        self.btn_refFile.clicked.connect(self.select_ref_file)
        self.btn_dataFile.clicked.connect(self.select_data_file)
        self.cb_fast_local_load.toggled.connect(self.on_fast_load_toggled)
        self.btn_loadFiles.clicked.connect(self.load_files)
        self.btn_addRef.clicked.connect(self.add_ref_ions)

        self.spin_t_min.valueChanged.connect(self.on_t_spin_changed)
        self.spin_t_max.valueChanged.connect(self.on_t_spin_changed)

        self.combo_ion.currentIndexChanged.connect(self.on_ion_selected)
        self.combo_harmonic.currentIndexChanged.connect(self.on_harmonic_selected)
        self.btn_zoom_ion.clicked.connect(self.zoom_to_selected_ion)
        self.btn_zoom_freq.clicked.connect(self.zoom_to_manual_freq)
        self.btn_reset_view.clicked.connect(self.reset_full_view)

        # Filter & Manual Tag signals
        self.cb_show_pairs.toggled.connect(self.on_filter_changed)
        self.combo_filter_stable.currentIndexChanged.connect(self.on_filter_changed)
        self.combo_filter_pair.currentIndexChanged.connect(self.on_filter_changed)
        self.combo_filter_state.currentIndexChanged.connect(self.on_filter_changed)
        self.btn_reset_filters.clicked.connect(self.reset_filters)
        self.btn_tag_filtered_roi.clicked.connect(self.tag_filtered_roi_directly)
        self.btn_clear_roi_tags.clicked.connect(self.clear_roi_tags)

        self.edit_gs_name.textChanged.connect(self.sync_manual_tag_options)
        self.edit_iso_name.textChanged.connect(self.sync_manual_tag_options)

        self.cb_show_roi.toggled.connect(self.on_roi_toggled)
        self.spin_x0.valueChanged.connect(self.update_roi_from_spins)
        self.spin_x1.valueChanged.connect(self.update_roi_from_spins)
        self.spin_y0.valueChanged.connect(self.update_roi_from_spins)
        self.spin_y1.valueChanged.connect(self.update_roi_from_spins)

        self.p_main.sigRangeChanged.connect(self.on_view_range_changed)
        self.btn_run_analysis.clicked.connect(self.run_analysis_and_plot)
        self.btn_apply_labels.clicked.connect(self.apply_results_to_scatter)
        self.btn_clear_labels.clicked.connect(self.clear_classification_results)
        self.btn_csvFolder.clicked.connect(self.select_save_folder)
        self.btn_save_csv.clicked.connect(self.save_csv_only)
        self.btn_save_png.clicked.connect(self.save_png_only)

        self.sync_manual_tag_options()

    # ==================== Filter Mask & Manual Tagging Helpers ====================
    def get_active_filter_mask(self, df=None):
        """Return boolean mask for df matching current is_stable, pair_num, and exist_state filters."""
        if df is None:
            df = self.df_data
        if df is None or df.empty:
            return pd.Series(dtype=bool)

        mask = pd.Series(True, index=df.index)

        # 1. is_stable filter
        st_idx = self.combo_filter_stable.currentIndex()
        if st_idx != 0 and 'is_stable' in df.columns:
            st_upper = df['is_stable'].astype(str).str.strip().str.upper()
            if st_idx == 1:
                mask &= (st_upper == 'FALSE')
            elif st_idx == 2:
                mask &= (st_upper == 'TRUE')

        # 2. pair_num filter
        pr_idx = self.combo_filter_pair.currentIndex()
        if pr_idx != 0 and 'pair_num' in df.columns:
            p_num = pd.to_numeric(df['pair_num'], errors='coerce').fillna(0).astype(int)
            if pr_idx == 1:
                mask &= (p_num != 0)
            elif pr_idx == 2:
                mask &= (p_num == 0)

        # 3. exist_state filter
        es_idx = self.combo_filter_state.currentIndex()
        if es_idx != 0 and 'exist_state' in df.columns:
            e_state = pd.to_numeric(df['exist_state'], errors='coerce').fillna(-1).astype(int)
            if es_idx == 1:
                mask &= (e_state == 1)
            elif es_idx == 2:
                mask &= (e_state == 2)
            elif es_idx == 3:
                mask &= (e_state == 0)
            elif es_idx == 4:
                mask &= e_state.isin([1, 2])

        return mask

    def on_filter_changed(self):
        if not self.files_loaded or self.df_data is None:
            return
        self.render_local_view(self.current_view_x[0], self.current_view_x[1])
        self.update_histograms()

    def reset_filters(self):
        for cb in (self.combo_filter_stable, self.combo_filter_pair, self.combo_filter_state):
            cb.blockSignals(True)
            cb.setCurrentIndex(0)
            cb.blockSignals(False)
        self.on_filter_changed()

    def sync_manual_tag_options(self):
        curr_txt = self.combo_manual_tag_ion.currentText().strip()
        iso_s = self.edit_iso_name.text().strip()
        gs_s = self.edit_gs_name.text().strip()

        candidates = []
        for s in (iso_s, gs_s):
            if s and s not in candidates:
                candidates.append(s)

        label = self.combo_ion.currentText()
        if label in self.ion_group_map:
            for s in sorted(self.ion_group_map[label]['ion'].astype(str).unique()):
                if s and s not in candidates:
                    candidates.append(s)

        self.combo_manual_tag_ion.blockSignals(True)
        self.combo_manual_tag_ion.clear()
        self.combo_manual_tag_ion.addItems(candidates)
        if curr_txt:
            self.combo_manual_tag_ion.setEditText(curr_txt)
        elif candidates:
            self.combo_manual_tag_ion.setCurrentIndex(0)
        self.combo_manual_tag_ion.blockSignals(False)

    def tag_filtered_roi_directly(self):
        """Directly assign selected ion label to events matching Active Filter AND inside Red ROI Box."""
        if not self.files_loaded or self.df_data is None:
            QMessageBox.warning(self, "Warning", "Please load data files first!")
            return

        tag_ion = self.combo_manual_tag_ion.currentText().strip()
        if not tag_ion:
            QMessageBox.warning(self, "Warning", "Please specify or select a target ion name to tag!")
            return

        x0, x1 = self.spin_x0.value(), self.spin_x1.value()
        y0, y1 = self.spin_y0.value(), self.spin_y1.value()
        if x1 <= x0 or y1 <= y0:
            QMessageBox.warning(self, "ROI Error", "Invalid ROI bounds: ensure Freq End > Start and Height End > Start.")
            return

        roi_mask = (
            (self.df_data['peak_pos'] >= x0) & (self.df_data['peak_pos'] <= x1) &
            (self.df_data['height_ion'] >= y0) & (self.df_data['height_ion'] <= y1)
        )
        flt_mask = self.get_active_filter_mask(self.df_data)
        target_mask = roi_mask & flt_mask
        n_tagged = int(target_mask.sum())

        if n_tagged == 0:
            QMessageBox.information(self, "No Matching Events", "0 events match both the active Filter and the Red ROI box.")
            return

        h_val = self.combo_harmonic.currentData()
        iso_s = self.edit_iso_name.text().strip()
        gs_s = self.edit_gs_name.text().strip()

        self.df_data.loc[target_mask, 'ion'] = tag_ion
        self.df_data.loc[target_mask, 'event_flag'] = 'manual_roi_tag'
        if h_val is not None:
            self.df_data.loc[target_mask, 'harmonic'] = int(h_val)

        if tag_ion == iso_s:
            self.df_data.loc[target_mask, 'prob_isomer'] = 1.0
            self.df_data.loc[target_mask, 'prob_gs'] = 0.0
        elif tag_ion == gs_s:
            self.df_data.loc[target_mask, 'prob_isomer'] = 0.0
            self.df_data.loc[target_mask, 'prob_gs'] = 1.0

        self.render_local_view(self.current_view_x[0], self.current_view_x[1])
        self.status_bar.showMessage(f"Directly tagged {n_tagged} filtered ROI events as '{tag_ion}'.", 6000)

    def clear_roi_tags(self):
        """Clear ion labels only for events inside the Red ROI box (respecting active filter)."""
        if not self.files_loaded or self.df_data is None:
            return
        x0, x1 = self.spin_x0.value(), self.spin_x1.value()
        y0, y1 = self.spin_y0.value(), self.spin_y1.value()
        roi_mask = (
            (self.df_data['peak_pos'] >= x0) & (self.df_data['peak_pos'] <= x1) &
            (self.df_data['height_ion'] >= y0) & (self.df_data['height_ion'] <= y1)
        )
        flt_mask = self.get_active_filter_mask(self.df_data)
        target_mask = roi_mask & flt_mask
        n_cleared = int(target_mask.sum())

        self.df_data.loc[target_mask, 'ion'] = ''
        self.df_data.loc[target_mask, 'harmonic'] = np.nan
        self.df_data.loc[target_mask, 'prob_isomer'] = np.nan
        self.df_data.loc[target_mask, 'prob_gs'] = np.nan
        self.df_data.loc[target_mask, 'event_flag'] = ''

        self.render_local_view(self.current_view_x[0], self.current_view_x[1])
        self.status_bar.showMessage(f"Cleared ion labels for {n_cleared} events in ROI.", 5000)

    # ==================== Fast File Loading & Reference Management ====================
    def on_fast_load_toggled(self, checked):
        self.spin_load_fmin.setEnabled(checked)
        self.spin_load_fmax.setEnabled(checked)

    def select_ref_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select .csv ref. file", "./", "CSV Files (*.csv);;All Files (*)")
        if not path:
            return
        self.linedit_refFile.setText(path)
        try:
            self.df_ref = pd.read_csv(path, engine='c')
            self.df_ref.columns = self.df_ref.columns.str.replace(r"\s*\(.*?\)", "", regex=True)
            self.populate_ion_selector()
            if self.combo_ion.count() > 0:
                self.on_ion_selected(0)
            self.status_bar.showMessage(f"Reference file loaded ({len(self.df_ref)} rows). Select Ion/Harmonic then Load Data.", 5000)
        except Exception as e:
            QMessageBox.critical(self, "Ref Load Error", f"Failed to read reference file:\n{e}")

    def select_data_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select .csv data file", "./", "CSV Files (*.csv);;All Files (*)")
        if path:
            self.linedit_dataFile.setText(path)
            d_dir, d_name = os.path.split(path)
            if not self.linedit_csvFolder.text().strip():
                self.linedit_csvFolder.setText(d_dir)
            if not self.linedit_filename.text().strip():
                self.linedit_filename.setText(d_name)

    def select_save_folder(self):
        start_dir = self.linedit_csvFolder.text().strip() or getattr(self, 'data_dir', './')
        folder_path = QFileDialog.getExistingDirectory(self, "Select Output Folder", start_dir)
        if folder_path:
            self.linedit_csvFolder.setText(folder_path)

    def load_files(self):
        data_path = self.linedit_dataFile.text().strip()
        ref_path = self.linedit_refFile.text().strip()
        if not data_path:
            QMessageBox.warning(self, "Warning", "Please select a data .csv file first!")
            return

        self.btn_loadFiles.setEnabled(False)
        self.btn_loadFiles.setText("Loading...")
        QApplication.processEvents()

        try:
            if ref_path and os.path.exists(ref_path) and (self.df_ref is None or self.df_ref.empty):
                self.df_ref = pd.read_csv(ref_path, engine='c')
                self.df_ref.columns = self.df_ref.columns.str.replace(r"\s*\(.*?\)", "", regex=True)
                self.populate_ion_selector()
                if self.combo_ion.count() > 0:
                    self.on_ion_selected(0)
            elif self.df_ref is None:
                self.df_ref = pd.DataFrame(columns=['ion', 'peak_loc', 'peak_sig', 'harmonic', 'half_life', 'gamma', 'm/q'])

            self.data_dir, self.data_name = os.path.split(data_path)
            if not self.linedit_csvFolder.text().strip():
                self.linedit_csvFolder.setText(self.data_dir)
            if not self.linedit_filename.text().strip():
                self.linedit_filename.setText(self.data_name)

            if self.cb_fast_local_load.isChecked():
                f_lo = min(self.spin_load_fmin.value(), self.spin_load_fmax.value())
                f_hi = max(self.spin_load_fmin.value(), self.spin_load_fmax.value())
                if f_hi <= f_lo:
                    raise ValueError("Load Freq Max must be greater than Min.")
                chunks = []
                for chunk in pd.read_csv(data_path, chunksize=200000, engine='c', low_memory=False):
                    sub_c = chunk[(chunk['peak_pos'] >= f_lo) & (chunk['peak_pos'] <= f_hi)]
                    if not sub_c.empty:
                        chunks.append(sub_c)
                if chunks:
                    self.df_data = pd.concat(chunks, ignore_index=True)
                else:
                    self.df_data = pd.read_csv(data_path, nrows=0)
            else:
                self.df_data = pd.read_csv(data_path, engine='c', low_memory=False)

            for col in ['ion', 'harmonic', 'm/q', 'gamma', 'prob_isomer', 'prob_gs', 'event_flag']:
                if col not in self.df_data.columns:
                    self.df_data[col] = '' if col in ('ion', 'event_flag') else np.nan
            self.df_data['ion'] = self.df_data['ion'].fillna('').astype(str)

            self.files_loaded = True
            self.setup_colorbar_once()

            if len(self.df_data) == 0:
                QMessageBox.information(
                    self, "No Events in Window",
                    "0 events found in the specified Load Freq window.\nAdjust Min/Max or uncheck 'Load local freq window only'."
                )
            else:
                if self.combo_ion.count() > 0 and self.spin_gs_freq.value() > 0:
                    self.zoom_to_selected_ion()
                else:
                    self.reset_full_view()

            self.status_bar.showMessage(f"Loaded {len(self.df_data):,} local events from {self.data_name}.", 6000)

        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Failed to load data file:\n{e}")
        finally:
            self.btn_loadFiles.setEnabled(True)
            self.btn_loadFiles.setText("Load Data File")

    def add_ref_ions(self):
        txt = self.linedit_refIons.text().strip()
        if not txt:
            return
        try:
            vals = ast.literal_eval(txt)
            if not isinstance(vals, dict):
                raise ValueError("Input must be a Python dict: {'ion_name': [freq_Hz, harmonic, sigma_Hz]}")

            if self.df_ref is None:
                self.df_ref = pd.DataFrame(columns=['ion', 'peak_loc', 'peak_sig', 'harmonic', 'half_life', 'gamma', 'm/q'])

            if self.files_loaded and self.df_data is not None and not self.df_data.empty:
                f_min = float(self.df_data['peak_pos'].min())
                f_max = float(self.df_data['peak_pos'].max())
            else:
                f_min, f_max = 1e6, 1e9

            new_rows = []
            for ion_str, info in vals.items():
                self.df_ref = self.df_ref[self.df_ref['ion'].astype(str) != ion_str]
                f_hz = float(info[0])
                h_in = int(info[1])
                sig_hz = float(info[2]) if len(info) > 2 else 130.0
                rev_mhz = f_hz / (h_in * 1e6)
                min_h = int(np.ceil(f_min / (rev_mhz * 1e6)))
                max_h = int(np.floor(f_max / (rev_mhz * 1e6)))
                harmonics = range(min_h, max_h + 1) if (self.files_loaded and min_h <= max_h) else [h_in]
                for h in harmonics:
                    new_rows.append({
                        'ion': ion_str,
                        'peak_loc': (h * rev_mhz * 1e6) / 1000.0,
                        'peak_sig': (sig_hz * (h / h_in)) / 1000.0,
                        'harmonic': h,
                        'rev_freq': rev_mhz,
                        'half_life': np.nan,
                        'gamma': np.nan,
                        'm/q': np.nan
                    })
            self.df_ref = pd.concat([self.df_ref, pd.DataFrame(new_rows)], ignore_index=True)
            self.populate_ion_selector()
            if self.files_loaded:
                self.render_local_view(self.current_view_x[0], self.current_view_x[1])
            self.linedit_refIons.clear()
            QMessageBox.information(self, "Success", f"Added/updated {len(vals)} reference ion(s).")
        except Exception as e:
            QMessageBox.critical(self, "Format Error", f"Invalid dict format:\n{e}")

    # ==================== Local Ion / Harmonic / Freq Navigation ====================
    def populate_ion_selector(self):
        self.combo_ion.blockSignals(True)
        self.combo_ion.clear()
        self.ion_group_map = {}

        if self.df_ref is not None and not self.df_ref.empty and 'ion' in self.df_ref.columns:
            df_r = self.df_ref.dropna(subset=['ion', 'harmonic', 'peak_loc']).copy()
            df_r['core'] = df_r['ion'].apply(extract_nuclide_core)

            for core, grp in df_r.groupby('core', sort=True):
                states = sorted(grp['ion'].astype(str).unique())
                label = f"{core}  [{', '.join(states)}]" if len(states) > 1 else states[0]
                self.ion_group_map[label] = grp
                self.combo_ion.addItem(label)

        self.combo_ion.blockSignals(False)

    def on_ion_selected(self, idx):
        label = self.combo_ion.currentText()
        if label not in self.ion_group_map:
            return
        grp = self.ion_group_map[label]
        harmonics = sorted(grp['harmonic'].dropna().astype(int).unique())

        self.combo_harmonic.blockSignals(True)
        self.combo_harmonic.clear()
        for h in harmonics:
            sub_h = grp[grp['harmonic'].astype(int) == h]
            f_mean_khz = sub_h['peak_loc'].mean()
            self.combo_harmonic.addItem(f"h = {h}  ({f_mean_khz:.2f} kHz)", userData=h)
        self.combo_harmonic.blockSignals(False)

        if self.combo_harmonic.count() > 0:
            best_idx = 0
            if self.files_loaded and self.df_data is not None and not self.df_data.empty:
                d_min, d_max = self.df_data['peak_pos'].min(), self.df_data['peak_pos'].max()
                for i in range(self.combo_harmonic.count()):
                    h_val = self.combo_harmonic.itemData(i)
                    f_hz = grp[grp['harmonic'].astype(int) == h_val]['peak_loc'].mean() * 1e3
                    if d_min <= f_hz <= d_max:
                        best_idx = i
                        break
            self.combo_harmonic.setCurrentIndex(best_idx)
            self.on_harmonic_selected(best_idx)

    def on_harmonic_selected(self, idx):
        label = self.combo_ion.currentText()
        if label not in self.ion_group_map or idx < 0:
            return
        h_val = self.combo_harmonic.itemData(idx)
        if h_val is None:
            return

        grp = self.ion_group_map[label]
        sub_h = grp[grp['harmonic'].astype(int) == int(h_val)].copy()
        if sub_h.empty:
            return

        sub_h = sub_h.sort_values('peak_loc').reset_index(drop=True)
        unique_states = sub_h['ion'].astype(str).unique()

        if len(unique_states) <= 1:
            self.combo_n_components.setCurrentIndex(0)
            gs_row = sub_h.iloc[0]
            gs_name_str = str(gs_row['ion'])
            f_gs = round(float(gs_row['peak_loc']) * 1e3, 3)

            self.edit_gs_name.setText(gs_name_str)
            self.spin_gs_freq.setValue(f_gs)
            hl_gs = parse_half_life_seconds(gs_row.get('half_life', np.nan))
            gamma_gs = float(gs_row['gamma']) if 'gamma' in gs_row and pd.notna(gs_row['gamma']) else 1.4
            if hl_gs is not None:
                self.spin_gs_hl.setValue(round(hl_gs * gamma_gs, 2))

            suggested_iso = re.sub(r'\(0\)\+$', '(1)+', gs_name_str) if '(0)+' in gs_name_str else f"{gs_name_str}_m"
            self.edit_iso_name.setText(suggested_iso)
            self.spin_iso_freq.setValue(f_gs)
            f_center = f_gs
        else:
            self.combo_n_components.setCurrentIndex(1)
            iso_row = sub_h.iloc[0]
            gs_row = sub_h.iloc[-1]

            f_iso = round(float(iso_row['peak_loc']) * 1e3, 3)
            f_gs = round(float(gs_row['peak_loc']) * 1e3, 3)

            self.edit_iso_name.setText(str(iso_row['ion']))
            self.spin_iso_freq.setValue(f_iso)
            hl_iso = parse_half_life_seconds(iso_row.get('half_life', np.nan))
            gamma_iso = float(iso_row['gamma']) if 'gamma' in iso_row and pd.notna(iso_row['gamma']) else 1.4
            if hl_iso is not None:
                lab_iso = hl_iso * gamma_iso
                self.spin_iso_hl.setValue(round(max(lab_iso, 2.5), 2))
                if lab_iso > 12.0:
                    self.combo_pid_mode.setCurrentIndex(0)

            self.edit_gs_name.setText(str(gs_row['ion']))
            self.spin_gs_freq.setValue(f_gs)
            hl_gs = parse_half_life_seconds(gs_row.get('half_life', np.nan))
            gamma_gs = float(gs_row['gamma']) if 'gamma' in gs_row and pd.notna(gs_row['gamma']) else 1.4
            if hl_gs is not None:
                self.spin_gs_hl.setValue(round(hl_gs * gamma_gs, 2))

            f_center = 0.5 * (f_iso + f_gs)

        self.sync_manual_tag_options()
        span = max(self.spin_half_span.value() * 2.0, 3000.0)
        self.spin_load_fmin.setValue(f_center - span)
        self.spin_load_fmax.setValue(f_center + span)

        if self.files_loaded:
            self.zoom_to_selected_ion()

    def zoom_to_selected_ion(self):
        if not self.files_loaded:
            return
        if self.combo_n_components.currentIndex() == 0:
            f_center = self.spin_gs_freq.value()
        else:
            f_center = 0.5 * (self.spin_iso_freq.value() + self.spin_gs_freq.value())
        half_span = self.spin_half_span.value()

        x0, x1 = f_center - half_span, f_center + half_span
        self.spin_view_fmin.setValue(x0)
        self.spin_view_fmax.setValue(x1)
        self.apply_local_view_range(x0, x1)

    def zoom_to_manual_freq(self):
        if not self.files_loaded:
            return
        x0 = self.spin_view_fmin.value()
        x1 = self.spin_view_fmax.value()
        if x1 <= x0:
            QMessageBox.warning(self, "Range Error", "View Freq Max must be greater than View Freq Min.")
            return
        self.apply_local_view_range(x0, x1)

    def reset_full_view(self):
        if not self.files_loaded or self.df_data is None or self.df_data.empty:
            return
        x0 = float(self.df_data['peak_pos'].min()) - 200.0
        x1 = float(self.df_data['peak_pos'].max()) + 200.0
        self.spin_view_fmin.setValue(x0)
        self.spin_view_fmax.setValue(x1)
        self.apply_local_view_range(x0, x1)

    def apply_local_view_range(self, x0, x1):
        self.current_view_x = (x0, x1)
        self.render_local_view(x0, x1)

        sub_vis = self.df_data[(self.df_data['peak_pos'] >= x0) & (self.df_data['peak_pos'] <= x1)]
        if not sub_vis.empty:
            y_min = float(sub_vis['height_ion'].min())
            y_max = float(sub_vis['height_ion'].max())
            dy = max(y_max - y_min, 1.0)
            y0_view = max(0.0, y_min - 0.1 * dy)
            y1_view = y_max + 0.15 * dy
        elif not self.df_data.empty:
            y0_view, y1_view = 0.0, float(self.df_data['height_ion'].max()) * 1.1
        else:
            y0_view, y1_view = 0.0, 100.0

        self.p_main.blockSignals(True)
        self.p_main.setXRange(x0, x1, padding=0)
        self.p_main.setYRange(y0_view, y1_view, padding=0)
        self.p_main.blockSignals(False)

        roi_x0 = x0 + 0.05 * (x1 - x0)
        roi_x1 = x1 - 0.05 * (x1 - x0)
        self.set_spin_roi_values(roi_x0, roi_x1, y0_view, y1_view)
        self.update_roi_from_spins()
        self.update_histograms()

    # ==================== ColorBar Synchronization (Bug Fixed) ====================
    def setup_colorbar_once(self):
        if self.df_data is None or self.df_data.empty:
            return
        times = self.df_data['exist_time'].values.astype(float)
        t_min, t_max = float(times.min()), float(times.max())
        if t_max <= t_min:
            t_max = t_min + 1e-4
        self.t_bounds = (t_min, t_max)

        self.spin_t_min.blockSignals(True)
        self.spin_t_max.blockSignals(True)
        self.spin_t_min.setValue(t_min)
        self.spin_t_max.setValue(t_max)
        self.spin_t_min.blockSignals(False)
        self.spin_t_max.blockSignals(False)

        if not hasattr(self, 'colorbar'):
            try:
                self.colorbar = pg.ColorBarItem(values=(t_min, t_max), colorMap=self.pg_cmap, label='Exist Time (s)')
            except TypeError:
                self.colorbar = pg.ColorBarItem(values=(t_min, t_max), cmap=self.pg_cmap, label='Exist Time (s)')
            if hasattr(self.colorbar, 'setPlot'):
                self.colorbar.setPlot(self.p_main)
            else:
                self.win_pg.addItem(self.colorbar, row=0, col=2)
            # Connect ColorBar drag event so scatter colors update live
            self.colorbar.sigLevelsChanged.connect(self.on_colorbar_levels_changed)
        else:
            self.colorbar.blockSignals(True)
            self.colorbar.setLevels((t_min, t_max))
            self.colorbar.blockSignals(False)

    def on_t_spin_changed(self):
        if not hasattr(self, 'colorbar'):
            return
        t_min = self.spin_t_min.value()
        t_max = self.spin_t_max.value()
        if t_max <= t_min:
            t_max = t_min + 1e-4

        self.colorbar.blockSignals(True)
        self.colorbar.setLevels((t_min, t_max))
        self.colorbar.blockSignals(False)

        self.on_colorbar_levels_changed()

    def on_colorbar_levels_changed(self):
        if not self.files_loaded or self.df_data is None or not hasattr(self, 'colorbar'):
            return
        c_min, c_max = self.colorbar.levels()
        if c_max <= c_min:
            c_max = c_min + 1e-4

        self.spin_t_min.blockSignals(True)
        self.spin_t_max.blockSignals(True)
        self.spin_t_min.setValue(float(c_min))
        self.spin_t_max.setValue(float(c_max))
        self.spin_t_min.blockSignals(False)
        self.spin_t_max.blockSignals(False)

        self.render_local_view(self.current_view_x[0], self.current_view_x[1])

    # ==================== Fast Local Scatter, Pair Lines, Ion Colors & Labels ====================
    def _get_ion_color_map(self):
        if self.df_data is None or 'ion' not in self.df_data.columns:
            return {}
        unique_ions = sorted([str(x).strip() for x in self.df_data['ion'].unique() if str(x).strip() != ''])
        iso_name = self.edit_iso_name.text().strip()
        gs_name = self.edit_gs_name.text().strip()
        GOLDEN_RATIO = 0.618033988749895

        color_map = {}
        for i, ion_s in enumerate(unique_ions):
            if ion_s == iso_name:
                color_map[ion_s] = pg.mkColor('#2ca02c')
            elif ion_s == gs_name:
                color_map[ion_s] = pg.mkColor('#1f77b4')
            else:
                hue = int(((i * GOLDEN_RATIO + 0.15) % 1.0) * 360.0)
                c = pg.mkColor('w')
                c.setHsv(hue, 235, 255)
                color_map[ion_s] = c
        return color_map

    def _build_brushes_for_subset(self, df_sub, ion_color_map):
        if not ion_color_map or 'ion' not in df_sub.columns:
            return None
        brushes = []
        for _, r in df_sub.iterrows():
            ion_s = str(r.get('ion', '')).strip()
            flg = str(r.get('event_flag', '')).strip()
            if flg == 'double_ion' and ion_s != '':
                brushes.append(pg.mkBrush('#ffa500'))
            elif ion_s in ion_color_map:
                brushes.append(pg.mkBrush(ion_color_map[ion_s]))
            else:
                brushes.append(None)
        return brushes

    def render_local_view(self, x0, x1):
        """Render filtered local points, pair connection lines, ref lines, and classified ion text labels."""
        if not self.files_loaded or self.df_data is None:
            return

        if self.pair_curve_item is not None and self.pair_curve_item in self.p_main.items:
            self.p_main.removeItem(self.pair_curve_item)
            self.pair_curve_item = None
        if self.scatter is not None and self.scatter in self.p_main.items:
            self.p_main.removeItem(self.scatter)
            self.scatter = None
        if self.decay_scatter is not None and self.decay_scatter in self.p_main.items:
            self.p_main.removeItem(self.decay_scatter)
            self.decay_scatter = None

        for line, text, _ in self.ref_lines_and_texts:
            if line in self.p_main.items:
                self.p_main.removeItem(line)
            if text in self.p_main.items:
                self.p_main.removeItem(text)
        self.ref_lines_and_texts = []
        self.label_items = []

        for old_lbl in self.dynamic_labels:
            if old_lbl in self.p_main.items:
                self.p_main.removeItem(old_lbl)
        self.dynamic_labels = []

        margin = 0.2 * max(x1 - x0, 200.0)
        freq_mask = (self.df_data['peak_pos'] >= x0 - margin) & (self.df_data['peak_pos'] <= x1 + margin)
        df_window = self.df_data[freq_mask]
        flt_mask = self.get_active_filter_mask(df_window)
        sub_df = df_window[flt_mask]

        self.lbl_filter_count.setText(f"Visible: {len(sub_df)} / {len(df_window)}")

        # 1. Draw Pair Connection Lines (exist_state == 1 -> exist_state == 2 for pair_num != 0)
        if self.cb_show_pairs.isChecked() and not sub_df.empty and {'pair_num', 'exist_state', 'filename'}.issubset(sub_df.columns):
            p_nums = pd.to_numeric(sub_df['pair_num'], errors='coerce').fillna(0).astype(int)
            df_pair = sub_df[p_nums != 0].copy()
            if not df_pair.empty:
                df_pair['_pnum'] = pd.to_numeric(df_pair['pair_num'], errors='coerce').fillna(0).astype(int)
                df_pair['_estate'] = pd.to_numeric(df_pair['exist_state'], errors='coerce').fillna(-1).astype(int)
                x0_pair, x1_pair, y0_pair, y1_pair = [], [], [], []
                for (_, _), grp in df_pair.groupby(['filename', '_pnum'], sort=False):
                    sub1 = grp[grp['_estate'] == 1]
                    sub2 = grp[grp['_estate'] == 2]
                    if not sub1.empty and not sub2.empty:
                        x0_pair.append(float(sub1['peak_pos'].iloc[0]))
                        x1_pair.append(float(sub2['peak_pos'].iloc[0]))
                        y0_pair.append(float(sub1['height_ion'].iloc[0]))
                        y1_pair.append(float(sub2['height_ion'].iloc[0]))

                if x0_pair:
                    x_pair = np.vstack((x0_pair, x1_pair, np.full_like(x0_pair, np.nan, dtype=np.float64))).T.ravel()[:-1]
                    y_pair = np.vstack((y0_pair, y1_pair, np.full_like(y0_pair, np.nan, dtype=np.float64))).T.ravel()[:-1]
                    self.pair_curve_item = pg.PlotCurveItem(
                        x=x_pair, y=y_pair, connect='finite',
                        pen=pg.mkPen(color=(210, 210, 210, 140), width=1.1)
                    )
                    self.p_main.addItem(self.pair_curve_item)

        ion_color_map = self._get_ion_color_map()

        if not sub_df.empty:
            # Read live colorbar levels so dragging colorbar updates point colors immediately
            if hasattr(self, 'colorbar'):
                c_min, c_max = self.colorbar.levels()
            else:
                c_min, c_max = getattr(self, 't_bounds', (0.0, 5.0))
            if c_max <= c_min:
                c_max = c_min + 1e-4

            times = sub_df['exist_time'].values.astype(float)
            norm_t = np.clip((times - c_min) / (c_max - c_min), 0.0, 1.0)
            qcolors = self.pg_cmap.map(norm_t, mode='qcolor')
            pen_list = [pg.mkPen(color=c, width=1.6) for c in qcolors]
            brush_list = self._build_brushes_for_subset(sub_df, ion_color_map)

            self.scatter = pg.ScatterPlotItem(
                x=sub_df['peak_pos'].values,
                y=sub_df['height_ion'].values,
                size=9,
                pen=pen_list,
                brush=brush_list,
                symbol='o'
            )
            self.p_main.addItem(self.scatter)

            if 'is_stable' in sub_df.columns:
                unstable_mask = sub_df['is_stable'].astype(str).str.strip().str.upper() == 'FALSE'
                df_unst = sub_df[unstable_mask]
                if not df_unst.empty:
                    self.decay_scatter = pg.ScatterPlotItem(
                        x=df_unst['peak_pos'].values,
                        y=df_unst['height_ion'].values,
                        size=15,
                        pen=pg.mkPen('#ff3333', width=1.8),
                        brush=None,
                        symbol='o'
                    )
                    self.p_main.addItem(self.decay_scatter)

            # Draw dynamic classified ion labels on the top scatter plot
            if ion_color_map:
                for ion_s, grp_ion in sub_df[sub_df['ion'].astype(str).str.strip() != ''].groupby('ion'):
                    ion_s = str(ion_s).strip()
                    if grp_ion.empty:
                        continue
                    x_center = float(grp_ion['peak_pos'].mean())
                    y_pos = float(grp_ion['height_ion'].max())
                    h_list = grp_ion['harmonic'].dropna().unique()
                    if len(h_list) > 0:
                        h_str = ",".join(str(int(round(float(hv)))) for hv in sorted(h_list))
                        disp_text = f"{ion_s} (h={h_str}, N={len(grp_ion)})"
                    else:
                        disp_text = f"{ion_s} (N={len(grp_ion)})"

                    lbl_color = ion_color_map.get(ion_s, pg.mkColor('w'))
                    txt_item = pg.TextItem(text=disp_text, color=lbl_color, anchor=(0.5, 1.0))
                    txt_item.setPos(x_center, y_pos)
                    self.p_main.addItem(txt_item)
                    self.dynamic_labels.append(txt_item)

        if self.df_ref is not None and not self.df_ref.empty:
            y_range = self.p_main.viewRange()[1]
            y_top = y_range[1] - (y_range[1] - y_range[0]) * 0.05
            f_ref_hz = self.df_ref['peak_loc'].astype(float) * 1e3
            sub_ref = self.df_ref[(f_ref_hz >= x0 - margin) & (f_ref_hz <= x1 + margin)]
            for _, row in sub_ref.iterrows():
                if pd.isna(row.get('peak_loc')) or pd.isna(row.get('harmonic')):
                    continue
                x_val = float(row['peak_loc']) * 1e3
                h_int = int(row['harmonic'])
                label_str = f"{row['ion']}\nh = {h_int}"

                line = pg.InfiniteLine(pos=x_val, angle=90, pen=pg.mkPen('lightgray', width=1.4, style=Qt.DashLine))
                text = pg.TextItem(text=label_str, color='lightgray', anchor=(0, 0))
                text.setPos(x_val, y_top)
                self.p_main.addItem(line)
                self.p_main.addItem(text)
                self.label_items.append((x_val, text))
                self.ref_lines_and_texts.append((line, text, x_val))

        if self.cb_show_roi.isChecked() and self.roi is None:
            self.on_roi_toggled(True)

    def on_view_range_changed(self):
        if not self.files_loaded or self.df_data is None:
            return
        x_range = self.p_main.viewRange()[0]
        if abs(x_range[0] - self.current_view_x[0]) > 0.15 * max(self.current_view_x[1] - self.current_view_x[0], 100.0):
            self.current_view_x = (x_range[0], x_range[1])
            self.render_local_view(x_range[0], x_range[1])
        self.update_histograms()

    def on_roi_toggled(self, checked):
        if checked:
            if self.roi is not None and self.roi in self.p_main.items:
                self.p_main.removeItem(self.roi)
            x0, x1 = self.spin_x0.value(), self.spin_x1.value()
            y0, y1 = self.spin_y0.value(), self.spin_y1.value()
            if x1 <= x0 or y1 <= y0:
                vr = self.p_main.viewRange()
                x0, x1 = vr[0][0] + 0.1 * (vr[0][1] - vr[0][0]), vr[0][1] - 0.1 * (vr[0][1] - vr[0][0])
                y0, y1 = vr[1][0], vr[1][1]
                self.set_spin_roi_values(x0, x1, y0, y1)
            self.roi = pg.RectROI([x0, y0], [x1 - x0, y1 - y0], pen=pg.mkPen('#ff4444', width=2.2))
            self.p_main.addItem(self.roi)
            self.roi.sigRegionChanged.connect(self.update_spins_from_roi)
        else:
            if self.roi is not None and self.roi in self.p_main.items:
                self.p_main.removeItem(self.roi)
            self.roi = None

    def set_spin_roi_values(self, x0, x1, y0, y1):
        for sp, val in [(self.spin_x0, x0), (self.spin_x1, x1), (self.spin_y0, y0), (self.spin_y1, y1)]:
            sp.blockSignals(True)
            sp.setValue(val)
            sp.blockSignals(False)

    def update_spins_from_roi(self):
        if self.roi is None:
            return
        pos = self.roi.pos()
        size = self.roi.size()
        x0, x1 = min(pos.x(), pos.x() + size.x()), max(pos.x(), pos.x() + size.x())
        y0, y1 = min(pos.y(), pos.y() + size.y()), max(pos.y(), pos.y() + size.y())
        self.set_spin_roi_values(x0, x1, y0, y1)

    def update_roi_from_spins(self):
        if self.roi is None:
            return
        x0, x1 = self.spin_x0.value(), self.spin_x1.value()
        y0, y1 = self.spin_y0.value(), self.spin_y1.value()
        if x1 > x0 and y1 > y0:
            self.roi.blockSignals(True)
            self.roi.setPos([x0, y0])
            self.roi.setSize([x1 - x0, y1 - y0])
            self.roi.blockSignals(False)

    def update_histograms(self):
        if not self.files_loaded or self.df_data is None:
            return
        view_range = self.p_main.viewRange()
        x_range, y_range = view_range[0], view_range[1]
        y_top = y_range[1] - (y_range[1] - y_range[0]) * 0.05

        for x_val, text_item in self.label_items:
            text_item.setPos(x_val, y_top)

        mask = (
            (self.df_data['peak_pos'] >= x_range[0]) & (self.df_data['peak_pos'] <= x_range[1]) &
            (self.df_data['height_ion'] >= y_range[0]) & (self.df_data['height_ion'] <= y_range[1])
        ) & self.get_active_filter_mask(self.df_data)
        vis_df = self.df_data[mask]
        self.p_hist_x.clear()
        self.p_hist_y.clear()

        if len(vis_df) >= 2:
            xc, xe = np.histogram(vis_df['peak_pos'], bins='auto', range=x_range)
            bg_x = pg.BarGraphItem(
                x=(xe[:-1] + xe[1:]) / 2.0, height=xc, width=np.diff(xe),
                brush=(100, 140, 220, 160), pen=(255, 255, 255, 60)
            )
            self.p_hist_x.addItem(bg_x)

            yc, ye = np.histogram(vis_df['height_ion'], bins='auto', range=y_range)
            bg_y = pg.BarGraphItem(
                x0=0, y=(ye[:-1] + ye[1:]) / 2.0, width=yc, height=np.diff(ye),
                brush=(220, 110, 110, 160), pen=(255, 255, 255, 60)
            )
            self.p_hist_y.addItem(bg_y)
            self.p_hist_y.setXRange(0, max(yc) * 1.15 if len(yc) > 0 else 10)

    def on_mouse_moved(self, pos):
        if not self.files_loaded:
            return
        vb = self.p_main.vb
        if vb.sceneBoundingRect().contains(pos):
            pt = vb.mapSceneToView(pos)
            self.coord_label.setText(f"Freq: {pt.x():.2f} Hz, Height: {pt.y():.4f}")
            self.v_line.setPos(pt.x())
            self.h_line.setPos(pt.y())

    # ==================== Multi-Block Segmentation & EM Execution ====================
    def _split_segments(self, roi_df, mode_idx, custom_splits_str=""):
        roi_df = attach_file_index(roi_df).sort_values('file_idx').reset_index(drop=True)
        n = len(roi_df)
        f_idxs = roi_df['file_idx'].values
        min_blk = 40

        if mode_idx == 3 or n < min_blk * 2:
            roi_df['segment'] = f"Full ROI ({f_idxs.min():04d}-{f_idxs.max():04d})"
            return roi_df, []

        split_positions = []

        if mode_idx == 1 or custom_splits_str.strip():
            for token in re.split(r'[,;\s]+', custom_splits_str.strip()):
                if token.isdigit():
                    target_f = int(token)
                    pos = int(np.searchsorted(f_idxs, target_f))
                    if 10 <= pos <= n - 10:
                        split_positions.append(pos)

        if mode_idx == 2 and not split_positions:
            split_positions = [n // 2]

        if mode_idx == 0 and not split_positions:
            gaps = np.where(np.diff(f_idxs) > 60)[0] + 1
            split_positions.extend([int(g) for g in gaps])

            f_vals = roi_df['peak_pos'].values
            h_vals = roi_df['height_ion'].values
            win = min(80, max(30, n // 12))
            for i in range(win, n - win, max(10, win // 4)):
                if any(abs(i - p) < win for p in split_positions):
                    continue
                df_jump = abs(np.median(f_vals[i:i + win]) - np.median(f_vals[i - win:i]))
                h_ratio = max(
                    np.median(h_vals[i:i + win]) / max(np.median(h_vals[i - win:i]), 1e-6),
                    np.median(h_vals[i - win:i]) / max(np.median(h_vals[i:i + win]), 1e-6)
                )
                if df_jump > 120.0 or h_ratio > 2.2:
                    split_positions.append(int(i))

        split_positions = sorted(list(set(split_positions)))
        if mode_idx != 1 and not custom_splits_str.strip():
            valid_splits = []
            last_p = 0
            for p in split_positions:
                if (p - last_p) >= min_blk and (n - p) >= min_blk:
                    valid_splits.append(p)
                    last_p = p
            split_positions = valid_splits

        if not split_positions:
            roi_df['segment'] = f"Full ROI ({f_idxs.min():04d}-{f_idxs.max():04d})"
            return roi_df, []

        boundaries = [0] + split_positions + [n]
        split_file_lines = [float(0.5 * (f_idxs[p - 1] + f_idxs[p])) for p in split_positions]

        seg_labels = np.empty(n, dtype=object)
        for b_idx in range(len(boundaries) - 1):
            lo, hi = boundaries[b_idx], boundaries[b_idx + 1]
            s_start, s_end = int(f_idxs[lo]), int(f_idxs[hi - 1])
            h_med = float(np.median(roi_df.loc[lo:hi - 1, 'height_ion']))
            seg_labels[lo:hi] = f"B{b_idx + 1} ({s_start:04d}-{s_end:04d}, h~{h_med:.1f})"

        roi_df['segment'] = seg_labels
        return roi_df, split_file_lines

    def run_analysis_and_plot(self):
        if not self.files_loaded or self.df_data is None:
            QMessageBox.warning(self, "Warning", "Please load data files first!")
            return

        x0, x1 = self.spin_x0.value(), self.spin_x1.value()
        y0, y1 = self.spin_y0.value(), self.spin_y1.value()
        if x1 <= x0 or y1 <= y0:
            QMessageBox.warning(self, "ROI Error", "Invalid ROI bounds: ensure Freq End > Start and Height End > Start.")
            return

        mask = (
            (self.df_data['peak_pos'] >= x0) & (self.df_data['peak_pos'] <= x1) &
            (self.df_data['height_ion'] >= y0) & (self.df_data['height_ion'] <= y1)
        ) & self.get_active_filter_mask(self.df_data)
        roi_df = self.df_data.loc[mask].copy()
        roi_df['orig_index'] = self.df_data.index[mask]

        if len(roi_df) < 4:
            QMessageBox.warning(self, "Insufficient Data", f"Only {len(roi_df)} events inside filtered ROI. Please expand the ROI box or relax filters.")
            return

        roi_df['is_stable_bool'] = (
            roi_df['is_stable'].astype(str).str.upper() == 'TRUE'
            if 'is_stable' in roi_df.columns else True
        )
        roi_df, split_boundaries = self._split_segments(
            roi_df,
            self.combo_split_mode.currentIndex(),
            self.edit_custom_splits.text()
        )

        f_gs_ref = self.spin_gs_freq.value()
        f_iso_ref = self.spin_iso_freq.value()
        gs_name = self.edit_gs_name.text().strip() or "GS(0)+"
        iso_name = self.edit_iso_name.text().strip() or "Isomer(1)+"
        hl_gs = self.spin_gs_hl.value()
        hl_iso = self.spin_iso_hl.value()
        pid_mode = self.combo_pid_mode.currentIndex()
        n_comp = 1 if self.combo_n_components.currentIndex() == 0 else 2

        res_parts = []
        seg_params = {}
        seg_names = list(dict.fromkeys(roi_df['segment'].tolist()))
        for s_name in seg_names:
            sub_s = roi_df[roi_df['segment'] == s_name]
            fitted_s, params_s = run_physics_constrained_em(
                sub_s, f_iso_ref=f_iso_ref, f_gs_ref=f_gs_ref,
                iso_name=iso_name, gs_name=gs_name,
                t_half_iso_lab=hl_iso, t_half_gs_lab=hl_gs,
                pid_mode=pid_mode, n_components=n_comp
            )
            res_parts.append(fitted_s)
            seg_params[s_name] = params_s

        df_res = pd.concat(res_parts, ignore_index=True)
        self.last_analyzed_df = df_res
        self.last_analysis_meta = {
            'seg_names': seg_names,
            'seg_params': seg_params,
            'split_boundaries': split_boundaries,
            'f_gs_ref': f_gs_ref,
            'f_iso_ref': f_iso_ref,
            'gs_name': gs_name,
            'iso_name': iso_name,
            'pid_mode': pid_mode,
            'n_components': n_comp,
            'x0': x0,
            'x1': x1
        }

        self.draw_four_panel_figure(df_res, self.last_analysis_meta)
        self.update_summary_text(df_res, self.last_analysis_meta)
        self.status_bar.showMessage(f"{n_comp}-Component analysis complete across {len(seg_names)} block(s)!", 5000)

    def draw_four_panel_figure(self, df_res, meta):
        self.mpl_fig.clear()

        f_gs_ref = meta['f_gs_ref']
        f_iso_ref = meta['f_iso_ref']
        gs_name = meta['gs_name']
        iso_name = meta['iso_name']
        seg_names = meta['seg_names']
        seg_params = meta['seg_params']
        pid_mode = meta.get('pid_mode', 0)
        n_comp = meta.get('n_components', 2)

        raw_splits = meta.get('split_boundaries', meta.get('split_boundary', []))
        if raw_splits is None:
            split_list = []
        elif isinstance(raw_splits, (list, tuple, np.ndarray)):
            split_list = [float(v) for v in raw_splits if v is not None]
        else:
            split_list = [float(raw_splits)]

        n_segs = len(seg_names)
        n_bottom = max(n_segs, 2)
        gs = GridSpec(2, n_bottom * 2, figure=self.mpl_fig, hspace=0.45, wspace=0.35)
        self.mpl_fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.10)

        ax_tl = self.mpl_fig.add_subplot(gs[0, :n_bottom])
        ax_tr = self.mpl_fig.add_subplot(gs[0, n_bottom:])

        f_offset = np.floor(min(df_res['peak_pos'].min(), f_gs_ref) / 1000.0) * 1000.0
        x_label_str = f"Frequency - {f_offset:,.0f} (Hz)"

        clean_df = df_res[df_res['is_clean_single']]
        iso_clean = clean_df[clean_df['pred_ion'] == iso_name] if n_comp == 2 else clean_df.iloc[0:0]
        gs_clean = clean_df[clean_df['pred_ion'] == gs_name]
        unstable_clean = clean_df[~clean_df['is_stable_bool']]
        double_df = df_res[df_res['is_double_ion']]

        # ---------------- Top-Left Panel (a): Run Timeline ----------------
        ax = ax_tl
        gs_lbl = f"{gs_name} [Single Ion]" if n_comp == 1 else f"{gs_name} [GS]"
        ax.scatter(gs_clean['file_idx'], gs_clean['peak_pos'] - f_offset, c='#1f77b4', s=16, alpha=0.75, label=gs_lbl)
        if n_comp == 2 and not iso_clean.empty:
            ax.scatter(iso_clean['file_idx'], iso_clean['peak_pos'] - f_offset, c='#2ca02c', s=20, alpha=0.85, label=f"{iso_name} [Isomer]")
        if not unstable_clean.empty:
            ax.scatter(unstable_clean['file_idx'], unstable_clean['peak_pos'] - f_offset, facecolors='none', edgecolors='red', s=58, linewidths=1.3, label="Decay (is_stable=FALSE)")
        if not double_df.empty:
            ax.scatter(double_df['file_idx'], double_df['peak_pos'] - f_offset, marker='D', c='orange', s=32, label="Double-ion pileup")

        for idx_s, sb in enumerate(split_list):
            lbl = f"Splits ({', '.join(f'{v:.0f}' for v in split_list)})" if idx_s == 0 else None
            ax.axvline(sb, color='purple', linestyle='--', linewidth=1.25, label=lbl)

        ax.axhline(f_gs_ref - f_offset, color='#1f77b4', linestyle=':', alpha=0.6)
        if n_comp == 2:
            ax.axhline(f_iso_ref - f_offset, color='#2ca02c', linestyle=':', alpha=0.6)
        ax.set_title(f"(a) Run Timeline ({n_segs} Block{'s' if n_segs > 1 else ''}, {n_comp}-Comp)", fontsize=9.5, fontweight='bold')
        ax.set_xlabel(f"File Index ({df_res['file_idx'].min():04d}-{df_res['file_idx'].max():04d})", fontsize=8.5)
        ax.set_ylabel(x_label_str, fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.legend(loc='upper right', fontsize=7.0, framealpha=0.88)
        ax.grid(True, alpha=0.25)

        # ---------------- Top-Right Panel (b): 2D Height vs Freq View ----------------
        ax = ax_tr
        largest_seg = max(seg_names, key=lambda s: int((df_res['segment'] == s).sum()))
        sub_2d = df_res[df_res['segment'] == largest_seg]
        X_2d = sub_2d[['peak_pos', 'height_ion']].values
        if len(X_2d) >= 4:
            if n_comp == 1:
                gmm_1 = GaussianMixture(n_components=1, random_state=42).fit(X_2d)
                ax.scatter(
                    X_2d[:, 0] - f_offset, X_2d[:, 1],
                    c='#1f77b4', s=16, alpha=0.72,
                    label=f"Single Ion: X={gmm_1.means_[0,0]-f_offset:.0f}, Y={gmm_1.means_[0,1]:.2f}"
                )
                ax.scatter(
                    gmm_1.means_[:, 0] - f_offset, gmm_1.means_[:, 1],
                    c='yellow', edgecolors='black', s=110, marker='*', zorder=10,
                    label="2D Mean"
                )
            else:
                inits = np.array([[f_gs_ref, X_2d[:, 1].mean()], [f_iso_ref, X_2d[:, 1].mean()]])
                gmm_orig = GaussianMixture(n_components=2, means_init=inits, random_state=42).fit(X_2d)
                comp_labels = gmm_orig.predict(X_2d)
                w0, w1 = gmm_orig.weights_[0] * 100.0, gmm_orig.weights_[1] * 100.0
                ax.scatter(
                    X_2d[comp_labels == 0, 0] - f_offset, X_2d[comp_labels == 0, 1],
                    c='#7f7f7f', s=16, alpha=0.72,
                    label=f"2D GMM 0 ({w0:.0f}%): X={gmm_orig.means_[0,0]-f_offset:.0f}, Y={gmm_orig.means_[0,1]:.2f}"
                )
                ax.scatter(
                    X_2d[comp_labels == 1, 0] - f_offset, X_2d[comp_labels == 1, 1],
                    c='#d62728', marker='^', s=22, alpha=0.82,
                    label=f"2D GMM 1 ({w1:.0f}%): X={gmm_orig.means_[1,0]-f_offset:.0f}, Y={gmm_orig.means_[1,1]:.2f}"
                )
                ax.scatter(
                    gmm_orig.means_[:, 0] - f_offset, gmm_orig.means_[:, 1],
                    c='yellow', edgecolors='black', s=100, marker='*', zorder=10,
                    label="2D GMM Means"
                )
            y_upper = float(np.percentile(X_2d[:, 1], 99.5)) * 1.25
            ax.set_ylim(0, max(y_upper, 0.5))

        if n_comp == 2:
            ax.axvline(f_iso_ref - f_offset, color='#2ca02c', linestyle='--', linewidth=1.3, label=f"Ref {iso_name}")
        ax.axvline(f_gs_ref - f_offset, color='#1f77b4', linestyle='--', linewidth=1.3, label=f"Ref {gs_name}")
        title_2d = f"(b) 2D Distribution in {largest_seg}" if n_comp == 1 else f"(b) Standard 2D GMM in {largest_seg}"
        ax.set_title(title_2d, fontsize=9.5, fontweight='bold')
        ax.set_xlabel(x_label_str, fontsize=8.5)
        ax.set_ylabel("height_ion", fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.legend(loc='upper right', fontsize=7.0, framealpha=0.88)
        ax.grid(True, alpha=0.25)

        # ---------------- Bottom Row: Decomposed Spectra for All Blocks ----------------
        hist_lo = np.floor((df_res['peak_pos_corr'].min() - f_offset) / 50.0) * 50.0
        hist_hi = np.ceil((df_res['peak_pos_corr'].max() - f_offset) / 50.0) * 50.0
        if hist_hi <= hist_lo:
            hist_hi = hist_lo + 500.0
        n_bins = int(np.clip(round((hist_hi - hist_lo) / 50.0), 12, 40))
        bins = np.linspace(hist_lo, hist_hi, n_bins + 1)
        bin_w = bins[1] - bins[0]
        x_grid = np.linspace(hist_lo, hist_hi, 400)

        panel_letters = ['(c)', '(d)', '(e)', '(f)', '(g)', '(h)']
        for idx in range(n_bottom):
            ax = self.mpl_fig.add_subplot(gs[1, idx * 2:(idx + 1) * 2])
            p_tag = panel_letters[idx] if idx < len(panel_letters) else f"({idx + 3})"

            if idx < n_segs:
                s_name = seg_names[idx]
                sub_c = df_res[(df_res['segment'] == s_name) & (df_res['is_clean_single'])]
                p = seg_params[s_name]
                N_c = len(sub_c)

                ax.hist(sub_c['peak_pos_corr'] - f_offset, bins=bins, color='#aec7e8', edgecolor='white', alpha=0.85, label=f"Clean (N={N_c})")
                sub_unst = sub_c[~sub_c['is_stable_bool']]
                if not sub_unst.empty:
                    ax.hist(sub_unst['peak_pos_corr'] - f_offset, bins=bins, color='#d62728', alpha=0.75, label=f"Decay (N={len(sub_unst)})")

                sig_eff = np.sqrt(p['sigma_ring'] ** 2 + np.mean(sub_c['err_pos'] ** 2))
                if n_comp == 1:
                    y_gs = N_c * bin_w * (1.0 / (np.sqrt(2.0 * np.pi) * sig_eff)) * np.exp(-0.5 * ((x_grid - (p['mu_gs'] - f_offset)) / sig_eff) ** 2)
                    ax.plot(x_grid, y_gs, color='#1f77b4', linewidth=2.0, label=f"{gs_name} [100%, μ={p['mu_gs']-f_offset:.0f}, σ={p['sigma_ring']:.0f} Hz]")
                else:
                    y_iso = N_c * bin_w * p['pi_iso'] * (1.0 / (np.sqrt(2.0 * np.pi) * sig_eff)) * np.exp(-0.5 * ((x_grid - (p['mu_iso'] - f_offset)) / sig_eff) ** 2)
                    y_gs = N_c * bin_w * p['pi_gs'] * (1.0 / (np.sqrt(2.0 * np.pi) * sig_eff)) * np.exp(-0.5 * ((x_grid - (p['mu_gs'] - f_offset)) / sig_eff) ** 2)

                    iso_lbl = (
                        f"{iso_name} [{p['pi_iso']*100:.1f}%, μ={p['mu_iso']-f_offset:.0f}]"
                        if pid_mode == 0 else
                        f"{iso_name} [{p['pi_iso']*100:.1f}%, T1/2={p['t_half_iso_fit']:.2f}s]"
                    )
                    ax.plot(x_grid, y_iso, color='#2ca02c', linewidth=1.8, label=iso_lbl)
                    ax.plot(x_grid, y_gs, color='#1f77b4', linewidth=1.8, label=f"{gs_name} [{p['pi_gs']*100:.1f}%, μ={p['mu_gs']-f_offset:.0f}]")
                    ax.plot(x_grid, y_iso + y_gs, color='black', linestyle='--', linewidth=1.3, label=f"Total (σ={p['sigma_ring']:.0f} Hz)")
                ax.set_title(f"{p_tag} {s_name}", fontsize=8.8, fontweight='bold')
            else:
                s_name = seg_names[0]
                sub_c = df_res[(df_res['segment'] == s_name) & (df_res['is_clean_single'])]
                if n_comp == 1:
                    ax.hist(sub_c['peak_pos_corr'] - f_offset, bins=bins, color='#1f77b4', alpha=0.75, label=f"{gs_name} (N={len(sub_c)})")
                    ax.set_title(f"{p_tag} Single-Ion Distribution", fontsize=8.8, fontweight='bold')
                else:
                    hp_iso = sub_c[sub_c['prob_isomer'] > 0.80]
                    hp_gs = sub_c[sub_c['prob_gs'] > 0.80]
                    amb = sub_c[(sub_c['prob_isomer'] <= 0.80) & (sub_c['prob_gs'] <= 0.80)]
                    ax.hist(hp_iso['peak_pos_corr'] - f_offset, bins=bins, color='#2ca02c', alpha=0.75, label=f"{iso_name} P>0.8 (N={len(hp_iso)})")
                    ax.hist(hp_gs['peak_pos_corr'] - f_offset, bins=bins, color='#1f77b4', alpha=0.75, label=f"{gs_name} P>0.8 (N={len(hp_gs)})")
                    ax.hist(amb['peak_pos_corr'] - f_offset, bins=bins, color='#cccccc', alpha=0.7, label=f"Overlap (N={len(amb)})")
                    ax.set_title(f"{p_tag} High-Purity Separation (P > 0.80)", fontsize=8.8, fontweight='bold')

            ax.set_xlabel(f"Drift-Corr Freq - {f_offset:,.0f} (Hz)", fontsize=8.0)
            ax.set_ylabel(f"Counts / {bin_w:.0f} Hz", fontsize=8.0)
            ax.tick_params(labelsize=7.5)
            ax.legend(loc='upper right', fontsize=6.5, framealpha=0.88)
            ax.grid(True, alpha=0.25)

        self.mpl_canvas.draw()

    def update_summary_text(self, df_res, meta):
        lines = []
        iso_name = meta['iso_name']
        gs_name = meta['gs_name']
        pid_mode = meta.get('pid_mode', 0)
        n_comp = meta.get('n_components', 2)

        for s_name in meta['seg_names']:
            p = meta['seg_params'][s_name]
            sub_all = df_res[df_res['segment'] == s_name]
            sub_c = sub_all[sub_all['is_clean_single']]
            unst = sub_c[~sub_c['is_stable_bool']]

            if n_comp == 1:
                lines.append(
                    f"[{s_name}] Total={len(sub_all)} (Clean={len(sub_c)}) | Mode=1-Comp | "
                    f"δf={p['delta_shift']:+.1f} Hz | σ={p['sigma_ring']:.1f} Hz | "
                    f"{gs_name}: μ={p['mu_gs']:.2f} Hz (100%, N={len(sub_all)}) | "
                    f"Decay: {len(unst)}/{len(sub_c)}"
                )
            else:
                n_iso = int((sub_c['pred_ion'] == iso_name).sum())
                n_gs = int((sub_c['pred_ion'] == gs_name).sum())
                hp_iso = int((sub_c['prob_isomer'] > 0.80).sum())
                hp_gs = int((sub_c['prob_gs'] > 0.80).sum())
                unst_iso = int((unst['pred_ion'] == iso_name).sum())
                hl_str = f"Fit T1/2_iso={p['t_half_iso_fit']:.2f}s | " if pid_mode != 0 else "Mode=1D_Freq | "
                lines.append(
                    f"[{s_name}] N={len(sub_c)} | δf={p['delta_shift']:+.1f} Hz | σ={p['sigma_ring']:.1f} Hz | "
                    f"{hl_str}"
                    f"{iso_name}: μ={p['mu_iso']:.1f} (π={p['pi_iso']*100:.1f}%, hard={n_iso}, P>0.8={hp_iso}) | "
                    f"{gs_name}: μ={p['mu_gs']:.1f} (π={p['pi_gs']*100:.1f}%, hard={n_gs}, P>0.8={hp_gs}) | "
                    f"Decay->{iso_name}: {unst_iso}/{len(unst)}"
                )
        lines.append(
            f"Total ROI events = {len(df_res)} (Clean single-ion = {int(df_res['is_clean_single'].sum())}, "
            f"Double-ion pileups >2.2x Q85 = {int(df_res['is_double_ion'].sum())})."
        )
        self.text_summary.setPlainText("\n".join(lines))

    # ==================== In-Place Scatter Update, Clear & Save CSV / PNG ====================
    def apply_results_to_scatter(self):
        if self.last_analyzed_df is None or self.df_data is None:
            QMessageBox.warning(self, "Warning", "Please run EM analysis first!")
            return

        df_res = self.last_analyzed_df
        h_val = self.combo_harmonic.currentData()

        for _, row in df_res.iterrows():
            idx = int(row['orig_index'])
            flag = 'double_ion' if row['is_double_ion'] else 'single_ion'
            ion_lbl = str(row['pred_ion'])

            self.df_data.at[idx, 'ion'] = ion_lbl
            self.df_data.at[idx, 'prob_isomer'] = round(float(row['prob_isomer']), 5)
            self.df_data.at[idx, 'prob_gs'] = round(float(row['prob_gs']), 5)
            self.df_data.at[idx, 'event_flag'] = flag
            if h_val is not None:
                self.df_data.at[idx, 'harmonic'] = int(h_val)

        self.render_local_view(self.current_view_x[0], self.current_view_x[1])
        self.status_bar.showMessage("Applied EM classification colors and ion labels to the Top Scatter Plot.", 6000)

    def clear_classification_results(self):
        if self.df_data is None:
            return
        self.df_data['ion'] = ''
        self.df_data['harmonic'] = np.nan
        self.df_data['prob_isomer'] = np.nan
        self.df_data['prob_gs'] = np.nan
        self.df_data['event_flag'] = ''
        self.render_local_view(self.current_view_x[0], self.current_view_x[1])
        self.status_bar.showMessage("Cleared all classified ion labels and scatter colors.", 5000)

    def save_csv_only(self):
        if self.df_data is None or self.df_data.empty:
            QMessageBox.warning(self, "Warning", "No data loaded to save!")
            return

        folder = self.linedit_csvFolder.text().strip()
        fname = self.linedit_filename.text().strip()
        if not folder or not fname:
            default_dir = getattr(self, 'data_dir', './')
            base_name = os.path.splitext(getattr(self, 'data_name', 'pid_result.csv'))[0]
            csv_path, _ = QFileDialog.getSaveFileName(
                self, "Save Classified CSV", os.path.join(default_dir, f"{base_name}_classified.csv"), "CSV Files (*.csv)"
            )
            if not csv_path:
                return
            folder, fname = os.path.split(csv_path)
            self.linedit_csvFolder.setText(folder)
            self.linedit_filename.setText(fname)
        else:
            csv_path = os.path.join(folder, fname)

        try:
            if self.df_ref is not None and not self.df_ref.empty:
                if 'm/q' in self.df_ref.columns:
                    mq_map = dict(zip(self.df_ref['ion'], self.df_ref['m/q']))
                    matched_mq = self.df_data['ion'].map(mq_map)
                    self.df_data['m/q'] = matched_mq.combine_first(self.df_data.get('m/q', pd.Series(dtype=float)))
                if 'gamma' in self.df_ref.columns:
                    gamma_map = dict(zip(self.df_ref['ion'], self.df_ref['gamma']))
                    matched_gamma = self.df_data['ion'].map(gamma_map)
                    self.df_data['gamma'] = matched_gamma.combine_first(self.df_data.get('gamma', pd.Series(dtype=float)))

            self.df_data.to_csv(csv_path, index=False)
            self.status_bar.showMessage(f"Saved CSV: {csv_path}", 6000)
            QMessageBox.information(self, "CSV Saved", f"Classified CSV saved successfully to:\n{csv_path}")
        except Exception as e:
            QMessageBox.critical(self, "Save CSV Error", f"Failed to save CSV:\n{e}")

    def save_png_only(self):
        if self.last_analyzed_df is None:
            QMessageBox.warning(self, "Warning", "Please run EM analysis first to generate the analysis plot!")
            return

        default_dir = self.linedit_csvFolder.text().strip() or getattr(self, 'data_dir', './')
        base_name = os.path.splitext(self.linedit_filename.text().strip() or getattr(self, 'data_name', 'pid_result.csv'))[0]
        png_path, _ = QFileDialog.getSaveFileName(
            self, "Save Multi-Block PNG Figure", os.path.join(default_dir, f"{base_name}_multiblock.png"),
            "PNG Image (*.png);;PDF Document (*.pdf);;SVG Vector (*.svg)"
        )
        if png_path:
            self.mpl_fig.savefig(png_path, dpi=220, bbox_inches='tight')
            self.status_bar.showMessage(f"Saved Figure: {png_path}", 6000)
            QMessageBox.information(self, "Image Saved", f"Analysis figure saved to:\n{png_path}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    gui = IsomerPIDAnalyzerGUI()
    gui.show()
    sys.exit(app.exec_())