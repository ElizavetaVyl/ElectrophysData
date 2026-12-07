"""
Plasticity time-course plots from category Excel sheets.

New script (keeps plot_general_properties.py light). Reuses visual helpers
from plot_style.py.

Excel (same as general plots):
  General_Properties_FOR_PLOTTING_ONLY.xlsx

Categories / sheets (see PLASTICITY_CATEGORIES):
  Alternating (young/old), Double Pulse Shifted (young), Tonic 6 Hz (young),
  Unilateral Tonic (all / all s / fail, young), Burst (young), MAS7 (young/old),
  DHPG (young/old), Meflo 25/50, Total Block.
  Per-sheet layout:
    row 0 — merged pair-ID labels spanning each sample block
    row 1 — repeating metric headers
    col A  — time [min]
    further columns — one metric block per pair (already normalised)

Output:
  <data_folder>/plasticity figures/<sheet-slug>/

Baseline: t ≤ 0. Omnibus / post-hoc / cluster / AUC / predefined
interval stats computed. Main figure: mean±SEM + FDR stars + cluster lane
+ AUC; interval strip when category defines windows. CC/Gj share one y-scale.
Post-hoc uses ONE test per curve (--posthoc auto|welch|mw).
Companion *_stats.png keeps full tables.
Stim/drug windows shaded per category (μM labels); AUC includes pos-only
(potentiation) and neg-only (depression). Intervals: mean(epoch)−baseline.

Interactive (no flags): folder dialog → one window for stimulations + figures.
CLI:
  python plot_plasticity.py
  python plot_plasticity.py --folder PATH --sheets all --figures cc_gj,rin_em
  python plot_plasticity.py --folder PATH --sheet alt_young,dhpg_old
  python plot_plasticity.py --folder PATH --list-sheets
  python plot_plasticity.py --folder PATH --omnibus
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

from plot_style import POINT_ALPHA, POINT_SIZE, savefig, sig_bracket, style_pub_ax

# ---------------------------------------------------------------------------
# Paths / sheet
# ---------------------------------------------------------------------------
EXCEL_NAME = "General_Properties_FOR_PLOTTING_ONLY.xlsx"
EXCEL_NAME_ALIASES = (
    "General_Properties_FOR_PLOTTING_ONLY.xlsx",
    "General Properties FOR PLOTTING ONLY.xlsx",
)
FIGURES_DIR_NAME = "plasticity figures"

# Canonical plasticity categories / Excel sheet names (aliases for fuzzy match).
# `windows`: list of {kind, t0, t1|None, label}. t1=None → open to axis end.
# kind "stim" / "stim2" pick colours (see WINDOW_COLORS).
# `stat_epochs`: predefined post intervals for mean-delta vs 0
#   (per pair: mean(y in interval) − baseline_mean; Wilcoxon vs 0).
_WIN_STIM_3 = [{"kind": "stim", "t0": 0.0, "t1": 3.0, "label": "stimulation"}]
_WIN_STIM_5 = [{"kind": "stim", "t0": 0.0, "t1": 5.0, "label": "stimulation"}]
_WIN_STIM_20 = [{"kind": "stim", "t0": 0.0, "t1": 20.0, "label": "stimulation"}]
_WIN_TOTAL_BLOCK = [
    {
        "kind": "stim",
        "t0": 0.0,
        "t1": 15.0,
        "label": "DNQX 10 μM + APV 50 μM",
    },
    {
        "kind": "stim2",
        "t0": 15.0,
        "t1": None,  # remainder of recording
        "label": "+Mefloquine 50 μM",
    },
]
_EPOCH_3_20_20P = [
    {"t0": 3.0, "t1": 20.0, "label": "3–20 min"},
    {"t0": 20.0, "t1": None, "label": "≥20 min"},
]
_EPOCH_5_20_20P = [
    {"t0": 5.0, "t1": 20.0, "label": "5–20 min"},
    {"t0": 20.0, "t1": None, "label": "≥20 min"},
]
_EPOCH_MAS7 = [{"t0": 5.0, "t1": 25.0, "label": "5–25 min"}]
_EPOCH_DHPG = [{"t0": 5.0, "t1": 10.0, "label": "5–10 min"}]
_EPOCH_MEFLO = [
    {"t0": 5.0, "t1": None, "label": ">5 min", "open_left": True},
]
_EPOCH_TOTAL_BLOCK = [
    {"t0": 5.0, "t1": 15.0, "label": "5–15 min"},
    {"t0": 20.0, "t1": None, "label": "≥20 min"},
]

PLASTICITY_CATEGORIES: list[dict] = [
    {
        "id": "alt_young",
        "label": "Alternating (young)",
        "sheets": ("Alternating (young)", "Alternating(young)", "alternating (young)"),
        "windows": _WIN_STIM_3,
        "stat_epochs": _EPOCH_3_20_20P,
    },
    {
        "id": "alt_old",
        "label": "Alternating (old)",
        "sheets": ("Alternating (old)", "Alternating(old)", "alternating (old)"),
        "windows": _WIN_STIM_3,
        "stat_epochs": _EPOCH_3_20_20P,
    },
    {
        "id": "dps_young",
        "label": "Double Pulse Shifted (young)",
        "sheets": (
            "Double Pulse Shifted (young)",
            "Double Pulse Shifted(young)",
            "double pulse shifted (young)",
        ),
        "windows": _WIN_STIM_3,
        "stat_epochs": _EPOCH_3_20_20P,
    },
    {
        "id": "tonic6_young",
        "label": "Tonic 6 Hz (young)",
        "sheets": ("Tonic 6 Hz (young)", "Tonic 6Hz (young)", "tonic 6 hz (young)"),
        "windows": _WIN_STIM_3,
        "stat_epochs": _EPOCH_3_20_20P,
    },
    {
        "id": "uni_tonic_all_young",
        "label": "Unilateral Tonic (all, young)",
        "sheets": (
            "Unilateral Tonic (all, young)",
            "Unilateral Tonic (all young)",
            "unilateral tonic (all, young)",
        ),
        "windows": _WIN_STIM_3,
        "stat_epochs": _EPOCH_3_20_20P,
    },
    {
        "id": "uni_tonic_alls_young",
        "label": "Unilateral Tonic (all s, young)",
        "sheets": (
            "Unilateral Tonic (all s, young)",
            "Unilateral Tonic (all s young)",
            "unilateral tonic (all s, young)",
        ),
        "windows": _WIN_STIM_3,
        "stat_epochs": _EPOCH_3_20_20P,
    },
    {
        "id": "uni_tonic_fail_young",
        "label": "Unilateral Tonic (fail, young)",
        "sheets": (
            "Unilateral Tonic (fail, young)",
            "Unilateral Tonic (fail young)",
            "unilateral tonic (fail, young)",
        ),
        "windows": _WIN_STIM_3,
        "stat_epochs": _EPOCH_3_20_20P,
    },
    {
        "id": "burst_young",
        "label": "Burst (young)",
        "sheets": ("Burst (young)", "Burst(young)", "burst (young)"),
        "windows": _WIN_STIM_5,
        "stat_epochs": _EPOCH_5_20_20P,
    },
    {
        "id": "mas7_young",
        "label": "MAS7 (young)",
        "sheets": ("MAS7 (young)", "MAS7(young)", "mas7 (young)"),
        "windows": _WIN_STIM_20,
        "stat_epochs": _EPOCH_MAS7,
    },
    {
        "id": "mas7_old",
        "label": "MAS7 (old)",
        "sheets": ("MAS7(old)", "MAS7 (old)", "mas7(old)", "mas7 (old)"),
        "windows": _WIN_STIM_20,
        "stat_epochs": _EPOCH_MAS7,
    },
    {
        "id": "dhpg_young",
        "label": "DHPG (young)",
        "sheets": ("DHPG (young)", "DHPG(young)", "dhpg (young)"),
        "windows": _WIN_STIM_5,
        "stat_epochs": _EPOCH_DHPG,
    },
    {
        "id": "dhpg_old",
        "label": "DHPG (old)",
        "sheets": ("DHPG (old)", "DHPG(old)", "dhpg (old)"),
        "windows": _WIN_STIM_5,
        "stat_epochs": _EPOCH_DHPG,
    },
    {
        "id": "meflo25",
        "label": "Meflo 25",
        "sheets": ("Meflo 25", "Meflo25", "meflo 25"),
        "windows": None,
        "stat_epochs": _EPOCH_MEFLO,
    },
    {
        "id": "meflo50",
        "label": "Meflo 50",
        "sheets": ("Meflo 50", "Meflo50", "meflo 50"),
        "windows": None,
        "stat_epochs": _EPOCH_MEFLO,
    },
    {
        "id": "total_block",
        "label": "Total Block",
        "sheets": ("Total Block", "TotalBlock", "total block"),
        "windows": _WIN_TOTAL_BLOCK,
        "stat_epochs": _EPOCH_TOTAL_BLOCK,
    },
]
DEFAULT_SHEET = PLASTICITY_CATEGORIES[0]["label"]
# Backward-compatible alias list (first category)
SHEET_ALIASES = PLASTICITY_CATEGORIES[0]["sheets"]

# X-axis starts at the earliest time with n ≥ this many finite samples.
MIN_N_FOR_AXIS_START = 2
MIN_N_FOR_TEST = 3
# Y-axis: adaptive from mean±SEM (covers potentiation); still includes 0 and 1.
Y_PAD_FRAC = 0.08
Y_MIN_FLOOR = 0.0
Y_MAX_DEFAULT = 1.5  # used only when data are empty / flat
SHAPIRO_ALPHA = 0.05
# Multiple-testing for stars on the plot: "none" | "fdr" | "holm"
# Default FDR on the time-course (not raw — raw is only in *_stats).
P_ADJUST_METHOD = "fdr"
# Draw individual pair traces under the mean. Off by default.
SHOW_INDIVIDUAL_TRACES = False
# Pointwise stars on the main time-course (FDR by default).
SHOW_POINTWISE_STARS = True
# Extra gate: if True, hide post-hoc stars when omnibus is ns.
# Default False: always compute & show post-hoc; omnibus still reported.
USE_OMNIBUS_GATE = False
OMNIBUS_ALPHA = 0.05
# Exploratory extras: temporal clusters + post AUC (no predefined epochs).
CLUSTER_ALPHA = 0.05
CLUSTER_N_PERM = 999
CLUSTER_SEED = 0
# Allow bridging small holes so one missed/ns time does not split a sustained effect.
# Missing (untested) times always bridge; up to CLUSTER_MAX_GAP consecutive ns times also bridge.
CLUSTER_MAX_GAP = 1
# Drop singleton clusters (one significant time = one comparison, not a stretch).
CLUSTER_MIN_POINTS = 2
# Post-hoc test policy: one method for ALL post times of a curve.
# Default Mann–Whitney: data are baseline-normalised, so Shapiro on baseline
# can look "normal" even when post-time spreads are not.
# "auto" = Shapiro on baseline pool → Welch if normal else MW.
POSTHOC_TEST = "mw"  # "auto" | "welch" | "mw"

# Direction colours (not red/purple): teal vs amber — distinct on screen/print
COLOR_12 = "#0F766E"  # teal  — 1→2 / cell 1
COLOR_21 = "#B45309"  # amber — 2→1 / cell 2
COLOR_MEAN = "0.15"
COLOR_N = "0.45"
BASELINE_SPAN = (0.92, 0.92, 0.92, 0.55)
# Stimulation / drug epochs (RGBA)
STIM_SPAN = (0.78, 0.90, 0.98, 0.45)  # soft blue — primary stimulation
STIM2_SPAN = (0.86, 0.95, 0.82, 0.50)  # soft green — second drug phase
WINDOW_COLORS = {
    "stim": STIM_SPAN,
    "stim2": STIM2_SPAN,
    "drug": STIM_SPAN,
    "drug2": STIM2_SPAN,
}

# ---------------------------------------------------------------------------
# Metric catalogue: (key, header aliases, ylabel, direction tag for colour)
# direction: "12" | "21" | "ch0" | "ch2"
# ---------------------------------------------------------------------------
MetricSpec = tuple[str, tuple[str, ...], str, str]

METRICS: list[MetricSpec] = [
    ("CC12", ("cc12 norm", "cc12_norm", "cc 12 norm", "cc12"), r"$CC_{12}$ (norm)", "12"),
    ("CC21", ("cc21 norm", "cc21_norm", "cc 21 norm", "cc21"), r"$CC_{21}$ (norm)", "21"),
    (
        "Gj12",
        ("gj12_ns norm", "gj12_nS norm", "gj12_ns_norm", "gj12 ns norm", "gj12"),
        r"$G_{j,12}$ (norm)",
        "12",
    ),
    (
        "Gj21",
        ("gj21_ns norm", "gj21_nS norm", "gj21_ns_norm", "gj21 ns norm", "gj21"),
        r"$G_{j,21}$ (norm)",
        "21",
    ),
    (
        "Rin0",
        ("rin_ch0_mohm norm", "rin_ch0_ Mohm norm", "rin_ch0_Mohm norm", "rin ch0", "rin_ch0"),
        r"$R_{in,1}$ (norm)",
        "ch0",
    ),
    (
        "Rin2",
        ("rin_ch2_mohm norm", "rin_ch2_ Mohm norm", "rin_ch2_Mohm norm", "rin ch2", "rin_ch2"),
        r"$R_{in,2}$ (norm)",
        "ch2",
    ),
    (
        "Vm0",
        (
            "v_rest_mv_ch0 norm",
            "v_rest_m V_ch0 norm",
            "v_rest_mV_ch0 norm",
            "v_rest_ch0",
            "vm_ch0",
        ),
        r"$E_{m,1}$ (norm)",
        "ch0",
    ),
    (
        "Vm2",
        (
            "v_rest_mv_ch2 norm",
            "v_rest_m V_ch2 norm",
            "v_rest_mV_ch2 norm",
            "v_rest_ch2",
            "vm_ch2",
        ),
        r"$E_{m,2}$ (norm)",
        "ch2",
    ),
    (
        "Spike12",
        ("amp_spike_mv_norm_12", "amp_spike_mV_norm_12", "amp spike norm 12"),
        r"spike amp$_{12}$ (norm)",
        "12",
    ),
    (
        "Spikelet12",
        ("amp_spikelet_mv_norm_12", "amp_spikelet_mV_norm_12", "amp spikelet norm 12"),
        r"spikelet amp$_{12}$ (norm)",
        "12",
    ),
    (
        "Ratio12",
        ("amp_ratio_norm_12", "amp ratio norm 12"),
        r"$CC_{a,12}$ (norm)",
        "12",
    ),
    (
        "Onset12",
        ("delay_onset_ms_norm_12", "delay onset ms norm 12"),
        r"onset delay$_{12}$ (norm)",
        "12",
    ),
    (
        "Peak12",
        ("delay_peak_ms_norm_12", "delay peak ms norm 12"),
        r"peak delay$_{12}$ (norm)",
        "12",
    ),
    (
        "Spike21",
        ("amp_spike_mv_norm_21", "amp_spike_mV_norm_21", "amp spike norm 21"),
        r"spike amp$_{21}$ (norm)",
        "21",
    ),
    (
        "Spikelet21",
        ("amp_spikelet_mv_norm_21", "amp_spikelet_mV_norm_21", "amp spikelet norm 21"),
        r"spikelet amp$_{21}$ (norm)",
        "21",
    ),
    (
        "Ratio21",
        ("amp_ratio_norm_21", "amp ratio norm 21"),
        r"$CC_{a,21}$ (norm)",
        "21",
    ),
    (
        "Onset21",
        ("delay_onset_ms_norm_21", "delay onset ms norm 21"),
        r"onset delay$_{21}$ (norm)",
        "21",
    ),
    (
        "Peak21",
        ("delay_peak_ms_norm_21", "delay peak ms norm 21"),
        r"peak delay$_{21}$ (norm)",
        "21",
    ),
]

DIR_COLOR = {
    "12": COLOR_12,
    "21": COLOR_21,
    "ch0": COLOR_12,
    "ch2": COLOR_21,
}
DIR_LABEL = {
    "12": r"$1\!\to\!2$",
    "21": r"$2\!\to\!1$",
    "ch0": "cell 1",
    "ch2": "cell 2",
}

# Figure layouts for the second-step picker (after sheets).
# id / short label shown in UI; outfile / title / panels used for plotting.
FIGURE_LAYOUTS: list[dict] = [
    {
        "id": "cc_gj",
        "label": "CC / Gj",
        "outfile": "01_CC_Gj_vs_time.png",
        "title": r"Coupling vs time ({sheet})",
        "panels": [["CC12", "CC21"], ["Gj12", "Gj21"]],
        # One shared y-range across CC and Gj panels (same figure).
        "share_y": True,
    },
    {
        "id": "rin_em",
        "label": "Rin / Em",
        "outfile": "02_Rin_Em_vs_time.png",
        "title": r"$R_{in}$ / $E_m$ vs time ({sheet})",
        "panels": [["Rin0", "Rin2"], ["Vm0", "Vm2"]],
    },
    {
        "id": "spike_amp",
        "label": "Spike / spikelet amp",
        "outfile": "03_spike_spikelet_amp_vs_time.png",
        "title": r"Spike / spikelet amplitude vs time ({sheet})",
        "panels": [["Spike12", "Spike21"], ["Spikelet12", "Spikelet21"]],
    },
    {
        "id": "amp_ratio",
        "label": "CCa (amp. ratio)",
        "outfile": "04_amp_ratio_vs_time.png",
        "title": r"$CC_a$ (amp. ratio) vs time ({sheet})",
        "panels": [["Ratio12", "Ratio21"]],
    },
    {
        "id": "delays",
        "label": "Onset / peak delay",
        "outfile": "05_delays_vs_time.png",
        "title": r"Onset / peak delay vs time ({sheet})",
        "panels": [["Onset12", "Onset21"], ["Peak12", "Peak21"]],
    },
]


def figure_layout_by_id(fid: str) -> dict | None:
    for layout in FIGURE_LAYOUTS:
        if layout["id"] == fid:
            return layout
    return None


def _slugify_sheet(name: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", str(name).strip(), flags=re.UNICODE)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "sheet"


def _draw_category_windows(
    ax,
    windows: list[dict] | None,
    *,
    t_min: float,
    t_max: float,
    zorder: float = 0,
) -> list:
    """Shade stim/drug epochs; return legend Patch handles (deduped by label)."""
    from matplotlib.patches import Patch

    if not windows:
        return []
    handles = []
    seen: set[str] = set()
    for w in windows:
        t0 = float(w.get("t0", 0.0))
        t1 = w.get("t1")
        t1 = float(t_max) if t1 is None else float(t1)
        if t1 <= t_min or t0 >= t_max:
            continue
        t0_c = max(t0, t_min)
        t1_c = min(t1, t_max)
        kind = str(w.get("kind", "stim"))
        color = WINDOW_COLORS.get(kind, STIM_SPAN)
        ax.axvspan(t0_c, t1_c, color=color, zorder=zorder, lw=0)
        label = str(w.get("label", "stimulation"))
        if label not in seen:
            seen.add(label)
            handles.append(
                Patch(
                    facecolor=(*color[:3], min(0.85, color[3] + 0.25)),
                    edgecolor="0.45",
                    linewidth=0.4,
                    label=label,
                )
            )
    return handles


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _norm_header(h) -> str:
    s = str(h).strip().lower().replace("–", "-").replace("—", "-")
    s = re.sub(r"\s+", " ", s)
    return s


def _header_matches(h: str, aliases: tuple[str, ...]) -> bool:
    nh = _norm_header(h)
    nh_cmp = nh.replace(" ", "").replace("_", "")
    for a in aliases:
        aa = _norm_header(a)
        if nh == aa or nh_cmp == aa.replace(" ", "").replace("_", ""):
            return True
        if aa in nh or nh in aa:
            return True
    return False


def _excel_sheet_names(path: Path) -> list[str]:
    with pd.ExcelFile(path) as xl:
        return list(xl.sheet_names)


def resolve_sheet_name(path: Path, preferred: tuple[str, ...] | list[str]) -> str | None:
    names = _excel_sheet_names(path)
    lower = {n.lower().strip(): n for n in names}
    # also match ignoring spaces around parentheses / commas
    compact = {
        re.sub(r"\s+", "", n.lower().strip()): n for n in names
    }
    for pref in preferred:
        key = pref.lower().strip()
        if key in lower:
            return lower[key]
        ck = re.sub(r"\s+", "", key)
        if ck in compact:
            return compact[ck]
    return None


def category_by_id(cid: str) -> dict | None:
    for c in PLASTICITY_CATEGORIES:
        if c["id"] == cid:
            return c
    return None


def list_available_categories(excel_path: Path) -> list[dict]:
    """Categories whose sheet is present in the workbook (resolved name attached)."""
    available = []
    present_names = _excel_sheet_names(excel_path)
    for cat in PLASTICITY_CATEGORIES:
        resolved = resolve_sheet_name(excel_path, cat["sheets"])
        row = dict(cat)
        row["resolved_sheet"] = resolved
        row["available"] = resolved is not None
        # also flag if a close name exists among workbook sheets for debugging
        if resolved is None:
            label_l = cat["label"].lower()
            row["near"] = [
                n for n in present_names if n.lower().split("(")[0].strip() in label_l
                or label_l.split("(")[0].strip() in n.lower()
            ][:3]
        available.append(row)
    return available


def _bring_tk_to_front(root) -> None:
    """Make a Tk window visible above other apps (macOS/Windows)."""
    import tkinter as tk

    try:
        root.lift()
        root.attributes("-topmost", True)
        root.after_idle(root.attributes, "-topmost", False)
        root.focus_force()
    except tk.TclError:
        pass


def _parse_sheet_tokens(catalog: list[dict], raw: str) -> list[str]:
    """Parse 'all' / ids / labels / numbers → available category ids (order preserved)."""
    raw = raw.strip()
    if raw.lower() in {"all", "*"}:
        return [c["id"] for c in catalog if c.get("available")]
    tokens = [
        t.strip()
        for t in raw.replace(";", ",").split(",")
        if t.strip()
    ]
    id_set = {c["id"] for c in catalog}
    label_to_id = {c["label"].lower(): c["id"] for c in catalog}
    id_by_num = {str(i): c["id"] for i, c in enumerate(catalog, start=1)}
    selected: list[str] = []
    for t in tokens:
        tl = t.lower()
        if t in id_set:
            selected.append(t)
        elif tl in label_to_id:
            selected.append(label_to_id[tl])
        elif t in id_by_num:
            selected.append(id_by_num[t])
        else:
            hit = None
            for c in catalog:
                if any(t.lower() == s.lower() for s in c["sheets"]):
                    hit = c["id"]
                    break
            if hit:
                selected.append(hit)
            else:
                print(f"Unknown sheet/category: {t}")
                sys.exit(1)
    avail = {c["id"] for c in catalog if c.get("available")}
    order = [c["id"] for c in catalog]
    chosen = [cid for cid in order if cid in set(selected)]
    missing = [cid for cid in chosen if cid not in avail]
    if missing:
        print(
            "Selected but missing in workbook: "
            + ", ".join(category_by_id(m)["label"] for m in missing)  # type: ignore[index]
        )
    return [cid for cid in chosen if cid in avail]


def _parse_figure_tokens(raw: str) -> list[str]:
    raw = raw.strip()
    if raw.lower() in {"all", "*"}:
        return [layout["id"] for layout in FIGURE_LAYOUTS]
    tokens = [
        t.strip()
        for t in raw.replace(";", ",").split(",")
        if t.strip()
    ]
    id_set = {layout["id"] for layout in FIGURE_LAYOUTS}
    id_by_num = {
        str(i): layout["id"] for i, layout in enumerate(FIGURE_LAYOUTS, start=1)
    }
    label_to_id = {layout["label"].lower(): layout["id"] for layout in FIGURE_LAYOUTS}
    selected: list[str] = []
    for t in tokens:
        tl = t.lower()
        if t in id_set:
            selected.append(t)
        elif tl in label_to_id:
            selected.append(label_to_id[tl])
        elif t in id_by_num:
            selected.append(id_by_num[t])
        else:
            print(f"Unknown figure group: {t}")
            sys.exit(1)
    order = [layout["id"] for layout in FIGURE_LAYOUTS]
    return [fid for fid in order if fid in set(selected)]


def _ask_plasticity_selection_tk(
    catalog: list[dict], out_dir: Path
) -> tuple[list[str] | None, list[str] | None]:
    """
    One window: stimulations/sheets + figure groups.
    Returns (sheet_ids, figure_ids); either None if cancelled.
    """
    import tkinter as tk
    from tkinter import messagebox, ttk

    root = tk.Tk()
    root.title("Plasticity: select stimulations and figures")
    root.geometry("780x720")
    root.minsize(560, 520)
    _bring_tk_to_front(root)

    outer = ttk.Frame(root, padding=10)
    outer.pack(fill=tk.BOTH, expand=True)
    ttk.Label(
        outer,
        text=(
            "1) Choose stimulation / sheet categories\n"
            "2) Choose which metric figures to build\n"
            f"Output: {out_dir}/<sheet-name>/"
        ),
        justify=tk.LEFT,
    ).pack(anchor=tk.W, pady=(0, 8))

    # --- sheets ---
    sheet_box = ttk.LabelFrame(outer, text="Stimulations / sheets", padding=8)
    sheet_box.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
    sheet_canvas = tk.Canvas(sheet_box, highlightthickness=0, height=260)
    sheet_scroll = ttk.Scrollbar(
        sheet_box, orient=tk.VERTICAL, command=sheet_canvas.yview
    )
    sheet_inner = ttk.Frame(sheet_canvas)
    sheet_inner.bind(
        "<Configure>",
        lambda e: sheet_canvas.configure(scrollregion=sheet_canvas.bbox("all")),
    )
    sheet_canvas.create_window((0, 0), window=sheet_inner, anchor=tk.NW)
    sheet_canvas.configure(yscrollcommand=sheet_scroll.set)
    sheet_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    sheet_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    sheet_vars: dict[str, tk.BooleanVar] = {}
    for cat in catalog:
        avail = bool(cat.get("available"))
        if avail:
            mark = f"  → {cat['resolved_sheet']!r}"
        else:
            near = cat.get("near") or []
            mark = "  [MISSING]"
            if near:
                mark += f" (near: {', '.join(near)})"
        var = tk.BooleanVar(value=False)
        sheet_vars[cat["id"]] = var
        ttk.Checkbutton(
            sheet_inner,
            text=f"{cat['label']}{mark}",
            variable=var,
            state=(tk.NORMAL if avail else tk.DISABLED),
        ).pack(anchor=tk.W, pady=1)

    # --- figures ---
    fig_box = ttk.LabelFrame(outer, text="Figures / metrics", padding=8)
    fig_box.pack(fill=tk.BOTH, expand=False, pady=(0, 8))
    fig_vars: dict[str, tk.BooleanVar] = {}
    for layout in FIGURE_LAYOUTS:
        var = tk.BooleanVar(value=True)
        fig_vars[layout["id"]] = var
        keys = ", ".join(k for group in layout["panels"] for k in group)
        ttk.Checkbutton(
            fig_box,
            text=f"{layout['label']}  ({keys})",
            variable=var,
        ).pack(anchor=tk.W, pady=1)

    result: dict[str, list[str] | None] = {"sheets": None, "figures": None}

    def _sheets_all(val: bool):
        for cat in catalog:
            if cat.get("available"):
                sheet_vars[cat["id"]].set(val)

    def _figs_all(val: bool):
        for v in fig_vars.values():
            v.set(val)

    def _ok():
        sheets = [cid for cid, v in sheet_vars.items() if v.get()]
        figures = [fid for fid, v in fig_vars.items() if v.get()]
        if not sheets:
            messagebox.showinfo(
                "Plasticity",
                "Select at least one stimulation / sheet.",
                parent=root,
            )
            return
        if not figures:
            messagebox.showinfo(
                "Plasticity",
                "Select at least one figure / metric group.",
                parent=root,
            )
            return
        # keep catalog / layout order
        sheet_order = [c["id"] for c in catalog]
        fig_order = [layout["id"] for layout in FIGURE_LAYOUTS]
        result["sheets"] = [cid for cid in sheet_order if cid in set(sheets)]
        result["figures"] = [fid for fid in fig_order if fid in set(figures)]
        root.destroy()

    def _cancel():
        result["sheets"] = None
        result["figures"] = None
        root.destroy()

    btns = ttk.Frame(root, padding=10)
    btns.pack(fill=tk.X)
    ttk.Button(
        btns, text="All sheets", command=lambda: _sheets_all(True)
    ).pack(side=tk.LEFT, padx=3)
    ttk.Button(
        btns, text="Clear sheets", command=lambda: _sheets_all(False)
    ).pack(side=tk.LEFT, padx=3)
    ttk.Button(
        btns, text="All figures", command=lambda: _figs_all(True)
    ).pack(side=tk.LEFT, padx=3)
    ttk.Button(
        btns, text="Clear figures", command=lambda: _figs_all(False)
    ).pack(side=tk.LEFT, padx=3)
    ttk.Button(btns, text="Cancel", command=_cancel).pack(side=tk.RIGHT, padx=4)
    ttk.Button(btns, text="Run selected", command=_ok).pack(side=tk.RIGHT, padx=4)
    root.protocol("WM_DELETE_WINDOW", _cancel)
    root.mainloop()
    return result["sheets"], result["figures"]


def _ask_plasticity_selection_console(
    catalog: list[dict], out_dir: Path
) -> tuple[list[str] | None, list[str] | None]:
    print("\n=== Plasticity selection (console) ===")
    print(f"Output: {out_dir}/<sheet-name>/")
    print("\n1) Stimulations / sheets  (all | numbers/ids | cancel)")
    for i, cat in enumerate(catalog, start=1):
        mark = f" → {cat['resolved_sheet']!r}" if cat.get("available") else " [MISSING]"
        print(f"  {i:2d}. {cat['id']:22s}  {cat['label']}{mark}")
    raw_s = input("\nSheets > ").strip()
    if not raw_s or raw_s.lower() in {"none", "cancel", "q"}:
        return None, None
    sheets = _parse_sheet_tokens(catalog, raw_s if raw_s.lower() != "all" else "all")
    if raw_s.lower() == "all":
        sheets = [c["id"] for c in catalog if c.get("available")]

    print("\n2) Figures / metrics  (all | numbers/ids | cancel)")
    for i, layout in enumerate(FIGURE_LAYOUTS, start=1):
        keys = ", ".join(k for group in layout["panels"] for k in group)
        print(f"  {i:2d}. {layout['id']:12s}  {layout['label']}  [{keys}]")
    raw_f = input("\nFigures > ").strip()
    if not raw_f or raw_f.lower() in {"none", "cancel", "q"}:
        return None, None
    figures = _parse_figure_tokens(raw_f if raw_f.lower() != "all" else "all")
    return sheets, figures


def ask_plasticity_selection(
    catalog: list[dict],
    out_dir: Path,
    *,
    cli_sheets: str | None = None,
    cli_figures: str | None = None,
) -> tuple[list[str] | None, list[str] | None]:
    """
    Interactive (or CLI) choice of sheets + figure groups.
    Returns (sheet_ids, figure_ids); (None, None) if cancelled.
    """
    if cli_sheets is not None and cli_figures is not None:
        return (
            _parse_sheet_tokens(catalog, cli_sheets),
            _parse_figure_tokens(cli_figures),
        )

    # One or both missing → prefer one combined GUI (pre-check CLI parts after)
    if cli_sheets is None and cli_figures is None:
        try:
            return _ask_plasticity_selection_tk(catalog, out_dir)
        except Exception as exc:
            print(f"Selection window unavailable ({exc}); using console prompts.")
            return _ask_plasticity_selection_console(catalog, out_dir)

    # Partial CLI: still open the combined window so the other half is visible,
    # then override the CLI-provided half.
    try:
        sheets_ui, figures_ui = _ask_plasticity_selection_tk(catalog, out_dir)
    except Exception as exc:
        print(f"Selection window unavailable ({exc}); using console prompts.")
        sheets_ui, figures_ui = _ask_plasticity_selection_console(catalog, out_dir)
    if sheets_ui is None and figures_ui is None:
        return None, None
    sheets = (
        _parse_sheet_tokens(catalog, cli_sheets)
        if cli_sheets is not None
        else sheets_ui
    )
    figures = (
        _parse_figure_tokens(cli_figures)
        if cli_figures is not None
        else figures_ui
    )
    return sheets, figures


def ask_data_folder(cli_folder: str | None = None) -> Path:
    if cli_folder:
        folder = Path(cli_folder).expanduser()
        if not folder.is_dir():
            print(f"Folder not found: {folder}")
            sys.exit(1)
        return folder

    # Prefer a folder dialog (same spirit as general-properties GUI)
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        _bring_tk_to_front(root)
        chosen = filedialog.askdirectory(
            parent=root,
            title=f"Select folder with {EXCEL_NAME}",
            mustexist=True,
        )
        root.destroy()
        if chosen:
            folder = Path(chosen).expanduser()
            if folder.is_dir():
                return folder
            print(f"Folder not found: {folder}")
            sys.exit(1)
        # cancelled dialog → try console if interactive
    except Exception as exc:
        print(f"Folder dialog unavailable ({exc}); using console.")

    if not sys.stdin.isatty():
        print(
            "Non-interactive session: pass --folder PATH "
            "(no folder dialog could be shown)."
        )
        sys.exit(1)
    print("Enter the folder that contains the Excel file:")
    print(f"  (expected file name: {EXCEL_NAME})")
    raw = input("> ").strip().strip('"').strip("'")
    if not raw:
        print("No folder given. Exit.")
        sys.exit(1)
    folder = Path(raw).expanduser()
    if not folder.is_dir():
        print(f"Folder not found: {folder}")
        sys.exit(1)
    return folder


def find_excel(folder: Path) -> Path:
    preferred = folder / EXCEL_NAME
    if preferred.is_file():
        return preferred
    for alias in EXCEL_NAME_ALIASES:
        alt = folder / alias
        if alt.is_file():
            print(f"Using Excel: {alt.name}")
            return alt
    candidates = sorted(p for p in folder.glob("*.xlsx") if not p.name.startswith("~$"))
    plotting = [p for p in candidates if "plotting" in p.name.lower().replace(" ", "_")]
    if len(plotting) == 1:
        print(f"Using Excel: {plotting[0].name}")
        return plotting[0]
    print(f"Excel not found: {preferred}")
    if candidates:
        print("xlsx files in folder:")
        for p in candidates:
            print(f"  - {p.name}")
    sys.exit(1)


def format_p(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return "n/a"
    if p < 0.001:
        return "p<0.001"
    return f"p={p:.3f}"


def p_to_stars(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return "ns"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def _holm_adjust(pvals: list[float | None]) -> list[float | None]:
    """Holm–Bonferroni: ranked p multiplied by (m−rank); monotone envelope.
    Strictest (smallest) p is treated like Bonferroni: threshold ≈ 0.05/m.
    """
    indexed = [(i, p) for i, p in enumerate(pvals) if p is not None and np.isfinite(p)]
    out: list[float | None] = [None] * len(pvals)
    if not indexed:
        return out
    indexed.sort(key=lambda t: t[1])
    m = len(indexed)
    adj_running = 0.0
    for rank, (i, p) in enumerate(indexed):
        adj = (m - rank) * float(p)
        adj_running = max(adj_running, adj)
        out[i] = float(min(1.0, adj_running))
    return out


def _bh_fdr_adjust(pvals: list[float | None]) -> list[float | None]:
    """Benjamini–Hochberg FDR (less conservative than Holm when many times)."""
    indexed = [(i, p) for i, p in enumerate(pvals) if p is not None and np.isfinite(p)]
    out: list[float | None] = [None] * len(pvals)
    if not indexed:
        return out
    indexed.sort(key=lambda t: t[1])
    m = len(indexed)
    # step-up from largest p
    adj_running = 1.0
    tmp = [None] * m
    for rank_from_end, (pos, (i, p)) in enumerate(reversed(list(enumerate(indexed)))):
        # rank 1 = smallest p → multiplier m/1; rank m → m/m
        rank = pos + 1
        adj = (m / float(rank)) * float(p)
        adj_running = min(adj_running, adj)
        tmp[pos] = float(min(1.0, adj_running))
    for pos, (i, _p) in enumerate(indexed):
        out[i] = tmp[pos]
    return out


def shapiro_ok(x: np.ndarray) -> tuple[bool, float | None]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return False, None
    if len(x) > 5000:
        rng = np.random.default_rng(0)
        x = rng.choice(x, size=5000, replace=False)
    try:
        _w, p = stats.shapiro(x)
        return bool(p > SHAPIRO_ALPHA), float(p)
    except Exception:
        return False, None


def choose_posthoc_method(baseline: np.ndarray, policy: str | None = None) -> str:
    """
    One test for all post times of a curve (do not mix Welch/MW across times).

    Both Welch and Mann–Whitney assume *independent* samples (here: pairs at
    one post time vs pooled baseline values — unpaired between the two groups).

    auto:
      - Shapiro on the baseline pool
      - normal → Welch t-test (independent, unequal variance, approx. normal)
      - not normal → Mann–Whitney U (independent, non-parametric / non-normal)
    """
    pol = (policy or POSTHOC_TEST).lower().strip()
    if pol in ("welch", "t", "ttest"):
        return "welch"
    if pol in ("mw", "mannwhitney", "mann-whitney", "u"):
        return "mw"
    ok, _ = shapiro_ok(baseline)
    return "welch" if ok else "mw"


def compare_to_baseline(
    post: np.ndarray,
    baseline: np.ndarray,
    *,
    method: str = "mw",
) -> dict:
    """Unpaired post vs baseline (independent groups) with a fixed method."""
    a = np.asarray(post, dtype=float)
    b = np.asarray(baseline, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    out = {
        "n_post": int(len(a)),
        "n_base": int(len(b)),
        "p": float("nan"),
        "test": "n/a",
    }
    if len(a) < 2 or len(b) < 2:
        return out
    m = method.lower().strip()
    if m == "welch":
        _stat, p = stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")
        out["test"] = "Welch t-test"
        out["p"] = float(p)
    else:
        _stat, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        out["test"] = "Mann–Whitney U"
        out["p"] = float(p)
    return out


# ---------------------------------------------------------------------------
# Load Alternating sheet
# ---------------------------------------------------------------------------
def load_alternating_sheet(
    excel_path: Path,
    sheet_name: str | None = None,
    *,
    preferred_names: tuple[str, ...] | list[str] | None = None,
    category_id: str | None = None,
) -> dict | None:
    """
    Returns:
      times: (n_t,)
      metrics: {key: (n_t, n_pairs) float}
      ylabels: {key: str}
      directions: {key: "12"|"21"|"ch0"|"ch2"}
      pair_ids: list[str] length n_pairs
      sheet: str
      category_id: str | None
      category_label: str
    """
    if preferred_names is not None:
        preferred = tuple(preferred_names)
    elif sheet_name is not None:
        preferred = (sheet_name,)
    else:
        preferred = SHEET_ALIASES
    sheet = resolve_sheet_name(excel_path, preferred)
    if sheet is None:
        print(
            f"Plasticity sheet not found "
            f"(wanted {preferred!r}; available: {_excel_sheet_names(excel_path)})."
        )
        return None
    print(f"Plasticity sheet: {sheet!r}")
    raw = pd.read_excel(excel_path, sheet_name=sheet, header=None)
    if raw.shape[0] < 3 or raw.shape[1] < 3:
        print("Plasticity sheet too small; skipping.")
        return None

    pair_row = raw.iloc[0].tolist()
    header_row = [
        (str(v).strip() if pd.notna(v) else f"col{j}")
        for j, v in enumerate(raw.iloc[1].tolist())
    ]
    body = raw.iloc[2:].copy()

    # Time column: first header matching "time"
    time_col = 0
    for j, h in enumerate(header_row):
        if "time" in _norm_header(h):
            time_col = j
            break
    times_all = pd.to_numeric(body.iloc[:, time_col], errors="coerce").to_numpy(dtype=float)
    row_ok = np.isfinite(times_all)
    if int(row_ok.sum()) < 2:
        print("Plasticity: fewer than 2 finite times; skipping.")
        return None
    times = times_all[row_ok]

    # Forward-fill pair IDs across merged cells
    pair_ids_by_col: list[str | None] = []
    last = None
    for j, v in enumerate(pair_row):
        if j == time_col:
            pair_ids_by_col.append(None)
            continue
        if pd.notna(v) and str(v).strip() and not str(v).strip().lower().startswith("unnamed"):
            last = str(v).strip()
        pair_ids_by_col.append(last)

    # Locate sample blocks: columns where header matches CC12 (block starts)
    block_starts = [
        j
        for j, h in enumerate(header_row)
        if j != time_col and _header_matches(h, METRICS[0][1])
    ]
    if not block_starts:
        # fallback: treat each contiguous run of matched metric cols as one block
        print("Plasticity: no CC12 block starts found; trying flat column match.")
        block_starts = []

    # Unique ordered pair list from block starts (or from pair_ids)
    if block_starts:
        pair_ids = []
        for j in block_starts:
            pid = pair_ids_by_col[j] if j < len(pair_ids_by_col) else None
            pair_ids.append(pid or f"pair{len(pair_ids)+1}")
    else:
        # one synthetic block spanning all metric columns
        block_starts = [time_col + 1]
        pair_ids = ["all"]

    n_pairs = len(block_starts)
    # Block width: distance to next start (or end)
    block_ends = []
    for i, s in enumerate(block_starts):
        if i + 1 < len(block_starts):
            block_ends.append(block_starts[i + 1])
        else:
            block_ends.append(len(header_row))

    metrics: dict[str, np.ndarray] = {}
    ylabels: dict[str, str] = {}
    directions: dict[str, str] = {}

    for key, aliases, ylab, direction in METRICS:
        cols = []
        for s, e in zip(block_starts, block_ends):
            found = None
            for j in range(s, e):
                if j == time_col:
                    continue
                if _header_matches(header_row[j], aliases):
                    found = j
                    break
            if found is None:
                cols.append(np.full(int(row_ok.sum()), np.nan))
            else:
                vals = pd.to_numeric(body.iloc[:, found], errors="coerce").to_numpy(
                    dtype=float
                )
                cols.append(vals[row_ok])
        if all(np.all(~np.isfinite(c)) for c in cols):
            continue
        metrics[key] = np.column_stack(cols)
        ylabels[key] = ylab
        directions[key] = direction

    if not metrics:
        print(
            "Plasticity: no metrics matched "
            f"(header sample: {header_row[:15]}); skipping."
        )
        return None

    print(
        f"Plasticity: n_time={len(times)}, n_pairs={n_pairs}, "
        f"metrics={', '.join(metrics.keys())}"
    )
    print(f"  pair_ids: {pair_ids}")
    print(f"  times: {np.array2string(times, precision=4, separator=', ')}")
    # Peek first metric so Excel mapping can be checked by eye
    peek_key = next(iter(metrics))
    peek = metrics[peek_key]
    n_at = _n_at_times(peek)
    t_min_plot = choose_axis_t_min(times, n_at)
    print(
        f"  debug [{peek_key}] axis starts at t={t_min_plot:g} "
        f"(first n≥{MIN_N_FOR_AXIS_START}); per-pair values:"
    )
    for pi, pid in enumerate(pair_ids):
        bits = []
        for ti, t in enumerate(times):
            v = peek[ti, pi]
            if not np.isfinite(v):
                continue
            if t < t_min_plot - 1e-9:
                continue
            bits.append(f"{t:g}:{v:.4g}")
        print(f"    {pid}: " + ", ".join(bits[:16]) + (" …" if len(bits) > 16 else ""))

    cat = category_by_id(category_id) if category_id else None
    return {
        "times": times,
        "metrics": metrics,
        "ylabels": ylabels,
        "directions": directions,
        "pair_ids": pair_ids,
        "sheet": sheet,
        "n_pairs": n_pairs,
        "category_id": category_id,
        "category_label": (cat["label"] if cat else sheet),
        "windows": (cat.get("windows") if cat else None),
        "stat_epochs": (cat.get("stat_epochs") if cat else None),
    }


def dump_loaded_metrics_csv(data: dict, out_dir: Path) -> Path | None:
    """
    Write long-format CSV of everything loaded from Excel (for hand-check).
    Columns: time, pair_id, metric, value.

    If the file is locked (open in Excel → PermissionError), try a few
    alternate names; never abort the plotting run.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    times = np.asarray(data["times"], dtype=float)
    pair_ids = list(data.get("pair_ids") or [])
    rows = []
    for key, mat in data["metrics"].items():
        mat = np.asarray(mat, dtype=float)
        for pi in range(mat.shape[1]):
            pid = pair_ids[pi] if pi < len(pair_ids) else f"pair{pi+1}"
            for ti, t in enumerate(times):
                v = mat[ti, pi]
                if not np.isfinite(v):
                    continue
                rows.append(
                    {
                        "time_min": float(t),
                        "pair_id": pid,
                        "metric": key,
                        "value": float(v),
                    }
                )
    df = pd.DataFrame(rows)
    candidates = [
        out_dir / "00_loaded_metrics_debug.csv",
        out_dir / "00_loaded_metrics_debug_new.csv",
        out_dir / "00_loaded_metrics_debug_2.csv",
    ]
    last_err: Exception | None = None
    for path in candidates:
        try:
            df.to_csv(path, index=False)
            print(f"Debug CSV (check vs Excel): {path}")
            return path
        except PermissionError as exc:
            last_err = exc
            print(f"  (locked, skip {path.name})")
            continue
        except OSError as exc:
            last_err = exc
            print(f"  (could not write {path.name}: {exc})")
            continue
    print(
        "Warning: could not write debug CSV "
        f"(file open in Excel?). Continuing without it. ({last_err})"
    )
    return None


# ---------------------------------------------------------------------------
# Axis start / n(t)
# ---------------------------------------------------------------------------
def _n_at_times(mat: np.ndarray) -> np.ndarray:
    """n finite samples at each time (max across columns of a stacked set)."""
    mat = np.asarray(mat, dtype=float)
    if mat.ndim == 1:
        return np.array([int(np.isfinite(mat).sum())])
    return np.sum(np.isfinite(mat), axis=1).astype(int)


def choose_axis_t_min(times: np.ndarray, n_at_t: np.ndarray) -> float:
    """Earliest time with n ≥ MIN_N_FOR_AXIS_START (default 2); else min(times)."""
    times = np.asarray(times, dtype=float)
    n_at_t = np.asarray(n_at_t, dtype=int)
    ok = np.where(n_at_t >= MIN_N_FOR_AXIS_START)[0]
    if len(ok):
        return float(np.min(times[ok]))
    ok = np.where(n_at_t >= 1)[0]
    if len(ok):
        return float(np.min(times[ok]))
    return float(np.nanmin(times))


def choose_axis_t_max(times: np.ndarray, n_at_t: np.ndarray) -> float:
    """Last time with n ≥ 2; else last with n ≥ 1; else max(t)."""
    times = np.asarray(times, dtype=float)
    n_at_t = np.asarray(n_at_t, dtype=int)
    ok = np.where(n_at_t >= 2)[0]
    if len(ok):
        return float(times[ok[-1]])
    ok = np.where(n_at_t >= 1)[0]
    if len(ok):
        return float(times[ok[-1]])
    return float(np.nanmax(times))


def baseline_mask_on_plot(times: np.ndarray, n_at_t: np.ndarray) -> np.ndarray:
    """
    Baseline times that appear on the figure x-axis:
    t ≤ 0 and t ≥ axis start (first time with n ≥ MIN_N_FOR_AXIS_START).
    Empty early times (n < threshold, left of the axis) are excluded from the pool.
    """
    times = np.asarray(times, dtype=float)
    n_at_t = np.asarray(n_at_t, dtype=int)
    t_min = choose_axis_t_min(times, n_at_t)
    return (times <= 0) & (times >= t_min - 1e-9)


def nice_time_ticks(t_min: float, t_max: float, step: float = 5.0) -> np.ndarray:
    """Readable x ticks at multiples of `step` (e.g. …, −5, 0, 5, 10, …), always include 0 if in range."""
    if not np.isfinite(t_min) or not np.isfinite(t_max) or t_max < t_min:
        return np.array([0.0])
    lo = np.floor(t_min / step) * step
    hi = np.ceil(t_max / step) * step
    ticks = np.arange(lo, hi + 0.5 * step, step, dtype=float)
    # keep ticks that sit inside [t_min, t_max] with a small pad, plus endpoints if helpful
    ticks = ticks[(ticks >= t_min - 1e-9) & (ticks <= t_max + 1e-9)]
    if ticks.size == 0:
        ticks = np.array([t_min, t_max], dtype=float)
    return ticks


def choose_ylim_from_bands(
    means_sems: list[tuple[np.ndarray, np.ndarray]],
    *,
    include_one: bool = True,
) -> tuple[float, float]:
    """
    Adaptive y-limits from mean±SEM bands so potentiation is not clipped.
    Always includes 0 (floor) and usually 1.0; pads by Y_PAD_FRAC of the span.
    """
    lows: list[float] = []
    highs: list[float] = []
    for mean, sem in means_sems:
        m = np.asarray(mean, dtype=float)
        s = np.asarray(sem, dtype=float)
        ok = np.isfinite(m)
        if not ok.any():
            continue
        s_ok = np.where(np.isfinite(s[ok]), s[ok], 0.0)
        lows.append(float(np.nanmin(m[ok] - s_ok)))
        highs.append(float(np.nanmax(m[ok] + s_ok)))
    if not highs:
        return float(Y_MIN_FLOOR), float(Y_MAX_DEFAULT)
    y0 = min(lows)
    y1 = max(highs)
    if include_one:
        y0 = min(y0, 1.0)
        y1 = max(y1, 1.0)
    y0 = min(y0, Y_MIN_FLOOR)
    # room for FDR stars near the top (~8% of span or at least 0.12)
    span = max(y1 - y0, 0.2)
    pad = max(Y_PAD_FRAC * span, 0.08)
    star_room = max(0.12, 0.10 * span)
    y_min = y0 - pad
    y_max = y1 + pad + star_room
    # keep a modest floor so tiny noise doesn't squash the view
    if y_min > Y_MIN_FLOOR:
        y_min = Y_MIN_FLOOR
    if y_max < Y_MAX_DEFAULT and y1 <= Y_MAX_DEFAULT:
        # depression-only / flat around 1 → keep familiar 0–1.5
        y_max = max(y_max, Y_MAX_DEFAULT)
    return float(y_min), float(y_max)


# ---------------------------------------------------------------------------
# Stats: omnibus time effect + post times vs pooled baseline
# ---------------------------------------------------------------------------
def omnibus_time_effect(mat: np.ndarray, times: np.ndarray) -> dict:
    """
    Overall time effect across observed time levels (within-pair dependence).
    Prefer LMM (y ~ C(time), random intercept by pair); else cluster-OLS;
    else Kruskal–Wallis across time bins.
    """
    times = np.asarray(times, dtype=float)
    mat = np.asarray(mat, dtype=float)
    out: dict = {
        "omnibus_p": float("nan"),
        "omnibus_stat": float("nan"),
        "omnibus_df": None,
        "omnibus_method": "n/a",
        "omnibus_note": "",
        "omnibus_sig": False,
    }
    rows: list[dict] = []
    for s in range(mat.shape[1]):
        for t_i in range(mat.shape[0]):
            y = mat[t_i, s]
            if not (np.isfinite(y) and np.isfinite(times[t_i])):
                continue
            rows.append({"y": float(y), "time": float(times[t_i]), "sample": int(s)})
    if len(rows) < 6:
        out["omnibus_note"] = "too few observations"
        return out
    long_df = pd.DataFrame(rows)
    n_samp = int(long_df["sample"].nunique())
    n_time = int(long_df["time"].nunique())
    if n_samp < 3 or n_time < 2:
        out["omnibus_note"] = "need ≥3 pairs and ≥2 time levels"
        return out

    # 1) LMM / cluster-OLS (same spirit as dCCIV baseline plots)
    try:
        import statsmodels.formula.api as smf

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                full = smf.mixedlm(
                    "y ~ C(time)", long_df, groups=long_df["sample"]
                ).fit(reml=False, method="lbfgs")
                null = smf.mixedlm(
                    "y ~ 1", long_df, groups=long_df["sample"]
                ).fit(reml=False, method="lbfgs")
            cov_re = np.asarray(full.cov_re, dtype=float)
            re_var = float(np.trace(cov_re)) if cov_re.size else 0.0
            if np.isfinite(re_var) and re_var > 1e-10:
                lr = float(max(0.0, 2.0 * (full.llf - null.llf)))
                df_diff = max(int(n_time - 1), 1)
                out["omnibus_stat"] = lr
                out["omnibus_df"] = df_diff
                out["omnibus_p"] = float(stats.chi2.sf(lr, df_diff))
                out["omnibus_method"] = "LMM"
                out["omnibus_note"] = "OK"
                out["omnibus_sig"] = bool(out["omnibus_p"] < OMNIBUS_ALPHA)
                return out
            out["omnibus_note"] = "LMM RE~0; cluster-OLS"
        except Exception as exc:
            out["omnibus_note"] = f"LMM unavailable ({exc}); cluster-OLS"

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.ols("y ~ C(time)", data=long_df).fit(
                cov_type="cluster",
                cov_kwds={"groups": long_df["sample"]},
            )
        terms = [name for name in fit.params.index if name.startswith("C(time)")]
        if terms:
            hyp = " = 0, ".join(terms) + " = 0"
            ft = fit.f_test(hyp)
            out["omnibus_stat"] = float(np.asarray(ft.fvalue).ravel()[0])
            df_num = (
                int(np.asarray(ft.df_num).ravel()[0])
                if ft.df_num is not None
                else len(terms)
            )
            out["omnibus_df"] = df_num
            out["omnibus_p"] = float(np.asarray(ft.pvalue).ravel()[0])
            out["omnibus_method"] = "cluster-OLS"
            out["omnibus_note"] = (out["omnibus_note"] + "; OK").strip("; ")
            out["omnibus_sig"] = bool(out["omnibus_p"] < OMNIBUS_ALPHA)
            return out
    except Exception as exc:
        out["omnibus_note"] = f"parametric omnibus failed ({exc}); Kruskal–Wallis"

    # 2) Fallback: Kruskal–Wallis across time bins
    groups = []
    for t in sorted(long_df["time"].unique()):
        g = long_df.loc[long_df["time"] == t, "y"].to_numpy(dtype=float)
        g = g[np.isfinite(g)]
        if len(g) >= 1:
            groups.append(g)
    if len(groups) < 2:
        out["omnibus_note"] = "KW: <2 groups"
        return out
    try:
        h, p = stats.kruskal(*groups)
        out["omnibus_stat"] = float(h)
        out["omnibus_df"] = len(groups) - 1
        out["omnibus_p"] = float(p)
        out["omnibus_method"] = "Kruskal–Wallis"
        out["omnibus_note"] = out["omnibus_note"] or "OK"
        out["omnibus_sig"] = bool(out["omnibus_p"] < OMNIBUS_ALPHA)
    except Exception as exc:
        out["omnibus_note"] = f"KW failed: {exc}"
    return out


def _epoch_time_mask(
    times: np.ndarray,
    t0: float,
    t1: float | None,
    *,
    open_left: bool = False,
) -> np.ndarray:
    """Boolean mask for predefined interval times. open_left → times > t0."""
    times = np.asarray(times, dtype=float)
    if open_left:
        m = times > float(t0)
    else:
        m = times >= float(t0)
    if t1 is not None:
        m = m & (times <= float(t1))
    return m


def _epoch_span_text(ep: dict) -> str:
    """Human-readable time span, e.g. '3–20 min' or '>5 min → end'."""
    t0 = float(ep.get("t0", 0.0))
    t1 = ep.get("t1")
    open_left = bool(ep.get("open_left", False))
    if open_left:
        left = f">{t0:g}"
    else:
        left = f"{t0:g}"
    if t1 is None:
        return f"{left} min → end" if open_left else f"≥{t0:g} min"
    return f"{left}–{float(t1):g} min"


def stat_epoch_stats(
    mat: np.ndarray,
    times: np.ndarray,
    epochs: list[dict] | None,
    *,
    adjust: str | None = None,
) -> dict:
    """
    Predefined interval summary.

    For each pair and each interval:
      delta = mean(y in interval) − that pair's baseline mean
    Then Wilcoxon signed-rank of those deltas vs 0 (two-sided).

    Holm (default for intervals) adjusts across intervals within the metric
    when ≥2 windows are defined. Stars use Holm; figures also show raw p.
    """
    # Intervals use Holm by default (not the time-course FDR default).
    if adjust is None:
        adjust = "holm"
    times = np.asarray(times, dtype=float)
    mat = np.asarray(mat, dtype=float)
    out: dict = {"epochs": [], "note": "n/a", "adjust": "none"}
    if not epochs:
        out["note"] = "no predefined intervals for this category"
        return out

    bmean = _sample_baseline_means(mat, times)
    n_samp = mat.shape[1]
    results = []
    for ep in epochs:
        t0 = float(ep.get("t0", 0.0))
        t1 = ep.get("t1")
        t1_f = None if t1 is None else float(t1)
        open_left = bool(ep.get("open_left", False))
        label = str(ep.get("label") or f"{t0:g}–{'end' if t1_f is None else f'{t1_f:g}'}")
        mask = _epoch_time_mask(times, t0, t1_f, open_left=open_left)
        deltas = np.full(n_samp, np.nan, dtype=float)
        n_times_used = int(np.sum(mask))
        for s in range(n_samp):
            if not np.isfinite(bmean[s]):
                continue
            y = mat[mask, s]
            y = y[np.isfinite(y)]
            if y.size < 1:
                continue
            deltas[s] = float(np.mean(y) - float(bmean[s]))

        x = deltas[np.isfinite(deltas)]
        block = {
            "label": label,
            "span": _epoch_span_text(
                {"t0": t0, "t1": t1_f, "open_left": open_left}
            ),
            "t0": t0,
            "t1": t1_f,
            "open_left": open_left,
            "n_times": n_times_used,
            "n": int(len(x)),
            "mean": float("nan"),
            "sem": float("nan"),
            "p_raw": float("nan"),
            "p_fdr": float("nan"),
            "p_holm": float("nan"),
            "p": float("nan"),  # Holm (default) for stars
            "test": "n/a",
            "stars": "ns",
            "deltas": deltas,
        }
        if len(x) >= 3:
            block["mean"] = float(np.mean(x))
            block["sem"] = float(stats.sem(x)) if len(x) >= 2 else 0.0
            if np.allclose(x, 0.0):
                block["p_raw"] = 1.0
                block["test"] = "Wilcoxon vs 0"
            else:
                try:
                    res = stats.wilcoxon(
                        x, alternative="two-sided", zero_method="wilcox"
                    )
                    block["p_raw"] = float(res.pvalue)
                    block["test"] = "Wilcoxon vs 0"
                except Exception:
                    res = stats.ttest_1samp(x, popmean=0.0)
                    block["p_raw"] = float(res.pvalue)
                    block["test"] = "t-test vs 0"
        results.append(block)

    # FDR / Holm across intervals of this metric (m=1 → unchanged)
    raw_list: list[float | None] = [
        (float(b["p_raw"]) if np.isfinite(b["p_raw"]) else None) for b in results
    ]
    adj_fdr = _bh_fdr_adjust(raw_list)
    adj_holm = _holm_adjust(raw_list)
    method = (adjust or "holm").lower().strip()
    if method not in ("fdr", "holm", "none"):
        method = "holm"
    for i, b in enumerate(results):
        if adj_fdr[i] is not None:
            b["p_fdr"] = float(adj_fdr[i])
        if adj_holm[i] is not None:
            b["p_holm"] = float(adj_holm[i])
        if method == "fdr":
            b["p"] = b["p_fdr"]
        elif method == "none":
            b["p"] = b["p_raw"]
        else:
            method = "holm"
            b["p"] = b["p_holm"]
        b["stars"] = p_to_stars(b["p"] if np.isfinite(b["p"]) else None)

    out["epochs"] = results
    out["adjust"] = method
    out["note"] = (
        "Predefined intervals: per-pair mean(y) − baseline; Wilcoxon vs 0; "
        f"{method.upper() if method != 'none' else 'no'} adjust across "
        f"{len(results)} interval(s) within the metric"
    )
    return out


def post_vs_baseline_stats(
    mat: np.ndarray,
    times: np.ndarray,
    *,
    adjust: str | None = None,
    omnibus_gate: bool | None = None,
    stat_epochs: list[dict] | None = None,
) -> dict:
    """
    Extra step (optional): omnibus time effect.
    Then for each t > 0: compare vs pooled baseline on the *plotted* window
    (t ≤ 0 and t ≥ axis start, same as the figure — not empty early times).
    Stars are drawn only if omnibus is significant (when gate is on).
    `adjust`: "none" | "fdr" | "holm".
    """
    if adjust is None:
        adjust = P_ADJUST_METHOD
    if omnibus_gate is None:
        omnibus_gate = USE_OMNIBUS_GATE
    times = np.asarray(times, dtype=float)
    mat = np.asarray(mat, dtype=float)
    omni = omnibus_time_effect(mat, times)

    n_at_t = _n_at_times(mat)
    base_mask = baseline_mask_on_plot(times, n_at_t)
    post_mask = times > 0
    baseline = mat[base_mask, :].ravel()
    baseline = baseline[np.isfinite(baseline)]
    # One test family for every post time (no mixing Welch/MW along the curve)
    posthoc_method = choose_posthoc_method(baseline)

    raw_p: list[float | None] = [None] * len(times)
    tests: list[str] = ["n/a"] * len(times)
    n_post: list[int] = [0] * len(times)
    for i, t in enumerate(times):
        if not post_mask[i]:
            continue
        post = mat[i, :]
        post = post[np.isfinite(post)]
        n_post[i] = int(len(post))
        if len(post) < 2 or len(baseline) < 2:
            continue
        res = compare_to_baseline(post, baseline, method=posthoc_method)
        tests[i] = res["test"]
        raw_p[i] = res["p"] if np.isfinite(res["p"]) else None

    # Adjust only over post times that were tested
    post_idx = [i for i, t in enumerate(times) if post_mask[i] and raw_p[i] is not None]
    post_p = [raw_p[i] for i in post_idx]
    adj_fdr = _bh_fdr_adjust(post_p)
    adj_holm = _holm_adjust(post_p)
    p_fdr: list[float | None] = [None] * len(times)
    p_holm: list[float | None] = [None] * len(times)
    for k, i in enumerate(post_idx):
        p_fdr[i] = adj_fdr[k]
        p_holm[i] = adj_holm[k]

    method = (adjust or "none").lower().strip()
    if method == "fdr":
        p_star = list(p_fdr)
    elif method == "holm":
        p_star = list(p_holm)
    else:
        p_star = list(raw_p)
        method = "none"

    gate_ok = True
    if omnibus_gate:
        # If omnibus could not be computed, do not block stars — note it.
        if np.isfinite(omni["omnibus_p"]):
            gate_ok = bool(omni["omnibus_sig"])
        else:
            gate_ok = True
            omni["omnibus_note"] = (omni.get("omnibus_note") or "") + "; gate skipped (no p)"

    # p used for plotting stars (None → no star) when gate fails
    p_plot: list[float | None]
    if gate_ok:
        p_plot = p_star
    else:
        p_plot = [None] * len(times)

    cluster = temporal_cluster_stats(mat, times)
    auc = auc_post_stats(mat, times)
    base_stab = baseline_stability_stats(mat, times)
    # Interval strip uses Holm across windows (independent of time-course FDR).
    epochs_stats = stat_epoch_stats(mat, times, stat_epochs, adjust="holm")

    return {
        "baseline_n": int(len(baseline)),
        "raw_p": raw_p,
        "p_adj": p_plot,
        "p_star_ungated": p_star,
        "p_fdr": p_fdr,
        "p_holm": p_holm,
        "adjust": method,
        "tests": tests,
        "n_post": n_post,
        "omnibus": omni,
        "omnibus_gate": bool(omnibus_gate),
        "omnibus_gate_ok": bool(gate_ok),
        "posthoc_method": posthoc_method,
        "cluster": cluster,
        "auc": auc,
        "epochs_stats": epochs_stats,
        "baseline_stability": base_stab,
    }


def _sample_baseline_means(mat: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Per-pair mean over baseline times that appear on the plot x-axis."""
    times = np.asarray(times, dtype=float)
    mat = np.asarray(mat, dtype=float)
    base = baseline_mask_on_plot(times, _n_at_times(mat))
    if not np.any(base):
        base = times <= 0
    with np.errstate(all="ignore"):
        b = np.nanmean(mat[base, :], axis=0)
    return np.asarray(b, dtype=float)


def _one_sample_t_p(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2 or np.allclose(x, 0.0):
        return 0.0, 1.0
    try:
        res = stats.ttest_1samp(x, popmean=0.0, nan_policy="omit")
        t = float(res.statistic) if np.isfinite(res.statistic) else 0.0
        p = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
        return t, p
    except Exception:
        return 0.0, 1.0


def _contiguous_clusters(
    sig: np.ndarray,
    mass: np.ndarray,
    *,
    bridgeable: np.ndarray | None = None,
    max_gap: int = 0,
) -> list[tuple[int, int, float]]:
    """
    Contiguous runs of significant times, optionally bridging holes.

    - bridgeable[i]=True (e.g. missing / untested): never breaks a cluster
    - up to `max_gap` consecutive non-sig, non-bridgeable points may sit
      between sig points without splitting (mass still sums only sig points)
    """
    sig = np.asarray(sig, dtype=bool)
    mass = np.asarray(mass, dtype=float)
    n = len(sig)
    if bridgeable is None:
        bridgeable = np.zeros(n, dtype=bool)
    else:
        bridgeable = np.asarray(bridgeable, dtype=bool)
    max_gap = max(0, int(max_gap))
    out: list[tuple[int, int, float]] = []
    i = 0
    while i < n:
        if not sig[i]:
            i += 1
            continue
        j = i + 1
        gap = 0
        while j < n:
            if sig[j]:
                gap = 0
                j += 1
                continue
            if bridgeable[j]:
                j += 1
                continue
            if gap < max_gap:
                gap += 1
                j += 1
                continue
            break
        # trim trailing non-sig / bridge from the end so span ends on a sig point
        j_end = j
        while j_end > i and not sig[j_end - 1]:
            j_end -= 1
        mass_sum = float(np.nansum(mass[i:j_end][sig[i:j_end]]))
        out.append((i, j_end, mass_sum))
        i = j_end if j_end > i else j
    return out


def baseline_stability_stats(mat: np.ndarray, times: np.ndarray) -> dict:
    """
    Is the pre-stim baseline (t≤0) flat over time?

    Uses the same omnibus machinery restricted to baseline times, plus
    earliest vs latest baseline time (Welch/MW once). Flag drift if omnibus
    p < 0.05 — then pooling all t≤0 as one baseline is questionable.
    """
    times = np.asarray(times, dtype=float)
    mat = np.asarray(mat, dtype=float)
    base_mask = baseline_mask_on_plot(times, _n_at_times(mat))
    base_idx = np.where(base_mask)[0]
    out: dict = {
        "n_times": int(len(base_idx)),
        "omnibus_p": float("nan"),
        "omnibus_method": "n/a",
        "omnibus_sig": False,
        "early_late_p": float("nan"),
        "early_t": float("nan"),
        "late_t": float("nan"),
        "early_late_test": "n/a",
        "stable": True,
        "note": "",
    }
    if len(base_idx) < 2:
        out["note"] = "need ≥2 plotted baseline times"
        out["stable"] = True  # cannot detect drift
        return out

    # Omnibus on plotted baseline window only
    omni = omnibus_time_effect(mat[base_idx, :], times[base_idx])
    out["omnibus_p"] = omni.get("omnibus_p", float("nan"))
    out["omnibus_method"] = omni.get("omnibus_method", "n/a")
    out["omnibus_sig"] = bool(omni.get("omnibus_sig"))
    out["note"] = omni.get("omnibus_note", "")

    # Earliest vs latest baseline time with enough n
    t_base = times[base_idx]
    order = np.argsort(t_base)
    early_i = int(base_idx[order[0]])
    late_i = int(base_idx[order[-1]])
    out["early_t"] = float(times[early_i])
    out["late_t"] = float(times[late_i])
    a = mat[early_i, :]
    b = mat[late_i, :]
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) >= 2 and len(b) >= 2 and early_i != late_i:
        method = choose_posthoc_method(np.concatenate([a, b]))
        res = compare_to_baseline(a, b, method=method)
        # compare_to_baseline names are post vs baseline; here early vs late
        out["early_late_p"] = res["p"]
        out["early_late_test"] = res["test"] + " (early vs late baseline)"

    drifting = bool(
        (np.isfinite(out["omnibus_p"]) and out["omnibus_p"] < OMNIBUS_ALPHA)
        or (
            np.isfinite(out["early_late_p"])
            and out["early_late_p"] < OMNIBUS_ALPHA
        )
    )
    out["stable"] = not drifting
    if drifting:
        out["note"] = (out["note"] + "; DRIFT — pooling t≤0 may be unfair").strip("; ")
    return out


def temporal_cluster_stats(
    mat: np.ndarray,
    times: np.ndarray,
    *,
    alpha: float | None = None,
    n_perm: int | None = None,
    seed: int = CLUSTER_SEED,
    max_gap: int | None = None,
    min_points: int | None = None,
) -> dict:
    """
    Epoch-free temporal cluster test on baseline-subtracted post series.

    For each pair: delta(t) = y(t) − mean(y at t≤0).
    At each t>0: one-sample t on deltas across pairs (raw p, no FDR).
    Cluster = ≥ min_points significant times bridged across missing points
    and up to `max_gap` consecutive ns times; mass = sum |t| over sig only.
    Null: sign-flip each pair's whole delta series (n_perm).
    """
    if alpha is None:
        alpha = CLUSTER_ALPHA
    if n_perm is None:
        n_perm = CLUSTER_N_PERM
    if max_gap is None:
        max_gap = CLUSTER_MAX_GAP
    if min_points is None:
        min_points = CLUSTER_MIN_POINTS
    min_points = max(1, int(min_points))
    times = np.asarray(times, dtype=float)
    mat = np.asarray(mat, dtype=float)
    post_idx = np.where(times > 0)[0]
    empty = {
        "clusters": [],
        "post_idx": post_idx,
        "tstats": np.array([]),
        "pvals": np.array([]),
        "tested": np.array([]),
        "alpha": float(alpha),
        "n_perm": int(n_perm),
        "max_gap": int(max_gap),
        "min_points": int(min_points),
        "note": "",
    }
    if len(post_idx) < 1:
        empty["note"] = "no post times"
        return empty
    bmean = _sample_baseline_means(mat, times)
    deltas = mat[post_idx, :] - bmean[np.newaxis, :]
    n_post, n_samp = deltas.shape
    if n_samp < 2:
        empty["note"] = "need ≥2 pairs"
        return empty

    tstats = np.zeros(n_post, dtype=float)
    pvals = np.ones(n_post, dtype=float)
    tested = np.zeros(n_post, dtype=bool)
    for k in range(n_post):
        x = deltas[k, :]
        x = x[np.isfinite(x)]
        if len(x) < 2:
            tested[k] = False
            tstats[k], pvals[k] = 0.0, 1.0
            continue
        tested[k] = True
        tstats[k], pvals[k] = _one_sample_t_p(x)
    sig = tested & (pvals < alpha)
    bridgeable = ~tested  # missing / too few samples: do not split clusters
    mass = np.abs(tstats)
    obs = _contiguous_clusters(
        sig, mass, bridgeable=bridgeable, max_gap=int(max_gap)
    )
    # Keep only stretches with enough significant times (≥2 by default)
    obs = [c for c in obs if int(np.sum(sig[c[0] : c[1]])) >= min_points]

    rng = np.random.default_rng(seed)
    null_max = np.zeros(int(n_perm), dtype=float)
    for b in range(int(n_perm)):
        signs = rng.choice(np.array([-1.0, 1.0]), size=n_samp)
        dperm = deltas * signs[np.newaxis, :]
        ts = np.zeros(n_post, dtype=float)
        ps = np.ones(n_post, dtype=float)
        tested_p = np.zeros(n_post, dtype=bool)
        for k in range(n_post):
            x = dperm[k, :]
            x = x[np.isfinite(x)]
            if len(x) < 2:
                continue
            tested_p[k] = True
            ts[k], ps[k] = _one_sample_t_p(x)
        sig_p = tested_p & (ps < alpha)
        cl = _contiguous_clusters(
            sig_p,
            np.abs(ts),
            bridgeable=~tested_p,
            max_gap=int(max_gap),
        )
        cl = [c for c in cl if int(np.sum(sig_p[c[0] : c[1]])) >= min_points]
        null_max[b] = max((c[2] for c in cl), default=0.0)

    clusters = []
    for i0, i1, m in obs:
        p_cl = float((1 + np.sum(null_max >= m - 1e-12)) / (1 + n_perm))
        n_sig = int(np.sum(sig[i0:i1]))
        clusters.append(
            {
                "t0": float(times[post_idx[i0]]),
                "t1": float(times[post_idx[i1 - 1]]),
                "i0": int(post_idx[i0]),
                "i1": int(post_idx[i1 - 1]),
                "n_times": int(i1 - i0),
                "n_sig": n_sig,
                "mass": float(m),
                "p": p_cl,
                "direction": "down" if float(np.nanmean(tstats[i0:i1][sig[i0:i1]])) < 0 else "up",
                "sig": bool(p_cl < alpha),
            }
        )
    return {
        "clusters": clusters,
        "post_idx": post_idx,
        "tstats": tstats,
        "pvals": pvals,
        "tested": tested,
        "alpha": float(alpha),
        "n_perm": int(n_perm),
        "max_gap": int(max_gap),
        "min_points": int(min_points),
        "note": (
            f"OK (bridge missing; max_gap={max_gap} ns; "
            f"min_points={min_points})"
        ),
    }


def auc_post_stats(mat: np.ndarray, times: np.ndarray) -> dict:
    """
    Epoch-free summary: per-pair signed AUC of (y − baseline_mean) for t>0
    (trapezoid over time in minutes), plus:
      pos-only — potentiation / growth area (deviations above baseline)
      neg-only — depression area (deviations below baseline)
    Group test: Wilcoxon signed-rank of AUCs vs 0.
    """
    times = np.asarray(times, dtype=float)
    mat = np.asarray(mat, dtype=float)
    post = times > 0
    t_post = times[post]
    bmean = _sample_baseline_means(mat, times)
    n_samp = mat.shape[1]
    auc_signed = np.full(n_samp, np.nan, dtype=float)
    auc_pos = np.full(n_samp, np.nan, dtype=float)
    auc_neg = np.full(n_samp, np.nan, dtype=float)

    def _trapz(y, x):
        if hasattr(np, "trapezoid"):
            return float(np.trapezoid(y, x))
        # NumPy 1.x
        return float(np.trapz(y, x))  # type: ignore[attr-defined]

    for s in range(n_samp):
        y = mat[post, s]
        ok = np.isfinite(y) & np.isfinite(t_post)
        if int(ok.sum()) < 2 or not np.isfinite(bmean[s]):
            continue
        dev = y[ok] - float(bmean[s])
        tt = t_post[ok]
        auc_signed[s] = _trapz(dev, tt)
        auc_pos[s] = _trapz(np.maximum(dev, 0.0), tt)
        auc_neg[s] = _trapz(np.minimum(dev, 0.0), tt)

    def _test_auc(vals: np.ndarray) -> dict:
        x = vals[np.isfinite(vals)]
        out = {
            "n": int(len(x)),
            "mean": float("nan"),
            "sem": float("nan"),
            "p": float("nan"),
            "test": "n/a",
            "stars": "ns",
        }
        if len(x) < 3:
            return out
        out["mean"] = float(np.mean(x))
        out["sem"] = float(stats.sem(x))
        if np.allclose(x, 0.0):
            out["p"] = 1.0
            out["test"] = "Wilcoxon vs 0"
            out["stars"] = "ns"
            return out
        try:
            res = stats.wilcoxon(x, alternative="two-sided", zero_method="wilcox")
            out["p"] = float(res.pvalue)
            out["test"] = "Wilcoxon vs 0"
        except Exception:
            res = stats.ttest_1samp(x, popmean=0.0)
            out["p"] = float(res.pvalue)
            out["test"] = "t-test vs 0"
        out["stars"] = p_to_stars(out["p"])
        return out

    signed = _test_auc(auc_signed)
    pos = _test_auc(auc_pos)
    neg = _test_auc(auc_neg)
    return {
        "auc_signed": auc_signed,
        "auc_pos": auc_pos,
        "auc_neg": auc_neg,
        "signed": signed,
        "pos": pos,
        "neg": neg,
        "unit": "norm·min",
        "note": (
            "AUC of (y − pair baseline mean) for t>0; "
            "pos = only above baseline (potentiation); "
            "neg = only below baseline (depression)"
        ),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _family_ylabel(key: str, ylabels: dict[str, str], present: list[str]) -> str:
    family = {
        "CC12": r"$CC$ (norm)",
        "CC21": r"$CC$ (norm)",
        "Gj12": r"$G_j$ (norm)",
        "Gj21": r"$G_j$ (norm)",
        "Rin0": r"$R_{in}$ (norm)",
        "Rin2": r"$R_{in}$ (norm)",
        "Vm0": r"$E_m$ (norm)",
        "Vm2": r"$E_m$ (norm)",
        "Spike12": r"spike amp (norm)",
        "Spike21": r"spike amp (norm)",
        "Spikelet12": r"spikelet amp (norm)",
        "Spikelet21": r"spikelet amp (norm)",
        "Ratio12": r"$CC_a$ (norm)",
        "Ratio21": r"$CC_a$ (norm)",
        "Onset12": r"onset delay (norm)",
        "Onset21": r"onset delay (norm)",
        "Peak12": r"peak delay (norm)",
        "Peak21": r"peak delay (norm)",
    }
    if len(present) == 1:
        return ylabels[present[0]]
    return family.get(present[0], "normalised value")


def _collect_panel_ylim_bands(
    times: np.ndarray,
    keys: list[str],
    data: dict,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Mean±SEM bands for adaptive ylim (optionally shared across panels)."""
    metrics: dict[str, np.ndarray] = data["metrics"]
    present = [k for k in keys if k in metrics]
    if not present:
        return []
    n_stack = np.vstack([_n_at_times(metrics[k]) for k in present])
    n_at_t = np.max(n_stack, axis=0)
    t_min = choose_axis_t_min(times, n_at_t)
    t_max = choose_axis_t_max(times, n_at_t)
    in_x = (times >= t_min - 1e-9) & (times <= t_max + 1e-9)
    bands: list[tuple[np.ndarray, np.ndarray]] = []
    for key in present:
        mat = metrics[key]
        n_t = mat.shape[0]
        mean = np.full(n_t, np.nan, dtype=float)
        sem = np.full(n_t, np.nan, dtype=float)
        for ti in range(n_t):
            vals = mat[ti, :]
            vals = vals[np.isfinite(vals)]
            if vals.size < 1:
                continue
            mean[ti] = float(np.mean(vals))
            sem[ti] = float(stats.sem(vals)) if vals.size >= 2 else 0.0
        okm = np.isfinite(mean) & in_x
        if okm.any():
            bands.append((mean[okm], sem[okm]))
    return bands


def _plot_metric_curves(
    ax,
    times: np.ndarray,
    keys: list[str],
    data: dict,
    stats_by_key: dict[str, dict],
    *,
    show_n: bool = True,
    ylim: tuple[float, float] | None = None,
):
    """Clean time-course: mean±SEM, baseline guides, cluster shade. No raw-p stars."""
    metrics: dict[str, np.ndarray] = data["metrics"]
    ylabels: dict[str, str] = data["ylabels"]
    directions: dict[str, str] = data["directions"]

    present = [k for k in keys if k in metrics]
    if not present:
        ax.set_visible(False)
        return {"t_min": None, "t_max": None}

    n_stack = np.vstack([_n_at_times(metrics[k]) for k in present])
    n_at_t = np.max(n_stack, axis=0)
    t_min = choose_axis_t_min(times, n_at_t)
    t_max = choose_axis_t_max(times, n_at_t)

    ax.axvspan(t_min, 0.0, color=BASELINE_SPAN, zorder=0)
    win_handles = _draw_category_windows(
        ax, data.get("windows"), t_min=t_min, t_max=t_max, zorder=0
    )
    ax.axvline(0.0, color="0.35", lw=1.0, ls="--", zorder=1)
    ax.axhline(1.0, color="0.35", lw=1.0, ls=":", zorder=1)

    handles = []
    curve_cache: list[dict] = []
    in_x = (times >= t_min - 1e-9) & (times <= t_max + 1e-9)
    bands_for_ylim: list[tuple[np.ndarray, np.ndarray]] = []

    for key in present:
        mat = metrics[key]
        dtag = directions.get(key, "12")
        color = DIR_COLOR.get(dtag, COLOR_12)
        label = DIR_LABEL.get(dtag, key)
        # Per-time mean±SEM first (under individuals), then spaghetti on top
        n_t = mat.shape[0]
        mean = np.full(n_t, np.nan, dtype=float)
        sem = np.full(n_t, np.nan, dtype=float)
        for ti in range(n_t):
            vals = mat[ti, :]
            vals = vals[np.isfinite(vals)]
            if vals.size < 1:
                continue
            mean[ti] = float(np.mean(vals))
            if vals.size >= 2:
                sem[ti] = float(stats.sem(vals))
            else:
                sem[ti] = 0.0
        okm = np.isfinite(mean) & in_x
        if okm.any():
            bands_for_ylim.append((mean[okm], sem[okm]))
            sem_plot = np.where(np.isfinite(sem[okm]), sem[okm], 0.0)
            ax.fill_between(
                times[okm],
                mean[okm] - sem_plot,
                mean[okm] + sem_plot,
                color=color,
                alpha=0.18,
                linewidth=0,
                zorder=2,
            )
            ax.plot(
                times[okm],
                mean[okm],
                color=color,
                lw=2.2,
                marker="o",
                markersize=5.0,
                zorder=5,
                label=label,
            )

        n_indiv_drawn = 0
        if SHOW_INDIVIDUAL_TRACES:
            # Dark gray spaghetti above the SEM band so it cannot be missed
            for s in range(mat.shape[1]):
                y = mat[:, s]
                ok = np.isfinite(y) & np.isfinite(times) & in_x
                if int(ok.sum()) < 2:
                    continue
                ax.plot(
                    times[ok],
                    y[ok],
                    color="0.15",
                    alpha=0.55,
                    lw=1.15,
                    zorder=4,
                    solid_capstyle="round",
                )
                ax.plot(
                    times[ok],
                    y[ok],
                    color=color,
                    alpha=0.45,
                    lw=0.9,
                    zorder=4,
                    linestyle="-",
                )
                bands_for_ylim.append((y[ok], np.zeros(int(ok.sum()))))
                n_indiv_drawn += 1
            if n_indiv_drawn and key == present[0]:
                print(
                    f"  individuals: drew {n_indiv_drawn} pair traces "
                    f"on panel starting with {key} "
                    f"(SHOW_INDIVIDUAL_TRACES={SHOW_INDIVIDUAL_TRACES})"
                )

        curve_cache.append(
            {
                "key": key,
                "dtag": dtag,
                "color": color,
                "mean": mean,
                "label": label,
            }
        )
        handles.append(
            Line2D(
                [0], [0], color=color, marker="o", lw=2.2, markersize=5.0, label=label
            )
        )

    if SHOW_INDIVIDUAL_TRACES:
        handles.append(
            Line2D(
                [0],
                [0],
                color="0.15",
                alpha=0.7,
                lw=1.15,
                label="individual pairs",
            )
        )

    if ylim is not None:
        y_min, y_max = float(ylim[0]), float(ylim[1])
    else:
        y_min, y_max = choose_ylim_from_bands(bands_for_ylim)
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(t_min - 0.3, t_max + 0.3)
    show_ticks = nice_time_ticks(t_min, t_max, step=5.0)
    ax.set_xticks(show_ticks)
    ax.set_xticklabels([f"{t:g}" for t in show_ticks], fontsize=8)
    ax.tick_params(axis="x", pad=2)
    ax.set_xlabel("Time [min]", labelpad=10)
    ax.set_ylabel(_family_ylabel(present[0], ylabels, present))
    legend_handles = list(win_handles) + list(handles)
    ax.legend(handles=legend_handles, frameon=False, fontsize=8, loc="upper right")
    style_pub_ax(ax)

    if SHOW_POINTWISE_STARS:
        y_span = max(y_max - y_min, 0.2)
        for curve in curve_cache:
            key = curve["key"]
            if key not in stats_by_key:
                continue
            st = stats_by_key[key]
            dtag = curve["dtag"]
            # Stars near the top of the adaptive axis, stacked by direction
            star_y = y_max - (0.06 if dtag in ("12", "ch0") else 0.12) * y_span
            mean = curve["mean"]
            for i, t in enumerate(times):
                if t <= 0 or not in_x[i]:
                    continue
                stars = p_to_stars(st["p_adj"][i])
                if stars == "ns" or not np.isfinite(mean[i]):
                    continue
                ax.text(
                    t,
                    star_y,
                    stars,
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    color=curve["color"],
                    zorder=5,
                    clip_on=False,
                )

    if show_n:
        # n just above the x-axis (inside axes)
        n_y = y_min + 0.04 * max(y_max - y_min, 0.2)
        for t, n in zip(times, n_at_t):
            if t < t_min - 1e-9 or t > t_max + 1e-9 or int(n) <= 0:
                continue
            ax.text(
                t,
                n_y,
                str(int(n)),
                ha="center",
                va="bottom",
                fontsize=7,
                color="0.35",
                zorder=4,
            )

    return {"t_min": t_min, "t_max": t_max, "present": present, "y_min": y_min, "y_max": y_max}


def _plot_cluster_strip(
    ax,
    times: np.ndarray,
    keys: list[str],
    data: dict,
    stats_by_key: dict[str, dict],
    *,
    t_min: float | None,
    t_max: float | None,
):
    """
    Separate cluster lane(s): significant clusters solid; ns candidates pale.
    """
    directions = data["directions"]
    present = [k for k in keys if k in stats_by_key]
    if not present:
        ax.set_visible(False)
        return
    if t_min is None or t_max is None:
        t_min = float(np.nanmin(times))
        t_max = float(np.nanmax(times))

    ax.axvline(0.0, color="0.35", lw=0.8, ls="--", zorder=1)
    ax.axvspan(t_min, 0.0, color=BASELINE_SPAN, zorder=0)
    _draw_category_windows(
        ax, data.get("windows"), t_min=t_min, t_max=t_max, zorder=0
    )

    yticks, ylabels = [], []
    any_cluster = False
    for row, key in enumerate(present):
        dtag = directions.get(key, "12")
        color = DIR_COLOR.get(dtag, COLOR_12)
        yticks.append(row)
        ylabels.append(DIR_LABEL.get(dtag, key))
        # baseline lane
        ax.plot([t_min, t_max], [row, row], color="0.85", lw=4, solid_capstyle="butt", zorder=1)
        for cl in stats_by_key[key].get("cluster", {}).get("clusters", []):
            any_cluster = True
            sig = bool(cl.get("sig"))
            x0, x1 = float(cl["t0"]), float(cl["t1"])
            if abs(x1 - x0) < 1e-9:
                x0, x1 = x0 - 0.4, x1 + 0.4
            ax.plot(
                [x0, x1],
                [row, row],
                color=color,
                lw=7 if sig else 4,
                alpha=0.95 if sig else 0.35,
                solid_capstyle="butt",
                zorder=3,
            )
            ax.text(
                0.5 * (x0 + x1),
                row + 0.28,
                f"{format_p(cl['p'])}"
                + (" *" if sig else "")
                + f" {cl.get('direction', '')}",
                ha="center",
                va="bottom",
                fontsize=7,
                color=color,
                zorder=4,
            )

    if not any_cluster:
        ax.text(
            0.5,
            0.5,
            f"no clusters (≥{CLUSTER_MIN_POINTS} times with raw p<0.05)",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=8,
            color="0.45",
        )

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=8)
    ax.set_ylim(-0.55, max(len(present) - 1, 0) + 0.7)
    ax.set_xlim(t_min - 0.3, t_max + 0.3)
    ax.set_xlabel("")
    # baseline stability one-liner (first key is enough if same sheet timing)
    stab_bits = []
    for key in present:
        bs = stats_by_key[key].get("baseline_stability", {})
        lab = DIR_LABEL.get(directions.get(key, "12"), key)
        if not bs:
            continue
        if bs.get("stable", True):
            stab_bits.append(f"{lab} baseline OK")
        else:
            stab_bits.append(
                f"{lab} baseline DRIFT {format_p(bs.get('omnibus_p'))}"
            )
    title = (
        f"Temporal clusters (≥{CLUSTER_MIN_POINTS} pts; bridge missing + "
        f"{CLUSTER_MAX_GAP} ns; pale = candidate ns, * = sign-flip p<0.05)"
    )
    if stab_bits:
        title += "  |  " + "; ".join(stab_bits)
    ax.set_title(title, fontsize=8, color="0.25", loc="left")
    style_pub_ax(ax)
    ax.tick_params(axis="x", labelbottom=False)


def _plot_auc_strip(ax, keys: list[str], data: dict, stats_by_key: dict[str, dict]):
    """Dedicated AUC panel: signed + pos-only (up) + neg-only (down)."""
    directions = data["directions"]
    present = [k for k in keys if k in stats_by_key]
    if not present:
        ax.set_visible(False)
        return

    entries = []
    for key in present:
        st = stats_by_key[key]
        dtag = directions.get(key, "12")
        color = DIR_COLOR.get(dtag, COLOR_12)
        label = DIR_LABEL.get(dtag, key)
        auc = st.get("auc", {})
        entries.append(
            (
                label,
                color,
                auc.get("signed", {}),
                auc.get("pos", {}),
                auc.get("neg", {}),
            )
        )

    if not entries:
        ax.text(0.5, 0.5, "AUC n/a", ha="center", va="center", transform=ax.transAxes)
        return

    ax.axhline(0.0, color="0.5", lw=0.8, ls=":")
    n = len(entries)
    x = np.arange(n, dtype=float)
    width = 0.24
    m_s, s_s, p_s, st_s, c_s = [], [], [], [], []
    m_p, s_p, p_p, st_p, c_p = [], [], [], [], []
    m_n, s_n, p_n, st_n, c_n = [], [], [], [], []
    labs = []
    for label, color, signed, pos, neg in entries:
        labs.append(label)
        m_s.append(float(signed.get("mean", np.nan)))
        s_s.append(float(signed.get("sem", 0.0) or 0.0))
        p_s.append(signed.get("p"))
        st_s.append(signed.get("stars", "ns"))
        c_s.append(color)
        m_p.append(float(pos.get("mean", np.nan)))
        s_p.append(float(pos.get("sem", 0.0) or 0.0))
        p_p.append(pos.get("p"))
        st_p.append(pos.get("stars", "ns"))
        c_p.append(color)
        m_n.append(float(neg.get("mean", np.nan)))
        s_n.append(float(neg.get("sem", 0.0) or 0.0))
        p_n.append(neg.get("p"))
        st_n.append(neg.get("stars", "ns"))
        c_n.append(color)

    ax.bar(
        x - width,
        m_s,
        width,
        yerr=s_s,
        color=c_s,
        alpha=0.85,
        edgecolor="0.2",
        linewidth=0.5,
        capsize=2.0,
        label="signed",
        error_kw={"lw": 0.9},
    )
    ax.bar(
        x,
        m_p,
        width,
        yerr=s_p,
        color=c_p,
        alpha=0.55,
        edgecolor="0.2",
        linewidth=0.5,
        hatch="..",
        capsize=2.0,
        label="pos-only (↑ pot.)",
        error_kw={"lw": 0.9},
    )
    ax.bar(
        x + width,
        m_n,
        width,
        yerr=s_n,
        color=c_n,
        alpha=0.40,
        edgecolor="0.2",
        linewidth=0.5,
        hatch="///",
        capsize=2.0,
        label="neg-only (↓ dep.)",
        error_kw={"lw": 0.9},
    )

    def _compact_auc_p(p, star) -> str:
        """Short label so three bars per direction do not pile up."""
        if p is None or not np.isfinite(float(p)):
            return ""
        p = float(p)
        if star and star != "ns":
            # stars alone are enough when significant
            return str(star)
        if p < 0.001:
            return "<.001"
        return f"{p:.2f}"

    def _annotate(xs, means, sems, ps, stars, *, series: int):
        # series 0/1/2 → slight vertical stagger so neighbouring bars do not overlap
        finite = [abs(m) + abs(s) for m, s in zip(means, sems) if np.isfinite(m)]
        y_span = max(finite) if finite else 0.05
        y_span = max(y_span, 0.05)
        stagger = (series - 1) * 0.06 * y_span  # -0.06, 0, +0.06 of span
        for xi, m, s, p, star in zip(xs, means, sems, ps, stars):
            if not np.isfinite(m):
                continue
            txt = _compact_auc_p(p, star)
            if not txt:
                continue
            y_err = m + (s if m >= 0 else -s)
            # keep labels outside the bar tip; stagger sideways series vertically
            if m >= 0:
                y_txt = y_err + 0.08 * y_span + max(0.0, stagger)
                va = "bottom"
            else:
                y_txt = y_err - 0.08 * y_span + min(0.0, stagger)
                va = "top"
            ax.text(
                xi,
                y_txt,
                txt,
                ha="center",
                va=va,
                fontsize=7,
                fontweight="bold" if star and star != "ns" else "normal",
                color="0.15",
                rotation=90,
                clip_on=False,
            )

    _annotate(x - width, m_s, s_s, p_s, st_s, series=0)
    _annotate(x, m_p, s_p, p_p, st_p, series=1)
    _annotate(x + width, m_n, s_n, p_n, st_n, series=2)

    # pad y so rotated labels fit
    y0, y1 = ax.get_ylim()
    pad = 0.22 * max(abs(y0), abs(y1), 0.05)
    ax.set_ylim(y0 - pad, y1 + pad)

    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylabel("AUC\n(norm·min)", fontsize=8)
    ax.set_title(
        r"AUC $(y-\mathrm{baseline})$, $t>0$: signed · pos-only · neg-only "
        r"(labels: * / p; ns shown as p value)",
        fontsize=8,
        color="0.25",
        loc="left",
    )
    ax.legend(
        frameon=False,
        fontsize=7,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.28),
        ncol=3,
    )
    style_pub_ax(ax)


def _fmt_p_short(p) -> str:
    if p is None or not np.isfinite(float(p)):
        return "n/a"
    p = float(p)
    if p < 0.001:
        return "p<0.001"
    return f"p={p:.3f}"


def _epoch_p_label(p_raw, p_holm, star) -> str:
    """Figure labels: raw p and Holm; ★ from Holm when significant."""
    raw_txt = _fmt_p_short(p_raw)
    holm_txt = _fmt_p_short(p_holm)
    if raw_txt == "n/a" and holm_txt == "n/a":
        return ""
    base = f"{raw_txt}; Holm {holm_txt}"
    if star and star != "ns":
        return f"{base} {star}"
    return base


def _plot_epoch_strip(ax, keys: list[str], data: dict, stats_by_key: dict[str, dict]):
    """
    Predefined-interval panel: mean±SEM of per-pair interval deltas vs 0.
    Labels show raw p and Holm (★ from Holm).
    """
    directions = data["directions"]
    present = [k for k in keys if k in stats_by_key]
    if not present:
        ax.set_visible(False)
        return

    # Collect interval labels / spans in category order
    epoch_labels: list[str] = []
    epoch_spans: list[str] = []
    for key in present:
        epochs_stats = stats_by_key[key].get("epochs_stats", {})
        eps = epochs_stats.get("epochs", [])
        if eps:
            epoch_labels = [e["label"] for e in eps]
            epoch_spans = [e.get("span") or e["label"] for e in eps]
            break
    if not epoch_labels:
        ax.text(
            0.5,
            0.5,
            "no predefined intervals for this category",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=8,
            color="0.45",
        )
        ax.set_xticks([])
        style_pub_ax(ax)
        return

    n_ep = len(epoch_labels)
    n_dir = len(present)
    group_w = 0.8
    bar_w = group_w / max(n_dir, 1)
    x_groups = np.arange(n_ep, dtype=float)

    ax.axhline(0.0, color="0.5", lw=0.8, ls=":")

    legend_handles = []
    all_vals: list[float] = []
    for di, key in enumerate(present):
        dtag = directions.get(key, "12")
        color = DIR_COLOR.get(dtag, COLOR_12)
        label = DIR_LABEL.get(dtag, key)
        eps = {
            e["label"]: e
            for e in stats_by_key[key].get("epochs_stats", {}).get("epochs", [])
        }
        means, sems, raws, holms, stars = [], [], [], [], []
        for lab in epoch_labels:
            e = eps.get(lab, {})
            means.append(float(e.get("mean", np.nan)))
            sems.append(float(e.get("sem", 0.0) or 0.0))
            raws.append(e.get("p_raw"))
            holms.append(e.get("p_holm"))
            stars.append(e.get("stars", "ns"))
        xs = x_groups - 0.5 * group_w + (di + 0.5) * bar_w
        ax.bar(
            xs,
            means,
            bar_w * 0.9,
            yerr=sems,
            color=color,
            alpha=0.85,
            edgecolor="0.2",
            linewidth=0.5,
            capsize=2.0,
            error_kw={"lw": 0.9},
            label=label,
        )
        legend_handles.append(
            Line2D([0], [0], color=color, lw=6, alpha=0.85, label=label)
        )
        for xi, m, s, p_raw, p_holm, star in zip(
            xs, means, sems, raws, holms, stars
        ):
            if not np.isfinite(m):
                continue
            all_vals.append(abs(m) + abs(s))
            txt = _epoch_p_label(p_raw, p_holm, star)
            if not txt:
                continue
            y_err = m + (s if m >= 0 else -s)
            ax.text(
                xi,
                y_err + (0.04 if m >= 0 else -0.04) * max(all_vals[-1], 0.05),
                txt,
                ha="center",
                va="bottom" if m >= 0 else "top",
                fontsize=6.0,
                fontweight="bold" if star and star != "ns" else "normal",
                color="0.15",
                rotation=90,
                clip_on=False,
            )

    y0, y1 = ax.get_ylim()
    pad = 0.32 * max(abs(y0), abs(y1), 0.05)
    ax.set_ylim(y0 - pad, y1 + pad)
    tick_labels = [
        f"{lab}\n({span})" for lab, span in zip(epoch_labels, epoch_spans)
    ]
    ax.set_xticks(x_groups)
    ax.set_xticklabels(tick_labels, fontsize=7.5)
    ax.set_ylabel("interval Δ\n(norm)", fontsize=8)
    epochs_used = "; ".join(epoch_spans)
    ax.set_title(
        f"Predefined intervals: {epochs_used}\n"
        r"per-pair mean$(y)-\mathrm{baseline}$; Wilcoxon vs 0; "
        f"Holm across {n_ep} interval(s); labels: raw p; Holm p (+ ★)",
        fontsize=8,
        color="0.25",
        loc="left",
    )
    if legend_handles:
        ax.legend(
            handles=legend_handles,
            frameon=False,
            fontsize=7,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.36),
            ncol=min(3, len(legend_handles)),
        )
    style_pub_ax(ax)


def _stats_lines_for_keys(
    times: np.ndarray,
    keys: list[str],
    data: dict,
    stats_by_key: dict[str, dict],
) -> list[str]:
    ylabels = data["ylabels"]
    lines: list[str] = [
        "Plasticity stats companion (exploratory bundle)",
        "1) Baseline stability (t≤0 only): omnibus + early vs late — "
        "if unstable, pooling baseline is questionable.",
        "2) Omnibus over all time (LMM / cluster-OLS / KW).",
        "3) Post-hoc each t>0 vs pooled baseline on the plotted axis "
        "(t≤0 from axis start only; empty early times excluded) — "
        "ONE test per curve (Welch if baseline~normal else Mann–Whitney); "
        "stars on plot = FDR (raw/Holm in table).",
        "4) Temporal CLUSTER: first delta=y−baseline, then raw one-sample t "
        f"(no FDR) at each t>0; ≥{CLUSTER_MIN_POINTS} sig times bridged "
        f"across missing + up to {CLUSTER_MAX_GAP} ns; cluster-p = sign-flip "
        "(how often a cluster this strong appears by chance).",
        "5) AUC signed + pos-only (potentiation) + neg-only (depression); "
        "Wilcoxon vs 0.",
        "6) Predefined intervals (category-specific windows): per-pair "
        "mean(y in interval) − baseline; Wilcoxon of those deltas vs 0; "
        "Holm across intervals within the metric; figure shows raw + Holm.",
        f"Stars on main plot: --p-adjust={P_ADJUST_METHOD!r}"
        + (" + omnibus gate." if USE_OMNIBUS_GATE else "."),
        "",
    ]
    for key in keys:
        if key not in stats_by_key:
            continue
        st = stats_by_key[key]
        om = st["omnibus"]
        bs = st.get("baseline_stability", {})
        ylab = ylabels.get(key, key)
        stab = "stable" if bs.get("stable", True) else "DRIFT"
        lines.append(
            f"{key} ({ylab}): baseline {stab} "
            f"(omnibus {bs.get('omnibus_method', '?')} "
            f"{format_p(bs.get('omnibus_p'))}; "
            f"early {bs.get('early_t', float('nan')):g} vs late "
            f"{bs.get('late_t', float('nan')):g} "
            f"{format_p(bs.get('early_late_p'))})"
            + (f" [{bs.get('note')}]" if bs.get("note") and "DRIFT" in str(bs.get("note")) else "")
        )
        lines.append(
            f"  full-curve omnibus {om.get('omnibus_method', '?')} "
            f"{format_p(om.get('omnibus_p'))} "
            f"(stat={om.get('omnibus_stat', float('nan')):.3g}, "
            f"df={om.get('omnibus_df')}"
            + (
                f"; {om['omnibus_note']}"
                if om.get("omnibus_note") and "OK" not in str(om.get("omnibus_note"))
                else ""
            )
            + f"); baseline_n={st['baseline_n']}"
        )
        # AUC
        auc = st.get("auc", {})
        for tag, block in (
            ("signed", auc.get("signed", {})),
            ("pos-only", auc.get("pos", {})),
            ("neg-only", auc.get("neg", {})),
        ):
            if not block:
                continue
            lines.append(
                f"  AUC {tag}: n={block.get('n', 0)}  "
                f"mean±SEM={block.get('mean', float('nan')):.3g}±"
                f"{block.get('sem', float('nan')):.3g} {auc.get('unit', '')}  "
                f"{block.get('test', 'n/a')} {format_p(block.get('p'))} "
                f"{block.get('stars', '')}"
            )
        # Predefined intervals
        ep_block = st.get("epochs_stats", {})
        ep_list = ep_block.get("epochs", [])
        if not ep_list:
            lines.append("  predefined intervals: (none for this category)")
        else:
            lines.append(
                f"  predefined intervals (mean Δ vs 0; "
                f"adjust={ep_block.get('adjust', '?')}):"
            )
            for e in ep_list:
                span = e.get("span") or e.get("label")
                lines.append(
                    f"    {e.get('label')} ({span}) "
                    f"n={e.get('n', 0)} n_t={e.get('n_times', 0)}  "
                    f"mean±SEM={e.get('mean', float('nan')):.3g}±"
                    f"{e.get('sem', float('nan')):.3g}  "
                    f"{e.get('test', 'n/a')} "
                    f"raw {format_p(e.get('p_raw'))}  "
                    f"Holm {format_p(e.get('p_holm'))}  "
                    f"{e.get('stars', '')}"
                )
        # Clusters
        clus = st.get("cluster", {}).get("clusters", [])
        if not clus:
            lines.append("  clusters: (none above raw threshold)")
        else:
            lines.append(
                f"  clusters (perm n={st.get('cluster', {}).get('n_perm', '?')}):"
            )
            for cl in clus:
                mark = " *" if cl.get("sig") else ""
                lines.append(
                    f"    t={cl['t0']:g}…{cl['t1']:g} ({cl['n_times']} pts, "
                    f"{cl['direction']}) mass={cl['mass']:.2f}  "
                    f"{format_p(cl['p'])}{mark}"
                )
        lines.append(
            f"  {'t':>6}  {'n':>3}  {'test':<16}  {'raw':>10}  "
            f"{'FDR':>10}  {'Holm':>10}  star"
        )
        for i, t in enumerate(times):
            if t <= 0 or st["raw_p"][i] is None:
                continue
            star = p_to_stars(st["p_star_ungated"][i])
            lines.append(
                f"  {t:6g}  {st['n_post'][i]:3d}  {st['tests'][i]:<16}  "
                f"{format_p(st['raw_p'][i]):>10}  "
                f"{format_p(st['p_fdr'][i]):>10}  "
                f"{format_p(st['p_holm'][i]):>10}  {star}"
            )
        lines.append("")
    return lines


def _plot_stats_companion(
    out_dir: Path,
    outfile_main: str,
    title: str,
    times: np.ndarray,
    keys: list[str],
    data: dict,
    stats_by_key: dict[str, dict],
):
    """Text table + -log10(p) bars for post-hoc raw p (always, even if omnibus ns)."""
    present = [k for k in keys if k in stats_by_key]
    if not present:
        return
    lines = _stats_lines_for_keys(times, present, data, stats_by_key)

    post_idx = [i for i, t in enumerate(times) if t > 0]
    n_post = len(post_idx)
    n_metrics = len(present)

    fig_h = max(4.5, 0.22 * len(lines) + 2.8 + 1.2 * n_metrics)
    fig = plt.figure(figsize=(11.0, fig_h), constrained_layout=True)
    gs = fig.add_gridspec(1 + n_metrics, 1, height_ratios=[2.2] + [1.0] * n_metrics)
    ax_txt = fig.add_subplot(gs[0, 0])
    ax_txt.axis("off")
    ax_txt.set_title(title + " — stats", fontsize=11, color="0.15", loc="left")
    ax_txt.text(
        0.01,
        0.98,
        "\n".join(lines),
        transform=ax_txt.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        family="monospace",
        color="0.15",
    )

    for row, key in enumerate(present):
        ax = fig.add_subplot(gs[1 + row, 0])
        st = stats_by_key[key]
        dtag = data["directions"].get(key, "12")
        color = DIR_COLOR.get(dtag, COLOR_12)
        xs, ys, labels = [], [], []
        for i in post_idx:
            p = st["raw_p"][i]
            if p is None or not np.isfinite(p) or p <= 0:
                continue
            xs.append(float(times[i]))
            ys.append(float(-np.log10(max(p, 1e-300))))
            labels.append(p_to_stars(st["p_star_ungated"][i]))
        if xs:
            ax.bar(xs, ys, width=max(0.6, 0.35 * (xs[1] - xs[0]) if len(xs) > 1 else 1.0),
                   color=color, alpha=0.75, edgecolor="0.2", linewidth=0.4)
            for x, y, lab in zip(xs, ys, labels):
                if lab != "ns":
                    ax.text(x, y + 0.05, lab, ha="center", va="bottom", fontsize=8, color=color)
        # mark cluster spans on the -log10 panel (sig stronger, candidates faint)
        for cl in st.get("cluster", {}).get("clusters", []):
            ax.axvspan(
                cl["t0"] - 0.35,
                cl["t1"] + 0.35,
                color=color,
                alpha=0.12 if cl.get("sig") else 0.05,
                zorder=0,
            )
        ax.axhline(-np.log10(0.05), color="0.4", ls="--", lw=0.8)
        ax.set_ylabel(r"$-\log_{10}p$ (raw)")
        ax.set_xlabel("Time [min]" if row == n_metrics - 1 else "")
        auc_s = st.get("auc", {}).get("signed", {})
        ax.set_title(
            f"{key}: post-hoc raw; dashed p=0.05; "
            f"omnibus {format_p(st['omnibus'].get('omnibus_p'))}; "
            f"AUC {format_p(auc_s.get('p'))} {auc_s.get('stars', '')}; "
            f"shaded = clusters",
            fontsize=8.5,
            color="0.2",
            loc="left",
        )
        style_pub_ax(ax)

    stem = Path(outfile_main).stem
    savefig(fig, out_dir, f"{stem}_stats.png")


def plot_plasticity_figures(
    data: dict, out_dir: Path, figure_ids: list[str] | None = None
):
    times = np.asarray(data["times"], dtype=float)
    sheet = data.get("sheet", DEFAULT_SHEET)
    sheet_label = data.get("category_label", sheet)
    print(f"\nPlasticity figures (sheet {sheet!r}):")
    wins = data.get("windows")
    if wins:
        bits = []
        for w in wins:
            t1 = w.get("t1")
            t1s = "end" if t1 is None else f"{t1:g}"
            bits.append(f"{w.get('label', w.get('kind'))} [{w.get('t0', 0):g}…{t1s}]")
        print("  windows: " + "; ".join(bits))
    else:
        print("  (no stim/drug window defined for this category)")
    ep_list_cfg = data.get("stat_epochs")
    if ep_list_cfg:
        bits = []
        for e in ep_list_cfg:
            t1 = e.get("t1")
            t1s = "end" if t1 is None else f"{t1:g}"
            left = ">" if e.get("open_left") else "≥"
            bits.append(f"{e.get('label')} [{left}{e.get('t0'):g}…{t1s}]")
        print("  predefined intervals: " + "; ".join(bits))
    else:
        print("  (no predefined intervals for this category)")
    print(
        "Stats: omnibus always computed (LMM / cluster-OLS / KW); "
        "post-hoc always computed (each t>0 vs pooled baseline); "
        f"stars on plot = {P_ADJUST_METHOD!r}"
        + (
            f", gated by omnibus p<{OMNIBUS_ALPHA:g}"
            if USE_OMNIBUS_GATE
            else " (not gated by omnibus)"
        )
        + "; cluster + AUC + predefined intervals (raw+Holm); companion *_stats.png."
    )

    if figure_ids is None:
        layouts = list(FIGURE_LAYOUTS)
    else:
        layouts = []
        for fid in figure_ids:
            layout = figure_layout_by_id(fid)
            if layout is None:
                print(f"  skip unknown figure id: {fid}")
                continue
            layouts.append(layout)
    if not layouts:
        print("  No figure groups selected.")
        return

    with plt.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.unicode_minus": False,
        }
    ):
        for layout in layouts:
            outfile = layout["outfile"]
            title = layout["title"].replace("{sheet}", sheet_label)
            panels = layout["panels"]
            keys_needed = [k for group in panels for k in group]
            present_keys = [k for k in keys_needed if k in data["metrics"]]
            if not present_keys:
                print(f"  skip {outfile}: metrics missing")
                continue

            # Compute stats once per metric (always — even if omnibus ns)
            stat_epochs = data.get("stat_epochs")
            stats_by_key: dict[str, dict] = {}
            for key in present_keys:
                st = post_vs_baseline_stats(
                    data["metrics"][key], times, stat_epochs=stat_epochs
                )
                stats_by_key[key] = st
                om = st["omnibus"]
                gate_txt = (
                    f"omnibus {om['omnibus_method']} {format_p(om['omnibus_p'])}"
                    f"{'*' if om.get('omnibus_sig') else ' ns'}"
                    if np.isfinite(om.get("omnibus_p", float("nan")))
                    else f"omnibus n/a ({om.get('omnibus_note', '')})"
                )
                auc = st.get("auc", {})
                auc_s = auc.get("signed", {})
                auc_p = auc.get("pos", {})
                auc_n = auc.get("neg", {})
                bs = st.get("baseline_stability", {})
                stab = "OK" if bs.get("stable", True) else "DRIFT"
                clus = st.get("cluster", {}).get("clusters", [])
                cl_txt = (
                    "; ".join(
                        f"[{c['t0']:g}…{c['t1']:g} {c['direction']} "
                        f"{format_p(c['p'])}{'*' if c.get('sig') else ''}]"
                        for c in clus
                    )
                    if clus
                    else "none"
                )
                ep_list = st.get("epochs_stats", {}).get("epochs", [])
                ep_txt = (
                    "; ".join(
                        f"{e.get('label')} {format_p(e.get('p'))} "
                        f"{e.get('stars', '')}"
                        for e in ep_list
                    )
                    if ep_list
                    else "n/a"
                )
                print(
                    f"  [{key}] baseline {stab} "
                    f"{format_p(bs.get('omnibus_p'))}; {gate_txt}; "
                    f"AUC signed {format_p(auc_s.get('p'))} {auc_s.get('stars', '')}"
                    f" / pos {format_p(auc_p.get('p'))} {auc_p.get('stars', '')}"
                    f" / neg {format_p(auc_n.get('p'))} {auc_n.get('stars', '')}; "
                    f"intervals: {ep_txt}; "
                    f"clusters: {cl_txt}; baseline n={st['baseline_n']}; "
                    f"post ({st['adjust']}): "
                    + ", ".join(
                        f"t={times[i]:g} {st['tests'][i]} {format_p(st['raw_p'][i])}"
                        f"→ {p_to_stars(st['p_star_ungated'][i])}"
                        f" / FDR {format_p(st['p_fdr'][i])}"
                        f" / Holm {format_p(st['p_holm'][i])}"
                        for i in range(len(times))
                        if times[i] > 0 and st["raw_p"][i] is not None
                    )
                )

            n_panels = len(panels)
            has_epochs = bool(stat_epochs)
            n_rows = 4 if has_epochs else 3
            height_ratios = (
                [3.2, 0.95, 1.4, 1.45] if has_epochs else [3.2, 0.95, 1.55]
            )
            fig_h = 9.0 if has_epochs else 7.4
            fig_w = 5.4 * n_panels + 0.6
            fig = plt.figure(figsize=(fig_w, fig_h), constrained_layout=True)
            gs = fig.add_gridspec(
                n_rows, n_panels, height_ratios=height_ratios, hspace=0.28
            )

            # Shared y for CC/Gj (and any layout with share_y=True)
            shared_ylim = None
            if layout.get("share_y"):
                all_bands: list[tuple[np.ndarray, np.ndarray]] = []
                for group in panels:
                    all_bands.extend(_collect_panel_ylim_bands(times, group, data))
                if all_bands:
                    shared_ylim = choose_ylim_from_bands(all_bands)

            for col, group in enumerate(panels):
                ax = fig.add_subplot(gs[0, col])
                ax_cl = fig.add_subplot(gs[1, col])
                ax_auc = fig.add_subplot(gs[2, col])
                info = _plot_metric_curves(
                    ax,
                    times,
                    group,
                    data,
                    stats_by_key,
                    show_n=True,
                    ylim=shared_ylim,
                )
                _plot_cluster_strip(
                    ax_cl,
                    times,
                    group,
                    data,
                    stats_by_key,
                    t_min=info.get("t_min"),
                    t_max=info.get("t_max"),
                )
                _plot_auc_strip(ax_auc, group, data, stats_by_key)
                if has_epochs:
                    ax_ep = fig.add_subplot(gs[3, col])
                    _plot_epoch_strip(ax_ep, group, data, stats_by_key)
            subtitle = (
                r"top: mean$\pm$SEM, FDR stars, $n$; "
                r"clusters; AUC (signed / pos / neg)"
            )
            if has_epochs:
                subtitle += r"; predefined interval $\Delta$"
            fig.suptitle(
                title + "\n" + subtitle,
                fontsize=11,
                color="0.15",
            )
            savefig(fig, out_dir, outfile)
            _plot_stats_companion(
                out_dir, outfile, title, times, present_keys, data, stats_by_key
            )


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Plasticity time-course plots (multi-sheet categories)"
    )
    p.add_argument("--folder", default=None, help="Folder with the Excel file")
    p.add_argument(
        "--sheet",
        "--sheets",
        dest="sheets",
        default=None,
        help=(
            "Category id(s) / sheet label(s) / numbers, comma-separated, "
            "or 'all'. If omitted: selection window."
        ),
    )
    p.add_argument(
        "--list-sheets",
        action="store_true",
        help="List configured categories and which are present in the Excel; exit",
    )
    p.add_argument(
        "--figures",
        "--metrics",
        dest="figures",
        default=None,
        help=(
            "Figure groups to plot: 'all', or comma-separated ids "
            "(cc_gj, rin_em, spike_amp, amp_ratio, delays). "
            "If omitted: selection window after sheets."
        ),
    )
    p.add_argument(
        "--p-adjust",
        choices=("none", "fdr", "holm"),
        default=None,
        help="Multiple-testing for stars (default: fdr)",
    )
    p.add_argument(
        "--individuals",
        action="store_true",
        help="Draw individual pair traces (default: on)",
    )
    p.add_argument(
        "--no-individuals",
        action="store_true",
        help="Hide individual pair traces (mean±SEM only)",
    )
    p.add_argument(
        "--omnibus",
        action="store_true",
        help="Gate post-hoc stars: hide them when omnibus is ns "
        "(default: always show post-hoc; omnibus still reported)",
    )
    p.add_argument(
        "--no-omnibus",
        action="store_true",
        help="Explicitly disable omnibus gating (default behaviour)",
    )
    p.add_argument(
        "--n-perm",
        type=int,
        default=None,
        help=f"Sign-flip permutations for temporal clusters (default {CLUSTER_N_PERM})",
    )
    p.add_argument(
        "--posthoc",
        choices=("auto", "welch", "mw"),
        default=None,
        help="Post-hoc test for ALL times of a curve (default mw)",
    )
    p.add_argument(
        "--no-stars",
        action="store_true",
        help="Hide pointwise FDR stars on the main time-course",
    )
    return p.parse_args()


def main():
    global P_ADJUST_METHOD, SHOW_INDIVIDUAL_TRACES, SHOW_POINTWISE_STARS
    global USE_OMNIBUS_GATE, CLUSTER_N_PERM, POSTHOC_TEST
    args = parse_args()
    if args.p_adjust is not None:
        P_ADJUST_METHOD = args.p_adjust
    if args.individuals:
        SHOW_INDIVIDUAL_TRACES = True
    if args.no_individuals:
        SHOW_INDIVIDUAL_TRACES = False
    if args.no_stars:
        SHOW_POINTWISE_STARS = False
    if args.omnibus:
        USE_OMNIBUS_GATE = True
    if args.no_omnibus:
        USE_OMNIBUS_GATE = False
    if args.n_perm is not None:
        CLUSTER_N_PERM = max(99, int(args.n_perm))
    if args.posthoc is not None:
        POSTHOC_TEST = args.posthoc
    folder = ask_data_folder(args.folder)
    excel_path = find_excel(folder)
    out_root = folder / FIGURES_DIR_NAME
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"Reading: {excel_path}")

    catalog = list_available_categories(excel_path)
    n_ok = sum(1 for c in catalog if c.get("available"))
    print(f"Configured categories: {len(catalog)}; present in workbook: {n_ok}")
    if args.list_sheets:
        for c in catalog:
            status = (
                f"OK → {c['resolved_sheet']!r}"
                if c.get("available")
                else "MISSING"
            )
            print(f"  {c['id']:22s}  {c['label']:40s}  {status}")
        wb = _excel_sheet_names(excel_path)
        print("\nAll workbook sheets:")
        for n in wb:
            print(f"  - {n}")
        return

    selected, figure_ids = ask_plasticity_selection(
        catalog,
        out_root,
        cli_sheets=args.sheets,
        cli_figures=args.figures,
    )
    if selected is None or figure_ids is None:
        print("Cancelled — no figures generated.")
        return
    if not selected:
        print("Nothing selected — no figures generated.")
        return
    if not figure_ids:
        print("No figure groups selected — nothing to plot.")
        return
    print(
        "\nSheets: "
        + ", ".join(
            (category_by_id(cid) or {}).get("label", cid) for cid in selected
        )
    )
    print(
        "Figures: "
        + ", ".join(
            figure_layout_by_id(fid)["label"]  # type: ignore[index]
            for fid in figure_ids
        )
    )

    print(f"\nGenerating {len(selected)} categor(y/ies): {', '.join(selected)}")
    for cid in selected:
        cat = category_by_id(cid)
        if cat is None:
            continue
        resolved = resolve_sheet_name(excel_path, cat["sheets"])
        if resolved is None:
            print(f"\n=== {cat['label']} === SKIP (sheet missing)")
            continue
        print(f"\n=== {cat['label']} ===")
        data = load_alternating_sheet(
            excel_path,
            preferred_names=cat["sheets"],
            category_id=cid,
        )
        if data is None:
            print(f"  Could not load {cat['label']!r}; skipping.")
            continue
        sheet_out = out_root / _slugify_sheet(data["sheet"])
        sheet_out.mkdir(parents=True, exist_ok=True)
        dump_loaded_metrics_csv(data, sheet_out)
        plot_plasticity_figures(data, sheet_out, figure_ids=figure_ids)
        print(f"  Saved under: {sheet_out}")

    print("\nDone. Figures are in:", out_root)


if __name__ == "__main__":
    main()
