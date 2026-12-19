from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR.parents[1] / 'output' / 'replication' / 'figure_data'
PLOTS_DIR = ROOT_DIR.parents[1] / 'output' / 'replication' / 'figures'
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

def apply_style(base_size=9):
    try:
        import scienceplots  # noqa: F401
        plt.style.use(["science", "no-latex"])
    except Exception:
        plt.style.use("default")
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base_size,
        "axes.labelsize": base_size,
        "axes.titlesize": base_size,
        "xtick.labelsize": base_size - 1,
        "ytick.labelsize": base_size - 1,
        "legend.fontsize": base_size - 1,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })

def set_spines_ticks(ax, cfg):
    for side in ["left", "bottom", "right", "top"]:
        ax.spines[side].set_visible(cfg.get(f"show_{side}_spine", True))
        ax.spines[side].set_linewidth(cfg.get("axes_linewidth", 0.8))
    ax.tick_params(axis="both", which="major", direction=cfg.get("tick_direction", "in"),
                   length=cfg.get("tick_length", 3), width=cfg.get("tick_width", 0.8),
                   top=cfg.get("show_top_ticks", True), right=cfg.get("show_right_ticks", True))

def add_horizontal_lines(ax, y_values, cfg, x0=None, x1=None, offset=0.0):
    if not cfg.get("show_horizontal_grid", True):
        return
    if x0 is None or x1 is None:
        x0, x1 = ax.get_xlim()
    x0 = x0 + offset
    x1 = x1 - offset
    for y in y_values:
        ax.hlines(y, x0, x1, color=cfg.get("grid_color", "#B7B7B7"), alpha=cfg.get("grid_alpha", 0.55),
                  linewidth=cfg.get("grid_linewidth", 0.7), linestyle=cfg.get("grid_linestyle", (0, (10, 5))), zorder=0)

def add_vertical_lines(ax, x_values, cfg, y0=None, y1=None, offset=0.0, darker_zero=False):
    if not cfg.get("show_vertical_grid", True):
        return
    if y0 is None or y1 is None:
        y0, y1 = ax.get_ylim()
    y0 = y0 + offset
    y1 = y1 - offset
    for xv in x_values:
        color = cfg.get("grid_color", "#B7B7B7")
        alpha = cfg.get("grid_alpha", 0.55)
        lw = cfg.get("grid_linewidth", 0.7)
        ls = cfg.get("grid_linestyle", (0, (10, 5)))
        if darker_zero and abs(xv) < 1e-12:
            color = cfg.get("zero_line_color", "#808080")
            alpha = cfg.get("zero_line_alpha", 0.90)
            lw = cfg.get("zero_linewidth", 0.9)
            ls = cfg.get("zero_linestyle", (0, (10, 5)))
        ax.vlines(xv, y0, y1, color=color, alpha=alpha, linewidth=lw, linestyle=ls, zorder=0)

def save_all(fig, stem):
    for ext in ["pdf", "jpg", "svg"]:
        fig.savefig(PLOTS_DIR / f"{stem}.{ext}", dpi=600 if ext == "jpg" else None)

SOURCE = DATA_DIR / "Fig_C_1_pairwise_hierarchy_data.csv"

CONFIG = {
    "output_stem": "Fig_C_1",
    "figure_size": (4.35, 2.85),
    "title": "International differences in expenditure hierarchies",
    "title_loc": "left",
    "title_fontsize": 9.0,
    "title_pad": 6.0,
    "x_label": "Absolute difference in log expenditure per capita",
    "y_label": "Euclidean distance between category rankings",
    "x_limits": (0.0, 2.75),
    "y_limits": (0.0, 19.0),
    "x_major_step": 0.5,
    "y_major_step": 2.5,
    "scatter_color": "#9AA0A6",
    "scatter_alpha": 0.25,
    "scatter_size": 7,
    "different_regions_color": "#3D7BE0",
    "same_region_color": "#000000",
    "different_regions_linestyle": "-",
    "same_region_linestyle": "--",
    "line_width": 1.0,
    "show_vertical_grid": True,
    "show_horizontal_grid": True,
    "grid_color": "#B7B7B7",
    "grid_alpha": 0.55,
    "grid_linewidth": 0.7,
    "grid_linestyle": (0, (10, 5)),
    "font_base_size": 9,
    "axes_linewidth": 0.8,
    "tick_width": 0.8,
    "tick_length": 3,
    "tick_direction": "in",
    "show_top_spine": True, "show_right_spine": True, "show_bottom_spine": True, "show_left_spine": True,
    "show_top_ticks": True, "show_right_ticks": True,
    "show_legend": True,
    "legend_loc": "upper right",
    "legend_frameon": True,
    "legend_fancybox": False,
    "legend_edgecolor": "#000000",
    "legend_facecolor": "white",
}

def main():
    apply_style(CONFIG["font_base_size"])
    df = pd.read_csv(SOURCE)
    fig, ax = plt.subplots(figsize=CONFIG["figure_size"])
    ax.scatter(df["abs_diff_log_exp_pc"], df["euclidean_rank_distance"], s=CONFIG["scatter_size"],
               c=CONFIG["scatter_color"], alpha=CONFIG["scatter_alpha"], zorder=1)
    xline = np.linspace(CONFIG["x_limits"][0], CONFIG["x_limits"][1], 200)
    same_region = df['region_relation'].eq('Same region').astype(float)
    X = np.column_stack([np.ones(len(df)), df['abs_diff_log_exp_pc'], same_region])
    intercept, slope, same_effect = np.linalg.lstsq(X, df['euclidean_rank_distance'], rcond=None)[0]
    y_diff = intercept + slope * xline
    y_same = intercept + slope * xline + same_effect
    ax.plot(xline, y_diff, color=CONFIG["different_regions_color"], lw=CONFIG["line_width"], ls=CONFIG["different_regions_linestyle"], label="Different regions", zorder=3)
    ax.plot(xline, y_same, color=CONFIG["same_region_color"], lw=CONFIG["line_width"], ls=CONFIG["same_region_linestyle"], label="Same region", zorder=3)
    ax.set_xlim(*CONFIG["x_limits"])
    ax.set_ylim(*CONFIG["y_limits"])
    xticks = np.arange(CONFIG["x_limits"][0], CONFIG["x_limits"][1] + 1e-9, CONFIG["x_major_step"])
    yticks = np.arange(CONFIG["y_limits"][0], CONFIG["y_limits"][1] + 1e-9, CONFIG["y_major_step"])
    ax.set_xticks(xticks)
    ax.set_yticks(yticks[1:])
    add_vertical_lines(ax, xticks[1:], CONFIG)
    add_horizontal_lines(ax, yticks[1:-1], CONFIG)
    ax.set_xlabel(CONFIG["x_label"], fontsize=9)
    ax.set_ylabel(CONFIG["y_label"], fontsize=9)
    ax.set_title(CONFIG["title"], loc=CONFIG["title_loc"], fontsize=CONFIG["title_fontsize"], pad=CONFIG["title_pad"])
    set_spines_ticks(ax, CONFIG)
    if CONFIG["show_legend"]:
        leg=ax.legend(loc=CONFIG["legend_loc"], frameon=CONFIG["legend_frameon"], fancybox=CONFIG["legend_fancybox"], edgecolor=CONFIG["legend_edgecolor"], facecolor=CONFIG["legend_facecolor"])
        leg.get_frame().set_linewidth(0.8)
    save_all(fig, CONFIG["output_stem"])
    plt.close(fig)

if __name__ == "__main__":
    main()
