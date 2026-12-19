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

SOURCE = DATA_DIR / "Fig_9_summary.csv"

CONFIG = {
    "output_stem": "Fig_9",
    "figure_size": (3.55, 2.60),
    "title": "Protection participation across income quintiles",
    "title_loc": "left",
    "title_fontsize": 9.0,
    "title_pad": 6.0,
    "x_label": "Within-country income group",
    "y_label": "Adults reporting outcome (%)",
    "x_tick_labels": ["Poorest", "Q2", "Q3", "Q4", "Richest"],
    "x_label_fontsize": 9,
    "y_label_fontsize": 9,
    "x_tick_labelsize": 8,
    "y_tick_labelsize": 8,
    "x_limits": (-0.15, 4.15),
    "y_limits": (0.0, 30.0),
    "y_step": 5.0,
    "y_tick_decimals": 0,
    "series": {
        "Old-age saving": {"color": "#3D7BE0", "label": "Old-age saving", "marker": "o", "linewidth": 1.0, "markersize": 4.5, "linestyle": "-"},
        "Regular insurance payment": {"color": "#000000", "label": "Regular insurance payment", "marker": "o", "linewidth": 1.0, "markersize": 4.5, "linestyle": "-"},
    },
    "show_vertical_grid": True,
    "show_horizontal_grid": True,
    "vertical_grid_offset": 0.20,
    "grid_color": "#B7B7B7",
    "grid_alpha": 0.55,
    "grid_linewidth": 0.7,
    "grid_linestyle": (0, (10, 5)),
    "use_scienceplots": True,
    "font_base_size": 9,
    "axes_linewidth": 0.8,
    "tick_width": 0.8,
    "tick_length": 3,
    "tick_direction": "in",
    "show_top_spine": True, "show_right_spine": True, "show_bottom_spine": True, "show_left_spine": True,
    "show_top_ticks": True, "show_right_ticks": True,
    "show_legend": True,
    "legend_loc": "upper left",
    "legend_bbox_to_anchor": None,
    "legend_ncol": 1,
    "legend_frameon": True,
    "legend_fancybox": False,
    "legend_edgecolor": "#000000",
    "legend_facecolor": "white",
    "legend_borderpad": 0.35,
    "legend_handlelength": 1.8,
    "legend_columnspacing": 0.8,
    "legend_labelspacing": 0.35,
}

def main():
    apply_style(CONFIG["font_base_size"])
    df = pd.read_csv(SOURCE)
    fig, ax = plt.subplots(figsize=CONFIG["figure_size"])
    x = np.arange(len(CONFIG["x_tick_labels"]))
    for outcome, s in CONFIG["series"].items():
        sub = df[df["outcome"].eq(outcome)].sort_values("income_quintile")
        y = sub["mean_pct"].to_numpy()
        yerr = np.vstack([y - sub["ci_low"].to_numpy(), sub["ci_high"].to_numpy() - y])
        ax.errorbar(x, y, yerr=yerr, color=s["color"], marker=s["marker"], ms=s["markersize"],
                    lw=s["linewidth"], ls=s["linestyle"], capsize=2.2, capthick=0.8, elinewidth=0.8,
                    markeredgewidth=0.5, label=s["label"], zorder=3)
    ax.set_xlim(*CONFIG["x_limits"])
    ax.set_ylim(*CONFIG["y_limits"])
    ax.set_xticks(x)
    ax.set_xticklabels(CONFIG["x_tick_labels"], fontsize=CONFIG["x_tick_labelsize"])
    yticks = np.arange(CONFIG["y_limits"][0], CONFIG["y_limits"][1] + 1e-9, CONFIG["y_step"])
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{v:.{CONFIG['y_tick_decimals']}f}" for v in yticks], fontsize=CONFIG["y_tick_labelsize"])
    ax.set_xlabel(CONFIG["x_label"], fontsize=CONFIG["x_label_fontsize"])
    ax.set_ylabel(CONFIG["y_label"], fontsize=CONFIG["y_label_fontsize"])
    add_vertical_lines(ax, x, CONFIG, offset=CONFIG["vertical_grid_offset"])
    add_horizontal_lines(ax, yticks[1:-1], CONFIG)
    set_spines_ticks(ax, CONFIG)
    ax.set_title(CONFIG["title"], loc=CONFIG["title_loc"], fontsize=CONFIG["title_fontsize"], pad=CONFIG["title_pad"])
    if CONFIG["show_legend"]:
        leg=ax.legend(loc=CONFIG["legend_loc"], bbox_to_anchor=CONFIG["legend_bbox_to_anchor"], ncol=CONFIG["legend_ncol"],
                      frameon=CONFIG["legend_frameon"], fancybox=CONFIG["legend_fancybox"], edgecolor=CONFIG["legend_edgecolor"],
                      facecolor=CONFIG["legend_facecolor"], borderpad=CONFIG["legend_borderpad"], handlelength=CONFIG["legend_handlelength"],
                      columnspacing=CONFIG["legend_columnspacing"], labelspacing=CONFIG["legend_labelspacing"])
        leg.get_frame().set_linewidth(0.8)
    save_all(fig, CONFIG["output_stem"])
    plt.close(fig)

if __name__ == "__main__":
    main()
