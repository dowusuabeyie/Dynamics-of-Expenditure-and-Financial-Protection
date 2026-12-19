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

SOURCE = DATA_DIR / "Fig_F_1_country_source_series.csv"

CONFIG = {
    "figure_size": (3.10, 2.35),
    "font_base_size": 9,
    "axes_linewidth": 0.8,
    "tick_width": 0.8,
    "tick_length": 3,
    "tick_direction": "in",
    "show_top_spine": True, "show_right_spine": True, "show_bottom_spine": True, "show_left_spine": True,
    "show_top_ticks": True, "show_right_ticks": True,
    "show_vertical_grid": True,
    "show_horizontal_grid": True,
    "grid_color": "#B7B7B7",
    "grid_alpha": 0.55,
    "grid_linewidth": 0.7,
    "grid_linestyle": (0, (10, 5)),
    "zero_line_color": "#808080",
    "zero_line_alpha": 0.95,
    "zero_linewidth": 0.9,
    "zero_linestyle": (0, (10, 5)),
    "series": {
        "Wage and salary": {"color": "#000000", "marker": "o", "markersize": 3.0, "linewidth": 0.95, "linestyle": "-"},
        "Self-employment": {"color": "#3D7BE0", "marker": "o", "markersize": 3.0, "linewidth": 0.95, "linestyle": "-"},
    },
    "panels": [
        {"iso3": "CAN", "stem": "Fig_F_1A", "title": "Canada", "title_loc": "left", "legend": False, "y_label": "Inc. $-$ cons. (% of disp. inc.)", "x_label": "Year", "y_limits": (-25, 55), "x_ticks": [1998, 2004, 2010, 2016, 2022]},
        {"iso3": "BEL", "stem": "Fig_F_1B", "title": "Belgium", "title_loc": "left", "legend": False, "y_label": "", "x_label": "Year", "y_limits": (-25, 55), "x_ticks": [2010, 2014, 2017, 2020, 2022]},
        {"iso3": "GBR", "stem": "Fig_F_1C", "title": "United Kingdom", "title_loc": "left", "legend": True, "y_label": "", "x_label": "Year", "y_limits": (-25, 55), "x_ticks": [2004, 2008, 2012, 2016]},
    ],
    "legend_loc": "upper right",
    "legend_frameon": True,
    "legend_fancybox": False,
    "legend_edgecolor": "#000000",
    "legend_facecolor": "white",
}

def draw_panel(df, panel):
    fig, ax = plt.subplots(figsize=CONFIG["figure_size"])
    sub = df[df["iso3"].eq(panel["iso3"])].copy()
    x_all = np.sort(sub["year"].unique())
    for name, s in CONFIG["series"].items():
        ser = sub[sub["source"].eq(name)].sort_values("year")
        ax.plot(ser["year"], ser["value_pct"], color=s["color"], lw=s["linewidth"], ls=s["linestyle"], marker=s["marker"],
                ms=s["markersize"], markeredgewidth=0.5, label=name, zorder=3)
    ax.set_xlim(x_all.min()-0.5, x_all.max()+0.5)
    ax.set_ylim(*panel["y_limits"])
    ax.set_xticks(panel["x_ticks"])
    yticks = np.arange(panel["y_limits"][0], panel["y_limits"][1]+1e-9, 10)
    ax.set_yticks(yticks)
    add_vertical_lines(ax, panel["x_ticks"], CONFIG)
    add_horizontal_lines(ax, yticks, CONFIG)
    ax.axhline(0, color=CONFIG["zero_line_color"], alpha=CONFIG["zero_line_alpha"], lw=CONFIG["zero_linewidth"], ls=CONFIG["zero_linestyle"], zorder=2)
    ax.set_xlabel(panel["x_label"])
    ax.set_ylabel(panel["y_label"])
    ax.set_title(panel["title"], loc=panel.get("title_loc", "left"), fontsize=9.0, pad=6.0)
    set_spines_ticks(ax, CONFIG)
    if panel.get("legend", False):
        leg=ax.legend(loc=CONFIG["legend_loc"], frameon=CONFIG["legend_frameon"], fancybox=CONFIG["legend_fancybox"], edgecolor=CONFIG["legend_edgecolor"], facecolor=CONFIG["legend_facecolor"])
        leg.get_frame().set_linewidth(0.8)
    save_all(fig, panel["stem"])
    plt.close(fig)

def main():
    apply_style(CONFIG["font_base_size"])
    df = pd.read_csv(SOURCE)
    for panel in CONFIG["panels"]:
        draw_panel(df, panel)

if __name__ == "__main__":
    main()
