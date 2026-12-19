from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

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
    ax.tick_params(axis="both", which="major",
                   direction=cfg.get("tick_direction", "in"),
                   length=cfg.get("tick_length", 3),
                   width=cfg.get("tick_width", 0.8),
                   top=cfg.get("show_top_ticks", True),
                   right=cfg.get("show_right_ticks", True))


def add_horizontal_lines(ax, y_values, cfg, x0=None, x1=None, offset=0.0):
    if not cfg.get("show_horizontal_grid", True):
        return
    if x0 is None or x1 is None:
        x0, x1 = ax.get_xlim()
    x0 = x0 + offset
    x1 = x1 - offset
    for y in y_values:
        ax.hlines(y, x0, x1,
                  color=cfg.get("grid_color", "#B7B7B7"),
                  alpha=cfg.get("grid_alpha", 0.55),
                  linewidth=cfg.get("grid_linewidth", 0.7),
                  linestyle=cfg.get("grid_linestyle", (0, (10, 5))),
                  zorder=0)


def add_vertical_lines(ax, x_values, cfg, y0=None, y1=None, offset=0.0):
    if not cfg.get("show_vertical_grid", True):
        return
    if y0 is None or y1 is None:
        y0, y1 = ax.get_ylim()
    y0 = y0 + offset
    y1 = y1 - offset
    for xv in x_values:
        ax.vlines(xv, y0, y1,
                  color=cfg.get("grid_color", "#B7B7B7"),
                  alpha=cfg.get("grid_alpha", 0.55),
                  linewidth=cfg.get("grid_linewidth", 0.7),
                  linestyle=cfg.get("grid_linestyle", (0, (10, 5))),
                  zorder=0)


def save_all(fig, stem):
    for ext in ["pdf", "jpg", "svg"]:
        fig.savefig(PLOTS_DIR / f"{stem}.{ext}", dpi=600 if ext == "jpg" else None)


SOURCE = DATA_DIR / "Fig_F_2_risk_probabilities.csv"

CONFIG = {
    "output_stem": "Fig_F_2",
    "figure_size": (4.55, 2.95),
    "font_base_size": 9,
    "title": "Annual payment-feasibility probability under earnings risk",
    "title_loc": "left",
    "title_fontsize": 9.0,
    "title_pad": 6.0,
    "x_label": "Assumed earnings coefficient of variation (%)",
    "y_label": "Annual payment-feasibility probability (%)",
    "show_vertical_grid": True,
    "show_horizontal_grid": True,
    "grid_color": "#B7B7B7",
    "grid_alpha": 0.55,
    "grid_linewidth": 0.7,
    "grid_linestyle": (0, (10, 5)),
    "x_limits": (13, 62),
    "x_ticks": [15, 35, 60],
    "y_limits": (0, 100),
    "y_ticks": [0, 20, 40, 60, 80, 100],
    "axes_linewidth": 0.8,
    "tick_width": 0.8,
    "tick_length": 3,
    "tick_direction": "in",
    "show_top_spine": True,
    "show_right_spine": True,
    "show_bottom_spine": True,
    "show_left_spine": True,
    "show_top_ticks": True,
    "show_right_ticks": True,
    # color encodes payment type, line style/marker encodes income source
    "series": {
        ("Wage and salary", "Flat contribution"): {
            "color": "#000000", "marker": "o", "markersize": 3.6,
            "linewidth": 1.0, "linestyle": "-", "label": "Wage and salary (flat contribution)"
        },
        ("Wage and salary", "Income-proportional"): {
            "color": "#3D7BE0", "marker": "o", "markersize": 3.6,
            "linewidth": 1.0, "linestyle": "-", "label": "Wage and salary (income-proportional)"
        },
        ("Self-employment", "Flat contribution"): {
            "color": "#000000", "marker": "s", "markersize": 3.6,
            "linewidth": 1.0, "linestyle": "--", "label": "Self-employment (flat contribution)"
        },
        ("Self-employment", "Income-proportional"): {
            "color": "#3D7BE0", "marker": "s", "markersize": 3.6,
            "linewidth": 1.0, "linestyle": "--", "label": "Self-employment (income-proportional)"
        },
    },
    "legend_loc": "lower left",
    "legend_bbox_to_anchor": None,
    "legend_ncol": 1,
    "legend_frameon": True,
    "legend_fancybox": False,
    "legend_edgecolor": "#000000",
    "legend_facecolor": "white",
    "legend_borderpad": 0.35,
    "legend_handlelength": 2.0,
    "legend_columnspacing": 0.8,
    "legend_labelspacing": 0.35,
}


def main():
    apply_style(CONFIG["font_base_size"])
    df = pd.read_csv(SOURCE)

    fig, ax = plt.subplots(figsize=CONFIG["figure_size"])

    for (panel, payment_type), style in CONFIG["series"].items():
        sub = df[(df["panel"] == panel) & (df["payment_type"] == payment_type)].sort_values("assumed_earnings_cv_pct")
        ax.plot(sub["assumed_earnings_cv_pct"], sub["probability_pct"],
                color=style["color"], lw=style["linewidth"], ls=style["linestyle"],
                marker=style["marker"], ms=style["markersize"], markeredgewidth=0.5,
                label=style["label"], zorder=3)

    ax.set_xlim(*CONFIG["x_limits"])
    ax.set_ylim(*CONFIG["y_limits"])
    ax.set_xticks(CONFIG["x_ticks"])
    ax.set_yticks(CONFIG["y_ticks"])

    add_vertical_lines(ax, CONFIG["x_ticks"], CONFIG)
    add_horizontal_lines(ax, CONFIG["y_ticks"], CONFIG)

    ax.set_xlabel(CONFIG["x_label"])
    ax.set_ylabel(CONFIG["y_label"])
    ax.set_title(CONFIG["title"], loc=CONFIG["title_loc"], fontsize=CONFIG["title_fontsize"], pad=CONFIG["title_pad"])
    set_spines_ticks(ax, CONFIG)

    leg = ax.legend(loc=CONFIG["legend_loc"], bbox_to_anchor=CONFIG["legend_bbox_to_anchor"],
                    ncol=CONFIG["legend_ncol"], frameon=CONFIG["legend_frameon"],
                    fancybox=CONFIG["legend_fancybox"], edgecolor=CONFIG["legend_edgecolor"],
                    facecolor=CONFIG["legend_facecolor"], borderpad=CONFIG["legend_borderpad"],
                    handlelength=CONFIG["legend_handlelength"], columnspacing=CONFIG["legend_columnspacing"],
                    labelspacing=CONFIG["legend_labelspacing"])
    leg.get_frame().set_linewidth(0.8)

    save_all(fig, CONFIG["output_stem"])
    plt.close(fig)


if __name__ == "__main__":
    main()
