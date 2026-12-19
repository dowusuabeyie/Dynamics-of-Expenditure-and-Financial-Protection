from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parents[1] / 'output' / 'replication' / 'figure_data'
PLOTS_DIR = BASE_DIR.parents[1] / 'output' / 'replication' / 'figures'
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

CONFIG = {
    'data_file': DATA_DIR / 'Fig_4_expenditure_elasticities.csv',
    'output_stem': 'Fig_4',

    'figure_size': (6.0, 4.8),
    'layout': {'left': 0.31, 'right': 0.985, 'top': 0.83, 'bottom': 0.14},

    'font_sizes': {'base': 9, 'title': 9, 'axes': 9, 'ticks': 8, 'legend': 8},
    'axes_linewidth': 0.8,
    'tick_width': 0.8,
    'tick_length': 3.0,
    'tick_direction': 'in',

    'panel_title': 'Expenditure elasticities across income segments',
    'panel_title_alignment': 'center',
    'panel_title_fontsize': 12.5,
    'show_facet_strip': True,
    'facet_strip_height': 0.17,
    'facet_strip_facecolor': '#E6E6E6',
    'facet_strip_edgecolor': '#222222',
    'facet_strip_linewidth': 0.9,

    'category_order': [
        'Food and beverages', 'Energy', 'Clothing and footwear', 'Health',
        'Water', 'Other goods and services', 'Education', 'Housing',
        'Communication (ICT)', 'Transport', 'Financial services',
    ],
    'category_label_map': {},

    'point_color': '#3D7BE0',
    'point_marker': 'o',
    'point_markersize': 4.8,
    'ci_color': 'black',
    'ci_linewidth': 1.0,

    'x_limits': (0.5, 2.1),
    'x_major_step': 0.25,
    'x_tick_decimals': 2,
    'x_label': 'Estimated expenditure elasticity (country fixed effects)',
    'y_label': '',

    'show_vertical_reference_lines': True,
    'show_horizontal_reference_lines': True,
    'horizontal_reference_offset': 0.18,
    'guide_line_color': '#C9C9C9',
    'guide_line_linewidth': 0.7,
    'guide_line_linestyle': (0, (10, 5)),
    'guide_line_alpha': 0.70,
    'reference_x': 1.0,
    'reference_line_color': "#596664",
    'reference_line_linewidth': 1.05,
    'reference_line_linestyle': (0, (10, 5)),
    'reference_line_alpha': 0.95,

    'show_top_spine': True,
    'show_right_spine': True,
    'show_left_spine': True,
    'show_bottom_spine': True,
    'show_top_ticks': False,
    'show_right_ticks': False,

    'export_formats': ('pdf', 'svg', 'jpg'),
    'jpg_dpi': 450,
    'pad_inches': 0.08,
    'jpg_quality': 95,
}


def apply_science_style(cfg):
    try:
        import scienceplots  # noqa: F401
        plt.style.use(['science', 'no-latex'])
    except Exception:
        plt.style.use('default')
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': cfg['font_sizes']['base'],
        'axes.labelsize': cfg['font_sizes']['axes'],
        'axes.titlesize': cfg['font_sizes']['title'],
        'xtick.labelsize': cfg['font_sizes']['ticks'],
        'ytick.labelsize': cfg['font_sizes']['ticks'],
        'legend.fontsize': cfg['font_sizes']['legend'],
        'axes.linewidth': cfg['axes_linewidth'],
        'axes.edgecolor': 'black',
        'xtick.direction': cfg['tick_direction'],
        'ytick.direction': cfg['tick_direction'],
        'xtick.major.width': cfg['tick_width'],
        'ytick.major.width': cfg['tick_width'],
        'xtick.major.size': cfg['tick_length'],
        'ytick.major.size': cfg['tick_length'],
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'axes.grid': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
    })


def endpoint_ticks(bounds, step):
    lo, hi = bounds
    n = int(round((hi - lo) / step))
    return np.linspace(lo, hi, n + 1)


def export_figure(fig, stem, outdir, formats=('pdf', 'svg', 'jpg'), jpg_dpi=450, pad_inches=0.08, jpg_quality=95):
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        out = outdir / f'{stem}.{ext}'
        if ext == 'jpg':
            fig.savefig(out, format='jpg', dpi=jpg_dpi, bbox_inches='tight', pad_inches=pad_inches,
                        pil_kwargs={'quality': jpg_quality, 'subsampling': 0})
        else:
            fig.savefig(out, format=ext, bbox_inches='tight', pad_inches=pad_inches)


def add_facet_strip(ax, text, cfg):
    if not cfg['show_facet_strip']:
        loc = 'left' if cfg['panel_title_alignment'] == 'left' else 'center'
        ax.set_title(text, loc=loc, fontsize=cfg['panel_title_fontsize'])
        return
    rect = Rectangle((0, 1.0), 1.0, cfg['facet_strip_height'], transform=ax.transAxes,
                     clip_on=False, facecolor=cfg['facet_strip_facecolor'],
                     edgecolor=cfg['facet_strip_edgecolor'], linewidth=cfg['facet_strip_linewidth'])
    ax.add_patch(rect)
    x = 0.03 if cfg['panel_title_alignment'] == 'left' else 0.5
    ha = 'left' if cfg['panel_title_alignment'] == 'left' else 'center'
    ax.text(x, 1.0 + cfg['facet_strip_height'] / 2, text, transform=ax.transAxes,
            ha=ha, va='center', fontsize=cfg['panel_title_fontsize'])


def format_xtick_labels(ax, cfg):
    ax.set_xticklabels([f"{val:.{cfg['x_tick_decimals']}f}" for val in ax.get_xticks()])


def add_reference_lines(ax, cfg, y_positions):
    if cfg['show_vertical_reference_lines']:
        for xv in endpoint_ticks(cfg['x_limits'], cfg['x_major_step']):
            if np.isclose(xv, cfg['reference_x']):
                continue
            ax.axvline(xv, color=cfg['guide_line_color'], linewidth=cfg['guide_line_linewidth'],
                       linestyle=cfg['guide_line_linestyle'], alpha=cfg['guide_line_alpha'], zorder=0)
    if cfg['show_horizontal_reference_lines']:
        for y in y_positions:
            for yy in (y - cfg['horizontal_reference_offset'], y + cfg['horizontal_reference_offset']):
                ax.axhline(yy, color=cfg['guide_line_color'],
                           linewidth=cfg['guide_line_linewidth'], linestyle=cfg['guide_line_linestyle'],
                           alpha=cfg['guide_line_alpha'], zorder=0)
    ax.axvline(cfg['reference_x'], color=cfg['reference_line_color'], linewidth=cfg['reference_line_linewidth'],
               linestyle=cfg['reference_line_linestyle'], alpha=cfg['reference_line_alpha'], zorder=1)


def main():
    apply_science_style(CONFIG)
    df = pd.read_csv(CONFIG['data_file'], keep_default_na=False)
    df['category'] = pd.Categorical(df['category'], categories=CONFIG['category_order'], ordered=True)
    df = df.sort_values('category')
    y_positions = np.arange(len(df), 0, -1)

    fig, ax = plt.subplots(figsize=CONFIG['figure_size'])
    add_reference_lines(ax, CONFIG, y_positions)
    ax.hlines(y_positions, df['ci_low'], df['ci_high'], color=CONFIG['ci_color'], linewidth=CONFIG['ci_linewidth'], zorder=2)
    ax.plot(df['estimate'], y_positions, linestyle='None', marker=CONFIG['point_marker'],
            markersize=CONFIG['point_markersize'], markerfacecolor=CONFIG['point_color'],
            markeredgecolor=CONFIG['point_color'], color=CONFIG['point_color'], zorder=3)

    ax.set_xlim(*CONFIG['x_limits'])
    ax.set_xticks(endpoint_ticks(CONFIG['x_limits'], CONFIG['x_major_step']))
    format_xtick_labels(ax, CONFIG)
    ax.set_ylim(0.45, len(df) + 0.55)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([CONFIG['category_label_map'].get(c, c) for c in df['category']])
    ax.set_xlabel(CONFIG['x_label'])
    ax.set_ylabel(CONFIG['y_label'])

    ax.spines['top'].set_visible(CONFIG['show_top_spine'])
    ax.spines['right'].set_visible(CONFIG['show_right_spine'])
    ax.spines['left'].set_visible(CONFIG['show_left_spine'])
    ax.spines['bottom'].set_visible(CONFIG['show_bottom_spine'])
    ax.tick_params(axis='x', top=CONFIG['show_top_ticks'], bottom=True)
    ax.tick_params(axis='y', right=CONFIG['show_right_ticks'], left=True)

    add_facet_strip(ax, CONFIG['panel_title'], CONFIG)
    fig.subplots_adjust(**CONFIG['layout'])
    export_figure(fig, CONFIG['output_stem'], PLOTS_DIR, formats=CONFIG['export_formats'],
                  jpg_dpi=CONFIG['jpg_dpi'], pad_inches=CONFIG['pad_inches'], jpg_quality=CONFIG['jpg_quality'])
    plt.close(fig)


if __name__ == '__main__':
    main()
