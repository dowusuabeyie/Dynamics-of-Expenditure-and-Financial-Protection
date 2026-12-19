from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parents[1] / 'output' / 'replication' / 'figure_data'
PLOTS_DIR = BASE_DIR.parents[1] / 'output' / 'replication' / 'figures'
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

CONFIG = {

    # Files

    'data_file': DATA_DIR / 'Fig_5_country_rank_dispersion.csv',
    'median_file': DATA_DIR / 'Fig_5_median_ranks.csv',
    'output_stem': 'Fig_5',

    # Figure layout

    'figure_size': (7.0, 4.8),
    'layout': {'left': 0.27, 'right': 0.985, 'top': 0.84, 'bottom': 0.14},

    # Global style

    'font_sizes': {'base': 9, 'title': 10, 'axes': 10, 'ticks': 8, 'legend': 8},
    'axes_linewidth': 0.8,
    'tick_width': 0.8,
    'tick_length': 3.0,
    'tick_direction': 'in',

    # Facet-strip title

    'panel_title': 'Dispersion of national expenditure hierarchies',
    'panel_title_alignment': 'center',
    'panel_title_fontsize': 13.5,
    'show_facet_strip': True,
    'facet_strip_height': 0.17,
    'facet_strip_facecolor': '#E6E6E6',
    'facet_strip_edgecolor': '#222222',
    'facet_strip_linewidth': 0.9,

    # Category order and labels

    'category_order': [
        'Food and beverages', 'Energy', 'Clothing and footwear', 'Health',
        'Water', 'Other goods and services', 'Education', 'Housing',
        'Communication (ICT)', 'Transport', 'Financial services',
    ],
    'category_label_map': {},

    # Jittered country points

    'point_seed': 2501,
    'x_jitter': 0.14,
    'y_jitter': 0.10,
    'point_marker': 'o',
    'point_size': 8,
    'point_facecolor': "#504C4C",
    'point_edgecolor': '#504C4C',
    'point_alpha': 0.28,
    'point_linewidth': 0.50,
    'point_fill': False,

    # Median diamonds

    'median_marker': 'D',
    'median_size': 35,
    'median_facecolor': '#3D7BE0',
    'median_edgecolor': '#3D7BE0',
    'median_alpha': 0.98,
    'median_linewidth': 0.8,

    # Axes and ticks

    'x_limits': (0.5, 11.5),
    'x_tick_values': list(range(1, 12)),
    'x_major_step': 1.0,
    'x_tick_decimals': 0,
    'x_label': 'Rank within country (1 = lowest expenditure elasticity)',
    'y_label': '',

    # Reference lines

    'show_vertical_reference_lines': True,
    'show_horizontal_reference_lines': True,
    'horizontal_reference_offset': 0.25,
    'guide_line_color': '#C9C9C9',
    'guide_line_linewidth': 0.7,
    'guide_line_linestyle': (0, (10, 5)),
    'guide_line_alpha': 0.70,

    # Spines and ticks

    'show_top_spine': True,
    'show_right_spine': True,
    'show_left_spine': True,
    'show_bottom_spine': True,
    'show_top_ticks': False,
    'show_right_ticks': False,

    # Legend

    'show_legend': False,
    'legend_label': 'Median country rank',
    'legend_fontsize': 8,
    'legend_loc': 'lower right',
    'legend_bbox_to_anchor': (0.995, 0.005),
    'legend_frameon': False,
    'legend_handlelength': 1.8,
    'legend_handletextpad': 0.55,
    'legend_borderaxespad': 0.0,

    # Export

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
        for xv in cfg['x_tick_values']:
            ax.axvline(xv, color=cfg['guide_line_color'], linewidth=cfg['guide_line_linewidth'],
                       linestyle=cfg['guide_line_linestyle'], alpha=cfg['guide_line_alpha'], zorder=0)
    if cfg['show_horizontal_reference_lines']:
        for y in y_positions:
            for yy in (y - cfg['horizontal_reference_offset'], y + cfg['horizontal_reference_offset']):
                ax.axhline(yy, color=cfg['guide_line_color'], linewidth=cfg['guide_line_linewidth'],
                           linestyle=cfg['guide_line_linestyle'], alpha=cfg['guide_line_alpha'], zorder=0)


def main():
    apply_science_style(CONFIG)

    df = pd.read_csv(CONFIG['data_file'])
    med = pd.read_csv(CONFIG['median_file'])

    df['category'] = pd.Categorical(df['category'], categories=CONFIG['category_order'], ordered=True)
    med['category'] = pd.Categorical(med['category'], categories=CONFIG['category_order'], ordered=True)
    df = df.sort_values(['category', 'rank']).reset_index(drop=True)
    med = med.sort_values('category').reset_index(drop=True)

    y_positions = np.arange(len(CONFIG['category_order']), 0, -1)
    y_map = {cat: y for cat, y in zip(CONFIG['category_order'], y_positions)}

    rng = np.random.default_rng(CONFIG['point_seed'])
    df['x_plot'] = df['rank'] + rng.uniform(-CONFIG['x_jitter'], CONFIG['x_jitter'], size=len(df))
    df['y_plot'] = df['category'].map(y_map).astype(float) + rng.uniform(-CONFIG['y_jitter'], CONFIG['y_jitter'], size=len(df))
    med['y_plot'] = med['category'].map(y_map).astype(float)

    fig, ax = plt.subplots(figsize=CONFIG['figure_size'])
    add_reference_lines(ax, CONFIG, y_positions)

    facecolors = 'none' if not CONFIG['point_fill'] else CONFIG['point_facecolor']
    ax.scatter(df['x_plot'], df['y_plot'], s=CONFIG['point_size'], marker=CONFIG['point_marker'],
               facecolors=facecolors, edgecolors=CONFIG['point_edgecolor'], linewidths=CONFIG['point_linewidth'],
               alpha=CONFIG['point_alpha'], zorder=2)

    ax.scatter(med['median_rank'], med['y_plot'], s=CONFIG['median_size'], marker=CONFIG['median_marker'],
               facecolors=CONFIG['median_facecolor'], edgecolors=CONFIG['median_edgecolor'],
               linewidths=CONFIG['median_linewidth'], alpha=CONFIG['median_alpha'], zorder=3)

    ax.set_xlim(*CONFIG['x_limits'])
    ax.set_xticks(CONFIG['x_tick_values'])
    format_xtick_labels(ax, CONFIG)
    ax.set_ylim(0.35, len(CONFIG['category_order']) + 0.65)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([CONFIG['category_label_map'].get(c, c) for c in CONFIG['category_order']])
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

    if CONFIG['show_legend']:
        legend_handle = Line2D([0], [0], linestyle='None', marker=CONFIG['median_marker'],
                               markerfacecolor=CONFIG['median_facecolor'], markeredgecolor=CONFIG['median_edgecolor'],
                               markeredgewidth=CONFIG['median_linewidth'], markersize=np.sqrt(CONFIG['median_size']),
                               label=CONFIG['legend_label'])
        ax.legend(handles=[legend_handle], loc=CONFIG['legend_loc'], bbox_to_anchor=CONFIG['legend_bbox_to_anchor'],
                  frameon=CONFIG['legend_frameon'], handlelength=CONFIG['legend_handlelength'],
                  handletextpad=CONFIG['legend_handletextpad'], borderaxespad=CONFIG['legend_borderaxespad'],
                  prop={'size': CONFIG['legend_fontsize']})

    export_figure(fig, CONFIG['output_stem'], PLOTS_DIR,
                  formats=CONFIG['export_formats'], jpg_dpi=CONFIG['jpg_dpi'],
                  pad_inches=CONFIG['pad_inches'], jpg_quality=CONFIG['jpg_quality'])
    plt.close(fig)


if __name__ == '__main__':
    main()
