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

# APPENDIX FIGURE D.1: country-level category order reversals.
# Seven separately identified expenditure categories produce 21 possible pairs.
# The 292 observations are 146 economies in each of two historical intervals.
# Regional median diamonds are computed from the country-level observations.
CONFIG = {
    'data_file': DATA_DIR / 'Fig_D_1_country_rank_reversals.csv',
    'output_stem': 'Fig_D_1',

    # Figure size, fonts and margins
    'figure_size': (5.0, 4.9),
    'layout': {'left': 0.12, 'right': 0.985, 'top': 0.83, 'bottom': 0.26},
    'font_sizes': {'base': 9, 'title': 10, 'axes': 10, 'ticks': 8, 'legend': 8},
    'axes_linewidth': 0.8,
    'tick_width': 0.8,
    'tick_length': 3.0,
    'tick_direction': 'in',

    # Title strip and placement
    'panel_title': 'Changes in the ordering of expenditure categories',
    'panel_title_alignment': 'center',  # or 'left'
    'panel_title_fontsize': 12.8,
    'show_facet_strip': True,
    'facet_strip_height': 0.17,
    'facet_strip_facecolor': '#E6E6E6',
    'facet_strip_edgecolor': '#222222',
    'facet_strip_linewidth': 0.9,

    # Consistent six-region codes. Definitions are also in the data file.
    'region_order': ['SSA', 'SA', 'EAP', 'ECA', 'LAC', 'NA'],
    'region_label_map': {
        'SSA': 'SSA', 'SA': 'SA', 'EAP': 'EAP',
        'ECA': 'ECA', 'LAC': 'LAC', 'NA': 'NA',
    },
    # SSA: Sub-Saharan Africa
    # SA: South Asia
    # EAP: East Asia and Pacific
    # ECA: Europe and Central Asia
    # LAC: Latin America and the Caribbean
    # NA: North America

    # Period-specific points, medians, markers, and vertical separation
    'period_settings': {
        '2011–2017': {
            'label': '2011–2017',
            'country_color': '#505050', 'country_alpha': 0.25,
            'median_color': 'black', 'median_marker': 'D',
            'median_size': 38,
            'offset': +0.13,
        },
        '2017–2021': {
            'label': '2017–2021',
            'country_color': '#3D7BE0', 'country_alpha': 0.21,
            'median_color': '#3D7BE0', 'median_marker': 'D',
            'median_size': 38,
            'offset': -0.13,
        },
    },
    'country_marker': 'o',
    'country_point_size': 12,
    'country_point_linewidth': 0.45,
    'country_point_filled': False,
    'point_seed': 20261119,
    'x_jitter': 0.09,
    'y_jitter': 0.065,
    'median_edge_linewidth': 0.6,

    # Axes and ticks, with padding for observations at zero.
    'x_limits': (-0.45, 9.5),
    'x_tick_values': list(range(0, 10)),
    'x_tick_decimals': 0,
    'x_label': 'Category rank reversals (out of 21 possible pairs)',
    'y_label': '',

    # Reference guides. Vertical lines follow 0, 1, ..., 9 exactly.
    'show_vertical_reference_lines': True,
    'show_horizontal_reference_lines': True,
    'horizontal_reference_offset': 0.29,
    'guide_line_color': '#C9C9C9',
    'guide_line_linewidth': 0.7,
    'guide_line_linestyle': (0, (10, 5)),
    'guide_line_alpha': 0.70,
    'show_zero_line': False,
    'zero_line_color': '#596664',
    'zero_line_linewidth': 1.05,
    'zero_line_linestyle': (0, (10, 5)),
    'zero_line_alpha': 0.95,

    # Spines and ticks
    'show_top_spine': True, 'show_right_spine': True,
    'show_left_spine': True, 'show_bottom_spine': True,
    'show_top_ticks': False, 'show_right_ticks': False,

    # Legend at bottom, using median diamonds to distinguish periods
    'show_legend': True,
    'legend_fontsize': 9,
    'legend_loc': 'lower center',
    'legend_bbox_to_anchor': (0.55, 0.1),
    'legend_ncol': 2,
    'legend_frameon': False,
    'legend_handlelength': 1.5,
    'legend_handletextpad': 0.5,
    'legend_columnspacing': 1.5,
    'legend_labelspacing': 0.5,
    'legend_borderaxespad': 0.0,

    # Export settings
    'export_formats': ('pdf', 'svg', 'jpg'),
    'jpg_dpi': 450,
    'pad_inches': 0.08,
    'jpg_quality': 95,
}


def apply_science_style(cfg):
    try:
        import scienceplots  # noqa: F401
        plt.style.use(['science', 'no-latex'])
    except ImportError:
        print('SciencePlots not installed: using matching serif fallback. Install requirements.txt for exact style.')
        plt.style.use('default')
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': cfg['font_sizes']['base'],
        'axes.titlesize': cfg['font_sizes']['title'],
        'axes.labelsize': cfg['font_sizes']['axes'],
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


def draw_title(ax, cfg):
    if not cfg['show_facet_strip']:
        ax.set_title(cfg['panel_title'], loc=cfg['panel_title_alignment'],
                     fontsize=cfg['panel_title_fontsize'])
        return
    strip = Rectangle((0, 1.0), 1, cfg['facet_strip_height'], transform=ax.transAxes,
                      clip_on=False, facecolor=cfg['facet_strip_facecolor'],
                      edgecolor=cfg['facet_strip_edgecolor'], linewidth=cfg['facet_strip_linewidth'])
    ax.add_patch(strip)
    left = cfg['panel_title_alignment'] == 'left'
    ax.text(0.03 if left else 0.5, 1 + cfg['facet_strip_height'] / 2,
            cfg['panel_title'], transform=ax.transAxes,
            ha='left' if left else 'center', va='center', fontsize=cfg['panel_title_fontsize'])


def draw_guides(ax, y_base, cfg):
    if cfg['show_vertical_reference_lines']:
        for x in cfg['x_tick_values']:
            if cfg['show_zero_line'] and np.isclose(x, 0.0):
                continue
            ax.axvline(x, color=cfg['guide_line_color'], linewidth=cfg['guide_line_linewidth'],
                       linestyle=cfg['guide_line_linestyle'], alpha=cfg['guide_line_alpha'], zorder=0)
    if cfg['show_horizontal_reference_lines']:
        for y in y_base:
            for yy in (y - cfg['horizontal_reference_offset'], y + cfg['horizontal_reference_offset']):
                ax.axhline(yy, color=cfg['guide_line_color'], linewidth=cfg['guide_line_linewidth'],
                           linestyle=cfg['guide_line_linestyle'], alpha=cfg['guide_line_alpha'], zorder=0)
    if cfg['show_zero_line']:
        ax.axvline(0, color=cfg['zero_line_color'], linewidth=cfg['zero_line_linewidth'],
                   linestyle=cfg['zero_line_linestyle'], alpha=cfg['zero_line_alpha'], zorder=1)


def export_figure(fig, cfg):
    for ext in cfg['export_formats']:
        file = PLOTS_DIR / f"{cfg['output_stem']}.{ext}"
        kw = dict(format=ext, bbox_inches='tight', pad_inches=cfg['pad_inches'])
        if ext == 'jpg':
            kw.update(dpi=cfg['jpg_dpi'], pil_kwargs={'quality': cfg['jpg_quality'], 'subsampling': 0})
        fig.savefig(file, **kw)
        print('Saved', file)


def main():
    cfg = CONFIG
    apply_science_style(cfg)
    df = pd.read_csv(cfg['data_file'], keep_default_na=False)
    required = {'country_code', 'region_code', 'period', 'reversed_pairs'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing columns: {required.difference(df.columns)}')
    if set(df['region_code']) != set(cfg['region_order']):
        raise ValueError('Unrecognized or missing region codes')
    if set(df['period']) != set(cfg['period_settings']):
        raise ValueError('Unexpected periods in data')

    y_base = np.arange(len(cfg['region_order']), 0, -1)
    y_map = dict(zip(cfg['region_order'], y_base))
    rng = np.random.default_rng(cfg['point_seed'])

    fig, ax = plt.subplots(figsize=cfg['figure_size'])
    draw_guides(ax, y_base, cfg)

    for period, spec in cfg['period_settings'].items():
        for region in cfg['region_order']:
            sub = df[(df['period'] == period) & (df['region_code'] == region)].copy()
            sub = sub.sort_values('country_code')
            if len(sub) == 0:
                raise ValueError(f'No data for {region}, {period}')
            center = y_map[region] + spec['offset']
            x = sub['reversed_pairs'].to_numpy(dtype=float)
            x_plot = x + rng.uniform(-cfg['x_jitter'], cfg['x_jitter'], len(sub))
            y_plot = center + rng.uniform(-cfg['y_jitter'], cfg['y_jitter'], len(sub))
            ax.scatter(x_plot, y_plot, s=cfg['country_point_size'], marker=cfg['country_marker'],
                       facecolors=spec['country_color'] if cfg['country_point_filled'] else 'none',
                       edgecolors=spec['country_color'], linewidths=cfg['country_point_linewidth'],
                       alpha=spec['country_alpha'], zorder=2)

            median = float(np.median(x))
            ax.scatter([median], [center], s=spec['median_size'], marker=spec['median_marker'],
                       facecolors=spec['median_color'], edgecolors=spec['median_color'],
                       linewidths=cfg['median_edge_linewidth'], zorder=3)

    ax.set_xlim(*cfg['x_limits'])
    ax.set_xticks(cfg['x_tick_values'])
    ax.set_xticklabels([f"{v:.{cfg['x_tick_decimals']}f}" for v in cfg['x_tick_values']])
    ax.set_ylim(0.48, len(cfg['region_order']) + 0.52)
    ax.set_yticks(y_base)
    ax.set_yticklabels([cfg['region_label_map'].get(c, c) for c in cfg['region_order']])
    ax.set_xlabel(cfg['x_label'])
    ax.set_ylabel(cfg['y_label'])

    for side in ('top', 'bottom', 'left', 'right'):
        ax.spines[side].set_visible(cfg[f'show_{side}_spine'])
    ax.tick_params(axis='x', top=cfg['show_top_ticks'], bottom=True)
    ax.tick_params(axis='y', right=cfg['show_right_ticks'], left=True)
    draw_title(ax, cfg)
    fig.subplots_adjust(**cfg['layout'])

    if cfg['show_legend']:
        handles = [Line2D([0], [0], linestyle='None', marker=s['median_marker'],
                          color=s['median_color'], markerfacecolor=s['median_color'],
                          markeredgecolor=s['median_color'],
                          markersize=np.sqrt(s['median_size']), label=s['label'])
                   for s in cfg['period_settings'].values()]
        fig.legend(handles=handles, loc=cfg['legend_loc'],
                   bbox_to_anchor=cfg['legend_bbox_to_anchor'],
                   ncol=cfg['legend_ncol'], frameon=cfg['legend_frameon'],
                   handlelength=cfg['legend_handlelength'],
                   handletextpad=cfg['legend_handletextpad'],
                   columnspacing=cfg['legend_columnspacing'],
                   labelspacing=cfg['legend_labelspacing'],
                   borderaxespad=cfg['legend_borderaxespad'],
                   prop={'size': cfg['legend_fontsize']})
    export_figure(fig, cfg)
    plt.close(fig)


if __name__ == '__main__':
    main()
