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

# FIGURE 10: financial resilience and protection-related payments.
# One panel. Black/blue outcomes, horizontally offset points and 95% CIs.
# Data are the underlying Findex 2024 country-FE coefficients in percentage points.
# The omitted reference category is resources lasting less than two weeks.
CONFIG = {
    # Files
    'data_file': DATA_DIR / 'Fig_10_resilience_associations.csv',
    'output_stem': 'Fig_10',

    # Size, typography, and margins
    'figure_size': (4.3, 4.8),
    'layout': {'left': 0.23, 'right': 0.985, 'top': 0.83, 'bottom': 0.25},
    'font_sizes': {'base': 9, 'title': 10, 'axes': 10, 'ticks': 8, 'legend': 8},
    'axes_linewidth': 0.8,
    'tick_width': 0.8,
    'tick_length': 3.0,
    'tick_direction': 'in',

    # Title strip (matching Figures 2-6)
    'panel_title': 'Financial resilience and protection payments',
    'panel_title_alignment': 'center',  # 'center' or 'left'
    'panel_title_fontsize': 12.8,
    'show_facet_strip': True,
    'facet_strip_height': 0.17,
    'facet_strip_facecolor': '#E6E6E6',
    'facet_strip_edgecolor': '#222222',
    'facet_strip_linewidth': 0.9,

    # Reference duration is less than two weeks, so it is NOT an estimate.
    'resource_order': ['Over two months', 'Two months', 'One month'],
    'resource_label_map': {},
    'outcomes': {
        'Regular insurance payments': {
            'label': 'Regular insurance payments',
            'point_color': 'black', 'ci_color': 'black',
            'marker': 'o', 'marker_size': 5.0,
            'offset': +0.17,
        },
        'Formal old-age saving': {
            'label': 'Formal old-age saving',
            'point_color': '#3D7BE0', 'ci_color': '#3D7BE0',
            'marker': 'o', 'marker_size': 5.0,
            'offset': -0.17,
        },
    },
    'ci_linewidth': 1.0,
    'ci_capsize': 0.065,  # 0 removes the vertical end caps

    # Axis endpoints and ticks (identical endpoints for this figure)
    'x_limits': (-4.0, 10.0),
    'x_tick_values': [-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
    'x_tick_decimals': 0,
    'x_label': 'Difference from under two weeks (percentage points)',
    'y_label': '',

    # Vertical and horizontally offset guides
    'show_vertical_reference_lines': True,
    'show_horizontal_reference_lines': True,
    'horizontal_reference_offset': 0.29,
    'guide_line_color': '#C9C9C9',
    'guide_line_linewidth': 0.7,
    'guide_line_linestyle': (0, (10, 5)),
    'guide_line_alpha': 0.70,
    'zero_x': 0.0,
    'zero_line_color': '#596664',
    'zero_line_linewidth': 1.05,
    'zero_line_linestyle': (0, (10, 5)),
    'zero_line_alpha': 0.95,

    # Spines and ticks
    'show_top_spine': True, 'show_right_spine': True,
    'show_left_spine': True, 'show_bottom_spine': True,
    'show_top_ticks': False, 'show_right_ticks': False,

    # Legend: use fig coordinates, editable like the other figures
    'show_legend': True,
    'legend_fontsize': 8,
    'legend_loc': 'lower center',
    'legend_bbox_to_anchor': (0.61, 0.1),
    'legend_ncol': 2,
    'legend_frameon': False,
    'legend_handlelength': 2.2,
    'legend_handletextpad': 0.5,
    'legend_columnspacing': 1.3,
    'legend_labelspacing': 0.5,
    'legend_borderaxespad': 0.0,

    # Exports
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
        ax.set_title(cfg['panel_title'], fontsize=cfg['panel_title_fontsize'],
                     loc=cfg['panel_title_alignment'])
        return
    strip = Rectangle((0, 1), 1, cfg['facet_strip_height'], transform=ax.transAxes,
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
            if np.isclose(x, cfg['zero_x']):
                continue
            ax.axvline(x, color=cfg['guide_line_color'], linewidth=cfg['guide_line_linewidth'],
                       linestyle=cfg['guide_line_linestyle'], alpha=cfg['guide_line_alpha'], zorder=0)
    if cfg['show_horizontal_reference_lines']:
        for y in y_base:
            for yy in (y - cfg['horizontal_reference_offset'], y + cfg['horizontal_reference_offset']):
                ax.axhline(yy, color=cfg['guide_line_color'], linewidth=cfg['guide_line_linewidth'],
                           linestyle=cfg['guide_line_linestyle'], alpha=cfg['guide_line_alpha'], zorder=0)
    ax.axvline(cfg['zero_x'], color=cfg['zero_line_color'], linewidth=cfg['zero_line_linewidth'],
               linestyle=cfg['zero_line_linestyle'], alpha=cfg['zero_line_alpha'], zorder=1)


def draw_interval(ax, x, lo, hi, y, spec, cfg):
    ax.hlines(y, lo, hi, color=spec['ci_color'], linewidth=cfg['ci_linewidth'], zorder=2)
    if cfg['ci_capsize']:
        ax.vlines([lo, hi], y - cfg['ci_capsize'], y + cfg['ci_capsize'],
                  color=spec['ci_color'], linewidth=cfg['ci_linewidth'], zorder=2)
    ax.plot(x, y, linestyle='None', marker=spec['marker'], markersize=spec['marker_size'],
            color=spec['point_color'], markerfacecolor=spec['point_color'],
            markeredgecolor=spec['point_color'], zorder=3)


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
    df = pd.read_csv(cfg['data_file'])
    required = {'outcome', 'resource_category', 'effect_pp', 'ci_low_pp', 'ci_high_pp'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing columns: {required.difference(df.columns)}')

    y_base = np.arange(len(cfg['resource_order']), 0, -1)
    y_map = dict(zip(cfg['resource_order'], y_base))
    fig, ax = plt.subplots(figsize=cfg['figure_size'])
    draw_guides(ax, y_base, cfg)

    for outcome, spec in cfg['outcomes'].items():
        subset = df[df['outcome'] == outcome]
        if set(subset['resource_category']) != set(cfg['resource_order']):
            raise ValueError(f'Incomplete data for {outcome}')
        for row in subset.itertuples(index=False):
            draw_interval(ax, row.effect_pp, row.ci_low_pp, row.ci_high_pp,
                          y_map[row.resource_category] + spec['offset'], spec, cfg)

    ax.set_xlim(*cfg['x_limits'])
    ax.set_xticks(cfg['x_tick_values'])
    ax.set_xticklabels([f"{x:.{cfg['x_tick_decimals']}f}" for x in cfg['x_tick_values']])
    ax.set_ylim(0.50, len(cfg['resource_order']) + 0.50)
    ax.set_yticks(y_base)
    ax.set_yticklabels([cfg['resource_label_map'].get(k, k) for k in cfg['resource_order']])
    ax.set_xlabel(cfg['x_label'])
    ax.set_ylabel(cfg['y_label'])
    for side in ('top', 'bottom', 'left', 'right'):
        ax.spines[side].set_visible(cfg[f'show_{side}_spine'])
    ax.tick_params(axis='x', top=cfg['show_top_ticks'], bottom=True)
    ax.tick_params(axis='y', right=cfg['show_right_ticks'], left=True)
    draw_title(ax, cfg)
    fig.subplots_adjust(**cfg['layout'])

    if cfg['show_legend']:
        handles = [Line2D([0], [0], color=spec['ci_color'], marker=spec['marker'],
                          linestyle='-', linewidth=cfg['ci_linewidth'],
                          markersize=spec['marker_size'], label=spec['label'])
                   for spec in cfg['outcomes'].values()]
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
