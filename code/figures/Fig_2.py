from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from figure_style import apply_science_style, endpoint_ticks, export_figure

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parents[1] / 'output' / 'replication' / 'figure_data'
PLOTS_DIR = BASE_DIR.parents[1] / 'output' / 'replication' / 'figures'

CONFIG = {

    # Files

    'data_file': DATA_DIR / 'Fig_2_regional_mean_annual_diversity_changes.csv',
    'output_stem': 'Fig_2',

    # Figure size and panel layout

    'figure_size': (6.0, 4.9),
    'layout': {
        'left': 0.085,
        'right': 0.985,
        'top': 0.84,
        'bottom': 0.23,
        'wspace': 0.11,
    },
    'sharey': True,
    'panel_titles': ['Shannon diversity', 'Gini-Simpson diversity'],
    'panel_title_alignment': 'center',  # 'left' or 'center'
    'panel_title_fontsize': 13.5,

    # Global style

    'font_sizes': {'base': 9, 'title': 12, 'axes': 9, 'ticks': 8, 'legend': 10},
    'axes_linewidth': 0.8,
    'tick_width': 0.8,
    'tick_length': 3.0,
    'tick_direction': 'in',

    # Data mapping

    'metrics': [
        'Shannon diversity',
        'Gini-Simpson diversity',
    ],
    'regions': ['SSA', 'SA', 'EAP', 'ECA', 'LAC', 'NA'],
    'region_label_map': {
        'SSA': 'SSA',
        'SA': 'SA',
        'EAP': 'EAP',
        'ECA': 'ECA',
        'LAC': 'LAC',
        'NA': 'NA',
    },
    'multiply_x_by_100': True,
    'period_settings': {
        '2011–2017': {
            'label': '2011–2017',
            'color': 'black',
            'marker': 'o',
            'markersize': 5.0,
            'offset': -0.14,
        },
        '2017–2021': {
            'label': '2017–2021',
            'color': '#3D7BE0',
            'marker': 'o',
            'markersize': 5.0,
            'offset': 0.14,
        },
    },
    'ci_linewidth': 1.0,
    'regions_without_intervals': ['NA'],

    # Axes and labels

    'x_limits': (-1.5, 1.5),
    'x_major_step': 0.5,
    'x_label': r'Annual change $\times 100$',
    'y_label': '',
    'show_panel_xlabels': True,
    'show_panel_ylabels': True,
    'x_tick_decimals': 2,

    # Reference lines and separators

    'guide_line_color': '#C9C9C9',
    'guide_line_linewidth': 0.7,
    'guide_line_linestyle': (0, (10, 5)),
    'guide_line_alpha': 0.70,
    'zero_line_color': '#8A9B99',
    'zero_line_linewidth': 1.05,
    'zero_line_linestyle': (0, (10, 5)),
    'zero_line_alpha': 0.95,
    'show_vertical_reference_lines': True,
    'show_horizontal_reference_lines': True,
    'horizontal_reference_offset': 0.30,

    # Facet-strip styling

    'show_facet_strip': True,
    'facet_strip_height': 0.17,
    'facet_strip_facecolor': '#E6E6E6',
    'facet_strip_edgecolor': '#222222',
    'facet_strip_linewidth': 0.9,

    # Spines and ticks

    'show_top_spine': True,
    'show_right_spine': True,
    'show_left_spine': True,
    'show_bottom_spine': True,
    'show_top_ticks': False,
    'show_right_ticks': False,

    # Legend

    'show_legend': True,
    'legend_fontsize': 10,
    'legend_loc': 'lower center',
    'legend_bbox_to_anchor': (0.55, 0.08),
    'legend_ncol': 2,
    'legend_frameon': True,
    'legend_handlelength': 2.3,
    'legend_handletextpad': 0.55,
    'legend_columnspacing': 1.8,
    'legend_labelspacing': 0.6,
    'legend_borderaxespad': 0.0,

    # Export

    'export_formats': ('pdf', 'svg', 'jpg'),
    'jpg_dpi': 450,
    'pad_inches': 0.08,
    'jpg_quality': 95,
}


def add_facet_strip(ax, text, cfg):
    if not cfg['show_facet_strip']:
        loc = 'left' if cfg['panel_title_alignment'] == 'left' else 'center'
        ax.set_title(text, loc=loc, fontsize=cfg['panel_title_fontsize'])
        return
    rect = Rectangle((0, 1.0), 1.0, cfg['facet_strip_height'],
                     transform=ax.transAxes, clip_on=False,
                     facecolor=cfg['facet_strip_facecolor'],
                     edgecolor=cfg['facet_strip_edgecolor'],
                     linewidth=cfg['facet_strip_linewidth'])
    ax.add_patch(rect)
    if cfg['panel_title_alignment'] == 'left':
        x = 0.03
        ha = 'left'
    else:
        x = 0.5
        ha = 'center'
    ax.text(x, 1.0 + cfg['facet_strip_height'] / 2, text,
            transform=ax.transAxes, ha=ha, va='center',
            fontsize=cfg['panel_title_fontsize'])


def format_xtick_labels(ax, cfg):
    labels = [f"{val:.{cfg['x_tick_decimals']}f}" for val in ax.get_xticks()]
    ax.set_xticklabels(labels)


def prepare_positions(cfg):
    base = np.arange(len(cfg['regions']), 0, -1)
    period_positions = {
        period: base + pset['offset'] for period, pset in cfg['period_settings'].items()
    }
    return base, period_positions


def add_reference_lines(ax, cfg, base_positions):
    if cfg['show_vertical_reference_lines']:
        for xv in endpoint_ticks(cfg['x_limits'], cfg['x_major_step']):
            if np.isclose(xv, 0.0):
                continue
            ax.axvline(xv, color=cfg['guide_line_color'], linewidth=cfg['guide_line_linewidth'],
                       linestyle=cfg['guide_line_linestyle'], alpha=cfg['guide_line_alpha'], zorder=0)

    if cfg['show_horizontal_reference_lines']:
        for y in base_positions:
            for yy in (y - cfg['horizontal_reference_offset'], y + cfg['horizontal_reference_offset']):
                ax.axhline(yy, color=cfg['guide_line_color'], linewidth=cfg['guide_line_linewidth'],
                           linestyle=cfg['guide_line_linestyle'], alpha=cfg['guide_line_alpha'], zorder=0)

    ax.axvline(0.0, color=cfg['zero_line_color'], linewidth=cfg['zero_line_linewidth'],
               linestyle=cfg['zero_line_linestyle'], alpha=cfg['zero_line_alpha'], zorder=1)


def draw_metric_panel(ax, df, metric, cfg, base_positions, period_positions):
    sub = df[df['metric'] == metric].copy()
    sub['region_order'] = sub['region_code'].map({r: i for i, r in enumerate(cfg['regions'])})
    sub = sub.sort_values(['region_order', 'period'])

    if cfg['multiply_x_by_100']:
        for col in ['mean_annual_change', 'ci_low', 'ci_high']:
            sub[col] = 100.0 * sub[col]

    add_reference_lines(ax, cfg, base_positions)

    for period, pset in cfg['period_settings'].items():
        ss = sub[sub['period'] == period].set_index('region_code').reindex(cfg['regions']).reset_index()
        x = ss['mean_annual_change'].to_numpy()
        y = period_positions[period]
        lo = ss['ci_low'].to_numpy()
        hi = ss['ci_high'].to_numpy()

        no_ci_regions = set(cfg['regions_without_intervals'])
        for region, xi, yi, l, h in zip(ss['region_code'], x, y, lo, hi):
            if region not in no_ci_regions and np.isfinite(l) and np.isfinite(h):
                ax.hlines(yi, l, h, color=pset['color'], linewidth=cfg['ci_linewidth'], zorder=2)
            ax.plot(xi, yi, linestyle='None', marker=pset['marker'], markersize=pset['markersize'],
                    markerfacecolor=pset['color'], markeredgecolor=pset['color'], color=pset['color'], zorder=3)

    ax.set_xlim(*cfg['x_limits'])
    ax.set_xticks(endpoint_ticks(cfg['x_limits'], cfg['x_major_step']))
    format_xtick_labels(ax, cfg)
    ax.set_ylim(0.45, len(cfg['regions']) + 0.55)
    ax.set_yticks(base_positions)
    ax.set_yticklabels([cfg['region_label_map'].get(r, r) for r in cfg['regions']])

    ax.spines['top'].set_visible(cfg['show_top_spine'])
    ax.spines['right'].set_visible(cfg['show_right_spine'])
    ax.spines['left'].set_visible(cfg['show_left_spine'])
    ax.spines['bottom'].set_visible(cfg['show_bottom_spine'])
    ax.tick_params(axis='x', top=cfg['show_top_ticks'], bottom=True)
    ax.tick_params(axis='y', right=cfg['show_right_ticks'], left=True)


def main():
    apply_science_style(
        font_sizes=CONFIG['font_sizes'],
        axes_linewidth=CONFIG['axes_linewidth'],
        tick_width=CONFIG['tick_width'],
        tick_length=CONFIG['tick_length'],
        tick_direction=CONFIG['tick_direction'],
    )

    df = pd.read_csv(CONFIG['data_file'], keep_default_na=False)
    base_positions, period_positions = prepare_positions(CONFIG)

    fig, axes = plt.subplots(1, 2, figsize=CONFIG['figure_size'], sharey=CONFIG['sharey'])

    for i, (ax, metric, title) in enumerate(zip(axes, CONFIG['metrics'], CONFIG['panel_titles'])):
        draw_metric_panel(ax, df, metric, CONFIG, base_positions, period_positions)
        add_facet_strip(ax, title, CONFIG)
        if CONFIG['show_panel_xlabels']:
            ax.set_xlabel(CONFIG['x_label'])
        if CONFIG['show_panel_ylabels'] and i == 0:
            ax.set_ylabel(CONFIG['y_label'])

    fig.subplots_adjust(**CONFIG['layout'])

    if CONFIG['show_legend']:
        handles = [
            Line2D([0], [0], color=pset['color'], marker=pset['marker'], linestyle='-',
                   linewidth=cfg['ci_linewidth'] if (cfg := CONFIG) else 1.0,
                   markersize=pset['markersize'], label=pset['label'])
            for _, pset in CONFIG['period_settings'].items()
        ]
        fig.legend(handles=handles,
                   loc=CONFIG['legend_loc'], bbox_to_anchor=CONFIG['legend_bbox_to_anchor'],
                   ncol=CONFIG['legend_ncol'], frameon=CONFIG['legend_frameon'],
                   handlelength=CONFIG['legend_handlelength'], handletextpad=CONFIG['legend_handletextpad'],
                   columnspacing=CONFIG['legend_columnspacing'], labelspacing=CONFIG['legend_labelspacing'],
                   borderaxespad=CONFIG['legend_borderaxespad'],
                   prop={'size': CONFIG['legend_fontsize']})

    export_figure(fig, CONFIG['output_stem'], PLOTS_DIR,
                  formats=CONFIG['export_formats'], jpg_dpi=CONFIG['jpg_dpi'],
                  pad_inches=CONFIG['pad_inches'], jpg_quality=CONFIG['jpg_quality'])
    plt.close(fig)


if __name__ == '__main__':
    main()
