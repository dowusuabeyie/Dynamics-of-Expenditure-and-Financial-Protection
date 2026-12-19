"""Regional household expenditure shares by benchmark year and publication vintage."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd

from figure_style import apply_science_style, endpoint_ticks, export_figure

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR.parents[1] / 'output' / 'replication' / 'figure_data'
PLOTS_DIR = ROOT_DIR.parents[1] / 'output' / 'replication' / 'figures'

# Figure configuration

CONFIG = {
    'output_name': 'Fig_1',
    'data_file': DATA_DIR / 'Fig_1_regional_mean_shares.csv',

    # Typography and plotting style.
    'figure_size': (10.0, 7.0),
    'font_sizes': {
        'base': 9,
        'title': 9,
        'axes': 9,
        'ticks': 8,
        'legend': 8,
        'bar_values': 5.8,    # Values inside stacked bars need smaller text.
    },
    'font_family': 'serif',           # Used by shared SciencePlots style.
    'axes_linewidth': 0.8,
    'tick_width': 0.8,
    'tick_length': 3.0,
    'tick_direction': 'in',
    'bar_height': 0.76,

    # Shared axes, including exact endpoint ticks at 0 and 100.
    'x_limits': (0, 100),
    'x_major_step': 20,
    'x_tick_decimals': 0,
    'x_label': 'Share of consumption (%)',
    'show_top_ticks': False,      # Special choice for Figure 1 only.
    'show_right_ticks': False,    # Other figures can use both sides.
    'show_left_spine': False,
    'show_bottom_spine': True,
    'show_top_spine': False,
    'show_right_spine': False,
    'show_grid': False,
    'region_order': ['SSA', 'SA', 'EAP', 'ECA', 'LAC', 'NA'],
    'region_label_map': {
        'SSA': 'SSA', 'SA': 'SA', 'EAP': 'EAP',
        'ECA': 'ECA', 'LAC': 'LAC', 'NA': 'NA',
    },

    # Set bar_label_decimals to 0, 1, 2, 3, ... as needed.
    'show_bar_values': True,
    'bar_label_decimals': 0,
    'bar_label_show_percent_sign': False,
    'bar_label_min_width': 3.2,
    'bar_label_color_on_dark': 'white',
    'bar_label_color_on_light': '#1A1A1A',
    'bar_label_lightness_threshold': 0.52,

    # Original color palette is preserved, in the same stacking order.
    'categories': [
        ('Food and non-alcoholic beverages', 'Food', '#173042'),
        ('Alcohol and tobacco', 'Alcohol/tobacco', '#4D5961'),
        ('Clothing and footwear', 'Clothing', '#B3693E'),
        ('Furnishings and household equipment', 'Furnishings', '#D4A17A'),
        ('Transport', 'Transport', '#24767A'),
        ('Communication', 'Communication', '#88AEAB'),
        ('Restaurants and hotels', 'Restaurants', '#B8A464'),
        ('Other consumption (residual)', 'Other consumption', '#AAB3B8'),
    ],

    # Four panels in ONE figure. Every field can be customized by panel.
    # For any panel, None means inherit the global setting above.
    'panels': [
        {
            'year': 2011, 'publication': 'ICP 2017 publication',
            'title': '2011 (ICP 2017)',
            'title_align': 'left', 'title_pad': 7,
            'x_label': None, 'show_x_label': False,
            'y_label': '', 'show_y_label': True,
            'x_limits': None, 'x_major_step': None,
            'show_xtick_labels': True, 'show_ytick_labels': True,
            'show_bar_values': None, 'bar_label_decimals': None,
        },
        {
            'year': 2017, 'publication': 'ICP 2017 publication',
            'title': '2017 (ICP 2017)',
            'title_align': 'left', 'title_pad': 7,
            'x_label': None, 'show_x_label': False,
            'y_label': '', 'show_y_label': False,
            'x_limits': None, 'x_major_step': None,
            'show_xtick_labels': True, 'show_ytick_labels': True,
            'show_bar_values': None, 'bar_label_decimals': None,
        },
        {
            'year': 2017, 'publication': 'ICP 2021 publication',
            'title': '2017 (ICP 2021)',
            'title_align': 'left', 'title_pad': 7,
            'x_label': None, 'show_x_label': True,
            'y_label': '', 'show_y_label': True,
            'x_limits': None, 'x_major_step': None,
            'show_xtick_labels': True, 'show_ytick_labels': True,
            'show_bar_values': None, 'bar_label_decimals': None,
        },
        {
            'year': 2021, 'publication': 'ICP 2021 publication',
            'title': '2021 (ICP 2021)',
            'title_align': 'left', 'title_pad': 7,
            'x_label': None, 'show_x_label': True,
            'y_label': '', 'show_y_label': False,
            'x_limits': None, 'x_major_step': None,
            'show_xtick_labels': True, 'show_ytick_labels': True,
            'show_bar_values': None, 'bar_label_decimals': None,
        },
    ],

    # Panel positioning / gaps (fraction of complete figure).
    'layout': {
        'left': 0.09, 'right': 0.985,
        'bottom': 0.17, 'top': 0.95,
        'wspace': 0.115, 'hspace': 0.21,
    },

    # Legend placement: columns, spacing, font size, and location.
    'legend': {
        'show': True,
        'loc': 'lower center',
        'anchor': (0.53, 0.05),
        'ncol': 8,
        'frameon': True,
        'handlelength': 1.9,
        'handletextpad': 0.6,
        'columnspacing': 1.6,
        'labelspacing': 0.85,
        'borderaxespad': 0.0,
    },

    # Export settings.
    'export': {
        'formats': ('pdf', 'svg', 'jpg'),
        'jpg_dpi': 450,
        'jpg_quality': 95,
        'pad_inches': 0.08,
    },
}

def _is_light(hex_color, threshold):
    h = hex_color.lstrip('#')
    r, g, b = (int(h[i:i+2], 16) / 255 for i in (0, 2, 4))
    return (0.299 * r + 0.587 * g + 0.114 * b) > threshold


def _option(panel, key, config):
    value = panel.get(key)
    return config[key] if value is None else value


def make_figure(config):
    apply_science_style(
        font_sizes=config['font_sizes'],
        axes_linewidth=config['axes_linewidth'],
        tick_width=config['tick_width'],
        tick_length=config['tick_length'],
        tick_direction=config['tick_direction'],
    )

    # NA is the region code for North America. Prevent pandas converting it
    # to missing data while reading the spreadsheet-derived CSV.
    df = pd.read_csv(config['data_file'], keep_default_na=False)

    expected_categories = [x[0] for x in config['categories']]
    region_order = config['region_order']
    panels = config['panels']
    if len(panels) != 4:
        raise ValueError('Figure 1 must have exactly four panel configurations.')

    fig, axes = plt.subplots(2, 2, figsize=config['figure_size'],
                             sharex=False, sharey=False)

    for ax, panel in zip(axes.flat, panels):
        sub = df[(df['year'] == panel['year']) &
                 (df['publication'] == panel['publication'])]
        matrix = sub.pivot(index='region_code', columns='category',
                           values='mean_share_pct').reindex(
                               index=region_order, columns=expected_categories
                           )
        if matrix.isnull().any().any():
            raise ValueError(f'Missing expenditure values in panel {panel["title"]}')
        if not ((matrix.sum(axis=1) - 100).abs() < 0.0005).all():
            raise ValueError(f'Expenditure shares do not sum to 100 in {panel["title"]}')

        y_positions = list(range(len(region_order)))
        left = [0.0] * len(region_order)
        for category, legend_name, color in config['categories']:
            values = matrix[category].tolist()
            bars = ax.barh(y_positions, values, left=left,
                           height=config['bar_height'], facecolor=color,
                           edgecolor='none', linewidth=0,
                           label=legend_name)
            if _option(panel, 'show_bar_values', config):
                for rect, val in zip(bars, values):
                    if val < config['bar_label_min_width']:
                        continue
                    dec = _option(panel, 'bar_label_decimals', config)
                    label = f'{val:.{dec}f}'
                    if config['bar_label_show_percent_sign']:
                        label += '%'
                    is_light = _is_light(color, config['bar_label_lightness_threshold'])
                    ax.text(rect.get_x() + rect.get_width() / 2,
                            rect.get_y() + rect.get_height() / 2,
                            label, ha='center', va='center', clip_on=True,
                            fontsize=config['font_sizes']['bar_values'],
                            color=(config['bar_label_color_on_light'] if is_light
                                   else config['bar_label_color_on_dark']))
            left = [l + v for l, v in zip(left, values)]

        x_limits = _option(panel, 'x_limits', config)
        x_step = _option(panel, 'x_major_step', config)
        ax.set_xlim(*x_limits)
        ax.set_xticks(endpoint_ticks(x_limits, x_step))
        ax.xaxis.set_major_formatter(
            plt.matplotlib.ticker.FormatStrFormatter(
                f'%.{config["x_tick_decimals"]}f'
            )
        )
        ax.set_yticks(y_positions)
        ax.set_yticklabels([config['region_label_map'].get(r, r)
                            for r in region_order])
        # Exactly meet the first and final category positions, with no extra
        # vertical auto-padding. Leave half-height for each edge bar.
        ax.set_ylim(len(region_order) - 0.5, -0.5)

        ax.set_title(panel['title'], loc=panel['title_align'],
                     pad=panel['title_pad'])
        if panel['show_x_label']:
            ax.set_xlabel(panel['x_label'] or config['x_label'])
        if panel['show_y_label']:
            ax.set_ylabel(panel['y_label'])

        ax.tick_params(axis='both', which='major', direction=config['tick_direction'])
        ax.tick_params(axis='x', top=config['show_top_ticks'], bottom=True,
                       labelbottom=panel['show_xtick_labels'])
        ax.tick_params(axis='y', left=True, right=config['show_right_ticks'],
                       labelleft=panel['show_ytick_labels'], length=0)
        for spine in ('top', 'right', 'left', 'bottom'):
            ax.spines[spine].set_visible(config[f'show_{spine}_spine'])
        ax.grid(config['show_grid'])

    fig.subplots_adjust(**config['layout'])

    leg_cfg = config['legend']
    if leg_cfg['show']:
        patches = [mpatches.Patch(facecolor=c, edgecolor='none', label=l)
                   for _, l, c in config['categories']]
        fig.legend(handles=patches, loc=leg_cfg['loc'],
                   bbox_to_anchor=leg_cfg['anchor'], ncol=leg_cfg['ncol'],
                   frameon=leg_cfg['frameon'],
                   handlelength=leg_cfg['handlelength'],
                   handletextpad=leg_cfg['handletextpad'],
                   columnspacing=leg_cfg['columnspacing'],
                   labelspacing=leg_cfg['labelspacing'],
                   borderaxespad=leg_cfg['borderaxespad'])
    return fig


if __name__ == '__main__':
    fig = make_figure(CONFIG)
    outputs = export_figure(fig, CONFIG['output_name'], PLOTS_DIR,
                            **CONFIG['export'])
    plt.close(fig)
    for path in outputs:
        print('Saved', path)
