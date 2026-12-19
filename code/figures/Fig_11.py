from __future__ import annotations

"""Figure 11: Contribution feasibility under alternative consumption floors and income sources.

No bootstrapped confidence intervals or interpolation are introduced.
Dashed/solid/dotted identify the 90%/95%/100% consumption floors.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = Path(__file__).resolve().parent
SOURCE = BASE.parents[1] / 'output' / 'replication' / 'figure_data' / 'Fig_11_contribution_scenarios.csv'
PLOTS = BASE.parents[1] / 'output' / 'replication' / 'figures'
PLOTS.mkdir(parents=True, exist_ok=True)

CONFIG = {
    # Figure configuration
    'figure_size': (3.8, 3.0),
    'title': 'Contribution feasibility under income reductions',
    'title_loc': 'left',
    'title_fontsize': 9.0,
    'title_pad': 6.0,
    'x_label': 'Income reduction relative to observed annual mean (%)',
    'y_label': 'Country-year group acc. for 3% contribution (%)',
    'font_base_size': 9,
    'x_label_fontsize': 9,
    'y_label_fontsize': 9,
    'x_tick_labelsize': 8,
    'y_tick_labelsize': 8,
    'x_limits': (0, 25),
    'x_tick_step': 5,
    'y_limits': (0, 100),
    'y_tick_step': 20,
    'y_tick_decimals': 0,
    'axes_linewidth': 0.8,
    'tick_width': 0.8,
    'tick_length': 3.0,
    'tick_direction': 'in',
    'show_left_spine': True,
    'show_bottom_spine': True,
    'show_top_spine': True,
    'show_right_spine': True,
    'show_top_ticks': True,
    'show_right_ticks': True,

    # Data series: one color per income source, three original floors per source
    'income_groups': {
        'Wage and salary': {'color': '#000000', 'label': 'Wage and salary'},
        'Self-employment': {'color': '#3D7BE0', 'label': 'Self-employment'},
    },
    'consumption_floors': {
        90: {'linestyle': '--', 'label': '90% floor'},
        95: {'linestyle': '-', 'label': '95% floor'},
        100: {'linestyle': ':', 'label': '100% floor'},
    },
    'line_width': 1.0,
    'show_markers': True,   # False removes markers, retaining the original 6 lines
    'marker': 'o',
    'markersize': 3.2,
    'markeredgewidth': 0.4,

    # No grid lines by default
    'show_vertical_grid': False,
    'show_horizontal_grid': False,
    'grid_color': '#B7B7B7',
    'grid_linewidth': 0.7,
    'grid_alpha': 0.55,
    'grid_linestyle': (0, (10, 5)),

    # Boxed two-series legend
    'show_legend': True,
    'legend_loc': 'upper right',
    'legend_bbox_to_anchor': None,
    'legend_ncol': 1,
    'legend_frameon': True,
    'legend_fontsize': 7.8,
    'legend_handlelength': 2.0,
    'legend_labelspacing': 0.3,
    'legend_borderpad': 0.35,
    'legend_borderaxespad': 0.3,
    'legend_frame_linewidth': 0.6,
    'legend_fancybox': False,

    # Optional line-style key (otherwise specify floor styles in LaTeX caption)
    'show_floor_legend': False,
    'floor_legend_loc': 'lower left',
    'floor_legend_fontsize': 7.0,

    'export_formats': ('pdf','jpg','svg'),
    'jpg_dpi': 450,
    'jpg_quality': 95,
    'pad_inches': 0.08,
    'tight_layout_pad': 0.8,
}


def configure_style(cfg):
    try:
        import scienceplots  # noqa: F401
        plt.style.use(['science', 'no-latex'])
    except ImportError:
        plt.style.use('default')
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['STIXGeneral','Times New Roman','DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': cfg['font_base_size'],
        'axes.labelsize': cfg['x_label_fontsize'],
        'axes.titlesize': cfg['title_fontsize'],
        'xtick.labelsize': cfg['x_tick_labelsize'],
        'ytick.labelsize': cfg['y_tick_labelsize'],
        'legend.fontsize': cfg['legend_fontsize'],
        'axes.linewidth': cfg['axes_linewidth'],
        'axes.edgecolor': 'black',
        'axes.labelcolor': 'black',
        'xtick.color': 'black', 'ytick.color':'black',
        'xtick.direction': cfg['tick_direction'],
        'ytick.direction': cfg['tick_direction'],
        'xtick.major.width': cfg['tick_width'],
        'ytick.major.width': cfg['tick_width'],
        'xtick.major.size': cfg['tick_length'],
        'ytick.major.size': cfg['tick_length'],
        'axes.grid': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    })


def make_ticks(limits, step):
    low, high = limits
    ticks = np.arange(low, high + step * 0.1, step)
    if not np.isclose(ticks[-1], high):
        raise ValueError('Axis limits must end on a tick; edit limits or step.')
    return ticks


def create_figure():
    configure_style(CONFIG)
    df = pd.read_csv(SOURCE)
    required = {'income_group','consumption_floor_pct','income_reduction_pct','feasibility_pct'}
    if not required.issubset(df):
        raise ValueError('Data are missing expected columns: ' + str(required - set(df)))

    fig, ax = plt.subplots(figsize=CONFIG['figure_size'])
    x_ticks = make_ticks(CONFIG['x_limits'], CONFIG['x_tick_step'])
    y_ticks = make_ticks(CONFIG['y_limits'], CONFIG['y_tick_step'])
    if CONFIG['show_vertical_grid']:
        for value in x_ticks[1:-1]:
            ax.axvline(value, lw=CONFIG['grid_linewidth'], ls=CONFIG['grid_linestyle'],
                       color=CONFIG['grid_color'], alpha=CONFIG['grid_alpha'], zorder=0)
    if CONFIG['show_horizontal_grid']:
        for value in y_ticks[1:-1]:
            ax.axhline(value, lw=CONFIG['grid_linewidth'], ls=CONFIG['grid_linestyle'],
                       color=CONFIG['grid_color'], alpha=CONFIG['grid_alpha'], zorder=0)

    for group, style in CONFIG['income_groups'].items():
        for floor, floor_style in CONFIG['consumption_floors'].items():
            sub = df[(df['income_group']==group) &
                     np.isclose(df['consumption_floor_pct'], floor)].sort_values('income_reduction_pct')
            if len(sub) != 3:
                raise ValueError(f'Expected 3 scenario points for {group} / floor {floor}, got {len(sub)}')
            ax.plot(sub['income_reduction_pct'], sub['feasibility_pct'],
                    color=style['color'], ls=floor_style['linestyle'],
                    lw=CONFIG['line_width'],
                    marker=CONFIG['marker'] if CONFIG['show_markers'] else None,
                    ms=CONFIG['markersize'], markerfacecolor=style['color'],
                    markeredgecolor=style['color'],
                    markeredgewidth=CONFIG['markeredgewidth'], zorder=3)

    ax.set_xlim(*CONFIG['x_limits'])
    ax.set_ylim(*CONFIG['y_limits'])
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f'{t:.{CONFIG["y_tick_decimals"]}f}' for t in y_ticks])
    ax.set_xlabel(CONFIG['x_label'], fontsize=CONFIG['x_label_fontsize'])
    ax.set_ylabel(CONFIG['y_label'], fontsize=CONFIG['y_label_fontsize'])
    ax.set_title(CONFIG['title'], loc=CONFIG['title_loc'],
                 fontsize=CONFIG['title_fontsize'], pad=CONFIG['title_pad'])
    for side in ('left','bottom','right','top'):
        ax.spines[side].set_visible(CONFIG[f'show_{side}_spine'])
    ax.tick_params(axis='both', which='major', direction=CONFIG['tick_direction'],
                   length=CONFIG['tick_length'], width=CONFIG['tick_width'],
                   top=CONFIG['show_top_ticks'], right=CONFIG['show_right_ticks'])

    if CONFIG['show_legend']:
        group_handles = [Line2D([],[],color=style['color'],ls='-',lw=CONFIG['line_width'],
                                marker=CONFIG['marker'] if CONFIG['show_markers'] else None,
                                markersize=CONFIG['markersize'], label=style['label'])
                         for style in CONFIG['income_groups'].values()]
        leg = ax.legend(handles=group_handles, loc=CONFIG['legend_loc'],
                        bbox_to_anchor=CONFIG['legend_bbox_to_anchor'], ncol=CONFIG['legend_ncol'],
                        frameon=CONFIG['legend_frameon'], fancybox=CONFIG['legend_fancybox'],
                        fontsize=CONFIG['legend_fontsize'], handlelength=CONFIG['legend_handlelength'],
                        labelspacing=CONFIG['legend_labelspacing'], borderpad=CONFIG['legend_borderpad'],
                        borderaxespad=CONFIG['legend_borderaxespad'], facecolor='white', edgecolor='black')
        leg.get_frame().set_linewidth(CONFIG['legend_frame_linewidth'])
        if CONFIG['show_floor_legend']:
            ax.add_artist(leg)
    if CONFIG['show_floor_legend']:
        floor_handles = [Line2D([],[],color='black',ls=s['linestyle'],lw=CONFIG['line_width'],label=s['label'])
                         for s in CONFIG['consumption_floors'].values()]
        second = ax.legend(handles=floor_handles, loc=CONFIG['floor_legend_loc'],
                           fontsize=CONFIG['floor_legend_fontsize'], frameon=True, fancybox=False,
                           facecolor='white',edgecolor='black')
        second.get_frame().set_linewidth(CONFIG['legend_frame_linewidth'])

    fig.tight_layout(pad=CONFIG['tight_layout_pad'])
    for ext in CONFIG['export_formats']:
        kwargs={'format':ext,'bbox_inches':'tight','pad_inches':CONFIG['pad_inches']}
        if ext=='jpg':
            kwargs.update({'dpi':CONFIG['jpg_dpi'],
                           'pil_kwargs':{'quality':CONFIG['jpg_quality'], 'subsampling':0}})
        fig.savefig(PLOTS/f'Fig_11.{ext}',**kwargs)
    plt.close(fig)


if __name__=='__main__':
    create_figure()
