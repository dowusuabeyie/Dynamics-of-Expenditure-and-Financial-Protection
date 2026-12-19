from __future__ import annotations

"""Figure 7: Financial account ownership and saving across five Global Findex waves."""

from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR.parents[1] / 'output' / 'replication' / 'figure_data'
PLOTS_DIR = ROOT_DIR.parents[1] / 'output' / 'replication' / 'figures'
SOURCE_CSV = DATA_DIR / 'Fig_7_balanced_country_summary.csv'

# ALL FIGURE SETTINGS: adjust independently as needed

CONFIG = {
    'output_stem': 'Fig_7',

    # Size, title and axes
    'figure_size': (3.5, 2.5),
    'title': 'Financial access and formal saving',
    'title_loc': 'left',
    'title_fontsize': 9.0,
    'title_pad': 6.0,
    'x_label': 'Survey year',
    'y_label': 'Adults $15^+$ (%)',
    'x_label_fontsize': 9,
    'y_label_fontsize': 9,

    # A categorical, equally spaced x-axis: survey years are the labels
    'survey_years': [2011, 2014, 2017, 2021, 2024],
    'x_limits': (-0.55, 4.55),
    # Ensure the y-axis reaches exactly the first and last tick
    'y_limits': (0.0, 60.0),
    'y_step': 10.0,
    'y_tick_decimals': 0,
    'x_tick_labelsize': 8,
    'y_tick_labelsize': 8,

    # Lines: black and the established #3D7BE0 blue
    'series': {
        'bank_account': {
            'label': 'Bank account ownership',
            'color': '#000000',
            'linewidth': 1.0,
            'linestyle': '-',
            'marker': 'o',
            'markersize': 4.5,
            'markeredgewidth': 0.5,
        },
        'bank_saving': {
            'label': 'Saved at a bank',
            'color': '#3D7BE0',
            'linewidth': 1.0,
            'linestyle': '-',
            'marker': 'o',
            'markersize': 4.5,
            'markeredgewidth': 0.5,
        },
    },

    # Reference lines
    'show_vertical_grid': True,
    'vertical_grid_offset': 0.20,
    'show_horizontal_grid': True,
    'horizontal_grid_include_endpoints': False,
    'grid_color': '#B7B7B7',
    'grid_alpha': 0.55,
    'grid_linewidth': 0.7,
    'grid_linestyle': (0, (10, 5)),

    # Serif font / SciencePlots / axes
    'use_scienceplots': True,
    'font_family': 'serif',
    'font_serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'],
    'font_base_size': 9,
    'axes_linewidth': 0.8,
    'tick_width': 0.8,
    'tick_length': 3,
    'tick_direction': 'in',
    'show_top_spine': True,
    'show_right_spine': True,
    'show_bottom_spine': True,
    'show_left_spine': True,
    'show_top_ticks': True,
    'show_right_ticks': True,

    # Legend
    'show_legend': True,
    'legend_loc': 'upper left',
    'legend_bbox_to_anchor': None,  # e.g. (0.02, 0.98) to reposition
    'legend_ncol': 1,
    'legend_frameon': True,
    'legend_fontsize': 7.8,
    'legend_handlelength': 1.0,
    'legend_handletextpad': 0.5,
    'legend_labelspacing': 0.3,
    'legend_columnspacing': 1.0,
    'legend_borderaxespad': 0.3,
    'legend_borderpad': 0.4,
    'legend_fancybox': False,
    'legend_frame_linewidth': 0.6,

    # Spacing and exports
    'tight_layout_pad': 0.8,
    'export_formats': ('pdf', 'svg', 'jpg'),
    'jpg_dpi': 450,
    'jpg_quality': 95,
    'pad_inches': 0.08,
}


def apply_science_style(cfg):
    if cfg['use_scienceplots']:
        try:
            import scienceplots  # noqa: F401
            plt.style.use(['science', 'no-latex'])
        except ImportError:
            plt.style.use('default')
    else:
        plt.style.use('default')

    plt.rcParams.update({
        'font.family': cfg['font_family'],
        'font.serif': cfg['font_serif'],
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
        'xtick.color': 'black',
        'ytick.color': 'black',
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


def make_ticks(bounds, step):
    lo, hi = map(float, bounds)
    n = int(round((hi - lo) / step))
    if n < 1 or not np.isclose(lo + n * step, hi, atol=1e-10):
        raise ValueError(f'Axis endpoints {bounds} must be multiples of step {step}.')
    return np.linspace(lo, hi, n + 1)


def add_horizontal_reference_lines(ax, cfg):
    if not cfg['show_horizontal_grid']:
        return
    ticks = make_ticks(cfg['y_limits'], cfg['y_step'])
    if not cfg['horizontal_grid_include_endpoints']:
        ticks = ticks[1:-1]
    for y in ticks:
        ax.axhline(y, color=cfg['grid_color'], lw=cfg['grid_linewidth'],
                   ls=cfg['grid_linestyle'], alpha=cfg['grid_alpha'], zorder=0)


def add_vertical_reference_lines(ax, x, cfg):
    if not cfg['show_vertical_grid']:
        return
    for center in x:
        for guide_x in (center - cfg['vertical_grid_offset'], center + cfg['vertical_grid_offset']):
            ax.axvline(guide_x, color=cfg['grid_color'], lw=cfg['grid_linewidth'],
                       ls=cfg['grid_linestyle'], alpha=cfg['grid_alpha'], zorder=0)


def make_figure(cfg):
    if not SOURCE_CSV.exists():
        raise FileNotFoundError(f'Missing Figure 7 data: {SOURCE_CSV}')
    df = pd.read_csv(SOURCE_CSV)
    df = df.set_index('year').reindex(cfg['survey_years'])
    if df[['bank_account', 'bank_saving']].isna().any().any():
        raise ValueError('Some requested survey years or series values are missing.')

    apply_science_style(cfg)
    fig, ax = plt.subplots(figsize=cfg['figure_size'])
    x = np.arange(len(cfg['survey_years']), dtype=float)

    add_horizontal_reference_lines(ax, cfg)
    add_vertical_reference_lines(ax, x, cfg)

    handles = []
    for col, settings in cfg['series'].items():
        if col not in df.columns:
            raise KeyError(f'Missing data column: {col}')
        values_pct = df[col].to_numpy(dtype=float) * 100
        ax.plot(x, values_pct,
                color=settings['color'], ls=settings['linestyle'],
                lw=settings['linewidth'], marker=settings['marker'],
                markersize=settings['markersize'], markerfacecolor=settings['color'],
                markeredgecolor=settings['color'], markeredgewidth=settings['markeredgewidth'],
                zorder=3)
        handles.append(Line2D([], [], color=settings['color'], ls=settings['linestyle'],
                              lw=settings['linewidth'], marker=settings['marker'],
                              markersize=settings['markersize'], markerfacecolor=settings['color'],
                              markeredgecolor=settings['color'], label=settings['label']))

    ax.set_title(cfg['title'], loc=cfg['title_loc'], pad=cfg['title_pad'],
                 fontsize=cfg['title_fontsize'])
    ax.set_xlabel(cfg['x_label'], fontsize=cfg['x_label_fontsize'])
    ax.set_ylabel(cfg['y_label'], fontsize=cfg['y_label_fontsize'])
    ax.set_xlim(*cfg['x_limits'])
    ax.set_ylim(*cfg['y_limits'])
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in cfg['survey_years']])
    ax.yaxis.set_major_locator(FixedLocator(make_ticks(cfg['y_limits'], cfg['y_step'])))
    ax.yaxis.set_major_formatter(FormatStrFormatter(f"%.{cfg['y_tick_decimals']}f"))
    ax.minorticks_off()

    for side in ['top', 'right', 'bottom', 'left']:
        ax.spines[side].set_visible(cfg[f'show_{side}_spine'])
    ax.tick_params(axis='both', which='major', direction=cfg['tick_direction'],
                   top=cfg['show_top_ticks'], right=cfg['show_right_ticks'])
    ax.grid(False)

    if cfg['show_legend']:
        opts = dict(handles=handles, loc=cfg['legend_loc'], ncol=cfg['legend_ncol'],
                    frameon=cfg['legend_frameon'], fontsize=cfg['legend_fontsize'],
                    handlelength=cfg['legend_handlelength'],
                    handletextpad=cfg['legend_handletextpad'],
                    labelspacing=cfg['legend_labelspacing'],
                    columnspacing=cfg['legend_columnspacing'],
                    borderaxespad=cfg['legend_borderaxespad'],
                    borderpad=cfg['legend_borderpad'], fancybox=cfg['legend_fancybox'])
        if cfg['legend_bbox_to_anchor'] is not None:
            opts['bbox_to_anchor'] = cfg['legend_bbox_to_anchor']
        lg = ax.legend(**opts)
        if cfg['legend_frameon']:
            lg.get_frame().set_linewidth(cfg['legend_frame_linewidth'])

    fig.tight_layout(pad=cfg['tight_layout_pad'])
    return fig


def export_figure(fig, cfg):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for ext in cfg['export_formats']:
        out = PLOTS_DIR / f"{cfg['output_stem']}.{ext}"
        if ext == 'jpg':
            fig.savefig(out, format='jpg', dpi=cfg['jpg_dpi'], bbox_inches='tight',
                        pad_inches=cfg['pad_inches'],
                        pil_kwargs={'quality': cfg['jpg_quality'], 'subsampling': 0})
        else:
            fig.savefig(out, format=ext, bbox_inches='tight', pad_inches=cfg['pad_inches'])
        print(f'Saved {out}')


if __name__ == '__main__':
    fig = make_figure(CONFIG)
    export_figure(fig, CONFIG)
    plt.close(fig)
