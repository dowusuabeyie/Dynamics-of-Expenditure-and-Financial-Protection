from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.patches import Rectangle

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parents[1] / 'output' / 'replication' / 'figure_data'
PLOTS_DIR = BASE_DIR.parents[1] / 'output' / 'replication' / 'figures'
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

CONFIG = {
    'data_file': DATA_DIR / 'Fig_3_shannon_decomposition_annual_changes.csv',
    'output_stem': 'Fig_3',

    'figure_size': (6.0, 4.9),
    'layout': {'left': 0.085, 'right': 0.985, 'top': 0.84, 'bottom': 0.23, 'wspace': 0.16},
    'sharey': True,
    'panel_titles': ['2011–2017', '2017–2021'],
    'panel_title_alignment': 'center',
    'panel_title_fontsize': 13.5,

    'font_sizes': {'base': 9, 'title': 12, 'axes': 9, 'ticks': 8, 'legend': 8},
    'axes_linewidth': 0.8,
    'tick_width': 0.8,
    'tick_length': 3.0,
    'tick_direction': 'in',

    'periods': ['2011–2017', '2017–2021'],
    'regions': ['SSA', 'SA', 'EAP', 'ECA', 'LAC', 'NA'],
    'region_label_map': {'SSA': 'SSA', 'SA': 'SA', 'EAP': 'EAP', 'ECA': 'ECA', 'LAC': 'LAC', 'NA': 'NA'},
    'multiply_x_by_100': True,
    'component_settings': {
        'Food/non-food balance': {'label': 'Food/non-food balance', 'color': '#3D7BE0', 'bar_height': 0.25, 'offset': -0.16},
        'Non-food expenditure': {'label': 'Non-food expenditure diversity', 'color': 'black', 'bar_height': 0.25, 'offset': 0.16},
    },

    'panel_axis_settings': {
        '2011–2017': {
            'x_limits': (-1.0, 1.0),
            'x_major_step': 0.5,
            'x_tick_decimals': 1,
            'x_label': r'Annual change $\times 100$',
        },
        '2017–2021': {
            'x_limits': (-3.0, 1.0),
            'x_major_step': 1.0,
            'x_tick_decimals': 1,
            'x_label': r'Annual change $\times 100$',
        },
    },
    'y_label': '',
    'show_panel_xlabels': True,
    'show_panel_ylabels': True,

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
    'horizontal_reference_offset': 0.32,

    'show_facet_strip': True,
    'facet_strip_height': 0.17,
    'facet_strip_facecolor': '#E6E6E6',
    'facet_strip_edgecolor': '#222222',
    'facet_strip_linewidth': 0.9,

    'show_top_spine': True,
    'show_right_spine': True,
    'show_left_spine': True,
    'show_bottom_spine': True,
    'show_top_ticks': False,
    'show_right_ticks': False,

    'show_legend': True,
    'legend_fontsize': 10,
    'legend_loc': 'lower center',
    'legend_bbox_to_anchor': (0.55, 0.08),
    'legend_ncol': 2,
    'legend_frameon': False,
    'legend_handlelength': 2.3,
    'legend_handletextpad': 0.55,
    'legend_columnspacing': 1.8,
    'legend_labelspacing': 0.6,
    'legend_borderaxespad': 0.0,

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
    rect = Rectangle((0, 1.0), 1.0, cfg['facet_strip_height'], transform=ax.transAxes, clip_on=False,
                     facecolor=cfg['facet_strip_facecolor'], edgecolor=cfg['facet_strip_edgecolor'],
                     linewidth=cfg['facet_strip_linewidth'])
    ax.add_patch(rect)
    x = 0.03 if cfg['panel_title_alignment'] == 'left' else 0.5
    ha = 'left' if cfg['panel_title_alignment'] == 'left' else 'center'
    ax.text(x, 1.0 + cfg['facet_strip_height']/2, text, transform=ax.transAxes, ha=ha, va='center',
            fontsize=cfg['panel_title_fontsize'])


def format_xtick_labels(ax, cfg):
    ax.set_xticklabels([f"{val:.{cfg['x_tick_decimals']}f}" for val in ax.get_xticks()])


def prepare_positions(cfg):
    base = np.arange(len(cfg['regions']), 0, -1)
    comp_positions = {name: base + spec['offset'] for name, spec in cfg['component_settings'].items()}
    return base, comp_positions


def add_reference_lines(ax, cfg, base_positions, axis_cfg):
    if cfg['show_vertical_reference_lines']:
        for xv in endpoint_ticks(axis_cfg['x_limits'], axis_cfg['x_major_step']):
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


def draw_period_panel(ax, df, period, cfg, base_positions, comp_positions):
    axis_cfg = cfg['panel_axis_settings'][period]
    sub = df[(df['period'] == period) & (df['component'].isin(cfg['component_settings']))].copy()
    if cfg['multiply_x_by_100']:
        sub['annual_change'] = 100.0 * sub['annual_change']
    add_reference_lines(ax, cfg, base_positions, axis_cfg)
    for comp, spec in cfg['component_settings'].items():
        ss = sub[sub['component'] == comp].set_index('region_code').reindex(cfg['regions']).reset_index()
        x = ss['annual_change'].to_numpy()
        y = comp_positions[comp]
        # Paired horizontal bars retain the decomposition's original bar encoding.
        # Positive values extend right of zero; negative values extend left.
        ax.barh(y, x, height=spec['bar_height'], left=0.0,
                color=spec['color'], edgecolor='none', linewidth=0, zorder=3)
    ax.set_xlim(*axis_cfg['x_limits'])
    ax.set_xticks(endpoint_ticks(axis_cfg['x_limits'], axis_cfg['x_major_step']))
    ax.set_xticklabels([f"{val:.{axis_cfg['x_tick_decimals']}f}" for val in ax.get_xticks()])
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
    apply_science_style(CONFIG)
    df = pd.read_csv(CONFIG['data_file'], keep_default_na=False)
    base_positions, comp_positions = prepare_positions(CONFIG)
    fig, axes = plt.subplots(1, 2, figsize=CONFIG['figure_size'], sharey=CONFIG['sharey'])
    for i, (ax, period, title) in enumerate(zip(axes, CONFIG['periods'], CONFIG['panel_titles'])):
        draw_period_panel(ax, df, period, CONFIG, base_positions, comp_positions)
        add_facet_strip(ax, title, CONFIG)
        if CONFIG['show_panel_xlabels']:
            ax.set_xlabel(CONFIG['panel_axis_settings'][period]['x_label'])
        if CONFIG['show_panel_ylabels'] and i == 0:
            ax.set_ylabel(CONFIG['y_label'])
    fig.subplots_adjust(**CONFIG['layout'])
    if CONFIG['show_legend']:
        handles = [Patch(facecolor=spec['color'], edgecolor='none', label=spec['label'])
                   for spec in CONFIG['component_settings'].values()]
        fig.legend(handles=handles, loc=CONFIG['legend_loc'], bbox_to_anchor=CONFIG['legend_bbox_to_anchor'],
                   ncol=CONFIG['legend_ncol'], frameon=CONFIG['legend_frameon'],
                   handlelength=CONFIG['legend_handlelength'], handletextpad=CONFIG['legend_handletextpad'],
                   columnspacing=CONFIG['legend_columnspacing'], labelspacing=CONFIG['legend_labelspacing'],
                   borderaxespad=CONFIG['legend_borderaxespad'], prop={'size': CONFIG['legend_fontsize']})
    export_figure(fig, CONFIG['output_stem'], PLOTS_DIR, formats=CONFIG['export_formats'],
                  jpg_dpi=CONFIG['jpg_dpi'], pad_inches=CONFIG['pad_inches'], jpg_quality=CONFIG['jpg_quality'])
    plt.close(fig)


if __name__ == '__main__':
    main()
