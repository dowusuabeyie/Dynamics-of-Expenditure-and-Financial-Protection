from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parents[1] / 'output' / 'replication' / 'figure_data'
PLOTS_DIR = BASE_DIR.parents[1] / 'output' / 'replication' / 'figures'
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

CONFIG = {

    # Files

    'data_file': DATA_DIR / 'Fig_8_pathway_transition_matrix.csv',
    'output_stem': 'Fig_8',

    # Figure layout

    'figure_size': (6.0, 4.5),
    'layout': {
        'left': 0.17,
        'right': 0.96,
        'top': 0.82,
        'bottom': 0.22,
    },

    # Global style

    'font_sizes': {'base': 9, 'title': 10, 'axes': 10, 'ticks': 8, 'cell': 10},
    'axes_linewidth': 0.8,
    'tick_width': 0.8,
    'tick_length': 3.0,
    'tick_direction': 'out',

    # Facet-strip title

    'panel_title': 'Transitions between expenditure-saving pathways',
    'panel_title_alignment': 'center',
    'panel_title_fontsize': 9.5,
    'show_facet_strip': True,
    'facet_strip_height': 0.17,
    'facet_strip_facecolor': '#E6E6E6',
    'facet_strip_edgecolor': '#222222',
    'facet_strip_linewidth': 0.9,

    # Matrix labels and palette

    'x_categories': ['A', 'B', 'C', 'D'],
    'y_categories': ['A', 'B', 'C', 'D'],
    'xlabel': '2017–2021 Pathway',
    'ylabel': '2011–2017 Pathway',
    'matrix_cmap_colors': ['#F2F2F2', '#D9D9D9', '#BBBBBB', '#7A7A7A', '#1F1F1F', '#000000'],
    'matrix_vmin': 0,
    'matrix_vmax': 20,
    'show_cell_borders': False,
    'cell_border_color': '#FFFFFF',
    'cell_border_linewidth': 0.8,

    # Cell annotation

    'annotate_cells': True,
    'cell_text_fontsize': 10,
    'cell_text_weight': 'bold',
    'light_text_color': '#203447',
    'dark_text_color': 'white',
    'dark_text_threshold': 12,

    # Axes and ticks

    'show_top_spine': False,
    'show_right_spine': True,
    'show_left_spine': True,
    'show_bottom_spine': True,
    'show_top_ticks': False,
    'show_right_ticks': False,
    'x_tick_rotation': 0,
    'y_tick_rotation': 0,

    # Elbow arrow beneath matrix
    # Coordinates are in figure fraction units.
    # Move these to reposition the arrow freely.

    'show_transition_arrow': True,
    'arrow_color': 'black',
    'arrow_linewidth': 1.0,
    'arrow_head_mutation_scale': 8,
    'arrow_vertical_x': 0.29,
    'arrow_vertical_y0': 0.15,
    'arrow_vertical_y1': 0.25,
    'arrow_horizontal_x0': 0.29,
    'arrow_horizontal_x1': 0.36,
    'arrow_horizontal_y': 0.15,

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


def add_elbow_arrow(fig, cfg):
    if not cfg['show_transition_arrow']:
        return
    # vertical segment
    fig.add_artist(Line2D([cfg['arrow_vertical_x'], cfg['arrow_vertical_x']],
                          [cfg['arrow_vertical_y0'], cfg['arrow_vertical_y1']],
                          transform=fig.transFigure, color=cfg['arrow_color'],
                          linewidth=cfg['arrow_linewidth'], solid_capstyle='butt'))
    # horizontal arrow segment
    arrow = FancyArrowPatch((cfg['arrow_horizontal_x0'], cfg['arrow_horizontal_y']),
                            (cfg['arrow_horizontal_x1'], cfg['arrow_horizontal_y']),
                            transform=fig.transFigure, clip_on=False,
                            arrowstyle='-|>', mutation_scale=cfg['arrow_head_mutation_scale'],
                            linewidth=cfg['arrow_linewidth'], color=cfg['arrow_color'],
                            shrinkA=0, shrinkB=0, joinstyle='miter', capstyle='butt')
    fig.add_artist(arrow)


def main():
    apply_science_style(CONFIG)

    df = pd.read_csv(CONFIG['data_file'])
    df = df.set_index('row_state').reindex(CONFIG['y_categories'])
    matrix = df[CONFIG['x_categories']].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=CONFIG['figure_size'])
    cmap = LinearSegmentedColormap.from_list('fig8_greys', CONFIG['matrix_cmap_colors'])
    im = ax.imshow(matrix, cmap=cmap, vmin=CONFIG['matrix_vmin'], vmax=CONFIG['matrix_vmax'],
                   aspect='equal', interpolation='nearest', origin='upper')

    # optional cell borders
    if CONFIG['show_cell_borders']:
        for x in np.arange(-0.5, matrix.shape[1], 1):
            ax.axvline(x, color=CONFIG['cell_border_color'], linewidth=CONFIG['cell_border_linewidth'], zorder=3)
        for y in np.arange(-0.5, matrix.shape[0], 1):
            ax.axhline(y, color=CONFIG['cell_border_color'], linewidth=CONFIG['cell_border_linewidth'], zorder=3)

    if CONFIG['annotate_cells']:
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                val = matrix[i, j]
                txt_color = CONFIG['dark_text_color'] if val >= CONFIG['dark_text_threshold'] else CONFIG['light_text_color']
                ax.text(j, i, f'{int(val)}', ha='center', va='center', color=txt_color,
                        fontsize=CONFIG['cell_text_fontsize'], fontweight=CONFIG['cell_text_weight'])

    ax.set_xticks(np.arange(len(CONFIG['x_categories'])))
    ax.set_yticks(np.arange(len(CONFIG['y_categories'])))
    ax.set_xticklabels(CONFIG['x_categories'], rotation=CONFIG['x_tick_rotation'])
    ax.set_yticklabels(CONFIG['y_categories'], rotation=CONFIG['y_tick_rotation'])
    ax.set_xlabel(CONFIG['xlabel'])
    ax.set_ylabel(CONFIG['ylabel'])

    # Limits so full cells show exactly
    ax.set_xlim(-0.5, len(CONFIG['x_categories']) - 0.5)
    ax.set_ylim(len(CONFIG['y_categories']) - 0.5, -0.5)

    ax.spines['top'].set_visible(CONFIG['show_top_spine'])
    ax.spines['right'].set_visible(CONFIG['show_right_spine'])
    ax.spines['left'].set_visible(CONFIG['show_left_spine'])
    ax.spines['bottom'].set_visible(CONFIG['show_bottom_spine'])
    ax.tick_params(axis='x', top=CONFIG['show_top_ticks'], bottom=True)
    ax.tick_params(axis='y', right=CONFIG['show_right_ticks'], left=True)

    add_facet_strip(ax, CONFIG['panel_title'], CONFIG)
    fig.subplots_adjust(**CONFIG['layout'])
    add_elbow_arrow(fig, CONFIG)

    export_figure(fig, CONFIG['output_stem'], PLOTS_DIR,
                  formats=CONFIG['export_formats'], jpg_dpi=CONFIG['jpg_dpi'],
                  pad_inches=CONFIG['pad_inches'], jpg_quality=CONFIG['jpg_quality'])
    plt.close(fig)


if __name__ == '__main__':
    main()
