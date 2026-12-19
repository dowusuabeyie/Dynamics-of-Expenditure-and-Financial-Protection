"""Shared plotting defaults and export utilities."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Reproducible export on Windows and headless machines.
import matplotlib.pyplot as plt

DEFAULT_FORMATS = ('pdf', 'svg', 'jpg')
JPG_DPI = 450
PAD_INCHES = 0.08


def apply_science_style(font_sizes=None, axes_linewidth=0.8, tick_width=0.8,
                        tick_length=3, tick_direction='in'):
    """Load SciencePlots and then apply the author's font/tick preferences.

    SciencePlots is a declared dependency in requirements.txt. A clearly
    labeled fallback allows an already packaged figure to render in limited
    environments, but local reproduction should install requirements first.
    """
    try:
        import scienceplots  # noqa: F401 -- registers matplotlib styles.
    except ImportError:
        warnings.warn(
            "SciencePlots is missing. Install with 'python -m pip install -r "
            "requirements.txt'. Rendering with matching manual style for now.",
            RuntimeWarning,
            stacklevel=2,
        )
        plt.style.use('default')
    else:
        plt.style.use(['science', 'no-latex'])

    fs = {'base': 9, 'title': 9, 'axes': 9, 'ticks': 8, 'legend': 8}
    fs.update(font_sizes or {})
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': fs['base'],
        'axes.labelsize': fs['axes'],
        'axes.titlesize': fs['title'],
        'legend.fontsize': fs['legend'],
        'xtick.labelsize': fs['ticks'],
        'ytick.labelsize': fs['ticks'],
        'axes.linewidth': axes_linewidth,
        'axes.edgecolor': 'black',
        'axes.labelcolor': 'black',
        'xtick.color': 'black',
        'ytick.color': 'black',
        'xtick.direction': tick_direction,
        'ytick.direction': tick_direction,
        'xtick.major.size': tick_length,
        'ytick.major.size': tick_length,
        'xtick.major.width': tick_width,
        'ytick.major.width': tick_width,
        'xtick.minor.visible': False,
        'ytick.minor.visible': False,
        'axes.grid': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
    })


def endpoint_ticks(limits, step):
    """Tick values that include both chosen limits exactly, including both endpoints."""
    lo, hi = map(float, limits)
    if not hi > lo or not step > 0:
        raise ValueError('Expected ordered limits and a strictly positive step.')
    n = int(round((hi - lo) / step))
    if n < 1 or not np.isclose(hi - lo, n * step, atol=1e-9, rtol=1e-9):
        raise ValueError('The axis span must be a multiple of the major tick step.')
    return np.linspace(lo, hi, n + 1)


def export_figure(fig, stem, folder, formats=DEFAULT_FORMATS,
                  jpg_dpi=JPG_DPI, pad_inches=PAD_INCHES,
                  jpg_quality=95):
    """Export the same plot as editable vector PDF/SVG and high-res JPG."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in formats:
        dest = folder / f'{stem}.{ext}'
        kwargs = {'format': ext, 'bbox_inches': 'tight', 'pad_inches': pad_inches}
        if ext in ('jpg', 'jpeg'):
            kwargs.update({
                'dpi': jpg_dpi,
                'pil_kwargs': {'quality': jpg_quality, 'subsampling': 0},
            })
        fig.savefig(dest, **kwargs)
        paths.append(dest)
    return paths
