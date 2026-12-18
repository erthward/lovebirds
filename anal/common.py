"""
Shared parameters, builders, and helpers for the lovebirds manuscript analyses
(A1 validation, A2 environmental change, A3 standard-analysis gallery).

Every analysis script imports from here, so that all analyses share one
landscape design, one seed convention, one results-macro format, and one
figure style.
"""
import os
import shutil
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from nlmpy import nlmpy

from lovebirds.main import fEnv, _rescale_arr


##########
# PATHS #
##########
# NOTE: all paths are derived from this file's location (never hard-coded), so
#       the scripts run unchanged on laptop or cluster
REPO_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_DIR / 'pub' / 'figs'
RES_DIR = REPO_DIR / 'pub' / 'results'
CACHE_DIR = REPO_DIR / 'anal' / 'cache'
# NOTE: every saved figure is also copied here, so I can keep one
#       auto-reloading viewer open on it (`feh -R 1 <this file>`)
PREVIEW_PATH = CACHE_DIR / 'preview.png'
for d in (FIG_DIR, RES_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)


######################
# SHARED PARAMETERS #
######################
# global seed, propagated to every Sim and landscape as SEED + replicate number
SEED = 42
# NOTE: 100 x 100 landscapes for all analyses (decided 2026-12-15)
DIMS = (100, 100)
# species-model settings shared by A1-A3
# intrinsic niche widths s ~ lognormal(median, log-SD), truncated at a floor,
# in units of the f(Env) y-axes (spline-scaled niche model, 2026-12-15)
# NOTE: package defaults, as placeholders to calibrate (A3 replaces the median
#       and log-SD with values fitted to the Wet Tropics data, pooled across
#       layers: one s distribution for all layers (DETH, 2026-12-17))
NICHE_S_MEDIAN = 0.1
NICHE_S_LOGSD = 0.5
NICHE_S_MIN = 0.02
# upper bound on species' max expected abundances (DETH, 2026-12-15)
MAX_LAMBDA = 10
# NOTE: species-pool openness (DETH, 2026-12-16): every species gets presence
#       probability >= this in at least one cell (its anchor cell); 1 = closed
#       pool (niches centred exactly on landscape environments); 0.05 = the
#       package default (niches may sit partly beyond the landscape's
#       environments, so no edge effect is built in)
MIN_NICHE_OVERLAP = 0.05
# NOTE: model version, in every cache filename, so caches from earlier niche
#       models can never be reloaded by mistake ('anchor' = anchor-cell niche
#       centres, which replaced the KDE on 2026-12-16; 'gauss' = Gaussian
#       presence probability exp(-D^2/2), which replaced P(chi2_K >= D^2) on
#       2026-12-17)
MODEL_VERSION = 'gauss'
# NOTE: appended to figure/results names; '' for the main runs, set by
#       sensitivity-run drivers (e.g., '_p1' for a closed pool) so they never
#       overwrite the main outputs
RUN_SUFFIX = ''

# f(Env) specifications: (knots, coeffs), all on the [0, 1] environmental range
# NOTE: coeffs are the non-negative I-spline weights (not y-values); a zero
#       weight just switches that basis function off
# NOTE: three contrasting but GDM-realistic shapes (DETH, 2026-12-16; replace
#       2026-12-15's concave/threshold pair, whose absolute plateau is unlike
#       any real GDM fit). Coeffs were fitted by non-negative least squares to
#       target curves (RMSE < 0.004 on heights ~1.3):
#       - sigmoid: logistic centred at 0.6 (steepness 10): a slow, accelerating
#         climb over the first ~40%, steepest around 0.6, saturating near 1;
#       - concave: gently concave, H(1 - exp(-1.5x)) / (1 - exp(-1.5));
#       - near-flat: a weak, nearly linear driver (max ~1/10 of the others),
#         to test whether GDM correctly reports it as unimportant
FENV_SPECS = {
    'sigmoid':   ([0, .3, .5, .6, .7, 1], [0.007, 0, 1.453, 3.204, 3.743, 0.631, 0]),
    'concave':   ([0, .25, .5, .75, 1], [1.272, 1.992, 2.193, 1.305, 0.906, 0]),
    'near-flat': ([0, .25, .5, .75, 1], [.15, .15, .15, .15, .15, 0]),
}
# landscape value range per layer, aligned with FENV_SPECS (None = the
# spline's full x-range)
# NOTE: the concave layer starts on 0-0.9 only, leaving the rest of its
#       spline for A2's environmental change (shift to 0.1-1) (DETH, 2026-12-16;
#       was 0-0.75 -> 0.25-1, which emptied the landscape's core of species)
ENV_RANGES = [None, (0, 0.9), None]
# NOTE: landscape fingerprint for cache filenames (e.g., 'full_0-0.9_full'),
#       so a changed landscape can never reload stale simulations
LANDSCAPE_TAG = '_'.join('full' if r is None else f"{r[0]:g}-{r[1]:g}"
                         for r in ENV_RANGES)


def make_fenvs(specs=FENV_SPECS):
    """build one fEnv per entry of `specs`, in order"""
    return [fEnv(id=i, knots=k, coeffs=c)
            for i, (k, c) in enumerate(specs.values())]


def make_env(fenvs, dims=DIMS, seed=SEED, noise_weight=0.5, ranges=ENV_RANGES):
    """
    Build one environmental raster per fEnv: a smooth large-scale gradient
    blended with spatially autocorrelated (midpoint-displacement) noise, then
    rescaled onto that layer's range in `ranges` ((lo, hi), or None for the
    fEnv's full x-range; a narrower range leaves room for later change).

    Each layer is a tilted plane (north-south, east-west, or a
    bullseye around the centre) with some lumpy, cloud-like texture mixed in,
    so environmental gradients are realistic-looking rather than perfectly
    straight lines, and the three layers are not collinear.
    """
    # NOTE: nlmpy draws from numpy's global generator, so it must be seeded
    #       globally (the only global seeding in the analyses)
    np.random.seed(seed)
    print(f"landscape seed: {seed}")
    nrow, ncol = dims
    # bullseye source for the third layer's distance gradient
    src = np.zeros(dims)
    src[nrow//2 - 1:nrow//2 + 1, ncol//2 - 1:ncol//2 + 1] = 1
    grads = [nlmpy.edgeGradient(nRow=nrow, nCol=ncol, direction=0),
             nlmpy.edgeGradient(nRow=nrow, nCol=ncol, direction=90),
             nlmpy.distanceGradient(src),
            ]
    assert len(fenvs) <= len(grads), "add more gradient types for > 3 layers"
    assert len(ranges) == len(fenvs), f"need one range per layer; got {ranges}"
    # each layer's range must lie within its spline's x-range (fail here,
    # rather than later in the Sim)
    ranges = [f._x_minmax if r is None else r for f, r in zip(fenvs, ranges)]
    for f, (lo, hi) in zip(fenvs, ranges):
        assert f._x_min <= lo < hi <= f._x_max, (
            f"range ({lo}, {hi}) not within f(Env) {f.id}'s x-range {f._x_minmax}")
    # NOTE: h = 0.5 (moderate autocorrelation); noise_weight sets the
    #       gradient:noise blend (0.5 = equal weights)
    env = []
    for rng_k, g in zip(ranges, grads):
        noise = nlmpy.mpd(nRow=nrow, nCol=ncol, h=0.5)
        e = nlmpy.blendArrays([g, noise], scalingFactors=[1 - noise_weight,
                                                          noise_weight])
        env.append(_rescale_arr(e, new_scale=tuple(rng_k)))
    return env


#####################
# RESULTS MACROS #
#####################
def write_results(results: dict, name: str, ndig: int = 3) -> Path:
    """
    Write every reported number of an analysis to pub/results/<name>.tex, as
    `\\resdef{<name>:<key>}{<value>}` lines, so the manuscript can print them
    with `\\res{<name>:<key>}` (and shows a red '??' for any missing key).
    Numbers are formatted to `ndig` significant digits.
    """
    path = RES_DIR / f"{name}.tex"
    lines = [f"% auto-written by anal/{name}*.py; do not edit by hand"]
    for k, v in results.items():
        assert ':' not in k and ' ' not in k, f"bad results key: {k!r}"
        if isinstance(v, (int, np.integer)):
            s = f"{int(v):,}".replace(',', '{,}')
        elif isinstance(v, (float, np.floating)):
            assert np.isfinite(v), f"non-finite result for {k!r}: {v}"
            s = f"{v:.{ndig}g}"
        else:
            s = str(v)
        lines.append(f"\\resdef{{{name}:{k}}}{{{s}}}")
    path.write_text('\n'.join(lines) + '\n')
    print(f"results written: {path} ({len(results)} values)")
    return path


#################
# FIGURE STYLE #
#################
# NOTE: per my dataviz rules: final physical size (mm), sans-serif 7 pt,
#       dark-gray axes, offset/trimmed spines, one accent colour, vector PDF
#       with TrueType fonts plus a 400-dpi PNG draft
ACCENT = '#fc0356'
DARK = '#404040'
MID = '#909090'
# NOTE: for in-panel metric text (RMSE, fit labels), a bit darker than MID
DARKMID = '#606060'
LIGHT = '#d0d0d0'
MM = 1 / 25.4
WIDTH_DOUBLE = 174 * MM
WIDTH_SINGLE = 85 * MM

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
    'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'axes.edgecolor': DARK, 'axes.labelcolor': DARK,
    'xtick.color': DARK, 'ytick.color': DARK, 'text.color': DARK,
    'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'lines.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'svg.fonttype': 'none',
})


# environmental layers e_1..e_3: one colormap each, plus a matching line/text
# colour taken from that colormap, so maps, splines, and titles share a key
# NOTE: orange, teal, purple (DETH, 2026-12-16): non-primary hues, so nobody
#       reads a GDM RGB composite as a mix of the layers; in A3, TXM = orange,
#       PTA = teal, TNM = purple, left to right
# NOTE: taken from the package (lovebirds.main.ENV_CMAPS), so the paper's
#       figures and the package's own plots can't drift apart
from lovebirds.main import ENV_CMAPS
E_CMAPS = list(ENV_CMAPS)
# NOTE: line/text colours sampled from each colormap, lighter than its dark
#       end (at 0.75, teal and orange read as near-black; DETH, 2026-12-18)
E_COLS = [mpl.colors.to_hex(c(x)) for c, x in zip(E_CMAPS, (0.6, 0.55, 0.7))]


# colormap for density hexbins (DETH, 2026-12-16: dense enough to show the
# signal without washing out a dark trendline drawn over it)
HEX_CMAP = 'cividis'
# richness (alpha) maps, highest values bright yellow (DETH, 2026-12-18:
# cividis, replacing magma; its orange end clashed with the layer colours)
ALPHA_CMAP = 'cividis'


def e_title(ax, k, **kw):
    """bold title 'e_k' (k counted from 0) in layer k's colour"""
    ax.set_title(rf"$\mathbf{{e_{k + 1}}}$", color=E_COLS[k], pad=2, **kw)


def _cbar_inset(fig, im, ax, bounds, location, ticks):
    """slim colorbar in an inset beside a map, so it takes no width from the
    map itself (paired maps keep identical sizes)"""
    cax = ax.inset_axes(bounds)
    cb = fig.colorbar(im, cax=cax, location=location, ticks=ticks)
    cb.ax.tick_params(labelsize=5, width=0.4, length=2)
    cb.outline.set_linewidth(0.4)
    return cb


def cbar_left(fig, im, ax, ticks=(0, 0.5, 1)):
    """slim colorbar to the left of a map panel"""
    return _cbar_inset(fig, im, ax, [-0.09, 0, 0.045, 1], 'left', ticks)


def cbar_right(fig, im, ax, ticks=None):
    """slim colorbar to the right of a map panel"""
    return _cbar_inset(fig, im, ax, [1.045, 0, 0.045, 1], 'right', ticks)


def despine(ax):
    """offset, trimmed left/bottom spines (my default for non-map axes)"""
    import seaborn as sns
    sns.despine(ax=ax, offset=4, trim=True)


def map_axis(ax):
    """strip a map panel of frame, spines, and ticks"""
    ax.set_axis_off()


def panel_label(ax, letter, desc=''):
    """bold lowercase panel letter, plus a short descriptor, at top left"""
    ax.text(0, 1.04, f"{letter}", transform=ax.transAxes, fontsize=8,
            fontweight='bold', va='bottom', ha='left')
    # NOTE: descriptor offset by a fixed distance (points), not a fraction of
    #       the axis width, so it never collides with the letter on narrow panels
    if desc:
        ax.annotate(desc, xy=(0, 1.04), xycoords='axes fraction',
                    xytext=(8, 0), textcoords='offset points', fontsize=7,
                    va='bottom', ha='left')


def save_fig(fig, name):
    """
    save a draft figure as vector PDF plus a 400-dpi PNG; print sizes; and
    copy the PNG to PREVIEW_PATH for my auto-reloading viewer
    """
    for ext, kw in (('pdf', {}), ('png', {'dpi': 400})):
        p = FIG_DIR / f"{name}.{ext}"
        fig.savefig(p, **kw)
        mb = os.path.getsize(p) / 1e6
        flag = '  <-- LARGE' if mb > 5 else ''
        print(f"saved {p} ({mb:.2f} MB){flag}")
    shutil.copy(FIG_DIR / f"{name}.png", PREVIEW_PATH)
