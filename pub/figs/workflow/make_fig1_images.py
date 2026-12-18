"""illustration PNGs for the pared-back Fig 1 workflow diagram (Claude,
2026-12-18), in the package palette.
v2b/c (my dictated notes, 2026-12-18): a 2-layer nlmpy landscape and 2
turnover functions whose shapes
differ from A1/A2's, so nothing looks reused from the results figures.
Two schematic species (one wide niche, one narrow) are shown on the raw
environmental axes (1D and 2D), and their presence-probability maps are
computed on the landscape with the package's own presence-probability
function.
Run with anal/ and src/ on PYTHONPATH (for common.py and lovebirds).
"""
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from nlmpy import nlmpy
import common as C
from lovebirds import Sim, fEnv
from lovebirds.main import _pres_prob_matrix

OUT = Path(__file__).resolve().parent / 'img_v2'
OUT.mkdir(parents=True, exist_ok=True)
DARK = '#3a3a3a'
# NOTE: species identity is shown by line style everywhere (sp_1 solid,
#       sp_2 dotted); colour is kept for the environmental axis (orange e_1,
#       teal e_2), as in every other figure
SP_LS = ['-', ':']
mpl.rcParams.update({'font.size': 9, 'axes.edgecolor': DARK,
                     'axes.labelcolor': DARK, 'xtick.color': DARK,
                     'ytick.color': DARK, 'font.family': 'DejaVu Sans'})
LAB = dict(fontsize=9, labelpad=1)


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=300, transparent=True,
                bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


# fixed canvas for the Analysis maps: the map is a MAP_IN-inch square at the
# canvas's left edge, with room to its right for a legend/colourbar; the
# slide builder uses the same numbers to centre every map on one vertical line
MAP_IN, CANVAS_W = 1.3, 2.2


def map_canvas():
    fig = plt.figure(figsize=(CANVAS_W, MAP_IN))
    ax = fig.add_axes([0, 0, MAP_IN / CANVAS_W, 1])
    return fig, ax


def save_canvas(fig, name):
    """save at the canvas's exact size (no tight bbox), so the map's
    position within the image is known"""
    fig.savefig(OUT / f'{name}.png', dpi=300, transparent=True)
    plt.close(fig)


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def trim(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)


def corner_label(ax, k):
    """layer name just above a map's top-left corner"""
    ax.text(0, 1.03, f'$e_{k + 1}$', transform=ax.transAxes, ha='left',
            va='bottom', fontsize=9, color=DARK)


# --------
# conceptual landscape and turnover functions
# --------
# NOTE: turnover shapes for this figure only, chosen to differ from A1/A2's
#       sigmoid and concave curves (DETH, 2026-12-18); heights ~1.2, like A1's
#       - f_1: convex: gentle over most of e_1, then steepening to the top
#              (non-zero final coefficient = still climbing at the top);
#       - f_2: a two-step staircase: two bursts of turnover with a plateau
#              between them
FIG1_FENV_SPECS = [([0, .5, 1], [0.34, 1.0, 0, 3.4]),
                   ([0, .2, .35, .65, .8, 1], [0.12, 0, 4.1, 0, 0, 4.1, 0])]
fenvs = [fEnv(id=k, knots=kn, coeffs=co)
         for k, (kn, co) in enumerate(FIG1_FENV_SPECS)]
# NOTE: two separate nlmpy midpoint-displacement layers (DETH, 2026-12-18;
#       replaced brute geometric layers, which made the GDM RGB and
#       bioregions maps look artificial): e_1 smoother (h = 0.8), e_2
#       rougher (h = 0.4); both rescaled to [0, 1], the turnover functions'
#       full x-range
# NOTE: nlmpy draws from numpy's global generator, so it is seeded globally
nrow, ncol = C.DIMS
yy, xx = np.mgrid[0:nrow, 0:ncol]
np.random.seed(C.SEED)
print('landscape seed:', C.SEED)
env = [nlmpy.mpd(nRow=nrow, nCol=ncol, h=h) for h in (0.8, 0.4)]
env = [(e - e.min()) / np.ptp(e) for e in env]
u = np.stack([f.transform(e).reshape(e.shape) for f, e in zip(fenvs, env)])
assert np.all(np.isfinite(u)), 'NaNs in the transformed layers'

# 1. raw layers e_k, each labelled above its top-left corner
fig, axs = plt.subplots(1, 2, figsize=(2.2, 1.1))
for k, ax in enumerate(axs):
    ax.imshow(env[k], cmap=C.E_CMAPS[k], vmin=0, vmax=1, interpolation='nearest')
    bare(ax)
    corner_label(ax, k)
save(fig, 'e_maps')

# 2. turnover functions f_k, on one shared y-axis
fig, axs = plt.subplots(1, 2, figsize=(2.4, 1.15), sharey=True)
ymax = max(f.y.max() for f in fenvs)
for k, (f, ax) in enumerate(zip(fenvs, axs)):
    ax.plot(f.x, f.y, color=C.E_COLS[k], lw=2)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_ylim(0, ymax * 1.05)
    ax.set_xlabel(f'$e_{k + 1}$', **LAB)
    ax.set_ylabel(f'$f_{k + 1}(e_{k + 1})$', **LAB)
    trim(ax)
fig.subplots_adjust(wspace=0.45)
save(fig, 'f_curves')

# the 2 schematic species: niche centres placed at chosen raw-e positions
# (so they land inside the landscape), then mapped to turnover units, where
# the niches actually live; widths sigma are in turnover units
# NOTE: sp_1 wide, sp_2 narrow; sp_2 sits on f_2's plateau, so its narrow
#       turnover-unit niche stretches wide in raw e_2 (the warping the
#       turnover functions are there to produce)
e_star = np.array([[0.4, 0.35], [0.7, 0.55]])
mus = np.array([[f.transform(np.array([e]))[0] for f, e in zip(fenvs, row)]
                for row in e_star])
sigmas = np.array([[0.12, 0.12], [0.06, 0.04]])
eg = np.linspace(0, 1, 400)
ug = np.stack([f.transform(eg) for f in fenvs])


# 3. species: each species' presence probability along each raw axis, with
#    the other axis at the species' optimum
#    (P = exp(-((f_k(e) - mu_ik) / sigma_ik)^2 / 2): a Gaussian bump in
#    turnover units, skewed wherever f_k bends)
fig, axs = plt.subplots(1, 2, figsize=(2.4, 1.15), sharey=True)
for k, ax in enumerate(axs):
    for i in range(2):
        P = np.exp(-0.5 * ((ug[k] - mus[i, k]) / sigmas[i, k]) ** 2)
        ax.plot(eg, P, color=C.E_COLS[k], lw=1.3, ls=SP_LS[i])
        j = np.argmax(P)
        ax.text(eg[j], 1.04, f'sp$_{i + 1}$', color=DARK, fontsize=7,
                ha='center', va='bottom')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_ylim(0, 1.25)
    ax.set_xlim(0, 1)
    ax.set_xlabel(f'$e_{k + 1}$', **LAB)
    trim(ax)
axs[0].set_ylabel('P(presence)', **LAB)
fig.subplots_adjust(wspace=0.15)
save(fig, 'species_1d')

# 4. communities: the 2 species' presence probability over raw (e_1, e_2)
#    space as contours, one site (star), and each species' P there
EG1, EG2 = np.meshgrid(eg, eg)
pts = np.column_stack([fenvs[0].transform(EG1.ravel()),
                       fenvs[1].transform(EG2.ravel())])
Pgrid = _pres_prob_matrix(pts, mus, sigmas)
# NOTE: site chosen (by a small grid search) so both species have a clearly
#       non-zero, unequal P there
site_e = np.array([0.6, 0.48])
site_u = np.array([f.transform(np.array([e]))[0] for f, e in zip(fenvs, site_e)])
P_site = _pres_prob_matrix(site_u[None, :], mus, sigmas)[0]
fig, ax = plt.subplots(figsize=(2.1, 1.9))
for i in range(2):
    ax.contour(EG1, EG2, Pgrid[:, i].reshape(EG1.shape),
               levels=[0.1, 0.3, 0.5, 0.7, 0.9], colors=DARK, linewidths=0.7,
               linestyles=SP_LS[i])
    # label just above the species' outermost (P = 0.1) contour, directly
    # over its niche centre
    j = np.argmin(np.abs(eg - e_star[i, 0]))
    top = eg[np.flatnonzero(Pgrid[:, i].reshape(EG1.shape)[:, j] >= 0.1).max()]
    ax.text(e_star[i, 0], top + 0.02, f'sp$_{i + 1}$', fontsize=7, color=DARK,
            ha='center', va='bottom')
ax.plot(*site_e, '*', color='black', ms=8)
for i in range(2):
    ax.text(0.99, 0.13 - 0.09 * i, f'$P_{i + 1}$ = {P_site[i]:.2f}',
            color=DARK, fontsize=8, ha='right', va='center',
            transform=ax.transAxes)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel('$e_1$', **LAB)
ax.set_ylabel('$e_2$', **LAB)
trim(ax)
save(fig, 'comms_2d')
print('P at the site:', np.round(P_site, 3))

# a real Sim on the conceptual landscape, A1's species settings (for survey
# sites and one census GDM)
sim = Sim(env=env, fenvs=fenvs, gamma=2500, niche_s_median=C.NICHE_S_MEDIAN,
          niche_s_logsd=C.NICHE_S_LOGSD, niche_s_min=C.NICHE_S_MIN,
          min_niche_overlap=C.MIN_NICHE_OVERLAP,
          max_poisson_lambda_across_spp=C.MAX_LAMBDA, seed=C.SEED, timeit=False)

# 6. survey sites, two ways: (a) at random, shown over layer e_1; (b) biased
#    by a made-up bias raster v, shown over v itself
# NOTE: v = a rough nlmpy layer (h = 0.2) raised to the 6th power: a few
#       patchy hotspots get most of the surveys (strong bias, like records
#       clustered around towns and roads)
v = nlmpy.mpd(nRow=nrow, nCol=ncol, h=0.2) ** 6
designs = {'survey_rand': (None, env[0], C.E_CMAPS[0], (0, 1), 'random'),
           'survey_bias': (v, v, 'Greys', (0, v.max()), 'biased, ∝ $v(x, y)$')}
# both designs in one image, a little apart, with 'or' between their titles
fig, axs = plt.subplots(1, 2, figsize=(3.0, 1.45))
fig.subplots_adjust(wspace=0.35)
for ax, (name, (wts, bg, cmap, (lo, hi), title)) in zip(axs, designs.items()):
    pts_s = np.asarray(sim.draw_survey_sites(n=40, sampling_weights=wts,
                                             seed=C.SEED))
    if name == 'survey_bias':
        pts_bias = pts_s
    # NOTE: v is shown on a power-compressed colour scale (gamma 0.3) so its
    #       hotspots are visible; display only (draws use v itself)
    norm = (mpl.colors.PowerNorm(0.3, vmin=lo, vmax=hi) if wts is not None
            else mpl.colors.Normalize(lo, hi))
    ax.imshow(bg, cmap=cmap, norm=norm, interpolation='nearest',
              extent=(0, ncol, 0, nrow))
    ax.plot(pts_s[:, 0], pts_s[:, 1], '.', color='black', ms=3)
    ax.set_title(title, fontsize=8, color=DARK, pad=2)
    bare(ax)
# 'or', centred in the gap, on the titles' baseline
p0, p1 = axs[0].get_position(), axs[1].get_position()
fig.text((p0.x1 + p1.x0) / 2, p0.y1, 'or', fontsize=8, color=DARK,
         ha='center', va='bottom', transform=fig.transFigure)
save(fig, 'survey_both')

# 6b. simplified data output: real rows from this Sim at 3 of the biased
#     survey sites, in the package's two output shapes (wide site-by-species
#     tables for abundance and presence/absence; a long one-row-per-record
#     table for presence-only), cut down to 3 species that occur there
sites3 = pts_bias[:3]
ab =sim.sim_obs(scheme='perfect', abund=True, absen=True, survey_sites=sites3)
# NOTE: presence-only = one record per survey (scheme 'sample', no effort),
#       the same call A3 uses
po = sim.sim_obs(scheme='sample', effort=None, abund=False, absen=False,
                 survey_sites=sites3)
spcols = [c for c in ab.columns if c.startswith('spp')]
# show species found at the most of the 3 sites, so rows aren't all zeros
n_occ = (ab[spcols] > 0).sum()
# (preferring species at exactly 2 of them, so both 0s and 1s show)
rank = n_occ.map({2: 0, 1: 1, 3: 2, 0: 3})
show = rank.sort_values(kind='stable').index[:3].tolist()
assert n_occ[show].min() > 0, f'too few species at the 3 sites: {n_occ[show]}'


def fmt_xy(df):
    return [f'{x:.1f}' for x in df['x']], [f'{y:.1f}' for y in df['y']]


# NOTE: titles use the manuscript's terms for the two output formats
tables = []
xs, ys = fmt_xy(ab)
head = ['site', 'x', 'y'] + [c.replace('spp', 'sp') for c in show] + ['…']
tables.append(('site-by-species format', head,
               [[str(int(s)), x, y] + [str(int(ab[c].iloc[r])) for c in show]
                + ['…'] for r, (s, x, y) in enumerate(zip(ab['site'], xs, ys))]))
po = po.sort_values('site', kind='stable').head(3)
xs, ys = fmt_xy(po)
tables.append(('species-list format', ['site', 'x', 'y', 'species'],
               [[str(int(s)), x, y, f'sp{int(sp)}'] for s, x, y, sp in
                zip(po['site'], xs, ys, po['spp'])] + [['…', '', '', '']]))
# draw the 3 tables stacked, in a monospace font, header row underlined
TFS = 9      # table font size
fig, ax = plt.subplots(figsize=(3.2, 2.3))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
yv, dy = 0.98, 0.075
for title, head, rows in tables:
    ax.text(0, yv, title, fontsize=TFS + 1, color=DARK, style='italic',
            va='top')
    yv -= dy
    # column widths from each column's longest entry (+2 characters)
    wch = np.array([max(len(h), *(len(r[j]) for r in rows)) + 2
                    for j, h in enumerate(head)])
    colx = 0.02 + np.concatenate([[0], np.cumsum(wch)[:-1]]) * 0.024
    for j, h in enumerate(head):
        ax.text(colx[j], yv, h, fontsize=TFS, family='monospace',
                color=DARK, va='top', fontweight='bold')
    ax.plot([0.02, colx[-1] + wch[-1] * 0.024], [yv - dy * 0.85] * 2,
            color=DARK, lw=0.5)
    yv -= dy
    for row in rows:
        for j, val in enumerate(row):
            ax.text(colx[j], yv, val, fontsize=TFS, family='monospace',
                    color=DARK, va='top')
        yv -= dy
    yv -= dy * 0.5
save(fig, 'data_out')

# 7. one census GDM (presence/absence, 1000 random cells) vs the inputs
census = sim.sim_obs(scheme='perfect', abund=False, absen=True)
rows = np.sort(np.random.default_rng(C.SEED).choice(len(census), 1000,
                                                    replace=False))
tmp = OUT.parent / 'gdm_tmp'
tmp.mkdir(exist_ok=True)
fits, _ = sim.run_GDM(surveys=census.iloc[rows].reset_index(drop=True),
                      gdm_data_type='pres', implementation='py',
                      site_survey_filepath=str(tmp / 'sites.csv'),
                      env_rast_filepath=str(tmp / 'env.tif'),
                      fits_filepath=str(tmp / 'fits.csv'),
                      pca_rast_filepath=str(tmp / 'pca.tif'),
                      delete_intermed_files=True)
K = len(fenvs)
FIT_NUDGE = 0.06
h_in = sum(f.y.max() - f.y.min() for f in fenvs)
h_fit = sum(np.ptp(fits[f'y.env_rast_{k + 1}'].values) for k in range(K))
fig, axs = plt.subplots(1, K, figsize=(2.4, 1.15), sharey=True)
for k, (f, ax) in enumerate(zip(fenvs, axs)):
    ax.plot(f.x, (f.y - f.y.min()) / h_in, color=C.E_COLS[k], lw=2)
    xf, yf = fits[f'x.env_rast_{k + 1}'].values, fits[f'y.env_rast_{k + 1}'].values
    # NOTE: fitted curve nudged up by FIT_NUDGE so it reads as a separate line
    #       (schematic; say so in the caption)
    ax.plot(xf, (yf - yf.min()) / h_fit + FIT_NUDGE, color=DARK, lw=1, ls=':')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(f'$e_{k + 1}$', **LAB)
    trim(ax)
fig.subplots_adjust(wspace=0.15)
save(fig, 'gdm_fit')
# NOTE: 2 layers give only 2 PCs (PC1 -> red, PC2 -> green); for a full-colour
#       conceptual composite, blue is a third, independent nlmpy layer
#       (DETH, 2026-12-18: schematic only; the data underneath don't matter)
pcs = np.asarray(sim.gdm_pca_rast.values)[:K]
pcs = (pcs - np.nanmin(pcs, axis=(1, 2), keepdims=True)) / np.ptp(
    pcs, axis=(1, 2), keepdims=True)
blue = nlmpy.mpd(nRow=nrow, nCol=ncol, h=0.6)
blue = (blue - blue.min()) / np.ptp(blue)
rgb = np.moveaxis(np.concatenate([pcs, blue[None]]), 0, -1)
fig, ax = map_canvas()
ax.imshow(np.clip(rgb, 0, 1), interpolation='nearest')
bare(ax)
save_canvas(fig, 'gdm_rgb')

# 8. a placeholder bioregionalization: k-means clusters of the cells in the
#    GDM's fitted-turnover PC space, coloured categorically
# NOTE: k = 6 and k-means are arbitrary placeholder choices (DETH,
#       2026-12-18: "good enough for now"); Paul Tol's "bright" palette
TOL_BRIGHT = ['#4477AA', '#EE6677', '#228833', '#CCBB44', '#66CCEE', '#AA3377']
# (clustered on the same 3 channels the composite shows, so the regions
# match the colours above)
X = np.moveaxis(rgb, -1, 0).reshape(3, -1).T
assert np.all(np.isfinite(X)), 'NaNs in the composite'
lab = KMeans(n_clusters=6, n_init=10, random_state=C.SEED).fit_predict(X)
fig, ax = map_canvas()
ax.imshow(lab.reshape(pcs.shape[1:]), cmap=mpl.colors.ListedColormap(TOL_BRIGHT),
          vmin=-0.5, vmax=5.5, interpolation='nearest')
bare(ax)
# a small legend to the right: 'bioregions', then one swatch per cluster
handles = [mpl.patches.Patch(color=c, label=str(i + 1))
           for i, c in enumerate(TOL_BRIGHT)]
ax.legend(handles=handles, title='bioregions', loc='center left',
          bbox_to_anchor=(1.03, 0.5), frameon=False, fontsize=7,
          title_fontsize=7, handlelength=1, handleheight=1, labelspacing=0.25,
          borderaxespad=0)
save_canvas(fig, 'bioregions')

# 9. a conceptual SDM output: sp_1's presence probability across the
#    landscape (the true P, standing in for a fitted SDM's prediction)
Pmap = _pres_prob_matrix(np.column_stack([u[0].ravel(), u[1].ravel()]),
                         mus, sigmas)[:, 0].reshape(u[0].shape)
fig, ax = map_canvas()
im = ax.imshow(Pmap, cmap='viridis', vmin=0, vmax=1, interpolation='nearest')
bare(ax)
# slim colourbar just right of the map (in canvas fractions)
cax = fig.add_axes([(MAP_IN + 0.08) / CANVAS_W, 0.1, 0.07 / CANVAS_W, 0.8])
cb = fig.colorbar(im, cax=cax, ticks=[0, 1])
cb.ax.tick_params(labelsize=7, length=2)
cb.outline.set_visible(False)
cb.set_label('P(presence)', fontsize=7, labelpad=-4)
save_canvas(fig, 'sdm_map')
print('images in', OUT)
