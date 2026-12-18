"""
A3 parameterization from the Wet Tropics data (HAVPlot plots + 3 climate
layers), all in one flat script:

  1. plot-level richness (alpha) vs. standardized climate (a first look)
  2. coarsen the climate layers to the simulation grid
  3. fit GDM to the vascular-plant plots
  4. convert the fitted GDM curves to f(Env)s
  5. gamma
  6. species' niche widths along the fitted splines -> median s
  7. niche-centre weights (from precipitation)
  8. expected alpha map (sum of presence probabilities), before any simulated
     communities are looked at

Reads anal/wet_tropics_data/ (written by prep_wet_tropics.py on Petrichor).
Run from the repo root: python anal/a3_params.py
"""
import pickle
import numpy as np
import pandas as pd
import xarray as xr
import rioxarray as rxr
import statsmodels.api as sm
import matplotlib.pyplot as plt

from lovebirds import pygdm, fenv_from_gdm_curve
import common as C
from common import NICHE_S_LOGSD, NICHE_S_MIN, MAX_LAMBDA


#####################
# BEHAVIORAL PARAMS #
#####################
DATA_DIR = C.REPO_DIR / 'anal' / 'wet_tropics_data'
# the 3 layers (DETH, 2026-12-16), in the paper's R, G, B colour order
# NOTE: aridity (clim_arid/ADM) dropped: r = 0.99 with PTA at the plots, so
#       the two can't be separated in the regression or in GDM
LAYERS = {'TXM': 'clim_tmp_max/TXM_1990.tif',  # R: annual mean max temp (deg C)
          'PTA': 'clim_ppt/PTA_1990.tif',      # G: annual precip (mm)
          'TNM': 'clim_tmp_min/TNM_1990.tif',  # B: annual mean min temp (deg C)
          }
# NOTE: survey scope is the suffix of each HAVPlot project name ('vascular
#       plants', 'woody species', 'dominant species', 'perennials'); species
#       counts and turnover are only comparable within a scope, so richness
#       and GDM use one scope
SCOPE = 'vascular plants'
# NOTE: coarsening factor from the 0.0025 deg (~250 m) layers to the
#       simulation grid: 20 -> 0.05 deg (~5.5 km), ~7k land cells, so stored
#       communities fit in my laptop's RAM (DETH, 2026-12-16; ~1 km would need
#       the sparse-communities refactor first)
COARSEN = 20
# NOTE: a coarse cell is land (in the study area) if >= half its sub-cells are
LAND_FRAC_MIN = 0.5
# NOTE: species need >= this many presence plots for a niche-width estimate
#       (DETH, 2026-12-18: 5 -> 30, a round number common in statistics; at 5,
#       sample-size noise in the per-species SDs inflated the pooled log-SD to
#       0.91 (0.72 at 30). A supplementary A3 run at 5 is planned)
MIN_PRES = 30
SEED = C.SEED
OVERWRITE_CACHE = False


##########
# STEP 1: plot-level alpha vs. climate (a first look)
##########
w = pd.read_csv(DATA_DIR / 'wt_site_by_spp.csv')
spp_all = w.columns[3:]
# species count per plot (the matrix is 0/1, so a row sum is the count)
w['S'] = (w[spp_all] >= 1).sum(axis=1)
# survey scope = whatever follows the project prefix in the plot ID
w['scope'] = w['plotID'].str.rsplit('_', n=1).str[0].str.split('_').str[-1]
print(w['scope'].value_counts().to_string(), '\n')

# read the layers at full resolution, in their own units
rasts = {k: rxr.open_rasterio(DATA_DIR / 'env' / p, masked=True).squeeze('band', drop=True)
         for k, p in LAYERS.items()}
# NOTE: each plot gets the value of the 250 m cell it falls in (nearest centre)
for k, r in rasts.items():
    w[k] = r.sel(x=w['lon'].to_xarray(), y=w['lat'].to_xarray(), method='nearest').values
# NOTE: plots landing on a NaN (ocean/coastline) cell can't be used; reported
n_nan = w[list(LAYERS)].isna().any(axis=1).sum()
print(f'{n_nan} of {len(w)} plots fall on NaN cells; excluded')
w = w.dropna(subset=list(LAYERS))
# keep only the chosen survey scope from here on
w = w[w['scope'] == SCOPE].reset_index(drop=True)
print(f'{len(w)} {SCOPE} plots used\n')

# NOTE: OLS of log(S) on z-scored layers (z over the plots), so coefficients
#       are proportional changes in richness per SD
Z = (w[list(LAYERS)] - w[list(LAYERS)].mean()) / w[list(LAYERS)].std()
fit = sm.OLS(np.log(w['S']), sm.add_constant(Z)).fit()
print(fit.summary().tables[1], f'\nR² = {fit.rsquared:.3f}\n')


##########
# STEP 2: the simulation grid
##########
# NOTE: coarse value = mean of a block's land sub-cells; blocks that don't
#       fit evenly at the box's right/bottom edges are trimmed
coarse = {k: r.coarsen(x=COARSEN, y=COARSEN, boundary='trim').mean()
          for k, r in rasts.items()}
land_frac = (rasts['TXM'].notnull()
             .coarsen(x=COARSEN, y=COARSEN, boundary='trim').mean())
land = (land_frac >= LAND_FRAC_MIN).values
# every layer must be finite on every land cell (and is set NaN elsewhere)
env = []
for k in LAYERS:
    a = coarse[k].values.copy()
    assert np.all(np.isfinite(a[land])), f'{k}: NaN on a coarse land cell'
    a[~land] = np.nan
    env.append(a)
print(f'simulation grid: {land.shape[0]} x {land.shape[1]} cells, '
      f'{land.sum()} land\n')


##########
# STEP 3: GDM on the vascular-plant plots
##########
# species recorded in these plots, renamed spp0.. for pygdm
present = w[spp_all].columns[(w[spp_all] >= 1).any(axis=0)]
names = list(present)
site_table = pd.concat([pd.DataFrame({'site': np.arange(len(w)), 'x': w['lon'],
                                      'y': w['lat']}),
                        pd.DataFrame((w[present].values >= 1).astype(float),
                                     columns=[f'spp{i}' for i in range(len(present))])],
                       axis=1)
# NOTE: knots per layer = [landscape min, plot median, landscape max]: GDM's
#       default median knot, but spanning the full-resolution landscape, so
#       the spline covers every simulated cell (order 3 = GDM degree 2)
knots = [np.array([float(rasts[k].min()), float(w[k].median()), float(rasts[k].max())])
         for k in LAYERS]
cache = C.CACHE_DIR / 'a3_params_gdm.pkl'
if cache.is_file() and not OVERWRITE_CACHE:
    with open(cache, 'rb') as f:
        curves = pickle.load(f)
else:
    env_rast = xr.concat([rasts[k] for k in LAYERS], dim='band')
    # NOTE: presence/absence (Sorensen) dissimilarity
    curves, _ = pygdm.run_GDM(site_table, env_rast, abund=False, knots=knots,
                              degree=2)
    with open(cache, 'wb') as f:
        pickle.dump(curves, f)


##########
# STEP 4: GDM curves -> f(Env)s
##########
fenvs = [fenv_from_gdm_curve(curves[f'x.env_rast_{i + 1}'].values,
                             curves[f'y.env_rast_{i + 1}'].values,
                             knots[i], id=i)
         for i in range(len(LAYERS))]
for k, f in zip(LAYERS, fenvs):
    print(f'{k}: f(Env) height {f._y_max - f._y_min:.3f}; knots {np.round(f.knots, 2)}')


##########
# STEP 5: gamma
##########
# NOTE: the species pool of the plots the GDM was fitted to
GAMMA = len(present)
print(f'\ngamma = {GAMMA}')


##########
# STEP 6: niche widths along the fitted splines
##########
# each plot's position along each spline (f(Env) units, as s is)
F = np.stack([f.transform(w[k].values) for k, f in zip(LAYERS, fenvs)], axis=1)
P = (w[present].values >= 1)
n_pres = P.sum(axis=0)
ok = n_pres >= MIN_PRES
# NOTE: niche width = SD of a species' presence plots along each spline;
#       a realized width (truncated by the landscape and by where plots are),
#       used as a rough crosswalk to the intrinsic width s
s_hat = np.array([F[P[:, j]].std(axis=0, ddof=1) for j in np.flatnonzero(ok)])
print(f'{ok.sum()} of {GAMMA} species have >= {MIN_PRES} presences')
# NOTE: ONE s distribution for all layers (DETH, 2026-12-17), fitted to all
#       species' widths pooled across layers: each layer's turnover per unit
#       of f scales ~ 1 / its typical s, so per-layer medians rescale layers
#       against each other and GDM misreads their relative heights (2026-12-16
#       run: TNM's share 0.125 -> 0.36). Per-layer medians: comparison only.
# NOTE: caveat: on a short axis (small f height, e.g. TNM) a realized width
#       can't exceed the axis, so generalists look narrow there; this may pull
#       the pooled median down
s_med_lyr = np.median(s_hat, axis=0)
# NOTE: 0 widths (species all recorded at one value) are left out of the
#       log-scale spread
s_med = float(np.median(s_hat))
pos = s_hat[s_hat > 0]
s_logsd = float(np.std(np.log(pos)))
print(f'median s per layer: {dict(zip(LAYERS, np.round(s_med_lyr, 3)))}; '
      f'pooled {s_med:.3f}; log-SD {s_logsd:.2f}\n')

fig, axs = plt.subplots(1, 3, figsize=(C.WIDTH_DOUBLE, 50 * C.MM))
for i, (k, ax) in enumerate(zip(LAYERS, axs)):
    ax.hist(s_hat[:, i], bins=40, color=C.E_COLS[i])
    ax.axvline(s_med, color=C.DARK, lw=0.8)
    ax.text(0.97, 0.95, f'pooled median {s_med:.3f}\n(this layer {s_med_lyr[i]:.3f})',
            transform=ax.transAxes,
            ha='right', va='top', fontsize=6, color=C.DARK)
    ax.set_xlabel(f'niche width along f({k})')
    C.despine(ax)
axs[0].set_ylabel('species')
C.save_fig(fig, 'fig_a3_niche_widths')

# STEP 6b: (diagnostic, not a paper figure) how the plots and the land cells
#          are distributed along each layer, in raw and f units: realized
#          widths can't exceed the spread of where a species could be recorded
# NOTE: both histograms as the fraction per bin (plots vs. land cells), on
#       shared bins spanning the spline's full domain (the full-resolution
#       landscape's min and max, i.e. the outer knots), so their shapes
#       compare directly; land cells in light grey behind (DETH, 2026-12-18)
# NOTE: top row in raw units, bottom row in f units (the same values passed
#       through the fitted splines): unevenness that is invisible in raw units
#       shows up in f units wherever a sparsely occupied tail carries much of
#       a spline's height
UNITS = {'TXM': '°C', 'PTA': 'mm', 'TNM': '°C'}
fig, axs = plt.subplots(2, 3, figsize=(C.WIDTH_DOUBLE, 90 * C.MM))
for i, (k, f) in enumerate(zip(LAYERS, fenvs)):
    cells = env[i][land]
    rows = ((cells, w[k].values, np.linspace(knots[i][0], knots[i][-1], 31),
             f'{k} ({UNITS[k]})'),
            (f.transform(cells), F[:, i], np.linspace(0, f._y_max - f._y_min, 31),
             f'f({k})'))
    for ax, (vc, vp, bins, xlab) in zip(axs[:, i], rows):
        # every value must land inside the bins (no silent drops)
        assert vc.min() >= bins[0] - 1e-9 and vc.max() <= bins[-1] + 1e-9, (k, vc.min(), vc.max())
        assert vp.min() >= bins[0] - 1e-9 and vp.max() <= bins[-1] + 1e-9, (k, vp.min(), vp.max())
        hc, _, _ = ax.hist(vc, bins=bins, weights=np.full(len(vc), 1 / len(vc)),
                           color='0.85')
        hp, _, _ = ax.hist(vp, bins=bins, weights=np.full(len(vp), 1 / len(vp)),
                           color=C.E_COLS[i], alpha=0.8)
        # end the y-axis at the first tick above the tallest bar, so the
        # trimmed spine never stops short of the data
        ymax = max(hc.max(), hp.max())
        ax.set_ylim(0, ymax)
        ticks = ax.get_yticks()
        ax.set_ylim(0, ticks[ticks >= ymax][0])
        ax.set_xlabel(xlab)
        C.despine(ax)
for ax in axs[:, 0]:
    ax.set_ylabel('fraction')
# direct labels instead of a legend
axs[0, 0].text(0.03, 0.95, 'plots', color=C.E_COLS[0], transform=axs[0, 0].transAxes,
               ha='left', va='top', fontsize=6)
axs[0, 0].text(0.03, 0.83, 'land cells', color='0.6', transform=axs[0, 0].transAxes,
               ha='left', va='top', fontsize=6)
fig.subplots_adjust(bottom=0.12, hspace=0.55, wspace=0.3)
C.save_fig(fig, 'fig_a3_plot_coverage')


##########
# STEP 7: niche-centre weights
##########
from lovebirds import Sim


def make_sim(weights):
    """an A3 Sim with the parameters above and the given niche-centre weights"""
    # NOTE: median and log-SD of niche widths both from the data, both pooled
    #       across layers (DETH, 2026-12-16 and 2026-12-17)
    return Sim(env=env, fenvs=fenvs, gamma=GAMMA, niche_s_median=s_med,
               niche_s_logsd=s_logsd, niche_s_min=NICHE_S_MIN,
               niche_centre_weights=weights,
               min_niche_overlap=C.MIN_NICHE_OVERLAP,
               max_poisson_lambda_across_spp=MAX_LAMBDA, seed=SEED, timeit=False)


def expected_alpha(sim, chunk=500):
    """per-cell sum of presence probabilities (NaN outside the study area)"""
    m = sim.mask.ravel()
    site_env = np.stack([e.ravel()[m] for e in sim.env], axis=1)
    a = np.full(sim.n_sites, np.nan)
    a[m] = np.concatenate([sim._pres_probs(site_env[i:i + chunk]).sum(axis=1)
                           for i in range(0, m.sum(), chunk)])
    return a.reshape(sim._dims)


# STEP 7a: uniform weights: alpha tracks how densely niche centres pack along
#          the splines (high where turnover is slow), an artefact here
a_uni = expected_alpha(make_sim(None))
# STEP 7b: flattening weights down-weight cells that would be crowded, so
#          alpha comes out roughly even across the landscape
# NOTE: 1/alpha under uniform weights, floored at alpha = 1 (as in A1)
flat = 1 / np.maximum(a_uni, 1)
a_flat = expected_alpha(make_sim(flat))
# STEP 7c: then tilt toward wet cells
# NOTE: naive stand-in (DETH, 2026-12-16): flattening x annual precip, to
#       put more species where the hyperdiverse Wet Tropics are; to revisit
#       (plot richness vs climate gave R² = 0.09, and richness fell with
#       precip)
weights = flat * env[list(LAYERS).index('PTA')]
a_exp = expected_alpha(make_sim(weights))


##########
# STEP 8: expected alpha, before any simulated communities are looked at
##########
fig, axs = plt.subplots(1, 3, figsize=(C.WIDTH_DOUBLE, 65 * C.MM))
for ax, a, title in zip(axs, (a_uni, a_flat, a_exp),
                        ('uniform weights', 'flattening weights',
                         'flattening x precip')):
    print(f'expected alpha, {title}: mean {np.nanmean(a):.0f}, '
          f'range {np.nanmin(a):.0f}-{np.nanmax(a):.0f}, '
          f'CV {np.nanstd(a) / np.nanmean(a):.2f}')
    im = ax.imshow(a, cmap='magma', interpolation='nearest')
    C.map_axis(ax)
    ax.set_title(f'expected α: {title}', fontsize=7)
    C.cbar_right(fig, im, ax)
fig.subplots_adjust(wspace=0.35)
C.save_fig(fig, 'fig_a3_expected_alpha')
with open(C.CACHE_DIR / 'a3_params_sim.pkl', 'wb') as f:
    pickle.dump(dict(env=env, fenvs=fenvs, gamma=GAMMA, s_med=s_med,
                     s_logsd=s_logsd, weights=weights, names=names,
                     min_pres=MIN_PRES,
                     # the simulation grid's cell-centre longitudes (columns)
                     # and latitudes (rows), to place real point records on it
                     grid_lon=coarse['TXM'].x.values,
                     grid_lat=coarse['TXM'].y.values), f)
