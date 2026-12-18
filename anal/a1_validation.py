"""
A1: validation of lovebirds' core simulation.

Asks three questions of a perfect census of simulated communities:
  1. does GDM, fitted to the census, recover the input f(Env) functions
     (their shapes, and their relative importance)?
  2. do the simulated communities show a realistic species-area relationship
     (SAR; approximately a power law, S = c * A^z)?
  3. does observed richness (alpha) match its expectation from the species'
     presence probabilities (a check on the community-drawing step)?

Writes: pub/figs/fig_a1_validation.{pdf,png}, pub/results/a1.tex
Run from the repo root: python anal/a1_validation.py
"""
import os
import time
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from lovebirds.main import Sim
import common as C


#####################
# BEHAVIORAL PARAMS #
#####################
# NOTE: tiny smoke-test settings (separate cache files), to catch bugs fast
QUICK = False
# gamma diversity
# NOTE: 2500 (DETH, 2026-12-16): raises alpha everywhere without changing its
#       pattern or beta (cf. the g3x scenario), avoiding near-empty cells
GAMMA = 60 if QUICK else 2500
# species-model settings (niche widths, max lambda, model version) are shared
# by A1-A3, so they live in common.py
from common import (NICHE_S_MEDIAN, NICHE_S_LOGSD, NICHE_S_MIN, MAX_LAMBDA,
                    MODEL_VERSION)
# number of census survey sites for GDM
# NOTE: 1000 random cells (10% of the landscape), drawn without replacement,
#       rather than all 10,000 cells, which would give ~50M site pairs
N_SITES = 100 if QUICK else 1000
# NOTE: 10 replicate seeds for the first draft (DETH, 2026-12-18: was 5, so
#       the fits' spread in the extrapolated stretch of e_2 shows clearly);
#       50-100 eventually (DETH)
N_REPS = 2 if QUICK else 10
# NOTE: Python GDM port for the draft; R gdm by submission (DETH)
GDM_IMPL = 'py'
# NOTE: abundance data -> Bray-Curtis dissimilarities on counts
GDM_DATA_TYPE = 'abun'
# SAR square side lengths (cells); all divide 100, so squares tile exactly
SAR_SIDES = [1, 2, 4, 5, 10, 20, 25, 50, 100]
# recompute cached replicates even if present?
OVERWRITE_CACHE = False
# sensitivity scenarios (DETH, 2026-12-16), chosen by env var A1_SCENARIO
# (not a command-line arg, because A2 imports this module)
# NOTE: 'flatw' = niche-centre weights 1 / expected alpha under uniform
#       weights (pushes species toward alpha-poor environments); 's2x' doubles
#       the median niche width s; 'g3x' triples gamma (all relative to the
#       base settings, so they change if GAMMA or NICHE_S_MEDIAN do; the
#       2026-12-16 runs used GAMMA = 1000)
SCENARIOS = {
    'base':   dict(),
    'flatw':  dict(weights='flatten'),
    's2x':    dict(niche_s_median=2 * NICHE_S_MEDIAN),
    'g3x':    dict(gamma=3 * GAMMA),
    's2xg3x': dict(niche_s_median=2 * NICHE_S_MEDIAN, gamma=3 * GAMMA),
}
SCENARIO = os.environ.get('A1_SCENARIO', 'base')
assert SCENARIO in SCENARIOS, f"A1_SCENARIO must be one of {list(SCENARIOS)}"
SC = SCENARIOS[SCENARIO]
TAG = 'a1quick' if QUICK else ('a1' if SCENARIO == 'base' else f'a1_{SCENARIO}')


###############
# ONE REPLICATE
###############
def presence_matrix(sim):
    """(n_cells, gamma) boolean matrix of true presences, row-major cells"""
    Z = np.zeros((sim.n_sites, sim.gamma), dtype=bool)
    for i, comm in enumerate(sim.comms):
        Z[i, list(comm.keys())] = True
    return Z


def sar_curve(Z, dims, sides):
    """
    Mean species richness in non-overlapping s x s squares, for each side s.

    Cuts the landscape into a chessboard of s x s squares, counts
    the species present anywhere in each square, and averages across squares;
    repeats with ever-bigger squares, up to the whole landscape.
    """
    nrow, ncol = dims
    Z3 = Z.reshape(nrow, ncol, -1)
    S = []
    for s in sides:
        assert nrow % s == 0 and ncol % s == 0, f"side {s} does not tile {dims}"
        blocks = Z3.reshape(nrow // s, s, ncol // s, s, -1).any(axis=(1, 3))
        S.append(blocks.sum(axis=-1).mean())
    return np.array(S)


def make_sim(fenvs, env, seed, weights=None):
    """an A1 Sim, with the current scenario's gamma and median niche width"""
    return Sim(env=env, fenvs=fenvs, gamma=SC.get('gamma', GAMMA),
               niche_s_median=SC.get('niche_s_median', NICHE_S_MEDIAN),
               niche_s_logsd=NICHE_S_LOGSD, niche_s_min=NICHE_S_MIN,
               niche_centre_weights=weights,
               min_niche_overlap=C.MIN_NICHE_OVERLAP,
               max_poisson_lambda_across_spp=MAX_LAMBDA,
               seed=seed, timeit=False)


def flattening_weights(fenvs, env):
    """
    niche-centre weights 1 / expected alpha, from one uniform-weight Sim at the
    base seed (shared by all replicates, since the landscape is fixed)
    """
    s0 = make_sim(fenvs, env, C.SEED)
    site_env = np.stack([e.ravel() for e in env], axis=1)
    a_exp = s0._pres_probs(site_env).sum(axis=1).reshape(C.DIMS)
    # NOTE: floored at 1 expected species, so weights stay finite
    return 1 / np.maximum(a_exp, 1)


def run_rep(rep, fenvs, env, weights=None):
    """simulate one replicate (or load it from cache); return a dict of results"""
    # NOTE: gamma and median s in the filename, so a cache can't be reused
    #       after either changes
    cache = C.CACHE_DIR / (f"{TAG}_{MODEL_VERSION}_g{SC.get('gamma', GAMMA)}"
                           f"_s{SC.get('niche_s_median', NICHE_S_MEDIAN)}"
                           f"_p{C.MIN_NICHE_OVERLAP:g}_{C.LANDSCAPE_TAG}_rep{rep}.pkl")
    if cache.is_file() and not OVERWRITE_CACHE:
        with open(cache, 'rb') as f:
            return pickle.load(f)
    seed = C.SEED + rep
    t0 = time.time()
    # STEP 1: simulate species and communities on the shared landscape
    # NOTE: the landscape is fixed across replicates; only species and
    #       communities (and survey sites) are redrawn, so replicate spread
    #       reflects the simulator's stochasticity, not landscape differences
    sim = make_sim(fenvs, env, seed, weights=weights)
    # STEP 2: observed vs expected richness per cell
    # NOTE: expected alpha = sum over species of presence probability, which is
    #       exactly E[alpha] under the Bernoulli presence draw
    Z = presence_matrix(sim)
    alpha = Z.sum(axis=1)
    site_env = np.stack([e.ravel() for e in sim.env], axis=1)
    P = sim._pres_probs(site_env)
    alpha_exp = P.sum(axis=1)
    # STEP 3: species-area curve
    S = sar_curve(Z, C.DIMS, SAR_SIDES)
    # STEP 4: perfect census at random cells, then GDM
    sites = sim.draw_survey_sites(N_SITES, replace=False, seed=seed)
    census = sim.sim_obs(scheme='perfect', survey_sites=sites)
    stem = C.CACHE_DIR / f"{TAG}_rep{rep}"
    sim.run_GDM(surveys=census, gdm_data_type=GDM_DATA_TYPE,
                implementation=GDM_IMPL,
                site_survey_filepath=f"{stem}_sites.csv",
                env_rast_filepath=f"{stem}_env.tif",
                fits_filepath=f"{stem}_fits.csv",
                pca_rast_filepath=f"{stem}_pca.tif",
                delete_intermed_files=True)
    fits = [(np.asarray(f.x_gdm_fit), np.asarray(f.y_gdm_fit)) for f in sim.fenvs]
    pca = np.asarray(sim.gdm_pca_rast.values)[:3]
    out = dict(seed=seed, alpha=alpha, alpha_exp=alpha_exp, S=S, fits=fits,
               pca=pca, runtime=time.time() - t0)
    with open(cache, 'wb') as f:
        pickle.dump(out, f)
    print(f"rep {rep} (seed {seed}) done in {out['runtime']:.0f} s")
    return out


###########
# METRICS
###########
def obs_ranges(env):
    """each layer's occupied environmental range, (min, max), on the landscape"""
    return [(float(e.min()), float(e.max())) for e in env]


def rise(x, y, lo, hi):
    """height a curve gains between x = lo and x = hi"""
    return np.interp(hi, x, y) - np.interp(lo, x, y)


def shape_recovery(fenvs, fits, ranges):
    """
    Compare fitted to input f(Env) curves, per layer, over the environmental
    range each layer actually occupies on the landscape.

    Each curve's height is measured only over its layer's occupied range
    [lo, hi] (beyond it, GDM's fit is pure extrapolation, with no data behind
    it), then divided by the sum of those heights across layers, so each curve
    is expressed as its share of summed height. That removes the arbitrary
    overall scale (GDM's fitted ecological distances are not in the input's
    units) while keeping layers' relative importance comparable.
    Returns per-layer RMSE (fitted points within [lo, hi], both curves anchored
    to 0 at lo) and input/fitted shares.
    """
    h_in = [rise(f.x, f.y, lo, hi) for f, (lo, hi) in zip(fenvs, ranges)]
    h_fit = [rise(xf, yf, lo, hi) for (xf, yf), (lo, hi) in zip(fits, ranges)]
    tot_in, tot_fit = sum(h_in), sum(h_fit)
    assert tot_fit > 0, "GDM fitted all-flat curves over the occupied ranges"
    rmse = []
    for f, (xf, yf), (lo, hi) in zip(fenvs, fits, ranges):
        m = (xf >= lo) & (xf <= hi)
        y_in = (np.interp(xf[m], f.x, f.y) - np.interp(lo, f.x, f.y)) / tot_in
        y_fit = (yf[m] - np.interp(lo, xf, yf)) / tot_fit
        rmse.append(np.sqrt(np.mean((y_fit - y_in) ** 2)))
    return (np.array(rmse), np.array(h_in) / tot_in, np.array(h_fit) / tot_fit)


def loglog_fit(A, S):
    """OLS of log10 S on log10 A; returns (z, log10 c, R^2)"""
    lx, ly = np.log10(A), np.log10(S)
    z, b = np.polyfit(lx, ly, 1)
    r2 = 1 - np.sum((ly - (z * lx + b)) ** 2) / np.sum((ly - ly.mean()) ** 2)
    return z, b, r2


##########
# FIGURE
##########
def plot(fenvs, env, reps, rmse, ranges):
    fig = plt.figure(figsize=(C.WIDTH_DOUBLE, 141 * C.MM))
    # NOTE: the gap below the top row is about half the gap between the lower
    #       two rows (DETH, 2026-12-18): an outer 2-row grid (top row | lower
    #       block, height ratio 1 : 2.55) holding the two inner grids
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1, 2.55], hspace=0.15,
                     top=0.95, bottom=0.08, left=0.08, right=0.93)
    g_top = outer[0].subgridspec(1, 4, wspace=0.35)
    g_bot = outer[1].subgridspec(2, 4, hspace=0.55, wspace=0.35)

    # a. environmental layers (north-up; row 0 = north), each on its spline's
    #    full x-range, so a layer occupying only part of it is visibly paler/
    #    darker-limited (e.g., e_2 never above 0.9)
    for k in range(3):
        ax = fig.add_subplot(g_top[0, k])
        im = ax.imshow(env[k], cmap=C.E_CMAPS[k], interpolation='nearest',
                       vmin=fenvs[k]._x_min, vmax=fenvs[k]._x_max)
        C.map_axis(ax)
        C.e_title(ax, k)
        C.cbar_left(fig, im, ax)
        if k == 0:
            C.panel_label(ax, 'a', '')
    # b. richness map, replicate 0
    ax = fig.add_subplot(g_top[0, 3])
    im = ax.imshow(reps[0]['alpha'].reshape(C.DIMS), cmap=C.ALPHA_CMAP,
                   interpolation='nearest')
    C.map_axis(ax)
    C.panel_label(ax, 'b', 'richness (α)')
    C.cbar_right(fig, im, ax)

    # c. input vs GDM-fitted f(Env), each as share of summed height over the
    #    occupied ranges (as scored)
    # NOTE: line style = input (solid) vs fit (dotted), in every figure; the
    #       grey box alone marks extrapolation (no data there) (DETH, 2026-12-16)
    h_in = [rise(f.x, f.y, lo, hi) for f, (lo, hi) in zip(fenvs, ranges)]
    tot_in = sum(h_in)
    for k in range(3):
        ax = fig.add_subplot(g_bot[0, k])
        f, (lo, hi) = fenvs[k], ranges[k]
        y_lo = np.interp(lo, f.x, f.y)
        # subtle grey box behind any unoccupied (extrapolated) stretch of
        # E-space, as tall as the (trimmed) y-axis
        ax.set_ylim(0, 0.75)
        y_top = max(t for t in ax.get_yticks() if t <= 0.75)
        for a, b in ((f._x_min, lo), (hi, f._x_max)):
            if b - a > 1e-9:
                ax.fill_between([a, b], 0, y_top, color=C.LIGHT, alpha=0.2,
                                lw=0, zorder=0)
        for r in reps:
            tot_fit = sum(rise(xf, yf, l, h) for (xf, yf), (l, h) in zip(r['fits'], ranges))
            xf, yf = r['fits'][k]
            # NOTE: both curves anchored to 0 at the occupied range's low end
            #       (same anchoring as the RMSE), so the eye compares shapes
            ax.plot(xf, (yf - np.interp(lo, xf, yf)) / tot_fit,
                    color=C.MID, lw=0.6, ls=':')
        ax.plot(f.x, (f.y - y_lo) / tot_in, color=C.E_COLS[k], lw=1.2)
        ax.set_ylim(0, 0.75)
        ax.set_xlabel(rf"$e_{k + 1}$")
        if k == 0:
            ax.set_ylabel('f(Env), share of summed height')
            C.panel_label(ax, 'c', '')
        # NOTE: metric text sits inside the plot area, so it doesn't read as a title
        ax.text(0.04, 0.78, f"RMSE {rmse[k]:.3f}", transform=ax.transAxes,
                color=C.MID, fontsize=6, va='top')
        C.despine(ax)
    # d. GDM-transformed environment, first 3 PCs as RGB, replicate 0
    ax = fig.add_subplot(g_bot[0, 3])
    rgb = np.moveaxis(reps[0]['pca'], 0, -1)
    ax.imshow(np.clip(rgb, 0, 1), interpolation='nearest')
    C.map_axis(ax)
    C.panel_label(ax, 'd', 'top 3 GDM PCs\n(RGB colour-composite)')

    # e. species-area relationship
    ax = fig.add_subplot(g_bot[1, :2])
    A = np.array(SAR_SIDES) ** 2
    for r in reps:
        ax.plot(A, r['S'], 'o', ms=2, color=C.MID, mfc='none', mew=0.5)
    S_mean = np.mean([r['S'] for r in reps], axis=0)
    z, b, r2 = loglog_fit(A, S_mean)
    ax.plot(A, 10 ** b * A ** z, color=C.DARK, lw=0.8)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('area (cells)'); ax.set_ylabel('species richness')
    ax.text(0.06, 0.85, rf"$S \propto A^{{{z:.2f}}}$, R² = {r2:.3f}",
            transform=ax.transAxes, color=C.MID, fontsize=6, va='top')
    C.panel_label(ax, 'e', 'species–area relationship (SAR)')
    C.despine(ax)
    # f. observed vs expected alpha (all replicates pooled)
    ax = fig.add_subplot(g_bot[1, 2:])
    a_obs = np.concatenate([r['alpha'] for r in reps])
    a_exp = np.concatenate([r['alpha_exp'] for r in reps])
    ax.hexbin(a_exp, a_obs, gridsize=40, cmap=C.HEX_CMAP, mincnt=1,
              bins='log', edgecolors='black', linewidths=0.15)
    lim = [0, max(a_obs.max(), a_exp.max())]
    # 1:1 line (black, so it stays visible over the densest hexes)
    ax.plot(lim, lim, color='black', lw=0.8)
    ax.set_xlabel('expected α (Σ presence prob.)'); ax.set_ylabel('observed α')
    C.panel_label(ax, 'f', r'observed vs. expected $\alpha$')
    C.despine(ax)
    return fig


########
# MAIN
########
if __name__ == '__main__':
    t_all = time.time()
    print(f"A1 scenario: {SCENARIO} {SC} (tag {TAG})")
    fenvs = C.make_fenvs()
    env = C.make_env(fenvs)
    ranges = obs_ranges(env)
    weights = flattening_weights(fenvs, env) if SC.get('weights') == 'flatten' else None
    reps = [run_rep(r, fenvs, env, weights) for r in range(N_REPS)]

    # metrics, per replicate, then summarized across replicates
    rec = [shape_recovery(fenvs, r['fits'], ranges) for r in reps]
    rmse = np.mean([x[0] for x in rec], axis=0)
    share_in = rec[0][1]
    share_fit = np.mean([x[2] for x in rec], axis=0)
    A = np.array(SAR_SIDES) ** 2
    sar = np.array([loglog_fit(A, r['S']) for r in reps])
    a_obs = np.concatenate([r['alpha'] for r in reps])
    a_exp = np.concatenate([r['alpha_exp'] for r in reps])
    alpha_r = np.corrcoef(a_obs, a_exp)[0, 1]

    # result keys from the f(Env) spec names (LaTeX macro names can't have '-')
    names = [n.replace('-', '') for n in C.FENV_SPECS]
    a_min = np.array([r['alpha'].min() for r in reps])
    res = dict(gamma=SC.get('gamma', GAMMA), nsites=N_SITES, nreps=N_REPS,
               nichesmedian=SC.get('niche_s_median', NICHE_S_MEDIAN),
               alphamin=a_min.mean(), alphapctten=np.percentile(a_obs, 10),
               alphafraclowten=np.mean(a_obs < 10),
               sarz=sar[:, 0].mean(), sarzsd=sar[:, 0].std(ddof=1),
               sarrsq=sar[:, 2].mean(),
               alphar=alpha_r, alphabias=np.mean(a_obs - a_exp),
               alphamean=a_obs.mean(),
               runtime=np.mean([r['runtime'] for r in reps]))
    for k, n in enumerate(names):
        res[f"rmse{n}"] = rmse[k]
        res[f"sharein{n}"] = share_in[k]
        res[f"sharefit{n}"] = share_fit[k]
    for k, v in res.items():
        print(f"  {k}: {v}")
    C.write_results(res, TAG + C.RUN_SUFFIX)

    fig = plot(fenvs, env, reps, rmse, ranges)
    C.save_fig(fig, f"fig_{TAG}_validation{C.RUN_SUFFIX}")
    print(f"total runtime: {time.time() - t_all:.0f} s")
