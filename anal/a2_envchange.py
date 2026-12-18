"""
A2: environmental change.

Re-creates the TERN-symposium analysis at 100 x 100: simulate communities,
then shift one environmental layer (e_2) upward into the part of its f(Env)
range the landscape did not yet occupy (like a warming gradient), re-simulate
communities with species' niches held fixed, and compare before vs after:
  - alpha richness (maps and their difference);
  - one species' range shift (expected presence probability, plus observed
    presences);
  - range-size changes across all species;
  - GDM fitted to a census before vs after, against the true f(Env).

Writes: pub/figs/fig_a2_envchange.{pdf,png}, pub/results/a2.tex
Run from the repo root: python anal/a2_envchange.py
"""
import time
import pickle
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import TwoSlopeNorm

import common as C
# NOTE: same species/community settings and helpers as A1, imported so they
#       cannot drift (A1's base scenario: uniform niche-centre weights)
from common import NICHE_S_MEDIAN, NICHE_S_LOGSD, NICHE_S_MIN, MAX_LAMBDA
from a1_validation import (GAMMA, N_SITES, GDM_IMPL, GDM_DATA_TYPE,
                           presence_matrix, obs_ranges, rise)
from lovebirds.main import Sim


#####################
# BEHAVIORAL PARAMS #
#####################
# layer to change: 1 = e_2 (gently concave f(Env))
# NOTE: e_2 starts on 0-0.9 of its spline's [0, 1] range (common.ENV_RANGES),
#       so the shift moves it into environmental space that is defined by its
#       f(Env) but not yet occupied (DETH, 2026-12-16)
CHANGE_LYR = 1
# NOTE: additive shift: every cell's e_2 value rises by 0.1, so 0-0.9 -> 0.1-1
#       (DETH, 2026-12-16; a 0.25 shift emptied the landscape's core of
#       species, with or without an open species pool)
SHIFT = 0.1
# NOTE: one seed for the first draft (replicates later, as in A1)
SEED = C.SEED
OVERWRITE_CACHE = False
# NOTE: model version in the cache filename, so caches from earlier niche
#       models / splines / change scenarios can never be reloaded by mistake
MODEL_VERSION = f"{C.MODEL_VERSION}_shift"
TAG = 'a2'


def expected_P(sim):
    """(n_cells, gamma) matrix of presence probabilities under sim's current env"""
    site_env = np.stack([e.ravel() for e in sim.env], axis=1)
    return sim._pres_probs(site_env)


def census_gdm(sim, sites, label):
    """perfect census at `sites`, GDM fit; returns the fitted (x, y) curves"""
    census = sim.sim_obs(scheme='perfect', survey_sites=sites)
    stem = C.CACHE_DIR / f"{TAG}_{label}"
    sim.run_GDM(surveys=census, gdm_data_type=GDM_DATA_TYPE,
                implementation=GDM_IMPL,
                site_survey_filepath=f"{stem}_sites.csv",
                env_rast_filepath=f"{stem}_env.tif",
                fits_filepath=f"{stem}_fits.csv",
                pca_rast_filepath=f"{stem}_pca.tif",
                delete_intermed_files=True)
    return [(np.asarray(f.x_gdm_fit), np.asarray(f.y_gdm_fit)) for f in sim.fenvs]


def run(fenvs, env):
    """simulate before and after (or load from cache)"""
    # NOTE: gamma, median s, and pool openness in the filename, so a cache
    #       can't be reused after any of them changes
    cache = C.CACHE_DIR / (f"{TAG}_{MODEL_VERSION}_g{GAMMA}_s{NICHE_S_MEDIAN}"
                           f"_p{C.MIN_NICHE_OVERLAP:g}_{C.LANDSCAPE_TAG}"
                           f"_shift{SHIFT:g}.pkl")
    if cache.is_file() and not OVERWRITE_CACHE:
        with open(cache, 'rb') as f:
            return pickle.load(f)
    t0 = time.time()
    out = {}
    # STEP 1: before
    sim = Sim(env=env, fenvs=fenvs, gamma=GAMMA,
              niche_s_median=NICHE_S_MEDIAN, niche_s_logsd=NICHE_S_LOGSD,
              niche_s_min=NICHE_S_MIN, min_niche_overlap=C.MIN_NICHE_OVERLAP,
              max_poisson_lambda_across_spp=MAX_LAMBDA, seed=SEED, timeit=False)
    # NOTE: the same survey sites before and after, so differences reflect
    #       community change, not resampling
    sites = sim.draw_survey_sites(N_SITES, replace=False, seed=SEED)
    # every species' niche centre and width s per layer (f units), for the
    # niche inset; fixed through the change, so stored once
    out['centres'], out['widths'], _ = sim._niche_arrays()
    out['Z0'] = presence_matrix(sim)
    out['P0'] = expected_P(sim)
    out['fits0'] = census_gdm(sim, sites, 'before')
    # STEP 2: environmental change, then after
    # NOTE: update_env keeps species' niches fixed; it raises if any shifted
    #       value leaves the f(Env)'s defined range
    env1 = [e.copy() for e in env]
    env1[CHANGE_LYR] = env1[CHANGE_LYR] + SHIFT
    sim.update_env(env1)
    out['env1'] = env1
    out['Z1'] = presence_matrix(sim)
    out['P1'] = expected_P(sim)
    out['fits1'] = census_gdm(sim, sites, 'after')
    out['runtime'] = time.time() - t0
    with open(cache, 'wb') as f:
        pickle.dump(out, f)
    print(f"A2 simulated in {out['runtime']:.0f} s")
    return out


def range_change(o):
    """
    per-species log2 change in expected range size (occupied cells)
    NOTE: log2 ratio, so doubling and halving are symmetric around 0; ranges
          floored at 1 expected cell, and only species with >= 1 expected cell
          before are kept, so near-vanishing ranges (e.g., 1e-20 cells) can't
          produce meaningless ratios (a lost species scores -log2(range before))
    """
    rs0, rs1 = o['P0'].sum(0), o['P1'].sum(0)
    ok = rs0 >= 1
    lr = np.log2(np.maximum(rs1[ok], 1) / rs0[ok])
    return ok, lr


def observed_change(o, ok):
    """
    per-species log2 change in observed range size (occupied cells), for the
    species range_change keeps
    NOTE: same floor as the expected change (>= 1 cell after); species with 0
          observed cells before can't have a ratio and are dropped, and counted
    """
    n0, n1 = o['Z0'].sum(0)[ok], o['Z1'].sum(0)[ok]
    has = n0 >= 1
    print(f"  observed range change: {np.sum(~has)} of {len(has)} species "
          f"with 0 observed cells before (dropped from panel h)")
    return has, np.log2(np.maximum(n1[has], 1) / n0[has])


def plot(fenvs, env, o, focal, decliner):
    fig = plt.figure(figsize=(C.WIDTH_DOUBLE, 140 * C.MM))
    # NOTE: 3 plot rows with 2 empty spacer rows between them (hspace 0), so
    #       each vertical gap is sized on its own
    gs = GridSpec(5, 1, figure=fig, hspace=0,
                  height_ratios=[0.8, 0.2, 0.9, 0.5, 1.1],
                  top=0.96, bottom=0.1, left=0.09, right=0.93)
    gs = [gs[0], gs[2], gs[4]]
    # NOTE: rows are built from map columns plus empty spacer columns (wspace
    #       0), so each gap can be sized for what sits in it: a short gap for
    #       a before -> after arrow, wider gaps for colorbars
    # row 1: e_2 before -> after | richness before -> after, Δα
    g0 = gs[0].subgridspec(1, 10, wspace=0, width_ratios=[
        1, 0.22, 1, 0.3, 1, 0.22, 1, 0.55, 1, 0.4])
    # row 2: niches | species 1 before, after | species 2 before, after
    g1 = gs[1].subgridspec(1, 10, wspace=0, width_ratios=[
        1.3, 0.45, 1, 0.22, 1, 0.3, 1, 0.22, 1, 0.4])
    g2 = gs[2].subgridspec(1, 3, wspace=0.45)
    dims = C.DIMS
    k = CHANGE_LYR
    f = fenvs[k]
    # NOTE: gains blue, losses red, everywhere in this figure (DETH,
    #       2026-12-16): the flipped coolwarm map, and its two ends for the
    #       expanding and the declining species
    cmap_d = 'coolwarm_r'
    BLUE = mpl.colors.to_hex(mpl.colormaps['coolwarm'](0.08))
    RED = mpl.colors.to_hex(mpl.colormaps['coolwarm'](0.92))

    def map_pair(specs, a, b, cmap, letter, desc, vmin, vmax,
                 tagcol='white', cbar_left=False, e_layer=None, cbar=True,
                 arrow=False):
        """two maps on one shared colour scale, labelled before/after, with an
        optional black arrow from the before map to the after map (change
        through time); returns the axes and the colorbar (or None)"""
        axes, cb = [], None
        for j, (arr, lab) in enumerate(((a, 'before'), (b, 'after'))):
            ax = fig.add_subplot(specs[j])
            im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax,
                           interpolation='nearest')
            C.map_axis(ax)
            # in-map before/after tag (a title would collide with the panel label)
            ax.text(0.03, 0.97, lab, transform=ax.transAxes, fontsize=6,
                    color=tagcol, va='top', gid='pairtag')
            if e_layer is not None:
                C.e_title(ax, e_layer)
            if j == 0:
                if letter:
                    C.panel_label(ax, letter, desc)
                if cbar_left:
                    cb = C.cbar_left(fig, im, ax)
            axes.append(ax)
        if cbar and not cbar_left:
            cb = C.cbar_right(fig, im, axes[-1])
        if arrow:
            # from the before map's right edge to the after map's left edge
            axes[1].annotate('', xy=(0, 0.5), xycoords=axes[1].transAxes,
                             xytext=(1, 0.5), textcoords=axes[0].transAxes,
                             arrowprops=dict(
                                 arrowstyle='-|>,head_length=0.35,head_width=0.18',
                                 color='black', lw=0.9, shrinkA=0, shrinkB=0))
        return axes, cb

    # a. the changed layer, before -> after, on its spline's full x-range
    #    (one colour scale; the same colormap as e_2 in A1)
    map_pair((g0[0, 0], g0[0, 2]), env[k], o['env1'][k], C.E_CMAPS[k], 'a', '',
             f._x_min, f._x_max, tagcol=C.DARK, cbar_left=True, e_layer=k,
             arrow=True)
    # b. richness, before -> after, then the change in richness
    a0 = o['Z0'].sum(1).reshape(dims)
    a1 = o['Z1'].sum(1).reshape(dims)
    _, cb = map_pair((g0[0, 4], g0[0, 6]), a0, a1, C.ALPHA_CMAP, 'b',
                     'richness (α)', 0, max(a0.max(), a1.max()), arrow=True)
    cb.set_label('n species', fontsize=6)
    # NOTE: Δα on a diverging map centred on 0, symmetric limits, for
    #       interpretability
    ax = fig.add_subplot(g0[0, 8])
    d = a1 - a0
    lim = np.abs(d).max()
    im = ax.imshow(d, cmap=cmap_d, norm=TwoSlopeNorm(0, -lim, lim),
                   interpolation='nearest')
    C.map_axis(ax)
    ax.set_title('Δα', fontsize=7, pad=2)
    C.cbar_right(fig, im, ax, ticks=None).set_label('Δn species', fontsize=6)
    # c. the two species' niches along e_2, other layers at their optima:
    #    symmetric (Gaussian) in f units (top), asymmetric in raw e_2 (bottom),
    #    where the spline stretches or squeezes f
    gd = g1[0, 0].subgridspec(2, 1, hspace=0.9)
    ax_f, ax_e = fig.add_subplot(gd[0]), fig.add_subplot(gd[1])
    x = np.linspace(f._x_min, f._x_max, 400)
    fx = f.transform(x)
    # landscape e_2 before (light) and after (mid grey), each scaled to a
    # peak of 1 so it shares the niche curves' 0-1 axis
    bins = np.linspace(f._x_min, f._x_max, 41)
    for vals, col in ((env[k].ravel(), C.LIGHT), (o['env1'][k].ravel(), C.MID)):
        h, _ = np.histogram(vals, bins=bins)
        ax_e.stairs(h / h.max(), bins, color=col, lw=0.6)
    for sp, col in ((focal, BLUE), (decliner, RED)):
        c_k, s_k = o['centres'][sp, k], o['widths'][sp, k]
        ax_f.plot(fx, np.exp(-0.5 * ((fx - c_k) / s_k) ** 2), color=col, lw=0.8)
        ax_e.plot(x, np.exp(-0.5 * ((fx - c_k) / s_k) ** 2), color=col, lw=0.8)
        # direct label just left of the niche's peak (f units), as on the maps
        ax_f.text(c_k - 1.4 * s_k, 0.9, f'sp. {sp}', color=col, fontsize=5.5,
                  ha='right', va='center')
    ax_f.set_xlabel(rf"$f(e_{k + 1})$", labelpad=1)
    ax_e.set_xlabel(rf"$e_{k + 1}$", labelpad=1)
    ax_e.set_xticks([0, 0.5, 1])
    for axn in (ax_f, ax_e):
        axn.set_ylim(0, 1.05)
        axn.set_yticks([0, 1])
        axn.tick_params(labelsize=5)
        C.despine(axn)
    C.panel_label(ax_f, 'c', 'niches')
    # d. the two species: expected presence probability, before vs after
    #    (expander blue, decliner red, named above each pair)
    for specs, sp, col, last in (((g1[0, 2], g1[0, 4]), focal, BLUE, False),
                                 ((g1[0, 6], g1[0, 8]), decliner, RED, True)):
        axs, cb = map_pair(specs, o['P0'][:, sp].reshape(dims),
                           o['P1'][:, sp].reshape(dims), 'viridis',
                           'd' if not last else None, '', 0, 1, cbar=last,
                           arrow=True)
        axs[0].text(1.04, 1.04, f'sp. {sp}', color=col, fontsize=6,
                    ha='center', va='bottom', transform=axs[0].transAxes)
        if cb is not None:
            cb.set_label('P(presence)', fontsize=6)
    # e. GDM fits for the changed layer, before vs after, vs truth
    # NOTE: each fit scored/scaled over its own occupied range (as in A1);
    #       input solid, fits dotted; the grey box marks the stretch the
    #       'after' landscape no longer occupies
    ax = fig.add_subplot(g2[0, 0])
    rng0, rng1 = obs_ranges(env), obs_ranges(o['env1'])
    h_in0 = [rise(fe.x, fe.y, lo, hi) for fe, (lo, hi) in zip(fenvs, rng0)]
    tot_in = sum(h_in0)
    ax.plot(f.x, f.y / tot_in, color=C.E_COLS[k], lw=1.2)
    # colour-matched labels stacked in the empty lower right, below the curves
    # (axes coordinates, so they stay put if the y-range changes)
    for i, (lab, col) in enumerate((('input', C.E_COLS[k]),
                                    ('GDM before', C.MID),
                                    ('GDM after', C.DARK))):
        ax.text(0.6, 0.3 - 0.08 * i, lab, color=col, fontsize=6, va='center',
                transform=ax.transAxes)
    for fits, rng, col in ((o['fits0'], rng0, C.MID), (o['fits1'], rng1, C.DARK)):
        tot_fit = sum(rise(xf, yf, lo, hi) for (xf, yf), (lo, hi) in zip(fits, rng))
        xf, yf = fits[k]
        lo, hi = rng[k]
        # NOTE: anchored to the input's height at the occupied range's low end,
        #       so before/after fits sit on the input curve where their data start
        y = np.interp(lo, f.x, f.y) / tot_in + (yf - np.interp(lo, xf, yf)) / tot_fit
        ax.plot(xf, y, color=col, lw=0.9, ls=':')
    # subtle grey box behind the stretch of E-space the 'after' landscape no
    # longer occupies (as in A1), as tall as the (trimmed) y-axis
    y0, y1 = ax.get_ylim()
    ticks = [t for t in ax.get_yticks() if y0 <= t <= y1]
    for a, b in ((f._x_min, rng1[k][0]), (rng1[k][1], f._x_max)):
        if b - a > 1e-9:
            ax.fill_between([a, b], min(ticks), max(ticks), color=C.LIGHT,
                            alpha=0.2, lw=0, zorder=0)
    ax.set_ylim(y0, y1)
    ax.set_xlabel(rf"$e_{k + 1}$")
    ax.set_ylabel('f(Env), share of summed height')
    C.panel_label(ax, 'e', 'GDM fits')
    C.despine(ax)
    # g. range-size change across species (expected occupied cells), with the
    #    two species marked in their colours
    ax = fig.add_subplot(g2[0, 1])
    ok, lr = range_change(o)
    ids = np.flatnonzero(ok)
    ax.hist(lr, bins=40, color=C.MID)
    ax.axvline(0, color=C.DARK, lw=0.6, ls='--')
    for sp, col in ((focal, BLUE), (decliner, RED)):
        assert ok[sp], f"species {sp} not among the kept species"
        ax.axvline(lr[ids == sp][0], color=col, lw=0.8)
    ax.set_xlabel('range-size change\n(log₂ after/before)')
    ax.set_ylabel('species')
    C.panel_label(ax, 'f', 'all species')
    C.despine(ax)
    # h. expected vs observed range-size change: do simulated ranges move as
    #    their niches' expected area does? (1:1 line in black)
    ax = fig.add_subplot(g2[0, 2])
    has, lo_obs = observed_change(o, ok)
    lr_h, ids_h = lr[has], ids[has]
    ax.plot(lr_h, lo_obs, '.', ms=1.5, mew=0, color=C.MID, alpha=0.6)
    lim = [min(lr_h.min(), lo_obs.min()), max(lr_h.max(), lo_obs.max())]
    ax.plot(lim, lim, color='black', lw=0.6)
    for sp, col in ((focal, BLUE), (decliner, RED)):
        if sp in ids_h:
            i = np.flatnonzero(ids_h == sp)[0]
            ax.plot(lr_h[i], lo_obs[i], 'o', ms=3, color=col, mew=0)
    ax.set_xlabel('expected change (log₂)')
    ax.set_ylabel('observed change (log₂)')
    C.panel_label(ax, 'g', 'expected vs. observed')
    C.despine(ax)
    return fig


if __name__ == '__main__':
    t_all = time.time()
    fenvs = C.make_fenvs()
    env = C.make_env(fenvs)
    o = run(fenvs, env)

    # focal species: the largest expected range expansion (as in TERN)
    # NOTE: among species with a non-trivial range before (>= 50 expected
    #       occupied cells), so the before map isn't empty
    rs0, rs1 = o['P0'].sum(0), o['P1'].sum(0)
    cand = np.flatnonzero(rs0 >= 50)
    assert len(cand) > 0, "no species with >= 50 expected occupied cells"
    focal = int(cand[np.argmax(rs1[cand] - rs0[cand])])
    # second focal species: a random decliner, to pair with the expander
    # NOTE: drawn (seeded) among species with >= 50 expected cells before whose
    #       expected range shrinks, so its before map isn't empty either
    #       (DETH, 2026-12-16)
    cand_d = cand[rs1[cand] < rs0[cand]]
    assert len(cand_d) > 0, "no declining species with >= 50 expected cells"
    decliner = int(np.random.default_rng(SEED).choice(cand_d))
    print(f"  focal species: expander {focal}, decliner {decliner}")

    a0, a1 = o['Z0'].sum(1), o['Z1'].sum(1)
    ok, lr = range_change(o)
    res = dict(shift=SHIFT,
               alphamean0=a0.mean(), alphamean1=a1.mean(),
               pctcellsup=100 * np.mean(a1 > a0),
               pctcellsdown=100 * np.mean(a1 < a0),
               nsppexpand=int(np.sum(lr > 0)), nsppcontract=int(np.sum(lr < 0)),
               focal=focal, focalrange0=rs0[focal], focalrange1=rs1[focal],
               decliner=decliner, declinerrange0=rs0[decliner],
               declinerrange1=rs1[decliner],
               runtime=o['runtime'])
    for key, v in res.items():
        print(f"  {key}: {v}")
    C.write_results(res, TAG + C.RUN_SUFFIX)

    fig = plot(fenvs, env, o, focal, decliner)
    C.save_fig(fig, f"fig_{TAG}_envchange{C.RUN_SUFFIX}")
    print(f"total runtime: {time.time() - t_all:.0f} s")
