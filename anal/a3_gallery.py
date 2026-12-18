"""
A3: the Wet Tropics demo. Communities simulated from a parameterization fitted
to real data (a3_params.py: HAVPlot vascular-plant plots + 3 climate layers),
then analysed as complete censuses and as degraded observation data sets.

Top half (census, as in A1):
  climate layers (TXM, PTA, TNM) | simulated alpha
  real-data GDM curves (bold) vs. GDMs fitted to simulated censuses (thin,
  dotted; 5 simulations x 5 fits) | GDM RGB composite
Bottom half (columns = sampling schemes; rows = sample map, GDM RGB):
  random survey sites at 50% effort | same sites at 5% effort |
  presence-only records at random points | presence-only records at the
  real ALA record locations (same number of records)
  then each scheme's fitted curves vs. the inputs

Writes: pub/figs/fig_a3_gallery.{pdf,png}, pub/results/a3.tex
Run from the repo root: python anal/a3_gallery.py (after anal/a3_params.py)
"""
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from lovebirds import Sim
import common as C
from common import NICHE_S_LOGSD, NICHE_S_MIN, MAX_LAMBDA
from a1_validation import rise, shape_recovery


#####################
# BEHAVIORAL PARAMS #
#####################
LYR_NAMES = ['TXM', 'PTA', 'TNM']   # R, G, B (as in a3_params.py)
SEED = C.SEED
# NOTE: 5 simulations x 5 GDM fits each, to separate simulation noise
#       (between simulations) from site-sampling noise (within) (DETH, 2026-12-16)
N_SIMS = 5
N_FITS = 5
# NOTE: sites per GDM fit = number of real vascular-plant plots the
#       parameterization was fitted to, so real and simulated GDMs share n
N_SITES = 1889
# NOTE: census GDMs use presence/absence (Sorensen), like the real-data GDM,
#       so bold and dotted curves are the same kind of fit
CENSUS_DATA_TYPE = 'pres'
# survey columns: abundance-absence surveys at these efforts
EFFORTS = [0.5, 0.05]
# real presence-only record locations: ALA vascular-plant records clipped to
# the Wet Tropics (a colleague's 2026-11-18 export, 'clean habitat plus
# uncertain'); only the coordinates are used
# NOTE: the random presence-only column draws the same number of records as
#       the ALA records kept, so the two columns differ only in where the
#       records fall (DETH, 2026-12-18)
ALA_PATH = (C.REPO_DIR / 'anal' / 'wet_tropics_data' /
            'north-qld-clipped-ala_vas_2026-11-18_clean_habitat_plus_uncertain.csv')
# NOTE: presence-only records are drawn in chunks, to cap the memory of the
#       wide intermediate table inside sim_obs
PO_CHUNK = 5000
OVERWRITE_CACHE = False
TAG = 'a3'


##########
# HELPERS
##########
def make_sim(p, seed):
    """an A3 Sim from the a3_params.py parameterization"""
    return Sim(env=p['env'], fenvs=p['fenvs'], gamma=p['gamma'],
               niche_s_median=p['s_med'], niche_s_logsd=p['s_logsd'],
               niche_s_min=NICHE_S_MIN, niche_centre_weights=p['weights'],
               min_niche_overlap=C.MIN_NICHE_OVERLAP,
               max_poisson_lambda_across_spp=MAX_LAMBDA, seed=seed, timeit=False)


def cache_stem(p):
    """cache-name prefix carrying the model version, pool openness, and the
    MIN_PRES behind the niche-width parameterization, so caches from other
    niche models, pools, or parameterizations can't be reloaded by mistake"""
    return f"{TAG}_{C.MODEL_VERSION}_p{C.MIN_NICHE_OVERLAP:g}_mp{p['min_pres']}"


def occupied_ranges(env):
    """each layer's (min, max) over the study area (NaN = outside)"""
    return [(float(np.nanmin(e)), float(np.nanmax(e))) for e in env]


def gdm(sim, surveys, data_type, label):
    """fit GDM; return per-layer (x, y) curves and the (nrow, ncol, 3) PC RGB"""
    stem = C.CACHE_DIR / f"{TAG}_{label}"
    fits, _ = sim.run_GDM(surveys=surveys, gdm_data_type=data_type,
                          implementation='py',
                          site_survey_filepath=f"{stem}_sites.csv",
                          env_rast_filepath=f"{stem}_env.tif",
                          fits_filepath=f"{stem}_fits.csv",
                          pca_rast_filepath=f"{stem}_pca.tif",
                          delete_intermed_files=True)
    curves = [(fits[f'x.env_rast_{k + 1}'].values, fits[f'y.env_rast_{k + 1}'].values)
              for k in range(len(LYR_NAMES))]
    rgb = np.moveaxis(np.asarray(sim.gdm_pca_rast.values)[:3], 0, -1)
    return curves, rgb


def pooled_cells(sim, pts):
    """
    presence-only records -> one presence/absence row per sampled cell
    NOTE: as in real presence-only use, a species not recorded in a sampled
          cell is treated as absent there
    """
    M = np.zeros((sim.n_sites, sim.gamma), dtype=np.int8)
    for i in range(0, len(pts), PO_CHUNK):
        recs = sim.sim_obs(scheme='sample', survey_sites=pts[i:i + PO_CHUNK],
                           effort=None, abund=False, absen=False)
        rows, cols = sim._xy_to_rc(recs[['x', 'y']].values)
        M[rows * sim._dims[1] + cols, recs['spp'].values.astype(int)] = 1
    return M


def cell_table(sim, M, cells):
    """site-by-species table (site, x, y, spp...) for the given cells"""
    xy = np.asarray(sim.sites)[cells]
    df = pd.DataFrame(M[cells], columns=[f'spp{i}' for i in range(M.shape[1])])
    df.insert(0, 'y', xy[:, 1]); df.insert(0, 'x', xy[:, 0])
    df.insert(0, 'site', np.arange(len(cells)))
    return df


##########
# RUNS
##########
def run_census(p, r):
    """simulation r: alpha map, and N_FITS census GDMs on random land cells"""
    cache = C.CACHE_DIR / f"{cache_stem(p)}_census_sim{r}.pkl"
    if cache.is_file() and not OVERWRITE_CACHE:
        with open(cache, 'rb') as f:
            return pickle.load(f)
    sim = make_sim(p, SEED + r)
    alpha = np.array([len(c) for c in sim.comms], dtype=float).reshape(sim._dims)
    alpha[~sim.mask] = np.nan
    census = sim.sim_obs(scheme='perfect', abund=False, absen=True)
    out = dict(alpha=alpha, fits=[], rgb=None)
    for j in range(N_FITS):
        # NOTE: a different random set of land cells for each fit
        rng = np.random.default_rng([SEED, r, j])
        rows = np.sort(rng.choice(len(census), N_SITES, replace=False))
        curves, rgb = gdm(sim, census.iloc[rows].reset_index(drop=True),
                          CENSUS_DATA_TYPE, f"census_s{r}_f{j}")
        out['fits'].append(curves)
        if j == 0:
            out['rgb'] = rgb
        print(f"  sim {r}, fit {j} done")
    with open(cache, 'wb') as f:
        pickle.dump(out, f)
    return out


def ala_points(p, mask):
    """
    ALA record locations -> (x, y) coordinates on the simulation grid
    Sim's convention: x counts columns from the grid's left (west) edge, y
    counts rows up from its bottom (south) edge, so a record keeps its
    position within its cell (e.g., a record at the centre of the top-left
    cell of a 7-row grid lands at (0.5, 6.5))
    NOTE: records outside the grid or on a non-land cell can't be sampled
          from the simulated communities, so they are dropped, and counted
    """
    d = pd.read_csv(ALA_PATH, usecols=['decimalLongitude', 'decimalLatitude'])
    assert d.notna().all().all(), f"NaN coordinates in {ALA_PATH.name}"
    lon, lat = np.asarray(p['grid_lon']), np.asarray(p['grid_lat'])
    nrow, ncol = mask.shape
    assert len(lon) == ncol and len(lat) == nrow, (len(lon), len(lat), mask.shape)
    # cell sizes; columns run west to east, rows north to south
    dx, dy = lon[1] - lon[0], lat[0] - lat[1]
    assert dx > 0 and dy > 0, f"unexpected grid orientation (dx {dx}, dy {dy})"
    x = (d['decimalLongitude'].values - (lon[0] - dx / 2)) / dx
    y = (d['decimalLatitude'].values - (lat[-1] - dy / 2)) / dy
    inside = (x >= 0) & (x < ncol) & (y >= 0) & (y < nrow)
    x, y = x[inside], y[inside]
    on_land = mask[nrow - 1 - np.floor(y).astype(int), np.floor(x).astype(int)]
    print(f"  ALA: {len(d)} records; {np.sum(~inside)} outside the grid and "
          f"{np.sum(~on_land)} on non-land cells (dropped); {on_land.sum()} kept")
    return np.stack([x[on_land], y[on_land]], axis=1)


def run_schemes(p):
    """the 4 sampling schemes, on simulation 0"""
    cache = C.CACHE_DIR / f"{cache_stem(p)}_ala_schemes.pkl"
    if cache.is_file() and not OVERWRITE_CACHE:
        with open(cache, 'rb') as f:
            return pickle.load(f)
    sim = make_sim(p, SEED)
    out = {}
    # columns 1-2: the same random survey sites, two efforts
    # NOTE: one site per cell (no replacement), spatially random over land
    sites = sim.draw_survey_sites(N_SITES, replace=False, seed=SEED)
    for eff in EFFORTS:
        obs = sim.sim_obs(scheme='sample', survey_sites=sites, effort=eff,
                          abund=True, absen=True)
        curves, rgb = gdm(sim, obs, 'abun', f"effort{eff}")
        out[f'{int(eff * 100)}% effort'] = dict(pts=sites, curves=curves, rgb=rgb)
    # columns 3-4: presence-only records at random points vs. at the real ALA
    #              record locations (as many random records as ALA records)
    mask = np.all(np.isfinite(np.asarray(p['env'])), axis=0)
    ala = ala_points(p, mask)
    rand = np.asarray(sim.draw_survey_sites(len(ala), replace=True, seed=SEED + 1))
    po = {'presence-only, random': rand, 'presence-only, ALA': ala}
    Ms = {label: pooled_cells(sim, pts) for label, pts in po.items()}
    samp = {label: np.flatnonzero(M.any(axis=1)) for label, M in Ms.items()}
    # NOTE: both presence-only GDMs fit the same number of cells, the fewer of
    #       the two columns' record-bearing cells (ALA's, in practice: 1,275 vs
    #       7,008), capped at N_SITES (all ~7k would mean ~25M site pairs), so
    #       the columns differ only in where the records fall (apples to
    #       apples; DETH, 2026-12-18)
    n_gdm = min(N_SITES, *(len(s) for s in samp.values()))
    print(f"  presence-only GDMs: {n_gdm} cells each")
    for label, pts in po.items():
        M, sampled = Ms[label], samp[label]
        rng = np.random.default_rng([SEED, 99])
        cells = np.sort(rng.choice(sampled, n_gdm, replace=False))
        curves, rgb = gdm(sim, cell_table(sim, M, cells), 'pres',
                          label.replace(', ', '_').replace('-', ''))
        out[label] = dict(pts=pts, curves=curves, rgb=rgb,
                          n_cells_sampled=len(sampled))
        print(f"  {label}: {len(sampled)} cells with records")
    with open(cache, 'wb') as f:
        pickle.dump(out, f)
    return out


##########
# FIGURE
##########
def rgb_map(ax, rgb, mask):
    """GDM RGB composite, white outside the study area"""
    ax.imshow(np.where(mask[..., None], np.clip(np.nan_to_num(rgb), 0, 1), 1),
              interpolation='nearest')
    C.map_axis(ax)


def align_rgb(ref, rgb, mask):
    """
    reorder and sign-flip rgb's 3 channels (PCs) to best match ref's
    Each GDM's PCs come out in arbitrary order and sign, so two fits with the
    same spatial structure can get entirely different colours. This tries all
    6 orders x 8 sign patterns and keeps the one whose channels correlate best,
    summed over channels, with ref's (over land cells). Each channel is
    min-max scaled to 0-1, so flipping a PC's sign is 1 - channel.
    """
    from itertools import permutations, product
    r = np.nan_to_num(ref[mask])
    best, best_score = rgb, -np.inf
    for order in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            cand = np.stack([rgb[..., o] if s == 1 else 1 - rgb[..., o]
                             for o, s in zip(order, signs)], axis=-1)
            c = np.nan_to_num(cand[mask])
            score = sum(np.corrcoef(r[:, i], c[:, i])[0, 1] for i in range(3))
            if score > best_score:
                best, best_score = cand, score
    return best


def share_curves(curves, ranges):
    """
    each layer's (x, y) curve cut to its occupied range and anchored to 0 at
    the range's low end, as a share of the summed height over all layers'
    occupied ranges (as scored in shape_recovery)
    """
    tot = sum(rise(x, y, lo, hi) for (x, y), (lo, hi) in zip(curves, ranges))
    out = []
    for (x, y), (lo, hi) in zip(curves, ranges):
        x, y = np.asarray(x), np.asarray(y)
        m = (x >= lo) & (x <= hi)
        out.append((x[m], (y[m] - np.interp(lo, x, y)) / tot))
    return out


def plot(p, census, schemes, ranges, mask):
    fenvs, env = p['fenvs'], p['env']
    nrow, ncol = mask.shape
    # NOTE: 225 mm = the maximum print height (my figure defaults)
    fig = plt.figure(figsize=(C.WIDTH_DOUBLE, 225 * C.MM))
    # NOTE: 5 plot rows with empty spacer rows between them (hspace 0), so
    #       each gap is sized on its own: rows a-b and c-d close together; a
    #       clear gap; then rows e-g packed tight, to read as one grid
    #       (DETH, 2026-12-18)
    gs = GridSpec(9, 4, figure=fig, hspace=0, wspace=0.35,
                  height_ratios=[1, 0.2, 1, 0.9, 1, 0.08, 1, 0.22, 0.75],
                  top=0.94, bottom=0.05, left=0.1, right=0.93)
    # the plot rows' indices in gs
    R = [0, 2, 4, 6, 8]
    # meta-headers, flush left: community simulation (rows a-d) at the top;
    # observation simulation in the spacer above rows e-g (in its lower part,
    # clear of panel c's x-axis labels)
    meta = dict(fontsize=9, fontweight='bold', color=C.DARK, ha='left',
                va='center')
    fig.text(0.01, 0.975, 'Community simulation', **meta)
    sp = gs[R[1] + 1, :].get_position(fig)
    fig.text(0.01, sp.y0 + 0.4 * sp.height, 'Observation simulation', **meta)
    # column titles for the 4 sampling schemes (keys are cache labels)
    # NOTE: presence-only titles carry their record counts (DETH, 2026-12-19);
    #       the random column draws as many points as there are ALA records
    n_rand = len(schemes['presence-only, random']['pts'])
    n_ala = len(schemes['presence-only, ALA']['pts'])
    titles = {'50% effort': 'census data,\n50% effort',
              '5% effort': 'census data,\n5% effort',
              'presence-only, random': f'presence-only,\n{n_rand:,} random points',
              'presence-only, ALA': f'presence-only,\n{n_ala:,} ALA records'}
    # every curve as a share of summed height over the occupied ranges (as
    # scored), computed up front so all curve panels can share one y-axis
    inp = share_curves([(f.x, f.y) for f in fenvs], ranges)
    cen = [share_curves(cv, ranges) for c in census for cv in c['fits']]
    sch = {lab: share_curves(s['curves'], ranges) for lab, s in schemes.items()}
    ymax = max(y.max() for cs in [inp, *cen, *sch.values()] for _, y in cs)
    ylim = (0, 1.05 * ymax)
    # every RGB composite aligned to the census fit's PCs (order and sign)
    ref_rgb = census[0]['rgb']
    # a. climate layers, in their own units
    for k in range(3):
        ax = fig.add_subplot(gs[R[0], k])
        lo, hi = ranges[k]
        im = ax.imshow(env[k], cmap=C.E_CMAPS[k], interpolation='nearest',
                       vmin=lo, vmax=hi)
        C.map_axis(ax)
        ax.set_title(LYR_NAMES[k], color=C.E_COLS[k], fontsize=7,
                     fontweight='bold', pad=2)
        C.cbar_left(fig, im, ax, ticks=None)
        if k == 0:
            C.panel_label(ax, 'a', '')
    # b. simulated alpha, simulation 0
    ax = fig.add_subplot(gs[R[0], 3])
    im = ax.imshow(census[0]['alpha'], cmap=C.ALPHA_CMAP, interpolation='nearest')
    C.map_axis(ax)
    C.panel_label(ax, 'b', 'simulated α')
    C.cbar_right(fig, im, ax)
    # c. real-data GDM curves (bold) vs. census GDMs on simulated data (dotted)
    # NOTE: one y-axis across the 3 layers, so heights compare directly; tick
    #       labels only on the first (DETH, 2026-12-16)
    ax0 = None
    for k in range(3):
        ax = fig.add_subplot(gs[R[1], k], sharey=ax0)
        ax0 = ax0 or ax
        for cs in cen:
            ax.plot(*cs[k], color=C.E_COLS[k], lw=0.4, ls=':', alpha=0.8)
        ax.plot(*inp[k], color=C.E_COLS[k], lw=1.6)
        ax.set_ylim(*ylim)
        ax.set_xlabel(LYR_NAMES[k])
        if k == 0:
            ax.set_ylabel('f(Env), share of\nsummed height')
            C.panel_label(ax, 'c', '')
        else:
            ax.tick_params(labelleft=False)
        C.despine(ax)
    # d. GDM RGB composite, simulation 0, fit 0 (the alignment reference)
    ax = fig.add_subplot(gs[R[1], 3])
    rgb_map(ax, ref_rgb, mask)
    C.panel_label(ax, 'd', 'top 3 GDM PCs\n(RGB colour-composite)')
    # e-f. sampling schemes: sample locations, then GDM RGB
    for j, (label, s) in enumerate(schemes.items()):
        ax = fig.add_subplot(gs[R[2], j])
        # land in light grey, sea white, samples as fine black points
        ax.imshow(np.where(mask, 0.85, 1.0), cmap='gray', vmin=0, vmax=1,
                  extent=(0, ncol, 0, nrow), interpolation='nearest')
        pts = np.asarray(s['pts'])
        ax.plot(pts[:, 0], pts[:, 1], '.', ms=0.6, mew=0, color='black')
        C.map_axis(ax)
        ax.set_title(titles[label], fontsize=6, pad=2)
        if j == 0:
            C.panel_label(ax, 'e', '')
        ax = fig.add_subplot(gs[R[3], j])
        rgb_map(ax, align_rgb(ref_rgb, s['rgb'], mask), mask)
        if j == 0:
            C.panel_label(ax, 'f', 'top 3 GDM PCs')
        # g. this scheme's fitted curves (dotted) over the inputs (thin solid),
        #    all 3 layers on one pair of axes, same y-axis as panel c
        # NOTE: x = position within each layer's occupied range, rescaled to
        #       0-1, so the 3 layers (in different units) share one axis
        # NOTE: inputs drawn thin and faint as the reference to read the fits
        #       against (Claude's addition, 2026-12-18)
        ax = fig.add_subplot(gs[R[4], j], sharey=ax0)
        for k, (lo, hi) in enumerate(ranges):
            for (x, y), kw in ((inp[k], dict(lw=0.6, alpha=0.5)),
                               (sch[label][k], dict(lw=0.9, ls=':'))):
                ax.plot((x - lo) / (hi - lo), y, color=C.E_COLS[k], **kw)
        ax.set_ylim(*ylim)
        ax.set_xticks([0, 1])
        ax.set_xlabel('position in range', labelpad=1)
        if j == 0:
            ax.set_ylabel('share of\nsummed height')
            C.panel_label(ax, 'g', 'fitted curves')
        else:
            ax.tick_params(labelleft=False)
        C.despine(ax)
    return fig


if __name__ == '__main__':
    t0 = time.time()
    with open(C.CACHE_DIR / 'a3_params_sim.pkl', 'rb') as f:
        p = pickle.load(f)
    mask = np.all(np.isfinite(np.asarray(p['env'])), axis=0)
    ranges = occupied_ranges(p['env'])
    census = [run_census(p, r) for r in range(N_SIMS)]
    schemes = run_schemes(p)
    # shape recovery of the real-data curves, per fit (as in A1)
    res = dict(nsims=N_SIMS, nfits=N_FITS, nsites=N_SITES, gamma=p['gamma'],
               npo=len(schemes['presence-only, ALA']['pts']))
    rec = [[shape_recovery(p['fenvs'], fit, ranges) for fit in c['fits']]
           for c in census]
    rmse = np.array([[x[0] for x in rs] for rs in rec])       # (sim, fit, layer)
    shares = np.array([[x[2] for x in rs] for rs in rec])
    share_in = rec[0][0][1]
    for k, name in enumerate(LYR_NAMES):
        nm = name.lower()
        res[f'sharein{nm}'] = share_in[k]
        res[f'sharefit{nm}'] = shares[..., k].mean()
        # NOTE: between-simulation SD = SD of per-simulation mean shares;
        #       within-simulation SD = mean SD across a simulation's fits
        res[f'sharesdbetween{nm}'] = shares[..., k].mean(axis=1).std(ddof=1)
        res[f'sharesdwithin{nm}'] = shares[..., k].std(axis=1, ddof=1).mean()
        res[f'rmse{nm}'] = rmse[..., k].mean()
    a = census[0]['alpha']
    res.update(alphamean=np.nanmean(a), alphamin=np.nanmin(a), alphamax=np.nanmax(a))
    for label, s in schemes.items():
        if 'n_cells_sampled' in s:
            res[f"ncells{label.split(', ')[1]}"] = s['n_cells_sampled']
    res['runtime'] = time.time() - t0
    for k, v in res.items():
        print(f"  {k}: {v}")
    C.write_results(res, TAG + C.RUN_SUFFIX)
    fig = plot(p, census, schemes, ranges, mask)
    C.save_fig(fig, f"fig_{TAG}_gallery{C.RUN_SUFFIX}")
    print(f"total runtime: {time.time() - t0:.0f} s")
