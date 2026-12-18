"""
Unit and regression tests for lovebirds' core simulator.

Sections follow the simulation pipeline: f(Env) functions -> presence
probabilities -> species -> latent communities -> observation processes ->
survey-site drawing -> GDM I/O -> environmental change -> persistence/plotting.
"""
import numpy as np
import pandas as pd
import pytest
import rioxarray as rxr
import xarray as xr
from scipy.stats import norm

from lovebirds.main import Sim, fEnv, _pres_prob_matrix
from conftest import SEED, make_env, make_fenvs, make_sim


##########
# f(Env)
##########

def test_fenv_rejects_bad_inputs():
    # unordered knots, wrong number of coefficients, and a negative coefficient
    with pytest.raises(AssertionError):
        fEnv(id=0, knots=[0, 1, 0.5], coeffs=[1, 1, 1, 0])
    with pytest.raises(AssertionError):
        fEnv(id=0, knots=[0, 0.5, 1], coeffs=[1, 1, 0])
    with pytest.raises(AssertionError):
        fEnv(id=0, knots=[0, 0.5, 1], coeffs=[1, -1, 1, 0])


def test_fenv_final_coefficient_sets_top_slope():
    # (DETH, 2026-12-16) the final coefficient is no longer forced to 0:
    # 0 -> flat at the top of the range; > 0 -> still rising there
    flat = fEnv(id=0, knots=[0, 0.5, 1], coeffs=[1, 1, 1, 0])
    rising = fEnv(id=0, knots=[0, 0.5, 1], coeffs=[1, 1, 1, 1])
    # slopes over the last step of the 1000-point evaluation grid (exactly 0
    # only at the top itself, so 'flat' means tiny here, not zero)
    top_slope = lambda f: (f.y[-1] - f.y[-2]) / (f.x[-1] - f.x[-2])
    assert top_slope(flat) < 0.01
    assert top_slope(rising) > 1


def test_fenv_is_monotone():
    for fe in make_fenvs():
        assert np.all(np.diff(fe.y) >= 0)


###########################
# presence probabilities
###########################

@pytest.mark.parametrize("K", [1, 2, 3])
def test_pres_prob_closed_form(K):
    # one site, one species, known standardized distances z_k on each axis
    rng = np.random.default_rng(SEED)
    mus = rng.random((1, K))
    sigmas = rng.uniform(0.1, 0.5, (1, K))
    z = rng.uniform(0, 2, K)
    x = mus + z * sigmas
    # Gaussian hill height, peak 1: exp(-D^2 / 2)
    expected = np.exp(-0.5 * np.sum(z ** 2))
    assert np.isclose(_pres_prob_matrix(x, mus, sigmas)[0, 0], expected)


def test_pres_prob_is_one_at_niche_centre_and_symmetric():
    mus = np.array([[0.3, 0.6, 0.5]])
    sigmas = np.array([[0.1, 0.2, 0.3]])
    assert np.isclose(_pres_prob_matrix(mus, mus, sigmas)[0, 0], 1)
    d = np.array([[0.05, -0.1, 0.2]])
    p_plus = _pres_prob_matrix(mus + d, mus, sigmas)
    p_minus = _pres_prob_matrix(mus - d, mus, sigmas)
    assert np.isclose(p_plus, p_minus)


def test_pres_prob_is_gaussian_bell_when_K_is_1():
    # for one layer, P is the plain bell exp(-z^2 / 2) (no cusp at the centre)
    x = np.array([[0.2], [0.5], [0.9]])
    mus, sigmas = np.array([[0.5]]), np.array([[0.2]])
    z = np.abs(x - mus) / sigmas
    assert np.allclose(_pres_prob_matrix(x, mus, sigmas), np.exp(-0.5 * z ** 2))


def test_pres_prob_unchanged_by_adding_a_layer_at_the_centre():
    # (DETH, 2026-12-17) a layer on which the site sits exactly at the niche
    # centre adds nothing to D^2, so it must not change P (under the old
    # chi2_K tail probability it did: every extra layer widened every niche)
    x = np.array([[0.2], [0.7]])
    mus, sigmas = np.array([[0.5]]), np.array([[0.2]])
    p1 = _pres_prob_matrix(x, mus, sigmas)
    x2 = np.hstack([x, np.full((2, 1), 0.3)])
    p2 = _pres_prob_matrix(x2, np.array([[0.5, 0.3]]), np.array([[0.2, 0.1]]))
    assert np.allclose(p1, p2)


@pytest.mark.parametrize("K", [1, 2, 3, 5])
def test_pres_prob_matches_scipy_mvn_density(K):
    # (DETH, 2026-12-17) independent check of the hard-coded formula: P must be
    # scipy's multivariate normal density (diagonal covariance s^2), divided
    # by its value at the centre, so that the peak is 1
    from scipy.stats import multivariate_normal
    rng = np.random.default_rng(SEED)
    mu = rng.random(K)
    s = rng.uniform(0.1, 0.5, K)
    x = mu + rng.normal(0, 1, (50, K)) * s
    mvn = multivariate_normal(mean=mu, cov=np.diag(s ** 2))
    expected = mvn.pdf(x) / mvn.pdf(mu)
    assert np.allclose(_pres_prob_matrix(x, mu[None], s[None])[:, 0], expected)


def test_pres_prob_matches_histogram_of_numpy_normal_draws():
    # (DETH, 2026-12-17) Monte Carlo check: a fine histogram of many numpy
    # normal draws (mean mu, SD s), rescaled so the bin at the centre is 1,
    # traces the same bell as P
    # NOTE: tolerance 0.02 covers sampling noise at 2e6 draws and 41 bins
    rng = np.random.default_rng(SEED)
    mu, s = 0.4, 0.1
    draws = rng.normal(mu, s, 2_000_000)
    edges = np.linspace(mu - 3 * s, mu + 3 * s, 42)
    dens, _ = np.histogram(draws, bins=edges, density=True)
    mids = (edges[:-1] + edges[1:]) / 2
    # rescale by the true peak density, 1 / (s sqrt(2 pi)), so the peak is 1
    # (averaging the bell over bins 0.15 s wide biases them by only ~0.1%)
    emp = dens * s * np.sqrt(2 * np.pi)
    P = _pres_prob_matrix(mids[:, None], np.array([[mu]]), np.array([[s]]))[:, 0]
    assert np.max(np.abs(emp - P)) < 0.02, np.max(np.abs(emp - P))


##########
# species
##########

def test_niche_widths_respect_floor_without_a_spike():
    # truncated (not clipped) lognormal: all s >= floor, and no pile-up at it;
    # median near niche_s_median (truncation trims only a tiny lower tail)
    sim = make_sim(gamma=2000, niche_s_median=0.1, niche_s_logsd=0.5, niche_s_min=0.05)
    w = np.array([sim.spp[i].niche_width for i in sim.spp])
    assert np.all(w >= 0.05 * (1 - 1e-9))
    assert np.mean(w < 0.05 * 1.01) < 0.01
    assert 0.09 < np.median(w) < 0.12


def test_niche_s_median_is_one_shared_value():
    # (DETH, 2026-12-19) one simulation-wide s distribution: every layer's
    # widths share the same median, and per-layer medians are rejected
    sim = make_sim(gamma=3000, niche_s_median=0.1, niche_s_min=0.01)
    w = np.array([sim.spp[i].niche_width for i in sim.spp])
    assert np.allclose(np.median(w, axis=0), 0.1, rtol=0.1)
    with pytest.raises(AssertionError, match="niche_s_median"):
        make_sim(niche_s_median=[0.05, 0.1, 0.2])


def test_niche_centre_weights_shift_centres_and_validate():
    # weighting only cells where layer 0 > 0.5 should pull niche centres toward
    # high layer-0 values (vs uniform weights); negative weights must raise
    env = make_env()
    w = (env[0] > 0.5).astype(float)
    c0 = lambda sim: np.array([sim.spp[i].niche_centre[0] for i in sim.spp])
    uni = make_sim(gamma=500)
    wtd = make_sim(gamma=500, niche_centre_weights=w)
    assert np.mean(c0(wtd)) > np.mean(c0(uni)) + 0.1
    with pytest.raises(AssertionError, match=">= 0"):
        make_sim(niche_centre_weights=w - 1)


def _all_cells_pres_probs(sim):
    """(n_cells, n_spp) presence probabilities over a Sim's whole landscape"""
    return sim._pres_probs(np.stack([e.ravel() for e in sim.env], axis=1))


@pytest.mark.parametrize("p", [0.05, 0.5])
def test_every_species_reaches_the_landscape(p):
    # (DETH, 2026-12-16) min_niche_overlap = p guarantees every species a
    # presence probability >= p in at least one cell (its anchor cell)
    sim = make_sim(gamma=300, min_niche_overlap=p)
    assert np.all(_all_cells_pres_probs(sim).max(axis=0) >= p - 1e-9)


def test_min_niche_overlap_of_1_centres_niches_on_cells():
    # p = 1: no displacement, so every niche sits exactly on some cell's
    # environment (presence probability 1 there): the closed species pool
    sim = make_sim(gamma=200, min_niche_overlap=1)
    assert np.allclose(_all_cells_pres_probs(sim).max(axis=0), 1)


def test_niche_centres_can_lie_beyond_the_splines():
    # with the default overlap, some species are centred beyond a spline's
    # top or bottom (no native-unit centre there: NaN), yet still reach the
    # landscape
    sim = make_sim(gamma=500)
    raw = np.array([sim.spp[i].niche_centre_raw for i in sim.spp])
    assert np.isnan(raw).any()
    assert np.all(_all_cells_pres_probs(sim).max(axis=0) >= 0.05 - 1e-9)


def test_raw_niche_centres_map_back_to_spline_centres():
    # native-unit centres are the inverse of f(Env), and NaN only beyond its range
    sim = make_sim(gamma=300)
    for k, f in enumerate(sim.fenvs):
        c = np.array([sim.spp[i].niche_centre[k] for i in sim.spp])
        raw = np.array([sim.spp[i].niche_centre_raw[k] for i in sim.spp])
        ok = np.isfinite(raw)
        assert np.allclose(f.transform(raw[ok]), c[ok], atol=1e-6)
        assert np.all((c[~ok] < f.y[0]) | (c[~ok] > f.y[-1]))


def test_niche_property_pairs_centres_with_widths():
    # Species.niche: a read-only (K, 2) view of (centre, width) per layer,
    # built from the stored attributes, so it tracks edits to them
    sim = make_sim(gamma=5)
    sp = sim.spp[0]
    assert sp.niche.shape == (sim._n_lyrs, 2)
    assert np.array_equal(sp.niche[:, 0], sp.niche_centre)
    assert np.array_equal(sp.niche[:, 1], sp.niche_width)
    sp.niche_width = sp.niche_width * 2
    assert np.array_equal(sp.niche[:, 1], sp.niche_width)
    with pytest.raises(AttributeError):
        sp.niche = np.zeros((sim._n_lyrs, 2))


def test_flat_stretch_raw_centres_spread_across_the_stretch():
    # an all-zero f(Env) is one flat stretch: with p = 1 every centre sits at
    # 0 on that axis, and its native-unit centre is drawn from anywhere in
    # the stretch (not piled up at one end)
    fenvs = make_fenvs()
    fenvs[2] = fEnv(id=2, knots=[0.0, 0.25, 0.5, 0.75, 1.0], coeffs=[0, 0, 0, 0, 0, 0])
    sim = make_sim(gamma=200, fenvs=fenvs, min_niche_overlap=1)
    raw2 = np.array([sim.spp[i].niche_centre_raw[2] for i in sim.spp])
    assert np.all((raw2 >= 0) & (raw2 <= 1)) and np.std(raw2) > 0.2


def test_min_niche_overlap_is_validated():
    with pytest.raises(AssertionError, match="min_niche_overlap"):
        make_sim(min_niche_overlap=1.5)


def test_fenv_from_gdm_curve_round_trip():
    from lovebirds import fenv_from_gdm_curve
    f = make_fenvs()[1]
    # (1) full range: the curve itself is recovered
    g = fenv_from_gdm_curve(f.x, f.y, f.knots, verbose=False)
    assert np.allclose(g.transform(f.x), f.y, atol=1e-6)
    # (2) GDM-style: traced over a sub-range only, re-anchored at 0; the
    #     shape (differences between values) is recovered
    sel = (f.x >= 0.2) & (f.x <= 0.8)
    xs, ys = f.x[sel], f.y[sel] - f.y[sel][0]
    g = fenv_from_gdm_curve(xs, ys, f.knots, verbose=False)
    fitted = g.transform(xs)
    assert np.allclose(fitted - fitted[0], ys, atol=1e-6)


###############
# OCEAN MASK
###############
def _masked_env():
    """test landscape with its last column NaN in every layer (an 'ocean')
    and one more cell NaN in layer 2 only (masked too)"""
    env = [e.copy() for e in make_env()]
    for e in env:
        e[:, -1] = np.nan
    env[2][0, 0] = np.nan
    return env


def test_masked_cells_get_no_community_or_observations():
    sim = make_sim(env=_masked_env(), gamma=200)
    expected_mask = np.ones(sim._dims, dtype=bool)
    expected_mask[:, -1] = False
    expected_mask[0, 0] = False
    assert np.array_equal(sim.mask, expected_mask)
    alpha = np.array([len(c) for c in sim.comms]).reshape(sim._dims)
    assert np.all(alpha[~sim.mask] == 0) and alpha[sim.mask].sum() > 0
    # a census reports one row per study-area cell, each in an unmasked cell
    obs = sim.sim_obs(scheme="perfect")
    assert len(obs) == sim.mask.sum()
    rows, cols = sim._xy_to_rc(obs[["x", "y"]].values)
    assert np.all(sim.mask[rows, cols])


def test_survey_sites_in_masked_cells_raise():
    sim = make_sim(env=_masked_env())
    # (4.5, 3.5) is the centre of row 3 of the masked last column
    with pytest.raises(AssertionError, match="masked"):
        sim.sim_obs(scheme="sample", survey_sites=[(4.5, 3.5)], effort=0.5)


def test_draw_survey_sites_avoids_masked_cells():
    sim = make_sim(env=_masked_env())
    # NaN weights on masked cells are allowed (they're ignored)
    w = np.ones(sim._dims)
    w[~sim.mask] = np.nan
    pts = sim.draw_survey_sites(500, sampling_weights=w, seed=SEED)
    rows, cols = sim._xy_to_rc(pts)
    assert np.all(sim.mask[rows, cols])


def test_niche_centre_weights_may_be_nan_outside_mask():
    env = _masked_env()
    w = np.ones(env[0].shape)
    w[np.isnan(env[0])] = np.nan
    sim = make_sim(env=env, niche_centre_weights=w)
    assert len(sim.spp) == sim.gamma


def test_update_env_with_different_mask_raises():
    sim = make_sim(env=_masked_env())
    new = [e.copy() for e in _masked_env()]
    new[0][3, 2] = np.nan
    with pytest.raises(AssertionError, match="NaN pattern"):
        sim.update_env(new)


def test_gdm_runs_on_masked_landscape(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sim = make_sim(env=_masked_env(), gamma=200)
    fits, pca = sim.run_GDM(implementation="py")
    assert len(fits) > 0
    # the PCA map is undefined outside the study area
    assert np.all(np.isnan(np.asarray(pca.values)[:, ~sim.mask]))


def _sim_with_fixed_niches(fenvs, mus, width=0.1):
    """Sim on the test landscape whose species' niches are overwritten by hand
    (centres given in native units, mapped onto the spline-scaled axes)"""
    sim = make_sim(gamma=len(mus), fenvs=fenvs)
    for i, mu in enumerate(mus):
        sim.spp[i].niche_centre = sim._to_spline_space(np.array([mu]))[0]
        sim.spp[i].niche_width = np.full(len(mu), width)
        sim.spp[i].niche_centre_raw = np.asarray(mu, dtype=float)
    return sim


def test_flat_spline_does_not_filter_species():
    # an all-zero f(Env) maps every value to 0, so that layer can't sort species
    fenvs = make_fenvs()
    fenvs[2] = fEnv(id=2, knots=[0.0, 0.25, 0.5, 0.75, 1.0], coeffs=[0, 0, 0, 0, 0, 0])
    sim = _sim_with_fixed_niches(fenvs, [[0.5, 0.5, 0.1]])
    site_env = np.array([[0.5, 0.5, 0.1], [0.5, 0.5, 0.9]])
    P = sim._pres_probs(site_env)
    assert np.isclose(P[0, 0], P[1, 0]) and np.isclose(P[0, 0], 1.0)


def test_same_raw_step_costs_more_where_spline_is_steep():
    # layer 0's f(Env) is steep at its low end and flat at its high end, so a
    # 0.05 step away from a niche centre lowers suitability more near 0.1 than
    # near 0.9 (i.e., effective raw niche width ~ s / slope)
    sim = _sim_with_fixed_niches(make_fenvs(), [[0.1, 0.5, 0.5], [0.9, 0.5, 0.5]])
    P = sim._pres_probs(np.array([[0.15, 0.5, 0.5], [0.95, 0.5, 0.5]]))
    assert P[0, 0] < P[1, 1]


def test_spline_height_sets_layer_influence():
    # doubling a spline's coefficients doubles its height (and slopes), so the
    # same raw step away from the niche centre costs more suitability
    lo = make_fenvs()
    hi = make_fenvs()
    hi[2] = fEnv(id=2, knots=[0.0, 0.25, 0.5, 0.75, 1.0], coeffs=[2, 2, 2, 2, 2, 0])
    site = np.array([[0.5, 0.5, 0.6]])
    P_lo = _sim_with_fixed_niches(lo, [[0.5, 0.5, 0.5]])._pres_probs(site)[0, 0]
    P_hi = _sim_with_fixed_niches(hi, [[0.5, 0.5, 0.5]])._pres_probs(site)[0, 0]
    assert P_hi < P_lo


def test_env_outside_spline_range_raises():
    # splines must span every environmental value a Sim sees (current and future)
    sim = make_sim()
    env = make_env()
    env[0] = env[0] + 0.5
    with pytest.raises(AssertionError, match="extend its knots"):
        sim.update_env(env)


def test_niche_centres_scale_with_layer_units():
    # multiplying one layer (and its f(Env) knots) by 100 leaves its spline
    # values unchanged, so it should multiply the native-unit niche centres on
    # that axis by exactly 100 (NaN, beyond the spline, in both)
    base = make_sim(gamma=30)
    env = make_env()
    env[1] = env[1] * 100
    fenvs = make_fenvs()
    fenvs[1] = fEnv(id=1, knots=np.array([0.0, 0.25, 0.5, 0.75, 1.0]) * 100,
                    coeffs=[0.2, 0.5, 6, 0.5, 0.2, 0])
    scaled = make_sim(gamma=30, env=env, fenvs=fenvs)
    mu_base = np.array([base.spp[sp].niche_centre_raw[1] for sp in base.spp])
    mu_scaled = np.array([scaled.spp[sp].niche_centre_raw[1] for sp in scaled.spp])
    assert np.allclose(mu_scaled, mu_base * 100, equal_nan=True)


###########################
# latent communities
###########################

def test_one_community_per_cell_with_positive_integer_abundances(sim):
    assert len(sim.comms) == sim.n_sites == np.prod(sim._dims)
    for comm in sim.comms:
        for sp, n in comm.items():
            assert sp in sim.spp
            assert isinstance(n, int) and n > 0


def test_same_seed_same_communities_different_seed_different():
    a, b, c = make_sim(seed=1), make_sim(seed=1), make_sim(seed=2)
    assert a.comms == b.comms
    assert a.comms != c.comms


def test_sites_follow_north_up_convention(sim):
    # first site is the top-left cell (row 0, col 0): x centre 0.5, y centre nrow - 0.5
    nrow, ncol = sim._dims
    assert sim.sites[0] == (0.5, nrow - 0.5)
    assert sim.sites[ncol] == (0.5, nrow - 1.5)


###########################
# observation processes
###########################

def test_perfect_census_matches_comms(sim):
    df = sim.sim_obs(scheme="perfect")
    assert list(df.columns[:3]) == ["site", "x", "y"]
    mat = df[[f"spp{sp}" for sp in range(sim.gamma)]].values
    for i, comm in enumerate(sim.comms):
        for sp in range(sim.gamma):
            assert mat[i, sp] == comm.get(sp, 0)


@pytest.mark.parametrize("abund,absen", [(True, True), (True, False), (False, True), (False, False)])
def test_output_formats(sim, abund, absen):
    df = sim.sim_obs(scheme="sample", effort=0.5, abund=abund, absen=absen)
    if absen:
        # wide site-by-species table, one row per survey
        assert len(df) == sim.n_sites
        spp_vals = df[[c for c in df.columns if c.startswith("spp")]].values
        if not abund:
            assert set(np.unique(spp_vals)) <= {0, 1}
    else:
        # long table: one row per observed species per survey, no zeros
        assert "spp" in df.columns
        if abund:
            assert np.all(df["abund"] > 0)
        else:
            assert "abund" not in df.columns


def test_effort_zero_and_one(sim):
    census = sim.sim_obs(scheme="perfect")
    empty = sim.sim_obs(scheme="sample", effort=0.0)
    full = sim.sim_obs(scheme="sample", effort=1.0)
    full_detect = sim.sim_obs(scheme="sample", effort=1.0, by_detect_prob=True)
    spp_cols = [c for c in census.columns if c.startswith("spp")]
    assert empty[spp_cols].values.sum() == 0
    # effort = 1 without detection weighting: every individual seen (the census)
    assert np.array_equal(full[spp_cols].values, census[spp_cols].values)
    # with detection weighting, hard-to-see individuals can still be missed
    assert np.all(full_detect[spp_cols].values <= census[spp_cols].values)


@pytest.mark.parametrize("by_detect_prob", [False, True])
def test_samples_never_exceed_community(sim, by_detect_prob):
    census = sim.sim_obs(scheme="perfect")
    samp = sim.sim_obs(scheme="sample", effort=0.3, by_detect_prob=by_detect_prob)
    spp_cols = [c for c in census.columns if c.startswith("spp")]
    assert np.all(samp[spp_cols].values <= census[spp_cols].values)


def test_total_observed_matches_effort(sim):
    # binomial thinning: total observed ~ Binomial(N_total, effort)
    effort = 0.3
    census = sim.sim_obs(scheme="perfect")
    samp = sim.sim_obs(scheme="sample", effort=effort)
    spp_cols = [c for c in census.columns if c.startswith("spp")]
    N_tot = census[spp_cols].values.sum()
    sd = np.sqrt(N_tot * effort * (1 - effort))
    assert abs(samp[spp_cols].values.sum() - effort * N_tot) < 5 * sd


def test_detection_probability_scales_counts():
    # one species, d = 0.4, effort = 0.5 -> each individual seen with p = 0.2
    # NOTE: min_niche_overlap=1 (niche centred on a cell: P = 1 there), so the
    #       lone species is certain to occur somewhere
    sim = make_sim(gamma=1, detect_probs=np.array([0.4]), max_poisson_lambdas=np.array([40.0]),
                   min_niche_overlap=1)
    census = sim.sim_obs(scheme="perfect")["spp0"].values.sum()
    seen = sim.sim_obs(scheme="sample", effort=0.5, by_detect_prob=True)["spp0"].values.sum()
    sd = np.sqrt(census * 0.2 * 0.8)
    assert census > 0
    assert abs(seen - 0.2 * census) < 5 * sd


def test_opportunistic_gives_one_record_per_nonempty_site(sim):
    samp = sim.sim_obs(scheme="sample", effort=None)
    spp_cols = [c for c in samp.columns if c.startswith("spp")]
    n_per_site = samp[spp_cols].values.sum(axis=1)
    nonempty = np.array([len(c) > 0 for c in sim.comms])
    assert np.all(n_per_site[nonempty] == 1)
    assert np.all(n_per_site[~nonempty] == 0)


def test_effort_vector_applies_to_its_own_survey_site(sim):
    # regression: per-site effort used to be indexed by position in the full cell list
    nonempty = [i for i, c in enumerate(sim.comms) if len(c) > 0]
    i0, i1 = nonempty[0], nonempty[-1]
    sites = [sim.sites[i0], sim.sites[i1]]
    df = sim.sim_obs(scheme="sample", survey_sites=sites, effort=[0.0, 1.0])
    spp_cols = [c for c in df.columns if c.startswith("spp")]
    assert df[spp_cols].values[0].sum() == 0
    assert df[spp_cols].values[1].sum() == sum(sim.comms[i1].values())


def test_detect_probs_modes():
    # None -> all species share d = 1; True -> random draws on [0, 1];
    # array -> used exactly as given
    d_default = [sp.prob_detect for sp in make_sim(gamma=5).spp.values()]
    assert np.all(np.array(d_default) == 1.0)
    d_rand = np.array([sp.prob_detect for sp in make_sim(gamma=5, detect_probs=True).spp.values()])
    assert np.all((d_rand >= 0) & (d_rand <= 1)) and len(np.unique(d_rand)) == 5
    given = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    d_given = [sp.prob_detect for sp in make_sim(gamma=5, detect_probs=given).spp.values()]
    assert np.allclose(d_given, given)


def test_low_detectability_species_are_undersampled():
    # with detection weighting, a species with d = 0.01 should be sampled far less
    # (relative to its abundance) than one with d = 1
    # NOTE: very broad niches, so both species occur nearly everywhere (the test
    #       is about detection, not about whether the species occur)
    sim = make_sim(gamma=2, detect_probs=np.array([1.0, 0.01]), max_poisson_lambdas=np.array([40.0, 40.0]),
                   niche_s_median=5.0, niche_s_min=1.0)
    census = sim.sim_obs(scheme="perfect")
    samp = sim.sim_obs(scheme="sample", effort=0.2, by_detect_prob=True)
    frac = samp[["spp0", "spp1"]].values.sum(axis=0) / census[["spp0", "spp1"]].values.sum(axis=0)
    assert frac[0] > 5 * frac[1]


###########################
# survey-site drawing
###########################

def test_draw_survey_sites_bounds_and_weights(sim):
    nrow, ncol = sim._dims
    pts = np.array(sim.draw_survey_sites(500))
    assert np.all((pts[:, 0] >= 0) & (pts[:, 0] < ncol))
    assert np.all((pts[:, 1] >= 0) & (pts[:, 1] < nrow))
    # all weight in the top-left cell -> every site lands there
    w = np.zeros((nrow, ncol))
    w[0, 0] = 3.7
    pts = np.array(sim.draw_survey_sites(50, sampling_weights=w))
    assert np.all(pts[:, 0] < 1) and np.all(pts[:, 1] >= nrow - 1)
    # zero-weight cells are never sampled
    w = np.ones((nrow, ncol))
    w[:, : ncol // 2] = 0
    pts = np.array(sim.draw_survey_sites(300, sampling_weights=w))
    assert np.all(pts[:, 0] >= ncol // 2)


def test_draw_survey_sites_rejects_bad_weights(sim):
    w = np.ones(sim._dims)
    w[0, 0] = np.nan
    with pytest.raises(AssertionError):
        sim.draw_survey_sites(5, sampling_weights=w)
    with pytest.raises(AssertionError):
        sim.draw_survey_sites(5, sampling_weights=-np.ones(sim._dims))
    with pytest.raises(AssertionError):
        sim.draw_survey_sites(5, sampling_weights=np.ones((2, 2)))


def test_draw_survey_sites_reproducible_with_seed(sim):
    assert sim.draw_survey_sites(10, seed=3) == sim.draw_survey_sites(10, seed=3)


###########################
# GDM I/O
###########################

def test_gdm_input_coordinates_match_simulated_cells(sim, tmp_path):
    # regression: north-south axis used to be mirrored between the site table and
    # the GeoTIFF that GDM extracts environmental values from
    df = sim.sim_obs(scheme="perfect")
    tif = str(tmp_path / "env.tif")
    sim._write_env_raster(tif)
    r = rxr.open_rasterio(tif)
    extracted = r.sel(x=xr.DataArray(df.x.values, dims="s"),
                      y=xr.DataArray(df.y.values, dims="s"), method="nearest").values
    truth = np.stack([e.ravel() for e in sim.env])
    assert np.allclose(extracted, truth)


def test_run_gdm_accepts_sim_obs_output(sim, tmp_path, monkeypatch):
    # regression: run_GDM used to crash on the DataFrame returned by sim_obs
    monkeypatch.chdir(tmp_path)
    sites = sim.draw_survey_sites(20, seed=SEED)
    obs = sim.sim_obs(scheme="sample", survey_sites=sites, effort=0.5)
    fits, pca = sim.run_GDM(surveys=obs, implementation="py")
    for k in range(1, sim._n_lyrs + 1):
        assert np.all(np.diff(fits[f"y.env_rast_{k}"].values) >= -1e-10)
    assert pca.shape[0] == 3


def test_run_gdm_drops_empty_sites(sim, tmp_path, monkeypatch, capsys):
    # zero effort at half the cells -> those sites record nothing and are dropped
    monkeypatch.chdir(tmp_path)
    effort = np.where(np.arange(sim.n_sites) % 2 == 0, 0.0, 1.0)
    obs = sim.sim_obs(scheme="sample", effort=effort)
    spp_cols = [c for c in obs.columns if c.startswith("spp")]
    n_empty = int(np.sum(obs[spp_cols].values.sum(axis=1) == 0))
    sim.run_GDM(surveys=obs, implementation="py", site_survey_filepath="s.csv")
    assert len(pd.read_csv("s.csv")) == sim.n_sites - n_empty
    assert f"dropped {n_empty} of {sim.n_sites}" in capsys.readouterr().out


def test_run_gdm_on_census_by_default(sim, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fits, pca = sim.run_GDM(implementation="py")
    assert len(fits) > 0


def test_gdm_input_knot_basis_contains_true_fenv():
    # on the input knots at degree order - 1, GDM's I-spline basis spans the
    # same space as f(Env)'s, so some non-negative weights reproduce each
    # input curve exactly (otherwise GDM couldn't recover it even from perfect data)
    from scipy.optimize import nnls
    from lovebirds import pygdm
    for f in make_fenvs():
        pred = pygdm.IsplinePredictor(f.x, degree=f.order - 1, knots=f.knots)
        assert pred.n_basis == len(f.coeffs)
        B = pred.basis(f.x)
        w, _ = nnls(B, f.y)
        assert np.allclose(B @ w, f.y, atol=1e-8)


def test_gdm_input_knots_reject_sites_outside_knots():
    from lovebirds import pygdm
    with pytest.raises(AssertionError, match="outside the knots"):
        pygdm.IsplinePredictor(np.array([0.2, 1.3]), degree=2, knots=[0, 0.5, 1])


def test_gdm_knots_input_spans_fenv_range(sim, tmp_path, monkeypatch):
    # with input knots, fitted curves are traced over each f(Env)'s full x-range
    monkeypatch.chdir(tmp_path)
    fits, _ = sim.run_GDM(implementation="py", gdm_knots="input")
    for i, f in enumerate(sim.fenvs, start=1):
        x = fits[f"x.env_rast_{i}"]
        assert np.isclose(x.min(), f._x_min) and np.isclose(x.max(), f._x_max)


###########################
# environmental change
###########################

def test_update_env_resimulates_only_on_change():
    sim = make_sim()
    comms_before = sim.comms
    sim.update_env([e.copy() for e in sim.env])
    assert sim.comms is comms_before
    new_env = [e.copy() for e in sim.env]
    new_env[0] = np.clip(new_env[0] + 0.3, 0, 1)
    sim.update_env(new_env)
    assert sim.comms is not comms_before
    assert len(sim.comms) == sim.n_sites


def test_update_env_rejects_nans():
    sim = make_sim()
    bad = [e.copy() for e in sim.env]
    bad[0][0, 0] = np.nan
    with pytest.raises(AssertionError):
        sim.update_env(bad)


###########################
# persistence and plotting
###########################

def test_save_load_roundtrip(sim, tmp_path):
    fp = str(tmp_path / "sim.pkl")
    sim.save_to_file(fp)
    loaded = Sim.load_from_file(fp)
    assert loaded.comms == sim.comms
    assert loaded.seed == sim.seed


def test_plots_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sim = make_sim()
    sim.run_GDM(implementation="py")
    sim.plot()
    sim.plot_expec_vs_obser_sp_distr(sp=0)
