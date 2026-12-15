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
from scipy.stats import norm, chi2

from lovebirds.main import Sim, fEnv, _pres_prob_matrix
from conftest import SEED, make_env, make_fenvs, make_sim


##########
# f(Env)
##########

def test_fenv_rejects_bad_inputs():
    # unordered knots, wrong number of coefficients, and nonzero final coefficient
    with pytest.raises(AssertionError):
        fEnv(id=0, knots=[0, 1, 0.5], coeffs=[1, 1, 1, 0])
    with pytest.raises(AssertionError):
        fEnv(id=0, knots=[0, 0.5, 1], coeffs=[1, 1, 0])
    with pytest.raises(AssertionError):
        fEnv(id=0, knots=[0, 0.5, 1], coeffs=[1, 1, 1, 1])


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
    # default: geometric mean over axes of two-tailed normal tail probabilities
    expected = np.prod(2 * norm.cdf(-z)) ** (1 / K)
    assert np.isclose(_pres_prob_matrix(x, mus, sigmas)[0, 0], expected)
    # multivariate: P(chi2_K >= squared standardized distance)
    expected_mvn = chi2.sf(np.sum(z ** 2), df=K)
    assert np.isclose(_pres_prob_matrix(x, mus, sigmas, use_multivar_normal=True)[0, 0],
                      expected_mvn)


def test_pres_prob_is_one_at_niche_centre_and_symmetric():
    mus = np.array([[0.3, 0.6, 0.5]])
    sigmas = np.array([[0.1, 0.2, 0.3]])
    for mvn in [False, True]:
        assert np.isclose(_pres_prob_matrix(mus, mus, sigmas, use_multivar_normal=mvn)[0, 0], 1)
        d = np.array([[0.05, -0.1, 0.2]])
        p_plus = _pres_prob_matrix(mus + d, mus, sigmas, use_multivar_normal=mvn)
        p_minus = _pres_prob_matrix(mus - d, mus, sigmas, use_multivar_normal=mvn)
        assert np.isclose(p_plus, p_minus)


def test_univariate_and_mvn_agree_when_K_is_1():
    x = np.array([[0.2], [0.5], [0.9]])
    mus, sigmas = np.array([[0.5]]), np.array([[0.2]])
    assert np.allclose(_pres_prob_matrix(x, mus, sigmas),
                       _pres_prob_matrix(x, mus, sigmas, use_multivar_normal=True))


##########
# species
##########

def test_niche_widths_respect_floor_without_a_spike():
    # truncated (not clipped) lognormal: all s >= floor, and no pile-up at it;
    # median near niche_s_median (truncation trims only a tiny lower tail)
    s = make_sim(gamma=2000, niche_s_median=0.1, niche_s_logsd=0.5, niche_s_min=0.05)
    w = np.array([[n[1] for n in s.spp[i].niche] for i in s.spp])
    assert np.all(w >= 0.05 * (1 - 1e-9))
    assert np.mean(w < 0.05 * 1.01) < 0.01
    assert 0.09 < np.median(w) < 0.12


def _sim_with_fixed_niches(fenvs, mus, width=0.1):
    """Sim on the test landscape whose species' niches are overwritten by hand"""
    s = make_sim(gamma=len(mus), fenvs=fenvs)
    for i, mu in enumerate(mus):
        s.spp[i].niche = [(m, width) for m in mu]
    return s


def test_flat_spline_does_not_filter_species():
    # an all-zero f(Env) maps every value to 0, so that layer can't sort species
    fenvs = make_fenvs()
    fenvs[2] = fEnv(id=2, knots=[0.0, 0.25, 0.5, 0.75, 1.0], coeffs=[0, 0, 0, 0, 0, 0])
    s = _sim_with_fixed_niches(fenvs, [[0.5, 0.5, 0.1]])
    site_env = np.array([[0.5, 0.5, 0.1], [0.5, 0.5, 0.9]])
    P = s._pres_probs(site_env)
    assert np.isclose(P[0, 0], P[1, 0]) and np.isclose(P[0, 0], 1.0)


def test_same_raw_step_costs_more_where_spline_is_steep():
    # layer 0's f(Env) is steep at its low end and flat at its high end, so a
    # 0.05 step away from a niche centre lowers suitability more near 0.1 than
    # near 0.9 (i.e., effective raw niche width ~ s / slope)
    s = _sim_with_fixed_niches(make_fenvs(), [[0.1, 0.5, 0.5], [0.9, 0.5, 0.5]])
    P = s._pres_probs(np.array([[0.15, 0.5, 0.5], [0.95, 0.5, 0.5]]))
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
    s = make_sim()
    env = make_env()
    env[0] = env[0] + 0.5
    with pytest.raises(AssertionError, match="extend its knots"):
        s.update_env(env)


def test_niche_centres_scale_with_layer_units():
    # multiplying one layer (and its f(Env) knots) by 100 should multiply the
    # niche centres drawn on that axis by exactly 100 (KDE fitted on standardized layers)
    base = make_sim(gamma=30)
    env = make_env()
    env[1] = env[1] * 100
    fenvs = make_fenvs()
    fenvs[1] = fEnv(id=1, knots=np.array([0.0, 0.25, 0.5, 0.75, 1.0]) * 100,
                    coeffs=[0.2, 0.5, 6, 0.5, 0.2, 0])
    scaled = make_sim(gamma=30, env=env, fenvs=fenvs)
    mu_base = np.array([base.spp[s].niche[1][0] for s in base.spp])
    mu_scaled = np.array([scaled.spp[s].niche[1][0] for s in scaled.spp])
    assert np.allclose(mu_scaled, mu_base * 100)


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
    mat = df[[f"spp{s}" for s in range(sim.gamma)]].values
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
    s = make_sim(gamma=1, detect_probs=np.array([0.4]), max_poisson_lambdas=np.array([40.0]))
    census = s.sim_obs(scheme="perfect")["spp0"].values.sum()
    seen = s.sim_obs(scheme="sample", effort=0.5, by_detect_prob=True)["spp0"].values.sum()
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
    s = make_sim(gamma=2, detect_probs=np.array([1.0, 0.01]), max_poisson_lambdas=np.array([40.0, 40.0]),
                 niche_s_median=5.0, niche_s_min=1.0)
    census = s.sim_obs(scheme="perfect")
    samp = s.sim_obs(scheme="sample", effort=0.2, by_detect_prob=True)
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
    s = make_sim()
    comms_before = s.comms
    s.update_env([e.copy() for e in s.env])
    assert s.comms is comms_before
    new_env = [e.copy() for e in s.env]
    new_env[0] = np.clip(new_env[0] + 0.3, 0, 1)
    s.update_env(new_env)
    assert s.comms is not comms_before
    assert len(s.comms) == s.n_sites


def test_update_env_rejects_nans():
    s = make_sim()
    bad = [e.copy() for e in s.env]
    bad[0][0, 0] = np.nan
    with pytest.raises(AssertionError):
        s.update_env(bad)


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
    s = make_sim()
    s.run_GDM(implementation="py")
    s.plot()
    s.plot_expec_vs_obser_sp_distr(sp=0)
