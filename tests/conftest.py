"""
Shared pytest configuration and fixtures for lovebirds' tests.

All fixtures build tiny, seeded landscapes, so the whole suite runs in seconds.
"""
import matplotlib

# NOTE: non-interactive backend, so plotting smoke tests never open windows (or need a display)
matplotlib.use("Agg")

import numpy as np
import pytest

from lovebirds.main import Sim, fEnv

# global seed, propagated to every fixture
SEED = 42


def make_fenvs(n_layers=3):
    """
    One f(Env) per layer, each on a [0, 1] environmental axis, with deliberately
    different shapes (steep low end, steep middle, near-linear) so that species'
    niche widths differ across layers.
    """
    knots = [0.0, 0.25, 0.5, 0.75, 1.0]
    coeffs = ([6, 2, 1, 0.5, 0.2, 0],
              [0.2, 0.5, 6, 0.5, 0.2, 0],
              [1, 1, 1, 1, 1, 0],
             )
    return [fEnv(id=i, knots=knots, coeffs=coeffs[i]) for i in range(n_layers)]


def make_env(nrow=7, ncol=5, n_layers=3, seed=SEED):
    """
    A small, deliberately non-square landscape (so row/column mix-ups can't hide)
    with: layer 0 = north-south gradient, layer 1 = east-west gradient,
    layer 2 = spatially random noise; all rescaled to [0, 1].
    """
    rng = np.random.default_rng(seed)
    rows = np.repeat(np.linspace(0, 1, nrow)[:, None], ncol, axis=1)
    cols = np.repeat(np.linspace(0, 1, ncol)[None, :], nrow, axis=0)
    noise = rng.random((nrow, ncol))
    return [rows, cols, noise][:n_layers]


def make_sim(seed=SEED, gamma=25, **kwargs):
    """build a small Sim with sensible test defaults (overridable via kwargs)"""
    args = dict(env=make_env(), fenvs=make_fenvs(), gamma=gamma,
                min_niche_sigma=0.05, max_niche_sigma=1.0,
                max_poisson_lambda_across_spp=40, seed=seed, timeit=False)
    args.update(kwargs)
    return Sim(**args)


@pytest.fixture(scope="module")
def sim():
    """one shared, read-only Sim (tests that modify a Sim build their own)"""
    return make_sim()
