import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Union, Optional, Type
from copy import deepcopy
from nlmpy import nlmpy
from sklearn.neighbors import KernelDensity
from dms_variants.ispline import Isplines
import dms_variants
from scipy.stats import norm, chi2
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from importlib.resources import files, as_file
import shutil
import subprocess
import warnings
import time
import os
import dill
from math import comb
import rasterio as rio
import xarray as xr
import rioxarray as rxr

from . import pygdm

'''
simulate community composition at any or all points in a simulated landscape

input parameters include:
    - landscape dimensions
    - number of environmental layers
    - spatial autocorrelation of each of those layers
    - knots and coefficients for functions defining the relationship between
      environmental and ecological turnover (i.e., f(Env) functions)
    - γ-diversity (total species count on landscape)


NEXT STEPS:
    - add functionality for removing species (based on niche width/specialization or something like that)
    - add sampling function!
    - teaser scenarios:
        - show effects of sampling and sample site density on GAM richness model
        - b4/af env change scenario (CC, hab loss, combo)
        - nestedness vs turnover (fix all niche mus to landscape mean but let sigmas still vary)
    - allow both detection probabilities and lambda values (and ideally just
      whole user-built species, including niches) to be proapgated through or rest on Sim
    - GDM fits getting assigned to the sim leaves only space for one, which
      doesn't facilitate comparing results; reconfigure this (perhaps just
      create GDM class to return results in and give it a plot fn?)
    - prevent our f(Env) functions from being anchored at 0 on y-axis?
    - finalize input vs GDM-fitted f(Env) plotting issues
    - which is more justifiable, product of univariate normals or multivar normal?
    - is it a major problem that we're ignoring spatial autocorr in pres/abs determination? if so, add Gaussian random field?
    - add ability for knots and splines to be fed through as args to R's gdm()

'''

########################
# FUNCTIONS AND CLASSES:
########################

#-------------
# type aliases
#-------------

numerical = Union[float, int]
vectorlike = Union[List[numerical], Tuple[numerical], np.ndarray]
rasterlike = Union[np.ndarray, xr.core.dataarray.DataArray]
raster_or_vectorlike = Union[List[numerical], Tuple[numerical], np.ndarray, xr.core.dataarray.DataArray]


#-----------------
# helper functions
#-----------------

def _standardize_vec(vec: vectorlike):
    '''
    standardize a numerical vector-like object
    '''
    return (np.array(vec) - np.nanmean(vec))/np.nanstd(vec)


def _rescale_arr(arr: Union[vectorlike, rasterlike],
                 new_scale: Optional[vectorlike] = [0, 1],
                 by_rast_band : bool = False,
                ) -> Union[np.ndarray, xr.core.dataarray.DataArray]:
    '''
    linearly recast an array to a new interval (default: [0,1])
    using min-max scaling, optionally by raster band (i.e., by index on axis 0;
    defaults to rescaling the entire raster's set of values, regardless of axes)
    '''
    assert len(new_scale) == 2
    new_range = new_scale[1] - new_scale[0]
    assert new_range >= 0
    out = deepcopy(arr)
    if by_rast_band:
        assert len(out.shape) == 3
        for i in range(out.shape[0]):
            out[i] = (((out[i]-np.nanmin(out[i])) * new_range)/
                       (np.nanmax(out[i])-np.nanmin(out[i]))) + new_scale[0]
    else:
        out = (((out-np.nanmin(out)) * new_range)/
               (np.nanmax(out)-np.nanmin(out))) + new_scale[0]
    return out


def _standardize_arr(arr: Union[vectorlike, rasterlike],
                     by_rast_band : bool = False,
                    ) -> Union[np.ndarray, xr.core.dataarray.DataArray]:
    '''
    recast an array to the standard normal distribution (i.e., ~N(0, 1)),
    optionally by raster band (i.e., along axis 0),
    '''
    out = deepcopy(arr)
    if by_rast_band:
        assert len(out.shape) == 3
        for i in range(out.shape[0]):
            out[i] = (out[i] - np.nanmean(out[i]))/np.nanstd(out[i])
    else:
        out = (out - np.nanmean(out))/np.nanstd(out)
    return out


def _pres_prob_matrix(env_vals: np.ndarray,
                      mus: np.ndarray,
                      sigmas: np.ndarray,
                      use_multivar_normal: bool = False,
                      prob_pres_thresh_round_to_1: Optional[float] = None,
                     ) -> np.ndarray:
    '''
    Probability of presence of every species at every site, in one vectorized step.

    Each species' niche is a Gaussian 'hill' in K-dimensional
    environmental space, centred on mu_s with widths sigma_s (one per axis).
    A site is a point in that space. Its probability of presence is the
    probability that a random draw from the species' niche lands *at least as far*
    from the niche centre as the site does (a two-tailed tail probability). It is
    1 at the niche centre and falls towards 0 as the site moves out into the tails.

    Parameters
    ----------
    env_vals : np.ndarray, shape (n_sites, K)
        Environmental values at each site.
    mus, sigmas : np.ndarray, shape (n_spp, K)
        Species' niche centres and widths, in the same units as env_vals
        (in a Sim, all are on the spline-scaled axes; see `Sim._pres_probs`).
    use_multivar_normal : bool, default False
        How the K axes are combined (see STEP 3 below).
    prob_pres_thresh_round_to_1 : float or None, default None
        If given, probabilities at or above this value are set to 1.

    Returns
    -------
    np.ndarray, shape (n_sites, n_spp)
    '''
    env_vals = np.atleast_2d(env_vals)
    K = env_vals.shape[1]
    assert mus.shape == sigmas.shape and mus.shape[1] == K, (
        f"shape mismatch: env {env_vals.shape}, mus {mus.shape}, sigmas {sigmas.shape}")
    assert np.all(sigmas > 0), f"niche widths must be positive; min = {np.min(sigmas)}"
    # STEP 1: distance of every site from every species' niche centre on each axis,
    #         in units of that species' niche width (an (n_sites, n_spp, K) block of
    #         'how many niche-SDs away' values; 0 = exactly at the niche centre)
    z = np.abs(env_vals[:, None, :] - mus[None, :, :]) / sigmas[None, :, :]
    if not use_multivar_normal:
        # STEP 2: per-axis two-tailed tail probability, P(|Z| >= z) = 2*Phi(-z)
        #         (e.g., z = 0 -> 1.0; z = 1.96 -> 0.05)
        p_axes = 2 * norm.cdf(-z)
        # STEP 3: combine axes by their geometric mean (K-th root of the product),
        #         which keeps the result on the same scale as a single axis,
        #         whatever the number of layers (e.g., p = 0.5 on all 3 axes -> 0.5)
        # NOTE: the geometric mean is a deliberate choice; the plain product (the
        #       joint probability of independent axes) would shrink presence
        #       probabilities multiplicatively as layers are added
        prob = np.prod(p_axes, axis=2) ** (1 / K)
    else:
        # STEP 2-3 (multivariate version): treat the niche as one K-dimensional
        #         Gaussian (axes independent, i.e. diagonal covariance). The squared
        #         standardized distance D^2 = sum_k z_k^2 then follows a chi-squared
        #         distribution with K degrees of freedom, so the probability of a draw
        #         at least as far out as the site is P(chi2_K >= D^2). For K = 1 this
        #         is exactly the univariate 2*Phi(-z) above.
        prob = chi2.sf(np.sum(z ** 2, axis=2), df=K)
    # round values to 1 above a certain value, if required
    if prob_pres_thresh_round_to_1 is not None:
        prob = np.where(prob >= prob_pres_thresh_round_to_1, 1.0, prob)
    assert np.all((prob >= 0) & (prob <= 1))
    return prob



#--------
# classes
#--------

class fEnv:
    '''
    class for `f(Env)` function that relates environmental and ecological
    distances as a monotonic function (i.e., a linear combination of I-spline
    basis functions with non-negative coefficients)

    Includes a method for getting the function's approximate slope at any value
    along the range of the environmental variable.

    Parameters
    ----------
    id : int
        Integer identifier for this environmental variable/layer (used in
        axis labels and to align with raster bands elsewhere in `Sim`).
    knots : vectorlike
        Ordered (low to high) knot locations, in the units of the
        environmental variable, defining the I-spline basis.
    coeffs : vectorlike
        Coefficients for the linear combination of I-spline basis
        functions. Must have length `len(knots) + 1`, and the final
        coefficient must be 0.0 (ensuring f(Env)'s slope goes to 0 at the
        high end of the environmental gradient).
    order : int, default 3
        Order of the I-spline basis functions.
    env_x_vals : vectorlike or None, default None
        Ordered (low to high) sequence of environmental values at which to
        evaluate f(Env). If None, defaults to 1000 points evenly spaced
        between the minimum and maximum knot values.

    Attributes
    ----------
    x : np.ndarray
        Environmental values at which f(Env) is evaluated.
    y : np.ndarray
        Corresponding f(Env) values.
    splines : dms_variants.ispline.Isplines
        The underlying I-spline basis-function object.
    x_gdm_fit, y_gdm_fit : np.ndarray or None
        x and y values of a GDM-fitted version of this f(Env), populated
        via `_add_GDM_fit` once a GDM has been run; None until then.
    '''
    def __init__(self,
                 id: int,
                 knots: vectorlike,
                 coeffs: vectorlike,
                 order: int = 3,
                 env_x_vals: Optional[vectorlike] = None,
                ) -> None:
        self.knots = np.array(knots)
        self.coeffs = np.array(coeffs)
        # NOTE: stored so GDM can be fitted on the same spline family (an
        #       order-k I-spline integrates a degree-(k-1) B-spline)
        self.order = order
        # validate and process args
        assert np.all((self.knots[1:] - self.knots[:-1]) >= 0), ("knots "
                                                       "must be ordered "
                                                       "from low to high.")
        assert len(self.coeffs) == len(self.knots)+1, ("length of coeffs must "
                                        "be 1 greater than number of knots.")
        assert self.coeffs[-1] == 0, ("to ensure slope of 0 at high end of "
                                "f(Env), the final coefficient must be 0.0.")
        # NOTE: the knots must span a positive environmental range: the spline
        #       defines the full environmental space intended for the simulation
        #       (e.g., a layer that starts all-zero but will grow still needs a
        #       spline spanning its future values, not one on [0, 0])
        assert self.knots[-1] > self.knots[0], ("knots must span a positive "
            f"environmental range; got [{self.knots[0]}, {self.knots[-1]}]")
        # NOTE: non-negative coefficients make f(Env) monotonic non-decreasing
        #       (each I-spline basis function rises from 0 to 1)
        assert np.all(self.coeffs >= 0), ("all coeffs must be non-negative; "
                                          f"got {self.coeffs}")
        # space environmental values evenly between 0 and 1000, if not provided
        if env_x_vals is None:
            env_x_vals = np.linspace(np.min(self.knots),
                                     np.max(self.knots), 1000)
        else:
            assert type(env_x_vals) in [list, tuple, np.ndarray]
            assert np.all((env_x_vals[1:] - env_x_vals[:-1]) >= 0), ("ispline_x"
                                                   "must be an ordered "
                                                   "range of x values "
                                                   "(i.e., environmental "
                                                   "values).")
        # save integer ID of this spline
        self.id = id
        # create the I-splines and the f(Env) that is their linear combination
        fenv, isplines = self._make_fEnv(knots=self.knots,
                                         coeffs=self.coeffs,
                                         ispline_order=order,
                                         ispline_x=env_x_vals,
                                        )
        # check length and monotonicity of resulting f(Env)
        assert len(fenv) == len(env_x_vals)
        assert np.all((fenv[1:] - fenv[:-1])>=0)
        # save x (i.e., env) and y (i.e., f(Env))
        self.x  = env_x_vals
        self.y = fenv
        # save min and max values
        self._x_min = np.min(self.x)
        self._x_max = np.max(self.x)
        self._y_min = np.min(self.y)
        self._y_max = np.max(self.y)
        self._x_minmax = (self._x_min, self._x_max)
        self._y_minmax = (self._y_min, self._y_max)
        # save iSplines object
        self.splines = isplines
        # placeholders for GDM-fitted values
        self.x_gdm_fit = None
        self.y_gdm_fit = None
        # total range of the environmental gradient
        self._x_range = np.max(self.x) - np.min(self.x)


    def _make_fEnv(self,
                   knots,
                   coeffs,
                   ispline_order: Optional[int] = 3,
                   ispline_x: Optional[vectorlike] = None,
                  ) -> np.ndarray:
        '''
        use the knots and coefficients provided to create and return a numpy
        array approximating f(Env) (a linear combination of a series of
        I-spline basis functions), as well as the dms_variants.isplines.Isplines
        object that provides the Ispline basis functions
        '''
        # if x is not provided, create it as 1000-point linearly spaced array
        # of values between the environmental values of the lowest and highest
        # knots
                # create the I-spline basis functions
        isplines = self._make_Ispline_basis(mesh=knots,
                                            x=ispline_x,
                                            order=ispline_order,
                                           )
        # create function as linear combination
        fenv = np.stack([coeffs[i-1] * isplines.I(i) for i in range(1,
                                        isplines.n+1)]).sum(axis=0)/isplines.n
        return fenv, isplines


    def _make_Ispline_basis(self,
                            mesh: vectorlike,
                            x: vectorlike,
                            order: Optional[int] = 3,
                           ) -> dms_variants.ispline.Isplines:
        '''
        create set of I-splines basis functions and return them (as a
        `dms_variants.ispline.Isplines object)
        '''
        isplines = Isplines(order=order,
                            mesh=mesh,
                            x=x,
                           )
        return isplines


    def transform(self,
                  x: Union[numerical, np.ndarray],
                 ) -> np.ndarray:
        '''
        Map environmental values onto this f(Env)'s y-axis (the 'spline-scaled'
        axis), along which species' niche distances are measured.

        Stretches of the environmental axis where f(Env) is steep get stretched
        out (small environmental differences become large distances), and
        stretches where it is flat get squashed together (even large
        environmental differences become small distances). The curve's total
        height therefore sets how much this layer can sort species overall.
        Heights are unbounded (>= 0), in the units of GDM's partial ecological
        distances, so GDM-fitted splines can be used as inputs directly.

        Values are interpolated from the dense (x, y) grid computed at
        construction. Any value outside the spline's x-range raises an error,
        because f(Env) says nothing about turnover beyond the range it is
        defined on: the knots must span the full environmental space intended
        for the simulation, current and future (a landscape may occupy only
        part of it at first, then shift into the rest).
        '''
        x = np.asarray(x, dtype=float)
        assert not np.any(np.isnan(x)), "x must not contain NaNs"
        # NOTE: small tolerance for floating-point error at the range limits
        tol = 1e-9 * max(1.0, self._x_range)
        out_lo, out_hi = x < self._x_min - tol, x > self._x_max + tol
        assert not (np.any(out_lo) or np.any(out_hi)), (
            f"f(Env) {self.id} is defined on [{self._x_min}, {self._x_max}], but "
            f"{np.sum(out_lo)} value(s) fall below it (min {np.min(x)}) and "
            f"{np.sum(out_hi)} above it (max {np.max(x)}); extend its knots to "
            "cover every environmental value the Sim will see")
        return np.interp(x, self.x, self.y)


    def _add_GDM_fit(self,
                    x_gdm_fit: np.ndarray,
                    y_gdm_fit: np.ndarray,
                   ) -> None:
        '''
        add attributes to store a GDM-fitted f(Env) function
        '''
        self.x_gdm_fit = x_gdm_fit
        self.y_gdm_fit = y_gdm_fit
        self._y_gdm_min = np.min(self.y_gdm_fit)
        self._y_gdm_max = np.max(self.y_gdm_fit)


    def plot(self,
             ax: Optional[mpl.axes._axes.Axes] = None,
             include_input: bool = True,
             legend: bool = False,
            ) -> None:
        '''
        make simple plot of f(Env) and its GDM fit
        '''
        if ax is None:
            fig = plt.figure(figsize=(6, 4))
            ax = fig.add_subplot(1, 1, 1)
            ax.set_title("$Env_%i$" % self.id, size=14)
        if self.x_gdm_fit is not None and self.y_gdm_fit is not None:
            new_scale = (self._y_gdm_min, self._y_gdm_max)
            y_plot = _rescale_arr(arr=self.y, new_scale=new_scale)
        else:
            y_plot = self.y[:]
        if include_input:
            ax.plot(self.x,
                    y_plot,
                    label='input',
                    linewidth=1.0,
                    color='black',
                    linestyle='-',
                   )
        if self.x_gdm_fit is not None and self.y_gdm_fit is not None:
            ax.plot(self.x_gdm_fit,
                    self.y_gdm_fit,
                    label='GDM fit',
                    linewidth=1.0,
                    color='red',
                    linestyle=':',
                    alpha=0.5,
                   )
        ax.set_xlabel("$Env_%i$" % self.id)
        ax.set_ylabel("$f(Env_%i)$" % self.id)
        if legend:
            ax.legend()
        ax.grid(True)


class Species:
    '''
    A simulated species, represented by its niche parameters, abundance
    parameter, and detection probability.

    Parameters
    ----------
    niche : list of vectorlike
        One (mu, s) pair per environmental layer: the species' niche centre
        (in the native units of that environmental layer) and its intrinsic
        niche width (in the units of that layer's f(Env) y-axis, i.e. measured
        along the spline-scaled axis; see `fEnv.transform`).
    max_poisson_lambda : float
        The Poisson lambda used to draw abundance at a location where the
        species' probability of presence equals 1.0 (a ceiling on expected
        abundance; realized abundance at a given site is drawn from a Poisson
        ditstribution that uses this value linearly scaled down according to
        the Species' local probability of presence).
    prob_detect : float or None
        The species' intrinsic detection probability (i.e., on the [0, 1]
        interval), used when sampling with `by_detect_prob=True`.
        Can be None if detection probability isn't being modeled.

    Attributes
    ----------
    niche : list of 2-tuples
        Defined by the `niche` parameter.
    max_poisson_lambda : float
    prob_detect : float or None

    '''
    def __init__(self,
                 niche: list[vectorlike],
                 max_poisson_lambda: float,
                 prob_detect: float,
                ) -> None:
        # validate args
        for i in range(len(niche)):
            assert len(niche[i]) == 2 # mu and sigma
        assert prob_detect is None or 0 <= prob_detect <= 1
        # assign attributes
        self.niche = niche
        self.max_poisson_lambda = max_poisson_lambda
        self.prob_detect = prob_detect


class Sim:
    '''
    Top-level simulation object.

    A simulated landscape, species pool, and
    the resulting community composition at every site on that landscape.

    A `Sim` bundles: (1) the landscape (i.e., a stack of one or more
    environmental raster layers), (2) the regional species pool (i.e.,
    a set of `Species` objects, the total size of which is determined
    by the `gamma` parameter, with environmental niches drawn along each of the
    axes defined by the landscape's layers, (3) `fEnv` functions relating
    environmental turnover to ecological turnover (by way of providing the
    basis for `Species`' simualted niches), and (4) the resulting simulated
    communities (species presence and abundances) at every raster cell.

    Parameters
    ----------
    env : list of rasterlike
        One 2D raster (np.ndarray or xarray.DataArray) per environmental
        layer, all of identical shape.
    fenvs : list of fEnv
        One `fEnv` object per environmental layer in `env`, in the same
        order, describing that layer's relationship to ecological
        turnover.
    gamma : int
        Total number of species in the regional species pool
        (i.e., 'inventory diversity', sensu Whittaker).
    niche_s_median : float, default 0.1
        Median of the lognormal distribution from which each species'
        intrinsic niche width s is drawn, independently for every species and
        every environmental layer. In the units of the f(Env) y-axes (niche
        distances are measured along the spline-scaled axes; see
        `fEnv.transform`). A species' effective niche width in raw
        environmental units is then roughly s / (slope of f(Env) at its niche
        centre): narrow where turnover is steep, broad where it is flat.
    niche_s_logsd : float, default 0.5
        Standard deviation of log(s).
    niche_s_min : float, default 0.02
        Floor on s. The lognormal is truncated here (values are drawn from the
        truncated distribution, not clipped, so no spike piles up at the
        floor), to avoid species too specialized to occur anywhere.
    use_multivar_normal_niche : bool, default True
        If True (default), treat each species' niche as one multivariate
        normal across all spline-scaled axes (presence probability
        P(chi2_K >= sum_k z_k^2)). If False, combine per-axis two-tailed
        probabilities by their geometric mean.
    prob_pres_thresh_round_to_1 : float or None, default None
        If provided, any computed presence probability at or above this
        threshold is rounded up to 1.0.
    max_poisson_lambdas : vectorlike or None, default None
        Per-species ceiling values for the abundance-determining Poisson
        distribution (see `Species.max_poisson_lambda`). If None, drawn
        randomly (uniform) between 1 and `max_poisson_lambda_across_spp`
        for each species.
    max_poisson_lambda_across_spp : int, default 1000
        Upper bound used when randomly drawing `max_poisson_lambdas`.
    detect_probs : vectorlike, True, or None, default None
        Per-species detection probabilities (only used when sampling with
        `by_detect_prob=True`). If None, all species share a detection
        probability of 1.0 (i.e., observation probability is set by effort
        alone). If True, drawn randomly (uniform on [0, 1]) for each species.
        If vectorlike, one probability per species, used as given.
    seed : int or None, default None
        Seed for this Sim's own random-number generator (used for all of its
        random draws: species, communities, observations, survey sites).
        If None, a seed is drawn at random; either way, the seed used is
        printed and stored as `Sim.seed`, so any run can be reproduced.
    verbose : bool, default False
        If True, print progress information during simulation setup.
    debug : bool, default False
        If True, print additional information useful for debugging.
    timeit : bool, default True
        If True, print the runtime of the slower setup steps (species
        creation, community simulation).

    Attributes
    ----------
    env : np.ndarray
        Stacked environmental layers, shape (n_layers, nrow, ncol) -- which is to
        say (n_layers, y, x).
    fenvs : list of `fEnv` objects
    gamma : int
    sites : list of 2-tuples of floats
        The (x, y) coordinates (cell centers) of every raster cell's simulated
        community, in row-major order (top row first, left to right).
        Coordinate convention (shared by survey sites, output tables, and the
        GeoTIFF written for GDM): x runs left to right over [0, ncol) and y
        runs bottom to top over [0, nrow) (i.e., north up), so the cell in
        row r and column c has its centre at (c + 0.5, nrow - r - 0.5).
    seed : int
        The seed used for this Sim's random-number generator.
    spp : dict
        Mapping of species IDs (ints) to `Species` objects.
    comms : list of dict
        The full simulated community (as a {species ID: abundance} dict) at every
        site in `sites`, and in the same order as `sites`, to allow ordinal
        indexing relied on throughout the package.
    surveys, gdm_fits, gdm_pca_rast
        These start as empty attributes, but are populated by `sim_obs` and
        `run_GDM`, if/when those methods have been executed. Until then, they
        are None.
    '''
    def __init__(self,
                 env: List[rasterlike],
                 fenvs: list[Type[fEnv]],
                 gamma: int,
                 niche_s_median: float = 0.1,
                 niche_s_logsd: float = 0.5,
                 niche_s_min: float = 0.02,
                 use_multivar_normal_niche: bool = True,
                 prob_pres_thresh_round_to_1: Optional[float] = None,
                 max_poisson_lambdas: Optional[vectorlike] = None,
                 max_poisson_lambda_across_spp: int = 1000,
                 detect_probs: Optional[Union[bool, vectorlike]] = None,
                 seed: Optional[int] = None,
                 verbose: bool = False,
                 debug: bool = False,
                 timeit: bool = True,
                ) -> None:
        # set up this Sim's own random-number generator, so that results are
        # reproducible from the seed alone (independent of numpy's global state)
        # NOTE: if no seed is given, draw one, so that it can still be reported
        if seed is None:
            seed = int(np.random.SeedSequence().generate_state(1)[0])
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        print(f"lovebirds Sim seed: {self.seed}")
        # store behavioral params
        self._verbose = verbose
        self._debug = debug
        self._timeit = timeit
        self._use_multivar_normal_niche = use_multivar_normal_niche
        self._prob_pres_thresh_round_to_1 = prob_pres_thresh_round_to_1
        # store hidden utility attributes
        self._env_cmaps = ['Reds', 'Greens', 'Blues']
        self._n_lyrs = len(env)
        self._dims = env[0].shape
        # store fixed params
        assert niche_s_median > 0 and niche_s_logsd > 0 and niche_s_min > 0, (
            "niche_s_median, niche_s_logsd, and niche_s_min must all be > 0")
        self.niche_s_median = niche_s_median
        self.niche_s_logsd = niche_s_logsd
        self.niche_s_min = niche_s_min
        self.max_poisson_lambda_across_spp = max_poisson_lambda_across_spp
        assert len(fenvs) == self._n_lyrs
        self.fenvs = fenvs
        self.gamma = gamma
        # set the environment
        self.update_env(env,
                        verbose=self._verbose,
                        debug=self._debug,
                       )
        # make niche KDE
        self._make_niche_kde()
        # create community sites (one per raster cell)
        self.sites = self._get_community_sites()
        self.n_sites = len(self.sites)
        # create all species
        self._make_all_species_runtime = None
        if self._timeit:
            start = time.time()
        if self._verbose:
            print(f"\n\n\tCREATING SPECIES...\n\n")
        self._make_all_species(max_poisson_lambdas=max_poisson_lambdas,
                               detect_probs=detect_probs,
                              )
        if self._timeit:
            stop = time.time()
            runtime_sec = stop-start
            self._make_all_species_runtime = runtime_sec
            if self._verbose:
                print(("\n\n\tALL SPECIES CREATED IN "
                       f"{np.round(self._make_all_species_runtime/60, 2)} "
                       "MINUTES.\n\n"))
        # simulate the communities
        self._runtime_sim_comms = None
        self._sim_comms(verbose=self._verbose,
                        timeit=self._timeit,
                        debug=self._debug,
                       )
        # save empty attributes that will be refilled/replaced as the Sim
        # object is used
        self.surveys = None
        self.gdm_fits = None
        self.gdm_pca_rast = None


    def update_env(self,
                   env: List[rasterlike],
                   verbose: Optional[bool] = None,
                   timeit: Optional[bool] = None,
                   debug: Optional[bool] = None,
                  ) -> None:
        '''
        Replace the Sim's environmental layers, to simulate
        environmental change, then re-simulate.

        Species' niches stay fixed. Every new value must still fall within its
        layer's f(Env) x-range (see `fEnv.transform`), so splines must be
        defined over the full environmental space intended for the simulation.
        Note: Only resimulates community composition if the environment
              has actually changed.

        Parameters
        ----------
        env : list of rasterlike
            New set of environmental layers, one per existing layer,
            matching the landscape's original dimensions.
        verbose : bool or None, default None
            If True, print progress information. If None, uses the Sim's
            stored `_verbose` setting.
        timeit : bool or None, default None
            If True, print the runtime of the community re-simulation.
            If None, uses the Sim's stored `_timeit` setting.
        debug : bool or None, default None
            If True, print debugging information. If None, uses the Sim's
            stored `_debug` setting.

        Returns
        -------
        None
            Updates `self.env` (and `self.comms`, if the environment
            changed) in place.
        '''
        if verbose is None:
            verbose = self._verbose
        if timeit is None:
            timeit = self._timeit
        if debug is None:
            debug = self._debug
        assert len(env) == self._n_lyrs
        assert np.all([e.shape == self._dims for e in env]), (
            f"all layers must have shape {self._dims}; got {[e.shape for e in env]}")
        env_arr = np.array(env, dtype=float)
        # NOTE: NaNs are not allowed anywhere in the landscape (every cell gets a community)
        assert not np.any(np.isnan(env_arr)), (
            f"environment contains {np.sum(np.isnan(env_arr))} NaN values; "
            "fill or crop them before simulating")
        # every layer must lie within its f(Env)'s defined range
        # (transform raises an informative error otherwise)
        for fenv, e in zip(self.fenvs, env_arr):
            fenv.transform(e)
        # check if the environment is different
        env_changed = hasattr(self, 'env') and (not np.array_equal(self.env, env_arr))
        # store the environment as an (n_layers, nrow, ncol) array
        self.env = env_arr.reshape(self._n_lyrs, *self._dims)
        self._env_min_vals = [np.min(e) for e in self.env]
        self._env_max_vals = [np.max(e) for e in self.env]
        # redraw communities, if the environment has changed
        if env_changed:
            self._sim_comms(verbose=verbose, timeit=timeit, debug=debug)


    def _get_community_sites(self) -> List[Tuple[float]]:
        '''
        get the (x, y) coordinates of every raster cell's centre, in row-major
        order (top row first, left to right), which is the order shared by
        `self.sites`, `self.comms`, and `e.ravel()` for every layer `e`

        Coordinate convention (north up; matches the GeoTIFF written for GDM):
        x runs left to right over [0, ncol), y runs bottom to top over
        [0, nrow), so cell (row r, col c) has centre (c + 0.5, nrow - r - 0.5).
        (e.g., on a 7-row landscape, the top-left cell's centre is (0.5, 6.5)
        and the bottom-left cell's is (0.5, 0.5))
        '''
        nrow, ncol = self._dims
        # row and column index of every cell, in row-major order
        rr, cc = np.meshgrid(np.arange(nrow), np.arange(ncol), indexing='ij')
        xs = cc.ravel() + 0.5
        ys = (nrow - rr.ravel()) - 0.5
        return [(float(x), float(y)) for x, y in zip(xs, ys)]


    def _xy_to_rc(self,
                  xy: Union[List[Tuple[float]], np.ndarray],
                 ) -> Tuple[np.ndarray, np.ndarray]:
        '''
        convert continuous (x, y) landscape coordinates to integer (row, col)
        raster indices (see `_get_community_sites` for the convention);
        every point falls in exactly one cell (cells include their lower/left
        edges and exclude their upper/right edges)
        '''
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        assert xy.ndim == 2 and xy.shape[1] == 2, f"expected (x, y) pairs; got shape {xy.shape}"
        nrow, ncol = self._dims
        assert np.all((xy[:, 0] >= 0) & (xy[:, 0] < ncol)), (
            f"x coordinates must lie in [0, {ncol}); got range "
            f"{xy[:, 0].min()} to {xy[:, 0].max()}")
        assert np.all((xy[:, 1] >= 0) & (xy[:, 1] < nrow)), (
            f"y coordinates must lie in [0, {nrow}); got range "
            f"{xy[:, 1].min()} to {xy[:, 1].max()}")
        cols = np.floor(xy[:, 0]).astype(int)
        # NOTE: y counts up from the bottom, but rows count down from the top
        rows = nrow - 1 - np.floor(xy[:, 1]).astype(int)
        return rows, cols


    def _make_niche_kde(self,
                        kernel='gaussian',
                        bandwidth='scott',
                       ):
        '''
        fit a kernel density estimate (KDE) to the cloud of points formed by
        all cells' environmental values (one point per cell, in K-dimensional
        environmental space), from which species' niche centres are later drawn
        (so that niche centres are as common in any region of environmental
        space as that environment is on the landscape)
        '''
        # stack the layers into an (n_cells, n_layers) cloud of points
        X = np.stack([e.ravel() for e in self.env], axis=1)
        # NOTE: standardize each layer (z-scores) before fitting, because
        #       sklearn's KDE uses one scalar bandwidth for all axes, in the data's
        #       units; without this, layers with narrow numerical ranges get
        #       smoothed far more than layers with wide ones. Draws are
        #       back-transformed to native units in `_make_all_species`.
        self._kde_means = X.mean(axis=0)
        self._kde_sds = X.std(axis=0)
        assert np.all(self._kde_sds > 0), ("every environmental layer must vary "
                                           f"across the landscape; SDs = {self._kde_sds}")
        # NOTE: bandwidth 'scott' = n_cells^(-1/(K+4)), in SD units after standardizing
        kde = KernelDensity(kernel=kernel,
                            bandwidth=bandwidth).fit((X - self._kde_means) / self._kde_sds)
        self._niche_kde = kde


    def _make_all_species(self,
                          max_poisson_lambdas: Optional[vectorlike] = None,
                          detect_probs: Optional[vectorlike] = None,
                         ) -> None:
        '''
        create a dict of all species' ecological niches
        (i.e., niche centres μ and intrinsic widths s for all environmental layers)
        '''
        # draw species' niche centers from the (standardized) niche KDE, then
        # back-transform them to each layer's native units
        # NOTE: the KDE's smoothing reaches beyond the data, so some draws can
        #       fall outside a spline's defined x-range, where f(Env) (and so
        #       niche distance) is undefined; those species are redrawn (rather
        #       than clipped, which would pile centres up at the range edges),
        #       preserving the KDE's shape within the range. Centres may still
        #       fall in parts of a spline's range the current landscape doesn't
        #       reach (e.g., anticipated future conditions)
        lo = np.array([f._x_min for f in self.fenvs])
        hi = np.array([f._x_max for f in self.fenvs])
        spp_mus = np.full((self.gamma, self._n_lyrs), np.nan)
        todo = np.arange(self.gamma)
        for attempt in range(1000):
            draws = (self._niche_kde.sample(len(todo),
                        random_state=int(self._rng.integers(2**31 - 1)))
                     * self._kde_sds + self._kde_means)
            spp_mus[todo] = draws
            ok = np.all((draws >= lo) & (draws <= hi), axis=1)
            todo = todo[~ok]
            if len(todo) == 0:
                break
        # NOTE: fail loudly rather than clip: this can only happen if the
        #       splines are badly misspecified relative to the landscape
        assert len(todo) == 0, (f"{len(todo)} niche centres still outside the "
            "splines' x-ranges after 1000 redraws; check that each spline's "
            "knots span its layer's values")

        # draw species' lambdas for Poisson distributions determining survey
        # results (will be multiplied by probability of presence at a location, so
        # this is the maximum value that a Poisson draw will take in a location
        # where probability of presence goes to 1.0)
        # NOTE: uniform on [1, max_poisson_lambda_across_spp] by default
        if max_poisson_lambdas is None:
            max_poisson_lambdas = self._rng.uniform(1,
                                                    self.max_poisson_lambda_across_spp,
                                                    self.gamma,
                                                   )
        else:
            max_poisson_lambdas = np.asarray(max_poisson_lambdas, dtype=float)
            assert max_poisson_lambdas.shape == (self.gamma,)
            assert np.all(max_poisson_lambdas > 0)
        # set species' detection probabilities
        # NOTE: by default all species share d = 1.0, so that detection cannot
        #       act as a hidden nuisance variable in analyses that don't study
        #       it (and observation probability is then set by effort alone);
        #       any shared value would leave opportunistic records unchanged
        #       (species chosen in proportion to N * d) and merely rescale
        #       effort in structured surveys
        if detect_probs is None:
            detect_probs = np.ones(self.gamma)
        # NOTE: if True, drawn uniform on [0, 1], to make detection vary
        #       among species
        elif detect_probs is True:
            detect_probs = self._rng.uniform(low=0, high=1, size=self.gamma)
        else:
            detect_probs = np.asarray(detect_probs, dtype=float)
            assert detect_probs.shape == (self.gamma,)
            assert np.all(detect_probs >= 0)
            assert np.all(detect_probs <= 1)
        # draw each species' intrinsic niche width s on each layer
        # NOTE: lognormal (non-negative, right-skewed: most species moderate,
        #       a few broad generalists and a few narrow specialists), drawn
        #       independently per species and per layer, so that species differ
        #       in their sensitivity to particular environmental conditions
        # NOTE: s is measured along the spline-scaled axes, so a species'
        #       effective niche width in raw environmental units is roughly
        #       s / (f(Env) slope at its niche centre): the turnover function
        #       still narrows niches where it is steep (cf. Bush et al. 2019),
        #       and its total height sets how strongly the layer sorts species
        spp_s = self._draw_truncated_lognormal(size=(self.gamma, self._n_lyrs))
        spp = {}
        for s in range(self.gamma):
            niche = [(spp_mus[s, i], spp_s[s, i]) for i in range(self._n_lyrs)]
            spp[s] = Species(niche=niche,
                             max_poisson_lambda=max_poisson_lambdas[s],
                             prob_detect=detect_probs[s],
                            )
        self.spp = spp


    def _draw_truncated_lognormal(self, size) -> np.ndarray:
        '''
        Draw niche widths s from a lognormal(median = niche_s_median,
        log-SD = niche_s_logsd) truncated below at niche_s_min.

        Works by inverse-CDF sampling: the floor corresponds to some
        cumulative probability F_min of the untruncated lognormal, so drawing
        uniform values on [F_min, 1] and mapping them back through the
        lognormal's quantile function yields draws only above the floor, with
        the distribution's shape there unchanged (rather than clipping, which
        would pile a spike of species up at exactly the floor).
        e.g., median 0.1, log-SD 0.5, floor 0.02: F_min = Phi(ln(0.2)/0.5)
        = Phi(-3.2) ~ 0.0007, so the truncation trims only ~0.07% of the tail
        '''
        mu_log = np.log(self.niche_s_median)
        F_min = norm.cdf((np.log(self.niche_s_min) - mu_log) / self.niche_s_logsd)
        assert F_min < 1, "niche_s_min is so high relative to the median that no s can be drawn"
        u = self._rng.uniform(F_min, 1, size=size)
        s = np.exp(mu_log + self.niche_s_logsd * norm.ppf(u))
        assert np.all(s >= self.niche_s_min * (1 - 1e-9)) and np.all(np.isfinite(s))
        return s


    def _to_spline_space(self, vals: np.ndarray) -> np.ndarray:
        '''
        map an (n, K) array of raw environmental values onto the K
        spline-scaled axes (column k through f(Env) k; see `fEnv.transform`)
        '''
        vals = np.atleast_2d(np.asarray(vals, dtype=float))
        assert vals.shape[1] == self._n_lyrs, f"expected {self._n_lyrs} columns; got {vals.shape}"
        return np.stack([f.transform(vals[:, k]) for k, f in enumerate(self.fenvs)],
                        axis=1)


    def _pres_probs(self,
                    site_env: np.ndarray,
                    spp_ids: Optional[vectorlike] = None,
                   ) -> np.ndarray:
        '''
        (n_sites, n_spp) presence probabilities for the given (n_sites, K) raw
        environmental values, for all species (or those in `spp_ids`).

        Both the sites and the species' niche centres are first mapped onto the
        spline-scaled axes, so each species' distance from a site on layer k is
        |f_k(x) - f_k(mu_k)|, in units of its intrinsic width s_k. Every
        presence probability in the package goes through here.
        '''
        mus, widths, _ = self._niche_arrays()
        if spp_ids is not None:
            mus, widths = mus[spp_ids], widths[spp_ids]
        return _pres_prob_matrix(self._to_spline_space(site_env),
                                 self._to_spline_space(mus), widths,
                                 use_multivar_normal=self._use_multivar_normal_niche,
                                 prob_pres_thresh_round_to_1=self._prob_pres_thresh_round_to_1,
                                )


    def _niche_arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        '''
        gather all species' niche centres (raw units), intrinsic niche widths s
        (spline-scaled units; each (n_spp, K)), and max Poisson lambdas (n_spp,),
        in species-ID order (rebuilt from `self.spp` each time, so edits to
        species propagate)
        '''
        ids = range(self.gamma)
        mus = np.array([[n[0] for n in self.spp[s].niche] for s in ids], dtype=float)
        sigmas = np.array([[n[1] for n in self.spp[s].niche] for s in ids], dtype=float)
        lambdas = np.array([self.spp[s].max_poisson_lambda for s in ids], dtype=float)
        return mus, sigmas, lambdas


    def _sim_comms(self,
                   verbose: Optional[bool] = None,
                   timeit: Optional[bool] = None,
                   debug: Optional[bool] = None,
                   chunk_size: int = 5000,
                  ) -> None:
        '''
        Simulate the complete (true) community at every site in `self.sites`,
        storing a list of {species ID: abundance} dicts as `self.comms`.

        Model, for site i and species s:
            P_si = probability of presence (see `_pres_prob_matrix`)
            Z_si ~ Bernoulli(P_si)                         (is the species there?)
            N_si = max(1, Poisson(P_si * lambda_s)), if Z_si = 1  (how many individuals?)

        NOTE: abundances of present species are clipped to a minimum of 1, so
              every Bernoulli presence is a real presence (probability of
              presence is exactly P); where P * lambda is small (niche edges,
              low-lambda species) this piles probability mass onto N = 1
        NOTE: environmental axes are treated as independent, even though we
              could fold in cross-layer correlation to account for chance
              non-independence between environmental axes
        NOTE: presence ignores spatial autocorrelation in real species
              (no information on whether the species is present in neighbouring
              cells is used); spatial structure arises only via the environment
        '''
        if verbose is None:
            verbose = self._verbose
        if timeit is None:
            timeit = self._timeit
        if debug is None:
            debug = self._debug
        if timeit:
            start = time.time()
        if verbose:
            print(f"\n\n\tSIMULATING COMMUNITIES AT ALL {self.n_sites} CELLS...\n\n")
        # (n_sites, K) table of environmental values, row-major like self.sites
        site_env = np.stack([e.ravel() for e in self.env], axis=1)
        _, _, lambdas = self._niche_arrays()
        comms = []
        # NOTE: process sites in chunks, to cap memory use at roughly
        #       chunk_size x n_spp x K floats
        for start_i in range(0, self.n_sites, chunk_size):
            if verbose:
                print(f"\t{np.round(100 * start_i / self.n_sites, 1)}% complete...")
            # STEP 1: presence probabilities, (chunk, n_spp)
            P = self._pres_probs(site_env[start_i:start_i + chunk_size])
            # STEP 2: Bernoulli presences (uniform draw < P has probability P)
            Z = self._rng.random(P.shape) < P
            # STEP 3: Poisson abundances, clipped to >= 1, kept only where present
            N = np.maximum(self._rng.poisson(P * lambdas[None, :]), 1) * Z
            # STEP 4: store each site's community as {species ID: abundance >= 1}
            for row in N:
                present = np.nonzero(row)[0]
                comms.append(dict(zip(present.tolist(), row[present].tolist())))
            if debug:
                print(f"\t\tmean P = {P.mean():.3f}; mean richness = {Z.sum(axis=1).mean():.1f}; "
                      f"mean N per site = {N.sum(axis=1).mean():.1f}")
        assert len(comms) == self.n_sites
        self.comms = comms
        # NOTE: species absent from every cell are kept (gamma is the size of
        #       the regional pool), but reported
        if verbose:
            present = set().union(*[c.keys() for c in comms])
            print(f"\t{self.gamma - len(present)} of {self.gamma} species "
                  "absent from every cell")
        # store and report runtime, as needed
        if timeit:
            stop = time.time()
            runtime_sec = stop-start
            self._runtime_sim_comms = runtime_sec
            if verbose:
                print(("\n\n\tALL COMMUNITIES SIMULATED IN "
                       f"{np.round(self._runtime_sim_comms/60, 2)} "
                       "MINUTES.\n\n"))


    def save_to_file(self, filepath):
        '''
        Save entire `Sim` object to a pickle file (i.e., .pkl).

        Parameters
        ----------
        filepath : str
            Destination path; must end with '.pkl'.

        Returns
        -------
        None
        '''
        assert filepath.endswith('.pkl')
        with open(filepath, "wb") as f:
            dill.dump(self, f)


    @classmethod
    def load_from_file(cls, filepath):
        '''
        Load a `Sim` object from a pickle file (i.e., .pkl).

        Parameters
        ----------
        filepath : str
            Path to the pickle file to load; must end with '.pkl'.

        Returns
        -------
        Sim
            The restored `Sim` object.

        '''
        assert filepath.endswith('.pkl')
        with open(filepath, "rb") as f:
            return dill.load(f)


    def _get_site_indices(self, survey_sites):
        '''
        Returns the integer site indices pertaining to each of a list of survey
        sites, which can be directly used to index self.sites or self.comms.
        '''
        if survey_sites is None:
            list_inds = [*range(self.n_sites)]
        else:
            # NOTE: each survey point observes the community of the cell it falls
            #       in (cells include their lower/left edges); because sites are
            #       stored in row-major order, that cell's index is row*ncol + col
            #       (e.g., on a 7-row x 5-col landscape, (x, y) = (0.76, 6.3) lies
            #       in row 0, col 0 -> index 0; (4.2, 0.1) in row 6, col 4 -> 34)
            rows, cols = self._xy_to_rc(survey_sites)
            list_inds = (rows * self._dims[1] + cols).tolist()
        return list_inds


    def sim_obs(self,
                scheme: str = 'perfect',
                abund: bool = True,
                absen: bool = True,
                survey_sites: List[Tuple[float]] = None,
                effort: Optional[Union[int, float, list, tuple, np.ndarray]] = None,
                by_detect_prob: bool = False,
                save: bool = False,
                site_survey_filepath: str = None,
                save_env: bool = False,
                env_raster_filepath: str = None,
                allow_overwrite: bool = False,
                verbose: Optional[bool] = None,
                timeit: Optional[bool] = None,
                debug: Optional[bool] = None,
               ) -> pd.DataFrame:
        '''
        Simulate observed species samples from a community.

        Simulates observations at all survey_sites using the given scheme
        (defaults to 'perfect', which simply returns the complete
        simulated communities at each site), site-specific measures of effort
        (defaults to None, which returns a single 'opportunistic' sighting),
        and whether sampling probabilities should be determined as a function of
        relative abundances and/or species' intrinsic detection probabilities
        (both default to None, which yields uniform sampling probabilities
        across all individuals)

        Returns a pandas.DataFrame of observations, with site-by-species (i x
        j) matrix structure for abundance-absence and presence-absence data,
        or with one row per species obseration for presence-only data

        Parameters
        ----------
        scheme : str
            Sampling scheme to use. Can be one of:
            - ``'perfect'`` : perfect detection, no sampling error.
            - ``'sample'`` : stochastic sampling of the underlying community.
        abund : bool, default True
            If True, report species' sampled abundances. If False, report presence
            only. Combines with `absen` to determine output data type (see Notes).
        absen : bool, default True
            If True, include species' absences (zero counts) in the output.
            Combines with `abund` to determine output data type (see Notes).
        survey_sites : list of (x, y) tuples, (n, 2) array, or None, default None
            Continuous (x, y) coordinates of all sites to be sampled (see the
            `Sim` docstring for the coordinate convention; `draw_survey_sites`
            generates these). Each survey observes the community of the cell it
            falls in; several surveys may fall in the same cell. If None,
            defaults to one survey at the centre of every raster cell.
        effort : float, or int, or vectorlike, or None, default None
            Per-site sampling effort on the [0, 1] interval, i.e. the fraction
            of all individuals at the site that are observed (1 = whole
            community observed, i.e. a census).
            Can be a scalar (same effort at all survey sites) or a vectorlike
            with one value per survey site (in the order of `survey_sites`, or of
            `Sim.sites` if `survey_sites` is None).
            Defaults to None, which returns a single (opportunistic) observation
            per site.
        by_detect_prob : bool, default False
            If True, each individual's probability of being seen is scaled by
            its species' detection probability (see Notes).
        save : bool, default False
            If True, saves results to file (ready for GDM input).
        site_survey_filepath : str, default None
            If `save` is True, a filepath must be provided for the site-survey
            data to be saved to (and it must end with '.csv').
        save_env : bool, default False
            If True (and if `save` also True), saves landscape to a raster file
            as well.
        env_raster_filepath : str, default None
            If `save_env` is True, a filepath must be provided for the
            environment raster to be saved to (and it must end with '.tif').
        allow_overwrite: bool, default False
            Whether or not to allow existing files to be overwritten.
        verbose : bool, default False
            If True, print progress and diagnostic information.
        timeit : bool, default False
            If True, print the total runtime of the function.
        debug : bool, default False
            If True, print information useful for debugging.

        Returns
        -------
        pandas.DataFrame
            For abundance-absence and presence-absence data, one row per
            sampling site, with site IDs and coordinates in 'site',
            'x', and 'y' columns and counts of species i in 'spp<i>' columns.
            For abundance-only and presence-only data, one row per species
            observation.

        Notes
        -----
        `abund` and `absen` jointly determine the output data type:

        - ``abund=True, absen=True``   : abundance-absence data (counts, with
          zeros for undetected species).
        - ``abund=True, absen=False``   : abundance-only data (counts for only
          species that were observed)
        - ``abund=False, absen=True``  : presence-absence data (1/0, with
          undetected species shown as 0).
        - ``abund=False, absen=False`` : presence-only data (only detected
          species are included, no zeros).

        With scheme='sample', observations follow one of two standard models:

        - effort given (structured surveys): binomial thinning. Each individual
          is seen independently with probability p_s = effort * d_s (if
          `by_detect_prob`; d_s = the species' detection probability), or
          p_s = effort (otherwise), so reported counts are
          C_s ~ Binomial(N_s, p_s). Abundant species are thus always more
          likely to be observed. Without detection weighting, effort = 1
          returns the complete census.
        - effort None (opportunistic records): one reported individual per
          survey, its species drawn in proportion to N_s * d_s (or N_s).

        Zeros in the output (absen=True) mix true absences with present but
        unobserved species, as in real data; compare against
        `sim_obs(scheme='perfect')` to tell them apart.
        '''
        # handle sampling-scheme arguments
        assert scheme in ['perfect', 'sample']
        if survey_sites is not None:
            survey_sites = [tuple(map(float, s)) for s in np.asarray(survey_sites, dtype=float)]
            assert np.all([len(s) == 2 for s in survey_sites])
        # get the site-indices associated with the input survey sites
        site_inds = self._get_site_indices(survey_sites)
        n_surveys = len(site_inds)
        # one effort value per survey site
        if effort is not None:
            if np.isscalar(effort):
                assert 0 <= effort <= 1, f"effort must be in [0, 1]; got {effort}"
                efforts = np.full(n_surveys, float(effort))
            else:
                efforts = np.asarray(effort, dtype=float)
                assert efforts.shape == (n_surveys,), (
                    f"effort vector needs one value per survey site ({n_surveys}); "
                    f"got shape {efforts.shape}")
                assert np.all((efforts >= 0) & (efforts <= 1)), (
                    f"efforts must be in [0, 1]; got range {efforts.min()} to {efforts.max()}")
        else:
            efforts = None
        if save:
            assert site_survey_filepath is not None
            assert site_survey_filepath.endswith('.csv')
            if not allow_overwrite:
                assert not os.path.isfile(site_survey_filepath)
        if save_env:
            assert env_raster_filepath is not None
            assert env_raster_filepath.endswith('.tif')
            if not allow_overwrite:
                assert not os.path.isfile(env_raster_filepath)
        if verbose is None:
            verbose = self._verbose
        if timeit is None:
            timeit = self._timeit
        if debug is None:
            debug = self._debug
        if timeit:
            start = time.time()
        if verbose:
            if scheme == 'perfect':
                label = 'PERFECT '
            elif scheme == 'sample':
                label = ''
            print(f"\n\n\tSIMULATING {label}SAMPLING "
                  "AT SURVEY POINTS...\n\n")
        # just take (copies of) the communities, if scheme is 'perfect'...
        # NOTE: copies, so that adding absences below can't alter the true communities
        if scheme == 'perfect':
            obs = [dict(self.comms[i]) for i in site_inds]
        # ...otherwise, get list of simulated observations at each site
        elif scheme == 'sample':
            obs = []
            tot = len(site_inds)
            for i, comm in enumerate([self.comms[i] for i in site_inds]):
                if verbose and i % 100 == 0:
                    print(f"\t{np.round((i+1)/tot*100, 1)}% complete...")
                if efforts is not None:
                    effort = efforts[i]
                else:
                    effort = None
                ob = self._sim_sample(comm=comm,
                                      effort=effort,
                                      by_detect_prob=by_detect_prob,
                                     )
                obs.append(ob)
        # convert abundances to presences, if needed
        if not abund:
            obs = [{k: min((1, v)) for k,v in d.items()} for d in obs]
        # add absences for unobserved species, if needed
        if absen:
            for ob in obs:
                for spp in self.spp.keys():
                    if spp not in ob:
                        ob[spp] = 0
        # save data, if needed
        if abund:
            bio_data_type = 'abun'
        else:
            bio_data_type = 'pres'
        site_surv_df = self._prep_output_data(surveys=obs,
                                              survey_pts=survey_sites,
                                              bio_data_type=bio_data_type,
                                              absen=absen,
                                              save_site_surveys=save,
                                              site_survey_filepath=site_survey_filepath,
                                              save_env_rast=save_env,
                                              env_rast_filepath=env_raster_filepath,
                                             )
        return site_surv_df


    def _sim_sample(self,
                    comm: Dict[int, int],
                    effort: Optional[float] = None,
                    by_detect_prob: bool = False,
                   ) -> Dict[int, int]:
        '''
        simulate the observations a virtual ecologist reports from one community

        Two modes, matching the two standard observation models in the
        biodiversity-survey literature:

        1. Structured survey (effort given, in [0, 1]): 'binomial thinning'.
           Every individual present is seen independently with probability
               p_s = effort * d_s   (by_detect_prob=True; d_s = species' detection prob.)
               p_s = effort         (otherwise)
           so the reported count is C_s ~ Binomial(N_s, p_s), independently for
           each species. Nothing is removed or double-counted, and abundant
           species are automatically more likely to be detected at least once
           (P(seen) = 1 - (1 - p_s)^N_s). This is the observation model of
           N-mixture and occupancy models.
           (e.g., N_s = 10, effort = 0.5, d_s = 0.4 -> p_s = 0.2, expected count 2)
           Without detection weighting, effort = 1 returns the complete census.

        2. Opportunistic record (effort None): a single reported individual,
           whose species is drawn with probability proportional to N_s * d_s
           (or N_s), i.e. one draw from the thinned point process of sightings
           assumed by presence-only models.

        NOTE: detection probability is a per-species constant (no site, observer,
              or temporal variation), and there are no false positives
        '''
        # species present and their abundances (communities hold only N >= 1)
        spp_ids = np.array(list(comm.keys()), dtype=int)
        counts = np.array(list(comm.values()), dtype=int)
        assert np.all(counts >= 1), f"community holds non-positive abundances: {comm}"
        # empty community -> empty sample
        if counts.sum() == 0:
            return {}
        # per-species detection probabilities (all 1 if detection isn't modelled)
        if by_detect_prob:
            d = np.array([self.spp[s].prob_detect for s in spp_ids], dtype=float)
            assert not np.any(np.isnan(d)), ("by_detect_prob=True but some species "
                                             "have no detection probability")
        else:
            d = np.ones(len(counts))
        if effort is not None:
            # MODE 1: binomial thinning of every species' individuals
            assert 0 <= effort <= 1, f"effort must be in [0, 1]; got {effort}"
            observed = self._rng.binomial(counts, effort * d)
        else:
            # MODE 2: one opportunistic record, species chosen in proportion to
            #         its expected number of sightings, N_s * d_s
            w = counts * d
            observed = np.zeros(len(counts), dtype=int)
            if w.sum() > 0:
                observed[self._rng.choice(len(counts), p=w / w.sum())] = 1
        # reported counts can never exceed true counts
        assert np.all(observed <= counts)
        return {int(s): int(c) for s, c in zip(spp_ids, observed) if c > 0}


    def _convert_wide_to_long_survey_df(self,
                                        df,
                                        drop_absen=True,
                                        drop_abund=True,
                                       ):
        '''
        Convert a site-by-species pd.DataFrame to one that just has a single
        row per species observation.
        '''
        # pivot
        df_melt = df.melt(id_vars=['site',
                                   'x',
                                   'y'],
                          value_vars=[c for c in df.columns if c.startswith('spp')],
                          var_name='spp',
                          value_name='abund',
                         )
        # recast species as integers
        df_melt['spp'] = [int(v.lstrip('spp')) for v in df_melt['spp'].values]
        # resort
        df_melt = df_melt.sort_values(['site', 'spp'])
        # drop zeros, for abundance-only or presence-only data
        if drop_absen:
            df_melt = df_melt[df_melt['abund']>0]
        # drop the abund column, if presence-only
        if drop_abund:
            df_melt = df_melt.drop(labels=['abund'], axis=1)
        return df_melt


    def _prep_output_data(self,
                          surveys: List[Dict[int, int]],
                          survey_pts: List[Tuple[float]] = None,
                          bio_data_type: str = 'abun',
                          absen: bool = True,
                          save_site_surveys: bool = False,
                          site_survey_filepath: str = 'lovebirds_site_survey.csv',
                          save_env_rast: bool = False,
                          env_rast_filepath: str = 'lovebirds_env_rast.tif',
                         ) -> None:
        '''
        Prep a set of files for ouput.

        Abundance-absence and presence-absence data are formatted to match inputs
        for the basic R script for running GDM (a site-by-species table).
        Abundance-only and presence-only data just have a row per species
        observation.
        '''
        # create and save 'site-survey' table
        # (sites in rows, species in columns)
        n_spp = self.gamma
        n_sites = len(surveys)
        # NOTE: adding 3 to include a site column and x and y columns
        add_cols = 3
        site_surv_mat = np.zeros((n_sites, n_spp+add_cols))
        # NOTE: add site column
        site_surv_mat[:, 0] = [*range(len(surveys))]
        if survey_pts is None:
            assert n_sites == self.n_sites, ("without survey points, surveys must "
                                             "correspond one-to-one to Sim.sites")
        for i, survey in enumerate(surveys):
            # add x and y survey-point columns
            # NOTE: both survey points and Sim.sites are north-up (x, y)
            #       coordinates, matching the GeoTIFF written by `_write_env_raster`
            pt = survey_pts[i] if survey_pts is not None else self.sites[i]
            site_surv_mat[i, 1] = pt[0]
            site_surv_mat[i, 2] = pt[1]
            for j, abund in survey.items():
                site_surv_mat[i, j+add_cols] = abund
        # convert counts to presences, if needed
        if bio_data_type == 'pres':
            site_surv_mat[:, 3:] = np.clip(site_surv_mat[:, 3:], a_min=None, a_max=1)
        site_surv_df = pd.DataFrame(site_surv_mat)
        site_surv_df.columns = ['site', 'x', 'y'] + [f'spp{i}' for i in range(n_spp)]
        # reformat as a simple 'species list' table, if no absences are to be
        # included (and drop the abund-column, if this is presence-only data
        # ratehr than abundance-only... recognizing that the latter is a bit odd)
        if not absen:
            site_surv_df = self._convert_wide_to_long_survey_df(site_surv_df,
                                                                drop_absen=True,
                                                                drop_abund=bio_data_type=='pres',
                                                               )
        if save_site_surveys:
            site_surv_df.to_csv(site_survey_filepath, index=False)
            print("\n\tSITE-DATA TABLE SAVED TO DISK.\n")
        # create and save environmental raster
        if save_env_rast:
            self._write_env_raster(env_rast_filepath)
        return site_surv_df


    def _write_env_raster(self, env_rast_filepath: str) -> None:
        '''
        write the environmental layers to a multiband GeoTIFF whose georeferencing
        matches the Sim's north-up coordinate convention (top-left corner at
        (0, nrow), 1-unit cells), so that the (x, y) columns of output tables
        extract the values of the cells their communities were simulated in
        '''
        ydim, xdim = self.env.shape[1], self.env.shape[2]
        n_bands = self.env.shape[0]
        # NOTE: just a stand-in projected EPSG, to avoid CRS issues
        crs = 'EPSG:3857'
        transform = rio.transform.from_origin(0, ydim, 1, 1)
        with rio.open(env_rast_filepath,
                      'w',
                      driver='GTiff',
                      height=ydim,
                      width=xdim,
                      count=n_bands,
                      dtype=self.env.dtype,
                      crs=crs,
                      transform=transform) as dst:
            for n in range(n_bands):
                dst.write(self.env[n], n + 1)
        print("\n\tENV RAST SAVED TO DISK.\n")


    def draw_survey_sites(self,
                          n: int,
                          sampling_weights: Optional[rasterlike] = None,
                          replace: bool = True,
                          seed: Optional[int] = None,
                         ) -> List[Tuple[float]]:
        '''
        Draw survey-site locations in continuous landscape space, optionally
        geographically biased by a raster of relative sampling weights.

        Cells are chosen with probability proportional to their weights, then
        each survey is placed uniformly at random within its cell.

        Parameters
        ----------
        n : int
            Number of survey sites to draw.
        sampling_weights : 2D np.ndarray or xarray.DataArray, or None, default None
            Relative probability that a survey falls in each cell, with the same
            shape as the landscape. Any non-negative scale is fine (weights are
            normalized internally); 0 = never sampled. Examples: a rasterized road
            network, human population density, or a distance-to-road decay
            surface. If None, sites are spatially uniformly random.
        replace : bool, default True
            If True, several surveys may fall in the same cell (realistic for
            opportunistic data). If False, at most one survey per cell.
        seed : int or None, default None
            If given, use an independent generator seeded with this value
            (reproducible site sets); otherwise use the Sim's own generator.

        Returns
        -------
        list of (x, y) tuples
            Continuous survey coordinates (see the `Sim` docstring for the
            coordinate convention), ready to pass to `sim_obs(survey_sites=...)`.
        '''
        rng = self._rng if seed is None else np.random.default_rng(seed)
        nrow, ncol = self._dims
        assert isinstance(n, (int, np.integer)) and n > 0, f"n must be a positive integer; got {n}"
        # validate and flatten the sampling weights (row-major, like Sim.sites)
        if sampling_weights is None:
            w = np.ones(nrow * ncol)
        else:
            w = np.asarray(sampling_weights, dtype=float)
            assert w.shape == self._dims, (
                f"sampling_weights must have the landscape's shape {self._dims}; got {w.shape}")
            assert not np.any(np.isnan(w)), (
                f"sampling_weights contains {np.sum(np.isnan(w))} NaNs; set those cells "
                "explicitly (e.g., 0 = never sampled)")
            assert np.all(w >= 0), f"sampling_weights must be non-negative; min = {w.min()}"
            assert w.sum() > 0, "sampling_weights are all zero"
            w = w.ravel()
        if not replace:
            assert n <= np.sum(w > 0), (f"cannot draw {n} sites without replacement from "
                                        f"{np.sum(w > 0)} cells with nonzero weight")
        # STEP 1: choose cells in proportion to their weights
        cells = rng.choice(nrow * ncol, size=n, replace=replace, p=w / w.sum())
        rows, cols = np.divmod(cells, ncol)
        # STEP 2: place each survey uniformly at random within its cell
        # NOTE: y counts up from the bottom, whereas rows count down from the top
        xs = cols + rng.random(n)
        ys = (nrow - 1 - rows) + rng.random(n)
        return [(float(x), float(y)) for x, y in zip(xs, ys)]


    def run_GDM(self,
                surveys: Optional[pd.DataFrame] = None,
                gdm_data_type: str = 'abun',
                gdm_knots: str = 'input',
                site_survey_filepath: str = 'lovebirds_site_survey.csv',
                env_rast_filepath: str = 'lovebirds_env_rast.tif',
                delete_intermed_files: bool = False,
                fits_filepath: str = 'lovebirds_GDM_fits.csv',
                pca_rast_filepath: str = 'lovebirds_GDM_env_rast_PCA.tif',
                plot_it: bool = False,
                plot_fenv_input: bool = True,
                plot_title: str = '',
                verbose: bool = False,
                implementation: str = 'r', # NOTE: 'r' runs GDM using the Fitzpatrik
                                            #       et al. code;
                                            #       'py' runs GDM hastily ported to
                                            #       Python by Claude (since I suddenly
                                            #       stopped being able to install R's
                                            #       'gdm' package and didn't feel like
                                            #       wasting more time debugging), 
                                            # which it's worth noting is much slower,
                                            #       lacking the Cpp optimizer.
               ) -> None:
        '''
        Run Generalized Dissimilarity Modeling (GDM) on simulatedcommunity
        data.

        Prepares the site-by-species survey table and environmental
        raster, writes them to disk, then runs GDM using either R's `gdm`
        package (via an Rscript subprocess, if available) or
        else a minimalist Python port of GDM (ported by Claude, as a standin).
        Attaches the results (fitted fEnvs curves and PCA-transformed raster)
        as attributes on the Sim.

        Parameters
        ----------
        surveys : pandas.DataFrame or None, default None
            A wide-format site-by-species table, as returned by
            `sim_obs(..., absen=True)` (columns 'site', 'x', 'y', 'spp0', ...).
            If None, uses a perfect census of every cell
            (`sim_obs(scheme='perfect')`).
        gdm_data_type : str, default 'abun'
            Either ``'abun'`` (abundance data) or ``'pres'``
            (presence/absence data).
        gdm_knots : {'input', 'default'}, default 'input'
            How GDM's I-splines are specified. 'input' fits each layer on
            exactly the knots (and spline order) of the Sim's input f(Env),
            so GDM's spline family contains the true f(Env) and could in
            principle recover it exactly. 'default' uses GDM's default of 3
            basis functions with knots at quantiles of the site data (as an
            analyst who doesn't know the true splines would). 'input' is
            currently only implemented for the Python GDM.
        site_survey_filepath : str, default 'lovebirds_site_survey.csv'
            Path to write the site-by-species survey table to.
        env_rast_filepath : str, default 'lovebirds_env_rast.tif'
            Path to write the environmental raster to.
        delete_intermed_files : bool, default False
            If True, delete `site_survey_filepath`
            and `env_rast_filepath` after GDM has run
            (and try to delete `fits_filepath` and
            `pca_rast_filepath` as well).
        fits_filepath : str, default 'lovebirds_GDM_fits.csv'
            Path the fitted I-spline curves are written to
            (for R implementation only).
        pca_rast_filepath : str, default 'lovebirds_GDM_env_rast_PCA.tif'
            Path the GDM-transformed PCA raster is written to
            (for R implementation only).
        plot_it : bool, default False
            If True, call `self.plot` after GDM has run.
        plot_fenv_input : bool, default True
            Passed through to `self.plot` if `plot_it` is True.
        plot_title : str, default ''
            Passed through to `self.plot` if `plot_it` is True.
        verbose : bool, default False
            If True, print progress information (including the exact
            Rscript command run, if applicable).
        implementation : str, default 'r'
            Either ``'r'`` (run GDM via R's `gdm` package, invoked as a
            subprocess) or ``'py'`` (use the Python port of GDM). Falls
            back automatically from ``'r'`` to ``'py'`` (with a warning)
            if `Rscript` or the R `gdm` package aren't available, or if the
            R run fails. Note that the Python implementation was simply ported
            from R's `gdm` package by Claude, and it runs considerably
            slower it lacks the support of the R package's compiled (C++) optimizer.

        Returns
        -------
        gdm_fits : pandas.DataFrame
            Fitted I-spline curves, one x/y column pair per environmental
            raster band.
        pca_rast_rescaled : xarray.DataArray
            A raster of the top three PCs from the GDM transform, min-max
            rescaled by band, and padded with all-zero bands if
            fewer than 3 environmental layers were used.

        Notes
        -----
        As a side effect, this also sets `self.gdm_fits`,
        `self.gdm_pca_rast`, and, for each `fEnv` in `self.fenvs`, its
        `x_gdm_fit` / `y_gdm_fit` attributes.
        '''
        assert isinstance(gdm_data_type, str)
        assert gdm_data_type in ['abun', 'pres']
        assert implementation in ['r', 'py']
        print(f"\n\nRUNNING GDM...\n\n")
        # use a perfect census of every cell, if surveys were not provided
        if surveys is None:
            surveys = self.sim_obs(scheme='perfect',
                                   abund=(gdm_data_type == 'abun'),
                                   absen=True,
                                   verbose=False,
                                   timeit=False,
                                  )
        assert isinstance(surveys, pd.DataFrame), "`surveys` must be a DataFrame from `sim_obs`"
        assert list(surveys.columns[:3]) == ['site', 'x', 'y'], (
            "`surveys` must be a wide-format site-by-species table, "
            "i.e. the output of `sim_obs(..., absen=True)`")
        spp_cols = [c for c in surveys.columns if c.startswith('spp')]
        assert len(spp_cols) == self.gamma
        site_surv_df = surveys.copy()
        # convert counts to presences, if running GDM on presence-absence data
        if gdm_data_type == 'pres':
            site_surv_df[spp_cols] = np.clip(site_surv_df[spp_cols], a_min=None, a_max=1)
        # NOTE: drop survey sites that recorded no species: they carry no
        #       compositional information, but would add spurious maximal
        #       dissimilarities (Bray-Curtis = 1) against every non-empty site,
        #       and undefined ones (0/0) against each other
        empty = site_surv_df[spp_cols].values.sum(axis=1) == 0
        n_empty, n_tot = int(empty.sum()), len(site_surv_df)
        assert n_empty < n_tot, "every survey site recorded zero species; cannot run GDM"
        print(f"\tGDM: dropped {n_empty} of {n_tot} survey sites "
              f"({100 * n_empty / n_tot:.1f}%) with no recorded species")
        site_surv_df = site_surv_df.loc[~empty]
        # save GDM input data
        site_surv_df.to_csv(site_survey_filepath, index=False)
        self._write_env_raster(env_rast_filepath)
        if implementation == 'r':
            if shutil.which("Rscript") is None:
                warnings.warn("Rscript was not found on the system. "
                              "Skipping GDM analysis. Please ensure R is installed and "
                              "Rscript is available on your PATH.\n"
                              "Meanwhile, defaulting to slower Python implementation of GDM.\n\n",
                              RuntimeWarning,
                             )
                implementation = 'py'
        assert gdm_knots in ('input', 'default'), (
            f"gdm_knots must be 'input' or 'default'; got {gdm_knots!r}")
        if implementation == 'r' and gdm_knots == 'input':
            # NOTE: R gdm's I-spline family isn't yet matched to f(Env)'s
            #       (TODO before submission), so fail rather than silently
            #       fitting a different spline family
            raise NotImplementedError("gdm_knots='input' is not yet implemented "
                "for R's gdm; use implementation='py' or gdm_knots='default'")
        if implementation == 'r':
            # run R script
            if gdm_data_type == 'abun':
                abund = 'TRUE'
            else:
                abund = 'FALSE'

            r_script = files("lovebirds").joinpath("_r", "run_gdm.R")
            with as_file(r_script) as script_path:
                R_cmd = ["Rscript",
                         "--vanilla",
                         str(script_path),
                         site_survey_filepath,
                         env_rast_filepath,
                         abund,
                         fits_filepath,
                         pca_rast_filepath,
                        ]
                if verbose:
                    print(f"\tNOW RUNNING: > {R_cmd}\n")
                result = subprocess.run(R_cmd,
                                        capture_output=True,
                                        text=True,
                                       )
            if result.returncode != 0:
                warnings.warn("The R GDM analysis failed. "
                              "This may indicate that R and/or the R 'gdm' package "
                              "are not properly installed.\n"
                              f"R output:\n{result.stderr}\n"
                              "Meanwhile, defaulting to slower Python implementation of GDM.\n\n",
                              RuntimeWarning,
                             )
                implementation = 'py'
            else:
                # read and return results
                gdm_fits = pd.read_csv(fits_filepath)
                pca_rast = rxr.open_rasterio(pca_rast_filepath)
        if implementation == 'py':
            site_survey_df = pd.read_csv(site_survey_filepath)
            env_rast = rxr.open_rasterio(env_rast_filepath)
            # NOTE: 'input' fits GDM on the true f(Env) knots, at degree
            #       order - 1 (the same spline space as the f(Env) I-splines),
            #       so recovery is limited by the data, not the spline basis
            #       (DETH, 2026-12-15); 'default' mimics GDM's defaults
            if gdm_knots == 'input':
                knots = [f.knots for f in self.fenvs]
                degree = self.fenvs[0].order - 1
                assert all(f.order == self.fenvs[0].order for f in self.fenvs), (
                    "all f(Env) must share one spline order to fit GDM on input knots")
            else:
                knots, degree = None, 3
            gdm_fits, pca_rast = pygdm.run_GDM(site_table=site_survey_df,
                                               env_raster=env_rast,
                                               abund=gdm_data_type=='abun',
                                               geo=False,
                                               n_splines=3,
                                               curve_points=200,
                                               max_iter=100,
                                               knots=knots,
                                               degree=degree,
                                              )
        # min-max scale raster (comes in as 0-255 from R, or centered on 0 from
        # py implementation)
        pca_rast_rescaled = _rescale_arr(pca_rast, by_rast_band=True)
        # save the output GDM fits and raster to their Sim attributes
        self.gdm_fits = gdm_fits
        for i, fenv in enumerate(self.fenvs, start=1):
            fenv._add_GDM_fit(x_gdm_fit=self.gdm_fits[f"x.env_rast_{i}"],
                              y_gdm_fit=self.gdm_fits[f"y.env_rast_{i}"],
                             )
        # extend the first axis of the GDM PC raster to length 3, if necessary,
        # by providing layers of all 0s
        n_lyrs_add = 3 - pca_rast_rescaled.shape[0]
        if n_lyrs_add > 0:
            # NOTE: name of the layer dimension differs between the R ('band') and
            #       Python ('component') implementations
            lyr_dim = pca_rast_rescaled.dims[0]
            pca_rast_rescaled = xr.concat([pca_rast_rescaled,
                    pca_rast_rescaled[:n_lyrs_add, :, :]*0], dim=lyr_dim)
            # NOTE: update the 'long_name' field
            pca_rast_rescaled = pca_rast_rescaled.assign_attrs({'long_name':
                                                        ['PC1', 'PC2', 'PC3']})
        self.gdm_pca_rast = pca_rast_rescaled
        if plot_it:
            self.plot(scatter_points=False,
                      plot_fenv_input=plot_fenv_input,
                      title=plot_title,
                      save=False,
                     )
        # delete intermediate files, if indicated
        if delete_intermed_files:
            os.remove(site_survey_filepath)
            os.remove(env_rast_filepath)
            # try to delete fitted fEnv and PCA raster files too, but if the R
            # run failed they may not have been successfully created, so in
            # that case just skip on by
            try:
                os.remove(fits_filepath)
                os.remove(pca_rast_filepath)
            except Exception:
                pass
        return gdm_fits, pca_rast_rescaled


    def plot(self,
             scatter_points: bool = True,
             plot_fenv_input: bool = True,
             title: str = '',
             save: bool = False,
             fig_filepath: str = None,
            ) -> None:
        '''
        Plot a summary figure of the simulation.

        Plot includes environmental layers,
        their fitted/input f(Env) curves, observed alpha-diversity across
        all rasters cells with communities, and an RGB raster of the top three
        PCs from a GDM PCA transform.

        Note: Requires `run_GDM` to have already been run (uses
        `self.gdm_pca_rast`).

        Parameters
        ----------
        scatter_points : bool, default True
            If True, overlay community point loations on the environmental
            raster and the PCA raster.
        plot_fenv_input : bool, default True
            If True, include each layer's originally specified (input)
            f(Env) curve alongside its GDM fit.
        title : str, default ''
            Overall figure title.
        save : bool, default False
            If True, save the figure to the filepath indicated by
            `fig_filepath`.
        fig_filepath : str, default None
            Filepath to save figure to, if `save` == True.


        Returns
        -------
        matplotlib.figure.Figure
            The assembled figure.
        '''
        fig = plt.figure(figsize=(16,16))
        fig.suptitle(title)
        gs = fig.add_gridspec(80, 100)

        # plot environment rasters
        # NOTE: extent puts the axes in landscape (x, y) coordinates (north up),
        #       so that site points overlay correctly
        nrow, ncol = self._dims
        extent = (0, ncol, 0, nrow)
        axwidth = int(100/self.env.shape[0])-1
        for i, e in enumerate(self.env):
            ax = fig.add_subplot(gs[:20,
                                    (i*axwidth)+(i*1):((i+1)*axwidth)+((i+1)*1)])
            img = ax.imshow(e,
                            vmin=self._env_min_vals[i],
                            vmax=self._env_max_vals[i],
                            cmap=self._env_cmaps[i],
                            extent=extent,
                           )
            plt.colorbar(img)
            # add survey sites
            if scatter_points:
                for point in self.sites:
                    ax.scatter(point[0],
                               point[1],
                               color='white',
                               edgecolor='black',
                               alpha=0.8,
                               s=24,
                              )
            ax.set_title("$Env_%s$" % i, size=14)

        # plot their fEnvs
        fenv_axs = []
        for i, fenv in enumerate(self.fenvs):
                        ax = fig.add_subplot(gs[25:40,
                                    (i*axwidth)+(i*1):((i+1)*axwidth)+((i+1)*1)])
                        fenv.plot(ax=ax,
                                  legend=i==(self.env.shape[0]-1),
                                  include_input=plot_fenv_input,
                                 )
                        fenv_axs.append(ax)
        fenv_ax_max_ylim = np.max([np.max(ax.get_ylim()) for ax in fenv_axs])
        for ax in fenv_axs:
            ax.set_ylim(0, fenv_ax_max_ylim)

        # plot raster of observed alpha values at all surveyed cells
        ax = fig.add_subplot(gs[50:, :30])
        # number of species per community, laid back out on the landscape
        # (communities are stored row-major, like the rasters, and hold only
        # species with abundance >= 1)
        alpha_arr = np.array([len(comm) for comm in self.comms]).reshape(self._dims)
        img = ax.imshow(alpha_arr,
                        vmin=alpha_arr.min(),
                        vmax=alpha_arr.max(),
                        extent=extent,
                       )
        plt.colorbar(img)
        ax.set_title('α-diversity at surveyed sites', size=14)

        # plot PCA rast from GDM transform
        ax = fig.add_subplot(gs[50:, 35:65])
        self.gdm_pca_rast.plot.imshow(ax=ax)
        # add survey sites
        if scatter_points:
            for point in self.sites:
                ax.scatter(point[0],
                           point[1],
                           color='white',
                           edgecolor='black',
                           alpha=0.8,
                           s=24,
                          )
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.set_aspect('equal')
        ax.set_title('top 3 PCs from GDM transform')

        # format plot and save
        fig.subplots_adjust(hspace=.25,
                            wspace=.25,
                           )
        fig.show()
        if save:
            assert fig_filepath is not None
            fig.savefig(fig_filepath, dpi=500)
        return fig


    def plot_expec_vs_obser_sp_distr(self,
                                     sp: int,
                                     title: Optional[str] = None,
                                     cmap: str = 'viridis',
                                     save: bool = False,
                                     fig_filepath: str = None,
                                     expec_ax: Axes = None,
                                     obser_ax: Axes = None,
                                    ) -> None:
        '''
        Plot a given species' presence-probability raster (i.e., expected
        presence) and its observed presence/absence across surveyed sites.

        Parameters
        ----------
        sp : int
            Species ID (i.e., the species' key within `Sim.spp`).
        title : str or None, default None
            Overall figure title (only used if a new figure is created,
            i.e. when `expec_ax`/`obser_ax` are not provided). If None,
            defaults to "sp. {sp}", including the species' detection
            probability if set.
        cmap : str, default 'viridis'
            Colormap used for both panels.
        save : bool, default False
            If True (and a new figure was created), save the figure to
            `fig_filepath`.
        fig_filepath : str, default None
            Filepath to save figure to, if `save` == True.
        expec_ax : matplotlib.axes.Axes or None, default None
            Axes to plot the expected-distribution panel on. If either
            this or `obser_ax` is None, a new figure (with its own
            environmental-layer panels) is created instead.
        obser_ax : matplotlib.axes.Axes or None, default None
            Axes to plot the observed-distribution panel on. See
            `expec_ax`.

        Returns
        -------
        matplotlib.figure.Figure or None
            The created figure, if `expec_ax`/`obser_ax` were not
            provided; otherwise None (the panels are drawn directly onto
            the provided axes).
        '''
        # calculate map of expected distribution (presence probability at all
        # cells, using the same function the communities were simulated from)
        site_env = np.stack([e.ravel() for e in self.env], axis=1)
        expec = self._pres_probs(site_env, spp_ids=[sp])[:, 0].reshape(self._dims)
        # calculate map of cells where the species is present (0/1)
        # (communities are stored row-major, like the rasters)
        obser = np.array([float(sp in comm) for comm in self.comms]).reshape(self._dims)
        # plot both
        show_fig = False
        if expec_ax is None or obser_ax is None:
            make_fig = True
            fig = plt.figure(figsize=(14,8))
        else:
            make_fig = False
        if title is None:
            title = f"sp. {sp}"
            if self.spp[sp].prob_detect is not None:
                title = title + " ($P(detect) = %0.2f$)" % self.spp[sp].prob_detect
        if make_fig:
            fig.suptitle(title)
            gs = fig.add_gridspec(nrows=80, ncols=140)
            axs_env = [fig.add_subplot(gs[:25,
                (i*20)+(i*5):(i+1)*20+(i*5)]) for i in range(self.env.shape[0])]
            expec_ax = fig.add_subplot(gs[25:, :55])
            obser_ax = fig.add_subplot(gs[25:, 85:])
            for i, e in enumerate(self.env):
                ax = axs_env[i]
                img = ax.imshow(e,
                                vmin=self._env_min_vals[i],
                                vmax=self._env_max_vals[i],
                                cmap=self._env_cmaps[i],
                               )
                ax.set_xticks(())
                ax.set_xticks(())
                plt.colorbar(img)
                ax.set_title("$Env_%s$" % i, size=14)
        im = expec_ax.imshow(expec,
                             cmap=cmap,
                             vmin=0,
                             vmax=1,
                            )
        plt.colorbar(im, label='$P(presence)$')
        expec_ax.set_title(f'sp. {sp}: expected')
        im = obser_ax.imshow(obser,
                             cmap=cmap,
                             vmin=0,
                             vmax=1,
                            )
        plt.colorbar(im, label='$presence$')
        obser_ax.set_title(f'sp. {sp}: observed')
        if make_fig:
            fig.subplots_adjust(hspace=0.25,
                                wspace=0.25,
                               )
            fig.show()
            if save:
                assert fig_filepath is not None
                fig.savefig(fig_filepath, dpi=500)
            return fig


def run_demo(dims=(10,10),
             gamma=20,
             seed=1,
             use_env_change=False,
             gdm_implementation='r',
            ):
    """
    Run a simple, self-contained demo of lovebirds' end-to-end functionality.

    Builds a small simulated landscape, a matching set of `fEnv` functions,
    and a species pool of total richness equal to `gamma`, then simulates
    community composition across the landscape. Runs GDM on
    the resulting data and plots the results.
    Optionally repeats the whole  process again after simulating
    an environmental change event.

    Parameters
    ----------
    dims : tuple of int, default (10, 10)
        (nrow, ncol) dimensions of the simulated landscape.
    gamma : int, default 20
        Gamma diversity (i.e., number of species in the landscape-wide species pool).
    seed : int or None, default 1
        Seed for NumPy's random number generator, for reproducibility. If
        None, no seed is set.
    use_env_change : bool, default False
        If True, after the initial GDM run and plot, perturb one
        environmental layer by adding spatially autocorrelated noise, then
        re-run GDM and plotting on the changed landscape.
    gdm_implementation : str, default 'r'
        Passed through to `Sim.run_GDM`'s `implementation` argument:
        either ``'r'`` or ``'py'``.

    Returns
    -------
    Sim
        The `Sim` object created and used for the demo (reflecting its
        state after the environmental-change step, if `use_env_change`
        was True).

    """
    # behavioral params
    VERBOSE = True
    DEBUG = True
    TIMEIT = True
    PLOT_IT = True
    SAVEPLOTS = True
    USE_MULTIVAR_NORMAL_NICHE = True
    NICHE_S_MEDIAN = 0.1
    NICHE_S_LOGSD = 0.5
    NICHE_S_MIN = 0.02
    PROB_PRES_THRESH_ROUND_TO_1 = None
    MAX_POISSON_LAMBDA_ACROSS_SPP = 1000
    GDM_DATA_TYPE = 'abun'
    # NOTE: the global seed is still needed for nlmpy, which builds the demo's
    #       landscapes with numpy's global generator; the Sim gets the same seed
    #       for its own generator below
    if seed is not None:
        np.random.seed(seed)
    # param to determine number of species on whole landscape
    # (i.e., 'inventory' diversity, a la Whittaker)
    GAMMA = gamma
    # knots and coeffs for f(Env)
    knots = ([-1.5, -1, 0, 1, 1.5],
             [-1.3, -0.2, 0.2, 1.1, 1.3],
             [0, 10, 90, 100],
            )
    coeffs = ([1, 1.5, 2, 2.5, 3, 0],
              [0.1, 0.2, 0, 0.2, 6, 0],
              [0.1, 0.1, 0.1, 0.1, 0],
             )
    FENV = [fEnv(id=i, knots=k, coeffs=c) for i, (k, c) in enumerate(zip(knots,
                                                                         coeffs))]
    # landscape params
    DIMS = dims 
    ENV_H = (0.5, 0.5, 0.5)
    ADD_NOISE = True
    dist_source = np.zeros(DIMS)
    dist_source[int(DIMS[0]/2-1):int(DIMS[0]/2+1),
                int(DIMS[1]/2-1):int(DIMS[1]/2+1)] = 1
    ENV = [nlmpy.edgeGradient(nRow=DIMS[0], nCol=DIMS[1], direction=0),
           nlmpy.edgeGradient(nRow=DIMS[0], nCol=DIMS[1], direction=90),
           nlmpy.distanceGradient(dist_source),
          ]
    if ADD_NOISE:
        NOISE = [nlmpy.mpd(nRow=DIMS[0], nCol=DIMS[1], h=h) for h in ENV_H]
        ENV = [nlmpy.blendArrays([e, n]) for e, n in zip(ENV, NOISE)]
    # rescale to a normal centered on 0
    ENV = [_rescale_arr(e, new_scale=fenv._x_minmax) for fenv, e in zip(FENV, ENV)]
    # NOTE: splines must cover the full environmental space, current and
    #       future, so layer 1 starts in the lower part of its spline's range,
    #       leaving room for the (up to +0.8) environmental-change step below
    ENV_CHANGE_MAX = 0.8
    ENV[1] = _rescale_arr(ENV[1], new_scale=(FENV[1]._x_min,
                                             FENV[1]._x_max - ENV_CHANGE_MAX))
    # species-specific lambdas (for ~Pois distributions determining abundance)
    MAX_POISSON_LAMBDAS = None
    # detection probability vector (or None, to have randomly assigned)
    DETECT_PROBS = None
    # create the simulator
    sim = Sim(env=ENV,
              fenvs=FENV,
              gamma=GAMMA,
              niche_s_median=NICHE_S_MEDIAN,
              niche_s_logsd=NICHE_S_LOGSD,
              niche_s_min=NICHE_S_MIN,
              use_multivar_normal_niche=USE_MULTIVAR_NORMAL_NICHE,
              prob_pres_thresh_round_to_1=PROB_PRES_THRESH_ROUND_TO_1,
              max_poisson_lambda_across_spp=MAX_POISSON_LAMBDA_ACROSS_SPP,
              max_poisson_lambdas=MAX_POISSON_LAMBDAS,
              detect_probs=DETECT_PROBS,
              seed=seed,
              verbose=VERBOSE,
              debug=DEBUG,
              timeit=TIMEIT,
             )
    # run GDM on full communities
    sim.run_GDM(surveys=None,
                gdm_data_type=GDM_DATA_TYPE,
                implementation=gdm_implementation,
                site_survey_filepath = 'lovebirds_demo_site_survey.csv',
                env_rast_filepath = 'lovebirds_demo_env_rast.tif',
                delete_intermed_files=True,
               )
    # plot and save results
    fig = sim.plot(scatter_points=False,
                   plot_fenv_input=True,
                   title='before change'*use_env_change,
                   save=False,
                  )
    gs = fig.axes[-1].get_subplotspec().get_gridspec()
    expec_ax = fig.add_subplot(gs[65:80, 67:82])
    obser_ax = fig.add_subplot(gs[65:80, 85:])
    # plot expected vs. observed distribution for random species
    sp = [0]
    for s in sp:
        sim.plot_expec_vs_obser_sp_distr(sp=s,
                                         title=f"before change: sp {s}",
                                         cmap='viridis',
                                         save=False,
                                         expec_ax=expec_ax,
                                         obser_ax=obser_ax,
                                        )
    # deepcopy sim (just in case)
    sim_b4 = deepcopy(sim)
    if use_env_change:
        # update the environment to simulate environmental change, then rerun the
        # same set of GDM results
        increase = nlmpy.mpd(nRow=DIMS[0], nCol=DIMS[1], h=1)*ENV_CHANGE_MAX
        ENV[1] = ENV[1] + increase
        sim.update_env(ENV)
        sim.run_GDM(surveys=None,
                    gdm_data_type=GDM_DATA_TYPE,
                    implementation=gdm_implementation,
                    site_survey_filepath = 'lovebirds_demo_site_survey.csv',
                    env_rast_filepath = 'lovebirds_demo_env_rast.tif',
                   delete_intermed_files=True,
                   )
        # plot again
        fig = sim.plot(scatter_points=False,
                       plot_fenv_input=True,
                       title='after change',
                       save=False,
                      )
        gs = fig.axes[-1].get_subplotspec().get_gridspec()
        expec_ax = fig.add_subplot(gs[65:80, 67:82])
        obser_ax = fig.add_subplot(gs[65:80, 85:])
        # plot expected vs. observed distribution for random species
        sp = [0]
        for s in sp:
            sim.plot_expec_vs_obser_sp_distr(sp=s,
                                             title=f"before change: sp {s}",
                                             cmap='viridis',
                                             save=False,
                                             expec_ax=expec_ax,
                                             obser_ax=obser_ax,
                                            )
    return sim

