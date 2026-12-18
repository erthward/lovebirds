import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Union, Optional, Type
from copy import deepcopy
from nlmpy import nlmpy
from dms_variants.ispline import Isplines
import dms_variants
from scipy.stats import norm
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


# colormaps for environmental layers 1-3 (orange, teal, purple): non-primary
# hues, so nobody reads a GDM RGB composite as a mix of the layers
# NOTE: matplotlib has no sequential teal, so one is built here, white to dark
#       teal, to match the lightness range of Oranges and Purples (DETH,
#       2026-12-18)
_TEALS = mpl.colors.LinearSegmentedColormap.from_list(
    'Teals', ['#f4fbfa', '#8fd3c8', '#2a9d8f', '#0b5c55', '#05312d'])
ENV_CMAPS = [mpl.colormaps['Oranges'], _TEALS, mpl.colormaps['Purples']]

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
            span = np.nanmax(out[i]) - np.nanmin(out[i])
            # NOTE: a constant band (e.g., a GDM PC with no variance, when GDM
            #       fits a layer as flat) would give 0/0 = NaN, which blanks an
            #       RGB composite; map it to the bottom of the scale instead
            #       (i.e., that channel contributes nothing)
            if span == 0:
                warnings.warn(f"band {i} is constant; rescaled to {new_scale[0]}")
                out[i] = out[i] * 0 + new_scale[0]
                continue
            out[i] = (((out[i]-np.nanmin(out[i])) * new_range)/span) + new_scale[0]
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
                      prob_pres_thresh_round_to_1: Optional[float] = None,
                     ) -> np.ndarray:
    '''
    Probability of presence of every species at every site, in one vectorized step.

    Each species' niche is a Gaussian 'hill' in K-dimensional
    environmental space, centred on mu_s with widths sigma_s (one per axis;
    axes independent, i.e. diagonal covariance). A site is a point in that
    space. Its probability of presence is the height of that hill at the
    site, scaled so the peak is 1: P = exp(-D^2 / 2), where D^2 is the
    squared distance from the niche centre in niche-width units. It is 1 at
    the niche centre and falls off as a bell in every direction, with the
    same shape whatever the number of layers K; its contours are ellipsoids
    (e.g., P = 0.05 where D^2 = -2 ln 0.05 = 5.99).

    Parameters
    ----------
    env_vals : np.ndarray, shape (n_sites, K)
        Environmental values at each site.
    mus, sigmas : np.ndarray, shape (n_spp, K)
        Species' niche centres and widths, in the same units as env_vals
        (in a Sim, all are on the spline-scaled axes; see `Sim._pres_probs`).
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
    # STEP 2: presence probability is the Gaussian hill's height at the site,
    #         scaled to 1 at the centre: P = exp(-D^2 / 2), D^2 = sum_k z_k^2
    #         (a site 1 niche width out on one axis gets exp(-0.5) = 0.61;
    #         2 widths out gets exp(-2) = 0.14)
    # NOTE: (DETH, 2026-12-17) replaces P(chi2_K >= D^2), the probability of a
    #       draw at least as far out as the site: that is a tail probability,
    #       not a hill, and its shape changed with K (cusped at K = 1, a bell
    #       at K = 2, ever flatter-topped above), so adding even a flat layer
    #       widened every niche
    prob = np.exp(-0.5 * np.sum(z ** 2, axis=2))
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
        functions. Must have length `len(knots) + 1`, all >= 0 (so f(Env)
        is monotonic non-decreasing). The final coefficient sets f(Env)'s
        slope at the top of its range (0 = flat there); it is unconstrained,
        so GDM-fitted curves convert exactly (see `fenv_from_gdm_curve`).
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


def fenv_from_gdm_curve(x: vectorlike,
                        y: vectorlike,
                        knots: vectorlike,
                        id: int = 0,
                        order: int = 3,
                        verbose: bool = True,
                       ) -> fEnv:
    '''
    Convert a fitted GDM transformation curve into an `fEnv`, to simulate
    communities from empirically fitted turnover.

    Works with any GDM implementation, because it uses only the traced curve
    (e.g., R's `gdm::isplineExtract()` output, or the 'x.env_rast_i' /
    'y.env_rast_i' columns returned by `Sim.run_GDM`).

    f(Env) is a non-negative weighted sum of I-spline basis curves on `knots`
    (see `fEnv`). This finds the non-negative weights whose sum best matches
    the curve (non-negative least squares). If the GDM was fitted on the same
    knots and spline order (GDM degree = `order` - 1), the match is exact.

    Parameters
    ----------
    x, y : vectorlike
        The fitted curve: environmental values (ascending) and the GDM's
        transformed values at them.
    knots : vectorlike
        Knots for the `fEnv`, ascending. The first and last define the spline's
        x-range, which must span every environmental value to be simulated
        (current and future), so may extend beyond `x`; every `x` must lie
        within them.
    id : int, default 0
        `fEnv.id` of the returned object.
    order : int, default 3
        I-spline order (see `fEnv`).
    verbose : bool, default True
        If True, print the worst-case mismatch between curve and `fEnv`.

    Returns
    -------
    fEnv
    '''
    from scipy.optimize import nnls
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    knots = np.asarray(knots, dtype=float)
    assert x.shape == y.shape and x.ndim == 1, "x and y must be 1-D and the same length"
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(y)), "x and y must be finite"
    assert np.all(np.diff(x) >= 0), "x must be ascending"
    assert x.min() >= knots[0] and x.max() <= knots[-1], (
        f"curve x-range [{x.min()}, {x.max()}] must lie within the knots "
        f"[{knots[0]}, {knots[-1]}]")
    # STEP 1: evaluate each I-spline basis curve at the curve's x values,
    #         scaled by 1/n as in fEnv (columns = basis curves)
    isp = Isplines(order=order, mesh=knots, x=x)
    B = np.stack([isp.I(i) for i in range(1, isp.n + 1)], axis=1) / isp.n
    # STEP 2: GDM curves start at 0 at the lowest x, but I-splines start at 0
    #         at the lowest knot; when the knots extend below x, the fEnv
    #         must match the curve's shape, so I fit to y plus the height the
    #         basis has already reached at x.min() (an unknown offset):
    #         fit [B, -1] so the offset is estimated alongside the weights
    # NOTE: the offset is fitted as a non-negative shift of y; it is 0 when
    #       the curve starts at the lowest knot
    A = np.hstack([B, -np.ones((len(x), 1))])
    sol, _ = nnls(A, y)
    coeffs = sol[:-1]
    resid = np.max(np.abs(A @ sol - y))
    if verbose:
        h = max(y.max() - y.min(), 1e-12)
        print(f"fenv_from_gdm_curve (id {id}): max |error| = {resid:.3g} "
              f"({100 * resid / h:.2f}% of curve height)")
    return fEnv(id=id, knots=knots, coeffs=coeffs, order=order)


class Species:
    '''
    A simulated species, represented by its niche parameters, abundance
    parameter, and detection probability.

    Parameters
    ----------
    niche_centre : vectorlike
        The species' niche centre on each environmental layer, in the units of
        that layer's f(Env) y-axis (i.e., a position along the spline-scaled
        axis; see `fEnv.transform`). May lie beyond the top or bottom of a
        spline (a species whose niche only reaches into the landscape's
        environments from outside them).
    niche_width : vectorlike
        The species' intrinsic niche width s on each layer, in the same units.
    niche_centre_raw : vectorlike
        The niche centre in each layer's native units, for reporting only
        (the simulation never uses it): NaN where the centre lies beyond its
        spline's range, where native units are undefined.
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
    niche_centre, niche_width, niche_centre_raw : np.ndarray, shape (K,)
    max_poisson_lambda : float
    prob_detect : float or None

    '''
    def __init__(self,
                 niche_centre: vectorlike,
                 niche_width: vectorlike,
                 niche_centre_raw: vectorlike,
                 max_poisson_lambda: float,
                 prob_detect: float,
                ) -> None:
        # validate args
        niche_centre = np.asarray(niche_centre, dtype=float)
        niche_width = np.asarray(niche_width, dtype=float)
        niche_centre_raw = np.asarray(niche_centre_raw, dtype=float)
        assert niche_centre.shape == niche_width.shape == niche_centre_raw.shape, (
            f"niche arrays differ in shape: {niche_centre.shape}, "
            f"{niche_width.shape}, {niche_centre_raw.shape}")
        assert np.all(np.isfinite(niche_centre)), f"non-finite niche centre: {niche_centre}"
        assert np.all(niche_width > 0), f"niche widths must be > 0: {niche_width}"
        assert prob_detect is None or 0 <= prob_detect <= 1
        # assign attributes
        self.niche_centre = niche_centre
        self.niche_width = niche_width
        self.niche_centre_raw = niche_centre_raw
        self.max_poisson_lambda = max_poisson_lambda
        self.prob_detect = prob_detect


    @property
    def niche(self) -> np.ndarray:
        '''
        The species' niche as a (K, 2) array, one row per environmental layer:
        (niche centre, niche width s), i.e. the mean and SD of the niche's
        Gaussian along that layer's spline-scaled axis. Built on demand from
        `niche_centre` and `niche_width` (the stored values), so it can never
        disagree with them; read-only (set those two attributes instead).
        '''
        return np.stack([self.niche_centre, self.niche_width], axis=1)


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
        Median of the single, simulation-wide lognormal distribution from which
        each species' intrinsic niche width s is drawn, independently for every
        species and every environmental layer. In the units of the f(Env) y-axes (niche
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
    niche_centre_weights : rasterlike or None, default None
        Non-negative weight per cell (same shape as the landscape). Each
        species' niche centre starts from one 'anchor' cell, drawn with
        probability proportional to these weights, so more species are adapted
        to the environments of high-weight cells, raising alpha there. If
        None, all cells weigh equally (niche centres follow the landscape area
        of each environment). Weights act only through environment: cells with
        identical values on every axis with nonzero f(Env) slope get identical
        expected alpha. Values outside the study area are ignored (may be NaN).
    min_niche_overlap : float, default 0.05
        Every species is guaranteed a presence probability of at least this
        value in at least one cell (its anchor cell), so its chance of
        occurring somewhere on the landscape is at least this value too. Each
        niche centre is its anchor cell's spline-scaled environment plus a
        random Gaussian displacement (in units of the species' own niche
        widths), kept only if it stays within the niche ellipsoid of that
        probability (e.g., 0.05 -> its 95% ellipsoid). Some niches therefore
        sit partly outside the landscape's realized environments, so species
        can be rare on the landscape either because their niches are narrow
        or because they only reach its edge. 1 = no displacement (every niche
        centred exactly on a landscape cell's environment; a closed species
        pool); 0 = unbounded displacement (some species may have almost no
        chance of occurring).
    prob_pres_thresh_round_to_1 : float or None, default None
        If provided, any computed presence probability at or above this
        threshold is rounded up to 1.0.
    max_poisson_lambdas : vectorlike or None, default None
        Per-species ceiling values for the abundance-determining Poisson
        distribution (see `Species.max_poisson_lambda`). If None, drawn
        from a lognormal distribution (mu = 0, sigma = 2) and rescaled so
        that the largest equals `max_poisson_lambda_across_spp`.
    max_poisson_lambda_across_spp : int, default 1000
        Maximum value of the randomly drawn `max_poisson_lambdas` (assigned
        to the most abundant species).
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
                 niche_centre_weights: Optional[rasterlike] = None,
                 min_niche_overlap: float = 0.05,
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
        # per-cell weights for drawing niche centres' anchor cells (None = uniform)
        if niche_centre_weights is not None:
            w = np.asarray(niche_centre_weights, dtype=float)
            assert w.shape == tuple(env[0].shape), (
                f"niche_centre_weights must have the landscape's shape "
                f"{env[0].shape}; got {w.shape}")
            # NOTE: values are checked in _draw_anchor_cells, over the study-area
            #       mask only (weights on masked cells are ignored, so may be NaN)
            niche_centre_weights = w
        self._niche_centre_weights = niche_centre_weights
        assert 0 <= min_niche_overlap <= 1, (
            f"min_niche_overlap must be in [0, 1]; got {min_niche_overlap}")
        self.min_niche_overlap = float(min_niche_overlap)
        self._prob_pres_thresh_round_to_1 = prob_pres_thresh_round_to_1
        # store hidden utility attributes
        self._env_cmaps = ENV_CMAPS
        self._n_lyrs = len(env)
        self._dims = env[0].shape
        # store fixed params
        # NOTE: ONE median s for all layers (DETH, 2026-12-19): a layer's
        #       turnover per unit of f(Env) scales ~ 1 / its typical s, so
        #       per-layer medians would rescale the layers against each other,
        #       and GDM would misread their relative heights (2026-12-16 A3 run)
        assert np.ndim(niche_s_median) == 0, (
            "niche_s_median must be a single number (one simulation-wide "
            f"distribution); got {niche_s_median}")
        med = float(niche_s_median)
        assert med > 0 and niche_s_logsd > 0 and niche_s_min > 0, (
            "niche_s_median, niche_s_logsd, and niche_s_min must all be > 0; got "
            f"{med}, {niche_s_logsd}, {niche_s_min}")
        self.niche_s_median = med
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
        # NOTE: NaN marks cells outside the study area (e.g., ocean); a cell is
        #       in the study area (mask True) only if every layer is finite
        #       there. Masked cells keep their place in the grid (so row-major
        #       indexing of sites and comms is unchanged) but get no niche
        #       centres, no communities, and no observations
        mask = np.all(np.isfinite(env_arr), axis=0)
        assert mask.any(), "every cell is NaN in at least one layer"
        n_partial = int(np.sum(~mask & np.any(np.isfinite(env_arr), axis=0)))
        if n_partial > 0:
            print(f"\t{n_partial} cells are NaN in some layers but not others; "
                  "they are masked out")
        # NOTE: environmental change can't move the study area's edges, so a
        #       new environment must have the same mask as the original
        if hasattr(self, 'mask'):
            assert np.array_equal(mask, self.mask), (
                f"the new environment's NaN pattern differs from the original's "
                f"in {np.sum(mask != self.mask)} cells")
        # every layer must lie within its f(Env)'s defined range, in the study
        # area (transform raises an informative error otherwise)
        for fenv, e in zip(self.fenvs, env_arr):
            fenv.transform(e[mask])
        # check if the environment is different (NaNs in the same places count
        # as equal)
        env_changed = hasattr(self, 'env') and (not np.array_equal(self.env, env_arr,
                                                                  equal_nan=True))
        # store the environment as an (n_layers, nrow, ncol) array
        self.env = env_arr.reshape(self._n_lyrs, *self._dims)
        self.mask = mask
        self._env_min_vals = [np.nanmin(e) for e in self.env]
        self._env_max_vals = [np.nanmax(e) for e in self.env]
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


    def _draw_anchor_cells(self, n: int) -> np.ndarray:
        '''
        draw n study-area cells (row-major flat indices, with replacement),
        each with probability proportional to `niche_centre_weights`
        (uniform if None), to anchor species' niche centres
        '''
        m = self.mask.ravel()
        cells = np.flatnonzero(m)
        p = None
        if self._niche_centre_weights is not None:
            w = self._niche_centre_weights.ravel()[m]
            assert np.all(np.isfinite(w)), (f"niche_centre_weights has {np.sum(~np.isfinite(w))} "
                                            "non-finite values inside the study area")
            assert np.all(w >= 0), f"niche_centre_weights must be >= 0; min {w.min()}"
            assert w.sum() > 0, "niche_centre_weights are all 0 inside the study area"
            p = w / w.sum()
        return self._rng.choice(cells, size=n, replace=True, p=p)


    def _draw_niche_nudges(self, n: int) -> np.ndarray:
        '''
        Draw n K-dimensional displacements z (one per species, in units of
        that species' own niche widths) from a standard multivariate normal,
        truncated to the ellipsoid inside which the species keeps a presence
        probability of at least `min_niche_overlap` at its anchor cell.

        Picture each species' niche as a Gaussian blob in spline space, and
        its anchor cell as a point. Sliding the blob's centre away from the
        point by z (in niche-width units) leaves the point at squared
        distance sum_k z_k^2 from the centre, so its presence probability
        there is exp(-sum_k z_k^2 / 2) (see `_pres_prob_matrix`). Keeping only
        draws with sum_k z_k^2 <= -2 ln(min_niche_overlap) guarantees that
        probability is >= min_niche_overlap. Draws are
        Gaussian (most centres near the anchor, fewer far out), not uniform
        within the ellipsoid (which, in several dimensions, would put most
        centres near its surface).
        e.g., K = 3, min_niche_overlap = 0.05: keep draws with
        sum z^2 <= 5.99 (radius 2.45 niche widths); ~89% of draws are kept
        '''
        K = self._n_lyrs
        p = self.min_niche_overlap
        # NOTE: p = 1 means no displacement: centres exactly at their anchors
        if p == 1:
            return np.zeros((n, K))
        # squared radius of the ellipsoid (inf if p = 0: no truncation)
        r2 = -2 * np.log(p) if p > 0 else np.inf
        z = np.empty((n, K))
        todo = np.arange(n)
        # draw in batches, keep those inside the ellipsoid, top up the rest
        while len(todo) > 0:
            draws = self._rng.standard_normal((len(todo), K))
            ok = np.sum(draws ** 2, axis=1) <= r2
            z[todo[ok]] = draws[ok]
            todo = todo[~ok]
        return z


    def _centres_to_raw(self, centres: np.ndarray) -> np.ndarray:
        '''
        Map (n, K) niche centres from spline units back to each layer's native
        units, for reporting only (the simulation never uses them).

        A centre beyond the bottom or top of its spline has no native-unit
        value (NaN). One that lands on a flat stretch of the spline (where
        many x share one f(Env) value) gets a random x from that stretch
        (any is equally valid, since the simulation sees only f(Env) values).
        '''
        raw = np.full(centres.shape, np.nan)
        for k, f in enumerate(self.fenvs):
            c = centres[:, k]
            inside = (c >= f.y[0]) & (c <= f.y[-1])
            # usual case: invert by interpolating x against f(Env)
            raw[inside, k] = np.interp(c[inside], f.y, f.x)
            # flat stretches: a run of >= 2 grid points sharing exactly this value
            lo = np.searchsorted(f.y, c, side='left')
            hi = np.searchsorted(f.y, c, side='right')
            flat = inside & (hi - lo >= 2)
            if np.any(flat):
                raw[flat, k] = self._rng.uniform(f.x[lo[flat]], f.x[hi[flat] - 1])
        return raw


    def _make_all_species(self,
                          max_poisson_lambdas: Optional[vectorlike] = None,
                          detect_probs: Optional[vectorlike] = None,
                         ) -> None:
        '''
        create a dict of all species' ecological niches
        (i.e., niche centres and intrinsic widths s for all environmental layers)
        '''
        # STEP 1: each species' intrinsic niche width s on each layer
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
        # STEP 2: each species' anchor cell, and that cell's environment in
        #         spline units
        anchors = self._draw_anchor_cells(self.gamma)
        anchor_env = np.stack([e.ravel()[anchors] for e in self.env], axis=1)
        # STEP 3: niche centre = anchor environment + displacement scaled by
        #         the species' own niche widths (see `_draw_niche_nudges`)
        # NOTE: (DETH, 2026-12-16) replaces drawing centres from a KDE of the
        #       landscape's environments, which confined centres to (roughly)
        #       the realized environment and so built an edge effect into
        #       every simulation (lower alpha toward the ends of each axis)
        spp_centres = self._to_spline_space(anchor_env) + spp_s * self._draw_niche_nudges(self.gamma)
        assert np.all(np.isfinite(spp_centres)), "non-finite niche centres"

        # draw species' lambdas for Poisson distributions determining survey
        # results (will be multiplied by probability of presence at a location, so
        # this is the maximum value that a Poisson draw will take in a location
        # where probability of presence goes to 1.0)
        # NOTE: (DETH, 2026-10-21; reinstated 2026-12-19) lognormal by
        #       default, to match the well-documented right-skewed shape of
        #       species abundance distributions (few common, many rare
        #       species); draws are rescaled so that the most abundant species
        #       gets exactly max_poisson_lambda_across_spp, so the lognormal's
        #       mu (0) cancels out and only its sigma (2) sets the spread
        #       (log-scale SD; larger sigma = more extreme dominance/rarity)
        if max_poisson_lambdas is None:
            max_poisson_lambdas = self._rng.lognormal(0, 2, self.gamma)
            max_poisson_lambdas = (max_poisson_lambdas /
                                   max_poisson_lambdas.max() *
                                   self.max_poisson_lambda_across_spp)
            assert np.all(max_poisson_lambdas > 0), "non-positive lambdas"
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
        # niche centres in native units, for reporting only
        spp_raw = self._centres_to_raw(spp_centres)
        spp = {}
        for sp in range(self.gamma):
            spp[sp] = Species(niche_centre=spp_centres[sp],
                              niche_width=spp_s[sp],
                              niche_centre_raw=spp_raw[sp],
                              max_poisson_lambda=max_poisson_lambdas[sp],
                              prob_detect=detect_probs[sp],
                             )
        self.spp = spp


    def _draw_truncated_lognormal(self, size) -> np.ndarray:
        '''
        Draw niche widths s from a lognormal(median = niche_s_median,
        log-SD = niche_s_logsd) truncated below at niche_s_min (one
        distribution shared by every species and layer).

        Works by inverse-CDF sampling: the floor corresponds to some
        cumulative probability F_min of the untruncated lognormal, so drawing
        uniform values on [F_min, 1] and mapping them back through the
        lognormal's quantile function yields draws only above the floor, with
        the distribution's shape there unchanged (rather than clipping, which
        would pile a spike of species up at exactly the floor).
        e.g., median 0.1, log-SD 0.5, floor 0.02: F_min = Phi(ln(0.2)/0.5)
        = Phi(-3.2) ~ 0.0007, so the truncation trims only ~0.07% of the tail
        '''
        # the log-median and the truncation point's cumulative probability
        mu_log = np.log(self.niche_s_median)
        F_min = norm.cdf((np.log(self.niche_s_min) - mu_log) / self.niche_s_logsd)
        assert np.all(F_min < 1), ("niche_s_min is so high relative to the "
                                   f"median that no s can be drawn: F_min = {F_min}")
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

        The sites are first mapped onto the spline-scaled axes (where species'
        niche centres already live), so each species' distance from a site on
        layer k is |f_k(x) - c_k|, in units of its intrinsic width s_k. Every
        presence probability in the package goes through here.
        '''
        centres, widths, _ = self._niche_arrays()
        if spp_ids is not None:
            centres, widths = centres[spp_ids], widths[spp_ids]
        return _pres_prob_matrix(self._to_spline_space(site_env), centres, widths,
                                 prob_pres_thresh_round_to_1=self._prob_pres_thresh_round_to_1,
                                )


    def _niche_arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        '''
        gather all species' niche centres and intrinsic niche widths s (both in
        spline-scaled units; each (n_spp, K)), and max Poisson lambdas (n_spp,),
        in species-ID order (rebuilt from `self.spp` each time, so edits to
        species propagate)
        '''
        ids = range(self.gamma)
        centres = np.array([self.spp[sp].niche_centre for sp in ids], dtype=float)
        widths = np.array([self.spp[sp].niche_width for sp in ids], dtype=float)
        lambdas = np.array([self.spp[sp].max_poisson_lambda for sp in ids], dtype=float)
        return centres, widths, lambdas


    def _sim_comms(self,
                   verbose: Optional[bool] = None,
                   timeit: Optional[bool] = None,
                   debug: Optional[bool] = None,
                   chunk_size: int = 5000,
                   max_chunk_elems: int = 12_500_000,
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
        # row-major indices of the study-area cells (masked cells stay empty)
        # NOTE: with no masked cells this is every cell, in the original order,
        #       so random draws (and results) are identical to an unmasked run
        land = np.flatnonzero(self.mask.ravel())
        # (n_land, K) table of environmental values, in that order
        site_env = np.stack([e.ravel()[land] for e in self.env], axis=1)
        _, _, lambdas = self._niche_arrays()
        comms = [{} for _ in range(self.n_sites)]
        # NOTE: process sites in chunks, to cap memory use at roughly
        #       chunk_size x n_spp x K floats
        # NOTE: (DETH, 2026-12-18) chunks also shrink so that sites x species
        #       stays <= max_chunk_elems (12.5M = 5000 sites x 2500 spp, about
        #       300 MB per float64 block at K = 3); at gamma = 7500 the fixed
        #       5000-site chunks ran my 7.5 GB laptop out of memory. Chunks only
        #       ever shrink, because the chunk size sets how the presence and
        #       abundance draws interleave in the random stream: every run with
        #       gamma <= 2500 keeps its chunks, and so its exact results
        chunk_size = max(1, min(chunk_size, max_chunk_elems // self.gamma))
        if verbose:
            print(f"\t(chunks of {chunk_size} sites x {self.gamma} species)")
        for start_i in range(0, len(land), chunk_size):
            if verbose:
                print(f"\t{np.round(100 * start_i / len(land), 1)}% complete...")
            # STEP 1: presence probabilities, (chunk, n_spp)
            P = self._pres_probs(site_env[start_i:start_i + chunk_size])
            # STEP 2: Bernoulli presences (uniform draw < P has probability P)
            Z = self._rng.random(P.shape) < P
            # STEP 3: Poisson abundances, clipped to >= 1, kept only where present
            N = np.maximum(self._rng.poisson(P * lambdas[None, :]), 1) * Z
            # STEP 4: store each site's community as {species ID: abundance >= 1},
            #         at its own grid position
            for cell, row in zip(land[start_i:start_i + chunk_size], N):
                present = np.nonzero(row)[0]
                comms[cell] = dict(zip(present.tolist(), row[present].tolist()))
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
            # every study-area cell (masked cells hold no community)
            list_inds = np.flatnonzero(self.mask.ravel()).tolist()
        else:
            # NOTE: each survey point observes the community of the cell it falls
            #       in (cells include their lower/left edges); because sites are
            #       stored in row-major order, that cell's index is row*ncol + col
            #       (e.g., on a 7-row x 5-col landscape, (x, y) = (0.76, 6.3) lies
            #       in row 0, col 0 -> index 0; (4.2, 0.1) in row 6, col 4 -> 34)
            rows, cols = self._xy_to_rc(survey_sites)
            # NOTE: surveys can't be placed outside the study area
            outside = ~self.mask[rows, cols]
            assert not outside.any(), (f"{outside.sum()} survey sites fall in masked "
                                       "cells (outside the study area)")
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
        # without survey points, observe every study-area cell, reported at
        # its cell centre
        if survey_sites is None:
            survey_sites = [self.sites[i] for i in site_inds]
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
            d = np.array([self.spp[sp].prob_detect for sp in spp_ids], dtype=float)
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
        return {int(sp): int(c) for sp, c in zip(spp_ids, observed) if c > 0}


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
            # NOTE: weights on masked cells are ignored (so may be NaN)
            assert not np.any(np.isnan(w[self.mask])), (
                f"sampling_weights contains {np.sum(np.isnan(w[self.mask]))} NaNs inside "
                "the study area; set those cells explicitly (e.g., 0 = never sampled)")
            assert np.all(w[self.mask] >= 0), (
                f"sampling_weights must be non-negative; min = {w[self.mask].min()}")
            w = w.ravel()
        # NOTE: masked cells (outside the study area) are never sampled
        w = np.where(self.mask.ravel(), w, 0.0)
        assert w.sum() > 0, "sampling_weights are all zero inside the study area"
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
                # NOTE: default 'py' until R gdm's I-splines are matched to
                #       f(Env)'s (gdm_knots='input' isn't available for 'r')
                implementation: str = 'py', # NOTE: 'r' runs GDM using the Fitzpatrik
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
        alpha_arr = np.array([len(comm) for comm in self.comms],
                             dtype=float).reshape(self._dims)
        # masked cells (outside the study area) shown blank, not as alpha = 0
        alpha_arr[~self.mask] = np.nan
        img = ax.imshow(alpha_arr,
                        vmin=np.nanmin(alpha_arr),
                        vmax=np.nanmax(alpha_arr),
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
        # (study-area cells only; masked cells are NaN on both maps)
        m = self.mask.ravel()
        site_env = np.stack([e.ravel()[m] for e in self.env], axis=1)
        expec = np.full(self.n_sites, np.nan)
        expec[m] = self._pres_probs(site_env, spp_ids=[sp])[:, 0]
        expec = expec.reshape(self._dims)
        # calculate map of cells where the species is present (0/1)
        # (communities are stored row-major, like the rasters)
        obser = np.array([float(sp in comm) for comm in self.comms]).reshape(self._dims)
        obser[~self.mask] = np.nan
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
             gdm_implementation='py',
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
    gdm_implementation : str, default 'py'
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
              [5, 3, 1, 0.1, 0],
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
    spp_ids = [0]
    for sp in spp_ids:
        sim.plot_expec_vs_obser_sp_distr(sp=sp,
                                         title=f"before change: sp {sp}",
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
        spp_ids = [0]
        for sp in spp_ids:
            sim.plot_expec_vs_obser_sp_distr(sp=sp,
                                             title=f"before change: sp {sp}",
                                             cmap='viridis',
                                             save=False,
                                             expec_ax=expec_ax,
                                             obser_ax=obser_ax,
                                            )
    return sim

