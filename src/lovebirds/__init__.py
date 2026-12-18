"""Simulate and sample ecological communities across space and time."""
from importlib.metadata import version, PackageNotFoundError

# NOTE: fall back to a placeholder when run from an uninstalled source tree
#       (e.g., tests or analysis scripts using PYTHONPATH=src)
try:
    __version__ = version('lovebirds')
except PackageNotFoundError:
    __version__ = '0+unknown'

from .main import fEnv, Species, Sim, run_demo, fenv_from_gdm_curve

# Public API exports will go here as the package stabilizes.
