"""Uniform thermal analysis of air-spaced catalog lenses."""

from .analysis import ThermalModel, ThermalResult
from .assembly import Assembly

__all__ = ["Assembly", "ThermalModel", "ThermalResult"]
