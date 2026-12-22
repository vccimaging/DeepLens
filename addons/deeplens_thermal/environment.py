"""Uniform dry-air conditions for the glass and its surroundings."""

import math
from numbers import Real

REFERENCE_C = 20.0
MIN_WAVE_UM = 0.365
MAX_WAVE_UM = 1.014


def finite(value, label):
    """Validate a scalar optical or mechanical input."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{label} must be a finite number.")
    return float(value)


def air_index(wavelength_um, temperature_c, pressure_atm):
    """Evaluate the Kohlrausch absolute index of dry air at an ambient wavelength."""
    w2 = wavelength_um**2
    refractivity = 6432.8 + 2949810 * w2 / (146 * w2 - 1) + 25540 * w2 / (41 * w2 - 1)
    return 1 + 1e-8 * refractivity * pressure_atm / (
        1 + 0.0034785 * (temperature_c - 15)
    )
