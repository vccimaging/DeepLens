"""Create independent thermal cases and measure on-axis focus and spot size."""

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch

from deeplens import GeoLens
from deeplens.config import EPSILON

from .assembly import Assembly
from .environment import REFERENCE_C, finite


@dataclass(frozen=True)
class ThermalResult:
    """One primary-wavelength measurement, with distances and RMS radii in mm.

    Focus shift is relative to the best focus at 20 °C and 1 atm. Adjustment
    is the optional sensor travel from the thermally expanded mount position.
    Positive distances point toward the image. The fixed RMS always uses
    the mounted sensor. The final RMS includes any requested refocus.
    """

    temperature_c: float
    focus_shift_mm: float
    adjustment_mm: float
    fixed_rms_mm: float
    rms_mm: float


def _measure(case):
    """Fit minimum RMS about the image centroid for one on-axis fan at infinity."""
    launch = case.sample_from_fov(0.0, 0.0, num_rays=2048, wvln=case.primary_wvln)
    rays, _ = case.trace(launch)
    valid = (rays.is_valid > 0) & (rays.d[:, 2] > EPSILON)
    valid &= torch.isfinite(rays.o).all(-1) & torch.isfinite(rays.d).all(-1)
    o, d = rays.o[valid].double(), rays.d[valid].double()
    if len(o) < 2:
        raise ValueError("Insufficient transmitted rays for a thermal focus.")

    # Center the sensor hits and their slopes separately. An off-axis centroid
    # can move as the plane moves, even for a perfectly focused image.
    slope = d[:, :2] / d[:, 2:]
    xy = o[:, :2] + (case.d_sensor - o[:, 2:]) * slope
    xy = xy - xy.mean(0)
    ds = slope - slope[0]
    ds = ds - ds.mean(0)
    spread = ds.square().sum()
    # Widening for the fit cannot recover angular information lost in tracing.
    # Allow for rounding in both direction components and their quotient.
    resolution = 4 * torch.finfo(rays.d.dtype).eps
    # Scale by the full direction (slope_x, slope_y, 1), including the
    # axial component even when the mean transverse slope vanishes.
    if spread <= resolution**2 * (len(o) + slope.square().sum()):
        raise ValueError("Parallel rays have no finite thermal focus.")
    travel = -(xy * ds).sum() / spread
    focus = float(case.d_sensor + travel)
    if not math.isfinite(focus) or focus <= float(case.surf_d(-1)):
        raise ValueError("Thermal focus must lie past the final surface.")

    def rms(points):
        return float(points.square().sum(-1).mean().sqrt())

    return focus, rms(xy), rms(xy + travel * ds)


@dataclass(frozen=True)
class ThermalModel:
    """Uniform temperature and dry-air pressure for catalog lenses.

    Start with a reference prescription at 20 °C and 1 atm. The assembly
    defines the axial spacer and sensor mount response. Pressure is absolute
    in atmospheres, with zero representing vacuum. Explicit extrapolation
    extends the first catalog expansion coefficient and thermal index model
    to 100 °C for comparison with stored high-temperature configurations.
    """

    assembly: Assembly = Assembly()
    pressure_atm: float = 1.0
    allow_extrapolation: bool = False

    def __post_init__(self):
        if finite(self.pressure_atm, "Pressure") < 0:
            raise ValueError("Pressure in atm must be nonnegative.")
        if type(self.allow_extrapolation) is not bool:
            raise TypeError("allow_extrapolation must be a boolean.")
        if not isinstance(self.assembly, Assembly):
            raise TypeError("Expected an Assembly.")

    @torch.no_grad()
    def apply(self, lens: GeoLens, temperature_c: float) -> GeoLens:
        """Return an independent, uniformly sampled prescription at the requested °C."""
        temperature_c = finite(temperature_c, "Temperature")
        maximum = 100 if self.allow_extrapolation else 70
        if not -30 <= temperature_c <= maximum:
            raise ValueError(f"Thermal expansion requires -30 to {maximum} °C.")
        case = lens.clone()
        case.pupil_sampling = "uniform"
        self.assembly._expand(case, temperature_c, self.pressure_atm)
        case.refresh_optics()
        return case

    @torch.no_grad()
    def sweep(
        self, lens: GeoLens, temperatures_c: Iterable[float], *, refocus: bool = False
    ) -> list[ThermalResult]:
        """Measure each state independently in input order at the primary wavelength.

        Refocus minimizes the on-axis RMS radius about the transmitted centroid.
        The reported adjustment can be added to the returned case's d_sensor.
        """
        if not isinstance(refocus, bool):
            raise TypeError("refocus must be a boolean.")
        reference = ThermalModel(self.assembly).apply(lens, REFERENCE_C)
        z0, _, _ = _measure(reference)
        results = []
        for t in temperatures_c:
            case = self.apply(lens, t)
            focus, fixed, best = _measure(case)
            results.append(
                ThermalResult(
                    float(t),
                    focus - z0,
                    focus - float(case.d_sensor) if refocus else 0.0,
                    fixed,
                    best if refocus else fixed,
                )
            )
        return results
