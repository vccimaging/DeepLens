"""Bounded axial sensor movement for manufacturing trials."""

import math
from dataclasses import dataclass

import torch

from deeplens.config import SPP_CALC

from .optics import _focus


@dataclass(frozen=True)
class SensorCompensator:
    """Limit the shift toward minimum on-axis RMS radius to `limit_mm`."""

    limit_mm: float
    depth: float = math.inf

    def __post_init__(self):
        if not math.isfinite(self.limit_mm) or self.limit_mm < 0:
            raise ValueError("Sensor travel must be finite and nonnegative.")
        if not (self.depth < 0 or self.depth == math.inf):
            raise ValueError("Expected a negative object depth or infinity.")

    @torch.no_grad()
    def apply(self, case):
        """Adjust an independent trial in place and return its sensor shift in mm."""
        launch = case.sample_from_fov(0.0, [0.0], depth=self.depth, num_rays=SPP_CALC)
        rays, _ = case.trace(launch)
        focus = float(_focus(rays, 0, math.nan))
        if not math.isfinite(focus):
            raise ValueError("No finite sensor focus.")
        if focus <= float(case.surf_d(-1)):
            raise ValueError("Best focus must be beyond the final surface.")
        shift = max(-self.limit_mm, min(self.limit_mm, focus - float(case.d_sensor)))
        if float(case.surfaces[-1].d_next) + shift <= 0:
            raise ValueError("Compensation would move the sensor inside the lens.")
        case.surfaces[-1].d_next.add_(shift)
        case.refresh_optics()
        return shift
