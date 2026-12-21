"""Bounded axial sensor movement for manufacturing trials."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SensorCompensator:
    """Allow on-axis refocus by at most `limit_mm` at the given object depth."""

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
        focus = float(case.calc_sensor_plane(depth=self.depth))
        if not math.isfinite(focus):
            raise ValueError("No finite sensor focus.")
        shift = max(-self.limit_mm, min(self.limit_mm, focus - float(case.d_sensor)))
        if float(case.surfaces[-1].d_next) + shift < 0:
            raise ValueError("Compensation would move the sensor inside the lens.")
        case.surfaces[-1].d_next.add_(shift)
        case.refresh_optics()
        return shift
