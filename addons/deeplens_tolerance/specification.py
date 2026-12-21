"""Manufacturing tolerances for sequential optical prescriptions."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Tolerance:
    """One additive error, specified by its standard deviation.

    Args:
        surface: Zero-based surface index. For rigid motion use a contiguous
            tuple of indices in prescription order.
        parameter: `d_next_mm`, `curvature` (1/mm), `decenter_x_mm`,
            `decenter_y_mm`, `tilt_x_arcmin` or `tilt_y_arcmin`.
        sigma: Standard deviation in the parameter's units.
        distribution: Zero-mean `normal` or `uniform`. The latter spans
            plus and minus sqrt(3) times sigma.
        group: Parameters sharing a group use the same standardized draw
            (perfect positive correlation). Ungrouped errors are independent.
    """

    surface: int | tuple[int, ...]
    parameter: str
    sigma: float
    distribution: str = "normal"
    group: str | None = None

    @property
    def indices(self):
        """Return the ordered surface indices."""
        return self.surface if isinstance(self.surface, tuple) else (self.surface,)

    def __post_init__(self):
        indices = self.indices
        if not indices or any(type(i) is not int or i < 0 for i in indices):
            raise ValueError("Expected nonnegative surface indices.")
        if any(i + 1 != j for i, j in zip(indices, indices[1:])):
            raise ValueError("A rigid group needs ordered contiguous surfaces.")
        if self.parameter in ("curvature", "d_next_mm"):
            if len(indices) != 1:
                raise ValueError("Curvature and spacing belong to one surface.")
        elif self.parameter not in (
            "decenter_x_mm",
            "decenter_y_mm",
            "tilt_x_arcmin",
            "tilt_y_arcmin",
        ):
            raise ValueError(f"Unknown tolerance parameter {self.parameter!r}.")
        if not math.isfinite(self.sigma) or self.sigma < 0:
            raise ValueError("Expected finite, nonnegative sigma.")
        if self.distribution not in ("normal", "uniform"):
            raise ValueError("Expected normal or uniform distribution.")
