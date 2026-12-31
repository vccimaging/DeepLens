"""Manufacturing yield for fixed, inclusive metric limits."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Trial:
    """Store the realized errors, measurements and any reason for rejection."""

    errors: tuple[float, ...]
    uncompensated: dict[str, float]
    metrics: dict[str, float]
    sensor_shift_mm: float
    failures: tuple[str, ...]


@dataclass(frozen=True)
class StudyResult:
    """Nominal and trial measurements taken under the same sampling policy."""

    nominal: dict[str, float]
    trials: tuple[Trial, ...]

    @property
    def yield_fraction(self):
        """Fraction of all attempted units meeting every limit."""
        return sum(not t.failures for t in self.trials) / len(self.trials)


def failed_metrics(metrics, limits):
    """Report failed limits, including missing or nonfinite measurements."""
    return tuple(
        name
        for name, (low, high) in limits.items()
        if name not in metrics
        or not math.isfinite(metrics[name])
        or not low <= metrics[name] <= high
    )
