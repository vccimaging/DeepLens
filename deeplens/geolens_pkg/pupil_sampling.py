"""Deterministic, equal-weight grids for circular and square pupils."""

import math
import operator

import torch


def check_pupil_sampling(mode):
    """Validate a per-lens or per-call sampling choice."""
    if mode not in ("random", "uniform"):
        raise ValueError("pupil_sampling must be 'random' or 'uniform'.")
    return mode


def _cells(sizes, *, device):
    """Return the row, column, width and start index for each cell."""
    widths = torch.tensor(sizes, device=device, dtype=torch.long)
    ends = widths.cumsum(0)
    i = torch.arange(sum(sizes), device=device)
    rows = torch.searchsorted(ends, i, right=True)
    count = widths[rows]
    start = ends[rows] - count
    return rows, i - start, count, start


def _count(n):
    if isinstance(n, bool) or operator.index(n) < 1:
        raise ValueError("Uniform pupil sampling needs at least one ray.")
    return operator.index(n)


def uniform_unit_disk(num_rays, *, device, dtype):
    """Return [N, 2] polar samples, including the center for N=1 or N>=4.

    Ring populations grow with circumference. For N>1 the mean squared
    radius is exactly 1/2 up to numerical precision. Neither the global
    random stream nor a user-provided generator is consumed.
    """
    n = _count(num_rays)
    if n <= 3:
        sizes = [n]
        first = int(n > 1)
    else:
        first = 0
        rings = max(1, round(math.sqrt((n - 1) / math.pi)))
        den = rings * (rings + 1)
        cumulative = [
            (2 * (n - 1) * k * (k + 1) + den) // (2 * den) for k in range(rings + 1)
        ]
        sizes = [1] + [b - a for a, b in zip(cumulative, cumulative[1:])]
    second = sum(size * (k + first) ** 2 for k, size in enumerate(sizes))
    step = math.sqrt(n / (2 * second)) if second else 0.0
    idx, col, width, _ = _cells(sizes, device=device)
    ring = idx + first
    angle = (col.to(dtype) + (ring % 2).to(dtype) * 0.5) * (2 * math.pi) / width
    radius = ring.to(dtype) * step
    return torch.stack((radius * angle.cos(), radius * angle.sin()), dim=-1)


def uniform_unit_square(num_rays, *, device, dtype):
    """Return [N, 2] centers of equal-area cells on [-1, 1]²."""
    n = _count(num_rays)
    rows = math.isqrt(n)
    base, extra = divmod(n, rows)
    sizes = [base + 1] * extra + [base] * (rows - extra)
    _, col, count, start = _cells(sizes, device=device)
    x = (col.to(dtype) + 0.5) / count
    y = (start.to(dtype) + 0.5 * count.to(dtype)) / n
    return 2 * torch.stack((x, y), dim=-1) - 1
