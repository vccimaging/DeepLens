"""Independent Monte Carlo histories and uncertainty across complete launches."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MonteCarloStats:
    """Absolute standard errors for total detected power in each path class.

    Repetitions independently trace the entire launch. A missing estimate
    means there were too few repetitions or no hits in that class.
    """

    seed: int
    repetitions: int
    histories: int
    stray_hits: int
    direct_se: float | None
    stray_se: float | None

    @property
    def zero_hit_upper95(self):
        """One-sided 95% upper bound on mean stray-hit probability after zero hits.

        This bounds event probability, not power for unequally weighted rays.
        """
        if self.stray_hits or not self.histories:
            return None
        return -math.expm1(math.log(0.05) / self.histories)


class Sampler:
    """Assign a random variate to each launch history and interaction index."""

    def __init__(self, seed, repetitions, device):
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be a nonnegative 63-bit integer.")
        self.seed = seed
        self.totals = torch.zeros((2, repetitions), dtype=torch.float64, device=device)

    def draw(self, history, depth):
        """Return a uniform float64 draw for each active global history ID.

        Philox4x32-10 uses the seed as its key, history as the subsequence
        and encounter depth as the offset. Multiplications use int64 tensors
        on the tracing device. Masking extracts unsigned 32-bit words even
        when the high bit of a product is set.
        """
        mask = 0xFFFFFFFF
        a, b = torch.full_like(history, depth & mask), depth >> 32
        c, d = history & mask, history >> 32
        key0, key1 = self.seed & mask, self.seed >> 32
        for _ in range(10):
            x = a * 0xD2511F53
            y = c * 0xCD9E8D57
            a, b = ((y >> 32) ^ b ^ key0) & mask, y & mask
            c, d = ((x >> 32) ^ d ^ key1) & mask, x & mask
            key0 = (key0 + 0x9E3779B9) & mask
            key1 = (key1 + 0xBB67AE85) & mask
        return ((a << 21) | (b >> 11)).double() * (2.0**-53)

    def stats(self, histories, stray_hits):
        reps = self.totals.shape[1]

        def error(values):
            if reps < 2 or not values.any():
                return None
            return float(values.std(correction=1) / math.sqrt(reps))

        return MonteCarloStats(
            self.seed,
            reps,
            histories,
            stray_hits,
            error(self.totals[0]),
            error(self.totals[1]),
        )
