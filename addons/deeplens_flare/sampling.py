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
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
            raise ValueError("seed must be a nonnegative 63-bit integer.")
        self.generator = torch.Generator(device="cpu")
        self.seed = self.generator.seed() % (2**63) if seed is None else seed
        self.generator.manual_seed(self.seed)
        self.totals = torch.zeros((2, repetitions), dtype=torch.float64, device=device)

    def draws(self, count, depth):
        # Drawing in history order makes stream assignment independent of
        # work-queue order, compaction and the requested launch chunk size.
        return torch.rand(
            (count, depth), generator=self.generator, dtype=torch.float64, device="cpu"
        ).to(self.totals.device)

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
