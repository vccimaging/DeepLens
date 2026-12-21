"""One-at-a-time tolerance sensitivity on fixed optical fields."""

from .perturbation import perturb


def sensitivity(lens, tolerances, measure):
    """Return (minus sigma, plus sigma) measurements in specification order.

    Each measurement varies only one parameter, even for correlated errors.
    The caller defines the physical fields and metrics in `measure(case)`.
    """
    return [
        (
            measure(perturb(lens, [spec], [-spec.sigma])),
            measure(perturb(lens, [spec], [spec.sigma])),
        )
        for spec in tolerances
    ]
