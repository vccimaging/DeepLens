"""Manufacturing yield under a common set of operating temperatures."""

from dataclasses import dataclass

import numpy as np
import torch

from .analysis import ThermalModel
from .environment import finite
from .mtf import ThermalMTFResult, _MTFGrid, _temperatures


@dataclass(frozen=True)
class ThermalYield:
    """One row per attempted unit including manufacturing and optical failures.

    minimum_mtf is [unit, temperature, orientation] in tangential, sagittal
    order. The minimum spans every requested field and frequency. A missing
    measurement is NaN. failures contains a reason or None for each condition.
    """

    temperatures_c: tuple[float, ...]
    nominal: tuple[ThermalMTFResult, ...]
    threshold: float
    errors: tuple[tuple[float, ...], ...]
    minimum_mtf: np.ndarray
    failures: tuple[tuple[str | None, ...], ...]
    sensor_shift_mm: np.ndarray
    nominal_overlaps: tuple[tuple[int, int], ...]

    @property
    def passed(self):
        """Boolean pass matrix in unit and temperature order."""
        return np.array([[reason is None for reason in row] for row in self.failures])

    @property
    def yield_by_temperature(self):
        """Fraction passing each temperature, including rejected units."""
        return self.passed.mean(axis=0)

    @property
    def yield_fraction(self):
        """Fraction of all attempted units passing every temperature."""
        return float(self.passed.all(axis=1).mean())


@torch.no_grad()
def run_thermal_monte_carlo(
    lens,
    tolerances=None,
    *,
    model=ThermalModel(),
    temperatures_c,
    freq_lpmm,
    min_mtf,
    trials,
    seed,
    relative_fov=(0.0, 0.25, 0.5, 0.75, 1.0),
    wavelengths_um=None,
    weights=None,
    spp=2048,
    method="geometric",
    compensator=None,
    tolerance_params=None,
    require_on_sensor=True,
    allow_nominal_overlaps=False,
) -> ThermalYield:
    """Grade the same manufactured units at all temperatures against a fixed MTF floor.

    Supply either a sequence of Tolerance specifications or the manufacturing
    limit dictionary used by tolerancing_monte_carlo. A factory compensator,
    if supplied, adjusts a unit once at the reference state. Every subsequent
    sensor position follows the thermal assembly. No temperature is resampled.

    Raises:
        ValueError: A nonzero tilt or decenter tolerance acts on a rim contact.
    """
    from addons.deeplens_tolerance import perturb, sample_errors
    from addons.deeplens_tolerance.manufacturing import ManufacturingPlan
    from addons.deeplens_tolerance.perturbation import _check_spacing, _overlap_pairs

    if type(trials) is not int or trials < 1 or type(seed) is not int or seed < 0:
        raise ValueError(
            "Use a positive integer trial count and a nonnegative integer seed."
        )
    if type(require_on_sensor) is not bool or type(allow_nominal_overlaps) is not bool:
        raise TypeError("Coverage and overlap policies must be boolean.")
    if (tolerances is None) == (tolerance_params is None):
        raise ValueError("Provide either tolerances or tolerance_params.")
    threshold = finite(min_mtf, "MTF limit")
    if not 0 <= threshold <= 1:
        raise ValueError("The MTF limit must be in [0,1].")
    temperatures = _temperatures(temperatures_c)
    if lens.device.type == "mps":
        lens = lens.clone().to("cpu")
    contacts = model.assembly._rim_contact_surfaces(lens.surfaces)
    if tolerances is not None:
        specs = tuple(tolerances)
        if any(i >= len(lens.surfaces) for spec in specs for i in spec.indices):
            raise ValueError("Tolerance surface index outside the lens.")
        moving = {
            i
            for spec in specs
            if spec.sigma > 0 and spec.parameter.startswith(("decenter_", "tilt_"))
            for i in spec.indices
        }
        known = list(_overlap_pairs(lens))
        if allow_nominal_overlaps:
            raise ValueError(
                "Only tolerance_params supports nominal overlap allowances."
            )
        draws = sample_errors(specs, trials=trials, seed=seed)

        def manufacture(errors):
            return perturb(lens, specs, errors)
    else:
        plan = ManufacturingPlan(lens, tolerance_params)
        moving = {
            i
            for indices, name, limit in plan.terms
            if limit and name.removeprefix("element_") in ("dx", "dy", "tx", "ty")
            for i in indices
        }
        known = plan.nominal_overlaps
        rng = np.random.default_rng(seed)
        draws = (plan.sample(rng) for _ in range(trials))
        manufacture = plan.apply
    if incompatible := contacts & moving:
        raise ValueError(
            f"Tilt or decenter is unsupported at rim contact surfaces {sorted(incompatible)} "
            "(zero-based). Disable these motions or select compatible mounting constraints."
        )
    if known and not allow_nominal_overlaps:
        raise ValueError(
            f"Nominal surface overlaps require mechanical review: {known}."
        )

    grid = _MTFGrid(
        lens,
        freq_lpmm=freq_lpmm,
        relative_fov=relative_fov,
        wavelengths_um=wavelengths_um,
        weights=weights,
        spp=spp,
        method=method,
    )
    if (grid.freq <= 0).any():
        raise ValueError("Yield requires positive spatial frequencies.")

    def measure(unit, temperature):
        case = model.apply(unit, temperature)
        _check_spacing(case, known)
        return grid.measure(case, temperature, 0.0)

    # Invalid nominal inputs should be diagnosed before sampling a population.
    nominal = tuple(measure(lens, t) for t in temperatures)
    minimum = np.full((trials, len(temperatures), 2), np.nan)
    shifts = np.zeros(trials)
    failures, drawn = [], []
    for j, errors in enumerate(draws):
        drawn.append(tuple(errors))
        try:
            unit = manufacture(errors)
            if compensator is not None:
                if tolerance_params is not None:
                    # ManufacturingPlan retains the nominal launch geometry for
                    # its own bench. A compensator samples the manufactured pupil.
                    unit.pupil_sampling = "uniform"
                    unit.refresh_optics()
                shifts[j] = finite(compensator.apply(unit), "Sensor adjustment")
        except (ValueError, NotImplementedError) as exc:
            failures.append((str(exc),) * len(temperatures))
            continue
        reasons = []
        for k, t in enumerate(temperatures):
            try:
                row = measure(unit, t)
                if not row.all_valid:
                    raise ValueError(
                        "Lost field, incomplete spectrum or invalid MTF fit."
                    )
                minimum[j, k] = row.tan.min(), row.sag.min()
                if require_on_sensor and not row.on_sensor.all():
                    raise ValueError("Image centroid outside the sensor.")
                if minimum[j, k].min() < threshold:
                    raise ValueError("MTF below the acceptance limit.")
            except (ValueError, NotImplementedError) as exc:
                reasons.append(str(exc))
            else:
                reasons.append(None)
        failures.append(tuple(reasons))
    return ThermalYield(
        temperatures,
        nominal,
        threshold,
        tuple(drawn),
        minimum,
        tuple(failures),
        shifts,
        tuple(map(tuple, known)),
    )
