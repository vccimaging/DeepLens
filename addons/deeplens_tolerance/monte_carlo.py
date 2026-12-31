"""Seeded manufacturing studies with built-in or caller-defined optical measurements."""

import math
import random
import secrets
from numbers import Integral

import numpy as np
import torch

from deeplens.config import INFINITY_DISTANCE, SPP_CALC

from .manufacturing import TOLERANCE_SIGMA_LEVEL, ManufacturingPlan
from .optics import OpticalBench
from .perturbation import perturb
from .report import plot_monte_carlo, summarize
from .yield_analysis import StudyResult, Trial, failed_metrics


def sample_errors(tolerances, *, trials, seed):
    """Yield errors in specification order using a local random stream."""
    if type(trials) is not int or trials < 1:
        raise ValueError("Expected at least one trial.")
    specs = tuple(tolerances)
    distributions = {}
    for spec in specs:
        if (
            spec.group is not None
            and distributions.setdefault(spec.group, spec.distribution)
            != spec.distribution
        ):
            raise ValueError("Correlated tolerances must use the same distribution.")
    rng = random.Random(seed)
    for _ in range(trials):
        groups = {}
        errors = []
        for spec in specs:
            if spec.group is not None and spec.group in groups:
                draw = groups[spec.group]
            else:
                draw = (
                    rng.gauss(0.0, 1.0)
                    if spec.distribution == "normal"
                    else rng.uniform(-math.sqrt(3), math.sqrt(3))
                )
                if spec.group is not None:
                    groups[spec.group] = draw
            errors.append(draw * spec.sigma)
        yield tuple(errors)


def run_monte_carlo(
    lens, tolerances, measure, limits, *, trials, seed, compensator=None
):
    """Grade independent optical cases against a fixed set of inclusive limits.

    Args:
        lens: Nominal GeoLens.
        tolerances: Ordered sequence of tolerance specifications.
        measure: Callable returning named scalar metrics. Keep physical field
            angles and wavelengths fixed. Report a lost field as a nonfinite
            value or omit the metric. Include model fallback indicators if
            the acceptance criteria require a particular measurement method.
        limits: Mapping from metric names to (lower, upper) bounds.
        trials: Number of manufactured units.
        seed: Local manufacturing seed.
        compensator: Optional SensorCompensator applied after the initial reading.

    Returns:
        StudyResult with an uncompensated reference and all attempted units.
        Negative axial gaps, sampled overlaps of coaxial refractors and
        unsupported measurements count as failures. Supply any additional
        mechanical acceptance checks in `measure`.
    """
    specs = tuple(tolerances)
    bounds = {name: (float(lo), float(hi)) for name, (lo, hi) in limits.items()}
    if not bounds or any(not lo <= hi for lo, hi in bounds.values()):
        raise ValueError("Provide ordered limits for at least one metric.")

    def read(case):
        return {key: float(value) for key, value in measure(case).items()}

    nominal = read(perturb(lens, (), ()))
    if missing := bounds.keys() - nominal.keys():
        raise ValueError(f"Nominal measurement missing {sorted(missing)}.")
    results = []
    for errors in sample_errors(specs, trials=trials, seed=seed):
        raw, metrics, shift = {}, {}, 0.0
        try:
            case = perturb(lens, specs, errors)
            raw = read(case)
            if compensator is not None:
                shift = compensator.apply(case)
                metrics = read(case)
            else:
                metrics = raw
            failures = failed_metrics(metrics, bounds)
        except (ValueError, NotImplementedError) as exc:
            failures = (f"{type(exc).__name__}: {exc}",)
        results.append(Trial(errors, raw, metrics, shift, failures))
    return StudyResult(nominal, tuple(results))


def _seed(value, fallback):
    if value is None:
        value = fallback
    if value is None:
        return secrets.randbits(63)
    if (
        not isinstance(value, Integral)
        or isinstance(value, bool)
        or not 0 <= value < 2**64
    ):
        raise ValueError("Use an unsigned 64-bit integer seed.")
    return int(value)


def _frequency(nyquist, mtf_freq, mtf_freq_nyquist):
    if mtf_freq is not None and mtf_freq_nyquist is not None:
        raise ValueError("Specify MTF frequency in cycles/mm or as a Nyquist fraction.")
    if mtf_freq is None:
        mtf_freq = nyquist * (
            0.25 if mtf_freq_nyquist is None else float(mtf_freq_nyquist)
        )
    if not math.isfinite(mtf_freq) or mtf_freq <= 0:
        raise ValueError("MTF frequency must be finite and positive.")
    return float(mtf_freq)


def _population(bench, plan, rng, trials, show_progress):
    """Evaluate independent prescriptions and keep every attempted trial index."""
    rows = range(trials)
    if show_progress:
        from tqdm import tqdm

        rows = tqdm(rows, desc="Manufacturing trials")
    rejected = {}
    scores, positions, throughput, indices = [], [], [], []
    for i in rows:
        errors = plan.sample(rng)
        try:
            case = plan.apply(errors)
            values, sensor, through = bench.evaluate(case)
        except ValueError as exc:
            rejected[i] = str(exc)
            continue
        scores.append(values)
        positions.append(sensor)
        throughput.append(through)
        indices.append(i)

    if not scores:
        raise ValueError(
            f"All manufacturing trials failed. First failure: {rejected[0]}"
        )
    values = torch.stack(scores).cpu().double().numpy()
    z = torch.stack(positions).cpu().double().numpy()
    fractions = torch.stack(throughput).cpu().double().numpy()
    finite = (
        np.isfinite(values).all(axis=(1, 2))
        & np.isfinite(z)
        & np.isfinite(fractions).all(axis=1)
    )
    for index in np.asarray(indices)[~finite]:
        rejected[int(index)] = "Nonfinite optical measurement"
    if not finite.any():
        raise ValueError("No manufacturing trial produced a finite measurement.")
    return (
        values[finite],
        z[finite],
        fractions[finite],
        np.asarray(indices)[finite].tolist(),
        rejected,
    )


@torch.no_grad()
def tolerancing_monte_carlo(
    lens,
    *,
    trials=200,
    spp=SPP_CALC,
    tolerance_params=None,
    objective="mtf",
    mtf_freq=None,
    mtf_freq_nyquist=None,
    fov_points=None,
    compensation="refocus",
    depth=None,
    seed=None,
    ray_seed=None,
    tolerance_seed=None,
    wvln_list=None,
    pupil_sampling="random",
    threshold=None,
    return_samples=False,
    plot=False,
    plot_path=None,
    show_progress=False,
):
    """Measure manufacturing variation on common nominal ray launches.

    Args:
        lens: Nominal GeoLens with initialized pupils and field of view.
        trials: Number of independently manufactured units.
        spp: Rays per field and wavelength, at least 16.
        tolerance_params: Manufacturing limits, with optional zero-based
            `elements` overrides. Omitted limits inherit `TOLERANCE_DEFAULTS`.
            Symmetric limits are two sigma before truncation. Radius errors
            are uniform from minus the limit to zero.
        objective: `mtf` for mean tangential and sagittal MTF or `rms` for
            mean polychromatic RMS spot radius in µm.
        mtf_freq: Positive spatial frequency in cycles/mm.
        mtf_freq_nyquist: Alternative fraction of sensor Nyquist, default 0.25.
        fov_points: Scored fractions of the nominal half-field angle in [0, 1].
            A traced half-field is recomputed once on a uniform pupil. An
            explicit target is preserved. Defaults to 21 points. Repeats
            give that field extra weight.
        compensation: `fixed_sensor` holds the original global plane.
            `refocus` shares the primary band's minimum-RMS on-axis
            image plane across all colors.
        depth: Negative object coordinate in mm or positive infinity.
            Defaults to the lens object distance.
        seed: Default seed for both independent local random streams.
        ray_seed: Optional override for the pupil samples.
        tolerance_seed: Optional override for manufacturing errors.
        wvln_list: Three wavelengths in µm, defaulting to lens RGB.
        pupil_sampling: `random` or `uniform`.
        threshold: Optional minimum mean MTF or maximum mean RMS in µm.
            A fully blocked scored field fails the unit regardless of its
            mean. All attempted units remain in the denominator.
        return_samples: Include valid trial scores, sensor positions and
            signed MTF curves in trial order.
        plot: Save a distribution figure. No files are written by default.
        plot_path: Output path when plotting, default Monte_Carlo_Tolerance.png.
        show_progress: Display trial progress.

    Returns:
        dict: JSON-compatible merit statistics and run settings. MTF also
        reports both orientations and each lens's weakest field across the
        two image sides. Diffraction uses the nominal F-number throughout.
        Statistical percentiles use valid measurements only.
    """
    if type(trials) is not int or trials < 1 or type(spp) is not int or spp < 16:
        raise ValueError("Require at least one trial and at least 16 rays per field.")
    if objective not in ("mtf", "rms") or compensation not in (
        "fixed_sensor",
        "refocus",
    ):
        raise ValueError(
            "Use objective 'mtf' or 'rms' and compensation 'fixed_sensor' or 'refocus'."
        )
    if pupil_sampling not in ("uniform", "random"):
        raise ValueError("Use 'random' or 'uniform' pupil sampling.")
    if (
        not lens.surfaces
        or not hasattr(lens, "rfov")
        or not 0 < lens.rfov < math.pi / 2
    ):
        raise ValueError("Initialize a lens with a usable field of view first.")
    fields = (
        [i / 20 for i in range(21)]
        if fov_points is None
        else list(map(float, fov_points))
    )
    if not fields or not all(0 <= f <= 1 for f in fields):
        raise ValueError("fov_points must contain fractions in [0, 1].")
    waves = list(map(float, lens.wvln_rgb if wvln_list is None else wvln_list))
    if len(waves) != 3 or not all(0.1 < w < 10 for w in waves):
        raise ValueError("wvln_list must contain three wavelengths in (0.1, 10) µm.")
    lens._check_material_wavelengths(waves)
    depth = float(lens.obj_depth if depth is None else depth)
    if not (depth < 0 or depth == math.inf):
        raise ValueError("Use a negative object depth or infinity.")
    if depth <= -INFINITY_DISTANCE:
        depth = math.inf
    if threshold is not None:
        threshold = float(threshold)
        if (
            not math.isfinite(threshold)
            or threshold < 0
            or (objective == "mtf" and threshold > 1)
        ):
            raise ValueError(
                "Use an MTF threshold in [0, 1] or a nonnegative RMS threshold."
            )
    nyquist = 0.5 / float(lens.pixel_size)
    frequency = (
        _frequency(nyquist, mtf_freq, mtf_freq_nyquist) if objective == "mtf" else None
    )
    ray_seed = _seed(ray_seed, seed)
    tolerance_seed = _seed(tolerance_seed, seed)
    plan = ManufacturingPlan(lens, tolerance_params)
    # The load-time field estimate depends on random pupil samples. Freeze
    # the derived field on the private reference before applying any errors.
    reference = plan.nominal
    if getattr(reference, "_traced_rfov", None) == reference.rfov:
        reference.pupil_sampling = "uniform"
        reference.refresh_optics()
        reference.pupil_sampling = lens.pupil_sampling
        if not 0 < reference.rfov < math.pi / 2:
            raise ValueError("The reference has no usable field of view.")
    bench = OpticalBench(
        reference,
        fields=fields,
        wavelengths=waves,
        depth=depth,
        spp=spp,
        ray_seed=ray_seed,
        compensation=compensation,
        frequency=frequency,
        pupil_sampling=pupil_sampling,
    )
    nominal, z0, through0 = bench.evaluate(reference)
    nominal = nominal.cpu().double().numpy()
    if not np.isfinite(nominal).all() or not math.isfinite(float(z0)):
        raise ValueError("Nonfinite nominal measurement.")
    rng = np.random.default_rng(tolerance_seed)
    values, positions, through, indices, rejected = _population(
        bench, plan, rng, trials, show_progress
    )
    minimum = through[:, bench.scored].min(axis=1)
    result = {
        "method": "monte_carlo",
        "objective": objective,
        "metric_unit": "um" if frequency is None else "",
        "metric_label": "Polychromatic RMS spot radius"
        if frequency is None
        else "Polychromatic MTF (mean T/S)",
        "higher_is_better": frequency is not None,
        "threshold": threshold,
        "compensation": compensation,
        "trials": trials,
        "valid_trials": len(indices),
        "invalid_trials": len(rejected),
        "compute_dtype": str(lens.dtype).removeprefix("torch."),
        "spp": spp,
        "rays_per_field": spp,
        "pupil_sampling": pupil_sampling,
        "ray_seed": ray_seed,
        "tolerance_seed": tolerance_seed,
        "depth_mm": None if math.isinf(depth) else depth,
        "wavelengths_um": waves,
        "fov_points": fields,
        "mtf_freq_cycles_per_mm": frequency,
        "nyquist_cycles_per_mm": nyquist,
        "sigma_level": TOLERANCE_SIGMA_LEVEL,
        "tolerance_params": plan.params,
        "elements": plan.elements,
        "applied_tolerances": plan.applied_tolerances,
        "ignored_tolerances": plan.ignored_tolerances,
        "nominal_overlaps": plan.nominal_overlaps,
        "nominal_efl_mm": float(reference.efl),
        "nominal_f_number": float(reference.fnum),
        "nominal_half_fov_deg": math.degrees(reference.rfov),
        "diff_limit_model": "nominal" if frequency is not None else None,
        "nominal_sensor_z_mm": float(z0),
        "sensor_z_mean_mm": float(positions.mean()),
        "sensor_z_std_mm": float(positions.std()),
        "nominal_min_throughput": float(through0[bench.scored].min()),
        "blocked_trials": int((minimum == 0).sum()),
        "invalid_reasons": {str(i): rejected[i] for i in sorted(rejected)},
    }
    result.update(
        summarize(
            values,
            nominal,
            throughput=through,
            bench=bench,
            rfov=float(reference.rfov),
            frequency=frequency,
            threshold=threshold,
            trials=trials,
            samples=return_samples,
        )
    )
    if return_samples:
        result.update(
            trial_indices=indices,
            sensor_z_samples_mm=positions.tolist(),
            min_throughput_samples=minimum.tolist(),
        )
    if plot:
        merits = values[:, bench.scored].mean(axis=(1, 2))
        plot_monte_carlo(
            dict(result, merit_samples=merits), plot_path or "Monte_Carlo_Tolerance.png"
        )
    return result
