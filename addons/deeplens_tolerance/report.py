"""Optical tolerance distributions, field statistics, and optional figures."""

import numpy as np

_PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)
_YIELDS = (99, 95, 90, 80, 70, 60, 50)


def _distribution(values, nominal, *, measurable, higher, samples, threshold, trials):
    """Summarize valid measurements, counting failed trials against a fixed limit."""
    mean = float(values.mean())
    std = float(values.std())
    rms = float(np.sqrt(np.mean(values**2)))
    quantiles = np.percentile(values, _PERCENTILES)
    result = {
        "metric_nominal": float(nominal),
        "sample_mean": mean,
        "sample_std": std,
        "sample_second_moment_rms": rms,
        "baseline_merit": round(float(nominal), 6),
        "merit_mean": round(mean, 6),
        "merit_std": round(std, 6),
        "second_moment_rms": round(rms, 6),
        "merit_min": float(values.min()),
        "merit_max": float(values.max()),
        "percentiles": list(_PERCENTILES),
        "percentile_values": quantiles.tolist(),
    }
    for key, above in (("merit_yield", higher), ("merit_percentile", not higher)):
        sign = ">" if above else "<"
        levels = [100 - y if above else y for y in _YIELDS]
        result[key] = {
            f"{y}% {sign} ": float(q)
            for y, q in zip(_YIELDS, np.percentile(values, levels), strict=True)
        }
    if threshold is not None:
        passed = values >= threshold if higher else values <= threshold
        result["passing_trials"] = int((passed & measurable).sum())
        result["yield_fraction"] = result["passing_trials"] / trials
    if samples:
        result["merit_samples"] = values.tolist()
    return result


def _field_statistics(matrix):
    """Compute each column's statistics, keeping trials aligned across columns."""
    levels = (5, 10, 25, 50, 75, 90, 95)
    return {
        "mean": matrix.mean(axis=0).tolist(),
        "std": matrix.std(axis=0).tolist(),
        "min": matrix.min(axis=0).tolist(),
        **{
            f"p{level}": row.tolist()
            for level, row in zip(
                levels, np.percentile(matrix, levels, axis=0), strict=True
            )
        },
    }


def summarize(
    values,
    nominal,
    *,
    bench,
    rfov,
    frequency,
    threshold,
    trials,
    samples,
    throughput=None,
):
    """Reduce valid trials [trial, field, channel] against one nominal measurement.

    The score uses the requested field indices, preserving their multiplicity.
    The separate field curves include both sides of the image exactly once.
    A measured population supplies throughput [trial, field]. For externally
    supplied values without throughput, all fields are assumed measurable.
    """
    live = (
        np.ones(values.shape[:2], dtype=bool) if throughput is None else throughput > 0
    )
    scored = list(bench.scored)
    options = dict(
        measurable=live[:, scored].all(axis=1),
        higher=frequency is not None,
        samples=samples,
        threshold=threshold,
        trials=trials,
    )
    merits = values[:, scored].mean(axis=1)
    reference = nominal[scored].mean(axis=0)
    result = _distribution(merits.mean(axis=1), reference.mean(), **options)
    if frequency is None:
        return result

    heights = bench.heights.detach().cpu().double().numpy()
    order = np.argsort(heights, kind="stable")
    fractions = np.asarray(bench.fractions)[order]
    curves = {
        "frequency_cycles_per_mm": frequency,
        "field_fractions": fractions.tolist(),
        "field_angle_deg": np.degrees(rfov * fractions).tolist(),
        "image_height_mm": [
            float(h) if np.isfinite(h) else None for h in heights[order]
        ],
        "mirrored": bool((fractions < 0).any()),
        "mirror_sampling": bench.mirror_sampling,
        "nominal": {},
        "stats": {},
        "weakest_field": {},
    }
    if samples:
        curves["samples"] = {}
    result["orientations"] = {}
    for side, channel in (("sagittal", 1), ("tangential", 0)):
        summary = _distribution(merits[:, channel], reference[channel], **options)
        summary["metric_label"] = f"Polychromatic MTF ({side})"
        result["orientations"][side] = summary

    options["measurable"] = live.all(axis=1)
    for side, matrix, base in (
        ("tangential", values[:, :, 0], nominal[:, 0]),
        ("sagittal", values[:, :, 1], nominal[:, 1]),
        ("worse", values.min(axis=2), nominal.min(axis=1)),
    ):
        curves["nominal"][side] = base[order].tolist()
        curves["stats"][side] = _field_statistics(matrix[:, order])
        # Reduce each manufactured lens first. Percentiles of a field curve
        # alone cannot tell us which units pass at every field.
        weakest = _distribution(matrix.min(axis=1), base.min(), **options)
        weakest.update(
            nominal=float(base.min()),
            mean=weakest["sample_mean"],
            std=weakest["sample_std"],
            min=weakest["merit_min"],
        )
        if side == "worse":
            curves["worst_field"] = weakest
        else:
            curves["weakest_field"][side] = weakest
            if samples:
                curves["samples"][side] = matrix[:, order].tolist()
    result["field_curves"] = curves
    return result


def plot_monte_carlo(report, path):
    """Save a merit distribution, empirical CDF and optional signed MTF curves.

    Pass a report generated with `return_samples=True`. Only this function
    writes a figure. It does not use pyplot or change global figure state.
    """
    from matplotlib.figure import Figure

    if "merit_samples" not in report:
        raise ValueError("Plotting a saved report requires return_samples=True.")
    values = np.sort(report["merit_samples"])
    curves = report.get("field_curves")
    ncols = 2 if curves else 1
    fig = Figure(figsize=(6.4 * ncols, 4.8), layout="constrained")
    ax = fig.add_subplot(1, ncols, 1)
    # A few blocked fields can put the RMS penalty far outside the main
    # distribution. Bound the bin count independently of the data range.
    bins = min(60, max(8, round(np.sqrt(len(values)))))
    ax.hist(values, bins=bins, color="#588ab6", rwidth=0.94, label="Trials")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e3e9ef")
    cdf = ax.twinx()
    cdf.step(
        np.r_[values[0], values],
        100 * np.arange(len(values) + 1) / len(values),
        where="post",
        color="#aa402a",
    )
    cdf.set(ylabel="Cumulative fraction (%)", ylim=(0, 101))
    cdf.tick_params(axis="y", colors="#aa402a")
    cdf.yaxis.label.set_color("#aa402a")
    ax.axvline(report["metric_nominal"], color="#20573e", label="Nominal")
    if report.get("threshold") is not None:
        ax.axvline(
            report["threshold"], ls="--", color="#60317a", label="Acceptance limit"
        )
    title = "Mean MTF" if curves else "RMS spot radius (µm)"
    subtitle = f"{len(values)} of {report['trials']} trials measured"
    if "yield_fraction" in report:
        subtitle += f" · {report['yield_fraction']:.1%} pass"
    ax.set(xlabel=title, ylabel="Count", title=subtitle)
    ax.legend(loc="best", frameon=False, fontsize=9)
    if curves:
        field = fig.add_subplot(1, 2, 2)
        x = np.asarray(curves["image_height_mm"], dtype=float)
        field.grid(color="#e3e9ef")
        if report.get("threshold") is not None:
            field.axhline(report["threshold"], ls="--", color="#60317a", linewidth=1.3)
        for side, color in (("tangential", "#1f67a8"), ("sagittal", "#b74a1c")):
            stats = curves["stats"][side]
            field.fill_between(x, stats["p5"], stats["p95"], color=color, alpha=0.13)
            field.plot(x, stats["p50"], ".-", color=color, label=side.capitalize())
            field.plot(x, curves["nominal"][side], "--", color=color)
        field_title = "Both orientations at every field"
        if "yield_fraction" in curves["worst_field"]:
            field_title += f" · {curves['worst_field']['yield_fraction']:.1%} pass"
        field.set(
            xlabel="Nominal image height (mm)",
            ylabel=f"MTF at {curves['frequency_cycles_per_mm']:g} cycles/mm",
            ylim=(0, 1.02),
            title=field_title,
        )
        field.legend(
            loc="best",
            frameon=False,
            fontsize=9,
            title="Median and 5–95% band\nDashed curves show nominal",
            title_fontsize=9,
        )
    fig.savefig(path, dpi=160)
