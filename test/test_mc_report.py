"""Distribution and acceptance checks on hand-built populations."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from addons.deeplens_tolerance.report import summarize


def test_repeated_fields_and_different_weakest_locations():
    # Score the center once and the positive edge twice. The negative edge
    # participates only in all-field acceptance.
    bench = SimpleNamespace(
        scored=[0, 1, 1],
        fractions=[0.0, 1.0, -1.0],
        heights=torch.tensor([0.0, 3.0, -3.0]),
        mirror_sampling="mirrored_pupil",
    )
    data = np.array(
        [[[0.6, 0.6], [0.6, 0.6], [0.1, 0.5]], [[0.6, 0.6], [0.5, 0.2], [0.7, 0.7]]]
    )
    report = summarize(
        data,
        np.full((3, 2), 0.8),
        bench=bench,
        rfov=math.radians(30),
        frequency=10,
        threshold=0.4,
        trials=3,
        samples=True,
    )
    merits = np.array([0.6, (0.6 + 2 * 0.35) / 3])
    assert report["merit_samples"] == pytest.approx(merits)
    assert report["sample_second_moment_rms"] == pytest.approx(
        np.sqrt(np.mean(merits**2))
    )
    assert report["merit_yield"]["90% > "] == pytest.approx(np.percentile(merits, 10))
    assert report["yield_fraction"] == 2 / 3
    assert report["orientations"]["sagittal"]["yield_fraction"] == 1 / 3
    curves = report["field_curves"]
    assert curves["field_angle_deg"] == pytest.approx([-30, 0, 30])
    assert curves["worst_field"]["yield_fraction"] == 0
    assert curves["worst_field"]["mean"] == pytest.approx(0.15)
    assert curves["stats"]["worse"]["p50"] == pytest.approx([0.4, 0.6, 0.4])


def test_rms_uses_lower_tail_for_acceptance_and_counts_failed_units():
    data = np.array([[[1.0]], [[3.0]], [[5.0]]])
    report = summarize(
        data,
        np.array([[2.0]]),
        bench=SimpleNamespace(scored=[0]),
        rfov=1.0,
        frequency=None,
        threshold=3,
        trials=4,
        samples=False,
    )
    assert report["merit_yield"]["90% < "] == pytest.approx(4.6)
    assert report["yield_fraction"] == 0.5
    assert report["passing_trials"] == 2
    assert report["sample_mean"] == 3
    assert report["sample_std"] == pytest.approx(np.std([1.0, 3.0, 5.0]))
    assert "merit_samples" not in report
    assert "field_curves" not in report


def test_yield_requires_only_the_fields_used_by_each_statistic():
    bench = SimpleNamespace(
        scored=[0, 1],
        fractions=[0.0, 1.0, -1.0],
        heights=torch.tensor([0.0, 3.0, -3.0]),
        mirror_sampling="resampled",
    )
    throughput = np.array([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    data = np.repeat(throughput[:, :, None] * 0.8, 2, axis=2)
    report = summarize(
        data,
        data[-1],
        throughput=throughput,
        bench=bench,
        rfov=0.4,
        frequency=10.0,
        threshold=0.0,
        trials=3,
        samples=True,
    )
    assert report["passing_trials"] == 2
    assert report["orientations"]["tangential"]["passing_trials"] == 2
    curves = report["field_curves"]
    assert curves["weakest_field"]["sagittal"]["passing_trials"] == 1
    assert curves["worst_field"]["passing_trials"] == 1
