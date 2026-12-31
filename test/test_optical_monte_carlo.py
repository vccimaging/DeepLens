"""End-to-end optical Monte Carlo analysis on public lens prescriptions."""

import json
import math
import random

import numpy as np
import pytest
import torch
from PIL import Image

from addons.deeplens_tolerance import (
    TOLERANCE_DEFAULTS,
    plot_monte_carlo,
    tolerancing_monte_carlo,
)
from deeplens import GeoLens

ZERO = dict.fromkeys(TOLERANCE_DEFAULTS, 0.0)


@pytest.mark.parametrize("objective", ["mtf", "rms"])
@pytest.mark.parametrize("compensation", ["fixed_sensor", "refocus"])
def test_zero_spread_when_all_limits_disabled(
    sample_singlet_lens, tmp_path, monkeypatch, objective, compensation
):
    monkeypatch.chdir(tmp_path)
    lens = sample_singlet_lens
    report = tolerancing_monte_carlo(
        lens,
        objective=objective,
        compensation=compensation,
        trials=3,
        spp=64,
        tolerance_params=ZERO,
        seed=3,
        return_samples=True,
    )
    assert report["fov_points"] == pytest.approx(np.linspace(0, 1, 21))
    assert report["merit_samples"] == [report["metric_nominal"]] * 3
    assert report["merit_std"] == 0
    assert report["sensor_z_samples_mm"] == [report["nominal_sensor_z_mm"]] * 3
    assert report["valid_trials"] == 3 and report["invalid_trials"] == 0
    assert report["higher_is_better"] == (objective == "mtf")
    if objective == "mtf":
        assert len(report["field_curves"]["field_fractions"]) == 41
        assert report["mtf_freq_cycles_per_mm"] == pytest.approx(
            0.125 / lens.pixel_size
        )
    else:
        assert report["metric_unit"] == "um"
        assert "orientations" not in report and "field_curves" not in report
        assert report["mtf_freq_cycles_per_mm"] is None
    assert not list(tmp_path.iterdir())
    json.dumps(report, allow_nan=False)


def test_signed_mtf_repeats_and_nominal_side_effects(sample_cellphone_lens):
    lens = sample_cellphone_lens.astype(torch.float64)
    parameters = dict(
        trials=4,
        spp=256,
        depth=math.inf,
        mtf_freq_nyquist=0.5,
        fov_points=[0.7, 0.2, 0.7],
        compensation="refocus",
        return_samples=True,
        ray_seed=71,
        tolerance_seed=59,
        threshold=0.3,
    )
    torch_state = torch.get_rng_state()
    numpy_state = np.random.get_state()
    py_state = random.getstate()
    original = [
        (s.r, float(s.d_next), float(s.pos_x), float(s.pos_y), s.mat2.name)
        for s in lens.surfaces
    ]
    report = tolerancing_monte_carlo(lens, **parameters)
    repeat = tolerancing_monte_carlo(lens, **parameters)
    assert report == repeat
    assert report["mtf_freq_cycles_per_mm"] == pytest.approx(0.25 / lens.pixel_size)
    curves = report["field_curves"]
    assert curves["field_fractions"] == [-0.7, -0.2, 0.2, 0.7]
    assert curves["mirror_sampling"] == "mirrored_pupil"
    assert np.all(np.diff(curves["image_height_mm"]) > 0)
    scores = []
    for key in ("tangential", "sagittal"):
        data = np.asarray(curves["samples"][key])
        assert data.shape == (4, 4)
        assert not np.allclose(data[:, 0], data[:, -1])
        scored = data[:, [3, 2, 3]].mean(axis=1)
        scores.append(scored)
        assert report["orientations"][key]["merit_samples"] == pytest.approx(scored)
        assert curves["weakest_field"][key]["mean"] == pytest.approx(
            data.min(axis=1).mean()
        )
    mean = np.mean(scores, axis=0)
    assert report["merit_samples"] == pytest.approx(mean)
    assert report["yield_fraction"] == np.mean(mean >= 0.3)
    assert curves["worst_field"]["yield_fraction"] <= report["yield_fraction"]
    assert torch.equal(torch_state, torch.get_rng_state())
    np.testing.assert_equal(numpy_state, np.random.get_state())
    assert py_state == random.getstate()
    assert original == [
        (s.r, float(s.d_next), float(s.pos_x), float(s.pos_y), s.mat2.name)
        for s in lens.surfaces
    ]
    json.dumps(report, allow_nan=False)


def test_existing_overlap_is_reported_without_discarding_nominal(sample_singlet_lens):
    lens = sample_singlet_lens
    front, back = lens.surfaces
    rim = min(front.r, back.r)
    front.d_next.fill_(0.5 * (front.surface_sag(rim, 0) - back.surface_sag(rim, 0)))
    lens.refresh_optics()
    report = tolerancing_monte_carlo(
        lens, trials=1, spp=32, seed=42, tolerance_params=ZERO, return_samples=True
    )
    assert report["nominal_overlaps"] == [[0, 1]]
    assert report["merit_samples"] == [report["metric_nominal"]]


def test_ray_and_manufacturing_streams_are_independent(sample_singlet_lens):
    options = dict(
        spp=128,
        trials=4,
        seed=15,
        objective="rms",
        fov_points=[0.5],
        return_samples=True,
    )
    a = tolerancing_monte_carlo(sample_singlet_lens, **options)
    b = tolerancing_monte_carlo(sample_singlet_lens, **options, tolerance_seed=16)
    c = tolerancing_monte_carlo(sample_singlet_lens, **options, ray_seed=16)
    assert a["metric_nominal"] == b["metric_nominal"] != c["metric_nominal"]
    assert a["merit_samples"] != b["merit_samples"]
    assert a["ray_seed"] == a["tolerance_seed"] == 15
    assert c["tolerance_seed"] == 15


def test_rejected_units_count_against_threshold_and_keep_indices(sample_singlet_lens):
    report = tolerancing_monte_carlo(
        sample_singlet_lens,
        trials=24,
        spp=32,
        seed=12,
        tolerance_params={**ZERO, "center_thick_tole": 10.0},
        return_samples=True,
        compensation="fixed_sensor",
        threshold=0,
        fov_points=[0, 0.5],
    )
    valid = report["trial_indices"]
    assert 0 < len(valid) < 24
    assert len(report["merit_samples"]) == len(valid) == report["passing_trials"]
    assert report["yield_fraction"] == len(valid) / 24
    assert set(valid).isdisjoint(map(int, report["invalid_reasons"]))
    assert len(valid) + report["invalid_trials"] == 24
    assert len(report["field_curves"]["samples"]["tangential"]) == len(valid)
    assert report["sensor_z_samples_mm"] == [float(sample_singlet_lens.d_sensor)] * len(
        valid
    )


@pytest.mark.parametrize("objective", ["mtf", "rms"])
def test_plot_is_opt_in_and_replayable(sample_singlet_lens, tmp_path, objective):
    kwargs = dict(trials=2, spp=32, seed=77, objective=objective, fov_points=[0, 0.7])
    image = tmp_path / "distribution.png"
    report = tolerancing_monte_carlo(
        sample_singlet_lens, **kwargs, plot=True, plot_path=image
    )
    assert "merit_samples" not in report
    if objective == "mtf":
        assert "samples" not in report["field_curves"]
    with Image.open(image) as figure:
        assert figure.width > 700 and figure.height > 400
        figure.verify()
    replay = tolerancing_monte_carlo(sample_singlet_lens, **kwargs, return_samples=True)
    plot_monte_carlo(json.loads(json.dumps(replay)), tmp_path / "replay.png")
    with Image.open(image) as first, Image.open(tmp_path / "replay.png") as second:
        np.testing.assert_array_equal(np.array(first), np.array(second))


@pytest.mark.parametrize(
    "bad",
    [
        dict(objective="bad"),
        dict(trials=0),
        dict(spp=0),
        dict(threshold=1.3),
        dict(depth=100),
        dict(wvln_list=[0.5]),
        dict(fov_points=[math.nan]),
        dict(compensation="invalid"),
        dict(mtf_freq=20, mtf_freq_nyquist=0.5),
        dict(tolerance_params={"c_tole": -1}),
        dict(ray_seed=-1),
    ],
)
def test_reject_invalid_studies(sample_singlet_lens, bad):
    with pytest.raises(ValueError):
        tolerancing_monte_carlo(sample_singlet_lens, **bad)


@pytest.mark.parametrize("objective", ["rms", "mtf"])
def test_zero_clear_radius_blocks_even_the_axis(sample_singlet_lens, objective):
    report = tolerancing_monte_carlo(
        sample_singlet_lens.astype(torch.float64),
        tolerance_params={**ZERO, "r_tole": 100},
        trials=3,
        spp=128,
        objective=objective,
        fov_points=[0],
        pupil_sampling="uniform",
        seed=1,
        return_samples=True,
        threshold=0.5,
    )
    penalty = 0 if objective == "mtf" else sample_singlet_lens.r_sensor * 1000
    assert report["blocked_trials"] == 3
    assert report["merit_samples"] == [penalty] * 3
    assert report["min_throughput_samples"] == [0.0] * 3
    assert report["yield_fraction"] == 0


def test_baseline_does_not_fill_caller_material_caches(sample_singlet_lens):
    lens = sample_singlet_lens
    initial = [s.mat2._validated_wavelengths.copy() for s in lens.surfaces]
    result = tolerancing_monte_carlo(
        lens,
        trials=1,
        spp=32,
        seed=7,
        wvln_list=[0.628, 0.549, 0.485],
        tolerance_params={**ZERO, "k_tole": 0.01, "mat2_n_tole": 0.001},
    )
    assert [s.mat2._validated_wavelengths for s in lens.surfaces] == initial
    assert result["applied_tolerances"] == ["mat2_n_tole"]
    assert result["ignored_tolerances"] == ["k_tole"]


def test_fixed_plane_rejects_a_vertex_behind_the_sensor(sample_singlet_lens):
    lens = sample_singlet_lens
    lens.surfaces[-1].d_next.fill_(0.1)
    lens.pupil_sampling = "uniform"
    lens.refresh_optics()
    settings = dict(
        trials=6,
        spp=32,
        seed=2,
        objective="rms",
        fov_points=[0.0],
        compensation="fixed_sensor",
        return_samples=True,
    )
    result = tolerancing_monte_carlo(
        lens, **settings, tolerance_params={**ZERO, "center_thick_tole": 0.5}
    )
    valid = set(result["trial_indices"])
    assert 0 < len(valid) < settings["trials"]
    assert (
        set(map(int, result["invalid_reasons"]))
        == set(range(settings["trials"])) - valid
    )
    assert all("sensor" in why for why in result["invalid_reasons"].values())
    fixed = tolerancing_monte_carlo(
        lens, **settings, tolerance_params={**ZERO, "d_tole": 10.0}
    )
    assert fixed["valid_trials"] == 6
    assert fixed["merit_std"] == 0
    assert "d_tole" in fixed["ignored_tolerances"]


@pytest.mark.parametrize("objective,limit", [("mtf", 0.0), ("rms", 3000.0)])
def test_blocked_trials_cannot_pass_at_the_penalty(
    sample_singlet_lens, objective, limit
):
    report = tolerancing_monte_carlo(
        sample_singlet_lens,
        tolerance_params={**ZERO, "r_tole": 100.0},
        trials=3,
        spp=128,
        objective=objective,
        fov_points=[0.0],
        pupil_sampling="uniform",
        seed=1,
        return_samples=True,
        threshold=limit,
    )
    assert report["blocked_trials"] == 3
    assert report["passing_trials"] == 0
    assert report["merit_samples"] == [limit] * 3


def test_blocked_scored_edge_fails_despite_positive_mean(sample_singlet_lens):
    result = tolerancing_monte_carlo(
        sample_singlet_lens.astype(torch.float64),
        tolerance_params={**ZERO, "r_tole": 5.0},
        trials=1,
        seed=1,
        spp=128,
        mtf_freq=10.0,
        threshold=0.1,
        return_samples=True,
        fov_points=[0.0, 1.0],
        compensation="fixed_sensor",
        pupil_sampling="uniform",
    )
    assert result["merit_samples"][0] > 0.1
    assert result["blocked_trials"] == 1
    assert result["yield_fraction"] == 0


@pytest.mark.parametrize("sampling", ["uniform", "random"])
def test_manufacturing_replay_is_independent_of_load_rng(sampling):
    reports = []
    for seed in (0, 1):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            lens = GeoLens(
                "datasets/lenses/singlet/example1.json",
                device="cpu",
                dtype=torch.float64,
            )
        state = torch.get_rng_state()
        original = (lens.rfov, lens.pupil_sampling, float(lens.d_sensor), lens.bfl_max)
        report = tolerancing_monte_carlo(
            lens,
            trials=2,
            spp=512,
            seed=42,
            tolerance_params=ZERO,
            fov_points=[0.9],
            compensation="fixed_sensor",
            depth=math.inf,
            mtf_freq=10.0,
            pupil_sampling=sampling,
            threshold=0.408239,
            return_samples=True,
        )
        assert torch.equal(torch.get_rng_state(), state)
        assert original == (
            lens.rfov,
            lens.pupil_sampling,
            float(lens.d_sensor),
            lens.bfl_max,
        )
        reports.append(report)
    assert reports[0] == reports[1]
    if sampling == "uniform":
        assert reports[0]["yield_fraction"] == 1.0


@pytest.mark.parametrize(
    "target", ["set_fov", "set_target_fov_fnum", "projection", "direct"]
)
def test_manufacturing_preserves_explicit_field_target(sample_singlet_lens, target):
    lens = sample_singlet_lens
    if target == "direct":
        lens.rfov = math.radians(2.0)
    elif target == "set_target_fov_fnum":
        lens.set_target_fov_fnum(math.radians(2.0), float(lens.fnum))
    else:
        lens.set_fov(math.radians(2.0))
        if target == "projection":
            lens.set_projection("ftheta")
    report = tolerancing_monte_carlo(
        lens,
        trials=1,
        spp=64,
        seed=42,
        tolerance_params=ZERO,
        fov_points=[0.75, 0.25, 0.75],
        compensation="fixed_sensor",
        pupil_sampling="uniform",
    )
    assert report["nominal_half_fov_deg"] == pytest.approx(2.0)
    assert report["fov_points"] == [0.75, 0.25, 0.75]
    assert sorted(report["field_curves"]["field_angle_deg"]) == pytest.approx(
        [-1.5, -0.5, 0.5, 1.5]
    )
