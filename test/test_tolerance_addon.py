"""Manufacturing studies preserve nominal state and fixed optical targets."""

import math

import pytest
import torch

from addons.deeplens_tolerance import (
    SensorCompensator,
    Tolerance,
    failed_metrics,
    perturb,
    run_monte_carlo,
    sample_errors,
    sensitivity,
)
from deeplens import GeoLens


@pytest.fixture
def singlet():
    lens = GeoLens(device="cpu", dtype=torch.float64)
    lens.pupil_sampling = "uniform"
    lens.read_lens("datasets/lenses/singlet/example1.json")
    return lens


def _measure(case):
    """Evaluate fixed signed fields, independently of each unit's own FoV."""
    angles = [-2.0, 2.0]
    mtf = case.mtf_polychromatic(
        relative_fov_list=[a / math.degrees(case.rfov) for a in angles],
        wvln_list=[0.587],
        freq=[20.0],
        depth=-1000.0,
        spp=256,
    )
    assert mtf["fov_deg"] == pytest.approx(angles)
    ray = case.trace2sensor(case.sample_from_fov(fov_x=angles, fov_y=0.0, num_rays=256))
    x = ray.centroid()[:, 0]
    return {
        "efl": case.efl,
        "fnum": case.fnum,
        "left": float(x[0]),
        "right": float(x[1]),
        "tan": float(mtf["tan"].min()),
        "sag": float(mtf["sag"].min()),
        "working": float(mtf["diff_limit_model"] == "working"),
    }


def test_seeded_yield_and_fixed_fields(singlet):
    reference = _measure(singlet)
    singlet.pupil_sampling = "random"
    rng = torch.get_rng_state()
    specs = [Tolerance((0, 1), "decenter_x_mm", 0.02), Tolerance(0, "d_next_mm", 0.02)]
    limits = {"tan": (0.05, 1), "sag": (0.05, 1), "left": (-2, 0), "right": (0, 2)}
    first = run_monte_carlo(singlet, specs, _measure, limits, trials=3, seed=42)
    assert first == run_monte_carlo(singlet, specs, _measure, limits, trials=3, seed=42)
    assert first.nominal == reference
    assert first.yield_fraction == 1
    assert first.nominal["working"] == 1
    assert all(t.metrics["working"] == 0 for t in first.trials)
    assert _measure(perturb(singlet, specs, [0, 0])) == reference
    assert singlet.pupil_sampling == "random"
    assert torch.equal(torch.get_rng_state(), rng)


def test_rigid_group_and_single_surface(singlet):
    spec = Tolerance((0, 1), "tilt_y_arcmin", 1)
    angle = math.radians(1 / 60)
    spacing = float(singlet.surf_d(1))
    tilted = perturb(singlet, [spec], [1.0])
    for surface in tilted.surfaces:
        assert surface.vec_local[0].item() == pytest.approx(math.sin(angle))
    assert tilted.surfaces[1].pos_x.item() == pytest.approx(spacing * math.sin(angle))
    assert tilted.surf_d(1).item() == pytest.approx(
        spacing * math.cos(angle), abs=1e-12
    )
    assert tilted.d_sensor.item() == pytest.approx(singlet.d_sensor.item())
    shifted = perturb(singlet, [Tolerance(1, "decenter_x_mm", 0.01)], [0.02])
    assert [s.pos_x.item() for s in shifted.surfaces] == [0, 0.02]
    assert [s.pos_x.item() for s in singlet.surfaces] == [0, 0]


def test_curvature_changes_power_without_changing_nominal(singlet):
    spec = Tolerance(0, "curvature", 0.0001)
    original = float(singlet.surfaces[0].c)
    delta = spec.sigma
    case = perturb(singlet, [spec], [delta])
    assert case.surfaces[0].c.item() == pytest.approx(original + delta)
    assert case.efl < singlet.efl
    assert singlet.surfaces[0].c.item() == pytest.approx(original)


def test_compensator_and_sensitivity(singlet):
    def sensor(case):
        return {"z": float(case.d_sensor)}

    spec = Tolerance(1, "d_next_mm", 0.1)
    minus, plus = sensitivity(singlet, [spec], sensor)[0]
    z = float(singlet.d_sensor)
    assert [minus["z"], plus["z"]] == pytest.approx([z - 0.1, z + 0.1])
    singlet.d_sensor = z + 1
    result = run_monte_carlo(
        singlet,
        [],
        sensor,
        {"z": (z, z + 0.9)},
        trials=1,
        seed=42,
        compensator=SensorCompensator(0.2),
    )
    unit = result.trials[0]
    assert unit.uncompensated["z"] == pytest.approx(z + 1)
    assert unit.sensor_shift_mm == pytest.approx(-0.2)
    assert unit.metrics["z"] == pytest.approx(z + 0.8)
    assert result.yield_fraction == 1
    assert float(singlet.d_sensor) == pytest.approx(z + 1)


def test_failed_units_stay_in_yield(singlet):
    original = float(singlet.d_sensor)
    result = run_monte_carlo(
        singlet,
        [Tolerance(1, "d_next_mm", 100)],
        lambda case: {"z": case.d_sensor},
        {"z": (0, 100)},
        trials=4,
        seed=0,
    )
    assert result.trials[0].failures == ("z",)
    assert "spacing" in result.trials[1].failures[0]
    assert result.yield_fraction == 0.25
    assert failed_metrics({"spot": math.nan}, {"spot": (0, 1), "lost": (0, 1)}) == (
        "spot",
        "lost",
    )
    assert float(singlet.d_sensor) == pytest.approx(original)


def test_uniform_correlated_errors():
    specs = [
        Tolerance(i, "curvature", sigma, "uniform", group="tool")
        for i, sigma in enumerate([0.01, 0.02])
    ]
    draws = list(sample_errors(specs, trials=20, seed=42))
    assert len(set(draws)) == len(draws)
    for x, y in draws:
        assert abs(x) <= math.sqrt(3) * 0.01
        assert y == 2 * x
    with pytest.raises(ValueError, match="same distribution"):
        list(
            sample_errors(
                [*specs, Tolerance(0, "curvature", 0.1, group="tool")], trials=1, seed=0
            )
        )


def test_crossing_glass_edges_fail_even_when_focal_length_passes(singlet):
    # This draw leaves positive center thickness but intersects before the rim.
    result = run_monte_carlo(
        singlet,
        [Tolerance(0, "d_next_mm", 2)],
        lambda case: {"efl_mm": case.efl},
        {"efl_mm": (38, 40)},
        trials=1,
        seed=12,
    )
    assert 0 < 3 + result.trials[0].errors[0] < 0.2
    assert result.yield_fraction == 0
    assert "clearance" in result.trials[0].failures[0]


def test_nominal_overlaps_are_not_perturbation_defects():
    # Regression: perturb() checked every sampled overlap, including the
    # pairs that already cross in the nominal prescription, so perturb,
    # sensitivity and run_monte_carlo failed before any trial on six of the
    # bundled lenses (here surfaces 5 and 6), while ManufacturingPlan
    # accepted the same lens.
    from addons.deeplens_tolerance.perturbation import _overlap_pairs

    lens = GeoLens(filename="datasets/lenses/cellphone/cellphone68deg.json")
    assert list(_overlap_pairs(lens)) == [[5, 6]]
    case = perturb(lens, (), ())
    assert float(case.d_sensor) == pytest.approx(float(lens.d_sensor))
    result = run_monte_carlo(
        lens,
        [Tolerance(1, "d_next_mm", 0.001)],
        lambda c: {"efl_mm": c.efl},
        {"efl_mm": (0, 99)},
        trials=2,
        seed=0,
    )
    assert result.yield_fraction == 1
