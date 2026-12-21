"""Fixed-criterion optical yield across a shared population of thermal cases."""

import math

import numpy as np
import pytest
import torch

from addons.deeplens_thermal import ThermalModel, run_thermal_monte_carlo
from addons.deeplens_tolerance import (
    TOLERANCE_DEFAULTS,
    Tolerance,
    perturb,
    sample_errors,
)
from deeplens import GeoLens


@pytest.fixture
def lens():
    return GeoLens(
        "datasets/lenses/singlet/example1.json", device="cpu", dtype=torch.float64
    )


OPTIONS = dict(
    temperatures_c=(-10, 20, 60),
    freq_lpmm=[10.0, 25.0],
    relative_fov=[0.0, 0.75],
    spp=128,
    min_mtf=0.1,
    trials=3,
    seed=13,
)


def test_thermal_yield_reuses_draws_and_nominal_angles(lens):
    specs = (Tolerance(0, "curvature", 0.00005),)
    rng = torch.get_rng_state()
    report = run_thermal_monte_carlo(lens, specs, **OPTIONS)
    assert torch.equal(rng, torch.get_rng_state())
    assert report.errors == tuple(sample_errors(specs, trials=3, seed=13))
    for j, errors in enumerate(report.errors):
        trial = perturb(lens, specs, errors)
        for k, t in enumerate(report.temperatures_c):
            case = ThermalModel().apply(trial, t)
            fields = report.nominal[k].fov_deg / math.degrees(case.rfov)
            data = case.mtf_polychromatic(
                relative_fov_list=fields,
                depth=math.inf,
                freq=OPTIONS["freq_lpmm"],
                spp=128,
            )
            np.testing.assert_allclose(
                report.minimum_mtf[j, k], [data["tan"].min(), data["sag"].min()]
            )
    expected = (report.minimum_mtf >= 0.1).all(axis=2)
    np.testing.assert_array_equal(report.passed, expected)
    np.testing.assert_allclose(report.yield_by_temperature, expected.mean(axis=0))
    assert report.yield_fraction == expected.all(axis=1).mean()
    reversed_run = run_thermal_monte_carlo(
        lens, specs, **(OPTIONS | {"temperatures_c": [60, 20, -10]})
    )
    assert reversed_run.errors == report.errors
    np.testing.assert_array_equal(reversed_run.minimum_mtf[:, ::-1], report.minimum_mtf)


def test_invalid_manufactured_units_stay_in_denominator(lens):
    specs = [Tolerance(0, "d_next_mm", 50.0)]
    report = run_thermal_monte_carlo(
        lens, specs, **(OPTIONS | {"min_mtf": 0.0, "trials": 8})
    )
    rejected = [j for j, errors in enumerate(report.errors) if errors[0] < -3]
    assert rejected
    assert len(report.failures) == 8
    assert not report.passed[rejected].any()
    assert report.yield_fraction == report.passed.all(axis=1).sum() / 8


def test_bad_color_and_weak_orientation_fail_the_unit(lens, monkeypatch):
    original = GeoLens.mtf_polychromatic

    def incomplete(case, **kwargs):
        data = original(case, **kwargs)
        t = getattr(case.surfaces[0].mat2, "temperature_c", 20)
        data["tan"][:] = 0.5
        data["sag"][:] = 0.5
        if t == 60:
            data["field_wavelengths_fitted"][1] -= 1
        if t == -10:
            data["sag"][1, 1] = 0.49
        return data

    monkeypatch.setattr(GeoLens, "mtf_polychromatic", incomplete)
    report = run_thermal_monte_carlo(lens, [], **(OPTIONS | {"min_mtf": 0.5}))
    np.testing.assert_array_equal(report.yield_by_temperature, [0, 1, 0])
    assert report.yield_fraction == 0
    assert np.isnan(report.minimum_mtf[:, 2]).all()
    assert "spectrum" in report.failures[0][2]


def test_manufacturing_plan_and_factory_compensation_only_once(lens):
    class Calibrate:
        calls = 0

        def apply(self, case):
            self.calls += 1
            case.d_sensor += 0.002
            return 0.002

    calibrate = Calibrate()
    params = dict.fromkeys(TOLERANCE_DEFAULTS, 0.0)
    params["mat2_n_tole"] = 0.0002
    result = run_thermal_monte_carlo(
        lens, tolerance_params=params, compensator=calibrate, **OPTIONS
    )
    assert calibrate.calls == OPTIONS["trials"]
    np.testing.assert_allclose(result.sensor_shift_mm, 0.002)
    assert result.minimum_mtf.shape == (3, 3, 2)
    assert len(set(result.errors)) == 3


@pytest.mark.parametrize(
    "values",
    [
        {"temperatures_c": []},
        {"trials": 0},
        {"seed": True},
        {"freq_lpmm": 0},
        {"min_mtf": float("nan")},
        {"min_mtf": 1.1},
    ],
)
def test_bad_study_options(lens, values):
    with pytest.raises(ValueError):
        run_thermal_monte_carlo(lens, [], **(OPTIONS | values))
