"""Fixed-criterion optical yield across a shared population of thermal cases."""

import math

import numpy as np
import pytest
import torch

from addons.deeplens_thermal import (
    Assembly,
    BarrelGroup,
    SensorMount,
    ThermalModel,
    run_thermal_monte_carlo,
)
from addons.deeplens_tolerance import (
    TOLERANCE_DEFAULTS,
    SensorCompensator,
    Tolerance,
    perturb,
    sample_errors,
)
from addons.deeplens_tolerance.manufacturing import ManufacturingPlan
from deeplens import GeoLens
from deeplens.geometric_surface import Spheric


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


@pytest.mark.parametrize("parameter, limit", [("mat2_n_tole", 0.0002), ("r_tole", 1.0)])
def test_factory_compensation_replays_the_actual_manufactured_pupil(
    lens, parameter, limit
):
    params = dict.fromkeys(TOLERANCE_DEFAULTS, 0.0)
    params[parameter] = limit
    comp = SensorCompensator(1.0)
    opts = dict(
        temperatures_c=[20],
        relative_fov=[0, 0.6],
        freq_lpmm=20,
        min_mtf=0.138,
        trials=2,
        seed=42,
        spp=256,
        tolerance_params=params,
        compensator=comp,
    )
    assert lens.pupil_sampling == "random"
    state = torch.get_rng_state()
    first = run_thermal_monte_carlo(lens, **opts)
    second = run_thermal_monte_carlo(lens, **opts)
    assert torch.equal(state, torch.get_rng_state())
    assert lens.pupil_sampling == "random"
    assert first.errors == second.errors
    assert first.passed.tolist() == second.passed.tolist()
    np.testing.assert_array_equal(first.sensor_shift_mm, second.sensor_shift_mm)
    np.testing.assert_array_equal(first.minimum_mtf, second.minimum_mtf)

    plan = ManufacturingPlan(lens, params)
    for index, errors in enumerate(first.errors):
        unit = plan.apply(errors)
        unit.pupil_sampling = "uniform"
        unit.refresh_optics()
        shift = comp.apply(unit)
        assert first.sensor_shift_mm[index] == pytest.approx(shift, abs=1e-10)
        assert abs(shift) < comp.limit_mm
        fields = first.nominal[0].fov_deg / math.degrees(unit.rfov)
        data = unit.mtf_polychromatic(
            relative_fov_list=fields, depth=math.inf, freq=[20], spp=256
        )
        np.testing.assert_allclose(
            first.minimum_mtf[index, 0], [data["tan"].min(), data["sag"].min()]
        )


@pytest.mark.parametrize("mode", ["rim_moving", "rim_clamped"])
def test_rim_preflight_before_sampling(lens, mode, monkeypatch):
    model = ThermalModel(Assembly(gap_model=mode, mount_cte_ppm_k=None))

    def unexpected(*args, **kwargs):
        pytest.fail("Incompatible study started sampling or tracing")

    monkeypatch.setattr(ManufacturingPlan, "sample", unexpected)
    monkeypatch.setattr(GeoLens, "sample_from_fov", unexpected)
    for params in [
        {},
        {
            **dict.fromkeys(TOLERANCE_DEFAULTS, 0.0),
            "elements": [{"surface": 0, "element_tilt_tole": 1.0}],
        },
        {
            **dict.fromkeys(TOLERANCE_DEFAULTS, 0.0),
            "elements": [{"surface": 0, "decenter_tole": 0.001}],
        },
    ]:
        with pytest.raises(ValueError, match="rim contact.*1"):
            run_thermal_monte_carlo(
                lens, model=model, tolerance_params=params, **OPTIONS
            )
    for spec in [
        Tolerance((0, 1), "decenter_y_mm", 0.001),
        Tolerance(1, "tilt_x_arcmin", 1.0),
    ]:
        with pytest.raises(ValueError, match="rim contact.*1"):
            run_thermal_monte_carlo(lens, [spec], model=model, **OPTIONS)


def test_rim_sensor_anchor_and_unaffected_surfaces(lens):
    assembly = Assembly.from_groups([], sensor_mount=SensorMount(10, 0, "rim"))
    config = OPTIONS | dict(
        model=ThermalModel(assembly), temperatures_c=[35], trials=1, min_mtf=0.0
    )
    with pytest.raises(ValueError, match="rim contact.*0"):
        run_thermal_monte_carlo(lens, [Tolerance(0, "decenter_x_mm", 0.001)], **config)
    allowed = [
        Tolerance(0, "tilt_y_arcmin", 0.0),
        Tolerance(1, "decenter_x_mm", 0.001),
        Tolerance(0, "d_next_mm", 0.002),
    ]
    assert run_thermal_monte_carlo(lens, allowed, **config).passed.all()
    centered = dict(
        decenter_tole=0, tilt_tole=0, element_decenter_tole=0, element_tilt_tole=0
    )
    assert run_thermal_monte_carlo(
        lens, tolerance_params={"elements": [{"surface": 0, **centered}]}, **config
    ).passed.all()


def test_contact_on_both_sides_of_spacer_but_not_datum_gap(lens):
    lens.surfaces[1].d_next.fill_(2.0)
    lens.surfaces.extend(
        [
            Spheric(c=0.01, r=4.0, d_next=lens.d_sensor.new_tensor(3.0), mat2="n-bk7"),
            Spheric(c=-0.01, r=4.0, d_next=lens.d_sensor.new_tensor(25.0), mat2="air"),
        ]
    )
    lens.refresh_optics()
    options = OPTIONS | dict(
        temperatures_c=[30], trials=1, min_mtf=0.0, relative_fov=[0.0]
    )
    for i in (1, 2):
        spec = Tolerance(i, "tilt_y_arcmin", 0.1)
        with pytest.raises(ValueError, match=f"rim contact.*{i}"):
            run_thermal_monte_carlo(
                lens,
                [spec],
                model=ThermalModel(Assembly(gap_model="rim_clamped")),
                **options,
            )
        datum = Assembly(
            gap_model="rim_clamped",
            barrel_groups=(BarrelGroup(0, 3, 15, "front_datum"),),
        )
        assert run_thermal_monte_carlo(
            lens, [spec], model=ThermalModel(datum), **options
        ).passed.all()


def test_seeded_study_does_not_depend_on_the_load_rfov():
    # Regression: the field grid took rfov from the caller's lens, which
    # GeoLens computes with random pupil sampling at load time. Two loads of
    # the same file gave different field angles, and a seeded study with
    # zero tolerances could pass on one load and fail on the next.
    angles = []
    for global_seed in (0, 1):
        torch.manual_seed(global_seed)
        lens = GeoLens(
            "datasets/lenses/singlet/example1.json", device="cpu", dtype=torch.float64
        )
        result = run_thermal_monte_carlo(
            lens,
            [Tolerance(0, "d_next_mm", sigma=0.0)],
            model=ThermalModel(),
            temperatures_c=[20],
            freq_lpmm=[10.0],
            relative_fov=[0.0, 0.9],
            spp=128,
            min_mtf=0.0,
            trials=2,
            seed=42,
        )
        angles.append(result.nominal[0].fov_deg)
        assert result.yield_fraction == 1
    np.testing.assert_array_equal(angles[0], angles[1])
