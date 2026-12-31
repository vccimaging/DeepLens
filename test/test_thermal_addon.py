"""Physical and numerical checks for independent thermal prescriptions."""

import math

import pytest
import torch

from addons.deeplens_thermal import Assembly, ThermalModel, read_thermal
from addons.deeplens_thermal.analysis import _measure
from addons.deeplens_tolerance.manufacturing import ManufacturingPlan
from deeplens import GeoLens, Material
from deeplens.geometric_surface import Aperture, Aspheric, Plane, Spheric, ThinLens


@pytest.fixture
def singlet():
    lens = GeoLens(device="cpu", dtype=torch.float64)
    lens.pupil_sampling = "uniform"
    lens.read_lens("datasets/lenses/singlet/example1.json")
    return lens


def test_reference_is_exact_and_independent(singlet):
    case = ThermalModel().apply(singlet, 20)
    launch = singlet.sample_from_fov(0.0, 3.0, num_rays=128)
    expected = singlet.trace2sensor(launch.clone())
    actual = case.trace2sensor(launch)
    assert torch.equal(actual.o, expected.o)
    assert torch.equal(actual.is_valid, expected.is_valid)
    assert case.efl == singlet.efl
    case.surfaces[0].d_next.add_(1.0)
    case.surfaces[0].mat2.k1 = 0.0
    assert float(singlet.surfaces[0].d_next) == 3.0
    assert singlet.surfaces[0].mat2.k1 > 1.0


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_bk7_index_and_thick_lens_power(singlet, dtype):
    # Ansys OpticStudio KA-01466, BK7 at 30 °C and 2 atm in system air.
    singlet.astype(dtype)
    singlet.set_design_wavelengths([0.55])
    case = ThermalModel(pressure_atm=2).apply(singlet, 30)
    front, back = case.surfaces
    n = 1.51814375
    assert float(front.mat2.ior(0.55)) == pytest.approx(
        n, abs=5e-9 if dtype == torch.float64 else 6e-8
    )
    wave = torch.tensor([0.4861, 0.55, 0.6563], dtype=dtype)
    indices = front.mat2.ior(wave)
    assert indices.dtype == dtype
    assert indices[0] > indices[1] > indices[2]
    assert front.mat2.n == pytest.approx(float(front.mat2.ior(0.5876)))
    assert front.mat2.V == pytest.approx(
        (front.mat2.n - 1) / float(indices[0] - indices[2]), rel=2e-5
    )
    scale = 1 + 7.1e-6 * 10
    assert front.r == back.r == pytest.approx(5 * scale)
    assert float(front.c) == pytest.approx(0.025 / scale)
    assert float(back.c) == pytest.approx(-0.025 / scale)
    assert float(front.d_next) == pytest.approx(3 * scale)
    assert float(case.d_sensor) == pytest.approx(float(singlet.d_sensor))
    radius = 40 * scale
    power = (n - 1) * (2 / radius - (n - 1) * 3 * scale / (n * radius**2))
    assert case.efl == pytest.approx(
        1 / power, rel=1e-8 if dtype == torch.float64 else 1e-6
    )
    assert case.bfl_max == singlet.bfl_max
    assert case.efl != singlet.efl
    with pytest.raises(ValueError, match="reference"):
        ThermalModel().apply(case, 60)
    with pytest.raises(ValueError, match="reference"):
        front.mat2.get_name()
    with pytest.raises(ValueError, match="reference"):
        front.mat2.zmx_glass()


def test_vacuum_at_reference_temperature(singlet):
    vacuum = ThermalModel(pressure_atm=0).apply(singlet, 20)
    # Absolute index from the reference air index at 0.55 µm in KA-01466.
    air_ref = 1.00027308
    ref = singlet.surfaces[0].mat2.ior(
        torch.tensor(0.55 / air_ref, dtype=torch.float64)
    )
    actual = vacuum.surfaces[0].mat2.ior(0.55)
    assert float(actual) == pytest.approx(float(ref) * air_ref, abs=1e-8)
    assert vacuum.surfaces[0].r == singlet.surfaces[0].r
    assert ThermalModel(pressure_atm=0).sweep(singlet, [20])[0].focus_shift_mm != 0


def test_cdgm_asphere_spacer_stop_and_mount(singlet):
    singlet.surfaces[0] = Aspheric(
        r=5,
        d_next=singlet.d_sensor.new_tensor(3),
        c=0.025,
        k=-0.5,
        ai=[1e-5, -1e-7],
        ai2=1e-5,
        mat2="H-K9L",
        is_square=True,
    )
    singlet.surfaces[1].d_next.fill_(2.0)
    singlet.surfaces.append(Aperture(r=4, d_next=singlet.d_sensor.new_tensor(30)))
    model = ThermalModel(Assembly(spacer_cte_ppm_k=11, mount_cte_ppm_k=22))
    hot = model.apply(singlet, 60)
    scale = 1 + 40 * 7.6e-6
    radius = torch.linspace(0, 3, 11, dtype=torch.float64)
    expected = scale * singlet.surfaces[0].sag(radius, torch.zeros_like(radius))
    front = hot.surfaces[0]
    torch.testing.assert_close(
        front.sag(radius * scale, torch.zeros_like(radius)),
        expected,
        atol=1e-12,
        rtol=1e-12,
    )
    assert float(front.k) == -0.5
    assert front.w == pytest.approx(singlet.surfaces[0].w * scale)
    assert float(hot.surfaces[1].d_next) == pytest.approx(2 * (1 + 40 * 11e-6))
    assert float(hot.d_sensor) == pytest.approx(35 * (1 + 40 * 22e-6))
    assert hot.surfaces[2].r == 4


def test_order_and_reference_continuity(singlet):
    singlet.pupil_sampling = "random"
    model = ThermalModel()
    rng = torch.get_rng_state()
    fixed = model.sweep(singlet, [-30, 20, 70, 20])
    focused = model.sweep(singlet, [70, 20, -30], refocus=True)
    assert fixed[1] == fixed[3]
    assert fixed[1].focus_shift_mm == 0
    assert fixed[0].focus_shift_mm < 0 < fixed[2].focus_shift_mm
    for first, second in zip(fixed[:3], reversed(focused), strict=True):
        assert first.adjustment_mm == 0
        assert first.fixed_rms_mm == first.rms_mm == second.fixed_rms_mm
        assert first.focus_shift_mm == second.focus_shift_mm
        assert second.rms_mm < second.fixed_rms_mm
    nominal = model.apply(singlet, 20)
    near = model.apply(singlet, 20 + 1e-12)
    assert nominal.pupil_sampling == near.pupil_sampling == "uniform"
    assert near.rfov == pytest.approx(nominal.rfov, abs=1e-7)
    assert singlet.pupil_sampling == "random"
    assert torch.equal(rng, torch.get_rng_state())


def test_manufactured_case_preserves_melt_and_refocuses_about_centroid(singlet):
    plan = ManufacturingPlan(singlet)
    errors = {"index": 2e-4, "abbe": 0.1, "element_dx": 0.06, "element_ty": 4.0}
    trial = plan.apply([errors.get(key, 0.0) for _, key, _ in plan.terms])
    model = ThermalModel(Assembly(mount_cte_ppm_k=23))
    hot = model.apply(trial, 60)
    nominal = model.apply(singlet, 60)
    wave = torch.tensor([0.4861, 0.6563], dtype=torch.float64)
    diff = hot.surfaces[0].mat2.ior(wave) - nominal.surfaces[0].mat2.ior(wave)
    assert 1.8e-4 < diff[0] < diff[1] < 2.2e-4
    assert float(hot.surfaces[0].pos_x) == pytest.approx(0.06)
    assert torch.equal(hot.surfaces[1].vec_local, trial.surfaces[1].vec_local)
    assert float(trial.d_sensor) == float(singlet.d_sensor)
    assert float(singlet.surfaces[0].pos_x) == 0

    result = model.sweep(trial, [60], refocus=True)[0]
    z = float(hot.d_sensor)

    def rms(travel):
        hot.d_sensor = z + travel
        rays = hot.trace2sensor(hot.sample_from_fov(0.0, 0.0, num_rays=2048))
        xy = rays.o[rays.is_valid > 0, :2]
        assert xy.mean(0).norm() > 0.01
        return float((xy - xy.mean(0)).square().sum(-1).mean().sqrt())

    assert rms(0) == pytest.approx(result.fixed_rms_mm, abs=1e-10)
    assert rms(result.adjustment_mm) == pytest.approx(result.rms_mm, abs=1e-10)
    assert rms(result.adjustment_mm - 0.005) > result.rms_mm
    assert rms(result.adjustment_mm + 0.005) > result.rms_mm


@pytest.mark.parametrize("name", ["sf66", "p-sk57q1", "1.51/63"])
def test_invalid_thermal_records_even_at_reference(singlet, name):
    singlet.surfaces[0].mat2 = Material(name)
    for t in (20, 50):
        with pytest.raises(ValueError, match="AGF"):
            ThermalModel().apply(singlet, t)
    assert float(singlet.surfaces[0].d_next) == 3


def test_invalid_conditions_and_wavelengths(singlet):
    for t in [True, math.nan, -31, 71]:
        with pytest.raises(ValueError):
            ThermalModel().apply(singlet, t)
    for p in [-1, math.inf, math.nan]:
        with pytest.raises(ValueError, match="Pressure"):
            ThermalModel(pressure_atm=p)
    with pytest.raises(ValueError, match="CTE"):
        Assembly(spacer_cte_ppm_k=math.nan)
    with pytest.raises(ValueError, match="gap"):
        ThermalModel(Assembly(mount_cte_ppm_k=-24000)).apply(singlet, 60)
    hot = ThermalModel().apply(singlet, 30)
    assert not hot.surfaces[0].mat2.covers_wavelength(1.1)
    with pytest.raises(ValueError, match="wavelength"):
        hot.surfaces[0].mat2.ior(1.1)
    singlet.set_design_wavelengths([0.55, 1.1], primary_wvln=0.55)
    with pytest.raises(ValueError, match="wavelength"):
        ThermalModel().apply(singlet, 20)


def test_unsupported_assembly(singlet):
    with pytest.raises(ValueError, match="populated"):
        ThermalModel().apply(GeoLens(device="cpu"), 20)
    singlet.surfaces[1].mat2 = Material("n-bk7")
    with pytest.raises(ValueError, match="refractive exit"):
        ThermalModel().apply(singlet, 20)
    singlet.surfaces = [ThinLens(r=2, d_next=5, f=5)]
    with pytest.raises(ValueError, match="Unsupported"):
        ThermalModel().apply(singlet, 30)


def test_unresolved_focus(singlet):
    singlet.surfaces = [Plane(5, 2, "air")]
    with pytest.raises(ValueError, match="Parallel"):
        _measure(singlet)
    singlet.surfaces[0].pos_x.add_(50)
    with pytest.raises(ValueError, match="Insufficient"):
        _measure(singlet)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_angular_resolution_of_focus_fit(singlet, monkeypatch, dtype):
    rays = singlet.astype(dtype).sample_from_fov(0.0, 0.0, num_rays=2)
    rays.o[:] = torch.tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    monkeypatch.setattr(singlet, "trace", lambda launch: (rays, None))
    rays.d[:] = rays.d.new_tensor([0.25, 0.0, 1.0])
    rays.d[1, 0] = torch.nextafter(rays.d[1, 0], rays.d.new_tensor(0))
    with pytest.raises(ValueError, match="Parallel"):
        _measure(singlet)

    eps = torch.finfo(dtype).eps
    rays.d[:, 0] = rays.d.new_tensor([eps, -eps])
    with pytest.raises(ValueError, match="Parallel"):
        _measure(singlet)

    # A weak but resolved converging fan with 10 m of focal distance.
    rays.d[:, 0] = rays.d.new_tensor([1e-4, -1e-4])
    assert _measure(singlet)[0] == pytest.approx(10000)


def test_virtual_focus_rejected(singlet):
    for face in singlet.surfaces:
        face.c.neg_()
    with pytest.raises(ValueError, match="past the final surface"):
        ThermalModel().sweep(singlet, [60])


def test_design_band_does_not_require_visible_metadata(singlet):
    singlet.set_design_wavelengths([0.85])
    # Restrict the source dispersion to simulate a narrow-band catalog entry.
    singlet.surfaces[0].mat2.wvln_range = (0.75, 0.95)
    hot = ThermalModel().apply(singlet, 50)
    assert math.isfinite(hot.efl)
    assert hot.surfaces[0].mat2.ior(0.85) > 1
    with pytest.raises(ValueError, match="wavelength"):
        _ = hot.surfaces[0].mat2.V


def test_cooke_glass_stack_and_internal_stop():
    lens = GeoLens(
        "datasets/lenses/cooke40_inferior.json", device="cpu", dtype=torch.float64
    )
    model = ThermalModel(Assembly(spacer_cte_ppm_k=11, mount_cte_ppm_k=23))
    hot = model.apply(lens, 60)
    assert hot.efl != lens.efl
    assert float(hot.d_sensor) == pytest.approx(
        float(lens.d_sensor) * (1 + 40 * 23e-6), abs=1e-10
    )
    for old, new in zip(lens.surfaces[:-1], hot.surfaces[:-1], strict=True):
        if old.mat2.name == "air":
            assert float(new.d_next) == pytest.approx(
                float(old.d_next) * (1 + 40 * 11e-6), abs=1e-10
            )
        else:
            assert new.mat2.ior(0.55) != old.mat2.ior(0.55)
            assert new.r > old.r
        if isinstance(old, Aperture):
            assert new.r == old.r
    row = model.sweep(lens, [60], refocus=True)[0]
    assert 0 < row.rms_mm < row.fixed_rms_mm


def _doublet(lens, crown="n-bk7", flint="f2"):
    """Create a synthetic cemented pair, with an independent final spacing."""
    lens.surfaces = [
        Spheric(r=8, c=0.022, d_next=lens.d_sensor.new_tensor(5), mat2=crown),
        Spheric(r=8, c=-0.031, d_next=lens.d_sensor.new_tensor(2.5), mat2=flint),
        Spheric(r=8, c=-0.014, d_next=lens.d_sensor.new_tensor(61), mat2="air"),
    ]
    lens.refresh_optics()
    return lens


def _sphere_sag(c, r):
    """Signed axial sag obtained from the center and the spherical radius."""
    radius = 1 / c
    return radius - math.copysign(math.sqrt(radius**2 - r**2), radius)


@pytest.mark.parametrize(
    "crown,flint,cte1,cte2", [("n-bk7", "f2", 7.1, 8.2), ("n-baf51", "sf6", 8.37, 8.1)]
)
def test_cemented_doublet_scales_each_face_once(singlet, crown, flint, cte1, cte2):
    lens = _doublet(singlet, crown, flint)
    model = ThermalModel()
    reference = model.apply(lens, 20)
    assert reference.efl == lens.efl
    for temperature in (-20, 60):
        hot = model.apply(lens, temperature)
        for i, cte in enumerate((cte1, cte2, cte2)):
            before, after = lens.surfaces[i], hot.surfaces[i]
            s = 1 + cte * 1e-6 * (temperature - 20)
            assert after.r == pytest.approx(before.r * s, abs=1e-12)
            assert float(after.c) == pytest.approx(float(before.c) / s, abs=1e-14)
            if i < 2:
                assert float(after.d_next) == pytest.approx(
                    float(before.d_next) * s, abs=1e-12
                )
                assert after.mat2.ior(0.55) != before.mat2.ior(0.55)
        assert float(hot.d_sensor) == pytest.approx(68.5, abs=1e-12)
    assert lens.surfaces[1].r == 8
    cold, ref, hot = model.sweep(lens, [-20, 20, 60], refocus=True)
    assert ref.focus_shift_mm == 0
    assert cold.focus_shift_mm != hot.focus_shift_mm
    assert 0 < hot.rms_mm < hot.fixed_rms_mm


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cemented_triplet_with_shared_asphere(singlet, dtype):
    lens = _doublet(singlet)
    lens.surfaces[1] = Aspheric(
        r=8,
        c=-0.031,
        k=-0.1,
        ai=[1e-6, -3e-9],
        d_next=lens.d_sensor.new_tensor(2.5),
        mat2="f2",
    )
    lens.surfaces[2].mat2 = Material("sf6")
    lens.surfaces[2].d_next.fill_(3)
    lens.surfaces.append(
        Spheric(r=8, c=-0.018, d_next=lens.d_sensor.new_tensor(40), mat2="air")
    )
    lens.astype(dtype)
    lens.refresh_optics()
    model = ThermalModel()
    hot = model.apply(lens, 65)
    original, shared = lens.surfaces[1], hot.surfaces[1]
    s = 1 + 45 * 8.2e-6
    x = torch.linspace(0.0, 7.0, 9, dtype=dtype)
    torch.testing.assert_close(shared.sag(s * x, 0.0), s * original.sag(x, 0.0))
    assert shared.ai4.item() == pytest.approx(1e-6 / s**3, abs=1e-12)
    assert hot.surfaces[2].r == hot.surfaces[3].r == 8 * (1 + 45 * 8.1e-6)
    assert float(hot.d_sensor) == pytest.approx(float(lens.d_sensor))
    assert float(original.ai4) == pytest.approx(1e-6)


def test_zemax_spacer_and_extrapolation_are_explicit(singlet, tmp_path):
    lens = _doublet(singlet)
    path = tmp_path / "mount.zmx"
    path.write_text("ENVD 20 1 1\nSURF 3\n  TCED 24 0 0\n")
    data = read_thermal(path)
    assembly = Assembly.from_thermal_data(data, lens, gap_model="rim_moving")
    with pytest.raises(ValueError, match="70"):
        ThermalModel(assembly).apply(lens, 100)
    model = ThermalModel(assembly, allow_extrapolation=True)
    hot = model.apply(lens, 100)
    glass = 1 + 8.2e-6 * 80
    spacer = 1 + 24e-6 * 80
    cold_edge = 61 - _sphere_sag(-0.014, 8)
    for mode, radius in [("rim_moving", 8 * spacer), ("rim_clamped", 8 * glass)]:
        assembly = Assembly.from_thermal_data(data, lens, gap_model=mode)
        case = ThermalModel(assembly, allow_extrapolation=True).apply(lens, 100)
        expected = cold_edge * spacer + _sphere_sag(-0.014 / glass, radius)
        assert float(case.surfaces[2].d_next) == pytest.approx(expected, abs=1e-11)
    assert float(case.d_sensor) > float(hot.d_sensor)
    with pytest.raises(ValueError, match="100"):
        model.apply(lens, 101)
    with pytest.raises(TypeError):
        ThermalModel(allow_extrapolation="yes")
    path.write_text("ENVD 100 1 1\nSURF 3\n  TCED 24 0 0\n")
    with pytest.raises(ValueError, match="reference"):
        Assembly.from_thermal_data(read_thermal(path), lens)


def test_rim_gap_between_two_curved_faces(singlet):
    # The two glass radii and the intervening barrel expand independently.
    lens = _doublet(singlet)
    lens.surfaces[1].mat2 = Material("air")
    lens.surfaces[1].d_next.fill_(4)
    lens.surfaces[2].mat2 = Material("f2")
    lens.surfaces[2].c.fill_(0.019)
    lens.surfaces[2].d_next.fill_(3)
    lens.surfaces.append(
        Spheric(r=8, c=-0.018, d_next=lens.d_sensor.new_tensor(40), mat2="air")
    )
    assembly = Assembly(
        mount_cte_ppm_k=None,
        gap_cte_ppm_k=((1, 0.0), (3, 15.0)),
        mechanical_radii_mm=((1, 7.0), (2, 6.0)),
        gap_model="rim_moving",
    )
    hot = ThermalModel(assembly).apply(lens, 70)
    left = 1 + 7.1e-6 * 50
    right = 1 + 8.2e-6 * 50
    expected = (
        4
        - _sphere_sag(-0.031, 7)
        + _sphere_sag(0.019, 6)
        + _sphere_sag(-0.031 / left, 7)
        - _sphere_sag(0.019 / right, 6)
    )
    assert float(hot.surfaces[1].d_next) == pytest.approx(expected, abs=1e-11)
    assert expected != 4
    assert float(lens.surfaces[1].d_next) == 4


def test_independent_final_gap_preserves_dummy_plane(singlet):
    lens = _doublet(singlet)
    lens.surfaces.append(Plane(4, lens.d_sensor.new_tensor(3e-8), "air"))
    assembly = Assembly(mount_cte_ppm_k=None, gap_cte_ppm_k=((2, 17.0),))
    hot = ThermalModel(assembly).apply(lens, 60)
    assert hot.surfaces[-1].r == 4
    assert float(hot.surfaces[-1].d_next) == 3e-8
    assert float(hot.surfaces[-2].d_next) == pytest.approx(
        61 * (1 + 17e-6 * 40), abs=1e-11
    )


def test_bad_spacer_geometry_is_rejected(singlet):
    with pytest.raises(ValueError, match="unique"):
        Assembly(gap_cte_ppm_k=((1, 10.0), (1, 15.0)))
    with pytest.raises(ValueError, match="gap model"):
        Assembly(gap_model="unknown")
    with pytest.raises(ValueError, match="final gap"):
        ThermalModel(Assembly(gap_cte_ppm_k=((1, 5.0),))).apply(singlet, 40)
    with pytest.raises(ValueError, match="air spacing"):
        ThermalModel(Assembly(gap_cte_ppm_k=((0, 5.0),))).apply(singlet, 40)
    with pytest.raises(ValueError, match="scale"):
        ThermalModel(Assembly(mount_cte_ppm_k=None, gap_cte_ppm_k=((1, -1e6),))).apply(
            singlet, 40
        )
    with pytest.raises(ValueError, match="sag domain"):
        ThermalModel(
            Assembly(
                mount_cte_ppm_k=None,
                gap_model="rim_moving",
                mechanical_radii_mm=((1, 42.0),),
            )
        ).apply(singlet, 50)
    singlet.surfaces[1].pos_x.fill_(0.01)
    with pytest.raises(ValueError, match="centered"):
        ThermalModel(Assembly(mount_cte_ppm_k=None, gap_model="rim_clamped")).apply(
            singlet, 40
        )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Needs Apple Metal")
def test_mps_analysis_preserves_lens_and_uses_cpu_for_double_precision():
    from addons.deeplens_flare import stray_light
    from addons.deeplens_thermal import run_thermal_monte_carlo

    path = "datasets/lenses/singlet/example1.json"
    with pytest.raises(ValueError, match="float32"):
        GeoLens(path, device="mps", dtype=torch.float64)
    lens = GeoLens(path, device="mps", dtype=torch.float32)
    lens.set_sensor_res((64, 64))
    cpu = lens.clone().to("cpu")
    cpu.refresh_optics()
    assert lens.efl == pytest.approx(cpu.efl)
    assert lens.get_exit_pupil(paraxial=True) == pytest.approx(
        cpu.get_exit_pupil(paraxial=True)
    )
    model = ThermalModel()
    hot = model.apply(lens, 60.0)
    assert hot.d_sensor.device.type == "cpu"
    assert model.sweep(lens, [20.0, 60.0]) == model.sweep(cpu, [20.0, 60.0])
    settings = dict(temperatures_c=[60.0], freq_lpmm=10.0, relative_fov=[0.0], spp=64)
    assert model.sweep_mtf(lens, **settings)[0].all_valid
    assert (
        run_thermal_monte_carlo(
            lens, [], **settings, min_mtf=0.0, trials=1, seed=5
        ).yield_fraction
        == 1
    )
    ray = lens.sample_from_fov(0.0, 0.0, num_rays=64, pupil_sampling="uniform")
    for mode in ("split", "monte_carlo"):
        result = stray_light(lens, ray, mode=mode, reflectance=[0.0, 0.0])
        assert (
            result.direct.device.type == "cpu" and result.direct.dtype == torch.float64
        )
        assert result.power_balance.direct_detected == 64
    assert lens.d_sensor.device.type == ray.o.device.type == "mps"
