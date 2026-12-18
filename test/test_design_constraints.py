# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Regressions for physical design targets, clearances, and field coverage."""

import math

import pytest
import torch

from deeplens import GeoLens
from deeplens.geometric_surface import Aspheric, Spheric
from deeplens.light import Ray


@pytest.mark.parametrize("degrees", [False, True])
def test_target_fnum_uses_entrance_pupil(sample_camera_lens, degrees):
    lens = sample_camera_lens
    assert lens.aper_idx > 0
    half_fov, target_fnum = 0.4, 2.8
    lens.set_target_fov_fnum(
        math.degrees(half_fov) if degrees else half_fov, target_fnum
    )
    assert lens.rfov == pytest.approx(half_fov)
    assert lens.rfov_eff == pytest.approx(half_fov)
    assert lens.real_dfov == pytest.approx(2 * half_fov)
    assert lens.foclen == pytest.approx(lens.r_sensor / math.tan(half_fov))
    assert lens.fnum == pytest.approx(target_fnum, rel=0.01)


@pytest.mark.parametrize("initial_scale,target", [(1.0, 16.0), (0.01, 2.8)])
def test_target_fnum_brackets_large_aperture_changes(
    sample_singlet_lens, initial_scale, target
):
    lens = sample_singlet_lens
    aperture = lens.surfaces[lens.aper_idx]
    aperture.update_r(aperture.r * initial_scale)
    lens.set_target_fov_fnum(0.4, target)
    assert lens.fnum == pytest.approx(target, rel=0.002)


@pytest.mark.parametrize("failure", ["limit", "clamped", "nan", "exception"])
def test_set_fnum_restores_aperture_on_failure(
    sample_singlet_lens, monkeypatch, failure
):
    lens = sample_singlet_lens
    aperture = lens.surfaces[lens.aper_idx]
    original_r, original_fnum = aperture.r, lens.fnum
    # "clamped": a stop loaded above its own max_height must still be restored.
    limit = 0.5 * original_r if failure == "clamped" else original_r
    monkeypatch.setattr(aperture, "max_height", lambda: limit)

    def pupil():
        if failure == "exception":
            raise RuntimeError("Pupil tracing failed")
        return 0.0, float("nan") if failure == "nan" else aperture.r

    monkeypatch.setattr(lens, "calc_entrance_pupil_rayaiming", pupil)
    with pytest.raises(RuntimeError):
        lens.set_fnum(lens.foclen / (4 * original_r))
    assert aperture.r == original_r
    assert lens.fnum == original_fnum


@pytest.mark.parametrize("target", [0.0, -1.0, float("nan"), float("inf")])
def test_set_fnum_rejects_invalid_target(sample_singlet_lens, target):
    lens = sample_singlet_lens
    aperture = lens.surfaces[lens.aper_idx]
    original_r = aperture.r
    with pytest.raises(ValueError, match="finite and positive"):
        lens.set_fnum(target)
    assert aperture.r == original_r


@pytest.mark.parametrize("interior_crossing", [False, True])
def test_bounds_sample_shared_profiles_and_physical_rims(
    interior_crossing, device_auto
):
    lens = GeoLens(device=device_auto)
    ai = [-400.0, 2500.0] if interior_crossing else [0.0] * 7 + [-0.001]
    lens.surfaces = [
        Spheric(c=0.0, r=1.0, d_next=1.0, mat2="air"),
        Aspheric(c=0.0, k=0.0, ai=ai, r=1.0, d_next=10000.0, mat2="air"),
    ]
    lens.to(device_auto)
    for name in ("air_center", "air_edge", "thick_center", "thick_edge", "bfl", "ttl"):
        setattr(lens, name + "_min", 0.0)
        setattr(lens, name + "_max", 20000.0)
    lens.surfaces[0].d_next.requires_grad_(True)
    clearance, envelope = lens.loss_bound()
    lens.surfaces[0].r = 2.0
    widened = lens.loss_bound()
    torch.testing.assert_close(widened[0], clearance)
    torch.testing.assert_close(widened[1], envelope)
    assert torch.isfinite(clearance + envelope)
    if interior_crossing:
        assert clearance > 0
        clearance.backward()
        assert lens.surfaces[0].d_next.grad < 0
    else:
        assert clearance == 0
        lens.surfaces[0].c = torch.tensor(0.49, device=device_auto)
        lens.surfaces[0].r = 1.0
        clear, _ = lens.loss_bound()
        lens.surfaces[0].r = 2.0
        crossed, _ = lens.loss_bound()
        assert clear == 0
        assert crossed > clear
        crossed.backward()
        assert lens.surfaces[0].d_next.grad < 0


@pytest.mark.parametrize(
    "case",
    ["fold", "dead", "clear", "none", "first_dead", "early_dead", "early_crossing"],
)
def test_fov_uses_first_crossing_or_last_surviving_field(
    monkeypatch, caplog, case, device_auto
):
    lens = GeoLens(device=device_auto)
    lens.foclen, lens.r_sensor, lens.sensor_size = 10.0, 5.0, (8.0, 6.0)
    seen = {}

    def sample(fov_x, fov_y, num_rays, **kwargs):
        fov = torch.tensor(fov_y, device=device_auto)
        seen["fov"] = fov
        t = (fov - fov[0]) / (fov[-1] - fov[0])
        height = 0.5 + 0.2 * t
        if case == "fold":
            height = torch.where(t <= 0.5, 0.5 + (0.5 / 0.37) * t, 2.0 - 1.5 * t)
        elif case == "dead":
            height = 0.5 + 0.4 * torch.sin(2 * math.pi * t)
        elif case == "early_crossing":
            height = t / 0.1
        o = torch.zeros(len(fov), num_rays, 3, device=device_auto)
        o[..., 1] = lens.r_sensor * height[:, None]
        d = torch.zeros_like(o)
        d[..., 2] = 1
        ray = Ray(o, d, wvln=0.587, device=device_auto)
        if case == "dead":
            ray.is_valid[t > 0.5] = 0
        elif case == "none":
            ray.is_valid[:] = 0
        elif case == "first_dead":
            ray.is_valid[0] = 0
        elif case == "early_dead":
            ray.is_valid[t > 0.1] = 0
        return ray

    monkeypatch.setattr(lens, "sample_from_fov", sample)
    monkeypatch.setattr(lens, "trace2sensor", lambda ray: ray)
    lens.calc_fov()
    fov = seen["fov"]
    if case == "fold":
        expected = math.radians(float(fov[0] + (fov[-1] - fov[0]) * 0.37))
    elif case == "dead":
        # Peak of the sine; the surviving fields past it fold back inward.
        expected = math.radians(float(fov[16]))
    elif case == "clear":
        expected = math.radians(float(fov[-1]))
    elif case == "early_dead":
        expected = math.radians(float(fov[6]))
    elif case == "early_crossing":
        expected = math.radians(float(fov[-1] * 0.1))
    else:
        expected = 0.0
    assert fov[0] == 0.0
    assert lens.rfov == pytest.approx(expected, rel=1e-5)
    assert lens.real_dfov == pytest.approx(2 * expected)
    assert ("rfov = 0" in caplog.text) == (expected == 0.0)


def test_spot_analysis_reports_lost_field_throughput(monkeypatch, device_auto):
    lens = GeoLens(device=device_auto)
    lens.rfov = 0.4

    def sample(**kwargs):
        o = torch.zeros(3, 4, 3, device=device_auto)
        d = torch.zeros_like(o)
        d[..., 2] = 1
        ray = Ray(o, d, wvln=0.587, device=device_auto)
        ray.is_valid[1, 2:] = 0
        ray.is_valid[2] = 0
        return ray

    monkeypatch.setattr(lens, "sample_radial_rays", sample)
    monkeypatch.setattr(lens, "trace2sensor", lambda ray: ray)
    result = lens.analysis_spot()
    assert [field["throughput"] for field in result.values()] == [1.0, 0.5, 0.0]
    assert result["fov1.0"]["rms"] == 0.0


def test_stopping_down_keeps_the_ray_traced_fov():
    """With ray_aiming, wide fields of a stopped-down lens stay in the FoV."""
    assert GeoLens().ray_aiming is False  # opt-in only
    path = "datasets/lenses/camera/rf24mm_f1.8.json"
    full = GeoLens(filename=path, device="cpu", dtype=torch.float64, ray_aiming=True)
    lens = GeoLens(filename=path, device="cpu", dtype=torch.float64, ray_aiming=True)
    lens.set_fnum(32.0)
    lens.calc_fov()
    # Without aiming, the paraxial bundles miss the stop and the FoV drops to ~70 deg.
    assert math.degrees(2 * lens.rfov) == pytest.approx(
        math.degrees(2 * full.rfov), abs=0.5
    )

    # The aimed full-field chief ray passes through the stop center.
    fov_y = torch.tensor([[full.rfov]], dtype=torch.float64)
    fov_x = torch.zeros_like(fov_y)
    pupil_z = float(lens.entr_pupilz)
    offset = lens._chief_ray_pupil_offset(fov_x, fov_y, pupil_z)
    o = torch.cat((offset, torch.full_like(offset[..., :1], pupil_z)), -1)
    d = torch.stack((torch.tan(fov_x), torch.tan(fov_y), torch.ones_like(fov_x)), -1)
    ray = Ray(o, d, lens.primary_wvln, device="cpu")
    ray.prop_to(-1.0)
    ray, _ = lens.trace(ray, surf_range=range(0, lens.aper_idx))
    ray.prop_to(lens.surf_d(lens.aper_idx))
    assert ray.is_valid.all()
    stop_r = lens.surfaces[lens.aper_idx].r
    assert float(ray.o[..., :2].norm()) < 0.01 * stop_r


def test_constraint_overrides_persist_and_presets_widen_to_the_lens(capsys):
    """Overrides survive post_computation(); a preset maximum the lens exceeds widens."""
    # The singlet's 3 mm sensor picks the cellphone preset (BFL <= 5 mm), but
    # its BFL is about 38 mm.
    lens = GeoLens("datasets/lenses/singlet/example1.json", dtype=torch.float64)
    assert "bfl_max 5 ->" in capsys.readouterr().out
    bfl_hi = lens.bound_extents()["bfl"][1]
    assert lens.bfl_max == pytest.approx(1.1 * bfl_hi, rel=1e-3)
    assert lens.widened_constraints["bfl_max"][0] == 5.0
    _, envelope = lens.loss_bound()
    assert float(envelope) == 0.0
    assert lens.thick_center_min == 0.25  # minimums are never loosened

    lens.init_constraints({"bfl_max": 50.0, "ttl_max": 60.0})
    lens.refocus()
    assert (lens.bfl_max, lens.ttl_max) == (50.0, 60.0)
    assert "bfl_max" not in lens.widened_constraints
    with pytest.raises(ValueError, match="Unknown constraint"):
        lens.init_constraints({"bfl_maximum": 1.0})


@pytest.mark.parametrize("depth", [-1e9, float("inf")])
def test_infinite_ring_sampler_keeps_aimed_edge_rays(depth):
    """The optimizer must sample the same collimated fields as spot analysis."""
    lens = GeoLens(
        "datasets/lenses/camera/rf24mm_f1.8.json", device="cpu", dtype=torch.float32
    )
    lens.set_fnum(32.0)
    lens.ray_aiming = True
    lens.rfov = math.radians(42)
    torch.manual_seed(0)
    rays = lens.sample_ring_arm_rays(num_ring=3, num_arm=8, spp=256, depth=depth)
    assert rays.o.shape == (3, 8, 256, 3)
    slope = rays.d[..., :2] / rays.d[..., 2:]
    torch.testing.assert_close(slope, slope[..., :1, :].expand_as(slope))
    torch.testing.assert_close(
        slope[-1].norm(dim=-1), torch.full((8, 256), math.tan(lens.rfov))
    )
    assert lens.trace2sensor(rays).is_valid[-1].float().mean(dim=-1).min() > 0.95


def test_infinite_rms_uses_angles_and_finite_ring_sampling_keeps_object_plane(
    sample_singlet_lens,
):
    lens = sample_singlet_lens
    finite = lens.sample_ring_arm_rays(depth=-300.0, num_ring=3, num_arm=4, spp=64)
    assert (finite.o[..., 2] == -300.0).all()
    assert finite.d[-1, 0, :, 0].std() > 0
    torch.manual_seed(0)
    reference = lens.loss_rms(depth=float("inf"), num_grid=3, num_rays=256)
    torch.manual_seed(0)
    lens.obj_depth = -1e9
    actual = lens.loss_rms(num_grid=3, num_rays=256)
    torch.testing.assert_close(actual, reference)
    assert 0 < actual < 1.0


@pytest.mark.parametrize(
    "invalid",
    [
        {"distortion_max": 0},
        {"distortion_max": -0.1},
        {"sag2diam_max": 0},
        {"surf_angle_max": 90},
        {"bend_angle_max": float("nan")},
        {"chief_ray_angle_max": 100},
        {"bfl_max": float("inf")},
        {"thick_center_min": -1},
        {"air_edge_min": 0.2, "air_edge_max": 0.2},
        {"ttl_min": 25},
    ],
)
def test_invalid_constraint_does_not_replace_previous_limits(
    sample_singlet_lens, invalid
):
    lens = sample_singlet_lens
    lens.init_constraints({"ttl_max": 24.0, "distortion_max": 0.01})
    with pytest.raises(ValueError):
        lens.init_constraints(invalid)
    assert lens.constraint_overrides == {"ttl_max": 24.0, "distortion_max": 0.01}
    assert (lens.ttl_max, lens.distortion_max) == (24.0, 0.01)


def test_nonfinite_gradient_cannot_update_or_write_a_bad_checkpoint(
    tmp_path, monkeypatch, sample_singlet_lens
):
    lens = sample_singlet_lens
    monkeypatch.setattr(lens, "analysis", lambda *args, **kwargs: None)
    thickness = lens.surfaces[0].d_next.requires_grad_(True)
    before = thickness.detach().clone()
    thickness.register_hook(lambda grad: torch.full_like(grad, torch.nan))
    with pytest.raises(FloatingPointError, match="gradient"):
        lens.optimize(
            iterations=1, test_per_iter=1, shape_control=False, result_dir=str(tmp_path)
        )
    torch.testing.assert_close(thickness, before)
    assert (tmp_path / "iter0.json").is_file()
    assert not (tmp_path / "iter1.json").exists()
