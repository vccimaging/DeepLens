"""Pupil sample geometry and projection contracts."""

import math

import pytest
import torch

from deeplens import GeoLens
from deeplens.geometric_surface import Aperture


@pytest.mark.parametrize("count", [1, 2, 3, 4, 11, 64, 127, 2048])
def test_uniform_pupil_uses_every_ray_without_rng(count, device_auto):
    lens = GeoLens(device=device_auto, dtype=torch.float64, pupil_sampling="uniform")
    before = torch.random.get_rng_state()
    grid = lens.sample_circle(2.0, 3.0, shape=(2, 3, count))
    assert torch.equal(before, torch.random.get_rng_state())
    assert grid.shape == (2, 3, count, 3)
    assert torch.equal(grid[0, 0], grid[1, 2])
    assert torch.equal(grid[0, 0], lens.sample_circle(2.0, 3.0, shape=(count,)))
    assert grid.dtype == lens.dtype
    radius2 = grid[0, 0, :, :2].square().sum(-1)
    assert radius2.max() < 4
    if count == 1 or count >= 4:
        assert radius2[0] == 0
    if count > 1:
        assert radius2.mean().item() == pytest.approx(2, abs=1e-12)
    if count == 64:
        assert torch.unique(radius2.round(decimals=10), return_counts=True)[
            1
        ].tolist() == [1, 6, 13, 19, 25]


def test_square_stop_uniform_grid():
    lens = GeoLens(device="cpu", pupil_sampling="uniform")
    lens.surfaces = [Aperture(r=math.sqrt(2), d_next=1, is_square=True)]
    lens.aper_idx = 0
    lens.entr_pupilz = 0.0
    lens.entr_pupilr = math.sqrt(2)
    ray = lens.sample_from_fov(fov_x=0.0, fov_y=0.0, num_rays=16).prop_to(0)
    for axis in (0, 1):
        assert sorted(ray.o[:, axis].tolist()) == pytest.approx(
            sorted([-0.75, -0.25, 0.25, 0.75] * 4)
        )


def test_sampler_override_is_local_and_reusable(sample_singlet_lens):
    lens = sample_singlet_lens
    assert lens.pupil_sampling == "random"
    kw = dict(fov_y=[0.0, 10.0], num_rays=64, depth=-500.0, pupil_sampling="uniform")
    a = lens.sample_from_fov(**kw)
    b = lens.sample_from_fov(**kw)
    torch.testing.assert_close(a.d, b.d, atol=0, rtol=0)
    assert lens.pupil_sampling == "random"
    with pytest.raises(ValueError):
        lens.sample_from_fov(pupil_sampling="randomish")
    with pytest.raises(ValueError):
        lens.pupil_sampling = "randomish"
    assert lens.pupil_sampling == "random"

    def draw():
        rng = torch.Generator(device=lens.device).manual_seed(18)
        return lens.sample_from_points([0.0, 0.0, -120.0], num_rays=11, generator=rng).d

    torch.testing.assert_close(draw(), draw(), atol=0, rtol=0)


def test_projection_round_trip_and_ideal_coordinates(sample_singlet_lens):
    lens = sample_singlet_lens
    f = lens.foclen
    lens.surf_angle_max = 44.0
    assert lens.projection == "rectilinear"
    assert lens.image_height_ratio(math.pi / 4) == pytest.approx(1)
    lens.set_projection("F-Theta")
    assert lens.field_angle(lens.image_height_ratio(0.44)) == pytest.approx(0.44)
    assert lens.foclen == f and lens.surf_angle_max == 44.0
    assert lens.rfov_eff == pytest.approx(lens.r_sensor / f)
    point = torch.tensor(
        [[300.0, 400.0, -500.0], [0.0, 0.0, -500.0]], device=lens.device
    )
    wanted = point[:, :2] / 500.0 * f * (math.pi / 4)
    torch.testing.assert_close(lens.psf_center(point, method="ideal"), wanted)
    lens.set_projection("F-Tan")
    assert lens.rfov_eff == pytest.approx(math.atan(lens.r_sensor / f))
    with pytest.raises(ValueError):
        lens.set_projection("other")
    assert lens.projection == "rectilinear"


def test_fisheye_corner_is_radial_not_separable(sample_singlet_lens):
    lens = sample_singlet_lens.astype(torch.float64)
    lens.set_projection("ftheta")
    lens.pupil_sampling = "uniform"
    for depth in (-200.0, math.inf):
        ray = lens.sample_grid_rays(
            num_grid=(5, 3), num_rays=1, depth=depth, uniform_fov=False
        )
        angle = torch.atan2(ray.d[0, 0, 0, :2].norm(), ray.d[0, 0, 0, 2])
        assert angle.item() == pytest.approx(lens.r_sensor / lens.foclen, abs=1.0e-10)
    points = torch.tensor(
        [[0.0, 0.0, -200.0], [1.0, 1.0, -200.0]],
        dtype=lens.dtype,
        device=lens.device,
        requires_grad=True,
    )
    obj = lens._ideal_object_points(points)
    from deeplens.projection import ideal_image_xy

    ideal = ideal_image_xy(
        -obj[:, 0] / obj[:, 2], -obj[:, 1] / obj[:, 2], lens.foclen, lens.projection
    )
    torch.testing.assert_close(
        ideal, points[:, :2] * points.new_tensor(lens.sensor_size) / 2
    )
    ideal.sum().backward()
    assert points.grad.isfinite().all()


def test_distortion_references_for_ideal_thin_lens(device_auto):
    from deeplens.geometric_surface import ThinLens

    lens = GeoLens(device=device_auto, dtype=torch.float64, pupil_sampling="uniform")
    lens.surfaces = [Aperture(r=1.0, d_next=0.0), ThinLens(r=2.0, d_next=10.0, f=10.0)]
    lens.set_sensor((8.0, 8.0), (512, 512))
    lens.to(device_auto).astype(torch.float64)
    lens.post_computation()
    lens.set_fov(math.pi / 4)
    flat = lens.distortion_ftan(
        num_grid=3, num_points=5, depth=math.inf, projection="F-Tan"
    )
    fisheye = lens.distortion_ftan(
        num_grid=3, num_points=5, depth=math.inf, projection="F-Theta"
    )
    assert max(abs(flat["curves"][lens.primary_wvln])) < 1e-8
    assert fisheye["curves"][lens.primary_wvln][-1] == pytest.approx(
        (4 / math.pi - 1) * 100, rel=1e-5
    )
    assert flat["actual"] == pytest.approx(flat["ideal"], abs=1.0e-10)
    assert lens.projection == "rectilinear"


@pytest.mark.parametrize("depth", [-1000.0, math.inf])
def test_fisheye_rms_map_matches_radial_image_field(depth, device_auto):
    from deeplens.geometric_surface import ThinLens

    lens = GeoLens(
        device=device_auto,
        dtype=torch.float64,
        pupil_sampling="uniform",
        projection="ftheta",
    )
    lens.surfaces = [Aperture(r=1.0, d_next=0.0), ThinLens(r=4.0, d_next=10.0, f=10.0)]
    lens.set_sensor((8.0, 8.0), (512, 512))
    lens.to(device_auto).astype(torch.float64)
    lens.post_computation()
    # Corner of the grid of patch centers, not the corner of the sensor.
    grid = lens.point_source_grid(-1.0, grid=(3, 3))
    r = grid[0, 0, :2].norm().item() * 4
    expected = 10 * math.tan(r / 10)
    _, centroid = lens.rms_map(num_grid=(3, 3), depth=depth)
    assert centroid[0, 0].norm().item() == pytest.approx(expected, abs=1.0e-8)
    physical = lens.point_source_grid(-1000.0, grid=(3, 3), normalized=False)
    assert physical[0, 0, :2].norm().item() == pytest.approx(expected * 100)
    radial = lens.point_source_radial(-1000.0, grid=3, normalized=False)
    assert radial[-1, :2].norm().item() == pytest.approx(
        1000 * math.tan(0.98 * math.sqrt(32) / 10)
    )


def test_adam_sampler_override_keeps_rgb_schedule(
    sample_singlet_lens, tmp_path, monkeypatch
):
    """Sampling alone must preserve the RMS grid, regularizers and warmup."""
    lens = sample_singlet_lens.to("cpu")
    assert lens.pupil_sampling == "random"
    monkeypatch.setattr(lens, "analysis", lambda *a, **kw: None)
    sample = lens.sample_ring_arm_rays
    grid = []

    def sample_small(num_ring, num_arm, spp, **kw):
        grid.append((num_ring, num_arm, spp, kw.get("scale_pupil", 1.0)))
        return sample(2, 1, 32, **kw)

    monkeypatch.setattr(lens, "sample_ring_arm_rays", sample_small)
    state = torch.random.get_rng_state()
    before = lens.surfaces[0].d_next.detach().clone()
    metrics = []
    result = lens.optimize(
        iterations=1,
        shape_control=False,
        result_dir=tmp_path,
        pupil_sampling="uniform",
        progress_callback=lambda _, row: metrics.append(row),
    )
    assert result is None
    assert grid[:3] == [(32, 8, 2048, 1.05)] * 3
    assert "loss_ray_bend" in metrics[0] and "loss_cra" in metrics[0]
    assert torch.equal(before, lens.surfaces[0].d_next)
    assert lens.pupil_sampling == "random"
    assert torch.equal(state, torch.random.get_rng_state())


def test_invalid_adam_sampler_fails_before_checkpoint(sample_singlet_lens, tmp_path):
    with pytest.raises(ValueError, match="pupil_sampling"):
        sample_singlet_lens.optimize(
            iterations=1, result_dir=tmp_path, pupil_sampling="bad"
        )
    assert not (tmp_path / "iter0.json").exists()
