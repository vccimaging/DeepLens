# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Physical sensor sampling and legacy pixel-coordinate regression checks."""

import math

import pytest
import torch


def test_explicit_sensor_and_pupil_samples(sample_singlet_lens):
    """Explicit samples preserve physical coordinates, disk mapping, and dtype."""
    lens = sample_singlet_lens.astype(torch.float64)
    points = torch.tensor([[[0.2, -0.3], [0.0, 0.0], [-0.4, 0.1]]])
    samples = [[[0.0, 0.0], [0.0, 1.0], [0.25, 0.25]]]
    ray = lens.sample_sensor_points(
        points, wvln=0.55, pupil_samples=samples, pupil_scale=1.5
    )
    expected_xy = points.to(device=lens.device, dtype=lens.dtype)
    torch.testing.assert_close(ray.o[..., :2], expected_xy)
    torch.testing.assert_close(ray.o[..., 2], lens.d_sensor.expand(1, 3))
    torch.testing.assert_close(ray.d.norm(dim=-1), torch.ones_like(ray.is_valid))
    assert ray.o.dtype == ray.d.dtype == torch.float64
    assert ray.o.device == expected_xy.device
    assert float(ray.wvln) == 0.55
    assert (ray.d[..., 2] < 0).all()
    pupil_z, pupil_radius = lens.get_exit_pupil()
    pupil_hits = ray.clone().prop_to(pupil_z).o
    expected_hits = torch.tensor(
        [
            [
                [0.0, 0.0, pupil_z],
                [1.5 * pupil_radius, 0.0, pupil_z],
                [0.0, 0.75 * pupil_radius, pupil_z],
            ]
        ],
        device=lens.device,
        dtype=lens.dtype,
    )
    torch.testing.assert_close(pupil_hits, expected_hits, atol=1e-12, rtol=1e-12)

    # A single point has no batch axis; random sampling still returns one ray.
    scalar_ray = lens.sample_sensor_points([0.0, 0.0])
    assert scalar_ray.o.shape == (3,)
    assert scalar_ray.is_valid.shape == ()
    assert scalar_ray.o.dtype == lens.dtype
    precise_value = 0.123456789012345
    precise_ray = lens.sample_sensor_points(
        [precise_value, 0.0], pupil_samples=[0.0, 0.0]
    )
    assert precise_ray.o[0].item() == precise_value


def test_sensor_sampling_rejects_invalid_inputs(sample_singlet_lens):
    """Reject malformed coordinates, proposals, and forward-launch geometry."""
    lens = sample_singlet_lens
    for points in (
        [],
        [1.0],
        [[0, 0, 0]],
        [[math.inf, 0]],
        [[math.nan, 0]],
        [["x", 0]],
        [[True, False]],
        [[1j, 0]],
    ):
        with pytest.raises(ValueError):
            lens.sample_sensor_points(points)
    for pupil_samples in (
        [0, 0],
        [[-0.01, 0.5]],
        [[0.5, 1.01]],
        [[math.nan, 0]],
        [[False, True]],
    ):
        with pytest.raises(ValueError):
            lens.sample_sensor_points([[0, 0]], pupil_samples=pupil_samples)
    for scale in (0, -1, math.inf, math.nan, True, "1"):
        with pytest.raises(ValueError):
            lens.sample_sensor_points([[0, 0]], pupil_scale=scale)
    pupil_z, pupil_radius = lens.get_exit_pupil()
    for z, radius in (
        (float(lens.d_sensor), pupil_radius),
        (math.nan, pupil_radius),
        (pupil_z, 0),
        (pupil_z, math.inf),
    ):
        lens.exit_pupilz, lens.exit_pupilr = z, radius
        with pytest.raises(ValueError):
            lens.sample_sensor_points([[0, 0]])
    for spp in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            lens.sample_sensor(spp=spp)


def test_legacy_sensor_pixels_and_jitter_stay_inside(sample_singlet_lens):
    """Legacy lower/right edges stay unchanged; jitter goes into each pixel."""
    lens = sample_singlet_lens.astype(torch.float64)
    lens.set_sensor_res((4, 3))
    ray = lens.sample_sensor(spp=8)
    assert ray.o.shape == (3, 4, 8, 3)
    width, height = lens.sensor_size
    x, y = torch.meshgrid(
        torch.linspace(-width / 2, width / 2, 5, device=lens.device, dtype=lens.dtype)[
            1:
        ],
        torch.linspace(
            height / 2, -height / 2, 4, device=lens.device, dtype=lens.dtype
        )[1:],
        indexing="xy",
    )
    torch.testing.assert_close(ray.o[..., 0], x[..., None].expand(3, 4, 8))
    torch.testing.assert_close(ray.o[..., 1], y[..., None].expand(3, 4, 8))
    jittered = lens.sample_sensor(spp=32, sub_pixel=True)
    dx = jittered.o[..., 0] - x[..., None]
    dy = jittered.o[..., 1] - y[..., None]
    assert ((dx >= -lens.pixel_size) & (dx <= 0)).all()
    assert ((dy >= 0) & (dy <= lens.pixel_size)).all()
    assert (jittered.o[..., 0].abs() <= width / 2 + 1e-12).all()
    assert (jittered.o[..., 1].abs() <= height / 2 + 1e-12).all()


def test_sensor_samples_trace_to_real_front_surface(sample_singlet_lens):
    """The emitted rays refract through the lens and stop at its front surface."""
    lens = sample_singlet_lens.astype(torch.float64)
    sensor_ray = lens.sample_sensor_points(
        [[0.0, 0.0], [0.0, 0.0]], pupil_samples=[[0.0, 0.0], [0.125, 0.01]]
    )
    initial_d = sensor_ray.d.clone()
    output = lens.trace2obj(sensor_ray)
    assert output.is_valid.bool().all()
    assert torch.isfinite(output.o).all() and torch.isfinite(output.d).all()
    assert (output.d[..., 2] < 0).all()
    torch.testing.assert_close(
        output.d.norm(dim=-1), torch.ones_like(output.is_valid), atol=1e-6, rtol=1e-6
    )
    surface = lens.surfaces[0]
    front_z = surface.sag(output.o[..., 0], output.o[..., 1])
    torch.testing.assert_close(output.o[..., 2], front_z, atol=1e-7, rtol=1e-7)
    assert not torch.allclose(output.d[1], initial_d[1])


def test_default_pupil_samples_stay_random_with_uniform_lens_sampling():
    # Regression: with lens.pupil_sampling = "uniform", the default branch
    # passed the sensor batch shape to sample_circle, which then laid out a
    # fixed pupil grid over the sensor positions: one point always got the
    # pupil centre and sample_sensor(spp=1) collapsed to a pinhole.
    from deeplens import GeoLens

    lens = GeoLens("datasets/lenses/cooke.json", device="cpu", dtype=torch.float64)
    lens.pupil_sampling = "uniform"
    point = torch.zeros(64, 2, dtype=torch.float64)
    pupil_z, _ = map(float, lens.get_exit_pupil())
    first, second = (lens.sample_sensor_points(point) for _ in range(2))

    def pupil_xy(ray):
        t = (pupil_z - ray.o[..., 2:]) / ray.d[..., 2:]
        return (ray.o + t * ray.d)[..., :2]

    a, b = pupil_xy(first), pupil_xy(second)
    assert not torch.allclose(a, b)
    assert a.norm(dim=-1).std() > 0
