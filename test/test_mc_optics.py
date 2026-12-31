"""Optical checks for common-ray manufacturing measurements."""

import math

import numpy as np
import pytest
import torch

from addons.deeplens_tolerance import SensorCompensator
from addons.deeplens_tolerance.optics import OpticalBench, _focus
from deeplens import GeoLens, Ray
from deeplens.analysis.spot import spot_radii
from deeplens.config import SPP_CALC, SPP_PSF
from deeplens.geometric_surface import Plane, ThinLens


def _bench(lens, **settings):
    options = dict(
        fields=[0.0, 0.5, 1.0],
        wavelengths=lens.wvln_rgb,
        depth=math.inf,
        spp=SPP_CALC,
        ray_seed=0,
        compensation="fixed_sensor",
        frequency=25.0,
        pupil_sampling="uniform",
    )
    return OpticalBench(lens, **(options | settings))


@pytest.mark.parametrize("sampling", ["random", "uniform"])
def test_mtf_matches_both_chart_axes_and_keeps_its_sensor(
    sample_cellphone_lens, sampling
):
    lens = sample_cellphone_lens.astype(torch.float64)
    rng = torch.get_rng_state()
    bench = _bench(lens, pupil_sampling=sampling)
    nominal, sensor, _ = bench.evaluate(lens)
    assert torch.equal(rng, torch.get_rng_state())
    chart = lens.mtf_polychromatic(
        relative_fov_list=[0.0, 0.5, 1.0],
        depth=math.inf,
        wvln_list=lens.wvln_rgb,
        spp=SPP_CALC,
        freq=[25.0],
        pupil_sampling=sampling,
    )
    expected = np.hstack([chart["tan"], chart["sag"]])
    np.testing.assert_allclose(nominal[:3].cpu().numpy(), expected, atol=1e-9)
    assert bench.fractions == [0.0, 0.5, 1.0, -0.5, -1.0]
    assert bench.mirror_sampling == "mirrored_pupil"
    torch.testing.assert_close(nominal[1:3], nominal[3:])
    torch.testing.assert_close(bench.heights[1:3], -bench.heights[3:])
    assert 0 < bench.heights[1] < bench.heights[2]
    trial = lens.clone()
    trial.surfaces[-1].d_next.add_(1.0)
    measured, z, _ = bench.evaluate(trial)
    torch.testing.assert_close(sensor, z)
    torch.testing.assert_close(measured, nominal)


@pytest.mark.parametrize("depth", [-1000.0, math.inf])
def test_shared_primary_focus_with_hidden_axis_and_repeated_fields(
    sample_singlet_lens, depth
):
    lens = sample_singlet_lens.astype(torch.float64)
    lens.pupil_sampling = "uniform"
    nominal_z = lens.d_sensor.item()
    bench = _bench(
        lens,
        compensation="refocus",
        fields=[0.5, 1.0, 0.5],
        frequency=None,
        depth=depth,
        spp=SPP_CALC,
    )
    values, z, valid = bench.evaluate(lens)
    assert bench.fractions == [0.5, 1.0]
    assert bench.scored == [0, 1, 0]
    torch.testing.assert_close(z, _minimum_from_defocus_scan(lens, depth))
    assert float(z) != pytest.approx(nominal_z)
    assert lens.d_sensor.item() == nominal_z
    # Compare with independent, per-color traces on the same physical sensor.
    focused = lens.clone()
    focused.d_sensor = float(z)
    rays = [
        focused.trace2sensor(
            focused.sample_from_fov(
                0.0,
                [math.degrees(lens.rfov) * f for f in bench.fractions],
                depth=depth,
                num_rays=SPP_CALC,
                wvln=w,
            )
        )
        for w in lens.wvln_rgb
    ]
    assert all(r.is_valid.bool().all() for r in rays)
    pixels = torch.cat([r.o[..., :2] for r in rays], dim=1)
    expected = pixels.var(1, correction=0).sum(-1).sqrt() * 1000
    torch.testing.assert_close(values[:, 0], expected)
    assert (valid == 1).all()

    blocked = lens.clone()
    blocked.surfaces[0].pos_y.add_(100.0)
    penalty, fallback, transmitted = bench.evaluate(blocked)
    torch.testing.assert_close(fallback, z)
    assert transmitted.count_nonzero() == 0
    torch.testing.assert_close(penalty, torch.full_like(penalty, lens.r_sensor * 1000))


def test_rms_matches_polychromatic_spots(sample_singlet_lens):
    lens = sample_singlet_lens.astype(torch.float64)
    lens.pupil_sampling = "uniform"
    bench = _bench(lens, frequency=None, spp=SPP_PSF)
    result, _, transmitted = bench.evaluate(lens)
    rms, _, through = spot_radii(lens)
    torch.testing.assert_close(result[:, 0], rms)
    torch.testing.assert_close(transmitted, through.to(result))


def test_asymmetric_fields_and_lost_mtf(sample_singlet_lens):
    lens = sample_singlet_lens.astype(torch.float64)
    lens.surfaces[1].pos_y.add_(0.1)
    bench = _bench(lens, fields=[0.5], pupil_sampling="random")
    data, _, _ = bench.evaluate(lens)
    assert bench.mirror_sampling == "resampled"
    assert not torch.allclose(data[0], data[1])
    heights = bench.heights.clone()
    lens.surfaces[0].pos_y.add_(100.0)
    trial, _, fraction = bench.evaluate(lens)
    assert fraction.count_nonzero() == trial.count_nonzero() == 0
    torch.testing.assert_close(bench.heights, heights)


def _minimum_from_defocus_scan(lens, depth):
    """Fit a parabola to squared spot radii at three physical sensor positions."""
    launch = lens.sample_from_fov(0.0, 0.0, depth=depth, num_rays=SPP_CALC)
    traced, _ = lens.trace(launch)
    z = lens.d_sensor

    def variance(plane):
        rays = traced.clone().prop_to(plane)
        xy = rays.o[rays.is_valid.bool(), :2]
        return xy.var(0, correction=0).sum()

    left, center, right = variance(z - 1), variance(z), variance(z + 1)
    return z + (left - right) / (2 * (left + right - 2 * center))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_laterally_displaced_focus_with_nearly_axial_ray(dtype):
    # All five rays meet 50 µm off axis. The first crosses the global axis
    # thousands of millimeters beyond the actual focus.
    origin = torch.tensor(
        [[[0.0501, 0, 0], [5, 0, 0], [-5, 0, 0], [0, 5, 0], [0, -5, 0]]],
        dtype=dtype,
    )
    focus = origin.new_tensor([0.05, 0.0, 50.0])
    ray = Ray(origin, focus - origin, 0.55)
    fallback = origin.new_tensor(41.0)
    torch.testing.assert_close(_focus(ray, 0, fallback), focus[2])
    ray.prop_to(46.0)
    torch.testing.assert_close(_focus(ray, 0, fallback), focus[2])


def test_decentered_refocus_matches_physical_spot_minimum(sample_singlet_lens):
    lens = sample_singlet_lens.astype(torch.float64)
    lens.pupil_sampling = "uniform"
    bench = _bench(lens, compensation="refocus")
    bench.evaluate(lens)
    trial = lens.clone()
    for face in trial.surfaces:
        face.pos_x.add_(0.001)
    expected = _minimum_from_defocus_scan(trial, math.inf)
    _, sensor, _ = bench.evaluate(trial)
    torch.testing.assert_close(sensor, expected)
    SensorCompensator(limit_mm=2.0).apply(trial)
    torch.testing.assert_close(trial.d_sensor, expected)


@pytest.mark.parametrize("count", [0, 1, 5])
def test_parallel_or_insufficient_focus_fan_uses_fallback(count):
    o = torch.zeros((1, 5, 3), dtype=torch.float64)
    o[0, :, 0] = torch.arange(5)
    d = o.new_tensor([-0.1, 0, 1]).expand_as(o)
    ray = Ray(o, d, 0.55)
    ray.is_valid[0, count:] = 0
    ray.o[0, count:] = torch.nan
    fallback = o.new_tensor(17.0)
    assert _focus(ray, 0, fallback) == fallback


@pytest.mark.parametrize("focal_length", [-20.0, 2.5])
def test_unreachable_focus_is_rejected_before_travel_clipping(focal_length):
    lens = GeoLens(device="cpu", dtype=torch.float64)
    lens.surfaces = [ThinLens(0.5, 3.0, f=5.0), Plane(3.0, 2.0, "air")]
    lens.astype(torch.float64)
    lens.set_sensor((4.0, 4.0), (64, 64))
    lens.pupil_sampling = "uniform"
    lens.refresh_optics()
    bench = _bench(lens, fields=[0.0], compensation="refocus")
    bench.evaluate(lens)
    lens.surfaces[0].f.fill_(focal_length)
    with pytest.raises(ValueError, match="(sensor|focus)"):
        bench.evaluate(lens)
    for limit in (1.0, 3.0):
        with pytest.raises(ValueError, match="(sensor|focus)"):
            SensorCompensator(limit).apply(lens)
        assert float(lens.d_sensor) == 5.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_collimating_decentered_lens_does_not_move_sensor(dtype):
    lens = GeoLens(device="cpu", dtype=dtype)
    lens.surfaces = [ThinLens(2.0, 13.0, f=10.0, pos_xy=[0.01, 0.0])]
    lens.astype(dtype)
    lens.set_sensor((4.0, 4.0), (64, 64))
    lens.pupil_sampling = "uniform"
    lens.refresh_optics()
    with pytest.raises(ValueError, match="No finite sensor focus"):
        SensorCompensator(0.5, depth=-10.0).apply(lens)
    assert float(lens.d_sensor) == 13.0
    _, z, _ = _bench(lens, fields=[0.0], compensation="refocus", depth=-10.0).evaluate(
        lens
    )
    assert float(z) == 13.0
