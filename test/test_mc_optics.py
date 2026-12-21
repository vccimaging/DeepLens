"""Optical checks for common-ray manufacturing measurements."""

import math

import numpy as np
import pytest
import torch

from addons.deeplens_tolerance.optics import OpticalBench
from deeplens.analysis.spot import spot_radii
from deeplens.config import SPP_CALC, SPP_PSF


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
    torch.testing.assert_close(z, lens.calc_sensor_plane(depth))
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
