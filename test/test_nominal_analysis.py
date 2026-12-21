"""Optical measurements and isolated prescription updates on real lenses."""

import math

import numpy as np
import pytest
import torch

from deeplens import GeoLens, Ray
from deeplens.analysis import distortion, illumination, mtf, psf, spot
from deeplens.geometric_surface import Plane
from deeplens.phase_surface import Binary2Phase


def test_measurements_available_without_reporting(sample_singlet_lens, capsys):
    lens = sample_singlet_lens
    lens.pupil_sampling = "uniform"
    capsys.readouterr()
    rms, radius, through = spot.spot_radii(lens)
    assert not capsys.readouterr().out
    summary = lens.analysis_spot()
    for i, key in enumerate(("fov0.0", "fov0.5", "fov1.0")):
        assert summary[key] == pytest.approx(
            {
                "rms": float(rms[i]),
                "radius": float(radius[i]),
                "throughput": float(through[i]),
            },
            abs=0.000051,
        )
    opts = dict(num_points=5, num_grid=3)
    np.testing.assert_equal(
        distortion.distortion_ftan(lens, **opts)["actual"],
        lens.distortion_ftan(**opts)["actual"],
    )
    torch.testing.assert_close(
        illumination.vignetting(lens, num_grid=3), lens.vignetting(num_grid=3)
    )
    field = [0.0, 0.5, -1000.0]
    image = psf.psf_geometric(lens, field, ks=31, spp=256)
    torch.testing.assert_close(image, lens.psf_geometric(field, ks=31, spp=256))
    for curve, reference in zip(
        mtf.psf2mtf(image, lens.pixel_size),
        GeoLens.psf2mtf(image, lens.pixel_size),
        strict=True,
    ):
        np.testing.assert_equal(curve, reference)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("arcmin", [-1, 1])
@pytest.mark.parametrize("surface", [Plane, Binary2Phase])
def test_small_tilt_preserves_incidence(surface, arcmin, dtype):
    angle = math.radians(arcmin / 60)
    face = surface(
        r=5,
        d_next=torch.tensor(1.0, dtype=dtype),
        mat2="n-bk7",
        vec_local=[math.sin(angle), 0.0, math.cos(angle)],
    )
    ray = Ray(
        torch.tensor([[0.0, 0.0, -1.0]], dtype=dtype),
        torch.tensor([[0.0, 0.0, 1.0]], dtype=dtype),
        wvln=0.55,
    )
    local = face.to_local_coord(ray.clone())
    assert local.d[0, 0].item() == pytest.approx(-math.sin(angle), abs=1e-9)
    torch.testing.assert_close(face.to_global_coord(local).d, ray.d)
    if surface is Plane:
        out = face.ray_reaction(ray, 1.0, 1.5)
        expected = math.sin(angle - math.asin(math.sin(angle) / 1.5))
        assert out.d[0, 0].item() == pytest.approx(expected, abs=1e-9)


def test_refresh_rebuilds_pose_and_preserves_limits(sample_singlet_lens):
    lens = sample_singlet_lens
    nominal_z = float(lens.d_sensor)
    trial = lens.clone()
    trial.pupil_sampling = "uniform"
    face = trial.surfaces[0]
    angle = math.radians(0.05)
    normal = [math.sin(angle), 0.0, math.cos(angle)]
    face.vec_local.copy_(face.vec_local.new_tensor(normal))
    trial.surfaces[-1].d_next.add_(5.0)
    trial.refresh_optics()
    assert float(lens.d_sensor) == nominal_z
    assert float(trial.d_sensor) == pytest.approx(nominal_z + 5.0)
    assert trial.bfl_max == lens.bfl_max < trial.bound_extents()["bfl"][1]
    assert trial.widened_constraints == lens.widened_constraints
    launch = trial.sample_from_fov(0.0, 0.0, num_rays=64)
    fresh = type(face)(
        r=face.r,
        d_next=face.d_next,
        c=face.c,
        mat2=face.mat2.name,
        vec_local=normal,
        device=lens.device,
    )
    torch.testing.assert_close(
        face.to_local_coord(launch.clone()).d, fresh.to_local_coord(launch.clone()).d
    )
    torch.testing.assert_close(
        lens.surfaces[0].to_local_coord(launch.clone()).d, launch.d
    )
    trial.post_computation()
    assert trial.bfl_max > trial.bound_extents()["bfl"][1]
