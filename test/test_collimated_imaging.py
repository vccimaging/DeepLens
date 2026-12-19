"""Test infinite-distance launch geometry and tilted-pupil phase."""

import json
import math

import numpy as np
import pytest
import torch

from deeplens import GeoLens


@pytest.mark.parametrize("projection", ["rectilinear", "ftheta"])
def test_collimated_psf_matches_the_field_direction(
    sample_singlet_lens, projection, monkeypatch
):
    lens = sample_singlet_lens.astype(torch.float64)
    lens.set_projection(projection)
    x, y = 0.7, -0.6
    vector = torch.tensor([x, y], dtype=lens.dtype, device=lens.device)
    image = vector * vector.new_tensor(lens.sensor_size) / 2
    radius = image.norm().item()
    theta = radius / lens.foclen
    if projection == "rectilinear":
        theta = math.atan(theta)
    expected = -image / radius * math.sin(theta)
    launch = lens._sample_collimated

    def check(*args, **kwargs):
        ray = launch(*args, **kwargs)
        torch.testing.assert_close(ray.d[..., :2], expected.expand_as(ray.d[..., :2]))
        return ray

    monkeypatch.setattr(lens, "_sample_collimated", check)
    kwargs = dict(ks=51, spp=1024, pupil_sampling="uniform")
    batch = lens.psf([[x, y, -1e9], [x, y, -500.0], [x, y, -math.inf]], **kwargs)
    assert torch.isfinite(batch).all()
    torch.testing.assert_close(batch[0], batch[2])
    torch.testing.assert_close(batch[0], lens.psf([x, y, math.inf], **kwargs))
    assert batch[0].sum().item() == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("wave", [0.248, 0.85])
@torch.no_grad()
def test_collimated_raywave_in_uv_and_nir(wave, tmp_path, device_auto):
    """Check a 20°+ field in a synthetic fused-silica singlet."""
    prescription = {
        "r_sensor": 5.0,
        "sensor_res": [5000, 5000],
        "surfaces": [
            dict(type="Spheric", r=0.5, roc=10.0, d_next=0.5, mat2="f_silica"),
            dict(type="Spheric", r=0.6, roc=-10.0, d_next=9.0, mat2="air"),
        ],
    }
    path = tmp_path / "silica.json"
    path.write_text(json.dumps(prescription))
    lens = GeoLens(
        filename=str(path),
        device=device_auto,
        dtype=torch.float64,
        design_wavelengths=[wave],
        primary_wvln=wave,
        projection="ftheta",
        pupil_sampling="uniform",
    )
    args = dict(ks=15, spp=16384, wvln=wave, return_field=True)
    field = lens.psf_raywave([0.98, 0.64, -math.inf], **args)
    ref = lens.psf_huygens([0.98, 0.64, -1e9], **args)
    assert torch.vdot(field.flatten(), ref.flatten()).abs().item() > 0.97
    assert field.abs().square().sum().item() == pytest.approx(1.0, abs=1e-6)


def test_diffraction_mtf_uses_same_plane_wave_at_infinity(sample_singlet_lens):
    lens = sample_singlet_lens
    options = dict(
        relative_fov_list=[0.6], method="diffraction", freq=[0.0, 10.0, 25.0], spp=4096
    )
    far = lens.mtf_polychromatic(**options, depth=-1e9)
    infinite = lens.mtf_polychromatic(**options, depth=math.inf)
    assert far["field_wavelengths_fitted"] == [3]
    for key in ("tan", "sag"):
        np.testing.assert_allclose(far[key], infinite[key], atol=1e-8)
