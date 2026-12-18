"""Geometric PSF and MTF at infinity use the same pupil as spot analysis."""

import pytest
import torch

from deeplens import GeoLens


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_stopped_down_corner_has_aimed_psf_energy(dtype, lenses_dir):
    """The RF24 corner misses the stop without aiming, even at float64."""
    torch.manual_seed(0)
    lens = GeoLens(
        f"{lenses_dir}/camera/rf24mm_f1.8.json",
        device="cpu",
        dtype=dtype,
        ray_aiming=True,
    )
    lens.set_fnum(32)
    lens.calc_fov()
    y = lens.relative_field_to_sensor_y(1.0)
    for wvln in lens.wvln_rgb:
        psf = lens.psf([0.0, -y, -1e9], wvln=wvln, spp=2048, ks=64)
        assert psf.sum().item() == pytest.approx(1)
        _, tangential, sagittal = lens.psf2mtf(psf, lens.pixel_size)
        assert tangential[0] > 0.9 and sagittal[0] > 0.9


@pytest.mark.parametrize("recenter", [True, False])
def test_mixed_psf_depths_preserve_field_order(sample_singlet_lens, recenter):
    """Infinite and finite points share a batch without losing their individual PSFs."""
    lens = sample_singlet_lens
    far = [[0.1, 0.2, -1e9], [-0.3, 0.0, float("-inf")]]
    near = [[0.0, 0.0, -500.0]]
    torch.manual_seed(0)
    mixed = lens.psf([far[0], near[0], far[1]], ks=64, spp=2048, recenter=recenter)
    assert mixed.shape == (3, 64, 64)
    torch.testing.assert_close(mixed.sum((-2, -1)), mixed.new_ones(3))
    torch.manual_seed(0)
    far_only = lens.psf(far, ks=64, spp=2048, recenter=recenter)
    near_only = lens.psf(near, ks=64, spp=2048, recenter=recenter)
    torch.testing.assert_close(mixed[[0, 2]], far_only)
    torch.testing.assert_close(mixed[1], near_only[0])
