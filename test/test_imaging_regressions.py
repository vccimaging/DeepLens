"""Regression tests for lens precision and image sampling."""

import math

import pytest
import torch

from deeplens.geometric_surface import Spheric


@pytest.mark.parametrize("plane", ["sagittal", "meridional"])
def test_parallel_layout_fan_uses_lens_precision(sample_singlet_lens, plane):
    lens = sample_singlet_lens.astype(torch.float64)
    angle = 7.3
    ray = lens.sample_parallel_2D(fov=angle, plane=plane)
    assert ray.o.dtype == ray.d.dtype == lens.dtype
    axis = 0 if plane == "sagittal" else 1
    assert ray.d[0, axis].item() == pytest.approx(
        math.sin(math.radians(angle)), abs=1e-12
    )


def test_finite_layout_fan_uses_lens_precision(sample_singlet_lens):
    lens = sample_singlet_lens.astype(torch.float64)
    angle, depth = 7.3, -123.0
    ray = lens.sample_point_source_2D(fov=angle, depth=depth)
    assert ray.o.dtype == ray.d.dtype == lens.dtype
    assert ray.o[0, 0].item() == pytest.approx(
        depth * math.tan(math.radians(angle)), abs=1e-12
    )


def test_radial_distortion_samples_angles_in_lens_precision(sample_singlet_lens):
    lens = sample_singlet_lens.astype(torch.float64)
    lens.rfov = math.radians(3.1)
    angles, _ = lens.calc_distortion_radial(num_points=4, num_rays=64)
    assert float(angles[1]) == pytest.approx(3.1 / 3, abs=1e-12)


def test_inverse_distortion_through_a_tilted_float64_surface(sample_singlet_lens):
    lens = sample_singlet_lens.astype(torch.float64)
    back = lens.surfaces[-1]
    lens.surfaces[-1] = Spheric(
        c=back.c,
        r=back.r,
        d_next=back.d_next,
        mat2="air",
        vec_local=[0.01, 0, 1],
        device=lens.device,
    ).astype(lens.dtype)
    grid = lens.calc_inv_distortion_map(num_grid=(3, 3))
    assert grid.dtype == lens.dtype
    assert torch.isfinite(grid).all()


@pytest.mark.parametrize("method", ["warp", "unwarp"])
def test_float64_lens_resamples_float32_image(sample_singlet_lens, method):
    lens = sample_singlet_lens.astype(torch.float64)
    image = torch.ones(
        1, 3, 7, 9, device=lens.device, dtype=torch.float32, requires_grad=True
    )
    result = getattr(lens, method)(image, num_grid=3)
    assert result.shape == image.shape
    assert result.dtype == image.dtype
    assert torch.allclose(result[..., 3, 4], image[..., 3, 4])
    result.sum().backward()
    assert torch.isfinite(image.grad).all()
    assert image.grad.sum() > 0


@pytest.mark.parametrize("return_field", [False, True])
@pytest.mark.parametrize(
    "width,height,ks", [(129, 65, 9), (128, 64, 8), (129, 65, 8), (128, 64, 9)]
)
def test_coherent_patch_uses_physical_sensor_offsets(
    sample_singlet_lens, monkeypatch, width, height, ks, return_field
):
    """At zero propagation distance, the pupil impulse must land in the crop."""
    lens = sample_singlet_lens.astype(torch.float64)
    lens.set_sensor_res((width, height))
    dx, dy = 16, 8
    pupil = torch.zeros(height, height, dtype=torch.complex128, device=lens.device)
    pupil[height // 2 - dy, height // 2 + dx] = 1j
    center = torch.tensor(
        [2 * dx / width, 2 * dy / height], dtype=lens.dtype, device=lens.device
    )
    monkeypatch.setattr(lens, "pupil_field", lambda **kwargs: (pupil, center))
    monkeypatch.setattr(lens, "get_exit_pupil", lambda: (lens.d_sensor, 1.0))
    patch = lens.psf_coherent([0, 0, -20000], ks=ks, return_field=return_field)
    assert patch.is_complex() == return_field
    expected = torch.zeros((ks, ks), device=lens.device, dtype=patch.dtype)
    expected[ks // 2, ks // 2] = 1j if return_field else 1
    torch.testing.assert_close(patch, expected)


def test_coherent_patch_outside_propagated_grid_is_zero(
    sample_singlet_lens, monkeypatch
):
    lens = sample_singlet_lens.astype(torch.float64)
    lens.set_sensor_res((201, 65))
    pupil = torch.ones(65, 65, dtype=torch.complex128, device=lens.device)
    center = torch.tensor([0.95, 0.0], dtype=lens.dtype, device=lens.device)
    monkeypatch.setattr(lens, "pupil_field", lambda **kwargs: (pupil, center))
    monkeypatch.setattr(lens, "get_exit_pupil", lambda: (lens.d_sensor, 1.0))
    patch = lens.psf_coherent([0, 0, -20000], ks=9)
    assert patch.shape == (9, 9)
    assert torch.count_nonzero(patch) == 0


@pytest.mark.parametrize("model", ["psf_huygens", "psf_coherent"])
def test_final_propagation_uses_wavelength_in_glass(
    sample_singlet_lens, monkeypatch, model
):
    """For a fixed exit field, 600 nm in n=1.5 propagates like 400 nm in air."""
    from deeplens import Material, Ray

    lens = sample_singlet_lens.astype(torch.float64)
    lens.set_sensor_res((65, 65))
    # Fix the secondary sources to isolate the last leg from upstream refraction.
    kw = {"dtype": lens.dtype, "device": lens.device}
    pupil_z = lens.d_sensor.item() - 2.5
    monkeypatch.setattr(lens, "get_exit_pupil", lambda: (pupil_z, 1.0))
    if model == "psf_coherent":
        pupil = torch.zeros(65, 65, device=lens.device, dtype=torch.complex128)
        pupil[32, 32] = 1
        center = torch.zeros(2, **kw)
        monkeypatch.setattr(lens, "pupil_field", lambda **kwargs: (pupil, center))
    else:

        def source(ray):
            return Ray(
                torch.tensor([[0.0, 0.0, pupil_z]], **kw),
                torch.tensor([[0.0, 0.0, 1.0]], **kw),
                wvln=ray.wvln,
                is_coherent=True,
                device=lens.device,
            )

        monkeypatch.setattr(lens, "trace2exit_pupil", source)

    def field(material, wvln):
        lens.surfaces[-1].mat2 = Material(material, device=lens.device)
        return getattr(lens, model)(
            [0.0, 0.0, -20000.0],
            ks=9,
            wvln=wvln,
            spp=1,
            recenter=False,
            return_field=True,
        )

    reference = field("air", 0.4)
    assert reference.abs().square().sum().item() == pytest.approx(1.0)
    torch.testing.assert_close(field("1.5/1e38", 0.6), reference, atol=1e-8, rtol=1e-7)
