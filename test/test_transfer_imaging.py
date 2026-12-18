"""Regression checks for optical transfer, diffraction, and PSF-grid interpolation."""

import numpy as np
import pytest
import torch

from deeplens.geolens_pkg.eval_mtf import diffraction_mtf, geometric_otf
from deeplens.imgsim import interp_psf_map


def test_circular_pupil_cutoff_and_gradient():
    freq = torch.tensor(
        [0.0, 250.0, 500.0, 700.0], dtype=torch.float64, requires_grad=True
    )
    mtf = diffraction_mtf(freq, 0.5, 4)
    half = (2 / np.pi) * (np.pi / 3 - np.sqrt(3) / 4)
    torch.testing.assert_close(mtf, freq.new_tensor([1.0, half, 0.0, 0.0]))
    mtf.sum().backward()
    assert torch.isfinite(freq.grad).all()
    assert freq.grad[2:].count_nonzero() == 0
    np.testing.assert_allclose(diffraction_mtf([0, 250, 500], 0.5, 4), [1, half, 0])


def test_lateral_color_cancels_only_one_axis():
    hits = torch.tensor(
        [[[[0.0, 0.0], [0.0, 0.0]]], [[[0.0, 0.05], [0.0, float("nan")]]]],
        requires_grad=True,
    )
    otf, count = geometric_otf(
        hits, torch.ones_like(hits[..., 0]), torch.tensor([0.0, 10.0])
    )
    assert count.tolist() == [[2], [1]]
    pooled = otf.mean(0).abs()
    torch.testing.assert_close(
        pooled, torch.tensor([[[1.0, 1.0], [1.0, 0.0]]]), atol=1e-6, rtol=0.0
    )
    otf.real.sum().backward()
    assert torch.isfinite(hits.grad).all()


def test_rectangular_packed_interpolation_and_gradients():
    values = torch.arange(6.0, dtype=torch.float64).reshape(2, 3, 1, 1, 1)
    kernels = (values * torch.eye(3, dtype=torch.float64)).requires_grad_()
    packed = kernels.permute(2, 0, 3, 1, 4).reshape(1, 6, 9)
    output = interp_psf_map(packed, (3, 2), (5, 3))
    torch.testing.assert_close(interp_psf_map(kernels, None, (5, 3)), output)
    assert output.shape == (1, 9, 15)
    torch.testing.assert_close(
        output[:, 3:6, 6:9], torch.eye(3, dtype=output.dtype)[None] * 2.5
    )
    torch.testing.assert_close(output[:, -3:, -3:], packed[:, -3:, -3:])
    output.sum().backward()
    assert (kernels.grad > 0).all()
    with pytest.raises(ValueError):
        interp_psf_map(packed, (1, 2), (5, 3))


def test_diffraction_disk_defocus_and_lateral_color():
    from deeplens.geolens_pkg.eval_mtf import _pupil_function, _pupil_otf

    na = 0.125
    axis = np.linspace(-na, na, 161)
    x, y = np.meshgrid(axis, axis)
    mask = x * x + y * y <= na**2
    x, y = x[mask], y[mask]
    flat = _pupil_function(x, y, x * 0)
    tilted = _pupil_function(x, y, 0.5 * x / na)
    defocus = _pupil_function(x, y, 1.5 * (x * x + y * y) / na**2)
    shifts = np.array([0, 0.25, 0.5, 0.75, 1.1]) * 2 * na / flat["cell"]
    reference = diffraction_mtf([0.0, 125.0, 250.0, 375.0, 550.0], 0.5, 4.0)
    for cut in ("l", "m"):
        np.testing.assert_allclose(_pupil_otf(flat, shifts, cut), reference, atol=0.015)
    assert (
        abs(_pupil_otf(flat, shifts, "l")[2] + _pupil_otf(tilted, shifts, "l")[2])
        < 1e-5
    )
    assert abs(_pupil_otf(defocus, shifts, "l")[1]) < reference[1] * 0.5
    assert _pupil_function(x * 0, y, x * 0) is None


@pytest.mark.parametrize("method", ["geometric", "diffraction"])
def test_polychromatic_lens_dc_repeatable(sample_singlet_lens, method):
    lens = sample_singlet_lens
    state = torch.get_rng_state()
    kwargs = dict(
        relative_fov_list=[0.0, 0.4],
        freq=[0.0, 25.0, 50.0],
        wvln_list=[0.49, 0.62],
        weights=[1, 2],
        method=method,
        spp=4096,
    )
    old_dtype = lens.dtype
    data = lens.mtf_polychromatic(**kwargs)
    assert lens.dtype == old_dtype
    assert torch.equal(state, torch.get_rng_state())
    for key in ("tan", "sag"):
        assert data[key].shape == (2, 3)
        assert (data[key] >= 0).all() and (data[key] <= 1 + 1e-8).all()
        np.testing.assert_allclose(data[key][:, 0], 1.0, atol=1e-9)
    np.testing.assert_allclose(
        lens.mtf_polychromatic(**kwargs)["tan"], data["tan"], atol=1e-7
    )
    for bad in (dict(method="bad"), dict(weights=[0.0, 0.0]), dict(freq=[-0.5])):
        with pytest.raises(ValueError):
            lens.mtf_polychromatic(**{**kwargs, **bad})


def test_geometric_mtf_combines_complex_otfs(sample_singlet_lens, monkeypatch):
    lens = sample_singlet_lens
    lens.fnum = 0.0

    def two_colors(ray):
        ray.o[..., :2] = 0
        if ray.wvln > 0.55:
            ray.o[..., 1] = 0.05
        return ray

    monkeypatch.setattr(lens, "trace2sensor", two_colors)
    data = lens.mtf_polychromatic(
        relative_fov_list=[0.0], wvln_list=[0.5, 0.6], freq=[0.0, 10.0], spp=16
    )
    np.testing.assert_allclose(data["tan"], [[1, 0]], atol=1e-6)
    np.testing.assert_allclose(data["sag"], [[1, 1]])
    weighted = lens.mtf_polychromatic(
        relative_fov_list=[0.0],
        wvln_list=[0.5, 0.6],
        weights=[3, 1],
        freq=[10.0],
        spp=16,
    )
    np.testing.assert_allclose(weighted["tan"], [[0.5]], atol=1e-6)


@pytest.mark.parametrize("method", ["geometric", "diffraction"])
def test_blocked_field_has_no_mtf(sample_singlet_lens, monkeypatch, method):
    lens = sample_singlet_lens.astype(torch.float64)

    def blocked(ray):
        ray.is_valid.zero_()
        return ray

    monkeypatch.setattr(lens, "trace2sensor", blocked)
    data = lens.mtf_polychromatic(
        relative_fov_list=[0.0], method=method, freq=[0.0, 10.0], spp=16
    )
    assert np.isnan(data["tan"]).all() and np.isnan(data["sag"]).all()
    assert data["field_wavelengths_fitted"] == [0]
