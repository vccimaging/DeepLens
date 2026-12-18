"""Complex and intensity PSF measurements for oblique exit-pupil propagation."""

import pytest
import torch


def test_field_and_intensity_are_registered_on_the_same_grid(sample_cellphone_lens):
    lens = sample_cellphone_lens.astype(torch.float64)
    lens.pupil_sampling = "uniform"
    point = [0.45, 0.0, -20000.0]
    center = lens.psf(
        point, model="raywave", ps=0.001, ks=11, spp=8192, return_field=True
    )
    image = lens.psf_raywave(point, ps=0.001, ks=11, spp=8192)
    assert center.is_complex()
    assert image.sum().item() == pytest.approx(1.0, abs=1e-6)
    torch.testing.assert_close(
        center.abs().square(), image.double(), rtol=1e-6, atol=1e-8
    )


def test_raywave_rejects_invalid_sampling(sample_singlet_lens):
    lens = sample_singlet_lens
    with pytest.raises(ValueError, match="float64"):
        lens.psf_raywave([0.0, 0.0, -20000.0])
    lens.astype(torch.float64)
    for kwargs in [
        dict(spp=0),
        dict(ks=-3),
        dict(ps=0.0),
        dict(ps=float("inf")),
        dict(ps=0.01, ks=None),
    ]:
        with pytest.raises(ValueError):
            lens.psf_raywave([0.0, 0.0, -20000.0], **kwargs)


def test_geometric_sampling_override_is_deterministic(sample_singlet_lens):
    lens = sample_singlet_lens
    point = [0.2, 0.0, -20000.0]
    torch.manual_seed(1)
    a = lens.psf(point, spp=1024, pupil_sampling="uniform")
    torch.manual_seed(2)
    b = lens.psf_geometric(point, spp=1024, pupil_sampling="uniform")
    assert lens.pupil_sampling == "random"
    torch.testing.assert_close(a, b)


@pytest.mark.parametrize("ks", [14, 15])
@torch.no_grad()
def test_oblique_raywave_matches_huygens(sample_cellphone_lens, ks):
    """Compare amplitude and relative phase at a 27.7 degree diagonal field."""
    lens = sample_cellphone_lens.astype(torch.float64)
    lens.set_sensor_res((5000, 5000))

    def trace(model):
        torch.manual_seed(123)
        return lens.psf(
            [0.98, 0.64, -20000.0],
            model=model,
            wvln=0.587,
            ks=ks,
            spp=16384,
            return_field=True,
        )

    field = trace("raywave")
    reference = trace("huygens")
    assert torch.vdot(field.flatten(), reference.flatten()).abs().item() > 0.97
    corr = torch.corrcoef(
        torch.stack(
            [field.abs().square().flatten(), reference.abs().square().flatten()]
        )
    )
    assert corr[0, 1] > 0.97


def test_raywave_folded_spectrum_and_gradient(sample_cellphone_lens, monkeypatch):
    """Moving the sensor has the same derivative on both FFT layouts."""
    from deeplens.geolens_pkg import pupil_diffraction

    lens = sample_cellphone_lens.astype(torch.float64)
    gap = lens.surfaces[-1].d_next.requires_grad_()

    def image():
        torch.manual_seed(123)
        return lens.psf_raywave(
            [0.4, 0.1, -20000.0],
            ks=15,
            wvln=0.587,
            spp=16384,
            ps=0.001,
            recenter=False,
            return_field=True,
        )

    def energy(u):
        return u[5:10, 5:10].abs().square().sum()

    reference = image()
    grad = torch.autograd.grad(energy(reference), gap)[0]
    step = 1e-6
    with torch.no_grad():
        gap.add_(step)
        plus = energy(image())
        gap.sub_(2 * step)
        minus = energy(image())
        gap.add_(step)
    assert abs(grad.item()) > 1e-5
    torch.testing.assert_close(grad, (plus - minus) / (2 * step), atol=1e-5, rtol=0.002)
    monkeypatch.setattr(pupil_diffraction, "_MAX_PUPIL_FFT_BYTES", 8 << 20)
    folded = image()
    folded_grad = torch.autograd.grad(energy(folded), gap)[0]
    torch.testing.assert_close(folded, reference, atol=1e-8, rtol=1e-6)
    torch.testing.assert_close(folded_grad, grad, atol=1e-6, rtol=1e-5)
