"""Optical merit tests for independent wavelength, pupil and wavefront controls."""

import math

import pytest
import torch

from deeplens import Ray


def _spot(x, wvln=0.55):
    o = torch.stack((x, x * 0, x * 0), dim=-1)
    return Ray(
        o, torch.tensor([0.0, 0.0, 1.0]).expand_as(o), wvln=wvln, device=x.device
    )


def test_mtf_uses_common_reference_and_two_directions(sample_singlet_lens):
    lens = sample_singlet_lens
    x = torch.tensor([[0.0, 0.0]], device=lens.device, dtype=torch.float64)
    offset = torch.tensor(
        0.0025, device=lens.device, dtype=torch.float64, requires_grad=True
    )
    rays = [_spot(x), _spot(x + offset)]
    loss, mtf = lens.loss_mtf_from_rays(rays, freqs=[100.0], return_mtf=True)
    ratio = 100 * 0.55e-3 * lens.fnum
    limit = 2 / math.pi * (math.acos(ratio) - ratio * math.sqrt(1 - ratio**2))
    assert tuple(mtf.shape) == (1, 1, 2)
    assert mtf[0, 0, 0].item() == pytest.approx(limit / math.sqrt(2))
    assert mtf[0, 0, 1].item() == pytest.approx(limit)
    (gradient,) = torch.autograd.grad(loss, offset)
    assert gradient.isfinite() and gradient > 0


def test_clipping_does_not_remove_an_mtf_penalty(sample_singlet_lens):
    lens = sample_singlet_lens
    x = torch.zeros(2, 1, 5, device=lens.device)
    ray = _spot(x)
    before = lens.loss_mtf_from_rays([ray], freqs=[25])
    ray.is_valid[1] = 0
    after, mtf = lens.loss_mtf_from_rays([ray], freqs=[25], return_mtf=True)
    assert after > before and mtf[1].count_nonzero() == 0
    ray.is_valid.zero_()
    assert float(lens.loss_mtf_from_rays([ray], freqs=[25])) == pytest.approx(1.0)


@pytest.mark.parametrize("frequency", [[], [0], [-1], [float("inf")]])
def test_undefined_mtf_frequency_raises(sample_singlet_lens, frequency):
    ray = _spot(torch.zeros(5, device=sample_singlet_lens.device))
    with pytest.raises(ValueError, match="freq"):
        sample_singlet_lens.loss_mtf_from_rays([ray], freqs=frequency)


@pytest.mark.parametrize("model", ["wavefront", "mtf_pupil"])
def test_coherent_merit_focus_gradient(sample_singlet_lens, model):
    lens = sample_singlet_lens.astype(torch.float64)
    gap = lens.surfaces[-1].d_next
    gap.requires_grad_()

    def score():
        kwargs = dict(num_ring=1, num_arm=1, wvlns=[0.55])
        if model == "wavefront":
            return lens.loss_wavefront_rms(**kwargs, num_rays=192)
        loss, mtf = lens.loss_mtf_pupil(
            **kwargs, num_pupil=32, freqs=[10.0], return_mtf=True
        )
        assert mtf.shape == (1, 1, 1, 2) and (mtf >= 0).all() and (mtf <= 1).all()
        return loss

    loss = score()
    assert torch.isfinite(loss) and loss > 0
    (grad,) = torch.autograd.grad(loss, gap)
    with torch.no_grad():
        delta = 1e-5
        gap.add_(delta)
        plus = score()
        gap.sub_(2 * delta)
        minus = score()
        gap.add_(delta)
    assert grad.isfinite() and grad.abs() > 1e-6
    assert grad.item() == pytest.approx(
        ((plus - minus) / (2 * delta)).item(), rel=2e-3, abs=1e-5
    )


@pytest.mark.parametrize("model", ["mtf", "mtf_pupil", "wavefront"])
def test_adam_new_objectives_update_geometry(sample_singlet_lens, model):
    lens = sample_singlet_lens
    before = lens.d_sensor.item()
    history = lens.optimize(
        iterations=2,
        image_quality_loss=model,
        shape_control=False,
        num_ring=2,
        num_arm=1,
        spp=64,
        num_pupil=16,
        wvln_list=[0.55],
        lrs=[1e-4, 0.0, 0.0, 0.0],
        w_reg=0.0,
    )
    assert lens.d_sensor.item() != before
    assert all(math.isfinite(v["loss_total"]) for v in history.values())


def test_diffraction_merit_matches_clear_pupil_disk():
    from deeplens.geolens_pkg.objectives import _pupil_otf

    n = 96
    axis = (torch.arange(n, dtype=torch.float64) + 0.5) * 2 / n - 1
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack([xx.flatten(), yy.flatten()], -1)
    indices = torch.where(grid.square().sum(-1) <= 1)[0]
    unit = grid[indices]
    valid = torch.ones(1, len(unit), dtype=torch.bool)
    opd = torch.zeros_like(valid, dtype=torch.float64)
    # At half cutoff, two unit disks are separated by one radius.
    shifts = unit.new_tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.1, 0.0]]])
    mtf = _pupil_otf(unit, indices, n, opd, valid, unit[None], shifts).abs()
    half = 2 / 3 - math.sqrt(3) / (2 * math.pi)
    torch.testing.assert_close(
        mtf, mtf.new_tensor([[1.0, half, half, 0.0]]), rtol=0.0, atol=0.005
    )


def test_collimated_ftheta_optimization_reference(sample_singlet_lens):
    lens = sample_singlet_lens.astype(torch.float64)
    lens.set_projection("ftheta")
    lens.obj_depth = float("inf")
    ray = lens.sample_ring_arm_rays(3, 2, 32, pupil_sampling="uniform")
    ideal = lens._pinhole_reference(ray, lens.obj_depth)
    assert ideal[-1, 0, 0].item() == pytest.approx(lens.foclen * lens.rfov)
    assert torch.isfinite(lens.loss_mtf(2, 1, 64))
    assert torch.isfinite(lens.loss_wavefront_rms(2, 1, 64))


def test_nir_materials_stay_fixed_in_optimizer(sample_singlet_lens):
    lens = sample_singlet_lens
    lens.set_design_wavelengths([0.85])
    glass = lens.surfaces[0].mat2
    before = glass.dispersion
    lens.get_optimizer_params(optim_mat=True)
    assert glass.dispersion == before
    result = lens.optimize_lm(iterations=1, num_ring=2, spp=32, optim_mat=True)
    assert glass.dispersion == before
    assert result[1]["image_rows"] == 2 * 32 * 2


@pytest.mark.parametrize("model", ["wavefront", "mtf_pupil"])
def test_one_surviving_pupil_ray_is_not_perfect(sample_singlet_lens, model):
    lens = sample_singlet_lens
    lens.surfaces[-1].r = 0.3
    with pytest.raises(ValueError, match="measurable"):
        if model == "wavefront":
            lens.loss_wavefront_rms(num_ring=1, num_arm=1, num_rays=128, wvlns=[0.55])
        else:
            lens.loss_mtf_pupil(num_ring=1, num_arm=1, num_pupil=16, wvlns=[0.55])


def test_blocked_chief_cannot_be_replaced_by_surviving_rim(sample_singlet_lens):
    lens = sample_singlet_lens
    lens.rfov = 0.6
    lens.surfaces[-1].r = 0.5
    _, mtf = lens.loss_mtf_pupil(
        num_ring=2, num_arm=1, num_pupil=48, wvlns=[0.55], freqs=[1.0], return_mtf=True
    )
    assert mtf[0].min() > 0
    assert mtf[1].count_nonzero() == 0
