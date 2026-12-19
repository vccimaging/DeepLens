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


@pytest.fixture
def unit_magnification_lens(device_auto):
    """20 mm thin lens, f/2, object and image both 40 mm from the lens."""
    from deeplens import GeoLens
    from deeplens.geometric_surface import Aperture, ThinLens

    lens = GeoLens(device=device_auto, dtype=torch.float64, pupil_sampling="uniform")
    lens.surfaces = [Aperture(r=5, d_next=0), ThinLens(r=6, d_next=40, f=20)]
    lens.to(device_auto).astype(torch.float64)
    lens.aper_idx = 0
    lens.set_sensor((5.0, 5.0), (5000, 5000))
    lens.calc_foclen()
    lens.calc_pupil()
    lens.rfov = np.deg2rad(20)
    return lens


def test_finite_mtf_uses_image_cone(unit_magnification_lens):
    lens = unit_magnification_lens
    options = dict(
        relative_fov_list=[0, 1],
        wvln_list=[0.55],
        depth=-40.0,
        freq=[0.0, 300.0, 500.0],
        spp=256,
    )
    # For the 5 mm radius stop the on-axis sine is 5 / hypot(40, 5).
    working = np.hypot(40, 5) / 10
    expected = diffraction_mtf(options["freq"], 0.55, working)
    data = lens.mtf_polychromatic(**options)
    np.testing.assert_allclose(data["diff_limit"], expected, atol=1e-7)
    np.testing.assert_allclose(data["tan"][0], expected, atol=1e-7)
    np.testing.assert_allclose(data["sag"][0], expected, atol=1e-7)
    assert data["field_diff_limit"].shape == (2, 3)
    assert 0 < data["field_diff_limit"][1, 1] < expected[1]
    np.testing.assert_allclose(data["tan"], data["field_diff_limit"], atol=1e-7)
    assert lens.fnum == pytest.approx(2)
    diffraction = lens.mtf_polychromatic(**options, method="diffraction")
    np.testing.assert_allclose(diffraction["diff_limit"], expected, atol=1e-7)
    edge = lens.mtf_polychromatic(
        relative_fov_list=[1.0],
        depth=-40,
        wvln_list=[0.55, 0.61],
        weights=[1, 0],
        freq=options["freq"],
        spp=64,
    )
    np.testing.assert_allclose(edge["diff_limit"], expected, atol=1e-7)
    np.testing.assert_allclose(
        edge["field_diff_limit"][0], data["field_diff_limit"][1], atol=1e-7
    )
    assert np.isnan(edge["pupil_fraction"][1, 0])


def test_finite_mtf_loss_matches_analysis(unit_magnification_lens):
    lens = unit_magnification_lens
    waves = [0.50, 0.60]
    frequencies = [250.0, 550.0]
    _, mtf = lens.loss_mtf(
        num_ring=2,
        num_arm=3,
        spp=64,
        wvlns=waves,
        freqs=frequencies,
        depth=-40.0,
        return_mtf=True,
    )
    assert mtf.shape == (2, 3, 2, 2)
    assert mtf[..., 1, :].count_nonzero() == 0
    data = lens.mtf_polychromatic(
        relative_fov_list=[0, 1],
        depth=-40.0,
        wvln_list=waves,
        freq=frequencies,
        spp=64,
    )
    np.testing.assert_allclose(mtf[:, 0, :, 0].detach().cpu(), data["tan"], atol=1e-7)
    np.testing.assert_allclose(mtf[:, 2, :, 1].detach().cpu(), data["sag"], atol=1e-7)


@pytest.mark.parametrize("square", [True, False])
def test_nominal_diffraction_cap_when_working_cone_unsupported(
    unit_magnification_lens, square
):
    from deeplens.geometric_surface import Aperture

    lens = unit_magnification_lens
    if square:
        lens.surfaces[0] = Aperture(
            r=5, d_next=0, is_square=True, device=lens.device
        ).astype(lens.dtype)

    data = lens.mtf_polychromatic(
        relative_fov_list=[0, 0.5],
        depth=-40 if square else np.inf,
        wvln_list=[0.55],
        freq=[0.0, 300.0],
        spp=32,
    )
    np.testing.assert_allclose(
        data["diff_limit"], diffraction_mtf([0.0, 300.0], 0.55, 2.0)
    )
    assert data["diff_limit_model"] == "nominal"


@pytest.mark.parametrize("direction", [-1.0, 1.0])
def test_coherent_thin_lens_has_one_opl_per_ray(unit_magnification_lens, direction):
    from deeplens import Ray

    lens = unit_magnification_lens
    x = torch.tensor([[0.0, 1.0, 2.0]], dtype=lens.dtype, device=lens.device)
    xyz = torch.stack((x, x * 0, x * 0), dim=-1)
    ray = Ray(xyz, [0.0, 0.0, direction], 0.55, is_coherent=True, device=lens.device)
    ray.is_valid[..., 2] = 0
    lens.surfaces[1].refract(ray)
    assert ray.opl.shape == (1, 3, 1)
    assert ray.opl[0, 0, 0] == 0 and ray.opl[0, 2, 0] == 0
    assert ray.opl[0, 1, 0].item() == pytest.approx(-np.hypot(20.0, 1.0) / 800.0)


def test_missing_working_cone_does_not_revert_to_nominal(device_auto):
    from deeplens import GeoLens
    from deeplens.geometric_surface import Aperture, Plane, Spheric

    lens = GeoLens(device=device_auto, dtype=torch.float64)
    lens.surfaces = [
        Aperture(r=7, d_next=1),
        Plane(r=8, d_next=100, mat2="1.5/1e38"),
        Spheric(r=7.5, c=-0.1, d_next=20, mat2="air"),
    ]
    lens.to(device_auto).astype(torch.float64)
    lens.aper_idx = 0
    lens.set_sensor((5.0, 5.0), (2000, 2000))
    lens.calc_foclen()
    lens.calc_pupil()
    lens.rfov = np.deg2rad(70)
    data = lens.mtf_polychromatic(
        relative_fov_list=[0.0, 1.0],
        depth=-20000.0,
        freq=[0.0, 10.0],
        wvln_list=[0.55],
        spp=64,
    )
    assert data["diff_limit_model"] == "working"
    assert data["pupil_fraction"].tolist() == [[0.5, 0.0]]
    assert np.isfinite(data["field_diff_limit"][0]).all()
    assert np.isnan(data["field_diff_limit"][1]).all()
    assert np.isnan(data["tan"][1]).all()
    with pytest.raises(ValueError, match="diffraction cone"):
        lens.loss_mtf(num_ring=2, spp=64, wvlns=[0.55], depth=-20000.0, freqs=[10.0])


def test_lm_respects_finite_diffraction_cutoff(unit_magnification_lens):
    lens = unit_magnification_lens
    lens.obj_depth = -40.0
    with pytest.raises(ValueError, match="cutoff"):
        lens.optimize_lm(
            iterations=1,
            image_quality_loss="mtf",
            mtf_freqs=[500.0],
            wvln_list=[0.55],
            num_ring=2,
            spp=32,
            w_reg=0,
        )
