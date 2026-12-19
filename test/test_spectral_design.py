"""Check spectral design selection, exchange and band-limited material behavior."""

import json
import math
import random
from pathlib import Path

import pytest
import torch

from deeplens import GeoLens, Material
from deeplens.geolens_pkg import create_lens


@pytest.mark.parametrize(
    "band", [(0.85,), (0.75, 0.84, 0.95, 1.1), (0.26, 0.248, 0.23), (0.213,)]
)
def test_starter_uses_only_in_band_glass(band, device_auto, tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        state = random.getstate()
        random.seed(47)
        try:
            lens = create_lens(
                fov=48.0,
                fnum=3.0,
                bfl=4.0,
                foclen=20.0,
                design_wavelengths=band,
                projection="ftheta",
                save_dir=None,
                pupil_sampling="uniform",
                device=device_auto,
            )
        finally:
            random.setstate(state)
    assert lens.r_sensor == pytest.approx(20.0 * math.radians(24), abs=0.005)
    assert lens.design_wavelengths == band
    assert lens.primary_wvln == band[len(band) // 2]
    media = [s.mat2 for s in lens.surfaces if s.mat2.name != "air"]
    assert len(media) > 0
    for glass in media:
        assert all(glass.covers_wavelength(w) for w in band)
        assert torch.isfinite(glass.ior(torch.tensor(band, device=device_auto))).all()
    for w in band:
        rays = lens.sample_from_fov(fov_x=0.0, fov_y=0.0, wvln=w, num_rays=64)
        assert lens.trace2sensor(rays).is_valid.any()
    lens.get_optimizer_params(optim_mat=True)
    assert all(glass.dispersion != "optimizable" for glass in media)
    path = tmp_path / "design.json"
    lens.write_lens_json(path)
    reread = GeoLens(str(path), device=device_auto)
    assert reread.design_wavelengths == band
    assert reread.primary_wvln == lens.primary_wvln
    assert reread.projection == "ftheta"


@pytest.mark.parametrize("suffix", ["zmx", "seq", "json"])
def test_nir_exchange_with_finite_conjugate(tmp_path, lenses_dir, suffix):
    lens = GeoLens(
        str(Path(lenses_dir) / "singlet/example1.json"),
        device="cpu",
        design_wavelengths=[0.94, 0.85, 0.8105, 0.78],
    )
    lens.obj_depth = -250.0
    path = tmp_path / f"nir.{suffix}"
    getattr(lens, f"write_lens_{suffix}")(str(path))
    reread = GeoLens(str(path), device="cpu", extended_formats=True)
    assert reread.primary_wvln == pytest.approx(lens.primary_wvln)
    assert sorted(reread.design_wavelengths) == pytest.approx(
        sorted(lens.design_wavelengths)
    )
    assert reread.obj_depth == pytest.approx(-250.0)
    assert reread.foclen == pytest.approx(lens.foclen, rel=1.0e-5)


def test_unsupported_band_preserves_existing_lens(sample_singlet_lens):
    lens = sample_singlet_lens
    before = (lens.design_wavelengths, lens.primary_wvln, lens.foclen)
    with pytest.raises(ValueError, match="cover"):
        lens.set_design_wavelengths([0.25])
    assert before == (lens.design_wavelengths, lens.primary_wvln, lens.foclen)
    with pytest.raises(ValueError):
        create_lens(
            foclen=20.0,
            fnum=4.0,
            fov=20.0,
            bfl=2.0,
            design_wavelengths=[0.15],
            save_dir=None,
        )


def test_material_domain_endpoint_is_representable():
    glass = Material("f_silica")
    assert glass.covers_wavelength(0.21)
    assert glass.ior(torch.tensor(0.21, dtype=torch.float32)).isfinite()
    with pytest.raises(ValueError):
        glass.ior(0.2099)


def test_new_prescription_replaces_prior_band_and_projection(
    sample_singlet_lens, tmp_path
):
    first = tmp_path / "infrared.json"
    second = tmp_path / "visible.json"
    lens = sample_singlet_lens
    lens.set_design_wavelengths([0.85, 0.94])
    lens.set_projection("ftheta")
    lens.write_lens_json(first)
    lens.set_design_wavelengths([0.46, 0.52, 0.64])
    lens.set_projection("rectilinear")
    lens.write_lens_json(second)
    restored = GeoLens(str(first), device="cpu")
    restored.read_lens(str(second))
    assert restored.design_wavelengths == (0.46, 0.52, 0.64)
    assert restored.primary_wvln == 0.52
    assert restored.projection == "rectilinear"
    assert restored.foclen == pytest.approx(lens.foclen)

    explicit = GeoLens(
        str(first), design_wavelengths=[0.72], projection="rectilinear", device="cpu"
    )
    assert explicit.design_wavelengths == (0.72,)
    assert explicit.primary_wvln == 0.72
    assert explicit.projection == "rectilinear"


@pytest.mark.parametrize("suffix", ["seq", "zmx"])
def test_primary_outside_design_band_requires_json(
    sample_singlet_lens, tmp_path, suffix
):
    lens = sample_singlet_lens
    lens.set_design_wavelengths([0.85], primary_wvln=0.94)
    native = tmp_path / "model.json"
    lens.write_lens_json(native)
    loaded = GeoLens(str(native), device="cpu")
    assert loaded.design_wavelengths == (0.85,)
    assert loaded.primary_wvln == 0.94
    target = tmp_path / f"model.{suffix}"
    target.write_text("keep")
    with pytest.raises(ValueError, match="primary wavelength"):
        getattr(lens, f"write_lens_{suffix}")(target)
    assert target.read_text() == "keep"


def test_first_load_honors_an_empty_lens_explicit_band(sample_singlet_lens, tmp_path):
    filename = tmp_path / "visible.json"
    sample_singlet_lens.set_design_wavelengths([0.58]).write_lens_json(filename)
    band = (0.80, 0.85, 0.90, 0.94)
    lens = GeoLens(device="cpu", design_wavelengths=band)
    lens.read_lens(str(filename))
    assert lens.design_wavelengths == band
    lens.read_lens(str(filename))
    assert lens.design_wavelengths == (0.58,)


@pytest.mark.parametrize("suffix", ["seq", "zmx"])
def test_extended_import_checks_all_wavelengths(sample_singlet_lens, tmp_path, suffix):
    lens = sample_singlet_lens
    lens.set_design_wavelengths([0.85, 0.94])
    path = tmp_path / f"out_of_band.{suffix}"
    getattr(lens, f"write_lens_{suffix}")(path)
    before, after = (
        ("0.85 0.94", "0.25 0.94") if suffix == "zmx" else ("850 940", "250 940")
    )
    assert before in path.read_text()
    path.write_text(path.read_text().replace(before, after))
    with pytest.raises(ValueError, match="cover"):
        GeoLens(str(path), device="cpu", extended_formats=True)


def test_rendering_channels_round_trip_with_design_band(sample_singlet_lens, tmp_path):
    """Independent RGB channels override band defaults only when present."""
    lens = sample_singlet_lens
    band = (0.45, 0.55, 0.65)
    lens.set_design_wavelengths(band)
    lens.wvln_rgb = [0.61, 0.54, 0.47]
    path = tmp_path / "custom_rgb.json"
    lens.write_lens_json(path)
    restored = GeoLens(str(path), device="cpu")
    assert restored.design_wavelengths == band
    assert restored.primary_wvln == 0.55
    assert restored.wvln_rgb == lens.wvln_rgb

    data = json.loads(path.read_text())
    del data["wvln_rgb"]
    path.write_text(json.dumps(data))
    restored.read_lens(str(path))
    assert restored.wvln_rgb == [0.65, 0.55, 0.45]


@pytest.mark.parametrize(
    "channels, message",
    [([0.61, 0.54, 0.25], "cover"), ([[0.61, 0.54, 0.47]], "wvln_rgb")],
)
def test_invalid_rendering_channel_preserves_prior_lens(
    sample_singlet_lens, tmp_path, channels, message
):
    lens = sample_singlet_lens.set_design_wavelengths([0.55])
    path = tmp_path / "invalid_rgb.json"
    lens.write_lens_json(path)
    data = json.loads(path.read_text())
    data["wvln_rgb"] = channels
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        lens.read_lens(str(path))
    assert lens.wvln_rgb == [0.55] * 3
