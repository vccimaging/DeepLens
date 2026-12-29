"""Field locations, orientations and spectral completeness of thermal MTF."""

import math

import numpy as np
import pytest
import torch

from addons.deeplens_thermal import Assembly, ThermalModel
from deeplens import GeoLens


@pytest.fixture
def lens():
    return GeoLens(
        "datasets/lenses/singlet/example1.json", device="cpu", dtype=torch.float64
    )


def test_absolute_fields_fixed_across_focus_and_temperature(lens):
    original = float(lens.d_sensor)
    rng = torch.get_rng_state()
    model = ThermalModel(Assembly(mount_cte_ppm_k=140))
    fields = [0.0, 0.65, 1.0]
    freq = [0.0, 15.0, 45.0]
    ref, hot = model.sweep_mtf(
        lens, [20, 65], relative_fov=fields, freq_lpmm=freq, spp=512
    )
    assert torch.equal(rng, torch.get_rng_state())
    assert float(lens.d_sensor) == original
    assert ref.all_valid and hot.all_valid
    np.testing.assert_array_equal(ref.image_height_mm, hot.image_height_mm)
    assert np.all(np.diff(ref.image_height_mm) > 0)
    assert hot.actual_height_mm[-1] != ref.actual_height_mm[-1]
    # The grid's angles come from a uniformly sampled copy, not from the
    # randomly sampled rfov of this load.
    reference = lens.clone()
    reference.pupil_sampling = "uniform"
    reference.refresh_optics()
    np.testing.assert_allclose(
        hot.fov_deg, np.array(fields) * math.degrees(reference.rfov)
    )
    for row in [ref, hot]:
        assert row.tan.shape == row.sag.shape == (3, 3)
        np.testing.assert_allclose(row.tan[:, 0], 1.0)
        case = model.apply(lens, row.temperature_c)
        expected = case.mtf_polychromatic(
            relative_fov_list=row.fov_deg / math.degrees(case.rfov),
            depth=math.inf,
            freq=freq,
            spp=512,
            pupil_sampling="uniform",
        )
        np.testing.assert_allclose(row.tan, expected["tan"])
        np.testing.assert_allclose(row.sag, expected["sag"])
        assert row.active_wavelength_count == 3
    assert not np.allclose(hot.tan, ref.tan)


def test_refocus_replay_and_order(lens):
    model = ThermalModel()
    options = dict(
        relative_fov=[0.2, 0.9],
        freq_lpmm=25,
        weights=[0.0, 1.0, 0.0],
        spp=256,
        refocus=True,
    )
    rows = model.sweep_mtf(lens, [45, -10, 45], **options)
    np.testing.assert_array_equal(rows[0].tan, rows[2].tan)
    assert rows[0].active_wavelength_count == 1
    assert rows[0].adjustment_mm == pytest.approx(
        model.sweep(lens, [45], refocus=True)[0].adjustment_mm
    )
    hot = model.apply(lens, 45)
    hot.d_sensor += rows[0].adjustment_mm
    hot.refresh_optics()
    expected = hot.mtf_polychromatic(
        relative_fov_list=rows[0].fov_deg / math.degrees(hot.rfov),
        depth=math.inf,
        weights=options["weights"],
        freq=[25],
        spp=256,
    )
    np.testing.assert_allclose(rows[0].sag, expected["sag"])


def test_incomplete_color_or_fit_marks_both_orientations_invalid(lens, monkeypatch):
    original = GeoLens.mtf_polychromatic

    def partial(case, **kwargs):
        data = original(case, **kwargs)
        data["field_wavelengths_fitted"][1] -= 1
        data["field_fit_ok"][2] = False
        return data

    monkeypatch.setattr(GeoLens, "mtf_polychromatic", partial)
    row = ThermalModel().sweep_mtf(lens, [20], freq_lpmm=[10, 20], spp=128)[0]
    np.testing.assert_array_equal(row.field_valid, [True, False, False, True, True])
    assert not row.all_valid
    assert np.isnan(row.tan[1:3]).all() and np.isnan(row.sag[1:3]).all()


@pytest.mark.parametrize(
    "args",
    [
        {"relative_fov": [-1]},
        {"relative_fov": [1.1]},
        {"freq_lpmm": [-2]},
        {"freq_lpmm": []},
        {"weights": [0, 0, 0]},
        {"spp": False},
        {"refocus": "no"},
    ],
)
def test_bad_grid(lens, args):
    with pytest.raises((TypeError, ValueError)):
        ThermalModel().sweep_mtf(lens, [20], **({"freq_lpmm": [10]} | args))


@pytest.mark.parametrize("temp", [20, 45])
def test_custom_active_wavelengths_follow_the_same_thermal_limits(lens, temp):
    from addons.deeplens_thermal import run_thermal_monte_carlo

    options = dict(
        temperatures_c=[temp], freq_lpmm=10, wavelengths_um=[0.55, 1.10], spp=128
    )
    with pytest.raises(ValueError, match="wavelength"):
        ThermalModel().sweep_mtf(lens, **options)
    with pytest.raises(ValueError, match="wavelength"):
        run_thermal_monte_carlo(lens, [], min_mtf=0.1, trials=1, seed=42, **options)
    row = ThermalModel().sweep_mtf(lens, weights=[1, 0], **options)[0]
    assert row.active_wavelength_count == 1 and row.all_valid
    lens.surfaces[0].mat2.wvln_range = (0.45, 0.7)
    options["wavelengths_um"] = [0.8]
    with pytest.raises(ValueError, match="cover"):
        ThermalModel().sweep_mtf(lens, **options)
