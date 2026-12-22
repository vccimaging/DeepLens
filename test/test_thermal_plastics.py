"""Optical polymer identification, traceability and independent dispersion changes."""

import pytest
import torch

from addons.deeplens_thermal import (
    Assembly,
    ThermalMaterialData,
    ThermalModel,
    get_thermal_material,
)
from addons.deeplens_tolerance.manufacturing import ManufacturingPlan
from deeplens import GeoLens, Material


@pytest.mark.parametrize(
    "name, cte, catalog",
    [
        ("coc", 60, "MISC"),
        ("polycarb", 67, "MISC"),
        ("polystyr", 90, "MISC"),
        ("okp4", 72, "PLASTIC2022"),
        ("EP8000", 69, "PLASTIC2022"),
    ],
)
def test_thermal_coefficients_follow_the_dispersion_material(name, cte, catalog):
    record = get_thermal_material(name)
    assert record == get_thermal_material(Material(name))
    assert record.cte_ppm_k == cte
    assert record.td[-1] == 20 and record.td[0] < 0
    assert record.source.startswith(catalog)


@pytest.mark.parametrize("name", ["ep7500", "ep3500", "okp4ht", "e48r", "1.51/64"])
def test_incomplete_or_wrong_reference_rejected(name):
    with pytest.raises(ValueError, match="AGF"):
        get_thermal_material(name)


def test_pmma_estimate_and_grade_override_preserve_manufactured_index():
    lens = GeoLens(
        "datasets/lenses/singlet/example1.json", device="cpu", dtype=torch.float64
    )
    lens.surfaces[0].mat2 = Material("pmma")
    plan = ManufacturingPlan(lens)
    trial = plan.apply(
        [{"index": 0.0002, "abbe": 0.12}.get(name, 0.0) for _, name, _ in plan.terms]
    )
    waves = torch.tensor([0.4861, 0.5876, 0.6563], dtype=lens.dtype)
    baseline = trial.surfaces[0].mat2.ior(waves)
    assert get_thermal_material("PMMA").uncertainty_note
    with pytest.warns(UserWarning, match="Generic PMMA"):
        hot = ThermalModel().apply(trial, 40)
    torch.testing.assert_close(
        hot.surfaces[0].mat2.ior(waves), baseline - 0.00012 * 20, atol=1e-12, rtol=0
    )
    assert hot.surfaces[0].r == pytest.approx(5 * (1 + 70e-6 * 20))
    overrides = {"PMMA": ThermalMaterialData(61, dn_dt=-9e-5, source="test grade")}
    model = ThermalModel(Assembly(material_overrides=overrides))
    overrides.clear()
    case = model.apply(trial, 40)
    torch.testing.assert_close(
        case.surfaces[0].mat2.ior(waves), baseline - 9e-5 * 20, atol=1e-12, rtol=0
    )
    assert case.surfaces[0].r == pytest.approx(5 * (1 + 61e-6 * 20))
    assert case.surfaces[0].mat2.thermal_data.source == "test grade"
    torch.testing.assert_close(trial.surfaces[0].mat2.ior(waves), baseline)


def test_phone_sweep_is_finite_and_independent():
    lens = GeoLens(
        "datasets/lenses/cellphone/cellphone68deg.json",
        device="cpu",
        dtype=torch.float64,
    )
    with pytest.warns(UserWarning, match="Generic PMMA"):
        rows = ThermalModel().sweep_mtf(
            lens, [0, 20, 50], relative_fov=[0.0, 0.7], freq_lpmm=50, spp=256
        )
    assert all(row.all_valid for row in rows)
    assert rows[0].tan[0, 0] != rows[2].tan[0, 0]
    assert all(row.fov_deg[1] == rows[0].fov_deg[1] for row in rows)
    assert lens.surfaces[1].mat2.name == "pmma"


def test_invalid_user_data():
    with pytest.raises(ValueError):
        ThermalMaterialData(20, td=(0,) * 7)
    with pytest.raises(ValueError):
        ThermalMaterialData(float("nan"), dn_dt=-1e-4)
    with pytest.raises(ValueError):
        ThermalMaterialData(65, dn_dt=1e-4, td=(1e-5, 0, 0, 0, 0, 0, 20))
    with pytest.raises(ValueError):
        ThermalMaterialData(65, dn_dt=float("inf"))
