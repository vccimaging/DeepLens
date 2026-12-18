"""Check stored geometry and phase data across loading, export and pruning."""

import json
from pathlib import Path

import pytest
import torch

from deeplens import GeoLens
from deeplens.phase_surface import Binary2Phase


@pytest.mark.parametrize(
    ("field", "value", "diagnostic"),
    [
        ("r", float("inf"), "radius"),
        ("r", 0.0, "radius"),
        ("r", -1.0, "radius"),
        ("c", 1e50, "curvature"),
    ],
)
def test_invalid_geometry_identifies_the_surface(
    lenses_dir, tmp_path, field, value, diagnostic
):
    data = json.loads((Path(lenses_dir) / "singlet/example1.json").read_text())
    surface = data["surfaces"][1]
    surface["c"] = 1 / surface.pop("roc")
    surface[field] = value
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data))
    lens = GeoLens(
        filename=str(Path(lenses_dir) / "singlet/example1.json"), device="cpu"
    )
    before = lens.surfaces
    with pytest.raises(ValueError, match=rf"Surface 1 .*{diagnostic}"):
        lens.read_lens(str(path))
    assert lens.surfaces is before


def test_binary2_preserves_double_precision_on_load(tmp_path):
    coefficient = 1.00000000039
    path = tmp_path / "phase.json"
    surface = {
        "type": "Binary2Phase",
        "r": 2.0,
        "d_next": 1.0,
        "order2": coefficient,
        "order12": -coefficient,
    }
    path.write_text(json.dumps({"r_sensor": 2.0, "surfaces": [surface]}))
    lens = GeoLens(device="cpu", dtype=torch.float64)
    lens.read_lens_json(str(path))
    phase = lens.surfaces[0]
    assert phase.order2.item() == coefficient
    assert phase.order12.item() == -coefficient


@pytest.mark.parametrize("material, order", [("air", 1), ("n-bk7", -2)])
def test_binary2_zemax_order_and_medium(material, order):
    phase = Binary2Phase(r=2.0, d_next=1.0, order2=0.5, mat2=material)
    phase.diffraction_order = order
    records = [line.split() for line in phase.zmx_str(1, phase.d_next).splitlines()]
    assert ["PARM", "0", str(order)] in records
    glass = [row[1] for row in records if row[0] == "GLAS"]
    assert glass == ([] if material == "air" else ["N-BK7"])


def test_interrupted_prune_preserves_apertures(sample_singlet_lens):
    lens = sample_singlet_lens
    before = [s.r for s in lens.surfaces]
    lens.rfov = None
    with pytest.raises(AssertionError):
        lens.prune_surf()
    assert [s.r for s in lens.surfaces] == before


def test_partial_prune_restores_square_aperture(sample_singlet_lens, monkeypatch):
    lens = sample_singlet_lens
    lens.aper_idx = None
    front, rear = lens.surfaces
    front.is_square = True
    front.w = front.h = front.r * 2**0.5
    before = front.r, front.w, front.h, rear.r

    def interrupted_update(radius):
        front.w = front.h = 0.0
        raise RuntimeError("Sizing interrupted")

    monkeypatch.setattr(rear, "update_r", interrupted_update)
    with pytest.raises(RuntimeError, match="Sizing interrupted"):
        lens.prune_surf()
    assert (front.r, front.w, front.h, rear.r) == before
