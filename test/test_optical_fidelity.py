"""Regression tests for prescription fidelity (salvaged from cbd47b8)."""

import json

import pytest
import torch

from deeplens import GeoLens
from deeplens.geometric_surface import Aspheric, QTypeFreeform, Spheric

C = 0.05458915783827469  # 1/c is not exactly representable, so 1/(1/c) != c


@pytest.mark.parametrize("kind", [Spheric, Aspheric, QTypeFreeform])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_curvature_roundtrip_and_manual_radius_edit(kind, dtype):
    """JSON keeps the exact curvature; an edited `roc` still takes effect."""
    kwargs = dict(
        r=2.0, d_next=torch.tensor(1.234567890123, dtype=dtype), c=C, mat2="air"
    )
    if kind is Aspheric:
        kwargs.update(k=-0.123456789012, ai=[1.23456789012e-8], ai2=2.34567890123e-6)
    if kind is QTypeFreeform:
        kwargs.update(k=-0.5, qm=[1e-4])
    surface = kind(**kwargs)
    data = json.loads(json.dumps(surface.surf_dict()))
    data["d_next"] = torch.tensor(data["d_next"], dtype=dtype)
    restored = kind.init_from_dict(data)
    assert torch.equal(restored.c, surface.c)
    if kind is Aspheric:
        assert torch.equal(restored.k, surface.k)
        assert torch.equal(restored.ai4, surface.ai4)
        assert torch.equal(restored.ai2, surface.ai2)
    data["roc"] = 50.0
    assert kind.init_from_dict(data).c.item() == torch.tensor(0.02, dtype=dtype).item()
    for roc in (0.0, float("inf")):
        data["roc"] = roc
        assert kind.init_from_dict(data).c.item() == 0.0
    del data["roc"]
    assert torch.equal(kind.init_from_dict(data).c, surface.c)


def extended_zmx(count=10, norm=2.5):
    """Use synthetic coefficients, including a nonzero term beyond a16."""
    coeffs = [(-1) ** i * 1e-3 / (10**i) for i in range(10)]
    terms = "\n".join(f"XDAT {i + 3} {a}" for i, a in enumerate(coeffs))
    return (
        f"""UNIT MM
ENPD 1.0
YFLN 0 5 10
SURF 0
TYPE STANDARD
DISZ INFINITY
SURF 1
TYPE XASPHERE
CURV 0.02
CONI -0.75
DIAM 2
DISZ 1
GLAS N-BK7 0 0 1.5168 64.17
XDAT 1 {count}
XDAT 2 {norm}
{terms}
SURF 2
TYPE STANDARD
CURV -0.02
DIAM 2
DISZ 40
SURF 3
TYPE STANDARD
DIAM 3
""",
        coeffs,
    )


def test_extended_asphere_sag_and_export_roundtrip(tmp_path):
    text, coeffs = extended_zmx()
    path = tmp_path / "extended.zmx"
    path.write_text(text)
    lens = GeoLens(device="cpu", dtype=torch.float64)
    lens.read_lens_zmx(path)
    surface = lens.surfaces[0]
    physical = [a / 2.5 ** (2 * i + 2) for i, a in enumerate(coeffs)]
    assert surface.ai_degree == 9
    assert surface.ai2.item() == physical[0]
    assert surface.ai.tolist() == physical[1:]
    r = torch.tensor([0.1, 0.5, 1.5], dtype=torch.float64)
    expected = 0.02 * r * r / (1 + torch.sqrt(1 - 0.25 * 0.02**2 * r * r))
    expected += sum(a * (r / 2.5) ** (2 * i + 2) for i, a in enumerate(coeffs))
    torch.testing.assert_close(surface._sag(r, r * 0), expected, rtol=1e-14, atol=1e-16)
    exported = tmp_path / "written.zmx"
    lens.write_lens_zmx(exported)
    assert "TYPE XASPHERE" in exported.read_text()
    restored = GeoLens(device="cpu", dtype=torch.float64)
    restored.read_lens_zmx(exported)
    assert torch.equal(restored.surfaces[0].ai, surface.ai)
    assert torch.equal(restored.surfaces[0].ai2, surface.ai2)
    # Exact curvature and high-order terms also survive native JSON.
    lens.post_computation()
    native = tmp_path / "lens.json"
    lens.write_lens_json(native)
    restored = GeoLens(str(native), device="cpu", dtype=torch.float64)
    for original, actual in zip(lens.surfaces, restored.surfaces, strict=True):
        assert torch.equal(original.c, actual.c)
        assert torch.equal(original.d_next, actual.d_next)


@pytest.mark.parametrize(
    "count,norm", [(-1, 1), (1.5, 1), (10, 0), (10, -1), (10, "nan")]
)
def test_extended_asphere_rejects_invalid_normalization(tmp_path, count, norm):
    path = tmp_path / "bad.zmx"
    path.write_text(extended_zmx(count, norm)[0])
    with pytest.raises(ValueError, match="XASPHERE"):
        GeoLens(device="cpu").read_lens_zmx(path)
