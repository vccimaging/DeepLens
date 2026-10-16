"""Regression tests for prescription fidelity (salvaged from cbd47b8)."""

import json

import pytest
import torch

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
