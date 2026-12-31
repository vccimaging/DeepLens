"""Geometric and power reference cases for two-reflection ghosts."""

import math

import pytest
import torch

from addons.deeplens_flare import flare_image, ghost_paths, sensor_power, trace_path
from deeplens import GeoLens, Ray
from deeplens.geometric_surface import Aperture, Mirror, Plane


def _system(*surfaces):
    lens = GeoLens(device="cpu", dtype=torch.float64)
    lens.surfaces = list(surfaces)
    lens.astype(torch.float64)
    lens.set_sensor((8.0, 4.0), (16, 8))
    return lens


def _plate():
    return _system(Plane(5, 3, "n-bk7"), Plane(5, 2, "air"))


def _source(x=0.0, angle=0.0):
    origin = torch.tensor([[x, 0.0, -1.0]], dtype=torch.float64)
    return Ray(origin, [[math.tan(angle), 0.0, 1.0]], 0.55, is_coherent=True)


@pytest.mark.parametrize("angle", [0.0, math.radians(10)])
def test_plate_ghost_path_and_power(angle):
    lens = _plate()
    source = _source(angle=angle)
    source.en.fill_(2.5)
    before = source.clone()
    weights = (0.1, 0.2)
    direct = trace_path(lens, source, reflectance=weights)
    nominal = lens.trace2sensor(source.clone())
    ghost = trace_path(lens, source, reflectance=weights, reflections=(1, 0))
    for name in ("o", "d", "opl", "is_valid", "stop_dist"):
        torch.testing.assert_close(getattr(direct, name), getattr(nominal, name))
    for name in ("o", "d", "en", "opl", "is_valid"):
        torch.testing.assert_close(getattr(source, name), getattr(before, name))
    assert float(lens.d_sensor) == 5
    assert ghost.is_valid.item() == 1
    n = float(lens.surfaces[0].mat2.ior(source.wvln))
    internal = math.asin(math.sin(angle) / n)
    assert (ghost.opl - direct.opl).item() == pytest.approx(6 * n / math.cos(internal))
    assert (ghost.o - direct.o)[0, 0].item() == pytest.approx(6 * math.tan(internal))
    torch.testing.assert_close(ghost.d, nominal.d)
    assert direct.en.item() == pytest.approx(2.5 * 0.9 * 0.8)
    assert ghost.en.item() == pytest.approx(direct.en.item() * 0.1 * 0.2)


def test_ghost_traverses_intervening_media_three_times():
    lens = _system(Plane(5, 3, "n-bk7"), Plane(5, 2, "air"), Plane(5, 1, "n-bk7"))
    source = _source()
    assert set(ghost_paths(lens)) == {(1, 0), (2, 0), (2, 1)}
    ghost = trace_path(lens, source, reflectance=(0.1, 0.2, 0.3), reflections=(2, 0))
    n = float(lens.surfaces[0].mat2.ior(source.wvln))
    assert ghost.opl.item() == pytest.approx(1 + 3 * (3 * n + 2) + n)
    assert ghost.en.item() == pytest.approx(0.9 * 0.8**3 * 0.7 * 0.1 * 0.3)


def test_clip_on_return_to_aperture():
    lens = _system(Plane(5, 1, "air"), Aperture(0.3, 1), Plane(5, 1, "air"))
    source = _source(angle=math.atan(0.1))
    assert list(ghost_paths(lens)) == [(2, 0)]
    direct, ghost = flare_image(lens, source, reflectance=(0.1, 0, 0.1))
    assert direct.sum().item() == pytest.approx(0.81)
    assert ghost.sum().item() == 0


def test_fixed_sensor_preserves_flux_and_clips_outside_hits():
    lens = _plate()
    direct, ghost = flare_image(lens, _source(1.1), reflectance=(0.1, 0.2))
    assert direct.shape == (8, 16)
    assert direct[3, 10].item() == pytest.approx(0.72)
    assert ghost[3, 10].item() == pytest.approx(0.72 * 0.1 * 0.2)
    assert sensor_power(lens, _source(4.1)).sum().item() == 0
    _, dark = flare_image(lens, _source(), reflectance=(0, 0))
    assert dark.sum().item() == 0


@pytest.mark.parametrize("weights", [(0,), (0, -0.1), (0, 1.1), (float("nan"), 0)])
def test_reject_invalid_coatings(weights):
    with pytest.raises(ValueError):
        trace_path(_plate(), _source(), reflectance=weights)


def test_reject_unphysical_reflections_and_surfaces():
    lens = _plate()
    with pytest.raises(ValueError):
        trace_path(lens, _source(), reflectance=(0, 0), reflections=(0, 1))
    with pytest.raises(NotImplementedError):
        trace_path(_system(Mirror(5, 1)), _source(), reflectance=(1,))


def test_wrong_side_reflection_cannot_reach_sensor():
    lens = _system(
        Plane(5, 3, "air"),
        Plane(5, 2, "air", vec_local=[math.sqrt(3), 0.0, 1.0]),
    )
    ghost = trace_path(lens, _source(), reflectance=(0.1, 0.2), reflections=(1, 0))
    assert not ghost.is_valid.item()
    assert ghost.en.item() == 0


def test_multiple_paths_add_absolute_power():
    lens = _system(Plane(5, 3, "n-bk7"), Plane(5, 2, "air"), Plane(5, 1, "n-bk7"))
    direct, ghosts = flare_image(lens, _source(), reflectance=[0.1, 0.2, 0.3])
    assert ghosts.sum().item() == pytest.approx(
        direct.sum().item() * (0.2 * 0.1 + 0.3 * 0.1 * 0.8**2 + 0.3 * 0.2)
    )


def test_reject_invalid_source_power():
    source = _source()
    source.en.fill_(-0.1)
    with pytest.raises(ValueError, match="power"):
        trace_path(_plate(), source, reflectance=(0.1, 0.2))


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, 1e30])
def test_sensor_ignores_nonfinite_or_extreme_hits(value):
    ray = _source(value)
    assert sensor_power(_plate(), ray).sum().item() == 0
    ray.o[0, :2] = ray.o.new_tensor([0.0, value])
    assert sensor_power(_plate(), ray).sum().item() == 0
