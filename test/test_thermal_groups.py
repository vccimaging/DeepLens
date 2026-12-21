"""Mechanical barrel seats and independent sensor flange expansion."""

import math

import pytest
import torch

from addons.deeplens_thermal import Assembly, BarrelGroup, SensorMount, ThermalModel
from deeplens import GeoLens
from deeplens.geometric_surface import Spheric


@pytest.fixture
def train():
    lens = GeoLens(
        "datasets/lenses/singlet/example1.json", device="cpu", dtype=torch.float64
    )
    lens.surfaces = []
    for glass, thickness, air in [
        ("n-bk7", 3, 2),
        ("f2", 4, 5),
        ("n-bk7", 3, 2),
        ("f2", 4, 20),
    ]:
        lens.surfaces.extend(
            [
                Spheric(
                    r=3, c=0.01, d_next=lens.d_sensor.new_tensor(thickness), mat2=glass
                ),
                Spheric(r=3, c=-0.01, d_next=lens.d_sensor.new_tensor(air), mat2="air"),
            ]
        )
    lens.refresh_optics()
    return lens


def test_two_barrels_and_sensor_anchor(train):
    assembly = Assembly.from_groups(
        [BarrelGroup(0, 3, 23, "front_datum"), BarrelGroup(4, 7, 11, "rear_datum")],
        sensor_mount=SensorMount(16, anchor_surface=3),
        spacer_cte_ppm_k=8,
    )
    for t in [-30, 20, 70]:
        hot = ThermalModel(assembly).apply(train, t)
        delta = (t - 20) * 1e-6
        assert float(hot.surf_d(2) - hot.surf_d(0)) == pytest.approx(
            5 * (1 + 23 * delta), abs=1e-11
        )
        assert float(hot.surf_d(7) - hot.surf_d(5)) == pytest.approx(
            6 * (1 + 11 * delta), abs=1e-11
        )
        assert float(hot.surfaces[3].d_next) == pytest.approx(
            5 * (1 + 8 * delta), abs=1e-11
        )
        expected = float(train.d_sensor - train.surf_d(3)) * (1 + 16 * delta)
        assert float(hot.d_sensor - hot.surf_d(3)) == pytest.approx(expected, abs=1e-11)
    assert float(train.d_sensor) == 43


def test_sensor_mount_origin_equivalence_and_stacked_spacers(train):
    assembly = Assembly.from_groups(
        [BarrelGroup(0, 3, 30), BarrelGroup(4, 7, 10)], sensor_mount=SensorMount(24)
    )
    equivalent = Assembly(mount_cte_ppm_k=24, gap_cte_ppm_k=((1, 30), (5, 10)))
    first, second = [ThermalModel(a).apply(train, 60) for a in (assembly, equivalent)]
    for l, r in zip(first.surfaces, second.surfaces, strict=True):
        torch.testing.assert_close(l.d_next, r.d_next, atol=1e-12, rtol=0)


def test_rim_sensor_anchor_includes_sag(train):
    assembly = Assembly.from_groups(
        [], sensor_mount=SensorMount(20, 3, "rim"), gap_model="rim_moving"
    )
    hot = ThermalModel(assembly).apply(train, 60)

    def sag(radius, c):
        return radius**2 * c / (1 + math.sqrt(1 - (radius * c) ** 2))

    s = 1 + 40 * 20e-6
    expected = (
        float(hot.surf_d(3))
        + (float(train.d_sensor - train.surf_d(3)) - sag(3, -0.01)) * s
        + sag(3 * s, -0.01 / (1 + 40 * 8.2e-6))
    )
    assert float(hot.d_sensor) == pytest.approx(expected, abs=1e-11)


def test_vertex_gaps_accept_only_the_sensor_contact_radius(train):
    mount = SensorMount(20, 3, "rim")
    with pytest.raises(ValueError, match="sensor rim anchor"):
        Assembly.from_groups(
            [], sensor_mount=mount, mechanical_radii_mm=((3, 2.0), (1, 1.5))
        )
    mounted = Assembly.from_groups(
        [], sensor_mount=mount, mechanical_radii_mm=((3, 2.0),)
    )
    default = Assembly.from_groups([], sensor_mount=mount)
    z = float(ThermalModel(mounted).apply(train, 60).d_sensor)
    assert z != float(ThermalModel(default).apply(train, 60).d_sensor)


def test_conflicting_and_unphysical_mounts_are_rejected(train):
    with pytest.raises(ValueError, match="disjoint"):
        Assembly.from_groups([BarrelGroup(0, 3, 20), BarrelGroup(2, 5, 10)])
    with pytest.raises(ValueError, match="one sensor"):
        Assembly(sensor_mount=SensorMount(10))
    for assembly in [
        Assembly.from_groups([BarrelGroup(1, 3, 20)]),
        Assembly.from_groups([BarrelGroup(0, 3, 20)], gap_cte_ppm_k=((1, 9),)),
        Assembly.from_groups([], sensor_mount=SensorMount(12, 20)),
        Assembly.from_groups([], sensor_mount=SensorMount(12), gap_cte_ppm_k=((7, 9),)),
        Assembly.from_groups([BarrelGroup(0, 3, -19000, "front_datum")]),
    ]:
        with pytest.raises(ValueError):
            ThermalModel(assembly).apply(train, 70)
    assert float(train.d_sensor) == 43
