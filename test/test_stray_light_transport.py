"""Power, path accounting and independent Monte Carlo histories."""

import math

import pytest
import torch

from addons.deeplens_flare import stray_light
from deeplens import GeoLens, Ray
from deeplens.geometric_surface import Aperture, Plane


def plate(n=1, dtype=torch.float64):
    lens = GeoLens(device="cpu", dtype=dtype)
    lens.surfaces = [Plane(5, 3, "n-bk7"), Plane(5, 2, "air")]
    lens.astype(dtype)
    lens.set_sensor((8.0, 4.0), (32, 16))
    ray = Ray(
        torch.tensor([[0.0, 0.0, -1.0]], dtype=dtype).repeat(n, 1),
        [[0.0, 0.0, 1.0]] * n,
        0.55,
    )
    ray.en.fill_(1 / n)
    return lens, ray


def balanced(result):
    assert abs(result.power_balance.residual) < 1e-11
    assert sum(p.power for p in result.paths) == pytest.approx(
        float(result.total.sum()), abs=1e-12
    )
    assert sum(p.power for p in result.paths if p.kind != "direct") == pytest.approx(
        float(result.stray.sum()), abs=1e-12
    )


def test_plate_series_and_power_limits():
    lens, ray = plate()
    mirror = 0.01
    for maximum in (0, 2, 4, 10):
        result = stray_light(
            lens, ray, reflectance=[mirror] * 2, max_reflections=maximum
        )
        balanced(result)
        assert result.direct.sum().item() == pytest.approx(0.9801)
        assert result.counts_by_order == {
            order: 1 for order in range(0, maximum + 1, 2)
        }
        expected = sum(0.9801 * mirror**i for i in range(0, maximum + 1, 2))
        assert float(result.total.sum()) == pytest.approx(expected, abs=1e-14)
        if maximum == 2:
            assert result.paths[1].reflections == (1, 0)
            assert result.paths[1].kind == "lens_ghost"
            assert float(result.stray.sum()) == pytest.approx(0.00009801)
            assert result.power_balance.truncated == pytest.approx(0.99 * mirror**3)
            assert result.power_balance.stray_to_direct_ratio == pytest.approx(0.0001)
            assert result.power_balance.incomplete
    assert float(result.total.sum()) == pytest.approx(0.9801 / (1 - 0.01**2), abs=1e-14)


def test_sensor_reflection_is_a_separate_path_and_absorption_is_not_counted_twice():
    lens, ray = plate()
    lens.surfaces = [Plane(5, 2, "air")]
    result = stray_light(
        lens, ray, reflectance=[0.2], sensor_reflectance=0.25, sensor_absorption=0.15
    )
    balanced(result)
    assert result.paths[1].reflections == ("sensor", 0)
    assert result.paths[1].kind == "sensor_return"
    assert result.power_balance.direct_detected == pytest.approx(0.48)
    assert result.power_balance.stray_detected == pytest.approx(0.024)
    assert result.power_balance.escaped == pytest.approx(0.36)
    assert result.power_balance.absorbed == pytest.approx(0.126)
    assert result.power_balance.truncated == pytest.approx(0.01)


@pytest.mark.parametrize("mode", ["split", "monte_carlo"])
def test_lossy_and_fully_absorbing_surfaces(mode):
    lens, ray = plate(32)
    result = stray_light(
        lens,
        ray,
        mode=mode,
        reflectance=[0.0, 0.0],
        absorption=[0.25, 0.5],
        sensor_absorption=0.5,
    )
    balanced(result)
    assert float(result.total.sum()) == pytest.approx(0.1875)
    assert result.power_balance.absorbed == pytest.approx(0.8125)
    assert not result.power_balance.incomplete
    dark = stray_light(
        lens, ray, mode=mode, reflectance=[0.0, 0.0], absorption=[1.0, 0.0]
    )
    assert dark.power_balance.absorbed == 1.0
    assert math.isnan(dark.power_balance.stray_to_direct_ratio)
    assert (
        stray_light(lens, ray, mode=mode, reflectance=[1.0, 0.0]).power_balance.escaped
        == 1.0
    )


def test_cavity_stops_at_separate_interaction_budget():
    lens, ray = plate()
    # Return to a partially transmitting front face after a perfect second mirror.
    result = stray_light(
        lens, ray, reflectance=[0.5, 1.0], max_reflections=100, max_interactions=2
    )
    balanced(result)
    assert result.power_balance.escaped == 0.5
    assert result.power_balance.truncated == 0.5
    assert result.interactions == 2
    assert not result.paths


def test_clipping_and_sensor_edges_are_terminal():
    lens, ray = plate(4)
    ray.o[:, 0] = torch.tensor([-4.0, 0.0, 4.0, 6.0])
    result = stray_light(lens, ray, reflectance=[0.0, 0.0])
    balanced(result)
    assert result.power_balance.blocked == 0.25
    assert result.power_balance.detector_miss == 0.25
    assert result.direct[7, 0] == result.direct[7, 16] == 0.25
    assert float(result.stray.sum()) == 0.0
    lens.surfaces.insert(0, Aperture(0.1, 1))
    ray.o[:, 0] = 1.0
    assert (
        stray_light(lens, ray, reflectance=[0.0, 0.0, 0.0]).power_balance.blocked == 1.0
    )


def test_seed_replay_chunking_and_input_isolation():
    lens, ray = plate(99)
    ray.o[:, 0] = torch.linspace(-1.0, 1.0, 99)
    ray.is_valid[4] = 0
    ray.en[1] = 0.02
    before = ray.clone()
    rng = torch.get_rng_state()
    cfg = dict(
        mode="monte_carlo",
        reflectance=[0.35, 0.5],
        absorption=[0.1, 0.2],
        sensor_reflectance=0.2,
        max_reflections=4,
        repetitions=8,
        seed=425,
    )
    first = stray_light(lens, ray, chunk_size=54, **cfg)
    second = stray_light(lens, ray, chunk_size=257, **cfg)
    assert torch.equal(rng, torch.get_rng_state())
    torch.testing.assert_close(first.stray, second.stray)
    torch.testing.assert_close(first.direct, second.direct)
    assert first.uncertainty.histories == 98 * 8
    assert first.power_balance.incident == pytest.approx(
        float(before.en.sum() - before.en[4])
    )
    for key in ("o", "d", "en", "is_valid", "opl"):
        assert torch.equal(getattr(ray, key), getattr(before, key))
    assert lens.surfaces[0].mat2.name == "n-bk7"
    balanced(first)
    balanced(second)


def test_weak_ghost_zero_hits_has_an_upper_bound():
    lens, ray = plate()
    result = stray_light(
        lens, ray, reflectance=[0.01, 0.01], mode="monte_carlo", seed=7, repetitions=64
    )
    assert result.uncertainty.stray_hits == 0
    assert result.uncertainty.stray_se is None
    assert result.uncertainty.zero_hit_upper95 == pytest.approx(1 - 0.05 ** (1 / 64))


def test_absorbing_monte_carlo_matches_split_at_fixed_launches():
    lens, ray = plate(512)
    ray.o[:256, 0] = 1.5
    cfg = dict(
        reflectance=[0.25, 0.35],
        absorption=[0.05, 0.1],
        sensor_reflectance=0.2,
        sensor_absorption=0.1,
        max_reflections=2,
    )
    ref = stray_light(lens, ray, **cfg)

    def metrics(result):
        paths = {p.reflections: p.power for p in result.paths}
        return [
            float(result.direct.sum()),
            float(result.stray.sum()),
            float(result.stray[:, :20].sum()),
            paths.get((1, 0), 0.0),
            paths.get(("sensor", 1), 0.0),
            result.power_balance.absorbed,
        ]

    trials = []
    for seed in range(20):
        mc = stray_light(lens, ray, mode="monte_carlo", seed=seed, repetitions=8, **cfg)
        balanced(mc)
        assert mc.uncertainty.stray_se > 0 and mc.uncertainty.direct_se > 0
        trials.append(metrics(mc))
    sampled = torch.tensor(trials, dtype=torch.float64)
    expected = sampled.new_tensor(metrics(ref))
    assert (
        (sampled.mean(0) - expected).abs()
        <= 4 * sampled.std(0) / math.sqrt(len(trials)) + 1e-12
    ).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"reflectance": [0.2]},
        {"reflectance": [0.3, 1.2]},
        {"reflectance": "other"},
        {"reflectance": [0.8, 0.0], "absorption": [0.3, 0.0]},
        {"reflectance": "fresnel", "absorption": [0.0, 0.1]},
        {"sensor_absorption": 0.8, "sensor_reflectance": 0.3},
        {"max_reflections": -1},
        {"max_interactions": 0},
        {"repetitions": 0},
        {"mode": "random"},
        {"chunk_size": 0},
        {"mode": "monte_carlo", "seed": -1},
    ],
)
def test_invalid_configuration(kwargs):
    lens, ray = plate()
    with pytest.raises(ValueError):
        stray_light(lens, ray, **({"reflectance": [0.0, 0.0]} | kwargs))
