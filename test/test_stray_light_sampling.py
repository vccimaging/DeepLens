"""Field sampling, device-local Monte Carlo draws, and packet-size invariance."""

import pytest
import torch

from addons import deeplens_flare as flare
from addons.deeplens_flare import radiometry, sampling
from deeplens import GeoLens, Ray
from deeplens.geometric_surface import Plane


def _singlet(device="cpu"):
    lens = GeoLens(device=device)
    lens.pupil_sampling = "uniform"
    lens.read_lens("datasets/lenses/singlet/example1.json")
    lens.set_sensor_res((64, 64))
    return lens


@pytest.mark.parametrize(
    "seed,depth,expected",
    [
        (
            0,
            0,
            [3594291074837816, 4653832151634349, 7841329177551668, 2215544753428925],
        ),
        (
            2**63 - 1,
            2**32 + 32,
            [4439036525900905, 434116401245366, 6226802853942590, 5677697666200060],
        ),
    ],
)
def test_philox_reference_and_compaction(device_auto, seed, depth, expected):
    # First 53 bits from at::Philox4_32(seed, subsequence=history, offset=depth).
    ids = torch.tensor([0, 1, 2**32 + 1, 2**50], device=device_auto)
    sampler = sampling.Sampler(seed, 1, device_auto)
    values = sampler.draw(ids, depth)
    assert values.device == ids.device
    assert (values * 2**53).long().tolist() == expected
    assert torch.equal(sampler.draw(ids[[3, 1]], depth), values[[3, 1]])
    assert not torch.equal(sampler.draw(ids, depth + 1), values)


def test_field_is_normalized_and_respects_requested_rays():
    lens = _singlet()
    cfg = dict(reflectance=[0.2, 0.1], sensor_reflectance=0.1)
    rays = lens.sample_from_fov(0.0, 2.0, num_rays=65536, pupil_sampling="uniform")
    rays.en.fill_(1 / 65536)
    manual = flare.stray_light(lens, rays, **cfg)
    result = flare.stray_light_field(lens, fov_y=2.0, **cfg)
    assert result.counts_by_order == manual.counts_by_order
    torch.testing.assert_close(result.direct, manual.direct)
    torch.testing.assert_close(result.stray, manual.stray)
    assert result.power_balance.incident == 1.0
    custom = flare.stray_light_field(
        lens, fov_y=2.0, mode="monte_carlo", num_rays=123, seed=1, **cfg
    )
    assert custom.uncertainty.histories == 123
    assert custom.power_balance.incident == pytest.approx(1.0)
    assert custom.power_balance.residual == pytest.approx(0.0, abs=1e-12)


def test_large_packet_is_honored_and_draws_follow_live_histories(monkeypatch):
    lens = GeoLens(device="cpu", dtype=torch.float32)
    lens.surfaces = [Plane(1, 2, "air")]
    lens.set_sensor((4.0, 4.0), (16, 16))
    n = 32768
    ray = Ray(
        torch.tensor([[0.0, 0.0, -1.0]]).expand(n, -1).clone(),
        torch.tensor([[0.0, 0.0, 1.0]]).expand(n, -1),
        0.55,
    )
    ray.o[::2, 0] = 2.0
    seen = []
    original = sampling.Sampler.draw

    def record(self, ids, depth):
        seen.append((depth, ids.numel()))
        return original(self, ids, depth)

    monkeypatch.setattr(sampling.Sampler, "draw", record)
    result = flare.stray_light(
        lens,
        ray,
        reflectance=[0.4],
        mode="monte_carlo",
        seed=9,
        chunk_size=n,
        max_interactions=128,
    )
    assert [size for depth, size in seen if depth == 0] == [n // 2]
    assert result.power_balance.blocked == n // 2
    assert result.power_balance.residual == 0.0


def test_replay_is_independent_of_packet_size_and_repetition_boundaries(device_auto):
    lens = _singlet(device_auto)
    rays = lens.sample_from_fov(0.0, 1.0, num_rays=1024, pupil_sampling="uniform")
    rays.is_valid[::13] = 0.0
    rays.en[::17] = 0.0
    opts = dict(
        mode="monte_carlo",
        reflectance=[0.35, 0.4],
        sensor_reflectance=0.2,
        max_reflections=4,
        repetitions=4,
    )
    before = torch.get_rng_state()
    gpu_before = torch.cuda.get_rng_state() if rays.o.is_cuda else None
    first = flare.stray_light(lens, rays, chunk_size=4096, **opts)
    second = flare.stray_light(
        lens, rays, seed=first.uncertainty.seed, chunk_size=373, **opts
    )
    assert torch.equal(before, torch.get_rng_state())
    if gpu_before is not None:
        assert torch.equal(gpu_before, torch.cuda.get_rng_state())
    assert first.interactions == second.interactions
    assert first.counts_by_order == second.counts_by_order
    assert first.uncertainty == second.uncertainty
    assert torch.equal(first.direct, second.direct)
    assert torch.equal(first.stray, second.stray)


@pytest.mark.parametrize(
    "settings",
    [
        {"fov_y": [1.0, 2.0]},
        {"fov_x": float("nan")},
        {"num_rays": False},
        {"num_rays": 0},
        {"mode": "bad"},
    ],
)
def test_invalid_field(settings):
    with pytest.raises(ValueError):
        flare.stray_light_field(_singlet(), reflectance=[0.0, 0.0], **settings)


def test_mc_field_default_on_cpu():
    result = flare.stray_light_field(
        _singlet(), mode="monte_carlo", seed=17, reflectance=[0.0, 0.0]
    )
    assert result.uncertainty.histories == 65536
    assert result.power_balance.incident == 1.0


def test_packet_sizing_on_cuda(monkeypatch):
    device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev: 2**30)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev: 2**30)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda dev: (40 * 10**9, 40 * 10**9)
    )
    assert radiometry._packet_size(device, torch.float32, "monte_carlo") == 2**24
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (4 * 2**30, 40 * 10**9))
    small = radiometry._packet_size(device, torch.float32, "monte_carlo")
    assert 0 < small < 2**24
    assert radiometry._packet_size(device, torch.float64, "monte_carlo") < small
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev: 5 * 2**30)
    assert radiometry._packet_size(device, torch.float32, "monte_carlo") == 2 * small


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs CUDA")
def test_cuda_retry_restarts_with_same_seed_and_no_partial_tallies(monkeypatch):
    lens = _singlet("cuda")
    rays = lens.sample_from_fov(0.0, 1.0, num_rays=16384, pupil_sampling="uniform")
    rays.is_valid[::4] = 0
    original = radiometry.propagate
    seen = []

    def fail_once(stack, packet, coatings, sensor, budget, collector, **kwargs):
        seen.append((packet.slot.numel(), collector.sampler.seed))
        original(stack, packet, coatings, sensor, budget, collector, **kwargs)
        if len(seen) == 1:
            raise torch.cuda.OutOfMemoryError("simulated late allocation failure")

    monkeypatch.setattr(radiometry, "propagate", fail_once)
    monkeypatch.setattr(radiometry, "_packet_size", lambda device, dtype, mode: 32768)
    settings = dict(mode="monte_carlo", reflectance=[0.35, 0.5], repetitions=2)
    result = flare.stray_light(lens, rays, **settings)
    seed = result.uncertainty.seed
    assert seen == [(24576, seed), (12288, seed), (12288, seed)]
    assert result.settings.chunk_size == 12288
    assert result.power_balance.incident == 12288
    expected = flare.stray_light(lens, rays, chunk_size=12288, seed=seed, **settings)
    assert torch.equal(result.total, expected.total)
    seen.clear()
    with pytest.raises(torch.cuda.OutOfMemoryError):
        flare.stray_light(lens, rays, chunk_size=32768, **settings)
    assert len(seen) == 1
    seen.clear()
    small = lens.sample_from_fov(0.0, 1.0, num_rays=256, pupil_sampling="uniform")
    with pytest.raises(torch.cuda.OutOfMemoryError):
        flare.stray_light(lens, small, **settings)
    assert len(seen) == 1


def test_cuda_split_packet_budget_and_cpu_override(monkeypatch):
    device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev: 0)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda dev: (40 * 10**9, 40 * 10**9)
    )
    assert radiometry._packet_size(device, torch.float32, "split") == 2**20
    assert radiometry._packet_size(device, torch.float32, "monte_carlo") == 2**24
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda dev: (800 * 2**20, 40 * 10**9)
    )
    size = radiometry._packet_size(device, torch.float32, "split")
    assert 8192 < size < 2**20
    assert radiometry._packet_size(device, torch.float64, "split") == size // 2
    assert size < radiometry._packet_size(device, torch.float32, "monte_carlo")
    lens = _singlet()
    cfg = dict(reflectance=[0.1, 0.2])
    assert flare.stray_light_field(lens, **cfg).settings.chunk_size == 8192
    assert (
        flare.stray_light_field(lens, chunk_size=2048, **cfg).settings.chunk_size
        == 2048
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs CUDA")
def test_split_uses_live_cuda_packet_and_recovers_without_double_counting(monkeypatch):
    lens = _singlet("cuda")
    cfg = dict(reflectance=[0.2, 0.3], absorption=[0.04, 0.02], sensor_reflectance=0.1)
    assert flare.stray_light_field(lens, **cfg).settings.chunk_size == 65536
    rays = lens.sample_from_fov(0.0, 1.0, num_rays=32768, pupil_sampling="uniform")
    rays.is_valid[::4] = 0
    auto = flare.stray_light(lens, rays, **cfg)
    assert auto.settings.chunk_size == 24576
    explicit = flare.stray_light(lens, rays, chunk_size=8192, **cfg)
    assert explicit.settings.chunk_size == 8192
    original = radiometry.propagate
    attempts = []

    def fail_after_trace(stack, packet, *args, **kwargs):
        attempts.append(packet.slot.numel())
        original(stack, packet, *args, **kwargs)
        if len(attempts) == 1:
            raise torch.cuda.OutOfMemoryError("simulated late split allocation failure")

    monkeypatch.setattr(radiometry, "propagate", fail_after_trace)
    retried = flare.stray_light(lens, rays, **cfg)
    assert attempts == [24576, 12288, 12288]
    assert retried.settings.chunk_size == 12288
    for result in (explicit, retried):
        assert result.interactions == auto.interactions
        assert result.counts_by_order == auto.counts_by_order
        torch.testing.assert_close(result.direct, auto.direct)
        torch.testing.assert_close(result.stray, auto.stray)
        assert result.power_balance.absorbed == pytest.approx(
            auto.power_balance.absorbed
        )
        assert result.power_balance.incident == 24576
        assert abs(result.power_balance.residual) < 1e-6
    attempts.clear()
    with pytest.raises(torch.cuda.OutOfMemoryError):
        flare.stray_light(lens, rays, chunk_size=32768, **cfg)
    assert attempts == [24576]
