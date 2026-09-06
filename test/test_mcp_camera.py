# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Renderer-ray protocol, optical parity, batching, and accumulation checks."""

import asyncio
import hashlib
import json
import math
import os
import sys
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("mcp")

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver.exceptions import ToolError

import deeplens_mcp.server as server_module
from deeplens import GeoLens
from deeplens_mcp.camera import camera_tile, raster_samples, trace_camera_bundle
from deeplens_mcp.prescription import validate_prescription


def _settings(**overrides):
    """Small full-frame request with unequal horizontal and vertical pitches."""
    return {
        "sensor_size_mm": (4.0, 2.0),
        "resolution_px": (4, 3),
        "focus_distance_mm": 1000.0,
        "wavelength_nm": 550.0,
        "tile_px": None,
        "samples_per_pixel": 2,
        "seed": 19,
        "subpixel": True,
        "pupil_scale": 1.0,
        **overrides,
    }


def _lens(filename=None):
    """Match the server's deterministic geometry and CPU precision."""
    torch.set_num_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    if filename is None:
        filename = files("deeplens_mcp").joinpath("examples/singlet.json")
    return GeoLens(str(filename), device="cpu", dtype=torch.float64)


def test_camera_stdio_artifacts_and_direct_optical_parity(tmp_path):
    """A real MCP process exports a finite NPZ identical to direct optical tracing."""
    raw = files("deeplens_mcp").joinpath("examples/singlet.json").read_bytes()
    source = tmp_path / "lens.json"
    source.write_bytes(raw)
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "deeplens_mcp", "--workspace", str(tmp_path), "--device", "cpu"],
        cwd=tmp_path,
        env={**os.environ, "MPLCONFIGDIR": str(tmp_path / "matplotlib")},
    )
    arguments = {"lens_path": "lens.json", **_settings()}
    results = []

    async def scenario():
        with (tmp_path / "server.stderr").open("w") as errors:
            async with stdio_client(parameters, errlog=errors) as (reader, writer):
                async with ClientSession(
                    reader, writer, read_timeout_seconds=60
                ) as client:
                    await client.initialize()
                    tools = {
                        tool.name: tool for tool in (await client.list_tools()).tools
                    }
                    tool = tools["generate_camera_rays"]
                    assert set(tool.input_schema["required"]) == {
                        "lens_path",
                        "sensor_size_mm",
                        "resolution_px",
                        "focus_distance_mm",
                        "wavelength_nm",
                    }
                    assert (
                        tool.input_schema["properties"]["samples_per_pixel"]["maximum"]
                        == 256
                    )
                    assert tool.output_schema is not None
                    for request in (
                        arguments,
                        {**arguments, "focus_distance_mm": None},
                    ):
                        result = await client.call_tool("generate_camera_rays", request)
                        assert not result.is_error, result.content
                        payload = result.structured_content
                        assert payload is not None
                        assert json.loads(result.content[0].text) == payload
                        json.dumps(payload, allow_nan=False)
                        assert (
                            payload["metadata"]["input_sha256"]
                            == hashlib.sha256(raw).hexdigest()
                        )
                        assert payload["metadata"]["extrinsics_applied"] is False
                        assert (
                            payload["metadata"]["contract_version"]
                            == "deeplens.camera_rays.v1"
                        )
                        assert payload["data"]["attempted_rays"] == 24
                        assert 0 < payload["data"]["valid_rays"] <= 24
                        for artifact in payload["artifacts"].values():
                            assert Path(artifact).is_relative_to(
                                tmp_path / ".deeplens-mcp"
                            )
                            assert Path(artifact).is_file()
                        assert (
                            json.loads(
                                Path(payload["artifacts"]["result_json"]).read_text()
                            )
                            == payload
                        )
                        with np.load(
                            payload["artifacts"]["rays_npz"], allow_pickle=False
                        ) as bundle:
                            assert (
                                json.loads(str(bundle["metadata_json"]))
                                == payload["metadata"]
                            )
                            for name, shape in payload["data"]["array_shapes"].items():
                                assert list(bundle[name].shape) == shape
                                assert bundle[name].dtype != object
                                assert np.isfinite(bundle[name]).all()
                        results.append(payload)
                    for override in (
                        {"sensor_size_mm": [0, 2]},
                        {"sensor_size_mm": [1001, 2]},
                        {"sensor_size_mm": [True, 2]},
                        {"resolution_px": [0, 3]},
                        {"resolution_px": [4, 65537]},
                        {"resolution_px": [True, 3]},
                        {"focus_distance_mm": -1},
                        {"focus_distance_mm": True},
                        {"wavelength_nm": "550"},
                        {"wavelength_nm": 10000},
                        {"samples_per_pixel": 0},
                        {"samples_per_pixel": 257},
                        {"seed": -1},
                        {"subpixel": "true"},
                        {"pupil_scale": 0.9},
                        {"pupil_scale": 4.1},
                        {"tile_px": [3, 0, 2, 3]},
                        {"tile_px": [-1, 0, 1, 1]},
                    ):
                        rejected = await client.call_tool(
                            "generate_camera_rays", {**arguments, **override}
                        )
                        assert rejected.is_error, override

    asyncio.run(scenario())
    assert source.read_bytes() == raw
    finite, infinity = results
    assert infinity["metadata"]["focus_distance_mm"] is None
    assert finite["metadata"]["sensor_z_mm"] > infinity["metadata"]["sensor_z_mm"]

    # Compare the emitted artifact against the primitive sampler and actual lens
    # trace, without using trace_camera_bundle to generate the expected rays.
    normalized = tmp_path / "normalized.json"
    normalized.write_text(json.dumps(validate_prescription(raw), allow_nan=False))
    lens = _lens(normalized)
    # Optical pupil fitting must use the renderer's physical active sensor,
    # even when the requested raster has non-square pixels.
    lens.sensor_size = (4.0, 2.0)
    lens.sensor_res = (4, 3)
    lens.r_sensor = math.hypot(4.0, 2.0) / 2
    lens.pixel_size = 1.0
    torch.manual_seed(0)
    lens.post_computation()
    lens.refocus(-1000.0)
    with np.load(finite["artifacts"]["rays_npz"], allow_pickle=False) as bundle:
        saved = {key: bundle[key] for key in finite["data"]["array_shapes"]}
    pixels, raster, indices, pupil_uv = raster_samples(
        (4, 3), (0, 0, 4, 3), 2, 19, True
    )
    sensor_xy = np.column_stack(
        ((0.5 - raster[:, 0] / 4) * 4, (raster[:, 1] / 3 - 0.5) * 2)
    )
    ray = lens.sample_sensor_points(sensor_xy, wvln=0.55, pupil_samples=pupil_uv)
    pupil_z, pupil_radius = lens.get_exit_pupil()
    expected_weight = (
        math.pi
        * pupil_radius**2
        * ray.d[:, 2].abs() ** 4
        / (float(lens.d_sensor) - pupil_z) ** 2
    )
    traced = lens.trace2obj(ray)
    valid = traced.is_valid.numpy() > 0
    expected_d = torch.nn.functional.normalize(traced.d, dim=-1).numpy()
    np.testing.assert_array_equal(saved["pixel_xy"], pixels)
    np.testing.assert_array_equal(saved["raster_xy_px"], raster)
    np.testing.assert_array_equal(saved["sample_index"], indices)
    np.testing.assert_array_equal(saved["valid"], valid)
    np.testing.assert_allclose(
        saved["origins_mm"][valid], traced.o.numpy()[valid], atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(
        saved["directions"][valid], expected_d[valid], atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(
        saved["weights"],
        np.where(valid, expected_weight.numpy(), 0),
        atol=1e-12,
        rtol=1e-12,
    )
    assert finite["metadata"]["pupil_area_pdf_per_mm2"] == pytest.approx(
        1 / (math.pi * pupil_radius**2)
    )


def test_ray_cap_precedes_prescription_loading(tmp_path, monkeypatch):
    """A huge raster is rejected before any lens is read or traced."""
    server = server_module.create_server(tmp_path)

    def unexpected_read(*args):
        pytest.fail("Oversized camera request read a prescription")

    monkeypatch.setattr(server_module, "read_prescription", unexpected_read)
    with pytest.raises(ToolError, match="65536 rays"):
        asyncio.run(
            server.call_tool(
                "generate_camera_rays",
                {
                    "lens_path": "does-not-exist.json",
                    **_settings(resolution_px=(65536, 65536)),
                },
            )
        )
    assert not list((tmp_path / ".deeplens-mcp").iterdir())
    assert camera_tile((65536, 65536), (65535, 65535, 1, 1), 256) == (
        65535,
        65535,
        1,
        1,
    )


def test_tile_partition_preserves_samples_rays_and_weights():
    """Tile partition and unequal pixel pitch do not alter any requested path."""
    full, metadata = trace_camera_bundle(_lens(), **_settings())
    assert metadata["pixel_pitch_mm"] == [1.0, 2.0 / 3]
    assert full["origins_mm"].shape == (24, 3)
    for tile in ((0, 0, 2, 3), (2, 0, 2, 3), (1, 1, 2, 2)):
        arrays, tile_metadata = trace_camera_bundle(_lens(), **_settings(tile_px=tile))
        x, y, w, h = tile
        pixel_xy = full["pixel_xy"]
        selected = (
            (pixel_xy[:, 0] >= x)
            & (pixel_xy[:, 0] < x + w)
            & (pixel_xy[:, 1] >= y)
            & (pixel_xy[:, 1] < y + h)
        )
        for key in arrays:
            np.testing.assert_array_equal(arrays[key], full[key][selected])
        assert tile_metadata["sensor_z_mm"] == metadata["sensor_z_mm"]
    for seed, wavelength in ((20, 550.0), (19, 650.0)):
        _, changed = trace_camera_bundle(
            _lens(), **_settings(seed=seed, wavelength_nm=wavelength)
        )
        assert changed["sensor_z_mm"] == metadata["sensor_z_mm"]
        assert changed["focus_wavelength_nm"] == metadata["focus_wavelength_nm"]
    # A far-corner tile has bounded storage even when the parent raster is huge.
    pixels, raster, indices, pupil_uv = raster_samples(
        (65536, 65536), (65535, 65535, 1, 1), 2, 19, True
    )
    assert pixels.shape == raster.shape == pupil_uv.shape == (2, 2)
    np.testing.assert_array_equal(pixels, [[65535, 65535], [65535, 65535]])
    np.testing.assert_array_equal(indices, [0, 1])


def test_renderer_sensor_replaces_nominal_prescription_sensor(tmp_path):
    """Identical optics produce identical rays despite different file sensors."""
    prescription = json.loads(
        files("deeplens_mcp").joinpath("examples/singlet.json").read_text()
    )
    baseline_lens = _lens()
    original_pupil = baseline_lens.get_exit_pupil()
    baseline, expected_metadata = trace_camera_bundle(baseline_lens, **_settings())
    for radius, resolution in ((1.0, [128, 128]), (6.0, [240, 120])):
        variant = {**prescription, "r_sensor": radius, "sensor_res": resolution}
        source = tmp_path / f"sensor-{radius}.json"
        raw = json.dumps(variant, allow_nan=False)
        source.write_text(raw)
        lens = _lens(source)
        # These nominal sensors really do alter the legacy pupil fit, so this
        # regression detects silently retaining the file's sensor in export.
        assert not np.allclose(
            lens.get_exit_pupil(), original_pupil, atol=1e-7, rtol=1e-7
        )
        arrays, metadata = trace_camera_bundle(lens, **_settings())
        for name, values in baseline.items():
            np.testing.assert_array_equal(arrays[name], values)
        assert metadata == expected_metadata
        assert source.read_text() == raw


def test_invalid_attempts_keep_zero_slots_and_weights(monkeypatch):
    """Nonfinite and clipped rays stay finite zero contributions in their slots."""
    lens = _lens()
    trace = lens.trace2obj

    def corrupt_some(ray):
        ray = trace(ray)
        ray.o[0] = float("nan")
        ray.d[1] = float("inf")
        ray.is_valid[2] = 0
        ray.d[3] = 0
        return ray

    monkeypatch.setattr(lens, "trace2obj", corrupt_some)
    arrays, _ = trace_camera_bundle(lens, **_settings())
    assert not arrays["valid"][:4].any()
    assert arrays["valid"][4:].any()
    invalid = ~arrays["valid"]
    for key in ("origins_mm", "directions", "weights"):
        assert np.isfinite(arrays[key]).all()
        assert not arrays[key][invalid].any()
    np.testing.assert_allclose(
        np.linalg.norm(arrays["directions"][~invalid], axis=1), 1
    )
    assert len(arrays["valid"]) == 24
    assert (
        np.bincount(arrays["pixel_xy"][:, 1] * 4 + arrays["pixel_xy"][:, 0]).tolist()
        == [2] * 12
    )

    def invalidate_all(ray):
        ray.is_valid[:] = 0
        ray.o[:] = float("nan")
        ray.d[:] = float("nan")
        return ray

    monkeypatch.setattr(lens, "trace2obj", invalidate_all)
    empty, metadata = trace_camera_bundle(lens, **_settings())
    assert not empty["valid"].any()
    for key in ("origins_mm", "directions", "weights"):
        assert np.isfinite(empty[key]).all() and not empty[key].any()
    assert len(empty["valid"]) == 24
    assert (
        metadata["accumulation"]
        == "sum(weights * scene_radiance) / attempted_samples_per_pixel"
    )


def test_render_continuation_is_upright_at_focus_plane():
    """Outgoing lens rays intersect the scene with the expected raster orientation."""
    arrays, metadata = trace_camera_bundle(_lens(), **_settings(subpixel=False))
    valid = arrays["valid"]
    origin, direction = arrays["origins_mm"][valid], arrays["directions"][valid]
    distance = (-1000 - origin[:, 2]) / direction[:, 2]
    assert (distance > 0).all()
    hits = origin + distance[:, None] * direction
    np.testing.assert_allclose(hits[:, 2], -1000)
    pixels = arrays["pixel_xy"][valid]
    for x, y in ((0, 0), (3, 0), (0, 2), (3, 2)):
        selected = (pixels[:, 0] == x) & (pixels[:, 1] == y)
        assert selected.any()
        center = hits[selected].mean(axis=0)
        assert np.sign(center[0]) == (-1 if x == 0 else 1)
        assert np.sign(center[1]) == (1 if y == 0 else -1)
    assert metadata["extrinsics_applied"] is False
