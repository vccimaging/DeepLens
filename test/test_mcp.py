"""Real MCP stdio, artifact, optical parity, and invalid-result checks."""

import asyncio
import base64
import io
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

from deeplens import GeoLens
from deeplens_mcp.server import create_server, temporary_dirs


def test_stdio_tools_artifacts_and_numerical_parity(tmp_path):
    """Exercise installed entry point from outside the repo against the real SDK."""
    raw = files("deeplens_mcp").joinpath("examples/singlet.json").read_bytes()
    source = tmp_path / "lens.json"
    source.write_bytes(raw)
    external = tmp_path.parent / f"{tmp_path.name}-outside.json"
    external.write_bytes(raw)
    (tmp_path / "escape.json").symlink_to(external)
    (tmp_path / "oversized.json").write_bytes(b" " * (1024 * 1024 + 1))
    parameters = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "deeplens_mcp",
            "--workspace",
            str(tmp_path),
            "--device",
            "cpu",
            "--workspace-only",
        ],
        cwd=tmp_path,
        env={**os.environ, "MPLCONFIGDIR": str(tmp_path / "matplotlib")},
    )
    settings = {
        "lens_path": "lens.json",
        "wavelength_nm": 550.0,
        "kernel_size": 16,
        "num_rays": 1024,
        "object_distance_mm": 15000.0,
        "seed": 23,
    }
    results = {}

    async def scenario():
        with (tmp_path / "server.stderr").open("w") as errors:
            async with stdio_client(parameters, errlog=errors) as (reader, writer):
                async with ClientSession(
                    reader, writer, read_timeout_seconds=60
                ) as client:
                    initialization = await client.initialize()
                    assert initialization.server_info.name == "DeepLens"
                    tools = {
                        tool.name: tool for tool in (await client.list_tools()).tools
                    }
                    assert set(tools) == {
                        "inspect_lens",
                        "plot_layout",
                        "analyze_spots",
                        "compute_psf",
                        "compute_mtf",
                        "compute_mtf_fields",
                        "compute_distortion",
                        "compare_refocus",
                        "plot_psf_map",
                        "generate_camera_rays",
                    }
                    assert "compute_distortion" in initialization.instructions
                    assert "compare_refocus" in initialization.instructions
                    assert "lens state" in initialization.instructions
                    psf_schema = tools["compute_psf"].input_schema
                    assert "lens_path" not in psf_schema.get("required", [])
                    assert psf_schema["properties"]["lens_path"]["anyOf"]
                    assert psf_schema["properties"]["num_rays"]["maximum"] == 16384
                    assert psf_schema["properties"]["kernel_size"]["maximum"] == 128
                    assert tools["compute_psf"].output_schema is not None
                    requests = {
                        "inspect_lens": {"lens_path": "lens.json", "seed": 23},
                        "plot_layout": {"lens_path": "lens.json", "seed": 23},
                        "analyze_spots": {
                            "lens_path": "lens.json",
                            "num_fields": 2,
                            "seed": 23,
                        },
                        "compute_psf": {**settings, "field_xy": [0.0, -0.3]},
                        "compute_mtf": {**settings, "relative_field": 0.3},
                        "compute_mtf_fields": {
                            **settings,
                            "relative_fields": [0.0, 1.0],
                            "wavelengths_nm": [550.0],
                        },
                        "compute_distortion": {
                            "lens_path": "lens.json",
                            "num_fields": 3,
                            "num_rays": 1024,
                            "seed": 23,
                        },
                        "compare_refocus": {
                            "lens_path": "lens.json",
                            "num_fields": 2,
                            "wavelengths_nm": [550.0],
                            "kernel_size": 16,
                            "num_rays": 1024,
                            "seed": 23,
                        },
                        "plot_psf_map": {
                            "lens_path": "lens.json",
                            "grid": 3,
                            "kernel_size": 16,
                            "seed": 23,
                        },
                    }
                    for name, arguments in requests.items():
                        result = await client.call_tool(name, arguments)
                        assert not result.is_error, result.content
                        payload = result.structured_content
                        assert payload is not None
                        json.dumps(payload, allow_nan=False)
                        assert payload["metadata"]["precision"] == "float64"
                        assert payload["summary"].startswith(
                            "Lens file lens.json, as saved (sensor "
                        )
                        assert payload["data"]["lens_state"]["lens_path"] == "lens.json"
                        if name in {
                            "compute_psf",
                            "compute_mtf",
                            "analyze_spots",
                            "compute_mtf_fields",
                            "compute_distortion",
                            "compare_refocus",
                        }:
                            assert payload["metadata"]["field_convention"]
                        text = next(
                            item.text for item in result.content if item.type == "text"
                        )
                        assert json.loads(text) == payload
                        artifacts = payload["artifacts"]
                        for filename in artifacts.values():
                            path = Path(filename)
                            assert path.is_relative_to(tmp_path / ".deeplens-mcp")
                            assert path.is_file()
                        assert (
                            json.loads(Path(artifacts["result_json"]).read_text())
                            == payload
                        )
                        if "preview_png" in artifacts:
                            preview = Path(artifacts["preview_png"]).read_bytes()
                            assert preview.startswith(b"\x89PNG\r\n\x1a\n")
                            inline = next(
                                item for item in result.content if item.type == "image"
                            )
                            assert inline.mime_type == "image/png"
                            assert base64.b64decode(inline.data) == preview
                        results[name] = payload
                    for arguments in (
                        {"lens_path": "example:singlet"},
                        {"lens_path": "../private-prescription.json"},
                        {"lens_path": str(external)},
                        {"lens_path": "escape.json"},
                        {"lens_path": "lens.pt"},
                        {"lens_path": "oversized.json"},
                        {"lens_path": "lens.json", "num_rays": 16385},
                        {"lens_path": "lens.json", "kernel_size": 129},
                        {"lens_path": "lens.json", "field_xy": [2, 0]},
                        {"lens_path": "lens.json", "wavelength_nm": 100},
                        {"lens_path": "lens.json", "object_distance_mm": -1},
                        {"lens_path": "lens.json", "object_distance_mm": True},
                        {"lens_path": "lens.json", "wavelength_nm": "green"},
                        {"lens_path": "lens.json", "field_xy": [False, 0.0]},
                        {"lens_path": "lens.json", "num_rays": True},
                    ):
                        rejected = await client.call_tool("compute_psf", arguments)
                        assert rejected.is_error

    asyncio.run(scenario())
    assert source.read_bytes() == raw
    spots = results["analyze_spots"]["data"]["fields"]
    assert len(spots) == 2
    assert all(field["valid"] and field["throughput"] > 0 for field in spots.values())
    saved_psf = np.load(
        results["compute_psf"]["artifacts"]["psf_npy"], allow_pickle=False
    )
    assert saved_psf.shape == (16, 16)
    assert saved_psf.sum() == pytest.approx(1.0, abs=1e-6)
    saved_mtf = np.loadtxt(
        results["compute_mtf"]["artifacts"]["mtf_csv"], delimiter=",", skiprows=1
    )

    def direct_psf(sensor_y=None, relative_field=None):
        # Constructor sampling consumes RNG too; seed before creating the lens,
        # as each tool call does.
        with torch.no_grad(), torch.random.fork_rng():
            torch.manual_seed(settings["seed"])
            np.random.seed(settings["seed"])
            lens = GeoLens(str(source), device="cpu", dtype=torch.float64)
            lens.obj_depth = -settings["object_distance_mm"]
            if relative_field is not None:
                sensor_y = lens.relative_field_to_sensor_y(relative_field)
            psf = lens.psf(
                [0.0, -sensor_y, -settings["object_distance_mm"]],
                wvln=settings["wavelength_nm"] / 1000,
                ks=settings["kernel_size"],
                spp=settings["num_rays"],
                model="geometric",
                recenter=True,
            ).numpy()
        return lens, psf

    lens, psf_at_y = direct_psf(sensor_y=0.3)  # compute_psf field_xy [0, -0.3]
    np.testing.assert_allclose(saved_psf, psf_at_y, rtol=1e-10, atol=1e-12)
    # compute_mtf relative_field 0.3 is a fraction of the half-diagonal FoV.
    lens, psf_at_field = direct_psf(relative_field=0.3)
    direct_mtf = np.column_stack(lens.psf2mtf(psf_at_field, lens.pixel_size))
    np.testing.assert_allclose(saved_mtf, direct_mtf, rtol=1e-10, atol=1e-12)
    mtf = results["compute_mtf"]["data"]
    np.testing.assert_allclose(
        saved_mtf,
        np.column_stack(
            [
                mtf["frequency_cycles_per_mm"],
                mtf["tangential"],
                mtf["sagittal"],
            ]
        ),
    )


@pytest.mark.parametrize(
    "lens_file",
    [
        "datasets/lenses/camera/rf16mm_f2.8.json",
        "datasets/lenses/pancake/pancake.json",
        "datasets/lenses/hybridlens/a489_doe.json",
        "datasets/lenses/camera/ef35mm_f2.0.zmx",
    ],
)
def test_native_lens_formats_are_inspected(tmp_path, lens_file):
    """Every file GeoLens reads natively, including Zemax, is accepted."""
    source = Path(lens_file)
    (tmp_path / source.name).write_bytes(source.read_bytes())
    server = create_server(tmp_path)
    result = asyncio.run(server.call_tool("inspect_lens", {"lens_path": source.name}))
    payload = result.structured_content
    assert payload["data"]["surface_count"] == len(payload["data"]["surfaces"]) > 0
    exported = GeoLens(payload["artifacts"]["lens_json"], dtype=torch.float64)
    assert float(exported.foclen) == pytest.approx(
        payload["data"]["focal_length_mm"], rel=1e-3
    )


def test_saved_copies_and_default_lens(tmp_path):
    """Agents can analyze copies saved in temporary directories; lens_path has a default."""
    workspace = tmp_path / "project"
    scratch = tmp_path / "scratch"
    workspace.mkdir()
    scratch.mkdir()
    source = Path("datasets/lenses/cellphone/cellphone68deg.json")
    (workspace / "phone.json").write_bytes(source.read_bytes())
    lens = GeoLens(str(source), dtype=torch.float64)
    lens.refocus(foc_dist=float("inf"))
    copy = scratch / "refocused.json"
    lens.write_lens_json(str(copy))

    def inspect(server, **arguments):
        return asyncio.run(
            server.call_tool("inspect_lens", {"object_distance_mm": 1e9, **arguments})
        ).structured_content

    server = create_server(workspace)
    assert inspect(server)["metadata"]["lens_path"] == "phone.json"
    assert inspect(server, lens_path=str(workspace / "phone.json"))["data"]["focus"]
    saved = inspect(server, lens_path=str(copy))["data"]["focus"]
    assert abs(saved["sensor_offset_um"]) < saved["depth_of_focus_um"]
    with pytest.raises(ToolError, match="relative paths resolve in the workspace"):
        inspect(server, lens_path="refocused.json")

    strict = create_server(workspace, read_temporary_dirs=False)
    with pytest.raises(ToolError, match="inside the workspace"):
        inspect(strict, lens_path=str(copy))
    outside = source.resolve()
    if not any(outside.is_relative_to(root) for root in temporary_dirs()):
        with pytest.raises(ToolError, match="save a copy there"):
            inspect(server, lens_path=str(outside))

    (workspace / "other.zmx").write_bytes(
        Path("datasets/lenses/camera/ef35mm_f2.0.zmx").read_bytes()
    )
    with pytest.raises(ToolError, match="Pass lens_path: the workspace has 2"):
        inspect(server)


def test_load_errors_and_assumed_sensor_reach_the_agent(tmp_path):
    """Agents see why a file fails to load and which sensor values were assumed."""
    for name in ("zemax_double_gaussian.zmx", "camera/ef35mm_f2.0.zmx"):
        source = Path("datasets/lenses") / name
        (tmp_path / source.name).write_bytes(source.read_bytes())
    server = create_server(tmp_path)
    paraxial = asyncio.run(
        server.call_tool("inspect_lens", {"lens_path": "zemax_double_gaussian.zmx"})
    )
    assert paraxial.structured_content["data"]["surface_types"]["ThinLens"] == 1
    # Keep a genuinely unsupported surface as the error propagation fixture.
    source = (tmp_path / "zemax_double_gaussian.zmx").read_text(encoding="utf-16")
    (tmp_path / "unsupported.zmx").write_text(
        source.replace("TYPE PARAXIAL", "TYPE TOROIDAL")
    )
    with pytest.raises(ToolError, match="TOROIDAL"):
        asyncio.run(server.call_tool("inspect_lens", {"lens_path": "unsupported.zmx"}))
    result = asyncio.run(
        server.call_tool("inspect_lens", {"lens_path": "ef35mm_f2.0.zmx"})
    )
    warnings = " ".join(result.structured_content["warnings"])
    assert "no sensor resolution" in warnings and "2000 x 2000" in warnings
    assert "no sensor size" in warnings and "30.5 x 30.5 mm" in warnings

    # The JSON reader fills sensor_res silently; the warning must still fire.
    (tmp_path / "phone.json").write_bytes(
        Path("datasets/lenses/cellphone/cellphone68deg.json").read_bytes()
    )
    (tmp_path / "singlet.json").write_bytes(
        files("deeplens_mcp").joinpath("examples/singlet.json").read_bytes()
    )
    phone, singlet = (
        [
            w
            for w in asyncio.run(
                server.call_tool("inspect_lens", {"lens_path": name})
            ).structured_content["warnings"]
            if "no sensor" in w
        ]
        for name in ("phone.json", "singlet.json")
    )
    assert len(phone) == 1 and "no sensor resolution" in phone[0]
    assert singlet == []


def test_codev_assumptions_do_not_depend_on_loader_output(tmp_path):
    """A bare image plane provides no resolution or aspect ratio."""
    (tmp_path / "lens.seq").write_text(
        "RDM\nEPD 10\nYAN 0 10\nSO 0 1e10\nS 50 5 N-BK7\nSTO\nS -50 45\nSI 0 0\nGO\n"
    )
    result = asyncio.run(create_server(tmp_path).call_tool("inspect_lens", {}))
    payload = result.structured_content
    assert payload["metadata"]["assumed_sensor_fields"] == ["sensor_size", "sensor_res"]
    assert any(
        "no sensor resolution" in w and "2000 x 2000" in w for w in payload["warnings"]
    )
    assert any("no sensor size" in w for w in payload["warnings"])


def test_derived_quantities_are_reported(tmp_path):
    """BFL, track, Nyquist, diffraction limits, and MTF at chosen frequencies."""
    source = Path("datasets/lenses/cellphone/cellphone68deg.json")
    (tmp_path / "lens.json").write_bytes(source.read_bytes())
    server = create_server(tmp_path)
    lens = GeoLens(str(source), dtype=torch.float64)
    data = asyncio.run(
        server.call_tool("inspect_lens", {"lens_path": "lens.json"})
    ).structured_content["data"]
    assert data["total_track_mm"] == pytest.approx(float(lens.d_sensor))
    assert data["back_focal_length_mm"] == pytest.approx(
        float(lens.surfaces[-1].d_next)
    )
    assert data["paraxial_back_focal_length_mm"] == pytest.approx(
        data["back_focal_length_mm"], abs=0.01
    )
    assert data["sensor_nyquist_cycles_per_mm"] == pytest.approx(0.5 / lens.pixel_size)
    limit = data["diffraction_limit"]
    assert limit["cutoff_cycles_per_mm"] == pytest.approx(606.0, abs=0.1)
    assert limit["airy_radius_um"] == pytest.approx(2.013, abs=1e-3)

    arguments = {"lens_path": "lens.json", "kernel_size": 32, "num_rays": 1024}
    default = asyncio.run(server.call_tool("compute_mtf", arguments)).structured_content
    nyquist = data["sensor_nyquist_cycles_per_mm"]
    at = default["data"]["at_frequencies"]
    assert [row["frequency_cycles_per_mm"] for row in at] == pytest.approx(
        [nyquist / 4, nyquist / 2, nyquist]
    )
    assert at[-1]["tangential"] == pytest.approx(default["data"]["tangential"][-1])
    chosen = asyncio.run(
        server.call_tool(
            "compute_mtf",
            {**arguments, "frequencies_cycles_per_mm": ["50", 700.0]},
        )
    ).structured_content
    curve = chosen["data"]
    inside, beyond = curve["at_frequencies"]
    assert inside["sagittal"] == pytest.approx(
        np.interp(50, curve["frequency_cycles_per_mm"], curve["sagittal"])
    )
    assert 0 < inside["diffraction_limited"] < 1
    # The spec-check estimate is geometric MTF times the diffraction limit.
    for name in ("tangential", "sagittal"):
        assert inside[f"{name}_with_diffraction"] == pytest.approx(
            inside[name] * inside["diffraction_limited"]
        )
        assert inside[f"{name}_with_diffraction"] < inside[name]
    assert beyond == {
        "frequency_cycles_per_mm": 700.0,
        "tangential": None,
        "sagittal": None,
        "diffraction_limited": 0.0,
        "tangential_with_diffraction": None,
        "sagittal_with_diffraction": None,
    }
    assert any("700 cycles/mm is beyond" in w for w in chosen["warnings"])


def test_focus_offset_is_reported(tmp_path):
    """inspect_lens compares the sensor with refocus()'s best focus and warns past the depth of focus."""
    source = Path("datasets/lenses/cellphone/cellphone68deg.json")
    (tmp_path / "lens.json").write_bytes(source.read_bytes())
    lens = GeoLens(str(source), dtype=torch.float64)
    expected_um = (
        float(lens.d_sensor) - float(lens.calc_sensor_plane(depth=float("inf")))
    ) * 1000
    lens.refocus(foc_dist=float("inf"))
    lens.write_lens_json(str(tmp_path / "focused.json"))
    server = create_server(tmp_path)
    shipped, focused = (
        asyncio.run(
            server.call_tool(
                "inspect_lens", {"lens_path": name, "object_distance_mm": 1e9}
            )
        ).structured_content
        for name in ("lens.json", "focused.json")
    )
    focus = shipped["data"]["focus"]
    assert focus["object_distance_mm"] == 1e9
    assert focus["sensor_offset_um"] == pytest.approx(expected_um, abs=2.0)
    assert focus["sensor_offset_um"] > focus["depth_of_focus_um"] > 0
    assert focus["criterion"]
    assert any(
        "behind best focus for an object at infinity" in w
        and "call compare_refocus" in w
        and "sharpen some fields and blur others" in w
        for w in shipped["warnings"]
    )
    offset = focused["data"]["focus"]["sensor_offset_um"]
    assert abs(offset) < focused["data"]["focus"]["depth_of_focus_um"]
    assert not any("best focus" in w for w in focused["warnings"])


def test_every_result_states_the_lens_focus(tmp_path):
    """Each result gives its file's sensor offset from best focus; spots carry field bounds."""
    source = Path("datasets/lenses/cellphone/cellphone68deg.json")
    (tmp_path / "lens.json").write_bytes(source.read_bytes())
    lens = GeoLens(str(source), dtype=torch.float64)
    lens.refocus(foc_dist=float("inf"))
    lens.write_lens_json(str(tmp_path / "focused.json"))
    server = create_server(tmp_path)

    def call(name, **arguments):
        return asyncio.run(
            server.call_tool(name, {"object_distance_mm": 1e9, **arguments})
        ).structured_content

    states = {}
    for path in ("lens.json", "focused.json"):
        results = {
            "inspect_lens": call("inspect_lens", lens_path=path),
            "analyze_spots": call("analyze_spots", lens_path=path, num_fields=5),
            "compute_mtf": call("compute_mtf", lens_path=path, num_rays=1024),
            "compute_mtf_fields": call(
                "compute_mtf_fields", lens_path=path, relative_fields=[0.0]
            ),
        }
        distortion = asyncio.run(
            server.call_tool("compute_distortion", {"lens_path": path})
        ).structured_content
        results["compute_distortion"] = distortion
        offsets = {
            name: result["data"]["lens_state"]["sensor_offset_um"]
            for name, result in results.items()
        }
        # One seeded focus check: every tool reports the same offset (inspect_lens
        # traces 1e9 mm, the others infinity).
        assert max(offsets.values()) - min(offsets.values()) < 1e-3, offsets
        assert (
            offsets["inspect_lens"]
            == (results["inspect_lens"]["data"]["focus"]["sensor_offset_um"])
        )
        for result in results.values():
            assert result["data"]["lens_state"]["lens_path"] == path
            assert result["summary"].startswith(f"Lens file {path}, as saved (sensor ")
        assert distortion["data"]["lens_state"]["object_distance_mm"] == "infinity"
        states[path] = results["compute_mtf"]["data"]["lens_state"]
        spots = results["analyze_spots"]["data"]
        rms = {name: f["rms_radius_um"] for name, f in spots["fields"].items()}
        bounds = spots["bounds"]["rms_radius_um"]
        assert bounds["max"]["value"] == max(rms.values())
        assert bounds["min"]["value"] == min(rms.values())
        assert rms[bounds["max"]["field"]] == bounds["max"]["value"]
    saved, focused = states["lens.json"], states["focused.json"]
    assert saved["sensor_offset_um"] > saved["depth_of_focus_um"]  # about 24 um
    assert abs(focused["sensor_offset_um"]) < focused["depth_of_focus_um"] / 4


def test_field_angles_and_ray_aiming(tmp_path):
    """MTF fields can be named by angle; ray aiming restores a stopped-down FoV."""
    phone = GeoLens(
        "datasets/lenses/cellphone/cellphone68deg.json", dtype=torch.float64
    )
    phone.write_lens_json(str(tmp_path / "lens.json"))
    wide = GeoLens("datasets/lenses/camera/rf24mm_f1.8.json", dtype=torch.float64)
    wide.set_fnum(32.0)
    wide.write_lens_json(str(tmp_path / "f32.json"))
    server = create_server(tmp_path)
    arguments = {"lens_path": "lens.json", "kernel_size": 32, "num_rays": 1024}
    mtf = asyncio.run(
        server.call_tool("compute_mtf", {**arguments, "field_angle_deg": 20})
    ).structured_content
    full = math.degrees(float(phone.rfov))
    # The tool's lens traces its own FoV, so allow sampling-level differences.
    assert mtf["metadata"]["relative_field"] == pytest.approx(20 / full, rel=1e-3)
    assert mtf["data"]["field"]["object_angle_deg"] == pytest.approx(20.0)
    edge = asyncio.run(
        server.call_tool("compute_mtf", {**arguments, "relative_field": 1.0})
    ).structured_content
    # Relative field 1 is the full field at the sensor corner, as in analyze_spots.
    assert edge["data"]["field"]["object_angle_deg"] == pytest.approx(full, rel=1e-3)
    assert edge["data"]["field"]["half_height_angle_deg"] < full
    assert -edge["metadata"]["field_xy"][1] == pytest.approx(
        phone.relative_field_to_sensor_y(1.0), rel=1e-3
    )
    with pytest.raises(ToolError, match="beyond the full field"):
        asyncio.run(
            server.call_tool("compute_mtf", {**arguments, "field_angle_deg": 36})
        )

    fov = {
        aim: asyncio.run(
            server.call_tool(
                "inspect_lens", {"lens_path": "f32.json", "ray_aiming": aim}
            )
        ).structured_content["data"]["full_diagonal_fov_deg"]
        for aim in (False, True)
    }
    assert fov[True] == pytest.approx(90.0, abs=0.5) and fov[False] < 80.0
    result = asyncio.run(
        server.call_tool(
            "compute_mtf_fields",
            {
                "lens_path": "f32.json",
                "ray_aiming": True,
                "relative_fields": [0.0, 1.0],
                "object_distance_mm": 1e9,
                "num_rays": 2048,
                "kernel_size": 64,
            },
        )
    ).structured_content
    assert result["metadata"]["ray_aiming"]
    edge = [row for row in result["data"]["rows"] if row["relative_field"] == 1.0]
    assert len(edge) == 3 and all(row["valid"] for row in edge)
    assert all(row["object_angle_deg"] == pytest.approx(45, abs=0.25) for row in edge)


def test_refocus_compares_the_same_physical_fields(tmp_path, monkeypatch):
    """The Cooke narrows by several degrees after refocusing at 200 mm."""
    (tmp_path / "lens.json").write_bytes(
        Path("datasets/lenses/cooke.json").read_bytes()
    )
    spot_angles, mtf_angles = [], []
    sample, psf = GeoLens.sample_radial_rays, GeoLens.psf

    def record_spots(self, *args, **kwargs):
        spot_angles.append(math.degrees(kwargs["fov_max"]))
        return sample(self, *args, **kwargs)

    def record_psf(self, points, **kwargs):
        y = abs(float(points[1])) * self.sensor_size[1] / 2
        mtf_angles.append(math.degrees(math.atan(y / self.foclen)))
        return psf(self, points, **kwargs)

    monkeypatch.setattr(GeoLens, "sample_radial_rays", record_spots)
    monkeypatch.setattr(GeoLens, "psf", record_psf)
    result = asyncio.run(
        create_server(tmp_path).call_tool(
            "compare_refocus",
            {
                "object_distance_mm": 200,
                "num_fields": 3,
                "wavelengths_nm": [587],
                "num_rays": 2048,
                "frequencies_cycles_per_mm": [10],
            },
        )
    ).structured_content
    data = result["data"]
    edge = data["full_field_deg"]
    assert spot_angles == pytest.approx([edge] * 6)
    assert mtf_angles == pytest.approx([0, edge / 2, edge] * 2)
    assert data["refocused_full_field_deg"] < edge - 3
    assert any("outside" in warning for warning in result["warnings"])


def test_distortion_excludes_clipped_primary_chief_rays(tmp_path, monkeypatch):
    """A finite RGB lateral shift cannot establish valid primary distortion."""
    (tmp_path / "lens.json").write_bytes(
        Path("datasets/lenses/cooke.json").read_bytes()
    )
    original = GeoLens.calc_distortion_radial

    def clipped(self, **kwargs):
        angles, distortion = original(self, **kwargs)
        distortion[-1] = np.nan
        return angles, distortion

    monkeypatch.setattr(GeoLens, "calc_distortion_radial", clipped)
    payload = asyncio.run(
        create_server(tmp_path).call_tool("compute_distortion", {"num_fields": 5})
    ).structured_content
    for key in ("as_saved", "refocused_for_infinity"):
        block = payload["data"][key]
        assert not block["fields"][-1]["valid"]
        assert block["fields"][-1]["distortion_percent"] is None
        assert block["max_abs_distortion_percent"] == pytest.approx(
            max(
                abs(row["distortion_percent"])
                for row in block["fields"]
                if row["valid"]
            )
        )
    json.dumps(payload, allow_nan=False)


def test_distortion_and_lateral_colour(tmp_path):
    """compute_distortion reports the library's chief-ray distortion and lateral colour."""
    source = "datasets/lenses/cellphone/cellphone68deg.json"
    (tmp_path / "lens.json").write_bytes(Path(source).read_bytes())
    server = create_server(tmp_path)
    result = asyncio.run(
        server.call_tool("compute_distortion", {"num_fields": 5})
    ).structured_content
    assert result["metadata"]["object_distance_mm"] == "infinity"
    data = result["data"]["as_saved"]
    fields = data["fields"]
    # The field of view is traced at load, so seed it as the tool does.
    with torch.random.fork_rng():
        torch.manual_seed(0)
        np.random.seed(0)
        lens = GeoLens(source, dtype=torch.float64)
    angles, lateral = lens.calc_lateral_color(num_points=5)
    assert [f["object_angle_deg"] for f in fields] == pytest.approx(angles.tolist())
    assert fields[-1]["relative_field"] == pytest.approx(1.0)
    _, distortion = lens.calc_distortion_radial(num_points=5, num_rays=8192)
    for field, shift, value in zip(fields, lateral.T * 1000, distortion * 100):
        assert field["valid"]
        assert list(field["lateral_color_um"].values()) == pytest.approx(
            shift.tolist(), abs=1e-6
        )
        # 486 minus 656 nm, from the same shared pupil samples.
        assert field["lateral_color_short_minus_long_um"] == pytest.approx(
            shift[2] - shift[0], abs=1e-6
        )
        assert field["distortion_percent"] == pytest.approx(value, abs=0.05)
    corner = fields[-1]["lateral_color_short_minus_long_um"]
    assert corner < -5  # about -6.6 um: blue images nearer the axis than red
    assert data["max_abs_lateral_color_um"] == pytest.approx(abs(corner))
    assert data["max_lateral_color_pixels"] == pytest.approx(
        abs(corner) / (lens.pixel_size * 1000)
    )
    assert result["data"]["airy_radius_um"] == pytest.approx(2.013, abs=1e-3)
    assert data["max_abs_distortion_percent"] == pytest.approx(
        max(abs(f["distortion_percent"]) for f in fields)
    )
    # Ranges carry the extremes across fields: wavy distortion, +0.9% near
    # 17 deg and -6.5% at the corner.
    low, high = (data["distortion_range_percent"][end] for end in ("min", "max"))
    assert low["value"] == min(f["distortion_percent"] for f in fields) < -5
    assert high["value"] == max(f["distortion_percent"] for f in fields) > 0.5
    assert low["relative_field"] == 1.0 and high["relative_field"] == 0.5
    blue = data["lateral_color_range_um"]["486"]
    assert blue["min"]["value"] == min(f["lateral_color_um"]["486"] for f in fields)
    assert blue["min"]["object_angle_deg"] == fields[-1]["object_angle_deg"]

    # The same call measures the lens refocused for infinity, by the criterion
    # lens_state reports; the file stays as it was.
    moved = result["data"]["refocused_for_infinity"]
    offset = result["data"]["lens_state"]["sensor_offset_um"]
    assert moved["sensor_shift_um"] == pytest.approx(-offset)
    assert moved["sensor_position_mm"] == pytest.approx(
        data["sensor_position_mm"] - offset / 1000
    )
    lens.refocus(foc_dist=float("inf"))
    _, refocused = lens.calc_distortion_radial(num_points=5, num_rays=8192)
    assert [f["distortion_percent"] for f in moved["fields"]] == pytest.approx(
        (refocused * 100).tolist(), abs=0.05
    )
    # Moving the sensor 24 um toward the lens changes both quantities: the
    # corner goes from about -6.5% to -7.0%, lateral colour from 6.6 to 7.0 um.
    assert moved["distortion_range_percent"]["min"]["value"] < low["value"] - 0.3
    assert moved["max_abs_lateral_color_um"] > data["max_abs_lateral_color_um"]
    assert Path(tmp_path / "lens.json").read_bytes() == Path(source).read_bytes()
    # The summary states both, as saved first, with lateral colour against the
    # Airy radius (6.6 um is about 3.3 Airy radii, not 2).
    airy = result["data"]["airy_radius_um"]
    for block in (data, moved):
        assert block["max_lateral_color_airy_radii"] == pytest.approx(
            block["max_abs_lateral_color_um"] / airy
        )
    summary = result["summary"]
    saved_text = f"As saved: distortion {low['value']:+.3g}% at relative field 1"
    assert saved_text in summary
    assert summary.index(saved_text) < summary.index("Refocused for infinity")
    assert f"({data['max_lateral_color_airy_radii']:.2g} Airy radii" in summary
    assert 3.2 < data["max_lateral_color_airy_radii"] < 3.4


def test_compare_refocus_lists_what_gets_worse(tmp_path):
    """One call measures the file and a refocused copy at the same fields and names the losses."""
    source = "datasets/lenses/cellphone/cellphone68deg.json"
    (tmp_path / "lens.json").write_bytes(Path(source).read_bytes())
    server = create_server(tmp_path)

    def call(name, **arguments):
        return asyncio.run(
            server.call_tool(name, {"object_distance_mm": 1e9, **arguments})
        ).structured_content

    result = call("compare_refocus")
    data = result["data"]
    assert data["object_distance_mm"] == "infinity"
    assert data["sensor_shift_um"] == pytest.approx(
        -data["lens_state"]["sensor_offset_um"]
    )  # about -24 um
    spots = data["spot_rms"]
    assert [row["relative_field"] for row in spots] == [0.0, 0.25, 0.5, 0.75, 1.0]
    # The as-saved column is analyze_spots's measurement at the same fields.
    fields = call("analyze_spots", num_fields=5)["data"]["fields"]
    assert [row["as_saved_um"] for row in spots] == [
        field["rms_radius_um"] for field in fields.values()
    ]
    # Refocusing sharpens the axis but blurs the 0.5 field, 6.6 -> 7.7 um.
    middle = spots[2]
    assert spots[0]["verdict"] == "better"
    assert middle["verdict"] == "worse"
    assert middle["refocused_um"] > middle["as_saved_um"] + 0.5
    assert data["worse"]["spot_rms"] == [middle]
    assert (
        f"relative field 0.5 ({middle['object_angle_deg']:.3g} deg) "
        f"{middle['as_saved_um']:.3g} -> {middle['refocused_um']:.3g} um"
    ) in result["summary"]
    assert "trade-off" in result["summary"]

    rows = data["mtf_with_diffraction"]
    assert len(rows) == 5 * 3 * 2 * 3  # fields x RGB x orientations x frequencies
    counts = data["counts"]["mtf_with_diffraction"]
    assert sum(counts.values()) == len(rows)
    assert counts["worse"] > 0 and counts["better"] > 0
    worse = data["worse"]["mtf_with_diffraction"]
    assert len(worse) == counts["worse"]
    assert all(row["change"] < -0.01 for row in worse)
    assert [row["change"] for row in worse] == sorted(row["change"] for row in worse)
    # The as-saved column is also compute_mtf_fields's measurement (rounded).
    reference = call("compute_mtf_fields", relative_fields=[0.0, 0.25, 0.5, 0.75, 1.0])
    expected = [
        round(value[f"{orientation}_with_diffraction"], 4)
        for row in reference["data"]["rows"]
        for value in row["at_frequencies"]
        for orientation in ("tangential", "sagittal")
    ]
    assert [row["as_saved"] for row in rows] == expected

    # The copy is saved for the other tools and reads as in focus; the file is
    # unchanged.
    copy = data["refocused_lens_path"]
    assert copy.startswith(".deeplens-mcp/") and copy.endswith("refocused.json")
    focus = call("inspect_lens", lens_path=copy)["data"]["focus"]
    assert abs(focus["sensor_offset_um"]) < focus["depth_of_focus_um"] / 4
    assert copy in result["summary"]
    assert (tmp_path / "lens.json").read_bytes() == Path(source).read_bytes()


def test_mtf_fields_reports_bounds_across_fields_and_wavelengths(tmp_path):
    """One call covers fields x RGB; bounds give the extremes and where they occur."""
    source = "datasets/lenses/cellphone/cellphone68deg.json"
    (tmp_path / "lens.json").write_bytes(Path(source).read_bytes())
    server = create_server(tmp_path)
    result = asyncio.run(server.call_tool("compute_mtf_fields", {})).structured_content
    data = result["data"]
    rows = data["rows"]
    assert [(r["relative_field"], r["wavelength_nm"]) for r in rows] == [
        (field, wavelength)
        for field in (0.0, 0.5, 0.7, 1.0)
        for wavelength in (656.0, 587.0, 486.0)
    ]
    assert rows[-1]["object_angle_deg"] == pytest.approx(data["full_field_deg"])
    # The first PSF draws the same samples as a single compute_mtf call.
    single = asyncio.run(
        server.call_tool("compute_mtf", {"wavelength_nm": 656.0})
    ).structured_content["data"]["at_frequencies"]
    assert rows[0]["at_frequencies"] == single
    nyquist = data["sensor_nyquist_cycles_per_mm"]
    for k, entry in enumerate(data["bounds"]):
        for label, suffix in (
            ("geometric", ""),
            ("with_diffraction", "_with_diffraction"),
        ):
            values = [
                (row["at_frequencies"][k][name + suffix], row, name)
                for row in rows
                for name in ("tangential", "sagittal")
            ]
            for end, pick in (("min", min), ("max", max)):
                value, row, name = pick(values, key=lambda item: item[0])
                found = entry[label][end]
                assert found["value"] == value and found["orientation"] == name
                assert found["relative_field"] == row["relative_field"]
                assert found["wavelength_nm"] == row["wavelength_nm"]
    at_nyquist = data["bounds"][-1]
    assert at_nyquist["frequency_cycles_per_mm"] == pytest.approx(nyquist)
    # Not "about zero everywhere": the 0.7-field tangential lobe stays above 0.1.
    assert at_nyquist["geometric"]["max"]["value"] > 0.1
    assert at_nyquist["geometric"]["max"]["relative_field"] == 0.7


def test_numbers_sent_as_text_and_element_counts(tmp_path):
    """Clients may send numbers as strings; inspect_lens counts elements and groups."""
    source = Path("datasets/lenses/cellphone/cellphone68deg.json")
    (tmp_path / "lens.json").write_bytes(source.read_bytes())
    server = create_server(tmp_path)
    result = asyncio.run(
        server.call_tool(
            "compute_mtf",
            {
                "lens_path": "lens.json",
                "relative_field": "0.7",
                "kernel_size": "32",
                "num_rays": "1024",
                "object_distance_mm": "1e9",
            },
        )
    )
    assert result.structured_content["metadata"]["object_distance_mm"] == 1e9
    data = asyncio.run(
        server.call_tool("inspect_lens", {"lens_path": "lens.json"})
    ).structured_content["data"]
    assert (data["element_count"], data["group_count"]) == (6, 6)
    assert data["stop_surface_index"] == 0
    assert data["surface_types"] == {"Aperture": 1, "Aspheric": 12}
    # The layout states the same counts, so nobody counts them off the image.
    layout = asyncio.run(
        server.call_tool("plot_layout", {"lens_path": "lens.json"})
    ).structured_content
    counts = ("surface_count", "element_count", "group_count")
    assert {key: layout["data"][key] for key in counts} == {
        key: data[key] for key in counts
    }
    assert ": 6 elements in 6 groups, 13 surfaces" in layout["summary"]


WATER_SINGLET = {
    "primary_wvln": 0.587,
    "wvln_rgb": [0.656, 0.587, 0.486],
    "obj_depth": -1e8,
    "r_sensor": 2.0,
    "sensor_res": [500, 500],
    "surfaces": [
        {"type": "Aperture", "r": 5.0, "d_next": 1.0},
        {"type": "Spheric", "r": 6.0, "roc": 51.68, "d_next": 4.0, "mat2": "n-bk7"},
        {"type": "Spheric", "r": 6.0, "roc": -51.68, "d_next": 97.0, "mat2": "h2o"},
    ],
}


def test_immersion_medium_and_flipped_radii(tmp_path):
    """Water before the sensor is no element; a singlet with flipped radii gets a usable refusal."""
    (tmp_path / "water.json").write_text(json.dumps(WATER_SINGLET))
    flipped = json.loads(json.dumps(WATER_SINGLET))
    flipped["surfaces"][1]["roc"], flipped["surfaces"][2]["roc"] = -51.68, 51.68
    flipped["surfaces"][2]["mat2"] = "air"
    (tmp_path / "flipped.json").write_text(json.dumps(flipped))
    server = create_server(tmp_path)
    data = asyncio.run(
        server.call_tool("inspect_lens", {"lens_path": "water.json"})
    ).structured_content["data"]
    assert (data["element_count"], data["group_count"]) == (1, 1)
    with pytest.raises(ToolError, match="radius sign or the surface order"):
        asyncio.run(server.call_tool("inspect_lens", {"lens_path": "flipped.json"}))


def test_spot_diagram_and_psf_map_images(tmp_path):
    """Spot diagrams and PSF maps come back inline, downscaled from 300 dpi."""
    from PIL import Image

    source = Path("datasets/lenses/cellphone/cellphone68deg.json")
    (tmp_path / "lens.json").write_bytes(source.read_bytes())
    server = create_server(tmp_path)
    plain = asyncio.run(server.call_tool("analyze_spots", {"num_fields": 9}))
    assert not any(item.type == "image" for item in plain.content)
    for name, arguments in (
        ("analyze_spots", {"num_fields": 9, "spot_diagram": True}),
        ("plot_psf_map", {"grid": 3, "kernel_size": 32}),
    ):
        result = asyncio.run(server.call_tool(name, arguments))
        image = next(item for item in result.content if item.type == "image")
        with Image.open(io.BytesIO(base64.b64decode(image.data))) as png:
            assert max(png.size) == 2000  # saved wider at 300 dpi


def test_invalid_optical_results_are_not_reported_as_perfect(tmp_path, monkeypatch):
    """Adapter rejects invalid energy and maps clipped spot radii to unavailable."""
    (tmp_path / "lens.json").write_bytes(
        files("deeplens_mcp").joinpath("examples/singlet.json").read_bytes()
    )
    server = create_server(tmp_path)
    monkeypatch.setattr(
        GeoLens,
        "analysis_spot",
        lambda *args, **kwargs: {
            "field_0": {"rms": 0.0, "radius": 0.0, "throughput": 0.0}
        },
    )
    result = asyncio.run(server.call_tool("analyze_spots", {"lens_path": "lens.json"}))
    payload = result.structured_content
    assert payload["data"]["fields"]["field_0"] == {
        "valid": False,
        "rms_radius_um": None,
        "geometric_radius_um": None,
        "throughput": 0.0,
        "field_angle_deg": 0.0,
    }
    assert payload["warnings"]
    before = set((tmp_path / ".deeplens-mcp").iterdir())
    for invalid in (torch.zeros((8, 8)), torch.full((8, 8), float("nan"))):
        monkeypatch.setattr(
            GeoLens, "psf", lambda *args, value=invalid, **kwargs: value
        )
        with pytest.raises(ToolError, match="No finite PSF energy"):
            asyncio.run(server.call_tool("compute_psf", {"lens_path": "lens.json"}))
    assert set((tmp_path / ".deeplens-mcp").iterdir()) == before


def test_output_directory_cannot_escape_workspace(tmp_path):
    """An existing output symlink is rejected before any artifact is written."""
    (tmp_path / ".deeplens-mcp").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="must not be a symlink"):
        create_server(tmp_path)


@pytest.mark.parametrize(
    "tool", ["compute_mtf", "compute_mtf_fields", "compare_refocus", "compute_psf"]
)
def test_mcp_working_diffraction_limit(close_focus_lens_file, tool):
    """At 1:1 the physical image cone cuts off before 500 lp/mm at 550 nm."""
    server = create_server(close_focus_lens_file.parent)
    options = {"num_rays": 1024, "kernel_size": 32, "object_distance_mm": 40.0}
    if tool != "compute_psf":
        options["frequencies_cycles_per_mm"] = [300.0, 500.0]
    if tool in ("compute_mtf_fields", "compare_refocus"):
        options["wavelengths_nm"] = [550.0]
    else:
        options["wavelength_nm"] = 550.0
    if tool == "compare_refocus":
        options["num_fields"] = 2
    result = asyncio.run(server.call_tool(tool, options)).structured_content["data"]
    working = math.hypot(40, 5) / 10
    if tool == "compute_psf":
        assert result["diffraction_limit"]["airy_radius_um"] == pytest.approx(
            1.22 * 0.55 * working
        )
    elif tool == "compare_refocus":
        rows = [
            r
            for r in result["mtf_with_diffraction"]
            if r["frequency_cycles_per_mm"] == 500.0
        ]
        assert rows and all(r["as_saved"] == 0 and r["refocused"] == 0 for r in rows)
    else:
        rows = [result] if tool == "compute_mtf" else result["rows"]
        assert rows[0]["at_frequencies"][0]["diffraction_limited"] == pytest.approx(
            0.22055574671921824
        )
        assert all(r["at_frequencies"][1]["diffraction_limited"] == 0 for r in rows)


def test_mcp_ftheta_uses_projection_for_angles(tmp_path):
    data = json.loads(Path("datasets/lenses/cellphone/cellphone68deg.json").read_text())
    data["projection"] = "ftheta"
    (tmp_path / "lens.json").write_text(json.dumps(data))
    result = asyncio.run(
        create_server(tmp_path).call_tool(
            "compute_mtf", {"field_angle_deg": 30.0, "num_rays": 1024}
        )
    ).structured_content
    field = result["data"]["field"]
    assert field["object_angle_deg"] == pytest.approx(30.0)
    assert field["relative_field"] == pytest.approx(30.0 / field["full_field_deg"])
    assert field["half_height_angle_deg"] == pytest.approx(
        math.degrees(data["sensor_size"][1] / (2 * data["foclen"])), rel=1e-5
    )


def test_mcp_missing_cone_preserves_geometric_mtf(tmp_path, monkeypatch):
    """No measured cone means no corrected estimate, including in field bounds."""
    (tmp_path / "lens.json").write_bytes(
        Path("datasets/lenses/cellphone/cellphone68deg.json").read_bytes()
    )
    server = create_server(tmp_path)
    original = GeoLens.working_f_number

    def no_cone(*args, **kwargs):
        result = original(*args, **kwargs)
        result["working_f_number"].fill_(float("nan"))
        result["pupil_fraction"].zero_()
        return result

    monkeypatch.setattr(GeoLens, "working_f_number", no_cone)
    args = {
        "relative_fields": [0.0],
        "wavelengths_nm": [550.0],
        "num_rays": 1024,
        "frequencies_cycles_per_mm": [50.0],
    }
    result = asyncio.run(
        server.call_tool("compute_mtf_fields", args)
    ).structured_content
    assert result["metadata"]["diff_limit_model"] == "working"
    row = result["data"]["rows"][0]
    assert row["valid"] and row["diffraction_limit"] is None
    point = row["at_frequencies"][0]
    assert point["tangential"] is not None
    assert point["tangential_with_diffraction"] is None
    assert point["diffraction_limited"] is None
    assert result["data"]["bounds"][0]["with_diffraction"] is None
    assert any("cone" in warning for warning in result["warnings"])

    infinity = asyncio.run(
        server.call_tool("compute_mtf_fields", {**args, "object_distance_mm": 1e9})
    ).structured_content
    assert infinity["metadata"]["diff_limit_model"] == "nominal"
    assert infinity["data"]["bounds"][0]["with_diffraction"] is not None


def test_mcp_distortion_names_the_projection_it_measures_against(tmp_path):
    # Regression: calc_distortion_radial measures against the lens's own
    # projection law, but the summary and plot always named the rectilinear
    # f tan(theta) height and said f-theta lenses read large negative values.
    data = json.loads(Path("datasets/lenses/cellphone/cellphone68deg.json").read_text())
    texts = {}
    for projection in ("rectilinear", "ftheta"):
        data["projection"] = projection
        (tmp_path / "lens.json").write_text(json.dumps(data))
        result = asyncio.run(
            create_server(tmp_path).call_tool(
                "compute_distortion", {"num_fields": 5, "num_rays": 1024}
            )
        ).structured_content
        assert result["metadata"]["distortion_reference"] == projection
        texts[projection] = result["summary"]
    assert "f tan(theta)" in texts["rectilinear"]
    assert "f theta" in texts["ftheta"] and "tan" not in texts["ftheta"]


@pytest.mark.parametrize(
    "mutate, cause",
    [
        (lambda d: d["surfaces"][2].update(type="Sphreic"), "Sphreic"),
        (lambda d: d["surfaces"][2].pop("mat2"), "KeyError"),
    ],
)
def test_mcp_hand_written_prescription_errors_name_their_cause(tmp_path, mutate, cause):
    # Regression: the loader passed only ValueError and NotImplementedError
    # through. An unknown surface type or a missing field reached the agent
    # as "Lens evaluation failed. Check the prescription, ..." and nothing
    # was logged.
    data = json.loads(Path("datasets/lenses/cellphone/cellphone68deg.json").read_text())
    mutate(data)
    (tmp_path / "lens.json").write_text(json.dumps(data))
    with pytest.raises(ToolError, match=f"cannot load this lens: .*{cause}"):
        asyncio.run(create_server(tmp_path).call_tool("inspect_lens", {}))


def test_mcp_starts_from_a_source_checkout_without_package_metadata(
    tmp_path, monkeypatch
):
    # Regression: create_server() called importlib.metadata.version() and
    # raised PackageNotFoundError when deeplens_mcp was run from a checkout
    # on PYTHONPATH instead of an installed package.
    from importlib.metadata import PackageNotFoundError

    import deeplens_mcp.server as server_module

    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(server_module, "version", missing)
    (tmp_path / "lens.json").write_bytes(
        Path("datasets/lenses/cellphone/cellphone68deg.json").read_bytes()
    )
    result = asyncio.run(
        server_module.create_server(tmp_path).call_tool("inspect_lens", {})
    ).structured_content
    assert result["metadata"]["deeplens_version"] == "unknown (source checkout)"


def test_mcp_written_copies_keep_assumed_sensor_fields_unstated(tmp_path):
    # Regression: inspect_lens and compare_refocus wrote their JSON copies
    # with the 2000 x 2000 resolution DeepLens had assumed. Measuring the
    # copy, as the summary invites, then reported no assumed sensor field,
    # so Nyquist and MTF results looked defined by the file.
    data = json.loads(Path("datasets/lenses/cellphone/cellphone68deg.json").read_text())
    assert "sensor_res" not in data
    (tmp_path / "lens.json").write_text(json.dumps(data))
    server = create_server(tmp_path)
    first = asyncio.run(server.call_tool("inspect_lens", {})).structured_content
    assert first["metadata"]["assumed_sensor_fields"] == ["sensor_res"]
    refocus = asyncio.run(
        server.call_tool(
            "compare_refocus",
            {"num_fields": 2, "wavelengths_nm": [550.0], "num_rays": 1024},
        )
    ).structured_content
    for path in (
        first["artifacts"]["lens_json"],
        refocus["artifacts"]["refocused_lens_json"],
    ):
        copy = asyncio.run(
            server.call_tool("inspect_lens", {"lens_path": path})
        ).structured_content
        assert copy["metadata"]["assumed_sensor_fields"] == ["sensor_res"]
        assert copy["data"]["sensor_nyquist_cycles_per_mm"] == pytest.approx(
            first["data"]["sensor_nyquist_cycles_per_mm"]
        )
