"""Continue DeepLens camera rays in Blender with a diagnostic normal render.

Run with Blender's Python, e.g. ``blender scene.blend --background --python
examples/blender_camera_rays.py -- --bundle rays.npz --output normals.exr
--meters-per-unit 1``. This evaluates geometry, not Cycles materials or lighting.
"""

import argparse
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import bpy
import numpy as np
from mathutils import Vector


def camera_context(meters_per_unit):
    """Read a rigid camera pose and explicit physical scene scale."""
    scene = bpy.context.scene
    camera = scene.camera
    if camera is None:
        raise ValueError("The scene needs an active camera.")
    matrix = np.asarray(camera.matrix_world, dtype=float)
    rotation = matrix[:3, :3]
    if (
        not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6)
    ):
        raise ValueError(
            "Camera matrix_world must be rigid: no scale, shear or reflection."
        )
    if meters_per_unit is None:
        if scene.unit_settings.system == "NONE":
            raise ValueError(
                "Specify --meters-per-unit for a scene without physical units."
            )
        meters_per_unit = scene.unit_settings.scale_length
    if not np.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError("meters_per_unit must be finite and positive.")
    return scene, camera, matrix, meters_per_unit


def describe_camera(scene, camera, meters_per_unit, wavelength_nm, focus_infinity):
    """Resolve Blender sensor fit, output dimensions and axial focus distance."""
    render, data = scene.render, camera.data
    if data.type != "PERSP":
        raise ValueError("Camera description requires a perspective Blender camera.")
    if render.use_border or data.shift_x != 0 or data.shift_y != 0:
        raise ValueError(
            "Disable render borders and camera shift; use MCP tile_px for tiles."
        )
    width = max(1, render.resolution_x * render.resolution_percentage // 100)
    height = max(1, render.resolution_y * render.resolution_percentage // 100)
    xratio, yratio = width * render.pixel_aspect_x, height * render.pixel_aspect_y
    horizontal = data.sensor_fit == "HORIZONTAL" or (
        data.sensor_fit == "AUTO" and xratio > yratio
    )
    sensor = data.sensor_height if data.sensor_fit == "VERTICAL" else data.sensor_width
    sensor_size = (
        [sensor, sensor * yratio / xratio]
        if horizontal
        else [sensor * xratio / yratio, sensor]
    )
    focus = None
    if not focus_infinity:
        focus = data.dof.focus_distance
        if data.dof.focus_object:
            if data.dof.focus_subtarget:
                raise ValueError(
                    "Bone focus targets are unsupported; use numeric focus distance."
                )
            delta = (
                data.dof.focus_object.matrix_world.translation
                - camera.matrix_world.translation
            )
            focus = -delta.dot(camera.matrix_world.to_3x3().col[2])
        focus *= meters_per_unit * 1000
        if not np.isfinite(focus) or focus <= 0:
            raise ValueError(
                "Focus must be in front of the camera; use --focus-infinity for infinity."
            )
    if not np.isfinite(wavelength_nm) or not 100 < wavelength_nm < 10000:
        raise ValueError("wavelength_nm must be finite and between 100 and 10000.")
    return dict(
        sensor_size_mm=sensor_size,
        resolution_px=[width, height],
        focus_distance_mm=focus,
        wavelength_nm=wavelength_nm,
    )


def load_bundle(path):
    """Read and check one locally generated, bounded DeepLens ray bundle."""
    names = (
        "origins_mm",
        "directions",
        "valid",
        "weights",
        "pixel_xy",
        "sample_index",
        "raster_xy_px",
    )
    if Path(path).stat().st_size > 16 * 1024**2:
        raise ValueError("Camera bundle exceeds 16 MiB.")
    with ZipFile(path) as archive:
        members = archive.infolist()
        if (
            len(members) != 8
            or {member.filename for member in members}
            != {name + ".npy" for name in (*names, "metadata_json")}
            or sum(member.file_size for member in members) > 16 * 1024**2
        ):
            raise ValueError("Expected eight camera arrays totalling at most 16 MiB.")
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata_json"].item())
        arrays = {name: archive[name] for name in names}
    if (
        not isinstance(metadata, dict)
        or metadata.get("contract_version") != "deeplens.camera_rays.v1"
    ):
        raise ValueError("Unsupported camera-ray contract.")
    resolution = np.asarray(metadata["resolution_px"])
    tile = np.asarray(metadata["tile_px"])
    spp = metadata["samples_per_pixel"]
    if (
        resolution.shape != (2,)
        or resolution.dtype.kind not in "iu"
        or (resolution < 1).any()
        or (resolution > 65536).any()
        or tile.shape != (4,)
        or tile.dtype.kind not in "iu"
        or (tile[:2] < 0).any()
        or (tile[2:] < 1).any()
        or (tile[:2] + tile[2:] > resolution).any()
        or type(spp) is not int
        or not 1 <= spp <= 256
    ):
        raise ValueError("Invalid resolution, tile or sample count.")
    x, y, width, height = tile.tolist()
    count = width * height * spp
    if not 1 <= count <= 65536:
        raise ValueError("Expected at most 65536 rays per bundle.")
    for name, array in arrays.items():
        components = (
            3
            if name in ("origins_mm", "directions")
            else (2 if name in ("pixel_xy", "raster_xy_px") else None)
        )
        shape = (count, components) if components else (count,)
        if (
            array.shape != shape
            or array.dtype.kind not in "biuf"
            or not np.isfinite(array).all()
        ):
            raise ValueError(f"Invalid shape, dtype or nonfinite values in {name}.")
    valid, weights = arrays["valid"], arrays["weights"]
    if valid.dtype.kind != "b" or (weights < 0).any() or (weights[~valid] != 0).any():
        raise ValueError(
            "Expected boolean validity and nonnegative weights, zero for invalid rays."
        )
    if not np.allclose(
        np.linalg.norm(arrays["directions"][valid], axis=1), 1, atol=1e-6
    ):
        raise ValueError("Valid ray directions must have unit length.")
    pixels = np.indices((height, width)).transpose(1, 2, 0)[..., ::-1] + [x, y]
    expected = np.repeat(pixels.reshape(-1, 2), spp, axis=0)
    if (
        arrays["pixel_xy"].dtype.kind not in "iu"
        or arrays["sample_index"].dtype.kind not in "iu"
        or not np.array_equal(arrays["pixel_xy"], expected)
        or not np.array_equal(
            arrays["sample_index"], np.tile(np.arange(spp), width * height)
        )
        or not np.array_equal(np.floor(arrays["raster_xy_px"]), expected)
    ):
        raise ValueError(
            "Ray mapping must use top-left raster, row/column/sample order."
        )
    return metadata, arrays


def render_bundle(scene, matrix, meters_per_unit, metadata, rays, output):
    """Write a linear EXR of weighted world normals without changing the scene."""
    output = Path(output).resolve()
    if output.suffix.lower() != ".exr" or output.exists():
        raise ValueError("Choose a new .exr output path; existing files are preserved.")
    _, _, width, height = metadata["tile_px"]
    spp = metadata["samples_per_pixel"]
    rotation = matrix[:3, :3]
    origins = (
        rays["origins_mm"] * (0.001 / meters_per_unit) @ rotation.T + matrix[:3, 3]
    )
    directions = rays["directions"] @ rotation.T
    colors = np.zeros((len(origins), 3), dtype=np.float64)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    # ponytail: serial diagnostic casts; use a renderer camera plugin for production throughput.
    for index in np.flatnonzero(rays["valid"]):
        hit, _, normal, _, _, _ = scene.ray_cast(
            depsgraph, Vector(origins[index]), Vector(directions[index]).normalized()
        )
        if hit:
            colors[index] = (np.asarray(normal) + 1) * 0.5 * rays["weights"][index]
    rgb = colors.reshape(height, width, spp, 3).sum(axis=2) / spp
    rgba = np.concatenate((rgb, np.ones((height, width, 1))), axis=2)
    image = bpy.data.images.new(
        "DeepLens ray diagnostic", width, height, float_buffer=True
    )
    try:
        image.colorspace_settings.name = "Linear Rec.709"
        image.pixels.foreach_set(
            np.ascontiguousarray(rgba[::-1], dtype=np.float32).ravel()
        )
        image.filepath_raw, image.file_format = str(output), "OPEN_EXR"
        image.save()
    finally:
        bpy.data.images.remove(image)
    print(
        json.dumps(
            {
                "output": str(output),
                "tile_px": metadata["tile_px"],
                "valid_rays": int(rays["valid"].sum()),
                "rays": len(origins),
            }
        )
    )


def main():
    """Describe the active camera or render one exported ray bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--describe-camera", action="store_true")
    parser.add_argument("--meters-per-unit", type=float)
    parser.add_argument("--wavelength-nm", type=float, default=550)
    parser.add_argument("--focus-infinity", action="store_true")
    args = parser.parse_args(
        sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    )
    scene, camera, matrix, scale = camera_context(args.meters_per_unit)
    if args.describe_camera:
        print(
            json.dumps(
                describe_camera(
                    scene, camera, scale, args.wavelength_nm, args.focus_infinity
                ),
                indent=2,
            )
        )
    else:
        if args.bundle is None or args.output is None:
            parser.error("provide --bundle and --output, or --describe-camera")
        metadata, rays = load_bundle(args.bundle)
        render_bundle(scene, matrix, scale, metadata, rays, args.output)


if __name__ == "__main__":
    main()
