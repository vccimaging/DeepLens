"""Run with Blender --background --factory-startup --python-exit-code 1 --python this_file.

Checks sensor extraction and continued world-ray integration on the factory cube.
"""

import json
import math
import runpy
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix


def main():
    """Check camera pose, millimetre conversion, invalid weights and output safety."""
    module = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples/blender_camera_rays.py")
    )
    scene = bpy.context.scene
    camera = scene.camera
    camera.matrix_world = Matrix.Translation((5, 0, 0)) @ Matrix.Rotation(
        math.pi / 2, 4, "Y"
    )
    bpy.context.view_layer.update()
    scene, camera, pose, scale = module["camera_context"](1)
    description = module["describe_camera"](scene, camera, scale, 550, False)
    assert description["sensor_size_mm"] == [36, 20.25]
    assert description["focus_distance_mm"] == 10000
    scene.render.resolution_x, scene.render.resolution_y = 100, 200
    scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = 2, 1
    camera.data.sensor_fit = "AUTO"
    assert module["describe_camera"](scene, camera, scale, 550, True)[
        "sensor_size_mm"
    ] == [36, 36]
    camera.data.sensor_fit = "VERTICAL"
    assert module["describe_camera"](scene, camera, scale, 550, True)[
        "sensor_size_mm"
    ] == [24, 24]
    metadata = dict(
        contract_version="deeplens.camera_rays.v1",
        resolution_px=[1, 1],
        tile_px=[0, 0, 1, 1],
        samples_per_pixel=2,
    )
    arrays = dict(
        origins_mm=np.array([[0.0, 0.0, -1000.0], [0.0, 0.0, 0.0]]),
        directions=np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0]]),
        valid=np.array([True, False]),
        weights=np.array([0.25, 0.0]),
        pixel_xy=np.zeros((2, 2), dtype=int),
        sample_index=np.arange(2),
        raster_xy_px=np.full((2, 2), 0.5),
        metadata_json=json.dumps(metadata),
    )
    with tempfile.TemporaryDirectory(prefix="deeplens-blender-check-") as directory:
        bundle, output = Path(directory) / "rays.npz", Path(directory) / "normal.exr"
        np.savez(bundle, **arrays)
        meta, rays = module["load_bundle"](bundle)
        module["render_bundle"](scene, pose, scale, meta, rays, output)
        image = bpy.data.images.load(str(output))
        # Local -Z becomes world -X. The ray starts at x=4 m after converting
        # -1000 mm, hits the +X cube face, and divides by both attempted samples.
        np.testing.assert_allclose(image.pixels[:3], [0.125, 0.0625, 0.0625], atol=1e-5)
        bpy.data.images.remove(image)
        try:
            module["render_bundle"](scene, pose, scale, meta, rays, output)
        except ValueError:
            pass
        else:
            raise AssertionError("Existing output was overwritten")
        arrays["directions"][0, 2] = -2
        np.savez(bundle, **arrays)
        try:
            module["load_bundle"](bundle)
        except ValueError:
            pass
        else:
            raise AssertionError("Nonunit direction was accepted")
    camera.scale = (2, 1, 1)
    bpy.context.view_layer.update()
    try:
        module["camera_context"](1)
    except ValueError:
        pass
    else:
        raise AssertionError("Scaled camera was accepted")
    print("BLENDER_CAMERA_BRIDGE_CHECK_PASSED")


if __name__ == "__main__":
    main()
