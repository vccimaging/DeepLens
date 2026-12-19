"""Generate bounded, renderer-independent camera-ray bundles through a real lens."""

import math

import numpy as np
import torch

MAX_CAMERA_RAYS = 65536


def camera_tile(resolution_px, tile_px, samples_per_pixel):
    """Resolve a raster tile and reject an out-of-frame or oversized request."""
    width, height = resolution_px
    x, y, w, h = tile_px if tile_px is not None else (0, 0, width, height)
    if x < 0 or y < 0 or w < 1 or h < 1 or x + w > width or y + h > height:
        raise ValueError(
            "tile_px must be a nonempty [x, y, width, height] inside the raster."
        )
    if w * h * samples_per_pixel > MAX_CAMERA_RAYS:
        raise ValueError(
            "Request exceeds 65536 rays; use smaller tiles or fewer samples per pixel."
        )
    return x, y, w, h


def raster_samples(resolution_px, tile_px, samples_per_pixel, seed, subpixel):
    """Sample a tile with the same pixel/pupil samples regardless of tile partition."""
    width, _ = resolution_px
    x, y, w, h = tile_px
    # Philox emits four 64-bit values per counter: two film and two pupil samples.
    # Advancing to each full-raster row avoids allocating any pixels outside the tile.
    samples = np.empty((h, w, samples_per_pixel, 4), dtype=np.float64)
    for row in range(h):
        rng = np.random.Generator(
            np.random.Philox(seed, counter=((y + row) * width + x) * samples_per_pixel)
        )
        samples[row] = rng.random((w, samples_per_pixel, 4))
    xx, yy = np.meshgrid(np.arange(x, x + w), np.arange(y, y + h))
    pixels = np.stack((xx, yy), axis=-1)
    pixels = np.repeat(pixels[:, :, None, :], samples_per_pixel, axis=2)
    raster = pixels + (samples[..., :2] if subpixel else 0.5)
    indices = np.broadcast_to(np.arange(samples_per_pixel), (h, w, samples_per_pixel))
    return (
        pixels.reshape(-1, 2),
        raster.reshape(-1, 2),
        indices.ravel(),
        samples[..., 2:].reshape(-1, 2),
    )


@torch.no_grad()
def trace_camera_bundle(
    lens,
    *,
    sensor_size_mm,
    resolution_px,
    focus_distance_mm,
    wavelength_nm,
    tile_px,
    samples_per_pixel,
    seed,
    subpixel,
    pupil_scale,
):
    """Return arrays and metadata for camera paths before renderer extrinsics.

    Uses the fitted circular exit pupil as a sampling proposal. Weights estimate
    pixel-averaged irradiance for lossless geometric optics in air. They include
    clipping and the pupil-area/cosine factor, not coatings or sensor response.
    """
    tile_px = camera_tile(resolution_px, tile_px, samples_per_pixel)
    if lens.surfaces[-1].mat2.name != "air":
        raise ValueError(
            "Camera-ray export currently requires air between the last surface and sensor."
        )
    # Pupil fitting uses the sensor diagonal, so the renderer's active sensor
    # must replace the prescription's nominal sensor before fitting and focus.
    # Lens.set_sensor assumes square pixels; only the physical-point sampler is
    # used here, with independent raster pitches below. The legacy scalar pitch
    # is kept consistent with X and is never used for exported camera samples.
    lens.sensor_size = tuple(sensor_size_mm)
    lens.sensor_res = tuple(resolution_px)
    lens.r_sensor = math.hypot(*sensor_size_mm) / 2
    lens.pixel_size = sensor_size_mm[0] / resolution_px[0]
    # Refocus consumes random rays; it must not vary with tile, sample seed, or wavelength.
    torch.manual_seed(0)
    lens.post_computation()
    if focus_distance_mm is not None:
        lens.obj_depth = -focus_distance_mm
    try:
        lens.refocus(float("inf") if focus_distance_mm is None else -focus_distance_mm)
    except (AssertionError, ValueError, RuntimeError):
        raise ValueError(
            "The requested focus has no usable sensor plane for this lens."
        ) from None
    sensor_z = float(lens.d_sensor)
    if not math.isfinite(sensor_z) or sensor_z <= float(lens.surf_d(-1)):
        raise ValueError("Refocus must leave the sensor behind the final lens surface.")
    pupil_z, pupil_radius = map(float, lens.get_exit_pupil())
    pupil_radius *= pupil_scale
    if (
        not all(math.isfinite(v) for v in (pupil_z, pupil_radius))
        or pupil_radius <= 0
        or pupil_z >= sensor_z
    ):
        raise ValueError(
            "A finite positive exit pupil in front of the sensor is required."
        )

    pixels, raster, indices, pupil_uv = raster_samples(
        resolution_px, tile_px, samples_per_pixel, seed, subpixel
    )
    width, height = resolution_px
    sensor_w, sensor_h = sensor_size_mm
    # Rotate the physical sensor 180 degrees relative to display raster: the real
    # lens then produces an upright image (+X right, +Y up, camera looks toward -Z).
    sensor_xy = np.column_stack(
        (
            (0.5 - raster[:, 0] / width) * sensor_w,
            (raster[:, 1] / height - 0.5) * sensor_h,
        )
    )
    rays = lens.sample_sensor_points(
        sensor_xy,
        wvln=wavelength_nm / 1000,
        pupil_samples=pupil_uv,
        pupil_scale=pupil_scale,
    )
    area = math.pi * pupil_radius**2
    weights = area * rays.d[..., 2].abs() ** 4 / (sensor_z - pupil_z) ** 2
    rays = lens.trace2obj(rays)
    lengths = torch.linalg.vector_norm(rays.d, dim=-1)
    valid = (
        (rays.is_valid > 0)
        & torch.isfinite(rays.o).all(-1)
        & torch.isfinite(rays.d).all(-1)
        & torch.isfinite(weights)
        & (weights >= 0)
        & (lengths > 0)
        & (rays.d[..., 2] < 0)
    )
    # Keep every attempted slot. Invalid rays carry finite zero placeholders and
    # zero weight; callers must skip them, not resample or normalize them away.
    origins = torch.where(valid[..., None], rays.o, 0)
    directions = torch.where(
        valid[..., None], rays.d / lengths.clamp_min(1e-30)[..., None], 0
    )
    weights = torch.where(valid, weights, 0)
    arrays = {
        "origins_mm": origins.cpu().numpy(),
        "directions": directions.cpu().numpy(),
        "valid": valid.cpu().numpy(),
        "weights": weights.cpu().numpy(),
        "pixel_xy": pixels,
        "sample_index": indices,
        "raster_xy_px": raster,
    }
    metadata = {
        "contract_version": "deeplens.camera_rays.v1",
        "coordinate_frame": "+X right, +Y up, -Z toward scene; origin at first lens vertex",
        "origins_reference": "actual object-side lens surface intersections, in mm",
        "extrinsics_applied": False,
        "raster_convention": "top-left origin, x right, y down; centers at (x+0.5,y+0.5)",
        "array_order": "tile row, tile column, sample; invalid samples retained",
        "sensor_size_mm": list(sensor_size_mm),
        "resolution_px": list(resolution_px),
        "pixel_pitch_mm": [sensor_w / width, sensor_h / height],
        "tile_px": list(tile_px),
        "samples_per_pixel": samples_per_pixel,
        "wavelength_nm": wavelength_nm,
        "focus_distance_mm": focus_distance_mm,
        "focus_reference": "positive axial distance from first vertex; null is infinity",
        "focus_method": "sensor translation using on-axis primary-wavelength ray intersections",
        "focus_wavelength_nm": lens.primary_wvln * 1000,
        "focus_seed": 0,
        "sensor_z_mm": sensor_z,
        "pupil_center_z_mm": pupil_z,
        "pupil_radius_mm": pupil_radius,
        "pupil_scale": pupil_scale,
        "pupil_area_pdf_per_mm2": 1 / area,
        "weight_convention": "valid * pupil_area_mm2 * abs(sensor_direction_z)^4 / sensor_pupil_distance_mm^2",
        "accumulation": "sum(weights * scene_radiance) / attempted_samples_per_pixel",
        "sampling": "Philox four uniforms per full-raster pixel/sample; invariant under tiling",
        "seed": seed,
        "subpixel": subpixel,
    }
    return arrays, metadata
