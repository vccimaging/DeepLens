# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Geometric distortion, lateral color, and image mappings."""

import math

import numpy as np
import torch

from ..config import (
    GEO_GRID,
    SPP_CALC,
    SPP_PSF,
)
from ..light import Ray
from ..projection import (
    ideal_image_xy,
    image_height_ratio,
    normalize_projection,
    object_slopes,
)


@torch.no_grad()
def distortion_ftan(
    self,
    wvln_list=None,
    grid_wvln=None,
    num_points=64,
    num_grid=16,
    depth=None,
    projection=None,
):
    """Return F-Tan or F-Theta distortion relative to the near-axis scale.

    Args:
        wvln_list: Wavelengths in µm, defaulting to the primary.
        grid_wvln: Wavelength of the two-dimensional grid in µm.
        num_points: Number of meridional angles.
        num_grid: Number of grid samples along either sensor axis.
        depth: Object coordinate in mm, negative or infinite.
        projection: Optional per-call override of the ideal image mapping.

    Returns:
        Dictionary of field angles in degrees, distortion curves in percent
        keyed by wavelength, ideal and actual grid points in sensor half-size
        units, and radial grid distortion in percent. Lost rays give NaN.
        The reference ray passes through the entrance-pupil center. Its
        image at 1% field sets the near-axis scale for each wavelength.
    """
    mode = normalize_projection(self.projection if projection is None else projection)
    depth = float(self.obj_depth if depth is None else depth)
    if not (math.isinf(depth) or depth < 0):
        raise ValueError("Object depth must be negative or infinite.")
    if num_points < 2 or num_grid < 2:
        raise ValueError("Require at least two samples for each distortion axis.")
    wavelengths = [self.primary_wvln] if wvln_list is None else list(wvln_list)
    grid_wvln = self.primary_wvln if grid_wvln is None else grid_wvln
    z, _ = self.get_entrance_pupil()
    if depth == z:
        raise ValueError("Field undefined in entrance pupil plane.")

    def hits(slopes, wavelength):
        d = torch.cat((slopes, torch.ones_like(slopes[:, :1])), dim=-1)
        o = torch.zeros_like(d)
        o[:, 2] = z
        # The image-side reference is a signed intercept at the sensor.
        ray = self.trace2sensor(Ray(o - d * (z + 1), d, wavelength, device=self.device))
        return torch.where(ray.is_valid[:, None] > 0, ray.o[:, :2], torch.nan)

    upper = min(89.0, abs(math.degrees(float(self.rfov))))
    angles = torch.linspace(0, upper, num_points, device=self.device, dtype=self.dtype)
    theta = angles.deg2rad()
    para = theta.new_tensor(math.radians(0.01 * max(upper, 0.1)))
    y = torch.cat((para[None], theta)).tan()
    slopes = torch.stack((torch.zeros_like(y), y), -1)
    curves = {}
    for wavelength in dict.fromkeys([*wavelengths, grid_wvln]):
        positions = hits(slopes, wavelength)
        scale = positions[0, 1] / para.tan()
        if wavelength == grid_wvln:
            grid_scale = scale
        if wavelength in wavelengths:
            ref = (scale * image_height_ratio(theta, mode)).abs()
            pct = 100 * (positions[1:].norm(dim=-1) / ref - 1)
            if scale.isfinite() and scale != 0:
                pct[0] = 0.0
            curves[wavelength] = pct.cpu().numpy()
    axis = torch.linspace(-1, 1, num_grid, device=self.device, dtype=self.dtype)
    ideal = torch.stack(torch.meshgrid(axis, axis.flip(0), indexing="xy"), -1).reshape(
        -1, 2
    )
    half = ideal.new_tensor(self.sensor_size) / 2
    xy = ideal * half
    ok = torch.full_like(xy[:, 0], True, dtype=torch.bool)
    if mode == "ftheta":
        ok &= xy.norm(dim=-1) <= math.radians(89) * grid_scale.abs()
    if grid_scale.isfinite() and grid_scale != 0:
        origins = object_slopes(torch.where(ok[:, None], xy, 0.0), grid_scale, mode)
        actual = hits(origins, grid_wvln)
        actual[~ok] = torch.nan
    else:
        actual = torch.full_like(xy, torch.nan)
    pct = 100 * (actual.norm(dim=-1) / xy.norm(dim=-1) - 1)
    pct[xy.norm(dim=-1) == 0] = torch.nan
    values = pct[pct.isfinite()]
    return dict(
        fov_deg=angles.cpu().numpy(),
        curves=curves,
        num_grid=num_grid,
        grid_wvln=grid_wvln,
        ideal=ideal.cpu().numpy(),
        actual=(actual / half).cpu().numpy(),
        grid_pct=pct.cpu().numpy(),
        max_pct=float(values[values.abs().argmax()]) if values.numel() else math.nan,
        projection=mode,
    )


@torch.no_grad()
def calc_distortion_radial(
    self,
    num_points=GEO_GRID,
    wvln=None,
    plane="meridional",
    num_rays=SPP_CALC,
):
    """Compute fractional distortion at evenly-spaced field angles along the meridional direction.

    Distortion is defined as ``(h_actual - h_ideal) / h_ideal``, where
    ``h_ideal = f * tan(theta)`` or ``f * theta`` (F-Theta) and ``h_actual``
    is the chief-ray image height on the sensor.  A positive value means
    pincushion distortion; negative means barrel distortion.

    This is the computational counterpart to ``draw_spot_radial``: it
    samples ``num_points`` field angles uniformly from 0 to ``self.rfov``
    and returns both the sampled angles and the corresponding distortion
    values, making it easy to pair with other radial evaluation functions.

    Algorithm:
        1. Derive ``rfov_deg`` from ``self.rfov`` (radians → degrees).
        2. Sample ``num_points`` field angles uniformly in
           ``[0, rfov_deg]``.  The on-axis value is the limit as the
           angle goes to 0, extrapolated from helper angles at 5% and
           10% of the field (distortion is even in the angle,
           ``D ~ D0 + a theta^2``).
        3. Compute ideal image heights from the selected projection.
        4. Compute the physical-stop chief ray at the sensor via
           ``calc_chief_ray(fov=...)``.
        5. Extract ``h_actual`` from the appropriate transverse coordinate
           (x for sagittal, y for meridional).
        6. Return ``(h_actual - h_ideal) / h_ideal``.

    Measuring the on-axis point at a tiny angle instead would divide the
    chief-ray sampling error by a near-zero ideal height, so its value
    swung by percent between calls while the other samples were stable.

    Args:
        num_points (int): Number of evenly-spaced field-angle samples from
            on-axis (0°) to full-field (``self.rfov``).
            Defaults to ``GEO_GRID``.
        wvln (float): Wavelength in µm. When ``None`` (default), falls
            back to ``self.primary_wvln``.
        plane (str): ``'meridional'`` (y-axis) or ``'sagittal'`` (x-axis).
            Defaults to ``'meridional'``.
        num_rays (int): Pupil samples per field angle for chief-ray
            selection. The chief-ray residual (and hence the distortion
            noise floor, amplified at small field angles by the small
            ideal image height) scales as ``~1/sqrt(num_rays)``.
            Defaults to ``SPP_CALC``.

    Returns:
        rfov_samples (np.ndarray): Field angles in degrees, shape
            ``[num_points]``.
        distortions (np.ndarray): Fractional distortion at each angle, shape
            ``[num_points]``.  Dimensionless (multiply by 100 for
            percent). Clipped chief rays have NaN distortion. The on-axis
            estimate is unavailable if either helper ray is clipped.
    """
    wvln = self.primary_wvln if wvln is None else wvln
    rfov_deg = self.rfov * 180 / torch.pi

    # Sample field angles uniformly from 0 to rfov_deg.
    # For the on-axis point (FOV=0), distortion is 0/0. Its limit may be
    # non-zero when the sensor is not at the paraxial focus.
    rfov_samples = torch.linspace(0, rfov_deg, num_points, dtype=self.dtype)
    on_axis = rfov_samples == 0
    if float(rfov_deg) <= 0:
        return rfov_samples.numpy(), np.zeros(num_points)
    # Two helper angles near the axis (5% and 10% of the field) for the
    # on-axis limit, traced together with the requested off-axis samples.
    helpers = rfov_samples.new_tensor([0.05, 0.1]) * float(rfov_deg)
    rfov_compute = torch.cat((rfov_samples[~on_axis], helpers))

    eff_foclen = float(self.foclen)
    ideal_imgh = eff_foclen * self.image_height_ratio(rfov_compute.deg2rad()).numpy()

    # Actual image height from the physical-stop chief ray at the sensor.
    if plane == "sagittal":
        axis = 0
    elif plane == "meridional":
        axis = 1
    else:
        raise ValueError(f"Invalid plane: {plane}")
    chief_ray = self.calc_chief_ray(
        fov=rfov_compute, plane=plane, wvln=wvln, num_rays=num_rays
    )
    actual_imgh = chief_ray.o[..., 0, axis].abs().cpu().numpy()
    computed = (actual_imgh - ideal_imgh) / ideal_imgh
    valid = chief_ray.is_valid[..., 0].cpu().numpy() > 0
    computed[~valid | ~np.isfinite(computed)] = np.nan

    # Distortion is even in theta, D(theta) ~ D0 + a theta^2: extrapolate
    # the on-axis limit from the two helper angles.
    (d1, d2), (t1, t2) = computed[-2:], np.radians(helpers.numpy()) ** 2
    d0 = (d1 * t2 - d2 * t1) / (t2 - t1)
    distortions = np.full(num_points, d0)
    distortions[~on_axis.numpy()] = computed[:-2]

    return rfov_samples.numpy(), distortions


@torch.no_grad()
def calc_distortion_map(self, num_grid=16, depth=None, wvln=None):
    """Compute a 2-D distortion grid mapping ideal to actual image positions.

    For each cell in a ``num_grid × num_grid`` field grid, rays are traced
    to the sensor and the physical-stop chief-ray position is extracted
    (fields without a valid chief ray fall back to the bundle centroid).
    The position is then normalized to ``[-1, 1]`` sensor coordinates,
    producing a map that shows how each ideal image point is displaced by
    lens distortion.

    This map can be used with ``torch.nn.functional.grid_sample`` to warp
    or unwarp rendered images.

    Args:
        num_grid (int): Grid resolution along each axis. Defaults to 16.
        depth (float): Object distance in mm. When ``None`` (default),
            falls back to ``self.obj_depth``.
        wvln (float): Wavelength in µm. When ``None`` (default), falls
            back to ``self.primary_wvln``.

    Returns:
        distortion_grid (torch.Tensor): Distortion grid with shape
            ``[grid_h, grid_w, 2]``. Each entry ``(x, y)`` is in
            normalized sensor coordinates ``[-1, 1]``, representing the
            actual chief-ray image position for the corresponding ideal
            grid position.
    """
    wvln = self.primary_wvln if wvln is None else wvln
    depth = self.obj_depth if depth is None else depth
    # Sample and trace rays, shape (grid_size, grid_size, num_rays, 3)
    ray = self.sample_grid_rays(
        depth=depth, num_grid=num_grid, wvln=wvln, uniform_fov=False
    )
    ray = self.trace2sensor(ray)

    # Reference position per cell, shape (grid_size, grid_size, 2): the
    # physical-stop chief ray (centroid fallback for invalid fields).
    # Normalize each axis by its own half-extent so non-square sensors
    # map correctly to [-1, 1]: x by sensor_size[0] (width, W),
    # y by sensor_size[1] (height, H).  Sign is flipped on both axes to
    # undo image inversion, matching ``distortion_center``.
    sensor_w, sensor_h = self.sensor_size
    ray_xy = -self._chief_or_centroid_xy(ray)
    x_dist = ray_xy[..., 0] / (sensor_w / 2)
    y_dist = ray_xy[..., 1] / (sensor_h / 2)
    distortion_grid = torch.stack((x_dist, y_dist), dim=-1)
    return distortion_grid


@torch.no_grad()
def calc_inv_distortion_map(self, num_grid=16, depth=None, wvln=None):
    """Compute a grid for applying lens distortion with ``grid_sample``.

    For each point on the distorted sensor grid, backward rays are traced
    through the lens to the target object-depth plane. The traced object
    intersections are converted to normalized ideal image coordinates.
    Passing this grid to ``torch.nn.functional.grid_sample`` samples an
    undistorted image and produces a distorted image.

    Args:
        num_grid (int or tuple): Grid resolution. If a tuple is supplied,
            it is interpreted as ``(grid_w, grid_h)``.
        depth (float): Object distance in mm. When ``None`` (default),
            falls back to ``self.obj_depth``.
        wvln (float): Wavelength in µm. When ``None`` (default), falls
            back to ``self.primary_wvln``.

    Returns:
        inv_distortion_grid (torch.Tensor): Inverse distortion grid with
            shape ``[grid_h, grid_w, 2]`` in ``grid_sample`` coordinates.
    """
    wvln = self.primary_wvln if wvln is None else wvln
    depth = self.obj_depth if depth is None else depth
    if isinstance(num_grid, int):
        num_grid = (num_grid, num_grid)

    grid_w, grid_h = num_grid
    sensor_w, sensor_h = self.sensor_size
    device = self.device

    # Convert grid_sample output coordinates to physical sensor positions.
    # Distortion maps use negated sensor positions as image coordinates.
    x, y = torch.meshgrid(
        torch.linspace(
            sensor_w / 2, -sensor_w / 2, grid_w, device=device, dtype=self.dtype
        ),
        torch.linspace(
            sensor_h / 2, -sensor_h / 2, grid_h, device=device, dtype=self.dtype
        ),
        indexing="xy",
    )
    z = torch.full_like(x, self.d_sensor.item())

    pupilz, pupilr = self.get_exit_pupil()
    ray_o2 = self.sample_circle(r=pupilr, z=pupilz, shape=(grid_h, grid_w, SPP_CALC))
    ray_o = torch.stack((x, y, z), dim=-1).unsqueeze(2).repeat(1, 1, SPP_CALC, 1)
    ray = Ray(ray_o, ray_o2 - ray_o, wvln, device=device)

    ray = self.trace2obj(ray)
    ray = ray.prop_to(depth)
    # Backward tracing stamps stop weights at the aperture, so the chief
    # backward ray (through the stop centre) gives the object point whose
    # forward chief ray lands on this sensor cell — the exact inverse of
    # the forward distortion map. Centroid fallback for invalid fields.
    point_obj = self._chief_or_centroid_xy(ray)

    ideal = ideal_image_xy(
        -point_obj[..., 0] / depth,
        -point_obj[..., 1] / depth,
        self.foclen,
        self.projection,
    )
    return ideal / (ideal.new_tensor((sensor_w, sensor_h)) / 2)


def distortion_center(self, points):
    """Compute the distorted image position for arbitrary normalized object points.

    Given object points in normalized coordinates, this method converts them
    to physical object-space positions, traces rays from each point through
    the lens, and returns the physical-stop chief-ray position on the sensor
    (bundle-centroid fallback for fields without a valid chief ray) in
    normalized ``[-1, 1]`` coordinates.  This is the inverse mapping needed
    for distortion correction (unwarping).

    Algorithm:
        1. Convert normalized ``(x, y)`` ∈ [-1, 1] to physical object-space
           positions using ``self.calc_scale(depth)`` and ``self.sensor_size``.
        2. ``self.sample_from_points()`` generates rays from each point.
        3. ``self.trace2sensor()`` propagates rays.
        4. Extract the chief-ray position and normalize back to ``[-1, 1]``.

    Args:
        points (torch.Tensor): Normalized point source positions with shape
            ``[N, 3]`` or ``[..., 3]``.  ``x, y`` ∈ [-1, 1] encode the
            field position; ``z`` ∈ (-∞, 0] is the object depth in mm.

    Returns:
        distortion_center (torch.Tensor): Normalized distortion centroid
            positions with shape ``[N, 2]`` or ``[..., 2]``.
            ``x, y`` ∈ [-1, 1].
    """
    sensor_w, sensor_h = self.sensor_size

    points_obj = self._ideal_object_points(points)

    # Sample rays and trace to sensor
    ray = self.sample_from_points(points=points_obj)
    ray = self.trace2sensor(ray)

    # Chief-ray position (centroid fallback), normalized to [-1, 1]
    ray_center = -self._chief_or_centroid_xy(ray)  # shape [..., 2]
    distortion_center_x = ray_center[..., 0] / (sensor_w / 2)
    distortion_center_y = ray_center[..., 1] / (sensor_h / 2)
    distortion_center = torch.stack((distortion_center_x, distortion_center_y), dim=-1)
    return distortion_center


@torch.no_grad()
def calc_lateral_color(
    self,
    num_points=GEO_GRID,
    wvln=None,
    plane="meridional",
    num_rays=SPP_PSF,
    seed=0,
):
    """Compute chief-ray lateral colour at evenly-spaced field angles.

    Lateral colour (transverse chromatic aberration) at a field angle is
    the chief-ray image height at each wavelength minus the chief-ray
    image height at ``self.primary_wvln``, for an object at infinity, as in
    Zemax's lateral color plot. A positive value means that wavelength
    images farther from the axis. The difference between the shortest
    and longest wavelengths' rows is the usual short-minus-long value.

    Field angles match ``calc_distortion_radial``: ``num_points`` samples
    from 0 to ``self.rfov``. Spot centroids and recentered PSFs cannot
    show this shift, because each wavelength is referenced to its own
    centre.

    Every wavelength traces the same pupil samples, drawn from ``seed``
    without changing the caller's random state, so the selected
    near-chief rays share a pupil position and their sampling residuals
    cancel in the difference (scatter under 0.1 µm at 8192 rays on
    ``cellphone68deg``, where independent samples scatter about twice as
    much).

    Args:
        num_points (int): Number of evenly-spaced field-angle samples from
            on-axis (0°) to full-field (``self.rfov``).
            Defaults to ``GEO_GRID``.
        wvln (list[float] | None): Wavelengths in µm. When ``None``
            (default), uses ``self.wvln_rgb``.
        plane (str): ``'meridional'`` (y-axis) or ``'sagittal'`` (x-axis).
            Defaults to ``'meridional'``.
        num_rays (int): Pupil samples per field angle for chief-ray
            selection. Defaults to ``SPP_PSF``.
        seed (int): Seed for the shared pupil samples. Defaults to 0.

    Returns:
        rfov_samples (np.ndarray): Field angles in degrees, shape
            ``[num_points]``.
        lateral (np.ndarray): Chief-ray height at each wavelength minus
            that at the primary wavelength, in mm, shape
            ``[len(wvln), num_points]``. NaN where a chief ray is clipped.
    """
    wvln = self.wvln_rgb if wvln is None else list(wvln)
    if plane == "sagittal":
        axis = 0
    elif plane == "meridional":
        axis = 1
    else:
        raise ValueError(f"Invalid plane: {plane}")
    rfov_samples = torch.linspace(
        0, float(self.rfov) * 180 / math.pi, num_points, dtype=self.dtype
    )

    devices = (
        list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    )
    heights = []
    with torch.random.fork_rng(devices=devices):
        for wv in [self.primary_wvln, *wvln]:
            torch.manual_seed(seed)
            chief_ray = self.calc_chief_ray(
                fov=rfov_samples, plane=plane, wvln=wv, num_rays=num_rays
            )
            height = chief_ray.o[..., 0, axis].abs().cpu().numpy()
            valid = chief_ray.is_valid[..., 0].cpu().numpy() > 0
            heights.append(np.where(valid, height, np.nan))
    lateral = np.stack(heights[1:]) - heights[0]
    return rfov_samples.numpy(), lateral
