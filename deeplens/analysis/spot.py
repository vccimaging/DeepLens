# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Chief rays, sensor intercepts, and spot radii for a geometric lens."""

import logging
import math

import torch

from ..config import (
    EPSILON,
    INFINITY_DISTANCE,
    SPP_CALC,
    SPP_PSF,
)
from ..light import Ray
from ..projection import object_slopes

logger = logging.getLogger("deeplens.geolens_pkg.eval")


@torch.no_grad()
def calc_chief_ray(
    self,
    points_obj=None,
    *,
    ray=None,
    fov=None,
    plane="meridional",
    num_rays=SPP_CALC,
    wvln=None,
    scale_pupil=1.0,
    record=False,
):
    """Calculate one real, physical-stop-centred chief ray per field.

    DeepLens uses the classical physical definition: the chief ray is the
    real ray through the centre of the aperture stop. Because the tracer
    samples a finite bundle, this method returns the sampled ray closest to
    the stop centre rather than a synthetic bundle centroid. The selection
    residual scales as ``~1/sqrt(num_rays)`` of the stop radius; raise
    ``num_rays`` when tighter stop centring is needed (e.g. relative
    distortion at small field angles, where the residual is amplified by
    the small ideal image height).

    Exactly one input mode must be supplied:

    1. ``points_obj`` samples and traces rays from object-space points to
       the sensor before extracting the chief ray (finite conjugates).
    2. ``fov`` traces a collimated bundle at the given field angles
       (infinite conjugates) in the ``plane`` direction.
    3. ``ray`` extracts from an already traced bundle that crossed the
       aperture stop, avoiding duplicate tracing.

    Selection happens before final validity is checked. If the closest
    stop-centred ray is clipped after the stop, it remains the selected ray
    and is returned as invalid rather than being replaced by a farther ray.
    The result's ``stop_dist`` is its distance from the stop centre in
    stop radii. If no sample has a finite recorded distance, including an
    untraced bundle, the result is invalid with ``stop_dist=inf``. Multiply
    a recorded distance by the stop radius used for tracing to obtain
    the distance in millimetres.

    Args:
        points_obj (torch.Tensor | list | None): Physical object points in
            millimetres, shape ``[..., 3]``.
        ray (Ray | None): Already traced ray bundle that crossed the
            aperture stop, shape ``[..., num_rays, 3]``.
        fov (float | list | torch.Tensor | None): Field angle(s) in
            degrees for infinite-conjugate chief rays, shape ``[N]`` (a
            scalar becomes ``[1]``).
        plane (str): ``'meridional'`` (y-axis) or ``'sagittal'`` (x-axis);
            used by ``fov`` mode only. Defaults to ``'meridional'``.
        num_rays (int): Samples per field in ``points_obj`` / ``fov``
            mode. Defaults to ``SPP_CALC``.
        wvln (float | None): Wavelength in micrometres for the sampling
            modes. Defaults to the lens primary wavelength.
        scale_pupil (float): Entrance-pupil sampling-radius multiplier in
            the sampling modes. Defaults to 1.0.
        record (bool): Return ``(chief_ray, path)`` with a singleton ray
            dimension in every path entry. Not valid in ``ray`` mode.

    Returns:
        Ray | tuple[Ray, list[torch.Tensor]]: One selected chief ray per
        field, with shape ``[..., 1, 3]``, and optionally its traced path.

    Raises:
        ValueError: If the input modes are invalid, sampling parameters are
            invalid, the supplied bundle is empty, or path
            recording is requested for a supplied bundle.
        TypeError: If ``ray`` is not a :class:`Ray`.

    Note:
        This method is discrete and decorated with ``torch.no_grad()``. It
        is intended for evaluation and PSF centring, not gradient losses.
    """
    has_points = points_obj is not None
    has_ray = ray is not None
    has_fov = fov is not None
    if int(has_points) + int(has_ray) + int(has_fov) != 1:
        raise ValueError("Provide exactly one of points_obj, fov, or ray.")
    if not isinstance(num_rays, int) or num_rays < 1:
        raise ValueError("num_rays must be a positive integer.")
    if not math.isfinite(float(scale_pupil)) or float(scale_pupil) <= 0:
        raise ValueError("scale_pupil must be a finite positive number.")
    if plane not in ("meridional", "sagittal"):
        raise ValueError(f"Invalid plane: {plane}")
    wvln = self.primary_wvln if wvln is None else wvln

    ray_path = None
    if has_points:
        sampled_ray = self.sample_from_points(
            points=points_obj,
            num_rays=num_rays,
            wvln=wvln,
            scale_pupil=scale_pupil,
        )
        if record:
            ray, ray_path = self.trace2sensor(sampled_ray, record=True)
        else:
            ray = self.trace2sensor(sampled_ray)
    elif has_fov:
        fov_t = torch.as_tensor(fov, device=self.device, dtype=self.dtype)
        if fov_t.ndim == 0:
            fov_t = fov_t.unsqueeze(0)
        if fov_t.ndim != 1:
            raise ValueError("fov must be a scalar or a 1-D sequence.")
        if plane == "sagittal":
            fov_x, fov_y = fov_t.tolist(), 0.0
        else:
            fov_x, fov_y = 0.0, fov_t.tolist()
        sampled_ray = self.sample_from_fov(
            fov_x=fov_x,
            fov_y=fov_y,
            depth=float("inf"),
            num_rays=num_rays,
            wvln=wvln,
            scale_pupil=scale_pupil,
        )
        if record:
            ray, ray_path = self.trace2sensor(sampled_ray, record=True)
        else:
            ray = self.trace2sensor(sampled_ray)
    else:
        if not isinstance(ray, Ray):
            raise TypeError("ray must be a deeplens.light.Ray instance.")
        if record:
            raise ValueError(
                "record=True requires a sampling mode; a supplied traced "
                "bundle does not contain its earlier path."
            )

    if ray.o.ndim < 2 or ray.o.shape[-2] < 1:
        raise ValueError("ray must contain at least one sample ray.")

    # Rays invalid at the stop carry inf, so the minimum is the closest
    # valid sample and a finite minimum means the field reached the stop.
    stop_dist = ray.stop_dist.masked_fill(ray.stop_dist.isnan(), float("inf"))
    residual_normalized, sample_index = stop_dist.min(dim=-1, keepdim=True)
    stop_reached = torch.isfinite(residual_normalized)

    def gather_scalar(value):
        return torch.gather(value, dim=-1, index=sample_index)

    def gather_vector(value):
        index = sample_index.unsqueeze(-1).expand(*sample_index.shape, value.shape[-1])
        return torch.gather(value, dim=-2, index=index)

    chief_ray = ray.clone()
    chief_ray.o = gather_vector(ray.o)
    chief_ray.d = gather_vector(ray.d)
    chief_ray.en = gather_vector(ray.en)
    chief_ray.bend_penalty = gather_vector(ray.bend_penalty)
    chief_ray.opl = gather_vector(ray.opl)
    chief_ray.is_valid = gather_scalar(ray.is_valid) * stop_reached.to(
        dtype=ray.is_valid.dtype
    )
    chief_ray.stop_dist = residual_normalized
    chief_ray.shape = chief_ray.o.shape[:-1]

    if record:
        chief_path = [gather_vector(path_entry) for path_entry in ray_path]
        return chief_ray, chief_path
    return chief_ray


@torch.no_grad()
def _chief_or_centroid_xy(self, ray):
    """Per-field transverse reference position from a traced bundle.

    Returns the physical-stop chief-ray position where a valid chief ray
    exists, and the valid-ray centroid elsewhere. The centroid carries a
    coma-induced bias (up to ~0.7% distortion on the sample lenses), so
    the chief ray is preferred whenever it is available.

    Args:
        ray (Ray): Traced bundle with shape ``[..., num_rays, 3]``.

    Returns:
        xy (torch.Tensor): Reference positions, shape ``[..., 2]``.
    """
    centroid_xy = ray.centroid()[..., :2]
    if self.aper_idx is None:
        return centroid_xy

    chief = self.calc_chief_ray(ray=ray)
    chief_xy = chief.o[..., 0, :2]
    valid = chief.is_valid[..., 0] > 0
    if not valid.all():
        logger.warning(
            "%d of %d chief rays are invalid; using the bundle centroid "
            "for those fields.",
            int((~valid).sum().item()),
            valid.numel(),
        )
    return torch.where(valid.unsqueeze(-1), chief_xy, centroid_xy)


@torch.no_grad()
def spot_points(self, points, num_rays=SPP_PSF, wvln=None):
    """Trace rays from object points to sensor and return the traced Ray.

    Samples rays from each physical object point toward the entrance pupil,
    traces through all lens surfaces (refraction + clipping), and returns
    the resulting Ray object on the sensor plane.

    This is the shared computational core for spot diagrams
    (``draw_spot_radial``, ``draw_spot_map``) and RMS error maps
    (``rms_map``, ``rms_map_rgb``).

    Algorithm:
        1. ``self.sample_from_points(points, num_rays, wvln)`` generates a
           fan of ``num_rays`` rays per object point, aimed at the entrance
           pupil.
        2. ``self.trace2sensor()`` propagates through all surfaces and
           clips vignetted rays.

    Args:
        points (torch.Tensor): Physical 3D object-space coordinates with
            shape ``[..., 3]`` (mm).  Supported layouts:
            - ``[3]`` — single point.
            - ``[N, 3]`` — N points (e.g. radial field positions).
            - ``[H, W, 3]`` — 2-D field grid.
            Generated by
            ``self.point_source_grid(depth=self.obj_depth, normalized=False)``
            for grid sampling, or
            ``self.point_source_radial(depth=self.obj_depth, normalized=False)``
            for radial sampling; ``depth`` is required by both.
        num_rays (int): Number of rays sampled per object point.
            Defaults to ``SPP_PSF``.
        wvln (float): Wavelength in µm. When ``None`` (default), falls
            back to ``self.primary_wvln``.

    Returns:
        ray (Ray): Traced ray on the sensor plane, with shape
            ``[..., num_rays, 3]`` for positions and ``[..., num_rays]``
            for validity mask. Use ``ray.o[..., :2]`` for transverse
            positions and ``ray.is_valid`` for the validity mask.
            ``ray.centroid()`` gives the centroid over valid rays.
    """
    wvln = self.primary_wvln if wvln is None else wvln
    ray = self.sample_from_points(points=points, num_rays=num_rays, wvln=wvln)
    return self.trace2sensor(ray)


@torch.no_grad()
def rms_map(self, num_grid=32, depth=None, wvln=None, center=None):
    """Compute per-field-position RMS spot radius for a single wavelength.

    Traces ``SPP_PSF`` rays per grid cell and computes the root-mean-square
    distance of valid ray hits from a reference centroid.  When ``center``
    is ``None``, each cell uses its own centroid (monochromatic blur).
    When an external ``center`` is provided (e.g. the green-channel
    centroid), the RMS includes the chromatic shift from that reference.

    Algorithm:
        1. ``self.point_source_grid(depth=depth, grid=num_grid, normalized=False)``
           generates physical object points on a ``[num_grid, num_grid]``
           field grid at the resolved ``depth``.
        2. ``self.spot_points()`` samples ``SPP_PSF`` rays per point and
           traces to sensor.
        3. If ``center`` is ``None``, compute per-cell centroid
           ``c = mean(valid ray_xy)``; otherwise use the provided ``center``.
        4. ``RMS = sqrt( mean( ||ray_xy - c||^2 ) )``.

    Args:
        num_grid (int | tuple[int, int]): Spatial resolution of the field
            sampling grid. Defaults to 32.
        depth (float): Object distance in mm. When ``None`` (default),
            falls back to ``self.obj_depth``. ``float('inf')`` traces
            collimated bundles at each grid cell's field angle.
        wvln (float): Wavelength in µm. When ``None`` (default), falls
            back to ``self.primary_wvln``.
        center (torch.Tensor | None): External reference centroid with shape
            ``[grid_h, grid_w, 2]``.  If ``None``, each cell's own
            centroid is used. Defaults to ``None``.

    Returns:
        rms (torch.Tensor): RMS spot error map, shape ``[grid_h, grid_w]``,
            in mm.
        centroid (torch.Tensor): Per-cell centroid used as reference, shape
            ``[grid_h, grid_w, 2]``.  Useful for passing as
            ``center`` to subsequent calls (e.g. in ``rms_map_rgb``).
    """
    wvln = self.primary_wvln if wvln is None else wvln
    depth = self.obj_depth if depth is None else depth
    if isinstance(num_grid, int):
        num_grid = (num_grid, num_grid)

    if math.isinf(depth) or depth <= -INFINITY_DISTANCE:
        grid_xy = self.point_source_grid(depth=-1.0, grid=num_grid)[..., :2]
        image = grid_xy * grid_xy.new_tensor(self.sensor_size) / 2
        # In a fisheye the slope depends on the full radial field. Pair
        # the angles per cell rather than taking independent row/column cuts.
        slopes = -object_slopes(image, self.foclen, self.projection)
        ray = self._sample_collimated(
            slopes[..., 0].atan(), slopes[..., 1].atan(), SPP_PSF, wvln
        )
        ray = self.trace2sensor(ray)
    else:
        # Generate physical grid points and trace rays to sensor
        points = self.point_source_grid(depth=depth, grid=num_grid, normalized=False)
        ray = self.spot_points(points, num_rays=SPP_PSF, wvln=wvln)

    # Reuse Ray.centroid() — shape [grid_h, grid_w, 3], slice to [grid_h, grid_w, 2]
    centroid = ray.centroid()[..., :2]

    # Use external center if provided, otherwise own centroid
    ref = center if center is not None else centroid

    # RMS relative to reference, shape [grid_h, grid_w]
    ray_xy = ray.o[..., :2]
    ray_valid = ray.is_valid
    rms = torch.sqrt(
        (((ray_xy - ref.unsqueeze(-2)) ** 2).sum(-1) * ray_valid).sum(-1)
        / (ray_valid.sum(-1) + EPSILON)
    )

    return rms, centroid


@torch.no_grad()
def rms_map_rgb(self, num_grid=32, depth=None):
    """Compute per-field-position RMS spot radius for R, G, B wavelengths.

    The RMS spot radius is a standard measure of geometrical image quality.
    For each field position in a ``num_grid × num_grid`` grid, this method
    traces ``SPP_PSF`` rays per wavelength and computes the root-mean-square
    distance of valid ray hits from a **common** reference centroid.

    The reference centroid is the green-channel centroid.  Using a common
    reference means the returned RMS values include *lateral chromatic
    aberration* (the shift between R/G/B centroids), making the map useful
    as a polychromatic image-quality metric.

    Algorithm:
        1. Call ``rms_map(wvln=green)`` to get the green RMS map **and**
           the green centroid.
        2. Call ``rms_map(wvln=red, center=green_centroid)`` and
           ``rms_map(wvln=blue, center=green_centroid)`` to measure R/B
           blur relative to the green reference.
        3. Stack as ``[R, G, B]``.

    Args:
        num_grid (int or tuple[int, int]): Spatial resolution of the field
            sampling grid. Defaults to 32.
        depth (float): Object distance in mm. When ``None`` (default),
            falls back to ``self.obj_depth``.

    Returns:
        rms_rgb (torch.Tensor): RMS spot error map with shape
            ``[3, grid_h, grid_w]`` (channels ordered R, G, B). Units
            are mm (same as sensor coordinates).
    """
    depth = self.obj_depth if depth is None else depth
    # Green first to obtain the shared reference centroid
    rms_g, green_centroid = self.rms_map(
        num_grid=num_grid, depth=depth, wvln=self.wvln_rgb[1]
    )

    # Red and blue relative to the green centroid
    rms_r, _ = self.rms_map(
        num_grid=num_grid, depth=depth, wvln=self.wvln_rgb[0], center=green_centroid
    )
    rms_b, _ = self.rms_map(
        num_grid=num_grid, depth=depth, wvln=self.wvln_rgb[2], center=green_centroid
    )

    return torch.stack([rms_r, rms_g, rms_b], dim=0)


@torch.no_grad()
def spot_radii(self, num_field=3, depth=float("inf"), *, fov_max=None):
    """Return RGB RMS and geometric radii in µm and the valid fraction per field.

    Each field uses a common centroid across wavelengths. A zero valid
    fraction marks a lost field. Pass a fixed maximum field angle in radians
    when comparing different prescriptions.
    """
    # Trace each wavelength and pool rays across wavelengths per field
    xy_list = []
    valid_list = []
    for wvln in self.wvln_rgb:
        ray = self.sample_radial_rays(
            num_field=num_field,
            depth=depth,
            num_rays=SPP_PSF,
            wvln=wvln,
            fov_max=self.rfov if fov_max is None else fov_max,
        )
        ray = self.trace2sensor(ray)
        xy_list.append(ray.o[..., :2])
        valid_list.append(ray.is_valid)

    # Pool over wavelengths, shape [num_field, 3*num_rays, 2] and [num_field, 3*num_rays]
    xy_all = torch.cat(xy_list, dim=-2)
    valid_all = torch.cat(valid_list, dim=-1)

    # Combined polychromatic centroid per field, shape [num_field, 1, 2]
    valid_mask = valid_all.unsqueeze(-1)
    center = (xy_all * valid_mask).sum(-2) / (valid_all.sum(-1, keepdim=True) + EPSILON)
    center = center.unsqueeze(-2)

    # Squared distance to combined centroid, shape [num_field, 3*num_rays]
    dist_sq = ((xy_all - center) ** 2).sum(-1)

    # Polychromatic RMS spot radius per field, shape [num_field]
    spot_rms = ((dist_sq * valid_all).sum(-1) / (valid_all.sum(-1) + EPSILON)).sqrt()
    # Geometric spot radius (max distance among valid rays)
    dist_masked = torch.where(valid_all > 0, dist_sq, torch.full_like(dist_sq, -1.0))
    spot_radius = dist_masked.max(dim=-1).values.clamp(min=0.0).sqrt()

    # Convert mm → μm
    avg_rms_radius_um = spot_rms * 1000.0
    avg_geo_radius_um = spot_radius * 1000.0
    throughput = (valid_all > 0).float().mean(-1)

    return avg_rms_radius_um, avg_geo_radius_um, throughput
