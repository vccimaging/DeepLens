# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Geometric transmission across the field, excluding angular illumination weighting."""

import torch


@torch.no_grad()
def vignetting(self, depth=None, num_grid=32, num_rays=512):
    """Compute the fraction of rays transmitted at each field position.

    Each cell counts the valid rays at the sensor plane and divides by
    the number launched. A value of 1 means every ray passed through the
    lens. This fraction excludes the angular weighting needed to measure
    relative illumination.

    Args:
        depth (float): Object distance in mm. When ``None`` (default),
            falls back to ``self.obj_depth``.
        num_grid (int): Grid resolution per axis. Defaults to 32.
        num_rays (int): Rays launched per grid cell.  Higher values reduce
            Monte-Carlo noise. Defaults to 512.

    Returns:
        vignetting (torch.Tensor): Vignetting map with shape
            ``[num_grid, num_grid]``, values in ``[0, 1]``.
    """
    depth = self.obj_depth if depth is None else depth
    # Sample rays in uniform image space (not FOV angles) for correct sensor mapping
    # shape [num_grid, num_grid, num_rays, 3]
    ray = self.sample_grid_rays(
        depth=depth, num_grid=num_grid, num_rays=num_rays, uniform_fov=False
    )

    # Trace rays to sensor
    ray = self.trace2sensor(ray)

    # Calculate vignetting map
    vignetting = ray.is_valid.sum(-1) / (ray.is_valid.shape[-1])
    return vignetting
