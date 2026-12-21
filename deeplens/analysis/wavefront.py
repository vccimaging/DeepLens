# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Complex exit pupil fields and optical path difference fitting."""

import numpy as np
import torch

from ..config import SPP_COHERENT
from ..imgsim import forward_integral


def pupil_field(self, points, wvln=None, spp=SPP_COHERENT, recenter=True):
    """Compute the complex wavefront at the exit-pupil plane by coherent ray tracing.

    The wavefront is xy-flipped for subsequent PSF calculation and binned at
    the sensor pixel size onto a square `[H, H]` grid (H = sensor height in
    pixels). This function is differentiable.

    Args:
        points (torch.Tensor or list): Single normalized point source [3] or
            [1, 3] with x, y in [-1, 1] and z in [-Inf, 0].
        wvln (float, optional): Wavelength in µm. When None (default), falls
            back to `self.primary_wvln`.
        spp (int, optional): Number of rays to sample. Must be at least
            1,000,000 for accurate coherent simulation. Defaults to SPP_COHERENT.
        recenter (bool, optional): If True (default), center on the chief ray;
            otherwise on the pinhole projection.

    Returns:
        wavefront (torch.Tensor): Complex wavefront at the exit pupil, binned
            at pixel size. Shape [H, H].
        psf_center (list): Normalized PSF center [x, y] on the sensor in [-1, 1].

    Note:
        Default dtype must be torch.float64 for accurate phase calculation.
    """
    wvln = self.primary_wvln if wvln is None else wvln
    assert spp >= 1_000_000, (
        f"Ray sampling {spp} is too small for coherent ray tracing, which may lead to inaccurate simulation."
    )
    if self.dtype != torch.float64:
        raise ValueError(
            "Coherent pupil propagation requires a float64 lens; call lens.astype(torch.float64)."
        )

    sensor_w, sensor_h = self.sensor_size
    device = self.device

    if isinstance(points, list):
        points = torch.as_tensor(points, device=device, dtype=self.dtype).unsqueeze(0)
    elif torch.is_tensor(points) and len(points.shape) == 1:
        points = points.unsqueeze(0).to(device=device, dtype=self.dtype)
    elif torch.is_tensor(points) and len(points.shape) == 2:
        points = points.to(device=device, dtype=self.dtype)
        assert points.shape[0] == 1, (
            f"pupil_field only supports single point input, got shape {points.shape}"
        )
    else:
        raise ValueError(f"Unsupported point type {points.type()}.")

    assert points.shape[0] == 1, (
        "Only one point is supported for pupil field calculation."
    )

    ray, pointc = self._trace_psf(points, spp, wvln, recenter, coherent=True)

    # The square pupil grid uses the sensor height and pixel pitch.
    # Complex field is flipped here for further PSF calculation
    pointc_ref = torch.zeros_like(points[:, :2])  # [N, 2]
    wavefront = forward_integral(
        ray.flip_xy(),
        ps=self.pixel_size,
        ks=self.sensor_res[1],
        pointc=pointc_ref,
    )
    wavefront = wavefront.squeeze(0)  # [H, H]

    # PSF center (on the sensor plane).
    pointc = pointc[0, :]
    psf_center = [
        pointc[0] / sensor_w * 2,
        pointc[1] / sensor_h * 2,
    ]

    return wavefront, psf_center


def _pupil_function(l, m, opd, n=64, degree=8):
    """Fit unwrapped OPD [waves] over the illuminated direction-cosine cells.

    The support comes from the actual beam footprint, including clipped
    regions. Fitting the phase before shearing avoids aliasing when neighboring
    cells differ by more than half a wave.
    """
    xy = np.column_stack([l, m]).astype(float)
    opd = np.asarray(opd, dtype=float)
    if len(xy) < 3 or not np.isfinite(xy).all() or not np.isfinite(opd).all():
        return None
    low, high = xy.min(axis=0), xy.max(axis=0)
    span = max(high - low)
    if span <= 0 or np.linalg.matrix_rank(xy - xy.mean(0)) < 2:
        return None
    cell = span / (n - 1)
    uv = (2 * xy - (low + high)) / span
    col, row = np.clip(np.rint((uv + 1) * (n - 1) / 2).astype(int), 0, n - 1).T
    bins = row * n + col
    count = np.bincount(bins, minlength=n * n)
    used = count > 0
    if used.sum() < 3:
        return None
    support = used.reshape(n, n).copy()
    # Bridge isolated sampling holes, retaining extended gaps from obscuration.
    neighbors = (
        support[1:-1, :-2].astype(int)
        + support[1:-1, 2:]
        + support[:-2, 1:-1]
        + support[2:, 1:-1]
    )
    support[1:-1, 1:-1] |= neighbors >= 3

    def mean(values):
        return np.bincount(bins, weights=values, minlength=n * n)[used] / count[used]

    u, v = mean(uv[:, 0]), mean(uv[:, 1])
    waves = mean(opd - opd.mean())
    while (degree + 1) * (degree + 2) // 2 > len(u):
        degree -= 1
    i, j = np.triu_indices(degree + 1)
    j = degree - j
    polynomials = np.polynomial.legendre.legvander
    basis = polynomials(u, degree)[:, i] * polynomials(v, degree)[:, j]
    weight = np.sqrt(count[used])
    coeff, _, rank, _ = np.linalg.lstsq(
        basis * weight[:, None], waves * weight, rcond=1e-10
    )
    if rank < len(i):
        return None
    residual = weight * (np.einsum("ij,j->i", basis, coeff) - waves)
    matrix = np.zeros((degree + 1, degree + 1))
    matrix[i, j] = coeff
    grid = polynomials(np.linspace(-1, 1, n), degree)
    # Restrict the bivariate fit to each row or column. Fractional pupil
    # shifts then require just one univariate polynomial per illuminated cell.
    rows = np.einsum("ij,kj->ik", grid, matrix)
    cols = np.einsum("ij,jk->ik", grid, matrix)
    return {
        "cell": cell,
        "inside": support,
        "phase": np.einsum("ik,jk->ij", rows, grid),
        "row": rows,
        "col": cols,
        "fit_rms": float(np.linalg.norm(residual) / np.sqrt(len(opd))),
    }
