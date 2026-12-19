# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Carrier-shifted angular-spectrum propagation into a local sensor window."""

import math

import torch
from torch.utils.checkpoint import checkpoint

from ..imgsim import assign_points_to_pixels

# Bounds the complex pupil slab, independently of FFT workspace and the ray trace.
_MAX_PUPIL_FFT_BYTES = 256 << 20


def pupil_psf_window(ray, center, distance, ks, output_pitch, *, image_ior=1.0):
    """Propagate a traced pupil in the flipped PSF frame, retaining relative phase.

    Args:
        ray (Ray): One coherent ray bundle at the exit pupil.
        center (Tensor): Sensor point [x, y] in mm.
        distance (Tensor): Signed pupil-to-sensor spacing in mm.
        ks (int): Width and height of the sensor patch in pixels.
        output_pitch (float): Spacing between sensor samples in mm.
        image_ior: Refractive index in image space.

    Returns:
        Tensor: Complex sensor field [ks, ks] up to a global phase and scale.
    """
    from scipy.fft import next_fast_len

    valid = (ray.is_valid > 0) & torch.isfinite(ray.opl[..., 0])
    valid &= torch.isfinite(ray.o).all(-1) & torch.isfinite(ray.d).all(-1)
    opl = ray.opl[valid].flatten()
    if not opl.numel():
        return opl.sum().to(torch.complex128).expand(ks, ks)
    pos = ray.o[valid][:, :2]
    direction = ray.d[valid]
    wavelength = ray.wvln * 1e-3
    medium_wave = wavelength / image_ior
    with torch.no_grad():
        # Remove the chief-ray tilt before sampling. Only the angular spread
        # around that carrier needs to fit inside the sampling band.
        stops = ray.stop_dist[valid]
        carrier = (
            direction[stops.argmin(), :2]
            if torch.isfinite(stops).any()
            else direction[:, :2].mean(0)
        )
        low, high = pos.amin(0), pos.amax(0)
        origin = (low + high) * 0.5
        spread = float((direction[:, :2] - carrier).abs().max())
        width_mm = float((high - low).max())
        wavelength_mm = float(medium_wave)
        max_band = (1 + float(carrier.abs().max())) / wavelength_mm
        edge_band = 16 / width_mm if width_mm else max_band
        pitch = 0.5 / min(max_band, max(1.25 * spread / wavelength_mm, edge_band))
        # Pad the footprint plus the requested sensor window, not the full sensor.
        width = next_fast_len(
            math.ceil(1.125 * (width_mm + ks * output_pitch) / pitch) + 4
        )

    xy = pos - origin
    phase = (
        2
        * math.pi
        * ((opl - opl[0]) / wavelength - (xy * carrier).sum(-1) / medium_wave)
    )
    weights = torch.polar(direction[:, 2].abs().sqrt(), phase)
    half = (width - 1) * pitch / 2
    period = width * pitch
    freq = torch.fft.fftfreq(width, d=pitch, device=xy.device, dtype=xy.dtype)
    delta = center - origin
    offsets = (
        torch.arange(ks, device=xy.device, dtype=xy.dtype) - (ks - 1) / 2
    ) * output_pitch
    x_coords = half + delta[0] + offsets
    y_coords = half - delta[1] + offsets
    x_dft = torch.exp(2j * math.pi * freq[:, None] * x_coords)
    sx = carrier[0] + freq * medium_wave
    tent = torch.sinc(pitch * freq).square()

    height = min(
        width, max(1, _MAX_PUPIL_FFT_BYTES // (width * weights.element_size()))
    )
    while width % height:
        height -= 1
    groups = width // height

    def propagate(pupil, residue):
        spectrum = torch.fft.fft2(pupil)
        fy = freq[residue::groups]
        sy = carrier[1] - fy * medium_wave
        result = []
        strip = min(512, max(1, (1 << 22) // width))
        for start in range(0, height, strip):
            band = slice(start, start + strip)
            y = sy[band, None]
            sz2 = 1 - sx.square() - y.square()
            sz = sz2.clamp_min(torch.finfo(xy.dtype).eps).sqrt()
            # Exclude evanescent waves and orders that wrap around the FFT.
            live = (
                (sz2 > 0)
                & ((distance * sx - delta[0] * sz).abs() < period / 2 * sz)
                & ((distance * y - delta[1] * sz).abs() < period / 2 * sz)
            )
            transfer = torch.exp((2j * math.pi * distance / medium_wave) * (sz - 1))
            # Deconvolve the bilinear deposit kernel at the shifted frequencies.
            transfer = transfer * live / (tent[residue::groups][band, None] * tent)
            result.append((spectrum[band] * transfer) @ x_dft)
        y_dft = torch.exp(2j * math.pi * y_coords[:, None] * fy)
        return y_dft @ torch.cat(result)

    if groups == 1:
        pupil = assign_points_to_pixels(
            xy, torch.ones_like(opl), width, (-half, half), (-half, half), weights
        )
        field = propagate(pupil, 0)
    else:
        # Folding the spatial rows modulo height, after a phase ramp for each
        # residue, computes exactly every groups-th frequency row of the full FFT.
        rows, cols, deposits = _bilinear_deposits(xy, weights, half, pitch)
        index = rows.remainder(height) * width + cols
        row_phase = torch.arange(width, device=xy.device, dtype=xy.dtype) * (
            -2 * math.pi / width
        )

        def folded(residue, values):
            rotation = torch.exp(1j * residue * row_phase)
            slab = values.new_zeros(height * width)
            slab.index_add_(0, index, values * rotation[rows])
            return propagate(slab.view(height, width), residue)

        field = weights.new_zeros(ks, ks)
        for residue in range(groups):
            if torch.is_grad_enabled():
                part = checkpoint(
                    folded,
                    residue,
                    deposits,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                part = folded(residue, deposits)
            field = field + part

    # Restore relative phase across the window. Its origin and the axial
    # carrier phase contribute a spatially constant factor only.
    tilt = (carrier[0] * offsets[None, :] - carrier[1] * offsets[:, None]) / medium_wave
    return field * torch.exp(2j * math.pi * tilt) / (width * width)


def _bilinear_deposits(xy, weights, half, pitch):
    """Return integer row and column indices with complex bilinear weights."""
    row = (half - xy[:, 1]) / pitch
    col = (half + xy[:, 0]) / pitch
    r, c = row.floor().long(), col.floor().long()
    dr, dc = row - r, col - c
    factors = torch.cat(((1 - dr) * (1 - dc), (1 - dr) * dc, dr * (1 - dc), dr * dc))
    return (
        torch.cat((r, r, r + 1, r + 1)),
        torch.cat((c, c + 1, c, c + 1)),
        weights.repeat(4) * factors,
    )
