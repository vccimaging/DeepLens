# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Monochromatic and polychromatic optical transfer along both sensor axes."""

import math

import numpy as np
import torch

from ..config import INFINITY_DISTANCE, SPP_PSF
from .wavefront import _pupil_function


def diffraction_mtf(freq, wvln_um, fnum):
    """Incoherent circular-pupil MTF at frequencies in cycles/mm.

    Arguments broadcast. A zero F-number disables the diffraction multiplier.
    Tensor inputs return a differentiable tensor with zero gradient at cutoff.
    """
    ref = next((v for v in (freq, wvln_um, fnum) if torch.is_tensor(v)), None)
    if ref is None:
        v = np.clip(
            np.asarray(freq, dtype=float) * np.asarray(wvln_um) * 1e-3 * fnum, 0, 1
        )
        return (2 / np.pi) * (np.arccos(v) - v * np.sqrt(1 - v * v))
    dtype = ref.dtype if ref.is_floating_point() else torch.get_default_dtype()
    f, wave, number = (
        torch.as_tensor(x, device=ref.device, dtype=dtype)
        for x in (freq, wvln_um, fnum)
    )
    ratio = (f * wave * 1e-3 * number).clamp_min(0)
    # Evaluate both singular factors strictly inside their common domain.
    v = torch.where(ratio < 1, ratio, 0.0)
    value = (2 / math.pi) * (torch.acos(v) - v * torch.sqrt(1 - v.square()))
    return torch.where(ratio < 1, value, 0.0)


@torch.no_grad()
def _field_f_numbers(lens, waves, angles, depth):
    """Circular cone numbers and sampled pupil fractions, [wavelength, field].

    Preserve the nominal reference at infinity and on unsupported lens types.
    A missing cone on a supported system stays NaN. A zero nominal F-number
    explicitly disables the cap.
    """
    fields = torch.as_tensor(angles, dtype=lens.dtype, device=lens.device)
    nominal = float(lens.fnum)
    nominal = nominal if math.isfinite(nominal) and nominal > 0 else 0.0
    if (
        depth > -INFINITY_DISTANCE
        and depth < 0
        and nominal
        and lens.aper_idx is not None
    ):
        # sample_from_fov and the ring sampler reference the first vertex,
        # whereas working_f_number specifies fields at the entrance pupil.
        ep_z, _ = lens.calc_pupil_paraxial(reverse=True)
        if ep_z == depth:
            raise ValueError("Object on the entrance pupil has no defined field angle.")
        at_pupil = (fields.deg2rad().tan() / (1 - ep_z / depth)).atan().rad2deg()
        try:
            cones = [
                lens.working_f_number(at_pupil, wvln=w, depth=depth) for w in waves
            ]
        except NotImplementedError:
            pass
        else:
            return (
                torch.stack([c["working_f_number"] for c in cones]),
                torch.stack([c["pupil_fraction"] for c in cones]),
            )
    return fields.new_full((len(waves), len(fields)), nominal), None


@torch.no_grad()
def ring_mtf_limits(
    lens, waves, freqs, num_ring, *, depth=None, sample_more_off_axis=False
):
    """Freeze circular diffraction caps [wavelength, ring, frequency] for a ray grid."""
    depth = float(lens.obj_depth if depth is None else depth)
    rings = torch.linspace(0.0, 1.0, num_ring, device=lens.device, dtype=lens.dtype)
    if sample_more_off_axis:
        rings = rings.sqrt()
    numbers, _ = _field_f_numbers(lens, waves, rings * math.degrees(lens.rfov), depth)
    if not bool(numbers.isfinite().all()):
        raise ValueError(
            "No measurable diffraction cone at a sampled field and wavelength."
        )
    return diffraction_mtf(
        freqs, freqs.new_tensor(waves)[:, None, None], numbers[..., None]
    )


def geometric_otf(hits, valid, freq, *, center=None):
    """Direct Fourier sums for two image directions about a common centroid.

    Args:
        hits (Tensor): Sensor coordinates in mm, shape [W, ..., N, 2].
        valid (Tensor): Ray mask of shape [W, ..., N].
        freq (Tensor): Spatial frequencies [K] in cycles/mm.
        center (Tensor): Optional shared reference [..., 2] in mm. Defaults
            to the pooled centroid over all wavelengths with valid hits.

    Returns:
        tuple: Complex OTF [W, ..., K, 2] and valid counts [W, ...].
            Empty bundles yield zero and can be excluded before color averaging.
    """
    valid = (valid > 0) & torch.isfinite(hits).all(-1)
    count = valid.sum(-1)
    xy = torch.where(valid[..., None], hits, 0.0)
    if center is None:
        center = xy.sum((0, -2)) / count.sum(0).clamp_min(1)[..., None]
    offsets = torch.where(valid[..., None], xy - center[..., None, :], 0.0)
    freq = torch.as_tensor(freq, dtype=xy.dtype, device=xy.device).flatten()
    parts = []
    # Limit the phase temporary for large field and frequency grids.
    for band in freq.split(max(1, (1 << 22) // xy.numel())):
        phase = (-2 * math.pi * band[:, None, None]) * offsets.unsqueeze(-3)
        phasors = torch.complex(phase.cos(), phase.sin())
        parts.append((phasors * valid[..., None, :, None]).sum(-2))
    return torch.cat(parts, dim=-2) / count.clamp_min(1)[..., None, None], count


def _pupil_otf(pupil, shifts, axis):
    """Autocorrelate pupil phase and support at fractional grid-cell shifts."""
    across = axis == "l"
    mask = pupil["inside"] if across else pupil["inside"].T
    waves = pupil["phase"] if across else pupil["phase"].T
    coeff = pupil["row"] if across else pupil["col"]
    row, col = np.nonzero(mask)
    n = len(mask)
    shifts = np.asarray(shifts, dtype=float).reshape(-1)
    out = np.zeros(shifts.size, dtype=complex)
    for start in range(0, len(shifts), 32):
        # Fully separated pupils have zero overlap. Bound the coordinate so
        # large user frequencies never enter polynomial extrapolation.
        s = np.minimum(shifts[start : start + 32, None], n)
        x = col[None, :] - s
        lo = np.floor(x).astype(int)
        frac = x - lo
        support = (1 - frac) * ((lo >= 0) & mask[row, lo.clip(0, n - 1)]) + frac * (
            (lo >= -1) & mask[row, (lo + 1).clip(0, n - 1)]
        )
        shifted = np.polynomial.legendre.legval(
            2 * x / (n - 1) - 1, coeff[row].T, tensor=False
        )
        phase = 2j * np.pi * (waves[row, col] - shifted)
        out[start : start + 32] = (support * np.exp(phase)).mean(axis=1)
    return out


def _diffraction_otf(lens, chief, rays, wave, freq):
    """Fit one pupil per field using the same reference image for every color."""
    field_count = len(chief.o)
    result = np.zeros((field_count, len(freq), 2), dtype=complex)
    live = np.zeros(field_count, dtype=bool)
    poor_fit = np.zeros(field_count, dtype=bool)
    index = float(lens._image_ior(float(wave)))
    dz = float(lens.d_sensor) - float(lens.get_exit_pupil()[0])
    for field in range(field_count):
        if not chief.is_valid[field, 0] or dz == 0:
            continue
        mask = rays.is_valid[field] > 0
        xy = chief.o[field, 0, :2] - rays.o[field, mask, :2]
        # A virtual exit pupil lies beyond the sensor, so the reference leg
        # and its optical path must be signed.
        distance = torch.sqrt(xy.square().sum(-1) + dz**2).copysign(xy.new_tensor(dz))
        cosines = xy / distance[:, None]
        opd = (rays.opl[field, mask, 0] + index * distance) / (wave * 1e-3)
        # Target four samples per pupil cell for a robust direction-space fit.
        n = max(8, min(64, int(np.sqrt(len(opd) / 4))))
        pupil = _pupil_function(*cosines.cpu().numpy().T, opd.cpu().numpy(), n=n)
        if pupil is None:
            continue
        shifts = (wave * 1e-3 / index) * freq / pupil["cell"]
        for axis, cut in enumerate(("l", "m")):
            result[field, :, axis] = _pupil_otf(pupil, shifts, cut)
        live[field] = True
        poor_fit[field] = pupil["fit_rms"] > 0.05
    return result, live, poor_fit


def _vector(values, name):
    """Return a nonempty, finite one-dimensional array."""
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    result = np.atleast_1d(np.asarray(values, dtype=float))
    if result.ndim != 1 or result.size == 0 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a nonempty vector of finite numbers.")
    return result


@torch.no_grad()
def mtf_polychromatic(
    self,
    relative_fov_list=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    wvln_list=None,
    depth=None,
    max_freq=None,
    num_freq=101,
    spp=4 * SPP_PSF,
    freq=None,
    method="geometric",
    *,
    weights=None,
    pupil_sampling="uniform",
):
    """Measure tangential and sagittal polychromatic MTF at several fields.

    Geometric mode takes the Fourier sum of ray intercepts and multiplies
    each color by its circular-pupil diffraction limit. At finite object
    distances the limit uses the measured working F-number at each field.
    A collimated object or unsupported cone model uses the nominal F-number.
    Diffraction mode autocorrelates the measured exit pupil against a
    common primary-chief reference sphere. Both average complex OTFs
    before taking magnitudes, retaining lateral color.

    Args:
        relative_fov_list: Meridional angles as fractions of the lens half-field.
        wvln_list: Wavelengths in µm. Defaults to the design wavelengths.
        depth: Negative object depth in mm or positive infinity.
        max_freq: Upper frequency in cycles/mm. Defaults to sensor Nyquist.
        num_freq: Number of evenly spaced samples including zero.
        spp: Rays per field and wavelength. Use at least 16384 for a dense pupil fit.
        freq: Optional frequencies in cycles/mm overriding max_freq and num_freq.
        method: Either "geometric" or "diffraction".
        weights: Nonnegative spectral weights. The default gives each
            wavelength equal weight. Unmeasured channels are omitted.
        pupil_sampling: Pupil sampler, "uniform" or "random".

    Returns:
        dict: NumPy vectors `freq`, `fov_deg` and `diff_limit`, arrays
        `tan` and `sag` [field, frequency], and measurement metadata.
        `diff_limit` is the on-axis reference, `field_diff_limit` contains
        the per-field limits [field, frequency], and `diff_limit_model`
        identifies working or nominal F-numbers. `pupil_fraction` reports
        [wavelength, field] aperture fractions for working cones (None for
        nominal). Values between zero and one indicate extrapolation,
        zero marks an unmeasurable cone and NaN marks a zero-weight color.
        `fnum` is always the nominal F-number.
        Unmeasurable fields return NaN. Diffraction results include fit
        quality, with fits above 0.05 waves RMS flagged as undersampled.
    """
    if method not in ("geometric", "diffraction"):
        raise ValueError("method must be 'geometric' or 'diffraction'.")
    if not isinstance(spp, int) or spp < 1:
        raise ValueError("spp must be a positive integer.")
    waves = _vector(
        self.design_wavelengths if wvln_list is None else wvln_list, "wvln_list"
    )
    if ((waves <= 0.1) | (waves >= 10.0)).any():
        raise ValueError("Wavelengths must lie between 0.1 and 10 µm.")
    weights = np.ones_like(waves) if weights is None else _vector(weights, "weights")
    if weights.shape != waves.shape or (weights < 0).any() or not weights.max() > 0:
        raise ValueError(
            "Provide one nonnegative weight per wavelength and a positive sum."
        )
    weights = weights / weights.max()
    weights = weights / weights.sum()
    depth = float(self.obj_depth if depth is None else depth)
    if not (depth < 0 or depth == math.inf):
        raise ValueError("Expected a negative object depth or infinity.")
    if depth <= -INFINITY_DISTANCE:
        depth = math.inf
    angles = _vector(relative_fov_list, "relative_fov_list") * math.degrees(self.rfov)
    if not np.isfinite(angles).all() or np.any(np.abs(angles) >= 90):
        raise ValueError("Field directions must be within ±90 degrees.")
    nyquist = 0.5 / float(self.pixel_size)
    if freq is None:
        if not isinstance(num_freq, int) or num_freq < 2:
            raise ValueError("num_freq must be at least two.")
        freq = np.linspace(
            0.0, nyquist if max_freq is None else float(max_freq), num_freq
        )
    freq = _vector(freq, "freq")
    if (freq < 0).any():
        raise ValueError("Frequencies must be nonnegative.")
    fnum = float(self.fnum)
    fnum = fnum if math.isfinite(fnum) and fnum > 0 else 0.0
    lens = self
    if torch.device(self.device).type == "mps":
        lens = self.clone().to("cpu")
    if method == "diffraction" and lens.dtype != torch.float64:
        if lens is self:
            lens = self.clone()
        lens.astype(torch.float64)

    # Keep a one-dimensional on-axis reference even if the requested
    # fields omit the axis. Omit colors with no cone from each reference.
    active = weights > 0
    numbers, fractions = _field_f_numbers(
        lens, waves[active], np.r_[0.0, angles], depth
    )
    caps = diffraction_mtf(
        freq, waves[active, None, None], numbers.cpu().numpy()[..., None]
    )
    mass = weights[active] @ np.isfinite(caps[..., 0])
    ideal = np.nansum(weights[active, None, None] * caps, axis=0)
    ideal /= np.where(mass > 0, mass, np.nan)[:, None]
    pupil_fraction = None
    if fractions is not None:
        pupil_fraction = np.full((len(waves), len(angles)), np.nan)
        pupil_fraction[active] = fractions[:, 1:].cpu().numpy()

    def sample(wave):
        # A local generator keeps analysis independent of the training RNG.
        generator = torch.Generator(device=lens.device).manual_seed(0)
        return lens.sample_from_fov(
            fov_x=0.0,
            fov_y=angles.tolist(),
            depth=depth,
            num_rays=spp,
            wvln=float(wave),
            generator=generator,
            pupil_sampling=pupil_sampling,
        )

    count = np.zeros(len(angles), dtype=int)
    undersampled = np.zeros(len(angles), dtype=bool)
    total = np.zeros(len(angles))
    otf = np.zeros((len(angles), len(freq), 2), dtype=complex)
    if method == "diffraction":
        chief = lens.calc_chief_ray(ray=lens.trace2sensor(sample(lens.primary_wvln)))
    for wave, weight, cap in zip(
        waves[active], weights[active], caps[:, 1:], strict=True
    ):
        rays = sample(wave)
        if method == "geometric":
            hits = lens.trace2sensor(rays)
            # One physical origin across colors preserves lateral color
            # even as wavelengths are processed separately to bound memory.
            xy = hits.o[..., :2].double()
            spectrum, num = geometric_otf(
                xy[None], hits.is_valid[None], freq, center=xy.new_zeros(2)
            )
            live = (num[0].cpu().numpy() > 0) & np.isfinite(cap).all(-1)
            otf[live] += weight * cap[live, :, None] * spectrum[0].cpu().numpy()[live]
        else:
            rays.is_coherent = True
            if math.isinf(depth):
                # Initialize the tilted plane wave at the launch plane.
                rays.opl = (rays.o * rays.d).sum(-1, keepdim=True)
            traced = lens.trace2exit_pupil(rays)
            mono, live, poor_fit = _diffraction_otf(lens, chief, traced, wave, freq)
            otf += weight * mono
            undersampled |= poor_fit
        count += live
        total += live * weight
    mtf = np.abs(otf) / np.where(total > 0, total, np.nan)[:, None, None]
    return {
        "freq": freq,
        "fov_deg": angles,
        "tan": mtf[..., 1],
        "sag": mtf[..., 0],
        "diff_limit": ideal[0],
        "field_diff_limit": ideal[1:],
        "diff_limit_model": "working" if fractions is not None else "nominal",
        "pupil_fraction": pupil_fraction,
        "nyquist": nyquist,
        "fnum": fnum,
        "method": method,
        "wvln_list": waves.tolist(),
        "weights": weights.tolist(),
        "field_wavelengths_fitted": count.tolist(),
        "field_fit_ok": ((count > 0) & ~undersampled).tolist(),
        "undersampled_fields": int(undersampled.sum()),
    }


def relative_field_to_sensor_y(self, relative_field):
    """Map a relative field to the normalized sensor y of its PSF point.

    A relative field is the object angle as a fraction of the half-diagonal
    field of view. The normalized height uses the selected ideal projection,
    $y = f \\tan(\\theta)/(h/2)$ for rectilinear imaging and
    $y = f \\theta/(h/2)$ for F-Theta. It may exceed one because the
    diagonal field extends beyond the sensor half-height.

    Args:
        relative_field (float): Fraction of the half-diagonal FoV, >= 0.

    Returns:
        sensor_y (float): Normalized sensor y for a PSF point (positive;
            pass ``-sensor_y`` for the conventional downward field).
    """
    theta = float(relative_field) * float(self.rfov)
    return (
        float(self.foclen) * self.image_height_ratio(theta) / (self.sensor_size[1] / 2)
    )


def mtf(self, fov, wvln=None):
    """Compute the geometric MTF at a single field position.

    The *Modulation Transfer Function* describes how well the lens preserves
    contrast as a function of spatial frequency.  MTF = 1 at low frequencies
    (perfect contrast) and falls toward 0 near the diffraction limit or the
    Nyquist frequency of the sensor.

    This implementation uses the *geometric* (ray-based) approach:
        1. Compute the PSF at the given field position via ``self.psf()``.
        2. Convert PSF → MTF via ``psf2mtf()`` (project onto tangential and
           sagittal axes, then take the magnitude of the 1-D FFT).

    Tangential MTF captures resolution in the meridional (radial) direction;
    sagittal MTF captures resolution perpendicular to it.  The difference
    between the two indicates astigmatism.

    Args:
        fov (float): Field angle in radians. The object is placed at that
            angle, so ``fov=self.rfov`` is the full field at the sensor
            corner (see ``relative_field_to_sensor_y``).
        wvln (float): Wavelength in µm. When ``None`` (default), falls
            back to ``self.primary_wvln``.

    Returns:
        freq (np.ndarray): Spatial frequency axis in cycles/mm (positive
            frequencies only, excluding DC).
        mtf_tan (np.ndarray): Tangential (meridional) MTF values, normalized
            so that MTF → 1 at low frequency.
        mtf_sag (np.ndarray): Sagittal MTF values, same normalization.
    """
    wvln = self.primary_wvln if wvln is None else wvln
    sensor_y = self.relative_field_to_sensor_y(fov / float(self.rfov))
    point = [0, -sensor_y, self.obj_depth]
    psf = self.psf(points=point, recenter=True, wvln=wvln)
    freq, mtf_tan, mtf_sag = self.psf2mtf(psf, pixel_size=self.pixel_size)
    return freq, mtf_tan, mtf_sag


def psf2mtf(psf, pixel_size):
    """Convert a 2-D point-spread function to tangential and sagittal MTF curves.

    The MTF is the magnitude of the optical transfer function (OTF), which
    is the Fourier transform of the PSF.  For separable 1-D analysis:
        1. Integrate the PSF along the x-axis → *tangential* line-spread
           function (LSF_tan).
        2. Integrate the PSF along the y-axis → *sagittal* LSF_sag.
        3. Take ``|FFT(LSF)|`` and normalize by the DC component so that
           MTF(0) = 1.

    Only positive frequencies (excluding DC) are returned, following the
    convention used in Zemax MTF plots.

    Args:
        psf (torch.Tensor | np.ndarray): 2-D PSF with shape ``[H, W]``.
            The array's y-axis (rows) corresponds to the **tangential**
            (meridional) direction; x-axis (columns) to the **sagittal**
            direction.
        pixel_size (float): Pixel pitch in mm.  Determines the frequency
            axis scaling: ``Nyquist = 0.5 / pixel_size`` cycles/mm.

    Returns:
        freq (np.ndarray): Spatial frequency in cycles/mm (positive,
            excluding DC).  Length is roughly ``W // 2``.
        mtf_tan (np.ndarray): Tangential MTF, normalized to 1 at DC.
        mtf_sag (np.ndarray): Sagittal MTF, normalized to 1 at DC.

    References:
        - https://en.wikipedia.org/wiki/Optical_transfer_function
        - Edmund Optics: Introduction to Modulation Transfer Function.
    """
    # Convert to numpy (supports torch tensors and numpy arrays)
    try:
        psf_np = psf.detach().cpu().numpy()
    except AttributeError:
        try:
            psf_np = psf.cpu().numpy()
        except AttributeError:
            psf_np = np.asarray(psf)

    # Compute line spread functions (integrate PSF over orthogonal axes)
    # y-axis corresponds to tangential; x-axis corresponds to sagittal
    lsf_sagittal = psf_np.sum(axis=0)  # function of x
    lsf_tangential = psf_np.sum(axis=1)  # function of y

    # One-sided spectra (for real inputs)
    mtf_sag = np.abs(np.fft.rfft(lsf_sagittal))
    mtf_tan = np.abs(np.fft.rfft(lsf_tangential))

    # Normalize by DC to ensure MTF(0) == 1
    dc_sag = mtf_sag[0] if mtf_sag.size > 0 else 1.0
    dc_tan = mtf_tan[0] if mtf_tan.size > 0 else 1.0
    if dc_sag != 0:
        mtf_sag = mtf_sag / dc_sag
    if dc_tan != 0:
        mtf_tan = mtf_tan / dc_tan

    # Frequency axis in cycles/mm (one-sided)
    fx = np.fft.rfftfreq(lsf_sagittal.size, d=pixel_size)
    freq = fx
    positive_freq_idx = freq > 0

    return (
        freq[positive_freq_idx],
        mtf_tan[positive_freq_idx],
        mtf_sag[positive_freq_idx],
    )
