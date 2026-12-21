# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Bind PSF and pupil measurements to the GeoLens API."""

from ..analysis import psf as point_spread
from ..analysis import wavefront
from .eval_mtf import GeoLensMTF


class GeoLensPSF(GeoLensMTF):
    """Use the same functions for direct analysis calls and bound lens methods."""

    psf = point_spread.psf
    _trace_psf = point_spread._trace_psf
    psf_geometric = point_spread.psf_geometric
    psf_raywave = point_spread.psf_raywave
    psf_coherent = point_spread.psf_coherent
    psf_pupil_prop = point_spread.psf_pupil_prop
    psf_huygens = point_spread.psf_huygens
    psf_map = point_spread.psf_map
    psf_center = point_spread.psf_center
    pupil_field = wavefront.pupil_field
