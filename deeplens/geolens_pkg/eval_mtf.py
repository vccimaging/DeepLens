# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""MTF reporting for GeoLens and existing optical transfer imports."""

from ..analysis import mtf, wavefront

# Existing imports used by optimizers and downstream optical analysis clients.
diffraction_mtf = mtf.diffraction_mtf
geometric_otf = mtf.geometric_otf
ring_mtf_limits = mtf.ring_mtf_limits
_field_f_numbers = mtf._field_f_numbers
_pupil_otf = mtf._pupil_otf
_pupil_function = wavefront._pupil_function


class GeoLensMTF:
    """Measure and plot polychromatic MTF."""

    mtf_polychromatic = mtf.mtf_polychromatic

    def draw_mtf_polychromatic(self, save_name="./lens_mtf.png", show=False, **kwargs):
        """Plot MTF versus frequency using the options of `mtf_polychromatic`."""
        import matplotlib.pyplot as plt

        data = self.mtf_polychromatic(**kwargs)
        freq = data["freq"]
        fig, ax = plt.subplots(figsize=(8, 5))
        for idx, degree in enumerate(data["fov_deg"]):
            (line,) = ax.plot(freq, data["tan"][idx], label=f"{degree:.2f}°")
            ax.plot(freq, data["sag"][idx], "--", color=line.get_color())
        ax.plot(
            freq,
            data["diff_limit"],
            "-.",
            color="0.25",
            label="Ideal on-axis circular pupil",
        )
        if data["nyquist"] <= freq.max():
            ax.axvline(data["nyquist"], ls=":", color="0.4", label="Nyquist")
        ax.set(
            xlabel="Spatial frequency (cycles/mm)",
            ylabel="MTF",
            ylim=(0, 1.02),
            title=f"Polychromatic {data['method']} MTF (solid T, dashed S)",
        )
        ax.legend(ncols=2, fontsize=8)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        if show:
            plt.show()
        else:
            fig.savefig(save_name, dpi=150)
        plt.close(fig)
