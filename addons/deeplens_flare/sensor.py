"""Power accumulation on a fixed, centered rectangular sensor."""

import torch


def pixel_indices(lens, xy):
    """Return an in-bounds mask and flat indices in top-to-bottom row order."""
    width, height = lens.sensor_size
    cols, rows = lens.sensor_res
    col = ((xy[:, 0] / width + 0.5) * cols).floor().long()
    row = rows - 1 - ((xy[:, 1] / height + 0.5) * rows).floor().long()
    inside = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    return inside, row * cols + col


def sensor_power(lens, ray, *, out=None):
    """Bin absolute ray power on the sensor, accumulating all launch dimensions.

    Positive x points right and positive y points up. The bottom and left
    edges are included. The result is indexed by row then column.
    """
    cols, rows = lens.sensor_res
    inside, pixels = pixel_indices(lens, ray.o.reshape(-1, 3))
    valid = inside & (ray.is_valid.reshape(-1) > 0)
    if out is None:
        out = ray.en.new_zeros((rows, cols))
    elif out.shape != (rows, cols):
        raise ValueError("Output shape must match the sensor height and width.")
    index = pixels[valid]
    out.index_put_(
        (index // cols, index % cols),
        ray.en.reshape(-1)[valid].to(out.dtype),
        accumulate=True,
    )
    return out
