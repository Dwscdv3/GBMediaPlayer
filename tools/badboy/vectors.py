"""Small squared-error searches shared by the tile compressors."""

from __future__ import annotations

import numpy as np


def features(pixels: np.ndarray) -> np.ndarray:
    """Keep edges at pixel resolution and compare mean tone in 2x2 squares."""
    cells = pixels.astype(np.float32, copy=False)
    # Half the sum gives a uniform change the same total weight in both
    # sets of coordinates. A vector can contain one row pair or a full tile.
    # A general two-axis reduction dominates the cost on these small
    # arrays. Add horizontal neighbors first to keep the same rounding
    # order for fractional targets, then combine the two rows.
    rows = cells.reshape(len(cells), -1, 2, 8)
    top, bottom = rows[:, :, 0], rows[:, :, 1]
    blocks = top[:, :, ::2] + top[:, :, 1::2]
    blocks += bottom[:, :, ::2] + bottom[:, :, 1::2]
    blocks *= .5
    return np.concatenate((cells, blocks.reshape(len(cells), -1)), axis=1)


def distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances on small, exactly representable vectors."""
    x = a.astype(np.float32, copy=False)
    y = b.astype(np.float32, copy=False)
    # Keep the reduction order consistent for close matches. A threaded
    # BLAS can break ties differently on the overlapping tone windows and
    # spend more time waking its workers than doing these small products.
    costs = np.einsum("ik,jk->ij", x, y)
    costs *= -2
    costs += np.einsum("ij,ij->i", x, x)[:, None]
    costs += np.einsum("ij,ij->i", y, y)[None, :]
    return costs
