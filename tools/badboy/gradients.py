"""Screen smooth gradients in high-contrast animation without stippling edges."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

from .codec import pack_tiles
from .media import _BAYER, convert


def _range(y, width):
    window = (1, width, width)
    return maximum_filter(y, size=window) - minimum_filter(y, size=window)


def _weights(luma, batch):
    # Estimate how much tone the nearest shade would lose in broad flat
    # areas. A sharp black/white contour contributes nothing to this score.
    squared = ((np.arange(256, dtype=np.float32) + 42) % 85 - 42) ** 2
    gain = np.empty(len(luma), np.float32)
    for i in range(0, len(luma), batch):
        y = luma[i:i + batch]
        smooth = _range(y, 9) <= 12
        rms = np.sqrt(np.where(smooth, squared[y], 0).mean(axis=(1, 2)))
        gain[i:i + len(y)] = np.clip((rms - 3) / 4, 0, 1)
    return gain


def _screen(raw, ids, gain, pattern):
    # Slightly smooth compression noise, with an edge-aware blend so
    # lettering, fingers and other narrow contours keep their positions.
    lo = minimum_filter(raw, size=(1, 3, 3))
    hi = maximum_filter(raw, size=(1, 3, 3))
    span = (hi - lo).astype(np.float32)
    y = raw.astype(np.float32)
    low = gaussian_filter(y, (0, 1.1, 1.1), truncate=2.5)
    # The Gaussian reaches further than the edge detector. Clamp it to
    # the samples on this side of the edge to avoid a row of stray dots.
    y += (np.clip(low, lo, hi) - y) * np.clip((20 - span) / 16, 0, 1)
    # Only mix adjacent source pictures with very close local luminance.
    delta = np.diff(y, axis=0)
    correction = delta * (.32 * np.clip(1 - (delta / 6) ** 2, 0, 1))
    correction[np.diff(ids) != 1] = 0
    y[:-1] += correction
    y[1:] -= correction
    weight = (1 - np.clip((span - 24) / 72, 0, 1)) * gain[ids, None, None]
    return np.rint((y + pattern * weight) / 85).clip(0, 3).astype(np.uint8)


def gradients(luma: np.ndarray, dither: float = 1, *, batch: int = 64) -> np.ndarray:
    """Favor the nearest shade on silhouettes and fixed dots on broad ramps."""
    if not 0 <= dither <= 1 or batch <= 0:
        raise ValueError("Expected a dither strength in [0, 1] and a positive batch size")
    tiles = convert(luma)
    if not dither:
        return tiles
    gain = _weights(luma, batch)
    active = np.flatnonzero(gain)
    h, w = luma.shape[1:]
    pattern = np.tile((_BAYER - 7.5) * (85 / 16 * dither), (h // 4, w // 4))
    previous = None
    for i in range(0, len(active), batch):
        # One picture of overlap for the temporal filter, plus one more
        # for the lookahead that rejects isolated one-frame flashes.
        lo = max(0, i - 1)
        ids = active[lo:i + batch + 2]
        raw = luma[ids]
        shades = _screen(raw, ids, gain, pattern)
        start = i - lo
        stop = min(start + batch, len(ids))
        for j in range(start, stop):
            if previous is not None and j + 1 < len(ids) and ids[j + 1] - ids[j - 1] == 2:
                samples = raw[j - 1:j + 2]
                steady = samples.max(axis=0) - samples.min(axis=0) <= 5
                np.copyto(shades[j], previous, where=steady & (previous == shades[j + 1]))
            shades[j][raw[j] == 0] = 0
            shades[j][raw[j] == 255] = 3
            previous = shades[j]
        tiles[ids[start:stop]] = pack_tiles(3 - shades[start:stop])
    return tiles
