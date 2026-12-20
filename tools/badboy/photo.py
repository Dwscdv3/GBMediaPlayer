"""Local contrast and temporally stable dithering for live footage."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

from .codec import pack_tiles
from .media import _BAYER


def _detail(block: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Suppress small fluctuations using both neighbors. Large changes
    # contribute zero so cuts and moving contours stay in their own frame.
    y = block.astype(np.float32)
    delta = np.diff(y, axis=0)
    correction = .3 * delta * np.maximum(1 - (delta / 16) ** 2, 0)
    y[1:] -= correction
    y[:-1] += correction

    fine = y - gaussian_filter(y, (0, .88, .88), truncate=2.6)
    broad = y - uniform_filter(y, size=(1, 9, 9))
    # Emphasize small details more than wide outlines. Taper the contrast
    # curve at both endpoints to keep dark fades and highlights visible.
    detail = 30 * np.tanh((.90 * fine + .30 * broad) / 30)
    mid = y - 128
    tone = (y + .04 * mid * (1 - (mid / 128) ** 2) + detail).clip(0, 255)
    # Keep the sharpening concentrated on narrow lines. Boosting whole
    # patches changes their shade as an edge passes through them. Restore
    # some lower-contrast detail at a wider scale for features like eyes.
    correction = gaussian_filter(tone - y, (0, .6, .6))
    tone = (tone - .8 * correction).clip(0, 255)
    band = y - gaussian_filter(y, (0, 1.9, 1.9)) - fine
    tone = (tone + .4 * band * np.maximum(0, 1 - np.abs(fine) / 16)).clip(0, 255)
    edge = np.minimum(np.abs(fine) / 18, 1)
    fade = np.maximum(0, 1 - np.minimum(y, 255 - y) / 64)
    return tone, edge, fade


def _screens(h: int, w: int, strength: float):
    # Blending 2x2 and 4x4 thresholds makes midtones cheaper to encode.
    # In the top and bottom quarter, recover all 16 threshold positions.
    small = np.tile(_BAYER[:2, :2] - 6, (2, 2))
    large = _BAYER - 7.5
    middle = (small + large) * (.5 * strength * 85 / 16)
    ends = large * (min(strength / .87, 1) * 85 / 16)
    repeat = (h // 4, w // 4)
    return np.tile(middle, repeat), np.tile(ends - middle, repeat)


def _balance(target, raw, tone, edge, fade, dither):
    """Correct local brightness while keeping the dots on a fixed screen."""
    # Keep more of the contrast boost at edges such as eyes and outlines.
    reference = raw + (.42 + .35 * edge) * (tone - raw)
    strength = (2 * min(dither / .87, 1)) * np.maximum(0, 1 - 1.5 * fade)
    approx = np.rint(target / 85).clip(0, 3) * 85
    # Reconsider one position of each 2x2 cell at a time. The next phase
    # sees the new error, so adjacent dots need not correct the same patch
    # twice. Exclude the old value at the center of the Gaussian when
    # computing the threshold for its replacement.
    sigma = .9
    center = 1 / np.exp(-.5 * (np.arange(-4, 5) / sigma)**2).sum()**2
    for y, x in ((0, 0), (1, 1), (0, 1), (1, 0)):
        pos = np.s_[:, y::2, x::2]
        # Mirroring without repeating the boundary pixel preserves the
        # alternating screen phase all the way to the four corners.
        error = gaussian_filter(approx - reference, (0, sigma, sigma), mode="mirror")
        adjust = np.float32(center) * (approx[pos] - target[pos]) - error[pos]
        target[pos] += strength[pos] * adjust
        approx[pos] = np.rint(target[pos] / 85).clip(0, 3) * 85
        approx[raw == 0] = 0
        approx[raw == 255] = 255
    return approx / 85


def _ordered(prepare, starts):
    """Bound the number of live batches and always return them in film order."""
    # SciPy's independent spatial filters can run on multiple cores.
    # Keep the deadband serial: each decision needs the preceding display.
    workers = min(4, os.cpu_count() or 1)
    if workers == 1 or len(starts) < 8:
        yield from map(prepare, starts)
        return
    with ThreadPoolExecutor(workers) as pool:
        pending = deque()
        for start in starts:
            pending.append(pool.submit(prepare, start))
            if len(pending) > workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def photograph(luma: np.ndarray, dither: float, *, batch: int = 8) -> np.ndarray:
    """Quantize to four shades with one frame of lookahead and a motion deadband."""
    if not 0 <= dither <= 1 or batch <= 0:
        raise ValueError("Expected a dither strength in [0, 1] and a positive batch size")
    n, h, w = luma.shape
    middle, shift = _screens(h, w, dither)
    tiles = np.empty((n, h * w // 64), dtype="V16")
    last = None

    def prepare(start):
        # Overlap by one on either side, including at a batch boundary.
        end = min(n, start + batch)
        lo = max(start - 1, 0)
        use = slice(start - lo, end - lo)
        tone, edge, fade = (x[use] for x in _detail(luma[lo:end + 1]))
        target = tone + (middle + fade * shift) * (1 - .5 * edge)
        if dither:
            # Near a native shade, leave enough dots to carry small
            # changes in brightness. Keep the original screen in fades.
            distance = np.abs(tone - np.rint(tone / 85) * 85)
            gate = np.clip((24 - distance) / 20, 0, 1) * np.maximum(0, 1 - 1.2 * fade)
            target += .17 * gate * (middle + shift)
            shades = _balance(target, luma[start:end], tone, edge, fade, dither).astype(np.uint8)
        else:
            shades = np.rint(target / 85).clip(0, 3).astype(np.uint8)
        return start, end, tone, target, shades

    for start, end, tone, target, shades in _ordered(prepare, range(0, n, batch)):
        for j, frame in enumerate(shades):
            i = start + j
            raw = luma[i]
            if last is not None:
                # Near a threshold retain the previous shade on quiet
                # pixels. Release it immediately for motion and at black.
                motion = np.abs(raw.astype(np.float32) - luma[i - 1])
                margin = (8 + 6 * min(dither / .87, 1)) * np.maximum(0, 1 - motion / 26)
                margin = np.minimum(margin, np.minimum(tone[j], 255 - tone[j]) / 5)
                np.copyto(frame, last, where=np.abs(target[j] - last * 85) < 42.5 + margin)
            frame[raw == 0] = 0
            frame[raw == 255] = 3
            last = frame
        tiles[start:end] = pack_tiles(3 - shades)
    return tiles
