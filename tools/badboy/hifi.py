"""Interleaved CGB track. The DMG can skip every extension byte."""

from __future__ import annotations

import numpy as np

from .audio import midpoint_target, normalize, odd_samples, pack_pcm, quantize_dac, resample
from .codec import PRELOAD


def pack(values: np.ndarray, gains: np.ndarray, extra: np.ndarray) -> tuple[bytes, bytes, bytes]:
    """Store corresponding even/odd samples with the base track's wave-RAM delay."""
    return pack_pcm(values), np.pad(gains, (PRELOAD, 1)).tobytes(), pack_pcm(extra)


def extend(data: np.ndarray, values: np.ndarray, gains: np.ndarray, feedback=.65) -> np.ndarray:
    """Add intermediate samples to an already encoded, immutable base track."""
    target = normalize(data)
    gain = np.repeat(gains.astype(np.float32) + 1, 2)
    even = (2 * values.astype(np.float32) - 15) * gain
    odd = 1 + odd_samples(target - 1) - feedback * (even - target)
    return np.clip(np.rint(7.5 + odd * .5 / gain), 0, 15).astype(np.uint8)


def quantize(data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Choose one line gain for all four samples, including peaks between base codes."""
    # The two phases use the same scale, even if the peak falls on an odd sample.
    targets = normalize(np.column_stack((data, odd_samples(data))))
    even, odd = targets[:, 0], targets[:, 1]
    values, gains = quantize_dac(even, odd)
    gain = np.repeat(gains.astype(np.float32) + 1, 2)
    error = (2 * values.astype(np.float32) - 15) * gain - even
    following = np.zeros_like(error)
    following[:-1] = error[1:]
    target = midpoint_target(odd, error, following)
    extra = np.rint(7.5 + target * .5 / gain).clip(0, 15).astype(np.uint8)
    return values, gains, extra


def soundtrack(mono: np.ndarray, total_lines: int) -> tuple[bytes, bytes, bytes]:
    data = resample(mono, (total_lines - PRELOAD) * 2)
    return pack(*quantize(data))
