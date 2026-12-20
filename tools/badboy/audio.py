"""Quantize a mono soundtrack for the scanline-synchronous player."""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy.signal import firwin, resample_poly

from .codec import CLOCK, DOTS, PRELOAD

RATE = 2 * CLOCK / DOTS
SOURCE_RATE = 48_000
_RATIO = Fraction(2 * CLOCK, DOTS * (SOURCE_RATE // 2))
# The write of NR50 finishes four M-cycles before the CH3 low-nibble fetch.
EARLY = 4 / 57
# A little positive correlation between errors reduces high-frequency hiss.
FEEDBACK = .18


@lru_cache(maxsize=1)
def _filters():
    # The DAC holds each level for one sample. Approximate the average
    # over that interval to damp spectral images. The three taps match
    # the second moment of a rectangular window one DAC sample wide.
    b = (SOURCE_RATE / RATE) ** 2 / 24
    antialias = firwin(321, 8_750, fs=SOURCE_RATE, window=("kaiser", 8.6))
    antialias = np.convolve(antialias, [b, 1 - 2 * b, b]).astype(np.float32)
    # At 24 kHz the source is already band-limited below 9.2 kHz. A
    # short sinc per phase interpolates at exactly 16,384 / 21,375.
    up = _RATIO.numerator
    phases = firwin(24 * up + 1, SOURCE_RATE // 4, fs=(SOURCE_RATE // 2) * up,
                    window=("kaiser", 8.6)).astype(np.float32)
    return antialias, phases


def resample(mono: np.ndarray, samples: int) -> np.ndarray:
    """Render a 48 kHz mono source on the exact fractional DMG clock."""
    wave = np.zeros(samples, dtype=np.float32)
    if not samples or not len(mono):
        return wave
    antialias, phases = _filters()
    reduced = resample_poly(mono, 1, 2, window=antialias)
    up, down = _RATIO.numerator, _RATIO.denominator
    converted = resample_poly(reduced, up, down, window=phases)
    count = min(samples, (len(mono) * up + 2 * down - 1) // (2 * down))
    wave[:count] = converted[:count]
    return wave


def odd_samples(wave: np.ndarray) -> np.ndarray:
    """Interpolate the band-limited stream at t + 1/2, keeping its length."""
    if not len(wave):
        return np.empty(0, np.float32)
    # A symmetric half-sample sinc centered between adjacent input samples.
    # Zero padding lets the same expression handle the end of a short clip.
    radius = 64
    centers = np.arange(-radius, radius) + .5
    kernel = np.sinc(centers) * np.kaiser(2 * radius, 8.6)
    padded = np.pad(wave, (radius - 1, radius))
    return np.convolve(padded, (kernel / kernel.sum()).astype(np.float32), mode="valid")


def normalize(wave: np.ndarray) -> np.ndarray:
    """Convert to signed DAC units with silence at power-on code 8."""
    if not wave.size:
        return np.empty_like(wave, dtype=np.float32)
    magnitude = np.abs(wave)
    # NumPy 1.x and 2.x infer different precision for a Python quantile.
    # Keep the rank and the final value on the float32 sample grid. A
    # one-ulp difference can change which gain path wins a close tie.
    last = magnitude.size - 1
    rank = np.float32(last) * np.float32(.9999)
    fraction = np.float64(float(rank) / max(1, last))
    limit = float(magnitude.max()) * .9
    level = np.quantile(magnitude, fraction, overwrite_input=True)
    peak = max(float(np.float32(level)), limit, 1e-6)
    # The analog DAC has negative slope. A one-unit DC bias puts silence
    # on a real amplitude, avoiding chatter between the two middle codes.
    return 1 + wave * (-119 / peak)


def _level(x):
    """CH3 has 16 uniformly spaced DAC levels, with zero between 7 and 8."""
    return np.rint(7.5 + x * .5).clip(0, 15) * 2 - 15


def midpoint_target(sample, left, right):
    """Shape midpoint noise for CGB playback and the two-pulse average."""
    # The pulse route averages the left and middle samples. Both adjacent
    # pairs contribute to the CGB in-band error, giving the left error
    # roughly twice the weight of the right.
    return sample - .625 * left - .3125 * right


def _midpoint_cost(sample, left, right, gain):
    target = midpoint_target(sample, left, right)
    level = _level(target / gain) * gain
    return .5 * ((level - target) ** 2 + .1 * (level - sample) ** 2)


def _gain_paths(pairs, extra):
    """Eight-state Viterbi search with error feedback on each surviving path."""
    length, blocks, _ = pairs.shape
    gains = np.arange(1, 9, dtype=np.float32)
    old, new = gains[:, None], gains[None, :]
    # Split the effect of an early volume change between the two neighbors.
    shift = (new - old) * (EARLY / 2)
    effective = old + shift
    penalty = .5 * (new - old) ** 2
    score = np.zeros((blocks, 8), np.float32)
    error = np.zeros_like(score)
    parent = np.empty((length, blocks, 8), np.uint8)
    samples = np.empty((length, blocks, 8, 2), np.int8)
    ids, states = np.arange(blocks), np.arange(8)
    if extra is not None:
        # The first midpoint sits inside one gain interval. Estimate its
        # error for each candidate gain before searching transitions.
        raw = pairs[..., None]
        residual = _level(raw / gains) * gains - raw
        inside = _midpoint_cost(extra[:, :, 0, None], residual[:, :, 0],
                                residual[:, :, 1], gains)
    for i in range(length):
        # Each edge chooses the preceding high and current low nibble.
        high = pairs[i - 1, :, 1, None, None] if i else 0
        low = pairs[i, :, 0, None, None]
        target = high + FEEDBACK * error[:, :, None]
        h = _level(target / effective)
        eh = effective * h - high
        step = h * shift
        l = _level((low - step + FEEDBACK * eh) / new)
        el = new * l + step - low
        cost = ((effective * h - target) ** 2 + (el - FEEDBACK * eh) ** 2
                + 3 * step**2 + penalty + score[:, :, None])
        if extra is not None and i:
            # The second midpoint straddles two intervals. It still plays
            # with the old gain. Include it here to avoid clipping peaks
            # between two quiet base samples.
            cost += _midpoint_cost(extra[i - 1, :, 1, None, None], eh - step,
                                   el - step, old)
        parent[i] = cost.argmin(axis=1)
        pick = (ids[:, None], parent[i], states)
        score, error = cost[pick], el[pick]
        if extra is not None:
            score += inside[i]
        samples[i, :, :, 0], samples[i, :, :, 1] = h[pick], l[pick]

    state = score.argmin(axis=1)
    path = np.empty((blocks, length), np.uint8)
    levels = np.empty((blocks, length, 2), np.int8)
    for i in reversed(range(length)):
        path[:, i] = state
        levels[:, i] = samples[i, ids, state]
        state = parent[i, ids, state]
    return levels, path


def quantize_dac(
    target: np.ndarray, extra: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select the base codes and shared gains, accounting for optional midpoints."""
    if len(target) % 2:
        raise ValueError("A scanline must contain two samples")
    if not len(target):
        return np.empty(0, np.uint8), np.empty(0, np.uint8)
    pairs = target.reshape(-1, 2)

    # Overlap parallel blocks so gain choices near each seam see both sides.
    length, guard, batch = 128, 6, 256
    pad = (-len(pairs)) % length

    def windows(data):
        padded = np.pad(data, ((guard, pad + guard), (0, 0)), constant_values=1)
        view = np.lib.stride_tricks.sliding_window_view(padded, length + 2 * guard, axis=0)
        return view[::length].transpose(2, 0, 1)

    blocks = windows(pairs)
    middle = windows(extra.reshape(pairs.shape)) if extra is not None else None
    paths = np.empty((blocks.shape[1], length), np.uint8)
    levels = np.empty(paths.shape + (2,), np.int8)
    stop = guard + length
    for start in range(0, len(paths), batch):
        sel = slice(start, start + batch)
        context = np.ascontiguousarray(middle[:, sel]) if middle is not None else None
        q, g = _gain_paths(np.ascontiguousarray(blocks[:, sel]), context)
        paths[sel] = g[:, guard:stop]
        levels[sel, :, 0] = q[:, guard:stop, 1]
        levels[sel, :, 1] = q[:, guard + 1:stop + 1, 0]
    paths = paths.ravel()[:len(pairs)]
    levels = levels.reshape(-1, 2)[:len(pairs)]
    # Neighboring blocks need not agree on their overlap. Re-evaluate
    # the transitions at the seams using the actual selected gains.
    j = np.arange(length, len(pairs), length)
    old, new = paths[j - 1].astype(np.float32) + 1, paths[j].astype(np.float32) + 1
    shift = (new - old) * (EARLY / 2)
    h = _level(pairs[j - 1, 1] / (old + shift))
    levels[j - 1, 1] = h
    levels[j, 0] = _level((pairs[j, 0] - h * shift) / new)
    return ((levels.ravel() + 15) // 2).astype(np.uint8), paths


def quantize(wave: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use three spare bits per line for finer amplitude steps than 4-bit PCM."""
    return quantize_dac(normalize(wave))


def pack_pcm(values: np.ndarray) -> bytes:
    # At each low-nibble fetch, CH3 accepts the byte for its next lap:
    # 31 samples later it reads the high nibble, then the low one.
    samples = np.pad(values, (PRELOAD * 2, 33), constant_values=8)
    pcm = (samples[31::2] << 4) | samples[32::2]
    return pcm.tobytes()


def soundtrack(mono: np.ndarray, total_lines: int) -> tuple[bytes, bytes]:
    data = resample(mono, (total_lines - PRELOAD) * 2)
    values, gains = quantize(data)
    return pack_pcm(values), np.pad(gains, (PRELOAD, 1)).tobytes()
