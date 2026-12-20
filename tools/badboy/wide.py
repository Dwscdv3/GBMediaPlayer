"""Optional full-band CGB track at the same byte rate as the midpoint layer.

A base code b plus four extra bits r select two wave samples and a pulse
level. DMG plays b, CGB plays the wave pair, and AGB averages b with the
pulse level. All three paths use the same three-bit gain per scanline.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy.signal import firwin, resample_poly
from scipy.spatial.distance import cdist

from . import audio, hifi
from .codec import CLOCK, DOTS, PRELOAD

_RATIO = Fraction(4 * CLOCK, DOTS * audio.SOURCE_RATE)
_DMG, _PULSE = 2., 1.75
_KEEP = 3  # candidates retained per gain and per DMG sample
_GAIN = np.arange(1, 9, dtype=np.float32)


@lru_cache(maxsize=1)
def _filters():
    # Position the two CGB samples a quarter DMG period either side
    # of the base sample. Keep the low-band and full-band phases equal.
    rate = audio.SOURCE_RATE
    t = np.arange(-64, 65) - rate / (4 * audio.RATE)
    shift = np.sinc(t) * np.kaiser(len(t), 9.2)
    low = audio._filters()[0]
    b = (rate / (2 * audio.RATE)) ** 2 / 24
    taps = .18 * low
    mid = len(taps) // 2
    taps[mid - 1:mid + 2] += .82 * np.array([b, 1 - 2*b, b])
    taps = np.convolve(taps, shift / shift.sum()).astype(np.float32)
    up = _RATIO.numerator
    phases = firwin(128 * up + 1, 16_200, fs=rate * up, window=("kaiser", 8.6))
    return taps, phases.astype(np.float32)


def targets(mono: np.ndarray, count: int) -> np.ndarray:
    """Desired signed amplitudes in order DMG, CGB earlier, CGB later, AGB."""
    if not count or not len(mono):
        return np.ones((count, 4), np.float32)
    taps, phases = _filters()
    start = len(taps) // 2
    filtered = np.convolve(mono, taps)[start:start + len(mono)]
    converted = resample_poly(filtered, _RATIO.numerator, _RATIO.denominator, window=phases)
    high = np.zeros(2 * count, np.float32)
    end = min(len(high), len(converted))
    high[:end] = converted[:end]
    base = audio.resample(mono, count)
    return audio.normalize(np.column_stack((base, high.reshape(-1, 2), base)))


def _geometry(points):
    # e² + o² + eo weights the average of a wave pair more than the
    # difference. A pulse error is halved when mixed with the base code.
    e, o, p = points.T
    return np.column_stack(((e + o) * np.sqrt(.75), (e - o) * .5,
                            p * np.sqrt(_PULSE / 4)))


def _centers(x, weight, b, rng):
    """Weighted k-means on three integer DAC levels, conditional on b."""
    points = _geometry(x)
    centers = np.full((16, 3), b, np.float32)
    dist = np.full(len(x), np.inf)
    for i in range(1, 16):
        delta = points - _geometry(centers[i - 1:i])
        dist = np.minimum(dist, (delta**2).sum(axis=1))
        prob = dist * weight
        if prob.sum() <= 1e-9:
            break
        centers[i] = np.rint(x[rng.choice(len(x), p=prob / prob.sum())])
    for _ in range(8):
        d = cdist(points, _geometry(centers), "sqeuclidean")
        group = d.argmin(axis=1)
        sums = [np.bincount(group, weight * v, minlength=16) for v in x.T]
        mass = np.bincount(group, weight, minlength=16)
        live = mass > 0
        means = np.stack(sums, axis=1)[live] / mass[live, None]
        codes = np.rint(means)
        for i in (0, 1):
            # Conditional optimum given the other half of the wave pair.
            codes[:, i] = np.rint(means[:, i] + .5 * (means[:, 1-i] - codes[:, 1-i]))
        new = centers.copy()
        new[live] = codes.clip(0, 15)
        if not live.all():
            ps = (d[np.arange(len(x)), group] + 1e-12) * weight
            pick = rng.choice(len(x), size=(~live).sum(), p=ps / ps.sum())
            new[~live] = np.rint(x[pick])
        if b == 8:
            new[0] = 8
        if np.array_equal(new, centers):
            break
        centers = new
    if b == 8:
        centers[[0, 8]] = centers[[8, 0]]  # padding and power-on code $88
    return centers


def _polish(x, weight, b, centers):
    """Replace redundant rounded centers with useful integer DAC triples."""
    triples, group = np.unique(np.rint(x), axis=0, return_inverse=True)
    mass = np.bincount(group.ravel(), weight)
    candidates = np.vstack((centers, triples[np.argsort(-mass)[:24]]))
    pool, index = np.unique(candidates, axis=0, return_inverse=True)
    selected = index.ravel()[:16].copy()
    if len(pool) <= 16:
        # Every candidate fits, including the fixed power-on code.
        selected = np.resize(np.arange(len(pool)), 16)
        if b == 8:
            pos = np.flatnonzero(selected == index.ravel()[8])[0]
            selected[[8, pos]] = selected[[pos, 8]]
        return pool[selected]

    distances = cdist(_geometry(pool), _geometry(x), "sqeuclidean")
    costs = (distances * weight).astype(np.float32)
    # A substitution competes with the other 15 entries at every sample.
    # Include the old entry among the candidates so the cost cannot rise.
    for _ in range(4):
        before = selected.copy()
        for i in range(16):
            if b == 8 and i == 8:
                continue
            other = costs[np.delete(selected, i)].min(axis=0)
            selected[i] = np.minimum(costs, other).sum(axis=1).argmin()
        if np.array_equal(before, selected):
            break
    return pool[selected]


def _fit(levels, gain, base, rng):
    points = levels[:, 1:].copy()
    points[:, 2] = 2 * points[:, 2] - base
    points = points.clip(0, 15)
    table = np.empty((16, 16, 4), np.float32)
    for b in range(16):
        take = np.flatnonzero(base == b)
        if not len(take):
            table[b] = b
            continue
        if len(take) > 6144:
            take = rng.choice(take, 6144, replace=False)
        x, weight = points[take], gain[take].astype(float)**2
        codes = _polish(x, weight, b, _centers(x, weight, b, rng))
        table[b, :, 0] = b
        table[b, :, 1:3] = codes[:, :2]
        table[b, :, 3] = .5 * (codes[:, 2] + b)
    return table.reshape(256, 4)


def train(z):
    """Fit 16 codebooks twice, first by peak and then by actual gain choices."""
    rng = np.random.default_rng(1)
    pairs = z.reshape(-1, 2, 4)
    if len(pairs) > 131072:
        pairs = pairs[rng.choice(len(pairs), 131072, replace=False)]
    peak = np.abs(pairs).max(axis=(1, 2))
    gain = np.ceil(peak / 15).clip(1, 8).repeat(2)
    levels = (pairs.reshape(-1, 4) / gain[:, None] + 15) * .5
    base = np.rint(levels[:, 0]).clip(0, 15)
    table = _fit(levels, gain, base, rng)
    if len(z) < 256:
        return table

    # Gain changes have a cost. Use contiguous spans so the training
    # pass can account for them while keeping its running time bounded.
    spans = z[:len(z) // 256 * 256].reshape(-1, 256, 4)
    if len(spans) > 256:
        spans = spans[np.random.default_rng(2).choice(len(spans), 256, replace=False)]
    samples = spans.reshape(-1, 4)
    index, gains = quantize(samples, table)
    gain = (gains.astype(np.float32) + 1).repeat(2)
    levels = (samples / gain[:, None] + 15) * .5
    return _fit(levels, gain, table[index, 0], np.random.default_rng(1))


def _candidates(z, levels):
    """Search both neighboring base codes, each with 16 possible extensions."""
    def transform(x):
        b, e, o, p = x.T
        return np.column_stack((b * np.sqrt(_DMG), (e + o) * np.sqrt(.75),
                                (e - o) * .5, p * np.sqrt(_PULSE)))

    reference = transform(levels)
    choices = np.empty((len(z), 8, _KEEP), np.uint8)
    for start in range(0, len(z), 16384):
        data = z[start:start + 16384]
        sel = choices[start:start + len(data)].reshape(-1, _KEEP)
        samples = (data[:, None] / _GAIN[:, None]).reshape(-1, 4)
        lower = np.floor(7.5 + samples[:, 0] * .5).clip(0, 14)
        points = transform(samples)
        for b in range(15):
            rows = np.flatnonzero(lower == b)
            if not len(rows):
                continue
            d = cdist(points[rows], reference[16*b:16*b + 32], "sqeuclidean")
            for i in range(_KEEP):
                index = d.argmin(axis=1)
                sel[rows, i] = 16*b + index
                d[np.arange(len(rows)), index] = np.inf
    return choices


def _transition(prev, curr, level, diff):
    # DMG and AGB gain changes occur slightly before the sample boundary.
    # Discourage hiss on those outputs, and in-band noise on CGB.
    cost = prev[:, :, None, 2] * curr[:, None, :, 1] + .4 * diff**2
    for col, weight, corr, early in ((0, _DMG, .58, audio.EARLY), (3, _PULSE, .42, 6.5/114)):
        x, y = prev[:, :, None, col], curr[:, None, :, col]
        step = level[:, :, None, col] * (early / 2) * diff
        cost += weight * ((2-corr)*step*(x+y) + (5-corr)*step**2 - corr*x*y)
    return cost


def _search(index, z, levels):
    """Viterbi path. Only the second code of each line survives into the next."""
    length, batch = len(index) // 2, index.shape[1]
    values = levels[index]
    error = values * _GAIN[None, None, :, None, None] - z[:, :, None, None]
    d, e, o, p = np.moveaxis(error, -1, 0)
    cost = _DMG*d**2 + e**2 + o**2 + e*o + _PULSE*p**2
    # The two DMG samples within each scanline must share a gain.
    same = cost[1::2, :, :, None, :] + o[::2, ..., None] * e[1::2, :, :, None, :]
    same -= .58 * _DMG * d[::2, ..., None] * d[1::2, :, :, None, :]
    same -= .42 * _PULSE * p[::2, ..., None] * p[1::2, :, :, None, :]
    states = 8 * _KEEP
    diff = np.subtract.outer(_GAIN.repeat(_KEEP), _GAIN.repeat(_KEEP)).T
    error = error.reshape(2 * length, batch, states, 4)
    values = values.reshape(error.shape)
    first = np.empty((length, batch, states), np.uint8)
    last = np.empty((length, batch, 8, _KEEP), np.uint8)
    score = cost[0]
    for i in range(length):
        if i:
            j = 2*i - 1
            edge = _transition(error[j], error[j+1], values[j], diff)
            edge += score.reshape(batch, states, 1)
            first[i] = edge.argmin(axis=1)
            score = edge.min(axis=1).reshape(batch, 8, _KEEP) + cost[j+1]
        pair = score[..., None] + same[i]
        last[i] = pair.argmin(axis=2)
        score = pair.min(axis=2)
    state = score.reshape(batch, states).argmin(axis=1)
    path = np.empty((batch, 2 * length), np.uint8)
    rows = np.arange(batch)
    for i in reversed(range(length)):
        path[:, 2*i+1] = state
        gain = state // _KEEP
        state = gain * _KEEP + last[i, rows, gain, state % _KEEP]
        path[:, 2*i] = state
        if i:
            state = first[i, rows, state]
    return path


def quantize(z, table):
    if len(z) % 2:
        raise ValueError("Wide audio needs two sample pairs per scanline")
    levels = table * 2 - 15
    candidates = _candidates(z, levels)
    # Include neighboring samples in parallel blocks, discarding the guards.
    length, guard, batch = 256, 12, 192
    pad = (-len(z)) % length

    def groups(x, fill):
        shape = ((guard, guard + pad),) + ((0, 0),) * (x.ndim - 1)
        data = np.pad(x, shape, constant_values=fill)
        view = np.lib.stride_tricks.sliding_window_view(data, length + 2*guard, axis=0)
        return np.moveaxis(view[::length], -1, 0)

    if not len(z):
        return np.empty(0, np.uint8), np.empty(0, np.uint8)
    windows, targets = groups(candidates, 136), groups(z, 1)
    paths = np.empty((windows.shape[1], length), np.uint8)
    for i in range(0, len(paths), batch):
        sel = slice(i, i + batch)
        path = _search(windows[:, sel], targets[:, sel], levels)
        paths[sel] = path[:, guard:guard+length]
    state = paths.ravel()[:len(z)]
    gain = state // _KEEP
    return candidates[np.arange(len(z)), gain, state % _KEEP], gain[::2]


def pack(index, gains, table):
    """Return stream bytes and two aligned ROM0 pages for wave and pulse."""
    pcm, volume, extra = hifi.pack(index >> 4, gains, index & 15)
    code = np.frombuffer(extra, np.uint8)
    extra = ((code << 4) | (code >> 4)).tobytes()
    wave = (table[:, 1] * 16 + table[:, 2]).astype(np.uint8)
    pulse = ((2 * table[:, 3] - table[:, 0]) * 16 + 15).astype(np.uint8)
    return (pcm, volume, extra), wave.tobytes() + pulse.tobytes()


def soundtrack(mono: np.ndarray, total_lines: int):
    z = targets(mono, 2 * (total_lines - PRELOAD))
    table = train(z)
    return pack(*quantize(z, table), table)
