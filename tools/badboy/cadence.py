"""Optional motion-aware distribution of integer LCD refreshes."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

MAX_PHASE = .6  # refreshes, just beyond nearest rounding's half-refresh bound


def activity(luma: np.ndarray) -> np.ndarray:
    """Average both neighboring transitions, returning mean absolute and RMS luma change."""
    if len(luma) < 2:
        return np.zeros((len(luma), 2), np.float64)
    changes = np.empty((len(luma) + 1, 2), np.float64)
    for i in range(0, len(luma) - 1, 64):
        delta = np.diff(luma[i:i + 65].astype(np.int16), axis=0)
        mean = np.abs(delta).mean(axis=(1, 2))
        rms = np.sqrt(np.square(delta, dtype=np.float32).mean(axis=(1, 2)))
        changes[i + 1:i + 1 + len(delta)] = np.column_stack((mean, rms))
    changes[0], changes[-1] = changes[1], changes[-2]
    return (changes[1:] + changes[:-1]) * .5


def distribute(nearest: np.ndarray, interval: Fraction, luma: np.ndarray,
               minimum: np.ndarray) -> np.ndarray:
    """Put exceptional short or long holds near quieter transitions.

    A boundary can be rounded up or down. Only consider the other choice
    within 0.6 refreshes of its nominal timestamp. Require the normal
    floor/ceil durations and enough time to decode the next picture.
    The start, last picture and end (possibly trimmed) stay fixed.
    """
    n = len(nearest) - 1
    if len(luma) != n or len(minimum) != n - 1:
        raise ValueError("Cadence inputs must match the movie length")
    if n < 3 or interval.denominator == 1:
        return nearest
    period = float(interval)
    nominal = np.arange(n) * period
    base = nearest[:-1]
    other = base + np.where(nominal >= base, 1, -1)
    starts = np.column_stack((base, other))
    error = np.abs(starts - nominal[:, None])
    total = error ** 2
    total[error > MAX_PHASE + 1e-10] = np.inf
    if not np.isfinite(total[1:-1, 1]).any():
        return nearest
    spans = starts[1:, None, :] - starts[:-1, :, None]
    allowed = ((spans >= np.floor(period)) & (spans <= np.ceil(period))
               & (spans >= minimum[:, None, None]))
    # Sparse moving contours should count even on a nearly blank screen.
    mean, rms = activity(luma).T
    weight = mean + .15 * rms
    penalty = weight[:-1, None, None] * (spans - period) ** 2
    penalty[~allowed] = np.inf

    # Minimize squared timestamp error plus squared duration error
    # weighted by motion. State zero (nearest) wins exact ties.
    parent = np.empty((n, 2), np.uint8)
    for i in range(1, n):
        cost = total[i - 1, :, None] + penalty[i - 1]
        parent[i] = cost.argmin(axis=0)
        total[i] += cost.min(axis=0)
    if not np.isfinite(total[-1, 0]):
        raise ValueError("No feasible LCD cadence")
    state = 0
    ticks = nearest.copy()
    for i in reversed(range(1, n)):
        ticks[i] = starts[i, state]
        state = parent[i, state]
    return ticks


def changes(ticks, nearest):
    """Store consecutive equal displacements as [first, end, delta] runs."""
    shift = ticks[:-1] - nearest[:-1]
    edges = np.flatnonzero(np.diff(shift, prepend=0, append=0))
    return [[int(i), int(j), int(shift[i])] for i, j in zip(edges, edges[1:]) if shift[i]]


def restore(nearest, interval, runs):
    """Reconstruct an exact timeline without the source movie."""
    if not isinstance(runs, list):
        raise ValueError("Invalid cadence records")
    ticks = nearest.copy()
    end = 1
    for item in runs:
        if (not isinstance(item, list) or len(item) != 3
                or any(type(x) is not int for x in item)):
            raise ValueError("Invalid cadence record")
        first, stop, delta = item
        if not end <= first < stop <= len(ticks) - 2 or abs(delta) != 1:
            raise ValueError("Invalid cadence range")
        ticks[first:stop] += delta
        end = stop
    period = float(interval)
    spans = np.diff(ticks[:-1])
    error = ticks[:-1] - np.arange(len(ticks) - 1) * period
    if (ticks[-1] <= ticks[-2] or np.abs(error).max() > MAX_PHASE + 1e-10
            or (spans < np.floor(period)).any() or (spans > np.ceil(period)).any()):
        raise ValueError("Invalid LCD timeline")
    return ticks
