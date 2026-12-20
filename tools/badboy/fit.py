"""Search measured cartridge sizes without shortening the requested clip."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .codec import BANK, Encoder, Movie, Stream
from .patterns import Patterns, learn
from .similarity import Changes, merge, train_dictionary
from .subtiles import Alternatives, alternatives
from .temporal import temporal_merge


@dataclass
class Fit:
    encoder: Encoder
    changes: Changes
    stream: Stream
    cap: int
    attempts: list[dict]
    temporal: bool = False


def _base(movie: Movie, width: int, limit: int) -> int:
    base = BANK + width * (movie.total_lines + 1)
    if base > limit:
        raise ValueError(f"Timing and audio alone need {base:,} bytes. "
                         "Use a shorter --duration, --audio-mode standard or --no-audio.")
    return base


def _search(original, width, limit, loads, low_bytes, high_bytes, reduce, *,
            first=None, temporal=False) -> Fit:
    """Measure every candidate from the original pictures without compounding errors."""
    base = _base(original, width, limit)
    below, above = 0, len(loads) - 1
    attempts = []
    best = None
    while above > below:
        slope = (limit - low_bytes) / max(1, high_bytes - low_bytes)
        target = loads[below] + slope * (loads[above] - loads[below])
        guess = int(np.searchsorted(loads, target, side="right")) - 1
        cap = max(below + int(best is not None), min(above - 1, guess))
        if first is not None and not attempts:
            cap = first
        if len(attempts) >= 6:
            # Always try the static-only case before giving up.
            if best is not None:
                break
            cap = 0
        movie, changes = reduce(cap)
        changes.tiles_saved = int((original.counts - movie.counts).sum())
        encoder = Encoder(movie)
        stream = encoder.schedule(width)
        used = BANK + len(stream.data)
        label = "upload_target" if temporal else "private_cap"
        attempts.append({label: cap, "bytes": used})
        if used <= limit:
            if best is None or changes.squared_error < best.changes.squared_error:
                best = Fit(encoder, changes, stream, cap, attempts, temporal)
            below, low_bytes = cap, used
            if limit - used < (limit - base) * .02:
                break
        else:
            above, high_bytes = cap, used
        if best is not None and above <= below + 1:
            break
    if best is None:
        raise ValueError(f"No measured tile budget fits in {limit:,} bytes. "
                         "Try --no-audio, --duration or a lower --fps.")
    return best


def _sample(movie: Movie) -> Movie:
    """Take twelve short spans distributed over a long video."""
    # Use adjacent pictures to measure the back-buffer hit rate. Retain
    # the original time budget before each sampled frame, even at a cut.
    length = len(movie.frames)
    starts = np.linspace(0, length - 20, 12, dtype=int)
    ids = (starts[:, None] + np.arange(20)).ravel()
    durations = np.append(np.diff(movie.ticks)[ids[1:] - 1], 2)
    return replace(movie, frames=movie.frames[ids], limits=movie.limits[ids],
                   counts=movie.counts[ids], ticks=np.r_[0, durations.cumsum()],
                   chapters=(), luma=movie.luma[ids] if movie.luma is not None else None)


def _payload(movie: Movie, width: int, length: int, book: Patterns | None = None) -> int:
    stream = Encoder(movie, book).schedule(width)
    return round((len(stream.data) - stream.lines * width) * length / len(movie.frames))


def _forecast(movie: Movie, book: Patterns, choices: Alternatives,
              width: int, available: int, upper: int):
    """Estimate the upload cap from the temporal encoder's own rate curve."""
    sample = _sample(movie)

    def measure(cap):
        reduced, _ = temporal_merge(sample, choices.costs, cap, adaptive=choices)
        return _payload(reduced, width, len(movie.frames), book)

    # Estimate a local slope, aiming for the middle of the accepted 2%
    # range. Only a subsequent complete encode can authorize the build.
    target = available * .99
    lo, hi = 0, upper
    a, b = low, high = measure(lo), measure(hi)
    if high <= available:
        # The top setting already fits the estimate. Try the full budget
        # before reducing uploads to make room for a prediction margin.
        return upper, low, high
    for _ in range(2):
        cap = int(np.clip(lo + (target - a) * (hi - lo) / max(b - a, 1), lo, hi))
        if cap in (lo, hi):
            break
        size = measure(cap)
        if size > target:
            hi, b = cap, size
        else:
            lo, a = cap, size
    first = int(np.clip(lo + (target - a) * (hi - lo) / max(b - a, 1), lo, hi))
    return first, low, high


def fit_motion(original: Movie, width: int, limit: int, *, preflight=False) -> Fit | None:
    """Search an upload target. Skip the preliminary encode only for dense footage."""
    base = _base(original, width, limit)
    n = len(original.frames)
    if preflight and n >= 960:
        # Measure the independent-frame path itself. Even the most generous
        # temporal setting already reuses VRAM and substitutes short codes,
        # so its size can underestimate the ordinary stream by a large margin.
        ordinary, _ = merge(_sample(original))
        if _payload(ordinary, width, n) <= (limit - base) * 1.10:
            return None
    trained = train_dictionary(original, motion=True)
    book = learn(trained.tiles, trained.frames, trained.common)
    choices = alternatives(trained, book)
    upper = min(trained.capacity, int(trained.counts.max()))
    first = None
    if n >= 960:
        first, low, high = _forecast(trained, book, choices, width, limit - base, upper)
    else:
        # Tiny clips are cheaper to measure than to sample.
        low = int(.7 * trained.frames.size)
        high = low + upper * n * 10

    def reduce(cap):
        return temporal_merge(trained, choices.costs, cap, adaptive=choices)

    return _search(original, width, limit, np.arange(upper + 2), base + low, base + high,
                   reduce, first=first, temporal=True)


def fit(original: Movie, current: Encoder, schedule: Stream, limit: int,
        *, rms: float = 0, max_tiles: int | None = None, photo: bool = False) -> Fit:
    """Trade more private tiles for lower error, using measured banked sizes."""
    width = schedule.width
    if photo and not rms and max_tiles is None:
        return fit_motion(original, width, limit)

    base = _base(original, width, limit)
    counts = current.movie.counts
    above = int(counts.max())
    if max_tiles is not None:
        above = min(above, max_tiles)
    if above == 0:
        raise ValueError("The map and audio alone exceed the requested cartridge size.")

    trained = None

    def reduce(cap):
        nonlocal trained
        if cap <= 128 and trained is None:
            trained = train_dictionary(original)
        source = trained if cap <= 128 else original
        return merge(source, rms=rms, max_tiles=cap)

    # Extrapolate from the actual map size and total number of private tiles.
    loads = np.array([np.minimum(counts, cap).sum() for cap in range(above + 1)])
    return _search(original, width, limit, loads, base + current.map_bytes,
                   BANK + len(schedule.data), reduce)
