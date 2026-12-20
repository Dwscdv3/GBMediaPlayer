"""Spend scarce uploads on picture details the two resident dictionaries miss."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .codec import Movie, pack_patterns, unpack_tiles
from .similarity import Changes
from .subtiles import Alternatives
from .vectors import distances as _distances, features as _features


def _luma_cells(movie, i):
    return movie.luma[i].reshape(-1, 8, 20, 8).transpose(0, 2, 1, 3).reshape(-1, 64)


def _target(movie, i, pixels, use=None, *, features=_features):
    """Favor the dither per pixel and source brightness per neighborhood."""
    target = features(pixels)
    if movie.luma is None:
        return target
    cells = _luma_cells(movie, i)
    if use is not None:
        cells = cells[use]
    source = features((255 - cells.astype(np.float32)) / 85)
    target[:, :64] += .25 * (source[:, :64] - target[:, :64])
    target[:, 64:] += .875 * (source[:, 64:] - target[:, 64:])
    # Use binary fractions so nearly tied candidates remain reproducible.
    return np.rint(target * 32) / 32


def _uploads(cost, candidates, price, limit, *, resident=0, uploads=None):
    """Select useful old and new tiles together under two different limits."""
    # gain[i, j] is the improvement at cell i if pattern j is
    # uploaded next. Only rows improved by the winner need updates.
    gain = np.maximum(cost[:, None] - candidates, 0)
    score = gain.sum(axis=0)
    # Entries retained from two pictures ago use VRAM but need no
    # upload. An early decision to overwrite them can waste both.
    score[resident:] -= 1.4 * price
    if uploads is None:
        uploads = limit
    if not uploads:
        score[resident:] = 0
    chosen = []
    for _ in range(limit):
        pick = score.argmax()
        if score[pick] <= 0:
            break
        chosen.append(pick)
        affected = gain[:, pick].nonzero()[0]
        if len(affected) == 1:
            # Most fine details help just one cell. Update its row in
            # place without gathering a matrix and reducing it again.
            row = gain[affected[0]]
            decrease = np.minimum(row, row[pick])
            score -= decrease
            row -= decrease
        else:
            before = gain[affected]
            decrease = np.minimum(before, before[:, pick, None])
            score -= decrease.sum(axis=0)
            gain[affected] = before - decrease
        score[pick] = 0
        if pick >= resident:
            uploads -= 1
            if not uploads:
                score[resident:] = 0
    return chosen


def _select(target, book, shared, old, limit, uploads, price, cells=0):
    """Assign shared, resident and fresh tiles without exceeding either cap."""
    n = len(target)
    rows = np.arange(n)
    available = _distances(target, book)
    best = available[:, :shared].argmin(axis=1)
    cost = available[rows, best]
    if cells:
        # Count cells whose best resident match still has roughly ten
        # one-shade errors. Spend more of the cartridge on those pictures.
        # Center the target at a quarter of the screen needing an update.
        active = np.count_nonzero(available[:, :shared + old].min(axis=1) > 11)
        uploads = min(limit, round(uploads * (.55 + 1.8 * active / cells)))
    chosen = _uploads(cost, available[:, shared:], price, limit,
                      resident=old, uploads=uploads)
    if chosen:
        indices = np.array(chosen) + shared
        selected = indices[available[:, indices].argmin(axis=1)]
        take = available[rows, selected] < available[rows, best]
        best[take] = selected[take]
    return best


# A separable [1, 7, 7, 1] / 16 window at the center of each 2x2
# square also sees neighboring dots. Clamp the outer taps to the tile.
_TAPS = np.array([[8, 7, 1, 0, 0, 0, 0, 0],
                  [0, 1, 7, 7, 1, 0, 0, 0],
                  [0, 0, 0, 1, 7, 7, 1, 0],
                  [0, 0, 0, 0, 0, 1, 7, 8]], dtype=np.float32)
_WINDOWS = np.kron(_TAPS, _TAPS) * (2 * 2.75 / 256)


def _path_features(pixels):
    cells = pixels.astype(np.float32, copy=False)
    tone = np.einsum("ij,kj->ik", cells, _WINDOWS)
    return np.column_stack((cells, tone))


def _paths(movie, tiles, frames):
    """Viterbi re-assignment in the dictionaries chosen by the upload pass.

    Each cell can keep its current pattern or pick one of five nearby
    ones. Penalizing changes in *error* allows a moving contour to move,
    while making an alternating approximation to a steady pixel costly.
    """
    width = 6
    # Each screen can address at most 256 different tiles. Store local
    # indices, keeping the full-film backtrace to two bytes per candidate.
    ids = np.empty((len(frames), 256), np.int32)
    choices = np.empty((*frames.shape, width), np.uint8)
    parents = np.empty_like(choices)
    rows = np.arange(frames.shape[1])
    features = _path_features if movie.luma is not None else _features
    for i, row in enumerate(frames):
        dictionary = np.union1d(movie.common, row)
        ids[i, :len(dictionary)] = dictionary
        values = features(unpack_tiles(tiles[dictionary]))
        target = _target(movie, i, unpack_tiles(movie.tiles[movie.frames[i]]), features=features)
        original = np.searchsorted(dictionary, row)
        choice = choices[i]
        choice[:] = original[:, None]
        # Keep exact matches, including shared patterns and any solid
        # rows on which the scanline budget relies.
        active = np.flatnonzero(row != movie.frames[i])
        if len(active):
            d = _distances(target[active], values)
            positions = np.arange(len(active))
            d[positions, original[active]] = np.inf
            for j in range(1, min(width, len(dictionary))):
                best = d.argmin(axis=1)
                choice[active, j] = best
                d[positions, best] = np.inf

        error = values[choice] - target[:, None]
        energy = np.einsum("ijk,ijk->ij", error, error)
        if i == 0:
            total = energy.copy()
        else:
            # E = spatial error + 3 * squared change of error.
            transitions = np.einsum("ijk,ilk->ijl", error, previous)
            transitions *= -2
            transitions += energy[:, :, None]
            transitions += prior_energy[:, None, :]
            transitions *= 3
            transitions += total[:, None, :]
            parents[i] = transitions.argmin(axis=2)
            total = energy + transitions.min(axis=2)
            total -= total.min(axis=1, keepdims=True)
        previous, prior_energy = error, energy

    state = total.argmin(axis=1)
    for i in reversed(range(len(frames))):
        frames[i] = ids[i, choices[i, rows, state]]
        if i:
            state = parents[i, rows, state]


def _repair_flashes(movie, tiles, frames, private, limits, uploads):
    """Restore lost dots in still areas after the two VRAM sides are combined."""
    if not uploads or movie.luma is None or len(frames) < 3:
        return tiles
    patches = []
    first = len(tiles)
    before, current = (unpack_tiles(tiles[row]) for row in frames[:2])
    left, goal = (unpack_tiles(movie.tiles[row]) for row in movie.frames[:2])
    a, b = _luma_cells(movie, 0), _luma_cells(movie, 1)
    for i in range(1, len(frames) - 1):
        after = unpack_tiles(tiles[frames[i + 1]])
        right = unpack_tiles(movie.tiles[movie.frames[i + 1]])
        c = _luma_cells(movie, i + 1)
        # All three source shades and both displayed neighbors must agree.
        # This also protects intentional one-frame highlights and cuts.
        quiet = np.maximum(np.maximum(a, b), c) - np.minimum(np.minimum(a, b), c) <= 6
        repair = (quiet & (left == goal) & (right == goal) &
                  (before == goal) & (after == goal) & (current != goal))
        affected = repair.any(axis=1)
        if affected.any():
            row = frames[i]
            ids, inverse, counts = np.unique(row, return_inverse=True, return_counts=True)
            # A private pattern used just once can be replaced in place.
            # Splitting a shared pattern needs a spare slot. Prefer cells
            # with the most flashes when space is scarce.
            single = private[row] & (counts[inverse.ravel()] == 1)
            chosen = affected & single
            spare = min(uploads, limits[i]) - int(private[ids].sum())
            if spare > 0:
                other = np.flatnonzero(affected & ~single)
                order = np.argsort(-repair[other].sum(axis=1), kind="stable")
                chosen[other[order[:spare]]] = True
            if chosen.any():
                mask = repair & chosen[:, None]
                current[mask] = goal[mask]
                new = pack_patterns(current[chosen])
                row[chosen] = np.arange(first, first + len(new))
                first += len(new)
                patches.append(new)
        before, current = current, after
        left, goal = goal, right
        a, b = b, c
    if not patches:
        return tiles
    # Preserve original IDs, including common tiles. Different repairs
    # can lead back to a tile already resident on either side.
    combined = np.concatenate([tiles, *patches])
    _, first_ids, inverse = np.unique(combined, return_index=True, return_inverse=True)
    frames[:] = first_ids[inverse.ravel()[frames]]
    return combined


def temporal_merge(movie: Movie, costs: np.ndarray, uploads: int,
                   max_tiles: int | None = None, *,
                   adaptive: Alternatives | None = None) -> tuple[Movie, Changes]:
    """Use a fixed upload cap or adapt a target to local picture complexity."""
    limits = movie.limits if max_tiles is None else np.minimum(movie.limits, max_tiles)
    if not 0 <= uploads <= movie.capacity:
        raise ValueError("Invalid upload budget")
    shared = movie.common
    tiles = movie.tiles if adaptive is None else adaptive.tiles
    private = np.ones(len(tiles), bool)
    private[shared] = False
    frames = movie.frames.copy()
    counts = movie.counts.copy()
    cache = [np.empty(0, np.int32), np.empty(0, np.int32)]
    report = Changes(mandatory=int((movie.counts > limits).sum()))
    for i, row in enumerate(movie.frames):
        side = i & 1
        limit = int(limits[i])
        cap = min(limit, uploads)
        if counts[i] <= cap:
            cache[side] = np.unique(row[private[row]])
            continue
        use = private[row]
        new = row[use]
        old = cache[side]
        fresh = new if adaptive is None else adaptive.ids[new]
        candidates = np.concatenate((shared, old, fresh))
        values = unpack_tiles(tiles[candidates])
        raw = unpack_tiles(movie.tiles[new]) if adaptive is not None else values[-len(new):]
        target = raw.astype(np.float32)
        if i:
            # Apply a temporal preference only where the source shade is
            # identical. Moving edges are free to change immediately.
            last_raw = unpack_tiles(movie.tiles[movie.frames[i - 1, use]])
            last = unpack_tiles(tiles[frames[i - 1, use]])
            target += (13 / 16) * (raw == last_raw) * (last - target)
        pressure = (movie.capacity - cap) / movie.capacity
        price = pressure * (4 + costs[new].astype(np.float32))
        target = _target(movie, i, target, use)
        book = _features(values)
        if movie.luma is not None:
            target[:, 64:] *= 1.5
            book[:, 64:] *= 1.5
        selected = _select(target, book, len(shared), len(old), limit, cap, price,
                           len(row) if adaptive is not None else 0)
        output = candidates[selected]
        frames[i, use] = output
        cache[side] = np.unique(output[private[output]])
        counts[i] = len(cache[side])
        if adaptive is None:
            report.record(i, raw, values[selected])

    if adaptive is not None:
        _paths(movie, tiles, frames)
        tiles = _repair_flashes(movie, tiles, frames, private, limits, uploads)
        if len(tiles) > len(private):
            private = np.pad(private, (0, len(tiles) - len(private)), constant_values=True)
        for i, row in enumerate(frames):
            counts[i] = len(np.unique(row[private[row]]))
            report.record(i, unpack_tiles(movie.tiles[movie.frames[i]]), unpack_tiles(tiles[row]))

    if (counts > limits).any():
        raise RuntimeError("Temporal quantization exceeded the per-frame budget")
    report.tiles_saved = int((movie.counts - counts).sum())
    if adaptive is not None:
        # Keep the next dictionary search proportional to the output.
        used = ~private
        used[frames] = True
        remap = np.cumsum(used, dtype=np.int32) - 1
        tiles, frames, shared = tiles[used], remap[frames], remap[shared]
    return replace(movie, tiles=tiles, frames=frames, common=shared, counts=counts), report
