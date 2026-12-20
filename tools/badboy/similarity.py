"""Optional near-duplicate removal and bounded tile quantization on the host."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.cluster.hierarchy import linkage

from .codec import Movie, pack_patterns, unpack_tiles
from .vectors import distances, features


@dataclass
class Changes:
    frames: int = 0
    mandatory: int = 0
    tiles_saved: int = 0
    changed_pixels: int = 0
    squared_error: int = 0
    worst_tile_rms: float = 0
    intervals: list[list[int]] = field(default_factory=list)

    def record(self, frame, before, after):
        delta = before.astype(np.int16) - after
        squared = np.sum(delta * delta, axis=1)
        if not squared.any():
            return
        self.frames += 1
        if self.intervals and self.intervals[-1][1] == frame:
            self.intervals[-1][1] += 1
        else:
            self.intervals.append([frame, frame + 1])
        self.changed_pixels += int(np.count_nonzero(delta))
        self.squared_error += int(squared.sum()) * 85 ** 2
        self.worst_tile_rms = max(self.worst_tile_rms, float(np.sqrt(squared.max() / 64) * 85))


def _nearby(unique: np.ndarray, counts: np.ndarray, fixed: np.ndarray, rms: float):
    """Prefer frequent motifs. Each match is compared to the final retained tile."""
    threshold = int(64 * (rms / 85) ** 2)
    candidates = np.vstack((fixed, unique))
    dist = distances(unique, candidates)
    selected = np.zeros(len(candidates), bool)
    selected[:len(fixed)] = True
    covered = (dist[:, :len(fixed)] <= threshold).any(axis=1)
    for i in np.argsort(-counts, kind="stable"):
        if not covered[i]:
            k = len(fixed) + i
            selected[k] = True
            covered |= dist[:, k] <= threshold
    matches = candidates[selected][np.argmin(dist[:, selected], axis=1)]
    return matches, int(selected.sum()) - len(fixed)


def _ward_labels(pixels: np.ndarray, limit: int) -> np.ndarray:
    # Cut at a merge *count*, not a distance: many quantized pairs have
    # identical costs. A distance cut can accidentally remove whole levels.
    links = linkage(pixels, method="ward")
    n = len(pixels)
    parent = np.arange(2 * n - limit)
    for i, (left, right) in enumerate(links[:n - limit, :2].astype(np.int32)):
        parent[left] = parent[right] = n + i
    while not np.array_equal(parent, parent[parent]):
        parent = parent[parent]
    return np.unique(parent[:n], return_inverse=True)[1].ravel()


def _means(pixels: np.ndarray, labels: np.ndarray, count: int) -> np.ndarray:
    sums = np.zeros((count, 64), np.float64)
    np.add.at(sums, labels, pixels)
    weights = np.bincount(labels, minlength=count)
    return np.rint(sums[weights > 0] / weights[weights > 0, None]).astype(np.uint8)


def _refine(cells, fixed, centers):
    """Spend common slots on recurring tones, leaving rare edges for uploads."""
    vectors = features(cells)
    book = np.concatenate((fixed, centers))
    rows = np.arange(len(cells))
    for _ in range(4):
        d = distances(vectors, features(book))
        nearest = d.argmin(axis=1)
        # Cells far from any common pattern normally get a private slot.
        # Downweight those outliers in the centroid update.
        weight = (10 / np.maximum(d[rows, nearest], 10)) ** 2
        total = np.bincount(nearest, weights=weight, minlength=len(book))
        sums = np.zeros(book.shape, np.float64)
        np.add.at(sums, nearest, cells * weight[:, None])
        active = total > 0
        active[:len(fixed)] = False
        book[active] = np.rint(sums[active] / total[active, None])
    return book[len(fixed):]


def train_dictionary(movie: Movie, *, motion=False) -> Movie:
    """Use spare shared VRAM for a codebook learned from the whole clip.

    This is useful under tight storage budgets. The original exact shared
    tiles (especially the two border colors) stay at their existing indices.
    """
    room = 128 - len(movie.common)
    if not room:
        return movie
    private = np.ones(len(movie.tiles), bool)
    private[movie.common] = False
    population = movie.frames[private[movie.frames]]
    if not len(population):
        return movie
    rng = np.random.default_rng(0)
    sample = rng.choice(population, min(2048, len(population)), replace=False)
    unique = np.unique(sample)
    if len(unique) > room:
        pixels = unpack_tiles(movie.tiles[sample])
        labels = _ward_labels(pixels, room)
        centers = _means(pixels, labels, room)
        if motion:
            # Ward gives a diverse initial set. Use a larger bounded
            # sample to refine it without a quadratic allocation.
            sub = rng.choice(population, min(32_768, len(population)), replace=False)
            centers = _refine(unpack_tiles(movie.tiles[sub]),
                              unpack_tiles(movie.tiles[movie.common]), centers)
        candidates = pack_patterns(centers)
    else:
        candidates = movie.tiles[unique]

    merged, ids = np.unique(np.concatenate((movie.tiles, candidates)), return_inverse=True)
    ids = ids.ravel().astype(np.int32)
    common = dict.fromkeys(ids[movie.common].tolist())
    common.update(dict.fromkeys(ids[len(movie.tiles):].tolist()))
    if len(common) < 128:
        # Rounding may collapse several centroids onto the same tile.
        freq = np.bincount(population, minlength=len(movie.tiles))
        for tile in np.argsort(-freq, kind="stable"):
            common[int(ids[tile])] = None
            if len(common) == 128:
                break
    fixed = np.array(list(common)[:len(common) // 2 * 2], np.int32)
    frames = ids[movie.frames]
    private = np.ones(len(merged), bool)
    private[fixed] = False
    counts = np.array([private[np.unique(frame)].sum() for frame in frames])
    limits = np.minimum(movie.limits, (384 - len(fixed)) // 2)
    return replace(movie, tiles=merged, frames=frames, common=fixed, limits=limits, counts=counts)


def _reduce(pixels: np.ndarray, fixed: np.ndarray, limit: int) -> np.ndarray:
    # Repeated map cells carry their full weight in Ward's squared-error
    # criterion. The centroids are projected back to Game Boy shades.
    if limit:
        labels = _ward_labels(pixels, limit)
        centers = _means(pixels, labels, limit)
        # Reassign after rounding and allow the immutable dictionary to
        # absorb clusters. Retaining only occupied means cannot grow the set.
        candidates = np.vstack((fixed, centers))
        labels = distances(pixels, candidates).argmin(axis=1) - len(fixed)
        active = labels >= 0
        centers = _means(pixels[active], labels[active], len(centers))
        candidates = np.vstack((fixed, centers))
    else:
        candidates = fixed
    return candidates[distances(pixels, candidates).argmin(axis=1)]


def merge(movie: Movie, *, rms: float = 0, max_tiles: int | None = None,
          strict: bool = False) -> tuple[Movie, Changes]:
    """Keep exact frames unless an explicit tolerance or a hardware limit applies."""
    if not 0 <= rms <= 255:
        raise ValueError("Tile RMS tolerance must be in [0, 255]")
    if max_tiles is not None and not 0 <= max_tiles <= 191:
        raise ValueError("Private tile budget must be in [0, 191]")
    limits = np.minimum(movie.limits, max_tiles) if max_tiles is not None else movie.limits
    needed = movie.counts > limits
    report = Changes(mandatory=int(np.count_nonzero(needed)))
    if strict and (needed.any() or rms):
        if rms:
            raise ValueError("Strict mode is incompatible with a positive merge tolerance")
        i = int(needed.argmax())
        raise ValueError(f"Frame {i} needs {movie.counts[i]} private tiles, "
                         f"limit {limits[i]}. Allow similarity merging or lower the frame rate.")
    if not needed.any() and not rms:
        return movie, report

    packed = movie.tiles[movie.frames]
    fixed_tiles = movie.tiles[movie.common]
    fixed = unpack_tiles(fixed_tiles)
    shared = np.zeros(len(movie.tiles), dtype=bool)
    shared[movie.common] = True
    for i, frame in enumerate(movie.frames):
        if (not needed[i] and not rms) or movie.counts[i] == 0:
            continue
        # Never change an existing common cell, including uniform border rows
        # that the time budget assumes can be written in a single command.
        private = ~shared[frame]
        original = unpack_tiles(packed[i, private])
        limit = int(limits[i])
        size = movie.counts[i]
        if rms:
            unique, inverse, counts = np.unique(frame[private], return_inverse=True,
                                                return_counts=True)
            matches, size = _nearby(unpack_tiles(movie.tiles[unique]), counts, fixed, rms)
            result = matches[inverse.ravel()]
        if size > limit:
            result = _reduce(original, fixed, limit)
        report.record(i, original, result)
        packed[i, private] = pack_patterns(result)

    tiles, index = np.unique(np.concatenate((packed.ravel(), fixed_tiles)), return_inverse=True)
    index = index.ravel().astype(np.int32)
    ids = index[:packed.size].reshape(packed.shape)
    common = index[packed.size:]
    is_fixed = np.zeros(len(tiles), dtype=bool)
    is_fixed[common] = True
    counts = np.array([np.count_nonzero(~is_fixed[np.unique(row)]) for row in ids])
    if (counts > limits).any():
        raise RuntimeError("Tile clustering exceeded the per-frame budget")
    report.tiles_saved = int((movie.counts - counts).sum())
    return replace(movie, tiles=tiles, frames=ids, common=common, counts=counts), report
