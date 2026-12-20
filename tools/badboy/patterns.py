"""Learn small exact dictionaries for 1, 2 and 4 consecutive tile rows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ROM0 layout in main.asm. The lookup tables store one byte plane per
# page. The last 128 entries use half pages to fit the complete dictionary.
HALF_BASE = 0x2400
HALF_COUNT = (0x4000 - HALF_BASE) // 8


@dataclass
class Patterns:
    rows: bytes
    pairs: bytes
    halves: bytes
    row_ids: dict[bytes, bytes]
    pair_ids: dict[bytes, bytes]
    half_ids: dict[bytes, int]
    costs: np.ndarray

    def half_table(self) -> bytes:
        """Transpose three 256-entry groups and one 128-entry group."""
        data = np.zeros((HALF_COUNT, 8), np.uint8)
        data[:len(self.halves) // 8] = np.frombuffer(self.halves, np.uint8).reshape(-1, 8)
        return b"".join(data[i:i + 256].T.tobytes() for i in range(0, HALF_COUNT, 256))


def _planar(entries: np.ndarray, width: int):
    planes = np.zeros((width, 256), np.uint8)
    planes[:, :len(entries)] = entries.view(np.uint8).reshape(-1, width).T
    ids = {value.tobytes(): bytes([i]) for i, value in enumerate(entries.view(f"V{width}"))}
    return planes.tobytes(), ids


def _frequency(values: np.ndarray, weights: np.ndarray):
    unique, index = np.unique(values, return_inverse=True)
    count = np.bincount(index.ravel(), weights=weights).astype(np.int64)
    return unique, index.ravel(), count


def _frequencies(tiles, frames, common):
    """Count likely uploads, discounting the previous use of the same buffer."""
    active = [np.unique(f) for f in frames]
    freq = np.bincount(np.concatenate(active), minlength=len(tiles))
    for i in range(2, len(active)):
        repeated = np.intersect1d(active[i - 2], active[i], assume_unique=True)
        freq[repeated] -= 1
    freq[common] = 0
    return freq


def learn(tiles: np.ndarray, frames: np.ndarray, common: np.ndarray) -> Patterns:
    """Fit three nested dictionaries to the expected upload stream."""
    freq = _frequencies(tiles, frames, common)
    halves, half_index, use = _frequency(tiles.view("V8"), np.repeat(freq, 2))
    pairs, pair_index, popularity = _frequency(halves.view("V4"), np.repeat(use, 2))
    words = pairs.view("<u2").reshape(-1, 2)
    flat = pairs.view("<u4")
    solid = (flat == 0) | (flat == 2**32 - 1)

    def top(values, n=256):
        return np.argsort(-values, kind="stable")[:n]

    def row_codes(importance):
        counts = np.bincount(words.ravel(), weights=importance, minlength=65536)
        rows = top(counts)
        return rows, np.isin(words, rows, kind="table")

    def choose_halves(available, chosen_pairs):
        # A pair costs zero for solid black/white, one with a pair code,
        # two with row codes or four verbatim. Decoding a half in a single
        # scanline also matters: value a saved line at one payload byte.
        lengths = np.where(available, 2, 4)
        lengths[chosen_pairs] = 1
        lengths[solid] = 0
        costs = lengths[pair_index].reshape(-1, 2).sum(axis=1)
        fast = np.where((lengths[pair_index] <= 1).reshape(-1, 2).all(axis=1), 2,
                        np.where(available[pair_index].reshape(-1, 2).all(axis=1), 4, 8))
        benefit = (np.minimum(costs + 1, fast) - 1) * use
        ids = top(benefit, HALF_COUNT)
        return ids[benefit[ids] > 0], costs

    def residual(halves_used):
        # Discount lookups that a half reference already covers, keeping
        # some weight because the one-line fast path may still use them.
        weights = use * 20
        weights[halves_used] = use[halves_used] * 3
        return np.bincount(pair_index, weights=np.repeat(weights, 2), minlength=len(pairs))

    # Start by popularity, then refine each smaller table once in light
    # of the larger patterns. A row helps more if its neighbor also fits.
    rows, coded = row_codes(np.repeat(popularity, 2))
    available = coded.all(axis=1)
    selected, _ = choose_halves(available, top(popularity))
    saving = residual(selected) * np.where(available, 1, 3)
    saving[solid] = 0
    best = top(saving)
    selected, _ = choose_halves(available, best)
    remaining = residual(selected)
    remaining[best] *= .15
    weight = remaining[:, None] * (1 + 2 * coded[:, ::-1])
    rows, coded = row_codes(weight.ravel())
    chosen_ids, costs = choose_halves(coded.all(axis=1), best)
    row_table, row_ids = _planar(rows.astype("<u2"), 2)
    pair_table, pair_ids = _planar(pairs[best], 4)
    chosen = halves[chosen_ids]
    half_ids = {half.tobytes(): i for i, half in enumerate(chosen)}
    # Per-tile payload with ample time for all dictionary lookups.
    costs[chosen_ids] = 1
    sizes = costs[half_index].reshape(-1, 2).sum(axis=1).astype(np.uint8)
    rows = tiles.view("<u2").reshape(-1, 8)
    sizes[(rows[:, 1:] == rows[:, :1]).all(axis=1)] = 2
    return Patterns(row_table, pair_table, chosen.tobytes(), row_ids, pair_ids, half_ids, sizes)
