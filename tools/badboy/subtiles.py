"""Rate-distortion choices for small parts of a photographic tile."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .codec import Movie, unpack_rows
from .patterns import Patterns
from .vectors import distances, features


@dataclass
class Alternatives:
    tiles: np.ndarray       # Original tile IDs remain valid.
    ids: np.ndarray         # Cheaper candidate for each original ID.
    costs: np.ndarray       # Estimated bytes for that candidate.


def _vectors(data: np.ndarray) -> np.ndarray:
    pixels = unpack_rows(data).reshape(len(data), -1)
    return features(pixels) if pixels.shape[1] == 16 else pixels


def _nearest(data: np.ndarray, table: bytes, size: int) -> np.ndarray:
    # The cartridge stores one byte plane per 256-byte page.
    entries = np.frombuffer(table, np.uint8).reshape(size, 256).T.copy()
    entries = entries.view(data.dtype).ravel()
    targets = _vectors(entries)
    out = np.empty_like(data)
    for i in range(0, len(data), 4096):
        block = data[i:i + 4096]
        out[i:i + len(block)] = entries[distances(_vectors(block), targets).argmin(axis=1)]
    return out


def _replace_pairs(pairs: np.ndarray, book: Patterns):
    """Compare raw bytes, two row codes and one row-pair code."""
    words, inverse = np.unique(pairs.view("<u2"), return_inverse=True)
    rows = _nearest(words, book.rows, 2)[inverse.ravel()].view("<u4")
    codes = _nearest(pairs, book.pairs, 4)
    # Charge one squared shade unit per byte. A one-pixel change costs
    # 1.25 units, so a saving of just one byte never justifies it.
    best = pairs.copy()
    cost = np.full(len(pairs), 4, np.uint8)
    cost[(pairs == 0) | (pairs == 2**32 - 1)] = 0
    # Long, detailed movies can have millions of distinct row pairs.
    # Bound the three 20-float feature matrices independently of that count.
    for i in range(0, len(pairs), 8192):
        block = slice(i, i + 8192)
        original = _vectors(pairs[block])
        score = cost[block].astype(np.float32)
        for candidates, size in ((rows[block], 2), (codes[block], 1)):
            trial = np.square(_vectors(candidates) - original).sum(axis=1) + size
            take = trial < score
            best[block][take] = candidates[take]
            cost[block][take] = size
            score[take] = trial[take]
    return best, cost


def alternatives(movie: Movie, book: Patterns) -> Alternatives:
    """Offer short encodings without altering any shared or exact input tile."""
    tiles = movie.tiles
    pairs, index = np.unique(tiles.view("<u4"), return_inverse=True)
    short, costs = _replace_pairs(pairs, book)
    pairs = short[index.ravel()]
    pair_costs = costs[index.ravel()].reshape(-1, 2).sum(axis=1).astype(np.uint8)
    # A frequent half-tile already has a one-byte exact reference.
    halves = tiles.view("<u8")
    same = np.isin(halves, np.frombuffer(book.halves, "<u8"))
    solid = (halves == 0) | (halves == 2**64 - 1)
    pairs.view("<u8")[same | solid] = halves[same | solid]
    pair_costs[same] = 1
    pair_costs[solid] = 0
    cheap = pairs.view("V16")
    price = pair_costs.reshape(-1, 2).sum(axis=1).astype(np.uint8)
    change = (cheap != tiles) & (price < book.costs)
    change[movie.common] = False
    price[~change] = book.costs[~change]

    # Both plan() and train_dictionary() sort the source tiles before
    # assigning IDs, except for the optional appended border colors.
    # Use the joint inverse so an alternative identical to a resident
    # pattern can be reused without consuming a second slot.
    unique, ids = np.unique(np.concatenate((tiles, cheap[change])), return_inverse=True)
    remap = np.full(len(unique), -1, np.int32)
    ids = ids.ravel()
    choices = np.arange(len(tiles), dtype=np.int32)
    remap[ids[:len(tiles)]] = choices
    novel = remap < 0
    remap[novel] = np.arange(len(tiles), len(unique))
    choices[change] = remap[ids[len(tiles):]]
    return Alternatives(np.concatenate((tiles, unique[novel])), choices, price)
