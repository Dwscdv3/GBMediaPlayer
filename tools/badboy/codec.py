"""Schedule Game Boy tiles and map updates. Each command costs one LCD line."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import IntEnum
from fractions import Fraction
from functools import lru_cache
import struct

import numpy as np

from . import cadence
from .patterns import Patterns, learn

CLOCK = 4_194_304
DOTS = 456
LINES = 154
REFRESH = Fraction(CLOCK, DOTS * LINES)
PRELOAD = 2 * LINES
BANK = 16_384
MAX_BANKS = 512
# A compact chapter table lives alongside the player in fixed ROM.
MAX_CHAPTERS = 64
# Even the tallest one-refresh picture may need two map writes per row,
# a presentation, a map address and one cartridge bank switch.
MAX_RESERVE = LINES - 2 * 18 - 3
BLACK = b"\xff" * 16
WHITE = bytes(16)
Audio = tuple[bytes, bytes] | tuple[bytes, bytes, bytes]


class Op(IntEnum):
    """Order matches the eight-byte jump slots at Commands in main.asm."""

    IDLE = 0
    TILE = 1
    ROWS = 2
    HALF = 3
    ADDRESS = 4
    SHOW_A = 5
    SHOW_B = 6
    BANK = 7
    END = 8
    LITERAL = 9
    BLACK = 10
    WHITE = 11
    SEQUENCE = 12
    END_SEQUENCE = 13
    CONTINUE = 14
    END_CONTINUE = 15
    END_LITERAL = 16
    END_BLACK = 17
    END_WHITE = 18
    TEN = 19
    END_TEN = 20
    BLACK_ROW = 21
    WHITE_ROW = 22
    BLACK_HALF = 23
    WHITE_HALF = 24
    REFERENCE = 25
    PAIRS = 26
    SAME_TILE = 27
    PAIR = 28
    TWO_ROWS = 29
    SKIP = 30
    STRIPE_TILE = 31


class MapOp(IntEnum):
    """Aliases decoded by the SM83 only when HL points into a BG map."""

    KEEP_ONE = Op.BLACK_HALF
    KEEP_TWO = Op.WHITE_HALF
    KEEP_FOUR = Op.SAME_TILE
    WRITE_ONE = Op.PAIR
    WRITE_TWO = Op.TWO_ROWS


class TileOp(IntEnum):
    """Aliases decoded only when HL points below the background maps."""

    HALF_PAGE_0 = Op.BLACK
    HALF_PAGE_1 = Op.WHITE
    HALF_PAGE_2 = Op.END_LITERAL
    BLACK_PAIR = Op.END_BLACK
    WHITE_PAIR = Op.END_WHITE


HALF_PAGES = (TileOp.HALF_PAGE_0, TileOp.HALF_PAGE_1, TileOp.HALF_PAGE_2, Op.REFERENCE)
_HEADERS = tuple(bytes([op << 3]) for op in Op)
_SEQUENCES = (Op.SEQUENCE << 3, Op.END_SEQUENCE << 3)


def command(op: IntEnum, payload: bytes = b"") -> bytes:
    return _HEADERS[op] + payload


IDLE = command(Op.IDLE)
SHOW = (command(Op.SHOW_A), command(Op.SHOW_B))


def timing(count: int, fps: Fraction, seconds: Fraction | None = None) -> np.ndarray:
    """Nearest LCD refresh to each absolute timestamp, without accumulated drift."""
    if count < 1 or not 0 < fps <= REFRESH:
        raise ValueError(f"Expected at least one frame and 0 < fps <= {float(REFRESH):.6f}")
    ratio = REFRESH / fps
    ticks = np.fromiter((round(i * ratio) for i in range(count + 1)), np.int64)
    if seconds is not None:
        if seconds <= 0:
            raise ValueError("Duration must be positive")
        ticks[-1] = max(int(ticks[-2]) + 1, round(seconds * REFRESH))
    return ticks


def manifest_timing(info: dict) -> np.ndarray:
    """Read both the nearest-refresh and motion-aware manifest formats."""
    fps = Fraction(info["fps"])
    nearest = timing(info["frames"], fps)
    nearest[-1] = info["lcd_refreshes"]
    return cadence.restore(nearest, REFRESH / fps, info.get("cadence_ranges", []))


def pack_patterns(patterns: np.ndarray) -> np.ndarray:
    """Pack any number of 64-shade patterns in tile order, low plane first."""
    rows = patterns.reshape(-1, 8, 8)
    planes = np.stack((rows & 1, (rows >> 1) & 1), axis=2)
    return np.packbits(planes, axis=-1).reshape(-1, 16).view("V16").ravel()


def pack_tiles(shades: np.ndarray) -> np.ndarray:
    """Convert [frame, y, x] DMG shade numbers (0 = white) to 8x8 planar tiles."""
    n, height, width = shades.shape
    if width != 160 or not 8 <= height <= 144 or height % 8:
        raise ValueError("Input must have 160 columns and 1 to 18 rows of tiles")
    tiles = shades.reshape(n, height // 8, 8, 20, 8).transpose(0, 1, 3, 2, 4)
    return pack_patterns(tiles).reshape(n, height // 8 * 20)


@lru_cache(maxsize=1)
def _decoded_rows() -> np.ndarray:
    """Expand each possible pair of plane bytes into eight shade bytes."""
    data = np.arange(65536, dtype="<u2").view(np.uint8).reshape(-1, 2, 1)
    bits = np.unpackbits(data, axis=-1)
    shades = bits[:, 0] + bits[:, 1] * 2
    # A single gather can copy all eight pixels in a row. The 512 KiB
    # table replaces the two temporary bit planes for each video block.
    return shades.view(np.uint64).ravel()


def unpack_rows(data: np.ndarray) -> np.ndarray:
    """Unpack each little-endian plane pair into eight left-to-right shades."""
    rows = np.ascontiguousarray(data).view("<u2")
    return _decoded_rows()[rows].view(np.uint8).reshape(-1, 8)


def unpack_tiles(tiles: np.ndarray) -> np.ndarray:
    return unpack_rows(tiles).reshape(-1, 64)


@dataclass
class Movie:
    # Each private tileset can grow past 128 tiles into a disjoint part
    # of the $8800-$8fff region. Only the middle dictionary is shared.
    tiles: np.ndarray
    frames: np.ndarray
    common: np.ndarray
    ticks: np.ndarray
    limits: np.ndarray
    counts: np.ndarray
    reserve: int = 0
    # Optional unquantized reference used by the photographic size search.
    luma: np.ndarray | None = None
    # Picture numbers that can be decoded without any prior VRAM state.
    chapters: tuple[int, ...] = ()

    @property
    def capacity(self) -> int:
        return (384 - len(self.common)) // 2

    @property
    def border(self) -> int:
        return (144 - (self.frames.shape[1] // 20) * 8) // 2

    @property
    def total_lines(self) -> int:
        return PRELOAD + int(self.ticks[-1]) * LINES

    def seek_points(self) -> set[int]:
        if (len(self.chapters) > MAX_CHAPTERS or
                any(not 0 < i < len(self.frames) for i in self.chapters)):
            raise ValueError(f"Expected up to {MAX_CHAPTERS} seek points inside the movie")
        return set(self.chapters)


def _cover_deadlines(sets, counts, limits, colors, size, usage, ranking):
    """Try to cover several tight pictures with each shared pattern.

    Global popularity can favor tiles that occur mostly in easy frames.
    For a near miss, count only frames still short of room, using total
    popularity to break ties. Work on the union of those frames.
    """
    room = size - len(colors)
    needs = counts - limits
    if needs.max() > size or np.maximum(needs, 0).sum() > usage[ranking[:size]].sum():
        return None
    active, demand = [], []
    for i in np.flatnonzero(needs > 0):
        ids = sets[i]
        private = ids[(ids != colors[0]) & (ids != colors[1])]
        need = len(private) - int(limits[i])
        if need > room:
            return None
        if need > 0:
            active.append(private)
            demand.append(need)

    shared = list(colors)
    if active:
        # Build both directions of the sparse frame-to-tile incidence
        # matrix. Once a frame fits, remove its vote from all its tiles.
        tiles, inverse, votes = np.unique(np.concatenate(active), return_inverse=True,
                                          return_counts=True)
        if np.sort(votes)[-room:].sum() < sum(demand):
            return None
        inverse = inverse.ravel()
        sizes = list(map(len, active))
        frames = np.repeat(np.arange(len(active)), sizes)[np.argsort(inverse, kind="stable")]
        by_tile = np.r_[0, votes.cumsum()]
        by_frame = np.r_[0, np.cumsum(sizes)]
        remaining = np.array(demand)
        weight = len(sets) + 1
        scores = votes * weight + usage[tiles]
        for _ in range(room):
            pick = scores.argmax()
            if scores[pick] < weight:
                break
            shared.append(int(tiles[pick]))
            scores[pick] = 0
            rows = frames[by_tile[pick]:by_tile[pick + 1]]
            remaining[rows] -= 1
            for row in rows[remaining[rows] == 0]:
                scores[inverse[by_frame[row]:by_frame[row + 1]]] -= weight
        if (remaining > 0).any():
            return None

    chosen = np.zeros(len(usage), bool)
    chosen[shared] = True
    shared.extend(ranking[~chosen[ranking]][:size - len(shared)].tolist())
    return shared


def plan(packed: np.ndarray, fps: Fraction, seconds: Fraction | None = None,
         *, reserve: int = 0, luma: np.ndarray | None = None,
         motion: np.ndarray | None = None) -> Movie:
    """Choose shared tiles by frame coverage, fixing the tightest deadlines first."""
    if not 0 <= reserve <= MAX_RESERVE:
        raise ValueError(f"Scanline reserve must be in [0, {MAX_RESERVE}]")
    if luma is not None and (luma.dtype != np.uint8
                             or luma.shape != (len(packed), packed.shape[1] // 20 * 8, 160)):
        raise ValueError("Reference luma must match the packed pictures")
    ticks = timing(len(packed), fps, seconds)
    tiles, inverse = np.unique(packed.ravel(), return_inverse=True)
    ids = inverse.reshape(packed.shape).astype(np.int32)
    # Black/white are always available for the border and the map run opcodes.
    colors = []
    for pattern in (BLACK, WHITE):
        value = np.frombuffer(pattern, "V16")
        match = np.flatnonzero(tiles == value[0])
        if len(match):
            colors.append(int(match[0]))
        else:
            colors.append(len(tiles))
            tiles = np.concatenate((tiles, value))

    rows = ids.reshape(len(ids), -1, 20)
    solid = ((rows == colors[0]).all(axis=2) | (rows == colors[1]).all(axis=2))
    fast_map = 2 * rows.shape[1] - solid.sum(axis=1)
    # The previous picture's display duration pays for this decode.
    # Leave one slot each for the flip, map address and a possible bank hop.
    slots = np.r_[PRELOAD, np.diff(ticks)[:-1] * LINES] - fast_map - 3 - reserve
    sets = [np.unique(frame) for frame in ids]
    counts = np.array([len(s) for s in sets])
    usage = np.bincount(np.concatenate(sets), minlength=len(tiles))
    ranking = np.argsort(-usage, kind="stable")
    best = None
    for size in (2, 8, 16, 32, 48, 64, 80, 96, 112, 128):
        if size > len(tiles):
            break
        limits = np.minimum(slots, (384 - size) // 2)
        shared = list(colors)
        chosen = np.zeros(len(tiles), dtype=bool)
        chosen[shared] = True
        for i in np.argsort(limits - counts, kind="stable"):
            if len(shared) == size or counts[i] <= limits[i]:
                break
            private = sets[i][~chosen[sets[i]]]
            need = min(len(private) - int(limits[i]), size - len(shared))
            if need > 0:
                add = private[np.argsort(-usage[private], kind="stable")[:need]]
                shared.extend(add.tolist())
                chosen[add] = True
        shared.extend(ranking[~chosen[ranking]][:size - len(shared)].tolist())
        chosen[shared] = True
        private_counts = counts - np.array([chosen[s].sum() for s in sets])
        excess = np.maximum(private_counts - limits, 0)
        score = (int(excess.sum()), int(private_counts.sum()))
        if best is None or score < best[0]:
            best = (score, shared, limits, private_counts)
    if best[0][0] and counts.max() <= 256:
        # Try intermediate even sizes before changing any image. The
        # common area takes one slot from each private side per two tiles.
        lower = max(4, 2 * int(counts.max()) - 384, int((counts - slots).max()))
        for size in range(lower + (lower & 1), min(128, len(tiles)) + 1, 2):
            limits = np.minimum(slots, (384 - size) // 2)
            shared = _cover_deadlines(sets, counts, limits, colors, size, usage, ranking)
            if shared is None:
                continue
            score = (0, int(counts.sum() - usage[shared].sum()))
            if score < best[0]:
                chosen = np.zeros(len(tiles), bool)
                chosen[shared] = True
                private_counts = counts - np.array([chosen[s].sum() for s in sets])
                best = (score, shared, limits, private_counts)
    _, shared, limits, private_counts = best
    if motion is not None:
        # A short presentation of i pays for decoding picture i+1. Keep
        # enough slots for every original tile that already fit, plus the
        # same map, bank, flip and idle time as the ordinary schedule.
        required = np.minimum(private_counts, limits) + fast_map + 3 + reserve
        minimum = (required[1:] + LINES - 1) // LINES
        ticks = cadence.distribute(ticks, REFRESH / fps, motion, minimum)
        slots[1:] = np.diff(ticks)[:-1] * LINES - fast_map[1:] - 3 - reserve
        limits = np.minimum(slots, (384 - len(shared)) // 2)
    return Movie(tiles, ids, np.array(shared, np.int32), ticks, limits, private_counts,
                 reserve, luma)


def _half_encoder(book: Patterns):
    """Return a fast packet and the shortest exact representation of 8 bytes."""
    solid = {BLACK[:4]: command(TileOp.BLACK_PAIR), WHITE[:4]: command(TileOp.WHITE_PAIR)}

    @lru_cache(maxsize=8192)
    def pair(pattern: bytes):
        # Keep the row codes too. A four-row command can win on a tight
        # frame even when only one of the pairs is in the dictionary.
        a, b = book.row_ids.get(pattern[:2]), book.row_ids.get(pattern[2:])
        rows = a + b if a is not None and b is not None else None
        index = book.pair_ids.get(pattern)
        if index is not None:
            return command(Op.PAIR, index), rows
        if rows is not None:
            return command(Op.TWO_ROWS, rows), rows
        return command(Op.LITERAL, pattern), None

    @lru_cache(maxsize=8192)
    def encode(pattern: bytes):
        if pattern == BLACK[:8]:
            fast = command(Op.BLACK_HALF)
        elif pattern == WHITE[:8]:
            fast = command(Op.WHITE_HALF)
        elif (index := book.half_ids.get(pattern)) is not None:
            fast = command(HALF_PAGES[index >> 8], bytes([index & 255]))
        else:
            top, bottom = pattern[:4], pattern[4:]
            a, high = pair(top)
            b, low = pair(bottom)
            if len(a) == len(b) == 2:
                fast = command(Op.PAIRS, a[1:] + b[1:])
            elif high is not None and low is not None:
                fast = command(Op.ROWS, high + low)
            else:
                fast = command(Op.HALF, pattern)
            # Two scanlines can pay for the pair codes separately. Keep
            # the single-packet version for frames with tight deadlines.
            a, b = solid.get(top, a), solid.get(bottom, b)
            if len(a) + len(b) - 1 < len(fast):
                return fast, (a, b)
        return fast, (fast,)

    return encode


def _bytes(parts) -> int:
    # One opcode (plus optional audio) is paid even on an idle line.
    return sum(map(len, parts)) - len(parts)


@lru_cache(maxsize=16)
def _edits(mask: int):
    """Split four adjacent cells into short consecutive writes and skips."""
    edits = []
    i = 0
    while i < 4:
        pair = i < 3 and ((mask >> i) & 3) in (0, 3)
        end = i + 1 + int(pair)
        if (mask >> i) & 1:
            op = MapOp.KEEP_TWO if pair else MapOp.KEEP_ONE
            edits.append((command(op), 0, 0))
        else:
            op = MapOp.WRITE_TWO if pair else MapOp.WRITE_ONE
            edits.append((command(op), i, end))
        i = end
    return tuple(edits)


def map_runs(row: bytes, black: int, previous: bytes = b"") -> list[bytes]:
    """Encode contours as sequences and other regions as sparse edits."""
    dark = bytes([black]) * 4
    light = bytes([black + 1]) * 4
    if row == dark * 5:
        return [command(Op.BLACK_ROW)]
    if row == light * 5:
        return [command(Op.WHITE_ROW)]
    parts = []
    for x in range(0, 20, 4):
        group = row[x:x + 4]
        last = x == 16
        if group == dark:
            parts.append(command(Op.END_BLACK if last else Op.BLACK))
            continue
        if group == light:
            parts.append(command(Op.END_WHITE if last else Op.WHITE))
            continue
        old = previous[x:x + 4]
        if old == group:
            parts.append(command(MapOp.KEEP_FOUR))
            continue
        flags = 0
        start = None
        index = 0
        for j, tile in enumerate(group):
            if tile == black or tile == black + 1:
                flags |= (1 + 2 * (tile - black)) << (2 * j)
            else:
                if start is None:
                    start = index = tile
                if tile != index:
                    # Reuse entries from two pictures ago. The first visit to
                    # each side always writes every cell, also after replay.
                    mask = sum((a == b) << k for k, (a, b) in enumerate(zip(group, old)))
                    if mask:
                        parts.extend(code + group[a:b] for code, a, b in _edits(mask))
                    else:
                        parts.append(command(Op.END_LITERAL if last else Op.LITERAL, group))
                    break
                index = (tile + 1) & 255
        else:
            parts.append(command(Op.END_SEQUENCE if last else Op.SEQUENCE,
                                 bytes([flags, start or 0])))
    return parts


@lru_cache(maxsize=2048)
def _plans(mask: int, length: int = 10):
    """Lower convex envelope of bytes vs lines for a ten-cell map segment.

    A set bit marks a cell that can stay untouched. Positive steps write
    cells, negative steps advance the cursor without writing. A longer
    skip costs one payload byte. Each plan takes one scanline per step.
    """
    if not length:
        return ((0, 0, ()),)
    choices = {}
    run = (mask ^ (mask + 1)).bit_length() - 1
    widths = (4, 2, 1, run) if run > 4 else (4, 2, 1)
    for width in widths:
        if width > length:
            continue
        keep = width <= run
        size = int(width > 4) if keep else width
        step = -width if keep else width
        for lines, cost, path in _plans(mask >> width, length - width):
            old = choices.get(lines + 1)
            if old is None or old[0] > cost + size:
                choices[lines + 1] = (cost + size, (step,) + path)
    if length == 10 and run < length:
        choices[1] = (10, (10,))
    result = []
    for lines, (cost, path) in sorted(choices.items()):
        if result and result[-1][1] <= cost:
            continue
        # Later upgrades must save fewer bytes per additional line.
        while len(result) > 1:
            a, x, _ = result[-2]
            b, y, _ = result[-1]
            if (x - y) * (lines - b) > (y - cost) * (b - a):
                break
            result.pop()
        result.append((lines, cost, path))
    return tuple(result)


@lru_cache(maxsize=2048)
def _map_options(mask: int, last: bool):
    """Compile all useful packet layouts for one of the 1,024 edit masks."""
    codes = {-1: MapOp.KEEP_ONE, -2: MapOp.KEEP_TWO, -4: MapOp.KEEP_FOUR,
             1: MapOp.WRITE_ONE, 2: MapOp.WRITE_TWO, 4: Op.LITERAL, 10: Op.TEN}
    plans = []
    for lines, size, path in _plans(mask):
        steps = []
        pos = 0
        for step in path:
            end = pos + abs(step)
            edge = last and end == 10
            op = codes.get(step, Op.SKIP)
            if edge and step in (4, 10):
                op = Op.END_LITERAL if step == 4 else Op.END_TEN
            # Short keep/write commands skip the unused 12 cells themselves.
            payload = bytes([-step + 12 * edge]) if op == Op.SKIP else b""
            steps.append((command(op, payload), pos, end if step > 0 else pos))
            pos = end
        saving = (previous_size - size) / (lines - previous_lines) if plans else 0
        plans.append((saving, tuple(steps)))
        previous_size, previous_lines = size, lines
    return tuple(plans)


def _add_row(raw, options, row: bytes, black: int, old: bytes):
    parts = map_runs(row, black, old)
    if len(parts) <= 2:
        raw.append(parts)
        return
    # Use the sequence coder where it beats writing only changed indices.
    # Else each side of the row can independently trade time for space.
    saved = 20 - _bytes(parts)
    mask = sum((a == b) << i for i, (a, b) in enumerate(zip(row, old)))
    if saved > mask.bit_count() or not mask:
        raw.append((command(Op.TEN, row[:10]), command(Op.END_TEN, row[10:])))
        if saved:
            options.append((saved / (len(parts) - 2), len(raw) - 1, parts))
        return
    for offset in (0, 10):
        half = row[offset:offset + 10]
        for saving, steps in _map_options((mask >> offset) & 1023, bool(offset)):
            packets = [cmd + half[a:b] for cmd, a, b in steps]
            if saving:
                options.append((saving, len(raw) - 1, packets))
            else:
                raw.append(packets)


class Encoder:
    """Trade time for space locally. Every possible choice is lossless."""

    raster = False

    def __init__(self, movie: Movie, book: Patterns | None = None):
        self.movie = movie
        if book is None:
            book = learn(movie.tiles, movie.frames, movie.common)
        self.table, self.pairs, self.halves = book.rows, book.pairs, book.half_table()
        self.half = _half_encoder(book)
        self.indices = {t: movie.capacity + i for i, t in enumerate(movie.common.tolist())}
        self.patterns = movie.tiles.tobytes()
        self.peak_work = 0

    def _uploads(self, i: int):
        """Retain matching private tiles in the buffer last used two frames ago."""
        m = self.movie
        side = i & 1
        offset = 384 - m.capacity if side else 0
        frame = m.frames[i].tolist()
        private = dict.fromkeys(t for t in frame if t not in self.indices)
        # A narrow one-refresh deadline must still be achievable, even
        # if retained tiles are scattered across the entire old buffer.
        end = int(m.limits[i])
        if len(private) > end:
            raise ValueError(f"Frame {i} needs {len(private)} private tiles, limit is {end}")
        cache = self.cache[side]
        slots = {t: j for j, t in enumerate(cache[:end]) if t in private}
        used = set(slots.values())
        fresh = dict.fromkeys(t for t in private if t not in slots)
        free = [j for j in range(end) if j not in used][:len(fresh)]
        # Replacing a pattern in place can leave its map cells untouched.
        # Only permute the slots we would already upload, so the set of
        # address changes and the worst-case decode time stay bounded.
        open_slots = set(free)
        preferred = {}
        previous = self.maps[side]
        if previous and fresh:
            votes = Counter((t, (old - offset) & 255) for t, old in zip(frame, previous)
                            if t in fresh)
            for (tile, j), _ in votes.most_common():
                if tile in fresh and j in open_slots:
                    preferred[j] = tile
                    del fresh[tile]
                    open_slots.remove(j)
        preferred.update(zip(sorted(open_slots), fresh))
        updates = sorted(preferred.items())
        for j, tile in updates:
            cache[j] = tile
            slots[tile] = j
        ids = self.indices.copy()
        ids.update((t, (offset + slot) & 255) for t, slot in slots.items())
        return updates, bytes(ids[t] for t in frame)

    def picture(self, i: int, budget: int) -> list[bytes]:
        m = self.movie
        raw = []
        options = []

        def add_tile(pattern):
            if pattern[:2] * 8 == pattern:
                raw.append((command(Op.STRIPE_TILE, pattern[:2]),))
                return
            index = len(raw)
            raw.append((command(Op.TILE, pattern),))
            a, left = self.half(pattern[:8])
            b, right = self.half(pattern[8:])
            halves = (a, b)
            shortest = left + right
            # Choose between 1, 2 and 3-4 line decoders. If the fast
            # halves save little, prefer a direct upgrade to the shortest.
            first = 18 - len(a) - len(b)
            total = first if len(shortest) == 2 else 16 - _bytes(shortest)
            if total and first * (len(shortest) - 1) < total:
                options.append((total / (len(shortest) - 1), index, shortest))
            elif first:
                options.append((first, index, halves))
                if total > first:
                    options.append(((total - first) / (len(shortest) - 2), index, shortest))

        side = i & 1
        updates, bg = self._uploads(i)
        base = 0x9800 - m.capacity * 16 if side else 0x8000
        cursor = 0
        for slot, tile in updates:
            if slot == cursor + 1:
                raw.append((command(Op.SAME_TILE),))
            elif cursor < slot < cursor + 16:
                raw.append((command(Op.SKIP, bytes([(slot - cursor) * 16])),))
            elif slot != cursor:
                raw.append((command(Op.ADDRESS, struct.pack("<H", base + slot * 16)),))
            add_tile(self.patterns[16 * tile:16 * (tile + 1)])
            cursor = slot + 1

        base = 0x9c00 if side else 0x9800
        first_map = len(raw)
        cursor = None
        previous = self.maps[side]
        for j in range(0, len(bg), 20):
            row = bg[j:j + 20]
            if previous[j:j + 20] == row:
                continue
            if cursor is not None and 0 < j - cursor < 8 * 20:
                raw.append((command(Op.SKIP, bytes([(j - cursor) // 20 * 32])),))
            elif cursor != j:
                raw.append((command(Op.ADDRESS, struct.pack("<H", base + j // 20 * 32)),))
            cursor = j + 20
            _add_row(raw, options, row, m.capacity, previous[j:j + 20])
        self.maps[side] = bg

        minimum = sum(map(len, raw))
        self.peak_work = max(minimum, self.peak_work)
        spare = budget - minimum
        if spare < 0:
            raise ValueError(f"Frame {i} needs {minimum} lines but only has {budget}")
        for _, index, parts in sorted(options, key=lambda x: -x[0]):
            extra = len(parts) - len(raw[index])
            if spare >= extra:
                raw[index] = parts
                spare -= extra
        # Only selected packets affect the hardware counter. In particular
        # a fast ten-byte literal row cannot advance it.
        packets = []
        for j, group in enumerate(raw):
            for p in group:
                if p[0] in _SEQUENCES:
                    _, flags, start = p
                    count = 4 - (flags & 0x55).bit_count()
                    if not count or self.next_index == start:
                        p = command(Op((p[0] >> 3) + 2), p[1:2])
                    if count:
                        self.next_index = (start + count) & 255
                if j >= first_map:
                    self.map_bytes += len(p) - 1
                    self.map_stats[p[0] >> 3] += 1
                packets.append(p)
        return packets

    def encode(self, audio: Audio | None) -> bytes:
        return self.schedule(len(audio) if audio else 1).pack(audio)

    def schedule(self, width: int) -> Stream:
        m = self.movie
        self.seeks = {}
        chapters = m.seek_points()
        self.cache = [[None] * m.capacity for _ in range(2)]
        # Replay can leave any active map contents from the previous run.
        self.maps = [b"", b""]
        self.next_index = 0
        self.peak_work = 0
        self.map_bytes = 0
        self.map_stats = Counter()
        self.min_spare = PRELOAD
        self.peak_scheduled = 0
        out = Stream(width, m.total_lines + 1)
        self.high_rate = out.width == 3
        for i in range(len(m.frames)):
            if i == 0:
                duration = PRELOAD
                prefix = IDLE
            else:
                duration = int(m.ticks[i] - m.ticks[i - 1]) * LINES
                prefix = SHOW[(i - 1) & 1]
            if i in chapters:
                # The prefix selects the right map and VRAM pointer even on
                # a cold seek. Hide that one presentation while the complete
                # replacement is uploaded. In continuous playback the same
                # prefix shows the preceding picture as usual.
                self.seeks[i] = out.position()
                self.cache = [[None] * m.capacity for _ in range(2)]
                self.maps = [b"", b""]
                self.next_index = None
            # Reserve the flip and a possible bank switch first. Charge
            # the requested headroom against short and long windows alike.
            packets = self.picture(i, duration - 2 - m.reserve)
            self.min_spare = min(self.min_spare, duration - 2 - len(packets))
            self.peak_scheduled = max(self.peak_scheduled, len(packets))
            out.interval(duration, prefix, packets)
        out.interval(int(m.ticks[-1] - m.ticks[-2]) * LINES, SHOW[(len(m.frames) - 1) & 1], [])
        if out.line != m.total_lines:
            raise RuntimeError("Timeline length mismatch")
        out.put(command(Op.END))
        self.stats = out.stats
        return out


class Stream:
    """Lay out the banks before spending time rendering the soundtrack."""

    def __init__(self, width: int, lines: int):
        if width not in (1, 2, 3):
            raise ValueError("Expected a silent, base or high-rate stream")
        self.width = width
        self.lines = lines
        self.offsets = np.empty(lines if width > 1 else 0, np.uint32)
        self.idle_offsets = np.arange(0, BANK, width, dtype=np.uint32)
        self.data = bytearray()
        self.line = 0
        self.left = BANK
        self.stats = Counter()

    def position(self) -> tuple[int, int]:
        """Current MBC5 bank and CPU address for an upcoming display command."""
        bank, offset = divmod(len(self.data), BANK)
        return bank + 1, BANK + offset

    def pack(self, audio: Audio | None) -> bytes:
        if self.line != self.lines:
            raise ValueError("Command stream duration mismatch")
        if (len(audio) if audio else 1) != self.width:
            raise ValueError("Audio packet width mismatch")
        if not audio:
            return bytes(self.data)
        if any(len(part) != self.lines for part in audio):
            raise ValueError("Soundtrack duration mismatch")
        pcm, gains = (np.frombuffer(x, np.uint8) for x in audio[:2])
        if gains.max() > 7:
            raise ValueError("Audio gains must fit in three bits")
        data = np.frombuffer(self.data, np.uint8).copy()
        data[self.offsets] = pcm
        data[self.offsets + 1] |= gains
        if self.width == 3:
            data[self.offsets + 2] = np.frombuffer(audio[2], np.uint8)
        return data.tobytes()

    def put(self, cmd: bytes):
        if self.width > 1:
            self.offsets[self.line] = len(self.data)
            self.data.append(0)
            self.data.append(cmd[0])
            if self.width == 3:
                self.data.append(0)
        else:
            self.data.append(cmd[0])
        self.data.extend(cmd[1:])
        self.stats[cmd[0] >> 3] += 1
        self.left -= len(cmd) - 1 + self.width
        self.line += 1

    def switch(self):
        self.put(command(Op.BANK))
        if self.left < 0:
            raise RuntimeError("Bank switch crossed a bank boundary")
        self.data.extend(bytes(self.left))
        self.left = BANK

    def interval(self, length: int, first: bytes, commands: list[bytes]):
        end = self.line + length
        self.put(first)
        for cmd in commands:
            if self.left < len(cmd) - 1 + 2 * self.width:
                self.switch()
            self.put(cmd)
        while self.line < end:
            # Keep space for the following flip and a possible switch.
            count = min(end - self.line, self.left // self.width - 2)
            if count <= 0:
                self.switch()
                continue
            # IDLE is opcode zero. Emit the entire contiguous run, with
            # one patch location per line for the eventual soundtrack.
            if self.width > 1:
                self.offsets[self.line:self.line + count] = self.idle_offsets[:count] + len(self.data)
            self.data.extend(bytes(count * self.width))
            self.stats[Op.IDLE] += count
            self.left -= count * self.width
            self.line += count
        if self.line != end or self.left < 2 * self.width:
            raise RuntimeError("Frame overflowed its allotted scanlines")
