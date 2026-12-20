"""Full 300-tile 160x120 playback for short, high-detail clips."""

from __future__ import annotations

import struct
from enum import IntEnum

import numpy as np

from .codec import Audio, BANK, IDLE, LINES, MAX_BANKS, PRELOAD, SHOW, Movie, Op, Stream, command

# Two private pairs of rows, eleven shared rows, and a black tile in each
# addressing region (80 and 381). 382 of the 384 physical tiles are used.
TOP = (0, 40)
MIDDLE = 81
BOTTOM = (301, 341)
MID_LINE = 84   # command zero is LY 145; the split follows LY 75
LEAD = 194      # first upload, measured backwards from the presentation line


class RasterOp(IntEnum):
    """Raster builds only share the first nine dispatch slots with tile builds."""

    RASTER_FLIP = 9
    RASTER_MIDDLE = 10
    SAME_TILE = 11
    STRIPE_TILE = 12
    BAND_TILE = 13


def maps() -> bytes:
    bg = np.full((2, 32, 32), 80, np.uint8)
    for side in range(2):
        slots = [*range(TOP[side], TOP[side] + 40), *range(MIDDLE, MIDDLE + 220),
                 *range(BOTTOM[side], BOTTOM[side] + 40)]
        bg[side, :15, :20] = (np.array(slots) & 255).reshape(15, 20)
        bg[side, 15:17, :20] = 381 & 255
    return bg.tobytes()


def _tile(tile: bytes, previous: bytes | None) -> bytes:
    if previous == tile:
        return command(RasterOp.SAME_TILE)
    if tile[:2] * 8 == tile:
        return command(RasterOp.STRIPE_TILE, tile[:2])
    if tile[:4] * 4 == tile:
        return command(RasterOp.BAND_TILE, tile[:4])
    return command(Op.TILE, tile)


class RasterEncoder:
    raster = True
    table = bytes(512)
    maps = maps()
    peak_work = 303

    def __init__(self, movie: Movie):
        # The last picture has no successor to prepare, so it may end
        # after one refresh when trimming to a fractional endpoint.
        if movie.border != 12 or np.any(np.diff(movie.ticks)[:-1] < 2):
            raise ValueError("Raster mode requires 160x120 and two or more refreshes per picture")
        self.movie = movie
        self.marks = {int(movie.ticks[i]) * LINES: i for i in movie.seek_points()}
        # The two private row pairs have a two-picture history. After a
        # seek neither side can depend on the picture from the old chapter.
        first = np.zeros(len(movie.frames), dtype=np.int32)
        for i in movie.chapters:
            first[i] = i
        self.age = np.arange(len(first)) - np.maximum.accumulate(first)

    def fits(self, width: int, limit: int = MAX_BANKS * BANK) -> bool:
        """Bound bank padding before constructing the full command stream."""
        lines = self.movie.total_lines + 1
        frames = self.movie.frames
        base = width * lines + len(frames) * 6
        # A switch can abandon fewer than 16 + 2 * width payload bytes.
        safe = (limit // BANK - 1) * (BANK - 16 - 2 * width)
        if base + len(frames) * 300 * 16 <= safe:
            return True
        if base > limit - BANK:
            return False
        rows = self.movie.tiles.view("<u2").reshape(-1, 8)
        stripe = (rows == rows[:, :1]).all(axis=1)
        band = (rows[:, 2:] == rows[:, :-2]).all(axis=1)
        costs = np.where(stripe, 2, np.where(band, 4, 16)).astype(np.uint8)
        payload = costs[frames]
        for start, end, age in ((0, 40, 2), (40, 260, 1), (260, 300, 2)):
            repeated = frames[age:, start:end] == frames[:-age, start:end]
            repeated &= self.age[age:, None] >= age
            payload[age:, start:end][repeated] = 0
        size = base + int(payload.sum())
        if size > limit - BANK:
            return False
        if size <= safe:
            return True
        return len(self.schedule(width).data) <= limit - BANK

    def picture(self, index):
        m = self.movie
        current = m.frames[index]
        commands = []
        # The middle 220 writes start on LY 35 or 36 of the previous
        # picture's last refresh and finish by LY 104 of the current one.
        # The first shared row has finished scanning at LY 35. The final
        # shared row is not needed until LY 108. Each row costs 20 lines
        # but is visible for 8, so the two end rows constrain the window.
        for dest, first, last, age in ((TOP[index & 1], 0, 40, 2),
                                        (BOTTOM[index & 1], 260, 300, 2),
                                        (MIDDLE, 40, 260, 1)):
            commands.append(command(Op.ADDRESS, struct.pack("<H", 0x8000 + 16 * dest)))
            for j in range(first, last):
                tile = m.tiles[current[j]].tobytes()
                before = (m.tiles[m.frames[index - age, j]].tobytes()
                          if self.age[index] >= age else None)
                commands.append(_tile(tile, before))
        return commands

    def encode(self, audio: Audio | None) -> bytes:
        return self.schedule(len(audio) if audio else 1).pack(audio)

    def schedule(self, width: int) -> Stream:
        m = self.movie
        out = Stream(width, m.total_lines + 1)
        self.seeks = {}
        self.high_rate = out.width == 3
        flip = command(RasterOp.RASTER_FLIP)
        middle = command(RasterOp.RASTER_MIDDLE)
        controls = {}
        for i, tick in enumerate(m.ticks):
            start = 0 if i == 0 else PRELOAD + int(m.ticks[i - 1]) * LINES
            end = PRELOAD + int(tick) * LINES
            for line in range(start, end, LINES):
                controls[line] = flip if i and line == start else SHOW[(i - 1) & 1]
                controls[line + MID_LINE] = middle

        def emit(end, commands=()):
            index = 0
            while out.line < end:
                if out.line in controls:
                    if out.line in self.marks:
                        # Start two full refreshes before the target, at a
                        # display command with the usual scanline phase.
                        self.seeks[self.marks[out.line]] = out.position()
                    out.put(controls[out.line])
                    continue
                packet = commands[index] if index < len(commands) else IDLE
                # Leave room for a display command and a bank hop. These
                # two never need to happen on the same scanline.
                if out.left < len(packet) - 1 + 3 * out.width:
                    out.switch()
                else:
                    out.put(packet)
                    index += 1
            if index < len(commands):
                raise RuntimeError("Raster upload missed its display deadline")

        for i, tick in enumerate(m.ticks[:-1]):
            start = PRELOAD + int(tick) * LINES - LEAD
            emit(start)
            # 308 lines = 300 tiles + 3 addresses + 4 LCD events + one
            # bank-switch opportunity. A bank fits at least three windows.
            emit(start + 2 * LINES, self.picture(i))
        emit(m.total_lines)
        out.put(command(Op.END))
        self.stats = out.stats
        return out
