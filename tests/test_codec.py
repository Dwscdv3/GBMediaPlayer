"""Codec invariants. All fixtures are synthetic and fit on an ordinary CI worker."""

from fractions import Fraction
from pathlib import Path
import struct
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from badboy import cadence
from badboy.codec import (
    BANK, BLACK, IDLE, LINES, MAX_RESERVE, PRELOAD, REFRESH, WHITE,
    Encoder, HALF_PAGES, MapOp, Op, Stream, TileOp, _half_encoder, _map_options, command, map_runs,
    manifest_timing, pack_tiles, plan, timing, unpack_tiles,
)
from badboy.fit import fit
from badboy.media import convert
from badboy.patterns import HALF_COUNT, learn
from badboy.raster import RasterEncoder
from badboy.similarity import merge, train_dictionary


def noise(n=10, height=120):
    rng = np.random.default_rng(595)
    return rng.integers(0, 4, (n, height, 160), dtype=np.uint8)


class PictureTests(unittest.TestCase):
    def test_all_plane_byte_pairs_in_discontiguous_tiles(self):
        rows = np.arange(65536, dtype="<u2")
        tiles = rows.view("V16").reshape(128, 64).T
        bit = np.arange(7, -1, -1)
        expected = ((rows[:, None] >> bit) & 1) + 2 * ((rows[:, None] >> (8 + bit)) & 1)
        pixels = expected.astype(np.uint8).reshape(128, 64, 64).transpose(1, 0, 2)
        np.testing.assert_array_equal(unpack_tiles(tiles), pixels.reshape(-1, 64))
        self.assertEqual(unpack_tiles(tiles[:0]).shape, (0, 64))

    def test_half_dictionary_pages_match_sm83_and_solid_pairs(self):
        tiles = pack_tiles(noise(6)).ravel()
        book = learn(tiles, np.arange(len(tiles)).reshape(6, -1), np.array([], np.int32))
        self.assertEqual(len(book.half_ids), HALF_COUNT)
        data = book.half_table()
        self.assertEqual(len(data), 8 * HALF_COUNT)
        encode = _half_encoder(book)
        for pattern, index in book.half_ids.items():
            group, low = divmod(index, 256)
            start = 2048 * group + low
            stride = 128 if group == 3 else 256
            self.assertEqual(data[start:start + 8 * stride:stride], pattern)
            self.assertEqual(encode(pattern)[0], command(HALF_PAGES[group], bytes([low])))
        for turn in (0, 1):
            pattern = (BLACK[:4], WHITE[:4])[::1 - 2 * turn]
            _, parts = encode(b"".join(pattern))
            self.assertEqual(parts, (command(TileOp.BLACK_PAIR),
                                     command(TileOp.WHITE_PAIR))[::1 - 2 * turn])

    def test_plane_order_and_roundtrip(self):
        img = noise(3)
        img[0, 0, :8] = [0, 0, 1, 1, 2, 2, 3, 3]
        tiles = pack_tiles(img)
        self.assertEqual(tiles.shape, (3, 300))
        self.assertEqual(tiles[0, 0].tobytes()[:2], b"\x33\x0f")
        unpacked = unpack_tiles(tiles).reshape(3, 15, 20, 8, 8)
        np.testing.assert_array_equal(unpacked.transpose(0, 1, 3, 2, 4).reshape(img.shape), img)

    def test_quantization_boundaries_and_dither(self):
        img = np.zeros((2, 8, 160), dtype=np.uint8)
        img[:, 0, :8] = [0, 42, 43, 127, 128, 212, 213, 255]
        np.testing.assert_array_equal(unpack_tiles(convert(img))[0, :8], [3, 3, 2, 2, 1, 1, 0, 0])
        dithered = convert(img, 1)
        np.testing.assert_array_equal(dithered[0], dithered[1])
        for y, pixel in ((0, BLACK), (255, WHITE)):
            self.assertEqual(convert(np.full_like(img, y), 1)[0, 1].tobytes(), pixel)
        with self.assertRaises(ValueError):
            convert(img, float("nan"))

    def test_30_fps_timeline_has_no_accumulated_error(self):
        ticks = timing(6573, Fraction(30))
        self.assertEqual(ticks[-1], 13086)
        np.testing.assert_array_equal(np.bincount(np.diff(ticks)), [0, 60, 6513])
        for i, tick in enumerate(ticks.tolist()):
            self.assertLessEqual(abs(tick - i * REFRESH / 30), Fraction(1, 2))
        for rate in (Fraction(7, 2), Fraction(30000, 1001), REFRESH, REFRESH / 2):
            t = timing(820, rate)
            self.assertEqual(t[-1], round(820 * REFRESH / rate))
            self.assertTrue((np.diff(t) >= 1).all())
        for n, rate in ((1, 0), (0, 30), (1, 60)):
            with self.assertRaises(ValueError):
                timing(n, Fraction(rate))

    def test_motion_cadence_moves_short_hold_without_dropping_a_picture(self):
        rate = Fraction(30)
        src = np.zeros((120, 8, 160), np.uint8)
        base = timing(len(src), rate)
        short = int(np.flatnonzero(np.diff(base) == 1)[0])
        src[short] = 255
        tiles = convert(src)
        movie = plan(tiles, rate, reserve=20, motion=src)
        self.assertEqual(np.diff(movie.ticks)[short], 2)
        np.testing.assert_array_equal(np.sort(np.diff(base)), np.sort(np.diff(movie.ticks)))
        np.testing.assert_array_equal(movie.tiles[movie.frames], tiles)
        info = dict(frames=len(src), fps="30", lcd_refreshes=int(base[-1]),
                    cadence_ranges=cadence.changes(movie.ticks, base))
        np.testing.assert_array_equal(manifest_timing(info), movie.ticks)
        # If no other decode window can be shortened, leave the old schedule alone.
        fixed = cadence.distribute(base, REFRESH / rate, src, np.diff(base)[:-1])
        np.testing.assert_array_equal(fixed, base)

    def test_variable_cadence_bounds_and_trimmed_endpoint(self):
        r = np.random.default_rng(2818)
        for n in (1, 2, 405):
            src = r.integers(0, 256, (n, 8, 160), np.uint8)
            for rate in (Fraction(7, 2), Fraction(25), Fraction(30000, 1001), REFRESH):
                period = REFRESH / rate
                base = timing(n, rate, (n - Fraction(1, 3)) / rate)
                ticks = cadence.distribute(base, period, src, np.ones(n - 1, int))
                np.testing.assert_array_equal(ticks[-2:], base[-2:])
                self.assertTrue((np.diff(ticks) >= 1).all())
                err = ticks[:-1] - np.arange(n) * float(period)
                self.assertLessEqual(np.abs(err).max(), .60000001)
                runs = cadence.changes(ticks, base)
                np.testing.assert_array_equal(cadence.restore(base, period, runs), ticks)
        for bad in (None, [2], [[1, 3, 2]], [[0, 1, 1]], [[1, 3000, 1]],
                    [[1, 4, 1], [3, 9, -1]], [[1, 4, 1]]):
            with self.assertRaises(ValueError):
                cadence.restore(base, period, bad)

    def test_extremes_and_protected_colors(self):
        for h in (8, 120, 144):
            for y in (0, 1, 3):
                src = np.full((4, h, 160), y, dtype=np.uint8)
                m = plan(pack_tiles(src), REFRESH)
                self.assertEqual(m.tiles[m.common[:2]].tobytes(), BLACK + WHITE)
                self.assertEqual(m.border, (144 - h) // 2)
                self.assertEqual(len(m.common) % 2, 0)
                self.assertLessEqual(m.capacity + len(m.common), 256)
                self.assertTrue((m.counts <= m.limits).all())
                out = Encoder(m).schedule(1)
                self.assertEqual(len(out.pack(None)), len(out.data))
                self.assertEqual(out.line, PRELOAD + 4 * LINES + 1)

    def test_symmetric_vram_extends_past_128(self):
        # Sixteen disjoint sets of 145 tiles cannot share enough entries
        # to make 128 private tiles sufficient for every frame.
        tiles = pack_tiles(noise(16))
        tiles[:, 145:] = np.frombuffer(BLACK, dtype="V16")[0]
        m = plan(tiles, Fraction(30))
        self.assertGreater(m.capacity, 128)
        self.assertEqual(merge(m, strict=True)[1].frames, 0)
        out = Encoder(m).schedule(3)
        self.assertGreater(out.stats[Op.BANK], 0)
        self.assertEqual(out.stats[Op.SHOW_A] + out.stats[Op.SHOW_B], len(tiles))

    def test_tight_frames_vote_before_popular_patterns(self):
        # Each of eight hard frames needs to offload 24 tiles to the
        # shared area. Their 20 common tiles occur less often than the
        # private ones, which also appear in many trivial frames.
        tiles = pack_tiles(noise(1))[0]
        frames = [np.resize(tiles[:1], 300)]
        for i in range(8):
            group = tiles[20 + 25 * i:45 + 25 * i]
            frames.append(np.resize(np.concatenate((tiles[:20], group)), 300))
            for subset in (group[:12], group[12:]):
                frames.extend([np.resize(subset, 300)] * 10)
        packed = np.stack(frames)
        movie = plan(packed, REFRESH, reserve=100)
        self.assertEqual(merge(movie, strict=True)[1].frames, 0)
        self.assertTrue(np.isin(tiles[:20], movie.tiles[movie.common]).all())
        encoder = Encoder(movie)
        encoder.schedule(3)
        self.assertGreaterEqual(encoder.min_spare, 100)
        np.testing.assert_array_equal(movie.tiles[movie.frames], packed)

    def test_scanline_reserve_includes_short_deadlines_and_bank_switches(self):
        data = noise(80, height=144)
        # Five non-uniform rows cost up to 100 tiles and 23 map
        # commands. With a reserve of 20, a 154-line frame still fits.
        data[:, 40:] = 3
        original = pack_tiles(data)
        for margin in (0, 8, 20):
            movie = plan(original, REFRESH, reserve=margin)
            self.assertEqual(merge(movie, strict=True)[1].frames, 0)
            enc = Encoder(movie)
            out = enc.schedule(3)
            self.assertGreater(out.stats[Op.BANK], 0)
            self.assertGreaterEqual(enc.min_spare, margin)
            self.assertEqual(out.line, PRELOAD + 80 * LINES + 1)
            np.testing.assert_array_equal(movie.tiles[movie.frames], original)
        # A sixth random row fits without the reserve. At 20 lines,
        # even the shared dictionary cannot save 13 tiles in every frame.
        data[:, 40:48] = noise(80, height=8)
        denser = pack_tiles(data)
        self.assertEqual(merge(plan(denser, REFRESH), strict=True)[1].frames, 0)
        with self.assertRaisesRegex(ValueError, "private tiles"):
            merge(plan(denser, REFRESH, reserve=20), strict=True)
        for margin in (-1, MAX_RESERVE + 1):
            with self.assertRaisesRegex(ValueError, "reserve"):
                plan(original, REFRESH, reserve=margin)

    def test_sparse_map_groups_and_sequence_wrap(self):
        a = bytes(range(20))
        b = a[:8] + bytes([254, 255, 128, 0]) + a[12:]
        parts = map_runs(b, 128, a)
        kept = [command(MapOp.KEEP_FOUR)] * 2
        self.assertEqual(parts, kept + [command(Op.SEQUENCE, b"\x10\xfe")] + kept)
        self.assertEqual(map_runs(bytes([128] * 20), 128), [command(Op.BLACK_ROW)])
        self.assertEqual(map_runs(bytes([129] * 20), 128), [command(Op.WHITE_ROW)])
        self.assertEqual(map_runs(bytes(range(20)), 128)[-1], command(Op.END_SEQUENCE, b"\0\x10"))

    def test_short_map_edits_cover_every_mask(self):
        size = {MapOp.KEEP_FOUR: 4, MapOp.KEEP_TWO: 2, MapOp.KEEP_ONE: 1}
        row = bytes(range(0, 100, 5))
        for mask in range(16):
            old = bytearray(row)
            for i in range(16, 20):
                if mask & (1 << (i - 16)):
                    old[i] += 1
            cursor = payload = 0
            for packet in map_runs(row, 128, old):
                code = packet[0] >> 3
                if code in size:
                    cursor += size[code]
                else:
                    self.assertIn(code, (MapOp.WRITE_ONE, MapOp.WRITE_TWO, Op.END_LITERAL))
                    old[cursor:cursor + len(packet) - 1] = packet[1:]
                    cursor += len(packet) - 1
                    payload += len(packet) - 1
            self.assertEqual(old, row)
            self.assertEqual(cursor, 20)
            self.assertEqual(payload, mask.bit_count())

    def test_all_ten_cell_edit_plans_and_right_edges(self):
        keep = {MapOp.KEEP_FOUR: 4, MapOp.KEEP_TWO: 2, MapOp.KEEP_ONE: 1}
        literal = {MapOp.WRITE_ONE: 1, MapOp.WRITE_TWO: 2, Op.LITERAL: 4, Op.END_LITERAL: 4,
                   Op.TEN: 10, Op.END_TEN: 10}
        for mask in range(1024):
            for last in (False, True):
                target = bytes(range(10))
                old = bytes(i if mask & (1 << i) else 255 for i in range(10))
                slope, size, lines = float("inf"), 11, 0
                for saving, steps in _map_options(mask, last):
                    pos = cost = 0
                    cells = bytearray(old)
                    for code, a, b in steps:
                        op = code[0] >> 3
                        cost += len(code) - 1 + b - a
                        self.assertEqual(pos, a)
                        if op == Op.SKIP:
                            pos += code[1]
                            continue
                        if op in keep:
                            pos += keep[op]
                        else:
                            self.assertEqual(literal[op], b - a)
                            cells[pos:b] = target[a:b]
                            pos = b
                        if op in (Op.END_TEN, Op.END_LITERAL) or (
                            last and pos == 10 and (op in keep or op in (MapOp.WRITE_ONE, MapOp.WRITE_TWO))
                        ):
                            pos += 12
                    self.assertEqual(pos, 22 if last else 10)
                    self.assertEqual(cells, target)
                    self.assertLess(cost, size)
                    self.assertGreater(len(steps), lines)
                    if lines:
                        self.assertEqual(saving, (size - cost) / (len(steps) - lines))
                        self.assertLess(saving, slope)
                        slope = saving
                    else:
                        self.assertEqual(len(steps), 1)
                    size, lines = cost, len(steps)
                self.assertEqual(size, 10 - mask.bit_count())


class MergeTests(unittest.TestCase):
    def test_hard_limits_strict_and_accounting(self):
        packed = pack_tiles(noise(5, height=144))
        m = plan(packed, REFRESH)
        with self.assertRaisesRegex(ValueError, "Frame 0"):
            merge(m, strict=True)
        reduced, stats = merge(m)
        self.assertTrue((reduced.counts <= m.limits).all())
        self.assertEqual(stats.intervals, [[0, 5]])
        self.assertEqual(stats.mandatory, 5)
        original = unpack_tiles(packed).astype(np.int32)
        decoded = unpack_tiles(reduced.tiles[reduced.frames])
        self.assertEqual(stats.changed_pixels, np.count_nonzero(original != decoded))
        self.assertEqual(stats.squared_error, int(np.square(original - decoded).sum()) * 85 ** 2)
        np.testing.assert_array_equal(m.tiles[m.frames], packed)

    def test_near_matches_are_compared_to_the_final_tile(self):
        # A-B and B-C are close but A-C must never be merged transitively.
        img = np.full((3, 8, 160), 3, np.uint8)
        img[1, 0, 8] = 2
        img[1, 0, 16:18] = 2
        m = plan(pack_tiles(img), Fraction(25))
        merged, stats = merge(m, rms=11)
        self.assertEqual(stats.frames, 1)
        self.assertEqual(stats.intervals, [[1, 2]])
        self.assertEqual(stats.changed_pixels, 1)
        self.assertAlmostEqual(stats.worst_tile_rms, 85 / 8)
        self.assertEqual(merged.counts[1], 1)
        self.assertEqual(merge(m, rms=10)[1].frames, 0)
        for kw in ({"rms": -2}, {"rms": 256}, {"max_tiles": 192}, {"max_tiles": -1}):
            with self.assertRaises(ValueError):
                merge(m, **kw)

    def test_zero_private_and_learned_dictionary(self):
        m = plan(pack_tiles(noise(9)), Fraction(30))
        trained = train_dictionary(m)
        np.testing.assert_array_equal(trained.tiles[trained.frames], m.tiles[m.frames])
        self.assertEqual(len(trained.common), 128)
        self.assertEqual(trained.tiles[trained.common[:2]].tobytes(), BLACK + WHITE)
        reduced, changes = merge(trained, max_tiles=0)
        self.assertFalse(reduced.counts.any())
        self.assertEqual(changes.frames, len(m.frames))
        self.assertEqual(Encoder(reduced).schedule(1).stats[Op.TILE], 0)

    def test_fit_decides_on_actual_banked_size(self):
        original = plan(pack_tiles(noise(12)), Fraction(24))
        movie, _ = merge(original)
        enc = Encoder(movie)
        full = enc.schedule(2)
        limit = 2 * BANK
        self.assertGreater(BANK + len(full.data), limit)
        result = fit(original, enc, full, limit)
        self.assertLessEqual(BANK + len(result.stream.data), limit)
        self.assertEqual(result.stream.width, 2)
        self.assertEqual(result.stream.line, original.total_lines + 1)
        self.assertEqual(len(result.encoder.movie.frames), len(original.frames))
        self.assertGreater(result.changes.frames, 0)
        with self.assertRaisesRegex(ValueError, "Timing and audio"):
            fit(original, enc, full, BANK)


class StreamTests(unittest.TestCase):
    def test_batched_idle_matches_single_line_writes(self):
        lengths = [2, 315, 1, 76, BANK - 29, 48, 3, 2*BANK + 3]
        for width in (1, 2, 3):
            bulk = Stream(width, sum(lengths))
            reference = Stream(width, sum(lengths))
            for i, count in enumerate(lengths):
                first = command(Op.SHOW_A if i % 2 else Op.SHOW_B)
                cmds = [command(Op.TILE, bytes(range(16)))] if count > 1 else []
                bulk.interval(count, first, cmds)
                end = reference.line + count
                reference.put(first)
                for packet in cmds:
                    if reference.left < len(packet) - 1 + 2 * width:
                        reference.switch()
                    reference.put(packet)
                while reference.line < end:
                    if reference.left < 3 * width:
                        reference.switch()
                    else:
                        reference.put(IDLE)
                self.assertEqual(bulk.position(), reference.position())
            self.assertEqual(bulk.data, reference.data)
            self.assertEqual(bulk.stats, reference.stats)
            np.testing.assert_array_equal(bulk.offsets, reference.offsets)

    def test_mux_does_not_change_commands(self):
        parts = (b"\x8a\xbc\xde", b"\x00\x03\x07", b"\x80\x81\x82")
        for width in (1, 2, 3):
            out = Stream(width, 3)
            out.put(IDLE)
            out.put(command(Op.ADDRESS, struct.pack("<H", 0x8120)))
            out.put(command(Op.END))
            audio = None if width == 1 else parts[:width]
            wire = out.pack(audio)
            self.assertEqual(wire, out.pack(audio))
            self.assertEqual(wire[width * 2:width * 2 + 2], b"\x20\x81")
            self.assertEqual(wire[width + (width > 1)] >> 3, Op.ADDRESS)
            self.assertEqual(wire[-width + (width > 1)] >> 3, Op.END)
            if audio:
                self.assertEqual(wire[width + 1] & 7, 3)
                self.assertEqual(wire[-width], 0xde)
                with self.assertRaises(ValueError):
                    out.pack(None)

    def test_bank_boundary_and_invalid_audio(self):
        for width in (1, 2, 3):
            lines = (BANK // width) * 2 + 40
            out = Stream(width, lines)
            out.interval(lines - 1, IDLE, [])
            out.put(command(Op.END))
            self.assertEqual(out.stats[Op.BANK], 2)
            self.assertEqual(out.line, lines)
            self.assertGreater(len(out.data), BANK * 2)
            if width > 1:
                np.testing.assert_array_equal(out.offsets[out.offsets % BANK == 0], [0, BANK, 2 * BANK])
                self.assertTrue((out.offsets % BANK + width <= BANK).all())
        with self.assertRaises(ValueError):
            out.pack((bytes(1),) * 3)
        with self.assertRaises(ValueError):
            out.pack((bytes(lines), b"\x08" * lines, bytes(lines)))

    def test_full_detail_requires_two_refreshes(self):
        tiles = pack_tiles(noise(13))
        with self.assertRaises(ValueError):
            RasterEncoder(plan(tiles, REFRESH))
        encoder = RasterEncoder(plan(tiles, REFRESH / 2))
        self.assertFalse(encoder.fits(3, 2 * BANK))
        for width in (1, 2, 3):
            stream = encoder.schedule(width)
            self.assertEqual(stream.stats[Op.TILE], 300 * len(tiles))
            self.assertEqual(stream.line, (len(tiles) + 1) * 2 * LINES + 1)
            self.assertEqual(stream.stats[Op.END], 1)


if __name__ == "__main__":
    unittest.main()
