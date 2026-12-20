"""Perceptual and temporal compression checks on synthetic moving pictures."""

from fractions import Fraction
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from badboy.codec import BANK, Encoder, pack_tiles, plan, unpack_tiles
from badboy.fit import _payload, _sample, fit, fit_motion
from badboy.patterns import learn
from badboy.photo import photograph
from badboy.subtiles import alternatives
from badboy.similarity import merge, train_dictionary
from badboy.temporal import (_distances, _features, _paths, _repair_flashes,
                             _target, _uploads, temporal_merge)

FPS = Fraction(25)


def film(n=24):
    y, x = np.mgrid[0:120, 0:160]
    frames = []
    for i in range(n):
        scene = 130 + 55 * np.cos(.12 * (x - i)) + 44 * np.sin(.09 * y)
        scene[(x - 4 * i - 32)**2 + (y - 60)**2 < 19**2] = 34
        frames.append(scene)
    return np.array(frames, dtype=np.uint8)


class PhotoTests(unittest.TestCase):
    def test_long_parallel_render_matches_one_batch(self):
        source = film(88)
        source[40:43] = 0
        source[56:60] = 255
        for strength in (0, .87):
            expected = photograph(source, strength, batch=len(source))
            np.testing.assert_array_equal(photograph(source, strength), expected)

    def test_flash_repair_protects_motion_and_charges_shared_slots(self):
        source = np.full((3, 8, 160), 2, np.uint8)
        source[:, 0, :3] = 1
        source[:, 1, 8] = 1
        source[:, 2, 16] = 1
        source[:, 3, 24] = 1
        source[1, 4, 32] = 1  # a real one-frame change
        luma = (3 - source) * 85
        luma[1, 3, 24] += 12  # moving, despite the same four-shade code
        luma[1, 7, 16] += 12
        movie = plan(pack_tiles(source), FPS, luma=luma)
        shown = source.copy()
        shown[1] = 2
        shown[1, 7, 16] = 1  # a unique private tile
        tiles, ids = np.unique(pack_tiles(shown), return_inverse=True)
        ids = ids.reshape(3, 20)
        shared = ids[1, 0]
        private = np.arange(len(tiles)) != shared
        for budget in (0, 1, 2, 3, 8):
            frames = ids.copy()
            table = _repair_flashes(movie, tiles, frames, private, np.full(3, budget), budget)
            actual = unpack_tiles(table[frames]).reshape(3, 20, 8, 8)
            actual = actual.transpose(0, 2, 1, 3).reshape(shown.shape)
            expected = shown.copy()
            if budget:
                expected[1, 2, 16] = 1
            if budget >= 2:
                expected[1, 0, :3] = 1
            if budget >= 3:
                expected[1, 1, 8] = 1
            np.testing.assert_array_equal(actual, expected)
            self.assertLessEqual(len(set(frames[1]) - {shared}), max(1, budget))

    def test_source_brightness_in_tile_order(self):
        src = np.full((1, 16, 160), 255, np.uint8)
        src[:, 8:, 8:16] = 0
        packed = pack_tiles(np.zeros_like(src))
        m = plan(packed, FPS, luma=src)
        original = unpack_tiles(packed)
        target = _target(m, 0, original)
        self.assertEqual(np.flatnonzero(target.any(axis=1)).tolist(), [21])
        # The pixel term retains 75% of the dither, while a local
        # brightness term retains 7/8 of the unquantized reference.
        self.assertTrue((target[21, :64] == .75).all())
        self.assertTrue((target[21, 64:] == 5.25).all())
        use = np.arange(len(original)) % 2 == 1
        np.testing.assert_array_equal(_target(m, 0, original[use], use), target[use])
        with self.assertRaises(ValueError):
            plan(packed, FPS, luma=src[:, :8])

    def test_one_upload_can_cover_multiple_cells(self):
        # The first cell has the largest individual error. A representative
        # for the other two saves more error across the whole screen.
        cost = np.array([10, 8, 8], np.float32)
        fresh = np.array([[0, 18, 18], [18, 0, 2], [18, 2, 0]], np.float32)
        chosen = _uploads(cost, fresh, np.zeros(3, np.float32), 3)
        self.assertEqual(chosen, [1, 0, 2])
        self.assertEqual(_uploads(cost, fresh, np.full(3, 20), 1), [])

    def test_cached_tiles_share_the_capacity_but_not_the_upload_budget(self):
        cost = np.array([10, 9, 8], np.float32)
        options = np.full((3, 3), 50, np.float32)
        np.fill_diagonal(options, 0)
        # Only column zero is still resident. One slot remains after
        # uploading the most valuable new pattern.
        price = np.zeros(2, np.float32)
        self.assertEqual(_uploads(cost, options, price, 3, resident=1, uploads=1), [0, 1])
        self.assertEqual(_uploads(cost, options, price, 3, resident=1, uploads=0), [0])
        self.assertEqual(_uploads(cost, options, price, 1, resident=1, uploads=1), [0])

    def test_paths_remove_oscillation_without_introducing_tiles(self):
        image = np.ones((5, 8, 160), np.uint8)
        image[:, 0, 8] = 2
        image[:, 0, 17] = 2
        movie = plan(pack_tiles(image), FPS)
        # Use two equally close approximations to the first cell, one
        # alternating with the other. Keep the other 19 cells exact.
        movie.common = movie.common[:2]
        out = movie.frames.copy()
        out[::2, 0], out[1::2, 0] = out[0, 1], out[0, 2]
        out[:, 3:] = out[:, 1:2]
        movie.frames[:, 3:] = out[:, 3:]
        before = out.copy()
        _paths(movie, movie.tiles, out)
        self.assertTrue((out[:, 0] == out[0, 0]).all())
        np.testing.assert_array_equal(out[:, 1:], before[:, 1:])
        for actual, previous in zip(out, before):
            self.assertTrue(set(actual) <= set(previous) | set(movie.common))

    def test_overlap_is_independent_of_batch_size(self):
        source = film(21)
        all_at_once = photograph(source, .87)
        for batch in (1, 3, 7, 8, 16):
            np.testing.assert_array_equal(all_at_once, photograph(source, .87, batch=batch))
        with self.assertRaises(ValueError):
            photograph(source, .87, batch=-1)

    def test_fades_retain_dark_and_light_levels_then_clear(self):
        ramp = np.arange(33, -1, -1, dtype=np.uint8)
        source = np.tile(ramp[:, None, None], (1, 8, 160))
        for luma, invert in ((source, True), (255 - source, False)):
            packed = photograph(luma, .87, batch=7)
            codes = unpack_tiles(packed).reshape(len(ramp), -1)
            distances = (3 - codes if invert else codes).mean(axis=1) * 85
            self.assertTrue((np.diff(distances) <= 0).all())
            self.assertGreaterEqual(len(np.unique(distances)), 5)
            self.assertGreater(distances[-6], 0)
            self.assertEqual(distances[-1], 0)

    def test_black_and_white_are_exact_next_to_moving_detail(self):
        source = film(11)
        source[:, :, 0::8] = 255
        source[:, :, 1::8] = 0
        for strength in (0, .87, 1):
            tiles = photograph(source, strength, batch=2)
            data = unpack_tiles(tiles).reshape(-1, 8, 8)
            self.assertTrue((data[:, :, 0] == 0).all())
            self.assertTrue((data[:, :, 1] == 3).all())

    def test_no_ghost_after_cut_and_no_unstable_midpoint(self):
        source = np.array([np.full((8, 160), n, np.uint8)
                           for n in [0, 0, 255, 255, 0, 0]])
        tiles = photograph(source, .87, batch=2)
        self.assertEqual(unpack_tiles(tiles).reshape(6, -1)[:, 0].tolist(), [3, 3, 0, 0, 3, 3])
        almost = np.array([np.full((8, 160), n, np.uint8) for n in [127, 128] * 9])
        self.assertTrue((photograph(almost, 0, batch=3) == photograph(almost, 0)[0]).all())

    def test_cost_table_matches_energy_of_feature_vectors(self):
        a = np.random.default_rng(18).integers(0, 4, (82, 64)).astype(np.float32)
        b = a + (7 / 16) * (np.roll(a, 1, axis=0) - a)
        x, y = _features(a), _features(b)
        np.testing.assert_array_equal(_distances(x, y), cdist(x, y, "sqeuclidean"))

    def test_tone_features_preserve_two_row_and_whole_tile_sums(self):
        rng = np.random.default_rng(33)
        for width in (16, 64):
            for cells in (rng.integers(0, 4, (211, width), dtype=np.uint8),
                          rng.random((211, width), dtype=np.float32) * 3):
                raw = cells.astype(np.float32)
                halves = raw.reshape(len(raw), -1, 2, 4, 2).sum(axis=(2, 4)) * .5
                expected = np.column_stack((raw, halves.reshape(len(raw), -1)))
                np.testing.assert_array_equal(_features(cells), expected)

    def test_greedy_updates_match_recomputing_all_remaining_gains(self):
        rng = np.random.default_rng(17)
        for cells in (1, 4, 20, 140):
            for budget in (0, 3, 15):
                fresh = rng.integers(0, 50, (cells, 22)).astype(np.float32)
                costs = rng.integers(0, 50, cells).astype(np.float32)
                # Multiples of five give integer charges at the 1.4 rate.
                price = rng.integers(0, 3, 15).astype(np.float32) * 5
                actual = _uploads(costs, fresh, price, 18, resident=7, uploads=budget)
                expected = []
                for _ in range(18):
                    score = np.maximum(costs[:, None] - fresh, 0).sum(axis=0)
                    score[7:] -= 1.4 * price
                    if not budget:
                        score[7:] = 0
                    pick = score.argmax()
                    if score[pick] <= 0:
                        break
                    expected.append(pick)
                    costs = np.minimum(costs, fresh[:, pick])
                    if pick >= 7:
                        budget -= 1
                self.assertEqual(actual, expected)

    def test_dynamic_matches_are_free_only_on_their_own_side(self):
        rng = np.random.default_rng(71)
        pictures = rng.integers(0, 4, size=(2, 120, 160), dtype=np.uint8)
        original = pack_tiles(np.tile(pictures, (5, 1, 1)))
        m = train_dictionary(plan(original, FPS))
        costs = learn(m.tiles, m.frames, m.common).costs
        out, stats = temporal_merge(m, costs, 32)
        self.assertTrue((out.counts <= m.limits).all())
        self.assertTrue((out.counts[:2] <= 32).all())
        self.assertGreater(int(out.counts[2:].max()), 32)
        shared = set(m.common.tolist())
        for i in range(2, len(original)):
            added = set(out.frames[i]) - shared - set(out.frames[i - 2])
            self.assertLessEqual(len(added), 32)
        delta = unpack_tiles(original).astype(int) - unpack_tiles(out.tiles[out.frames])
        self.assertEqual(stats.squared_error, int(np.square(delta).sum()) * 85**2)
        self.assertEqual(stats.changed_pixels, np.count_nonzero(delta))
        np.testing.assert_array_equal(m.tiles[m.frames], original)

    def test_flat_scenes_never_change(self):
        source = np.full((16, 120, 160), 255, np.uint8)
        source[::2] = 0
        packed = photograph(source, .8)
        m = train_dictionary(plan(packed, FPS))
        for budget in (0, 12):
            out, stats = temporal_merge(m, learn(m.tiles, m.frames, m.common).costs, budget)
            np.testing.assert_array_equal(out.tiles[out.frames], packed)
            self.assertEqual(stats.frames, 0)

    def test_shorter_pair_variants_protect_common_and_exact_tiles(self):
        source = film().astype(np.int16)
        source += np.random.default_rng(53).integers(-18, 19, source.shape, dtype=np.int16)
        luma = source.clip(0, 255).astype(np.uint8)
        m = train_dictionary(plan(photograph(luma, .87), FPS), motion=True)
        book = learn(m.tiles, m.frames, m.common)
        options = alternatives(m, book)
        np.testing.assert_array_equal(options.ids[m.common], m.common)
        np.testing.assert_array_equal(options.tiles[:len(m.tiles)], m.tiles)
        self.assertEqual(len(np.unique(options.tiles)), len(options.tiles))
        changed = options.ids != np.arange(len(m.tiles))
        self.assertTrue(changed.any())
        self.assertTrue((options.costs[changed] < book.costs[changed]).all())
        delta = (unpack_tiles(m.tiles).astype(int)
                 - unpack_tiles(options.tiles[options.ids]))
        self.assertLessEqual(np.abs(delta).max(), 1)
        # An 8x2 replacement cannot cost more in distortion than its
        # payload savings, even when measured without the local-tone term.
        self.assertTrue((np.square(delta).sum(axis=1) <= book.costs - options.costs).all())

    def test_preflight_samples_keep_original_limits_and_no_stale_chapters(self):
        src = np.tile(np.arange(960, dtype=np.uint16)[:, None, None] % 256,
                      (1, 8, 160)).astype(np.uint8)
        m = plan(photograph(src, .87), FPS, luma=src)
        m.chapters = (250, 500, 750)
        short = _sample(m)
        self.assertEqual(len(short.frames), 240)
        self.assertEqual(short.chapters, ())
        np.testing.assert_array_equal(short.luma[-20:], src[-20:])
        np.testing.assert_array_equal(short.limits[-20:], m.limits[-20:])
        np.testing.assert_array_equal(np.diff(short.ticks)[-20:-1], np.diff(m.ticks)[-20:-1])
        self.assertGreater(_payload(short, 2, len(src)), 0)
        self.assertIsNone(fit_motion(m, 2, 512 * BANK, preflight=True))
        self.assertEqual(m.chapters, (250, 500, 750))

    def test_adaptive_uploads_match_report_and_respect_both_banks(self):
        original = photograph(film(), .87)
        source = plan(original, FPS)
        m = train_dictionary(source, motion=True)
        again = train_dictionary(source, motion=True)
        np.testing.assert_array_equal(m.tiles[m.common], again.tiles[again.common])
        self.assertTrue(np.isin(source.tiles[source.common], m.tiles[m.common]).all())
        options = alternatives(m, learn(m.tiles, m.frames, m.common))
        for target in (0, 24, m.capacity):
            out, changes = temporal_merge(m, options.costs, target, adaptive=options)
            actual = out.tiles[out.frames]
            delta = unpack_tiles(original).astype(int) - unpack_tiles(actual)
            self.assertEqual(changes.changed_pixels, np.count_nonzero(delta))
            self.assertEqual(changes.squared_error, np.square(delta).sum() * 85**2)
            self.assertTrue((out.counts <= m.limits).all())
            if not target:
                self.assertFalse(out.counts.any())
            fixed = set(out.common)
            for row, count in zip(out.frames, out.counts):
                self.assertEqual(len(set(row) - fixed), count)
            np.testing.assert_array_equal(m.tiles[m.frames], original)

    def test_measured_temporal_fit_and_reproducibility(self):
        # Keep enough pictures to force a second pass even with sparse
        # map edits and the upload-weighted row dictionaries.
        luma = film(28)
        m = plan(photograph(luma, .87), FPS, luma=luma)
        enc = Encoder(merge(m)[0])
        stream = enc.schedule(2)
        self.assertGreater(len(stream.data) + BANK, 4 * BANK)
        result = fit(m, enc, stream, 4 * BANK, photo=True)
        self.assertTrue(result.temporal)
        self.assertLessEqual(len(result.stream.data) + BANK, 4 * BANK)
        self.assertEqual(result.stream.line, m.total_lines + 1)
        self.assertEqual(result.stream.width, 2)
        self.assertEqual(result.stream.data, result.encoder.schedule(2).data)
        self.assertTrue(any("upload_target" in record for record in result.attempts))


if __name__ == "__main__":
    unittest.main()
