"""Reconstruct all three DAC paths from the bytes put on a wide cartridge."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from badboy import wide
from badboy.audio import RATE, SOURCE_RATE
from badboy.codec import PRELOAD


def unpack(audio, lookup):
    pcm, volume, extra = (np.frombuffer(track, np.uint8) for track in audio)
    wave, pulse = np.frombuffer(lookup, np.uint8).reshape(2, 256)
    first = (pcm & 0xf0) | (extra & 15)
    second = ((pcm & 15) << 4) | (extra >> 4)
    codes = np.column_stack((first, second)).ravel()[2*PRELOAD-31:-33]
    gain = volume[PRELOAD:-1].astype(float).repeat(2) + 1
    base = (codes >> 4).astype(float)
    pairs = wave[codes]
    pulses = .5 * (base + (pulse[codes] >> 4))
    output = np.column_stack((base, pairs >> 4, pairs & 15, pulses))
    return (2 * output - 15) * gain[:, None]


class WideTests(unittest.TestCase):
    def test_integer_refinement_keeps_silence_and_reduces_distortion(self):
        rng = np.random.default_rng(56)
        for count in (9, 400):
            points = rng.uniform(0, 15, size=(count, 3)).astype(np.float32)
            weights = rng.uniform(1, 64, size=count)
            centers = np.full((16, 3), 8, np.float32)
            refined = wide._polish(points, weights, 8, centers)
            np.testing.assert_array_equal(refined[8], [8, 8, 8])
            self.assertEqual(refined.shape, (16, 3))
            np.testing.assert_array_equal(refined, np.rint(refined).clip(0, 15))

            def loss(table):
                delta = wide._geometry(points)[:, None] - wide._geometry(table)
                return weights @ (delta ** 2).sum(axis=2).min(axis=1)

            self.assertLess(loss(refined), loss(centers))

    def test_training_is_repeatable_and_keeps_dmg_codes(self):
        rng = np.random.default_rng(3)
        target = rng.normal(1, 36, size=(1058, 4)).astype(np.float32)
        target[:, 3] = target[:, 0]
        table = wide.train(target)
        np.testing.assert_array_equal(table, wide.train(target))
        np.testing.assert_array_equal(table[136], [8, 8, 8, 8])
        np.testing.assert_array_equal(table[:, 0], np.arange(256) // 16)
        pulse = 2 * table[:, 3] - table[:, 0]
        np.testing.assert_array_equal(pulse, np.rint(pulse).clip(0, 15))

    def test_lookup_layout_exhausts_every_code(self):
        rng = np.random.default_rng(38)
        table = rng.integers(0, 16, (256, 4)).astype(np.float32)
        table[:, 0] = np.arange(256) // 16
        table[:, 3] = .5 * (table[:, 0] + table[:, 3])
        gains = np.arange(128, dtype=np.uint8) % 8
        indices = rng.permutation(256).astype(np.uint8)
        audio, lookup = wide.pack(indices, gains, table)
        self.assertEqual(len(lookup), 512)
        self.assertTrue(all(len(track) == PRELOAD + 129 for track in audio))
        expected = (2 * table[indices] - 15) * (gains + 1).repeat(2)[:, None]
        np.testing.assert_array_equal(unpack(audio, lookup), expected)

    def test_silence_and_short_clips(self):
        for n in (0, 1, 2, 129, 277):
            with self.subTest(lines=n):
                audio, lookup = wide.soundtrack(np.zeros(2*n + 1, np.float32), PRELOAD + n)
                self.assertEqual((lookup[136], lookup[392]), (0x88, 0x8f))
                self.assertTrue(all(len(track) == PRELOAD + n + 1 for track in audio))
                np.testing.assert_array_equal(unpack(audio, lookup), np.ones((2*n, 4)))
        with self.assertRaisesRegex(ValueError, "two sample pairs"):
            wide.quantize(np.ones((3, 4)), np.ones((256, 4)))

    def test_upper_tone_on_color_and_alias_rejection_on_base(self):
        t = np.arange(SOURCE_RATE) * (2 * np.pi / SOURCE_RATE)
        mono = (.55 * np.sin(1370 * t) + .11 * np.sin(11900 * t)).astype(np.float32)
        audio, lookup = wide.soundtrack(mono, PRELOAD + 9100)
        samples = unpack(audio, lookup)

        def level(wave, freq, rate):
            x = np.exp(2j * np.pi * freq * np.arange(len(wave)) / rate)
            return abs(2 * np.mean((wave - 1) * x))

        color = samples[:, 1:3].ravel()
        self.assertGreater(level(color, 11900, 2*RATE), 10)
        self.assertLess(level(color, RATE-11900, 2*RATE), 1.5)
        for col in (0, 3):
            self.assertGreater(level(samples[:, col], 1370, RATE), 90)
            self.assertLess(level(samples[:, col], RATE-11900, RATE), 1.5)

    def test_phase_and_gain_of_wide_resampler(self):
        tone = 12000
        source = np.sin(2 * np.pi * tone * np.arange(8000) / SOURCE_RATE).astype(np.float32)
        target = wide.targets(source, 3000)[:, 1:3].ravel()
        ideal = np.sin(2 * np.pi * tone * (np.arange(len(target)) - .5) / (2 * RATE))
        self.assertLess(np.corrcoef(target[300:-300], ideal[300:-300])[0, 1], -.999)
        self.assertLess(np.abs(target - 1).max(), 133)


if __name__ == "__main__":
    unittest.main()
