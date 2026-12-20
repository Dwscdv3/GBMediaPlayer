"""Clock, amplitude and byte-layout checks using generated mono signals."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from badboy import hifi
from badboy.audio import (
    EARLY, RATE, SOURCE_RATE, normalize, odd_samples, quantize, resample, soundtrack,
)
from badboy.codec import CLOCK, DOTS, PRELOAD


def tone(hz, count, rate=SOURCE_RATE, offset=0):
    time = (np.arange(count) + offset) / rate
    return np.sin(2 * np.pi * hz * time).astype(np.float32)


class AudioTests(unittest.TestCase):
    def test_normalization_has_a_fixed_quantile_precision(self):
        # A long track puts the percentile close to a jump in amplitude.
        # The gain must be identical on both sides of the NumPy 2.0 change.
        wave = np.full(100_002, .94, np.float32)
        wave[-11:] = 1
        original = wave.copy()
        expected = 1 + wave * np.float32(-119)
        np.testing.assert_array_equal(normalize(wave), expected)
        np.testing.assert_array_equal(wave, original)
        np.testing.assert_array_equal(normalize(np.array([.5], np.float32)), [-118])

    def test_fractional_clock_and_sample_hold(self):
        self.assertEqual(RATE, 2 * CLOCK / DOTS)
        n = 16_000
        for hz in (997, 6_230, 7_900):
            with self.subTest(hz=hz):
                x = tone(hz, n)
                y = resample(x, int(n * RATE / SOURCE_RATE))
                # The mean over a centered DAC interval has sinc gain.
                ideal = tone(hz, len(y), RATE) * np.sinc(hz / RATE)
                np.testing.assert_allclose(y[120:-120], ideal[120:-120], atol=5e-4)

    def test_above_nyquist_is_filtered(self):
        y = resample(tone(10_400, 16_000), 6_000)
        self.assertLess(np.max(np.abs(y[120:-120])), 1e-4)

    def test_interleaved_samples_land_half_a_period_later(self):
        for hz in (157, 1_109, 8_200):
            x = tone(hz, 2048, RATE)
            y = odd_samples(x)
            self.assertEqual(y.shape, x.shape)
            ideal = tone(hz, len(x), RATE, offset=.5)
            np.testing.assert_allclose(y[64:-64], ideal[64:-64], atol=1e-4)

    def test_clip_padding_and_silent_dac(self):
        for n in (0, 1, 5, 127):
            with self.subTest(samples=n):
                source = np.ones(n, np.float32)
                padded = resample(source, 160)
                self.assertEqual(len(odd_samples(source)), n)
                self.assertEqual(len(padded), 160)
                self.assertFalse(padded[int(np.ceil(n * RATE / SOURCE_RATE)):].any())
        # Silence stays on the same DAC code even across block boundaries.
        lines = PRELOAD + 281
        pcm, gain = soundtrack(np.zeros(2_000, np.float32), lines)
        self.assertEqual(pcm, b"\x88" * (lines + 1))
        self.assertEqual(gain, bytes(lines + 1))

    def test_wave_ram_lead_and_gain_alignment(self):
        lines = PRELOAD + 129
        source = tone(735, 1_000)
        pcm, gain = soundtrack(source, lines)
        self.assertEqual((len(pcm), len(gain)), (lines + 1, lines + 1))
        codes, gains = quantize(resample(source, 2 * (lines - PRELOAD)))
        data = np.frombuffer(pcm, np.uint8)
        # A write supplies the high sample 31 clocks later, then the low.
        first = PRELOAD * 2 - 31
        unpacked = np.column_stack((data >> 4, data & 15)).ravel()
        np.testing.assert_array_equal(unpacked[first:first + len(codes)], codes)
        self.assertTrue((unpacked[:first] == 8).all())
        self.assertTrue((unpacked[first + len(codes):] == 8).all())
        self.assertEqual(gain, bytes(PRELOAD) + gains.tobytes() + b"\0")

    def test_variable_gain_beats_fixed_four_bit_pcm(self):
        # Cross multiple gain-search windows, including a batch boundary.
        n = 65_536 + 258
        wave = (.54 * tone(157, n, RATE) + .245 * tone(1109, n, RATE)
                + .15 * tone(4199, n, RATE))
        codes, gains = quantize(wave)
        self.assertEqual((len(codes), len(gains)), (n, n // 2))
        self.assertTrue((codes < 16).all() and (gains < 8).all())
        levels = codes.astype(float) * 2 - 15
        amp = gains.astype(float) + 1
        decoded = levels * np.repeat(amp, 2)
        step = EARLY / 2 * np.diff(amp) * levels[1:-1:2]
        decoded[1:-1:2] += step
        decoded[2::2] += step
        target = normalize(wave)
        fixed = (np.rint((target / 8 + 15) / 2).clip(0, 15) * 2 - 15) * 8
        error = decoded - target
        self.assertLess(error.std(), .6 * (fixed - target).std())
        self.assertLess(np.abs(error).max(), 12)

    def test_incomplete_line_is_rejected(self):
        with self.assertRaises(ValueError):
            quantize(np.ones(11, np.float32))

    def test_high_rate_stream_uses_matching_sample_phases(self):
        lines = PRELOAD + 257
        source = tone(1_499, 2_000)
        result = hifi.soundtrack(source, lines)
        expected = hifi.quantize(resample(source, 2 * (lines - PRELOAD)))
        first = PRELOAD * 2 - 31
        for index in (0, 2):
            data = np.frombuffer(result[index], np.uint8)
            self.assertEqual(len(data), lines + 1)
            samples = np.column_stack((data >> 4, data & 15)).ravel()
            target = expected[index]
            np.testing.assert_array_equal(samples[first:first + len(target)], target)
        self.assertEqual(result[1], bytes(PRELOAD) + expected[1].tobytes() + b"\0")

    def test_joint_gain_reserves_headroom_for_midpoints(self):
        # A near-Nyquist tone can peak between quiet base samples. Compare
        # with adding intermediate values to a frozen base trajectory.
        n = 8192
        data = (.45 * tone(7200, n, RATE) + .36 * tone(127, n, RATE)
                + .18 * tone(3203, n, RATE))
        base, gain = quantize(data)
        extension = hifi.extend(data, base, gain)
        before = normalize(data)
        odd = 1 + odd_samples(before - 1)
        old_midpoint = (2 * extension.astype(float) - 15) * np.repeat(gain + 1, 2)

        codes, gains, extra = hifi.quantize(data)
        target = normalize(np.column_stack((data, odd_samples(data))))
        levels = 2 * np.column_stack((codes, extra)).astype(float) - 15
        error = levels * np.repeat(gains + 1, 2)[:, None] - target
        self.assertLess(np.abs(error[:, 1]).max(), 20)
        self.assertLess(error[:, 1].std(), .6 * (old_midpoint - odd).std())
        self.assertLess(error[:, 0].std(), 3.5)
        self.assertLess(error.mean(axis=1).std(), 2.0)


if __name__ == "__main__":
    unittest.main()
