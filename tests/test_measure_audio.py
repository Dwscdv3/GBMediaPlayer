"""Synthetic controls for timing and treble measurements on emulator audio."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy import signal
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from measure_audio import _match, align, drift, load, metrics


class RecordingTests(unittest.TestCase):
    RATE = 48_000

    @classmethod
    def setUpClass(cls):
        cls.rng = np.random.default_rng(958)
        band = signal.butter(8, 7600, fs=cls.RATE, output="sos")
        cls.raw = cls.rng.standard_normal(6 * cls.RATE)
        cls.ref = signal.sosfilt(band, cls.raw).astype(np.float32)

    def test_alignment_tolerates_boot_and_inverted_polarity(self):
        ref = self.ref
        recording = np.pad(-ref * 3, (23457, 100))
        offset, aligned, expected = align(recording, ref, self.RATE, max_delay=1)
        self.assertEqual(offset, 23457)
        np.testing.assert_array_equal(expected, ref)
        np.testing.assert_array_equal(aligned, -3 * ref)
        self.assertEqual(drift(aligned, expected, self.RATE)["lag_range_ms"], 0)
        with self.assertRaisesRegex(ValueError, "silent"):
            align(np.zeros_like(ref), ref, self.RATE, 2)
        with self.assertRaisesRegex(ValueError, "short"):
            align(ref[:3000], ref, self.RATE, 2)

    def test_drift_detects_small_phase_step(self):
        ref = self.ref
        mid = 3 * self.RATE
        late = np.concatenate((ref[:mid], ref[mid - 48:-48]))
        result = drift(late, ref, self.RATE)
        self.assertGreaterEqual(result["timing_windows"], 3)
        self.assertEqual(result["lag_range_ms"], 1.0)

    def test_fade_cannot_pull_alignment_into_a_louder_passage(self):
        window = self.ref[:4096] * .001
        region = np.concatenate((window[:128] * 1000, -window))
        raw = signal.correlate(region, window, mode="valid")
        self.assertNotEqual(np.abs(raw).argmax(), 128)
        lag, confidence = _match(region, window)
        self.assertEqual(lag, 128)
        self.assertAlmostEqual(confidence, 1, places=4)

    def test_image_and_passband_noise_are_distinct(self):
        ref = self.ref[:2 * self.RATE]
        t = np.arange(len(ref)) / self.RATE
        clean = metrics(ref, ref, self.RATE)
        hiss = metrics(ref + .12 * np.sin(2 * np.pi * 6550 * t), ref, self.RATE)
        image = metrics(ref + .12 * np.sin(2 * np.pi * 13450 * t), ref, self.RATE)
        quality = "fit_over_residual_40_8750_dB"
        treble = "residual_5000_8000_over_passband_dB"
        ultrahigh = "total_9200_20000_over_passband_dB"
        self.assertGreater(clean[quality], 90)
        self.assertLess(hiss[quality], 30)
        self.assertGreater(hiss[treble], image[treble] + 40)
        self.assertGreater(image[ultrahigh], hiss[ultrahigh] + 10)
        with self.assertRaisesRegex(ValueError, "40 kHz"):
            metrics(ref, ref, 32000)

    def test_raw_and_stereo_wav_loaders(self):
        samples = self.ref[:120]
        with TemporaryDirectory() as td:
            root = Path(td)
            samples.tofile(root / "mono.f32")
            wavfile.write(root / "stereo.wav", self.RATE, np.stack((samples, -samples), 1))
            rate, mono = load(root / "mono.f32", self.RATE)
            self.assertEqual(rate, self.RATE)
            np.testing.assert_array_equal(mono, samples)
            rate, mixed = load(root / "stereo.wav", 1)
            self.assertEqual(rate, self.RATE)
            np.testing.assert_array_equal(mixed, np.zeros_like(samples))
            np.save(root / "bad.npy", [np.nan])
            with self.assertRaisesRegex(ValueError, "Invalid audio"):
                load(root / "bad.npy", self.RATE)

    def test_real_treble_and_unrelated_images_with_equal_power(self):
        band = signal.butter(12, (10000, 14400), "bandpass", fs=self.RATE, output="sos")
        low = signal.sosfilt(signal.butter(16, 5700, fs=self.RATE, output="sos"), self.raw)
        high = signal.sosfilt(band, self.raw) * .25
        reference = low + high
        fit = "fit_over_residual_9200_15000_dB"
        gain = "gain_9200_15000_vs_300_8750_dB"
        real = metrics(low + .5 * high, reference, self.RATE)
        unrelated = metrics(low + .5 * high[::-1], reference, self.RATE)
        self.assertAlmostEqual(real[gain], -6.02, delta=.1)
        self.assertGreater(real[fit], 30)
        self.assertLess(unrelated[fit], -15)
        self.assertIsNone(metrics(low, low, self.RATE)[fit])


if __name__ == "__main__":
    unittest.main()
