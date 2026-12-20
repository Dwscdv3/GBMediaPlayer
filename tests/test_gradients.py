"""Gradient screening must preserve contours and behave across batch boundaries."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from badboy.gradients import gradients
from badboy.media import convert
from badboy.quality import spatial
from measure_video import render


class GradientTests(unittest.TestCase):
    def test_silhouette_and_disabled_dither(self):
        rng = np.random.default_rng(513)
        y = rng.integers(0, 2, (17, 120, 160), dtype=np.uint8) * 255
        y[:, 50, 80:90] = 142
        np.testing.assert_array_equal(gradients(y), convert(y))
        y.fill(42)
        np.testing.assert_array_equal(gradients(y, 0), convert(y))
        for strength in (-1, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                gradients(y, strength)

    def test_broad_ramp_retains_local_brightness(self):
        y = np.broadcast_to(np.arange(160, dtype=np.uint8) // 2, (4, 120, 160)).copy()
        y[:, 48:64, 40:90] = 255
        displayed = render(gradients(y))
        plain = render(convert(y))
        self.assertTrue((displayed[:, 48:64, 40:90] == 255).all())
        self.assertFalse(np.diff(displayed, axis=0).any())
        target = spatial(y, displayed, sigma=1)
        baseline = spatial(y, plain, sigma=1)
        self.assertGreater(target["psnr_db"], baseline["psnr_db"] + 8)

    def test_overlap_handles_cuts_and_one_frame_batches(self):
        rng = np.random.default_rng(97)
        y = rng.integers(16, 22, (27, 72, 160), dtype=np.uint8)
        y[[0, 6, 7, 20, 26]] = 0
        y[11:17] = 255 - y[11:17]
        screened = gradients(y, batch=27)
        for batch in (1, 2, 6, 13, 64):
            np.testing.assert_array_equal(gradients(y, batch=batch), screened)
        self.assertTrue((render(screened)[[0, 6, 7, 20, 26]] == 0).all())


if __name__ == "__main__":
    unittest.main()
