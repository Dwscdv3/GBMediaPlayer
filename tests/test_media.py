"""Timestamp, aspect, signal level and seeking checks using lossless local videos."""

from fractions import Fraction
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from badboy.codec import REFRESH, timing
from badboy.media import _read_audio, detect_crop, geometry, read_clip, scaled_luma


def write_clip(path, timestamps, *, audio=False, width=160, height=120, rate=10,
               offset=0, picture=None):
    """Store distinct gray frames and a square wave with an optional PTS offset."""
    with av.open(str(path), "w") as mux:
        video = mux.add_stream("ffv1", rate=rate)
        video.width, video.height, video.pix_fmt = width, height, "gray"
        video.time_base = video.codec_context.time_base = Fraction(1, 1000)
        if audio:
            stream = mux.add_stream("pcm_s16le", rate=48000)
            stream.layout = "mono"
        for i, t in enumerate(timestamps):
            img = (picture(i) if picture is not None else
                   np.full((height, width), (i * 20 + 5) % 256, np.uint8))
            frame = av.VideoFrame.from_ndarray(img, format="gray")
            frame.pts, frame.time_base = t, Fraction(1, 1000)
            for packet in video.encode(frame):
                mux.mux(packet)
        for packet in video.encode():
            mux.mux(packet)
        if audio:
            for i in range(20):
                samples = np.full((1, 2400), 8192 if i % 2 == 0 else -8192, np.int16)
                frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
                frame.sample_rate = 48000
                frame.pts, frame.time_base = i * 2400 + offset, Fraction(1, 48000)
                for packet in stream.encode(frame):
                    mux.mux(packet)
            for packet in stream.encode():
                mux.mux(packet)


def write_packets(path, rate, gap=0):
    """1024 samples almost never lie on a millisecond timestamp boundary."""
    rng = np.random.default_rng(123)
    raw = rng.integers(-30000, 30001, size=(144, 1024), dtype=np.int16)
    with av.open(str(path), "w") as mux:
        stream = mux.add_stream("pcm_s16le", rate=rate)
        stream.layout = "mono"
        for index, samples in enumerate(raw):
            frame = av.AudioFrame.from_ndarray(samples[None], format="s16", layout="mono")
            frame.pts = 1024 * index + (gap if index >= 72 else 0)
            frame.time_base = Fraction(1, rate)
            frame.sample_rate = rate
            for packet in stream.encode(frame):
                mux.mux(packet)
        for packet in stream.encode():
            mux.mux(packet)
    return np.insert(raw.ravel(), 72 * 1024, np.zeros(gap)).astype(np.float32) / 32768


class MediaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        folder = Path(cls.temp.name)
        cls.cfr = folder / "乐曲.mkv"
        cls.vfr = folder / "long still.mkv"
        cls.offset = folder / "offset.mkv"
        write_clip(cls.cfr, range(0, 1000, 100), audio=True, offset=4800)
        write_clip(cls.vfr, (0, 60, 240, 280, 760, 960), audio=True)
        write_clip(cls.offset, range(200, 1200, 100), width=90, height=160)

    def test_aspect_and_centering(self):
        self.assertEqual(geometry(Fraction(4, 3), 144), (160, 120))
        self.assertEqual(geometry(Fraction(16, 9), 144), (160, 90))
        self.assertEqual(geometry(Fraction(9, 16), 144), (81, 144))
        clip = read_clip(self.offset)
        self.assertIsNone(clip.mono)
        self.assertEqual(clip.start, Fraction(1, 5))
        self.assertEqual(clip.source_seconds, 1)
        self.assertEqual(clip.luma.shape, (10, 144, 160))
        self.assertFalse(clip.luma[:, :, :39].any())
        self.assertFalse(clip.luma[:, :, 120:].any())
        self.assertTrue(clip.luma[:, :, 39:120].any())

    def test_integer_luma_integration(self):
        # Two 3x3 sums (472 and 473) straddle the first shade boundary.
        data = np.full((9, 18), 128, dtype=np.uint8)
        data[:3, :6] = 52
        data[0, :2] = 54
        data[0, 3:5] = [54, 55]
        data[3:6, :3], data[3:6, 3:6] = 235, 16
        frame = av.VideoFrame.from_ndarray(data, format="yuv420p")
        img = scaled_luma(None, frame, 6, 2)
        self.assertEqual(img[0, :2].tolist(), [42, 43])
        self.assertEqual(img[1, :2].tolist(), [255, 0])
        gray = av.VideoFrame.from_ndarray(np.full((12, 15), 16, np.uint8), format="gray")
        self.assertTrue((scaled_luma(None, gray, 5, 4) == 16).all())
        plane = np.tile(np.arange(256, dtype=np.uint8), (3, 1))
        ramp = av.VideoFrame.from_ndarray(plane, format="yuv420p")
        expected = np.rint((np.arange(256) - 16).clip(0, 219) * (255 / 219)).astype(np.uint8)
        np.testing.assert_array_equal(scaled_luma(None, ramp, 256, 2)[0], expected)

    def test_integer_accumulator_boundaries(self):
        rng = np.random.default_rng(373)
        for dx, dy in ((1, 1), (3, 3), (9, 9), (257, 1), (129, 2), (33, 35)):
            raw = rng.integers(0, 256, (dy * 4, dx * 6), np.uint8)
            raw[:dy, :dx], raw[:dy, dx:2*dx] = 255, 0
            total = raw.reshape(4, dy, 6, dx).sum(axis=(1, 3), dtype=np.int64)
            size = dx * dy
            gray = av.VideoFrame.from_ndarray(raw, format="gray")
            np.testing.assert_array_equal(scaled_luma(None, gray, 6, 4),
                                          (total + size // 2) // size)
            packed = np.pad(raw, ((0, 2 * dy), (0, 0)), constant_values=128)
            yuv = av.VideoFrame.from_ndarray(packed, format="yuv420p")
            span = 219 * size
            expected = ((total - 16 * size).clip(0, span) * 255 + span // 2) // span
            np.testing.assert_array_equal(scaled_luma(None, yuv, 6, 4), expected)

    def test_staggered_tracks_and_seeking(self):
        clip = read_clip(self.cfr)
        self.assertEqual(clip.seconds, 1)
        self.assertEqual(len(clip.mono), 48000)
        self.assertTrue((clip.mono[:4800] == 0).all())
        np.testing.assert_allclose(clip.mono[4800:7200], .25)
        np.testing.assert_allclose(clip.mono[7200:9600], -.25)
        for n in (130, 650):
            part = read_clip(self.cfr, start=Fraction(n, 1000), duration=Fraction(3, 10))
            np.testing.assert_array_equal(part.mono, clip.mono[n * 48:n * 48 + 14400])
        self.assertIsNone(read_clip(self.cfr, sound=False).mono)

    def test_millisecond_packet_rounding_preserves_pcm_and_real_gaps(self):
        with TemporaryDirectory() as td:
            for gap in (0, 4800):
                path = Path(td) / f"pcm{gap}.mkv"
                reference = write_packets(path, 48000, gap)
                actual = _read_audio(path, Fraction(0), Fraction(3))
                np.testing.assert_array_equal(actual, reference[:144000])
                part = _read_audio(path, Fraction(3, 2), Fraction(1))
                np.testing.assert_array_equal(part, actual[72000:120000])

    def test_fractional_resampler_phase_after_seek(self):
        with TemporaryDirectory() as td:
            for ext in ("mkv", "wav"):
                path = Path(td) / ("phase." + ext)
                write_packets(path, 44100)
                full = _read_audio(path, Fraction(0), Fraction(3))
                part = _read_audio(path, Fraction(1531, 1000), Fraction(1))
                self.assertGreater(float(part.std()), .1)
                np.testing.assert_array_equal(part, full[73488:121488])

    def test_crop_before_scaling(self):
        clip = read_clip(self.cfr, crop=(120, 90, 20, 15))
        self.assertEqual((clip.width, clip.height), (160, 120))
        self.assertEqual(clip.luma[:, 22, 18].tolist(), list(range(5, 205, 20)))
        narrow = read_clip(self.cfr, crop=(80, 120, 40, 0))
        self.assertEqual((narrow.width, narrow.height), (96, 144))
        for crop in ((161, 90, 0, 0), (40, 70, 0, 60), (10, 10, -1, 0)):
            with self.assertRaises(ValueError):
                read_clip(self.cfr, crop=crop)

    def test_auto_crop_uses_selected_interval_and_keeps_subtitles(self):
        def image(i):
            pic = np.full((120, 160), 4, np.uint8)
            if i < 3:  # black leader
                return pic
            pic[12:108, 16:144] = 142
            pic[1, 1] = 255  # a single hot pixel
            if i >= 20:
                pic[112:118, 60:100] = 180
            if i >= 40:
                pic[:, :8] = 120
            return pic

        with TemporaryDirectory() as td:
            path = Path(td) / "bars.mkv"
            write_clip(path, range(0, 6000, 100), picture=image)
            self.assertEqual(detect_crop(path, duration=Fraction(2)), (128, 96, 16, 12))
            self.assertEqual(detect_crop(path, Fraction(2), Fraction(2)), (128, 120, 16, 0))
            self.assertIsNone(detect_crop(path))
            self.assertIsNone(detect_crop(path, duration=Fraction(1, 2)))
            self.assertIsNone(detect_crop(self.cfr))

    def test_auto_crop_preserves_nearby_integer_scale(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "pillarbox.mkv"
            # 154x120 inside a 212x120 frame. Keep three black pixels
            # on either side to avoid interpolating the active picture.
            image = np.zeros((120, 212), np.uint8)
            image[:, 29:-29] = 160
            write_clip(path, range(0, 18000, 1000), rate=1, width=212, picture=lambda i: image)
            self.assertEqual(detect_crop(path), (160, 120, 26, 0))

    def test_auto_crop_requires_matching_sides(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "off-center.mkv"
            image = np.zeros((120, 160), np.uint8)
            image[:, 16:-26] = 150
            write_clip(path, range(0, 1000, 100), picture=lambda i: image)
            self.assertIsNone(detect_crop(path))

    def test_vfr_cut_inside_hold(self):
        clip = read_clip(self.vfr, fps=Fraction(10), duration=Fraction(3, 5))
        self.assertEqual(clip.source_seconds, Fraction(3, 5))
        self.assertEqual(clip.luma[:, 0, 0].tolist(), [5, 25, 45, 65, 65, 65])
        self.assertEqual(len(clip.mono), 28800)
        inside = read_clip(self.vfr, fps=Fraction(10), start=Fraction(31, 100),
                           duration=Fraction(3, 10))
        self.assertEqual(inside.luma[:, 0, 0].tolist(), [65, 65, 65])
        self.assertEqual(inside.source_seconds, Fraction(3, 10))

    def test_fractional_endpoint_uses_lcd_clock(self):
        for ms in (1, 162, 425, 490, 899):
            duration = Fraction(ms, 1000)
            clip = read_clip(self.cfr, fps=Fraction(5), duration=duration)
            self.assertEqual(len(clip.luma), max(1, round(duration * 5)))
            self.assertEqual(len(clip.mono), ms * 48)
            t = timing(len(clip.luma), clip.rate, clip.source_seconds)
            self.assertEqual(t[-1], max(1, round(duration * REFRESH)))
            self.assertTrue((np.diff(t) >= 1).all())

    def test_empty_ranges_are_errors(self):
        for kwargs in ({"start": -1}, {"duration": 0}, {"start": Fraction(5, 4)}):
            with self.assertRaises(ValueError):
                read_clip(self.cfr, **kwargs)


if __name__ == "__main__":
    unittest.main()
