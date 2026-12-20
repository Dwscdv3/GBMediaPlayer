"""Headless SameBoy alignment, audio capture and optional core integration."""

import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy import signal
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from test_player import HAS_PYBOY, HAS_RGBDS, fixture
from badboy.codec import REFRESH
from badboy.sameboy import MODELS, SameBoy
from verify_sameboy import (Recorder, align, chapter_offsets, check, check_controls, check_seeks,
                            compare_sound, control_windows, expected, pause_duration, reference,
                            seek_prefix, seek_sequence)


class SameBoyTests(unittest.TestCase):
    def test_pause_check_rejects_dropped_and_wrong_pictures(self):
        target = np.arange(48).repeat(2)
        for duration in (16, 20, 24):
            actual = np.r_[target[:4], np.repeat(target[3], duration), target[4:-duration]]
            self.assertEqual(pause_duration(actual, target, 16), duration)
            for i in (6, 65):
                damaged = actual.copy()
                damaged[i] += 1
                with self.assertRaises(ValueError):
                    pause_duration(damaged, target, 16)
        with self.assertRaises(ValueError):
            pause_duration(target, target, 16)
        self.assertEqual(list(control_windows(np.zeros(900))), [])
        self.assertEqual(list(control_windows(target)), [])
        windows = list(control_windows(np.arange(5301).repeat(2)))
        self.assertEqual(len(windows), 20)
        self.assertTrue((np.diff(windows) >= 96).all())

    @unittest.skipUnless(HAS_PYBOY and HAS_RGBDS and os.getenv("BADBOY_SAMEBOY"),
                         "Set BADBOY_SAMEBOY to a SameBoy libretro core")
    def test_pause_and_mute_match_continuous_sound(self):
        library = Path(os.environ["BADBOY_SAMEBOY"])
        with TemporaryDirectory() as td:
            for raster, model in ((False, "dmg"), (False, "cgb"), (True, "agb")):
                rom = fixture(Path(td), raster, 3, 272)
                frames, durations = reference(rom)
                target = expected(frames, durations, model != "dmg")
                run = check(rom, library, model, target, wav_dir=Path(td))
                controls = check_controls(rom, library, model, target, run["boot_refreshes"],
                                          wavfile.read(run["wav"]))
                self.assertGreaterEqual(controls["pause_checks"], 1)
                self.assertGreaterEqual(controls["mute_checks"], 1)
                total = controls["pause_checks"] + controls["mute_checks"]
                self.assertEqual(controls["audio_checks"], total)
                self.assertEqual(controls["silent_prefixes"], 0)
                self.assertLessEqual(controls["max_offset_samples"], 1)
                self.assertLess(controls["max_quiet_std"], 5)

    def test_audio_seek_allows_one_rounding_sample_and_checks_gain(self):
        wave = np.random.default_rng(74).integers(-8000, 8000, 13000, dtype=np.int16)
        for delta in (-1, 0, 1):
            clip = wave[100 + delta:12000 + delta]
            self.assertEqual(compare_sound(wave, clip, 100), (delta, 1.0))
        empty = np.zeros_like(wave)
        self.assertIsNone(compare_sound(empty, empty[100:12000], 100))
        for clip in (wave[103:12003], wave[100:12000] // 2, empty[100:12000]):
            with self.assertRaisesRegex(ValueError, "Sound differs"):
                compare_sound(wave, clip, 100)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            compare_sound(wave, wave[100:], 100)

    def test_seek_prefix_extends_past_black_leaders(self):
        target = np.zeros(1200, dtype="V32")
        offsets = np.array([0, 600])
        ends = np.array([600, 1200])
        self.assertTrue(seek_prefix(target, offsets, ends, 0)[1])
        target[99] = b"first picture after fade"
        actual, repeated = seek_prefix(target, offsets, ends, 0)
        self.assertGreater(len(actual), 99)
        self.assertFalse(repeated)
        self.assertEqual(len(seek_prefix(target, [0, 1198], [1198, 1200], 1)[0]), 2)

    def test_chapter_offsets_and_short_final_segment(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "test.gb"
            def marks(*indices):
                info = {"chapters": [{"frame": i} for i in indices]}
                path.with_suffix(".json").write_text(json.dumps(info), encoding="utf-8")
                return chapter_offsets(path, np.array([40, 50, 62, 2]))

            for indices in ((), (0,), (4,), (2, 1), (2, 2)):
                with self.assertRaises(ValueError):
                    marks(*indices)
            offsets = marks(2, 3)
            np.testing.assert_array_equal(offsets, [0, 90, 152])
            self.assertEqual(list(seek_sequence(offsets, 154)),
                             [(64, 0), (128, 1), (64, 0), (128, 1), (128, 2)])
            self.assertEqual(list(seek_sequence(offsets, 210))[-1], (128, 0))

    @unittest.skipUnless(HAS_PYBOY and HAS_RGBDS and os.getenv("BADBOY_SAMEBOY"),
                         "Set BADBOY_SAMEBOY to a SameBoy libretro core")
    def test_seek_checker_compares_actual_chapter_prefixes(self):
        library = Path(os.environ["BADBOY_SAMEBOY"])
        with TemporaryDirectory() as td:
            for raster in (False, True):
                rom = fixture(Path(td), raster, 2, 184, chapters=(39, 80, 133))
                frames, durations = reference(rom)
                target = expected(frames, durations, False)
                boot = check(rom, library, "dmg", target)["boot_refreshes"]
                marks = np.r_[0, np.cumsum(durations)][[0, 39, 80, 133]]
                result = check_seeks(rom, library, "dmg", target, marks, boot)
                self.assertEqual(result, {"seeks_checked": 11, "ambiguous_seeks": 0})
                target[marks[1] + 10] = target[-1]
                with self.assertRaisesRegex(ValueError, "right to chapter 1"):
                    check_seeks(rom, library, "dmg", target, marks, boot)

    @unittest.skipUnless(HAS_PYBOY and HAS_RGBDS and os.getenv("BADBOY_SAMEBOY"),
                         "Set BADBOY_SAMEBOY to a SameBoy libretro core")
    def test_raster_seek_during_a_long_hold(self):
        library = Path(os.environ["BADBOY_SAMEBOY"])
        with TemporaryDirectory() as td:
            # A short press can begin and end between two pictures.
            rom = fixture(Path(td), True, 3, 12, fps=REFRESH / 24, chapters=(4, 8))
            frames, durations = reference(rom)
            target = expected(frames, durations, False)
            run = check(rom, library, "dmg", target, wav_dir=Path(td))
            offsets = np.r_[0, np.cumsum(durations)][[0, 4, 8]]
            result = check_seeks(rom, library, "dmg", target, offsets, run["boot_refreshes"],
                                 wavfile.read(run["wav"]))
            self.assertEqual(result["seeks_checked"], 8)
            self.assertEqual(result["ambiguous_seeks"], 0)
            self.assertEqual(result["audio_seeks_checked"], 8)
            self.assertLessEqual(result["max_seek_offset_samples"], 1)

    def test_constant_offset_cannot_hide_drops(self):
        screen = np.zeros((3, 120, 160), np.uint8)
        screen[1, :, 30:50] = 85
        screen[2, :, 30:50] = 170
        target = expected(screen, [1, 3, 2], True)
        before = np.array([b"boot", b"splash"], dtype="V32")
        actual = np.concatenate((before, target, target[-1:]))
        self.assertEqual(align(actual, target), (2, 1))
        actual[4] = target[0]
        with self.assertRaisesRegex(ValueError, "first at 2"):
            align(actual, target)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            align(actual[:3], target)
        self.assertEqual(align([b"a"] * 5, np.array([b"a"] * 3, dtype="V32")), (0, 3))

    def test_partial_recording_matches_the_full_sample_grid(self):
        rng = np.random.default_rng(167)
        source = rng.integers(-16000, 16000, (90000, 2), np.int16)
        for factor in (2, 32):
            full = Recorder(65536 * factor)
            full.push(source.tobytes())
            reference = full.select(0, 1)
            for start in (121, 1081, 15131):
                part = Recorder(65536 * factor, previous_samples=start)
                part.push(source[start:].tobytes())
                out = part.select(0, 1)
                # Only the first twelve resampled positions can see
                # the missing filter history at the cut.
                first = round(start / factor)
                np.testing.assert_array_equal(out[13:-1], reference[first+13:first+len(out)-1])

    def test_audio_filter_is_continuous_across_chunks(self):
        rng = np.random.default_rng(8493)
        native = rng.integers(-5000, 5001, (750173, 2), dtype=np.int16)
        for factor in (1, 2, 32):
            recorder = Recorder(65536 * factor)
            chunks = np.array_split(native, 21)
            for chunk in chunks:
                recorder.push(chunk.tobytes())
            result = recorder.select(1, 20)
            source = native.mean(axis=1, dtype=np.float32)
            if factor > 1:
                source = signal.resample_poly(source, 1, factor, window=recorder.kernel)
            a = round(len(chunks[0]) / factor)
            b = round((len(native) - len(chunks[-1])) / factor)
            np.testing.assert_array_equal(result, np.rint(source[a:b]).astype(np.int16))

    @unittest.skipUnless(HAS_PYBOY and HAS_RGBDS and os.getenv("BADBOY_SAMEBOY"),
                         "Set BADBOY_SAMEBOY to a SameBoy libretro core")
    def test_sameboy_matches_a_complete_cartridge(self):
        with TemporaryDirectory() as td:
            folder = Path(td)
            rom = fixture(folder, False, 3)
            wide = fixture(folder, False, 3, wide=True)
            frames, durations = reference(rom)
            for model in MODELS:
                target = expected(frames, durations, model not in ("dmg", "pocket"))
                result = check(rom, Path(os.environ["BADBOY_SAMEBOY"]), model, target, folder,
                               system_dir=folder)
                self.assertEqual(result["mismatches"], 0)
                self.assertEqual(result["possible_offsets"], 1)
                rate, audio = wavfile.read(result["wav"])
                self.assertEqual(rate, result["rate"])
                self.assertGreater(len(audio), rate // 2)
                # The same codes travel through different instructions and
                # queues. A single wrong fetch phase should change the WAV.
                other = check(wide, Path(os.environ["BADBOY_SAMEBOY"]), model, target, folder,
                              system_dir=folder)
                self.assertEqual(other["mismatches"], 0)
                np.testing.assert_array_equal(wavfile.read(other["wav"])[1], audio)

    @unittest.skipUnless(HAS_PYBOY and HAS_RGBDS and os.getenv("BADBOY_SAMEBOY"),
                         "Set BADBOY_SAMEBOY to a SameBoy libretro core")
    def test_mute_pause_and_two_restarts(self):
        library = Path(os.environ["BADBOY_SAMEBOY"])
        with TemporaryDirectory() as td:
            for raster, width, wide, models in (
                (False, 3, False, ("dmg", "cgb", "agb")),
                (False, 2, False, ("agb",)),
                (True, 3, True, ("dmg", "cgb", "agb")),
            ):
                rom = fixture(Path(td), raster, width, 90, wide=wide)
                frames, durations = reference(rom)
                for model in models:
                    target = expected(frames, durations, model != "dmg")
                    with self.subTest(model=model, raster=raster, width=width):
                        with SameBoy(library, model, audio=True) as core:
                            core.load(rom)
                            self.check_controls(core, target)

    def check_controls(self, core, target):
        # The first picture is unique. Do not assume a particular boot ROM.
        first = bytes(target[0])
        for _ in range(300):
            if hashlib.sha256(core.tick() or b"").digest() == first:
                break
        else:
            self.fail("No first frame")
        a, start, select = 256, 8, 4
        screens = [first]
        level = [0.]
        for tick in range(1, 110 + len(target) * 2):
            keys = 0
            if 7 <= tick <= 11 or 20 <= tick <= 24:
                keys = a
            if 34 <= tick <= 37 or 49 <= tick <= 52 or tick == 90 + len(target):
                keys = start
            if 70 <= tick <= 74:
                keys = select
            screens.append(hashlib.sha256(core.tick(keys) or b"").digest())
            level.append(float(np.frombuffer(core.samples, dtype=np.int16).std())
                         if core.samples else 0.)

        # Master-volume writes must be quiet on the digital AGB mixer as
        # well as on the analog models. Allow the high-pass filter to settle.
        self.assertGreater(min(level[2:6]), 100)
        self.assertLess(max(level[14:19]), 5)
        self.assertGreater(min(level[27:32]), 100)
        self.assertLess(max(level[41:47]), 5)
        self.assertGreater(min(level[60:68]), 100)

        actual = np.asarray(screens, dtype="V32")
        # Joypad edges can land on either side of VBlank. Pause should
        # duplicate a single picture, without dropping a neighboring one.
        hold = next(i for i in range(32, 39) if actual[i] != target[i])
        self.assertTrue(np.all(actual[hold:hold + 16] == target[hold - 1]))
        np.testing.assert_array_equal(np.r_[actual[:hold], actual[hold + 16:70]], target[:54])
        # Select during playback, then Start after the last picture. Each
        # replay must include every refresh in the same order as cold boot.
        for start_at in (70, 90 + len(target)):
            first_at = screens.index(first, start_at, start_at + 12)
            np.testing.assert_array_equal(actual[first_at:first_at + len(target)], target)

    @unittest.skipUnless(HAS_PYBOY and HAS_RGBDS and os.getenv("BADBOY_SAMEBOY"),
                         "Set BADBOY_SAMEBOY to a SameBoy libretro core")
    def test_held_direction_jumps_once_and_rebuilds_both_sides(self):
        library = Path(os.environ["BADBOY_SAMEBOY"])
        left, right = 64, 128
        with TemporaryDirectory() as td:
            for raster, width, wide, models in ((False, 1, False, ("dmg",)),
                                                (False, 2, False, ("agb",)),
                                                (False, 3, True, ("dmg", "cgb", "agb")),
                                                (True, 3, False, ("dmg", "cgb", "agb"))):
                # Both odd and even entry points. A direct replay cannot
                # rely on a matching map or either of the old VRAM buffers.
                rom = fixture(Path(td), raster, width, 184, wide=wide, chapters=(39, 80, 133))
                frames, durations = reference(rom)
                for model in models:
                    target = expected(frames, durations, model != "dmg")
                    case = self.subTest(model=model, width=width, raster=raster)
                    with case, SameBoy(library, model, audio=True) as core:
                        core.load(rom)
                        for _ in range(300):
                            if hashlib.sha256(core.tick() or b"").digest() == bytes(target[0]):
                                break
                        else:
                            self.fail("No first frame")
                        for tick in range(8):
                            core.tick(256 if tick < 4 else 0)  # mute before seeking
                        for direction, frame in ((right, 39), (right, 80), (left, 39),
                                                 (left, 0), (right, 39), (right, 80),
                                                 (right, 133), (right, 0)):
                            screens = []
                            for t in range(30):
                                screen = core.tick(direction if t < 10 else 0)
                                screens.append(hashlib.sha256(screen).digest())
                                if t >= 12 and core.samples:
                                    self.assertLess(np.frombuffer(core.samples, np.int16).std(), 5)
                            tick = int(durations[:frame].sum())
                            offset, matches = align(screens, target[tick:tick + 20])
                            self.assertEqual(matches, 1)
                            self.assertGreater(offset, 0)
                        if width > 1:
                            for tick in range(8):
                                core.tick(256 if tick < 4 else 0)
                            self.assertGreater(np.frombuffer(core.samples, np.int16).std(), 100)


if __name__ == "__main__":
    unittest.main()
