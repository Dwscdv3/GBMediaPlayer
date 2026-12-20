"""Cartridge and emulator integration tests. No external video is required."""

from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build as cli
import drop
import verify
from badboy import rom
from badboy.codec import BANK, Encoder, Op, REFRESH, pack_tiles, plan
from badboy.raster import RasterEncoder
from badboy.similarity import merge
from test_media import write_clip

HAS_RGBDS = all(shutil.which(t) for t in ("rgbasm", "rgblink", "rgbfix"))
HAS_PYBOY = importlib.util.find_spec("pyboy") is not None


class ArgumentTests(unittest.TestCase):
    def test_no_arguments_reproduce_the_default_movie(self):
        preset = cli.arguments([])
        self.assertIsNone(preset.video)
        self.assertTrue(preset.strict)
        self.assertEqual((preset.reserve_lines, preset.seek_seconds), (20, 10))
        for args in (["other.mp4"], ["--photo", "--fit"], ["--legacy"]):
            custom = cli.arguments(args)
            self.assertFalse(custom.strict)
            self.assertEqual(custom.reserve_lines, 0)
            self.assertIsNone(custom.seek_seconds)

    def test_bad_rationals_and_legacy_combinations(self):
        for args in (["--fps", "1/0"], ["--start", "-1"], ["--duration", "0"],
                     ["--crop", "unknown"], ["--crop", "160:120:0:-1"],
                     ["--seek-seconds", "-1"], ["--seek-seconds", "0"],
                     ["--legacy", "source.mkv"], ["--legacy", "--photo"],
                     ["--legacy", "--audio-mode", "high"]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.arguments(args)
        self.assertTrue(cli.arguments(["--legacy", "-o", "sample.gb"]).legacy)
        self.assertEqual(cli.arguments(["--fps", "30000/1001"]).fps, Fraction(30000, 1001))


def fixture(folder, raster, width, count=48, *, wide=False, chapters=(), fps=None):
    rng = np.random.default_rng(4111)
    data = rng.integers(0, 4, size=(count, 120, 160), dtype=np.uint8)
    if fps is None:
        fps = REFRESH / 2 if raster else REFRESH
    if not raster:
        # Include flat areas and a largely stationary map with some gaps.
        data[:, 40:104] = 3
        data[:, 104:] = 0
        data[2::4, :16] = data[:-2:4, :16]
    movie = plan(pack_tiles(data), fps)
    if not raster:
        movie, _ = merge(movie, strict=True)
    movie.chapters = chapters
    encoder = (RasterEncoder if raster else Encoder)(movie)
    lines = movie.total_lines + 1
    base, extra = rng.integers(0, 256, (2, lines), dtype=np.uint8)
    gains = rng.integers(0, 8, lines, dtype=np.uint8)
    wide_tables = b""
    if wide:
        # Identity playback. Read both nibbles in the same order as
        # the normal midpoint mode, using the wide ROM's wire layout.
        wide_tables = bytes(range(256)) + bytes(((j & 15) << 4) | 15 for j in range(256))
        extra = (extra << 4) | (extra >> 4)
    audio = None if width == 1 else (base.tobytes(), gains.tobytes(), extra.tobytes())[:width]
    stream = encoder.encode(audio)
    output = folder / f"test-{int(raster)}-{width}-{int(wide)}.gb"
    report = {
        "audio": width > 1, "frames": len(data), "fps": str(fps),
        "lcd_refreshes": int(movie.ticks[-1]), "raster": raster, "border": movie.border,
        "tiles_sha256": hashlib.sha256(movie.tiles[movie.frames].tobytes()).hexdigest(),
    }
    rom.build(output, report, encoder, stream, wide_tables=wide_tables)
    return output


@unittest.skipUnless(HAS_RGBDS, "Install RGBDS to run cartridge tests")
class CartridgeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_cli_round_trip_and_checksums(self):
        video = self.root / "sample.mkv"
        write_clip(video, range(0, 1000, 100), audio=True)
        for args, hi, audio in (([], True, True), (["--audio-mode", "standard"], False, True),
                                (["--audio-mode", "wide"], True, True),
                                (["--no-audio"], False, False)):
            output = self.root / f"{hi} {audio}.gb"
            with redirect_stdout(io.StringIO()):
                result = cli.main([str(video), "--strict", *args, "-o", str(output)])
            self.assertEqual(result, 0)
            info = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(info["high_rate"], hi)
            self.assertEqual(info["audio"], audio)
            if "wide" in args:
                self.assertEqual(info["audio_mode"], "wide")
                self.assertIn("WideWave", output.with_suffix(".sym").read_text())
            self.assertEqual(info["frames"], 10)
            self.assertEqual(info["merged_frames"], 0)
            data = bytearray(output.read_bytes())
            rom.check_header(data)
            self.assertEqual(data[0x143], 0x80)
            self.assertEqual(info["sha256"], hashlib.sha256(data).hexdigest())
            self.assertTrue(output.with_suffix(".sym").exists())
            data[-1] ^= 1
            with self.assertRaisesRegex(ValueError, "Global checksum"):
                rom.check_header(data)
            data[0x134] ^= 1
            with self.assertRaisesRegex(ValueError, "Header checksum"):
                rom.check_header(data)

    @unittest.skipUnless(HAS_PYBOY, "Install PyBoy to check full-screen playback")
    def test_full_screen_edges_and_raster_fit(self):
        # Distinct moving rows and columns make a clipped edge or a scroll
        # offset visible even if the manifest and the player agree by mistake.
        y, x = np.indices((144, 160))
        frames = np.array([((x // 8 + y // 8 + i) % 4) * 85 for i in range(10)],
                          dtype=np.uint8)
        frames[:, 0, :] = 255
        frames[:, -1, :] = 170
        frames[:, :, 0] = 85
        frames[:, :, -1] = 255
        video = self.root / "full.mkv"
        write_clip(video, range(0, 1000, 100), height=144, picture=frames.__getitem__)
        for mode in ("auto", "tiles", "raster"):
            output = self.root / f"{mode}.gb"
            with self.subTest(mode=mode), redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main([str(video), "--mode", mode, "--strict",
                                           "-o", str(output)]), 0)
                info = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
                self.assertEqual(info["raster"], mode == "raster")
                self.assertEqual((info["width"], info["height"], info["border"]),
                                 (133, 120, 12) if mode == "raster" else (160, 144, 0))
                if mode == "raster":
                    verify.verify(output)
                else:
                    captured = np.empty_like(frames)
                    verify.verify(output, cgb=mode == "tiles", capture=captured)
                    np.testing.assert_array_equal(captured, frames)

    def test_drop_uses_a_fresh_directory_and_preserves_input(self):
        video = self.root / "乐曲 & 画面.v1.mkv"
        write_clip(video, range(0, 1000, 100), audio=True, width=192,
                   picture=lambda i: np.pad(np.full((120, 160), 80+i, np.uint8),
                                            ((0, 0), (16, 16))))
        original = video.read_bytes()
        folder = self.root / "converted"
        saved = folder / video.stem / (video.stem + ".gb")
        saved.parent.mkdir(parents=True)
        saved.write_bytes(b"Keep this copy")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(drop.convert(video, folder), 0)
        new = folder / (video.stem + "-2") / saved.name
        rom.check_header(new.read_bytes())
        info = json.loads(new.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertTrue(info["photo"] and info["auto_crop"])
        self.assertEqual(info["crop"], [160, 120, 16, 0])
        self.assertTrue(new.with_suffix(".sym").is_file())
        self.assertEqual(saved.read_bytes(), b"Keep this copy")
        self.assertEqual(video.read_bytes(), original)

    def test_drop_cleanup_after_bad_input(self):
        folder = self.root / "converted"
        video = self.root / "broken.mkv"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(drop.convert(video, folder), 1)
            video.write_bytes(b"not a valid movie")
            self.assertEqual(drop.convert(video, folder), 1)
        self.assertFalse((folder / video.stem).exists())

    def test_explicit_rate_above_the_display_limit_is_reported(self):
        video = self.root / "rate.mkv"
        write_clip(video, range(0, 500, 100))
        output = self.root / "rate.gb"
        for mode, fps, expected in (("raster", "30", REFRESH / 2), ("tiles", "60", REFRESH)):
            err = io.StringIO()
            with self.subTest(mode=mode), redirect_stderr(err), redirect_stdout(io.StringIO()):
                result = cli.main([str(video), "--mode", mode, "--fps", fps, "-o", str(output)])
                self.assertEqual(result, 0, err.getvalue())
                info = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
                self.assertEqual(info["requested_fps"], fps)
                self.assertEqual(Fraction(info["fps"]), expected)
                self.assertIn(f"requested {fps} fps", err.getvalue())

    def test_auto_crop_records_the_actual_rectangle(self):
        video = self.root / "borders.mkv"
        gray = np.zeros((120, 192), np.uint8)
        gray[:, 16:-16] = np.arange(160, dtype=np.uint8)
        gray[:, 16] = 50
        write_clip(video, range(0, 1000, 100), width=192, picture=lambda i: gray)
        outputs = []
        for crop in ("auto", "160:120:16:0"):
            out = self.root / f"picture-{len(outputs)}.gb"
            with redirect_stdout(io.StringIO()):
                result = cli.main([str(video), "--crop", crop, "-o", str(out)])
            self.assertEqual(result, 0)
            info = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(info["crop"], [160, 120, 16, 0])
            self.assertEqual(bool(info.get("auto_crop")), crop == "auto")
            outputs.append(out.read_bytes())
        self.assertEqual(*outputs)

    @unittest.skipUnless(HAS_PYBOY, "Install PyBoy for the cadence playback test")
    def test_optional_motion_cadence_round_trip(self):
        video = self.root / "cadence.mkv"
        write_clip(video, range(0, 8700, 100))
        for mode, rate in (("tiles", "30"), ("raster", "25")):
            output = self.root / f"{mode}.gb"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main([str(video), "--no-audio", "--mode", mode,
                                           "--cadence", "motion", "--fps", rate, "--strict",
                                           "--seek-seconds", "2", "-o", str(output)]), 0)
            info = verify.verify(output)
            self.assertEqual(info["cadence"], "motion")
            self.assertTrue(info["cadence_ranges"])

    def test_chapter_offsets_match_the_binary_stream(self):
        video = self.root / "points.mkv"
        write_clip(video, range(0, 2800, 100))
        output = self.root / "points.gb"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main([str(video), "--no-audio", "--seek-seconds", "1",
                                       "-o", str(output)]), 0)
        info = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
        marks = info["chapters"]
        self.assertEqual([m["frame"] for m in marks], [10, 20])
        self.assertGreaterEqual(info["min_spare_lines"], 1)
        data = output.read_bytes()
        index = next(line.split()[0] for line in output.with_suffix(".sym").read_text().splitlines()
                     if line.endswith(" Chapters"))
        offset = int(index.split(":")[1], 16)
        for mark in marks:
            bank, address = mark["bank"], mark["address"]
            self.assertEqual(data[offset:offset + 4],
                             bank.to_bytes(2, "big") + address.to_bytes(2, "big"))
            self.assertEqual(data[(bank - 1) * BANK + address] >> 3, Op.SHOW_B)
            offset += 4
        self.assertEqual(data[offset], 255)

    def test_bad_input_preserves_existing_files(self):
        movie = self.root / "movie.gb"
        movie.write_bytes(b"precious")
        with redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main([str(movie), "-o", str(movie)]), 1)
            self.assertEqual(cli.main([str(self.root / "absent.mp4"), "-o", str(movie)]), 1)
        self.assertEqual(movie.read_bytes(), b"precious")
        self.assertFalse(movie.with_suffix(".json").exists())

    def test_legacy_resources_still_link(self):
        for path in ("hardware.inc", "header.inc", "tools/GameBoyImageConverter/legacy.asm"):
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(rom.ROOT / path, self.root / path)
        (self.root / "resources.bin").write_bytes(bytes(BANK))
        (self.root / "resources.inc").write_text(
            'SECTION "data", ROMX[$4000], BANK[1]\n INCBIN "resources.bin"\n', encoding="ascii")
        output = self.root / "legacy.gb"
        with patch.object(rom, "ROOT", self.root):
            rom.build(output, {"audio": False, "legacy": True})
        rom.check_header(output.read_bytes())

    @unittest.skipUnless(HAS_PYBOY, "Install PyBoy to exercise the SM83 player")
    def test_silent_standard_and_enhanced_players(self):
        for raster in (False, True):
            for width in (1, 2, 3):
                path = fixture(self.root, raster, width)
                for color in (False, True):
                    with self.subTest(raster=raster, width=width, cgb=color):
                        info = verify.verify(path, color)
                        self.assertEqual(info["frames"], 48)

    @unittest.skipUnless(HAS_PYBOY, "Install PyBoy to exercise joypad controls")
    def test_controls_and_replay(self):
        from pyboy import PyBoy
        for raster, cgb, wide in ((False, False, False), (False, True, False),
                                  (True, True, False), (True, True, True)):
            path = fixture(self.root, raster, 3, 120, wide=wide)
            p = PyBoy(str(path), symbols=str(path.with_suffix(".sym")), window="null",
                      cgb=cgb, sound_volume=0, sound_emulated=True, log_level="ERROR")
            try:
                p.set_emulation_speed(0)
                bank = p.symbol_lookup("hBank")[1]
                route = p.symbol_lookup("hRoute")[1]
                if cgb:
                    p.button_press("b")
                for _ in range(300):
                    p.tick()
                    if p.memory[bank] == 1 and p.memory[0xff40] == 0x91 and p.memory[route]:
                        break
                else:
                    self.fail("Did not present a frame")
                if cgb:
                    p.button_release("b")
                    self.assertEqual(p.memory[route], 0x33)
                p.tick(4)
                p.button("a", 4)
                p.tick(7)
                self.assertEqual(p.memory[0xff25], 0)
                p.button("a", 4)
                p.tick(7)
                self.assertEqual(p.memory[0xff25], p.memory[route])
                p.button("start", 4)
                p.tick(10)
                self.assertEqual(p.memory[0xff25], 0)
                picture = p.screen.ndarray.copy()
                p.tick(11)
                np.testing.assert_array_equal(picture, p.screen.ndarray)
                p.button("start", 4)
                p.tick(15)
                self.assertEqual(p.memory[0xff25], p.memory[route])
                self.assertFalse(np.array_equal(picture, p.screen.ndarray))

                def restart(key):
                    self.assertGreater(p.memory[bank], 1)
                    p.button(key, 4)
                    # A 300-tile raster stream can advance to bank 2
                    # within this window. Observe the transition itself.
                    banks = []
                    for _ in range(9):
                        p.tick()
                        banks.append(p.memory[bank])
                    self.assertIn(1, banks)
                    self.assertEqual(p.memory[0xff25], p.memory[route])

                restart("select")
                p.tick(260)
                self.assertEqual(p.memory[0xff26] & 0x80, 0)
                restart("start")
            finally:
                p.stop(save=False)


if __name__ == "__main__":
    unittest.main()
