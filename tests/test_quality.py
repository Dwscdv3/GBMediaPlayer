"""Quality metrics must distinguish displayed pixels, tonal error and flicker."""

from contextlib import redirect_stderr, redirect_stdout
import csv
from fractions import Fraction
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build
import measure_video
from badboy.codec import pack_tiles
from badboy.quality import sample_hold, spatial, temporal, tone_changes, vmaf
from test_media import write_clip
from test_player import HAS_PYBOY, HAS_RGBDS


class QualityTests(unittest.TestCase):
    def test_frame_scores_match_movie_and_assign_flashes_to_the_middle(self):
        raw = np.full((132, 12, 16), 85, np.uint8)
        display = raw.copy()
        display[[64, 65, 129], 0, 0] = 0
        display[64, 0, 1] = 255
        detail = {}
        stats = spatial(raw, display, per_frame=detail)
        self.assertEqual(stats["changed_pixels"], sum(detail["changed_pixels"]))
        self.assertEqual(detail["psnr_db"][0], "inf")
        self.assertAlmostEqual(stats["ssim"], detail["ssim"].mean(), places=6)
        detail = {}
        motion = temporal(raw, display, per_frame=detail)
        self.assertIsNone(detail["stable_flips"][0])
        self.assertIsNone(detail["stable_aba"][-1])
        self.assertEqual([i for i, value in enumerate(detail["stable_aba"]) if value], [64, 129])
        self.assertEqual(sum(filter(None, detail["stable_triples"])), motion["stable_triples"])
        self.assertEqual(sum(filter(None, detail["stable_pixels"])), motion["stable_pixels"])
        one = {}
        temporal(raw[:1], display[:1], per_frame=one)
        self.assertTrue(all(v == [None] for v in one.values()))

    def test_sample_hold_charges_early_and_late_transitions(self):
        # Picture boundaries 1.5 and 3.0 move to 2 and 3. Only half a
        # refresh sees the wrong level, for one tenth of a five-tick movie.
        target = np.array([0, 255, 255], np.uint8)[:, None, None]
        period = Fraction(3, 2)
        for tick in (1, 2):
            timing = [0, tick, 3, 5]
            score = sample_hold(target, target, timing, period)
            self.assertEqual(score["psnr_db"], 10)
            self.assertEqual(score["different_pixel_time_pct"], 10)
            self.assertEqual(score["different_picture_time_pct"], 10)
        partial = sample_hold(target, target, [0, 1, 3, 5], period, first=1, end=2)
        self.assertEqual(partial["different_pixel_time_pct"], 25)
        for ticks in ([1, 2, 3, 5], [0, 2, 2, 5], [0, 2, 3]):
            with self.assertRaises(ValueError):
                sample_hold(target, target, ticks, period)

    def test_sample_hold_matches_explicit_integer_time_grid(self):
        rng = np.random.default_rng(838)
        ref = rng.integers(0, 256, (17, 6, 9), dtype=np.uint8)
        decoded = ref.copy()
        decoded[3:8, :, 3] = 50
        period = Fraction(19, 7)
        ticks = np.rint(np.arange(18) * float(period)).astype(int)
        score = sample_hold(ref, decoded, ticks, period)
        actual = np.repeat(decoded, np.diff(ticks) * 7, axis=0)
        ideal = np.repeat(ref, 19, axis=0)[:len(actual)]
        err = ideal.astype(float) - actual
        self.assertAlmostEqual(score["rmse"], np.sqrt(np.mean(err**2)), places=5)
        self.assertAlmostEqual(score["different_pixel_time_pct"], 100 * np.mean(err != 0), places=5)
        still = np.zeros_like(ref)
        same = sample_hold(still, still, ticks, period)
        self.assertEqual(same["psnr_db"], "inf")
        self.assertGreater(same["different_picture_time_pct"], 0)
        self.assertEqual(same["different_pixel_time_pct"], 0)

    def test_cadence_score_uses_transitions_on_both_sides(self):
        frames = np.zeros((120, 8, 16), np.uint8)
        frames[55] = 100
        info = dict(frames=len(frames), fps="30", lcd_refreshes=239)
        score = measure_video.cadence_stats(info, frames)
        self.assertEqual(score["pictures_by_refresh_count"], {"1": 1, "2": 119})
        self.assertEqual(score["mean_abs_luma_change"], 100)
        self.assertLess(score["max_abs_start_error_ms"], 8.38)
        info.update(cadence="motion", cadence_ranges=[[56, 60, 1]])
        moved = measure_video.cadence_stats(info, frames)
        self.assertEqual(moved["mean_rms_luma_change"], 0)
        self.assertEqual(moved["pictures_by_refresh_count"], score["pictures_by_refresh_count"])
        self.assertGreater(moved["max_abs_start_error_ms"], score["max_abs_start_error_ms"])
        info = dict(frames=1, fps="10", lcd_refreshes=1)
        self.assertEqual(measure_video.cadence_stats(info, frames[:1])["mean_abs_luma_change"], 0)

    def test_planar_reference_and_border(self):
        shades = np.random.default_rng(324).integers(0, 4, (68, 96, 160), dtype=np.uint8)
        pixels = measure_video.render(pack_tiles(shades))
        np.testing.assert_array_equal(pixels, (3 - shades) * 85)
        area = measure_video.view({"width": 159, "height": 89, "border": 24})
        np.testing.assert_array_equal(pixels[area], pixels[:, 3:92, :159])

    def test_exact_and_pooled_psnr(self):
        a = np.zeros((3, 20, 40), np.uint8)
        exact = spatial(a, a)
        self.assertEqual((exact["psnr_db"], exact["ssim"]), ("inf", 1))
        b = a.copy()
        b[0] = 255
        result = spatial(a, b)
        self.assertAlmostEqual(result["psnr_db"], 10 * np.log10(3), places=5)
        self.assertEqual(result["changed_pixels"], 800)
        self.assertAlmostEqual(result["ssim"], (2 + .0001 / 1.0001) / 3, places=6)
        self.assertEqual(result["worst_ssim_frame"], 0)
        json.dumps(result, allow_nan=False)
        with self.assertRaises(ValueError):
            spatial(a, b[:, 1:])
        with self.assertRaises(ValueError):
            spatial(a, b, sigma=-1)

    def test_blur_reveals_tone_under_checkerboard(self):
        y, x = np.mgrid[0:48, 0:64]
        base = np.full((1, 48, 64), 128, np.uint8)
        dots = (85 + 85 * ((x + y) & 1)).astype(np.uint8)[None]
        raw = spatial(base, dots)
        smoothed = spatial(base, dots, sigma=1)
        self.assertGreater(smoothed["psnr_db"], raw["psnr_db"] + 15)
        self.assertGreater(smoothed["ssim"], .99)

    def test_temporal_boundaries_and_reversal(self):
        reference = np.zeros((66, 1, 4), np.uint8)
        reference[64:, :, 2:] = 200
        rendered = np.zeros_like(reference)
        rendered[:64, :, 3] = 170
        rendered[64:, :, 0] = 85
        rendered[64:, :, 1] = 255
        result = temporal(reference, rendered)
        self.assertEqual(result["moving_pixels"], 2)
        self.assertEqual(result["stable_pixels"], 258)
        self.assertEqual(result["motion_unchanged_pct"], 50)
        self.assertEqual(result["motion_reversed_pct"], 50)
        self.assertAlmostEqual(result["stable_flip_pct"], 100 * 2 / 258, 5)
        self.assertIsNone(temporal(reference[:1], rendered[:1])["stable_flip_pct"])
        json.dumps(result, allow_nan=False)

    def test_temporal_probe_has_the_same_spatial_scores(self):
        picture = np.full((48, 64), 127, np.uint8)
        result = measure_video.flicker_probe(picture, (), "unused", 1)
        grouped, alternating = result["one_change"], result["every_frame"]
        for key in ("psnr_db", "ssim", "changed_pixels"):
            self.assertEqual(grouped[key], alternating[key])
        self.assertGreater(alternating["stable_flip_pct"], grouped["stable_flip_pct"] * 48)
        self.assertEqual(grouped["stable_aba_pct"], 0)
        self.assertGreater(alternating["stable_aba_pct"], 90)
        self.assertGreater(alternating["tone_changes_blur_1px"]["delta_rmse"],
                           grouped["tone_changes_blur_1px"]["delta_rmse"] * 6)

    def test_tone_change_error_distinguishes_motion_from_a_still_patch(self):
        a = np.zeros((67, 7, 7), np.uint8)
        a[65:] = 85
        b = a.copy()
        b[64] = 85
        # One spurious transition and one missed one, across a batch seam.
        stats = tone_changes(a, b)
        self.assertAlmostEqual(stats["delta_rmse"], 85 * np.sqrt(2 / 66), places=5)
        self.assertAlmostEqual(stats["stable_delta_rmse"], 85 / np.sqrt(65), places=5)
        self.assertEqual(stats["moving_delta_rmse"], 85)
        self.assertEqual(tone_changes(a, a)["delta_rmse"], 0)
        self.assertTrue(all(x is None for x in tone_changes(a[:1], b[:1]).values()))
        # A constant change of brightness is spatial error, with no flicker.
        self.assertEqual(tone_changes(a, a + 8)["delta_rmse"], 0)

    def test_stable_triples_cross_block_boundaries(self):
        a = np.zeros((130, 1, 2), np.uint8)
        b = a.copy()
        b[[64, 128]] = 85
        # The middle of the flash is four codes brighter in one source
        # pixel. Exclude the three triples that contain that sample.
        a[64, 0, 0] = 4
        values = temporal(a, b)
        self.assertEqual(values["stable_triples"], 253)
        self.assertAlmostEqual(values["stable_aba_pct"], 300 / 253, places=5)
        self.assertIsNone(temporal(a[:2], b[:2])["stable_aba_pct"])

    def test_vmaf_rejects_bad_settings_and_missing_binary(self):
        a = np.zeros((2, 40, 40), np.uint8)
        with self.assertRaises(FileNotFoundError):
            vmaf(a, a, fps=25, ffmpeg="missing-badboy-ffmpeg")
        with self.assertRaises(ValueError):
            vmaf(a, a, fps=25, scale=0)

    @unittest.skipUnless(os.environ.get("BADBOY_FFMPEG"), "Set BADBOY_FFMPEG to test libvmaf")
    def test_vmaf_flicker_control(self):
        ramp = np.tile(np.arange(80, dtype=np.uint8) * 3, (60, 1))
        data = measure_video.flicker_probe(ramp, (1,), os.environ["BADBOY_FFMPEG"], 1)
        static = data["one_change"]["vmaf"][0]
        alternating = data["every_frame"]["vmaf"][0]
        self.assertEqual(static["frames"], 50)
        for key in ("mean", "neg_mean"):
            self.assertAlmostEqual(static[key], alternating[key], places=4)
        odd = ramp[None, :-1, :-1].copy()
        detail = {}
        score = vmaf(odd, odd, fps=25, ffmpeg=os.environ["BADBOY_FFMPEG"], threads=1,
                     per_frame=detail)
        self.assertEqual(detail, {"standard": [score["mean"]], "neg": [score["neg_mean"]]})
        self.assertEqual(score["size"], [79, 59])
        self.assertGreater(score["mean"], 90)

    @unittest.skipUnless(os.environ.get("BADBOY_VMAF"), "Set BADBOY_VMAF for Netflix CLI")
    def test_v1_probe(self):
        pic = np.full((120, 160), 85, np.uint8)
        pic[30:50, 40:70] = 125
        result = measure_video.flicker_probe(pic, (), "unused", 2, os.environ["BADBOY_VMAF"])
        for probe in result.values():
            self.assertEqual(probe["vmaf_v1"]["size"], [1440, 1080])
            self.assertEqual(len(probe["vmaf_v1"]["mean"]), 2)

    @unittest.skipUnless(HAS_PYBOY and HAS_RGBDS, "Requires PyBoy and RGBDS")
    def test_quality_cli_compares_emulated_output_and_rejects_wrong_source(self):
        with TemporaryDirectory() as td, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            directory = Path(td)
            film = directory / "source.mkv"
            write_clip(film, range(0, 600, 100), width=160, height=90)
            for mode in ("tiles", "raster"):
                rom = directory / (mode + ".gb")
                report = directory / (mode + "-quality.json")
                args = [str(film), str(rom), "-o", str(report)]
                self.assertEqual(build.main([str(film), "--mode", mode, "--strict",
                                             "--photo", "-o", str(rom)]), 0)
                self.assertEqual(measure_video.main(args), 0)
                data = json.loads(report.read_text(encoding="utf-8"))
                self.assertEqual(data["against_four_shades"]["psnr_db"], "inf")
                self.assertEqual(data["size"], [160, 90])
                table = directory / "scores.csv"
                self.assertEqual(measure_video.main([*args, "--frames", "1", "4",
                                                     "--csv", str(table)]), 0)
                with table.open(newline="", encoding="utf-8") as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual([int(row["frame"]) for row in rows], [1, 2, 3])
                self.assertAlmostEqual(float(rows[0]["source_s"]), .1)
                self.assertEqual(rows[0]["target_psnr_db"], "inf")
                self.assertEqual(rows[0]["temporal_stable_flips"], "")
                self.assertEqual(rows[2]["temporal_stable_aba"], "")
                self.assertTrue(all(int(row["refreshes"]) >= 1 for row in rows))
                with self.assertRaises(SystemExit):
                    measure_video.main([*args, "--csv", str(rom)])
                sample = json.loads(report.read_text(encoding="utf-8"))
                self.assertEqual(sample["refreshes"], data["refreshes"])
                self.assertEqual(sample["scored_range"]["frames"], 3)
                self.assertEqual(sample["against_four_shades"]["worst_ssim_frame"], 1)
                self.assertIn(sample["against_source"]["worst_ssim_frame"], range(1, 4))
                self.assertEqual(measure_video.main([*args, "--frames", "1", "1"]), 1)
                self.assertEqual(measure_video.main([*args, "--frames", "-1", "8"]), 1)
                with self.assertRaises(SystemExit):
                    measure_video.main([*args[:2], "-o", str(rom.with_suffix(".json"))])
            info = json.loads(rom.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(info["reference_tiles_sha256"], info["tiles_sha256"])
            info["reference_tiles_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "Four-shade target"):
                measure_video.references(film, info)
            info["source_luma_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "luma"):
                measure_video.references(film, info)


if __name__ == "__main__":
    unittest.main()
