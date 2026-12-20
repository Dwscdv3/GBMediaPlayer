"""Measure a built GBMediaPlayer ROM against its input movie and four-shade target.

PyBoy renders every refresh before any metric is computed. All measurements
use one copy per source picture, exclude borders and normalize the four shades
to 0, 85, 170, 255. Add --vmaf 1 --vmaf 9 to test two display sizes with
an FFmpeg build that includes libvmaf and its standard and NEG v0.6.1 models.
"""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from badboy.cadence import activity
from badboy.codec import REFRESH, manifest_timing, unpack_tiles
from badboy.gradients import gradients
from badboy.media import _BAYER, convert, read_clip
from badboy.photo import photograph
from badboy.quality import sample_hold, spatial, temporal, tone_changes, vmaf, vmaf_v1_probe
from verify import verify


def render(packed: np.ndarray) -> np.ndarray:
    """Expand planar tiles to 0..255 luma with bounded working memory."""
    n, cells = packed.shape
    data = np.empty((n, cells // 20 * 8, 160), np.uint8)
    for i in range(0, n, 64):
        block = packed[i:i + 64]
        tiles = unpack_tiles(block).reshape(len(block), -1, 20, 8, 8)
        shades = tiles.transpose(0, 1, 3, 2, 4).reshape(len(block), -1, 160)
        data[i:i + len(block)] = (3 - shades) * 85
    return data


def references(path: Path, info):
    """Repeat the exact sampling, crop and display geometry of the build."""
    fps = Fraction(info["fps"])
    start = Fraction(str(info.get("start_time", info["start_seconds"])))
    duration = Fraction(str(info.get("source_duration", info["source_seconds"])))
    clip = read_clip(path, fps, start, duration, False, 120 if info["raster"] else 144,
                     crop=info.get("crop"))
    src = clip.luma
    if ((clip.width, clip.height) != (info["width"], info["height"])
            or len(src) != info["frames"]):
        raise ValueError("Source and cartridge geometry or frame counts differ")
    digest = hashlib.sha256(src).hexdigest()
    if digest != info.get("source_luma_sha256", digest):
        raise ValueError("Reference luma differs from the build. Check the file and decoder.")
    pad = (144 - 2 * info["border"] - src.shape[1]) // 2
    if pad:
        src = np.pad(src, ((0, 0), (pad, pad), (0, 0)))
    quantize = photograph if info.get("photo") else gradients if info.get("gradients") else convert
    tiles = quantize(src, info["dither"])
    if ("reference_tiles_sha256" in info
            and hashlib.sha256(tiles).hexdigest() != info["reference_tiles_sha256"]):
        raise ValueError("Four-shade target differs from the build. Check the quantizer version.")
    ideal = render(tiles)
    return src, ideal, digest


def view(info):
    """Remove the internal padding of the outer tile rows and columns."""
    top = (144 - 2 * info["border"] - info["height"]) // 2
    left = (160 - info["width"]) // 2
    return np.s_[:, top:top + info["height"], left:left + info["width"]]


def flicker_probe(picture: np.ndarray, scales, ffmpeg, threads, v1=None):
    """Same reference, same two halftones, same histogram, different order."""
    h, w = picture.shape
    phase = np.tile((_BAYER - 7.5) / 16, ((h + 3) // 4, (w + 3) // 4))[:h, :w]
    pair = np.rint(picture / 85 + np.stack([phase, -phase])).clip(0, 3).astype(np.uint8) * 85
    source = np.repeat(picture[None], 50, axis=0)
    result = {}
    for name, order in (("one_change", [0] * 25 + [1] * 25),
                        ("every_frame", [0, 1] * 25)):
        out = pair[order]
        result[name] = {
            **spatial(source, out), **temporal(source, out),
            "tone_changes_blur_1px": tone_changes(source, out),
            "vmaf": [vmaf(source, out, fps=25, scale=s, ffmpeg=ffmpeg, threads=threads)
                     for s in scales],
        }
        if v1 is not None:
            result[name]["vmaf_v1"] = vmaf_v1_probe(picture, pair, order, v1, threads)
    return result


def cadence_stats(info, pictures):
    """Measure the full, verified presentation timeline separately from image quality."""
    ticks = manifest_timing(info)
    period = REFRESH / Fraction(info["fps"])
    ms = 1000 / float(REFRESH)
    drift = np.abs(ticks[:-1] - np.arange(len(pictures)) * float(period)) * ms
    holds, counts = np.unique(np.diff(ticks), return_counts=True)
    result = {
        "mode": info.get("cadence", "nearest"),
        "pictures_by_refresh_count": {str(k): int(v) for k, v in zip(holds, counts)},
        "mean_abs_start_error_ms": round(float(drift.mean()), 6),
        "max_abs_start_error_ms": round(float(drift.max()), 6),
    }
    # Include boundary pictures, using the only available neighbor there.
    unusual = np.diff(ticks) != round(period)
    if unusual.any():
        mean, rms = activity(pictures)[unusual].T
        result.update(exceptional_holds=int(len(mean)),
                      mean_abs_luma_change=round(float(mean.mean()), 6),
                      mean_rms_luma_change=round(float(rms.mean()), 6),
                      p95_rms_luma_change=round(float(np.percentile(rms, 95)), 6))
    return result


def write_frame_csv(path, info, first, end, series):
    """Keep the full movie's frame numbers, including on a range export."""
    ticks = manifest_timing(info)[first:end + 1]
    ids = np.arange(first, end)
    source = ids / float(Fraction(info["fps"]))
    playback = ticks[:-1] / float(REFRESH)
    columns = {
        "frame": ids,
        "source_s": (source + info["start_seconds"]).round(6),
        "playback_s": playback.round(6),
        "refreshes": np.diff(ticks),
        "start_error_ms": ((playback - source) * 1000).round(6),
    }
    for group, metrics in series.items():
        for name, values in metrics.items():
            if len(values) != len(ids):
                raise ValueError(f"Incomplete frame series for {group} {name}")
            columns[f"{group}_{name}"] = values
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))


def evaluate(source, rom, *, cgb=False, scales=(), ffmpeg="ffmpeg", threads=0,
             probe_frame=None, probe_v1=None, frames=None, csv_path=None):
    info = json.loads(rom.with_suffix(".json").read_text(encoding="utf-8"))
    if info.get("legacy"):
        raise ValueError("Only builds with a reference timeline can be measured")
    if probe_frame is not None and not 0 <= probe_frame < info["frames"]:
        raise ValueError("Probe frame is outside the movie")
    first, end = frames if frames is not None else (0, info["frames"])
    if not 0 <= first < end <= info["frames"]:
        raise ValueError("Expected 0 <= first frame < end frame <= movie length")
    print(f"Comparing {info['frames']:,} pictures from {rom.name} ...", file=sys.stderr)
    src, target, digest = references(source, info)
    displayed = np.empty_like(src)
    verify(rom, cgb, capture=displayed)
    area = view(info)
    # Quantize and verify the entire movie before selecting a region.
    # Starting a new encode here would reset both the filter history and
    # the two VRAM dictionaries. The end is exclusive as in a Python slice.
    raw, four, decoded = (a[area][first:end] for a in (src, target, displayed))
    print("All refreshes matched. Measuring spatial and temporal error ...", file=sys.stderr)
    ticks = manifest_timing(info)
    period = REFRESH / Fraction(info["fps"])
    series = {}

    def collect(group):
        if csv_path is None:
            return None
        series[group] = {}
        return series[group]

    result = {
        "cartridge": rom.name, "sha256": info["sha256"], "source_luma_sha256": digest,
        "emulated_model": "CGB" if cgb else "DMG", "frames": info["frames"],
        "refreshes": info["lcd_refreshes"], "fps": info["fps"],
        "cadence": cadence_stats(info, src[area]),
        "size": [info["width"], info["height"]],
        "against_source": spatial(raw, decoded, per_frame=collect("source")),
        "against_source_blur_1px": spatial(raw, decoded, sigma=1, per_frame=collect("blur")),
        "against_four_shades": spatial(four, decoded, per_frame=collect("target")),
        "sample_hold": {
            "against_source": sample_hold(src[area], displayed[area], ticks, period,
                                          first=first, end=end),
            "against_four_shades": sample_hold(target[area], displayed[area], ticks, period,
                                               first=first, end=end),
        },
        "temporal": temporal(raw, decoded, per_frame=collect("temporal")),
        "tone_changes_blur_1px": tone_changes(raw, decoded),
    }
    if frames is not None:
        result["scored_range"] = {
            "first": first, "end": end, "frames": end - first,
            "luma_sha256": hashlib.sha256(np.ascontiguousarray(raw)).hexdigest(),
            "four_shades_sha256": hashlib.sha256(np.ascontiguousarray(four)).hexdigest(),
        }
        for key in ("against_source", "against_source_blur_1px", "against_four_shades"):
            result[key]["worst_ssim_frame"] += first
    if scales:
        result["vmaf"] = []
        for scale in scales:
            print(f"Measuring VMAF and NEG at {scale}x ...", file=sys.stderr)
            result["vmaf"].append(vmaf(raw, decoded, fps=Fraction(info["fps"]),
                                       scale=scale, ffmpeg=ffmpeg, threads=threads,
                                       per_frame=collect(f"vmaf_{scale}x")))
    if probe_frame is not None:
        result["flicker_probe_frame"] = probe_frame
        result["flicker_probe"] = flicker_probe(src[area][probe_frame], scales, ffmpeg,
                                                threads, probe_v1)
    if csv_path is not None:
        write_frame_csv(csv_path, info, first, end, series)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("rom", type=Path)
    parser.add_argument("--cgb", action="store_true", help="verify in Color mode")
    parser.add_argument("--frames", type=int, nargs=2, metavar=("FIRST", "END"),
                        help="score only [FIRST, END) after verifying every refresh (zero-based)")
    parser.add_argument("--vmaf", action="append", type=int, default=[], metavar="SCALE",
                        help="VMAF at an integer scale, e.g. 1 or 9 (repeatable)")
    parser.add_argument("--ffmpeg", default=os.environ.get("BADBOY_FFMPEG", "ffmpeg"),
                        help="FFmpeg with libvmaf (default BADBOY_FFMPEG or ffmpeg)")
    parser.add_argument("--threads", type=int, default=0,
                        help="libvmaf worker count (default 0 for compatibility with older versions)")
    parser.add_argument("--probe-frame", type=int,
                        help="compare two flicker patterns on this frame (zero-based)")
    parser.add_argument("--probe-v1", metavar="VMAF",
                        help="also test the probe via Netflix's standalone VMAF 3.2+ CLI at 1080p")
    parser.add_argument("-o", "--output", type=Path, help="optional JSON report")
    parser.add_argument("--csv", type=Path, help="optional per-frame scores and timestamps")
    args = parser.parse_args(argv)
    reserved = [args.source, args.rom, args.rom.with_suffix(".json"), args.rom.with_suffix(".sym")]
    for path, suffix in ((args.output, ".json"), (args.csv, ".csv")):
        if path and (path.suffix.lower() != suffix or path.resolve() in {p.resolve() for p in reserved}):
            parser.error(f"Choose a separate {suffix} report path")
    if any(not 1 <= v <= 16 for v in args.vmaf) or not 0 <= args.threads <= 64:
        parser.error("Use a VMAF scale of 1..16 and 0..64 threads")
    if args.probe_v1 and args.probe_frame is None:
        parser.error("--probe-v1 requires --probe-frame")
    try:
        result = evaluate(args.source, args.rom, cgb=args.cgb, scales=args.vmaf,
                          ffmpeg=args.ffmpeg, threads=args.threads, probe_frame=args.probe_frame,
                          probe_v1=args.probe_v1, frames=args.frames, csv_path=args.csv)
        text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        print(f"GBMediaPlayer: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
