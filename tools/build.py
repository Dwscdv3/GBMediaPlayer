"""Convert a video straight to an MBC5 Game Boy cartridge."""

from __future__ import annotations

import argparse
import hashlib
from fractions import Fraction
from pathlib import Path
import subprocess
import sys

import numpy as np

from badboy import cadence, hifi
from badboy.audio import RATE, soundtrack
from badboy.codec import (BANK, LINES, MAX_CHAPTERS, MAX_RESERVE, PRELOAD, REFRESH,
                          Encoder, MapOp, Op, TileOp, plan, timing)
from badboy.fit import fit, fit_motion
from badboy.gradients import gradients
from badboy.media import convert, detect_crop, read_clip
from badboy.photo import photograph
from badboy.raster import RasterEncoder, RasterOp
from badboy.rom import MAX_BYTES, ROOT, build, check_tools
from badboy.similarity import Changes, merge, train_dictionary

BAD_APPLE = ("--strict", "--reserve-lines", "20", "--seek-seconds", "10")


def parse_number(text):
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError("Expected a decimal or a fraction such as 30000/1001") from exc


def parse_crop(text):
    if text == "auto":
        return text
    try:
        w, h, x, y = map(int, text.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected auto or width:height:left:top") from exc
    if min(w, h) < 1 or min(x, y) < 0:
        raise argparse.ArgumentTypeError("Use positive crop dimensions and nonnegative offsets")
    return w, h, x, y


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="With no arguments, build images/badapple.mp4 using " + " ".join(BAD_APPLE) + ".")
    parser.add_argument("video", type=Path, nargs="?", help="default: images/badapple.mp4")
    parser.add_argument("-o", "--output", type=Path, help="default: bin/<input stem>.gb")
    parser.add_argument("--start", type=parse_number, default=Fraction(0), help="start in seconds")
    parser.add_argument("--duration", type=parse_number, help="clip length in seconds")
    parser.add_argument("--fps", type=parse_number,
                        help="requested frame rate, e.g. 24 or 30000/1001 "
                             "(up to 59.7275 fps in tiles or 29.8638 fps in raster mode)")
    parser.add_argument("--cadence", choices=("nearest", "motion"), default="nearest",
                        help="favor exact timestamps or put irregular holds near quieter frames")
    parser.add_argument("--crop", type=parse_crop, metavar="auto|W:H:X:Y",
                        help="detect persistent black bars or crop encoded pixels before rotation")
    audio = parser.add_mutually_exclusive_group()
    audio.add_argument("--no-audio", action="store_true", help="omit the PCM track")
    audio.add_argument("--audio-mode", choices=("auto", "standard", "high", "wide"), default="auto",
                       help="auto adds a 36.8 kHz CGB layer if it fits, standard uses 18.4 kHz, "
                            "high requires the midpoint layer, wide preserves extra treble on CGB")
    picture = parser.add_mutually_exclusive_group()
    picture.add_argument("--photo", action="store_true",
                         help="enhance local detail and stabilize gray levels in live footage")
    picture.add_argument("--gradients", action="store_true",
                         help="dither broad gradients while preserving high-contrast contours")
    parser.add_argument("--dither", type=float, metavar="0..1",
                        help="ordered dither strength (default 0, --photo 0.87, --gradients 1)")
    parser.add_argument("--mode", choices=("auto", "tiles", "raster"), default="auto",
                        help="use the compact tile player or a 160x120 full-detail raster stream")
    parser.add_argument("--reserve-lines", type=int, default=0, metavar=f"0..{MAX_RESERVE}",
                        help="leave this many scanlines free of video work in every tile window")
    parser.add_argument("--seek-seconds", type=int, metavar="N",
                        help=f"enable Left/Right jumps at N-second intervals "
                             f"(up to {MAX_CHAPTERS} seek points)")
    parser.add_argument("--merge-rms", type=float, default=0, metavar="0..255",
                        help="also merge near-duplicates within this RMS shade error")
    parser.add_argument("--max-tiles", type=int, metavar="0..191",
                        help="cap the number of private tiles per frame")
    parser.add_argument("--rom-kib", type=int, default=MAX_BYTES // 1024,
                        choices=tuple(32 << n for n in range(9)),
                        help="maximum cartridge size in KiB (default: 8192)")
    parser.add_argument("--fit", action="store_true",
                        help="if oversized, try stronger tile merging to fit the entire clip")
    parser.add_argument("--strict", action="store_true",
                        help="reject any change to the four-shade image")
    parser.add_argument("--legacy", action="store_true",
                        help="build existing resources.bin/.inc from GameBoyImageConverter")
    # An empty invocation reproduces the main cartridge. Passing any
    # arguments leaves the caller in control of frame and size trade-offs.
    if argv is None:
        argv = sys.argv[1:]
    args = parser.parse_args(argv or BAD_APPLE)
    if args.legacy and any(value != parser.get_default(key) for key, value in vars(args).items()
                           if key not in ("legacy", "output")):
        parser.error("--legacy uses existing resources.bin/.inc and accepts only an output path")
    if args.start < 0 or (args.duration is not None and args.duration <= 0):
        parser.error("Use a nonnegative start and a positive duration")
    if args.dither is None:
        args.dither = .87 if args.photo else int(args.gradients)
    if not 0 <= args.dither <= 1:
        parser.error("--dither must be in [0, 1]")
    if args.fps is not None and not 0 < args.fps <= 60:
        parser.error("--fps must be in (0, 60]")
    if not 0 <= args.merge_rms <= 255:
        parser.error("--merge-rms must be in [0, 255]")
    if args.max_tiles is not None and not 0 <= args.max_tiles <= 191:
        parser.error("--max-tiles must be in [0, 191]")
    if not 0 <= args.reserve_lines <= MAX_RESERVE:
        parser.error(f"--reserve-lines must be in [0, {MAX_RESERVE}]")
    if args.mode == "raster" and args.reserve_lines:
        parser.error("--reserve-lines requires tile mode")
    if args.seek_seconds is not None and args.seek_seconds < 1:
        parser.error("--seek-seconds requires a positive integer")
    if args.mode == "raster" and (args.merge_rms or args.max_tiles is not None or args.fit):
        parser.error("Raster mode uses all 300 tiles. Merging options require tile mode.")
    if args.strict and (args.merge_rms or args.fit):
        parser.error("--strict cannot be used with --merge-rms or --fit")
    return args


def min_width(clip, args):
    if clip.mono is None:
        return 1
    return 3 if args.audio_mode in ("high", "wide") else 2


def prepare(source, args, crop):
    quantize = photograph if args.photo else gradients if args.gradients else convert

    def read(raster):
        return read_clip(source, args.fps, args.start, args.duration, not args.no_audio,
                         max_height=120 if raster else 144,
                         max_rate=REFRESH / 2 if raster else REFRESH, crop=crop)

    def marked(movie, rate):
        if args.seek_seconds:
            step = rate * args.seek_seconds
            if step < 1:
                raise ValueError("Seek interval is shorter than one picture")
            points = []
            while (frame := round(step * (len(points) + 1))) < len(movie.frames):
                if len(points) == MAX_CHAPTERS:
                    raise ValueError(f"More than {MAX_CHAPTERS} seek points. Use a larger --seek-seconds.")
                points.append(frame)
            movie.chapters = tuple(points)
        return movie

    def full_detail(clip):
        extra = (120 - clip.luma.shape[1]) // 2
        luma = np.pad(clip.luma, ((0, 0), (extra, extra), (0, 0))) if extra else clip.luma
        movie = plan(quantize(luma, args.dither), clip.rate, clip.source_seconds,
                     motion=luma if args.cadence == "motion" else None)
        return RasterEncoder(marked(movie, clip.rate))

    if args.mode == "raster":
        clip = read(True)
        return clip, full_detail(clip)

    clip = read(False)
    # A chapter-enabled movie polls the D-pad on an idle scanline.
    reserve = max(args.reserve_lines, int(bool(args.seek_seconds)))
    original = plan(quantize(clip.luma, args.dither), clip.rate, clip.source_seconds,
                    reserve=reserve, luma=clip.luma if args.photo and args.fit else None,
                    motion=clip.luma if args.cadence == "motion" else None)
    marked(original, clip.rate)
    excess = np.maximum(original.counts - original.limits, 0)
    if (args.mode == "auto" and not args.merge_rms and not args.reserve_lines and args.max_tiles is None
            and clip.height <= 120 and excess.any()):
        # Dense 30 fps footage can trade 0.45% of the frame rate for exact
        # images. Honor an explicit rate and strict mode without resampling.
        candidate = None
        if clip.rate <= REFRESH / 2:
            candidate = clip
        elif args.fps is None and not args.strict and excess.mean() > 2:
            candidate = read(True)
        if candidate is not None:
            encoder = (RasterEncoder(original) if candidate is clip and original.border == 12
                       else full_detail(candidate))
            if encoder.fits(min_width(candidate, args), args.rom_kib * 1024):
                if candidate.rate != clip.rate:
                    print(f"High detail: sampling at {float(candidate.rate):.5f} fps "
                          f"instead of {float(clip.rate):.5f}. Use --mode tiles to keep the rate.")
                return candidate, encoder
    return clip, original


def schedule_video(clip, source, args):
    width = min_width(clip, args)
    limit = args.rom_kib * 1024
    if isinstance(source, RasterEncoder):
        return source, Changes(), schedule_audio(source, width, limit, args), None

    original = source
    if (args.photo and args.fit and not args.merge_rms and args.max_tiles is None
            and len(original.frames) >= 960 and (original.counts > original.limits).any()):
        # Dense photos need some merging even on a cartridge of unlimited
        # size. Sample the temporal path before spending time on a much
        # larger independent-frame stream that would have to be discarded.
        print(f"Sampling motion and cartridge usage for {args.rom_kib} KiB ...", flush=True)
        fitted = fit_motion(original, width, limit, preflight=True)
        if fitted is not None:
            return fitted.encoder, fitted.changes, fitted.stream, fitted

    basis = original
    if args.max_tiles is not None and args.max_tiles <= 128:
        basis = train_dictionary(original)
    movie, changes = merge(basis, rms=args.merge_rms, max_tiles=args.max_tiles,
                           strict=args.strict)
    changes.tiles_saved = int((original.counts - movie.counts).sum())
    encoder = Encoder(movie)
    schedule = schedule_audio(encoder, width, limit, args)
    used = BANK + len(schedule.data)
    if args.fit and used > limit:
        print(f"Trying to fit {used:,} bytes into {args.rom_kib} KiB ...", flush=True)
        fitted = fit(original, encoder, schedule, limit, rms=args.merge_rms,
                     max_tiles=args.max_tiles, photo=args.photo)
        return fitted.encoder, fitted.changes, fitted.stream, fitted
    return encoder, changes, schedule, None


def schedule_audio(encoder, width, limit, args):
    enhanced = width == 2 and args.audio_mode == "auto"
    if not enhanced or 3 * (encoder.movie.total_lines + 1) > limit - BANK:
        return encoder.schedule(width)
    schedule = encoder.schedule(3)
    if len(schedule.data) + BANK <= limit:
        return schedule
    print("The enhanced track does not fit. Keeping the base audio.", flush=True)
    return encoder.schedule(width)


def command_counts(encoder):
    counts = {(RasterOp(k) if encoder.raster and k > Op.END else Op(k)).name: n
              for k, n in sorted(encoder.stats.items())}
    if not encoder.raster:
        for op in MapOp:
            # A single dispatch slot can serve tile data and the map.
            n = encoder.map_stats[op]
            if n:
                counts[op.name] = n
                counts[Op(op).name] -= n
        for op in TileOp:
            n = counts.get(Op(op).name, 0) - encoder.map_stats[op]
            if n:
                counts[op.name] = n
                counts[Op(op).name] -= n
    return {name: n for name, n in counts.items() if n}


def tile_digest(movie):
    """Hash packed pictures in display order without a second full-film copy."""
    digest = hashlib.sha256()
    for i in range(0, len(movie.frames), 256):
        digest.update(movie.tiles[movie.frames[i:i + 256]])
    return digest.hexdigest()


def make(args):
    check_tools()
    source = args.video or ROOT / "images/badapple.mp4"
    output = args.output or ROOT / "bin" / (source.stem + ".gb")
    if output.suffix.lower() != ".gb":
        raise ValueError("Output cartridge must have a .gb extension")
    if args.legacy:
        build(output, {"legacy": True, "audio": False})
        return output
    if not source.is_file():
        raise ValueError(f"File not found: {source}. Pass a local video or put it in images/badapple.mp4.")
    if source.resolve() in {output.with_suffix(ext).resolve() for ext in (".gb", ".json", ".sym")}:
        raise ValueError("Source and output must be different files")
    print(f"Reading {source} ...", flush=True)
    crop = args.crop
    if crop == "auto":
        crop = detect_crop(source, args.start, args.duration)
        print("Auto crop:", ":".join(map(str, crop)) if crop else "keeping the full image", flush=True)
    clip, pictures = prepare(source, args, crop)
    if args.fps is not None and clip.rate != args.fps:
        mode = "Raster" if isinstance(pictures, RasterEncoder) else "Tile"
        print(f"{mode} frame rate limited to {float(clip.rate):.6f} fps "
              f"(requested {args.fps} fps).", file=sys.stderr)
    print(f"{clip.width}x{clip.height}, {len(clip.luma):,} frames at {clip.rate} fps, "
          f"{float(clip.seconds):.3f} s", flush=True)
    limit = args.rom_kib * 1024
    encoder, changes, schedule, fitted = schedule_video(clip, pictures, args)
    used = len(schedule.data) + BANK
    if fitted is not None:
        if fitted.temporal:
            print(f"Adaptive upload target: {fitted.cap} tiles per picture.", flush=True)
        else:
            print(f"Selected up to {fitted.cap} private tiles per picture.", flush=True)
    if used > limit:
        raise ValueError(f"Movie needs {used:,} bytes, exceeding {args.rom_kib} KiB by {used - limit:,}. "
                         "Use --fit in tile mode, or try --no-audio, --fps or --duration.")
    movie = encoder.movie
    if args.seek_seconds:
        print(f"{len(encoder.seeks)} seek points at {args.seek_seconds} s intervals.", flush=True)
    if encoder.raster:
        print("Raster mode, 300 cells per picture, no similarity merging.", flush=True)
    else:
        print(f"{len(movie.common)} common tiles, peak {movie.counts.max()}/{movie.capacity} private. "
              f"Similarity merging affected {changes.frames:,} frames.", flush=True)
        print(f"Minimum spare scanlines after reserving a flip and bank switch: {encoder.min_spare}.",
              flush=True)
    audio = None
    wide_tables = b""
    mode = None
    if clip.mono is not None:
        mode = args.audio_mode if args.audio_mode == "wide" else (
            "high" if encoder.high_rate else "standard")
        print(f"Audio ({mode}): {RATE:,.2f} Hz DMG, "
              f"{RATE * (1 + encoder.high_rate):,.2f} Hz CGB wave.", flush=True)
        if mode == "wide":
            from badboy import wide
            audio, wide_tables = wide.soundtrack(clip.mono, movie.total_lines)
        else:
            encode_audio = hifi.soundtrack if encoder.high_rate else soundtrack
            audio = encode_audio(clip.mono, movie.total_lines)
    stream = schedule.pack(audio)
    display_time = float(movie.ticks[-1] / REFRESH)
    reference = pictures.movie if isinstance(pictures, RasterEncoder) else pictures
    displayed_digest = tile_digest(movie)
    target_digest = displayed_digest if reference is movie else tile_digest(reference)
    report = {
        "source": source.name,
        "source_luma_sha256": hashlib.sha256(clip.luma).hexdigest(),
        "reference_tiles_sha256": target_digest,
        "start_time": str(args.start),
        "source_duration": str(clip.source_seconds),
        "crop": crop,
        "start_seconds": float(args.start),
        "width": clip.width,
        "height": clip.height,
        "border": movie.border,
        "frames": len(movie.frames),
        "requested_fps": str(args.fps) if args.fps is not None else None,
        "fps": str(clip.rate),
        "seconds": float(clip.seconds),
        "source_seconds": float(clip.source_seconds),
        "lcd_refreshes": int(movie.ticks[-1]),
        "cadence": args.cadence,
        "cadence_ranges": cadence.changes(movie.ticks, timing(len(movie.frames), clip.rate)),
        "playback_seconds": display_time,
        "duration_error_ms": (display_time - float(clip.source_seconds)) * 1000,
        "preload_refreshes": PRELOAD // LINES,
        "audio": audio is not None,
        "audio_mode": mode,
        "sample_rate": RATE if audio else None,
        "cgb_sample_rate": RATE * (1 + encoder.high_rate) if audio else None,
        "high_rate": encoder.high_rate,
        "dither": args.dither,
        "photo": args.photo,
        "gradients": args.gradients,
        "raster": encoder.raster,
        "merge_rms": args.merge_rms,
        "max_tiles": args.max_tiles,
        "fit_cap": fitted.cap if fitted and not fitted.temporal else None,
        "upload_target": fitted.cap if fitted and fitted.temporal else None,
        "temporal": bool(fitted and fitted.temporal),
        "fit_attempts": fitted.attempts if fitted else [],
        "common_tiles": 0 if encoder.raster else len(movie.common),
        "private_capacity": None if encoder.raster else movie.capacity,
        "peak_private_tiles": None if encoder.raster else int(movie.counts.max()),
        "peak_decode_lines": encoder.peak_work,
        "seek_seconds": args.seek_seconds,
        "chapters": [{"frame": frame, "bank": bank, "address": addr}
                     for frame, (bank, addr) in encoder.seeks.items()],
        # Auto raster can reuse a tile plan that reserved an idle line
        # for the D-pad. Raster reads it in the flip handler instead.
        "reserve_lines": 0 if encoder.raster else movie.reserve,
        "min_spare_lines": None if encoder.raster else encoder.min_spare,
        "peak_scheduled_lines": None if encoder.raster else encoder.peak_scheduled,
        "single_refresh_pictures": int(np.count_nonzero(np.diff(movie.ticks) == 1)),
        "merged_frames": changes.frames,
        "changed_frame_ranges": changes.intervals,
        "over_budget_frames": changes.mandatory,
        "tiles_saved": changes.tiles_saved,
        "changed_pixels": changes.changed_pixels,
        "rmse": float(np.sqrt(changes.squared_error / clip.luma.size)),
        "worst_tile_rmse": changes.worst_tile_rms,
        "tiles_sha256": displayed_digest,
        "used_bytes": used,
        "limit_bytes": limit,
        "free_bytes": limit - used,
        "commands": command_counts(encoder),
    }
    if args.crop == "auto":
        report["auto_crop"] = True
    build(output, report, encoder, stream, wide_tables=wide_tables)
    print(f"{used:,}/{limit:,} bytes, {movie.ticks[-1]:,} refreshes, "
          f"{display_time:.3f} s. SHA-256 {report['sha256']}")
    return output


def main(argv=None):
    try:
        output = make(arguments(argv))
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"GBMediaPlayer: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {output.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
