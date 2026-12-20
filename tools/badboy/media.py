"""Read a local video with the FFmpeg libraries provided by PyAV."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import math

import av
import numpy as np

from .audio import SOURCE_RATE
from .codec import BANK, CLOCK, DOTS, MAX_BANKS, PRELOAD, REFRESH, pack_tiles

Crop = tuple[int, int, int, int]


@dataclass
class Clip:
    luma: np.ndarray
    rate: Fraction
    start: Fraction
    mono: np.ndarray | None
    width: int
    height: int
    source_seconds: Fraction

    @property
    def seconds(self) -> Fraction:
        return len(self.luma) / self.rate


def _rotation(frame) -> int:
    # New PyAV versions expose the display matrix angle directly.
    if hasattr(frame, "rotation"):
        return round(frame.rotation / 90) % 4
    for side in frame.side_data:
        if side.type.name == "DISPLAYMATRIX":
            a, b = np.frombuffer(bytes(side), dtype="<i4", count=2)
            return round(-math.atan2(b, a) / (math.pi / 2)) % 4
    return 0


def geometry(aspect: Fraction, max_height: int) -> tuple[int, int]:
    """Retain display aspect (including anamorphic sources) inside the screen."""
    return (max(1, min(160, round(aspect * max_height))),
            max(1, min(max_height, round(160 / aspect))))


def crop_filter(frame, crop: Crop):
    """An FFmpeg crop operates on decoded coordinates, before display rotation."""
    w, h, x, y = crop
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > frame.width or y + h > frame.height:
        raise ValueError(f"Crop {w}:{h}:{x}:{y} lies outside the {frame.width}x{frame.height} video")
    graph = av.filter.Graph()
    source = graph.add_buffer(template=frame)
    region = graph.add("crop", f"w={w}:h={h}:x={x}:y={y}:exact=1")
    source.link_to(region)
    region.link_to(graph.add("buffersink"))
    graph.configure()
    return graph


def _levels(total, size, full):
    if full:
        return ((total + size // 2) // size).astype(np.uint8)
    span = 219 * size
    total -= 16 * size
    return ((total.clip(0, span) * 255 + span // 2) // span).astype(np.uint8)


@lru_cache(maxsize=8)
def _luma_table(size: int, full: bool):
    # Include both endpoints. A 257-pixel all-white block sums to 65535.
    return _levels(np.arange(255 * size + 1, dtype=np.int32), size, full)


def scaled_luma(scaler, frame, width: int, height: int) -> np.ndarray:
    """Average an exact integer rectangle with a single final rounding.

    swscale versions differ in their intermediate rounding and range
    conversion. Use the decoded luma directly for integral 8-bit reductions.
    Leave non-integral scaling, RGB conversion and high bit depths to PyAV.
    """
    fmt = frame.format
    plane = frame.planes[0]
    full = (frame.color_range == 2 or
            (not frame.color_range and (fmt.is_rgb or fmt.name.startswith(("gray", "yuvj", "pal")))))
    if (frame.width % width == 0 and frame.height % height == 0
            and plane.line_size >= frame.width and fmt.components[0].is_luma
            and fmt.components[0].bits == 8 and (fmt.is_planar or fmt.name == "gray")):
        dx, dy = frame.width // width, frame.height // height
        src = np.ndarray((frame.height, frame.width), dtype=np.uint8, buffer=plane,
                         strides=(plane.line_size, 1))
        size = dx * dy
        if size == 1:
            return src.copy() if full else _luma_table(1, False)[src]
        # All normal reductions fit in 16-bit block sums. Convert the
        # range just once per distinct sum, with the same single rounding.
        small = size <= 257
        lines = src.reshape(height, dy, frame.width).sum(
            axis=1, dtype=np.uint16 if small else np.int64)
        total = lines[:, ::dx].copy()
        for x in range(1, dx):
            total += lines[:, x::dx]
        return _luma_table(size, full)[total] if small else _levels(total, size, full)

    return scaler.reformat(frame, width, height, format="gray", interpolation="AREA",
                            src_color_range="JPEG" if full else "MPEG",
                            dst_color_range="JPEG").to_ndarray()


def _bar_size(measurements, length):
    """Trim only black pixels common to both edges of every sampled picture."""
    smallest = min(min(pair) for pair in measurements)
    if not max(2, length // 64) <= smallest <= length // 3:
        return 0
    # A subject on a black field may accidentally appear centered once.
    # Require both edges to recur together at the same locations.
    tolerance = max(2, length // 250)
    support = sum(max(pair) <= smallest + tolerance for pair in measurements)
    return smallest // 2 * 2 if support >= max(3, len(measurements) // 3) else 0


def _sample_frames(source, video, begin, length, count=13):
    """Seek between distant samples, decode short selections only once."""
    tick = video.time_base
    frames = None
    last = None
    for i in range(count):
        target = begin + length * Fraction(2*i + 1, 2*count)
        if last is not None and target <= last:
            continue
        if frames is None or length > count:
            if length > count or begin > (video.start_time or 0) * tick:
                source.seek(int(target / tick), stream=video)
            frames = source.decode(video)
        for frame in frames:
            if frame.pts is None:
                return
            pts = frame.pts * (frame.time_base or tick)
            if pts >= begin + length:
                return
            if pts >= target:
                last = pts
                yield frame
                break
        else:
            return


def detect_crop(path: Path, start: Fraction = Fraction(0),
                duration: Fraction | None = None) -> Crop | None:
    """Sample the selected interval for persistent symmetric black bars.

    Work in encoded coordinates, like crop_filter. Leave short, dim or
    unseekable videos alone when the samples do not establish both edges.
    """
    with av.open(str(path)) as source:
        if not source.streams.video:
            return None
        video = source.streams.video[0]
        video.thread_type = "AUTO"
        tick = video.time_base
        begin = (video.start_time or 0) * tick + start
        length = (video.duration * tick if video.duration else
                  Fraction(source.duration or 0, av.time_base)) - start
        if duration is not None:
            length = min(length, duration) if length > 0 else duration
        if length <= 0:
            return None

        sides, ends = [], []
        size = None
        scaler = av.video.reformatter.VideoReformatter()
        try:
            for frame in _sample_frames(source, video, begin, length):
                w, h = frame.width, frame.height
                if size and size != (w, h):
                    return None
                size = w, h
                active = scaled_luma(scaler, frame, w, h) > 10
                cols = np.flatnonzero(active.sum(axis=0) >= max(2, h // 500))
                rows = np.flatnonzero(active.sum(axis=1) >= max(2, w // 500))
                if len(cols) and len(rows):
                    sides.append((int(cols[0]), w - 1 - int(cols[-1])))
                    ends.append((int(rows[0]), h - 1 - int(rows[-1])))
        except (av.error.FFmpegError, OSError):
            return None
        if len(sides) < 4:
            return None
        x, y = _bar_size(sides, w), _bar_size(ends, h)
        if not x and not y:
            return None
        # For a nearly integral reduction, retaining up to three black
        # screen pixels per side can give every output pixel equal area.
        step = (w - 2*x + 159) // 160
        aligned = (w - 160 * step) // 2
        if (x and not w % 2 and aligned > 0 and not aligned % 2
                and x - aligned <= 3 * step and (h - 2*y) % step == 0
                and (h - 2*y) <= 144 * step and not _rotation(frame) % 2
                and (video.sample_aspect_ratio or 1) == 1):
            x = aligned
        return w - 2*x, h - 2*y, x, y


def _read_video(path: Path, fps: Fraction | None, start: Fraction,
                duration: Fraction | None, sound: bool, max_height: int,
                max_rate: Fraction, crop: Crop | None) -> tuple[Clip, bool]:
    with av.open(str(path)) as source:
        if not source.streams.video:
            raise ValueError("No video stream found")
        video = source.streams.video[0]
        video.thread_type = "AUTO"
        native = video.guessed_rate or video.average_rate or Fraction(30)
        rate = Fraction(min(fps if fps is not None else min(native, 30), max_rate, REFRESH))
        if rate <= 0:
            raise ValueError("Frame rate must be positive")
        sound = sound and bool(source.streams.audio)
        # Even the smallest packet occupies one byte per line (two with PCM).
        budget = ((MAX_BANKS - 1) * BANK // (2 if sound else 1) - PRELOAD - 1)
        max_frames = int(budget * DOTS / CLOCK * rate) + 1
        time_base = video.time_base
        origin = (video.start_time or 0) * time_base
        begin = origin + start
        stop = begin + duration if duration else None
        if start:
            source.seek(int(begin / time_base), stream=video)
        frames = []
        previous = None
        previous_time = None
        width = height = rotation = 0
        scaler = av.video.reformatter.VideoReformatter()
        reached_stop = False
        region = None

        def emit(until):
            count = max(0, until - len(frames))
            if len(frames) + count > max_frames:
                raise ValueError("Even the command stream would exceed 8 MiB. "
                                 "Select a shorter --duration or disable audio.")
            if count:
                dims = (height, width) if rotation % 2 else (width, height)
                selected = previous
                if region is not None:
                    region.push(previous)
                    selected = region.pull()
                image = scaled_luma(scaler, selected, *dims)
                frames.extend([np.rot90(image, rotation)] * count)

        for i, frame in enumerate(source.decode(video)):
            pts = (frame.pts * (frame.time_base or time_base) if frame.pts is not None
                   else origin + Fraction(i, 1) / native)
            if stop is not None and pts >= stop:
                reached_stop = True
                break
            if previous is not None:
                # Nearest presentation timestamp, including variable-rate inputs.
                emit(math.ceil(((pts + previous_time) / 2 - begin) * rate))
            if not width:
                rotation = _rotation(frame)
                if crop is not None:
                    region = crop_filter(frame, crop)
                    src_w, src_h = crop[:2]
                else:
                    src_w, src_h = frame.width, frame.height
                aspect = Fraction(src_w, src_h) * (video.sample_aspect_ratio or 1)
                width, height = geometry(1 / aspect if rotation % 2 else aspect, max_height)
            # Scale only pictures actually selected by the output clock.
            previous = frame
            previous_time = pts

        if previous is None:
            raise ValueError("No video frames in the selected interval")
        # A cut inside a VFR hold lasts until the user-specified stop.
        # A guessed rate alone would truncate the picture and the audio.
        last_duration = getattr(previous, "duration", None)
        tail = (last_duration * (previous.time_base or time_base)
                if last_duration and last_duration > 0 else 1 / native)
        end = previous_time + tail
        if reached_stop:
            end = stop
        elif video.duration is not None:
            declared = origin + video.duration * time_base
            if previous_time < declared and abs(declared - end) < max(1 / native, Fraction(1, 2)):
                end = declared
        if stop is not None:
            end = min(stop, end)
        if end <= begin:
            raise ValueError("Start time is past the end of the video")
        final_count = max(1, round((end - begin) * rate))
        # When downsampling, a frame can have been selected by proximity
        # just before a fractional endpoint which rounds down.
        del frames[final_count:]
        emit(final_count)
        # Only complete tile rows are stored. SCY centers them to the pixel.
        rows = (height + 7) // 8 * 8
        result = np.zeros((len(frames), rows, 160), np.uint8)
        x, y = (160 - width) // 2, (rows - height) // 2
        result[:, y:y + height, x:x + width] = frames
        return Clip(result, rate, begin, None, width, height, end - begin), sound


def _audio_frames(source, stream, start: Fraction):
    """Recover the input sample clock before asking FFmpeg to resample."""
    # Coarse timestamps cannot identify the first sample after an arbitrary
    # seek. Count samples from the start in that case. Also warm up AAC
    # from the beginning so synthesized noise follows the same sequence
    # as a full decode. Only the short lead-in needs resampling.
    origin = (stream.start_time or 0) * stream.time_base
    preroll = start - Fraction(1, 2) - Fraction(1, math.gcd(stream.rate or 0, SOURCE_RATE))
    if (preroll > origin and stream.rate and stream.time_base * stream.rate <= 1
            and stream.codec_context.name not in ("aac", "aac_fixed")):
        source.seek(int(preroll / stream.time_base), stream=stream)

    expected = None
    started = False
    for frame in source.decode(stream):
        rate = frame.sample_rate
        tick = frame.time_base or stream.time_base
        if frame.pts is None:
            first = round(origin * rate) if expected is None else expected
        else:
            first = round(frame.pts * tick * rate)
        # In a millisecond time base, adjacent 1024-sample packets at
        # 48 kHz appear to overlap by 16 or leave a 32-sample hole.
        # Two rounded endpoints can disagree by one tick. Keep genuine
        # discontinuities and leave precise timestamps alone.
        if (expected is not None and tick * rate > 1
                and abs(first - expected) <= math.ceil(tick * rate)):
            first = expected
        expected = first + frame.samples
        if not started and preroll > origin:
            if expected <= preroll * rate:
                continue
            # Start the resampler at the same fractional phase as a full
            # decode. For 44.1 -> 48 kHz that phase repeats every 147
            # input samples. Only the preroll is trimmed.
            period = rate // math.gcd(rate, SOURCE_RATE)
            skip = (round(origin * rate) - first) % period
            if first + skip > start * rate:
                skip = 0
            if skip >= frame.samples:
                continue
            if skip:
                stride = 1 if frame.format.is_planar else len(frame.layout.channels)
                data = np.ascontiguousarray(frame.to_ndarray()[:, skip * stride:])
                frame = av.AudioFrame.from_ndarray(data, format=frame.format.name,
                                                   layout=frame.layout.name)
                frame.sample_rate = rate
                first += skip
        started = True
        frame.time_base = Fraction(1, rate)
        frame.pts = first
        yield frame


def _read_audio(path: Path, start: Fraction, seconds: Fraction) -> np.ndarray:
    # Place samples by timestamp so audio offsets, gaps and preroll survive seeking.
    samples = np.zeros(round(seconds * SOURCE_RATE), np.float32)
    with av.open(str(path)) as source:
        stream = source.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SOURCE_RATE)
        cursor = 0

        def place(frame):
            nonlocal cursor
            first = (round((frame.pts * frame.time_base - start) * SOURCE_RATE)
                     if frame.pts is not None else cursor)
            cursor = first + frame.samples
            lo, hi = max(0, first), min(len(samples), cursor)
            if hi > lo:
                samples[lo:hi] = frame.to_ndarray().ravel()[lo - first:hi - first]

        for frame in _audio_frames(source, stream, start):
            for converted in resampler.resample(frame):
                place(converted)
            if cursor >= len(samples):
                break
        for converted in resampler.resample(None):
            place(converted)
    return samples


def read_clip(path: Path, fps: Fraction | None = None, start: Fraction = Fraction(0),
              duration: Fraction | None = None, sound: bool = True,
              max_height: int = 144, max_rate: Fraction = REFRESH,
              crop: Crop | None = None) -> Clip:
    if start < 0 or (duration is not None and duration <= 0):
        raise ValueError("Use a nonnegative start and a positive duration")
    clip, has_audio = _read_video(path, fps, start, duration, sound, max_height, max_rate, crop)
    if has_audio:
        clip.mono = _read_audio(path, clip.start, clip.source_seconds)
    return clip


_BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6],
                   [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32)


def convert(luma: np.ndarray, dither: float = 0) -> np.ndarray:
    """Use a fixed screen-space pattern so stationary gradients do not crawl."""
    if not 0 <= dither <= 1:
        raise ValueError("Dither must be between 0 and 1")
    h, w = luma.shape[1:]
    threshold = np.tile(42.5 + (_BAYER - 7.5) * (85 / 16 * dither), (h // 4, w // 4))
    result = np.empty((len(luma), h * w // 64), dtype="V16")
    for i in range(0, len(luma), 128):
        block = luma[i:i + 128]
        if dither:
            shades = 3 - ((block + threshold) / 85).astype(np.uint8)
        else:
            shades = 3 - ((block.astype(np.uint16) + 42) // 85).astype(np.uint8)
        result[i:i + len(block)] = pack_tiles(shades)
    return result
