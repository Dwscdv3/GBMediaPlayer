"""Compare SameBoy LCD output with a PyBoy run checked against the build.

Pass a local, trusted SameBoy libretro core, not the desktop executable.
Use --wav-dir to also capture its mono audio with an anti-aliasing filter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import signal
from scipy.io import wavfile

from badboy.codec import REFRESH, manifest_timing
from badboy.sameboy import MODELS, SameBoy
from verify import verify


class Recorder:
    """Convert native stereo to mono, retaining filter history between batches."""

    def __init__(self, native, previous_samples=0):
        # SameBoy 1.0.5 supplies 2,097,152 stereo sample frames per second.
        # Decimate to 65,536 Hz, enough to measure the 9.2-20 kHz image band.
        self.factor = native // 65536 if native >= 65536 and native % 65536 == 0 else 1
        self.rate = native // self.factor
        self.pad = 12 * self.factor
        self.kernel = (signal.firwin(2 * self.pad + 1, 1 / self.factor,
                                     window=("kaiser", 8.6)).astype(np.float32)
                       if self.factor > 1 else None)
        # A recording restarted mid-film should land on the same sample
        # grid as a continuous one. Discard the partial period in select().
        # Keep the parity too, since exact half-sample ties round to even.
        phase = previous_samples % (2 * self.factor)
        self.pending = bytearray(phase * 4)
        self.tail = np.zeros(self.pad, np.float32)
        self.blocks = []
        self.positions = [phase]

    def push(self, stereo):
        self.positions.append(self.positions[-1] + len(stereo) // 4)
        self.pending.extend(stereo)
        if len(self.pending) >= 2**20:
            self._emit(False)

    def _emit(self, final):
        stereo = np.frombuffer(self.pending, np.int16).reshape(-1, 2)
        data = np.concatenate((self.tail, stereo.mean(axis=1, dtype=np.float32)))
        self.pending = bytearray()
        if final:
            data = np.pad(data, (0, self.pad + self.factor - 1))
        n = (len(data) - self.pad * 2) // self.factor
        if n <= 0:
            self.tail = data
            return
        samples = (signal.resample_poly(data, 1, self.factor, window=self.kernel)
                   if self.kernel is not None else data)
        start = self.pad // self.factor
        self.blocks.append(np.rint(samples[start:start + n]).clip(-32768, 32767).astype(np.int16))
        self.tail = data[n * self.factor:].copy()

    def select(self, first, end):
        self._emit(True)
        if not self.blocks:
            raise ValueError("The core produced no audio")
        a, b = (round(self.positions[i] / self.factor) for i in (first, end))
        result = np.concatenate(self.blocks)[a:b]
        if len(result) != b - a:
            raise ValueError("Incomplete audio recording")
        return result


def reference(rom):
    info = json.loads(rom.with_suffix(".json").read_text(encoding="utf-8"))
    if info.get("legacy"):
        raise ValueError("A build with a video timeline is required")
    frames = info["frames"]
    border = info["border"]
    pixels = np.empty((frames, 144 - 2 * border, 160), np.uint8)
    verify(rom, capture=pixels)
    return pixels, np.diff(manifest_timing(info))


def expected(pixels, durations, color):
    # libretro XRGB8888, no display color correction. The CGB palette has
    # 5 bits per channel. Expand the player's 10 and 21 to 82 and 173.
    levels = (0, 82, 173, 255) if color else (0, 85, 170, 255)
    table = np.zeros(256, dtype=np.uint32)
    table[::85] = np.array(levels, dtype=np.uint32) * 0x010101
    screen = np.zeros((144, 160), np.uint32)
    border = (144 - pixels.shape[1]) // 2
    hashes = []
    for picture in pixels:
        screen[border:144 - border] = table[picture]
        hashes.append(hashlib.sha256(screen).digest())
    return np.repeat(np.asarray(hashes, dtype="V32"), durations)


def align(actual, target):
    """Allow only one constant startup offset, never skips or mid-film realignment."""
    actual = np.asarray(actual, dtype="V32")
    if len(actual) < len(target) or len(target) == 0:
        raise ValueError("Incomplete screen recording")
    mismatches = np.array([np.count_nonzero(actual[j:j + len(target)] != target)
                           for j in range(len(actual) - len(target) + 1)])
    first = int(mismatches.argmin())
    if mismatches[first]:
        bad = actual[first:first + len(target)] != target
        raise ValueError(f"{mismatches[first]} mismatched refreshes, first at {bad.argmax()} "
                         f"after {first} boot refreshes")
    return first, int((mismatches == 0).sum())


def check(rom, library, model, target, wav_dir=None, boot=300, *, system_dir=None):
    actual = []
    with SameBoy(library, model, audio=wav_dir is not None, system_dir=system_dir) as core:
        core.load(rom)
        recorder = Recorder(core.rate) if wav_dir is not None else None
        for _ in range(boot + len(target)):
            screen = core.tick()
            actual.append(hashlib.sha256(screen or b"").digest())
            if recorder is not None:
                recorder.push(core.samples)
        first, matches = align(actual, target)
        result = dict(model=model, version=core.version, refreshes=len(target),
                      boot_refreshes=first, possible_offsets=matches, mismatches=0)
    if recorder is not None:
        # Retain two refreshes of preroll for audio alignment.
        samples = recorder.select(max(0, first - 2), first + len(target))
        wav_dir.mkdir(parents=True, exist_ok=True)
        path = wav_dir / f"{rom.stem}-{model}.wav"
        wavfile.write(path, recorder.rate, samples)
        result.update(wav=str(path), rate=recorder.rate,
                      rms=round(float(np.std(samples, dtype=np.float64)), 3))
    return result


def chapter_offsets(rom, durations):
    info = json.loads(rom.with_suffix(".json").read_text(encoding="utf-8"))
    frames = [entry["frame"] for entry in info.get("chapters", [])]
    if not frames:
        raise ValueError("No seek points. Build with --seek-seconds and a longer clip.")
    if frames != sorted(set(frames)) or frames[0] <= 0 or frames[-1] >= len(durations):
        raise ValueError("Invalid chapter frame numbers")
    return np.r_[0, np.cumsum(durations)][[0, *frames]]


def seek_sequence(offsets, length):
    """Visit both sides of each boundary without stepping into the next one."""
    left, right = 64, 128
    yield left, 0
    for i in range(1, len(offsets)):
        yield right, i
        # The final fragment may end before another press can be read.
        if i == len(offsets) - 1 and length - offsets[i] < 40:
            return
        yield left, i - 1
        yield right, i
    yield right, 0


def seek_prefix(target, offsets, ends, i):
    """Continue past blank leaders and identical chapter titles if possible."""
    start = offsets[i]
    gap = int(ends[i] - start)
    # Leave a dozen refreshes for the input, VBlank and pre-roll. A
    # short ending can run to completion since no further key is needed.
    limit = gap if i + 1 == len(offsets) and gap < 40 else gap - 12
    if limit < 1:
        raise ValueError("Chapter too short for a seek test")
    for count in (28, 180):
        wanted = target[start:start + min(limit, count)]
        repeated = any(np.array_equal(wanted, target[j:j + len(wanted)])
                       for j in offsets if j != start)
        if not repeated and np.any(wanted[1:] != wanted[0]):
            break
    return wanted, repeated


def compare_sound(reference, played, start):
    """Compare two aligned recordings, allowing one sample of rounding."""
    # Each of the two recordings has its own decimation phase. Keep the
    # time given by the LCD comparison and only allow rounding either way.
    if start < 1 or start + len(played) + 1 > len(reference):
        raise ValueError("Incomplete continuous recording")
    expected = reference[start - 1:start + len(played) + 1].astype(np.float64)
    actual = played.astype(np.float64)
    if max(actual.std(), expected.std()) < 2:
        return None  # silence cannot establish timing
    actual -= actual.mean()
    windows = np.lib.stride_tricks.sliding_window_view(expected, len(actual))
    windows = windows - windows.mean(axis=1, keepdims=True)
    # Penalize gain changes too. Normalized correlation alone would
    # accept an output that has lost half of its amplitude.
    power = np.square(windows).sum(axis=1) + np.square(actual).sum()
    score = 2 * (windows * actual).sum(axis=1) / np.maximum(power, 1)
    best = int(score.argmax())
    if score[best] < .95:
        raise ValueError(f"Sound differs from continuous playback (similarity {score[best]:.4f})")
    return best - 1, float(score[best])


def check_seeks(rom, library, model, target, offsets, boot, recording=None, *, system_dir=None):
    """Restart the core and compare chapter prefixes with continuous playback."""
    ends = np.r_[offsets[1:], len(target)]
    checks = ambiguous = 0
    compared = []
    with SameBoy(library, model, audio=recording is not None, system_dir=system_dir) as core:
        core.load(rom)
        origin = 0
        for _ in range(boot):
            core.tick()
            origin += len(core.samples) // 4
        for _ in range(8):
            core.tick()
        for button, i in seek_sequence(offsets, len(target)):
            wanted, repeated = seek_prefix(target, offsets, ends, i)
            # The LCD determines which refresh reached the requested
            # chapter. Keep this short prefix at native rate until then.
            sound = []
            screens = []
            for t in range(len(wanted) + 12):
                screens.append(hashlib.sha256(core.tick(button if t < 8 else 0) or b"").digest())
                if recording is not None:
                    sound.append(bytes(core.samples))
            try:
                first, matches = align(screens, wanted)
                if recording is not None and matches == 1 and len(wanted) >= 9:
                    rate, continuous = recording
                    offset = int(offsets[i])
                    capture = Recorder(core.rate, origin + round(offset * core.rate / REFRESH))
                    if rate != capture.rate:
                        raise ValueError("Recording sample rate changed")
                    for block in sound[first:first + len(wanted)]:
                        capture.push(block)
                    # Ignore four refreshes for the mixer to settle and
                    # leave a guard at the end. Use the entire remaining
                    # prefix so that music after a silent leader counts.
                    played = capture.select(4, len(wanted) - 1)
                    # The original WAV includes up to two refreshes of pre-roll.
                    start = min(2, boot) + offset + 4
                    result = compare_sound(continuous, played, round(start * rate / REFRESH))
                    if result is not None:
                        compared.append(result)
            except ValueError as exc:
                direction = "left" if button == 64 else "right"
                raise ValueError(f"{model} {direction} to chapter {i}: {exc}") from exc
            # A fade to black or repeated title card is weak evidence of
            # the destination. Report non-unique matches separately.
            if matches > 1 or repeated:
                ambiguous += 1
            checks += 1
    result = dict(seeks_checked=checks, ambiguous_seeks=ambiguous)
    if recording is not None:
        result.update(audio_seeks_checked=len(compared), audio_seeks_skipped=checks - len(compared))
        if compared:
            result.update(max_seek_offset_samples=max(abs(x) for x, _ in compared),
                          min_seek_similarity=round(min(s for _, s in compared), 6))
    return result


_WINDOW = 96


def control_windows(target):
    """Find non-overlapping excerpts with unambiguous motion after a keypress."""
    changed = np.r_[False, target[1:] != target[:-1]]
    count = np.r_[0, np.cumsum(changed)]
    # Aim the first press at an observable change, then require activity
    # near unmute and after the longest pause. Skip still titles and
    # very slow clips where a short button press is hard to observe.
    starts = np.arange(6, len(target) - _WINDOW)
    good = ((count[starts + 6] - count[starts + 1] >= 2) &
            (count[starts + 27] > count[starts + 23]) &
            (count[starts + 55] > count[starts + 44]))
    candidates = starts[good]
    count = max(1, min(20, len(target) // 112))
    bounds = np.linspace(0, len(target), count + 1, dtype=int)
    for a, b in zip(bounds, bounds[1:]):
        choices = candidates[(candidates >= a) & (candidates + _WINDOW <= b)]
        if len(choices):
            yield int(choices[len(choices) // 2])


def pause_duration(actual, wanted, resume):
    """Accept only repetitions of one picture at the point of the pause."""
    changes = np.flatnonzero(actual != wanted)
    if not len(changes) or not 0 < changes[0] <= 8:
        raise ValueError("No visible pause near the Start press")
    first = int(changes[0])
    # The wave buffer wraps after eight refreshes, or four for a
    # double-speed tile player. The rest must match without realignment.
    matches = [n for n in range(4, resume + 10, 4) if n >= resume - 5
               and np.all(actual[first:first + n] == wanted[first-1])
               and np.array_equal(actual[first + n:], wanted[first:-n])]
    if len(matches) != 1:
        raise ValueError("Pause did not repeat exactly one picture for a unique duration")
    return matches[0]


def check_controls(rom, library, model, target, boot, recording=None, *, system_dir=None):
    """Play through the film again, alternating pause and mute along the way."""
    held, muted, scores = [], 0, []
    quiet = 0.
    windows = list(control_windows(target))
    if not windows:
        raise ValueError("No moving section suitable for a pause check")
    with SameBoy(library, model, audio=recording is not None, system_dir=system_dir) as core:
        core.load(rom)
        samples = 0
        for _ in range(boot):
            core.tick()
            samples += len(core.samples) // 4
        position = 0
        for i, start in enumerate([*windows, len(target)]):
            while position < start:
                digest = hashlib.sha256(core.tick() or b"").digest()
                samples += len(core.samples) // 4
                if digest != target[position].tobytes():
                    raise ValueError(f"{model} unexpected picture at refresh {position}")
                position += 1
            if start == len(target):
                break
            pause = recording is None or i % 2 == 0
            button = 8 if pause else 256  # libretro Start or A
            # Vary the length so Start can be released before the wave
            # channel reaches the phase at which playback may resume.
            resume = 16 + (7 * i) % 17 if pause else 24
            screens = []
            capture = Recorder(core.rate, samples) if recording is not None else None
            for t in range(_WINDOW):
                keys = button if t < 5 or resume <= t < resume + 5 else 0
                screens.append(hashlib.sha256(core.tick(keys) or b"").digest())
                samples += len(core.samples) // 4
                if capture is not None:
                    capture.push(core.samples)
                    if 12 <= t < resume and core.samples:
                        # Allow the high-pass filter to settle, then check
                        # the native 16-bit output for audible modulation.
                        level = np.frombuffer(core.samples, dtype=np.int16).std()
                        quiet = max(quiet, float(level))
                        if quiet >= 5:
                            raise ValueError(f"{model} unexpected audio while silent at {start}")
            actual = np.asarray(screens, dtype="V32")
            wanted = target[start:start + _WINDOW]
            frozen = 0
            if pause:
                frozen = pause_duration(actual, wanted, resume)
                held.append(frozen)
            elif not np.array_equal(actual, wanted):
                raise ValueError(f"Unexpected picture during mute at refresh {position}")
            else:
                muted += 1
            if capture is not None:
                rate, continuous = recording
                if rate != capture.rate:
                    raise ValueError("Recording sample rate changed")
                # The reference includes up to two pre-roll refreshes.
                # After deducting the hold the sound must line up too.
                sample = round((min(2, boot) + start + 48 - frozen) * rate / REFRESH)
                score = compare_sound(continuous, capture.select(48, _WINDOW - 1), sample)
                if score is not None:
                    scores.append(score)
            position += _WINDOW - frozen
    result = dict(pause_checks=len(held), mute_checks=muted, pause_refreshes=held)
    if recording is not None:
        result.update(max_quiet_std=round(quiet, 6), audio_checks=len(scores),
                      silent_prefixes=len(windows) - len(scores))
        if scores:
            result.update(min_similarity=round(min(x[1] for x in scores), 6),
                          max_offset_samples=max(abs(x[0]) for x in scores))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rom", type=Path)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--system-dir", type=Path,
                        help="directory where SameBoy should look for its boot images")
    parser.add_argument("--model", nargs="+", choices=MODELS, default=["dmg", "cgb"])
    parser.add_argument("--wav-dir", type=Path,
                        help="record WAVs and compare audio after seeking, pausing and muting")
    parser.add_argument("--check-seeks", action="store_true",
                        help="also press left and right and verify the start of each chapter")
    parser.add_argument("--check-controls", action="store_true",
                        help="replay with pauses and check mute and audio resume with --wav-dir")
    args = parser.parse_args(argv)
    try:
        pixels, durations = reference(args.rom)
        offsets = chapter_offsets(args.rom, durations) if args.check_seeks else None
        cache = {}
        for model in dict.fromkeys(args.model):
            color = model not in ("dmg", "pocket")
            if color not in cache:
                cache[color] = expected(pixels, durations, color)
            result = check(args.rom, args.core, model, cache[color], args.wav_dir,
                           system_dir=args.system_dir)
            if offsets is not None or args.check_controls:
                recording = wavfile.read(result["wav"], mmap=True) if args.wav_dir else None
            if offsets is not None:
                result.update(check_seeks(args.rom, args.core, model, cache[color], offsets,
                                          result["boot_refreshes"], recording,
                                          system_dir=args.system_dir))
            if args.check_controls:
                result["controls"] = check_controls(
                    args.rom, args.core, model, cache[color], result["boot_refreshes"],
                    recording, system_dir=args.system_dir)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    except (ValueError, RuntimeError, OSError, ImportError, AttributeError) as exc:
        print(f"GBMediaPlayer: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
