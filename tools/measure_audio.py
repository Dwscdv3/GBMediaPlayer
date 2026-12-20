"""Compare emulator recordings to local source audio.

Run `python tools/measure_audio.py source.mp4 old.wav new.wav` after recording
the same material in an emulator. Use --start and --seconds for a clipped ROM.

Each Hann window contributes to the same complex least-squares response per
frequency. This allows gain, polarity, group delay and high-pass filtering to
differ. The fitted residual includes quantization, aliasing and timing errors.
Its ratio to the fitted signal depends on the excerpt and the window length.
Report the treble gain and total upper-band energy alongside the ratio.
With a wide CGB track, frequencies above 9.2 kHz can contain music. Measure
how much of that energy tracks the source, not just how much is present.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile


def load(path: Path, raw_rate: int) -> tuple[int, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    ext = path.suffix.lower()
    if ext == ".wav":
        rate, samples = wavfile.read(path)
    elif ext == ".npy":
        rate, samples = raw_rate, np.load(path, allow_pickle=False)
    elif ext == ".f32":
        rate, samples = raw_rate, np.fromfile(path, "<f4")
    else:
        import av

        rate = 48_000
        chunks = []
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise ValueError(f"No audio stream in {path}")
            converter = av.AudioResampler(format="flt", layout="mono", rate=rate)
            for packet in container.decode(audio=0):
                chunks.extend(a.to_ndarray().ravel() for a in converter.resample(packet))
            chunks.extend(a.to_ndarray().ravel() for a in converter.resample(None))
        if not chunks:
            raise ValueError(f"No decoded audio in {path}")
        samples = np.concatenate(chunks)
    samples = samples.astype(np.float32, copy=False)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError(f"Invalid audio in {path}")
    return rate, samples


def _match(region, window):
    """Maximize normalized correlation, independent of polarity and local gain."""
    # Unnormalized correlation can favor a slice of the preceding loud
    # passage over an exactly aligned fade. Each offset needs its own norm.
    n = len(window)
    cross = np.abs(signal.correlate(region, window, mode="valid", method="fft"))
    power = np.empty(len(region) + 1, dtype=np.float64)
    power[0] = 0
    np.cumsum(np.square(region, dtype=np.float64), out=power[1:])
    energy = power[n:] - power[:-n]
    norm = np.sqrt(energy * np.square(window, dtype=np.float64).sum())
    score = np.divide(cross, norm, out=np.zeros_like(norm), where=norm > norm.max() * 1e-6)
    index = int(score.argmax())
    return index, min(float(score[index]), 1.0)


def align(out, ref, rate, max_delay):
    # Align on the music above the APU's bass roll-off. Raw, full-band
    # correlation on a bass-heavy passage can be off by tens of samples.
    if rate < 40_000:
        raise ValueError("Record at 40 kHz or higher to measure energy through 20 kHz")
    filt = signal.butter(4, (600, 7300), btype="bandpass", fs=rate, output="sos")
    start = min(rate, len(ref) // 5, len(out) // 5)
    end = min(start + 3 * rate, len(ref), len(out))
    if end <= start or end < rate // 2:
        raise ValueError("Audio too short to compare")
    b = signal.sosfilt(filt, ref[:end])[start:]
    a = signal.sosfilt(filt, out[:end + int(max_delay * rate)])[start:]
    if np.max(np.abs(b)) == 0 or np.max(np.abs(a)) == 0:
        raise ValueError("Alignment excerpt is silent. Use --start to choose another excerpt")
    offset, _ = _match(a, b)
    length = min(len(out) - offset, len(ref))
    return offset, out[offset:offset + length], ref[:length]


def metrics(out, ref, rate, window=4096):
    if rate < 40_000:
        raise ValueError("Use a recording at 40 kHz or higher to cover the image band")
    taper = np.hanning(window)
    frames = np.lib.stride_tricks.sliding_window_view
    ys = frames(out, window)[::window // 2]
    xs = frames(ref, window)[::window // 2]
    yy = np.zeros(window // 2 + 1)
    xx = np.zeros_like(yy)
    xy = np.zeros_like(yy, dtype=complex)
    for i in range(0, len(ys), 128):
        y = np.fft.rfft(ys[i:i + 128] * taper)
        x = np.fft.rfft(xs[i:i + 128] * taper)
        yy += np.sum(abs(y)**2, axis=0)
        xx += np.sum(abs(x)**2, axis=0)
        xy += np.sum(y * np.conj(x), axis=0)
    f = np.fft.rfftfreq(window, 1 / rate)
    fit = np.minimum(yy, np.abs(xy)**2 / np.maximum(xx, 1e-25))
    err = yy - fit
    main = (f > 40) & (f < 8750)
    mid = (f > 300) & (f < 8750)
    high = (f > 5000) & (f < 8000)
    upper = (f > 9200) & (f < 15_000)
    images = (f > 9200) & (f < 20_000)

    def db(a, b):
        return round(float(10 * np.log10(max(a, 1e-25) / max(b, 1e-25))), 2)

    if xx[mid].sum() == 0 or yy[mid].sum() == 0 or fit[mid].sum() == 0:
        raise ValueError("No usable passband signal")
    norm = xx[mid].sum() / fit[mid].sum()
    usable = xx[upper].sum() > 1e-8 * xx[mid].sum()
    return {
        "fit_over_residual_40_8750_dB": db(fit[main].sum(), err[main].sum()),
        "fit_over_residual_300_8750_dB": db(fit[mid].sum(), err[mid].sum()),
        "residual_5000_8000_over_passband_dB": db(err[high].sum(), yy[main].sum()),
        "total_9200_20000_over_passband_dB": db(yy[images].sum(), yy[main].sum()),
        "gain_5000_8000_vs_300_8750_dB": db(norm * fit[high].sum(), xx[high].sum()),
        "fit_over_residual_9200_15000_dB": db(fit[upper].sum(), err[upper].sum()) if usable else None,
        "gain_9200_15000_vs_300_8750_dB": db(norm * fit[upper].sum(), xx[upper].sum()) if usable else None,
        "residual_9200_15000_over_passband_dB": db(err[upper].sum(), yy[main].sum()),
    }


def drift(out, ref, rate):
    """Measure changes in relative delay in one-second, non-silent windows."""
    filt = signal.butter(3, (900, 5400), btype="bandpass", fs=rate, output="sos")
    x, y = (signal.sosfilt(filt, data).astype(np.float32) for data in (ref, out))
    radius = round(.025 * rate)
    floor = np.std(x) * .01
    offsets = []
    confidence = []
    for start in range(rate, len(x) - rate - radius, rate):
        window = x[start:start + rate]
        if window.std() <= floor:
            continue
        region = y[start - radius:start + rate + radius]
        if not region.any():
            continue
        lag, correlation = _match(region, window)
        offsets.append(lag - radius)
        confidence.append(correlation)
    return {
        "timing_windows": len(offsets),
        "min_timing_correlation": round(min(confidence), 4) if confidence else None,
        "lag_range_ms": round((max(offsets) - min(offsets)) * 1000 / rate, 4) if offsets else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("recording", type=Path, nargs="+")
    parser.add_argument("--rate", type=int, default=48_000, help="Rate for .npy and mono .f32")
    parser.add_argument("--start", type=float, default=0, help="Reference start in seconds")
    parser.add_argument("--seconds", type=float, help="Reference length to include")
    parser.add_argument("--max-delay", type=float, default=4, help="Boot audio search in seconds")
    args = parser.parse_args()
    if (not np.isfinite(args.start) or args.start < 0
            or (args.seconds is not None and (not np.isfinite(args.seconds) or args.seconds <= 0))):
        parser.error("Expected a nonnegative start and a positive clip duration")
    if args.rate <= 0 or not np.isfinite(args.max_delay) or args.max_delay < 0:
        parser.error("Expected a positive raw rate and a nonnegative maximum delay")
    fs, mono = load(args.reference, args.rate)
    first = round(fs * args.start)
    last = first + round(fs * args.seconds) if args.seconds else None
    mono = mono[first:last]
    if not len(mono):
        parser.error("No reference samples in the specified interval")
    for path in args.recording:
        rate, out = load(path, args.rate)
        ratio = Fraction(rate, fs)
        ref = signal.resample_poly(mono, ratio.numerator, ratio.denominator)
        offset, y, x = align(out, ref, rate, args.max_delay)
        result = {"recording": path.name, "rate": rate, "offset": offset,
                  "seconds": round(len(x) / rate, 3), **drift(y, x, rate), **metrics(y, x, rate)}
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
