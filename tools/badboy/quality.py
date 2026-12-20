"""Compare matched luma pictures at native size, after smoothing and over time."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter


def _check(reference, decoded):
    if (reference.shape != decoded.shape or reference.ndim != 3
            or reference.dtype != np.uint8 or decoded.dtype != np.uint8
            or min(reference.shape) == 0):
        raise ValueError("Expected matching nonempty uint8 luma movies of shape (frames, y, x)")


def _blur(y: np.ndarray, sigma: float) -> np.ndarray:
    """Never let a spatial filter see the preceding or following frame."""
    return gaussian_filter(y, (0, sigma, sigma), truncate=3.5)


def _ssim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Wang et al. SSIM with an 11x11 Gaussian, population variance and
    # the 8-bit luma range. Use only complete windows where possible.
    mu, mv = _blur(a, 1.5), _blur(b, 1.5)
    cross = mu * mv
    energy = mu * mu + mv * mv
    luminance = (2 * cross + 6.5025) / (energy + 6.5025)
    contrast = (2 * (_blur(a * b, 1.5) - cross) + 58.5225)
    contrast /= _blur(a * a + b * b, 1.5) - energy + 58.5225
    y, x = (slice(5, -5) if n >= 11 else slice(None) for n in a.shape[1:])
    return (luminance * contrast)[:, y, x].mean(axis=(1, 2), dtype=np.float64).clip(-1, 1)


def _psnr(mse):
    return round(float(10 * np.log10(255**2 / mse)), 5) if mse else "inf"


def sample_hold(reference, decoded, ticks, period, *, first=0, end=None):
    """Integrate screen error over time, including early and late transitions.

    Each reference picture is held for its nominal period. Each decoded
    picture is held for its actual LCD interval. Use integer subdivisions
    of a refresh to compare these clocks without resampling either video.
    """
    _check(reference, decoded)
    n = len(reference)
    end = n if end is None else end
    if (not 0 <= first < end <= n or period <= 0 or len(ticks) != n + 1
            or ticks[0] != 0 or np.any(np.diff(ticks) <= 0)):
        raise ValueError("Invalid sample-and-hold timing")
    step, unit = period.numerator, period.denominator
    start = int(ticks[first]) * unit
    stop = int(ticks[end]) * unit
    t = start
    energy = changed = shifted = 0
    for i in range(first, end):
        until = int(ticks[i + 1]) * unit
        while t < until:
            j = min(t // step, n - 1)
            # Hold the last reference until the LCD stops. End-time
            # rounding is reported separately in the cartridge manifest.
            boundary = min(until, (j + 1) * step) if j + 1 < n else until
            weight = boundary - t
            if i != j:
                shifted += weight
            delta = decoded[i].astype(np.int16) - reference[j]
            changed += weight * np.count_nonzero(delta)
            energy += weight * int(np.square(delta, dtype=np.int32).sum(dtype=np.int64))
            t = boundary
    pixel_time = (stop - start) * reference[0].size
    mse = energy / pixel_time
    return {
        "rmse": round(float(np.sqrt(mse)), 6),
        "psnr_db": _psnr(mse),
        "different_picture_time_pct": round(100 * shifted / (stop - start), 6),
        "different_pixel_time_pct": round(100 * changed / pixel_time, 6),
    }


def spatial(reference: np.ndarray, decoded: np.ndarray, *, sigma: float = 0,
            per_frame: dict | None = None) -> dict:
    """Pool squared error before conversion to dB. Pool SSIM over pictures."""
    _check(reference, decoded)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Sigma must be finite and nonnegative")
    n = len(reference)
    mse = np.zeros(n, np.float64)
    ssim = np.ones(n, np.float64)
    changed = np.zeros(n, np.int64)
    for i in range(0, n, 64):
        src, dest = reference[i:i + 64], decoded[i:i + 64]
        k = i + len(src)
        changed[i:k] = np.count_nonzero(src != dest, axis=(1, 2))
        if not changed[i:k].any():
            continue
        a = src.astype(np.float64)
        b = dest.astype(np.float64)
        if sigma:
            a, b = _blur(a, sigma), _blur(b, sigma)
        mse[i:k] = np.square(a - b).mean(axis=(1, 2))
        ssim[i:k] = _ssim(a, b)
    if per_frame is not None:
        per_frame.update(psnr_db=[_psnr(v) for v in mse], ssim=ssim.round(7))
        if sigma == 0:
            per_frame["changed_pixels"] = changed
    return {
        "psnr_db": _psnr(mse.mean()),
        "ssim": round(float(ssim.mean()), 7),
        "ssim_p05": round(float(np.percentile(ssim, 5)), 7),
        "worst_ssim_frame": int(ssim.argmin()),
        "worst_ssim": round(float(ssim.min()), 7),
        **({"changed_pixels": int(changed.sum())} if sigma == 0 else {}),
    }


def temporal(reference: np.ndarray, decoded: np.ndarray, *, per_frame: dict | None = None) -> dict:
    """Count changes on stable pixels and lost or reversed large movements."""
    _check(reference, decoded)
    # Attribute a pair to its later picture and a triple to the center.
    # Slots without the required neighbors stay blank in the CSV.
    n = len(reference)
    still, flipped, steady_triples, reversions = np.zeros((4, n), np.int64)
    large = move = lost = reversed_ = 0
    for i in range(0, len(reference) - 1, 64):
        a = np.diff(reference[i:i + 65].astype(np.int16), axis=0)
        b = np.diff(decoded[i:i + 65].astype(np.int16), axis=0)
        quiet = np.abs(a) <= 3
        active = np.abs(a) >= 48
        pairs = slice(i + 1, i + 1 + len(a))
        still[pairs] = np.count_nonzero(quiet, axis=(1, 2))
        flipped[pairs] = np.count_nonzero(quiet & (b != 0), axis=(1, 2))
        large += np.count_nonzero(quiet & (np.abs(b) > 85))
        move += np.count_nonzero(active)
        lost += np.count_nonzero(active & (b == 0))
        reversed_ += np.count_nonzero(active & (np.sign(a) == -np.sign(b)))
        # Inspect consecutive triples as well. An A-B-A flash is more
        # conspicuous than a single step to a new, stable gray level.
        x = reference[i:i + 66]
        y = decoded[i:i + 66]
        low = np.minimum(np.minimum(x[:-2], x[1:-1]), x[2:])
        high = np.maximum(np.maximum(x[:-2], x[1:-1]), x[2:])
        stable = high - low <= 3
        triples = slice(i + 1, i + 1 + len(stable))
        flash = stable & (y[:-2] == y[2:]) & (y[:-2] != y[1:-1])
        steady_triples[triples] = np.count_nonzero(stable, axis=(1, 2))
        reversions[triples] = np.count_nonzero(flash, axis=(1, 2))

    if per_frame is not None:
        for key, counts in (("stable_pixels", still), ("stable_flips", flipped),
                            ("stable_triples", steady_triples), ("stable_aba", reversions)):
            per_frame[key] = counts.tolist()
            per_frame[key][0] = None
            if counts is steady_triples or counts is reversions:
                per_frame[key][-1] = None
    still, flipped = int(still.sum()), int(flipped.sum())
    steady_triples, reversions = int(steady_triples.sum()), int(reversions.sum())

    def pct(x, total):
        return round(100 * int(x) / int(total), 6) if total else None

    return {
        "stable_pixels": int(still), "stable_flip_pct": pct(flipped, still),
        "stable_multilevel_flip_pct": pct(large, still),
        "stable_triples": int(steady_triples),
        "stable_aba_pct": pct(reversions, steady_triples),
        "moving_pixels": int(move), "motion_unchanged_pct": pct(lost, move),
        "motion_reversed_pct": pct(reversed_, move),
    }


def tone_changes(reference: np.ndarray, decoded: np.ndarray) -> dict:
    """Compare signed frame differences after a spatial Gaussian of sigma 1.

    A single four-shade pixel can legitimately stay put as the source
    changes. Compare how well the surrounding dots reproduce the change
    in local brightness, including the magnitude of fast transitions.
    """
    _check(reference, decoded)
    total = np.zeros(3, np.float64)
    counts = np.zeros(3, np.int64)
    for i in range(0, len(reference) - 1, 64):
        # Blur and subtraction commute. Keep the last picture of this
        # block as the first of the next so each transition counts once.
        a = _blur(np.diff(reference[i:i + 65].astype(np.float64), axis=0), 1)
        b = _blur(np.diff(decoded[i:i + 65].astype(np.float64), axis=0), 1)
        error = np.square(b - a)
        total[0] += error.sum()
        counts[0] += error.size
        for j, mask in enumerate((np.abs(a) <= 3, np.abs(a) >= 48), 1):
            total[j] += error.sum(where=mask)
            counts[j] += np.count_nonzero(mask)
    names = ("delta_rmse", "stable_delta_rmse", "moving_delta_rmse")
    return {k: round(float(np.sqrt(v / n)), 6) if n else None
            for k, v, n in zip(names, total, counts)}


def vmaf(reference: np.ndarray, decoded: np.ndarray, *, fps, scale=1, ffmpeg="ffmpeg",
         threads=0, per_frame: dict | None = None) -> dict:
    """Run Netflix VMAF v0.6.1 and NEG on the same pictures through FFmpeg."""
    _check(reference, decoded)
    n, h, w = reference.shape
    if not 1 <= scale <= 16 or not 0 <= threads <= 64 or fps <= 0:
        raise ValueError("Use a positive fps, a scale of 1..16 and 0..64 threads")
    if min(h, w) * scale < 32:
        raise ValueError("VMAF requires a scaled size of at least 32x32")
    executable = shutil.which(str(ffmpeg))
    if not executable:
        raise FileNotFoundError(f"Could not find FFmpeg at {ffmpeg}")
    # Send the two pictures side by side through one pipe. This guarantees
    # one-to-one frame matching and avoids writing raw footage to disk.
    zoom = f",scale=iw*{scale}:ih*{scale}:flags=neighbor" if scale != 1 else ""
    # Odd crops must retain their last row/column. No chroma resampling
    # is necessary because both inputs have neutral Cb and Cr.
    pixel_format, rows = ("yuv444p", h * 3) if (w | h) & 1 else ("yuv420p", h * 3 // 2)
    models = r"version=vmaf_v0.6.1\\:name=standard|version=vmaf_v0.6.1neg\\:name=neg"
    graph = (f"[0:v]split[main][ref];[main]crop={w}:{h}:0:0{zoom}[x];"
             f"[ref]crop={w}:{h}:{w}:0{zoom}[y];[x][y]libvmaf=model={models}:"
             f"log_fmt=json:log_path=score.json:n_threads={threads}")
    args = [str(Path(executable).resolve()), "-hide_banner", "-loglevel", "error",
            "-nostdin", "-filter_complex_threads", "2", "-f", "rawvideo",
            "-pix_fmt", pixel_format, "-s", f"{2*w}x{h}", "-r", str(fps),
            "-i", "pipe:0", "-filter_complex", graph, "-f", "null", "-"]
    lut = np.rint(16 + np.arange(256) * 219 / 255).astype(np.uint8)
    with TemporaryDirectory(prefix="badboy-quality-") as folder:
        log = Path(folder) / "ffmpeg.log"
        with log.open("wb") as errors, subprocess.Popen(
                args, cwd=folder, stdin=subprocess.PIPE, stderr=errors) as proc:
            try:
                with proc.stdin:
                    for i in range(0, n, 64):
                        a, b = decoded[i:i + 64], reference[i:i + 64]
                        data = np.full((len(a), rows, w * 2), 128, np.uint8)
                        data[:, :h, :w], data[:, :h, w:] = lut[a], lut[b]
                        proc.stdin.write(data)
            except BrokenPipeError:
                pass
            status = proc.wait()
        if status:
            details = log.read_text(encoding="utf-8", errors="replace").strip()[-1600:]
            raise RuntimeError(f"FFmpeg libvmaf exited with code {status}. "
                               f"Check the build and models.\n{details}")
        report = json.loads((Path(folder) / "score.json").read_text(encoding="utf-8"))
    if len(report["frames"]) != n:
        raise RuntimeError("VMAF returned a different number of pictures")
    if per_frame is not None:
        if any(f["frameNum"] != i for i, f in enumerate(report["frames"])):
            raise RuntimeError("Unexpected VMAF frame order")
        for name in ("standard", "neg"):
            per_frame[name] = [f["metrics"][name] for f in report["frames"]]
    values = report["pooled_metrics"]
    return {
        "libvmaf": report["version"], "model": "vmaf_v0.6.1",
        "size": [w * scale, h * scale], "frames": n,
        "mean": values["standard"]["mean"], "neg_mean": values["neg"]["mean"],
        "p05": round(float(np.percentile([f["metrics"]["standard"]
                                           for f in report["frames"]], 5)), 5),
    }


def vmaf_v1_probe(picture: np.ndarray, pair: np.ndarray, order: list[int],
                  executable, threads=2) -> dict:
    """Test two VMAF v1 SDR models on a short fixed-reference flicker probe.

    The standalone Netflix CLI expects two seekable files. Keep the test
    bounded to 50 frames and write each 10-bit YUV frame directly to disk.
    """
    binary = shutil.which(str(executable))
    if not binary:
        raise FileNotFoundError(f"Could not find the Netflix VMAF CLI at {executable}")
    h, w = picture.shape
    height = 1080
    width = round(w * height / h / 2) * 2
    if not 320 <= width <= 1920 or len(order) != 50:
        raise ValueError("The VMAF v1 probe needs 50 pictures at 320..1920 pixels wide at 1080p")
    # Nearest-neighbour sampling at pixel centres. 160x120 becomes
    # 1440x1080 at exactly 9x, without simulated screen borders.
    rows = ((2 * np.arange(height) + 1) * h) // (2 * height)
    cols = ((2 * np.arange(width) + 1) * w) // (2 * width)
    lut = np.rint(64 + np.arange(256) * 876 / 255).astype("<u2")
    uv = np.full(height * width // 2, 512, "<u2").tobytes()

    def yuv(frame):
        return lut[frame[rows[:, None], cols]].tobytes() + uv

    with TemporaryDirectory(prefix="badboy-vmaf1-") as folder:
        root = Path(folder)
        ref = yuv(picture)
        phases = [yuv(p) for p in pair]
        with (root / "ref.yuv").open("wb") as a, (root / "test.yuv").open("wb") as b:
            for phase in order:
                a.write(ref)
                b.write(phases[phase])
        args = [str(Path(binary).resolve()), "-r", "ref.yuv", "-d", "test.yuv",
                "-w", str(width), "-h", str(height), "-p", "420", "-b", "10",
                "--threads", str(threads), "--json", "-o", "log.json", "-q"]
        # CAMBI rejects the original 160x120 as enc_width/enc_height.
        # Keep its defaults at the dimensions supplied to the metric.
        models = ("vmaf_v1.0.16_3d0h", "vmaf_v1.0.16_5d0h")
        for name in models:
            args += ["-m", f"version={name}:name={name}"]
        proc = subprocess.run(args, cwd=folder, capture_output=True)
        warnings = proc.stderr.decode("utf-8", "replace").strip()
        if proc.returncode:
            raise RuntimeError(f"VMAF v1 CLI exited with code {proc.returncode}. "
                               f"Check the v1 models.\n{warnings[-1200:]}")
        report = json.loads((root / "log.json").read_text(encoding="utf-8"))
    if len(report["frames"]) != len(order):
        raise RuntimeError("VMAF v1 returned a different number of pictures")
    return {
        "libvmaf": report["version"], "size": [width, height], "frames": len(order),
        "bit_depth": 10, "scale": "nearest", "cambi_dimensions": "scaled",
        "mean": {k: report["pooled_metrics"][k]["mean"] for k in models},
        "warnings": list(dict.fromkeys(warnings.splitlines()))[:3],
    }
