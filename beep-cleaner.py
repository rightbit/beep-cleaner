#!/usr/bin/env python3
"""Beepr: find every occurrence of a known beep in an audio file and mute it.

The beep is replaced with silence in place, so the output has exactly the
same number of samples (and therefore the same length/timing) as the input.

Usage:
    python beep-cleaner.py INPUT BEEP [-o OUTPUT] [--threshold 0.6] [--min-gain 0.25] [--pad-ms 10]
                    [--fade-ms 2] [--bitrate KBPS] [--dry-run] [--report beeps.csv]
"""

from __future__ import annotations

import argparse
import csv
import sys
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, find_peaks, resample_poly

CHUNK_SECONDS = 60


def load_mono_template(path: Path, target_sr: int) -> np.ndarray:
    beep, sr = sf.read(str(path), dtype="float64", always_2d=True)
    beep = beep.mean(axis=1)
    if sr != target_sr:
        g = gcd(sr, target_sr)
        beep = resample_poly(beep, target_sr // g, sr // g)
    if not np.any(beep):
        sys.exit(f"error: beep file {path} is silent")
    return beep


def match_scores(x: np.ndarray, template: np.ndarray, chunk: int, min_gain: float) -> np.ndarray:
    """Normalized cross-correlation of template against x (mode='valid').

    score[i] = <x[i:i+L], t> / (||x[i:i+L]|| * ||t||), in [-1, 1].
    Normalized correlation ignores loudness, so faint noise can "look like" the
    beep. Positions where the best-fit level of the template (<x, t> / <t, t>,
    i.e. 1.0 = same volume as the beep file) is below min_gain get score 0.
    Computed in overlapping chunks to keep FFT sizes and memory bounded.
    """
    L = len(template)
    n_out = len(x) - L + 1
    if n_out <= 0:
        return np.zeros(0)
    t_rev = template[::-1]
    t_norm = np.linalg.norm(template)
    out = np.empty(n_out, dtype=np.float32)

    for start in range(0, n_out, chunk):
        stop = min(start + chunk, n_out)
        seg = x[start : stop + L - 1].astype(np.float64)
        num = fftconvolve(seg, t_rev, mode="valid")
        csum = np.concatenate(([0.0], np.cumsum(seg * seg)))
        energy = csum[L:] - csum[:-L]
        energy = np.maximum(energy, 0.0)  # cumsum rounding can go slightly negative
        den = np.sqrt(energy) * t_norm
        score = np.zeros_like(num)
        ok = den > 1e-6 * t_norm  # ignore digital silence
        score[ok] = num[ok] / den[ok]
        score[num / (t_norm * t_norm) < min_gain] = 0.0
        out[start:stop] = score
    return out


def detect(x_mono: np.ndarray, template: np.ndarray, sr: int, threshold: float, min_gain: float):
    score = match_scores(x_mono, template, CHUNK_SECONDS * sr, min_gain)
    peaks, props = find_peaks(score, height=threshold, distance=len(template))
    return peaks, props["peak_heights"]


def mute(audio: np.ndarray, starts: np.ndarray, length: int, pad: int, fade: int) -> None:
    """Zero out [start-pad, start+length+pad) in all channels, with short fades."""
    n = audio.shape[0]
    gain = np.ones(n, dtype=np.float32)
    for s in starts:
        a = max(0, s - pad)
        b = min(n, s + length + pad)
        gain[a:b] = 0.0
        if fade > 0:
            # fade-out before the muted region
            fa = max(0, a - fade)
            if a > fa:
                ramp = np.linspace(1.0, 0.0, a - fa + 1, dtype=np.float32)[:-1]
                gain[fa:a] = np.minimum(gain[fa:a], ramp)
            # fade-in after the muted region
            fb = min(n, b + fade)
            if fb > b:
                ramp = np.linspace(0.0, 1.0, fb - b + 1, dtype=np.float32)[1:]
                gain[b:fb] = np.minimum(gain[b:fb], ramp)
    audio *= gain[:, None]


MP3_BITRATES = [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]


def mp3_write_options(input_path: Path, duration: float, kbps: int | None) -> dict:
    """Constant-bitrate options for libsndfile's MP3 encoder.

    Without a requested bitrate, estimate the input's from file size / duration
    and snap to the nearest standard MP3 bitrate, so output quality matches.
    """
    if kbps is None:
        est = input_path.stat().st_size * 8 / max(duration, 1e-9) / 1000
        kbps = min(MP3_BITRATES, key=lambda b: abs(b - est))
    # libsndfile maps compression_level 0..1 linearly onto 320..32 kbps
    level = min(1.0, max(0.0, (320 - kbps) / 288))
    return {"bitrate_mode": "CONSTANT", "compression_level": level}, kbps


def fmt_time(seconds: float) -> str:
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def main() -> None:
    p = argparse.ArgumentParser(description="Mute every occurrence of a beep without changing audio length.")
    p.add_argument("input", type=Path, help="audio file containing beeps (mp3, wav, flac, ...)")
    p.add_argument("beep", type=Path, help="audio file containing just the beep")
    p.add_argument("-o", "--output", type=Path, help="output file (default: <input>_muted.<ext>)")
    p.add_argument("--threshold", type=float, default=0.6,
                   help="shape match score 0-1 required to count as a beep (default 0.6)")
    p.add_argument("--min-gain", type=float, default=0.25,
                   help="minimum beep volume relative to the beep file, 1.0 = same (default 0.25)")
    p.add_argument("--pad-ms", type=float, default=10.0,
                   help="extra silence on each side of a beep, in ms (default 10)")
    p.add_argument("--fade-ms", type=float, default=2.0,
                   help="fade length at mute edges to avoid clicks, in ms (default 2)")
    p.add_argument("--bitrate", type=int,
                   help="MP3 output bitrate in kbps (default: same as input)")
    p.add_argument("--dry-run", action="store_true", help="only list detected beeps, write nothing")
    p.add_argument("--report", type=Path, help="write detected beeps to this CSV file")
    args = p.parse_args()

    info = sf.info(str(args.input))
    print(f"Loading {args.input.name} ({fmt_time(info.duration)}, {info.samplerate} Hz, {info.channels} ch)...")
    audio, sr = sf.read(str(args.input), dtype="float32", always_2d=True)
    n_in = audio.shape[0]

    template = load_mono_template(args.beep, sr)
    print(f"Beep template: {len(template) / sr * 1000:.1f} ms")

    x_mono = audio[:, 0] if audio.shape[1] == 1 else audio.mean(axis=1)
    print("Searching for beeps...")
    starts, scores = detect(x_mono, template, sr, args.threshold, args.min_gain)
    del x_mono

    print(f"Found {len(starts)} beep(s) at threshold {args.threshold}:")
    for s, sc in zip(starts, scores):
        print(f"  {fmt_time(s / sr)}  score={sc:.3f}")

    if args.report:
        with open(args.report, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "timestamp", "score"])
            for s, sc in zip(starts, scores):
                w.writerow([f"{s / sr:.4f}", fmt_time(s / sr), f"{sc:.4f}"])
        print(f"Report written to {args.report}")

    if args.dry_run:
        return

    pad = int(round(args.pad_ms / 1000 * sr))
    fade = int(round(args.fade_ms / 1000 * sr))
    mute(audio, starts, len(template), pad, fade)
    assert audio.shape[0] == n_in, "sample count changed"

    out = args.output or args.input.with_name(f"{args.input.stem}_muted{args.input.suffix}")
    extra = {}
    if info.format == "MP3":
        extra, kbps = mp3_write_options(args.input, info.duration, args.bitrate)
        print(f"Writing {out} (MP3, {kbps} kbps)...")
    else:
        print(f"Writing {out}...")
    sf.write(str(out), audio, sr, format=info.format, subtype=info.subtype, **extra)
    out_info = sf.info(str(out))
    print(f"Done. Input {fmt_time(info.duration)} -> output {fmt_time(out_info.duration)}")


if __name__ == "__main__":
    main()
