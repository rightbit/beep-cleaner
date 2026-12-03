# beep-cleaner

Mute every occurrence of a known sound in an audio recording **without changing its length**.

Give it a long recording (e.g. an MP3 with a beep before/after each speaking part) and a short clip of the exact beep. It finds each beep and replaces it with silence in place, so every timestamp in the output lines up with the original.

## Setup

Requires Python 3.10+. No ffmpeg needed (MP3 is read and written via `soundfile`/libsndfile).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Usage

```bash
.venv/bin/python beep-cleaner.py RECORDING BEEP [options]
```

- `RECORDING` – the audio file containing beeps (mp3, wav, flac, …)
- `BEEP` – a short audio file containing just the beep

The result is written next to the input as `<name>_muted.<ext>` (same format; MP3s keep the input's bitrate).

Example:

```bash
.venv/bin/python beep-cleaner.py samples/recording.mp3 samples/beep.wav
```

```
Loading recording.mp3 (02:26:19.440, 48000 Hz, 1 ch)...
Beep template: 54.4 ms
Searching for beeps...
Found 163 beep(s) at threshold 0.6:
  00:00:05.380  score=0.990
  ...
Writing recording_muted.mp3 (MP3, 128 kbps)...
Done. Input 02:26:19.440 -> output 02:26:19.440
```

### Options

| Option | Default | Description |
| --- | --- | --- |
| `-o, --output PATH` | `<input>_muted.<ext>` | Output file |
| `--threshold` | `0.6` | Shape-match score (0–1) required to count as a beep. Raise it if speech is being muted; lower it if beeps are missed. |
| `--min-gain` | `0.25` | Minimum beep loudness relative to the beep file (1.0 = same volume). Filters out faint noise that happens to resemble the beep. |
| `--pad-ms` | `10` | Extra silence added on each side of a beep |
| `--fade-ms` | `2` | Fade at the edges of each muted region to avoid clicks |
| `--bitrate KBPS` | same as input | MP3 output bitrate |
| `--dry-run` | | Only list detected beeps; write nothing |
| `--report FILE.csv` | | Save detected beep timestamps and scores to CSV |

### Tips

- **Tune first:** run with `--dry-run --report beeps.csv` and check the scores. Clean beeps score ~0.95–1.0; beeps with someone talking over them score lower (~0.7–0.9).
- **Multiple beep sounds:** run once per beep, feeding the first `_muted` output into the next run.
- **MP3 output is re-encoded**, so it's one lossy generation removed from the original. Write to `.wav` with `-o` (e.g. `-o out.wav`) for no extra loss.

## How it works

1. The beep clip is slid along the recording using FFT-based normalized cross-correlation (a matched filter), giving a 0–1 shape-similarity score at every sample. This is done in 60-second chunks so multi-hour files stay memory-friendly.
2. Matches quieter than `--min-gain` are discarded, since normalized correlation ignores loudness.
3. Peaks above `--threshold` are taken as beep positions.
4. Each beep (plus padding) is multiplied to zero with short fades — samples are silenced, never removed, so the length is identical.

The `samples/` folder is for your local audio files and is git-ignored.
