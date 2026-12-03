# Multi-movement suite guide

For multi-movement suites, albums, or long-form works split across subagents, keep one shared `palette.py` at the suite root and one subfolder per movement.

## Suite layout

```
suite_root/
  palette.py              # shared motifs, scales, instrument recipes, reverb bus
  mvt1_prelude/
    song.py               # imports `from palette import ...`
    render/song.wav
  mvt2_scherzo/
    song.py
    render/song.wav
  mvt3_finale/
    song.py
    render/song.wav
  suite.wav               # stitched full-suite render
```

Initialize all movement folders in one command from `suite_root/`:

```
monochord init mvt1_prelude mvt2_scherzo mvt3_finale
```

When `monochord check`, `monochord render`, or `monochord run` executes `mvt1_prelude/song.py`, Monochord automatically adds the parent directory (`suite_root/`) to `sys.path` whenever `../palette.py` exists. Every movement script can write `from palette import ...` directly, whether run from `suite_root/` or from inside the movement directory.
Relative paths in `run_track("render/song.wav", midi="render/song.mid")` resolve relative to the script's folder, while CLI `-o` and `--stems` resolve relative to the cwd.

## Shared palette (`palette.py`)

Put shared musical DNA—motifs, scale degrees, calibrated instrument functions, and the shared room reverb bus—in `palette.py` so movements sound like the same ensemble in the same hall.
A suite should share a recognizable **theme** (a concrete melodic phrase and rhythmic contour that returns and transforms across movements), not only tuning cells and instruments:

```python
# palette.py
from monochord import *

# 1. Shared motifs (semitone offsets or note cells) and harmonic home
MOTIF_CELL = [0, 2, 3, 7, 5]
SUITE_HOME = "D3"

# 2. Shared acoustic space so every movement sits in the same hall
def hall_bus(send=0.28):
    return bus("hall", fx=fx("reverb", room=0.82, damp=0.45, mix=1.0), send=send)

# 3. Calibrated instrument recipes shared across movements
def play_solo_reed(note, dur=1.0, amp=0.32, **kwargs):
    defaults = dict(
        synth="saw",
        attack=min(0.08, dur * 0.25),
        sustain=max(0.0, dur * 0.65),
        release=max(0.15, dur * 0.35),
        cutoff=1600,
        res=0.2,
        noise=0.04,
        body="flute",
        vibrato_rate=5.2,
        vibrato_depth=0.2,
        vibrato_delay=0.25,
        amp=amp,
    )
    play(note, **{**defaults, **kwargs})

def play_warm_pad(notes, dur=4.0, amp=0.07, **kwargs):
    defaults = dict(
        synth="dsaw",
        detune=10.0,
        attack=min(0.8, dur * 0.25),
        sustain=max(0.0, dur * 0.6),
        release=max(1.2, dur * 0.4),
        cutoff=1100,
        amp=amp,
    )
    play(notes, **{**defaults, **kwargs})
```

A per-note `send=` on `play()` or `sample()` (or `@in_thread(..., send=...)`) overrides the enclosing `bus(send=...)` default (e.g. `send=0` keeps a dry bass or kick out of `hall_bus()`). To share a real recorded hall or impulse response across movements, pass `fx=fx("convolve", ir="hall.wav")` to `bus("hall", ...)`.

`monochord check`, `monochord render`, and `run_track()` each create a fresh `Session`, so calling `use_sample_dir()` at `palette.py` import time adds the folder to a session that is discarded before the movement runs. For suite-wide samples or `sample_instrument()` folders in `suite_root/samples/`, pass an absolute path resolved from `palette.py` (e.g. `os.path.join(os.path.dirname(__file__), 'samples')` or `os.path.join(os.path.dirname(__file__), 'samples', 'piano')`), or call `use_sample_dir()` inside `run_track`.

## Movement scripts and exact length (`run_track(length=..., tail=...)`)

Reverb and release tails add 3–5 s past the end of a movement's musical timeline. Pass `length` (in beats, or `length=bars(N)`, which resolves against `use_time_signature(...)` called inside the `run_track` block—never call `use_time_signature()` before `run_track`) and `tail` to `run_track()` to control how the movement ends:

- `tail="keep"` *(default)*: renders the full reverb/release tail past `length` beats. `timeline_seconds` reports the exact `length` in seconds while `duration_seconds` includes the decaying tail. Use `"keep"` when movements connect *attacca* via `monochord stitch`. Keep every note's gate (`attack + decay + sustain`) plus any `groove(jitter=...)` onset offset within `length`—only `release` and FX tails should extend past the boundary.
- `tail="fade"`: trims the output to `length` beats and fades over `min(1.5 s, 25 % of the track)` ending at the boundary. Use `"fade"` when a movement should end cleanly on its final bar without extra tail duration.
- `tail="cut"`: hard-cuts at `length` beats with a 5 ms anti-click ramp.

```python
# mvt1_prelude/song.py
from monochord import *
from palette import MOTIF_CELL, SUITE_HOME, hall_bus, play_solo_reed, play_warm_pad

with run_track(
    "render/song.wav",
    play_after=False,
    midi="render/song.mid",
    length=bars(4),
    tail="keep",
):
    use_bpm(96)
    use_time_signature(3, 4)  # length=bars(4) resolves to 12 beats
    with hall_bus(send=0.3):
        @in_thread(name="pad")
        def pad():
            for root in [SUITE_HOME, transpose(SUITE_HOME, 5)]:
                play_warm_pad(chord(root, "minor7"), dur=bars(2), amp=0.06)
                sleep(bars(2))

        @in_thread(name="lead")
        def lead():
            base = note_to_midi("D4")
            for _ in range(2):
                for step in MOTIF_CELL:
                    play_solo_reed(base + step, dur=0.75, amp=0.28)
                    sleep(1.0)
                sleep(1.0)

        with section("prelude", bars=4):
            sleep(bars(4))
```

Microtonal MIDI export (`midi="render/song.mid"` or `write_midi()`) already rotates channels per pitch bend across channels 0–8 and 10–15—no `mpe=True` flag is needed.

## Stitching movements (`monochord stitch`)

Once each movement is rendered, stitch them into a single suite WAV and inspect the per-movement loudness report:

```
monochord stitch mvt1_prelude/render/song.wav mvt2_scherzo/render/song.wav mvt3_finale/render/song.wav -o suite.wav --json
```

How `monochord stitch` works:
- **Timeline-exact attacca overlap (`--overlap auto`, default)**: `monochord render` and `run_track` embed `timeline_seconds` inside each rendered WAV. `monochord stitch` places movement `N+1`'s downbeat at movement `N`'s `timeline_seconds` end, so only the post-timeline tail (`tail="keep"`) overlaps into the next movement. Five movements with `390, 390, 330, 300, 390 s` timelines stitch to an exact `1800 s` suite timeline. External WAVs without `timeline_seconds` metadata fall back to decaying-tail detection.
- **Fixed, zero, or per-transition overlap (`--overlap SPEC`)**: Pass `--overlap 2.0` to force a 2.0 s overlap on every transition, `--overlap 0` to concatenate movements end-to-end, or a comma-separated list with one value per seam (`--overlap auto,auto,0,auto` for 5 movements) to mix *attacca* seams with clean pauses.
- **Inter-track silence gaps (`--gap SPEC`)**: Pass `--gap 1.5` (or `--overlap 0 --gap 1.5 --json` for a multi-track album preview and per-track `lufs_spread_db` level check) to insert 1.5 s of digital silence between files, or a comma-separated per-transition list (`--gap 0,2.0,0` for 4 movements) to mix *attacca* transitions (`0`) with silent pauses (`2.0` s). A positive gap disables auto-overlap on that transition; combining a positive `--overlap` and a positive `--gap` on the same transition raises an error.
- **Loudness continuity (`lufs_spread_db`)**: Reports `lufs`, `rms_db`, `peak_db`, `true_peak_db`, `timeline_seconds`, `overlap_seconds`, and `gap_seconds` for each movement plus `lufs_min`, `lufs_max`, and `lufs_spread_db` across the suite.
  - Verify that loudness differences between movements match your intended dynamic arc (for example, a quiet adagio between louder outer movements) rather than chasing a fixed spread.
  - To nudge a movement's overall level without rebalancing individual threads, set `run_track(..., gain_db=...)` in that movement's `song.py` and re-render before stitching.
  - For mono deliverables (`run_track(..., channels=1)` or `monochord render --mono`), Monochord sums `(L + R) / 2` after the soft limiter, writes 1-channel WAVs for master and stems, reports pre-folddown `stereo_correlation`, and reports BS.1770 mono LUFS (`3.0 LU` lower than dual-mono stereo because 1 channel is counted once, noted in `lufs_note`). `monochord stitch` preserves 1-channel mono output when all input WAVs are mono.
  - For 24-bit or 32-bit float deliverables, pass `--format pcm24` or `--format float32` to `monochord render` (default `pcm16` uses deterministic TPDF dither); `monochord stitch` preserves `pcm24` or `float32` when all input movement WAVs share that format.

## Suite orchestrator workflow

1. **Initialize**: Create the movement directories (`monochord init mvt1_... mvt2_... mvt3_...`) and write `palette.py` at the suite root.
2. **Plan the arc**: Define each movement's tempo, meter, key center, form, beat length (`length=bars(N)`), dynamic role, and transition type (`tail="keep"` for attacca, `tail="fade"` for a clean pause).
3. **Compose & check**: Have each movement script import `from palette import ...`. Run `monochord check mvtN/song.py --audio --json` to verify `timeline_seconds`, `duration_seconds`, `pre_limiter_peak`, and stem balance.
4. **Render movements**: Run `monochord render mvtN/song.py --stems mvtN/stems --json` for each movement.
5. **Stitch & balance**: Run `monochord stitch mvt1/render/song.wav mvt2/render/song.wav ... -o suite.wav --json` and `monochord compare mvt2/render/song.wav mvt1/render/song.wav --mix --json`. Spectrum differences between genres and movements of different instrumentation are expected; brightness comes from the instrument and its filter or EQ (`cutoff`, `fx("eq")`), not from added sine partials, and per-section `lufs` should follow the musical arc rather than flattening sections to match a reference.
