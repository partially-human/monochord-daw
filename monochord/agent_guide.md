# Monochord agent guide

Write `song.py` in small diffs: **the script is the source of truth**; same script & seed (`use_random_seed(seed)`) give identical audio.

## Workflow

```
monochord inspect --json # project MIDI, audio, samples
monochord check song.py --json # <1 s: errors, threads, sections
monochord check song.py --audio --json # + peaks, thread levels
monochord render song.py -o render/song.wav --stems render/stems --json # WAV, stems, LUFS
monochord api --name <symbol> # params, units, example
monochord guide <topic> # sounds, expressive, groove, theory, sounddesign, midi, suite, suggest
```

Run `check` on edits, `check --audio` to mix, `render` when ready.
When asked to *"make a suggestion..."* / `monochord-suggest` (`<= 20 s` passage) or *"implement the approved suggestions"*, run `monochord guide suggest` (do not edit `song.py` during proposals).

## Template

```python
from monochord import *

with run_track("render/song.wav", play_after=False, midi="render/song.mid"):
    use_bpm(100)

    @in_thread(name="drums")
    def drums():
        for _ in range(48):
            sample("kick", amp=0.5)
            sleep(1)

    @in_thread(name="bass")
    def bass():
        use_synth("saw")
        for _ in range(96):
            play(choose(["C2", "C2", "G1", "A1"]), release=0.4, cutoff=95, amp=0.3)
            sleep(0.5)

    with section("intro", bars=4):
        with fx("reverb", room=0.8, mix=0.4):
            play(chord("C4", "minor7"), sustain=bars(3), release=1, amp=0.08)

    with section("groove", bars=8):
        with fx("echo", phase=0.75, decay=3):
            for n in scale("C4", "minor_pentatonic", num_octaves=1):
                play(n, release=0.2, amp=0.3)
                sleep(0.5)
```

Keep `play_after=False` (`True` blocks). `midi=`: `monochord guide midi`; `length=bars(N), tail="keep"|"fade"|"cut"`: `monochord guide suite`.

## Reusable sections

```python
def pattern(n=4, root="C2", hat=False):
    for _ in range(n * 4):
        sample("kick", amp=0.5)
        if hat:
            sample("hat_open", amp=0.25)
        play(root, release=0.2, amp=0.3)
        sleep(1)

for name, root, hat in [("intro", "C2", False), ("verse", "E2", True), ("outro", "C2", False)]:
    with section(name, bars=2):
        pattern(2, root, hat)
```

## Essential rules

- **Time is in beats**: `sleep`, `sustain`, `release`, `fx(decay=...)`. `bars(N)` uses `use_time_signature(6)` (6/4: `bars(1)==6.0`; 6/8: `use_time_signature(6, 8)`, `bars(1)==3.0`). `beat()` = current beat (`assert beat() == 240`).
- **`play()` and `sample()` don't advance time**; `sleep()` does. `Voice` advances by `dur`: `lead = Voice("lead", synth="saw", amp=0.5); lead.play("C4", dur=1.0)`.
- **Threads vs sections**: threads start where defined; `with section("name", bars=N):` marks & advances time (raises `ValueError` on overruns).
- **Stems**: 1 stem/thread (`Voice("lead")` doesn't set stem; wrap in `@in_thread(name="lead")`). Reuse names (`drums`, `bass`, `pad`, `lead`, `fx`).
- **Tempo**: threads follow `use_bpm()`/`tempo_map`; call `use_bpm()` in thread for poly-tempo.
- **Amp budget**: voices sum pre-limiter; keep sum ≤ 0.85 (drums 0.8, bass 0.6, lead 0.4, pad 0.3 **total**). Chords: 1 voice/note (`play(chord(...), amp=0.3/4)`). `dynamics()`/`crescendo()` scales `amp`.
- **Shared FX**: `with bus("verb", fx=fx("reverb", room=0.8), send=0.3):` (or `fx("convolve", ir="hall.wav")`) routes to `stem_verb.wav`; `bus(..., amp=[(beat, 0)])` cuts tails. Chain: `fx=[fx("echo"), fx("reverb")]`.
- **Put `with fx(...)` outside loops**, not per note. `fx("eq")` freqs in Hz; `fx("compressor", threshold_db=-18, ratio=4, attack=0.01, release=0.1)` `attack`/`release` in **seconds** (`limit=True` ignores `ratio`). `run_track` has a master limiter; skip master compressor/distortion.
- **Submodules** (not in `from monochord import *`):
  - `from monochord.theory import ToneRow, tuplet, play_tuplet, register_scale`
  - `from monochord.core.midi import read_midi, write_midi, MidiNote, MidiTrack`
- **Pitch**: `"C4"`, `"Eb3"`, MIDI (`60`, `60.5`), `chord("C4", "m7")`, `scale("D3", "dorian")`, `play_hz(freq)`.

## Synthesis and `play()` parameters

| Parameter | Default | Description |
|---|---|---|
| `note` | *(required)* | MIDI, name, chord, `[(beat, note), ...]`; fractional = microtones. |
| `amp` | `0.8` | Linear or `[(beat, amp), ...]`; scaled by `dynamics()`. |
| `pan` | `0.0` | -1..+1 (L..R) or `[(beat, pan), ...]`. |
| `attack` | `0.0` | Beats to peak. |
| `decay` | `0.0` | Beats to `sustain_level`. |
| `sustain` | `0.0` | Beats at `sustain_level`. |
| `release` | `1.0` | Beats to 0. |
| `sustain_level` | `1.0` | Sustain level (0–1). |
| `cutoff` | `None` | Low-pass: `< 135` MIDI (`cutoff=110` ≈ 4.7 kHz, not 110 Hz; `fx` `20–135` warns), `≥ 135` Hz, `"110hz"`, note, or `[(beat, c), ...]`. |
| `cutoff_peak` | `None` | Filter env start (-> `cutoff`). |
| `cutoff_decay` | `0.5` | Filter decay beats. |
| `res` | `0.0` | Resonance (0–1). |
| `send` | `None` | `bus(...)` send (0–1). |
| `detune_cents` | `0.0` | Pitch offset (cents). |
| `slide` | `None` | Glide in semitones or to note. |
| `target_note` | `None` | Glide target note. |
| `slide_dur` | `0.0` | Glide beats (0 = full). |
| `vibrato_rate` | `0.0` | Hz (4–7 vocal). |
| `vibrato_depth` | `0.0` | Semitones (0.2–0.6). |
| `vibrato_delay` | `0.0` | Pre-vibrato beats. |
| `vibrato_onset` | `0.0` | Vibrato ramp beats. |
| `noise` | `0.0` | Attack noise (0–1); `noise_cutoff`. |
| `body` | `None` | `"violin"|"viola"|"cello"|"guitar"|"oud"|"horn"|"flute"|"voice"`. |
| `synth` | `None` | Synth override. |

### Native Synths
- **`sine`**: sub-bass, flutes, whistles.
- **`tri`**: mellow leads, woodwinds.
- **`saw`**: brass, strings, acid bass.
- **`square`** / **`pulse`** (`pulse_width`): hollow reeds, clavinet, chiptune.
- **`dsaw`** (`detune` cents): chorused pads, Reese bass.
- **`fm`** (`mod_ratio`, `mod_index`, `mod_index_peak`, `mod_decay`): EPs, bells, mallets, slap bass.
- **`additive`** / **`modal`** (`partials`, `ratios`, `inharmonicity`, `partial_decay`): organs, mallets, bells, chimes.
- **`piano`** (`brightness`): acoustic piano.
- **`pluck`** (`pluck_decay` s, `damp`): plucks, harp, oud, guitar (glides & vibrato).
- **`formant`** (`vowel="a"|"e"|"i"|"o"|"u"` or `[(beat, v), ...]`, `target_vowel`, `vowel_dur` beats): sung vowels, choir (`attack` ≥ 0.04).
- **`noise`** / **`pink_noise`**: percussion transients, shakers, wind, risers.

Callables sample at onset; `[(beat, val), ...]` on `note`, `amp`, `pan`, `cutoff`, `vowel`, `bus(amp=...)`, or `fx(...)` moves mid-note. Pick timbres and scales from the brief; `pluck` and `formant` are not defaults. Run `monochord guide sounds` for 16 recipes.
*(Samples: `kick snare clap hat_closed hat_open cymbal tom cowbell loop_amen loop_breakbeat`, `samples/*.wav`, or `sample_instrument("piano/", note, loop=False)`.)*

## Reading the report

- Keys: `ok`, `tracks` (not `results`), `warnings`, `info`, `errors`, `stdout`, `script`, `estimated_render_seconds` (`seed` in `render`). Top-level `warnings`/`info` already contains every `tracks[*].warnings` (don't concatenate). Fix all `warnings`.
- `pre_limiter_peak` > 1.0 sets `suggested_gain_reduction_db`: pass to `run_track(gain_db=...)` or lower amps.
- `peak_db` (`true_peak_db` dBTP) target -3 to -1 dBFS; `lufs` -16 to -10. Track/sections report `lufs`, `loudness_range_lu`, `climax_headroom_db`, `gain_reduction_db` (`max`/`mean`, `fx("compressor")` only, not the master limiter; also `buses`), `distortion_db` (`max`/`mean` dB rel. to output; also `buses`), `pre_limiter_peak`, `max_polyphony`, `mean_polyphony`, `max_onsets_10ms` (`groove(jitter=...)`). Section `lufs` = arc; don't flatten.
- Thread/stem `peak`/`rms_db`, `centroid_hz`, `crest_db` are post-insert chain (`check --audio`, `render`, `--stems`; stems + send buses sum to master excl. limiter/nonlinear FX): trust over `max_amp_arg`.
