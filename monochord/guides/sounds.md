# Sound Palette & Instrument Recipes (`monochord guide sounds`)

Monochord shapes acoustic, electric, and electronic instruments from its native synths plus per-note filter envelopes (`cutoff_peak`, `cutoff_decay`, `res`), FM modulation envelopes (`mod_index_peak`, `mod_decay`), and partial control (`partials`, `inharmonicity`, `partial_decay`). Pick timbres that match the musical brief—no single synth is a default. Run `monochord audition` to audition native synths and these recipes interactively (or headless with `--list` / `--item` / `--all`).

## 16 Instrument Recipes Across Genres

Note on `cutoff` / `cutoff_peak` / `noise_cutoff` units: numbers `< 135` are MIDI note numbers (`cutoff=92` ≈ 1.66 kHz, `cutoff=110` ≈ 4.7 kHz—not 92 or 110 Hz); numbers `>= 135` are Hz (e.g. `noise_cutoff=2800`), or pass `"110hz"` / `"2.5khz"` for literal Hz at any frequency. `play()`/`sample()` cutoffs (including floats and LFOs) never warn; `monochord check` warns on bare numbers in `20–135` passed to `fx("lpf"|"hpf"|"bpf", cutoff=...)`. In `fx("eq")`, `low_freq`, `mid_freq`, and `high_freq` are always Hz.

```python
# 1. Acoustic Piano (unison strings, hammer transient, two-stage decay)
play("C4", synth="piano", brightness=0.55, sustain=0.5, release=1.5, amp=0.5)
sleep(0.5)

# 2. Rhodes / Electric Piano (2-op FM with bright tine transient decaying to warm body)
play("E4", synth="fm", mod_ratio=1.0, mod_index=0.6, mod_index_peak=2.8, mod_decay=0.18,
     decay=0.4, sustain_level=0.5, release=1.2, amp=0.45)
sleep(0.5)

# 3. Drawbar Organ (additive harmonic drawbars with instant key-click attack)
play(chord("C4", "major7"), synth="additive",
     partials=(1.0, 0.8, 0.9, 0.6, 0.0, 0.4, 0.0, 0.3), attack=0.01, sustain=1.2,
     release=0.08, amp=0.12)
sleep(0.5)

# 4. Upright Acoustic Bass (saw with woody pluck filter envelope and subtle finger vibrato)
play("C2", synth="saw", attack=0.01, release=0.8, cutoff=56, cutoff_peak=78,
     cutoff_decay=0.12, vibrato_rate=4.5, vibrato_depth=0.15, vibrato_delay=0.15,
     amp=0.6)
sleep(0.5)

# 5. 808 Sub Bass (sine with fast pitch-drop punch and long sub sustain)
play("C1", synth="sine", slide=-12, slide_dur=0.08, sustain=0.4, release=1.2, amp=0.75)
sleep(0.5)

# 6. Acid Bass / 303 (saw with high-resonance filter envelope snap)
play("C2", synth="saw", release=0.25, cutoff=52, cutoff_peak=108, cutoff_decay=0.14,
     res=0.75, amp=0.55)
sleep(0.5)

# 7. Brass Stab / Horn Section (saw chord with bright filter envelope blare)
play(chord("F3", "minor7"), synth="saw", attack=0.03, sustain=0.3, release=0.25,
     cutoff=74, cutoff_peak=104, cutoff_decay=0.2, res=0.2, amp=0.12)
sleep(0.5)

# 8. Warm Strings Pad (detuned dual-saw ensemble with slow bow attack)
play(chord("A3", "minor7"), synth="dsaw", detune=18, attack=0.6, sustain=1.5,
     release=1.5, cutoff=82, amp=0.08)
sleep(0.5)

# 9. Marimba / Wooden Mallet (hollow 1st + 4th overtone bar with fast upper-partial damping)
play("G4", synth="additive", partials=(1.0, 0.05, 0.02, 0.35), inharmonicity=0.002,
     partial_decay=6.0, release=0.45, amp=0.5)
sleep(0.5)

# 10. Tubular Bell / Metallic Chime (inharmonic 1:3.5 FM ratio with decaying strike brilliance)
play("C5", synth="fm", mod_ratio=3.5, mod_index=1.8, mod_index_peak=5.5, mod_decay=0.4,
     release=2.2, amp=0.35)
sleep(0.5)

# 11. Glass Harp / Bowed Crystal (slightly stretched partials with soft rubbed onset)
play("E5", synth="additive", partials=(1.0, 0.3, 0.15, 0.08), inharmonicity=0.0008,
     partial_decay=1.5, attack=0.35, sustain=0.8, release=1.5, amp=0.35)
sleep(0.5)

# 12. Acoustic Guitar / Harp Pluck (register-uniform Karplus-Strong string)
play("A3", synth="pluck", pluck_decay=2.8, release=1.5, amp=0.5)
sleep(0.5)

# 13. Flute / Woodwind (filtered triangle wave with soft breath attack and delayed vibrato)
play("D5", synth="tri", attack=0.08, sustain=0.8, release=0.3, cutoff=92,
     vibrato_rate=5.2, vibrato_depth=0.25, vibrato_delay=0.3, vibrato_onset=0.3, amp=0.4)
sleep(0.5)

# 14. Choir / Vocal Pad (formant vowel chord with gentle onset and natural vibrato)
play(chord("C4", "major"), synth="formant", vowel="o", attack=0.25, sustain=1.5,
     release=1.2, vibrato_rate=5.0, vibrato_depth=0.2, vibrato_delay=0.4, amp=0.1)
sleep(0.5)

# 15. Percussive Shaker / Brushed Hat (filtered pink-noise grain)
play("C4", synth="pink_noise", attack=0.005, release=0.08, cutoff=105, amp=0.25)
sleep(0.5)

# 16. Bowed Violin / Cello (saw through fixed violin body resonance with bow-rosin noise and delayed vibrato)
play("A4", synth="saw", body="violin", noise=0.08, noise_cutoff=2800, attack=0.18,
     sustain=1.0, release=0.4, cutoff=92, vibrato_rate=5.5, vibrato_depth=0.25,
     vibrato_delay=0.25, vibrato_onset=0.3, amp=0.45)
sleep(0.5)
```

## Piano Articulation Recipes

### Rolled Chords (Arpeggiated Strumming)
Offset chord notes by a small micro-sleep (`0.03`–`0.06` beats) so the chord blooms from bottom to top:

```python
for n in chord("C4", "major7"):
    play(n, synth="piano", sustain=0.8, release=1.2, amp=0.22)
    sleep(0.04)
```

### Sustain Pedal Phrase
Hold notes through a shared pedal-up beat (`pedal_end`) by setting each note's `release = pedal_end - onset_b`:

```python
pedal_end = 4.0
for onset_b, n in [(0.0, "C3"), (0.5, "G3"), (1.0, "E4"), (1.5, "G4"), (2.0, "B4")]:
    play(n, synth="piano", release=pedal_end - onset_b, amp=0.3)
    sleep(0.5)
```

## Acoustic Instrument Synthesis Primitives

- **Fixed body resonance (`body=...` or `fx("body", profile=...)`)**: Passes the source through a fixed-frequency resonator bank (`"violin"`, `"viola"`, `"cello"`, `"guitar"`, `"oud"`, `"horn"`, `"flute"`, `"voice"`) that does not track pitch—so vibrato and slides sweep overtones across fixed body peaks for natural amplitude modulation.
- **Excitation noise (`noise=0.0..1.0`, `noise_cutoff=...`)**: Mixes attack-shaped breath, bow rosin, or lip-blat noise into any synth before the body filter.
- **Formant vowel morphing (`target_vowel`, `vowel_dur`)**: Smoothly interpolates F1–F3 on `synth="formant"` for diphthongs and choir phrasing (`vowel="a", target_vowel="i", vowel_dur=1.5`).
- **Modal / arbitrary partial ratios (`ratios`, per-partial `partial_decay`)**: `synth="additive"` accepts non-integer frequency multipliers (`ratios=(1.0, 2.76, 5.40)`) and a tuple of decay rates (`partial_decay=(0.8, 3.5, 9.0)`). Note: `inharmonicity` ($B$) stretches each partial by `ratio = ratios[k] * sqrt(1 + B * ratios[k]^2)`, so passing already-stretched measured `ratios` together with `inharmonicity > 0` stretches them twice—use either measured `ratios` with `inharmonicity=0` or harmonic `ratios` with `inharmonicity` (`monochord compare --fit additive` emits `inharmonicity`, not `ratios`).
- **Plucked string slides & vibrato**: `synth="pluck"` supports `target_note`, `slide`, `slide_dur`, and `vibrato_*` via a fractional-delay Karplus-Strong loop (guitar bends, oud slides, koto/guzheng pitch inflections).
- **Multi-sample instrument (`sample_instrument("piano/", note, ...)`)**: Maps a directory of pitched WAVs (filenames carrying note names like `C4.wav`, `F#3_mf.wav`, `60_v2.wav`, velocity subfolders `pp/C4.wav`, or a single auto-detected region-list `.json` manifest inside the folder), a `.json` region list path, or a list of region dicts (`{"file": str, "root": float MIDI, "velocity": "pp".."ff" | 1..127, "release": bool, "loop_start": s, "loop_end": s}`) to the nearest root sample with automatic rate shifting (fractional `root` offsets drive both rate shift and the `> 3.5` semitone warning) and velocity layer selection (`v1`..`vN`, `pp`..`ff`, or MIDI `1..127`). Key rules and defaults:
  - **`velocity=None` derives the layer from `amp`** (pre-bus), so polyphonic parts at `amp < 0.35` (e.g. a 6–12 voice texture at `amp=0.10`) never reach `mf`/`f`. Pass `velocity=` explicitly: numeric values (`0.0..1.0` or MIDI `1..127`) equal-power crossfade between the two nearest velocity layers, while string labels (`"pp"`..`"ff"`, e.g. `"mf"`) select the nearest layer without crossfading.
  - **Damper release samples (`rel1`..`rel88`, `<note>_rel`, `release=True` region entries, or `release_folder=`)**: Triggered automatically at note-off, scaled by `release_amp` (`>= 0.0`, typical `0.0..0.3`, default `0.08`; `0` or `None` disables) and the note's measured level at release (the loop body when looping, or the decayed sample level when `loop=False`). Pass `pedal=[(down_beat, up_beat), ...]` to extend `sustain` until pedal-up.
  - **`normalize=True` normalizes each folder on its own**, so its loudest layer hits the full active-RMS target (`0.35`, `-9.1 dBFS`, peak-capped at `0.95`, scaling lower layers `p < mf < f` relative to that folder's loudest layer): an una-corda folder holding only `pp`/`p` ends up louder than the main folder's `f`. Use `normalize=False` (default) to keep a library's recorded levels across folders.
  - **`loop=None` means `loop=True`**, which loops sustained notes across explicit/per-region loop points, WAV `smpl` loop points, or an automatic zero-crossing crossfade loop—looping the decaying tail of an unlooped one-shot. Use `loop=False` for piano, plucks, and percussion.
  - **Explicit sustain loop window (`loop_start`, `loop_end`, `loop_crossfade`) & time-string bounds (`start`, `finish`)**: Pass `loop_start` and/or `loop_end` in **seconds of the source sample** to override per-region, auto-detected, or WAV `smpl` loop points when `loop=True` on `sample()` or default `loop=None` / `loop=True` on `sample_instrument()` (conflicts with `loop=False`; omitting one bound defaults to the active slice start/end). `start` and `finish` default to `0.0..1.0` file fractions and also accept time strings like `"0.5s"`, `"1.711s"`, or `"500ms"` (validated in frames against `loop_start`/`loop_end`, so `start="1.711s", loop_start=1.711` is exact). Equal-power `loop_crossfade` (default `0.065` s) smooths wrap boundaries while keeping pitch curves (`note=[(beat, pitch), ...]`) and `amp` breakpoint envelopes continuous across loop wraps.
  `monochord inspect` summarizes note-named instrument folders and `.json` region lists (note range, gaps, velocity layers, release samples, active RMS per region/layer with `> 12 dB` spread warnings, shortest sample), and `monochord check` warns when a note is played more than 3.5 semitones from the nearest sample.

```python
# Diphthong choir morph ("o" -> "a") + oud slide + modal bar
play("E4", synth="formant", vowel="o", target_vowel="a", vowel_dur=1.5, sustain=1.0, release=0.8, amp=0.35)
play("D3", synth="pluck", target_note="E3", slide_dur=0.25, body="oud", release=1.2, amp=0.45)
play("A4", synth="additive", partials=(1.0, 0.45, 0.25), ratios=(1.0, 2.756, 5.404),
     partial_decay=(1.2, 4.0, 8.5), release=1.0, amp=0.4)
# Multi-sample instrument folder in samples/piano/ (e.g. C3.wav, G3.wav, C4_pp.wav, C4_ff.wav):
# sample_instrument("piano/", "E4", velocity="mf", loop=False, release=1.5, amp=0.45)
```

```python
# Explicit sustain loop window (seconds of source sample) with equal-power crossfade and continuous amp swell:
sample("loop_amen", loop=True, loop_start=0.2, loop_end=1.2, loop_crossfade=0.05,
       sustain=4, release=0.5, amp=[(0, 0.2), (2, 0.45), (4, 0.2)])
sleep(4.5)
# On a multi-sample instrument, pitch curves and amp envelopes stay continuous across explicit loop wraps:
# sample_instrument("strings/", [(0, "A4"), (4, "B4")], loop_start=0.4, loop_end=1.8,
#                   loop_crossfade=0.08, sustain=4, release=0.6, amp=[(0, 0.2), (2, 0.5), (4, 0.3)])
```

```python
# Region lists in palette.py (custom library naming + fractional root) & round-robin via ring().tick():
def build_rr(files, roots):
    return [{"file": f, "root": r, "velocity": "mf"} for f, r in zip(files, roots)]
rr_a = build_rr(["tom.wav", "cymbal.wav"], [59.85, 67.0])
rr_b = build_rr(["tom.wav", "cymbal.wav"], [60.00, 67.1])
takes = ring([rr_a, rr_b])
for n in ("C4", "D4", "G4"):
    sample_instrument(takes.tick(), n, velocity="mf", loop=False, amp=0.35)
    sleep(0.5)
```

## Helpers That Switch Synths

Each synth accepts only its own parameters (`mod_ratio` on `"fm"`, `partials` on `"additive"`, `cutoff` on filtered synths). Build a dict of synth-specific kwargs per synth and unpack `**PATCHES.get(synth, {})`:

```python
PATCHES = {"fm": {"mod_ratio": 2, "mod_index": 3}, "saw": {"cutoff": 90, "res": 0.2}}
def play_note(note, synth="fm", **kw): play(note, synth=synth, **PATCHES.get(synth, {}), **kw)
for s in ("fm", "saw"): play_note("C4", synth=s, release=0.4, amp=0.3)
```
