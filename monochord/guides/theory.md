# Music Theory, Serialism & Modal Harmony Guide

Monochord includes 12-EDO pitch set transformations, dodecaphonic 12-tone serial matrices, tuplets, harmonic-series / just-intonation tools, and Western, modernist, and world scale dictionaries.

## Serialism & 12-Tone Matrix (`ToneRow`)

From `monochord.theory`:
```python
from monochord.theory import ToneRow

row = ToneRow(["C4", "B3", "G3", "Ab3", "Eb4", "D4", "F#4", "F4", "A3", "Bb3", "E4", "C#4"])
prime = row.P(0)          # Prime row
inv = row.I(5)            # Inversion transposed +5 semitones
ret = row.R(0)            # Retrograde
ret_inv = row.RI(7)       # Retrograde-inversion transposed +7
h1 = row.hexachord(1)     # First 6 pitch classes
h2 = row.hexachord(2)     # Last 6 pitch classes
matrix = row.matrix       # 12x12 pitch matrix
```

## Tuplets & Polyrhythms

```python
from monochord.theory import tuplet, play_tuplet

# tuplet() returns [(note, beat_duration), ...]
for pitch, dur in tuplet(["C4", "E4", "G4"], in_beats=1.0):
    play(pitch, release=dur * 0.9, amp=0.4)
    sleep(dur)

# Or play directly:
play_tuplet(["C4", "Eb4", "G4", "Bb4", "D5"], in_beats=2.0)
```

## Harmonic Series & Just Intonation

Overtones and just-intonation ratios are simple list comprehensions with `play_hz` (or a single note on `synth="additive"`):

```python
f0 = 110.0  # A2 fundamental in Hz
harmonics = [f0 * n for n in range(1, 17)]

# Arpeggiate upper partials (harmonics 4..11) in pure just intonation:
for h in harmonics[3:11]:
    play_hz(h, synth="sine", release=0.35, amp=0.3)
    sleep(0.25)

# Or sound a weighted 8-partial harmonic spectrum as a single note:
play_hz(f0, synth="additive", partials=[1 / n for n in range(1, 9)], release=1.5, amp=0.4)
sleep(1.5)
```

## Pitch Set Transformations

Core exports (in `from monochord import *`, not `monochord.theory`):
- `transpose(notes, semitones, prefer="sharp"|"flat")`: Transpose single notes or lists (returns fractional MIDI float when the transposed pitch is not an integer 12-EDO semitone).
- `invert(notes, axis="C4")`: Melodic inversion across an axis pitch.
- `retrograde(notes)`: Reverses the sequence of notes.

From `monochord.theory` (`from monochord.theory import scale_degree, degree_shift, register_scale`):
- `scale_degree(scale_name, degree, root="C", octave=None, prefer="sharp")`: 1-indexed scale degree lookup (`degree >= 1`, continuing into upper octaves; `scale_name` accepts a scale name or an ascending interval list like `[0, 1.5, 3.5, 7]`; returns note strings on 12-TET scales and uniform `float` MIDI pitches on microtonal scales; use `degree_shift` for downward/relative step shifts).
- `degree_shift(notes, steps, scale_name="major", root="C", prefer="sharp")`: Transpose by N scale steps (`scale_name` accepts a scale name or an interval list; returns uniform `float` MIDI pitches on microtonal scales).
- `register_scale(name, intervals)`: Register a custom microtonal or synthetic scale in the active session (session-scoped; does not leak across runs). For one-off scales, pass an interval list directly to `scale()`, `scale_degree()`, or `degree_shift()`.

## Scales: Western Modes, Modernist & World Scales

Use with `scale(root, scale_name, num_octaves=1)` (or pass an interval list directly, e.g. `scale("C4", [0, 1.5, 3.5, 7])`)—choose scales that fit the brief:
- **Western Diatonic, Modal & Blues**: `major` (`ionian`), `minor` (`natural_minor`, `aeolian`), `harmonic_minor`, `melodic_minor`, `dorian`, `phrygian`, `lydian`, `mixolydian`, `locrian`, `major_pentatonic` (`pentatonic`), `minor_pentatonic`, `blues`.
- **Modernist & Jazz**: `whole_tone`, `octatonic_half_whole`, `octatonic_whole_half`, `hexatonic`, `acoustic`, `lydian_dominant`, `altered`, `messiaen_mode_1` to `messiaen_mode_6`.
- **Extended & Symmetrical Chords** (`chord(root, name)`): `aug`, `6`, `m6`, `6*9`, `9`, `m9`, `maj9`, `11`, `m11`, `13`, `m13`, `7sus4`, `m7b5`, `7b9`, `7#9`, `mystic`, `quartal_3`, `quartal_4`, `quartal_5`, `italian_sixth`, `french_sixth`, `german_sixth`, `tristan`, `petrushka`.
- **World Scales**:
  - **East Asian Pentatonics**: `hirajoshi`, `in_sen`, `iwato`, `kumoi`, `yo`.
  - **Arabic Maqamat** (with quarter tones on `rast`, `bayati`, `saba`): `rast`, `bayati`, `saba`, `hijaz`, `nikriz`.
  - **Indian Ragas**: `bhairav`, `marwa`, `purvi`, `todi`, `yaman`.

```python
for n in scale("D4", "hirajoshi"):
    play(n, synth="piano", release=0.4, amp=0.35)
    sleep(0.25)
```
