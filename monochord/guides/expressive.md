# Expressive & Vocal Phrasing Guide

Monochord provides expressive tools for melodies, rubato cadences, dynamic arches, and vocal synthesis.

## Monophonic Voice and Articulations

The `Voice` class manages monophonic legato, glides, and dynamic contouring (`Voice("lead")` does not set the stem—wrap it in `@in_thread(name="lead")` or pass `bus="lead"`):

```python
lead = Voice("lead", synth="saw", amp=0.4, pan=-0.2, attack=0.02)

# Play a note with legato ratio (legato=0.9 -> 90% sustain, 10% release):
lead.play("C4", dur=1.0, legato=0.85)

# Flexible note tuples or dicts in play_line:
lead.play_line([
    ("C4", 1.0, "accent", 1.2),     # accented note with amplitude weight
    ("D4", 0.5, "staccato"),        # staccato articulation
    (None, 0.5),                    # rest (or "r")
    ("E4", 2.0, "legato"),          # legato articulation
    ("G4", 1.0, 0.75),              # custom float legato ratio
    ("A4", 1.0, "portamento"),      # glides from previous note (G4) into A4
    {"note": "B4", "dur": 1.0, "from": "A4", "glide": 0.3, "amp": 1.1},  # dict "amp" (or "amp_weight") is a relative weight too
    "C5",                           # 1-element pitch (defaults to 1.0 beat)
])
```

Built-in articulations:
- `"staccato"` (legato 0.5)
- `"staccatissimo"` (legato 0.25)
- `"martellato"` (legato 0.4, amp 1.2)
- `"marcato"` (legato 0.6, amp 1.25)
- `"accent"` (legato 0.85, amp 1.2)
- `"tenuto"` (legato 1.0, amp 1.05)
- `"legato"` (legato 1.0)
- `"portato"` (legato 0.75)
- `"portamento"` / `"glide"` (glides from preceding note)
- `"normal"` (default legato 0.9)

## Phrasing and Vocal Breath

```python
soprano = Voice("soprano", synth="formant", vowel="a", amp=0.4)

# Natural vocal phrases with dynamic arches and breathing:
soprano.phrase(["C4", "D4", "E4", "G4"], dur=0.75, arc="arch", breath=True, rest=0.5)
```

## Continuous Tempo Maps & Rubato

For natural accelerando, ritardando, and expressive rubato, use `tempo_map`:

```python
# S-curve ritardando from 120 bpm down to 60 bpm over 8 beats:
with tempo_map([(0, 120), (8, 60)], curve="cosine"):
    for _ in range(8):
        play("C4", release=0.4)
        sleep(1)

# Wave tempo acceleration and deceleration:
with tempo_map([(0, 80), (4, 140), (8, 80)], curve="ease_in_out"):
    for _ in range(8):
        play("E4", release=0.3)
        sleep(1)
```

- **Beat coordinates (`(beat, bpm)` points)**: When control points start at beat `0` (`[(0, bpm0), ...]`), `beat` is **relative to the `with tempo_map(...):` block's entry beat** (or `use_tempo_map(...)` call beat): `0` is the block entry beat, so `with tempo_map([(0, 120), (8, 60)]):` entered at beat 8 ramps from 120 bpm at timeline beat 8 down to 60 bpm at timeline beat 16. When the first point has `beat > 0` (e.g. `use_tempo_map([(16, 60), (24, 120)])`), points are evaluated at **absolute timeline beats** (holding the first point's BPM before that beat).
- **Supported curves**: `"cosine"` (`"smooth"`, `"ease_in_out"`), `"linear"`, `"step"`, `"ease_in"`, `"ease_out"`.
- Parallel `@in_thread` voices evaluate against the identical physical time mapping with zero cumulative jitter. Because `@in_thread` forks a fresh per-thread clock and executes immediately when defined, `get_clock()` inside a thread returns that thread's clock at spawn time (before any conductor `use_bpm()`/`with_bpm()` calls placed later on the main timeline execute); when threads call `get_clock()` for `beat_to_seconds` / `seconds_to_beat` math across tempo changes, declare the tempo curve up front via `use_tempo_map(points)` (including `curve="step"` for sectional BPM shifts) **before** spawning `@in_thread` voices.
- Global forms: `use_tempo_map(...)` and `use_tempo_map(None)` to clear.
- **Conductor `use_bpm()` and poly-tempo**: `use_bpm()` on the main timeline acts as a step on the conductor tempo map that running `@in_thread` voices follow automatically. Call `beat()` (`assert beat() == 8`) to verify timeline alignment. For independent per-thread poly-tempo, call `use_bpm()` or `with_bpm()` inside the thread:

```python
@in_thread(name="poly")
def _poly():
    use_bpm(90)  # independent tempo inside this thread
    for _ in range(6):
        play("G4", release=0.3, amp=0.3)
        sleep(1)
```

- **Fixed-second envelopes under extreme rubato (`clock.seconds_to_beat`)**: `attack`, `decay`, `sustain`, and `release` are in beats, so under extreme rubato or fermatas (`bpm=30`), a fixed beat value stretches in wall-clock seconds. To lock an envelope stage (e.g. a `15 ms` percussive attack or `80 ms` release) to wall-clock seconds at the current tempo-map position, convert via `clock.seconds_to_beat(clock.beat_to_seconds(b0) + sec) - b0` (or `clock.seconds_to_beats(sec)`; `get_clock()` returns the current thread's clock, so in multi-thread scripts call `use_tempo_map(rubato)` before `@in_thread` definitions):

```python
with tempo_map([(0, 120), (4, 30)], curve="cosine"):
    clock = get_clock()
    for n in ["C4", "E4", "G4", "B4"]:
        b0 = beat()
        attack_beats = clock.seconds_to_beat(clock.beat_to_seconds(b0) + 0.015) - b0
        play(n, synth="piano", attack=attack_beats, sustain=0.5, release=0.4, amp=0.35)
        sleep(1)
```

## Phrase-Level Dynamics (`crescendo`, `decrescendo`, `dynamics`)

```python
# 8-beat crescendo from amp 0.2 to 0.7:
with crescendo(0.2, 0.7, beats=8, curve="linear"):
    for _ in range(8):
        play("C4", release=0.5)
        sleep(1)

# Diminuendo (decrescendo):
with decrescendo(0.8, 0.2, beats=4, curve="cosine"):
    for _ in range(4):
        play("G4", release=0.4)
        sleep(1)

# Arbitrary multi-point dynamic envelope:
with dynamics([(0, 0.1), (4, 0.8), (8, 0.2)], curve="cosine"):
    for _ in range(8):
        play("E4", release=0.3)
        sleep(1)
```

Inside a dynamic block (`crescendo`, `decrescendo`, `dynamics`), note `amp` and `Voice(amp=...)` compose with the dynamic envelope by multiplication (`accent × envelope`). An explicit `amp=1.2` acts as a 1.2× accent multiplier on that note's point in the envelope. To bypass the active envelope completely for a single note or sample, pass `dynamics=False`.

- **Per-thread scoping (`@in_thread` vs `section()`)**: `crescendo`, `decrescendo`, and `dynamics` are scoped to the current thread and any child `@in_thread` voices **defined inside** the `with` block. Because `@in_thread` executes its function immediately when defined, threads defined **before** a `with crescendo(...):` or `with dynamics(...):` block (such as in the "threads first, `section()` blocks after" layout) have already scheduled their events and are **unaffected** by a dynamic block opened later on the main timeline.
- **Reaching every thread**: To shape all threads across sections, wrap the `@in_thread` definitions inside `with dynamics([...]):` or `with crescendo(...):` (or call `use_dynamics([...])` before defining the threads), wrap them in `with bus("mix", amp=[(0, 0.05), (16, 1.0)]):`, or place `with crescendo(...):` inside each thread:

```python
# Reaching every @in_thread voice: wrap @in_thread definitions inside with dynamics(...)
# (or with crescendo(...), with bus("mix", amp=[...]), or call use_dynamics(...) before them):
with dynamics([(0, 0.15), (8, 0.85), (16, 0.25)], curve="cosine"):
    @in_thread(name="pulse")
    def _pulse():
        for _ in range(16):
            sample("hat_closed", amp=0.35)
            sleep(1)

    @in_thread(name="motif")
    def _motif():
        for _ in range(8):
            play("D4", synth="tri", release=0.8, amp=0.35)
            sleep(2)

    with section("rise", beats=8):
        pass
    with section("fall", beats=8):
        pass
```

## Expressive Melody Example

```python
from monochord import *

with run_track("render/expressive_melody.wav", play_after=False):
    use_bpm(62)

    soprano = Voice(
        "soprano",
        synth="formant",
        vowel="a",
        amp=0.45,
        attack=0.04,
        vibrato_rate=5.5,
        vibrato_depth=0.35,
        vibrato_delay=0.5,
        vibrato_onset=0.4,
    )

    with fx("reverb", room=0.85, mix=0.35):
        # Phrase 1: Natural dynamic arch with gentle ritardando
        with tempo_map([(0, 64), (8, 58)], curve="cosine"):
            soprano.phrase(
                ["D4", "F4", "A4", "G4"],
                dur=2.0,
                arc="arch",
                breath=True,
                breath_dur=0.3,
                rest=0.5,
            )

        # Phrase 2: Portamento slide and vowel shift into cadence
        with tempo_map([(0, 58), (8, 54)], curve="cosine"):
            soprano.play("F4", dur=2.0, legato=0.9)
            soprano.play("G4", dur=1.5, glide=0.25)
            soprano.play("E4", dur=3.5, vowel="o", legato=1.0)
            sleep(1.0)
```

## Classical & Baroque Ornaments

Embellishments can be expressed directly via micro-timing patterns:

### Grace Notes (Acciaccatura & Appoggiatura)
A rapid transient note (e.g. 1/16 to 1/32 beat) leading into the primary target pitch:

```python
def play_grace_note(grace_pitch, target_pitch, dur=1.0, grace_dur=0.08, amp=0.5):
    for p, d, w in [(grace_pitch, grace_dur, 0.7), (target_pitch, dur - grace_dur, 1.0)]:
        play(p, release=d, amp=amp * w); sleep(d)
play_grace_note("D4", "E4", dur=1.0)
```

### Mordents (Upper & Lower)
Rapid single oscillation between the principal note and its upper or lower auxiliary scale step:

```python
def play_mordent(main_pitch, neighbor_pitch, dur=1.0, speed=0.1, amp=0.5):
    for p, d, w in [(main_pitch, speed, 1.0), (neighbor_pitch, speed, 0.85), (main_pitch, dur - 2 * speed, 1.0)]:
        play(p, release=d, amp=amp * w); sleep(d)
play_mordent("G4", "A4", dur=1.0)
```

### Trills
Rapid alternating oscillation between the principal pitch and upper auxiliary note:

```python
def play_trill(main_pitch, aux_pitch, dur=2.0, speed=0.125, amp=0.5):
    for i in range(int(dur / speed)):
        play((main_pitch, aux_pitch)[i % 2], release=speed, amp=amp * (1.0, 0.85)[i % 2]); sleep(speed)
play_trill("F#4", "G4", dur=2.0)
```

## Pitch Glides, Delayed Vibrato & Microtonal Inflection

Continuous pitch slides, delayed vibrato, and microtonal intonation work across fretless strings, brass, woodwinds, synth leads, and world vocal traditions. Note on `cutoff` units: numbers `< 135` are MIDI note numbers (`cutoff=78` ≈ 740 Hz, `cutoff=110` ≈ 4.7 kHz—not 78 or 110 Hz); numbers `>= 135` are Hz, or pass `"110hz"` / `"2.5khz"` for literal Hz. `play()`/`sample()` cutoffs (even floats, LFOs, or helper functions) never warn; `monochord check` warns on bare numbers in `20–135` passed to `fx("lpf"|"hpf"|"bpf", cutoff=...)`:

### Continuous Portamento Glides (`target_note` / `slide`)
Connect pitches smoothly using `target_note` (or `slide` in semitones) and `slide_dur`:

```python
def play_glide(from_pitch, to_pitch, dur=2.0, glide_dur=0.8, amp=0.5):
    play(from_pitch, target_note=to_pitch, slide_dur=glide_dur, release=dur, synth="saw", cutoff=78, amp=amp)
    sleep(dur)
play_glide("D4", "A4", dur=2.0, glide_dur=0.6)
```

### Delayed Vibrato & Microtonal Intonation
Acoustic players and singers often let a note settle before introducing vibrato. Combine `vibrato_delay`, `vibrato_onset`, and `detune_cents` (or fractional MIDI notes) for nuanced pitch shading:

```python
play(
    "E4",
    synth="tri",
    attack=0.06,
    sustain=1.2,
    release=1.0,
    detune_cents=-12,    # microtonal inflection in cents
    vibrato_rate=5.0,    # oscillation rate in Hz
    vibrato_depth=0.3,   # depth in semitones
    vibrato_delay=0.4,   # settles on pure pitch before vibrato begins
    vibrato_onset=0.5,   # smooth ramp-in over 0.5 beats
    cutoff=88,
    amp=0.45,
)
sleep(2.0)
```

### Using `Voice` with Frequencies in Hz (`hz_to_midi`)
`Voice` accepts fractional MIDI pitches directly, so `hz_to_midi(freq)` lets a `Voice` play just-intonation ratios or harmonic-series melodies with full legato and portamento:

```python
solo = Voice("solo", synth="tri", amp=0.4, attack=0.03, cutoff=90)
f0 = 220.0
for ratio in [1.0, 9/8, 5/4, 3/2]:
    solo.play(hz_to_midi(f0 * ratio), dur=0.75, legato=0.95)
```

## Breakpoint Envelopes Inside One Note

Pass a breakpoint list `[(beat, value), ...]` to move `note` (or `freq` in `play_hz`), `amp`, `pan`, `cutoff`, or `vowel` continuously within a single sustained voice, or `bus(..., amp=[(beat, value), ...])` to shape or cut a bus at an exact beat. In `play()` / `play_hz()` / `sample()`, breakpoint `beat` offsets are relative to the note's onset beat (`0` = note onset). In `bus(..., amp=[(beat, value), ...])`, breakpoint `beat` offsets are **relative to the `with bus(...):` block's entry beat** (`0` = block entry: a bus entered at beat 8 with `amp=[(0, 0.0), (8, 0.0), (8.01, 1.0)]` opens at timeline beat `16.01`, and `amp=[(4, 0)]` cuts the bus 4 beats after the `with bus(...):` block is entered). (Callable parameters are sampled once at the note's onset beat; a breakpoint list moves during the note.)

```python
# Multi-point pitch trajectory and intra-note amp/pan/cutoff swells:
play(
    [(0, "C4"), (2, "G4"), (4, "F4")],
    synth="saw",
    sustain=4,
    release=0.5,
    amp=[(0, 0.1), (2, 0.45), (4, 0.1)],
    pan=[(0, -0.7), (4, 0.7)],
    cutoff=[(0, 65), (2, 100), (4, 72)],
)
sleep(4)

# Retuning a held chord (each voice has its own breakpoint list):
play(
    [[(0, "C4"), (2, "C#4")], [(0, "G4"), (2, "G#4")]],
    synth="tri",
    sustain=3,
    release=0.5,
    amp=0.25,
)
sleep(3)

# Multi-vowel sequence on one breath (u -> o -> a):
play(
    "D4",
    synth="formant",
    vowel=[(0, "u"), (1.5, "o"), (3, "a")],
    attack=0.05,
    sustain=3.5,
    release=0.5,
    amp=0.4,
)
sleep(4)

# Reverb bus power cut at beat 4 (silences the reverb tail at beat 4):
with bus("verb", fx=fx("reverb", room=0.9, mix=0.5), amp=[(4, 0)]):
    play("A4", synth="saw", release=1.0, amp=0.35)
    sleep(4)
```

### Automating `fx()` Parameters

Continuous `fx()` parameters also accept breakpoint envelopes `[(beat, value), ...]`, with `beat` **relative to block entry** (`0` = `with fx(...):` or `bus(fx=...)` entry beat, matching `bus(amp=...)`, retimed through any active `tempo_map`). Duplicate beats step cleanly (e.g. `[(0, 1.0), (4, 1.0), (4, 0.0)]`), and filter `cutoff` interpolates logarithmically in Hz.

Automatable parameters: `reverb` (`mix`, `damp`, `room`, `amp`), `lpf` / `hpf` / `bpf` (`cutoff`, `res`, `mix`, `amp`), `echo` (`mix`, `amp`), `distortion` (`distort`, `mix`, `amp`), `pan` (`pan`, `amp`), `level` (`amp`), `eq` (`low_shelf`, `mid_gain`, `high_shelf`, `mix`, `amp`), plus `mix` and `amp` on all other FX.

```python
# Filter cutoff sweep + send-bus reverb damp progression and hard tail carve at beat 4:
with bus(
    "hall",
    fx=fx("reverb", room=0.85, damp=[(0, 0.2), (4, 0.95)], mix=[(0, 1.0), (4, 1.0), (4, 0.0)]),
    send=0.4,
):
    with fx("lpf", cutoff=[(0, "400hz"), (4, "4500hz")], res=[(0, 0.1), (4, 0.4)]):
        play("C4", synth="saw", sustain=1.5, release=0.5, amp=0.35)
        sleep(4)
```

## Humanising Chord & Ensemble Onsets

When many chord notes or ensemble threads fire at the exact same beat (`max_onsets_10ms` in section reports), their attack transients stack into a single 10 ms spike that trips the limiter even when `mean_polyphony` is modest. Wrap chords, melodies, or `@in_thread` voices in `groove(jitter=..., humanize_amp=..., humanize_cents=...)`: each individual onset (`play`, `play_hz`, `sample`, `sample_instrument`, and each note of a chord) receives a seeded micro-timing offset in beats and per-note velocity/detune variation on every beat—including downbeats—without advancing the logical beat clock or drifting bar boundaries. Humanize draws are edit-local (seeded from session seed, thread name, onset beat, and pitch rather than sequential RNG order, while `rand()`/`choose()` remain sequential), so inserting or deleting a note or thread leaves all other onsets bit-identical; renders are byte-identical per script and seed within a version:

```python
# 4-voice string chord spread over ~20 ms (±0.02 beats at 120 BPM) with ±8% velocity and ±4 cents detune:
with groove(jitter=0.02, humanize_amp=0.08, humanize_cents=4):
    play(
        ["C3", "G3", "E4", "B4"],
        synth="dsaw",
        cutoff="2.2khz",
        attack=0.15,
        sustain=2.5,
        release=1.0,
        amp=0.18,
    )
    sleep(4)

# Also spreads sample_instrument chords and parallel @in_thread voices on downbeats without clock drift:
with groove(jitter=0.015, humanize_amp=0.08):
    for p in scale("D4", "dorian"):
        play(p, release=0.4, amp=0.3)
        sleep(0.5)
```

## Damper Pedal Spans

To hold notes until the next damper pedal-up across `(down_beat, up_beat)` spans, pass `pedal=pedals` directly to `sample_instrument(..., pedal=pedals)` (when placed in a later section at `b0 = beat()`, shift relative spans as `[(b0 + dn, b0 + up) for dn, up in pedals]`, or use `read_midi(path, pedal=True)` / `play_midi(path, pedal=True)` for MIDI CC64), or set `sustain` to the beats until the next pedal-up relative to `b0 = beat()` in 5 lines:

```python
b0, pedals = beat(), [(0.0, 2.0), (2.0, 4.0)]
pedal_sustain = lambda d=0.5: next((b0 + up - beat() for dn, up in pedals if dn <= beat() - b0 < up), d)
for n in ["C3", "G3", "E4", "G4", "D3", "A3", "F4", "A4"]:
    play(n, synth="piano", brightness=0.7, sustain=pedal_sustain(0.5), release=0.35, amp=0.22)
    sleep(0.5)
```
