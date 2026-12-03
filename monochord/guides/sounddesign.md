# Sound Design, Routing & Automation Guide

Monochord provides first-class DSP tools for electronic music production, procedural transitions, sub-bus routing, and parameter automation.

## Dynamics Compression & Peak Limiting (`compressor`)

`run_track` already includes a transparent master soft limiter (knee at `0.8` / `-1.9 dBFS` with a `tanh` ceiling approaching `1.0` / `0 dBFS`), so you do **not** need a master compressor or `fx("distortion")` just to prevent clipping (lower `amp` values or use `run_track(gain_db=...)` instead).

For drum-bus glue, transient shaping, or clean peak catching on a subgroup bus without `tanh` harmonic distortion, use `fx("compressor")`. Its `attack` and `release` are in **seconds** (the documented exception to beat-based durations). When `limit=True`, it acts as a brickwall peak limiter at `threshold_db` and ignores `ratio` (`true_peak=True` enables 4× oversampled BS.1770-4 true-peak detection; `run_track(..., gain_db=)` applies after top-level FX, so a limiter's `threshold_db` is evaluated before `gain_db`). `gain_reduction_db` (`{"max": ..., "mean": ...}`) measures `fx("compressor")` only (not the master soft limiter) and is reported per bus (`buses`), per section (`sections`), and on the track so you can spot over-compression or a flattened arc. Next to it, `distortion_db` (`{"max": ..., "mean": ...}`, dB relative to the output; `-120.0` when linear) measures the nonlinear distortion residual added per block by `fx("distortion")` and the master soft limiter; shared/top-level `fx("distortion")` exceeding `-25 dB` triggers a warning naming the upstream `amp`, `distort`, and `mix` levers:

```python
# Bus compressor (4:1 ratio, 10 ms attack, 100 ms release in seconds):
with bus("drums", fx=fx("compressor", threshold_db=-16.0, ratio=4.0, attack=0.01, release=0.1, makeup_db=2.0)):
    sample("kick", amp=0.85)
    sleep(0.5)
    sample("snare", amp=0.8)
    sleep(0.5)

# Clean brickwall peak limiter on a transient-heavy bus (no tanh harmonic distortion):
with bus("perc", fx=fx("compressor", threshold_db=-6.0, attack=0.001, release=0.08, limit=True)):
    sample("clap", amp=0.9)
    sleep(0.5)
```

## Sidechain Compression & Ducking

Use `fx("sidechain")` to duck a bus or part when matching trigger events occur (or pass `trigger=None` to pump periodically at `phase` beats; an unmatched explicit `trigger=` applies no ducking and warns in `monochord check`):
```python
@in_thread(name="drums")
def _drums():
    sample("kick", amp=0.4)

# Sidechain ducking triggered by kick sample or thread:
with fx("sidechain", trigger="drums.kick", duck_db=-18, attack=0.005, release=0.18):
    play(["C2", "G2"], synth="saw", amp=0.25)
```

## Sub-Bus Grouping & Stem Routing

```python
# Chain fx("level", amp=...) at the end of a bus to trim its return level:
with bus("bass_bus", fx=[fx("distortion", distort=0.1, mix=0.25), fx("eq", low_shelf=-2.0), fx("level", amp=0.7)]):
    @in_thread(name="sub")
    def sub_part():
        play("C1", release=1.0, amp=0.3)
    @in_thread(name="mid")
    def mid_part():
        play("C2", release=0.5, amp=0.3)
```
Events can also be routed into a bus per-thread (`@in_thread(name="...", bus="bass_bus")`), per-note (`play(..., bus="bass_bus")`), or per-sample (`sample(..., bus="drums")`). To trim a bus's overall return level, chain `fx("level", amp=...)` at the end of its `fx=[...]` list. A thread's level and stem (`<thread>.wav`) are measured **post** its insert chain (including insert-bus `fx=` and `amp` envelopes plus any enclosing `with fx(...)`, soft-limited above the `0.8` knee like stem WAVs; see track `pre_limiter_peak` for raw master peak) in `check --audio`, `render`, and `render --stems` alike. Send buses (`send > 0`) are rendered into dedicated `stem_<bus>.wav` files when `--stems` is used (insert sub-buses without `send=` are already included in each routed thread's stem and do not write a separate stem file unless `--bus-stems` is passed), so thread stems plus send-bus stems sum to the master mix within 0.1 dB (master soft limiter and shared nonlinear `fx("distortion"|"compressor")` excluded).

## Shared Aux FX Sends (Reverb / Delay)

Instead of instantiating separate heavy reverb or echo inserts on each individual thread, use a shared bus send:

```python
# High-passed reverb send bus: keeps sub-200 Hz dry and mono, where
# inline `with fx("hpf"): with fx("reverb"):` also thins the dry signal
with bus("hall", fx=[fx("hpf", cutoff="180hz"), fx("reverb", room=0.85, mix=1.0)], send=0.22):
    @in_thread(name="lead")
    def lead_part():
        # Dry signal routes to lead.wav stem; 22% send level feeds the hall bus
        play("C4", release=0.3, amp=0.3)
        sleep(0.5)
        # Note-specific send override:
        play("G4", release=0.3, amp=0.3, send=0.6)

    @in_thread(name="snare")
    def snare_part():
        # Override send per sample:
        sample("snare", amp=0.35, send=0.25)
```

- **High-Passed Wet Return**: Chaining `fx("hpf", cutoff="180hz")` before `fx("reverb")` or `fx("echo")` on a send bus (`bus("hall", fx=[fx("hpf", cutoff="180hz"), fx("reverb", room=0.85, mix=1.0)], send=0.22)`) filters only the wet send path—it keeps sub-200 Hz dry and mono, where inline `with fx("hpf"): with fx("reverb"):` also thins the dry signal.
- **Stem Isolation**: Thread stems (`lead.wav`, `snare.wav`) contain pristine dry audio. The bus outputs its own wet return stem (`stem_hall.wav`).
- **Single-Instance Processing**: Sends from all threads are summed before the FX processor runs, saving CPU and creating a unified acoustic space.
- **Insert vs. Send Routing**: Every event has an *insert path* (nearest enclosing `bus(...)` without `send=`, `@in_thread(bus=...)`, or `with fx(...)`) and an optional *send* (nearest enclosing `bus(..., send=...)`, at the event's `send=` or the bus's default).
  An insert bus cascades 100 % to its parent insert bus or `with fx(...)` (or master), and when nested inside a send bus its post-FX output also taps that send bus.
  Nested insert-bus `amp` and `amp=[(beat, val), ...]` envelopes multiply along the cascade (`send=` on an event only scales the send tap, never the insert bus).
  Nesting a send bus inside another send bus raises `ValueError` in `monochord check`; chain shared effects on one send bus instead (`fx=[fx("echo"), fx("reverb")]`).
```python
with bus("hall", fx=fx("reverb", room=0.8, mix=1.0), send=0.25):
    with bus("drums", fx=fx("compressor", threshold_db=-14), amp=[(0, 0.8), (4, 1.0)]):
        sample("kick", send=0.05)  # 100% through 'drums' insert; 5% send to 'hall'
```

## Sub Drops, Risers & Filtered Noise Sweeps

Use `play_hz()` and `play()` with breakpoint lists `[(beat, value), ...]` (`play()` and `play_hz()` do not advance time—call `sleep(...)` to wait):
```python
# 808 sub-bass pitch drop impact:
play_hz([(0, 110), (2, 32)], synth="sine", attack=0.005, release=2.0, amp=0.45)
sleep(2.0)

# Filtered pink-noise riser / wash and acoustic breath swell:
play("C4", synth="pink_noise", attack=3.8, release=0.2, cutoff=[(0, 250), (4, 8000)], res=0.5, amp=0.2)
sleep(4.0)
play("C4", synth="noise", attack=0.1, sustain=0.05, release=0.1, cutoff=3200, amp=0.08)
sleep(0.25)
```

## Filter Cutoffs & Breakpoint Sweeps

Note on frequency units: in `cutoff`, `cutoff_peak`, and `noise_cutoff`, numbers `< 135` are MIDI note numbers (`cutoff=110` means MIDI 110 ≈ 4.7 kHz, not 110 Hz) and `>= 135` are Hz, or pass `cutoff="110hz"` / `"2.5khz"` for literal Hz at any frequency (`play()`/`sample()` cutoffs never warn; `fx("lpf"|"hpf"|"bpf", cutoff=...)` warns on bare numbers in `20–135`). In `fx("eq")`, `low_freq`, `mid_freq`, and `high_freq` are always Hz (or note names like `"C2"`).
Pass a breakpoint list `[(beat, value), ...]` directly to `play(..., cutoff=..., amp=..., pan=...)` to sweep a parameter continuously within a note, or use `cutoff_peak`/`cutoff_decay` for per-note filter envelopes:

```python
# Continuous filter sweep within a sustained chord (beat offsets relative to note onset):
play(["C3", "E3", "G3", "B3"], synth="saw", sustain=3.5, release=0.5, cutoff=[(0, 50), (4, 105)], res=0.35, amp=0.2)
sleep(4.0)

# Per-note filter envelope (decays from cutoff_peak to cutoff over cutoff_decay beats):
for n in ["F2", "C3", "F3", "A3"]:
    play(n, synth="saw", release=0.5, cutoff_peak=105, cutoff=65, cutoff_decay=0.35, res=0.3, amp=0.35)
    sleep(0.5)
```

## 3-Band Equalizer (`eq`) & Filter Slopes (`lpf` / `hpf`)

`fx("eq")` cascades three series RBJ biquad stages: low shelf (`low_shelf` dB at `low_freq` Hz), peaking bell (`mid_gain` dB at `mid_freq` Hz with `mid_q`, default `0.7` and geometric mean of the shelves), and high shelf (`high_shelf` dB at `high_freq` Hz). All `fx("eq")` frequencies (`low_freq`, `mid_freq`, `high_freq`) take numbers as Hz (or note names like `"C2"`):

```python
with fx("eq", low_shelf=-3.0, mid_gain=-4.0, mid_freq=400.0, mid_q=1.2, high_shelf=2.0, low_freq=120.0, high_freq=4000.0):
    play(["C3", "E3", "G3"], synth="saw", release=1.0, amp=0.2)
```

For steep sub-bass cleanup or anti-harshness filtering without passband ripple, pass `slope=24` to `fx("hpf")` or `fx("lpf")` (`bpf` supports `slope=12` only). At the default `slope=12` (12 dB/oct SVF), `res=0` corresponds to `Q = 1.0` (`k = 1 - res`, producing a `+1.25 dB` peak near `cutoff`, never flat). At `slope=24`, two cascaded Butterworth biquad stages (`Q = 0.54` and `1.31` per stage) give a maximally flat passband (`-3 dB` at `cutoff`, `-24 dB/oct` rolloff) regardless of `res`:

```python
with fx("hpf", cutoff="90hz", slope=24):
    play(["C3", "G3", "C4"], synth="saw", release=1.0, amp=0.2)
```

Use `monochord compare render/song.wav reference.wav --mix` (or `--json`) to compare integrated LUFS, peak 3 s LUFS, EBU R128 loudness range (`loudness_range_lu`), climax headroom (`climax_headroom_db`), 6-band relative spectrum (`sub_20_60` through `air_10k_20k`), and stereo correlation against a reference mix or stem, with concrete EQ and mix-balance suggestions.

## Echo Delay Timings (Dotted & Triplet `phase`)

In Monochord, all FX durations—including `fx("echo", phase=...)`—are measured in **beats**, ensuring delay repeats stay locked to the tempo at any BPM:

| Note Value | Delay `phase` (Beats) | Musical Character / Usage |
|---|---|---|
| **Dotted 8th** | `0.75` (or `3/4`) | Classic EDM, synthwave, U2 rhythmic syncopation |
| **Straight 8th** | `0.5` (or `1/2`) | Driving arpeggio repeats |
| **Dotted 16th** | `0.375` (or `3/8`) | Rapid rhythmic gallop |
| **Straight 16th** | `0.25` (or `1/4`) | Slapback doubling effect |
| **Dotted quarter** | `1.5` (or `3/2`) | Spacious ambient trails |
| **Straight quarter** | `1.0` | 1-beat standard delay |
| **Triplet 8th** | `1/3` (~`0.333`) | Polyrhythmic bounce over 4/4 meter |
| **Triplet quarter** | `2/3` (~`0.667`) | Rolling triplet echoes |

```python
# Dotted-eighth rhythmic lead delay:
with fx("echo", phase=0.75, decay=3.0, mix=0.4):
    for note in ["C4", "Eb4", "G4", "Bb4"]:
        play(note, release=0.25, amp=0.5)
        sleep(0.5)
```

## Ping-Pong Delay Recipe

Monochord's `fx("echo")` is stereo-linked (`mix=1.0` outputs wet repeats only), and `fx("pan")` pans both channels to one stereo position. For a true stereo ping-pong delay, feed two panned wet-only echo buses (`mix=1.0`) with distinct timings alongside the dry voice (a note taps at most one send bus, so nesting `bus(..., send=)` blocks raises an error):

```python
def arpeggio():
    use_synth("saw")
    for pitch in ["C4", "G4", "Eb4", "Bb4"]:
        play(pitch, release=0.2, cutoff=85, amp=0.45)
        sleep(0.5)

in_thread(arpeggio, name="lead")  # centered dry voice
with bus("echo_l", fx=[fx("echo", phase=0.5, decay=2.5, mix=1.0), fx("pan", pan=-0.65)], amp=0.3):
    in_thread(arpeggio, name="tap_l")
with bus("echo_r", fx=[fx("echo", phase=0.75, decay=2.5, mix=1.0), fx("pan", pan=0.65)], amp=0.3):
    in_thread(arpeggio, name="tap_r")
```

## Layered Kicks Recipe

Heavy modern electronic kicks require layering two coordinated layers:
1. **Transient click / punch**: A short acoustic or sample click with high frequencies.
2. **Sub body**: A low-frequency pitch drop (sine wave glide).

```python
def play_layered_kick(amp=0.85):
    # 1. Transient punch & click (top layer)
    sample("kick", amp=0.75 * amp, cutoff=110)
    # 2. Sub-bass body: 110Hz dropping to 45Hz sub thump
    play_hz(110, slide=-18, slide_dur=0.12, release=0.35, synth="sine", amp=0.85 * amp)

for _ in range(4):
    play_layered_kick()
    sleep(1.0)
```

For upright acoustic bass, 808 sub bass, and other instrument recipes across genres, run `monochord guide sounds`.

## Reference mixes (`monochord compare --mix`)

A reference WAV is a diagnostic mirror for tonal balance, not a target to chase. Spectrum differences between genres and instrumentations are expected—a chamber piece, solo voice, or pure-sine study naturally leaves bands empty that a full-spectrum reference fills. Brightness comes from the instrument itself (its waveform, filter `cutoff`, or `fx("eq")` shelves), never from bolting added sine partials or extra layers onto a part to match a reference band.
