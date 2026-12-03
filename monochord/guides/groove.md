# Groove, Swing & Humanization Guide

Monochord provides an authentic microtiming groove engine that warps nominal beats into natural swing pocket timing with zero cumulative clock drift.

## Swing and Groove Contexts

```python
# Apply swing to a block (0.58 = medium swing, grid="8th" = eighth notes):
with groove(0.58, grid="8th"):
    for _ in range(4):
        play("C4", release=0.3)
        sleep(0.5)

# Built-in presets: "straight", "light_swing", "swing", "triplet"
with groove("swing", jitter=0.008):
    sample("kick", amp=0.5)
    sleep(0.5)
    sample("snare", amp=0.5)
    sleep(0.5)

# Custom 16th-note groove as a decorator:
@groove(0.57, grid="16th", jitter=0.012, humanize_cents=10.0, humanize_amp=0.08)
def pocket_chords():
    play(chord("Eb4", "minor7"), amp=0.12, release=1.0)
    sleep(1.0)

pocket_chords()
```

## Bypassing Groove for Straight Fills

```python
with groove(0.62):
    play(60)
    sleep(0.5)
    with straight():
        play(62)
        sleep(0.5)  # straight 0.5 beat
    play(64)
    sleep(0.5)      # swung again
```

## Groove Features
- **Zero-drift `sleep()` grid & per-onset jitter**: `downbeat_lock=True` (default) locks `sleep()` grid arrivals to cycle and bar downbeats (restarting the swing grid at each bar line under `use_time_signature()`, including odd meters like 5/8, 7/8, and 9/8) so `section("name", bars=N)` and bar boundaries never drift. Meanwhile, `jitter` also offsets each individual note or sample onset (`play()`, `play_hz()`, `sample()`, `sample_instrument()`, and each chord note) on all beats—including downbeats—without advancing the logical beat clock, so chords and multi-thread ensembles spread naturally instead of stacking on the same sample frame. Because `jitter` is in beats, faster tempos need larger values to spread simultaneous onsets (`max_onsets_10ms`): aim for ±10–20 ms, i.e. `jitter ≈ bpm / 6000 … bpm / 3000`.
- **Per-note pitch & velocity humanization**: `humanize_cents` applies subtle microtonal drift and `humanize_amp` applies per-note/per-sample velocity variation (including scaling `amp_env` and default velocity layers) across `play()`, `play_hz()`, `sample()`, and `sample_instrument()`.
- **Edit-local humanize randomness**: `groove(jitter=..., humanize_amp=..., humanize_cents=...)` draws (and per-note excitation noise) are edit-local—seeded from a hash of `(session seed, thread name, onset beat, pitch, same-beat onset index)` rather than sequential RNG order, and child `@in_thread` seeds are derived from `(parent seed, thread name, spawn beat)` rather than spawn count. Deleting or inserting a note, or adding a helper thread, leaves every other onset's humanization and every other thread's random stream bit-identical—so no `amp=0` placeholder notes are needed for clean A/B comparisons. Explicit user random calls (`rand()`, `rrand()`, `choose()`, `shuffle()`, `dice()`, `one_in()`) remain on the thread's sequential RNG stream. Renders are byte-identical per script and seed within a version (humanization draws are not guaranteed to match across Monochord versions).
- **Automatic Voice legato scaling**: `Voice.play()` and `Voice.play_line()` automatically scale sustain and release envelopes to match asymmetric swung step durations.
- **Thread inheritance**: Threads created with `@in_thread` inherit the ambient groove of their parent timeline.
