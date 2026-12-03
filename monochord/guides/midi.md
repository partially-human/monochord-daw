# MIDI guide

## Exporting what you composed

`run_track(..., midi="render/song.mid")` or `monochord render --midi DIR` writes a Type 1 Standard MIDI File (SMF) matching stems. Don't keep a parallel list of notes by hand.

Features:
- **Track 0 Conductor**: Contains the tempo map (continuous ramps sampled every 1/4 beat) and time signature.
- **Stem Tracks**: One named track per stem/thread on its own MIDI channel.
- **Channel 10 Drums**: Bundled starter kit drum samples are mapped to GM drum notes on Channel 10 (`kick` 36, `snare` 38, `clap` 39, `hat_closed` 42, `hat_open` 46, `tom` 45, `cymbal` 49, `cowbell` 56). Loops (`loop_amen`, `loop_breakbeat`) and unpitched synths (`noise`, `pink_noise`) are skipped and listed in `info`; other unmapped samples are listed in `warnings`.
- **Gate Duration Note-Offs**: Note-offs occur at gate duration (`attack + decay + sustain`), not the ringing release tail, so MIDI matches what's played.
- **Dynamic Velocity**: Per-thread amplitude range is scaled to velocities 40–115.
- **Microtonal Pitch Bend**: Non-12-TET pitches (`play_hz`, fractional MIDI notes, `detune_cents`) are exported with 14-bit Pitch Bend (`±200` cents sensitivity) and MPE-style channel rotation across channels 0–8 and 10–15 so simultaneous microtonal notes don't collide, and reported in `info` as `"MIDI export: N microtonal notes exported with pitch bend (up to X cents)"`. `read_midi` and `play_midi` preserve `MidiNote.pitch_bend_cents` and `.pitch`.
- **Pitch-Bend Glides**: Continuous note glides (`slide`, `target_note`, breakpoint `note=[(beat, pitch), ...]`, or `sample_instrument` pitch curves) export as 14-bit pitch-bend ramps within the default `±2`-semitone bend window (`4`-semitone total span, with base-note recentering when needed). Pass `midi_bend_range=12` (range `1..96` semitones) on `run_track()` or `write_midi()` to widen the bend window and emit standard MIDI RPN `0, 0` sensitivity per microtonal/glide channel so wide glides export and round-trip via `read_midi()` without flattening. Glides exceeding `2 * midi_bend_range` semitones are flattened to their initial pitch and reported in `info`.

```python
from monochord import *

with run_track("render/song.wav", play_after=False, midi="render/song.mid"):
    use_bpm(90)
    play("C4", release=0.5, amp=0.4)
    sleep(1)
```

## Writing MIDI from your own note list

Signature: `write_midi(notes, output_path, bpm=120, tempo_changes=None, midi_bend_range=2)`. `notes` may hold `MidiNote`s, `MidiTrack`s, or tuples `(start_beat, duration_beats, note, velocity, channel)`. Notes may be names (`"Eb3"`) or numbers. Times are beats.

```python
from monochord import *
from monochord.core.midi import MidiNote, MidiTrack, write_midi

bass = MidiTrack(index=0, name="bass")
bass.notes.append(MidiNote(note="C2", start_beat=0.0, duration_beats=1.0, velocity=100))
write_midi([bass, (1.0, 1.0, "Eb2", 90, 0)], "render/bass.mid", bpm=120)
play(36, release=0.5)
```

## Playing MIDI files

`play_midi("midi/melody.mid", synth="saw", amp=0.5)` schedules a clip on a synth in the file's own seconds (`timing="file"` by default, so fermatas and ritardandos survive; pass `timing="beats"` to re-time by `use_bpm`). Both `play_midi(path, pedal=True)` and `read_midi(path, pedal=True)` apply CC64 sustain pedal by default, extending `MidiNote.duration` and `.duration_beats` until pedal-up (`pedal=False` keeps raw key-up durations). `read_midi(path)` returns a `MidiFile` with `.tracks`, `.notes` (sorted by onset), `.initial_bpm`, `.tempo_map`, `.duration_seconds`, and `.duration_beats`. Run `monochord inspect --json` to see each file's tempo, length, track names, note range, and CC summary.

`play_midi` only drives synths (`synth=` / `channel_synths=`). To play a MIDI performance on a multi-sample instrument (`sample_instrument`), loop over `read_midi(path).notes` with `use_bpm(60)` (`1 beat == 1 second`, so `n.start_time` and `n.duration` in seconds keep the file's tempo map like `timing="file"`; use `n.start_beat`, `n.duration_beats`, and `m.duration_beats` at your own `use_bpm` for `timing="beats"`):

```python
from monochord.core.midi import read_midi

use_bpm(60)  # 1 beat == 1 s, keeping the MIDI file's own tempo map (timing="file")
m = read_midi("midi/performance.mid")  # applies CC64 sustain pedal by default (pedal=True)
t = 0.0
for n in m.notes:
    sleep(n.start_time - t)
    t = n.start_time
    sample_instrument("samples/piano", n.note, velocity=n.velocity,
                      amp=0.5 * n.velocity / 127, sustain=n.duration, release=0.35, loop=False)
sleep(max(0.0, m.duration_seconds - t))
```
