# Monochord

Monochord is an agent-driven Linux DAW built on Sonic Pi's composition model in Python.

Put MIDI, audio, or samples in a project folder and describe the music you want. An AI agent writes `song.py`, renders a WAV, per-thread stems, and a JSON report, and iterates from the report. The script is the source of truth: seeded randomness and a virtual clock make every render byte-identical.

## Music made with Monochord

These releases were composed by AI agents (an LLM) writing Monochord scripts, under the direction of the project's author, who wrote the briefs, listened to every render, gave revision notes and chose the final takes. Monochord doesn't use generative audio models. The engine is a NumPy synthesiser plus a sampler for openly licensed samples, and given the same script and sample library it renders identical audio every time.

- *Risonanze: Romantic Preludes in Pure Harmonics*: [YouTube](https://youtu.be/7-rWJeCX1EI) · [scripts](https://github.com/partially-human/monochord-pub-projects/tree/main/preludes-spectral)
- *The Eleventh Harmonic*: [YouTube](https://youtu.be/W4xdPdbZ9-g) · [scripts](https://github.com/partially-human/monochord-pub-projects/tree/main/eleventh-harmonic) (includes the author's own vocals)

Full composition scripts live in [`monochord-pub-projects`](https://github.com/partially-human/monochord-pub-projects) and render out of the box with Monochord's built-in synthesisers (with instructions to reconstruct the open-licensed sample packs).

## Install

```bash
git clone https://github.com/partially-human/monochord-daw.git && cd monochord-daw
python -m venv .venv && source .venv/bin/activate
pip install -e .        # Python 3.9+, numpy only
monochord demo
```

On systems with an externally managed Python (PEP 668), use a virtual environment as above or `pipx install -e .`.

## Compose with an agent

```bash
monochord init my_song/      # creates project folders + AGENTS.md (the agent guide)
cd my_song && <your agent>   # ask for music; the agent edits song.py
```

The CLI loop the agent uses:

```bash
monochord inspect --json                                           # inspect project assets
monochord check song.py --audio --json                             # dry run: errors, warnings, levels
monochord render song.py -o render/song.wav --stems render/stems --json
monochord api                                                      # exact DSL reference
monochord guide [topic]                                            # sounds, expressive, groove, theory, sounddesign, midi, suite, suggest
```

## Listen and review (`monochord play` & `monochord suggest`)

```bash
monochord play               # open interactive player for this project (or a suite / WAV / MP3)
monochord play --windowed    # open in a resizable window instead of full-screen
monochord suggest            # review and A/B agent-proposed 10-20 s passage changes
```

`monochord play` displays a live log-frequency spectrogram alongside scrolling, syntax-highlighted code for each stem, tracks bar, beat, BPM, and section, lets you A/B previous renders in `render/` (`1–9`), and copies the exact `script · Bar · Beat · stem:line` reference (`c` or click) to paste straight back to your agent.

`monochord suggest` lets the agent propose local `10–20 s` changes in `_suggestions/` without touching `song.py` or `render/song.wav`. Open the player to audition each proposal spliced seamlessly into the full song (`Enter` plays with 3 s pre-roll, `Tab` flips original/suggestion on the fly, `y`/`x` marks accepted or rejected), then tell your agent to *"implement the approved suggestions"*.

*(Optional system libraries for `monochord play` and `monochord suggest`: `SDL2`, `Cairo`, and `Pango`. Headless rendering only needs `numpy`.)*

## Example (`song.py`)

Unlike Sonic Pi, there is no `live_loop`. Parallel parts are deterministic `@in_thread` blocks inside `run_track`.

```python
from monochord import *

with run_track("render/song.wav", play_after=False):
    use_bpm(120)

    @in_thread(name="drums")
    def drums():
        for _ in range(16):
            sample("kick", amp=0.5); sleep(0.5)
            sample("snare", amp=0.4); sleep(0.5)

    @in_thread(name="bass")
    def bass():
        for n in [36, 36, 43, 41] * 4:
            play(n, synth="saw", cutoff=70, release=0.8, amp=0.3)
            sleep(1)

    with section("chords", bars=4):
        with fx("reverb", room=0.8, mix=0.3):
            play(chord("C4", "minor7"), sustain=bars(3), release=1, amp=0.15)
```

## What's included

- **Native Python/NumPy engine** — no external synth dependencies; deterministic `pcm16`, `pcm24`, and `float32` stereo/mono renders.
- **12 synths & 17 effects** — `sine`, `saw`, `square`/`pulse`, `tri`, `dsaw`, `fm`, `additive`/`modal`, `piano`, `pluck`, `formant`, `noise`, `pink_noise`; beat-timed ADSR, filter/FM/breakpoint envelopes, slides, vibrato, and shared send/insert buses.
- **Samples & MIDI** — bundled drum kit, multi-sample instruments (`sample_instrument`) with velocity layers, looping, and release tails, plus MIDI import and microtonal MIDI export.
- **Timing & phrasing** — groove/swing, tempo maps, dynamics, `Voice` legato lines, chords, scales, and microtones.
- **Tools** — `monochord play` (interactive player), `monochord suggest` (interactive A/B suggestion review), `monochord audition` (synth/recipe browser), `monochord compare` (reference audio analysis), `monochord stitch` (multi-movement suites), and automatic `_backups/` versioning on render.

## Development

```bash
.venv/bin/python -m unittest discover tests
```

- [`AGENTS.md`](AGENTS.md) — developer and coding-agent guidelines
- [`project-plan.md`](project-plan.md) — roadmap and triage bar
- [`QUICKFIXES.md`](QUICKFIXES.md) — small verified bugs
- [`monochord/agent_guide.md`](monochord/agent_guide.md) — guide copied into new projects
