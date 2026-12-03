# AGENTS.md: Monochord developer guidelines

## What this is

Monochord is a Python reimplementation of Sonic Pi's composition model. It is the scripting and rendering layer of an agent-driven Linux DAW:

1. The user puts MIDI, audio and samples in a project folder.
2. An LLM agent writes `song.py`.
3. `monochord check` and `monochord render` produce audio, stems and a JSON report.
4. The agent reads the report, never the audio, and iterates.

Evidence comes from real composition projects (standalone tracks, sampled-instrument pieces and multi-movement suites) and from `test-automation/` (the 10-project simulated user test below, primarily for **bug discovery**). Multi-movement suites, successive versions of one project, or multi-agent audits that share one prompt count as one data point for feature requests; simulated-user repros count individually as bugs, while feature requests need recurrence across runs or an independent real project. Human listening notes outrank agent "listening reports" written from telemetry. Verify every agent claim against the code with a deterministic repro: bug reports are usually real, whereas guessed root causes and feature requests often aren't.

If `AGENTS.local.md` exists in the repository root (gitignored), read and follow it as well for maintainer-local regression projects and workflow checks.

Read these before changing anything:
- **`project-plan.md`**: priorities, most important first. A DSL addition must pass the triage bar at its end.
- **`QUICKFIXES.md`**: known small bugs. Delete an entry when you fix it. Do these before the priorities.
- **`monochord/agent_guide.md`**: what the composing agent sees. Its template is run by the tests.

## Principles

- **The script is the source of truth.** Renders must be reproducible: seeded randomness, and no wall-clock dependence offline. The same script and seed must give byte-identical output.
- **Text-first, loud errors.** The consumer is an LLM reading stdout/stderr and JSON. Raise specific exceptions that name the bad value and list the valid choices. Never silently ignore an unknown parameter.
- **`check` and `render` agree.** Anything `check` accepts must render without hanging. Neither may leave files or threads behind, with one exception: a successful `render`/`run` copies the script into `_backups/`.
- **Small surface.** Every exported name costs context tokens in every agent session. Musical decisions, genre idioms and instrument personalisation belong at the project level (`song.py` / `palette.py`), not as library presets. Before adding a DSL function, read the triage bar at the end of `project-plan.md`. Usually an example in the guide is the right answer. Pruning counts as much as adding: an export, preset name or alias that no recent project uses, or that duplicates another call, should go (warn in `check` for one release when real scripts depend on it). Named presets (grooves, sample aliases) are surface too. The engine supplies mapping, looping and timing primitives so that projects can personalise sounds themselves.
- **Synth-agnostic DSL.** Never branch on backend class names. Use the `AudioBackend` capability methods (`resolve_synth`, `synth_params`, `fx_params`, `sample_params`, `end_fx`).
- **Primitives over presets.** Prefer one engine capability that many sounds use (a filter envelope, an additive synth) to a named instrument or genre helper. Never let the guides favour one synth, scale family or culture: agents copy whatever is documented most vividly.
- **Reports must reflect what is heard.** Agents can't listen. A level in a report must be measured from the audio, not taken from the `amp=` arguments, and every synth at the same `amp` should be about equally loud.
- **Warnings are orders.** The guide tells agents to fix every warning, so a warning that fires on correct music costs real work (e.g., warning "envelope outlasts sample" on naturally decaying one-shots). A warning must fire only when its lever would help, and name only levers present in the script; otherwise make it `info` or drop it.
- **Metrics get optimized, so make them hard to game.** Agents chase every number they are shown. A metric must not improve when the music gets worse (such as raising dynamic-range scores by flattening a climax). Suggestions may name only params that exist and only mix levers, never "add a part" or "add partials" to match a reference.
- **No new process-global mutable state.** Session, render context and RNG are per thread or per session; keep it that way. A bounded, read-through cache of immutable file contents (decoded WAVs keyed by path and mtime) is not state.
- **numpy is the only dependency.** Don't add pure-Python DSP paths or new dependencies. No external synth engines: better sound comes from the native engine.

## Layout

```
monochord/
  cli.py            monochord run|check|render|compare|stitch|inspect|api|guide|init|doctor|demo|audition|play
  audition.py       interactive TUI (`curses`) and headless synth/recipe audition tool (human-only)
  player.py, player_gui.py   `monochord play`: interactive player, spectrogram and DSL line tracer (human-only; SDL2/Cairo via ctypes, optional)
  compare.py        reference WAV vs rendered synth comparison and `--fit additive|modal` extraction
  demo.py           bundled demo track
  runner.py         shared script runner for check and render (timeout, thread abort, stdout cap)
  check.py          dry run behind `monochord check`
  render.py         offline render, stems, excerpts, JSON report
  stitch.py         `monochord stitch`: joins movement WAVs into a suite, per-movement LUFS
  loudness.py       peak / true peak / RMS / BS.1770 LUFS
  api_spec.py       `monochord api`, generated by introspection (never hand-maintained)
  project.py        project folder, asset manifest, `monochord init` (copies agent_guide.md into AGENTS.md)
  agent_guide.md    the composing agent's core guide (≤ 8 KB); guides/*.md are `monochord guide <topic>` (sounds, expressive, groove, theory, sounddesign, midi, suite)
  theory.py         opt-in submodule (not in `from monochord import *`); production.py is a deprecated `bus` re-export
  core/             notes, clock, tempo maps, groove, dynamics, samples, midi
  dsl/              the DSL: notes, time, fx, sample, voice, threads, context (TimelineContext), params (_resolve_event_params), rings
  backend/base.py   AudioBackend interface and capability hooks
  backend/native/   numpy synth: oscillators, envelopes, fx, engine (mixer, limiter, stems), player
  samples/          bundled starter kit (.wav) and its generator
tests/              one test_*.py per area, unittest (no pytest)
```

## Conventions

- **Audio.** 44.1 kHz, 16-bit PCM default output (`'<h'`, TPDF-dithered; `pcm24` and `float32` optional), A4 = 440 Hz. Voices are summed as floats, then pass through the master soft limiter. Reports carry `pre_limiter_peak`, so never hide clipping.
- **Time.** All DSL durations are in **beats**; convert to seconds only in the clock. Effect parameters that are durations are beats too; mark any exception with its `unit` in `monochord api`.
- **Units.** One rule per parameter, stated the same way in the code, the docstring, `monochord api` and the agent guide.
- **Docstrings are the API doc.** `monochord api` introspects signatures and docstrings, so every public function needs one, with units. Unknown synth, fx or sample params must fail in `monochord check` with the valid list.
- **numpy only.** All DSP runs on numpy arrays (`render_array`, `FXProcessor.process`, voice and sample mixing). Don't add pure-Python DSP fallbacks.

## Testing

```bash
.venv/bin/python -m unittest discover tests                 # full suite (system python3 may lack numpy)
.venv/bin/python -m unittest tests.test_samples -k loop      # one area while iterating
.venv/bin/python -m unittest discover tests --durations 10   # find slow tests (Python 3.12+)
```

- Keep the full suite under ~30 s on Python 3.9, 3.12 and 3.14. No single test should take more than ~2 s: use `render_array`, short buffers and numpy reductions. Put wall-clock benchmarks behind `MONOCHORD_FULL_BENCHMARK`.
- Every bug fix starts with a failing test, and every feature lands with tests. Do not write tests that assert transient roadmap prose in `project-plan.md` or `QUICKFIXES.md`.
- Anything measured in beats must be tested in three places: at the start, inside a `tempo_map` entered mid-piece, and inside a `bus(fx=...)`.
- Synth parity tests cover every synth. If one must be exempt, say why in a comment next to the list.
- For audio tests, render to memory or a temp WAV, then assert length, rate, non-silence and, where it matters, byte-identical output for the same seed. Don't assert the same report field through both `check` and `render` unless the paths differ.
- If you change `agent_guide.md` or `guides/*.md`, make sure every code block passes `monochord check --audio` with zero warnings.
- Synth or FX changes: render the result and have the human listen before release (`monochord audition`), naming the synth, notes and params they should judge, since timbre quality can't be tested. Also check loudness (RMS within ±2 dB of `sine` at equal `amp`), stability (no peak above 1.5 across the MIDI range) and block continuity (rendering in 4096-frame chunks equals one call; `TestBlockContinuity`).
- `monochord api` is generated, and `TestSynthSpecMatchesCode` keeps `api_spec.py` synth param defaults equal to `Oscillator.__init__`. Agents trust these defaults literally.
- Tests that run guide code or templates must `chdir` to a temp dir: scripts write relative paths (`render/song.mid`).

## Workflow

- Work in priority order: `QUICKFIXES.md` first, then `project-plan.md` top down.
- **Commit after each quickfix and after each priority** (or each numbered item of a large priority), with the full suite green. One logical change per commit, and a message naming it (`Quickfix 1: ...`, `Priority 2.1: ...`). In the same commit, delete the QUICKFIXES entry or mark the plan item `[Done]`. Don't batch several priorities into one commit.
- Performance work: record before/after timings of the benchmark named in the plan in the commit message.
- Realism, MIDI, sampler or master-output work: run local regression projects if configured in `AGENTS.local.md`, and ask the human to listen to a named excerpt before calling it done.
- Bump the version in `pyproject.toml` and `monochord/__init__.py` only for a release, in its own commit.

## Simulated User Test ("run automated test" / "simulated user test")

When asked to **"run automated test"** or **"simulated user test"**, follow `.agents/skills/simulated-user-test/SKILL.md` (`.claude/skills/simulated-user-test` is a symlink to it):
1. `test_harness.py prepare --json` nukes and recreates `test-automation/`, prints `monochord.__version__`, and writes `test-automation/draws.json`: random style seeds and composer personas drawn fresh each run. Subagent temperature can't be set from either client, so this injected randomness is how the skill enforces variety.
2. A brief-generator subagent turns the draws into `test-automation/projects.json` (7 standalone + 3 two-movement suites, 30 s–11 min per script, simple and advanced prompts).
3. `test_harness.py init --spec test-automation/projects.json` scaffolds the projects.
4. Ten isolated composing subagents (they never read `monochord/*.py`, `tests/` or `project-plan.md`) compose, render, and write `FEEDBACK_<version>.md` and `FEEDBACK.md`.
5. `test_harness.py verify` checks the outputs and records feature usage. Then triage the feedback into `QUICKFIXES.md` and `project-plan.md` as Product Owner, verifying every claim with a repro.
