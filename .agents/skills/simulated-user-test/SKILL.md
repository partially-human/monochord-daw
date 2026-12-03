---
name: simulated-user-test
description: Runs an automated 10-project end-to-end simulated user test under test-automation/ when the user asks to "run automated test" or "simulated user test". Compatible with both Antigravity (agy) and Claude Code (claude).
---

# Simulated User Test (`run automated test` / `simulated user test`)

When the user asks to **"run automated test"** or **"simulated user test"**, execute this 6-step end-to-end workflow to benchmark Monochord with 10 maximally orthogonal simulated-user composing agents (7 standalone projects + 3 two-movement suites).

## Client Compatibility (`agy` and `claude`)

This workflow runs natively inside whichever coding agent CLI is active:
- **Antigravity (`agy`)**: Spawn subagents using `invoke_subagent(TypeName="self", Model=..., Role="...", Prompt="...")`, passing `Model="flash"` for `"flash"` tier and `Model="inherit"` for `"pro"` tier (`Model="pro"` can hit regional 404s when a preview model is restricted, whereas `"inherit"` uses the active frontier session model). Wait for all spawned subagents to report completion.
- **Claude Code (`claude`)**: Spawn subagents using the `Agent` / `Task` tool (`subagent_type="general-purpose"`, `model="sonnet"` for `"flash"` tier and `model="opus"` for `"pro"` tier, `description="...", prompt="..."`). Launch independent subagents in parallel tool calls within a single assistant turn.

---

## Step 1 — Nuke & Prepare `test-automation/`

Always start from a completely clean `test-automation/` directory and determine the installed Monochord version (`monochord.__version__`):

```bash
.venv/bin/python \
  .agents/skills/simulated-user-test/scripts/test_harness.py prepare --json
```

This deletes `test-automation` (`rm -rf`) if it exists, creates a fresh `test-automation/` directory, and writes `test-automation/draws.json` containing:
- `style_seeds`: 10 style seeds sampled **without replacement** across all six axes (`tradition`, `ensemble`, `context`, `pulse`, `mood`, `twist`).
- `personas`, `workflow_ids`, `model_tiers`: 10 distinct cognitive/workflow archetypes (API-only impatient coder, casual hobbyist, Sonic Pi migrant, guide literalist, asset arranger, revision debugger, perfectionist mixer, theory/tuning specialist, DSP edge explorer, broadcast producer) split across `4 × "flash"` and `6 × "pro"` model tiers.
- `slot_plan`: pre-stratified 10-slot blueprint (~30 minutes total audio budget across 13 scripts so DSP stays fast while covering miniatures `<= 1.5m`, mid-length `2–4m`, and long-form `>= 7m`), with 10 distinct starting-state `mode`s (`sampled_velocity_instrument`, `sampled_manifest_loop`, `midi_pedal_sketch`, `midi_multitrack`, `ir_and_stem_loop`, `reference_tone_match`, `brownfield_revision`, `mono_or_24bit_deliverable`, and pure-synth greenfield).

Pass `--seed N` only to reproduce an earlier run.

---

## Step 2 — Two Parallel De-Correlated Brief-Generator Subagents (5 + 5 Diverse Prompts)

To prevent a single authorial LLM context from giving all 10 briefs the same phrasing and hidden assumptions, spawn **two independent `flash` subagents in parallel**:
- `Role="Project Brief Generator A"` (`Model="flash"`): writes slots `0..4` (`slot` 1–5 from `draws.json`) to `test-automation/projects_a.json`.
- `Role="Project Brief Generator B"` (`Model="flash"`): writes slots `5..9` (`slot` 6–10 from `draws.json`) to `test-automation/projects_b.json`.

### Subagent Prompt Template for Step 2 (adapt slice `0..4` -> `projects_a.json` and `5..9` -> `projects_b.json`)

> You are an independent music director designing 5 distinct composition briefs for Monochord `<version>`.
> Do NOT read existing projects, `monochord/*.py`, or `project-plan.md`. Read `test-automation/draws.json` and turn slots `<start>..<end>` (`style_seeds[i]`, `personas[i]`, and `slot_plan[i]`) into `{"projects": [ ...5 objects... ]}` written to `test-automation/<outfile>.json`:
>
> 1. **Follow `slot_plan[i]` exactly**:
>    - Copy `"type"` (`"single"` or `"suite"`), `"complexity"` (`"simple"` or `"advanced"`), `"mode"`, `"workflow_id"`, `"model_tier"`, and `personas[i]` -> `"persona"` verbatim from `draws.json`.
>    - Use `slot_plan[i]["target_duration_minutes"]` (and `"movement_durations_minutes"` for the 2 movements of any `"suite"` slot) so the run stays inside the ~30-minute total render budget while spanning `0.5–11.0` minutes.
> 2. **Use `style_seeds[i]` and `slot_plan[i]["asset_hint"]`, not generic defaults**:
>    - Combine all six axes (`tradition`, `ensemble`, `context`, `pulse`, `mood`, `twist`) into a distinct `"style"` and coherent brief.
>    - Weave `slot_plan[i]["asset_hint"]` naturally into the user's request! When `mode` provides pre-populated user files (`samples/klavier/`, `samples/reed_consort/regions.json`, `midi/sketch.mid`, `midi/duet_sketch.mid`, `audio/chamber_ir.wav`, `audio/perc_loop.wav`, `audio/bell_ref.wav`, or an existing rough `song.py` + `REVISION_NOTES.md`), write the prompt as a real user referring to those files in their folder.
> 3. **Prompt voice (`"simple"` vs `"advanced"`)**:
>    - For `"simple"` slots: write a casual, slightly underspecified 1–3 sentence user request (mood, instrumentation, duration, and any pre-existing folder file) with zero Monochord DSL function names.
>    - For `"advanced"` slots: write an opinionated musical and production brief drawn naturally from `draws.json` and `asset_hint` without mandating a fixed checklist of submodule symbol names:
>      - Rhythmic/temporal goals when `pulse` or `twist` calls for them (polyrhythms, odd meters, rubato phrasing, tempo shifts).
>      - Pitch/tuning/formal goals when `tradition` or `twist` calls for them (microtonal or pure-interval tunings, motivic development, cross-movement recall).
>      - Timbral/asset goals matching `ensemble` and `mode` (velocity/release-sampled keyboards, looped manifest regions, MIDI sustain/arrangement, impulse-response spaces, or reference-tone matching).
>      - Production/routing goals matching `context` and `persona` (multi-bus stem mixing, dynamic range and headroom arcs, mono/24-bit deliverables, or fixing a flawed draft).
>      - Let composing agents choose their own primitives organically; keep `"features": []` unless the user prompt itself explicitly names a DSL symbol.
> 4. **Feedback reminder**: remind the composing agent to write `FEEDBACK_<version>.md` (and `FEEDBACK.md`) in its project root.

After both finish, validate the combined 10-project specification:

```bash
.venv/bin/python \
  .agents/skills/simulated-user-test/scripts/test_harness.py \
  validate --spec test-automation/projects_a.json --spec test-automation/projects_b.json
```

---

## Step 3 — Scaffold All 10 Projects & Seed User Assets

Initialize all 10 project folders and deterministically synthesize their user assets (`samples/`, `midi/`, `audio/`, `repros/`, and brownfield drafts) in `< 0.3 s`:

```bash
.venv/bin/python \
  .agents/skills/simulated-user-test/scripts/test_harness.py \
  init --spec test-automation/projects_a.json --spec test-automation/projects_b.json
```

(`init` merges and validates the specs, writes normalized `test-automation/projects.json`, preserves `draws.json`, scaffolds all 7 standalone projects and 3 suites, and seeds each slot's `mode` files.)

---

## Step 4 — Launch 10 Orthogonal Composing Subagents

Spawn **10 independent composing subagents** in parallel (using each project's `model_tier` from `test-automation/projects.json`: `"flash"` or `"pro"`).

### Strict Isolation & Anti-Homogeneity Rules

- **Allowed directory**: `test-automation/<slug>/` (including `test-automation/<slug>/repros/` for bug probes — **never** `/tmp/`).
- **Allowed CLI**: `.venv/bin/monochord` (`inspect`, `api`, `guide`, `check`, `render`, `stitch`, `compare`).
- **Strictly Forbidden**: Reading `monochord/*.py`, `tests/`, `project-plan.md`, `QUICKFIXES.md`, or other projects in `test-automation/`.
- **Respect Persona Divergence**: Do **not** give every subagent an identical `guide`-reading checklist in its launch prompt — let `PROMPT.md`'s *Your Persona* rules govern whether the agent skips guides (`api_only_impatient`), follows guides literally (`guide_literalist`), ports live-coding patterns (`sonic_pi_migrant`), debugs a rough draft (`revision_debugger`), or mixes by section telemetry (`perfectionist_mixer`).

### Subagent Prompt Template (Standalone Project)

> You are a simulated external user working in `test-automation/<slug>`.
>
> **Strict Isolation Rule**: Work ONLY inside `test-automation/<slug>` (save any bug repro scripts in `test-automation/<slug>/repros/`, never `/tmp/`). Do NOT read `monochord/*.py`, `tests/`, `project-plan.md`, or anything outside your project folder. Use `.venv/bin/monochord` directly.
>
> 1. `cd test-automation/<slug>` and read `PROMPT.md` and `AGENTS.md` (plus `REVISION_NOTES.md` if present).
> 2. Follow the **Your Persona** workflow rule in `PROMPT.md` strictly while inspecting the folder, exploring the API/docs, and writing or revising `song.py` to fulfill `PROMPT.md` at the target duration.
> 3. For fast iteration on pieces over 2.5 minutes, use windowed `.venv/bin/monochord check song.py --audio --section <name> --json` while dialing in sections, then run one full `.venv/bin/monochord check song.py --audio --json` to clear all warnings before rendering.
> 4. Render `render/song.wav` (and any deliverable variants requested in `PROMPT.md`) with `.venv/bin/monochord render ... --json`.
> 5. Write `FEEDBACK_<version>.md` AND copy it to `FEEDBACK.md` in `test-automation/<slug>/`, following all 7 sections in `PROMPT.md` (including runnable `repros/*.py` for any bugs, the >5-line workaround bar for feature requests, and the trailing fenced `json` triage block).

### Subagent Prompt Template (2-Movement Suite Project)

> You are a simulated external user composing a 2-movement suite in `test-automation/<slug>`.
>
> **Strict Isolation Rule**: Work ONLY inside `test-automation/<slug>` (save any bug repro scripts in `test-automation/<slug>/repros/`, never `/tmp/`). Do NOT read `monochord/*.py`, `tests/`, `project-plan.md`, or anything outside your suite folder. Use `.venv/bin/monochord` directly.
>
> 1. `cd test-automation/<slug>`, read `PROMPT.md` and `AGENTS.md`, and run `.venv/bin/monochord guide suite`.
> 2. Follow the **Your Persona** workflow rule in `PROMPT.md` strictly. Create a shared `palette.py` at the suite root (`test-automation/<slug>/palette.py`) with shared motifs, tuning/scale helpers, instrument/sampler helpers, and a shared acoustic space `bus(...)`.
> 3. Compose, check (using `--section <name>` when iterating on longer movements, then full `check --audio --json` with zero warnings), and render both movements:
>    - `<mvt1_slug>/song.py` -> `<mvt1_slug>/render/song.wav`
>    - `<mvt2_slug>/song.py` -> `<mvt2_slug>/render/song.wav`
> 4. Stitch the movements into `suite.wav` at the suite root:
>    `.venv/bin/monochord stitch <mvt1_slug>/render/song.wav <mvt2_slug>/render/song.wav -o suite.wav --json`
> 5. Write `FEEDBACK_<version>.md` AND copy it to `FEEDBACK.md` in `test-automation/<slug>/`, following all 7 sections in `PROMPT.md` (including runnable `repros/*.py` for any bugs, the >5-line workaround bar for feature requests, and the trailing fenced `json` triage block).

---

## Step 5 — Verify Renders, Feature Usage & Cross-Agent Convergence

After all 10 composing subagents finish, run:

```bash
.venv/bin/python \
  .agents/skills/simulated-user-test/scripts/test_harness.py verify
```

`verify` checks and produces:
- All 10 project folders, 16 non-empty valid WAVs (7 standalone + 6 suite movements + 3 stitched `suite.wav`), `palette.py` in all 3 suites, and version-matched `FEEDBACK_<version>.md` + `FEEDBACK.md` in all 10 roots.
- `test-automation/feature_usage.json` (`feature_usage` in `verify --json`): AST scan across every project's final `song.py` and `palette.py` (excluding `_backups/` and `repros/`), splitting symbol/synth/FX counts into `organic` vs `prompted` and listing `unused_exports` (`0/10` usage).
- `test-automation/convergence.json` (`convergence` in `verify --json`): inventories all runnable `repros/*.py` scripts and aggregates reported bugs, friction, and feature requests by subsystem across **distinct model tiers, distinct workflow personas, distinct starting modes, and prompt complexities** (`cross_model_convergence` and `orthogonal_convergence`).

If any project failed to render its WAV or write its feedback file, resume that subagent to finish the missing output and re-run `verify` until all 10 pass. Present the Markdown summary table, convergence table, and feature-usage summary to the user.

## Step 6 — Product Owner Triage

The run exists primarily to discover bugs, and secondarily to detect genuine feature gaps where maximally different agents converge.
1. Run every `repros/*.py` script listed in `convergence.json` (and re-test any bug claim from the 10 feedback files) against the current code. Agents' guessed root causes are often wrong, and they sometimes invent parameters that don't exist.
2. Put verified small bugs in `QUICKFIXES.md` with deterministic repros, and larger verified bugs in `project-plan.md` in priority order.
3. Prioritize friction and feature requests showing **orthogonal convergence** (hit independently across different `model_tier`s, `workflow_id`s, and `mode`s). Per the triage bar in `project-plan.md`, one simulated-user run counts as **one** project data point toward a new export; promote a feature to Priorities when it recurs across runs or matches an independent real project (see `AGENTS.local.md` if present), and record strong single-run candidates under *Later* noting how many projects, models, and personas converged on them.
