# Monochord Roadmap

Work in strict order: **`QUICKFIXES.md` first**, then **Priorities** top down. Commit each numbered item separately.

## Priorities

### Priority 1 [Done]: Interactive suggestion review (`monochord suggest`)

Let the composing agent propose local `10–20 s` musical changes to an individual `song.py` without touching the live script or master `render/song.wav`, let the human listen to the full song and switch on the fly between original and suggestion in a decluttered `SDL2`/`Cairo` player, mark each suggestion accepted or rejected, and later tell the agent to *"implement the approved suggestions"*. Zero new DSL exports in `from monochord import *`.

- **1.1 [Done]: Suggestion workspace, fast excerpt render, diff analysis, and CLI (`monochord/suggest.py`, `monochord/cli.py`, `monochord/project.py`, `monochord/player.py`)**
  - **Single-project scope:** `monochord suggest` accepts a standalone project directory or an individual `.py` script (including a single movement folder/script inside a larger project), and rejects stitched suites (`suite.wav` / multi-movement root without a target script) with an actionable error naming the movement scripts.
  - **Workspace hygiene:** Store all artifacts under `<script_dir>/_suggestions/`. Add `_suggestions` to `_SKIP_DIRS` in `monochord/project.py` so `monochord inspect` never indexes suggestion WAVs/scripts as project assets, and ensure `monochord play` audio-slot discovery ignores `_suggestions/`.
  - **Per-suggestion layout & schema:** Each proposal lives in `_suggestions/<id>/` (`s01_short_slug` ordering) with:
    - `song.py`: complete, self-contained copy of the target script with one coherent change applied (never mutates the project's `song.py`, `render/song.wav`, or shared helper modules).
    - `suggestion.json`: agent-authored fields (`id`, `title`, `summary`, `rationale`, `start_s`, `duration_s`, and optional `section`, `scope`, `implementation`) plus CLI-computed fields (`clip_start_s`, `clip_end_s`, `pad_pre_s`, `pad_post_s`, `detected_change_s`, `timing_matches`, `orig_duration_s`, `sug_duration_s`, `diff_stems`, `diff_lines`, `line_status`, `baseline_sha`, `rendered_at`, `warnings`).
    - `clip.wav`: fast-rendered excerpt WAV covering `[start_s, start_s + duration_s]` (plus a small ~25 ms crossfade pad on each side where available) at the baseline's sample rate and channel count.
    - `song.diff`: unified diff between `song.py` and `_suggestions/<id>/song.py`.
  - **Duration bounds & fast rendering:** Enforce `10.0 <= duration_s <= 20.0` (relaxing the `10.0 s` floor only when `< 10.0 s` remains before the end of the track, with a hard `> 0` check). Render `clip.wav` via the native engine's fast-forward excerpt path (`from_seconds` / `to_seconds`, which fast-forwards active voices and pre-rolls FX tails for `2–4 s` instead of rendering the full track), executing a temporary dot-prefixed copy inside `<script_dir>/` with `--no-backup` and `--no-midi` so relative imports and sample paths resolve cleanly without leaving files or `_backups/` entries behind. If `render/song.wav` is missing, fail clearly (or render baseline when `--render-baseline` is passed).
  - **Timing & audible-diff verification:** Run `trace_movement_script` (dry run) on both `song.py` and `_suggestions/<id>/song.py`:
    - Set `timing_matches = True` only when total timeline duration, tempo segments, meter changes, and section boundaries at and after `start_s + duration_s` match within `10 ms`; otherwise `timing_matches = False` (arbitrary timing/duration edits are allowed, and this flag governs end-of-clip playback behavior).
    - Compare `clip.wav` against the corresponding `[start_s, start_s + duration_s]` slice of `render/song.wav`: record `detected_change_s` (first sustained `>-50 dBFS` RMS window difference) and fail validation / `suggest render` with a loud error if no audible difference exists inside the window.
    - Compute `diff_stems` by combining AST/unified-diff line ranges (mapping edits inside helper functions to the `@in_thread` / `main` stems that call them) with dry-run `StemTrace` event/FX diffs inside the window, so unchanged stems are excluded. Record per-line diff status (`added`, `modified`, `deleted_after`) for live code highlighting.
  - **CLI subcommands (`monochord suggest`):**
    - `monochord suggest [target] [--start SEC] [--windowed]`: launches the interactive review GUI (default when no subcommand is given).
    - `monochord suggest render [target] [<id> | --all] [--json]`: validates `suggestion.json` and `10–20 s` bounds, traces both scripts, excerpt-renders `clip.wav`, writes `song.diff` and computed metadata, and exits non-zero on script errors or silent/no-op diffs.
    - `monochord suggest status [target] [--json]`: prints all suggestions merged with `_suggestions/decisions.json` (`accepted`, `rejected`, `pending`), `stale` status (`baseline_sha != sha256(song.py)`), `diff_stems`, and patch paths for the agent's implementation pass.
    - `monochord suggest clear [target] [--json]`: deletes `_suggestions/` once approved changes have been implemented and re-rendered.
  - **Tests (`tests/test_suggest.py`):** Cover `10–20 s` validation (and track-end clamping), suite rejection, `_suggestions` exclusion in `monochord inspect` and `play` slots, fast excerpt render parity, silent-proposal failure, `timing_matches` true vs false detection (tempo/sleep edits), helper-to-stem diff attribution, `status --json`, and `clear`.

- **1.2 [Done]: Full-song splice & on-the-fly A/B transport controller (`monochord/suggest.py`)**
  - **Full-song baseline + isolated 1-by-1 suggestion splice:** Stream the full `render/song.wav` via `SeekableWavReader` so the user can listen anywhere in the piece. Only the currently selected suggestion is active when toggled to `SUGGESTION` (`AFTER`); all other suggestions stay bypassed until selected.
  - **Seamless crossfade & instant A/B flip:**
    - Playing across `start_s` with `SUGGESTION` active crossfades (~20 ms equal-power/linear ramp, sample-accurate in the audio feeder) from `render/song.wav` into `clip.wav`.
    - Pressing `Tab` (or `a` for suggestion / `b` for original) while inside `[start_s, start_s + duration_s]` flips on the fly at the exact playback offset with a ~20 ms crossfade and flushes queued SDL audio cleanly so switching feels instantaneous. Outside the window, `Tab` / `a` / `b` arms which source will play when `start_s` is reached.
    - At the end of the suggestion window (`start_s + duration_s`):
      - If `timing_matches` is `True`: seamlessly crossfade (~20 ms) back into `render/song.wav` at `start_s + duration_s` and keep playing the rest of the song.
      - If `timing_matches` is `False` (suggestion altered duration or tempo): apply a clean ~30 ms fade-out at the end of `clip.wav` and pause playback at the window end rather than splicing into misaligned baseline audio.
  - **Browse vs audition navigation:**
    - `j` / `k` (or `↑` / `↓`) selects the next/previous suggestion in the list, updating the rationale panel and diffed-stem scroller **without interrupting or seeking** ongoing audio playback (if playback was mid-splice in the previous suggestion, smoothly crossfade back to `render/song.wav`).
    - `Enter` (or clicking a suggestion's marker pill on the timeline, or `c` to jump straight to `start_s`) seeks to `max(0.0, start_s - 3.0)` (3 s of original `song.wav` pre-roll), arms `SUGGESTION` mode, and starts playback so the transition at `start_s` is heard in full mix context.
  - **Single-key decisions:** `y` (`accepted`), `x` (`rejected`), and `u` (`pending`) atomically update `_suggestions/decisions.json` (`status`, `decided_at`, `baseline_sha`) immediately on keypress. No text-input modals in SDL2; user refinements are given in chat when asking the agent to implement.
  - **Tests (`tests/test_suggest.py`):** Headless unit tests for sample-frame splice crossfades at `start_s` and `end_s`, mid-window `Tab` A/B flip sample continuity, `timing_matches=False` fade-and-pause behavior, non-interrupting `j`/`k` selection vs `Enter` pre-roll seek, and atomic `decisions.json` persistence.

- **1.3 [Done]: Decluttered `SDL2` + `Cairo` suggestion UI (`monochord/player_gui.py`)**
  - Reuse `player_gui.py`'s existing `ctypes` `SDL2` + `Cairo` + `PangoCairo` bindings, HiDPI surface management, and pre-rendered code surface cache in a dedicated uncluttered layout (**no spectrogram**, **no unchanged stem panels**):
    1. **Top Transport & Full-Song Timeline Bar:** Track title, Bar / Beat / BPM / Meter / Section readout, prominent `ORIGINAL` vs `SUGGESTION` mode pill (illuminated when inside the active `[start_s, end_s]` window), and full-song scrubber showing clickable `[start_s, end_s]` region pills for all suggestions (colored by `accepted` / `rejected` / `pending`, with the selected suggestion highlighted and a distinct vertical marker at `start_s`).
    2. **Suggestion List & Rationale Sidebar:** Left/top-left list of suggestions (`✔` / `✘` / `·`, ID, title, `MM:SS` + duration, and subtle badge if timing-altered or stale) paired with the selected suggestion's `title`, `summary`, `rationale`, `scope`, and concise keybind legend (`j/k` browse · `Enter` play w/ 3s pre-roll · `Tab` flip A/B · `Space` play/pause · `←/→` ±5s · `y` accept · `x` reject · `u` pending · `d` full diff · `q` quit).
    3. **Diffed-Stems Live Scroller + `[d]` Full Diff Toggle:** Main code area shows live-scrolling syntax-highlighted stem panels **exclusively** for `diff_stems` (tracking the suggestion's `MovementTrace` when `SUGGESTION` is audible and the baseline `MovementTrace` when `ORIGINAL` is audible), tinting added/modified lines in green/amber with gutter markers and marking deletion sites cleanly; if an edit only touches top-level helpers/constants with 0 stem events, fall back automatically to the unified diff pane. Pressing `d` toggles a scrollable syntax-colored unified diff (`song.diff`) across the code area.
  - **Tests (`tests/test_suggest_gui.py` / headless `Cairo` frame tests):** Render frames into offscreen `ARGB32` numpy buffers (matching existing `player_gui` headless tests) asserting zero spectrogram queries, only `diff_stems` columns rendered, region pill hit-testing, `ORIGINAL`/`SUGGESTION` indicator states, and `[d]` unified diff rendering.

- **1.4 [Done]: Minimal `agent_guide.md` trigger & `monochord guide suggest` (`monochord/agent_guide.md`, `monochord/guides/suggest.md`, `monochord/cli.py`)**
  - **Keep `agent_guide.md` lean (`<= 8 KB`):** Add `suggest` to the `monochord guide <topic>` list in `cli.py` and `agent_guide.md`, plus one concise workflow line (~100 B, trimming minor prose if needed so `agent_guide.md` stays comfortably `< 8100` bytes): when the user says *"make a suggestion..."* or *"monochord-suggest"* for a passage (`<= 20 s`), or *"implement the approved suggestions"*, run `monochord guide suggest`.
  - **Write `monochord/guides/suggest.md`:** Concise end-to-end agent playbook covering:
    1. When to use `monochord suggest` (single `song.py` or movement script, `10–20 s` audible window, never editing `song.py` or `render/song.wav` during proposal generation).
    2. Authoring `_suggestions/<id>/song.py` + `suggestion.json` (`start_s`, `duration_s` in `10..20`, musical `summary` & `rationale`), running `monochord suggest render --all --json`, and clearing any validation/silent-diff errors.
    3. Prompting the human to review with `monochord suggest` (`Enter` to hear 3 s pre-roll into the change, `Tab` to flip A/B, `y`/`x` to decide).
    4. Handling *"implement the approved suggestions"*: run `monochord suggest status --json`, apply all `accepted` diffs (plus any chat refinements from the user) cleanly into `song.py`, run `monochord check --audio` and `monochord render`, then clean up via `monochord suggest clear`.
  - **Tests (`tests/test_docs.py`):** Verify `agent_guide.md` remains `<= 8192` bytes, `monochord guide suggest` works via CLI, and every ```python block in `guides/suggest.md` passes `monochord check --audio` with zero warnings.

## Triage bar

Every export in `from monochord import *` costs context tokens in every agent session. A new DSL export must pass all four checks:

1. **Evidence across independent projects:** at least two independent projects hit the gap (one simulated-user run counts as one project).
2. **Not a 5-line recipe:** if it can be written cleanly in 3–5 lines with existing primitives, document it in `monochord/guides/` instead.
3. **Primitive over preset:** add one general synthesis, routing, mapping or timing capability rather than a genre preset or instrument wrapper.
4. **Testable in `check` and `render`:** its units, validation and audio effect can be verified deterministically.

Remove unused or duplicate exports when they no longer pull their weight (warn in `check` for one release if existing scripts depend on them).
