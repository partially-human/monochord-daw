# Interactive suggestion workflow (`monochord suggest`)

Use `monochord suggest` when asked to *"make a suggestion..."* or `monochord-suggest` for a local passage (`10–20 s` audible window), or to *"implement the approved suggestions"*.

## 1. Scope & ground rules

- **Single script only**: target one project or movement script (`song.py`, `<mvt>.py`, or its folder)—never a stitched `suite.wav` or suite root (target e.g. `mvt2/song.py`).
- **Never edit live files during proposals**: leave `song.py`, `render/song.wav`, and `palette.py` untouched. Write everything under `<script_dir>/_suggestions/`.
- **Baseline WAV**: ensure `render/song.wav` (or `render/<mvt>.wav`) exists first, or pass `--render-baseline`.

## 2. Authoring & rendering proposals (`<script_dir>/_suggestions/<id>/`)

Use ordered slugs (`s01_short_slug`, `s02_...`):

1. **`_suggestions/<id>/song.py`** (always named `song.py`, even for `<mvt>.py`): full self-contained copy of the target script with **one coherent change**. Keep helper edits inside this copy; do not edit shared `palette.py`.
2. **`_suggestions/<id>/suggestion.json`** (unknown keys are rejected by `monochord suggest render`):
   - **Required**: `id` (matches `<id>`), `title`, `summary`, `rationale`, `start_s` (seconds `>= 0.0` where the audible change begins), `duration_s` (`10.0` to `20.0`; `< 10.0` allowed only when `< 10.0 s` remains at track end).
   - **Optional**: `section`, `scope` (note if the change recurs elsewhere), `implementation` (exact function/lines to apply).

```json
{
  "id": "s01_lighter_bridge_entry",
  "title": "Thin bridge accompaniment for 4 bars",
  "summary": "Drops low doublings at bar 17 so the lead enters with clearer midrange space.",
  "rationale": "The section A -> bridge seam stacks two mid-register layers at once.",
  "start_s": 32.0,
  "duration_s": 12.0,
  "section": "bridge",
  "scope": "Bars 17-20 here; apply at the bar 41 return if accepted.",
  "implementation": "In bridge_chords() (song.py lines 64-72), omit octave doubling on bars 1-4."
}
```

- **`timing_matches`**: keeping global duration, tempo map, meter, and section boundaries at/after `start_s + duration_s` (`timing_matches: true`) splices seamlessly back into `render/song.wav`. Timing/tempo edits (`timing_matches: false`) are allowed too and cleanly fade out & pause at window end.
- **Render & verify**:

```bash
monochord suggest render --all --json
monochord suggest render [target] <id> --json   # add --render-baseline if baseline WAV is missing
```

`suggest render` writes `clip.wav`, `song.diff`, and computed metadata (`detected_change_s`, `timing_matches`, `diff_stems`, `warnings`, `baseline_sha`). Fix `start_s` or the edit if it fails with zero audible difference in `[start_s, start_s + duration_s]`, and resolve any `warnings` in `suggestion.json`.

## 3. Handing off to the human reviewer

Do not launch the GUI yourself; tell the user to run `monochord suggest` (or `monochord suggest <script_or_dir>`):
- `j`/`k`: browse rationale & live diffed-stem scrollers without interrupting playback.
- `Enter`: play from `start_s - 3 s` pre-roll into the suggestion (`c` jumps straight to `start_s`).
- `Tab` (`a`/`b`): flip `ORIGINAL` ↔ `SUGGESTION` on the fly; `d`: toggle full unified diff.
- `y` / `x` / `u`: mark `accepted` / `rejected` / `pending` (saved live to `_suggestions/decisions.json`).

## 4. Handling *"implement the approved suggestions"*

1. Run `monochord suggest status --json` (or `monochord suggest status <target> --json`).
2. Inspect all `"status": "accepted"` items (checking `"stale"`, `_suggestions/<id>/song.diff`, `_suggestions/<id>/song.py`, `"scope"`, and extra tweaks from chat). Ignore `"rejected"` and `"pending"` items unless instructed otherwise.
3. Apply accepted changes cleanly to `song.py`, verify with `monochord check song.py --audio --json`, re-render master (`monochord render song.py -o render/song.wav --stems render/stems --json`, matching project flags), and clean up `_suggestions/` via `monochord suggest clear`.
