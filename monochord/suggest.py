"""Workspace management, excerpt rendering, timing/diff analysis, and CLI helpers for `monochord suggest`.

Directory layout under `<script_dir>/_suggestions/`:
- `decisions.json`: persistent user review decisions (`accepted`, `rejected`, `pending`).
- `<id>/` (natural-sorted, e.g. `s01_brighter_bridge`):
  - `song.py`: complete, self-contained copy of the target composition script with one change.
  - `suggestion.json`: agent-authored fields (`id`, `title`, `summary`, `rationale`, `start_s`,
    `duration_s`, plus optional `section`, `scope`, `implementation`) merged with CLI-computed
    fields (`clip_start_s`, `clip_end_s`, `pad_pre_s`, `pad_post_s`, `detected_change_s`,
    `timing_matches`, `orig_duration_s`, `sug_duration_s`, `diff_stems`, `diff_lines`,
    `line_status`, `baseline_sha`, `rendered_at`, `warnings`).
  - `clip.wav`: fast-rendered excerpt WAV covering `[clip_start_s, clip_end_s]` at the baseline
    WAV's sample rate, channel count, and sample format.
  - `song.diff`: unified diff between the target script and `_suggestions/<id>/song.py`.

`line_status` schema in `suggestion.json` (1-indexed line numbers on `_suggestions/<id>/song.py`):
```json
{
  "lines": {
    "42": "modified",
    "43": "added"
  },
  "deleted_after": {
    "41": {
      "count": 2,
      "preview": "play('C4', amp=0.2)"
    }
  }
}
```
Here `"lines"` maps 1-indexed suggestion line numbers (as JSON string keys) to `"added"` or
`"modified"`, and `"deleted_after"` maps the suggestion line number immediately preceding a
deletion (`"0"` when deleted before line 1) to `{"count": int, "preview": str}`.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import datetime
import difflib
import hashlib
import json
import math
import os
import re
import shutil
import struct
import threading
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union
import wave

import numpy as np

from monochord.core.samples import get_active_project_path, set_active_project_path
from monochord.dsl.threads import set_session
from monochord.loudness import WavStreamReader, read_wav_info
from monochord.player import (
    ActiveStemState,
    MovementTrace,
    SectionMarker,
    SeekableWavReader,
    StemTrace,
    TimelineMeterMap,
    TimelinePosition,
    _EXCLUDED_SUITE_SCRIPTS,
    _extract_run_track_output_wav,
    _natural_sort_key,
    _trace_movement_script_impl,
    format_beat_in_bar,
    format_mmss,
    trace_movement_script,
    validate_nonneg_seconds,
)
from monochord.render import render_script
from monochord.stitch import _find_script_for_movement_wav, read_wav_suite_manifest

SUGGESTIONS_DIR_NAME = "_suggestions"
DECISIONS_FILENAME = "decisions.json"
SUGGESTION_META_FILENAME = "suggestion.json"
SUGGESTION_SCRIPT_FILENAME = "song.py"
SUGGESTION_DIFF_FILENAME = "song.diff"
SUGGESTION_CLIP_FILENAME = "clip.wav"

MIN_SUGGESTION_DURATION_S = 10.0
MAX_SUGGESTION_DURATION_S = 20.0
CLIP_PAD_SECONDS = 0.025
AUDIBLE_DIFF_WINDOW_S = 0.050
AUDIBLE_DIFF_THRESHOLD_DB = -50.0
ISOLATED_BLIP_DB = -35.0

VALID_DECISION_STATUSES = ("accepted", "rejected", "pending")
_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

AGENT_REQUIRED_STR_FIELDS = ("title", "summary", "rationale")
AGENT_OPTIONAL_STR_FIELDS = ("section", "scope", "implementation")
AGENT_FIELDS: Set[str] = {
    "id",
    "title",
    "summary",
    "rationale",
    "start_s",
    "duration_s",
    "section",
    "scope",
    "implementation",
}
COMPUTED_FIELDS: Set[str] = {
    "clip_start_s",
    "clip_end_s",
    "pad_pre_s",
    "pad_post_s",
    "detected_change_s",
    "timing_matches",
    "orig_duration_s",
    "sug_duration_s",
    "diff_stems",
    "diff_lines",
    "line_status",
    "baseline_sha",
    "rendered_at",
    "warnings",
}
ALLOWED_SUGGESTION_FIELDS: Set[str] = AGENT_FIELDS | COMPUTED_FIELDS

_NON_MOVEMENT_SUBDIRS = {
    "render",
    "stems",
    "samples",
    "audio",
    "midi",
    "video",
    "lib",
    "faust",
    "_backups",
    "_suggestions",
    "__pycache__",
}


@dataclass(frozen=True)
class SuggestTarget:
    """Resolved single-script target and `_suggestions/` workspace directory."""

    script_path: str
    script_dir: str
    suggestions_dir: str
    title: str


def compute_file_sha256(path: str) -> str:
    """Computes the hex SHA-256 digest of `path`."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}_{threading.get_ident()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _atomic_write_json(path: str, data: Dict[str, Any]) -> None:
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    _atomic_write_text(path, text)


def validate_suggestion_id(sug_id: Any, expected_folder: Optional[str] = None) -> str:
    """Validates a suggestion ID as a safe directory slug without path separators."""
    if not isinstance(sug_id, str) or not sug_id.strip():
        raise ValueError(f"suggestion 'id' must be a non-empty string, got {sug_id!r}")
    if sug_id != sug_id.strip():
        raise ValueError(f"suggestion 'id' must not have leading/trailing whitespace: {sug_id!r}")
    if "/" in sug_id or "\\" in sug_id or ".." in sug_id or not _SLUG_RE.match(sug_id):
        raise ValueError(
            f"invalid suggestion id {sug_id!r}; must match [A-Za-z0-9][A-Za-z0-9._-]* with no path separators"
        )
    if expected_folder is not None and sug_id != expected_folder:
        raise ValueError(
            f"suggestion.json 'id' {sug_id!r} does not match directory name {expected_folder!r}"
        )
    return sug_id


# ---------------------------------------------------------------------------
# 1. Target & Baseline WAV Resolution
# ---------------------------------------------------------------------------


def _list_suite_movement_hints(suite_dir: str, suite_wav: Optional[str] = None) -> List[str]:
    """Discovers movement scripts/folders inside a multi-movement suite directory for error hints."""
    abs_dir = os.path.abspath(suite_dir)
    hints: List[str] = []

    if suite_wav and os.path.isfile(suite_wav):
        manifest = read_wav_suite_manifest(suite_wav)
        if manifest:
            for item in manifest:
                sp = item.get("script_path")
                wp = item.get("wav_path")
                cand = sp or (_find_script_for_movement_wav(str(wp)) if wp else None)
                if cand:
                    try:
                        rel = os.path.relpath(os.path.abspath(cand), abs_dir).replace("\\", "/")
                    except ValueError:
                        rel = str(cand)
                    if not rel.startswith("..") and rel not in hints:
                        hints.append(rel)
            if hints:
                return hints

    try:
        entries = sorted(os.listdir(abs_dir), key=_natural_sort_key)
    except OSError:
        entries = []

    # Subfolder movements: `<mvt_dir>/song.py` or single `.py` inside `<mvt_dir>/`
    for entry in entries:
        if entry.startswith((".", "_")) or entry.lower() in _NON_MOVEMENT_SUBDIRS:
            continue
        sub = os.path.join(abs_dir, entry)
        if not os.path.isdir(sub):
            continue
        sub_song = os.path.join(sub, "song.py")
        if os.path.isfile(sub_song):
            hints.append(f"{entry}/song.py")
            continue
        try:
            sub_pys = [
                f
                for f in sorted(os.listdir(sub), key=_natural_sort_key)
                if f.endswith(".py")
                and not f.startswith((".", "_"))
                and f not in _EXCLUDED_SUITE_SCRIPTS
                and os.path.isfile(os.path.join(sub, f))
            ]
        except OSError:
            sub_pys = []
        if len(sub_pys) == 1:
            hints.append(f"{entry}/{sub_pys[0]}")

    # Flat movement scripts: `<suite_dir>/<stem>.py`
    flat_pys = [
        f
        for f in entries
        if f.endswith(".py")
        and not f.startswith((".", "_"))
        and f not in _EXCLUDED_SUITE_SCRIPTS
        and os.path.isfile(os.path.join(abs_dir, f))
    ]
    if len(flat_pys) > 1 or (not hints and flat_pys):
        for f in flat_pys:
            if f not in hints:
                hints.append(f)

    return hints


def _raise_suite_target_error(raw_target: str, suite_dir: str, suite_wav: Optional[str] = None) -> None:
    hints = _list_suite_movement_hints(suite_dir, suite_wav=suite_wav)
    if hints:
        formatted = ", ".join(hints)
        raise ValueError(
            f"monochord suggest targets a single movement/project script, not a multi-movement suite ({raw_target!r}); "
            f"pass an individual movement script or folder instead: {formatted}"
        )
    raise ValueError(
        f"monochord suggest targets a single movement/project script, not a stitched suite ({raw_target!r}); "
        "pass an individual movement's folder or .py script instead"
    )


def _make_suggest_target(script_path: str) -> SuggestTarget:
    abs_script = os.path.abspath(script_path)
    script_dir = os.path.dirname(abs_script)
    stem = os.path.splitext(os.path.basename(abs_script))[0]
    title = (os.path.basename(script_dir) or "song") if stem == "song" else stem
    return SuggestTarget(
        script_path=abs_script,
        script_dir=script_dir,
        suggestions_dir=os.path.join(script_dir, SUGGESTIONS_DIR_NAME),
        title=title,
    )


def resolve_suggest_target(target: str = ".") -> SuggestTarget:
    """Resolves a standalone project directory, movement folder, or `.py` script into a `SuggestTarget`.

    Raises `FileNotFoundError` when `target` (or any composition script inside it) does not exist,
    and `ValueError` naming individual movement scripts when `target` is a stitched `suite.wav` or
    a multi-movement suite root directory without a single target script.
    """
    raw = target or "."
    abs_target = os.path.abspath(raw)

    if not os.path.exists(abs_target):
        raise FileNotFoundError(f"path does not exist: {raw}")

    if os.path.isdir(abs_target):
        suite_wav = next(
            (
                p
                for p in (
                    os.path.join(abs_target, "suite.wav"),
                    os.path.join(abs_target, "render", "suite.wav"),
                )
                if os.path.isfile(p)
            ),
            None,
        )
        song_py = os.path.join(abs_target, "song.py")
        if suite_wav is not None and not os.path.isfile(song_py):
            _raise_suite_target_error(raw, abs_target, suite_wav=suite_wav)

        if os.path.isfile(song_py):
            if suite_wav is not None:
                hints = _list_suite_movement_hints(abs_target, suite_wav=suite_wav)
                non_root = [h for h in hints if h != "song.py"]
                if non_root:
                    _raise_suite_target_error(raw, abs_target, suite_wav=suite_wav)
            return _make_suggest_target(song_py)

        try:
            entries = sorted(os.listdir(abs_target), key=_natural_sort_key)
        except OSError:
            entries = []

        py_cands = [
            f
            for f in entries
            if f.endswith(".py")
            and not f.startswith((".", "_"))
            and f not in _EXCLUDED_SUITE_SCRIPTS
            and os.path.isfile(os.path.join(abs_target, f))
        ]

        sub_mvts: List[str] = []
        for entry in entries:
            if entry.startswith((".", "_")) or entry.lower() in _NON_MOVEMENT_SUBDIRS:
                continue
            sub = os.path.join(abs_target, entry)
            if not os.path.isdir(sub):
                continue
            if os.path.isfile(os.path.join(sub, "song.py")):
                sub_mvts.append(f"{entry}/song.py")
                continue
            try:
                sub_pys = [
                    f
                    for f in sorted(os.listdir(sub), key=_natural_sort_key)
                    if f.endswith(".py")
                    and not f.startswith((".", "_"))
                    and f not in _EXCLUDED_SUITE_SCRIPTS
                    and os.path.isfile(os.path.join(sub, f))
                ]
            except OSError:
                sub_pys = []
            if len(sub_pys) == 1:
                sub_mvts.append(f"{entry}/{sub_pys[0]}")

        if len(py_cands) > 1 or sub_mvts:
            _raise_suite_target_error(raw, abs_target, suite_wav=suite_wav)

        if len(py_cands) == 1:
            return _make_suggest_target(os.path.join(abs_target, py_cands[0]))

        raise FileNotFoundError(
            f"no composition script ('song.py' or '<name>.py') found in {raw}"
        )

    ext = os.path.splitext(abs_target)[1].lower()
    if ext == ".py":
        return _make_suggest_target(abs_target)

    if ext in (".wav", ".mp3"):
        if os.path.basename(abs_target).lower() == "suite.wav" or (
            ext == ".wav" and read_wav_suite_manifest(abs_target) is not None
        ):
            _raise_suite_target_error(raw, os.path.dirname(abs_target), suite_wav=abs_target)
        script = _find_script_for_movement_wav(abs_target)
        if script and os.path.isfile(script):
            return _make_suggest_target(script)
        raise ValueError(
            f"could not find a composition .py script for audio file {raw!r}; pass the project directory or .py script"
        )

    raise ValueError(
        f"unsupported target {raw!r}; expected a project/movement directory or .py composition script"
    )


def _is_valid_wav_file(path: str) -> bool:
    if not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as f:
            hdr = f.read(12)
        return len(hdr) == 12 and hdr[:4] in (b"RIFF", b"RIFX") and hdr[8:12] == b"WAVE"
    except OSError:
        return False


def find_baseline_wav(script_path: str) -> Optional[str]:
    """Finds the rendered lossless `.wav` baseline for `script_path`, or `None` if absent."""
    abs_script = os.path.abspath(script_path)
    script_dir = os.path.dirname(abs_script)
    stem = os.path.splitext(os.path.basename(abs_script))[0]

    candidates: List[str] = []
    declared = _extract_run_track_output_wav(abs_script)
    if declared:
        cand = declared if os.path.isabs(declared) else os.path.join(script_dir, declared)
        abs_cand = os.path.abspath(cand)
        if abs_cand.lower().endswith(".wav") and os.path.basename(abs_cand).lower() != "suite.wav":
            candidates.append(abs_cand)

    if stem == "song":
        candidates.append(os.path.join(script_dir, "render", "song.wav"))
        candidates.append(os.path.join(script_dir, "song.wav"))
    else:
        candidates.append(os.path.join(script_dir, "render", f"{stem}.wav"))
        candidates.append(os.path.join(script_dir, f"{stem}.wav"))
        candidates.append(os.path.join(script_dir, "render", "song.wav"))

    seen: Set[str] = set()
    for c in candidates:
        abs_c = os.path.abspath(c)
        if abs_c in seen:
            continue
        seen.add(abs_c)
        if _is_valid_wav_file(abs_c):
            return abs_c
    return None


def resolve_baseline_wav(target: SuggestTarget, render_baseline: bool = False) -> str:
    """Resolves the baseline WAV for `target`, rendering it when `render_baseline=True` if missing."""
    found = find_baseline_wav(target.script_path)
    if found is not None:
        return found

    if render_baseline:
        rep = render_script(
            target.script_path,
            lufs=False,
            no_midi=True,
            no_backup=True,
        )
        if not rep.get("ok") or not rep.get("tracks"):
            errs = rep.get("errors") or []
            if errs:
                e0 = errs[0]
                loc = f"line {e0['line']}: " if e0.get("line") else ""
                raise ValueError(
                    f"failed to render baseline {os.path.basename(target.script_path)}: "
                    f"{loc}{e0.get('type', 'Error')}: {e0.get('message', '')}"
                )
            raise ValueError(
                f"failed to render baseline {os.path.basename(target.script_path)}: script produced no output WAV"
            )
        out_wav = os.path.abspath(rep["tracks"][0]["output"])
        if not _is_valid_wav_file(out_wav):
            raise FileNotFoundError(f"rendered baseline WAV missing at {out_wav}")
        return out_wav

    stem = os.path.splitext(os.path.basename(target.script_path))[0]
    expected_rel = "render/song.wav" if stem == "song" else f"render/{stem}.wav"
    raise FileNotFoundError(
        f"baseline WAV not found for {target.script_path} (expected {expected_rel}); "
        f"run 'monochord render {target.script_path}' first or pass '--render-baseline'"
    )


# ---------------------------------------------------------------------------
# 2. Decisions & Discovery
# ---------------------------------------------------------------------------


def list_suggestion_ids(suggestions_dir: str) -> List[str]:
    """Lists natural-sorted suggestion directory IDs inside `suggestions_dir`."""
    if not os.path.isdir(suggestions_dir):
        return []
    out: List[str] = []
    for entry in sorted(os.listdir(suggestions_dir), key=_natural_sort_key):
        if entry.startswith((".", "_")):
            continue
        full = os.path.join(suggestions_dir, entry)
        if os.path.isdir(full):
            out.append(entry)
    return out


def load_decisions(suggestions_dir: str) -> Dict[str, Dict[str, Any]]:
    """Reads `_suggestions/decisions.json` and returns `{id: {'status', 'title', 'decided_at', 'baseline_sha'}}`."""
    dec_path = os.path.join(suggestions_dir, DECISIONS_FILENAME)
    if not os.path.isfile(dec_path):
        return {}
    try:
        with open(dec_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid {DECISIONS_FILENAME} in {suggestions_dir}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError(f"{DECISIONS_FILENAME} must contain a JSON object")

    source_map = raw.get("decisions") if isinstance(raw.get("decisions"), dict) else raw
    result: Dict[str, Dict[str, Any]] = {}
    for k, val in source_map.items():
        if not isinstance(k, str):
            continue
        if isinstance(val, str):
            st = val.strip().lower()
            if st in VALID_DECISION_STATUSES:
                result[k] = {"status": st, "decided_at": None, "baseline_sha": None}
        elif isinstance(val, dict):
            st = str(val.get("status", "pending")).strip().lower()
            if st not in VALID_DECISION_STATUSES:
                raise ValueError(
                    f"invalid decision status {val.get('status')!r} for {k!r} in {DECISIONS_FILENAME}; "
                    f"valid choices: {', '.join(repr(s) for s in VALID_DECISION_STATUSES)}"
                )
            entry: Dict[str, Any] = {
                "status": st,
                "decided_at": val.get("decided_at"),
                "baseline_sha": val.get("baseline_sha"),
            }
            if val.get("title") is not None:
                entry["title"] = str(val["title"])
            result[k] = entry
    return result


def save_decision(
    suggestions_dir: str,
    suggestion_id: str,
    status: str,
    baseline_sha: Optional[str] = None,
    title: Optional[str] = None,
) -> Dict[str, Any]:
    """Atomically updates `suggestion_id`'s decision (`accepted` | `rejected` | `pending`) in `decisions.json`."""
    validate_suggestion_id(suggestion_id)
    clean_status = str(status).strip().lower()
    if clean_status not in VALID_DECISION_STATUSES:
        raise ValueError(
            f"invalid decision status {status!r}; valid choices: {', '.join(repr(s) for s in VALID_DECISION_STATUSES)}"
        )
    existing = load_decisions(suggestions_dir)
    prev_title = existing.get(suggestion_id, {}).get("title")
    eff_title = title if title is not None else prev_title
    now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entry: Dict[str, Any] = {"status": clean_status}
    if eff_title is not None:
        entry["title"] = str(eff_title)
    entry["decided_at"] = now_iso
    entry["baseline_sha"] = baseline_sha
    existing[suggestion_id] = entry
    dec_path = os.path.join(suggestions_dir, DECISIONS_FILENAME)
    _atomic_write_json(dec_path, {"decisions": existing})
    return entry


# ---------------------------------------------------------------------------
# 3. Metadata Validation, Diff, Stem Attribution & Audible-Diff Verification
# ---------------------------------------------------------------------------


def validate_suggestion_metadata(raw_meta: Any, folder_id: str) -> Dict[str, Any]:
    """Validates agent-authored fields in `suggestion.json`, returning a normalized base dict."""
    validate_suggestion_id(folder_id)
    if not isinstance(raw_meta, dict):
        raise ValueError(f"suggestion {folder_id!r}: suggestion.json must be a JSON object")

    unknown = sorted(set(raw_meta.keys()) - ALLOWED_SUGGESTION_FIELDS)
    if unknown:
        valid_str = ", ".join(sorted(AGENT_FIELDS))
        raise ValueError(
            f"suggestion {folder_id!r}: unknown field(s) in suggestion.json: {', '.join(repr(u) for u in unknown)}; "
            f"valid agent fields: {valid_str}"
        )

    raw_id = raw_meta.get("id")
    if raw_id is None or (isinstance(raw_id, str) and not raw_id.strip()):
        sug_id = folder_id
    else:
        sug_id = validate_suggestion_id(raw_id, expected_folder=folder_id)

    cleaned: Dict[str, Any] = {"id": sug_id}

    for key in AGENT_REQUIRED_STR_FIELDS:
        val = raw_meta.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(
                f"suggestion {sug_id!r}: missing or empty required string field {key!r} in suggestion.json"
            )
        cleaned[key] = val.strip()

    for key in AGENT_OPTIONAL_STR_FIELDS:
        if key in raw_meta and raw_meta[key] is not None:
            val = raw_meta[key]
            if not isinstance(val, str):
                raise ValueError(
                    f"suggestion {sug_id!r}: optional field {key!r} must be a string, got {type(val).__name__}"
                )
            cleaned[key] = val.strip()

    if "start_s" not in raw_meta:
        raise ValueError(f"suggestion {sug_id!r}: missing required numeric field 'start_s' in suggestion.json")
    raw_start = raw_meta["start_s"]
    if isinstance(raw_start, bool) or not isinstance(raw_start, (int, float)):
        raise ValueError(
            f"suggestion {sug_id!r}: 'start_s' must be a finite number >= 0.0, got {raw_start!r}"
        )
    start_s = float(raw_start)
    if not math.isfinite(start_s) or start_s < 0.0:
        raise ValueError(
            f"suggestion {sug_id!r}: 'start_s' must be finite and >= 0.0, got {raw_start!r}"
        )

    if "duration_s" not in raw_meta:
        raise ValueError(f"suggestion {sug_id!r}: missing required numeric field 'duration_s' in suggestion.json")
    raw_dur = raw_meta["duration_s"]
    if isinstance(raw_dur, bool) or not isinstance(raw_dur, (int, float)):
        raise ValueError(
            f"suggestion {sug_id!r}: 'duration_s' must be a finite number in [10.0, 20.0], got {raw_dur!r}"
        )
    duration_s = float(raw_dur)
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError(
            f"suggestion {sug_id!r}: 'duration_s' must be > 0.0, got {raw_dur!r}"
        )
    if duration_s > MAX_SUGGESTION_DURATION_S + 1e-9:
        raise ValueError(
            f"suggestion {sug_id!r}: 'duration_s' ({duration_s:g}s) exceeds maximum {MAX_SUGGESTION_DURATION_S:g}s "
            f"(expected {MIN_SUGGESTION_DURATION_S:g}..{MAX_SUGGESTION_DURATION_S:g}s)"
        )

    cleaned["start_s"] = round(start_s, 4)
    cleaned["duration_s"] = round(min(duration_s, MAX_SUGGESTION_DURATION_S), 4)
    return cleaned


def validate_duration_bounds(
    sug_id: str,
    start_s: float,
    duration_s: float,
    orig_duration_s: float,
    sug_duration_s: float,
) -> None:
    """Enforces `10.0 <= duration_s <= 20.0`, relaxing the `10.0` floor only near track end."""
    max_track_s = max(float(orig_duration_s), float(sug_duration_s))
    if max_track_s <= 0.0:
        raise ValueError(f"suggestion {sug_id!r}: track has zero duration ({max_track_s:.2f}s)")
    if start_s >= max_track_s:
        raise ValueError(
            f"suggestion {sug_id!r}: 'start_s' ({start_s:g}s) must be strictly before track end ({max_track_s:.2f}s)"
        )
    if duration_s <= 0.0 or duration_s > MAX_SUGGESTION_DURATION_S + 1e-9:
        raise ValueError(
            f"suggestion {sug_id!r}: 'duration_s' must be between {MIN_SUGGESTION_DURATION_S:g}s and "
            f"{MAX_SUGGESTION_DURATION_S:g}s, got {duration_s:g}s"
        )
    remaining_s = max_track_s - start_s
    if duration_s < MIN_SUGGESTION_DURATION_S - 1e-6 and remaining_s >= MIN_SUGGESTION_DURATION_S - 1e-6:
        raise ValueError(
            f"suggestion {sug_id!r}: 'duration_s' ({duration_s:g}s) is shorter than {MIN_SUGGESTION_DURATION_S:g}s "
            f"while {remaining_s:.2f}s remains before track end ({max_track_s:.2f}s); "
            f"use a {MIN_SUGGESTION_DURATION_S:g}..{MAX_SUGGESTION_DURATION_S:g}s window"
        )


def compute_line_diff(
    orig_source: str,
    sug_source: str,
    fromfile: str = "song.py",
    tofile: str = "_suggestions/song.py",
) -> Tuple[str, int, Dict[str, Any], Set[int], Set[int]]:
    """Computes unified diff text, changed-line count, `line_status`, and 1-indexed changed line sets."""
    orig_lines = orig_source.splitlines()
    sug_lines = sug_source.splitlines()

    diff_rows = list(
        difflib.unified_diff(
            orig_lines,
            sug_lines,
            fromfile=fromfile,
            tofile=tofile,
            lineterm="",
        )
    )
    song_diff_text = ("\n".join(diff_rows) + "\n") if diff_rows else ""
    diff_lines_count = sum(
        1
        for r in diff_rows
        if (r.startswith("+") and not r.startswith("+++"))
        or (r.startswith("-") and not r.startswith("---"))
    )

    line_map: Dict[str, str] = {}
    deleted_after: Dict[str, Dict[str, Any]] = {}
    orig_changed: Set[int] = set()
    sug_changed: Set[int] = set()

    matcher = difflib.SequenceMatcher(None, orig_lines, sug_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "insert":
            for j in range(j1, j2):
                ln_1 = j + 1
                line_map[str(ln_1)] = "added"
                sug_changed.add(ln_1)
        elif tag == "replace":
            for i in range(i1, i2):
                orig_changed.add(i + 1)
            for j in range(j1, j2):
                ln_1 = j + 1
                line_map[str(ln_1)] = "modified"
                sug_changed.add(ln_1)
        elif tag == "delete":
            for i in range(i1, i2):
                orig_changed.add(i + 1)
            after_ln = j1  # 0 if deleted before line 1, else 1-indexed suggestion line right above deletion
            preview = next((s.strip() for s in orig_lines[i1:i2] if s.strip()), "")[:80]
            deleted_after[str(after_ln)] = {
                "count": i2 - i1,
                "preview": preview,
            }

    line_status: Dict[str, Any] = {
        "lines": line_map,
        "deleted_after": deleted_after,
    }
    return song_diff_text, diff_lines_count, line_status, orig_changed, sug_changed


def _is_code_line(lines: Sequence[str], lineno_1idx: int) -> bool:
    if lineno_1idx < 1 or lineno_1idx > len(lines):
        return False
    stripped = lines[lineno_1idx - 1].strip()
    return bool(stripped) and not stripped.startswith("#")


def _collect_loaded_names_outside_nested_defs(node: ast.AST) -> Set[str]:
    """Collects `ast.Name` loads inside `node`, without descending into nested `FunctionDef` bodies."""
    names: Set[str] = set()
    stack: List[ast.AST] = [node]
    while stack:
        cur = stack.pop()
        if cur is not node and isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # Still inspect decorators and default argument expressions evaluated in the enclosing scope
            for dec in getattr(cur, "decorator_list", ()):
                stack.append(dec)
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for d_val in cur.args.defaults:
                    stack.append(d_val)
                for kw_d in cur.args.kw_defaults:
                    if kw_d is not None:
                        stack.append(kw_d)
            continue
        if isinstance(cur, ast.Name) and isinstance(cur.ctx, ast.Load):
            names.add(cur.id)
        for child in ast.iter_child_nodes(cur):
            stack.append(child)
    return names


def _extract_in_thread_decorator_stem(fn_node: ast.FunctionDef) -> Optional[str]:
    """If `fn_node` is decorated with `@in_thread`, returns its explicit or default stem name."""
    for dec in fn_node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        d_name = (
            target.id
            if isinstance(target, ast.Name)
            else (target.attr if isinstance(target, ast.Attribute) else "")
        )
        if d_name != "in_thread":
            continue
        if isinstance(dec, ast.Call):
            if dec.args and isinstance(dec.args[0], ast.Constant) and isinstance(dec.args[0].value, str):
                if dec.args[0].value.strip():
                    return dec.args[0].value.strip()
            for kw in dec.keywords:
                if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    if kw.value.value.strip():
                        return kw.value.value.strip()
        return fn_node.name
    return None


def _ast_attributed_stems(
    source: str,
    changed_lines: Set[int],
    trace: MovementTrace,
) -> Set[str]:
    """Maps 1-indexed `changed_lines` in `source` through enclosing defs & AST call graph to stem names."""
    if not changed_lines:
        return set()
    lines = source.splitlines()
    code_lines = {ln for ln in changed_lines if _is_code_line(lines, ln)}
    if not code_lines:
        return set()

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {st.name for st in trace.stems}

    trace_stem_names = {st.name for st in trace.stems}
    fn_to_trace_stems: Dict[str, Set[str]] = {}
    for st in trace.stems:
        fn_to_trace_stems.setdefault(st.fn_name, set()).add(st.name)

    # Collect all FunctionDef nodes: key = (name, start_ln, end_ln)
    func_defs: List[Tuple[str, int, int, Optional[str], Set[str]]] = []
    # (fn_name, start_ln, end_ln, thread_stem_or_none, loaded_names)

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            dec_start = min((d.lineno for d in node.decorator_list), default=node.lineno)
            end_ln = getattr(node, "end_lineno", None) or node.lineno
            th_stem = _extract_in_thread_decorator_stem(node)
            loaded = _collect_loaded_names_outside_nested_defs(node)
            func_defs.append((node.name, dec_start, end_ln, th_stem, loaded))

    # Map symbol name -> set of stem names directly owning that function
    sym_direct_stems: Dict[str, Set[str]] = {}
    # Reverse dependency graph: symbol_used -> set of caller symbols (or "__main__")
    used_by: Dict[str, Set[str]] = {}

    for fn_name, _s, _e, th_stem, loaded in func_defs:
        if th_stem is not None:
            sym_direct_stems.setdefault(fn_name, set()).add(th_stem)
        if fn_name in fn_to_trace_stems:
            for st_n in fn_to_trace_stems[fn_name]:
                if th_stem is not None or st_n == fn_name:
                    sym_direct_stems.setdefault(fn_name, set()).add(st_n)
        for used in loaded:
            used_by.setdefault(used, set()).add(fn_name)

    # Identify `with run_track(...):` body and top-level variable assignments
    run_track_nodes: List[ast.With] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.With):
            for item in node.items:
                ce = item.context_expr
                if isinstance(ce, ast.Call):
                    fn = ce.func
                    fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    if fname == "run_track":
                        run_track_nodes.append(node)

    # Statements outside any FunctionDef
    fn_spans = [(s, e) for _nm, s, e, _th, _ld in func_defs]

    def _inside_any_func(ln: int) -> bool:
        return any(s <= ln <= e for s, e in fn_spans)

    assign_spans: List[Tuple[int, int, List[str]]] = []
    main_loaded: Set[str] = set()

    def _extract_target_names(tgt_node: ast.AST) -> List[str]:
        out_names: List[str] = []
        stack_t: List[ast.AST] = [tgt_node]
        while stack_t:
            cur_t = stack_t.pop()
            if isinstance(cur_t, ast.Name):
                out_names.append(cur_t.id)
            elif isinstance(cur_t, (ast.Tuple, ast.List)):
                stack_t.extend(reversed(cur_t.elts))
            elif isinstance(cur_t, ast.Starred):
                stack_t.append(cur_t.value)
        return out_names

    def _walk_outer(stmts: Sequence[ast.stmt], in_rt: bool) -> None:
        for st_node in stmts:
            if isinstance(st_node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            s_ln = st_node.lineno
            e_ln = getattr(st_node, "end_lineno", None) or s_ln
            if isinstance(st_node, ast.Assign):
                t_names = [nm for t in st_node.targets for nm in _extract_target_names(t)]
                if t_names:
                    assign_spans.append((s_ln, e_ln, t_names))
                    v_loaded = _collect_loaded_names_outside_nested_defs(st_node.value)
                    for tn in t_names:
                        for vl in v_loaded:
                            used_by.setdefault(vl, set()).add(tn)
            elif isinstance(st_node, ast.AnnAssign):
                t_names = _extract_target_names(st_node.target)
                if t_names:
                    assign_spans.append((s_ln, e_ln, t_names))
                    if st_node.value is not None:
                        v_loaded = _collect_loaded_names_outside_nested_defs(st_node.value)
                        for tn in t_names:
                            for vl in v_loaded:
                                used_by.setdefault(vl, set()).add(tn)
            elif isinstance(st_node, ast.AugAssign):
                t_names = _extract_target_names(st_node.target)
                if t_names:
                    assign_spans.append((s_ln, e_ln, t_names))
                    v_loaded = _collect_loaded_names_outside_nested_defs(st_node.value)
                    for tn in t_names:
                        for vl in v_loaded:
                            used_by.setdefault(vl, set()).add(tn)

            is_rt_with = isinstance(st_node, ast.With) and st_node in run_track_nodes
            next_in_rt = in_rt or is_rt_with

            # Descend into compound statements (`with`, `for`, `if`, `while`, `try`)
            child_bodies: List[Sequence[ast.stmt]] = []
            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(st_node, attr, None)
                if isinstance(sub, list) and sub and isinstance(sub[0], ast.stmt):
                    child_bodies.append(sub)
            if isinstance(st_node, ast.Try):
                for h in st_node.handlers:
                    if h.body:
                        child_bodies.append(h.body)

            if child_bodies:
                if next_in_rt and not is_rt_with:
                    # Header expressions of `for`/`with`/`if` inside run_track
                    for expr_attr in ("iter", "test"):
                        ex = getattr(st_node, expr_attr, None)
                        if ex is not None:
                            main_loaded.update(_collect_loaded_names_outside_nested_defs(ex))
                    if isinstance(st_node, ast.With):
                        for wi in st_node.items:
                            main_loaded.update(_collect_loaded_names_outside_nested_defs(wi.context_expr))
                for cb in child_bodies:
                    _walk_outer(cb, next_in_rt)
            elif next_in_rt:
                main_loaded.update(_collect_loaded_names_outside_nested_defs(st_node))

    _walk_outer(tree.body, False)

    if "main" in trace_stem_names:
        sym_direct_stems.setdefault("__main__", set()).add("main")
        for used in main_loaded:
            used_by.setdefault(used, set()).add("__main__")

    def _resolve_symbol_to_stems(seed_sym: str) -> Set[str]:
        found: Set[str] = set()
        queue = [seed_sym]
        visited: Set[str] = set()
        while queue:
            cur = queue.pop()
            if cur in visited:
                continue
            visited.add(cur)
            if cur in sym_direct_stems:
                found.update(sym_direct_stems[cur])
            for caller in used_by.get(cur, ()):
                if caller not in visited:
                    queue.append(caller)
        return found

    # Also detect `with fx(...)` / `with bus(...)` wrappers enclosing specific `@in_thread` blocks
    wrapper_spans: List[Tuple[int, int, int, Set[str]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.With) and node not in run_track_nodes:
            w_start = node.lineno
            w_end = getattr(node, "end_lineno", None) or w_start
            first_body_ln = node.body[0].lineno if node.body else w_end
            enclosed_threads = {
                th_stem
                for _nm, f_s, f_e, th_stem, _ld in func_defs
                if th_stem is not None and w_start <= f_s and f_e <= w_end
            }
            if enclosed_threads:
                wrapper_spans.append((w_start, first_body_ln - 1, w_end, enclosed_threads))

    attributed: Set[str] = set()
    rt_ranges = [
        (n.lineno, getattr(n, "end_lineno", None) or n.lineno) for n in run_track_nodes
    ]

    for ln in code_lines:
        # 1. Innermost FunctionDef containing `ln`
        containing_fns = [
            (e - s, fn_name, th_stem)
            for fn_name, s, e, th_stem, _ld in func_defs
            if s <= ln <= e
        ]
        if containing_fns:
            containing_fns.sort(key=lambda item: item[0])
            _, inner_name, inner_th = containing_fns[0]
            if inner_th is not None:
                attributed.add(inner_th)
            else:
                attributed.update(_resolve_symbol_to_stems(inner_name))
            continue

        # 2. Module/outer variable assignment containing `ln`
        matched_assign = False
        for a_s, a_e, a_names in assign_spans:
            if a_s <= ln <= a_e:
                for an in a_names:
                    attributed.update(_resolve_symbol_to_stems(an))
                matched_assign = True
        if matched_assign:
            continue

        # 3. Header line of a `with fx(...)` / `with bus(...)` block wrapping `@in_thread` defs
        matched_wrapper = False
        for w_hdr_s, w_hdr_e, _w_end, enc_stems in wrapper_spans:
            if w_hdr_s <= ln <= max(w_hdr_s, w_hdr_e):
                attributed.update(enc_stems)
                matched_wrapper = True
        if matched_wrapper:
            continue

        # 4. Direct statement inside `run_track` body -> `main` stem if present
        if "main" in trace_stem_names and any(r_s < ln <= r_e for r_s, r_e in rt_ranges):
            attributed.add("main")

    return attributed


def _window_event_sigs(
    stem: Any,
    win_lo: float,
    win_hi: float,
) -> List[Tuple[Any, ...]]:
    evs = stem.events
    sigs = getattr(stem, "event_sigs", None)
    has_rich = sigs is not None and len(sigs) == len(evs)
    out: List[Tuple[Any, ...]] = []
    for idx, ev in enumerate(evs):
        if ev.t_off >= win_lo and ev.t_on <= win_hi:
            if has_rich:
                out.append(sigs[idx])
            else:
                out.append((round(ev.t_on, 4), round(ev.t_off, 4), round(ev.amp, 4)))
    return out


def compute_diff_stems(
    orig_source: str,
    sug_source: str,
    orig_trace: MovementTrace,
    sug_trace: MovementTrace,
    orig_changed_lines: Set[int],
    sug_changed_lines: Set[int],
    start_s: float,
    duration_s: float,
) -> List[str]:
    """Determines ordered `diff_stems` via AST + call-graph analysis and windowed `StemTrace` diffs.

    When dry-run `StemTrace` event/FX signatures over `[max(0.0, start_s - 4.0), start_s + duration_s + 0.05]`
    detect specific changed stems (`trace_diff_stems`), any AST-attributed stem whose windowed
    signatures are identical between `orig_trace` and `sug_trace` (e.g. an untouched caller of a
    shared helper function) is excluded; AST attribution serves as fallback when `trace_diff_stems`
    is empty.
    """
    ast_stems: Set[str] = set()
    ast_stems.update(_ast_attributed_stems(sug_source, sug_changed_lines, sug_trace))
    ast_stems.update(_ast_attributed_stems(orig_source, orig_changed_lines, orig_trace))

    ext_lo = max(0.0, float(start_s) - 4.0)
    ext_hi = float(start_s) + float(duration_s) + 0.05

    orig_map = {st.name: st for st in orig_trace.stems}
    sug_map = {st.name: st for st in sug_trace.stems}

    trace_diff_stems: Set[str] = set()
    unchanged_common_stems: Set[str] = set()

    for s_name, sug_st in sug_map.items():
        orig_st = orig_map.get(s_name)
        sug_sigs = _window_event_sigs(sug_st, ext_lo, ext_hi)
        if orig_st is None:
            if sug_sigs or sug_st.events:
                trace_diff_stems.add(s_name)
        else:
            orig_sigs = _window_event_sigs(orig_st, ext_lo, ext_hi)
            if sug_sigs != orig_sigs:
                trace_diff_stems.add(s_name)
            else:
                unchanged_common_stems.add(s_name)

    for o_name, orig_st in orig_map.items():
        if o_name not in sug_map:
            orig_sigs = _window_event_sigs(orig_st, ext_lo, ext_hi)
            if orig_sigs or orig_st.events:
                trace_diff_stems.add(o_name)

    if trace_diff_stems:
        attributed = trace_diff_stems | (ast_stems - unchanged_common_stems)
    else:
        attributed = ast_stems

    ordered: List[str] = []
    seen: Set[str] = set()
    for st in sug_trace.stems:
        if st.name in attributed and st.name not in seen:
            ordered.append(st.name)
            seen.add(st.name)
    for st in orig_trace.stems:
        if st.name in attributed and st.name not in seen:
            ordered.append(st.name)
            seen.add(st.name)
    return ordered


def compute_timing_matches(
    orig_trace: MovementTrace,
    sug_trace: MovementTrace,
    orig_wav_dur: float,
    sug_expected_dur: float,
    start_s: float,
    duration_s: float,
) -> bool:
    """Returns `True` iff total timeline/audio duration and post-window tempo/meter/sections match."""
    if abs(float(orig_trace.timeline_seconds) - float(sug_trace.timeline_seconds)) > 0.01:
        return False
    if orig_wav_dur > 0.0 and sug_expected_dur > 0.0:
        if abs(float(orig_wav_dur) - float(sug_expected_dur)) > 0.05:
            return False
    if orig_trace.duration_seconds > 0.0 and sug_expected_dur > 0.0:
        if abs(float(orig_trace.duration_seconds) - float(sug_expected_dur)) > 0.05:
            return False

    win_end_s = float(start_s) + float(duration_s)
    cutoff_s = win_end_s - 1e-3

    orig_mm = orig_trace.meter_map
    sug_mm = sug_trace.meter_map

    # Verify musical alignment right at `win_end_s` (when before timeline end)
    tl_min = min(float(orig_trace.timeline_seconds), float(sug_trace.timeline_seconds))
    if tl_min > 0.0 and cutoff_s <= tl_min + 0.01:
        probe_s = min(win_end_s, tl_min)
        b_orig = orig_mm.seconds_to_beat(probe_s)
        b_sug = sug_mm.seconds_to_beat(probe_s)
        if abs(b_orig - b_sug) > 0.01:
            return False
        pos_orig = orig_mm.position_at(probe_s)
        pos_sug = sug_mm.position_at(probe_s)
        if abs(pos_orig.bpm - pos_sug.bpm) > 0.05:
            return False
        if (pos_orig.ts_num, pos_orig.ts_den) != (pos_sug.ts_num, pos_sug.ts_den):
            return False
        if pos_orig.bar != pos_sug.bar or abs(pos_orig.beat_in_bar - pos_sug.beat_in_bar) > 0.02:
            return False

        # Sample beat->seconds correspondence across the remainder of the timeline
        start_int_b = int(math.ceil(b_orig))
        end_int_b = int(math.floor(orig_mm.total_beats))
        step_b = max(1, (end_int_b - start_int_b) // 256) if end_int_b > start_int_b else 1
        for bt in range(start_int_b, end_int_b + 1, step_b):
            if abs(orig_mm.beat_to_seconds(float(bt)) - sug_mm.beat_to_seconds(float(bt))) > 0.01:
                return False

    # Tempo segments starting at or after `cutoff_s`
    orig_segs = [
        (
            float(s.start_seconds),
            float(s.start_beat),
            float(s.bpm_at_beat(s.start_beat)),
            float(s.bpm_at_beat(s.end_beat)) if s.end_beat is not None else float(s.bpm_at_beat(s.start_beat + 1.0)),
        )
        for s in getattr(orig_mm, "_segs", ())
        if float(s.start_seconds) >= cutoff_s
    ]
    sug_segs = [
        (
            float(s.start_seconds),
            float(s.start_beat),
            float(s.bpm_at_beat(s.start_beat)),
            float(s.bpm_at_beat(s.end_beat)) if s.end_beat is not None else float(s.bpm_at_beat(s.start_beat + 1.0)),
        )
        for s in getattr(sug_mm, "_segs", ())
        if float(s.start_seconds) >= cutoff_s
    ]
    if len(orig_segs) != len(sug_segs):
        return False
    for (os0, ob0, obpm0, obpm1), (ss0, sb0, sbpm0, sbpm1) in zip(orig_segs, sug_segs):
        if (
            abs(os0 - ss0) > 0.01
            or abs(ob0 - sb0) > 0.01
            or abs(obpm0 - sbpm0) > 0.05
            or abs(obpm1 - sbpm1) > 0.05
        ):
            return False

    # Meter changes starting at or after `cutoff_s`
    orig_bars = [
        (b0, orig_mm.beat_to_seconds(b0), num, den)
        for (b0, _b1, _sbar, num, den, _bpb) in getattr(orig_mm, "_bar_segs", ())
        if orig_mm.beat_to_seconds(b0) >= cutoff_s
    ]
    sug_bars = [
        (b0, sug_mm.beat_to_seconds(b0), num, den)
        for (b0, _b1, _sbar, num, den, _bpb) in getattr(sug_mm, "_bar_segs", ())
        if sug_mm.beat_to_seconds(b0) >= cutoff_s
    ]
    if len(orig_bars) != len(sug_bars):
        return False
    for (ob0, os0, onum, oden), (sb0, ss0, snum, sden) in zip(orig_bars, sug_bars):
        if (onum, oden) != (snum, sden) or abs(ob0 - sb0) > 0.01 or abs(os0 - ss0) > 0.01:
            return False

    # Explicit `section()` boundaries at or after `cutoff_s`
    orig_secs = [
        s for s in orig_trace.sections if s.kind == "section" and (s.start_sec >= cutoff_s or s.end_sec >= cutoff_s)
    ]
    sug_secs = [
        s for s in sug_trace.sections if s.kind == "section" and (s.start_sec >= cutoff_s or s.end_sec >= cutoff_s)
    ]
    if len(orig_secs) != len(sug_secs):
        return False
    for o_sec, s_sec in zip(orig_secs, sug_secs):
        if o_sec.name != s_sec.name:
            return False
        if o_sec.start_sec >= cutoff_s or s_sec.start_sec >= cutoff_s:
            if abs(o_sec.start_sec - s_sec.start_sec) > 0.01 or abs(o_sec.start_beat - s_sec.start_beat) > 0.01:
                return False
        if abs(o_sec.end_sec - s_sec.end_sec) > 0.01 or abs(o_sec.end_beat - s_sec.end_beat) > 0.01:
            return False

    return True


def verify_audible_diff(
    sug_id: str,
    baseline_wav: str,
    clip_wav: str,
    start_s: float,
    duration_s: float,
    clip_start_s: float,
) -> float:
    """Compares `baseline_wav` and `clip_wav` over `[start_s, start_s + duration_s]` in 50 ms windows.

    Returns `detected_change_s` (in song seconds, `>= start_s`), or raises `ValueError` when no
    audible difference (`> -50.0 dBFS`) exists in the window.
    """
    with SeekableWavReader(baseline_wav) as orig_rdr, SeekableWavReader(clip_wav) as clip_rdr:
        sr = orig_rdr.sample_rate
        if clip_rdr.sample_rate != sr:
            raise ValueError(
                f"suggestion {sug_id!r}: clip sample rate ({clip_rdr.sample_rate} Hz) "
                f"does not match baseline ({sr} Hz)"
            )

        orig_f0 = max(0, int(round(float(start_s) * sr)))
        clip_f0 = max(0, int(round(float(clip_start_s) * sr)))
        clip_win_f0 = max(0, orig_f0 - clip_f0)
        win_frames = max(1, int(round(float(duration_s) * sr)))

        orig_avail = max(0, min(win_frames, orig_rdr.n_frames - orig_f0))
        sug_avail = max(0, min(win_frames, clip_rdr.n_frames - clip_win_f0))
        n_comp = max(orig_avail, sug_avail)

        if n_comp <= 0:
            raise ValueError(
                f"suggestion {sug_id!r}: no audible difference between baseline and suggestion in window "
                f"[{start_s:.2f}s, {start_s + duration_s:.2f}s] (0 frames in window)"
            )

        orig_buf = np.zeros((n_comp, 2), dtype=np.float32)
        sug_buf = np.zeros((n_comp, 2), dtype=np.float32)
        if orig_avail > 0:
            got_o = orig_rdr.read_stereo_f32(orig_f0, orig_avail)
            orig_buf[: len(got_o)] = got_o
        if sug_avail > 0:
            got_s = clip_rdr.read_stereo_f32(clip_win_f0, sug_avail)
            sug_buf[: len(got_s)] = got_s

    diff = sug_buf - orig_buf
    hop = max(1, int(round(AUDIBLE_DIFF_WINDOW_S * sr)))
    n_wins = max(1, int(math.ceil(n_comp / float(hop))))

    rms_db = np.full(n_wins, -180.0, dtype=np.float64)
    for w in range(n_wins):
        lo = w * hop
        hi = min(n_comp, lo + hop)
        if hi <= lo:
            continue
        sl = diff[lo:hi]
        msq = float(np.mean(sl * sl, dtype=np.float64))
        if msq > 1e-18:
            rms_db[w] = 10.0 * math.log10(msq)

    above = rms_db > AUDIBLE_DIFF_THRESHOLD_DB
    if np.any(above):
        sustained = np.zeros(n_wins, dtype=bool)
        for w in range(n_wins):
            if not above[w]:
                continue
            is_strong = rms_db[w] >= ISOLATED_BLIP_DB
            has_neighbor = (w > 0 and bool(above[w - 1])) or (w + 1 < n_wins and bool(above[w + 1]))
            if is_strong or has_neighbor:
                sustained[w] = True
        first_idx = int(np.argmax(sustained)) if np.any(sustained) else int(np.argmax(above))
        det_s = float(start_s) + (first_idx * hop) / float(sr)
        return round(max(float(start_s), det_s), 4)

    # Check if track duration itself changed noticeably within the window
    if abs(orig_avail - sug_avail) > max(1, int(round(0.020 * sr))):
        det_s = float(start_s) + min(orig_avail, sug_avail) / float(sr)
        return round(max(float(start_s), det_s), 4)

    max_db = float(np.max(rms_db)) if len(rms_db) > 0 else -180.0
    raise ValueError(
        f"suggestion {sug_id!r}: no audible difference between baseline and suggestion in window "
        f"[{start_s:.2f}s, {start_s + duration_s:.2f}s] "
        f"(max window RMS diff {max_db:.1f} dBFS <= {AUDIBLE_DIFF_THRESHOLD_DB:.1f} dBFS)"
    )


def _write_silent_wav(path: str, sample_rate: int, channels: int, format_name: str, n_frames: int = 256) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    frames = max(1, int(n_frames))
    ch = max(1, min(2, int(channels)))
    if format_name == "float32":
        data = b"\x00" * (frames * ch * 4)
        byte_rate = sample_rate * ch * 4
        block_align = ch * 4
        hdr = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + len(data),
            b"WAVE",
            b"fmt ",
            16,
            3,
            ch,
            sample_rate,
            byte_rate,
            block_align,
            32,
            b"data",
            len(data),
        )
        with open(path, "wb") as f:
            f.write(hdr + data)
    elif format_name == "pcm24":
        data = b"\x00" * (frames * ch * 3)
        byte_rate = sample_rate * ch * 3
        block_align = ch * 3
        hdr = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + len(data),
            b"WAVE",
            b"fmt ",
            16,
            1,
            ch,
            sample_rate,
            byte_rate,
            block_align,
            24,
            b"data",
            len(data),
        )
        with open(path, "wb") as f:
            f.write(hdr + data)
    else:
        with wave.open(path, "wb") as wf:
            wf.setnchannels(ch)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(b"\x00" * (frames * ch * 2))


# ---------------------------------------------------------------------------
# 4. Render, Status, Clear & CLI Orchestration
# ---------------------------------------------------------------------------


def _probe_baseline_format(baseline_wav: str) -> Tuple[int, int, float, str]:
    with WavStreamReader(baseline_wav) as probe:
        sr = int(probe.sample_rate)
        ch = 1 if int(probe.channels) == 1 else 2
        dur = probe.n_frames / float(max(1, sr))
        fmt = probe.audio_format if probe.audio_format in ("pcm16", "pcm24", "float32") else "pcm16"
    return sr, ch, dur, fmt


def _sanitize_temp_script_refs(text: str, tmp_script: str, display_rel: str) -> str:
    abs_tmp = os.path.abspath(tmp_script)
    base_tmp = os.path.basename(abs_tmp)
    out = text.replace(abs_tmp, display_rel)
    if tmp_script != abs_tmp:
        out = out.replace(tmp_script, display_rel)
    out = out.replace(base_tmp, display_rel)
    return out


def _render_single_suggestion(
    target: SuggestTarget,
    sug_id: str,
    baseline_wav: str,
    baseline_sha: str,
    orig_source: str,
    orig_trace: MovementTrace,
    orig_sr: int,
    orig_channels: int,
    orig_duration_s: float,
    orig_fmt: str,
) -> Dict[str, Any]:
    """Validates, traces, excerpt-renders, and writes `clip.wav` / `song.diff` / `suggestion.json` for one suggestion."""
    validate_suggestion_id(sug_id)
    sug_dir = os.path.join(target.suggestions_dir, sug_id)
    if not os.path.isdir(sug_dir):
        available = list_suggestion_ids(target.suggestions_dir)
        avail_str = ", ".join(available) if available else "(none)"
        raise ValueError(
            f"suggestion {sug_id!r} not found in {target.suggestions_dir}; available: {avail_str}"
        )

    meta_path = os.path.join(sug_dir, SUGGESTION_META_FILENAME)
    sug_script_path = os.path.join(sug_dir, SUGGESTION_SCRIPT_FILENAME)
    clip_path = os.path.join(sug_dir, SUGGESTION_CLIP_FILENAME)
    diff_path = os.path.join(sug_dir, SUGGESTION_DIFF_FILENAME)

    if not os.path.isfile(meta_path):
        raise ValueError(f"suggestion {sug_id!r}: missing {SUGGESTION_META_FILENAME} in {sug_dir}")
    if not os.path.isfile(sug_script_path):
        raise ValueError(f"suggestion {sug_id!r}: missing {SUGGESTION_SCRIPT_FILENAME} in {sug_dir}")

    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            raw_meta = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"suggestion {sug_id!r}: invalid JSON in {SUGGESTION_META_FILENAME}: {exc}") from exc

    meta = validate_suggestion_metadata(raw_meta, folder_id=sug_id)
    start_s = float(meta["start_s"])
    duration_s = float(meta["duration_s"])

    with open(sug_script_path, "r", encoding="utf-8") as f:
        sug_source = f.read()

    pid_tid = f"{os.getpid()}_{threading.get_ident()}"
    tmp_script = os.path.join(target.script_dir, f".suggest_{sug_id}_{pid_tid}.py")
    tmp_clip = os.path.join(sug_dir, f".clip_{pid_tid}.wav")
    display_rel = f"{SUGGESTIONS_DIR_NAME}/{sug_id}/{SUGGESTION_SCRIPT_FILENAME}"

    try:
        with open(tmp_script, "w", encoding="utf-8") as f:
            f.write(sug_source)

        try:
            sug_trace, sug_session = _trace_movement_script_impl(tmp_script, raise_on_error=True)
        except (ValueError, TypeError, FileNotFoundError, OSError) as exc:
            clean_msg = _sanitize_temp_script_refs(str(exc), tmp_script, display_rel)
            raise type(exc)(clean_msg) from exc

        sug_duration_s = float(sug_trace.duration_seconds)

        validate_duration_bounds(
            sug_id=sug_id,
            start_s=start_s,
            duration_s=duration_s,
            orig_duration_s=orig_duration_s,
            sug_duration_s=sug_duration_s,
        )

        # Snap `clip_start_frame` to an integer sample frame BEFORE computing `clip_start_s`
        # so persisted `clip_start_s` (6 decimals) rounds back to the exact starting frame of `clip.wav`.
        sr_f = float(max(1, orig_sr))
        clip_start_frame = max(0, int(round(max(0.0, start_s - CLIP_PAD_SECONDS) * sr_f)))
        clip_start_s = round(clip_start_frame / sr_f, 6)
        pad_pre_s = round(max(0.0, start_s - clip_start_s), 6)

        sug_end_frame = max(0, int(round(sug_duration_s * sr_f)))
        raw_end_frame = min(
            sug_end_frame,
            max(0, int(round((start_s + duration_s + CLIP_PAD_SECONDS) * sr_f))),
        )
        raw_clip_end = round(raw_end_frame / sr_f, 6)
        win_sug_end = min(sug_duration_s, start_s + duration_s)

        clip_warnings: List[str] = []
        if raw_end_frame <= clip_start_frame or sug_session is None:
            # Suggestion truncated the track before `clip_start_s` while baseline extends past `start_s`
            _write_silent_wav(tmp_clip, orig_sr, orig_channels, orig_fmt, n_frames=256)
            actual_clip_end_s = round((clip_start_frame + 256) / sr_f, 6)
            pad_post_s = 0.0
        else:
            backend = sug_session.backend
            if hasattr(backend, "sample_rate"):
                backend.sample_rate = orig_sr
            if hasattr(backend, "set_channels"):
                backend.set_channels(orig_channels)
            if hasattr(backend, "set_audio_format"):
                backend.set_audio_format(orig_fmt)
            if hasattr(backend, "set_seed"):
                backend.set_seed(int(getattr(sug_session, "seed", 0) or 0))
            if getattr(backend, "clock", None) is None and getattr(sug_session, "clock", None) is not None:
                backend.clock = sug_session.clock
            backend.sections = []
            backend.compute_lufs = False

            prev_proj = get_active_project_path()
            prev_sess = set_session(sug_session)
            set_active_project_path(target.script_dir)
            try:
                try:
                    backend.render_wav(
                        tmp_clip,
                        from_seconds=clip_start_s,
                        to_seconds=raw_clip_end,
                        collect_stem_stats=False,
                    )
                except TypeError:
                    backend.render_wav(
                        tmp_clip,
                        from_seconds=clip_start_s,
                        to_seconds=raw_clip_end,
                    )
            except (ValueError, TypeError, FileNotFoundError, OSError) as exc:
                clean_msg = _sanitize_temp_script_refs(str(exc), tmp_script, display_rel)
                raise ValueError(f"suggestion {sug_id!r} failed to render ({display_rel}): {clean_msg}") from exc
            finally:
                set_active_project_path(prev_proj)
                set_session(prev_sess)

            raw_peak = getattr(backend, "pre_limiter_peak", 0.0)
            overflow_info = getattr(backend, "overflow_info", None)
            if (not math.isfinite(raw_peak) or raw_peak > 100.0) or (overflow_info is not None):
                th = overflow_info.get("thread", "main") if overflow_info else "main"
                sy = overflow_info.get("synth", "unknown") if overflow_info else "unknown"
                raise ValueError(
                    f"suggestion {sug_id!r} audio overflow (pre-limiter peak {raw_peak}) "
                    f"in thread '{th}' using synth '{sy}'"
                )
            raw_warns = list(getattr(sug_session, "warnings", [])) + list(
                getattr(backend, "distortion_warnings", ())
            )
            clip_warnings = [
                _sanitize_temp_script_refs(str(w), tmp_script, display_rel) for w in raw_warns
            ]
            if math.isfinite(raw_peak) and round(raw_peak, 4) > 1.0:
                sugg_red = math.floor(20.0 * math.log10(1.0 / raw_peak) * 10.0) / 10.0
                clip_warnings.append(
                    f"pre-limiter peak {raw_peak:.2f} (suggested gain reduction: {sugg_red:+.1f} dB): "
                    "the limiter is saturating; lower amp values"
                )
            clip_info = read_wav_info(tmp_clip)
            actual_clip_end_s = round((clip_start_frame + int(clip_info["n_frames"])) / sr_f, 6)
            pad_post_s = max(0.0, actual_clip_end_s - win_sug_end)

        detected_change_s = verify_audible_diff(
            sug_id=sug_id,
            baseline_wav=baseline_wav,
            clip_wav=tmp_clip,
            start_s=start_s,
            duration_s=duration_s,
            clip_start_s=clip_start_s,
        )

        timing_matches = compute_timing_matches(
            orig_trace=orig_trace,
            sug_trace=sug_trace,
            orig_wav_dur=orig_duration_s,
            sug_expected_dur=sug_duration_s,
            start_s=start_s,
            duration_s=duration_s,
        )

        song_diff_text, diff_lines_count, line_status, orig_changed, sug_changed = compute_line_diff(
            orig_source=orig_source,
            sug_source=sug_source,
            fromfile=os.path.basename(target.script_path),
            tofile=f"{SUGGESTIONS_DIR_NAME}/{sug_id}/{SUGGESTION_SCRIPT_FILENAME}",
        )
        diff_stems = compute_diff_stems(
            orig_source=orig_source,
            sug_source=sug_source,
            orig_trace=orig_trace,
            sug_trace=sug_trace,
            orig_changed_lines=orig_changed,
            sug_changed_lines=sug_changed,
            start_s=start_s,
            duration_s=duration_s,
        )

        os.replace(tmp_clip, clip_path)

        rendered_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        full_meta: Dict[str, Any] = {
            **meta,
            "clip_start_s": round(clip_start_s, 6),
            "clip_end_s": round(actual_clip_end_s, 6),
            "pad_pre_s": round(pad_pre_s, 6),
            "pad_post_s": round(pad_post_s, 6),
            "detected_change_s": round(detected_change_s, 4),
            "timing_matches": bool(timing_matches),
            "orig_duration_s": round(orig_duration_s, 4),
            "sug_duration_s": round(sug_duration_s, 4),
            "diff_stems": diff_stems,
            "diff_lines": int(diff_lines_count),
            "line_status": line_status,
            "baseline_sha": baseline_sha,
            "rendered_at": rendered_at,
            "warnings": list(dict.fromkeys(clip_warnings)),
        }

        _atomic_write_text(diff_path, song_diff_text)
        _atomic_write_json(meta_path, full_meta)

        return {
            **full_meta,
            "script_path": sug_script_path,
            "diff_path": diff_path,
            "clip_path": clip_path,
            "metadata_path": meta_path,
        }
    finally:
        for leftover in (tmp_script, tmp_clip):
            if os.path.exists(leftover):
                try:
                    os.remove(leftover)
                except OSError:
                    pass


def render_suggestions(
    target: str = ".",
    suggestion_id: Optional[str] = None,
    render_all: bool = False,
    render_baseline: bool = False,
) -> Dict[str, Any]:
    """Renders one (`suggestion_id`) or all suggestions under `<script_dir>/_suggestions/`."""
    if suggestion_id is not None and render_all:
        raise ValueError("cannot combine a specific suggestion ID with --all")

    resolved = resolve_suggest_target(target)
    baseline_wav = resolve_baseline_wav(resolved, render_baseline=render_baseline)

    if suggestion_id is not None:
        ids_to_render = [suggestion_id]
    else:
        ids_to_render = list_suggestion_ids(resolved.suggestions_dir)
        if not ids_to_render:
            raise ValueError(f"no suggestions found in {resolved.suggestions_dir}")

    orig_sr, orig_channels, orig_duration_s, orig_fmt = _probe_baseline_format(baseline_wav)
    baseline_sha = compute_file_sha256(resolved.script_path)
    with open(resolved.script_path, "r", encoding="utf-8") as f:
        orig_source = f.read()
    orig_trace = trace_movement_script(
        resolved.script_path,
        fallback_duration=orig_duration_s,
        raise_on_error=True,
    )

    rendered_items: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    for sid in ids_to_render:
        try:
            item = _render_single_suggestion(
                target=resolved,
                sug_id=sid,
                baseline_wav=baseline_wav,
                baseline_sha=baseline_sha,
                orig_source=orig_source,
                orig_trace=orig_trace,
                orig_sr=orig_sr,
                orig_channels=orig_channels,
                orig_duration_s=orig_duration_s,
                orig_fmt=orig_fmt,
            )
            rendered_items.append(item)
        except (ValueError, TypeError, FileNotFoundError, OSError) as exc:
            errors.append(
                {
                    "id": sid,
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
            )

    return {
        "ok": len(errors) == 0,
        "script": resolved.script_path,
        "baseline_wav": baseline_wav,
        "baseline_sha": baseline_sha,
        "suggestions_dir": resolved.suggestions_dir,
        "rendered": rendered_items,
        "errors": errors,
    }


def resolve_render_cli_args(
    pos_tokens: Sequence[str],
    render_all: bool = False,
) -> Tuple[str, Optional[str], bool]:
    """Disambiguates `[target] [id]` positional arguments for `monochord suggest render`."""
    tokens = list(pos_tokens)
    if len(tokens) == 0:
        return ".", None, True

    if len(tokens) == 1:
        tok = tokens[0]
        abs_tok = os.path.abspath(tok)
        # Support passing `_suggestions/<id>` directly
        if os.path.isdir(abs_tok) and os.path.basename(os.path.dirname(abs_tok)) == SUGGESTIONS_DIR_NAME:
            sug_id = os.path.basename(abs_tok)
            script_dir = os.path.dirname(os.path.dirname(abs_tok))
            if render_all:
                raise ValueError("cannot combine a specific suggestion ID with --all")
            return script_dir, sug_id, False

        if os.path.exists(abs_tok):
            return tok, None, True

        looks_like_path = (
            "/" in tok
            or "\\" in tok
            or tok in (".", "..")
            or tok.endswith((".py", ".wav", ".mp3"))
        )
        if looks_like_path:
            raise FileNotFoundError(f"path does not exist: {tok}")

        if render_all:
            raise ValueError("cannot combine a specific suggestion ID with --all")
        return ".", tok, False

    if len(tokens) == 2:
        if render_all:
            raise ValueError("cannot combine a specific suggestion ID with --all")
        return tokens[0], tokens[1], False

    raise ValueError(
        "too many positional arguments for 'monochord suggest render'; "
        "usage: monochord suggest render [target] [<id> | --all]"
    )


def get_suggestions_status(target: str = ".") -> Dict[str, Any]:
    """Returns structured status of all suggestions merged with `_suggestions/decisions.json`."""
    resolved = resolve_suggest_target(target)
    current_sha = compute_file_sha256(resolved.script_path)
    baseline_wav = find_baseline_wav(resolved.script_path)
    decisions = load_decisions(resolved.suggestions_dir)
    ids = list_suggestion_ids(resolved.suggestions_dir)

    suggestions: List[Dict[str, Any]] = []
    counts = {
        "total": 0,
        "accepted": 0,
        "rejected": 0,
        "pending": 0,
        "stale": 0,
        "unrendered": 0,
    }

    for sid in ids:
        sug_dir = os.path.join(resolved.suggestions_dir, sid)
        meta_path = os.path.join(sug_dir, SUGGESTION_META_FILENAME)
        script_p = os.path.join(sug_dir, SUGGESTION_SCRIPT_FILENAME)
        diff_p = os.path.join(sug_dir, SUGGESTION_DIFF_FILENAME)
        clip_p = os.path.join(sug_dir, SUGGESTION_CLIP_FILENAME)

        raw_meta: Dict[str, Any] = {}
        meta_err: Optional[str] = None
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    raw_meta = loaded
                else:
                    meta_err = "suggestion.json is not a JSON object"
            except (OSError, json.JSONDecodeError) as exc:
                meta_err = str(exc)
        else:
            meta_err = f"missing {SUGGESTION_META_FILENAME}"

        dec = decisions.get(sid, {})
        dec_status = str(dec.get("status", "pending"))
        if dec_status not in VALID_DECISION_STATUSES:
            dec_status = "pending"

        rec_sha = raw_meta.get("baseline_sha")
        dec_sha = dec.get("baseline_sha")
        is_rendered = bool(raw_meta.get("rendered_at")) and _is_valid_wav_file(clip_p)
        is_stale = bool(
            (rec_sha and rec_sha != current_sha)
            or (dec_sha and dec_sha != current_sha)
        )

        counts["total"] += 1
        counts[dec_status] += 1
        if is_stale:
            counts["stale"] += 1
        if not is_rendered:
            counts["unrendered"] += 1

        entry: Dict[str, Any] = {
            "id": sid,
            "status": dec_status,
            "decided_at": dec.get("decided_at"),
            "rendered": is_rendered,
            "stale": is_stale,
            "title": raw_meta.get("title", sid),
            "summary": raw_meta.get("summary", ""),
            "rationale": raw_meta.get("rationale", ""),
            "section": raw_meta.get("section"),
            "scope": raw_meta.get("scope"),
            "implementation": raw_meta.get("implementation"),
            "start_s": raw_meta.get("start_s"),
            "duration_s": raw_meta.get("duration_s"),
            "detected_change_s": raw_meta.get("detected_change_s"),
            "timing_matches": raw_meta.get("timing_matches"),
            "diff_stems": raw_meta.get("diff_stems", []),
            "diff_lines": raw_meta.get("diff_lines", 0),
            "baseline_sha": rec_sha,
            "rendered_at": raw_meta.get("rendered_at"),
            "warnings": raw_meta.get("warnings", []),
            "script_path": script_p if os.path.isfile(script_p) else None,
            "diff_path": diff_p if os.path.isfile(diff_p) else None,
            "clip_path": clip_p if os.path.isfile(clip_p) else None,
            "metadata_path": meta_path if os.path.isfile(meta_path) else None,
        }
        if meta_err:
            entry["error"] = meta_err
        suggestions.append(entry)

    return {
        "ok": True,
        "script": resolved.script_path,
        "baseline_wav": baseline_wav,
        "baseline_sha": current_sha,
        "suggestions_dir": resolved.suggestions_dir,
        "counts": counts,
        "suggestions": suggestions,
    }


def clear_suggestions(target: str = ".") -> Dict[str, Any]:
    """Deletes `<script_dir>/_suggestions/` and returns a summary dict."""
    resolved = resolve_suggest_target(target)
    existed = os.path.isdir(resolved.suggestions_dir)
    removed_ids = list_suggestion_ids(resolved.suggestions_dir) if existed else []
    if existed:
        shutil.rmtree(resolved.suggestions_dir)
    return {
        "ok": True,
        "script": resolved.script_path,
        "suggestions_dir": resolved.suggestions_dir,
        "cleared": existed,
        "removed_count": len(removed_ids),
        "removed_ids": removed_ids,
    }


def format_suggest_render_report(report: Dict[str, Any]) -> str:
    status_lbl = "OK" if report.get("ok") else "FAILED"
    lines = [
        f"monochord suggest render: {os.path.basename(report['script'])}  {status_lbl}  "
        f"({len(report.get('rendered', []))} rendered, {len(report.get('errors', []))} failed)"
    ]
    for item in report.get("rendered", []):
        st_s = float(item.get("start_s", 0.0) or 0.0)
        dur_s = float(item.get("duration_s", 0.0) or 0.0)
        tm_lbl = "timing=match" if item.get("timing_matches") else "timing=altered"
        stems_str = ", ".join(item.get("diff_stems") or []) or "none"
        lines.append(
            f"  ✓ {item['id']}: {format_mmss(st_s)}..{format_mmss(st_s + dur_s)} ({dur_s:g}s, {tm_lbl}) "
            f"stems=[{stems_str}] — {item.get('title', '')}"
        )
        for w in item.get("warnings", []):
            lines.append(f"      warning: {w}")
    for err in report.get("errors", []):
        sid = err.get("id") or "suggest"
        lines.append(f"  ✘ {sid}: {err.get('type', 'Error')}: {err.get('message', '')}")
    return "\n".join(lines)


def format_suggest_status_report(report: Dict[str, Any]) -> str:
    c = report.get("counts", {})
    lines = [
        f"monochord suggest status: {report['script']}  "
        f"({c.get('total', 0)} total: {c.get('accepted', 0)} accepted, "
        f"{c.get('rejected', 0)} rejected, {c.get('pending', 0)} pending"
        + (f", {c['stale']} stale" if c.get("stale") else "")
        + ")"
    ]
    sym_map = {"accepted": "✔", "rejected": "✘", "pending": "·"}
    for s in report.get("suggestions", []):
        mark = sym_map.get(s.get("status", "pending"), "·")
        badges: List[str] = [s.get("status", "pending")]
        if s.get("stale"):
            badges.append("STALE")
        if not s.get("rendered"):
            badges.append("UNRENDERED")
        if s.get("timing_matches") is False:
            badges.append("timing-altered")
        st_s = s.get("start_s")
        dur_s = s.get("duration_s")
        win_str = (
            f"{format_mmss(float(st_s))} (+{float(dur_s):g}s)"
            if isinstance(st_s, (int, float)) and isinstance(dur_s, (int, float))
            else "window=?"
        )
        stems_str = ", ".join(s.get("diff_stems") or []) or "none"
        lines.append(
            f"  {mark} {s['id']} [{', '.join(badges)}] {win_str} stems=[{stems_str}] — {s.get('title', '')}"
        )
        if s.get("diff_path"):
            lines.append(f"      diff: {s['diff_path']}")
    return "\n".join(lines)


def format_suggest_clear_report(report: Dict[str, Any]) -> str:
    if report.get("cleared"):
        return (
            f"monochord suggest clear: removed {report.get('removed_count', 0)} suggestion(s) "
            f"from {report['suggestions_dir']}"
        )
    return f"monochord suggest clear: nothing to remove ({report['suggestions_dir']} does not exist)"


# ---------------------------------------------------------------------------
# 5. Full-Song Splice & On-The-Fly A/B Transport Controller
# ---------------------------------------------------------------------------

VALID_SOURCE_MODES = ("suggestion", "original")


@dataclass(frozen=True)
class SuggestionItem:
    """Immutable view of one rendered suggestion with sample-frame splice bounds and review status."""

    index: int
    id: str
    title: str
    summary: str
    rationale: str
    section: Optional[str]
    scope: Optional[str]
    implementation: Optional[str]
    start_s: float
    duration_s: float
    end_s: float
    effective_end_s: float
    clip_start_s: float
    clip_end_s: float
    pad_pre_s: float
    pad_post_s: float
    detected_change_s: Optional[float]
    timing_matches: bool
    orig_duration_s: float
    sug_duration_s: float
    diff_stems: Tuple[str, ...]
    diff_lines: int
    line_status: Dict[str, Any]
    diff_text: str
    warnings: Tuple[str, ...]
    baseline_sha: Optional[str]
    rendered_at: Optional[str]
    status: str  # "accepted" | "rejected" | "pending"
    decided_at: Optional[str]
    stale: bool
    script_path: str
    clip_path: str
    diff_path: str
    metadata_path: str
    start_frame: int
    nominal_end_frame: int
    effective_end_frame: int
    clip_start_frame: int
    clip_end_frame: int


@dataclass
class _LoadedSuggestion:
    """Internal holder pairing a `SuggestionItem` with its open `SeekableWavReader`."""

    item: SuggestionItem
    clip_reader: SeekableWavReader
    script_mtime: float = 0.0


@dataclass(frozen=True)
class _DynamicCrossfade:
    """In-flight ~20 ms transition ramp triggered by mid-window A/B flip or mid-splice `j`/`k` browse."""

    start_frame: int
    end_frame: int
    loaded: _LoadedSuggestion
    start_weight: float
    end_weight: float


@dataclass(frozen=True)
class SuggestSnapshot:
    """Complete immutable view state at the audible playhead for Priority 1.3's Cairo review UI."""

    title: str
    script_path: str
    baseline_wav: str
    position_seconds: float
    total_seconds: float
    baseline_seconds: float
    playing: bool
    scrubbing: bool
    source_mode: str  # "suggestion" | "original"
    in_suggestion_window: bool
    suggestion_audible: bool
    selected_index: int
    selected: Optional[SuggestionItem]
    suggestions: Tuple[SuggestionItem, ...]
    position: TimelinePosition
    section: Optional[SectionMarker]
    trace: MovementTrace
    orig_trace: MovementTrace
    sug_trace: Optional[MovementTrace]
    diff_stem_names: Tuple[str, ...]
    diff_stems: Tuple[StemTrace, ...]
    diff_stem_states: Tuple[ActiveStemState, ...]
    line_status: Dict[str, Any]
    suggestion_line_status: Dict[str, Any]
    diff_text: str
    diff_lines: Tuple[str, ...]
    flush_epoch: int
    sample_rate: int
    channels: int
    format_label: str
    agent_ref: str


_EMPTY_LINE_STATUS: Dict[str, Any] = {"lines": {}, "deleted_after": {}}


def _copy_line_status(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        return {"lines": {}, "deleted_after": {}}
    raw_lines = raw.get("lines")
    raw_del = raw.get("deleted_after")
    lines_cp = {str(k): str(v) for k, v in raw_lines.items()} if isinstance(raw_lines, dict) else {}
    del_cp: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw_del, dict):
        for k, v in raw_del.items():
            if isinstance(v, dict):
                del_cp[str(k)] = {
                    "count": int(v.get("count", 0) or 0),
                    "preview": str(v.get("preview", "") or ""),
                }
    return {"lines": lines_cp, "deleted_after": del_cp}


def _trace_suggestion_script(
    sug_script_path: str,
    script_dir: str,
    sug_id: str,
    fallback_duration: float,
) -> MovementTrace:
    """Traces `_suggestions/<id>/song.py` in `script_dir` context without leaving temp `.py` files."""
    abs_sug = os.path.abspath(sug_script_path)
    if not os.path.isfile(abs_sug):
        return MovementTrace(
            script_path=None,
            source_lines=(),
            statement_spans={},
            const_names=(),
            func_names=(),
            timeline_seconds=fallback_duration,
            meter_map=TimelineMeterMap.default(fallback_duration),
            sections=(),
            stems=(),
            duration_seconds=fallback_duration,
        )

    with open(abs_sug, "r", encoding="utf-8") as f:
        sug_source = f.read()

    pid_tid = f"{os.getpid()}_{threading.get_ident()}"
    tmp_script = os.path.join(script_dir, f".suggest_trace_{sug_id}_{pid_tid}.py")
    try:
        with open(tmp_script, "w", encoding="utf-8") as f:
            f.write(sug_source)
        tr, _ = _trace_movement_script_impl(
            tmp_script,
            fallback_duration=fallback_duration,
            raise_on_error=False,
        )
        tr.script_path = abs_sug
        return tr
    finally:
        if os.path.exists(tmp_script):
            try:
                os.remove(tmp_script)
            except OSError:
                pass


class SuggestController:
    """Sample-accurate full-song splice & on-the-fly A/B transport controller for `monochord suggest`."""

    XFADE_SECONDS = 0.020
    FADEOUT_SECONDS = 0.030
    DEFAULT_PREROLL_SECONDS = 3.0
    JUMP_SECONDS = 5.0

    def __init__(
        self,
        target: Union[str, SuggestTarget] = ".",
        baseline_wav: Optional[str] = None,
        initial_seconds: float = 0.0,
        initial_source_mode: str = "suggestion",
        selected_id: Optional[str] = None,
    ) -> None:
        init_s = validate_nonneg_seconds(initial_seconds, "initial_seconds")
        clean_mode = str(initial_source_mode).strip().lower()
        if clean_mode not in VALID_SOURCE_MODES:
            raise ValueError(
                f"invalid initial_source_mode {initial_source_mode!r}; "
                f"valid choices: {', '.join(repr(m) for m in VALID_SOURCE_MODES)}"
            )

        self.target: SuggestTarget = (
            target if isinstance(target, SuggestTarget) else resolve_suggest_target(target)
        )
        self.baseline_wav: str = (
            os.path.abspath(baseline_wav)
            if baseline_wav is not None
            else resolve_baseline_wav(self.target, render_baseline=False)
        )

        self._lock = threading.RLock()
        self._trace_lock = threading.Lock()

        self.baseline_reader = SeekableWavReader(self.baseline_wav)
        try:
            self.sample_rate: int = int(self.baseline_reader.sample_rate)
            self.channels: int = int(self.baseline_reader.channels)
            self.format_label: str = str(self.baseline_reader.format_label)
            self.baseline_frames: int = int(self.baseline_reader.n_frames)
            self.baseline_duration_seconds: float = float(self.baseline_reader.duration_seconds)

            self._xfade_frames: int = max(1, int(round(self.XFADE_SECONDS * self.sample_rate)))
            self._fadeout_frames: int = max(1, int(round(self.FADEOUT_SECONDS * self.sample_rate)))

            self.baseline_sha: str = (
                compute_file_sha256(self.target.script_path)
                if os.path.isfile(self.target.script_path)
                else ""
            )

            self._loaded: List[_LoadedSuggestion] = []
            self._orig_trace: Optional[MovementTrace] = None
            self._orig_trace_sha: str = ""
            self._sug_traces: Dict[str, Tuple[float, MovementTrace]] = {}

            self._selected_index: int = -1
            self._source_mode: str = clean_mode
            self._playing: bool = False
            self._scrubbing: bool = False
            self._was_playing_before_scrub: bool = False
            self._auto_stopped: bool = False
            self._flush_epoch: int = 0
            self._dynamic_xfade: Optional[_DynamicCrossfade] = None

            self._load_suggestions_unlocked(preferred_id=selected_id)

            sel = self._selected_loaded_unlocked()
            max_init_f = self._max_seek_frame_unlocked(
                self._source_mode, sel.item if sel is not None else None
            )
            self._cursor_frame: int = max(
                0, min(max_init_f, int(round(init_s * self.sample_rate)))
            )
            self._skip_entry_xfade: bool = bool(
                sel is not None and self._cursor_frame >= sel.item.start_frame
            )
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        """Closes the baseline WAV reader and all loaded suggestion `clip.wav` readers."""
        with self._lock:
            self._playing = False
            self._dynamic_xfade = None
            loaded = list(self._loaded)
            self._loaded.clear()
            self._selected_index = -1
            base_rdr = getattr(self, "baseline_reader", None)
        for entry in loaded:
            try:
                entry.clip_reader.close()
            except Exception:
                pass
        if base_rdr is not None:
            try:
                base_rdr.close()
            except Exception:
                pass

    def __enter__(self) -> "SuggestController":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Suggestion Loading & Reloading
    # ------------------------------------------------------------------

    def _build_loaded_suggestion(
        self,
        index: int,
        sid: str,
        decisions: Dict[str, Dict[str, Any]],
        orig_source_cache: List[Optional[str]],
    ) -> Optional[_LoadedSuggestion]:
        sug_dir = os.path.join(self.target.suggestions_dir, sid)
        meta_path = os.path.join(sug_dir, SUGGESTION_META_FILENAME)
        script_p = os.path.join(sug_dir, SUGGESTION_SCRIPT_FILENAME)
        diff_p = os.path.join(sug_dir, SUGGESTION_DIFF_FILENAME)
        clip_p = os.path.join(sug_dir, SUGGESTION_CLIP_FILENAME)

        if not os.path.isfile(meta_path) or not _is_valid_wav_file(clip_p):
            return None

        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                raw_meta = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"suggestion {sid!r}: invalid {SUGGESTION_META_FILENAME}: {exc}") from exc

        if not isinstance(raw_meta, dict):
            raise ValueError(f"suggestion {sid!r}: {SUGGESTION_META_FILENAME} must contain a JSON object")

        clip_reader = SeekableWavReader(clip_p)
        try:
            if int(clip_reader.sample_rate) != self.sample_rate:
                raise ValueError(
                    f"suggestion {sid!r}: clip.wav sample rate ({clip_reader.sample_rate} Hz) "
                    f"does not match baseline WAV ({self.sample_rate} Hz)"
                )

            sr_f = float(max(1, self.sample_rate))
            start_s = max(0.0, float(raw_meta.get("start_s", 0.0) or 0.0))
            duration_s = max(
                0.0,
                float(
                    raw_meta["duration_s"]
                    if raw_meta.get("duration_s") is not None
                    else clip_reader.duration_seconds
                ),
            )
            end_s = round(start_s + duration_s, 6)

            raw_clip_start = raw_meta.get("clip_start_s")
            clip_start_s = max(0.0, float(raw_clip_start)) if raw_clip_start is not None else start_s
            clip_start_frame = max(0, int(round(clip_start_s * sr_f)))
            clip_end_frame = clip_start_frame + int(clip_reader.n_frames)
            clip_end_s = round(clip_end_frame / sr_f, 6)
            pad_pre_s = round(
                float(raw_meta["pad_pre_s"])
                if raw_meta.get("pad_pre_s") is not None
                else max(0.0, start_s - (clip_start_frame / sr_f)),
                6,
            )

            timing_matches = bool(raw_meta.get("timing_matches", True))
            orig_dur_s = float(
                raw_meta["orig_duration_s"]
                if raw_meta.get("orig_duration_s") is not None
                else self.baseline_duration_seconds
            )
            has_sug_dur = raw_meta.get("sug_duration_s") is not None
            sug_dur_s = float(
                raw_meta["sug_duration_s"]
                if has_sug_dur
                else (orig_dur_s if timing_matches else clip_end_s)
            )

            start_frame = max(0, int(round(start_s * sr_f)))
            nominal_end_frame = max(start_frame, int(round((start_s + duration_s) * sr_f)))
            if timing_matches:
                effective_end_frame = max(
                    start_frame,
                    min(nominal_end_frame, clip_end_frame, self.baseline_frames),
                )
            else:
                sug_end_frame = (
                    max(start_frame, int(round(sug_dur_s * sr_f)))
                    if has_sug_dur
                    else clip_end_frame
                )
                effective_end_frame = max(
                    start_frame,
                    min(nominal_end_frame, clip_end_frame, sug_end_frame),
                )

            effective_end_s = round(effective_end_frame / sr_f, 6)
            pad_post_s = round(
                float(raw_meta["pad_post_s"])
                if raw_meta.get("pad_post_s") is not None
                else max(0.0, clip_end_s - effective_end_s),
                6,
            )

            diff_text = ""
            if os.path.isfile(diff_p):
                try:
                    with open(diff_p, "r", encoding="utf-8") as f:
                        diff_text = f.read()
                except OSError:
                    diff_text = ""
            elif os.path.isfile(script_p) and os.path.isfile(self.target.script_path):
                if orig_source_cache[0] is None:
                    with open(self.target.script_path, "r", encoding="utf-8") as f:
                        orig_source_cache[0] = f.read()
                with open(script_p, "r", encoding="utf-8") as f:
                    sug_src = f.read()
                diff_text, _, computed_ls, _, _ = compute_line_diff(
                    orig_source=orig_source_cache[0] or "",
                    sug_source=sug_src,
                    fromfile=os.path.basename(self.target.script_path),
                    tofile=f"{SUGGESTIONS_DIR_NAME}/{sid}/{SUGGESTION_SCRIPT_FILENAME}",
                )
                if "line_status" not in raw_meta:
                    raw_meta["line_status"] = computed_ls

            dec = decisions.get(sid, {})
            dec_status = str(dec.get("status", "pending")).strip().lower()
            if dec_status not in VALID_DECISION_STATUSES:
                dec_status = "pending"

            rec_sha = raw_meta.get("baseline_sha")
            dec_sha = dec.get("baseline_sha")
            is_stale = bool(
                self.baseline_sha
                and (
                    (rec_sha and rec_sha != self.baseline_sha)
                    or (dec_sha and dec_sha != self.baseline_sha)
                )
            )

            det_raw = raw_meta.get("detected_change_s")
            det_s = float(det_raw) if isinstance(det_raw, (int, float)) and not isinstance(det_raw, bool) else None

            raw_stems = raw_meta.get("diff_stems") or ()
            diff_stems = tuple(str(s) for s in raw_stems if isinstance(s, str) and s)
            raw_warns = raw_meta.get("warnings") or ()
            warnings_tup = tuple(str(w) for w in raw_warns if w is not None)

            script_mtime = 0.0
            if os.path.isfile(script_p):
                try:
                    script_mtime = os.stat(script_p).st_mtime
                except OSError:
                    script_mtime = 0.0

            item = SuggestionItem(
                index=index,
                id=sid,
                title=str(raw_meta.get("title") or sid),
                summary=str(raw_meta.get("summary") or ""),
                rationale=str(raw_meta.get("rationale") or ""),
                section=str(raw_meta["section"]) if raw_meta.get("section") is not None else None,
                scope=str(raw_meta["scope"]) if raw_meta.get("scope") is not None else None,
                implementation=(
                    str(raw_meta["implementation"])
                    if raw_meta.get("implementation") is not None
                    else None
                ),
                start_s=round(start_s, 4),
                duration_s=round(duration_s, 4),
                end_s=end_s,
                effective_end_s=effective_end_s,
                clip_start_s=round(clip_start_frame / sr_f, 6),
                clip_end_s=clip_end_s,
                pad_pre_s=pad_pre_s,
                pad_post_s=pad_post_s,
                detected_change_s=det_s,
                timing_matches=timing_matches,
                orig_duration_s=round(orig_dur_s, 4),
                sug_duration_s=round(sug_dur_s, 4),
                diff_stems=diff_stems,
                diff_lines=int(raw_meta.get("diff_lines", 0) or 0),
                line_status=_copy_line_status(raw_meta.get("line_status")),
                diff_text=diff_text,
                warnings=warnings_tup,
                baseline_sha=str(rec_sha) if rec_sha is not None else None,
                rendered_at=str(raw_meta["rendered_at"]) if raw_meta.get("rendered_at") is not None else None,
                status=dec_status,
                decided_at=str(dec["decided_at"]) if dec.get("decided_at") is not None else None,
                stale=is_stale,
                script_path=os.path.abspath(script_p),
                clip_path=os.path.abspath(clip_p),
                diff_path=os.path.abspath(diff_p),
                metadata_path=os.path.abspath(meta_path),
                start_frame=start_frame,
                nominal_end_frame=nominal_end_frame,
                effective_end_frame=effective_end_frame,
                clip_start_frame=clip_start_frame,
                clip_end_frame=clip_end_frame,
            )
            return _LoadedSuggestion(item=item, clip_reader=clip_reader, script_mtime=script_mtime)
        except Exception:
            clip_reader.close()
            raise

    def _load_suggestions_unlocked(self, preferred_id: Optional[str] = None) -> None:
        self.baseline_sha = (
            compute_file_sha256(self.target.script_path)
            if os.path.isfile(self.target.script_path)
            else ""
        )
        decisions = load_decisions(self.target.suggestions_dir)
        ids = list_suggestion_ids(self.target.suggestions_dir)
        orig_source_cache: List[Optional[str]] = [None]

        new_loaded: List[_LoadedSuggestion] = []
        try:
            for sid in ids:
                built = self._build_loaded_suggestion(
                    index=len(new_loaded),
                    sid=sid,
                    decisions=decisions,
                    orig_source_cache=orig_source_cache,
                )
                if built is not None:
                    new_loaded.append(built)
        except Exception:
            for entry in new_loaded:
                entry.clip_reader.close()
            raise

        old_loaded = list(self._loaded)
        self._dynamic_xfade = None
        self._loaded = new_loaded

        if not new_loaded:
            self._selected_index = -1
        elif preferred_id is not None:
            matched_idx = next(
                (i for i, e in enumerate(new_loaded) if e.item.id == preferred_id),
                None,
            )
            if matched_idx is not None:
                self._selected_index = matched_idx
            else:
                self._selected_index = max(0, min(len(new_loaded) - 1, max(0, self._selected_index)))
        else:
            self._selected_index = max(0, min(len(new_loaded) - 1, max(0, self._selected_index)))

        for old_entry in old_loaded:
            try:
                old_entry.clip_reader.close()
            except Exception:
                pass

    def reload_suggestions(self) -> int:
        """Reloads `_suggestions/` and `decisions.json` in place, returning the rendered suggestion count."""
        with self._lock:
            prev_sel = self._selected_loaded_unlocked()
            prev_id = prev_sel.item.id if prev_sel is not None else None
            self._load_suggestions_unlocked(preferred_id=prev_id)
            sel = self._selected_loaded_unlocked()
            max_f = self._max_seek_frame_unlocked(
                self._source_mode, sel.item if sel is not None else None
            )
            if self._cursor_frame > max_f:
                self._cursor_frame = max_f
                self._playing = False
            self._skip_entry_xfade = bool(
                sel is not None and self._cursor_frame >= sel.item.start_frame
            )
            self._flush_epoch += 1
            loaded_count = len(self._loaded)
        with self._trace_lock:
            self._sug_traces.clear()
            self._orig_trace = None
            self._orig_trace_sha = ""
        return loaded_count

    # ------------------------------------------------------------------
    # Properties & Internal Helpers
    # ------------------------------------------------------------------

    def _selected_loaded_unlocked(self) -> Optional[_LoadedSuggestion]:
        if 0 <= self._selected_index < len(self._loaded):
            return self._loaded[self._selected_index]
        return None

    def _max_seek_frame_unlocked(
        self,
        source_mode: str,
        sel_item: Optional[SuggestionItem],
    ) -> int:
        if (
            source_mode == "suggestion"
            and sel_item is not None
            and not sel_item.timing_matches
            and sel_item.effective_end_frame > self.baseline_frames
        ):
            return sel_item.effective_end_frame
        return self.baseline_frames

    def _audible_frame_unlocked(self, queued_seconds: float = 0.0) -> int:
        if not self._playing and not self._auto_stopped:
            return self._cursor_frame
        q_f = 0
        if math.isfinite(float(queued_seconds)) and float(queued_seconds) > 0.0:
            q_f = max(0, int(round(float(queued_seconds) * self.sample_rate)))
        return max(0, self._cursor_frame - q_f)

    def _is_audibly_playing_unlocked(self, queued_seconds: float = 0.0) -> bool:
        if self._playing:
            return True
        q_sec = float(queued_seconds) if math.isfinite(float(queued_seconds)) else 0.0
        if self._auto_stopped and q_sec > 1e-4:
            return self._audible_frame_unlocked(q_sec) < self._cursor_frame
        return False

    @property
    def cursor_frame(self) -> int:
        with self._lock:
            return self._cursor_frame

    @property
    def position_seconds(self) -> float:
        with self._lock:
            return self._cursor_frame / float(max(1, self.sample_rate))

    def audible_position_seconds(self, queued_seconds: float = 0.0) -> float:
        """Returns the audible playback timestamp compensating for `queued_seconds` in SDL's queue."""
        with self._lock:
            return self._audible_frame_unlocked(queued_seconds) / float(max(1, self.sample_rate))

    @property
    def total_seconds(self) -> float:
        with self._lock:
            sel = self._selected_loaded_unlocked()
            max_f = self._max_seek_frame_unlocked(
                self._source_mode, sel.item if sel is not None else None
            )
            return max_f / float(max(1, self.sample_rate))

    @property
    def playing(self) -> bool:
        with self._lock:
            return self._playing

    @property
    def scrubbing(self) -> bool:
        with self._lock:
            return self._scrubbing

    @property
    def source_mode(self) -> str:
        with self._lock:
            return self._source_mode

    @property
    def selected_index(self) -> int:
        with self._lock:
            return self._selected_index

    @property
    def selected_suggestion(self) -> Optional[SuggestionItem]:
        with self._lock:
            sel = self._selected_loaded_unlocked()
            return sel.item if sel is not None else None

    @property
    def suggestions(self) -> Tuple[SuggestionItem, ...]:
        with self._lock:
            return tuple(e.item for e in self._loaded)

    @property
    def flush_epoch(self) -> int:
        with self._lock:
            return self._flush_epoch

    @property
    def audio_flush_generation(self) -> int:
        with self._lock:
            return self._flush_epoch

    # ------------------------------------------------------------------
    # Splice Geometry & Instantaneous Blend Weight Evaluation
    # ------------------------------------------------------------------

    def _splice_bounds_unlocked(
        self, item: SuggestionItem
    ) -> Tuple[int, int, int, int, int, int, int]:
        """Returns `(start_f, entry_lo, entry_hi, win_end_f, exit_lo, exit_hi, splice_hi)`."""
        start_f = item.start_frame
        win_end_f = item.effective_end_frame
        if start_f > 0 and not self._skip_entry_xfade:
            entry_lo = start_f
            entry_hi = min(win_end_f, start_f + self._xfade_frames)
        else:
            entry_lo = start_f
            entry_hi = start_f

        if item.timing_matches:
            if win_end_f >= self.baseline_frames:
                exit_lo = win_end_f
                exit_hi = win_end_f
                splice_hi = min(win_end_f, self.baseline_frames)
            else:
                post_avail = max(
                    0,
                    min(
                        self._xfade_frames,
                        item.clip_end_frame - win_end_f,
                        self.baseline_frames - win_end_f,
                    ),
                )
                exit_hi = win_end_f + post_avail
                exit_lo = max(entry_hi, exit_hi - self._xfade_frames)
                splice_hi = exit_hi
        else:
            exit_lo = win_end_f
            exit_hi = win_end_f
            splice_hi = win_end_f

        return start_f, entry_lo, entry_hi, win_end_f, exit_lo, exit_hi, splice_hi

    def _eval_active_blend_at_frame_unlocked(
        self, frame: int
    ) -> Tuple[Optional[_LoadedSuggestion], float]:
        """Evaluates `(active_loaded_suggestion, blend_weight)` at exact song `frame`."""
        xf = self._dynamic_xfade
        if xf is not None and frame < xf.end_frame:
            if frame <= xf.start_frame:
                return xf.loaded, float(xf.start_weight)
            xf_len = max(1, xf.end_frame - xf.start_frame)
            k = float(frame - xf.start_frame)
            r = 0.5 * (1.0 - math.cos(math.pi * (k + 1.0) / float(xf_len + 1)))
            return xf.loaded, float(xf.start_weight + (xf.end_weight - xf.start_weight) * r)

        sel = self._selected_loaded_unlocked()
        if self._source_mode != "suggestion" or sel is None:
            return sel, 0.0

        start_f, entry_lo, entry_hi, _win_end_f, exit_lo, exit_hi, splice_hi = (
            self._splice_bounds_unlocked(sel.item)
        )
        if frame < start_f or frame >= splice_hi:
            return sel, 0.0
        if entry_lo <= frame < entry_hi:
            n_in = max(1, entry_hi - entry_lo)
            k_in = float(frame - entry_lo)
            return sel, 0.5 * (1.0 - math.cos(math.pi * (k_in + 1.0) / float(n_in + 1)))
        if sel.item.timing_matches and exit_lo <= frame < exit_hi:
            n_out = max(1, exit_hi - exit_lo)
            k_out = float(frame - exit_lo)
            return sel, 0.5 * (1.0 + math.cos(math.pi * (k_out + 1.0) / float(n_out + 1)))
        return sel, 1.0

    # ------------------------------------------------------------------
    # Source Mode Flip (`Tab` / `a` / `b`), Browse (`j`/`k`), Audition (`Enter`/`c`)
    # ------------------------------------------------------------------

    def set_source_mode(self, mode: str, queued_seconds: float = 0.0) -> str:
        """Sets `source_mode` (`'suggestion'` or `'original'`), crossfading on the fly inside `[start_s, end_s]`."""
        clean_mode = str(mode).strip().lower()
        if clean_mode not in VALID_SOURCE_MODES:
            raise ValueError(
                f"invalid source_mode {mode!r}; "
                f"valid choices: {', '.join(repr(m) for m in VALID_SOURCE_MODES)}"
            )

        with self._lock:
            if clean_mode == self._source_mode:
                return self._source_mode

            sel = self._selected_loaded_unlocked()
            if sel is None:
                self._source_mode = clean_mode
                return self._source_mode

            audibly_playing = self._is_audibly_playing_unlocked(queued_seconds)
            audible_f = self._audible_frame_unlocked(queued_seconds)
            active_sug, cur_w = self._eval_active_blend_at_frame_unlocked(audible_f)
            start_f, _e_lo, _e_hi, win_end_f, _x_lo, _x_hi, splice_hi = (
                self._splice_bounds_unlocked(sel.item)
            )

            # Switching to `"original"` when past `baseline_frames` (longer `timing_matches=False` clip)
            if clean_mode == "original" and audible_f >= self.baseline_frames:
                self._source_mode = "original"
                self._cursor_frame = self.baseline_frames
                self._playing = False
                self._auto_stopped = False
                self._dynamic_xfade = None
                self._skip_entry_xfade = (self._cursor_frame >= start_f)
                self._flush_epoch += 1
                return self._source_mode

            in_active_region = (start_f <= audible_f < splice_hi) or (
                active_sug is not None and cur_w > 1e-4
            )

            if not in_active_region:
                # Outside `[start_s, end_s]`: arm `source_mode` without glitching audio.
                # Only rewind & flush if SDL's lookahead buffer already crossed `start_f`!
                self._source_mode = clean_mode
                self._skip_entry_xfade = (audible_f >= start_f)
                if audibly_playing and audible_f < start_f < self._cursor_frame:
                    self._cursor_frame = audible_f
                    self._playing = True
                    self._auto_stopped = False
                    self._flush_epoch += 1
                return self._source_mode

            # Inside `[start_s, end_s]`: flip immediately at `audible_f` with a ~20 ms crossfade!
            if not audibly_playing:
                self._source_mode = clean_mode
                self._dynamic_xfade = None
                if clean_mode == "original" and self._cursor_frame > self.baseline_frames:
                    self._cursor_frame = self.baseline_frames
                self._skip_entry_xfade = (self._cursor_frame >= start_f)
                self._flush_epoch += 1
                return self._source_mode

            if clean_mode == "original":
                src_loaded = active_sug if active_sug is not None else sel
                xf_end = min(
                    audible_f + self._xfade_frames,
                    src_loaded.item.clip_end_frame,
                    self.baseline_frames,
                )
                if xf_end > audible_f and cur_w > 1e-4:
                    self._dynamic_xfade = _DynamicCrossfade(
                        start_frame=audible_f,
                        end_frame=xf_end,
                        loaded=src_loaded,
                        start_weight=cur_w,
                        end_weight=0.0,
                    )
                else:
                    self._dynamic_xfade = None
                self._source_mode = "original"
                self._cursor_frame = audible_f
                self._skip_entry_xfade = (audible_f >= start_f)
                self._playing = True
                self._auto_stopped = False
                self._flush_epoch += 1
            else:
                sel_w = cur_w if active_sug is sel else 0.0
                xf_end = min(
                    audible_f + self._xfade_frames,
                    win_end_f,
                    sel.item.clip_end_frame,
                )
                if xf_end > audible_f and sel_w < 1.0 - 1e-4:
                    self._dynamic_xfade = _DynamicCrossfade(
                        start_frame=audible_f,
                        end_frame=xf_end,
                        loaded=sel,
                        start_weight=sel_w,
                        end_weight=1.0,
                    )
                else:
                    self._dynamic_xfade = None
                self._source_mode = "suggestion"
                self._skip_entry_xfade = True
                self._cursor_frame = audible_f
                self._playing = True
                self._auto_stopped = False
                self._flush_epoch += 1

            return self._source_mode

    def flip_source(self, queued_seconds: float = 0.0) -> str:
        """Toggles between `'suggestion'` and `'original'` (`Tab` key)."""
        with self._lock:
            target_mode = "original" if self._source_mode == "suggestion" else "suggestion"
            return self.set_source_mode(target_mode, queued_seconds=queued_seconds)

    def select_suggestion(
        self, index: int, queued_seconds: float = 0.0
    ) -> Optional[SuggestionItem]:
        """Selects suggestion `index` (clamped) without seeking or pausing playback.

        If playback was mid-splice inside the previously selected suggestion, smoothly crossfades
        (~20 ms) back to baseline `render/song.wav`.
        """
        with self._lock:
            if not self._loaded:
                self._selected_index = -1
                return None

            new_idx = max(0, min(len(self._loaded) - 1, int(index)))
            if new_idx == self._selected_index:
                return self._loaded[new_idx].item

            prev_sel = self._selected_loaded_unlocked()
            prev_mode = self._source_mode
            audibly_playing = self._is_audibly_playing_unlocked(queued_seconds)
            audible_f = self._audible_frame_unlocked(queued_seconds)
            active_sug, cur_w = self._eval_active_blend_at_frame_unlocked(audible_f)
            was_mid_splice = bool(audibly_playing and active_sug is not None and cur_w > 1e-4)
            prev_in_lookahead = bool(
                audibly_playing
                and prev_mode == "suggestion"
                and prev_sel is not None
                and audible_f < prev_sel.item.start_frame < self._cursor_frame
            )

            self._selected_index = new_idx
            new_sel = self._loaded[new_idx]

            if was_mid_splice and active_sug is not None:
                self._source_mode = "original"
                if audible_f >= self.baseline_frames:
                    self._cursor_frame = self.baseline_frames
                    self._playing = False
                    self._auto_stopped = False
                    self._dynamic_xfade = None
                else:
                    xf_end = min(
                        audible_f + self._xfade_frames,
                        active_sug.item.clip_end_frame,
                        self.baseline_frames,
                    )
                    if xf_end > audible_f:
                        self._dynamic_xfade = _DynamicCrossfade(
                            start_frame=audible_f,
                            end_frame=xf_end,
                            loaded=active_sug,
                            start_weight=cur_w,
                            end_weight=0.0,
                        )
                    else:
                        self._dynamic_xfade = None
                    self._cursor_frame = audible_f
                    self._playing = True
                    self._auto_stopped = False
                self._skip_entry_xfade = (self._cursor_frame >= new_sel.item.start_frame)
                self._flush_epoch += 1
            else:
                if not audibly_playing and self._cursor_frame > self.baseline_frames:
                    self._cursor_frame = self.baseline_frames
                    self._source_mode = "original"
                    self._auto_stopped = False
                    self._skip_entry_xfade = (self._cursor_frame >= new_sel.item.start_frame)
                    self._flush_epoch += 1
                elif audibly_playing and prev_mode == "suggestion":
                    self._skip_entry_xfade = (audible_f >= new_sel.item.start_frame)
                    new_splice_hi = self._splice_bounds_unlocked(new_sel.item)[6]
                    if new_sel.item.start_frame <= audible_f < new_splice_hi:
                        # Keep baseline playing seamlessly rather than cutting mid-window on browse
                        self._source_mode = "original"
                        if prev_in_lookahead:
                            self._cursor_frame = audible_f
                            self._playing = True
                            self._auto_stopped = False
                            self._flush_epoch += 1
                    else:
                        new_in_lookahead = (
                            audible_f < new_sel.item.start_frame < self._cursor_frame
                        )
                        if prev_in_lookahead or new_in_lookahead:
                            self._cursor_frame = audible_f
                            self._playing = True
                            self._auto_stopped = False
                            self._flush_epoch += 1
                else:
                    self._skip_entry_xfade = (self._cursor_frame >= new_sel.item.start_frame)

            return new_sel.item

    def select_suggestion_by_id(
        self, suggestion_id: str, queued_seconds: float = 0.0
    ) -> SuggestionItem:
        """Selects a suggestion by `id`, raising `ValueError` listing valid IDs if not found."""
        with self._lock:
            for idx, entry in enumerate(self._loaded):
                if entry.item.id == suggestion_id:
                    res = self.select_suggestion(idx, queued_seconds=queued_seconds)
                    assert res is not None
                    return res
            valid = ", ".join(repr(e.item.id) for e in self._loaded) or "(none)"
            raise ValueError(
                f"unknown suggestion id {suggestion_id!r}; available: {valid}"
            )

    def select_delta(
        self, delta: int, queued_seconds: float = 0.0
    ) -> Optional[SuggestionItem]:
        """Selects next/previous suggestion (`+1` / `-1` for `j` / `k`) without seeking or pausing."""
        with self._lock:
            if not self._loaded:
                return None
            return self.select_suggestion(
                self._selected_index + int(delta),
                queued_seconds=queued_seconds,
            )

    def audition_selected(self, preroll_seconds: float = DEFAULT_PREROLL_SECONDS) -> float:
        """Seeks to `max(0.0, selected.start_s - preroll_seconds)`, arms `'suggestion'`, and plays (`Enter`)."""
        pre_s = validate_nonneg_seconds(preroll_seconds, "preroll_seconds")
        with self._lock:
            sel = self._selected_loaded_unlocked()
            self._source_mode = "suggestion"
            self._dynamic_xfade = None
            self._auto_stopped = False
            self._scrubbing = False
            if sel is None:
                self._cursor_frame = 0
                self._skip_entry_xfade = False
            else:
                target_s = max(0.0, sel.item.start_s - pre_s)
                max_f = self._max_seek_frame_unlocked("suggestion", sel.item)
                target_f = max(0, min(max_f, int(round(target_s * self.sample_rate))))
                self._cursor_frame = target_f
                self._skip_entry_xfade = (target_f >= sel.item.start_frame)
            self._playing = True
            self._flush_epoch += 1
            return self._cursor_frame / float(max(1, self.sample_rate))

    def audition_suggestion(
        self, index: int, preroll_seconds: float = DEFAULT_PREROLL_SECONDS
    ) -> float:
        """Selects suggestion `index` and immediately starts 3 s pre-roll audition (timeline pill click)."""
        pre_s = validate_nonneg_seconds(preroll_seconds, "preroll_seconds")
        with self._lock:
            if self._loaded:
                self._selected_index = max(0, min(len(self._loaded) - 1, int(index)))
            return self.audition_selected(preroll_seconds=pre_s)

    def jump_to_change(self) -> float:
        """Seeks directly to `selected.start_s`, arms `'suggestion'`, and starts playing (`c` key)."""
        with self._lock:
            sel = self._selected_loaded_unlocked()
            self._source_mode = "suggestion"
            self._dynamic_xfade = None
            self._auto_stopped = False
            self._scrubbing = False
            if sel is None:
                self._cursor_frame = 0
                self._skip_entry_xfade = False
            else:
                max_f = self._max_seek_frame_unlocked("suggestion", sel.item)
                target_f = max(0, min(max_f, sel.item.start_frame))
                self._cursor_frame = target_f
                self._skip_entry_xfade = True
            self._playing = True
            self._flush_epoch += 1
            return self._cursor_frame / float(max(1, self.sample_rate))

    # ------------------------------------------------------------------
    # Standard Transport & Scrubber Controls
    # ------------------------------------------------------------------

    def set_playing(self, state: bool, queued_seconds: float = 0.0) -> bool:
        """Starts or pauses playback, compensating `queued_seconds` on pause."""
        want = bool(state)
        with self._lock:
            audibly_playing = self._is_audibly_playing_unlocked(queued_seconds)
            sel = self._selected_loaded_unlocked()
            if want:
                if self._playing:
                    return True
                max_f = self._max_seek_frame_unlocked(
                    self._source_mode, sel.item if sel is not None else None
                )
                if not audibly_playing and self._cursor_frame >= max(
                    1, max_f - int(round(0.01 * self.sample_rate))
                ):
                    self._cursor_frame = 0
                elif audibly_playing:
                    self._cursor_frame = self._audible_frame_unlocked(queued_seconds)
                self._skip_entry_xfade = bool(
                    sel is not None and self._cursor_frame >= sel.item.start_frame
                )
                self._dynamic_xfade = None
                self._auto_stopped = False
                self._playing = True
                self._flush_epoch += 1
            else:
                if not self._playing and not audibly_playing:
                    return False
                audible_f = self._audible_frame_unlocked(queued_seconds)
                self._cursor_frame = audible_f
                self._skip_entry_xfade = bool(
                    sel is not None and self._cursor_frame >= sel.item.start_frame
                )
                self._dynamic_xfade = None
                self._auto_stopped = False
                self._playing = False
                self._flush_epoch += 1
            return self._playing

    def toggle_play_pause(self, queued_seconds: float = 0.0) -> bool:
        """Toggles play/pause (`Space` key)."""
        with self._lock:
            return self.set_playing(
                not self._is_audibly_playing_unlocked(queued_seconds),
                queued_seconds=queued_seconds,
            )

    def toggle_play(self, queued_seconds: float = 0.0) -> bool:
        """Alias for `toggle_play_pause`."""
        return self.toggle_play_pause(queued_seconds=queued_seconds)

    def seek(self, seconds: float) -> float:
        """Seeks to `seconds` (clamped to `[0, total_seconds]`) and bumps `flush_epoch`."""
        s = float(seconds)
        with self._lock:
            if not math.isfinite(s):
                return self._cursor_frame / float(max(1, self.sample_rate))
            sel = self._selected_loaded_unlocked()
            max_f = self._max_seek_frame_unlocked(
                self._source_mode, sel.item if sel is not None else None
            )
            clamped_f = max(0, min(max_f, int(round(s * self.sample_rate))))
            self._cursor_frame = clamped_f
            self._dynamic_xfade = None
            self._auto_stopped = False
            self._skip_entry_xfade = bool(
                sel is not None and clamped_f >= sel.item.start_frame
            )
            self._flush_epoch += 1
            return clamped_f / float(max(1, self.sample_rate))

    def seek_delta(
        self,
        delta_seconds: float = JUMP_SECONDS,
        queued_seconds: float = 0.0,
    ) -> float:
        """Seeks relative to the audible playhead by `delta_seconds` (`←` / `→`)."""
        d = float(delta_seconds)
        with self._lock:
            if not math.isfinite(d):
                return self._cursor_frame / float(max(1, self.sample_rate))
            base_s = self._audible_frame_unlocked(queued_seconds) / float(max(1, self.sample_rate))
            return self.seek(base_s + d)

    def jump(self, delta_seconds: float = JUMP_SECONDS, queued_seconds: float = 0.0) -> float:
        """Alias for `seek_delta`."""
        return self.seek_delta(delta_seconds=delta_seconds, queued_seconds=queued_seconds)

    def begin_scrub(self, seconds: float, queued_seconds: float = 0.0) -> float:
        with self._lock:
            if not self._scrubbing:
                audibly_p = self._is_audibly_playing_unlocked(queued_seconds)
                self._was_playing_before_scrub = audibly_p
                if self._playing or audibly_p:
                    self.set_playing(False, queued_seconds=queued_seconds)
                self._scrubbing = True
            return self.seek(seconds)

    def update_scrub(self, seconds: float) -> float:
        return self.seek(seconds)

    def end_scrub(self) -> bool:
        with self._lock:
            was = self._was_playing_before_scrub
            self._scrubbing = False
            if was:
                self.set_playing(True)
            return self._playing

    # ------------------------------------------------------------------
    # Sample-Accurate Audio Feeder (`read_audio_frames`)
    # ------------------------------------------------------------------

    def _read_baseline_f32_padded(self, song_start_frame: int, count: int) -> np.ndarray:
        out = np.zeros((count, 2), dtype=np.float32)
        if count <= 0 or song_start_frame >= self.baseline_frames:
            return out
        s0 = max(0, int(song_start_frame))
        avail = min(count - (s0 - song_start_frame), self.baseline_frames - s0)
        if avail <= 0:
            return out
        got = self.baseline_reader.read_stereo_f32(s0, avail)
        if len(got) > 0:
            dst_lo = s0 - song_start_frame
            out[dst_lo : dst_lo + len(got)] = got
        return out

    def _read_suggestion_window_f32(
        self,
        loaded: _LoadedSuggestion,
        song_start_frame: int,
        count: int,
    ) -> np.ndarray:
        """Reads phase-aligned `clip.wav` stereo float32 for `[song_start_frame, song_start_frame + count)`.

        Applies the ~30 ms end-of-window raised-cosine fade-out when `timing_matches == False`.
        """
        out = np.zeros((count, 2), dtype=np.float32)
        if count <= 0:
            return out
        item = loaded.item
        rel_lo = int(song_start_frame) - item.clip_start_frame
        rel_hi = rel_lo + int(count)
        avail_lo = max(0, rel_lo)
        avail_hi = min(loaded.clip_reader.n_frames, rel_hi)
        if avail_hi > avail_lo:
            got = loaded.clip_reader.read_stereo_f32(avail_lo, avail_hi - avail_lo)
            if len(got) > 0:
                dst_lo = avail_lo - rel_lo
                out[dst_lo : dst_lo + len(got)] = got

        if not item.timing_matches:
            win_end_f = item.effective_end_frame
            n_fade = min(self._fadeout_frames, max(1, win_end_f - item.start_frame))
            fade_lo = win_end_f - n_fade
            s_hi = song_start_frame + count
            if s_hi > fade_lo:
                idx = np.arange(song_start_frame, s_hi, dtype=np.int64)
                past_mask = idx >= win_end_f
                if np.any(past_mask):
                    out[past_mask] = 0.0
                fade_mask = (idx >= fade_lo) & (idx < win_end_f)
                if np.any(fade_mask):
                    k_f = (idx[fade_mask] - fade_lo).astype(np.float64)
                    gain = (0.5 * (1.0 + np.cos(np.pi * (k_f + 1.0) / float(n_fade)))).astype(
                        np.float32
                    )
                    out[fade_mask] *= gain[:, None]

        return out

    def _mix_steady_state_unlocked(
        self,
        song_start_frame: int,
        orig_sub: np.ndarray,
    ) -> np.ndarray:
        m = len(orig_sub)
        if m <= 0:
            return orig_sub
        sel = self._selected_loaded_unlocked()
        if self._source_mode != "suggestion" or sel is None:
            return orig_sub

        start_f, entry_lo, entry_hi, _win_end_f, exit_lo, exit_hi, splice_hi = (
            self._splice_bounds_unlocked(sel.item)
        )
        s0 = song_start_frame
        s1 = s0 + m
        if s1 <= start_f or s0 >= splice_hi:
            return orig_sub

        ov_lo = max(s0, start_f)
        ov_hi = min(s1, splice_hi)
        if ov_hi <= ov_lo:
            return orig_sub

        n_ov = ov_hi - ov_lo
        idx = np.arange(ov_lo, ov_hi, dtype=np.int64)
        w = np.ones(n_ov, dtype=np.float32)

        if entry_hi > entry_lo:
            mask_in = (idx >= entry_lo) & (idx < entry_hi)
            if np.any(mask_in):
                n_in = entry_hi - entry_lo
                k_in = (idx[mask_in] - entry_lo).astype(np.float64)
                w[mask_in] = (
                    0.5 * (1.0 - np.cos(np.pi * (k_in + 1.0) / float(n_in + 1)))
                ).astype(np.float32)

        if sel.item.timing_matches and exit_hi > exit_lo:
            mask_out = (idx >= exit_lo) & (idx < exit_hi)
            if np.any(mask_out):
                n_out = exit_hi - exit_lo
                k_out = (idx[mask_out] - exit_lo).astype(np.float64)
                w[mask_out] = (
                    0.5 * (1.0 + np.cos(np.pi * (k_out + 1.0) / float(n_out + 1)))
                ).astype(np.float32)

        sug_ov = self._read_suggestion_window_f32(sel, ov_lo, n_ov)
        out = orig_sub.copy()
        rel_lo = ov_lo - s0
        rel_hi = ov_hi - s0
        w_col = w[:, None]
        out[rel_lo:rel_hi] = (1.0 - w_col) * orig_sub[rel_lo:rel_hi] + w_col * sug_ov
        return out

    def read_audio_frames(self, n_frames: int) -> np.ndarray:
        """Streams up to `n_frames` of `(got, 2)` float32 stereo audio and advances `cursor_frame`."""
        n_req = int(n_frames)
        if n_req <= 0:
            return np.zeros((0, 2), dtype=np.float32)

        with self._lock:
            if not self._playing:
                return np.zeros((0, 2), dtype=np.float32)

            sel = self._selected_loaded_unlocked()
            f0 = self._cursor_frame

            if (
                self._source_mode == "suggestion"
                and sel is not None
                and not sel.item.timing_matches
                and f0 < sel.item.effective_end_frame
            ):
                stop_frame = sel.item.effective_end_frame
            else:
                stop_frame = self.baseline_frames

            if f0 >= stop_frame:
                self._playing = False
                self._auto_stopped = True
                self._dynamic_xfade = None
                return np.zeros((0, 2), dtype=np.float32)

            count = min(n_req, stop_frame - f0)
            f1 = f0 + count
            orig_buf = self._read_baseline_f32_padded(f0, count)

            xf = self._dynamic_xfade
            if xf is not None and f0 >= xf.end_frame:
                if f0 - xf.end_frame >= self.sample_rate * 5:
                    self._dynamic_xfade = None
                xf = None

            if xf is None:
                out = self._mix_steady_state_unlocked(f0, orig_buf)
            else:
                split = max(0, min(f1, xf.end_frame) - f0)
                out = np.empty((count, 2), dtype=np.float32)
                if split > 0:
                    xf_len = max(1, xf.end_frame - xf.start_frame)
                    k = np.arange(
                        f0 - xf.start_frame,
                        f0 + split - xf.start_frame,
                        dtype=np.float64,
                    )
                    ramp = 0.5 * (1.0 - np.cos(np.pi * (k + 1.0) / float(xf_len + 1)))
                    w = (xf.start_weight + (xf.end_weight - xf.start_weight) * ramp).astype(
                        np.float32
                    )
                    sug_part = self._read_suggestion_window_f32(xf.loaded, f0, split)
                    w_col = w[:, None]
                    out[:split] = (1.0 - w_col) * orig_buf[:split] + w_col * sug_part
                if split < count:
                    out[split:] = self._mix_steady_state_unlocked(
                        f0 + split, orig_buf[split:]
                    )

            self._cursor_frame = f1
            if f1 >= stop_frame:
                self._playing = False
                self._auto_stopped = True

            return np.ascontiguousarray(out, dtype=np.float32)

    # ------------------------------------------------------------------
    # Single-Key Atomic Decisions (`y` / `x` / `u`)
    # ------------------------------------------------------------------

    def set_decision(self, status: str) -> SuggestionItem:
        """Atomically records `status` (`'accepted'`, `'rejected'`, or `'pending'`) for the selected suggestion."""
        clean_status = str(status).strip().lower()
        if clean_status not in VALID_DECISION_STATUSES:
            raise ValueError(
                f"invalid decision status {status!r}; "
                f"valid choices: {', '.join(repr(s) for s in VALID_DECISION_STATUSES)}"
            )

        with self._lock:
            sel = self._selected_loaded_unlocked()
            if sel is None:
                raise ValueError("no suggestion selected")

            if os.path.isfile(self.target.script_path):
                self.baseline_sha = compute_file_sha256(self.target.script_path)

            saved = save_decision(
                suggestions_dir=self.target.suggestions_dir,
                suggestion_id=sel.item.id,
                status=clean_status,
                baseline_sha=self.baseline_sha or None,
                title=sel.item.title,
            )

            rec_sha = sel.item.baseline_sha
            dec_sha = saved.get("baseline_sha")
            is_stale = bool(
                self.baseline_sha
                and (
                    (rec_sha and rec_sha != self.baseline_sha)
                    or (dec_sha and dec_sha != self.baseline_sha)
                )
            )

            updated_item = SuggestionItem(
                **{
                    **sel.item.__dict__,
                    "status": clean_status,
                    "decided_at": saved.get("decided_at"),
                    "stale": is_stale,
                }
            )
            sel.item = updated_item
            return updated_item

    # ------------------------------------------------------------------
    # Lazy Trace Caching & Snapshot API for Priority 1.3 GUI
    # ------------------------------------------------------------------

    def get_orig_trace(self) -> MovementTrace:
        """Returns the cached baseline `MovementTrace` for `target.script_path`."""
        cur_sha = self.baseline_sha
        with self._trace_lock:
            if self._orig_trace is not None and self._orig_trace_sha == cur_sha:
                return self._orig_trace
            if os.path.isfile(self.target.script_path):
                tr = trace_movement_script(
                    self.target.script_path,
                    fallback_duration=self.baseline_duration_seconds,
                )
            else:
                tr = MovementTrace(
                    script_path=None,
                    source_lines=(),
                    statement_spans={},
                    const_names=(),
                    func_names=(),
                    timeline_seconds=self.baseline_duration_seconds,
                    meter_map=TimelineMeterMap.default(self.baseline_duration_seconds),
                    sections=(),
                    stems=(),
                    duration_seconds=self.baseline_duration_seconds,
                )
            self._orig_trace = tr
            self._orig_trace_sha = cur_sha
            return tr

    def get_suggestion_trace(self, suggestion_id: Optional[str] = None) -> Optional[MovementTrace]:
        """Returns the cached `MovementTrace` for `suggestion_id` (or the selected suggestion)."""
        with self._lock:
            if suggestion_id is None:
                target_loaded = self._selected_loaded_unlocked()
            else:
                target_loaded = next(
                    (e for e in self._loaded if e.item.id == suggestion_id),
                    None,
                )
            if target_loaded is None:
                return None
            sid = target_loaded.item.id
            s_path = target_loaded.item.script_path
            s_mtime = target_loaded.script_mtime
            s_dur = target_loaded.item.sug_duration_s

        with self._trace_lock:
            cached = self._sug_traces.get(sid)
            if cached is not None and cached[0] == s_mtime:
                return cached[1]
            tr = _trace_suggestion_script(
                sug_script_path=s_path,
                script_dir=self.target.script_dir,
                sug_id=sid,
                fallback_duration=s_dur,
            )
            self._sug_traces[sid] = (s_mtime, tr)
            return tr

    def snapshot(self, queued_seconds: float = 0.0) -> SuggestSnapshot:
        """Returns an atomic `SuggestSnapshot` for rendering one Priority 1.3 UI frame."""
        q_sec = float(queued_seconds) if math.isfinite(float(queued_seconds)) else 0.0
        with self._lock:
            audible_f = self._audible_frame_unlocked(q_sec)
            sr_f = float(max(1, self.sample_rate))
            pos_sec = audible_f / sr_f
            sel_loaded = self._selected_loaded_unlocked()
            sel_item = sel_loaded.item if sel_loaded is not None else None
            all_items = tuple(e.item for e in self._loaded)
            sel_idx = self._selected_index
            src_mode = self._source_mode
            scrubbing = self._scrubbing
            flush_ep = self._flush_epoch
            playing_ui = self._is_audibly_playing_unlocked(q_sec)
            max_f = self._max_seek_frame_unlocked(src_mode, sel_item)
            total_sec = max_f / sr_f
            base_sec = self.baseline_duration_seconds

            if sel_item is None:
                in_win = False
            elif not sel_item.timing_matches and src_mode == "suggestion" and (
                self._auto_stopped or audible_f > self.baseline_frames
            ):
                in_win = sel_item.start_frame <= audible_f <= sel_item.effective_end_frame
            else:
                in_win = sel_item.start_frame <= audible_f < sel_item.effective_end_frame

            sug_audible = bool(src_mode == "suggestion" and in_win and sel_item is not None)

        orig_tr = self.get_orig_trace()
        sug_tr = self.get_suggestion_trace(sel_item.id) if sel_item is not None else None
        active_tr = sug_tr if (sug_audible and sug_tr is not None) else orig_tr

        pos = active_tr.meter_map.position_at(pos_sec)
        sec = active_tr.section_at(pos_sec)

        diff_stem_names = sel_item.diff_stems if sel_item is not None else ()
        stem_by_name = {st.name: st for st in active_tr.stems}
        diff_stems = tuple(
            stem_by_name[nm] for nm in diff_stem_names if nm in stem_by_name
        )
        diff_stem_states = tuple(st.active_at(pos_sec) for st in diff_stems)

        sug_ls = _copy_line_status(sel_item.line_status) if sel_item is not None else _copy_line_status(None)
        active_ls = sug_ls if sug_audible else _copy_line_status(_EMPTY_LINE_STATUS)

        diff_txt = sel_item.diff_text if sel_item is not None else ""
        diff_lns = tuple(diff_txt.splitlines())

        rel_script = os.path.basename(self.target.script_path)
        mode_tag = (
            f"{sel_item.id} · SUGGESTION"
            if (sug_audible and sel_item is not None)
            else "ORIGINAL"
        )
        sec_str = f" [{sec.name}]" if sec is not None else ""
        agent_ref = (
            f"{rel_script} [{mode_tag}] · Bar {pos.bar} Beat {format_beat_in_bar(pos)} "
            f"(beat {pos.beat:.1f}, {format_mmss(pos_sec)}){sec_str}"
        )

        return SuggestSnapshot(
            title=self.target.title,
            script_path=self.target.script_path,
            baseline_wav=self.baseline_wav,
            position_seconds=pos_sec,
            total_seconds=total_sec,
            baseline_seconds=base_sec,
            playing=playing_ui,
            scrubbing=scrubbing,
            source_mode=src_mode,
            in_suggestion_window=in_win,
            suggestion_audible=sug_audible,
            selected_index=sel_idx,
            selected=sel_item,
            suggestions=all_items,
            position=pos,
            section=sec,
            trace=active_tr,
            orig_trace=orig_tr,
            sug_trace=sug_tr,
            diff_stem_names=diff_stem_names,
            diff_stems=diff_stems,
            diff_stem_states=diff_stem_states,
            line_status=active_ls,
            suggestion_line_status=sug_ls,
            diff_text=diff_txt,
            diff_lines=diff_lns,
            flush_epoch=flush_ep,
            sample_rate=self.sample_rate,
            channels=self.channels,
            format_label=self.format_label,
            agent_ref=agent_ref,
        )


def run_suggest_app(
    target: str = ".",
    start_seconds: float = 0.0,
    fullscreen: bool = True,
) -> int:
    """Entrypoint for `monochord suggest [target] [--start SEC] [--windowed]`."""
    start_s = validate_nonneg_seconds(start_seconds, "start_seconds")
    resolved = resolve_suggest_target(target)
    baseline_wav = resolve_baseline_wav(resolved, render_baseline=False)

    try:
        from monochord import player_gui
    except ImportError as exc:
        raise RuntimeError(f"suggestion player GUI unavailable: {exc}") from exc

    gui_runner = getattr(player_gui, "run_suggest_gui", None)
    if callable(gui_runner):
        return int(
            gui_runner(
                target=resolved,
                baseline_wav=baseline_wav,
                start_seconds=start_s,
                fullscreen=bool(fullscreen),
            )
        )
    raise RuntimeError(
        "interactive suggestion review GUI is not yet available in this build; "
        "use 'monochord suggest status' or 'monochord suggest render'"
    )
