"""Headless timeline, stem scroller, spectrogram, and transport core for `monochord play`.

Resolves standalone projects (`render/song.wav`) and stitched suites (`suite.wav`),
traces per-stem DSL line spans, bars/beats, and section markers (both `with section():`
and structural `# === SECTION ... ===` comments) using the real dry-run engine, streams
random-access WAV audio, and computes cached multi-resolution `numpy` log-spectrogram tiles.
"""

from __future__ import annotations

import ast
import atexit
import bisect
from collections import OrderedDict
from dataclasses import dataclass
import io
import math
import os
import queue
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import tokenize
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from monochord.backend.native.engine import _event_is_audible
from monochord.dsl.threads import Session, _SESSION_LOCAL, set_dry_run, set_session
from monochord.loudness import WavStreamReader, read_wav_info
from monochord.runner import DEFAULT_TIMEOUT, run_script_in_thread
from monochord.stitch import (
    _detect_tail_frames,
    _find_script_for_movement_wav,
    _movement_name,
    _read_wav_channels_and_format,
    _read_wav_timeline_seconds,
    read_wav_suite_manifest,
)

# Serialize dry-run script execution because sys.path / project_path are process-wide during import.
_TRACE_EXEC_LOCK = threading.Lock()

# Registry of temporary decoded WAV files (from MP3 inputs) cleaned up on close() and atexit.
_TEMP_AUDIO_FILES: set = set()
_TEMP_AUDIO_LOCK = threading.Lock()


def _unlink_temp_audio(path: Optional[str]) -> None:
    if not path:
        return
    with _TEMP_AUDIO_LOCK:
        _TEMP_AUDIO_FILES.discard(path)
    try:
        if os.path.exists(path):
            os.unlink(path)
    except OSError:
        pass


def _cleanup_temp_audio_files() -> None:
    with _TEMP_AUDIO_LOCK:
        paths = list(_TEMP_AUDIO_FILES)
        _TEMP_AUDIO_FILES.clear()
    for p in paths:
        try:
            if os.path.exists(p):
                os.unlink(p)
        except OSError:
            pass


atexit.register(_cleanup_temp_audio_files)

_AUDIO_EXTS = (".wav", ".mp3")

_EXCLUDED_SUITE_SCRIPTS = {
    "palette.py",
    "setup.py",
    "master_spec.py",
    "conftest.py",
    "test_harness.py",
}


def _natural_sort_key(text: str) -> List[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def format_mmss(seconds: float, tenths: bool = True) -> str:
    """Formats non-negative seconds as `MM:SS.d` (or `MM:SS` when `tenths=False`)."""
    s = max(0.0, float(seconds)) if math.isfinite(seconds) else 0.0
    if tenths:
        whole_tenths = int(round(s * 10.0))
        mins, rem_tenths = divmod(whole_tenths, 600)
        secs = rem_tenths / 10.0
        return f"{mins:02d}:{secs:04.1f}"
    whole = int(round(s))
    mins, secs_i = divmod(whole, 60)
    return f"{mins:02d}:{secs_i:02d}"


def format_beat_in_bar(pos: "TimelinePosition") -> str:
    """Formats `pos.beat_in_bar` to 1 decimal place without rounding `4.99` up to `5.0` in `4/4`."""
    clamped = min(
        float(pos.pulses_in_bar) + 0.9,
        math.floor(max(1.0, float(pos.beat_in_bar)) * 10.0 + 1e-7) / 10.0,
    )
    return f"{clamped:.1f}"


def validate_nonneg_seconds(val: Any, name: str = "start_seconds") -> float:
    """Validates that `val` is a finite non-negative real number (rejecting bool, NaN, Inf, < 0)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a finite non-negative number, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {val!r}")
    return fval


# ---------------------------------------------------------------------------
# 1. Target & Suite Resolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AudioSlot:
    """One selectable audio file in `monochord play` (`1`-indexed slot)."""

    slot_index: int
    path: str
    filename: str
    stem: str
    ext: str
    is_primary: bool
    mtime: float = 0.0


@dataclass(frozen=True)
class MovementSpec:
    """Metadata for one movement in a standalone project or multi-movement suite."""

    index: int
    name: str
    wav_path: str
    script_path: Optional[str]
    suite_start: float = 0.0
    timeline_seconds: float = 0.0
    duration_seconds: float = 0.0
    overlap_seconds: float = 0.0
    gap_seconds: float = 0.0


@dataclass(frozen=True)
class PlayTarget:
    """Resolved audio file and movement list for `monochord play`."""

    mode: str  # "project", "suite", or "wav"
    title: str
    wav_path: str
    root_dir: str
    movements: Tuple[MovementSpec, ...]
    pretraced: Dict[int, "MovementTrace"] = None  # type: ignore[assignment]
    audio_slots: Tuple[AudioSlot, ...] = ()


def _extract_run_track_output_wav(script_path: str) -> Optional[str]:
    """Parses `script_path` AST to extract a literal output WAV path passed to `run_track(...)`."""
    try:
        with open(script_path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=script_path)
    except (OSError, SyntaxError):
        return None

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        fn_name = (
            func.id
            if isinstance(func, ast.Name)
            else (func.attr if isinstance(func, ast.Attribute) else None)
        )
        if fn_name != "run_track":
            continue
        if node.args:
            arg0 = node.args[0]
            if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str) and arg0.value.strip():
                return arg0.value.strip()
        for kw in node.keywords:
            if kw.arg == "output_wav" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                if kw.value.value.strip():
                    return kw.value.value.strip()
    return None


def _resolve_script_rendered_wav(script_path: str) -> Optional[str]:
    """Finds the existing rendered WAV (or MP3 fallback) for `script_path`."""
    abs_script = os.path.abspath(script_path)
    script_dir = os.path.dirname(abs_script)
    stem = os.path.splitext(os.path.basename(abs_script))[0]

    base_candidates: List[str] = []
    declared = _extract_run_track_output_wav(abs_script)
    if declared:
        cand = declared if os.path.isabs(declared) else os.path.join(script_dir, declared)
        base_candidates.append(os.path.abspath(cand))
    base_candidates.append(os.path.join(script_dir, "render", "song.wav"))
    base_candidates.append(os.path.join(script_dir, "render", f"{stem}.wav"))
    base_candidates.append(os.path.join(script_dir, f"{stem}.wav"))

    candidates: List[str] = []
    for c in base_candidates:
        candidates.append(c)
        c_stem, c_ext = os.path.splitext(c)
        if c_ext.lower() == ".wav":
            candidates.append(c_stem + ".mp3")

    seen = set()
    for c in candidates:
        if c not in seen:
            seen.add(c)
            if os.path.isfile(c):
                return c
    return None


def _is_valid_wav_header(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            hdr = f.read(12)
        return len(hdr) == 12 and hdr[:4] in (b"RIFF", b"RIFX") and hdr[8:12] == b"WAVE"
    except OSError:
        return False


def _discover_render_audio_slots(
    primary_path: str,
    root_dir: str,
    script_path: Optional[str],
    mode: str,
) -> Tuple[AudioSlot, ...]:
    """Discovers top-level `.wav`/`.mp3` files in `render/` for single-project/movement A/B switching.

    Disabled in `suite` mode. Ignores `render/stems/` subfolders, corrupt/empty files,
    and sibling movement outputs in flat multi-script folders.
    Ordering: `1) <primary>.wav`, `2) <primary>.mp3` (or `1) <primary>.mp3` if `.wav` is absent),
    followed by remaining backup stems ordered newest-first by `max(mtime)` across each stem's
    `.wav`/`.mp3` pair with `.wav` always preceding `.mp3`.
    """
    abs_primary = os.path.abspath(primary_path)
    primary_fn = os.path.basename(abs_primary)
    primary_stem, primary_ext_raw = os.path.splitext(primary_fn)
    primary_ext = primary_ext_raw.lower()
    try:
        primary_mtime = os.stat(abs_primary).st_mtime
    except OSError:
        primary_mtime = 0.0

    primary_only = (
        AudioSlot(
            slot_index=1,
            path=abs_primary,
            filename=primary_fn,
            stem=primary_stem,
            ext=primary_ext,
            is_primary=True,
            mtime=primary_mtime,
        ),
    )

    if mode == "suite":
        return primary_only

    render_dir = os.path.dirname(abs_primary)
    if os.path.basename(render_dir).lower() != "render":
        return primary_only

    # Identify sibling movement outputs in flat multi-script folders (e.g. 1-opening.py, 2-scherzo.py)
    sibling_stems: set = set()
    abs_script = os.path.abspath(script_path) if script_path else None
    search_root = os.path.dirname(render_dir)
    try:
        root_entries = os.listdir(search_root)
    except OSError:
        root_entries = []
    for entry in root_entries:
        if not entry.endswith(".py") or entry.startswith((".", "_")) or entry in _EXCLUDED_SUITE_SCRIPTS:
            continue
        full_py = os.path.join(search_root, entry)
        if not os.path.isfile(full_py):
            continue
        if abs_script is not None and os.path.abspath(full_py) == abs_script:
            continue
        sib_stem = os.path.splitext(entry)[0]
        if sib_stem != primary_stem:
            sibling_stems.add(sib_stem)
        decl = _extract_run_track_output_wav(full_py)
        if decl:
            decl_abs = decl if os.path.isabs(decl) else os.path.abspath(os.path.join(search_root, decl))
            if os.path.dirname(decl_abs) == render_dir:
                d_stem = os.path.splitext(os.path.basename(decl_abs))[0]
                if d_stem != primary_stem:
                    sibling_stems.add(d_stem)

    groups: Dict[str, Dict[str, Tuple[str, str, float]]] = {}
    try:
        dir_entries = os.listdir(render_dir)
    except OSError:
        return primary_only

    for entry in dir_entries:
        if entry.startswith("."):
            continue
        full = os.path.join(render_dir, entry)
        if not os.path.isfile(full):
            continue
        stem, ext_raw = os.path.splitext(entry)
        ext = ext_raw.lower()
        if ext not in _AUDIO_EXTS:
            continue

        abs_full = os.path.abspath(full)
        is_exact_primary = abs_full == abs_primary
        if not is_exact_primary:
            try:
                st = os.stat(abs_full)
            except OSError:
                continue
            if st.st_size <= 0:
                continue
            if ext == ".wav" and not _is_valid_wav_header(abs_full):
                continue
            if sibling_stems and stem != primary_stem:
                if stem in sibling_stems or any(
                    stem.startswith(sib + sep) for sib in sibling_stems for sep in ("_", "-", ".")
                ):
                    continue
            mtime = st.st_mtime
        else:
            mtime = primary_mtime

        groups.setdefault(stem, {})[ext] = (abs_full, entry, mtime)

    # Ensure primary is always present
    groups.setdefault(primary_stem, {})[primary_ext] = (abs_primary, primary_fn, primary_mtime)

    ordered: List[Tuple[str, str, str, str, float]] = []  # (path, filename, stem, ext, mtime)

    # 1. Primary stem first (slot 1 must always be abs_primary)
    p_grp = groups.pop(primary_stem)
    ext_order = (".wav", ".mp3") if primary_ext == ".wav" else (".mp3", ".wav")
    for ex in ext_order:
        if ex in p_grp:
            p_path, p_fn, p_mt = p_grp[ex]
            ordered.append((p_path, p_fn, primary_stem, ex, p_mt))

    # 2. Remaining backup stems newest-first by max(mtime) across pair, .wav before .mp3
    def _pair_sort_key(item: Tuple[str, Dict[str, Tuple[str, str, float]]]) -> Tuple[float, str, str]:
        st_name, ext_map = item
        max_mt = max(v[2] for v in ext_map.values())
        return (-max_mt, st_name.lower(), st_name)

    for st_name, ext_map in sorted(groups.items(), key=_pair_sort_key):
        for ex in (".wav", ".mp3"):
            if ex in ext_map:
                b_path, b_fn, b_mt = ext_map[ex]
                ordered.append((b_path, b_fn, st_name, ex, b_mt))

    return tuple(
        AudioSlot(
            slot_index=idx,
            path=p_path,
            filename=p_fn,
            stem=st_nm,
            ext=ex,
            is_primary=(idx == 1),
            mtime=mt,
        )
        for idx, (p_path, p_fn, st_nm, ex, mt) in enumerate(ordered, start=1)
    )


def _read_player_timeline_seconds(path: str) -> Optional[float]:
    """Reads `timeline_seconds` from WAV RIFF INFO chunk (`*:timeline_seconds=`) or sidecar JSON."""
    val = _read_wav_timeline_seconds(path)
    if val is not None:
        return val
    try:
        with open(path, "rb") as f:
            hdr = f.read(12)
            if len(hdr) == 12 and hdr[:4] == b"RIFF" and hdr[8:12] == b"WAVE":
                while True:
                    chdr = f.read(8)
                    if len(chdr) < 8:
                        break
                    cid, csize = struct.unpack("<4sI", chdr)
                    if cid == b"LIST" and 4 <= csize <= 65536:
                        payload = f.read(csize)
                        if csize & 1:
                            f.seek(1, os.SEEK_CUR)
                        marker = b":timeline_seconds="
                        idx = payload.find(marker)
                        if idx >= 0:
                            tail = payload[idx + len(marker) : idx + len(marker) + 32]
                            raw_s = tail.split(b"\x00", 1)[0].split()[0].rstrip(b";").decode("ascii", errors="ignore")
                            parsed = float(raw_s)
                            if math.isfinite(parsed) and parsed > 0.0:
                                return parsed
                    else:
                        f.seek(csize + (csize & 1), os.SEEK_CUR)
    except (OSError, ValueError):
        pass
    return None


def _discover_suite_movements_from_dir(
    suite_dir: str, suite_wav_dur: float
) -> Tuple[List[MovementSpec], Dict[int, "MovementTrace"]]:
    """Auto-discovers suite movements when `suite.wav` predates `mcpl` manifest chunks."""
    abs_dir = os.path.abspath(suite_dir)
    raw_pairs: List[Tuple[str, str, Optional[str]]] = []  # (name, wav_path, script_path)
    pretraced: Dict[int, MovementTrace] = {}

    # Pattern A: Subfolders `<mvt_dir>/song.py` + `<mvt_dir>/render/*.wav`
    try:
        entries = sorted(os.listdir(abs_dir), key=_natural_sort_key)
    except OSError:
        entries = []

    for entry in entries:
        if entry.startswith((".", "_")) or entry in ("render", "stems", "samples", "audio", "midi", "video", "lib", "faust"):
            continue
        sub = os.path.join(abs_dir, entry)
        if not os.path.isdir(sub):
            continue
        song_py = os.path.join(sub, "song.py")
        if os.path.isfile(song_py):
            w = _resolve_script_rendered_wav(song_py)
            if w is not None:
                raw_pairs.append((entry, w, song_py))
                continue
        sub_render = os.path.join(sub, "render", "song.wav")
        if os.path.isfile(sub_render):
            raw_pairs.append((entry, sub_render, _find_script_for_movement_wav(sub_render)))

    # Pattern B: Flat numbered/multiple scripts `<suite_dir>/<stem>.py` + `<suite_dir>/render/<stem>.wav`
    if not raw_pairs:
        for entry in entries:
            if not entry.endswith(".py") or entry.startswith((".", "_")) or entry in _EXCLUDED_SUITE_SCRIPTS:
                continue
            py_path = os.path.join(abs_dir, entry)
            if not os.path.isfile(py_path):
                continue
            stem = os.path.splitext(entry)[0]
            w_cand = os.path.join(abs_dir, "render", f"{stem}.wav")
            if not os.path.isfile(w_cand):
                decl = _extract_run_track_output_wav(py_path)
                if decl:
                    d_abs = decl if os.path.isabs(decl) else os.path.abspath(os.path.join(abs_dir, decl))
                    if os.path.isfile(d_abs) and os.path.abspath(d_abs) != os.path.join(abs_dir, "suite.wav"):
                        w_cand = d_abs
            if os.path.isfile(w_cand):
                raw_pairs.append((stem, w_cand, py_path))

    if not raw_pairs:
        return [], pretraced

    # Reconstruct movement start_seconds using stitch's timeline_seconds / tail-overlap rules
    infos: List[Tuple[str, str, Optional[str], float, Optional[float], int]] = []
    for name, w_path, s_path in raw_pairs:
        try:
            info = read_wav_info(w_path)
        except Exception:
            continue
        dur = float(info["duration"])
        sr = int(info["sample_rate"])
        tl_sec = _read_player_timeline_seconds(w_path)
        infos.append((name, w_path, s_path, dur, tl_sec, sr))

    if not infos:
        return [], pretraced

    n = len(infos)
    overlaps_sec: List[float] = []
    for i in range(n):
        if i == n - 1:
            overlaps_sec.append(0.0)
            continue
        _, w_path, _, cur_dur, tl_sec, sr = infos[i]
        next_dur = infos[i + 1][3]
        max_ov = max(0.0, min(cur_dur, next_dur) - (1.0 / max(1, sr)))
        if tl_sec is not None and tl_sec > 0.0:
            ov = min(max(0.0, cur_dur - tl_sec), max_ov)
        else:
            try:
                ch_l, ch_r, _, sr_r, _, _ = _read_wav_channels_and_format(w_path)
                det_frames = _detect_tail_frames(ch_l, ch_r, sr_r)
                ov = min(det_frames / float(max(1, sr_r)), max_ov)
            except Exception:
                ov = 0.0
        overlaps_sec.append(ov)

    sum_auto = sum(infos[i][3] - overlaps_sec[i] for i in range(n - 1)) + infos[-1][3]
    sum_concat = sum(it[3] for it in infos)

    # If WAVs lack embedded timeline_seconds and neither tail-heuristic nor zero-overlap
    # matches suite_wav_dur closely, dry-run the movement scripts to recover exact timeline_seconds.
    if (
        suite_wav_dur > 0.0
        and any(it[4] is None and it[2] is not None for it in infos[:-1])
        and abs(sum_auto - suite_wav_dur) > 1.0
        and abs(sum_concat - suite_wav_dur) > 1.0
    ):
        script_ov: List[float] = []
        updated_infos: List[Tuple[str, str, Optional[str], float, Optional[float], int]] = []
        for i, (name, w_path, s_path, cur_dur, tl_sec, sr) in enumerate(infos):
            eff_tl_opt = tl_sec
            if eff_tl_opt is None and s_path and os.path.isfile(s_path):
                try:
                    tr_i = trace_movement_script(s_path, fallback_duration=cur_dur)
                    pretraced[i + 1] = tr_i
                    if tr_i.timeline_seconds > 0.0:
                        eff_tl_opt = tr_i.timeline_seconds
                except Exception:
                    pass
            updated_infos.append((name, w_path, s_path, cur_dur, eff_tl_opt, sr))
            if i == n - 1:
                script_ov.append(0.0)
            else:
                next_dur = infos[i + 1][3]
                max_ov = max(0.0, min(cur_dur, next_dur) - (1.0 / max(1, sr)))
                if eff_tl_opt is not None and eff_tl_opt > 0.0:
                    script_ov.append(min(max(0.0, cur_dur - eff_tl_opt), max_ov))
                else:
                    script_ov.append(overlaps_sec[i])
        sum_script = sum(updated_infos[i][3] - script_ov[i] for i in range(n - 1)) + updated_infos[-1][3]
        if abs(sum_script - suite_wav_dur) < min(abs(sum_auto - suite_wav_dur), abs(sum_concat - suite_wav_dur)):
            infos = updated_infos
            overlaps_sec = script_ov
            sum_auto = sum_script

    if suite_wav_dur > 0.0 and abs(sum_concat - suite_wav_dur) + 0.25 < abs(sum_auto - suite_wav_dur):
        overlaps_sec = [0.0] * n

    specs: List[MovementSpec] = []
    cur_start = 0.0
    for i, (name, w_path, s_path, dur, tl_sec, _) in enumerate(infos):
        eff_tl = float(tl_sec) if (tl_sec is not None and tl_sec > 0.0) else dur
        specs.append(
            MovementSpec(
                index=i + 1,
                name=name,
                wav_path=w_path,
                script_path=s_path,
                suite_start=round(cur_start, 4),
                timeline_seconds=round(eff_tl, 4),
                duration_seconds=round(dur, 4),
                overlap_seconds=round(overlaps_sec[i], 4),
                gap_seconds=0.0,
            )
        )
        cur_start += max(0.0, dur - overlaps_sec[i])
    return specs, pretraced


def _display_movement_name(wav_path: str, script_path: Optional[str], fallback: str) -> str:
    """Derives a clean, distinct display name for a movement in both subfolder and flat suites."""
    if wav_path:
        w_stem = os.path.splitext(os.path.basename(wav_path))[0]
        if w_stem and w_stem.lower() not in ("song", "track", "output", "suite"):
            return w_stem
    if script_path:
        s_stem = os.path.splitext(os.path.basename(script_path))[0]
        if s_stem and s_stem.lower() != "song":
            return s_stem
        s_dir = os.path.basename(os.path.dirname(os.path.abspath(script_path)))
        if s_dir:
            return s_dir
    return fallback


def _build_suite_target(suite_wav: str) -> PlayTarget:
    abs_wav = os.path.abspath(suite_wav)
    suite_dir = os.path.dirname(abs_wav)
    wav_info = read_wav_info(abs_wav)
    total_dur = float(wav_info["duration"])

    manifest = read_wav_suite_manifest(abs_wav)
    specs: List[MovementSpec] = []
    if manifest:
        for m in manifest:
            w_p = str(m["wav_path"])
            s_p = m.get("script_path")
            disp_nm = _display_movement_name(w_p, s_p, str(m["name"]))
            specs.append(
                MovementSpec(
                    index=int(m["index"]),
                    name=disp_nm,
                    wav_path=w_p,
                    script_path=s_p,
                    suite_start=float(m["start_seconds"]),
                    timeline_seconds=float(m["timeline_seconds"]),
                    duration_seconds=float(m["duration_seconds"]),
                    overlap_seconds=float(m["overlap_seconds"]),
                    gap_seconds=float(m["gap_seconds"]),
                )
            )
    else:
        specs, pretraced = _discover_suite_movements_from_dir(suite_dir, total_dur)

    if not specs:
        tl = _read_wav_timeline_seconds(abs_wav) or total_dur
        specs = [
            MovementSpec(
                index=1,
                name=os.path.splitext(os.path.basename(abs_wav))[0],
                wav_path=abs_wav,
                script_path=_find_script_for_movement_wav(abs_wav),
                suite_start=0.0,
                timeline_seconds=tl,
                duration_seconds=total_dur,
            )
        ]

    title = os.path.basename(suite_dir) or os.path.basename(abs_wav)
    target_mode = "suite" if len(specs) > 1 or os.path.basename(abs_wav) == "suite.wav" else "wav"
    slots = _discover_render_audio_slots(abs_wav, suite_dir, specs[0].script_path if specs else None, target_mode)
    return PlayTarget(
        mode=target_mode,
        title=title,
        wav_path=abs_wav,
        root_dir=suite_dir,
        movements=tuple(specs),
        pretraced=pretraced if not manifest else {},
        audio_slots=slots,
    )


def resolve_play_target(target: str = ".") -> PlayTarget:
    """Resolves a directory, `.py` script, or `.wav`/`.mp3` path into a `PlayTarget`.

    Always uses existing rendered audio (`render/song.wav` or `render/song.mp3` fallback for projects,
    `suite.wav` for suites) and raises `FileNotFoundError` with actionable `monochord render` /
    `monochord stitch` guidance when no rendered audio exists.
    """
    raw = target or "."
    abs_target = os.path.abspath(raw)

    if not os.path.exists(abs_target):
        raise FileNotFoundError(f"path does not exist: {raw}")

    if os.path.isdir(abs_target):
        suite_wav = os.path.join(abs_target, "suite.wav")
        if os.path.isfile(suite_wav):
            return _build_suite_target(suite_wav)

        song_py = os.path.join(abs_target, "song.py")
        song_wav = os.path.join(abs_target, "render", "song.wav")
        song_mp3 = os.path.join(abs_target, "render", "song.mp3")
        if os.path.isfile(song_py):
            resolved_w = _resolve_script_rendered_wav(song_py)
            if resolved_w is not None:
                info = read_audio_info(resolved_w)
                dur = float(info["duration"])
                tl = _read_wav_timeline_seconds(resolved_w) if resolved_w.lower().endswith(".wav") else None
                eff_tl = tl or dur
                proj_name = os.path.basename(abs_target) or "project"
                slots = _discover_render_audio_slots(resolved_w, abs_target, song_py, "project")
                return PlayTarget(
                    mode="project",
                    title=proj_name,
                    wav_path=resolved_w,
                    root_dir=abs_target,
                    movements=(
                        MovementSpec(
                            index=1,
                            name=proj_name,
                            wav_path=resolved_w,
                            script_path=song_py,
                            suite_start=0.0,
                            timeline_seconds=eff_tl,
                            duration_seconds=dur,
                        ),
                    ),
                    audio_slots=slots,
                )
            raise FileNotFoundError(
                f"rendered audio not found at {os.path.join(raw, 'render', 'song.wav')}; "
                f"run 'monochord render {os.path.join(raw, 'song.py')}' first"
            )

        direct_song = song_wav if os.path.isfile(song_wav) else (song_mp3 if os.path.isfile(song_mp3) else None)
        if direct_song is not None:
            info = read_audio_info(direct_song)
            dur = float(info["duration"])
            tl = _read_wav_timeline_seconds(direct_song) if direct_song.lower().endswith(".wav") else None
            eff_tl = tl or dur
            script = _find_script_for_movement_wav(direct_song)
            proj_name = os.path.basename(abs_target) or "project"
            slots = _discover_render_audio_slots(direct_song, abs_target, script, "project")
            return PlayTarget(
                mode="project",
                title=proj_name,
                wav_path=direct_song,
                root_dir=abs_target,
                movements=(
                    MovementSpec(
                        index=1,
                        name=proj_name,
                        wav_path=direct_song,
                        script_path=script,
                        suite_start=0.0,
                        timeline_seconds=eff_tl,
                        duration_seconds=dur,
                    ),
                ),
                audio_slots=slots,
            )

        # Single-script folder fallback
        py_cands = [
            f
            for f in sorted(os.listdir(abs_target), key=_natural_sort_key)
            if f.endswith(".py") and not f.startswith((".", "_")) and f not in _EXCLUDED_SUITE_SCRIPTS
            and os.path.isfile(os.path.join(abs_target, f))
        ]
        if len(py_cands) == 1:
            only_py = os.path.join(abs_target, py_cands[0])
            resolved_w = _resolve_script_rendered_wav(only_py)
            if resolved_w is not None:
                return resolve_play_target(only_py)
            raise FileNotFoundError(
                f"rendered audio not found for {py_cands[0]}; run 'monochord render {os.path.join(raw, py_cands[0])}' first"
            )

        raise FileNotFoundError(
            f"no rendered 'render/song.wav' (or 'render/song.mp3') or 'suite.wav' found in {raw}; "
            "run 'monochord render song.py' (or 'monochord stitch ... -o suite.wav' for a suite) first"
        )

    # File target
    ext = os.path.splitext(abs_target)[1].lower()
    if ext == ".py":
        resolved_w = _resolve_script_rendered_wav(abs_target)
        if resolved_w is None:
            raise FileNotFoundError(
                f"rendered audio not found for {raw} (expected render/song.wav, render/song.mp3, or run_track output); "
                f"run 'monochord render {raw}' first"
            )
        info = read_audio_info(resolved_w)
        dur = float(info["duration"])
        tl = _read_wav_timeline_seconds(resolved_w) if resolved_w.lower().endswith(".wav") else None
        eff_tl = tl or dur
        script_dir = os.path.dirname(abs_target)
        name = os.path.splitext(os.path.basename(abs_target))[0]
        if name == "song":
            name = os.path.basename(script_dir) or "song"
        slots = _discover_render_audio_slots(resolved_w, script_dir, abs_target, "project")
        return PlayTarget(
            mode="project",
            title=name,
            wav_path=resolved_w,
            root_dir=script_dir,
            movements=(
                MovementSpec(
                    index=1,
                    name=name,
                    wav_path=resolved_w,
                    script_path=abs_target,
                    suite_start=0.0,
                    timeline_seconds=eff_tl,
                    duration_seconds=dur,
                ),
            ),
            audio_slots=slots,
        )

    if ext in _AUDIO_EXTS:
        if ext == ".wav" and (
            os.path.basename(abs_target) == "suite.wav" or read_wav_suite_manifest(abs_target) is not None
        ):
            return _build_suite_target(abs_target)
        info = read_audio_info(abs_target)
        dur = float(info["duration"])
        tl = _read_wav_timeline_seconds(abs_target) if ext == ".wav" else None
        eff_tl = tl or dur
        script = _find_script_for_movement_wav(abs_target)
        root_dir = os.path.dirname(script) if script else os.path.dirname(abs_target)
        name = _movement_name(abs_target)
        target_mode = "project" if script else "wav"
        slots = _discover_render_audio_slots(abs_target, root_dir, script, target_mode)
        return PlayTarget(
            mode=target_mode,
            title=name,
            wav_path=abs_target,
            root_dir=root_dir,
            movements=(
                MovementSpec(
                    index=1,
                    name=name,
                    wav_path=abs_target,
                    script_path=script,
                    suite_start=0.0,
                    timeline_seconds=eff_tl,
                    duration_seconds=dur,
                ),
            ),
            audio_slots=slots,
        )

    raise ValueError(
        f"unsupported target {raw!r}; expected a project/suite directory, .py script, or .wav/.mp3 file"
    )


# ---------------------------------------------------------------------------
# 2. Meter, Bar/Beat, Comment Sections & Real-Engine Stem Line Tracer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimelinePosition:
    """Musical bar, beat, tempo, and meter at a playback timestamp."""

    beat: float
    bar: int
    beat_in_bar: float
    pulses_in_bar: int
    bpm: float
    ts_num: int
    ts_den: int
    in_tail: bool = False
    tail_seconds: float = 0.0


class TimelineMeterMap:
    """Exact O(log N) beat <-> seconds and bar/beat/meter lookup built from a `Clock`."""

    def __init__(
        self,
        tempo_segments: Sequence[Any],
        ts_changes: Sequence[Tuple[float, Tuple[int, int]]],
        timeline_seconds: float,
        max_beat: float,
    ) -> None:
        self._segs = list(tempo_segments)
        self._seg_start_beats = [float(s.start_beat) for s in self._segs]
        self._seg_start_secs = [float(s.start_seconds) for s in self._segs]
        self.timeline_seconds = max(0.0, float(timeline_seconds))

        # Build bar segments: (start_beat, end_beat_or_inf, start_bar_1idx, num, den, bpb)
        clean_ts = list(ts_changes) if ts_changes else [(0.0, (4, 4))]
        if clean_ts[0][0] > 1e-6:
            clean_ts.insert(0, (0.0, clean_ts[0][1]))

        self._bar_segs: List[Tuple[float, float, int, int, int, float]] = []
        cur_bar = 1
        for i, (b_start, (num, den)) in enumerate(clean_ts):
            b0 = max(0.0, float(b_start))
            bpb = max(1e-6, float(num) * (4.0 / float(den)))
            b1 = float(clean_ts[i + 1][0]) if i + 1 < len(clean_ts) else float("inf")
            self._bar_segs.append((b0, b1, cur_bar, int(num), int(den), bpb))
            if math.isfinite(b1) and b1 > b0 + 1e-6:
                bars_elapsed = max(1, int(math.ceil((b1 - b0 - 1e-6) / bpb)))
                cur_bar += bars_elapsed

        self._bar_seg_starts = [s[0] for s in self._bar_segs]

        # Precompute bar downbeats up to max_beat for fast spectrogram grid rendering
        tl_end_beat = self.seconds_to_beat(self.timeline_seconds) if self.timeline_seconds > 0 else max_beat
        horizon_beat = max(float(max_beat), tl_end_beat, 4.0)
        downbeats: List[Tuple[int, float, float]] = []
        for b0, b1, start_bar, _num, _den, bpb in self._bar_segs:
            limit_b = min(b1, horizon_beat + 1e-6)
            if b0 > limit_b:
                break
            k = 0
            while True:
                bt = b0 + k * bpb
                if bt > limit_b - 1e-6 and k > 0:
                    break
                if bt > horizon_beat + 1e-6:
                    break
                downbeats.append((start_bar + k, bt, self.beat_to_seconds(bt)))
                k += 1
                if k > 20000:
                    break
        self.bar_downbeats: Tuple[Tuple[int, float, float], ...] = tuple(downbeats)
        self.bar_downbeat_secs: Tuple[float, ...] = tuple(d[2] for d in downbeats)
        self.total_beats: float = round(tl_end_beat, 3)

    @classmethod
    def default(cls, duration_seconds: float, bpm: float = 120.0) -> "TimelineMeterMap":
        from monochord.core.clock import Clock

        clk = Clock(bpm=bpm)
        segs = clk._active_conductor_segments_unlocked()
        max_b = duration_seconds * (bpm / 60.0)
        return cls(segs, [(0.0, (4, 4))], duration_seconds, max_b)

    def beat_to_seconds(self, beat: float) -> float:
        b = float(beat)
        if b <= 0.0 or not self._segs:
            return 0.0
        idx = max(0, bisect.bisect_right(self._seg_start_beats, b) - 1)
        return float(self._segs[idx].beat_to_seconds(b))

    def seconds_to_beat(self, seconds: float) -> float:
        s = float(seconds)
        if s <= 0.0 or not self._segs:
            return 0.0
        idx = max(0, bisect.bisect_right(self._seg_start_secs, s) - 1)
        return float(self._segs[idx].seconds_to_beat(s))

    def bpm_at_beat(self, beat: float) -> float:
        if not self._segs:
            return 120.0
        b = max(0.0, float(beat))
        idx = max(0, bisect.bisect_right(self._seg_start_beats, b) - 1)
        return float(self._segs[idx].bpm_at_beat(b))

    def bar_to_beat(self, bar_1idx: int) -> float:
        target = max(1, int(bar_1idx))
        for b0, _b1, start_bar, _num, _den, bpb in reversed(self._bar_segs):
            if target >= start_bar:
                return b0 + (target - start_bar) * bpb
        return 0.0

    def bar_to_seconds(self, bar_1idx: int) -> float:
        return self.beat_to_seconds(self.bar_to_beat(bar_1idx))

    def position_at(self, rel_seconds: float) -> TimelinePosition:
        f_rel = float(rel_seconds)
        s = max(0.0, f_rel) if math.isfinite(f_rel) else 0.0
        in_tail = self.timeline_seconds > 0.0 and s > self.timeline_seconds + 0.005
        eff_s = self.timeline_seconds if in_tail else s
        tail_s = max(0.0, s - self.timeline_seconds) if in_tail else 0.0

        beat = max(0.0, self.seconds_to_beat(eff_s))
        bpm = self.bpm_at_beat(beat)

        seg_idx = max(0, bisect.bisect_right(self._bar_seg_starts, beat + 1e-7) - 1)
        b0, _b1, start_bar, num, den, bpb = self._bar_segs[seg_idx]
        rel_b = max(0.0, beat - b0)
        bar_offset = int(math.floor((rel_b + 1e-7) / bpb))
        rem_q = max(0.0, rel_b - bar_offset * bpb)
        pulse_q = 4.0 / float(den)
        beat_in_bar = min(float(num) + 0.999, 1.0 + rem_q / max(1e-6, pulse_q))
        return TimelinePosition(
            beat=beat,
            bar=start_bar + bar_offset,
            beat_in_bar=beat_in_bar,
            pulses_in_bar=num,
            bpm=bpm,
            ts_num=num,
            ts_den=den,
            in_tail=in_tail,
            tail_seconds=tail_s,
        )


@dataclass(frozen=True)
class SectionMarker:
    """Section boundary from either `with section(...):` or a structural `# ...` comment."""

    name: str
    start_beat: float
    end_beat: float
    start_sec: float
    end_sec: float
    kind: str = "section"  # "section" or "comment"
    line: Optional[int] = None


@dataclass(frozen=True)
class StemEvent:
    """Single traced event on a stem with source line and AST statement bounds."""

    t_on: float
    t_off: float
    onset_beat: float
    line: int
    stmt_start: int
    stmt_end: int
    amp: float


@dataclass(frozen=True)
class ActiveStemState:
    """State of one stem at a given playback timestamp."""

    name: str
    line: int
    stmt_start: int
    stmt_end: int
    playing: bool
    level: float
    started: bool


class StemTrace:
    """Traced timeline and code-scroll anchors for one `@in_thread` or `main` stem."""

    def __init__(
        self,
        name: str,
        fn_name: str,
        fn_start: int,
        fn_end: int,
        events: Sequence[StemEvent],
        event_sigs: Optional[Sequence[Tuple[Any, ...]]] = None,
    ) -> None:
        self.name = name
        self.fn_name = fn_name
        self.fn_start = int(fn_start)
        self.fn_end = int(fn_end)
        if event_sigs is not None and len(event_sigs) == len(events):
            paired = sorted(zip(events, event_sigs), key=lambda pair: (pair[0].t_on, pair[0].line))
            self.events: Tuple[StemEvent, ...] = tuple(p[0] for p in paired)
            self.event_sigs: Tuple[Tuple[Any, ...], ...] = tuple(p[1] for p in paired)
        else:
            self.events = tuple(sorted(events, key=lambda e: (e.t_on, e.line)))
            self.event_sigs = tuple(
                (round(e.t_on, 4), round(e.t_off, 4), round(e.amp, 4)) for e in self.events
            )
        self._starts: Tuple[float, ...] = tuple(e.t_on for e in self.events)
        self._max_amp = max((e.amp for e in self.events), default=0.25) or 0.25

        # Build monotonic max-end prefix so overlapping long notes before short notes stay audible!
        max_ends: List[float] = []
        max_idxs: List[int] = []
        cur_max = -1.0
        cur_idx = 0
        for idx_e, e in enumerate(self.events):
            if e.t_off >= cur_max:
                cur_max = e.t_off
                cur_idx = idx_e
            max_ends.append(cur_max)
            max_idxs.append(cur_idx)
        self._prefix_max_off: Tuple[float, ...] = tuple(max_ends)
        self._prefix_max_idx: Tuple[int, ...] = tuple(max_idxs)

    def active_at(self, rel_sec: float) -> ActiveStemState:
        if not self.events:
            return ActiveStemState(self.name, self.fn_start, self.fn_start, self.fn_start, False, 0.0, False)

        f_rel = float(rel_sec)
        t = f_rel if math.isfinite(f_rel) else 0.0
        # Look slightly ahead (80 ms) for smooth anticipation right into attacks
        k = bisect.bisect_right(self._starts, t + 0.08) - 1
        if k < 0:
            first = self.events[0]
            return ActiveStemState(
                self.name,
                first.line,
                first.stmt_start,
                first.stmt_end,
                False,
                0.0,
                False,
            )

        ev = self.events[k]
        # Check if this event or an earlier overlapping sustained event is sounding right now
        sounding = (t >= self.events[0].t_on - 0.03) and (t <= max(ev.t_off, self._prefix_max_off[k]) + 0.12)
        level = 0.0
        if sounding:
            # Aggregate energy of recently struck / currently held events on this stem
            lo = max(0, k - 12)
            probe_indices = list(range(lo, k + 1))
            held_idx = self._prefix_max_idx[k]
            if held_idx < lo:
                probe_indices.append(held_idx)
            peak_e = 0.0
            for j in probe_indices:
                ej = self.events[j]
                if ej.t_on > t + 0.03:
                    continue
                if t <= ej.t_off + 0.10:
                    age = max(0.0, t - ej.t_on)
                    norm_a = min(1.0, ej.amp / max(0.18, self._max_amp))
                    decay = max(0.32, math.exp(-age / 0.65))
                    peak_e = max(peak_e, norm_a * decay)
            level = min(1.0, peak_e)

        return ActiveStemState(
            name=self.name,
            line=ev.line,
            stmt_start=ev.stmt_start,
            stmt_end=ev.stmt_end,
            playing=sounding,
            level=level,
            started=(t >= self.events[0].t_on - 0.05),
        )


@dataclass
class MovementTrace:
    """Complete traced score, sections, meter map, and stem scrollers for one movement."""

    script_path: Optional[str]
    source_lines: Tuple[str, ...]
    statement_spans: Dict[int, Tuple[int, int]]
    const_names: Tuple[str, ...]
    func_names: Tuple[str, ...]
    timeline_seconds: float
    meter_map: TimelineMeterMap
    sections: Tuple[SectionMarker, ...]
    stems: Tuple[StemTrace, ...]
    duration_seconds: float = 0.0

    def section_at(self, rel_sec: float) -> Optional[SectionMarker]:
        if not self.sections:
            return None
        f_rel = float(rel_sec)
        t = f_rel if math.isfinite(f_rel) else 0.0
        best: Optional[SectionMarker] = None
        for sec in self.sections:
            if sec.start_sec <= t + 0.05:
                best = sec
            else:
                break
        if best is not None:
            grace = 2.0 if best.kind == "comment" else 0.25
            if t <= best.end_sec + grace:
                return best
        return None


def compute_statement_spans(source: str) -> Tuple[
    Dict[int, Tuple[int, int]],
    Dict[Tuple[str, int], Tuple[int, int]],
    Optional[Tuple[int, int]],
    List[Tuple[int, int]],
    List[int],
    Tuple[str, ...],
    Tuple[str, ...],
]:
    """Extracts AST simple-statement spans, function spans, `run_track` bounds, and identifier sets."""
    spans: Dict[int, Tuple[int, int]] = {}
    func_spans: Dict[Tuple[str, int], Tuple[int, int]] = {}
    run_track_span: Optional[Tuple[int, int]] = None
    tempo_map_spans: List[Tuple[int, int]] = []
    thread_header_lines: List[int] = []
    const_names: List[str] = []
    func_names: List[str] = []

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return spans, func_spans, None, [], [], (), ()

    compound = (
        ast.For,
        ast.While,
        ast.If,
        ast.With,
        ast.FunctionDef,
        ast.ClassDef,
        ast.Try,
        ast.AsyncFor,
        ast.AsyncWith,
        ast.AsyncFunctionDef,
    )

    for node in ast.walk(tree):
        if isinstance(node, ast.stmt) and not isinstance(node, compound):
            end_ln = getattr(node, "end_lineno", None) or node.lineno
            size = end_ln - node.lineno
            for ln in range(node.lineno, end_ln + 1):
                cur = spans.get(ln)
                if cur is None or size < (cur[1] - cur[0]):
                    spans[ln] = (node.lineno, end_ln)

        if isinstance(node, ast.FunctionDef):
            func_names.append(node.name)
            dec_start = min((d.lineno for d in node.decorator_list), default=node.lineno)
            end_ln = getattr(node, "end_lineno", None) or node.lineno
            for hdr_ln in range(dec_start, node.lineno + 1):
                func_spans[(node.name, hdr_ln)] = (dec_start, end_ln)
            for d in node.decorator_list:
                d_target = d.func if isinstance(d, ast.Call) else d
                d_name = (
                    d_target.id
                    if isinstance(d_target, ast.Name)
                    else (d_target.attr if isinstance(d_target, ast.Attribute) else "")
                )
                if d_name == "in_thread":
                    thread_header_lines.append(dec_start)

        if isinstance(node, ast.With):
            for item in node.items:
                ce = item.context_expr
                if isinstance(ce, ast.Call):
                    fn = ce.func
                    fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    if fname == "run_track":
                        end_ln = getattr(node, "end_lineno", None) or node.lineno
                        if run_track_span is None or (end_ln - node.lineno) > (run_track_span[1] - run_track_span[0]):
                            run_track_span = (node.lineno, end_ln)

        if isinstance(node, ast.Call):
            fn = node.func
            fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if fname == "use_tempo_map":
                end_ln = getattr(node, "end_lineno", None) or node.lineno
                tempo_map_spans.append((node.lineno, end_ln))

        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id.isupper() and len(tgt.id) >= 2:
                    const_names.append(tgt.id)

    return (
        spans,
        func_spans,
        run_track_span,
        tempo_map_spans,
        sorted(set(thread_header_lines)),
        tuple(sorted(set(const_names))),
        tuple(sorted(set(func_names))),
    )


_BORDER_ONLY_RE = re.compile(r"^[=\-─━*_~#/\s]{4,}$")
_DECORATED_BANNER_RE = re.compile(
    r"^(?:[=\-─━*~]{3,}\s*(.+?)\s*[=\-─━*~]{0,}|(.+?)\s*[=\-─━*~]{3,})$"
)
_STRUCTURAL_KW_RE = re.compile(
    r"^(?:"
    r"(?:SECTION|Section|PART|Part|PHASE|Phase|MOVEMENT|Movement|ACT|Act|SCENE|Scene)\b[:\s.\-–—]*"
    r"|(?:INTRO|Intro|VERSE|Verse|CHORUS|Chorus|BRIDGE|Bridge|CODA|Coda|OUTRO|Outro|PRELUDE|Prelude|INTERLUDE|Interlude|FINALE|Finale)\b[:\s\-–—]"
    r"|\[([A-Za-z0-9 _.\-–—/':]+)\]$"
    r")"
)
_THREAD_BANNER_RE = re.compile(r"\b(?:THREAD|STEM|VOICE\s+\d+)\b", re.IGNORECASE)
_BEATS_ANNOT_RE = re.compile(
    r"\b[Bb]eats?\s+(\d+(?:\.\d+)?)(?:\s*(?:[-–—]|\.\.)\s*(\d+(?:\.\d+)?))?"
)
_BARS_ANNOT_RE = re.compile(
    r"\b[Bb]ars?\s+(\d+)(?:\s*(?:[-–—]|\.\.)\s*(\d+))?"
)
_NEXT_TUPLE_BEAT_RE = re.compile(r"^\s*\(\s*(\d+(?:\.\d+)?)\s*,")
_CANON_SEC_PREFIX_RE = re.compile(
    r"^(?:SECTION|PART|PHASE|MOVEMENT|ACT)\s+([IVXLCDM]+|\d+[A-Za-z]?)\b",
    re.IGNORECASE,
)


def _clean_comment_section_title(raw: str) -> str:
    txt = raw.strip().strip("#").strip()
    txt = re.sub(r"^[=\-─━*~]+\s*", "", txt)
    txt = re.sub(r"\s*[=\-─━*~]+$", "", txt)
    if txt.startswith("[") and txt.endswith("]") and len(txt) > 2:
        txt = txt[1:-1].strip()
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _extract_sections(
    source: str,
    source_lines: Sequence[str],
    dsl_sections: Sequence[Dict[str, Any]],
    meter_map: TimelineMeterMap,
    timeline_seconds: float,
    run_track_span: Optional[Tuple[int, int]],
    tempo_map_spans: Sequence[Tuple[int, int]],
    thread_header_lines: Sequence[int],
    stems: Sequence[StemTrace],
) -> Tuple[SectionMarker, ...]:
    """Merges explicit `with section():` blocks with structural `# ...` section comments."""
    explicit: List[SectionMarker] = []
    for s in dsl_sections:
        sb = float(s.get("start_beat", 0.0) or 0.0)
        eb = float(s.get("end_beat", sb) or sb)
        ss = float(s.get("_start_seconds", s.get("start_seconds", meter_map.beat_to_seconds(sb))) or 0.0)
        es = float(s.get("_end_seconds", s.get("end_seconds", meter_map.beat_to_seconds(eb))) or ss)
        raw_nm = str(s.get("name", "")).strip()
        clean_nm = raw_nm.replace("_", " ").strip()
        if clean_nm and clean_nm[0].islower():
            clean_nm = clean_nm[0].upper() + clean_nm[1:]
        explicit.append(
            SectionMarker(
                name=clean_nm or raw_nm or "Section",
                start_beat=round(sb, 4),
                end_beat=round(eb, 4),
                start_sec=round(ss, 4),
                end_sec=round(es, 4),
                kind="section",
            )
        )
    explicit.sort(key=lambda x: (x.start_sec, x.start_beat))

    # Tokenize real Python comments inside run_track
    rt_lo = run_track_span[0] if run_track_span else 1
    rt_hi = run_track_span[1] if run_track_span else len(source_lines)
    comments_by_line: Dict[int, str] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                ln = tok.start[0]
                if rt_lo <= ln <= rt_hi:
                    comments_by_line[ln] = tok.string
    except tokenize.TokenError:
        pass

    if not comments_by_line:
        return tuple(explicit)

    # Identify candidate structural comments (handling 3-line box banners & 1-line banners/keywords)
    raw_candidates: List[Tuple[int, str]] = []
    sorted_lns = sorted(comments_by_line.keys())
    skip_lns = set()

    for ln in sorted_lns:
        if ln in skip_lns:
            continue
        body = comments_by_line[ln].lstrip("#").strip()
        if not body:
            continue

        # 3-line box banner: border -> text -> border
        if _BORDER_ONLY_RE.match(body):
            mid = comments_by_line.get(ln + 1, "").lstrip("#").strip()
            bot = comments_by_line.get(ln + 2, "").lstrip("#").strip()
            if mid and not _BORDER_ONLY_RE.match(mid):
                skip_lns.add(ln)
                skip_lns.add(ln + 1)
                if bot and _BORDER_ONLY_RE.match(bot):
                    skip_lns.add(ln + 2)
                # Ignore banners sitting right above @in_thread or naming THREAD
                if any(0 <= th_ln - ln <= 5 for th_ln in thread_header_lines) or _THREAD_BANNER_RE.search(mid):
                    continue
                raw_candidates.append((ln + 1, _clean_comment_section_title(mid)))
            continue

        m_dec = _DECORATED_BANNER_RE.match(body)
        is_kw = bool(_STRUCTURAL_KW_RE.match(body))
        if not m_dec and not is_kw:
            continue

        title = _clean_comment_section_title(body)
        if not title or len(title) < 2 or _BORDER_ONLY_RE.match(title):
            continue
        if _THREAD_BANNER_RE.search(title):
            continue
        if any(0 <= th_ln - ln <= 3 for th_ln in thread_header_lines):
            continue
        raw_candidates.append((ln, title))

    if not raw_candidates:
        return tuple(explicit)

    # Map each candidate comment to (start_beat, optional_end_beat, title, lineno)
    stem_spans = [(st.fn_start, st.fn_end, st) for st in stems if st.name != "main"]
    main_stem = next((st for st in stems if st.name == "main"), None)

    resolved_comments: List[Tuple[float, Optional[float], str, int]] = []
    for ln, title in raw_candidates:
        exp_b0: Optional[float] = None
        exp_b1: Optional[float] = None
        m_beats = _BEATS_ANNOT_RE.search(title)
        if m_beats:
            exp_b0 = float(m_beats.group(1))
            if m_beats.group(2) is not None:
                exp_b1 = float(m_beats.group(2))
        else:
            m_bars = _BARS_ANNOT_RE.search(title)
            if m_bars:
                b_start_idx = int(m_bars.group(1))
                exp_b0 = meter_map.bar_to_beat(b_start_idx)
                if m_bars.group(2) is not None:
                    b_end_idx = int(m_bars.group(2))
                    exp_b1 = meter_map.bar_to_beat(b_end_idx + 1)

        in_tmap = any(lo <= ln <= hi for lo, hi in tempo_map_spans)
        enclosing_stem: Optional[StemTrace] = None
        for s_lo, s_hi, st in stem_spans:
            if s_lo <= ln <= s_hi:
                enclosing_stem = st
                break

        beat_start: Optional[float] = None
        if in_tmap:
            beat_start = exp_b0
            if beat_start is None:
                for probe_ln in range(ln + 1, min(len(source_lines), ln + 5) + 1):
                    mt = _NEXT_TUPLE_BEAT_RE.match(source_lines[probe_ln - 1])
                    if mt:
                        beat_start = float(mt.group(1))
                        break
        elif enclosing_stem is not None:
            if exp_b0 is not None:
                beat_start = exp_b0
            else:
                following = [e for e in enclosing_stem.events if e.line >= ln]
                if following:
                    min_ln = min(e.line for e in following)
                    beat_start = min(e.onset_beat for e in following if e.line == min_ln)
        else:
            if exp_b0 is not None:
                beat_start = exp_b0
            elif main_stem is not None:
                following_m = [e for e in main_stem.events if e.line >= ln]
                if following_m:
                    min_m_ln = min(e.line for e in following_m)
                    beat_start = min(e.onset_beat for e in following_m if e.line == min_m_ln)

        if beat_start is not None and math.isfinite(beat_start) and beat_start >= 0.0:
            resolved_comments.append((beat_start, exp_b1, title, ln))

    if not resolved_comments:
        return tuple(explicit)

    resolved_comments.sort(key=lambda x: (x[0], x[3]))

    # Deduplicate comment sections across threads / tempo_map
    deduped: List[List[Any]] = []
    for b0, b1, title, ln in resolved_comments:
        if any(abs(ex.start_beat - b0) <= 2.0 for ex in explicit):
            continue

        m_canon = _CANON_SEC_PREFIX_RE.match(title)
        canon_tag = m_canon.group(0).upper() if m_canon else None

        merged = False
        for prev in deduped:
            prev_b0, prev_b1, prev_title, _prev_ln = prev
            m_prev_c = _CANON_SEC_PREFIX_RE.match(prev_title)
            prev_tag = m_prev_c.group(0).upper() if m_prev_c else None
            same_beat = abs(b0 - prev_b0) <= 1.5 or abs(meter_map.beat_to_seconds(b0) - meter_map.beat_to_seconds(prev_b0)) <= 1.0
            same_tag = canon_tag is not None and canon_tag == prev_tag and abs(b0 - prev_b0) <= 8.0
            if same_beat or same_tag:
                if b0 < prev_b0:
                    prev[0] = b0
                if prev_b1 is None and b1 is not None:
                    prev[1] = b1
                if ("->" in prev_title and "->" not in title) or (len(prev_title) > 78 and 8 <= len(title) <= 72):
                    prev[2] = title
                merged = True
                break
        if not merged:
            deduped.append([b0, b1, title, ln])

    tl_end_b = meter_map.seconds_to_beat(timeline_seconds) if timeline_seconds > 0 else 0.0
    explicit_starts = [ex.start_beat for ex in explicit]
    comment_markers: List[SectionMarker] = []
    for i, (b0, exp_b1, title, ln) in enumerate(deduped):
        next_b0 = deduped[i + 1][0] if i + 1 < len(deduped) else max(b0, tl_end_b)
        later_ex = [eb for eb in explicit_starts if eb > b0 + 1e-4]
        if later_ex:
            next_b0 = min(next_b0, min(later_ex))
        b1 = float(exp_b1) if (exp_b1 is not None and exp_b1 > b0) else next_b0
        s0 = meter_map.beat_to_seconds(b0)
        s1 = meter_map.beat_to_seconds(b1)
        comment_markers.append(
            SectionMarker(
                name=title,
                start_beat=round(b0, 4),
                end_beat=round(b1, 4),
                start_sec=round(s0, 4),
                end_sec=round(max(s0, s1), 4),
                kind="comment",
                line=ln,
            )
        )

    all_secs = sorted(explicit + comment_markers, key=lambda s: (s.start_sec, 0 if s.kind == "section" else 1))
    return tuple(all_secs)


def _canonical_sig_val(val: Any) -> Any:
    """Converts event/FX parameter values into deterministic comparable tuples."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return round(val, 6) if math.isfinite(val) else str(val)
    if isinstance(val, np.ndarray):
        return tuple(_canonical_sig_val(x) for x in val.tolist())
    if isinstance(val, dict):
        return tuple(
            (str(k), _canonical_sig_val(v))
            for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
            if str(k) != "_clock"
        )
    if isinstance(val, (list, tuple)):
        return tuple(_canonical_sig_val(x) for x in val)
    if isinstance(val, set):
        return tuple(sorted(_canonical_sig_val(x) for x in val))
    return re.sub(r" at 0x[0-9a-fA-F]+>", ">", repr(val))


def _trace_movement_script_impl(
    script_path: str,
    fallback_duration: float = 0.0,
    timeout: float = DEFAULT_TIMEOUT,
    raise_on_error: bool = False,
) -> Tuple[MovementTrace, Optional[Session]]:
    """Internal implementation of `trace_movement_script` also returning the dry-run `Session`."""
    abs_script = os.path.abspath(script_path)
    with open(abs_script, "r", encoding="utf-8") as f:
        source = f.read()
    source_lines = tuple(source.splitlines())
    (
        stmt_spans,
        func_spans,
        run_track_span,
        tempo_map_spans,
        thread_header_lines,
        const_names,
        func_names,
    ) = compute_statement_spans(source)

    captured_sessions: List[Session] = []

    def _observer(sess: Session, _out_path: str) -> None:
        captured_sessions.append(sess)

    def _trace_hook(event: Any, sess: Session) -> None:
        active_threads = getattr(sess, "_active_threads", None)
        if active_threads:
            raw_tc = active_threads[-1].get("code")
        else:
            raw_tc = getattr(sess, "_run_track_caller_code", None)

        target_code = (
            raw_tc
            if (
                raw_tc is not None
                and getattr(raw_tc, "co_filename", None)
                and os.path.abspath(raw_tc.co_filename) == abs_script
            )
            else None
        )

        thread_ln: Optional[int] = None
        inner_ln: Optional[int] = None
        inner_fn_name: Optional[str] = None
        inner_fn_firstln: Optional[int] = None

        frame = sys._getframe(1)
        while frame is not None:
            f_code = frame.f_code
            f_path = os.path.abspath(f_code.co_filename) if f_code.co_filename else ""
            if target_code is not None and f_code is target_code and thread_ln is None:
                thread_ln = frame.f_lineno
            if f_path == abs_script and inner_ln is None:
                inner_ln = frame.f_lineno
                inner_fn_name = f_code.co_name
                inner_fn_firstln = f_code.co_firstlineno
            frame = frame.f_back

        event._trace_thread_line = thread_ln
        event._trace_inner_line = inner_ln
        event._trace_inner_fn = (inner_fn_name, inner_fn_firstln)

    def _setup_trace_session() -> Tuple[Optional[Session], tuple]:
        prev_local = getattr(_SESSION_LOCAL, "session", None)
        set_session(Session())
        prev_dry = set_dry_run(True, _observer, trace_event_hook=_trace_hook)
        return (prev_local, prev_dry)

    def _teardown_trace_session(token: Any) -> None:
        if token is not None:
            prev_local, prev_dry = token
            set_dry_run(*prev_dry)
            set_session(prev_local)

    with _TRACE_EXEC_LOCK:
        ok, errors, _stdout = run_script_in_thread(
            abs_script,
            target_name="__monochord_play__",
            timeout=timeout,
            setup_fn=_setup_trace_session,
            teardown_fn=_teardown_trace_session,
        )

    if raise_on_error:
        if not ok or errors:
            if errors:
                err = errors[0]
                loc = f"line {err['line']}: " if err.get("line") else ""
                raise ValueError(
                    f"error in {os.path.basename(abs_script)}: {loc}{err.get('type', 'Error')}: {err.get('message', '')}"
                )
            raise ValueError(f"failed to trace {os.path.basename(abs_script)}")
        if not captured_sessions:
            raise ValueError(
                f"{os.path.basename(abs_script)} has no run_track(...) block"
            )

    if not captured_sessions:
        meter = TimelineMeterMap.default(fallback_duration)
        return (
            MovementTrace(
                script_path=abs_script,
                source_lines=source_lines,
                statement_spans=stmt_spans,
                const_names=const_names,
                func_names=func_names,
                timeline_seconds=fallback_duration,
                meter_map=meter,
                sections=(),
                stems=(),
                duration_seconds=fallback_duration,
            ),
            None,
        )

    sess = captured_sessions[-1]
    tl_sec = float(sess.timeline_seconds or fallback_duration)
    dur_sec = (
        float(sess.backend.duration_seconds)
        if hasattr(sess.backend, "duration_seconds") and sess.backend.duration_seconds > 0.0
        else tl_sec
    )
    auth_clock = sess.clock._authoritative_clock_unlocked()
    tempo_segs = auth_clock._active_conductor_segments_unlocked()

    ts_changes = sess.clock.get_time_signature_changes()
    if ts_changes == [(0.0, (4, 4))] and getattr(sess, "time_signature", (4, 4)) != (4, 4):
        ts_changes = [(0.0, tuple(sess.time_signature))]

    all_events = [
        ev for ev in (list(sess.backend.events) + list(sess.backend.sample_events))
        if _event_is_audible(ev)
    ]
    max_ev_beat = max(
        (float(getattr(e, "_gate_end_beat", getattr(e, "_onset_beat", 0.0)) or 0.0) for e in all_events),
        default=0.0,
    )
    max_sec_beat = max((float(s.get("end_beat", 0.0) or 0.0) for s in sess.sections), default=0.0)
    meter_map = TimelineMeterMap(
        tempo_segments=tempo_segs,
        ts_changes=ts_changes,
        timeline_seconds=tl_sec,
        max_beat=max(max_ev_beat, max_sec_beat, float(sess.target_length_beats or 0.0), 4.0),
    )

    n_src_lines = max(1, len(source_lines))
    rt_start = run_track_span[0] if run_track_span else 1
    rt_end = run_track_span[1] if run_track_span else n_src_lines

    # Preserve thread declaration order from session.thread_runs
    thread_meta: OrderedDict[str, Dict[str, Any]] = OrderedDict()
    for tr in getattr(sess, "thread_runs", ()):
        t_name = str(tr.get("name") or "thread")
        code_obj = tr.get("code")
        fn_nm = str(tr.get("fn_name") or (code_obj.co_name if code_obj else t_name))
        code_in_script = (
            code_obj is not None
            and bool(getattr(code_obj, "co_filename", None))
            and os.path.abspath(code_obj.co_filename) == abs_script
        )
        if code_in_script:
            first_ln = max(1, min(n_src_lines, int(code_obj.co_firstlineno)))
            raw_span = func_spans.get(
                (fn_nm, first_ln),
                (first_ln, max(first_ln, min(n_src_lines, first_ln + 40))),
            )
        elif tr.get("spawn_file") == abs_script and tr.get("spawn_line") is not None:
            sp_ln = max(1, min(n_src_lines, int(tr["spawn_line"])))
            raw_span = stmt_spans.get(sp_ln, (sp_ln, sp_ln))
        else:
            raw_span = (rt_start, rt_end)

        s_lo = max(1, min(n_src_lines, int(raw_span[0])))
        s_hi = max(s_lo, min(n_src_lines, int(raw_span[1])))
        if t_name not in thread_meta:
            thread_meta[t_name] = {
                "fn_name": fn_nm,
                "fn_start": s_lo,
                "fn_end": s_hi,
            }
        else:
            thread_meta[t_name]["fn_start"] = min(thread_meta[t_name]["fn_start"], s_lo)
            thread_meta[t_name]["fn_end"] = max(thread_meta[t_name]["fn_end"], s_hi)

    by_source: Dict[str, List[Any]] = {}
    for ev in all_events:
        src = str(ev.source or "main")
        by_source.setdefault(src, []).append(ev)

    stem_names: List[str] = list(thread_meta.keys())
    for src in by_source:
        if src != "main" and src not in thread_meta:
            stem_names.append(src)
    if "main" in by_source:
        stem_names.append("main")

    built_stems: List[StemTrace] = []
    for s_name in stem_names:
        raw_evs = by_source.get(s_name, [])
        if not raw_evs and s_name not in thread_meta:
            continue
        meta = thread_meta.get(s_name, {"fn_name": s_name, "fn_start": rt_start, "fn_end": rt_end})
        fn_start = int(meta["fn_start"])
        fn_end = max(fn_start, int(meta["fn_end"]))
        fn_nm = str(meta["fn_name"])

        unique_thread_lns = {
            getattr(e, "_trace_thread_line", None)
            for e in raw_evs
            if getattr(e, "_trace_thread_line", None) is not None
        }
        unique_inner_lns = {
            getattr(e, "_trace_inner_line", None)
            for e in raw_evs
            if getattr(e, "_trace_inner_line", None) is not None
        }
        use_inner = len(unique_thread_lns) <= 1 and len(unique_inner_lns) > 1
        if use_inner and raw_evs:
            inner_fn = getattr(raw_evs[0], "_trace_inner_fn", (None, None))
            if inner_fn and inner_fn[0] and inner_fn[1]:
                sp = func_spans.get((str(inner_fn[0]), int(inner_fn[1])))
                if sp is not None:
                    fn_start, fn_end = sp[0], max(sp[0], sp[1])

        stem_evs: List[StemEvent] = []
        stem_sigs: List[Tuple[Any, ...]] = []
        fx_nodes_map = getattr(sess.backend, "_fx_nodes", {}) or {}
        bus_fx_map = getattr(sess.backend, "_bus_fx_nodes_map", {}) or {}
        bus_gains = getattr(sess.backend, "_bus_gains", {}) or {}
        bus_send_levels = getattr(sess.backend, "_bus_send_levels", {}) or {}
        bus_amp_envs = getattr(sess.backend, "_bus_amp_envs", {}) or {}
        bus_parents = getattr(sess.backend, "_bus_parents", {}) or {}
        bus_parent_bus = getattr(sess.backend, "_bus_parent_bus", {}) or {}
        bus_send_parent = getattr(sess.backend, "_bus_send_parent", {}) or {}

        def _fx_chain_tuple(start_fid: Optional[str]) -> Tuple[Any, ...]:
            chain: List[Any] = []
            cur_fid = start_fid
            seen: set = set()
            while cur_fid and cur_fid in fx_nodes_map and cur_fid not in seen:
                seen.add(cur_fid)
                fnode = fx_nodes_map[cur_fid]
                chain.append((fnode.name, _canonical_sig_val(fnode.params or {})))
                cur_fid = fnode.parent_id
            return tuple(chain)

        global_fx_sig = tuple(
            (fid, fx_nodes_map[fid].name, _canonical_sig_val(fx_nodes_map[fid].params or {}))
            for fid in sorted(fx_nodes_map.keys())
            if str(fid).startswith("global_")
        )

        for ev in raw_evs:
            ln = (
                getattr(ev, "_trace_inner_line", None)
                if use_inner
                else (getattr(ev, "_trace_thread_line", None) or getattr(ev, "_trace_inner_line", None))
            )
            if ln is None:
                ln = fn_start
            s0, s1 = stmt_spans.get(int(ln), (int(ln), int(ln)))
            t_on = max(0.0, float(ev.start_time))
            ev_dur = max(0.0, float(getattr(ev, "end_time", t_on) or t_on) - t_on)
            att = max(0.0, float(getattr(ev, "attack", 0.0) or 0.0))
            dec = max(0.0, float(getattr(ev, "decay", 0.0) or 0.0))
            sus = getattr(ev, "sustain", None)
            rel_s = max(0.0, float(getattr(ev, "release", 0.0) or 0.0))
            if hasattr(ev, "sample_path"):
                if sus is not None:
                    gate_dur = min(ev_dur, att + dec + max(0.0, float(sus)) + 0.5 * rel_s)
                else:
                    gate_dur = max(0.06, ev_dur - 0.35 * rel_s)
            elif getattr(ev, "amp_env", None):
                gate_dur = max(0.06, ev_dur * 0.85)
            else:
                sus_f = max(0.0, float(sus)) if sus is not None else 0.0
                pre_rel = att + dec + sus_f
                if pre_rel > 0.02:
                    gate_dur = min(max(ev_dur, pre_rel), pre_rel + min(0.35, 0.35 * rel_s))
                else:
                    gate_dur = max(0.06, min(max(ev_dur, rel_s), 0.65 * max(ev_dur, rel_s, 0.1)))
            t_off = max(t_on + 0.06, t_on + gate_dur)
            onset_b = float(getattr(ev, "_onset_beat", meter_map.seconds_to_beat(t_on)) or 0.0)
            amp_val = float(getattr(ev, "raw_amp", getattr(ev, "amp", 0.3)) or 0.3)
            stem_evs.append(
                StemEvent(
                    t_on=round(t_on, 4),
                    t_off=round(t_off, 4),
                    onset_beat=round(onset_b, 4),
                    line=int(ln),
                    stmt_start=int(s0),
                    stmt_end=int(s1),
                    amp=amp_val,
                )
            )

            fx_chain_sig = _fx_chain_tuple(getattr(ev, "fx_id", None))

            ev_bus = getattr(ev, "bus", None)
            ev_ins = getattr(ev, "insert_bus", None)
            ev_sbus = getattr(ev, "send_bus", None)
            ev_send = _canonical_sig_val(getattr(ev, "send", None))
            bus_sig_items: List[Any] = []
            b_queue = [str(b) for b in (ev_bus, ev_ins, ev_sbus) if b]
            b_visited: set = set()
            while b_queue:
                cur_b = b_queue.pop(0)
                if cur_b in b_visited:
                    continue
                b_visited.add(cur_b)
                b_fxs = tuple(
                    (fx_nodes_map[fid].name, _canonical_sig_val(fx_nodes_map[fid].params or {}))
                    for fid in bus_fx_map.get(cur_b, ())
                    if fid in fx_nodes_map
                )
                bus_sig_items.append(
                    (
                        cur_b,
                        _canonical_sig_val(bus_gains.get(cur_b, 1.0)),
                        _canonical_sig_val(bus_send_levels.get(cur_b)),
                        _canonical_sig_val(bus_amp_envs.get(cur_b)),
                        b_fxs,
                        _fx_chain_tuple(bus_parents.get(cur_b)),
                    )
                )
                for nxt_b in (bus_parent_bus.get(cur_b), bus_send_parent.get(cur_b)):
                    if nxt_b and str(nxt_b) not in b_visited:
                        b_queue.append(str(nxt_b))

            if hasattr(ev, "sample_path"):
                source_specific_sig: Tuple[Any, ...] = (
                    "sample",
                    str(getattr(ev, "sample_path", "")),
                    round(float(getattr(ev, "rate", 1.0) or 1.0), 5),
                    round(float(getattr(ev, "start", 0.0) or 0.0), 5),
                    round(float(getattr(ev, "finish", 1.0) or 1.0), 5),
                    bool(getattr(ev, "loop", False)),
                    _canonical_sig_val(getattr(ev, "loop_start", None)),
                    _canonical_sig_val(getattr(ev, "loop_end", None)),
                    _canonical_sig_val(getattr(ev, "loop_crossfade", None)),
                    _canonical_sig_val(getattr(ev, "duration", None)),
                    str(getattr(ev, "xfade_sample_path", None) or ""),
                    round(float(getattr(ev, "xfade_gain_primary", 1.0) or 0.0), 4),
                    round(float(getattr(ev, "xfade_gain_secondary", 0.0) or 0.0), 4),
                    str(getattr(ev, "release_sample_path", None) or ""),
                    round(float(getattr(ev, "release_sample_gain", 0.0) or 0.0), 4),
                    _canonical_sig_val(getattr(ev, "rate_env", None)),
                )
            else:
                source_specific_sig = (
                    "synth",
                    str(getattr(ev, "synth", "")),
                    round(float(getattr(ev, "freq", 0.0) or 0.0), 4),
                    _canonical_sig_val(getattr(ev, "target_freq", None)),
                    round(float(getattr(ev, "slide_dur", 0.0) or 0.0), 5),
                    _canonical_sig_val(getattr(ev, "seed", None)),
                    round(float(getattr(ev, "res", 0.0) or 0.0), 4),
                    _canonical_sig_val(getattr(ev, "cutoff_peak", None)),
                    round(float(getattr(ev, "cutoff_decay", 0.5) or 0.0), 4),
                    _canonical_sig_val(getattr(ev, "freq_env", None)),
                )

            stem_sigs.append(
                (
                    round(t_on, 5),
                    round(float(getattr(ev, "end_time", t_on) or t_on), 5),
                    round(float(getattr(ev, "amp", amp_val) or 0.0), 5),
                    round(amp_val, 5),
                    round(float(getattr(ev, "pan", 0.0) or 0.0), 4),
                    round(att, 5),
                    round(dec, 5),
                    _canonical_sig_val(sus),
                    _canonical_sig_val(getattr(ev, "release", None)),
                    round(float(getattr(ev, "sustain_level", 1.0) or 0.0), 4),
                    _canonical_sig_val(getattr(ev, "cutoff", None)),
                    _canonical_sig_val(getattr(ev, "amp_env", None)),
                    _canonical_sig_val(getattr(ev, "pan_env", None)),
                    _canonical_sig_val(getattr(ev, "cutoff_env", None)),
                    _canonical_sig_val(getattr(ev, "extra_params", None) or {}),
                    source_specific_sig,
                    fx_chain_sig,
                    (ev_bus, ev_ins, ev_sbus, ev_send, tuple(bus_sig_items)),
                    global_fx_sig,
                )
            )

        built_stems.append(
            StemTrace(
                name=s_name,
                fn_name=fn_nm,
                fn_start=fn_start,
                fn_end=fn_end,
                events=stem_evs,
                event_sigs=stem_sigs,
            )
        )

    sections = _extract_sections(
        source=source,
        source_lines=source_lines,
        dsl_sections=sess.sections,
        meter_map=meter_map,
        timeline_seconds=tl_sec,
        run_track_span=run_track_span,
        tempo_map_spans=tempo_map_spans,
        thread_header_lines=thread_header_lines,
        stems=built_stems,
    )

    return (
        MovementTrace(
            script_path=abs_script,
            source_lines=source_lines,
            statement_spans=stmt_spans,
            const_names=const_names,
            func_names=func_names,
            timeline_seconds=tl_sec,
            meter_map=meter_map,
            sections=sections,
            stems=tuple(built_stems),
            duration_seconds=dur_sec,
        ),
        sess,
    )


def trace_movement_script(
    script_path: str,
    fallback_duration: float = 0.0,
    timeout: float = DEFAULT_TIMEOUT,
    raise_on_error: bool = False,
) -> MovementTrace:
    """Executes `script_path` in real-engine dry-run mode and builds its `MovementTrace`."""
    trace, _sess = _trace_movement_script_impl(
        script_path=script_path,
        fallback_duration=fallback_duration,
        timeout=timeout,
        raise_on_error=raise_on_error,
    )
    return trace


# ---------------------------------------------------------------------------
# 3. Thread-Safe Random-Access WAV/MP3 Reader & Vectorized Log-Spectrogram
# ---------------------------------------------------------------------------

_WAV_FORMAT_LABELS: Dict[str, str] = {
    "pcm16": "16-bit PCM",
    "pcm24": "24-bit PCM",
    "pcm32": "32-bit PCM",
    "float32": "32-bit Float",
    "float64": "64-bit Float",
}


def _try_open_soundfile(path: str) -> Any:
    """Attempts to open `path` via optional `soundfile`; returns None if unavailable or unsupported."""
    try:
        import soundfile as sf  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        return sf.SoundFile(path, mode="r")
    except Exception:
        return None


def _decode_mp3_to_temp_wav(mp3_path: str) -> str:
    """Decodes `mp3_path` via `ffmpeg` to a temporary PCM16 WAV file registered for cleanup."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            f"cannot decode MP3 '{os.path.basename(mp3_path)}': neither 'soundfile' (with MP3 support) "
            "nor 'ffmpeg' is available. Install 'ffmpeg' via your system package manager."
        )
    fd, tmp_wav = tempfile.mkstemp(prefix="monochord_play_", suffix=".wav")
    os.close(fd)
    with _TEMP_AUDIO_LOCK:
        _TEMP_AUDIO_FILES.add(tmp_wav)
    try:
        res = subprocess.run(
            [
                ffmpeg_bin,
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-i",
                mp3_path,
                "-vn",
                "-c:a",
                "pcm_s16le",
                "-f",
                "wav",
                tmp_wav,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        _unlink_temp_audio(tmp_wav)
        raise RuntimeError(f"failed to invoke ffmpeg for '{os.path.basename(mp3_path)}': {exc}") from exc
    if res.returncode != 0 or not os.path.isfile(tmp_wav) or os.path.getsize(tmp_wav) < 44:
        err_txt = (res.stderr or "").strip() or f"exit code {res.returncode}"
        _unlink_temp_audio(tmp_wav)
        raise RuntimeError(f"ffmpeg failed to decode MP3 '{os.path.basename(mp3_path)}': {err_txt}")
    return tmp_wav


def read_audio_info(path: str) -> Dict[str, Any]:
    """Reads `sample_rate`, `channels`, `n_frames`, and `duration` for `.wav` or `.mp3` files."""
    abs_p = os.path.abspath(path)
    ext = os.path.splitext(abs_p)[1].lower()
    if ext == ".wav":
        return read_wav_info(abs_p)
    if ext == ".mp3":
        sf_obj = _try_open_soundfile(abs_p)
        if sf_obj is not None:
            try:
                sr = int(sf_obj.samplerate)
                ch = int(sf_obj.channels)
                nf = int(len(sf_obj))
                return {
                    "sample_rate": sr,
                    "channels": ch,
                    "n_frames": nf,
                    "duration": nf / float(max(1, sr)),
                }
            finally:
                sf_obj.close()
        ffprobe_bin = shutil.which("ffprobe")
        if ffprobe_bin:
            try:
                res = subprocess.run(
                    [
                        ffprobe_bin,
                        "-v",
                        "error",
                        "-select_streams",
                        "a:0",
                        "-show_entries",
                        "stream=sample_rate,channels,duration:format=duration",
                        "-of",
                        "default=noprint_wrappers=1",
                        abs_p,
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=10.0,
                )
                if res.returncode == 0:
                    vals: Dict[str, str] = {}
                    for line in res.stdout.splitlines():
                        if "=" in line:
                            k, v = line.split("=", 1)
                            k, v = k.strip(), v.strip()
                            if k not in vals or (v and v != "N/A"):
                                vals[k] = v
                    sr = int(vals.get("sample_rate", "44100"))
                    ch = int(vals.get("channels", "2"))
                    dur = float(vals.get("duration", "0.0"))
                    if math.isfinite(dur) and dur > 0.0 and sr > 0:
                        return {
                            "sample_rate": sr,
                            "channels": ch,
                            "n_frames": int(round(dur * sr)),
                            "duration": dur,
                        }
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
        with SeekableWavReader(abs_p) as rdr:
            return {
                "sample_rate": rdr.sample_rate,
                "channels": rdr.channels,
                "n_frames": rdr.n_frames,
                "duration": rdr.duration_seconds,
            }
    raise ValueError(f"unsupported audio extension {ext!r}; expected '.wav' or '.mp3'")


class SeekableWavReader:
    """Thread-safe random-access reader for `.wav` (zero-copy file seek) and `.mp3` (`soundfile`/`ffmpeg`)."""

    def __init__(self, path: str) -> None:
        self.path = os.path.abspath(path)
        self.source_ext = os.path.splitext(self.path)[1].lower()
        self.is_mp3 = self.source_ext == ".mp3"
        self._sf: Any = None
        self._fp: Any = None
        self._temp_wav_path: Optional[str] = None
        self._lock = threading.Lock()

        if self.is_mp3:
            sf_obj = _try_open_soundfile(self.path)
            if sf_obj is not None:
                self._sf = sf_obj
                self.channels = int(sf_obj.channels)
                self.sample_rate = int(sf_obj.samplerate)
                self.audio_format = "mp3"
                self._pcm_format = "float32"
                self.format_label = "MP3"
                self.endian = "<"
                self.bytes_per_sample = 4
                self.frame_bytes = 4 * self.channels
                self.n_frames = int(len(sf_obj))
                self.data_offset = 0
                self.duration_seconds = self.n_frames / float(max(1, self.sample_rate))
                return

            tmp_wav = _decode_mp3_to_temp_wav(self.path)
            self._temp_wav_path = tmp_wav
            try:
                with WavStreamReader(tmp_wav) as probe:
                    self.channels = probe.channels
                    self.sample_rate = probe.sample_rate
                    self.audio_format = "mp3"
                    self._pcm_format = probe.audio_format
                    self.format_label = "MP3"
                    self.endian = probe.endian
                    self.bytes_per_sample = probe.bytes_per_sample
                    self.frame_bytes = probe._frame_bytes
                    self.n_frames = probe.n_frames
                    self.data_offset = probe.data_offset
                self.duration_seconds = self.n_frames / float(max(1, self.sample_rate))
                self._fp = open(tmp_wav, "rb")
            except Exception:
                self.close()
                raise
        else:
            with WavStreamReader(self.path) as probe:
                self.channels = probe.channels
                self.sample_rate = probe.sample_rate
                self.audio_format = probe.audio_format
                self._pcm_format = probe.audio_format
                self.format_label = _WAV_FORMAT_LABELS.get(probe.audio_format, probe.audio_format.upper())
                self.endian = probe.endian
                self.bytes_per_sample = probe.bytes_per_sample
                self.frame_bytes = probe._frame_bytes
                self.n_frames = probe.n_frames
                self.data_offset = probe.data_offset
            self.duration_seconds = self.n_frames / float(max(1, self.sample_rate))
            self._fp = open(self.path, "rb")

    @property
    def total_frames(self) -> int:
        return self.n_frames

    def close(self) -> None:
        with self._lock:
            if self._sf is not None:
                try:
                    self._sf.close()
                except Exception:
                    pass
                self._sf = None
            if self._fp is not None:
                try:
                    if not self._fp.closed:
                        self._fp.close()
                except Exception:
                    pass
                self._fp = None
            tmp_p = self._temp_wav_path
            self._temp_wav_path = None
        if tmp_p is not None:
            _unlink_temp_audio(tmp_p)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "SeekableWavReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _decode_interleaved_f32(self, raw: bytes, got_frames: int) -> np.ndarray:
        ch = self.channels
        n_samples = got_frames * ch
        fmt = self._pcm_format
        end = self.endian

        if fmt == "pcm16":
            arr = np.frombuffer(raw, dtype=f"{end}i2").astype(np.float32) * np.float32(1.0 / 32768.0)
        elif fmt == "pcm24":
            u8 = np.frombuffer(raw, dtype=np.uint8).reshape(n_samples, 3)
            padded = np.zeros((n_samples, 4), dtype=np.uint8)
            if end == "<":
                padded[:, 1:4] = u8
                i24 = padded.view("<i4").reshape(-1) >> np.int32(8)
            else:
                padded[:, 0:3] = u8
                i24 = padded.view(">i4").reshape(-1) >> np.int32(8)
            arr = i24.astype(np.float32) * np.float32(1.0 / 8388608.0)
        elif fmt == "pcm32":
            arr = np.frombuffer(raw, dtype=f"{end}i4").astype(np.float32) * np.float32(1.0 / 2147483648.0)
        elif fmt == "float32":
            arr = np.frombuffer(raw, dtype=f"{end}f4").astype(np.float32, copy=True)
            np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            np.clip(arr, -16.0, 16.0, out=arr)
        else:
            arr = np.frombuffer(raw, dtype=f"{end}f8").astype(np.float32)
            np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            np.clip(arr, -16.0, 16.0, out=arr)
        return arr.reshape(got_frames, ch)

    def _read_frames_f32(self, start_frame: int, to_read: int) -> np.ndarray:
        with self._lock:
            if self._sf is not None:
                self._sf.seek(start_frame)
                frames = self._sf.read(to_read, dtype="float32", always_2d=True)
                return np.asarray(frames, dtype=np.float32)
            if self._fp is None or self._fp.closed:
                return np.zeros((0, self.channels), dtype=np.float32)
            self._fp.seek(self.data_offset + start_frame * self.frame_bytes, os.SEEK_SET)
            raw = self._fp.read(to_read * self.frame_bytes)
        got = len(raw) // self.frame_bytes
        if got <= 0:
            return np.zeros((0, self.channels), dtype=np.float32)
        return self._decode_interleaved_f32(raw[: got * self.frame_bytes], got)

    def read_stereo_f32(self, start_frame: int, n_frames: int) -> np.ndarray:
        """Reads `n_frames` starting at `start_frame` as `(got, 2)` float32 stereo."""
        if n_frames <= 0 or start_frame >= self.n_frames:
            return np.zeros((0, 2), dtype=np.float32)
        s0 = max(0, int(start_frame))
        to_read = min(int(n_frames), self.n_frames - s0)
        if to_read <= 0:
            return np.zeros((0, 2), dtype=np.float32)

        frames = self._read_frames_f32(s0, to_read)
        got = len(frames)
        if got <= 0:
            return np.zeros((0, 2), dtype=np.float32)
        if self.channels == 1:
            out = np.empty((got, 2), dtype=np.float32)
            out[:, 0] = frames[:, 0]
            out[:, 1] = frames[:, 0]
            return out
        if self.channels == 2:
            return np.ascontiguousarray(frames)
        return np.ascontiguousarray(frames[:, :2])

    def read_mono_padded_f32(self, start_frame: int, n_frames: int) -> np.ndarray:
        """Reads `n_frames` mono float32 starting at signed `start_frame`, zero-padding outside `[0, total)`."""
        if n_frames <= 0:
            return np.zeros(0, dtype=np.float32)
        out = np.zeros(n_frames, dtype=np.float32)
        req_lo = int(start_frame)
        req_hi = req_lo + int(n_frames)
        avail_lo = max(0, req_lo)
        avail_hi = min(self.n_frames, req_hi)
        if avail_hi <= avail_lo:
            return out

        count = avail_hi - avail_lo
        frames = self._read_frames_f32(avail_lo, count)
        got = len(frames)
        if got <= 0:
            return out
        dst_lo = avail_lo - req_lo
        if self.channels == 1:
            out[dst_lo : dst_lo + got] = frames[:, 0]
        else:
            out[dst_lo : dst_lo + got] = np.mean(frames, axis=1, dtype=np.float32)
        return out


def _build_spectrogram_lut() -> np.ndarray:
    """Builds a 1024-entry native `uint32` `0xFFRRGGBB` LUT (Cairo `FORMAT_ARGB32`)."""
    stops = np.array(
        [
            [0.00, 10.0, 11.0, 16.0],    # #0A0B10 obsidian
            [0.18, 18.0, 24.0, 46.0],    # #12182E deep indigo
            [0.40, 42.0, 58.0, 98.0],    # #2A3A62 slate blue
            [0.62, 168.0, 84.0, 54.0],   # #A85436 warm copper
            [0.84, 238.0, 190.0, 92.0],  # #EEBE5C harmonic gold
            [1.00, 255.0, 248.0, 232.0], # #FFF8E8 incandescent ivory
        ],
        dtype=np.float64,
    )
    xs = np.linspace(0.0, 1.0, 1024, dtype=np.float64)
    r = np.clip(np.round(np.interp(xs, stops[:, 0], stops[:, 1])), 0, 255).astype(np.uint32)
    g = np.clip(np.round(np.interp(xs, stops[:, 0], stops[:, 2])), 0, 255).astype(np.uint32)
    b = np.clip(np.round(np.interp(xs, stops[:, 0], stops[:, 3])), 0, 255).astype(np.uint32)
    lut = (np.uint32(0xFF000000)) | (r << np.uint32(16)) | (g << np.uint32(8)) | b
    lut.flags.writeable = False
    return lut


_SPEC_LUT = _build_spectrogram_lut()


@dataclass
class SpectrogramTile:
    """One cached log-frequency spectrogram tile (`argb32` shape `(n_bins, n_cols)`, row 0 = high Hz)."""

    tile_index: int
    start_sec: float
    duration_sec: float
    n_cols: int
    n_bins: int
    argb32: np.ndarray  # shape (n_bins, n_cols), dtype=uint32 (Cairo ARGB32 compatible)
    rms: np.ndarray     # shape (n_cols,), dtype=float32


class StreamingSpectrogram:
    """Windowed multi-resolution `numpy` log-frequency spectrogram with background tile prefetch."""

    def __init__(
        self,
        wav_reader: SeekableWavReader,
        n_bins: int = 240,
        f_min: float = 26.0,
        f_max: float = 6800.0,
        fps: int = 40,
        tile_seconds: float = 6.0,
        max_cached_tiles: int = 28,
        background_prefetch: bool = True,
    ) -> None:
        self.reader = wav_reader
        self.sr = wav_reader.sample_rate
        self.n_bins = int(n_bins)
        self.f_min = float(f_min)
        self.f_max = min(float(f_max), 0.46 * self.sr)
        self.log_min = math.log(self.f_min)
        self.log_max = math.log(self.f_max)
        self.fps = int(fps)
        self.tile_seconds = float(tile_seconds)
        self.tile_cols = max(1, int(round(self.tile_seconds * self.fps)))
        self.max_cached_tiles = max(4, int(max_cached_tiles))
        self.total_tiles = max(1, int(math.ceil(max(0.01, wav_reader.duration_seconds) / self.tile_seconds)))

        self._n_lo = 8192
        self._n_mid = 4096
        self._n_hi = 2048
        self._win_lo = (np.hanning(self._n_lo) * (2.0 / self._n_lo)).astype(np.float32)
        self._win_mid = (np.hanning(self._n_mid) * (2.0 / self._n_mid)).astype(np.float32)
        self._win_hi = (np.hanning(self._n_hi) * (2.0 / self._n_hi)).astype(np.float32)
        self._off_lo = np.arange(-self._n_lo // 2, self._n_lo // 2, dtype=np.int64)
        self._off_mid = np.arange(-self._n_mid // 2, self._n_mid // 2, dtype=np.int64)
        self._off_hi = np.arange(-self._n_hi // 2, self._n_hi // 2, dtype=np.int64)

        self.freqs = np.geomspace(self.f_min, self.f_max, self.n_bins).astype(np.float32)
        self._tilt = ((self.freqs / 220.0) ** 0.18).astype(np.float32)

        self._mask_lo = self.freqs < 340.0
        self._mask_mid = (self.freqs >= 340.0) & (self.freqs < 1400.0)
        self._mask_hi = self.freqs >= 1400.0

        self._map_lo = self._build_interp_map(self._n_lo, self.freqs[self._mask_lo])
        self._map_mid = self._build_interp_map(self._n_mid, self.freqs[self._mask_mid])
        self._map_hi = self._build_interp_map(self._n_hi, self.freqs[self._mask_hi])

        self._cache: OrderedDict[int, SpectrogramTile] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._compute_locks: Dict[int, threading.Lock] = {}
        self._stop_event = threading.Event()
        self._prefetch_q: "queue.Queue[Optional[int]]" = queue.Queue()
        self._queued_set: set = set()
        self._worker: Optional[threading.Thread] = None
        if background_prefetch:
            self._worker = threading.Thread(
                target=self._prefetch_loop, name="monochord-spec-prefetch", daemon=True
            )
            self._worker.start()

    def _build_interp_map(
        self, n_fft: int, target_freqs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(target_freqs) == 0:
            empty_i = np.zeros(0, dtype=np.int64)
            return empty_i, empty_i, np.zeros(0, dtype=np.float32)
        df = float(self.sr) / float(n_fft)
        max_bin = n_fft // 2
        f_idx = np.clip(target_freqs / df, 0.0, float(max_bin - 1e-4))
        i0 = np.floor(f_idx).astype(np.int64)
        i1 = np.minimum(max_bin, i0 + 1)
        frac = (f_idx - i0).astype(np.float32)
        return i0, i1, frac

    def close(self) -> None:
        self._stop_event.set()
        self._prefetch_q.put(None)
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.0)
        self._worker = None

    def _prefetch_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                t_idx = self._prefetch_q.get(timeout=0.25)
            except queue.Empty:
                continue
            if t_idx is None or self._stop_event.is_set():
                break
            with self._cache_lock:
                self._queued_set.discard(t_idx)
                already = t_idx in self._cache
            if not already and 0 <= t_idx < self.total_tiles:
                try:
                    self.get_tile(t_idx)
                except Exception:
                    pass

    def prefetch_around(self, center_sec: float, window_sec: float = 14.0) -> None:
        t0 = max(0, int(math.floor((center_sec - window_sec) / self.tile_seconds)))
        t1 = min(self.total_tiles - 1, int(math.floor((center_sec + window_sec) / self.tile_seconds)) + 1)
        with self._cache_lock:
            for ti in range(t0, t1 + 1):
                if ti not in self._cache and ti not in self._queued_set:
                    self._queued_set.add(ti)
                    self._prefetch_q.put(ti)

    def get_tile(self, tile_index: int) -> SpectrogramTile:
        ti = max(0, min(self.total_tiles - 1, int(tile_index)))
        with self._cache_lock:
            hit = self._cache.get(ti)
            if hit is not None:
                self._cache.move_to_end(ti)
                return hit
            t_lock = self._compute_locks.setdefault(ti, threading.Lock())

        with t_lock:
            with self._cache_lock:
                hit = self._cache.get(ti)
                if hit is not None:
                    self._cache.move_to_end(ti)
                    return hit
            tile = self._compute_tile(ti)
            with self._cache_lock:
                self._cache[ti] = tile
                self._cache.move_to_end(ti)
                while len(self._cache) > self.max_cached_tiles:
                    self._cache.popitem(last=False)
                self._compute_locks.pop(ti, None)
            return tile

    def _compute_tile(self, tile_index: int) -> SpectrogramTile:
        t_start = tile_index * self.tile_seconds
        n_cols = self.tile_cols
        pad = self._n_lo // 2 + 64
        first_frame = int(round(t_start * self.sr))
        last_frame = int(round((t_start + self.tile_seconds) * self.sr))
        buf_start = first_frame - pad
        buf_len = max(self._n_lo + 16, (last_frame - first_frame) + 2 * pad)
        mono = self.reader.read_mono_padded_f32(buf_start, buf_len)

        times = t_start + (np.arange(n_cols, dtype=np.float64) / float(self.fps))
        centers = np.clip(
            np.round(times * self.sr).astype(np.int64) - buf_start,
            self._n_lo // 2,
            len(mono) - self._n_lo // 2 - 1,
        )

        rms_slice = mono[centers[:, None] + np.arange(-512, 512, dtype=np.int64)]
        rms = np.sqrt(np.mean(rms_slice * rms_slice, axis=1, dtype=np.float32)).astype(np.float32)

        mags = np.empty((n_cols, self.n_bins), dtype=np.float32)

        if np.any(self._mask_lo):
            frames_lo = mono[centers[:, None] + self._off_lo[None, :]] * self._win_lo[None, :]
            spec_lo = np.abs(np.fft.rfft(frames_lo, axis=1)).astype(np.float32)
            i0, i1, frac = self._map_lo
            mags[:, self._mask_lo] = spec_lo[:, i0] * (1.0 - frac[None, :]) + spec_lo[:, i1] * frac[None, :]

        if np.any(self._mask_mid):
            frames_mid = mono[centers[:, None] + self._off_mid[None, :]] * self._win_mid[None, :]
            spec_mid = np.abs(np.fft.rfft(frames_mid, axis=1)).astype(np.float32)
            i0, i1, frac = self._map_mid
            mags[:, self._mask_mid] = spec_mid[:, i0] * (1.0 - frac[None, :]) + spec_mid[:, i1] * frac[None, :]

        if np.any(self._mask_hi):
            frames_hi = mono[centers[:, None] + self._off_hi[None, :]] * self._win_hi[None, :]
            spec_hi = np.abs(np.fft.rfft(frames_hi, axis=1)).astype(np.float32)
            i0, i1, frac = self._map_hi
            mags[:, self._mask_hi] = spec_hi[:, i0] * (1.0 - frac[None, :]) + spec_hi[:, i1] * frac[None, :]

        raw_db = 20.0 * np.log10(mags * self._tilt[None, :] + np.float32(1e-7))
        peaks = np.max(raw_db, axis=1, keepdims=True)
        top = np.clip(peaks + np.float32(2.0), np.float32(-36.0), np.float32(-12.0))
        gate = np.maximum(np.float32(-66.0), top - np.float32(32.0))

        ghost = (np.clip((raw_db + np.float32(72.0)) * np.float32(1.0 / 60.0), 0.0, 1.0) ** np.float32(1.25)) * np.float32(0.28)
        denom = np.maximum(np.float32(1.0), top - gate)
        gated = np.clip((raw_db - gate) / denom, 0.0, 1.0) ** np.float32(1.25)
        val = np.maximum(gated, ghost)

        lut_idx = np.clip(np.rint(val.T[::-1, :] * 1023.0), 0, 1023).astype(np.int32)
        argb32 = np.ascontiguousarray(_SPEC_LUT[lut_idx])

        return SpectrogramTile(
            tile_index=tile_index,
            start_sec=t_start,
            duration_sec=self.tile_seconds,
            n_cols=n_cols,
            n_bins=self.n_bins,
            argb32=argb32,
            rms=rms,
        )


# ---------------------------------------------------------------------------
# 4. PlayerController: Transport, Scrubbing, Suite Sync & Agent Ref Readout
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlayerSnapshot:
    """Complete immutable view state for rendering one UI frame at `abs_seconds`."""

    abs_seconds: float
    total_seconds: float
    playing: bool
    scrubbing: bool
    movement: MovementSpec
    movement_count: int
    rel_seconds: float
    position: TimelinePosition
    section: Optional[SectionMarker]
    trace: MovementTrace
    stem_states: Tuple[ActiveStemState, ...]
    agent_ref: str
    active_slot: Optional[AudioSlot] = None
    audio_slots: Tuple[AudioSlot, ...] = ()
    is_backup_active: bool = False
    active_reader_info: Tuple[int, int, str] = (44100, 2, "16-bit PCM")


class PlayerController:
    """Headless state controller managing playback position, suite movements, A/B audio slots, and lazy tracing."""

    JUMP_SECONDS = 5.0

    def __init__(
        self,
        target: PlayTarget,
        initial_seconds: float = 0.0,
        background_prefetch: bool = True,
    ) -> None:
        init_s = validate_nonneg_seconds(initial_seconds, "initial_seconds")
        self.target = target
        self._background_prefetch = bool(background_prefetch)
        if target.audio_slots:
            self.audio_slots: Tuple[AudioSlot, ...] = target.audio_slots
        else:
            p_abs = os.path.abspath(target.wav_path)
            p_fn = os.path.basename(p_abs)
            p_stem, p_ext = os.path.splitext(p_fn)
            self.audio_slots = (
                AudioSlot(
                    slot_index=1,
                    path=p_abs,
                    filename=p_fn,
                    stem=p_stem,
                    ext=p_ext.lower(),
                    is_primary=True,
                ),
            )
        self.active_slot_index: int = 0
        self.wav_reader = SeekableWavReader(target.wav_path)
        self.primary_duration_seconds: float = self.wav_reader.duration_seconds
        self.total_seconds = self.wav_reader.duration_seconds
        self.spectrogram = StreamingSpectrogram(
            self.wav_reader, background_prefetch=background_prefetch
        )
        self._slot_readers: Dict[int, SeekableWavReader] = {0: self.wav_reader}
        self._slot_spectrograms: Dict[int, StreamingSpectrogram] = {0: self.spectrogram}

        self._pos_sec = max(0.0, min(self.total_seconds, init_s))
        self._playing = False
        self._scrubbing = False
        self._was_playing_before_scrub = False

        self._mvt_starts = [m.suite_start for m in target.movements]
        self._traces: Dict[int, MovementTrace] = dict(target.pretraced or {})
        self._trace_lock = threading.Lock()
        self._mvt_locks: Dict[int, threading.Lock] = {}
        self._stop_event = threading.Event()

        init_mvt = self.movement_at(self._pos_sec)
        self.get_trace(init_mvt)
        if background_prefetch:
            self.spectrogram.prefetch_around(self._pos_sec)

        self._bg_tracer: Optional[threading.Thread] = None
        if background_prefetch and len(target.movements) > 1:
            self._bg_tracer = threading.Thread(
                target=self._trace_remaining_movements,
                name="monochord-suite-tracer",
                daemon=True,
            )
            self._bg_tracer.start()

    @property
    def active_slot(self) -> AudioSlot:
        return self.audio_slots[self.active_slot_index]

    @property
    def is_backup_active(self) -> bool:
        return self.active_slot_index > 0

    @property
    def has_audio_switcher(self) -> bool:
        return self.target.mode != "suite" and len(self.audio_slots) >= 2

    def switch_audio_slot(self, slot_num_1based: int) -> Tuple[bool, str]:
        """Switches active playback audio to `slot_num_1based` in flight, preserving exact timestamp.

        Refuses the switch with a toast (`⚠ <filename> ends at MM:SS.d`) when current timestamp
        exceeds a shorter target file's duration. Expands `total_seconds` to the selected slot's
        full duration when switching to a longer backup.
        """
        idx = int(slot_num_1based) - 1
        if idx < 0 or idx >= len(self.audio_slots):
            return False, ""
        slot = self.audio_slots[idx]
        if idx == self.active_slot_index:
            return True, f"[{slot.slot_index}] {slot.filename}"

        reader = self._slot_readers.get(idx)
        if reader is None:
            try:
                reader = SeekableWavReader(slot.path)
            except Exception as exc:
                return False, f"⚠ Cannot open {slot.filename}: {exc}"
            self._slot_readers[idx] = reader

        if self._pos_sec > reader.duration_seconds + 1e-3:
            return False, f"⚠ {slot.filename} ends at {format_mmss(reader.duration_seconds)}"

        spec = self._slot_spectrograms.get(idx)
        if spec is None:
            spec = StreamingSpectrogram(
                reader, background_prefetch=self._background_prefetch
            )
            self._slot_spectrograms[idx] = spec

        self.active_slot_index = idx
        self.wav_reader = reader
        self.spectrogram = spec
        self.total_seconds = reader.duration_seconds
        self._pos_sec = min(self._pos_sec, self.total_seconds)
        if self._background_prefetch:
            self.spectrogram.prefetch_around(self._pos_sec)
        return True, f"[{slot.slot_index}] {slot.filename}"

    def _trace_remaining_movements(self) -> None:
        for mvt in self.target.movements:
            if self._stop_event.is_set():
                break
            try:
                self.get_trace(mvt)
            except Exception:
                pass

    def close(self) -> None:
        self._stop_event.set()
        if self._bg_tracer is not None and self._bg_tracer.is_alive():
            self._bg_tracer.join(timeout=5.0)
        self._bg_tracer = None
        for spec in list(self._slot_spectrograms.values()):
            spec.close()
        self._slot_spectrograms.clear()
        for rdr in list(self._slot_readers.values()):
            rdr.close()
        self._slot_readers.clear()

    def __enter__(self) -> "PlayerController":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def position_seconds(self) -> float:
        return self._pos_sec

    @property
    def playing(self) -> bool:
        return self._playing

    @property
    def scrubbing(self) -> bool:
        return self._scrubbing

    def set_playing(self, state: bool) -> None:
        if state and self._pos_sec >= self.total_seconds - 0.01:
            self._pos_sec = 0.0
        self._playing = bool(state)

    def toggle_play(self) -> bool:
        self.set_playing(not self._playing)
        return self._playing

    def seek(self, seconds: float) -> float:
        s = float(seconds)
        if not math.isfinite(s):
            return self._pos_sec
        self._pos_sec = max(0.0, min(self.total_seconds, s))
        return self._pos_sec

    def jump(self, delta_seconds: float = JUMP_SECONDS) -> float:
        d = float(delta_seconds)
        if not math.isfinite(d):
            return self._pos_sec
        return self.seek(self._pos_sec + d)

    def jump_bars(self, delta_bars: int) -> float:
        mvt = self.movement_at(self._pos_sec)
        tr = self.get_trace(mvt)
        rel = max(0.0, self._pos_sec - mvt.suite_start)
        pos = tr.meter_map.position_at(rel)
        if delta_bars < 0 and pos.beat_in_bar > 1.35 and delta_bars == -1:
            target_bar = pos.bar
        else:
            target_bar = max(1, pos.bar + int(delta_bars))
        new_rel = tr.meter_map.bar_to_seconds(target_bar)
        return self.seek(mvt.suite_start + new_rel)

    def jump_section(self, delta: int) -> float:
        mvt = self.movement_at(self._pos_sec)
        tr = self.get_trace(mvt)
        if not tr.sections:
            return self.jump_movement(delta)
        rel = max(0.0, self._pos_sec - mvt.suite_start)
        starts = [s.start_sec for s in tr.sections]
        if delta > 0:
            idx = bisect.bisect_right(starts, rel + 0.15)
            if idx < len(starts):
                return self.seek(mvt.suite_start + starts[idx])
            if mvt.index < len(self.target.movements):
                return self.jump_movement(1)
            return self.seek(self.total_seconds)
        else:
            idx = bisect.bisect_left(starts, rel - 0.35) - 1
            if idx >= 0:
                return self.seek(mvt.suite_start + starts[idx])
            if mvt.index > 1:
                return self.jump_movement(-1)
            return self.seek(mvt.suite_start)

    def jump_movement(self, delta: int) -> float:
        mvts = self.target.movements
        cur = self.movement_at(self._pos_sec)
        if delta < 0 and (self._pos_sec - cur.suite_start) > 2.0 and delta == -1:
            return self.seek(cur.suite_start)
        nxt_idx = max(0, min(len(mvts) - 1, (cur.index - 1) + int(delta)))
        return self.seek(mvts[nxt_idx].suite_start)

    def begin_scrub(self, seconds: float) -> float:
        if not self._scrubbing:
            self._was_playing_before_scrub = self._playing
            self._scrubbing = True
        return self.seek(seconds)

    def update_scrub(self, seconds: float) -> float:
        return self.seek(seconds)

    def end_scrub(self) -> bool:
        was = self._was_playing_before_scrub
        self._scrubbing = False
        self._playing = was
        return self._playing

    def movement_at(self, abs_seconds: float) -> MovementSpec:
        f_abs = float(abs_seconds)
        s = max(0.0, f_abs) if math.isfinite(f_abs) else 0.0
        idx = max(0, bisect.bisect_right(self._mvt_starts, s + 1e-4) - 1)
        return self.target.movements[idx]

    def get_trace(self, mvt: MovementSpec) -> MovementTrace:
        with self._trace_lock:
            cached = self._traces.get(mvt.index)
            if cached is not None:
                return cached
            m_lock = self._mvt_locks.setdefault(mvt.index, threading.Lock())

        with m_lock:
            with self._trace_lock:
                cached = self._traces.get(mvt.index)
                if cached is not None:
                    return cached

            if mvt.script_path and os.path.isfile(mvt.script_path):
                tr = trace_movement_script(
                    mvt.script_path,
                    fallback_duration=mvt.timeline_seconds or mvt.duration_seconds,
                )
            else:
                dur = mvt.timeline_seconds or mvt.duration_seconds or self.total_seconds
                tr = MovementTrace(
                    script_path=None,
                    source_lines=(),
                    statement_spans={},
                    const_names=(),
                    func_names=(),
                    timeline_seconds=dur,
                    meter_map=TimelineMeterMap.default(dur),
                    sections=(),
                    stems=(),
                )
            with self._trace_lock:
                self._traces[mvt.index] = tr
                self._mvt_locks.pop(mvt.index, None)
            return tr

    def snapshot_at(self, abs_seconds: Optional[float] = None) -> PlayerSnapshot:
        if abs_seconds is not None:
            self.seek(abs_seconds)
        s = self._pos_sec
        mvt = self.movement_at(s)
        tr = self.get_trace(mvt)
        rel_s = max(0.0, s - mvt.suite_start)
        pos = tr.meter_map.position_at(rel_s)
        sec = tr.section_at(rel_s)
        stem_states = tuple(st.active_at(rel_s) for st in tr.stems)

        if tr.script_path:
            try:
                rel_script = os.path.relpath(tr.script_path, self.target.root_dir).replace("\\", "/")
            except ValueError:
                rel_script = os.path.basename(tr.script_path)
        else:
            rel_script = os.path.basename(mvt.wav_path)

        active_slot = self.active_slot
        is_backup = self.is_backup_active
        sec_str = f" [{sec.name}]" if sec is not None else ""
        if is_backup:
            agent_ref = (
                f"{rel_script} [{active_slot.filename}] · Bar {pos.bar} Beat {format_beat_in_bar(pos)} "
                f"(beat {pos.beat:.1f}, {format_mmss(rel_s)}){sec_str}"
            )
        else:
            active_refs = [f"{st.name}:L{st.line}" for st in stem_states if st.playing]
            if not active_refs and stem_states:
                active_refs = [f"{st.name}:L{st.line}" for st in stem_states[:3]]
            stems_str = f" · {', '.join(active_refs)}" if active_refs else ""
            agent_ref = (
                f"{rel_script} · Bar {pos.bar} Beat {format_beat_in_bar(pos)} "
                f"(beat {pos.beat:.1f}, {format_mmss(rel_s)}){sec_str}{stems_str}"
            )

        return PlayerSnapshot(
            abs_seconds=s,
            total_seconds=self.total_seconds,
            playing=self._playing,
            scrubbing=self._scrubbing,
            movement=mvt,
            movement_count=len(self.target.movements),
            rel_seconds=rel_s,
            position=pos,
            section=sec,
            trace=tr,
            stem_states=stem_states,
            agent_ref=agent_ref,
            active_slot=active_slot,
            audio_slots=self.audio_slots,
            is_backup_active=is_backup,
            active_reader_info=(
                self.wav_reader.sample_rate,
                self.wav_reader.channels,
                self.wav_reader.format_label,
            ),
        )
