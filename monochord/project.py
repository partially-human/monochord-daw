"""Project folder management, asset ingestion, and manifest inspection.

Discovers audio assets (WAV, FLAC, OGG, MP3), MIDI files,
and composition scripts within a project folder, providing structured JSON
and Markdown summaries for AI agents and human producers.
"""

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from monochord.core.notes import _strip_colon, midi_to_note
from monochord.core.midi import _read_midi_impl, read_midi, MidiFile, summarize_midi_cc, format_cc_summary
from monochord.core.samples import (
    SampleBuffer,
    SampleInstrumentMap,
    _parse_sample_filename_full,
    add_sample_dir,
    get_sample,
    get_sample_instrument,
    is_pitched_sample_filename,
    is_region_list_json_file,
    is_velocity_dir_name,
    load_sample,
    set_active_project_path,
    get_active_project_path,
)

AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}
MIDI_EXTENSIONS = {".mid", ".midi"}
_SKIP_DIRS = {"render", "stems", "_backups", "_suggestions", "test-automation", ".git", ".venv", "__pycache__"}
_PROJECT_MARKERS = ("song.py", "AGENTS.md")


def _should_skip_dir(parent: str, dirname: str) -> bool:
    """Returns True if `dirname` under `parent` is an output, VCS/venv, or nested project folder."""
    if dirname.startswith(".") or dirname.lower() in _SKIP_DIRS:
        return True
    sub_path = os.path.join(parent, dirname)
    return any(os.path.isfile(os.path.join(sub_path, marker)) for marker in _PROJECT_MARKERS)


_AGENT_HEADER = """# Monochord project

This folder is a Monochord project. The user's source files live here; you turn their requests into `song.py` (or another script) and render it.

- `samples/`, `audio/`: audio files (`sample("bell")` resolves `samples/bell.wav`; `sample("audio/vocal.wav")` also works)
- `midi/`: MIDI clips (`play_midi("midi/melody.mid")`)
- `stems/`, `render/`: outputs; do not edit by hand
- `song.py`: default composition script (any `.py` script can be checked and rendered). Edit it in small diffs.

Start with `monochord inspect --json` to see what files exist, and `monochord api --json` for the exact DSL.

"""


def _agent_instructions() -> str:
    """Project AGENTS.md: a short header plus the bundled agent guide."""
    guide = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent_guide.md")
    with open(guide, encoding="utf-8") as f:
        return _AGENT_HEADER + f.read()


def _write_new(path: str, text: str) -> None:
    """Writes `text` to `path` unless the file already exists."""
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)


class Project:
    """Represents a Monochord project directory containing audio and musical assets."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        if not os.path.isdir(self.path):
            raise FileNotFoundError(f"Project directory not found: {self.path}")
        self.name = os.path.basename(self.path) or self.path
        self._previous_active_project: Optional[str] = None

    @classmethod
    def init(cls, path: str, template: bool = True, agent_docs: bool = True) -> "Project":
        """Initializes a new Monochord project directory with standard subdirectories.

        Creates:
            - `samples/`: one-shots and custom drum kits
            - `audio/`: recordings and background textures
            - `midi/`: MIDI clips and sequences (.mid)
            - `stems/`: rendered audio stems
            - `render/`: output directory for renders
            - `song.py`: starter composition script (if template=True)
            - `AGENTS.md` and `CLAUDE.md`: instructions for AI agents (if agent_docs=True)

        Existing files are never overwritten.
        """
        full_path = os.path.abspath(path)
        subdirs = ["samples", "audio", "midi", "stems", "render"]
        for sub in subdirs:
            os.makedirs(os.path.join(full_path, sub), exist_ok=True)

        if template:
            script_path = os.path.join(full_path, "song.py")
            if not os.path.exists(script_path):
                template_code = (
                    '"""Monochord Composition."""\n\n'
                    'from monochord import *\n\n'
                    'with run_track("render/song.wav", play_after=False):\n'
                    '    use_bpm(120)\n'
                    '    use_synth("saw")\n\n'
                    '    for note in chord("C4", "major"):\n'
                    '        play(note, release=0.4)\n'
                    '        sleep(0.5)\n'
                )
                with open(script_path, "w", encoding="utf-8") as f:
                    f.write(template_code)

        if agent_docs:
            _write_new(os.path.join(full_path, "AGENTS.md"), _agent_instructions())
            _write_new(os.path.join(full_path, "CLAUDE.md"), "@AGENTS.md\n")

        return cls(full_path)

    def __repr__(self) -> str:
        return f"Project('{self.name}', path='{self.path}')"

    @property
    def samples_dir(self) -> str:
        return os.path.join(self.path, "samples")

    @property
    def audio_dir(self) -> str:
        return os.path.join(self.path, "audio")

    @property
    def midi_dir(self) -> str:
        return os.path.join(self.path, "midi")

    @property
    def stems_dir(self) -> str:
        return os.path.join(self.path, "stems")

    def activate(self) -> "Project":
        """Activates this project for the current session and adds search paths."""
        self._previous_active_project = get_active_project_path()
        set_active_project_path(self.path)
        for folder in (self.samples_dir, self.audio_dir, self.path):
            if os.path.isdir(folder):
                add_sample_dir(folder)
        return self

    def deactivate(self) -> None:
        """Restores the previous project context."""
        set_active_project_path(self._previous_active_project)

    def __enter__(self) -> "Project":
        return self.activate()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.deactivate()
        return False

    def _walk_project(self) -> List[Tuple[str, List[str]]]:
        """Walks project directories while skipping render, stems, hidden/env dirs, and nested projects."""
        walked: List[Tuple[str, List[str]]] = []
        for root, dirs, files in os.walk(self.path):
            dirs[:] = sorted(d for d in dirs if not _should_skip_dir(root, d))
            walked.append((root, sorted(files)))
        return walked

    def list_audio_files(self) -> List[str]:
        """Discovers all audio files within the project."""
        results: List[str] = []
        for root, files in self._walk_project():
            for f in files:
                if os.path.splitext(f)[1].lower() in AUDIO_EXTENSIONS:
                    results.append(os.path.join(root, f))
        return sorted(results)

    def list_midi_files(self) -> List[str]:
        """Discovers all MIDI files within the project."""
        results: List[str] = []
        for root, files in self._walk_project():
            for f in files:
                if os.path.splitext(f)[1].lower() in MIDI_EXTENSIONS:
                    results.append(os.path.join(root, f))
        return sorted(results)

    def list_scripts(self) -> List[str]:
        """Discovers Python composition scripts within the project root."""
        results: List[str] = []
        for f in sorted(os.listdir(self.path)):
            if f.endswith(".py") and os.path.isfile(os.path.join(self.path, f)):
                results.append(os.path.join(self.path, f))
        return results

    def resolve_sample(self, name: str) -> Optional[str]:
        """Resolves a sample name or relative path against project directories."""
        cleaned = _strip_colon(name)
        # 1. Exact relative path from root
        direct = os.path.join(self.path, cleaned)
        if os.path.isfile(direct) and os.path.splitext(direct)[1].lower() in AUDIO_EXTENSIONS:
            return direct

        for sub in ("samples", "audio", ""):
            for ext in ("", ".wav", ".flac", ".ogg", ".mp3"):
                target = f"{cleaned}{ext}" if ext else cleaned
                cand = os.path.join(self.path, sub, target)
                if os.path.isfile(cand) and os.path.splitext(cand)[1].lower() in AUDIO_EXTENSIONS:
                    return cand

        # 2. Search subdirectories recursively (skipping render, stems, hidden/env dirs, nested projects)
        cleaned_lower = cleaned.lower()
        target_names = {f"{cleaned_lower}{ext}" for ext in AUDIO_EXTENSIONS}
        target_names.add(cleaned_lower)
        for root, files in self._walk_project():
            for f in files:
                stem, ext = os.path.splitext(f)
                if ext.lower() not in AUDIO_EXTENSIONS:
                    continue
                if f.lower() in target_names or stem.lower() == cleaned_lower:
                    return os.path.join(root, f)
        return None

    def resolve_midi(self, name: str) -> Optional[str]:
        """Resolves a MIDI filename or relative path against project directories."""
        from monochord.core.midi import _lookup_dry_run_midi

        cleaned = str(name).strip()
        direct = os.path.join(self.path, cleaned)
        hit = _lookup_dry_run_midi(direct)
        if hit is not None:
            return hit[0]
        if os.path.isfile(direct):
            return direct

        for ext in ("", ".mid", ".midi"):
            target = f"{cleaned}{ext}" if ext else cleaned
            for sub in ("midi", ""):
                cand = os.path.join(self.path, sub, target)
                hit = _lookup_dry_run_midi(cand)
                if hit is not None:
                    return hit[0]
                if os.path.isfile(cand):
                    return cand
        return None

    @staticmethod
    def _is_direct_index_instrument_dir(audio_files: List[str], root_dir: str) -> bool:
        """Returns True if a directly inspected non-project folder looks like an index-numbered instrument."""
        if not audio_files:
            return False
        parsed = [_parse_sample_filename_full(f, root_dir=root_dir) for f in audio_files]
        return all(p is not None for p in parsed) and any(
            p is not None and p[2] != "default" for p in parsed
        )

    @staticmethod
    def _is_within_dir(path: str, directory: str) -> bool:
        """Returns True if logical `path` is inside `directory`."""
        prefix = directory if directory.endswith(os.sep) else directory + os.sep
        return path.startswith(prefix)

    @staticmethod
    def _manifest_referenced_files(manifest_path: str) -> List[str]:
        """Returns normalized logical paths for `'file'` entries in a region-list `.json` manifest."""
        base_dir = os.path.dirname(os.path.abspath(manifest_path))
        try:
            with open(manifest_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            return []
        if not isinstance(data, list):
            return []
        paths: List[str] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            raw_file = item.get("file")
            if not isinstance(raw_file, str) or not raw_file.strip():
                continue
            cleaned = raw_file.strip()
            if os.path.isabs(cleaned):
                paths.append(os.path.normpath(cleaned))
            else:
                paths.append(os.path.normpath(os.path.join(base_dir, cleaned)))
        return paths

    def _discover_instrument_dirs(self) -> List[str]:
        """Discovers note-named or single-manifest sample instrument folders within the project."""
        candidate_dirs: set[str] = set()
        walked = self._walk_project()
        root_audio_files: List[str] = []

        dir_manifests: Dict[str, List[str]] = {}
        for root, files in walked:
            manifests = [
                os.path.join(root, f)
                for f in files
                if not f.startswith(".")
                and f.lower().endswith(".json")
                and is_region_list_json_file(os.path.join(root, f))
            ]
            if manifests:
                dir_manifests[root] = manifests

        multi_manifest_dirs: set[str] = {
            d for d, ms in dir_manifests.items() if len(ms) > 1
        }
        has_project_markers = any(
            os.path.isfile(os.path.join(self.path, m)) for m in _PROJECT_MARKERS
        )

        # Pass 1: collect pitched-filename instrument folder candidates.
        for root, files in walked:
            audio_files = [
                os.path.join(root, f)
                for f in files
                if not f.startswith(".") and os.path.splitext(f)[1].lower() in AUDIO_EXTENSIONS
            ]
            if root == self.path:
                root_audio_files = audio_files
                continue
            rel = os.path.relpath(root, self.path).replace("\\", "/")
            if rel.lower() in ("samples", "audio"):
                continue
            if root in dir_manifests:
                continue
            if not audio_files:
                continue
            if all(is_pitched_sample_filename(f) for f in audio_files):
                if is_velocity_dir_name(os.path.basename(root)) and os.path.dirname(root) != self.path:
                    parent_dir = os.path.dirname(root)
                    parent_rel = os.path.relpath(parent_dir, self.path).replace("\\", "/")
                    if parent_rel.lower() not in ("samples", "audio"):
                        if parent_dir in multi_manifest_dirs:
                            continue
                        if parent_dir in dir_manifests:
                            candidate_dirs.add(root)
                        else:
                            candidate_dirs.add(parent_dir)
                    else:
                        candidate_dirs.add(root)
                elif is_velocity_dir_name(os.path.basename(root)) and os.path.dirname(root) == self.path:
                    if self.path in multi_manifest_dirs:
                        continue
                    if self.path in dir_manifests:
                        candidate_dirs.add(root)
                    elif not has_project_markers:
                        candidate_dirs.add(self.path)
                    else:
                        candidate_dirs.add(root)
                else:
                    candidate_dirs.add(root)

        # Pass 2: promote single-manifest directories (bottom-up) when the manifest
        # references at least one file inside the directory and covers every existing
        # child instrument candidate beneath it.
        is_container_root = (
            self.name.lower() in ("samples", "audio")
            or any(os.path.isdir(os.path.join(self.path, sub)) for sub in ("samples", "audio", "midi"))
        )
        single_manifest_dirs = sorted(
            (d for d, ms in dir_manifests.items() if len(ms) == 1),
            key=lambda p: (-p.count(os.sep), p),
        )
        for d in single_manifest_dirs:
            if d == self.path:
                if has_project_markers or is_container_root:
                    continue
            else:
                rel = os.path.relpath(d, self.path).replace("\\", "/")
                if rel.lower() in ("samples", "audio"):
                    continue
            manifest_files = self._manifest_referenced_files(dir_manifests[d][0])
            if not any(self._is_within_dir(fp, d) for fp in manifest_files):
                continue
            child_cands = [cd for cd in candidate_dirs if cd != d and self._is_within_dir(cd, d)]
            if all(any(self._is_within_dir(fp, cd) for fp in manifest_files) for cd in child_cands):
                candidate_dirs.add(d)

        root_manifests = dir_manifests.get(self.path, [])
        if (
            not candidate_dirs
            and root_audio_files
            and not has_project_markers
            and len(root_manifests) == 0
            and (
                all(is_pitched_sample_filename(f) for f in root_audio_files)
                or self._is_direct_index_instrument_dir(root_audio_files, self.path)
            )
        ):
            candidate_dirs.add(self.path)

        top_dirs = [
            d
            for d in sorted(candidate_dirs)
            if not any(d != other and self._is_within_dir(d, other) for other in candidate_dirs)
        ]
        return top_dirs

    def _discover_region_list_files(self) -> List[str]:
        """Discovers valid `.json` sample instrument region list files within the project."""
        results: List[str] = []
        for root, files in self._walk_project():
            for f in files:
                if f.startswith(".") or not f.lower().endswith(".json"):
                    continue
                fpath = os.path.join(root, f)
                if is_region_list_json_file(fpath):
                    results.append(fpath)
        return sorted(results)

    def inspect(self, analyze_audio: bool = True) -> Dict[str, Any]:
        """Inspects all assets in the project folder and produces a structured manifest."""
        instruments_info: List[Dict[str, Any]] = []
        grouped_audio_files: set[str] = set()
        consumed_manifests: set[str] = set()
        for inst_dir in self._discover_instrument_dirs():
            try:
                inst_map = get_sample_instrument(inst_dir)
                rel_dir = os.path.relpath(inst_dir, self.path).replace("\\", "/")
                inst_name = self.name if rel_dir == "." else os.path.basename(inst_dir)
                summary = inst_map.inspect_summary(
                    name=inst_name,
                    rel_path=rel_dir,
                    analyze_audio=analyze_audio,
                )
                instruments_info.append(summary)
                if inst_map.manifest_path is not None:
                    consumed_manifests.add(os.path.abspath(inst_map.manifest_path))
                for reg in inst_map.regions:
                    grouped_audio_files.add(os.path.abspath(reg.filepath))
                    grouped_audio_files.add(os.path.realpath(reg.filepath))
                for reg in inst_map.release_regions:
                    grouped_audio_files.add(os.path.abspath(reg.filepath))
                    grouped_audio_files.add(os.path.realpath(reg.filepath))
            except Exception:
                pass

        for json_path in self._discover_region_list_files():
            if os.path.abspath(json_path) in consumed_manifests:
                continue
            try:
                inst_map = get_sample_instrument(json_path)
                rel_json = os.path.relpath(json_path, self.path).replace("\\", "/")
                inst_name = os.path.splitext(os.path.basename(json_path))[0]
                summary = inst_map.inspect_summary(
                    name=inst_name,
                    rel_path=rel_json,
                    analyze_audio=analyze_audio,
                )
                instruments_info.append(summary)
                for reg in inst_map.regions:
                    grouped_audio_files.add(os.path.abspath(reg.filepath))
                    grouped_audio_files.add(os.path.realpath(reg.filepath))
                for reg in inst_map.release_regions:
                    grouped_audio_files.add(os.path.abspath(reg.filepath))
                    grouped_audio_files.add(os.path.realpath(reg.filepath))
            except Exception:
                pass

        audio_info: List[Dict[str, Any]] = []
        for file_path in self.list_audio_files():
            if (
                os.path.abspath(file_path) in grouped_audio_files
                or os.path.realpath(file_path) in grouped_audio_files
            ):
                continue
            rel_path = os.path.relpath(file_path, self.path)
            entry: Dict[str, Any] = {
                "name": os.path.basename(file_path),
                "rel_path": rel_path,
                "abs_path": file_path,
            }
            try:
                buf = get_sample(file_path)
                entry["format"] = getattr(buf, "format_desc", "WAV")
                entry["channels"] = buf.channels
                entry["sample_rate"] = buf.sample_rate
                entry["duration_sec"] = round(buf.duration, 3)
                entry["frames"] = buf.n_frames

                if analyze_audio and buf.n_frames > 0:
                    l_arr = buf.left
                    r_arr = buf.right
                    peak = max(float(np.max(np.abs(l_arr))), float(np.max(np.abs(r_arr))))
                    mean_sq = float(np.mean(l_arr * l_arr) + np.mean(r_arr * r_arr)) * 0.5
                    rms = math.sqrt(mean_sq)
                    rms_db = 20.0 * math.log10(rms) if rms > 1e-6 else -120.0

                    entry["peak"] = round(peak, 3)
                    entry["rms_db"] = round(rms_db, 1)
                    entry["active_rms_db"] = buf.active_rms_db
                    loop_m = buf.get_loop_metrics()
                    entry["loop_start_s"] = round(float(loop_m["loop_start_s"]), 3)
                    entry["loop_end_s"] = round(float(loop_m["loop_end_s"]), 3)
                    entry["loop_duration_s"] = round(float(loop_m["loop_duration_s"]), 3)
                    entry["loop_drop_db"] = round(float(loop_m["loop_drop_db"]), 1)
                    entry["loop_excursion_db"] = round(float(loop_m["loop_excursion_db"]), 1)
                    entry["loop_steady"] = bool(loop_m["loop_steady"])
            except Exception as e:
                entry["error"] = str(e)
            audio_info.append(entry)

        midi_info: List[Dict[str, Any]] = []
        for file_path in self.list_midi_files():
            rel_path = os.path.relpath(file_path, self.path)
            entry = {
                "name": os.path.basename(file_path),
                "rel_path": rel_path,
                "abs_path": file_path,
            }
            try:
                mf = _read_midi_impl(file_path, record_info=False)
                entry["format"] = mf.format
                entry["tracks_count"] = len(mf.tracks)
                entry["notes_count"] = len(mf.notes)
                entry["duration_beats"] = round(mf.duration_beats, 2)
                entry["duration_sec"] = round(mf.duration_seconds, 2)
                entry["initial_bpm"] = round(mf.initial_bpm, 1)
                entry["time_signature"] = f"{mf.time_signature[0]}/{mf.time_signature[1]}"
                entry["tempo_changes"] = [
                    {"beat": round(float(beat), 3) + 0.0, "bpm": round(float(bpm), 2)}
                    for beat, bpm in mf.tempo_map
                ]
                entry["time_signature_changes"] = [
                    {"beat": round(float(beat), 3) + 0.0, "time_signature": f"{ts[0]}/{ts[1]}"}
                    for beat, ts in mf.time_signature_map
                ]
                entry["channels"] = mf.channels
                if mf.notes:
                    min_n, max_n = mf.note_range
                    entry["note_range"] = [min_n, max_n]
                    entry["note_range_names"] = [f"{midi_to_note(min_n)} ({min_n})", f"{midi_to_note(max_n)} ({max_n})"]
                else:
                    entry["note_range"] = []
                    entry["note_range_names"] = []
                entry["tracks"] = [
                    {"index": t.index, "name": t.name, "notes": len(t.notes), "channels": t.channels}
                    for t in mf.tracks
                ]
                entry["controllers"] = summarize_midi_cc(mf)
            except Exception as e:
                entry["error"] = str(e)
            midi_info.append(entry)

        scripts = [
            {"name": os.path.basename(p), "rel_path": os.path.relpath(p, self.path)}
            for p in self.list_scripts()
        ]

        return {
            "name": self.name,
            "project_name": self.name,
            "path": self.path,
            "project_path": self.path,
            "instruments": instruments_info,
            "audio": audio_info,
            "midi": midi_info,
            "scripts": scripts,
            "counts": {
                "instruments": len(instruments_info),
                "audio": len(audio_info),
                "midi": len(midi_info),
                "scripts": len(scripts),
            },
            "summary": {
                "instruments": len(instruments_info),
                "instrument_count": len(instruments_info),
                "audio_files": len(audio_info),
                "midi_files": len(midi_info),
                "scripts": len(scripts),
            },
        }

    def to_markdown(self, data: Optional[Dict[str, Any]] = None) -> str:
        """Formats the manifest inspection as a clean, human- and LLM-readable Markdown document."""
        if data is None:
            data = self.inspect()
        return format_inspect_markdown(data)


def inspect_region_list(json_path: str, analyze_audio: bool = True) -> Dict[str, Any]:
    """Inspects a standalone `.json` sample instrument region list in the same manifest format as an instrument folder."""
    abs_path = os.path.abspath(json_path)
    inst_map = get_sample_instrument(abs_path)
    inst_name = os.path.splitext(os.path.basename(abs_path))[0]
    summary = inst_map.inspect_summary(
        name=inst_name,
        rel_path=os.path.basename(abs_path),
        analyze_audio=analyze_audio,
    )
    return {
        "name": inst_name,
        "project_name": inst_name,
        "path": abs_path,
        "project_path": abs_path,
        "instruments": [summary],
        "audio": [],
        "midi": [],
        "scripts": [],
        "counts": {
            "instruments": 1,
            "audio": 0,
            "midi": 0,
            "scripts": 0,
        },
        "summary": {
            "instruments": 1,
            "instrument_count": 1,
            "audio_files": 0,
            "midi_files": 0,
            "scripts": 0,
        },
    }


def format_inspect_markdown(data: Dict[str, Any]) -> str:
    """Formats an inspect manifest dict (from `Project.inspect` or `inspect_region_list`) as Markdown."""
    instruments = data.get("instruments", [])
    lines: List[str] = [
        f"# Project: {data.get('name', data.get('project_name'))}",
        f"Path: `{data.get('path', data.get('project_path'))}`",
        "",
        "## Summary",
    ]
    if instruments:
        lines.append(f"- Sample instruments: **{len(instruments)}**")
    lines.extend([
        f"- Audio files: **{len(data.get('audio', []))}**",
        f"- MIDI files: **{len(data.get('midi', []))}**",
        f"- Composition scripts: **{len(data.get('scripts', []))}**",
        "",
    ])

    if instruments:
        lines.extend([
            "## Sample Instruments",
            "| Instrument | Rel Path | Samples | Note Range | Gaps | Velocity Layers | Shortest Sample | Active RMS |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        detail_lines: List[str] = []
        for inst in instruments:
            if inst.get("note_range_names"):
                nr = f"{inst['note_range_names'][0]} - {inst['note_range_names'][1]}"
            elif inst.get("note_range"):
                nr = f"{inst['note_range'][0]} - {inst['note_range'][1]}"
            elif inst.get("release_note_range_names"):
                nr = f"{inst['release_note_range_names'][0]} - {inst['release_note_range_names'][1]}"
            elif inst.get("release_note_range"):
                nr = f"{inst['release_note_range'][0]} - {inst['release_note_range'][1]}"
            else:
                nr = "None"
            gaps_list = inst.get("gaps", [])
            if gaps_list:
                gaps_str = ", ".join(
                    f"{g['from']}-{g['to']} ({g['semitones']}st)" for g in gaps_list
                )
            else:
                gaps_str = "None"
            vel_str = ", ".join(inst.get("velocity_layers", ["default"]))
            shortest_sec = inst.get("shortest_sample_sec", 0.0)
            shortest_file = inst.get("shortest_sample", "")
            shortest_str = (
                f"{shortest_sec:.2f}s (`{shortest_file}`)" if shortest_file else f"{shortest_sec:.2f}s"
            )
            rms_range = inst.get("active_rms_db_range")
            spread_db = inst.get("rms_spread_db", 0.0)
            if rms_range and len(rms_range) == 2:
                r_min, r_max = rms_range[0], rms_range[1]
                if r_min == r_max:
                    rms_str = f"{r_min:.1f} dB"
                else:
                    rms_str = f"{r_min:.1f} to {r_max:.1f} dB ({spread_db:.1f} dB spread)"
                if inst.get("wide_rms_spread"):
                    if len(inst.get("layer_rms_db") or {}) > 1:
                        rms_str += " **[>12 dB within-layer spread]**"
                    else:
                        rms_str += " **[>12 dB spread: use normalize=True]**"
            else:
                rms_str = "N/A"
            s_count = inst.get("sample_count", 0)
            rel_only_count = inst.get("release_sample_count", 0)
            if s_count == 0 and rel_only_count > 0:
                samples_col = f"{rel_only_count} release ({inst.get('release_pitch_count', 0)} pitches)"
            else:
                samples_col = f"{s_count} ({inst.get('pitch_count', 0)} pitches)"
            lines.append(
                f"| {inst['name']} | `{inst['rel_path']}` | "
                f"{samples_col} | "
                f"{nr} | {gaps_str} | {vel_str} | {shortest_str} | {rms_str} |"
            )

            for w in inst.get("warnings", []):
                detail_lines.append(f"- **Warning (`{inst['rel_path']}`)**: {w}")
            rel_count = inst.get("release_sample_count", 0)
            if rel_count > 0:
                rel_nr_names = inst.get("release_note_range_names") or []
                if len(rel_nr_names) == 2:
                    rel_range_str = f"{rel_nr_names[0]} - {rel_nr_names[1]}"
                elif inst.get("release_note_range"):
                    rel_range_str = f"{inst['release_note_range'][0]} - {inst['release_note_range'][1]}"
                else:
                    rel_range_str = "None"
                rel_files = [f"`{r['file']}` ({r['note']})" for r in inst.get("release_regions", [])]
                rel_files_preview = (
                    ", ".join(rel_files[:8])
                    + (f", ... ({len(rel_files)} total)" if len(rel_files) > 8 else "")
                )
                detail_lines.append(
                    f"- **`{inst['rel_path']}` release samples**: {rel_count} ({rel_range_str})"
                    + (f" — {rel_files_preview}" if rel_files_preview else "")
                )
            layer_rms = inst.get("layer_rms_db")
            if layer_rms:
                layer_parts: List[str] = []
                for lbl, stats in layer_rms.items():
                    if stats.get("count", 0) > 1 and stats.get("min_db") != stats.get("max_db"):
                        layer_parts.append(
                            f"`{lbl}` {stats['min_db']:.1f}..{stats['max_db']:.1f} dB (mean {stats['mean_db']:.1f} dB)"
                        )
                    else:
                        layer_parts.append(f"`{lbl}` {stats['mean_db']:.1f} dB")
                detail_lines.append(
                    f"- **`{inst['rel_path']}` layer active RMS**: " + ", ".join(layer_parts)
                )
            regs = inst.get("regions", [])
            reg_parts = [
                f"`{r['file']}` ({r['note']}, {r['layer']}): {r['active_rms_db']:.1f} dB"
                for r in regs
                if "active_rms_db" in r
            ]
            if reg_parts:
                detail_lines.append(
                    f"- **`{inst['rel_path']}` region active RMS**: " + ", ".join(reg_parts)
                )
            loop_parts: List[str] = []
            for r in regs:
                if "loop_duration_s" in r:
                    l_dur = float(r["loop_duration_s"])
                    l_start = float(r.get("loop_start_s", 0.0))
                    l_end = float(r.get("loop_end_s", 0.0))
                    l_drop = max(float(r.get("loop_drop_db", 0.0)), float(r.get("loop_excursion_db", 0.0)))
                    steady_lbl = "steady" if r.get("loop_steady") else "unsteady"
                    loop_parts.append(
                        f"`{r['file']}` ({r['note']}, {r['layer']}): "
                        f"{l_dur:.2f}s ({l_start:.2f}..{l_end:.2f}s, {l_drop:.1f} dB drop, {steady_lbl})"
                    )
            if loop_parts:
                detail_lines.append(
                    f"- **`{inst['rel_path']}` region loop**: " + ", ".join(loop_parts)
                )
        if detail_lines:
            lines.append("")
            lines.extend(detail_lines)
        lines.append("")

    if data["audio"]:
        lines.extend([
            "## Audio Assets",
            "| Asset | Format | Channels | Rate | Duration | Peak | RMS (dB) | Loop |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for a in data["audio"]:
            if "error" in a:
                lines.append(f"| `{a['rel_path']}` | *Error: {a['error']}* | - | - | - | - | - | - |")
            else:
                if "loop_duration_s" in a:
                    l_dur = float(a["loop_duration_s"])
                    l_drop = max(float(a.get("loop_drop_db", 0.0)), float(a.get("loop_excursion_db", 0.0)))
                    l_steady = "steady" if a.get("loop_steady") else "unsteady"
                    loop_col = f"{l_dur:.2f}s ({l_drop:.1f} dB drop, {l_steady})"
                else:
                    loop_col = "-"
                lines.append(
                    f"| `{a['rel_path']}` | {a.get('format', 'WAV')} | {a.get('channels', 1)} | "
                    f"{a.get('sample_rate', 44100)} Hz | {a.get('duration_sec', 0.0):.2f}s | "
                    f"{a.get('peak', 0.0):.2f} | {a.get('rms_db', -120.0):.1f} | {loop_col} |"
                )
        lines.append("")

    if data["midi"]:
        lines.extend([
            "## MIDI Files",
            "| Asset | Tracks | Notes | Beats | Duration | Initial BPM | Time Sig | Note Range |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        midi_detail_lines: List[str] = []
        for m in data["midi"]:
            if "error" in m:
                lines.append(f"| `{m['rel_path']}` | *Error: {m['error']}* | - | - | - | - | - | - |")
            else:
                if m.get("note_range_names"):
                    nr = f"{m['note_range_names'][0]} - {m['note_range_names'][1]}"
                elif m.get("note_range"):
                    nr = f"{m['note_range'][0]} - {m['note_range'][1]}"
                else:
                    nr = "None"
                lines.append(
                    f"| `{m['rel_path']}` | {m.get('tracks_count', 1)} | {m.get('notes_count', 0)} | "
                    f"{m.get('duration_beats', 0.0):.1f} | {m.get('duration_sec', 0.0):.2f}s | "
                    f"{m.get('initial_bpm', 120.0):.1f} | {m.get('time_signature', '4/4')} | {nr} |"
                )
                tempo_changes = m.get("tempo_changes", [])
                if len(tempo_changes) > 1:
                    tc_preview = [f"beat {tc['beat']:g}: {tc['bpm']:g} BPM" for tc in tempo_changes[:8]]
                    if len(tempo_changes) > 8:
                        tc_preview.append(f"... ({len(tempo_changes)} total)")
                    midi_detail_lines.append(
                        f"- **`{m['rel_path']}` tempo changes**: " + ", ".join(tc_preview)
                    )
                ts_changes = m.get("time_signature_changes", [])
                if len(ts_changes) > 1:
                    ts_preview = [f"beat {tc['beat']:g}: {tc['time_signature']}" for tc in ts_changes[:8]]
                    if len(ts_changes) > 8:
                        ts_preview.append(f"... ({len(ts_changes)} total)")
                    midi_detail_lines.append(
                        f"- **`{m['rel_path']}` time signature changes**: " + ", ".join(ts_preview)
                    )
                controllers = m.get("controllers", [])
                if controllers:
                    ctrl_text = format_cc_summary(controllers)
                    midi_detail_lines.append(f"- **`{m['rel_path']}` controllers**: {ctrl_text}")
        if midi_detail_lines:
            lines.append("")
            lines.extend(midi_detail_lines)
        lines.append("")

    if data["scripts"]:
        lines.extend([
            "## Composition Scripts",
            "\n".join(f"- `{s['rel_path']}`" for s in data["scripts"]),
            "",
        ])

    return "\n".join(lines)


init_project = Project.init
