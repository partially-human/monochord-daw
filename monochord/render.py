"""`monochord render`: deterministic offline render of a script to WAV, with optional stems.

The script runs with `run_track` blocks redirected here: each finished track is written to
the `-o` path (a script with several tracks gets `-2`, `-3` ... suffixes), nothing is played,
and the result is a plain dict (JSON-serializable) with levels, sections and warnings.
Randomness is seeded (`--seed`, default 0), so the same script renders the same audio.
"""

import contextlib
import datetime
import errno
import io
import json
import math
import os
import re
import sys
import threading
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

from monochord import __version__
from monochord.backend.base import validate_audio_format
from monochord.core.midi import validate_output_path
from monochord.loudness import (
    MONO_LUFS_NOTE,
    MONO_LUFS_TEXT_SUFFIX,
    analyze_wav,
    check_mix_health_advisories,
    empty_spectrum_db,
    extract_mix_health_context,
)
from monochord.runner import (
    DEFAULT_TIMEOUT,
    _Aborted,
    _abort_thread,
    _error_info,
    _STDOUT_LIMIT,
    run_script_in_thread,
)
from monochord.backend.native.engine import (
    check_section_onset_stacking,
    compute_section_event_stats,
)
from monochord.check import (
    _check_sidechain_triggers,
    _check_target_length,
    _collect_track_manifest,
    _resolve_section_match,
    estimate_render_time,
)
import numpy as np


_BACKUP_README_TEXT = (
    "Automatic copies of the script at each successful `monochord render`/`monochord run`, "
    "named `<stem>_<timestamp>_v<version>.py`. Restore one by copying it over `song.py`. "
    "Safe to delete.\n"
)


def backup_script(script_path: str) -> Optional[str]:
    """Copy `script_path` into `<script dir>/_backups/<stem>_<YYYYmmdd-HHMMSS>_v<version>.py`.

    Skips the copy when `script_path` is a dot-file (`basename.startswith(".")`), is already
    inside a `_backups` directory, or when its bytes match the newest existing backup with the
    same `<stem>` and Monochord version. Creates `_backups/README.md` on the first backup if absent.
    Re-raises `OSError` on `errno.EROFS` (`Read-only file system`, naming `--no-backup`); returns
    `None` on success or skip, or a warning string on other `OSError`s.
    """
    abs_path = os.path.abspath(script_path)
    script_dir = os.path.dirname(abs_path)
    if os.path.basename(script_dir) == "_backups" or "_backups" in os.path.normpath(script_dir).split(os.sep):
        return None
    basename = os.path.basename(abs_path)
    if basename.startswith("."):
        return None
    stem = os.path.splitext(basename)[0]
    version = __version__
    try:
        with open(abs_path, "rb") as f:
            script_bytes = f.read()

        backups_dir = os.path.join(script_dir, "_backups")
        pattern = re.compile(rf"^{re.escape(stem)}_(\d{{8}}-\d{{6}})_v{re.escape(version)}\.py$")
        matches: List[Tuple[str, str]] = []
        if os.path.isdir(backups_dir):
            for entry in os.listdir(backups_dir):
                m = pattern.match(entry)
                if m:
                    matches.append((m.group(1), entry))

        newest_ts: Optional[str] = None
        if matches:
            matches.sort(key=lambda item: item[0])
            newest_ts, newest_name = matches[-1]
            newest_path = os.path.join(backups_dir, newest_name)
            with open(newest_path, "rb") as f:
                if f.read() == script_bytes:
                    return None

        os.makedirs(backups_dir, exist_ok=True)
        readme_path = os.path.join(backups_dir, "README.md")
        if not os.path.exists(readme_path):
            with open(readme_path, "w", encoding="utf-8") as f:
                f.write(_BACKUP_README_TEXT)

        dt = datetime.datetime.now()
        if newest_ts is not None:
            try:
                newest_dt = datetime.datetime.strptime(newest_ts, "%Y%m%d-%H%M%S")
                if dt <= newest_dt:
                    dt = newest_dt + datetime.timedelta(seconds=1)
            except ValueError:
                pass

        while True:
            ts_str = dt.strftime("%Y%m%d-%H%M%S")
            dest_name = f"{stem}_{ts_str}_v{version}.py"
            dest_path = os.path.join(backups_dir, dest_name)
            if not os.path.exists(dest_path):
                break
            dt += datetime.timedelta(seconds=1)

        with open(dest_path, "wb") as f:
            f.write(script_bytes)
        return None
    except OSError as exc:
        if exc.errno == errno.EROFS:
            msg = f"{exc.strerror or os.strerror(errno.EROFS)} (pass --no-backup to skip)"
            raise OSError(exc.errno, msg, exc.filename) from exc
        return f"could not back up {basename} to _backups/: {exc}"


def _suffixed(path: str, n: int) -> str:
    if n == 1:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}-{n}{ext}"


class _Collector:
    """Receives each finished `run_track` session and renders it."""

    def __init__(
        self,
        output: Optional[str],
        stems_dir: Optional[str],
        lufs: bool,
        progress: bool = False,
        clean: bool = False,
        from_beat: Optional[float] = None,
        to_beat: Optional[float] = None,
        from_seconds: Optional[float] = None,
        to_seconds: Optional[float] = None,
        section: Optional[str] = None,
        bus_stems: bool = False,
        midi: Optional[str] = None,
        no_midi: bool = False,
        mono: bool = False,
        channels: Optional[int] = None,
        sample_rate: Optional[int] = None,
        format: str = "pcm16",
    ):
        self.output = output
        self.stems_dir = stems_dir
        self.lufs = lufs
        self.progress = progress
        self.clean = clean
        self.from_beat = from_beat
        self.to_beat = to_beat
        self.from_seconds = from_seconds
        self.to_seconds = to_seconds
        self.section = section
        self.bus_stems = bus_stems
        self.midi = midi
        self.no_midi = no_midi
        self.mono = mono
        self.channels = channels
        self.sample_rate = sample_rate
        self.format = validate_audio_format(format)
        self.latest_progress: Optional[float] = None
        self.phase: str = "script"
        self.tracks: List[Dict[str, Any]] = []
        self.track_count = 0
        self.warnings: List[str] = []

    def _progress_cb(self, pct: float, rendered_sec: float, total_sec: float) -> None:
        self.latest_progress = pct
        if self.progress:
            ev = {
                "type": "progress",
                "percent": round(pct, 1),
                "rendered_seconds": round(rendered_sec, 2),
                "total_seconds": round(total_sec, 2),
            }
            sys.stderr.write(json.dumps(ev) + "\n")
            sys.stderr.flush()

    def render_track(self, session: Any, script_output: Optional[str], midi: Optional[str]) -> None:
        from monochord.core.samples import get_active_project_path
        from monochord.dsl.api import _export_midi

        self.track_count += 1
        n = len(self.tracks) + 1
        proj = getattr(session, "project_path", None) or get_active_project_path()
        if not self.output and script_output is not None and not os.path.isabs(script_output) and proj:
            script_output = os.path.join(proj, script_output)
        target = self.output if self.output else script_output
        if target is None:
            self.warnings.append("run_track has no output path (pass -o to render or specify a path in run_track)")
            return
        target = _suffixed(target, n) if self.output else target
        validate_output_path(target, project_path=proj)
        self.phase = "audio rendering"
        try:
            backend = session.backend
            if self.sample_rate is not None and hasattr(backend, "sample_rate"):
                backend.sample_rate = int(self.sample_rate)
            if self.channels is not None:
                eff_channels = int(self.channels)
            else:
                eff_channels = 1 if self.mono else int(getattr(session, "channels", getattr(backend, "channels", 2)) or 2)
            session.channels = eff_channels
            if hasattr(backend, "set_channels"):
                backend.set_channels(eff_channels)
            if hasattr(backend, "set_audio_format"):
                backend.set_audio_format(self.format)
            if hasattr(backend, "set_seed"):
                backend.set_seed(int(getattr(session, "seed", 0) or 0))
            if getattr(backend, "clock", None) is None and getattr(session, "clock", None) is not None:
                backend.clock = session.clock
            backend.sections = list(getattr(session, "sections", []))
            backend.compute_lufs = self.lufs

            # Resolve excerpt time range
            from_sec = 0.0
            to_sec = None
            if self.section is not None:
                sec_match = _resolve_section_match(getattr(session, "sections", []), self.section)
                from_sec = float(sec_match.get("_start_seconds", sec_match["start_seconds"]))
                to_sec = float(sec_match.get("_end_seconds", sec_match["end_seconds"]))
            elif self.from_seconds is not None or self.to_seconds is not None:
                if self.from_seconds is not None:
                    from_sec = float(self.from_seconds)
                if self.to_seconds is not None:
                    to_sec = float(self.to_seconds)
            else:
                def _b2s(b: float) -> float:
                    if hasattr(session.clock, "resolve_beat_to_seconds"):
                        return session.clock.resolve_beat_to_seconds(b)
                    if hasattr(session.clock, "beat_to_seconds"):
                        return session.clock.beat_to_seconds(b)
                    tmap = getattr(session.clock, "tempo_map", None)
                    if tmap is not None:
                        return float(tmap.beat_to_seconds(b))
                    return float(b) * (60.0 / session.clock.bpm)

                if self.from_beat is not None:
                    from_sec = _b2s(self.from_beat)
                if self.to_beat is not None:
                    to_sec = _b2s(self.to_beat)

            out_dir = os.path.dirname(os.path.abspath(target))
            if self.clean and os.path.isdir(out_dir):
                for f in os.listdir(out_dir):
                    if ".tmp." in f or f.endswith(".tmp"):
                        try:
                            os.remove(os.path.join(out_dir, f))
                        except OSError:
                            pass

            target_midi: Optional[str] = None
            if self.no_midi:
                target_midi = None
            elif self.midi is not None:
                if self.midi.lower().endswith((".mid", ".midi")):
                    target_midi = _suffixed(self.midi, n)
                else:
                    midi_dir = self.midi
                    if self.clean and os.path.isdir(midi_dir):
                        for f in os.listdir(midi_dir):
                            if f.lower().endswith((".mid", ".tmp")) or ".tmp." in f:
                                try:
                                    os.remove(os.path.join(midi_dir, f))
                                except OSError:
                                    pass
                    os.makedirs(midi_dir, exist_ok=True)
                    song_base = os.path.splitext(os.path.basename(target))[0] if target else f"track{n}"
                    midi_name = f"{song_base}.mid" if n == 1 else f"{song_base}-{n}.mid"
                    target_midi = os.path.join(midi_dir, midi_name)
            elif midi is not None:
                if self.output:
                    target_midi = _suffixed(os.path.join(out_dir, os.path.basename(midi)), n)
                else:
                    if not os.path.isabs(midi) and proj:
                        midi = os.path.join(proj, midi)
                    target_midi = midi

            if target_midi is not None:
                validate_output_path(target_midi, project_path=proj)
                os.makedirs(os.path.dirname(os.path.abspath(target_midi)), exist_ok=True)
                with contextlib.redirect_stdout(io.StringIO()):
                    _export_midi(session, target_midi)
            on_prog = self._progress_cb

            stem_targets: Dict[str, str] = {}
            if self.stems_dir:
                stem_dir = self.stems_dir if n == 1 else os.path.join(self.stems_dir, f"track{n}")
                if self.clean and os.path.isdir(stem_dir):
                    for f in os.listdir(stem_dir):
                        if f.lower().endswith((".wav", ".tmp")) or ".tmp." in f:
                            try:
                                os.remove(os.path.join(stem_dir, f))
                            except OSError:
                                pass
                os.makedirs(stem_dir, exist_ok=True)
                raw_sources = backend.stem_sources(bus_stems=self.bus_stems) if hasattr(backend, "stem_sources") else []
                sources = sorted(set(raw_sources) | set(getattr(session, "thread_names", [])))
                for source in sources:
                    stem_targets[source] = os.path.join(stem_dir, f"{source}.wav")

            os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
            supports_stem_targets = True
            try:
                backend.render_wav(
                    target,
                    from_seconds=from_sec,
                    to_seconds=to_sec,
                    on_progress=on_prog,
                    stem_targets=stem_targets if stem_targets else None,
                    bus_stems=self.bus_stems,
                )
            except TypeError:
                supports_stem_targets = False
                try:
                    backend.render_wav(target, from_seconds=from_sec, to_seconds=to_sec, on_progress=on_prog)
                except TypeError:
                    backend.render_wav(target, from_seconds=from_sec, to_seconds=to_sec)
            stats = analyze_wav(target, lufs=self.lufs)
            notes = list(getattr(backend, "events", []))
            samples = list(getattr(backend, "sample_events", []))
            raw_peak = getattr(backend, "pre_limiter_peak", 0.0)
            overflow_info = getattr(backend, "overflow_info", None)
            if not math.isfinite(raw_peak):
                pre_limiter = raw_peak
                sugg_reduction = 0.0
            elif raw_peak > 100.0:
                pre_limiter = round(raw_peak, 4)
                sugg_reduction = 0.0
            elif round(raw_peak, 4) > 1.0:
                pre_limiter = round(raw_peak, 4)
                sugg_reduction = math.floor(20.0 * math.log10(1.0 / raw_peak) * 10.0) / 10.0
            else:
                pre_limiter = round(raw_peak, 4) if raw_peak > 0 else (stats["peak"] if stats["peak"] is not None else 0.0)
                sugg_reduction = 0.0
            sec_stats = list(getattr(backend, "section_stats", []))
            if not sec_stats and getattr(session, "sections", None):
                sec_stats = []
                for s in session.sections:
                    meta = {k: v for k, v in s.items() if not k.startswith("_")}
                    st_sec = s.get("_start_seconds", s.get("start_seconds", 0.0))
                    end_sec = s.get("_end_seconds", s.get("end_seconds", stats["duration_seconds"]))
                    overlaps_excerpt = (end_sec > from_sec) and (to_sec is None or st_sec < to_sec)
                    if overlaps_excerpt:
                        meta["peak_db"] = -120.0
                        meta["true_peak_db"] = -120.0
                        meta["rms_db"] = -120.0
                        meta["lufs"] = None
                        if eff_channels == 1:
                            meta["lufs_note"] = MONO_LUFS_NOTE
                        meta["pre_limiter_peak"] = 0.0
                        meta["peak_seconds"] = None
                        meta["peak_beat"] = None
                        meta["spectrum_db"] = empty_spectrum_db()
                        meta["loudness_range_lu"] = 0.0
                        meta["climax_headroom_db"] = 0.0
                        meta["max_short_term_lufs"] = None
                        meta["stereo_correlation"] = 1.0
                        meta["stereo_correlation_low"] = 1.0
                        meta["stereo_correlation_high"] = 1.0
                        meta["lr_balance_db"] = 0.0
                        meta["gain_reduction_db"] = {"max": 0.0, "mean": 0.0}
                        meta["distortion_db"] = {"max": -120.0, "mean": -120.0}
                    else:
                        meta["peak_db"] = None
                        meta["true_peak_db"] = None
                        meta["rms_db"] = None
                        meta["lufs"] = None
                        if eff_channels == 1:
                            meta["lufs_note"] = MONO_LUFS_NOTE
                        meta["pre_limiter_peak"] = None
                        meta["peak_seconds"] = None
                        meta["peak_beat"] = None
                        meta["spectrum_db"] = None
                        meta["loudness_range_lu"] = None
                        meta["climax_headroom_db"] = None
                        meta["max_short_term_lufs"] = None
                        meta["stereo_correlation"] = None
                        meta["stereo_correlation_low"] = None
                        meta["stereo_correlation_high"] = None
                        meta["lr_balance_db"] = None
                        meta["gain_reduction_db"] = None
                        meta["distortion_db"] = None
                    meta.update(
                        compute_section_event_stats(
                            st_sec, end_sec, notes, samples, clock=getattr(session, "clock", None)
                        )
                    )
                    sec_stats.append(meta)

            bus_stats_map = backend.bus_stats() if hasattr(backend, "bus_stats") else {}
            backend_stem_stats_list: List[Dict[str, Any]] = (
                backend.stem_stats(
                    bus_stems=True,
                    extra_sources=list(getattr(session, "thread_names", [])),
                )
                if hasattr(backend, "stem_stats")
                else []
            )
            backend_stem_stats_map: Dict[str, Dict[str, Any]] = {
                st["source"]: st
                for st in backend_stem_stats_list
                if isinstance(st, dict) and st.get("source")
            }
            shared_nl_map = getattr(backend, "_shared_nonlinear_fx_by_stem", {}) or {}

            def _apply_pre_downmix_stem_corr(entry: Dict[str, Any], src: str) -> None:
                if eff_channels != 1:
                    return
                src_st = backend_stem_stats_map.get(src)
                if isinstance(src_st, dict):
                    for ck in ("stereo_correlation", "stereo_correlation_low", "stereo_correlation_high"):
                        if ck in src_st:
                            entry[ck] = src_st[ck]

            def _annotate_stem_shared_nl(entry: Dict[str, Any], src: str) -> None:
                if src in shared_nl_map:
                    fx_list = list(shared_nl_map[src])
                    entry["shared_nonlinear_fx"] = fx_list
                    fx_str = ", ".join(f"fx('{fn}')" for fn in fx_list)
                    entry["note"] = (
                        f"passes through shared nonlinear {fx_str}; "
                        f"stem lacks intermodulation between parts, so listen to the mix"
                    )

            def _silent_stem_entry(src: str) -> Dict[str, Any]:
                entry = {
                    "source": src,
                    "path": None,
                    "silent": True,
                    "peak": 0.0,
                    "peak_db": -120.0,
                    "true_peak_db": -120.0,
                    "rms_db": -120.0,
                    "lufs": None,
                    "centroid_hz": 0.0,
                    "crest_db": 0.0,
                    "spectrum_db": empty_spectrum_db(),
                    "loudness_range_lu": 0.0,
                    "climax_headroom_db": 0.0,
                    "max_short_term_lufs": None,
                    "stereo_correlation": 1.0,
                    "stereo_correlation_low": 1.0,
                    "stereo_correlation_high": 1.0,
                    "lr_balance_db": 0.0,
                }
                _apply_pre_downmix_stem_corr(entry, src)
                if src.startswith("stem_"):
                    b_info = bus_stats_map.get(src[5:]) if isinstance(bus_stats_map, dict) else None
                    entry["gain_reduction_db"] = (
                        b_info["gain_reduction_db"]
                        if isinstance(b_info, dict) and "gain_reduction_db" in b_info
                        else {"max": 0.0, "mean": 0.0}
                    )
                    entry["distortion_db"] = (
                        b_info["distortion_db"]
                        if isinstance(b_info, dict) and "distortion_db" in b_info
                        else {"max": -120.0, "mean": -120.0}
                    )
                _annotate_stem_shared_nl(entry, src)
                return entry

            stems_entries = []
            if self.stems_dir and supports_stem_targets:
                for source, path in stem_targets.items():
                    if os.path.exists(path):
                        analysis = analyze_wav(path, lufs=self.lufs)
                        if analysis.get("peak", 0.0) == 0.0:
                            try:
                                os.remove(path)
                            except OSError:
                                pass
                            stems_entries.append(_silent_stem_entry(source))
                        else:
                            entry = {
                                "source": source,
                                "path": os.path.abspath(path),
                                "silent": False,
                            }
                            entry.update({k: v for k, v in analysis.items() if k != "duration_seconds"})
                            _apply_pre_downmix_stem_corr(entry, source)
                            if source.startswith("stem_"):
                                b_info = bus_stats_map.get(source[5:]) if isinstance(bus_stats_map, dict) else None
                                entry["gain_reduction_db"] = (
                                    b_info["gain_reduction_db"]
                                    if isinstance(b_info, dict) and "gain_reduction_db" in b_info
                                    else {"max": 0.0, "mean": 0.0}
                                )
                                entry["distortion_db"] = (
                                    b_info["distortion_db"]
                                    if isinstance(b_info, dict) and "distortion_db" in b_info
                                    else {"max": -120.0, "mean": -120.0}
                                )
                            _annotate_stem_shared_nl(entry, source)
                            stems_entries.append(entry)
                    else:
                        stems_entries.append(_silent_stem_entry(source))

            if self.stems_dir and not supports_stem_targets and hasattr(backend, "render_stem"):
                # fallback for backends that don't support single-pass stem_targets
                raw_sources = backend.stem_sources(bus_stems=self.bus_stems) if hasattr(backend, "stem_sources") else []
                for source in sorted(set(raw_sources) | set(getattr(session, "thread_names", []))):
                    path = os.path.join(stem_dir, f"{source}.wav")
                    if not os.path.exists(path):
                        try:
                            backend.render_stem(
                                path,
                                source,
                                min_seconds=stats["duration_seconds"],
                                from_seconds=from_sec,
                                to_seconds=to_sec,
                                on_progress=on_prog,
                            )
                        except TypeError:
                            backend.render_stem(path, source, min_seconds=stats["duration_seconds"])
                    if os.path.exists(path):
                        analysis = analyze_wav(path, lufs=self.lufs)
                        if analysis.get("peak", 0.0) == 0.0:
                            try:
                                os.remove(path)
                            except OSError:
                                pass
                            stems_entries.append(_silent_stem_entry(source))
                        else:
                            entry = {
                                "source": source,
                                "path": os.path.abspath(path),
                                "silent": False,
                            }
                            entry.update({k: v for k, v in analysis.items() if k != "duration_seconds"})
                            _apply_pre_downmix_stem_corr(entry, source)
                            if source.startswith("stem_"):
                                b_info = bus_stats_map.get(source[5:]) if isinstance(bus_stats_map, dict) else None
                                entry["gain_reduction_db"] = (
                                    b_info["gain_reduction_db"]
                                    if isinstance(b_info, dict) and "gain_reduction_db" in b_info
                                    else {"max": 0.0, "mean": 0.0}
                                )
                                entry["distortion_db"] = (
                                    b_info["distortion_db"]
                                    if isinstance(b_info, dict) and "distortion_db" in b_info
                                    else {"max": -120.0, "mean": -120.0}
                                )
                            _annotate_stem_shared_nl(entry, source)
                            stems_entries.append(entry)
                    else:
                        stems_entries.append(_silent_stem_entry(source))

            start_bpm = getattr(session.clock, "start_bpm", session.clock.bpm)
            bpm_range = list(getattr(session.clock, "bpm_range", (start_bpm, start_bpm)))
            full_timeline_sec = getattr(session, "timeline_seconds", None)
            if full_timeline_sec is None:
                clock_end = getattr(session.clock, "logical_seconds", 0.0) if getattr(session, "clock", None) is not None else 0.0
                if callable(clock_end):
                    clock_end = clock_end()
                sec_end = max(
                    (float(s.get("_end_seconds", s.get("end_seconds", 0.0)) or 0.0) for s in getattr(session, "sections", [])),
                    default=0.0,
                )
                full_timeline_sec = max(float(clock_end or 0.0), sec_end, 0.0)
            else:
                full_timeline_sec = float(full_timeline_sec)
            is_win_render = (
                self.section is not None
                or self.from_beat is not None
                or self.to_beat is not None
                or self.from_seconds is not None
                or self.to_seconds is not None
            )
            if is_win_render:
                if to_sec is not None:
                    timeline_end = max(0.0, float(to_sec) - float(from_sec))
                else:
                    timeline_end = max(0.0, full_timeline_sec - float(from_sec))
            else:
                timeline_end = full_timeline_sec

            fx_nodes = getattr(backend, "_fx_nodes", None) or getattr(backend, "fx_nodes", {})
            est_full_dur = (
                float(backend.duration_seconds)
                if hasattr(backend, "duration_seconds")
                else float(stats["duration_seconds"])
            )
            est_render_sec = estimate_render_time(
                notes,
                samples,
                list(fx_nodes.values()),
                est_full_dur,
                bus_parent_bus=getattr(backend, "_bus_parent_bus", None),
                bus_send_levels=getattr(backend, "_bus_send_levels", None),
                bus_send_parent=getattr(backend, "_bus_send_parent", None),
                bus_parents=getattr(backend, "_bus_parents", None),
                sections=getattr(session, "sections", None),
                from_seconds=float(from_sec) if is_win_render else None,
                to_seconds=to_sec if is_win_render else None,
            )
            stats_extra: Dict[str, Any] = {}
            for k, v in stats.items():
                if k == "duration_seconds":
                    continue
                stats_extra[k] = v
                if k == "lufs" and eff_channels == 1:
                    stats_extra["lufs_note"] = MONO_LUFS_NOTE
            if eff_channels == 1:
                if hasattr(backend, "pre_downmix_stereo_correlation"):
                    stats_extra["stereo_correlation"] = backend.pre_downmix_stereo_correlation
                if hasattr(backend, "pre_downmix_stereo_correlation_low"):
                    stats_extra["stereo_correlation_low"] = backend.pre_downmix_stereo_correlation_low
                if hasattr(backend, "pre_downmix_stereo_correlation_high"):
                    stats_extra["stereo_correlation_high"] = backend.pre_downmix_stereo_correlation_high

            track: Dict[str, Any] = {
                "output": os.path.abspath(target),
                "channels": eff_channels,
                "format": self.format,
                "notes": len(notes),
                "samples": len(samples),
                "bpm": start_bpm,
                "bpm_range": bpm_range,
                **_collect_track_manifest(notes, samples, fx_nodes),
                "seed": session.seed,
                "estimated_render_seconds": est_render_sec,
                "sections": sec_stats,
                "pre_limiter_peak": pre_limiter,
                "peak_seconds": getattr(backend, "peak_seconds", None),
                "peak_beat": getattr(backend, "peak_beat", None),
                "suggested_gain_reduction_db": sugg_reduction,
                "gain_reduction_db": (
                    backend.gain_reduction_db
                    if hasattr(backend, "gain_reduction_db")
                    else {"max": 0.0, "mean": 0.0}
                ),
                "distortion_db": (
                    backend.distortion_db
                    if hasattr(backend, "distortion_db")
                    else {"max": -120.0, "mean": -120.0}
                ),
                "buses": bus_stats_map,
                "overflow_info": overflow_info,
                "threads": backend.thread_stats() if hasattr(backend, "thread_stats") else [],
                "midi": os.path.abspath(target_midi) if target_midi else None,
                "stems": stems_entries,
                "duration_seconds": stats["duration_seconds"],
                "timeline_seconds": round(timeline_end, 3),
                **stats_extra,
            }
            sc_warnings = _check_sidechain_triggers(
                getattr(backend, "_fx_nodes", {}),
                getattr(backend, "_trigger_events", notes),
                getattr(backend, "_trigger_sample_events", samples),
            )
            tl_warnings = _check_target_length(
                session,
                getattr(backend, "_trigger_events", notes),
            )
            if hasattr(session, "warnings"):
                for msg in sc_warnings:
                    if msg not in session.warnings:
                        session.warnings.append(msg)
                for msg in tl_warnings:
                    if msg not in session.warnings:
                        session.warnings.append(msg)
                for msg in getattr(backend, "distortion_warnings", ()):
                    if msg not in session.warnings:
                        session.warnings.append(msg)
            all_stems_for_health: List[Dict[str, Any]] = list(stems_entries)
            if backend_stem_stats_list:
                seen_sources = {s.get("source") for s in all_stems_for_health if isinstance(s, dict)}
                for st in backend_stem_stats_list:
                    if st.get("source") not in seen_sources:
                        all_stems_for_health.append(st)
                        seen_sources.add(st.get("source"))
            mix_ctx = extract_mix_health_context(
                notes,
                samples,
                getattr(backend, "_fx_nodes", None) or getattr(backend, "fx_nodes", {}),
                clock=getattr(session, "clock", None),
            )
            mix_warnings = check_mix_health_advisories(
                {
                    **track,
                    **mix_ctx,
                    "_is_excerpt": bool(is_win_render),
                    "_loud_plateau_ratio": getattr(stats, "_loud_plateau_ratio", 0.0),
                    "_pre_downmix_stereo_correlation": (
                        getattr(backend, "pre_downmix_stereo_correlation", None)
                        if eff_channels == 1
                        else None
                    ),
                },
                all_stems_for_health,
            )
            if hasattr(session, "warnings"):
                for msg in mix_warnings:
                    if msg not in session.warnings:
                        session.warnings.append(msg)
            track["warnings"] = list(session.warnings)
            stacking_info = check_section_onset_stacking(sec_stats)
            if hasattr(session, "info"):
                for msg in stacking_info:
                    if msg not in session.info:
                        session.info.append(msg)
            track["info"] = list(getattr(session, "info", []))
            is_overflow = (not math.isfinite(pre_limiter) or pre_limiter > 100.0) or (overflow_info is not None)
            if not is_overflow:
                pre_lim_sat = (
                    math.isfinite(pre_limiter)
                    and pre_limiter > 1.0
                )
                if stats["peak"] == 0.0:
                    track["warnings"].append("renders as silence")
                elif stats["peak"] >= 0.98 or pre_lim_sat:
                    if pre_limiter > 1.0:
                        track["warnings"].append(
                            f"peak {stats['peak']:.2f} (pre-limiter {pre_limiter:.2f}, suggested gain reduction: {sugg_reduction:+.1f} dB): the limiter is saturating; lower amp values"
                        )
                    else:
                        track["warnings"].append(f"peak {stats['peak']:.2f}: the limiter is saturating; lower amp values")
            self.tracks.append(track)
        finally:
            self.phase = "script"


def render_script(
    script_path: str,
    output: Optional[str] = None,
    stems_dir: Optional[str] = None,
    seed: int = 0,
    lufs: bool = True,
    progress: bool = False,
    clean: bool = False,
    from_beat: Optional[float] = None,
    to_beat: Optional[float] = None,
    from_seconds: Optional[float] = None,
    to_seconds: Optional[float] = None,
    section: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT,
    audio_timeout: Optional[float] = None,
    bus_stems: bool = False,
    midi: Optional[str] = None,
    no_midi: bool = False,
    no_backup: bool = False,
    mono: bool = False,
    channels: Optional[int] = None,
    sample_rate: Optional[int] = None,
    format: str = "pcm16",
) -> Dict[str, Any]:
    """Renders `script_path` and returns a report dict.

    Keys: `script`, `ok`, `seed`, `errors`, `warnings`, `info`, `stdout`, `tracks`. Each track has
    `output`, `channels`, `format`, `duration_seconds`, `timeline_seconds`, `peak`, `peak_db`, `true_peak_db`, `rms_db`, `lufs`,
    `centroid_hz`, `crest_db`, `sections`, `stems`, `midi` (plus `lufs_note` next to `lufs` when `channels == 1`).
    `output` overrides the WAV path given in `run_track`; without it the script's own paths are used.
    `midi` specifies a directory or file path for Type 1 SMF export (`no_midi=True` skips MIDI export).
    `no_backup=True` skips copying `script_path` into `_backups/`.
    `mono=True` forces 1-channel mono output (master and stems) summed after the soft limiter.
    `format` selects WAV sample encoding: `'pcm16'` (default, TPDF-dithered), `'pcm24'`, or `'float32'`.
    """
    if not isinstance(mono, bool):
        raise TypeError(f"mono must be a bool, got {type(mono).__name__}: {mono!r}")
    if not isinstance(bus_stems, bool):
        raise TypeError(f"bus_stems must be a bool, got {type(bus_stems).__name__}: {bus_stems!r}")
    if bus_stems and (stems_dir is None or not str(stems_dir).strip()):
        raise ValueError("--bus-stems requires --stems <DIR> (bus_stems=True requires stems_dir)")
    if from_seconds is not None:
        if isinstance(from_seconds, bool) or not isinstance(from_seconds, (int, float)):
            raise TypeError(f"from_seconds must be a finite non-negative number, got {type(from_seconds).__name__}")
        if not math.isfinite(float(from_seconds)) or float(from_seconds) < 0.0:
            raise ValueError(f"from_seconds must be >= 0.0, got {from_seconds!r}")
    if to_seconds is not None:
        if isinstance(to_seconds, bool) or not isinstance(to_seconds, (int, float)):
            raise TypeError(f"to_seconds must be a finite positive number, got {type(to_seconds).__name__}")
        if not math.isfinite(float(to_seconds)) or float(to_seconds) <= 0.0:
            raise ValueError(f"to_seconds must be > 0.0, got {to_seconds!r}")
    if from_seconds is not None and to_seconds is not None and float(to_seconds) <= float(from_seconds):
        raise ValueError(f"to_seconds ({to_seconds}) must be greater than from_seconds ({from_seconds})")
    if (from_seconds is not None or to_seconds is not None) and (
        section is not None or from_beat is not None or to_beat is not None
    ):
        raise ValueError("from_seconds/to_seconds cannot be combined with section or from_beat/to_beat")
    if channels is not None:
        if isinstance(channels, bool) or not isinstance(channels, int) or channels not in (1, 2):
            raise ValueError(f"channels must be 1 or 2, got {channels!r}")
    if sample_rate is not None:
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate < 1000:
            raise ValueError(f"sample_rate must be an integer >= 1000, got {sample_rate!r}")
    eff_format = validate_audio_format(format)
    script_path = os.path.abspath(script_path)
    report: Dict[str, Any] = {
        "script": script_path, "ok": True, "seed": seed, "errors": [], "warnings": [],
        "info": [], "stdout": "", "tracks": [], "estimated_render_seconds": 0.0,
    }
    if not os.path.isfile(script_path):
        report["ok"] = False
        report["errors"].append(
            {"type": "FileNotFoundError", "message": f"no such file: {script_path}", "line": None, "where": "script"})
        return report

    from monochord.dsl import api
    from monochord.core.samples import set_active_project_path, get_active_project_path

    project_dir = os.path.dirname(script_path)
    try:
        if output is not None:
            validate_output_path(output, project_path=project_dir)
            output = os.path.abspath(output)
        if stems_dir is not None:
            validate_output_path(stems_dir, project_path=project_dir)
            stems_dir = os.path.abspath(stems_dir)
        if midi is not None and not no_midi:
            validate_output_path(midi, project_path=project_dir)
            midi = os.path.abspath(midi)
    except ValueError as exc:
        report["ok"] = False
        report["errors"].append({
            "type": "ValueError",
            "message": str(exc),
            "line": None,
            "where": "cli",
        })
        return report

    collector = _Collector(
        output,
        stems_dir,
        lufs,
        progress=progress,
        clean=clean,
        from_beat=from_beat,
        to_beat=to_beat,
        from_seconds=from_seconds,
        to_seconds=to_seconds,
        section=section,
        bus_stems=bus_stems,
        midi=midi,
        no_midi=no_midi,
        mono=mono,
        channels=channels,
        sample_rate=sample_rate,
        format=eff_format,
    )

    top_session_holder: List[Any] = []

    def setup() -> Tuple[Any, int, Any]:
        prev_seed = api.set_default_seed(seed)
        top_sess = api.Session()
        top_session_holder.append(top_sess)
        prev_session = api.set_session(top_sess)
        prev_ctx = api.set_render_context(collector)
        return (prev_ctx, prev_seed, prev_session)

    def teardown(token: Any) -> None:
        if token is not None:
            prev_ctx, prev_seed, prev_session = token
            api.set_render_context(prev_ctx)
            api.set_default_seed(prev_seed)
            api.set_session(prev_session)

    ok, errors, stdout_str = run_script_in_thread(
        script_path,
        target_name="__monochord_render__",
        timeout=timeout,
        audio_timeout=audio_timeout,
        setup_fn=setup,
        teardown_fn=teardown,
        get_phase=lambda: collector.phase,
        get_progress=lambda: collector.latest_progress,
    )

    if collector.tracks and collector.tracks[0].get("seed") is not None:
        report["seed"] = collector.tracks[0]["seed"]
    elif top_session_holder and getattr(top_session_holder[0], "seed", None) is not None:
        report["seed"] = top_session_holder[0].seed
    report["tracks"] = collector.tracks
    report["estimated_render_seconds"] = round(
        sum(t.get("estimated_render_seconds", 0.0) for t in collector.tracks), 2
    )
    report["errors"] = errors
    report["stdout"] = stdout_str

    for t in collector.tracks:
        pre = t.get("pre_limiter_peak")
        overflow_info = t.get("overflow_info")
        is_overflow = (pre is not None and (not math.isfinite(pre) or pre > 100.0)) or (overflow_info is not None)
        if is_overflow:
            th = overflow_info.get("thread", "main") if overflow_info else "main"
            sy = overflow_info.get("synth", "unknown") if overflow_info else "unknown"
            peak_str = f"{pre:.2f}" if (pre is not None and math.isfinite(pre)) else str(pre)
            report["errors"].append({
                "type": "AudioOverflowError",
                "message": f"audio overflow (pre-limiter peak {peak_str}) in thread '{th}' using synth '{sy}'",
                "line": None,
                "where": "audio",
            })

    if not report["errors"] and not collector.tracks:
        if collector.track_count > 0:
            report["warnings"].append(
                "nothing was rendered: run_track has no output path (pass -o to render or specify a path in run_track)")
        else:
            report["warnings"].append(
                "nothing was rendered: the script has no run_track block (wrap the composition in `with run_track(...)`)")
    elif collector.warnings:
        report["warnings"].extend(collector.warnings)
    for t in collector.tracks:
        report["warnings"].extend(f"{os.path.basename(t['output'])}: {w}" for w in t["warnings"])
        report["info"].extend(t.get("info", []))
    report["ok"] = not report["errors"]
    if (
        not no_backup
        and report["ok"]
        and collector.tracks
        and all(bool(t.get("output")) and os.path.isfile(t["output"]) for t in collector.tracks)
    ):
        try:
            backup_warn = backup_script(script_path)
            if backup_warn:
                report["warnings"].append(backup_warn)
        except OSError as exc:
            suffix = "" if "--no-backup" in str(exc) else " (pass --no-backup to skip)"
            report["errors"].append({
                "type": type(exc).__name__,
                "message": f"could not back up {os.path.basename(script_path)} to _backups/: {exc}{suffix}",
                "line": None,
                "where": "render",
            })
            report["ok"] = False
    report["warnings"] = list(dict.fromkeys(report["warnings"]))
    report["info"] = list(dict.fromkeys(report["info"]))
    return report


def format_render_report(report: Dict[str, Any]) -> str:
    """Human-readable form of a `render_script` report."""
    lines = [f"monochord render: {os.path.basename(report['script'])}  {'OK' if report['ok'] else 'FAILED'}  (seed {report['seed']})"]
    for err in report["errors"]:
        loc = f"line {err['line']}" if err["line"] else err["where"]
        lines.append(f"  error: {loc}: {err['type']}: {err['message']}")
    for t in report["tracks"]:
        is_mono = t.get("channels") == 1 or bool(t.get("lufs_note"))
        mono_lufs_tag = MONO_LUFS_TEXT_SUFFIX if is_mono else ""
        lufs = f", {t['lufs']:g} LUFS{mono_lufs_tag}" if t["lufs"] is not None else ""
        bpm_range = t.get("bpm_range")
        if bpm_range and len(bpm_range) == 2 and bpm_range[0] != bpm_range[1]:
            bpm_str = f"{t['bpm']:g} bpm (range {bpm_range[0]:g}-{bpm_range[1]:g} bpm)"
        else:
            bpm_str = f"{t['bpm']:g} bpm"
        tl = t.get("timeline_seconds")
        tl_str = (
            f" (timeline {tl:.2f}s)"
            if tl is not None and abs(t["duration_seconds"] - tl) >= 0.005
            else ""
        )
        fmt_tag = f" [{t['format']}]" if t.get("format") and t["format"] != "pcm16" else ""
        lines.append(f"  wrote {t['output']}{fmt_tag}: {t['duration_seconds']:.2f}s{tl_str} at {bpm_str}, "
                     f"{t['notes']} notes, {t['samples']} samples")
        pre_info = ""
        pre = t.get("pre_limiter_peak")
        if pre is not None and (not math.isfinite(pre) or pre > 1.0):
            if not math.isfinite(pre) or pre > 100.0:
                peak_str = f"{pre:.2f}" if math.isfinite(pre) else str(pre)
                pre_info = f" (pre-limiter {peak_str}, overflow)"
            else:
                pre_info = f" (pre-limiter {pre:.2f}, gain reduction {t['suggested_gain_reduction_db']:+.1f} dB)"
        t_dist = t.get("distortion_db")
        t_dist_str = (
            f", distortion max {t_dist['max']:g} dB (mean {t_dist['mean']:g} dB)"
            if isinstance(t_dist, dict) and t_dist.get("max", -120.0) > -120.0
            else ""
        )
        tp_str = f", true peak {t['true_peak_db']:g} dBTP" if t.get("true_peak_db") is not None else ""
        lines.append(f"    peak {t['peak_db']:g} dBFS{pre_info}{tp_str}, rms {t['rms_db']:g} dB{lufs}{t_dist_str}")
        if t.get("threads"):
            for th in t["threads"]:
                th_name = th.get("thread", "thread")
                if th.get("peak_db") is not None and th.get("rms_db") is not None:
                    pk_str = f", peak {th['peak_db']:g} dBFS, rms {th['rms_db']:g} dB"
                    if th.get("centroid_hz") is not None and th.get("crest_db") is not None:
                        pk_str += f", centroid {th['centroid_hz']:.0f} Hz, crest {th['crest_db']:.1f} dB"
                else:
                    pk = th.get("peak")
                    pk_str = f", peak {pk:.2f}" if pk is not None else ""
                lines.append(
                    f"    thread {th_name}: {th.get('notes', 0)} notes, {th.get('samples', 0)} samples, "
                    f"active {th.get('first_seconds', 0.0):.2f}s-{th.get('last_seconds', 0.0):.2f}s{pk_str}"
                )
        for sec in t["sections"]:
            sec_peak = ""
            if sec.get("peak_db") is not None and sec.get("rms_db") is not None:
                s_pre = sec.get("pre_limiter_peak")
                pre_s = ""
                if s_pre is not None and (not math.isfinite(s_pre) or s_pre > 1.0):
                    p_str = f"{s_pre:.2f}" if math.isfinite(s_pre) else str(s_pre)
                    pre_s = f" (pre-limiter {p_str})"
                tp_s = f", true peak {sec['true_peak_db']:g} dBTP" if sec.get("true_peak_db") is not None else ""
                sec_mono_tag = MONO_LUFS_TEXT_SUFFIX if (is_mono or sec.get("lufs_note")) else ""
                lufs_s = f", {sec['lufs']:g} LUFS{sec_mono_tag}" if sec.get("lufs") is not None else ""
                sec_peak = f", peak {sec['peak_db']:g} dBFS{pre_s}{tp_s}, rms {sec['rms_db']:g} dB{lufs_s}"
            poly_s = ""
            if sec.get("max_polyphony") is not None and sec.get("mean_polyphony") is not None:
                poly_s = f", polyphony max {sec['max_polyphony']} (mean {sec['mean_polyphony']:g})"
                if sec.get("max_onsets_10ms") is not None:
                    poly_s += f", max 10ms onsets {sec['max_onsets_10ms']}"
            sec_gr = sec.get("gain_reduction_db")
            gr_s = (
                f", gain reduction max {sec_gr['max']:g} dB (mean {sec_gr['mean']:g} dB)"
                if isinstance(sec_gr, dict) and sec_gr.get("max", 0.0) > 0.0
                else ""
            )
            sec_dist = sec.get("distortion_db")
            dist_s = (
                f", distortion max {sec_dist['max']:g} dB (mean {sec_dist['mean']:g} dB)"
                if isinstance(sec_dist, dict) and sec_dist.get("max", -120.0) > -120.0
                else ""
            )
            lines.append(f"    section {sec['name']}: beats {sec['start_beat']:g}-{sec['end_beat']:g} "
                         f"({sec['start_seconds']:.2f}-{sec['end_seconds']:.2f}s){sec_peak}{poly_s}{gr_s}{dist_s}")
            if sec.get("threads"):
                if isinstance(sec["threads"], dict):
                    for th_name, val in sec["threads"].items():
                        if isinstance(val, dict):
                            p = f", peak {val['peak_db']:+.1f} dBFS" if "peak_db" in val else ""
                            r = f", rms {val['rms_db']:+.1f} dB" if "rms_db" in val else ""
                            lines.append(f"      thread {th_name}: {val.get('events', '')} events{p}{r}")
                        else:
                            lines.append(f"      thread {th_name}: {val} events")
                elif isinstance(sec["threads"], list):
                    for th in sec["threads"]:
                        if isinstance(th, dict):
                            lines.append(f"      thread {th.get('thread', 'unknown')}: peak {th.get('peak_db', 0.0):+.1f} dBFS, rms {th.get('rms_db', 0.0):+.1f} dB")
                        else:
                            lines.append(f"      thread {th}")
            else:
                lines.append("      (no events)")
        for b_name, b_info in (t.get("buses") or {}).items():
            if isinstance(b_info, dict):
                b_gr = b_info.get("gain_reduction_db")
                b_dist = b_info.get("distortion_db")
                has_gr = isinstance(b_gr, dict) and b_gr.get("max", 0.0) > 0.0
                has_dist = isinstance(b_dist, dict) and b_dist.get("max", -120.0) > -120.0
                if has_gr or has_dist:
                    b_parts = [
                        f"peak {b_info.get('peak_db', -120.0):g} dBFS",
                        f"rms {b_info.get('rms_db', -120.0):g} dB",
                    ]
                    if has_gr:
                        b_parts.append(f"gain reduction max {b_gr['max']:g} dB (mean {b_gr['mean']:g} dB)")
                    if has_dist:
                        b_parts.append(f"distortion max {b_dist['max']:g} dB (mean {b_dist['mean']:g} dB)")
                    lines.append(f"    bus {b_name}: " + ", ".join(b_parts))
        for st in t["stems"]:
            note_s = f" [{st['note']}]" if st.get("note") else ""
            if st.get("silent"):
                lines.append(f"    stem {st['source']}: (silent){note_s}")
            else:
                timbre = ""
                if st.get("centroid_hz") is not None and st.get("crest_db") is not None:
                    timbre = f", centroid {st['centroid_hz']:.0f} Hz, crest {st['crest_db']:.1f} dB"
                lines.append(f"    stem {st['source']}: {st['path']} (peak {st['peak_db']:g} dBFS{timbre}){note_s}")
        if t.get("midi"):
            lines.append(f"    midi: {t['midi']}")
    for w in report["warnings"]:
        lines.append(f"  warning: {w}")
    for i in report.get("info", []):
        lines.append(f"  info: {i}")
    if report["stdout"].strip():
        lines.append("  script output:")
        lines.extend("    " + l for l in report["stdout"].rstrip().splitlines())
    return "\n".join(lines)
