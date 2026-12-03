"""Shared script runner for `monochord check` and `monochord render`.

Ensures consistent timeout behavior, thread isolation, stdout redirection,
and uniform error formatting across both dry-run analysis and rendering.
"""

import contextlib
import ctypes
import io
import os
import re
import sys
import threading
import time
import traceback
import types
from typing import Any, Callable, Dict, List, Optional, Tuple

from monochord.core.samples import get_active_project_path, set_active_project_path

DEFAULT_TIMEOUT = 60.0
_STDOUT_LIMIT = 4000

_SUBMODULE_SUGGESTIONS: Dict[str, str] = {
    # monochord.theory
    "ToneRow": "monochord.theory",
    "scale_degree": "monochord.theory",
    "degree_shift": "monochord.theory",
    "register_scale": "monochord.theory",
    "tuplet": "monochord.theory",
    "play_tuplet": "monochord.theory",
    # monochord.core.midi
    "read_midi": "monochord.core.midi",
    "write_midi": "monochord.core.midi",
    # monochord.project
    "Project": "monochord.project",
}

_NAME_SUGGESTIONS: Dict[str, str] = {
    "note": "use note_to_midi('C4') (or pass note strings like 'C4' directly to play(), chord(), scale())",
    "live_loop": "use @in_thread with a 'for' or 'while' loop and sleep(...)",
    "with_fx": "use 'with fx(\"reverb\", ...):'",
    "with_groove": "use 'with groove(...):' or 'use_groove(...)'",
    "with_tempo_map": "use 'with tempo_map([...]):' or 'use_tempo_map([...])'",
    "with_dynamics": "use 'with dynamics([...]):' or 'use_dynamics([...])'",
    "clear_groove": "use 'use_groove(None)'",
    "clear_tempo_map": "use 'use_tempo_map(None)'",
    "clear_dynamics": "use 'use_dynamics(None)'",
    "play_pattern_timed": "use Voice(...).play_line([(note, dur), ...]) or a 'for' loop with play(n); sleep(d)",
    "use_seed": "use 'use_random_seed(seed)'",
    "midi": "use 'from monochord.core.midi import read_midi' or 'play_midi(path)'",
    "get_current_clock": "use 'get_clock()'",
    "load_sample": "use 'sample_duration(name)' or 'sample(name)'",
    "set_fx": "use 'with fx(name, ...):'",
    "RAGAS": "use scale(root, name) with raga names ('bhairav', 'marwa', 'purvi', 'todi', 'yaman')",
    "MAQAMAT": "use scale(root, name) with maqam names ('bayati', 'hijaz', 'nikriz', 'rast', 'saba')",
    "tuplet_sleep": "use 'sleep(in_beats / divisions)'",
    "CHORD_INTERVALS": "run 'monochord api --json' for the chord list, or use chord(root, name)",
    "SCALE_INTERVALS": "run 'monochord api --json' for the scale list, or use scale(root, name)",
    "sidechain": "use 'with fx(\"sidechain\", trigger=..., duck_db=..., attack=..., release=...):'",
    "automate": "pass a [(beat, value), ...] breakpoint list directly to play(..., amp=..., cutoff=..., pan=...)",
    "sweep": "pass a [(beat, value), ...] breakpoint list directly to play(...)",
    "Sweep": "pass a [(beat, value), ...] breakpoint list directly to play(...)",
    "lfo": "pass a [(beat, value), ...] breakpoint list or use fx('flanger') / fx('slicer')",
    "LFO": "pass a [(beat, value), ...] breakpoint list or use fx('flanger') / fx('slicer')",
    "riser": "use play('C4', synth='pink_noise', attack=3.8, release=0.2, cutoff=[(0, 250), (4, 8000)], res=0.5, amp=0.2)",
    "sub_drop": "use play_hz([(0, 120), (2, 30)], synth='sine', attack=0.005, release=2.0, amp=0.5)",
    "noise": "use play('C4', synth='pink_noise', sustain=..., release=..., cutoff=[(0, 250), (4, 8000)], amp=0.2)",
    "breath": "use play('C4', synth='noise', attack=0.1, sustain=0.05, release=0.1, cutoff=3200, amp=0.08) or Voice.phrase(..., breath=True)",
}


class _Aborted(BaseException):
    """Raised inside a runaway script thread once execution has timed out."""


def _abort_thread(thread: threading.Thread, grace: float = 2.0) -> bool:
    """Best-effort stop of a Python thread stuck in user code; returns True if it ended.

    Raises `_Aborted` in the thread (delivered at its next bytecode), so pure-Python
    infinite loops end. A thread blocked inside a C call stops when that call returns.
    """
    if thread.ident is not None:
        ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_ulong(thread.ident),
            ctypes.py_object(_Aborted),
        )
    thread.join(grace)
    return not thread.is_alive()


def _error_info(exc: BaseException, script_path: str, where: str = "script") -> Dict[str, Any]:
    """Describes an exception with the line in the user's script where it happened."""
    where = getattr(exc, "where", where)
    line: Optional[int] = None
    if where != "cli":
        if isinstance(exc, SyntaxError) and exc.filename == script_path:
            line = exc.lineno
        else:
            for frame in traceback.extract_tb(exc.__traceback__):
                if frame.filename == script_path:
                    line = frame.lineno
    else:
        line = getattr(exc, "line", None)
    msg = str(exc)
    if isinstance(exc, NameError):
        var_name = getattr(exc, "name", None)
        if not var_name:
            m = re.search(r"name '([^']+)' is not defined", msg)
            if m:
                var_name = m.group(1)
        if var_name and var_name in _SUBMODULE_SUGGESTIONS:
            module = _SUBMODULE_SUGGESTIONS[var_name]
            msg += f"; import it with 'from {module} import {var_name}'"
        elif var_name and var_name in _NAME_SUGGESTIONS:
            msg += f"; {_NAME_SUGGESTIONS[var_name]}"
    notes = getattr(exc, "__notes__", None)
    if notes:
        msg += " (" + "; ".join(notes) + ")"
    return {
        "type": type(exc).__name__,
        "message": msg,
        "line": line,
        "where": where,
    }


def run_script_in_thread(
    script_path: str,
    target_name: str = "__monochord__",
    timeout: float = DEFAULT_TIMEOUT,
    audio_timeout: Optional[float] = None,
    setup_fn: Optional[Callable[[], Any]] = None,
    teardown_fn: Optional[Callable[[Any], None]] = None,
    get_phase: Optional[Callable[[], str]] = None,
    get_progress: Optional[Callable[[], Optional[float]]] = None,
    on_complete: Optional[Callable[[], None]] = None,
) -> Tuple[bool, List[Dict[str, Any]], str]:
    """Runs a script in an isolated thread with timeout, stdout redirection, and clean error handling.

    Returns:
        (ok, errors, stdout)
    """
    from monochord.dsl import api

    script_path = os.path.abspath(script_path)
    if not os.path.isfile(script_path):
        return (
            False,
            [_error_info(FileNotFoundError(f"no such file: {script_path}"), script_path)],
            "",
        )

    if not script_path.endswith(".py"):
        filename = os.path.basename(script_path)
        err = ValueError(f"expected a Python script, got '{filename}'")
        err.where = "cli"
        return (
            False,
            [_error_info(err, script_path, where="cli")],
            "",
        )

    try:
        with open(script_path, "r", encoding="utf-8") as f:
            code_str = f.read()
    except (UnicodeDecodeError, UnicodeError):
        filename = os.path.basename(script_path)
        err = ValueError(f"expected a Python script, got '{filename}'")
        err.where = "cli"
        return (
            False,
            [_error_info(err, script_path, where="cli")],
            "",
        )
    except OSError as exc:
        return (
            False,
            [_error_info(exc, script_path)],
            "",
        )

    stdout = io.StringIO()
    errors: List[Dict[str, Any]] = []

    script_dir = os.path.dirname(script_path)
    parent_dir = os.path.dirname(script_dir) if script_dir else ""
    added_parent = False
    if (
        parent_dir
        and parent_dir != script_dir
        and os.path.isfile(os.path.join(parent_dir, "palette.py"))
        and parent_dir not in sys.path
    ):
        sys.path.insert(0, parent_dir)
        added_parent = True
    added_path = script_dir not in sys.path
    if added_path:
        sys.path.insert(0, script_dir)
    cached_palette = sys.modules.get("palette")
    if cached_palette is not None:
        pal_file = os.path.abspath(getattr(cached_palette, "__file__", "") or "")
        if os.path.dirname(pal_file) not in (script_dir, parent_dir):
            sys.modules.pop("palette", None)
    prev_cwd = os.getcwd()
    prev_proj = get_active_project_path()

    context_token = setup_fn() if setup_fn is not None else None
    set_active_project_path(script_dir)
    parent_session = api.get_session()
    prev_mod = sys.modules.get(target_name)
    temp_mod = types.ModuleType(target_name)
    temp_mod.__file__ = script_path

    def work() -> None:
        if parent_session is not None:
            api.set_session(parent_session)
        set_active_project_path(script_dir)
        try:
            code = compile(code_str, script_path, "exec")
            with contextlib.redirect_stdout(stdout):
                exec(code, temp_mod.__dict__)  # noqa: S102
        except BaseException as exc:  # noqa: BLE001
            if isinstance(exc, (KeyboardInterrupt, _Aborted)):
                return
            if isinstance(exc, SystemExit) and not exc.code:
                return
            errors.append(_error_info(exc, script_path))
        finally:
            api._clear_thread_context()

    try:
        sys.modules[target_name] = temp_mod
        if script_dir:
            os.chdir(script_dir)
        worker_thread = threading.Thread(target=work, name=f"monochord-{target_name.strip('_')}", daemon=True)
        worker_thread.start()

        last_tick = time.monotonic()
        script_elapsed = 0.0
        audio_elapsed = 0.0
        timed_out = False
        timeout_phase = "script"

        while worker_thread.is_alive():
            now = time.monotonic()
            dt = now - last_tick
            last_tick = now
            current_phase = get_phase() if get_phase is not None else "script"
            if current_phase == "script":
                script_elapsed += dt
                if timeout is not None and timeout > 0 and script_elapsed >= timeout:
                    timed_out = True
                    timeout_phase = "script"
                    break
            else:
                audio_elapsed += dt
                if audio_timeout is not None and audio_timeout > 0 and audio_elapsed >= audio_timeout:
                    timed_out = True
                    timeout_phase = current_phase
                    break
            worker_thread.join(0.05)

        if worker_thread.is_alive() and timed_out:
            stopped = _abort_thread(worker_thread)
            prog = get_progress() if get_progress is not None else None
            prog_str = ""
            if prog is not None:
                pct = int(round(prog)) if prog > 1.0 else int(round(prog * 100))
                prog_str = f" at {pct} %"

            if timeout_phase == "script":
                msg = (
                    f"script still running after {timeout:g}s (infinite loop, or real-time waits?)"
                    + ("" if stopped else "; it could not be stopped and is still running")
                )
                where = "script"
            elif timeout_phase == "audio analysis":
                eff = audio_timeout if audio_timeout is not None else timeout
                msg = (
                    f"audio analysis{prog_str} timed out after {eff:g}s (use 'monochord check --no-audio' or pass '--audio-timeout <sec>')"
                    + ("" if stopped else "; rendering thread could not be stopped")
                )
                where = "audio analysis"
            elif timeout_phase in ("audio", "audio rendering"):
                eff = audio_timeout if audio_timeout is not None else timeout
                phase_name = "audio rendering" if timeout_phase == "audio rendering" else "audio"
                msg = (
                    f"{phase_name}{prog_str} timed out after {eff:g} s; pass --audio-timeout=N to extend"
                    + ("" if stopped else "; rendering thread could not be stopped")
                )
                where = phase_name
            else:
                eff = audio_timeout if audio_timeout is not None else timeout
                msg = (
                    f"{timeout_phase}{prog_str} timed out after {eff:g}s (pass '--audio-timeout <sec>')"
                    + ("" if stopped else "; rendering thread could not be stopped")
                )
                where = timeout_phase

            errors.append({
                "type": "Timeout",
                "message": msg,
                "line": None,
                "where": where,
            })
        else:
            if not worker_thread.is_alive() and on_complete is not None and not errors:
                on_complete()
    finally:
        if prev_mod is None:
            sys.modules.pop(target_name, None)
        else:
            sys.modules[target_name] = prev_mod
        try:
            os.chdir(prev_cwd)
        except OSError:
            pass
        if teardown_fn is not None:
            teardown_fn(context_token)
        set_active_project_path(prev_proj)
        api._clear_thread_context()
        if added_path and script_dir in sys.path:
            sys.path.remove(script_dir)
        if added_parent and parent_dir in sys.path:
            sys.path.remove(parent_dir)
        try:
            from monochord.backend.native.engine import _cleanup_active_temp_files
            _cleanup_active_temp_files()
        except Exception:
            pass

    out = stdout.getvalue()
    truncated_stdout = out if len(out) <= _STDOUT_LIMIT else out[:_STDOUT_LIMIT] + "\n[truncated]"
    return len(errors) == 0, errors, truncated_stdout
