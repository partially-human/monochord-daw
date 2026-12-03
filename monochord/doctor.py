"""Diagnostics and environment health checks for Monochord (`monochord doctor`)."""

import os
import shutil
import sys
from typing import Any, Dict


def run_doctor(project_dir: str = ".") -> Dict[str, Any]:
    """Inspects environment, dependencies, audio backends, and project health."""
    from monochord import __version__

    try:
        import numpy as _real_np
        has_np = True
        np_version = getattr(_real_np, "__version__", None)
    except ImportError:
        has_np = False
        np_version = None

    vectorized = has_np

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 9)

    pw_play = bool(shutil.which("pw-play"))
    pw_cat = bool(shutil.which("pw-cat"))
    aplay = bool(shutil.which("aplay"))
    paplay = bool(shutil.which("paplay"))
    ffplay = bool(shutil.which("ffplay"))

    file_ok = pw_play or aplay or paplay or ffplay
    stream_ok = pw_cat or aplay or paplay

    ffmpeg = bool(shutil.which("ffmpeg"))
    sox = bool(shutil.which("sox"))

    import ctypes
    import ctypes.util

    def _has_shared_lib(name: str, sonames: tuple) -> bool:
        if ctypes.util.find_library(name):
            return True
        for so in sonames:
            try:
                ctypes.CDLL(so)
                return True
            except OSError:
                continue
        return False

    gui_libs = {
        "sdl2": _has_shared_lib("SDL2-2.0", ("libSDL2-2.0.so.0", "libSDL2.so")),
        "cairo": _has_shared_lib("cairo", ("libcairo.so.2", "libcairo.so")),
        "pango": _has_shared_lib("pango-1.0", ("libpango-1.0.so.0", "libpango-1.0.so")),
        "pangocairo": _has_shared_lib("pangocairo-1.0", ("libpangocairo-1.0.so.0", "libpangocairo-1.0.so")),
        "gobject": _has_shared_lib("gobject-2.0", ("libgobject-2.0.so.0", "libgobject-2.0.so")),
    }
    gui_ok = all(gui_libs.values())

    proj_abs = os.path.abspath(project_dir)
    is_project = os.path.isfile(os.path.join(proj_abs, "song.py")) or os.path.isdir(
        os.path.join(proj_abs, "samples")
    )
    samples_count = 0
    samples_dir = os.path.join(proj_abs, "samples")
    if os.path.isdir(samples_dir):
        for root, _, files in os.walk(samples_dir):
            samples_count += sum(1 for f in files if f.lower().endswith((".wav", ".aif", ".aiff", ".flac")))

    return {
        "version": __version__,
        "python": {
            "version": py_ver,
            "compatible": py_ok,
            "executable": sys.executable,
        },
        "numpy": {
            "installed": has_np,
            "version": np_version,
            "vectorized": vectorized,
            "status": "installed" if has_np else "not installed",
        },
        "audio_players": {
            "pw_play": pw_play,
            "pw_cat": pw_cat,
            "aplay": aplay,
            "paplay": paplay,
            "ffplay": ffplay,
            "file_playback": file_ok,
            "pcm_streaming": stream_ok,
        },
        "tools": {
            "ffmpeg": ffmpeg,
            "sox": sox,
        },
        "player_gui": {
            **gui_libs,
            "available": gui_ok,
        },
        "project": {
            "path": proj_abs,
            "is_project": is_project,
            "samples_count": samples_count,
        },
    }


def format_doctor(data: Dict[str, Any]) -> str:
    """Formats the diagnostic report into a readable string."""
    lines = []
    lines.append(f"Monochord Doctor: System Health & Diagnostics (v{data['version']})")
    lines.append("=" * 60)

    # Python
    py = data["python"]
    py_status = "OK" if py["compatible"] else "WARNING: Monochord requires Python >= 3.9"
    lines.append(f"Python:       {py['version']} ({py_status})")
    lines.append(f"  Executable: {py['executable']}")

    # NumPy
    np_info = data["numpy"]
    if np_info["installed"]:
        lines.append(f"NumPy:        Installed (v{np_info['version']}, vectorized speedup active)")
    else:
        lines.append(
            "NumPy:        Not installed (run `pip install numpy`)"
        )

    # Audio Playback
    ap = data["audio_players"]
    if ap["file_playback"] or ap["pcm_streaming"]:
        backends = []
        if ap["pw_play"] or ap["pw_cat"]:
            backends.append("PipeWire")
        if ap["aplay"]:
            backends.append("ALSA")
        if ap["paplay"]:
            backends.append("PulseAudio")
        if ap["ffplay"]:
            backends.append("FFplay")
        lines.append(f"Audio Output: Available via {', '.join(backends)}")
        lines.append(f"  File player:    {'OK' if ap['file_playback'] else 'Not found'}")
        lines.append(f"  Live streaming: {'OK' if ap['pcm_streaming'] else 'Not found'}")
    else:
        lines.append("Audio Output: No hardware player found (pw-play, aplay, paplay, ffplay missing; offline rendering only)")

    # Optional Tools
    tools = data["tools"]
    avail_tools = [k for k, v in tools.items() if v]
    missing_tools = [k for k, v in tools.items() if not v]
    lines.append(f"DSP Tools:    Available: {', '.join(avail_tools) if avail_tools else 'none'}; Missing: {', '.join(missing_tools)}")

    # Project Info
    proj = data["project"]
    if proj["is_project"]:
        lines.append(f"Project:      {proj['path']} ({proj['samples_count']} samples found)")
    else:
        lines.append(f"Project:      Not inside a Monochord project folder ({proj['path']})")

    return "\n".join(lines)
