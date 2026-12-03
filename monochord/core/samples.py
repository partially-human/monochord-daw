"""Audio sample loading, caching, and management.

Provides WAV file decoding into normalized floating-point buffers, directory search,
bundled sample resolution, and thread-safe caching.
"""

from collections import OrderedDict
import difflib
import json
import math
import os
import re
import struct
import sys
import threading
import wave
from array import array
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from monochord.core.notes import _strip_colon, midi_to_note, note_to_midi

# Session provider hook to isolate sample directories and cache per session
_SESSION_PROVIDER: Optional[Callable[[], Any]] = None

def set_session_provider(provider: Optional[Callable[[], Any]]) -> None:
    """Sets callback returning active session for sample caching and directory isolation."""
    global _SESSION_PROVIDER
    _SESSION_PROVIDER = provider

# Active project path hook for sample resolution
_ACTIVE_PROJECT_PATH: Optional[str] = None
_PROJECT_LOCK = threading.Lock()
_PROJECT_LOCAL = threading.local()


def set_active_project_path(path: Optional[str]) -> None:
    """Sets or clears the active project directory for sample and asset resolution."""
    norm = os.path.abspath(path) if path else None
    _PROJECT_LOCAL.active_project_path = norm
    if _SESSION_PROVIDER is not None:
        try:
            sess = _SESSION_PROVIDER()
            if sess is not None and hasattr(sess, "project_path"):
                sess.project_path = norm
        except Exception:
            pass
    global _ACTIVE_PROJECT_PATH
    with _PROJECT_LOCK:
        _ACTIVE_PROJECT_PATH = norm


def get_active_project_path() -> Optional[str]:
    """Returns the active project directory, if set."""
    if _SESSION_PROVIDER is not None:
        try:
            sess = _SESSION_PROVIDER()
            if sess is not None and getattr(sess, "project_path", None) is not None:
                return sess.project_path
        except Exception:
            pass
    p = getattr(_PROJECT_LOCAL, "active_project_path", None)
    if p is not None:
        return p
    with _PROJECT_LOCK:
        return _ACTIVE_PROJECT_PATH


# Directories searched for samples when a bare name or symbol is requested
_SAMPLE_DIRS: List[str] = []
_SAMPLE_DIRS_LOCK = threading.Lock()

# Thread-safe in-memory cache of decoded SampleBuffer objects
# Process-wide LRU cache keyed by (abspath, mtime_ns, size) bounded by total bytes,
# plus per-session cache map for session isolation.
_SAMPLE_CACHE: Dict[str, Tuple[Tuple[str, int, int], "SampleBuffer"]] = {}
_PCM_CACHE: "OrderedDict[Tuple[str, int, int], SampleBuffer]" = OrderedDict()
_PCM_CACHE_BYTES: int = 0
_PCM_CACHE_MAX_BYTES: int = 512 * 1024 * 1024  # 512 MB default LRU bound
_CACHE_LOCK = threading.RLock()


def get_sample_cache_bytes() -> int:
    """Returns total bytes currently held in the process-wide decoded sample LRU cache."""
    with _CACHE_LOCK:
        return _PCM_CACHE_BYTES


def get_sample_cache_max_bytes() -> int:
    """Returns the byte limit for the process-wide decoded sample LRU cache."""
    with _CACHE_LOCK:
        return _PCM_CACHE_MAX_BYTES


def set_sample_cache_max_bytes(max_bytes: int) -> int:
    """Sets the byte limit for the process-wide decoded sample LRU cache and evicts oldest entries if needed."""
    global _PCM_CACHE_MAX_BYTES, _PCM_CACHE_BYTES
    limit = max(0, int(max_bytes))
    with _CACHE_LOCK:
        prev = _PCM_CACHE_MAX_BYTES
        _PCM_CACHE_MAX_BYTES = limit
        while _PCM_CACHE and _PCM_CACHE_BYTES > _PCM_CACHE_MAX_BYTES:
            _, evicted = _PCM_CACHE.popitem(last=False)
            _PCM_CACHE_BYTES = max(0, _PCM_CACHE_BYTES - evicted.nbytes)
        return prev


def _get_active_cache() -> Dict[str, Tuple[Tuple[str, int, int], "SampleBuffer"]]:
    if _SESSION_PROVIDER is not None:
        try:
            sess = _SESSION_PROVIDER()
            if sess is not None and hasattr(sess, "sample_cache") and sess.sample_cache is not None:
                return sess.sample_cache
        except Exception:
            pass
    return _SAMPLE_CACHE


def _get_active_instrument_cache() -> Optional[Dict[Any, Any]]:
    if _SESSION_PROVIDER is not None:
        try:
            sess = _SESSION_PROVIDER()
            if sess is not None and hasattr(sess, "instrument_cache") and sess.instrument_cache is not None:
                return sess.instrument_cache
        except Exception:
            pass
    return None

# Bundled sample names and supported aliases (canonical bundled names plus 'hat' -> 'hat_closed')
SAMPLE_ALIASES: Dict[str, str] = {
    "loop_amen": "loop_amen",
    "loop_breakbeat": "loop_breakbeat",
    "kick": "kick",
    "snare": "snare",
    "hat": "hat_closed",
    "hat_closed": "hat_closed",
    "hat_open": "hat_open",
    "clap": "clap",
    "cymbal": "cymbal",
    "tom": "tom",
    "cowbell": "cowbell",
}


def add_sample_dir(path: str) -> None:
    """Adds a directory to the front of the sample search path."""
    norm = os.path.abspath(path)
    if _SESSION_PROVIDER is not None:
        try:
            sess = _SESSION_PROVIDER()
            if sess is not None and hasattr(sess, "sample_dirs") and sess.sample_dirs is not None:
                if norm not in sess.sample_dirs:
                    sess.sample_dirs.insert(0, norm)
                return
        except Exception:
            pass
    with _SAMPLE_DIRS_LOCK:
        if norm not in _SAMPLE_DIRS:
            _SAMPLE_DIRS.insert(0, norm)


def set_sample_dir(path: str) -> None:
    """Sets a single directory as the primary custom sample search directory."""
    norm = os.path.abspath(path)
    if _SESSION_PROVIDER is not None:
        try:
            sess = _SESSION_PROVIDER()
            if sess is not None and hasattr(sess, "sample_dirs") and sess.sample_dirs is not None:
                sess.sample_dirs.clear()
                sess.sample_dirs.append(norm)
                return
        except Exception:
            pass
    with _SAMPLE_DIRS_LOCK:
        _SAMPLE_DIRS.clear()
        _SAMPLE_DIRS.append(norm)


def get_sample_dirs() -> List[str]:
    """Returns a list of all configured sample directories."""
    if _SESSION_PROVIDER is not None:
        try:
            sess = _SESSION_PROVIDER()
            if sess is not None and hasattr(sess, "sample_dirs") and sess.sample_dirs is not None:
                return list(sess.sample_dirs)
        except Exception:
            pass
    with _SAMPLE_DIRS_LOCK:
        return list(_SAMPLE_DIRS)


def _bundled_samples_dirs() -> List[str]:
    """Returns the bundled sample directories within the package."""
    dirs: List[str] = []
    # 1. Inside installed monochord package: monochord/samples
    pkg_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "samples")
    if os.path.isdir(pkg_dir):
        dirs.append(os.path.abspath(pkg_dir))

    # 2. Current working directory ./samples
    cwd_samples = os.path.abspath("samples")
    if os.path.isdir(cwd_samples) and cwd_samples not in dirs:
        dirs.append(cwd_samples)

    return dirs


def _bundled_sample_names() -> List[str]:
    """Returns sorted canonical bundled sample names shipped with Monochord."""
    pkg_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "samples")
    if os.path.isdir(pkg_dir):
        names = sorted({f[:-4] for f in os.listdir(pkg_dir) if f.lower().endswith(".wav")})
        if names:
            return names
    return sorted(set(SAMPLE_ALIASES.values()))


def resolve_sample_path(name: str) -> str:
    """Resolves a sample name, symbol, or filepath to an absolute audio file path.

    Handles:
    - Active project directory and subdirectories (samples/, audio/)
    - Direct absolute or relative filepaths (e.g. 'kick.wav', '/tmp/snare.wav')
    - Symbols with leading colon (e.g. ':loop_amen', ':kick')
    - Bare names without extension (e.g. 'kick', 'hat')
    - Custom search directories added via `use_sample_dir`
    - Bundled sample starter kit
    """
    cleaned = _strip_colon(name)

    # 0. Check active project first if set
    proj = get_active_project_path()
    if proj:
        # Direct relative path within project
        proj_direct = os.path.join(proj, cleaned)
        if os.path.isfile(proj_direct):
            return os.path.abspath(proj_direct)
        # Search subdirectories within project
        for sub in ("samples", "audio", ""):
            for ext in ("", ".wav", ".flac", ".ogg", ".mp3"):
                cand = os.path.join(proj, sub, f"{cleaned}{ext}") if ext else os.path.join(proj, sub, cleaned)
                if os.path.isfile(cand):
                    return os.path.abspath(cand)

    # 1. Explicit paths (separator or .wav suffix) win. Bare names such as 'kick'
    #    must not be shadowed by an unrelated file in the working directory.
    looks_like_path = os.sep in cleaned or "/" in cleaned or cleaned.lower().endswith(".wav")
    if looks_like_path and os.path.isfile(cleaned):
        return os.path.abspath(cleaned)

    # 2. Check aliases
    lookup_key = cleaned.lower()
    alias_target = SAMPLE_ALIASES.get(lookup_key, cleaned)

    raw_candidates: List[str] = []
    for base in (alias_target, cleaned):
        raw_candidates.append(base)
        if not base.lower().endswith(".wav"):
            raw_candidates.append(f"{base}.wav")
    candidate_names = list(dict.fromkeys(raw_candidates))

    # Search paths in order: custom user dirs -> cwd ./samples -> bundled dirs
    search_dirs = get_sample_dirs() + _bundled_samples_dirs()

    for d in search_dirs:
        for c in candidate_names:
            candidate_path = os.path.join(d, c)
            if os.path.isfile(candidate_path):
                return os.path.abspath(candidate_path)

    # 3. Last resort: a bare name next to the working directory
    if os.path.isfile(f"{cleaned}.wav"):
        return os.path.abspath(f"{cleaned}.wav")

    reported_dirs: List[str] = []
    if proj:
        proj_abs = os.path.abspath(proj)
        reported_dirs.append(proj_abs)
        for sub in ("samples", "audio"):
            sub_dir = os.path.join(proj_abs, sub)
            if os.path.isdir(sub_dir):
                reported_dirs.append(sub_dir)
    reported_dirs.extend(search_dirs)
    cwd_abs = os.path.abspath(".")
    if cwd_abs not in reported_dirs:
        reported_dirs.append(cwd_abs)
    reported_dirs = list(dict.fromkeys(reported_dirs))

    bundled_names = _bundled_sample_names()
    suggestion_pool: List[str] = list(bundled_names)
    for alias in sorted(SAMPLE_ALIASES.keys()):
        if alias not in suggestion_pool:
            suggestion_pool.append(alias)
    for d in reported_dirs:
        if os.path.isdir(d):
            try:
                for fname in sorted(os.listdir(d)):
                    stem, ext = os.path.splitext(fname)
                    if ext.lower() in _AUDIO_EXTENSIONS and stem and stem not in suggestion_pool:
                        suggestion_pool.append(stem)
            except OSError:
                pass

    query_stem = os.path.splitext(os.path.basename(cleaned))[0].lower() or lookup_key
    close_matches = difflib.get_close_matches(query_stem, suggestion_pool, n=1, cutoff=0.6)
    if not close_matches and query_stem != lookup_key:
        close_matches = difflib.get_close_matches(lookup_key, suggestion_pool, n=1, cutoff=0.6)
    did_you_mean_str = f" Did you mean {close_matches[0]!r}?" if close_matches else ""

    searched_msg = ", ".join(reported_dirs) if reported_dirs else "no search directories configured"
    raise FileNotFoundError(
        f"Audio sample '{name}' not found.{did_you_mean_str} "
        f"Bundled samples: {bundled_names}. "
        f"Searched candidate names {candidate_names} in: [{searched_msg}] "
        "(pass an absolute path, e.g. `os.path.join(os.path.dirname(__file__), 'samples')`, "
        "or call `use_sample_dir()` inside `run_track`)"
    )


TARGET_SAMPLE_ACTIVE_RMS: float = 0.35
MAX_SAMPLE_NORMALIZED_PEAK: float = 0.95
MIN_VELOCITY_LAYER_SCALE: float = 0.55
DEFAULT_LOOP_CROSSFADE_SEC: float = 0.065
MIN_STATIONARY_LOOP_SEC: float = 0.40
PREFERRED_STEADY_LOOP_SEC: float = 0.60
TAIL_CUT_THRESHOLD_DB: float = -48.0
TAIL_CUT_RATIO: float = 10.0 ** (TAIL_CUT_THRESHOLD_DB / 20.0)
TAIL_CUT_ABS_DB: float = -50.0
TAIL_CUT_ABS_FLOOR: float = 10.0 ** (TAIL_CUT_ABS_DB / 20.0)


class SampleBuffer:
    """In-memory decoded audio sample buffer storing numpy float64 arrays."""

    def __init__(
        self,
        filepath: str,
        sample_rate: int,
        channels: int,
        n_frames: int,
        data_l: Union["np.ndarray", Sequence[float]],
        data_r: Union["np.ndarray", Sequence[float]],
        format_desc: str = "WAV",
        smpl_loop: Optional[Tuple[int, int]] = None,
    ):
        self.filepath = filepath
        self.sample_rate = sample_rate
        self.channels = channels
        self.n_frames = n_frames
        self.duration = n_frames / float(sample_rate) if sample_rate > 0 else 0.0
        self.format_desc = format_desc
        self.smpl_loop: Optional[Tuple[int, int]] = smpl_loop
        self._loop_lock = threading.RLock()
        self._loop_info_cached: bool = False
        self._loop_info: Optional[Tuple[int, int, int, bool]] = None
        self._loop_metrics: Optional[Dict[str, Any]] = None
        self._window_loop_metrics_cache: Dict[Tuple[int, int, bool], Dict[str, Any]] = {}
        self._active_rms: Optional[float] = None
        self._peak: Optional[float] = None
        self._tail_peak: Optional[float] = None
        self._xfade_corr_cache: Dict[Tuple[int, int, int], float] = {}
        self._slice_loop_cache: Dict[Tuple[int, int], Optional[Tuple[int, int, int, bool]]] = {}

        if smpl_loop is not None:
            ls, le = smpl_loop
            sr = max(1, self.sample_rate)
            min_tail = max(32, int(0.02 * sr))
            if 0 <= ls < le <= n_frames and (le - ls) >= 16:
                has_tail = (n_frames - le) >= min_tail
                xfade = min(int(round(DEFAULT_LOOP_CROSSFADE_SEC * sr)), ls, (le - ls) // 3)
                self._loop_info = (int(ls), int(le), int(max(0, xfade)), bool(has_tail))
                self._loop_info_cached = True

        arr_l = np.asarray(data_l, dtype=np.float64)
        if data_r is data_l:
            arr_r = arr_l
        else:
            arr_r = np.asarray(data_r, dtype=np.float64)

        self.data_l = arr_l
        self.data_r = arr_r
        self.np_data_l = arr_l
        self.np_data_r = arr_r
        self._mono: Optional["np.ndarray"] = arr_l if (channels == 1 or arr_r is arr_l) else None

    @property
    def left(self) -> "np.ndarray":
        return self.data_l

    @property
    def right(self) -> "np.ndarray":
        return self.data_r

    @property
    def left_np(self) -> "np.ndarray":
        return self.data_l

    @property
    def right_np(self) -> "np.ndarray":
        return self.data_r

    @property
    def mono(self) -> "np.ndarray":
        if self._mono is None:
            with self._loop_lock:
                if self._mono is None:
                    self._mono = 0.5 * (self.data_l + self.data_r)
        return self._mono

    @property
    def mono_np(self) -> "np.ndarray":
        return self.mono

    @property
    def has_smpl_loop(self) -> bool:
        return self.smpl_loop is not None

    @property
    def _loop_computed(self) -> bool:
        return self._loop_info_cached

    @property
    def loop_start(self) -> Optional[int]:
        info = self.get_loop_info()
        return info[0] if info is not None else None

    @property
    def loop_end(self) -> Optional[int]:
        info = self.get_loop_info()
        return info[1] if info is not None else None

    @property
    def loop_crossfade(self) -> int:
        info = self.get_loop_info()
        return info[2] if info is not None else 0

    @property
    def nbytes(self) -> int:
        total = int(self.data_l.nbytes)
        if self.data_r is not self.data_l:
            total += int(self.data_r.nbytes)
        if self._mono is not None and self._mono is not self.data_l:
            total += int(self._mono.nbytes)
        return total

    @property
    def active_rms(self) -> float:
        """Active-region RMS (25 ms windows within 16.5 dB of peak window), cached on buffer."""
        if self._active_rms is not None:
            return self._active_rms
        with self._loop_lock:
            if self._active_rms is None:
                self._active_rms = self._compute_active_rms()
            return self._active_rms

    def window_active_rms(self, start_frame: int, end_frame: int) -> float:
        """Active-region RMS (25 ms windows within 16.5 dB of peak window) over `[start_frame, end_frame)`."""
        s = max(0, min(self.n_frames, int(start_frame)))
        e = max(s, min(self.n_frames, int(end_frame)))
        n = e - s
        if n <= 0:
            return 0.0
        l = self.data_l[s:e]
        r = self.data_r[s:e]
        if self.channels <= 1 or self.data_r is self.data_l:
            sq = l * l
        else:
            sq = 0.5 * (l * l + r * r)
        win = max(64, int(0.025 * max(1, self.sample_rate)))
        n_wins = n // win
        if n_wins < 2:
            mean_sq = float(np.mean(sq))
            return math.sqrt(mean_sq) if (math.isfinite(mean_sq) and mean_sq > 0.0) else 0.0
        win_ms = sq[: n_wins * win].reshape(n_wins, win).mean(axis=1)
        peak_ms = float(np.max(win_ms))
        if not math.isfinite(peak_ms) or peak_ms <= 1e-14:
            return 0.0
        active = win_ms[win_ms >= 0.0225 * peak_ms]
        mean_sq = float(np.mean(active)) if active.size > 0 else peak_ms
        return math.sqrt(mean_sq) if (math.isfinite(mean_sq) and mean_sq > 0.0) else 0.0

    def _compute_active_rms(self) -> float:
        return self.window_active_rms(0, self.n_frames)

    @property
    def peak(self) -> float:
        """Peak absolute sample value across channels, cached on buffer."""
        if self._peak is not None:
            return self._peak
        with self._loop_lock:
            if self._peak is None:
                self._peak = self._compute_peak()
            return self._peak

    def _compute_peak(self) -> float:
        if self.n_frames <= 0:
            return 0.0
        l = self.data_l
        r = self.data_r
        peak_l = float(np.max(np.abs(l))) if l.size > 0 else 0.0
        if self.channels <= 1 or r is l:
            return peak_l
        peak_r = float(np.max(np.abs(r))) if r.size > 0 else 0.0
        return max(peak_l, peak_r)

    @property
    def tail_peak(self) -> float:
        """Peak absolute sample value across channels in the last 50 ms of the buffer, cached on buffer."""
        if self._tail_peak is not None:
            return self._tail_peak
        with self._loop_lock:
            if self._tail_peak is None:
                self._tail_peak = self._compute_tail_peak()
            return self._tail_peak

    def _compute_tail_peak(self, window_sec: float = 0.05) -> float:
        if self.n_frames <= 0:
            return 0.0
        sr = max(1, self.sample_rate)
        tail_frames = max(1, min(self.n_frames, int(round(window_sec * sr))))
        start_idx = self.n_frames - tail_frames
        l = self.data_l[start_idx:]
        r = self.data_r[start_idx:]
        peak_l = float(np.max(np.abs(l))) if l.size > 0 else 0.0
        if self.channels <= 1 or self.data_r is self.data_l:
            return peak_l
        peak_r = float(np.max(np.abs(r))) if r.size > 0 else 0.0
        return max(peak_l, peak_r)

    def has_audible_tail_cut(
        self,
        start: float = 0.0,
        finish: float = 1.0,
        eff_rate: float = 1.0,
        threshold_db: float = TAIL_CUT_THRESHOLD_DB,
        window_sec: float = 0.05,
        abs_threshold_db: float = TAIL_CUT_ABS_DB,
    ) -> bool:
        """Returns True if the last `window_sec` (default 50 ms) of playback are above both `threshold_db` (-48 dB) relative to peak and `abs_threshold_db` (-50 dBFS)."""
        if self.n_frames <= 0:
            return False
        ratio = TAIL_CUT_RATIO if threshold_db == TAIL_CUT_THRESHOLD_DB else (10.0 ** (float(threshold_db) / 20.0))
        abs_floor = (
            TAIL_CUT_ABS_FLOOR
            if abs_threshold_db == TAIL_CUT_ABS_DB
            else (10.0 ** (float(abs_threshold_db) / 20.0))
        )
        if start <= 0.0 and finish >= 1.0 and eff_rate >= 0.0 and window_sec == 0.05:
            pk = self.peak
            if pk <= 1e-12:
                return False
            tp = self.tail_peak
            return tp > pk * ratio and tp > abs_floor

        s_norm = max(0.0, min(1.0, float(start)))
        f_norm = max(0.0, min(1.0, float(finish)))
        lo_norm, hi_norm = (s_norm, f_norm) if s_norm <= f_norm else (f_norm, s_norm)
        s_idx = max(0, min(self.n_frames, int(round(lo_norm * self.n_frames))))
        e_idx = max(s_idx, min(self.n_frames, int(round(hi_norm * self.n_frames))))
        win_len = e_idx - s_idx
        if win_len <= 0:
            return False

        l_win = self.data_l[s_idx:e_idx]
        r_win = self.data_r[s_idx:e_idx]
        pk = float(np.max(np.abs(l_win))) if l_win.size > 0 else 0.0
        if self.channels > 1 and self.data_r is not self.data_l and r_win.size > 0:
            pk = max(pk, float(np.max(np.abs(r_win))))
        if pk <= 1e-12:
            return False

        sr = max(1, self.sample_rate)
        tail_frames = max(1, min(win_len, int(round(window_sec * sr))))
        forward = (eff_rate >= 0.0) == (s_norm <= f_norm)
        if forward:
            t_l = l_win[win_len - tail_frames :]
            t_r = r_win[win_len - tail_frames :]
        else:
            t_l = l_win[:tail_frames]
            t_r = r_win[:tail_frames]
        tail_pk = float(np.max(np.abs(t_l))) if t_l.size > 0 else 0.0
        if self.channels > 1 and self.data_r is not self.data_l and t_r.size > 0:
            tail_pk = max(tail_pk, float(np.max(np.abs(t_r))))
        return tail_pk > pk * ratio and tail_pk > abs_floor

    @property
    def active_rms_db(self) -> float:
        """Active-region RMS in dBFS (-120.0 when silent)."""
        rms = self.active_rms
        return round(20.0 * math.log10(rms), 1) if rms > 1e-6 else -120.0

    def normalization_gain(
        self,
        target_rms: float = TARGET_SAMPLE_ACTIVE_RMS,
        max_peak: float = MAX_SAMPLE_NORMALIZED_PEAK,
    ) -> float:
        """Returns linear gain multiplier to bring active RMS to `target_rms`, capped at `max_peak / peak` (and +60 dB)."""
        rms = self.active_rms
        pk = self.peak
        if rms > 1e-5:
            gain = min(float(target_rms) / rms, 1000.0)
            if max_peak > 0.0 and pk > 1e-6:
                gain = min(gain, float(max_peak) / pk)
            return gain
        if max_peak > 0.0 and pk > max_peak:
            return float(max_peak) / pk
        return 1.0

    def loop_region(self) -> Optional[Tuple[int, int]]:
        """Returns (loop_start, loop_end) frame indices for stationary sustain looping, or None."""
        info = self.get_loop_info()
        return (info[0], info[1]) if info is not None else None

    def get_loop_info(self) -> Optional[Tuple[int, int, int, bool]]:
        """Returns (loop_start, loop_end, xfade_frames, has_tail) for sustain looping, or None."""
        if self._loop_info_cached:
            return self._loop_info
        with self._loop_lock:
            if not self._loop_info_cached:
                self._loop_info = self._compute_loop_info()
                self._loop_info_cached = True
            return self._loop_info

    def get_loop_info_for_slice(
        self, start_idx: int, finish_idx: int
    ) -> Optional[Tuple[int, int, int, bool]]:
        """Returns (loop_start, loop_end, xfade_frames, has_tail) within `[start_idx, finish_idx]`, or None."""
        s_idx = max(0, min(self.n_frames, int(start_idx)))
        f_idx = max(s_idx, min(self.n_frames, int(finish_idx)))
        if s_idx <= 0 and f_idx >= self.n_frames:
            return self.get_loop_info()
        info = self.get_loop_info()
        sr = max(1, self.sample_rate)
        min_tail = max(32, int(0.02 * sr))
        if info is not None:
            ls, le, xf, _ht = info
            if ls >= s_idx and le <= f_idx and (le - ls) >= 16:
                return (
                    int(ls),
                    int(le),
                    int(max(0, min(xf, ls - s_idx))),
                    bool((f_idx - le) >= min_tail),
                )
        if f_idx - s_idx < 64:
            return None
        key = (s_idx, f_idx)
        with self._loop_lock:
            if key in self._slice_loop_cache:
                return self._slice_loop_cache[key]
            sub_buf = SampleBuffer(
                filepath=self.filepath,
                sample_rate=self.sample_rate,
                channels=self.channels,
                n_frames=f_idx - s_idx,
                data_l=self.data_l[s_idx:f_idx],
                data_r=(
                    self.data_l[s_idx:f_idx]
                    if (self.channels <= 1 or self.data_r is self.data_l)
                    else self.data_r[s_idx:f_idx]
                ),
                format_desc=self.format_desc,
                smpl_loop=None,
            )
            rel_info = sub_buf._compute_loop_info()
            if rel_info is None:
                res = None
            else:
                rel_ls, rel_le, rel_xf, rel_ht = rel_info
                res = (
                    int(s_idx + rel_ls),
                    int(s_idx + rel_le),
                    int(max(0, min(rel_xf, rel_ls))),
                    bool(rel_ht),
                )
            self._slice_loop_cache[key] = res
            return res

    def get_loop_xfade_corr(self, ls: int, le: int, xf_n: int) -> float:
        """Returns cached normalized boundary correlation in [0.0, 1.0] across `xf_n` frames at `(ls, le)`."""
        if xf_n < 8 or le > self.n_frames or ls < xf_n:
            return 0.0
        key = (ls, le, xf_n)
        cached = self._xfade_corr_cache.get(key)
        if cached is not None:
            return cached
        u_l = self.data_l[le - xf_n : le]
        v_l = self.data_l[ls - xf_n : ls]
        if self.channels > 1 and self.data_r is not self.data_l:
            u_r = self.data_r[le - xf_n : le]
            v_r = self.data_r[ls - xf_n : ls]
            dot_uv = float(np.dot(u_l, v_l) + np.dot(u_r, v_r))
            energy_u = float(np.dot(u_l, u_l) + np.dot(u_r, u_r))
            energy_v = float(np.dot(v_l, v_l) + np.dot(v_r, v_r))
        else:
            dot_uv = float(np.dot(u_l, v_l))
            energy_u = float(np.dot(u_l, u_l))
            energy_v = float(np.dot(v_l, v_l))
        denom_uv = math.sqrt(energy_u * energy_v)
        corr = float(max(0.0, min(1.0, dot_uv / denom_uv))) if denom_uv > 1e-12 else 0.0
        self._xfade_corr_cache[key] = corr
        return corr

    @staticmethod
    def _empty_loop_metrics() -> Dict[str, Any]:
        return {
            "loop_start_s": 0.0,
            "loop_end_s": 0.0,
            "loop_duration_s": 0.0,
            "loop_drop_db": 0.0,
            "loop_excursion_db": 0.0,
            "loop_steady": False,
            "has_tail": False,
        }

    def get_loop_metrics(
        self,
        loop_start: Optional[float] = None,
        loop_end: Optional[float] = None,
        start: float = 0.0,
        finish: float = 1.0,
    ) -> Dict[str, Any]:
        """Returns loop length and envelope steadiness metrics for the sustain loop window.

        When `loop_start` or `loop_end` (seconds of the source sample) is provided, metrics are
        computed strictly over that explicit window (clamped to `[start, finish]` and overriding any
        embedded `smpl` or auto-detected loop). When neither is provided and a custom `[start, finish]`
        slice is given, metrics are computed over the slice's loop window.
        """
        has_explicit = (loop_start is not None) or (loop_end is not None)
        if not has_explicit and float(start) <= 0.0 and float(finish) >= 1.0:
            if self._loop_metrics is not None:
                return self._loop_metrics
            with self._loop_lock:
                if self._loop_metrics is None:
                    self._loop_metrics = self._compute_loop_metrics()
                return self._loop_metrics

        sr = max(1, self.sample_rate)
        min_tail = max(32, int(0.02 * sr))
        if has_explicit:
            bounds = validate_sample_loop_bounds(
                self, loop_start, loop_end, start=start, finish=finish
            )
            assert bounds is not None
            ls, le = bounds
            f_norm = max(0.0, min(1.0, float(finish)))
            f_idx = max(0, min(self.n_frames, int(round(f_norm * self.n_frames))))
            has_tail = (f_idx - le) >= min_tail
        else:
            s_norm = max(0.0, min(1.0, float(start)))
            f_norm = max(0.0, min(1.0, float(finish)))
            if s_norm > f_norm or self.n_frames < 16:
                return self._empty_loop_metrics()
            s_idx = max(0, min(self.n_frames, int(round(s_norm * self.n_frames))))
            f_idx = max(s_idx, min(self.n_frames, int(round(f_norm * self.n_frames))))
            info = self.get_loop_info_for_slice(s_idx, f_idx)
            if info is None:
                return self._empty_loop_metrics()
            ls, le, _xf, has_tail = info

        key = (int(ls), int(le), bool(has_tail))
        with self._loop_lock:
            cached = self._window_loop_metrics_cache.get(key)
            if cached is not None:
                return cached
        res = self._compute_loop_metrics_for_frames(ls, le, has_tail)
        with self._loop_lock:
            if len(self._window_loop_metrics_cache) < 128:
                self._window_loop_metrics_cache[key] = res
        return res

    def _compute_loop_metrics(self) -> Dict[str, Any]:
        info = self.get_loop_info()
        if info is None or self.n_frames < 16:
            return self._empty_loop_metrics()
        ls, le, _xfade, has_tail = info
        return self._compute_loop_metrics_for_frames(ls, le, has_tail)

    def _compute_loop_metrics_for_frames(
        self, ls: int, le: int, has_tail: bool
    ) -> Dict[str, Any]:
        sr = max(1, self.sample_rate)
        ls = max(0, min(self.n_frames, int(ls)))
        le = max(ls, min(self.n_frames, int(le)))
        seg_len = le - ls
        loop_start_s = float(ls) / float(sr)
        loop_end_s = float(le) / float(sr)
        loop_duration_s = float(seg_len) / float(sr)
        dur_rounded = (
            round(loop_duration_s, 4)
            if loop_duration_s >= 1e-3
            else round(loop_duration_s, 6)
        )

        if seg_len < 2:
            return {
                "loop_start_s": round(loop_start_s, 4),
                "loop_end_s": round(loop_end_s, 4),
                "loop_duration_s": dur_rounded,
                "loop_drop_db": 0.0,
                "loop_excursion_db": 0.0,
                "loop_steady": False,
                "has_tail": bool(has_tail),
            }

        l_seg = self.data_l[ls:le]
        r_seg = self.data_r[ls:le]
        if self.channels <= 1 or self.data_r is self.data_l:
            sq = l_seg * l_seg
        else:
            sq = 0.5 * (l_seg * l_seg + r_seg * r_seg)

        win = max(16, min(int(0.025 * sr), seg_len // 4))
        if seg_len >= 2 * win:
            hop = max(4, min(win // 2, (seg_len - win) // 64))
            starts = np.arange(0, seg_len - win + 1, hop, dtype=np.int64)
            if starts[-1] != seg_len - win:
                starts = np.append(starts, seg_len - win)
            cs = np.empty(seg_len + 1, dtype=np.float64)
            cs[0] = 0.0
            np.cumsum(sq, out=cs[1:])
            win_ms = (cs[starts + win] - cs[starts]) / float(win)
            env_rms = np.sqrt(np.maximum(0.0, win_ms))
            max_rms = float(np.max(env_rms)) if len(env_rms) > 0 else 0.0
            if max_rms > 1e-6 and len(env_rms) >= 2:
                floor_rms = max(max_rms * 1e-3, 1e-9)
                start_rms = max(float(env_rms[0]), floor_rms)
                end_rms = max(float(env_rms[-1]), floor_rms)
                min_rms = max(float(np.min(env_rms)), floor_rms)
                boundary_drop_db = abs(20.0 * math.log10(start_rms / end_rms))
                peak_to_end_db = max(0.0, 20.0 * math.log10(max(max_rms, floor_rms) / end_rms))
                excursion_db = max(0.0, 20.0 * math.log10(max(max_rms, floor_rms) / min_rms))
                drop_db = max(boundary_drop_db, peak_to_end_db)
            else:
                drop_db = 0.0
                excursion_db = 0.0
        else:
            half = max(1, seg_len // 2)
            r1 = math.sqrt(max(0.0, float(np.mean(sq[:half]))))
            r2 = math.sqrt(max(0.0, float(np.mean(sq[half:]))))
            max_r = max(r1, r2)
            if max_r > 1e-6:
                floor_r = max(max_r * 1e-3, 1e-9)
                drop_db = abs(20.0 * math.log10(max(r1, floor_r) / max(r2, floor_r)))
                excursion_db = drop_db
            else:
                drop_db = 0.0
                excursion_db = 0.0

        loop_drop_db = round(float(drop_db), 2)
        loop_excursion_db = round(float(excursion_db), 2)
        loop_steady = bool(
            loop_duration_s >= 0.5 - 1e-6
            and loop_drop_db <= 6.0 + 1e-6
            and loop_excursion_db <= 6.0 + 1e-6
        )
        return {
            "loop_start_s": round(loop_start_s, 4),
            "loop_end_s": round(loop_end_s, 4),
            "loop_duration_s": dur_rounded,
            "loop_drop_db": loop_drop_db,
            "loop_excursion_db": loop_excursion_db,
            "loop_steady": loop_steady,
            "has_tail": bool(has_tail),
        }

    def _compute_loop_info(self) -> Optional[Tuple[int, int, int, bool]]:
        n_frames = self.n_frames
        sr = max(1, self.sample_rate)
        min_tail = max(32, int(0.02 * sr))

        if self.smpl_loop is not None:
            ls, le = self.smpl_loop
            if 0 <= ls < le <= n_frames and (le - ls) >= 16:
                has_tail = (n_frames - le) >= min_tail
                xfade = min(int(round(DEFAULT_LOOP_CROSSFADE_SEC * sr)), ls, (le - ls) // 3)
                return (int(ls), int(le), int(max(0, xfade)), bool(has_tail))

        if n_frames < 64:
            return None

        data_l = self.data_l
        data_r = self.data_r
        num_bins = min(64, max(8, n_frames // 32))
        win = max(1, n_frames // num_bins)
        n_regular = (num_bins - 1) * win
        if self.channels <= 1 or data_r is data_l:
            sq = data_l * data_l
            zc_sig = data_l
        else:
            sq = 0.5 * (data_l * data_l + data_r * data_r)
            zc_sig = data_l if float(np.max(np.abs(data_l))) > 1e-6 else data_r
        rms_bins = np.zeros(num_bins, dtype=np.float64)
        if n_regular > 0:
            rms_bins[:-1] = np.sqrt(np.mean(sq[:n_regular].reshape(num_bins - 1, win), axis=1))
        if n_frames > n_regular:
            rms_bins[-1] = float(np.sqrt(np.mean(sq[n_regular:])))

        peak_rms = float(np.max(rms_bins)) if num_bins > 0 else 0.0
        if peak_rms < 1e-6:
            return None

        mid_b0 = max(1, int(0.25 * num_bins))
        mid_b1 = max(mid_b0 + 1, int(0.65 * num_bins))
        end_b0 = max(mid_b1, int(0.85 * num_bins))
        mid_rms = float(np.mean(rms_bins[mid_b0:mid_b1]))
        end_rms = float(np.mean(rms_bins[end_b0:])) if end_b0 < num_bins else 0.0

        if mid_rms > 1e-6 and end_rms < 0.35 * mid_rms:
            has_tail = True
            search_b0 = max(1, int(0.10 * num_bins))
            search_b1 = max(search_b0 + 1, int(0.85 * num_bins))
            sus_rms = float(np.max(rms_bins[search_b0:search_b1]))
            thresh = min(0.70 * sus_rms, max(end_rms * 2.0, 0.35 * mid_rms))
            steady_bins = np.flatnonzero(rms_bins[search_b0:search_b1] >= thresh) + search_b0
            if len(steady_bins) >= 2:
                b_first = int(steady_bins[0])
                b_last = int(steady_bins[-1])
                active_start = max(16, b_first * win)
                active_end = min(n_frames - min_tail, (b_last + 1) * win)
            else:
                active_start = max(16, int(0.10 * n_frames))
                active_end = max(active_start + 32, min(n_frames - min_tail, int(0.75 * n_frames)))
            active_span = max(32, active_end - active_start)
            interior_start = max(16, min(int(0.50 * n_frames), int(active_start + 0.15 * active_span), int(0.20 * n_frames)))
            max_end = max(interior_start + 32, n_frames - min_tail)
            interior_end = max(interior_start + 32, min(max_end, max(active_end, int(0.65 * n_frames))))
            has_tail = (n_frames - interior_end) >= min_tail
        else:
            has_tail = False
            active_start = 0
            active_end = n_frames
            interior_start = max(16, int(0.20 * n_frames))
            interior_end = max(interior_start + 32, int(0.85 * n_frames))

        min_loop_frames = max(32, int(MIN_STATIONARY_LOOP_SEC * sr))
        effective_min_frames = min_loop_frames
        search_radius = min(max(64, int(0.04 * sr)), max(32, n_frames // 5))
        target_start = interior_start
        target_end = interior_end

        interior_len = interior_end - interior_start
        if interior_len > min_loop_frames:
            rms_win = min(
                max(64, int(0.03 * sr), interior_len // 96),
                max(32, (interior_len - min_loop_frames) // 2),
            )
            if interior_len >= rms_win + 16:
                hop = max(16, (interior_len - rms_win) // 96)
                starts = np.arange(0, interior_len - rms_win + 1, hop, dtype=np.int64)
                if starts[-1] != interior_len - rms_win:
                    starts = np.append(starts, interior_len - rms_win)
                seg_sq = sq[interior_start:interior_end]
                cs_sq = np.empty(len(seg_sq) + 1, dtype=np.float64)
                cs_sq[0] = 0.0
                np.cumsum(seg_sq, out=cs_sq[1:])
                win_ms = (cs_sq[starts + rms_win] - cs_sq[starts]) / float(rms_win)
                env_rms = np.sqrt(np.maximum(0.0, win_ms))
                max_rms = float(np.max(env_rms)) if len(env_rms) > 0 else 0.0
                if max_rms > 1e-6 and len(starts) >= 2:
                    m_pts = len(starts)
                    cs_env = np.empty(m_pts + 1, dtype=np.float64)
                    cs_env[0] = 0.0
                    np.cumsum(env_rms, out=cs_env[1:])
                    cs_env2 = np.empty(m_pts + 1, dtype=np.float64)
                    cs_env2[0] = 0.0
                    np.cumsum(env_rms * env_rms, out=cs_env2[1:])

                    s_frames = interior_start + starts
                    e_frames = interior_start + starts + rms_win
                    span_mat = e_frames[None, :] - s_frames[:, None]
                    idx_i, idx_j = np.triu_indices(m_pts, k=1)
                    spans = span_mat[idx_i, idx_j]
                    min_req_span = min_loop_frames + min(search_radius, max(0, (interior_len - min_loop_frames) // 2))
                    valid = spans >= min_req_span
                    if not np.any(valid):
                        valid = spans >= min_loop_frames
                    if np.any(valid):
                        vi = idx_i[valid]
                        vj = idx_j[valid]
                        v_spans = spans[valid].astype(np.float64)
                        counts = (vj - vi + 1).astype(np.float64)
                        seg_mean = (cs_env[vj + 1] - cs_env[vi]) / counts
                        seg_var = np.maximum(0.0, (cs_env2[vj + 1] - cs_env2[vi]) / counts - seg_mean * seg_mean)
                        seg_std = np.sqrt(seg_var)

                        min_mat = np.minimum.accumulate(
                            np.where(np.triu(np.ones((m_pts, m_pts), dtype=bool)), env_rms[None, :], np.inf),
                            axis=1,
                        )
                        max_mat = np.maximum.accumulate(
                            np.where(np.triu(np.ones((m_pts, m_pts), dtype=bool)), env_rms[None, :], -np.inf),
                            axis=1,
                        )
                        seg_min = min_mat[vi, vj]
                        seg_max = max_mat[vi, vj]

                        audible = (seg_min >= 0.15 * max_rms) & (seg_mean >= 0.20 * max_rms)
                        if not np.any(audible):
                            audible = seg_mean >= 0.10 * max_rms
                        if np.any(audible):
                            vi = vi[audible]
                            vj = vj[audible]
                            v_spans = v_spans[audible]
                            seg_mean = np.maximum(seg_mean[audible], 1e-9)
                            seg_std = seg_std[audible]
                            seg_min = seg_min[audible]
                            seg_max = seg_max[audible]

                            v_spans_s = v_spans / float(sr)
                            floor_rms = max(max_rms * 1e-3, 1e-9)
                            start_r = np.maximum(env_rms[vi], floor_rms)
                            end_r = np.maximum(env_rms[vj], floor_rms)
                            min_r = np.maximum(seg_min, floor_rms)
                            max_r = np.maximum(seg_max, floor_rms)
                            boundary_db = np.abs(20.0 * np.log10(start_r / end_r))
                            peak_to_end_db = np.maximum(0.0, 20.0 * np.log10(max_r / end_r))
                            cand_drop_db = np.maximum(boundary_db, peak_to_end_db)
                            cand_exc_db = np.maximum(0.0, 20.0 * np.log10(max_r / min_r))

                            # When the steady interior permits, prefer loops strictly above the 0.50 s
                            # steadiness threshold (target >= PREFERRED_STEADY_LOOP_SEC, fallback >= 0.52 s)
                            # without forcing decaying/tailed interiors to swallow a loud drop.
                            steady_budget = (cand_drop_db <= 3.0) & (cand_exc_db <= 4.5)
                            pref_frames = max(min_loop_frames, int(PREFERRED_STEADY_LOOP_SEC * sr))
                            min_steady_frames = max(min_loop_frames, int(0.52 * sr))
                            steady_pref = None
                            for tier_frames in (pref_frames, min_steady_frames):
                                tier_req = tier_frames + min(
                                    search_radius, max(0, (interior_len - tier_frames) // 2)
                                )
                                mask_req = steady_budget & (v_spans >= tier_req)
                                if np.any(mask_req):
                                    steady_pref = mask_req
                                    break
                                mask_min = steady_budget & (v_spans >= tier_frames)
                                if np.any(mask_min):
                                    steady_pref = mask_min
                                    break

                            if steady_pref is not None:
                                vi = vi[steady_pref]
                                vj = vj[steady_pref]
                                v_spans = v_spans[steady_pref]
                                v_spans_s = v_spans_s[steady_pref]
                                seg_mean = seg_mean[steady_pref]
                                seg_std = seg_std[steady_pref]
                                seg_min = seg_min[steady_pref]
                                seg_max = seg_max[steady_pref]
                                cand_drop_db = cand_drop_db[steady_pref]
                                cand_exc_db = cand_exc_db[steady_pref]
                                effective_min_frames = min_steady_frames

                            abs_drop = np.abs(env_rms[vi] - env_rms[vj])
                            rel_drop = abs_drop / seg_mean
                            norm_drop = abs_drop / max_rms
                            rel_std = seg_std / seg_mean
                            norm_std = seg_std / max_rms
                            rel_range = (seg_max - seg_min) / seg_mean

                            # Prefer longer multi-second loops when drop and excursion stay comfortably within steady budget
                            steady_gate = (
                                np.clip((3.5 - cand_drop_db) / 2.0, 0.0, 1.0)
                                * np.clip((5.0 - cand_exc_db) / 2.5, 0.0, 1.0)
                            )
                            span_frac = v_spans / float(max(1, interior_len))
                            dur_gain = np.log(np.maximum(1.0, v_spans_s / PREFERRED_STEADY_LOOP_SEC))
                            len_bonus = 0.015 * span_frac + steady_gate * (
                                0.14 * np.minimum(dur_gain, 2.5) + 0.06 * span_frac
                            )

                            cost = (
                                1.5 * norm_drop
                                + 1.0 * rel_drop
                                + 1.0 * norm_std
                                + 0.75 * rel_std
                                + 0.25 * rel_range
                                - len_bonus
                            )
                            best_k = int(np.argmin(cost))
                            target_start = int(s_frames[int(vi[best_k])])
                            target_end = int(e_frames[int(vj[best_k])])

        s_min = max(16, target_start - search_radius)
        s_max = min(target_end - 32, target_start + search_radius)
        loop_start = target_start
        if s_max > s_min:
            zc_mask = (zc_sig[s_min - 1 : s_max - 1] <= 0.0) & (zc_sig[s_min:s_max] > 0.0)
            zc_indices = np.flatnonzero(zc_mask) + s_min
            if len(zc_indices) > 0:
                best_idx = int(np.argmin(np.abs(zc_indices - target_start)))
                loop_start = int(zc_indices[best_idx])

        tail_margin = min_tail if has_tail else 16
        e_max = min(n_frames - tail_margin, target_end + search_radius)
        min_span_after_start = effective_min_frames if (e_max - loop_start) >= effective_min_frames else 32
        e_min = max(loop_start + min_span_after_start, target_end - search_radius)
        if e_max <= e_min:
            e_max = min(n_frames - 1, e_min + 32)

        best_end: Optional[int] = None
        if e_max > e_min:
            zc_end_mask = (zc_sig[e_min - 1 : e_max - 1] <= 0.0) & (zc_sig[e_min:e_max] > 0.0)
            zc_cands = np.flatnonzero(zc_end_mask) + e_min
            if len(zc_cands) > 0:
                if loop_start >= 64 and int(zc_cands[-1]) + 64 < n_frames:
                    k1 = np.arange(-16, 17, dtype=np.int64)
                    k2 = np.arange(-64, 65, 4, dtype=np.int64)
                    ref1 = zc_sig[loop_start + k1]
                    ref2 = zc_sig[loop_start + k2]
                    d1 = zc_sig[zc_cands[:, None] + k1[None, :]] - ref1
                    d2 = zc_sig[zc_cands[:, None] + k2[None, :]] - ref2
                    errs = np.sum(d1 * d1, axis=1) + np.sum(d2 * d2, axis=1)
                    best_end = int(zc_cands[int(np.argmin(errs))])
                else:
                    best_err = float("inf")
                    for cand_np in zc_cands:
                        cand = int(cand_np)
                        w = min(16, loop_start, n_frames - 1 - cand)
                        d1 = zc_sig[loop_start - w : loop_start + w + 1] - zc_sig[cand - w : cand + w + 1]
                        err = float(np.dot(d1, d1))
                        w2 = min(64, loop_start, n_frames - 1 - cand)
                        d2 = zc_sig[loop_start - w2 : loop_start + w2 + 1 : 4] - zc_sig[cand - w2 : cand + w2 + 1 : 4]
                        err += float(np.dot(d2, d2))
                        if err < best_err:
                            best_err = err
                            best_end = cand

        if best_end is not None:
            loop_end = best_end
        else:
            loop_end = max(loop_start + min_span_after_start, min(n_frames, target_end))

        if loop_end - loop_start < 16:
            return None

        if has_tail and (n_frames - loop_end) < min_tail:
            has_tail = False

        xfade = min(int(round(DEFAULT_LOOP_CROSSFADE_SEC * sr)), loop_start, (loop_end - loop_start) // 3)
        return (int(loop_start), int(loop_end), int(max(0, xfade)), bool(has_tail))

    def __repr__(self) -> str:
        return (
            f"SampleBuffer(filepath='{os.path.basename(self.filepath)}', "
            f"sr={self.sample_rate}, ch={self.channels}, frames={self.n_frames}, "
            f"duration={self.duration:.3f}s, format='{self.format_desc}')"
        )


def _decode_wav_data(
    raw_data: bytes, filepath: str
) -> Tuple[int, int, int, "np.ndarray", "np.ndarray", str, Optional[Tuple[int, int]]]:
    """Decodes raw RIFF/WAVE bytes into normalized numpy float64 arrays [-1.0, 1.0]."""
    if len(raw_data) < 12:
        raise ValueError(f"File {filepath} is too short to be a valid WAV file")
    riff_id = raw_data[:4]
    if riff_id == b"RIFF":
        endian = "<"
    elif riff_id == b"RIFX":
        endian = ">"
    else:
        raise ValueError(f"Not a valid RIFF/WAVE file ({filepath}): expected 'RIFF', got {riff_id!r}")

    if raw_data[8:12] != b"WAVE":
        raise ValueError(f"Not a valid WAVE container ({filepath}): got {raw_data[8:12]!r}")

    offset = 12
    fmt_chunk: Optional[bytes] = None
    data_chunk: Optional[bytes] = None
    smpl_chunk: Optional[bytes] = None

    while offset + 8 <= len(raw_data):
        chunk_id = raw_data[offset : offset + 4]
        chunk_size = struct.unpack(f"{endian}I", raw_data[offset + 4 : offset + 8])[0]
        chunk_start = offset + 8
        chunk_end = chunk_start + chunk_size
        chunk_data = raw_data[chunk_start:chunk_end] if chunk_end <= len(raw_data) else raw_data[chunk_start:]

        if chunk_id == b"fmt ":
            fmt_chunk = chunk_data
        elif chunk_id == b"data":
            data_chunk = chunk_data
        elif chunk_id == b"smpl":
            smpl_chunk = chunk_data

        offset += 8 + chunk_size + (chunk_size % 2)

    if fmt_chunk is None:
        raise ValueError(f"WAV file {filepath} is missing 'fmt ' chunk")
    if data_chunk is None:
        raise ValueError(f"WAV file {filepath} is missing 'data' chunk")

    if len(fmt_chunk) < 16:
        raise ValueError(f"Corrupt 'fmt ' chunk in {filepath} (length {len(fmt_chunk)})")

    format_tag, channels, sample_rate, byte_rate, block_align, bits_per_sample = struct.unpack(
        f"{endian}HHIIHH", fmt_chunk[:16]
    )

    format_desc = "PCM"
    if format_tag == 0xFFFE:  # WAVE_FORMAT_EXTENSIBLE (65534)
        if len(fmt_chunk) >= 40:
            subformat = int.from_bytes(fmt_chunk[24:26], "little" if endian == "<" else "big")
            format_tag = subformat
            format_desc = (
                "Extensible PCM"
                if subformat == 1
                else ("Extensible Float" if subformat == 3 else f"Extensible (tag {subformat})")
            )
        else:
            raise ValueError(f"Invalid WAVE_FORMAT_EXTENSIBLE 'fmt ' chunk in {filepath}")
    elif format_tag == 3:
        format_desc = "IEEE Float"
    elif format_tag == 1:
        format_desc = "PCM"

    if channels < 1:
        raise ValueError(f"Invalid channel count ({channels}) in {filepath}")

    bytes_per_sample = bits_per_sample // 8
    stride = channels * bytes_per_sample
    n_frames = len(data_chunk) // stride if stride > 0 else 0
    total_samples = n_frames * channels
    raw_view = memoryview(data_chunk)[: n_frames * stride]

    if format_tag == 1:  # PCM
        if bits_per_sample == 16:
            pcm = np.frombuffer(raw_view, dtype=f"{endian}i2", count=total_samples)
            inv = 1.0 / 32768.0
            if channels == 1:
                data_l = pcm.astype(np.float64) * inv
                data_r = data_l
            else:
                frames = pcm.reshape(n_frames, channels)
                data_l = frames[:, 0].astype(np.float64) * inv
                data_r = frames[:, 1].astype(np.float64) * inv
        elif bits_per_sample == 24:
            inv = 1.0 / 8388608.0
            if n_frames == 0:
                data_l = np.zeros(0, dtype=np.float64)
                data_r = data_l
            else:
                ch_keep = 1 if channels == 1 else 2
                raw_u8 = np.frombuffer(raw_view, dtype=np.uint8, count=total_samples * 3).reshape(
                    n_frames, channels, 3
                )[:, :ch_keep, :]
                padded = np.zeros((n_frames, ch_keep, 4), dtype=np.uint8)
                if endian == "<":
                    padded[:, :, 1:4] = raw_u8
                else:
                    padded[:, :, 0:3] = raw_u8
                samples_i32 = (
                    padded.view(f"{endian}i4").reshape(n_frames, ch_keep).astype(np.int32, copy=False) >> 8
                )
                data_l = samples_i32[:, 0].astype(np.float64) * inv
                data_r = data_l if channels == 1 else samples_i32[:, 1].astype(np.float64) * inv
        elif bits_per_sample == 32:
            pcm = np.frombuffer(raw_view, dtype=f"{endian}i4", count=total_samples)
            inv = 1.0 / 2147483648.0
            if channels == 1:
                data_l = pcm.astype(np.float64) * inv
                data_r = data_l
            else:
                frames = pcm.reshape(n_frames, channels)
                data_l = frames[:, 0].astype(np.float64) * inv
                data_r = frames[:, 1].astype(np.float64) * inv
        elif bits_per_sample == 8:
            pcm = np.frombuffer(raw_view, dtype=np.uint8, count=total_samples)
            inv = 1.0 / 128.0
            if channels == 1:
                data_l = (pcm.astype(np.float64) - 128.0) * inv
                data_r = data_l
            else:
                frames = pcm.reshape(n_frames, channels)
                data_l = (frames[:, 0].astype(np.float64) - 128.0) * inv
                data_r = (frames[:, 1].astype(np.float64) - 128.0) * inv
        else:
            raise ValueError(f"Unsupported PCM bits per sample ({bits_per_sample}) in {filepath}")

    elif format_tag == 3:  # IEEE Float
        if bits_per_sample == 32:
            pcm = np.frombuffer(raw_view, dtype=f"{endian}f4", count=total_samples)
            if channels == 1:
                data_l = np.clip(pcm.astype(np.float64), -1.0, 1.0)
                data_r = data_l
            else:
                frames = pcm.reshape(n_frames, channels)
                data_l = np.clip(frames[:, 0].astype(np.float64), -1.0, 1.0)
                data_r = np.clip(frames[:, 1].astype(np.float64), -1.0, 1.0)
        elif bits_per_sample == 64:
            pcm = np.frombuffer(raw_view, dtype=f"{endian}f8", count=total_samples)
            if channels == 1:
                data_l = np.clip(np.array(pcm, dtype=np.float64, copy=True), -1.0, 1.0)
                data_r = data_l
            else:
                frames = pcm.reshape(n_frames, channels)
                data_l = np.clip(np.array(frames[:, 0], dtype=np.float64, copy=True), -1.0, 1.0)
                data_r = np.clip(np.array(frames[:, 1], dtype=np.float64, copy=True), -1.0, 1.0)
        else:
            raise ValueError(f"Unsupported IEEE Float bits per sample ({bits_per_sample}) in {filepath}")
    else:
        raise ValueError(f"Unsupported audio format tag ({format_tag}) in WAV file {filepath}")

    smpl_loop: Optional[Tuple[int, int]] = None
    if smpl_chunk is not None and len(smpl_chunk) >= 52:
        num_sample_loops = struct.unpack(f"{endian}I", smpl_chunk[28:32])[0]
        if num_sample_loops >= 1:
            loop_start, loop_end = struct.unpack(f"{endian}II", smpl_chunk[44:52])
            if 0 <= loop_start < loop_end <= n_frames:
                smpl_loop = (int(loop_start), int(loop_end))

    full_desc = f"{format_desc} {bits_per_sample}-bit"
    return sample_rate, channels, n_frames, data_l, data_r, full_desc, smpl_loop


def load_sample(filepath: str) -> SampleBuffer:
    """Decodes a WAV (PCM 8/16/24/32-bit, IEEE Float 32/64-bit, or extensible) or external audio file."""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Audio file not found: {filepath}")

    ext = os.path.splitext(filepath)[1].lower()
    if ext != ".wav":
        # External audio import (.flac, .ogg, .mp3, etc.)
        try:
            import soundfile as sf  # type: ignore

            data, sr = sf.read(filepath, dtype="float64")
            if data.ndim == 1:
                data_l = np.asarray(data, dtype=np.float64)
                data_r = data_l
                channels = 1
            else:
                data_l = np.array(data[:, 0], dtype=np.float64, copy=True)
                data_r = np.array(data[:, 1], dtype=np.float64, copy=True)
                channels = data.shape[1]
            return SampleBuffer(
                filepath=filepath,
                sample_rate=sr,
                channels=channels,
                n_frames=len(data_l),
                data_l=data_l,
                data_r=data_r,
                format_desc=f"{ext[1:].upper()} (via soundfile)",
            )
        except ImportError:
            pass

        import shutil
        import subprocess

        if shutil.which("ffmpeg") is not None:
            proc = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", filepath, "-f", "wav", "pipe:1"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if proc.returncode == 0 and proc.stdout:
                sr, ch, n_frames, data_l, data_r, desc, smpl_loop = _decode_wav_data(proc.stdout, filepath)
                return SampleBuffer(
                    filepath=filepath,
                    sample_rate=sr,
                    channels=ch,
                    n_frames=n_frames,
                    data_l=data_l,
                    data_r=data_r,
                    format_desc=f"{ext[1:].upper()} (via ffmpeg)",
                    smpl_loop=smpl_loop,
                )

        raise ValueError(
            f"Cannot decode non-WAV audio '{filepath}'. "
            "Please install 'soundfile' (pip install soundfile) or ensure 'ffmpeg' is installed."
        )

    with open(filepath, "rb") as f:
        raw_data = f.read()

    sr, channels, n_frames, data_l, data_r, desc, smpl_loop = _decode_wav_data(raw_data, filepath)
    return SampleBuffer(
        filepath=filepath,
        sample_rate=sr,
        channels=channels,
        n_frames=n_frames,
        data_l=data_l,
        data_r=data_r,
        format_desc=desc,
        smpl_loop=smpl_loop,
    )


def get_sample(name_or_path: str) -> SampleBuffer:
    """Resolves and loads a sample, returning a cached SampleBuffer keyed by (abspath, mtime_ns, size)."""
    global _PCM_CACHE_BYTES
    resolved = resolve_sample_path(name_or_path)
    st = os.stat(resolved)
    pcm_key = (resolved, int(st.st_mtime_ns), int(st.st_size))
    cache = _get_active_cache()
    with _CACHE_LOCK:
        cached = cache.get(resolved)
        if cached is not None and cached[0] == pcm_key:
            if pcm_key in _PCM_CACHE:
                _PCM_CACHE.move_to_end(pcm_key)
            return cached[1]
        buf = _PCM_CACHE.get(pcm_key)
        if buf is not None:
            _PCM_CACHE.move_to_end(pcm_key)
            cache[resolved] = (pcm_key, buf)
            return buf

    # Decode outside lock or re-check under lock so concurrent threads work safely
    loaded = load_sample(resolved)
    with _CACHE_LOCK:
        buf = _PCM_CACHE.get(pcm_key)
        if buf is None:
            buf = loaded
            if _PCM_CACHE_MAX_BYTES > 0:
                buf_bytes = buf.nbytes
                while _PCM_CACHE and (_PCM_CACHE_BYTES + buf_bytes > _PCM_CACHE_MAX_BYTES):
                    _, evicted = _PCM_CACHE.popitem(last=False)
                    _PCM_CACHE_BYTES = max(0, _PCM_CACHE_BYTES - evicted.nbytes)
                if buf_bytes <= _PCM_CACHE_MAX_BYTES:
                    _PCM_CACHE[pcm_key] = buf
                    _PCM_CACHE_BYTES += buf_bytes
        else:
            _PCM_CACHE.move_to_end(pcm_key)
        cache[resolved] = (pcm_key, buf)
        return buf


def _read_wav_channels(filepath: str) -> int:
    """Returns channel count for an audio file without decoding PCM data when possible.

    Checks the active sample cache first (zero disk I/O), then parses only the
    RIFF/RIFX/RF64 + ``fmt `` chunk header. Falls back to ``get_sample(filepath).channels``
    for non-WAV files or unexpected/malformed headers.
    """
    resolved = os.path.abspath(filepath)
    cache = _get_active_cache()
    with _CACHE_LOCK:
        cached = cache.get(resolved)
        if cached is not None:
            return cached[1].channels

    try:
        with open(resolved, "rb") as f:
            hdr = f.read(12)
            if len(hdr) == 12 and hdr[8:12] == b"WAVE":
                riff_id = hdr[:4]
                if riff_id in (b"RIFF", b"RF64"):
                    endian = "<"
                elif riff_id == b"RIFX":
                    endian = ">"
                else:
                    endian = ""
                if endian:
                    while True:
                        chdr = f.read(8)
                        if len(chdr) < 8:
                            break
                        cid = chdr[:4]
                        csize = struct.unpack(f"{endian}I", chdr[4:8])[0]
                        if cid == b"fmt ":
                            if csize >= 4:
                                fmt_head = f.read(4)
                                if len(fmt_head) == 4:
                                    _tag, channels = struct.unpack(f"{endian}HH", fmt_head)
                                    if channels >= 1:
                                        return int(channels)
                            break
                        if riff_id == b"RF64" and csize == 0xFFFFFFFF:
                            break
                        skip = csize + (csize & 1)
                        if skip > 0:
                            f.seek(skip, os.SEEK_CUR)
    except Exception:
        pass

    return get_sample(filepath).channels


def clear_sample_cache() -> None:
    """Clears the in-memory sample and instrument caches."""
    global _PCM_CACHE_BYTES
    with _CACHE_LOCK:
        _INSTRUMENT_CACHE.clear()
        _PCM_CACHE.clear()
        _PCM_CACHE_BYTES = 0
        if _SESSION_PROVIDER is not None:
            try:
                sess = _SESSION_PROVIDER()
                if sess is not None:
                    if hasattr(sess, "instrument_cache") and sess.instrument_cache is not None:
                        sess.instrument_cache.clear()
                    if hasattr(sess, "sample_cache") and sess.sample_cache is not None:
                        sess.sample_cache.clear()
                        return
            except Exception:
                pass
        _SAMPLE_CACHE.clear()


_AUDIO_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3")

_DYNAMIC_LAYER_KEYS: Dict[str, float] = {
    "ppp": 0.10,
    "pp": 0.22,
    "soft": 0.22,
    "quiet": 0.22,
    "low": 0.22,
    "p": 0.30,
    "mp": 0.48,
    "mf": 0.62,
    "med": 0.62,
    "medium": 0.62,
    "mid": 0.62,
    "f": 0.76,
    "ff": 0.90,
    "loud": 0.90,
    "hard": 0.90,
    "high": 0.90,
    "fff": 1.00,
}

# Bounded note token: e.g. C4, F#3, Bb2, Cs4, Ef5, A0v1, C-1
_BOUNDED_NOTE_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Ga-g])([#b♯♭sSfF])?(-1|[0-9])(?:[vV](\d+))?(?![A-Za-z0-9])"
)
# CamelCase fallback: e.g. pianoC4, violinF#3
_CAMEL_NOTE_RE = re.compile(
    r"([A-G])([#b♯♭sS])?(-1|[0-9])(?:[vV](\d+))?(?![A-Za-z0-9])"
)
_EXPLICIT_MIDI_RE = re.compile(r"(?<![A-Za-z0-9])(?:midi|note)[_-]?(\d{1,3})(?![A-Za-z0-9])", re.IGNORECASE)
_REL_INDEX_RE = re.compile(r"^rel[_-]?(\d+)(?:[_-](.+))?$", re.IGNORECASE)
_REL_AFFIX_NOTE_RE = re.compile(
    r"^(?:rel|release)([A-Ga-g][#b♯♭sSfF]?(?:-1|[0-9])(?:[vV]\d+)?)$|"
    r"^([A-Ga-g][#b♯♭sSfF]?(?:-1|[0-9])(?:[vV]\d+)?)(?:rel|release)$",
    re.IGNORECASE,
)
_VEL_PREFIX_RE = re.compile(r"^(?:v|vel|velocity|vl|layer|lv)[_-]?(\d+)$", re.IGNORECASE)
_VEL_RANGE_RE = re.compile(r"^(\d{1,3})-(\d{1,3})$")
_RELEASE_TOKENS = frozenset({"rel", "release", "releases"})
_REGION_ALLOWED_KEYS = frozenset({"file", "root", "velocity", "release", "loop_start", "loop_end"})

_INSTRUMENT_CACHE: Dict[str, Tuple[Any, "SampleInstrumentMap"]] = {}


def normalize_velocity_value(velocity: Any, default: float = 0.5) -> float:
    """Normalizes a velocity specification into [0.0, 1.0].

    Accepts:
    - None (returns `default` clamped to [0.0, 1.0])
    - Normalized float in [0.0, 1.0] (or int 0 / 1)
    - MIDI velocity int/float in (1.0, 127.0] -> divided by 127.0
    - Dynamic marking string ('ppp', 'pp', 'p', 'mp', 'mf', 'f', 'ff', 'fff', 'soft', 'med', 'loud')
    """
    if velocity is None:
        return max(0.0, min(1.0, float(default)))
    if isinstance(velocity, str):
        key = _strip_colon(velocity).lower()
        if key in _DYNAMIC_LAYER_KEYS:
            return _DYNAMIC_LAYER_KEYS[key]
        valid = sorted(_DYNAMIC_LAYER_KEYS.keys())
        raise ValueError(
            f"Unknown velocity dynamic {velocity!r}. Valid dynamic markings: {valid} (or pass a number in 0.0..1.0 or MIDI 1..127)."
        )
    if isinstance(velocity, bool) or not isinstance(velocity, (int, float)):
        raise ValueError(
            f"velocity must be a number in [0.0, 1.0], MIDI [1, 127], or dynamic string, got {velocity!r}"
        )
    v = float(velocity)
    if not math.isfinite(v) or v < 0.0 or v > 127.0:
        raise ValueError(
            f"velocity must be between 0.0 and 1.0 (or MIDI 1..127), got {velocity!r}"
        )
    if v > 1.0:
        return min(1.0, v / 127.0)
    return v


def resolve_sample_instrument_dir(folder: str) -> str:
    """Resolves a multi-sample instrument folder name or path to an existing directory."""
    cleaned = _strip_colon(folder)
    cleaned_stripped = cleaned.rstrip("/\\")
    if not cleaned_stripped:
        raise ValueError("sample_instrument() folder path cannot be empty")

    searched: List[str] = []

    proj = get_active_project_path()
    if proj:
        for sub in ("", "samples", "audio"):
            cand = os.path.join(proj, sub, cleaned_stripped) if sub else os.path.join(proj, cleaned_stripped)
            searched.append(cand)
            if os.path.isdir(cand):
                return os.path.abspath(cand)

    searched.append(os.path.abspath(cleaned_stripped))
    if os.path.isdir(cleaned_stripped):
        return os.path.abspath(cleaned_stripped)

    for d in get_sample_dirs() + _bundled_samples_dirs():
        cand = os.path.join(d, cleaned_stripped)
        if cand not in searched:
            searched.append(cand)
        if os.path.isdir(cand):
            return os.path.abspath(cand)

    if os.path.isfile(cleaned_stripped):
        raise FileNotFoundError(
            f"sample_instrument() expected a directory of pitched samples or a .json region list, "
            f"but '{folder}' is a file. Use sample() for single audio files."
        )

    searched_msg = ", ".join(searched) if searched else "no search directories configured"
    raise FileNotFoundError(
        f"Sample instrument directory '{folder}' not found. Searched in: [{searched_msg}] "
        "(pass an absolute path, e.g. `os.path.join(os.path.dirname(__file__), 'samples')`, "
        "or call `use_sample_dir()` inside `run_track`)"
    )


def resolve_sample_instrument_json(path: str) -> str:
    """Resolves a `.json` region list path to an existing file."""
    cleaned = _strip_colon(path).strip()
    if not cleaned:
        raise ValueError("sample_instrument() region list path cannot be empty")

    searched: List[str] = []

    proj = get_active_project_path()
    if proj:
        for sub in ("", "samples", "audio"):
            cand = os.path.join(proj, sub, cleaned) if sub else os.path.join(proj, cleaned)
            searched.append(os.path.abspath(cand))
            if os.path.isfile(cand):
                return os.path.abspath(cand)

    direct_abs = os.path.abspath(cleaned)
    if direct_abs not in searched:
        searched.append(direct_abs)
    if os.path.isfile(cleaned):
        return direct_abs

    for d in get_sample_dirs() + _bundled_samples_dirs():
        cand = os.path.abspath(os.path.join(d, cleaned))
        if cand not in searched:
            searched.append(cand)
        if os.path.isfile(cand):
            return cand

    searched_msg = ", ".join(searched) if searched else "no search directories configured"
    raise FileNotFoundError(
        f"Sample instrument region list '{path}' not found. Searched in: [{searched_msg}]"
    )


def _resolve_region_file(file_str: str, base_dir: Optional[str], idx: int) -> str:
    """Resolves a region dict's `'file'` path against `base_dir` (for JSON) or project/cwd/sample dirs."""
    if os.path.isabs(file_str):
        if os.path.isfile(file_str):
            return os.path.abspath(file_str)
        raise FileNotFoundError(f"region[{idx}]: sample file not found: {file_str!r}")

    if base_dir is not None:
        cand = os.path.abspath(os.path.join(base_dir, file_str))
        if os.path.isfile(cand):
            return cand
        raise FileNotFoundError(
            f"region[{idx}]: sample file not found: {file_str!r} (resolved to {cand!r})"
        )

    searched: List[str] = []
    proj = get_active_project_path()
    if proj:
        for sub in ("", "samples", "audio"):
            cand = os.path.abspath(os.path.join(proj, sub, file_str) if sub else os.path.join(proj, file_str))
            searched.append(cand)
            if os.path.isfile(cand):
                return cand

    direct_abs = os.path.abspath(file_str)
    if direct_abs not in searched:
        searched.append(direct_abs)
    if os.path.isfile(file_str):
        return direct_abs

    for d in get_sample_dirs() + _bundled_samples_dirs():
        cand = os.path.abspath(os.path.join(d, file_str))
        if cand not in searched:
            searched.append(cand)
        if os.path.isfile(cand):
            return cand

    searched_msg = ", ".join(searched) if searched else "no search directories configured"
    raise FileNotFoundError(
        f"region[{idx}]: sample file not found: {file_str!r}. Searched in: [{searched_msg}]"
    )


def _parse_region_entry(
    entry: Any,
    idx: int,
    base_dir: Optional[str],
) -> Tuple["SampleRegion", Tuple[float, float, bool]]:
    """Validates and converts one region dict into `(SampleRegion, duplicate_key)`."""
    if not isinstance(entry, dict):
        raise ValueError(
            f"region[{idx}]: expected a dict, got {type(entry).__name__} ({entry!r})"
        )

    unknown = sorted(set(entry.keys()) - _REGION_ALLOWED_KEYS)
    if unknown:
        raise ValueError(
            f"region[{idx}]: unknown key(s) {unknown}; "
            f"valid keys are {sorted(_REGION_ALLOWED_KEYS)}"
        )

    if "file" not in entry:
        raise ValueError(f"region[{idx}]: missing required key 'file'")
    raw_file = entry["file"]
    if not isinstance(raw_file, str) or not raw_file.strip():
        raise ValueError(
            f"region[{idx}]: 'file' must be a non-empty path string, got {raw_file!r}"
        )
    resolved_file = _resolve_region_file(raw_file.strip(), base_dir, idx)

    if "root" not in entry:
        raise ValueError(f"region[{idx}]: missing required key 'root'")
    raw_root = entry["root"]
    if isinstance(raw_root, bool) or not isinstance(raw_root, (int, float)):
        raise ValueError(
            f"region[{idx}]: 'root' must be a finite MIDI number in [0, 127], got {raw_root!r}"
        )
    root_midi = float(raw_root)
    if not math.isfinite(root_midi) or root_midi < 0.0 or root_midi > 127.0:
        raise ValueError(
            f"region[{idx}]: 'root' must be a finite MIDI number in [0, 127], got {raw_root!r}"
        )

    raw_vel = entry.get("velocity", None)
    if raw_vel is None:
        layer_key = 0.5
        layer_label = "default"
    elif isinstance(raw_vel, str):
        vel_key = _strip_colon(raw_vel).lower()
        if vel_key not in _DYNAMIC_LAYER_KEYS:
            valid = sorted(_DYNAMIC_LAYER_KEYS.keys())
            raise ValueError(
                f"region[{idx}]: invalid 'velocity' {raw_vel!r}; "
                f"expected dynamic marking in {valid} or MIDI velocity in 1..127"
            )
        layer_key = _DYNAMIC_LAYER_KEYS[vel_key]
        layer_label = vel_key
    elif isinstance(raw_vel, bool) or not isinstance(raw_vel, (int, float)):
        raise ValueError(
            f"region[{idx}]: 'velocity' must be a dynamic string ('pp'..'ff') or MIDI velocity in 1..127, got {raw_vel!r}"
        )
    else:
        vel_num = float(raw_vel)
        if not math.isfinite(vel_num) or vel_num < 1.0 or vel_num > 127.0:
            raise ValueError(
                f"region[{idx}]: numeric 'velocity' must be a finite MIDI velocity in 1..127, got {raw_vel!r}"
            )
        layer_key = vel_num / 127.0
        layer_label = str(int(vel_num)) if vel_num == int(vel_num) else f"{vel_num:g}"

    raw_rel = entry.get("release", False)
    if not isinstance(raw_rel, bool):
        raise ValueError(
            f"region[{idx}]: 'release' must be a bool (True or False), got {raw_rel!r}"
        )
    is_release = bool(raw_rel)

    raw_ls = entry.get("loop_start", None)
    raw_le = entry.get("loop_end", None)
    loop_start: Optional[float] = None
    loop_end: Optional[float] = None
    if raw_ls is not None:
        try:
            loop_start = validate_sample_loop_bound(raw_ls, "loop_start")
        except ValueError as exc:
            raise ValueError(f"region[{idx}]: {exc}") from exc
    if raw_le is not None:
        try:
            loop_end = validate_sample_loop_bound(raw_le, "loop_end")
        except ValueError as exc:
            raise ValueError(f"region[{idx}]: {exc}") from exc
    if loop_start is not None and loop_end is not None and loop_start >= loop_end:
        raise ValueError(
            f"region[{idx}]: loop_start ({loop_start:g}s) must be strictly less than loop_end ({loop_end:g}s)"
        )

    reg = SampleRegion(
        filepath=resolved_file,
        midi_note=root_midi,
        layer_key=layer_key,
        layer_label=layer_label,
        is_release=is_release,
        loop_start=loop_start,
        loop_end=loop_end,
    )
    dup_key = (root_midi, round(layer_key, 9), is_release)
    return reg, dup_key


def is_region_list_json_file(path: str) -> bool:
    """Returns True if `path` is a `.json` file holding a non-empty list of region dicts (`file`, `root`)."""
    if not path.lower().endswith(".json") or not os.path.isfile(path):
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return False
    if not isinstance(data, list) or not data:
        return False
    for item in data:
        if not isinstance(item, dict):
            return False
        if "file" not in item or "root" not in item:
            return False
        if not set(item.keys()).issubset(_REGION_ALLOWED_KEYS):
            return False
    return True


def _find_dir_region_manifests(abs_dir: str) -> List[str]:
    """Returns sorted absolute paths of valid region-list `.json` manifests directly inside `abs_dir`."""
    manifests: List[str] = []
    try:
        entries = sorted(os.listdir(abs_dir))
    except OSError:
        return manifests
    for fname in entries:
        if fname.startswith(".") or not fname.lower().endswith(".json"):
            continue
        fpath = os.path.join(abs_dir, fname)
        if is_region_list_json_file(fpath):
            manifests.append(os.path.abspath(fpath))
    return manifests


def _extract_velocity_layer(
    tokens: List[str],
    note_midi: float,
) -> Optional[Tuple[float, str]]:
    """Extracts (layer_key, layer_label) from filename or directory tokens."""
    # Pass 1: explicit v1/vel1/layer1 or named dynamic (pp, mf, ff, soft, loud) or range (64-95)
    for tok in tokens:
        low = tok.lower()
        m_vel = _VEL_PREFIX_RE.match(low)
        if m_vel:
            num = int(m_vel.group(1))
            return (float(num), f"v{num}")
        if low in _DYNAMIC_LAYER_KEYS:
            return (_DYNAMIC_LAYER_KEYS[low], low)
        m_rng = _VEL_RANGE_RE.match(low)
        if m_rng:
            lo, hi = int(m_rng.group(1)), int(m_rng.group(2))
            if 0 <= lo <= 127 and 0 <= hi <= 127:
                return (0.5 * (lo + hi), low)

    # Pass 2: bare numeric velocity token (1..127) that isn't the MIDI note itself
    for tok in tokens:
        if tok.isdigit():
            val = int(tok)
            if 1 <= val <= 127 and val != int(round(note_midi)):
                return (float(val), f"v{val}")

    return None


def _parse_sample_filename_full(
    filepath: str,
    root_dir: Optional[str] = None,
) -> Optional[Tuple[float, float, str, bool]]:
    """Parses root MIDI note, velocity layer, and release flag from a sample filename.

    Returns:
        Tuple of (midi_note, layer_key, layer_label, is_release) or None if no pitch is recognizable.
    """
    ext = os.path.splitext(filepath)[1].lower()
    if ext not in _AUDIO_EXTENSIONS:
        return None

    stem = os.path.splitext(os.path.basename(filepath))[0]
    if not stem or stem.startswith("."):
        return None

    midi_val: Optional[float] = None
    attached_vel: Optional[Tuple[float, str]] = None
    rem_stem = stem
    is_release = False

    # 1. Check Salamander-style `rel<N>` / `rel_<N>` / `rel-<N>` (1..88 -> N+20, 89..127 -> N)
    m_rel_idx = _REL_INDEX_RE.match(stem)
    if m_rel_idx:
        idx_val = int(m_rel_idx.group(1))
        if 1 <= idx_val <= 88:
            midi_val = float(idx_val + 20)
            is_release = True
            rem_stem = m_rel_idx.group(2) or ""
        elif 89 <= idx_val <= 127 or idx_val == 0:
            midi_val = float(idx_val)
            is_release = True
            rem_stem = m_rel_idx.group(2) or ""

    # 2. Check affixed `relC4` / `C4rel` without separator
    scan_stem = stem
    if midi_val is None:
        m_affix = _REL_AFFIX_NOTE_RE.match(stem)
        if m_affix:
            scan_stem = m_affix.group(1) or m_affix.group(2) or stem
            is_release = True

    if midi_val is None:
        matches = list(_BOUNDED_NOTE_RE.finditer(scan_stem))
        if not matches:
            matches = list(_CAMEL_NOTE_RE.finditer(scan_stem))

        if matches:
            # Prefer uppercase note letter if multiple matches exist; otherwise take the last match
            upper_matches = [m for m in matches if m.group(1).isupper()]
            chosen = upper_matches[-1] if upper_matches else matches[-1]
            letter = chosen.group(1).upper()
            raw_acc = chosen.group(2) or ""
            octave = chosen.group(3)
            v_str = chosen.group(4)
            if raw_acc in ("#", "♯", "s", "S"):
                acc = "#"
            elif raw_acc in ("b", "♭", "f", "F"):
                acc = "b"
            else:
                acc = ""
            try:
                cand_midi = float(note_to_midi(f"{letter}{acc}{octave}"))
                if 0.0 <= cand_midi <= 127.0:
                    midi_val = cand_midi
                    if v_str is not None:
                        v_num = int(v_str)
                        attached_vel = (float(v_num), f"v{v_num}")
                    rem_stem = scan_stem[: chosen.start()] + "_" + scan_stem[chosen.end() :]
            except ValueError:
                pass

    if midi_val is None:
        m_explicit = _EXPLICIT_MIDI_RE.search(stem)
        if m_explicit:
            val = int(m_explicit.group(1))
            if 0 <= val <= 127:
                midi_val = float(val)
                rem_stem = stem[: m_explicit.start()] + "_" + stem[m_explicit.end() :]
        else:
            tokens = [t for t in re.split(r"[_.\-\s]+", stem) if t]
            for i, tok in enumerate(tokens):
                if tok.isdigit():
                    val = int(tok)
                    if 0 <= val <= 127:
                        midi_val = float(val)
                        rem_stem = "_".join(tokens[:i] + tokens[i + 1 :])
                        break

    if midi_val is None:
        return None

    stem_tokens = [t for t in re.split(r"[_.\-\s]+", rem_stem) if t]
    if any(t.lower() in _RELEASE_TOKENS for t in stem_tokens):
        is_release = True
        stem_tokens = [t for t in stem_tokens if t.lower() not in _RELEASE_TOKENS]

    dir_tokens: List[str] = []
    if root_dir is not None:
        try:
            rel_dir = os.path.relpath(os.path.dirname(filepath), root_dir)
            if rel_dir and rel_dir != ".":
                dir_tokens = [t for t in re.split(r"[_.\-\s/\\]+", rel_dir) if t]
                if any(t.lower() in _RELEASE_TOKENS for t in dir_tokens):
                    is_release = True
                    dir_tokens = [t for t in dir_tokens if t.lower() not in _RELEASE_TOKENS]
        except ValueError:
            pass

    if attached_vel is not None:
        return (midi_val, attached_vel[0], attached_vel[1], is_release)

    vel_info = _extract_velocity_layer(stem_tokens, midi_val)
    if vel_info is not None:
        return (midi_val, vel_info[0], vel_info[1], is_release)

    if dir_tokens:
        dir_vel = _extract_velocity_layer(dir_tokens, midi_val)
        if dir_vel is not None:
            return (midi_val, dir_vel[0], dir_vel[1], is_release)

    return (midi_val, 0.5, "default", is_release)


def parse_sample_filename(
    filepath: str,
    root_dir: Optional[str] = None,
) -> Optional[Tuple[float, float, str]]:
    """Parses root MIDI note and velocity layer from a sample filename.

    Returns:
        Tuple of (midi_note, layer_key, layer_label) or None if no pitch is recognizable.
    """
    parsed = _parse_sample_filename_full(filepath, root_dir=root_dir)
    if parsed is None:
        return None
    return (parsed[0], parsed[1], parsed[2])


def is_release_sample_filename(
    filepath: str,
    root_dir: Optional[str] = None,
) -> bool:
    """Returns True if `filepath` is a pitched release sample (`rel<N>`, `<note>_rel`, etc.)."""
    parsed = _parse_sample_filename_full(filepath, root_dir=root_dir)
    return bool(parsed is not None and parsed[3])


def is_velocity_dir_name(dirname: str) -> bool:
    """Returns True if `dirname` is a velocity layer or release subfolder name (e.g. 'pp', 'ff', 'v1', '64-95', 'rel')."""
    cleaned = dirname.strip()
    if not cleaned:
        return False
    if cleaned.lower() in _RELEASE_TOKENS:
        return True
    return _extract_velocity_layer([cleaned], -1.0) is not None


def is_pitched_sample_filename(filepath: str) -> bool:
    """Returns True if `filepath` is an audio file with an explicit pitch in its filename.

    Matches note tokens (e.g. 'C4.wav', 'piano_F#3_mf.wav', 'violinC4.wav', 'C-1.wav'),
    release samples ('rel1.flac'..'rel88.flac', 'C4_rel.wav', '60_rel.wav'),
    explicit MIDI tags ('midi_60.wav', 'note60.wav'), or filenames whose leading token
    is a MIDI note number 0..127 optionally followed only by velocity tokens ('60.wav', '60_v2.wav').
    Rejects unpitched one-shot names with trailing index numbers such as 'kick_01.wav'.
    """
    ext = os.path.splitext(filepath)[1].lower()
    if ext not in _AUDIO_EXTENSIONS:
        return False

    stem = os.path.splitext(os.path.basename(filepath))[0]
    if not stem or stem.startswith("."):
        return False

    m_rel_idx = _REL_INDEX_RE.match(stem)
    if m_rel_idx:
        idx_val = int(m_rel_idx.group(1))
        if 0 <= idx_val <= 127:
            return True

    scan_stem = stem
    m_affix = _REL_AFFIX_NOTE_RE.match(stem)
    if m_affix:
        scan_stem = m_affix.group(1) or m_affix.group(2) or stem

    matches = list(_BOUNDED_NOTE_RE.finditer(scan_stem))
    if not matches:
        matches = list(_CAMEL_NOTE_RE.finditer(scan_stem))
    if matches:
        upper_matches = [m for m in matches if m.group(1).isupper()]
        chosen = upper_matches[-1] if upper_matches else matches[-1]
        letter = chosen.group(1).upper()
        raw_acc = chosen.group(2) or ""
        octave = chosen.group(3)
        if raw_acc in ("#", "♯", "s", "S"):
            acc = "#"
        elif raw_acc in ("b", "♭", "f", "F"):
            acc = "b"
        else:
            acc = ""
        try:
            cand_midi = float(note_to_midi(f"{letter}{acc}{octave}"))
            if 0.0 <= cand_midi <= 127.0:
                return True
        except ValueError:
            pass

    m_explicit = _EXPLICIT_MIDI_RE.search(stem)
    if m_explicit:
        val = int(m_explicit.group(1))
        if 0 <= val <= 127:
            return True

    tokens = [t for t in re.split(r"[_.\-\s]+", stem) if t]
    if tokens and tokens[0].isdigit():
        val = int(tokens[0])
        if 0 <= val <= 127:
            rest = [t for t in tokens[1:] if t.lower() not in _RELEASE_TOKENS]
            if not rest or all(_extract_velocity_layer([t], float(val)) is not None for t in rest):
                return True

    return False


class SampleRegion:
    """A single pitched audio sample within a multi-sample instrument."""

    def __init__(
        self,
        filepath: str,
        midi_note: float,
        layer_key: float = 0.5,
        layer_label: str = "default",
        is_release: Optional[bool] = None,
        loop_start: Optional[float] = None,
        loop_end: Optional[float] = None,
    ):
        self.filepath = filepath
        self.midi_note = float(midi_note)
        self.layer_key = float(layer_key)
        self.layer_label = layer_label
        self.is_release: bool = (
            bool(is_release) if is_release is not None else is_release_sample_filename(filepath)
        )
        self.loop_start: Optional[float] = float(loop_start) if loop_start is not None else None
        self.loop_end: Optional[float] = float(loop_end) if loop_end is not None else None

    @property
    def path(self) -> str:
        return self.filepath

    @property
    def root_midi(self) -> float:
        return self.midi_note

    def __repr__(self) -> str:
        rel_str = ", release=True" if self.is_release else ""
        loop_str = ""
        if self.loop_start is not None or self.loop_end is not None:
            loop_str = f", loop=({self.loop_start!r}, {self.loop_end!r})"
        return (
            f"SampleRegion(file={os.path.basename(self.filepath)!r}, "
            f"midi={self.midi_note:g}, layer={self.layer_label!r}{rel_str}{loop_str})"
        )


class SampleInstrumentMap:
    """Maps target pitches and velocities to the nearest pitched WAV and rate shift."""

    def __init__(
        self,
        folder_path: str,
        regions: List[SampleRegion],
        release_regions: Optional[List[SampleRegion]] = None,
        *,
        base_dir: Optional[str] = None,
        from_region_list: bool = False,
        manifest_path: Optional[str] = None,
    ):
        sustain_regs = [r for r in regions if not getattr(r, "is_release", False)]
        rel_regs = [r for r in regions if getattr(r, "is_release", False)]
        if release_regions is not None:
            for r in release_regions:
                if r not in rel_regs:
                    rel_regs.append(r)

        if not sustain_regs and not rel_regs:
            raise ValueError(
                f"No pitched audio samples found in '{folder_path}'. "
                "Expected audio files (.wav, .flac, .ogg, .mp3) with note names "
                "(e.g. 'C4.wav', 'F#3_mf.wav', 'A0v1.wav') or MIDI numbers (e.g. '60.wav') in their filenames."
            )
        self.folder_path = folder_path
        if base_dir is not None:
            self._base_dir = os.path.abspath(base_dir)
        elif os.path.isfile(folder_path):
            self._base_dir = os.path.dirname(os.path.abspath(folder_path))
        else:
            self._base_dir = folder_path
        self._from_region_list = bool(from_region_list)
        self.manifest_path: Optional[str] = os.path.abspath(manifest_path) if manifest_path else None
        self.regions: List[SampleRegion] = list(sustain_regs)
        by_midi: Dict[float, List[SampleRegion]] = {}
        for r in self.regions:
            by_midi.setdefault(r.midi_note, []).append(r)
        for m in by_midi:
            by_midi[m].sort(key=lambda reg: (reg.layer_key, reg.filepath))
        self.regions_by_midi: Dict[float, List[SampleRegion]] = by_midi
        self.sorted_notes: List[float] = sorted(by_midi.keys())

        rel_regs.sort(key=lambda reg: (reg.midi_note, reg.layer_key, reg.filepath))
        self.release_regions: List[SampleRegion] = rel_regs
        rel_by_midi: Dict[float, List[SampleRegion]] = {}
        for r in self.release_regions:
            rel_by_midi.setdefault(r.midi_note, []).append(r)
        for m in rel_by_midi:
            rel_by_midi[m].sort(key=lambda reg: (reg.layer_key, reg.filepath))
        self.release_by_midi: Dict[float, List[SampleRegion]] = rel_by_midi
        self.sorted_release_notes: List[float] = sorted(rel_by_midi.keys())

        self._norm_gains: Dict[str, float] = {}
        self._norm_lock = threading.RLock()
        self._mixed_channels: Optional[bool] = None
        self._release_mixed_channels: Optional[bool] = None

    @property
    def folder(self) -> str:
        return self.folder_path

    @property
    def directory(self) -> str:
        return self.folder_path

    @property
    def pitches(self) -> List[float]:
        return self.sorted_notes

    @property
    def root_notes(self) -> Tuple[Union[int, float], ...]:
        return tuple(int(m) if m == int(m) else m for m in self.sorted_notes)

    @property
    def by_pitch(self) -> Dict[float, List[SampleRegion]]:
        return self.regions_by_midi

    @classmethod
    def from_directory(cls, folder_path: str) -> "SampleInstrumentMap":
        """Builds a SampleInstrumentMap from `folder_path`, auto-detecting a single region-list `.json` manifest."""
        abs_dir = os.path.abspath(folder_path)
        if not os.path.isdir(abs_dir):
            raise FileNotFoundError(
                f"Sample instrument directory not found: {folder_path} "
                "(pass an absolute path, e.g. `os.path.join(os.path.dirname(__file__), 'samples')`, "
                "or call `use_sample_dir()` inside `run_track`)"
            )

        manifests = _find_dir_region_manifests(abs_dir)
        if len(manifests) == 1:
            return cls.from_json(manifests[0], source_label=abs_dir)
        if len(manifests) > 1:
            names = [os.path.basename(p) for p in manifests]
            raise ValueError(
                f"Sample instrument directory '{folder_path}' contains multiple region-list .json manifests "
                f"({names}); pass an explicit .json manifest path to sample_instrument()."
            )

        sustain_regions: List[SampleRegion] = []
        release_regions: List[SampleRegion] = []
        for root, dirs, files in os.walk(abs_dir):
            dirs.sort()
            for fname in sorted(files):
                if fname.startswith("."):
                    continue
                fpath = os.path.join(root, fname)
                parsed = _parse_sample_filename_full(fpath, root_dir=abs_dir)
                if parsed is not None:
                    midi_note, layer_key, layer_label, is_rel = parsed
                    reg = SampleRegion(
                        filepath=fpath,
                        midi_note=midi_note,
                        layer_key=layer_key,
                        layer_label=layer_label,
                        is_release=is_rel,
                    )
                    if is_rel:
                        release_regions.append(reg)
                    else:
                        sustain_regions.append(reg)
        return cls(abs_dir, sustain_regions, release_regions=release_regions, base_dir=abs_dir)

    @classmethod
    def from_regions(
        cls,
        regions: Sequence[Dict[str, Any]],
        *,
        base_dir: Optional[str] = None,
        source_label: str = "regions",
        manifest_path: Optional[str] = None,
    ) -> "SampleInstrumentMap":
        """Builds a SampleInstrumentMap from an explicit list of region dicts."""
        if not isinstance(regions, (list, tuple)):
            raise ValueError(
                f"sample_instrument() region list must be a list of dicts, got {type(regions).__name__}"
            )
        if not regions:
            raise ValueError("sample_instrument() region list cannot be empty")

        sustain_regions: List[SampleRegion] = []
        release_regions: List[SampleRegion] = []
        seen: Dict[Tuple[float, float, bool], int] = {}
        for idx, entry in enumerate(regions):
            reg, dup_key = _parse_region_entry(entry, idx, base_dir)
            if dup_key in seen:
                prev_idx = seen[dup_key]
                raise ValueError(
                    f"region[{idx}]: duplicate (root={reg.midi_note:g}, velocity={reg.layer_label!r}, "
                    f"release={reg.is_release}) already defined at region[{prev_idx}]"
                )
            seen[dup_key] = idx
            if reg.is_release:
                release_regions.append(reg)
            else:
                sustain_regions.append(reg)

        eff_base = (
            os.path.abspath(base_dir)
            if base_dir is not None
            else (get_active_project_path() or os.getcwd())
        )
        return cls(
            source_label,
            sustain_regions,
            release_regions=release_regions,
            base_dir=eff_base,
            from_region_list=True,
            manifest_path=manifest_path,
        )

    @classmethod
    def from_json(
        cls,
        json_path: str,
        *,
        source_label: Optional[str] = None,
    ) -> "SampleInstrumentMap":
        """Loads and validates a `.json` region list file into a SampleInstrumentMap."""
        abs_json = os.path.abspath(json_path)
        if not os.path.isfile(abs_json):
            raise FileNotFoundError(f"Sample instrument region list not found: {json_path}")
        try:
            with open(abs_json, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in sample instrument region list {json_path!r}: {exc}"
            ) from exc
        if not isinstance(data, list):
            raise ValueError(
                f"Sample instrument region list {json_path!r} must be a JSON array of region dicts, "
                f"got {type(data).__name__}"
            )
        return cls.from_regions(
            data,
            base_dir=os.path.dirname(abs_json),
            source_label=source_label if source_label is not None else abs_json,
            manifest_path=abs_json,
        )

    def _rel_filepath(self, filepath: str) -> str:
        try:
            return os.path.relpath(filepath, self._base_dir).replace("\\", "/")
        except ValueError:
            return filepath.replace("\\", "/")

    @property
    def display_name(self) -> str:
        base = os.path.basename(self.folder_path.rstrip("/\\"))
        if base.lower().endswith(".json"):
            return os.path.splitext(base)[0]
        return base or "regions"

    @staticmethod
    def _effective_layers(layers: List[SampleRegion]) -> List[SampleRegion]:
        """Collapses multiple 'default'-labelled regions at one pitch to a single deterministic region."""
        out: List[SampleRegion] = []
        seen_default = False
        for reg in layers:
            if reg.layer_label == "default":
                if seen_default:
                    continue
                seen_default = True
            out.append(reg)
        return out

    def mapping_warnings(self, folder_label: Optional[str] = None) -> List[str]:
        """Returns mapping warnings for multiple 'default' regions at one pitch or parsed roots below MIDI 12."""
        if getattr(self, "_from_region_list", False):
            return []
        label = (
            folder_label
            if folder_label
            else self.display_name
        )
        warnings: List[str] = []

        dup_by_midi: Dict[float, List[SampleRegion]] = {}
        for by_midi in (self.regions_by_midi, self.release_by_midi):
            for midi_val in sorted(by_midi.keys()):
                defaults = [r for r in by_midi[midi_val] if r.layer_label == "default"]
                if len(defaults) > 1:
                    dup_by_midi.setdefault(midi_val, []).extend(defaults)
        dup_default_pitches = sorted(dup_by_midi.items(), key=lambda item: item[0])

        if dup_default_pitches:
            first_midi, first_regs = dup_default_pitches[0]
            pitch_str = f"{midi_to_note(round(first_midi))} (MIDI {first_midi:g})"
            rel_files = [
                os.path.relpath(r.filepath, self.folder_path).replace("\\", "/")
                for r in first_regs
            ]
            shown = ", ".join(repr(f) for f in rel_files[:3])
            extra = f" (+{len(rel_files) - 3} more)" if len(rel_files) > 3 else ""
            if len(dup_default_pitches) == 1:
                chosen = rel_files[0]
                warnings.append(
                    f"sample_instrument({label!r}): pitch {pitch_str} has {len(first_regs)} unlabelled "
                    f"('default') regions ({shown}{extra}); picking {chosen!r} without crossfade; "
                    "rename with velocity tokens ('pp'..'ff', 'v1'..'vN') or note names"
                )
            else:
                warnings.append(
                    f"sample_instrument({label!r}): {len(dup_default_pitches)} pitches "
                    f"(e.g. {pitch_str}: {shown}{extra}) have multiple unlabelled ('default') regions; "
                    "picking one per pitch without crossfade; "
                    "rename with velocity tokens ('pp'..'ff', 'v1'..'vN') or note names"
                )

        low_regions = sorted(
            [r for r in (self.regions + self.release_regions) if r.midi_note < 12.0],
            key=lambda r: (r.midi_note, r.filepath),
        )
        if low_regions:
            first_midi = low_regions[0].midi_note
            pitch_str = f"{midi_to_note(round(first_midi))} (MIDI {first_midi:g})"
            rel_files = [
                os.path.relpath(r.filepath, self.folder_path).replace("\\", "/")
                for r in low_regions
            ]
            shown = ", ".join(repr(f) for f in rel_files[:3])
            extra = f" (+{len(rel_files) - 3} more)" if len(rel_files) > 3 else ""
            if len(low_regions) == 1:
                warnings.append(
                    f"sample_instrument({label!r}): parsed root {pitch_str} is below MIDI 12 "
                    f"for {shown} (likely an index counter, not a pitch); "
                    "rename with note names (e.g. 'C4') or velocity tokens ('pp'..'ff', 'v1'..'vN')"
                )
            else:
                warnings.append(
                    f"sample_instrument({label!r}): {len(low_regions)} files have parsed roots below MIDI 12 "
                    f"(e.g. {pitch_str}: {shown}{extra}; likely index counters, not pitches); "
                    "rename with note names (e.g. 'C4') or velocity tokens ('pp'..'ff', 'v1'..'vN')"
                )

        return warnings

    def select_release(
        self,
        target_midi: float,
        velocity: Any = 0.5,
    ) -> Optional[Tuple[SampleRegion, float]]:
        """Selects the nearest release sample region and returns (region, semitone_shift), or None."""
        if not self.sorted_release_notes:
            return None
        t_midi = float(target_midi)
        best_midi = min(self.sorted_release_notes, key=lambda m: (abs(t_midi - m), -m))
        layers = self._effective_layers(self.release_by_midi[best_midi])
        vel = normalize_velocity_value(velocity, default=0.5)
        if (
            len(layers) > 1
            and all(
                reg.layer_label in _DYNAMIC_LAYER_KEYS
                or (not reg.layer_label.startswith("v") and 0.0 <= reg.layer_key <= 1.0)
                for reg in layers
            )
            and len({reg.layer_key for reg in layers}) == len(layers)
        ):
            region = min(layers, key=lambda reg: (abs(vel - reg.layer_key), -reg.layer_key))
        else:
            idx = min(len(layers) - 1, max(0, int(vel * len(layers))))
            region = layers[idx]
        semitone_shift = t_midi - region.midi_note
        return region, semitone_shift

    def select(self, target_midi: float, velocity: Any = 0.5) -> Tuple[SampleRegion, float]:
        """Selects the nearest sample region and returns (region, semitone_shift).

        Ties between equidistant root notes break toward the higher sample so playback
        shifts downward rather than stretching upward.
        """
        if not self.sorted_notes and self.sorted_release_notes:
            rel_res = self.select_release(target_midi, velocity=velocity)
            assert rel_res is not None
            return rel_res
        t_midi = float(target_midi)
        best_midi = min(self.sorted_notes, key=lambda m: (abs(t_midi - m), -m))
        layers = self._effective_layers(self.regions_by_midi[best_midi])
        vel = normalize_velocity_value(velocity, default=0.5)
        if (
            len(layers) > 1
            and all(
                reg.layer_label in _DYNAMIC_LAYER_KEYS
                or (not reg.layer_label.startswith("v") and 0.0 <= reg.layer_key <= 1.0)
                for reg in layers
            )
            and len({reg.layer_key for reg in layers}) == len(layers)
        ):
            region = min(layers, key=lambda reg: (abs(vel - reg.layer_key), -reg.layer_key))
        else:
            idx = min(len(layers) - 1, max(0, int(vel * len(layers))))
            region = layers[idx]
        semitone_shift = t_midi - region.midi_note
        return region, semitone_shift

    resolve = select

    def select_xfade(
        self,
        target_midi: float,
        velocity: Any = 0.5,
    ) -> Tuple[List[Tuple[SampleRegion, float]], float]:
        """Selects one or two velocity layers with equal-power crossfade weights.

        For string dynamic labels (e.g. 'mf'), keeps nearest-layer selection with weight 1.0.
        For numeric velocities between two layer centres, returns `([(reg_lo, w_lo), (reg_hi, w_hi)], semitone_shift)`
        where `w_lo = cos(t * pi / 2)` and `w_hi = sin(t * pi / 2)` (`w_lo**2 + w_hi**2 == 1.0`).
        At or beyond the outermost layer centres, returns a single layer with weight 1.0.
        """
        if not self.sorted_notes and self.sorted_release_notes:
            rel_res = self.select_release(target_midi, velocity=velocity)
            assert rel_res is not None
            return [(rel_res[0], 1.0)], rel_res[1]
        if isinstance(velocity, str):
            region, semitone_shift = self.select(target_midi, velocity=velocity)
            return [(region, 1.0)], semitone_shift

        t_midi = float(target_midi)
        best_midi = min(self.sorted_notes, key=lambda m: (abs(t_midi - m), -m))
        layers = self._effective_layers(self.regions_by_midi[best_midi])
        vel = normalize_velocity_value(velocity, default=0.5)
        semitone_shift = t_midi - layers[0].midi_note

        n_layers = len(layers)
        if n_layers == 1:
            return [(layers[0], 1.0)], semitone_shift

        if (
            all(
                reg.layer_label in _DYNAMIC_LAYER_KEYS
                or (not reg.layer_label.startswith("v") and 0.0 <= reg.layer_key <= 1.0)
                for reg in layers
            )
            and len({reg.layer_key for reg in layers}) == n_layers
        ):
            centres = [float(reg.layer_key) for reg in layers]
        else:
            centres = [(i + 0.5) / n_layers for i in range(n_layers)]

        if vel <= centres[0]:
            return [(layers[0], 1.0)], semitone_shift
        if vel >= centres[-1]:
            return [(layers[-1], 1.0)], semitone_shift

        for i in range(n_layers - 1):
            c_lo = centres[i]
            c_hi = centres[i + 1]
            if c_lo <= vel <= c_hi:
                span = c_hi - c_lo
                if span <= 1e-12:
                    return [(layers[i], 1.0)], semitone_shift
                t = (vel - c_lo) / span
                w_lo = math.cos(t * math.pi * 0.5)
                w_hi = math.sin(t * math.pi * 0.5)
                if w_hi < 1e-6:
                    return [(layers[i], 1.0)], semitone_shift
                if w_lo < 1e-6:
                    return [(layers[i + 1], 1.0)], semitone_shift
                if layers[i].filepath == layers[i + 1].filepath:
                    return [(layers[i], 1.0)], semitone_shift
                return [(layers[i], w_lo), (layers[i + 1], w_hi)], semitone_shift

        return [(layers[-1], 1.0)], semitone_shift

    def _has_mixed_channels(self, *, is_release: bool = False) -> bool:
        """Returns True if the instrument mixes mono (<=1 ch) and stereo (>1 ch) regions."""
        attr = "_release_mixed_channels" if is_release else "_mixed_channels"
        cached = getattr(self, attr, None)
        if cached is not None:
            return bool(cached)
        pool = self.release_regions if is_release else self.regions
        has_mono = False
        has_stereo = False
        for reg in pool:
            if _read_wav_channels(reg.filepath) > 1:
                has_stereo = True
            else:
                has_mono = True
            if has_mono and has_stereo:
                break
        res = has_mono and has_stereo
        setattr(self, attr, res)
        return res

    def normalization_gain(
        self,
        region: SampleRegion,
        target_rms: float = TARGET_SAMPLE_ACTIVE_RMS,
        max_peak: float = MAX_SAMPLE_NORMALIZED_PEAK,
    ) -> float:
        """Returns linear normalization gain for `region`, preserving velocity layer ordering (`p < mf < f`).

        For pitches with a single velocity layer, normalizes to `target_rms` (capped by
        `max_peak`). For multi-velocity pitches, the highest velocity layer targets
        `target_rms` and lower layers scale linearly from `MIN_VELOCITY_LAYER_SCALE`
        up to `1.0` while capping both active RMS and peak below the next higher layer.
        When an instrument mixes mono (`-3 dB` constant-power center pan law) and stereo
        (`0 dB` balance center law) regions, stereo targets are compensated by `1/sqrt(2)`
        (`-3.0 dB`) so velocity sweeps and cross-pitch playback stay balanced at center pan.
        """
        use_cache = target_rms == TARGET_SAMPLE_ACTIVE_RMS and max_peak == MAX_SAMPLE_NORMALIZED_PEAK
        if use_cache and region.filepath in self._norm_gains:
            return self._norm_gains[region.filepath]

        with self._norm_lock:
            if use_cache and region.filepath in self._norm_gains:
                return self._norm_gains[region.filepath]

            is_rel = bool(getattr(region, "is_release", False))
            mixed_ch = self._has_mixed_channels(is_release=is_rel)
            mono_center = 1.0 / math.sqrt(2.0)

            if is_rel:
                raw_layers = self.release_by_midi.get(region.midi_note)
            else:
                raw_layers = self.regions_by_midi.get(region.midi_note)
            layers = self._effective_layers(raw_layers) if raw_layers else raw_layers
            if not layers or len(layers) <= 1:
                buf = get_sample(region.filepath)
                pan_comp = mono_center if (mixed_ch and buf.channels > 1) else 1.0
                gain = buf.normalization_gain(
                    target_rms=float(target_rms) * pan_comp,
                    max_peak=float(max_peak) * pan_comp,
                )
                if use_cache:
                    self._norm_gains[region.filepath] = gain
                return gain

            n_layers = len(layers)
            gains: Dict[str, float] = {}
            prev_scale = 1.0
            prev_eff_rms: Optional[float] = None
            prev_eff_peak: Optional[float] = None
            ref_center = mono_center if mixed_ch else 1.0

            for i in range(n_layers - 1, -1, -1):
                reg = layers[i]
                buf = get_sample(reg.filepath)
                ch_pan = (1.0 if buf.channels > 1 else mono_center) if mixed_ch else 1.0
                scale_i = MIN_VELOCITY_LAYER_SCALE + (1.0 - MIN_VELOCITY_LAYER_SCALE) * (i / (n_layers - 1))
                eff_target_rms = float(target_rms) * ref_center * scale_i
                eff_max_peak = float(max_peak) * ref_center * scale_i
                if prev_eff_rms is not None and prev_eff_rms > 1e-6:
                    step_ratio = scale_i / prev_scale
                    eff_target_rms = min(eff_target_rms, prev_eff_rms * step_ratio)
                if max_peak > 0.0 and prev_eff_peak is not None and prev_eff_peak > 1e-6:
                    step_ratio = scale_i / prev_scale
                    eff_max_peak = min(eff_max_peak, prev_eff_peak * step_ratio)
                layer_target_rms = eff_target_rms / ch_pan
                layer_max_peak = eff_max_peak / ch_pan
                g = buf.normalization_gain(target_rms=layer_target_rms, max_peak=layer_max_peak)
                gains[reg.filepath] = g
                prev_scale = scale_i
                prev_eff_rms = buf.active_rms * g * ch_pan
                prev_eff_peak = buf.peak * g * ch_pan

            if use_cache:
                self._norm_gains.update(gains)
            if region.filepath in gains:
                return gains[region.filepath]
            buf = get_sample(region.filepath)
            pan_comp = mono_center if (mixed_ch and buf.channels > 1) else 1.0
            return buf.normalization_gain(
                target_rms=float(target_rms) * pan_comp,
                max_peak=float(max_peak) * pan_comp,
            )

    def inspect_summary(
        self,
        name: Optional[str] = None,
        rel_path: Optional[str] = None,
        analyze_audio: bool = True,
    ) -> Dict[str, Any]:
        """Returns a structured summary of this sample instrument folder or region list for `monochord inspect`."""
        inst_name = name if name is not None else self.display_name
        inst_rel = rel_path if rel_path is not None else inst_name
        roots = list(self.root_notes)
        root_names = [f"{midi_to_note(round(m))} ({m:g})" for m in roots]
        if roots:
            min_midi, max_midi = roots[0], roots[-1]
            note_range: List[Union[int, float]] = [min_midi, max_midi]
            note_range_names = [
                f"{midi_to_note(round(min_midi))} ({min_midi:g})",
                f"{midi_to_note(round(max_midi))} ({max_midi:g})",
            ]
        else:
            note_range = []
            note_range_names = []

        gaps: List[Dict[str, Any]] = []
        max_gap: Union[int, float] = 0
        for i in range(len(roots) - 1):
            a, b = roots[i], roots[i + 1]
            diff = round(float(b - a), 4)
            diff_val: Union[int, float] = int(diff) if diff == int(diff) else diff
            if diff_val > max_gap:
                max_gap = diff_val
            if diff > 1.0:
                gaps.append(
                    {
                        "from_midi": a,
                        "to_midi": b,
                        "from": midi_to_note(round(a)),
                        "to": midi_to_note(round(b)),
                        "semitones": diff_val,
                    }
                )

        layer_order: Dict[str, float] = {}
        for r in self.regions:
            lbl = r.layer_label
            if lbl not in layer_order or r.layer_key < layer_order[lbl]:
                layer_order[lbl] = r.layer_key
        non_default = [lbl for lbl in layer_order if lbl != "default"]
        if non_default:
            velocity_layers = sorted(non_default, key=lambda lbl: (layer_order[lbl], lbl))
        else:
            velocity_layers = ["default"]

        shortest_dur: Optional[float] = None
        shortest_sample = ""
        longest_dur: Optional[float] = None
        sorted_regions = sorted(self.regions, key=lambda reg: (reg.root_midi, reg.layer_key, reg.filepath))
        region_entries: List[Dict[str, Any]] = []
        layer_dbs: Dict[str, List[float]] = {}
        all_rms_dbs: List[float] = []

        for r in sorted_regions:
            buf = get_sample(r.filepath)
            dur = float(buf.duration)
            rel_file = self._rel_filepath(r.filepath)
            if shortest_dur is None or dur < shortest_dur or (dur == shortest_dur and rel_file < shortest_sample):
                shortest_dur = dur
                shortest_sample = rel_file
            if longest_dur is None or dur > longest_dur:
                longest_dur = dur

            midi_val: Union[int, float] = int(r.root_midi) if r.root_midi == int(r.root_midi) else r.root_midi
            layer_lbl = r.layer_label or "default"
            reg_entry: Dict[str, Any] = {
                "file": rel_file,
                "note": midi_to_note(round(r.root_midi)),
                "midi": midi_val,
                "layer": layer_lbl,
                "sample_rate": int(buf.sample_rate),
                "channels": int(buf.channels),
                "duration_sec": round(dur, 3),
            }
            if analyze_audio:
                rms_db = buf.active_rms_db
                reg_entry["active_rms_db"] = rms_db
                layer_dbs.setdefault(layer_lbl, []).append(rms_db)
                all_rms_dbs.append(rms_db)
                loop_m = buf.get_loop_metrics(loop_start=r.loop_start, loop_end=r.loop_end)
                reg_entry["loop_start_s"] = round(float(loop_m["loop_start_s"]), 3)
                reg_entry["loop_end_s"] = round(float(loop_m["loop_end_s"]), 3)
                reg_entry["loop_duration_s"] = round(float(loop_m["loop_duration_s"]), 3)
                reg_entry["loop_drop_db"] = round(float(loop_m["loop_drop_db"]), 1)
                reg_entry["loop_excursion_db"] = round(float(loop_m["loop_excursion_db"]), 1)
                reg_entry["loop_steady"] = bool(loop_m["loop_steady"])
            region_entries.append(reg_entry)

        rel_roots: List[Union[int, float]] = [
            int(m) if m == int(m) else m for m in self.sorted_release_notes
        ]
        if rel_roots:
            min_rel_midi, max_rel_midi = rel_roots[0], rel_roots[-1]
            release_note_range: List[Union[int, float]] = [min_rel_midi, max_rel_midi]
            release_note_range_names = [
                f"{midi_to_note(round(min_rel_midi))} ({min_rel_midi:g})",
                f"{midi_to_note(round(max_rel_midi))} ({max_rel_midi:g})",
            ]
        else:
            release_note_range = []
            release_note_range_names = []

        release_region_entries: List[Dict[str, Any]] = []
        for r in self.release_regions:
            buf = get_sample(r.filepath)
            dur = float(buf.duration)
            rel_file = self._rel_filepath(r.filepath)
            midi_val = int(r.root_midi) if r.root_midi == int(r.root_midi) else r.root_midi
            layer_lbl = r.layer_label or "default"
            rel_entry: Dict[str, Any] = {
                "file": rel_file,
                "note": midi_to_note(round(r.root_midi)),
                "midi": midi_val,
                "layer": layer_lbl,
                "sample_rate": int(buf.sample_rate),
                "channels": int(buf.channels),
                "duration_sec": round(dur, 3),
            }
            if analyze_audio:
                rel_entry["active_rms_db"] = buf.active_rms_db
            release_region_entries.append(rel_entry)

        warnings: List[str] = self.mapping_warnings(
            folder_label=inst_rel if (inst_rel and inst_rel != ".") else inst_name
        )
        summary: Dict[str, Any] = {
            "name": inst_name,
            "rel_path": inst_rel,
            "abs_path": self.folder_path,
            "sample_count": len(self.regions),
            "pitch_count": len(roots),
            "root_notes": roots,
            "root_note_names": root_names,
            "note_range": note_range,
            "note_range_names": note_range_names,
            "max_gap_semitones": max_gap,
            "gaps": gaps,
            "velocity_layers": velocity_layers,
            "shortest_sample_sec": round(shortest_dur, 3) if shortest_dur is not None else 0.0,
            "shortest_sample": shortest_sample,
            "longest_sample_sec": round(longest_dur, 3) if longest_dur is not None else 0.0,
            "regions": region_entries,
            "release_sample_count": len(self.release_regions),
            "release_pitch_count": len(rel_roots),
            "release_root_notes": rel_roots,
            "release_note_range": release_note_range,
            "release_note_range_names": release_note_range_names,
            "release_regions": release_region_entries,
            "warnings": warnings,
        }

        if analyze_audio:
            ordered_layers = [lbl for lbl in velocity_layers if lbl in layer_dbs] + [
                lbl for lbl in sorted(layer_dbs) if lbl not in velocity_layers
            ]
            layer_rms_db: Dict[str, Dict[str, Any]] = {}
            for lbl in ordered_layers:
                dbs = layer_dbs[lbl]
                valid_l_dbs = [d for d in dbs if d > -120.0] or dbs
                l_min = round(min(valid_l_dbs), 1)
                l_max = round(max(valid_l_dbs), 1)
                l_mean = round(sum(valid_l_dbs) / len(valid_l_dbs), 1)
                layer_rms_db[lbl] = {
                    "min_db": l_min,
                    "max_db": l_max,
                    "mean_db": l_mean,
                    "spread_db": round(l_max - l_min, 1),
                    "count": len(dbs),
                }

            valid_all = [d for d in all_rms_dbs if d > -120.0]
            if valid_all:
                min_db = round(min(valid_all), 1)
                max_db = round(max(valid_all), 1)
                spread_db = round(max_db - min_db, 1)
                if len(layer_rms_db) > 1:
                    wide_spread = any(
                        float(st["spread_db"]) > 12.0 for st in layer_rms_db.values()
                    )
                else:
                    wide_spread = bool(spread_db > 12.0)
                active_rms_db_range: List[float] = [min_db, max_db]
            else:
                min_db = -120.0
                max_db = -120.0
                spread_db = 0.0
                wide_spread = False
                active_rms_db_range = []

            if len(layer_rms_db) > 1:
                for lbl, l_stats in layer_rms_db.items():
                    if float(l_stats["spread_db"]) > 12.0:
                        warnings.append(
                            f"velocity layer '{lbl}' has {l_stats['spread_db']:.1f} dB active RMS spread "
                            f"across notes ({l_stats['min_db']:.1f} to {l_stats['max_db']:.1f} dB); "
                            f"trim outlier files in layer '{lbl}'"
                        )
                vel_ordered_layers = [lbl for lbl in velocity_layers if lbl in layer_rms_db]
                for idx_l in range(len(vel_ordered_layers) - 1):
                    lo_lbl = vel_ordered_layers[idx_l]
                    hi_lbl = vel_ordered_layers[idx_l + 1]
                    lo_mean = float(layer_rms_db[lo_lbl]["mean_db"])
                    hi_mean = float(layer_rms_db[hi_lbl]["mean_db"])
                    if lo_mean > hi_mean:
                        warnings.append(
                            f"inverted velocity layers: '{lo_lbl}' ({lo_mean:.1f} dB mean active RMS) "
                            f"is louder than higher velocity layer '{hi_lbl}' ({hi_mean:.1f} dB)"
                        )
            elif wide_spread:
                warnings.append(
                    f"{spread_db:.1f} dB active RMS spread ({min_db:.1f} to {max_db:.1f} dB); "
                    "pass normalize=True to sample_instrument() to equalize region levels"
                )

            loop_durs = [float(r["loop_duration_s"]) for r in region_entries if "loop_duration_s" in r]
            loop_drops = [
                max(float(r.get("loop_drop_db", 0.0)), float(r.get("loop_excursion_db", 0.0)))
                for r in region_entries
                if "loop_drop_db" in r
            ]
            summary["shortest_loop_sec"] = round(min(loop_durs), 3) if loop_durs else 0.0
            summary["longest_loop_sec"] = round(max(loop_durs), 3) if loop_durs else 0.0
            summary["max_loop_drop_db"] = round(max(loop_drops), 1) if loop_drops else 0.0
            summary["all_loops_steady"] = (
                all(bool(r.get("loop_steady", False)) for r in region_entries) if region_entries else False
            )
            summary["layer_rms_db"] = layer_rms_db
            summary["active_rms_db_range"] = active_rms_db_range
            summary["rms_spread_db"] = spread_db
            summary["wide_rms_spread"] = wide_spread
            summary["warnings"] = warnings

        return summary


SampleInstrument = SampleInstrumentMap


def _instrument_dir_signature(
    abs_dir: str,
) -> Tuple[int, int, Tuple[Tuple[str, int, int], ...]]:
    """Returns (max_mtime_ns, audio_file_count, top_json_sigs) across `abs_dir` for cache invalidation."""
    max_mtime = int(os.stat(abs_dir).st_mtime_ns)
    count = 0
    json_sigs: List[Tuple[str, int, int]] = []
    for root, _, files in os.walk(abs_dir):
        try:
            rm = int(os.stat(root).st_mtime_ns)
            if rm > max_mtime:
                max_mtime = rm
        except OSError:
            pass
        is_top = root == abs_dir
        for f in sorted(files) if is_top else files:
            if f.startswith("."):
                continue
            ext = os.path.splitext(f)[1].lower()
            if ext in _AUDIO_EXTENSIONS:
                count += 1
            elif is_top and ext == ".json":
                fpath = os.path.join(root, f)
                try:
                    st = os.stat(fpath)
                    json_sigs.append((fpath, int(st.st_mtime_ns), int(st.st_size)))
                except OSError:
                    pass
    return (max_mtime, count, tuple(json_sigs))


def _quick_dir_cache_valid(
    abs_dir: str,
    cached_dir_mtime: int,
    cached_json_sigs: Tuple[Tuple[str, int, int], ...],
) -> bool:
    """Fast O(1) stat check validating directory mtime and tracked top-level `.json` files."""
    try:
        if int(os.stat(abs_dir).st_mtime_ns) != cached_dir_mtime:
            return False
        for fpath, mtime_ns, size in cached_json_sigs:
            st = os.stat(fpath)
            if int(st.st_mtime_ns) != mtime_ns or int(st.st_size) != size:
                return False
    except OSError:
        return False
    return True


def _inline_regions_cache_key(
    regions: Sequence[Any],
    base_dir: Optional[str],
) -> Optional[Tuple[Any, ...]]:
    """Builds a hashable per-session cache key for an inline region list, or None if unhashable."""
    items: List[Any] = []
    for entry in regions:
        if not isinstance(entry, dict):
            return None
        try:
            key_tuple = tuple(sorted((k, v) for k, v in entry.items()))
            hash(key_tuple)
        except TypeError:
            return None
        items.append(key_tuple)
    return ("__regions__", base_dir, tuple(items))


def get_sample_instrument(
    folder: Union[str, os.PathLike, Sequence[Dict[str, Any]]],
) -> SampleInstrumentMap:
    """Resolves and caches a SampleInstrumentMap for a directory, `.json` region list, or inline region list."""
    if isinstance(folder, (list, tuple)):
        sess_inst_cache = _get_active_instrument_cache()
        base_dir = get_active_project_path() or os.getcwd()
        cache_key = _inline_regions_cache_key(folder, base_dir) if sess_inst_cache is not None else None
        if sess_inst_cache is not None and cache_key is not None:
            cached_map = sess_inst_cache.get(cache_key)
            if cached_map is not None:
                return cached_map
        inst_map = SampleInstrumentMap.from_regions(folder)
        if sess_inst_cache is not None and cache_key is not None:
            sess_inst_cache[cache_key] = inst_map
        return inst_map

    if isinstance(folder, os.PathLike):
        folder = os.fspath(folder)
    if not isinstance(folder, str):
        raise TypeError(
            "sample_instrument() folder must be a directory path, .json region list path, "
            f"or list of region dicts, got {type(folder).__name__}"
        )

    cleaned = _strip_colon(folder).strip()
    if cleaned.lower().endswith(".json"):
        resolved_json = resolve_sample_instrument_json(folder)
        st = os.stat(resolved_json)
        sig = (int(st.st_mtime_ns), int(st.st_size))
        sess_inst_cache = _get_active_instrument_cache()
        if sess_inst_cache is not None:
            sess_entry = sess_inst_cache.get(resolved_json)
            if isinstance(sess_entry, tuple) and len(sess_entry) == 2 and sess_entry[0] == sig:
                return sess_entry[1]
        with _CACHE_LOCK:
            cached = _INSTRUMENT_CACHE.get(resolved_json)
            if (
                cached is not None
                and cached[0] == sig
                and all(
                    os.path.isfile(r.filepath)
                    for r in (cached[1].regions + cached[1].release_regions)
                )
            ):
                inst_map = cached[1]
            else:
                inst_map = SampleInstrumentMap.from_json(resolved_json)
                _INSTRUMENT_CACHE[resolved_json] = (sig, inst_map)
        if sess_inst_cache is not None:
            sess_inst_cache[resolved_json] = (sig, inst_map)
        return inst_map

    resolved_dir = resolve_sample_instrument_dir(folder)
    sess_inst_cache = _get_active_instrument_cache()
    if sess_inst_cache is not None:
        sess_entry = sess_inst_cache.get(resolved_dir)
        if isinstance(sess_entry, tuple) and len(sess_entry) == 3:
            c_dir_mtime, c_json_sigs, c_map = sess_entry
            if _quick_dir_cache_valid(resolved_dir, c_dir_mtime, c_json_sigs):
                return c_map
    sig = _instrument_dir_signature(resolved_dir)
    dir_mtime = int(os.stat(resolved_dir).st_mtime_ns)
    with _CACHE_LOCK:
        cached = _INSTRUMENT_CACHE.get(resolved_dir)
        if (
            cached is not None
            and cached[0] == sig
            and all(
                os.path.isfile(r.filepath)
                for r in (cached[1].regions + cached[1].release_regions)
            )
        ):
            inst_map = cached[1]
        else:
            inst_map = SampleInstrumentMap.from_directory(resolved_dir)
            _INSTRUMENT_CACHE[resolved_dir] = (sig, inst_map)
    if sess_inst_cache is not None:
        sess_inst_cache[resolved_dir] = (dir_mtime, sig[2], inst_map)
    return inst_map


def parse_sample_bound(val: Any, name: str = "start") -> Tuple[str, float]:
    """Parse sample `start`/`finish` bound as either a file fraction in `[0.0, 1.0]` or a time string (`'0.5s'`, `'500ms'`).

    Returns `("fraction", v)` or `("seconds", sec)`.
    """
    if isinstance(val, (bool, bytes)):
        raise ValueError(
            f"{name} must be a fraction of the file in [0.0, 1.0] or a time string "
            f"with 's' or 'ms' suffix (e.g. '0.5s', '500ms'), got {val!r}"
        )
    if isinstance(val, str):
        s = val.strip()
        lower = s.lower()
        if lower.endswith("ms"):
            num_str = s[:-2].strip()
            scale = 0.001
        elif lower.endswith("s"):
            num_str = s[:-1].strip()
            scale = 1.0
        else:
            raise ValueError(
                f"Invalid time string for {name}: {val!r} "
                "(expected a fraction of the file in [0.0, 1.0] or a non-negative number with 's' or 'ms' suffix, e.g. '0.5s' or '500ms')"
            )
        try:
            sec = float(num_str) * scale
        except ValueError:
            raise ValueError(
                f"Invalid time string for {name}: {val!r} "
                "(expected a fraction of the file in [0.0, 1.0] or a non-negative number with 's' or 'ms' suffix, e.g. '0.5s' or '500ms')"
            ) from None
        if not math.isfinite(sec) or sec < 0.0:
            raise ValueError(
                f"{name} must be a non-negative finite time in seconds (>= 0.0s), got {val!r}"
            )
        return ("seconds", 0.0 if sec == 0.0 else sec)
    try:
        v = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a fraction of the file in [0.0, 1.0] or a time string "
            f"with 's' or 'ms' suffix (e.g. '0.5s', '500ms'), got {val!r}"
        ) from exc
    if not math.isfinite(v) or v < 0.0 or v > 1.0:
        raise ValueError(
            f"{name} must be a fraction of the file in [0.0, 1.0] or a time string "
            f"with 's' or 'ms' suffix (e.g. '0.5s', '500ms'), got {val!r}"
        )
    return ("fraction", 0.0 if v == 0.0 else v)


def validate_sample_bound(val: Any, name: str = "start") -> Union[float, str]:
    """Validate user-supplied sample start/finish position as a fraction in `[0.0, 1.0]` or time string (`'0.5s'`, `'500ms'`)."""
    kind, num = parse_sample_bound(val, name)
    if kind == "seconds":
        return str(val).strip()
    return num


def resolve_sample_bound_for_buffer(
    val: Any,
    buf: SampleBuffer,
    name: str = "start",
) -> Tuple[float, int]:
    """Resolve sample `start`/`finish` (fraction in `[0.0, 1.0]` or `'Ns'`/`'Nms'` string) against `buf`.

    Returns `(fraction, frame_index)`. Raises `ValueError` naming `buf.duration` when a
    seconds bound exceeds the sample's duration.
    """
    kind, num = parse_sample_bound(val, name)
    n_frames = int(buf.n_frames)
    if kind == "fraction":
        frame = max(0, min(n_frames, int(round(num * n_frames))))
        return (num, frame)

    sr = int(buf.sample_rate)
    dur = float(buf.duration)
    sample_label = os.path.basename(buf.filepath)
    if num > dur + 1e-9:
        raise ValueError(
            f"{name}={val!r} ({num:g}s) exceeds sample duration {dur:.4f}s for {sample_label!r} "
            f"(valid range: 0.0s..{dur:.4f}s)"
        )
    if n_frames <= 0 or sr <= 0:
        return (0.0, 0)
    frame = max(0, min(n_frames, int(round(num * sr))))
    frac = frame / float(n_frames)
    return (0.0 if frac == 0.0 else frac, frame)


def validate_sample_loop_bound(val: Any, name: str = "loop_start") -> float:
    """Validate user-supplied `loop_start` (>= 0.0) or `loop_end` (> 0.0) position in seconds of the source sample."""
    if isinstance(val, (bool, str, bytes)):
        raise ValueError(
            f"{name} must be a non-negative finite number in seconds of the source sample, got {val!r}"
        )
    try:
        v = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a non-negative finite number in seconds of the source sample, got {val!r}"
        ) from exc
    if not math.isfinite(v) or v < 0.0:
        raise ValueError(
            f"{name} must be a non-negative finite number in seconds of the source sample (>= 0.0), got {val!r}"
        )
    if name == "loop_end" and v <= 0.0:
        raise ValueError(
            f"loop_end must be strictly positive (> 0.0 seconds of the source sample), got {val!r}"
        )
    return 0.0 if v == 0.0 else v


def validate_sample_loop_bounds(
    buf: SampleBuffer,
    loop_start: Any = None,
    loop_end: Any = None,
    start: Any = 0.0,
    finish: Any = 1.0,
) -> Optional[Tuple[int, int]]:
    """Validates explicit `loop_start`/`loop_end` (seconds of source sample) against `buf` and `[start, finish]`.

    Compares bounds in source sample frames so exact-second `start`/`finish` strings
    (e.g. `start="1.711s", loop_start=1.711`) never fail from float-fraction rounding.
    Returns `(loop_start_frame, loop_end_frame)` in source sample frames when either bound is set,
    or `None` when both `loop_start` and `loop_end` are `None`.
    """
    if loop_start is None and loop_end is None:
        return None

    ls_sec = None if loop_start is None else validate_sample_loop_bound(loop_start, "loop_start")
    le_sec = None if loop_end is None else validate_sample_loop_bound(loop_end, "loop_end")

    s_norm, s_frame = resolve_sample_bound_for_buffer(start, buf, "start")
    f_norm, f_frame = resolve_sample_bound_for_buffer(finish, buf, "finish")
    if s_norm > f_norm:
        raise ValueError(
            f"explicit loop_start/loop_end require forward slice (start <= finish), "
            f"got start={start!r}, finish={finish!r}"
        )

    sample_label = os.path.basename(buf.filepath)
    sr = int(buf.sample_rate)
    n_frames = int(buf.n_frames)
    dur = float(buf.duration)
    if sr <= 0 or n_frames < 2 or dur <= 0.0:
        raise ValueError(
            f"sample {sample_label!r} is too short to loop ({n_frames} frames, {dur:.4f}s)"
        )

    eps = 1e-9
    if ls_sec is not None and ls_sec > dur + eps:
        raise ValueError(
            f"loop_start={ls_sec:g}s exceeds sample duration {dur:.4f}s for {sample_label!r} "
            f"(valid range: 0.0 <= loop_start < loop_end <= {dur:.4f}s)"
        )
    if le_sec is not None and le_sec > dur + eps:
        raise ValueError(
            f"loop_end={le_sec:g}s exceeds sample duration {dur:.4f}s for {sample_label!r} "
            f"(valid range: 0.0 <= loop_start < loop_end <= {dur:.4f}s)"
        )

    raw_ls_frame = None if ls_sec is None else max(0, min(n_frames, int(round(ls_sec * sr))))
    raw_le_frame = None if le_sec is None else max(0, min(n_frames, int(round(le_sec * sr))))

    slice_start_sec = s_frame / float(sr)
    slice_end_sec = f_frame / float(sr)
    has_slice = (s_frame > 0) or (f_frame < n_frames)
    if has_slice:
        if raw_ls_frame is not None and (raw_ls_frame < s_frame or raw_ls_frame > f_frame):
            raise ValueError(
                f"loop_start={ls_sec:g}s is outside active slice "
                f"[{slice_start_sec:.4f}s, {slice_end_sec:.4f}s] "
                f"(start={s_norm:g}, finish={f_norm:g}) for {sample_label!r}"
            )
        if raw_le_frame is not None and (raw_le_frame < s_frame or raw_le_frame > f_frame):
            raise ValueError(
                f"loop_end={le_sec:g}s is outside active slice "
                f"[{slice_start_sec:.4f}s, {slice_end_sec:.4f}s] "
                f"(start={s_norm:g}, finish={f_norm:g}) for {sample_label!r}"
            )

    eff_ls_sec = slice_start_sec if ls_sec is None else ls_sec
    eff_le_sec = slice_end_sec if le_sec is None else le_sec
    ls_frame = s_frame if raw_ls_frame is None else raw_ls_frame
    le_frame = f_frame if raw_le_frame is None else raw_le_frame

    if (ls_sec is not None and le_sec is not None and ls_sec >= le_sec) or (
        (ls_sec is None or le_sec is None) and ls_frame >= le_frame
    ):
        if ls_sec is not None and le_sec is not None:
            raise ValueError(
                f"loop_start ({eff_ls_sec:g}s) must be strictly less than loop_end ({eff_le_sec:g}s) "
                f"for {sample_label!r}"
            )
        if ls_sec is not None:
            raise ValueError(
                f"loop_start ({eff_ls_sec:g}s) must be strictly less than effective loop_end "
                f"({eff_le_sec:.4f}s) for {sample_label!r}"
            )
        raise ValueError(
            f"loop_end ({eff_le_sec:g}s) must be strictly greater than effective loop_start "
            f"({eff_ls_sec:.4f}s) for {sample_label!r}"
        )

    if le_frame - ls_frame < 2:
        raise ValueError(
            f"loop window [{eff_ls_sec:g}s, {eff_le_sec:g}s] is too short "
            f"({le_frame - ls_frame} frames; need at least 2 frames) for {sample_label!r} at {sr} Hz"
        )
    return (ls_frame, le_frame)


def resolve_slice(
    slice: Optional[int],
    num_slices: Optional[int],
    start: Optional[Union[float, str]],
    finish: Optional[Union[float, str]],
    buf: Optional[SampleBuffer] = None,
) -> Tuple[float, float]:
    """Returns normalized `(start, finish)` in `[0.0, 1.0]` for an optional slice and explicit overrides."""
    if buf is not None:
        s_val: Optional[float] = None if start is None else resolve_sample_bound_for_buffer(start, buf, "start")[0]
        f_val: Optional[float] = None if finish is None else resolve_sample_bound_for_buffer(finish, buf, "finish")[0]
    else:
        raw_s = None if start is None else validate_sample_bound(start, "start")
        raw_f = None if finish is None else validate_sample_bound(finish, "finish")
        if isinstance(raw_s, str):
            raise ValueError(f"start={start!r} requires a SampleBuffer to convert seconds to a file fraction")
        if isinstance(raw_f, str):
            raise ValueError(f"finish={finish!r} requires a SampleBuffer to convert seconds to a file fraction")
        s_val = raw_s
        f_val = raw_f
    if slice is not None and num_slices is None:
        raise ValueError("slice requires num_slices to be specified")
    if num_slices is None:
        return (0.0 if s_val is None else s_val, 1.0 if f_val is None else f_val)
    if slice is None:
        raise ValueError("num_slices specified but slice index was not provided")
    if num_slices <= 0:
        raise ValueError(f"num_slices must be positive, got {num_slices}")
    idx = int(slice)
    if not (0 <= idx < num_slices):
        raise ValueError(f"slice {idx} out of range [0, {num_slices - 1}]")
    return (
        idx / num_slices if s_val is None else s_val,
        (idx + 1) / num_slices if f_val is None else f_val,
    )


MIN_SAMPLE_RATE: float = 0.1
MAX_SAMPLE_RATE: float = 10.0


def validate_sample_rate(rate: Any) -> float:
    """Validate user-supplied sample playback rate in [-10.0, -0.1] or [0.1, 10.0]."""
    if isinstance(rate, (bool, str, bytes)):
        raise ValueError(
            f"rate must be a finite number in [-10.0, -0.1] or [0.1, 10.0] (0.1 <= abs(rate) <= 10.0), got {rate!r}"
        )
    try:
        r = float(rate)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"rate must be a finite number in [-10.0, -0.1] or [0.1, 10.0] (0.1 <= abs(rate) <= 10.0), got {rate!r}"
        ) from exc
    if not math.isfinite(r) or abs(r) < MIN_SAMPLE_RATE or abs(r) > MAX_SAMPLE_RATE:
        raise ValueError(
            f"rate must be a finite number in [-10.0, -0.1] or [0.1, 10.0] (0.1 <= abs(rate) <= 10.0), got {rate!r}"
        )
    return r


def validate_sample_pitch(pitch: Any) -> float:
    """Validate user-supplied sample pitch shift in semitones (finite number)."""
    if isinstance(pitch, (bool, str, bytes)):
        raise ValueError(
            f"pitch must be a finite number (semitones) or an onset callable, got {pitch!r}; "
            "for a pitch curve over time, use sample_instrument(folder, [(beat, note), ...]) on a one-file folder"
        )
    try:
        p = float(pitch)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"pitch must be a finite number (semitones) or an onset callable, got {pitch!r}; "
            "for a pitch curve over time, use sample_instrument(folder, [(beat, note), ...]) on a one-file folder"
        ) from exc
    if not math.isfinite(p):
        raise ValueError(
            f"pitch must be a finite number (semitones) or an onset callable, got {pitch!r}; "
            "for a pitch curve over time, use sample_instrument(folder, [(beat, note), ...]) on a one-file folder"
        )
    return 0.0 if p == 0.0 else p


def effective_rate(
    buf: SampleBuffer,
    rate: float = 1.0,
    pitch: float = 0.0,
    stretch_seconds: Optional[float] = None,
) -> float:
    """Combines rate, beat-stretch (given as target seconds) and pitch into one playback rate."""
    eff = validate_sample_rate(rate)
    if stretch_seconds is not None and stretch_seconds > 0:
        eff *= buf.duration / stretch_seconds
    p = validate_sample_pitch(pitch)
    eff *= 2.0 ** (p / 12.0)
    if not math.isfinite(eff) or abs(eff) < 1e-9:
        eff = 1e-9 if eff >= 0 else -1e-9
    return eff


def window_seconds(
    buf: SampleBuffer,
    start: float,
    finish: float,
    eff_rate: float,
    rate_env: Optional[Sequence[Tuple[float, float]]] = None,
) -> float:
    """Seconds needed to play the [start, finish] window at the given rate (or breakpoint rate_env)."""
    dist_sec = abs(finish - start) * buf.duration
    if not rate_env:
        return dist_sec / abs(eff_rate)
    if dist_sec <= 0.0:
        return 0.0
    if len(rate_env) == 1:
        r = max(1e-9, abs(float(rate_env[0][1])))
        return dist_sec / r

    forward = (eff_rate >= 0.0) == (start <= finish)
    rem = float(dist_sec)
    t_first = max(0.0, float(rate_env[0][0]))
    v_first = max(1e-9, abs(float(rate_env[0][1])))
    if t_first > 0.0:
        seg = t_first * v_first
        if rem <= seg:
            return rem / v_first
        rem -= seg

    for i in range(len(rate_env) - 1):
        t0 = max(0.0, float(rate_env[i][0]))
        t1 = max(0.0, float(rate_env[i + 1][0]))
        if t1 <= t0:
            continue
        dt = t1 - t0
        v0 = max(1e-9, abs(float(rate_env[i][1])))
        v1 = max(1e-9, abs(float(rate_env[i + 1][1])))
        if abs(v1 - v0) <= 1e-12 * max(1.0, v0, v1):
            seg = v1 * dt
            if rem <= seg:
                return t0 + rem / v1
            rem -= seg
        elif forward:
            u = math.log(v1 / v0)
            seg = (v1 - v0) * dt / u
            if rem <= seg:
                arg = (rem * u) / (v0 * dt)
                tau = dt if arg <= -1.0 else max(0.0, min(dt, dt * math.log1p(arg) / u))
                return t0 + tau
            rem -= seg
        else:
            seg = 0.5 * (v0 + v1) * dt
            if rem <= seg:
                slope = (v1 - v0) / dt
                disc = max(0.0, v0 * v0 + 2.0 * slope * rem)
                tau = 2.0 * rem / (v0 + math.sqrt(disc))
                return t0 + max(0.0, min(dt, tau))
            rem -= seg

    t_last = max(0.0, float(rate_env[-1][0]))
    v_last = max(1e-9, abs(float(rate_env[-1][1])))
    return t_last + rem / v_last


def event_duration(
    window_sec: float,
    attack: float,
    decay: float,
    sustain: Optional[float],
    release: Optional[float],
) -> float:
    """Audible length in seconds, matching what the native voice actually renders.

    Without sustain/release the sample plays out naturally. With them, the envelope
    length caps playback (and a missing sustain fills the remaining window).
    """
    if sustain is None and release is None:
        return window_sec
    sus = sustain if sustain is not None else max(0.0, window_sec - attack - decay)
    env_len = attack + decay + sus + (release if release is not None else 0.0)
    return min(window_sec, env_len)
