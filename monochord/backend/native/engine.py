"""Native software synthesizer backend.

Renders polyphonic notes using numpy in fixed-size blocks so memory stays
bounded for long tracks and the same loop can feed a WAV file or a live audio
stream. Supports stereo panning, ADSR envelopes, a per-note low-pass filter,
soft limiting and 16-bit 44.1kHz output.
"""

import inspect
import math
import numbers
import os
import struct
import sys
import threading
import atexit
import contextlib
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from monochord.backend.base import (
    VALID_AUDIO_FORMATS,
    AudioBackend,
    FXNode,
    NoteEvent,
    SampleEvent,
    validate_audio_format,
)
from monochord.runner import _Aborted
from monochord.backend.native import player
from monochord.backend.native.envelopes import Envelope, MIN_FADE_SECONDS
from monochord.backend.native.fx import (
    FX_CLASSES,
    FXProcessor,
    _COMP_SUBBLOCK,
    _resolve_active_clock,
    _to_hz,
    canonical_fx,
    compute_block_distortion_stats,
    create_fx_processor,
)
from monochord.backend.native.oscillators import OSC_PARAMS, SYNTH_PARAMS, Oscillator, canonical_synth
from monochord.core.notes import _strip_colon, midi_to_hz
from monochord.loudness import (
    MONO_LUFS_NOTE,
    _AudioTelemetryAccumulator,
    _KWeightedSteps,
    _StereoCorrelationAccumulator,
    _gated_lufs,
    empty_spectrum_db,
    read_wav_info,
)
from monochord.core.samples import (
    DEFAULT_LOOP_CROSSFADE_SEC,
    SAMPLE_ALIASES,
    effective_rate,
    event_duration,
    get_sample,
    is_velocity_dir_name,
    resolve_sample_bound_for_buffer,
    resolve_sample_path,
    validate_sample_bound,
    validate_sample_loop_bounds,
    validate_sample_rate,
    window_seconds,
)

BLOCK_FRAMES = 4096
TAIL_SECONDS = 0.1
# Level above which the master limiter starts to compress.
LIMITER_KNEE = 0.8
# Threshold (dB relative to output) above which shared/top-level distortion warns.
_DISTORTION_WARN_DB = -25.0


def _event_is_audible(e: Any) -> bool:
    amp_env = getattr(e, "amp_env", None)
    if amp_env is not None:
        return any(float(v) > 0.0 for _, v in amp_env)
    return float(getattr(e, "amp", 1.0)) > 0.0


def _sec_to_conductor_beat_raw(t_sec: float, eff_clock: Optional[Any]) -> float:
    if eff_clock is not None:
        eff_clock = getattr(eff_clock, "_conductor_clock", None) or eff_clock
    if eff_clock is not None and hasattr(eff_clock, "resolve_seconds_to_beat"):
        return float(eff_clock.resolve_seconds_to_beat(t_sec))
    if eff_clock is not None and hasattr(eff_clock, "seconds_to_beat"):
        return float(eff_clock.seconds_to_beat(t_sec))
    if eff_clock is not None:
        return t_sec * (float(getattr(eff_clock, "bpm", 120.0)) / 60.0)
    return t_sec * 2.0


def _resolve_sec_to_beat(t_sec: float, eff_clock: Optional[Any]) -> float:
    return round(_sec_to_conductor_beat_raw(t_sec, eff_clock), 3) + 0.0


def _fmt_stat_num(val: float) -> str:
    f = float(val)
    if f.is_integer():
        return f"{f:.1f}"
    return f"{f:g}"


def compute_section_event_stats(
    st_sec: float,
    end_sec: float,
    events: List[Any],
    sample_events: List[Any],
    clock: Optional[Any] = None,
) -> Dict[str, Any]:
    """Computes per-section polyphony, gate polyphony, 10 ms onset stacking, and per-thread event counts."""
    sec_threads: Dict[str, int] = {}
    onsets: List[Tuple[float, float, Optional[float], str, bool]] = []
    intervals: List[Tuple[float, int]] = []
    gate_intervals: List[Tuple[float, int]] = []
    voice_sec_sum = 0.0
    sec_dur = max(0.0, float(end_sec) - float(st_sec))
    eff_clock: Optional[Any] = (
        (getattr(clock, "_conductor_clock", None) or clock) if clock is not None else None
    )
    if eff_clock is None:
        for coll in (events, sample_events):
            for e in coll:
                clk = getattr(e, "_clock", None)
                if clk is not None:
                    cond_clk = getattr(clk, "_conductor_clock", None) or clk
                    if eff_clock is None or (
                        getattr(cond_clk, "_follows_conductor", True)
                        and not getattr(eff_clock, "_follows_conductor", True)
                    ):
                        eff_clock = cond_clk
                    if getattr(eff_clock, "_follows_conductor", True):
                        break
            if eff_clock is not None and getattr(eff_clock, "_follows_conductor", True):
                break

    for is_sample, coll in ((False, events), (True, sample_events)):
        for e in coll:
            e_start = float(e.start_time)
            e_end = float(e.end_time)
            clk = getattr(e, "_clock", None)
            ob = getattr(e, "_onset_beat", None)
            nom_start = (
                float(clk.beat_to_seconds(float(ob)))
                if (clk is not None and ob is not None)
                else e_start
            )
            if (st_sec - 1e-4) <= nom_start < (end_sec - 1e-4):
                src = e.source or "main"
                sec_threads[src] = sec_threads.get(src, 0) + 1
                if _event_is_audible(e):
                    ev_is_sample = is_sample or hasattr(e, "sample_path")
                    if ob is not None:
                        clk_follows = clk is None or (
                            getattr(clk, "_follows_conductor", True)
                            and not any(
                                getattr(s, "custom", False)
                                for s in getattr(clk, "_tempo_history", ())
                            )
                        )
                        if clk_follows:
                            cond_ob: Optional[float] = float(ob)
                        elif eff_clock is not None:
                            cond_ob = _sec_to_conductor_beat_raw(nom_start, eff_clock)
                        else:
                            cond_ob = None
                    else:
                        cond_ob = None
                    onsets.append((e_start, nom_start, cond_ob, src, ev_is_sample))
            if sec_dur > 0.0 and _event_is_audible(e):
                if nom_start >= end_sec - 1e-4:
                    continue
                a = max(st_sec, e_start)
                b = min(end_sec, e_end)
                dur = b - a
                if dur > 1e-6:
                    voice_sec_sum += dur
                    eps = min(1e-6, 0.25 * dur)
                    intervals.append((a, 1))
                    intervals.append((b - eps, -1))

                if hasattr(e, "sample_path"):
                    if getattr(e, "release", None) is not None:
                        rel_sec = max(0.0, float(e.release))
                        if getattr(e, "sustain", None) is not None:
                            pre_rel = max(
                                0.0,
                                float(getattr(e, "attack", 0.0) or 0.0)
                                + float(getattr(e, "decay", 0.0) or 0.0)
                                + float(e.sustain),
                            )
                        else:
                            pre_rel = max(0.0, (e_end - e_start) - rel_sec)
                    else:
                        pre_rel = max(0.0, e_end - e_start)
                else:
                    pre_rel = max(
                        0.0,
                        float(getattr(e, "attack", 0.0) or 0.0)
                        + float(getattr(e, "decay", 0.0) or 0.0)
                        + float(getattr(e, "sustain", 0.0) or 0.0),
                    )
                nom_end = nom_start + max(0.0, e_end - e_start)
                if pre_rel > 1e-6:
                    e_gate_end = min(nom_end, nom_start + pre_rel)
                else:
                    e_gate_end = min(nom_end, nom_start + 1e-3)
                ga = max(st_sec, nom_start)
                gb = min(end_sec, e_gate_end)
                gdur = gb - ga
                if gdur > 1e-6:
                    geps = min(1e-6, 0.25 * gdur)
                    gate_intervals.append((ga, 1))
                    gate_intervals.append((gb - geps, -1))

    max_poly = 0
    max_poly_sec: Optional[float] = None
    if intervals:
        intervals.sort(key=lambda item: (item[0], item[1]))
        cur_poly = 0
        for t_sec, delta in intervals:
            cur_poly += delta
            if cur_poly > max_poly:
                max_poly = cur_poly
                max_poly_sec = t_sec

    if max_poly > 0 and max_poly_sec is not None:
        max_polyphony_beat: Optional[float] = _resolve_sec_to_beat(max_poly_sec, eff_clock)
    else:
        max_polyphony_beat = None

    max_gate_poly = 0
    if gate_intervals:
        gate_intervals.sort(key=lambda item: (item[0], item[1]))
        cur_gate_poly = 0
        for _, delta in gate_intervals:
            cur_gate_poly += delta
            if cur_gate_poly > max_gate_poly:
                max_gate_poly = cur_gate_poly

    mean_poly = round(voice_sec_sum / sec_dur, 2) + 0.0 if sec_dur > 1e-9 else 0.0

    max_onsets_10ms = 0
    best_win_slice: List[Tuple[float, float, Optional[float], str, bool]] = []
    if onsets:
        onsets.sort(key=lambda item: item[0])
        i = 0
        n_onsets = len(onsets)
        for j in range(n_onsets):
            while onsets[j][0] - onsets[i][0] > 0.010 + 1e-9:
                i += 1
            win = j - i + 1
            if win > max_onsets_10ms:
                max_onsets_10ms = win
                best_win_slice = onsets[i : j + 1]

    if best_win_slice:
        win_sec = best_win_slice[0][0]
        max_onsets_10ms_seconds: Optional[float] = round(win_sec, 3) + 0.0
        ob_counts: Dict[float, int] = {}
        for item in best_win_slice:
            if item[2] is not None:
                ob_key = round(float(item[2]), 6)
                ob_counts[ob_key] = ob_counts.get(ob_key, 0) + 1
        if ob_counts:
            best_ob = max(ob_counts.items(), key=lambda kv: kv[1])[0]
            max_onsets_10ms_beat: Optional[float] = round(best_ob, 3) + 0.0
        else:
            max_onsets_10ms_beat = _resolve_sec_to_beat(win_sec, eff_clock)
        max_onsets_10ms_synth = sum(1 for item in best_win_slice if not item[4])
        max_onsets_10ms_sample = sum(1 for item in best_win_slice if item[4])
        win_thread_counts: Dict[str, int] = {}
        for item in best_win_slice:
            th = item[3]
            win_thread_counts[th] = win_thread_counts.get(th, 0) + 1
        max_onsets_10ms_threads: Dict[str, int] = dict(
            sorted(win_thread_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        )
    else:
        max_onsets_10ms_beat = None
        max_onsets_10ms_seconds = None
        max_onsets_10ms_synth = 0
        max_onsets_10ms_sample = 0
        max_onsets_10ms_threads = {}

    return {
        "max_polyphony": max_poly,
        "max_polyphony_beat": max_polyphony_beat,
        "max_gate_polyphony": max_gate_poly,
        "mean_polyphony": mean_poly,
        "max_onsets_10ms": max_onsets_10ms,
        "max_onsets_10ms_beat": max_onsets_10ms_beat,
        "max_onsets_10ms_seconds": max_onsets_10ms_seconds,
        "max_onsets_10ms_synth": max_onsets_10ms_synth,
        "max_onsets_10ms_sample": max_onsets_10ms_sample,
        "max_onsets_10ms_threads": max_onsets_10ms_threads,
        "threads": sec_threads,
    }


def check_section_onset_stacking(sections: Any) -> List[str]:
    """Returns info messages for sections where a 10 ms window stacks far more onsets than mean polyphony."""
    info: List[str] = []
    for sec in sections or ():
        onsets_10ms = int(sec.get("max_onsets_10ms", 0) or 0)
        mean_poly = float(sec.get("mean_polyphony", 0.0) or 0.0)
        if onsets_10ms >= 6 and (onsets_10ms >= max(mean_poly * 2.0, mean_poly + 4.0) or onsets_10ms >= 12):
            s_name = sec.get("name", "section")
            win_beat = sec.get("max_onsets_10ms_beat")
            if win_beat is None:
                win_beat = sec.get("start_beat", 0.0)
            win_sec = sec.get("max_onsets_10ms_seconds")
            if win_sec is None:
                win_sec = sec.get("start_seconds", 0.0)
            if "max_onsets_10ms_synth" in sec or "max_onsets_10ms_sample" in sec:
                n_synth = int(sec.get("max_onsets_10ms_synth", 0) or 0)
                n_sample = int(sec.get("max_onsets_10ms_sample", 0) or 0)
            else:
                n_synth = onsets_10ms
                n_sample = 0
            win_threads = sec.get("max_onsets_10ms_threads")
            if not isinstance(win_threads, dict) or not win_threads:
                raw_threads = sec.get("threads")
                if isinstance(raw_threads, dict) and raw_threads:
                    win_threads = {
                        str(k): (int(v.get("events", 0)) if isinstance(v, dict) else int(v))
                        for k, v in raw_threads.items()
                    }
                else:
                    win_threads = {"main": onsets_10ms}
            top_threads = sorted(win_threads.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))[:5]
            threads_str = ", ".join(f"{k}: {v}" for k, v in top_threads)
            beat_str = _fmt_stat_num(round(float(win_beat or 0.0), 3))
            sec_str = _fmt_stat_num(round(float(win_sec or 0.0), 3))
            info.append(
                f"section '{s_name}': {onsets_10ms} onsets stacked in one 10 ms window "
                f"after groove(jitter=...) (mean polyphony {mean_poly:g}; "
                f"{{beat: {beat_str}, seconds: {sec_str}, synth: {n_synth}, sample: {n_sample}, "
                f"threads: {{{threads_str}}}}}); humanise chord/ensemble onsets over 10-30 ms "
                f"with rand/sleep or groove(jitter=...) (see `monochord guide expressive`)"
            )
    return info


def find_fx_trigger_times(
    trigger: Any,
    events: Sequence[Any],
    sample_events: Sequence[Any],
) -> List[float]:
    """Returns sorted onset times (in seconds) of note or sample events matching `trigger`."""
    if not trigger:
        return []
    raw_items = list(trigger) if isinstance(trigger, (list, tuple, set)) else [trigger]
    patterns: List[str] = []
    for item in raw_items:
        p = _strip_colon(item).lower()
        if p:
            patterns.append(p)
    if not patterns:
        return []

    def _matches_pattern(p: str, src_fields: List[str], tgt_fields: List[str], all_fields: List[str]) -> bool:
        cands = {p}
        p_base = os.path.basename(p.rstrip("/\\"))
        if p_base:
            cands.add(p_base)
        if p in SAMPLE_ALIASES:
            cands.add(SAMPLE_ALIASES[p].lower())
        if p_base in SAMPLE_ALIASES:
            cands.add(SAMPLE_ALIASES[p_base].lower())
        if any(c in f for c in cands for f in all_fields):
            return True
        if "." in p and not p.endswith((".wav", ".flac", ".ogg", ".mp3")):
            src_p, tgt_p = p.split(".", 1)
            tgt_cands = {tgt_p}
            tgt_base = os.path.basename(tgt_p.rstrip("/\\"))
            if tgt_base:
                tgt_cands.add(tgt_base)
            if tgt_p in SAMPLE_ALIASES:
                tgt_cands.add(SAMPLE_ALIASES[tgt_p].lower())
            if tgt_base in SAMPLE_ALIASES:
                tgt_cands.add(SAMPLE_ALIASES[tgt_base].lower())
            if any(src_p in sf for sf in src_fields) and any(tc in tf for tc in tgt_cands for tf in tgt_fields):
                return True
        return False

    times: List[float] = []
    for e in events:
        if not _event_is_audible(e):
            continue
        src_fields = [s for s in (str(e.source or "").lower(), str(getattr(e, "bus", None) or "").lower()) if s]
        tgt_fields = [
            s
            for s in (
                str(getattr(e, "synth", None) or "").lower(),
                str(getattr(e, "requested_synth", None) or "").lower(),
            )
            if s
        ]
        all_fields = src_fields + tgt_fields
        if any(_matches_pattern(p, src_fields, tgt_fields, all_fields) for p in patterns):
            times.append(float(e.start_time))

    for se in sample_events:
        if not _event_is_audible(se):
            continue
        sp = str(getattr(se, "sample_path", None) or "")
        base_file = os.path.basename(sp).lower()
        base_stem = os.path.splitext(base_file)[0]
        dir_path = os.path.dirname(sp.rstrip("/\\"))
        parent_dir = os.path.basename(dir_path).lower()
        if is_velocity_dir_name(parent_dir):
            parent_dir = os.path.basename(os.path.dirname(dir_path.rstrip("/\\"))).lower()
        if parent_dir in ("samples", "audio", "tmp", "temp", "assets", "renders", "render", "") or parent_dir.startswith("tmp"):
            parent_dir = ""
        inst_str = str(getattr(se, "instrument", None) or "").lower()
        inst_base = os.path.basename(inst_str.rstrip("/\\")) if inst_str else ""
        src_fields = [s for s in (str(se.source or "").lower(), str(getattr(se, "bus", None) or "").lower()) if s]
        tgt_fields = [s for s in (base_file, base_stem, parent_dir, inst_str, inst_base) if s]
        all_fields = src_fields + tgt_fields
        if any(_matches_pattern(p, src_fields, tgt_fields, all_fields) for p in patterns):
            times.append(float(se.start_time))

    times.sort()
    return times

_ACTIVE_TEMP_FILES: Set[str] = set()
_TEMP_FILES_LOCK = threading.Lock()


def _wav_frame_count(path: str) -> int:
    """Returns the number of complete audio frames in `path`, or 0 if empty/invalid."""
    try:
        return int(read_wav_info(path).get("n_frames", 0))
    except Exception:
        return 0


class _WavWriter:
    """Streaming RIFF/WAVE writer supporting `pcm16`, `pcm24`, and `float32` (with `fact` chunk)."""

    def __init__(
        self,
        path: str,
        channels: int,
        sample_rate: int,
        audio_format: str = "pcm16",
    ) -> None:
        fmt = validate_audio_format(audio_format)
        ch = int(channels)
        sr = int(sample_rate)
        if fmt == "pcm16":
            tag, bits, bps = 1, 16, 2
        elif fmt == "pcm24":
            tag, bits, bps = 1, 24, 3
        else:  # float32
            tag, bits, bps = 3, 32, 4

        block_align = bps * ch
        byte_rate = sr * block_align

        self.path = path
        self.channels = ch
        self.sample_rate = sr
        self.audio_format = fmt
        self._block_align = block_align
        self._data_bytes = 0
        self._closed = False
        self._fp = open(path, "wb")
        try:
            # Write placeholder 0xFFFFFFFF sizes so even an unclosed crashed temp file
            # reports accurate frame count = (file_size - data_offset) // block_align.
            self._fp.write(b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE")
            self._fp.write(
                b"fmt " + struct.pack("<IHHIIHH", 16, tag, ch, sr, byte_rate, block_align, bits)
            )
            if fmt == "float32":
                self._fact_samples_offset: Optional[int] = self._fp.tell() + 8
                self._fp.write(b"fact" + struct.pack("<II", 4, 0))
            else:
                self._fact_samples_offset = None
            self._data_size_offset = self._fp.tell() + 4
            self._fp.write(b"data" + struct.pack("<I", 0xFFFFFFFF))
        except Exception:
            self._fp.close()
            self._closed = True
            raise

    def writeframes(self, data: bytes) -> None:
        if data:
            self._fp.write(data)
            self._data_bytes += len(data)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        fp = self._fp
        try:
            data_bytes = self._data_bytes
            n_frames = data_bytes // self._block_align
            if data_bytes & 1:
                fp.write(b"\x00")
            end_pos = fp.tell()
            riff_size = max(0, end_pos - 8)
            fp.seek(4, os.SEEK_SET)
            fp.write(struct.pack("<I", riff_size))
            if self._fact_samples_offset is not None:
                fp.seek(self._fact_samples_offset, os.SEEK_SET)
                fp.write(struct.pack("<I", n_frames))
            fp.seek(self._data_size_offset, os.SEEK_SET)
            fp.write(struct.pack("<I", data_bytes))
        finally:
            fp.close()

    def __enter__(self) -> "_WavWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _cleanup_active_temp_files() -> None:
    with _TEMP_FILES_LOCK:
        for path in list(_ACTIVE_TEMP_FILES):
            try:
                if os.path.exists(path):
                    if _wav_frame_count(path) <= 0:
                        os.remove(path)
                    else:
                        orig = path.split(".tmp.")[0]
                        if orig and orig != path:
                            os.replace(path, orig)
            except OSError:
                pass
        _ACTIVE_TEMP_FILES.clear()


def _append_wav_timeline_chunk(path: str, timeline_seconds: float) -> None:
    """Appends a RIFF LIST/INFO ICMT chunk recording `monochord:timeline_seconds=<val>` to `path`."""
    if not (math.isfinite(timeline_seconds) and timeline_seconds > 0.0):
        return
    if not os.path.isfile(path) or os.path.getsize(path) < 44:
        return
    text = f"monochord:timeline_seconds={timeline_seconds:.9f}\x00".encode("ascii")
    pad = b"\x00" if (len(text) % 2 == 1) else b""
    icmt_chunk = b"ICMT" + struct.pack("<I", len(text)) + text + pad
    list_payload = b"INFO" + icmt_chunk
    list_chunk = b"LIST" + struct.pack("<I", len(list_payload)) + list_payload
    with open(path, "r+b") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() % 2 == 1:
            f.write(b"\x00")
        f.write(list_chunk)
        total_size = f.tell()
        f.seek(4)
        f.write(struct.pack("<I", total_size - 8))


atexit.register(_cleanup_active_temp_files)


def _accumulate(dst_l: Any, dst_r: Any, src_l: Any, src_r: Any, frames: int) -> None:
    """Accumulates stereo source buffers into destination buffers."""
    dst_l += src_l
    dst_r += src_r


def _accumulate_scaled(dst_l: Any, dst_r: Any, src_l: Any, src_r: Any, scale: float, frames: int) -> None:
    """Accumulates stereo source buffers scaled by `scale` into destination buffers."""
    if scale == 0.0 or frames <= 0:
        return
    dst_l[:frames] += src_l[:frames] * scale
    dst_r[:frames] += src_r[:frames] * scale


def _scale_buffer(buf_l: Any, buf_r: Any, scale: float, frames: int) -> None:
    """Scales stereo buffers in-place by `scale`."""
    if scale == 1.0 or frames <= 0:
        return
    buf_l[:frames] *= scale
    buf_r[:frames] *= scale


def soft_limit(x: float) -> float:
    """Transparent below LIMITER_KNEE, then smoothly compresses towards +-1.0."""
    if math.isnan(x):
        return 0.0
    a = abs(x)
    if a <= LIMITER_KNEE:
        return x
    room = 1.0 - LIMITER_KNEE
    limited = LIMITER_KNEE + room * math.tanh((a - LIMITER_KNEE) / room)
    return limited if x > 0 else -limited


# Largest exponent used when solving the low-pass recurrence in closed form; keeps
# the growing r**-k terms safely below float64 overflow (~1.8e308) while minimizing chunks.
_LP_MAX_EXPONENT = 500.0


def _lowpass_np(x, alpha: float, state: float):
    """One-pole low-pass `y[n] = y[n-1] + alpha * (x[n] - y[n-1])`, vectorized.

    Solves the recurrence in closed form over chunks short enough to stay
    numerically safe. Returns the filtered block and the final filter state.
    """
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=np.float64), float(state)
    if alpha >= 1.0:
        out = np.array(x, dtype=np.float64, copy=True)
        return out, float(out[-1])
    if alpha <= 0.0:
        s = float(state)
        return np.full(n, s, dtype=np.float64), s
    r = 1.0 - alpha
    neg_log_r = -math.log(r)
    out = np.empty(n, dtype=np.float64)
    chunk = min(n, max(1, int(_LP_MAX_EXPONENT / neg_log_r)))
    grow = np.exp(neg_log_r * np.arange(chunk, dtype=np.float64))
    decay = 1.0 / grow
    alpha_grow = alpha * grow
    for lo in range(0, n, chunk):
        seg = x[lo:lo + chunk]
        m = len(seg)
        if m == chunk:
            y = decay * (r * state + np.cumsum(seg * alpha_grow))
        else:
            y = decay[:m] * (r * state + np.cumsum(seg * alpha_grow[:m]))
        out[lo:lo + m] = y
        state = float(y[-1])
    return out, state


def _lowpass_stereo_np(x_l, x_r, alpha: float, state_l: float, state_r: float):
    """Stereo one-pole low-pass sharing precomputed recurrence weights across L and R."""
    n = len(x_l)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), float(state_l), float(state_r)
    if alpha >= 1.0:
        out_l = np.array(x_l, dtype=np.float64, copy=True)
        out_r = np.array(x_r, dtype=np.float64, copy=True)
        return out_l, out_r, float(out_l[-1]), float(out_r[-1])
    if alpha <= 0.0:
        sl = float(state_l)
        sr = float(state_r)
        return np.full(n, sl, dtype=np.float64), np.full(n, sr, dtype=np.float64), sl, sr
    r = 1.0 - alpha
    neg_log_r = -math.log(r)
    out_l = np.empty(n, dtype=np.float64)
    out_r = np.empty(n, dtype=np.float64)
    chunk = min(n, max(1, int(_LP_MAX_EXPONENT / neg_log_r)))
    grow = np.exp(neg_log_r * np.arange(chunk, dtype=np.float64))
    decay = 1.0 / grow
    alpha_grow = alpha * grow
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        m = hi - lo
        if m == chunk:
            yl = decay * (r * state_l + np.cumsum(x_l[lo:hi] * alpha_grow))
            yr = decay * (r * state_r + np.cumsum(x_r[lo:hi] * alpha_grow))
        else:
            d_sub = decay[:m]
            ag_sub = alpha_grow[:m]
            yl = d_sub * (r * state_l + np.cumsum(x_l[lo:hi] * ag_sub))
            yr = d_sub * (r * state_r + np.cumsum(x_r[lo:hi] * ag_sub))
        out_l[lo:hi] = yl
        out_r[lo:hi] = yr
        state_l = float(yl[-1])
        state_r = float(yr[-1])
    return out_l, out_r, state_l, state_r


def _lowpass_time_varying_stereo_np(
    x_l,
    x_r,
    fcs,
    sample_rate: int,
    state_l: float,
    state_r: float,
):
    """One-pole stereo low-pass with per-frame cutoff `fcs` (Hz), vectorized in chunks."""
    n = len(fcs)
    if n == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            float(state_l),
            float(state_r),
        )
    neg_log_r = (2.0 * math.pi / float(sample_rate)) * fcs
    max_nlr = float(np.max(neg_log_r))
    if max_nlr <= 0.0:
        sl = float(state_l)
        sr = float(state_r)
        return np.full(n, sl, dtype=np.float64), np.full(n, sr, dtype=np.float64), sl, sr
    if max_nlr == float(np.min(neg_log_r)):
        alpha = 1.0 - math.exp(-max_nlr)
        return _lowpass_stereo_np(x_l, x_r, alpha, state_l, state_r)
    chunk = min(n, max(1, int(_LP_MAX_EXPONENT / max_nlr)))
    out_l = np.empty(n, dtype=np.float64)
    out_r = np.empty(n, dtype=np.float64)
    alpha_arr = -np.expm1(-neg_log_r)
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        w = np.exp(np.cumsum(neg_log_r[lo:hi]))
        p = 1.0 / w
        wa = w * alpha_arr[lo:hi]
        yl = p * (state_l + np.cumsum(wa * x_l[lo:hi]))
        yr = p * (state_r + np.cumsum(wa * x_r[lo:hi]))
        out_l[lo:hi] = yl
        out_r[lo:hi] = yr
        state_l = float(yl[-1])
        state_r = float(yr[-1])
    return out_l, out_r, state_l, state_r


def _soft_limit_array(buf, frames: int) -> Any:
    """Applies the master soft limiter to `buf[:frames]` and returns a float64 array in [-1.0, 1.0]."""
    if frames <= 0:
        return np.empty(0, dtype=np.float64)
    sub = buf[:frames] if len(buf) != frames else buf
    room = 1.0 - LIMITER_KNEE
    a = np.abs(sub)
    max_a = float(np.max(a))
    if math.isfinite(max_a):
        if max_a <= LIMITER_KNEE:
            return sub
        limited = np.where(
            a <= LIMITER_KNEE,
            a,
            LIMITER_KNEE + room * np.tanh((a - LIMITER_KNEE) / room),
        )
        return np.copysign(limited, sub)
    buf_clean = np.nan_to_num(sub, nan=0.0, posinf=1.0, neginf=-1.0)
    a_clean = np.abs(buf_clean)
    limited = np.where(
        a_clean <= LIMITER_KNEE,
        a_clean,
        LIMITER_KNEE + room * np.tanh((a_clean - LIMITER_KNEE) / room),
    )
    return np.copysign(limited, buf_clean)


_SM64_C1 = np.uint64(0xBF58476D1CE4E5B9)
_SM64_C2 = np.uint64(0x94D049BB133111EB)
_SM64_WEYL = np.uint64(0x9E3779B97F4A7C15)
_INV_2P32 = 1.0 / 4294967296.0
# Auto-blank dither below -120 dBFS (0.032 of a 16-bit LSB, matching _SILENCE_DB and FX tail_seconds)
# so digital silence, float64 rounding dust, and post-tail FX residue quantize to exact integer 0.
_DITHER_SILENCE_GATE = 1e-6


def _mix64_scalar(x: int) -> int:
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def _stem_dither_tag(name: str) -> int:
    """Deterministic 64-bit FNV-1a tag for stem dither streams (bit 63 set so never 0)."""
    h = 0xCBF29CE484222325
    for b in name.encode("utf-8"):
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h | 0x8000000000000000


def _tpdf_dither_at(abs_idx: np.ndarray, seed: int, stream_tag: int, channel: int) -> np.ndarray:
    """Stateless counter-based TPDF dither in (-1.0, +1.0) LSB keyed on (seed, stream_tag, channel, abs_idx)."""
    s_mix = _mix64_scalar(int(seed) & 0xFFFFFFFFFFFFFFFF)
    t_mix = _mix64_scalar(
        (int(stream_tag) & 0xFFFFFFFFFFFFFFFF) ^ ((int(channel) + 1) * 0xD1B54A32D192ED03)
    )
    key = np.uint64((s_mix ^ t_mix) & 0xFFFFFFFFFFFFFFFF)
    with np.errstate(over="ignore"):
        z = key + (abs_idx + np.uint64(1)) * _SM64_WEYL
        z = (z ^ (z >> np.uint64(30))) * _SM64_C1
        z = (z ^ (z >> np.uint64(27))) * _SM64_C2
        z = z ^ (z >> np.uint64(31))
    lo = (z & np.uint64(0xFFFFFFFF)).astype(np.float64)
    hi = (z >> np.uint64(32)).astype(np.float64)
    return (lo + hi + 1.0) * _INV_2P32 - 1.0


def _quantize_channel_pcm16(
    lim: np.ndarray,
    frames: int,
    seed: int,
    stream_tag: int,
    channel: int,
    abs_frame_start: int,
) -> np.ndarray:
    """Quantizes float64 [-1.0, 1.0] samples to <i2 with stateless TPDF dither above -120 dBFS."""
    if frames <= 0:
        return np.empty(0, dtype="<i2")
    nz_mask = np.abs(lim) > _DITHER_SILENCE_GATE
    if not nz_mask.any():
        return np.zeros(frames, dtype="<i2")
    if nz_mask.all():
        abs_idx = np.arange(abs_frame_start, abs_frame_start + frames, dtype=np.uint64)
        dither = _tpdf_dither_at(abs_idx, seed, stream_tag, channel)
        q = np.round(lim * 32767.0 + dither)
        return np.clip(q, -32767.0, 32767.0).astype("<i2")
    out = np.zeros(frames, dtype="<i2")
    nz_pos = np.flatnonzero(nz_mask)
    abs_idx = np.uint64(abs_frame_start) + nz_pos.astype(np.uint64)
    dither = _tpdf_dither_at(abs_idx, seed, stream_tag, channel)
    q = np.round(lim[nz_pos] * 32767.0 + dither)
    out[nz_pos] = np.clip(q, -32767.0, 32767.0).astype("<i2")
    return out


def _encode_frames_stereo(
    buf_l: Any,
    buf_r: Any,
    frames: int,
    audio_format: str = "pcm16",
    *,
    seed: int = 0,
    stream_tag: int = 0,
    abs_frame_start: int = 0,
) -> bytes:
    """Soft-limits and encodes mixed stereo float buffers as `pcm16` (TPDF-dithered), `pcm24`, or `float32`."""
    if frames <= 0:
        return b""
    lim_l = _soft_limit_array(buf_l, frames)
    lim_r = _soft_limit_array(buf_r, frames)
    if audio_format == "pcm16":
        pcm = np.empty(2 * frames, dtype="<i2")
        pcm[0::2] = _quantize_channel_pcm16(lim_l, frames, seed, stream_tag, 0, abs_frame_start)
        pcm[1::2] = _quantize_channel_pcm16(lim_r, frames, seed, stream_tag, 1, abs_frame_start)
        return pcm.tobytes()
    if audio_format == "pcm24":
        if not (np.any(lim_l) or np.any(lim_r)):
            return b"\x00" * (frames * 6)
        inter = np.empty(2 * frames, dtype=np.float64)
        inter[0::2] = lim_l
        inter[1::2] = lim_r
        i32 = np.clip(np.round(inter * 8388607.0), -8388607.0, 8388607.0).astype("<i4")
        return i32.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    # float32
    inter_f = np.empty(2 * frames, dtype="<f4")
    inter_f[0::2] = lim_l.astype("<f4") + np.float32(0.0)
    inter_f[1::2] = lim_r.astype("<f4") + np.float32(0.0)
    return inter_f.tobytes()


def _encode_frames_mono(
    buf_l: Any,
    buf_r: Any,
    frames: int,
    audio_format: str = "pcm16",
    *,
    seed: int = 0,
    stream_tag: int = 0,
    abs_frame_start: int = 0,
) -> bytes:
    """Soft-limits stereo channels, sums `(lim_l + lim_r) / 2` post-limiter, and encodes 1-channel frames."""
    if frames <= 0:
        return b""
    lim_l = _soft_limit_array(buf_l, frames)
    lim_r = _soft_limit_array(buf_r, frames)
    if lim_l is lim_r or np.array_equal(lim_l, lim_r):
        mono = lim_l
    else:
        mono = 0.5 * (lim_l + lim_r)
    if audio_format == "pcm16":
        return _quantize_channel_pcm16(mono, frames, seed, stream_tag, 2, abs_frame_start).tobytes()
    if audio_format == "pcm24":
        if not np.any(mono):
            return b"\x00" * (frames * 3)
        i32 = np.clip(np.round(mono * 8388607.0), -8388607.0, 8388607.0).astype("<i4")
        return i32.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    # float32
    return (mono.astype("<f4") + np.float32(0.0)).tobytes()


def _to_pcm(buf_l, buf_r, frames: int) -> bytes:
    """Soft-limits and quantizes mixed float buffers to interleaved 16-bit stereo PCM."""
    return _encode_frames_stereo(buf_l, buf_r, frames, "pcm16")


def _to_pcm_mono(buf_l, buf_r, frames: int) -> bytes:
    """Soft-limits stereo channels, sums `(lim_l + lim_r) / 2` post-limiter, and quantizes to 1-channel 16-bit PCM."""
    return _encode_frames_mono(buf_l, buf_r, frames, "pcm16")


def _new_buffers(frames: int):
    return np.zeros(frames), np.zeros(frames)


def _eval_linear_env_list(pts: List[Tuple[float, float]], f_start: int, n: int) -> Any:
    """Evaluates a piecewise-linear envelope `[(t_frame, val), ...]` over `n` frames starting at `f_start`."""
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    num_pts = len(pts)
    if num_pts == 1:
        return np.full(n, float(pts[0][1]), dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    t_first, v_first = pts[0]
    t_last, v_last = pts[-1]

    pre_end = min(n, max(0, math.ceil(t_first - f_start)))
    if pre_end > 0:
        out[:pre_end] = v_first

    post_start = max(0, min(n, math.ceil(t_last - f_start)))
    if post_start < n:
        out[post_start:] = v_last

    if pre_end < post_start:
        for seg in range(num_pts - 1):
            t0, v0 = pts[seg]
            t1, v1 = pts[seg + 1]
            if t1 <= t0:
                continue
            lo = max(0, math.ceil(t0 - f_start))
            hi = min(n, math.ceil(t1 - f_start))
            if hi <= lo:
                continue
            if abs(v1 - v0) <= 1e-15:
                out[lo:hi] = v1
            else:
                inv_dt = 1.0 / (t1 - t0)
                f_idx = (f_start + lo) + np.arange(hi - lo, dtype=np.float64)
                out[lo:hi] = v0 + (f_idx - t0) * (inv_dt * (v1 - v0))
    return out


def _eval_exp_env_list(pts: List[Tuple[float, float]], f_start: int, n: int) -> Any:
    """Evaluates a piecewise-exponential envelope `[(t_frame, val), ...]` over `n` frames starting at `f_start`."""
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    num_pts = len(pts)
    if num_pts == 1:
        return np.full(n, float(pts[0][1]), dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    t_first, v_first = pts[0]
    t_last, v_last = pts[-1]

    pre_end = min(n, max(0, math.ceil(t_first - f_start)))
    if pre_end > 0:
        out[:pre_end] = v_first

    post_start = max(0, min(n, math.ceil(t_last - f_start)))
    if post_start < n:
        out[post_start:] = v_last

    if pre_end < post_start:
        for seg in range(num_pts - 1):
            t0, v0 = pts[seg]
            t1, v1 = pts[seg + 1]
            if t1 <= t0:
                continue
            lo = max(0, math.ceil(t0 - f_start))
            hi = min(n, math.ceil(t1 - f_start))
            if hi <= lo:
                continue
            if abs(v1 - v0) <= 1e-12:
                out[lo:hi] = v1
            elif v0 > 0.0 and v1 > 0.0:
                inv_dt = 1.0 / (t1 - t0)
                f_idx = (f_start + lo) + np.arange(hi - lo, dtype=np.float64)
                frac = (f_idx - t0) * inv_dt
                out[lo:hi] = v0 * np.power(v1 / v0, frac)
            else:
                inv_dt = 1.0 / (t1 - t0)
                f_idx = (f_start + lo) + np.arange(hi - lo, dtype=np.float64)
                out[lo:hi] = v0 + (f_idx - t0) * (inv_dt * (v1 - v0))
    return out


def _step_env_exhaustion_frames(
    pts: List[Tuple[float, float]],
    dist: float,
    scale: float = 1.0,
) -> int:
    """Returns exact output frames before `_eval_exp_env_list(pts, ...)` covers `dist` sample frames."""
    if dist <= 0.0 or not pts:
        return 0
    num_pts = len(pts)
    if num_pts == 1:
        s = abs(float(pts[0][1])) * scale
        return int(math.ceil(dist / s)) if s > 0.0 else 0

    rem = float(dist)
    t_first, v_first = pts[0]
    t_last, v_last = pts[-1]
    pre_end = max(0, math.ceil(t_first))
    if pre_end > 0:
        s = abs(v_first) * scale
        seg_sum = pre_end * s
        if rem <= seg_sum:
            return max(1, min(pre_end, int(math.ceil(rem / s)))) if s > 0.0 else 0
        rem -= seg_sum

    for seg in range(num_pts - 1):
        t0, v0 = pts[seg]
        t1, v1 = pts[seg + 1]
        if t1 <= t0:
            continue
        lo = max(0, math.ceil(t0))
        hi = max(0, math.ceil(t1))
        m_seg = hi - lo
        if m_seg <= 0:
            continue
        if abs(v1 - v0) <= 1e-12:
            s = abs(v1) * scale
            seg_sum = m_seg * s
            if rem <= seg_sum:
                m = max(1, min(m_seg, int(math.ceil(rem / s)))) if s > 0.0 else 0
                return lo + m
            rem -= seg_sum
        elif v0 > 0.0 and v1 > 0.0:
            s0 = v0 * scale
            s1 = v1 * scale
            inv_dt = 1.0 / (t1 - t0)
            a0 = s0 * ((s1 / s0) ** ((lo - t0) * inv_dt))
            if m_seg == 1:
                if rem <= a0:
                    return lo + 1
                rem -= a0
                continue
            log_r = math.log(s1 / s0) * inv_dt
            denom = math.expm1(log_r)
            if abs(denom) <= 1e-15:
                seg_sum = m_seg * a0
                if rem <= seg_sum:
                    return lo + max(1, min(m_seg, int(math.ceil(rem / a0))))
                rem -= seg_sum
            else:
                seg_sum = a0 * math.expm1(m_seg * log_r) / denom
                if rem <= seg_sum:
                    arg = (rem / a0) * denom
                    if arg <= -1.0:
                        m = m_seg
                    else:
                        m = max(1, min(m_seg, int(math.ceil(math.log1p(arg) / log_r))))
                    while m > 1 and a0 * math.expm1((m - 1) * log_r) / denom >= rem:
                        m -= 1
                    while m < m_seg and a0 * math.expm1(m * log_r) / denom < rem:
                        m += 1
                    return lo + m
                rem -= seg_sum
        else:
            inv_dt = 1.0 / (t1 - t0)
            a0 = abs(v0 + (lo - t0) * inv_dt * (v1 - v0)) * scale
            if m_seg == 1:
                if rem <= a0:
                    return lo + 1
                rem -= a0
                continue
            d = (abs(v1) - abs(v0)) * scale * inv_dt
            seg_sum = m_seg * a0 + 0.5 * d * m_seg * (m_seg - 1)
            if rem <= seg_sum:
                b = a0 - 0.5 * d
                disc = max(0.0, b * b + 2.0 * d * rem)
                m = max(1, min(m_seg, int(math.ceil(2.0 * rem / (b + math.sqrt(disc))))))
                while m > 1 and (m - 1) * a0 + 0.5 * d * (m - 1) * (m - 2) >= rem:
                    m -= 1
                while m < m_seg and m * a0 + 0.5 * d * m * (m - 1) < rem:
                    m += 1
                return lo + m
            rem -= seg_sum

    post_start = max(0, math.ceil(t_last))
    s_last = abs(v_last) * scale
    if s_last <= 0.0:
        return post_start
    return post_start + max(1, int(math.ceil(rem / s_last)))


def _eval_voice_gains_list(
    amp_pts: Optional[List[Tuple[float, float]]],
    pan_pts: Optional[List[Tuple[float, float]]],
    base_amp: float,
    base_pan: float,
    f_start: int,
    n: int,
    stereo_balance: bool = False,
) -> Tuple[Any, Any]:
    """Computes per-frame stereo `(gains_l, gains_r)` when `amp_env` or `pan_env` is active."""
    amps = _eval_linear_env_list(amp_pts, f_start, n) if amp_pts is not None else None
    if pan_pts is None:
        if stereo_balance:
            ca = min(1.0, 1.0 - base_pan)
            sa = min(1.0, 1.0 + base_pan)
        else:
            angle = (base_pan + 1.0) * (math.pi / 4.0)
            ca = math.cos(angle)
            sa = math.sin(angle)
        if amps is None:
            return np.full(n, base_amp * ca, dtype=np.float64), np.full(n, base_amp * sa, dtype=np.float64)
        return amps * ca, amps * sa
    pans = np.clip(_eval_linear_env_list(pan_pts, f_start, n), -1.0, 1.0)
    if stereo_balance:
        gl = np.minimum(1.0, 1.0 - pans)
        gr = np.minimum(1.0, 1.0 + pans)
        if amps is None:
            return gl * base_amp, gr * base_amp
        return gl * amps, gr * amps
    ang = (pans + 1.0) * (math.pi / 4.0)
    if amps is None:
        return np.cos(ang) * base_amp, np.sin(ang) * base_amp
    return np.cos(ang) * amps, np.sin(ang) * amps


def _apply_bus_amp_env(
    buf_l: Any,
    buf_r: Any,
    pts: List[Tuple[float, float]],
    block_start: int,
    frames: int,
) -> None:
    """Multiplies stereo bus buffers in-place by a bus amplitude breakpoint envelope."""
    if not pts or frames <= 0:
        return
    g_arr = _eval_linear_env_list(pts, block_start, frames)
    buf_l[:frames] *= g_arr
    buf_r[:frames] *= g_arr


class _Voice:
    """Render state of one note while it is sounding."""

    def __init__(
        self,
        event: NoteEvent,
        start_frame: int,
        sample_rate: int,
        seed: int,
        anc_bus_gain: float = 1.0,
        own_bus_gain: float = 1.0,
    ):
        self.start_frame = start_frame
        self.fx_id = getattr(event, "fx_id", None)
        self.source = getattr(event, "source", None) or "main"
        self.synth = getattr(event, "requested_synth", None) or getattr(event, "synth", "unknown")
        self.bus = getattr(event, "bus", None)
        self.insert_bus = getattr(event, "insert_bus", None)
        self.send_bus = getattr(event, "send_bus", None)
        self.send = getattr(event, "send", None)
        self.pos = 0
        self.last_peak = 0.0
        self.overflow = False
        osc_params = {k: v for k, v in event.extra_params.items() if k in OSC_PARAMS}
        if osc_params.get("target_vowel") is not None and osc_params.get("vowel_dur") is None:
            osc_params["vowel_dur"] = max(0.001, float(event.duration))
        vowel_env = event.extra_params.get("vowel_env")
        freq_env = getattr(event, "freq_env", None)
        target_freq = getattr(event, "target_freq", None)
        slide_dur = getattr(event, "slide_dur", 0.0)
        if slide_dur > 0:
            slide_frames = int(round(slide_dur * sample_rate))
        elif target_freq is not None:
            slide_frames = int(round(event.duration * sample_rate))
        else:
            slide_frames = 0
        if anc_bus_gain == 0.0 and hasattr(event, "_unscaled_amp"):
            eff_amp = float(getattr(event, "_unscaled_amp", 0.0)) * own_bus_gain
            raw_amp_env = getattr(event, "_unscaled_amp_env", None)
            env_scale = own_bus_gain
        else:
            inv_anc = (1.0 / anc_bus_gain) if (anc_bus_gain > 0.0 and anc_bus_gain != 1.0) else 1.0
            eff_amp = float(getattr(event, "amp", 0.5)) * inv_anc
            raw_amp_env = getattr(event, "amp_env", None)
            env_scale = inv_anc
        if raw_amp_env:
            vel_amp = max(
                (max(0.0, float(v) * env_scale) for _, v in raw_amp_env if math.isfinite(float(v))),
                default=0.5,
            )
        else:
            vel_amp = max(0.0, eff_amp) if math.isfinite(eff_amp) else 0.5
        self.osc = Oscillator(
            event.synth,
            event.freq,
            sample_rate,
            seed=seed,
            target_freq=target_freq,
            slide_frames=slide_frames,
            velocity=vel_amp,
            attack_sec=event.attack,
            freq_env=freq_env,
            vowel_env=vowel_env,
            **osc_params,
        )
        self.env = Envelope(sample_rate, event.attack, event.decay, event.sustain,
                            event.release, event.sustain_level)
        pan = max(-1.0, min(1.0, event.pan))
        self._base_amp = eff_amp
        self._base_pan = pan
        angle = (pan + 1.0) * (math.pi / 4.0)  # constant-power pan law
        self.gain_l = math.cos(angle) * eff_amp
        self.gain_r = math.sin(angle) * eff_amp
        self._amp_env_frames: Optional[List[Tuple[float, float]]] = (
            [(max(0.0, float(t) * sample_rate), float(v) * env_scale) for t, v in raw_amp_env]
            if raw_amp_env
            else None
        )
        raw_pan_env = getattr(event, "pan_env", None)
        self._pan_env_frames: Optional[List[Tuple[float, float]]] = (
            [(max(0.0, float(t) * sample_rate), max(-1.0, min(1.0, float(v)))) for t, v in raw_pan_env]
            if raw_pan_env
            else None
        )
        if not (math.isfinite(self.gain_l) and math.isfinite(self.gain_r)) or abs(self.gain_l) > 100.0 or abs(self.gain_r) > 100.0:
            self.overflow = True
            self.last_peak = float("inf") if not (math.isfinite(self.gain_l) and math.isfinite(self.gain_r)) else max(abs(self.gain_l), abs(self.gain_r))
        # Filter configuration:
        # - Static non-resonant cutoff uses the fast one-pole low-pass (self.alpha).
        # - Filter envelope (cutoff_peak, cutoff_env) or resonance (res > 0) uses a 2-pole TPT SVF.
        self.alpha = None
        self.lp = 0.0
        self._use_svf = False
        self._svf_s1 = 0.0
        self._svf_s2 = 0.0
        self._filter_pos = 0
        self._svf_decay_frames = 0
        self._svf_fc_peak = 2000.0
        self._svf_fc_end = 2000.0
        self._svf_fc_ratio = 1.0
        self._svf_inv_decay = 1.0
        self._svf_pi_over_sr = math.pi / sample_rate
        self._svf_k = 1.41421356
        self._svf_g_end = 0.0
        self._svf_denom_end = 1.0
        self._svf_end_key: Optional[Tuple[float, float, float]] = None
        self._svf_end_decay: Optional[np.ndarray] = None
        self._svf_end_g_inv_d: Optional[np.ndarray] = None

        res = float(getattr(event, "res", 0.0))
        if not math.isfinite(res) or res < 0.0 or res >= 1.0:
            raise ValueError(f"res must be in [0.0, 1.0), got {res!r}")
        cutoff_decay = float(getattr(event, "cutoff_decay", 0.5))
        if not math.isfinite(cutoff_decay) or cutoff_decay < 0.0:
            raise ValueError(f"cutoff_decay must be >= 0.0, got {cutoff_decay!r}")
        cutoff_peak = getattr(event, "cutoff_peak", None)
        raw_cutoff_env = getattr(event, "cutoff_env", None)
        self._cutoff_env_frames: Optional[List[Tuple[float, float]]] = (
            [(max(0.0, float(t) * sample_rate), max(20.0, min(0.45 * sample_rate, _to_hz(hz)))) for t, hz in raw_cutoff_env]
            if raw_cutoff_env
            else None
        )

        if self._cutoff_env_frames is not None:
            self._use_svf = True
            self._svf_k = 1.41421356 * (1.0 - 0.92 * res)
            fc_end = self._cutoff_env_frames[-1][1]
            self._svf_fc_end = fc_end
            self._svf_g_end = math.tan(self._svf_pi_over_sr * fc_end)
            self._svf_denom_end = 1.0 + self._svf_g_end * (self._svf_g_end + self._svf_k)
        elif cutoff_peak is not None or (event.cutoff is not None and res > 0.0):
            self._use_svf = True
            self._svf_k = 1.41421356 * (1.0 - 0.92 * res)
            if cutoff_peak is not None:
                fc_peak = max(20.0, min(0.45 * sample_rate, _to_hz(cutoff_peak)))
                if event.cutoff is not None:
                    fc_end = max(20.0, min(0.45 * sample_rate, _to_hz(event.cutoff)))
                else:
                    fc_end = max(80.0, min(1000.0, event.freq * 2.5, fc_peak * 0.2))
                decay_frames = int(round(cutoff_decay * sample_rate))
            else:
                fc_end = max(20.0, min(0.45 * sample_rate, _to_hz(event.cutoff)))
                fc_peak = fc_end
                decay_frames = 0
            self._svf_fc_peak = fc_peak
            self._svf_fc_end = fc_end
            if decay_frames > 0 and abs(fc_peak - fc_end) > 1e-6:
                self._svf_decay_frames = decay_frames
                self._svf_fc_ratio = fc_end / fc_peak
                self._svf_inv_decay = 1.0 / float(decay_frames)
            self._svf_g_end = math.tan(self._svf_pi_over_sr * fc_end)
            self._svf_denom_end = 1.0 + self._svf_g_end * (self._svf_g_end + self._svf_k)
        elif event.cutoff is not None:
            fc = _to_hz(event.cutoff)
            if fc < 0.45 * sample_rate:
                self.alpha = 1.0 - math.exp(-2.0 * math.pi * fc / sample_rate)

    def _apply_svf(self, wave_: Any, n: int) -> Any:
        if n <= 0:
            return np.empty(0, dtype=np.float64)
        wave_arr = (
            wave_
            if (isinstance(wave_, np.ndarray) and wave_.dtype == np.float64)
            else np.asarray(wave_, dtype=np.float64)
        )
        if len(wave_arr) > n:
            wave_arr = wave_arr[:n]

        s1 = self._svf_s1
        s2 = self._svf_s2
        k = self._svf_k
        pos = self._filter_pos
        decay_f = self._svf_decay_frames
        g_end = self._svf_g_end
        denom_end = self._svf_denom_end
        fc_peak = self._svf_fc_peak
        fc_ratio = self._svf_fc_ratio
        inv_decay = self._svf_inv_decay
        pi_over_sr = self._svf_pi_over_sr
        knee = 1.05
        room = 0.35

        sigma = 0.5 * math.sqrt(max(1e-12, 4.0 - k * k))
        w2 = complex(0.5 * k, sigma)
        z0 = complex(s1 + 0.5 * k * s2, sigma * s2)
        z = z0

        cutoff_env = self._cutoff_env_frames
        if cutoff_env is not None:
            if len(cutoff_env) >= 1 and pos >= cutoff_env[-1][0] and abs(self._svf_fc_end - cutoff_env[-1][1]) <= 1e-12:
                tv_len = 0
                g_arr = None
            else:
                fcs = _eval_exp_env_list(cutoff_env, pos, n)
                g_arr = np.tan(pi_over_sr * fcs)
                tv_len = n
        elif decay_f > 0 and pos < decay_f:
            tv_len = min(n, decay_f - pos)
            idx = pos + np.arange(tv_len, dtype=np.float64)
            fc = fc_peak * np.power(fc_ratio, idx * inv_decay)
            g_arr = np.tan(pi_over_sr * fc)
        else:
            tv_len = 0
            g_arr = None

        rem = n - tv_len
        if tv_len == 0:
            end_key = (g_end, denom_end, k)
            lam_end = complex(1.0 - g_end * g_end, 2.0 * g_end * sigma) / denom_end
            gamma_end = (2.0 * g_end * (1.0 + g_end * w2)) / denom_end
            neg_log_r = -math.log(max(abs(lam_end), 1e-30))
            chunk = min(max(n, 4096), max(1, int(500.0 / max(neg_log_r, 1e-12))))
            target = min(max(n, min(4096, chunk)), chunk)
            decay = self._svf_end_decay
            g_inv_d = self._svf_end_g_inv_d
            if self._svf_end_key != end_key or decay is None or g_inv_d is None or len(decay) < target:
                decay = np.cumprod(np.full(target, lam_end, dtype=np.complex128))
                g_inv_d = gamma_end / decay
                self._svf_end_key = end_key
                self._svf_end_decay = decay
                self._svf_end_g_inv_d = g_inv_d
            if n <= chunk:
                z_next = (z + np.cumsum(wave_arr * g_inv_d[:n])) * decay[:n]
                z = z_next[-1]
            else:
                z_next = np.empty(n, dtype=np.complex128)
                for lo in range(0, n, chunk):
                    hi = min(lo + chunk, n)
                    c = hi - lo
                    zn = (z + np.cumsum(wave_arr[lo:hi] * g_inv_d[:c])) * decay[:c]
                    z_next[lo:hi] = zn
                    z = zn[-1]
        else:
            denom_arr = 1.0 + g_arr * (g_arr + k)
            lam_arr = ((1.0 - g_arr * g_arr) + 1j * (2.0 * sigma * g_arr)) / denom_arr
            gamma_arr = (2.0 * g_arr * (1.0 + w2 * g_arr)) / denom_arr
            u_arr = gamma_arr * wave_arr[:tv_len]
            tv_chunk = 128
            n_full = tv_len // tv_chunk
            m = n_full * tv_chunk
            if n_full > 0 and m == n:
                lam_m = lam_arr.reshape(n_full, tv_chunk)
                u_m = u_arr.reshape(n_full, tv_chunk)
                P = np.cumprod(lam_m, axis=1)
                zn_part = np.cumsum(u_m / P, axis=1) * P
                p_end = P[:, -1].tolist()
                zp_end = zn_part[:, -1].tolist()
                z_inits = np.empty(n_full, dtype=np.complex128)
                for c in range(n_full):
                    z_inits[c] = z
                    z = z * p_end[c] + zp_end[c]
                z_next = (zn_part + z_inits[:, None] * P).ravel()
            else:
                z_next = np.empty(n, dtype=np.complex128)
                if n_full > 0:
                    lam_m = lam_arr[:m].reshape(n_full, tv_chunk)
                    u_m = u_arr[:m].reshape(n_full, tv_chunk)
                    P = np.cumprod(lam_m, axis=1)
                    zn_part = np.cumsum(u_m / P, axis=1) * P
                    p_end = P[:, -1].tolist()
                    zp_end = zn_part[:, -1].tolist()
                    z_inits = np.empty(n_full, dtype=np.complex128)
                    for c in range(n_full):
                        z_inits[c] = z
                        z = z * p_end[c] + zp_end[c]
                    z_next[:m] = (zn_part + z_inits[:, None] * P).ravel()
                if m < tv_len:
                    P_r = np.cumprod(lam_arr[m:tv_len])
                    zn_r = (z + np.cumsum(u_arr[m:tv_len] / P_r)) * P_r
                    z_next[m:tv_len] = zn_r
                    z = zn_r[-1]
                if rem > 0:
                    end_key = (g_end, denom_end, k)
                    lam_end = complex(1.0 - g_end * g_end, 2.0 * g_end * sigma) / denom_end
                    gamma_end = (2.0 * g_end * (1.0 + g_end * w2)) / denom_end
                    neg_log_r = -math.log(max(abs(lam_end), 1e-30))
                    chunk = min(max(rem, 4096), max(1, int(500.0 / max(neg_log_r, 1e-12))))
                    target = min(max(rem, min(4096, chunk)), chunk)
                    decay = self._svf_end_decay
                    g_inv_d = self._svf_end_g_inv_d
                    if self._svf_end_key != end_key or decay is None or g_inv_d is None or len(decay) < target:
                        decay = np.cumprod(np.full(target, lam_end, dtype=np.complex128))
                        g_inv_d = gamma_end / decay
                        self._svf_end_key = end_key
                        self._svf_end_decay = decay
                        self._svf_end_g_inv_d = g_inv_d
                    for lo in range(tv_len, n, chunk):
                        hi = min(lo + chunk, n)
                        c = hi - lo
                        zn = (z + np.cumsum(wave_arr[lo:hi] * g_inv_d[:c])) * decay[:c]
                        z_next[lo:hi] = zn
                        z = zn[-1]

        zi = z_next.imag
        v2 = np.empty(n, dtype=np.float64)
        v2[0] = z0.imag + zi[0]
        if n > 1:
            v2[1:] = zi[:-1] + zi[1:]
        v2 *= 0.5 / sigma

        s2_new = float(z.imag / sigma)
        s1_new = float(z.real - 0.5 * k * s2_new)
        self._svf_s1 = s1_new
        self._svf_s2 = s2_new
        self._filter_pos = pos + n

        a = np.abs(v2)
        mask = a > knee
        if np.any(mask):
            v2[mask] = np.copysign(knee + room * np.tanh((a[mask] - knee) * (1.0 / room)), v2[mask])
        return v2

    @property
    def done(self) -> bool:
        return self.pos >= self.env.total

    def mix_into(self, buf_l: Any, buf_r: Any, block_start: int) -> None:
        offset = max(0, self.start_frame - block_start)
        n = min(len(buf_l) - offset, self.env.total - self.pos)
        if n <= 0:
            return
        pos0 = self.pos
        has_gain_env = self._amp_env_frames is not None or self._pan_env_frames is not None
        wave_ = self.osc.render_array(n)
        if self._use_svf:
            wave_ = self._apply_svf(wave_, n)
        elif self.alpha is not None:
            wave_, self.lp = _lowpass_np(wave_, self.alpha, self.lp)
        s = wave_ * self.env.render_array(pos0, n)
        self.pos += n
        if has_gain_env:
            gl_arr, gr_arr = _eval_voice_gains_list(
                self._amp_env_frames, self._pan_env_frames, self._base_amp, self._base_pan, pos0, n
            )
            sl = s * gl_arr
            sr = s * gr_arr
        else:
            sl = s * self.gain_l
            sr = s * self.gain_r
        if np.any(np.isnan(sl)) or np.any(np.isinf(sl)) or np.any(np.isnan(sr)) or np.any(np.isinf(sr)):
            self.overflow = True
            self.last_peak = float("inf")
        else:
            max_l = float(np.max(np.abs(sl))) if len(sl) else 0.0
            max_r = float(np.max(np.abs(sr))) if len(sr) else 0.0
            vpeak = max(max_l, max_r)
            if vpeak > self.last_peak:
                self.last_peak = vpeak
            if vpeak > 100.0:
                self.overflow = True
        buf_l[offset:offset + n] += sl
        buf_r[offset:offset + n] += sr

    def _fast_forward_render_block(self, n: int) -> None:
        if n <= 0:
            return
        wave_ = self.osc.render_array(n)
        if self._use_svf:
            self._apply_svf(wave_, n)
        elif self.alpha is not None:
            _, self.lp = _lowpass_np(wave_, self.alpha, self.lp)
        self.pos += n

    def fast_forward(self, preroll_start: int, block_frames: int = BLOCK_FRAMES) -> None:
        """Advances voice state to `preroll_start` using block-aligned steps."""
        if self.start_frame >= preroll_start or self.done:
            return
        b0 = max(0, (self.start_frame // block_frames) * block_frames)
        if b0 >= preroll_start:
            return
        needs_warmup = (
            self._use_svf
            or self.alpha is not None
            or self.osc.kind in ("formant", "pluck", "noise", "pink_noise")
            or self.osc.noise > 0.0
            or self.osc.body is not None
        )
        warmup_blocks = 16
        warmup_start = (
            max(b0, preroll_start - warmup_blocks * block_frames)
            if needs_warmup
            else preroll_start
        )
        for blk in range(b0, preroll_start, block_frames):
            offset = max(0, self.start_frame - blk)
            n = min(block_frames - offset, self.env.total - self.pos)
            if n <= 0:
                break
            if blk < warmup_start:
                self.osc.advance_frames(n)
                self._filter_pos += n
                self.pos += n
            else:
                self._fast_forward_render_block(n)


class _SampleVoice:
    """Render state of one audio sample while it is playing."""

    def __init__(
        self,
        event: SampleEvent,
        start_frame: int,
        sample_rate: int,
        anc_bus_gain: float = 1.0,
        own_bus_gain: float = 1.0,
    ):
        self.start_frame = start_frame
        self.sample_rate = sample_rate
        self.fx_id = getattr(event, "fx_id", None)
        self.source = getattr(event, "source", None) or "main"
        self.synth = os.path.basename(getattr(event, "sample_path", "sample"))
        self.bus = getattr(event, "bus", None)
        self.insert_bus = getattr(event, "insert_bus", None)
        self.send_bus = getattr(event, "send_bus", None)
        self.send = getattr(event, "send", None)
        self.sample = get_sample(event.sample_path)
        self.xfade_gain_a = float(getattr(event, "xfade_gain_primary", 1.0))
        self.xfade_gain_b = float(getattr(event, "xfade_gain_secondary", 0.0))
        xfade_path = getattr(event, "xfade_sample_path", None)
        self.xfade_sample: Optional[SampleBuffer] = (
            get_sample(xfade_path) if (xfade_path and abs(self.xfade_gain_b) > 1e-9) else None
        )
        rel_path = getattr(event, "release_sample_path", None)
        if anc_bus_gain == 0.0 and hasattr(event, "_unscaled_release_sample_gain"):
            rel_gain = float(getattr(event, "_unscaled_release_sample_gain", 0.0) or 0.0)
        else:
            rel_gain = float(getattr(event, "release_sample_gain", 0.0) or 0.0)
        has_finite_note_off = event.sustain is not None or event.release is not None
        if rel_path and rel_gain > 1e-9 and has_finite_note_off:
            self.release_sample: Optional[SampleBuffer] = get_sample(rel_path)
            self.release_sample_gain: float = rel_gain
            rel_rate = float(getattr(event, "release_sample_rate", None) or event.rate)
            rel_sr_ratio = self.release_sample.sample_rate / float(sample_rate)
            self.release_step: float = max(1e-9, abs(rel_rate * rel_sr_ratio))
        else:
            self.release_sample = None
            self.release_sample_gain = 0.0
            self.release_step = 1.0
        self.pos = 0
        self.last_peak = 0.0
        self.overflow = False

        pan = max(-1.0, min(1.0, event.pan))
        if anc_bus_gain == 0.0 and hasattr(event, "_unscaled_amp"):
            inv_anc = own_bus_gain
            base_ev_amp = float(getattr(event, "_unscaled_amp", 0.0))
            raw_amp_env = getattr(event, "_unscaled_amp_env", None)
        else:
            inv_anc = (1.0 / anc_bus_gain) if (anc_bus_gain > 0.0 and anc_bus_gain != 1.0) else 1.0
            base_ev_amp = float(event.amp)
            raw_amp_env = getattr(event, "amp_env", None)
        self._inv_anc = inv_anc
        eff_amp = base_ev_amp * inv_anc * (self.xfade_gain_a if self.xfade_sample is None else 1.0)
        self._base_amp = eff_amp
        self._base_pan = pan
        self._stereo_balance = (self.sample.channels > 1) or (
            self.xfade_sample is not None and self.xfade_sample.channels > 1
        )
        if self.xfade_sample is not None and self._stereo_balance:
            # Preserve mono layer's -3 dB constant-power center-pan gain when crossfading
            # with a stereo layer (which switches the voice to 0 dB stereo balance law).
            mono_center = 1.0 / math.sqrt(2.0)
            if self.sample.channels <= 1:
                self.xfade_gain_a *= mono_center
            if self.xfade_sample.channels <= 1:
                self.xfade_gain_b *= mono_center
        self._rel_stereo_balance = (
            self.release_sample is not None and self.release_sample.channels > 1
        )
        if self._stereo_balance:
            # Stereo balance law: unity (1.0, 1.0) at center; opposite channel tapers linearly to 0.0 at hard pan.
            self.gain_l = min(1.0, 1.0 - pan) * eff_amp
            self.gain_r = min(1.0, 1.0 + pan) * eff_amp
        else:
            angle = (pan + 1.0) * (math.pi / 4.0)  # constant-power pan law for mono samples
            self.gain_l = math.cos(angle) * eff_amp
            self.gain_r = math.sin(angle) * eff_amp
        rel_eff_amp = self.release_sample_gain * inv_anc
        if self._rel_stereo_balance:
            self.rel_gain_l = min(1.0, 1.0 - pan) * rel_eff_amp
            self.rel_gain_r = min(1.0, 1.0 + pan) * rel_eff_amp
        else:
            angle = (pan + 1.0) * (math.pi / 4.0)
            self.rel_gain_l = math.cos(angle) * rel_eff_amp
            self.rel_gain_r = math.sin(angle) * rel_eff_amp
        single_gain = self.xfade_gain_a if self.xfade_sample is None else 1.0
        self._amp_env_frames: Optional[List[Tuple[float, float]]] = (
            [(max(0.0, float(t) * sample_rate), float(v) * inv_anc * single_gain) for t, v in raw_amp_env]
            if raw_amp_env
            else None
        )
        raw_pan_env = getattr(event, "pan_env", None)
        self._pan_env_frames: Optional[List[Tuple[float, float]]] = (
            [(max(0.0, float(t) * sample_rate), max(-1.0, min(1.0, float(v)))) for t, v in raw_pan_env]
            if raw_pan_env
            else None
        )
        if not (math.isfinite(self.gain_l) and math.isfinite(self.gain_r)) or abs(self.gain_l) > 100.0 or abs(self.gain_r) > 100.0:
            self.overflow = True
            self.last_peak = float("inf") if not (math.isfinite(self.gain_l) and math.isfinite(self.gain_r)) else max(abs(self.gain_l), abs(self.gain_r))

        # Filter
        self.alpha = None
        self.lp_l = 0.0
        self.lp_r = 0.0
        raw_cutoff_env = getattr(event, "cutoff_env", None)
        self._cutoff_env_frames: Optional[List[Tuple[float, float]]] = (
            [(max(0.0, float(t) * sample_rate), max(20.0, min(0.45 * sample_rate, _to_hz(hz)))) for t, hz in raw_cutoff_env]
            if raw_cutoff_env
            else None
        )
        if self._cutoff_env_frames is None and event.cutoff is not None:
            fc = _to_hz(event.cutoff)
            if fc < 0.45 * sample_rate:
                self.alpha = 1.0 - math.exp(-2.0 * math.pi * fc / sample_rate)

        # Base playback step: rate * (sample_sr / engine_sr)
        sr_ratio = self.sample.sample_rate / float(sample_rate)
        base_step = event.rate * sr_ratio
        if abs(base_step) < 1e-9:
            base_step = 1e-9 if base_step >= 0 else -1e-9

        n_frames = self.sample.n_frames
        start_norm = max(0.0, min(1.0, event.start))
        finish_norm = max(0.0, min(1.0, event.finish))

        # Play forward from the lower bound unless rate and window direction disagree.
        lo, hi = sorted((start_norm, finish_norm))
        forward = (event.rate >= 0) == (start_norm <= finish_norm)
        if forward:
            self.current_idx, self.finish_idx = lo * n_frames, hi * n_frames
            self.step = abs(base_step)
        else:
            self.current_idx, self.finish_idx = hi * n_frames, lo * n_frames
            self.step = -abs(base_step)
        self.start_idx = self.current_idx
        self._phase_idx = float(self.start_idx)
        self._phase_at_note_off: Optional[float] = None

        raw_rate_env = getattr(event, "rate_env", None)
        self._step_env_frames: Optional[List[Tuple[float, float]]] = None
        if raw_rate_env:
            step_sign = 1.0 if self.step >= 0 else -1.0
            self._step_env_frames = [
                (max(0.0, float(t_sec) * sample_rate), max(1e-9, abs(float(r) * sr_ratio)) * step_sign)
                for t_sec, r in raw_rate_env
            ]
            sample_frames_a = _step_env_exhaustion_frames(
                self._step_env_frames, abs(self.finish_idx - self.current_idx)
            )
        else:
            abs_step = abs(self.step)
            sample_frames_a = (
                int(math.ceil(abs(self.finish_idx - self.current_idx) / abs_step))
                if abs_step > 0
                else 0
            )

        (
            self.loop_enabled,
            self.loop_start,
            self.loop_end,
            self.loop_len,
            self.loop_xfade,
            self.loop_xfade_corr,
            self.has_tail,
            self.rel_xfade,
        ) = self._setup_layer_loop(
            self.sample, self.start_idx, self.finish_idx, self.step, forward, event, sample_rate
        )

        if self.xfade_sample is not None:
            sr_ratio_b = self.xfade_sample.sample_rate / float(sample_rate)
            base_step_b = event.rate * sr_ratio_b
            if abs(base_step_b) < 1e-9:
                base_step_b = 1e-9 if base_step_b >= 0 else -1e-9
            n_frames_b = self.xfade_sample.n_frames
            xf_start_raw = getattr(event, "xfade_start", None)
            xf_finish_raw = getattr(event, "xfade_finish", None)
            xf_start_norm = start_norm if xf_start_raw is None else max(0.0, min(1.0, float(xf_start_raw)))
            xf_finish_norm = finish_norm if xf_finish_raw is None else max(0.0, min(1.0, float(xf_finish_raw)))
            xf_lo, xf_hi = sorted((xf_start_norm, xf_finish_norm))
            xf_forward = (event.rate >= 0) == (xf_start_norm <= xf_finish_norm)
            if xf_forward:
                self.xfade_start_idx, self.xfade_finish_idx = xf_lo * n_frames_b, xf_hi * n_frames_b
                self.xfade_step = abs(base_step_b)
            else:
                self.xfade_start_idx, self.xfade_finish_idx = xf_hi * n_frames_b, xf_lo * n_frames_b
                self.xfade_step = -abs(base_step_b)
            self._xfade_sr_scale = sr_ratio_b / sr_ratio if sr_ratio > 0 else 1.0
            self._same_phase_b = (
                abs(self.xfade_start_idx - self.start_idx) < 1e-9
                and abs(self.xfade_step - self.step) < 1e-12
            )
            if self._step_env_frames is not None:
                sample_frames_b = _step_env_exhaustion_frames(
                    self._step_env_frames,
                    abs(self.xfade_finish_idx - self.xfade_start_idx),
                    scale=self._xfade_sr_scale,
                )
            else:
                abs_step_b = abs(self.xfade_step)
                sample_frames_b = (
                    int(math.ceil(abs(self.xfade_finish_idx - self.xfade_start_idx) / abs_step_b))
                    if abs_step_b > 0
                    else 0
                )
            sample_frames = max(sample_frames_a, sample_frames_b)
            (
                self.xfade_loop_enabled,
                self.xfade_loop_start,
                self.xfade_loop_end,
                self.xfade_loop_len,
                self.xfade_loop_xfade,
                self.xfade_loop_xfade_corr,
                self.xfade_has_tail,
                self.xfade_rel_xfade,
            ) = self._setup_layer_loop(
                self.xfade_sample,
                self.xfade_start_idx,
                self.xfade_finish_idx,
                self.xfade_step,
                xf_forward,
                event,
                sample_rate,
                explicit_loop_start=getattr(event, "xfade_loop_start", None),
                explicit_loop_end=getattr(event, "xfade_loop_end", None),
                use_event_loop_fallback=(
                    not getattr(event, "_per_region_loop", False)
                    and getattr(event, "xfade_loop_start", None) is None
                    and getattr(event, "xfade_loop_end", None) is None
                ),
                layer_start=xf_start_norm,
                layer_finish=xf_finish_norm,
            )
        else:
            self.xfade_start_idx = 0.0
            self.xfade_finish_idx = 0.0
            self.xfade_step = self.step
            self._xfade_sr_scale = 1.0
            self._same_phase_b = True
            sample_frames = sample_frames_a
            self.xfade_loop_enabled = False
            self.xfade_loop_start = 0.0
            self.xfade_loop_end = 0.0
            self.xfade_loop_len = 0.0
            self.xfade_loop_xfade = 0.0
            self.xfade_loop_xfade_corr = 0.0
            self.xfade_has_tail = False
            self.xfade_rel_xfade = 0.0

        any_loop = self.loop_enabled or self.xfade_loop_enabled

        min_fade = max(1, int(MIN_FADE_SECONDS * sample_rate))
        att_frames = max(min_fade, int(event.attack * sample_rate))
        dec_frames = max(0, int(event.decay * sample_rate))
        if event.release is not None:
            rel_frames = max(min_fade, int(event.release * sample_rate))
        else:
            rel_frames = min_fade

        if event.sustain is not None:
            sus_frames = max(0, int(event.sustain * sample_rate))
            orig_note_off = att_frames + dec_frames + sus_frames
            if not any_loop and sample_frames > 0 and orig_note_off + rel_frames > sample_frames:
                if orig_note_off + min_fade <= sample_frames:
                    rel_frames = sample_frames - orig_note_off
                elif att_frames + dec_frames + min_fade <= sample_frames:
                    rel_frames = min_fade
                    sus_frames = sample_frames - att_frames - dec_frames - rel_frames
                else:
                    sus_frames = 0
                    rel_frames = min(min_fade, max(1, sample_frames // 2))
                    avail = sample_frames - rel_frames
                    if avail <= 0:
                        att_frames = 1
                        dec_frames = 0
                    elif dec_frames == 0:
                        att_frames = avail
                    else:
                        att_dec = att_frames + dec_frames
                        scale = avail / att_dec
                        att_min = min(min_fade, max(1, avail // 2))
                        att_max = max(1, avail - 1) if avail >= 2 else 1
                        att_frames = max(att_min, min(att_max, int(att_frames * scale)))
                        dec_frames = avail - att_frames
            self.env = Envelope(
                sample_rate,
                sustain_level=event.sustain_level,
                attack_frames=att_frames,
                decay_frames=dec_frames,
                sustain_frames=sus_frames,
                release_frames=rel_frames,
            )
            self.total_frames = self.env.total if any_loop else min(sample_frames, self.env.total)
        else:
            fixed_frames = att_frames + dec_frames + rel_frames
            if fixed_frames > sample_frames and sample_frames > 0:
                if any_loop:
                    sus_frames = 0
                else:
                    scale = sample_frames / fixed_frames
                    att_frames = max(1, int(att_frames * scale))
                    dec_frames = int(dec_frames * scale)
                    rel_frames = max(1, sample_frames - att_frames - dec_frames)
                    sus_frames = 0
            else:
                sus_frames = max(0, sample_frames - fixed_frames)
            self.env = Envelope(
                sample_rate,
                sustain_level=event.sustain_level,
                attack_frames=att_frames,
                decay_frames=dec_frames,
                sustain_frames=sus_frames,
                release_frames=rel_frames,
            )
            orig_note_off = self.env.note_off
            self.total_frames = self.env.total if any_loop else min(sample_frames, self.env.total)

        if self.release_sample is not None and self.release_sample.n_frames > 0:
            self.rel_start_frame = orig_note_off
            self.rel_dur_frames = int(math.ceil(self.release_sample.n_frames / self.release_step))
            self.total_frames = max(self.total_frames, self.rel_start_frame + self.rel_dur_frames)
        else:
            self.rel_start_frame = 0
            self.rel_dur_frames = 0

    @staticmethod
    def _setup_layer_loop(
        sample_buf: Any,
        start_idx: float,
        finish_idx: float,
        step: float,
        forward: bool,
        event: SampleEvent,
        sample_rate: int,
        *,
        explicit_loop_start: Optional[float] = None,
        explicit_loop_end: Optional[float] = None,
        use_event_loop_fallback: bool = True,
        layer_start: Optional[float] = None,
        layer_finish: Optional[float] = None,
    ) -> Tuple[bool, float, float, float, float, float, bool, float]:
        loop_enabled = False
        loop_start = 0.0
        loop_end = 0.0
        loop_len = 0.0
        loop_xfade = 0.0
        loop_xfade_corr = 0.0
        has_tail = False
        rel_xfade = 0.0
        if getattr(event, "loop", False) and forward and step > 0:
            ev_ls = (
                explicit_loop_start
                if explicit_loop_start is not None
                else (getattr(event, "loop_start", None) if use_event_loop_fallback else None)
            )
            ev_le = (
                explicit_loop_end
                if explicit_loop_end is not None
                else (getattr(event, "loop_end", None) if use_event_loop_fallback else None)
            )
            has_explicit_loop = (ev_ls is not None) or (ev_le is not None)
            if has_explicit_loop:
                s_norm = max(0.0, min(1.0, float(getattr(event, "start", 0.0) if layer_start is None else layer_start)))
                f_norm = max(0.0, min(1.0, float(getattr(event, "finish", 1.0) if layer_finish is None else layer_finish)))
                bounds = validate_sample_loop_bounds(
                    sample_buf, ev_ls, ev_le, start=s_norm, finish=f_norm
                )
                assert bounds is not None
                ls, le = bounds
                raw_len = float(le - ls)
                sr_buf = max(1, sample_buf.sample_rate)
                min_tail = max(32, int(0.02 * sr_buf))
                ev_xf = getattr(event, "loop_crossfade", None)
                if ev_xf is not None:
                    xf_frames = float(ev_xf) * float(sample_rate) * max(abs(step), 1e-6)
                else:
                    xf_frames = DEFAULT_LOOP_CROSSFADE_SEC * float(sr_buf)
                # Keep crossfade reads strictly inside [ls, le] via inward loop_start shift:
                # eff_ls = ls + loop_xfade, eff_le = le, eff_len = raw_len - loop_xfade.
                max_xf = max(0.0, min(raw_len * 0.5, raw_len - 1.0))
                loop_xfade = float(max(0.0, min(xf_frames, max_xf)))
                eff_ls = float(ls) + loop_xfade
                eff_le = float(le)
                loop_enabled = True
                loop_start = eff_ls
                loop_end = eff_le
                loop_len = eff_le - eff_ls
                xf_n = min(int(loop_xfade), int(eff_ls) - int(ls), int(le) - int(eff_ls))
                if xf_n >= 8 and int(le) <= sample_buf.n_frames:
                    if hasattr(sample_buf, "get_loop_xfade_corr"):
                        loop_xfade_corr = sample_buf.get_loop_xfade_corr(int(eff_ls), int(le), xf_n)
                    else:
                        u_l = sample_buf.data_l[int(le) - xf_n : int(le)]
                        v_l = sample_buf.data_l[int(eff_ls) - xf_n : int(eff_ls)]
                        if sample_buf.channels > 1 and sample_buf.data_r is not sample_buf.data_l:
                            u_r = sample_buf.data_r[int(le) - xf_n : int(le)]
                            v_r = sample_buf.data_r[int(eff_ls) - xf_n : int(eff_ls)]
                            dot_uv = float(np.dot(u_l, v_l) + np.dot(u_r, v_r))
                            energy_u = float(np.dot(u_l, u_l) + np.dot(u_r, u_r))
                            energy_v = float(np.dot(v_l, v_l) + np.dot(v_r, v_r))
                        else:
                            dot_uv = float(np.dot(u_l, v_l))
                            energy_u = float(np.dot(u_l, u_l))
                            energy_v = float(np.dot(v_l, v_l))
                        denom_uv = math.sqrt(energy_u * energy_v)
                        if denom_uv > 1e-12:
                            loop_xfade_corr = float(max(0.0, min(1.0, dot_uv / denom_uv)))
                has_tail = (finish_idx - float(le)) >= float(min_tail)
                rel_xfade = float(min(max(16.0, 0.005 * sr_buf), loop_len * 0.5))
            else:
                s_fr = int(round(start_idx))
                f_fr = int(round(finish_idx))
                if hasattr(sample_buf, "get_loop_info_for_slice"):
                    loop_info = sample_buf.get_loop_info_for_slice(s_fr, f_fr)
                else:
                    loop_info = sample_buf.get_loop_info()
                if loop_info is not None:
                    ls, le, xf, ht = loop_info
                    if ls >= s_fr and le <= f_fr and (le - ls) >= 16:
                        loop_enabled = True
                        loop_start = float(ls)
                        loop_end = float(le)
                        loop_len = float(le - ls)
                        ev_xf = getattr(event, "loop_crossfade", None)
                        if ev_xf is not None:
                            xf_frames = float(ev_xf) * float(sample_rate) * max(abs(step), 1e-6)
                            loop_xfade = float(max(0.0, min(xf_frames, float(ls - start_idx), float(ls), loop_len * 0.5)))
                        else:
                            loop_xfade = float(min(xf, max(0, ls - start_idx)))
                        xf_n = min(int(round(loop_xfade)), int(ls), int(le - ls))
                        if xf_n >= 8 and int(le) <= sample_buf.n_frames:
                            if hasattr(sample_buf, "get_loop_xfade_corr"):
                                loop_xfade_corr = sample_buf.get_loop_xfade_corr(int(ls), int(le), xf_n)
                            else:
                                u_l = sample_buf.data_l[int(le) - xf_n : int(le)]
                                v_l = sample_buf.data_l[int(ls) - xf_n : int(ls)]
                                if sample_buf.channels > 1 and sample_buf.data_r is not sample_buf.data_l:
                                    u_r = sample_buf.data_r[int(le) - xf_n : int(le)]
                                    v_r = sample_buf.data_r[int(ls) - xf_n : int(ls)]
                                    dot_uv = float(np.dot(u_l, v_l) + np.dot(u_r, v_r))
                                    energy_u = float(np.dot(u_l, u_l) + np.dot(u_r, u_r))
                                    energy_v = float(np.dot(v_l, v_l) + np.dot(v_r, v_r))
                                else:
                                    dot_uv = float(np.dot(u_l, v_l))
                                    energy_u = float(np.dot(u_l, u_l))
                                    energy_v = float(np.dot(v_l, v_l))
                                denom_uv = math.sqrt(energy_u * energy_v)
                                if denom_uv > 1e-12:
                                    loop_xfade_corr = float(max(0.0, min(1.0, dot_uv / denom_uv)))
                        has_tail = bool(ht) and (finish_idx - le) >= 16
                        rel_xfade = float(min(max(16.0, 0.005 * sample_buf.sample_rate), loop_len * 0.5))
        return (
            loop_enabled,
            loop_start,
            loop_end,
            loop_len,
            loop_xfade,
            loop_xfade_corr,
            has_tail,
            rel_xfade,
        )

    @property
    def done(self) -> bool:
        return self.pos >= self.total_frames

    def _past_nonloop_bounds(self) -> bool:
        if self.loop_enabled or self.xfade_loop_enabled:
            return False
        if self.release_sample is not None and self.pos < self.rel_start_frame + self.rel_dur_frames:
            return False
        done_a = (self.step >= 0 and self.current_idx >= self.finish_idx) or (
            self.step < 0 and self.current_idx <= self.finish_idx
        )
        if not done_a:
            return False
        if self.xfade_sample is None:
            return True
        idx_b = self.xfade_start_idx + (self.current_idx - self.start_idx) * self._xfade_sr_scale
        return (self.xfade_step >= 0 and idx_b >= self.xfade_finish_idx) or (
            self.xfade_step < 0 and idx_b <= self.xfade_finish_idx
        )

    def mix_into(self, buf_l: Any, buf_r: Any, block_start: int) -> None:
        offset = max(0, self.start_frame - block_start)
        n = min(len(buf_l) - offset, self.total_frames - self.pos)
        if n <= 0:
            return
        self._mix_numpy(buf_l, buf_r, offset, n)

    def fast_forward(self, preroll_start: int, block_frames: int = BLOCK_FRAMES) -> None:
        """Advances sample voice state to `preroll_start` using block-aligned steps."""
        if self.start_frame >= preroll_start or self.done:
            return
        b0 = max(0, (self.start_frame // block_frames) * block_frames)
        if b0 >= preroll_start:
            return
        needs_warmup = self.alpha is not None or self._cutoff_env_frames is not None
        warmup_blocks = 16
        warmup_start = (
            max(b0, preroll_start - warmup_blocks * block_frames)
            if needs_warmup
            else preroll_start
        )
        dummy_l: Optional[np.ndarray] = None
        dummy_r: Optional[np.ndarray] = None
        for blk in range(b0, preroll_start, block_frames):
            offset = max(0, self.start_frame - blk)
            n = min(block_frames - offset, self.total_frames - self.pos)
            if n <= 0:
                break
            if blk < warmup_start:
                if self._step_env_frames is not None:
                    self._compute_step_indices(self.pos, n)
                    self.current_idx = self._phase_idx
                    if self._past_nonloop_bounds():
                        self.pos = self.total_frames
                        break
                else:
                    self.current_idx = self.start_idx + (self.pos + n) * self.step
                self.pos += n
            else:
                if dummy_l is None:
                    dummy_l = np.zeros(block_frames, dtype=np.float64)
                    dummy_r = np.zeros(block_frames, dtype=np.float64)
                else:
                    dummy_l.fill(0.0)
                    dummy_r.fill(0.0)
                self._mix_numpy(dummy_l, dummy_r, offset, n)

    def _compute_step_indices(self, pos0: int, n: int) -> Tuple[Any, Any]:
        assert self._step_env_frames is not None
        steps = _eval_exp_env_list(self._step_env_frames, pos0, n)
        cs = np.cumsum(steps)
        cur_phase = self._phase_idx
        indices = (cur_phase - steps) + cs
        self._phase_idx = cur_phase + float(cs[-1])
        note_off = self.env.note_off
        if pos0 <= note_off < pos0 + n:
            self._phase_at_note_off = float(indices[note_off - pos0])
        return indices, steps

    @staticmethod
    def _interp_array(np_l: Any, np_r: Any, n_frames: int, indices: Any) -> Tuple[Any, Any]:
        m = len(indices)
        if m == 0 or n_frames <= 0:
            return np.zeros(m, dtype=np.float64), np.zeros(m, dtype=np.float64)
        i0 = np.floor(indices).astype(np.int64)
        frac = indices - i0
        mono = np_r is np_l
        if (
            i0[0] >= 0
            and i0[-1] < n_frames - 1
            and i0[-1] >= 0
            and i0[0] < n_frames - 1
            and int(i0.min()) >= 0
            and int(i0.max()) < n_frames - 1
        ):
            i1 = i0 + 1
            omf = 1.0 - frac
            s_l = omf * np_l[i0] + frac * np_l[i1]
            s_r = s_l.copy() if mono else (omf * np_r[i0] + frac * np_r[i1])
            return s_l, s_r
        valid_interp = (i0 >= 0) & (i0 < n_frames - 1)
        edge = i0 == (n_frames - 1)
        s_l = np.zeros(m, dtype=np.float64)
        if np.any(valid_interp):
            v_idx = i0[valid_interp]
            v_frac = frac[valid_interp]
            omf = 1.0 - v_frac
            s_l[valid_interp] = omf * np_l[v_idx] + v_frac * np_l[v_idx + 1]
        if np.any(edge):
            s_l[edge] = np_l[n_frames - 1]
        if mono:
            return s_l, s_l.copy()
        s_r = np.zeros(m, dtype=np.float64)
        if np.any(valid_interp):
            s_r[valid_interp] = omf * np_r[v_idx] + v_frac * np_r[v_idx + 1]
        if np.any(edge):
            s_r[edge] = np_r[n_frames - 1]
        return s_l, s_r

    @staticmethod
    def _interp_precomputed(
        np_l: Any,
        np_r: Any,
        n_frames: int,
        i0: Any,
        i1_opt: Any,
        frac: Any,
        omf: Any,
        monotonic: bool,
    ) -> Tuple[Any, Any, Any]:
        m = len(i0)
        mono = np_r is np_l
        in_bounds = (
            (m > 0 and i0[0] >= 0 and i0[-1] < n_frames - 1 and i0[-1] >= 0 and i0[0] < n_frames - 1)
            if monotonic
            else (m > 0 and int(i0.min()) >= 0 and int(i0.max()) < n_frames - 1)
        )
        if in_bounds:
            i1 = (i0 + 1) if i1_opt is None else i1_opt
            l = omf * np_l[i0] + frac * np_l[i1]
            r = l if mono else (omf * np_r[i0] + frac * np_r[i1])
            return l, r, i1
        valid = (i0 >= 0) & (i0 < n_frames - 1)
        edge = i0 == (n_frames - 1)
        l = np.zeros(m, dtype=np.float64)
        if np.any(valid):
            v_idx = i0[valid]
            v_frac = frac[valid]
            v_omf = omf[valid]
            l[valid] = v_omf * np_l[v_idx] + v_frac * np_l[v_idx + 1]
        if np.any(edge):
            l[edge] = np_l[n_frames - 1]
        if mono:
            return l, l, i1_opt
        r = np.zeros(m, dtype=np.float64)
        if np.any(valid):
            r[valid] = v_omf * np_r[v_idx] + v_frac * np_r[v_idx + 1]
        if np.any(edge):
            r[edge] = np_r[n_frames - 1]
        return l, r, i1_opt

    def _render_layer(
        self,
        np_l: Any,
        np_r: Any,
        n_frames: int,
        start_idx: float,
        step: float,
        raw_indices: Any,
        p_arr: Any,
        steps_arr: Any,
        loop_enabled: bool,
        loop_start: float,
        loop_end: float,
        loop_len: float,
        loop_xfade: float,
        loop_xfade_corr: float,
        has_tail: bool,
        rel_xfade: float,
        phase_at_note_off: Optional[float] = None,
        tail_end_frame: Optional[int] = None,
    ) -> Tuple[Any, Any]:
        n = len(raw_indices)
        if not loop_enabled or (steps_arr is None and n > 0 and raw_indices[0] < loop_start and raw_indices[-1] < loop_start):
            return self._interp_array(np_l, np_r, n_frames, raw_indices)

        note_off = self.env.note_off
        if steps_arr is not None:
            ref_phase = phase_at_note_off if phase_at_note_off is not None else (start_idx + note_off * step)
        else:
            ref_phase = start_idx + note_off * step
        note_off_in_loop = ref_phase >= loop_start

        all_in_loop = steps_arr is None and n > 0 and raw_indices[0] >= loop_start and raw_indices[-1] >= loop_start
        if all_in_loop:
            raw_sub = raw_indices
            p_sub = p_arr
            loop_mask = None
            s_l = None
            s_r = None
        else:
            s_l = np.zeros(n, dtype=np.float64)
            s_r = np.zeros(n, dtype=np.float64)
            pre_mask = raw_indices < loop_start
            loop_mask = ~pre_mask
            if np.any(pre_mask):
                pl, pr = self._interp_array(np_l, np_r, n_frames, raw_indices[pre_mask])
                s_l[pre_mask] = pl
                s_r[pre_mask] = pr
            if not np.any(loop_mask):
                return s_l, s_r
            raw_sub = raw_indices[loop_mask]
            p_sub = p_arr[loop_mask]

        rel = raw_sub - loop_start
        q = np.floor(rel / loop_len)
        loop_pos = loop_start + (rel - q * loop_len)
        ll, lr = self._interp_array(np_l, np_r, n_frames, loop_pos)

        if loop_xfade > 0.0:
            xf_mask = loop_pos >= (loop_end - loop_xfade)
            if np.any(xf_mask):
                xf_pos = loop_pos[xf_mask]
                alpha_xf = (xf_pos - (loop_end - loop_xfade)) / loop_xfade
                wl, wr = self._interp_array(np_l, np_r, n_frames, xf_pos - loop_len)
                theta_xf = alpha_xf * (0.5 * math.pi)
                gain_out = np.cos(theta_xf)
                gain_in = np.sin(theta_xf)
                if loop_xfade_corr > 0.0:
                    norm_xf = 1.0 / np.sqrt(1.0 + loop_xfade_corr * np.sin(alpha_xf * math.pi))
                    gain_out = gain_out * norm_xf
                    gain_in = gain_in * norm_xf
                ll[xf_mask] = gain_out * ll[xf_mask] + gain_in * wl
                lr[xf_mask] = gain_out * lr[xf_mask] + gain_in * wr

        if has_tail and note_off_in_loop:
            rel_mask = p_sub >= note_off
            if np.any(rel_mask):
                if steps_arr is not None:
                    rel_p = np.maximum(0.0, raw_sub[rel_mask] - ref_phase)
                else:
                    rel_p = (p_sub[rel_mask] - note_off) * step
                tail_end = min(n_frames, int(tail_end_frame)) if tail_end_frame is not None else n_frames
                tail_idx = loop_end + rel_p
                tl, tr = self._interp_array(np_l, np_r, n_frames, tail_idx)
                past_end = tail_idx >= (tail_end - 1)
                if np.any(past_end):
                    tl[past_end] = 0.0
                    tr[past_end] = 0.0
                tail_fade_len = float(min(64, max(1, tail_end - 1 - int(loop_end))))
                rem = (tail_end - 1) - tail_idx
                fade_mask = (~past_end) & (rem < tail_fade_len)
                if np.any(fade_mask):
                    t_gain = rem[fade_mask] / tail_fade_len
                    tl[fade_mask] *= t_gain
                    tr[fade_mask] *= t_gain
                if rel_xfade > 0.0:
                    mix_t = np.minimum(1.0, rel_p / rel_xfade)
                else:
                    mix_t = np.ones(len(rel_p), dtype=np.float64)
                om_t = 1.0 - mix_t
                ll[rel_mask] = om_t * ll[rel_mask] + mix_t * tl
                lr[rel_mask] = om_t * lr[rel_mask] + mix_t * tr

        if all_in_loop:
            return ll, lr
        assert s_l is not None and s_r is not None and loop_mask is not None
        s_l[loop_mask] = ll
        s_r[loop_mask] = lr
        return s_l, s_r

    def _mix_numpy(self, buf_l: Any, buf_r: Any, offset: int, n: int) -> None:
        if self.sample.np_data_l is None:
            self.sample.np_data_l = np.array(self.sample.data_l, dtype=np.float64)
            self.sample.np_data_r = np.array(self.sample.data_r, dtype=np.float64)

        np_l = self.sample.np_data_l
        np_r = self.sample.np_data_r
        n_frames = self.sample.n_frames
        step = self.step
        start_idx = self.start_idx
        pos0 = self.pos

        p_arr = pos0 + np.arange(n, dtype=np.float64)
        if self._step_env_frames is not None:
            raw_indices, steps_arr = self._compute_step_indices(pos0, n)
        else:
            raw_indices = start_idx + p_arr * step
            steps_arr = None

        if self.xfade_sample is None:
            s_l, s_r = self._render_layer(
                np_l,
                np_r,
                n_frames,
                start_idx,
                step,
                raw_indices,
                p_arr,
                steps_arr,
                self.loop_enabled,
                self.loop_start,
                self.loop_end,
                self.loop_len,
                self.loop_xfade,
                self.loop_xfade_corr,
                self.has_tail,
                self.rel_xfade,
                phase_at_note_off=self._phase_at_note_off,
                tail_end_frame=int(round(self.finish_idx)),
            )
        else:
            if self.xfade_sample.np_data_l is None:
                self.xfade_sample.np_data_l = np.array(self.xfade_sample.data_l, dtype=np.float64)
                self.xfade_sample.np_data_r = np.array(self.xfade_sample.data_r, dtype=np.float64)
            np_l_b = self.xfade_sample.np_data_l
            np_r_b = self.xfade_sample.np_data_r
            n_frames_b = self.xfade_sample.n_frames
            w_a = self.xfade_gain_a
            w_b = self.xfade_gain_b

            monotonic = steps_arr is None and n > 0
            linear_a = not self.loop_enabled or (
                monotonic and raw_indices[0] < self.loop_start and raw_indices[-1] < self.loop_start
            )
            linear_b = not self.xfade_loop_enabled or (
                monotonic and self._same_phase_b and raw_indices[0] < self.xfade_loop_start and raw_indices[-1] < self.xfade_loop_start
            )
            if self._same_phase_b and linear_a and linear_b:
                i0 = np.floor(raw_indices).astype(np.int64)
                frac = raw_indices - i0
                omf = 1.0 - frac
                past_a = monotonic and ((step >= 0 and i0[0] >= n_frames) or (step < 0 and i0[0] < 0))
                past_b = monotonic and ((step >= 0 and i0[0] >= n_frames_b) or (step < 0 and i0[0] < 0))
                i1_shared = None
                if not past_a:
                    l_a, r_a, i1_shared = self._interp_precomputed(
                        np_l, np_r, n_frames, i0, i1_shared, frac, omf, monotonic
                    )
                if not past_b:
                    l_b, r_b, _ = self._interp_precomputed(
                        np_l_b, np_r_b, n_frames_b, i0, i1_shared, frac, omf, monotonic
                    )
                if not past_a and not past_b:
                    s_l = w_a * l_a + w_b * l_b
                    s_r = s_l if (r_a is l_a and r_b is l_b) else (w_a * r_a + w_b * r_b)
                elif not past_a:
                    s_l = w_a * l_a
                    s_r = s_l if (r_a is l_a) else (w_a * r_a)
                elif not past_b:
                    s_l = w_b * l_b
                    s_r = s_l if (r_b is l_b) else (w_b * r_b)
                else:
                    s_l = np.zeros(n, dtype=np.float64)
                    s_r = s_l
            else:
                s_l_a, s_r_a = self._render_layer(
                    np_l,
                    np_r,
                    n_frames,
                    start_idx,
                    step,
                    raw_indices,
                    p_arr,
                    steps_arr,
                    self.loop_enabled,
                    self.loop_start,
                    self.loop_end,
                    self.loop_len,
                    self.loop_xfade,
                    self.loop_xfade_corr,
                    self.has_tail,
                    self.rel_xfade,
                    phase_at_note_off=self._phase_at_note_off,
                    tail_end_frame=int(round(self.finish_idx)),
                )
                if self._same_phase_b:
                    raw_indices_b = raw_indices
                    steps_arr_b = steps_arr
                    phase_note_off_b = self._phase_at_note_off
                elif steps_arr is not None:
                    raw_indices_b = self.xfade_start_idx + (raw_indices - start_idx) * self._xfade_sr_scale
                    steps_arr_b = steps_arr * self._xfade_sr_scale
                    phase_note_off_b = (
                        None
                        if self._phase_at_note_off is None
                        else self.xfade_start_idx + (self._phase_at_note_off - start_idx) * self._xfade_sr_scale
                    )
                else:
                    raw_indices_b = self.xfade_start_idx + p_arr * self.xfade_step
                    steps_arr_b = None
                    phase_note_off_b = None
                s_l_b, s_r_b = self._render_layer(
                    np_l_b,
                    np_r_b,
                    n_frames_b,
                    self.xfade_start_idx,
                    self.xfade_step,
                    raw_indices_b,
                    p_arr,
                    steps_arr_b,
                    self.xfade_loop_enabled,
                    self.xfade_loop_start,
                    self.xfade_loop_end,
                    self.xfade_loop_len,
                    self.xfade_loop_xfade,
                    self.xfade_loop_xfade_corr,
                    self.xfade_has_tail,
                    self.xfade_rel_xfade,
                    phase_at_note_off=phase_note_off_b,
                    tail_end_frame=int(round(self.xfade_finish_idx)),
                )
                s_l = w_a * s_l_a + w_b * s_l_b
                s_r = w_a * s_r_a + w_b * s_r_b

        if self._cutoff_env_frames is not None:
            fcs = _eval_exp_env_list(self._cutoff_env_frames, pos0, n)
            s_l, s_r, self.lp_l, self.lp_r = _lowpass_time_varying_stereo_np(
                s_l, s_r, fcs, self.sample_rate, self.lp_l, self.lp_r
            )
        elif self.alpha is not None:
            s_l, s_r, self.lp_l, self.lp_r = _lowpass_stereo_np(
                s_l, s_r, self.alpha, self.lp_l, self.lp_r
            )

        env = self.env.render_array(pos0, n)
        if self._amp_env_frames is not None or self._pan_env_frames is not None:
            gl_arr, gr_arr = _eval_voice_gains_list(
                self._amp_env_frames,
                self._pan_env_frames,
                self._base_amp,
                self._base_pan,
                pos0,
                n,
                stereo_balance=self._stereo_balance,
            )
            sl = s_l * env * gl_arr
            sr = s_r * env * gr_arr
        else:
            sl = s_l * env * self.gain_l
            sr = s_r * env * self.gain_r

        if (
            self.release_sample is not None
            and self.rel_dur_frames > 0
            and pos0 + n > self.rel_start_frame
            and pos0 < self.rel_start_frame + self.rel_dur_frames
        ):
            i_lo = max(0, self.rel_start_frame - pos0)
            i_hi = min(n, self.rel_start_frame + self.rel_dur_frames - pos0)
            if i_hi > i_lo:
                if self.release_sample.np_data_l is None:
                    self.release_sample.np_data_l = np.array(self.release_sample.data_l, dtype=np.float64)
                    self.release_sample.np_data_r = np.array(self.release_sample.data_r, dtype=np.float64)
                rel_pos = (pos0 + i_lo - self.rel_start_frame) + np.arange(i_hi - i_lo, dtype=np.float64)
                rel_indices = rel_pos * self.release_step
                rel_l, rel_r = self._interp_array(
                    self.release_sample.np_data_l,
                    self.release_sample.np_data_r,
                    self.release_sample.n_frames,
                    rel_indices,
                )
                min_fade = max(1, int(MIN_FADE_SECONDS * self.sample_rate))
                fade_frames = min(min_fade, max(1, self.rel_dur_frames // 4))
                if fade_frames > 1:
                    if rel_pos[0] < fade_frames:
                        fi_gain = np.minimum(1.0, (rel_pos + 1.0) / float(fade_frames))
                        rel_l = rel_l * fi_gain
                        rel_r = rel_r * fi_gain
                    rem_rel = float(self.rel_dur_frames) - rel_pos
                    if rem_rel[-1] < fade_frames:
                        fo_gain = np.clip(rem_rel / float(fade_frames), 0.0, 1.0)
                        rel_l = rel_l * fo_gain
                        rel_r = rel_r * fo_gain
                if self._pan_env_frames is not None:
                    r_gl, r_gr = _eval_voice_gains_list(
                        None,
                        self._pan_env_frames,
                        self.release_sample_gain * self._inv_anc,
                        self._base_pan,
                        pos0 + i_lo,
                        i_hi - i_lo,
                        stereo_balance=self._rel_stereo_balance,
                    )
                    sl[i_lo:i_hi] += rel_l * r_gl
                    sr[i_lo:i_hi] += rel_r * r_gr
                else:
                    sl[i_lo:i_hi] += rel_l * self.rel_gain_l
                    sr[i_lo:i_hi] += rel_r * self.rel_gain_r

        if np.any(np.isnan(sl)) or np.any(np.isinf(sl)) or np.any(np.isnan(sr)) or np.any(np.isinf(sr)):
            self.overflow = True
            self.last_peak = float("inf")
        else:
            max_l = float(np.max(np.abs(sl))) if len(sl) else 0.0
            max_r = float(np.max(np.abs(sr))) if len(sr) else 0.0
            vpeak = max(max_l, max_r)
            if vpeak > self.last_peak:
                self.last_peak = vpeak
            if vpeak > 100.0:
                self.overflow = True
        buf_l[offset : offset + n] += sl
        buf_r[offset : offset + n] += sr

        self.pos += n
        if self._step_env_frames is not None:
            self.current_idx = self._phase_idx
            if self._past_nonloop_bounds():
                self.pos = self.total_frames
        else:
            self.current_idx = start_idx + self.pos * step


class _BusStatsDict(dict):
    """Dictionary of per-bus telemetry keyed by bus name, also supporting integer index lookup."""

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            return list(self.values())[key]
        return super().__getitem__(key)


class NativeSynthBackend(AudioBackend):
    """Zero-dependency software synthesizer audio backend."""

    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self.events: List[NoteEvent] = []
        self.sample_events: List[SampleEvent] = []
        self._fx_nodes: Dict[str, FXNode] = {}
        self._fx_processors: Dict[str, FXProcessor] = {}
        self._fx_tempo_versions: Dict[str, Tuple[int, int]] = {}
        self._bus_amp_envs: Dict[str, List[Tuple[float, float]]] = {}
        self._bus_parents: Dict[str, Optional[str]] = {}
        self._bus_parent_bus: Dict[str, Optional[str]] = {}
        self._bus_send_parent: Dict[str, Optional[str]] = {}
        self._bus_gains: Dict[str, float] = {}
        self._bus_send_levels: Dict[str, float] = {}
        self._bus_fx_nodes_map: Dict[str, List[str]] = {}
        self._bus_entry_fx_cache: Dict[str, Tuple[Optional[str], Tuple[str, ...]]] = {}
        self._fx_depth_cache: Dict[str, Tuple[int, int]] = {}
        self._fx_ancestors_cache: Dict[str, Set[str]] = {}
        self._event_bus_sends: Set[Tuple[str, str]] = set()
        self._external_send_buses_cache: Dict[str, Tuple[str, ...]] = {}
        self._min_frames = 0  # stems pad to the full track length
        self.clock: Optional[Any] = None
        self._master_gain = 1.0
        self._channels: int = 2
        self._audio_format: str = "pcm16"
        self._seed: int = 0
        self._dither_stream_tag: int = 0
        self._pre_downmix_stereo_corr: float = 1.0
        self._pre_downmix_stereo_corr_low: float = 1.0
        self._pre_downmix_stereo_corr_high: float = 1.0
        self.tail_mode: str = "keep"
        self.target_length_seconds: Optional[float] = None

        # Pre-limiter headroom and section telemetry
        self._raw_peak = 0.0
        self._raw_peak_frame: int = 0
        self.overflow_info: Optional[Dict[str, Any]] = None
        self.sections: Optional[List[Dict[str, Any]]] = None
        self.section_stats: List[Dict[str, Any]] = []
        self._thread_audio_stats: Dict[str, Dict[str, Any]] = {}
        self._bus_gr_stats: Dict[str, Dict[str, Any]] = {}
        self._track_gr_stats: Dict[str, Any] = {"max": 0.0, "sum": 0.0, "count": 0}
        self._bus_dist_stats: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._track_dist_stats: Dict[str, Dict[str, Any]] = {}
        self.distortion_warnings: List[str] = []
        self._shared_nonlinear_fx_by_stem: Dict[str, List[str]] = {}
        self.compute_lufs: bool = True
        self._trace_event_hook: Optional[Callable[[Any], None]] = None

    @staticmethod
    def _finalize_gr_dict(st: Optional[Dict[str, Any]]) -> Dict[str, float]:
        if not st:
            return {"max": 0.0, "mean": 0.0}
        m = float(st.get("max", 0.0) or 0.0)
        cnt = int(st.get("count", 0) or 0)
        s = float(st.get("sum", 0.0) or 0.0)
        mean_val = (s / cnt) if cnt > 0 else 0.0
        return {
            "max": round(m, 2) + 0.0,
            "mean": round(mean_val, 2) + 0.0,
        }

    @staticmethod
    def _finalize_single_dist(st: Optional[Dict[str, Any]]) -> Tuple[float, float]:
        if not st:
            return -120.0, -120.0
        cnt = int(st.get("count", 0) or 0)
        max_r = float(st.get("max_ratio", 0.0) or 0.0)
        sum_r = float(st.get("sum_ratio", 0.0) or 0.0)
        if cnt <= 0 or max_r <= 1e-12:
            return -120.0, -120.0
        max_db = max(-120.0, min(0.0, 10.0 * math.log10(max_r)))
        mean_r = sum_r / cnt
        mean_db = max(-120.0, min(0.0, 10.0 * math.log10(mean_r))) if mean_r > 1e-12 else -120.0
        return round(max_db, 1) + 0.0, round(mean_db, 1) + 0.0

    @classmethod
    def _finalize_dist_dict(cls, sources_map: Optional[Dict[str, Dict[str, Any]]]) -> Dict[str, float]:
        if not sources_map:
            return {"max": -120.0, "mean": -120.0}
        best_max = -120.0
        best_mean = -120.0
        for st in sources_map.values():
            mx, mn = cls._finalize_single_dist(st)
            if mx > best_max:
                best_max = mx
            if mn > best_mean:
                best_mean = mn
        return {"max": best_max, "mean": best_mean}

    @property
    def gain_reduction_db(self) -> Dict[str, float]:
        """Track-wide compressor gain reduction in positive dB (`{'max': float, 'mean': float}`)."""
        return self._finalize_gr_dict(self._track_gr_stats)

    @property
    def distortion_db(self) -> Dict[str, float]:
        """Track-wide nonlinear distortion residual relative to output in dB (`{'max': float, 'mean': float}`)."""
        return self._finalize_dist_dict(self._track_dist_stats)

    def _frame_to_time_and_beat(self, frame: int, peak: float) -> Tuple[Optional[float], Optional[float]]:
        if not math.isfinite(peak) or peak > 0.0:
            sec = max(0.0, int(frame) / float(self.sample_rate))
            peak_sec = round(sec, 3) + 0.0
            clk = getattr(self, "clock", None)
            return peak_sec, _resolve_sec_to_beat(sec, clk)
        return None, None

    @property
    def pre_limiter_peak(self) -> float:
        """Maximum peak amplitude across all channels before the soft-limiter."""
        return self._raw_peak

    @property
    def peak_seconds(self) -> Optional[float]:
        """Time in seconds where pre_limiter_peak occurs (`None` if silent)."""
        return self._frame_to_time_and_beat(self._raw_peak_frame, self._raw_peak)[0]

    @property
    def peak_beat(self) -> Optional[float]:
        """Beat position where pre_limiter_peak occurs (`None` if silent)."""
        return self._frame_to_time_and_beat(self._raw_peak_frame, self._raw_peak)[1]

    def resolve_synth(self, name: str) -> str:
        return canonical_synth(name)

    def fx_params(self, name: str) -> Tuple[str, ...]:
        canon = canonical_fx(name)
        cls = FX_CLASSES[canon]
        return tuple(
            p.name for p in inspect.signature(cls.__init__).parameters.values()
            if p.name not in ("self", "engine_sample_rate", "mode")
            and (p.name != "sample_rate" or canon == "bitcrusher")
            and p.kind is not inspect.Parameter.VAR_KEYWORD
        )

    def sample_params(self) -> Tuple[str, ...]:
        return ()  # the native sampler has no parameters beyond sample()'s named arguments

    def synth_params(self, synth: str) -> Tuple[str, ...]:
        return SYNTH_PARAMS.get(canonical_synth(synth), ())

    def _invalidate_fx_caches(self) -> None:
        self._bus_entry_fx_cache.clear()
        self._fx_depth_cache.clear()
        self._fx_ancestors_cache.clear()
        self._external_send_buses_cache.clear()

    def _bus_is_structural_descendant_of(
        self, child_bus: Optional[str], ancestor_bus: Optional[str]
    ) -> bool:
        """True if `child_bus` is strictly nested inside `ancestor_bus` via `_bus_parent_bus`."""
        if not child_bus or not ancestor_bus:
            return False
        curr = self._bus_parent_bus.get(str(child_bus))
        visited: Set[str] = {str(child_bus)}
        while curr and curr not in visited:
            if curr == ancestor_bus:
                return True
            visited.add(curr)
            curr = self._bus_parent_bus.get(curr)
        return False

    def _can_tap_send_before_parent(
        self, parent_bus: Optional[str], send_bus: str
    ) -> bool:
        """True if `curr_b` can tap `send_bus` before exiting to structural `parent_bus`."""
        if not parent_bus or parent_bus == send_bus:
            return True
        return self._bus_is_structural_descendant_of(send_bus, parent_bus)

    def _direct_send_tap_gain(self, s_bus: str, from_bus: Optional[str]) -> float:
        """Gain adjustment for a direct voice send tap from `from_bus` into `s_bus`."""
        if not from_bus or from_bus == s_bus:
            return 1.0
        if self._bus_is_structural_descendant_of(s_bus, from_bus):
            between_gain = 1.0
            curr = self._bus_parent_bus.get(str(s_bus))
            visited: Set[str] = {str(s_bus)}
            while curr and curr not in visited:
                visited.add(curr)
                if curr not in self._bus_send_levels:
                    between_gain *= self._bus_gains.get(curr, 1.0)
                if curr == from_bus:
                    break
                curr = self._bus_parent_bus.get(curr)
            return (1.0 / between_gain) if between_gain > 0.0 else 0.0
        anc_scale = 1.0
        curr_f = self._bus_parent_bus.get(str(from_bus))
        visited_f: Set[str] = {str(from_bus)}
        while curr_f and curr_f not in visited_f:
            if self._can_tap_send_before_parent(curr_f, s_bus):
                break
            visited_f.add(curr_f)
            if curr_f not in self._bus_send_levels:
                anc_scale *= self._bus_gains.get(curr_f, 1.0)
            curr_f = self._bus_parent_bus.get(curr_f)
        return anc_scale

    def _external_send_buses_for(self, bus_name: str) -> Tuple[str, ...]:
        """Send buses tapped by `bus_name` or its structural descendants that lie outside `bus_name`."""
        cached = self._external_send_buses_cache.get(bus_name)
        if cached is not None:
            return cached
        subtree: Set[str] = {str(bus_name)}
        changed = True
        while changed:
            changed = False
            for ch, pb in self._bus_parent_bus.items():
                if pb in subtree and ch not in subtree:
                    subtree.add(ch)
                    changed = True
        out: List[str] = []
        seen: Set[str] = set()
        for b in sorted(subtree):
            sb = self._bus_send_parent.get(b)
            if sb and sb not in seen and not self._can_tap_send_before_parent(bus_name, sb):
                seen.add(sb)
                out.append(sb)
        for ib, sb in sorted(self._event_bus_sends):
            if ib in subtree and sb not in seen and not self._can_tap_send_before_parent(bus_name, sb):
                seen.add(sb)
                out.append(sb)
        res = tuple(out)
        self._external_send_buses_cache[bus_name] = res
        return res

    def _bus_is_descendant_of(self, child_bus: Optional[str], ancestor_bus: Optional[str]) -> bool:
        if not child_bus or not ancestor_bus:
            return False
        stack: List[str] = [str(child_bus)]
        visited: Set[str] = {str(child_bus)}
        while stack:
            curr = stack.pop()
            for nxt in (self._bus_parent_bus.get(curr), self._bus_send_parent.get(curr)):
                if not nxt:
                    continue
                if nxt == ancestor_bus:
                    return True
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        return False

    @staticmethod
    def _node_bus(node: Optional[FXNode]) -> Optional[str]:
        if node is None:
            return None
        b = getattr(node, "bus", None) or node.params.get("bus") or getattr(node, "enclosing_bus", None)
        return str(b) if b else None

    def _fx_is_in_bus(self, fid: Optional[str], bus_name: Optional[str]) -> bool:
        if not fid or not bus_name:
            return False
        node = self._fx_nodes.get(fid)
        return node is not None and self._node_bus(node) == str(bus_name)

    def _downstream_fx_ids(
        self, node_id: str, active_bus_fx_ids: Optional[Set[str]] = None
    ) -> List[str]:
        node = self._fx_nodes.get(node_id)
        if node is None:
            return []
        out: List[str] = []
        if node.parent_id and node.parent_id in self._fx_nodes:
            out.append(node.parent_id)
        b_name = self._node_bus(node)
        parent_node = (
            self._fx_nodes.get(node.parent_id)
            if (node.parent_id and node.parent_id in self._fx_nodes)
            else None
        )
        parent_bus = self._node_bus(parent_node)
        if b_name and parent_bus != b_name:
            curr_b: Optional[str] = str(b_name)
            visited_b: Set[str] = {curr_b}
            visited_send: Set[str] = set()
            pending_sends: List[str] = list(self._external_send_buses_for(str(b_name)))
            while curr_b:
                p_bus = self._bus_parent_bus.get(curr_b)
                sp_curr = self._bus_send_parent.get(curr_b)
                if sp_curr and sp_curr not in visited_send and sp_curr not in pending_sends:
                    pending_sends.append(sp_curr)
                for s_bus in list(pending_sends):
                    if s_bus in visited_send:
                        pending_sends.remove(s_bus)
                        continue
                    if self._can_tap_send_before_parent(p_bus, s_bus):
                        pending_sends.remove(s_bus)
                        visited_send.add(s_bus)
                        s_entry = self._find_bus_entry_fx(s_bus, active_bus_fx_ids)
                        if s_entry and s_entry in self._fx_nodes and s_entry not in out:
                            out.append(s_entry)
                        else:
                            s_pid = self._bus_parents.get(s_bus)
                            if s_pid and s_pid in self._fx_nodes and s_pid not in out:
                                out.append(s_pid)
                if not p_bus or p_bus in visited_b:
                    break
                visited_b.add(p_bus)
                if p_bus in self._bus_send_levels:
                    p_entry = self._find_bus_entry_fx(p_bus, active_bus_fx_ids)
                    if p_entry and p_entry in self._fx_nodes and p_entry not in out:
                        out.append(p_entry)
                    else:
                        p_pid = self._bus_parents.get(p_bus)
                        if p_pid and p_pid in self._fx_nodes and p_pid not in out:
                            out.append(p_pid)
                    curr_b = p_bus
                    continue
                p_entry = self._find_bus_entry_fx(p_bus, active_bus_fx_ids)
                if p_entry and p_entry in self._fx_nodes:
                    if p_entry not in out:
                        out.append(p_entry)
                    break
                if self._fx_is_in_bus(node.parent_id, p_bus):
                    break
                p_pid = self._bus_parents.get(p_bus)
                if p_pid and p_pid in self._fx_nodes and p_pid not in out:
                    out.append(p_pid)
                curr_b = p_bus
        return out

    @staticmethod
    def _proc_tail_seconds_at(proc: Optional[FXProcessor], time_seconds: float) -> float:
        if proc is None:
            return 0.0
        tail_fn = getattr(proc, "tail_seconds_at", None)
        if callable(tail_fn):
            return float(tail_fn(time_seconds))
        return float(getattr(proc, "tail_seconds", 0.0))

    @staticmethod
    def _proc_clock_tempo_version(proc: Optional[FXProcessor]) -> Tuple[int, int]:
        if proc is None:
            return (0, 0)
        clk = getattr(proc, "_clock", None)
        if clk is None:
            return (0, 0)
        active = _resolve_active_clock(clk)
        return (id(active), int(getattr(active, "_tempo_version", 0)))

    def _ensure_fx_timelines_fresh(self) -> None:
        """Re-propagates FX node end times if any FX clock's tempo history changed (caller holds self._lock)."""
        if not self._fx_nodes:
            return
        dirty = False
        for fid, proc in self._fx_processors.items():
            ver = self._proc_clock_tempo_version(proc)
            if self._fx_tempo_versions.get(fid) != ver:
                dirty = True
                break
        if dirty:
            self._retime_all_fx_timelines_unlocked()

    def register_fx(self, fx_node: FXNode) -> None:
        """Registers an effect block and initializes its processor."""
        with self._lock:
            if getattr(fx_node, "_own_start_time", None) is None:
                fx_node._own_start_time = float(fx_node.start_time)  # type: ignore[attr-defined]
            if fx_node.fx_id not in self._fx_processors:
                proc = create_fx_processor(
                    fx_node.name,
                    self.sample_rate,
                    _start_time=fx_node.start_time,
                    _end_time=fx_node.end_time,
                    _param_env_start_time=getattr(fx_node, "_own_start_time", fx_node.start_time),
                    **fx_node.params,
                )
                self._fx_processors[fx_node.fx_id] = proc
            else:
                proc = self._fx_processors[fx_node.fx_id]
            self._fx_nodes[fx_node.fx_id] = fx_node
            self._invalidate_fx_caches()
            if hasattr(proc, "_sync_from_clock"):
                proc._sync_from_clock()
            self._fx_tempo_versions[fx_node.fx_id] = self._proc_clock_tempo_version(proc)
            if fx_node.end_time <= fx_node.start_time:
                fx_node.end_time = fx_node.start_time + self._proc_tail_seconds_at(proc, fx_node.start_time)
            b_name = getattr(fx_node, "bus", None) or fx_node.params.get("bus")
            if b_name:
                b_list = self._bus_fx_nodes_map.setdefault(str(b_name), [])
                if fx_node.fx_id not in b_list:
                    b_list.append(fx_node.fx_id)
                for e in list(self.events) + list(self.sample_events):
                    eb = getattr(e, "insert_bus", None) or getattr(e, "bus", None)
                    esb = getattr(e, "send_bus", None)
                    if (
                        eb == b_name
                        or esb == b_name
                        or self._bus_is_descendant_of(eb, str(b_name))
                        or self._bus_is_descendant_of(esb, str(b_name))
                    ):
                        self._update_fx_timeline(fx_node.fx_id, e.start_time, e.end_time)

    def _propagate_fx_node_downstream(self, fx_id: str, node: FXNode) -> None:
        for d_fid in self._downstream_fx_ids(fx_id):
            self._update_fx_timeline(d_fid, node.start_time, node.end_time)
        b_name = self._node_bus(node)
        if b_name:
            stack_b = [str(b_name)]
            visited_b: Set[str] = {str(b_name)}
            while stack_b:
                cb = stack_b.pop()
                nxt_candidates: List[Optional[str]] = [
                    self._bus_parent_bus.get(cb),
                    self._bus_send_parent.get(cb),
                ]
                nxt_candidates.extend(self._external_send_buses_for(cb))
                for nxt_b in nxt_candidates:
                    if not nxt_b or nxt_b in visited_b:
                        continue
                    visited_b.add(nxt_b)
                    for p_fid in self._bus_fx_nodes_map.get(nxt_b, ()):
                        self._update_fx_timeline(p_fid, node.start_time, node.end_time)
                    p_pid = self._bus_parents.get(nxt_b)
                    if p_pid:
                        self._update_fx_timeline(p_pid, node.start_time, node.end_time)
                    stack_b.append(nxt_b)

    def end_fx(self, fx_id: str, end_time: float) -> None:
        """Called when an fx context exits; updates node end_time and tail propagation."""
        with self._lock:
            node = self._fx_nodes.get(fx_id)
            if node is not None:
                prev_own = getattr(node, "_own_end_time", None)
                node._own_end_time = (
                    float(end_time) if prev_own is None else max(float(prev_own), float(end_time))
                )
                proc = self._fx_processors.get(fx_id)
                if proc is not None and hasattr(proc, "_sync_from_clock"):
                    proc._sync_from_clock()
                tail = self._proc_tail_seconds_at(proc, end_time)
                cand_end = end_time + tail
                if cand_end > node.end_time:
                    node.end_time = cand_end
                self._propagate_fx_node_downstream(fx_id, node)

    def set_fx(self, name: str, **params: Any) -> None:
        """Configures a global effect for testing or interactive play."""
        node = FXNode(fx_id=f"global_{name}", name=name, params=params)
        self.register_fx(node)

    def register_bus_amp_env(
        self, bus_name: str, env_points: Sequence[Tuple[float, float]]
    ) -> None:
        """Registers a time-varying amplitude envelope [(time_seconds, amp), ...] on a named bus."""
        if not bus_name or not env_points:
            return
        with self._lock:
            sr = float(self.sample_rate)
            raw_pts = [
                (max(0.0, float(t_sec) * sr), max(0.0, float(val)))
                for t_sec, val in env_points
            ]
            existing = self._bus_amp_envs.get(bus_name, [])
            combined = existing + raw_pts
            processed: List[Tuple[float, float]] = []
            for i, (t, v) in enumerate(combined):
                if processed and t == processed[-1][0] and v != processed[-1][1] and t > 0.0:
                    prev_t, prev_v = processed[-1]
                    if v < prev_v:
                        limit_t = processed[-2][0] if len(processed) >= 2 else 0.0
                        ramp_start = max(limit_t, t - min(64.0, t - limit_t))
                        processed[-1] = (ramp_start, prev_v)
                    else:
                        next_t = combined[i + 1][0] if i + 1 < len(combined) else (t + 64.0)
                        t = min(next_t, t + min(64.0, max(0.0, next_t - t)))
                processed.append((t, v))
            self._bus_amp_envs[bus_name] = processed

    def register_bus_parent(
        self,
        bus_name: str,
        parent_id: Optional[str],
        parent_bus: Optional[str] = None,
        send_parent_bus: Optional[str] = None,
        amp: float = 1.0,
        send: Optional[float] = None,
    ) -> None:
        """Records the enclosing FX node ID (`parent_id`), parent bus, send parent bus, and gain/send for `bus_name`."""
        if not bus_name:
            return
        b = str(bus_name)
        with self._lock:
            self._bus_parents[b] = str(parent_id) if parent_id is not None else None
            if parent_bus is not None or b not in self._bus_parent_bus:
                self._bus_parent_bus[b] = str(parent_bus) if parent_bus is not None else None
            if send_parent_bus is not None:
                if not self._bus_is_descendant_of(send_parent_bus, b):
                    self._bus_send_parent[b] = str(send_parent_bus)
            elif b not in self._bus_send_parent:
                self._bus_send_parent[b] = None
            if amp != 1.0 or b not in self._bus_gains:
                self._bus_gains[b] = float(amp)
            if send is not None:
                self._bus_send_levels[b] = float(send)
            self._invalidate_fx_caches()

    def _update_fx_timeline(
        self, fx_id: str, start_time: float, end_time: float, _visited: Optional[Set[str]] = None
    ) -> None:
        """Recursively propagates event duration and FX tails up the effect tree."""
        if _visited is None:
            _visited = set()
        if fx_id in _visited:
            return
        _visited.add(fx_id)
        node = self._fx_nodes.get(fx_id)
        if node is None:
            return
        proc = self._fx_processors.get(fx_id)
        if proc is not None and hasattr(proc, "_sync_from_clock"):
            proc._sync_from_clock()
        tail = self._proc_tail_seconds_at(proc, end_time)
        cand_end = end_time + tail
        if cand_end > node.end_time:
            node.end_time = cand_end
        if start_time < node.start_time:
            node.start_time = start_time
        for d_fid in self._downstream_fx_ids(fx_id):
            self._update_fx_timeline(d_fid, start_time, node.end_time, _visited)

    def _propagate_fx_span(
        self,
        fx_id: Optional[str],
        insert_bus: Optional[str],
        send_bus: Optional[str],
        bus: Optional[str],
        start_time: float,
        end_time: float,
    ) -> None:
        if fx_id:
            self._update_fx_timeline(fx_id, start_time, end_time)
        else:
            for fid in list(self._fx_nodes):
                if fid.startswith("global_"):
                    self._update_fx_timeline(fid, start_time, end_time)
        seed_buses = [b for b in (insert_bus, send_bus, bus) if b]
        visited_b: Set[str] = set()
        stack_b: List[str] = [str(b) for b in seed_buses]
        while stack_b:
            b_str = stack_b.pop()
            if b_str in visited_b:
                continue
            visited_b.add(b_str)
            bus_fids = self._bus_fx_nodes_map.get(b_str)
            if bus_fids is not None:
                for fid in bus_fids:
                    self._update_fx_timeline(fid, start_time, end_time)
            else:
                for node in self._fx_nodes.values():
                    if getattr(node, "bus", None) == b_str or node.params.get("bus") == b_str:
                        self._update_fx_timeline(node.fx_id, start_time, end_time)
            bus_parent_id = self._bus_parents.get(b_str)
            if bus_parent_id:
                self._update_fx_timeline(bus_parent_id, start_time, end_time)
            for nxt_b in (self._bus_parent_bus.get(b_str), self._bus_send_parent.get(b_str)):
                if nxt_b and nxt_b not in visited_b:
                    stack_b.append(nxt_b)

    def _propagate_event_fx_timeline(self, event: Union[NoteEvent, SampleEvent]) -> None:
        ib = getattr(event, "insert_bus", None)
        sb = getattr(event, "send_bus", None)
        if ib and sb:
            pair = (str(ib), str(sb))
            if pair not in self._event_bus_sends:
                self._event_bus_sends.add(pair)
                self._external_send_buses_cache.clear()
        self._propagate_fx_span(
            event.fx_id,
            ib,
            sb,
            getattr(event, "bus", None),
            event.start_time,
            event.end_time,
        )

    def retime_fx(self, fx_node: FXNode) -> None:
        """Rebuilds an FX processor after its parameters or timing bounds are retimed."""
        with self._lock:
            fx_node._own_start_time = float(fx_node.start_time)  # type: ignore[attr-defined]
            proc = create_fx_processor(
                fx_node.name,
                self.sample_rate,
                _start_time=fx_node.start_time,
                _end_time=fx_node.end_time,
                _param_env_start_time=fx_node._own_start_time,
                **fx_node.params,
            )
            self._fx_processors[fx_node.fx_id] = proc
            self._fx_nodes[fx_node.fx_id] = fx_node
            self._invalidate_fx_caches()
            b_name = getattr(fx_node, "bus", None) or fx_node.params.get("bus")
            if b_name:
                b_list = self._bus_fx_nodes_map.setdefault(str(b_name), [])
                if fx_node.fx_id not in b_list:
                    b_list.append(fx_node.fx_id)
            if hasattr(proc, "_sync_from_clock"):
                proc._sync_from_clock()
            self._fx_tempo_versions[fx_node.fx_id] = self._proc_clock_tempo_version(proc)
            if fx_node.end_time <= fx_node.start_time:
                fx_node.end_time = fx_node.start_time + self._proc_tail_seconds_at(proc, fx_node.start_time)

    def retime_event(self, event: Union[NoteEvent, SampleEvent]) -> None:
        """Re-propagates event timing bounds to active FX nodes after a tempo retime."""
        with self._lock:
            self._propagate_event_fx_timeline(event)

    def retime_all_fx_timelines(self) -> None:
        """Resets FX node end times to their own block bounds and re-propagates retimed events and child FX."""
        with self._lock:
            self._retime_all_fx_timelines_unlocked()

    def _retime_all_fx_timelines_unlocked(self) -> None:
        if not self._fx_nodes:
            return
        for fid, node in self._fx_nodes.items():
            own_start = getattr(node, "_own_start_time", None)
            if own_start is not None:
                node.start_time = float(own_start)
            own_end = getattr(node, "_own_end_time", None)
            base_end = (
                max(node.start_time, float(own_end)) if own_end is not None else node.start_time
            )
            proc = self._fx_processors.get(fid)
            if proc is not None and hasattr(proc, "_sync_from_clock"):
                proc._sync_from_clock()
            if proc is not None:
                self._fx_tempo_versions[fid] = self._proc_clock_tempo_version(proc)
            tail = self._proc_tail_seconds_at(proc, base_end)
            node.end_time = base_end + tail
        spans_by_route: Dict[
            Tuple[Optional[str], Optional[str], Optional[str], Optional[str]], List[float]
        ] = {}
        for ev in list(self.events) + list(self.sample_events):
            key = (
                ev.fx_id,
                getattr(ev, "insert_bus", None),
                getattr(ev, "send_bus", None),
                getattr(ev, "bus", None),
            )
            s_t = ev.start_time
            e_t = ev.end_time
            bounds = spans_by_route.get(key)
            if bounds is None:
                spans_by_route[key] = [s_t, e_t]
            else:
                if s_t < bounds[0]:
                    bounds[0] = s_t
                if e_t > bounds[1]:
                    bounds[1] = e_t
        for (fid_k, ib_k, sb_k, b_k), (min_s, max_e) in spans_by_route.items():
            self._propagate_fx_span(fid_k, ib_k, sb_k, b_k, min_s, max_e)
        for fid in self._sort_fx_depth_desc(self._fx_nodes.keys()):
            node = self._fx_nodes.get(fid)
            if node is not None:
                self._propagate_fx_node_downstream(fid, node)

    def schedule_note(self, event: NoteEvent) -> None:
        """Schedules a note event."""
        canonical_synth(event.synth)
        if self._trace_event_hook is not None:
            self._trace_event_hook(event)
        with self._lock:
            self._propagate_event_fx_timeline(event)
            if getattr(event, "seed", None) is None:
                event.seed = len(self.events)
            self.events.append(event)

    def schedule_sample(self, event: SampleEvent) -> None:
        """Schedules a sample event."""
        if self._trace_event_hook is not None:
            self._trace_event_hook(event)
        with self._lock:
            self._propagate_event_fx_timeline(event)
            self.sample_events.append(event)

    def trigger_sample(self, name: str, start_time: float, **params: Any) -> None:
        """Schedules a sample by name or filepath."""
        resolved = resolve_sample_path(name)
        sample_buf = get_sample(resolved)

        amp = float(params.get("amp", 1.0))
        pan = float(params.get("pan", 0.0))
        rate = validate_sample_rate(params.get("rate", 1.0))
        pitch = float(params.get("pitch", 0.0))
        start, _ = resolve_sample_bound_for_buffer(params.get("start", 0.0), sample_buf, "start")
        finish, _ = resolve_sample_bound_for_buffer(params.get("finish", 1.0), sample_buf, "finish")
        attack = float(params.get("attack", 0.0))
        decay = float(params.get("decay", 0.0))
        sustain = params.get("sustain")
        release = params.get("release")
        sustain_level = float(params.get("sustain_level", 1.0))
        cutoff = params.get("cutoff")
        if cutoff is not None:
            _to_hz(cutoff)
            cutoff = cutoff if isinstance(cutoff, str) else float(cutoff)
        fx_id = params.get("fx_id")

        eff_rate = effective_rate(sample_buf, rate, pitch)
        loop = bool(params.get("loop", False))
        loop_start = params.get("loop_start")
        loop_end = params.get("loop_end")
        has_explicit_loop = (loop_start is not None) or (loop_end is not None)
        exp_loop_frames: Optional[Tuple[int, int]] = None
        if has_explicit_loop:
            if not loop:
                raise ValueError("trigger_sample(): loop_start/loop_end require loop=True (got loop=False)")
            if eff_rate <= 0.0:
                raise ValueError(
                    f"trigger_sample(): loop_start/loop_end require forward playback (rate > 0), got rate={eff_rate:g}"
                )
            exp_loop_frames = validate_sample_loop_bounds(
                sample_buf, loop_start, loop_end, start=start, finish=finish
            )
            if loop_start is not None:
                loop_start = float(loop_start)
            if loop_end is not None:
                loop_end = float(loop_end)
        win_sec = window_seconds(sample_buf, start, finish, eff_rate)
        sus_f = float(sustain) if sustain is not None else None
        rel_f = float(release) if release is not None else None
        raw_env = attack + decay + (sus_f or 0.0) + (rel_f or 0.0)
        needs_loop = loop and eff_rate > 0 and start <= finish and (
            has_explicit_loop
            or sus_f is not None
            or ((rel_f is not None or attack + decay > 0.0) and raw_env > win_sec)
        )
        if needs_loop:
            if has_explicit_loop and exp_loop_frames is not None:
                f_frame = int(round(finish * sample_buf.n_frames))
                sr_buf = max(1, sample_buf.sample_rate)
                min_tail = max(32, int(0.02 * sr_buf))
                loop_info: Optional[Tuple[int, int, int, bool]] = (
                    exp_loop_frames[0],
                    exp_loop_frames[1],
                    min(int(round(DEFAULT_LOOP_CROSSFADE_SEC * sr_buf)), max(0, (exp_loop_frames[1] - exp_loop_frames[0]) // 2)),
                    (f_frame - exp_loop_frames[1]) >= min_tail,
                )
            else:
                loop_info = sample_buf.get_loop_info()
        else:
            loop_info = None
        if needs_loop and loop_info is not None:
            if sus_f is not None and rel_f is None:
                _, le, _, has_tail = loop_info
                if has_tail and sample_buf.sample_rate > 0:
                    t_end_frame = min(sample_buf.n_frames, finish * sample_buf.n_frames)
                    rel_f = max(0.02, ((t_end_frame - le) / float(sample_buf.sample_rate)) / abs(eff_rate))
                else:
                    rel_f = 0.05
            env_sec = attack + decay + (sus_f or 0.0) + (rel_f or 0.0)
            if sus_f is not None or ((rel_f is not None or attack + decay > 0.0) and env_sec > win_sec):
                duration = env_sec
            else:
                duration = event_duration(win_sec, attack, decay, sus_f, rel_f)
        else:
            loop = False
            duration = event_duration(win_sec, attack, decay, sus_f, rel_f)

        loop_crossfade = params.get("loop_crossfade")
        if loop_crossfade is not None:
            loop_crossfade = float(loop_crossfade)

        rel_sample_path = params.get("release_sample_path")
        rel_sample_gain = float(params.get("release_sample_gain", 0.0) or 0.0)
        rel_sample_rate_param = params.get("release_sample_rate")
        rel_sample_rate = float(rel_sample_rate_param) if rel_sample_rate_param is not None else None
        if rel_sample_path and rel_sample_gain > 1e-9 and (sus_f is not None or rel_f is not None):
            rel_buf = get_sample(rel_sample_path)
            r_rate = rel_sample_rate if rel_sample_rate is not None else eff_rate
            rel_dur_sec = rel_buf.duration / max(1e-9, abs(r_rate))
            duration = max(duration, attack + decay + (sus_f or 0.0) + rel_dur_sec)

        event = SampleEvent(
            sample_path=resolved,
            start_time=start_time,
            amp=amp,
            pan=pan,
            rate=eff_rate,
            start=start,
            finish=finish,
            attack=attack,
            decay=decay,
            sustain=sus_f,
            release=rel_f,
            sustain_level=sustain_level,
            cutoff=cutoff,
            duration=duration,
            fx_id=fx_id,
            source=params.get("source"),
            bus=params.get("bus"),
            send=params.get("send"),
            loop=loop,
            loop_start=loop_start,
            loop_end=loop_end,
            loop_crossfade=loop_crossfade,
            xfade_sample_path=params.get("xfade_sample_path"),
            xfade_gain_primary=params.get("xfade_gain_primary", 1.0),
            xfade_gain_secondary=params.get("xfade_gain_secondary", 0.0),
            release_sample_path=rel_sample_path,
            release_sample_gain=rel_sample_gain,
            release_sample_rate=rel_sample_rate,
        )
        self.schedule_sample(event)

    def reset(self) -> None:
        """Clears all scheduled events."""
        with self._lock:
            self.events.clear()
            self.sample_events.clear()
            self._fx_nodes.clear()
            self._fx_processors.clear()
            self._fx_tempo_versions.clear()
            self._bus_amp_envs.clear()
            self._bus_parents.clear()
            self._bus_parent_bus.clear()
            self._bus_send_parent.clear()
            self._bus_gains.clear()
            self._bus_send_levels.clear()
            self._bus_fx_nodes_map.clear()
            self._event_bus_sends.clear()
            self._invalidate_fx_caches()
            self.overflow_info = None
            self._raw_peak = 0.0
            self._raw_peak_frame = 0
            self.section_stats = []
            self._thread_audio_stats.clear()
            self._bus_gr_stats.clear()
            self._track_gr_stats = {"max": 0.0, "sum": 0.0, "count": 0}
            self._bus_dist_stats.clear()
            self._track_dist_stats.clear()
            self.distortion_warnings = []
            self._shared_nonlinear_fx_by_stem.clear()
            self._channels = 2
            self._audio_format = "pcm16"
            self._seed = 0
            self._dither_stream_tag = 0
            self._pre_downmix_stereo_corr = 1.0
            self._pre_downmix_stereo_corr_low = 1.0
            self._pre_downmix_stereo_corr_high = 1.0
            self.tail_mode = "keep"
            self.target_length_seconds = None
            self.compute_lufs = True
            self._trace_event_hook = None

    def close(self) -> None:
        """Cleanup resources."""
        self.reset()

    @property
    def total_frames(self) -> int:
        """Length of the rendered audio in frames, including or trimming the tail."""
        with self._lock:
            self._ensure_fx_timelines_fresh()
            all_events: List[Union[NoteEvent, SampleEvent]] = list(self.events) + list(
                self.sample_events
            )
            clock = getattr(self, "clock", None)
            clock_sec = getattr(clock, "timeline_seconds", getattr(clock, "logical_seconds", 0.0)) if clock is not None else 0.0
            sec_end = max(
                (float(s.get("_end_seconds", s.get("end_seconds", 0.0)) or 0.0) for s in (self.sections or [])),
                default=0.0,
            )
            clock_end = max(float(clock_sec) if clock_sec is not None else 0.0, sec_end)
            target_sec = self.target_length_seconds

            if (
                not all_events
                and not self._fx_nodes
                and clock_end <= 0.0
                and (target_sec is None or target_sec <= 0.0)
            ):
                return self._min_frames
            event_end = max((e.end_time for e in all_events), default=0.0)
            fx_end = max((node.end_time for node in self._fx_nodes.values()), default=0.0)
            tail_mode = getattr(self, "tail_mode", "keep") or "keep"

            if tail_mode in ("cut", "fade"):
                cut_sec = float(target_sec) if target_sec is not None else clock_end
                if cut_sec <= 0.0:
                    cut_sec = event_end
                if cut_sec <= 0.0:
                    return 0
                frames = int(round(cut_sec * self.sample_rate))
                return max(frames, self._min_frames)

            if target_sec is not None:
                tl_frames = int(round(float(target_sec) * self.sample_rate))
                ef_end = max(event_end, fx_end)
                ef_frames = (
                    int(math.ceil(ef_end * self.sample_rate)) + int(TAIL_SECONDS * self.sample_rate)
                    if ef_end > 0.0
                    else 0
                )
                return max(tl_frames, ef_frames, self._min_frames)

            end = max(event_end, fx_end, clock_end)
            if end <= 0.0:
                return 0
            frames = int(math.ceil(end * self.sample_rate)) + int(TAIL_SECONDS * self.sample_rate)
            return max(frames, self._min_frames)

    @property
    def duration_seconds(self) -> float:
        """Total duration of the rendered audio in seconds."""
        return self.total_frames / self.sample_rate

    def _get_fx_depth(self, node_id: str, _visiting: Optional[Set[str]] = None) -> Tuple[int, int]:
        cached = self._fx_depth_cache.get(node_id)
        if cached is not None:
            return cached
        is_non_global = 0 if str(node_id).startswith("global_") else 1
        if node_id not in self._fx_nodes:
            return (is_non_global, 0)
        if _visiting is None:
            _visiting = set()
        if node_id in _visiting:
            return (is_non_global, 0)
        _visiting.add(node_id)
        down_ids = self._downstream_fx_ids(node_id)
        if not down_ids:
            depth = 0
        else:
            depth = 1 + max(
                (self._get_fx_depth(d_id, _visiting)[1] for d_id in down_ids if d_id not in _visiting),
                default=0,
            )
        _visiting.discard(node_id)
        res = (is_non_global, depth)
        self._fx_depth_cache[node_id] = res
        return res

    def _sort_fx_depth_desc(self, fx_ids: Any) -> List[str]:
        return sorted(fx_ids, key=self._get_fx_depth, reverse=True)

    def _fx_is_descendant_of(self, child_fid: Optional[str], ancestor_fid: Optional[str]) -> bool:
        if not child_fid or not ancestor_fid:
            return False
        ancs = self._fx_ancestors_cache.get(child_fid)
        if ancs is None:
            ancs = set()
            curr: Optional[str] = child_fid
            while curr and curr in self._fx_nodes and curr not in ancs:
                ancs.add(curr)
                curr = self._fx_nodes[curr].parent_id
            self._fx_ancestors_cache[child_fid] = ancs
        return ancestor_fid in ancs

    def _find_bus_entry_fx(self, bus_name: Optional[str], active_fx_ids: Optional[Set[str]] = None) -> Optional[str]:
        if not bus_name:
            return None
        cached = self._bus_entry_fx_cache.get(bus_name)
        if cached is None:
            bus_nodes = [
                node for node in self._fx_nodes.values()
                if getattr(node, "bus", None) == bus_name or node.params.get("bus") == bus_name
            ]
            if not bus_nodes:
                cached = (None, ())
            else:
                bus_node_ids = {n.fx_id for n in bus_nodes}
                parent_ids = {n.parent_id for n in bus_nodes if n.parent_id in bus_node_ids}
                entry_fid: Optional[str] = bus_nodes[0].fx_id
                for n in bus_nodes:
                    if n.fx_id not in parent_ids:
                        entry_fid = n.fx_id
                        break
                cached = (entry_fid, tuple(n.fx_id for n in bus_nodes))
            self._bus_entry_fx_cache[bus_name] = cached

        entry_fid, all_bus_fids = cached
        if entry_fid is None:
            return None
        if active_fx_ids is None or entry_fid in active_fx_ids:
            return entry_fid
        active_bus_fids = [fid for fid in all_bus_fids if fid in active_fx_ids]
        if not active_bus_fids:
            return None
        if len(active_bus_fids) == 1:
            return active_bus_fids[0]
        active_set = set(active_bus_fids)
        parent_ids_active = {
            self._fx_nodes[fid].parent_id
            for fid in active_bus_fids
            if fid in self._fx_nodes and self._fx_nodes[fid].parent_id in active_set
        }
        for fid in active_bus_fids:
            if fid not in parent_ids_active:
                return fid
        return active_bus_fids[0]

    def render_blocks(
        self,
        block_frames: int = BLOCK_FRAMES,
        on_progress: Optional[Callable[[float, float, float], None]] = None,
        from_seconds: float = 0.0,
        to_seconds: Optional[float] = None,
        stem_sources: Optional[List[str]] = None,
        on_stem_block: Optional[Callable[[str, bytes], None]] = None,
        bus_stems: bool = False,
        collect_stem_stats: bool = True,
    ) -> Iterator[bytes]:
        """Yields interleaved 16-bit little-endian stereo PCM in blocks of block_frames.

        When `stem_sources` or `on_stem_block` is provided, renders master and stems in a single
        pass using twin FX processors so stems sum to the mix below the limiter knee.
        """
        total = self.total_frames
        self._raw_peak = 0.0
        self._raw_peak_frame = 0
        self.overflow_info = None
        self.section_stats = []
        self._thread_audio_stats.clear()
        self._bus_gr_stats.clear()
        self._track_gr_stats = {"max": 0.0, "sum": 0.0, "count": 0}
        self._bus_dist_stats.clear()
        self._track_dist_stats.clear()
        self.distortion_warnings = []
        self._shared_nonlinear_fx_by_stem.clear()
        self._pre_downmix_stereo_corr = 1.0
        self._pre_downmix_stereo_corr_low = 1.0
        self._pre_downmix_stereo_corr_high = 1.0
        gain = self._master_gain
        out_channels = self._channels
        audio_fmt = self._audio_format
        dither_seed = self._seed
        master_stream_tag = self._dither_stream_tag
        if total == 0:
            if self.sections:
                stats = []
                for s in self.sections:
                    st_sec = s.get("_start_seconds", s.get("start_seconds", 0.0))
                    end_sec = s.get("_end_seconds", s.get("end_seconds", 0.0))
                    meta = {k: v for k, v in s.items() if not k.startswith("_")}
                    meta["peak_db"] = -120.0
                    meta["true_peak_db"] = -120.0
                    meta["rms_db"] = -120.0
                    meta["lufs"] = None
                    if out_channels == 1:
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
                    meta.update(
                        compute_section_event_stats(
                            st_sec, end_sec, self.events, self.sample_events, clock=self.clock
                        )
                    )
                    stats.append(meta)
                self.section_stats = stats
            if on_progress:
                on_progress(100.0, 0.0, 0.0)
            return

        sr = self.sample_rate
        total_seconds = total / sr
        from_frame = max(0, int(round(from_seconds * sr))) if from_seconds > 0 else 0
        to_frame = min(total, int(round(to_seconds * sr))) if to_seconds is not None else total
        if to_frame <= from_frame:
            if on_progress:
                on_progress(100.0, 0.0, 0.0)
            return

        rendered_total_sec = (to_frame - from_frame) / sr
        tail_mode = getattr(self, "tail_mode", "keep") or "keep"
        if tail_mode == "cut":
            tail_fade_frames = min(max(1, int(MIN_FADE_SECONDS * sr)), total)
        elif tail_mode == "fade":
            tail_fade_frames = min(
                max(1, int(round(min(1.5, total_seconds * 0.25) * sr))),
                total,
            )
        else:
            tail_fade_frames = 0
        tail_fade_start = total - tail_fade_frames

        def _apply_tail_fade(buf_l: Any, buf_r: Any, b_start: int, n_frames: int) -> None:
            if tail_fade_frames <= 0 or b_start + n_frames <= tail_fade_start:
                return
            i_start = max(0, tail_fade_start - b_start)
            if i_start >= n_frames:
                return
            inv_fade = 1.0 / float(tail_fade_frames)
            last_f = float(total - 1)
            f_idx = np.arange(b_start + i_start, b_start + n_frames, dtype=np.float64)
            w = np.maximum(0.0, (last_f - f_idx) * inv_fade)
            buf_l[i_start:n_frames] *= w
            buf_r[i_start:n_frames] *= w

        lufs_step = int(0.1 * sr)
        lufs_block = int(0.4 * sr)
        use_sec_lufs = bool(getattr(self, "compute_lufs", True)) and (lufs_block == 4 * lufs_step) and lufs_step > 0
        track_sections = []
        if self.sections:
            for s in self.sections:
                st_sec = s.get("_start_seconds", s.get("start_seconds", 0.0))
                end_sec = s.get("_end_seconds", s.get("end_seconds", total_seconds))
                meta = {k: v for k, v in s.items() if not k.startswith("_")}
                sf = int(round(st_sec * sr))
                ef = int(round(end_sec * sr))
                overlaps_excerpt = (ef > from_frame) and (sf < to_frame)
                track_sections.append({
                    "meta": meta,
                    "st_sec": st_sec,
                    "end_sec": end_sec,
                    "start_frame": sf,
                    "end_frame": ef,
                    "peak": 0.0,
                    "post_peak": 0.0,
                    "peak_frame": 0,
                    "sum_sq": 0.0,
                    "count": 0,
                    "gr_max": 0.0,
                    "gr_sum": 0.0,
                    "gr_count": 0,
                    "dist_sources": {},
                    "acc": _AudioTelemetryAccumulator(sr, channels=out_channels, lufs=use_sec_lufs, compute_diff=False) if overlaps_excerpt else None,
                    "pre_corr_acc": _StereoCorrelationAccumulator(sr) if (overlaps_excerpt and out_channels == 1) else None,
                })

        pre_corr_acc = _StereoCorrelationAccumulator(sr) if out_channels == 1 else None

        def _update_dist_bucket(
            sources: Dict[str, Dict[str, Any]],
            src_id: str,
            max_ratio: float,
            sum_ratio: float,
            in_pk: float,
            cnt: int,
        ) -> None:
            if cnt <= 0:
                return
            st = sources.get(src_id)
            if st is None:
                sources[src_id] = {
                    "max_ratio": max_ratio,
                    "sum_ratio": sum_ratio,
                    "count": cnt,
                    "max_in_peak": in_pk,
                }
            else:
                if max_ratio > st["max_ratio"]:
                    st["max_ratio"] = max_ratio
                st["sum_ratio"] += sum_ratio
                st["count"] += cnt
                if in_pk > st["max_in_peak"]:
                    st["max_in_peak"] = in_pk

        def _first_peak_offset(arr_l: Any, arr_r: Any, has_nan_flag: bool, has_inf_flag: bool) -> int:
            if has_nan_flag:
                return int(np.argmax(np.isnan(arr_l) | np.isnan(arr_r)))
            if has_inf_flag:
                return int(np.argmax(np.isinf(arr_l) | np.isinf(arr_r)))
            return int(np.argmax(np.maximum(np.abs(arr_l), np.abs(arr_r))))

        def _track_telemetry(cur_l, cur_r, n_frames: int, b_start: int, voices_in_block: List[Any]):
            if n_frames <= 0:
                return
            sub_l = cur_l[:n_frames]
            sub_r = cur_r[:n_frames]
            ml = float(np.max(np.abs(sub_l)))
            mr = float(np.max(np.abs(sub_r)))
            if not (math.isfinite(ml) and math.isfinite(mr)):
                has_nan = bool(np.isnan(sub_l).any() or np.isnan(sub_r).any())
                has_inf = not has_nan
                blk_peak = float("nan") if has_nan else float("inf")
                if pre_corr_acc is not None:
                    pre_corr_acc.peak = blk_peak
                    pre_corr_acc.n_frames += n_frames
            else:
                has_nan = False
                has_inf = False
                blk_peak = ml if ml >= mr else mr
                if pre_corr_acc is not None:
                    if blk_peak == 0.0:
                        pre_corr_acc.feed_zeros(n_frames)
                    elif blk_peak > 100.0:
                        if math.isfinite(pre_corr_acc.peak) and blk_peak > pre_corr_acc.peak:
                            pre_corr_acc.peak = blk_peak
                        pre_corr_acc.n_frames += n_frames

            if not math.isfinite(blk_peak):
                if math.isfinite(self._raw_peak) or (math.isnan(blk_peak) and not math.isnan(self._raw_peak)):
                    self._raw_peak = blk_peak
                    self._raw_peak_frame = b_start + _first_peak_offset(sub_l, sub_r, has_nan, has_inf)
            elif math.isfinite(self._raw_peak) and blk_peak > self._raw_peak:
                self._raw_peak = blk_peak
                self._raw_peak_frame = b_start + _first_peak_offset(sub_l, sub_r, False, False)

            if math.isfinite(blk_peak) and 0.0 < blk_peak <= 100.0:
                if blk_peak > LIMITER_KNEE:
                    room = 1.0 - LIMITER_KNEE
                    al = np.abs(sub_l)
                    ar = np.abs(sub_r)
                    lim_blk_l = np.copysign(
                        np.where(al <= LIMITER_KNEE, al, LIMITER_KNEE + room * np.tanh((al - LIMITER_KNEE) / room)),
                        sub_l,
                    )
                    lim_blk_r = np.copysign(
                        np.where(ar <= LIMITER_KNEE, ar, LIMITER_KNEE + room * np.tanh((ar - LIMITER_KNEE) / room)),
                        sub_r,
                    )
                    if blk_peak > 1e-6:
                        lim_max_r, lim_sum_r, lim_pk, lim_cnt = compute_block_distortion_stats(
                            sub_l, sub_r, lim_blk_l, lim_blk_r, 0, n_frames
                        )
                        _update_dist_bucket(self._track_dist_stats, "__limiter__", lim_max_r, lim_sum_r, lim_pk, lim_cnt)
                    if pre_corr_acc is not None:
                        pre_corr_acc.feed_stereo(lim_blk_l, lim_blk_r)
                else:
                    if blk_peak > 1e-6:
                        _update_dist_bucket(self._track_dist_stats, "__limiter__", 0.0, 0.0, blk_peak, n_frames)
                    if pre_corr_acc is not None:
                        pre_corr_acc.feed_stereo(sub_l, sub_r)

            if not math.isfinite(blk_peak) or blk_peak > 100.0:
                if self.overflow_info is None:
                    overflow_voice = next((v for v in voices_in_block if getattr(v, "overflow", False)), None)
                    if overflow_voice is None and voices_in_block:
                        overflow_voice = max(voices_in_block, key=lambda v: getattr(v, "last_peak", 0.0))
                    if overflow_voice is not None:
                        self.overflow_info = {
                            "thread": overflow_voice.source or "main",
                            "synth": overflow_voice.synth,
                            "peak": blk_peak,
                        }
                    else:
                        self.overflow_info = {
                            "thread": "main",
                            "synth": "unknown",
                            "peak": blk_peak,
                        }

            if track_sections:
                b_end = b_start + n_frames
                for ts in track_sections:
                    sf, ef = ts["start_frame"], ts["end_frame"]
                    if b_end > sf and b_start < ef:
                        overlap_start = max(b_start, sf) - b_start
                        overlap_end = min(b_end, ef) - b_start
                        if overlap_end > overlap_start:
                            sl_l = cur_l[overlap_start:overlap_end]
                            sl_r = cur_r[overlap_start:overlap_end]
                            sml = float(np.max(np.abs(sl_l)))
                            smr = float(np.max(np.abs(sl_r)))
                            if not (math.isfinite(sml) and math.isfinite(smr)):
                                has_nan_s = bool(np.isnan(sl_l).any() or np.isnan(sl_r).any())
                                has_inf_s = not has_nan_s
                                s_peak = float("nan") if has_nan_s else float("inf")
                            else:
                                has_nan_s = False
                                has_inf_s = False
                                s_peak = sml if sml >= smr else smr
                            if not math.isfinite(s_peak):
                                if math.isfinite(ts["peak"]) or (math.isnan(s_peak) and not math.isnan(ts["peak"])):
                                    ts["peak"] = s_peak
                                    ts["peak_frame"] = b_start + overlap_start + _first_peak_offset(sl_l, sl_r, has_nan_s, has_inf_s)
                                ts["post_peak"] = float("nan") if (has_nan_s or math.isnan(ts["post_peak"])) else float("inf")
                                ts["sum_sq"] = float("nan") if (has_nan_s or math.isnan(ts["sum_sq"])) else float("inf")
                                ts["count"] += out_channels * (overlap_end - overlap_start)
                            else:
                                if math.isfinite(ts["peak"]) and s_peak > ts["peak"]:
                                    ts["peak"] = s_peak
                                    ts["peak_frame"] = b_start + overlap_start + _first_peak_offset(sl_l, sl_r, False, False)
                                if s_peak > LIMITER_KNEE:
                                    room = 1.0 - LIMITER_KNEE
                                    al = np.abs(sl_l)
                                    ar = np.abs(sl_r)
                                    lim_l = np.copysign(
                                        np.where(al <= LIMITER_KNEE, al, LIMITER_KNEE + room * np.tanh((al - LIMITER_KNEE) / room)),
                                        sl_l,
                                    )
                                    lim_r = np.copysign(
                                        np.where(ar <= LIMITER_KNEE, ar, LIMITER_KNEE + room * np.tanh((ar - LIMITER_KNEE) / room)),
                                        sl_r,
                                    )
                                    s_lim_max_r, s_lim_sum_r, s_lim_pk, s_lim_cnt = compute_block_distortion_stats(
                                        sl_l, sl_r, lim_l, lim_r, 0, overlap_end - overlap_start
                                    )
                                else:
                                    lim_l = sl_l
                                    lim_r = sl_r
                                    s_lim_max_r, s_lim_sum_r, s_lim_pk, s_lim_cnt = (
                                        (0.0, 0.0, s_peak, overlap_end - overlap_start)
                                        if s_peak > 1e-6
                                        else (0.0, 0.0, 0.0, 0)
                                    )
                                _update_dist_bucket(
                                    ts["dist_sources"], "__limiter__", s_lim_max_r, s_lim_sum_r, s_lim_pk, s_lim_cnt
                                )
                                if out_channels == 1:
                                    if ts.get("pre_corr_acc") is not None:
                                        ts["pre_corr_acc"].feed_stereo(lim_l, lim_r)
                                    lim_m = lim_l if (lim_l is lim_r or np.array_equal(lim_l, lim_r)) else 0.5 * (lim_l + lim_r)
                                    m_pk = float(np.max(np.abs(lim_m)))
                                    if math.isfinite(ts["post_peak"]) and m_pk > ts["post_peak"]:
                                        ts["post_peak"] = m_pk
                                    ts["count"] += overlap_end - overlap_start
                                    if ts["acc"] is not None:
                                        ts["acc"].feed_mono(lim_m)
                                        if math.isfinite(ts["sum_sq"]):
                                            ts["sum_sq"] = ts["acc"].sum_sq
                                    elif math.isfinite(ts["sum_sq"]):
                                        ts["sum_sq"] += float(np.sum(lim_m * lim_m))
                                else:
                                    ts["count"] += 2 * (overlap_end - overlap_start)
                                    if ts["acc"] is not None:
                                        ts["acc"].feed_stereo(lim_l, lim_r)
                                        if math.isfinite(ts["sum_sq"]):
                                            ts["sum_sq"] = ts["acc"].sum_sq
                                    elif math.isfinite(ts["sum_sq"]):
                                        ts["sum_sq"] += float(np.sum(lim_l * lim_l) + np.sum(lim_r * lim_r))

        def _update_thread_stats(stem_name: str, buf_l: Any, buf_r: Any, n_frames: int):
            if n_frames <= 0:
                return
            if stem_name not in self._thread_audio_stats:
                self._thread_audio_stats[stem_name] = {
                    "peak": 0.0,
                    "sum_sq": 0.0,
                    "diff_sq": 0.0,
                    "prev_l": 0.0,
                    "prev_r": 0.0,
                    "count": 0,
                    "acc": _AudioTelemetryAccumulator(sr, channels=out_channels, lufs=use_sec_lufs, compute_diff=False),
                    "pre_corr_acc": _StereoCorrelationAccumulator(sr) if out_channels == 1 else None,
                }
            st = self._thread_audio_stats[stem_name]
            sub_l = buf_l[:n_frames]
            sub_r = buf_r[:n_frames]
            ml = float(np.max(np.abs(sub_l)))
            mr = float(np.max(np.abs(sub_r)))
            if not (math.isfinite(ml) and math.isfinite(mr)):
                has_nan = bool(np.isnan(sub_l).any() or np.isnan(sub_r).any())
                bp = float("nan") if has_nan else float("inf")
                dsq = float("nan")
                ssq = float(np.sum(sub_l * sub_l) + np.sum(sub_r * sub_r))
                if st.get("pre_corr_acc") is not None:
                    st["pre_corr_acc"].peak = bp
                    st["pre_corr_acc"].n_frames += n_frames
            else:
                bp = ml if ml >= mr else mr
                if bp == 0.0:
                    _update_thread_stats_zero(stem_name, n_frames)
                    return
                if bp > 100.0:
                    if math.isfinite(st["peak"]) and bp > st["peak"]:
                        st["peak"] = bp
                    st["sum_sq"] = float("inf")
                    st["diff_sq"] = float("inf")
                    st["count"] += out_channels * n_frames
                    if st.get("pre_corr_acc") is not None:
                        if math.isfinite(st["pre_corr_acc"].peak) and bp > st["pre_corr_acc"].peak:
                            st["pre_corr_acc"].peak = bp
                        st["pre_corr_acc"].n_frames += n_frames
                    return
                if bp > LIMITER_KNEE:
                    sub_l = _soft_limit_array(sub_l, n_frames)
                    sub_r = _soft_limit_array(sub_r, n_frames)
                    room = 1.0 - LIMITER_KNEE
                    bp = LIMITER_KNEE + room * math.tanh((bp - LIMITER_KNEE) / room)
                if out_channels == 1:
                    if st.get("pre_corr_acc") is not None:
                        st["pre_corr_acc"].feed_stereo(sub_l, sub_r)
                    sub_m = (
                        sub_l
                        if (sub_l is sub_r or (ml == mr and np.array_equal(sub_l, sub_r)))
                        else 0.5 * (sub_l + sub_r)
                    )
                    bp = float(np.max(np.abs(sub_m)))
                    if bp == 0.0:
                        pl = st["prev_l"]
                        if pl != 0.0:
                            st["diff_sq"] += pl * pl
                            st["prev_l"] = 0.0
                        st["acc"].feed_zeros(n_frames)
                        st["count"] += n_frames
                        return
                    d0_m = float(sub_m[0]) - st["prev_l"]
                    dm = np.diff(sub_m)
                    dsq = d0_m * d0_m + float(np.dot(dm, dm))
                    st["prev_l"] = float(sub_m[-1])
                    prev_acc_sq = st["acc"].sum_sq
                    st["acc"].feed_mono(sub_m)
                    ssq = st["acc"].sum_sq - prev_acc_sq
                else:
                    d0_l = float(sub_l[0]) - st["prev_l"]
                    d0_r = float(sub_r[0]) - st["prev_r"]
                    dl = np.diff(sub_l)
                    dr = np.diff(sub_r)
                    dsq = (
                        d0_l * d0_l
                        + float(np.dot(dl, dl))
                        + d0_r * d0_r
                        + float(np.dot(dr, dr))
                    )
                    st["prev_l"] = float(sub_l[-1])
                    st["prev_r"] = float(sub_r[-1])
                    prev_acc_sq = st["acc"].sum_sq
                    st["acc"].feed_stereo(sub_l, sub_r)
                    ssq = st["acc"].sum_sq - prev_acc_sq

            if not math.isfinite(bp):
                st["peak"] = bp
            elif math.isfinite(st["peak"]) and bp > st["peak"]:
                st["peak"] = bp
            st["sum_sq"] += ssq
            st["diff_sq"] += dsq
            st["count"] += out_channels * n_frames

        def _update_thread_stats_zero(stem_name: str, n_frames: int):
            if n_frames <= 0:
                return
            if stem_name not in self._thread_audio_stats:
                self._thread_audio_stats[stem_name] = {
                    "peak": 0.0,
                    "sum_sq": 0.0,
                    "diff_sq": 0.0,
                    "prev_l": 0.0,
                    "prev_r": 0.0,
                    "count": 0,
                    "acc": _AudioTelemetryAccumulator(sr, channels=out_channels, lufs=use_sec_lufs, compute_diff=False),
                    "pre_corr_acc": _StereoCorrelationAccumulator(sr) if out_channels == 1 else None,
                }
            st = self._thread_audio_stats[stem_name]
            pl = st["prev_l"]
            pr = st["prev_r"]
            if pl != 0.0 or pr != 0.0:
                st["diff_sq"] += pl * pl + pr * pr
                st["prev_l"] = 0.0
                st["prev_r"] = 0.0
            st["acc"].feed_zeros(n_frames)
            if st.get("pre_corr_acc") is not None:
                st["pre_corr_acc"].feed_zeros(n_frames)
            st["count"] += out_channels * n_frames

        all_thread_stems = sorted({e.source or "main" for e in self.events} | {e.source or "main" for e in self.sample_events})
        if not all_thread_stems:
            all_thread_stems = ["main"]
        audible_thread_stems = sorted(
            {e.source or "main" for e in self.events if _event_is_audible(e)}
            | {e.source or "main" for e in self.sample_events if _event_is_audible(e)}
        )
        all_bus_names = (
            {
                getattr(n, "bus", None) or n.params.get("bus")
                for n in self._fx_nodes.values()
            }
            | {getattr(e, "bus", None) for e in self.events}
            | {getattr(e, "bus", None) for e in self.sample_events}
            | {getattr(e, "insert_bus", None) for e in self.events}
            | {getattr(e, "insert_bus", None) for e in self.sample_events}
            | {getattr(e, "send_bus", None) for e in self.events}
            | {getattr(e, "send_bus", None) for e in self.sample_events}
            | set(self._bus_amp_envs.keys())
            | set(self._bus_parents.keys())
            | set(self._bus_parent_bus.keys())
            | {p for p in self._bus_parent_bus.values() if p}
            | set(self._bus_send_parent.keys())
            | {p for p in self._bus_send_parent.values() if p}
        )
        all_bus_names = sorted(str(b) for b in all_bus_names if b)
        bus_anc_gain: Dict[str, float] = {}
        for b_n in all_bus_names:
            self._bus_gr_stats[b_n] = {"max": 0.0, "sum": 0.0, "count": 0}
            self._bus_dist_stats[b_n] = {}
            g = 1.0
            curr_b = self._bus_parent_bus.get(b_n)
            visited_b: Set[str] = {b_n}
            while curr_b and curr_b not in visited_b:
                visited_b.add(curr_b)
                if curr_b not in self._bus_send_levels:
                    g *= self._bus_gains.get(curr_b, 1.0)
                curr_b = self._bus_parent_bus.get(curr_b)
            bus_anc_gain[b_n] = g
        bus_stem_names = [f"stem_{b}" for b in all_bus_names]

        def _subblock_gr_stats(
            gr_arr: np.ndarray,
            act_arr: np.ndarray,
            f_total: int,
            lo: int,
            hi: int,
        ) -> Tuple[float, float, int]:
            if f_total <= 0 or len(gr_arr) == 0:
                return 0.0, 0.0, 0
            lo = max(0, min(f_total, lo))
            hi = max(lo, min(f_total, hi))
            if hi <= lo:
                return 0.0, 0.0, 0
            if lo == 0 and hi == f_total and (f_total % _COMP_SUBBLOCK == 0):
                if not np.any(act_arr):
                    return 0.0, 0.0, 0
                act_gr = gr_arr[act_arr]
                return (
                    float(np.max(act_gr)),
                    float(_COMP_SUBBLOCK) * float(np.sum(act_gr)),
                    _COMP_SUBBLOCK * int(len(act_gr)),
                )
            sb_start = lo // _COMP_SUBBLOCK
            sb_end = min(len(gr_arr), (hi + _COMP_SUBBLOCK - 1) // _COMP_SUBBLOCK)
            if sb_end <= sb_start:
                return 0.0, 0.0, 0
            idx = np.arange(sb_start, sb_end, dtype=np.intp)
            seg_s = np.maximum(lo, idx * _COMP_SUBBLOCK)
            seg_e = np.minimum(hi, np.minimum(f_total, (idx + 1) * _COMP_SUBBLOCK))
            weights = np.maximum(0, seg_e - seg_s)
            gr_slice = gr_arr[sb_start:sb_end]
            active = (weights > 0) & act_arr[sb_start:sb_end]
            if not np.any(active):
                return 0.0, 0.0, 0
            act_gr = gr_slice[active]
            act_w = weights[active]
            return (
                float(np.max(act_gr)),
                float(np.sum(act_gr * act_w)),
                int(np.sum(act_w)),
            )

        def _series_downstream_fx_ids(
            node_id: str, active_bus_fids: Optional[Set[str]] = None
        ) -> List[str]:
            node = self._fx_nodes.get(node_id)
            if node is None:
                return []
            out: List[str] = []
            if node.parent_id and node.parent_id in self._fx_nodes:
                out.append(node.parent_id)
            b_name = self._node_bus(node)
            parent_node = (
                self._fx_nodes.get(node.parent_id)
                if (node.parent_id and node.parent_id in self._fx_nodes)
                else None
            )
            parent_bus = self._node_bus(parent_node)
            if b_name and parent_bus != b_name:
                curr_b: Optional[str] = str(b_name)
                visited_b: Set[str] = {curr_b}
                while curr_b:
                    p_bus = self._bus_parent_bus.get(curr_b)
                    if not p_bus or p_bus in visited_b:
                        break
                    visited_b.add(p_bus)
                    if p_bus in self._bus_send_levels:
                        curr_b = p_bus
                        continue
                    p_entry = self._find_bus_entry_fx(p_bus, active_bus_fids)
                    if p_entry and p_entry in self._fx_nodes:
                        if p_entry not in out:
                            out.append(p_entry)
                        break
                    if self._fx_is_in_bus(node.parent_id, p_bus):
                        break
                    p_pid = self._bus_parents.get(p_bus)
                    if p_pid and p_pid in self._fx_nodes and p_pid not in out:
                        out.append(p_pid)
                    curr_b = p_bus
            return out

        def _node_reaches_master(node: Any) -> bool:
            b_n = self._node_bus(node)
            if not b_n:
                return True
            if bus_anc_gain.get(b_n, 1.0) == 0.0:
                return False
            if self._bus_gains.get(b_n, 1.0) == 0.0:
                return False
            return True

        def _record_compressor_gr(
            proc: Any,
            node: Any,
            b_start: int,
            s_lo: int,
            s_hi: int,
        ) -> None:
            if s_hi <= s_lo or not hasattr(proc, "get_block_gr_stats"):
                return
            reaches_master = _node_reaches_master(node)
            b_name = getattr(node, "bus", None) or node.params.get("bus")
            b_name_str = str(b_name) if b_name else None
            record_own_bus = bool(b_name_str and self._bus_gains.get(b_name_str, 1.0) > 0.0)
            if not reaches_master and not record_own_bus:
                return
            max_gr, sum_gr, cnt_gr = proc.get_block_gr_stats(s_lo, s_hi)
            if reaches_master:
                if max_gr > self._track_gr_stats["max"]:
                    self._track_gr_stats["max"] = max_gr
                self._track_gr_stats["sum"] += sum_gr
                self._track_gr_stats["count"] += cnt_gr

            if record_own_bus and b_name_str is not None:
                b_st = self._bus_gr_stats.setdefault(b_name_str, {"max": 0.0, "sum": 0.0, "count": 0})
                if max_gr > b_st["max"]:
                    b_st["max"] = max_gr
                b_st["sum"] += sum_gr
                b_st["count"] += cnt_gr

            if reaches_master and track_sections:
                abs_lo = b_start + s_lo
                abs_hi = b_start + s_hi
                for ts in track_sections:
                    sf, ef = ts["start_frame"], ts["end_frame"]
                    if abs_hi > sf and abs_lo < ef:
                        ov_lo = max(abs_lo, sf) - b_start
                        ov_hi = min(abs_hi, ef) - b_start
                        if ov_hi > ov_lo:
                            if ov_lo == s_lo and ov_hi == s_hi:
                                s_max, s_sum, s_cnt = max_gr, sum_gr, cnt_gr
                            else:
                                s_max, s_sum, s_cnt = proc.get_block_gr_stats(ov_lo, ov_hi)
                            if s_max > ts["gr_max"]:
                                ts["gr_max"] = s_max
                            ts["gr_sum"] += s_sum
                            ts["gr_count"] += s_cnt

        def _record_block_compressor_gr(
            comp_runs: List[Tuple[str, Any, Any]],
            sorted_fx_list: List[str],
            active_fids_set: Set[str],
            active_bus_fids: Set[str],
            global_fid_opt: Optional[str],
            b_start: int,
            s_lo: int,
            s_hi: int,
        ) -> None:
            if s_hi <= s_lo or not comp_runs:
                return
            active_runs = [
                (fid, proc, node)
                for fid, proc, node in comp_runs
                if getattr(proc, "_last_frames", 0) > 0
                and len(getattr(proc, "_last_gr_sub", ())) > 0
                and np.any(getattr(proc, "_last_in_peaks_sub", ()) > 3.16227766e-4)
            ]
            if not active_runs:
                return
            if len(active_runs) == 1:
                _, proc0, node0 = active_runs[0]
                _record_compressor_gr(proc0, node0, b_start, s_lo, s_hi)
                return

            f_eff = max(int(getattr(p, "_last_frames", 0)) for _, p, _ in active_runs)
            total_sub = (f_eff + _COMP_SUBBLOCK - 1) // _COMP_SUBBLOCK
            if total_sub <= 0:
                return

            own_gr: Dict[str, np.ndarray] = {}
            own_act: Dict[str, np.ndarray] = {}
            master_comp_fids: Set[str] = set()
            bus_runs: Dict[str, List[Tuple[str, Any, Any]]] = {}
            for fid, proc, node in active_runs:
                gr_raw = proc._last_gr_sub
                pk_raw = proc._last_in_peaks_sub
                n_s = min(total_sub, len(gr_raw), len(pk_raw))
                act = pk_raw[:n_s] > 3.16227766e-4
                if n_s == total_sub:
                    act_full = act
                    gr_full = np.where(act, gr_raw[:n_s], 0.0)
                else:
                    act_full = np.zeros(total_sub, dtype=bool)
                    act_full[:n_s] = act
                    gr_full = np.zeros(total_sub, dtype=np.float64)
                    gr_full[:n_s] = np.where(act, gr_raw[:n_s], 0.0)
                own_act[fid] = act_full
                own_gr[fid] = gr_full
                if _node_reaches_master(node):
                    master_comp_fids.add(fid)
                b_name = getattr(node, "bus", None) or node.params.get("bus")
                if b_name and self._bus_gains.get(str(b_name), 1.0) > 0.0:
                    bus_runs.setdefault(str(b_name), []).append((fid, proc, node))

            # Propagate cumulative series GR along topological order `sorted_fx_list` (upstream -> downstream)
            # among FX nodes that reach the master mix; parallel branches combine via elementwise maximum.
            in_gr: Dict[str, np.ndarray] = {}
            comp_cum_gr: Dict[str, np.ndarray] = {}
            if master_comp_fids:
                for fid in sorted_fx_list:
                    node_cur = self._fx_nodes.get(fid)
                    if node_cur is not None and not _node_reaches_master(node_cur):
                        continue
                    up_gr = in_gr.get(fid)
                    if fid in master_comp_fids:
                        out_gr = (own_gr[fid] + up_gr) if up_gr is not None else own_gr[fid]
                        comp_cum_gr[fid] = out_gr
                    else:
                        out_gr = up_gr
                    if out_gr is not None:
                        down_fids = [
                            d for d in _series_downstream_fx_ids(fid, active_bus_fids) if d in active_fids_set
                        ]
                        if (
                            not down_fids
                            and global_fid_opt is not None
                            and fid != global_fid_opt
                            and global_fid_opt in active_fids_set
                        ):
                            down_fids = [global_fid_opt]
                        for d_fid in down_fids:
                            d_node = self._fx_nodes.get(d_fid)
                            if d_node is not None and not _node_reaches_master(d_node):
                                continue
                            prev_d = in_gr.get(d_fid)
                            in_gr[d_fid] = out_gr if prev_d is None else np.maximum(prev_d, out_gr)

            track_gr_sub: Optional[np.ndarray] = None
            for c_gr in comp_cum_gr.values():
                track_gr_sub = c_gr if track_gr_sub is None else np.maximum(track_gr_sub, c_gr)
            track_act_sub: Optional[np.ndarray] = None
            for m_fid in master_comp_fids:
                c_act = own_act[m_fid]
                track_act_sub = c_act if track_act_sub is None else (track_act_sub | c_act)

            if track_gr_sub is not None and track_act_sub is not None:
                max_gr, sum_gr, cnt_gr = _subblock_gr_stats(track_gr_sub, track_act_sub, f_eff, s_lo, s_hi)
                if max_gr > self._track_gr_stats["max"]:
                    self._track_gr_stats["max"] = max_gr
                self._track_gr_stats["sum"] += sum_gr
                self._track_gr_stats["count"] += cnt_gr

                if track_sections:
                    abs_lo = b_start + s_lo
                    abs_hi = b_start + s_hi
                    for ts in track_sections:
                        sf, ef = ts["start_frame"], ts["end_frame"]
                        if abs_hi > sf and abs_lo < ef:
                            ov_lo = max(abs_lo, sf) - b_start
                            ov_hi = min(abs_hi, ef) - b_start
                            if ov_hi > ov_lo:
                                if ov_lo == s_lo and ov_hi == s_hi:
                                    s_max, s_sum, s_cnt = max_gr, sum_gr, cnt_gr
                                else:
                                    s_max, s_sum, s_cnt = _subblock_gr_stats(
                                        track_gr_sub, track_act_sub, f_eff, ov_lo, ov_hi
                                    )
                                if s_max > ts["gr_max"]:
                                    ts["gr_max"] = s_max
                                ts["gr_sum"] += s_sum
                                ts["gr_count"] += s_cnt

            for b_name, b_list in bus_runs.items():
                b_st = self._bus_gr_stats.setdefault(b_name, {"max": 0.0, "sum": 0.0, "count": 0})
                if len(b_list) == 1:
                    _, b_proc, _ = b_list[0]
                    b_max, b_sum, b_cnt = b_proc.get_block_gr_stats(s_lo, s_hi)
                else:
                    b_fids = {fid for fid, _, _ in b_list}
                    b_in_gr: Dict[str, np.ndarray] = {}
                    b_cum_gr: Dict[str, np.ndarray] = {}
                    for fid in sorted_fx_list:
                        if fid not in b_fids:
                            continue
                        up_b = b_in_gr.get(fid)
                        out_b = (own_gr[fid] + up_b) if up_b is not None else own_gr[fid]
                        b_cum_gr[fid] = out_b
                        curr_p = self._fx_nodes[fid].parent_id
                        visited_p: Set[str] = {fid}
                        while curr_p and curr_p in self._fx_nodes and curr_p not in visited_p:
                            visited_p.add(curr_p)
                            if curr_p in b_fids:
                                prev_b = b_in_gr.get(curr_p)
                                b_in_gr[curr_p] = out_b if prev_b is None else np.maximum(prev_b, out_b)
                                break
                            p_node = self._fx_nodes[curr_p]
                            if (getattr(p_node, "bus", None) or p_node.params.get("bus")) != b_name:
                                break
                            curr_p = p_node.parent_id
                    bus_gr_sub: Optional[np.ndarray] = None
                    for c_gr in b_cum_gr.values():
                        bus_gr_sub = c_gr if bus_gr_sub is None else np.maximum(bus_gr_sub, c_gr)
                    bus_act_sub: Optional[np.ndarray] = None
                    for fid in b_fids:
                        bus_act_sub = own_act[fid] if bus_act_sub is None else (bus_act_sub | own_act[fid])
                    if bus_gr_sub is not None and bus_act_sub is not None:
                        b_max, b_sum, b_cnt = _subblock_gr_stats(bus_gr_sub, bus_act_sub, f_eff, s_lo, s_hi)
                    else:
                        b_max, b_sum, b_cnt = 0.0, 0.0, 0
                if b_max > b_st["max"]:
                    b_st["max"] = b_max
                b_st["sum"] += b_sum
                b_st["count"] += b_cnt

        def _record_distortion_fx(
            proc: Any,
            node: Any,
            b_start: int,
            s_lo: int,
            s_hi: int,
        ) -> None:
            if s_hi <= s_lo or not hasattr(proc, "get_block_distortion_stats"):
                return
            reaches_master = _node_reaches_master(node)
            b_name = getattr(node, "bus", None) or node.params.get("bus")
            b_name_str = str(b_name) if b_name else None
            record_own_bus = bool(b_name_str and self._bus_gains.get(b_name_str, 1.0) > 0.0)
            if not reaches_master and not record_own_bus:
                return
            fid = str(node.fx_id)
            max_r, sum_r, in_pk, cnt = proc.get_block_distortion_stats(s_lo, s_hi)
            if cnt > 0:
                if reaches_master:
                    _update_dist_bucket(self._track_dist_stats, fid, max_r, sum_r, in_pk, cnt)
                if record_own_bus and b_name_str is not None:
                    b_dist = self._bus_dist_stats.setdefault(b_name_str, {})
                    _update_dist_bucket(b_dist, fid, max_r, sum_r, in_pk, cnt)

            if reaches_master and track_sections:
                abs_lo = b_start + s_lo
                abs_hi = b_start + s_hi
                for ts in track_sections:
                    sf, ef = ts["start_frame"], ts["end_frame"]
                    if abs_hi > sf and abs_lo < ef:
                        ov_lo = max(abs_lo, sf) - b_start
                        ov_hi = min(abs_hi, ef) - b_start
                        if ov_hi > ov_lo:
                            if ov_lo == s_lo and ov_hi == s_hi:
                                s_max_r, s_sum_r, s_pk, s_cnt = max_r, sum_r, in_pk, cnt
                            else:
                                s_max_r, s_sum_r, s_pk, s_cnt = proc.get_block_distortion_stats(ov_lo, ov_hi)
                            _update_dist_bucket(ts["dist_sources"], fid, s_max_r, s_sum_r, s_pk, s_cnt)

        exporting_stems = bool(on_stem_block is not None or stem_sources)
        stems_active = bool(
            exporting_stems
            or (
                collect_stem_stats
                and (len(all_thread_stems) > 1 or bus_stems or bus_stem_names)
            )
        )

        if stems_active:
            requested_stems = list(stem_sources) if stem_sources is not None else []
            candidate_stems = set(requested_stems) | set(all_thread_stems) | set(bus_stem_names)
            internal_stems = sorted(candidate_stems)
        else:
            requested_stems = []
            internal_stems = []
        internal_stems_set = set(internal_stems)
        requested_stems_set = set(requested_stems)

        note_events = [
            (int(round(e.start_time * sr)), 0, i, e) for i, e in enumerate(self.events)
        ]
        sample_events = [
            (int(round(e.start_time * sr)), 1, i, e)
            for i, e in enumerate(self.sample_events)
        ]
        pending = sorted(note_events + sample_events, key=lambda t: (t[0], t[1], t[2]))
        next_idx = 0
        active: List[Union[_Voice, _SampleVoice]] = []

        fx_trigger_times: Dict[str, List[float]] = {}
        source_events = getattr(self, "_trigger_events", self.events)
        source_samples = getattr(self, "_trigger_sample_events", self.sample_events)
        for fid, node in self._fx_nodes.items():
            trigger = node.params.get("trigger")
            if trigger is None:
                trigger = node.params.get("sample")
            if trigger:
                fx_trigger_times[fid] = find_fx_trigger_times(trigger, source_events, source_samples)

        bus_fx_ids_all = {
            fid for fid, node in self._fx_nodes.items()
            if getattr(node, "bus", None) or node.params.get("bus")
        }
        send_bus_names = (
            {str(b) for b in self._bus_send_levels if b}
            | {str(p) for p in self._bus_send_parent.values() if p}
            | {
                str(getattr(e, "send_bus", None) or e.bus)
                for e in list(self.events) + list(self.sample_events)
                if (
                    getattr(e, "send_bus", None)
                    or (getattr(e, "insert_bus", None) is None and getattr(e, "bus", None))
                )
                and getattr(e, "send", None) is not None
            }
        )
        send_bus_fx_ids_all = {
            fid for fid, node in self._fx_nodes.items()
            if (getattr(node, "bus", None) or node.params.get("bus")) in send_bus_names
        }
        insert_fx_ids_all = set(self._fx_nodes.keys()) - send_bus_fx_ids_all
        track_fx_ids_all = set(self._fx_nodes.keys()) - bus_fx_ids_all
        global_fx_ids_all = [fid for fid in self._fx_nodes if fid.startswith("global_")]
        buses_with_fx = {
            self._node_bus(node)
            for node in self._fx_nodes.values()
            if self._node_bus(node)
        }

        def _insert_downstream_fx_ids(
            node_id: str, active_bus_fids: Optional[Set[str]] = None
        ) -> List[str]:
            node = self._fx_nodes.get(node_id)
            if node is None or node_id not in insert_fx_ids_all:
                return []
            out: List[str] = []
            if node.parent_id and node.parent_id in insert_fx_ids_all:
                out.append(node.parent_id)
            b_name = self._node_bus(node)
            parent_node = (
                self._fx_nodes.get(node.parent_id)
                if (node.parent_id and node.parent_id in self._fx_nodes)
                else None
            )
            parent_bus = self._node_bus(parent_node)
            if b_name and b_name not in send_bus_names and parent_bus != b_name:
                curr_b: Optional[str] = str(b_name)
                visited_b: Set[str] = {curr_b}
                while curr_b:
                    p_bus = self._bus_parent_bus.get(curr_b)
                    if not p_bus or p_bus in visited_b:
                        break
                    visited_b.add(p_bus)
                    if p_bus in send_bus_names:
                        curr_b = p_bus
                        continue
                    p_entry = self._find_bus_entry_fx(p_bus, active_bus_fids)
                    if p_entry and p_entry in insert_fx_ids_all:
                        if p_entry not in out:
                            out.append(p_entry)
                        break
                    if self._fx_is_in_bus(node.parent_id, p_bus):
                        break
                    p_pid = self._bus_parents.get(p_bus)
                    if p_pid and p_pid in insert_fx_ids_all and p_pid not in out:
                        out.append(p_pid)
                    curr_b = p_bus
            return out

        thread_events_map: Dict[str, List[Any]] = {}
        for e in list(self.events) + list(self.sample_events):
            s = e.source or "main"
            thread_events_map.setdefault(s, []).append(e)

        subgroup_threads: Set[str] = set()
        for t, ev_list in thread_events_map.items():
            first_bus = getattr(ev_list[0], "insert_bus", None) or getattr(ev_list[0], "bus", None)
            if first_bus and str(first_bus) not in send_bus_names:
                if all(
                    (getattr(e, "insert_bus", None) or getattr(e, "bus", None)) == first_bus
                    and getattr(e, "send", None) is None
                    for e in ev_list
                ):
                    subgroup_threads.add(t)

        self._fx_processors.clear()
        for fid, node in self._fx_nodes.items():
            proc = create_fx_processor(
                node.name,
                sr,
                _start_time=node.start_time,
                _end_time=node.end_time,
                _param_env_start_time=getattr(node, "_own_start_time", node.start_time),
                **node.params,
            )
            self._fx_processors[fid] = proc
            self._fx_tempo_versions[fid] = self._proc_clock_tempo_version(proc)
            min_end = node.start_time + self._proc_tail_seconds_at(proc, node.start_time)
            if node.end_time < min_end:
                node.end_time = min_end
            dur_frames = int(round(max(0.0, node.end_time - node.start_time) * sr))
            if dur_frames > 0:
                proc.set_duration_frames(dur_frames)
            if fid in fx_trigger_times and hasattr(proc, "set_trigger_times"):
                proc.set_trigger_times(fx_trigger_times[fid])

        all_fx_depth_desc = self._sort_fx_depth_desc(self._fx_nodes.keys()) if self._fx_nodes else []
        fx_bounds: Dict[str, Tuple[int, int]] = {
            fid: (
                int(round(node.start_time * sr)),
                int(round(node.end_time * sr)),
            )
            for fid, node in self._fx_nodes.items()
        }
        for fid in all_fx_depth_desc:
            cs, ce = fx_bounds[fid]
            for pid in self._downstream_fx_ids(fid):
                if pid in fx_bounds:
                    ps, pe = fx_bounds[pid]
                    if cs < ps or ce > pe:
                        fx_bounds[pid] = (min(ps, cs), max(pe, ce))

        threads_for_fx: Dict[str, Set[str]] = {fid: set() for fid in self._fx_nodes}
        fx_has_bus_return: Set[str] = set()
        fx_has_send_bus_return: Set[str] = set()
        if self._fx_nodes:
            for fid in self._fx_nodes:
                if fid.startswith("global_"):
                    threads_for_fx[fid].update(audible_thread_stems or all_thread_stems)
            for e in list(self.events) + list(self.sample_events):
                if not _event_is_audible(e):
                    continue
                s = e.source or "main"
                for b_cand in (getattr(e, "insert_bus", None), getattr(e, "bus", None), getattr(e, "send_bus", None)):
                    curr_b = str(b_cand) if b_cand else None
                    visited_b_cand: Set[str] = set()
                    while curr_b and curr_b not in visited_b_cand:
                        visited_b_cand.add(curr_b)
                        b_entry = self._find_bus_entry_fx(curr_b)
                        if b_entry and b_entry in threads_for_fx:
                            threads_for_fx[b_entry].add(s)
                        p_fid = self._bus_parents.get(curr_b)
                        if p_fid and p_fid in threads_for_fx:
                            threads_for_fx[p_fid].add(s)
                        nxt_b = self._bus_parent_bus.get(curr_b) or self._bus_send_parent.get(curr_b)
                        curr_b = str(nxt_b) if nxt_b else None
                curr = e.fx_id
                visited_fx_all: Set[str] = set()
                while curr and curr in self._fx_nodes and curr not in visited_fx_all:
                    visited_fx_all.add(curr)
                    threads_for_fx[curr].add(s)
                    curr = self._fx_nodes[curr].parent_id
            for fid in all_fx_depth_desc:
                for d_fid in self._downstream_fx_ids(fid):
                    if d_fid in threads_for_fx:
                        threads_for_fx[d_fid].update(threads_for_fx[fid])

            stack_bus_ret: List[str] = list(bus_fx_ids_all)
            for _b_name, pid in self._bus_parents.items():
                if pid and pid in self._fx_nodes:
                    stack_bus_ret.append(pid)
            visited_bus_ret: Set[str] = set()
            while stack_bus_ret:
                curr = stack_bus_ret.pop()
                if curr in visited_bus_ret or curr not in self._fx_nodes:
                    continue
                visited_bus_ret.add(curr)
                if curr in track_fx_ids_all:
                    fx_has_bus_return.add(curr)
                for d_fid in self._downstream_fx_ids(curr):
                    if d_fid not in visited_bus_ret:
                        stack_bus_ret.append(d_fid)

            if send_bus_names:
                stack_send_ret: List[str] = list(send_bus_fx_ids_all)
                for sb_name in list(send_bus_names):
                    curr_sb: Optional[str] = sb_name
                    vis_sb: Set[str] = set()
                    while curr_sb and curr_sb not in vis_sb:
                        vis_sb.add(curr_sb)
                        sb_entry = self._find_bus_entry_fx(curr_sb)
                        if sb_entry and sb_entry in self._fx_nodes:
                            stack_send_ret.append(sb_entry)
                        sb_pid = self._bus_parents.get(curr_sb)
                        if sb_pid and sb_pid in self._fx_nodes:
                            stack_send_ret.append(sb_pid)
                        nxt_sb = self._bus_parent_bus.get(curr_sb) or self._bus_send_parent.get(curr_sb)
                        curr_sb = str(nxt_sb) if nxt_sb else None
                visited_send_ret: Set[str] = set()
                while stack_send_ret:
                    curr = stack_send_ret.pop()
                    if curr in visited_send_ret or curr not in self._fx_nodes:
                        continue
                    visited_send_ret.add(curr)
                    if curr in insert_fx_ids_all:
                        fx_has_send_bus_return.add(curr)
                    for d_fid in self._downstream_fx_ids(curr):
                        if d_fid not in visited_send_ret:
                            stack_send_ret.append(d_fid)
                for g_fid in global_fx_ids_all:
                    if g_fid in insert_fx_ids_all:
                        fx_has_send_bus_return.add(g_fid)

            for fid, node in self._fx_nodes.items():
                if (
                    node.name not in ("distortion", "compressor")
                    or getattr(node, "internal", False)
                    or fid in send_bus_fx_ids_all
                ):
                    continue
                t_set = threads_for_fx.get(fid, set())
                is_shared = (
                    len(t_set) > 1
                    or (fid in fx_has_bus_return and len(audible_thread_stems) > 1)
                    or (fid in fx_has_send_bus_return and len(t_set) >= 1)
                )
                if is_shared:
                    for s in t_set:
                        if not s.startswith("stem_"):
                            lst = self._shared_nonlinear_fx_by_stem.setdefault(s, [])
                            if node.name not in lst:
                                lst.append(node.name)

        if stems_active:
            active_stems_for_fx: Dict[str, Set[str]] = {fid: set() for fid in insert_fx_ids_all}
            bus_inputs_for_fx: Dict[str, Set[str]] = {fid: set() for fid in insert_fx_ids_all}
            all_send_stems = {f"stem_{sb}" for sb in send_bus_names if f"stem_{sb}" in internal_stems}
            for fid in insert_fx_ids_all:
                if fid.startswith("global_"):
                    active_stems_for_fx[fid].update(audible_thread_stems or all_thread_stems)
                    active_stems_for_fx[fid].update(all_send_stems)
                    bus_inputs_for_fx[fid].update(all_send_stems)
            for b_name in all_bus_names:
                b_stem = f"stem_{b_name}"
                if b_stem not in all_send_stems:
                    continue
                curr_b_bus: Optional[str] = str(b_name)
                vis_b_bus: Set[str] = set()
                while curr_b_bus and curr_b_bus not in vis_b_bus:
                    vis_b_bus.add(curr_b_bus)
                    if curr_b_bus != b_name and curr_b_bus not in send_bus_names:
                        b_entry = self._find_bus_entry_fx(curr_b_bus)
                        if b_entry and b_entry in active_stems_for_fx:
                            active_stems_for_fx[b_entry].add(b_stem)
                            bus_inputs_for_fx[b_entry].add(b_stem)
                        for b_fid in self._bus_fx_nodes_map.get(curr_b_bus, ()):
                            if b_fid in active_stems_for_fx:
                                active_stems_for_fx[b_fid].add(b_stem)
                                bus_inputs_for_fx[b_fid].add(b_stem)
                    seed_fids: List[str] = []
                    p_fid = self._bus_parents.get(curr_b_bus)
                    if p_fid:
                        seed_fids.append(p_fid)
                    for n_obj in self._fx_nodes.values():
                        if self._node_bus(n_obj) == curr_b_bus and n_obj.parent_id:
                            pn_obj = self._fx_nodes.get(n_obj.parent_id)
                            if self._node_bus(pn_obj) != curr_b_bus:
                                seed_fids.append(n_obj.parent_id)
                    vis_b_fx: Set[str] = set()
                    for s_fid in seed_fids:
                        curr_fx: Optional[str] = s_fid
                        while curr_fx and curr_fx in self._fx_nodes and curr_fx not in vis_b_fx:
                            vis_b_fx.add(curr_fx)
                            if curr_fx in active_stems_for_fx:
                                active_stems_for_fx[curr_fx].add(b_stem)
                                bus_inputs_for_fx[curr_fx].add(b_stem)
                            curr_fx = self._fx_nodes[curr_fx].parent_id
                    nxt_b_bus = self._bus_parent_bus.get(curr_b_bus)
                    curr_b_bus = str(nxt_b_bus) if nxt_b_bus else None
            for e in list(self.events) + list(self.sample_events):
                if not _event_is_audible(e):
                    continue
                s = e.source or "main"
                ins_b = getattr(e, "insert_bus", None)
                if not ins_b:
                    ev_b = getattr(e, "bus", None)
                    if ev_b and str(ev_b) not in send_bus_names and getattr(e, "send", None) is None:
                        ins_b = ev_b
                in_tag = f"bus:{ins_b}" if ins_b else f"thread:{s}"
                for g_fid in global_fx_ids_all:
                    if g_fid in bus_inputs_for_fx:
                        bus_inputs_for_fx[g_fid].add(in_tag)
                curr = e.fx_id
                visited_fx: Set[str] = set()
                while curr and curr in self._fx_nodes and curr not in visited_fx:
                    visited_fx.add(curr)
                    if curr in active_stems_for_fx:
                        active_stems_for_fx[curr].add(s)
                        bus_inputs_for_fx[curr].add(in_tag)
                    curr = self._fx_nodes[curr].parent_id
                curr_ib = str(ins_b) if ins_b else None
                visited_ib: Set[str] = set()
                while curr_ib and curr_ib not in visited_ib:
                    visited_ib.add(curr_ib)
                    if curr_ib not in send_bus_names:
                        b_entry = self._find_bus_entry_fx(curr_ib)
                        if b_entry and b_entry in active_stems_for_fx:
                            active_stems_for_fx[b_entry].add(s)
                            bus_inputs_for_fx[b_entry].add(in_tag)
                        for b_fid in self._bus_fx_nodes_map.get(curr_ib, ()):
                            if b_fid in active_stems_for_fx:
                                active_stems_for_fx[b_fid].add(s)
                                bus_inputs_for_fx[b_fid].add(in_tag)
                        p_fid = self._bus_parents.get(curr_ib)
                        if p_fid and p_fid in active_stems_for_fx:
                            active_stems_for_fx[p_fid].add(s)
                            bus_inputs_for_fx[p_fid].add(in_tag)
                    nxt_ib = self._bus_parent_bus.get(curr_ib)
                    curr_ib = str(nxt_ib) if nxt_ib else None
            for fid in all_fx_depth_desc:
                if fid in active_stems_for_fx:
                    for d_fid in _insert_downstream_fx_ids(fid):
                        if d_fid in active_stems_for_fx:
                            active_stems_for_fx[d_fid].update(active_stems_for_fx[fid])
                            bus_inputs_for_fx[d_fid].update(bus_inputs_for_fx[fid])
                    for g_fid in global_fx_ids_all:
                        if g_fid in active_stems_for_fx and g_fid != fid:
                            active_stems_for_fx[g_fid].update(active_stems_for_fx[fid])
                            bus_inputs_for_fx[g_fid].update(bus_inputs_for_fx[fid])

            for fid, stems in active_stems_for_fx.items():
                node = self._fx_nodes[fid]
                if node.name not in ("distortion", "compressor") or getattr(node, "internal", False):
                    continue
                non_ins_stems = [s for s in stems if not s.startswith("stem_") or s in all_send_stems]
                if len(non_ins_stems) > 1:
                    for s in stems:
                        if s in all_send_stems:
                            lst = self._shared_nonlinear_fx_by_stem.setdefault(s, [])
                            if node.name not in lst:
                                lst.append(node.name)
                inputs = bus_inputs_for_fx[fid]
                if len(inputs) > 1:
                    for s in stems:
                        if s.startswith("stem_") and s not in all_send_stems:
                            b_name = s[5:]
                            has_inside = False
                            has_outside = False
                            for tag in inputs:
                                if tag == f"bus:{b_name}" or (
                                    tag.startswith("bus:") and self._bus_is_descendant_of(tag[4:], b_name)
                                ):
                                    has_inside = True
                                else:
                                    has_outside = True
                            if has_inside and has_outside:
                                lst = self._shared_nonlinear_fx_by_stem.setdefault(s, [])
                                if node.name not in lst:
                                    lst.append(node.name)

            exclusive_stem_for_fx: Dict[str, Optional[str]] = {}
            for fid, stems in active_stems_for_fx.items():
                if len(stems) == 1 and fid not in fx_has_send_bus_return:
                    exclusive_stem_for_fx[fid] = next(iter(stems))
                else:
                    exclusive_stem_for_fx[fid] = None

            stem_fx_proc: Dict[str, Dict[str, FXProcessor]] = {s: {} for s in internal_stems}
            for fid in insert_fx_ids_all:
                if exclusive_stem_for_fx.get(fid) is not None:
                    continue
                stems_for_fid = active_stems_for_fx[fid]
                if stems_for_fid:
                    node = self._fx_nodes[fid]
                    for s in stems_for_fid:
                        if s not in stem_fx_proc:
                            continue
                        proc = create_fx_processor(
                            node.name,
                            sr,
                            _start_time=node.start_time,
                            _end_time=node.end_time,
                            _param_env_start_time=getattr(node, "_own_start_time", node.start_time),
                            **node.params,
                        )
                        dur_frames = int(round(max(0.0, node.end_time - node.start_time) * sr))
                        if dur_frames > 0:
                            proc.set_duration_frames(dur_frames)
                        if fid in fx_trigger_times and hasattr(proc, "set_trigger_times"):
                            proc.set_trigger_times(fx_trigger_times[fid])
                        stem_fx_proc[s][fid] = proc

        block_zero_l, block_zero_r = _new_buffers(block_frames)
        bps = 2 if audio_fmt == "pcm16" else (3 if audio_fmt == "pcm24" else 4)
        bytes_per_master_frame = bps * out_channels
        bytes_per_stem_frame = bps * out_channels
        full_zero_master_pcm = b"\x00" * (block_frames * bytes_per_master_frame)
        full_zero_pcm = full_zero_master_pcm
        stem_dither_tags = {s: _stem_dither_tag(s) for s in internal_stems} if stems_active else {}
        if stems_active:
            if len(audible_thread_stems) == 1 and not send_bus_names:
                only_aud = audible_thread_stems[0]
                if only_aud in stem_dither_tags:
                    stem_dither_tags[only_aud] = master_stream_tag
            bus_threads: Dict[str, Set[str]] = {}
            for e in list(self.events) + list(self.sample_events):
                if not _event_is_audible(e):
                    continue
                eb = getattr(e, "insert_bus", None) or getattr(e, "bus", None)
                if eb and getattr(e, "send", None) is None:
                    curr_eb: Optional[str] = str(eb)
                    vis_eb: Set[str] = set()
                    while curr_eb and curr_eb not in vis_eb:
                        vis_eb.add(curr_eb)
                        if curr_eb not in send_bus_names:
                            bus_threads.setdefault(curr_eb, set()).add(e.source or "main")
                        nxt_eb = self._bus_parent_bus.get(curr_eb)
                        curr_eb = str(nxt_eb) if nxt_eb else None
            for b_name, t_set in bus_threads.items():
                if len(t_set) == 1:
                    only_t = next(iter(t_set))
                    b_stem = f"stem_{b_name}"
                    if (
                        only_t in subgroup_threads
                        and b_stem in stem_dither_tags
                        and only_t in stem_dither_tags
                    ):
                        stem_dither_tags[b_stem] = stem_dither_tags[only_t]

        if from_frame > 0:
            if self._fx_processors:
                from_sec_pr = from_frame / float(sr)
                max_tail = max(
                    (self._proc_tail_seconds_at(p, from_sec_pr) for p in self._fx_processors.values()),
                    default=0.0,
                )
                preroll_sec = min(4.0, max(2.0, max_tail))
            else:
                preroll_sec = 0.0
            preroll_start = max(
                0,
                ((from_frame - int(round(preroll_sec * sr))) // block_frames) * block_frames,
            )
        else:
            preroll_start = 0

        if preroll_start > 0:
            min_fade = max(1, int(MIN_FADE_SECONDS * sr))
            while next_idx < len(pending) and pending[next_idx][0] < preroll_start:
                start_frame, kind, seq, event = pending[next_idx]
                next_idx += 1
                eff_start = max(0, start_frame)
                if kind == 0:
                    env_total = (
                        max(min_fade, int(event.attack * sr))
                        + max(0, int(event.decay * sr))
                        + max(0, int(event.sustain * sr))
                        + max(min_fade, int(event.release * sr))
                    )
                    if eff_start + env_total <= preroll_start:
                        continue
                    voice_seed = event.seed if getattr(event, "seed", None) is not None else seq
                    ev_ins = getattr(event, "insert_bus", None)
                    ev_anc = bus_anc_gain.get(ev_ins, 1.0) if ev_ins else 1.0
                    ev_own = self._bus_gains.get(ev_ins, 1.0) if (ev_ins and ev_anc == 0.0) else 1.0
                    v = _Voice(event, start_frame, sr, seed=voice_seed, anc_bus_gain=ev_anc, own_bus_gain=ev_own)
                    v.fast_forward(preroll_start, block_frames)
                    if not v.done:
                        active.append(v)
                else:
                    if event.sustain is not None:
                        att_f = max(min_fade, int(event.attack * sr))
                        dec_f = max(0, int(event.decay * sr))
                        rel_f = (
                            max(min_fade, int(event.release * sr))
                            if event.release is not None
                            else min_fade
                        )
                        sus_f = max(0, int(event.sustain * sr))
                        if eff_start + att_f + dec_f + sus_f + rel_f <= preroll_start:
                            continue
                    elif (
                        event.duration is not None
                        and not getattr(event, "loop", False)
                        and getattr(event, "rate_env", None) is None
                    ):
                        max_dur_f = int(math.ceil(event.duration * sr)) + 2 * min_fade + 4
                        if eff_start + max_dur_f <= preroll_start:
                            continue
                    ev_ins = getattr(event, "insert_bus", None)
                    ev_anc = bus_anc_gain.get(ev_ins, 1.0) if ev_ins else 1.0
                    ev_own = self._bus_gains.get(ev_ins, 1.0) if (ev_ins and ev_anc == 0.0) else 1.0
                    sv = _SampleVoice(event, start_frame, sr, anc_bus_gain=ev_anc, own_bus_gain=ev_own)
                    if eff_start + sv.total_frames <= preroll_start:
                        continue
                    sv.fast_forward(preroll_start, block_frames)
                    if not sv.done:
                        active.append(sv)

        for fid, (start_f, end_f) in fx_bounds.items():
            first_blk = max(0, (start_f // block_frames) * block_frames)
            init_frame = first_blk
            if preroll_start > 0 and end_f >= preroll_start and first_blk < preroll_start:
                skipped_fx_frames = preroll_start - first_blk
                init_frame = preroll_start
                proc = self._fx_processors.get(fid)
                if proc is not None:
                    proc.advance_frames(skipped_fx_frames)
                if stems_active:
                    for s_procs in stem_fx_proc.values():
                        s_proc = s_procs.get(fid)
                        if s_proc is not None and s_proc is not proc:
                            s_proc.advance_frames(skipped_fx_frames)
            proc = self._fx_processors.get(fid)
            if proc is not None:
                proc._last_frame = init_frame
            if stems_active:
                for s_procs in stem_fx_proc.values():
                    s_proc = s_procs.get(fid)
                    if s_proc is not None:
                        s_proc._last_frame = init_frame

        ringing_fx_ids: Set[str] = set()
        ringing_stem_fx_ids: Dict[str, Set[str]] = {s: set() for s in internal_stems} if stems_active else {}
        last_bus_send: Dict[Tuple[str, str], float] = {}

        for block_start in range(preroll_start, total, block_frames):
            if block_start >= to_frame:
                break
            frames = min(block_frames, total - block_start)
            block_end = block_start + frames

            while next_idx < len(pending) and pending[next_idx][0] < block_end:
                start_frame, kind, seq, event = pending[next_idx]
                ev_ins = getattr(event, "insert_bus", None)
                ev_anc = bus_anc_gain.get(ev_ins, 1.0) if ev_ins else 1.0
                ev_own = self._bus_gains.get(ev_ins, 1.0) if (ev_ins and ev_anc == 0.0) else 1.0
                if kind == 0:
                    voice_seed = event.seed if getattr(event, "seed", None) is not None else seq
                    active.append(_Voice(event, start_frame, sr, seed=voice_seed, anc_bus_gain=ev_anc, own_bus_gain=ev_own))
                else:
                    active.append(_SampleVoice(event, start_frame, sr, anc_bus_gain=ev_anc, own_bus_gain=ev_own))
                next_idx += 1

            slice_start = max(0, min(frames, from_frame - block_start))
            slice_end = max(0, min(frames, to_frame - block_start))
            out_frames = max(0, slice_end - slice_start)

            def _is_fx_active(fid: Optional[str]) -> bool:
                if not fid:
                    return False
                b = fx_bounds.get(fid)
                return b is not None and b[0] < block_end and b[1] >= block_start

            bus_block_send: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}

            def _record_bus_send(
                b_name: Optional[str],
                s_bus: Optional[str],
                weight: float,
                s_val: Optional[float],
            ) -> None:
                if not b_name or not s_bus or s_val is None:
                    return
                bus_block_send.setdefault((str(b_name), str(s_bus)), []).append(
                    (max(float(weight), 1e-12), float(s_val))
                )

            def _resolve_bus_send_targets(b_name: str) -> Dict[str, float]:
                out_targets: Dict[str, float] = {}
                cand_sends: Set[str] = {
                    sb for (bn, sb) in bus_block_send.keys() if bn == b_name
                } | {
                    sb for (bn, sb) in last_bus_send.keys() if bn == b_name
                }
                sp = self._bus_send_parent.get(b_name)
                if sp:
                    cand_sends.add(sp)
                for sb in sorted(cand_sends):
                    entries = bus_block_send.get((b_name, sb))
                    if entries:
                        tot_w = sum(w for w, _ in entries)
                        val = sum(w * s for w, s in entries) / tot_w if tot_w > 0.0 else entries[-1][1]
                        last_bus_send[(b_name, sb)] = val
                        out_targets[sb] = val
                    elif (b_name, sb) in last_bus_send:
                        out_targets[sb] = last_bus_send[(b_name, sb)]
                    elif sb == sp:
                        sp_lvl = self._bus_send_levels.get(sb)
                        if sp_lvl is not None:
                            out_targets[sb] = sp_lvl
                return out_targets

            if not stems_active:
                if (
                    not self._fx_nodes
                    and not self._bus_amp_envs
                    and not self._bus_parents
                    and not self._bus_parent_bus
                    and not self._bus_send_parent
                    and not any(getattr(v, "send", None) is not None for v in active)
                ):
                    if not active:
                        if out_frames > 0:
                            if on_progress:
                                current_rendered_sec = min(rendered_total_sec, max(0.0, (block_end - from_frame) / sr))
                                pct = min(100.0, (current_rendered_sec / rendered_total_sec) * 100.0) if rendered_total_sec > 0 else 100.0
                                on_progress(pct, current_rendered_sec, rendered_total_sec)
                            if track_sections:
                                _track_telemetry(block_zero_l[:out_frames], block_zero_r[:out_frames], out_frames, block_start + slice_start, [])
                            elif pre_corr_acc is not None:
                                pre_corr_acc.feed_zeros(out_frames)
                            if len(all_thread_stems) == 1:
                                _update_thread_stats_zero(all_thread_stems[0], out_frames)
                            yield (
                                full_zero_master_pcm
                                if out_frames == block_frames
                                else (b"\x00" * (out_frames * bytes_per_master_frame))
                            )
                        continue
                    buf_l, buf_r = _new_buffers(frames)
                    voices_in_block = list(active)
                    for voice in active:
                        voice.mix_into(buf_l, buf_r, block_start)
                    active = [v for v in active if not v.done]
                    if out_frames > 0:
                        if gain != 1.0:
                            _scale_buffer(buf_l, buf_r, gain, frames)
                        _apply_tail_fade(buf_l, buf_r, block_start, frames)
                        if slice_start > 0 or slice_end < frames:
                            out_l = buf_l[slice_start:slice_end]
                            out_r = buf_r[slice_start:slice_end]
                        else:
                            out_l, out_r = buf_l, buf_r
                        if on_progress:
                            current_rendered_sec = min(rendered_total_sec, max(0.0, (block_end - from_frame) / sr))
                            pct = min(100.0, (current_rendered_sec / rendered_total_sec) * 100.0) if rendered_total_sec > 0 else 100.0
                            on_progress(pct, current_rendered_sec, rendered_total_sec)
                        abs_out_start = block_start + slice_start
                        _track_telemetry(out_l, out_r, out_frames, abs_out_start, voices_in_block)
                        if len(all_thread_stems) == 1:
                            _update_thread_stats(all_thread_stems[0], out_l, out_r, out_frames)
                        yield (
                            _encode_frames_mono(
                                out_l,
                                out_r,
                                out_frames,
                                audio_fmt,
                                seed=dither_seed,
                                stream_tag=master_stream_tag,
                                abs_frame_start=abs_out_start,
                            )
                            if out_channels == 1
                            else _encode_frames_stereo(
                                out_l,
                                out_r,
                                out_frames,
                                audio_fmt,
                                seed=dither_seed,
                                stream_tag=master_stream_tag,
                                abs_frame_start=abs_out_start,
                            )
                        )
                    continue

                fx_in_buffers: Dict[str, Tuple[Any, Any]] = {}

                def _get_fx_buf_single(fid: str) -> Tuple[Any, Any]:
                    buf = fx_in_buffers.get(fid)
                    if buf is None:
                        buf = _new_buffers(frames)
                        fx_in_buffers[fid] = buf
                    return buf

                active_bus_fx_ids = (
                    {fid for fid in bus_fx_ids_all if _is_fx_active(fid)}
                    if bus_fx_ids_all
                    else set()
                )
                global_fid = (
                    next((fid for fid in global_fx_ids_all if _is_fx_active(fid)), None)
                    if global_fx_ids_all
                    else None
                )
                master_l, master_r = _new_buffers(frames)
                single_scratch: Optional[Tuple[Any, Any]] = None
                single_bus_scratch: Optional[Tuple[Any, Any]] = None

                def _route_send_tap_single(
                    s_bus: str,
                    src_l: Any,
                    src_r: Any,
                    eff_send: float,
                    from_bus: Optional[str] = None,
                ) -> None:
                    send_scale = eff_send * self._bus_gains.get(s_bus, 1.0)
                    if from_bus:
                        send_scale *= self._direct_send_tap_gain(s_bus, from_bus)
                    s_entry_fid = self._find_bus_entry_fx(s_bus, active_bus_fx_ids)
                    if s_entry_fid:
                        dst_l, dst_r = _get_fx_buf_single(s_entry_fid)
                        _accumulate_scaled(dst_l, dst_r, src_l, src_r, send_scale, frames)
                    else:
                        sl_b, sr_b = _new_buffers(frames)
                        _accumulate_scaled(sl_b, sr_b, src_l, src_r, send_scale, frames)
                        if s_bus in self._bus_amp_envs:
                            _apply_bus_amp_env(sl_b, sr_b, self._bus_amp_envs[s_bus], block_start, frames)
                        s_parent_fid = self._bus_parents.get(s_bus)
                        s_next_fid = (
                            s_parent_fid
                            if (s_parent_fid and _is_fx_active(s_parent_fid))
                            else None
                        )
                        _route_bus_exit_single(s_bus, sl_b, sr_b, s_next_fid, owns_buf=True)

                def _route_bus_exit_single(
                    b_start: str,
                    cur_l: Any,
                    cur_r: Any,
                    next_fid: Optional[str],
                    from_fid: Optional[str] = None,
                    send_bus: Optional[str] = None,
                    send_override: Optional[float] = None,
                    send_targets: Optional[Dict[str, float]] = None,
                    owns_buf: bool = False,
                ) -> None:
                    nonlocal single_bus_scratch
                    curr_b = b_start
                    visited_b: Set[str] = {curr_b}
                    visited_send: Set[str] = set()
                    pending_sends: Dict[str, float] = dict(send_targets) if send_targets else {}
                    if send_bus and send_bus not in pending_sends:
                        init_eff = send_override if send_override is not None else self._bus_send_levels.get(send_bus)
                        if init_eff is not None:
                            pending_sends[send_bus] = init_eff
                    while True:
                        p_bus = self._bus_parent_bus.get(curr_b)
                        sp_curr = self._bus_send_parent.get(curr_b)
                        if sp_curr and sp_curr not in visited_send and sp_curr not in pending_sends:
                            sp_eff = (
                                send_override
                                if (curr_b == b_start and send_override is not None and not send_bus)
                                else self._bus_send_levels.get(sp_curr)
                            )
                            if sp_eff is not None:
                                pending_sends[sp_curr] = sp_eff
                        for sb_k, es_v in list(pending_sends.items()):
                            if sb_k in visited_send:
                                del pending_sends[sb_k]
                                continue
                            if self._can_tap_send_before_parent(p_bus, sb_k):
                                del pending_sends[sb_k]
                                visited_send.add(sb_k)
                                _route_send_tap_single(sb_k, cur_l, cur_r, es_v)
                        if not p_bus or p_bus in visited_b:
                            break
                        visited_b.add(p_bus)
                        p_send = self._bus_send_levels.get(p_bus)
                        p_gain = self._bus_gains.get(p_bus, 1.0)
                        p_entry_fid = self._find_bus_entry_fx(p_bus, active_bus_fx_ids)
                        if p_send is not None:
                            if p_bus not in visited_send:
                                visited_send.add(p_bus)
                                eff_send_p = pending_sends.pop(
                                    p_bus,
                                    send_override if send_override is not None else p_send,
                                )
                                _route_send_tap_single(p_bus, cur_l, cur_r, eff_send_p)
                            curr_b = p_bus
                            continue

                        if p_gain != 1.0:
                            if not owns_buf:
                                if single_bus_scratch is None:
                                    single_bus_scratch = _new_buffers(frames)
                                else:
                                    single_bus_scratch[0].fill(0.0)
                                    single_bus_scratch[1].fill(0.0)
                                nl, nr = single_bus_scratch
                                _accumulate_scaled(nl, nr, cur_l, cur_r, p_gain, frames)
                                cur_l, cur_r = nl, nr
                                owns_buf = True
                            else:
                                _scale_buffer(cur_l, cur_r, p_gain, frames)
                        if p_entry_fid or self._fx_is_in_bus(next_fid, p_bus):
                            ext_sends_p = self._external_send_buses_for(p_bus)
                            if pending_sends or ext_sends_p:
                                w_rms = math.sqrt(float(np.sum(cur_l[:frames] * cur_l[:frames]) + np.sum(cur_r[:frames] * cur_r[:frames])))
                                for sb_k, es_v in pending_sends.items():
                                    _record_bus_send(p_bus, sb_k, w_rms, es_v)
                                if w_rms > 0.0:
                                    sp_p = self._bus_send_parent.get(p_bus)
                                    for sb_ext in ext_sends_p:
                                        if sb_ext not in pending_sends and sb_ext != sp_p:
                                            _record_bus_send(p_bus, sb_ext, w_rms, 0.0)
                            if not next_fid:
                                next_fid = p_entry_fid
                            break
                        if p_bus in self._bus_amp_envs:
                            if not owns_buf:
                                if single_bus_scratch is None:
                                    single_bus_scratch = _new_buffers(frames)
                                else:
                                    single_bus_scratch[0].fill(0.0)
                                    single_bus_scratch[1].fill(0.0)
                                nl, nr = single_bus_scratch
                                _accumulate(nl, nr, cur_l, cur_r, frames)
                                cur_l, cur_r = nl, nr
                                owns_buf = True
                            _apply_bus_amp_env(cur_l, cur_r, self._bus_amp_envs[p_bus], block_start, frames)
                        if not next_fid:
                            p_parent_fid = self._bus_parents.get(p_bus)
                            if p_parent_fid and _is_fx_active(p_parent_fid):
                                next_fid = p_parent_fid
                        curr_b = p_bus

                    if next_fid:
                        pl, pr = _get_fx_buf_single(next_fid)
                        _accumulate(pl, pr, cur_l, cur_r, frames)
                    elif global_fid is not None and from_fid != global_fid:
                        pl, pr = _get_fx_buf_single(global_fid)
                        _accumulate(pl, pr, cur_l, cur_r, frames)
                    else:
                        _accumulate(master_l, master_r, cur_l, cur_r, frames)

                voices_in_block = list(active)
                for voice in active:
                    fid = voice.fx_id
                    b_name = getattr(voice, "insert_bus", None)
                    send_bus = getattr(voice, "send_bus", None)
                    send_val = getattr(voice, "send", None)
                    fid_active = _is_fx_active(fid)

                    if b_name:
                        b_in_send = bool(
                            send_bus
                            and send_bus != b_name
                            and not self._bus_is_structural_descendant_of(send_bus, b_name)
                        )
                        bus_entry_fid = self._find_bus_entry_fx(b_name, active_bus_fx_ids)
                        v_in_bus_fx = bool(
                            fid
                            and fid_active
                            and (
                                (bus_entry_fid and fid != bus_entry_fid and self._fx_is_descendant_of(fid, bus_entry_fid))
                                or self._fx_is_in_bus(fid, b_name)
                            )
                        )
                        if bus_entry_fid or v_in_bus_fx:
                            entry_fid = fid if v_in_bus_fx else bus_entry_fid
                            dst_l, dst_r = _get_fx_buf_single(entry_fid)
                            if send_val is not None and send_bus:
                                if single_scratch is None:
                                    single_scratch = _new_buffers(frames)
                                else:
                                    single_scratch[0].fill(0.0)
                                    single_scratch[1].fill(0.0)
                                vl, vr = single_scratch
                                voice.mix_into(vl, vr, block_start)
                                _accumulate(dst_l, dst_r, vl, vr, frames)
                                if b_in_send:
                                    w_rms = math.sqrt(float(np.sum(vl[:frames] * vl[:frames]) + np.sum(vr[:frames] * vr[:frames])))
                                    _record_bus_send(b_name, str(send_bus), w_rms, send_val)
                                else:
                                    _route_send_tap_single(str(send_bus), vl, vr, send_val, from_bus=str(b_name))
                            else:
                                voice.mix_into(dst_l, dst_r, block_start)
                        else:
                            if single_scratch is None:
                                single_scratch = _new_buffers(frames)
                            else:
                                single_scratch[0].fill(0.0)
                                single_scratch[1].fill(0.0)
                            vl, vr = single_scratch
                            voice.mix_into(vl, vr, block_start)
                            if send_val is not None and send_bus and not b_in_send:
                                _route_send_tap_single(str(send_bus), vl, vr, send_val, from_bus=str(b_name))
                            if b_name in self._bus_amp_envs:
                                _apply_bus_amp_env(vl, vr, self._bus_amp_envs[b_name], block_start, frames)
                            bus_parent_fid = self._bus_parents.get(b_name)
                            next_fid = (
                                fid
                                if (fid and fid_active)
                                else (
                                    bus_parent_fid
                                    if (bus_parent_fid and _is_fx_active(bus_parent_fid))
                                    else None
                                )
                            )
                            _route_bus_exit_single(
                                str(b_name),
                                vl,
                                vr,
                                next_fid,
                                send_bus=send_bus if b_in_send else None,
                                send_override=send_val if b_in_send else None,
                            )
                    elif send_val is not None and send_bus:
                        if single_scratch is None:
                            single_scratch = _new_buffers(frames)
                        else:
                            single_scratch[0].fill(0.0)
                            single_scratch[1].fill(0.0)
                        vl, vr = single_scratch
                        voice.mix_into(vl, vr, block_start)

                        if fid and fid_active:
                            dst_l, dst_r = _get_fx_buf_single(fid)
                            _accumulate(dst_l, dst_r, vl, vr, frames)
                        elif global_fid:
                            dst_l, dst_r = _get_fx_buf_single(global_fid)
                            _accumulate(dst_l, dst_r, vl, vr, frames)
                        else:
                            _accumulate(master_l, master_r, vl, vr, frames)

                        _route_send_tap_single(str(send_bus), vl, vr, send_val)
                    else:
                        if fid and fid_active:
                            vl, vr = _get_fx_buf_single(fid)
                            voice.mix_into(vl, vr, block_start)
                        elif global_fid:
                            vl, vr = _get_fx_buf_single(global_fid)
                            voice.mix_into(vl, vr, block_start)
                        else:
                            voice.mix_into(master_l, master_r, block_start)

                active_master_fids: Set[str] = set(fx_in_buffers.keys())
                if ringing_fx_ids:
                    for r_fid in list(ringing_fx_ids):
                        if _is_fx_active(r_fid):
                            active_master_fids.add(r_fid)
                        elif r_fid in fx_bounds and fx_bounds[r_fid][1] < block_start:
                            ringing_fx_ids.discard(r_fid)
                if active_master_fids:
                    stack_m = list(active_master_fids)
                    while stack_m:
                        curr_id = stack_m.pop()
                        for d_fid in self._downstream_fx_ids(curr_id, active_bus_fx_ids):
                            if _is_fx_active(d_fid) and d_fid not in active_master_fids:
                                active_master_fids.add(d_fid)
                                stack_m.append(d_fid)
                    if global_fid is not None:
                        active_master_fids.add(global_fid)

                    zero_l = block_zero_l[:frames]
                    zero_r = block_zero_r[:frames]
                    sorted_fx = self._sort_fx_depth_desc(active_master_fids)
                    comp_runs: List[Tuple[str, Any, Any]] = []
                    for fid in sorted_fx:
                        node = self._fx_nodes[fid]
                        proc = self._fx_processors[fid]
                        had_in = fid in fx_in_buffers
                        if not had_in and getattr(proc, "_settled", False):
                            ringing_fx_ids.discard(fid)
                            continue
                        if getattr(proc, "_last_frame", None) is not None and block_start > proc._last_frame:
                            proc.advance_frames(block_start - proc._last_frame)
                        proc._last_frame = block_start + frames
                        if hasattr(proc, "_current_frame"):
                            proc._current_frame = block_start
                        in_l, in_r = fx_in_buffers[fid] if had_in else (zero_l, zero_r)
                        b_end_f = fx_bounds[fid][1] if fid in fx_bounds else block_end
                        eff_f = (b_end_f + 1 - block_start) if (b_end_f + 1 < block_end) else frames
                        if eff_f < frames and not (
                            had_in and eff_f > 0 and (np.any(in_l[eff_f:frames]) or np.any(in_r[eff_f:frames]))
                        ):
                            if eff_f <= 0:
                                if not (had_in and (np.any(in_l[:frames]) or np.any(in_r[:frames]))):
                                    ringing_fx_ids.discard(fid)
                                    continue
                                out_l, out_r = proc.process(in_l, in_r, frames)
                                settled_now = bool(getattr(proc, "_settled", False))
                            else:
                                p_l, p_r = proc.process(in_l[:eff_f], in_r[:eff_f], eff_f)
                                out_l, out_r = _new_buffers(frames)
                                out_l[:eff_f] = p_l
                                out_r[:eff_f] = p_r
                                proc._last_frame = block_start + eff_f
                                settled_now = True
                        else:
                            out_l, out_r = proc.process(in_l, in_r, frames)
                            settled_now = bool(getattr(proc, "_settled", False))
                        if out_frames > 0 and hasattr(proc, "get_block_gr_stats"):
                            comp_runs.append((fid, proc, node))
                        if out_frames > 0 and hasattr(proc, "get_block_distortion_stats"):
                            _record_distortion_fx(proc, node, block_start, slice_start, slice_end)
                        if settled_now:
                            ringing_fx_ids.discard(fid)
                        else:
                            ringing_fx_ids.add(fid)
                        if not had_in and not (np.any(out_l) or np.any(out_r)):
                            continue
                        b_name = self._node_bus(node)
                        parent_node = (
                            self._fx_nodes.get(node.parent_id)
                            if (node.parent_id and node.parent_id in self._fx_nodes)
                            else None
                        )
                        parent_bus = self._node_bus(parent_node)
                        is_bus_exit = bool(b_name) and (parent_bus != b_name)
                        if is_bus_exit:
                            if b_name in self._bus_amp_envs:
                                _apply_bus_amp_env(out_l, out_r, self._bus_amp_envs[b_name], block_start, frames)
                            next_fid = node.parent_id if (node.parent_id and _is_fx_active(node.parent_id)) else None
                            b_send_targets = _resolve_bus_send_targets(str(b_name))
                            _route_bus_exit_single(
                                str(b_name),
                                out_l,
                                out_r,
                                next_fid,
                                from_fid=fid,
                                send_targets=b_send_targets,
                            )
                        elif node.parent_id and _is_fx_active(node.parent_id):
                            pl, pr = _get_fx_buf_single(node.parent_id)
                            _accumulate(pl, pr, out_l, out_r, frames)
                        elif global_fid is not None and fid != global_fid:
                            pl, pr = _get_fx_buf_single(global_fid)
                            _accumulate(pl, pr, out_l, out_r, frames)
                        else:
                            _accumulate(master_l, master_r, out_l, out_r, frames)
                    if comp_runs:
                        _record_block_compressor_gr(
                            comp_runs,
                            sorted_fx,
                            active_master_fids,
                            active_bus_fx_ids,
                            global_fid,
                            block_start,
                            slice_start,
                            slice_end,
                        )

                active = [v for v in active if not v.done]
                if out_frames > 0:
                    if gain != 1.0:
                        _scale_buffer(master_l, master_r, gain, frames)
                    _apply_tail_fade(master_l, master_r, block_start, frames)
                    if slice_start > 0 or slice_end < frames:
                        out_l = master_l[slice_start:slice_end]
                        out_r = master_r[slice_start:slice_end]
                    else:
                        out_l, out_r = master_l, master_r

                    if on_progress:
                        current_rendered_sec = min(rendered_total_sec, max(0.0, (block_end - from_frame) / sr))
                        pct = min(100.0, (current_rendered_sec / rendered_total_sec) * 100.0) if rendered_total_sec > 0 else 100.0
                        on_progress(pct, current_rendered_sec, rendered_total_sec)
                    abs_out_start = block_start + slice_start
                    _track_telemetry(out_l, out_r, out_frames, abs_out_start, voices_in_block)
                    if len(all_thread_stems) == 1:
                        _update_thread_stats(all_thread_stems[0], out_l, out_r, out_frames)
                    yield (
                        _encode_frames_mono(
                            out_l,
                            out_r,
                            out_frames,
                            audio_fmt,
                            seed=dither_seed,
                            stream_tag=master_stream_tag,
                            abs_frame_start=abs_out_start,
                        )
                        if out_channels == 1
                        else _encode_frames_stereo(
                            out_l,
                            out_r,
                            out_frames,
                            audio_fmt,
                            seed=dither_seed,
                            stream_tag=master_stream_tag,
                            abs_frame_start=abs_out_start,
                        )
                    )
                continue

            # Stems active: process stems and master in single pass with lazy buffer allocation
            zero_l = block_zero_l[:frames]
            zero_r = block_zero_r[:frames]
            stem_master: Dict[str, Tuple[Any, Any]] = {}
            master_l, master_r = _new_buffers(frames)
            scratch_buf: Optional[Tuple[Any, Any]] = None
            scratch_bus_buf: Optional[Tuple[Any, Any]] = None

            def _get_stem_buf(s: str) -> Tuple[Any, Any]:
                buf = stem_master.get(s)
                if buf is None:
                    buf = _new_buffers(frames)
                    stem_master[s] = buf
                return buf

            def _get_scratch_buf() -> Tuple[Any, Any]:
                nonlocal scratch_buf
                if scratch_buf is None:
                    scratch_buf = _new_buffers(frames)
                else:
                    scratch_buf[0].fill(0.0)
                    scratch_buf[1].fill(0.0)
                return scratch_buf

            def _get_scratch_bus_buf() -> Tuple[Any, Any]:
                nonlocal scratch_bus_buf
                if scratch_bus_buf is None:
                    scratch_bus_buf = _new_buffers(frames)
                else:
                    scratch_bus_buf[0].fill(0.0)
                    scratch_bus_buf[1].fill(0.0)
                return scratch_bus_buf

            active_bus_fx_ids = (
                {fid for fid in bus_fx_ids_all if _is_fx_active(fid)}
                if bus_fx_ids_all
                else set()
            )
            global_fid = (
                next((fid for fid in global_fx_ids_all if fid in track_fx_ids_all and _is_fx_active(fid)), None)
                if global_fx_ids_all
                else None
            )

            fx_in_buffers = {}

            def _get_fx_buf(fid: str) -> Tuple[Any, Any]:
                buf = fx_in_buffers.get(fid)
                if buf is None:
                    buf = _new_buffers(frames)
                    fx_in_buffers[fid] = buf
                return buf

            stem_fx_in: Dict[str, Dict[str, Tuple[Any, Any]]] = {s: {} for s in internal_stems}

            def _get_stem_fx_buf(s: str, fid: str) -> Tuple[Any, Any]:
                s_dict = stem_fx_in[s]
                buf = s_dict.get(fid)
                if buf is None:
                    buf = _new_buffers(frames)
                    s_dict[fid] = buf
                return buf

            def _nearest_insert_fx(fid: Optional[str], from_fid: Optional[str] = None) -> Optional[str]:
                curr = fid
                visited: Set[str] = set()
                while curr and curr in self._fx_nodes and curr not in visited:
                    if curr in insert_fx_ids_all and _is_fx_active(curr):
                        return curr
                    visited.add(curr)
                    curr = self._fx_nodes[curr].parent_id
                if global_fid is not None and from_fid != global_fid:
                    return global_fid
                return None

            def _route_to_stem_only(t_stem: str, insert_fid: Optional[str], vl: Any, vr: Any) -> None:
                if t_stem not in internal_stems_set:
                    return
                if insert_fid and insert_fid in stem_fx_proc.get(t_stem, ()):
                    dst_l, dst_r = _get_stem_fx_buf(t_stem, insert_fid)
                    _accumulate(dst_l, dst_r, vl, vr, frames)
                else:
                    sm_l, sm_r = _get_stem_buf(t_stem)
                    _accumulate(sm_l, sm_r, vl, vr, frames)

            def _route_send_tap(
                s_bus: str,
                src_l: Any,
                src_r: Any,
                eff_send: float,
                from_bus: Optional[str] = None,
            ) -> None:
                send_scale = eff_send * self._bus_gains.get(s_bus, 1.0)
                if from_bus:
                    send_scale *= self._direct_send_tap_gain(s_bus, from_bus)
                s_entry_fid = self._find_bus_entry_fx(s_bus, active_bus_fx_ids)
                if s_entry_fid:
                    dst_l, dst_r = _get_fx_buf(s_entry_fid)
                    _accumulate_scaled(dst_l, dst_r, src_l, src_r, send_scale, frames)
                else:
                    sl_b, sr_b = _new_buffers(frames)
                    _accumulate_scaled(sl_b, sr_b, src_l, src_r, send_scale, frames)
                    if s_bus in self._bus_amp_envs:
                        _apply_bus_amp_env(sl_b, sr_b, self._bus_amp_envs[s_bus], block_start, frames)
                    s_stem = f"stem_{s_bus}"
                    s_parent_fid = self._bus_parents.get(s_bus)
                    s_next_fid = (
                        s_parent_fid
                        if (s_parent_fid and _is_fx_active(s_parent_fid))
                        else None
                    )
                    _route_bus_exit(
                        s_bus,
                        sl_b,
                        sr_b,
                        s_next_fid,
                        owner_stem=s_stem if s_stem in internal_stems_set else None,
                        owns_buf=True,
                    )

            def _route_bus_exit(
                b_start: str,
                cur_l: Any,
                cur_r: Any,
                next_fid: Optional[str],
                from_fid: Optional[str] = None,
                send_bus: Optional[str] = None,
                send_override: Optional[float] = None,
                send_targets: Optional[Dict[str, float]] = None,
                owner_stem: Optional[str] = None,
                owns_buf: bool = False,
            ) -> None:
                curr_b = b_start
                visited_b: Set[str] = {curr_b}
                visited_send: Set[str] = set()
                pending_sends: Dict[str, float] = dict(send_targets) if send_targets else {}
                if send_bus and send_bus not in pending_sends:
                    init_eff = send_override if send_override is not None else self._bus_send_levels.get(send_bus)
                    if init_eff is not None:
                        pending_sends[send_bus] = init_eff
                exit_stems: List[str] = []
                if owner_stem is not None and owner_stem in internal_stems_set:
                    exit_stems.append(owner_stem)
                if b_start not in send_bus_names:
                    b_start_stem = f"stem_{b_start}"
                    if b_start_stem in internal_stems_set:
                        bs_l, bs_r = _get_stem_buf(b_start_stem)
                        _accumulate(bs_l, bs_r, cur_l, cur_r, frames)
                while True:
                    p_bus = self._bus_parent_bus.get(curr_b)
                    sp_curr = self._bus_send_parent.get(curr_b)
                    if sp_curr and sp_curr not in visited_send and sp_curr not in pending_sends:
                        sp_eff = (
                            send_override
                            if (curr_b == b_start and send_override is not None and not send_bus)
                            else self._bus_send_levels.get(sp_curr)
                        )
                        if sp_eff is not None:
                            pending_sends[sp_curr] = sp_eff
                    for sb_k, es_v in list(pending_sends.items()):
                        if sb_k in visited_send:
                            del pending_sends[sb_k]
                            continue
                        if self._can_tap_send_before_parent(p_bus, sb_k):
                            del pending_sends[sb_k]
                            visited_send.add(sb_k)
                            _route_send_tap(sb_k, cur_l, cur_r, es_v)
                    if not p_bus or p_bus in visited_b:
                        break
                    visited_b.add(p_bus)
                    p_send = self._bus_send_levels.get(p_bus)
                    p_gain = self._bus_gains.get(p_bus, 1.0)
                    p_entry_fid = self._find_bus_entry_fx(p_bus, active_bus_fx_ids)
                    if p_send is not None:
                        if p_bus not in visited_send:
                            visited_send.add(p_bus)
                            eff_send_p = pending_sends.pop(
                                p_bus,
                                send_override if send_override is not None else p_send,
                            )
                            _route_send_tap(p_bus, cur_l, cur_r, eff_send_p)
                        curr_b = p_bus
                        continue

                    if p_gain != 1.0:
                        if not owns_buf:
                            nl, nr = _get_scratch_bus_buf()
                            _accumulate_scaled(nl, nr, cur_l, cur_r, p_gain, frames)
                            cur_l, cur_r = nl, nr
                            owns_buf = True
                        else:
                            _scale_buffer(cur_l, cur_r, p_gain, frames)
                    if p_entry_fid or self._fx_is_in_bus(next_fid, p_bus):
                        ext_sends_p = self._external_send_buses_for(p_bus)
                        if pending_sends or ext_sends_p:
                            w_rms = math.sqrt(float(np.sum(cur_l[:frames] * cur_l[:frames]) + np.sum(cur_r[:frames] * cur_r[:frames])))
                            for sb_k, es_v in pending_sends.items():
                                _record_bus_send(p_bus, sb_k, w_rms, es_v)
                            if w_rms > 0.0:
                                sp_p = self._bus_send_parent.get(p_bus)
                                for sb_ext in ext_sends_p:
                                    if sb_ext not in pending_sends and sb_ext != sp_p:
                                        _record_bus_send(p_bus, sb_ext, w_rms, 0.0)
                        if not next_fid:
                            next_fid = p_entry_fid
                        break
                    if p_bus in self._bus_amp_envs:
                        if not owns_buf:
                            nl, nr = _get_scratch_bus_buf()
                            _accumulate(nl, nr, cur_l, cur_r, frames)
                            cur_l, cur_r = nl, nr
                            owns_buf = True
                        _apply_bus_amp_env(cur_l, cur_r, self._bus_amp_envs[p_bus], block_start, frames)
                    p_stem = f"stem_{p_bus}"
                    if p_stem in internal_stems_set and p_bus not in send_bus_names:
                        ps_l, ps_r = _get_stem_buf(p_stem)
                        _accumulate(ps_l, ps_r, cur_l, cur_r, frames)
                    if not next_fid:
                        p_parent_fid = self._bus_parents.get(p_bus)
                        if p_parent_fid and _is_fx_active(p_parent_fid):
                            next_fid = p_parent_fid
                    curr_b = p_bus

                eff_next_fid = (
                    next_fid
                    if next_fid
                    else (global_fid if (global_fid is not None and from_fid != global_fid) else None)
                )
                if eff_next_fid is not None:
                    pl, pr = _get_fx_buf(eff_next_fid)
                    _accumulate(pl, pr, cur_l, cur_r, frames)
                else:
                    _accumulate(master_l, master_r, cur_l, cur_r, frames)

                if exit_stems:
                    if eff_next_fid is not None:
                        eff_insert_next = _nearest_insert_fx(eff_next_fid)
                        if eff_insert_next is not None:
                            excl_next = exclusive_stem_for_fx.get(eff_insert_next)
                            for st in exit_stems:
                                if excl_next != st:
                                    _route_to_stem_only(st, eff_insert_next, cur_l, cur_r)
                        else:
                            for st in exit_stems:
                                sm_l, sm_r = _get_stem_buf(st)
                                _accumulate(sm_l, sm_r, cur_l, cur_r, frames)
                    else:
                        for st in exit_stems:
                            sm_l, sm_r = _get_stem_buf(st)
                            _accumulate(sm_l, sm_r, cur_l, cur_r, frames)

            subgroup_groups: Dict[Tuple[str, str, Optional[str], Optional[str], Optional[float]], Tuple[Any, Any]] = {}
            voices_in_block = list(active)
            for voice in active:
                t_stem = voice.source or "main"
                b_name = getattr(voice, "insert_bus", None)
                send_bus = getattr(voice, "send_bus", None)
                send_val = getattr(voice, "send", None)
                master_fid = voice.fx_id if _is_fx_active(voice.fx_id) else global_fid
                insert_fid = _nearest_insert_fx(voice.fx_id)

                if b_name:
                    # Subgroup: accumulate voices sharing (t_stem, b_name, voice.fx_id, send_bus, send_val) before routing
                    g_key = (t_stem, b_name, voice.fx_id, send_bus, send_val)
                    grp_buf = subgroup_groups.get(g_key)
                    if grp_buf is None:
                        grp_buf = _new_buffers(frames)
                        subgroup_groups[g_key] = grp_buf
                    voice.mix_into(grp_buf[0], grp_buf[1], block_start)
                elif send_val is not None and send_bus:
                    # Aux send without insert bus
                    vl, vr = _get_scratch_buf()
                    voice.mix_into(vl, vr, block_start)

                    # 1a. Master dry path
                    if master_fid:
                        dst_l, dst_r = _get_fx_buf(master_fid)
                        _accumulate(dst_l, dst_r, vl, vr, frames)
                    else:
                        _accumulate(master_l, master_r, vl, vr, frames)

                    # 1b. Thread stem dry path
                    if not (master_fid and exclusive_stem_for_fx.get(master_fid) == t_stem):
                        _route_to_stem_only(t_stem, insert_fid, vl, vr)

                    # 2. Wet send path into send_bus
                    _route_send_tap(str(send_bus), vl, vr, send_val)
                else:
                    # Normal track event (no bus)
                    if master_fid and exclusive_stem_for_fx.get(master_fid) == t_stem:
                        dst_l, dst_r = _get_fx_buf(master_fid)
                        voice.mix_into(dst_l, dst_r, block_start)
                    else:
                        vl, vr = _get_scratch_buf()
                        voice.mix_into(vl, vr, block_start)
                        if master_fid:
                            dst_l, dst_r = _get_fx_buf(master_fid)
                            _accumulate(dst_l, dst_r, vl, vr, frames)
                        else:
                            _accumulate(master_l, master_r, vl, vr, frames)
                        _route_to_stem_only(t_stem, insert_fid, vl, vr)

            # Route grouped subgroup voices once per (t_stem, b_name, raw_v_fid, send_bus, send_val)
            for (t_stem, b_name, raw_v_fid, send_bus, send_val), (vl, vr) in subgroup_groups.items():
                b_in_send = bool(
                    send_bus
                    and send_bus != b_name
                    and not self._bus_is_structural_descendant_of(send_bus, b_name)
                )
                bus_entry_fid = self._find_bus_entry_fx(b_name, active_bus_fx_ids)
                raw_v_active = _is_fx_active(raw_v_fid)
                v_in_bus_fx = bool(
                    raw_v_fid
                    and raw_v_active
                    and (
                        (bus_entry_fid and raw_v_fid != bus_entry_fid and self._fx_is_descendant_of(raw_v_fid, bus_entry_fid))
                        or self._fx_is_in_bus(raw_v_fid, b_name)
                    )
                )
                if bus_entry_fid or v_in_bus_fx:
                    # Into inner FX (if nested inside bus) or bus FX input (un-cut, since bus amp env applies after bus FX)
                    entry_fid = raw_v_fid if v_in_bus_fx else bus_entry_fid
                    dst_l, dst_r = _get_fx_buf(entry_fid)
                    _accumulate(dst_l, dst_r, vl, vr, frames)

                    if send_val is not None and send_bus:
                        if b_in_send:
                            w_rms = math.sqrt(float(np.sum(vl[:frames] * vl[:frames]) + np.sum(vr[:frames] * vr[:frames])))
                            _record_bus_send(b_name, str(send_bus), w_rms, send_val)
                        else:
                            _route_send_tap(str(send_bus), vl, vr, send_val, from_bus=str(b_name))

                    if (
                        t_stem in internal_stems_set
                        and b_name not in send_bus_names
                        and bus_anc_gain.get(b_name, 1.0) != 0.0
                        and exclusive_stem_for_fx.get(entry_fid) != t_stem
                    ):
                        _route_to_stem_only(t_stem, _nearest_insert_fx(entry_fid), vl, vr)
                else:
                    # Subgroup without bus FX
                    if send_val is not None and send_bus and not b_in_send:
                        _route_send_tap(str(send_bus), vl, vr, send_val, from_bus=str(b_name))
                    if b_name in self._bus_amp_envs:
                        _apply_bus_amp_env(vl, vr, self._bus_amp_envs[b_name], block_start, frames)
                    bus_parent_fid = self._bus_parents.get(b_name)
                    next_fid = (
                        raw_v_fid
                        if (raw_v_fid and raw_v_active)
                        else (
                            bus_parent_fid
                            if (bus_parent_fid and _is_fx_active(bus_parent_fid))
                            else None
                        )
                    )
                    _route_bus_exit(
                        str(b_name),
                        vl,
                        vr,
                        next_fid,
                        send_bus=send_bus if b_in_send else None,
                        send_override=send_val if b_in_send else None,
                        owner_stem=(
                            t_stem
                            if (
                                t_stem in internal_stems_set
                                and b_name not in send_bus_names
                                and bus_anc_gain.get(b_name, 1.0) != 0.0
                            )
                            else None
                        ),
                    )

            # 1. Process Master FX graph (single-instance track FX and bus FX in unified topological depth order)
            active_master_fids = set(fx_in_buffers.keys())
            if ringing_fx_ids:
                for r_fid in list(ringing_fx_ids):
                    if _is_fx_active(r_fid):
                        active_master_fids.add(r_fid)
                    elif r_fid in fx_bounds and fx_bounds[r_fid][1] < block_start:
                        ringing_fx_ids.discard(r_fid)
            if active_master_fids:
                stack_m = list(active_master_fids)
                while stack_m:
                    curr_id = stack_m.pop()
                    for d_fid in self._downstream_fx_ids(curr_id, active_bus_fx_ids):
                        if _is_fx_active(d_fid) and d_fid not in active_master_fids:
                            active_master_fids.add(d_fid)
                            stack_m.append(d_fid)
                if global_fid is not None:
                    active_master_fids.add(global_fid)

                sorted_fx = self._sort_fx_depth_desc(active_master_fids)
                comp_runs_stems: List[Tuple[str, Any, Any]] = []
                for fid in sorted_fx:
                    node = self._fx_nodes[fid]
                    proc = self._fx_processors[fid]
                    had_in = fid in fx_in_buffers
                    if not had_in and getattr(proc, "_settled", False):
                        ringing_fx_ids.discard(fid)
                        continue
                    if getattr(proc, "_last_frame", None) is not None and block_start > proc._last_frame:
                        proc.advance_frames(block_start - proc._last_frame)
                    proc._last_frame = block_start + frames
                    if hasattr(proc, "_current_frame"):
                        proc._current_frame = block_start
                    in_l, in_r = fx_in_buffers[fid] if had_in else (zero_l, zero_r)
                    b_end_f = fx_bounds[fid][1] if fid in fx_bounds else block_end
                    eff_f = (b_end_f + 1 - block_start) if (b_end_f + 1 < block_end) else frames
                    if eff_f < frames and not (
                        had_in and eff_f > 0 and (np.any(in_l[eff_f:frames]) or np.any(in_r[eff_f:frames]))
                    ):
                        if eff_f <= 0:
                            if not (had_in and (np.any(in_l[:frames]) or np.any(in_r[:frames]))):
                                ringing_fx_ids.discard(fid)
                                continue
                            out_l, out_r = proc.process(in_l, in_r, frames)
                            settled_now = bool(getattr(proc, "_settled", False))
                        else:
                            p_l, p_r = proc.process(in_l[:eff_f], in_r[:eff_f], eff_f)
                            out_l, out_r = _new_buffers(frames)
                            out_l[:eff_f] = p_l
                            out_r[:eff_f] = p_r
                            proc._last_frame = block_start + eff_f
                            settled_now = True
                    else:
                        out_l, out_r = proc.process(in_l, in_r, frames)
                        settled_now = bool(getattr(proc, "_settled", False))
                    if out_frames > 0 and hasattr(proc, "get_block_gr_stats"):
                        comp_runs_stems.append((fid, proc, node))
                    if out_frames > 0 and hasattr(proc, "get_block_distortion_stats"):
                        _record_distortion_fx(proc, node, block_start, slice_start, slice_end)
                    if settled_now:
                        ringing_fx_ids.discard(fid)
                    else:
                        ringing_fx_ids.add(fid)
                    if not had_in and not (np.any(out_l) or np.any(out_r)):
                        continue

                    b_name = self._node_bus(node)
                    parent_node = (
                        self._fx_nodes.get(node.parent_id)
                        if (node.parent_id and node.parent_id in self._fx_nodes)
                        else None
                    )
                    parent_bus = self._node_bus(parent_node)
                    is_bus_exit = bool(b_name) and (parent_bus != b_name)

                    if is_bus_exit:
                        if b_name in self._bus_amp_envs:
                            _apply_bus_amp_env(out_l, out_r, self._bus_amp_envs[b_name], block_start, frames)
                        b_stem = f"stem_{b_name}"
                        next_fid = node.parent_id if (node.parent_id and _is_fx_active(node.parent_id)) else None
                        b_send_targets = _resolve_bus_send_targets(str(b_name))
                        _route_bus_exit(
                            str(b_name),
                            out_l,
                            out_r,
                            next_fid,
                            from_fid=fid,
                            send_targets=b_send_targets,
                            owner_stem=(
                                (
                                    exclusive_stem_for_fx.get(fid)
                                    if bus_anc_gain.get(b_name, 1.0) != 0.0
                                    else None
                                )
                                if b_name not in send_bus_names
                                else (b_stem if b_stem in internal_stems_set else None)
                            ),
                        )
                    else:
                        if node.parent_id and _is_fx_active(node.parent_id):
                            pl, pr = _get_fx_buf(node.parent_id)
                            _accumulate(pl, pr, out_l, out_r, frames)
                        elif global_fid is not None and fid != global_fid:
                            pl, pr = _get_fx_buf(global_fid)
                            _accumulate(pl, pr, out_l, out_r, frames)
                        else:
                            _accumulate(master_l, master_r, out_l, out_r, frames)

                        owner_stem = exclusive_stem_for_fx.get(fid)
                        if owner_stem is not None:
                            eff_insert_parent = _nearest_insert_fx(node.parent_id, from_fid=fid)
                            if eff_insert_parent is not None:
                                if exclusive_stem_for_fx.get(eff_insert_parent) != owner_stem:
                                    _route_to_stem_only(owner_stem, eff_insert_parent, out_l, out_r)
                            else:
                                sm_l, sm_r = _get_stem_buf(owner_stem)
                                _accumulate(sm_l, sm_r, out_l, out_r, frames)
                if comp_runs_stems:
                    _record_block_compressor_gr(
                        comp_runs_stems,
                        sorted_fx,
                        active_master_fids,
                        active_bus_fx_ids,
                        global_fid,
                        block_start,
                        slice_start,
                        slice_end,
                    )

            # 2. Process non-exclusive per-stem twin FX processors (for stems only; never summed to master)
            for s in internal_stems:
                s_fx_in = stem_fx_in[s]
                s_ringing = ringing_stem_fx_ids[s]
                if not s_fx_in and not s_ringing:
                    continue
                s_procs = stem_fx_proc[s]
                active_s_fids: Set[str] = set(s_fx_in.keys())
                if s_ringing:
                    for r_fid in list(s_ringing):
                        if _is_fx_active(r_fid):
                            active_s_fids.add(r_fid)
                        elif r_fid in fx_bounds and fx_bounds[r_fid][1] < block_start:
                            s_ringing.discard(r_fid)
                if not active_s_fids:
                    continue
                stack_s = list(active_s_fids)
                while stack_s:
                    curr_id = stack_s.pop()
                    for d_fid in _insert_downstream_fx_ids(curr_id, active_bus_fx_ids):
                        eff_d = _nearest_insert_fx(d_fid, from_fid=curr_id)
                        if eff_d and eff_d in s_procs and eff_d not in active_s_fids:
                            active_s_fids.add(eff_d)
                            stack_s.append(eff_d)
                if global_fid is not None and global_fid in s_procs:
                    active_s_fids.add(global_fid)
                sorted_s_fids = self._sort_fx_depth_desc(active_s_fids)
                for fid in sorted_s_fids:
                    proc = s_procs.get(fid)
                    if proc is None:
                        continue
                    had_in = fid in s_fx_in
                    if not had_in and getattr(proc, "_settled", False):
                        s_ringing.discard(fid)
                        continue
                    if getattr(proc, "_last_frame", None) is not None and block_start > proc._last_frame:
                        proc.advance_frames(block_start - proc._last_frame)
                    proc._last_frame = block_start + frames
                    if hasattr(proc, "_current_frame"):
                        proc._current_frame = block_start
                    in_l, in_r = s_fx_in[fid] if had_in else (zero_l, zero_r)
                    b_end_f = fx_bounds[fid][1] if fid in fx_bounds else block_end
                    eff_f = (b_end_f + 1 - block_start) if (b_end_f + 1 < block_end) else frames
                    if eff_f < frames and not (
                        had_in and eff_f > 0 and (np.any(in_l[eff_f:frames]) or np.any(in_r[eff_f:frames]))
                    ):
                        if eff_f <= 0:
                            if not (had_in and (np.any(in_l[:frames]) or np.any(in_r[:frames]))):
                                s_ringing.discard(fid)
                                continue
                            out_l, out_r = proc.process(in_l, in_r, frames)
                            settled_now = bool(getattr(proc, "_settled", False))
                        else:
                            p_l, p_r = proc.process(in_l[:eff_f], in_r[:eff_f], eff_f)
                            out_l, out_r = _new_buffers(frames)
                            out_l[:eff_f] = p_l
                            out_r[:eff_f] = p_r
                            proc._last_frame = block_start + eff_f
                            settled_now = True
                    else:
                        out_l, out_r = proc.process(in_l, in_r, frames)
                        settled_now = bool(getattr(proc, "_settled", False))
                    if settled_now:
                        s_ringing.discard(fid)
                    else:
                        s_ringing.add(fid)
                    if not had_in and not (np.any(out_l) or np.any(out_r)):
                        continue
                    node = self._fx_nodes[fid]
                    b_name = self._node_bus(node)
                    parent_node = (
                        self._fx_nodes.get(node.parent_id)
                        if (node.parent_id and node.parent_id in self._fx_nodes)
                        else None
                    )
                    parent_bus = self._node_bus(parent_node)
                    is_bus_exit = bool(b_name) and (parent_bus != b_name)
                    if is_bus_exit:
                        if b_name in self._bus_amp_envs:
                            _apply_bus_amp_env(out_l, out_r, self._bus_amp_envs[b_name], block_start, frames)
                        next_fid = node.parent_id if (node.parent_id and _is_fx_active(node.parent_id)) else None
                        cur_l, cur_r = out_l, out_r
                        curr_b: Optional[str] = str(b_name)
                        visited_b_s: Set[str] = {curr_b}
                        while True:
                            p_bus = self._bus_parent_bus.get(curr_b)
                            if not p_bus or p_bus in visited_b_s:
                                break
                            visited_b_s.add(p_bus)
                            if p_bus in send_bus_names:
                                curr_b = p_bus
                                continue
                            p_gain = self._bus_gains.get(p_bus, 1.0)
                            if p_gain != 1.0:
                                _scale_buffer(cur_l, cur_r, p_gain, frames)
                            p_entry_fid = self._find_bus_entry_fx(p_bus, active_bus_fx_ids)
                            if p_entry_fid or self._fx_is_in_bus(next_fid, p_bus):
                                if not next_fid:
                                    next_fid = p_entry_fid
                                break
                            if p_bus in self._bus_amp_envs:
                                _apply_bus_amp_env(cur_l, cur_r, self._bus_amp_envs[p_bus], block_start, frames)
                            if not next_fid:
                                p_parent_fid = self._bus_parents.get(p_bus)
                                if p_parent_fid and _is_fx_active(p_parent_fid):
                                    next_fid = p_parent_fid
                            curr_b = p_bus
                        eff_insert_parent = _nearest_insert_fx(next_fid, from_fid=fid)
                        if eff_insert_parent and eff_insert_parent in s_procs:
                            pl, pr = _get_stem_fx_buf(s, eff_insert_parent)
                            _accumulate(pl, pr, cur_l, cur_r, frames)
                        else:
                            sm_l, sm_r = _get_stem_buf(s)
                            _accumulate(sm_l, sm_r, cur_l, cur_r, frames)
                    else:
                        eff_insert_parent = _nearest_insert_fx(node.parent_id, from_fid=fid)
                        if eff_insert_parent and eff_insert_parent in s_procs:
                            pl, pr = _get_stem_fx_buf(s, eff_insert_parent)
                            _accumulate(pl, pr, out_l, out_r, frames)
                        else:
                            sm_l, sm_r = _get_stem_buf(s)
                            _accumulate(sm_l, sm_r, out_l, out_r, frames)

            if gain != 1.0:
                _scale_buffer(master_l, master_r, gain, frames)
                for sm_l, sm_r in stem_master.values():
                    _scale_buffer(sm_l, sm_r, gain, frames)
            if tail_fade_frames > 0:
                _apply_tail_fade(master_l, master_r, block_start, frames)
                for sm_l, sm_r in stem_master.values():
                    _apply_tail_fade(sm_l, sm_r, block_start, frames)

            active = [v for v in active if not v.done]
            if out_frames > 0:
                if slice_start > 0 or slice_end < frames:
                    out_l = master_l[slice_start:slice_end]
                    out_r = master_r[slice_start:slice_end]
                else:
                    out_l, out_r = master_l, master_r

                # For each stem, slice and update thread stats / invoke on_stem_block
                zero_pcm: Optional[bytes] = None
                for s in internal_stems:
                    if s in stem_master:
                        sm_l, sm_r = stem_master[s]
                        if slice_start > 0 or slice_end < frames:
                            s_out_l = sm_l[slice_start:slice_end]
                            s_out_r = sm_r[slice_start:slice_end]
                        else:
                            s_out_l, s_out_r = sm_l, sm_r

                        _update_thread_stats(s, s_out_l, s_out_r, out_frames)

                        if on_stem_block is not None and s in requested_stems_set:
                            on_stem_block(
                                s,
                                _encode_frames_mono(
                                    s_out_l,
                                    s_out_r,
                                    out_frames,
                                    audio_fmt,
                                    seed=dither_seed,
                                    stream_tag=stem_dither_tags[s],
                                    abs_frame_start=block_start + slice_start,
                                )
                                if out_channels == 1
                                else _encode_frames_stereo(
                                    s_out_l,
                                    s_out_r,
                                    out_frames,
                                    audio_fmt,
                                    seed=dither_seed,
                                    stream_tag=stem_dither_tags[s],
                                    abs_frame_start=block_start + slice_start,
                                ),
                            )
                    else:
                        _update_thread_stats_zero(s, out_frames)
                        if on_stem_block is not None and s in requested_stems_set:
                            if zero_pcm is None:
                                zero_pcm = (
                                    full_zero_pcm
                                    if out_frames == block_frames
                                    else (b"\x00" * (out_frames * bytes_per_stem_frame))
                                )
                            on_stem_block(s, zero_pcm)

                if on_progress:
                    current_rendered_sec = min(rendered_total_sec, max(0.0, (block_end - from_frame) / sr))
                    pct = min(100.0, (current_rendered_sec / rendered_total_sec) * 100.0) if rendered_total_sec > 0 else 100.0
                    on_progress(pct, current_rendered_sec, rendered_total_sec)
                abs_out_start = block_start + slice_start
                _track_telemetry(out_l, out_r, out_frames, abs_out_start, voices_in_block)
                yield (
                    _encode_frames_mono(
                        out_l,
                        out_r,
                        out_frames,
                        audio_fmt,
                        seed=dither_seed,
                        stream_tag=master_stream_tag,
                        abs_frame_start=abs_out_start,
                    )
                    if out_channels == 1
                    else _encode_frames_stereo(
                        out_l,
                        out_r,
                        out_frames,
                        audio_fmt,
                        seed=dither_seed,
                        stream_tag=master_stream_tag,
                        abs_frame_start=abs_out_start,
                    )
                )

        if pre_corr_acc is not None:
            c_pre, c_pre_low, c_pre_high = pre_corr_acc.finalize()
            self._pre_downmix_stereo_corr = c_pre
            self._pre_downmix_stereo_corr_low = c_pre_low
            self._pre_downmix_stereo_corr_high = c_pre_high

        if track_sections:
            stats = []
            for ts in track_sections:
                meta = dict(ts["meta"])
                if ts["acc"] is None:
                    meta["peak_db"] = None
                    meta["true_peak_db"] = None
                    meta["rms_db"] = None
                    meta["lufs"] = None
                    if out_channels == 1:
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
                else:
                    peak = ts["peak"]
                    count = max(1, ts["count"])
                    rms = math.sqrt(ts["sum_sq"] / count) if math.isfinite(ts["sum_sq"]) else float("nan")
                    n_sec_frames = ts["count"] // out_channels
                    sec_tel = (
                        ts["acc"].finalize()
                        if (n_sec_frames > 0 and math.isfinite(peak) and peak > 0.0)
                        else None
                    )
                    sec_pre_corr = (
                        ts["pre_corr_acc"].finalize()
                        if (ts.get("pre_corr_acc") is not None and n_sec_frames > 0 and math.isfinite(peak) and peak > 0.0)
                        else None
                    )
                    if not math.isfinite(peak):
                        meta["peak_db"] = float("nan") if math.isnan(peak) else float("inf")
                        meta["true_peak_db"] = meta["peak_db"]
                        meta["pre_limiter_peak"] = peak
                    else:
                        post_peak = ts["post_peak"] if out_channels == 1 else soft_limit(peak)
                        meta["peak_db"] = round((20.0 * math.log10(post_peak) if post_peak > 1e-6 else -120.0) + 0.0, 1)
                        meta["true_peak_db"] = (
                            max(meta["peak_db"], sec_tel["true_peak_db"])
                            if sec_tel is not None
                            else meta["peak_db"]
                        )
                        meta["pre_limiter_peak"] = round(peak, 4) + 0.0
                    p_sec, p_beat = self._frame_to_time_and_beat(ts["peak_frame"], peak)
                    meta["peak_seconds"] = p_sec
                    meta["peak_beat"] = p_beat
                    if not math.isfinite(rms):
                        meta["rms_db"] = float("nan") if math.isnan(rms) else float("inf")
                    else:
                        meta["rms_db"] = round((20.0 * math.log10(rms) if rms > 1e-6 else -120.0) + 0.0, 1)
                    if sec_tel is not None:
                        meta["lufs"] = sec_tel["lufs"] if use_sec_lufs else None
                        if out_channels == 1:
                            meta["lufs_note"] = MONO_LUFS_NOTE
                        meta["spectrum_db"] = sec_tel["spectrum_db"]
                        meta["loudness_range_lu"] = sec_tel["loudness_range_lu"]
                        meta["climax_headroom_db"] = sec_tel["climax_headroom_db"]
                        meta["max_short_term_lufs"] = sec_tel["max_short_term_lufs"] if use_sec_lufs else None
                        if sec_pre_corr is not None:
                            meta["stereo_correlation"] = sec_pre_corr[0]
                            meta["stereo_correlation_low"] = sec_pre_corr[1]
                            meta["stereo_correlation_high"] = sec_pre_corr[2]
                        else:
                            meta["stereo_correlation"] = sec_tel["stereo_correlation"]
                            meta["stereo_correlation_low"] = sec_tel["stereo_correlation_low"]
                            meta["stereo_correlation_high"] = sec_tel["stereo_correlation_high"]
                        meta["lr_balance_db"] = sec_tel["lr_balance_db"]
                    else:
                        meta["lufs"] = None
                        if out_channels == 1:
                            meta["lufs_note"] = MONO_LUFS_NOTE
                        meta["spectrum_db"] = empty_spectrum_db()
                        meta["loudness_range_lu"] = 0.0
                        meta["climax_headroom_db"] = 0.0
                        meta["max_short_term_lufs"] = None
                        meta["stereo_correlation"] = sec_pre_corr[0] if sec_pre_corr is not None else 1.0
                        meta["stereo_correlation_low"] = sec_pre_corr[1] if sec_pre_corr is not None else 1.0
                        meta["stereo_correlation_high"] = sec_pre_corr[2] if sec_pre_corr is not None else 1.0
                        meta["lr_balance_db"] = 0.0
                    meta["gain_reduction_db"] = self._finalize_gr_dict(
                        {"max": ts["gr_max"], "sum": ts["gr_sum"], "count": ts["gr_count"]}
                    )
                    meta["distortion_db"] = self._finalize_dist_dict(ts["dist_sources"])
                st_sec = ts.get("st_sec", meta.get("start_seconds", 0.0))
                end_sec = ts.get("end_sec", meta.get("end_seconds", total_seconds))
                meta.update(
                    compute_section_event_stats(
                        st_sec, end_sec, self.events, self.sample_events, clock=self.clock
                    )
                )
                stats.append(meta)
            self.section_stats = stats

        for fid, node in sorted(self._fx_nodes.items()):
            if node.name != "distortion" or getattr(node, "internal", False):
                continue
            b_name = getattr(node, "bus", None) or node.params.get("bus")
            b_name_str = str(b_name) if b_name else None
            eff_bus = self._node_bus(node)
            t_set = threads_for_fx.get(fid, set())
            is_top_level_master = (not eff_bus) and bool(getattr(node, "top_level", False))
            has_child_bus_return = bool(b_name_str) and (
                (fid in fx_has_send_bus_return)
                or any(
                    parent_b is not None and str(parent_b) == b_name_str
                    for parent_b in self._bus_parent_bus.values()
                )
                or any(
                    parent_b is not None and str(parent_b) == b_name_str
                    for parent_b in self._bus_send_parent.values()
                )
            )
            is_warn_candidate = (
                is_top_level_master
                or fid.startswith("global_")
                or len(t_set) > 1
                or (fid in fx_has_bus_return)
                or has_child_bus_return
            )
            if not is_warn_candidate:
                continue
            dist_val = node.params.get("distort", 0.5)
            mix_val = node.params.get("mix", 1.0)
            bus_label = f"on bus '{eff_bus}'" if eff_bus else "on bus 'master' (top-level)"
            line_info = f" (line {node.line})" if getattr(node, "line", None) else ""
            warned_for_fid = False
            if track_sections:
                for ts in track_sections:
                    st_d = ts["dist_sources"].get(fid)
                    if st_d and st_d.get("count", 0) > 0:
                        d_max, d_mean = self._finalize_single_dist(st_d)
                        if d_max > _DISTORTION_WARN_DB:
                            in_pk = float(st_d.get("max_in_peak", 0.0))
                            in_pk_db = round(20.0 * math.log10(in_pk), 1) if in_pk > 1e-6 else -120.0
                            sec_name = ts["meta"].get("name", "unnamed")
                            self.distortion_warnings.append(
                                f"Shared fx('distortion', distort={dist_val}, mix={mix_val}){line_info} {bus_label} "
                                f"in section '{sec_name}' adds {d_max:.1f} dB max ({d_mean:.1f} dB mean) "
                                f"nonlinear distortion (input peak {in_pk:.2f} / {in_pk_db:+.1f} dBFS); "
                                f"lower upstream `amp`, `distort`, or `mix` before the nonlinearity."
                            )
                            warned_for_fid = True
            if not warned_for_fid:
                st_d = self._track_dist_stats.get(fid)
                if st_d and st_d.get("count", 0) > 0:
                    d_max, d_mean = self._finalize_single_dist(st_d)
                    if d_max > _DISTORTION_WARN_DB:
                        in_pk = float(st_d.get("max_in_peak", 0.0))
                        in_pk_db = round(20.0 * math.log10(in_pk), 1) if in_pk > 1e-6 else -120.0
                        self.distortion_warnings.append(
                            f"Shared fx('distortion', distort={dist_val}, mix={mix_val}){line_info} {bus_label} "
                            f"adds {d_max:.1f} dB max ({d_mean:.1f} dB mean) "
                            f"nonlinear distortion (input peak {in_pk:.2f} / {in_pk_db:+.1f} dBFS); "
                            f"lower upstream `amp`, `distort`, or `mix` before the nonlinearity."
                        )

    def render_pcm(
        self,
        on_progress: Optional[Callable[[float, float, float], None]] = None,
        from_seconds: float = 0.0,
        to_seconds: Optional[float] = None,
        stem_sources: Optional[List[str]] = None,
        on_stem_block: Optional[Callable[[str, bytes], None]] = None,
        bus_stems: bool = False,
    ) -> bytes:
        """Renders all scheduled events to 16-bit PCM bytes (2-channel interleaved stereo or 1-channel mono per `self.channels`)."""
        return b"".join(
            self.render_blocks(
                on_progress=on_progress,
                from_seconds=from_seconds,
                to_seconds=to_seconds,
                stem_sources=stem_sources,
                on_stem_block=on_stem_block,
                bus_stems=bus_stems,
            )
        )

    def _compute_timeline_seconds(
        self,
        from_seconds: float = 0.0,
        to_seconds: Optional[float] = None,
    ) -> float:
        """Computes the musical timeline duration in seconds for the rendered slice."""
        if self.target_length_seconds is not None:
            full_tl = max(0.0, float(self.target_length_seconds))
        else:
            clock = getattr(self, "clock", None)
            clock_sec = (
                getattr(clock, "timeline_seconds", getattr(clock, "logical_seconds", 0.0))
                if clock is not None
                else 0.0
            )
            if callable(clock_sec):
                clock_sec = clock_sec()
            sec_end = max(
                (
                    float(s.get("_end_seconds", s.get("end_seconds", 0.0)) or 0.0)
                    for s in (getattr(self, "sections", None) or [])
                ),
                default=0.0,
            )
            full_tl = max(float(clock_sec or 0.0), sec_end, 0.0)
        if to_seconds is not None or from_seconds > 0.0:
            end_tl = float(to_seconds) if to_seconds is not None else full_tl
            return max(0.0, end_tl - float(from_seconds))
        return full_tl

    def render_wav(
        self,
        filename: str,
        on_progress: Optional[Callable[[float, float, float], None]] = None,
        from_seconds: float = 0.0,
        to_seconds: Optional[float] = None,
        stem_targets: Optional[Dict[str, str]] = None,
        bus_stems: bool = False,
        collect_stem_stats: bool = True,
    ) -> None:
        """Renders all scheduled audio events to a 16-bit WAV file (stereo or 1-channel mono per `self.channels`), block by block."""
        dirname = os.path.dirname(filename)
        if dirname:
            os.makedirs(dirname, exist_ok=True)

        tmp_filename = f"{filename}.tmp.{os.getpid()}_{threading.get_ident()}"
        stem_tmp_files: Dict[str, str] = {}
        if stem_targets:
            for s_name, s_target in stem_targets.items():
                s_dir = os.path.dirname(s_target)
                if s_dir:
                    os.makedirs(s_dir, exist_ok=True)
                stem_tmp_files[s_name] = f"{s_target}.tmp.{os.getpid()}_{threading.get_ident()}"

        all_tmp = [tmp_filename] + list(stem_tmp_files.values())
        with _TEMP_FILES_LOCK:
            for t in all_tmp:
                _ACTIVE_TEMP_FILES.add(t)

        success = False
        interrupted = False
        try:
            with contextlib.ExitStack() as stack:
                master_wf = stack.enter_context(
                    _WavWriter(tmp_filename, self._channels, self.sample_rate, self._audio_format)
                )

                stem_writers: Dict[str, Any] = {}
                for s_name, s_tmp in stem_tmp_files.items():
                    swf = stack.enter_context(
                        _WavWriter(s_tmp, self._channels, self.sample_rate, self._audio_format)
                    )
                    stem_writers[s_name] = swf

                def _write_stem_block(s_name: str, pcm: bytes) -> None:
                    writer = stem_writers.get(s_name)
                    if writer is not None:
                        writer.writeframes(pcm)

                for block in self.render_blocks(
                    on_progress=on_progress,
                    from_seconds=from_seconds,
                    to_seconds=to_seconds,
                    stem_sources=list(stem_targets.keys()) if stem_targets else None,
                    on_stem_block=_write_stem_block if stem_targets else None,
                    bus_stems=bus_stems,
                    collect_stem_stats=collect_stem_stats,
                ):
                    master_wf.writeframes(block)
            tl_sec = self._compute_timeline_seconds(
                from_seconds=from_seconds,
                to_seconds=to_seconds,
            )
            if tl_sec > 0.0:
                _append_wav_timeline_chunk(tmp_filename, tl_sec)
            success = True
        except (KeyboardInterrupt, _Aborted):
            interrupted = True
            raise
        finally:
            with _TEMP_FILES_LOCK:
                for t in all_tmp:
                    _ACTIVE_TEMP_FILES.discard(t)
            if success:
                try:
                    os.replace(tmp_filename, filename)
                except Exception:
                    if os.path.exists(tmp_filename):
                        try:
                            os.remove(tmp_filename)
                        except OSError:
                            pass
                    raise
                for s_name, s_tmp in stem_tmp_files.items():
                    s_dest = stem_targets[s_name]
                    meas = self._thread_audio_stats.get(s_name)
                    is_silent = meas is None or meas.get("count", 0) == 0 or meas.get("peak", 0.0) == 0.0
                    if is_silent:
                        if os.path.exists(s_tmp):
                            try:
                                os.remove(s_tmp)
                            except OSError:
                                pass
                        if os.path.exists(s_dest):
                            try:
                                os.remove(s_dest)
                            except OSError:
                                pass
                    else:
                        try:
                            os.replace(s_tmp, s_dest)
                        except Exception:
                            if os.path.exists(s_tmp):
                                try:
                                    os.remove(s_tmp)
                                except OSError:
                                    pass
                            raise
            elif interrupted:
                # On abort/timeout or SIGINT, preserve partial renders with > 0 frames
                if os.path.exists(tmp_filename):
                    p_frames = _wav_frame_count(tmp_filename)
                    if p_frames > 0:
                        partial_sec = p_frames / self.sample_rate
                        total_sec = self.total_frames / self.sample_rate
                        try:
                            os.replace(tmp_filename, filename)
                            print(
                                f"Render incomplete: saved partial audio ({partial_sec:.1f}s of {total_sec:.1f}s) to {os.path.basename(filename)}",
                                file=sys.stderr,
                            )
                        except OSError:
                            pass
                    else:
                        try:
                            os.remove(tmp_filename)
                        except OSError:
                            pass

                for s_name, s_tmp in stem_tmp_files.items():
                    if os.path.exists(s_tmp):
                        if _wav_frame_count(s_tmp) > 0:
                            s_dest = stem_targets[s_name]
                            try:
                                os.replace(s_tmp, s_dest)
                            except OSError:
                                pass
                        else:
                            try:
                                os.remove(s_tmp)
                            except OSError:
                                pass
            else:
                # On unexpected error / crash, do NOT overwrite destination and clean up all tmp files
                if os.path.exists(tmp_filename):
                    try:
                        os.remove(tmp_filename)
                    except OSError:
                        pass
                for s_tmp in stem_tmp_files.values():
                    if os.path.exists(s_tmp):
                        try:
                            os.remove(s_tmp)
                        except OSError:
                            pass

    def _format_source_audio_stats(self, src: str) -> Optional[Dict[str, Any]]:
        meas = self._thread_audio_stats.get(src)
        if meas is None or meas.get("count", 0) <= 0:
            return None
        p = meas["peak"]
        count = max(1, meas["count"])
        sum_sq = meas["sum_sq"]
        diff_sq = meas.get("diff_sq", 0.0)
        rms = math.sqrt(sum_sq / count) if math.isfinite(sum_sq) else float("nan")
        acc = meas.get("acc")
        tel = acc.finalize() if (acc is not None and math.isfinite(p) and p > 0.0) else None
        pre_corr_acc = meas.get("pre_corr_acc")
        pre_corr = pre_corr_acc.finalize() if pre_corr_acc is not None else None
        out: Dict[str, Any] = {}
        if not math.isfinite(p):
            out["peak"] = p
            out["peak_db"] = float("nan") if math.isnan(p) else float("inf")
            out["true_peak_db"] = out["peak_db"]
        else:
            out["peak"] = round(p, 4)
            out["peak_db"] = round((20.0 * math.log10(p) if p > 1e-6 else -120.0) + 0.0, 1)
            out["true_peak_db"] = max(out["peak_db"], tel["true_peak_db"]) if tel is not None else out["peak_db"]
        if not math.isfinite(rms):
            out["rms_db"] = float("nan") if math.isnan(rms) else float("inf")
        else:
            out["rms_db"] = round((20.0 * math.log10(rms) if rms > 1e-6 else -120.0) + 0.0, 1)
        if (
            math.isfinite(p)
            and math.isfinite(rms)
            and math.isfinite(sum_sq)
            and math.isfinite(diff_sq)
            and p > 1e-6
            and rms > 1e-6
            and sum_sq > 1e-12
        ):
            ratio = min(2.0, math.sqrt(max(0.0, diff_sq / sum_sq)))
            out["centroid_hz"] = round((self.sample_rate / math.pi) * math.asin(ratio / 2.0), 1) + 0.0
            out["crest_db"] = round(20.0 * math.log10(max(1.0, p / rms)), 1) + 0.0
        else:
            out["centroid_hz"] = 0.0
            out["crest_db"] = 0.0
        use_lufs = bool(getattr(self, "compute_lufs", True))
        if tel is not None and math.isfinite(rms) and p > 1e-6 and rms > 1e-6:
            out["lufs"] = tel["lufs"] if use_lufs else None
            out["max_short_term_lufs"] = tel["max_short_term_lufs"] if use_lufs else None
            out["spectrum_db"] = tel["spectrum_db"]
            out["loudness_range_lu"] = tel["loudness_range_lu"]
            out["climax_headroom_db"] = tel["climax_headroom_db"]
            if pre_corr is not None:
                out["stereo_correlation"] = pre_corr[0]
                out["stereo_correlation_low"] = pre_corr[1]
                out["stereo_correlation_high"] = pre_corr[2]
            else:
                out["stereo_correlation"] = tel["stereo_correlation"]
                out["stereo_correlation_low"] = tel["stereo_correlation_low"]
                out["stereo_correlation_high"] = tel["stereo_correlation_high"]
            out["lr_balance_db"] = tel["lr_balance_db"]
        else:
            out["lufs"] = None
            out["max_short_term_lufs"] = None
            out["spectrum_db"] = empty_spectrum_db()
            out["loudness_range_lu"] = 0.0
            out["climax_headroom_db"] = 0.0
            out["stereo_correlation"] = pre_corr[0] if pre_corr is not None else 1.0
            out["stereo_correlation_low"] = pre_corr[1] if pre_corr is not None else 1.0
            out["stereo_correlation_high"] = pre_corr[2] if pre_corr is not None else 1.0
            out["lr_balance_db"] = 0.0
        return out

    def thread_stats(self) -> List[Dict[str, Any]]:
        """Returns statistics for each thread/source (notes, samples, time range, peak dB)."""
        threads: Dict[str, Dict[str, Any]] = {}
        with self._lock:
            all_events = [(e, False) for e in self.events] + [(e, True) for e in self.sample_events]
        for e, is_sample in all_events:
            src = e.source or "main"
            bus_amp_s = getattr(e, "_bus_amp_scale", None)
            if bus_amp_s is not None and float(bus_amp_s) == 0.0:
                ev_amp = float(getattr(e, "_unscaled_amp_arg", 0.0))
            else:
                raw_a = getattr(e, "raw_amp", None)
                if raw_a is not None:
                    ev_amp = float(raw_a)
                else:
                    e_amp_env = getattr(e, "amp_env", None)
                    if e_amp_env:
                        ev_amp = max(
                            (max(0.0, float(v)) for _, v in e_amp_env if math.isfinite(float(v))),
                            default=float(e.amp),
                        )
                    else:
                        ev_amp = float(e.amp)
                if bus_amp_s is not None and float(bus_amp_s) > 0.0 and float(bus_amp_s) != 1.0:
                    ev_amp /= float(bus_amp_s)
            if src not in threads:
                threads[src] = {
                    "thread": src,
                    "notes": 0,
                    "samples": 0,
                    "first_seconds": float(e.start_time),
                    "last_seconds": float(e.end_time),
                    "max_amp_arg": ev_amp,
                }
            st = threads[src]
            if is_sample:
                st["samples"] += 1
            else:
                st["notes"] += 1
            if e.start_time < st["first_seconds"]:
                st["first_seconds"] = float(e.start_time)
            if e.end_time > st["last_seconds"]:
                st["last_seconds"] = float(e.end_time)
            if ev_amp > st["max_amp_arg"]:
                st["max_amp_arg"] = ev_amp

        res = []
        for src in sorted(threads.keys()):
            st = threads[src]
            st["first_seconds"] = round(st["first_seconds"], 3)
            st["last_seconds"] = round(st["last_seconds"], 3)
            st["max_amp_arg"] = round(st["max_amp_arg"], 4)
            audio_st = self._format_source_audio_stats(src)
            if audio_st is not None:
                st["peak"] = audio_st["peak"]
                st["peak_db"] = audio_st["peak_db"]
                st["true_peak_db"] = audio_st["true_peak_db"]
                st["rms_db"] = audio_st["rms_db"]
                st["lufs"] = audio_st["lufs"]
                st["centroid_hz"] = audio_st["centroid_hz"]
                st["crest_db"] = audio_st["crest_db"]
                st["spectrum_db"] = audio_st["spectrum_db"]
                st["loudness_range_lu"] = audio_st["loudness_range_lu"]
                st["climax_headroom_db"] = audio_st["climax_headroom_db"]
                st["max_short_term_lufs"] = audio_st["max_short_term_lufs"]
                st["stereo_correlation"] = audio_st["stereo_correlation"]
                st["stereo_correlation_low"] = audio_st["stereo_correlation_low"]
                st["stereo_correlation_high"] = audio_st["stereo_correlation_high"]
                st["lr_balance_db"] = audio_st["lr_balance_db"]
                if src in self._shared_nonlinear_fx_by_stem:
                    fx_list = list(self._shared_nonlinear_fx_by_stem[src])
                    st["shared_nonlinear_fx"] = fx_list
                    fx_str = ", ".join(f"fx('{fn}')" for fn in fx_list)
                    st["note"] = (
                        f"passes through shared nonlinear {fx_str}; "
                        f"stem lacks intermodulation between parts, so listen to the mix"
                    )
            else:
                st["peak"] = None
                st["peak_db"] = None
                st["true_peak_db"] = None
                st["rms_db"] = None
                st["lufs"] = None
                st["centroid_hz"] = None
                st["crest_db"] = None
                st["spectrum_db"] = None
                st["loudness_range_lu"] = None
                st["climax_headroom_db"] = None
                st["max_short_term_lufs"] = None
                st["stereo_correlation"] = None
                st["stereo_correlation_low"] = None
                st["stereo_correlation_high"] = None
                st["lr_balance_db"] = None
            res.append(st)
        return res

    def stem_stats(self, bus_stems: bool = False, extra_sources: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Per-stem (thread and bus return) audio metrics measured during the last render."""
        raw_sources = self.stem_sources(bus_stems=bus_stems)
        sources = sorted(set(raw_sources) | set(extra_sources or []))
        res: List[Dict[str, Any]] = []
        for src in sources:
            audio_st = self._format_source_audio_stats(src)
            if audio_st is not None and (not math.isfinite(audio_st["peak"]) or audio_st["peak"] > 0.0):
                entry = {
                    "source": src,
                    "path": None,
                    "silent": False,
                    "peak": audio_st["peak"],
                    "peak_db": audio_st["peak_db"],
                    "true_peak_db": audio_st["true_peak_db"],
                    "rms_db": audio_st["rms_db"],
                    "lufs": audio_st["lufs"],
                    "centroid_hz": audio_st["centroid_hz"],
                    "crest_db": audio_st["crest_db"],
                    "spectrum_db": audio_st["spectrum_db"],
                    "loudness_range_lu": audio_st["loudness_range_lu"],
                    "climax_headroom_db": audio_st["climax_headroom_db"],
                    "max_short_term_lufs": audio_st["max_short_term_lufs"],
                    "stereo_correlation": audio_st["stereo_correlation"],
                    "stereo_correlation_low": audio_st["stereo_correlation_low"],
                    "stereo_correlation_high": audio_st["stereo_correlation_high"],
                    "lr_balance_db": audio_st["lr_balance_db"],
                }
            else:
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
                    "stereo_correlation": audio_st["stereo_correlation"] if audio_st is not None else 1.0,
                    "stereo_correlation_low": audio_st["stereo_correlation_low"] if audio_st is not None else 1.0,
                    "stereo_correlation_high": audio_st["stereo_correlation_high"] if audio_st is not None else 1.0,
                    "lr_balance_db": 0.0,
                }
            if src.startswith("stem_"):
                entry["gain_reduction_db"] = self._finalize_gr_dict(self._bus_gr_stats.get(src[5:]))
                entry["distortion_db"] = self._finalize_dist_dict(self._bus_dist_stats.get(src[5:]))
            if src in self._shared_nonlinear_fx_by_stem:
                fx_list = list(self._shared_nonlinear_fx_by_stem[src])
                entry["shared_nonlinear_fx"] = fx_list
                fx_str = ", ".join(f"fx('{fn}')" for fn in fx_list)
                entry["note"] = (
                    f"passes through shared nonlinear {fx_str}; "
                    f"stem lacks intermodulation between parts, so listen to the mix"
                )
            res.append(entry)
        return res

    def bus_stats(self) -> Dict[str, Dict[str, Any]]:
        """Per-bus telemetry including levels, LUFS, 6-band spectrum, stereo correlation, L/R balance, gain reduction, and distortion."""
        with self._lock:
            bus_names = (
                {
                    getattr(n, "bus", None) or n.params.get("bus")
                    for n in self._fx_nodes.values()
                }
                | {getattr(e, "bus", None) for e in self.events}
                | {getattr(e, "bus", None) for e in self.sample_events}
                | {getattr(e, "insert_bus", None) for e in self.events}
                | {getattr(e, "insert_bus", None) for e in self.sample_events}
                | {getattr(e, "send_bus", None) for e in self.events}
                | {getattr(e, "send_bus", None) for e in self.sample_events}
                | set(self._bus_amp_envs.keys())
                | set(self._bus_gr_stats.keys())
                | set(self._bus_dist_stats.keys())
                | set(self._bus_parents.keys())
                | set(self._bus_parent_bus.keys())
                | {p for p in self._bus_parent_bus.values() if p}
                | set(self._bus_send_parent.keys())
                | {p for p in self._bus_send_parent.values() if p}
            )
        sorted_buses = sorted(str(b) for b in bus_names if b)
        out = _BusStatsDict()
        for b_name in sorted_buses:
            gr = self._finalize_gr_dict(self._bus_gr_stats.get(b_name))
            dist = self._finalize_dist_dict(self._bus_dist_stats.get(b_name))
            audio_st = self._format_source_audio_stats(f"stem_{b_name}")
            if audio_st is not None and (not math.isfinite(audio_st["peak"]) or audio_st["peak"] > 0.0):
                out[b_name] = {
                    "bus": b_name,
                    "name": b_name,
                    "peak": audio_st["peak"],
                    "peak_db": audio_st["peak_db"],
                    "true_peak_db": audio_st["true_peak_db"],
                    "rms_db": audio_st["rms_db"],
                    "lufs": audio_st["lufs"],
                    "spectrum_db": audio_st["spectrum_db"],
                    "stereo_correlation": audio_st["stereo_correlation"],
                    "stereo_correlation_low": audio_st["stereo_correlation_low"],
                    "stereo_correlation_high": audio_st["stereo_correlation_high"],
                    "lr_balance_db": audio_st["lr_balance_db"],
                    "gain_reduction_db": gr,
                    "distortion_db": dist,
                }
            else:
                out[b_name] = {
                    "bus": b_name,
                    "name": b_name,
                    "peak": 0.0,
                    "peak_db": -120.0,
                    "true_peak_db": -120.0,
                    "rms_db": -120.0,
                    "lufs": None,
                    "spectrum_db": empty_spectrum_db(),
                    "stereo_correlation": audio_st["stereo_correlation"] if audio_st is not None else 1.0,
                    "stereo_correlation_low": audio_st["stereo_correlation_low"] if audio_st is not None else 1.0,
                    "stereo_correlation_high": audio_st["stereo_correlation_high"] if audio_st is not None else 1.0,
                    "lr_balance_db": 0.0,
                    "gain_reduction_db": gr,
                    "distortion_db": dist,
                }
        return out

    def stem_sources(self, bus_stems: bool = False) -> List[str]:
        """Sources that scheduled events came from: "main", thread names, and optionally bus stems."""
        with self._lock:
            sources = {e.source or "main" for e in self.events} | {e.source or "main" for e in self.sample_events}
            if bus_stems:
                buses = (
                    {f"stem_{e.bus}" for e in self.events if getattr(e, "bus", None)}
                    | {f"stem_{e.bus}" for e in self.sample_events if getattr(e, "bus", None)}
                    | {f"stem_{e.insert_bus}" for e in self.events if getattr(e, "insert_bus", None)}
                    | {f"stem_{e.insert_bus}" for e in self.sample_events if getattr(e, "insert_bus", None)}
                    | {f"stem_{e.send_bus}" for e in self.events if getattr(e, "send_bus", None)}
                    | {f"stem_{e.send_bus}" for e in self.sample_events if getattr(e, "send_bus", None)}
                    | {
                        f"stem_{getattr(node, 'bus', None) or node.params.get('bus')}"
                        for node in self._fx_nodes.values()
                        if getattr(node, "bus", None) or node.params.get("bus")
                    }
                    | {f"stem_{b}" for b in self._bus_amp_envs if b}
                    | {f"stem_{b}" for b in self._bus_parents if b}
                    | {f"stem_{b}" for b in self._bus_parent_bus if b}
                    | {f"stem_{p}" for p in self._bus_parent_bus.values() if p}
                    | {f"stem_{b}" for b in self._bus_send_parent if b}
                    | {f"stem_{p}" for p in self._bus_send_parent.values() if p}
                )
                return sorted(sources | buses)
            # Send-bus wet returns are in no thread stem, so they are always written.
            sends = (
                {
                    f"stem_{getattr(e, 'send_bus', None) or e.bus}"
                    for e in list(self.events) + list(self.sample_events)
                    if (
                        getattr(e, "send_bus", None)
                        or (getattr(e, "insert_bus", None) is None and getattr(e, "bus", None))
                    )
                    and getattr(e, "send", None) is not None
                }
                | {f"stem_{b}" for b in self._bus_send_levels if b}
                | {f"stem_{p}" for p in self._bus_send_parent.values() if p}
            )
            return sorted(sources | sends)

    def render_stem(
        self,
        filename: str,
        source: str,
        min_seconds: Optional[float] = None,
        from_seconds: float = 0.0,
        to_seconds: Optional[float] = None,
        on_progress: Optional[Callable[[float, float, float], None]] = None,
    ) -> None:
        """Renders only the events from `source` ("main", thread name, or bus), with their effects.

        Effects are re-instantiated, so the stem sounds as it does in the mix (stems sum to the
        mix apart from the master limiter and shared-effect interaction).
        """
        all_events = self.events + self.sample_events
        bus_nodes = (
            {
                getattr(node, "bus", None) or node.params.get("bus")
                for node in self._fx_nodes.values()
                if getattr(node, "bus", None) or node.params.get("bus")
            }
            | set(self._bus_amp_envs.keys())
            | set(self._bus_parents.keys())
            | set(self._bus_parent_bus.keys())
            | {p for p in self._bus_parent_bus.values() if p}
            | set(self._bus_send_parent.keys())
            | {p for p in self._bus_send_parent.values() if p}
        )

        def _event_matches_bus(e: Any, bus_target: str) -> bool:
            eb = getattr(e, "insert_bus", None) or getattr(e, "bus", None)
            esb = getattr(e, "send_bus", None)
            return (
                eb == bus_target
                or esb == bus_target
                or self._bus_is_descendant_of(eb, bus_target)
                or self._bus_is_descendant_of(esb, bus_target)
            )

        bus_target: Optional[str] = None
        if source.startswith("stem_") and (any(_event_matches_bus(e, source[5:]) for e in all_events) or source[5:] in bus_nodes):
            bus_target = source[5:]
            def mine(e: Any) -> bool:
                return _event_matches_bus(e, bus_target)  # type: ignore[arg-type]
        elif source.startswith("bus:") and (any(_event_matches_bus(e, source[4:]) for e in all_events) or source[4:] in bus_nodes):
            bus_target = source[4:]
            def mine(e: Any) -> bool:
                return _event_matches_bus(e, bus_target)  # type: ignore[arg-type]
        elif source.startswith("bus_") and (any(_event_matches_bus(e, source[4:]) for e in all_events) or source[4:] in bus_nodes):
            bus_target = source[4:]
            def mine(e: Any) -> bool:
                return _event_matches_bus(e, bus_target)  # type: ignore[arg-type]
        else:
            def mine(e: Any) -> bool:
                return (e.source or "main") == source

        with self._lock:
            self._ensure_fx_timelines_fresh()
            events = [e for e in self.events if mine(e)]
            samples = [e for e in self.sample_events if mine(e)]
            nodes = list(self._fx_nodes.values())
        stem = NativeSynthBackend(self.sample_rate)
        stem.clock = getattr(self, "clock", None)
        stem.tail_mode = self.tail_mode
        stem.target_length_seconds = self.target_length_seconds
        stem.set_master_gain(self.master_gain)
        stem.set_channels(self._channels)
        stem.set_audio_format(self.audio_format)
        stem.set_seed(self.seed)
        stem._dither_stream_tag = _stem_dither_tag(source)
        for node in nodes:
            twin = FXNode(node.fx_id, node.name, node.params, node.parent_id, node.start_time, bus=getattr(node, "bus", None))
            twin.enclosing_bus = getattr(node, "enclosing_bus", None)
            twin.internal = getattr(node, "internal", False)
            twin.top_level = getattr(node, "top_level", False)
            twin.line = getattr(node, "line", None)
            stem.register_fx(twin)
            twin.end_time = node.end_time
        stem._bus_amp_envs = {k: list(v) for k, v in self._bus_amp_envs.items()}
        stem._bus_parents = dict(self._bus_parents)
        stem._bus_parent_bus = dict(self._bus_parent_bus)
        stem._bus_send_parent = dict(self._bus_send_parent)
        stem._event_bus_sends = set(self._event_bus_sends)
        stem._bus_gains = dict(self._bus_gains)
        stem._bus_send_levels = dict(self._bus_send_levels)
        stem.events, stem.sample_events = events, samples
        stem._trigger_events = list(self.events)
        stem._trigger_sample_events = list(self.sample_events)
        if min_seconds is not None:
            stem._min_frames = int(math.ceil(min_seconds * self.sample_rate))
        else:
            stem._min_frames = self.total_frames
        if bus_target is not None:
            tmp_master = f"{filename}.bus_master.tmp.{os.getpid()}_{threading.get_ident()}"
            try:
                stem.render_wav(
                    tmp_master,
                    on_progress=on_progress,
                    from_seconds=from_seconds,
                    to_seconds=to_seconds,
                    stem_targets={f"stem_{bus_target}": filename},
                )
            finally:
                if os.path.exists(tmp_master):
                    try:
                        os.remove(tmp_master)
                    except OSError:
                        pass
            return
        stem.render_wav(filename, from_seconds=from_seconds, to_seconds=to_seconds, on_progress=on_progress)
        if getattr(stem, "pre_limiter_peak", 0.0) == 0.0:
            if os.path.exists(filename):
                try:
                    os.remove(filename)
                except OSError:
                    pass

    def play_live(self) -> None:
        """Legacy live playback stub."""
        pass

    @staticmethod
    def play_file(filepath: str) -> bool:
        """Plays a WAV file using the best available system player."""
        return player.play_file(filepath)

    @property
    def master_gain(self) -> float:
        with self._lock:
            return self._master_gain

    def set_master_gain(self, gain: float) -> None:
        with self._lock:
            self._master_gain = max(0.0, float(gain))

    @property
    def channels(self) -> int:
        with self._lock:
            return self._channels

    @property
    def pre_downmix_stereo_correlation(self) -> float:
        return self._pre_downmix_stereo_corr

    @property
    def pre_downmix_stereo_correlation_low(self) -> float:
        return self._pre_downmix_stereo_corr_low

    @property
    def pre_downmix_stereo_correlation_high(self) -> float:
        return self._pre_downmix_stereo_corr_high

    def set_channels(self, channels: int) -> None:
        if isinstance(channels, bool) or not isinstance(channels, numbers.Integral):
            raise TypeError(
                f"channels must be 1 (mono) or 2 (stereo), got {type(channels).__name__}: {channels!r}"
            )
        ch = int(channels)
        if ch not in (1, 2):
            raise ValueError(
                f"channels must be 1 (mono) or 2 (stereo), got {channels!r}; valid choices: 1, 2"
            )
        with self._lock:
            self._channels = ch

    @property
    def audio_format(self) -> str:
        with self._lock:
            return self._audio_format

    def set_audio_format(self, fmt: str) -> None:
        validated = validate_audio_format(fmt)
        with self._lock:
            self._audio_format = validated

    @property
    def seed(self) -> int:
        with self._lock:
            return self._seed

    def set_seed(self, seed: int) -> None:
        if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
            raise TypeError(f"seed must be an int, got {type(seed).__name__}: {seed!r}")
        with self._lock:
            self._seed = int(seed)

