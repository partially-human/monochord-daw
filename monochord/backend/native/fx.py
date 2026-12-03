"""Native software DSP effects engine.

Provides modular software audio effects:
- Echo / Delay (feedback delay line with decay and tempo sync)
- Reverb (Schroeder/Freeverb multi-comb and allpass reverberator)
- Distortion / Overdrive (warm tanh soft saturation)
- Bitcrusher (bit depth reduction and sample-rate decimation)
- Flanger / Chorus (modulated delay line with sine LFO)
- Resonant Filters: LPF (low-pass), HPF (high-pass), BPF (band-pass) via State Variable Filter
- Pan (stereo panner)
- Level / Amp (gain control)
- Slicer / Wobble (rhythmic tremolo and square wave gater)
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from monochord.backend.native.oscillators import BODY_PROFILES
from monochord.core.notes import _strip_colon, midi_to_hz, note_to_midi
from monochord.loudness import (
    _TP_HIST_LEN,
    _TP_SUBCHUNK,
    _TP_TAPS_PER_PHASE,
    _tp_accumulate_channel_envelope,
)


_FX_ALIASES = {
    "delay": "echo",
    "echo": "echo",
    "reverb": "reverb",
    "gverb": "reverb",
    "reverberation": "reverb",
    "convolve": "convolve",
    "convolution": "convolve",
    "ir": "convolve",
    "distort": "distortion",
    "distortion": "distortion",
    "overdrive": "distortion",
    "fuzz": "distortion",
    "crush": "bitcrusher",
    "bitcrusher": "bitcrusher",
    "bit_crusher": "bitcrusher",
    "flange": "flanger",
    "flanger": "flanger",
    "chorus": "flanger",
    "lpf": "lpf",
    "lowpass": "lpf",
    "low_pass": "lpf",
    "hpf": "hpf",
    "highpass": "hpf",
    "high_pass": "hpf",
    "bpf": "bpf",
    "bandpass": "bpf",
    "band_pass": "bpf",
    "pan": "pan",
    "panner": "pan",
    "level": "level",
    "amp": "level",
    "gain": "level",
    "slicer": "slicer",
    "slice": "slicer",
    "wobble": "slicer",
    "gate": "slicer",
    "sidechain": "sidechain",
    "duck": "sidechain",
    "ducking": "sidechain",
    "eq": "eq",
    "equalizer": "eq",
    "eq3": "eq",
    "vowel": "vowel",
    "formant": "vowel",
    "body": "body",
    "resonator": "body",
    "body_resonance": "body",
    "compressor": "compressor",
    "compress": "compressor",
    "comp": "compressor",
}

FX_NAMES = (
    "echo", "reverb", "convolve", "distortion", "bitcrusher", "flanger",
    "lpf", "hpf", "bpf", "pan", "level", "slicer", "sidechain", "eq",
    "vowel", "body", "compressor",
)


def canonical_fx(name: str) -> str:
    """Normalizes and canonicalizes an effect name or symbol."""
    n = _strip_colon(name).lower()
    if n not in _FX_ALIASES:
        raise ValueError(
            f"Unknown effect '{name}'. Supported effects: {', '.join(FX_NAMES)}"
        )
    return _FX_ALIASES[n]


def _to_hz(cutoff_val: Union[int, float, str], *, midi_below_135: bool = True) -> float:
    """Converts a cutoff or frequency parameter to Hz.

    When `midi_below_135=True` (the default, used by `cutoff`), numbers `< 135` are interpreted
    as MIDI note numbers (e.g. `cutoff=110` means MIDI 110 ≈ 4.7 kHz, not 110 Hz) and numbers
    `>= 135` are literal Hz. When `midi_below_135=False` (used by `fx("eq")` frequencies), all
    positive numbers are interpreted directly as Hz. In both modes, strings with an `'hz'` or
    `'khz'` suffix (e.g. `'110hz'`, `'2.5khz'`) or note names (`'C4'`, `'A2'`) are accepted.
    """
    if isinstance(cutoff_val, bool):
        raise ValueError(f"Invalid frequency value: {cutoff_val!r}")
    if isinstance(cutoff_val, str):
        s = cutoff_val.strip()
        lower = s.lower()
        if lower.endswith("hz"):
            if lower.endswith("khz"):
                num_str = s[:-3].strip()
                scale = 1000.0
            else:
                num_str = s[:-2].strip()
                scale = 1.0
            try:
                hz = float(num_str) * scale
            except ValueError:
                raise ValueError(
                    f"Invalid frequency string for cutoff: {cutoff_val!r} "
                    "(expected a positive number with 'hz' or 'khz' suffix, e.g. '110hz' or '2.5khz')"
                ) from None
            if not math.isfinite(hz) or hz <= 0.0:
                raise ValueError(f"Cutoff frequency must be > 0 Hz, got {cutoff_val!r}")
            return hz
        return midi_to_hz(note_to_midi(cutoff_val))
    if not isinstance(cutoff_val, (int, float)):
        raise ValueError(f"Invalid frequency value: {cutoff_val!r}")
    val = float(cutoff_val)
    if not midi_below_135:
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Frequency must be > 0 Hz, got {cutoff_val!r}")
        return val
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Cutoff must be a non-negative number, got {cutoff_val!r}")
    if val < 135.0:
        return midi_to_hz(val)
    return val


_TEMPO_GRID_STEP = 64


def _resolve_active_clock(clock: Any) -> Any:
    """Resolve the authoritative clock for tempo queries (conductor vs thread clock)."""
    if clock is None:
        return None
    if hasattr(clock, "_authoritative_clock_unlocked"):
        lock = getattr(clock, "_lock", None)
        if lock is not None:
            with lock:
                return clock._authoritative_clock_unlocked()
        return clock._authoritative_clock_unlocked()
    shared = getattr(clock, "_shared_clocks", None)
    if shared and getattr(clock, "_follows_conductor", True):
        candidates = [
            c
            for c in shared
            if getattr(c, "_follows_conductor", True)
            and not any(getattr(s, "custom", False) for s in getattr(c, "_tempo_history", ()))
        ]
        if not candidates:
            return getattr(clock, "_conductor_clock", None) or clock

        def _clock_rank(c: Any) -> Tuple[int, float, int]:
            hist = getattr(c, "_tempo_history", None) or []
            last = hist[-1] if hist else None
            has_tm = 1 if (last is not None and (getattr(last, "tempo_map", None) is not None or getattr(last, "_unadvanced_active_seg", None) is not None)) else 0
            return (len(hist), float(getattr(c, "_logical_beats", 0.0)), has_tm)

        return max(candidates, key=_clock_rank, default=clock)
    return clock


def _clock_has_variable_tempo(clock: Any) -> bool:
    """Return True if the clock's tempo history has a tempo_map or multiple tempo segments."""
    clk = _resolve_active_clock(clock)
    if clk is None:
        return False
    hist = (
        clk._active_conductor_segments_unlocked()
        if hasattr(clk, "_active_conductor_segments_unlocked")
        else getattr(clk, "_tempo_history", None)
    )
    if not hist:
        return getattr(clk, "tempo_map", None) is not None
    if len(hist) > 1:
        return True
    return any(
        getattr(s, "tempo_map", None) is not None
        or getattr(s, "_unadvanced_active_seg", None) is not None
        for s in hist
    )


def _clock_beats_for_frames(
    clock: Any, f0: int, frames: int, sample_rate: int
) -> np.ndarray:
    """Compute beat position for frame indices [f0, f0 + frames) on a fixed 64-frame grid.

    Using fixed global grid knots (multiples of 64 frames) ensures piecewise-linear
    interpolation is bit-identical across arbitrary block boundaries (`TestBlockContinuity`).
    """
    if frames <= 0:
        return np.empty(0, dtype=np.float64)
    clk = _resolve_active_clock(clock)
    inv_sr = 1.0 / float(sample_rate)
    f_arr = f0 + np.arange(frames, dtype=np.float64)
    if clk is None:
        return f_arr * (inv_sr * 2.0)
    sec_to_beat = (
        clk._seconds_to_beat_unlocked
        if hasattr(clk, "_seconds_to_beat_unlocked")
        else clk.seconds_to_beat
    )
    g0 = (f0 // _TEMPO_GRID_STEP) * _TEMPO_GRID_STEP
    g1 = ((f0 + frames + _TEMPO_GRID_STEP - 1) // _TEMPO_GRID_STEP) * _TEMPO_GRID_STEP
    grid_f = np.arange(g0, g1 + 1, _TEMPO_GRID_STEP, dtype=np.float64)
    grid_b = np.array([sec_to_beat(float(gf) * inv_sr) for gf in grid_f], dtype=np.float64)
    return np.interp(f_arr, grid_f, grid_b)


def _clock_beat_span_seconds(
    clock: Any, time_seconds: float, beats: float
) -> Optional[float]:
    """Converts a duration of `beats` starting at physical `time_seconds` into seconds."""
    clk = _resolve_active_clock(clock)
    if clk is None:
        return None
    b_span = max(0.0, float(beats))
    if b_span <= 0.0:
        return 0.0
    t0 = max(0.0, float(time_seconds))
    if hasattr(clk, "seconds_to_beat") and hasattr(clk, "beat_to_seconds"):
        b0 = float(clk.seconds_to_beat(t0))
        t1 = float(clk.beat_to_seconds(b0 + b_span))
        return max(0.0, t1 - t0)
    bpm = max(1e-6, float(getattr(clk, "bpm", 120.0)))
    return b_span * (60.0 / bpm)


def _eval_fx_env_frames(
    pts: Sequence[Tuple[float, float]],
    f_start: int,
    n: int,
    *,
    log_interp: bool = False,
) -> np.ndarray:
    """Evaluates a frame-indexed breakpoint envelope `[(t_frame, val), ...]` over `[f_start, f_start + n)`.

    Handles single-point envelopes, pre/post clamping, duplicate-timestamp step jumps
    (taking the last value at exact `f == t`), and exact chunk-boundary invariance.
    """
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    num_pts = len(pts)
    if num_pts == 1:
        return np.full(n, float(pts[0][1]), dtype=np.float64)
    t_first, v_first = pts[0]
    t_last, v_last = pts[-1]
    if f_start + n <= t_first:
        return np.full(n, float(v_first), dtype=np.float64)
    if f_start >= t_last:
        return np.full(n, float(v_last), dtype=np.float64)

    out = np.empty(n, dtype=np.float64)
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
            elif log_interp and v0 > 0.0 and v1 > 0.0:
                inv_dt = 1.0 / (t1 - t0)
                f_idx = (f_start + lo) + np.arange(hi - lo, dtype=np.float64)
                frac = (f_idx - t0) * inv_dt
                out[lo:hi] = v0 * np.power(v1 / v0, frac)
            else:
                inv_dt = 1.0 / (t1 - t0)
                f_idx = (f_start + lo) + np.arange(hi - lo, dtype=np.float64)
                out[lo:hi] = v0 + (f_idx - t0) * (inv_dt * (v1 - v0))
    return out


def _eval_fx_env_at_coords(
    pts: Sequence[Tuple[float, float]],
    coords: np.ndarray,
    *,
    log_interp: bool = False,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
) -> np.ndarray:
    """Evaluates a frame-indexed breakpoint envelope at arbitrary global frame coordinates."""
    n = len(coords)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if len(pts) == 1:
        out = np.full(n, float(pts[0][1]), dtype=np.float64)
    else:
        out = np.empty(n, dtype=np.float64)
        t_first, v_first = pts[0]
        t_last, v_last = pts[-1]
        out[coords < t_first] = v_first
        out[coords >= t_last] = v_last
        for seg in range(len(pts) - 1):
            t0, v0 = pts[seg]
            t1, v1 = pts[seg + 1]
            if t1 <= t0:
                continue
            mask = (coords >= t0) & (coords < t1)
            if not np.any(mask):
                continue
            if abs(v1 - v0) <= 1e-15:
                out[mask] = v1
            elif log_interp and v0 > 0.0 and v1 > 0.0:
                frac = (coords[mask] - t0) / (t1 - t0)
                out[mask] = v0 * np.power(v1 / v0, frac)
            else:
                out[mask] = v0 + (coords[mask] - t0) * ((v1 - v0) / (t1 - t0))
    if clip_min is not None or clip_max is not None:
        np.clip(out, clip_min, clip_max, out=out)
    return out


class FXProcessor:
    """Abstract base class for audio effect processors."""

    follows_tempo: bool = True

    def __init__(self, sample_rate: int, **params: Any):
        self.sample_rate = sample_rate
        self.tail_seconds = 0.0
        self._settled: bool = True
        self._last_frame: Optional[int] = None
        self._param_envs: Dict[str, Tuple[Tuple[float, float], ...]] = {}
        self._param_env_frames: Dict[str, Tuple[Tuple[float, float], ...]] = {}
        start_time = float(params.get("_start_time") or 0.0)
        raw_env_start = params.get("_param_env_start_time")
        self._param_env_start_time: float = (
            float(raw_env_start) if raw_env_start is not None else start_time
        )
        self._initial_start_frame: int = int(round(start_time * sample_rate))
        self._current_frame: int = self._initial_start_frame
        raw_envs = params.get("_param_envs")
        if raw_envs:
            self.set_param_envs(raw_envs)

    def tail_seconds_at(self, time_seconds: float) -> float:
        """Returns the tail duration in seconds starting from physical `time_seconds`."""
        return self.tail_seconds

    def set_param_envs(
        self,
        param_envs: Optional[Dict[str, Sequence[Tuple[float, float]]]],
        *,
        start_time: Optional[float] = None,
    ) -> None:
        """Stores time-varying parameter breakpoint envelopes `[(t_sec_rel, val), ...]`."""
        if start_time is not None:
            self._param_env_start_time = float(start_time)
        if param_envs:
            self._param_envs = {
                str(k): tuple((float(t), float(v)) for t, v in pts)
                for k, pts in param_envs.items()
            }
            sr = float(self.sample_rate)
            t0 = self._param_env_start_time
            self._param_env_frames = {
                k: tuple(((t0 + t) * sr, v) for t, v in pts)
                for k, pts in self._param_envs.items()
                if pts
            }
        else:
            self._param_envs = {}
            self._param_env_frames = {}

    def _has_param_env(self, name: str) -> bool:
        return name in self._param_env_frames

    def _eval_param_env(
        self,
        name: str,
        frames: int,
        default: float,
        *,
        start_frame: Optional[int] = None,
        log_interp: bool = False,
        clip_min: Optional[float] = None,
        clip_max: Optional[float] = None,
    ) -> Tuple[Optional[np.ndarray], float]:
        """Evaluates parameter `name` over `frames` starting at `start_frame` (or `self._current_frame`).

        Returns `(arr_or_None, scalar_val)`. When `arr_or_None` is `None`, `scalar_val` is constant
        over the entire block (avoiding array allocations on static or clamped regions).
        """
        if frames <= 0:
            return None, default
        pts = self._param_env_frames.get(name)
        if not pts:
            return None, default
        f0 = self._current_frame if start_frame is None else start_frame
        if len(pts) == 1:
            val = float(pts[0][1])
            if clip_min is not None and val < clip_min:
                val = clip_min
            if clip_max is not None and val > clip_max:
                val = clip_max
            return None, val
        t_first, v_first = pts[0]
        if f0 + frames <= t_first:
            val = float(v_first)
            if clip_min is not None and val < clip_min:
                val = clip_min
            if clip_max is not None and val > clip_max:
                val = clip_max
            return None, val
        t_last, v_last = pts[-1]
        if f0 >= t_last:
            val = float(v_last)
            if clip_min is not None and val < clip_min:
                val = clip_min
            if clip_max is not None and val > clip_max:
                val = clip_max
            return None, val
        arr = _eval_fx_env_frames(pts, f0, frames, log_interp=log_interp)
        if clip_min is not None or clip_max is not None:
            np.clip(arr, clip_min, clip_max, out=arr)
        return arr, float(arr[0])

    def process(self, in_l: Any, in_r: Any, frames: int) -> Tuple[Any, Any]:
        """Processes stereo input buffers and returns wet/dry mixed stereo output."""
        raise NotImplementedError

    def reset(self) -> None:
        """Resets internal delay lines, filter states, and phase accumulators."""
        self._settled = True
        self._last_frame = None
        self._current_frame = self._initial_start_frame

    def set_duration_frames(self, frames: int) -> None:
        """Sets the active duration in frames for time-varying processors."""
        pass

    def advance_frames(self, frames: int) -> None:
        """Advances internal frame counters and LFO phases by `frames` without processing audio."""
        if frames > 0:
            self._current_frame += frames


class EchoFX(FXProcessor):
    """Delay effect with feedback and exponential decay."""

    def __init__(
        self,
        sample_rate: int,
        phase: float = 0.25,
        decay: float = 2.0,
        mix: float = 0.5,
        amp: float = 1.0,
        max_phase: float = 4.0,
        **extra: Any,
    ):
        super().__init__(sample_rate, **extra)
        self.phase = max(1.0 / sample_rate, float(phase))
        self.decay = max(0.0, float(decay))
        self.mix = max(0.0, min(1.0, float(mix)))
        self.amp = float(amp)
        self._max_phase_sec = float(max_phase)
        self._clock = extra.get("_clock")
        self._start_beat = float(extra.get("_start_beat", 0.0))
        self._start_time = float(extra.get("_start_time", 0.0))
        self._phase_beats: Optional[float] = (
            float(extra["_phase_beats"])
            if "_phase_beats" in extra and extra["_phase_beats"] is not None
            else None
        )
        self._decay_beats: Optional[float] = (
            float(extra["_decay_beats"])
            if "_decay_beats" in extra and extra["_decay_beats"] is not None
            else None
        )
        self._explicit_max_phase: Optional[float] = (
            float(extra["_explicit_max_phase"])
            if "_explicit_max_phase" in extra and extra["_explicit_max_phase"] is not None
            else None
        )
        self._initial_start_frame = int(round(self._start_time * sample_rate))
        self._current_frame = self._initial_start_frame

        self.delay_frames = max(1, int(round(self.phase * sample_rate)))
        max_frames = max(self.delay_frames + 1, int(round(max(max_phase, self.phase) * sample_rate)))
        self.buf_len = max_frames

        # Feedback factor: after decay beats/seconds, amplitude decays by -60 dB (0.001)
        if self._decay_beats is not None and self._phase_beats is not None and self._phase_beats > 0:
            if self._decay_beats > 0:
                k = self._decay_beats / self._phase_beats
                self.feedback = min(0.98, max(0.0, 10.0 ** (-3.0 / k)))
                self.tail_seconds = self.decay
            else:
                self.feedback = 0.0
                self.tail_seconds = self.phase
        elif self.decay > 0:
            k = self.decay / self.phase
            self.feedback = min(0.98, max(0.0, 10.0 ** (-3.0 / k)))
            self.tail_seconds = self.decay
        else:
            self.feedback = 0.0
            self.tail_seconds = self.phase

        self.buf_l = np.zeros(self.buf_len, dtype=np.float64)
        self.buf_r = np.zeros(self.buf_len, dtype=np.float64)
        self.write_pos = 0
        self._silent_frames = 0
        self._sync_from_clock()

    def _tail_beats(self) -> Optional[float]:
        if self._decay_beats is not None and self._decay_beats > 0:
            return self._decay_beats
        if self._phase_beats is not None:
            return self._phase_beats
        return None

    def tail_seconds_at(self, time_seconds: float) -> float:
        tail_beats = self._tail_beats()
        if tail_beats is not None and self._clock is not None:
            span = _clock_beat_span_seconds(self._clock, time_seconds, tail_beats)
            if span is not None:
                return span
        return self.tail_seconds

    def _sync_from_clock(self) -> None:
        clk = _resolve_active_clock(self._clock)
        if clk is None or self._phase_beats is None:
            return
        min_bpm, _ = getattr(clk, "bpm_range", (120.0, 120.0))
        min_bpm = max(1.0, float(min_bpm))
        max_delay_sec = self._phase_beats * (60.0 / min_bpm)
        if self._explicit_max_phase is not None:
            cap_sec = max(self.phase, self._explicit_max_phase)
        else:
            cap_sec = max(self._max_phase_sec, self.phase, max_delay_sec)
        needed_len = max(self.delay_frames + 4, int(math.ceil(cap_sec * self.sample_rate)) + 4)
        if needed_len > self.buf_len:
            self.buf_len = needed_len
            self.buf_l = np.zeros(self.buf_len, dtype=np.float64)
            self.buf_r = np.zeros(self.buf_len, dtype=np.float64)
            self.write_pos = 0
        ref_t = float(
            getattr(clk, "timeline_seconds", getattr(clk, "logical_seconds", self._start_time))
        )
        self.tail_seconds = self.tail_seconds_at(max(self._start_time, ref_t))

    def reset(self) -> None:
        self.buf_l.fill(0.0)
        self.buf_r.fill(0.0)
        self.write_pos = 0
        self._silent_frames = 0
        super().reset()
        self._current_frame = self._initial_start_frame

    def advance_frames(self, frames: int) -> None:
        if frames > 0:
            self.write_pos = (self.write_pos + frames) % self.buf_len
            self._current_frame += frames

    def process(self, in_l: Any, in_r: Any, frames: int) -> Tuple[Any, Any]:
        if frames <= 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        if not isinstance(in_l, np.ndarray):
            in_l = np.asarray(in_l, dtype=np.float64)
        if not isinstance(in_r, np.ndarray):
            in_r = np.asarray(in_r, dtype=np.float64)
        if len(in_l) > frames:
            in_l = in_l[:frames]
        if len(in_r) > frames:
            in_r = in_r[:frames]

        if self._settled and not np.any(in_l) and not np.any(in_r):
            self.advance_frames(frames)
            return np.zeros(frames, dtype=np.float64), np.zeros(frames, dtype=np.float64)

        out_l = np.empty(frames, dtype=np.float64)
        out_r = np.empty(frames, dtype=np.float64)
        buf_l, buf_r = self.buf_l, self.buf_r
        buf_len = self.buf_len
        fb = self.feedback
        mix_arr, mix_s = self._eval_param_env("mix", frames, self.mix, clip_min=0.0, clip_max=1.0)
        amp_arr, amp_s = self._eval_param_env("amp", frames, self.amp, clip_min=0.0)
        dry_arr = (1.0 - mix_arr) if mix_arr is not None else None
        dry_s = 1.0 - mix_s
        w = self.write_pos

        if (
            self._clock is not None
            and self._phase_beats is not None
            and _clock_has_variable_tempo(self._clock)
        ):
            clk = _resolve_active_clock(self._clock)
            sr = self.sample_rate
            inv_sr = 1.0 / float(sr)
            f0 = self._current_frame
            f_arr = f0 + np.arange(frames, dtype=np.float64)
            g0 = (f0 // _TEMPO_GRID_STEP) * _TEMPO_GRID_STEP
            g1 = ((f0 + frames + _TEMPO_GRID_STEP - 1) // _TEMPO_GRID_STEP) * _TEMPO_GRID_STEP
            grid_f = np.arange(g0, g1 + 1, _TEMPO_GRID_STEP, dtype=np.float64)
            sec_to_beat = (
                clk._seconds_to_beat_unlocked
                if hasattr(clk, "_seconds_to_beat_unlocked")
                else clk.seconds_to_beat
            )
            beat_to_sec = (
                clk._beat_to_seconds_unlocked
                if hasattr(clk, "_beat_to_seconds_unlocked")
                else clk.beat_to_seconds
            )
            bpm0 = max(
                1e-6,
                float(clk.bpm_at_beat(0.0))
                if hasattr(clk, "bpm_at_beat")
                else float(getattr(clk, "bpm", 120.0)),
            )
            sec_per_beat0 = 60.0 / bpm0
            pb = self._phase_beats
            grid_d = np.empty(len(grid_f), dtype=np.float64)
            for idx_g, gf in enumerate(grid_f):
                t_sec = float(gf) * inv_sr
                b_now = sec_to_beat(t_sec)
                b_past = b_now - pb
                if b_past >= 0.0:
                    t_past = beat_to_sec(b_past)
                else:
                    t_past = b_past * sec_per_beat0
                grid_d[idx_g] = max(1.0, (t_sec - t_past) * sr)
            max_d_allowed = float(max(1, buf_len - 3))
            delay_samples = np.clip(np.interp(f_arr, grid_f, grid_d), 1.0, max_d_allowed)

            n_arr = np.arange(frames, dtype=np.intp)
            w_arr = (w + n_arr) % buf_len
            r_cont = (w + n_arr.astype(np.float64)) - delay_samples
            r_floor = np.floor(r_cont)
            frac = r_cont - r_floor
            omf = 1.0 - frac
            i0_all = r_floor.astype(np.intp) % buf_len
            i1_all = (i0_all + 1) % buf_len

            min_floor_d = int(math.floor(float(np.min(delay_samples))))
            max_floor_d = int(math.ceil(float(np.max(delay_samples))))
            step = max(1, min(frames, min_floor_d - 1, buf_len - max_floor_d - 2))
            for offset in range(0, frames, step):
                end = min(frames, offset + step)
                sl = slice(offset, end)
                i0 = i0_all[sl]
                i1 = i1_all[sl]
                d_l = omf[sl] * buf_l[i0] + frac[sl] * buf_l[i1]
                d_r = omf[sl] * buf_r[i0] + frac[sl] * buf_r[i1]
                x_l = in_l[sl]
                x_r = in_r[sl]
                w_sl = w_arr[sl]
                buf_l[w_sl] = x_l + fb * d_l
                buf_r[w_sl] = x_r + fb * d_r
                m_sl = mix_arr[sl] if mix_arr is not None else mix_s
                dry_sl = dry_arr[sl] if dry_arr is not None else dry_s
                a_sl = amp_arr[sl] if amp_arr is not None else amp_s
                out_l[sl] = (dry_sl * x_l + m_sl * d_l) * a_sl
                out_r[sl] = (dry_sl * x_r + m_sl * d_r) * a_sl
            w = (w + frames) % buf_len
            delay = max_floor_d
        else:
            delay = self.delay_frames
            offset = 0
            while offset < frames:
                r = (w - delay) % buf_len
                k = min(frames - offset, delay, buf_len - w, buf_len - r)
                d_l = buf_l[r : r + k]
                d_r = buf_r[r : r + k]
                x_l = in_l[offset : offset + k]
                x_r = in_r[offset : offset + k]
                buf_l[w : w + k] = x_l + fb * d_l
                buf_r[w : w + k] = x_r + fb * d_r
                m_sl = mix_arr[offset : offset + k] if mix_arr is not None else mix_s
                dry_sl = dry_arr[offset : offset + k] if dry_arr is not None else dry_s
                a_sl = amp_arr[offset : offset + k] if amp_arr is not None else amp_s
                out_l[offset : offset + k] = (dry_sl * x_l + m_sl * d_l) * a_sl
                out_r[offset : offset + k] = (dry_sl * x_r + m_sl * d_r) * a_sl
                w = (w + k) % buf_len
                offset += k

        self.write_pos = w
        self._current_frame += frames
        if frames > 0 and float(np.max(np.abs(out_l))) < 1e-15 and float(np.max(np.abs(out_r))) < 1e-15:
            self._silent_frames += frames
            if self._silent_frames >= delay + frames:
                if float(np.max(np.abs(buf_l))) < 1e-15 and float(np.max(np.abs(buf_r))) < 1e-15:
                    buf_l.fill(0.0)
                    buf_r.fill(0.0)
                    self._settled = True
                else:
                    self._settled = False
            else:
                self._settled = False
        else:
            self._silent_frames = 0
            self._settled = False
        return out_l, out_r


class ReverbFX(FXProcessor):
    """Schroeder/Freeverb algorithmic reverberator.

    Uses a 16-mode static quadrature (I/Q) feedback comb bank with 1D
    dual-phase symmetric Bessel input modulation and 2 series all-pass
    diffusers per channel so the processor is strictly linear
    (Reverb(x + y) == Reverb(x) + Reverb(y)), steady-state gain is flat
    across pitches, and post-note-off reverb tails decay smoothly in tune.
    """

    COMB_DELAY = 1559
    ALLPASS_TUNINGS = (556, 441)
    ALLPASS_SPREADS_R = (23, 29)
    STEREO_SPREAD = 23
    HILB_HALF_LEN = 256
    NUM_MODES = 16
    HALF_MODES = 8
    IN_MOD_HZ = 0.65
    IN_MOD_RAD = 2.4048255577
    COMB_GAIN_MULT = 0.72
    EARLY_GAIN = 0.18
    _BASE_ANGLES = np.concatenate(
        (
            np.arange(8, dtype=np.float64) * (2.0 * math.pi / 8.0),
            (np.arange(8, dtype=np.float64) + 0.5) * (2.0 * math.pi / 8.0),
        )
    )[:, None]
    _BASE_COS = np.cos(_BASE_ANGLES)
    _BASE_SIN = np.sin(_BASE_ANGLES)
    _OUT_ANGLES_L = np.arange(16, dtype=np.float64) * 2.399963229728653
    _OUT_ANGLES_R = _OUT_ANGLES_L + np.where(np.arange(16) % 2 == 0, 0.7, -0.7)
    _WL_C = np.cos(_OUT_ANGLES_L)
    _WL_S = np.sin(_OUT_ANGLES_L)
    _WR_C = np.cos(_OUT_ANGLES_R)
    _WR_S = np.sin(_OUT_ANGLES_R)
    _HILB_KERNEL_CACHE: Dict[int, Any] = {}

    @classmethod
    def _get_hilbert_kernel(cls, m: int) -> Any:
        kernel = cls._HILB_KERNEL_CACHE.get(m)
        if kernel is None:
            k = np.arange(-m, m + 1, dtype=np.float64)
            kernel = np.zeros(2 * m + 1, dtype=np.float64)
            odd = (k % 2) != 0
            kernel[odd] = (2.0 / (math.pi * k[odd])) * np.hamming(2 * m + 1)[odd]
            kernel.flags.writeable = False
            cls._HILB_KERNEL_CACHE[m] = kernel
        return kernel

    def __init__(
        self,
        sample_rate: int,
        room: float = 0.6,
        damp: float = 0.5,
        mix: float = 0.4,
        amp: float = 1.0,
        **extra: Any,
    ):
        super().__init__(sample_rate, **extra)
        self.room = max(0.0, min(1.0, float(room)))
        self.damp = max(0.0, min(1.0, float(damp)))
        self.mix = max(0.0, min(1.0, float(mix)))
        self.amp = float(amp)

        self.feedback = 0.70 + 0.28 * self.room
        self.damp_coef = 0.40 * self.damp
        eff_fb = self.feedback * (1.0 - 0.35 * self.damp_coef)
        self.comb_in_gain = (
            self.COMB_GAIN_MULT
            * math.sqrt(max(0.04, 1.0 - eff_fb * eff_fb))
            * math.sqrt(8.0 / self.NUM_MODES)
        )

        scale = sample_rate / 44100.0
        self.comb_len = max(8, int(round(self.COMB_DELAY * scale)))
        self.comb_lens_l = [self.comb_len] * self.NUM_MODES
        self.comb_lens_r = [self.comb_len] * self.NUM_MODES
        self.comb_pos = 0
        self.buf_i = np.zeros((self.NUM_MODES, self.comb_len), dtype=np.float64)
        self.buf_q = np.zeros((self.NUM_MODES, self.comb_len), dtype=np.float64)

        self._c0 = 1.0 - self.damp_coef
        self._c1 = 0.75 * self.damp_coef
        self._c2 = 0.25 * self.damp_coef
        self._prev1_i = np.zeros(self.NUM_MODES, dtype=np.float64)
        self._prev1_q = np.zeros(self.NUM_MODES, dtype=np.float64)
        self._prev2_i = np.zeros(self.NUM_MODES, dtype=np.float64)
        self._prev2_q = np.zeros(self.NUM_MODES, dtype=np.float64)

        self._rot_c = self.feedback * self._BASE_COS
        self._rot_s = self.feedback * self._BASE_SIN

        self._update_tail_seconds()

        # All-pass filters Left
        self.ap_lens_l = [max(2, int(round(a * scale))) for a in self.ALLPASS_TUNINGS]
        self.ap_pos_l = [0] * len(self.ap_lens_l)

        # All-pass filters Right
        self.ap_lens_r = [
            max(2, int(round((a + s) * scale)))
            for a, s in zip(self.ALLPASS_TUNINGS, self.ALLPASS_SPREADS_R)
        ]
        self.ap_pos_r = [0] * len(self.ap_lens_r)

        self.ap_bufs_l = [np.zeros(l, dtype=np.float64) for l in self.ap_lens_l]
        self.ap_bufs_r = [np.zeros(l, dtype=np.float64) for l in self.ap_lens_r]

        self._hilb_m = max(16, int(round(self.HILB_HALF_LEN * scale)))
        self._hilb_kernel = self._get_hilbert_kernel(self._hilb_m)
        self._hilb_hist = np.zeros(2 * self._hilb_m, dtype=np.float64)
        self._frame_pos = 0
        self._silent_frames = 0

    def _update_tail_seconds(self) -> None:
        max_delay = self.comb_len / self.sample_rate
        tail_fb = self.feedback
        if "room" in self._param_envs and self._param_envs["room"]:
            max_room = max(
                self.room,
                max(max(0.0, min(1.0, float(v))) for _, v in self._param_envs["room"]),
            )
            tail_fb = max(tail_fb, 0.70 + 0.28 * max_room)
        if 0.0 < tail_fb < 1.0:
            self.tail_seconds = -3.0 * max_delay / math.log10(tail_fb)
        else:
            self.tail_seconds = max_delay

    def set_param_envs(
        self,
        param_envs: Optional[Dict[str, Sequence[Tuple[float, float]]]],
        *,
        start_time: Optional[float] = None,
    ) -> None:
        super().set_param_envs(param_envs, start_time=start_time)
        if hasattr(self, "comb_len"):
            self._update_tail_seconds()

    def reset(self) -> None:
        self.buf_i.fill(0.0)
        self.buf_q.fill(0.0)
        self._prev1_i.fill(0.0)
        self._prev1_q.fill(0.0)
        self._prev2_i.fill(0.0)
        self._prev2_q.fill(0.0)
        for b in self.ap_bufs_l:
            b.fill(0.0)
        for b in self.ap_bufs_r:
            b.fill(0.0)
        self._hilb_hist.fill(0.0)
        self.comb_pos = 0
        self.ap_pos_l = [0] * len(self.ap_lens_l)
        self.ap_pos_r = [0] * len(self.ap_lens_r)
        self._frame_pos = 0
        self._silent_frames = 0
        super().reset()

    def advance_frames(self, frames: int) -> None:
        if frames > 0:
            self.comb_pos = (self.comb_pos + frames) % self.comb_len
            for a in range(len(self.ap_lens_l)):
                self.ap_pos_l[a] = (self.ap_pos_l[a] + frames) % self.ap_lens_l[a]
            for a in range(len(self.ap_lens_r)):
                self.ap_pos_r[a] = (self.ap_pos_r[a] + frames) % self.ap_lens_r[a]
            self._hilb_hist.fill(0.0)
            self._frame_pos += frames
            self._current_frame += frames

    def _process_allpass_np(
        self, x: Any, buf: Any, L: int, pos: int, frames: int
    ) -> int:
        offset = 0
        while offset < frames:
            k = min(frames - offset, L - pos)
            d = buf[pos : pos + k]
            v = x[offset : offset + k] + 0.5 * d
            x[offset : offset + k] = d - 0.5 * v
            buf[pos : pos + k] = v
            pos = (pos + k) % L
            offset += k
        return pos

    def process(self, in_l: Any, in_r: Any, frames: int) -> Tuple[Any, Any]:
        if not isinstance(in_l, np.ndarray):
            in_l = np.asarray(in_l, dtype=np.float64)
        if not isinstance(in_r, np.ndarray):
            in_r = np.asarray(in_r, dtype=np.float64)

        if frames <= 0:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        if len(in_l) > frames:
            in_l = in_l[:frames]
        if len(in_r) > frames:
            in_r = in_r[:frames]

        if self._settled and not np.any(in_l) and not np.any(in_r):
            self.advance_frames(frames)
            return np.zeros(frames, dtype=np.float64), np.zeros(frames, dtype=np.float64)

        tv_tank = self._has_param_env("room") or self._has_param_env("damp")
        mix_arr, mix_s = self._eval_param_env("mix", frames, self.mix, clip_min=0.0, clip_max=1.0)
        amp_arr, amp_s = self._eval_param_env("amp", frames, self.amp, clip_min=0.0)

        if tv_tank:
            room_arr, room_s = self._eval_param_env("room", frames, self.room, clip_min=0.0, clip_max=1.0)
            damp_arr, damp_s = self._eval_param_env("damp", frames, self.damp, clip_min=0.0, clip_max=1.0)
            fb_val: Any = (0.70 + 0.28 * room_arr) if room_arr is not None else (0.70 + 0.28 * room_s)
            dc_val: Any = (0.40 * damp_arr) if damp_arr is not None else (0.40 * damp_s)
            eff_fb = fb_val * (1.0 - 0.35 * dc_val)
            comb_in_gain = (
                self.COMB_GAIN_MULT
                * np.sqrt(np.maximum(0.04, 1.0 - eff_fb * eff_fb))
                * math.sqrt(8.0 / self.NUM_MODES)
            )
            x_mix = (0.5 * comb_in_gain) * (in_l + in_r)
        else:
            x_mix = (0.5 * self.comb_in_gain) * (in_l + in_r)

        m = self._hilb_m
        ext = np.concatenate((self._hilb_hist, x_mix))
        x_i0 = ext[m : m + frames]
        x_q0 = np.convolve(ext, self._hilb_kernel, mode="valid")
        self._hilb_hist[:] = ext[frames : frames + 2 * m]

        idx = self._frame_pos + np.arange(frames, dtype=np.float64)
        self._frame_pos += frames
        self._current_frame += frames

        w_idx = (2.0 * math.pi * self.IN_MOD_HZ / self.sample_rate) * idx
        car_0 = np.cos(self.IN_MOD_RAD * np.sin(w_idx))
        car_1 = np.cos(self.IN_MOD_RAD * np.sin(w_idx + math.pi / 4.0))
        x_i_0 = x_i0 * car_0
        x_q_0 = x_q0 * car_0
        x_i_1 = x_i0 * car_1
        x_q_1 = x_q0 * car_1

        rev_l = np.zeros(frames, dtype=np.float64)
        rev_r = np.zeros(frames, dtype=np.float64)
        L = self.comb_len
        pos = self.comb_pos
        buf_i = self.buf_i
        buf_q = self.buf_q
        prev1_i = self._prev1_i
        prev1_q = self._prev1_q
        prev2_i = self._prev2_i
        prev2_q = self._prev2_q
        wl_c = self._WL_C
        wl_s = self._WL_S
        wr_c = self._WR_C
        wr_s = self._WR_S

        if not tv_tank:
            c0 = self._c0
            c1 = self._c1
            c2 = self._c2
            rot_c = self._rot_c
            rot_s = self._rot_s
            offset = 0
            while offset < frames:
                k = min(frames - offset, L - pos)
                di = buf_i[:, pos : pos + k]
                dq = buf_q[:, pos : pos + k]

                if c1 == 0.0 and c2 == 0.0:
                    fi = di
                    fq = dq
                else:
                    fi = c0 * di
                    fq = c0 * dq
                    if k >= 2:
                        fi[:, 0] += c1 * prev1_i + c2 * prev2_i
                        fq[:, 0] += c1 * prev1_q + c2 * prev2_q
                        fi[:, 1] += c1 * di[:, 0] + c2 * prev1_i
                        fq[:, 1] += c1 * dq[:, 0] + c2 * prev1_q
                        if k > 2:
                            fi[:, 2:] += c1 * di[:, 1:-1] + c2 * di[:, :-2]
                            fq[:, 2:] += c1 * dq[:, 1:-1] + c2 * dq[:, :-2]
                        prev2_i[:] = di[:, -2]
                        prev2_q[:] = dq[:, -2]
                        prev1_i[:] = di[:, -1]
                        prev1_q[:] = dq[:, -1]
                    else:
                        fi[:, 0] += c1 * prev1_i + c2 * prev2_i
                        fq[:, 0] += c1 * prev1_q + c2 * prev2_q
                        prev2_i[:] = prev1_i
                        prev2_q[:] = prev1_q
                        prev1_i[:] = di[:, 0]
                        prev1_q[:] = dq[:, 0]

                ri = fi * rot_c - fq * rot_s
                rq = fi * rot_s + fq * rot_c
                ri[:8] += x_i_0[None, offset : offset + k]
                ri[8:] += x_i_1[None, offset : offset + k]
                rq[:8] += x_q_0[None, offset : offset + k]
                rq[8:] += x_q_1[None, offset : offset + k]

                buf_i[:, pos : pos + k] = ri
                buf_q[:, pos : pos + k] = rq

                rev_l[offset : offset + k] = wl_c @ di - wl_s @ dq
                rev_r[offset : offset + k] = wr_c @ di - wr_s @ dq

                pos = (pos + k) % L
                offset += k
        else:
            base_cos = self._BASE_COS
            base_sin = self._BASE_SIN
            dc_is_arr = isinstance(dc_val, np.ndarray)
            fb_is_arr = isinstance(fb_val, np.ndarray)
            if dc_is_arr:
                c0_arr = 1.0 - dc_val
                c1_arr = 0.75 * dc_val
                c2_arr = 0.25 * dc_val
            else:
                c0_s = 1.0 - float(dc_val)
                c1_s = 0.75 * float(dc_val)
                c2_s = 0.25 * float(dc_val)

            offset = 0
            while offset < frames:
                k = min(frames - offset, L - pos)
                di = buf_i[:, pos : pos + k]
                dq = buf_q[:, pos : pos + k]

                if dc_is_arr:
                    c0_k = c0_arr[offset : offset + k][None, :]
                    c1_k = c1_arr[offset : offset + k]
                    c2_k = c2_arr[offset : offset + k]
                    fi = c0_k * di
                    fq = c0_k * dq
                    if k >= 2:
                        fi[:, 0] += c1_k[0] * prev1_i + c2_k[0] * prev2_i
                        fq[:, 0] += c1_k[0] * prev1_q + c2_k[0] * prev2_q
                        fi[:, 1] += c1_k[1] * di[:, 0] + c2_k[1] * prev1_i
                        fq[:, 1] += c1_k[1] * dq[:, 0] + c2_k[1] * prev1_q
                        if k > 2:
                            fi[:, 2:] += c1_k[None, 2:] * di[:, 1:-1] + c2_k[None, 2:] * di[:, :-2]
                            fq[:, 2:] += c1_k[None, 2:] * dq[:, 1:-1] + c2_k[None, 2:] * dq[:, :-2]
                        prev2_i[:] = di[:, -2]
                        prev2_q[:] = dq[:, -2]
                        prev1_i[:] = di[:, -1]
                        prev1_q[:] = dq[:, -1]
                    else:
                        fi[:, 0] += c1_k[0] * prev1_i + c2_k[0] * prev2_i
                        fq[:, 0] += c1_k[0] * prev1_q + c2_k[0] * prev2_q
                        prev2_i[:] = prev1_i
                        prev2_q[:] = prev1_q
                        prev1_i[:] = di[:, 0]
                        prev1_q[:] = dq[:, 0]
                else:
                    fi = c0_s * di
                    fq = c0_s * dq
                    if k >= 2:
                        fi[:, 0] += c1_s * prev1_i + c2_s * prev2_i
                        fq[:, 0] += c1_s * prev1_q + c2_s * prev2_q
                        fi[:, 1] += c1_s * di[:, 0] + c2_s * prev1_i
                        fq[:, 1] += c1_s * dq[:, 0] + c2_s * prev1_q
                        if k > 2:
                            fi[:, 2:] += c1_s * di[:, 1:-1] + c2_s * di[:, :-2]
                            fq[:, 2:] += c1_s * dq[:, 1:-1] + c2_s * dq[:, :-2]
                        prev2_i[:] = di[:, -2]
                        prev2_q[:] = dq[:, -2]
                        prev1_i[:] = di[:, -1]
                        prev1_q[:] = dq[:, -1]
                    else:
                        fi[:, 0] += c1_s * prev1_i + c2_s * prev2_i
                        fq[:, 0] += c1_s * prev1_q + c2_s * prev2_q
                        prev2_i[:] = prev1_i
                        prev2_q[:] = prev1_q
                        prev1_i[:] = di[:, 0]
                        prev1_q[:] = dq[:, 0]

                fb_k = fb_val[offset : offset + k][None, :] if fb_is_arr else float(fb_val)
                ri = (fi * base_cos - fq * base_sin) * fb_k
                rq = (fi * base_sin + fq * base_cos) * fb_k
                ri[:8] += x_i_0[None, offset : offset + k]
                ri[8:] += x_i_1[None, offset : offset + k]
                rq[:8] += x_q_0[None, offset : offset + k]
                rq[8:] += x_q_1[None, offset : offset + k]

                buf_i[:, pos : pos + k] = ri
                buf_q[:, pos : pos + k] = rq

                rev_l[offset : offset + k] = wl_c @ di - wl_s @ dq
                rev_r[offset : offset + k] = wr_c @ di - wr_s @ dq

                pos = (pos + k) % L
                offset += k

        self.comb_pos = pos

        for a in range(len(self.ap_lens_l)):
            self.ap_pos_l[a] = self._process_allpass_np(
                rev_l, self.ap_bufs_l[a], self.ap_lens_l[a], self.ap_pos_l[a], frames
            )

        for a in range(len(self.ap_lens_r)):
            self.ap_pos_r[a] = self._process_allpass_np(
                rev_r, self.ap_bufs_r[a], self.ap_lens_r[a], self.ap_pos_r[a], frames
            )

        early = (0.5 * self.EARLY_GAIN) * (in_l + in_r)
        rev_l = rev_l + early
        rev_r = rev_r + early

        mix_v: Any = mix_arr if mix_arr is not None else mix_s
        dry_v: Any = 1.0 - mix_v
        out_l = dry_v * in_l + mix_v * rev_l
        out_r = dry_v * in_r + mix_v * rev_r
        if amp_arr is not None:
            out_l = out_l * amp_arr
            out_r = out_r * amp_arr
        elif amp_s != 1.0:
            out_l = out_l * amp_s
            out_r = out_r * amp_s

        if (
            float(np.max(np.abs(in_l))) < 1e-15
            and float(np.max(np.abs(in_r))) < 1e-15
            and float(np.max(np.abs(rev_l))) < 1e-15
            and float(np.max(np.abs(rev_r))) < 1e-15
        ):
            self._silent_frames += frames
            if (
                self._silent_frames >= 4096
                and float(np.max(np.abs(self.buf_i))) < 1e-15
                and float(np.max(np.abs(self.buf_q))) < 1e-15
            ):
                self.buf_i.fill(0.0)
                self.buf_q.fill(0.0)
                self._prev1_i.fill(0.0)
                self._prev1_q.fill(0.0)
                self._prev2_i.fill(0.0)
                self._prev2_q.fill(0.0)
                for b in self.ap_bufs_l:
                    b.fill(0.0)
                for b in self.ap_bufs_r:
                    b.fill(0.0)
                self._hilb_hist.fill(0.0)
                self._settled = True
            else:
                self._settled = False
        else:
            self._silent_frames = 0
            self._settled = False
        return out_l, out_r


def compute_block_distortion_stats(
    in_l: np.ndarray,
    in_r: np.ndarray,
    out_l: np.ndarray,
    out_r: np.ndarray,
    lo: int = 0,
    hi: Optional[int] = None,
) -> Tuple[float, float, float, int]:
    """Compute per-block distortion residual stats over frame slice `[lo:hi]`.

    Fits the best scalar gain `alpha` of output to input (`out ~ alpha * in`)
    and measures the relative residual energy `||out - alpha * in||^2 / ||out||^2`.
    Returns `(max_ratio, weighted_sum_ratio, in_peak, active_frames)`.
    """
    n_total = min(len(in_l), len(in_r), len(out_l), len(out_r))
    if n_total <= 0:
        return 0.0, 0.0, 0.0, 0
    if hi is None:
        hi = n_total
    lo = max(0, min(n_total, lo))
    hi = max(lo, min(n_total, hi))
    n_frames = hi - lo
    if n_frames <= 0:
        return 0.0, 0.0, 0.0, 0
    il = in_l[lo:hi]
    ir = in_r[lo:hi]
    in_peak = max(float(np.max(np.abs(il))), float(np.max(np.abs(ir))))
    if in_peak <= 3.16227766e-4:
        return 0.0, 0.0, in_peak, 0
    in_e = float(np.dot(il, il) + np.dot(ir, ir))
    if in_e <= 1e-12:
        return 0.0, 0.0, in_peak, 0
    ol = out_l[lo:hi]
    or_ = out_r[lo:hi]
    out_e = float(np.dot(ol, ol) + np.dot(or_, or_))
    if out_e <= 1e-12:
        return 0.0, 0.0, in_peak, 0
    cross = float(np.dot(il, ol) + np.dot(ir, or_))
    alpha = cross / in_e
    res_e = max(0.0, out_e - alpha * cross)
    ratio = max(0.0, min(1.0, res_e / out_e))
    if ratio <= 1e-12:
        ratio = 0.0
    return ratio, ratio * float(n_frames), in_peak, n_frames


class DistortionFX(FXProcessor):
    """Harmonic distortion with soft hyperbolic tangent saturation."""

    def __init__(
        self,
        sample_rate: int,
        distort: float = 0.5,
        mix: float = 1.0,
        amp: float = 1.0,
        **extra: Any,
    ):
        super().__init__(sample_rate, **extra)
        self.distort = max(0.0, min(0.99, float(distort)))
        self.mix = max(0.0, min(1.0, float(mix)))
        self.amp = float(amp)
        # Drive curve: 1.0 (clean) to 120.0 (heavy fuzz)
        self.drive = 1.0 + (self.distort / (1.0 - self.distort)) * 12.0
        # Makeup attenuation: compensates for pre-drive gain and saturates
        # around a reference voice level (amp=0.3) so RMS stays within ±3 dB.
        self.norm = self.drive / math.sqrt(1.0 + 0.5 * (self.drive * 0.25) ** 2)
        self.tail_seconds = 0.0
        self.reset()

    def reset(self) -> None:
        self._last_in_l = np.zeros(0, dtype=np.float64)
        self._last_in_r = np.zeros(0, dtype=np.float64)
        self._last_out_l = np.zeros(0, dtype=np.float64)
        self._last_out_r = np.zeros(0, dtype=np.float64)
        self._last_frames = 0
        super().reset()

    def advance_frames(self, frames: int) -> None:
        self._last_in_l = np.zeros(0, dtype=np.float64)
        self._last_in_r = np.zeros(0, dtype=np.float64)
        self._last_out_l = np.zeros(0, dtype=np.float64)
        self._last_out_r = np.zeros(0, dtype=np.float64)
        self._last_frames = 0
        super().advance_frames(frames)

    def get_block_distortion_stats(
        self, lo: int = 0, hi: Optional[int] = None
    ) -> Tuple[float, float, float, int]:
        """Returns `(max_ratio, weighted_sum_ratio, in_peak, active_frames)` over `[lo:hi]` of the last block."""
        if self._last_frames <= 0:
            return 0.0, 0.0, 0.0, 0
        return compute_block_distortion_stats(
            self._last_in_l,
            self._last_in_r,
            self._last_out_l,
            self._last_out_r,
            lo=lo,
            hi=hi if hi is not None else self._last_frames,
        )

    def process(self, in_l: Any, in_r: Any, frames: int) -> Tuple[Any, Any]:
        if frames <= 0:
            self.advance_frames(0)
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        if not isinstance(in_l, np.ndarray):
            in_l = np.asarray(in_l, dtype=np.float64)
        if not isinstance(in_r, np.ndarray):
            in_r = np.asarray(in_r, dtype=np.float64)
        if len(in_l) > frames:
            in_l = in_l[:frames]
        if len(in_r) > frames:
            in_r = in_r[:frames]

        dist_arr, dist_s = self._eval_param_env("distort", frames, self.distort, clip_min=0.0, clip_max=0.99)
        mix_arr, mix_s = self._eval_param_env("mix", frames, self.mix, clip_min=0.0, clip_max=1.0)
        amp_arr, amp_s = self._eval_param_env("amp", frames, self.amp, clip_min=0.0)
        self._current_frame += frames

        if dist_arr is not None:
            drive: Any = 1.0 + (dist_arr / (1.0 - dist_arr)) * 12.0
            norm: Any = drive / np.sqrt(1.0 + 0.5 * (drive * 0.25) ** 2)
        elif dist_s == self.distort:
            drive = self.drive
            norm = self.norm
        else:
            drive = 1.0 + (dist_s / (1.0 - dist_s)) * 12.0
            norm = drive / math.sqrt(1.0 + 0.5 * (drive * 0.25) ** 2)

        mix: Any = mix_arr if mix_arr is not None else mix_s
        dry: Any = 1.0 - mix
        amp: Any = amp_arr if amp_arr is not None else amp_s

        sat_l = np.tanh(drive * in_l) / norm
        sat_r = np.tanh(drive * in_r) / norm
        out_l = (dry * in_l + mix * sat_l) * amp
        out_r = (dry * in_r + mix * sat_r) * amp
        self._last_in_l = in_l
        self._last_in_r = in_r
        self._last_out_l = out_l
        self._last_out_r = out_r
        self._last_frames = frames
        return out_l, out_r


class BitcrusherFX(FXProcessor):
    """Digital lo-fi bit depth reduction and sample-rate decimation."""

    def __init__(
        self,
        engine_sample_rate: int = 44100,
        bits: float = 8.0,
        sample_rate: float = 10000.0,
        mix: float = 1.0,
        amp: float = 1.0,
        **extra: Any,
    ):
        sample_rate_target = extra.pop("sample_rate_target", None)
        sample_rate_in = extra.pop("sample_rate_in", None)
        super().__init__(engine_sample_rate, **extra)
        self.bits = max(1.0, min(16.0, float(bits)))
        sr_param = (
            sample_rate_target
            if sample_rate_target is not None
            else (sample_rate_in if sample_rate_in is not None else sample_rate)
        )
        self.target_sr = max(100.0, min(float(engine_sample_rate), float(sr_param)))
        self.mix = max(0.0, min(1.0, float(mix)))
        self.amp = float(amp)

        self.levels = 2.0 ** (self.bits - 1.0)
        self.step = max(1, int(round(engine_sample_rate / self.target_sr)))
        if "sample_rate_div" in extra:
            self.step = max(1, int(round(float(extra["sample_rate_div"]))))
        self.tail_seconds = 0.0

        self.counter = 0
        self.hold_l = 0.0
        self.hold_r = 0.0

    def reset(self) -> None:
        self.counter = 0
        self.hold_l = 0.0
        self.hold_r = 0.0
        super().reset()

    def advance_frames(self, frames: int) -> None:
        if frames > 0:
            if self.step > 1:
                self.counter = (self.counter + frames) % self.step
            self._current_frame += frames

    def process(self, in_l: Any, in_r: Any, frames: int) -> Tuple[Any, Any]:
        if frames <= 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        if not isinstance(in_l, np.ndarray):
            in_l = np.asarray(in_l, dtype=np.float64)
        if not isinstance(in_r, np.ndarray):
            in_r = np.asarray(in_r, dtype=np.float64)
        if len(in_l) > frames:
            in_l = in_l[:frames]
        if len(in_r) > frames:
            in_r = in_r[:frames]

        step = self.step
        q = self.levels
        inv_q = 1.0 / q
        mix_arr, mix_s = self._eval_param_env("mix", frames, self.mix, clip_min=0.0, clip_max=1.0)
        amp_arr, amp_s = self._eval_param_env("amp", frames, self.amp, clip_min=0.0)
        self._current_frame += frames
        mix: Any = mix_arr if mix_arr is not None else mix_s
        dry: Any = 1.0 - mix
        amp: Any = amp_arr if amp_arr is not None else amp_s
        cnt = self.counter
        hl = self.hold_l
        hr = self.hold_r

        if step <= 1:
            ql = np.rint(in_l * q) * inv_q
            qr = np.rint(in_r * q) * inv_q
            self.hold_l = float(ql[-1])
            self.hold_r = float(qr[-1])
            self.counter = 0
        else:
            rem = (step - (cnt % step)) % step
            if rem >= frames:
                ql = np.full(frames, hl, dtype=np.float64)
                qr = np.full(frames, hr, dtype=np.float64)
            else:
                upd_l = np.rint(in_l[rem:frames:step] * q) * inv_q
                upd_r = np.rint(in_r[rem:frames:step] * q) * inv_q
                n_upd = len(upd_l)
                if rem == 0:
                    vals_l = upd_l
                    vals_r = upd_r
                    reps = np.full(n_upd, step, dtype=np.intp)
                    reps[-1] = frames - (n_upd - 1) * step
                else:
                    vals_l = np.empty(n_upd + 1, dtype=np.float64)
                    vals_l[0] = hl
                    vals_l[1:] = upd_l
                    vals_r = np.empty(n_upd + 1, dtype=np.float64)
                    vals_r[0] = hr
                    vals_r[1:] = upd_r
                    reps = np.full(n_upd + 1, step, dtype=np.intp)
                    reps[0] = rem
                    reps[-1] = frames - rem - (n_upd - 1) * step
                ql = np.repeat(vals_l, reps)
                qr = np.repeat(vals_r, reps)
                self.hold_l = float(upd_l[-1])
                self.hold_r = float(upd_r[-1])
            self.counter = (cnt + frames) % step

        out_l = (dry * in_l + mix * ql) * amp
        out_r = (dry * in_r + mix * qr) * amp
        self._settled = abs(self.hold_l) < 1e-15 and abs(self.hold_r) < 1e-15
        return out_l, out_r


class FlangerFX(FXProcessor):
    """Modulated delay line with sine LFO for sweeping flange/chorus."""

    def __init__(
        self,
        sample_rate: int,
        phase: float = 1.0,
        depth: float = 0.003,
        delay: float = 0.002,
        decay: float = 0.4,
        mix: float = 0.5,
        amp: float = 1.0,
        **extra: Any,
    ):
        super().__init__(sample_rate, **extra)
        self.phase_period = max(0.01, float(phase))
        self.depth_sec = max(0.0001, float(depth))
        self.delay_sec = max(0.0001, float(delay))
        self.decay = max(0.0, min(0.9, float(decay)))
        self.mix = max(0.0, min(1.0, float(mix)))
        self.amp = float(amp)

        self.tail_seconds = 0.5
        max_delay_sec = self.delay_sec + self.depth_sec + 0.005
        self.buf_len = max(16, int(round(max_delay_sec * sample_rate)))
        self.buf_l = np.zeros(self.buf_len, dtype=np.float64)
        self.buf_r = np.zeros(self.buf_len, dtype=np.float64)
        self.write_pos = 0

        self.lfo_phase = 0.0
        self._frame_pos = 0
        self._clock = extra.get("_clock")
        self._start_beat = float(extra.get("_start_beat", 0.0))
        self._start_time = float(extra.get("_start_time", 0.0))
        self._phase_beats: Optional[float] = (
            float(extra["_phase_beats"])
            if "_phase_beats" in extra and extra["_phase_beats"] is not None
            else None
        )
        self._initial_start_frame = int(round(self._start_time * sample_rate))
        self._current_frame = self._initial_start_frame
        self.lfo_inc = (2.0 * math.pi) / (self.phase_period * sample_rate)
        self.base_delay = self.delay_sec * sample_rate
        self.mod_depth = self.depth_sec * sample_rate

    def reset(self) -> None:
        self.buf_l.fill(0.0)
        self.buf_r.fill(0.0)
        self.write_pos = 0
        self.lfo_phase = 0.0
        self._frame_pos = 0
        super().reset()
        self._current_frame = self._initial_start_frame

    def advance_frames(self, frames: int) -> None:
        if frames > 0:
            self.write_pos = (self.write_pos + frames) % self.buf_len
            self._frame_pos += frames
            self._current_frame += frames
            self.lfo_phase = (self._frame_pos * self.lfo_inc) % (2.0 * math.pi)

    def process(self, in_l: Any, in_r: Any, frames: int) -> Tuple[Any, Any]:
        if frames <= 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        if not isinstance(in_l, np.ndarray):
            in_l = np.asarray(in_l, dtype=np.float64)
        if not isinstance(in_r, np.ndarray):
            in_r = np.asarray(in_r, dtype=np.float64)
        if len(in_l) > frames:
            in_l = in_l[:frames]
        if len(in_r) > frames:
            in_r = in_r[:frames]

        if self._settled and not np.any(in_l) and not np.any(in_r):
            self.advance_frames(frames)
            return np.zeros(frames, dtype=np.float64), np.zeros(frames, dtype=np.float64)

        buf_l, buf_r = self.buf_l, self.buf_r
        buf_len = self.buf_len
        w = self.write_pos
        fpos = self._frame_pos
        lfo_inc = self.lfo_inc
        base_d = self.base_delay
        mod_d = self.mod_depth
        fb = self.decay
        mix_arr, mix_s = self._eval_param_env("mix", frames, self.mix, clip_min=0.0, clip_max=1.0)
        amp_arr, amp_s = self._eval_param_env("amp", frames, self.amp, clip_min=0.0)
        mix: Any = mix_arr if mix_arr is not None else mix_s
        dry: Any = 1.0 - mix
        amp: Any = amp_arr if amp_arr is not None else amp_s

        n_int = np.arange(frames, dtype=np.intp)
        if self._clock is not None and self._phase_beats is not None:
            b_arr = _clock_beats_for_frames(self._clock, self._current_frame, frames, self.sample_rate)
            lfo_arr = (2.0 * math.pi) * ((b_arr - self._start_beat) / max(1e-6, self._phase_beats))
        else:
            lfo_arr = (fpos + n_int.astype(np.float64)) * lfo_inc
        w_arr = (w + n_int) % buf_len
        w_flt = w_arr.astype(np.float64)
        pos_int = buf_len + n_int - w_arr

        idx_l_mod = w_flt - (base_d + mod_d * (0.5 + 0.5 * np.sin(lfo_arr)))
        i0_l_mod = np.floor(idx_l_mod).astype(np.intp)
        f_l_all = idx_l_mod - i0_l_mod
        omf_l_all = 1.0 - f_l_all
        i0_l_all = pos_int + i0_l_mod

        idx_r_mod = w_flt - (base_d + mod_d * (0.5 + 0.5 * np.cos(lfo_arr)))
        i0_r_mod = np.floor(idx_r_mod).astype(np.intp)
        f_r_all = idx_r_mod - i0_r_mod
        omf_r_all = 1.0 - f_r_all
        i0_r_all = pos_int + i0_r_mod

        total_len = buf_len + frames
        work_l = np.empty(total_len, dtype=np.float64)
        work_r = np.empty(total_len, dtype=np.float64)
        tail = buf_len - w
        work_l[:tail] = buf_l[w:]
        work_l[tail:buf_len] = buf_l[:w]
        work_r[:tail] = buf_r[w:]
        work_r[tail:buf_len] = buf_r[:w]

        work_l_next = work_l[1:]
        work_r_next = work_r[1:]

        if fb == 0.0:
            work_l[buf_len:] = in_l
            work_r[buf_len:] = in_r
            dl_all = omf_l_all * work_l[i0_l_all] + f_l_all * work_l_next[i0_l_all]
            dr_all = omf_r_all * work_r[i0_r_all] + f_r_all * work_r_next[i0_r_all]
        else:
            dl_all = np.empty(frames, dtype=np.float64)
            dr_all = np.empty(frames, dtype=np.float64)
            max_step = max(
                1,
                min(
                    int(math.floor(base_d)),
                    buf_len - int(math.ceil(base_d + mod_d)) - 1,
                ),
            )
            for offset in range(0, frames, max_step):
                end = min(frames, offset + max_step)
                sl = slice(offset, end)
                i0l = i0_l_all[sl]
                i0r = i0_r_all[sl]
                dl = omf_l_all[sl] * work_l[i0l] + f_l_all[sl] * work_l_next[i0l]
                dr = omf_r_all[sl] * work_r[i0r] + f_r_all[sl] * work_r_next[i0r]
                dl_all[sl] = dl
                dr_all[sl] = dr
                work_l[buf_len + offset : buf_len + end] = in_l[sl] + fb * dl
                work_r[buf_len + offset : buf_len + end] = in_r[sl] + fb * dr

        w_new = (w + frames) % buf_len
        last_l = work_l[frames : frames + buf_len]
        last_r = work_r[frames : frames + buf_len]
        tail_new = buf_len - w_new
        buf_l[w_new:] = last_l[:tail_new]
        buf_l[:w_new] = last_l[tail_new:]
        buf_r[w_new:] = last_r[:tail_new]
        buf_r[:w_new] = last_r[tail_new:]

        self.write_pos = w_new
        self._frame_pos = fpos + frames
        self._current_frame += frames
        self.lfo_phase = float(lfo_arr[-1] % (2.0 * math.pi)) if frames > 0 else self.lfo_phase
        if float(np.max(np.abs(buf_l))) < 1e-15 and float(np.max(np.abs(buf_r))) < 1e-15:
            buf_l.fill(0.0)
            buf_r.fill(0.0)
            self._settled = True
        else:
            self._settled = False
        out_l = (dry * in_l + mix * dl_all) * amp
        out_r = (dry * in_r + mix * dr_all) * amp
        return out_l, out_r


_BUTTERWORTH_24_K1 = 2.0 * math.sin(3.0 * math.pi / 8.0)  # 1 / Q1, Q1 ≈ 0.5411961001
_BUTTERWORTH_24_K2 = 2.0 * math.sin(math.pi / 8.0)  # 1 / Q2, Q2 ≈ 1.3065629649


def _validate_filter_slope(slope: Any, mode: str = "lpf") -> int:
    """Validate `slope` for `lpf`, `hpf`, and `bpf` (`12` or `24` dB/oct; `bpf` supports `12` only)."""
    m = mode.lower()
    if m == "bpf":
        if (
            isinstance(slope, bool)
            or not isinstance(slope, (int, float, np.integer, np.floating))
            or (isinstance(slope, (float, np.floating)) and (not math.isfinite(float(slope)) or not float(slope).is_integer()))
            or int(slope) != 12
        ):
            raise ValueError(
                f"fx('bpf') only supports slope=12 (slope=24 is for lpf and hpf), got slope={slope!r}"
            )
        return 12
    if isinstance(slope, bool) or not isinstance(slope, (int, float, np.integer, np.floating)):
        raise ValueError(
            f"fx({m!r}) slope must be 12 or 24 (valid choices: (12, 24)), got {slope!r}"
        )
    if isinstance(slope, (float, np.floating)):
        f_slope = float(slope)
        if not math.isfinite(f_slope) or not f_slope.is_integer():
            raise ValueError(
                f"fx({m!r}) slope must be 12 or 24 (valid choices: (12, 24)), got {slope!r}"
            )
        slope_int = int(f_slope)
    else:
        slope_int = int(slope)
    if slope_int not in (12, 24):
        raise ValueError(
            f"fx({m!r}) slope must be 12 or 24 (valid choices: (12, 24)), got {slope!r}"
        )
    return slope_int


def _svf_precompute_stage(
    g: float,
    k: float,
    denom: float,
    a_v1: float,
    a_v2: float,
    a_x: float,
    max_chunk: int = 4096,
) -> Dict[str, Any]:
    """Precompute complex 1-pole diagonalization parameters for a 2-state TPT SVF stage.

    With complex state z[n] = s1[n] + (0.5*k + i*sigma)*s2[n], the 2x2 real SVF
    state recurrence s[n+1] = A*s[n] + B*x[n] becomes a scalar complex recurrence
    z[n+1] = lam * z[n] + gamma * x[n], and any linear output combination
    a_v1*v1[n] + a_v2*v2[n] + a_x*x[n] is recovered as Re(c_state * z[n+1]) + d_in * x[n].
    """
    sigma = 0.5 * math.sqrt(max(1e-12, 4.0 - k * k))
    w2 = complex(0.5 * k, sigma)
    lam = complex(1.0 - g * g, 2.0 * g * sigma) / denom
    gamma = (2.0 * g * (1.0 + g * w2)) / denom
    inv_lam = 1.0 / lam
    c_mu = complex(a_v1, -(a_v2 - 0.5 * k * a_v1) / sigma)
    c_state = 0.5 * c_mu * (1.0 + inv_lam)
    d_in = a_x - 0.5 * (c_mu * gamma * inv_lam).real
    neg_log_r = -math.log(max(abs(lam), 1e-30))
    chunk = min(max_chunk, max(1, int(500.0 / max(neg_log_r, 1e-12))))
    return {
        "sigma": sigma,
        "w2": w2,
        "lam": lam,
        "gamma": gamma,
        "c_state": c_state,
        "d_in": d_in,
        "chunk": chunk,
        "decay": None,
        "g_inv_d": None,
    }


def _svf_ensure_tables(stage: Dict[str, Any], n_frames: int) -> Tuple[np.ndarray, np.ndarray]:
    """Ensure precomputed complex exponential tables cover up to min(n_frames, chunk)."""
    chunk = stage["chunk"]
    target = min(max(n_frames, min(4096, chunk)), chunk)
    decay = stage["decay"]
    if decay is None or len(decay) < target:
        decay = np.cumprod(np.full(target, stage["lam"], dtype=np.complex128))
        g_inv_d = stage["gamma"] / decay
        stage["decay"] = decay
        stage["g_inv_d"] = g_inv_d
    return stage["decay"], stage["g_inv_d"]


def _svf_process_static_stage(
    stage: Dict[str, Any],
    k: float,
    in_l: np.ndarray,
    in_r: np.ndarray,
    frames: int,
    s1_l: float,
    s2_l: float,
    s1_r: float,
    s2_r: float,
) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Run one static-cutoff TPT SVF stage on stereo buffers."""
    sigma = stage["sigma"]
    w2 = stage["w2"]
    chunk = stage["chunk"]
    c_state = stage["c_state"]
    d_in = stage["d_in"]
    decay, g_inv_d = _svf_ensure_tables(stage, frames)

    zl = s1_l + w2 * s2_l
    zr = s1_r + w2 * s2_r

    if frames <= chunk:
        d = decay[:frames]
        gid = g_inv_d[:frames]
        zl_next = (zl + np.cumsum(in_l * gid)) * d
        zr_next = (zr + np.cumsum(in_r * gid)) * d
        fl = (c_state * zl_next).real + d_in * in_l
        fr = (c_state * zr_next).real + d_in * in_r
        zl = zl_next[-1]
        zr = zr_next[-1]
    else:
        fl = np.empty(frames, dtype=np.float64)
        fr = np.empty(frames, dtype=np.float64)
        for lo in range(0, frames, chunk):
            hi = min(lo + chunk, frames)
            c = hi - lo
            d = decay[:c]
            gid = g_inv_d[:c]
            xl_c = in_l[lo:hi]
            xr_c = in_r[lo:hi]
            zl_next = (zl + np.cumsum(xl_c * gid)) * d
            zr_next = (zr + np.cumsum(xr_c * gid)) * d
            fl[lo:hi] = (c_state * zl_next).real + d_in * xl_c
            fr[lo:hi] = (c_state * zr_next).real + d_in * xr_c
            zl = zl_next[-1]
            zr = zr_next[-1]

    s2_l = float(zl.imag / sigma)
    s1_l = float(zl.real - 0.5 * k * s2_l)
    s2_r = float(zr.imag / sigma)
    s1_r = float(zr.real - 0.5 * k * s2_r)
    return fl, fr, s1_l, s2_l, s1_r, s2_r


def _svf_process_sweep_stage(
    stage: Dict[str, Any],
    k: float,
    mode: str,
    g_arr: np.ndarray,
    in_l: np.ndarray,
    in_r: np.ndarray,
    frames: int,
    s1_l: float,
    s2_l: float,
    s1_r: float,
    s2_r: float,
) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Run one time-varying (`cutoff_end`) TPT SVF stage on stereo buffers."""
    sigma = stage["sigma"]
    w2 = stage["w2"]
    denom_arr = 1.0 + g_arr * (g_arr + k)
    lam_arr = ((1.0 - g_arr * g_arr) + 1j * (2.0 * sigma * g_arr)) / denom_arr
    gamma_arr = (2.0 * g_arr * (1.0 + w2 * g_arr)) / denom_arr
    ul_arr = gamma_arr * in_l
    ur_arr = gamma_arr * in_r

    zl = s1_l + w2 * s2_l
    zr = s1_r + w2 * s2_r
    zl_next_all = np.empty(frames, dtype=np.complex128)
    zr_next_all = np.empty(frames, dtype=np.complex128)
    zl_prev_all = np.empty(frames, dtype=np.complex128)
    zr_prev_all = np.empty(frames, dtype=np.complex128)

    # Time-varying complex 1-pole solved in 128-frame sub-blocks so cumulative
    # product P never underflows even at high cutoff and low resonance.
    sweep_chunk = 128
    for lo in range(0, frames, sweep_chunk):
        hi = min(lo + sweep_chunk, frames)
        P = np.cumprod(lam_arr[lo:hi])
        inv_P = 1.0 / P
        zn_l = (zl + np.cumsum(ul_arr[lo:hi] * inv_P)) * P
        zn_r = (zr + np.cumsum(ur_arr[lo:hi] * inv_P)) * P
        zl_next_all[lo:hi] = zn_l
        zr_next_all[lo:hi] = zn_r
        zl_prev_all[lo] = zl
        zr_prev_all[lo] = zr
        if hi - lo > 1:
            zl_prev_all[lo + 1 : hi] = zn_l[:-1]
            zr_prev_all[lo + 1 : hi] = zn_r[:-1]
        zl = zn_l[-1]
        zr = zn_r[-1]

    mu_l = 0.5 * (zl_prev_all + zl_next_all)
    mu_r = 0.5 * (zr_prev_all + zr_next_all)
    v2_l = mu_l.imag / sigma
    v2_r = mu_r.imag / sigma
    if mode == "lpf":
        fl, fr = v2_l, v2_r
    else:
        v1_l = mu_l.real - 0.5 * k * v2_l
        v1_r = mu_r.real - 0.5 * k * v2_r
        if mode == "hpf":
            fl = in_l - k * v1_l - v2_l
            fr = in_r - k * v1_r - v2_r
        else:
            fl, fr = v1_l, v1_r

    s2_l = float(zl.imag / sigma)
    s1_l = float(zl.real - 0.5 * k * s2_l)
    s2_r = float(zr.imag / sigma)
    s1_r = float(zr.real - 0.5 * k * s2_r)
    return fl, fr, s1_l, s2_l, s1_r, s2_r


_SVF_RES_SUBBLOCK = 32


def _svf_run_subblock_scalar_k(
    mode: str,
    k_val: float,
    g_slice: Any,
    xl: np.ndarray,
    xr: np.ndarray,
    s1_l: float,
    s2_l: float,
    s1_r: float,
    s2_r: float,
) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Run one short sub-block (<= 32 frames) with constant `k_val` and scalar or per-sample `g_slice`."""
    m = len(xl)
    sigma = 0.5 * math.sqrt(max(1e-12, 4.0 - k_val * k_val))
    w2 = complex(0.5 * k_val, sigma)
    denom = 1.0 + g_slice * (g_slice + k_val)
    lam = ((1.0 - g_slice * g_slice) + 1j * (2.0 * sigma * g_slice)) / denom
    gamma = (2.0 * g_slice * (1.0 + w2 * g_slice)) / denom
    lam_arr = lam if isinstance(lam, np.ndarray) else np.full(m, lam, dtype=np.complex128)
    P = np.cumprod(lam_arr)
    inv_P = 1.0 / P
    zl0 = s1_l + w2 * s2_l
    zr0 = s1_r + w2 * s2_r
    zl_next = (zl0 + np.cumsum((gamma * xl) * inv_P)) * P
    zr_next = (zr0 + np.cumsum((gamma * xr) * inv_P)) * P
    zl_prev = np.empty(m, dtype=np.complex128)
    zr_prev = np.empty(m, dtype=np.complex128)
    zl_prev[0] = zl0
    zr_prev[0] = zr0
    if m > 1:
        zl_prev[1:] = zl_next[:-1]
        zr_prev[1:] = zr_next[:-1]
    mu_l = 0.5 * (zl_prev + zl_next)
    mu_r = 0.5 * (zr_prev + zr_next)
    v2_l = mu_l.imag / sigma
    v2_r = mu_r.imag / sigma
    if mode == "lpf":
        fl, fr = v2_l, v2_r
    else:
        v1_l = mu_l.real - 0.5 * k_val * v2_l
        v1_r = mu_r.real - 0.5 * k_val * v2_r
        if mode == "hpf":
            fl = xl - k_val * v1_l - v2_l
            fr = xr - k_val * v1_r - v2_r
        else:
            fl, fr = v1_l, v1_r
    zl_end = zl_next[-1]
    zr_end = zr_next[-1]
    s2_l_new = float(zl_end.imag / sigma)
    s1_l_new = float(zl_end.real - 0.5 * k_val * s2_l_new)
    s2_r_new = float(zr_end.imag / sigma)
    s1_r_new = float(zr_end.real - 0.5 * k_val * s2_r_new)
    return fl, fr, s1_l_new, s2_l_new, s1_r_new, s2_r_new


def _svf_process_tv_res_stage(
    mode: str,
    f0: int,
    frames: int,
    g_arr: Optional[np.ndarray],
    g_scalar: float,
    res_pts: Sequence[Tuple[float, float]],
    in_l: np.ndarray,
    in_r: np.ndarray,
    s1_l: float,
    s2_l: float,
    s1_r: float,
    s2_r: float,
) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Run one slope=12 TPT SVF stage with global-grid-anchored time-varying `res` (and optional per-sample `g`)."""
    sb = _SVF_RES_SUBBLOCK
    fl = np.empty(frames, dtype=np.float64)
    fr = np.empty(frames, dtype=np.float64)

    rem_lead = f0 % sb
    lead_end = min(frames, sb - rem_lead) if rem_lead != 0 else 0
    if lead_end > 0:
        g_grid = float((f0 // sb) * sb)
        res_v = float(
            _eval_fx_env_at_coords(
                res_pts, np.array([g_grid], dtype=np.float64), clip_min=0.0, clip_max=0.95
            )[0]
        )
        k_val = max(0.01, 1.0 - res_v)
        g_sl = g_arr[:lead_end] if g_arr is not None else g_scalar
        fl[:lead_end], fr[:lead_end], s1_l, s2_l, s1_r, s2_r = _svf_run_subblock_scalar_k(
            mode, k_val, g_sl, in_l[:lead_end], in_r[:lead_end], s1_l, s2_l, s1_r, s2_r
        )

    mid_start = lead_end
    n_full = (frames - mid_start) // sb
    mid_end = mid_start + n_full * sb
    if n_full > 0:
        grid_coords = float(f0 + mid_start) + np.arange(n_full, dtype=np.float64) * float(sb)
        res_full = _eval_fx_env_at_coords(res_pts, grid_coords, clip_min=0.0, clip_max=0.95)
        k_full = np.maximum(0.01, 1.0 - res_full)
        k_col = k_full[:, None]
        sig_col = 0.5 * np.sqrt(np.maximum(1e-12, 4.0 - k_col * k_col))
        w2_col = 0.5 * k_col + 1j * sig_col
        xl_mat = in_l[mid_start:mid_end].reshape(n_full, sb)
        xr_mat = in_r[mid_start:mid_end].reshape(n_full, sb)
        g_mat: Any = g_arr[mid_start:mid_end].reshape(n_full, sb) if g_arr is not None else g_scalar
        denom = 1.0 + g_mat * (g_mat + k_col)
        lam = ((1.0 - g_mat * g_mat) + 1j * (2.0 * sig_col * g_mat)) / denom
        if not isinstance(g_mat, np.ndarray):
            lam = np.broadcast_to(lam, (n_full, sb))
        gamma = (2.0 * g_mat * (1.0 + w2_col * g_mat)) / denom
        P = np.cumprod(lam, axis=1)
        inv_P = 1.0 / P
        zl_part = np.cumsum((gamma * xl_mat) * inv_P, axis=1) * P
        zr_part = np.cumsum((gamma * xr_mat) * inv_P, axis=1) * P

        p_end = P[:, -1].tolist()
        zlp_end = zl_part[:, -1].tolist()
        zrp_end = zr_part[:, -1].tolist()
        k_list = k_full.tolist()
        sig_list = sig_col[:, 0].tolist()
        w2_list = w2_col[:, 0].tolist()
        zl_inits = [0j] * n_full
        zr_inits = [0j] * n_full
        for b in range(n_full):
            w2 = w2_list[b]
            sig = sig_list[b]
            kb = k_list[b]
            zl0 = s1_l + w2 * s2_l
            zr0 = s1_r + w2 * s2_r
            zl_inits[b] = zl0
            zr_inits[b] = zr0
            zl_end = zl0 * p_end[b] + zlp_end[b]
            zr_end = zr0 * p_end[b] + zrp_end[b]
            s2_l = zl_end.imag / sig
            s1_l = zl_end.real - 0.5 * kb * s2_l
            s2_r = zr_end.imag / sig
            s1_r = zr_end.real - 0.5 * kb * s2_r

        zl_in_arr = np.asarray(zl_inits, dtype=np.complex128)[:, None]
        zr_in_arr = np.asarray(zr_inits, dtype=np.complex128)[:, None]
        zl_next = zl_part + zl_in_arr * P
        zr_next = zr_part + zr_in_arr * P
        zl_prev = np.empty_like(zl_next)
        zr_prev = np.empty_like(zr_next)
        zl_prev[:, 0] = zl_in_arr[:, 0]
        zr_prev[:, 0] = zr_in_arr[:, 0]
        zl_prev[:, 1:] = zl_next[:, :-1]
        zr_prev[:, 1:] = zr_next[:, :-1]
        mu_l = 0.5 * (zl_prev + zl_next)
        mu_r = 0.5 * (zr_prev + zr_next)
        v2_l = mu_l.imag / sig_col
        v2_r = mu_r.imag / sig_col
        if mode == "lpf":
            fl[mid_start:mid_end] = v2_l.ravel()
            fr[mid_start:mid_end] = v2_r.ravel()
        else:
            v1_l = mu_l.real - 0.5 * k_col * v2_l
            v1_r = mu_r.real - 0.5 * k_col * v2_r
            if mode == "hpf":
                fl[mid_start:mid_end] = (xl_mat - k_col * v1_l - v2_l).ravel()
                fr[mid_start:mid_end] = (xr_mat - k_col * v1_r - v2_r).ravel()
            else:
                fl[mid_start:mid_end] = v1_l.ravel()
                fr[mid_start:mid_end] = v1_r.ravel()

    if mid_end < frames:
        g_grid = float(f0 + mid_end)
        res_v = float(
            _eval_fx_env_at_coords(
                res_pts, np.array([g_grid], dtype=np.float64), clip_min=0.0, clip_max=0.95
            )[0]
        )
        k_val = max(0.01, 1.0 - res_v)
        g_sl = g_arr[mid_end:] if g_arr is not None else g_scalar
        fl[mid_end:], fr[mid_end:], s1_l, s2_l, s1_r, s2_r = _svf_run_subblock_scalar_k(
            mode, k_val, g_sl, in_l[mid_end:], in_r[mid_end:], s1_l, s2_l, s1_r, s2_r
        )

    return fl, fr, s1_l, s2_l, s1_r, s2_r


class FilterFX(FXProcessor):
    """Simper / TPT State Variable Filter (SVF) for LPF, HPF, and BPF (`slope=12` or `24` dB/oct).
    At `slope=12` (the 12 dB/oct SVF default), `res=0` corresponds to `Q = 1.0` (`k = 1 - res`,
    producing a +1.25 dB peak near `cutoff`, never flat). At `slope=24` (`lpf` and `hpf` only),
    cascades two Butterworth biquad stages (`Q = 0.54` and `1.31` per stage) for a flat passband
    (-3 dB at `cutoff`, -24 dB/oct rolloff) regardless of `res`.
    """

    def __init__(
        self,
        sample_rate: int,
        mode: str = "lpf",
        cutoff: Union[int, float, str] = 80,
        cutoff_end: Optional[Union[int, float, str]] = None,
        res: float = 0.0,
        slope: int = 12,
        mix: float = 1.0,
        amp: float = 1.0,
        **extra: Any,
    ):
        super().__init__(sample_rate, **extra)
        self.mode = mode.lower()
        self.slope = _validate_filter_slope(slope, mode=self.mode)
        self.cutoff_hz = _to_hz(cutoff)
        self.cutoff_end_hz = _to_hz(cutoff_end) if cutoff_end is not None else None
        if (
            isinstance(res, bool)
            or not isinstance(res, (int, float))
            or not math.isfinite(float(res))
            or float(res) < 0.0
            or float(res) >= 1.0
        ):
            raise ValueError(f"res must be in [0.0, 1.0), got {res!r}")
        self.res = max(0.0, min(0.95, float(res)))
        self.mix = max(0.0, min(1.0, float(mix)))
        self.amp = float(amp)

        fc = min(0.49 * sample_rate, max(10.0, self.cutoff_hz))
        self.g = math.tan(math.pi * fc / sample_rate)
        self.tail_seconds = 0.1

        if self.slope == 12:
            self.k = max(0.01, 1.0 - self.res)
            self.denom = 1.0 + self.g * (self.g + self.k)
            self.f = self.g
            self.q = self.k
            if self.mode == "lpf":
                a_v1, a_v2, a_x = 0.0, 1.0, 0.0
            elif self.mode == "hpf":
                a_v1, a_v2, a_x = -self.k, -1.0, 1.0
            else:
                a_v1, a_v2, a_x = 1.0, 0.0, 0.0
            self._svf_stage = _svf_precompute_stage(
                self.g, self.k, self.denom, a_v1, a_v2, a_x
            )
            self._svf_stage2: Optional[Dict[str, Any]] = None
        else:
            k1 = _BUTTERWORTH_24_K1
            k2 = _BUTTERWORTH_24_K2
            self.k = k1
            self.denom = 1.0 + self.g * (self.g + k1)
            self.f = self.g
            self.q = self.k
            denom2 = 1.0 + self.g * (self.g + k2)
            if self.mode == "lpf":
                a_v1_1, a_v2_1, a_x_1 = 0.0, 1.0, 0.0
                a_v1_2, a_v2_2, a_x_2 = 0.0, 1.0, 0.0
            else:
                a_v1_1, a_v2_1, a_x_1 = -k1, -1.0, 1.0
                a_v1_2, a_v2_2, a_x_2 = -k2, -1.0, 1.0
            st1 = _svf_precompute_stage(self.g, k1, self.denom, a_v1_1, a_v2_1, a_x_1)
            st2 = _svf_precompute_stage(self.g, k2, denom2, a_v1_2, a_v2_2, a_x_2)
            # Round chunk down to a power of 2 so 4096-frame block boundaries align identically
            st1["chunk"] = 1 << (st1["chunk"].bit_length() - 1)
            st2["chunk"] = 1 << (st2["chunk"].bit_length() - 1)
            self._svf_stage = st1
            self._svf_stage2 = st2

        self.s1_l = 0.0
        self.s2_l = 0.0
        self.s1_r = 0.0
        self.s2_r = 0.0
        self.s1_b_l = 0.0
        self.s2_b_l = 0.0
        self.s1_b_r = 0.0
        self.s2_b_r = 0.0

        self.total_duration_frames: Optional[int] = None
        self.current_frame = 0
        self._clock = extra.get("_clock")
        self._start_beat = float(extra.get("_start_beat", 0.0))
        self._start_time = float(extra.get("_start_time", 0.0))
        self._end_time = float(extra.get("_end_time", 0.0))
        self._start_frame = int(round(self._start_time * sample_rate))
        self._current_frame = self._start_frame

    def set_duration_frames(self, frames: int) -> None:
        self.total_duration_frames = max(1, int(frames))

    def reset(self) -> None:
        self.s1_l = 0.0
        self.s2_l = 0.0
        self.s1_r = 0.0
        self.s2_r = 0.0
        self.s1_b_l = 0.0
        self.s2_b_l = 0.0
        self.s1_b_r = 0.0
        self.s2_b_r = 0.0
        self.current_frame = 0
        super().reset()
        self._current_frame = self._start_frame

    def advance_frames(self, frames: int) -> None:
        if frames > 0:
            self.current_frame += frames
            self._current_frame += frames

    def process(self, in_l: Any, in_r: Any, frames: int) -> Tuple[Any, Any]:
        if frames <= 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        if not isinstance(in_l, np.ndarray):
            in_l = np.asarray(in_l, dtype=np.float64)
        if not isinstance(in_r, np.ndarray):
            in_r = np.asarray(in_r, dtype=np.float64)
        if len(in_l) > frames:
            in_l = in_l[:frames]
        if len(in_r) > frames:
            in_r = in_r[:frames]

        s1_l, s2_l = self.s1_l, self.s2_l
        s1_r, s2_r = self.s1_r, self.s2_r
        stage2 = self._svf_stage2

        # Silent-block fast path when input is zero and filter states have settled
        state_mag = abs(s1_l) + abs(s2_l) + abs(s1_r) + abs(s2_r)
        if stage2 is not None:
            state_mag += (
                abs(self.s1_b_l) + abs(self.s2_b_l) + abs(self.s1_b_r) + abs(self.s2_b_r)
            )
        if state_mag < 1e-15 and not np.any(in_l) and not np.any(in_r):
            self.s1_l = self.s2_l = self.s1_r = self.s2_r = 0.0
            if stage2 is not None:
                self.s1_b_l = self.s2_b_l = self.s1_b_r = self.s2_b_r = 0.0
            self.current_frame += frames
            self._current_frame += frames
            self._settled = True
            return np.zeros(frames, dtype=np.float64), np.zeros(frames, dtype=np.float64)

        k = self.k
        mix_arr, mix_s = self._eval_param_env("mix", frames, self.mix, clip_min=0.0, clip_max=1.0)
        amp_arr, amp_s = self._eval_param_env("amp", frames, self.amp, clip_min=0.0)
        mix: Any = mix_arr if mix_arr is not None else mix_s
        dry: Any = 1.0 - mix
        amp: Any = amp_arr if amp_arr is not None else amp_s
        mode = self.mode
        stage = self._svf_stage
        sr = self.sample_rate
        f0 = self._current_frame

        has_cutoff_env = self._has_param_env("cutoff")
        has_res_env = self._has_param_env("res") and self.slope == 12
        legacy_sweep = (
            not has_cutoff_env
            and self.cutoff_end_hz is not None
            and self.total_duration_frames is not None
        )

        g_arr: Optional[np.ndarray] = None
        if has_cutoff_env:
            fc_arr, fc_s = self._eval_param_env(
                "cutoff",
                frames,
                self.cutoff_hz,
                start_frame=f0,
                log_interp=True,
                clip_min=10.0,
                clip_max=0.49 * sr,
            )
            if fc_arr is not None:
                g_arr = np.tan((math.pi / sr) * fc_arr)
            else:
                g_arr = np.full(frames, math.tan(math.pi * fc_s / sr), dtype=np.float64)
        elif legacy_sweep:
            c_start = self.cutoff_hz
            c_end = self.cutoff_end_hz if self.cutoff_end_hz is not None else c_start
            tot = self.total_duration_frames if self.total_duration_frames is not None else 1
            if self._clock is not None and _clock_has_variable_tempo(self._clock):
                clk = _resolve_active_clock(self._clock)
                sec_to_beat = (
                    clk._seconds_to_beat_unlocked
                    if hasattr(clk, "_seconds_to_beat_unlocked")
                    else clk.seconds_to_beat
                )
                b0 = sec_to_beat(self._start_time)
                b1 = sec_to_beat(self._start_time + (tot / float(sr)))
                if b1 > b0 + 1e-6:
                    b_arr = _clock_beats_for_frames(clk, f0, frames, sr)
                    p = np.clip((b_arr - b0) / (b1 - b0), 0.0, 1.0)
                else:
                    rel_cur = max(0, f0 - self._start_frame)
                    p = np.clip((rel_cur + np.arange(frames, dtype=np.float64)) / tot, 0.0, 1.0)
            else:
                rel_cur = max(0, f0 - self._start_frame)
                p = np.clip((rel_cur + np.arange(frames, dtype=np.float64)) / tot, 0.0, 1.0)
            fc = np.clip(c_start + (c_end - c_start) * p, 10.0, 0.49 * sr)
            g_arr = np.tan((math.pi / sr) * fc)

        if has_res_env:
            fl, fr, s1_l, s2_l, s1_r, s2_r = _svf_process_tv_res_stage(
                mode,
                f0,
                frames,
                g_arr,
                self.g,
                self._param_env_frames["res"],
                in_l,
                in_r,
                s1_l,
                s2_l,
                s1_r,
                s2_r,
            )
        elif g_arr is not None:
            fl, fr, s1_l, s2_l, s1_r, s2_r = _svf_process_sweep_stage(
                stage, k, mode, g_arr, in_l, in_r, frames, s1_l, s2_l, s1_r, s2_r
            )
            if stage2 is not None:
                fl, fr, s1_b_l, s2_b_l, s1_b_r, s2_b_r = _svf_process_sweep_stage(
                    stage2,
                    _BUTTERWORTH_24_K2,
                    mode,
                    g_arr,
                    fl,
                    fr,
                    frames,
                    self.s1_b_l,
                    self.s2_b_l,
                    self.s1_b_r,
                    self.s2_b_r,
                )
        else:
            fl, fr, s1_l, s2_l, s1_r, s2_r = _svf_process_static_stage(
                stage, k, in_l, in_r, frames, s1_l, s2_l, s1_r, s2_r
            )
            if stage2 is not None:
                fl, fr, s1_b_l, s2_b_l, s1_b_r, s2_b_r = _svf_process_static_stage(
                    stage2,
                    _BUTTERWORTH_24_K2,
                    fl,
                    fr,
                    frames,
                    self.s1_b_l,
                    self.s2_b_l,
                    self.s1_b_r,
                    self.s2_b_r,
                )

        if stage2 is None:
            if abs(s1_l) + abs(s2_l) + abs(s1_r) + abs(s2_r) < 1e-15:
                self.s1_l = self.s2_l = self.s1_r = self.s2_r = 0.0
                self._settled = True
            else:
                self.s1_l, self.s2_l = s1_l, s2_l
                self.s1_r, self.s2_r = s1_r, s2_r
                self._settled = False
        else:
            if (
                abs(s1_l)
                + abs(s2_l)
                + abs(s1_r)
                + abs(s2_r)
                + abs(s1_b_l)
                + abs(s2_b_l)
                + abs(s1_b_r)
                + abs(s2_b_r)
                < 1e-15
            ):
                self.s1_l = self.s2_l = self.s1_r = self.s2_r = 0.0
                self.s1_b_l = self.s2_b_l = self.s1_b_r = self.s2_b_r = 0.0
                self._settled = True
            else:
                self.s1_l, self.s2_l = s1_l, s2_l
                self.s1_r, self.s2_r = s1_r, s2_r
                self.s1_b_l, self.s2_b_l = s1_b_l, s2_b_l
                self.s1_b_r, self.s2_b_r = s1_b_r, s2_b_r
                self._settled = False
        self.current_frame += frames
        self._current_frame += frames
        out_l = (dry * in_l + mix * fl) * amp
        out_r = (dry * in_r + mix * fr) * amp
        return out_l, out_r


class PanFX(FXProcessor):
    """Stereo panner effect."""

    def __init__(self, sample_rate: int, pan: float = 0.0, amp: float = 1.0, **extra: Any):
        super().__init__(sample_rate, **extra)
        self.pan = max(-1.0, min(1.0, float(pan)))
        self.amp = float(amp)
        angle = (self.pan + 1.0) * (math.pi / 4.0)
        # Multiply by sqrt(2) so center pan (pan=0) preserves unity gain
        self.gain_l = math.cos(angle) * math.sqrt(2.0) * self.amp
        self.gain_r = math.sin(angle) * math.sqrt(2.0) * self.amp
        self.tail_seconds = 0.0

    def process(self, in_l: Any, in_r: Any, frames: int) -> Tuple[Any, Any]:
        if frames <= 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        if not isinstance(in_l, np.ndarray):
            in_l = np.asarray(in_l, dtype=np.float64)
        if not isinstance(in_r, np.ndarray):
            in_r = np.asarray(in_r, dtype=np.float64)
        if len(in_l) > frames:
            in_l = in_l[:frames]
        if len(in_r) > frames:
            in_r = in_r[:frames]
        if not self._param_env_frames:
            self._current_frame += frames
            return in_l * self.gain_l, in_r * self.gain_r
        pan_arr, pan_s = self._eval_param_env("pan", frames, self.pan, clip_min=-1.0, clip_max=1.0)
        amp_arr, amp_s = self._eval_param_env("amp", frames, self.amp, clip_min=0.0)
        self._current_frame += frames
        sq2 = math.sqrt(2.0)
        if pan_arr is None:
            angle = (pan_s + 1.0) * (math.pi / 4.0)
            scale: Any = (sq2 * amp_arr) if amp_arr is not None else (sq2 * amp_s)
            gl: Any = math.cos(angle) * scale
            gr: Any = math.sin(angle) * scale
        else:
            angle_arr = (pan_arr + 1.0) * (math.pi / 4.0)
            scale = (sq2 * amp_arr) if amp_arr is not None else (sq2 * amp_s)
            gl = np.cos(angle_arr) * scale
            gr = np.sin(angle_arr) * scale
        return in_l * gl, in_r * gr


class LevelFX(FXProcessor):
    """Gain and attenuation effect."""

    def __init__(self, sample_rate: int, amp: float = 1.0, **extra: Any):
        super().__init__(sample_rate, **extra)
        self.amp = float(amp)
        self.tail_seconds = 0.0

    def process(self, in_l: Any, in_r: Any, frames: int) -> Tuple[Any, Any]:
        if frames <= 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        if not isinstance(in_l, np.ndarray):
            in_l = np.asarray(in_l, dtype=np.float64)
        if not isinstance(in_r, np.ndarray):
            in_r = np.asarray(in_r, dtype=np.float64)
        if len(in_l) > frames:
            in_l = in_l[:frames]
        if len(in_r) > frames:
            in_r = in_r[:frames]
        amp_arr, amp_s = self._eval_param_env("amp", frames, self.amp, clip_min=0.0)
        self._current_frame += frames
        a: Any = amp_arr if amp_arr is not None else amp_s
        return in_l * a, in_r * a


SLICER_WAVES: Tuple[str, ...] = ("square", "sine", "tri", "saw")

_SLICER_WAVE_MAP: Dict[Union[int, str], int] = {
    0: 0,
    "square": 0,
    "gate": 0,
    1: 1,
    "sine": 1,
    2: 2,
    "tri": 2,
    "triangle": 2,
    3: 3,
    "saw": 3,
}


def _validate_slicer_wave(wave: Any) -> int:
    """Validate and canonicalize `wave` for `fx('slicer')` into an integer shape id (0..3)."""
    if not isinstance(wave, bool):
        if isinstance(wave, (int, np.integer)):
            iv = int(wave)
            if iv in _SLICER_WAVE_MAP:
                return _SLICER_WAVE_MAP[iv]
        elif isinstance(wave, str):
            key = wave.lstrip(":").strip().lower()
            if key in _SLICER_WAVE_MAP:
                return _SLICER_WAVE_MAP[key]
    raise ValueError(
        f"Unknown fx('slicer') wave {wave!r}. Valid choices: {list(SLICER_WAVES)} "
        f"(or integer 0='square'/'gate', 1='sine', 2='tri'/'triangle', 3='saw')"
    )


class SlicerFX(FXProcessor):
    """Rhythmic amplitude gating / tremolo effect.

    Modulates input amplitude at `phase` beats using `wave`: `'square'` (`0`, alias `'gate'`;
    pulse gate controlled by `pulse_width`), `'sine'` (`1`; smooth cosine tremolo),
    `'tri'` (`2`, alias `'triangle'`; linear triangle tremolo), or `'saw'` (`3`; falling
    sawtooth ramp).
    """

    def __init__(
        self,
        sample_rate: int,
        phase: float = 0.5,
        pulse_width: float = 0.5,
        wave: Union[int, str] = "square",
        mix: float = 1.0,
        amp: float = 1.0,
        **extra: Any,
    ):
        super().__init__(sample_rate, **extra)
        self.phase_sec = max(0.001, float(phase))
        self.pulse_width = max(0.0, min(1.0, float(pulse_width)))
        self.wave = _validate_slicer_wave(wave)  # 0=square, 1=sine, 2=tri, 3=saw
        self.mix = max(0.0, min(1.0, float(mix)))
        self.amp = float(amp)
        self.tail_seconds = 0.0

        self.phase_acc = 0.0
        self._frame_pos = 0
        self._clock = extra.get("_clock")
        self._start_beat = float(extra.get("_start_beat", 0.0))
        self._start_time = float(extra.get("_start_time", 0.0))
        self._phase_beats: Optional[float] = (
            float(extra["_phase_beats"])
            if "_phase_beats" in extra and extra["_phase_beats"] is not None
            else None
        )
        self._initial_start_frame = int(round(self._start_time * sample_rate))
        self._current_frame = self._initial_start_frame
        self.phase_inc = 1.0 / (self.phase_sec * sample_rate)

    def reset(self) -> None:
        self.phase_acc = 0.0
        self._frame_pos = 0
        super().reset()
        self._current_frame = self._initial_start_frame

    def advance_frames(self, frames: int) -> None:
        if frames > 0:
            self._frame_pos += frames
            self._current_frame += frames
            self.phase_acc = (self._frame_pos * self.phase_inc) % 1.0

    def process(self, in_l: Any, in_r: Any, frames: int) -> Tuple[Any, Any]:
        if frames <= 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        if not isinstance(in_l, np.ndarray):
            in_l = np.asarray(in_l, dtype=np.float64)
        if not isinstance(in_r, np.ndarray):
            in_r = np.asarray(in_r, dtype=np.float64)
        if len(in_l) > frames:
            in_l = in_l[:frames]
        if len(in_r) > frames:
            in_r = in_r[:frames]

        fpos = self._frame_pos
        inc = self.phase_inc
        pw = self.pulse_width
        wave = self.wave
        mix_arr, mix_s = self._eval_param_env("mix", frames, self.mix, clip_min=0.0, clip_max=1.0)
        amp_arr, amp_s = self._eval_param_env("amp", frames, self.amp, clip_min=0.0)
        mix: Any = mix_arr if mix_arr is not None else mix_s
        dry: Any = 1.0 - mix
        amp: Any = amp_arr if amp_arr is not None else amp_s

        if self._clock is not None and self._phase_beats is not None:
            b_arr = _clock_beats_for_frames(self._clock, self._current_frame, frames, self.sample_rate)
            frac = np.mod((b_arr - self._start_beat) / max(1e-6, self._phase_beats), 1.0)
        else:
            frac = ((fpos + np.arange(frames, dtype=np.float64)) * inc) % 1.0
        if wave == 0:  # square
            mod = np.where(frac < pw, 1.0, 0.0)
        elif wave == 1:  # sine
            mod = 0.5 + 0.5 * np.cos((2.0 * math.pi) * frac)
        elif wave == 2:  # tri
            mod = np.abs(2.0 * frac - 1.0)
        else:  # wave == 3: saw (falling linear ramp from 1.0 to 0.0)
            mod = 1.0 - frac

        gain = (dry + mix * mod) * amp
        out_l = in_l * gain
        out_r = in_r * gain
        self._frame_pos = fpos + frames
        self._current_frame += frames
        self.phase_acc = float(frac[-1]) if frames > 0 else self.phase_acc
        return out_l, out_r


class SidechainFX(FXProcessor):
    """Sidechain ducking compressor.

    Ducks input volume when matching `trigger` events occur, or pumps periodically at `phase`
    beats when `trigger=None` (if an explicit `trigger` has no matching events, no ducking is applied).
    """

    def __init__(
        self,
        sample_rate: int,
        trigger: Optional[str] = None,
        sample: Optional[str] = None,
        duck_db: float = -18.0,
        amount: Optional[float] = None,
        attack: float = 0.005,
        release: float = 0.18,
        phase: float = 0.5,
        curve: str = "exponential",
        mix: float = 1.0,
        amp: float = 1.0,
        **extra: Any,
    ):
        super().__init__(sample_rate, **extra)
        self.trigger = trigger or sample
        self._implicit_trigger = bool(getattr(self.trigger, "_implicit", False))
        if amount is not None:
            self.floor_amp = max(0.0, min(1.0, 1.0 - float(amount)))
        else:
            self.floor_amp = max(0.0, min(1.0, 10.0 ** (float(duck_db) / 20.0)))
        self.attack_sec = max(0.0005, float(attack))
        self.release_sec = max(0.001, float(release))
        self.phase_sec = max(0.01, float(phase))
        self.curve = str(curve).lower()
        self.mix = max(0.0, min(1.0, float(mix)))
        self.amp = float(amp)
        self.tail_seconds = self.attack_sec + self.release_sec
        self._max_duck_sec = self.tail_seconds

        self._clock = extra.get("_clock")
        self._start_beat = float(extra.get("_start_beat", 0.0))
        self._start_time = float(extra.get("_start_time", 0.0))
        self._phase_beats: Optional[float] = (
            float(extra["_phase_beats"])
            if "_phase_beats" in extra and extra["_phase_beats"] is not None
            else None
        )
        self._attack_beats: Optional[float] = (
            float(extra["_attack_beats"])
            if "_attack_beats" in extra and extra["_attack_beats"] is not None
            else None
        )
        self._release_beats: Optional[float] = (
            float(extra["_release_beats"])
            if "_release_beats" in extra and extra["_release_beats"] is not None
            else None
        )
        self._initial_start_frame = int(round(self._start_time * sample_rate))
        self._trigger_times: List[float] = []
        self._current_frame = self._initial_start_frame
        self._sync_from_clock()

    def _tail_beats(self) -> Optional[float]:
        if self._attack_beats is None and self._release_beats is None:
            return None
        att_b = self._attack_beats if self._attack_beats is not None else 0.005
        rel_b = self._release_beats if self._release_beats is not None else 0.18
        return max(0.0, att_b + rel_b)

    def tail_seconds_at(self, time_seconds: float) -> float:
        tail_beats = self._tail_beats()
        if tail_beats is not None and self._clock is not None:
            span = _clock_beat_span_seconds(self._clock, time_seconds, tail_beats)
            if span is not None:
                return span
        return self.tail_seconds

    def _sync_from_clock(self) -> None:
        clk = _resolve_active_clock(self._clock)
        tail_beats = self._tail_beats()
        if clk is None or tail_beats is None:
            return
        min_bpm, _ = getattr(clk, "bpm_range", (120.0, 120.0))
        min_bpm = max(1.0, float(min_bpm))
        self._max_duck_sec = max(self.attack_sec + self.release_sec, tail_beats * (60.0 / min_bpm))
        ref_t = float(
            getattr(clk, "timeline_seconds", getattr(clk, "logical_seconds", self._start_time))
        )
        self.tail_seconds = self.tail_seconds_at(max(self._start_time, ref_t))

    def set_trigger_times(self, times: Sequence[float]) -> None:
        self._trigger_times = sorted(float(t) for t in times)

    def reset(self) -> None:
        super().reset()
        self._current_frame = self._initial_start_frame

    def advance_frames(self, frames: int) -> None:
        if frames > 0:
            self._current_frame += frames

    def process(self, in_l: Any, in_r: Any, frames: int) -> Tuple[Any, Any]:
        if frames <= 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        if not isinstance(in_l, np.ndarray):
            in_l = np.asarray(in_l, dtype=np.float64)
        if not isinstance(in_r, np.ndarray):
            in_r = np.asarray(in_r, dtype=np.float64)
        if len(in_l) > frames:
            in_l = in_l[:frames]
        if len(in_r) > frames:
            in_r = in_r[:frames]
        sr = self.sample_rate
        f_amp = self.floor_amp
        att = self.attack_sec
        rel = self.release_sec
        tot_duck = att + rel
        cur_f = self._current_frame
        mix_arr, mix_s = self._eval_param_env(
            "mix", frames, self.mix, start_frame=cur_f, clip_min=0.0, clip_max=1.0
        )
        amp_arr, amp_s = self._eval_param_env(
            "amp", frames, self.amp, start_frame=cur_f, clip_min=0.0
        )
        mix: Any = mix_arr if mix_arr is not None else mix_s
        dry: Any = 1.0 - mix
        amp: Any = amp_arr if amp_arr is not None else amp_s
        curve = self.curve

        t = (cur_f + np.arange(frames, dtype=np.float64)) / sr
        gain = np.ones(frames, dtype=np.float64)

        if self._trigger_times and frames > 0:
            t0 = t[0]
            t1 = t[-1]
            use_tempo = (
                self._clock is not None
                and (self._attack_beats is not None or self._release_beats is not None)
                and _clock_has_variable_tempo(self._clock)
            )
            clk = _resolve_active_clock(self._clock) if use_tempo else None
            max_lookback = max(tot_duck, self._max_duck_sec, self.tail_seconds)
            trigs = [tr for tr in self._trigger_times if (t0 - max_lookback) <= tr <= t1]
            for tr in trigs:
                if clk is not None:
                    sec_to_beat = (
                        clk._seconds_to_beat_unlocked
                        if hasattr(clk, "_seconds_to_beat_unlocked")
                        else clk.seconds_to_beat
                    )
                    beat_to_sec = (
                        clk._beat_to_seconds_unlocked
                        if hasattr(clk, "_beat_to_seconds_unlocked")
                        else clk.beat_to_seconds
                    )
                    b_tr = sec_to_beat(tr)
                    att_b = self._attack_beats if self._attack_beats is not None else 0.005
                    rel_b = self._release_beats if self._release_beats is not None else 0.18
                    t_att_end = beat_to_sec(b_tr + att_b)
                    t_rel_end = beat_to_sec(b_tr + att_b + rel_b)
                    att_tr = max(0.0005, t_att_end - tr)
                    rel_tr = max(0.001, t_rel_end - t_att_end)
                    tot_tr = att_tr + rel_tr
                else:
                    att_tr = att
                    rel_tr = rel
                    tot_tr = tot_duck
                dt = t - tr
                in_range = (dt >= 0.0) & (dt < tot_tr)
                if not np.any(in_range):
                    continue
                dt_sub = dt[in_range]
                g_sub = np.ones(len(dt_sub), dtype=np.float64)
                att_mask = dt_sub < att_tr
                rel_mask = ~att_mask

                if np.any(att_mask):
                    p_att = dt_sub[att_mask] / att_tr
                    g_sub[att_mask] = 1.0 - (1.0 - f_amp) * p_att
                if np.any(rel_mask):
                    p_rel = (dt_sub[rel_mask] - att_tr) / rel_tr
                    if curve == "linear":
                        cp = p_rel
                    elif curve == "sine":
                        cp = 0.5 * (1.0 - np.cos(np.pi * p_rel))
                    else:  # exponential
                        cp = p_rel * p_rel
                    g_sub[rel_mask] = f_amp + (1.0 - f_amp) * cp

                gain[in_range] = np.minimum(gain[in_range], g_sub)
        elif self.trigger is not None and not self._implicit_trigger:
            # Named trigger specified but none found: apply no ducking
            pass
        elif self._clock is not None and self._phase_beats is not None:
            b_arr = _clock_beats_for_frames(self._clock, cur_f, frames, sr)
            pb = max(1e-6, self._phase_beats)
            att_b = max(
                1e-6,
                self._attack_beats
                if self._attack_beats is not None
                else self.attack_sec * (pb / self.phase_sec),
            )
            rel_b = max(
                1e-6,
                self._release_beats
                if self._release_beats is not None
                else self.release_sec * (pb / self.phase_sec),
            )
            tot_b = att_b + rel_b
            db = np.mod(b_arr - self._start_beat, pb)
            att_mask = db < att_b
            rel_mask = (db >= att_b) & (db < tot_b)
            gain[att_mask] = 1.0 - (1.0 - f_amp) * (db[att_mask] / att_b)
            p_rel = (db[rel_mask] - att_b) / rel_b
            if curve == "linear":
                cp = p_rel
            elif curve == "sine":
                cp = 0.5 * (1.0 - np.cos(np.pi * p_rel))
            else:
                cp = p_rel * p_rel
            gain[rel_mask] = f_amp + (1.0 - f_amp) * cp
        else:
            # Periodic pumping
            dt = t % self.phase_sec
            att_mask = dt < att
            rel_mask = (dt >= att) & (dt < tot_duck)
            gain[att_mask] = 1.0 - (1.0 - f_amp) * (dt[att_mask] / att)
            p_rel = (dt[rel_mask] - att) / rel
            if curve == "linear":
                cp = p_rel
            elif curve == "sine":
                cp = 0.5 * (1.0 - np.cos(np.pi * p_rel))
            else:
                cp = p_rel * p_rel
            gain[rel_mask] = f_amp + (1.0 - f_amp) * cp

        self._current_frame += frames
        out_l = (dry * in_l + mix * in_l * gain) * amp
        out_r = (dry * in_r + mix * in_r * gain) * amp
        return out_l, out_r


def _rbj_low_shelf(fc: float, gain_db: float, sample_rate: int) -> Tuple[float, float, float, float, float]:
    """RBJ Audio EQ Cookbook low-shelf biquad coefficients (b0, b1, b2, a1, a2) with S=1 (Q=1/sqrt(2))."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sample_rate
    cw = math.cos(w0)
    sw = math.sin(w0)
    alpha = sw / math.sqrt(2.0)
    beta = 2.0 * math.sqrt(A) * alpha
    b0 = A * ((A + 1.0) - (A - 1.0) * cw + beta)
    b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cw)
    b2 = A * ((A + 1.0) - (A - 1.0) * cw - beta)
    a0 = (A + 1.0) + (A - 1.0) * cw + beta
    a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cw)
    a2 = (A + 1.0) + (A - 1.0) * cw - beta
    return b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0


def _rbj_peaking(fc: float, gain_db: float, q: float, sample_rate: int) -> Tuple[float, float, float, float, float]:
    """RBJ Audio EQ Cookbook peaking EQ biquad coefficients (b0, b1, b2, a1, a2)."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sample_rate
    cw = math.cos(w0)
    sw = math.sin(w0)
    alpha = sw / (2.0 * q)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * cw
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cw
    a2 = 1.0 - alpha / A
    return b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0


def _rbj_high_shelf(fc: float, gain_db: float, sample_rate: int) -> Tuple[float, float, float, float, float]:
    """RBJ Audio EQ Cookbook high-shelf biquad coefficients (b0, b1, b2, a1, a2) with S=1 (Q=1/sqrt(2))."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sample_rate
    cw = math.cos(w0)
    sw = math.sin(w0)
    alpha = sw / math.sqrt(2.0)
    beta = 2.0 * math.sqrt(A) * alpha
    b0 = A * ((A + 1.0) + (A - 1.0) * cw + beta)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cw)
    b2 = A * ((A + 1.0) + (A - 1.0) * cw - beta)
    a0 = (A + 1.0) - (A - 1.0) * cw + beta
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cw)
    a2 = (A + 1.0) - (A - 1.0) * cw - beta
    return b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0


def _init_biquad_stage(
    b0: float,
    b1: float,
    b2: float,
    a1: float,
    a2: float,
    active: bool = True,
    max_chunk: int = 4096,
) -> Dict[str, Any]:
    """Precompute Direct-Form II Transposed remainder-form 1-pole diagonalization parameters for a biquad stage."""
    c1 = b1 - b0 * a1
    c2 = b2 - b0 * a2
    disc = a1 * a1 - 4.0 * a2
    if disc < -1e-12:
        alpha_p = -0.5 * a1
        beta = 0.5 * math.sqrt(-disc)
        lam = complex(alpha_p, beta)
        r_mag = math.hypot(alpha_p, beta)
        neg_log_r = -math.log(max(min(r_mag, 1.0 - 1e-12), 1e-30))
        chunk = min(max_chunk, max(1, int(650.0 / max(neg_log_r, 1e-12))))
        return {
            "b0": b0,
            "b1": b1,
            "b2": b2,
            "a1": a1,
            "a2": a2,
            "c1": c1,
            "c2": c2,
            "active": active,
            "complex": True,
            "lam": lam,
            "aob": alpha_p / beta,
            "chunk": chunk,
            "decay": None,
            "inv_decay": None,
        }
    sd = math.sqrt(max(0.0, disc))
    lam1 = 0.5 * (-a1 + sd)
    lam2 = 0.5 * (-a1 - sd)
    r_min = min(
        abs(lam1) if abs(lam1) >= 1e-15 else 1.0,
        abs(lam2) if abs(lam2) >= 1e-15 else 1.0,
    )
    neg_log_r = -math.log(max(min(r_min, 1.0 - 1e-12), 1e-30))
    chunk = min(max_chunk, max(1, int(650.0 / max(neg_log_r, 1e-12))))
    return {
        "b0": b0,
        "b1": b1,
        "b2": b2,
        "a1": a1,
        "a2": a2,
        "c1": c1,
        "c2": c2,
        "active": active,
        "complex": False,
        "lam1": lam1,
        "lam2": lam2,
        "chunk": chunk,
        "d1": None,
        "inv_d1": None,
        "d2": None,
        "inv_d2": None,
    }


def _run_1pole_real(
    u: np.ndarray,
    lam: float,
    chunk: int,
    d_all: Optional[np.ndarray],
    inv_d_all: Optional[np.ndarray],
) -> np.ndarray:
    """Vectorized 1-pole real recurrence w[n] = lam * w[n-1] + u[n] with w[-1] = 0."""
    n = len(u)
    if abs(lam) < 1e-15 or d_all is None or inv_d_all is None:
        return u.copy()
    if n <= chunk:
        return np.cumsum(u * inv_d_all[:n]) * d_all[:n]
    out = np.empty(n, dtype=np.float64)
    w_prev = 0.0
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        m = end - start
        w = (w_prev + np.cumsum(u[start:end] * inv_d_all[:m])) * d_all[:m]
        w_prev = float(w[-1])
        out[start:end] = w
    return out


def _run_biquad_stage(
    x_arr: np.ndarray,
    st: Dict[str, Any],
    z1: float,
    z2: float,
) -> Tuple[np.ndarray, float, float]:
    """Filters a 1-D float64 array through one DF2T biquad stage, returning (y, z1_new, z2_new)."""
    n = len(x_arr)
    if n == 0:
        return np.empty(0, dtype=np.float64), z1, z2
    b0, b1, b2, a1, a2 = st["b0"], st["b1"], st["b2"], st["a1"], st["a2"]
    if n == 1:
        v = float(x_arr[0])
        o = b0 * v + z1
        z1_new = b1 * v - a1 * o + z2
        z2_new = b2 * v - a2 * o
        return np.array([o], dtype=np.float64), z1_new, z2_new

    c1, c2 = st["c1"], st["c2"]
    u_r = np.empty(n, dtype=np.float64)
    u_r[0] = z1
    u_r[1] = c1 * float(x_arr[0]) + z2
    if n > 2:
        u_r[2:] = c1 * x_arr[1:-1] + c2 * x_arr[:-2]

    chunk = st["chunk"]
    target = min(max(n, min(4096, chunk)), chunk)
    if st["complex"]:
        decay = st["decay"]
        if decay is None or len(decay) < target:
            decay = np.cumprod(np.full(target, st["lam"], dtype=np.complex128))
            inv_decay = 1.0 / decay
            st["decay"] = decay
            st["inv_decay"] = inv_decay
        else:
            inv_decay = st["inv_decay"]
        aob = st["aob"]
        if n <= chunk:
            w = np.cumsum(u_r * inv_decay[:n]) * decay[:n]
            r = w.real + aob * w.imag
        else:
            r = np.empty(n, dtype=np.float64)
            w_prev = 0.0j
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                m = end - start
                w = (w_prev + np.cumsum(u_r[start:end] * inv_decay[:m])) * decay[:m]
                w_prev = w[-1]
                r[start:end] = w.real + aob * w.imag
    else:
        d1 = st["d1"]
        if (d1 is None and abs(st["lam1"]) >= 1e-15) or (d1 is not None and len(d1) < target):
            d1 = np.cumprod(np.full(target, st["lam1"], dtype=np.float64)) if abs(st["lam1"]) >= 1e-15 else None
            inv_d1 = 1.0 / d1 if d1 is not None else None
            d2 = np.cumprod(np.full(target, st["lam2"], dtype=np.float64)) if abs(st["lam2"]) >= 1e-15 else None
            inv_d2 = 1.0 / d2 if d2 is not None else None
            st["d1"], st["inv_d1"], st["d2"], st["inv_d2"] = d1, inv_d1, d2, inv_d2
        else:
            inv_d1, d2, inv_d2 = st["inv_d1"], st["d2"], st["inv_d2"]
        v = _run_1pole_real(u_r, st["lam1"], chunk, d1, inv_d1)
        r = _run_1pole_real(v, st["lam2"], chunk, d2, inv_d2)

    y = b0 * x_arr + r
    y_last = float(y[-1])
    y_prev = float(y[-2])
    x_last = float(x_arr[-1])
    x_prev = float(x_arr[-2])
    z2_prev = b2 * x_prev - a2 * y_prev
    z1_new = b1 * x_last - a1 * y_last + z2_prev
    z2_new = b2 * x_last - a2 * y_last
    return y, z1_new, z2_new


def _run_biquad_stage_stereo(
    xl_arr: np.ndarray,
    xr_arr: np.ndarray,
    st: Dict[str, Any],
    z1_l: float,
    z2_l: float,
    z1_r: float,
    z2_r: float,
) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Filters stereo 1-D float64 arrays through one DF2T biquad stage sharing precomputed coefficients."""
    n = len(xl_arr)
    if n <= 1 or not st["complex"]:
        yl, z1_l_new, z2_l_new = _run_biquad_stage(xl_arr, st, z1_l, z2_l)
        yr, z1_r_new, z2_r_new = _run_biquad_stage(xr_arr, st, z1_r, z2_r)
        return yl, yr, z1_l_new, z2_l_new, z1_r_new, z2_r_new

    b0, b1, b2, a1, a2 = st["b0"], st["b1"], st["b2"], st["a1"], st["a2"]
    c1, c2 = st["c1"], st["c2"]
    u_l = np.empty(n, dtype=np.float64)
    u_r = np.empty(n, dtype=np.float64)
    u_l[0] = z1_l
    u_r[0] = z1_r
    u_l[1] = c1 * float(xl_arr[0]) + z2_l
    u_r[1] = c1 * float(xr_arr[0]) + z2_r
    if n > 2:
        u_l[2:] = c1 * xl_arr[1:-1] + c2 * xl_arr[:-2]
        u_r[2:] = c1 * xr_arr[1:-1] + c2 * xr_arr[:-2]

    chunk = st["chunk"]
    target = min(max(n, min(4096, chunk)), chunk)
    decay = st["decay"]
    if decay is None or len(decay) < target:
        decay = np.cumprod(np.full(target, st["lam"], dtype=np.complex128))
        inv_decay = 1.0 / decay
        st["decay"] = decay
        st["inv_decay"] = inv_decay
    else:
        inv_decay = st["inv_decay"]
    aob = st["aob"]

    if n <= chunk:
        d = decay[:n]
        inv_d = inv_decay[:n]
        wl = np.cumsum(u_l * inv_d) * d
        wr = np.cumsum(u_r * inv_d) * d
        rl = wl.real + aob * wl.imag
        rr = wr.real + aob * wr.imag
    else:
        n_full = n // chunk
        m = n_full * chunk
        rl = np.empty(n, dtype=np.float64)
        rr = np.empty(n, dtype=np.float64)
        d = decay[:chunk]
        inv_d = inv_decay[:chunk]
        d_last = d[-1]
        wl_part = np.cumsum(u_l[:m].reshape(n_full, chunk) * inv_d, axis=1) * d
        wr_part = np.cumsum(u_r[:m].reshape(n_full, chunk) * inv_d, axis=1) * d
        wl_ends = wl_part[:, -1].tolist()
        wr_ends = wr_part[:, -1].tolist()
        wl_inits = np.empty(n_full, dtype=np.complex128)
        wr_inits = np.empty(n_full, dtype=np.complex128)
        wl_prev = 0.0j
        wr_prev = 0.0j
        for c in range(n_full):
            wl_inits[c] = wl_prev
            wr_inits[c] = wr_prev
            wl_prev = wl_prev * d_last + wl_ends[c]
            wr_prev = wr_prev * d_last + wr_ends[c]
        wl_mat = wl_part + wl_inits[:, None] * d
        wr_mat = wr_part + wr_inits[:, None] * d
        rl[:m] = (wl_mat.real + aob * wl_mat.imag).ravel()
        rr[:m] = (wr_mat.real + aob * wr_mat.imag).ravel()
        if m < n:
            rem = n - m
            wl_rem = (wl_prev + np.cumsum(u_l[m:] * inv_decay[:rem])) * decay[:rem]
            wr_rem = (wr_prev + np.cumsum(u_r[m:] * inv_decay[:rem])) * decay[:rem]
            rl[m:] = wl_rem.real + aob * wl_rem.imag
            rr[m:] = wr_rem.real + aob * wr_rem.imag

    yl = b0 * xl_arr + rl
    yr = b0 * xr_arr + rr
    yl_last = float(yl[-1])
    yl_prev = float(yl[-2])
    xl_last = float(xl_arr[-1])
    xl_prev = float(xl_arr[-2])
    z2_l_new = b2 * xl_last - a2 * yl_last
    z1_l_new = b1 * xl_last - a1 * yl_last + (b2 * xl_prev - a2 * yl_prev)

    yr_last = float(yr[-1])
    yr_prev = float(yr[-2])
    xr_last = float(xr_arr[-1])
    xr_prev = float(xr_arr[-2])
    z2_r_new = b2 * xr_last - a2 * yr_last
    z1_r_new = b1 * xr_last - a1 * yr_last + (b2 * xr_prev - a2 * yr_prev)
    return yl, yr, z1_l_new, z2_l_new, z1_r_new, z2_r_new


_EQ_SUBBLOCK = 32


def _process_eq_band_automated(
    eq_l: np.ndarray,
    eq_r: np.ndarray,
    f0: int,
    frames: int,
    pts: Sequence[Tuple[float, float]],
    z1_l: float,
    z2_l: float,
    z1_r: float,
    z2_r: float,
    coeff_fn: Any,
) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Run one EQ biquad band with global-32-frame-grid-anchored automated gain (dB)."""
    sb = _EQ_SUBBLOCK
    g_start = f0 // sb
    g_end = (f0 + frames - 1) // sb
    n_grid = g_end - g_start + 1
    grid_frames = (g_start + np.arange(n_grid, dtype=np.float64)) * float(sb)
    gains = _eval_fx_env_at_coords(pts, grid_frames, clip_min=-60.0, clip_max=60.0)

    out_l = np.empty(frames, dtype=np.float64)
    out_r = np.empty(frames, dtype=np.float64)

    g_list = gains.tolist()
    idx_g = 0
    while idx_g < n_grid:
        gdb = g_list[idx_g]
        run_end_g = idx_g + 1
        while run_end_g < n_grid and g_list[run_end_g] == gdb:
            run_end_g += 1
        lo = max(0, (g_start + idx_g) * sb - f0)
        hi = min(frames, (g_start + run_end_g) * sb - f0)
        if hi > lo:
            m = hi - lo
            if abs(gdb) < 1e-9 and (abs(z1_l) + abs(z2_l) + abs(z1_r) + abs(z2_r)) < 1e-15:
                out_l[lo:hi] = eq_l[lo:hi]
                out_r[lo:hi] = eq_r[lo:hi]
            else:
                st = _init_biquad_stage(
                    *coeff_fn(gdb),
                    active=True,
                    max_chunk=min(4096, m),
                )
                yl, yr, z1_l, z2_l, z1_r, z2_r = _run_biquad_stage_stereo(
                    eq_l[lo:hi], eq_r[lo:hi], st, z1_l, z2_l, z1_r, z2_r
                )
                out_l[lo:hi] = yl
                out_r[lo:hi] = yr
        idx_g = run_end_g

    return out_l, out_r, z1_l, z2_l, z1_r, z2_r


class EQFX(FXProcessor):
    """3-band series RBJ biquad equalizer (low shelf, peaking mid band, high shelf).

    All frequency parameters (`low_freq`, `mid_freq`, `high_freq`) take numbers in Hz
    (e.g. `low_freq=80` is 80 Hz, not MIDI 80; note names like `'C2'` or `'400hz'` strings
    are also accepted). `mid_freq` defaults to the geometric mean of `low_freq` and `high_freq`.

    Example:
        with fx('eq', low_shelf=-3.0, mid_gain=-4.0, mid_freq=400.0, mid_q=1.2, high_shelf=2.0):
            play('C3', release=0.5)
    """

    def __init__(
        self,
        sample_rate: int,
        low_shelf: float = 0.0,
        high_shelf: float = 0.0,
        mid_gain: float = 0.0,
        low_freq: Union[int, float, str] = 250.0,
        mid_freq: Optional[Union[int, float, str]] = None,
        high_freq: Union[int, float, str] = 4000.0,
        mid_q: float = 0.7,
        mix: float = 1.0,
        amp: float = 1.0,
        **extra: Any,
    ):
        super().__init__(sample_rate, **extra)
        self.low_shelf = float(low_shelf)
        self.high_shelf = float(high_shelf)
        self.mid_gain = float(mid_gain)
        self.low_freq_hz = _to_hz(low_freq, midi_below_135=False)
        self.high_freq_hz = _to_hz(high_freq, midi_below_135=False)
        self.mid_freq_hz = (
            _to_hz(mid_freq, midi_below_135=False)
            if mid_freq is not None
            else math.sqrt(self.low_freq_hz * self.high_freq_hz)
        )
        if isinstance(mid_q, bool) or not isinstance(mid_q, (int, float)):
            raise ValueError(f"mid_q must be a positive number, got {mid_q!r}")
        mq = float(mid_q)
        if not math.isfinite(mq) or mq <= 0.0:
            raise ValueError(f"mid_q must be > 0, got {mid_q!r}")
        self.mid_q = max(0.05, mq)
        self.mix = max(0.0, min(1.0, float(mix)))
        self.amp = float(amp)
        self.tail_seconds = 0.05

        self.g_low = 10.0 ** (self.low_shelf / 20.0)
        self.g_mid = 10.0 ** (self.mid_gain / 20.0)
        self.g_high = 10.0 ** (self.high_shelf / 20.0)

        self._fc_l = min(0.49 * sample_rate, max(10.0, self.low_freq_hz))
        self._fc_m = min(0.49 * sample_rate, max(10.0, self.mid_freq_hz))
        self._fc_h = min(0.49 * sample_rate, max(10.0, self.high_freq_hz))

        self._low_stage = _init_biquad_stage(
            *_rbj_low_shelf(self._fc_l, self.low_shelf, sample_rate),
            active=abs(self.low_shelf) >= 1e-9,
        )
        self._mid_stage = _init_biquad_stage(
            *_rbj_peaking(self._fc_m, self.mid_gain, self.mid_q, sample_rate),
            active=abs(self.mid_gain) >= 1e-9,
        )
        self._high_stage = _init_biquad_stage(
            *_rbj_high_shelf(self._fc_h, self.high_shelf, sample_rate),
            active=abs(self.high_shelf) >= 1e-9,
        )
        self.stages: List[Dict[str, Any]] = [
            self._low_stage,
            self._mid_stage,
            self._high_stage,
        ]

        self.z1_l: List[float] = [0.0, 0.0, 0.0]
        self.z2_l: List[float] = [0.0, 0.0, 0.0]
        self.z1_r: List[float] = [0.0, 0.0, 0.0]
        self.z2_r: List[float] = [0.0, 0.0, 0.0]

    def _clear_state(self) -> None:
        self.z1_l = [0.0, 0.0, 0.0]
        self.z2_l = [0.0, 0.0, 0.0]
        self.z1_r = [0.0, 0.0, 0.0]
        self.z2_r = [0.0, 0.0, 0.0]
        self._settled = True

    def reset(self) -> None:
        self._clear_state()
        super().reset()

    def process(self, in_l: Any, in_r: Any, frames: int) -> Tuple[Any, Any]:
        if frames <= 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        if not isinstance(in_l, np.ndarray):
            in_l = np.asarray(in_l, dtype=np.float64)
        if not isinstance(in_r, np.ndarray):
            in_r = np.asarray(in_r, dtype=np.float64)
        if len(in_l) > frames:
            in_l = in_l[:frames]
        if len(in_r) > frames:
            in_r = in_r[:frames]

        # Silent-block fast path when input is zero and filter states have settled
        state_sum = (
            abs(self.z1_l[0]) + abs(self.z2_l[0]) + abs(self.z1_r[0]) + abs(self.z2_r[0])
            + abs(self.z1_l[1]) + abs(self.z2_l[1]) + abs(self.z1_r[1]) + abs(self.z2_r[1])
            + abs(self.z1_l[2]) + abs(self.z2_l[2]) + abs(self.z1_r[2]) + abs(self.z2_r[2])
        )
        if state_sum < 1e-15 and not np.any(in_l) and not np.any(in_r):
            self._clear_state()
            self._current_frame += frames
            return np.zeros(frames, dtype=np.float64), np.zeros(frames, dtype=np.float64)

        f0 = self._current_frame
        sr = self.sample_rate
        eq_l = in_l
        eq_r = in_r
        band_specs = (
            (0, "low_shelf", lambda g: _rbj_low_shelf(self._fc_l, g, sr)),
            (1, "mid_gain", lambda g: _rbj_peaking(self._fc_m, g, self.mid_q, sr)),
            (2, "high_shelf", lambda g: _rbj_high_shelf(self._fc_h, g, sr)),
        )
        for idx, param_name, coeff_fn in band_specs:
            if self._has_param_env(param_name):
                (
                    eq_l,
                    eq_r,
                    self.z1_l[idx],
                    self.z2_l[idx],
                    self.z1_r[idx],
                    self.z2_r[idx],
                ) = _process_eq_band_automated(
                    eq_l,
                    eq_r,
                    f0,
                    frames,
                    self._param_env_frames[param_name],
                    self.z1_l[idx],
                    self.z2_l[idx],
                    self.z1_r[idx],
                    self.z2_r[idx],
                    coeff_fn,
                )
            elif self.stages[idx]["active"]:
                (
                    eq_l,
                    eq_r,
                    self.z1_l[idx],
                    self.z2_l[idx],
                    self.z1_r[idx],
                    self.z2_r[idx],
                ) = _run_biquad_stage_stereo(
                    eq_l,
                    eq_r,
                    self.stages[idx],
                    self.z1_l[idx],
                    self.z2_l[idx],
                    self.z1_r[idx],
                    self.z2_r[idx],
                )

        mix_arr, mix_s = self._eval_param_env(
            "mix", frames, self.mix, start_frame=f0, clip_min=0.0, clip_max=1.0
        )
        amp_arr, amp_s = self._eval_param_env(
            "amp", frames, self.amp, start_frame=f0, clip_min=0.0
        )
        self._current_frame += frames
        mix: Any = mix_arr if mix_arr is not None else mix_s
        dry: Any = 1.0 - mix
        amp: Any = amp_arr if amp_arr is not None else amp_s
        out_l = (dry * in_l + mix * eq_l) * amp
        out_r = (dry * in_r + mix * eq_r) * amp
        end_state_sum = (
            abs(self.z1_l[0]) + abs(self.z2_l[0]) + abs(self.z1_r[0]) + abs(self.z2_r[0])
            + abs(self.z1_l[1]) + abs(self.z2_l[1]) + abs(self.z1_r[1]) + abs(self.z2_r[1])
            + abs(self.z1_l[2]) + abs(self.z2_l[2]) + abs(self.z1_r[2]) + abs(self.z2_r[2])
        )
        if end_state_sum < 1e-15:
            self._clear_state()
        else:
            self._settled = False
        return out_l, out_r


def _init_biquad_resonators(
    spec: Sequence[Tuple[float, float, float]],
    sample_rate: int,
    max_chunk: int = 4096,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build stereo state dicts and shared complex 1-pole descriptors for a parallel biquad bank."""
    filters_l: List[Dict[str, Any]] = []
    filters_r: List[Dict[str, Any]] = []
    stages: List[Dict[str, Any]] = []
    for f_hz, gain, q in spec:
        w0 = 2.0 * math.pi * min(f_hz, 0.45 * sample_rate) / sample_rate
        alpha = math.sin(w0) / (2.0 * q)
        b0 = alpha * gain
        b2 = -alpha * gain
        a0 = 1.0 + alpha
        a1 = -2.0 * math.cos(w0)
        a2 = 1.0 - alpha
        b0_n = b0 / a0
        b2_n = b2 / a0
        a1_n = a1 / a0
        a2_n = a2 / a0
        coeffs = {
            "b0": b0_n,
            "b1": 0.0,
            "b2": b2_n,
            "a1": a1_n,
            "a2": a2_n,
            "x1": 0.0,
            "x2": 0.0,
            "y1": 0.0,
            "y2": 0.0,
        }
        filters_l.append(dict(coeffs))
        filters_r.append(dict(coeffs))

        alpha_p = -0.5 * a1_n
        beta = math.sqrt(max(1e-12, a2_n - alpha_p * alpha_p))
        lam = complex(alpha_p, beta)
        lam_conj = complex(alpha_p, -beta)
        w_m = complex(1.0, -alpha_p / beta)
        neg_log_r = -math.log(max(abs(lam), 1e-30))
        chunk = min(max_chunk, max(1, int(500.0 / max(neg_log_r, 1e-12))))
        stages.append(
            {
                "b0": b0_n,
                "alpha_p": alpha_p,
                "beta": beta,
                "lam": lam,
                "lam_conj": lam_conj,
                "w_m": w_m,
                "chunk": chunk,
                "decay": None,
                "inv_decay": None,
            }
        )
    return filters_l, filters_r, stages


def _process_biquad_bank(
    in_l: Any,
    in_r: Any,
    frames: int,
    filters_l: List[Dict[str, Any]],
    filters_r: List[Dict[str, Any]],
    stages: List[Dict[str, Any]],
    wet_scale: float,
    mix: Any,
    amp: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized stereo parallel biquad resonator bank via exact complex 1-pole diagonalization."""
    if frames <= 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if not isinstance(in_l, np.ndarray):
        in_l = np.asarray(in_l, dtype=np.float64)
    if not isinstance(in_r, np.ndarray):
        in_r = np.asarray(in_r, dtype=np.float64)
    if len(in_l) > frames:
        in_l = in_l[:frames]
    if len(in_r) > frames:
        in_r = in_r[:frames]

    # Silent-block fast path when input is zero and all resonator states have settled
    settled = True
    for flt_l, flt_r in zip(filters_l, filters_r):
        if (
            abs(flt_l["x1"])
            + abs(flt_l["x2"])
            + abs(flt_l["y1"])
            + abs(flt_l["y2"])
            + abs(flt_r["x1"])
            + abs(flt_r["x2"])
            + abs(flt_r["y1"])
            + abs(flt_r["y2"])
            >= 1e-15
        ):
            settled = False
            break
    if settled and not np.any(in_l) and not np.any(in_r):
        for flt_l, flt_r in zip(filters_l, filters_r):
            flt_l["x1"] = flt_l["x2"] = flt_l["y1"] = flt_l["y2"] = 0.0
            flt_r["x1"] = flt_r["x2"] = flt_r["y1"] = flt_r["y2"] = 0.0
        return np.zeros(frames, dtype=np.float64), np.zeros(frames, dtype=np.float64)

    f_out_l = np.zeros(frames, dtype=np.float64)
    f_out_r = np.zeros(frames, dtype=np.float64)

    dx_l = np.empty(frames, dtype=np.float64)
    dx_r = np.empty(frames, dtype=np.float64)
    if frames >= 2:
        dx_l[2:] = in_l[2:] - in_l[:-2]
        dx_r[2:] = in_r[2:] - in_r[:-2]
    x0_l = float(in_l[0])
    x0_r = float(in_r[0])
    x1_in_l = float(in_l[1]) if frames >= 2 else 0.0
    x1_in_r = float(in_r[1]) if frames >= 2 else 0.0
    last1_l = float(in_l[-1])
    last2_l = float(in_l[-2]) if frames >= 2 else 0.0
    last1_r = float(in_r[-1])
    last2_r = float(in_r[-2]) if frames >= 2 else 0.0

    for st, flt_l, flt_r in zip(stages, filters_l, filters_r):
        b0 = st["b0"]
        alpha_p = st["alpha_p"]
        beta = st["beta"]
        lam_conj = st["lam_conj"]
        w_m = st["w_m"]
        chunk = st["chunk"]

        target = min(max(frames, min(4096, chunk)), chunk)
        decay = st["decay"]
        if decay is None or len(decay) < target:
            decay = np.cumprod(np.full(target, st["lam"], dtype=np.complex128))
            inv_decay = 1.0 / decay
            st["decay"] = decay
            st["inv_decay"] = inv_decay
        else:
            inv_decay = st["inv_decay"]

        x1_l, x2_l, y1_l, y2_l = flt_l["x1"], flt_l["x2"], flt_l["y1"], flt_l["y2"]
        x1_r, x2_r, y1_r, y2_r = flt_r["x1"], flt_r["x2"], flt_r["y1"], flt_r["y2"]

        dx_l[0] = x0_l - x2_l
        dx_r[0] = x0_r - x2_r
        if frames >= 2:
            dx_l[1] = x1_in_l - x1_l
            dx_r[1] = x1_in_r - x1_r
            flt_l["x1"], flt_l["x2"] = last1_l, last2_l
            flt_r["x1"], flt_r["x2"] = last1_r, last2_r
        else:
            flt_l["x1"], flt_l["x2"] = x0_l, x1_l
            flt_r["x1"], flt_r["x2"] = x0_r, x1_r

        zl = (y1_l - lam_conj * y2_l) * w_m
        zr = (y1_r - lam_conj * y2_r) * w_m
        b0_wm = b0 * w_m

        if frames <= chunk:
            d = decay[:frames]
            inv_d = inv_decay[:frames]
            zl_arr = (zl + np.cumsum((b0_wm * dx_l) * inv_d)) * d
            zr_arr = (zr + np.cumsum((b0_wm * dx_r) * inv_d)) * d
            f_out_l += zl_arr.real
            f_out_r += zr_arr.real
            zl = zl_arr[-1]
            zr = zr_arr[-1]
        else:
            for lo in range(0, frames, chunk):
                hi = min(lo + chunk, frames)
                c = hi - lo
                d = decay[:c]
                inv_d = inv_decay[:c]
                zl_arr = (zl + np.cumsum((b0_wm * dx_l[lo:hi]) * inv_d)) * d
                zr_arr = (zr + np.cumsum((b0_wm * dx_r[lo:hi]) * inv_d)) * d
                f_out_l[lo:hi] += zl_arr.real
                f_out_r[lo:hi] += zr_arr.real
                zl = zl_arr[-1]
                zr = zr_arr[-1]

        z_last_l = zl / w_m
        y2_new_l = float(z_last_l.imag / beta)
        y1_new_l = float(z_last_l.real + alpha_p * y2_new_l)
        flt_l["y1"], flt_l["y2"] = y1_new_l, y2_new_l

        z_last_r = zr / w_m
        y2_new_r = float(z_last_r.imag / beta)
        y1_new_r = float(z_last_r.real + alpha_p * y2_new_r)
        flt_r["y1"], flt_r["y2"] = y1_new_r, y2_new_r

    dry = 1.0 - mix
    wet = mix * wet_scale
    out_l = (dry * in_l + wet * f_out_l) * amp
    out_r = (dry * in_r + wet * f_out_r) * amp
    return out_l, out_r


class VowelFX(FXProcessor):
    """Vowel formant filter effect.

    Applies a bank of three parallel resonant bandpass filters matching natural vocal tract
    formants for vowels ('a', 'e', 'i', 'o', 'u').
    """

    def __init__(
        self,
        sample_rate: int,
        vowel: str = "a",
        mix: float = 0.85,
        amp: float = 1.0,
        **extra: Any,
    ):
        super().__init__(sample_rate, **extra)
        from monochord.backend.native.oscillators import VOWEL_FORMANTS

        if not isinstance(vowel, str) or _strip_colon(vowel).lower() not in VOWEL_FORMANTS:
            raise ValueError(
                f"Unknown vowel {vowel!r}. Valid vowels: {sorted(VOWEL_FORMANTS)}"
            )
        self.vowel = _strip_colon(vowel).lower()
        self.mix = max(0.0, min(1.0, float(mix)))
        self.amp = float(amp)
        self.tail_seconds = 0.1

        formant_spec = VOWEL_FORMANTS[self.vowel]
        self.filters_l, self.filters_r, self._stages = _init_biquad_resonators(
            formant_spec, sample_rate
        )

    def _clear_state(self) -> None:
        for flt in self.filters_l:
            flt["x1"] = flt["x2"] = flt["y1"] = flt["y2"] = 0.0
        for flt in self.filters_r:
            flt["x1"] = flt["x2"] = flt["y1"] = flt["y2"] = 0.0
        self._settled = True

    def reset(self) -> None:
        self._clear_state()
        super().reset()

    def process(self, in_l: Any, in_r: Any, frames: int) -> Tuple[Any, Any]:
        if frames <= 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        mix_arr, mix_s = self._eval_param_env("mix", frames, self.mix, clip_min=0.0, clip_max=1.0)
        amp_arr, amp_s = self._eval_param_env("amp", frames, self.amp, clip_min=0.0)
        self._current_frame += frames
        out_l, out_r = _process_biquad_bank(
            in_l,
            in_r,
            frames,
            self.filters_l,
            self.filters_r,
            self._stages,
            1.8,
            mix_arr if mix_arr is not None else mix_s,
            amp_arr if amp_arr is not None else amp_s,
        )
        settled = True
        for flt_l, flt_r in zip(self.filters_l, self.filters_r):
            if (
                abs(flt_l["x1"]) + abs(flt_l["x2"]) + abs(flt_l["y1"]) + abs(flt_l["y2"])
                + abs(flt_r["x1"]) + abs(flt_r["x2"]) + abs(flt_r["y1"]) + abs(flt_r["y2"])
                >= 1e-15
            ):
                settled = False
                break
        if settled:
            self._clear_state()
        else:
            self._settled = False
        return out_l, out_r


class BodyFX(FXProcessor):
    """Fixed-frequency acoustic body resonance filter bank.

    Applies a bank of parallel resonant bandpass filters matching acoustic body profiles
    ('cello', 'flute', 'guitar', 'horn', 'oud', 'viola', 'violin', 'voice').
    """

    def __init__(
        self,
        sample_rate: int,
        profile: str = "violin",
        mix: float = 0.7,
        amp: float = 1.0,
        **extra: Any,
    ):
        super().__init__(sample_rate, **extra)
        if not isinstance(profile, str) or _strip_colon(profile).lower() not in BODY_PROFILES:
            raise ValueError(
                f"Unknown body profile {profile!r}. Valid profiles: {sorted(BODY_PROFILES)}"
            )
        prof = _strip_colon(profile).lower()
        self.profile = prof
        self.mix = max(0.0, min(1.0, float(mix)))
        self.amp = float(amp)
        self.tail_seconds = 0.08

        spec = BODY_PROFILES[prof]
        self.filters_l, self.filters_r, self._stages = _init_biquad_resonators(
            spec, sample_rate
        )

    def _clear_state(self) -> None:
        for flt in self.filters_l:
            flt["x1"] = flt["x2"] = flt["y1"] = flt["y2"] = 0.0
        for flt in self.filters_r:
            flt["x1"] = flt["x2"] = flt["y1"] = flt["y2"] = 0.0
        self._settled = True

    def reset(self) -> None:
        self._clear_state()
        super().reset()

    def process(self, in_l: Any, in_r: Any, frames: int) -> Tuple[Any, Any]:
        if frames <= 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        mix_arr, mix_s = self._eval_param_env("mix", frames, self.mix, clip_min=0.0, clip_max=1.0)
        amp_arr, amp_s = self._eval_param_env("amp", frames, self.amp, clip_min=0.0)
        self._current_frame += frames
        out_l, out_r = _process_biquad_bank(
            in_l,
            in_r,
            frames,
            self.filters_l,
            self.filters_r,
            self._stages,
            2.1,
            mix_arr if mix_arr is not None else mix_s,
            amp_arr if amp_arr is not None else amp_s,
        )
        settled = True
        for flt_l, flt_r in zip(self.filters_l, self.filters_r):
            if (
                abs(flt_l["x1"]) + abs(flt_l["x2"]) + abs(flt_l["y1"]) + abs(flt_l["y2"])
                + abs(flt_r["x1"]) + abs(flt_r["x2"]) + abs(flt_r["y1"]) + abs(flt_r["y2"])
                >= 1e-15
            ):
                settled = False
                break
        if settled:
            self._clear_state()
        else:
            self._settled = False
        return out_l, out_r


_CONV_BLOCK = 4096


class ConvolveFX(FXProcessor):
    """Stereo impulse-response convolution reverb for realistic acoustic spaces.

    Parameters:
        ir: Impulse response WAV path or bundled sample name (required).
        mix: Dry/wet balance from 0.0 (dry) to 1.0 (wet).
        amp: Post-effect linear amplitude multiplier.

    Example:
        with fx('convolve', ir='cymbal', mix=0.3):
            play('C4', release=0.5)
    """

    def __init__(
        self,
        sample_rate: int,
        ir: str = "",
        mix: float = 0.3,
        amp: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(sample_rate, **kwargs)
        if not isinstance(ir, str) or not ir.strip():
            raise ValueError(
                "convolve effect requires a non-empty 'ir' WAV path or sample name "
                "(e.g. fx('convolve', ir='hall.wav'))"
            )
        from monochord.core.samples import get_sample, resolve_sample_path

        resolved = resolve_sample_path(ir.strip())
        sample_buf = get_sample(resolved)
        if sample_buf.n_frames <= 0:
            raise ValueError(f"convolve IR {ir!r} is empty (0 frames)")

        self.ir = ir.strip()
        self.mix = max(0.0, min(1.0, float(mix)))
        self.amp = max(0.0, float(amp))

        raw_l = sample_buf.data_l
        raw_r = sample_buf.data_r
        ir_sr = sample_buf.sample_rate
        n_raw = sample_buf.n_frames

        if ir_sr > 0 and ir_sr != sample_rate:
            ratio = ir_sr / float(sample_rate)
            new_len = max(1, int(round(n_raw / ratio)))
            ir_l = [0.0] * new_len
            ir_r = [0.0] * new_len
            last = n_raw - 1
            for i in range(new_len):
                pos = i * ratio
                idx = int(pos)
                if idx >= last:
                    ir_l[i] = float(raw_l[last])
                    ir_r[i] = float(raw_r[last])
                else:
                    frac = pos - idx
                    ir_l[i] = float(raw_l[idx]) + frac * (float(raw_l[idx + 1]) - float(raw_l[idx]))
                    ir_r[i] = float(raw_r[idx]) + frac * (float(raw_r[idx + 1]) - float(raw_r[idx]))
        else:
            ir_l = [float(x) for x in raw_l]
            ir_r = [float(x) for x in raw_r]

        # Trim trailing digital silence (below 1e-6 of peak) to avoid wasted tail frames
        peak = max(
            max((abs(x) for x in ir_l), default=0.0),
            max((abs(x) for x in ir_r), default=0.0),
        )
        if peak > 0.0:
            thresh = peak * 1e-6
            end_idx = len(ir_l)
            while end_idx > 1 and abs(ir_l[end_idx - 1]) <= thresh and abs(ir_r[end_idx - 1]) <= thresh:
                end_idx -= 1
            if end_idx < len(ir_l):
                ir_l = ir_l[:end_idx]
                ir_r = ir_r[:end_idx]

        # Energy-normalize the IR (unit L2 norm across stereo channels) so convolution
        # preserves average signal power regardless of IR length or recording level.
        energy_sq = 0.5 * (sum(x * x for x in ir_l) + sum(x * x for x in ir_r))
        if energy_sq > 1e-24:
            inv_norm = 1.0 / math.sqrt(energy_sq)
            ir_l = [x * inv_norm for x in ir_l]
            ir_r = [x * inv_norm for x in ir_r]

        self.ir_l: List[float] = ir_l
        self.ir_r: List[float] = ir_r
        self._ir_len: int = len(ir_l)
        self.tail_seconds = self._ir_len / float(sample_rate)

        min_fft = _CONV_BLOCK + self._ir_len - 1
        self._fft_n = 1 << (max(1, min_fft - 1)).bit_length()

        self._ir_l_np = np.array(ir_l, dtype=np.float64)
        self._ir_r_np = np.array(ir_r, dtype=np.float64)
        self._ir_fft_l = np.fft.rfft(self._ir_l_np, self._fft_n)
        self._ir_fft_r = np.fft.rfft(self._ir_r_np, self._fft_n)

        self._tail_l_np: Any = None
        self._tail_r_np: Any = None
        self.reset()

    def reset(self) -> None:
        tail_len = max(0, self._ir_len - 1)
        self._tail_l_np = np.zeros(tail_len, dtype=np.float64)
        self._tail_r_np = np.zeros(tail_len, dtype=np.float64)
        super().reset()

    def process(self, in_l: Any, in_r: Any, frames: int) -> Tuple[Any, Any]:
        if frames <= 0:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        if not isinstance(in_l, np.ndarray):
            in_l = np.asarray(in_l, dtype=np.float64)
        if not isinstance(in_r, np.ndarray):
            in_r = np.asarray(in_r, dtype=np.float64)
        if len(in_l) > frames:
            in_l = in_l[:frames]
        if len(in_r) > frames:
            in_r = in_r[:frames]

        m = self._ir_len
        tail_len = m - 1
        fft_n = self._fft_n
        ir_fft_l = self._ir_fft_l
        ir_fft_r = self._ir_fft_r

        out_l = np.empty(frames, dtype=np.float64)
        out_r = np.empty(frames, dtype=np.float64)
        mix_arr, mix_s = self._eval_param_env("mix", frames, self.mix, clip_min=0.0, clip_max=1.0)
        amp_arr, amp_s = self._eval_param_env("amp", frames, self.amp, clip_min=0.0)
        self._current_frame += frames
        dry_arr = (1.0 - mix_arr) if mix_arr is not None else None
        dry_s = 1.0 - mix_s

        for s in range(0, frames, _CONV_BLOCK):
            b_len = min(_CONV_BLOCK, frames - s)
            xl = in_l[s : s + b_len]
            xr = in_r[s : s + b_len]
            conv_len = b_len + tail_len

            conv_l = np.fft.irfft(np.fft.rfft(xl, fft_n) * ir_fft_l, fft_n)[:conv_len]
            conv_r = np.fft.irfft(np.fft.rfft(xr, fft_n) * ir_fft_r, fft_n)[:conv_len]

            if tail_len > 0:
                conv_l[:tail_len] += self._tail_l_np
                conv_r[:tail_len] += self._tail_r_np
                self._tail_l_np = conv_l[b_len:conv_len].copy()
                self._tail_r_np = conv_r[b_len:conv_len].copy()

            m_sl = mix_arr[s : s + b_len] if mix_arr is not None else mix_s
            d_sl = dry_arr[s : s + b_len] if dry_arr is not None else dry_s
            a_sl = amp_arr[s : s + b_len] if amp_arr is not None else amp_s
            out_l[s : s + b_len] = (d_sl * xl + m_sl * conv_l[:b_len]) * a_sl
            out_r[s : s + b_len] = (d_sl * xr + m_sl * conv_r[:b_len]) * a_sl

        if tail_len == 0 or (
            float(np.max(np.abs(self._tail_l_np))) < 1e-15
            and float(np.max(np.abs(self._tail_r_np))) < 1e-15
        ):
            if tail_len > 0:
                self._tail_l_np.fill(0.0)
                self._tail_r_np.fill(0.0)
            self._settled = True
        else:
            self._settled = False
        return out_l, out_r


_COMP_SUBBLOCK = 32
_COMP_SUBBLOCK_T = np.arange(_COMP_SUBBLOCK, dtype=np.float64) * (1.0 / _COMP_SUBBLOCK)
# 6-sample BS.1770-4 FIR main-lobe group delay + 1-sample pre-sidelobe margin (0.159 ms at 44.1 kHz)
# so sharp inter-sample peaks near subblock boundaries align with the delayed audio and clamp cleanly
# across all 32 subblock offsets without post-FIR overshoot.
_TP_GROUP_DELAY = 7


class CompressorFX(FXProcessor):
    """Linked-stereo dynamics compressor and brickwall peak limiter. `attack` and `release` are in **seconds** (the documented exception to beat-based durations). When `limit=True`, operates as a fast brickwall peak limiter clamping peaks above `threshold_db` predictably without soft-clipping harmonic distortion, and ignores `ratio` (`true_peak=True` uses 4x oversampled BS.1770-4 true-peak detection; `run_track(..., gain_db=)` applies after top-level FX, so `threshold_db` is evaluated before `gain_db`)."""

    def __init__(
        self,
        sample_rate: int,
        threshold_db: float = -18.0,
        ratio: float = 4.0,
        attack: float = 0.01,
        release: float = 0.1,
        makeup_db: float = 0.0,
        limit: bool = False,
        true_peak: bool = False,
        mix: float = 1.0,
        amp: float = 1.0,
        **extra: Any,
    ):
        super().__init__(sample_rate, **extra)
        thresh_val = float(threshold_db)
        if not math.isfinite(thresh_val):
            raise ValueError(f"compressor threshold_db must be finite, got {threshold_db!r}")
        ratio_val = float(ratio)
        if not math.isfinite(ratio_val) or ratio_val < 1.0:
            raise ValueError(f"compressor ratio must be >= 1.0, got {ratio!r}")
        att_val = float(attack)
        if not math.isfinite(att_val) or att_val < 0.0:
            raise ValueError(f"compressor attack must be >= 0.0 seconds, got {attack!r}")
        rel_val = float(release)
        if not math.isfinite(rel_val) or rel_val <= 0.0:
            raise ValueError(f"compressor release must be > 0.0 seconds, got {release!r}")
        makeup_val = float(makeup_db)
        if not math.isfinite(makeup_val):
            raise ValueError(f"compressor makeup_db must be finite, got {makeup_db!r}")
        if not isinstance(true_peak, bool):
            raise TypeError(f"compressor true_peak must be a bool (True or False), got {true_peak!r}")

        self.threshold_db = thresh_val
        self.ratio = ratio_val
        self.attack_sec = att_val
        self.release_sec = rel_val
        self.makeup_db = makeup_val
        self.limit = bool(limit)
        self.true_peak = true_peak
        self._tp_buf = (
            np.empty(_TP_SUBCHUNK + _TP_HIST_LEN, dtype=np.float64)
            if self.true_peak
            else np.empty(0, dtype=np.float64)
        )
        self.mix = max(0.0, min(1.0, float(mix)))
        self.amp = float(amp)
        self._makeup_gain = 10.0 ** (self.makeup_db / 20.0)
        # 12-tap polyphase FIR history (11 samples) + 7-sample lookahead delay; zero tail when true_peak=False
        self._lookahead_frames = _TP_TAPS_PER_PHASE if self.true_peak else 0
        self.tail_seconds = (
            (self._lookahead_frames / float(self.sample_rate)) if self.true_peak else 0.0
        )
        self.reset()

    def _clear_state(self) -> None:
        self._env_lin = 0.0
        self._hold_count = 0
        self._gr_db = 0.0
        self._prev_gain = 1.0
        self._tp_hist_l = np.zeros(_TP_HIST_LEN, dtype=np.float64)
        self._tp_hist_r = np.zeros(_TP_HIST_LEN, dtype=np.float64)
        self._tp_delay_l = np.zeros(_TP_GROUP_DELAY, dtype=np.float64)
        self._tp_delay_r = np.zeros(_TP_GROUP_DELAY, dtype=np.float64)
        self._last_gr_sub = np.zeros(0, dtype=np.float64)
        self._last_in_peaks_sub = np.zeros(0, dtype=np.float64)
        self._last_frames = 0
        self._settled = True

    def reset(self) -> None:
        self._clear_state()
        super().reset()

    def advance_frames(self, frames: int) -> None:
        if frames <= 0:
            return
        self._current_frame += frames
        dt_skip = float(frames) / float(self.sample_rate)
        self._hold_count = 0
        tau_det = min(0.015, max(0.001, self.release_sec * 0.25))
        self._env_lin *= math.exp(-dt_skip / tau_det)
        self._gr_db *= math.exp(-dt_skip / self.release_sec)
        self._prev_gain = 10.0 ** (-self._gr_db / 20.0)
        if self.true_peak:
            if frames >= _TP_HIST_LEN:
                self._tp_hist_l.fill(0.0)
                self._tp_hist_r.fill(0.0)
            else:
                self._tp_hist_l[:-frames] = self._tp_hist_l[frames:]
                self._tp_hist_l[-frames:] = 0.0
                self._tp_hist_r[:-frames] = self._tp_hist_r[frames:]
                self._tp_hist_r[-frames:] = 0.0
            if frames >= _TP_GROUP_DELAY:
                self._tp_delay_l.fill(0.0)
                self._tp_delay_r.fill(0.0)
            else:
                self._tp_delay_l[:-frames] = self._tp_delay_l[frames:]
                self._tp_delay_l[-frames:] = 0.0
                self._tp_delay_r[:-frames] = self._tp_delay_r[frames:]
                self._tp_delay_r[-frames:] = 0.0
        self._last_gr_sub = np.zeros(0, dtype=np.float64)
        self._last_in_peaks_sub = np.zeros(0, dtype=np.float64)
        self._last_frames = 0
        has_tp_state = self.true_peak and (
            np.any(self._tp_hist_l)
            or np.any(self._tp_hist_r)
            or np.any(self._tp_delay_l)
            or np.any(self._tp_delay_r)
        )
        if self._gr_db < 1e-6 and self._env_lin < 1e-7 and not has_tp_state:
            self._clear_state()

    def get_block_gr_stats(self, lo: int = 0, hi: Optional[int] = None) -> Tuple[float, float, int]:
        """Returns `(max_gr_db, sum_gr_db, active_frames)` over frame slice `[lo:hi]` of the last block."""
        f_total = self._last_frames
        gr_arr = self._last_gr_sub
        pk_arr = self._last_in_peaks_sub
        if f_total <= 0 or len(gr_arr) == 0:
            return 0.0, 0.0, 0
        if hi is None:
            hi = f_total
        lo = max(0, min(f_total, lo))
        hi = max(lo, min(f_total, hi))
        if hi <= lo:
            return 0.0, 0.0, 0

        if lo == 0 and hi == f_total and (f_total % _COMP_SUBBLOCK == 0):
            active = pk_arr > 3.16227766e-4
            if not np.any(active):
                return 0.0, 0.0, 0
            act_gr = gr_arr[active]
            max_gr = float(np.max(act_gr))
            sum_gr = float(_COMP_SUBBLOCK) * float(np.sum(act_gr))
            cnt = _COMP_SUBBLOCK * int(len(act_gr))
            return max_gr, sum_gr, cnt

        sb_start = lo // _COMP_SUBBLOCK
        sb_end = min(len(gr_arr), (hi + _COMP_SUBBLOCK - 1) // _COMP_SUBBLOCK)
        if sb_end <= sb_start:
            return 0.0, 0.0, 0
        idx = np.arange(sb_start, sb_end, dtype=np.intp)
        seg_s = np.maximum(lo, idx * _COMP_SUBBLOCK)
        seg_e = np.minimum(hi, np.minimum(f_total, (idx + 1) * _COMP_SUBBLOCK))
        weights = np.maximum(0, seg_e - seg_s)
        gr_slice = gr_arr[sb_start:sb_end]
        pk_slice = pk_arr[sb_start:sb_end]
        active = (weights > 0) & (pk_slice > 3.16227766e-4)
        if not np.any(active):
            return 0.0, 0.0, 0
        act_gr = gr_slice[active]
        max_gr = float(np.max(act_gr))
        w_act = weights[active]
        sum_gr = float(np.dot(act_gr, w_act))
        cnt = int(np.sum(w_act))
        return max_gr, sum_gr, cnt

    def process(self, in_l: Any, in_r: Any, frames: int) -> Tuple[Any, Any]:
        if frames <= 0:
            self._last_gr_sub = np.zeros(0, dtype=np.float64)
            self._last_in_peaks_sub = np.zeros(0, dtype=np.float64)
            self._last_frames = 0
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        if not isinstance(in_l, np.ndarray):
            in_l = np.asarray(in_l, dtype=np.float64)
        if not isinstance(in_r, np.ndarray):
            in_r = np.asarray(in_r, dtype=np.float64)
        if len(in_l) > frames:
            in_l = in_l[:frames]
        if len(in_r) > frames:
            in_r = in_r[:frames]

        has_in = bool(np.any(in_l) or np.any(in_r))
        has_tp_tail = bool(
            self.true_peak
            and (
                np.any(self._tp_hist_l)
                or np.any(self._tp_hist_r)
                or np.any(self._tp_delay_l)
                or np.any(self._tp_delay_r)
            )
        )
        if not has_in and not has_tp_tail and self._gr_db < 1e-6 and self._env_lin < 1e-7:
            self._clear_state()
            self._current_frame += frames
            return np.zeros(frames, dtype=np.float64), np.zeros(frames, dtype=np.float64)

        sr = float(self.sample_rate)
        sb = _COMP_SUBBLOCK
        n_sub = frames // sb
        rem = frames - n_sub * sb
        total_sub = n_sub + (1 if rem > 0 else 0)

        if self.true_peak:
            dl_len = _TP_GROUP_DELAY
            if frames >= dl_len:
                sig_l = np.empty(frames, dtype=np.float64)
                sig_r = np.empty(frames, dtype=np.float64)
                sig_l[:dl_len] = self._tp_delay_l
                sig_l[dl_len:] = in_l[: frames - dl_len]
                self._tp_delay_l[:] = in_l[frames - dl_len :]
                sig_r[:dl_len] = self._tp_delay_r
                sig_r[dl_len:] = in_r[: frames - dl_len]
                self._tp_delay_r[:] = in_r[frames - dl_len :]
            else:
                sig_l = self._tp_delay_l[:frames].copy()
                self._tp_delay_l[: dl_len - frames] = self._tp_delay_l[frames:]
                self._tp_delay_l[dl_len - frames :] = in_l
                sig_r = self._tp_delay_r[:frames].copy()
                self._tp_delay_r[: dl_len - frames] = self._tp_delay_r[frames:]
                self._tp_delay_r[dl_len - frames :] = in_r
            abs_max = np.maximum(np.abs(sig_l), np.abs(sig_r))
            _tp_accumulate_channel_envelope(in_l, self._tp_hist_l, self._tp_buf, abs_max)
            _tp_accumulate_channel_envelope(in_r, self._tp_hist_r, self._tp_buf, abs_max)
        else:
            sig_l = in_l
            sig_r = in_r
            abs_max = np.maximum(np.abs(in_l), np.abs(in_r))
        if n_sub > 0:
            sub_peaks = np.max(abs_max[: n_sub * sb].reshape(n_sub, sb), axis=1)
            if rem > 0:
                rem_peak = float(np.max(abs_max[n_sub * sb :]))
                sub_peaks = np.append(sub_peaks, rem_peak)
        else:
            sub_peaks = np.array([float(np.max(abs_max))], dtype=np.float64)

        dt = sb / sr
        tau_det = min(0.015, max(0.001, self.release_sec * 0.25))
        a_det_rel = math.exp(-dt / tau_det)
        hold_max = min(12, max(1, int(round(min(0.0087, self.release_sec * 0.2) * sr / sb))))
        a_att = math.exp(-dt / self.attack_sec) if self.attack_sec > 1e-5 else 0.0
        a_rel = math.exp(-dt / self.release_sec) if self.release_sec > 1e-5 else 0.0

        thresh = self.threshold_db
        slope = 1.0 if self.limit else (1.0 - 1.0 / max(1.0, self.ratio))
        is_limit = self.limit

        e = self._env_lin
        hold = self._hold_count
        s = self._gr_db
        gr_sub = np.empty(total_sub, dtype=np.float64)
        log10 = math.log10

        for i in range(total_sub):
            p = float(sub_peaks[i])
            if p >= e * 0.995:
                e = max(e, p)
                hold = hold_max
            elif hold > 0:
                hold -= 1
            else:
                e = p + a_det_rel * (e - p)

            lvl_db = 20.0 * log10(e) if e > 1e-9 else -180.0
            over = lvl_db - thresh
            tg = over * slope if over > 0.0 else 0.0

            if is_limit:
                p_db = 20.0 * log10(p) if p > 1e-9 else -180.0
                tg_peak = p_db - thresh if p_db > thresh else 0.0
                if tg_peak > s:
                    s = tg_peak
                elif tg > s:
                    s = tg + a_att * (s - tg)
                else:
                    s = tg + a_rel * (s - tg)
            else:
                if tg > s:
                    s = tg + a_att * (s - tg)
                else:
                    s = tg + a_rel * (s - tg)
            gr_sub[i] = s

        self._env_lin = e
        self._hold_count = hold
        self._gr_db = s

        g_sub = np.power(10.0, -0.05 * gr_sub)
        g_prev = np.empty(total_sub, dtype=np.float64)
        g_prev[0] = self._prev_gain
        if total_sub > 1:
            g_prev[1:] = g_sub[:-1]
        self._prev_gain = float(g_sub[-1])

        if is_limit:
            g_start = np.minimum(g_prev, g_sub)
        else:
            g_start = g_prev

        if n_sub > 0:
            g_mat = g_start[:n_sub, None] + (g_sub[:n_sub, None] - g_start[:n_sub, None]) * _COMP_SUBBLOCK_T[None, :]
            gain_vec = g_mat.ravel()
            if rem > 0:
                t_rem = np.arange(rem, dtype=np.float64) * (1.0 / rem)
                g_rem = g_start[-1] + (g_sub[-1] - g_start[-1]) * t_rem
                gain_vec = np.concatenate((gain_vec, g_rem))
        else:
            t_rem = np.arange(rem, dtype=np.float64) * (1.0 / rem)
            gain_vec = g_start[0] + (g_sub[0] - g_start[0]) * t_rem

        mix_arr, mix_s = self._eval_param_env("mix", frames, self.mix, clip_min=0.0, clip_max=1.0)
        amp_arr, amp_s = self._eval_param_env("amp", frames, self.amp, clip_min=0.0)
        self._current_frame += frames
        amp_val: Any = amp_arr if amp_arr is not None else amp_s
        wet_gain = gain_vec * self._makeup_gain
        if mix_arr is None:
            if mix_s >= 1.0:
                total_gain = wet_gain * amp_val
                eff_gr_sub = gr_sub
            elif mix_s <= 0.0:
                total_gain = (
                    amp_arr.copy()
                    if amp_arr is not None
                    else np.full(frames, amp_s, dtype=np.float64)
                )
                eff_gr_sub = np.zeros(total_sub, dtype=np.float64)
            else:
                total_gain = ((1.0 - mix_s) + mix_s * wet_gain) * amp_val
                g_eff_sub = (1.0 - mix_s) + mix_s * g_sub
                eff_gr_sub = np.maximum(0.0, -20.0 * np.log10(np.maximum(g_eff_sub, 1e-9)))
        else:
            total_gain = ((1.0 - mix_arr) + mix_arr * wet_gain) * amp_val
            if n_sub > 0:
                mix_sub = np.mean(mix_arr[: n_sub * sb].reshape(n_sub, sb), axis=1)
                if rem > 0:
                    mix_sub = np.append(mix_sub, float(np.mean(mix_arr[n_sub * sb :])))
            else:
                mix_sub = np.array([float(np.mean(mix_arr))], dtype=np.float64)
            g_eff_sub = (1.0 - mix_sub) + mix_sub * g_sub
            eff_gr_sub = np.maximum(0.0, -20.0 * np.log10(np.maximum(g_eff_sub, 1e-9)))

        self._last_gr_sub = eff_gr_sub
        self._last_in_peaks_sub = sub_peaks
        self._last_frames = frames

        out_l = sig_l * total_gain
        out_r = sig_r * total_gain

        has_tp_state = self.true_peak and (
            np.any(self._tp_hist_l)
            or np.any(self._tp_hist_r)
            or np.any(self._tp_delay_l)
            or np.any(self._tp_delay_r)
        )
        if (
            not has_in
            and not has_tp_state
            and self._gr_db < 1e-6
            and self._env_lin < 1e-7
        ):
            self._clear_state()
        else:
            self._settled = False
        return out_l, out_r


def create_fx_processor(name: str, sample_rate: int = 44100, /, **params: Any) -> FXProcessor:
    """Factory function for creating FXProcessor instances."""
    canonical = canonical_fx(name)
    if canonical == "echo":
        return EchoFX(sample_rate, **params)
    elif canonical == "reverb":
        return ReverbFX(sample_rate, **params)
    elif canonical == "convolve":
        return ConvolveFX(sample_rate, **params)
    elif canonical == "distortion":
        return DistortionFX(sample_rate, **params)
    elif canonical == "bitcrusher":
        return BitcrusherFX(sample_rate, **params)
    elif canonical == "flanger":
        return FlangerFX(sample_rate, **params)
    elif canonical in ("lpf", "hpf", "bpf"):
        return FilterFX(sample_rate, mode=canonical, **params)
    elif canonical == "pan":
        return PanFX(sample_rate, **params)
    elif canonical == "level":
        return LevelFX(sample_rate, **params)
    elif canonical == "slicer":
        return SlicerFX(sample_rate, **params)
    elif canonical == "sidechain":
        return SidechainFX(sample_rate, **params)
    elif canonical == "eq":
        return EQFX(sample_rate, **params)
    elif canonical == "vowel":
        return VowelFX(sample_rate, **params)
    elif canonical == "body":
        return BodyFX(sample_rate, **params)
    elif canonical == "compressor":
        return CompressorFX(sample_rate, **params)
    raise ValueError(f"Unhandled FX processor type '{canonical}'")


FX_CLASSES = {
    "echo": EchoFX,
    "reverb": ReverbFX,
    "convolve": ConvolveFX,
    "distortion": DistortionFX,
    "bitcrusher": BitcrusherFX,
    "flanger": FlangerFX,
    "lpf": FilterFX,
    "hpf": FilterFX,
    "bpf": FilterFX,
    "pan": PanFX,
    "level": LevelFX,
    "slicer": SlicerFX,
    "sidechain": SidechainFX,
    "eq": EQFX,
    "vowel": VowelFX,
    "formant": VowelFX,
    "body": BodyFX,
    "compressor": CompressorFX,
}
