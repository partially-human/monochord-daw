"""Audio effects, modulation, routing buses, and sound design generators."""

import contextlib
from dataclasses import replace
import math
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import warnings

from monochord.backend.base import AudioBackend, FXNode
from monochord.backend.native.fx import SLICER_WAVES, _validate_filter_slope, _validate_slicer_wave, canonical_fx
from monochord.dsl.context import (
    get_timeline_context,
    pop_timeline_context,
    push_timeline_context,
)
from monochord.dsl.notes import play, play_hz
from monochord.dsl.threads import get_session
from monochord.dsl.time import get_current_clock, sleep


def _next_fx_id(name: str) -> str:
    """Generates a reproducible session-isolated unique FX ID."""
    session = get_session()
    with session._fx_counter_lock:
        session._fx_id_counter += 1
        return f"{name}_{session._fx_id_counter}"


def _is_sequence_like(val: Any) -> bool:
    """Returns True if `val` is a list/tuple or Monochord Ring/ToneRow sequence."""
    return isinstance(val, (list, tuple)) or type(val).__name__ in ("Ring", "ToneRow")


def _validate_fx_unit_interval(fx_name: str, param_name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"fx({fx_name!r}) {param_name} must be a finite number in [0.0, 1.0], got {val!r}"
        )
    vf = float(val)
    if not math.isfinite(vf) or vf < 0.0 or vf > 1.0:
        raise ValueError(
            f"fx({fx_name!r}) {param_name} must be a finite number in [0.0, 1.0], got {val!r}"
        )
    return vf


def _validate_fx_res(fx_name: str, param_name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"fx({fx_name!r}) {param_name} must be in [0.0, 1.0), got {val!r}"
        )
    vf = float(val)
    if not math.isfinite(vf) or vf < 0.0 or vf >= 1.0:
        raise ValueError(
            f"fx({fx_name!r}) {param_name} must be in [0.0, 1.0), got {val!r}"
        )
    return vf


def _validate_fx_pan(fx_name: str, param_name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"fx({fx_name!r}) {param_name} must be a finite number in [-1.0, 1.0], got {val!r}"
        )
    vf = float(val)
    if not math.isfinite(vf) or vf < -1.0 or vf > 1.0:
        raise ValueError(
            f"fx({fx_name!r}) {param_name} must be a finite number in [-1.0, 1.0], got {val!r}"
        )
    return vf


def _validate_fx_amp(fx_name: str, param_name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"fx({fx_name!r}) {param_name} must be a finite number >= 0.0, got {val!r}"
        )
    vf = float(val)
    if not math.isfinite(vf) or vf < 0.0:
        raise ValueError(
            f"fx({fx_name!r}) {param_name} must be a finite number >= 0.0, got {val!r}"
        )
    return vf


def _validate_fx_eq_gain_db(fx_name: str, param_name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"fx({fx_name!r}) {param_name} must be a finite number in [-60.0, 60.0] dB, got {val!r}"
        )
    vf = float(val)
    if not math.isfinite(vf) or vf < -60.0 or vf > 60.0:
        raise ValueError(
            f"fx({fx_name!r}) {param_name} must be a finite number in [-60.0, 60.0] dB, got {val!r}"
        )
    return vf


def _validate_fx_cutoff_hz(fx_name: str, param_name: str, val: Any) -> float:
    from monochord.backend.native.fx import _to_hz

    return _to_hz(val, midi_below_135=True)


_FX_PARAM_VALIDATORS: Dict[str, Dict[str, Callable[[str, str, Any], float]]] = {
    "reverb": {
        "room": _validate_fx_unit_interval,
        "damp": _validate_fx_unit_interval,
        "mix": _validate_fx_unit_interval,
        "amp": _validate_fx_amp,
    },
    "lpf": {
        "cutoff": _validate_fx_cutoff_hz,
        "res": _validate_fx_res,
        "mix": _validate_fx_unit_interval,
        "amp": _validate_fx_amp,
    },
    "hpf": {
        "cutoff": _validate_fx_cutoff_hz,
        "res": _validate_fx_res,
        "mix": _validate_fx_unit_interval,
        "amp": _validate_fx_amp,
    },
    "bpf": {
        "cutoff": _validate_fx_cutoff_hz,
        "res": _validate_fx_res,
        "mix": _validate_fx_unit_interval,
        "amp": _validate_fx_amp,
    },
    "echo": {
        "mix": _validate_fx_unit_interval,
        "amp": _validate_fx_amp,
    },
    "distortion": {
        "distort": _validate_fx_unit_interval,
        "mix": _validate_fx_unit_interval,
        "amp": _validate_fx_amp,
    },
    "pan": {
        "pan": _validate_fx_pan,
        "amp": _validate_fx_amp,
    },
    "level": {
        "amp": _validate_fx_amp,
    },
    "eq": {
        "low_shelf": _validate_fx_eq_gain_db,
        "mid_gain": _validate_fx_eq_gain_db,
        "high_shelf": _validate_fx_eq_gain_db,
        "mix": _validate_fx_unit_interval,
        "amp": _validate_fx_amp,
    },
    "convolve": {
        "mix": _validate_fx_unit_interval,
        "amp": _validate_fx_amp,
    },
    "bitcrusher": {
        "mix": _validate_fx_unit_interval,
        "amp": _validate_fx_amp,
    },
    "flanger": {
        "mix": _validate_fx_unit_interval,
        "amp": _validate_fx_amp,
    },
    "slicer": {
        "mix": _validate_fx_unit_interval,
        "amp": _validate_fx_amp,
    },
    "sidechain": {
        "mix": _validate_fx_unit_interval,
        "amp": _validate_fx_amp,
    },
    "vowel": {
        "mix": _validate_fx_unit_interval,
        "amp": _validate_fx_amp,
    },
    "body": {
        "mix": _validate_fx_unit_interval,
        "amp": _validate_fx_amp,
    },
    "compressor": {
        "mix": _validate_fx_unit_interval,
        "amp": _validate_fx_amp,
    },
}


def _fx_validators_for(name: str) -> Dict[str, Callable[[str, str, Any], float]]:
    validators = _FX_PARAM_VALIDATORS.get(name)
    if validators is not None:
        return validators
    from monochord.backend.native.fx import _FX_ALIASES

    canon = _FX_ALIASES.get(str(name).lstrip(":").lower())
    return _FX_PARAM_VALIDATORS.get(canon, {}) if canon is not None else {}


def _resolve_param_envs_to_seconds(
    param_env_beats: Dict[str, Tuple[Tuple[float, float], ...]],
    clock: Any,
    from_beat: Optional[float] = None,
) -> Dict[str, Tuple[Tuple[float, float], ...]]:
    """Converts beat-offset FX parameter breakpoint envelopes to seconds relative to FX start."""
    resolved: Dict[str, Tuple[Tuple[float, float], ...]] = {}
    start_b = (
        float(from_beat)
        if from_beat is not None
        else (float(clock.logical_beats) if clock is not None else 0.0)
    )
    for p_key, beat_pts in param_env_beats.items():
        sec_pts: List[Tuple[float, float]] = []
        for b_off, val in beat_pts:
            if clock is not None and b_off > 0.0:
                t_sec = max(0.0, float(clock.duration_to_seconds(b_off, from_beat=start_b)))
            else:
                t_sec = 0.0 if b_off == 0.0 else float(b_off)
            sec_pts.append((t_sec, float(val)))
        resolved[p_key] = tuple(sec_pts)
    return resolved


def _resolve_fx_params(
    name: str,
    raw_params: Dict[str, Any],
    backend: Optional[AudioBackend],
    clock: Any,
    from_beat: Optional[float] = None,
) -> Dict[str, Any]:
    """Validate FX parameters against the backend and convert beat durations to seconds."""
    if backend is not None:
        accepted_fx = backend.fx_params(name)
        if accepted_fx is not None:
            unknown = set(raw_params) - set(accepted_fx)
            if unknown:
                from monochord.dsl.params import _format_unknown_params_error
                raise TypeError(
                    _format_unknown_params_error(
                        f"fx('{name}')",
                        unknown,
                        list(accepted_fx),
                        kind="fx",
                        param_desc="valid parameters",
                    )
                )

    params = dict(raw_params)
    validators = _fx_validators_for(name)
    param_env_beats: Dict[str, Tuple[Tuple[float, float], ...]] = {}

    for p_key, p_val in raw_params.items():
        if p_key in validators:
            validator = validators[p_key]
            if _is_sequence_like(p_val):
                if p_key == "cutoff" and raw_params.get("cutoff_end") is not None:
                    raise ValueError(
                        f"fx({name!r}) cutoff breakpoint envelope conflicts with cutoff_end; "
                        f"specify either cutoff=[(beat, val), ...] or a scalar cutoff with cutoff_end"
                    )
                from monochord.dsl.params import _parse_breakpoint_envelope

                beat_pts = _parse_breakpoint_envelope(
                    p_val,
                    param_name=f"fx({name!r}) {p_key}",
                    clock=None,
                    from_beat=0.0,
                    transform=lambda _b, v, _fn=validator, _n=name, _k=p_key: _fn(_n, _k, v),
                )
                param_env_beats[p_key] = tuple((float(b), float(v)) for b, v in beat_pts)
                first_val = float(beat_pts[0][1])
                if p_key == "cutoff":
                    # Preserve unambiguous Hz when first_val < 135 so FilterFX._to_hz does not treat it as MIDI.
                    params[p_key] = first_val if first_val >= 135.0 else f"{first_val!r}hz"
                else:
                    params[p_key] = first_val
            else:
                validated_val = validator(name, p_key, p_val)
                if p_key != "cutoff":
                    params[p_key] = validated_val
        elif _is_sequence_like(p_val):
            extra_hint = ""
            if name == "vowel" and p_key == "vowel":
                from monochord.backend.native.oscillators import VOWEL_FORMANTS
                extra_hint = f" (valid vowels: {sorted(VOWEL_FORMANTS)})"
            elif name == "body" and p_key == "profile":
                from monochord.backend.native.oscillators import BODY_PROFILES
                extra_hint = f" (valid profiles: {sorted(BODY_PROFILES)})"
            elif name == "slicer" and p_key == "wave":
                extra_hint = f" (valid waves: {list(SLICER_WAVES)})"
            if validators:
                valid_list = ", ".join(repr(k) for k in validators)
                raise ValueError(
                    f"fx({name!r}) parameter {p_key!r} does not support breakpoint envelopes "
                    f"(got {p_val!r}){extra_hint}; automatable parameters for {name!r} are: {valid_list}"
                )
            raise ValueError(
                f"fx({name!r}) parameter {p_key!r} does not support breakpoint envelopes "
                f"(got {p_val!r}){extra_hint}"
            )

    if name in ("lpf", "hpf", "bpf"):
        if "slope" in params:
            params["slope"] = _validate_filter_slope(params["slope"], mode=name)
        if "cutoff_end" in params and params["cutoff_end"] is not None:
            _validate_fx_cutoff_hz(name, "cutoff_end", params["cutoff_end"])
    if name == "compressor" and "true_peak" in params and not isinstance(params["true_peak"], bool):
        raise TypeError(
            f"compressor true_peak must be a bool (True or False), got {params['true_peak']!r}"
        )
    if name == "vowel" and "vowel" in params:
        from monochord.backend.native.oscillators import VOWEL_FORMANTS
        from monochord.core.notes import _strip_colon
        v_raw = params["vowel"]
        if not isinstance(v_raw, str) or _strip_colon(v_raw).lower() not in VOWEL_FORMANTS:
            raise ValueError(
                f"Unknown vowel {v_raw!r}. Valid vowels: {sorted(VOWEL_FORMANTS)}"
            )
        params["vowel"] = _strip_colon(v_raw).lower()
    if name == "body" and "profile" in params:
        from monochord.backend.native.oscillators import BODY_PROFILES
        from monochord.core.notes import _strip_colon
        p_raw = params["profile"]
        if not isinstance(p_raw, str) or _strip_colon(p_raw).lower() not in BODY_PROFILES:
            raise ValueError(
                f"Unknown body profile {p_raw!r}. Valid profiles: {sorted(BODY_PROFILES)}"
            )
        params["profile"] = _strip_colon(p_raw).lower()
    if name == "slicer" and "wave" in params:
        params["wave"] = _validate_slicer_wave(params["wave"])
    # Convert beat-based time parameters to seconds based on current BPM / tempo map
    start_b: Optional[float] = None
    if clock is not None:
        start_b = clock.logical_beats if from_beat is None else float(from_beat)
        params["_clock"] = clock
        params["_start_beat"] = start_b
        if name == "echo":
            phase_beats = float(params.get("phase", 0.25))
            params["_phase_beats"] = phase_beats
            params["phase"] = clock.duration_to_seconds(phase_beats, from_beat=from_beat)
            decay_beats = float(params.get("decay", 2.0))
            params["_decay_beats"] = decay_beats
            params["decay"] = clock.duration_to_seconds(decay_beats, from_beat=from_beat)
            if "max_phase" in raw_params:
                params["_explicit_max_phase"] = float(raw_params["max_phase"])
        elif name == "slicer":
            phase_beats = float(params.get("phase", 0.5))
            params["_phase_beats"] = phase_beats
            params["phase"] = clock.duration_to_seconds(phase_beats, from_beat=from_beat)
        elif name == "flanger":
            phase_beats = float(params.get("phase", 1.0))
            params["_phase_beats"] = phase_beats
            params["phase"] = clock.duration_to_seconds(phase_beats, from_beat=from_beat)
        elif name in ("sidechain", "duck", "ducking"):
            phase_beats = float(params.get("phase", 0.5))
            params["_phase_beats"] = phase_beats
            params["phase"] = clock.duration_to_seconds(phase_beats, from_beat=from_beat)
            attack_beats = float(params.get("attack", 0.005))
            params["_attack_beats"] = attack_beats
            params["attack"] = clock.duration_to_seconds(attack_beats, from_beat=from_beat)
            release_beats = float(params.get("release", 0.18))
            params["_release_beats"] = release_beats
            params["release"] = clock.duration_to_seconds(release_beats, from_beat=from_beat)
        # Note: fx("compressor") attack and release are in seconds (documented exception to beats).
    if param_env_beats:
        params["_param_env_beats"] = param_env_beats
        params["_param_envs"] = _resolve_param_envs_to_seconds(
            param_env_beats,
            clock,
            from_beat=start_b if start_b is not None else from_beat,
        )
    return params


def _bus_fx_match_key(params: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize FX params for bus reuse comparison across tempo changes."""
    out = {k: v for k, v in params.items() if k not in ("_clock", "_start_beat", "_param_envs")}
    if "_phase_beats" in out:
        out.pop("phase", None)
    if "_decay_beats" in out:
        out.pop("decay", None)
    if "_attack_beats" in out:
        out.pop("attack", None)
    if "_release_beats" in out:
        out.pop("release", None)
    return out


_NOOP_EQ_WARNING = (
    "fx('eq') has all gains at 0 dB (low_shelf=0, mid_gain=0, high_shelf=0) "
    "and is a no-op; set low_shelf, mid_gain, or high_shelf"
)


def _is_nonzero_eq_gain_val(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    if callable(val):
        return True
    if isinstance(val, (int, float)):
        return float(val) != 0.0
    if isinstance(val, (list, tuple)):
        for item in val:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                if _is_nonzero_eq_gain_val(item[1]):
                    return True
            elif _is_nonzero_eq_gain_val(item):
                return True
        return False
    return True


def _has_nonzero_eq_gain(params: Dict[str, Any]) -> bool:
    eq_keys = ("low_shelf", "mid_gain", "high_shelf", "low_gain", "high_gain")
    for k in eq_keys:
        if k in params and _is_nonzero_eq_gain_val(params[k]):
            return True
    for env_key in ("_param_env_beats", "_param_envs"):
        envs = params.get(env_key)
        if isinstance(envs, dict):
            for k in eq_keys:
                if k in envs and _is_nonzero_eq_gain_val(envs[k]):
                    return True
    return False


def _warn_if_ignored_filter_res(
    fx_name: str,
    raw_params: Dict[str, Any],
    session: Any,
) -> None:
    if fx_name not in ("lpf", "hpf"):
        return
    slope_raw = raw_params.get("slope")
    if isinstance(slope_raw, bool) or slope_raw != 24:
        return
    res_raw = raw_params.get("res")
    if res_raw is None or isinstance(res_raw, bool):
        return
    has_nonzero_res = False
    if isinstance(res_raw, (int, float)):
        vf = float(res_raw)
        has_nonzero_res = math.isfinite(vf) and (0.0 < vf < 1.0)
    elif isinstance(res_raw, (list, tuple)):
        for item in res_raw:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                v_item = item[1]
                if not isinstance(v_item, bool) and isinstance(v_item, (int, float)):
                    vf = float(v_item)
                    if math.isfinite(vf) and (0.0 < vf < 1.0):
                        has_nonzero_res = True
                        break
    if not has_nonzero_res:
        return
    w_msg = (
        f"fx({fx_name!r}, slope=24, res={res_raw!r}): slope=24 uses fixed Butterworth Q "
        f"(0.54, 1.31) and ignores res; remove res or use slope=12"
    )
    if session is not None and hasattr(session, "warnings") and w_msg not in session.warnings:
        session.warnings.append(w_msg)


_MONOCHORD_PKG_PREFIX = (
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/") + "/"
)


def _is_internal_monochord_file(co_filename: str) -> bool:
    if not co_filename or co_filename.startswith("<"):
        return False
    return os.path.abspath(co_filename).replace("\\", "/").startswith(_MONOCHORD_PKG_PREFIX)


def _caller_frame_info(depth: int = 2) -> Tuple[Optional[str], Optional[int], bool]:
    """Resolve (caller_file, caller_line, internal) for the caller of an FX or bus block."""
    caller_line = None
    caller_file = None
    internal = False  # opened by a library helper inside monochord/, not by the script
    try:
        frame = sys._getframe(depth)
        while frame and frame.f_code.co_filename.endswith("contextlib.py"):
            frame = frame.f_back
        internal = bool(frame) and _is_internal_monochord_file(frame.f_code.co_filename)
        while frame:
            fn = frame.f_code.co_filename
            if fn.endswith("contextlib.py") or _is_internal_monochord_file(fn):
                frame = frame.f_back
            else:
                break
        if frame:
            caller_line = frame.f_lineno
            caller_file = frame.f_code.co_filename
    except Exception:
        pass
    return caller_file, caller_line, internal


class fx(contextlib.ContextDecorator):
    """Context manager and decorator for applying DSP audio effects.
    Continuous FX parameters (`reverb`: `room`/`damp`/`mix`/`amp`; `lpf`/`hpf`/`bpf`: `cutoff`/`res`/`mix`/`amp`;
    `echo`: `mix`/`amp`; `distortion`: `distort`/`mix`/`amp`; `pan`: `pan`/`amp`; `level`: `amp`;
    `eq`: `low_shelf`/`mid_gain`/`high_shelf`/`mix`/`amp`; plus `mix`/`amp` on all other FX) accept
    breakpoint envelopes `[(beat, value), ...]` where `beat` is relative to the `with fx(...):` or
    `bus(fx=...)` block's entry beat (`0` = block entry; duplicate beats step cleanly; `cutoff`
    interpolates logarithmically in Hz).

    Supports nested FX chains, automatic BPM synchronization for time-based
    parameters (phase, decay), and clean routing to parent effects or master output.

    Available effects:
    - 'echo': Delay with feedback and decay
    - 'reverb': Schroeder/Freeverb reverberation
    - 'convolve': Impulse-response (IR) convolution reverb (`ir="hall.wav"`)
    - 'distortion': Soft-clipping saturation
    - 'bitcrusher': Bit depth reduction & sample rate decimation
    - 'flanger': Modulated delay line with feedback
    - 'lpf' / 'hpf' / 'bpf': Resonant State-Variable Filters (`cutoff` < 135 is MIDI note so `cutoff=110` is ~4.7 kHz; >= 135 is Hz; or pass `"110hz"` / `"C4"`; `slope=12` default has `res=0` -> Q = 1.0 with a +1.25 dB peak near `cutoff`, never flat; `slope=24` on `lpf`/`hpf` cascades two Butterworth biquad stages with Q = 0.54 and 1.31 for -3 dB at `cutoff` and -24 dB/oct regardless of `res`)
    - 'eq': 3-band series RBJ equalizer (`low_shelf`, `mid_gain`, `high_shelf` in dB; `low_freq`, `mid_freq`, `high_freq` always in Hz; `mid_q` bell Q)
    - 'pan': Stereo panner
    - 'level': Gain attenuation / amplification
    - 'slicer': Rhythmic amplitude gating / tremolo (`phase` in beats, `wave` in `'square'`/`'sine'`/`'tri'`/`'saw'`, `pulse_width` for `'square'`)
    - 'sidechain': Sidechain ducking triggered by matching events (`trigger="drums.kick"`, `duck_db`, `amount`, `attack` and `release` in beats, `curve`) or periodic pumping at `phase` beats when `trigger=None` (if an explicit `trigger=` matches no events, no ducking is applied and `monochord check` emits a warning)
    - 'compressor': Linked-stereo dynamics compressor / brickwall limiter (`threshold_db`, `ratio`, `attack` and `release` in **seconds**, `makeup_db`, `limit`, `true_peak`; `limit=True` acts as a brickwall limiter at `threshold_db` and ignores `ratio`, `true_peak=True` enables 4x oversampled BS.1770-4 true-peak detection, and `run_track(..., gain_db=)` applies after top-level FX)

    Examples:
        >>> with fx("reverb", room=0.8, mix=[(0, 0.5), (4, 0.0)]):
        ...     play(60)
        >>> with fx("lpf", cutoff=[(0, "400hz"), (4, "4000hz")]):
        ...     play(60, synth="saw", sustain=4)
        >>> with fx("echo", phase=0.5, decay=2):
        ...     sample("loop_amen")
        >>> @fx("distortion", distort=0.7)
        ... def solo():
        ...     play(72)
    """

    def __init__(self, name: str, bus: Optional[str] = None, **params: Any):
        from monochord.core.notes import _strip_colon

        self._raw_name = _strip_colon(str(name)).lower()
        self.name = canonical_fx(name)
        self.bus = str(bus).strip() if bus is not None else None
        self.raw_params = dict(params)
        self._node: Optional[FXNode] = None
        self._backend: Optional[AudioBackend] = None
        self._clock: Any = None
        self._enter_beat: Optional[float] = None
        self._exit_beat: Optional[float] = None
        self._active_span: Optional[List[Any]] = None

    def _build_node(
        self,
        backend: Optional[AudioBackend],
        clock: Any,
        *,
        fx_id: Optional[str] = None,
        parent_id: Optional[str] = None,
        bus_name: Optional[str] = None,
        is_send_bus: bool = False,
        caller_info: Optional[Tuple[Optional[str], Optional[int], bool]] = None,
        enter_beat: Optional[float] = None,
        start_time: Optional[float] = None,
        span_clock: Any = None,
        span_enter_beat: Optional[float] = None,
        bus_fx: bool = False,
        enclosing_bus: Optional[str] = None,
    ) -> FXNode:
        if enter_beat is None:
            enter_beat = clock.logical_beats if clock is not None else 0.0
        self._enter_beat = enter_beat
        self._exit_beat = None
        params = _resolve_fx_params(self.name, self.raw_params, backend, clock, from_beat=enter_beat)
        effective_bus = bus_name if bus_name is not None else self.bus
        if effective_bus is not None:
            params["bus"] = effective_bus
        if is_send_bus and self.name in ("reverb", "convolve", "echo", "delay"):
            params.setdefault("mix", 1.0)

        if start_time is None:
            start_time = clock.logical_seconds if clock else 0.0
        if fx_id is None:
            fx_id = _next_fx_id(self.name)
        if caller_info is None:
            caller_info = _caller_frame_info(depth=3)
        caller_file, caller_line, internal = caller_info
        sess = get_session()

        node = FXNode(
            fx_id=fx_id,
            name=self.name,
            params=params,
            parent_id=parent_id,
            start_time=start_time,
            line=caller_line,
            source_file=caller_file,
            bus=effective_bus,
        )
        node.internal = internal
        node.bus_fx = bus_fx
        node.is_send_bus = bool(is_send_bus)
        node.raw_name = getattr(self, "_raw_name", self.name)
        node.enclosing_bus = enclosing_bus if not getattr(node, "bus", None) else None
        node.top_level = not bool(getattr(get_timeline_context(), "is_thread", False))
        eff_span_clock = span_clock if span_clock is not None else clock
        eff_span_enter = float(span_enter_beat if span_enter_beat is not None else enter_beat)
        span: List[Any] = [eff_span_enter, None, eff_span_clock]
        node._retime_spans = [span]
        node._retime_clock = clock
        if backend is not None:
            backend.register_fx(node)
        if not internal and self.name in ("lpf", "hpf", "bpf"):
            from monochord.dsl.params import _warn_if_ambiguous_cutoff
            if "cutoff" in self.raw_params:
                _warn_if_ambiguous_cutoff(
                    self.raw_params["cutoff"],
                    param_name="cutoff",
                    fx_name=self.name,
                    session=sess,
                )
            if "cutoff_end" in self.raw_params:
                _warn_if_ambiguous_cutoff(
                    self.raw_params["cutoff_end"],
                    param_name="cutoff_end",
                    fx_name=self.name,
                    session=sess,
                )
            _warn_if_ignored_filter_res(self.name, self.raw_params, sess)
        if (
            not internal
            and self.name == "compressor"
            and bool(self.raw_params.get("limit"))
            and self.raw_params.get("ratio") is not None
        ):
            r_val = self.raw_params["ratio"]
            w_msg = (
                f"fx('compressor', limit=True, ratio={r_val!r}): limit=True operates as a "
                f"brickwall limiter at threshold_db and ignores ratio"
            )
            if hasattr(sess, "warnings") and w_msg not in sess.warnings:
                sess.warnings.append(w_msg)
        if not internal and self.name == "eq" and not _has_nonzero_eq_gain(self.raw_params):
            if hasattr(sess, "warnings") and _NOOP_EQ_WARNING not in sess.warnings:
                sess.warnings.append(_NOOP_EQ_WARNING)
        self._active_span = span
        self._node = node
        self._backend = backend
        self._clock = clock
        if clock is not None and hasattr(sess, "_retimed_callbacks"):
            had_conductor_tm = bool(
                getattr(clock, "_is_conductor", False)
                and getattr(clock, "tempo_map", None) is not None
            )

            def _retime_fx(
                fx_self: "fx" = self,
                fx_node: FXNode = node,
                clk: Any = clock,
                bk: Optional[AudioBackend] = backend,
                b0: float = float(enter_beat),
                eff_bus: Optional[str] = effective_bus,
                send_bus: bool = is_send_bus,
                preserve_end: bool = False,
                _had_cond_tm: bool = had_conductor_tm,
            ) -> None:
                spans = getattr(fx_node, "_retime_spans", None) or [[b0, fx_self._exit_beat, clk]]
                retime_clk = getattr(fx_node, "_retime_clock", None) or clk
                auth_clk = (
                    retime_clk._authoritative_clock_unlocked()
                    if getattr(retime_clk, "_is_conductor", False)
                    and hasattr(retime_clk, "_authoritative_clock_unlocked")
                    else retime_clk
                )

                def _span_beat_to_sec(s_clk: Any, b_val: float) -> float:
                    if s_clk is None:
                        return 0.0
                    if hasattr(s_clk, "resolve_beat_to_seconds"):
                        return float(s_clk.resolve_beat_to_seconds(b_val))
                    return float(s_clk.beat_to_seconds(b_val))

                def _span_start_to_retime_beat(s_clk: Any, b_val: float, t_sec: float) -> float:
                    if s_clk is None or s_clk is retime_clk or getattr(s_clk, "_follows_conductor", True):
                        return float(b_val)
                    if hasattr(retime_clk, "resolve_seconds_to_beat"):
                        return float(retime_clk.resolve_seconds_to_beat(t_sec))
                    if hasattr(auth_clk, "seconds_to_beat"):
                        return float(auth_clk.seconds_to_beat(t_sec))
                    return float(b0)

                start_times: List[float] = []
                start_retime_beats: List[float] = []
                end_times: List[float] = []
                for s in spans:
                    s_clk = s[2] if len(s) > 2 and s[2] is not None else retime_clk
                    if s[0] is not None:
                        t0 = _span_beat_to_sec(s_clk, float(s[0]))
                        start_times.append(t0)
                        start_retime_beats.append(_span_start_to_retime_beat(s_clk, float(s[0]), t0))
                    if s[1] is not None:
                        end_times.append(_span_beat_to_sec(s_clk, float(s[1])))

                if start_times:
                    fx_node.start_time = min(start_times)
                    min_b0 = min(start_retime_beats)
                else:
                    min_b0 = b0
                    fx_node.start_time = _span_beat_to_sec(retime_clk, min_b0)
                fx_node._own_start_time = float(fx_node.start_time)  # type: ignore[attr-defined]
                prev_end = fx_node.end_time
                if not (_had_cond_tm and end_times and not preserve_end):
                    new_p = _resolve_fx_params(fx_self.name, fx_self.raw_params, bk, auth_clk, from_beat=min_b0)
                    new_p["_clock"] = retime_clk
                    if eff_bus is not None:
                        new_p["bus"] = eff_bus
                    if send_bus and fx_self.name in ("reverb", "convolve", "echo", "delay"):
                        new_p.setdefault("mix", 1.0)
                    fx_node.params.update(new_p)
                elif "_param_env_beats" in fx_node.params:
                    fx_node.params["_param_envs"] = _resolve_param_envs_to_seconds(
                        fx_node.params["_param_env_beats"],
                        auth_clk,
                        from_beat=min_b0,
                    )
                if not preserve_end:
                    fx_node._own_end_time = max(end_times) if end_times else None
                    fx_node.end_time = fx_node.start_time
                else:
                    fx_node.end_time = max(fx_node.start_time, prev_end)
                if bk is not None:
                    if hasattr(bk, "retime_fx"):
                        bk.retime_fx(fx_node)
                    if end_times:
                        bk.end_fx(fx_node.fx_id, max(end_times))

            node._retime_fn = _retime_fx  # type: ignore[attr-defined]
            sess._retimed_callbacks.append(_retime_fx)
        return node

    def __enter__(self) -> "fx":
        session = get_session()
        clock = get_current_clock()
        backend = session.backend
        curr = get_timeline_context()

        parent_node = curr.fx_stack[-1] if curr.fx_stack else None
        parent_id = parent_node.fx_id if parent_node is not None else None

        caller_info = _caller_frame_info(depth=2)
        node = self._build_node(
            backend,
            clock,
            parent_id=parent_id,
            caller_info=caller_info,
            enclosing_bus=curr.bus_name,
        )
        push_timeline_context(replace(curr, fx_stack=curr.fx_stack + (node,)))
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        popped = pop_timeline_context()
        if popped.fx_stack:
            closing_node = popped.fx_stack[-1]
            backend = self._backend or get_session().backend
            clock = self._clock or get_current_clock()
            self._exit_beat = clock.logical_beats if clock is not None else 0.0
            if self._active_span is not None:
                self._active_span[1] = float(self._exit_beat)
            end = clock.logical_seconds if clock else 0.0
            backend.end_fx(closing_node.fx_id, end)
        return False



def set_fx(name: str, **params: Any) -> None:
    """Configures a global effect for testing or interactive play."""
    session = get_session()
    clock = get_current_clock()
    canonical = canonical_fx(name)
    enter_beat = clock.logical_beats if clock is not None else 0.0
    p = _resolve_fx_params(canonical, params, session.backend, clock, from_beat=enter_beat)
    if canonical in ("lpf", "hpf", "bpf"):
        from monochord.dsl.params import _warn_if_ambiguous_cutoff
        if "cutoff" in params:
            _warn_if_ambiguous_cutoff(params["cutoff"], param_name="cutoff", fx_name=canonical, session=session)
        if "cutoff_end" in params:
            _warn_if_ambiguous_cutoff(params["cutoff_end"], param_name="cutoff_end", fx_name=canonical, session=session)
        _warn_if_ignored_filter_res(canonical, params, session)
    elif canonical == "compressor":
        if bool(params.get("limit")) and params.get("ratio") is not None:
            r_val = params["ratio"]
            w_msg = (
                f"fx('compressor', limit=True, ratio={r_val!r}): limit=True operates as a "
                f"brickwall limiter at threshold_db and ignores ratio"
            )
            if hasattr(session, "warnings") and w_msg not in session.warnings:
                session.warnings.append(w_msg)
    elif canonical == "eq":
        if not _has_nonzero_eq_gain(params):
            if hasattr(session, "warnings") and _NOOP_EQ_WARNING not in session.warnings:
                session.warnings.append(_NOOP_EQ_WARNING)
    session.backend.set_fx(canonical, **p)


_fx_cls = fx


class bus(contextlib.ContextDecorator):
    """Routes enclosed notes, samples, and child threads to a named sub-bus.
    Breakpoint `beat` offsets in `amp=[(beat, amp), ...]` are relative to the `with bus(...):`
    block's entry beat (`0` = block entry; a bus entered at beat 8 with `(8.01, 1.0)` opens at
    timeline beat 16.01, and `amp=[(4, 0)]` cuts the bus 4 beats after block entry).

    Allows sub-bus grouping, stem separation, and optional bus-level effects.
    A thread's level and stem (`<thread>.wav`) are measured post its insert chain (including
    insert-bus `fx=` and enclosing `with fx(...)`) in `check --audio`, `render`, and
    `render --stems` alike; thread stems plus send-bus stems (`stem_<bus>.wav`) sum to the
    master mix (master soft limiter and shared nonlinear FX excluded).

    Args:
        name: Name of the sub-bus (e.g. 'drums', 'bass', 'leads', 'reverb').
        amp: Bus volume multiplier (default 1.0), or a breakpoint envelope `[(beat, amp), ...]`
             where `beat` is relative to the `with bus(...):` block's entry beat (`0` = block
             entry; e.g. a bus entered at beat 8 with `(8.01, 1.0)` opens at timeline beat 16.01,
             and `[(0, 1.0), (4, 1.0), (4, 0.0)]` or `[(4, 0)]` is a hard "power cut" 4 beats
             after block entry that silences reverb/FX tails).
        pan: Bus stereo pan offset (default 0.0).
        fx: Optional effect context manager, FXNode, or list of effects to wrap the bus.
        send: Optional default send level for enclosed events/threads (0.0 to 1.0).

    Examples:
        >>> with bus("drums"):
        ...     sample("kick"); sleep(1)
        >>> with bus("reverb", fx=fx("reverb", room=0.8, damp=0.5), send=0.3):
        ...     @in_thread(name="lead")
        ...     def _lead(): ...
        ...     @in_thread(name="chords")
        ...     def _chords(): ...
    """

    def __init__(
        self,
        name: str,
        amp: Union[float, Sequence[Tuple[float, float]]] = 1.0,
        pan: float = 0.0,
        fx: Optional[Union[Any, Sequence[Any]]] = None,
        send: Optional[float] = None,
    ):
        self.name = str(name).strip()
        if isinstance(amp, (_fx_cls, FXNode)) or (
            isinstance(amp, (list, tuple)) and any(isinstance(item, (_fx_cls, FXNode)) for item in amp)
        ):
            example = f"bus({self.name!r}, fx=...)"
            if self.name != "verb":
                example += " (e.g. bus('verb', fx=...))"
            raise TypeError(
                f"bus({self.name!r}, ...) received an fx object as 'amp' (2nd positional argument); "
                f"pass fx as a keyword argument: {example}"
            )
        if isinstance(amp, (list, tuple)):
            from monochord.dsl.params import _parse_breakpoint_envelope

            def _validate_bus_amp(_b: float, v: Any) -> float:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError(f"bus amp must be a number >= 0, got {v!r}")
                vf = float(v)
                if not math.isfinite(vf) or vf < 0.0:
                    raise ValueError(f"bus amp must be a finite number >= 0, got {v!r}")
                return vf

            validated = _parse_breakpoint_envelope(
                amp,
                param_name="bus amp",
                clock=None,
                from_beat=0.0,
                transform=_validate_bus_amp,
            )
            self._amp_env_raw: Optional[List[Tuple[float, float]]] = validated
            self.amp = 1.0
        else:
            if isinstance(amp, bool) or not isinstance(amp, (int, float)):
                raise ValueError(f"bus amp must be a number >= 0, got {amp!r}")
            amp_f = float(amp)
            if not math.isfinite(amp_f) or amp_f < 0.0:
                raise ValueError(f"bus amp must be a finite number >= 0, got {amp!r}")
            self._amp_env_raw = None
            self.amp = amp_f
        self.pan = float(pan)
        self.send = float(send) if send is not None else None
        self.fx = [fx] if fx is not None and not isinstance(fx, (list, tuple)) else (list(fx) if fx else [])
        self._registered_nodes: List[FXNode] = []
        self._fx_instances: List[fx] = []
        self._bus_retime_span: Optional[List[Any]] = None
        self._apply_bus_amp_env_fn: Optional[Callable[[], None]] = None
        self._bus_amp_block_rec: Optional[Dict[str, Any]] = None

    def __enter__(self) -> "bus":
        curr = get_timeline_context()
        active_send_bus = curr.send_bus or (curr.bus_name if curr.bus_send is not None else None)
        if self.send is not None and active_send_bus is not None and self.name != active_send_bus:
            raise ValueError(
                f"bus({self.name!r}, send=...) inside bus({active_send_bus!r}, send=...): a note can feed only one "
                f"send bus, so {active_send_bus!r} would get nothing. Open the two buses around different threads, "
                f"or chain the effects in one bus: bus('fx', fx=[fx('echo'), fx('reverb')], send=0.3)"
            )
        if (self.send is not None and self.name == curr.bus_name) or (
            self.send is None and self.name == active_send_bus
        ):
            raise ValueError(
                f"bus({self.name!r}) cannot be nested inside itself as both an insert bus and a send bus (use distinct bus names)"
            )

        session = get_session()
        backend = getattr(session, "backend", None)
        clock = get_current_clock()
        enter_beat = clock.logical_beats if clock is not None else 0.0
        cond_clock = getattr(session, "clock", None) or getattr(clock, "_conductor_clock", None) or clock
        follows_cond = (clock is cond_clock) or bool(getattr(clock, "_follows_conductor", True))
        start_time = clock.logical_seconds if clock is not None else 0.0
        if clock is None:
            cond_enter_beat = 0.0
        elif follows_cond:
            cond_enter_beat = float(enter_beat)
        else:
            cond_enter_beat = (
                float(cond_clock.resolve_seconds_to_beat(start_time))
                if hasattr(cond_clock, "resolve_seconds_to_beat")
                else float(cond_clock.seconds_to_beat(start_time))
            )
        self._registered_nodes = []
        self._fx_instances = []
        self._bus_retime_span = None
        self._apply_bus_amp_env_fn = None
        self._bus_amp_block_rec = None

        parent_node: Optional[FXNode] = None
        for st_node in reversed(curr.fx_stack):
            if getattr(st_node, "bus_fx", False) and st_node.bus == self.name:
                continue
            parent_node = st_node
            break
        parent_id = parent_node.fx_id if parent_node is not None else None
        if parent_node is None:
            parent_label = "<master>"
        elif getattr(parent_node, "bus_fx", False) and parent_node.bus:
            parent_label = f"bus({parent_node.bus!r}, fx=fx({parent_node.name!r}))"
        else:
            parent_label = f"fx({parent_node.name!r})"

        bus_parents = getattr(session, "_bus_parents", None)
        if bus_parents is None:
            bus_parents = {}
            session._bus_parents = bus_parents
        bus_fx_nodes = getattr(session, "_bus_fx_nodes", None)
        if bus_fx_nodes is None:
            bus_fx_nodes = {}
            session._bus_fx_nodes = bus_fx_nodes
        lock = getattr(session, "_fx_counter_lock", None)
        with (lock if lock is not None else contextlib.nullcontext()):
            if self.name in bus_parents:
                prev_parent_id, prev_label = bus_parents[self.name]
                if prev_parent_id != parent_id:
                    if prev_label == parent_label:
                        prev_desc = f"{prev_label} ({prev_parent_id})"
                        curr_desc = f"{parent_label} ({parent_id})"
                    else:
                        prev_desc = prev_label
                        curr_desc = parent_label
                    raise ValueError(
                        f"bus({self.name!r}) is opened under both {prev_desc} and {curr_desc}; "
                        f"a bus can have only one parent FX chain (use distinct bus names)"
                    )
            else:
                bus_parents[self.name] = (parent_id, parent_label)
        parent_bus = curr.bus_name if (curr.bus_name and curr.bus_name != self.name) else None
        send_parent_bus = (
            active_send_bus
            if (self.send is None and active_send_bus and active_send_bus != self.name)
            else None
        )
        if backend is not None and hasattr(backend, "register_bus_parent"):
            try:
                backend.register_bus_parent(
                    self.name,
                    parent_id,
                    parent_bus=parent_bus,
                    send_parent_bus=send_parent_bus,
                    amp=self.amp,
                    send=self.send,
                )
            except TypeError:
                backend.register_bus_parent(self.name, parent_id)

        nodes_to_register: List[FXNode] = []
        reused_nodes: List[FXNode] = []
        if self.fx and backend is not None:
            caller_info = _caller_frame_info(depth=2)
            fx_instances: List[fx] = []
            for item in self.fx:
                if isinstance(item, fx):
                    fx_instances.append(item)
                elif isinstance(item, str):
                    fx_instances.append(fx(item))
            self._fx_instances = fx_instances

            is_send_bus = self.send is not None
            cand_specs: List[Tuple[str, Dict[str, Any]]] = []
            for f_inst in fx_instances:
                cp = _resolve_fx_params(f_inst.name, f_inst.raw_params, backend, cond_clock, from_beat=cond_enter_beat)
                cp["bus"] = self.name
                if is_send_bus and f_inst.name in ("reverb", "convolve", "echo", "delay"):
                    cp.setdefault("mix", 1.0)
                cand_specs.append((f_inst.name, cp))

            with (lock if lock is not None else contextlib.nullcontext()):
                existing_nodes = bus_fx_nodes.get(self.name)
            if (
                existing_nodes is not None
                and len(existing_nodes) == len(cand_specs)
                and existing_nodes[-1].parent_id == parent_id
                and [(en.name, _bus_fx_match_key(en.params)) for en in existing_nodes]
                == [(cname, _bus_fx_match_key(cp)) for cname, cp in cand_specs]
            ):
                reused_nodes = list(existing_nodes)
                for f_inst, en in zip(fx_instances, reused_nodes):
                    f_inst._node = en
            else:
                n = len(fx_instances)
                ids = [_next_fx_id(f.name) for f in fx_instances]
                # In chained FX: fx_instances[i].parent_id = fx_instances[i+1].fx_id,
                # and the tail node's parent_id is the enclosing parent_id active at bus.__enter__.
                try:
                    for i, f_inst in enumerate(fx_instances):
                        node = f_inst._build_node(
                            backend,
                            cond_clock,
                            fx_id=ids[i],
                            parent_id=ids[i + 1] if i + 1 < n else parent_id,
                            bus_name=self.name,
                            is_send_bus=is_send_bus,
                            caller_info=caller_info,
                            enter_beat=cond_enter_beat,
                            start_time=start_time,
                            span_clock=clock,
                            span_enter_beat=enter_beat,
                            bus_fx=True,
                        )
                        nodes_to_register.append(node)
                except Exception:
                    for reg_node in nodes_to_register:
                        if hasattr(backend, "_fx_nodes"):
                            backend._fx_nodes.pop(reg_node.fx_id, None)
                        if hasattr(backend, "_fx_processors"):
                            backend._fx_processors.pop(reg_node.fx_id, None)
                        if hasattr(backend, "_bus_fx_nodes_map"):
                            b_list = backend._bus_fx_nodes_map.get(self.name)
                            if b_list and reg_node.fx_id in b_list:
                                b_list.remove(reg_node.fx_id)
                                if not b_list:
                                    backend._bus_fx_nodes_map.pop(self.name, None)
                        if hasattr(backend, "_invalidate_fx_caches"):
                            backend._invalidate_fx_caches()
                        retime_fn = getattr(reg_node, "_retime_fn", None)
                        if retime_fn is not None and hasattr(session, "_retimed_callbacks"):
                            try:
                                session._retimed_callbacks.remove(retime_fn)
                            except ValueError:
                                pass
                    raise
                with (lock if lock is not None else contextlib.nullcontext()):
                    bus_fx_nodes[self.name] = list(nodes_to_register)
        elif not self.fx:
            with (lock if lock is not None else contextlib.nullcontext()):
                existing_nodes = bus_fx_nodes.get(self.name)
                if existing_nodes is not None:
                    reused_nodes = list(existing_nodes)

        if reused_nodes:
            span: List[Any] = [float(enter_beat), None, clock]
            self._bus_retime_span = span
            for en in reused_nodes:
                spans = getattr(en, "_retime_spans", None)
                if spans is None:
                    spans = []
                    en._retime_spans = spans
                spans.append(span)
                if start_time < en.start_time:
                    en.start_time = start_time
                    en._own_start_time = float(start_time)  # type: ignore[attr-defined]
                    retime_fn = getattr(en, "_retime_fn", None)
                    if callable(retime_fn):
                        retime_fn(preserve_end=True)

        bus_start_beat = clock.logical_beats if clock is not None else 0.0
        bus_amp_scale = 1.0
        amp_env_blocks = getattr(session, "_bus_amp_env_blocks", None)
        if amp_env_blocks is None:
            amp_env_blocks = {}
            session._bus_amp_env_blocks = amp_env_blocks
        is_explicit_env = self._amp_env_raw is not None
        block_rec: Dict[str, Any] = {
            "pts": [],
            "explicit": is_explicit_env,
            "exit_beat": None,
        }
        amp_env_blocks.setdefault(self.name, []).append(block_rec)
        self._bus_amp_block_rec = block_rec

        def _apply_bus_amp_env(
            bus_name: str = self.name,
            raw_pts: Optional[List[Tuple[float, float]]] = (
                list(self._amp_env_raw) if self._amp_env_raw is not None else None
            ),
            clk: Any = clock,
            bk: Any = backend,
            b0: float = float(bus_start_beat),
            scale: float = float(bus_amp_scale),
            rec: Dict[str, Any] = block_rec,
            all_blocks: Dict[str, List[Dict[str, Any]]] = amp_env_blocks,
        ) -> None:
            b_sec = clk.beat_to_seconds(b0) if clk is not None else 0.0
            if raw_pts is not None:
                pts: List[Tuple[float, float]] = []
                for b_rel, v in raw_pts:
                    t_rel = (
                        max(0.0, clk.duration_to_seconds(float(b_rel), from_beat=b0))
                        if (clk is not None and float(b_rel) > 0.0)
                        else (0.0 if float(b_rel) == 0.0 else float(b_rel))
                    )
                    pts.append((b_sec + t_rel, float(v) * scale))
                if len(pts) == 1 and float(raw_pts[0][0]) > 0.0 and pts[0][1] == 0.0:
                    cut_t = pts[0][0]
                    pts = [
                        (b_sec, 1.0 * scale),
                        (cut_t, 1.0 * scale),
                        (cut_t, 0.0),
                    ]
                rec["pts"] = pts
            else:
                exit_b = rec.get("exit_beat")
                if exit_b is not None:
                    end_sec = clk.beat_to_seconds(float(exit_b)) if clk is not None else float(exit_b)
                    rec["pts"] = (
                        [(b_sec, 1.0 * scale), (end_sec, 1.0 * scale)]
                        if end_sec > b_sec
                        else [(b_sec, 1.0 * scale)]
                    )
                else:
                    rec["pts"] = []

            bus_recs = all_blocks.get(bus_name, [])
            explicit_blks = [r["pts"] for r in bus_recs if r.get("explicit") and r.get("pts")]
            if not explicit_blks or bk is None:
                return

            active_blks: List[List[Tuple[float, float]]] = list(explicit_blks)
            for r in bus_recs:
                if r.get("explicit"):
                    continue
                r_pts = r.get("pts")
                if not r_pts:
                    continue
                r_start, r_end = r_pts[0][0], r_pts[-1][0]
                if all(
                    r_end <= eb[0][0] + 1e-9 or r_start >= eb[-1][0] - 1e-9
                    for eb in explicit_blks
                ):
                    active_blks.append(r_pts)

            combined_pts: List[Tuple[float, float]] = []
            for blk in sorted(active_blks, key=lambda b: b[0][0]):
                if (
                    combined_pts
                    and blk[0][0] > combined_pts[-1][0]
                    and blk[0][1] != combined_pts[-1][1]
                ):
                    combined_pts.append((blk[0][0], combined_pts[-1][1]))
                combined_pts.extend(blk)
            if hasattr(bk, "_bus_amp_envs"):
                bk._bus_amp_envs.pop(bus_name, None)
            bk.register_bus_amp_env(bus_name, combined_pts)

        self._apply_bus_amp_env_fn = _apply_bus_amp_env
        if self._amp_env_raw is not None:
            new_amp = curr.bus_amp
            _apply_bus_amp_env()
        else:
            new_amp = curr.bus_amp if self.send is not None else (curr.bus_amp * self.amp)
        if clock is not None and hasattr(session, "_retimed_callbacks"):
            session._retimed_callbacks.append(_apply_bus_amp_env)
        new_pan = curr.bus_pan if self.send is not None else (curr.bus_pan + self.pan)
        new_bus_name = curr.bus_name if self.send is not None else self.name
        new_send_bus = self.name if self.send is not None else active_send_bus
        new_send = self.send if self.send is not None else curr.bus_send
        active_bus_nodes = nodes_to_register or reused_nodes
        new_fx_stack = curr.fx_stack
        if self.send is None and active_bus_nodes:
            entry_node = active_bus_nodes[0]
            if not new_fx_stack or new_fx_stack[-1].fx_id != entry_node.fx_id:
                new_fx_stack = new_fx_stack + (entry_node,)
        push_timeline_context(
            replace(
                curr,
                bus_name=new_bus_name,
                bus_amp=new_amp,
                bus_pan=new_pan,
                send_bus=new_send_bus,
                bus_send=new_send,
                fx_stack=new_fx_stack,
            )
        )

        if backend is not None:
            for node in nodes_to_register:
                self._registered_nodes.append(node)
            for node in reused_nodes:
                self._registered_nodes.append(node)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        session = get_session()
        backend = getattr(session, "backend", None)
        clock = get_current_clock()
        exit_beat = clock.logical_beats if clock is not None else 0.0
        end_time = clock.logical_seconds if clock else 0.0
        if self._bus_retime_span is not None:
            self._bus_retime_span[1] = float(exit_beat)
        if self._bus_amp_block_rec is not None:
            self._bus_amp_block_rec["exit_beat"] = float(exit_beat)
        if self._apply_bus_amp_env_fn is not None:
            self._apply_bus_amp_env_fn()
        for f_inst in self._fx_instances:
            f_inst._exit_beat = exit_beat
            if f_inst._active_span is not None:
                f_inst._active_span[1] = float(exit_beat)
        for node in reversed(self._registered_nodes):
            if backend is not None:
                backend.end_fx(node.fx_id, end_time)
        pop_timeline_context()
        return False


__all__ = [
    "_next_fx_id",
    "fx",
    "set_fx",
    "bus",
]
