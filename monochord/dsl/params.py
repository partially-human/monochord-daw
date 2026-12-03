"""Unified event parameter resolution for Monochord DSL.

Provides _resolve_event_params() used by play, play_hz, sample, play_midi, and Voice.play
to ensure consistent evaluation of amp, dynamics, automations, groove, bus routing,
and strict parameter validation.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import difflib
import math
import random
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from monochord.backend.native.fx import _to_hz
from monochord.backend.native.oscillators import (
    BODY_PROFILES,
    SYNTH_PARAMS,
    VOWEL_FORMANTS,
    _parse_additive_partial_decay,
    _parse_additive_partials,
    _parse_additive_ratios,
)
from monochord.core.dynamics import DynamicEnvelope, _warn_if_past
from monochord.core.groove import Groove, _format_pitch_key, derive_humanize_seed
from monochord.core.notes import _strip_colon, midi_to_hz
from monochord.core.samples import (
    validate_sample_bound,
    validate_sample_pitch,
    validate_sample_rate,
)
from monochord.dsl.context import TimelineContext, get_timeline_context

_VIBRATO_PARAMS: Tuple[str, ...] = (
    "vibrato_rate", "vibrato_depth", "vibrato_delay", "vibrato_onset",
)

_FILTER_ENV_PARAMS: Tuple[str, ...] = (
    "cutoff_peak", "cutoff_decay", "res",
)

_ACOUSTIC_PARAMS: Tuple[str, ...] = (
    "noise", "noise_cutoff", "body",
)

_COMMON_SYNTH_PARAMS: Tuple[str, ...] = (
    "amp", "pan", "attack", "decay", "sustain", "release", "sustain_level",
    "cutoff", "cutoff_peak", "cutoff_decay", "res", "detune_cents", "synth",
    "slide", "slide_dur", "target_note", "target_hz", "bus", "send",
    "vibrato_rate", "vibrato_depth", "vibrato_delay", "vibrato_onset",
    "noise", "noise_cutoff", "body",
    "amp_scale", "dynamics",
)

_COMMON_SAMPLE_PARAMS: Tuple[str, ...] = (
    "amp", "pan", "velocity", "rate", "pitch", "detune_cents", "attack", "decay",
    "sustain", "release", "sustain_level", "start", "finish", "beat_stretch",
    "loop", "loop_start", "loop_end", "loop_crossfade", "normalize", "cutoff", "slice", "num_slices", "bus", "send", "dynamics",
)

_PARAM_TO_SYNTHS: Dict[str, Tuple[str, ...]] = {}
for _synth_name, _params in SYNTH_PARAMS.items():
    for _param in _params:
        _existing = _PARAM_TO_SYNTHS.get(_param, ())
        if _synth_name not in _existing:
            _PARAM_TO_SYNTHS[_param] = _existing + (_synth_name,)


def _format_unknown_params_error(
    caller_name: str,
    unknown: Iterable[str],
    accepted_params: Sequence[str],
    *,
    kind: str = "synth",
    param_desc: str = "valid parameters",
    extra_candidates: Sequence[str] = (),
) -> str:
    """Formats an informative TypeError message for unexpected parameters with close-match hints."""
    unknown_sorted = sorted(unknown)
    common_synth: List[str] = []
    if kind == "synth":
        if caller_name.startswith("play_hz"):
            common_synth = [c for c in _COMMON_SYNTH_PARAMS if c != "target_note"]
        elif caller_name.startswith("play"):
            common_synth = [c for c in _COMMON_SYNTH_PARAMS if c != "target_hz"]
        else:
            common_synth = list(_COMMON_SYNTH_PARAMS)

    candidates: List[str] = []
    for c in list(accepted_params) + list(extra_candidates):
        if c not in candidates:
            candidates.append(c)
    if kind == "synth":
        for c in common_synth:
            if c not in candidates:
                candidates.append(c)
        for ps in SYNTH_PARAMS.values():
            for c in ps:
                if c not in candidates:
                    candidates.append(c)
    elif kind == "sample":
        sample_common = list(_COMMON_SAMPLE_PARAMS)
        if caller_name.startswith("sample_instrument"):
            for p in ("release_folder", "release_amp"):
                if p not in sample_common:
                    sample_common.append(p)
        for c in sample_common:
            if c not in candidates:
                candidates.append(c)

    hints: List[str] = []
    for bad in unknown_sorted:
        if kind == "synth" and bad in _PARAM_TO_SYNTHS and bad not in accepted_params:
            owners = ", ".join(f"'{s}'" for s in _PARAM_TO_SYNTHS[bad])
            hints.append(f"'{bad}' is for synth {owners}")
            continue
        pool = [c for c in candidates if c != bad]
        matches = difflib.get_close_matches(bad, pool, n=1, cutoff=0.6)
        if matches:
            match = matches[0]
            if len(unknown_sorted) == 1:
                hints.append(f"did you mean '{match}'?")
            else:
                hints.append(f"for '{bad}', did you mean '{match}'?")

    hint_str = f" ({'; '.join(hints)})" if hints else ""
    if kind == "synth":
        shown_params = list(common_synth)
        for p in list(accepted_params) + list(extra_candidates):
            if p not in shown_params:
                shown_params.append(p)
    elif kind == "sample":
        shown_params = list(accepted_params)
        if not shown_params:
            shown_params = list(extra_candidates) if extra_candidates else list(sample_common)
    else:
        shown_params = list(accepted_params)
    return (
        f"{caller_name} got unexpected parameter(s) {unknown_sorted}{hint_str}; "
        f"{param_desc} are {shown_params}"
    )


def _warn_if_ambiguous_cutoff(
    raw_val: Any,
    *,
    param_name: str = "cutoff",
    fx_name: Optional[str] = None,
    session: Any = None,
) -> None:
    """Emits a session warning when a bare number in 20..135 is given to fx('lpf'|'hpf'|'bpf', cutoff=...)."""
    if isinstance(raw_val, (list, tuple)):
        for item in raw_val:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                _warn_if_ambiguous_cutoff(
                    item[1],
                    param_name=param_name,
                    fx_name=fx_name,
                    session=session,
                )
        return
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
        return
    val = float(raw_val)
    if not (20.0 <= val < 135.0):
        return

    if session is not None and hasattr(session, "warnings"):
        hz_equiv = midi_to_hz(val)
        hz_str = f"{val:g}hz"
        prefix = f"fx({fx_name!r}, {param_name}={val:g})" if fx_name else f"{param_name}={val:g}"
        msg = (
            f"{prefix} is in 20–135 where numeric values < 135 are interpreted as MIDI notes "
            f"(MIDI {val:g} = {hz_equiv:.0f} Hz; for {val:g} Hz pass {hz_str!r})"
        )
        if msg not in session.warnings:
            session.warnings.append(msg)


def _is_breakpoint_envelope(val: Any) -> bool:
    """Returns True if `val` is a non-empty list/tuple of 2-element (beat, value) breakpoint pairs."""
    if not isinstance(val, (list, tuple)) or type(val).__name__ in ("Ring", "ToneRow"):
        return False
    if len(val) == 0:
        return False
    first = val[0]
    if not isinstance(first, (list, tuple)) or len(first) != 2:
        return False
    return not _is_breakpoint_envelope(first)


def _parse_breakpoint_envelope(
    raw: Any,
    *,
    param_name: str,
    clock: Any = None,
    from_beat: float = 0.0,
    transform: Optional[Callable[[float, Any], Any]] = None,
) -> List[Tuple[float, Any]]:
    """Validates a `[(beat, value), ...]` breakpoint list and converts beat offsets to seconds."""
    if not isinstance(raw, (list, tuple)) or type(raw).__name__ in ("Ring", "ToneRow"):
        raise ValueError(
            f"{param_name} breakpoint envelope must be a list or tuple of (beat, value) pairs, got {raw!r}"
        )
    if len(raw) == 0:
        raise ValueError(f"{param_name} breakpoint envelope must not be empty")

    result: List[Tuple[float, Any]] = []
    prev_b: Optional[float] = None
    prev_raw: Any = None
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"{param_name} breakpoint must be a (beat, value) pair, got {item!r}")
        b_raw, val_raw = item[0], item[1]
        if isinstance(b_raw, bool) or not isinstance(b_raw, (int, float)):
            raise ValueError(f"{param_name} breakpoint beat must be a finite number >= 0, got {b_raw!r}")
        b = float(b_raw)
        if not math.isfinite(b) or b < 0.0:
            raise ValueError(f"{param_name} breakpoint beat must be a finite number >= 0, got {b_raw!r}")
        if prev_b is not None and b < prev_b:
            raise ValueError(
                f"{param_name} breakpoint beats must be in non-decreasing order, got {b_raw!r} after {prev_raw!r}"
            )
        prev_b = b
        prev_raw = b_raw
        t_sec = (
            max(0.0, clock.duration_to_seconds(b, from_beat=from_beat))
            if (clock is not None and b > 0.0)
            else (0.0 if b == 0.0 else b)
        )
        val = transform(b, val_raw) if transform is not None else val_raw
        result.append((t_sec, val))
    return result


@dataclass
class ResolvedEventParams:
    """Resolved event parameters ready for backend scheduling.

    Attributes:
        amp: Evaluated amplitude (scaled by amp_scale and dynamics/automations).
        pan: Evaluated stereo panning (-1.0 to 1.0).
        cutoff: Evaluated filter cutoff (Hz, MIDI note, or note name), or None.
        detune_cents: Evaluated detuning in cents (100 cents = 1 semitone).
        bus: Target audio bus name, or None for master.
        extra_params: Evaluated synth- or sample-specific keyword parameters.
        evaluated_extra: Alias to extra_params for compatibility.
        rate: Evaluated playback speed multiplier for samples.
        pitch: Evaluated pitch shift in semitones for samples.
        groove: Active Groove timing/humanization policy.
        rng: Deterministic random number generator for humanization.
    """
    amp: float
    pan: float
    cutoff: Optional[Union[float, str]] = None
    cutoff_peak: Optional[Union[float, str]] = None
    cutoff_decay: float = 0.5
    res: float = 0.0
    detune_cents: float = 0.0
    bus: Optional[str] = None
    insert_bus: Optional[str] = None
    send_bus: Optional[str] = None
    extra_params: Dict[str, Any] = field(default_factory=dict)
    evaluated_extra: Dict[str, Any] = field(default_factory=dict)
    rate: float = 1.0
    pitch: float = 0.0
    start: Optional[Union[float, str]] = None
    finish: Optional[Union[float, str]] = None
    send: Optional[float] = None
    groove: Optional[Groove] = None
    rng: Optional[random.Random] = None
    amp_env: Optional[Tuple[Tuple[float, float], ...]] = None
    pan_env: Optional[Tuple[Tuple[float, float], ...]] = None
    cutoff_env: Optional[Tuple[Tuple[float, float], ...]] = None
    beat_duration_params: Dict[str, float] = field(default_factory=dict)
    env_beats: Dict[str, Tuple[float, ...]] = field(default_factory=dict)
    session: Optional[Any] = None
    thread_name: Optional[str] = None
    humanize_seed: int = 0
    onset_beat: float = 0.0
    bus_amp_scale: float = 1.0
    unscaled_amp: Optional[float] = None
    unscaled_amp_env: Optional[Tuple[Tuple[float, float], ...]] = None
    _humanize_amp_ratio: float = 1.0
    _humanize_cents: float = 0.0

    def next_onset_seed(
        self,
        pitch: Any = None,
        onset_beat: Optional[float] = None,
    ) -> int:
        """Deterministically derives a 64-bit seed for a synth note onset from (session_seed, thread_name, round(onset_beat, 6), pitch, onset_index)."""
        b = self.onset_beat if onset_beat is None else float(onset_beat)
        beat_rounded = round(float(b), 6) + 0.0
        t_name = str(self.thread_name) if self.thread_name else "main"
        p_key = _format_pitch_key(pitch)
        s_seed = int(self.humanize_seed)
        counts = (
            getattr(self.session, "_humanize_onset_counts", None)
            if self.session is not None
            else None
        )
        if counts is not None:
            key = ("note_seed", s_seed, t_name, beat_rounded, p_key)
            idx = counts.get(key, 0)
            counts[key] = idx + 1
        else:
            idx = 0
        return derive_humanize_seed(s_seed, t_name, beat_rounded, pitch, idx)

    def humanize_rng(
        self,
        pitch: Any = None,
        onset_beat: Optional[float] = None,
        groove: Optional[Groove] = None,
        seed: Optional[int] = None,
    ) -> Optional[random.Random]:
        """Returns a deterministic per-onset RNG seeded from (session_seed, thread_name, round(onset_beat, 6), pitch, onset_index)."""
        g = groove if groove is not None else self.groove
        if g is None or (g.jitter <= 0.0 and g.humanize_amp <= 0.0 and g.humanize_cents <= 0.0):
            return None
        b = self.onset_beat if onset_beat is None else float(onset_beat)
        beat_rounded = round(float(b), 6) + 0.0
        t_name = str(self.thread_name) if self.thread_name else "main"
        p_key = _format_pitch_key(pitch)
        s_seed = int(self.humanize_seed) if seed is None else int(seed)
        counts = (
            getattr(self.session, "_humanize_onset_counts", None)
            if self.session is not None
            else None
        )
        if counts is not None:
            key = (s_seed, t_name, beat_rounded, p_key)
            idx = counts.get(key, 0)
            counts[key] = idx + 1
        else:
            idx = 0
        return random.Random(derive_humanize_seed(s_seed, t_name, beat_rounded, pitch, idx))

    def scale_amp_env(self, note_amp: float) -> Optional[Tuple[Tuple[float, float], ...]]:
        """Scales `amp_env` proportionally when `note_amp` has been humanized or velocity-scaled."""
        if self.amp_env is None:
            return None
        if self.amp > 0.0 and note_amp != self.amp:
            ratio = note_amp / self.amp
            return tuple((t, max(0.0, v * ratio)) for t, v in self.amp_env)
        if self.amp == 0.0 and self._humanize_amp_ratio != 1.0:
            ratio = self._humanize_amp_ratio
            return tuple((t, max(0.0, v * ratio)) for t, v in self.amp_env)
        return self.amp_env

    def unscaled_humanized_amp_and_env(
        self,
    ) -> Tuple[float, Optional[Tuple[Tuple[float, float], ...]]]:
        """Returns `(amp, amp_env)` after humanization without `ctx.bus_amp` scaling."""
        base_u = self.amp if self.unscaled_amp is None else self.unscaled_amp
        u_amp = max(0.0, float(base_u) * self._humanize_amp_ratio)
        u_env = (
            tuple((t, max(0.0, v * self._humanize_amp_ratio)) for t, v in self.unscaled_amp_env)
            if self.unscaled_amp_env is not None
            else None
        )
        return u_amp, u_env

    def apply_humanization(
        self,
        rng: Optional[random.Random] = None,
        groove: Optional[Groove] = None,
        base_amp: Optional[float] = None,
        base_cents: float = 0.0,
    ) -> Tuple[float, float]:
        """Applies groove humanize_amp and humanize_cents deterministically using RNG.

        Args:
            rng: Optional RNG override.
            groove: Optional Groove override.
            base_amp: Optional amplitude to start from (defaults to self.amp).
            base_cents: Optional cent offset to start from (added to self.detune_cents).

        Returns:
            Tuple of (note_cent, note_amp) where note_cent is in semitones (cents / 100.0).
        """
        r = rng if rng is not None else self.rng
        g = groove if groove is not None else self.groove
        actual_amp = self.amp if base_amp is None else base_amp
        total_cents = base_cents + self.detune_cents
        self._humanize_amp_ratio = 1.0
        self._humanize_cents = 0.0

        if g is not None and g.is_active and r is not None:
            if g.humanize_cents > 0:
                drawn_cents = r.uniform(-g.humanize_cents, g.humanize_cents)
                self._humanize_cents = drawn_cents
                total_cents += drawn_cents
            if g.humanize_amp > 0:
                factor = max(0.0, 1.0 + r.uniform(-g.humanize_amp, g.humanize_amp))
                self._humanize_amp_ratio = factor
                actual_amp = max(0.0, actual_amp * factor)

        return total_cents / 100.0, actual_amp


def compute_onset_time(clock: Any, onset_beat: float, jitter_beats: float = 0.0) -> float:
    """Computes physical onset time in seconds for `onset_beat` plus `jitter_beats` without advancing `clock`."""
    if clock is None:
        return 0.0
    b0 = float(onset_beat)
    base_t = (
        clock.beat_to_seconds(b0)
        if hasattr(clock, "beat_to_seconds")
        else float(getattr(clock, "logical_seconds", 0.0))
    )
    if jitter_beats != 0.0 and hasattr(clock, "duration_to_seconds"):
        dt_s = clock.duration_to_seconds(abs(jitter_beats), from_beat=b0)
        return max(0.0, base_t + (dt_s if jitter_beats >= 0.0 else -dt_s))
    return base_t


def _dyn_varies_over_span(
    active_dyn: DynamicEnvelope,
    cur_beat: float,
    span_beats: Optional[float],
) -> bool:
    """Returns True if `active_dyn` has non-constant amplitude across `[cur_beat, cur_beat + span_beats]`."""
    pts = getattr(active_dyn, "points", ())
    if len(pts) <= 1:
        return False
    b0 = float(cur_beat)
    max_b = float(pts[-1][0])
    if b0 >= max_b - 1e-9:
        return False
    b1 = max_b if span_beats is None else (b0 + max(0.0, float(span_beats)))
    if b1 - b0 <= 1e-6:
        return False
    min_b = float(pts[0][0])
    if b1 <= min_b + 1e-9:
        return False
    v0 = active_dyn.amp_at(b0)
    if abs(active_dyn.amp_at(b1) - v0) > 1e-9:
        return True
    for pb, pa in pts:
        if b0 < pb < b1 and abs(float(pa) - v0) > 1e-9:
            return True
    return False


def _subdivide_amp_segment(
    b0: float,
    v0: float,
    b1: float,
    v1: float,
    eval_fn: Callable[[float], float],
    peak_v: float,
    depth: int = 0,
) -> List[Tuple[float, float]]:
    """Subdivides `[b0, b1]` so linear interpolation stays within 0.1 dB of `eval_fn(b)`."""
    if depth >= 7 or (b1 - b0) <= 1e-4:
        return [(b1, v1)]
    floor_v = max(1e-6, peak_v * 1e-3)
    abs_tol = max(1e-6, peak_v * 2e-4)
    needs_split = False
    for u in (0.25, 0.5, 0.75):
        bm = b0 + u * (b1 - b0)
        v_lin = v0 + u * (v1 - v0)
        v_true = eval_fn(bm)
        if max(v_lin, v_true) < floor_v and abs(v_lin - v_true) <= abs_tol:
            continue
        if min(v_lin, v_true) <= 1e-9:
            if abs(v_lin - v_true) > abs_tol:
                needs_split = True
                break
        else:
            db_err = abs(20.0 * math.log10(v_lin / v_true))
            if db_err > 0.08:
                needs_split = True
                break
    if not needs_split:
        return [(b1, v1)]
    bm = 0.5 * (b0 + b1)
    vm = eval_fn(bm)
    left = _subdivide_amp_segment(b0, v0, bm, vm, eval_fn, peak_v, depth + 1)
    right = _subdivide_amp_segment(bm, vm, b1, v1, eval_fn, peak_v, depth + 1)
    return left + right


def _build_merged_amp_breakpoints(
    caller_pts: Sequence[Tuple[float, float]],
    active_dyn: DynamicEnvelope,
    cur_beat: float,
    span_beats: Optional[float],
    amp_scale: float,
) -> List[Tuple[float, float]]:
    """Builds relative `(beat_offset, amp_val)` breakpoints merging caller `amp` and `active_dyn`."""
    max_dyn_rel = max(0.0, float(active_dyn.points[-1][0]) - float(cur_beat))
    dyn_end_b = (
        max_dyn_rel
        if span_beats is None
        else min(max(0.0, float(span_beats)), max_dyn_rel)
    )
    pts_list = list(caller_pts)
    if pts_list[0][0] > 0.0 and _dyn_varies_over_span(active_dyn, cur_beat, pts_list[0][0]):
        pts_list.insert(0, (0.0, pts_list[0][1]))
    if dyn_end_b > pts_list[-1][0] + 1e-9:
        pts_list.append((dyn_end_b, pts_list[-1][1]))

    dyn_rel_knots = [
        float(pb) - float(cur_beat)
        for pb, _ in active_dyn.points
        if 1e-9 < (float(pb) - float(cur_beat)) < (pts_list[-1][0] - 1e-9)
    ]
    curve_name = getattr(active_dyn, "curve", "cosine")
    is_step = curve_name == "step"
    is_linear_dyn = curve_name == "linear"
    scale_f = float(amp_scale)

    max_caller = max((v for _, v in pts_list), default=0.0)
    max_dyn = max((pa for _, pa in active_dyn.points), default=1.0)
    peak_v = max(1e-6, max_caller * max_dyn * scale_f)

    b0_init, c0_init = pts_list[0]
    out: List[Tuple[float, float]] = [
        (b0_init, max(0.0, c0_init * active_dyn.amp_at(cur_beat + b0_init) * scale_f))
    ]

    for seg_idx in range(len(pts_list) - 1):
        sa, ca = pts_list[seg_idx]
        sb, cb = pts_list[seg_idx + 1]
        if sb <= sa + 1e-12:
            out.append((sb, max(0.0, cb * active_dyn.amp_at(cur_beat + sb) * scale_f)))
            continue

        # Split caller segment [sa, sb] at any interior active_dyn breakpoints
        sub_knots = [sa]
        for dk in dyn_rel_knots:
            if sa + 1e-9 < dk < sb - 1e-9:
                if dk - sub_knots[-1] > 1e-9:
                    sub_knots.append(dk)
        if sb - sub_knots[-1] > 1e-9:
            sub_knots.append(sb)
        else:
            sub_knots[-1] = sb

        seg_span = sb - sa
        c_diff = cb - ca

        def _eval_seg(b_off: float, _sa: float = sa, _span: float = seg_span, _ca: float = ca, _cd: float = c_diff) -> float:
            c_val = _ca + ((b_off - _sa) / _span) * _cd
            return max(0.0, c_val * active_dyn.amp_at(cur_beat + b_off) * scale_f)

        for k_idx in range(len(sub_knots) - 1):
            ka = sub_knots[k_idx]
            kb = sub_knots[k_idx + 1]
            va = out[-1][1]
            vb = _eval_seg(kb)
            if is_step:
                if kb - ka > 2e-4:
                    b_pre = kb - 1e-4
                    out.append((b_pre, _eval_seg(b_pre)))
                out.append((kb, vb))
            elif is_linear_dyn and abs(c_diff) <= 1e-12:
                out.append((kb, vb))
            else:
                out.extend(_subdivide_amp_segment(ka, va, kb, vb, _eval_seg, peak_v, 0))

    return out


def _resolve_event_params(
    *,
    kind: str = "synth",
    target_name: Optional[str] = None,
    backend: Optional[Any] = None,
    clock: Optional[Any] = None,
    ctx: Optional[TimelineContext] = None,
    session: Optional[Any] = None,
    amp: Optional[Union[float, Callable[[float], float]]] = None,
    pan: Optional[Union[float, Callable[[float], float]]] = None,
    cutoff: Optional[Union[float, str, Callable[[float], Any]]] = None,
    cutoff_peak: Optional[Union[float, str, Callable[[float], Any]]] = None,
    cutoff_decay: Optional[Union[float, Callable[[float], float]]] = None,
    res: Optional[Union[float, Callable[[float], float]]] = None,
    detune_cents: Optional[Union[float, Callable[[float], float]]] = None,
    rate: Optional[Union[float, Callable[[float], float]]] = None,
    pitch: Optional[Union[float, Callable[[float], float]]] = None,
    start: Optional[Union[float, str, Callable[[float], Union[float, str]]]] = None,
    finish: Optional[Union[float, str, Callable[[float], Union[float, str]]]] = None,
    bus: Optional[str] = None,
    send: Optional[Union[float, Callable[[float], float]]] = None,
    extra_params: Optional[Dict[str, Any]] = None,
    accepted_params: Optional[Iterable[str]] = None,
    caller_name: Optional[str] = None,
    param_desc: Optional[str] = None,
    custom_error_msg: Optional[str] = None,
    amp_scale: float = 1.0,
    default_amp: Optional[float] = None,
    default_pan: Optional[float] = None,
    beat: Optional[float] = None,
    dynamics: Optional[Union[DynamicEnvelope, bool]] = None,
    span_beats: Optional[float] = None,
    vibrato_rate: Optional[Union[float, Callable[[float], float]]] = None,
    vibrato_depth: Optional[Union[float, Callable[[float], float]]] = None,
    vibrato_delay: Optional[Union[float, Callable[[float], float]]] = None,
    vibrato_onset: Optional[Union[float, Callable[[float], float]]] = None,
    **kwargs: Any,
) -> ResolvedEventParams:
    """Unifies parameter resolution across play, play_hz, sample, play_midi, and Voice.play.

    Evaluates:
    - Amp hierarchy: accent (explicit amp or automation) * dynamics (if active) -> default_amp, scaled by amp_scale.
    - Pan hierarchy: explicit pan -> automation -> default_pan.
    - Cutoff hierarchy: explicit cutoff -> automation -> None.
    - Detune cents hierarchy: explicit detune -> automation -> 0.0.
    - Sample rate/pitch: explicit -> automation -> default (1.0 / 0.0).
    - Bus routing: explicit bus -> ctx.bus_name.
    - Strict validation: rejects unexpected extra_params against accepted_params or backend capability.
    - Callable evaluation: evaluates automations / callables at current logical beat.
    """
    if ctx is None:
        ctx = get_timeline_context()
    if session is None and hasattr(ctx, "session"):
        session = ctx.session
    if session is None:
        from monochord.dsl.threads import get_session
        session = get_session()
    if clock is None:
        clock = ctx.clock if ctx.clock is not None else getattr(session, "clock", None)
    if backend is None and session is not None:
        backend = getattr(session, "backend", None)

    cur_beat = beat if beat is not None else (clock.logical_beats if clock is not None else 0.0)
    automations = ctx.automations or {}

    raw_extra = dict(extra_params) if extra_params else {}

    # Query accepted params from backend if not provided explicitly
    if accepted_params is None and backend is not None:
        if kind == "synth" and target_name:
            if hasattr(backend, "synth_params"):
                accepted_params = backend.synth_params(target_name)
                if caller_name is None:
                    caller_name = f"play() with synth '{target_name}'"
                if param_desc is None:
                    param_desc = "valid parameters"
        elif kind == "sample":
            if hasattr(backend, "sample_params"):
                accepted_params = backend.sample_params()
                if caller_name is None:
                    caller_name = "sample()"
                if param_desc is None:
                    param_desc = "valid parameters"

    # Strict validation of extra parameters
    if accepted_params is not None:
        accepted_list = list(accepted_params)
        accepted_set = set(accepted_list)
        if kind == "synth":
            accepted_set |= set(_FILTER_ENV_PARAMS) | set(_VIBRATO_PARAMS) | set(_ACOUSTIC_PARAMS)
        unknown = set(raw_extra) - accepted_set
        if unknown:
            if custom_error_msg:
                raise TypeError(custom_error_msg)
            c_name = caller_name or "play()"
            p_desc = param_desc or "valid parameters"
            raise TypeError(
                _format_unknown_params_error(
                    c_name,
                    unknown,
                    accepted_list,
                    kind=kind,
                    param_desc=p_desc,
                )
            )

    c_peak = cutoff_peak if cutoff_peak is not None else raw_extra.pop("cutoff_peak", None)
    c_decay = cutoff_decay if cutoff_decay is not None else raw_extra.pop("cutoff_decay", None)
    c_res = res if res is not None else raw_extra.pop("res", None)
    raw_start_param = start if start is not None else raw_extra.pop("start", None)
    raw_finish_param = finish if finish is not None else raw_extra.pop("finish", None)
    raw_noise_cutoff_src = raw_extra.get("noise_cutoff")

    # 1. Evaluate callables in raw_extra
    evaluated_extra: Dict[str, Any] = {}
    for k, v in raw_extra.items():
        if callable(v):
            res_val = v(cur_beat)
            evaluated_extra[k] = (
                float(res_val)
                if isinstance(res_val, (int, float)) and not isinstance(res_val, bool)
                else res_val
            )
        else:
            evaluated_extra[k] = v

    # 2. Continuous vibrato and FM envelope parameters
    beat_duration_params: Dict[str, float] = {}
    env_beats: Dict[str, Tuple[float, ...]] = {}
    if "mod_index_peak" in evaluated_extra and evaluated_extra["mod_index_peak"] is not None:
        mip = float(evaluated_extra["mod_index_peak"])
        if not math.isfinite(mip) or mip < 0.0:
            raise ValueError(f"mod_index_peak must be >= 0.0, got {evaluated_extra['mod_index_peak']!r}")
        evaluated_extra["mod_index_peak"] = mip
        if "mod_decay" not in evaluated_extra or evaluated_extra["mod_decay"] is None:
            evaluated_extra["mod_decay"] = 0.5
    if "mod_decay" in evaluated_extra and evaluated_extra["mod_decay"] is not None:
        md_b = float(evaluated_extra["mod_decay"])
        if not math.isfinite(md_b) or md_b < 0.0:
            raise ValueError(f"mod_decay must be >= 0.0, got {evaluated_extra['mod_decay']!r}")
        beat_duration_params["mod_decay"] = md_b
        evaluated_extra["mod_decay"] = (
            clock.duration_to_seconds(md_b, from_beat=cur_beat)
            if clock is not None
            else md_b
        )

    if "vowel" in evaluated_extra and evaluated_extra["vowel"] is not None:
        v_raw_param = evaluated_extra["vowel"]
        if isinstance(v_raw_param, (list, tuple)):
            if evaluated_extra.get("target_vowel") is not None:
                raise ValueError(
                    "vowel breakpoint envelope conflicts with target_vowel; specify either vowel=[(beat, vowel), ...] or a single vowel with target_vowel"
                )
            def _xform_vowel(_b: float, v_item: Any) -> str:
                if not isinstance(v_item, str):
                    raise ValueError(f"Unknown vowel {v_item!r}. Valid vowels: {sorted(VOWEL_FORMANTS)}")
                vw_item = _strip_colon(v_item).lower()
                if vw_item not in VOWEL_FORMANTS:
                    raise ValueError(f"Unknown vowel {v_item!r}. Valid vowels: {sorted(VOWEL_FORMANTS)}")
                return vw_item

            vowel_env = _parse_breakpoint_envelope(
                v_raw_param, param_name="vowel", clock=clock, from_beat=cur_beat, transform=_xform_vowel
            )
            evaluated_extra["vowel"] = vowel_env[0][1]
            evaluated_extra["vowel_env"] = tuple(vowel_env)
            env_beats["vowel_env"] = tuple(float(item[0]) for item in v_raw_param)
        else:
            if not isinstance(v_raw_param, str):
                raise ValueError(f"Unknown vowel {v_raw_param!r}. Valid vowels: {sorted(VOWEL_FORMANTS)}")
            vw = _strip_colon(v_raw_param).lower()
            if vw not in VOWEL_FORMANTS:
                raise ValueError(f"Unknown vowel {v_raw_param!r}. Valid vowels: {sorted(VOWEL_FORMANTS)}")
            evaluated_extra["vowel"] = vw

    if "target_vowel" in evaluated_extra and evaluated_extra["target_vowel"] is not None:
        if evaluated_extra.get("vowel_env") is not None:
            raise ValueError(
                "vowel breakpoint envelope conflicts with target_vowel; specify either vowel=[(beat, vowel), ...] or a single vowel with target_vowel"
            )
        tv_raw = evaluated_extra["target_vowel"]
        if not isinstance(tv_raw, str):
            raise ValueError(
                f"Unknown target_vowel {tv_raw!r}. Valid vowels: {sorted(VOWEL_FORMANTS)}"
            )
        tv = _strip_colon(tv_raw).lower()
        if tv not in VOWEL_FORMANTS:
            raise ValueError(
                f"Unknown target_vowel {tv_raw!r}. Valid vowels: {sorted(VOWEL_FORMANTS)}"
            )
        evaluated_extra["target_vowel"] = tv

    if "vowel_dur" in evaluated_extra and evaluated_extra["vowel_dur"] is not None:
        vd_raw = evaluated_extra["vowel_dur"]
        if isinstance(vd_raw, bool) or not isinstance(vd_raw, (int, float)):
            raise ValueError(f"vowel_dur must be > 0.0, got {vd_raw!r}")
        vd_b = float(vd_raw)
        if not math.isfinite(vd_b) or vd_b <= 0.0:
            raise ValueError(f"vowel_dur must be > 0.0, got {vd_raw!r}")
        beat_duration_params["vowel_dur"] = vd_b
        evaluated_extra["vowel_dur"] = (
            clock.duration_to_seconds(vd_b, from_beat=cur_beat)
            if clock is not None
            else vd_b
        )

    if "pluck_decay" in evaluated_extra and evaluated_extra["pluck_decay"] is not None:
        pd = float(evaluated_extra["pluck_decay"])
        if not math.isfinite(pd) or pd <= 0.0:
            raise ValueError(f"pluck_decay must be > 0.0 seconds, got {evaluated_extra['pluck_decay']!r}")
        evaluated_extra["pluck_decay"] = pd

    if "damp" in evaluated_extra and evaluated_extra["damp"] is not None:
        dm = float(evaluated_extra["damp"])
        if not math.isfinite(dm):
            raise ValueError(f"damp must be finite, got {evaluated_extra['damp']!r}")
        evaluated_extra["damp"] = dm

    if "partials" in evaluated_extra and evaluated_extra["partials"] is not None:
        evaluated_extra["partials"] = _parse_additive_partials(evaluated_extra["partials"])

    if "ratios" in evaluated_extra and evaluated_extra["ratios"] is not None:
        evaluated_extra["ratios"] = _parse_additive_ratios(evaluated_extra["ratios"])

    if "inharmonicity" in evaluated_extra and evaluated_extra["inharmonicity"] is not None:
        inh_val = evaluated_extra["inharmonicity"]
        if isinstance(inh_val, bool) or not isinstance(inh_val, (int, float)):
            raise ValueError(f"inharmonicity must be a finite number >= 0.0, got {inh_val!r}")
        inh = float(inh_val)
        if not math.isfinite(inh) or inh < 0.0:
            raise ValueError(f"inharmonicity must be >= 0.0, got {inh_val!r}")
        evaluated_extra["inharmonicity"] = inh

    if "partial_decay" in evaluated_extra and evaluated_extra["partial_decay"] is not None:
        evaluated_extra["partial_decay"] = _parse_additive_partial_decay(evaluated_extra["partial_decay"])

    if "partials" in evaluated_extra and evaluated_extra["partials"] is not None:
        p_len = len(evaluated_extra["partials"])
        if "ratios" in evaluated_extra and evaluated_extra["ratios"] is not None:
            r_len = len(evaluated_extra["ratios"])
            if r_len != p_len:
                raise ValueError(f"ratios length ({r_len}) must match partials length ({p_len})")
        if (
            "partial_decay" in evaluated_extra
            and isinstance(evaluated_extra["partial_decay"], tuple)
            and len(evaluated_extra["partial_decay"]) != p_len
        ):
            pd_len = len(evaluated_extra["partial_decay"])
            raise ValueError(f"partial_decay length ({pd_len}) must match partials length ({p_len})")
    elif (
        "ratios" in evaluated_extra
        and evaluated_extra["ratios"] is not None
        and "partial_decay" in evaluated_extra
        and isinstance(evaluated_extra["partial_decay"], tuple)
    ):
        r_len = len(evaluated_extra["ratios"])
        pd_len = len(evaluated_extra["partial_decay"])
        if pd_len != r_len:
            raise ValueError(f"partial_decay length ({pd_len}) must match ratios length ({r_len})")

    if "brightness" in evaluated_extra and evaluated_extra["brightness"] is not None:
        br_val = evaluated_extra["brightness"]
        if isinstance(br_val, bool) or not isinstance(br_val, (int, float)):
            raise ValueError(f"brightness must be a finite number in [0.0, 1.0], got {br_val!r}")
        br = float(br_val)
        if not math.isfinite(br) or br < 0.0 or br > 1.0:
            raise ValueError(f"brightness must be between 0.0 and 1.0, got {br_val!r}")
        evaluated_extra["brightness"] = br

    if "noise" in evaluated_extra and evaluated_extra["noise"] is not None:
        n_val = evaluated_extra["noise"]
        if isinstance(n_val, bool) or not isinstance(n_val, (int, float)):
            raise ValueError(f"noise must be a finite number in [0.0, 1.0], got {n_val!r}")
        nv = float(n_val)
        if not math.isfinite(nv) or nv < 0.0 or nv > 1.0:
            raise ValueError(f"noise must be between 0.0 and 1.0, got {n_val!r}")
        evaluated_extra["noise"] = nv

    if "noise_cutoff" in evaluated_extra and evaluated_extra["noise_cutoff"] is not None:
        nc_raw = evaluated_extra["noise_cutoff"]
        try:
            actual_nc: Union[float, str] = float(nc_raw) if not isinstance(nc_raw, bool) else nc_raw  # type: ignore[assignment]
        except (ValueError, TypeError):
            actual_nc = str(nc_raw)
        _to_hz(actual_nc)
        evaluated_extra["noise_cutoff"] = actual_nc

    if "body" in evaluated_extra and evaluated_extra["body"] is not None:
        b_raw = evaluated_extra["body"]
        if not isinstance(b_raw, str):
            raise ValueError(f"body must be a profile name string, got {b_raw!r}")
        bp = _strip_colon(b_raw).lower()
        if bp not in BODY_PROFILES:
            raise ValueError(
                f"Unknown body profile {b_raw!r}. Valid profiles: {sorted(BODY_PROFILES)}"
            )
        evaluated_extra["body"] = bp

    vib_rate = vibrato_rate if vibrato_rate is not None else evaluated_extra.pop("vibrato_rate", None)
    vib_depth = vibrato_depth if vibrato_depth is not None else evaluated_extra.pop("vibrato_depth", None)
    vib_delay = vibrato_delay if vibrato_delay is not None else evaluated_extra.pop("vibrato_delay", None)
    vib_onset = vibrato_onset if vibrato_onset is not None else evaluated_extra.pop("vibrato_onset", None)

    if vib_rate is not None:
        evaluated_extra["vibrato_rate"] = float(vib_rate(cur_beat) if callable(vib_rate) else vib_rate)
    if vib_depth is not None:
        evaluated_extra["vibrato_depth"] = float(vib_depth(cur_beat) if callable(vib_depth) else vib_depth)
    if vib_delay is not None:
        vd_b = float(vib_delay(cur_beat) if callable(vib_delay) else vib_delay)
        beat_duration_params["vibrato_delay"] = vd_b
        evaluated_extra["vibrato_delay"] = (
            clock.duration_to_seconds(vd_b, from_beat=cur_beat)
            if clock is not None
            else vd_b
        )
    if vib_onset is not None:
        vo_b = float(vib_onset(cur_beat) if callable(vib_onset) else vib_onset)
        beat_duration_params["vibrato_onset"] = vo_b
        evaluated_extra["vibrato_onset"] = (
            clock.duration_to_seconds(vo_b, from_beat=cur_beat)
            if clock is not None
            else vo_b
        )

    # 3. Amplitude resolution
    if dynamics is False:
        active_dyn = None
    elif dynamics is not None:
        active_dyn = dynamics
    else:
        active_dyn = ctx.dynamics if ctx is not None else None

    if active_dyn is not None:
        if getattr(active_dyn, "_first_eval_beat", None) is None:
            active_dyn._first_eval_beat = float(cur_beat)
            _warn_if_past(active_dyn, float(cur_beat), session)

    raw_amp_source = amp if amp is not None else automations.get("amp")
    actual_amp_env: Optional[Tuple[Tuple[float, float], ...]] = None
    if isinstance(raw_amp_source, (list, tuple)):
        def _xform_amp(b_off: float, a_item: Any) -> float:
            if isinstance(a_item, bool) or not isinstance(a_item, (int, float)):
                raise ValueError(f"amp breakpoint value must be a finite number >= 0, got {a_item!r}")
            af = float(a_item)
            if not math.isfinite(af) or af < 0.0:
                raise ValueError(f"amp breakpoint value must be a finite number >= 0, got {a_item!r}")
            if active_dyn is not None:
                af *= active_dyn.amp_at(cur_beat + b_off)
            return af * float(amp_scale)

        parsed_amp_env = _parse_breakpoint_envelope(
            raw_amp_source, param_name="amp", clock=clock, from_beat=cur_beat, transform=_xform_amp
        )
        if active_dyn is not None:
            caller_pts = [(float(item[0]), float(item[1])) for item in raw_amp_source]
            eff_check_span = (
                max(caller_pts[-1][0], max(0.0, float(span_beats)))
                if span_beats is not None
                else (caller_pts[-1][0] if caller_pts[-1][0] > 0.0 else None)
            )
            if _dyn_varies_over_span(active_dyn, cur_beat, eff_check_span):
                merged_beat_pts = _build_merged_amp_breakpoints(
                    caller_pts, active_dyn, cur_beat, eff_check_span, amp_scale
                )
                parsed_amp_env = _parse_breakpoint_envelope(
                    merged_beat_pts, param_name="amp", clock=clock, from_beat=cur_beat
                )
                env_beats["amp_env"] = tuple(b_off for b_off, _ in merged_beat_pts)
            else:
                env_beats["amp_env"] = tuple(float(item[0]) for item in raw_amp_source)
        else:
            env_beats["amp_env"] = tuple(float(item[0]) for item in raw_amp_source)
        actual_amp_env = tuple(parsed_amp_env)
        actual_amp = max((v for _, v in actual_amp_env), default=0.0)
    else:
        if active_dyn is not None:
            dyn_amp = active_dyn.amp_at(cur_beat)
            if amp is not None:
                accent = float(amp(cur_beat) if callable(amp) else amp)
            elif "amp" in automations:
                a_val = automations["amp"]
                accent = float(a_val(cur_beat) if callable(a_val) else a_val)
            else:
                accent = 1.0
            base_amp = accent * dyn_amp
            if _dyn_varies_over_span(active_dyn, cur_beat, span_beats):
                merged_beat_pts = _build_merged_amp_breakpoints(
                    [(0.0, accent)], active_dyn, cur_beat, span_beats, amp_scale
                )
                actual_amp_env = tuple(
                    _parse_breakpoint_envelope(
                        merged_beat_pts, param_name="amp", clock=clock, from_beat=cur_beat
                    )
                )
                env_beats["amp_env"] = tuple(b_off for b_off, _ in merged_beat_pts)
        else:
            if amp is not None:
                base_amp = float(amp(cur_beat) if callable(amp) else amp)
            elif "amp" in automations:
                a_val = automations["amp"]
                base_amp = float(a_val(cur_beat) if callable(a_val) else a_val)
            elif default_amp is not None:
                base_amp = float(default_amp)
            elif session is not None and hasattr(session, "default_amp"):
                base_amp = float(session.default_amp)
            else:
                base_amp = 0.8
        actual_amp = base_amp * float(amp_scale)

    # 4. Pan resolution
    raw_pan_source = pan if pan is not None else automations.get("pan")
    actual_pan_env: Optional[Tuple[Tuple[float, float], ...]] = None
    if isinstance(raw_pan_source, (list, tuple)):
        def _xform_pan(_b_off: float, p_item: Any) -> float:
            if isinstance(p_item, bool) or not isinstance(p_item, (int, float)):
                raise ValueError(f"pan must be between -1.0 and 1.0, got {p_item!r}")
            pf = float(p_item)
            if not math.isfinite(pf) or pf < -1.0 or pf > 1.0:
                raise ValueError(f"pan must be between -1.0 and 1.0, got {p_item!r}")
            return pf

        parsed_pan_env = _parse_breakpoint_envelope(
            raw_pan_source, param_name="pan", clock=clock, from_beat=cur_beat, transform=_xform_pan
        )
        actual_pan_env = tuple(parsed_pan_env)
        env_beats["pan_env"] = tuple(float(item[0]) for item in raw_pan_source)
        actual_pan = actual_pan_env[0][1]
    elif pan is not None:
        actual_pan = float(pan(cur_beat) if callable(pan) else pan)
    elif "pan" in automations:
        p_val = automations["pan"]
        actual_pan = float(p_val(cur_beat) if callable(p_val) else p_val)
    elif default_pan is not None:
        actual_pan = float(default_pan)
    elif session is not None and hasattr(session, "default_pan"):
        actual_pan = float(session.default_pan)
    else:
        actual_pan = 0.0

    # 5. Cutoff, filter envelope, and resonance resolution
    raw_cutoff_source = cutoff if cutoff is not None else automations.get("cutoff")
    actual_cutoff_env: Optional[Tuple[Tuple[float, float], ...]] = None
    if isinstance(raw_cutoff_source, (list, tuple)):
        def _xform_cutoff(_b_off: float, c_item: Any) -> float:
            if isinstance(c_item, bool) or not isinstance(c_item, (int, float, str)):
                raise ValueError(
                    f"cutoff breakpoint value must be a frequency, MIDI note, or note name, got {c_item!r}"
                )
            try:
                c_coerced: Union[float, str] = float(c_item)
            except (ValueError, TypeError):
                c_coerced = str(c_item)
            return _to_hz(c_coerced)

        parsed_cutoff_env = _parse_breakpoint_envelope(
            raw_cutoff_source, param_name="cutoff", clock=clock, from_beat=cur_beat, transform=_xform_cutoff
        )
        actual_cutoff_env = tuple(parsed_cutoff_env)
        env_beats["cutoff_env"] = tuple(float(item[0]) for item in raw_cutoff_source)
        actual_cutoff: Optional[Union[float, str]] = actual_cutoff_env[0][1]
    elif cutoff is not None:
        c_raw = cutoff(cur_beat) if callable(cutoff) else cutoff
        try:
            actual_cutoff = float(c_raw)
        except (ValueError, TypeError):
            actual_cutoff = str(c_raw)
        _to_hz(actual_cutoff)
    elif "cutoff" in automations:
        c_val = automations["cutoff"]
        c_raw = c_val(cur_beat) if callable(c_val) else c_val
        try:
            actual_cutoff = float(c_raw)
        except (ValueError, TypeError):
            actual_cutoff = str(c_raw)
        _to_hz(actual_cutoff)
    else:
        actual_cutoff = None

    if c_peak is not None:
        cp_raw = c_peak(cur_beat) if callable(c_peak) else c_peak
        try:
            actual_cutoff_peak: Optional[Union[float, str]] = float(cp_raw)
        except (ValueError, TypeError):
            actual_cutoff_peak = str(cp_raw)
        _to_hz(actual_cutoff_peak)
    elif "cutoff_peak" in automations:
        cp_val = automations["cutoff_peak"]
        cp_raw = cp_val(cur_beat) if callable(cp_val) else cp_val
        try:
            actual_cutoff_peak = float(cp_raw)
        except (ValueError, TypeError):
            actual_cutoff_peak = str(cp_raw)
        _to_hz(actual_cutoff_peak)
    else:
        actual_cutoff_peak = None

    if c_decay is not None:
        cd_b = float(c_decay(cur_beat) if callable(c_decay) else c_decay)
    else:
        cd_b = 0.5
    if not math.isfinite(cd_b) or cd_b < 0.0:
        raise ValueError(f"cutoff_decay must be >= 0.0, got {c_decay!r}")
    beat_duration_params["cutoff_decay"] = cd_b
    actual_cutoff_decay = (
        clock.duration_to_seconds(cd_b, from_beat=cur_beat)
        if clock is not None
        else cd_b
    )

    if c_res is not None and (callable(c_res) or c_res != 0.0):
        actual_res = float(c_res(cur_beat) if callable(c_res) else c_res)
    elif "res" in automations:
        res_val = automations["res"]
        actual_res = float(res_val(cur_beat) if callable(res_val) else res_val)
    else:
        actual_res = float(c_res) if c_res is not None else 0.0
    if not math.isfinite(actual_res) or actual_res < 0.0 or actual_res >= 1.0:
        raise ValueError(f"res must be in [0.0, 1.0), got {actual_res!r}")

    # 6. Detune cents resolution
    if detune_cents is not None and (callable(detune_cents) or detune_cents != 0.0):
        actual_detune = float(detune_cents(cur_beat) if callable(detune_cents) else detune_cents)
    elif "detune_cents" in automations:
        d_val = automations["detune_cents"]
        actual_detune = float(d_val(cur_beat) if callable(d_val) else d_val)
    else:
        actual_detune = float(detune_cents) if detune_cents is not None else 0.0

    # 7. Sample rate resolution
    if rate is not None and (
        isinstance(rate, bool) or callable(rate) or rate != 1.0 or "rate" not in automations
    ):
        raw_rate = rate(cur_beat) if callable(rate) else rate
        actual_rate = validate_sample_rate(raw_rate)
    elif kind == "sample" and "rate" in automations:
        r_val = automations["rate"]
        raw_rate = r_val(cur_beat) if callable(r_val) else r_val
        actual_rate = validate_sample_rate(raw_rate)
    else:
        actual_rate = 1.0

    # 8. Sample pitch and start/finish resolution
    if pitch is not None:
        raw_pitch = pitch(cur_beat) if callable(pitch) else pitch
        actual_pitch = validate_sample_pitch(raw_pitch)
    elif "pitch" in automations:
        pi_val = automations["pitch"]
        raw_pitch = pi_val(cur_beat) if callable(pi_val) else pi_val
        actual_pitch = validate_sample_pitch(raw_pitch)
    else:
        actual_pitch = 0.0

    if raw_start_param is not None:
        raw_s = raw_start_param(cur_beat) if callable(raw_start_param) else raw_start_param
        actual_start: Optional[Union[float, str]] = validate_sample_bound(raw_s, "start")
    elif kind == "sample" and "start" in automations:
        s_auto = automations["start"]
        raw_s = s_auto(cur_beat) if callable(s_auto) else s_auto
        actual_start = validate_sample_bound(raw_s, "start")
    else:
        actual_start = None

    if raw_finish_param is not None:
        raw_f = raw_finish_param(cur_beat) if callable(raw_finish_param) else raw_finish_param
        actual_finish: Optional[Union[float, str]] = validate_sample_bound(raw_f, "finish")
    elif kind == "sample" and "finish" in automations:
        f_auto = automations["finish"]
        raw_f = f_auto(cur_beat) if callable(f_auto) else f_auto
        actual_finish = validate_sample_bound(raw_f, "finish")
    else:
        actual_finish = None

    # 9. Send level resolution
    if send is not None:
        actual_send: Optional[float] = float(send(cur_beat) if callable(send) else send)
    elif "send" in automations:
        s_val = automations["send"]
        actual_send = float(s_val(cur_beat) if callable(s_val) else s_val)
    elif getattr(ctx, "bus_send", None) is not None:
        actual_send = float(ctx.bus_send)
    else:
        actual_send = None

    if actual_send is not None:
        actual_send = max(0.0, min(1.0, actual_send))

    # 10. Bus routing
    ctx_send_bus = getattr(ctx, "send_bus", None)
    known_send_buses = (
        set(getattr(backend, "_bus_send_levels", {}).keys())
        if backend is not None
        else set()
    )
    if bus is not None:
        if bus == ctx_send_bus or bus in known_send_buses:
            insert_bus: Optional[str] = ctx.bus_name if ctx.bus_name != bus else None
            send_bus: Optional[str] = bus
        elif actual_send is not None and ctx_send_bus is None and bus != ctx.bus_name:
            insert_bus = ctx.bus_name
            send_bus = bus
        else:
            insert_bus = bus
            send_bus = ctx_send_bus
    else:
        insert_bus = ctx.bus_name
        send_bus = ctx_send_bus

    if actual_send is not None and send_bus is None:
        other_send_buses = [b for b in known_send_buses if b and b != insert_bus]
        if other_send_buses:
            send_bus = next(
                (b for b in other_send_buses if any(k in b for k in ("reverb", "send", "aux"))),
                other_send_buses[0],
            )
        elif insert_bus is None and backend is not None and hasattr(backend, "_fx_nodes"):
            candidate_buses = [
                getattr(node, "bus", None) or node.params.get("bus")
                for node in backend._fx_nodes.values()
                if (getattr(node, "bus", None) or node.params.get("bus"))
            ]
            if candidate_buses:
                send_bus = next(
                    (b for b in candidate_buses if b and any(k in b for k in ("reverb", "send", "aux"))),
                    candidate_buses[0],
                )

    if (
        insert_bus is not None
        and send_bus is not None
        and backend is not None
        and hasattr(backend, "register_bus_parent")
    ):
        bk_parents = getattr(backend, "_bus_parents", {})
        if insert_bus not in bk_parents:
            parent_id = ctx.active_fx_id(ctx.bus_name, None)
            p_bus = ctx.bus_name if (ctx.bus_name and ctx.bus_name != insert_bus) else None
            try:
                backend.register_bus_parent(
                    insert_bus, parent_id, parent_bus=p_bus, send_parent_bus=send_bus
                )
            except TypeError:
                backend.register_bus_parent(insert_bus, parent_id)
        elif (
            getattr(backend, "_bus_send_parent", {}).get(insert_bus) is None
            and hasattr(backend, "_bus_is_descendant_of")
            and not backend._bus_is_descendant_of(send_bus, insert_bus)
        ):
            backend._bus_send_parent[insert_bus] = str(send_bus)
            if hasattr(backend, "_invalidate_fx_caches"):
                backend._invalidate_fx_caches()

    event_bus = insert_bus if insert_bus is not None else send_bus

    unscaled_amp = actual_amp
    unscaled_amp_env = actual_amp_env
    bus_amp_scale = 1.0
    if insert_bus is None or insert_bus == ctx.bus_name:
        bus_amp_f = float(getattr(ctx, "bus_amp", 1.0))
        bus_pan_f = float(getattr(ctx, "bus_pan", 0.0))
        bus_amp_scale = bus_amp_f
        actual_amp *= bus_amp_f
        if actual_amp_env is not None:
            actual_amp_env = tuple((t, v * bus_amp_f) for t, v in actual_amp_env)
        actual_pan = max(-1.0, min(1.0, actual_pan + bus_pan_f))
        if actual_pan_env is not None:
            actual_pan_env = tuple((t, max(-1.0, min(1.0, v + bus_pan_f))) for t, v in actual_pan_env)

    # 11. Groove and RNG
    active_groove = ctx.groove
    active_rng = ctx.rng if ctx.rng is not None else getattr(session, "rng", None)
    ctx_h_seed = getattr(ctx, "humanize_seed", None)
    h_seed = (
        int(ctx_h_seed)
        if ctx_h_seed is not None
        else int(getattr(session, "seed", getattr(ctx, "rng_seed", 0)))
    )
    nom_beat = (
        float(beat)
        if beat is not None
        else (
            float(getattr(clock, "_nominal_beats", clock.logical_beats))
            if clock is not None
            else 0.0
        )
    )

    return ResolvedEventParams(
        amp=actual_amp,
        pan=actual_pan,
        cutoff=actual_cutoff,
        cutoff_peak=actual_cutoff_peak,
        cutoff_decay=actual_cutoff_decay,
        res=actual_res,
        detune_cents=actual_detune,
        bus=event_bus,
        insert_bus=insert_bus,
        send_bus=send_bus,
        extra_params=evaluated_extra,
        evaluated_extra=evaluated_extra,
        rate=actual_rate,
        pitch=actual_pitch,
        start=actual_start,
        finish=actual_finish,
        send=actual_send,
        groove=active_groove,
        rng=active_rng,
        amp_env=actual_amp_env,
        pan_env=actual_pan_env,
        cutoff_env=actual_cutoff_env,
        beat_duration_params=beat_duration_params,
        env_beats=env_beats,
        session=session,
        thread_name=ctx.source_name or "main",
        humanize_seed=h_seed,
        onset_beat=nom_beat,
        bus_amp_scale=bus_amp_scale,
        unscaled_amp=unscaled_amp,
        unscaled_amp_env=unscaled_amp_env,
    )
