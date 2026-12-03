"""Sample playback, slicing, directory configuration, and buffering."""

import math
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from monochord.backend.base import SampleEvent
from monochord.core.dynamics import DynamicEnvelope
from monochord.core.notes import _strip_colon, midi_to_note, note_to_midi
from monochord.core.samples import (
    DEFAULT_LOOP_CROSSFADE_SEC,
    SampleBuffer,
    SampleInstrument,
    SampleInstrumentMap,
    SampleRegion,
    add_sample_dir,
    clear_sample_cache,
    effective_rate,
    event_duration,
    get_sample,
    get_sample_instrument,
    normalize_velocity_value,
    parse_sample_filename,
    resolve_sample_instrument_dir,
    resolve_sample_path,
    resolve_slice,
    set_sample_dir,
    validate_sample_bound,
    validate_sample_loop_bound,
    validate_sample_loop_bounds,
    validate_sample_pitch,
    validate_sample_rate,
    window_seconds,
)
from monochord.dsl.context import get_timeline_context
from monochord.dsl.notes import _is_pitch_sequence
from monochord.dsl.params import (
    _parse_breakpoint_envelope,
    _resolve_event_params,
    compute_onset_time,
)
from monochord.dsl.threads import get_session
from monochord.dsl.time import get_current_clock, get_current_groove


def _eval_piecewise_amp_env(
    amp_env: Sequence[Tuple[float, float]],
    t_sec: float,
) -> float:
    """Evaluates piecewise-linear `(t_sec, amp)` envelope at `t_sec` (clamped at endpoints)."""
    if t_sec <= amp_env[0][0]:
        return float(amp_env[0][1])
    if t_sec >= amp_env[-1][0]:
        return float(amp_env[-1][1])
    for idx in range(len(amp_env) - 1):
        t0, v0 = amp_env[idx]
        t1, v1 = amp_env[idx + 1]
        if t0 <= t_sec <= t1:
            span = t1 - t0
            alpha = (t_sec - t0) / span if span > 1e-12 else 1.0
            return float(v0 + alpha * (v1 - v0))
    return float(amp_env[-1][1])


def _peak_amp_env_in_window(
    amp_env: Sequence[Tuple[float, float]],
    duration_sec: float,
    fallback: float,
) -> float:
    """Returns the peak finite non-negative value of piecewise-linear `amp_env` over `[0.0, duration_sec]`."""
    if not amp_env:
        return fallback
    dur = max(0.0, float(duration_sec))
    candidates = [_eval_piecewise_amp_env(amp_env, 0.0), _eval_piecewise_amp_env(amp_env, dur)]
    for t_pt, v_pt in amp_env:
        if 0.0 < t_pt < dur:
            candidates.append(float(v_pt))
    return max((max(0.0, v) for v in candidates if math.isfinite(v)), default=fallback)


def _resolve_loop_crossfade(
    loop_crossfade: Any,
    cur_beat: float,
    loop_enabled: bool,
) -> float:
    """Evaluates and validates `loop_crossfade` in seconds (defaulting to DEFAULT_LOOP_CROSSFADE_SEC when looping)."""
    if loop_crossfade is None:
        return DEFAULT_LOOP_CROSSFADE_SEC if loop_enabled else 0.0
    raw = loop_crossfade(cur_beat) if callable(loop_crossfade) else loop_crossfade
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(
            f"loop_crossfade must be a non-negative number in seconds, got {raw!r}"
        )
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"loop_crossfade must be >= 0.0 seconds, got {raw!r}"
        )
    return val


def _resolve_explicit_loop_bounds_raw(
    loop_start: Any,
    loop_end: Any,
    cur_beat: float,
    *,
    caller_name: str,
    loop_enabled: bool,
    allow_omit_loop: bool = False,
) -> Tuple[Optional[float], Optional[float]]:
    """Evaluates callable `loop_start`/`loop_end`, validates basic range/order, and checks `loop=False` conflict."""
    raw_ls = loop_start(cur_beat) if callable(loop_start) else loop_start
    raw_le = loop_end(cur_beat) if callable(loop_end) else loop_end
    if raw_ls is None and raw_le is None:
        return (None, None)
    if not loop_enabled:
        if allow_omit_loop:
            raise ValueError(
                f"{caller_name}: loop_start/loop_end cannot be used with loop=False; "
                "pass loop=True or omit loop"
            )
        raise ValueError(
            f"{caller_name}: loop_start/loop_end require loop=True (got loop=False)"
        )
    ls_sec = None if raw_ls is None else validate_sample_loop_bound(raw_ls, "loop_start")
    le_sec = None if raw_le is None else validate_sample_loop_bound(raw_le, "loop_end")
    if le_sec is not None and le_sec <= 0.0:
        raise ValueError(
            f"{caller_name}: loop_end must be strictly positive (> 0.0 seconds of the source sample), got {raw_le!r}"
        )
    if ls_sec is not None and le_sec is not None and ls_sec >= le_sec:
        raise ValueError(
            f"{caller_name}: loop_start ({ls_sec:g}s) must be strictly less than loop_end ({le_sec:g}s)"
        )
    return (ls_sec, le_sec)


def _build_explicit_loop_info(
    sample_buf: SampleBuffer,
    ls_frame: int,
    le_frame: int,
    f_frame: int,
) -> Tuple[int, int, int, bool]:
    """Builds `(loop_start, loop_end, xfade_frames, has_tail)` tuple for explicit loop frame bounds."""
    sr_buf = max(1, sample_buf.sample_rate)
    min_tail = max(32, int(0.02 * sr_buf))
    has_tail = (f_frame - le_frame) >= min_tail
    xf_frames = min(
        int(round(DEFAULT_LOOP_CROSSFADE_SEC * sr_buf)),
        max(0, (le_frame - ls_frame) // 2),
    )
    return (int(ls_frame), int(le_frame), int(xf_frames), bool(has_tail))


def _avg_rate_over_window(
    base_rate: float,
    rate_env: Optional[Sequence[Tuple[float, float]]],
    hold_s: float,
) -> float:
    """Computes time-weighted average playback rate magnitude across `[0, hold_s]`."""
    if not rate_env:
        return max(abs(base_rate), 1e-6)
    if len(rate_env) == 1 or hold_s <= 1e-6:
        return max(
            sum(abs(r) for _, r in rate_env) / len(rate_env),
            1e-6,
        )
    area = 0.0
    t0 = max(0.0, min(hold_s, float(rate_env[0][0])))
    r0 = abs(float(rate_env[0][1]))
    if t0 > 0.0:
        area += t0 * r0
    for i in range(len(rate_env) - 1):
        ta, ra = float(rate_env[i][0]), abs(float(rate_env[i][1]))
        tb, rb = float(rate_env[i + 1][0]), abs(float(rate_env[i + 1][1]))
        if tb <= 0.0 or ta >= hold_s:
            continue
        seg_a = max(0.0, ta)
        seg_b = min(hold_s, tb)
        if seg_b <= seg_a:
            continue
        span = tb - ta
        if span > 1e-9:
            va = ra + (rb - ra) * ((seg_a - ta) / span)
            vb = ra + (rb - ra) * ((seg_b - ta) / span)
            area += 0.5 * (va + vb) * (seg_b - seg_a)
        else:
            area += 0.5 * (ra + rb) * (seg_b - seg_a)
    t_last = max(0.0, float(rate_env[-1][0]))
    r_last = abs(float(rate_env[-1][1]))
    if hold_s > t_last:
        area += (hold_s - t_last) * r_last
    return max(area / hold_s, 1e-6)


def _update_loop_warning(
    session: Any,
    event: SampleEvent,
    sample_buf: SampleBuffer,
    caller_label: str,
    dedup_key: str,
    *,
    is_xfade: bool = False,
) -> None:
    """Emits or updates a deduplicated session warning when `loop=True` repeats a short (<0.5s) or unsteady (>6 dB drop) loop >3 times."""
    if session is None or not hasattr(session, "warnings"):
        return
    new_msg: Optional[str] = None
    new_count = 0.0

    if event.loop:
        if is_xfade:
            raw_start = getattr(event, "xfade_start", None)
            if raw_start is None:
                raw_start = getattr(event, "start", 0.0)
            raw_finish = getattr(event, "xfade_finish", None)
            if raw_finish is None:
                raw_finish = getattr(event, "finish", 1.0)
        else:
            raw_start = getattr(event, "start", 0.0)
            raw_finish = getattr(event, "finish", 1.0)
        start_norm = max(0.0, min(1.0, float(0.0 if raw_start is None else raw_start)))
        finish_norm = max(0.0, min(1.0, float(1.0 if raw_finish is None else raw_finish)))
        if is_xfade:
            xf_ls = getattr(event, "xfade_loop_start", None)
            xf_le = getattr(event, "xfade_loop_end", None)
            if xf_ls is not None or xf_le is not None:
                ev_loop_start, ev_loop_end = xf_ls, xf_le
            elif getattr(event, "_per_region_loop", False):
                ev_loop_start, ev_loop_end = None, None
            else:
                ev_loop_start = getattr(event, "loop_start", None)
                ev_loop_end = getattr(event, "loop_end", None)
        else:
            ev_loop_start = getattr(event, "loop_start", None)
            ev_loop_end = getattr(event, "loop_end", None)
        has_explicit_loop = (ev_loop_start is not None) or (ev_loop_end is not None)
        if has_explicit_loop or start_norm > 0.0 or finish_norm < 1.0:
            metrics = sample_buf.get_loop_metrics(
                loop_start=ev_loop_start,
                loop_end=ev_loop_end,
                start=start_norm,
                finish=finish_norm,
            )
        else:
            metrics = sample_buf.get_loop_metrics()
        raw_loop_s = float(metrics.get("loop_duration_s", 0.0))
        loop_start_s = float(metrics.get("loop_start_s", 0.0))
        loop_end_s = float(metrics.get("loop_end_s", 0.0))
        start_s = start_norm * float(sample_buf.duration)
        if raw_loop_s > 1e-6 and (has_explicit_loop or loop_start_s >= start_s - 1e-4):
            if event.sustain is not None and event.sustain > 0.0:
                loop_hold_s = float(event.attack) + float(event.decay) + float(event.sustain)
            else:
                loop_hold_s = float(event.duration or 0.0)
            rate_mag = _avg_rate_over_window(event.rate, event.rate_env, loop_hold_s)
            eff_loop_span_s = raw_loop_s / rate_mag
            first_pass_s = max(0.0, loop_end_s - start_s) / rate_mag
            repeat_hold_s = max(0.0, loop_hold_s - first_pass_s)
            loop_count = repeat_hold_s / eff_loop_span_s if eff_loop_span_s > 1e-6 else 0.0
            loop_drop_db = max(
                float(metrics.get("loop_drop_db", 0.0)),
                float(metrics.get("loop_excursion_db", 0.0)),
            )
            is_short_loop = eff_loop_span_s < 0.5 - 1e-6
            is_unsteady_loop = loop_drop_db > 6.0 + 1e-6
            if loop_count > 3.0 + 1e-6 and (is_short_loop or is_unsteady_loop):
                reasons: List[str] = []
                if is_short_loop:
                    reasons.append(f"short loop span {eff_loop_span_s:.2f}s (< 0.50s)")
                if is_unsteady_loop:
                    reasons.append(f"{loop_drop_db:.1f} dB envelope drop across loop window (> 6.0 dB)")
                reason_str = " and ".join(reasons)
                sample_name = os.path.basename(sample_buf.filepath)
                window_label = "explicit loop window" if has_explicit_loop else "loop window"
                advice = (
                    "use shorter notes, loop=False, adjust loop_start/loop_end to a steadier region, "
                    "or use a steadier sample (>= 0.5s loop, <= 6 dB drop)"
                    if has_explicit_loop
                    else "use shorter notes, loop=False, explicit loop_start/loop_end on a steadier region, "
                    "or a steadier sample (>= 0.5s loop, <= 6 dB drop)"
                )
                new_count = loop_count
                new_msg = (
                    f"{caller_label}: loop=True repeats sample {sample_name!r} "
                    f"{loop_count:.1f}x (> 3x) over a {reason_str} "
                    f"({window_label} {metrics['loop_start_s']:.2f}..{metrics['loop_end_s']:.2f}s), "
                    f"which causes audible machine-gun/wah-wah pumping; "
                    f"{advice}"
                )

    warnings_list: List[str] = session.warnings
    events_by_key: Dict[str, Dict[int, Tuple[float, str]]] = getattr(session, "_loop_warning_events_by_key", {})
    shown_by_key: Dict[str, str] = getattr(session, "_loop_warning_shown_by_key", {})
    if not hasattr(session, "_loop_warning_events_by_key"):
        try:
            setattr(session, "_loop_warning_events_by_key", events_by_key)
            setattr(session, "_loop_warning_shown_by_key", shown_by_key)
        except Exception:
            pass

    ev_id = id(event)
    ev_map = events_by_key.setdefault(dedup_key, {})
    cur_shown = shown_by_key.get(dedup_key)
    if cur_shown is not None and cur_shown not in warnings_list:
        ev_map.clear()
        shown_by_key.pop(dedup_key, None)
        cur_shown = None
    if new_msg is not None:
        ev_map[ev_id] = (new_count, new_msg)
    else:
        ev_map.pop(ev_id, None)

    if not ev_map:
        if cur_shown is not None and cur_shown in warnings_list:
            warnings_list.remove(cur_shown)
        shown_by_key.pop(dedup_key, None)
        return

    best_msg = max(ev_map.values(), key=lambda item: item[0])[1]
    if cur_shown is not None and cur_shown in warnings_list:
        if cur_shown != best_msg:
            idx = warnings_list.index(cur_shown)
            warnings_list[idx] = best_msg
    elif best_msg not in warnings_list:
        warnings_list.append(best_msg)
    shown_by_key[dedup_key] = best_msg


def _update_overrun_warning(
    session: Any,
    event: SampleEvent,
    sample_buf: SampleBuffer,
    xfade_buf: Optional[SampleBuffer],
    window_duration: float,
    env_sec: float,
    has_explicit_env: bool,
    note_label: str,
    sample_name: str,
) -> None:
    """Emits, updates, or clears the per-event 'envelope outlasts sample' warning."""
    if session is None or not hasattr(session, "warnings"):
        return

    new_msg: Optional[str] = None
    if (
        not event.loop
        and has_explicit_env
        and env_sec > window_duration + 1e-4
    ):
        xf_s = getattr(event, "xfade_start", None)
        xf_f = getattr(event, "xfade_finish", None)
        has_tail_cut = sample_buf.has_audible_tail_cut(
            event.start, event.finish, event.rate
        ) or (
            xfade_buf is not None
            and xfade_buf.has_audible_tail_cut(
                event.start if xf_s is None else xf_s,
                event.finish if xf_f is None else xf_f,
                event.rate,
            )
        )
        if has_tail_cut:
            new_msg = (
                f"sample_instrument({note_label!r}): envelope ({env_sec:.2f}s) outlasts "
                f"sample {sample_name!r} ({window_duration:.2f}s); playback stops at {window_duration:.2f}s"
            )

    warnings_list: List[str] = session.warnings
    by_event: Dict[int, str] = getattr(session, "_overrun_warning_by_event", {})
    if not hasattr(session, "_overrun_warning_by_event"):
        try:
            setattr(session, "_overrun_warning_by_event", by_event)
        except Exception:
            pass

    if not warnings_list and by_event:
        by_event.clear()

    ev_id = id(event)
    old_msg = by_event.get(ev_id)
    if old_msg is not None and old_msg not in warnings_list:
        stale_ids = [k for k, v in by_event.items() if v not in warnings_list]
        for k in stale_ids:
            by_event.pop(k, None)
        old_msg = None

    if old_msg == new_msg:
        if new_msg is not None and new_msg not in warnings_list:
            warnings_list.append(new_msg)
        return

    if new_msg is None:
        by_event.pop(ev_id, None)
    else:
        by_event[ev_id] = new_msg

    if old_msg is not None and old_msg not in by_event.values():
        if old_msg in warnings_list:
            if new_msg is not None and new_msg not in warnings_list:
                idx = warnings_list.index(old_msg)
                warnings_list[idx] = new_msg
                return
            warnings_list.remove(old_msg)

    if new_msg is not None and new_msg not in warnings_list:
        warnings_list.append(new_msg)


def sample(
    name: Union[str, Sequence[str]],
    amp: Optional[Union[float, Callable[[float], float], Sequence[Tuple[float, float]]]] = None,
    pan: Optional[Union[float, Callable[[float], float], Sequence[Tuple[float, float]]]] = None,
    rate: Union[float, Callable[[float], float]] = 1.0,
    pitch: Union[float, Callable[[float], float]] = 0.0,
    beat_stretch: Optional[float] = None,
    slice: Optional[int] = None,
    num_slices: Optional[int] = None,
    start: Optional[Union[float, str, Callable[[float], Union[float, str]]]] = None,
    finish: Optional[Union[float, str, Callable[[float], Union[float, str]]]] = None,
    attack: float = 0.0,
    decay: float = 0.0,
    sustain: Optional[float] = None,
    release: Optional[float] = None,
    sustain_level: float = 1.0,
    cutoff: Optional[Union[float, str, Callable[[float], Any], Sequence[Tuple[float, Any]]]] = None,
    bus: Optional[str] = None,
    send: Optional[Union[float, Callable[[float], float]]] = None,
    dynamics: Optional[Union[DynamicEnvelope, bool]] = None,
    loop: bool = False,
    loop_start: Optional[Union[float, Callable[[float], float]]] = None,
    loop_end: Optional[Union[float, Callable[[float], float]]] = None,
    loop_crossfade: Optional[Union[float, Callable[[float], float]]] = None,
    normalize: bool = False,
    **extra_params: Any,
) -> None:
    """Plays an audio sample or breakbeat slice at the current musical timeline position. Callable parameters (`amp`, `pan`, `rate`, `pitch`, `cutoff`, etc.) are evaluated at the note's onset beat; a breakpoint list `[(beat, value), ...]` on `amp`, `pan`, or `cutoff` moves during the sample.

    Follows Sonic Pi semantics for sample playback. Supports drum slicing, beat
    stretching to match the current BPM, pitch shifting, rate manipulation (including
    reverse playback with negative rate), ADSR envelope shaping, and low-pass filtering.

    Args:
        name: Sample name, symbol, or filepath (e.g. 'kick', ':snare', ':loop_amen', 'samples/clap.wav').
              Can also be a sequence/list of names to trigger simultaneously.
        amp: Amplitude / volume multiplier (default: 1.0), callable sampled once at the note's onset beat, or breakpoint envelope `[(beat, amp), ...]`.
        pan: Stereo panning (-1.0 hard left to 1.0 hard right, default: 0.0; constant-power law for mono files, stereo balance law with unity center gain for stereo files), callable sampled once at the note's onset beat, or breakpoint envelope `[(beat, pan), ...]`.
        rate: Playback speed multiplier in [-10.0, -0.1] or [0.1, 10.0] (default: 1.0), or callable sampled once at the note's onset beat. Negative rate plays in reverse.
        pitch: Pitch transposition in semitones (e.g. 12 for +1 octave, -7 for down a fifth), or callable sampled once at the note's onset beat.
        beat_stretch: Duration in beats to stretch the sample to at the current BPM; sets the base playback rate before `rate` and `pitch` varispeed scaling are applied.
        slice: Slice index to play (0-indexed, 0 <= slice < num_slices).
        num_slices: Total number of equal-sized slices to divide the sample into (e.g. 16 for Amen break).
        start: Start position as a fraction of the file in [0.0, 1.0] or a time string in seconds/ms (e.g. '0.5s', '1.711s', '500ms'), or an onset callable returning either.
        finish: Finish position as a fraction of the file in [0.0, 1.0] or a time string in seconds/ms (e.g. '1.5s', '500ms'), or an onset callable returning either.
        attack: Duration of rise to full amplitude, in beats (default: 0.0).
        decay: Duration to fall from full amplitude to sustain_level, in beats (default: 0.0).
        sustain: Duration held at sustain_level, in beats (None = remaining sample duration).
        release: Duration of fade to silence, in beats (None = natural end).
        sustain_level: Amplitude held during sustain phase (default: 1.0).
        cutoff: Low-pass filter cutoff (MIDI note < 135 so `cutoff=110` means MIDI 110 ≈ 4.7 kHz not 110 Hz, Hz >= 135, `"110hz"` / `"2.5khz"`, note name `"C4"`, callable sampled once at the note's onset beat, or breakpoint envelope `[(beat, cutoff), ...]`).
        bus: Optional sub-bus name for stem routing and submixing.
        loop: If True, loops sustained playback across steady-state loop points when envelope duration exceeds sample length (default: False).
        loop_start: Optional explicit sustain loop start position in seconds of the source sample (requires `loop=True`; defaults to active slice start when only `loop_end` is given).
        loop_end: Optional explicit sustain loop end position in seconds of the source sample (requires `loop=True`; defaults to active slice end when only `loop_start` is given).
        loop_crossfade: Equal-power crossfade duration in seconds across sustain loop boundaries (default: 0.065 when loop=True).
        normalize: If True, scales each sample by `SampleBuffer.normalization_gain()` so its active RMS matches 0.35 (-9.1 dBFS, peak-capped at 0.95) before applying `amp` (default: False).
        **extra_params: Additional backend parameters.

    Examples:
        >>> sample('kick')
        >>> sample('snare', amp=0.8, pan=0.2)
        >>> sample('loop_amen', beat_stretch=4)  # Amen break locked to 4 beats
        >>> sample('loop_amen', num_slices=16, slice=3)  # Play 4th slice
        >>> sample('cymbal', rate=-1.0)  # Reverse cymbal
    """
    if not isinstance(normalize, bool):
        raise TypeError(f"normalize must be a bool (True or False), got {normalize!r}")

    session = get_session()
    clock = get_current_clock()
    ctx = get_timeline_context()

    if beat_stretch is not None and sustain is None and release is None:
        sample_span_beats: Optional[float] = max(0.0, float(beat_stretch))
    elif sustain is not None or release is not None:
        sample_span_beats = (
            (max(0.0, float(attack)) if attack > 0 else 0.0)
            + (max(0.0, float(decay)) if decay > 0 else 0.0)
            + (max(0.0, float(sustain)) if sustain is not None else 0.0)
            + (max(0.0, float(release)) if release is not None else 0.0)
        )
    else:
        sample_span_beats = None

    resolved = _resolve_event_params(
        kind="sample",
        target_name=None,
        backend=session.backend,
        clock=clock,
        ctx=ctx,
        session=session,
        amp=amp,
        pan=pan,
        cutoff=cutoff,
        rate=rate,
        pitch=pitch,
        start=start,
        finish=finish,
        bus=bus,
        send=send,
        dynamics=dynamics,
        span_beats=sample_span_beats,
        extra_params=extra_params,
        default_amp=1.0,
    )
    # Validate slice/num_slices up front; per-item bounds resolve against each sample buffer.
    if slice is not None and num_slices is None:
        raise ValueError("slice requires num_slices to be specified")
    if num_slices is not None:
        if slice is None:
            raise ValueError("num_slices specified but slice index was not provided")
        if num_slices <= 0:
            raise ValueError(f"num_slices must be positive, got {num_slices}")
        if not (0 <= int(slice) < num_slices):
            raise ValueError(f"slice {int(slice)} out of range [0, {num_slices - 1}]")

    start_time = clock.logical_seconds if clock else 0.0
    cur_beat_0 = clock.logical_beats if clock is not None else 0.0
    exp_loop_start, exp_loop_end = _resolve_explicit_loop_bounds_raw(
        loop_start,
        loop_end,
        cur_beat_0,
        caller_name="sample()",
        loop_enabled=bool(loop),
        allow_omit_loop=False,
    )
    has_explicit_loop = (exp_loop_start is not None) or (exp_loop_end is not None)
    if loop_crossfade is not None:
        _resolve_loop_crossfade(loop_crossfade, cur_beat_0, True)
    fx_id = ctx.active_fx_id(resolved.bus, resolved.send)

    groove = get_current_groove()

    if isinstance(name, (list, tuple)):
        items = list(name)
    else:
        items = [name]

    for item in items:
        onset_rng = resolved.humanize_rng(pitch=str(item), groove=groove)
        _, actual_amp = resolved.apply_humanization(onset_rng, groove)
        sample_amp_env = resolved.scale_amp_env(actual_amp)
        sample_path = resolve_sample_path(str(item))
        sample_buf = get_sample(sample_path)
        actual_start, actual_finish = resolve_slice(
            slice, num_slices, resolved.start, resolved.finish, buf=sample_buf
        )
        raw_amp = actual_amp
        raw_sample_amp_env = sample_amp_env
        smp_norm_gain = 1.0
        if normalize:
            smp_norm_gain = sample_buf.normalization_gain()
            actual_amp = actual_amp * smp_norm_gain
            if sample_amp_env is not None:
                sample_amp_env = tuple((t, max(0.0, v * smp_norm_gain)) for t, v in sample_amp_env)

        b0 = clock.logical_beats
        jit_b = (
            groove.onset_jitter(b0, onset_rng)
            if (groove is not None and groove.jitter > 0.0)
            else 0.0
        )
        item_start_time = (
            compute_onset_time(clock, b0, jit_b) if jit_b != 0.0 else start_time
        )
        stretch_sec = None
        if beat_stretch is not None:
            if beat_stretch <= 0:
                raise ValueError(f"beat_stretch must be positive, got {beat_stretch}")
            stretch_sec = clock.duration_to_seconds(float(beat_stretch), from_beat=b0)
        eff_rate = effective_rate(
            sample_buf, resolved.rate, resolved.pitch, stretch_sec
        )
        exp_loop_frames: Optional[Tuple[int, int]] = None
        if has_explicit_loop:
            if eff_rate <= 0.0:
                raise ValueError(
                    f"sample({os.path.basename(sample_path)!r}): loop_start/loop_end require forward playback (rate > 0), got rate={eff_rate:g}"
                )
            exp_loop_frames = validate_sample_loop_bounds(
                sample_buf,
                exp_loop_start,
                exp_loop_end,
                start=actual_start,
                finish=actual_finish,
            )
        window_duration = window_seconds(
            sample_buf, actual_start, actual_finish, eff_rate
        )

        att_b = float(attack) if attack > 0 else 0.0
        dec_b = float(decay) if decay > 0 else 0.0
        b_att = b0 + att_b
        b_dec = b_att + dec_b
        attack_sec = max(0.0, clock.duration_to_seconds(att_b, from_beat=b0)) if att_b > 0 else 0.0
        decay_sec = max(0.0, clock.duration_to_seconds(dec_b, from_beat=b_att)) if dec_b > 0 else 0.0
        if sustain is not None:
            sus_b = max(0.0, float(sustain))
            b_sus = b_dec + sus_b
            sus_sec = max(0.0, clock.duration_to_seconds(sus_b, from_beat=b_dec))
        else:
            b_sus = b_dec
            sus_sec = None
        if release is not None:
            rel_b = max(0.0, float(release))
            rel_sec = max(0.0, clock.duration_to_seconds(rel_b, from_beat=b_sus))
        else:
            rel_sec = None

        can_loop = bool(loop) and eff_rate > 0 and actual_start <= actual_finish
        raw_env_sec = (
            attack_sec
            + decay_sec
            + (sus_sec if sus_sec is not None else 0.0)
            + (rel_sec if rel_sec is not None else 0.0)
        )
        needs_loop = can_loop and (
            has_explicit_loop
            or sustain is not None
            or ((release is not None or attack_sec + decay_sec > 0.0) and raw_env_sec > window_duration)
        )
        s_frame = int(round(actual_start * sample_buf.n_frames))
        f_frame = int(round(actual_finish * sample_buf.n_frames))
        if needs_loop:
            if has_explicit_loop and exp_loop_frames is not None:
                loop_info = _build_explicit_loop_info(
                    sample_buf, exp_loop_frames[0], exp_loop_frames[1], f_frame
                )
            elif hasattr(sample_buf, "get_loop_info_for_slice"):
                loop_info = sample_buf.get_loop_info_for_slice(s_frame, f_frame)
            else:
                loop_info = sample_buf.get_loop_info()
                if loop_info is not None:
                    ls, le, _xf, _ht = loop_info
                    if ls < s_frame or le > f_frame:
                        loop_info = None
        else:
            loop_info = None
        use_loop = needs_loop and (loop_info is not None)
        item_rel_sec = rel_sec
        if use_loop and sustain is not None and release is None and loop_info is not None:
            _, le, _, has_tail = loop_info
            if has_tail and sample_buf.sample_rate > 0 and abs(eff_rate) > 1e-9:
                tail_end_frame = min(sample_buf.n_frames, actual_finish * sample_buf.n_frames)
                item_rel_sec = max(0.02, ((tail_end_frame - le) / float(sample_buf.sample_rate)) / abs(eff_rate))
            else:
                item_rel_sec = 0.05

        env_sec = (
            attack_sec
            + decay_sec
            + (sus_sec if sus_sec is not None else 0.0)
            + (item_rel_sec if item_rel_sec is not None else 0.0)
        )
        if use_loop and (
            sustain is not None
            or ((release is not None or attack_sec + decay_sec > 0.0) and env_sec > window_duration)
        ):
            duration = env_sec
        else:
            duration = event_duration(
                window_duration, attack_sec, decay_sec, sus_sec, item_rel_sec
            )

        is_scalar_amp = not isinstance(
            amp if amp is not None else (ctx.automations or {}).get("amp"),
            (list, tuple),
        )
        u_amp: float = 0.0
        u_env: Optional[Tuple[Tuple[float, float], ...]] = None
        if resolved.bus_amp_scale == 0.0:
            u_amp, u_env = resolved.unscaled_humanized_amp_and_env()
        if sample_span_beats is None and is_scalar_amp:
            env_to_check = u_env if resolved.bus_amp_scale == 0.0 else sample_amp_env
            if env_to_check is not None:
                v0_env = env_to_check[0][1]
                is_flat_dur = True
                for t_pt, v_pt in env_to_check:
                    if abs(v_pt - v0_env) > 1e-9:
                        is_flat_dur = False
                        break
                    if t_pt >= duration - 1e-9:
                        break
                if is_flat_dur:
                    sample_amp_env = None
                    if resolved.bus_amp_scale == 0.0:
                        u_env = None
        if sample_amp_env is not None and raw_sample_amp_env:
            if is_scalar_amp:
                raw_amp = _peak_amp_env_in_window(raw_sample_amp_env, duration, raw_amp)
            else:
                raw_amp = max(
                    (max(0.0, float(v)) for _, v in raw_sample_amp_env if math.isfinite(float(v))),
                    default=raw_amp,
                )

        xf_sec = _resolve_loop_crossfade(loop_crossfade, b0, use_loop or bool(loop))

        event = SampleEvent(
            sample_path=sample_path,
            start_time=item_start_time,
            amp=actual_amp,
            pan=resolved.pan,
            rate=eff_rate,
            start=actual_start,
            finish=actual_finish,
            attack=attack_sec,
            decay=decay_sec,
            sustain=sus_sec,
            release=item_rel_sec,
            sustain_level=sustain_level,
            cutoff=resolved.cutoff,
            duration=duration,
            extra_params=dict(resolved.evaluated_extra),
            fx_id=fx_id,
            source=ctx.source_name,
            bus=resolved.bus,
            send=resolved.send,
            loop=use_loop,
            loop_start=exp_loop_start,
            loop_end=exp_loop_end,
            loop_crossfade=xf_sec,
            amp_env=sample_amp_env,
            pan_env=resolved.pan_env,
            cutoff_env=resolved.cutoff_env,
            instrument=os.path.splitext(os.path.basename(_strip_colon(item)))[0],
            raw_amp=raw_amp,
            insert_bus=resolved.insert_bus,
            send_bus=resolved.send_bus,
            humanize_cents=resolved._humanize_cents,
        )
        event._bus_amp_scale = resolved.bus_amp_scale  # type: ignore[attr-defined]
        if resolved.bus_amp_scale == 0.0:
            u_arg = u_amp
            if u_env:
                if is_scalar_amp:
                    u_arg = _peak_amp_env_in_window(u_env, duration, u_arg)
                else:
                    u_arg = max(
                        (max(0.0, float(v)) for _, v in u_env if math.isfinite(float(v))),
                        default=u_arg,
                    )
            event._unscaled_amp = u_amp * smp_norm_gain  # type: ignore[attr-defined]
            event._unscaled_amp_env = (  # type: ignore[attr-defined]
                tuple((t, max(0.0, v * smp_norm_gain)) for t, v in u_env)
                if u_env is not None
                else None
            )
            event._unscaled_amp_arg = u_arg  # type: ignore[attr-defined]
        sample_caller_label = f"sample({os.path.basename(sample_path)!r})"
        sample_dedup_key = f"sample:{os.path.abspath(sample_path)}"
        _update_loop_warning(session, event, sample_buf, sample_caller_label, sample_dedup_key)
        gate_beats = att_b + dec_b + (max(0.0, float(sustain)) if sustain is not None else 0.0)
        event._clock = clock  # type: ignore[attr-defined]
        event._onset_beat = float(b0)  # type: ignore[attr-defined]
        event._gate_end_beat = float(b0 + gate_beats)  # type: ignore[attr-defined]
        if clock is not None and not getattr(clock, "_is_conductor", False) and hasattr(session, "_retimed_callbacks"):
            eb_sample = dict(resolved.env_beats)

            def _retime_sample(
                ev: SampleEvent = event,
                clk: Any = clock,
                onset_b: float = float(b0),
                j_b: float = float(jit_b),
                s_buf: SampleBuffer = sample_buf,
                r_rate: float = resolved.rate,
                r_pitch: float = resolved.pitch,
                b_stretch: Optional[float] = float(beat_stretch) if beat_stretch is not None else None,
                a_start: float = actual_start,
                a_finish: float = actual_finish,
                a_b: float = att_b,
                d_b: float = dec_b,
                s_raw: Optional[float] = float(sustain) if sustain is not None else None,
                r_raw: Optional[float] = float(release) if release is not None else None,
                c_loop: bool = can_loop,
                has_exp_l: bool = has_explicit_loop,
                l_info: Any = loop_info,
                eb: Dict[str, Tuple[float, ...]] = eb_sample,
                c_label: str = sample_caller_label,
                d_key: str = sample_dedup_key,
                is_scalar_amp_v: bool = is_scalar_amp,
                norm_flag: bool = normalize,
                smp_norm_g: float = smp_norm_gain,
            ) -> None:
                onset_b = float(getattr(ev, "_onset_beat", onset_b))
                ev._gate_end_beat = float(onset_b + a_b + d_b + (max(0.0, s_raw) if s_raw is not None else 0.0))  # type: ignore[attr-defined]
                ev.start_time = compute_onset_time(clk, onset_b, j_b)
                st_sec = clk.duration_to_seconds(b_stretch, from_beat=onset_b) if b_stretch is not None else None
                er = effective_rate(s_buf, r_rate, r_pitch, st_sec)
                ev.rate = er
                w_dur = window_seconds(s_buf, a_start, a_finish, er)
                b_a = onset_b + a_b
                b_d = b_a + d_b
                a_s = max(0.0, clk.duration_to_seconds(a_b, from_beat=onset_b)) if a_b > 0 else 0.0
                d_s = max(0.0, clk.duration_to_seconds(d_b, from_beat=b_a)) if d_b > 0 else 0.0
                if s_raw is not None:
                    sb_val = max(0.0, s_raw)
                    b_s = b_d + sb_val
                    s_s: Optional[float] = max(0.0, clk.duration_to_seconds(sb_val, from_beat=b_d))
                else:
                    b_s = b_d
                    s_s = None
                if r_raw is not None:
                    rb_val = max(0.0, r_raw)
                    r_s: Optional[float] = max(0.0, clk.duration_to_seconds(rb_val, from_beat=b_s))
                else:
                    r_s = None
                raw_e_sec = a_s + d_s + (s_s if s_s is not None else 0.0) + (r_s if r_s is not None else 0.0)
                need_l = c_loop and er > 0 and (
                    has_exp_l
                    or s_raw is not None
                    or ((r_raw is not None or a_s + d_s > 0.0) and raw_e_sec > w_dur)
                )
                cur_l_info = l_info
                if need_l and cur_l_info is None:
                    s_fr = int(round(a_start * s_buf.n_frames))
                    f_fr = int(round(a_finish * s_buf.n_frames))
                    if hasattr(s_buf, "get_loop_info_for_slice"):
                        cur_l_info = s_buf.get_loop_info_for_slice(s_fr, f_fr)
                    else:
                        cur_l_info = s_buf.get_loop_info()
                        if cur_l_info is not None:
                            ls_pt, le_pt_chk, _, _ = cur_l_info
                            if ls_pt < s_fr or le_pt_chk > f_fr:
                                cur_l_info = None
                u_loop = need_l and (cur_l_info is not None)
                ev.loop = u_loop
                if u_loop and s_raw is not None and r_raw is None and cur_l_info is not None:
                    _, le_pt, _, has_t = cur_l_info
                    if has_t and s_buf.sample_rate > 0 and abs(er) > 1e-9:
                        t_end_frame = min(s_buf.n_frames, a_finish * s_buf.n_frames)
                        r_s = max(0.02, ((t_end_frame - le_pt) / float(s_buf.sample_rate)) / abs(er))
                    else:
                        r_s = 0.05
                ev.attack = a_s
                ev.decay = d_s
                ev.sustain = s_s
                ev.release = r_s
                e_sec = a_s + d_s + (s_s if s_s is not None else 0.0) + (r_s if r_s is not None else 0.0)
                if u_loop and (s_raw is not None or ((r_raw is not None or a_s + d_s > 0.0) and e_sec > w_dur)):
                    ev.duration = e_sec
                else:
                    ev.duration = event_duration(w_dur, a_s, d_s, s_s, r_s)
                for attr, beats_tuple in eb.items():
                    cur_e = getattr(ev, attr, None)
                    if cur_e is not None:
                        setattr(
                            ev,
                            attr,
                            tuple(
                                (max(0.0, clk.duration_to_seconds(b_off, from_beat=onset_b)) if b_off > 0.0 else 0.0, val)
                                for b_off, (_, val) in zip(beats_tuple, cur_e)
                            ),
                        )
                    if attr == "amp_env":
                        cur_ue = getattr(ev, "_unscaled_amp_env", None)
                        if cur_ue is not None:
                            ev._unscaled_amp_env = tuple(  # type: ignore[attr-defined]
                                (max(0.0, clk.duration_to_seconds(b_off, from_beat=onset_b)) if b_off > 0.0 else 0.0, val)
                                for b_off, (_, val) in zip(beats_tuple, cur_ue)
                            )
                if is_scalar_amp_v and ev.duration is not None:
                    if ev.amp_env:
                        retimed_raw_env: Sequence[Tuple[float, float]] = ev.amp_env
                        if norm_flag and smp_norm_g > 1e-12 and smp_norm_g != 1.0:
                            retimed_raw_env = tuple((t_pt, v_pt / smp_norm_g) for t_pt, v_pt in retimed_raw_env)
                        ev.raw_amp = _peak_amp_env_in_window(retimed_raw_env, ev.duration, ev.raw_amp)
                    cur_ue2 = getattr(ev, "_unscaled_amp_env", None)
                    if cur_ue2 is not None:
                        retimed_u_env: Sequence[Tuple[float, float]] = cur_ue2
                        if norm_flag and smp_norm_g > 1e-12 and smp_norm_g != 1.0:
                            retimed_u_env = tuple((t_pt, v_pt / smp_norm_g) for t_pt, v_pt in retimed_u_env)
                        ev._unscaled_amp_arg = _peak_amp_env_in_window(  # type: ignore[attr-defined]
                            retimed_u_env, ev.duration, float(getattr(ev, "_unscaled_amp_arg", 0.0))
                        )
                _update_loop_warning(session, ev, s_buf, c_label, d_key)
                session.backend.retime_event(ev)

            session._retimed_callbacks.append(_retime_sample)
        session.backend.schedule_sample(event)


def sample_duration(
    name: str,
    rate: Union[float, Callable[[float], float]] = 1.0,
    pitch: Union[float, Callable[[float], float]] = 0.0,
    beat_stretch: Optional[float] = None,
    slice: Optional[int] = None,
    num_slices: Optional[int] = None,
    start: Optional[Union[float, str, Callable[[float], Union[float, str]]]] = None,
    finish: Optional[Union[float, str, Callable[[float], Union[float, str]]]] = None,
) -> float:
    """Returns the playback duration of a sample in beats under the current tempo (BPM).

    Matches Sonic Pi's `sample_duration` so you can write:
        >>> sleep(sample_duration('loop_amen', beat_stretch=4))

    Args:
        name: Sample name, symbol, or path.
        rate: Playback rate multiplier in [-10.0, -0.1] or [0.1, 10.0].
        pitch: Pitch transposition in semitones.
        beat_stretch: Target duration in beats.
        slice: Slice index (0-indexed).
        num_slices: Total number of slices.
        start: Start position as a fraction of the file in [0.0, 1.0] or a time string in seconds/ms (e.g. '0.5s', '1.711s', '500ms'), or an onset callable returning either.
        finish: Finish position as a fraction of the file in [0.0, 1.0] or a time string in seconds/ms (e.g. '1.5s', '500ms'), or an onset callable returning either.

    Returns:
        Duration in beats as a float.
    """
    clock = get_current_clock()
    ctx = get_timeline_context()
    cur_beat = clock.logical_beats if clock is not None else 0.0
    automations = getattr(ctx, "automations", {}) or {}
    raw_rate = rate(cur_beat) if callable(rate) else rate
    rate_val = validate_sample_rate(raw_rate)
    raw_pitch = pitch(cur_beat) if callable(pitch) else pitch
    pitch_val = validate_sample_pitch(raw_pitch)
    raw_start = (
        start(cur_beat)
        if callable(start)
        else (
            (automations["start"](cur_beat) if callable(automations["start"]) else automations["start"])
            if (start is None and "start" in automations)
            else start
        )
    )
    raw_finish = (
        finish(cur_beat)
        if callable(finish)
        else (
            (automations["finish"](cur_beat) if callable(automations["finish"]) else automations["finish"])
            if (finish is None and "finish" in automations)
            else finish
        )
    )
    if raw_start is not None:
        validate_sample_bound(raw_start, "start")
    if raw_finish is not None:
        validate_sample_bound(raw_finish, "finish")

    sample_buf = get_sample(resolve_sample_path(str(name)))
    actual_start, actual_finish = resolve_slice(
        slice, num_slices, raw_start, raw_finish, buf=sample_buf
    )

    stretch_sec = None
    if beat_stretch is not None:
        if beat_stretch <= 0:
            raise ValueError(f"beat_stretch must be positive, got {beat_stretch}")
        stretch_sec = clock.beats_to_seconds(float(beat_stretch))
    eff_rate = effective_rate(sample_buf, rate_val, pitch_val, stretch_sec)
    return clock.seconds_to_beats(
        window_seconds(sample_buf, actual_start, actual_finish, eff_rate)
    )


def use_sample_dir(path: str) -> None:
    """Sets a custom directory to search for samples when using sample('name').

    Example:
        >>> use_sample_dir("/path/to/my/samples")
        >>> sample("my_snare")
    """
    set_sample_dir(path)


def load_sample(name: str) -> SampleBuffer:
    """Pre-caches a sample into memory to eliminate disk latency during playback.

    Example:
        >>> load_sample("kick")
        >>> load_sample("loop_amen")
    """
    path = resolve_sample_path(name)
    return get_sample(path)


def _emit_instrument_mapping_warnings(session: Any, inst_map: SampleInstrumentMap) -> None:
    """Emits deduplicated folder-level mapping warnings for `inst_map` into `session.warnings`."""
    if session is None or not hasattr(session, "warnings"):
        return
    warned_dirs = getattr(session, "_warned_instrument_dirs", None)
    if warned_dirs is None:
        warned_dirs = set()
        try:
            setattr(session, "_warned_instrument_dirs", warned_dirs)
        except Exception:
            pass
    if not session.warnings and warned_dirs:
        warned_dirs.clear()
    key = inst_map.folder_path
    if key in warned_dirs:
        return
    warned_dirs.add(key)
    folder_label = os.path.basename(inst_map.folder_path.rstrip("/\\"))
    for msg in inst_map.mapping_warnings(folder_label=folder_label):
        if msg not in session.warnings:
            session.warnings.append(msg)


def _sample_onset_and_release_rms(
    sample_buf: SampleBuffer,
    hold_s: float,
    eff_rate: float,
    rate_env: Optional[Sequence[Tuple[float, float]]] = None,
    start: float = 0.0,
    finish: float = 1.0,
    use_loop: bool = False,
    loop_info: Optional[Tuple[int, int, int, bool]] = None,
) -> Tuple[float, float]:
    """Measures `(onset_rms, release_rms)` from `sample_buf` for the window active at key-up."""
    if sample_buf is None or sample_buf.n_frames <= 0 or sample_buf.sample_rate <= 0:
        return (0.0, 0.0)

    n_frames = sample_buf.n_frames
    sr = float(sample_buf.sample_rate)
    s_norm = max(0.0, min(1.0, float(start)))
    f_norm = max(0.0, min(1.0, float(finish)))
    lo_norm, hi_norm = (s_norm, f_norm) if s_norm <= f_norm else (f_norm, s_norm)
    lo_frame = max(0, min(n_frames, int(round(lo_norm * n_frames))))
    hi_frame = max(lo_frame, min(n_frames, int(round(hi_norm * n_frames))))
    slice_len = hi_frame - lo_frame
    if slice_len <= 0:
        return (0.0, 0.0)

    forward = (eff_rate >= 0.0) == (s_norm <= f_norm)
    win_frames = max(1, min(slice_len, int(round(0.10 * sr))))

    if forward:
        onset_rms = sample_buf.window_active_rms(lo_frame, lo_frame + win_frames)
    else:
        onset_rms = sample_buf.window_active_rms(hi_frame - win_frames, hi_frame)
    if onset_rms <= 1e-9:
        onset_rms = sample_buf.window_active_rms(lo_frame, hi_frame)
    if onset_rms <= 1e-9:
        return (0.0, 0.0)

    hold_clamped = max(0.0, float(hold_s))
    rate_mag = _avg_rate_over_window(eff_rate, rate_env, hold_clamped)
    traversed_frames = hold_clamped * sr * rate_mag

    if use_loop and forward and loop_info is not None:
        ls = max(lo_frame, min(hi_frame, int(loop_info[0])))
        le = max(ls, min(hi_frame, int(loop_info[1])))
        pos = lo_frame + traversed_frames
        if le > ls and pos >= float(ls):
            rel_rms = sample_buf.window_active_rms(ls, le)
            return (onset_rms, rel_rms)

    if forward:
        pos = lo_frame + traversed_frames
        if pos >= float(hi_frame):
            return (onset_rms, 0.0)
    else:
        pos = hi_frame - traversed_frames
        if pos <= float(lo_frame):
            return (onset_rms, 0.0)

    half_w = win_frames // 2
    pos_i = int(round(pos))
    w_start = max(lo_frame, pos_i - half_w)
    w_end = min(hi_frame, w_start + win_frames)
    w_start = max(lo_frame, w_end - win_frames)
    rel_rms = sample_buf.window_active_rms(w_start, w_end)
    return (onset_rms, rel_rms)


def _measured_sample_release_ratio(
    sample_buf: Optional[SampleBuffer],
    hold_s: float,
    eff_rate: float = 1.0,
    rate_env: Optional[Sequence[Tuple[float, float]]] = None,
    start: float = 0.0,
    finish: float = 1.0,
    use_loop: bool = False,
    loop_info: Optional[Tuple[int, int, int, bool]] = None,
    xfade_buf: Optional[SampleBuffer] = None,
    xfade_gain_primary: float = 1.0,
    xfade_gain_secondary: float = 0.0,
    xfade_use_loop: bool = False,
    xfade_loop_info: Optional[Tuple[int, int, int, bool]] = None,
    xfade_start: Optional[float] = None,
    xfade_finish: Optional[float] = None,
) -> float:
    """Returns the measured active-RMS ratio in `[0.0, 1.0]` at key-up relative to onset."""
    if sample_buf is None:
        return 1.0
    on_a, rel_a = _sample_onset_and_release_rms(
        sample_buf,
        hold_s,
        eff_rate,
        rate_env=rate_env,
        start=start,
        finish=finish,
        use_loop=use_loop,
        loop_info=loop_info,
    )
    if xfade_buf is not None and abs(xfade_gain_secondary) > 1e-9:
        on_b, rel_b = _sample_onset_and_release_rms(
            xfade_buf,
            hold_s,
            eff_rate,
            rate_env=rate_env,
            start=start if xfade_start is None else xfade_start,
            finish=finish if xfade_finish is None else xfade_finish,
            use_loop=xfade_use_loop,
            loop_info=xfade_loop_info,
        )
        ga = max(0.0, float(xfade_gain_primary))
        gb = max(0.0, float(xfade_gain_secondary))
        onset_rms = math.hypot(ga * on_a, gb * on_b)
        rel_rms = math.hypot(ga * rel_a, gb * rel_b)
    else:
        onset_rms = on_a
        rel_rms = rel_a

    if not math.isfinite(onset_rms) or not math.isfinite(rel_rms) or onset_rms <= 1e-9 or rel_rms <= 1e-9:
        return 0.0
    ratio = rel_rms / onset_rms
    if not math.isfinite(ratio) or ratio <= 0.0:
        return 0.0
    return min(1.0, ratio)


def _compute_release_sample_gain(
    rel_amp_val: float,
    raw_amp_val: float,
    sustain_level_val: float,
    attack_s: float,
    decay_s: float,
    sustain_s: Optional[float],
    raw_amp_env: Optional[Sequence[Tuple[float, float]]],
    rel_norm_gain: float,
    *,
    sample_buf: Optional[SampleBuffer] = None,
    eff_rate: float = 1.0,
    rate_env: Optional[Sequence[Tuple[float, float]]] = None,
    start: float = 0.0,
    finish: float = 1.0,
    use_loop: bool = False,
    loop_info: Optional[Tuple[int, int, int, bool]] = None,
    xfade_buf: Optional[SampleBuffer] = None,
    xfade_gain_primary: float = 1.0,
    xfade_gain_secondary: float = 0.0,
    xfade_use_loop: bool = False,
    xfade_loop_info: Optional[Tuple[int, int, int, bool]] = None,
    xfade_start: Optional[float] = None,
    xfade_finish: Optional[float] = None,
) -> float:
    """Computes release sample gain scaled by the note's measured level at key-up."""
    hold_s = max(0.0, float(attack_s) + float(decay_s) + float(sustain_s or 0.0))
    env_at_rel = (
        float(sustain_level_val)
        if (decay_s > 0.0 or (sustain_s is not None and sustain_s > 0.0))
        else 1.0
    )
    if raw_amp_env:
        amp_at_rel = _eval_piecewise_amp_env(raw_amp_env, hold_s)
        level_at_release = max(0.0, amp_at_rel * env_at_rel)
    else:
        level_at_release = max(0.0, float(raw_amp_val) * env_at_rel)
    sample_ratio = _measured_sample_release_ratio(
        sample_buf,
        hold_s,
        eff_rate=eff_rate,
        rate_env=rate_env,
        start=start,
        finish=finish,
        use_loop=use_loop,
        loop_info=loop_info,
        xfade_buf=xfade_buf,
        xfade_gain_primary=xfade_gain_primary,
        xfade_gain_secondary=xfade_gain_secondary,
        xfade_use_loop=xfade_use_loop,
        xfade_loop_info=xfade_loop_info,
        xfade_start=xfade_start,
        xfade_finish=xfade_finish,
    )
    gain = float(rel_amp_val) * level_at_release * sample_ratio * float(rel_norm_gain)
    return gain if (math.isfinite(gain) and gain > 0.0) else 0.0


def _validate_pedal_intervals(
    pedal: Any,
) -> Optional[Tuple[Tuple[float, float], ...]]:
    """Validates `sample_instrument(..., pedal=...)` as a sequence of `(down_beat, up_beat)` spans."""
    if pedal is None:
        return None
    if isinstance(pedal, (bool, str, bytes, bytearray, dict)):
        raise TypeError(
            "sample_instrument(): pedal must be a sequence of (down_beat, up_beat) beat pairs "
            f"like [(down_beat, up_beat), ...] (or None/[]), got {pedal!r}"
        )
    try:
        raw_items = list(pedal)
    except TypeError:
        raise TypeError(
            "sample_instrument(): pedal must be a sequence of (down_beat, up_beat) beat pairs "
            f"like [(down_beat, up_beat), ...] (or None/[]), got {pedal!r}"
        ) from None
    if not raw_items:
        return None
    validated: List[Tuple[float, float]] = []
    for idx, item in enumerate(raw_items):
        if isinstance(item, (str, bytes, bytearray, dict)) or not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(
                f"sample_instrument(): pedal[{idx}] must be a (down_beat, up_beat) pair "
                f"as in [(down_beat, up_beat), ...], got {item!r}"
            )
        raw_down, raw_up = item
        if (
            isinstance(raw_down, bool)
            or isinstance(raw_up, bool)
            or not isinstance(raw_down, (int, float))
            or not isinstance(raw_up, (int, float))
        ):
            raise TypeError(
                f"sample_instrument(): pedal[{idx}] endpoints must be finite numbers "
                f"in [(down_beat, up_beat), ...], got {item!r}"
            )
        down_b = float(raw_down)
        up_b = float(raw_up)
        if not math.isfinite(down_b) or not math.isfinite(up_b):
            raise ValueError(
                f"sample_instrument(): pedal[{idx}] endpoints must be finite numbers "
                f"in [(down_beat, up_beat), ...], got {item!r}"
            )
        if up_b < down_b:
            raise ValueError(
                f"sample_instrument(): pedal[{idx}] has up_beat ({up_b:g}) < down_beat ({down_b:g}); "
                "expected [(down_beat, up_beat), ...] with down_beat <= up_beat"
            )
        validated.append((down_b, up_b))
    validated.sort()
    return tuple(validated)


def _apply_pedal_sustain(
    b0: float,
    b_dec: float,
    eff_sustain: Optional[float],
    release: Optional[float],
    pedal_intervals: Optional[Tuple[Tuple[float, float], ...]],
) -> Optional[float]:
    """Extends `eff_sustain` (in beats) when a note's key-up falls inside any damper pedal span."""
    if not pedal_intervals or (eff_sustain is None and release is None):
        return eff_sustain
    cur_sus_b = max(0.0, eff_sustain) if eff_sustain is not None else 0.0
    key_up_b = b_dec + cur_sus_b
    for p_down, p_up in pedal_intervals:
        if p_down <= key_up_b < p_up or (p_down <= b0 < p_up and key_up_b < p_up):
            key_up_b = max(key_up_b, p_up)
    if key_up_b > b_dec + cur_sus_b:
        return key_up_b - b_dec
    return eff_sustain


def sample_instrument(
    folder: Union[str, os.PathLike, Sequence[Dict[str, Any]]],
    note: Union[str, int, float, Sequence[Any], None],
    amp: Optional[Union[float, Callable[[float], float], Sequence[Tuple[float, float]]]] = None,
    pan: Optional[Union[float, Callable[[float], float], Sequence[Tuple[float, float]]]] = None,
    velocity: Optional[Union[float, int, str, Callable[[float], Any]]] = None,
    rate: Union[float, Callable[[float], float]] = 1.0,
    pitch: Union[float, Callable[[float], float]] = 0.0,
    detune_cents: Union[float, Callable[[float], float]] = 0.0,
    attack: float = 0.0,
    decay: float = 0.0,
    sustain: Optional[float] = None,
    release: Optional[float] = None,
    sustain_level: float = 1.0,
    start: Optional[Union[float, str, Callable[[float], Union[float, str]]]] = None,
    finish: Optional[Union[float, str, Callable[[float], Union[float, str]]]] = None,
    cutoff: Optional[Union[float, str, Callable[[float], Any], Sequence[Tuple[float, Any]]]] = None,
    bus: Optional[str] = None,
    send: Optional[Union[float, Callable[[float], float]]] = None,
    dynamics: Optional[Union[DynamicEnvelope, bool]] = None,
    loop: Optional[bool] = None,
    loop_start: Optional[Union[float, Callable[[float], float]]] = None,
    loop_end: Optional[Union[float, Callable[[float], float]]] = None,
    loop_crossfade: Optional[Union[float, Callable[[float], float]]] = None,
    normalize: bool = False,
    release_folder: Optional[Union[str, os.PathLike, Sequence[Dict[str, Any]]]] = None,
    release_amp: Optional[Union[float, Callable[[float], float]]] = 0.08,
    pedal: Optional[Sequence[Tuple[float, float]]] = None,
    **extra_params: Any,
) -> None:
    """Plays a pitched note or chord from a folder of multi-sampled audio files, a `.json` region list, or a list of region dicts. Callable parameters (`amp`, `pan`, `rate`, `pitch`, `cutoff`, etc.) are evaluated at the note's onset beat; a breakpoint list `[(beat, value), ...]` on `note`, `amp`, `pan`, or `cutoff` moves during the note.

    Maps `note` to the nearest pitched sample in `folder` (note-named files such as `C4.wav`,
    `F#3_mf.wav`, `A0v1.wav`, or `60.wav`, or a list/JSON of region dicts `{"file", "root",
    "velocity"?, "release"?, "loop_start"?, "loop_end"?}`) and applies the exact rate shift
    (including fractional `root` offsets). Release samples (`rel<N>`, `<note>_rel`, `release=True`
    regions, or `release_folder=`) trigger at note-off, scaled by `release_amp` and the note's
    measured level at release (loop body when looping, decayed sample level when `loop=False`).
    `monochord inspect` summarizes folders and `.json` region lists; `monochord check` warns
    when a note is > 3.5 semitones from the nearest sample.

    Args:
        folder: Directory of pitched samples (e.g. 'piano/', 'samples/strings'; auto-detects a single region-list `.json` manifest inside the folder), path to a `.json` region list, or list of region dicts (`{"file", "root", "velocity"?, "release"?, "loop_start"?, "loop_end"?}`).
        note: Note name ('C4'), MIDI number (60), breakpoint pitch envelope `[(beat, note), ...]`, or list/chord of notes or envelopes. None is a rest.
        amp: Amplitude multiplier (default: 0.5), callable sampled once at the note's onset beat, or breakpoint envelope `[(beat, amp), ...]`.
        pan: Stereo panning (-1.0 hard left to 1.0 hard right, default: 0.0; constant-power law for mono files, stereo balance law with unity center gain for stereo files), callable sampled once at the note's onset beat, or breakpoint envelope `[(beat, pan), ...]`.
        velocity: Velocity layer selector in [0.0, 1.0], MIDI [1, 127], or dynamic ('pp'..'ff').
                  Numeric values equal-power crossfade the two nearest layers; string labels select the nearest layer.
                  `velocity=None` (default) derives the layer from `amp`, so polyphonic parts at `amp < 0.35` never reach `mf`/`f`; pass `velocity=` explicitly.
        rate: Additional playback speed multiplier in [-10.0, -0.1] or [0.1, 10.0] (default: 1.0), or callable sampled once at the note's onset beat.
        pitch: Additional transposition in semitones on top of `note` (default: 0.0), or callable sampled once at the note's onset beat.
        detune_cents: Fine pitch offset in cents (100 cents = 1 semitone, default: 0.0), or callable sampled once at the note's onset beat.
        attack: Envelope attack duration in beats (default: 0.0).
        decay: Envelope decay duration in beats (default: 0.0).
        sustain: Envelope sustain duration in beats (None = natural sample decay, or 0.0 when `release` is set).
        release: Envelope release fade duration in beats (None = natural end).
        sustain_level: Amplitude held during sustain phase (default: 1.0).
        start: Start position as a fraction of the file in [0.0, 1.0] or a time string in seconds/ms (e.g. '0.5s', '1.711s', '500ms'), or an onset callable returning either.
        finish: Finish position as a fraction of the file in [0.0, 1.0] or a time string in seconds/ms (e.g. '1.5s', '500ms'), or an onset callable returning either.
        cutoff: Low-pass filter cutoff (MIDI note < 135, Hz >= 135, '110hz', note name, callable sampled once at the note's onset beat, or breakpoint envelope `[(beat, cutoff), ...]`).
        bus: Optional sub-bus name for stem routing and submixing.
        send: Optional auxiliary bus send level in [0.0, 1.0].
        dynamics: Optional DynamicEnvelope override, or False to bypass active dynamics.
        loop: Sustain past sample end using explicit/per-region bounds, WAV `smpl` loop points, or an automatic zero-crossing crossfade loop, crossfading into the natural release tail when present. `loop=None` (default) means `loop=True`, which loops the decaying tail of an unlooped one-shot; use `loop=False` for piano, plucks, and percussion.
        loop_start: Optional explicit sustain loop start position in seconds of the source sample (overrides per-region and auto-detected loop points when `loop=True` or `loop=None`; cannot be used with `loop=False`; defaults to active slice start when only `loop_end` is given).
        loop_end: Optional explicit sustain loop end position in seconds of the source sample (overrides per-region and auto-detected loop points when `loop=True` or `loop=None`; cannot be used with `loop=False`; defaults to active slice end when only `loop_start` is given).
        loop_crossfade: Equal-power crossfade duration in seconds across sustain loop boundaries (default: 0.065 when loop=True).
        normalize: When `normalize=True`, normalizes each pitch region in `folder` to a common active RMS (`0.35`, `-9.1 dBFS`, peak-capped at `0.95`) while scaling velocity layers (`p < mf < f`) relative to that folder's loudest layer. Normalizes each folder on its own, so an una-corda folder holding only `pp`/`p` ends up louder than the main folder's `f`; use `normalize=False` (default) to keep a library's recorded levels across folders.
        release_folder: Optional directory, `.json` region list, or region list of release samples (`rel<N>`, `<note>_rel`, or note-named files) triggered at note-off when `folder` does not contain release samples directly.
        release_amp: Amplitude multiplier (>= 0.0, typical 0.0..0.3) for note-off release samples before measured level-at-release scaling (default: 0.08; set to 0.0 or None to disable).
        pedal: Optional damper pedal intervals `[(down_beat, up_beat), ...]` in timeline beats (with `down_beat <= up_beat`); holds any note whose key-up falls inside a span until `up_beat` (default: None).
        **extra_params: Additional backend sample parameters.

    Examples:
        >>> sample_instrument("piano/", "C4", velocity="mf", loop=False, release=1.5)
        >>> sample_instrument("piano/", chord("C4", "major"), amp=0.2, velocity="mf", loop=False, release=2.0)
    """
    if not isinstance(normalize, bool):
        raise TypeError(f"normalize must be a bool (True or False), got {normalize!r}")
    if release_folder is not None and not isinstance(release_folder, (str, os.PathLike, list, tuple)):
        raise TypeError(
            f"release_folder must be a path string, .json region list, list of region dicts, or None, got {release_folder!r}"
        )

    pedal_intervals = _validate_pedal_intervals(pedal)

    session = get_session()
    clock = get_current_clock()
    ctx = get_timeline_context()

    b0_pre = clock.logical_beats if clock is not None else 0.0
    att_b_pre = float(attack) if attack > 0 else 0.0
    dec_b_pre = float(decay) if decay > 0 else 0.0
    b_dec_pre = b0_pre + att_b_pre + dec_b_pre
    eff_sustain_pre: Optional[float] = _apply_pedal_sustain(
        b0_pre,
        b_dec_pre,
        float(sustain) if sustain is not None else None,
        release,
        pedal_intervals,
    )
    if eff_sustain_pre is not None or release is not None:
        inst_span_beats: Optional[float] = (
            att_b_pre
            + dec_b_pre
            + (max(0.0, float(eff_sustain_pre)) if eff_sustain_pre is not None else 0.0)
            + (max(0.0, float(release)) if release is not None else 0.0)
        )
    else:
        inst_span_beats = None

    resolved = _resolve_event_params(
        kind="sample",
        target_name=None,
        backend=session.backend,
        clock=clock,
        ctx=ctx,
        session=session,
        amp=amp,
        pan=pan,
        cutoff=cutoff,
        detune_cents=detune_cents,
        rate=rate,
        pitch=pitch,
        start=start,
        finish=finish,
        bus=bus,
        send=send,
        dynamics=dynamics,
        span_beats=inst_span_beats,
        extra_params=extra_params,
        caller_name="sample_instrument()",
        default_amp=0.5,
    )

    inst_map = get_sample_instrument(folder)
    _emit_instrument_mapping_warnings(session, inst_map)
    cur_beat = clock.logical_beats if clock is not None else 0.0
    if release_amp is None:
        rel_amp_val = 0.0
    else:
        raw_rel_amp = release_amp(cur_beat) if callable(release_amp) else release_amp
        if isinstance(raw_rel_amp, bool) or not isinstance(raw_rel_amp, (int, float)):
            raise ValueError(f"release_amp must be a finite number >= 0.0, got {release_amp!r}")
        rel_amp_val = float(raw_rel_amp)
        if not math.isfinite(rel_amp_val) or rel_amp_val < 0.0:
            raise ValueError(f"release_amp must be a finite number >= 0.0, got {release_amp!r}")

    rel_inst_map: Optional[SampleInstrumentMap] = None
    if release_folder is not None:
        rel_inst_map = get_sample_instrument(release_folder)
        _emit_instrument_mapping_warnings(session, rel_inst_map)
    elif inst_map.release_regions:
        rel_inst_map = inst_map

    want_loop = True if loop is None else bool(loop)
    exp_loop_start, exp_loop_end = _resolve_explicit_loop_bounds_raw(
        loop_start,
        loop_end,
        cur_beat,
        caller_name="sample_instrument()",
        loop_enabled=want_loop,
        allow_omit_loop=True,
    )
    has_explicit_loop = (exp_loop_start is not None) or (exp_loop_end is not None)
    if loop_crossfade is not None:
        _resolve_loop_crossfade(loop_crossfade, cur_beat, True)
    if note is None or (isinstance(note, str) and note.strip().lower() in ("r", "rest", ":r", ":rest", "_")):
        return

    vel_raw = velocity(cur_beat) if callable(velocity) else velocity
    bus_amp = float(getattr(ctx, "bus_amp", 1.0)) if (bus is None or bus == ctx.bus_name) else 1.0

    start_time = clock.logical_seconds if clock else 0.0
    fx_id = ctx.active_fx_id(resolved.bus, resolved.send)
    groove = get_current_groove()

    if _is_pitch_sequence(note):
        note_list = list(note)  # type: ignore[arg-type]
    else:
        note_list = [note]

    b0 = clock.logical_beats
    att_b = float(attack) if attack > 0 else 0.0
    dec_b = float(decay) if decay > 0 else 0.0
    b_att = b0 + att_b
    b_dec = b_att + dec_b
    attack_sec = max(0.0, clock.duration_to_seconds(att_b, from_beat=b0)) if att_b > 0 else 0.0
    decay_sec = max(0.0, clock.duration_to_seconds(dec_b, from_beat=b_att)) if dec_b > 0 else 0.0
    eff_sustain: Optional[float] = _apply_pedal_sustain(
        b0,
        b_dec,
        float(sustain) if sustain is not None else None,
        release,
        pedal_intervals,
    )

    if eff_sustain is not None:
        sus_b = max(0.0, float(eff_sustain))
        b_sus = b_dec + sus_b
        sus_sec: Optional[float] = max(0.0, clock.duration_to_seconds(sus_b, from_beat=b_dec))
    elif release is not None:
        b_sus = b_dec
        sus_sec = 0.0
    else:
        b_sus = b_dec
        sus_sec = None

    if release is not None:
        rel_b = max(0.0, float(release))
        rel_sec: Optional[float] = max(0.0, clock.duration_to_seconds(rel_b, from_beat=b_sus))
    else:
        rel_sec = None

    for n in note_list:
        if n is None or (isinstance(n, str) and n.strip().lower() in ("r", "rest", ":r", ":rest", "_")):
            continue
        try:
            pitch_for_seed: Any = (
                note_to_midi(n[0][1])
                if (
                    isinstance(n, (list, tuple))
                    and len(n) > 0
                    and isinstance(n[0], (list, tuple))
                    and len(n[0]) == 2
                )
                else note_to_midi(n)
            )
        except Exception:
            pitch_for_seed = n
        onset_rng = resolved.humanize_rng(pitch=pitch_for_seed, groove=groove)
        note_cent, actual_amp = resolved.apply_humanization(onset_rng, groove)
        sample_amp_env = resolved.scale_amp_env(actual_amp)
        vel_amp = (
            max((v for _, v in sample_amp_env), default=actual_amp)
            if (sample_amp_env is not None and inst_span_beats is not None)
            else actual_amp
        )
        if bus_amp > 0.0:
            note_pre_bus_amp = vel_amp / bus_amp
        else:
            u_vel_amp, u_vel_env = resolved.unscaled_humanized_amp_and_env()
            note_pre_bus_amp = (
                max((v for _, v in u_vel_env), default=u_vel_amp)
                if (u_vel_env is not None and inst_span_beats is not None)
                else u_vel_amp
            )
        norm_vel = normalize_velocity_value(vel_raw, default=note_pre_bus_amp)
        vel_for_select: Any = vel_raw if isinstance(vel_raw, str) else norm_vel
        jit_b = (
            groove.onset_jitter(b0, onset_rng)
            if (groove is not None and groove.jitter > 0.0)
            else 0.0
        )
        note_start_time = (
            compute_onset_time(clock, b0, jit_b) if jit_b != 0.0 else start_time
        )
        rate_semitones = (
            12.0 * math.log2(abs(resolved.rate))
            if (abs(resolved.rate) > 1e-9 and abs(resolved.rate) != 1.0)
            else 0.0
        )
        rate_env: Optional[Tuple[Tuple[float, float], ...]] = None
        rate_env_beats: Optional[Tuple[float, ...]] = None
        if isinstance(n, (list, tuple)):
            def _note_pt_to_midi(_b: float, p_item: Any) -> float:
                if p_item is None or isinstance(p_item, bool):
                    raise ValueError(f"note breakpoint pitch must be a valid note or MIDI number, got {p_item!r}")
                raw_m = note_to_midi(p_item)
                if not math.isfinite(raw_m) or raw_m < 0.0 or raw_m > 127.0:
                    raise ValueError(
                        f"MIDI note {p_item!r} is out of range 0..127 (got {raw_m:g}); "
                        f"if this is a frequency in Hz, use play_hz({p_item!r}) or hz_to_midi({p_item!r})"
                    )
                return float(raw_m)

            midi_pts = _parse_breakpoint_envelope(
                n,
                param_name="note",
                clock=clock,
                from_beat=cur_beat,
                transform=_note_pt_to_midi,
            )
            raw_midi = midi_pts[0][1]
            target_midi = raw_midi + resolved.pitch
            xfade_layers, semitone_shift = inst_map.select_xfade(target_midi, velocity=vel_for_select)
            if len(xfade_layers) >= 2:
                (reg_lo, w_lo), (reg_hi, w_hi) = xfade_layers[0], xfade_layers[1]
                if w_hi > w_lo:
                    region, w_primary = reg_hi, w_hi
                    xfade_region: Optional[SampleRegion] = reg_lo
                    w_secondary = w_lo
                else:
                    region, w_primary = reg_lo, w_lo
                    xfade_region = reg_hi
                    w_secondary = w_hi
            else:
                region, w_primary = xfade_layers[0]
                xfade_region = None
                w_secondary = 0.0
            total_pitch_shift = semitone_shift + note_cent
            sample_buf = get_sample(region.filepath)
            xfade_buf = get_sample(xfade_region.filepath) if xfade_region is not None else None
            actual_start, actual_finish = resolve_slice(None, None, resolved.start, resolved.finish, buf=sample_buf)
            if xfade_buf is not None:
                xfade_start, xfade_finish = resolve_slice(None, None, resolved.start, resolved.finish, buf=xfade_buf)
            else:
                xfade_start, xfade_finish = actual_start, actual_finish
            eff_rate = effective_rate(sample_buf, resolved.rate, total_pitch_shift, None)
            rate_env = tuple(
                (t_sec, eff_rate * (2.0 ** ((m_k - raw_midi) / 12.0)))
                for t_sec, m_k in midi_pts
            )
            rate_env_beats = tuple(float(item[0]) for item in n)
            window_duration = window_seconds(
                sample_buf,
                actual_start,
                actual_finish,
                eff_rate,
                rate_env=rate_env,
            )
            if xfade_buf is not None:
                window_duration = max(
                    window_duration,
                    window_seconds(
                        xfade_buf,
                        xfade_start,
                        xfade_finish,
                        eff_rate,
                        rate_env=rate_env,
                    ),
                )
            detune_semitones = resolved.detune_cents / 100.0
            nom_pitch_shift = semitone_shift + detune_semitones
            nom_eff_rate = (
                effective_rate(sample_buf, resolved.rate, nom_pitch_shift, None)
                if note_cent != detune_semitones
                else eff_rate
            )
            max_pitch_shift = nom_pitch_shift + rate_semitones
            max_shift_rate = nom_eff_rate
            max_shift_midi = target_midi
            for _t_k, m_k in midi_pts:
                cand_shift = (m_k + resolved.pitch - region.root_midi) + detune_semitones + rate_semitones
                if abs(cand_shift) > abs(max_pitch_shift):
                    max_pitch_shift = cand_shift
                    max_shift_rate = nom_eff_rate * (2.0 ** ((m_k - raw_midi) / 12.0))
                    max_shift_midi = m_k + resolved.pitch
        else:
            raw_midi = note_to_midi(n)
            if not math.isfinite(raw_midi) or raw_midi < 0.0 or raw_midi > 127.0:
                raise ValueError(
                    f"MIDI note {n!r} is out of range 0..127 (got {raw_midi:g}); "
                    f"if this is a frequency in Hz, use play_hz({n!r}) or hz_to_midi({n!r})"
                )

            target_midi = raw_midi + resolved.pitch
            xfade_layers, semitone_shift = inst_map.select_xfade(target_midi, velocity=vel_for_select)
            if len(xfade_layers) >= 2:
                (reg_lo, w_lo), (reg_hi, w_hi) = xfade_layers[0], xfade_layers[1]
                if w_hi > w_lo:
                    region, w_primary = reg_hi, w_hi
                    xfade_region = reg_lo
                    w_secondary = w_lo
                else:
                    region, w_primary = reg_lo, w_lo
                    xfade_region = reg_hi
                    w_secondary = w_hi
            else:
                region, w_primary = xfade_layers[0]
                xfade_region = None
                w_secondary = 0.0
            total_pitch_shift = semitone_shift + note_cent

            sample_buf = get_sample(region.filepath)
            xfade_buf = get_sample(xfade_region.filepath) if xfade_region is not None else None
            actual_start, actual_finish = resolve_slice(None, None, resolved.start, resolved.finish, buf=sample_buf)
            if xfade_buf is not None:
                xfade_start, xfade_finish = resolve_slice(None, None, resolved.start, resolved.finish, buf=xfade_buf)
            else:
                xfade_start, xfade_finish = actual_start, actual_finish
            eff_rate = effective_rate(sample_buf, resolved.rate, total_pitch_shift, None)
            window_duration = window_seconds(sample_buf, actual_start, actual_finish, eff_rate)
            if xfade_buf is not None:
                window_duration = max(
                    window_duration,
                    window_seconds(xfade_buf, xfade_start, xfade_finish, eff_rate),
                )
            detune_semitones = resolved.detune_cents / 100.0
            nom_pitch_shift = semitone_shift + detune_semitones
            max_pitch_shift = nom_pitch_shift + rate_semitones
            max_shift_rate = (
                effective_rate(sample_buf, resolved.rate, nom_pitch_shift, None)
                if note_cent != detune_semitones
                else eff_rate
            )
            max_shift_midi = target_midi

        raw_amp = actual_amp
        raw_sample_amp_env = sample_amp_env
        if xfade_region is not None:
            xfade_sample_path: Optional[str] = xfade_region.filepath
            if normalize:
                norm_primary = inst_map.normalization_gain(region)
                norm_secondary = inst_map.normalization_gain(xfade_region)
                xfade_gain_primary = w_primary * norm_primary
                xfade_gain_secondary = w_secondary * norm_secondary
            else:
                xfade_gain_primary = w_primary
                xfade_gain_secondary = w_secondary
        else:
            xfade_sample_path = None
            xfade_gain_primary = 1.0
            xfade_gain_secondary = 0.0
            if normalize:
                norm_gain = inst_map.normalization_gain(region)
                actual_amp = actual_amp * norm_gain
                if sample_amp_env is not None:
                    sample_amp_env = tuple((t, max(0.0, v * norm_gain)) for t, v in sample_amp_env)

        inst_name = inst_map.display_name
        if isinstance(n, str):
            played_label = n
        elif isinstance(n, (list, tuple)):
            played_label = f"{midi_to_note(round(max_shift_midi))} ({max_shift_midi:g})"
        else:
            played_label = f"{midi_to_note(round(target_midi))} ({target_midi:g})"

        if abs(max_pitch_shift) > 3.5 + 1e-6:
            sample_name = os.path.basename(region.filepath)
            root_label = (
                midi_to_note(round(region.root_midi))
                if region.root_midi == int(region.root_midi)
                else f"{midi_to_note(round(region.root_midi))} ({region.root_midi:g})"
            )
            sample_ref_label = "onset sample" if isinstance(n, (list, tuple)) else "nearest sample"
            if abs(max_pitch_shift) > 5.0 + 1e-6:
                shift_msg = (
                    f"sample_instrument({inst_name!r}, {played_label!r}): pitch shift {max_pitch_shift:+.1f} semitones "
                    f"from {sample_ref_label} {sample_name!r} (root {root_label}) plays at {max_shift_rate:.2f}x rate, "
                    f"which warps acoustic formants by >30% and alters timbre and effective sample duration"
                )
            else:
                shift_msg = (
                    f"sample_instrument({inst_name!r}, {played_label!r}): pitch shift {max_pitch_shift:+.1f} semitones "
                    f"from {sample_ref_label} {sample_name!r} (root {root_label}) plays at {max_shift_rate:.2f}x rate, "
                    f"which alters timbre and effective sample duration"
                )
            if session is not None and hasattr(session, "warnings") and shift_msg not in session.warnings:
                session.warnings.append(shift_msg)

        eff_loop_start = exp_loop_start if exp_loop_start is not None else (region.loop_start if want_loop else None)
        eff_loop_end = exp_loop_end if exp_loop_end is not None else (region.loop_end if want_loop else None)
        has_primary_loop = (eff_loop_start is not None) or (eff_loop_end is not None)
        xfade_eff_loop_start = (
            exp_loop_start
            if exp_loop_start is not None
            else (xfade_region.loop_start if (want_loop and xfade_region is not None) else None)
        )
        xfade_eff_loop_end = (
            exp_loop_end
            if exp_loop_end is not None
            else (xfade_region.loop_end if (want_loop and xfade_region is not None) else None)
        )
        has_xfade_loop = (xfade_eff_loop_start is not None) or (xfade_eff_loop_end is not None)

        exp_loop_frames: Optional[Tuple[int, int]] = None
        xfade_exp_loop_frames: Optional[Tuple[int, int]] = None
        if has_explicit_loop and eff_rate <= 0.0:
            raise ValueError(
                f"sample_instrument({inst_name!r}, {played_label!r}): loop_start/loop_end require forward playback (rate > 0), got rate={eff_rate:g}"
            )
        if has_primary_loop and eff_rate > 0.0:
            exp_loop_frames = validate_sample_loop_bounds(
                sample_buf,
                eff_loop_start,
                eff_loop_end,
                start=actual_start,
                finish=actual_finish,
            )
        if has_xfade_loop and xfade_buf is not None and eff_rate > 0.0:
            xfade_exp_loop_frames = validate_sample_loop_bounds(
                xfade_buf,
                xfade_eff_loop_start,
                xfade_eff_loop_end,
                start=xfade_start,
                finish=xfade_finish,
            )

        can_loop = want_loop and eff_rate > 0 and actual_start <= actual_finish
        raw_env_sec = (
            attack_sec
            + decay_sec
            + (sus_sec if sus_sec is not None else 0.0)
            + (rel_sec if rel_sec is not None else 0.0)
        )
        needs_loop = can_loop and (
            has_explicit_loop
            or has_primary_loop
            or has_xfade_loop
            or eff_sustain is not None
            or ((release is not None or attack_sec + decay_sec > 0.0) and raw_env_sec > window_duration)
        )
        s_frame = int(round(actual_start * sample_buf.n_frames))
        f_frame = int(round(actual_finish * sample_buf.n_frames))
        if needs_loop:
            if has_primary_loop and exp_loop_frames is not None:
                loop_info = _build_explicit_loop_info(
                    sample_buf, exp_loop_frames[0], exp_loop_frames[1], f_frame
                )
            elif hasattr(sample_buf, "get_loop_info_for_slice"):
                loop_info = sample_buf.get_loop_info_for_slice(s_frame, f_frame)
            else:
                loop_info = sample_buf.get_loop_info()
                if loop_info is not None:
                    ls, le, _xf, _ht = loop_info
                    if ls < s_frame or le > f_frame:
                        loop_info = None
        else:
            loop_info = None
        use_loop = needs_loop and (loop_info is not None)

        xfade_loop_info: Optional[Tuple[int, int, int, bool]] = None
        if needs_loop and xfade_buf is not None:
            xs_frame = int(round(xfade_start * xfade_buf.n_frames))
            xf_frame = int(round(xfade_finish * xfade_buf.n_frames))
            if has_xfade_loop and xfade_exp_loop_frames is not None:
                xfade_loop_info = _build_explicit_loop_info(
                    xfade_buf, xfade_exp_loop_frames[0], xfade_exp_loop_frames[1], xf_frame
                )
            elif hasattr(xfade_buf, "get_loop_info_for_slice"):
                xfade_loop_info = xfade_buf.get_loop_info_for_slice(xs_frame, xf_frame)
            else:
                xfade_loop_info = xfade_buf.get_loop_info()
                if xfade_loop_info is not None:
                    xls, xle, _xxf, _xht = xfade_loop_info
                    if xls < xs_frame or xle > xf_frame:
                        xfade_loop_info = None
        xfade_use_loop = needs_loop and (xfade_loop_info is not None)

        note_rel_sec = rel_sec
        if use_loop and eff_sustain is not None and release is None and loop_info is not None:
            _, le, _, has_tail = loop_info
            if has_tail and sample_buf.sample_rate > 0 and abs(eff_rate) > 1e-9:
                tail_end_frame = min(sample_buf.n_frames, actual_finish * sample_buf.n_frames)
                note_rel_sec = max(0.02, ((tail_end_frame - le) / float(sample_buf.sample_rate)) / abs(eff_rate))
            else:
                note_rel_sec = 0.05

        env_sec = (
            attack_sec
            + decay_sec
            + (sus_sec if sus_sec is not None else 0.0)
            + (note_rel_sec if note_rel_sec is not None else 0.0)
        )
        has_explicit_env = (
            eff_sustain is not None or release is not None or attack_sec + decay_sec > 0.0
        )
        overrun_note_label = (
            n
            if isinstance(n, str)
            else (
                midi_to_note(round(raw_midi))
                if isinstance(n, (list, tuple))
                else f"{midi_to_note(round(raw_midi))} ({n:g})"
            )
        )
        overrun_sample_name = os.path.basename(region.filepath)
        if use_loop and (
            eff_sustain is not None
            or ((release is not None or attack_sec + decay_sec > 0.0) and env_sec > window_duration)
        ):
            duration = env_sec
        else:
            duration = event_duration(window_duration, attack_sec, decay_sec, sus_sec, note_rel_sec)

        u_amp: float = 0.0
        u_env: Optional[Tuple[Tuple[float, float], ...]] = None
        if resolved.bus_amp_scale == 0.0:
            u_amp, u_env = resolved.unscaled_humanized_amp_and_env()

        release_sample_path: Optional[str] = None
        release_sample_gain: float = 0.0
        unscaled_release_sample_gain: float = 0.0
        release_sample_rate: Optional[float] = None
        rel_dur_sec: float = 0.0
        rel_norm_gain: float = 1.0
        if rel_inst_map is not None and rel_amp_val > 0.0 and (sus_sec is not None or note_rel_sec is not None):
            if rel_inst_map.sorted_release_notes:
                rel_sel = rel_inst_map.select_release(target_midi, velocity=vel_for_select)
            else:
                rel_sel = rel_inst_map.select(target_midi, velocity=vel_for_select)
            if rel_sel is not None:
                rel_reg, rel_semitone_shift = rel_sel
                rel_buf = get_sample(rel_reg.filepath)
                rel_eff_rate = effective_rate(rel_buf, resolved.rate, rel_semitone_shift + note_cent, None)
                rel_norm_gain = rel_inst_map.normalization_gain(rel_reg) if normalize else 1.0
                release_sample_path = rel_reg.filepath
                release_sample_rate = rel_eff_rate
                release_sample_gain = _compute_release_sample_gain(
                    rel_amp_val,
                    raw_amp,
                    sustain_level,
                    attack_sec,
                    decay_sec,
                    sus_sec,
                    raw_sample_amp_env,
                    rel_norm_gain,
                    sample_buf=sample_buf,
                    eff_rate=eff_rate,
                    rate_env=rate_env,
                    start=actual_start,
                    finish=actual_finish,
                    use_loop=use_loop,
                    loop_info=loop_info,
                    xfade_buf=xfade_buf,
                    xfade_gain_primary=xfade_gain_primary,
                    xfade_gain_secondary=xfade_gain_secondary,
                    xfade_use_loop=xfade_use_loop,
                    xfade_loop_info=xfade_loop_info,
                    xfade_start=xfade_start,
                    xfade_finish=xfade_finish,
                )
                if resolved.bus_amp_scale == 0.0:
                    unscaled_release_sample_gain = _compute_release_sample_gain(
                        rel_amp_val,
                        u_amp,
                        sustain_level,
                        attack_sec,
                        decay_sec,
                        sus_sec,
                        u_env,
                        rel_norm_gain,
                        sample_buf=sample_buf,
                        eff_rate=eff_rate,
                        rate_env=rate_env,
                        start=actual_start,
                        finish=actual_finish,
                        use_loop=use_loop,
                        loop_info=loop_info,
                        xfade_buf=xfade_buf,
                        xfade_gain_primary=xfade_gain_primary,
                        xfade_gain_secondary=xfade_gain_secondary,
                        xfade_use_loop=xfade_use_loop,
                        xfade_loop_info=xfade_loop_info,
                        xfade_start=xfade_start,
                        xfade_finish=xfade_finish,
                    )
                rel_dur_sec = rel_buf.duration / max(1e-9, abs(rel_eff_rate))
                eff_rel_gain = unscaled_release_sample_gain if resolved.bus_amp_scale == 0.0 else release_sample_gain
                if eff_rel_gain > 1e-9:
                    hold_sec = attack_sec + decay_sec + (sus_sec if sus_sec is not None else 0.0)
                    duration = max(duration, hold_sec + rel_dur_sec)

        played_midi = float(target_midi + detune_semitones + rate_semitones)
        xf_sec = _resolve_loop_crossfade(loop_crossfade, b0, use_loop or want_loop)

        is_scalar_amp = not isinstance(
            amp if amp is not None else (ctx.automations or {}).get("amp"),
            (list, tuple),
        )
        if inst_span_beats is None and is_scalar_amp:
            env_to_check = u_env if resolved.bus_amp_scale == 0.0 else sample_amp_env
            if env_to_check is not None:
                v0_env = env_to_check[0][1]
                is_flat_dur = True
                for t_pt, v_pt in env_to_check:
                    if abs(v_pt - v0_env) > 1e-9:
                        is_flat_dur = False
                        break
                    if t_pt >= duration - 1e-9:
                        break
                if is_flat_dur:
                    sample_amp_env = None
                    if resolved.bus_amp_scale == 0.0:
                        u_env = None
        if sample_amp_env is not None and raw_sample_amp_env:
            if is_scalar_amp:
                raw_amp = _peak_amp_env_in_window(raw_sample_amp_env, duration, raw_amp)
            else:
                raw_amp = max(
                    (max(0.0, float(v)) for _, v in raw_sample_amp_env if math.isfinite(float(v))),
                    default=raw_amp,
                )

        event = SampleEvent(
            sample_path=region.filepath,
            start_time=note_start_time,
            amp=actual_amp,
            pan=resolved.pan,
            rate=eff_rate,
            start=actual_start,
            finish=actual_finish,
            attack=attack_sec,
            decay=decay_sec,
            sustain=sus_sec,
            release=note_rel_sec,
            sustain_level=sustain_level,
            cutoff=resolved.cutoff,
            duration=duration,
            extra_params=dict(resolved.evaluated_extra),
            fx_id=fx_id,
            source=ctx.source_name,
            bus=resolved.bus,
            send=resolved.send,
            loop=use_loop,
            loop_start=eff_loop_start if use_loop else None,
            loop_end=eff_loop_end if use_loop else None,
            loop_crossfade=xf_sec,
            amp_env=sample_amp_env,
            pan_env=resolved.pan_env,
            cutoff_env=resolved.cutoff_env,
            rate_env=rate_env,
            midi_pitch=played_midi,
            instrument=inst_map.display_name,
            raw_amp=raw_amp,
            insert_bus=resolved.insert_bus,
            send_bus=resolved.send_bus,
            xfade_sample_path=xfade_sample_path,
            xfade_gain_primary=xfade_gain_primary,
            xfade_gain_secondary=xfade_gain_secondary,
            xfade_start=xfade_start if xfade_buf is not None else None,
            xfade_finish=xfade_finish if xfade_buf is not None else None,
            xfade_loop_start=xfade_eff_loop_start if xfade_use_loop else None,
            xfade_loop_end=xfade_eff_loop_end if xfade_use_loop else None,
            release_sample_path=release_sample_path,
            release_sample_gain=release_sample_gain,
            release_sample_rate=release_sample_rate,
            humanize_cents=resolved._humanize_cents,
        )
        event._bus_amp_scale = resolved.bus_amp_scale  # type: ignore[attr-defined]
        if resolved.bus_amp_scale == 0.0:
            u_arg = u_amp
            if u_env:
                if is_scalar_amp:
                    u_arg = _peak_amp_env_in_window(u_env, duration, u_arg)
                else:
                    u_arg = max(
                        (max(0.0, float(v)) for _, v in u_env if math.isfinite(float(v))),
                        default=u_arg,
                    )
            inst_ng_u = inst_map.normalization_gain(region) if (normalize and xfade_region is None) else 1.0
            event._unscaled_amp = u_amp * inst_ng_u  # type: ignore[attr-defined]
            event._unscaled_amp_env = (  # type: ignore[attr-defined]
                tuple((t, max(0.0, v * inst_ng_u)) for t, v in u_env)
                if u_env is not None
                else None
            )
            event._unscaled_amp_arg = u_arg  # type: ignore[attr-defined]
            event._unscaled_release_sample_gain = unscaled_release_sample_gain  # type: ignore[attr-defined]
        event._per_region_loop = (not has_explicit_loop) and (has_primary_loop or has_xfade_loop)  # type: ignore[attr-defined]
        inst_caller_label = f"sample_instrument({inst_name!r}, {played_label!r})"
        inst_dedup_key = f"sample_instrument:{os.path.abspath(region.filepath)}"
        xfade_dedup_key = (
            f"sample_instrument:{os.path.abspath(xfade_region.filepath)}"
            if xfade_region is not None
            else None
        )
        _update_loop_warning(session, event, sample_buf, inst_caller_label, inst_dedup_key)
        if xfade_buf is not None and xfade_dedup_key is not None:
            _update_loop_warning(session, event, xfade_buf, inst_caller_label, xfade_dedup_key, is_xfade=True)
        _update_overrun_warning(
            session,
            event,
            sample_buf,
            xfade_buf,
            window_duration,
            env_sec,
            has_explicit_env,
            overrun_note_label,
            overrun_sample_name,
        )
        gate_beats = att_b + dec_b + (max(0.0, float(eff_sustain)) if eff_sustain is not None else 0.0)
        event._clock = clock  # type: ignore[attr-defined]
        event._onset_beat = float(b0)  # type: ignore[attr-defined]
        event._gate_end_beat = float(b0 + gate_beats)  # type: ignore[attr-defined]
        if clock is not None and not getattr(clock, "_is_conductor", False) and hasattr(session, "_retimed_callbacks"):
            env_beats_map = dict(resolved.env_beats)
            if rate_env_beats is not None:
                env_beats_map["rate_env"] = rate_env_beats

            def _retime_inst_sample(
                ev: SampleEvent = event,
                clk: Any = clock,
                onset_b: float = float(b0),
                j_b: float = float(jit_b),
                s_buf: SampleBuffer = sample_buf,
                x_buf: Optional[SampleBuffer] = xfade_buf,
                er: float = eff_rate,
                w_dur: float = window_duration,
                a_start: float = actual_start,
                a_finish: float = actual_finish,
                xf_start: float = xfade_start,
                xf_finish: float = xfade_finish,
                a_b: float = att_b,
                d_b: float = dec_b,
                s_raw: Optional[float] = float(eff_sustain) if eff_sustain is not None else None,
                r_raw: Optional[float] = float(release) if release is not None else None,
                c_loop: bool = can_loop,
                has_exp_l: bool = has_explicit_loop or has_primary_loop or has_xfade_loop,
                l_info: Any = loop_info,
                xf_l_info: Any = xfade_loop_info,
                xf_gp: float = xfade_gain_primary,
                xf_gs: float = xfade_gain_secondary,
                eb_map: Dict[str, Tuple[float, ...]] = env_beats_map,
                c_label: str = inst_caller_label,
                d_key: str = inst_dedup_key,
                x_d_key: Optional[str] = xfade_dedup_key,
                o_note_label: str = overrun_note_label,
                o_sample_name: str = overrun_sample_name,
                rel_amp_v: float = rel_amp_val,
                raw_a_v: float = raw_amp,
                u_raw_a_v: float = u_amp,
                sus_lvl_v: float = float(sustain_level),
                rel_ng: float = rel_norm_gain,
                rel_d_sec: float = rel_dur_sec,
                norm_flag: bool = normalize,
                inst_norm_g: float = inst_map.normalization_gain(region) if (normalize and xfade_region is None) else 1.0,
                is_scalar_amp_v: bool = is_scalar_amp,
            ) -> None:
                onset_b = float(getattr(ev, "_onset_beat", onset_b))
                ev._gate_end_beat = float(onset_b + a_b + d_b + (max(0.0, s_raw) if s_raw is not None else 0.0))  # type: ignore[attr-defined]
                ev.start_time = compute_onset_time(clk, onset_b, j_b)
                for attr, beats_tuple in eb_map.items():
                    cur_e = getattr(ev, attr, None)
                    if cur_e is not None:
                        setattr(
                            ev,
                            attr,
                            tuple(
                                (max(0.0, clk.duration_to_seconds(b_off, from_beat=onset_b)) if b_off > 0.0 else 0.0, val)
                                for b_off, (_, val) in zip(beats_tuple, cur_e)
                            ),
                        )
                    if attr == "amp_env":
                        cur_ue = getattr(ev, "_unscaled_amp_env", None)
                        if cur_ue is not None:
                            ev._unscaled_amp_env = tuple(  # type: ignore[attr-defined]
                                (max(0.0, clk.duration_to_seconds(b_off, from_beat=onset_b)) if b_off > 0.0 else 0.0, val)
                                for b_off, (_, val) in zip(beats_tuple, cur_ue)
                            )
                cur_w_dur = w_dur
                if ev.rate_env:
                    cur_w_dur = window_seconds(s_buf, a_start, a_finish, er, rate_env=ev.rate_env)
                    if x_buf is not None:
                        cur_w_dur = max(
                            cur_w_dur,
                            window_seconds(x_buf, xf_start, xf_finish, er, rate_env=ev.rate_env),
                        )
                b_a = onset_b + a_b
                b_d = b_a + d_b
                a_s = max(0.0, clk.duration_to_seconds(a_b, from_beat=onset_b)) if a_b > 0 else 0.0
                d_s = max(0.0, clk.duration_to_seconds(d_b, from_beat=b_a)) if d_b > 0 else 0.0
                if s_raw is not None:
                    sb_val = max(0.0, s_raw)
                    b_s = b_d + sb_val
                    s_s: Optional[float] = max(0.0, clk.duration_to_seconds(sb_val, from_beat=b_d))
                elif r_raw is not None:
                    b_s = b_d
                    s_s = 0.0
                else:
                    b_s = b_d
                    s_s = None
                if r_raw is not None:
                    rb_val = max(0.0, r_raw)
                    r_s: Optional[float] = max(0.0, clk.duration_to_seconds(rb_val, from_beat=b_s))
                else:
                    r_s = None
                raw_e_sec = a_s + d_s + (s_s if s_s is not None else 0.0) + (r_s if r_s is not None else 0.0)
                need_l = c_loop and (
                    has_exp_l
                    or s_raw is not None
                    or ((r_raw is not None or a_s + d_s > 0.0) and raw_e_sec > cur_w_dur)
                )
                cur_l_info = l_info
                if need_l and cur_l_info is None:
                    s_fr = int(round(a_start * s_buf.n_frames))
                    f_fr = int(round(a_finish * s_buf.n_frames))
                    if hasattr(s_buf, "get_loop_info_for_slice"):
                        cur_l_info = s_buf.get_loop_info_for_slice(s_fr, f_fr)
                    else:
                        cur_l_info = s_buf.get_loop_info()
                        if cur_l_info is not None:
                            ls_pt, le_pt_chk, _, _ = cur_l_info
                            if ls_pt < s_fr or le_pt_chk > f_fr:
                                cur_l_info = None
                u_loop = need_l and (cur_l_info is not None)
                ev.loop = u_loop
                if u_loop and s_raw is not None and r_raw is None and cur_l_info is not None:
                    _, le_pt, _, has_t = cur_l_info
                    if has_t and s_buf.sample_rate > 0 and abs(er) > 1e-9:
                        t_end_frame = min(s_buf.n_frames, a_finish * s_buf.n_frames)
                        r_s = max(0.02, ((t_end_frame - le_pt) / float(s_buf.sample_rate)) / abs(er))
                    else:
                        r_s = 0.05
                ev.attack = a_s
                ev.decay = d_s
                ev.sustain = s_s
                ev.release = r_s
                e_sec = a_s + d_s + (s_s if s_s is not None else 0.0) + (r_s if r_s is not None else 0.0)
                if u_loop and (s_raw is not None or ((r_raw is not None or a_s + d_s > 0.0) and e_sec > cur_w_dur)):
                    ev.duration = e_sec
                else:
                    ev.duration = event_duration(cur_w_dur, a_s, d_s, s_s, r_s)
                if ev.release_sample_path is not None and (s_s is not None or r_s is not None):
                    retimed_raw_env: Optional[Sequence[Tuple[float, float]]] = ev.amp_env
                    if retimed_raw_env is not None and norm_flag and inst_norm_g > 1e-12 and inst_norm_g != 1.0:
                        retimed_raw_env = tuple((t_pt, v_pt / inst_norm_g) for t_pt, v_pt in retimed_raw_env)
                    cur_xf_l_info = xf_l_info
                    if need_l and x_buf is not None and cur_xf_l_info is None:
                        xs_fr = int(round(xf_start * x_buf.n_frames))
                        xf_fr = int(round(xf_finish * x_buf.n_frames))
                        if hasattr(x_buf, "get_loop_info_for_slice"):
                            cur_xf_l_info = x_buf.get_loop_info_for_slice(xs_fr, xf_fr)
                        else:
                            cur_xf_l_info = x_buf.get_loop_info()
                            if cur_xf_l_info is not None:
                                xls_pt, xle_pt_chk, _, _ = cur_xf_l_info
                                if xls_pt < xs_fr or xle_pt_chk > xf_fr:
                                    cur_xf_l_info = None
                    xf_u_loop = need_l and (cur_xf_l_info is not None)
                    ev.release_sample_gain = _compute_release_sample_gain(
                        rel_amp_v,
                        raw_a_v,
                        sus_lvl_v,
                        a_s,
                        d_s,
                        s_s,
                        retimed_raw_env,
                        rel_ng,
                        sample_buf=s_buf,
                        eff_rate=er,
                        rate_env=ev.rate_env,
                        start=a_start,
                        finish=a_finish,
                        use_loop=u_loop,
                        loop_info=cur_l_info,
                        xfade_buf=x_buf,
                        xfade_gain_primary=xf_gp,
                        xfade_gain_secondary=xf_gs,
                        xfade_use_loop=xf_u_loop,
                        xfade_loop_info=cur_xf_l_info,
                        xfade_start=xf_start,
                        xfade_finish=xf_finish,
                    )
                    if getattr(ev, "_bus_amp_scale", 1.0) == 0.0:
                        retimed_u_rel_env: Optional[Sequence[Tuple[float, float]]] = getattr(
                            ev, "_unscaled_amp_env", None
                        )
                        if (
                            retimed_u_rel_env is not None
                            and norm_flag
                            and inst_norm_g > 1e-12
                            and inst_norm_g != 1.0
                        ):
                            retimed_u_rel_env = tuple(
                                (t_pt, v_pt / inst_norm_g) for t_pt, v_pt in retimed_u_rel_env
                            )
                        ev._unscaled_release_sample_gain = _compute_release_sample_gain(  # type: ignore[attr-defined]
                            rel_amp_v,
                            u_raw_a_v,
                            sus_lvl_v,
                            a_s,
                            d_s,
                            s_s,
                            retimed_u_rel_env,
                            rel_ng,
                            sample_buf=s_buf,
                            eff_rate=er,
                            rate_env=ev.rate_env,
                            start=a_start,
                            finish=a_finish,
                            use_loop=u_loop,
                            loop_info=cur_l_info,
                            xfade_buf=x_buf,
                            xfade_gain_primary=xf_gp,
                            xfade_gain_secondary=xf_gs,
                            xfade_use_loop=xf_u_loop,
                            xfade_loop_info=cur_xf_l_info,
                            xfade_start=xf_start,
                            xfade_finish=xf_finish,
                        )
                    eff_rel_gain = (
                        float(getattr(ev, "_unscaled_release_sample_gain", 0.0) or 0.0)
                        if getattr(ev, "_bus_amp_scale", 1.0) == 0.0
                        else float(ev.release_sample_gain)
                    )
                    if eff_rel_gain > 1e-9:
                        hold_s = a_s + d_s + (s_s if s_s is not None else 0.0)
                        ev.duration = max(ev.duration, hold_s + rel_d_sec)
                if is_scalar_amp_v and ev.duration is not None:
                    if ev.amp_env:
                        retimed_raw_amp_env: Sequence[Tuple[float, float]] = ev.amp_env
                        if norm_flag and inst_norm_g > 1e-12 and inst_norm_g != 1.0:
                            retimed_raw_amp_env = tuple(
                                (t_pt, v_pt / inst_norm_g) for t_pt, v_pt in retimed_raw_amp_env
                            )
                        ev.raw_amp = _peak_amp_env_in_window(retimed_raw_amp_env, ev.duration, ev.raw_amp)
                    cur_ue2 = getattr(ev, "_unscaled_amp_env", None)
                    if cur_ue2 is not None:
                        retimed_u_amp_env: Sequence[Tuple[float, float]] = cur_ue2
                        if norm_flag and inst_norm_g > 1e-12 and inst_norm_g != 1.0:
                            retimed_u_amp_env = tuple(
                                (t_pt, v_pt / inst_norm_g) for t_pt, v_pt in retimed_u_amp_env
                            )
                        ev._unscaled_amp_arg = _peak_amp_env_in_window(  # type: ignore[attr-defined]
                            retimed_u_amp_env, ev.duration, float(getattr(ev, "_unscaled_amp_arg", 0.0))
                        )
                _update_loop_warning(session, ev, s_buf, c_label, d_key)
                if x_buf is not None and x_d_key is not None:
                    _update_loop_warning(session, ev, x_buf, c_label, x_d_key, is_xfade=True)
                _update_overrun_warning(
                    session,
                    ev,
                    s_buf,
                    x_buf,
                    cur_w_dur,
                    e_sec,
                    s_raw is not None or r_raw is not None or a_s + d_s > 0.0,
                    o_note_label,
                    o_sample_name,
                )
                session.backend.retime_event(ev)

            session._retimed_callbacks.append(_retime_inst_sample)
        session.backend.schedule_sample(event)
