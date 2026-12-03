"""Note and synth operations: play, play_hz, midi playback, dynamics, and theory re-exports."""

import contextlib
from contextlib import contextmanager
from dataclasses import replace
import math
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import warnings

from monochord.backend.base import AudioBackend, NoteEvent
from monochord.core.dynamics import DynamicEnvelope, _warn_if_past, crescendo, decrescendo
from monochord.core.midi import (
    MidiFile,
    MidiNote,
    MidiTrack,
    _lookup_dry_run_midi,
    _read_midi_impl,
    read_midi,
    summarize_midi_cc,
    format_cc_summary,
)
from monochord.core.notes import (
    _strip_colon,
    hz_to_midi,
    midi_to_hz,
    midi_to_note,
    note_to_hz,
    note_to_midi,
    transpose,
    invert,
    retrograde,
    chord as get_chord,
    scale as get_scale,
    ToneRow,
)
from monochord.core.samples import get_active_project_path
from monochord.dsl.context import (
    get_timeline_context,
    pop_timeline_context,
    push_timeline_context,
    set_timeline_context,
)
from monochord.dsl.params import (
    _is_breakpoint_envelope,
    _parse_breakpoint_envelope,
    _resolve_event_params,
    compute_onset_time,
)
from monochord.dsl.threads import _is_in_thread, _rng, get_session
from monochord.dsl.time import (
    _calc_envelope_seconds,
    get_current_clock,
    get_current_groove,
    sleep,
)
from monochord.project import Project


def use_backend(
    name_or_backend: Union[str, AudioBackend], **kwargs: Any
) -> AudioBackend:
    """Selects the active audio backend ('native' or an AudioBackend instance).

    Examples:
        >>> use_backend("native")
    """
    return get_session().use_backend(name_or_backend, **kwargs)


def use_synth(synth_name: str) -> None:
    """Selects the active synthesizer.

    Available native synths:
    - 'beep' / 'sine': Pure warm sine wave
    - 'saw': Rich harmonic sawtooth
    - 'square': Hollow vintage 8-bit square wave
    - 'tri': Smooth mellow triangle wave
    - 'dsaw' / 'prophet': Dual detuned saws for wide pads and leads
    - 'fm': 2-operator frequency modulation
    - 'pluck': Karplus-Strong plucked string
    - 'formant': Vocal vowel formant synthesizer
    - 'additive' / 'modal': Additive and modal synthesis (`partials`, `inharmonicity`, `partial_decay`)
    - 'piano': Stiff-string modal acoustic piano (`brightness`)
    - 'noise': White noise for percussion

    Example:
        >>> use_synth('saw')
    """
    session = get_session()
    session.backend.resolve_synth(synth_name)  # fail fast on synths this backend can't play
    name = _strip_colon(synth_name)
    curr = get_timeline_context()
    set_timeline_context(replace(curr, synth=name))
    if not _is_in_thread():
        session.current_synth = name


def get_current_synth() -> str:
    """Returns the name of the currently active synth."""
    return get_timeline_context().synth


def get_current_dynamics() -> Optional[DynamicEnvelope]:
    """Returns the active DynamicEnvelope in thread-local storage or session."""
    return get_timeline_context().dynamics


def use_dynamics(
    points_or_env: Optional[
        Union[DynamicEnvelope, Sequence[Tuple[float, float]]]
    ] = None,
    curve: str = "cosine",
    **kwargs: Any,
) -> Optional[DynamicEnvelope]:
    """Sets the active dynamic envelope globally in the current thread or session. Call `use_dynamics([...])` before `@in_thread` definitions so spawned threads inherit the envelope (threads defined before the call have already scheduled their events and are unaffected).

    Args:
        points_or_env: DynamicEnvelope instance or sequence of (beat, amp) control points. Passing None clears it.
        curve: Interpolation curve ('cosine', 'linear', 'step', 'ease_in', 'ease_out', 'ease_in_out', 'smooth').
        **kwargs: Additional options passed to DynamicEnvelope.

    Returns:
        The activated DynamicEnvelope instance, or None if cleared.

    Example:
        >>> use_dynamics([(0, 0.15), (32, 0.27)], curve="ease_in_out")
        >>> use_dynamics(None)  # clear active dynamics
    """
    clock = get_current_clock()
    cur_beat = clock.logical_beats if clock is not None else 0.0
    if points_or_env is None:
        dyn = None
    elif isinstance(points_or_env, DynamicEnvelope):
        dyn = points_or_env
    elif hasattr(points_or_env, "to_envelope"):
        dyn = points_or_env.to_envelope(cur_beat)
    else:
        dyn = DynamicEnvelope(points_or_env, curve=curve, **kwargs)

    if dyn is not None and getattr(dyn, "_first_eval_beat", None) is None:
        _warn_if_past(dyn, cur_beat, get_session())

    curr = get_timeline_context()
    set_timeline_context(replace(curr, dynamics=dyn))
    if not _is_in_thread():
        get_session().default_dynamics = dyn
    return dyn


class dynamics(contextlib.ContextDecorator):
    """Context manager and decorator for applying a block-relative dynamic envelope to a musical block. Breakpoint beats `(beat, amp)` are relative to the start of the `with dynamics(...):` block, and note `amp` / `Voice(amp=...)` compose by multiplication (`accent × envelope`). Scoped to the current thread and child `@in_thread` voices defined inside the `with` block; threads defined before the block have already scheduled their events and are unaffected. To reach every thread, wrap the `@in_thread` definitions inside `with dynamics([...]):` (or `with bus("mix", amp=[...]):`), call `use_dynamics([...])` before defining the threads, or place `with dynamics([...]):` inside each thread.

    Args:
        points_or_env: DynamicEnvelope instance or sequence of block-relative (beat, amp) control points.
        curve: Interpolation curve ('cosine', 'linear', 'step', 'ease_in', 'ease_out', 'ease_in_out', 'smooth').
        **kwargs: Additional options passed to DynamicEnvelope.

    Examples:
        >>> with dynamics([(0, 0.15), (16, 0.35)], curve="ease_in_out"):
        ...     play("C4")
    """

    def __init__(
        self,
        points_or_env: Union[DynamicEnvelope, Sequence[Tuple[float, float]]],
        curve: str = "cosine",
        **kwargs: Any,
    ):
        if isinstance(points_or_env, DynamicEnvelope):
            self.envelope = points_or_env
        elif hasattr(points_or_env, "to_envelope"):
            self.envelope = points_or_env.to_envelope(0.0)
        else:
            self.envelope = DynamicEnvelope(points_or_env, curve=curve, **kwargs)

    def __enter__(self) -> DynamicEnvelope:
        clock = get_current_clock()
        start_b = clock.logical_beats if clock is not None else 0.0
        if start_b > 0.0:
            active_env = self.envelope.shifted(start_b)
        else:
            active_env = self.envelope
            active_env._first_eval_beat = None
            active_env._warned_past = False
        curr = get_timeline_context()
        push_timeline_context(replace(curr, dynamics=active_env))
        return active_env

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        pop_timeline_context()
        return False






def _is_rest_token(val: Any) -> bool:
    """Returns True if `val` is a silent rest token (`None`, `'r'`, `':r'`, `'rest'`, `':rest'`, `'_'`)."""
    if val is None:
        return True
    if isinstance(val, str):
        return _strip_colon(val).strip().lower() in ("r", "rest", "_")
    return False


def _is_pitch_sequence(val: Any) -> bool:
    """Returns True if val is a sequence/collection of pitches or a chord of breakpoint envelopes."""
    if _is_breakpoint_envelope(val):
        return False
    if isinstance(val, (list, tuple)):
        if len(val) == 0:
            return False
        first = val[0]
        if isinstance(first, (list, tuple)):
            return len(first) == 0 or isinstance(first[0], (list, tuple))
        return True
    if isinstance(val, ToneRow):
        return True
    return isinstance(val, Sequence) and not isinstance(val, (str, bytes))


def play(
    note: Union[int, float, str, Sequence[Any]],
    amp: Optional[Union[float, Callable[[float], float], Sequence[Tuple[float, float]]]] = None,
    pan: Optional[Union[float, Callable[[float], float], Sequence[Tuple[float, float]]]] = None,
    attack: float = 0.0,
    decay: float = 0.0,
    sustain: float = 0.0,
    release: float = 1.0,
    sustain_level: float = 1.0,
    cutoff: Optional[Union[float, str, Callable[[float], Any], Sequence[Tuple[float, Union[float, str]]]]] = None,
    cutoff_peak: Optional[Union[float, str, Callable[[float], Any]]] = None,
    cutoff_decay: Union[float, Callable[[float], float]] = 0.5,
    res: Union[float, Callable[[float], float]] = 0.0,
    detune_cents: Union[float, Callable[[float], float]] = 0.0,
    synth: Optional[str] = None,
    slide: Optional[Union[float, str]] = None,
    slide_dur: float = 0.0,
    target_note: Optional[Union[int, float, str, Sequence[Union[int, float, str]]]] = None,
    bus: Optional[str] = None,
    send: Optional[Union[float, Callable[[float], float]]] = None,
    vibrato_rate: Optional[Union[float, Callable[[float], float]]] = None,
    vibrato_depth: Optional[Union[float, Callable[[float], float]]] = None,
    vibrato_delay: Optional[Union[float, Callable[[float], float]]] = None,
    vibrato_onset: Optional[Union[float, Callable[[float], float]]] = None,
    amp_scale: float = 1.0,
    dynamics: Optional[Union[DynamicEnvelope, bool]] = None,
    **extra_params: Any,
) -> None:
    """Plays a note or a chord at the current musical timeline position. Callable parameters (`amp`, `pan`, `cutoff`, `detune_cents`, etc.) are evaluated at the note's onset beat; a breakpoint list `[(beat, value), ...]` on `note`, `amp`, `pan`, `cutoff`, or `vowel` moves during the note.

    Follows Sonic Pi's envelope model. `attack`, `decay`, `sustain` and `release`
    are durations in beats (converted to seconds through the active tempo map (or current BPM));
    `sustain_level` is the amplitude held during the sustain stage.

    Note on dynamics: Inside `dynamics()` / `crescendo()` blocks, `amp` acts as an
    accent multiplier against the active envelope (`effective_amp = accent * envelope_amp`).
    Pass `dynamics=False` to bypass active dynamics for this note.

    Note on moving parameters vs callables: A breakpoint list `[(beat, value), ...]`
    passed to `note`, `amp`, `pan`, `cutoff`, or `vowel` (for `synth='formant'`) moves
    continuously during the note (with `beat` relative to the note's onset beat).
    Callables (e.g. `lambda b: ...`) are sampled once at the note's onset beat.

    Args:
        note: Single note ('C4', ':eb3', 60, 60.5), a breakpoint envelope `[(beat, pitch), ...]`, or a list/tuple for polyphonic chords (including chords of breakpoint envelopes).
        amp: Amplitude / volume (0.0 to 1.0+), a breakpoint envelope `[(beat, amp), ...]` that moves during the note, or a callable sampled once at the note's onset beat.
        pan: Stereo position (-1.0 hard left to 1.0 hard right), a breakpoint envelope `[(beat, pan), ...]` that moves during the note, or a callable sampled once at the note's onset beat.
        attack: Time to rise to full amplitude, in beats (minimum 3 ms anti-click micro-taper).
        decay: Time to fall from full amplitude to `sustain_level`, in beats.
        sustain: Time held at `sustain_level`, in beats.
        release: Time to fade to silence, in beats (minimum 3 ms anti-click micro-taper; 0.006 s minimum total note duration).
        sustain_level: Amplitude during the sustain stage (0.0 to 1.0).
        cutoff: Low-pass filter cutoff (note name like "C4", MIDI note number < 135 so `cutoff=110` means MIDI 110 ≈ 4.7 kHz not 110 Hz, Hz >= 135, or `"110hz"` / `"2.5khz"`), a breakpoint envelope `[(beat, cutoff), ...]` that moves during the note, or a callable sampled once at the note's onset beat.
        cutoff_peak: Starting low-pass cutoff at note onset, decaying to `cutoff` over `cutoff_decay` beats (same units as `cutoff`).
        cutoff_decay: Filter envelope decay time from `cutoff_peak` to `cutoff`, in beats (default 0.5).
        res: Filter resonance in [0.0, 1.0) (default 0.0; uses a 2-pole resonant SVF when > 0.0 or when `cutoff_peak` is set).
        detune_cents: Microtonal detuning offset in cents (100 cents = 1 semitone), or callable evaluated at the note's onset beat.
        synth: Synth to use for this note (overrides active synth).
        slide: Frequency slide in semitones (e.g. -24 or "+12") or numeric offset.
        slide_dur: Duration of the pitch slide in beats (default 0.0, slides over the full note if target specified).
        target_note: Destination pitch ('C2', 48) for portamento or pitch drop.
        bus: Optional sub-bus name for stem routing and submixing.
        vibrato_rate: Continuous vibrato modulation frequency in Hz (e.g. 5.5).
        vibrato_depth: Continuous vibrato depth in semitones (e.g. 0.35).
        vibrato_delay: Delay before vibrato starts, in beats (default 0.0).
        vibrato_onset: Fade-in ramp time for vibrato after delay, in beats (default 0.0).
        **extra_params: Synth-specific parameters (pulse_width, detune, mod_index, mod_ratio, mod_index_peak, mod_decay, damp, pluck_decay in seconds, vowel or breakpoint list `vowel=[(beat, v), ...]`, target_vowel, vowel_dur, partials, ratios, inharmonicity, partial_decay, brightness, noise, noise_cutoff, body). On `synth='additive'`, `inharmonicity` (B) stretches `ratios` via `ratio = ratios[k] * sqrt(1 + B * ratios[k]^2)`, so passing already-stretched measured `ratios` with `inharmonicity > 0` stretches twice (use measured `ratios` with `inharmonicity=0`, or harmonic `ratios` with `inharmonicity`).

    Examples:
        >>> play('C4')
        >>> play('E4', amp=0.5, pan=-0.5, release=0.25)
        >>> play(['C4', 'E4', 'G4'], sustain=1, release=0.5)  # Triad chord
        >>> play([(0, 'C4'), (2, 'G4'), (4, 'C5')], sustain=4, release=0.5)  # Multi-point pitch glide
        >>> play('C4', cutoff_peak=110, cutoff=60, cutoff_decay=1.0)  # Filter envelope sweep
        >>> play('C4', detune_cents=25)  # Quarter-tone sharp
        >>> play('A3', synth='saw')  # Per-note synth selection
        >>> play('F2', slide=-24, slide_dur=0.04, attack=0.001, release=0.28)  # Kick drum sweep
        >>> play('E4', synth='formant', vowel=[(0, 'u'), (2, 'o'), (4, 'a')], sustain=4)
    """
    session = get_session()
    clock = get_current_clock()
    ctx = get_timeline_context()
    synth_name = _strip_colon(synth) if synth is not None else ctx.synth
    resolved_synth = session.backend.resolve_synth(synth_name)
    requested_synth = (
        "modal" if _strip_colon(synth_name).strip().lower() == "modal" else resolved_synth
    )

    note_span_beats = (
        max(0.0, float(attack))
        + max(0.0, float(decay))
        + max(0.0, float(sustain))
        + max(0.0, float(release))
    )
    resolved = _resolve_event_params(
        kind="synth",
        target_name=resolved_synth,
        backend=session.backend,
        clock=clock,
        ctx=ctx,
        session=session,
        amp=amp,
        pan=pan,
        cutoff=cutoff,
        cutoff_peak=cutoff_peak,
        cutoff_decay=cutoff_decay,
        res=res,
        detune_cents=detune_cents,
        bus=bus,
        send=send,
        vibrato_rate=vibrato_rate,
        vibrato_depth=vibrato_depth,
        vibrato_delay=vibrato_delay,
        vibrato_onset=vibrato_onset,
        amp_scale=amp_scale,
        dynamics=dynamics,
        span_beats=note_span_beats,
        extra_params=extra_params,
        caller_name=f"play() with synth '{requested_synth}'",
    )

    start_time = clock.logical_seconds if clock else 0.0
    cur_beat = clock.logical_beats if clock is not None else 0.0
    fx_id = ctx.active_fx_id(resolved.bus, resolved.send)

    if slide_dur > 0:
        slide_dur_sec = (
            clock.duration_to_seconds(slide_dur, from_beat=cur_beat)
            if clock is not None
            else float(slide_dur)
        )
    else:
        slide_dur_sec = 0.0

    att_sec, dec_sec, sus_sec, rel_sec = _calc_envelope_seconds(
        clock, attack, decay, sustain, release
    )
    groove = get_current_groove()

    if _is_rest_token(note):
        return

    note_is_seq = _is_pitch_sequence(note)
    note_list = list(note) if note_is_seq else [note]

    if _is_pitch_sequence(target_note):
        target_list = list(target_note)  # type: ignore[arg-type]
        if not note_is_seq or len(target_list) != len(note_list):
            raise ValueError(
                f"target_note length ({len(target_list)}) must match note length ({len(note_list)})"
            )
    else:
        target_list = [target_note] * len(note_list)

    for n, t_note in zip(note_list, target_list):
        if _is_rest_token(n):
            continue
        if _is_rest_token(t_note):
            t_note = None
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
        note_seed = resolved.next_onset_seed(pitch=pitch_for_seed)
        onset_rng = resolved.humanize_rng(pitch=pitch_for_seed, groove=groove)
        note_cent, note_amp = resolved.apply_humanization(onset_rng, groove)
        note_amp_env = resolved.scale_amp_env(note_amp)
        jit_b = (
            groove.onset_jitter(cur_beat, onset_rng)
            if (groove is not None and groove.jitter > 0.0)
            else 0.0
        )
        note_start_time = (
            compute_onset_time(clock, cur_beat, jit_b) if jit_b != 0.0 else start_time
        )
        if isinstance(n, (list, tuple)):
            def _xform_note(_b_off: float, p_item: Any) -> float:
                raw_m = note_to_midi(p_item)
                if not math.isfinite(raw_m) or raw_m < 0.0 or raw_m > 127.0:
                    raise ValueError(
                        f"MIDI note {p_item!r} is out of range 0..127 (got {raw_m:g}); "
                        f"if this is a frequency in Hz, use play_hz({p_item!r}) or hz_to_midi({p_item!r})"
                    )
                return midi_to_hz(raw_m + note_cent)

            note_freq_env: Optional[Tuple[Tuple[float, float], ...]] = tuple(
                _parse_breakpoint_envelope(
                    n, param_name="note", clock=clock, from_beat=cur_beat, transform=_xform_note
                )
            )
            freq_env_beats: Optional[Tuple[float, ...]] = tuple(float(item[0]) for item in n)
            init_freq = note_freq_env[0][1]
            nom_init_freq = midi_to_hz(note_to_midi(n[0][1]) + resolved.detune_cents / 100.0)
            note_target_freq = None
        else:
            raw_midi = note_to_midi(n)
            if not math.isfinite(raw_midi) or raw_midi < 0.0 or raw_midi > 127.0:
                raise ValueError(
                    f"MIDI note {n!r} is out of range 0..127 (got {raw_midi:g}); "
                    f"if this is a frequency in Hz, use play_hz({n!r}) or hz_to_midi({n!r})"
                )
            midi_val = raw_midi + note_cent
            init_freq = midi_to_hz(midi_val)
            nom_init_freq = midi_to_hz(raw_midi + resolved.detune_cents / 100.0)
            note_freq_env = None
            freq_env_beats = None
            note_target_freq = None
            if t_note is not None:
                raw_t_midi = note_to_midi(t_note)
                if not math.isfinite(raw_t_midi) or raw_t_midi < 0.0 or raw_t_midi > 127.0:
                    raise ValueError(
                        f"target_note {t_note!r} is out of MIDI range 0..127 (got {raw_t_midi:g}); "
                        f"if this is a frequency in Hz, use play_hz(..., target_hz={t_note!r}) or hz_to_midi({t_note!r})"
                    )
                note_target_freq = midi_to_hz(raw_t_midi + note_cent)
            elif slide is not None:
                note_target_freq = midi_to_hz(midi_val + float(slide))

        event = NoteEvent(
            synth=resolved_synth,
            freq=init_freq,
            start_time=note_start_time,
            amp=note_amp,
            pan=resolved.pan,
            attack=att_sec,
            decay=dec_sec,
            sustain=sus_sec,
            release=rel_sec,
            sustain_level=sustain_level,
            cutoff=resolved.cutoff,
            cutoff_peak=resolved.cutoff_peak,
            cutoff_decay=resolved.cutoff_decay,
            res=resolved.res,
            extra_params=dict(resolved.evaluated_extra),
            fx_id=fx_id,
            source=ctx.source_name,
            target_freq=note_target_freq,
            slide_dur=slide_dur_sec,
            bus=resolved.bus,
            seed=note_seed,
            send=resolved.send,
            freq_env=note_freq_env,
            amp_env=note_amp_env,
            pan_env=resolved.pan_env,
            cutoff_env=resolved.cutoff_env,
            insert_bus=resolved.insert_bus,
            send_bus=resolved.send_bus,
            nominal_freq=nom_init_freq,
            humanize_cents=resolved._humanize_cents,
            requested_synth=requested_synth,
        )
        _attach_bus_amp_meta(event, resolved)
        _attach_note_timing(
            event,
            clock,
            session,
            cur_beat,
            attack,
            decay,
            sustain,
            release,
            slide_dur,
            resolved.beat_duration_params,
            resolved.env_beats,
            freq_env_beats,
            onset_jitter_beats=jit_b,
        )
        session.backend.schedule_note(event)


def play_hz(
    freq: Union[float, Sequence[Any]],
    amp: Optional[Union[float, Callable[[float], float], Sequence[Tuple[float, float]]]] = None,
    pan: Optional[Union[float, Callable[[float], float], Sequence[Tuple[float, float]]]] = None,
    attack: float = 0.0,
    decay: float = 0.0,
    sustain: float = 0.0,
    release: float = 1.0,
    sustain_level: float = 1.0,
    cutoff: Optional[Union[float, str, Callable[[float], Any], Sequence[Tuple[float, Union[float, str]]]]] = None,
    cutoff_peak: Optional[Union[float, str, Callable[[float], Any]]] = None,
    cutoff_decay: Union[float, Callable[[float], float]] = 0.5,
    res: Union[float, Callable[[float], float]] = 0.0,
    detune_cents: Union[float, Callable[[float], float]] = 0.0,
    synth: Optional[str] = None,
    slide: Optional[Union[float, str]] = None,
    slide_dur: float = 0.0,
    target_hz: Optional[Union[float, Sequence[float]]] = None,
    bus: Optional[str] = None,
    send: Optional[Union[float, Callable[[float], float]]] = None,
    vibrato_rate: Optional[Union[float, Callable[[float], float]]] = None,
    vibrato_depth: Optional[Union[float, Callable[[float], float]]] = None,
    vibrato_delay: Optional[Union[float, Callable[[float], float]]] = None,
    vibrato_onset: Optional[Union[float, Callable[[float], float]]] = None,
    amp_scale: float = 1.0,
    dynamics: Optional[Union[DynamicEnvelope, bool]] = None,
    **extra_params: Any,
) -> None:
    """Plays a frequency in Hertz (Hz) directly at the current musical timeline position. Callable parameters (`amp`, `pan`, `cutoff`, `detune_cents`, etc.) are evaluated at the note's onset beat; a breakpoint list `[(beat, value), ...]` on `freq`, `amp`, `pan`, `cutoff`, or `vowel` moves during the note.

    Useful for microtonality, just intonation, psychoacoustic experiments, or non-12-EDO scales.
    A breakpoint list `[(beat, value), ...]` passed to `freq`, `amp`, `pan`, `cutoff`, or `vowel`
    moves continuously during the note, whereas callables (`lambda b: ...`) are sampled
    once at the note's onset beat.

    Args:
        freq: Frequency in Hz (e.g. 432.0), a breakpoint envelope `[(beat, hz), ...]`, or a list/tuple of frequencies/envelopes for chords.
        amp: Amplitude / volume (0.0 to 1.0+), a breakpoint envelope `[(beat, amp), ...]` that moves during the note, or a callable sampled once at the note's onset beat.
        pan: Stereo position (-1.0 hard left to 1.0 hard right), a breakpoint envelope `[(beat, pan), ...]` that moves during the note, or a callable sampled once at the note's onset beat.
        attack: Time to rise to full amplitude, in beats (minimum 3 ms anti-click micro-taper).
        decay: Time to fall from full amplitude to `sustain_level`, in beats.
        sustain: Time held at `sustain_level`, in beats.
        release: Time to fade to silence, in beats (minimum 3 ms anti-click micro-taper; 0.006 s minimum total note duration).
        sustain_level: Amplitude during the sustain stage (0.0 to 1.0).
        cutoff: Low-pass filter cutoff (MIDI note < 135 so `cutoff=110` means MIDI 110 ≈ 4.7 kHz not 110 Hz, Hz >= 135, `"110hz"` / `"2.5khz"`, note name `"C4"`, a breakpoint envelope `[(beat, cutoff), ...]`, or a callable sampled once at the note's onset beat).
        cutoff_peak: Starting low-pass cutoff at note onset, decaying to `cutoff` over `cutoff_decay` beats (same units as `cutoff`).
        cutoff_decay: Filter envelope decay time from `cutoff_peak` to `cutoff`, in beats (default 0.5).
        res: Filter resonance in [0.0, 1.0) (default 0.0; uses a 2-pole resonant SVF when > 0.0 or when `cutoff_peak` is set).
        detune_cents: Microtonal detuning offset in cents (100 cents = 1 semitone), or callable evaluated at the note's onset beat.
        synth: Synth to use for this note (overrides active synth).
        slide: Frequency slide in semitones (e.g. -24 or "+12") or numeric offset.
        slide_dur: Duration of the pitch slide in beats (default 0.0, slides over the full note if target specified).
        target_hz: Destination frequency in Hz (e.g. 42.0) for portamento or sweep.
        bus: Optional sub-bus name for stem routing and submixing.
        send: Optional send level (0.0 to 1.0) to route to shared FX bus.
        vibrato_rate: Continuous vibrato modulation frequency in Hz (e.g. 5.5).
        vibrato_depth: Continuous vibrato depth in semitones (e.g. 0.35).
        vibrato_delay: Delay before vibrato starts, in beats (default 0.0).
        vibrato_onset: Fade-in ramp time for vibrato after delay, in beats (default 0.0).
        amp_scale: Amplitude multiplier applied after normal resolution (default 1.0).
        dynamics: DynamicEnvelope override or False to disable active dynamics.
        **extra_params: Synth-specific parameters (pulse_width, detune, mod_index, mod_ratio, mod_index_peak, mod_decay, damp, pluck_decay in seconds, vowel or breakpoint list `vowel=[(beat, v), ...]`, partials, ratios, inharmonicity, partial_decay, brightness). On `synth='additive'`, `inharmonicity` (B) stretches `ratios` via `ratio = ratios[k] * sqrt(1 + B * ratios[k]^2)`, so passing already-stretched measured `ratios` with `inharmonicity > 0` stretches twice (use measured `ratios` with `inharmonicity=0`, or harmonic `ratios` with `inharmonicity`).

    Examples:
        >>> play_hz(432.0, amp=0.5)
        >>> play_hz([220.0, 275.0, 330.0], release=2.0)  # Just intonation major triad (4:5:6)
        >>> play_hz([(0, 220.0), (2, 330.0), (4, 440.0)], sustain=4.0)  # Continuous Hz glide
    """
    session = get_session()
    clock = get_current_clock()
    ctx = get_timeline_context()
    synth_name = _strip_colon(synth) if synth is not None else ctx.synth
    resolved_synth = session.backend.resolve_synth(synth_name)
    requested_synth = (
        "modal" if _strip_colon(synth_name).strip().lower() == "modal" else resolved_synth
    )

    note_span_beats = (
        max(0.0, float(attack))
        + max(0.0, float(decay))
        + max(0.0, float(sustain))
        + max(0.0, float(release))
    )
    resolved = _resolve_event_params(
        kind="synth",
        target_name=resolved_synth,
        backend=session.backend,
        clock=clock,
        ctx=ctx,
        session=session,
        amp=amp,
        pan=pan,
        cutoff=cutoff,
        cutoff_peak=cutoff_peak,
        cutoff_decay=cutoff_decay,
        res=res,
        detune_cents=detune_cents,
        bus=bus,
        send=send,
        vibrato_rate=vibrato_rate,
        vibrato_depth=vibrato_depth,
        vibrato_delay=vibrato_delay,
        vibrato_onset=vibrato_onset,
        amp_scale=amp_scale,
        dynamics=dynamics,
        span_beats=note_span_beats,
        extra_params=extra_params,
        caller_name=f"play_hz() with synth '{requested_synth}'",
    )

    start_time = clock.logical_seconds if clock else 0.0
    cur_beat = clock.logical_beats if clock is not None else 0.0
    fx_id = ctx.active_fx_id(resolved.bus, resolved.send)

    if slide_dur > 0:
        slide_dur_sec = (
            clock.duration_to_seconds(slide_dur, from_beat=cur_beat)
            if clock is not None
            else float(slide_dur)
        )
    else:
        slide_dur_sec = 0.0

    att_sec, dec_sec, sus_sec, rel_sec = _calc_envelope_seconds(
        clock, attack, decay, sustain, release
    )
    freq_is_seq = _is_pitch_sequence(freq)
    freq_list = list(freq) if freq_is_seq else [freq]
    if _is_pitch_sequence(target_hz):
        target_list = list(target_hz)  # type: ignore[arg-type]
        if not freq_is_seq or len(target_list) != len(freq_list):
            raise ValueError(
                f"target_hz length ({len(target_list)}) must match freq length ({len(freq_list)})"
            )
    else:
        target_list = [target_hz] * len(freq_list)
    groove = get_current_groove()

    for f, t_hz in zip(freq_list, target_list):
        pitch_for_seed: Any = (
            f[0][1]
            if (
                isinstance(f, (list, tuple))
                and len(f) > 0
                and isinstance(f[0], (list, tuple))
                and len(f[0]) == 2
            )
            else f
        )
        note_seed = resolved.next_onset_seed(pitch=pitch_for_seed)
        onset_rng = resolved.humanize_rng(pitch=pitch_for_seed, groove=groove)
        note_cent, note_amp = resolved.apply_humanization(onset_rng, groove)
        note_amp_env = resolved.scale_amp_env(note_amp)
        jit_b = (
            groove.onset_jitter(cur_beat, onset_rng)
            if (groove is not None and groove.jitter > 0.0)
            else 0.0
        )
        note_start_time = (
            compute_onset_time(clock, cur_beat, jit_b) if jit_b != 0.0 else start_time
        )
        detune_ratio = 2.0 ** (note_cent / 12.0)
        nom_detune_ratio = 2.0 ** (resolved.detune_cents / 1200.0)
        if isinstance(f, (list, tuple)):
            def _xform_hz(_b_off: float, hz_item: Any) -> float:
                if isinstance(hz_item, bool) or not isinstance(hz_item, (int, float)):
                    raise ValueError(f"freq breakpoint value must be a finite number > 0, got {hz_item!r}")
                hz_val = float(hz_item)
                if not math.isfinite(hz_val) or hz_val <= 0.0:
                    raise ValueError(f"freq breakpoint value must be a finite number > 0, got {hz_item!r}")
                return hz_val * detune_ratio

            note_freq_env: Optional[Tuple[Tuple[float, float], ...]] = tuple(
                _parse_breakpoint_envelope(
                    f, param_name="freq", clock=clock, from_beat=cur_beat, transform=_xform_hz
                )
            )
            freq_env_beats: Optional[Tuple[float, ...]] = tuple(float(item[0]) for item in f)
            final_hz = note_freq_env[0][1]
            nom_final_hz = float(f[0][1]) * nom_detune_ratio
            target_freq = None
        else:
            if isinstance(f, bool) or not isinstance(f, (int, float)):
                raise ValueError(f"freq must be a finite number > 0, got {f!r}")
            f_val = float(f)
            if not math.isfinite(f_val) or f_val <= 0.0:
                raise ValueError(f"freq must be a finite number > 0, got {f!r}")
            final_hz = f_val * detune_ratio
            nom_final_hz = f_val * nom_detune_ratio
            note_freq_env = None
            freq_env_beats = None
            target_freq = None
            if t_hz is not None:
                target_freq = float(t_hz) * detune_ratio
            elif slide is not None:
                target_freq = final_hz * (2.0 ** (float(slide) / 12.0))

        event = NoteEvent(
            synth=resolved_synth,
            freq=final_hz,
            start_time=note_start_time,
            amp=note_amp,
            pan=resolved.pan,
            attack=att_sec,
            decay=dec_sec,
            sustain=sus_sec,
            release=rel_sec,
            sustain_level=sustain_level,
            cutoff=resolved.cutoff,
            cutoff_peak=resolved.cutoff_peak,
            cutoff_decay=resolved.cutoff_decay,
            res=resolved.res,
            extra_params=dict(resolved.evaluated_extra),
            fx_id=fx_id,
            source=ctx.source_name,
            target_freq=target_freq,
            slide_dur=slide_dur_sec,
            bus=resolved.bus,
            seed=note_seed,
            send=resolved.send,
            freq_env=note_freq_env,
            amp_env=note_amp_env,
            pan_env=resolved.pan_env,
            cutoff_env=resolved.cutoff_env,
            insert_bus=resolved.insert_bus,
            send_bus=resolved.send_bus,
            nominal_freq=nom_final_hz,
            humanize_cents=resolved._humanize_cents,
            requested_synth=requested_synth,
        )
        _attach_bus_amp_meta(event, resolved)
        _attach_note_timing(
            event,
            clock,
            session,
            cur_beat,
            attack,
            decay,
            sustain,
            release,
            slide_dur,
            resolved.beat_duration_params,
            resolved.env_beats,
            freq_env_beats,
            onset_jitter_beats=jit_b,
        )
        session.backend.schedule_note(event)


def _attach_bus_amp_meta(event: NoteEvent, resolved: ResolvedEventParams) -> None:
    event._bus_amp_scale = resolved.bus_amp_scale  # type: ignore[attr-defined]
    if resolved.bus_amp_scale == 0.0:
        u_amp, u_env = resolved.unscaled_humanized_amp_and_env()
        event._unscaled_amp = u_amp  # type: ignore[attr-defined]
        event._unscaled_amp_env = u_env  # type: ignore[attr-defined]
        event._unscaled_amp_arg = (  # type: ignore[attr-defined]
            max((max(0.0, float(v)) for _, v in u_env if math.isfinite(float(v))), default=u_amp)
            if u_env
            else u_amp
        )


def _attach_note_timing(
    event: NoteEvent,
    clock: Any,
    session: Any,
    cur_beat: float,
    attack: float,
    decay: float,
    sustain: float,
    release: float,
    slide_dur: float,
    beat_duration_params: Dict[str, float],
    env_beats: Optional[Dict[str, Tuple[float, ...]]] = None,
    freq_env_beats: Optional[Tuple[float, ...]] = None,
    onset_jitter_beats: float = 0.0,
) -> None:
    b0 = float(cur_beat)
    jit_b = float(onset_jitter_beats)
    att_b = max(0.0, float(attack))
    dec_b = max(0.0, float(decay))
    sus_b = max(0.0, float(sustain))
    rel_b = max(0.0, float(release))
    sd_b = float(slide_dur)
    event._clock = clock  # type: ignore[attr-defined]
    event._onset_beat = b0  # type: ignore[attr-defined]
    event._gate_end_beat = b0 + att_b + dec_b + sus_b  # type: ignore[attr-defined]
    if clock is not None and not getattr(clock, "_is_conductor", False) and hasattr(session, "_retimed_callbacks"):
        b_params = dict(beat_duration_params)
        eb_map = dict(env_beats) if env_beats else {}
        if freq_env_beats is not None:
            eb_map["freq_env"] = freq_env_beats

        def _retime(
            ev: NoteEvent = event,
            clk: Any = clock,
            onset_b: float = b0,
            j_b: float = jit_b,
            a_b: float = att_b,
            d_b: float = dec_b,
            s_b: float = sus_b,
            r_b: float = rel_b,
            sl_b: float = sd_b,
            bp: Dict[str, float] = b_params,
            eb: Dict[str, Tuple[float, ...]] = eb_map,
        ) -> None:
            onset_b = float(getattr(ev, "_onset_beat", onset_b))
            ev._gate_end_beat = onset_b + a_b + d_b + s_b  # type: ignore[attr-defined]
            ev.start_time = compute_onset_time(clk, onset_b, j_b)
            ev.attack, ev.decay, ev.sustain, ev.release = _calc_envelope_seconds(
                clk, a_b, d_b, s_b, r_b, from_beat=onset_b
            )
            if sl_b > 0:
                ev.slide_dur = clk.duration_to_seconds(sl_b, from_beat=onset_b)
            if "cutoff_decay" in bp:
                ev.cutoff_decay = clk.duration_to_seconds(bp["cutoff_decay"], from_beat=onset_b)
            for k in ("mod_decay", "vowel_dur", "vibrato_delay", "vibrato_onset"):
                if k in bp:
                    ev.extra_params[k] = clk.duration_to_seconds(bp[k], from_beat=onset_b)
            for attr, beats_tuple in eb.items():
                if attr == "vowel_env":
                    cur_v = ev.extra_params.get("vowel_env")
                    if cur_v is not None:
                        ev.extra_params["vowel_env"] = tuple(
                            (max(0.0, clk.duration_to_seconds(b_off, from_beat=onset_b)) if b_off > 0.0 else 0.0, val)
                            for b_off, (_, val) in zip(beats_tuple, cur_v)
                        )
                else:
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
            session.backend.retime_event(ev)

        session._retimed_callbacks.append(_retime)


DEFAULT_ACCENTS: Dict[str, float] = {
    # Rests (0.0 amp, advance timeline only)
    ".": 0.0,
    "-": 0.0,
    "_": 0.0,
    "~": 0.0,
    "0": 0.0,
    # Standard hit
    "x": 1.0,
    # Accented / strong hits
    "X": 1.3,
    "^": 1.3,
    "*": 1.2,
    # Ghost / soft hits
    "O": 0.8,
    "o": 0.6,
    ":": 0.4,
}
# Numeric dynamics 1-9: scaled 0.15 .. 1.0
for _d in range(1, 10):
    DEFAULT_ACCENTS[str(_d)] = round(0.15 + (_d - 1) * (0.85 / 8.0), 3)


def _resolve_sound_val(val: Any, hit_idx: int) -> Any:
    """Helper to resolve a sound value if it is a Ring or callable."""
    from monochord.dsl.rings import Ring

    if isinstance(val, Ring):
        return val[hit_idx]
    if callable(val):
        return val(hit_idx)
    return val


def steps(
    pattern: Union[str, Sequence[Any]],
    sample: Optional[Union[str, Sequence[str], Callable[[int], Any]]] = None,
    note: Optional[Union[int, float, str, Sequence[Any], Callable[[int], Any]]] = None,
    step: float = 0.25,
    bars: Optional[float] = None,
    reps: Optional[int] = None,
    amp: float = 1.0,
    accents: Optional[Dict[str, float]] = None,
    **kwargs: Any,
) -> None:
    """Plays a step sequencer pattern for drums or pitched notes.

    Each character in `pattern` represents one time step of duration `step` beats.
    Whitespace and pipe characters (`|`) are ignored for formatting.
    Advances the timeline using `sleep(step)` on every step, so active grooves apply.

    Accent characters:
    - Rests: `.` (dot), `-` (dash), `_` (underscore), `~` (tilde), `0` (zero) -> 0.0 amp
    - Normal hit: `x` -> 1.0 amp
    - Accents: `X` -> 1.3 amp, `^` -> 1.3 amp, `*` -> 1.2 amp
    - Ghost hits: `O` -> 0.8 amp, `o` -> 0.6 amp, `:` -> 0.4 amp
    - Digits `1`-`9`: Linear velocity scaling from 0.15 to 1.0 amp
    - Custom accents can be passed via the `accents` dictionary.

    Args:
        pattern: String of step characters or sequence of tokens (e.g. "x..x..x.").
        sample: Sample name or sequence to trigger (e.g. "kick", ":snare", ring("kick", "snare")).
        note: Note or pitch to trigger (e.g. "C2", 60, ["C2", "G2"], ring("C2", "G2")).
        step: Duration of each step in beats (default: 0.25, 16th note).
        bars: Total duration in bars to loop the pattern for (converted via current time signature).
        reps: Total number of times to repeat the full pattern sequence.
        amp: Master amplitude multiplier applied to all hits (default: 1.0).
        accents: Custom mapping of character -> float amplitude multiplier.
        **kwargs: Additional parameters passed to `sample()` or `play()` (e.g. cutoff, pan, synth, bus).

    Examples:
        >>> steps("x..x..x.", sample="kick", step=0.25, bars=4)
        >>> steps("X.o.X.o.", sample="snare", step=0.25, reps=2)
        >>> steps("x.x.x.x.", note="C2", synth="saw", cutoff=60)
    """
    if (sample is None and note is None) or (sample is not None and note is not None):
        raise ValueError("steps() requires either 'sample' or 'note', got neither or both")

    if step <= 0:
        raise ValueError(f"step must be positive, got {step}")

    if bars is not None and reps is not None:
        raise ValueError("steps() accepts either 'bars' or 'reps', not both")

    if bars is not None and bars <= 0:
        raise ValueError(f"bars must be positive, got {bars}")

    if reps is not None and reps <= 0:
        raise ValueError(f"reps must be positive, got {reps}")

    active_accents = dict(DEFAULT_ACCENTS)
    if accents is not None:
        active_accents.update(accents)

    # Parse tokens
    if isinstance(pattern, str):
        tokens = [ch for ch in pattern if ch not in " \t\r\n|"]
    else:
        tokens = []
        for item in pattern:
            if isinstance(item, str):
                for ch in item:
                    if ch not in " \t\r\n|":
                        tokens.append(ch)
            else:
                tokens.append(str(item))

    if not tokens:
        raise ValueError("steps() pattern contains no steps")

    # Validate all tokens against active_accents
    for tok in tokens:
        if tok not in active_accents:
            valid_choices = ", ".join(repr(k) for k in sorted(active_accents.keys()))
            raise ValueError(
                f"Unknown step accent character {tok!r} in pattern. "
                f"Valid accent characters are: {valid_choices}"
            )

    # Calculate total steps
    if bars is not None:
        from monochord.dsl.time import _current_beats_per_bar
        beats_per_bar = _current_beats_per_bar()
        total_beats = float(bars) * beats_per_bar
        total_steps = int(round(total_beats / float(step)))
    elif reps is not None:
        total_steps = len(tokens) * int(reps)
    else:
        total_steps = len(tokens)

    from monochord.dsl.sample import sample as _dsl_sample

    hit_idx = 0
    for i in range(total_steps):
        tok = tokens[i % len(tokens)]
        accent_val = active_accents[tok]
        step_amp = amp * accent_val
        if step_amp > 0.0:
            if sample is not None:
                s_val = _resolve_sound_val(sample, hit_idx)
                _dsl_sample(s_val, amp=step_amp, **kwargs)
            else:
                n_val = _resolve_sound_val(note, hit_idx)
                play(n_val, amp=step_amp, **kwargs)
            hit_idx += 1
        sleep(step)


def play_tuplet(
    notes: Sequence[Any],
    in_beats: float = 1.0,
    legato: Union[float, str] = 0.9,
    **kwargs: Any,
) -> None:
    """Plays a sequence of notes fitted evenly into `in_beats` with automatic duration and legato shaping.

    Supports pitch names, MIDI notes, chords, and rests (`None`, `'r'`, `':rest'`).
    Advances the clock by `in_beats`.

    Args:
        notes: Sequence of notes/chords/rests.
        in_beats: Total beat span for the entire sequence (default 1.0).
        legato: Fraction of note duration sounding in (0.0, 1.0] (default 0.9) or named articulation ('staccato', 'staccatissimo', 'martellato', 'marcato', 'accent', 'tenuto', 'legato', 'portato', 'normal', 'portamento', 'glide').
        **kwargs: Extra parameters passed to `play()` (e.g. synth, amp, pan).

    Examples:
        >>> play_tuplet(["C4", "D4", "E4"], in_beats=1.0)  # Triplet over 1 beat
    """
    from monochord.dsl.voice import _parse_articulation

    legato_frac, weight = _parse_articulation(legato, 0.9)
    if not notes:
        return
    dur = float(in_beats) / float(len(notes))
    sus = dur * legato_frac
    rel = dur * (1.0 - legato_frac)
    is_portamento = (
        isinstance(legato, str)
        and _strip_colon(legato).strip().lower() in ("portamento", "glide")
    )
    last_note: Any = None
    for n in notes:
        if n is None or (
            isinstance(n, str) and _strip_colon(n).strip().lower() in ("rest", "r", "_")
        ):
            last_note = None
            sleep(dur)
        else:
            play_opts = dict(kwargs)
            play_opts.setdefault("sustain", sus)
            play_opts.setdefault("release", rel)
            if weight != 1.0:
                play_opts["amp_scale"] = play_opts.get("amp_scale", 1.0) * weight

            note_is_env = isinstance(n, (list, tuple)) and not _is_pitch_sequence(n)
            has_explicit_target = (
                play_opts.get("target_note") is not None
                or play_opts.get("slide") is not None
            )
            if note_is_env or has_explicit_target or not is_portamento or last_note is None:
                actual_from = None
            elif _is_pitch_sequence(n):
                actual_from = (
                    last_note
                    if _is_pitch_sequence(last_note) and len(last_note) == len(n)
                    else None
                )
            else:
                actual_from = last_note if not _is_pitch_sequence(last_note) else None

            if actual_from is not None and actual_from != n:
                glide_dur = float(play_opts.pop("slide_dur", min(0.25, dur * 0.5)))
                start_note = actual_from
                play_opts["target_note"] = n
                play_opts["slide_dur"] = glide_dur
            else:
                start_note = n

            if (
                note_is_env
                and len(n) > 0
                and isinstance(n[-1], (list, tuple))
                and len(n[-1]) == 2
            ):
                last_note = n[-1][1]
            else:
                last_note = n

            play(start_note, **play_opts)
            sleep(dur)


def _adapt_notes_for_pedal(notes: List[MidiNote], effective_pedal: bool) -> List[MidiNote]:
    """Returns `notes` with unpedalled durations if `effective_pedal` is False on pedalled notes."""
    if effective_pedal:
        return notes
    out: List[MidiNote] = []
    for n in notes:
        if getattr(n, "_pedal_extended", False):
            unped_db = float(getattr(n, "_unpedalled_duration_beats", n.duration_beats))
            unped_d = float(getattr(n, "_unpedalled_duration", n.duration))
            n_copy = replace(n, duration_beats=unped_db, duration=unped_d)
            n_copy._unpedalled_duration_beats = unped_db  # type: ignore[attr-defined]
            n_copy._unpedalled_duration = unped_d  # type: ignore[attr-defined]
            n_copy._pedalled_duration_beats = getattr(n, "_pedalled_duration_beats", n.duration_beats)  # type: ignore[attr-defined]
            n_copy._pedalled_duration = getattr(n, "_pedalled_duration", n.duration)  # type: ignore[attr-defined]
            n_copy._pedal_extended = False  # type: ignore[attr-defined]
            n_copy._could_pedal_extend = getattr(n, "_could_pedal_extend", True)  # type: ignore[attr-defined]
            if hasattr(n, "_tempo_map"):
                n_copy._tempo_map = getattr(n, "_tempo_map")  # type: ignore[attr-defined]
            out.append(n_copy)
        else:
            out.append(n)
    return out


def _resolve_midi_source(
    source: Union[str, os.PathLike, MidiFile],
    pedal: bool = True,
    record_info: bool = False,
) -> Tuple[MidiFile, str]:
    """Resolves a MidiFile or file path into (MidiFile, source_label)."""
    if not isinstance(pedal, bool):
        raise TypeError(f"pedal must be a boolean (True or False), got {pedal!r}")
    if isinstance(source, MidiFile):
        label = source.filepath or "MidiFile"
        return source, label
    elif isinstance(source, (str, os.PathLike)):
        source_str = os.fspath(source)
        hit = _lookup_dry_run_midi(source_str)
        if hit is not None:
            filepath = hit[0]
        else:
            filepath = source_str
            if not os.path.isfile(filepath):
                proj_path = get_active_project_path()
                if proj_path:
                    resolved = Project(proj_path).resolve_midi(source_str)
                    if resolved:
                        filepath = resolved
            if _lookup_dry_run_midi(filepath) is None and not os.path.isfile(filepath):
                raise FileNotFoundError(f"MIDI file not found: {source}")
        return _read_midi_impl(filepath, pedal=pedal, record_info=record_info), source_str
    else:
        raise TypeError(f"Expected file path or MidiFile, got {type(source).__name__}")


def _beat_to_file_seconds(
    beat: float,
    tempo_map: Optional[Sequence[Tuple[float, float]]],
    default_sec_per_beat: float = 0.5,
) -> float:
    """Converts a beat offset into elapsed seconds using a MIDI file's (beat, bpm) tempo map."""
    b = float(beat)
    if b <= 0.0:
        return 0.0
    if not tempo_map:
        return b * default_sec_per_beat
    elapsed = 0.0
    for i in range(len(tempo_map)):
        cur_beat, cur_bpm = tempo_map[i]
        next_beat = tempo_map[i + 1][0] if i + 1 < len(tempo_map) else b
        if b < cur_beat:
            break
        seg_beats = min(b, next_beat) - cur_beat
        elapsed += seg_beats * (60.0 / float(cur_bpm))
        if b <= next_beat:
            break
    return elapsed


def _resolve_midi_envelope_seconds(
    clock: Any,
    note_start_time: float,
    onset_b: float,
    dur_sec: float,
    custom_attack: Any,
    custom_decay: Any,
    custom_sustain: Any,
    custom_release: Any,
) -> Tuple[float, float, float, float]:
    """Computes `(attack, decay, sustain, release)` in seconds for a MIDI note.

    When `custom_release` is explicitly provided (and `custom_sustain` is omitted),
    `release` acts as post-gate decay after the MIDI note-off so the MIDI gate
    duration (`attack + decay + sustain`) is preserved rather than reduced by `release`.
    When `custom_release` is omitted, a short anti-click release (<= 20 ms) fits
    within `dur_sec`.
    """
    if custom_attack is not None:
        att = (
            clock.duration_to_seconds(float(custom_attack), from_beat=onset_b)
            if clock is not None
            else float(custom_attack) * 0.5
        )
    else:
        att = min(0.005, dur_sec * 0.1)

    if custom_decay is not None:
        dec_from = (
            clock.seconds_to_beat(note_start_time + att)
            if clock is not None
            else onset_b
        )
        dec = (
            clock.duration_to_seconds(float(custom_decay), from_beat=dec_from)
            if clock is not None
            else float(custom_decay) * 0.5
        )
    else:
        dec = 0.0

    if custom_sustain is not None:
        sus_from = (
            clock.seconds_to_beat(note_start_time + att + dec)
            if clock is not None
            else onset_b
        )
        sus = (
            clock.duration_to_seconds(float(custom_sustain), from_beat=sus_from)
            if clock is not None
            else float(custom_sustain) * 0.5
        )
        if custom_release is not None:
            rel_from = (
                clock.seconds_to_beat(note_start_time + att + dec + sus)
                if clock is not None
                else onset_b
            )
            rel = (
                clock.duration_to_seconds(float(custom_release), from_beat=rel_from)
                if clock is not None
                else float(custom_release) * 0.5
            )
        else:
            rel = min(0.02, max(0.005, dur_sec * 0.1))
    elif custom_release is not None:
        sus = max(0.0, dur_sec - att - dec)
        rel_from = (
            clock.seconds_to_beat(note_start_time + att + dec + sus)
            if clock is not None
            else onset_b
        )
        rel = (
            clock.duration_to_seconds(float(custom_release), from_beat=rel_from)
            if clock is not None
            else float(custom_release) * 0.5
        )
    else:
        rel = min(0.02, max(0.005, dur_sec * 0.1))
        sus = max(0.0, dur_sec - att - dec - rel)

    return max(0.0, att), max(0.0, dec), max(0.0, sus), max(0.0, rel)


def play_midi(
    source: Union[str, os.PathLike, MidiFile, MidiTrack, Sequence[MidiNote], MidiNote],
    track: Optional[Union[int, str]] = None,
    channel: Optional[int] = None,
    synth: Optional[str] = None,
    channel_synths: Optional[Dict[int, str]] = None,
    transpose: Union[int, float] = 0,
    quantize: Optional[float] = None,
    amp: float = 1.0,
    pan: Optional[float] = None,
    bus: Optional[str] = None,
    send: Optional[Union[float, Callable[[float], float]]] = None,
    advance: bool = True,
    pedal: bool = True,
    timing: str = "file",
    **synth_opts: Any,
) -> List[MidiNote]:
    """Schedules notes from a MIDI file or sequence to a synthesizer (`synth=` / `channel_synths=`). To drive a multi-sample library (`sample_instrument`) from a MIDI file, loop over `read_midi(path).notes` (`monochord guide midi`).

    Args:
        source: File path, `MidiFile`, `MidiTrack`, or sequence of `MidiNote`s.
        track: Optional track index (int) or name (str) to play.
        channel: Optional MIDI channel (0-15) to play.
        synth: Synth to use for all notes (overriding active synth).
        channel_synths: Dictionary mapping MIDI channel integers to synth names
            for multi-timbral playback (e.g. `{0: "saw", 9: "noise"}`).
        transpose: Semitone pitch transposition (int or float, positive or negative;
            fractional values apply microtonal pitch bend).
        quantize: Grid size in beats to quantize note start times and durations.
        amp: Amplitude scaling factor.
        pan: Stereo position override (-1.0 to 1.0).
        advance: If True (default), advances the logical clock by the total duration
            of the MIDI sequence. If False, leaves the clock unchanged so subsequent
            commands can play simultaneously.
        pedal: If True (default), applies CC64 sustain pedal so notes whose key-up
            falls while CC64 >= 64 are held until pedal-up (CC64 < 64).
        timing: Timing mode (`'file'` or `'beats'`, default `'file'`). `'file'`
            schedules notes by the MIDI file's own seconds (preserving its tempo map,
            fermatas, and ritardandos) from the clock position where `play_midi` is
            called, falling back to the active clock for in-memory beat-only notes
            without file timestamps; `'beats'` re-times notes by the script's
            `use_bpm` / `tempo_map`.
        **synth_opts: Extra parameters passed to the synth (cutoff, attack, release, etc.).
            When `release=` is passed explicitly (in beats), it decays after the MIDI
            note-off without shortening the note's gate duration.

    Returns:
        List of scheduled `MidiNote` instances reflecting `transpose`, `quantize`,
        and timeline position (`base_beat` / `start_time` / `duration`).

    Example:
        >>> play_midi("bass.mid", synth="saw", transpose=-12)
        >>> play_midi("multitrack.mid", channel_synths={0: "piano", 1: "saw"})
    """
    if not isinstance(pedal, bool):
        raise TypeError(f"pedal must be a boolean (True or False), got {pedal!r}")
    if isinstance(transpose, bool) or not isinstance(transpose, (int, float)):
        raise TypeError(f"transpose must be a number (int or float), got {transpose!r}")
    transpose_val = float(transpose)
    if not math.isfinite(transpose_val):
        raise ValueError(f"transpose must be a finite number, got {transpose!r}")
    if not isinstance(timing, str):
        raise ValueError(
            f"Unknown timing {timing!r} in play_midi(); valid choices are: 'file', 'beats'"
        )
    timing_mode = _strip_colon(timing).strip().lower()
    if timing_mode not in ("file", "beats"):
        raise ValueError(
            f"Unknown timing {timing!r} in play_midi(); valid choices are: 'file', 'beats'"
        )
    is_file_timing = timing_mode == "file"
    session = get_session()
    mf: Optional[MidiFile] = None
    source_label = ""

    if isinstance(source, MidiNote):
        notes = _adapt_notes_for_pedal([source], pedal)
    elif isinstance(source, (list, tuple)):
        notes = _adapt_notes_for_pedal(list(source), pedal)
    elif isinstance(source, MidiTrack):
        effective_pedal = bool(pedal and getattr(source, "pedal_applied", True))
        notes = list(source.notes)
        if channel is not None:
            notes = [n for n in notes if n.channel == channel]
        notes = _adapt_notes_for_pedal(notes, effective_pedal)
        prev_info = getattr(source, "_read_info_msg", None)
        if prev_info and prev_info in session.info:
            session.info.remove(prev_info)
        cc_summary = summarize_midi_cc(source, channel=channel, pedal=effective_pedal)
        if cc_summary:
            cc_text = format_cc_summary(cc_summary)
            source_label = source.name or f"Track {source.index}"
            info_msg = f"play_midi({source_label!r}): {cc_text}"
            if info_msg not in session.info:
                session.info.append(info_msg)
    elif isinstance(source, (str, os.PathLike, MidiFile)):
        mf, source_label = _resolve_midi_source(source, pedal=pedal, record_info=False)
        effective_pedal = bool(pedal and getattr(mf, "pedal_applied", True))
        if track is not None:
            notes = list(mf.get_track(track).notes)
        else:
            notes = list(mf.notes)
        if channel is not None:
            notes = [n for n in notes if n.channel == channel]
        notes = _adapt_notes_for_pedal(notes, effective_pedal)
        prev_info = getattr(mf, "_read_info_msg", None)
        if prev_info and prev_info in session.info:
            session.info.remove(prev_info)
        cc_summary = summarize_midi_cc(mf, track=track, channel=channel, pedal=effective_pedal)
        if cc_summary:
            cc_text = format_cc_summary(cc_summary)
            info_msg = f"play_midi({source_label!r}): {cc_text}"
            if info_msg not in session.info:
                session.info.append(info_msg)
    else:
        raise TypeError(f"Expected file path or MidiFile, got {type(source).__name__}")

    clock = get_current_clock()
    if clock is not None and notes and hasattr(clock, "_activate_restored_unlocked"):
        with clock._lock:
            clock._activate_restored_unlocked()
    ctx = get_timeline_context()
    base_start_time = clock.logical_seconds if clock else 0.0
    base_beat = clock.logical_beats if clock is not None else 0.0
    default_synth_name = _strip_colon(synth) if synth is not None else ctx.synth

    all_synth_names = set()
    if channel_synths:
        all_synth_names.update(channel_synths.values())
    all_synth_names.add(default_synth_name)
    resolved_synths = {}
    requested_synths = {}
    for s_name in all_synth_names:
        res_s = session.backend.resolve_synth(s_name)
        resolved_synths[s_name] = res_s
        requested_synths[s_name] = (
            "modal" if _strip_colon(s_name).strip().lower() == "modal" else res_s
        )

    custom_attack = synth_opts.get("attack")
    custom_decay = synth_opts.get("decay")
    custom_sustain = synth_opts.get("sustain")
    custom_release = synth_opts.get("release")
    sustain_level = float(synth_opts.get("sustain_level", 1.0))
    cutoff = synth_opts.get("cutoff")
    cutoff_peak = synth_opts.get("cutoff_peak")
    cutoff_decay = synth_opts.get("cutoff_decay", 0.5)
    res_param = synth_opts.get("res", 0.0)
    detune_cents = synth_opts.get("detune_cents", 0.0)
    slide = synth_opts.get("slide")
    slide_dur = float(synth_opts.get("slide_dur", 0.0))
    target_note = synth_opts.get("target_note")
    vibrato_rate = synth_opts.get("vibrato_rate")
    vibrato_depth = synth_opts.get("vibrato_depth")
    vibrato_delay = synth_opts.get("vibrato_delay")
    vibrato_onset = synth_opts.get("vibrato_onset")
    user_amp_scale = float(synth_opts.get("amp_scale", 1.0))
    dynamics = synth_opts.get("dynamics")

    extra_params = {
        k: v
        for k, v in synth_opts.items()
        if k
        not in (
            "attack",
            "decay",
            "sustain",
            "release",
            "sustain_level",
            "cutoff",
            "cutoff_peak",
            "cutoff_decay",
            "res",
            "detune_cents",
            "slide",
            "slide_dur",
            "target_note",
            "vibrato_rate",
            "vibrato_depth",
            "vibrato_delay",
            "vibrato_onset",
            "amp_scale",
            "dynamics",
        )
    }

    seq_dur_beats = 0.0
    seq_dur_sec = 0.0
    if channel is None:
        if mf is not None:
            if track is not None:
                try:
                    trk_obj = mf.get_track(track)
                    seq_dur_beats = float(getattr(trk_obj, "duration_beats", 0.0) or 0.0)
                    seq_dur_sec = float(getattr(trk_obj, "duration_seconds", 0.0) or 0.0)
                except (IndexError, ValueError):
                    pass
            else:
                seq_dur_beats = float(getattr(mf, "duration_beats", 0.0) or 0.0)
                seq_dur_sec = float(getattr(mf, "duration_seconds", 0.0) or 0.0)
        elif isinstance(source, MidiTrack):
            seq_dur_beats = float(getattr(source, "duration_beats", 0.0) or 0.0)
            seq_dur_sec = float(getattr(source, "duration_seconds", 0.0) or 0.0)

    if not notes:
        _resolve_event_params(
            kind="synth",
            target_name=resolved_synths[default_synth_name],
            backend=session.backend,
            clock=clock,
            ctx=ctx,
            session=session,
            amp=amp,
            pan=pan,
            cutoff=cutoff,
            cutoff_peak=cutoff_peak,
            cutoff_decay=cutoff_decay,
            res=res_param,
            detune_cents=detune_cents,
            bus=bus,
            send=send,
            vibrato_rate=vibrato_rate,
            vibrato_depth=vibrato_depth,
            vibrato_delay=vibrato_delay,
            vibrato_onset=vibrato_onset,
            amp_scale=user_amp_scale,
            dynamics=dynamics,
            beat=base_beat,
            extra_params=extra_params,
            caller_name=f"play_midi() with synth '{requested_synths[default_synth_name]}'",
        )
        if not (advance and clock is not None and (seq_dur_sec > 0.0 or seq_dur_beats > 0.0)):
            return []

    file_tempo_map: Optional[Sequence[Tuple[float, float]]] = (
        mf.tempo_map
        if mf is not None
        else (
            getattr(source, "_tempo_map", None)
            or next((getattr(n, "_tempo_map", None) for n in notes if getattr(n, "_tempo_map", None)), None)
        )
    )
    has_file_timing = (
        bool(file_tempo_map)
        or seq_dur_sec > 0.0
        or any(float(n.duration) > 0.0 for n in notes)
    )
    effective_file_timing = bool(is_file_timing and (has_file_timing or clock is None))

    max_end_beat = 0.0
    max_end_sec = 0.0
    scheduled_notes: List[MidiNote] = []

    for note_obj in notes:
        sb = float(note_obj.start_beat)
        db = float(note_obj.duration_beats)
        has_quantize = quantize is not None and quantize > 0
        if has_quantize:
            q_val = float(quantize)  # type: ignore[arg-type]
            sb = round(sb / q_val) * q_val
            db = max(q_val, round(db / q_val) * q_val)

        end_beat = sb + db
        if end_beat > max_end_beat:
            max_end_beat = end_beat

        orig_bend_cents = float(getattr(note_obj, "pitch_bend_cents", 0.0))
        bend_semitones = orig_bend_cents / 100.0
        note_pitch = max(0.0, min(127.0, float(note_obj.note) + bend_semitones + transpose_val))
        if transpose_val == 0.0:
            sched_note = max(0, min(127, int(note_obj.note)))
            sched_bend_cents = orig_bend_cents
            env_shift_cents = 0.0
        elif transpose_val.is_integer():
            raw_t_note = int(note_obj.note) + int(round(transpose_val))
            sched_note = max(0, min(127, raw_t_note))
            if 0 <= raw_t_note <= 127:
                sched_bend_cents = orig_bend_cents
                env_shift_cents = 0.0
            else:
                sched_bend_cents = round((note_pitch - float(sched_note)) * 100.0, 4)
                env_shift_cents = (float(note_obj.note) + transpose_val - float(sched_note)) * 100.0
        else:
            sched_note = max(0, min(127, int(round(note_pitch))))
            sched_bend_cents = round((note_pitch - float(sched_note)) * 100.0, 4)
            env_shift_cents = (float(note_obj.note) + transpose_val - float(sched_note)) * 100.0

        groove = get_current_groove()
        groove_active = groove is not None and groove.is_active

        if effective_file_timing:
            raw_dur_sec = float(note_obj.duration)
            raw_dur_b = float(note_obj.duration_beats)
            default_spb = (60.0 / clock.bpm) if clock is not None else 0.5
            sec_per_beat = (
                (raw_dur_sec / raw_dur_b)
                if (raw_dur_sec > 0.0 and raw_dur_b > 0.0)
                else default_spb
            )
            if groove_active:
                sb_warped = groove.warp_time(sb, bar_origin=0.0)  # type: ignore[union-attr]
                end_warped = groove.warp_time(end_beat, bar_origin=0.0)  # type: ignore[union-attr]
                rel_start_sec = _beat_to_file_seconds(sb_warped, file_tempo_map, sec_per_beat)
                end_sec = _beat_to_file_seconds(end_warped, file_tempo_map, sec_per_beat)
                dur_sec = max(0.005, end_sec - rel_start_sec)
            elif has_quantize:
                rel_start_sec = _beat_to_file_seconds(sb, file_tempo_map, sec_per_beat)
                end_sec = _beat_to_file_seconds(end_beat, file_tempo_map, sec_per_beat)
                dur_sec = max(0.001, end_sec - rel_start_sec)
            elif raw_dur_sec > 0.0:
                rel_start_sec = float(note_obj.start_time)
                dur_sec = raw_dur_sec
            else:
                rel_start_sec = _beat_to_file_seconds(sb, file_tempo_map, default_spb)
                end_sec = _beat_to_file_seconds(end_beat, file_tempo_map, default_spb)
                dur_sec = max(0.001, end_sec - rel_start_sec)

            if rel_start_sec + dur_sec > max_end_sec:
                max_end_sec = rel_start_sec + dur_sec
            note_start_time = base_start_time + rel_start_sec
            if clock is not None:
                onset_b = clock.seconds_to_beat(note_start_time)
                gate_end_b = clock.seconds_to_beat(note_start_time + dur_sec)
            else:
                onset_b = base_beat + rel_start_sec * 2.0
                gate_end_b = base_beat + (rel_start_sec + dur_sec) * 2.0
            dur_b = max(0.0, gate_end_b - onset_b)
        else:
            rel_start_sec = 0.0
            if groove_active:
                sb_warped = groove.warp_time(sb, bar_origin=0.0)  # type: ignore[union-attr]
                dur_warped = max(0.005, groove.warp_time(end_beat, bar_origin=0.0) - sb_warped)  # type: ignore[union-attr]
                onset_b = base_beat + sb_warped
                dur_b = dur_warped
                note_start_time = base_start_time + clock.beats_to_seconds(sb_warped)
                dur_sec = clock.duration_to_seconds(dur_b, from_beat=onset_b)
            else:
                onset_b = base_beat + sb
                dur_b = db
                note_start_time = base_start_time + clock.beats_to_seconds(sb)
                dur_sec = clock.duration_to_seconds(dur_b, from_beat=onset_b)
            gate_end_b = onset_b + dur_b

        ch = note_obj.channel
        if channel_synths and ch in channel_synths:
            s_name = channel_synths[ch]
        else:
            s_name = default_synth_name
        resolved_synth = resolved_synths[s_name]
        requested_synth = requested_synths[s_name]

        vel_scale = max(0.0, min(1.0, note_obj.velocity / 127.0)) * user_amp_scale
        midi_span_beats = max(
            0.0,
            float(gate_end_b) - float(onset_b)
            + (max(0.0, float(custom_release)) if custom_release is not None else 0.0),
        )
        res = _resolve_event_params(
            kind="synth",
            target_name=resolved_synth,
            backend=session.backend,
            clock=clock,
            ctx=ctx,
            session=session,
            amp=amp,
            pan=pan,
            cutoff=cutoff,
            cutoff_peak=cutoff_peak,
            cutoff_decay=cutoff_decay,
            res=res_param,
            detune_cents=detune_cents,
            bus=bus,
            send=send,
            vibrato_rate=vibrato_rate,
            vibrato_depth=vibrato_depth,
            vibrato_delay=vibrato_delay,
            vibrato_onset=vibrato_onset,
            amp_scale=vel_scale,
            dynamics=dynamics,
            span_beats=midi_span_beats,
            beat=onset_b,
            extra_params=extra_params,
            caller_name=f"play_midi() with synth '{requested_synth}'",
        )
        midi_note_seed = res.next_onset_seed(pitch=note_pitch)
        onset_rng = res.humanize_rng(pitch=note_pitch, groove=groove)
        note_cent, note_amp = res.apply_humanization(onset_rng, groove)
        note_amp_env = res.scale_amp_env(note_amp)
        midi_val = note_pitch + note_cent
        note_freq = midi_to_hz(midi_val)
        nom_note_freq = midi_to_hz(note_pitch + res.detune_cents / 100.0)
        note_target_freq: Optional[float] = None
        note_freq_env: Optional[Tuple[Tuple[float, float], ...]] = None
        freq_env_beats: Optional[Tuple[float, ...]] = None
        raw_pb_env = getattr(note_obj, "pitch_bend_env", ())
        if raw_pb_env:
            raw_dur_b_sched = float(note_obj.duration_beats)
            if raw_dur_b_sched > 1e-6:
                sched_pb_env: Tuple[Tuple[float, float], ...] = tuple(
                    (
                        round(max(0.0, (float(b_off_raw) / raw_dur_b_sched) * float(dur_b)), 6),
                        round(float(c_val) + env_shift_cents, 4),
                    )
                    for b_off_raw, c_val in raw_pb_env
                )
            else:
                sched_pb_env = tuple(
                    (float(b_off_raw), round(float(c_val) + env_shift_cents, 4))
                    for b_off_raw, c_val in raw_pb_env
                )
        else:
            sched_pb_env = ()

        if target_note is not None:
            raw_t_midi = note_to_midi(target_note)
            if not math.isfinite(raw_t_midi) or raw_t_midi < 0.0 or raw_t_midi > 127.0:
                raise ValueError(
                    f"target_note {target_note!r} is out of MIDI range 0..127 (got {raw_t_midi:g}); "
                    f"if this is a frequency in Hz, use play_hz(..., target_hz={target_note!r}) or hz_to_midi({target_note!r})"
                )
            note_target_freq = midi_to_hz(raw_t_midi + note_cent)
        elif slide is not None:
            note_target_freq = midi_to_hz(midi_val + float(slide))
        else:
            if raw_pb_env and len(raw_pb_env) >= 2:
                base_note_midi = float(note_obj.note) + transpose_val + note_cent
                raw_dur_b_for_env = max(1e-6, float(note_obj.duration_beats))
                env_pts: List[Tuple[float, float]] = []
                env_b_list: List[float] = []
                for b_off_raw, c_val in raw_pb_env:
                    b_scaled = max(0.0, (float(b_off_raw) / raw_dur_b_for_env) * float(dur_b))
                    if effective_file_timing and raw_dur_b_for_env > 0.0:
                        t_off_sec = (float(b_off_raw) / raw_dur_b_for_env) * float(dur_sec)
                    elif clock is not None and b_scaled > 0.0:
                        t_off_sec = max(0.0, clock.duration_to_seconds(b_scaled, from_beat=onset_b))
                    else:
                        t_off_sec = max(0.0, b_scaled * 0.5)
                    pt_midi = max(0.0, min(127.0, base_note_midi + (float(c_val) / 100.0)))
                    env_pts.append((t_off_sec, midi_to_hz(pt_midi)))
                    env_b_list.append(b_scaled)
                note_freq_env = tuple(env_pts)
                freq_env_beats = tuple(env_b_list)

        if slide_dur > 0:
            slide_dur_sec = (
                clock.duration_to_seconds(slide_dur, from_beat=onset_b)
                if clock is not None
                else float(slide_dur)
            )
        else:
            slide_dur_sec = 0.0

        att, dec, sus, rel = _resolve_midi_envelope_seconds(
            clock,
            note_start_time,
            onset_b,
            dur_sec,
            custom_attack,
            custom_decay,
            custom_sustain,
            custom_release,
        )

        event = NoteEvent(
            synth=resolved_synth,
            freq=note_freq,
            start_time=note_start_time,
            amp=note_amp,
            pan=res.pan,
            attack=att,
            decay=dec,
            sustain=sus,
            release=rel,
            sustain_level=sustain_level,
            cutoff=res.cutoff,
            cutoff_peak=res.cutoff_peak,
            cutoff_decay=res.cutoff_decay,
            res=res.res,
            extra_params=dict(res.evaluated_extra),
            fx_id=ctx.active_fx_id(res.bus, res.send),
            source=ctx.source_name,
            target_freq=note_target_freq,
            slide_dur=slide_dur_sec,
            bus=res.bus,
            seed=midi_note_seed,
            send=res.send,
            freq_env=note_freq_env,
            amp_env=note_amp_env,
            pan_env=res.pan_env,
            cutoff_env=res.cutoff_env,
            insert_bus=res.insert_bus,
            send_bus=res.send_bus,
            nominal_freq=nom_note_freq,
            humanize_cents=res._humanize_cents,
            requested_synth=requested_synth,
        )
        _attach_bus_amp_meta(event, res)
        event._clock = clock  # type: ignore[attr-defined]
        event._onset_beat = float(onset_b)  # type: ignore[attr-defined]
        event._gate_end_beat = float(gate_end_b)  # type: ignore[attr-defined]
        event._call_beat = float(base_beat)  # type: ignore[attr-defined]
        if clock is not None and hasattr(session, "_retimed_callbacks"):
            b_params = dict(res.beat_duration_params)
            eb_map = dict(res.env_beats) if res.env_beats else {}
            if freq_env_beats is not None:
                eb_map["freq_env"] = freq_env_beats
            sl_b = float(slide_dur)

            def _retime_midi(
                ev: NoteEvent = event,
                clk: Any = clock,
                ob: float = float(onset_b),
                db_val: float = float(dur_b),
                file_mode: bool = effective_file_timing,
                call_b: float = float(base_beat),
                rel_s: float = float(rel_start_sec),
                f_dur_s: float = float(dur_sec),
                c_att: Any = custom_attack,
                c_dec: Any = custom_decay,
                c_sus: Any = custom_sustain,
                c_rel: Any = custom_release,
                s_dur_b: float = sl_b,
                bp: Dict[str, float] = b_params,
                eb: Dict[str, Tuple[float, ...]] = eb_map,
            ) -> None:
                call_b = float(getattr(ev, "_call_beat", call_b))
                if file_mode:
                    ev.start_time = clk.beat_to_seconds(call_b) + rel_s
                    d_sec = f_dur_s
                    ob = clk.seconds_to_beat(ev.start_time)
                    ev._onset_beat = float(ob)  # type: ignore[attr-defined]
                    ev._gate_end_beat = float(clk.seconds_to_beat(ev.start_time + d_sec))  # type: ignore[attr-defined]
                else:
                    ob = float(getattr(ev, "_onset_beat", ob))
                    ev._gate_end_beat = float(ob + db_val)  # type: ignore[attr-defined]
                    ev.start_time = clk.beat_to_seconds(ob)
                    d_sec = clk.duration_to_seconds(db_val, from_beat=ob)
                ev.attack, ev.decay, ev.sustain, ev.release = _resolve_midi_envelope_seconds(
                    clk, ev.start_time, ob, d_sec, c_att, c_dec, c_sus, c_rel
                )
                if s_dur_b > 0:
                    ev.slide_dur = clk.duration_to_seconds(s_dur_b, from_beat=ob)
                if "cutoff_decay" in bp:
                    ev.cutoff_decay = clk.duration_to_seconds(bp["cutoff_decay"], from_beat=ob)
                for k in ("mod_decay", "vowel_dur", "vibrato_delay", "vibrato_onset"):
                    if k in bp:
                        ev.extra_params[k] = clk.duration_to_seconds(bp[k], from_beat=ob)
                for attr, beats_tuple in eb.items():
                    if attr == "vowel_env":
                        cur_v = ev.extra_params.get("vowel_env")
                        if cur_v is not None:
                            ev.extra_params["vowel_env"] = tuple(
                                (max(0.0, clk.duration_to_seconds(b_off, from_beat=ob)) if b_off > 0.0 else 0.0, val)
                                for b_off, (_, val) in zip(beats_tuple, cur_v)
                            )
                    else:
                        cur_e = getattr(ev, attr, None)
                        if cur_e is not None:
                            setattr(
                                ev,
                                attr,
                                tuple(
                                    (max(0.0, clk.duration_to_seconds(b_off, from_beat=ob)) if b_off > 0.0 else 0.0, val)
                                    for b_off, (_, val) in zip(beats_tuple, cur_e)
                                ),
                            )
                        if attr == "amp_env":
                            cur_ue = getattr(ev, "_unscaled_amp_env", None)
                            if cur_ue is not None:
                                ev._unscaled_amp_env = tuple(  # type: ignore[attr-defined]
                                    (max(0.0, clk.duration_to_seconds(b_off, from_beat=ob)) if b_off > 0.0 else 0.0, val)
                                    for b_off, (_, val) in zip(beats_tuple, cur_ue)
                                )
                session.backend.retime_event(ev)

            session._retimed_callbacks.append(_retime_midi)
        session.backend.schedule_note(event)
        scheduled_notes.append(
            MidiNote(
                note=sched_note,
                start_beat=float(onset_b),
                duration_beats=float(dur_b),
                start_time=float(note_start_time),
                duration=float(dur_sec),
                velocity=int(note_obj.velocity),
                channel=int(note_obj.channel),
                track=int(note_obj.track),
                pitch_bend_cents=float(sched_bend_cents),
                pitch_bend_env=sched_pb_env,
            )
        )

    if seq_dur_beats > 0.0:
        eff_seq_b = seq_dur_beats
        if quantize is not None and quantize > 0:
            q_val = float(quantize)
            eff_seq_b = max(q_val, round(eff_seq_b / q_val) * q_val)
        if eff_seq_b > max_end_beat:
            max_end_beat = eff_seq_b

    if effective_file_timing and seq_dur_sec > 0.0:
        groove = get_current_groove()
        groove_active = groove is not None and groove.is_active
        has_quantize = quantize is not None and quantize > 0
        sec_per_beat = (seq_dur_sec / seq_dur_beats) if (seq_dur_sec > 0.0 and seq_dur_beats > 0.0) else 0.5
        if groove_active and seq_dur_beats > 0.0:
            eff_seq_sec = _beat_to_file_seconds(groove.warp_time(max_end_beat, bar_origin=0.0), file_tempo_map, sec_per_beat)  # type: ignore[union-attr]
        elif has_quantize and seq_dur_beats > 0.0:
            eff_seq_sec = _beat_to_file_seconds(max_end_beat, file_tempo_map, sec_per_beat)
        else:
            eff_seq_sec = seq_dur_sec
        if eff_seq_sec > max_end_sec:
            max_end_sec = eff_seq_sec

    if advance and clock is not None:
        if effective_file_timing:
            if max_end_sec > 0.0:
                target_end_beat = clock.seconds_to_beat(base_start_time + max_end_sec)
                adv_beats = max(0.0, target_end_beat - base_beat)
                clock.advance_beats(adv_beats)
                if not getattr(clock, "_is_conductor", False) and hasattr(session, "_retimed_callbacks"):
                    prev_adv = [adv_beats]
                    events_after_idx = len(getattr(session.backend, "events", []))
                    samples_after_idx = len(getattr(session.backend, "sample_events", []))
                    adv_refs: List[List[float]] = getattr(clock, "_midi_adv_call_b_refs", None)  # type: ignore[assignment]
                    if adv_refs is None:
                        adv_refs = []
                        clock._midi_adv_call_b_refs = adv_refs  # type: ignore[attr-defined]
                    call_b_ref = [float(base_beat)]
                    adv_refs.append(call_b_ref)
                    adv_after_idx = len(adv_refs)

                    def _retime_midi_advance(
                        clk: Any = clock,
                        cb_ref: List[float] = call_b_ref,
                        end_s: float = float(max_end_sec),
                        pa: List[float] = prev_adv,
                        ev_idx: int = events_after_idx,
                        se_idx: int = samples_after_idx,
                        ar_idx: int = adv_after_idx,
                    ) -> None:
                        with clk._lock:
                            cb_val = cb_ref[0]
                            new_base_s = clk._beat_to_seconds_unlocked(cb_val)
                            new_target_b = clk._seconds_to_beat_unlocked(new_base_s + end_s)
                            new_adv = max(0.0, new_target_b - cb_val)
                            diff = new_adv - pa[0]
                            pa[0] = new_adv
                            if abs(diff) > 1e-9:
                                clk._logical_beats = max(0.0, clk._logical_beats + diff)
                                if hasattr(clk, "_nominal_beats"):
                                    clk._nominal_beats = max(0.0, clk._nominal_beats + diff)
                                clk._logical_seconds = clk._beat_to_seconds_unlocked(clk._logical_beats)
                                clk._shared_max_seconds[0] = max(
                                    (c._logical_seconds for c in clk._shared_clocks),
                                    default=clk._logical_seconds,
                                )
                        if abs(diff) > 1e-9:
                            for ev in getattr(session.backend, "events", [])[ev_idx:]:
                                if getattr(ev, "_clock", None) is clk and hasattr(ev, "_onset_beat"):
                                    ev._onset_beat = max(0.0, float(ev._onset_beat) + diff)  # type: ignore[attr-defined]
                                    if hasattr(ev, "_gate_end_beat"):
                                        ev._gate_end_beat = max(0.0, float(ev._gate_end_beat) + diff)  # type: ignore[attr-defined]
                                    if hasattr(ev, "_call_beat"):
                                        ev._call_beat = max(0.0, float(ev._call_beat) + diff)  # type: ignore[attr-defined]
                            for se in getattr(session.backend, "sample_events", [])[se_idx:]:
                                if getattr(se, "_clock", None) is clk and hasattr(se, "_onset_beat"):
                                    se._onset_beat = max(0.0, float(se._onset_beat) + diff)  # type: ignore[attr-defined]
                                    if hasattr(se, "_gate_end_beat"):
                                        se._gate_end_beat = max(0.0, float(se._gate_end_beat) + diff)  # type: ignore[attr-defined]
                            for ref in getattr(clk, "_midi_adv_call_b_refs", [])[ar_idx:]:
                                ref[0] = max(0.0, ref[0] + diff)

                    session._retimed_callbacks.append(_retime_midi_advance)
        elif max_end_beat > 0:
            groove = get_current_groove()
            if groove is not None and groove.is_active:
                clock.advance_beats(
                    groove.warp_time(max_end_beat, bar_origin=0.0),
                    nominal_beats=max_end_beat,
                )
                if abs(clock.logical_beats - clock._nominal_beats) <= 1e-9:
                    clock._cycle_end_beat = 0.0
                else:
                    clock._cycle_end_beat = groove.cycle_end(clock._nominal_beats)
            else:
                clock.advance_beats(max_end_beat)

    return scheduled_notes


# Export music theory helpers directly to DSL
chord = get_chord
scale = get_scale
