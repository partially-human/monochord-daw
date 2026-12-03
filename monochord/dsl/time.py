"""Timing, tempo, groove, markers, cues, and time signature operations."""

import contextlib
from contextlib import contextmanager
from dataclasses import replace
import math
import os
import random
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import warnings

from monochord.core.clock import Clock
from monochord.core.groove import Groove, derive_humanize_seed, resolve_groove, set_bar_context_provider
from monochord.core.tempo import TempoMap
from monochord.dsl.context import (
    get_timeline_context,
    pop_timeline_context,
    push_timeline_context,
    set_timeline_context,
)
from monochord.dsl.threads import _is_in_thread, _rng, get_session


def get_current_clock() -> Clock:
    """Returns the thread-local clock if inside a thread, or the active session clock.

    Example:
        >>> clk = get_clock()
        >>> b0 = beat()
        >>> attack_beats = clk.seconds_to_beat(clk.beat_to_seconds(b0) + 0.015) - b0
    """
    ctx = get_timeline_context()
    if ctx.clock is not None:
        return ctx.clock
    return get_session().clock


get_clock = get_current_clock


def get_current_tempo_map() -> Optional[TempoMap]:
    """Returns the active TempoMap on the current clock, or None if fixed BPM."""
    ctx = get_timeline_context()
    if ctx.tempo_map is not None:
        return ctx.tempo_map
    clock = ctx.clock or get_session().clock
    return getattr(clock, "tempo_map", None)


def get_current_groove() -> Optional[Groove]:
    """Returns the active thread-local Groove or session default Groove, or None if straight."""
    return get_timeline_context().groove


def use_bpm(bpm: float) -> None:
    """Sets the tempo in Beats Per Minute (BPM).

    Example:
        >>> use_bpm(130)
    """
    get_current_clock().set_bpm(bpm)
    curr = get_timeline_context()
    set_timeline_context(replace(curr, bpm=float(bpm), tempo_map=None))
    bpm_str = (
        f"{bpm:g}"
        if isinstance(bpm, (int, float)) and not isinstance(bpm, bool)
        else repr(bpm)
    )
    get_session()._record_pre_track_call(f"use_bpm({bpm_str})")


def beat() -> float:
    """Returns the current logical position in beats on the active timeline.

    Example:
        >>> assert beat() == 240
    """
    clock = get_current_clock()
    b = float(clock.logical_beats) if clock is not None else 0.0
    nearest = round(b)
    if abs(b - nearest) < 1e-9:
        return float(nearest)
    return round(b, 9)


@contextmanager
def with_bpm(bpm: float):
    """Runs the block at another tempo, then restores the previous one.

    Example:
        >>> with with_bpm(60):
        ...     play("C4"); sleep(1)
    """
    session = get_session()
    clock = get_current_clock()
    prev_bpm = clock._bpm
    prev_map = clock.tempo_map
    curr = get_timeline_context()
    push_timeline_context(replace(curr, bpm=float(bpm), tempo_map=None))
    prev_seg = getattr(clock, "_tempo_history", [None])[-1]
    prev_custom = getattr(prev_seg, "custom", False) if prev_seg is not None else False
    prev_seg_start = (
        getattr(prev_seg, "start_beat", 0.0) if prev_seg is not None else 0.0
    )
    prev_map_start = (
        getattr(prev_seg, "map_start_beat", 0.0) if prev_seg is not None else 0.0
    )
    enter_beat = clock.logical_beats
    enter_clocks = set(getattr(clock, "_shared_clocks", []))
    enter_retimed_len = len(getattr(session, "_retimed_callbacks", []))
    clock.set_bpm(bpm)
    try:
        yield
    finally:
        pop_timeline_context()
        if clock.logical_beats <= enter_beat + 1e-9:
            if getattr(clock, "_is_conductor", False):
                for c in getattr(clock, "_shared_clocks", []):
                    if c not in enter_clocks:
                        for s in getattr(c, "_tempo_history", []):
                            s.custom = True
            if hasattr(session, "_retimed_callbacks"):
                del session._retimed_callbacks[enter_retimed_len:]
        if prev_map is not None:
            elapsed_beats = clock.logical_beats - prev_seg_start
            resume_map_beat = prev_map_start + elapsed_beats
            clock.set_tempo_map(
                prev_map,
                map_start_beat=resume_map_beat,
                _restored=True,
                _custom=prev_custom,
            )
        else:
            clock.set_bpm(prev_bpm, _restored=True, _custom=prev_custom)


class groove(contextlib.ContextDecorator):
    """Context manager and decorator for applying groove/swing and ensemble humanization to a musical block.

    Supports preset names ('straight', 'light_swing', 'swing', 'triplet'),
    direct swing ratios (e.g. 0.58), custom grids ('8th', '16th', 0.5, 0.25),
    microtiming jitter, and per-note pitch/amplitude humanization.

    Under `groove(jitter=..., humanize_amp=..., humanize_cents=...)`, each individual
    note or sample onset (`play`, `play_hz`, `sample`, `sample_instrument`, and each
    chord note) receives an independent edit-local timing offset in beats and
    amplitude/pitch variation (seeded from session seed, thread name, onset beat, and
    pitch rather than sequential RNG order, while `rand()`/`choose()` remain sequential)
    without advancing the logical beat clock. Renders stay byte-identical per script and
    seed within a version.

    Note on `downbeat_lock`:
        `downbeat_lock=True` (default) locks `sleep()` grid arrivals to cycle boundaries
        so the logical beat clock and `section("name", bars=N)` boundaries never drift on
        downbeats. Per-onset jitter does not advance the logical clock and therefore
        applies on all beats, including downbeats (ignoring `downbeat_lock`), so chords
        and multi-thread ensembles playing on downbeats are spread naturally.

    Args:
        name_or_groove: Preset name, Groove instance, or swing ratio (float/int).
        ratio: Swing ratio (e.g. 0.58, 0.667).
        grid: Swing grid subdivision ('8th', '16th', 0.5, 0.25).
        jitter: Micro-timing jitter in beats (applied to per-note/sample onsets on all beats and to offbeat `sleep()` steps).
        humanize_cents: Microtonal pitch detune in cents (±cents per note).
        humanize_amp: Amplitude variation fraction (±fraction per note/sample).
        humanize: Shortcut for jitter (if <= 0.5) or pitch detune (if > 0.5).
        downbeat_lock: Keep `sleep()` downbeat arrivals locked to cycle boundaries while pocketing offbeats; per-onset jitter still applies on all beats.

    Examples:
        >>> with groove("swing"):
        ...     play(60); sleep(0.5); play(62); sleep(0.5)
        >>> with groove(0.58, grid="8th"):
        ...     play(60); sleep(0.5); play(62); sleep(0.5)
        >>> @groove(0.58, grid="16th", jitter=0.008)
        ... def drums():
        ...     sample("kick"); sleep(0.25)
    """

    def __init__(
        self,
        name_or_groove: Union[str, Groove, float, int] = "straight",
        ratio: Optional[Union[float, int]] = None,
        grid: Optional[Union[float, int, str]] = None,
        jitter: Optional[float] = None,
        humanize_cents: Optional[float] = None,
        humanize_amp: Optional[float] = None,
        humanize: Optional[float] = None,
        downbeat_lock: Optional[bool] = None,
        **kwargs: Any,
    ):
        if isinstance(name_or_groove, (int, float)) and not isinstance(
            name_or_groove, bool
        ):
            actual_ratio = name_or_groove if ratio is None else ratio
            actual_grid = grid if grid is not None else 0.5
            groove_kwargs: Dict[str, Any] = {
                "ratio": actual_ratio,
                "grid": actual_grid,
            }
            if jitter is not None:
                groove_kwargs["jitter"] = jitter
            if humanize_cents is not None:
                groove_kwargs["humanize_cents"] = humanize_cents
            if humanize_amp is not None:
                groove_kwargs["humanize_amp"] = humanize_amp
            if humanize is not None:
                groove_kwargs["humanize"] = humanize
            if downbeat_lock is not None:
                groove_kwargs["downbeat_lock"] = downbeat_lock
            groove_kwargs.update(kwargs)
            self.groove = Groove(**groove_kwargs)
        elif isinstance(name_or_groove, (Groove, str)):
            overrides = {}
            if ratio is not None:
                overrides["ratio"] = ratio
            if grid is not None:
                overrides["grid"] = grid
            if jitter is not None:
                overrides["jitter"] = jitter
            if humanize_cents is not None:
                overrides["humanize_cents"] = humanize_cents
            if humanize_amp is not None:
                overrides["humanize_amp"] = humanize_amp
            if humanize is not None:
                overrides["humanize"] = humanize
            if downbeat_lock is not None:
                overrides["downbeat_lock"] = downbeat_lock
            overrides.update(kwargs)
            self.groove = resolve_groove(name_or_groove, **overrides)
        else:
            raise TypeError(
                f"Expected preset name, Groove instance, or swing ratio, got {type(name_or_groove).__name__}"
            )

    def __enter__(self) -> "groove":
        curr = get_timeline_context()
        self.groove.reset()
        g = self.groove.copy()
        push_timeline_context(replace(curr, groove=g))
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        pop_timeline_context()
        return False




def use_groove(
    name_or_groove: Optional[Union[str, Groove, float, int]] = "straight",
    ratio: Optional[Union[float, int]] = None,
    grid: Optional[Union[float, int, str]] = None,
    jitter: Optional[float] = None,
    humanize_cents: Optional[float] = None,
    humanize_amp: Optional[float] = None,
    humanize: Optional[float] = None,
    downbeat_lock: Optional[bool] = None,
    **kwargs: Any,
) -> Optional[Groove]:
    """Activates a groove or swing preset globally in the current thread or session.

    Passing `None` clears the active groove and restores straight timing.

    Under an active groove with `jitter`, `humanize_amp`, or `humanize_cents`, each
    individual note or sample onset (`play`, `play_hz`, `sample`, `sample_instrument`,
    and each chord note) receives an edit-local timing offset in beats and amplitude/pitch
    variation (seeded from session seed, thread name, onset beat, and pitch rather than
    sequential RNG order, while `rand()`/`choose()` remain sequential) without advancing
    the logical beat clock. `downbeat_lock=True` (default) locks `sleep()` grid arrivals
    to cycle boundaries so the logical clock never drifts, while per-onset jitter still
    spreads notes and chords on all beats including downbeats. Renders stay byte-identical
    per script and seed within a version.

    Args:
        name_or_groove: Preset name ('straight', 'light_swing', 'swing', 'triplet'),
            Groove instance, swing ratio number (e.g. 0.58), or None to clear the active groove.
        ratio: Swing ratio (e.g. 0.58 for swing, 0.667 for triplet).
        grid: Swing grid subdivision ('8th', '16th', 0.5, 0.25).
        jitter: Micro-timing jitter in beats (applied to per-note/sample onsets on all beats and to offbeat `sleep()` steps).
        humanize_cents: Microtonal pitch detune in cents (±cents per note).
        humanize_amp: Amplitude variation fraction (±fraction per note/sample).
        humanize: Shortcut for jitter or pitch detune.
        downbeat_lock: Lock `sleep()` downbeats to grid while pocketing offbeats; per-onset jitter still applies on all beats.

    Returns:
        The activated Groove instance, or None if cleared.

    Examples:
        >>> use_groove("swing")
        >>> use_groove(0.58)
        >>> use_groove(0.58, grid="16th", jitter=0.008)
        >>> use_groove(None)
    """
    if name_or_groove is None:
        curr = get_timeline_context()
        set_timeline_context(replace(curr, groove=None))
        if not _is_in_thread():
            get_session().default_groove = None
        return None

    g = groove(
        name_or_groove=name_or_groove,
        ratio=ratio,
        grid=grid,
        jitter=jitter,
        humanize_cents=humanize_cents,
        humanize_amp=humanize_amp,
        humanize=humanize,
        downbeat_lock=downbeat_lock,
        **kwargs,
    ).groove

    curr = get_timeline_context()
    set_timeline_context(replace(curr, groove=g))
    if not _is_in_thread():
        get_session().default_groove = g
    return g


class straight(contextlib.ContextDecorator):
    """Context manager or decorator to temporarily suspend swing/groove and play straight timing.

    Examples:
        >>> with groove(0.58):
        ...     play(60); sleep(0.5)
        ...     with straight():
        ...         play(62); sleep(0.5)  # straight 0.5
        ...     play(64); sleep(0.5)      # swung again
    """

    def __enter__(self) -> "straight":
        curr = get_timeline_context()
        push_timeline_context(replace(curr, groove=None))
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        pop_timeline_context()
        return False


def use_tempo_map(
    points_or_map: Optional[Union[TempoMap, Sequence[Tuple[float, float]]]] = None,
    curve: str = "cosine",
    **kwargs: Any,
) -> Optional[TempoMap]:
    """Activates a continuous tempo map on the current clock.
    When control points start at beat `0` (`[(0, bpm0), ...]`), `beat` offsets are relative to
    the `use_tempo_map(...)` call beat (`0` = call beat); when the first point has `beat > 0`,
    points are evaluated at absolute timeline beats (holding the initial BPM before the first point).
    Curves: 'cosine' ('smooth', 'ease_in_out'), 'linear', 'step', 'ease_in', 'ease_out'.

    Converts musical beats to physical performance seconds by integrating:
        T(b) = integral_0^b (60.0 / BPM(u)) du

    Ensures sample-accurate multi-thread temporal lockstep through rubato and tempo changes.

    Args:
        points_or_map: TempoMap instance or sequence of (beat, bpm) control points in
            non-decreasing beat order (bpm in (0, 10000]; repeating a beat `(b, bpm1), (b, bpm2)`
            produces an instantaneous jump). When the first point is at beat `0` (`[(0, bpm0), ...]`),
            `beat` offsets are relative to the `use_tempo_map(...)` call beat; when the first point
            has `beat > 0`, points are evaluated at absolute timeline beats (holding `bpm0` before
            the first point). Passing None clears it.
        curve: Interpolation curve ('cosine', 'linear', 'step', 'ease_in', 'ease_out', 'ease_in_out', 'smooth').
        **kwargs: Additional options (e.g. step=0.01).

    Returns:
        The activated TempoMap instance, or None if cleared.

    Example:
        >>> use_tempo_map([(0, 56), (16, 72), (32, 60)], curve="cosine")
        >>> use_tempo_map(None)  # clear active tempo map
    """
    clock = get_current_clock()
    curr = get_timeline_context()
    if points_or_map is None:
        clock.set_tempo_map(None)
        set_timeline_context(replace(curr, tempo_map=None))
        return None
    if isinstance(points_or_map, TempoMap):
        tm = points_or_map
    else:
        tm = TempoMap(points_or_map, curve=curve, **kwargs)
    clock.set_tempo_map(tm)
    set_timeline_context(replace(curr, tempo_map=tm))
    return tm


class tempo_map(contextlib.ContextDecorator):
    """Context manager and decorator for applying a continuous tempo map to a block.
    When control points start at beat `0` (`[(0, bpm0), ...]`), `beat` offsets are relative to
    the `with tempo_map(...):` block's entry beat (`0` = block entry, so `[(0, 60), (8, 120)]`
    entered at beat 8 ramps over timeline beats 8..16); when the first point has `beat > 0`,
    points are evaluated at absolute timeline beats (holding `bpm0` before the first point).
    Curves: 'cosine' ('smooth', 'ease_in_out'), 'linear', 'step', 'ease_in', 'ease_out'.

    Args:
        points_or_map: TempoMap instance or sequence of (beat, bpm) control points in
            non-decreasing beat order (bpm in (0, 10000]; repeating a beat `(b, bpm1), (b, bpm2)`
            produces an instantaneous jump). When the first point is at beat `0` (`[(0, bpm0), ...]`),
            `beat` offsets are relative to the `with tempo_map(...):` block's entry beat (`0` = block
            entry); when the first point has `beat > 0`, points are evaluated at absolute timeline
            beats (holding `bpm0` before the first point).
        curve: Interpolation curve ('cosine', 'linear', 'step', 'ease_in', 'ease_out', 'ease_in_out', 'smooth').
        **kwargs: Additional options passed to TempoMap.

    Examples:
        >>> with tempo_map([(0, 60), (8, 120)], curve="cosine"):
        ...     play(60); sleep(1)
        >>> @tempo_map([(0, 80), (16, 140)])
        ... def intro():
        ...     ...
    """

    def __init__(
        self,
        points_or_map: Union[TempoMap, Sequence[Tuple[float, float]]],
        curve: str = "cosine",
        **kwargs: Any,
    ):
        if isinstance(points_or_map, TempoMap):
            self.tempo_map = points_or_map
        else:
            self.tempo_map = TempoMap(points_or_map, curve=curve, **kwargs)
        self._prev_bpm: Optional[float] = None
        self._prev_map: Optional[TempoMap] = None
        self._state_stack: List[Tuple[Any, ...]] = []
        self._entered: bool = False
        self._decorated: bool = False
        self._warned_unentered: bool = False
        self._line: Optional[int] = None
        try:
            pkg_prefix = (
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/") + "/"
            )
            frame = sys._getframe(1)
            while frame:
                fn = frame.f_code.co_filename
                is_internal = (
                    bool(fn)
                    and not fn.startswith("<")
                    and os.path.abspath(fn).replace("\\", "/").startswith(pkg_prefix)
                )
                if fn.endswith("contextlib.py") or is_internal:
                    frame = frame.f_back
                else:
                    break
            if frame:
                self._line = frame.f_lineno
        except Exception:
            pass
        session = get_timeline_context().session or get_session()
        if hasattr(session, "_tempo_maps"):
            session._tempo_maps.append(self)

    def __call__(self, func: Callable[..., Any]) -> Callable[..., Any]:
        self._decorated = True
        return super().__call__(func)

    def __enter__(self) -> TempoMap:
        self._entered = True
        session = get_session()
        clock = get_current_clock()
        self._prev_bpm = clock._bpm
        self._prev_map = clock.tempo_map
        prev_seg = getattr(clock, "_tempo_history", [None])[-1]
        prev_custom = getattr(prev_seg, "custom", False) if prev_seg is not None else False
        enter_beat = clock.logical_beats
        enter_clocks = set(getattr(clock, "_shared_clocks", []))
        enter_retimed_len = len(getattr(session, "_retimed_callbacks", []))
        self._state_stack.append(
            (self._prev_bpm, self._prev_map, prev_custom, enter_beat, enter_clocks, enter_retimed_len)
        )
        curr = get_timeline_context()
        push_timeline_context(replace(curr, tempo_map=self.tempo_map, bpm=clock._bpm))
        clock.set_tempo_map(self.tempo_map)
        return self.tempo_map

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        pop_timeline_context()
        restored = get_timeline_context()
        session = get_session()
        clock = get_current_clock()
        if self._state_stack:
            prev_bpm, prev_map, prev_custom, enter_beat, enter_clocks, enter_retimed_len = (
                self._state_stack.pop()
            )
        else:
            prev_bpm, prev_map, prev_custom, enter_beat, enter_clocks, enter_retimed_len = (
                self._prev_bpm,
                self._prev_map,
                False,
                clock.logical_beats,
                set(),
                len(getattr(session, "_retimed_callbacks", [])),
            )
        if clock.logical_beats <= enter_beat + 1e-9:
            if getattr(clock, "_is_conductor", False):
                for c in getattr(clock, "_shared_clocks", []):
                    if c not in enter_clocks:
                        for s in getattr(c, "_tempo_history", []):
                            s.custom = True
            if hasattr(session, "_retimed_callbacks"):
                del session._retimed_callbacks[enter_retimed_len:]
        if restored.tempo_map is not None:
            clock.set_tempo_map(restored.tempo_map, _restored=True, _custom=prev_custom)
        elif prev_map is not None:
            clock.set_tempo_map(prev_map, _restored=True, _custom=prev_custom)
        else:
            target_bpm = restored.bpm if restored.bpm is not None else prev_bpm
            clock.set_bpm(target_bpm, _restored=True, _custom=prev_custom)
        return False


def _check_unentered_tempo_maps(session: Any) -> List[str]:
    """Warn when a `tempo_map(...)` context manager was created on `session` but never entered."""
    tmaps = getattr(session, "_tempo_maps", None)
    if not tmaps:
        return []
    warnings_out: List[str] = []
    for tm in list(tmaps):
        if not getattr(tm, "_entered", False) and not getattr(tm, "_warned_unentered", False):
            tm._warned_unentered = True
            line = getattr(tm, "_line", None)
            prefix = f"line {line}: " if line is not None else ""
            msg = (
                f"{prefix}tempo_map(...) was created but never entered; "
                f"use 'with tempo_map([...]):' or 'use_tempo_map([...])'"
            )
            if msg not in warnings_out:
                warnings_out.append(msg)
            if hasattr(session, "warnings") and msg not in session.warnings:
                session.warnings.append(msg)
    return warnings_out





def _calc_envelope_seconds(
    clock: Any,
    attack: float,
    decay: float,
    sustain: float,
    release: float,
    from_beat: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """Computes physical seconds for ADSR envelope stages chained across the timeline."""
    for stage_name, stage_val in (
        ("attack", attack),
        ("decay", decay),
        ("sustain", sustain),
        ("release", release),
    ):
        if isinstance(stage_val, bool) or not isinstance(stage_val, (int, float)):
            raise ValueError(f"{stage_name} must be a finite number >= 0.0, got {stage_val!r}")
        sf = float(stage_val)
        if not math.isfinite(sf) or sf < 0.0:
            raise ValueError(f"{stage_name} must be >= 0.0, got {stage_val!r}")
    if hasattr(clock, "envelope_to_seconds"):
        return clock.envelope_to_seconds(attack, decay, sustain, release, from_beat=from_beat)
    tm = getattr(clock, "tempo_map", None)
    if tm is not None:
        b0 = clock.logical_beats if from_beat is None else float(from_beat)
        b_att = b0 + max(0.0, float(attack))
        b_dec = b_att + max(0.0, float(decay))
        b_sus = b_dec + max(0.0, float(sustain))
        b_rel = b_sus + max(0.0, float(release))

        t0 = tm.beat_to_seconds(b0)
        t_att = tm.beat_to_seconds(b_att)
        t_dec = tm.beat_to_seconds(b_dec)
        t_sus = tm.beat_to_seconds(b_sus)
        t_rel = tm.beat_to_seconds(b_rel)

        return (
            max(0.0, t_att - t0),
            max(0.0, t_dec - t_att),
            max(0.0, t_sus - t_dec),
            max(0.0, t_rel - t_sus),
        )
    else:
        return (
            clock.beats_to_seconds(attack) if attack > 0 else 0.0,
            clock.beats_to_seconds(decay) if decay > 0 else 0.0,
            clock.beats_to_seconds(sustain) if sustain > 0 else 0.0,
            clock.beats_to_seconds(release) if release > 0 else 0.0,
        )


def use_time_signature(
    numerator_or_beats: Union[int, float, str, Tuple[int, int], Sequence[int]],
    denominator: Optional[int] = None,
) -> None:
    """Sets how many beats `bars()`, `section()`, and exported MIDI count per bar (default 4/4).

    Accepts:
        - `use_time_signature(3)`       -> 3/4 time (3 beats per bar)
        - `use_time_signature(3, 4)`    -> 3/4 time (3 beats per bar)
        - `use_time_signature("12/8")`  -> 12/8 compound time (6 beats per bar)
        - `use_time_signature(12, 8)`   -> 12/8 compound time (6 beats per bar)
        - `use_time_signature((6, 8))`  -> 6/8 compound time (3 beats per bar)

    Examples:
        >>> use_time_signature(3)  # waltz: bars(8) == 24 beats
        >>> use_time_signature(12, 8)  # 12 eighth pulses = 6.0 quarter beats per bar
    """
    if denominator is not None:
        try:
            num = int(numerator_or_beats)
            den = int(denominator)
        except (ValueError, TypeError):
            raise ValueError(f"Invalid time signature: {numerator_or_beats!r}, {denominator!r}")
        if num <= 0 or den <= 0:
            raise ValueError(f"Time signature numerator and denominator must be positive, got ({num}, {den})")
        beats_per_bar = float(num) * (4.0 / float(den))
    elif isinstance(numerator_or_beats, str):
        if "/" in numerator_or_beats:
            parts = numerator_or_beats.split("/")
            if len(parts) != 2:
                raise ValueError(f"Invalid time signature string: {numerator_or_beats!r}")
            try:
                num, den = int(parts[0].strip()), int(parts[1].strip())
            except ValueError:
                raise ValueError(f"Invalid time signature string: {numerator_or_beats!r}")
            if num <= 0 or den <= 0:
                raise ValueError(f"Time signature numerator and denominator must be positive, got ({num}, {den})")
            beats_per_bar = float(num) * (4.0 / float(den))
        else:
            try:
                val = float(numerator_or_beats)
            except ValueError:
                raise ValueError(f"Invalid time signature string: {numerator_or_beats!r}")
            if val <= 0:
                raise ValueError(f"beats_per_bar must be positive, got {numerator_or_beats}")
            num = int(val)
            den = 4
            beats_per_bar = val
    elif isinstance(numerator_or_beats, (tuple, list)):
        if len(numerator_or_beats) != 2:
            raise ValueError(f"Expected (numerator, denominator), got {numerator_or_beats!r}")
        try:
            num, den = int(numerator_or_beats[0]), int(numerator_or_beats[1])
        except (ValueError, TypeError):
            raise ValueError(f"Invalid time signature tuple: {numerator_or_beats!r}")
        if num <= 0 or den <= 0:
            raise ValueError(f"Time signature numerator and denominator must be positive, got ({num}, {den})")
        beats_per_bar = float(num) * (4.0 / float(den))
    elif isinstance(numerator_or_beats, (int, float)):
        val = float(numerator_or_beats)
        if val <= 0:
            raise ValueError(f"beats_per_bar must be positive, got {numerator_or_beats}")
        num = int(val)
        den = 4
        beats_per_bar = val
    else:
        raise TypeError(f"Invalid time signature type: {type(numerator_or_beats).__name__}")

    clock = get_current_clock()
    if hasattr(clock, "set_time_signature"):
        clock.set_time_signature(num, den, beats_per_bar=float(beats_per_bar))
    active_groove = get_current_groove()
    if active_groove is not None:
        active_groove.reset()
    if not _is_in_thread():
        session = get_session()
        if getattr(session, "default_groove", None) is not None:
            session.default_groove.reset()
        session.beats_per_bar = float(beats_per_bar)
        session.time_signature = (num, den)
        if getattr(session, "_in_run_track", False) and getattr(session, "warnings", None):
            session.warnings = [
                w
                for w in session.warnings
                if not (
                    w.startswith("use_time_signature(")
                    and w.endswith("before run_track() is ignored; call it inside the block")
                )
            ]
        arg_str = (
            repr(numerator_or_beats)
            if denominator is None
            else f"{numerator_or_beats!r}, {denominator!r}"
        )
        session._record_pre_track_call(f"use_time_signature({arg_str})")


def _current_bar_context(beat: Optional[float] = None) -> Tuple[float, float]:
    clock = get_current_clock()
    session = get_session()
    clock_bpb = getattr(clock, "beats_per_bar", None)
    clock_origin = float(getattr(clock, "bar_origin", 0.0))
    session_ts = getattr(session, "time_signature", (4, 4))
    expected_session_bpb = float(session_ts[0]) * (4.0 / float(session_ts[1]))
    actual_session_bpb = float(getattr(session, "beats_per_bar", 4.0))
    if (
        abs(actual_session_bpb - expected_session_bpb) > 1e-4
        and (clock_bpb is None or abs(float(clock_bpb) - actual_session_bpb) > 1e-4)
        and not _is_in_thread()
    ):
        return actual_session_bpb, 0.0
    if (
        beat is not None
        and beat < clock_origin - 1e-6
        and hasattr(clock, "_lookup_time_signature_unlocked")
        and hasattr(clock, "_lookup_bar_origin_unlocked")
    ):
        with clock._lock:
            _, bpb = clock._lookup_time_signature_unlocked(beat)
            orig = clock._lookup_bar_origin_unlocked(beat)
        return float(bpb), float(orig)
    if clock_bpb is not None:
        return float(clock_bpb), clock_origin
    return actual_session_bpb, 0.0


set_bar_context_provider(_current_bar_context)


def _current_beats_per_bar() -> float:
    return _current_bar_context()[0]


class _BarsFloat(float):
    """Lightweight `float` returned by `bars()` outside `run_track()`, carrying the bar count.

    Transparent as a normal `float` (including JSON serialization and arithmetic, which
    yields a plain `float`), while allowing `run_track(length=bars(N))` to resolve `N`
    against the track's active `use_time_signature(...)` at block exit.
    """

    _bar_count: float
    _deferred: bool

    def __new__(cls, beats: float, bar_count: float, deferred: bool = True) -> "_BarsFloat":
        obj = super().__new__(cls, beats)
        obj._bar_count = float(bar_count)
        obj._deferred = bool(deferred)
        return obj


def bars(n: float = 1.0) -> float:
    """Converts bars to beats using the current time signature, for `sleep(bars(2))`.

    When passed directly to `run_track(length=bars(N))` (or `beats=bars(N)`), `N` is
    resolved against the track's active `use_time_signature(...)` inside the block.

    Example:
        >>> sleep(bars(4))  # four bars of 4/4 = 16 beats
    """
    session = get_session()
    bpb = _current_beats_per_bar()
    n_f = float(n)
    beats = n_f * bpb
    if not getattr(session, "_in_run_track", False) and not _is_in_thread():
        session._pre_track_bars_used = True
        return _BarsFloat(beats, bar_count=n_f, deferred=True)
    return beats


@contextmanager
def section(name: str, bars: Optional[float] = None, beats: Optional[float] = None):
    """Marks a named part of the song and makes it exactly `bars` (or `beats`) long.

    Semantics:
    1. Automatic advance: On exit the timeline automatically advances to the end of the
       section. Sections placed sequentially one after another do not need
       manual `sleep` between them.
    2. Conductor pattern: When the main timeline acts as a conductor while child `@in_thread`
       workers perform parts, the main section body should just `pass` or `sleep(bars(N))`
       to pace the conductor clock.
    3. `beats` vs `bars`: Use `section(bars=N)` for standard meters (e.g. 4/4); use
       `section(beats=N)` when working with odd or non-standard time signatures (e.g. 5/4, 7/8).
    4. Boundary validation: If the body runs past the section length by more than 1e-6 beats
       (~1 microsecond), it raises a ValueError. Sections are included in `monochord render` reports.

    Example:
        >>> with section("verse", bars=8):
        ...     play("C4")  # the rest of the 8 bars is filled with silence
        >>> with section("conductor_groove", bars=16):
        ...     pass  # conductor timeline automatically advances to bar 24 on exit
    """
    if (bars is None) == (beats is None):
        raise TypeError("section() needs exactly one of bars= or beats=")
    session = get_session()
    clock = get_current_clock()
    length = float(beats) if beats is not None else float(bars) * _current_beats_per_bar()
    if length <= 0:
        raise ValueError(f"section '{name}' must have a positive length, got {length:g} beats")
    start = clock.logical_beats
    end = start + length
    start_seconds = clock.logical_seconds
    sec_meta = {
        "name": name,
        "start_beat": round(start, 6),
        "end_beat": round(end, 6),
    }
    if hasattr(session, "_active_sections"):
        session._active_sections.append(sec_meta)
    try:
        yield
    finally:
        if hasattr(session, "_active_sections") and session._active_sections and session._active_sections[-1] is sec_meta:
            session._active_sections.pop()
    over = clock.logical_beats - end
    if over > 1e-6:
        raise ValueError(
            f"section '{name}' is {length:g} beats long but its body ran {over:g} beats past the end"
        )
    delta = end - clock.logical_beats
    if delta > 0:
        clock.advance_beats(delta)
    session.sections.append({
        "name": name,
        "start_beat": round(start, 6),
        "end_beat": round(end, 6),
        "start_seconds": round(start_seconds, 3),
        "end_seconds": round(clock.logical_seconds, 3),
        "_start_seconds": start_seconds,
        "_end_seconds": clock.logical_seconds,
    })


def _straight_step_delta(clock: Clock, dt: float) -> float:
    """Computes the clock beat delta for a straight step of `dt` nominal beats.

    When the clock was displaced from its nominal beat by an active groove,
    smoothly rejoins the straight grid by the end of the active swing cycle.
    """
    if dt <= 0:
        return 0.0
    cur_clock = clock.logical_beats
    cur_nom = getattr(clock, "_nominal_beats", cur_clock)
    if abs(cur_clock - cur_nom) <= 1e-9:
        return float(dt)
    target_nom = cur_nom + float(dt)
    c1 = getattr(clock, "_cycle_end_beat", 0.0)
    if c1 <= cur_nom + 1e-9 or c1 <= cur_clock + 1e-9 or target_nom >= c1 - 1e-9:
        target_clock = target_nom
    else:
        alpha = (target_nom - cur_nom) / (c1 - cur_nom)
        target_clock = cur_clock + alpha * (c1 - cur_clock)
    return max(1e-5, target_clock - cur_clock)


def sleep(beats: float = 1.0) -> None:
    """Advances the musical timeline by a given number of beats.

    In live streams, paces the playback thread ahead of time. In offline tracks,
    advances the logical clock. If a groove or swing grid is active, warps the nominal
    beats according to the swing ratio and microtiming jitter.

    Example:
        >>> sleep(0.5)  # Rest or space for an eighth note
    """
    clock = get_current_clock()
    if beats < 0:
        clock.advance_beats(beats)
        return
    if beats == 0:
        return
    groove = get_current_groove()
    cur_clock = clock.logical_beats
    cur_nom = getattr(clock, "_nominal_beats", cur_clock)
    c1_prev = getattr(clock, "_cycle_end_beat", 0.0)
    if groove is not None and groove.is_active:
        step_rng: Optional[random.Random] = None
        if groove.jitter > 0.0:
            ctx = get_timeline_context()
            sess = get_session()
            ctx_h_seed = getattr(ctx, "humanize_seed", None)
            h_seed = (
                int(ctx_h_seed)
                if ctx_h_seed is not None
                else int(getattr(sess, "seed", getattr(ctx, "rng_seed", 0)))
            )
            t_name = ctx.source_name or "main"
            target_nom = round(float(cur_nom + float(beats)), 6) + 0.0
            counts = getattr(sess, "_humanize_onset_counts", None)
            if counts is not None:
                key = (h_seed, t_name, target_nom, "sleep")
                idx = counts.get(key, 0)
                counts[key] = idx + 1
            else:
                idx = 0
            step_rng = random.Random(
                derive_humanize_seed(h_seed, t_name, target_nom, "sleep", idx)
            )
        delta = groove.step_delta(
            cur_clock,
            beats,
            rng=step_rng,
            nominal_beat=cur_nom,
            cycle_end_beat=c1_prev if c1_prev > cur_nom + 1e-9 else None,
        )
        clock.advance_beats(delta, nominal_beats=beats)
        if abs(clock.logical_beats - clock._nominal_beats) <= 1e-9:
            clock._cycle_end_beat = 0.0
        else:
            c1_new = groove.cycle_end(clock._nominal_beats)
            if groove._displaced_until is not None and groove._displaced_until > c1_new:
                c1_new = groove._displaced_until
            clock._cycle_end_beat = c1_new
    else:
        delta = _straight_step_delta(clock, beats)
        clock.advance_beats(delta, nominal_beats=beats)
        if abs(clock.logical_beats - clock._nominal_beats) <= 1e-9:
            clock._cycle_end_beat = 0.0


def tuplet(notes: Sequence[Any], in_beats: float = 1.0) -> List[Tuple[Any, float]]:
    """Divides `in_beats` evenly among `notes`, returning a list of (note, duration_beats) tuples.

    Useful for swing triplets, quintuplets, or modernist polyrhythms. The resulting tuples
    can be passed directly to `Voice.play_line()`.

    Args:
        notes: Sequence of pitch names, MIDI numbers, chords, or rests (None, 'r', ':rest').
        in_beats: Total span in beats (default 1.0).

    Returns:
        List of (note, duration) tuples.

    Examples:
        >>> tuplet(["C4", "E4", "G4"], in_beats=1.0)  # Triplet: 1/3 beat per note
        [('C4', 0.3333333333333333), ('E4', 0.3333333333333333), ('G4', 0.3333333333333333)]
    """
    if not notes:
        return []
    dur = float(in_beats) / float(len(notes))
    return [(n, dur) for n in notes]
