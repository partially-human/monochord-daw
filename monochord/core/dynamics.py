"""Phrase-level dynamic envelopes and continuous crescendo / decrescendo DSL.

Provides declarative dynamic shaping for melodic voices and contrapuntal lines.
Eliminates manual per-note volume interpolation functions.
"""

import bisect
import contextlib
import math
import warnings
from typing import Sequence, Tuple, Union, Optional, List, Any

DYNAMIC_CURVES: Tuple[str, ...] = (
    "cosine",
    "linear",
    "step",
    "exponential",
    "logarithmic",
    "ease_in",
    "ease_out",
    "ease_in_out",
    "smooth",
)


def _eval_dyn_curve(u: float, curve: str) -> float:
    """Evaluates an interpolation curve for normalized progress u in [0.0, 1.0]."""
    u = max(0.0, min(1.0, float(u)))
    c = curve.lower().strip()
    if c in ("cosine", "smooth", "ease_in_out", "smoothstep"):
        return 0.5 * (1.0 - math.cos(u * math.pi))
    elif c == "linear":
        return u
    elif c == "step":
        return 0.0 if u < 1.0 else 1.0
    elif c in ("ease_in", "exponential", "exp"):
        return u * u
    elif c in ("ease_out", "logarithmic", "log"):
        return 1.0 - (1.0 - u) * (1.0 - u)
    else:
        choices = ", ".join(f"{name!r}" for name in DYNAMIC_CURVES[:-1]) + f", or {DYNAMIC_CURVES[-1]!r}"
        raise ValueError(
            f"Unknown dynamic curve '{curve}'. "
            f"Choose {choices}."
        )


class DynamicEnvelope:
    """Continuous phrase-level dynamic amplitude envelope.

    Args:
        points: Sequence of (beat, amp) control points.
        curve: Interpolation curve ('cosine', 'linear', 'step', 'ease_in', 'ease_out', 'ease_in_out', 'smooth').

    Examples:
        >>> env = DynamicEnvelope([(0.0, 0.15), (32.0, 0.27)], curve="ease_in_out")
        >>> env.amp_at(16.0)
        0.21
    """

    def __init__(
        self,
        points: Sequence[Tuple[float, float]],
        curve: str = "cosine",
    ):
        if hasattr(points, "to_envelope"):
            env = points.to_envelope(0.0)
            points = env._raw_points
            if curve == "cosine" and getattr(env, "curve", None):
                curve = env.curve
        if isinstance(points, (int, float, bool, str, bytes)) or not hasattr(points, "__iter__"):
            example_amp = points if isinstance(points, (int, float)) and not isinstance(points, bool) else 0.7
            raise TypeError(
                f"dynamics() expects a sequence of (beat, amp) points like dynamics([(beat, amp), ...]), got {points!r}; "
                f"for a static gain, use bus(..., amp={example_amp!r}) (or bus(..., amp=...))"
            )
        if not points:
            raise ValueError("DynamicEnvelope requires at least one (beat, amp) point")

        self.curve = curve.lower().strip()
        _eval_dyn_curve(0.5, self.curve)

        parsed: List[Tuple[float, float]] = []
        for p in points:
            if not isinstance(p, (tuple, list)) or len(p) != 2:
                raise TypeError(f"Dynamic point must be (beat, amp) tuple, got {p!r}")
            b, amp = float(p[0]), float(p[1])
            if b < 0:
                raise ValueError(f"Beat must be non-negative, got {b}")
            if amp < 0:
                raise ValueError(f"Amplitude must be non-negative, got {amp}")
            parsed.append((b, amp))

        parsed.sort(key=lambda pt: pt[0])

        deduped: List[Tuple[float, float]] = []
        for pt in parsed:
            if deduped and abs(deduped[-1][0] - pt[0]) < 1e-9:
                deduped[-1] = pt
            else:
                deduped.append(pt)

        self._raw_points: List[Tuple[float, float]] = list(deduped)

        if deduped[0][0] > 1e-9:
            deduped.insert(0, (0.0, deduped[0][1]))

        self.points: List[Tuple[float, float]] = deduped
        self._beat_keys: List[float] = [pt[0] for pt in self.points]
        self.max_beat: float = self.points[-1][0]
        self._first_eval_beat: Optional[float] = None
        self._warned_past: bool = False

    def amp_at(self, beat: float) -> float:
        """Returns the interpolated amplitude at the given musical beat."""
        b = float(beat)
        if b <= self.points[0][0]:
            return self.points[0][1]
        if b >= self.points[-1][0]:
            return self.points[-1][1]

        idx = bisect.bisect_right(self._beat_keys, b) - 1
        idx = max(0, min(idx, len(self.points) - 2))
        b0, a0 = self.points[idx]
        b1, a1 = self.points[idx + 1]

        if abs(b1 - b0) < 1e-12:
            return a1

        u = (b - b0) / (b1 - b0)
        factor = _eval_dyn_curve(u, self.curve)
        return a0 + (a1 - a0) * factor

    def shifted(self, offset_beats: float) -> "DynamicEnvelope":
        """Returns a new DynamicEnvelope with breakpoints shifted by `offset_beats`."""
        offset = float(offset_beats)
        return DynamicEnvelope(
            [(b + offset, amp) for b, amp in self._raw_points],
            curve=self.curve,
        )

    def copy(self) -> "DynamicEnvelope":
        """Returns a shallow copy of this DynamicEnvelope."""
        return DynamicEnvelope(list(self._raw_points), curve=self.curve)

    def __call__(self, beat: float) -> float:
        return self.amp_at(beat)

    def __len__(self) -> int:
        return len(self.points)

    def __getitem__(self, index: Union[int, slice]) -> Any:
        return self.points[index]

    def __iter__(self):
        return iter(self.points)


def _warn_if_past(
    env: DynamicEnvelope,
    cur_beat: float,
    session: Optional[Any] = None,
) -> None:
    """Records a session warning if all breakpoints of `env` are strictly before `cur_beat`."""
    if getattr(env, "_warned_past", False):
        return
    if float(cur_beat) > env.max_beat + 1e-9:
        env._warned_past = True
        if session is not None and hasattr(session, "warnings"):
            start_b = env._raw_points[0][0] if getattr(env, "_raw_points", None) else env.points[0][0]
            msg = (
                f"dynamics envelope breakpoints ({start_b:g}..{env.max_beat:g}) "
                f"are all in the past at beat {float(cur_beat):g}; "
                f"envelope is flat at {env.points[-1][1]:g}"
            )
            if msg not in session.warnings:
                session.warnings.append(msg)


class crescendo(contextlib.ContextDecorator):
    """Context manager and decorator for smooth, expressive dynamic crescendos. Interpolates amplitude between `start_amp` and `end_amp` across `beats` (or `bars`). Scoped to the current thread and child `@in_thread` voices defined inside the `with` block; threads defined before the block have already scheduled their events and are unaffected. To reach every thread, wrap the `@in_thread` definitions inside `with crescendo(...):` / `with dynamics([...]):` (or `with bus("mix", amp=[(0, start_amp), (beats, end_amp)]):`), call `use_dynamics([...])` before defining the threads, or place `with crescendo(...):` inside each thread.

    Args:
        start_amp: Starting amplitude (e.g. 0.15).
        end_amp: Target peak amplitude (e.g. 0.27).
        beats: Duration of the crescendo in musical beats.
        bars: Optional duration in bars (converted using active time signature).
        curve: Interpolation curve ('ease_in_out', 'cosine', 'linear', 'ease_in', 'ease_out').

    Examples:
        >>> with crescendo(start_amp=0.15, end_amp=0.27, beats=32, curve="ease_in_out"):
        ...     soprano.play_line(...)
    """

    def __init__(
        self,
        start_amp: float,
        end_amp: float,
        beats: Optional[float] = None,
        *,
        bars: Optional[float] = None,
        curve: str = "ease_in_out",
    ):
        self.start_amp = float(start_amp)
        self.end_amp = float(end_amp)
        self.beats = float(beats) if beats is not None else None
        self.bars = float(bars) if bars is not None else None
        self.curve = curve
        self._prev_stack: List[Optional[DynamicEnvelope]] = []

    def _duration_beats(self) -> float:
        if self.beats is not None:
            span = self.beats
        elif self.bars is not None:
            from monochord.dsl.time import _current_beats_per_bar
            span = self.bars * _current_beats_per_bar()
        else:
            span = 1.0

        if span <= 0:
            raise ValueError(f"crescendo span must be positive, got {span}")
        return span

    def to_envelope(self, start_beat: float = 0.0) -> DynamicEnvelope:
        span = self._duration_beats()
        end_b = float(start_beat) + span
        return DynamicEnvelope([(float(start_beat), self.start_amp), (end_b, self.end_amp)], curve=self.curve)

    def __enter__(self) -> DynamicEnvelope:
        from monochord.dsl.api import get_current_clock, use_dynamics, get_current_dynamics
        clock = get_current_clock()
        start_b = clock.logical_beats
        span = self._duration_beats()
        end_b = start_b + span
        env = DynamicEnvelope([(start_b, self.start_amp), (end_b, self.end_amp)], curve=self.curve)
        self._prev_stack.append(get_current_dynamics())
        use_dynamics(env)
        return env

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        from monochord.dsl.api import use_dynamics
        prev = self._prev_stack.pop() if self._prev_stack else None
        use_dynamics(prev)
        return False


class decrescendo(crescendo):
    """Context manager and decorator for smooth, expressive dynamic decrescendos (diminuendos). Interpolates amplitude from `start_amp` down to `end_amp` across `beats` (or `bars`). Scoped to the current thread and child `@in_thread` voices defined inside the `with` block; threads defined before the block have already scheduled their events and are unaffected. To reach every thread, wrap the `@in_thread` definitions inside `with decrescendo(...):` / `with dynamics([...]):` (or `with bus("mix", amp=[(0, start_amp), (beats, end_amp)]):`), call `use_dynamics([...])` before defining the threads, or place `with decrescendo(...):` inside each thread.

    Examples:
        >>> with decrescendo(start_amp=0.27, end_amp=0.15, beats=16):
        ...     voice.play_line(...)
    """
    pass


