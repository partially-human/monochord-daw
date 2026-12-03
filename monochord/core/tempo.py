"""Tempo map and continuous rubato engine for multi-thread synchronization.

Provides declarative tempo maps with smooth curve interpolation (cosine, linear, step, ease)
and sample-accurate numerical integration of elapsed seconds across arbitrary beat spans.
Eliminates multi-thread desynchronization when tempos change continuously.
"""

import bisect
import math
from typing import Sequence, Tuple, Union, Optional, List, Any

TEMPO_CURVES: Tuple[str, ...] = (
    "cosine",
    "linear",
    "step",
    "ease_in",
    "ease_out",
    "ease_in_out",
    "smooth",
)


def _eval_curve(u: float, curve: str) -> float:
    """Evaluates an interpolation curve for normalized progress u in [0.0, 1.0]."""
    u = max(0.0, min(1.0, float(u)))
    if curve in ("cosine", "smooth", "ease_in_out"):
        return 0.5 * (1.0 - math.cos(u * math.pi))
    elif curve == "linear":
        return u
    elif curve == "step":
        return 0.0 if u < 1.0 else 1.0
    elif curve == "ease_in":
        return u * u
    elif curve == "ease_out":
        return 1.0 - (1.0 - u) * (1.0 - u)
    else:
        choices = ", ".join(f"{c!r}" for c in TEMPO_CURVES[:-1]) + f", or {TEMPO_CURVES[-1]!r}"
        raise ValueError(
            f"Unknown tempo curve '{curve}'. "
            f"Choose {choices}."
        )


class TempoMap:
    """Continuous musical tempo map with curve interpolation and high-precision time integration.
    Curves: 'cosine' ('smooth', 'ease_in_out'), 'linear', 'step', 'ease_in', 'ease_out'.

    Converts musical beats to physical performance seconds by integrating:
        T(b) = integral_0^b (60.0 / BPM(u)) du

    This ensures that concurrent threads playing notes of any duration remain in sample-accurate
    harmonic lockstep even through complex rubato, tenuto, and allargando passages.

    Args:
        points: Sequence of (beat, bpm) control points in non-decreasing beat order, with
            bpm in (0, 10000]. Two points at the same beat `(b, bpm1), (b, bpm2)` produce
            an instantaneous tempo jump at beat `b`. When activated via `tempo_map` or
            `use_tempo_map`, control points starting at beat `0` (`[(0, bpm0), ...]`) are
            relative to the block entry / call beat (`0` = entry beat); control points whose
            first beat is `> 0` are evaluated at absolute timeline beats.
        curve: Interpolation curve ('cosine', 'linear', 'step', 'ease_in', 'ease_out', 'ease_in_out', 'smooth').
        step: Numerical integration step size in beats (default 0.01).

    Examples:
        >>> tm = TempoMap([(0.0, 60.0), (4.0, 120.0)], curve="cosine")
        >>> tm.bpm_at(2.0)
        90.0
        >>> tm.beat_to_seconds(4.0) > 0.0
        True
    """

    def __init__(
        self,
        points: Sequence[Tuple[float, float]],
        curve: str = "cosine",
        step: float = 0.01,
    ):
        if not points:
            raise ValueError("TempoMap requires at least one (beat, bpm) point")

        self.curve = curve.lower().strip()
        # Validate curve
        _eval_curve(0.5, self.curve)

        self.step = float(step)
        if self.step <= 0:
            raise ValueError(f"step must be positive, got {self.step}")

        # Parse and validate points
        parsed: List[Tuple[float, float]] = []
        prev_b: Optional[float] = None
        for p in points:
            if not isinstance(p, (tuple, list)) or len(p) != 2:
                raise TypeError(f"Tempo point must be (beat, bpm) tuple, got {p!r}")
            if isinstance(p[0], bool) or isinstance(p[1], bool):
                raise TypeError(f"Tempo point (beat, bpm) values must be numbers, got {p!r}")
            b, bpm = float(p[0]), float(p[1])
            if not math.isfinite(b) or b < 0:
                raise ValueError(f"Beat must be a non-negative finite number, got {b}")
            if not math.isfinite(bpm) or bpm <= 0 or bpm > 10000.0:
                raise ValueError(f"BPM must be in (0, 10000], got {bpm}")
            if prev_b is not None:
                if b < prev_b - 1e-9:
                    raise ValueError(
                        f"TempoMap points must be in non-decreasing beat order, got beat {b} after {prev_b}"
                    )
                if b < prev_b:
                    b = prev_b
            prev_b = b
            parsed.append((b, bpm))

        # Group consecutive points at identical beats
        groups: List[List[Tuple[float, float]]] = []
        for pt in parsed:
            if groups and abs(groups[-1][0][0] - pt[0]) < 1e-9:
                groups[-1].append(pt)
            else:
                groups.append([pt])

        deduped: List[Tuple[float, float]] = []
        for grp in groups:
            b = grp[0][0]
            if b <= 1e-9:
                # At beat 0.0 there is no preceding segment, so only the outgoing BPM applies
                deduped.append((0.0, grp[-1][1]))
            else:
                first_bpm = grp[0][1]
                last_bpm = grp[-1][1]
                if abs(first_bpm - last_bpm) < 1e-9:
                    deduped.append((b, last_bpm))
                else:
                    deduped.append((b, first_bpm))
                    deduped.append((b, last_bpm))

        self.initial_beat: float = parsed[0][0]

        # Prepend beat 0.0 if not present
        if deduped[0][0] > 1e-9:
            deduped.insert(0, (0.0, deduped[0][1]))

        self.points: List[Tuple[float, float]] = deduped
        self._beat_keys: List[float] = [pt[0] for pt in self.points]
        self._total_beats: float = self.points[-1][0]

        # Pre-integrate cumulative seconds table using composite Simpson's rule
        self._build_time_table()

    def _seg_bpm(self, seg_idx: int, b: float) -> float:
        b0, bpm0 = self.points[seg_idx]
        b1, bpm1 = self.points[seg_idx + 1]
        if abs(b1 - b0) < 1e-12:
            return bpm1
        if self.curve == "step":
            return bpm0
        u = (b - b0) / (b1 - b0)
        factor = _eval_curve(u, self.curve)
        return bpm0 + (bpm1 - bpm0) * factor

    def _build_time_table(self) -> None:
        """Precomputes high-precision cumulative seconds array T(b) at fixed step intervals."""
        if self._total_beats <= 0.0:
            self._time_table = [0.0]
            return

        num_steps = int(math.ceil(self._total_beats / self.step)) + 1
        self._time_table = [0.0] * num_steps

        accum = 0.0
        seg_idx = 0
        num_segs = len(self.points) - 1

        for i in range(1, num_steps):
            b_prev = (i - 1) * self.step
            b_curr = min(self._total_beats, i * self.step)

            b = b_prev
            while b < b_curr:
                while seg_idx < num_segs - 1 and b >= self.points[seg_idx + 1][0]:
                    seg_idx += 1

                seg_end = self.points[seg_idx + 1][0]
                piece_end = min(b_curr, seg_end)
                db = piece_end - b
                if db > 0:
                    if self.curve == "step":
                        accum += db * (60.0 / self.points[seg_idx][1])
                    else:
                        v0 = 60.0 / self._seg_bpm(seg_idx, b)
                        v_mid = 60.0 / self._seg_bpm(seg_idx, b + 0.5 * db)
                        v1 = 60.0 / self._seg_bpm(seg_idx, piece_end)
                        # Simpson's 1/3 rule
                        accum += (db / 6.0) * (v0 + 4.0 * v_mid + v1)
                b = piece_end
                if b >= seg_end and seg_idx < num_segs - 1:
                    seg_idx += 1

            self._time_table[i] = accum

    def bpm_at(self, beat: float) -> float:
        """Returns the instantaneous tempo in BPM at the given beat."""
        b = float(beat)
        if b <= self.points[0][0]:
            return self.points[0][1]
        if b >= self.points[-1][0]:
            return self.points[-1][1]

        idx = bisect.bisect_right(self._beat_keys, b) - 1
        idx = max(0, min(idx, len(self.points) - 2))
        b0, bpm0 = self.points[idx]
        b1, bpm1 = self.points[idx + 1]

        if abs(b1 - b0) < 1e-12:
            return bpm1

        u = (b - b0) / (b1 - b0)
        factor = _eval_curve(u, self.curve)
        return bpm0 + (bpm1 - bpm0) * factor

    def beat_to_seconds(self, beat: float) -> float:
        """Converts musical beat count into exact performed seconds with rubato warping."""
        b = float(beat)
        if b <= 0.0:
            return 0.0
        if b >= self._total_beats:
            extra = b - self._total_beats
            last_bpm = self.points[-1][1]
            return self._time_table[-1] + extra * (60.0 / last_bpm)

        idx = b / self.step
        i0 = int(idx)
        if i0 >= len(self._time_table) - 1:
            return self._time_table[-1]
        frac = idx - i0
        return self._time_table[i0] + frac * (self._time_table[i0 + 1] - self._time_table[i0])

    def seconds_to_beat(self, seconds: float) -> float:
        """Converts performed seconds back to the corresponding musical beat count."""
        s = float(seconds)
        if s <= 0.0:
            return 0.0
        if s >= self._time_table[-1]:
            extra_sec = s - self._time_table[-1]
            last_bpm = self.points[-1][1]
            return self._total_beats + extra_sec * (last_bpm / 60.0)

        i0 = bisect.bisect_right(self._time_table, s) - 1
        i0 = max(0, min(i0, len(self._time_table) - 2))
        s0 = self._time_table[i0]
        s1 = self._time_table[i0 + 1]
        ds = s1 - s0
        frac = (s - s0) / ds if ds > 1e-12 else 0.0
        return (i0 + frac) * self.step

    def duration_seconds(self, start_beat: float, end_beat: float) -> float:
        """Computes the exact duration in performed seconds over a beat span [start_beat, end_beat]."""
        return self.beat_to_seconds(end_beat) - self.beat_to_seconds(start_beat)

    def __call__(self, beat: float) -> float:
        return self.bpm_at(beat)
