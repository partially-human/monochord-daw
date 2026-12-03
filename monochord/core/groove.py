"""Groove and swing engine for micro-timing, swing grids, and humanization.

Translates nominal (straight) musical beat intervals into authentic swing pocket timing
and humanized microtonal pitch and velocity variations.
"""

import hashlib
import math
import random
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, Optional, Tuple, Union

from monochord.core.notes import _strip_colon


def _format_pitch_key(pitch: Any) -> str:
    """Normalizes a pitch or sample identifier into a canonical string for seed hashing."""
    if pitch is None:
        return "none"
    if isinstance(pitch, bool):
        return str(pitch)
    if isinstance(pitch, (int, float)):
        val = float(pitch)
        if math.isfinite(val):
            return f"{round(val, 6) + 0.0:.6f}"
        return str(val)
    if isinstance(pitch, (list, tuple)):
        return "[" + ",".join(_format_pitch_key(x) for x in pitch) + "]"
    return str(pitch)


def derive_humanize_seed(
    session_seed: int,
    thread_name: Optional[str],
    onset_beat: float,
    pitch: Any = None,
    onset_index: int = 0,
) -> int:
    """Deterministically derives a 64-bit seed for a single onset humanization draw.

    Hashes (session_seed, thread_name, round(onset_beat, 6), pitch, onset_index)
    so humanize draws are edit-local to a specific thread, beat, and pitch.
    """
    t_name = str(thread_name) if thread_name else "main"
    beat_rounded = round(float(onset_beat), 6) + 0.0
    pitch_key = _format_pitch_key(pitch)
    payload = f"{int(session_seed)}:{t_name}:{beat_rounded:.6f}:{pitch_key}:{int(onset_index)}".encode(
        "utf-8"
    )
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little")


def humanize_rng(
    session_seed: int,
    thread_name: Optional[str],
    onset_beat: float,
    pitch: Any = None,
    onset_index: int = 0,
) -> random.Random:
    """Returns an isolated Random instance seeded from `derive_humanize_seed`."""
    return random.Random(
        derive_humanize_seed(session_seed, thread_name, onset_beat, pitch, onset_index)
    )

_BAR_CONTEXT_PROVIDER: Optional[Callable[..., Tuple[Optional[float], float]]] = None


def set_bar_context_provider(
    provider: Optional[Callable[..., Tuple[Optional[float], float]]]
) -> None:
    """Registers callback returning `(beats_per_bar, bar_origin)` for the active clock/session."""
    global _BAR_CONTEXT_PROVIDER
    _BAR_CONTEXT_PROVIDER = provider

GRID_ALIASES: Dict[str, float] = {
    "32nd": 0.125,
    "16th": 0.25,
    "8th": 0.5,
    "eighth": 0.5,
    "quarter": 1.0,
    "half": 2.0,
    "bar": 4.0,
}


def parse_grid(grid: Union[float, int, str]) -> float:
    """Parses a grid subdivision specifier into beats.

    Accepts numbers (e.g. 0.5 for eighth notes) or strings ('8th', '16th', 'quarter').
    """
    if isinstance(grid, (int, float)):
        val = float(grid)
    elif isinstance(grid, str):
        key = _strip_colon(grid).lower()
        if key in GRID_ALIASES:
            val = GRID_ALIASES[key]
        else:
            try:
                val = float(grid)
            except ValueError:
                raise ValueError(
                    f"Unknown grid '{grid}'. Choose from {list(GRID_ALIASES)} or a positive float in beats."
                )
    else:
        raise TypeError(f"Grid must be a number or string alias, got {type(grid).__name__}")

    if val <= 0:
        raise ValueError(f"Groove grid must be positive, got {grid}")
    return val


def parse_ratio(ratio: Union[float, int]) -> float:
    """Parses a swing ratio into a normalized float between 0.0 and 1.0.

    Accepts fractions (e.g. 0.58) or percentages (e.g. 58 or 66.7).
    """
    try:
        val = float(ratio)
    except (TypeError, ValueError):
        raise TypeError(f"Swing ratio must be numeric, got {type(ratio).__name__}")

    if val > 1.0:
        val = val / 100.0

    if val <= 0.0 or val >= 1.0:
        raise ValueError(
            f"Swing ratio must be in (0.0, 1.0) (or percentage in (0, 100); 0.5 is straight, or omit ratio for jitter only), got {ratio}"
        )
    return val


class Groove:
    """Represents a micro-timing swing grid and humanization configuration.

    Warps nominal beat time into swung time (asymmetric downbeat/upbeat durations)
    and provides per-onset microtiming jitter, pitch detuning, and velocity humanization.

    Note on `downbeat_lock` vs per-onset jitter:
        `downbeat_lock=True` (the default) locks `sleep()` grid arrivals (`step_delta`)
        to cycle boundaries so the logical clock and `section("name", bars=N)` boundaries
        never drift on downbeats. By contrast, per-onset jitter (`onset_jitter`, used by
        `play`, `play_hz`, `sample`, `sample_instrument`, and each chord note) does not
        advance the logical clock and therefore applies on all beats—including downbeats
        (ignoring `downbeat_lock`)—so chords and multi-thread ensembles playing on
        downbeats are spread naturally. Humanize draws (`jitter`, `humanize_cents`,
        `humanize_amp`) are edit-local—seeded per onset from `(session_seed, thread_name,
        round(onset_beat, 6), pitch, onset_index)` via `derive_humanize_seed` rather than
        sequential RNG order (while `rand()`/`choose()` remain sequential)—so renders are
        byte-identical per script and seed within a version.

    Attributes:
        ratio: Swing ratio (e.g. 0.58 for jazz swing, 0.667 for triplet shuffle, 0.50 for straight).
        grid: Subdivision in beats (default 0.5 = eighth notes; 0.25 = sixteenth notes).
        jitter: Micro-timing jitter in beats (e.g. 0.02 = ±0.02 beats ≈ ±10 ms at 120 BPM).
        humanize_cents: Microtonal pitch detune jitter in cents (e.g. 10 = ±10 cents).
        humanize_amp: Amplitude / velocity jitter fraction (e.g. 0.05 = ±5% amplitude).
        downbeat_lock: If True, locks `sleep()` grid arrivals to cycle downbeats while pocketing offbeats; per-onset jitter (`onset_jitter`) still applies on all beats.
        name: Optional label or preset name.
    """

    def __init__(
        self,
        ratio: Union[float, int] = 0.50,
        grid: Union[float, int, str] = 0.5,
        jitter: float = 0.0,
        humanize_cents: float = 0.0,
        humanize_amp: float = 0.0,
        humanize: Optional[float] = None,
        downbeat_lock: bool = True,
        name: Optional[str] = None,
    ) -> None:
        self._ratio = parse_ratio(ratio)
        self._grid = parse_grid(grid)
        self.jitter = float(jitter)
        self.humanize_cents = float(humanize_cents)
        self.humanize_amp = float(humanize_amp)
        self.downbeat_lock = bool(downbeat_lock)
        self.name = name

        if humanize is not None:
            h = float(humanize)
            if h <= 0.5:
                self.jitter = h
            else:
                self.humanize_cents = h

        if self.jitter < 0:
            raise ValueError(f"jitter must be non-negative, got {jitter}")
        if self.humanize_cents < 0:
            raise ValueError(f"humanize_cents must be non-negative, got {humanize_cents}")
        if self.humanize_amp < 0:
            raise ValueError(f"humanize_amp must be non-negative, got {humanize_amp}")

        # Nominal beat position tracker for incremental sleep steps
        self._nominal_beat: Optional[float] = None
        self._last_clock_beat: Optional[float] = None
        self._displaced_until: Optional[float] = None
        self._base_clock_beat: Optional[float] = None

    @property
    def ratio(self) -> float:
        return self._ratio

    @ratio.setter
    def ratio(self, val: Union[float, int]) -> None:
        self._ratio = parse_ratio(val)

    @property
    def grid(self) -> float:
        return self._grid

    @grid.setter
    def grid(self, val: Union[float, int, str]) -> None:
        self._grid = parse_grid(val)

    @property
    def cycle(self) -> float:
        """Duration of a full swing pair (downbeat + upbeat) in beats."""
        return 2.0 * self._grid

    @property
    def is_active(self) -> bool:
        """True if swing warping or any humanization feature is active."""
        return (
            abs(self._ratio - 0.5) > 1e-6
            or self.jitter > 0
            or self.humanize_cents > 0
            or self.humanize_amp > 0
        )

    def _resolve_bar_context(
        self,
        bar_beats: Optional[float] = None,
        bar_origin: Optional[float] = None,
        beat: Optional[float] = None,
    ) -> Tuple[Optional[float], float]:
        if bar_beats is not None:
            return (float(bar_beats) if bar_beats > 0 else None), float(bar_origin or 0.0)
        if _BAR_CONTEXT_PROVIDER is not None:
            try:
                bpb, orig = _BAR_CONTEXT_PROVIDER(beat if bar_origin is None else None)
            except TypeError:
                bpb, orig = _BAR_CONTEXT_PROVIDER()
            if bpb is not None and bpb > 0:
                return float(bpb), float(orig if bar_origin is None else bar_origin)
        return None, float(bar_origin or 0.0)

    def _is_downbeat(
        self,
        nominal_beat: float,
        bar_beats: Optional[float] = None,
        bar_origin: Optional[float] = None,
    ) -> bool:
        P = self.cycle
        bpb, origin = self._resolve_bar_context(bar_beats, bar_origin, beat=nominal_beat)
        if bpb is not None and bpb > 0:
            rel = float(nominal_beat) - origin
            m = math.floor((rel + 1e-7) / bpb)
            tau_bar = rel - m * bpb
            if abs(tau_bar) < 1e-5 or abs(tau_bar - bpb) < 1e-5:
                return True
            return abs((tau_bar / P) - round(tau_bar / P)) < 1e-5
        return abs((nominal_beat / P) - round(nominal_beat / P)) < 1e-5

    def warp_time(
        self,
        nominal_beat: float,
        bar_beats: Optional[float] = None,
        bar_origin: Optional[float] = None,
    ) -> float:
        """Converts a nominal (straight) beat timestamp into a swung beat timestamp.

        When a bar length `bar_beats` is active, the swing grid restarts at each
        bar boundary (`bar_origin + m * bar_beats`), keeping bar downbeats exact in odd
        meters (such as 5/8, 7/8, and 9/8).
        """
        if abs(self._ratio - 0.5) < 1e-9:
            return float(nominal_beat)

        P = self.cycle
        bpb, origin = self._resolve_bar_context(bar_beats, bar_origin, beat=nominal_beat)
        if bpb is not None and bpb > 0:
            rel = float(nominal_beat) - origin
            m = math.floor(rel / bpb)
            tau_bar = rel - m * bpb
            if tau_bar >= bpb:
                m += 1
                tau_bar = 0.0
            elif tau_bar < 0.0:
                tau_bar = 0.0

            n_full = int(math.floor((bpb + 1e-9) / P))
            active_span = min(bpb, n_full * P)
            if n_full > 0 and tau_bar < active_span:
                k = min(n_full - 1, max(0, int(math.floor(tau_bar / P))))
                tau = tau_bar - k * P
                if tau <= self._grid:
                    swung_tau = 2.0 * self._ratio * tau
                else:
                    swung_tau = P * self._ratio + (tau - self._grid) * 2.0 * (1.0 - self._ratio)
                swung_tau_bar = k * P + swung_tau
            else:
                swung_tau_bar = tau_bar
            return origin + m * bpb + swung_tau_bar

        k = math.floor(nominal_beat / P)
        tau = nominal_beat - k * P

        if tau <= self._grid:
            swung_tau = 2.0 * self._ratio * tau
        else:
            swung_tau = P * self._ratio + (tau - self._grid) * 2.0 * (1.0 - self._ratio)

        return k * P + swung_tau

    def unwarp_time(
        self,
        swung_beat: float,
        bar_beats: Optional[float] = None,
        bar_origin: Optional[float] = None,
    ) -> float:
        """Converts a swung beat timestamp back into nominal (straight) beat position."""
        if abs(self._ratio - 0.5) < 1e-9:
            return float(swung_beat)

        P = self.cycle
        s_mid = P * self._ratio
        bpb, origin = self._resolve_bar_context(bar_beats, bar_origin, beat=swung_beat)
        if bpb is not None and bpb > 0:
            rel = float(swung_beat) - origin
            m = math.floor(rel / bpb)
            sigma_bar = rel - m * bpb
            if sigma_bar >= bpb:
                m += 1
                sigma_bar = 0.0
            elif sigma_bar < 0.0:
                sigma_bar = 0.0

            n_full = int(math.floor((bpb + 1e-9) / P))
            active_span = min(bpb, n_full * P)
            if n_full > 0 and sigma_bar < active_span:
                k = min(n_full - 1, max(0, int(math.floor(sigma_bar / P))))
                sigma = sigma_bar - k * P
                if sigma <= s_mid:
                    tau = sigma / (2.0 * self._ratio)
                else:
                    tau = self._grid + (sigma - s_mid) / (2.0 * (1.0 - self._ratio))
                nom_tau_bar = k * P + tau
            else:
                nom_tau_bar = sigma_bar
            return origin + m * bpb + nom_tau_bar

        k = math.floor(swung_beat / P)
        sigma = swung_beat - k * P

        if sigma <= s_mid:
            tau = sigma / (2.0 * self._ratio)
        else:
            tau = self._grid + (sigma - s_mid) / (2.0 * (1.0 - self._ratio))

        return k * P + tau

    def cycle_end(
        self,
        nominal_beat: float,
        bar_beats: Optional[float] = None,
        bar_origin: Optional[float] = None,
    ) -> float:
        """Returns the nominal beat at the end of the swing cycle containing `nominal_beat`."""
        P = self.cycle
        bpb, origin = self._resolve_bar_context(bar_beats, bar_origin, beat=nominal_beat)
        if bpb is not None and bpb > 0:
            rel = float(nominal_beat) - origin
            m = math.floor((rel + 1e-9) / bpb)
            tau_bar = max(0.0, rel - m * bpb)
            n_full = int(math.floor((bpb + 1e-9) / P))
            active_span = min(bpb, n_full * P)
            if n_full > 0 and tau_bar < active_span - 1e-9:
                k = min(n_full - 1, max(0, int(math.floor((tau_bar + 1e-9) / P))))
                return origin + m * bpb + (k + 1) * P
            return origin + (m + 1) * bpb
        k = math.floor((float(nominal_beat) + 1e-9) / P)
        return (k + 1) * P

    def _resolve_step_state(
        self,
        clock_beats: float,
        bpb: Optional[float],
        origin: float,
        nominal_beat: Optional[float] = None,
        cycle_end_beat: Optional[float] = None,
    ) -> Tuple[float, Optional[float], float]:
        if nominal_beat is not None:
            cur_nom = float(nominal_beat)
        elif self._nominal_beat is not None:
            if (
                self._last_clock_beat is not None
                and abs(clock_beats - self._last_clock_beat) <= 1e-7
            ):
                cur_nom = self._nominal_beat
            else:
                expected_swung = self.warp_time(
                    self._nominal_beat, bar_beats=bpb, bar_origin=origin
                )
                tolerance = max(0.002, self.jitter * 2.0)
                if abs(expected_swung - clock_beats) <= tolerance:
                    cur_nom = self._nominal_beat
                else:
                    cur_nom = self.unwarp_time(
                        clock_beats, bar_beats=bpb, bar_origin=origin
                    )
        else:
            cur_nom = self.unwarp_time(clock_beats, bar_beats=bpb, bar_origin=origin)

        own_step = (
            self._last_clock_beat is not None
            and abs(clock_beats - self._last_clock_beat) <= 1e-7
            and self._nominal_beat is not None
            and abs(cur_nom - self._nominal_beat) <= 1e-7
        )
        if own_step:
            if (
                self._displaced_until is not None
                and cur_nom < self._displaced_until - 1e-9
            ):
                c1 = self._displaced_until
                base_clock = (
                    self._base_clock_beat
                    if self._base_clock_beat is not None
                    else clock_beats
                )
            else:
                c1 = None
                base_clock = self.warp_time(cur_nom, bar_beats=bpb, bar_origin=origin)
        else:
            w_cur = self.warp_time(cur_nom, bar_beats=bpb, bar_origin=origin)
            if abs(clock_beats - w_cur) > 1e-6:
                c1 = self.cycle_end(cur_nom, bar_beats=bpb, bar_origin=origin)
                if cycle_end_beat is not None and cycle_end_beat > c1:
                    c1 = float(cycle_end_beat)
                base_clock = float(clock_beats)
            else:
                c1 = None
                base_clock = w_cur
        return cur_nom, c1, base_clock

    def _compute_target_swung(
        self,
        cur_nom: float,
        target_nom: float,
        c1: Optional[float],
        base_clock: float,
        bpb: Optional[float],
        origin: float,
    ) -> float:
        if (
            c1 is None
            or target_nom >= c1 - 1e-9
            or c1 <= cur_nom + 1e-9
            or c1 <= base_clock + 1e-9
        ):
            return self.warp_time(target_nom, bar_beats=bpb, bar_origin=origin)
        w_cur = self.warp_time(cur_nom, bar_beats=bpb, bar_origin=origin)
        w_target = self.warp_time(target_nom, bar_beats=bpb, bar_origin=origin)
        w_c1 = self.warp_time(c1, bar_beats=bpb, bar_origin=origin)
        if abs(w_c1 - w_cur) > 1e-9:
            alpha = (w_target - w_cur) / (w_c1 - w_cur)
        else:
            alpha = (target_nom - cur_nom) / (c1 - cur_nom)
        return base_clock + alpha * (c1 - base_clock)

    def step_delta(
        self,
        clock_beats: float,
        dt: float,
        rng: Optional[random.Random] = None,
        bar_beats: Optional[float] = None,
        bar_origin: Optional[float] = None,
        nominal_beat: Optional[float] = None,
        cycle_end_beat: Optional[float] = None,
    ) -> float:
        """Advances nominal position by dt and returns the swung delta beats to advance clock.

        Maintains tight synchronization with clock_beats and prevents long-term drift.
        """
        if dt <= 0:
            return 0.0

        bpb, origin = self._resolve_bar_context(bar_beats, bar_origin)
        cur_nom, c1, base_clock = self._resolve_step_state(
            clock_beats,
            bpb,
            origin,
            nominal_beat=nominal_beat,
            cycle_end_beat=cycle_end_beat,
        )
        target_nom = cur_nom + dt
        target_swung = self._compute_target_swung(
            cur_nom, target_nom, c1, base_clock, bpb, origin
        )
        self._nominal_beat = target_nom
        if c1 is not None and target_nom < c1 - 1e-9:
            self._displaced_until = c1
            self._base_clock_beat = target_swung
        else:
            self._displaced_until = None
            self._base_clock_beat = None

        jit = 0.0
        if self.jitter > 0 and rng is not None:
            # If downbeat_lock is True, only apply microtiming to offbeat arrivals
            is_downbeat = self._is_downbeat(target_nom, bar_beats=bpb, bar_origin=origin)
            if not (self.downbeat_lock and is_downbeat):
                jit = rng.uniform(-self.jitter, self.jitter)

        delta = max(1e-5, target_swung + jit - clock_beats)
        self._last_clock_beat = clock_beats + delta
        return delta

    def step_duration(
        self,
        clock_beats: float,
        dt: float,
        bar_beats: Optional[float] = None,
        bar_origin: Optional[float] = None,
        nominal_beat: Optional[float] = None,
        cycle_end_beat: Optional[float] = None,
    ) -> float:
        """Returns the instantaneous swung duration of a step of size dt at current position."""
        if dt <= 0:
            return 0.0
        bpb, origin = self._resolve_bar_context(bar_beats, bar_origin)
        cur_nom, c1, base_clock = self._resolve_step_state(
            clock_beats,
            bpb,
            origin,
            nominal_beat=nominal_beat,
            cycle_end_beat=cycle_end_beat,
        )
        target_nom = cur_nom + dt
        target_swung = self._compute_target_swung(
            cur_nom, target_nom, c1, base_clock, bpb, origin
        )
        return max(1e-5, target_swung - base_clock)

    def onset_jitter(
        self,
        current_beat: float = 0.0,
        rng: Optional[random.Random] = None,
    ) -> float:
        """Returns a per-onset timing offset in beats without advancing the logical clock.

        Applies on all beats (including downbeats, ignoring `downbeat_lock`) so chords
        and multi-thread ensembles playing on downbeats spread naturally. Near beat 0,
        shifts the uniform window `[low, high]` to `[max(-cb, -jitter), low + 2*jitter]`
        so onsets at beat 0 retain the full `2 * jitter` spread without clamping to 0.
        """
        if self.jitter <= 0.0 or rng is None:
            return 0.0
        cb = max(0.0, float(current_beat))
        low = max(-cb, -self.jitter)
        high = low + 2.0 * self.jitter
        return rng.uniform(low, high)

    def reset(self, nominal_beat: Optional[float] = None) -> None:
        """Resets the nominal position tracker."""
        self._nominal_beat = nominal_beat
        self._last_clock_beat = None
        self._displaced_until = None
        self._base_clock_beat = None

    def copy(self) -> "Groove":
        """Returns an independent clone with identical configuration."""
        clone = Groove(
            ratio=self._ratio,
            grid=self._grid,
            jitter=self.jitter,
            humanize_cents=self.humanize_cents,
            humanize_amp=self.humanize_amp,
            downbeat_lock=self.downbeat_lock,
            name=self.name,
        )
        clone._nominal_beat = self._nominal_beat
        clone._last_clock_beat = self._last_clock_beat
        clone._displaced_until = self._displaced_until
        clone._base_clock_beat = self._base_clock_beat
        return clone

    def __repr__(self) -> str:
        parts = [f"ratio={self._ratio:.3g}", f"grid={self._grid:g}"]
        if self.jitter:
            parts.append(f"jitter={self.jitter:g}")
        if self.humanize_cents:
            parts.append(f"humanize_cents={self.humanize_cents:g}")
        if self.humanize_amp:
            parts.append(f"humanize_amp={self.humanize_amp:g}")
        if not self.downbeat_lock:
            parts.append("downbeat_lock=False")
        if self.name:
            parts.append(f"name='{self.name}'")
        return f"Groove({', '.join(parts)})"


GROOVE_PRESETS: Dict[str, Dict[str, Any]] = {
    "straight": {"ratio": 0.50, "grid": 0.5, "name": "straight"},
    "light_swing": {"ratio": 0.54, "grid": 0.5, "name": "light_swing"},
    "swing": {"ratio": 0.58, "grid": 0.5, "name": "swing"},
    "triplet": {"ratio": 2.0 / 3.0, "grid": 0.5, "name": "triplet"},
}

_REMOVED_GROOVE_PRESETS: Mapping[str, str] = MappingProxyType(
    {
        "jazz": "groove(0.58, grid=0.5)",
        "jazz_swing": "groove(0.58, grid=0.5)",
        "hard_swing": "groove(2/3, grid=0.5)",
        "blues": "groove(2/3, grid=0.5)",
        "laidback": "groove(0.54, grid=0.5)",
        "mpc": "groove(0.58, grid=0.25)",
        "mpc_16th": "groove(0.58, grid=0.25)",
        "hiphop": "groove(0.58, grid=0.25)",
        "mpc_shuffle": "groove(0.62, grid=0.25)",
        "funk": "groove(0.56, grid=0.25)",
        "dilla": "groove(0.57, grid=0.25, jitter=0.012)",
        "none": "groove(0.5, grid=0.5)",
    }
)


def resolve_groove(name_or_groove: Union[str, Groove], **overrides: Any) -> Groove:
    """Resolves a preset name or Groove instance, applying any parameter overrides."""
    if isinstance(name_or_groove, Groove):
        g = name_or_groove.copy()
        for k, v in overrides.items():
            setattr(g, k, v)
        return g

    key = _strip_colon(name_or_groove).lower()
    if key in GROOVE_PRESETS:
        cfg = dict(GROOVE_PRESETS[key])
        cfg.update(overrides)
        return Groove(**cfg)

    if key in _REMOVED_GROOVE_PRESETS:
        equiv = _REMOVED_GROOVE_PRESETS[key]
        raise ValueError(
            f"Groove preset '{name_or_groove}' was removed. Use {equiv} instead, "
            f"or choose from {sorted(GROOVE_PRESETS.keys())}."
        )

    raise ValueError(
        f"Unknown groove preset '{name_or_groove}'. Choose from {sorted(GROOVE_PRESETS.keys())}."
    )
