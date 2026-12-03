"""Abstract base class for audio backends."""

from abc import ABC, abstractmethod
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from monochord.core.notes import _strip_colon

MIN_ENVELOPE_FADE_SECONDS = 0.003  # 3 ms anti-click micro-taper on attack and release


class NoteEvent:
    """Represents a scheduled note event with synthesis parameters.

    Envelope stages follow Sonic Pi: `attack`, `decay`, `sustain` and `release`
    are durations in seconds; `sustain_level` is the amplitude (0.0 to 1.0)
    held during the sustain stage.
    """

    def __init__(
        self,
        synth: str,
        freq: float,
        start_time: float,
        amp: float = 1.0,
        pan: float = 0.0,
        attack: float = 0.0,
        decay: float = 0.0,
        sustain: float = 0.0,
        release: float = 1.0,
        sustain_level: float = 1.0,
        cutoff: Optional[Union[float, str]] = None,
        extra_params: Optional[Dict[str, Any]] = None,
        fx_id: Optional[str] = None,
        source: Optional[str] = None,
        target_freq: Optional[float] = None,
        slide_dur: float = 0.0,
        bus: Optional[str] = None,
        seed: Optional[int] = None,
        send: Optional[float] = None,
        cutoff_peak: Optional[Union[float, str]] = None,
        cutoff_decay: float = 0.5,
        res: float = 0.0,
        freq_env: Optional[Sequence[Tuple[float, float]]] = None,
        amp_env: Optional[Sequence[Tuple[float, float]]] = None,
        pan_env: Optional[Sequence[Tuple[float, float]]] = None,
        cutoff_env: Optional[Sequence[Tuple[float, float]]] = None,
        insert_bus: Optional[str] = None,
        send_bus: Optional[str] = None,
        nominal_freq: Optional[float] = None,
        humanize_cents: float = 0.0,
        requested_synth: Optional[str] = None,
    ):
        self.synth = synth
        if requested_synth is not None:
            req_clean = _strip_colon(str(requested_synth)).strip().lower()
            self.requested_synth: str = req_clean if req_clean else str(synth)
        else:
            raw_s = _strip_colon(str(synth)).strip().lower()
            self.requested_synth = raw_s if raw_s else str(synth)
        self.freq = float(freq)
        self.humanize_cents = float(humanize_cents)
        if nominal_freq is not None:
            self.nominal_freq = float(nominal_freq)
        elif self.humanize_cents != 0.0:
            self.nominal_freq = self.freq * (2.0 ** (-self.humanize_cents / 1200.0))
        else:
            self.nominal_freq = self.freq
        self.start_time = float(start_time)
        self.amp = float(amp)
        self.pan = float(pan)  # -1.0 (left) to 1.0 (right)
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
        self.attack = float(attack)
        self.decay = float(decay)
        self.sustain = float(sustain)
        self.release = float(release)
        self.sustain_level = float(sustain_level)
        # Low-pass cutoff as MIDI note number, Hz, or note name, or None for no filter
        self.cutoff = cutoff
        self.cutoff_peak = cutoff_peak
        cd_f = float(cutoff_decay)
        if not math.isfinite(cd_f) or cd_f < 0.0:
            raise ValueError(f"cutoff_decay must be >= 0.0, got {cutoff_decay!r}")
        self.cutoff_decay = cd_f
        res_f = float(res)
        if not math.isfinite(res_f) or res_f < 0.0 or res_f >= 1.0:
            raise ValueError(f"res must be in [0.0, 1.0), got {res!r}")
        self.res = res_f
        self.extra_params = extra_params or {}
        self.fx_id = fx_id
        self.source = source  # thread/source name, or None for the main timeline (used for stems)
        self.target_freq = float(target_freq) if target_freq is not None else None
        self.slide_dur = float(slide_dur)
        self.bus = str(bus) if bus is not None else None
        self.seed = int(seed) if seed is not None else None
        self.send = float(send) if send is not None else None
        if insert_bus is None and send_bus is None:
            if self.send is not None:
                self.insert_bus: Optional[str] = None
                self.send_bus: Optional[str] = self.bus
            else:
                self.insert_bus = self.bus
                self.send_bus = None
        else:
            self.insert_bus = str(insert_bus) if insert_bus is not None else None
            self.send_bus = str(send_bus) if send_bus is not None else None
            if self.bus is None:
                self.bus = self.insert_bus if self.insert_bus is not None else self.send_bus
        self.freq_env: Optional[Tuple[Tuple[float, float], ...]] = (
            tuple((float(t), float(v)) for t, v in freq_env) if freq_env is not None else None
        )
        self.amp_env: Optional[Tuple[Tuple[float, float], ...]] = (
            tuple((float(t), float(v)) for t, v in amp_env) if amp_env is not None else None
        )
        self.pan_env: Optional[Tuple[Tuple[float, float], ...]] = (
            tuple((float(t), float(v)) for t, v in pan_env) if pan_env is not None else None
        )
        self.cutoff_env: Optional[Tuple[Tuple[float, float], ...]] = (
            tuple((float(t), float(v)) for t, v in cutoff_env) if cutoff_env is not None else None
        )

    @property
    def duration(self) -> float:
        return max(
            2.0 * MIN_ENVELOPE_FADE_SECONDS,
            self.attack + self.decay + self.sustain + self.release,
        )

    @property
    def end_time(self) -> float:
        return self.start_time + self.duration


class SampleEvent:
    """Represents a scheduled audio sample event with playback parameters.

    Follows Sonic Pi semantics for sample playback.
    """

    def __init__(
        self,
        sample_path: str,
        start_time: float,
        amp: float = 1.0,
        pan: float = 0.0,
        rate: float = 1.0,
        start: float = 0.0,
        finish: float = 1.0,
        attack: float = 0.0,
        decay: float = 0.0,
        sustain: Optional[float] = None,
        release: Optional[float] = None,
        sustain_level: float = 1.0,
        cutoff: Optional[float] = None,
        duration: Optional[float] = None,
        extra_params: Optional[Dict[str, Any]] = None,
        fx_id: Optional[str] = None,
        source: Optional[str] = None,
        bus: Optional[str] = None,
        send: Optional[float] = None,
        loop: bool = False,
        loop_start: Optional[float] = None,
        loop_end: Optional[float] = None,
        loop_crossfade: Optional[float] = None,
        amp_env: Optional[Sequence[Tuple[float, float]]] = None,
        pan_env: Optional[Sequence[Tuple[float, float]]] = None,
        cutoff_env: Optional[Sequence[Tuple[float, float]]] = None,
        rate_env: Optional[Sequence[Tuple[float, float]]] = None,
        midi_pitch: Optional[float] = None,
        instrument: Optional[str] = None,
        raw_amp: Optional[float] = None,
        insert_bus: Optional[str] = None,
        send_bus: Optional[str] = None,
        xfade_sample_path: Optional[str] = None,
        xfade_gain_primary: float = 1.0,
        xfade_gain_secondary: float = 0.0,
        xfade_start: Optional[float] = None,
        xfade_finish: Optional[float] = None,
        xfade_loop_start: Optional[float] = None,
        xfade_loop_end: Optional[float] = None,
        release_sample_path: Optional[str] = None,
        release_sample_gain: float = 0.0,
        release_sample_rate: Optional[float] = None,
        humanize_cents: float = 0.0,
    ):
        self.sample_path = str(sample_path)
        self.start_time = float(start_time)
        self.humanize_cents = float(humanize_cents)
        self.amp = float(amp)
        self.pan = float(pan)  # -1.0 (left) to 1.0 (right)
        if isinstance(rate, (bool, str, bytes)):
            raise ValueError(
                f"rate must be a non-zero finite number in [-10.0, -0.1] or [0.1, 10.0], got {rate!r}"
            )
        r = float(rate)
        if not math.isfinite(r) or r == 0.0:
            raise ValueError(
                f"rate must be a non-zero finite number in [-10.0, -0.1] or [0.1, 10.0], got {rate!r}"
            )
        self.rate = r
        for bound_name, bound_val in (("start", start), ("finish", finish)):
            if isinstance(bound_val, (bool, str, bytes)):
                raise ValueError(
                    f"{bound_name} must be a fraction of the file in [0.0, 1.0], got {bound_val!r}"
                )
            try:
                bf = float(bound_val)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{bound_name} must be a fraction of the file in [0.0, 1.0], got {bound_val!r}"
                ) from exc
            if not math.isfinite(bf) or bf < 0.0 or bf > 1.0:
                raise ValueError(
                    f"{bound_name} must be a fraction of the file in [0.0, 1.0], got {bound_val!r}"
                )
            setattr(self, bound_name, 0.0 if bf == 0.0 else bf)
        self.attack = float(attack)
        self.decay = float(decay)
        self.sustain = float(sustain) if sustain is not None else None
        self.release = float(release) if release is not None else None
        self.sustain_level = float(sustain_level)
        self.cutoff = cutoff
        self.duration = float(duration) if duration is not None else None
        self.extra_params = extra_params or {}
        self.fx_id = fx_id
        self.source = source
        self.bus = str(bus) if bus is not None else None
        self.send = float(send) if send is not None else None
        if insert_bus is None and send_bus is None:
            if self.send is not None:
                self.insert_bus: Optional[str] = None
                self.send_bus: Optional[str] = self.bus
            else:
                self.insert_bus = self.bus
                self.send_bus = None
        else:
            self.insert_bus = str(insert_bus) if insert_bus is not None else None
            self.send_bus = str(send_bus) if send_bus is not None else None
            if self.bus is None:
                self.bus = self.insert_bus if self.insert_bus is not None else self.send_bus
        self.loop = bool(loop)
        parsed_ls: Optional[float] = None
        parsed_le: Optional[float] = None
        for lb_name, lb_val in (("loop_start", loop_start), ("loop_end", loop_end)):
            if lb_val is None:
                continue
            if isinstance(lb_val, (bool, str, bytes)):
                raise ValueError(
                    f"{lb_name} must be a non-negative finite number in seconds of the source sample, got {lb_val!r}"
                )
            try:
                lbf = float(lb_val)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{lb_name} must be a non-negative finite number in seconds of the source sample, got {lb_val!r}"
                ) from exc
            if not math.isfinite(lbf) or lbf < 0.0:
                raise ValueError(
                    f"{lb_name} must be a non-negative finite number in seconds of the source sample (>= 0.0), got {lb_val!r}"
                )
            if lb_name == "loop_end" and lbf <= 0.0:
                raise ValueError(
                    f"loop_end must be strictly positive (> 0.0 seconds of the source sample), got {lb_val!r}"
                )
            if lb_name == "loop_start":
                parsed_ls = 0.0 if lbf == 0.0 else lbf
            else:
                parsed_le = lbf
        if (parsed_ls is not None or parsed_le is not None) and not self.loop:
            raise ValueError("loop_start/loop_end require loop=True")
        if parsed_ls is not None and parsed_le is not None and parsed_ls >= parsed_le:
            raise ValueError(
                f"loop_start ({parsed_ls:g}s) must be strictly less than loop_end ({parsed_le:g}s)"
            )
        self.loop_start: Optional[float] = parsed_ls
        self.loop_end: Optional[float] = parsed_le
        self.xfade_loop_start: Optional[float] = (
            float(xfade_loop_start) if xfade_loop_start is not None else None
        )
        self.xfade_loop_end: Optional[float] = (
            float(xfade_loop_end) if xfade_loop_end is not None else None
        )
        self.loop_crossfade: float = (
            float(loop_crossfade)
            if loop_crossfade is not None
            else (0.065 if self.loop else 0.0)
        )
        self.amp_env: Optional[Tuple[Tuple[float, float], ...]] = (
            tuple((float(t), float(v)) for t, v in amp_env) if amp_env is not None else None
        )
        if raw_amp is not None:
            self.raw_amp = float(raw_amp)
        elif self.amp_env:
            self.raw_amp = max(
                (max(0.0, float(v)) for _, v in self.amp_env if math.isfinite(float(v))),
                default=self.amp,
            )
        else:
            self.raw_amp = self.amp
        self.pan_env: Optional[Tuple[Tuple[float, float], ...]] = (
            tuple((float(t), float(v)) for t, v in pan_env) if pan_env is not None else None
        )
        self.cutoff_env: Optional[Tuple[Tuple[float, float], ...]] = (
            tuple((float(t), float(v)) for t, v in cutoff_env) if cutoff_env is not None else None
        )
        self.rate_env: Optional[Tuple[Tuple[float, float], ...]] = (
            tuple((float(t), float(v)) for t, v in rate_env) if rate_env is not None else None
        )
        self.midi_pitch: Optional[float] = float(midi_pitch) if midi_pitch is not None else None
        self.instrument: Optional[str] = str(instrument) if instrument is not None else None
        self.xfade_sample_path: Optional[str] = (
            str(xfade_sample_path) if xfade_sample_path is not None else None
        )
        self.xfade_gain_primary: float = float(xfade_gain_primary)
        self.xfade_gain_secondary: float = float(xfade_gain_secondary)
        for xb_name, xb_val in (("xfade_start", xfade_start), ("xfade_finish", xfade_finish)):
            if xb_val is None:
                setattr(self, xb_name, None)
                continue
            if isinstance(xb_val, (bool, str, bytes)):
                raise ValueError(
                    f"{xb_name} must be a fraction of the file in [0.0, 1.0], got {xb_val!r}"
                )
            xbf = float(xb_val)
            if not math.isfinite(xbf) or xbf < 0.0 or xbf > 1.0:
                raise ValueError(
                    f"{xb_name} must be a fraction of the file in [0.0, 1.0], got {xb_val!r}"
                )
            setattr(self, xb_name, 0.0 if xbf == 0.0 else xbf)
        self.release_sample_path: Optional[str] = (
            str(release_sample_path) if release_sample_path is not None else None
        )
        self.release_sample_gain: float = float(release_sample_gain)
        self.release_sample_rate: Optional[float] = (
            float(release_sample_rate) if release_sample_rate is not None else None
        )

    @property
    def end_time(self) -> float:
        if self.duration is not None:
            return self.start_time + self.duration
        return self.start_time + 1.0


class FXNode:
    """Represents an active effect block and its parameters within the audio graph."""

    def __init__(
        self,
        fx_id: str,
        name: str,
        params: Optional[Dict[str, Any]] = None,
        parent_id: Optional[str] = None,
        start_time: float = 0.0,
        line: Optional[int] = None,
        source_file: Optional[str] = None,
        bus: Optional[str] = None,
    ):
        self.fx_id = str(fx_id)
        self.name = str(name).strip()
        self.params = dict(params or {})
        self.parent_id = str(parent_id) if parent_id is not None else None
        self.start_time = float(start_time)
        self.end_time = float(start_time)
        self.line = line
        self.source_file = source_file
        self.bus = str(bus) if bus is not None else None


VALID_AUDIO_FORMATS: Tuple[str, ...] = ("pcm16", "pcm24", "float32")


def validate_audio_format(fmt: Any) -> str:
    """Validates and normalizes a WAV output format ('pcm16', 'pcm24', or 'float32')."""
    if not isinstance(fmt, str):
        raise ValueError(
            f"Invalid audio format {fmt!r} ({type(fmt).__name__}); "
            f"valid choices: {VALID_AUDIO_FORMATS}"
        )
    cleaned = _strip_colon(fmt).strip().lower()
    if cleaned not in VALID_AUDIO_FORMATS:
        raise ValueError(
            f"Unknown audio format {fmt!r}; valid choices: {VALID_AUDIO_FORMATS}"
        )
    return cleaned


class AudioBackend(ABC):
    """Abstract interface that all synthesizer backends must implement."""

    @abstractmethod
    def schedule_note(self, event: NoteEvent) -> None:
        """Schedules a note to be played at event.start_time."""
        pass

    def schedule_sample(self, event: SampleEvent) -> None:
        """Schedules a sample to be played at event.start_time."""
        raise NotImplementedError(f"{type(self).__name__} does not support samples yet")

    @abstractmethod
    def render_wav(
        self, filename: str, on_progress: Optional[Callable[[float, float, float], None]] = None
    ) -> None:
        """Renders all scheduled audio events to a standard WAV file."""
        pass

    def play_live(self) -> None:
        """Begins real-time audio playback through system audio server (deprecated/no-op)."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Clears all scheduled events and resets synthesizer state."""
        pass

    @abstractmethod
    def close(self) -> None:
        """Closes any audio hardware streams or network connections."""
        pass

    def resolve_synth(self, name: str) -> str:
        """Returns the canonical synth name for `name`, or raises ValueError if unsupported.

        The DSL calls this instead of inspecting the backend's class, so
        the active backend decides for itself which synths it can play.
        """
        return _strip_colon(name).lower()

    def synth_params(self, synth: str) -> Optional[Sequence[str]]:
        """Names of the extra `play()` keyword parameters `synth` accepts; None means any."""
        return None

    def fx_params(self, name: str) -> Optional[Sequence[str]]:
        """Names of the parameters effect `name` accepts; None means any (not validated)."""
        return None

    def sample_params(self) -> Optional[Sequence[str]]:
        """Names of the extra `sample()` keyword parameters accepted; None means any."""
        return None

    def stem_sources(self) -> List[str]:
        """Names of the sources (thread names, "main") that `render_stem` can isolate; empty if unsupported."""
        return []

    def set_master_gain(self, gain: float) -> None:
        """Sets the linear master output gain applied before final soft-limiting."""
        pass

    def set_channels(self, channels: int) -> None:
        """Sets the master output channel count (1 for post-limiter mono, 2 for stereo)."""
        pass

    def set_audio_format(self, fmt: str) -> None:
        """Sets the WAV output sample format ('pcm16', 'pcm24', or 'float32')."""
        validate_audio_format(fmt)

    def set_seed(self, seed: int) -> None:
        """Sets the deterministic random seed for synthesis and TPDF dither."""
        pass

    def render_stem(
        self,
        filename: str,
        source: str,
        min_seconds: float = 0.0,
        on_progress: Optional[Callable[[float, float, float], None]] = None,
    ) -> None:
        """Renders only the events of `source` (with their effects) to a WAV of at least `min_seconds`."""
        raise NotImplementedError(f"{type(self).__name__} does not support stems")

    def end_fx(self, fx_id: str, end_time: float) -> None:
        """Called when a `with fx(...)` block exits; `end_time` is the block's end in seconds."""

    def retime_event(self, event: Union[NoteEvent, SampleEvent]) -> None:
        """Updates backend scheduling state (such as FX timelines) after `event` is retimed."""
        pass

    def retime_all_fx_timelines(self) -> None:
        """Recomputes FX node timelines after scheduled events and FX blocks are retimed."""
        for ev in list(getattr(self, "events", ())) + list(
            getattr(self, "sample_events", ())
        ):
            self.retime_event(ev)

    def trigger_sample(self, name: str, start_time: float, **params: Any) -> None:
        """Schedules a sample (Phase 3). Backends without sample support raise."""
        raise NotImplementedError(f"{type(self).__name__} does not support samples yet")

    def register_fx(self, fx_node: FXNode) -> None:
        """Registers an FX node (Phase 4). Backends without FX support raise."""
        raise NotImplementedError(f"{type(self).__name__} does not support effects yet")

    def retime_fx(self, fx_node: FXNode) -> None:
        """Rebuilds or updates an FX node after a tempo change."""
        pass

    def set_fx(self, name: str, **params: Any) -> None:
        """Configures an effect (Phase 4). Backends without FX support raise."""
        raise NotImplementedError(f"{type(self).__name__} does not support effects yet")

    def register_bus_amp_env(self, bus_name: str, env_points: Sequence[Tuple[float, float]]) -> None:
        """Registers a breakpoint amplitude envelope [(abs_time_sec, amp), ...] on a named bus."""
        pass

    def register_bus_parent(
        self,
        bus_name: str,
        parent_id: Optional[str],
        parent_bus: Optional[str] = None,
        amp: float = 1.0,
        send: Optional[float] = None,
    ) -> None:
        """Records the enclosing FX node ID (`parent_id`), parent bus, and gain/send for `bus_name`."""
        pass
