"""Timeline context management for Monochord.

Provides immutable TimelineContext and per-thread context stack to guarantee
deterministic execution, thread isolation, and clean scoped effects without
state leaks or reuse races.
"""

from __future__ import annotations
from dataclasses import dataclass, field, replace
import hashlib
import random
import threading
import weakref
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from monochord.backend.base import FXNode
from monochord.core.clock import Clock
from monochord.core.dynamics import DynamicEnvelope
from monochord.core.groove import Groove, derive_humanize_seed, humanize_rng
from monochord.core.tempo import TempoMap


def derive_child_seed(
    parent_seed: int,
    thread_name: str,
    spawn_beat: float = 0.0,
    same_beat_index: int = 0,
) -> int:
    """Deterministically derives a child RNG seed from parent seed, thread name and spawn beat."""
    t_name = str(thread_name) if thread_name else "thread"
    beat_rounded = round(float(spawn_beat), 6) + 0.0
    if int(same_beat_index) == 0:
        payload = f"{int(parent_seed)}:{t_name}:{beat_rounded:.6f}".encode("utf-8")
    else:
        payload = f"{int(parent_seed)}:{t_name}:{beat_rounded:.6f}:{int(same_beat_index)}".encode(
            "utf-8"
        )
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") & 0xFFFFFFFF


@dataclass(frozen=True)
class TimelineContext:
    """Immutable snapshot of the DSL timeline state for an execution thread.

    Attributes:
        clock: The active Clock (logical time, BPM, transport).
        source_name: Name of the current thread / event source.
        synth: Name of the active synthesizer (default 'beep').
        groove: Active Groove/swing timing policy, or None for straight.
        dynamics: Active DynamicEnvelope, or None for flat dynamics.
        tempo_map: Active continuous TempoMap, or None for fixed BPM.
        fx_stack: Tuple of active nested FXNodes.
        bus_name: Name of the current audio sub-bus, or None for master.
        automations: Active parameter automation curves.
        counters: Thread-local pattern iteration counters.
        ring_ticks: Thread-local per-Ring tick counters (weakly keyed by Ring token).
        rng: The thread's random number generator.
        rng_seed: Base seed for the thread's RNG.
        humanize_seed: Optional thread-local seed override for humanization draws.
        child_seq: Counter of child threads spawned by this context.
    """
    clock: Optional[Clock] = None
    source_name: Optional[str] = None
    synth: str = "beep"
    groove: Optional[Groove] = None
    dynamics: Optional[DynamicEnvelope] = None
    tempo_map: Optional[TempoMap] = None
    bpm: Optional[float] = None
    fx_stack: Tuple[FXNode, ...] = ()
    bus_name: Optional[str] = None
    bus_amp: float = 1.0
    bus_pan: float = 0.0
    send_bus: Optional[str] = None
    bus_send: Optional[float] = None
    automations: Mapping[str, Any] = field(default_factory=dict)
    counters: Dict[str, int] = field(default_factory=dict)
    ring_ticks: weakref.WeakKeyDictionary = field(
        default_factory=weakref.WeakKeyDictionary,
        compare=False,
        repr=False,
    )
    rng: Optional[random.Random] = None
    rng_seed: int = 0
    humanize_seed: Optional[int] = None
    child_seq: int = 0
    is_thread: bool = False
    session: Optional[Any] = None

    def active_fx_id(
        self,
        event_bus: Optional[str] = None,
        event_send: Optional[Any] = None,
    ) -> Optional[str]:
        """Returns the active FX node ID for an event's direct/dry signal path."""
        for node in reversed(self.fx_stack):
            if not getattr(node, "bus_fx", False):
                return node.fx_id
            if node.bus == self.send_bus:
                continue
            if isinstance(event_send, str) and node.bus == event_send:
                continue
            if event_send is not None and not isinstance(event_send, str) and node.bus == event_bus and event_bus != self.bus_name:
                continue
            if event_bus != self.bus_name and node.bus == self.bus_name:
                continue
            return node.fx_id
        return None

    def fork(
        self,
        clock: Optional[Clock] = None,
        name: Optional[str] = None,
        bus: Optional[str] = None,
        send: Optional[float] = None,
    ) -> TimelineContext:
        """Creates an isolated child TimelineContext for a spawned thread.

        - Sibling threads get deterministically distinct random streams derived from
          (parent seed, name, spawn beat).
        - Counters and automations are deep-copied to prevent leaks.
        - FX stack, groove, dynamics, and synth are inherited.
        """
        label = name or "thread"
        fork_clock = clock if clock is not None else (self.clock or getattr(self.session, "clock", None))
        spawn_beat = (
            float(getattr(fork_clock, "_nominal_beats", fork_clock.logical_beats))
            if fork_clock is not None
            else 0.0
        )
        beat_rounded = round(spawn_beat, 6) + 0.0
        spawn_counts = (
            getattr(self.session, "_child_spawn_counts", None)
            if self.session is not None
            else None
        )
        if spawn_counts is not None:
            spawn_key = (int(self.rng_seed), str(label), beat_rounded)
            same_beat_idx = spawn_counts.get(spawn_key, 0)
            spawn_counts[spawn_key] = same_beat_idx + 1
        else:
            same_beat_idx = 0
        child_seed = derive_child_seed(self.rng_seed, label, spawn_beat, same_beat_idx)
        child_rng = random.Random(child_seed)

        known_send_buses = (
            set(getattr(getattr(self.session, "backend", None), "_bus_send_levels", {}).keys())
            if self.session is not None
            else set()
        )
        if bus is not None and bus in known_send_buses:
            if self.send_bus is not None and bus != self.send_bus:
                raise ValueError(
                    f"in_thread(bus={bus!r}, send=...) inside bus({self.send_bus!r}, send=...): a note can feed only one "
                    f"send bus, so {self.send_bus!r} would get nothing."
                )
            target_bus = self.bus_name
            target_bus_amp = self.bus_amp
            target_bus_pan = self.bus_pan
            target_send_bus = bus
            target_bus_send = send if send is not None else self.bus_send
        elif bus is not None and send is not None and self.send_bus is None and bus != self.bus_name:
            target_bus = self.bus_name
            target_bus_amp = self.bus_amp
            target_bus_pan = self.bus_pan
            target_send_bus = bus
            target_bus_send = send
        else:
            target_bus = bus if bus is not None else self.bus_name
            target_bus_amp = self.bus_amp if (bus is None or bus == self.bus_name) else 1.0
            target_bus_pan = self.bus_pan if (bus is None or bus == self.bus_name) else 0.0
            target_send_bus = self.send_bus
            target_bus_send = send if send is not None else self.bus_send

        return TimelineContext(
            clock=clock if clock is not None else (self.clock.fork() if self.clock else None),
            source_name=label,
            synth=self.synth,
            groove=self.groove.copy() if self.groove is not None else None,
            dynamics=self.dynamics.copy() if self.dynamics is not None else None,
            tempo_map=self.tempo_map,
            bpm=self.bpm,
            fx_stack=tuple(self.fx_stack),
            bus_name=target_bus,
            bus_amp=target_bus_amp,
            bus_pan=target_bus_pan,
            send_bus=target_send_bus,
            bus_send=target_bus_send,
            automations=dict(self.automations),
            counters=dict(self.counters),
            ring_ticks=weakref.WeakKeyDictionary(),
            rng=child_rng,
            rng_seed=child_seed,
            humanize_seed=self.humanize_seed,
            child_seq=0,
            is_thread=True,
            session=self.session,
        )


_SESSION_PROVIDER: Optional[Callable[[], Any]] = None


def set_session_provider(provider: Callable[[], Any]) -> None:
    """Sets callback returning active session to lazily seed the root timeline context."""
    global _SESSION_PROVIDER
    _SESSION_PROVIDER = provider


def _get_session_base_context() -> TimelineContext:
    if _SESSION_PROVIDER is not None:
        session = _SESSION_PROVIDER()
        clock = getattr(session, "clock", None)
        return TimelineContext(
            clock=clock,
            bpm=getattr(clock, "bpm", None) if clock is not None else None,
            synth=session.current_synth,
            groove=session.default_groove,
            dynamics=session.default_dynamics,
            tempo_map=getattr(clock, "tempo_map", None) if clock is not None else None,
            rng=session.rng,
            rng_seed=session.seed,
            counters={},
            session=session,
        )
    return TimelineContext()


class _ThreadLocalStorage(threading.local):
    """Thread-local storage managing the stack of immutable TimelineContext frames.

    Provides property-based backwards compatibility for internal code/tests
    inspecting or setting attributes on `_THREAD_LOCAL`.
    """

    def __init__(self) -> None:
        super().__init__()
        self.context_stack: List[TimelineContext] = []

    def has_context(self) -> bool:
        return bool(getattr(self, "context_stack", None))

    def get_context(self, default_factory: Optional[Callable[[], TimelineContext]] = None) -> TimelineContext:
        stack = getattr(self, "context_stack", None)
        if stack is None:
            self.context_stack = []
            stack = self.context_stack
        if not stack:
            if default_factory is not None:
                ctx = default_factory()
                stack.append(ctx)
                return ctx
            raise RuntimeError("No active TimelineContext on current thread")
        return stack[-1]

    def set_context(self, ctx: TimelineContext) -> None:
        stack = getattr(self, "context_stack", None)
        if stack is None:
            self.context_stack = [ctx]
        elif not stack:
            stack.append(ctx)
        else:
            stack[-1] = ctx

    def push(self, ctx: TimelineContext) -> None:
        stack = getattr(self, "context_stack", None)
        if stack is None:
            self.context_stack = [ctx]
        else:
            stack.append(ctx)

    def pop(self) -> TimelineContext:
        stack = getattr(self, "context_stack", None)
        if stack and len(stack) > 1:
            return stack.pop()
        elif stack:
            return stack[0]
        raise RuntimeError("Cannot pop from empty context stack")

    def clear(self) -> None:
        stack = getattr(self, "context_stack", None)
        if stack is not None:
            stack.clear()

    # Backwards compatibility properties
    @property
    def synth(self) -> str:
        if not self.has_context():
            return "beep"
        return self.get_context().synth

    @synth.setter
    def synth(self, val: str) -> None:
        if self.has_context():
            self.set_context(replace(self.get_context(), synth=str(val)))
        else:
            ctx = _get_session_base_context()
            self.push(replace(ctx, synth=str(val)))

    @property
    def clock(self) -> Any:
        if not self.has_context():
            return None
        return self.get_context().clock

    @clock.setter
    def clock(self, val: Any) -> None:
        if self.has_context():
            self.set_context(replace(self.get_context(), clock=val))
        else:
            ctx = _get_session_base_context()
            self.push(replace(ctx, clock=val))

    @property
    def groove(self) -> Optional[Groove]:
        if not self.has_context():
            return None
        return self.get_context().groove

    @groove.setter
    def groove(self, val: Optional[Groove]) -> None:
        if self.has_context():
            self.set_context(replace(self.get_context(), groove=val))
        else:
            ctx = _get_session_base_context()
            self.push(replace(ctx, groove=val))

    @property
    def dynamics(self) -> Optional[DynamicEnvelope]:
        if not self.has_context():
            return None
        return self.get_context().dynamics

    @dynamics.setter
    def dynamics(self, val: Optional[DynamicEnvelope]) -> None:
        if self.has_context():
            self.set_context(replace(self.get_context(), dynamics=val))
        else:
            ctx = _get_session_base_context()
            self.push(replace(ctx, dynamics=val))

    @property
    def fx_stack(self) -> List[FXNode]:
        if not self.has_context():
            return []
        return list(self.get_context().fx_stack)

    @fx_stack.setter
    def fx_stack(self, val: Any) -> None:
        t = tuple(val) if val else ()
        if self.has_context():
            self.set_context(replace(self.get_context(), fx_stack=t))
        else:
            ctx = _get_session_base_context()
            self.push(replace(ctx, fx_stack=t))

    @property
    def bus_name(self) -> Optional[str]:
        if not self.has_context():
            return None
        return self.get_context().bus_name

    @bus_name.setter
    def bus_name(self, val: Optional[str]) -> None:
        if self.has_context():
            self.set_context(replace(self.get_context(), bus_name=val))
        else:
            ctx = _get_session_base_context()
            self.push(replace(ctx, bus_name=val))

    @property
    def bus_amp(self) -> float:
        if not self.has_context():
            return 1.0
        return self.get_context().bus_amp

    @bus_amp.setter
    def bus_amp(self, val: float) -> None:
        if self.has_context():
            self.set_context(replace(self.get_context(), bus_amp=float(val)))
        else:
            ctx = _get_session_base_context()
            self.push(replace(ctx, bus_amp=float(val)))

    @property
    def bus_pan(self) -> float:
        if not self.has_context():
            return 0.0
        return self.get_context().bus_pan

    @bus_pan.setter
    def bus_pan(self, val: float) -> None:
        if self.has_context():
            self.set_context(replace(self.get_context(), bus_pan=float(val)))
        else:
            ctx = _get_session_base_context()
            self.push(replace(ctx, bus_pan=float(val)))

    @property
    def bus_send(self) -> Optional[float]:
        if not self.has_context():
            return None
        return self.get_context().bus_send

    @bus_send.setter
    def bus_send(self, val: Optional[float]) -> None:
        v = float(val) if val is not None else None
        if self.has_context():
            self.set_context(replace(self.get_context(), bus_send=v))
        else:
            ctx = _get_session_base_context()
            self.push(replace(ctx, bus_send=v))

    @property
    def automations(self) -> Dict[str, Any]:
        if not self.has_context():
            return {}
        return dict(self.get_context().automations)

    @automations.setter
    def automations(self, val: Any) -> None:
        d = dict(val) if val else {}
        if self.has_context():
            self.set_context(replace(self.get_context(), automations=d))
        else:
            ctx = _get_session_base_context()
            self.push(replace(ctx, automations=d))

    @property
    def counters(self) -> Dict[str, int]:
        if not self.has_context():
            return {}
        return self.get_context().counters

    @counters.setter
    def counters(self, val: Any) -> None:
        d = dict(val) if val else {}
        if self.has_context():
            self.set_context(replace(self.get_context(), counters=d))
        else:
            ctx = _get_session_base_context()
            self.push(replace(ctx, counters=d))

    @property
    def rng(self) -> Optional[random.Random]:
        if not self.has_context():
            return None
        return self.get_context().rng

    @rng.setter
    def rng(self, val: Optional[random.Random]) -> None:
        if self.has_context():
            self.set_context(replace(self.get_context(), rng=val))
        else:
            ctx = _get_session_base_context()
            self.push(replace(ctx, rng=val))

    @property
    def source_name(self) -> Optional[str]:
        if not self.has_context():
            return None
        return self.get_context().source_name

    @source_name.setter
    def source_name(self, val: Optional[str]) -> None:
        if self.has_context():
            self.set_context(replace(self.get_context(), source_name=val))
        else:
            ctx = _get_session_base_context()
            self.push(replace(ctx, source_name=val))

    @property
    def bpm(self) -> Optional[float]:
        if not self.has_context():
            return None
        return self.get_context().bpm

    @bpm.setter
    def bpm(self, val: Optional[float]) -> None:
        f = float(val) if val is not None else None
        if self.has_context():
            self.set_context(replace(self.get_context(), bpm=f))
        else:
            ctx = _get_session_base_context()
            self.push(replace(ctx, bpm=f))

    @property
    def session(self) -> Optional[Any]:
        if not self.has_context():
            return None
        return self.get_context().session

    @session.setter
    def session(self, val: Optional[Any]) -> None:
        if self.has_context():
            self.set_context(replace(self.get_context(), session=val))
        else:
            ctx = _get_session_base_context()
            self.push(replace(ctx, session=val))

    def __delattr__(self, name: str) -> None:
        if name == "context_stack":
            self.clear()
        elif hasattr(self, name):
            if name in ("synth",):
                self.synth = "beep"
            elif name in ("bus_name", "bus_send", "groove", "dynamics", "clock", "rng", "source_name", "bpm", "session"):
                setattr(self, name, None)
            elif name == "bus_amp":
                self.bus_amp = 1.0
            elif name == "bus_pan":
                self.bus_pan = 0.0
            elif name in ("fx_stack", "automations", "counters"):
                setattr(self, name, {})
        else:
            super().__delattr__(name)


_THREAD_LOCAL = _ThreadLocalStorage()


def get_timeline_context() -> TimelineContext:
    """Returns the top immutable TimelineContext on the current thread's stack."""
    return _THREAD_LOCAL.get_context(default_factory=_get_session_base_context)


# Backwards-compatible / standard alias from project-plan
current_context = get_timeline_context


def set_timeline_context(ctx: TimelineContext) -> None:
    """Replaces the top TimelineContext on the current thread's stack."""
    _THREAD_LOCAL.set_context(ctx)


def push_timeline_context(ctx: TimelineContext) -> None:
    """Pushes a new TimelineContext onto the current thread's stack."""
    _THREAD_LOCAL.push(ctx)


def pop_timeline_context() -> TimelineContext:
    """Pops and returns the top TimelineContext from the current thread's stack."""
    return _THREAD_LOCAL.pop()


def init_thread_context(ctx: TimelineContext) -> None:
    """Initializes the current thread's context stack with `ctx`."""
    _THREAD_LOCAL.clear()
    _THREAD_LOCAL.push(ctx)


def clear_thread_context() -> None:
    """Clears the current thread's context stack."""
    _THREAD_LOCAL.clear()
