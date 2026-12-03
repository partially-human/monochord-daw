"""Thread management, Session lifecycle, concurrency, RNG, and track runner."""

import contextlib
from contextlib import contextmanager
from dataclasses import replace
import functools
import inspect
import math
import numbers
import os
import random
import sys
import tempfile
import threading
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from monochord.backend.base import AudioBackend
from monochord.backend.native.engine import NativeSynthBackend
from monochord.core.clock import Clock
from monochord.core.dynamics import DynamicEnvelope
from monochord.core.groove import Groove
from monochord.core.midi import (
    MidiFile,
    MidiNote,
    MidiTrack,
    _validate_midi_bend_range,
    validate_output_path,
    write_midi,
)
from monochord.core.notes import (
    _strip_colon,
    hz_to_midi,
    set_session_provider as set_notes_session_provider,
)
from monochord.core.samples import get_active_project_path, set_session_provider
from monochord.core.tempo import TempoMap
from monochord.dsl.context import (
    TimelineContext,
    clear_thread_context,
    get_timeline_context,
    init_thread_context,
    pop_timeline_context,
    push_timeline_context,
    set_session_provider as set_context_session_provider,
    set_timeline_context,
)
from monochord.dsl.rings import Ring


# Seed for the random stream of new sessions; `monochord render --seed` changes it.
_DEFAULT_SEED = 0


def set_default_seed(seed: int) -> int:
    """Sets the seed new sessions start from; returns the previous one."""
    global _DEFAULT_SEED
    previous, _DEFAULT_SEED = _DEFAULT_SEED, int(seed)
    return previous


class Session:
    """Manages active synthesizer state, current clock, and selected synth."""

    def __init__(
        self,
        backend: Optional[AudioBackend] = None,
        clock: Optional[Clock] = None,
    ):
        self.backend = backend if backend is not None else NativeSynthBackend()
        self.clock = clock if clock is not None else Clock()
        if hasattr(self.backend, "clock"):
            self.backend.clock = self.clock
        self.current_synth: str = "beep"
        self.default_amp: float = 0.8
        self.default_pan: float = 0.0
        # Random stream; seeded so runs are repeatable
        self.seed = _DEFAULT_SEED
        self.rng = random.Random(self.seed)
        if hasattr(self.backend, "set_seed"):
            self.backend.set_seed(self.seed)
        # Offline song-structure bookkeeping (reported by `monochord render`)
        self.beats_per_bar: float = 4.0
        self.time_signature: Tuple[int, int] = (4, 4)
        self.sections: List[Dict[str, Any]] = []
        self._active_sections: List[Dict[str, Any]] = []
        self.thread_runs: List[Dict[str, Any]] = []
        self._active_threads: List[Dict[str, Any]] = []
        self._retimed_callbacks: List[Callable[[], None]] = []
        if hasattr(self.clock, "_on_conductor_tempo_change"):
            self.clock._on_conductor_tempo_change.append(self._retime_conductor_events)
        self.warnings: List[str] = []
        self.info: List[str] = []
        self.midi_path: Optional[str] = None
        self.midi_bend_range: int = 2
        self.default_groove: Optional[Groove] = None
        self.default_dynamics: Optional[DynamicEnvelope] = None
        self.thread_names: Set[str] = set()
        # Session isolation attributes
        self.gain_db: Optional[float] = None
        self.target_length_beats: Optional[float] = None
        self.target_length_seconds: Optional[float] = None
        self.tail_mode: str = "keep"
        self.channels: int = 2
        self.dry_run: bool = False
        self.dry_run_midi: Dict[str, bytes] = {}
        self.track_observer: Optional[Callable[["Session", str], None]] = None
        self.render_context: Optional[Any] = None
        self.sample_cache: Dict[str, Any] = {}
        self.instrument_cache: Dict[str, Any] = {}
        self.sample_dirs: List[str] = []
        self.custom_scales: Dict[str, List[Union[int, float]]] = {}
        self.project_path: Optional[str] = None
        self._fx_id_counter: int = 0
        self._fx_counter_lock: threading.Lock = threading.Lock()
        self._bus_parents: Dict[str, Tuple[Optional[str], str]] = {}
        self._bus_fx_nodes: Dict[str, List[Any]] = {}
        self._bus_amp_env_blocks: Dict[str, List[List[Tuple[float, float]]]] = {}
        self._in_run_track: bool = False
        self._pre_track_calls: List[str] = []
        self._pre_track_bars_used: bool = False
        self._pre_track_seed: Optional[int] = None
        self._tempo_maps: List[Any] = []
        self._humanize_onset_counts: Dict[Tuple[int, str, float, str], int] = {}
        self._child_spawn_counts: Dict[Tuple[int, str, float], int] = {}
        self._trace_event_hook: Optional[Callable[[Any, "Session"], None]] = None
        self._run_track_caller_code: Optional[Any] = None

    def _record_pre_track_call(self, call_str: str) -> None:
        if not self._in_run_track and not _is_in_thread():
            if call_str not in self._pre_track_calls:
                self._pre_track_calls.append(call_str)

    def reset(self) -> None:
        self.backend.reset()
        self.clock.reset()
        self.clock.set_bpm(120.0)
        if hasattr(self.backend, "clock"):
            self.backend.clock = self.clock
        self.current_synth = "beep"
        self.beats_per_bar = 4.0
        self.time_signature = (4, 4)
        self.default_groove = None
        self.default_dynamics = None
        self.target_length_beats = None
        self.target_length_seconds = None
        self.tail_mode = "keep"
        self.midi_bend_range = 2
        self.channels = 2
        self.backend.set_channels(2)
        if hasattr(self.backend, "set_seed"):
            self.backend.set_seed(self.seed)
        self.sections.clear()
        self._active_sections.clear()
        self.thread_runs.clear()
        self._active_threads.clear()
        self._retimed_callbacks.clear()
        self.dry_run_midi.clear()
        self.instrument_cache.clear()
        self.custom_scales.clear()
        self._bus_parents.clear()
        self._bus_fx_nodes.clear()
        self._bus_amp_env_blocks.clear()
        self._pre_track_calls.clear()
        self._pre_track_bars_used = False
        self._pre_track_seed = None
        self._tempo_maps.clear()
        self._humanize_onset_counts.clear()
        self._child_spawn_counts.clear()
        if hasattr(self, "_overrun_warning_by_event"):
            self._overrun_warning_by_event.clear()
        self._trace_event_hook = None
        self._run_track_caller_code = None
        if hasattr(self.clock, "_on_conductor_tempo_change"):
            self.clock._on_conductor_tempo_change.clear()
            self.clock._on_conductor_tempo_change.append(self._retime_conductor_events)
        _clear_thread_context()

    def _retime_conductor_events(self) -> None:
        for cb in list(self._retimed_callbacks):
            cb()
        self.backend.retime_all_fx_timelines()
        for tr in self.thread_runs:
            tr_clock = tr.get("clock")
            if tr_clock is not None:
                tr["end_beat"] = float(tr_clock.logical_beats)
            ev_objs = tr.get("event_objs")
            if ev_objs is not None:
                tr["events"] = [
                    (float(e._onset_beat), float(e._gate_end_beat))
                    for e in ev_objs
                    if hasattr(e, "_onset_beat")
                ]
        for sec in self.sections:
            sb = float(sec.get("start_beat", 0.0))
            eb = float(sec.get("end_beat", 0.0))
            if hasattr(self.clock, "resolve_beat_to_seconds"):
                s_sec = self.clock.resolve_beat_to_seconds(sb)
                e_sec = self.clock.resolve_beat_to_seconds(eb)
            else:
                s_sec = self.clock.beat_to_seconds(sb)
                e_sec = self.clock.beat_to_seconds(eb)
            sec["_start_seconds"] = s_sec
            sec["_end_seconds"] = e_sec
            sec["start_seconds"] = round(s_sec, 3)
            sec["end_seconds"] = round(e_sec, 3)

    @property
    def timeline_seconds(self) -> float:
        """Timeline length in seconds (target `length` if set, otherwise furthest clock or section position)."""
        if self.target_length_seconds is not None:
            return max(0.0, float(self.target_length_seconds))
        clock = getattr(self, "clock", None)
        clock_sec = getattr(clock, "timeline_seconds", getattr(clock, "logical_seconds", 0.0)) if clock is not None else 0.0
        if callable(clock_sec):
            clock_sec = clock_sec()
        sec_end = max(
            (float(s.get("_end_seconds", s.get("end_seconds", 0.0)) or 0.0) for s in getattr(self, "sections", [])),
            default=0.0,
        )
        return max(float(clock_sec or 0.0), sec_end, 0.0)

    def use_backend(
        self, name_or_backend: Union[str, AudioBackend], **kwargs: Any
    ) -> AudioBackend:
        """Switches the active audio backend ('native' or an AudioBackend instance)."""
        if hasattr(self.backend, "close"):
            try:
                self.backend.close()
            except Exception:
                pass
        if isinstance(name_or_backend, AudioBackend):
            self.backend = name_or_backend
            if hasattr(self.backend, "clock"):
                self.backend.clock = self.clock
            self.backend.set_channels(self.channels)
            if hasattr(self.backend, "set_seed"):
                self.backend.set_seed(self.seed)
            return self.backend
        name = _strip_colon(name_or_backend).lower()
        if name in ("native", "software", "pcm"):
            self.backend = NativeSynthBackend(**kwargs)
        else:
            raise ValueError(
                f"Unknown audio backend '{name_or_backend}'. Choose 'native' or pass an AudioBackend instance."
            )
        if hasattr(self.backend, "clock"):
            self.backend.clock = self.clock
        self.backend.set_channels(self.channels)
        if hasattr(self.backend, "set_seed"):
            self.backend.set_seed(self.seed)
        return self.backend


# Thread-local storage for multi-session and multi-project DAW isolation
_SESSION_LOCAL = threading.local()
_GLOBAL_DEFAULT_SESSION = Session()


def get_session() -> Session:
    """Returns the active Session for the current thread or timeline context."""
    local_session = getattr(_SESSION_LOCAL, "session", None)
    if local_session is not None:
        return local_session
    return _GLOBAL_DEFAULT_SESSION


set_session_provider(get_session)
set_context_session_provider(get_session)
set_notes_session_provider(get_session)


def set_session(session: Optional[Session]) -> Session:
    """Makes `session` active for the current thread and returns the previous session."""
    prev = get_session()
    _SESSION_LOCAL.session = session
    clear_thread_context()
    return prev


def _init_thread_context(clock: Any, source_name: Optional[str] = None) -> None:
    """Initializes per-thread context for a worker thread."""
    session = get_session()
    ctx = TimelineContext(
        clock=clock,
        source_name=source_name,
        synth=session.current_synth,
        groove=session.default_groove,
        dynamics=session.default_dynamics,
        tempo_map=getattr(clock, "tempo_map", None),
        rng=random.Random(session.seed),
        rng_seed=session.seed,
        counters={},
        session=session,
    )
    init_thread_context(ctx)


def _clear_thread_context() -> None:
    """Cleans up per-thread context after a thread or worker exits."""
    clear_thread_context()


def _is_in_thread() -> bool:
    """Returns True if running inside an in_thread worker or child stack frame."""
    return get_timeline_context().is_thread


_UNSET = object()


@contextmanager
def _scoped(**values: Any):
    """Temporarily overrides thread-local DSL state (clock, synth, rng), then restores it."""
    curr = get_timeline_context()
    valid_fields = set(TimelineContext.__dataclass_fields__)
    matched = {k: v for k, v in values.items() if k in valid_fields}
    if "fx_stack" in values and isinstance(values["fx_stack"], list):
        matched["fx_stack"] = tuple(values["fx_stack"])
    push_timeline_context(replace(curr, **matched))
    try:
        yield
    finally:
        pop_timeline_context()


def set_dry_run(
    enabled: bool,
    track_observer: Optional[Callable[[Session, str], None]] = None,
    trace_event_hook: Optional[Callable[[Any, Session], None]] = None,
) -> tuple:
    """Turns dry-run mode on or off and returns the previous `(enabled, observer)` pair.

    In dry-run mode `sync()` never blocks, and `run_track` hands its finished session to
    `track_observer(session, output_path)` instead of rendering or playing it.
    """
    sess = get_session()
    previous = (getattr(sess, "dry_run", False), getattr(sess, "track_observer", None))
    sess.dry_run = bool(enabled)
    sess.track_observer = track_observer
    sess._trace_event_hook = trace_event_hook if enabled else None
    if hasattr(sess.backend, "_trace_event_hook"):
        if enabled and trace_event_hook is not None:
            sess.backend._trace_event_hook = (
                lambda ev, _s=sess: _s._trace_event_hook(ev, _s)
                if _s._trace_event_hook is not None
                else None
            )
        else:
            sess.backend._trace_event_hook = None
    if hasattr(sess, "dry_run_midi"):
        sess.dry_run_midi.clear()
    return previous


def set_render_context(ctx: Any) -> Any:
    """Installs the object whose `render_track(session, output, midi)` replaces run_track's rendering."""
    sess = get_session()
    previous = getattr(sess, "render_context", None)
    sess.render_context = ctx
    return previous


def get_render_context() -> Any:
    """Returns the active render context."""
    return getattr(get_session(), "render_context", None)


_PLAY_OVERRIDE: Optional[bool] = None


def set_play_override(enabled: Optional[bool]) -> Optional[bool]:
    """Overrides `play_after` in `run_track` (e.g. for CLI `--play` / `--no-play`). Returns previous value."""
    global _PLAY_OVERRIDE
    previous = _PLAY_OVERRIDE
    _PLAY_OVERRIDE = None if enabled is None else bool(enabled)
    return previous


def get_play_override() -> Optional[bool]:
    """Returns the current `play_after` override setting."""
    return _PLAY_OVERRIDE


def _reset_written_wavs() -> list:
    """Initializes a thread-local list of master WAV paths written by `run_track`."""
    wavs: list = []
    _SESSION_LOCAL.written_wavs = wavs
    return wavs


def _clear_written_wavs() -> None:
    """Clears the thread-local list of master WAV paths written by `run_track`."""
    _SESSION_LOCAL.written_wavs = None


def _direct_run_script_to_backup() -> Optional[str]:
    """Return `__main__.__file__` when `run_track` is executed directly via `python song.py`.

    Excludes `monochord` internals (`compare`, `audition`, `demo`, `cli`), `unittest` / test runners,
    and temporary scripts under `tempfile.gettempdir()`.
    """
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    if not isinstance(main_file, str) or not main_file.endswith(".py") or not os.path.isfile(main_file):
        return None
    abs_main = os.path.realpath(os.path.abspath(main_file))
    monochord_dir = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    repo_tests_dir = os.path.join(os.path.dirname(monochord_dir), "tests")
    tmp_dir = os.path.realpath(os.path.abspath(tempfile.gettempdir()))
    for excluded_dir in (monochord_dir, repo_tests_dir, tmp_dir):
        try:
            if os.path.commonpath([abs_main, excluded_dir]) == excluded_dir:
                return None
        except ValueError:
            pass
    parts = set(os.path.normpath(abs_main).split(os.sep))
    if "unittest" in parts or "pytest" in parts:
        return None
    this_file = os.path.realpath(os.path.abspath(__file__))
    reached_main = False
    frame = sys._getframe(0)
    while frame is not None:
        code_file = frame.f_code.co_filename
        if code_file and not code_file.startswith("<"):
            abs_code = os.path.realpath(os.path.abspath(code_file))
            if abs_code != this_file and not abs_code.endswith(os.sep + "contextlib.py"):
                for excluded_dir in (monochord_dir, repo_tests_dir, tmp_dir):
                    try:
                        if os.path.commonpath([abs_code, excluded_dir]) == excluded_dir:
                            return None
                    except ValueError:
                        pass
                caller_parts = set(os.path.normpath(abs_code).split(os.sep))
                if "unittest" in caller_parts or "pytest" in caller_parts:
                    return None
                if abs_code == abs_main:
                    reached_main = True
                    break
        frame = frame.f_back
    return os.path.abspath(main_file) if reached_main else None


def _rng() -> random.Random:
    """Returns the thread-local RNG if inside a thread, or the session RNG."""
    return get_timeline_context().rng or get_session().rng


def use_random_seed(seed: int) -> None:
    """Restarts this thread's random stream from `seed`, making results repeatable."""
    seed_int = int(seed)
    rng = random.Random(seed_int)
    curr = get_timeline_context()
    in_thr = _is_in_thread()
    set_timeline_context(
        replace(
            curr,
            rng=rng,
            rng_seed=seed_int,
            humanize_seed=seed_int if in_thr else None,
            child_seq=0,
        )
    )
    if not in_thr:
        sess = get_session()
        sess.rng = rng
        sess.seed = seed_int
        sess._humanize_onset_counts.clear()
        sess._child_spawn_counts.clear()
        if hasattr(sess.backend, "set_seed"):
            sess.backend.set_seed(seed_int)
        if not getattr(sess, "_in_run_track", False):
            sess._pre_track_seed = seed_int
    else:
        sess = get_session()
        t_name = curr.source_name or "main"
        for k in [
            k
            for k in sess._humanize_onset_counts
            if (len(k) == 4 and k[1] == t_name) or (len(k) == 5 and k[2] == t_name)
        ]:
            del sess._humanize_onset_counts[k]
        for k in [k for k in sess._child_spawn_counts if k[0] == seed_int]:
            del sess._child_spawn_counts[k]


def rand(max: float = 1.0) -> float:
    """Random float in [0, max)."""
    return _rng().random() * max


def rand_i(max: int = 2) -> int:
    """Random integer in [0, max)."""
    return _rng().randrange(max)


def rrand(low: float, high: float) -> float:
    """Random float between low and high."""
    return _rng().uniform(low, high)


def rrand_i(low: int, high: int) -> int:
    """Random integer between low and high, inclusive."""
    return _rng().randint(low, high)


def dice(sides: int = 6) -> int:
    """Rolls a die: random integer from 1 to `sides`."""
    return _rng().randint(1, sides)


def one_in(n: int) -> bool:
    """True with probability 1/n."""
    return _rng().randrange(n) == 0


def choose(items: Sequence[Any]) -> Any:
    """Random element of a list, tuple or ring."""
    if len(items) == 0:
        raise ValueError("choose() from an empty sequence")
    return items[_rng().randrange(len(items))]


def shuffle(items: Sequence[Any]) -> Ring:
    """A randomly reordered ring of the items."""
    pool = list(items)
    _rng().shuffle(pool)
    return Ring(pool)


def in_thread(
    fn: Optional[Callable[[], None]] = None,
    *,
    name: Optional[str] = None,
    bus: Optional[str] = None,
    send: Optional[float] = None,
):
    """Runs `fn` on its own timeline, starting at the caller's current time.

    The caller's clock is not advanced. It runs immediately on a copy of the clock,
    so the result is the same without real concurrency. Each thread receives an
    independent RNG seed derived from `(parent seed, thread name, spawn beat)` so
    spawning a helper thread does not shift sibling threads' random streams.
    Usable as a decorator.

    Args:
        fn: Function to execute on its own timeline.
        name: Name of the thread (used for logging and stem exports).
        bus: Optional sub-bus name to route events from this thread into.
        send: Optional send level (0.0 to 1.0) to route events into shared FX bus.

    Example:
        >>> @in_thread(name="bass", bus="bass")
        ... def bass():
        ...     play("C2"); sleep(1); play("G2")
    """
    if fn is None:
        return lambda f: in_thread(f, name=name, bus=bus, send=send)

    session = get_session()
    parent_ctx = get_timeline_context()
    parent_clock = parent_ctx.clock or session.clock
    active_threads = getattr(session, "_active_threads", None)
    if active_threads:
        origin = active_threads[0]
        start_beat = float(origin["start_beat"])
        enclosing_sec = origin["enclosing_section"]
        before_sections = bool(origin.get("before_sections", False))
        origin_run: Optional[Dict[str, Any]] = origin
    else:
        start_beat = float(parent_clock.logical_beats)
        enclosing_sec = (
            dict(session._active_sections[-1])
            if getattr(session, "_active_sections", None)
            else None
        )
        before_sections = enclosing_sec is None and not getattr(session, "sections", None)
        origin_run = None
    child_clock = parent_clock.fork()
    label = name or getattr(fn, "__name__", "thread")
    if hasattr(session, "thread_names"):
        session.thread_names.add(label)

    # Increment child sequence in parent context so siblings get distinct seeds
    set_timeline_context(replace(parent_ctx, child_seq=parent_ctx.child_seq + 1))

    child_ctx = parent_ctx.fork(clock=child_clock, name=label, bus=bus, send=send)
    if (
        bus is not None
        and child_ctx.bus_name == bus
        and hasattr(session, "backend")
        and hasattr(session.backend, "register_bus_parent")
    ):
        parent_node = None
        for st_node in reversed(parent_ctx.fx_stack):
            if getattr(st_node, "bus_fx", False) and (
                st_node.bus == bus or st_node.bus == parent_ctx.send_bus
            ):
                continue
            parent_node = st_node
            break
        p_id = parent_node.fx_id if parent_node is not None else None
        p_bus = (
            parent_ctx.bus_name
            if (parent_ctx.bus_name and parent_ctx.bus_name != bus)
            else None
        )
        sp_bus = (
            parent_ctx.send_bus
            if (parent_ctx.send_bus and parent_ctx.send_bus != bus)
            else None
        )
        bk_parents = getattr(session.backend, "_bus_parents", {})
        if bus not in bk_parents:
            try:
                session.backend.register_bus_parent(
                    bus, p_id, parent_bus=p_bus, send_parent_bus=sp_bus
                )
            except TypeError:
                session.backend.register_bus_parent(bus, p_id)
        elif (
            sp_bus is not None
            and getattr(session.backend, "_bus_send_parent", {}).get(bus) is None
            and hasattr(session.backend, "_bus_is_descendant_of")
            and not session.backend._bus_is_descendant_of(sp_bus, bus)
        ):
            session.backend._bus_send_parent[bus] = str(sp_bus)
            if hasattr(session.backend, "_invalidate_fx_caches"):
                session.backend._invalidate_fx_caches()
    notes_before = len(getattr(session.backend, "events", []))
    samples_before = len(getattr(session.backend, "sample_events", []))

    unwrapped_fn = fn
    monochord_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for _ in range(16):
        try:
            nxt = inspect.unwrap(unwrapped_fn)
        except Exception:
            nxt = unwrapped_fn
        if isinstance(nxt, functools.partial):
            nxt = nxt.func
        if nxt is not unwrapped_fn:
            unwrapped_fn = nxt
            continue
        c_obj = getattr(unwrapped_fn, "__code__", None)
        clos = getattr(unwrapped_fn, "__closure__", None)
        if c_obj is not None and clos:
            c_file = os.path.abspath(c_obj.co_filename) if c_obj.co_filename else ""
            if c_file.startswith(monochord_root + os.sep):
                fn_cells = [
                    cell.cell_contents
                    for cell in clos
                    if callable(getattr(cell, "cell_contents", None))
                ]
                if len(fn_cells) == 1 and fn_cells[0] is not unwrapped_fn:
                    unwrapped_fn = fn_cells[0]
                    continue
        break

    spawn_file: Optional[str] = None
    spawn_line: Optional[int] = None
    if getattr(session, "_trace_event_hook", None) is not None:
        dsl_dir = os.path.dirname(os.path.abspath(__file__))
        sp_frame = sys._getframe(1)
        while sp_frame is not None:
            sp_fname = sp_frame.f_code.co_filename
            if sp_fname and not sp_fname.startswith("<"):
                abs_sp = os.path.abspath(sp_fname)
                if os.path.dirname(abs_sp) != dsl_dir and not abs_sp.endswith(os.sep + "contextlib.py"):
                    spawn_file = abs_sp
                    spawn_line = sp_frame.f_lineno
                    break
            sp_frame = sp_frame.f_back

    run_entry: Dict[str, Any] = {
        "name": label,
        "fn_name": getattr(unwrapped_fn, "__name__", getattr(fn, "__name__", label)),
        "code": getattr(unwrapped_fn, "__code__", getattr(fn, "__code__", None)),
        "spawn_file": spawn_file,
        "spawn_line": spawn_line,
        "start_beat": start_beat,
        "end_beat": start_beat,
        "enclosing_section": enclosing_sec,
        "before_sections": before_sections,
        "origin_run": origin_run,
        "events": [],
        "clock": child_clock,
    }
    if active_threads is not None:
        active_threads.append(run_entry)

    push_timeline_context(child_ctx)
    try:
        fn()
    finally:
        pop_timeline_context()
        if active_threads is not None and active_threads:
            active_threads.pop()
        direct_event_objs: List[Any] = []
        direct_events: List[Tuple[float, float]] = []
        for ev in getattr(session.backend, "events", [])[notes_before:]:
            if getattr(ev, "_clock", None) is child_clock and hasattr(ev, "_onset_beat"):
                direct_event_objs.append(ev)
                direct_events.append((float(ev._onset_beat), float(ev._gate_end_beat)))
        for se in getattr(session.backend, "sample_events", [])[samples_before:]:
            if getattr(se, "_clock", None) is child_clock and hasattr(se, "_onset_beat"):
                direct_event_objs.append(se)
                direct_events.append((float(se._onset_beat), float(se._gate_end_beat)))
        run_entry["end_beat"] = float(child_clock.logical_beats)
        run_entry["events"] = direct_events
        run_entry["event_objs"] = direct_event_objs
        if hasattr(session, "thread_runs"):
            session.thread_runs.append(run_entry)
    return fn


def _export_midi(session: Session, path: Optional[str]) -> None:
    from monochord.core.samples import SAMPLE_ALIASES

    clock = session.clock
    bpm = getattr(clock, "start_bpm", clock.bpm)
    tempo_changes = getattr(clock, "get_tempo_changes", lambda: None)()
    time_signature_changes = getattr(clock, "get_time_signature_changes", lambda: None)()
    time_sig = getattr(session, "time_signature", None)
    if time_sig is None:
        bpb = getattr(session, "beats_per_bar", 4.0)
        time_sig = (int(round(bpb)), 4)
    else:
        expected_bpb = float(time_sig[0]) * (4.0 / float(time_sig[1]))
        actual_bpb = getattr(session, "beats_per_bar", expected_bpb)
        if abs(actual_bpb - expected_bpb) > 1e-4:
            time_sig = (int(round(actual_bpb)), 4)
            if time_signature_changes == [(0.0, (4, 4))]:
                time_signature_changes = [(0.0, time_sig)]
    if time_signature_changes == [(0.0, (4, 4))] and time_sig != (4, 4):
        time_signature_changes = [(0.0, time_sig)]
    if time_signature_changes:
        time_sig = time_signature_changes[0][1]

    # GM drum mapping for bundled kit (on Channel 10 -> channel index 9)
    GM_DRUM_MAP = {
        "kick": 36,
        "snare": 38,
        "clap": 39,
        "hat_closed": 42,
        "hat_open": 46,
        "tom": 45,
        "cymbal": 49,
        "cowbell": 56,
    }
    UNPITCHED_SYNTHS = {"noise", "pink_noise", "pink", "pnoise"}
    LOOP_SAMPLES = {"loop_amen", "loop_breakbeat"}

    # Group accepted events by stem/source
    raw_events_by_source: Dict[str, List[Dict[str, Any]]] = {}
    unpitched_count = 0
    unpitched_synths: List[str] = []
    microtonal_count = 0
    max_bend_cents = 0.0
    glide_ramp_count = 0
    flattened_glide_count = 0
    bend_range_semi = int(getattr(session, "midi_bend_range", 2))
    bend_range_cents = float(bend_range_semi) * 100.0

    for e in getattr(session.backend, "events", []):
        src = e.source or "main"
        synth_name = getattr(e, "synth", "")
        if synth_name in UNPITCHED_SYNTHS:
            unpitched_count += 1
            if synth_name not in unpitched_synths:
                unpitched_synths.append(synth_name)
            continue
        h_cents = float(getattr(e, "humanize_cents", 0.0) or 0.0)
        h_semi = h_cents / 100.0
        nom_freq = getattr(e, "nominal_freq", None)
        exact_midi = (
            hz_to_midi(float(nom_freq))
            if nom_freq is not None
            else (hz_to_midi(e.freq) - h_semi)
        )
        p = int(round(exact_midi))
        cents = (exact_midi - p) * 100.0
        cents_diff = abs(cents)
        if cents_diff >= 0.5:
            microtonal_count += 1
            if cents_diff > max_bend_cents:
                max_bend_cents = cents_diff
            bend_cents = cents
        else:
            bend_cents = 0.0
        # Gate duration (attack + decay + sustain), fallback to release if 0
        gate_sec = e.attack + e.decay + e.sustain
        if gate_sec <= 0.0:
            gate_sec = e.release
        if gate_sec <= 0.0:
            gate_sec = 0.1

        st = float(e.start_time)
        sec_to_beat = getattr(clock, "resolve_seconds_to_beat", getattr(clock, "seconds_to_beat", None))
        if sec_to_beat is not None:
            sb = float(sec_to_beat(st))
            eb = float(sec_to_beat(st + gate_sec))
            dur_b = max(0.001, eb - sb)
        else:
            sb = st * (bpm / 60.0)
            dur_b = max(0.001, gate_sec * (bpm / 60.0))

        glide_pts: List[Tuple[float, float]] = []
        raw_freq_env = getattr(e, "freq_env", None)
        if raw_freq_env and len(raw_freq_env) >= 2:
            for t_off, f_hz in raw_freq_env:
                t_clamped = max(0.0, float(t_off))
                if sec_to_beat is not None:
                    b_off = max(0.0, min(dur_b, float(sec_to_beat(st + t_clamped)) - sb))
                else:
                    b_off = max(0.0, min(dur_b, t_clamped * (bpm / 60.0)))
                pt_cents = ((hz_to_midi(float(f_hz)) - h_semi) - p) * 100.0
                glide_pts.append((b_off, pt_cents))
            if not any(abs(c_val - bend_cents) >= 0.5 for _, c_val in glide_pts):
                glide_pts = []
        elif getattr(e, "target_freq", None) is not None:
            target_cents = ((hz_to_midi(float(e.target_freq)) - h_semi) - p) * 100.0
            if abs(target_cents - bend_cents) >= 0.5:
                raw_slide_dur = float(getattr(e, "slide_dur", 0.0) or 0.0)
                slide_sec = min(gate_sec, raw_slide_dur) if raw_slide_dur > 0.0 else gate_sec
                if sec_to_beat is not None:
                    slide_b = max(0.001, min(dur_b, float(sec_to_beat(st + slide_sec)) - sb))
                else:
                    slide_b = max(0.001, min(dur_b, slide_sec * (bpm / 60.0)))
                glide_pts = [(0.0, bend_cents), (slide_b, target_cents)]
                if slide_b < dur_b - 1e-6:
                    glide_pts.append((dur_b, target_cents))

        pitch_bend_env: Tuple[Tuple[float, float], ...] = ()
        if glide_pts:
            max_glide_abs = max(abs(c_val) for _, c_val in glide_pts)
            if max_glide_abs <= bend_range_cents + 1e-6:
                pitch_bend_env = tuple(glide_pts)
                glide_ramp_count += 1
            else:
                all_midi_vals = [exact_midi] + [p + c_val / 100.0 for _, c_val in glide_pts]
                cand_p = max(0, min(127, int(round(0.5 * (min(all_midi_vals) + max(all_midi_vals))))))
                if cand_p != p and max(abs(m - cand_p) * 100.0 for m in all_midi_vals) <= bend_range_cents + 1e-6:
                    delta_cents = (p - cand_p) * 100.0
                    p = cand_p
                    new_cents = (exact_midi - p) * 100.0
                    bend_cents = new_cents if abs(new_cents) >= 0.5 else 0.0
                    glide_pts = [(b_off, c_val + delta_cents) for b_off, c_val in glide_pts]
                    pitch_bend_env = tuple(glide_pts)
                    glide_ramp_count += 1
                else:
                    flattened_glide_count += 1

        raw_events_by_source.setdefault(src, []).append({
            "is_drum": False,
            "note": p,
            "pitch_bend_cents": bend_cents,
            "pitch_bend_env": pitch_bend_env,
            "start_time": e.start_time,
            "dur_sec": gate_sec,
            "amp": float(e.amp),
        })

    if unpitched_count > 0:
        synths_str = ", ".join(f"'{s}'" for s in unpitched_synths)
        noun = "note" if unpitched_count == 1 else "notes"
        msg = f"MIDI export: skipped {unpitched_count} unpitched synth {noun} ({synths_str})"
        if msg not in session.info:
            session.info.append(msg)

    for se in getattr(session.backend, "sample_events", []):
        src = se.source or "main"
        midi_pitch = getattr(se, "midi_pitch", None)
        if midi_pitch is not None:
            exact_midi = float(midi_pitch)
            p = int(round(exact_midi))
            cents = (exact_midi - p) * 100.0
            cents_diff = abs(cents)
            if cents_diff >= 0.5:
                microtonal_count += 1
                if cents_diff > max_bend_cents:
                    max_bend_cents = cents_diff
                bend_cents = cents
            else:
                bend_cents = 0.0
            att = se.attack if getattr(se, "attack", None) is not None else 0.0
            dec = se.decay if getattr(se, "decay", None) is not None else 0.0
            sus = se.sustain if getattr(se, "sustain", None) is not None else 0.0
            gate_sec = att + dec + sus
            if gate_sec <= 0.0:
                rel = se.release if getattr(se, "release", None) is not None else 0.0
                if rel > 0.0:
                    gate_sec = rel
                elif getattr(se, "duration", None) is not None and se.duration > 0.0:
                    gate_sec = se.duration
                else:
                    gate_sec = 0.1

            st = float(se.start_time)
            sec_to_beat = getattr(clock, "resolve_seconds_to_beat", getattr(clock, "seconds_to_beat", None))
            if sec_to_beat is not None:
                sb = float(sec_to_beat(st))
                eb = float(sec_to_beat(st + gate_sec))
                dur_b = max(0.001, eb - sb)
            else:
                sb = st * (bpm / 60.0)
                dur_b = max(0.001, gate_sec * (bpm / 60.0))

            se_glide_pts: List[Tuple[float, float]] = []
            raw_rate_env = getattr(se, "rate_env", None)
            base_rate = abs(float(getattr(se, "rate", 1.0) or 1.0))
            if raw_rate_env and len(raw_rate_env) >= 2 and base_rate > 1e-9:
                for t_off, r_val in raw_rate_env:
                    t_clamped = max(0.0, float(t_off))
                    if sec_to_beat is not None:
                        b_off = max(0.0, min(dur_b, float(sec_to_beat(st + t_clamped)) - sb))
                    else:
                        b_off = max(0.0, min(dur_b, t_clamped * (bpm / 60.0)))
                    r_abs = max(1e-9, abs(float(r_val)))
                    pt_midi = exact_midi + 12.0 * math.log2(r_abs / base_rate)
                    pt_cents = (pt_midi - p) * 100.0
                    se_glide_pts.append((b_off, pt_cents))
                if not any(abs(c_val - bend_cents) >= 0.5 for _, c_val in se_glide_pts):
                    se_glide_pts = []

            se_pitch_bend_env: Tuple[Tuple[float, float], ...] = ()
            if se_glide_pts:
                max_se_glide_abs = max(abs(c_val) for _, c_val in se_glide_pts)
                if max_se_glide_abs <= bend_range_cents + 1e-6:
                    se_pitch_bend_env = tuple(se_glide_pts)
                    glide_ramp_count += 1
                else:
                    se_midi_vals = [exact_midi] + [p + c_val / 100.0 for _, c_val in se_glide_pts]
                    cand_p = max(0, min(127, int(round(0.5 * (min(se_midi_vals) + max(se_midi_vals))))))
                    if cand_p != p and max(abs(m - cand_p) * 100.0 for m in se_midi_vals) <= bend_range_cents + 1e-6:
                        delta_cents = (p - cand_p) * 100.0
                        p = cand_p
                        new_cents = (exact_midi - p) * 100.0
                        bend_cents = new_cents if abs(new_cents) >= 0.5 else 0.0
                        se_glide_pts = [(b_off, c_val + delta_cents) for b_off, c_val in se_glide_pts]
                        se_pitch_bend_env = tuple(se_glide_pts)
                        glide_ramp_count += 1
                    else:
                        flattened_glide_count += 1

            raw_a = getattr(se, "raw_amp", None)
            raw_events_by_source.setdefault(src, []).append({
                "is_drum": False,
                "note": p,
                "pitch_bend_cents": bend_cents,
                "pitch_bend_env": se_pitch_bend_env,
                "start_time": se.start_time,
                "dur_sec": gate_sec,
                "amp": float(raw_a if raw_a is not None else se.amp),
            })
            continue
        base_name = os.path.splitext(os.path.basename(se.sample_path))[0].lower()
        canonical = SAMPLE_ALIASES.get(base_name, base_name)
        if canonical not in GM_DRUM_MAP:
            msg = f"MIDI export: skipped unmapped sample '{base_name}'"
            target_list = (
                session.info
                if (canonical in LOOP_SAMPLES or base_name.startswith("loop_"))
                else session.warnings
            )
            if msg not in target_list:
                target_list.append(msg)
            continue
        p = GM_DRUM_MAP[canonical]
        att = se.attack if getattr(se, "attack", None) is not None else 0.0
        dec = se.decay if getattr(se, "decay", None) is not None else 0.0
        sus = se.sustain if getattr(se, "sustain", None) is not None else 0.0
        gate_sec = att + dec + sus
        if gate_sec <= 0.0:
            gate_sec = se.duration if (getattr(se, "duration", None) is not None and se.duration > 0) else 0.1
            if gate_sec > 0.5:
                gate_sec = 0.5
        raw_a = getattr(se, "raw_amp", None)
        raw_events_by_source.setdefault(src, []).append({
            "is_drum": True,
            "note": p,
            "start_time": se.start_time,
            "dur_sec": gate_sec,
            "amp": float(raw_a if raw_a is not None else se.amp),
        })

    if microtonal_count > 0:
        m_noun = "note" if microtonal_count == 1 else "notes"
        msg = (
            f"MIDI export: {microtonal_count} microtonal {m_noun} exported with pitch bend "
            f"(up to {round(max_bend_cents)} cents)"
        )
        if msg not in session.info:
            session.info.append(msg)

    if glide_ramp_count > 0:
        g_noun = "glide" if glide_ramp_count == 1 else "glides"
        r_noun = "ramp" if glide_ramp_count == 1 else "ramps"
        msg = f"MIDI export: {glide_ramp_count} pitch {g_noun} exported as pitch-bend {r_noun}"
        if msg not in session.info:
            session.info.append(msg)

    if flattened_glide_count > 0:
        f_noun = "glide" if flattened_glide_count == 1 else "glides"
        msg = (
            f"MIDI export: {flattened_glide_count} pitch {f_noun} "
            f"(exceeds ±{bend_range_semi}-semitone bend window, {2 * bend_range_semi}-semitone max span) "
            "flattened to initial pitch"
        )
        if msg not in session.info:
            session.info.append(msg)

    sec_to_beat = getattr(clock, "resolve_seconds_to_beat", getattr(clock, "seconds_to_beat", None))
    target_len_b = getattr(session, "target_length_beats", None)
    if target_len_b is not None:
        piece_beats = max(0.0, float(target_len_b))
    else:
        tl_sec = float(getattr(session, "timeline_seconds", 0.0) or 0.0)
        if sec_to_beat is not None:
            tl_beats = float(sec_to_beat(tl_sec))
        else:
            tl_beats = tl_sec * (bpm / 60.0)
        clk_beats = float(getattr(clock, "logical_beats", 0.0) or 0.0)
        sec_beats = max(
            (float(s.get("end_beat", 0.0) or 0.0) for s in getattr(session, "sections", [])),
            default=0.0,
        )
        tr_beats = 0.0
        for tr in getattr(session, "thread_runs", []):
            tr_end_b = float(tr.get("end_beat", 0.0) or 0.0)
            tr_clk = tr.get("clock")
            has_custom_tempo = tr_clk is not None and (
                not getattr(tr_clk, "_follows_conductor", True)
                or any(getattr(s, "custom", False) for s in getattr(tr_clk, "_tempo_history", []))
            )
            if has_custom_tempo and hasattr(tr_clk, "beat_to_seconds") and sec_to_beat is not None:
                tr_end_b = float(sec_to_beat(tr_clk.beat_to_seconds(tr_end_b)))
            tr_beats = max(tr_beats, tr_end_b)
        piece_beats = max(0.0, tl_beats, clk_beats, sec_beats, tr_beats)

    backend_sources = set()
    if hasattr(session.backend, "stem_sources"):
        backend_sources.update(session.backend.stem_sources())
    for s in raw_events_by_source:
        backend_sources.add(s)
    backend_sources = {
        s
        for s in backend_sources
        if not s.startswith("stem_") and raw_events_by_source.get(s)
    }
    if not backend_sources:
        backend_sources.add("main")

    ordered_sources = (["main"] if "main" in backend_sources else []) + sorted(
        s for s in backend_sources if s != "main"
    )

    MELODIC_CHANNELS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15]
    DRUM_CHANNEL = 9
    melodic_idx = 0

    tracks: List[MidiTrack] = []

    for t_idx, src in enumerate(ordered_sources, start=1):
        items = raw_events_by_source.get(src, [])
        has_melodic = any(not it["is_drum"] for it in items)
        if has_melodic:
            stem_melodic_ch = MELODIC_CHANNELS[melodic_idx % len(MELODIC_CHANNELS)]
            melodic_idx += 1
        else:
            stem_melodic_ch = DRUM_CHANNEL

        track_notes: List[MidiNote] = []
        if items:
            amps = [it["amp"] for it in items]
            min_amp = min(amps)
            max_amp = max(amps)
            vel_scale = min(1.0, max(0.0, max_amp) / 0.1)

            for it in items:
                amp = it["amp"]
                if max_amp - min_amp > 1e-6:
                    norm = (amp - min_amp) / (max_amp - min_amp)
                    vel = int(round((40.0 + norm * 75.0) * vel_scale))
                else:
                    clamped_amp = max(0.0, min(1.0, amp))
                    vel = int(round((40.0 + clamped_amp * 75.0) * vel_scale))
                vel = max(1, min(127, vel))

                st = it["start_time"]
                dur_s = it["dur_sec"]
                if sec_to_beat is not None:
                    sb = sec_to_beat(st)
                    eb = sec_to_beat(st + dur_s)
                    dur_b = max(0.001, eb - sb)
                else:
                    sb = st * (bpm / 60.0)
                    dur_b = max(0.001, dur_s * (bpm / 60.0))

                ch = DRUM_CHANNEL if it["is_drum"] else stem_melodic_ch
                track_notes.append(
                    MidiNote(
                        note=it["note"],
                        start_beat=sb,
                        duration_beats=dur_b,
                        start_time=st,
                        duration=dur_s,
                        velocity=vel,
                        channel=ch,
                        track=t_idx,
                        pitch_bend_cents=float(it.get("pitch_bend_cents", 0.0)),
                        pitch_bend_env=tuple(it.get("pitch_bend_env", ())),
                    )
                )

        track_notes.sort(key=lambda x: (x.start_beat, x.note, x.pitch_bend_cents))
        channels_in_track = sorted({n.channel for n in track_notes}) if track_notes else [stem_melodic_ch]
        tracks.append(
            MidiTrack(
                index=t_idx,
                name=src,
                notes=track_notes,
                channels=channels_in_track,
                duration_beats=piece_beats,
            )
        )

    if path is not None:
        write_midi(
            output_path=path,
            bpm=bpm,
            tempo_changes=tempo_changes,
            time_signature=time_sig,
            time_signature_changes=time_signature_changes,
            format=1,
            tracks=tracks,
            duration_beats=piece_beats,
            midi_bend_range=bend_range_semi,
        )
        if not getattr(session, "dry_run", False):
            print(f"🎹 Saved MIDI to: {path}")


_VALID_TAIL_MODES = ("cut", "fade", "keep")


def _validate_channels(channels: Any) -> int:
    if isinstance(channels, bool) or not isinstance(channels, numbers.Integral):
        raise TypeError(
            f"channels must be 1 (mono) or 2 (stereo), got {type(channels).__name__}: {channels!r}"
        )
    ch = int(channels)
    if ch not in (1, 2):
        raise ValueError(
            f"channels must be 1 (mono) or 2 (stereo), got {channels!r}; valid choices: 1, 2"
        )
    return ch


@contextmanager
def run_track(
    output_wav: Optional[str] = "render/song.wav",
    play_after: bool = True,
    backend: Optional[AudioBackend] = None,
    midi: Optional[str] = None,
    beats: Optional[float] = None,
    gain_db: Optional[float] = None,
    length: Optional[float] = None,
    tail: str = "keep",
    channels: int = 2,
    midi_bend_range: int = 2,
):
    """Context manager for rendering a complete piece of music.

    Each track runs in a fresh Session (new clock, backend and synth state), and
    the previous session is restored afterwards. If the body raises, nothing is
    rendered.

    Pass `backend=` (an AudioBackend instance) to render with something other than the
    default native synth.
    Pass `midi="render/song.mid"` (or `midi="song.mid"`) to export scheduled notes to a Standard MIDI File.
    Pass `midi_bend_range=N` (integer semitones in `1..96`, default `2`) to set MIDI pitch-bend
    sensitivity (emitted as standard RPN `0, 0` per microtonal/glide channel) so wide glides
    up to `±N` semitones (`2*N` total span) export and round-trip without flattening.
    Pass `beats=N` to set or extend the track length to at least N beats.
    Pass `length=N` (in beats, or `length=bars(N)` which resolves against the track's
    active `use_time_signature(...)` inside the block) and `tail="cut"|"fade"|"keep"`
    to set an exact timeline length and control whether reverb/release tails after the
    timeline are cut, faded out, or kept.
    Pass `gain_db=N` (e.g. `gain_db=-2.0` or using `suggested_gain_reduction_db`)
    to adjust the master gain in decibels after top-level FX and before final soft-limiting.
    Pass `channels=1` (`1` = mono, `2` = default stereo) to sum `(L + R) / 2` after the
    soft limiter, write 1-channel WAVs for master and stems, report pre-folddown
    `stereo_correlation`, and report mono BS.1770 LUFS (3.0 LU lower than dual-mono stereo).

    Example:
        with run_track("render/demo.wav", midi="render/demo.mid", length=16, tail="fade"):
            use_bpm(128)
            use_synth("saw")
            play("C4")
            sleep(1)
            play("G4")
    """
    ch = _validate_channels(channels)
    bend_range = _validate_midi_bend_range(midi_bend_range)
    if not isinstance(tail, str):
        raise ValueError(
            f"unknown tail mode {tail!r}; valid choices: 'cut', 'fade', 'keep'"
        )
    tail_mode = _strip_colon(tail).lower()
    if tail_mode not in _VALID_TAIL_MODES:
        raise ValueError(
            f"unknown tail mode {tail!r}; valid choices: 'cut', 'fade', 'keep'"
        )
    if length is not None:
        if isinstance(length, bool) or not isinstance(length, (int, float)):
            raise TypeError(
                f"length must be a positive number of beats, got {type(length).__name__}: {length!r}"
            )
        if not math.isfinite(length) or length <= 0:
            raise ValueError(
                f"length must be a positive number of beats, got {length!r}"
            )
    if beats is not None:
        if isinstance(beats, bool) or not isinstance(beats, (int, float)):
            raise TypeError(
                f"beats must be a positive number of beats, got {type(beats).__name__}: {beats!r}"
            )
        if not math.isfinite(beats) or beats <= 0:
            raise ValueError(
                f"beats must be a positive number of beats, got {beats!r}"
            )

    session = Session(backend=backend)
    session._in_run_track = True
    session.channels = ch
    session.midi_bend_range = bend_range
    session.backend.set_channels(ch)
    session.tail_mode = tail_mode
    if hasattr(session.backend, "tail_mode"):
        session.backend.tail_mode = tail_mode
    if gain_db is not None:
        if isinstance(gain_db, bool) or not isinstance(gain_db, (int, float)):
            raise TypeError(
                f"gain_db must be a number (dB), got {type(gain_db).__name__}: {gain_db!r}"
            )
        if not math.isfinite(gain_db):
            raise ValueError(f"gain_db must be finite, got {gain_db!r}")
        session.gain_db = float(gain_db)
        linear_gain = 10.0 ** (float(gain_db) / 20.0)
        if hasattr(session.backend, "set_master_gain"):
            session.backend.set_master_gain(linear_gain)
    previous = set_session(session)
    if previous is not None:
        session.dry_run = getattr(previous, "dry_run", False)
        session.dry_run_midi = getattr(previous, "dry_run_midi", session.dry_run_midi)
        session.track_observer = getattr(previous, "track_observer", None)
        session._trace_event_hook = getattr(previous, "_trace_event_hook", None)
        session.render_context = getattr(previous, "render_context", None)
        session.project_path = getattr(previous, "project_path", None) or get_active_project_path()
        prev_custom_scales = getattr(previous, "custom_scales", None)
        if prev_custom_scales:
            session.custom_scales.update(
                {k: list(v) for k, v in prev_custom_scales.items()}
            )
        if session._trace_event_hook is not None:
            if hasattr(session.backend, "_trace_event_hook"):
                session.backend._trace_event_hook = (
                    lambda ev, _s=session: _s._trace_event_hook(ev, _s)
                    if _s._trace_event_hook is not None
                    else None
                )
            this_file = os.path.abspath(__file__)
            ctx_file = os.path.abspath(contextlib.__file__)
            caller_frame = sys._getframe(0)
            while caller_frame is not None:
                c_fname = os.path.abspath(caller_frame.f_code.co_filename)
                if c_fname not in (this_file, ctx_file):
                    session._run_track_caller_code = caller_frame.f_code
                    break
                caller_frame = caller_frame.f_back
        pre_calls = getattr(previous, "_pre_track_calls", None)
        pre_tmaps = getattr(previous, "_tempo_maps", None)
        pre_bars_used = bool(getattr(previous, "_pre_track_bars_used", False))
        has_top_level_activity = (
            bool(getattr(previous.backend, "events", None))
            or bool(getattr(previous.backend, "sample_events", None))
            or bool(getattr(previous, "thread_runs", None))
            or getattr(previous.clock, "logical_beats", 0.0) > 0.0
        )
        pre_seed = getattr(previous, "_pre_track_seed", None)
        if pre_seed is not None and not has_top_level_activity:
            session.seed = pre_seed
            if hasattr(session.backend, "set_seed"):
                session.backend.set_seed(pre_seed)
            session.rng = random.Random()
            session.rng.setstate(previous.rng.getstate())
            previous._pre_track_seed = None
        if getattr(previous, "info", None) and not has_top_level_activity:
            for msg in previous.info:
                if msg not in session.info:
                    session.info.append(msg)
            previous.info.clear()
        if getattr(previous, "warnings", None) and not has_top_level_activity:
            for msg in previous.warnings:
                if msg not in session.warnings:
                    session.warnings.append(msg)
            previous.warnings.clear()
        if pre_tmaps and not has_top_level_activity:
            remaining_tmaps = []
            for tm in pre_tmaps:
                if getattr(tm, "_decorated", False):
                    remaining_tmaps.append(tm)
                else:
                    session._tempo_maps.append(tm)
            pre_tmaps[:] = remaining_tmaps
        if pre_calls:
            has_pre_ts = any(c.startswith("use_time_signature(") for c in pre_calls)
            if pre_bars_used and has_pre_ts and not has_top_level_activity:
                prev_bpb = float(getattr(previous, "beats_per_bar", 4.0))
                prev_ts = tuple(getattr(previous, "time_signature", (4, 4)))
                session.beats_per_bar = prev_bpb
                session.time_signature = (int(prev_ts[0]), int(prev_ts[1]))
                if hasattr(session.clock, "set_time_signature"):
                    session.clock.set_time_signature(
                        int(prev_ts[0]), int(prev_ts[1]), beats_per_bar=prev_bpb
                    )
            if not has_top_level_activity:
                for call_str in pre_calls:
                    if pre_bars_used and call_str.startswith("use_time_signature("):
                        continue
                    msg = f"{call_str} before run_track() is ignored; call it inside the block"
                    if msg not in session.warnings:
                        session.warnings.append(msg)
            pre_calls.clear()
        if hasattr(previous, "_pre_track_bars_used"):
            previous._pre_track_bars_used = False
    else:
        session.project_path = get_active_project_path()
    clear_thread_context()
    direct_script = (
        _direct_run_script_to_backup()
        if not session.dry_run
        and session.render_context is None
        and getattr(_SESSION_LOCAL, "written_wavs", None) is None
        else None
    )
    try:
        if output_wav is not None:
            validate_output_path(output_wav, project_path=session.project_path)
        if midi is not None:
            if midi is True:
                midi = os.path.join("render", "song.mid")
            elif isinstance(midi, str):
                validate_output_path(midi, project_path=session.project_path)
                if not os.path.isabs(midi) and not os.path.dirname(midi.replace("\\", "/")):
                    midi = os.path.join("render", midi)
        session.midi_path = midi

        yield session
        from monochord.dsl.time import _check_unentered_tempo_maps
        _check_unentered_tempo_maps(session)

        def _resolve_deferred_bars(val: float) -> float:
            if getattr(val, "_deferred", False) and hasattr(val, "_bar_count"):
                n_bars = float(val._bar_count)
                if hasattr(session.clock, "bars_to_beats"):
                    return float(session.clock.bars_to_beats(n_bars))
                return n_bars * float(getattr(session, "beats_per_bar", 4.0))
            return float(val)

        if beats is not None:
            resolved_beats = _resolve_deferred_bars(beats)
            if resolved_beats > session.clock.logical_beats:
                session.clock.advance_beats(resolved_beats - session.clock.logical_beats)
        if length is not None:
            resolved_length = _resolve_deferred_bars(length)
            session.target_length_beats = resolved_length
            if hasattr(session.clock, "resolve_beat_to_seconds"):
                target_sec = session.clock.resolve_beat_to_seconds(resolved_length)
            else:
                target_sec = session.clock.beat_to_seconds(resolved_length)
            session.target_length_seconds = float(target_sec)

        session.backend.sections = list(session.sections)
        session.backend.set_channels(session.channels)
        if hasattr(session.backend, "set_seed"):
            session.backend.set_seed(session.seed)
        session.backend.tail_mode = tail_mode
        if session.target_length_seconds is not None:
            session.backend.target_length_seconds = session.target_length_seconds
        elif tail_mode in ("cut", "fade"):
            session.backend.target_length_seconds = session.timeline_seconds
        else:
            session.backend.target_length_seconds = None

        observer = session.track_observer
        if session.dry_run:
            if midi is not None:
                dry_midi = midi
                if not os.path.isabs(dry_midi):
                    proj = session.project_path or get_active_project_path()
                    if proj:
                        dry_midi = os.path.join(proj, dry_midi)
                _export_midi(session, dry_midi)
            if observer is not None:
                observer(session, output_wav)
            return

        rc = session.render_context
        if rc is not None:
            rc.render_track(session, output_wav, midi)
            return

        if output_wav is not None and not os.path.isabs(output_wav):
            proj = session.project_path or get_active_project_path()
            if proj:
                output_wav = os.path.join(proj, output_wav)

        if midi is not None:
            if not os.path.isabs(midi):
                proj = session.project_path or get_active_project_path()
                if proj:
                    midi = os.path.join(proj, midi)
            _export_midi(session, midi)

        if output_wav is not None:
            num_notes = len(session.backend.events)
            num_samples = len(getattr(session.backend, "sample_events", []))
            total_events = num_notes + num_samples
            total_seconds = session.clock.logical_seconds
            if (
                hasattr(session.backend, "total_frames")
                and getattr(session.backend, "sample_rate", 0) > 0
            ):
                if session.target_length_seconds is not None or session.tail_mode in ("cut", "fade"):
                    total_seconds = session.backend.total_frames / session.backend.sample_rate
                else:
                    total_seconds = max(
                        total_seconds,
                        session.backend.total_frames / session.backend.sample_rate,
                    )
            if num_samples > 0 and num_notes > 0:
                count_str = f"{total_events} events ({num_notes} notes, {num_samples} samples)"
            elif num_samples > 0:
                count_str = f"{num_samples} samples"
            else:
                count_str = f"{num_notes} notes"
            total_voice_seconds = sum(
                (e.attack + e.decay + e.sustain + e.release)
                for e in session.backend.events
            ) + sum(
                (se.duration if se.duration is not None else 1.0)
                for se in getattr(session.backend, "sample_events", [])
            )
            est_time = round(total_voice_seconds * 0.01)
            est_str = (
                f" (estimated synthesis: ~{est_time:.0f}s)" if est_time >= 1.0 else ""
            )
            print(f"🎵 Rendering track: {count_str} over {total_seconds:.2f}s{est_str}...")

            on_prog = None
            if sys.stderr.isatty():
                last_pct = -1.0

                def _tty_prog(pct: float, rendered_sec: float, total_sec: float):
                    nonlocal last_pct
                    if round(pct) != round(last_pct):
                        last_pct = pct
                        bar_len = 30
                        filled = int(round(bar_len * (pct / 100.0)))
                        bar = "█" * filled + "░" * (bar_len - filled)
                        sys.stderr.write(
                            f"\r[{bar}] {pct:5.1f}% ({rendered_sec:.1f}s / {total_sec:.1f}s)"
                        )
                        sys.stderr.flush()
                        if pct >= 100.0:
                            sys.stderr.write("\n")
                            sys.stderr.flush()

                on_prog = _tty_prog

            os.makedirs(os.path.dirname(os.path.abspath(output_wav)), exist_ok=True)
            try:
                session.backend.render_wav(output_wav, on_progress=on_prog)
            except TypeError:
                session.backend.render_wav(output_wav)
            if on_prog is not None and last_pct < 100.0 and last_pct >= 0:
                sys.stderr.write("\n")
                sys.stderr.flush()

            written_wavs = getattr(_SESSION_LOCAL, "written_wavs", None)
            if os.path.isfile(output_wav):
                if written_wavs is not None:
                    written_wavs.append(os.path.abspath(output_wav))
                elif direct_script is not None:
                    from monochord.render import backup_script

                    backup_warn = backup_script(direct_script)
                    if backup_warn:
                        print(f"  warning: {backup_warn}", file=sys.stderr)

            print(f"✅ Saved to: {output_wav}")

            override = get_play_override()
            if override is None:
                env_play = os.getenv("MONOCHORD_PLAY_OVERRIDE")
                if env_play is not None:
                    override = env_play.lower() in ("1", "true", "yes")

            effective_play_after = play_after if override is None else override

            if effective_play_after:
                if NativeSynthBackend.play_file(output_wav):
                    print("🔊 Playback complete.")
                else:
                    print(
                        f"💡 To listen, run: pw-play {output_wav}  (or aplay {output_wav})"
                    )
            else:
                print(
                    f"🔇 Playback skipped (play_after=False). Run with play_after=True or run: pw-play {output_wav}"
                )
    finally:
        set_session(previous)
        clear_thread_context()
