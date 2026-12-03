"""User-facing Domain Specific Language (DSL) mirroring Sonic Pi.

Provides intuitive commands:
- play(note, amp=0.8, pan=0.0, attack=0, release=1, ...)
- sleep(beats)
- use_bpm(bpm)
- use_synth(name)
- chord(root, type)
- scale(root, type)
- run_track(output_wav="render/song.wav", play_after=False, midi=None)
- ring(...), spread(hits, steps)
- choose, rrand, rrand_i, rand, rand_i, dice, one_in, use_random_seed
- in_thread, with_bpm
"""

from typing import Any

from monochord.dsl.context import (
    TimelineContext,
    _THREAD_LOCAL,
    clear_thread_context,
    current_context,
    derive_child_seed,
    derive_humanize_seed,
    get_timeline_context,
    init_thread_context,
    pop_timeline_context,
    push_timeline_context,
    set_session_provider,
    set_timeline_context,
)
from monochord.dsl.fx import (
    _next_fx_id,
    bus,
    fx,
    set_fx,
)
from monochord.dsl.notes import (
    ToneRow,
    chord,
    crescendo,
    decrescendo,
    dynamics,
    get_chord,
    get_current_dynamics,
    get_current_synth,
    get_scale,
    hz_to_midi,
    invert,
    midi_to_hz,
    midi_to_note,
    note_to_hz,
    note_to_midi,
    play,
    play_hz,
    play_midi,
    steps,
    play_tuplet,
    retrograde,
    scale,
    transpose,
    use_backend,
    use_dynamics,
    use_synth,
)
from monochord.dsl.params import (
    ResolvedEventParams,
    _resolve_event_params,
)
from monochord.dsl.rings import (
    Ring,
    ring,
    spread,
)
from monochord.dsl.sample import (
    add_sample_dir,
    clear_sample_cache,
    load_sample,
    resolve_sample_path,
    sample,
    sample_duration,
    sample_instrument,
    set_sample_dir,
    use_sample_dir,
)
from monochord.dsl.threads import (
    Session,
    _DEFAULT_SEED,
    _clear_thread_context,
    _export_midi,
    _init_thread_context,
    _is_in_thread,
    _rng,
    _scoped,
    choose,
    dice,
    get_play_override,
    get_render_context,
    get_session,
    in_thread,
    one_in,
    rand,
    rand_i,
    rrand,
    rrand_i,
    run_track,
    set_default_seed,
    set_dry_run,
    set_play_override,
    set_render_context,
    set_session,
    shuffle,
    use_random_seed,
)
from monochord.dsl.time import (
    _calc_envelope_seconds,
    bars,
    beat,
    get_clock,
    get_current_clock,
    get_current_groove,
    get_current_tempo_map,
    groove,
    section,
    sleep,
    straight,
    tempo_map,
    tuplet,
    use_bpm,
    use_groove,
    use_tempo_map,
    use_time_signature,
    with_bpm,
)
from monochord.dsl.voice import (
    ARTICULATION_MAP,
    Voice,
    _parse_articulation,
)

__all__ = [
    # Session, lifecycle & threads
    "Session",
    "get_session",
    "set_session",
    "set_session_provider",
    "set_dry_run",
    "set_play_override",
    "get_play_override",
    "set_render_context",
    "get_render_context",
    "set_default_seed",
    "in_thread",
    "run_track",
    "section",
    "_init_thread_context",
    "_clear_thread_context",
    "_is_in_thread",
    "_scoped",
    "_export_midi",
    "_rng",
    # Context
    "TimelineContext",
    "get_timeline_context",
    "push_timeline_context",
    "pop_timeline_context",
    "set_timeline_context",
    "current_context",
    "derive_child_seed",
    "_THREAD_LOCAL",
    # Time, tempo & structure
    "get_clock",
    "get_current_clock",
    "get_current_tempo_map",
    "get_current_groove",
    "use_bpm",
    "with_bpm",
    "sleep",
    "bars",
    "beat",
    "use_time_signature",
    "tuplet",
    # Groove & swing
    "groove",
    "use_groove",
    "straight",
    # Tempo maps
    "tempo_map",
    "use_tempo_map",
    # Dynamics
    "dynamics",
    "use_dynamics",
    "get_current_dynamics",
    "crescendo",
    "decrescendo",
    # Notes, synths & playback
    "play",
    "play_hz",
    "steps",
    "play_tuplet",
    "play_midi",
    "use_backend",
    "use_synth",
    "get_current_synth",
    "_calc_envelope_seconds",
    # Voice
    "Voice",
    "ARTICULATION_MAP",
    "_parse_articulation",
    # Samples
    "sample",
    "sample_instrument",
    "sample_duration",
    "use_sample_dir",
    "load_sample",
    "add_sample_dir",
    "set_sample_dir",
    "clear_sample_cache",
    "resolve_sample_path",
    # Effects & modulation
    "fx",
    "set_fx",
    "bus",
    "_next_fx_id",
    # Rings, math & chance
    "Ring",
    "ring",
    "spread",
    "rand",
    "rand_i",
    "rrand",
    "rrand_i",
    "dice",
    "one_in",
    "choose",
    "shuffle",
    "use_random_seed",
    # Music theory
    "chord",
    "get_chord",
    "scale",
    "get_scale",
    "ToneRow",
    "transpose",
    "invert",
    "retrograde",
    "note_to_midi",
    "midi_to_note",
    "hz_to_midi",
    "midi_to_hz",
    "note_to_hz",
    # Resolved parameters
    "ResolvedEventParams",
    "_resolve_event_params",
]


def __getattr__(name: str) -> Any:
    if name == "_DRY_RUN":
        return getattr(get_session(), "dry_run", False)
    if name == "_RENDER_CONTEXT":
        return get_render_context()
    if name == "_DEFAULT_SEED":
        from monochord.dsl.threads import _DEFAULT_SEED
        return _DEFAULT_SEED
    if name == "_FX_ID_COUNTER":
        return get_session()._fx_id_counter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
