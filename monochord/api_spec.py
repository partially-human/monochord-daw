"""`monochord api`: describes the DSL surface, generated from the code so it cannot drift.

Used as the reference an AI agent reads before writing a composition.
"""

import importlib
import inspect
import re
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, get_args, get_origin

import monochord
from monochord.backend.native.fx import FX_CLASSES, FX_NAMES, SLICER_WAVES, _FX_ALIASES
from monochord.backend.native.oscillators import (
    BODY_PROFILES,
    OSC_PARAMS,
    SYNTH_ALIASES,
    VOWEL_FORMANTS,
)
from monochord.core import notes
from monochord.core.groove import GROOVE_PRESETS
from monochord.core.notes import _strip_colon
from monochord.core.samples import SAMPLE_ALIASES, _bundled_samples_dirs
from monochord.core.tempo import TEMPO_CURVES

_BODY_PROFILE_CHOICES: List[str] = sorted(BODY_PROFILES.keys())
_VOWEL_CHOICES: List[str] = sorted(VOWEL_FORMANTS.keys())
_SLICER_WAVE_CHOICES: List[str] = list(SLICER_WAVES)

_TEMPO_CURVE_NOTE = (
    "interpolation curve: "
    + ", ".join(f"{c!r}" for c in TEMPO_CURVES)
    + " ('smooth' and 'ease_in_out' are aliases for 'cosine')"
)

# Canonical DSL groups in the order an agent should meet them (deprecated aliases removed).
_DSL_GROUPS: Dict[str, List[str]] = {
    "time": [
        "use_bpm", "sleep", "with_bpm", "tempo_map", "use_tempo_map",
        "sample_duration", "use_time_signature", "bars", "beat", "get_clock", "section",
    ],
    "dynamics": [
        "dynamics", "use_dynamics", "crescendo", "decrescendo",
    ],
    "groove": [
        "groove", "use_groove", "straight",
    ],
    "notes": [
        "play", "play_hz",
        "use_synth", "chord", "scale",
        "transpose", "invert", "retrograde",
        "note_to_midi", "midi_to_hz", "note_to_hz", "midi_to_note", "hz_to_midi",
    ],
    "samples": [
        "sample", "sample_instrument", "use_sample_dir",
    ],
    "effects": [
        "fx", "bus",
    ],
    "structure": [
        "run_track", "Voice", "in_thread",
    ],
    "patterns": [
        "ring", "spread", "choose", "shuffle", "steps",
    ],
    "random": [
        "rand", "rand_i", "rrand", "rrand_i", "dice", "one_in", "use_random_seed",
    ],
    "project": [
        "play_midi",
    ],
}

_TOPIC_SUBMODULES: Dict[str, Tuple[str, List[str]]] = {
    "theory": ("monochord.theory", [
        "ToneRow", "register_scale", "degree_shift", "scale_degree",
        "tuplet", "play_tuplet",
    ]),
    "midi": ("monochord.core.midi", [
        "read_midi", "write_midi", "MidiNote", "MidiTrack", "MidiFile",
    ]),
}

_CANONICAL_SUBMODULES: List[Tuple[str, str, List[str]]] = [
    ("theory", "monochord.theory", _TOPIC_SUBMODULES["theory"][1]),
    ("midi", "monochord.core.midi", _TOPIC_SUBMODULES["midi"][1]),
]

_FUNCTION_ALIASES: Dict[str, List[str]] = {}

_METHOD_ALIASES: Dict[str, str] = {
    "play_line": "Voice.play_line",
    "phrase": "Voice.phrase",
}

_DEFAULT_EXAMPLES: Dict[str, str] = {
    "use_bpm": "use_bpm(120)",
    "sleep": "sleep(1.0)",
    "with_bpm": "with with_bpm(90):\n    play('C4')",
    "use_tempo_map": "use_tempo_map([(0, 120), (16, 90)])",
    "sample_duration": "dur = sample_duration('loop_amen')",
    "use_dynamics": "use_dynamics([(0, 0.3), (8, 0.9)])",
    "use_groove": "use_groove('swing', grid=0.5)",
    "straight": "with straight():\n    play('C4')",
    "play": "play('C4', synth='saw', amp=0.5, release=1.0)",
    "use_synth": "use_synth('saw')",
    "sample": "sample('kick', amp=0.8)",
    "sample_instrument": "sample_instrument('piano/', 'C4', velocity='mf', loop=False, release=1.5)",
    "use_sample_dir": "use_sample_dir('samples')",
    "fx": "with fx('reverb', room=0.7, mix=0.3):\n    play('C4')",
    "run_track": "with run_track('render/song.wav', bpm=120):\n    play('C4')",
    "in_thread": "@in_thread\ndef part():\n    play('C4')",
    "ring": "notes = ring(['C4', 'E4', 'G4'])\nplay(notes[0])",
    "Ring.reverse": "ring(1, 2, 3).reverse()",
    "Ring.take": "ring(1, 2, 3, 4).take(2)",
    "Ring.drop": "ring(1, 2, 3, 4).drop(2)",
    "Ring.rotate": "ring(1, 2, 3).rotate(1)",
    "Ring.reflect": "ring(1, 2, 3).reflect()",
    "Ring.mirror": "ring(1, 2, 3).mirror()",
    "Ring.stretch": "ring(1, 2).stretch(2)",
    "Ring.repeat": "ring(1, 2).repeat(2)",
    "Ring.tick": "notes = ring('C4', 'E4', 'G4')\nplay(notes.tick())",
    "Ring.look": "notes = ring('C4', 'E4', 'G4')\nplay(notes.look())",
    "choose": "play(choose(['C4', 'E4', 'G4']))",
    "shuffle": "notes = shuffle(['C4', 'D4', 'E4', 'G4'])",
    "rand": "pan_val = rand(-0.5, 0.5)",
    "rand_i": "n = rand_i(60, 72)",
    "rrand": "cutoff_hz = rrand(400.0, 2000.0)",
    "rrand_i": "midi_note = rrand_i(48, 72)",
    "dice": "roll = dice(6)",
    "one_in": "if one_in(4):\n    sample('snare')",
    "use_random_seed": "use_random_seed(42)",
    "play_midi": "play_midi('clip', synth='saw', amp=0.4)",
    "read_midi": "mid = read_midi('midi/clip.mid')",
    "write_midi": "write_midi([(0.0, 1.0, 'C4', 90)], 'render/out.mid', bpm=120)",
    "MidiNote": "note = MidiNote(note=60, start_beat=0.0, duration_beats=1.0, velocity=80)",
    "MidiTrack": "track = MidiTrack(index=1, name='lead', notes=[])",
    "MidiFile": "mid = read_midi('midi/clip.mid')",
}

_PARAM_METADATA: Dict[str, Tuple[str, Any]] = {
    # Time / Duration
    "attack": ("beats", [0.0, None]),
    "decay": ("beats", [0.0, None]),
    "sustain": ("beats", [0.0, None]),
    "release": ("beats", [0.0, None]),
    "slide_dur": ("beats", [0.0, None]),
    "cutoff_decay": ("beats", [0.0, None]),
    "mod_decay": ("beats", [0.0, None]),
    "vibrato_delay": ("beats", [0.0, None]),
    "vibrato_onset": ("beats", [0.0, None]),
    "vowel_dur": ("beats", [0.0, None]),
    "dur": ("beats", [0.0, None]),
    "duration": ("beats", [0.0, None]),
    "duration_beats": ("beats", [0.0, None]),
    "start_beat": ("beats", [0.0, None]),
    "beats_per_bar": ("beats", [0.0, None]),
    "beats": ("beats", [0.0, None]),
    "length": ("beats", [0.0, None]),
    "step": ("beats", [0.0, None]),
    "reps": ("reps", [1, None]),
    "phase": ("beats", [0.0, None]),
    "max_phase": ("beats", [0.0, None]),
    "bars": ("bars", [1, None]),
    "beat_stretch": ("beats", "(0.0, None)"),
    "decay_time": ("seconds", [0.0, None]),
    "delay": ("seconds", [0.0, None]),
    "loop_start": ("seconds", [0.0, None]),
    "loop_end": ("seconds", "(0.0, None)"),
    "loop_crossfade": ("seconds", [0.0, None]),
    "seconds": ("seconds", [0.0, None]),
    "duration_seconds": ("seconds", [0.0, None]),
    "timeout": ("seconds", [0.0, None]),
    "start_time": ("seconds", [0.0, None]),
    "end_time": ("seconds", [0.0, None]),
    # Pitch / Frequency
    "freq": ("hz", [0.0, 20000.0]),
    "freq_hz": ("hz", [0.0, 20000.0]),
    "target_hz": ("hz", [0.0, 20000.0]),
    "vibrato_rate": ("hz", [0.0, 50.0]),
    "low_freq": ("hz", [0.0, 20000.0]),
    "mid_freq": ("hz", [0.0, 20000.0]),
    "high_freq": ("hz", [0.0, 20000.0]),
    "mid_q": ("q", [0.05, 20.0]),
    "start_hz": ("hz", [0.0, 20000.0]),
    "end_hz": ("hz", [0.0, 20000.0]),
    "cutoff": ("midi_or_hz", [0.0, 20000.0]),
    "cutoff_end": ("midi_or_hz", [0.0, 20000.0]),
    "cutoff_peak": ("midi_or_hz", [0.0, 20000.0]),
    "noise_cutoff": ("midi_or_hz", [0.0, 20000.0]),
    "note": ("midi", [0, 127]),
    "notes": ("midi", [0, 127]),
    "target_note": ("midi", [0, 127]),
    "axis": ("midi", [0, 127]),
    "degree": ("degree", [1, None]),
    "pitch": ("semitones", [-48.0, 48.0]),
    "semitones": ("semitones", [-48.0, 48.0]),
    "slide": ("semitones", [-48.0, 48.0]),
    "transpose": ("semitones", [-48.0, 48.0]),
    "detune_cents": ("cents", [-1200.0, 1200.0]),
    "pitch_bend_cents": ("cents", [-200.0, 200.0]),
    "pitch_bend_env": ("list", None),
    "midi_bend_range": ("semitones", [1, 96]),
    "vibrato_depth": ("semitones", [0.0, 12.0]),
    "humanize_cents": ("cents", [0.0, 100.0]),
    "detune": ("cents", [-100.0, 100.0]),
    # Dynamics / Amplitude
    "amp": ("linear", [0.0, 2.0]),
    "release_amp": ("linear", [0.0, None]),
    "gain": ("linear", [0.0, 2.0]),
    "level": ("linear", [0.0, 2.0]),
    "send": ("linear", [0.0, 1.0]),
    "sustain_level": ("linear", [0.0, 1.0]),
    "legato": ("linear", "(0.0, 1.0]"),
    "res": ("linear", "[0.0, 1.0)"),
    "resonance": ("linear", "[0.0, 1.0)"),
    "pluck_decay": ("seconds", [0.01, 30.0]),
    "damp": ("linear", [0.0, 1.0]),
    "room": ("linear", [0.0, 1.0]),
    "mix": ("linear", [0.0, 1.0]),
    "wet": ("linear", [0.0, 1.0]),
    "dry": ("linear", [0.0, 1.0]),
    "distort": ("linear", [0.0, 1.0]),
    "feedback": ("linear", [0.0, 1.0]),
    "depth": ("linear", [0.0, 1.0]),
    "brightness": ("linear", [0.0, 1.0]),
    "noise": ("linear", [0.0, 1.0]),
    "pulse_width": ("linear", [0.01, 0.99]),
    "mod_index": ("linear", [0.0, 20.0]),
    "mod_index_peak": ("linear", [0.0, 20.0]),
    "mod_ratio": ("ratio", [0.1, 10.0]),
    "rate": ("ratio", [[-10.0, -0.1], [0.1, 10.0]]),
    "ratio": ("ratio", [0.0, 1.0]),
    "start": ("fraction", [0.0, 1.0]),
    "finish": ("fraction", [0.0, 1.0]),
    "pan": ("pan", [-1.0, 1.0]),
    "bpm": ("bpm", [20.0, 400.0]),
    "bits": ("bits", [1, 16]),
    "sample_rate": ("hz", [100.0, 44100.0]),
    "slope": ("db_per_oct", [12, 24]),
    "partial_decay": ("1/s", [0.0, 50.0]),
    # Decibels
    "duck_db": ("db", [-60.0, 0.0]),
    "low_shelf": ("db", [-24.0, 24.0]),
    "mid_gain": ("db", [-24.0, 24.0]),
    "high_shelf": ("db", [-24.0, 24.0]),
}

_FUNC_PARAM_METADATA: Dict[Tuple[str, str], Tuple[str, Any]] = {
    ("degree_shift", "steps"): ("degrees", None),
    ("Ring.tick", "step"): ("count", None),
    ("ring.tick", "step"): ("count", None),
    ("MidiNote", "duration"): ("seconds", [0.0, None]),
    ("play_midi", "timing"): ("name", ["file", "beats"]),
    ("sample_instrument", "velocity"): ("linear_or_midi", [0.0, 1.0]),
    ("sample_instrument", "pedal"): ("beats", None),
    ("compressor", "attack"): ("seconds", [0.0, None]),
    ("compressor", "release"): ("seconds", [0.001, None]),
    ("compressor", "ratio"): ("ratio", [1.0, 20.0]),
    ("compressor", "threshold_db"): ("db", [-60.0, 0.0]),
    ("compressor", "makeup_db"): ("db", [-24.0, 24.0]),
    ("compressor", "limit"): ("boolean", None),
    ("compressor", "true_peak"): ("boolean", None),
    ("flanger", "depth"): ("seconds", [0.0001, 0.05]),
    ("lpf", "slope"): ("db_per_oct", [12, 24]),
    ("hpf", "slope"): ("db_per_oct", [12, 24]),
    ("bpf", "slope"): ("db_per_oct", [12]),
    ("slicer", "wave"): ("name", None),
    ("run_track", "channels"): ("count", [1, 2]),
    ("section", "beats"): ("beats", "(0.0, None)"),
    ("section", "bars"): ("bars", "(0.0, None)"),
}

_FUNC_PARAM_CHOICES: Dict[Tuple[str, str], List[Any]] = {
    ("body", "profile"): _BODY_PROFILE_CHOICES,
    ("vowel", "vowel"): _VOWEL_CHOICES,
    ("formant", "vowel"): _VOWEL_CHOICES,
    ("lpf", "slope"): [12, 24],
    ("hpf", "slope"): [12, 24],
    ("bpf", "slope"): [12],
    ("slicer", "wave"): _SLICER_WAVE_CHOICES,
    ("play_midi", "timing"): ["file", "beats"],
    ("run_track", "channels"): [1, 2],
}

_FILTER_RES_NOTE_LPF_HPF = (
    "at slope=12, k = 1 - res so res=0 is Q = 1.0 (+1.25 dB peak near cutoff, never flat); "
    "ignored at slope=24 (fixed Butterworth Q = 0.54 and 1.31)"
)
_FILTER_SLOPE_NOTE_LPF_HPF = (
    "12 (default 12 dB/oct SVF where res=0 is Q = 1.0 with a +1.25 dB peak near cutoff) or "
    "24 (cascaded Butterworth biquad stages with Q = 0.54 and 1.31 per stage: flat passband, "
    "-3 dB at cutoff, -24 dB/oct rolloff, regardless of res)"
)

_SAMPLE_BOUND_NOTE = (
    "fraction of the file in [0.0, 1.0] (default) or time string in seconds/ms of the source sample "
    "(e.g. '0.5s', '1.711s', '500ms'); validated in frames against loop_start/loop_end"
)

_MIDI_BEND_RANGE_NOTE = (
    "MIDI pitch-bend sensitivity in semitones (1..96, default 2); emitted as standard RPN 0,0 "
    "(CC101=0, CC100=0, CC6=semitones, CC38=0, RPN null 127/127) per microtonal/glide channel "
    "so wide glides up to ±midi_bend_range (2*midi_bend_range total span) export without flattening"
)

_FUNC_PARAM_NOTES: Dict[Tuple[str, str], str] = {
    ("sample", "start"): _SAMPLE_BOUND_NOTE,
    ("sample", "finish"): _SAMPLE_BOUND_NOTE,
    (
        "sample",
        "beat_stretch",
    ): "duration in beats at the current BPM; sets the base playback rate before rate/pitch varispeed scaling",
    ("sample_duration", "start"): _SAMPLE_BOUND_NOTE,
    ("sample_duration", "finish"): _SAMPLE_BOUND_NOTE,
    ("sample_instrument", "start"): _SAMPLE_BOUND_NOTE,
    ("sample_instrument", "finish"): _SAMPLE_BOUND_NOTE,
    (
        "sample",
        "loop_start",
    ): "explicit sustain loop start in seconds of the source sample (distinct from numeric 0..1 start/finish fractions; matches unit strings like start='1.711s' in frames); requires loop=True and overrides auto-detected/smpl loop points (omitting loop_start defaults to active slice start)",
    (
        "sample",
        "loop_end",
    ): "explicit sustain loop end in seconds of the source sample (> 0.0, distinct from numeric 0..1 start/finish fractions; matches unit strings like finish='1.711s' in frames); requires loop=True and overrides auto-detected/smpl loop points (omitting loop_end defaults to active slice end)",
    (
        "sample",
        "loop_crossfade",
    ): "equal-power crossfade duration in seconds across sustain loop boundaries (default 0.065 when loop=True; typical 0.0..0.5; any finite value >= 0.0 accepted, clamped to half the loop length at render time)",
    (
        "sample_instrument",
        "velocity",
    ): "velocity=None derives the layer from amp, so polyphonic parts at amp < 0.35 never reach mf/f; pass velocity= explicitly (numeric 0.0..1.0 or MIDI 1..127 equal-power crossfades the two nearest layers; string labels 'pp'..'ff' select the nearest layer)",
    (
        "sample_instrument",
        "loop",
    ): "loop=None means loop=True, which loops the decaying tail of an unlooped one-shot; use loop=False for piano, plucks, and percussion",
    (
        "sample_instrument",
        "loop_start",
    ): "explicit sustain loop start in seconds of the source sample (distinct from numeric 0..1 start/finish fractions; matches unit strings like start='1.711s' in frames); overrides auto-detected/smpl loop points when loop=None or loop=True (conflicts with loop=False) while keeping pitch curves and amp breakpoint envelopes continuous across wraps",
    (
        "sample_instrument",
        "loop_end",
    ): "explicit sustain loop end in seconds of the source sample (> 0.0, distinct from numeric 0..1 start/finish fractions; matches unit strings like finish='1.711s' in frames); overrides auto-detected/smpl loop points when loop=None or loop=True (conflicts with loop=False) while keeping pitch curves and amp breakpoint envelopes continuous across wraps",
    (
        "sample_instrument",
        "loop_crossfade",
    ): "equal-power crossfade duration in seconds across sustain loop boundaries (default 0.065 when loop=True; typical 0.0..0.5; any finite value >= 0.0 accepted, clamped to half the loop length at render time)",
    (
        "sample_instrument",
        "normalize",
    ): "normalize=True normalizes each folder on its own so its loudest layer hits the full target (an una-corda folder holding only pp/p ends up louder than the main folder's f); use normalize=False to keep a library's recorded levels across folders",
    (
        "sample_instrument",
        "release_amp",
    ): "amplitude multiplier for note-off release samples (rel<N> or <note>_rel) before measured level-at-release scaling (tracks the active loop body when looping, or the decayed sample level when loop=False; default 0.08 = -22 dB; typical 0.0..0.3; any finite value >= 0.0 accepted; 0.0 or None disables)",
    (
        "sample_instrument",
        "pedal",
    ): "damper pedal intervals [(down_beat, up_beat), ...] in timeline beats (with down_beat <= up_beat); holds any note whose key-up falls inside a span until up_beat (use None or [] for no pedal)",
    (
        "bus",
        "amp",
    ): "when given a breakpoint list [(beat, amp), ...], beat is relative to the with bus(...): block's entry beat (0 = block entry; a bus entered at beat 8 with (8.01, 1.0) opens at timeline beat 16.01, and [(4, 0)] cuts the bus 4 beats after block entry)",
    (
        "fx",
        "params",
    ): "continuous FX parameters accept breakpoint envelopes [(beat, val), ...] with beat relative to the with fx(...): or bus(fx=...) block's entry beat (0 = block entry; duplicate beats step cleanly; cutoff interpolates logarithmically in Hz)",
    (
        "tempo_map",
        "points_or_map",
    ): "(beat, bpm) control points: when starting at beat 0 ([(0, bpm0), ...]), beat is relative to the with tempo_map(...): block's entry beat (0 = block entry); when the first point has beat > 0, points are evaluated at absolute timeline beats (holding bpm0 before the first point)",
    ("tempo_map", "curve"): _TEMPO_CURVE_NOTE,
    (
        "use_tempo_map",
        "points_or_map",
    ): "(beat, bpm) control points: when starting at beat 0 ([(0, bpm0), ...]), beat is relative to the use_tempo_map(...) call beat (0 = call beat); when the first point has beat > 0, points are evaluated at absolute timeline beats (holding bpm0 before the first point)",
    ("use_tempo_map", "curve"): _TEMPO_CURVE_NOTE,
    ("TempoMap", "curve"): _TEMPO_CURVE_NOTE,
    ("dynamics", "curve"): _TEMPO_CURVE_NOTE,
    ("use_dynamics", "curve"): _TEMPO_CURVE_NOTE,
    ("DynamicEnvelope", "curve"): _TEMPO_CURVE_NOTE,
    ("crescendo", "curve"): _TEMPO_CURVE_NOTE,
    ("decrescendo", "curve"): _TEMPO_CURVE_NOTE,
    (
        "play_midi",
        "timing",
    ): "'file' (default) schedules by the MIDI file's seconds so its tempo map, fermatas, and ritardandos survive; 'beats' re-times notes by the script's use_bpm / tempo_map",
    (
        "compressor",
        "true_peak",
    ): "when True, uses 4x oversampled BS.1770-4 polyphase FIR true-peak detection so inter-sample peaks are caught",
    ("lpf", "res"): _FILTER_RES_NOTE_LPF_HPF,
    ("hpf", "res"): _FILTER_RES_NOTE_LPF_HPF,
    ("bpf", "res"): "k = 1 - res so res=0 is Q = 1.0",
    ("lpf", "slope"): _FILTER_SLOPE_NOTE_LPF_HPF,
    ("hpf", "slope"): _FILTER_SLOPE_NOTE_LPF_HPF,
    ("bpf", "slope"): "only slope=12 is supported for bpf (slope=24 is for lpf and hpf)",
    ("body", "profile"): "acoustic body profile: " + ", ".join(repr(p) for p in _BODY_PROFILE_CHOICES),
    ("vowel", "vowel"): "vowel formant profile: " + ", ".join(repr(v) for v in _VOWEL_CHOICES),
    (
        "slicer",
        "wave",
    ): "modulation waveform: 'square' (0, alias 'gate'; pulse gate using pulse_width), 'sine' (1), 'tri' (2, alias 'triangle'), or 'saw' (3)",
    (
        "slicer",
        "pulse_width",
    ): "duty cycle for wave='square' (ignored by 'sine', 'tri', and 'saw')",
    (
        "run_track",
        "channels",
    ): "1 (mono WAV for master and stems, summed as (L+R)/2 after the soft limiter; BS.1770 mono LUFS counts 1 channel once, so it reads 3.0 LU lower than dual-mono stereo) or 2 (default stereo)",
    ("run_track", "midi_bend_range"): _MIDI_BEND_RANGE_NOTE,
    ("write_midi", "midi_bend_range"): _MIDI_BEND_RANGE_NOTE,
    (
        "section",
        "beats",
    ): "strictly positive section length in beats (> 0.0); specify exactly one of bars= or beats=",
    (
        "section",
        "bars",
    ): "strictly positive section length in bars (> 0.0, fractional bars allowed); specify exactly one of bars= or beats=",
}


class UniformList(list):
    """A list that serializes as a JSON array while preserving dict-like lookup for backwards compatibility."""

    def __init__(self, items=None, legacy_dict=None):
        super().__init__(items or [])
        self._legacy = legacy_dict or {}

    def __getitem__(self, key):
        if isinstance(key, str):
            return self._legacy[key]
        return super().__getitem__(key)

    def __contains__(self, key):
        if isinstance(key, str) and key in self._legacy:
            return True
        return super().__contains__(key)

    def get(self, key, default=None):
        if isinstance(key, str):
            return self._legacy.get(key, default)
        return default

    def items(self):
        return self._legacy.items()

    def keys(self):
        return self._legacy.keys()

    def values(self):
        return self._legacy.values()


def _get_param_unit_and_range(clean_name: str, func_name: str = "") -> Tuple[str, Any]:
    if (func_name, clean_name) in _FUNC_PARAM_METADATA:
        return _FUNC_PARAM_METADATA[(func_name, clean_name)]
    if clean_name in _PARAM_METADATA:
        return _PARAM_METADATA[clean_name]
    if clean_name.endswith("_db") or clean_name in ("low_shelf", "high_shelf", "mid_gain", "duck_db"):
        return "db", [-60.0, 24.0]
    if clean_name in ("seed", "steps", "num_octaves", "repeats", "subdivision", "octaves", "denominator", "numerator", "count", "num_slices", "cc64_events", "pedal_extended_notes", "n"):
        return "count", [0, None]
    if clean_name in ("synth", "name", "scale_name", "chord_name", "sample_name", "target", "mode", "preset", "vowel", "target_vowel", "profile", "body", "ir", "path", "tag", "stems_dir", "tail", "curve", "timing", "folder", "release_folder", "key"):
        return "name", None
    if clean_name in ("play_after", "clean", "lufs", "loop", "normalize", "relative", "strict", "sync", "analyze_audio", "progress", "limit", "true_peak", "pedal", "pedal_applied", "advance"):
        return "boolean", None
    if clean_name in ("pattern", "melody", "chords", "events", "scale_degrees", "partials", "ratios"):
        return "list", None
    return "linear", None


def _param_info(p: inspect.Parameter, func_name: str = "") -> Dict[str, Any]:
    info: Dict[str, Any] = {"name": p.name}
    if p.kind is inspect.Parameter.VAR_KEYWORD:
        info["name"] = "**" + p.name
    elif p.kind is inspect.Parameter.VAR_POSITIONAL:
        info["name"] = "*" + p.name
    if p.default is not inspect.Parameter.empty:
        d = p.default
        info["default"] = d if isinstance(d, (int, float, str, bool, type(None))) else repr(d)
    if p.annotation is not inspect.Parameter.empty:
        ann = p.annotation
        if isinstance(ann, str):
            info["type"] = ann
        else:
            origin = get_origin(ann)
            args = get_args(ann)
            union_origins = (Union, getattr(types, "UnionType", Union))
            if origin in union_origins and args and all(isinstance(a, type) for a in args):
                names = ["None" if a is type(None) else a.__name__ for a in args]
                info["type"] = " | ".join(names)
            else:
                info["type"] = getattr(ann, "__name__", str(ann)).replace("typing.", "")

    clean = p.name.lstrip("*")
    unit, r = _get_param_unit_and_range(clean, func_name)
    info["unit"] = unit
    info["range"] = r
    if (func_name, clean) in _FUNC_PARAM_CHOICES:
        info["choices"] = list(_FUNC_PARAM_CHOICES[(func_name, clean)])
    if (func_name, clean) in _FUNC_PARAM_NOTES:
        info["note"] = _FUNC_PARAM_NOTES[(func_name, clean)]
    return info


_INTERNAL_DOC_CLASSES: Dict[str, str] = {
    "TempoMap": "monochord.core.tempo",
    "DynamicEnvelope": "monochord.core.dynamics",
    "Groove": "monochord.core.groove",
    "Ring": "monochord.dsl.rings",
}


def _resolve_function_obj_and_module(name: str) -> Tuple[Optional[Any], str]:
    if "." in name:
        cls_name, attr_name = name.split(".", 1)
        if cls_name.lower() == "ring":
            cls_name = "Ring"
        cls_obj, mod_name = _resolve_function_obj_and_module(cls_name)
        if cls_obj is not None and inspect.isclass(cls_obj) and hasattr(cls_obj, attr_name):
            return getattr(cls_obj, attr_name), mod_name
        return None, "monochord"
    if name in monochord.__all__ and name in monochord.__dict__:
        return monochord.__dict__[name], "monochord"
    for mod_name, sym_names in _TOPIC_SUBMODULES.values():
        if name in sym_names:
            try:
                mod = importlib.import_module(mod_name)
                if hasattr(mod, name):
                    return getattr(mod, name), mod_name
            except ImportError:
                pass
    if name in _INTERNAL_DOC_CLASSES:
        mod_name = _INTERNAL_DOC_CLASSES[name]
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, name):
                return getattr(mod, name), mod_name
        except ImportError:
            pass
    return None, "monochord"


def _clean_signature(name: str, target: Any, max_chars: Optional[int] = None) -> str:
    try:
        sig = inspect.signature(target)
        parts = []
        for p in sig.parameters.values():
            if p.name in ("self", "engine_sample_rate", "mode"):
                continue
            if p.name == "sample_rate" and name in FX_CLASSES and name != "bitcrusher":
                continue
            s = p.name
            if p.kind is inspect.Parameter.VAR_POSITIONAL:
                s = "*" + s
            elif p.kind is inspect.Parameter.VAR_KEYWORD:
                s = "**" + s
            elif p.default is not inspect.Parameter.empty:
                s += f"={p.default!r}"
            parts.append(s)
        full = f"{name}(" + ", ".join(parts) + ")"
        if max_chars is None or len(full) <= max_chars:
            return full
        short_parts = []
        cur_len = len(name) + 2
        for s in parts:
            if cur_len + len(s) + 6 > max_chars:
                short_parts.append("...")
                break
            short_parts.append(s)
            cur_len += len(s) + 2
        return f"{name}(" + ", ".join(short_parts) + ")"
    except Exception:
        return f"{name}()"


def _first_sentence(doc: str) -> str:
    if not doc:
        return ""
    p1 = doc.split("\n\n")[0].replace("\n", " ").strip()
    s1 = p1.split(". ")[0].strip()
    if s1 and not s1.endswith("."):
        s1 += "."
    return s1


def _extract_example(doc: str, name: str) -> Optional[str]:
    if not doc:
        return None
    match = re.search(r"(?:Examples?):\s*\n(.*?)(?:\n\s*\n[A-Z]|\Z)", doc, re.DOTALL)
    if match:
        block = match.group(1).strip()
        cleaned_lines = []
        for line in block.splitlines():
            l = line.strip()
            if l.startswith(">>> "):
                cleaned_lines.append(l[4:])
            elif l.startswith("... "):
                cleaned_lines.append(l[4:])
            elif l.startswith("..."):
                cleaned_lines.append(l[3:].lstrip())
            else:
                cleaned_lines.append(line)
        return "\n".join(cleaned_lines).strip()
    return None


def _function_info(name: str, topic: str = "", compact: bool = False) -> Dict[str, Any]:
    obj, module_name = _resolve_function_obj_and_module(name)
    target = obj.__init__ if inspect.isclass(obj) else obj
    doc = inspect.getdoc(obj) or ""
    clean_sig = _clean_signature(name, target, max_chars=55 if compact else None)
    if compact:
        return {
            "name": name,
            "signature": clean_sig,
            "module": module_name,
            "summary": _first_sentence(doc),
        }
    try:
        sig = inspect.signature(target)
        params = [_param_info(p, name) for p in sig.parameters.values() if p.name != "self"]
    except (TypeError, ValueError):
        params = []
    if name in (
        "fx", "with_bpm", "run_track",
        "groove", "straight",
        "tempo_map", "dynamics", "crescendo",
        "decrescendo", "section", "bus",
    ):
        kind = "context manager"
    elif name in ("in_thread",):
        kind = "decorator"
    elif inspect.isclass(obj):
        kind = "class"
    elif "." in name:
        kind = "method"
    else:
        kind = "function"
    aliases = [
        a
        for a in _FUNCTION_ALIASES.get(name, [])
        if a != name and _resolve_function_obj_and_module(a) == (obj, module_name)
    ]
    info: Dict[str, Any] = {
        "name": name,
        "aliases": aliases,
        "kind": kind,
        "module": module_name,
        "topic": topic,
        "signature": clean_sig,
        "summary": doc.split("\n\n")[0].replace("\n", " ").strip(),
        "params": params,
    }
    method_cls = obj if inspect.isclass(obj) else None
    method_prefix = name
    if method_cls is None and name == "ring":
        from monochord.dsl.rings import Ring as _RingCls

        method_cls = _RingCls
        method_prefix = "Ring"
    if method_cls is not None:
        methods = []
        for attr_name, attr_val in method_cls.__dict__.items():
            if attr_name.startswith("_"):
                continue
            fn = attr_val.__func__ if isinstance(attr_val, (classmethod, staticmethod)) else attr_val
            if callable(fn):
                m_name = f"{method_prefix}.{attr_name}"
                m_doc = inspect.getdoc(fn) or ""
                try:
                    m_sig = inspect.signature(fn)
                    m_params = [_param_info(p, m_name) for p in m_sig.parameters.values() if p.name not in ("self", "cls")]
                except (TypeError, ValueError):
                    m_params = []
                methods.append({
                    "name": m_name,
                    "signature": _clean_signature(m_name, fn),
                    "summary": _first_sentence(m_doc),
                    "params": m_params,
                })
        if methods:
            info["methods"] = methods
    return info


def _fx_info(name: str, compact: bool = False) -> Dict[str, Any]:
    cls = FX_CLASSES[name]
    doc = inspect.getdoc(cls) or ""
    aliases = sorted(a for a, canon in _FX_ALIASES.items() if canon == name and a != name)
    clean_sig = _clean_signature(name, cls.__init__, max_chars=55 if compact else None)
    if compact:
        return {
            "name": name,
            "aliases": aliases,
            "signature": clean_sig,
            "summary": _first_sentence(doc),
        }
    sig = inspect.signature(cls.__init__)
    from monochord.dsl.fx import _FX_PARAM_VALIDATORS

    automatable = _FX_PARAM_VALIDATORS.get(name, {})
    params = []
    for p in sig.parameters.values():
        if (
            p.name in ("self", "engine_sample_rate", "mode")
            or (p.name == "sample_rate" and name != "bitcrusher")
            or p.kind is inspect.Parameter.VAR_KEYWORD
        ):
            continue
        pinfo = _param_info(p, name)
        if p.name in automatable:
            pinfo["automatable"] = True
        params.append(pinfo)
    return {
        "name": name,
        "aliases": aliases,
        "signature": clean_sig,
        "summary": doc.split("\n\n")[0].replace("\n", " ").strip(),
        "params": params,
    }


def _synth_info(name: str, compact: bool = False) -> Dict[str, Any]:
    aliases = sorted(a for a, c in SYNTH_ALIASES.items() if c == name and a != name)
    if compact:
        return {"name": name, "aliases": aliases}
    common_params = [
        {"name": "amp", "default": 0.8, "unit": "linear", "range": [0.0, 2.0]},
        {"name": "pan", "default": 0.0, "unit": "pan", "range": [-1.0, 1.0]},
        {"name": "attack", "default": 0.0, "unit": "beats", "range": [0.0, None]},
        {"name": "decay", "default": 0.0, "unit": "beats", "range": [0.0, None]},
        {"name": "sustain", "default": 0.0, "unit": "beats", "range": [0.0, None]},
        {"name": "release", "default": 1.0, "unit": "beats", "range": [0.0, None]},
        {"name": "sustain_level", "default": 1.0, "unit": "linear", "range": [0.0, 1.0]},
        {"name": "cutoff", "default": None, "unit": "midi_or_hz", "range": [0.0, 20000.0]},
        {"name": "cutoff_peak", "default": None, "unit": "midi_or_hz", "range": [0.0, 20000.0]},
        {"name": "cutoff_decay", "default": 0.5, "unit": "beats", "range": [0.0, None]},
        {"name": "res", "default": 0.0, "unit": "linear", "range": "[0.0, 1.0)"},
        {"name": "detune_cents", "default": 0.0, "unit": "cents", "range": [-1200.0, 1200.0]},
        {"name": "slide", "default": None, "unit": "semitones", "range": [-48.0, 48.0]},
        {"name": "slide_dur", "default": 0.0, "unit": "beats", "range": [0.0, None]},
        {"name": "vibrato_rate", "default": 0.0, "unit": "hz", "range": [0.0, 50.0]},
        {"name": "vibrato_depth", "default": 0.0, "unit": "semitones", "range": [0.0, 12.0]},
        {"name": "vibrato_delay", "default": 0.0, "unit": "beats", "range": [0.0, None]},
        {"name": "vibrato_onset", "default": 0.0, "unit": "beats", "range": [0.0, None]},
        {"name": "noise", "default": 0.0, "unit": "linear", "range": [0.0, 1.0]},
        {"name": "noise_cutoff", "default": None, "unit": "midi_or_hz", "range": [0.0, 20000.0]},
        {"name": "body", "default": None, "unit": "name", "range": None, "choices": list(_BODY_PROFILE_CHOICES)},
    ]
    specific_params = []
    if name == "square":
        specific_params.append({"name": "pulse_width", "default": 0.5, "unit": "linear", "range": [0.01, 0.99]})
    elif name == "dsaw":
        specific_params.append({"name": "detune", "default": 12.0, "unit": "cents", "range": [-100.0, 100.0]})
    elif name == "fm":
        specific_params.append({"name": "mod_index", "default": 2.0, "unit": "linear", "range": [0.0, 20.0]})
        specific_params.append({"name": "mod_ratio", "default": 2.0, "unit": "ratio", "range": [0.1, 10.0]})
        specific_params.append({"name": "mod_index_peak", "default": None, "unit": "linear", "range": [0.0, 20.0]})
        specific_params.append({"name": "mod_decay", "default": 0.5, "unit": "beats", "range": [0.0, None]})
    elif name == "pluck":
        specific_params.append({"name": "damp", "default": 0.992, "unit": "feedback_gain", "range": [0.0, 0.9999],
                                "note": "frequency-normalized feedback gain (at 220 Hz), NOT damping: 0.985-0.995 rings 2-6 s across all registers, 0.95 is staccato, below 0.9 is an unpitched click"})
        specific_params.append({"name": "pluck_decay", "default": None, "unit": "seconds", "range": [0.01, 30.0],
                                "note": "RT60 string decay time in seconds (overrides damp; uniform across registers)"})
    elif name == "formant":
        specific_params.append({"name": "vowel", "default": "a", "unit": "name", "range": None, "choices": list(_VOWEL_CHOICES)})
        specific_params.append({"name": "target_vowel", "default": None, "unit": "name", "range": None, "choices": list(_VOWEL_CHOICES)})
        specific_params.append({"name": "vowel_dur", "default": None, "unit": "beats", "range": [0.0, None]})
    elif name == "additive":
        specific_params.append({"name": "partials", "default": (1.0, 0.5, 0.25, 0.125), "unit": "list", "range": None})
        specific_params.append({
            "name": "ratios",
            "default": None,
            "unit": "list",
            "range": None,
            "note": "partial frequency multipliers (default 1..N); stretched by inharmonicity B via ratio * sqrt(1 + B * ratio^2), so pass inharmonicity=0 with already-stretched measured ratios to avoid stretching twice",
        })
        specific_params.append({
            "name": "inharmonicity",
            "default": 0.0,
            "unit": "linear",
            "range": [0.0, 1.0],
            "note": "stiff-string dispersion B stretching each partial ratio r by r * sqrt(1 + B * r^2); stretches ratios too, so do not combine inharmonicity > 0 with already-stretched measured ratios (stretches twice)",
        })
        specific_params.append({
            "name": "partial_decay",
            "default": 0.0,
            "type": "number | sequence[number]",
            "unit": "1/s",
            "range": [0.0, 50.0],
            "note": "exponential decay rate per second (scalar scaled by partial index, or per-partial sequence [d1, d2, ...])",
        })
    elif name == "piano":
        specific_params.append({"name": "brightness", "default": 0.5, "unit": "linear", "range": [0.0, 1.0]})

    return {
        "name": name,
        "aliases": aliases,
        "params": common_params + specific_params,
    }


def _lookup_symbol_spec(name: str) -> Dict[str, Any]:
    """Resolves a single DSL function, class, method, synth, or FX symbol spec."""
    target_name = _strip_colon(name.strip())
    lower_target = target_name.lower()

    # Check functions (canonical, submodules, methods, or aliases)
    obj, mod_name = _resolve_function_obj_and_module(target_name)
    if obj is None:
        # Check if it was an alias in _FUNCTION_ALIASES
        for canon, aliases in _FUNCTION_ALIASES.items():
            if lower_target in [a.lower() for a in aliases]:
                obj, mod_name = _resolve_function_obj_and_module(canon)
                target_name = canon
                break
    if obj is None and lower_target in _METHOD_ALIASES:
        target_name = _METHOD_ALIASES[lower_target]
        obj, mod_name = _resolve_function_obj_and_module(target_name)
    if obj is None and "." in target_name:
        cls_part, attr_part = target_name.split(".", 1)
        for candidate_cls in ("Voice", "ToneRow", "Ring", "MidiFile", "MidiTrack", "MidiNote"):
            if cls_part.lower() == candidate_cls.lower():
                cls_obj, _ = _resolve_function_obj_and_module(candidate_cls)
                if cls_obj is not None:
                    for cand_attr in dir(cls_obj):
                        if not cand_attr.startswith("_") and cand_attr.lower() == attr_part.lower():
                            target_name = f"{candidate_cls}.{cand_attr}"
                            obj, mod_name = _resolve_function_obj_and_module(target_name)
                            break
                break
    if obj is not None:
        info = _function_info(target_name, compact=False)
        doc = inspect.getdoc(obj) or ""
        example = _extract_example(doc, target_name) or _DEFAULT_EXAMPLES.get(target_name)
        if not example:
            example = (
                f"with {target_name}(...):\n    pass"
                if info.get("kind") == "context manager"
                else f"{target_name}(...)"
            )
        info["example"] = example
        info["docstring"] = doc
        return info

    # Check synths
    canon_synth = SYNTH_ALIASES.get(lower_target)
    if canon_synth is None and lower_target in SYNTH_ALIASES.values():
        canon_synth = lower_target
    if canon_synth is not None:
        synth_info = _synth_info(canon_synth, compact=False)
        synth_info["kind"] = "synth"
        if lower_target != canon_synth:
            synth_info["alias_of"] = canon_synth
        synth_info["example"] = f"use_synth({lower_target!r})\nplay(60, amp=0.5, release=0.5)"
        synth_info["docstring"] = f"Native synth oscillator '{canon_synth}'."
        if canon_synth == "additive":
            synth_info["docstring"] += (
                " Computes each partial frequency ratio as ratio = ratios[k] * sqrt(1 + B * ratios[k]^2) "
                "(where B is inharmonicity and default ratios are 1..N), so passing already-stretched measured "
                "ratios together with inharmonicity > 0 stretches them twice (use either inharmonicity with "
                "harmonic/un-stretched ratios, or measured ratios with inharmonicity=0)."
            )
        return synth_info

    # Check effects
    canon_fx = _FX_ALIASES.get(lower_target, lower_target)
    if canon_fx in FX_CLASSES:
        cls = FX_CLASSES[canon_fx]
        fx_info = _fx_info(canon_fx, compact=False)
        fx_info["kind"] = "effect"
        if lower_target != canon_fx:
            fx_info["alias_of"] = canon_fx
        doc = inspect.getdoc(cls) or ""
        fx_info["docstring"] = doc
        example = _extract_example(doc, canon_fx)
        if not example:
            example = f"with fx({lower_target!r}):\n    play(60)"
        fx_info["example"] = example
        return fx_info

    raise ValueError(f"Unknown symbol: {name!r}")


def build_api_spec(
    topic: Optional[str] = None,
    name: Optional[Union[str, Sequence[str]]] = None,
    compact: Optional[bool] = None,
    full: bool = False,
) -> Dict[str, Any]:
    """Returns the DSL description as a JSON-serializable dict.

    When `name` is provided (a single symbol name or a sequence of symbol names),
    returns detailed documentation for that symbol (or `{"symbols": [...]}` when
    multiple names are requested) including full parameters, docstring, and example.

    When `compact=True` (the default unless `full=True`), returns a compact index
    of functions (name, signature, module, one-line summary), synths, and effects.
    When `compact=False` or `full=True`, returns full parameter definitions for all items.
    """
    is_compact = (compact is not False and not full) if compact is None else compact

    # 1. Symbol detail query (--name, single or repeated)
    if name:
        if isinstance(name, str):
            return _lookup_symbol_spec(name)
        names = list(name)
        if len(names) == 1:
            return _lookup_symbol_spec(names[0])
        results: List[Dict[str, Any]] = []
        unknown: List[str] = []
        for sym in names:
            try:
                results.append(_lookup_symbol_spec(sym))
            except ValueError:
                unknown.append(sym)
        if unknown:
            if len(unknown) == 1:
                raise ValueError(f"Unknown symbol: {unknown[0]!r}")
            raise ValueError("Unknown symbols: " + ", ".join(repr(u) for u in unknown))
        return {"symbols": results}

    # 2. Topic submodules / filters
    samples: List[str] = []
    for d in _bundled_samples_dirs():
        import os
        samples.extend(f[:-4] for f in sorted(os.listdir(d)) if f.lower().endswith(".wav"))

    canonical_synths = sorted(set(SYNTH_ALIASES.values()))
    uniform_synths = [_synth_info(s, compact=is_compact) for s in canonical_synths]

    legacy_synths = {
        "native": {
            "canonical": canonical_synths,
            "aliases": {a: c for a, c in sorted(SYNTH_ALIASES.items()) if a != c},
            "extra_play_params": list(OSC_PARAMS),
        },
    }

    uniform_fx = [_fx_info(n, compact=is_compact) for n in FX_NAMES]

    seen_funcs = set()
    all_uniform_funcs: List[Dict[str, Any]] = []
    legacy_funcs_by_group: Dict[str, List[Dict[str, Any]]] = {}

    for group, names in _DSL_GROUPS.items():
        group_list = []
        for n in names:
            obj, _ = _resolve_function_obj_and_module(n)
            if obj is not None:
                info = _function_info(n, topic=group, compact=is_compact)
                group_list.append(info)
                if n not in seen_funcs:
                    all_uniform_funcs.append(info)
                    seen_funcs.add(n)
        legacy_funcs_by_group[group] = group_list

    submodules_by_mod: Dict[str, List[Dict[str, Any]]] = {}
    for sub_topic, mod_path, sym_names in _CANONICAL_SUBMODULES:
        sub_list = []
        for n in sym_names:
            obj, _ = _resolve_function_obj_and_module(n)
            if obj is not None:
                info = _function_info(n, topic=sub_topic, compact=is_compact)
                sub_list.append(info)
                if n not in seen_funcs:
                    all_uniform_funcs.append(info)
                    seen_funcs.add(n)
        legacy_funcs_by_group[sub_topic] = sub_list
        submodules_by_mod[mod_path] = sub_list

    active_synths = uniform_synths
    active_fx = uniform_fx
    active_funcs = all_uniform_funcs
    active_legacy_funcs = legacy_funcs_by_group
    active_submodules = submodules_by_mod

    if topic:
        t = topic.lower().replace("-", "_")
        if t in ("synths", "synth"):
            active_funcs = []
            active_fx = []
            active_legacy_funcs = {g: [] for g in legacy_funcs_by_group}
            active_submodules = {}
        elif t in ("fx", "effects"):
            active_synths = []
            active_funcs = []
            active_legacy_funcs = {g: [] for g in legacy_funcs_by_group}
            active_submodules = {}
        elif t in ("samples", "sample"):
            active_synths = []
            active_fx = []
            active_funcs = []
            active_legacy_funcs = {g: [] for g in legacy_funcs_by_group}
            active_submodules = {}
        elif t in _TOPIC_SUBMODULES:
            mod_path, sym_names = _TOPIC_SUBMODULES[t]
            sub_funcs = []
            for n in sym_names:
                obj, mod = _resolve_function_obj_and_module(n)
                if obj is not None:
                    sub_funcs.append(_function_info(n, topic=t, compact=is_compact))
            active_funcs = sub_funcs
            active_legacy_funcs = {t: sub_funcs}
            active_submodules = {mod_path: sub_funcs}
            active_synths = []
            active_fx = []
        else:
            matched_groups = {g for g in _DSL_GROUPS if t in g or g in t}
            if not matched_groups:
                matched_groups = {t}
            active_funcs = [fn for fn in all_uniform_funcs if fn.get("topic") in matched_groups]
            active_legacy_funcs = {
                g: [fn for fn in flist if g in matched_groups]
                for g, flist in legacy_funcs_by_group.items()
            }
            active_submodules = {}
            active_synths = []
            active_fx = []

    legacy_fx = {
        "canonical": list(FX_NAMES),
        "aliases": {a: c for a, c in sorted(_FX_ALIASES.items()) if a != c},
    }

    synths_list = UniformList(active_synths, legacy_synths)
    fx_list = UniformList(active_fx, legacy_fx)
    funcs_list = UniformList(active_funcs, active_legacy_funcs)

    base_spec: Dict[str, Any] = {
        "version": monochord.__version__,
        "units": {
            "sleep, attack, decay, sustain, release, slide_dur, cutoff_decay, mod_decay, fx phase/decay": "beats (converted to seconds through the active tempo map (or current BPM))",
            "attack, release (compressor)": "seconds (the documented exception to beat-based durations)",
            "true_peak_db": "4x oversampled inter-sample true peak in dBTP (ITU-R BS.1770-4; >= peak_db)",
            "channels (run_track)": "1 (mono WAV for master and stems, summed as (L+R)/2 after the soft limiter; BS.1770 mono LUFS counts 1 channel once, reading 3.0 LU lower than dual-mono stereo) or 2 (stereo)",
            "pluck_decay": "RT60 string decay time in seconds (uniform across registers; overrides damp)",
            "ratios / inharmonicity (additive)": "partial k has ratio = ratios[k] * sqrt(1 + B * ratios[k]^2) (where B = inharmonicity); passing already-stretched measured ratios with inharmonicity > 0 stretches twice (use either inharmonicity with harmonic/un-stretched ratios, or measured ratios with inharmonicity=0)",
            "partial_decay (additive / modal)": "1/s (exponential decay rate per second; scalar or per-partial sequence [d1, d2, ...])",
            "swing ratio": "fraction of cycle duration for on-beat (0.5 = straight, 0.58 = medium, 0.67 = triplet, 0.75 = hard)",
            "swing grid": "beats per subdivision (0.5 = 8th notes, 0.25 = 16th notes, 1.0 = quarters)",
            "humanize_cents": "microtonal pitch detune in cents (+/- cents standard deviation; edit-local draw seeded from session seed, thread name, onset beat, and pitch)",
            "humanize_amp": "linear amplitude scaling variation (+/- fraction; edit-local draw seeded from session seed, thread name, onset beat, and pitch)",
            "jitter": "timing displacement in beats (+/- jitter; edit-local draw seeded from session seed, thread name, onset beat, and pitch)",
            "slide": "frequency sweep in semitones (e.g. -24 or '+12') or target note/ratio",
            "cutoff": "MIDI note number < 135 (e.g. 90; cutoff=110 is MIDI 110 ≈ 4.7 kHz, not 110 Hz; fx('lpf'|'hpf'|'bpf', cutoff=...) warns on bare numbers in 20–135), Hz >= 135, '<N>hz'/'<N>khz' (e.g. '110hz'), or note name ('C4')",
            "res / slope (lpf, hpf, bpf)": "at slope=12 (default 12 dB/oct SVF), k = 1 - res so res=0 is Q = 1.0 (+1.25 dB peak near cutoff, never flat); slope=24 (lpf and hpf only) cascades two Butterworth biquad stages (Q = 0.54 and 1.31 per stage) for a flat passband (-3 dB at cutoff, -24 dB/oct rolloff) regardless of res",
            "low_freq, mid_freq, high_freq (eq)": "always Hz when given a number (e.g. low_freq=80 is 80 Hz, not MIDI 80; mid_freq defaults to sqrt(low_freq * high_freq)), or '<N>hz'/'<N>khz' or note name ('C2')",
            "amp / sustain_level": "linear amplitude, 1.0 = full scale",
            "pan": "-1.0 left to 1.0 right",
            "detune_cents": "cents detuning (+100 = +1 semitone)",
            "callable parameters (amp, pan, cutoff, detune_cents, rate, pitch, send)": "evaluated at the note's onset beat (sampled once per note, not swept within a single sustained note)",
            "dynamics": "continuous DynamicEnvelope or crescendo/decrescendo context manager; linear amplitude (scoped to the current thread and child @in_thread voices defined inside the block; threads defined before the block are unaffected)",
            "bus(amp=[(beat, v), ...])": "breakpoint beats are relative to the with bus(...): block's entry beat (0 = block entry; a bus entered at beat 8 with (8.01, 1.0) opens at timeline beat 16.01)",
            "fx(..., param=[(beat, v), ...])": "continuous FX parameters (reverb room/damp/mix/amp; lpf/hpf/bpf cutoff/res/mix/amp; echo mix/amp; distortion distort/mix/amp; pan pan/amp; level amp; eq low_shelf/mid_gain/high_shelf/mix/amp; plus mix/amp on other FX) accept breakpoint envelopes [(beat, val), ...] with beat relative to block entry (0 = block entry; duplicate beats step cleanly; cutoff interpolates logarithmically in Hz)",
            "tempo_map / use_tempo_map points": "(beat, bpm) control points starting at beat 0 ([(0, bpm0), ...]) are relative to the with tempo_map(...): block's entry beat or use_tempo_map(...) call beat (0 = entry beat); when the first point has beat > 0, points are evaluated at absolute timeline beats (holding bpm0 before the first point)",
            "tempo curves": ", ".join(TEMPO_CURVES),
            "pitch (samples)": "semitones",
            "start, finish (samples)": "fraction of the file in [0.0, 1.0] (default) or unit string in seconds/ms of the source sample (e.g. '0.5s', '1.711s', '500ms'; validated in frames against loop_start/loop_end)",
            "loop_start, loop_end (samples)": "seconds of the source sample (0.0 <= loop_start < loop_end <= sample duration, within [start, finish] in frames; distinct from numeric 0..1 start/finish fractions; overrides auto-detected/smpl loop points when looping)",
            "loop_crossfade (samples)": "equal-power crossfade duration in seconds across sustain loop boundaries (default 0.065 when loop=True)",
            "notes": "MIDI number (60), name ('C4', 'Eb3', 'F#5') or Sonic Pi symbol (':c4')",
            "loudness_range_lu": "EBU R128 loudness range in LU (P10 to P95 of short-term LUFS after -70 LUFS absolute and -20 LU relative gates)",
            "climax_headroom_db": "max short-term LUFS minus median short-term LUFS in dB (climax headroom above the body)",
            "lr_balance_db": "signed R - L RMS energy balance in dB (0.0 for centered, mono, or silent audio; negative = left-heavy, positive = right-heavy; clamped to [-60.0, +60.0])",
            "gain_reduction_db": "dict {'max': float, 'mean': float} of fx('compressor') gain reduction in positive dB (covers compressors only, not the master soft limiter; measured over active signal frames > -70 dBFS per bus, section, and track)",
            "distortion_db": "dict {'max': float, 'mean': float} of nonlinear distortion residual in dB relative to output (per-block residual after best linear fit of output to input, across fx('distortion') and the master soft limiter; -120.0 when linear; reported per bus, section, and track)",
            "thread / stem levels (threads, stems)": "measured post the thread's insert chain (including insert-bus fx and enclosing with fx(...), soft-limited above the 0.8 knee like stem WAVs; see track pre_limiter_peak for raw master peak) in check --audio, render, and render --stems alike; thread stems (<thread>.wav) plus send-bus stems (stem_<bus>.wav) sum to the master mix within 0.1 dB (master soft limiter and shared nonlinear fx('distortion'|'compressor') excluded)",
            "bus telemetry (buses.<name>)": "insert buses measured at each bus's own output (post-bus FX and amp, before parent bus or enclosing FX processing; identical to stem_<bus>.wav), send buses measured post-enclosing-FX so thread + send stems sum to master; reported in check --audio and render without requiring --bus-stems: peak, peak_db, true_peak_db, rms_db, lufs, spectrum_db, stereo_correlation, stereo_correlation_low, stereo_correlation_high, lr_balance_db, gain_reduction_db, and distortion_db",
        },
        "functions": funcs_list,
        "submodules": active_submodules,
        "synths": synths_list,
        "fx": fx_list,
        "grooves": {
            "presets": sorted(GROOVE_PRESETS.keys()),
            "note": "groove(name) or groove(ratio, grid); use straight() inside a block to bypass",
        },
        "samples": {
            "bundled": samples,
            "aliases": {a: c for a, c in sorted(SAMPLE_ALIASES.items()) if a != c},
            "note": "sample() also takes a path to a .wav file; use_sample_dir() adds a search folder",
        },
        "music_theory": {
            "chords": sorted(notes.CHORD_INTERVALS),
            "scales": sorted(notes.SCALE_INTERVALS),
        },
    }

    if not is_compact:
        base_spec["cli"] = {
            "monochord --version / -v": "show version number and NumPy acceleration status and exit",
            "monochord check SCRIPT [--audio [--from-beat N] [--to-beat N] [--section S]] [--no-audio] [--timeout N] [--json] [--progress]":
                "dry-run: errors with line numbers, duration, peak level (and windowed in-memory audio stats with --audio); writes nothing",
            "monochord render SCRIPT [-o OUT.wav] [--format pcm16|pcm24|float32] [--mono] [--stems DIR] [--clean] [--from-beat N] [--to-beat N] [--section S] [--seed N] [--json] [--progress]":
                "deterministic offline render (default pcm16 with TPDF dither; pcm24 or float32); reports peak/RMS/LUFS, sections and stems",
            "monochord doctor [DIR] [--json]": "inspect system environment, audio playback backends, and NumPy acceleration",
            "monochord guide [TOPIC]": "display agent guide or topic deep dive (sounds, expressive, groove, theory, sounddesign, midi, suite, suggest)",
            "monochord suggest [TARGET | render [TARGET] [ID|--all] [--render-baseline] [--json] | status [TARGET] [--json] | clear [TARGET] [--json]]":
                "interactive A/B suggestion review player, or validate/fast-render excerpts, inspect decisions, and clear _suggestions/",
            "monochord stitch WAV [WAV ...] [-o OUT.wav] [--overlap SPEC] [--gap SPEC] [--json]":
                "stitch movement WAVs with attacca tail overlap or inter-track silence gaps and report per-movement LUFS and spread",
            "monochord run SCRIPT [--json] [--play|--no-play]": "run a script (run_track blocks render to their WAV path)",
            "monochord init [DIR ...]": "initialize one or more project directory structures with starter song.py",
            "monochord inspect [DIR] [--json]": "inspect project folder assets (audio, MIDI, scripts) and manifest",
            "monochord api [--topic T] [--name N ...] [--full] [--pretty] [--text]": "compact JSON DSL description (default), indented, or text",
            "monochord demo [-o OUT.wav] [--play|--no-play] [--json]": "render the bundled demo track",
            "monochord audition [--list] [--item X] [--note N] [--octave O] [--amp A] [--mode M] [--ref WAV] [--all] [-o OUT] [--json]":
                "interactive curses TUI or headless CLI to audition synths and sound palette recipes",
        }

    return base_spec


def format_api(spec: Dict[str, Any]) -> str:
    """Compact text form of `build_api_spec()`."""
    # Multi-symbol detail view (repeated --name)
    if "symbols" in spec and isinstance(spec["symbols"], list):
        return "\n\n".join(format_api(item) for item in spec["symbols"])
    # Single symbol detail view (--name)
    if "name" in spec and ("params" in spec or "kind" in spec):
        out = [f"{spec['name']} ({spec.get('kind', 'symbol')})"]
        if "module" in spec:
            out.append(f"Module: {spec['module']}")
        if "signature" in spec:
            out += ["", f"Signature: {spec['signature']}"]
        if "summary" in spec and spec["summary"]:
            out += ["", spec["summary"]]
        if spec.get("aliases"):
            out.append(f"Aliases: {', '.join(spec['aliases'])}")
        if spec.get("params"):
            out += ["", "Parameters:"]
            for p in spec["params"]:
                line = f"  {p['name']}"
                details = []
                if "type" in p:
                    details.append(p["type"])
                if "unit" in p and p["unit"] != "linear":
                    details.append(f"unit: {p['unit']}")
                if "choices" in p and p["choices"]:
                    details.append(f"choices: {p['choices']}")
                if "range" in p and p["range"]:
                    details.append(f"range: {p['range']}")
                if "default" in p:
                    details.append(f"default: {p['default']!r}")
                if p.get("automatable"):
                    details.append("automatable: [(beat, val), ...]")
                if details:
                    line += f" ({', '.join(details)})"
                if p.get("note"):
                    line += f" — {p['note']}"
                out.append(line)
        if spec.get("methods"):
            out += ["", "Methods:"]
            for m in spec["methods"]:
                out.append(f"  {m['signature']}")
                if m.get("summary"):
                    out.append(f"    {m['summary']}")
        if spec.get("example"):
            out += ["", "Example:", spec["example"]]
        elif spec.get("docstring"):
            out += ["", "Docstring:", spec["docstring"]]
        return "\n".join(out)

    out = [f"Monochord {spec.get('version', '')} API", ""]

    funcs_dict = spec.get("functions", {})
    # Check if a specific topic was filtered (single group in funcs_dict)
    active_groups = [g for g, flist in (funcs_dict.items() if hasattr(funcs_dict, "items") else []) if flist]
    if len(active_groups) == 1:
        grp = active_groups[0]
        out.append(f"[{grp}]")
        for f in funcs_dict[grp]:
            out.append(f"  {f.get('signature', f['name'] + '()')}")
        return "\n".join(out)
    if not active_groups and spec.get("fx") and not spec.get("synths"):
        out.append("Effects:")
        for f in spec["fx"]:
            aliases = f.get("aliases", [])
            al_str = f" (aliases: {', '.join(aliases)})" if aliases else ""
            out.append(f"  {f['name']}{al_str} — {f.get('signature', f['name'] + '()')}")
        return "\n".join(out)
    if not active_groups and spec.get("synths") and not spec.get("fx"):
        out.append("Native synths:")
        for s in spec["synths"]:
            aliases = s.get("aliases", [])
            al_str = f" (aliases: {', '.join(aliases)})" if aliases else ""
            out.append(f"  {s['name']}{al_str}")
        return "\n".join(out)

    # General compact index: one line per name grouped by module
    out.append("[monochord]")
    if isinstance(funcs_dict, dict) or hasattr(funcs_dict, "items"):
        seen = set()
        for group, funcs in funcs_dict.items():
            if group not in _DSL_GROUPS:
                continue
            for f in funcs:
                n = f.get("name")
                if n in seen:
                    continue
                seen.add(n)
                sig = f.get("signature", f"{n}()")
                out.append(f"  {sig}")
    elif isinstance(funcs_dict, list):
        for f in funcs_dict:
            if f.get("module", "monochord") != "monochord":
                continue
            sig = f.get("signature", f"{f.get('name')}()")
            out.append(f"  {sig}")

    for mod_name, (_, names) in [
        ("monochord.theory", _TOPIC_SUBMODULES["theory"]),
        ("monochord.core.midi", _TOPIC_SUBMODULES["midi"]),
    ]:
        out.append("")
        out.append(f"[{mod_name}]")
        for n in names:
            obj, _ = _resolve_function_obj_and_module(n)
            if obj is not None:
                target = obj.__init__ if inspect.isclass(obj) else obj
                sig = _clean_signature(n, target, max_chars=55)
                out.append(f"  {sig}")

    out.append("")
    canonical_synths = sorted(set(SYNTH_ALIASES.values()))
    out.append("Native synths: " + ", ".join(canonical_synths) + "  (see monochord api --synths)")

    out.append("Effects: " + ", ".join(FX_NAMES) + "  (see monochord api --fx)")

    samples = []
    for d in _bundled_samples_dirs():
        import os
        samples.extend(f[:-4] for f in sorted(os.listdir(d)) if f.lower().endswith(".wav"))
    out.append("Samples: " + ", ".join(sorted(set(samples))) + "  (see monochord api --samples)")

    if "grooves" in spec and isinstance(spec["grooves"], dict) and "presets" in spec["grooves"]:
        out.append("Groove presets: " + ", ".join(spec["grooves"]["presets"]))

    return "\n".join(out)
