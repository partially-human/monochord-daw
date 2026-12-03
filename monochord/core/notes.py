"""Note parsing, MIDI conversion, scales, and chords.

Supports Sonic Pi notation (:c4, :eb3, :fs5), standard pitch names ('C4', 'Eb3'),
and numeric MIDI values (60 -> C4).
"""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import math
import numbers
import re
import threading

# Base note names mapping to semitones relative to C (0)
SEMITONES = {
    'c': 0,
    'd': 2,
    'e': 4,
    'f': 5,
    'g': 7,
    'a': 9,
    'b': 11,
}

# Standard MIDI pitch names
MIDI_NOTES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
MIDI_NOTES_FLAT = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B']

# Common chords represented as semitone intervals from root
CHORD_INTERVALS = {
    'major': [0, 4, 7],
    'M': [0, 4, 7],
    'minor': [0, 3, 7],
    'm': [0, 3, 7],
    'aug': [0, 4, 8],
    '+': [0, 4, 8],
    '6': [0, 4, 7, 9],
    'M6': [0, 4, 7, 9],
    'm6': [0, 3, 7, 9],
    '6*9': [0, 4, 7, 9, 14],
    '69': [0, 4, 7, 9, 14],
    'maj7': [0, 4, 7, 11],
    'major7': [0, 4, 7, 11],
    'M7': [0, 4, 7, 11],
    'min7': [0, 3, 7, 10],
    'minor7': [0, 3, 7, 10],
    'm7': [0, 3, 7, 10],
    '7': [0, 4, 7, 10],
    'dom7': [0, 4, 7, 10],
    'dim': [0, 3, 6],
    'dim7': [0, 3, 6, 9],
    'sus2': [0, 2, 7],
    'sus4': [0, 5, 7],
    '7sus4': [0, 5, 7, 10],
    'm7b5': [0, 3, 6, 10],
    'm7-5': [0, 3, 6, 10],
    'halfdim': [0, 3, 6, 10],
    '7b9': [0, 4, 7, 10, 13],
    '7-9': [0, 4, 7, 10, 13],
    '7#9': [0, 4, 7, 10, 15],
    '7+9': [0, 4, 7, 10, 15],
    'add9': [0, 4, 7, 14],
    '9': [0, 4, 7, 10, 14],
    'dom9': [0, 4, 7, 10, 14],
    'm9': [0, 3, 7, 10, 14],
    'min9': [0, 3, 7, 10, 14],
    'maj9': [0, 4, 7, 11, 14],
    'M9': [0, 4, 7, 11, 14],
    '11': [0, 4, 7, 10, 14, 17],
    'm11': [0, 3, 7, 10, 14, 17],
    'min11': [0, 3, 7, 10, 14, 17],
    '13': [0, 4, 7, 10, 14, 17, 21],
    'm13': [0, 3, 7, 10, 14, 17, 21],
    'min13': [0, 3, 7, 10, 14, 17, 21],
    'power': [0, 7],
    '5': [0, 7],
    # Scriabin Mystic / Promethean chord (C, F#, Bb, E, A, D) -> [0, 6, 10, 16, 21, 26]
    'mystic': [0, 6, 10, 16, 21, 26],
    'promethean': [0, 6, 10, 16, 21, 26],
    'mystic_compact': [0, 2, 4, 6, 9, 10],
    # Quartal harmony
    'quartal_3': [0, 5, 10],
    'quartal_4': [0, 5, 10, 15],
    'quartal_5': [0, 5, 10, 15, 20],
    # Augmented 6ths & Tristan
    'italian_sixth': [0, 6, 8],
    'french_sixth': [0, 4, 6, 8],
    'german_sixth': [0, 3, 6, 8],
    'tristan': [0, 3, 6, 10],
    'petrushka': [0, 4, 7, 6, 10, 13],  # C major + F# major polychord
}

# Common scales represented as semitone intervals
SCALE_INTERVALS = {
    'major': [0, 2, 4, 5, 7, 9, 11, 12],
    'minor': [0, 2, 3, 5, 7, 8, 10, 12],
    'natural_minor': [0, 2, 3, 5, 7, 8, 10, 12],
    'harmonic_minor': [0, 2, 3, 5, 7, 8, 11, 12],
    'melodic_minor': [0, 2, 3, 5, 7, 9, 11, 12],
    'major_pentatonic': [0, 2, 4, 7, 9, 12],
    'minor_pentatonic': [0, 3, 5, 7, 10, 12],
    'pentatonic': [0, 2, 4, 7, 9, 12],
    'blues': [0, 3, 5, 6, 7, 10, 12],
    # Church modes
    'ionian': [0, 2, 4, 5, 7, 9, 11, 12],
    'dorian': [0, 2, 3, 5, 7, 9, 10, 12],
    'phrygian': [0, 1, 3, 5, 7, 8, 10, 12],
    'lydian': [0, 2, 4, 6, 7, 9, 11, 12],
    'mixolydian': [0, 2, 4, 5, 7, 9, 10, 12],
    'aeolian': [0, 2, 3, 5, 7, 8, 10, 12],
    'locrian': [0, 1, 3, 5, 6, 8, 10, 12],
    # Symmetrical scales & Modes of Limited Transposition
    'octatonic_half_whole': [0, 1, 3, 4, 6, 7, 9, 10, 12],
    'octatonic_whole_half': [0, 2, 3, 5, 6, 8, 9, 11, 12],
    'whole_tone': [0, 2, 4, 6, 8, 10, 12],
    'hexatonic': [0, 1, 4, 5, 8, 9, 12],
    # Modern jazz / Acoustic modes
    'acoustic': [0, 2, 4, 6, 7, 9, 10, 12],  # Lydian Dominant / Overtone scale
    'lydian_dominant': [0, 2, 4, 6, 7, 9, 10, 12],
    'altered': [0, 1, 3, 4, 6, 8, 10, 12],  # Super Locrian
    # Messiaen Modes of Limited Transposition
    'messiaen_mode_1': [0, 2, 4, 6, 8, 10, 12],  # Whole-tone
    'messiaen_mode_2': [0, 1, 3, 4, 6, 7, 9, 10, 12],  # Octatonic
    'messiaen_mode_3': [0, 2, 3, 4, 6, 7, 8, 10, 11, 12],
    'messiaen_mode_4': [0, 1, 2, 5, 6, 7, 8, 11, 12],
    'messiaen_mode_5': [0, 1, 5, 6, 7, 11, 12],
    'messiaen_mode_6': [0, 2, 4, 5, 6, 8, 10, 11, 12],
    # East Asian Pentatonics
    'hirajoshi': [0, 2, 3, 7, 8, 12],
    'in_sen': [0, 1, 5, 7, 10, 12],
    'iwato': [0, 1, 5, 6, 10, 12],
    'kumoi': [0, 2, 3, 7, 9, 12],
    'yo': [0, 2, 5, 7, 9, 12],
    # Indian Ragas / Thaats
    'bhairav': [0, 1, 4, 5, 7, 8, 11, 12],
    'marwa': [0, 1, 4, 6, 7, 9, 11, 12],
    'purvi': [0, 1, 4, 6, 7, 8, 11, 12],
    'todi': [0, 1, 3, 6, 7, 8, 11, 12],
    'yaman': [0, 2, 4, 6, 7, 9, 11, 12],
    # Arabic Maqamat (quarter-tone degrees as .5 semitones)
    'rast': [0, 2, 3.5, 5, 7, 9, 10.5, 12],
    'bayati': [0, 1.5, 3, 5, 7, 8, 10, 12],
    'saba': [0, 1.5, 3, 4, 7, 8, 10, 12],
    'hijaz': [0, 1, 4, 5, 7, 8, 10, 12],
    'nikriz': [0, 2, 3, 6, 7, 9, 10, 12],
}

_BUILTIN_SCALES = frozenset(SCALE_INTERVALS.keys())

_SESSION_PROVIDER: Optional[Callable[[], Any]] = None
_FALLBACK_LOCAL = threading.local()


def set_session_provider(provider: Optional[Callable[[], Any]]) -> None:
    """Sets callback returning the active session for session-scoped custom scales."""
    global _SESSION_PROVIDER
    _SESSION_PROVIDER = provider


def _get_custom_scales() -> Dict[str, List[Union[int, float]]]:
    """Returns the active session's custom scale table (never mutates SCALE_INTERVALS)."""
    if _SESSION_PROVIDER is not None:
        sess = _SESSION_PROVIDER()
        if sess is not None:
            scales = getattr(sess, "custom_scales", None)
            if scales is None:
                scales = {}
                sess.custom_scales = scales
            return scales
    scales = getattr(_FALLBACK_LOCAL, "custom_scales", None)
    if scales is None:
        scales = {}
        _FALLBACK_LOCAL.custom_scales = scales
    return scales

NOTE_REGEX = re.compile(
    r'^([a-gA-G])([#bBfsFS]*)(-?\d+)?$'
)


def _strip_colon(name: Any) -> str:
    """Strips surrounding whitespace and a leading Sonic Pi ':' symbol prefix."""
    return str(name).strip().lstrip(":").strip()


def note_to_midi(note: Union[int, float, str]) -> float:
    """Converts a note representation into a MIDI note number (0 - 127).

    Examples:
        >>> note_to_midi(60)
        60.0
        >>> note_to_midi("C4")
        60.0
        >>> note_to_midi(":c4")
        60.0
        >>> note_to_midi("A4")
        69.0
        >>> note_to_midi("Fs3")
        54.0
        >>> note_to_midi("Eb4")
        63.0
    """
    if isinstance(note, (int, float)):
        return float(note)

    if not isinstance(note, str):
        raise TypeError(f"Expected int, float, or str for note, got {type(note).__name__}")

    s = _strip_colon(note).lower()

    # Match pitch string
    match = NOTE_REGEX.match(s)
    if not match:
        raise ValueError(f"Unrecognized note string: {note!r}")

    letter, accidental, octave_str = match.groups()
    base_semitone = SEMITONES[letter]

    # Calculate accidental offset
    acc_offset = 0
    i = 0
    while i < len(accidental):
        char = accidental[i]
        if char == '#' or char == 's':  # Sharp
            acc_offset += 1
        elif char == 'b' or char == 'f':  # Flat
            acc_offset -= 1
        i += 1

    # Default octave is 4 if omitted
    octave = int(octave_str) if octave_str is not None else 4

    # MIDI note: C-1 is 0, C4 is 60 -> midi = (octave + 1) * 12 + base_semitone + acc_offset
    midi_val = (octave + 1) * 12 + base_semitone + acc_offset
    return float(midi_val)


def midi_to_hz(midi: Union[int, float, str]) -> float:
    """Converts a MIDI note number or note name to its frequency in Hertz (Hz).

    Standard reference: A4 = 440 Hz = MIDI 69.

    Examples:
        >>> midi_to_hz(69)
        440.0
        >>> midi_to_hz("A4")
        440.0
        >>> round(midi_to_hz("D1"), 2)
        36.71
    """
    if isinstance(midi, bool):
        raise ValueError(
            f"Invalid MIDI note: {midi!r} (expected MIDI number or note name like 'A4')"
        )
    if isinstance(midi, (int, float, numbers.Real)):
        midi_val = float(midi)
    elif isinstance(midi, str):
        midi_val = note_to_midi(midi)
    else:
        raise ValueError(
            f"Invalid MIDI note: {midi!r} (expected MIDI number or note name like 'A4')"
        )
    if not math.isfinite(midi_val):
        raise ValueError(
            f"Invalid MIDI note: {midi!r} (expected finite MIDI number or note name)"
        )
    return 440.0 * (2.0 ** ((midi_val - 69.0) / 12.0))


def hz_to_midi(hz: float) -> float:
    """Converts a frequency in Hertz (Hz) to its corresponding MIDI note number.

    Standard reference: 440 Hz = MIDI 69.

    Examples:
        >>> hz_to_midi(440.0)
        69.0
        >>> round(hz_to_midi(55.0 * 7), 2)
        66.81
    """
    if hz <= 0.0:
        return 0.0
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def note_to_hz(note: Union[int, float, str]) -> float:
    """Convenience function converting any note representation directly to Hertz (Hz).

    Example:
        >>> note_to_hz("A4")
        440.0
    """
    return midi_to_hz(note)


def midi_to_note(midi: Union[int, float], prefer: str = "sharp") -> str:
    """Converts a 12-EDO MIDI note number back into a note name string (e.g. 60 -> 'C4', 70 -> 'Bb4').

    Raises `ValueError` for non-integer (microtonal) MIDI numbers; pass `round(midi)`
    to snap to the nearest 12-EDO pitch name, or pass the float MIDI number directly to `play()`.

    Args:
        midi: Integer (12-EDO) MIDI note number (0 - 127).
        prefer: 'sharp' (default) or 'flat' ('b').

    Examples:
        >>> midi_to_note(60)
        'C4'
        >>> midi_to_note(70, prefer="flat")
        'Bb4'
    """
    if isinstance(midi, bool) or not isinstance(midi, (int, float, numbers.Real)):
        raise ValueError(f"Invalid MIDI note: {midi!r} (expected integer MIDI number)")
    midi_f = float(midi)
    if not math.isfinite(midi_f):
        raise ValueError(f"Invalid MIDI note: {midi!r} (expected finite integer MIDI number)")
    midi_round = int(round(midi_f))
    prefer_norm = _strip_colon(prefer).lower()
    if abs(midi_f - midi_round) > 1e-6:
        octave = (midi_round // 12) - 1
        table = MIDI_NOTES_FLAT if prefer_norm in ("flat", "b", "flats") else MIDI_NOTES
        nearest_name = f"{table[midi_round % 12]}{octave}"
        cents = (midi_f - midi_round) * 100.0
        raise ValueError(
            f"midi_to_note({midi!r}) requires an integer 12-EDO MIDI pitch "
            f"(nearest is {midi_round} = {nearest_name!r}, {cents:+.1f} cents off); "
            f"pass round(midi) to round to 12-EDO, or pass the float MIDI number directly to play()"
        )
    octave = (midi_round // 12) - 1
    table = MIDI_NOTES_FLAT if prefer_norm in ("flat", "b", "flats") else MIDI_NOTES
    note_name = table[midi_round % 12]
    return f"{note_name}{octave}"


def _validate_scale_intervals(
    intervals: Sequence[Union[int, float]],
) -> List[Union[int, float]]:
    """Validates a sequence of scale intervals and appends the octave (12) if needed."""
    if isinstance(intervals, (str, bytes, bytearray)):
        raise ValueError(
            f"Scale intervals must be a sequence of numbers starting at 0, got {intervals!r}"
        )
    try:
        raw_ints = list(intervals)
    except TypeError as exc:
        raise ValueError(
            f"Scale intervals must be a sequence of numbers starting at 0, got {intervals!r}"
        ) from exc
    if not raw_ints:
        raise ValueError(
            "Scale intervals must not be empty; expected ascending semitone offsets starting at 0"
        )
    ints: List[Union[int, float]] = []
    for v in raw_ints:
        if isinstance(v, bool) or not isinstance(v, (int, float, numbers.Real)):
            raise ValueError(
                f"Invalid scale interval {v!r} in {raw_ints!r}; intervals must be finite numbers"
            )
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(
                f"Invalid scale interval {v!r} in {raw_ints!r}; intervals must be finite numbers"
            )
        ints.append(v if isinstance(v, int) else fv)
    if ints[0] != 0:
        raise ValueError(f"Scale intervals must start at 0, got {raw_ints!r}")
    if len(ints) < 2:
        raise ValueError(
            f"Scale intervals must contain at least 2 ascending values starting at 0, got {raw_ints!r}"
        )
    for i in range(1, len(ints)):
        if ints[i] <= ints[i - 1]:
            raise ValueError(
                f"Scale intervals must be strictly ascending, got {raw_ints!r}"
            )
    if ints[-1] < 12:
        ints.append(12)
    return ints


def _resolve_scale_intervals(
    scale_spec: Union[str, Sequence[Union[int, float]]],
) -> List[Union[int, float]]:
    """Resolves a scale name (session-custom or built-in) or direct interval sequence."""
    if isinstance(scale_spec, str):
        scale_key = _strip_colon(scale_spec).lower().replace(' ', '_').replace('-', '_')
        custom = _get_custom_scales()
        if scale_key in custom:
            return custom[scale_key]
        if scale_key in SCALE_INTERVALS:
            return SCALE_INTERVALS[scale_key]
        available = list(SCALE_INTERVALS.keys()) + sorted(
            k for k in custom if k not in SCALE_INTERVALS
        )
        raise ValueError(f"Unknown scale type: {scale_spec!r}. Available: {available}")
    return _validate_scale_intervals(scale_spec)


def register_scale(name: str, intervals: Sequence[Union[int, float]]) -> None:
    """Registers a custom scale by name in the active session (never mutates global state).

    Custom scales are scoped to the active `Session` and do not leak across separate
    sessions or `check`/`render` runs. For one-off scales, you can also pass an interval
    list directly to `scale()`, `scale_degree()`, or `degree_shift()`.

    Args:
        name: Custom scale name (cannot overwrite a built-in scale).
        intervals: Strictly ascending semitone offsets starting at 0 (e.g. [0, 1, 3, 6, 7, 8, 11] or with octave [..., 12]).

    Example:
        >>> register_scale("todi_custom", [0, 1, 3, 6, 7, 8, 11])
    """
    cleaned = _strip_colon(name) if isinstance(name, str) else ""
    if not cleaned:
        raise ValueError(f"Scale name must be a non-empty string, got {name!r}")
    key = cleaned.lower().replace(' ', '_').replace('-', '_')
    if key in _BUILTIN_SCALES:
        raise ValueError(
            f"Cannot overwrite built-in scale {name!r}; built-in scales are {sorted(_BUILTIN_SCALES)}"
        )
    ints = _validate_scale_intervals(intervals)
    _get_custom_scales()[key] = ints


def _scale_intervals_no_octave(
    raw: Sequence[Union[int, float]],
) -> Tuple[List[Union[int, float]], float]:
    """Returns `(intervals_without_period_endpoint, period_semitones)` for a scale's raw intervals."""
    max_iv = float(max(raw)) if raw else 0.0
    period = 12.0 * max(1, math.ceil((max_iv - 1e-9) / 12.0))
    return [iv for iv in raw if iv < period - 1e-9], period


def _is_microtonal_scale(raw: Sequence[Union[int, float]]) -> bool:
    """Returns True if any interval in a scale is fractional (non-12-TET)."""
    return any(abs(float(iv) - round(float(iv))) > 1e-6 for iv in raw)


def degree_shift(
    notes: Union[int, float, str, Sequence[Union[int, float, str]]],
    steps: int,
    scale_name: Union[str, Sequence[Union[int, float]]] = "major",
    root: Union[int, float, str] = "C",
    prefer: str = "sharp",
) -> Union[float, str, List[Union[float, str]]]:
    """Shifts a single note or sequence of notes by `steps` scale degrees within the given scale and root.

    Maintains octave displacement and microtonal offsets. Returns note name strings for
    12-TET scales with string inputs, and uniform `float` MIDI pitches whenever the scale
    contains any fractional (non-12-TET) interval, the input is numeric, or the shifted
    pitch is fractional. Useful for modal transposition and tonal fugue answers.

    Args:
        notes: Note string ('E4'), MIDI number (64.0), or list of notes.
        steps: Number of scale degrees to shift (+ upwards, - downwards).
        scale_name: Built-in/registered scale name (e.g. 'major', 'todi', 'dorian') or an interval sequence starting at 0 (e.g. `[0, 1.5, 3.5, 7]`).
        root: Root note of the scale (e.g. 'E', 'C4', 60).
        prefer: 'sharp' or 'flat' for output note string accidental spelling.

    Examples:
        >>> degree_shift("E4", 2, scale_name="todi", root="E")
        'G4'
        >>> degree_shift(["E4", "F4", "G4"], 1, scale_name="todi", root="E")
        ['F4', 'G4', 'A#4']
    """
    if isinstance(notes, (str, int, float)):
        res = degree_shift([notes], steps, scale_name=scale_name, root=root, prefer=prefer)
        return res[0]

    raw_intervals = _resolve_scale_intervals(scale_name)
    is_microtonal = _is_microtonal_scale(raw_intervals)
    step_intervals, period = _scale_intervals_no_octave(raw_intervals)
    pcs = sorted({float(iv % period) for iv in step_intervals})
    # Root pitch class modulo scale period; if root is a pitch class without an explicit
    # octave (e.g. "D" or default "C") on a multi-octave scale, anchor at the root pitch
    # class at or below the first input note rather than defaulting to octave 4.
    root_midi = note_to_midi(root)
    if period > 12.0 and isinstance(root, str) and not _strip_colon(root)[-1].isdigit() and notes:
        m0 = note_to_midi(notes[0])
        pc12 = root_midi % 12.0
        root_midi = round(m0 - ((m0 - pc12) % 12.0), 10)
    root_pc = root_midi % period
    # Build complete scale MIDI table across full MIDI range (0 to 127)
    n_periods = int(math.ceil(128.0 / period)) + 1
    scale_notes = [
        round((root_pc + period * oct_idx) + iv, 10)
        for oct_idx in range(-1, n_periods)
        for iv in pcs
        if 0.0 <= (root_pc + period * oct_idx) + iv < 128.0
    ]
    if not scale_notes:
        scale_notes = [float(m) for m in range(128)]

    res: List[Union[float, str]] = []
    for n in notes:
        m = note_to_midi(n)
        idx = min(range(len(scale_notes)), key=lambda i: abs(scale_notes[i] - m))
        target_idx = max(0, min(len(scale_notes) - 1, idx + steps))
        shifted_midi = scale_notes[target_idx]

        if is_microtonal or isinstance(n, (int, float)) or abs(shifted_midi - round(shifted_midi)) > 1e-6:
            res.append(float(shifted_midi))
        else:
            res.append(midi_to_note(shifted_midi, prefer=prefer))
    return res


def scale_degree(
    scale_name: Union[str, Sequence[Union[int, float]]],
    degree: int,
    root: Union[int, float, str] = "C",
    octave: Optional[int] = None,
    prefer: str = "sharp",
) -> Union[str, float]:
    """Returns the note name (or float MIDI pitch) for a 1-indexed scale degree (`degree >= 1`: 1=root, 2=second, 8=octave for a 7-note scale, etc.).

    `scale_name` accepts a built-in/registered scale name or an ascending semitone interval
    sequence starting at 0 (e.g. `[0, 1.5, 3.5, 7]`).
    Returns a note name string (`'D4'`) on standard 12-TET scales when `root` is a string,
    and a uniform `float` MIDI pitch across every degree whenever the scale contains any
    fractional (non-12-TET) interval (e.g. `'rast'`, `'bayati'`, `'saba'`, or custom
    microtonal scales) or when `root` is numeric.
    When `octave` is `None` (default), `root` keeps its own octave if present (`'D3'` -> `'D3'`,
    `50.04` -> `50.04`) or defaults to octave 4 for bare pitch-class names (`'D'` -> `'D4'`).
    When `octave` is given explicitly, `root`'s pitch class (preserving fractional cents) is placed in `octave`.
    Raises `ValueError` if `degree < 1`; use `degree_shift()` for relative downward or upward step shifts.

    Examples:
        >>> scale_degree("todi", 2, root="E", octave=4)
        'F4'
        >>> scale_degree([0, 1.5, 3.5, 7], 3, root="C4")
        63.5
    """
    if isinstance(degree, bool) or not isinstance(degree, (int, numbers.Integral)) or degree < 1:
        raise ValueError(
            f"scale_degree degree must be an integer >= 1 (1=root), got {degree!r}; "
            f"use degree_shift() for relative step shifts"
        )
    if octave is not None and (isinstance(octave, bool) or not isinstance(octave, (int, numbers.Integral))):
        raise ValueError(f"scale_degree octave must be an integer or None, got {octave!r}")
    if isinstance(root, str):
        root_clean = _strip_colon(root)
        has_digit = any(ch.isdigit() for ch in root_clean)
        if octave is None:
            root_note: Union[int, float, str] = f"{root_clean}4" if (root_clean and not has_digit) else root
        else:
            oct_i = int(octave)
            root_note = (
                f"{root_clean}{oct_i}"
                if (root_clean and not has_digit)
                else re.sub(r"-?\d+$", str(oct_i), root_clean)
            )
    else:
        if octave is None:
            root_note = root
        else:
            root_midi = note_to_midi(root)
            root_note = round((root_midi % 12.0) + (int(octave) + 1) * 12.0, 10)
    res = degree_shift(root_note, int(degree) - 1, scale_name=scale_name, root=root_note, prefer=prefer)
    assert isinstance(res, (str, float))
    return res


def chord(root: Union[int, float, str], chord_type: str = 'major') -> List[float]:
    """Generates a list of MIDI note numbers for a given chord.

    Shorthands `'M'`, `'M6'`, `'M7'`, `'M9'` are case-sensitive major chords
    (`'m'`, `'m6'`, `'m7'`, `'m9'` are minor); full names like `'major'` and `'minor7'`
    are case-insensitive.

    Example:
        >>> chord("C4", "major")
        [60.0, 64.0, 67.0]
    """
    root_midi = note_to_midi(root)
    raw = _strip_colon(chord_type)
    if raw in CHORD_INTERVALS:
        chord_key = raw
    elif raw.startswith('M') and (len(raw) == 1 or not raw[1].isalpha()):
        # Uppercase 'M' shorthand (e.g. M7b5, M11) not recognized as a major chord
        # Must NOT fold into lowercase 'm' (minor)
        raise ValueError(f"Unknown chord type: {chord_type!r}. Available: {list(CHORD_INTERVALS.keys())}")
    else:
        raw_key = raw.lower()
        chord_key = raw_key if raw_key in CHORD_INTERVALS else raw_key.replace(' ', '_').replace('-', '_')

    if chord_key not in CHORD_INTERVALS:
        raise ValueError(f"Unknown chord type: {chord_type!r}. Available: {list(CHORD_INTERVALS.keys())}")

    return [root_midi + interval for interval in CHORD_INTERVALS[chord_key]]


def scale(
    root: Union[int, float, str],
    scale_type: Union[str, Sequence[Union[int, float]]] = 'major',
    num_octaves: int = 1,
) -> List[float]:
    """Generates a list of MIDI note numbers for a given musical scale.

    `scale_type` accepts a built-in/registered scale name or an ascending semitone interval
    sequence starting at 0 (e.g. `[0, 1.5, 3.5, 7]`).

    Examples:
        >>> scale("C4", "major_pentatonic")
        [60.0, 62.0, 64.0, 67.0, 69.0, 72.0]
        >>> scale("C4", [0, 1.5, 3.5, 7])
        [60.0, 61.5, 63.5, 67.0, 72.0]
    """
    root_midi = note_to_midi(root)
    raw_intervals = _resolve_scale_intervals(scale_type)

    step_intervals, period = _scale_intervals_no_octave(raw_intervals)

    notes = []
    for oct_idx in range(num_octaves):
        oct_offset = oct_idx * period
        for step in step_intervals:
            notes.append(round(root_midi + oct_offset + step, 10))

    # Append the final root note at the top of the scale
    notes.append(round(root_midi + num_octaves * period, 10))
    return notes


def transpose(
    notes: Union[int, float, str, Sequence[Union[int, float, str]]],
    semitones: float,
    prefer: str = "sharp",
) -> Union[float, str, List[Union[float, str]]]:
    """Transposes a single note or list of note names or MIDI numbers by semitones.

    If an element is numeric, or if the transposed pitch is fractional (non-12-EDO),
    returns numeric MIDI float.
    If an element is a string name (e.g. 'C4') and the transposed pitch is an
    integer 12-EDO semitone, returns transposed note name string.
    Accepts either a single note ('F1', 60) or a sequence of notes.

    Examples:
        >>> transpose("F1", 12)
        'F2'
        >>> transpose("A4", 12 / 53)
        69.22641509433963
        >>> transpose(60, 2)
        62.0
        >>> transpose(["C4", "E4", "G4"], 2)
        ['D4', 'F#4', 'A4']
        >>> transpose([60, 64, 67], 2)
        [62.0, 66.0, 69.0]
    """
    if isinstance(notes, (str, int, float)):
        return transpose([notes], semitones, prefer=prefer)[0]

    res: List[Union[float, str]] = []
    for n in notes:
        m = note_to_midi(n) + semitones
        if isinstance(n, (int, float)) or abs(m - round(m)) > 1e-6:
            res.append(float(m))
        else:
            res.append(midi_to_note(m, prefer=prefer))
    return res


def invert(
    notes: Union[int, float, str, Sequence[Union[int, float, str]]],
    axis: Union[int, float, str] = "C4",
) -> Union[float, str, List[Union[float, str]]]:
    """Inverts pitch contour around an axis pitch.

    Preserves numeric vs string note type representation (returning a numeric
    MIDI float when the inverted pitch is fractional / non-12-EDO).
    Accepts either a single note ('C4', 60) or a sequence of notes.

    Examples:
        >>> invert("C4", axis="C4")
        'C4'
        >>> invert(["C4", "E4", "G4"], axis="C4")
        ['C4', 'G#3', 'F3']
        >>> invert([60, 64, 67], axis=60)
        [60.0, 56.0, 53.0]
    """
    if isinstance(notes, (str, int, float)):
        return invert([notes], axis=axis)[0]

    axis_midi = note_to_midi(axis)
    res: List[Union[float, str]] = []
    for n in notes:
        m = 2.0 * axis_midi - note_to_midi(n)
        if isinstance(n, (int, float)) or abs(m - round(m)) > 1e-6:
            res.append(float(m))
        else:
            res.append(midi_to_note(m))
    return res


def retrograde(notes: Union[int, float, str, Sequence[Any]]) -> Union[Any, List[Any]]:
    """Reverses the temporal sequence of notes.

    Accepts either a single note or a sequence of notes.

    Examples:
        >>> retrograde(["C4", "D4", "E4"])
        ['E4', 'D4', 'C4']
    """
    if isinstance(notes, (str, int, float)):
        return notes
    return list(reversed(notes))


class ToneRow:
    """Represents a 12-tone serial row and generates the dodecaphonic permutation matrix.

    Supports prime ($P_n$), inversion ($I_n$), retrograde ($R_n$), and retrograde-inversion ($RI_n$)
    transformations, hexachord partitioning, and complete 12x12 matrix generation.

    Args:
        notes: Sequence of notes (pitch names e.g. 'C4', MIDI numbers, or pitch classes).

    Examples:
        >>> row = ToneRow(["C4", "B3", "G3", "Ab3", "Eb4", "D4", "F#4", "F4", "A3", "Bb3", "E4", "C#4"])
        >>> row.P(0)       # Prime row
        >>> row.I(5)       # Inversion transposed +5 semitones
        >>> row.R(0)       # Retrograde
        >>> row.RI(7)      # Retrograde-inversion transposed +7
        >>> row.hexachord(1)  # First 6 pitches
        >>> row.hexachord(2)  # Last 6 pitches
        >>> matrix = row.matrix  # 12x12 matrix array
    """

    def __init__(self, notes: Sequence[Union[int, float, str]]):
        self._prime: List[Union[float, str]] = list(notes)
        if not self._prime:
            raise ValueError("ToneRow requires at least one note.")

    def P(self, n: float = 0) -> List[Union[float, str]]:
        """Prime form transposed by `n` semitones ($P_n$)."""
        return transpose(self._prime, n) if n != 0 else list(self._prime)

    def R(self, n: float = 0) -> List[Union[float, str]]:
        """Retrograde form transposed by `n` semitones ($R_n$)."""
        return retrograde(self.P(n))

    def I(self, n: float = 0) -> List[Union[float, str]]:
        """Inversion form transposed by `n` semitones ($I_n$).

        Inversion is calculated around the first note ($P_0[0]$), then transposed by `n` semitones.
        """
        inv = invert(self._prime, axis=self._prime[0])
        return transpose(inv, n) if n != 0 else inv

    def RI(self, n: float = 0) -> List[Union[float, str]]:
        """Retrograde-inversion form transposed by `n` semitones ($RI_n$)."""
        return retrograde(self.I(n))

    def hexachord(self, part: int = 1, form: str = "P", n: float = 0) -> List[Union[float, str]]:
        """Returns the first (part=1) or second (part=2) hexachord of the row form."""
        f = _strip_colon(form).upper()
        if f == "P":
            row = self.P(n)
        elif f == "I":
            row = self.I(n)
        elif f == "R":
            row = self.R(n)
        elif f == "RI":
            row = self.RI(n)
        else:
            raise ValueError(f"Unknown form '{form}'; choose 'P', 'I', 'R', or 'RI'.")

        if len(row) != 12:
            raise ValueError(f"Hexachord partition requires a 12-note row, got {len(row)} notes.")
        if part == 1:
            return row[:6]
        elif part == 2:
            return row[6:]
        else:
            raise ValueError(f"Hexachord part must be 1 or 2, got {part}")

    @property
    def matrix(self) -> List[List[Union[float, str]]]:
        """The 12x12 dodecaphonic permutation matrix.

        Row 0 is P_0. Column 0 is I_0 (top to bottom).
        Each row `r` is the prime form starting on note `I_0[r]`.
        """
        p0 = self.P(0)
        i0 = self.I(0)
        p0_start = note_to_midi(p0[0])
        mat: List[List[Union[float, str]]] = []
        for note in i0:
            trans = note_to_midi(note) - p0_start
            mat.append(self.P(trans))
        return mat

    def pitch_classes(self, form: str = "P", n: float = 0) -> List[int]:
        """Returns pitch class integers (0-11) for the given row form."""
        f = _strip_colon(form).upper()
        if f == "P":
            notes = self.P(n)
        elif f == "I":
            notes = self.I(n)
        elif f == "R":
            notes = self.R(n)
        elif f == "RI":
            notes = self.RI(n)
        else:
            raise ValueError(f"Unknown form '{form}'; choose 'P', 'I', 'R', or 'RI'.")
        return [int(round(note_to_midi(p))) % 12 for p in notes]

    @property
    def matrix_pitch_classes(self) -> List[List[int]]:
        """12x12 matrix of pitch class integers (0-11)."""
        return [[int(round(note_to_midi(p))) % 12 for p in row] for row in self.matrix]

    def __len__(self) -> int:
        return len(self._prime)

    def __getitem__(self, idx: int) -> Union[float, str]:
        return self._prime[idx]

    def __iter__(self):
        return iter(self._prime)

    def __repr__(self) -> str:
        return f"ToneRow({self._prime!r})"


