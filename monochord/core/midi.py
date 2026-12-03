"""Pure-Python Standard MIDI File (SMF) parser, player, and exporter.

Supports:
- SMF Format 0 (single track), Format 1 (simultaneous tracks), and Format 2
- Variable-length quantity decoding and encoding
- Running status byte handling
- Tempo map parsing (Set Tempo 0x51), Time Signature (0x58), and Track Name (0x03)
- Note On / Note Off tracking into timed MidiNote objects (in beats and seconds)
- Scheduling notes into Monochord's virtual clock and backend via `play_midi()`
- Exporting note sequences to standard .mid files via `write_midi()`
- Zero external dependencies (standard library struct and io only)
"""

import io
import math
import numbers
import os
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from monochord.core.notes import midi_to_note, note_to_midi


MELODIC_CHANNELS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15)
DRUM_CHANNEL: int = 9
BEND_CENTER: int = 8192
BEND_RANGE_CENTS: float = 200.0
MIN_MIDI_BEND_RANGE: int = 1
MAX_MIDI_BEND_RANGE: int = 96


def _validate_midi_bend_range(midi_bend_range: Any) -> int:
    """Validates `midi_bend_range` as an integer in 1..96 semitones."""
    if isinstance(midi_bend_range, bool) or not isinstance(midi_bend_range, numbers.Integral):
        raise TypeError(
            f"midi_bend_range must be an integer in {MIN_MIDI_BEND_RANGE}..{MAX_MIDI_BEND_RANGE} semitones, "
            f"got {type(midi_bend_range).__name__}: {midi_bend_range!r}"
        )
    val = int(midi_bend_range)
    if val < MIN_MIDI_BEND_RANGE or val > MAX_MIDI_BEND_RANGE:
        raise ValueError(
            f"midi_bend_range must be in {MIN_MIDI_BEND_RANGE}..{MAX_MIDI_BEND_RANGE} semitones, "
            f"got {midi_bend_range!r}"
        )
    return val

CC_NAMES: Dict[int, str] = {
    1: "modulation",
    2: "breath",
    5: "portamento_time",
    7: "volume",
    10: "pan",
    11: "expression",
    64: "sustain",
    65: "portamento",
    66: "sostenuto",
    67: "soft_pedal",
    68: "legato",
    71: "resonance",
    74: "cutoff",
    84: "portamento_control",
    91: "reverb",
    93: "chorus",
    120: "all_sound_off",
    121: "reset_all_controllers",
    123: "all_notes_off",
}


def cc_name(controller: int) -> str:
    """Returns the descriptive name for a MIDI CC number, or 'CC<num>' if unnamed."""
    return CC_NAMES.get(controller, f"CC{controller}")


def _filter_rpn_pitch_bend_cc(cc_events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Filters out RPN 00 00 (Pitch Bend Sensitivity) CC message sequences (`CC101=0`, `CC100=0`, `CC6`, `CC38`, and RPN null `101=127`, `100=127`)."""
    if not cc_events:
        return cc_events
    rpn_indices: set = set()
    state_by_ch: Dict[int, Dict[str, Any]] = {}
    for idx, ev in enumerate(cc_events):
        ctrl = ev.get("controller")
        val = ev.get("value")
        if ctrl not in (6, 38, 98, 99, 100, 101) or val is None:
            continue
        ch = int(ev.get("channel", 0))
        st = state_by_ch.setdefault(
            ch,
            {"msb": None, "lsb": None, "select_idxs": [], "null_idxs": [], "active": False, "has_data": False},
        )
        v_int = int(val)
        if ctrl == 101:
            if v_int == 0:
                if st["active"] and st["has_data"]:
                    rpn_indices.update(st["select_idxs"])
                    rpn_indices.update(st["null_idxs"])
                    st["select_idxs"] = []
                    st["null_idxs"] = []
                    st["has_data"] = False
                st["msb"] = 0
                st["select_idxs"].append(idx)
                st["active"] = (st["msb"] == 0 and st["lsb"] == 0)
            elif v_int == 127 and (st["active"] or st["msb"] == 0):
                st["msb"] = 127
                st["null_idxs"].append(idx)
                if st["lsb"] == 127:
                    if st["has_data"]:
                        rpn_indices.update(st["select_idxs"])
                        rpn_indices.update(st["null_idxs"])
                    st["select_idxs"] = []
                    st["null_idxs"] = []
                    st["active"] = False
                    st["has_data"] = False
            else:
                if st["active"] and st["has_data"]:
                    rpn_indices.update(st["select_idxs"])
                    rpn_indices.update(st["null_idxs"])
                st["msb"] = v_int
                st["select_idxs"] = []
                st["null_idxs"] = []
                st["active"] = False
                st["has_data"] = False
        elif ctrl == 100:
            if v_int == 0:
                if st["active"] and st["has_data"]:
                    rpn_indices.update(st["select_idxs"])
                    rpn_indices.update(st["null_idxs"])
                    st["select_idxs"] = []
                    st["null_idxs"] = []
                    st["has_data"] = False
                st["lsb"] = 0
                st["select_idxs"].append(idx)
                st["active"] = (st["msb"] == 0 and st["lsb"] == 0)
            elif v_int == 127 and (st["active"] or st["lsb"] == 0):
                st["lsb"] = 127
                st["null_idxs"].append(idx)
                if st["msb"] == 127:
                    if st["has_data"]:
                        rpn_indices.update(st["select_idxs"])
                        rpn_indices.update(st["null_idxs"])
                    st["select_idxs"] = []
                    st["null_idxs"] = []
                    st["active"] = False
                    st["has_data"] = False
            else:
                if st["active"] and st["has_data"]:
                    rpn_indices.update(st["select_idxs"])
                    rpn_indices.update(st["null_idxs"])
                st["lsb"] = v_int
                st["select_idxs"] = []
                st["null_idxs"] = []
                st["active"] = False
                st["has_data"] = False
        elif ctrl in (98, 99):
            if st["active"] and st["has_data"]:
                rpn_indices.update(st["select_idxs"])
                rpn_indices.update(st["null_idxs"])
            st["msb"] = None
            st["lsb"] = None
            st["select_idxs"] = []
            st["null_idxs"] = []
            st["active"] = False
            st["has_data"] = False
        elif ctrl in (6, 38) and st["active"]:
            st["has_data"] = True
            rpn_indices.add(idx)
            rpn_indices.update(st["select_idxs"])

    for st in state_by_ch.values():
        if st["has_data"]:
            rpn_indices.update(st["select_idxs"])
            rpn_indices.update(st["null_idxs"])

    if not rpn_indices:
        return cc_events
    return [ev for i, ev in enumerate(cc_events) if i not in rpn_indices]


def summarize_midi_cc(
    source: Any,
    status: Optional[str] = None,
    track: Optional[Union[int, str]] = None,
    channel: Optional[int] = None,
    pedal: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Summarizes Control Change (CC) events from a MidiFile, MidiTrack, or event sequence.

    Args:
        source: MidiFile, MidiTrack, or sequence of event dicts.
        status: Optional explicit status label override (e.g. "ignored").
        track: Optional track index or name filter when source is MidiFile.
        channel: Optional channel filter (0-15).
        pedal: Optional override for whether CC64 sustain pedal was applied.

    Returns:
        List of structured dicts:
            [{"controller": 64, "name": "sustain", "events": 212, "status": "applied", "notes_extended": 37}, ...]
        sorted by controller number.
    """
    cc_events: List[Dict[str, Any]] = []
    target_notes: List["MidiNote"] = []
    if pedal is not None:
        pedal_applied = bool(pedal)
    elif isinstance(source, (MidiFile, MidiTrack)):
        pedal_applied = bool(getattr(source, "pedal_applied", False))
    else:
        pedal_applied = False

    if isinstance(source, MidiFile):
        if track is not None:
            try:
                target_tracks = [source.get_track(track)]
            except (KeyError, IndexError):
                target_tracks = []
        else:
            target_tracks = source.tracks
        for trk in target_tracks:
            trk_ccs = [
                ev for ev in trk.events
                if ev.get("type") == "cc" and (channel is None or ev.get("channel") == channel)
            ]
            cc_events.extend(_filter_rpn_pitch_bend_cc(trk_ccs))
            for n in trk.notes:
                if channel is None or n.channel == channel:
                    target_notes.append(n)
    elif isinstance(source, MidiTrack):
        trk_ccs = [
            ev for ev in source.events
            if ev.get("type") == "cc" and (channel is None or ev.get("channel") == channel)
        ]
        cc_events.extend(_filter_rpn_pitch_bend_cc(trk_ccs))
        for n in source.notes:
            if channel is None or n.channel == channel:
                target_notes.append(n)
    elif isinstance(source, (list, tuple)):
        raw_ccs = [
            ev for ev in source
            if isinstance(ev, dict) and ev.get("type") == "cc" and (channel is None or ev.get("channel") == channel)
        ]
        cc_events.extend(_filter_rpn_pitch_bend_cc(raw_ccs))

    counts: Dict[int, int] = {}
    for ev in cc_events:
        ctrl = ev.get("controller")
        if ctrl is not None:
            counts[ctrl] = counts.get(ctrl, 0) + 1

    extended_count = sum(
        1 for n in target_notes if getattr(n, "_could_pedal_extend", getattr(n, "_pedal_extended", False))
    )

    summary: List[Dict[str, Any]] = []
    for ctrl in sorted(counts.keys()):
        name = cc_name(ctrl)
        if ctrl == 64 and pedal_applied and status is None:
            summary.append({
                "controller": ctrl,
                "name": name,
                "events": counts[ctrl],
                "status": "applied",
                "notes_extended": extended_count,
            })
        else:
            summary.append({
                "controller": ctrl,
                "name": name,
                "events": counts[ctrl],
                "status": status or "ignored",
            })
    return summary


def format_cc_summary(summaries: List[Dict[str, Any]]) -> str:
    """Formats structured CC summary dicts into a human-readable string.

    Example:
        >>> format_cc_summary([{"controller": 64, "name": "sustain", "events": 212, "status": "applied", "notes_extended": 37}])
        'CC64 sustain: 212 events applied, 37 notes extended'
    """
    parts: List[str] = []
    for item in summaries:
        ctrl = item["controller"]
        name = item.get("name", "")
        if name and name != f"CC{ctrl}":
            label = f"CC{ctrl} {name}"
        else:
            label = f"CC{ctrl}"
        count = item.get("events", 0)
        status = item.get("status", "ignored")
        if status == "applied" and "notes_extended" in item:
            parts.append(f"{label}: {count} events applied, {item['notes_extended']} notes extended")
        else:
            parts.append(f"{label}: {count} events, {status}")
    return "; ".join(parts)


def _note_number(note: Any) -> int:
    """MIDI note number from an int, float or note name ("C4", "Eb3")."""
    return int(round(note_to_midi(note)))


def _cents_to_pitch_bend(cents: float, bend_range_cents: float = BEND_RANGE_CENTS) -> int:
    """Converts a pitch offset in cents to a 14-bit MIDI pitch bend value (0..16383, center 8192)."""
    if abs(cents) < 0.5:
        return BEND_CENTER
    val = int(round(BEND_CENTER + (float(cents) / bend_range_cents) * BEND_CENTER))
    return max(0, min(16383, val))


def _pitch_bend_to_cents(bend_val: int, bend_range_cents: float = BEND_RANGE_CENTS) -> float:
    """Converts a 14-bit MIDI pitch bend value (0..16383, center 8192) to cents."""
    if bend_val == BEND_CENTER:
        return 0.0
    return ((int(bend_val) - BEND_CENTER) / float(BEND_CENTER)) * bend_range_cents


def _encode_pitch_bend(channel: int, bend_val: int) -> bytes:
    """Encodes a 14-bit MIDI Pitch Bend message (0xE0 | channel, LSB, MSB)."""
    bend_val = max(0, min(16383, int(bend_val)))
    lsb = bend_val & 0x7F
    msb = (bend_val >> 7) & 0x7F
    return bytes([0xE0 | (int(channel) & 0x0F), lsb, msb])


def _encode_pitch_bend_range_rpn(channel: int, semitones: int = 2, cents: int = 0) -> List[bytes]:
    """Encodes MIDI RPN 00 00 (Pitch Bend Sensitivity) CC messages for a channel."""
    status = 0xB0 | (int(channel) & 0x0F)
    return [
        bytes([status, 101, 0]),
        bytes([status, 100, 0]),
        bytes([status, 6, max(0, min(127, int(semitones)))]),
        bytes([status, 38, max(0, min(127, int(cents)))]),
        bytes([status, 101, 127]),
        bytes([status, 100, 127]),
    ]


@dataclass
class MidiNote:
    """A timed MIDI note event with pitch, duration, velocity, and microtonal pitch bend."""

    note: int
    start_beat: float
    duration_beats: float
    start_time: float = 0.0
    duration: float = 0.0
    velocity: int = 64
    channel: int = 0
    track: int = 0
    note_name: str = ""
    pitch_bend_cents: float = 0.0
    pitch_bend_env: Tuple[Tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.note, str):
            val = note_to_midi(self.note)
            if isinstance(val, float) and not val.is_integer():
                self.note = val  # type: ignore[assignment]
            else:
                self.note = int(round(val))
        if isinstance(self.note, float) and not isinstance(self.note, bool):
            nearest = int(round(self.note))
            frac_cents = (self.note - nearest) * 100.0
            if abs(frac_cents) >= 1e-6:
                self.pitch_bend_cents = round(float(self.pitch_bend_cents) + frac_cents, 4)
            self.note = nearest
        else:
            self.note = int(self.note)
        self.pitch_bend_cents = float(self.pitch_bend_cents)
        if self.pitch_bend_env:
            self.pitch_bend_env = tuple((float(b), float(c)) for b, c in self.pitch_bend_env)
        else:
            self.pitch_bend_env = ()
        if not self.note_name:
            self.note_name = midi_to_note(self.note)

    @property
    def pitch(self) -> float:
        """Exact fractional MIDI pitch including pitch bend."""
        return float(self.note) + (self.pitch_bend_cents / 100.0)


@dataclass
class MidiTrack:
    """A single MIDI track containing parsed notes and metadata."""

    index: int = 0
    name: str = ""
    notes: List[MidiNote] = field(default_factory=list)
    events: List[Dict[str, Any]] = field(default_factory=list)
    channels: List[int] = field(default_factory=list)
    pedal_applied: bool = False
    cc64_events: int = 0
    pedal_extended_notes: int = 0
    duration_beats: float = 0.0
    duration_seconds: float = 0.0

    def __iter__(self):
        """Iterates over notes in this track."""
        return iter(self.notes)

    def __len__(self) -> int:
        """Returns the number of notes in this track."""
        return len(self.notes)


@dataclass
class MidiFile:
    """Parsed Standard MIDI File representation."""

    filepath: Optional[str]
    format: int
    division: int
    tracks: List[MidiTrack]
    tempo_map: List[Tuple[float, float]]  # (beat, bpm)
    initial_bpm: float
    time_signature: Tuple[int, int]
    duration_beats: float
    duration_seconds: float
    notes: List[MidiNote]
    channels: List[int]
    note_range: Tuple[int, int]
    time_signature_map: List[Tuple[float, Tuple[int, int]]] = field(default_factory=list)
    pedal_applied: bool = False
    cc64_events: int = 0
    pedal_extended_notes: int = 0

    def __iter__(self):
        """Iterates over all parsed notes across tracks."""
        return iter(self.notes)

    def __len__(self) -> int:
        """Returns the total number of parsed notes in the file."""
        return len(self.notes)

    def get_track(self, name_or_index: Union[int, str]) -> MidiTrack:
        """Looks up a track by integer index or case-insensitive name."""
        if isinstance(name_or_index, int):
            if 0 <= name_or_index < len(self.tracks):
                return self.tracks[name_or_index]
            raise IndexError(f"Track index {name_or_index} out of range (0..{len(self.tracks)-1})")
        target = str(name_or_index).strip().lower()
        for t in self.tracks:
            if t.name.strip().lower() == target:
                return t
        available = [t.name for t in self.tracks]
        raise KeyError(
            f"Track with name '{name_or_index}' not found in MIDI file; available tracks: {available}"
        )


def _read_vlq(data: bytes, offset: int) -> Tuple[int, int]:
    """Reads a variable-length quantity from data starting at offset."""
    val = 0
    while offset < len(data):
        b = data[offset]
        offset += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            break
    return val, offset


def _encode_vlq(val: int) -> bytes:
    """Encodes an integer into standard MIDI variable-length quantity bytes."""
    val = max(0, int(val))
    out = [val & 0x7F]
    val >>= 7
    while val > 0:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    return bytes(reversed(out))


def _tick_to_seconds(tick: int, tempo_map: List[Tuple[int, float]], division: int) -> float:
    """Converts a tick offset to elapsed seconds using the tempo map."""
    if not tempo_map:
        # Default 120 BPM -> 0.5s per beat
        return (tick / float(division)) * 0.5

    elapsed = 0.0
    for i in range(len(tempo_map)):
        cur_tick, cur_bpm = tempo_map[i]
        next_tick = tempo_map[i + 1][0] if i + 1 < len(tempo_map) else tick
        if tick < cur_tick:
            break
        segment_ticks = min(tick, next_tick) - cur_tick
        seconds_per_tick = (60.0 / cur_bpm) / float(division)
        elapsed += segment_ticks * seconds_per_tick
        if tick <= next_tick:
            break
    return elapsed


def _compute_pedalled_end_tick(
    e_tick: int,
    ch_events: List[Tuple[int, int]],
    end_tick_limit: int,
) -> int:
    """Computes the extended end tick for a note whose key-up occurs at `e_tick`.

    Applies the standard CC64 sustain pedal rule: a note whose key-up (`e_tick`)
    falls while CC64 >= 64 on its channel is held until the next pedal-up (CC64 < 64),
    or until `end_tick_limit` (end of track) if the pedal remains down.
    """
    if not ch_events:
        return e_tick

    state_before = False
    at_e_tick: List[int] = []
    for t, v in ch_events:
        if t < e_tick:
            state_before = (v >= 64)
        elif t == e_tick:
            at_e_tick.append(v)
        else:
            break

    pedal_down_at_keyup = state_before and not any(v < 64 for v in at_e_tick)

    if not pedal_down_at_keyup:
        return e_tick

    for t, v in ch_events:
        if t > e_tick and v < 64:
            return t

    return max(e_tick, end_tick_limit)


def _read_midi_impl(
    source: Union[str, bytes],
    pedal: bool = True,
    record_info: bool = True,
) -> MidiFile:
    """Internal implementation of `read_midi`."""
    if not isinstance(pedal, bool):
        raise TypeError(f"pedal must be a boolean (True or False), got {pedal!r}")

    filepath: Optional[str] = None
    if isinstance(source, (str, os.PathLike)):
        hit = _lookup_dry_run_midi(source)
        if hit is not None:
            filepath, raw = hit
        else:
            filepath = os.path.abspath(source)
            with open(filepath, "rb") as f:
                raw = f.read()
    else:
        raw = source

    if len(raw) < 14:
        raise ValueError("Invalid MIDI file: data too short for header")

    if raw[:4] != b"MThd":
        raise ValueError(f"Invalid MIDI header chunk: expected b'MThd', got {raw[:4]!r}")

    header_len = struct.unpack(">I", raw[4:8])[0]
    if header_len < 6:
        raise ValueError(f"Invalid MThd length: {header_len}")

    fmt, n_tracks, division = struct.unpack(">HHh", raw[8:14])
    if division <= 0:
        raise ValueError(
            f"SMPTE-division or non-positive division ({division}) not supported in MIDI header. "
            f"Only positive ticks-per-beat division is supported."
        )

    offset = 8 + header_len

    # First pass: gather tempo changes across all tracks so note timestamps are accurate
    tempo_changes: List[Tuple[int, float]] = []
    time_signatures: List[Tuple[int, Tuple[int, int]]] = []
    track_chunks: List[Tuple[int, bytes]] = []
    global_cc64_by_ch: Dict[int, List[Tuple[int, int]]] = {}
    first_pass_cc64: List[Dict[int, List[Tuple[int, int]]]] = []
    global_bend_range_by_ch: Dict[int, List[Tuple[int, float]]] = {}
    global_end_tick: int = 0

    for t_idx in range(n_tracks):
        if offset + 8 > len(raw):
            break
        chunk_id = raw[offset : offset + 4]
        chunk_len = struct.unpack(">I", raw[offset + 4 : offset + 8])[0]
        track_data = raw[offset + 8 : offset + 8 + chunk_len]
        offset += 8 + chunk_len
        if chunk_id != b"MTrk":
            continue
        track_chunks.append((t_idx, track_data))

        # Quick scan for tempo, time signature, global CC64, and RPN 0,0 fallback
        pos = 0
        curr_tick = 0
        last_status = None
        trk_cc64: Dict[int, List[Tuple[int, int]]] = {}
        fp_rpn_msb: Dict[int, int] = {}
        fp_rpn_lsb: Dict[int, int] = {}
        fp_bend_semi: Dict[int, int] = {}
        fp_bend_cents: Dict[int, int] = {}
        while pos < len(track_data):
            delta, pos = _read_vlq(track_data, pos)
            curr_tick += delta
            if pos >= len(track_data):
                break
            b = track_data[pos]
            if b >= 0x80:
                status = b
                pos += 1
                if status < 0xF0:
                    last_status = status
                else:
                    last_status = None
            else:
                status = last_status
                if status is None:
                    break

            if status == 0xFF:  # Meta event
                if pos >= len(track_data):
                    break
                meta_type = track_data[pos]
                pos += 1
                meta_len, pos = _read_vlq(track_data, pos)
                meta_payload = track_data[pos : pos + meta_len]
                pos += meta_len

                if meta_type == 0x51 and len(meta_payload) == 3:  # Set Tempo
                    us_per_beat = (meta_payload[0] << 16) | (meta_payload[1] << 8) | meta_payload[2]
                    bpm = round(60000000.0 / us_per_beat, 2) if us_per_beat > 0 else 120.0
                    tempo_changes.append((curr_tick, bpm))
                elif meta_type == 0x58 and len(meta_payload) >= 2:  # Time signature
                    num = meta_payload[0]
                    den = 2 ** meta_payload[1]
                    time_signatures.append((curr_tick, (num, den)))
                elif meta_type == 0x2F:  # End of track
                    break
            elif status in (0xF0, 0xF7):  # SysEx
                sysex_len, pos = _read_vlq(track_data, pos)
                pos += sysex_len
            else:
                msg_type = status & 0xF0
                if msg_type == 0xB0 and pos + 1 < len(track_data):
                    ch = status & 0x0F
                    ctrl = track_data[pos] & 0x7F
                    val = track_data[pos + 1] & 0x7F
                    if ctrl == 64:
                        trk_cc64.setdefault(ch, []).append((curr_tick, val))
                    elif ctrl == 101:
                        fp_rpn_msb[ch] = val
                    elif ctrl == 100:
                        fp_rpn_lsb[ch] = val
                    elif ctrl in (98, 99):
                        fp_rpn_msb[ch] = 127
                        fp_rpn_lsb[ch] = 127
                    elif ctrl == 6 and fp_rpn_msb.get(ch) == 0 and fp_rpn_lsb.get(ch) == 0:
                        fp_bend_semi[ch] = val
                        fp_bend_cents[ch] = 0
                        global_bend_range_by_ch.setdefault(ch, []).append(
                            (curr_tick, float(val) * 100.0)
                        )
                    elif ctrl == 38 and fp_rpn_msb.get(ch) == 0 and fp_rpn_lsb.get(ch) == 0:
                        fp_bend_cents[ch] = val
                        global_bend_range_by_ch.setdefault(ch, []).append(
                            (curr_tick, float(fp_bend_semi.get(ch, 2)) * 100.0 + float(val))
                        )
                length = 1 if msg_type in (0xC0, 0xD0) else 2
                pos += length

        global_end_tick = max(global_end_tick, curr_tick)
        first_pass_cc64.append(trk_cc64)

    for ch in global_bend_range_by_ch:
        global_bend_range_by_ch[ch].sort(key=lambda item: item[0])

    all_cc64_channels = {ch for trk_map in first_pass_cc64 for ch in trk_map}
    for ch in all_cc64_channels:
        active_lists = [
            trk_map[ch]
            for trk_map in first_pass_cc64
            if ch in trk_map and any(v >= 64 for _, v in trk_map[ch])
        ]
        source_lists = active_lists if active_lists else [trk_map[ch] for trk_map in first_pass_cc64 if ch in trk_map]
        combined: List[Tuple[int, int]] = []
        for lst in source_lists:
            combined.extend(lst)
        combined.sort(key=lambda item: item[0])
        global_cc64_by_ch[ch] = combined

    # Sort tempo changes chronologically and deduplicate same-tick events (last wins)
    tempo_changes.sort(key=lambda x: x[0])
    dedup_tempo: List[Tuple[int, float]] = []
    for tick_val, bpm_val in tempo_changes:
        if dedup_tempo and dedup_tempo[-1][0] == tick_val:
            dedup_tempo[-1] = (tick_val, bpm_val)
        else:
            dedup_tempo.append((tick_val, bpm_val))
    if not dedup_tempo or dedup_tempo[0][0] > 0:
        initial_bpm = 120.0
        dedup_tempo.insert(0, (0, 120.0))
    else:
        initial_bpm = dedup_tempo[0][1]
    tempo_changes = dedup_tempo

    time_signatures.sort(key=lambda x: x[0])
    dedup_ts: List[Tuple[int, Tuple[int, int]]] = []
    for tick_val, ts_val in time_signatures:
        if dedup_ts and dedup_ts[-1][0] == tick_val:
            dedup_ts[-1] = (tick_val, ts_val)
        elif not dedup_ts or dedup_ts[-1][1] != ts_val:
            dedup_ts.append((tick_val, ts_val))
    if not dedup_ts or dedup_ts[0][0] > 0:
        initial_ts = dedup_ts[0][1] if dedup_ts else (4, 4)
        dedup_ts.insert(0, (0, initial_ts))
    else:
        initial_ts = dedup_ts[0][1]

    time_sig = initial_ts
    time_signature_map_beats: List[Tuple[float, Tuple[int, int]]] = [
        (tick / float(division), ts_val) for tick, ts_val in dedup_ts
    ]

    # Second pass: parse notes and events for each track
    parsed_tracks: List[MidiTrack] = []
    all_notes: List[MidiNote] = []
    total_cc64_events = 0
    total_pedal_extended = 0

    for t_idx, track_data in track_chunks:
        track_name = f"Track {t_idx + 1}"
        track_notes: List[MidiNote] = []
        raw_track_notes: List[Tuple[int, int, int, int, int, float, int, List[Tuple[int, int, float]]]] = []
        track_events: List[Dict[str, Any]] = []
        track_channels: set = set()

        channel_bend: Dict[int, int] = {}  # channel -> current 14-bit pitch bend (default 8192)
        rpn_msb: Dict[int, int] = {}
        rpn_lsb: Dict[int, int] = {}
        ch_bend_semi: Dict[int, int] = {}
        ch_bend_cents: Dict[int, int] = {}
        channel_bend_range: Dict[int, float] = {}
        open_notes: Dict[Tuple[int, int], List[List[Any]]] = {}  # (channel, note) -> [[start_tick, velocity, bend_val, bend_range, bend_pts], ...]

        def _active_bend_range(ch: int, tick: int) -> float:
            if ch in channel_bend_range:
                return channel_bend_range[ch]
            g_list = global_bend_range_by_ch.get(ch)
            if g_list:
                rng = BEND_RANGE_CENTS
                for g_tick, g_rng in g_list:
                    if g_tick <= tick:
                        rng = g_rng
                    else:
                        break
                return rng
            return BEND_RANGE_CENTS

        def _close_note(
            ch: int,
            n_num: int,
            s_tick: int,
            s_vel: int,
            s_bend: int,
            s_range: float,
            e_tick: int,
            bend_pts: List[Tuple[int, int, float]],
        ) -> None:
            raw_track_notes.append(
                (ch, n_num, s_tick, s_vel, s_bend, s_range, max(s_tick + 1, e_tick), list(bend_pts))
            )

        pos = 0
        curr_tick = 0
        last_status = None

        while pos < len(track_data):
            delta, pos = _read_vlq(track_data, pos)
            curr_tick += delta
            if pos >= len(track_data):
                break
            b = track_data[pos]
            if b >= 0x80:
                status = b
                pos += 1
                if status < 0xF0:
                    last_status = status
                else:
                    last_status = None
            else:
                status = last_status
                if status is None:
                    break

            if status == 0xFF:  # Meta
                if pos >= len(track_data):
                    break
                meta_type = track_data[pos]
                pos += 1
                meta_len, pos = _read_vlq(track_data, pos)
                meta_payload = track_data[pos : pos + meta_len]
                pos += meta_len

                if meta_type == 0x03:  # Track name
                    try:
                        track_name = meta_payload.decode("utf-8", errors="replace").strip()
                    except Exception:
                        pass
                track_events.append({"tick": curr_tick, "type": "meta", "meta_type": meta_type, "data": meta_payload})
                if meta_type == 0x2F:  # End of track
                    break

            elif status in (0xF0, 0xF7):
                sysex_len, pos = _read_vlq(track_data, pos)
                pos += sysex_len
            else:
                msg_type = status & 0xF0
                channel = status & 0x0F
                track_channels.add(channel)

                if msg_type == 0x90:  # Note On
                    note_num = track_data[pos]
                    vel = track_data[pos + 1]
                    pos += 2
                    key = (channel, note_num)
                    if vel > 0:
                        if key not in open_notes:
                            open_notes[key] = []
                        open_notes[key].append([
                            curr_tick,
                            vel,
                            channel_bend.get(channel, BEND_CENTER),
                            _active_bend_range(channel, curr_tick),
                            [],
                        ])
                    else:
                        # Note On with velocity 0 is Note Off
                        if key in open_notes and open_notes[key]:
                            s_tick, s_vel, s_bend, s_range, bend_pts = open_notes[key].pop(0)
                            _close_note(channel, note_num, s_tick, s_vel, s_bend, s_range, curr_tick, bend_pts)

                elif msg_type == 0x80:  # Note Off
                    note_num = track_data[pos]
                    vel = track_data[pos + 1]
                    pos += 2
                    key = (channel, note_num)
                    if key in open_notes and open_notes[key]:
                        s_tick, s_vel, s_bend, s_range, bend_pts = open_notes[key].pop(0)
                        _close_note(channel, note_num, s_tick, s_vel, s_bend, s_range, curr_tick, bend_pts)

                elif msg_type == 0xE0:  # Pitch Bend
                    lsb = track_data[pos]
                    msb = track_data[pos + 1]
                    pos += 2
                    bend_val = ((msb & 0x7F) << 7) | (lsb & 0x7F)
                    curr_range = _active_bend_range(channel, curr_tick)
                    channel_bend[channel] = bend_val
                    track_events.append({"tick": curr_tick, "type": "pitch_bend", "channel": channel, "value": bend_val})
                    for (open_ch, _), n_list in open_notes.items():
                        if open_ch == channel:
                            for entry in n_list:
                                if entry[0] == curr_tick and not entry[4]:
                                    entry[2] = bend_val
                                    entry[3] = curr_range
                                elif curr_tick > entry[0]:
                                    entry[4].append((curr_tick, bend_val, curr_range))

                elif msg_type == 0xB0:  # Control Change
                    if pos + 1 >= len(track_data):
                        break
                    controller = track_data[pos] & 0x7F
                    value = track_data[pos + 1] & 0x7F
                    pos += 2
                    if controller == 101:
                        rpn_msb[channel] = value
                    elif controller == 100:
                        rpn_lsb[channel] = value
                    elif controller in (98, 99):
                        rpn_msb[channel] = 127
                        rpn_lsb[channel] = 127
                    elif controller == 6 and rpn_msb.get(channel) == 0 and rpn_lsb.get(channel) == 0:
                        ch_bend_semi[channel] = value
                        ch_bend_cents[channel] = 0
                        channel_bend_range[channel] = float(value) * 100.0
                    elif controller == 38 and rpn_msb.get(channel) == 0 and rpn_lsb.get(channel) == 0:
                        ch_bend_cents[channel] = value
                        channel_bend_range[channel] = (
                            float(ch_bend_semi.get(channel, 2)) * 100.0 + float(value)
                        )
                    seconds = _tick_to_seconds(curr_tick, tempo_changes, division)
                    track_events.append({
                        "tick": curr_tick,
                        "seconds": seconds,
                        "type": "cc",
                        "channel": channel,
                        "controller": controller,
                        "value": value,
                    })

                elif msg_type == 0xA0:  # Polyphonic Aftertouch
                    pos += 2
                elif msg_type in (0xC0, 0xD0):
                    pos += 1

        # Close any lingering open notes at track end
        for (channel, note_num), note_list in open_notes.items():
            for s_tick, s_vel, s_bend, s_range, bend_pts in note_list:
                dur_ticks = max(division // 2, curr_tick - s_tick)
                _close_note(channel, note_num, s_tick, s_vel, s_bend, s_range, s_tick + dur_ticks, bend_pts)

        track_end_tick = max([curr_tick] + [it[6] for it in raw_track_notes])
        track_cc64_by_ch: Dict[int, List[Tuple[int, int]]] = {}
        track_cc64_count = 0
        for ev in track_events:
            if ev.get("type") == "cc" and ev.get("controller") == 64:
                track_cc64_count += 1
                track_cc64_by_ch.setdefault(int(ev.get("channel", 0)), []).append(
                    (int(ev["tick"]), int(ev["value"]))
                )

        track_extended_count = 0
        max_end_step = max(1, division // 8)
        for ch, n_num, s_tick, s_vel, s_bend, s_range, orig_e_tick, bend_pts in raw_track_notes:
            track_ch_cc64 = track_cc64_by_ch.get(ch, [])
            if any(v >= 64 for _, v in track_ch_cc64):
                ch_cc64 = track_ch_cc64
                end_limit = track_end_tick
            else:
                ch_cc64 = global_cc64_by_ch.get(ch, [])
                end_limit = max(track_end_tick, global_end_tick)
            ped_e_tick = _compute_pedalled_end_tick(orig_e_tick, ch_cc64, end_limit)
            could_extend = ped_e_tick > orig_e_tick
            is_extended = bool(pedal and could_extend)
            if is_extended:
                track_extended_count += 1

            unped_dur_ticks = max(1, orig_e_tick - s_tick)
            ped_dur_ticks = max(1, ped_e_tick - s_tick)
            s_beat = s_tick / float(division)
            unped_d_beat = unped_dur_ticks / float(division)
            ped_d_beat = ped_dur_ticks / float(division)

            s_sec = _tick_to_seconds(s_tick, tempo_changes, division)
            unped_e_sec = _tick_to_seconds(orig_e_tick, tempo_changes, division)
            ped_e_sec = _tick_to_seconds(ped_e_tick, tempo_changes, division)
            unped_dur_sec = max(0.001, unped_e_sec - s_sec)
            ped_dur_sec = max(0.001, ped_e_sec - s_sec)

            cents = round(_pitch_bend_to_cents(s_bend, s_range), 2) if s_bend != BEND_CENTER else 0.0
            has_interior_bend = any(s_tick < t < orig_e_tick for t, _, _ in bend_pts)
            mid_bends = [
                (t, bv, br)
                for t, bv, br in bend_pts
                if s_tick < t < orig_e_tick
                or (t == orig_e_tick and (has_interior_bend or (orig_e_tick - s_tick) <= max_end_step))
            ]
            if mid_bends and any(bv != s_bend or br != s_range for _, bv, br in mid_bends):
                dedup_bends: List[Tuple[int, int, float]] = [(s_tick, s_bend, s_range)]
                for t, bv, br in mid_bends:
                    if dedup_bends and dedup_bends[-1][0] == t:
                        dedup_bends[-1] = (t, bv, br)
                    else:
                        dedup_bends.append((t, bv, br))
                pitch_bend_env: Tuple[Tuple[float, float], ...] = tuple(
                    (
                        round((t - s_tick) / float(division), 6),
                        round(_pitch_bend_to_cents(bv, br), 2) if bv != BEND_CENTER else 0.0,
                    )
                    for t, bv, br in dedup_bends
                )
            else:
                pitch_bend_env = ()

            n = MidiNote(
                note=n_num,
                start_beat=s_beat,
                duration_beats=ped_d_beat if pedal else unped_d_beat,
                start_time=s_sec,
                duration=ped_dur_sec if pedal else unped_dur_sec,
                velocity=s_vel,
                channel=ch,
                track=t_idx,
                pitch_bend_cents=cents,
                pitch_bend_env=pitch_bend_env,
            )
            n._unpedalled_duration_beats = unped_d_beat  # type: ignore[attr-defined]
            n._unpedalled_duration = unped_dur_sec  # type: ignore[attr-defined]
            n._pedalled_duration_beats = ped_d_beat  # type: ignore[attr-defined]
            n._pedalled_duration = ped_dur_sec  # type: ignore[attr-defined]
            n._pedal_extended = is_extended  # type: ignore[attr-defined]
            n._could_pedal_extend = could_extend  # type: ignore[attr-defined]
            track_notes.append(n)

        total_cc64_events += track_cc64_count
        total_pedal_extended += track_extended_count

        track_notes.sort(key=lambda x: (x.start_beat, x.note, x.pitch_bend_cents))
        trk_note_max_beat = max((n.start_beat + n.duration_beats for n in track_notes), default=0.0)
        trk_note_max_sec = max((n.start_time + n.duration for n in track_notes), default=0.0)
        trk_eot_beat = track_end_tick / float(division)
        trk_eot_sec = _tick_to_seconds(track_end_tick, tempo_changes, division)
        parsed_tracks.append(
            MidiTrack(
                index=t_idx,
                name=track_name,
                notes=track_notes,
                events=track_events,
                channels=sorted(track_channels),
                pedal_applied=bool(pedal),
                cc64_events=track_cc64_count,
                pedal_extended_notes=track_extended_count,
                duration_beats=max(trk_note_max_beat, trk_eot_beat),
                duration_seconds=max(trk_note_max_sec, trk_eot_sec),
            )
        )
        all_notes.extend(track_notes)

    all_notes.sort(key=lambda x: (x.start_beat, x.note, x.pitch_bend_cents))

    eot_beat = global_end_tick / float(division)
    eot_sec = _tick_to_seconds(global_end_tick, tempo_changes, division)
    max_beat = max([eot_beat] + [n.start_beat + n.duration_beats for n in all_notes])
    max_sec = max([eot_sec] + [n.start_time + n.duration for n in all_notes])
    all_channels = sorted({n.channel for n in all_notes})
    min_note = min((n.note for n in all_notes), default=60)
    max_note = max((n.note for n in all_notes), default=60)

    tempo_map_beats: List[Tuple[float, float]] = [
        (tick / float(division), bpm) for tick, bpm in tempo_changes
    ]
    for trk in parsed_tracks:
        trk._tempo_map = tempo_map_beats  # type: ignore[attr-defined]
    for n in all_notes:
        n._tempo_map = tempo_map_beats  # type: ignore[attr-defined]

    mf = MidiFile(
        filepath=filepath,
        format=fmt,
        division=division,
        tracks=parsed_tracks,
        tempo_map=tempo_map_beats,
        initial_bpm=initial_bpm,
        time_signature=time_sig,
        duration_beats=max_beat,
        duration_seconds=max_sec,
        notes=all_notes,
        channels=all_channels,
        note_range=(min_note, max_note),
        time_signature_map=time_signature_map_beats,
        pedal_applied=bool(pedal),
        cc64_events=total_cc64_events,
        pedal_extended_notes=total_pedal_extended,
    )

    if record_info and mf.cc64_events > 0:
        from monochord.core.samples import _SESSION_PROVIDER

        sess = _SESSION_PROVIDER() if _SESSION_PROVIDER is not None else None
        if sess is not None and hasattr(sess, "info"):
            cc_summary = summarize_midi_cc(mf)
            if cc_summary:
                cc_text = format_cc_summary(cc_summary)
                if isinstance(source, (str, os.PathLike)):
                    source_label = os.fspath(source)
                    info_msg = f"read_midi({source_label!r}): {cc_text}"
                else:
                    info_msg = f"read_midi: {cc_text}"
                if info_msg not in sess.info:
                    sess.info.append(info_msg)
                mf._read_info_msg = info_msg  # type: ignore[attr-defined]
                for trk in mf.tracks:
                    trk._read_info_msg = info_msg  # type: ignore[attr-defined]

    return mf


def read_midi(source: Union[str, bytes], pedal: bool = True) -> MidiFile:
    """Parses a Standard MIDI File from a filepath or raw binary bytes.

    When `pedal=True` (default), applies CC64 sustain pedal per channel: any note
    whose key-up falls while CC64 >= 64 is held until the next pedal-up (CC64 < 64)
    or the end of the track, extending `duration` and `duration_beats` on the `MidiNote`.
    Pass `pedal=False` to keep raw key-up durations and leave CC64 unapplied.
    """
    return _read_midi_impl(source, pedal=pedal, record_info=True)


def _normalize_time_signature(
    time_signature: Optional[Union[Tuple[int, int], Sequence[int], str, int, float]],
    beats_per_bar: Optional[float] = None,
) -> Tuple[int, int]:
    """Normalizes time signature inputs into a (numerator, denominator) tuple.

    Defaults to (4, 4) if neither is provided.
    """
    if time_signature is not None:
        if isinstance(time_signature, str):
            if "/" in time_signature:
                parts = time_signature.split("/")
                if len(parts) != 2:
                    raise ValueError(f"Invalid time signature string: {time_signature!r}")
                try:
                    num, den = int(parts[0].strip()), int(parts[1].strip())
                except ValueError:
                    raise ValueError(f"Invalid time signature string: {time_signature!r}")
            else:
                try:
                    val = float(time_signature)
                except ValueError:
                    raise ValueError(f"Invalid time signature string: {time_signature!r}")
                num, den = int(round(val)), 4
        elif isinstance(time_signature, (tuple, list)):
            if len(time_signature) != 2:
                raise ValueError(f"Expected (numerator, denominator), got {time_signature!r}")
            num, den = int(time_signature[0]), int(time_signature[1])
        elif isinstance(time_signature, (int, float)):
            num, den = int(round(time_signature)), 4
        else:
            raise TypeError(f"Invalid time_signature type: {type(time_signature).__name__}")
    elif beats_per_bar is not None:
        num, den = int(round(beats_per_bar)), 4
    else:
        num, den = 4, 4

    if num <= 0 or den <= 0:
        raise ValueError(f"Time signature numerator and denominator must be positive, got ({num}, {den})")
    if (den & (den - 1)) != 0:
        raise ValueError(f"MIDI time signature denominator must be a positive power of 2, got {den}")
    return num, den


def _encode_track_events(
    events: List[Tuple[int, int, bytes]],
    end_tick: Optional[int] = None,
) -> bytes:
    """Sorts events and encodes track body with delta times and end-of-track meta event."""
    events.sort(key=lambda x: (x[0], x[1]))
    track_body = bytearray()
    last_tick = 0
    for tick, _, msg in events:
        delta = tick - last_tick
        track_body.extend(_encode_vlq(delta))
        track_body.extend(msg)
        last_tick = tick
    eot_delta = max(0, int(end_tick) - last_tick) if end_tick is not None else 0
    track_body.extend(_encode_vlq(eot_delta))
    track_body.extend(b"\xff\x2f\x00")
    return struct.pack(">4sI", b"MTrk", len(track_body)) + bytes(track_body)


def _build_bend_ramp_ticks(
    start_tick: int,
    end_tick: int,
    onset_bend_val: int,
    bend_env: Sequence[Tuple[float, float]],
    division: int,
    bend_range_cents: float = BEND_RANGE_CENTS,
) -> List[Tuple[int, int]]:
    """Discretizes a `(beat_offset, cents)` pitch-bend envelope into `(tick, bend_val)` events for `start_tick < tick <= end_tick`."""
    if not bend_env or len(bend_env) < 2:
        return []
    pts: List[Tuple[int, float]] = []
    for b_off, c_val in bend_env:
        t = start_tick + int(round(float(b_off) * division))
        t = max(start_tick, min(end_tick, t))
        pts.append((t, float(c_val)))
    pts.sort(key=lambda x: x[0])

    step_ticks = max(1, division // 8)
    ramp: List[Tuple[int, int]] = []
    prev_b_val = onset_bend_val

    for i in range(len(pts) - 1):
        t_a, c_a = pts[i]
        t_b, c_b = pts[i + 1]
        if t_b <= t_a:
            if t_b > start_tick:
                b_val = _cents_to_pitch_bend(c_b, bend_range_cents)
                if b_val != prev_b_val:
                    if ramp and ramp[-1][0] == t_b:
                        ramp[-1] = (t_b, b_val)
                    else:
                        ramp.append((t_b, b_val))
                    prev_b_val = b_val
            continue

        if abs(c_b - c_a) < 1e-6:
            if t_b > start_tick:
                b_val = _cents_to_pitch_bend(c_b, bend_range_cents)
                if ramp and ramp[-1][0] == t_b:
                    ramp[-1] = (t_b, b_val)
                else:
                    ramp.append((t_b, b_val))
                prev_b_val = b_val
            continue

        span = t_b - t_a
        n_steps = max(1, min(64, int(math.ceil(span / float(step_ticks)))))
        for s_idx in range(1, n_steps + 1):
            frac = s_idx / float(n_steps)
            t_cur = t_a + int(round(frac * span))
            if t_cur <= start_tick:
                continue
            t_cur = min(end_tick, t_cur)
            c_cur = c_a + frac * (c_b - c_a)
            b_cur = _cents_to_pitch_bend(c_cur, bend_range_cents)
            if b_cur != prev_b_val or s_idx == n_steps:
                if ramp and ramp[-1][0] == t_cur:
                    ramp[-1] = (t_cur, b_cur)
                else:
                    ramp.append((t_cur, b_cur))
                prev_b_val = b_cur

    if not any(b_val != onset_bend_val for _, b_val in ramp):
        return []
    return ramp


def _extract_note_spec_with_ramp(
    item: Any,
    division: int,
    bend_range_cents: float = BEND_RANGE_CENTS,
) -> Tuple[int, int, int, int, int, int, List[Tuple[int, int]], float]:
    """Extracts `(start_tick, end_tick, base_note, velocity, channel, bend_val, bend_ramp, exact_cents)` from a note-like item."""
    raw_env: Sequence[Tuple[float, float]] = ()
    shift_cents = 0.0
    if isinstance(item, MidiNote):
        start_beat = float(item.start_beat)
        dur_beat = float(item.duration_beats)
        cents = float(getattr(item, "pitch_bend_cents", 0.0))
        orig_note = int(item.note)
        if abs(cents) <= bend_range_cents:
            base_note = orig_note
        else:
            exact_midi = float(orig_note) + (cents / 100.0)
            base_note = int(round(exact_midi))
            shift_cents = (orig_note - base_note) * 100.0
            cents = (exact_midi - base_note) * 100.0
        vel = int(item.velocity)
        ch = int(item.channel) & 0x0F
        raw_env = getattr(item, "pitch_bend_env", ()) or ()
    elif isinstance(item, (list, tuple)):
        start_beat = float(item[0])
        dur_beat = float(item[1])
        exact_midi = float(note_to_midi(item[2]))
        base_note = int(round(exact_midi))
        cents = (exact_midi - base_note) * 100.0
        vel = int(item[3]) if len(item) > 3 else 64
        ch = int(item[4]) & 0x0F if len(item) > 4 else 0
    elif isinstance(item, dict):
        start_beat = float(item["start_beat"])
        dur_beat = float(item.get("duration_beats", item.get("duration", 1.0)))
        raw_note = item.get("note", item.get("pitch"))
        orig_midi = float(note_to_midi(raw_note))
        orig_nearest = int(round(orig_midi))
        exact_midi = orig_midi + (float(item.get("pitch_bend_cents", 0.0)) / 100.0)
        base_note = int(round(exact_midi))
        shift_cents = (orig_nearest - base_note) * 100.0
        cents = (exact_midi - base_note) * 100.0
        vel = int(item.get("velocity", 64))
        ch = int(item.get("channel", 0)) & 0x0F
        raw_env = item.get("pitch_bend_env", ()) or ()
    else:
        raise TypeError(
            f"write_midi: cannot write {item!r}; expected MidiNote, MidiTrack, "
            "tuple (start_beat, duration_beats, note, [velocity, channel]) or dict"
        )

    start_tick = int(round(start_beat * division))
    end_tick = int(round((start_beat + dur_beat) * division))
    if end_tick <= start_tick:
        end_tick = start_tick + 1

    base_note = max(0, min(127, base_note))
    vel = max(1, min(127, vel))
    bend_val = BEND_CENTER if ch == DRUM_CHANNEL else _cents_to_pitch_bend(cents, bend_range_cents)
    exact_cents = 0.0 if (ch == DRUM_CHANNEL or bend_val == BEND_CENTER) else float(cents)
    if ch == DRUM_CHANNEL or not raw_env:
        bend_ramp: List[Tuple[int, int]] = []
    else:
        adj_env = [(float(b), float(c) + shift_cents) for b, c in raw_env]
        bend_ramp = _build_bend_ramp_ticks(
            start_tick, end_tick, bend_val, adj_env, division, bend_range_cents=bend_range_cents
        )
    return start_tick, end_tick, base_note, vel, ch, bend_val, bend_ramp, exact_cents


def _extract_note_spec(
    item: Any, division: int
) -> Tuple[int, int, int, int, int, int]:
    """Extracts (start_tick, end_tick, base_note, velocity, channel, bend_val) from a note-like item."""
    start_tick, end_tick, base_note, vel, ch, bend_val, _, _ = _extract_note_spec_with_ramp(item, division)
    return start_tick, end_tick, base_note, vel, ch, bend_val


def _item_to_note_events(item: Any, division: int) -> Tuple[Tuple[int, int, bytes], Tuple[int, int, bytes]]:
    """Converts a note-like item to Note On and Note Off event tuples: (tick, priority, bytes)."""
    start_tick, end_tick, note_num, vel, ch, _ = _extract_note_spec(item, division)
    return (
        (start_tick, 4, bytes([0x90 | ch, note_num, vel])),
        (end_tick, 2, bytes([0x80 | ch, note_num, 0])),
    )


def _tracks_to_midi_events(
    track_items: Sequence[Sequence[Any]],
    division: int,
    midi_bend_range: int = 2,
) -> List[List[Tuple[int, int, bytes]]]:
    """Converts one or more track note sequences into per-track MIDI events.

    Event priorities at the same tick:
    - 0: Meta events
    - 1: RPN Control Change (0xB0) / mid-note Ramp Pitch Bend (0xE0)
    - 2: Note Off (0x80)
    - 3: Note Onset Pitch Bend (0xE0)
    - 4: Note On (0x90)

    When any melodic note across `track_items` has a non-zero pitch bend or pitch-bend
    ramp, channels explicitly used by pure 12-TET tracks (or 12-TET notes on channels
    never requested by microtonal notes) and channel 9 (GM drums) are preserved on
    their original channels, while microtonal voices rotate across the remaining free
    channels in MELODIC_CHANNELS (0..8, 10..15), reusing an already-allocated channel
    when `bend_val` matches (and `base_note` is not already active on that channel and
    no glide is in progress), and quantizing overflowing voices to the best-fit active
    channel bend when all available channels are busy.
    """
    bend_range_cents = float(midi_bend_range) * 100.0
    events_by_track: List[List[Tuple[int, int, bytes]]] = [[] for _ in track_items]
    all_specs: List[Tuple[int, int, int, int, int, int, int, int, List[Tuple[int, int]], float]] = []
    for t_idx, items in enumerate(track_items):
        for n_idx, it in enumerate(items):
            start_tick, end_tick, base_note, vel, ch, bend_val, bend_ramp, exact_cents = _extract_note_spec_with_ramp(
                it, division, bend_range_cents=bend_range_cents
            )
            all_specs.append((start_tick, end_tick, base_note, vel, ch, bend_val, t_idx, n_idx, bend_ramp, exact_cents))

    microtonal_tracks = {
        t_idx
        for _, _, _, _, ch, bend_val, t_idx, _, bend_ramp, _ in all_specs
        if ch != DRUM_CHANNEL and (bend_val != BEND_CENTER or bool(bend_ramp))
    }

    if not microtonal_tracks:
        for start_tick, end_tick, base_note, vel, ch, _, t_idx, _, _, _ in all_specs:
            events_by_track[t_idx].append((start_tick, 4, bytes([0x90 | ch, base_note, vel])))
            events_by_track[t_idx].append((end_tick, 2, bytes([0x80 | ch, base_note, 0])))
        return events_by_track

    pure_12tet_channels = {
        ch
        for _, _, _, _, ch, _, t_idx, _, _, _ in all_specs
        if t_idx not in microtonal_tracks and ch != DRUM_CHANNEL
    }
    micro_requested_channels = {
        ch
        for _, _, _, _, ch, bend_val, _, _, bend_ramp, _ in all_specs
        if ch != DRUM_CHANNEL and (bend_val != BEND_CENTER or bool(bend_ramp))
    }
    tet_only_micro_channels = {
        ch
        for _, _, _, _, ch, bend_val, t_idx, _, bend_ramp, _ in all_specs
        if t_idx in microtonal_tracks
        and ch != DRUM_CHANNEL
        and bend_val == BEND_CENTER
        and not bend_ramp
        and ch not in micro_requested_channels
    }
    reserved_12tet_channels = pure_12tet_channels | tet_only_micro_channels
    mpe_channels = [c for c in MELODIC_CHANNELS if c not in reserved_12tet_channels]
    if not mpe_channels:
        reserved_12tet_channels = pure_12tet_channels
        mpe_channels = [c for c in MELODIC_CHANNELS if c not in reserved_12tet_channels]
    if not mpe_channels:
        reserved_12tet_channels = set()
        mpe_channels = list(MELODIC_CHANNELS)
    mpe_channel_index = {c: idx for idx, c in enumerate(mpe_channels)}

    def _is_fixed_12tet(t_idx: int, ch: int, bend_val: int, bend_ramp: List[Tuple[int, int]]) -> bool:
        return (
            ch in reserved_12tet_channels
            and bend_val == BEND_CENTER
            and not bend_ramp
            and (t_idx not in microtonal_tracks or ch in tet_only_micro_channels)
        )

    # Sort chronologically across all tracks for global MPE channel rotation allocation
    all_specs.sort(key=lambda s: (s[0], s[6], s[2], s[5], s[7]))
    free_at_tick: Dict[int, int] = {c: 0 for c in mpe_channels}
    glide_until_tick: Dict[int, int] = {c: 0 for c in mpe_channels}
    active_bend: Dict[int, Optional[int]] = {c: None for c in mpe_channels}
    active_cents: Dict[int, float] = {c: 0.0 for c in mpe_channels}
    bend_set_at_tick: Dict[int, int] = {c: -1 for c in mpe_channels}
    active_notes: Dict[int, Dict[int, int]] = {c: {} for c in mpe_channels}
    track_chan_bend_tick: Dict[Tuple[int, int], int] = {}
    track_chan_bend_val: Dict[Tuple[int, int], int] = {}
    rpn_channels_by_track: List[List[int]] = [[] for _ in track_items]
    rpn_emitted_channels: set = set()
    overflow_count = 0
    max_overflow_error_cents = 0.0

    first_melodic_ch = next(
        (
            ch
            for _, _, _, _, ch, bend_val, t_idx, _, bend_ramp, _ in all_specs
            if ch != DRUM_CHANNEL and not _is_fixed_12tet(t_idx, ch, bend_val, bend_ramp)
        ),
        mpe_channels[0],
    )
    rot_idx = mpe_channel_index.get(first_melodic_ch, 0)
    n_melodic = len(mpe_channels)

    for start_tick, end_tick, base_note, vel, orig_ch, bend_val, t_idx, _, bend_ramp, exact_cents in all_specs:
        if orig_ch == DRUM_CHANNEL or _is_fixed_12tet(t_idx, orig_ch, bend_val, bend_ramp):
            events_by_track[t_idx].append((start_tick, 4, bytes([0x90 | orig_ch, base_note, vel])))
            events_by_track[t_idx].append((end_tick, 2, bytes([0x80 | orig_ch, base_note, 0])))
            continue

        chosen_pos: Optional[int] = None
        reused_bend = False
        advance_rot = True
        overflow = False
        orig_base_note = base_note

        # 1. For 12-TET notes, prefer their explicit orig_ch whenever it is already at BEND_CENTER or free
        if bend_val == BEND_CENTER and not bend_ramp and orig_ch in mpe_channel_index:
            orig_pos = mpe_channel_index[orig_ch]
            if (
                active_bend[orig_ch] == bend_val
                and active_notes[orig_ch].get(base_note, 0) <= start_tick
                and glide_until_tick[orig_ch] <= start_tick
            ):
                chosen_pos = orig_pos
                reused_bend = True
            elif free_at_tick[orig_ch] <= start_tick and bend_set_at_tick[orig_ch] != start_tick:
                chosen_pos = orig_pos
                advance_rot = chosen_pos == rot_idx

        # 2. Reuse an already-allocated channel when bend_val matches and base_note/glide are not active
        if chosen_pos is None:
            for offset in range(n_melodic):
                pos = (rot_idx + offset) % n_melodic
                cand = mpe_channels[pos]
                if (
                    active_bend[cand] == bend_val
                    and active_notes[cand].get(base_note, 0) <= start_tick
                    and glide_until_tick[cand] <= start_tick
                    and (not bend_ramp or free_at_tick[cand] <= start_tick)
                ):
                    chosen_pos = pos
                    reused_bend = True
                    break

        # 3. Otherwise pick the next free channel in rotation order
        if chosen_pos is None:
            for offset in range(n_melodic):
                pos = (rot_idx + offset) % n_melodic
                cand = mpe_channels[pos]
                if free_at_tick[cand] <= start_tick and bend_set_at_tick[cand] != start_tick:
                    chosen_pos = pos
                    break

        # 4. Fallback when all available melodic channels are active: quantize to best-fit bend channel
        if chosen_pos is None:
            overflow = True
            target_midi = orig_base_note + (exact_cents / 100.0)
            cand_fits: Dict[int, Tuple[int, int, float, float]] = {}
            for idx in range(n_melodic):
                cand = mpe_channels[(rot_idx + idx) % n_melodic]
                cand_bend = active_bend[cand] if active_bend[cand] is not None else BEND_CENTER
                cand_cents = active_cents[cand] if active_bend[cand] is not None else 0.0
                if cand_bend == bend_val:
                    cand_note = orig_base_note
                    cand_err = 0.0
                else:
                    cand_semi = cand_cents / 100.0
                    cand_note = max(0, min(127, int(round(target_midi - cand_semi))))
                    cand_err = abs((cand_note + cand_semi) - target_midi) * 100.0
                cand_fits[idx] = (cand_note, cand_bend, cand_cents, cand_err)

            rel_offset = min(
                range(n_melodic),
                key=lambda idx: (
                    1 if active_notes[mpe_channels[(rot_idx + idx) % n_melodic]].get(cand_fits[idx][0], 0) > start_tick else 0,
                    1 if glide_until_tick[mpe_channels[(rot_idx + idx) % n_melodic]] > start_tick else 0,
                    round(cand_fits[idx][3], 4),
                    0 if cand_fits[idx][0] == orig_base_note else 1,
                    free_at_tick[mpe_channels[(rot_idx + idx) % n_melodic]],
                    idx,
                ),
            )
            chosen_pos = (rot_idx + rel_offset) % n_melodic
            adj_note, effective_bend, eff_cents, fit_err = cand_fits[rel_offset]
            base_note = adj_note
            if effective_bend != bend_val or base_note != orig_base_note or bool(bend_ramp):
                if bend_ramp:
                    eff_semi = eff_cents / 100.0
                    for _, r_bend in bend_ramp:
                        r_midi = orig_base_note + (_pitch_bend_to_cents(r_bend, bend_range_cents) / 100.0)
                        r_err = abs((base_note + eff_semi) - r_midi) * 100.0
                        if r_err > fit_err:
                            fit_err = r_err
                overflow_count += 1
                if fit_err > max_overflow_error_cents:
                    max_overflow_error_cents = fit_err

        ch = mpe_channels[chosen_pos]
        if not reused_bend and advance_rot:
            rot_idx = (chosen_pos + 1) % n_melodic
        free_at_tick[ch] = max(free_at_tick[ch], end_tick)
        active_notes[ch][base_note] = max(active_notes[ch].get(base_note, 0), end_tick)

        if overflow:
            if active_bend[ch] is None:
                active_bend[ch] = effective_bend
                active_cents[ch] = eff_cents
                bend_set_at_tick[ch] = start_tick
        elif bend_set_at_tick[ch] == start_tick and active_bend[ch] is not None:
            effective_bend = active_bend[ch]
        else:
            active_bend[ch] = bend_val
            active_cents[ch] = exact_cents
            bend_set_at_tick[ch] = start_tick
            effective_bend = bend_val

        if (effective_bend != BEND_CENTER or (bool(bend_ramp) and not overflow)) and ch not in rpn_emitted_channels:
            rpn_emitted_channels.add(ch)
            rpn_channels_by_track[t_idx].append(ch)

        if track_chan_bend_tick.get((t_idx, ch)) != start_tick and not (
            overflow and track_chan_bend_val.get((t_idx, ch)) == effective_bend
        ):
            events_by_track[t_idx].append((start_tick, 3, _encode_pitch_bend(ch, effective_bend)))
            track_chan_bend_tick[(t_idx, ch)] = start_tick
            track_chan_bend_val[(t_idx, ch)] = effective_bend

        events_by_track[t_idx].append((start_tick, 4, bytes([0x90 | ch, base_note, vel])))
        if bend_ramp and not overflow:
            for r_tick, r_bend in bend_ramp:
                events_by_track[t_idx].append((r_tick, 1, _encode_pitch_bend(ch, r_bend)))
            active_bend[ch] = bend_ramp[-1][1]
            active_cents[ch] = _pitch_bend_to_cents(bend_ramp[-1][1], bend_range_cents)
            track_chan_bend_val[(t_idx, ch)] = bend_ramp[-1][1]
            glide_until_tick[ch] = max(glide_until_tick[ch], end_tick)
        events_by_track[t_idx].append((end_tick, 2, bytes([0x80 | ch, base_note, 0])))

    if overflow_count > 0:
        noun = "note" if overflow_count == 1 else "notes"
        verb = "was" if overflow_count == 1 else "were"
        ch_noun = "channel" if n_melodic == 1 else "channels"
        warn_msg = (
            f"MIDI export: {overflow_count} simultaneous microtonal {noun} exceeded "
            f"the {n_melodic} free MIDI {ch_noun} and {verb} quantized to nearest "
            f"available channel bend (max pitch error {max_overflow_error_cents:.1f} cents)"
        )
        from monochord.core.samples import _SESSION_PROVIDER

        sess = _SESSION_PROVIDER() if _SESSION_PROVIDER is not None else None
        if sess is not None and hasattr(sess, "warnings"):
            if warn_msg not in sess.warnings:
                sess.warnings.append(warn_msg)

    for t_idx, rpn_chs in enumerate(rpn_channels_by_track):
        if rpn_chs:
            rpn_events: List[Tuple[int, int, bytes]] = []
            for ch in rpn_chs:
                for msg in _encode_pitch_bend_range_rpn(ch, semitones=midi_bend_range, cents=0):
                    rpn_events.append((0, 1, msg))
            events_by_track[t_idx] = rpn_events + events_by_track[t_idx]

    return events_by_track


def _notes_to_track_events(
    items: Sequence[Any], division: int, midi_bend_range: int = 2
) -> List[Tuple[int, int, bytes]]:
    """Converts a sequence of note-like items into MIDI track events."""
    return _tracks_to_midi_events([items], division, midi_bend_range=midi_bend_range)[0]


_INPUT_FOLDERS = ("midi", "samples", "audio")


def validate_output_path(path: str, project_path: Optional[str] = None) -> None:
    """Raises ValueError if `path` targets an input asset folder (`midi/`, `samples/`, `audio/`)."""
    if not path or not isinstance(path, str):
        return
    raw = path.replace("\\", "/")
    if not os.path.isabs(raw):
        norm = os.path.normpath(raw).replace("\\", "/")
        parts = [p for p in norm.split("/") if p and p != "."]
        if parts and parts[0].lower() in _INPUT_FOLDERS:
            folder = parts[0].lower()
            base = os.path.basename(norm.rstrip("/")) or "song.wav"
            if base.lower() in _INPUT_FOLDERS:
                base = "song.mid" if folder == "midi" else "song.wav"
            raise ValueError(
                f"Refusing to write generated file {path!r} into input folder '{folder}/'; "
                f"write generated files under 'render/' instead (e.g. 'render/{base}')."
            )
    from monochord.core.samples import get_active_project_path
    roots: List[str] = []
    for candidate in (project_path, get_active_project_path(), os.getcwd()):
        if candidate:
            abs_c = os.path.abspath(candidate)
            if abs_c not in roots:
                roots.append(abs_c)
    abs_path = os.path.abspath(path)
    for root in roots:
        try:
            rel = os.path.relpath(abs_path, root).replace("\\", "/")
        except ValueError:
            continue
        if rel == "." or rel.startswith(".."):
            continue
        parts = [p for p in rel.split("/") if p and p != "."]
        if parts and parts[0].lower() in _INPUT_FOLDERS:
            folder = parts[0].lower()
            base = os.path.basename(abs_path.rstrip("/\\")) or "song.wav"
            if base.lower() in _INPUT_FOLDERS:
                base = "song.mid" if folder == "midi" else "song.wav"
            raise ValueError(
                f"Refusing to write generated file {path!r} into input folder '{folder}/'; "
                f"write generated files under 'render/' instead (e.g. 'render/{base}')."
            )


def _build_time_signature_events(
    time_signature: Optional[Union[Tuple[int, int], Sequence[int], str, int, float]],
    beats_per_bar: Optional[float],
    time_signature_changes: Optional[Sequence[Tuple[float, Any]]],
    division: int,
) -> List[Tuple[int, int, bytes]]:
    """Builds sorted (tick, priority=0, bytes) MIDI Time Signature meta events."""
    if time_signature_changes:
        sorted_changes = sorted(time_signature_changes, key=lambda x: float(x[0]))
        tick_changes: List[Tuple[int, Tuple[int, int]]] = []
        for b, ts_val in sorted_changes:
            tick = max(0, int(round(float(b) * division)))
            norm_ts = _normalize_time_signature(ts_val)
            if tick_changes and tick_changes[-1][0] == tick:
                tick_changes[-1] = (tick, norm_ts)
            elif not tick_changes or tick_changes[-1][1] != norm_ts:
                tick_changes.append((tick, norm_ts))
        if not tick_changes or tick_changes[0][0] > 0:
            if time_signature is not None or beats_per_bar is not None:
                init_ts = _normalize_time_signature(time_signature, beats_per_bar)
            elif tick_changes:
                init_ts = tick_changes[0][1]
            else:
                init_ts = (4, 4)
            if tick_changes and tick_changes[0][1] == init_ts:
                tick_changes[0] = (0, init_ts)
            else:
                tick_changes.insert(0, (0, init_ts))
        out: List[Tuple[int, int, bytes]] = []
        for tick, (ts_num, ts_den) in tick_changes:
            ts_dd = int(round(math.log2(ts_den)))
            ts_bytes = bytes([0xFF, 0x58, 0x04, ts_num, ts_dd, 24, 8])
            out.append((tick, 0, ts_bytes))
        return out

    ts_num, ts_den = _normalize_time_signature(time_signature, beats_per_bar)
    ts_dd = int(round(math.log2(ts_den)))
    ts_bytes = bytes([0xFF, 0x58, 0x04, ts_num, ts_dd, 24, 8])
    return [(0, 0, ts_bytes)]


_MIN_SMF_BPM: float = 60000000.0 / 0xFFFFFF  # ~3.576 BPM (24-bit unsigned us_per_beat max)
_MAX_SMF_BPM: float = 10000.0


def _validate_midi_bpm(b_val: Any) -> float:
    """Validates a MIDI BPM value so SMF 24-bit FF 51 Set Tempo never overflows or defaults silently."""
    if isinstance(b_val, bool) or not isinstance(b_val, (int, float)):
        raise TypeError(f"write_midi: BPM must be a number, got {b_val!r}")
    b_f = float(b_val)
    if not math.isfinite(b_f) or b_f < _MIN_SMF_BPM or b_f > _MAX_SMF_BPM:
        raise ValueError(
            f"write_midi: BPM must be in [{_MIN_SMF_BPM:.2f}, {_MAX_SMF_BPM:g}], got {b_val!r}"
        )
    return b_f


def _build_tempo_events(
    bpm: float,
    tempo_changes: Optional[Sequence[Tuple[float, float]]],
    division: int,
) -> List[Tuple[int, int, bytes]]:
    """Builds sorted (tick, priority=0, bytes) MIDI Set Tempo meta events."""
    base_bpm = _validate_midi_bpm(bpm)

    def _tempo_bytes(b_val: float) -> bytes:
        us_per_beat = max(1, min(0xFFFFFF, int(round(60000000.0 / b_val))))
        return bytes([
            0xFF, 0x51, 0x03,
            (us_per_beat >> 16) & 0xFF,
            (us_per_beat >> 8) & 0xFF,
            us_per_beat & 0xFF,
        ])

    if tempo_changes:
        validated_changes: List[Tuple[float, float]] = []
        for pt in tempo_changes:
            if not isinstance(pt, (tuple, list)) or len(pt) != 2:
                raise TypeError(f"write_midi: tempo_changes entry must be (beat, bpm), got {pt!r}")
            b_raw, chg_bpm = pt
            if isinstance(b_raw, bool) or not isinstance(b_raw, (int, float)) or not math.isfinite(float(b_raw)) or float(b_raw) < 0:
                raise ValueError(f"write_midi: tempo change beat must be a non-negative finite number, got {b_raw!r}")
            validated_changes.append((float(b_raw), _validate_midi_bpm(chg_bpm)))
        sorted_changes = sorted(validated_changes, key=lambda x: x[0])
        tick_changes: List[Tuple[int, float]] = []
        for b, val in sorted_changes:
            tick = max(0, int(round(b * division)))
            if tick_changes and tick_changes[-1][0] == tick:
                tick_changes[-1] = (tick, val)
            else:
                tick_changes.append((tick, val))
        if not tick_changes or tick_changes[0][0] > 0:
            tick_changes.insert(0, (0, base_bpm))
        out: List[Tuple[int, int, bytes]] = []
        for tick, val in tick_changes:
            out.append((tick, 0, _tempo_bytes(val)))
        return out

    return [(0, 0, _tempo_bytes(base_bpm))]


def _store_dry_run_midi(output_path: str, raw: bytes) -> bool:
    """If the active session is in dry-run mode, stores `raw` in its in-memory MIDI map and returns True."""
    from monochord.core.samples import _SESSION_PROVIDER, get_active_project_path

    sess = _SESSION_PROVIDER() if _SESSION_PROVIDER is not None else None
    if not getattr(sess, "dry_run", False):
        return False
    dry_map = getattr(sess, "dry_run_midi", None)
    if isinstance(dry_map, dict):
        abs_out = os.path.abspath(output_path)
        dry_map[os.path.normcase(abs_out)] = raw
        dry_map[os.path.normcase(os.path.realpath(abs_out))] = raw
        if not os.path.isabs(output_path):
            proj = getattr(sess, "project_path", None) or get_active_project_path()
            if proj:
                proj_out = os.path.abspath(os.path.join(proj, output_path))
                dry_map[os.path.normcase(proj_out)] = raw
                dry_map[os.path.normcase(os.path.realpath(proj_out))] = raw
    return True


def _lookup_dry_run_midi(source: Union[str, os.PathLike]) -> Optional[Tuple[str, bytes]]:
    """Looks up `source` in the active session's dry-run in-memory MIDI map, returning `(abspath, raw)`."""
    from monochord.core.samples import _SESSION_PROVIDER, get_active_project_path

    sess = _SESSION_PROVIDER() if _SESSION_PROVIDER is not None else None
    if not getattr(sess, "dry_run", False):
        return None
    dry_map = getattr(sess, "dry_run_midi", None)
    if not isinstance(dry_map, dict) or not dry_map:
        return None
    raw_str = os.fspath(source)
    candidates: List[str] = [raw_str]
    if not os.path.isabs(raw_str):
        proj = getattr(sess, "project_path", None) or get_active_project_path()
        if proj:
            candidates.append(os.path.join(proj, raw_str))
    for cand in candidates:
        abs_c = os.path.abspath(cand)
        for key in (os.path.normcase(abs_c), os.path.normcase(os.path.realpath(abs_c))):
            if key in dry_map:
                return abs_c, dry_map[key]
    return None


def _coerce_stem_tracks(
    source: Optional[Union[MidiTrack, Sequence[Any]]],
) -> List[MidiTrack]:
    """Normalizes `notes` or `tracks` into a list of `MidiTrack`s for Format 1 export."""
    if source is None:
        return [MidiTrack(index=1, name="main", notes=[])]
    if isinstance(source, MidiTrack):
        return [source]
    items = list(source)
    if not items:
        return [MidiTrack(index=1, name="main", notes=[])]
    if any(isinstance(it, MidiTrack) for it in items):
        stem_tracks: List[MidiTrack] = []
        loose_notes: List[Any] = []
        for it in items:
            if isinstance(it, MidiTrack):
                if loose_notes:
                    stem_tracks.append(
                        MidiTrack(index=len(stem_tracks) + 1, name="", notes=loose_notes)
                    )
                    loose_notes = []
                stem_tracks.append(it)
            else:
                loose_notes.append(it)
        if loose_notes:
            stem_tracks.append(
                MidiTrack(index=len(stem_tracks) + 1, name="", notes=loose_notes)
            )
        return stem_tracks
    return [MidiTrack(index=1, name="main", notes=items)]


def write_midi(
    notes: Optional[Union[Sequence[Union[MidiNote, Tuple[Any, ...], Dict[str, Any], MidiTrack]], MidiTrack]] = None,
    output_path: Optional[str] = None,
    bpm: float = 120.0,
    division: int = 480,
    tempo_changes: Optional[Sequence[Tuple[float, float]]] = None,
    time_signature: Optional[Union[Tuple[int, int], Sequence[int], str, int, float]] = None,
    beats_per_bar: Optional[float] = None,
    format: Optional[int] = None,
    tracks: Optional[Sequence[MidiTrack]] = None,
    time_signature_changes: Optional[Sequence[Tuple[float, Any]]] = None,
    duration_beats: Optional[float] = None,
    midi_bend_range: int = 2,
) -> None:
    """Exports notes or tracks to a Standard MIDI File (SMF): `write_midi(notes, output_path, bpm=120)`.

    Supports Format 0 (single track) and Format 1 (multi-track with conductor track).
    When `tracks=[...]` is passed or `notes` holds `MidiTrack` objects, defaults to
    Format 1 so each `MidiTrack` is written as a separate named track.
    `notes` holds `MidiNote`s, `MidiTrack`s (written as separate Format 1 tracks by default),
    tuples `(start_beat, duration_beats, note, [velocity, channel])`, or dicts with those keys.
    `note` may be a MIDI number or a name like "Eb3". Times are in beats.
    `time_signature` sets the time signature meta event (e.g. `(3, 4)`, `(12, 8)`, `"3/4"`),
    or pass `time_signature_changes=[(beat, (num, den)), ...]` for mid-song meter changes.
    `duration_beats` (in beats) sets a minimum End-of-Track position so trailing rests survive re-import.
    `midi_bend_range` sets pitch-bend sensitivity in semitones (`1..96`, default `2`), emitted
    as standard MIDI RPN `0, 0` (`CC101=0, CC100=0, CC6=semitones, CC38=0`, RPN null `127/127`)
    per microtonal or glide channel.
    """
    bend_range = _validate_midi_bend_range(midi_bend_range)
    if isinstance(notes, (str, os.PathLike)) and not isinstance(output_path, (str, os.PathLike)):
        notes, output_path = output_path, os.fspath(notes)  # type: ignore[assignment]
    if output_path is None:
        raise ValueError("write_midi: output_path must be specified")
    output_path_str = os.fspath(output_path)
    validate_output_path(output_path_str)

    if notes is not None and tracks is not None:
        raise ValueError(
            "write_midi: cannot specify both 'notes' and 'tracks'; "
            "pass MidiTrack objects via 'notes' or 'tracks', not both"
        )

    if notes is not None and not isinstance(notes, MidiTrack):
        notes = list(notes)
    if tracks is not None and not isinstance(tracks, MidiTrack):
        tracks = list(tracks)

    notes_has_tracks = isinstance(notes, MidiTrack) or (
        notes is not None and any(isinstance(it, MidiTrack) for it in notes)
    )

    division = int(division)
    if format is None:
        format = 1 if (tracks is not None or notes_has_tracks) else 0
    elif format not in (0, 1):
        raise ValueError(f"write_midi: format must be 0 or 1, got {format!r}")

    target_end_tick: Optional[int] = None
    if duration_beats is not None:
        if isinstance(duration_beats, bool) or not isinstance(duration_beats, (int, float)):
            raise TypeError(f"write_midi: duration_beats must be a number, got {duration_beats!r}")
        dur_b_f = float(duration_beats)
        if not math.isfinite(dur_b_f) or dur_b_f < 0.0:
            raise ValueError(
                f"write_midi: duration_beats must be a non-negative finite number, got {duration_beats!r}"
            )
        target_end_tick = max(0, int(round(dur_b_f * division)))

    ts_events = _build_time_signature_events(
        time_signature, beats_per_bar, time_signature_changes, division
    )

    if format == 0:
        source_items = tracks if tracks is not None else notes
        flat: List[Any] = []
        fmt0_end_tick = target_end_tick
        if isinstance(source_items, MidiTrack):
            flat.extend(source_items.notes)
            if getattr(source_items, "duration_beats", 0.0) > 0:
                t_tick = int(round(float(source_items.duration_beats) * division))
                fmt0_end_tick = max(fmt0_end_tick or 0, t_tick)
        elif source_items is not None:
            for item in source_items:
                if isinstance(item, MidiTrack):
                    flat.extend(item.notes)
                    if getattr(item, "duration_beats", 0.0) > 0:
                        t_tick = int(round(float(item.duration_beats) * division))
                        fmt0_end_tick = max(fmt0_end_tick or 0, t_tick)
                else:
                    flat.append(item)
        notes_list = flat
        events: List[Tuple[int, int, bytes]] = []

        # Time signature meta events (priority 0)
        events.extend(ts_events)
        events.extend(_build_tempo_events(bpm, tempo_changes, division))
        events.extend(_notes_to_track_events(notes_list, division, midi_bend_range=bend_range))

        track_chunk = _encode_track_events(events, end_tick=fmt0_end_tick)
        header = struct.pack(">4sIHHh", b"MThd", 6, 0, 1, division)
        raw_bytes = header + track_chunk
        if _store_dry_run_midi(output_path_str, raw_bytes):
            return

        os.makedirs(os.path.dirname(os.path.abspath(output_path_str)), exist_ok=True)
        with open(output_path_str, "wb") as f:
            f.write(raw_bytes)
    else:
        # Format 1: Track 0 is Conductor track, Tracks 1..N are stem tracks
        stem_tracks = _coerce_stem_tracks(tracks if tracks is not None else notes)
        cond_end_tick = target_end_tick
        for trk in stem_tracks:
            if getattr(trk, "duration_beats", 0.0) > 0:
                t_tick = int(round(float(trk.duration_beats) * division))
                cond_end_tick = max(cond_end_tick or 0, t_tick)

        cond_events: List[Tuple[int, int, bytes]] = []
        cond_events.append((0, 0, bytes([0xFF, 0x03, 0x09]) + b"Conductor"))

        cond_events.extend(ts_events)
        cond_events.extend(_build_tempo_events(bpm, tempo_changes, division))

        conductor_chunk = _encode_track_events(cond_events, end_tick=cond_end_tick)

        per_track_events = _tracks_to_midi_events(
            [trk.notes for trk in stem_tracks], division, midi_bend_range=bend_range
        )
        all_track_chunks: List[bytes] = []
        for t_idx, (trk, note_events) in enumerate(zip(stem_tracks, per_track_events), start=1):
            trk_events: List[Tuple[int, int, bytes]] = []
            t_name = trk.name or f"Track {t_idx}"
            name_bytes = t_name.encode("utf-8", errors="replace")
            trk_events.append((0, 0, bytes([0xFF, 0x03]) + _encode_vlq(len(name_bytes)) + name_bytes))

            trk_events.extend(note_events)
            trk_end_tick = target_end_tick
            if getattr(trk, "duration_beats", 0.0) > 0:
                t_tick = int(round(float(trk.duration_beats) * division))
                trk_end_tick = max(trk_end_tick or 0, t_tick)

            all_track_chunks.append(_encode_track_events(trk_events, end_tick=trk_end_tick))

        n_tracks = 1 + len(stem_tracks)
        header = struct.pack(">4sIHHh", b"MThd", 6, 1, n_tracks, division)
        raw_bytes = header + conductor_chunk + b"".join(all_track_chunks)
        if _store_dry_run_midi(output_path_str, raw_bytes):
            return

        os.makedirs(os.path.dirname(os.path.abspath(output_path_str)), exist_ok=True)
        with open(output_path_str, "wb") as f:
            f.write(raw_bytes)
