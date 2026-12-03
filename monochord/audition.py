#!/usr/bin/env python3
"""Interactive TUI (`curses`) and headless CLI audition tool for Monochord (`monochord audition`).

Provides:
- Shared table of all canonical native synths and the 15 sound palette recipes
  (+ 2 piano articulations) that feeds `monochord/guides/sounds.md`, the TUI, and CI tests.
- Interactive two-pane `curses` picker (`monochord audition`):
  - Left pane: every canonical native synth and every `guides/sounds.md` recipe.
  - Right pane: synth, notes (name and Hz), active params, and runnable DSL code.
  - Interactive keys: Enter/Space to render & play, register (octave up/down),
    velocity (`amp`), mode (`note` / `chord` / `phrase`), and `a`/`b` reference WAV toggle.
- Non-TTY / headless CLI mode (`monochord audition --list`, `--item piano --note C2`, `--all`):
  renders labelled WAV files and outputs text or JSON telemetry.
"""

import contextlib
import curses
from dataclasses import dataclass, field
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from monochord import (
    chord,
    play,
    run_track,
    sample_instrument,
    sleep,
    use_bpm,
    use_random_seed,
)
from monochord.backend.native.oscillators import SYNTH_ALIASES
from monochord.backend.native.player import _FILE_PLAYERS, play_file
from monochord.core.notes import midi_to_hz, midi_to_note, note_to_midi
from monochord.core.samples import get_sample_instrument, resolve_sample_instrument_dir
from monochord.loudness import analyze_wav

AUDITION_MODES: Tuple[str, ...] = ("note", "chord", "phrase")
VELOCITY_PRESETS: Tuple[float, ...] = (0.15, 0.30, 0.50, 0.75, 0.95)

# Canonical ordering for the native synth audition section.
_CANONICAL_SYNTH_ORDER: Tuple[str, ...] = (
    "sine",
    "tri",
    "saw",
    "dsaw",
    "square",
    "fm",
    "pluck",
    "formant",
    "additive",
    "piano",
    "noise",
    "pink_noise",
)


@dataclass(frozen=True)
class AuditionItem:
    """Definition of one native synth, sound palette recipe, or sample instrument for `monochord audition`."""

    id: str
    title: str
    category: str  # "synth", "recipe", "articulation", or "sample_instrument"
    synth: str
    description: str
    base_note: str = "C4"
    default_mode: str = "note"  # "note", "chord", or "phrase"
    chord_type: str = "major"
    params: Dict[str, Any] = field(default_factory=dict)
    recipe_number: Optional[int] = None
    recipe_name: Optional[str] = None
    roll_step: Optional[float] = None
    pedal_end: Optional[float] = None
    phrase_offsets: Optional[Tuple[Tuple[float, int], ...]] = None
    sample_folder: Optional[str] = None


# Metadata for the 12 canonical native synths
_NATIVE_SYNTH_SPECS: Dict[str, Dict[str, Any]] = {
    "sine": {
        "description": "Pure sinusoidal tone",
        "base_note": "C4",
        "default_mode": "note",
        "chord_type": "major",
        "params": {"attack": 0.01, "sustain": 0.3, "release": 0.4, "amp": 0.5},
    },
    "tri": {
        "description": "Warm hollow triangle wave",
        "base_note": "C4",
        "default_mode": "note",
        "chord_type": "major",
        "params": {"attack": 0.02, "sustain": 0.3, "release": 0.4, "amp": 0.5},
    },
    "saw": {
        "description": "Band-limited PolyBLEP sawtooth",
        "base_note": "C3",
        "default_mode": "note",
        "chord_type": "minor",
        "params": {"attack": 0.01, "sustain": 0.3, "release": 0.4, "cutoff": 90, "amp": 0.45},
    },
    "dsaw": {
        "description": "Detuned dual-sawtooth ensemble",
        "base_note": "A3",
        "default_mode": "chord",
        "chord_type": "minor",
        "params": {"detune": 15, "attack": 0.1, "sustain": 0.6, "release": 0.6, "cutoff": 92, "amp": 0.22},
    },
    "square": {
        "description": "Band-limited square / pulse wave",
        "base_note": "C3",
        "default_mode": "note",
        "chord_type": "minor",
        "params": {"pulse_width": 0.5, "attack": 0.01, "sustain": 0.25, "release": 0.35, "cutoff": 88, "amp": 0.4},
    },
    "fm": {
        "description": "2-operator FM synthesis",
        "base_note": "C4",
        "default_mode": "note",
        "chord_type": "major",
        "params": {"mod_ratio": 2.0, "mod_index": 2.0, "attack": 0.01, "sustain": 0.25, "release": 0.45, "amp": 0.45},
    },
    "pluck": {
        "description": "Karplus-Strong plucked string",
        "base_note": "A3",
        "default_mode": "note",
        "chord_type": "minor",
        "params": {"pluck_decay": 2.0, "release": 0.8, "amp": 0.5},
    },
    "formant": {
        "description": "Vocal formant filter synth",
        "base_note": "A3",
        "default_mode": "note",
        "chord_type": "major",
        "params": {"vowel": "a", "attack": 0.05, "sustain": 0.35, "release": 0.3, "amp": 0.4},
    },
    "additive": {
        "description": "Modal / harmonic additive synth",
        "base_note": "C4",
        "default_mode": "note",
        "chord_type": "major",
        "params": {"partials": (1.0, 0.5, 0.25, 0.125), "attack": 0.01, "sustain": 0.3, "release": 0.4, "amp": 0.45},
    },
    "piano": {
        "description": "Modal acoustic piano with hammer transient",
        "base_note": "C4",
        "default_mode": "note",
        "chord_type": "major",
        "params": {"brightness": 0.5, "sustain": 0.3, "release": 0.6, "amp": 0.5},
    },
    "noise": {
        "description": "White noise generator (filtered grain)",
        "base_note": "C4",
        "default_mode": "note",
        "chord_type": "major",
        "params": {"attack": 0.01, "sustain": 0.2, "release": 0.3, "cutoff": 95, "amp": 0.25},
    },
    "pink_noise": {
        "description": "1/f pink noise generator (warm filtered grain)",
        "base_note": "C4",
        "default_mode": "note",
        "chord_type": "major",
        "params": {"attack": 0.01, "sustain": 0.2, "release": 0.3, "cutoff": 95, "amp": 0.3},
    },
}


# Single source of truth for the 15 Sound Palette recipes + 2 Piano Articulations in `monochord/guides/sounds.md`
RECIPE_ITEMS: Tuple[AuditionItem, ...] = (
    AuditionItem(
        id="acoustic_piano",
        title="1. Acoustic Piano",
        recipe_number=1,
        recipe_name="Acoustic Piano",
        category="recipe",
        synth="piano",
        description="unison strings, hammer transient, two-stage decay",
        base_note="C4",
        default_mode="note",
        chord_type="major7",
        params={"brightness": 0.55, "sustain": 0.5, "release": 1.5, "amp": 0.5},
    ),
    AuditionItem(
        id="rhodes",
        title="2. Rhodes / Electric Piano",
        recipe_number=2,
        recipe_name="Rhodes / Electric Piano",
        category="recipe",
        synth="fm",
        description="2-op FM with bright tine transient decaying to warm body",
        base_note="E4",
        default_mode="note",
        chord_type="minor7",
        params={
            "mod_ratio": 1.0,
            "mod_index": 0.6,
            "mod_index_peak": 2.8,
            "mod_decay": 0.18,
            "decay": 0.4,
            "sustain_level": 0.5,
            "release": 1.2,
            "amp": 0.45,
        },
    ),
    AuditionItem(
        id="drawbar_organ",
        title="3. Drawbar Organ",
        recipe_number=3,
        recipe_name="Drawbar Organ",
        category="recipe",
        synth="additive",
        description="additive harmonic drawbars with instant key-click attack",
        base_note="C4",
        default_mode="chord",
        chord_type="major7",
        params={
            "partials": (1.0, 0.8, 0.9, 0.6, 0.0, 0.4, 0.0, 0.3),
            "attack": 0.01,
            "sustain": 1.2,
            "release": 0.08,
            "amp": 0.12,
        },
    ),
    AuditionItem(
        id="upright_bass",
        title="4. Upright Acoustic Bass",
        recipe_number=4,
        recipe_name="Upright Acoustic Bass",
        category="recipe",
        synth="saw",
        description="saw with woody pluck filter envelope and subtle finger vibrato",
        base_note="C2",
        default_mode="note",
        chord_type="minor7",
        params={
            "attack": 0.01,
            "release": 0.8,
            "cutoff": 56,
            "cutoff_peak": 78,
            "cutoff_decay": 0.12,
            "vibrato_rate": 4.5,
            "vibrato_depth": 0.15,
            "vibrato_delay": 0.15,
            "amp": 0.6,
        },
    ),
    AuditionItem(
        id="sub_bass_808",
        title="5. 808 Sub Bass",
        recipe_number=5,
        recipe_name="808 Sub Bass",
        category="recipe",
        synth="sine",
        description="sine with fast pitch-drop punch and long sub sustain",
        base_note="C1",
        default_mode="note",
        chord_type="power",
        params={"slide": -12, "slide_dur": 0.08, "sustain": 0.4, "release": 1.2, "amp": 0.75},
    ),
    AuditionItem(
        id="acid_bass_303",
        title="6. Acid Bass / 303",
        recipe_number=6,
        recipe_name="Acid Bass / 303",
        category="recipe",
        synth="saw",
        description="saw with high-resonance filter envelope snap",
        base_note="C2",
        default_mode="note",
        chord_type="minor",
        params={"release": 0.25, "cutoff": 52, "cutoff_peak": 108, "cutoff_decay": 0.14, "res": 0.75, "amp": 0.55},
    ),
    AuditionItem(
        id="brass_stab",
        title="7. Brass Stab / Horn Section",
        recipe_number=7,
        recipe_name="Brass Stab / Horn Section",
        category="recipe",
        synth="saw",
        description="saw chord with bright filter envelope blare",
        base_note="F3",
        default_mode="chord",
        chord_type="minor7",
        params={
            "attack": 0.03,
            "sustain": 0.3,
            "release": 0.25,
            "cutoff": 74,
            "cutoff_peak": 104,
            "cutoff_decay": 0.2,
            "res": 0.2,
            "amp": 0.12,
        },
    ),
    AuditionItem(
        id="warm_strings",
        title="8. Warm Strings Pad",
        recipe_number=8,
        recipe_name="Warm Strings Pad",
        category="recipe",
        synth="dsaw",
        description="detuned dual-saw ensemble with slow bow attack",
        base_note="A3",
        default_mode="chord",
        chord_type="minor7",
        params={"detune": 18, "attack": 0.6, "sustain": 1.5, "release": 1.5, "cutoff": 82, "amp": 0.08},
    ),
    AuditionItem(
        id="marimba",
        title="9. Marimba / Wooden Mallet",
        recipe_number=9,
        recipe_name="Marimba / Wooden Mallet",
        category="recipe",
        synth="additive",
        description="hollow 1st + 4th overtone bar with fast upper-partial damping",
        base_note="G4",
        default_mode="note",
        chord_type="major",
        params={
            "partials": (1.0, 0.05, 0.02, 0.35),
            "inharmonicity": 0.002,
            "partial_decay": 6.0,
            "release": 0.45,
            "amp": 0.5,
        },
    ),
    AuditionItem(
        id="tubular_bell",
        title="10. Tubular Bell / Metallic Chime",
        recipe_number=10,
        recipe_name="Tubular Bell / Metallic Chime",
        category="recipe",
        synth="fm",
        description="inharmonic 1:3.5 FM ratio with decaying strike brilliance",
        base_note="C5",
        default_mode="note",
        chord_type="major",
        params={
            "mod_ratio": 3.5,
            "mod_index": 1.8,
            "mod_index_peak": 5.5,
            "mod_decay": 0.4,
            "release": 2.2,
            "amp": 0.35,
        },
    ),
    AuditionItem(
        id="glass_harp",
        title="11. Glass Harp / Bowed Crystal",
        recipe_number=11,
        recipe_name="Glass Harp / Bowed Crystal",
        category="recipe",
        synth="additive",
        description="slightly stretched partials with soft rubbed onset",
        base_note="E5",
        default_mode="note",
        chord_type="minor",
        params={
            "partials": (1.0, 0.3, 0.15, 0.08),
            "inharmonicity": 0.0008,
            "partial_decay": 1.5,
            "attack": 0.35,
            "sustain": 0.8,
            "release": 1.5,
            "amp": 0.35,
        },
    ),
    AuditionItem(
        id="acoustic_guitar",
        title="12. Acoustic Guitar / Harp Pluck",
        recipe_number=12,
        recipe_name="Acoustic Guitar / Harp Pluck",
        category="recipe",
        synth="pluck",
        description="register-uniform Karplus-Strong string",
        base_note="A3",
        default_mode="note",
        chord_type="minor",
        params={"pluck_decay": 2.8, "release": 1.5, "amp": 0.5},
    ),
    AuditionItem(
        id="flute",
        title="13. Flute / Woodwind",
        recipe_number=13,
        recipe_name="Flute / Woodwind",
        category="recipe",
        synth="tri",
        description="filtered triangle wave with soft breath attack and delayed vibrato",
        base_note="D5",
        default_mode="note",
        chord_type="minor",
        params={
            "attack": 0.08,
            "sustain": 0.8,
            "release": 0.3,
            "cutoff": 92,
            "vibrato_rate": 5.2,
            "vibrato_depth": 0.25,
            "vibrato_delay": 0.3,
            "vibrato_onset": 0.3,
            "amp": 0.4,
        },
    ),
    AuditionItem(
        id="choir",
        title="14. Choir / Vocal Pad",
        recipe_number=14,
        recipe_name="Choir / Vocal Pad",
        category="recipe",
        synth="formant",
        description="formant vowel chord with gentle onset and natural vibrato",
        base_note="C4",
        default_mode="chord",
        chord_type="major",
        params={
            "vowel": "o",
            "attack": 0.25,
            "sustain": 1.5,
            "release": 1.2,
            "vibrato_rate": 5.0,
            "vibrato_depth": 0.2,
            "vibrato_delay": 0.4,
            "amp": 0.1,
        },
    ),
    AuditionItem(
        id="shaker",
        title="15. Percussive Shaker / Brushed Hat",
        recipe_number=15,
        recipe_name="Percussive Shaker / Brushed Hat",
        category="recipe",
        synth="pink_noise",
        description="filtered pink-noise grain",
        base_note="C4",
        default_mode="note",
        chord_type="major",
        params={"attack": 0.005, "release": 0.08, "cutoff": 105, "amp": 0.25},
    ),
    AuditionItem(
        id="bowed_violin",
        title="16. Bowed Violin / Cello",
        recipe_number=16,
        recipe_name="Bowed Violin / Cello",
        category="recipe",
        synth="saw",
        description="saw through fixed violin body resonance with bow-rosin noise and delayed vibrato",
        base_note="A4",
        default_mode="note",
        chord_type="minor",
        params={
            "body": "violin",
            "noise": 0.08,
            "noise_cutoff": 2800,
            "attack": 0.18,
            "sustain": 1.0,
            "release": 0.4,
            "cutoff": 92,
            "vibrato_rate": 5.5,
            "vibrato_depth": 0.25,
            "vibrato_delay": 0.25,
            "vibrato_onset": 0.3,
            "amp": 0.45,
        },
    ),
    AuditionItem(
        id="piano_rolled_chord",
        title="17. Piano Rolled Chord",
        recipe_number=17,
        recipe_name="Piano Rolled Chord",
        category="articulation",
        synth="piano",
        description="arpeggiated Cmaj7 chord bloom (0.04-beat micro-offset)",
        base_note="C4",
        default_mode="chord",
        chord_type="major7",
        params={"sustain": 0.8, "release": 1.2, "amp": 0.22},
        roll_step=0.04,
    ),
    AuditionItem(
        id="piano_sustain_pedal",
        title="18. Piano Sustain Pedal Phrase",
        recipe_number=18,
        recipe_name="Piano Sustain Pedal Phrase",
        category="articulation",
        synth="piano",
        description="notes held through a shared pedal-up beat (release = pedal_end - onset_b)",
        base_note="C3",
        default_mode="phrase",
        chord_type="major7",
        params={"amp": 0.3},
        pedal_end=4.0,
        phrase_offsets=((0.0, 0), (0.5, 7), (1.0, 16), (1.5, 19), (2.0, 23)),
    ),
)


def _get_canonical_synths() -> List[str]:
    """Returns all canonical native synths in audition order, verified against SYNTH_ALIASES."""
    all_canonical = set(SYNTH_ALIASES.values())
    ordered = [s for s in _CANONICAL_SYNTH_ORDER if s in all_canonical]
    for s in sorted(all_canonical):
        if s not in ordered:
            ordered.append(s)
    return ordered


def get_synth_items() -> List[AuditionItem]:
    """Returns AuditionItem entries for every canonical native synth."""
    items: List[AuditionItem] = []
    for synth_name in _get_canonical_synths():
        spec = _NATIVE_SYNTH_SPECS.get(
            synth_name,
            {
                "description": f"Native synth '{synth_name}'",
                "base_note": "C4",
                "default_mode": "note",
                "chord_type": "major",
                "params": {"attack": 0.02, "sustain": 0.3, "release": 0.4, "amp": 0.45},
            },
        )
        items.append(
            AuditionItem(
                id=synth_name,
                title=synth_name,
                category="synth",
                synth=synth_name,
                description=spec["description"],
                base_note=spec["base_note"],
                default_mode=spec["default_mode"],
                chord_type=spec["chord_type"],
                params=dict(spec["params"]),
            )
        )
    return items


def get_audition_items() -> List[AuditionItem]:
    """Returns all audition items: canonical native synths followed by `guides/sounds.md` recipes."""
    return get_synth_items() + list(RECIPE_ITEMS)


def _fmt_val(v: Any) -> str:
    return f'"{v}"' if isinstance(v, str) else repr(v)


def _format_play_call(target_expr: str, synth: str, params: Dict[str, Any], max_width: int = 96) -> str:
    """Formats a `play(...)` call, wrapping onto continuation lines if needed."""
    parts = [target_expr, f'synth="{synth}"'] + [f"{k}={_fmt_val(v)}" for k, v in params.items()]
    single = f"play({', '.join(parts)})"
    if len(single) <= max_width:
        return single
    lines: List[str] = []
    current = f"play({parts[0]}"
    for part in parts[1:]:
        candidate = f"{current}, {part}"
        if len(candidate) > 88 and current != f"play({parts[0]}":
            lines.append(current + ",")
            current = "     " + part
        else:
            current = candidate
    lines.append(current + ")")
    return "\n".join(lines)


def format_recipe_guide_entry(item: AuditionItem) -> str:
    """Formats a single recipe entry exactly as it appears in `monochord/guides/sounds.md`."""
    if item.id == "piano_rolled_chord":
        kw = ", ".join(f"{k}={v!r}" for k, v in item.params.items())
        return (
            f'for n in chord("{item.base_note}", "{item.chord_type}"):\n'
            f'    play(n, synth="{item.synth}", {kw})\n'
            f"    sleep({item.roll_step!r})"
        )
    if item.id == "piano_sustain_pedal":
        base_m = int(round(note_to_midi(item.base_note)))
        pairs = ", ".join(
            f'({onset_b!r}, "{midi_to_note(round(base_m + semitones))}")'
            for onset_b, semitones in (item.phrase_offsets or ())
        )
        amp_val = item.params.get("amp", 0.3)
        return (
            f"pedal_end = {item.pedal_end!r}\n"
            f"for onset_b, n in [{pairs}]:\n"
            f'    play(n, synth="{item.synth}", release=pedal_end - onset_b, amp={amp_val!r})\n'
            f"    sleep(0.5)"
        )
    target_expr = (
        f'chord("{item.base_note}", "{item.chord_type}")'
        if item.default_mode == "chord"
        else f'"{item.base_note}"'
    )
    header = f"# {item.recipe_number}. {item.recipe_name} ({item.description})"
    call = _format_play_call(target_expr, item.synth, item.params)
    return f"{header}\n{call}\nsleep(0.5)"


def format_sounds_guide_recipes_block() -> str:
    """Returns the Python code block of the 15 instrument recipes for `monochord/guides/sounds.md`."""
    entries = [format_recipe_guide_entry(it) for it in RECIPE_ITEMS if it.category == "recipe"]
    return "\n\n".join(entries)


def build_sample_instrument_audition_item(folder: str) -> AuditionItem:
    """Builds an `AuditionItem` for a multi-sample instrument folder (`sample_instrument`)."""
    inst = get_sample_instrument(folder)
    folder_label = os.path.basename(inst.folder.rstrip("/\\")) or "instrument"
    slug = re.sub(r"[^a-z0-9]+", "_", folder_label.lower()).strip("_") or "instrument"
    display_folder = f"{folder_label}/"
    pitches_preview = ", ".join(midi_to_note(round(p)) for p in inst.pitches[:6])
    if len(inst.pitches) > 6:
        pitches_preview += ", ..."
    vel_layers = max(len(inst.by_pitch[p]) for p in inst.pitches)
    if inst.pitches[0] - 12 <= 60 <= inst.pitches[-1] + 12:
        base_note = "C4"
    else:
        median_midi = inst.pitches[len(inst.pitches) // 2]
        base_note = midi_to_note(round(median_midi))
    desc = (
        f"{len(inst.regions)} WAV region(s) across {len(inst.pitches)} pitch(es) "
        f"({pitches_preview}), up to {vel_layers} velocity layer(s)"
    )
    return AuditionItem(
        id=f"sampler:{slug}",
        title=f"Sample Instrument: {display_folder}",
        category="sample_instrument",
        synth=f"sample_instrument({display_folder!r})",
        description=desc,
        base_note=base_note,
        default_mode="note",
        chord_type="major",
        params={"amp": 0.6, "release": 0.5},
        sample_folder=inst.folder,
    )


def resolve_audition_item(query: str) -> AuditionItem:
    """Resolves a CLI `--item` query to an `AuditionItem`, or raises `ValueError` with valid choices."""
    items = get_audition_items()
    q = str(query).strip()
    q_lower = q.lower()
    q_slug = re.sub(r"[^a-z0-9]+", "_", q_lower).strip("_")

    # 0. Explicit directory path or trailing slash -> multi-sample instrument folder
    if q.endswith(("/", "\\")) or os.path.isdir(q):
        return build_sample_instrument_audition_item(q)

    # 1. Exact ID or title match
    for it in items:
        if it.id.lower() == q_lower or it.title.lower() == q_lower:
            return it
        if it.recipe_name and it.recipe_name.lower() == q_lower:
            return it

    # 2. Synth alias match (e.g. "prophet" -> "dsaw", "beep" -> "sine")
    if q_lower in SYNTH_ALIASES:
        canonical = SYNTH_ALIASES[q_lower]
        for it in items:
            if it.category == "synth" and it.id == canonical:
                return it

    # 3. Recipe number match (e.g. "1", "#1", "recipe 1")
    num_match = re.match(r"^(?:recipe[_\s-]*)?#?(\d+)$", q_lower)
    if num_match:
        r_num = int(num_match.group(1))
        for it in items:
            if it.recipe_number == r_num:
                return it

    # 4. Normalized slug / substring match on id or title
    for it in items:
        it_slug = re.sub(r"[^a-z0-9]+", "_", it.title.lower()).strip("_")
        if q_slug and (q_slug == it.id or q_slug in it.id or q_slug in it_slug):
            return it

    # 5. Fallback: check if query resolves to a multi-sample instrument folder
    with contextlib.suppress(FileNotFoundError, ValueError):
        resolve_sample_instrument_dir(q)
        return build_sample_instrument_audition_item(q)

    valid_ids = [it.id for it in items]
    raise ValueError(
        f"Unknown audition item {query!r}. Valid items: {', '.join(valid_ids)}"
    )


def resolve_item_cue(
    item: AuditionItem,
    note_override: Optional[Union[str, int, float]] = None,
    octave_shift: int = 0,
    amp_override: Optional[float] = None,
    mode_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Computes the exact notes (name & Hz), parameters, DSL code, and play callable for an item."""
    if mode_override is not None and mode_override not in AUDITION_MODES:
        raise ValueError(
            f"Unknown audition mode {mode_override!r}. Valid choices: {', '.join(AUDITION_MODES)}"
        )
    mode = mode_override or item.default_mode

    # Resolve base MIDI and octave transposition, clamped to C0..C8 (12..108)
    raw_base = note_override if note_override is not None else item.base_note
    base_midi = note_to_midi(raw_base) + int(octave_shift) * 12.0
    base_midi = max(12.0, min(108.0, base_midi))
    if note_override is None and octave_shift == 0:
        root_note = item.base_note
    elif isinstance(note_override, str) and octave_shift == 0:
        root_note = note_override.strip()
        if root_note.startswith(":"):
            root_note = midi_to_note(round(base_midi))
        else:
            root_note = root_note[0].upper() + root_note[1:]
    else:
        root_note = midi_to_note(round(base_midi))

    # Resolve velocity (`amp`), automatically balancing if mode changed between note and chord
    base_amp = float(item.params.get("amp", 0.45))
    if amp_override is not None:
        val_amp = float(amp_override)
        if not (0.0 < val_amp <= 2.0):
            raise ValueError(f"amp must be in (0.0, 2.0], got {amp_override!r}")
        effective_amp = round(val_amp, 3)
    elif mode != item.default_mode:
        if mode == "chord" and item.default_mode != "chord":
            effective_amp = round(max(0.05, base_amp * 0.45), 2)
        elif mode != "chord" and item.default_mode == "chord":
            effective_amp = round(min(0.6, base_amp * 2.5), 2)
        else:
            effective_amp = base_amp
    else:
        effective_amp = base_amp

    effective_params = dict(item.params)
    effective_params["amp"] = effective_amp

    # Build notes list (with name, midi, and Hz), code string, and playback callable
    notes_info: List[Dict[str, Any]] = []

    if item.sample_folder is not None:
        inst = get_sample_instrument(item.sample_folder)
        folder_label = (os.path.basename(inst.folder.rstrip("/\\")) or "instrument") + "/"
        if mode == "note":
            hz = round(midi_to_hz(base_midi), 1)
            region, semi_shift = inst.select(base_midi, effective_amp)
            rate_shift = 2.0 ** (semi_shift / 12.0)
            sample_name = os.path.basename(region.path)
            notes_info.append(
                {
                    "note": root_note,
                    "midi": float(base_midi),
                    "hz": hz,
                    "sample": sample_name,
                    "rate": round(rate_shift, 4),
                }
            )
            notes_summary = f"{root_note} ({hz:.1f} Hz -> {sample_name} @ {rate_shift:.3f}x)"
            kw = ", ".join(f"{k}={_fmt_val(v)}" for k, v in effective_params.items())
            code = f"# {item.title} ({item.description})\nsample_instrument({folder_label!r}, {root_note!r}, {kw})"
            hold_beats = max(
                0.75,
                float(effective_params.get("attack", 0.0))
                + float(effective_params.get("decay", 0.0))
                + float(effective_params.get("sustain", 0.35))
                + min(1.5, float(effective_params.get("release", 0.5))),
            )

            def _play_fn() -> None:
                sample_instrument(item.sample_folder, root_note, **effective_params)
                sleep(round(hold_beats, 2))

        elif mode == "chord":
            ch_midis = chord(root_note, item.chord_type)
            for m in ch_midis:
                n_name = midi_to_note(round(m))
                hz = round(midi_to_hz(m), 1)
                region, semi_shift = inst.select(m, effective_amp)
                rate_shift = 2.0 ** (semi_shift / 12.0)
                notes_info.append(
                    {
                        "note": n_name,
                        "midi": float(m),
                        "hz": hz,
                        "sample": os.path.basename(region.path),
                        "rate": round(rate_shift, 4),
                    }
                )
            notes_joined = ", ".join(
                f"{n['note']} ({n['hz']:.1f} Hz -> {n['sample']})" for n in notes_info
            )
            notes_summary = f"{root_note} {item.chord_type}: {notes_joined}"
            kw = ", ".join(f"{k}={_fmt_val(v)}" for k, v in effective_params.items())
            code = (
                f"# {item.title} ({item.description})\n"
                f'sample_instrument({folder_label!r}, chord("{root_note}", "{item.chord_type}"), {kw})'
            )
            hold_beats = max(
                1.0,
                float(effective_params.get("attack", 0.0))
                + float(effective_params.get("decay", 0.0))
                + float(effective_params.get("sustain", 0.5))
                + min(1.5, float(effective_params.get("release", 0.5))),
            )

            def _play_fn() -> None:
                sample_instrument(
                    item.sample_folder,
                    chord(root_note, item.chord_type),
                    **effective_params,
                )
                sleep(round(hold_beats, 2))

        else:  # mode == "phrase"
            third = 3 if "min" in item.chord_type else 4
            intervals = (0, third, 7)
            phrase_notes: List[str] = []
            for semi in intervals:
                m_val = max(12.0, min(108.0, base_midi + semi))
                n_name = midi_to_note(round(m_val))
                hz = round(midi_to_hz(m_val), 1)
                region, semi_shift = inst.select(m_val, effective_amp)
                rate_shift = 2.0 ** (semi_shift / 12.0)
                notes_info.append(
                    {
                        "note": n_name,
                        "midi": float(m_val),
                        "hz": hz,
                        "sample": os.path.basename(region.path),
                        "rate": round(rate_shift, 4),
                    }
                )
                phrase_notes.append(n_name)
            notes_summary = " -> ".join(
                f"{n['note']} ({n['hz']:.1f} Hz -> {n['sample']})" for n in notes_info
            )
            phrase_params = dict(effective_params)
            kw = ", ".join(f"{k}={v!r}" for k, v in phrase_params.items())
            notes_list_expr = "[" + ", ".join(f'"{n}"' for n in phrase_notes) + "]"
            code = (
                f"for n in {notes_list_expr}:\n"
                f"    sample_instrument({folder_label!r}, n, {kw})\n"
                f"    sleep(0.35)"
            )

            def _play_fn() -> None:
                for n_str in phrase_notes:
                    sample_instrument(item.sample_folder, n_str, **phrase_params)
                    sleep(0.35)
                sleep(0.5)

    elif mode == "note":
        hz = round(midi_to_hz(base_midi), 1)
        notes_info.append({"note": root_note, "midi": float(base_midi), "hz": hz})
        notes_summary = f"{root_note} ({hz:.1f} Hz)"
        call_str = _format_play_call(f'"{root_note}"', item.synth, effective_params)
        if item.category == "recipe" and item.default_mode == "note":
            header = f"# {item.recipe_number}. {item.recipe_name} ({item.description})"
            code = f"{header}\n{call_str}\nsleep(0.5)"
        else:
            code = f"# {item.title} ({item.description})\n{call_str}"

        hold_beats = max(
            0.5,
            float(effective_params.get("attack", 0.01))
            + float(effective_params.get("decay", 0.0))
            + float(effective_params.get("sustain", 0.25))
            + min(1.5, float(effective_params.get("release", 0.4))),
        )

        def _play_fn() -> None:
            play(root_note, synth=item.synth, **effective_params)
            sleep(round(hold_beats, 2))

    elif mode == "chord":
        ch_midis = chord(root_note, item.chord_type)
        for m in ch_midis:
            n_name = midi_to_note(round(m))
            hz = round(midi_to_hz(m), 1)
            notes_info.append({"note": n_name, "midi": float(m), "hz": hz})
        notes_joined = ", ".join(f"{n['note']} ({n['hz']:.1f} Hz)" for n in notes_info)
        notes_summary = f"{root_note} {item.chord_type}: {notes_joined}"

        if item.roll_step is not None:
            kw = ", ".join(f"{k}={v!r}" for k, v in effective_params.items())
            code = (
                f'for n in chord("{root_note}", "{item.chord_type}"):\n'
                f'    play(n, synth="{item.synth}", {kw})\n'
                f"    sleep({item.roll_step!r})"
            )

            def _play_fn() -> None:
                for n in chord(root_note, item.chord_type):
                    play(n, synth=item.synth, **effective_params)
                    sleep(float(item.roll_step or 0.04))
                sleep(1.5)

        else:
            target_expr = f'chord("{root_note}", "{item.chord_type}")'
            call_str = _format_play_call(target_expr, item.synth, effective_params)
            if item.category == "recipe" and item.default_mode == "chord":
                header = f"# {item.recipe_number}. {item.recipe_name} ({item.description})"
                code = f"{header}\n{call_str}\nsleep(0.5)"
            else:
                code = f"# {item.title} ({item.description})\n{call_str}"

            hold_beats = max(
                0.75,
                float(effective_params.get("attack", 0.01))
                + float(effective_params.get("decay", 0.0))
                + float(effective_params.get("sustain", 0.4))
                + min(1.5, float(effective_params.get("release", 0.5))),
            )

            def _play_fn() -> None:
                play(chord(root_note, item.chord_type), synth=item.synth, **effective_params)
                sleep(round(hold_beats, 2))

    else:  # mode == "phrase"
        if item.phrase_offsets is not None and item.pedal_end is not None:
            base_m = int(round(base_midi))
            pairs_list: List[Tuple[float, str]] = []
            for beat_pos, semitones in item.phrase_offsets:
                m_val = max(12, min(108, base_m + semitones))
                n_name = midi_to_note(round(m_val))
                hz = round(midi_to_hz(m_val), 1)
                notes_info.append({"note": n_name, "midi": float(m_val), "hz": hz, "beat": beat_pos})
                pairs_list.append((beat_pos, n_name))
            notes_summary = " -> ".join(f"{n['note']} ({n['hz']:.1f} Hz)" for n in notes_info)
            pairs_expr = ", ".join(f'({b!r}, "{n}")' for b, n in pairs_list)
            code = (
                f"pedal_end = {item.pedal_end!r}\n"
                f"for onset_b, n in [{pairs_expr}]:\n"
                f'    play(n, synth="{item.synth}", release=pedal_end - onset_b, amp={effective_amp!r})\n'
                f"    sleep(0.5)"
            )

            def _play_fn() -> None:
                pedal_end = float(item.pedal_end or 4.0)
                for beat_pos, n_str in pairs_list:
                    play(n_str, synth=item.synth, release=pedal_end - beat_pos, amp=effective_amp)
                    sleep(0.5)
                sleep(1.0)

        else:
            # Short 3-note melodic phrase (root -> 3rd -> 5th)
            third = 3 if "min" in item.chord_type else 4
            intervals = (0, third, 7)
            phrase_notes: List[str] = []
            for semi in intervals:
                m_val = max(12.0, min(108.0, base_midi + semi))
                n_name = midi_to_note(round(m_val))
                hz = round(midi_to_hz(m_val), 1)
                notes_info.append({"note": n_name, "midi": float(m_val), "hz": hz})
                phrase_notes.append(n_name)
            notes_summary = " -> ".join(f"{n['note']} ({n['hz']:.1f} Hz)" for n in notes_info)
            phrase_params = dict(effective_params)
            if "sustain" in phrase_params and float(phrase_params["sustain"]) > 0.4:
                phrase_params["sustain"] = 0.35
            if "release" in phrase_params and float(phrase_params["release"]) > 0.6:
                phrase_params["release"] = 0.5
            kw = ", ".join(f"{k}={v!r}" for k, v in phrase_params.items())
            notes_list_expr = "[" + ", ".join(f'"{n}"' for n in phrase_notes) + "]"
            code = (
                f"for n in {notes_list_expr}:\n"
                f'    play(n, synth="{item.synth}", {kw})\n'
                f"    sleep(0.35)"
            )

            def _play_fn() -> None:
                for n_str in phrase_notes:
                    play(n_str, synth=item.synth, **phrase_params)
                    sleep(0.35)
                sleep(0.5)

    aliases = [a for a, c in sorted(SYNTH_ALIASES.items()) if c == item.synth and a != item.synth]

    return {
        "id": item.id,
        "title": item.title,
        "category": item.category,
        "synth": item.synth,
        "aliases": aliases,
        "description": item.description,
        "mode": mode,
        "default_mode": item.default_mode,
        "root_note": root_note,
        "base_note": item.base_note,
        "octave": int(octave_shift),
        "amp": effective_amp,
        "notes": notes_info,
        "notes_summary": notes_summary,
        "params": effective_params,
        "code": code,
        "play_fn": _play_fn,
    }


def render_audition_item(
    item: Union[str, AuditionItem],
    output_file: Optional[str] = None,
    note: Optional[Union[str, int, float]] = None,
    octave: int = 0,
    amp: Optional[float] = None,
    mode: Optional[str] = None,
    play_after: bool = False,
) -> Dict[str, Any]:
    """Renders a single audition item to a WAV file and returns its report."""
    resolved_item = resolve_audition_item(item) if isinstance(item, str) else item
    cue = resolve_item_cue(
        resolved_item,
        note_override=note,
        octave_shift=octave,
        amp_override=amp,
        mode_override=mode,
    )

    if not output_file:
        mode_suffix = f"_{cue['mode']}" if cue["mode"] != resolved_item.default_mode else ""
        safe_note = re.sub(r"[^A-Za-z0-9_-]", "s", cue["root_note"])
        output_file = f"audition_{resolved_item.id}_{safe_note}{mode_suffix}.wav"
    elif os.path.isdir(output_file):
        mode_suffix = f"_{cue['mode']}" if cue["mode"] != resolved_item.default_mode else ""
        safe_note = re.sub(r"[^A-Za-z0-9_-]", "s", cue["root_note"])
        output_file = os.path.join(output_file, f"audition_{resolved_item.id}_{safe_note}{mode_suffix}.wav")

    out_abs = os.path.abspath(output_file)
    os.makedirs(os.path.dirname(out_abs) or ".", exist_ok=True)

    t0 = time.monotonic()
    buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err_buf):
        with run_track(out_abs, play_after=False) as session:
            use_random_seed(0)
            use_bpm(120.0)
            cue["play_fn"]()
            total_beats = round(session.clock.logical_beats, 3)

    render_ms = round((time.monotonic() - t0) * 1000.0, 1)
    stats = analyze_wav(out_abs, lufs=False)

    if play_after:
        play_file(out_abs)

    return {
        "ok": True,
        "mode": "item",
        "id": resolved_item.id,
        "title": resolved_item.title,
        "category": resolved_item.category,
        "synth": resolved_item.synth,
        "aliases": cue["aliases"],
        "description": resolved_item.description,
        "audition_mode": cue["mode"],
        "root_note": cue["root_note"],
        "octave": cue["octave"],
        "amp": cue["amp"],
        "notes": cue["notes"],
        "notes_summary": cue["notes_summary"],
        "params": {
            k: (list(v) if isinstance(v, tuple) else v) for k, v in cue["params"].items()
        },
        "code": cue["code"],
        "output": out_abs,
        "duration_beats": total_beats,
        "duration_seconds": stats["duration_seconds"],
        "peak": stats["peak"],
        "peak_db": stats["peak_db"],
        "rms_db": stats["rms_db"],
        "centroid_hz": stats["centroid_hz"],
        "crest_db": stats["crest_db"],
        "render_ms": render_ms,
    }


def render_all_audition_items(
    output_dir: str = "audition",
    note: Optional[Union[str, int, float]] = None,
    octave: int = 0,
    amp: Optional[float] = None,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Renders one labelled WAV per audition item into `output_dir` (headless / CI mode)."""
    out_dir_abs = os.path.abspath(output_dir)
    os.makedirs(out_dir_abs, exist_ok=True)
    items = get_audition_items()
    results: List[Dict[str, Any]] = []

    for idx, item in enumerate(items, start=1):
        cue = resolve_item_cue(
            item,
            note_override=note,
            octave_shift=octave,
            amp_override=amp,
            mode_override=mode,
        )
        safe_note = re.sub(r"[^A-Za-z0-9_-]", "s", cue["root_note"])
        wav_name = f"{idx:02d}_{item.category}_{item.id}_{safe_note}.wav"
        wav_path = os.path.join(out_dir_abs, wav_name)
        rep = render_audition_item(
            item,
            output_file=wav_path,
            note=note,
            octave=octave,
            amp=amp,
            mode=mode,
            play_after=False,
        )
        rep["index"] = idx
        results.append(rep)

    return {
        "ok": True,
        "mode": "all",
        "output_dir": out_dir_abs,
        "count": len(results),
        "synths": [r["id"] for r in results if r["category"] == "synth"],
        "recipes": [r["title"] for r in results if r["category"] in ("recipe", "articulation")],
        "items": results,
    }


def format_audition_list(items: Optional[Sequence[AuditionItem]] = None) -> str:
    """Formats a human-readable catalog of all synths and sound recipes for `monochord audition --list`."""
    all_items = list(items) if items is not None else get_audition_items()
    synths = [it for it in all_items if it.category == "synth"]
    recipes = [it for it in all_items if it.category in ("recipe", "articulation")]

    lines = [
        "======================================================================",
        "  Monochord Audition Catalog (`monochord audition`)",
        "======================================================================",
        "",
        f"Part 1 — Native Synths ({len(synths)} canonical synths)",
    ]
    for it in synths:
        cue = resolve_item_cue(it)
        lines.append(
            f"  {it.id:<12s}  {cue['root_note']:<4s} ({cue['notes'][0]['hz']:6.1f} Hz)  "
            f"[{it.default_mode:<6s}]  {it.description}"
        )

    lines.append("")
    lines.append(f"Part 2 — Sound Palette Recipes & Articulations ({len(recipes)} items, `monochord guide sounds`)")
    for it in recipes:
        cue = resolve_item_cue(it)
        lines.append(
            f"  {it.id:<20s}  {it.title:<34s}  ({it.synth:<10s} | {cue['root_note']} {it.default_mode})"
        )

    lines.append("")
    lines.append("Usage:")
    lines.append("  monochord audition                          # interactive curses TUI picker")
    lines.append("  monochord audition --item piano --note C2   # render specific item & note to WAV")
    lines.append("  monochord audition --all -o audition_wavs/  # render one labelled WAV per item")
    return "\n".join(lines)


def format_audition_item_report(report: Dict[str, Any]) -> str:
    """Formats a human-readable summary of a single rendered audition item."""
    params_str = ", ".join(f"{k}={v!r}" for k, v in report["params"].items())
    oct_str = f"{report['octave']:+d}" if report["octave"] else "+0"
    lines = [
        f"Audition: {report['title']}  [{report['category']}]",
        f"  Synth:       {report['synth']} — {report['description']}",
        f"  Settings:    mode={report['audition_mode']} | root={report['root_note']} (octave {oct_str}) | amp={report['amp']}",
        f"  Notes & Hz:  {report['notes_summary']}",
        f"  Params:      {params_str}",
        "  Code:",
    ]
    for code_line in report["code"].splitlines():
        lines.append(f"    {code_line}")
    lines.append(
        f"  Audio:       {report['duration_seconds']:.2f}s | peak={report['peak']:.3f} ({report['peak_db']:.1f} dBFS) | "
        f"RMS={report['rms_db']:.1f} dBFS | centroid={report['centroid_hz']:.1f} Hz"
    )
    lines.append(f"  Output WAV:  {report['output']}")
    return "\n".join(lines)


def format_audition_all_report(report: Dict[str, Any]) -> str:
    """Formats a human-readable summary when rendering all audition items headless."""
    lines = [
        "======================================================================",
        f"  Monochord Headless Audition Render ({report['count']} items)",
        "======================================================================",
    ]
    for item_rep in report["items"]:
        lines.append(
            f"  [{item_rep['index']:02d}] {item_rep['title']:<34s} -> {os.path.basename(item_rep['output']):<38s} "
            f"({item_rep['duration_seconds']:.2f}s, RMS {item_rep['rms_db']:.1f} dB)"
        )
    lines.append("======================================================================")
    lines.append(f"Rendered {report['count']} labelled WAV files to: {report['output_dir']}")
    return "\n".join(lines)


class AuditionState:
    """Interactive state model for `monochord audition` TUI (decoupled from curses for testing)."""

    def __init__(
        self,
        items: Optional[Sequence[AuditionItem]] = None,
        initial_item: Optional[str] = None,
        note_override: Optional[str] = None,
        octave_shift: int = 0,
        amp_override: Optional[float] = None,
        mode_override: Optional[str] = None,
        ref_wav: Optional[str] = None,
        play_callback: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.items: List[AuditionItem] = list(items) if items is not None else get_audition_items()
        self.index: int = 0
        if initial_item:
            target = (
                initial_item
                if isinstance(initial_item, AuditionItem)
                else resolve_audition_item(initial_item)
            )
            for idx, it in enumerate(self.items):
                if it.id == target.id:
                    self.index = idx
                    break
            else:
                self.items.insert(0, target)
                self.index = 0

        self.note_override: Optional[str] = note_override
        self.octave_shift: int = int(octave_shift)
        self.amp_override: Optional[float] = amp_override
        self.mode_override: Optional[str] = mode_override
        self.ref_wav: Optional[str] = os.path.abspath(ref_wav) if ref_wav else None
        self.ab_source: str = "a"  # "a" = Monochord synth/recipe, "b" = reference WAV
        self.status_message: str = "Press Enter or Space to render and play the selected item."
        self.last_report: Optional[Dict[str, Any]] = None
        self.play_callback: Optional[Callable[[str], str]] = play_callback
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="monochord_audition_")

    def cleanup(self) -> None:
        """Removes temporary WAV directory."""
        with contextlib.suppress(Exception):
            self._tmp_dir.cleanup()

    @property
    def current_item(self) -> AuditionItem:
        return self.items[self.index]

    def current_cue(self) -> Dict[str, Any]:
        return resolve_item_cue(
            self.current_item,
            note_override=self.note_override,
            octave_shift=self.octave_shift,
            amp_override=self.amp_override,
            mode_override=self.mode_override,
        )

    def select_delta(self, delta: int) -> None:
        if not self.items:
            return
        new_idx = max(0, min(len(self.items) - 1, self.index + delta))
        if new_idx != self.index:
            self.index = new_idx
            self.note_override = None
            self.amp_override = None
            self.mode_override = None
            cue = self.current_cue()
            self.status_message = f"Selected: {self.current_item.title} ({cue['notes_summary']})"

    def shift_octave(self, delta: int) -> None:
        base_m = note_to_midi(self.note_override or self.current_item.base_note)
        new_oct = self.octave_shift + delta
        if 12.0 <= base_m + new_oct * 12.0 <= 108.0:
            self.octave_shift = new_oct
        cue = self.current_cue()
        self.status_message = f"Register: octave {self.octave_shift:+d} -> {cue['notes_summary']}"

    def adjust_amp(self, delta: float) -> None:
        cur_amp = self.current_cue()["amp"]
        new_amp = round(max(0.05, min(1.0, cur_amp + delta)), 2)
        self.amp_override = new_amp
        self.status_message = f"Velocity (amp): {self.amp_override:.2f}"

    def cycle_velocity_preset(self) -> None:
        cur_amp = self.current_cue()["amp"]
        for preset in VELOCITY_PRESETS:
            if preset > cur_amp + 0.01:
                self.amp_override = preset
                break
        else:
            self.amp_override = VELOCITY_PRESETS[0]
        self.status_message = f"Velocity preset: amp={self.amp_override:.2f}"

    def set_mode(self, mode: Optional[str] = None) -> None:
        if mode is None:
            cur = self.current_cue()["mode"]
            idx = AUDITION_MODES.index(cur)
            self.mode_override = AUDITION_MODES[(idx + 1) % len(AUDITION_MODES)]
        elif mode in AUDITION_MODES:
            self.mode_override = mode
        cue = self.current_cue()
        self.status_message = f"Mode: {cue['mode']} -> {cue['notes_summary']}"

    def set_ab_source(self, source: str) -> None:
        s = source.lower()
        if s == "b":
            if not self.ref_wav:
                self.ab_source = "b"
                self.status_message = "Source [B]: No reference WAV loaded (pass --ref FILE.wav)"
            elif not os.path.isfile(self.ref_wav):
                self.ab_source = "b"
                self.status_message = f"Source [B]: Reference WAV not found: {self.ref_wav}"
            else:
                self.ab_source = "b"
                self.status_message = f"Source [B]: Reference WAV ({os.path.basename(self.ref_wav)})"
        else:
            self.ab_source = "a"
            self.status_message = f"Source [A]: Monochord ({self.current_item.title})"

    def reset_overrides(self) -> None:
        self.note_override = None
        self.octave_shift = 0
        self.amp_override = None
        self.mode_override = None
        self.ab_source = "a"
        cue = self.current_cue()
        self.status_message = f"Reset to defaults: {cue['root_note']} ({cue['mode']}, amp={cue['amp']})"

    def trigger_play(self) -> Optional[Dict[str, Any]]:
        if self.ab_source == "b":
            if not self.ref_wav or not os.path.isfile(self.ref_wav):
                self.status_message = "Cannot play [B]: no reference WAV provided (use --ref FILE.wav)."
                return None
            if self.play_callback is not None:
                player_status = self.play_callback(self.ref_wav)
            else:
                player_status = "played" if play_file(self.ref_wav) else "no system player"
            self.status_message = f"[B] Playing reference WAV: {os.path.basename(self.ref_wav)} ({player_status})"
            return None

        wav_path = os.path.join(self._tmp_dir.name, f"cue_{self.current_item.id}.wav")
        report = render_audition_item(
            self.current_item,
            output_file=wav_path,
            note=self.note_override,
            octave=self.octave_shift,
            amp=self.amp_override,
            mode=self.mode_override,
            play_after=False,
        )
        self.last_report = report
        if self.play_callback is not None:
            player_status = self.play_callback(wav_path)
        else:
            player_status = "played" if play_file(wav_path) else f"saved {os.path.basename(wav_path)}"
        self.status_message = (
            f"Rendered {report['title']} [{report['notes_summary']}] in {report['render_ms']:.0f} ms "
            f"(RMS {report['rms_db']:.1f} dB, peak {report['peak']:.2f}) — {player_status}"
        )
        return report

    def handle_key(self, key: int) -> bool:
        """Processes a keypress. Returns False when the user requests to quit, True otherwise."""
        if key in (ord("q"), ord("Q"), 27):
            return False
        if key in (curses.KEY_UP, ord("k")):
            self.select_delta(-1)
        elif key in (curses.KEY_DOWN, ord("j")):
            self.select_delta(1)
        elif key == curses.KEY_PPAGE:
            self.select_delta(-5)
        elif key == curses.KEY_NPAGE:
            self.select_delta(5)
        elif key in (curses.KEY_HOME, ord("g")):
            self.select_delta(-len(self.items))
        elif key in (curses.KEY_END, ord("G")):
            self.select_delta(len(self.items))
        elif key in (ord("-"), ord("_"), ord("[")):
            self.shift_octave(-1)
        elif key in (ord("+"), ord("="), ord("]")):
            self.shift_octave(1)
        elif key in (ord(","), ord("<"), curses.KEY_LEFT):
            self.adjust_amp(-0.05)
        elif key in (ord("."), ord(">"), curses.KEY_RIGHT):
            self.adjust_amp(0.05)
        elif key in (ord("v"), ord("V")):
            self.cycle_velocity_preset()
        elif key in (ord("m"), ord("M"), 9):  # 'm' or Tab
            self.set_mode(None)
        elif key == ord("n"):
            self.set_mode("note")
        elif key == ord("c"):
            self.set_mode("chord")
        elif key == ord("p"):
            self.set_mode("phrase")
        elif key in (ord("a"), ord("A")):
            self.set_ab_source("a")
        elif key in (ord("b"), ord("B")):
            self.set_ab_source("b")
        elif key in (ord("r"), ord("R")):
            self.reset_overrides()
        elif key in (10, 13, curses.KEY_ENTER, ord(" ")):
            self.trigger_play()
        return True

    def format_left_pane_lines(self) -> List[Tuple[str, Optional[int]]]:
        """Returns `(text, item_index_or_None)` rows for the left pane."""
        rows: List[Tuple[str, Optional[int]]] = []
        sampler_count = sum(1 for it in self.items if it.category == "sample_instrument")
        synth_count = sum(1 for it in self.items if it.category == "synth")
        recipe_count = len(self.items) - synth_count - sampler_count

        current_section: Optional[str] = None
        for idx, it in enumerate(self.items):
            if it.category == "sample_instrument":
                sec = "sampler"
            elif it.category == "synth":
                sec = "synth"
            else:
                sec = "recipe"

            if sec != current_section:
                if current_section is not None:
                    rows.append(("", None))
                current_section = sec
                if sec == "sampler":
                    rows.append((f"── Sample Instruments ({sampler_count}) ──", None))
                elif sec == "synth":
                    rows.append((f"── Native Synths ({synth_count}) ──", None))
                else:
                    rows.append((f"── Sound Palette ({recipe_count}) ──", None))

            prefix = "> " if idx == self.index else "  "
            rows.append((f"{prefix}{it.title}", idx))
        return rows

    def format_right_pane_lines(self) -> List[str]:
        """Returns the formatted inspection lines for the right pane."""
        cue = self.current_cue()
        item = self.current_item
        cat_label = {
            "synth": "Native Synth",
            "recipe": "Sound Palette Recipe (`monochord guide sounds`)",
            "articulation": "Piano Articulation (`monochord guide sounds`)",
            "sample_instrument": "Multi-Sample Instrument (`sample_instrument`)",
        }.get(item.category, item.category)

        alias_str = f"  (aliases: {', '.join(cue['aliases'])})" if cue["aliases"] else ""
        oct_str = f"{cue['octave']:+d}" if cue["octave"] else "+0"
        src_str = (
            "[A] Monochord Synth/Recipe"
            if self.ab_source == "a"
            else f"[B] Reference WAV ({os.path.basename(self.ref_wav) if self.ref_wav else 'none'})"
        )
        params_formatted = ", ".join(f"{k}={v!r}" for k, v in cue["params"].items())

        lines = [
            f"Item:         {item.title}",
            f"Category:     {cat_label}",
            f"Description:  {item.description}",
            f"Synth:        {item.synth}{alias_str}",
            "",
            f"Mode:         {cue['mode']}  (default: {item.default_mode})   [m/n/c/p]",
            f"Register:     {cue['root_note']}  (octave {oct_str}, base {item.base_note})   [-/+ or [/]]",
            f"Velocity:     amp={cue['amp']:.2f}   [,/. or </> or v]",
            f"A/B Source:   {src_str}   [a/b]",
            "",
            "Notes (name & Hz):",
        ]
        for n_info in cue["notes"]:
            beat_prefix = f"beat {n_info['beat']:.1f}: " if "beat" in n_info else ""
            sample_suffix = (
                f" -> {n_info['sample']} (rate {n_info['rate']:.3f}x)"
                if "sample" in n_info
                else ""
            )
            lines.append(
                f"  • {beat_prefix}{n_info['note']:<4s}  ({n_info['hz']:6.1f} Hz, MIDI {n_info['midi']:.0f}){sample_suffix}"
            )

        lines.extend(
            [
                "",
                "Parameters:",
                f"  {params_formatted}",
                "",
                "Code (`song.py` / `monochord guide sounds`):",
            ]
        )
        for code_line in cue["code"].splitlines():
            lines.append(f"  {code_line}")

        if self.last_report and self.last_report.get("id") == item.id:
            rep = self.last_report
            lines.extend(
                [
                    "",
                    "Last Render Telemetry:",
                    f"  Duration: {rep['duration_seconds']:.2f}s ({rep['duration_beats']:.1f} beats) | Rendered in {rep['render_ms']:.0f} ms",
                    f"  Levels:   peak={rep['peak']:.3f} ({rep['peak_db']:.1f} dBFS) | RMS={rep['rms_db']:.1f} dBFS | centroid={rep['centroid_hz']:.1f} Hz",
                ]
            )
        return lines


class _BackgroundPlayer:
    """Non-blocking system audio player (`pw-play`, `aplay`, `paplay`) for interactive TUI."""

    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen] = None
        self._player_cmd: Optional[str] = None
        for candidate in _FILE_PLAYERS:
            if shutil.which(candidate):
                self._player_cmd = candidate
                break

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            with contextlib.suppress(Exception):
                self._proc.terminate()
                self._proc.wait(timeout=0.2)
        self._proc = None

    def play(self, filepath: str) -> str:
        self.stop()
        if not self._player_cmd:
            return "no audio player found (pw-play/aplay)"
        try:
            self._proc = subprocess.Popen(
                [self._player_cmd, filepath],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return f"playing via {self._player_cmd}"
        except OSError as exc:
            return f"playback error: {exc}"


def _draw_tui(stdscr: Any, state: AuditionState) -> None:
    """Renders the two-pane audition UI onto `stdscr`."""
    stdscr.erase()
    height, width = stdscr.getmaxyx()
    if height < 6 or width < 30:
        with contextlib.suppress(curses.error):
            stdscr.addnstr(0, 0, "Monochord Audition: terminal too small", max(1, width - 1))
        stdscr.refresh()
        return

    header = (
        " Monochord Audition | [Enter] Play  [Up/Down] Select  [-/+] Octave  "
        "[,/.] Amp  [m] Mode  [a/b] A/B  [r] Reset  [q] Quit "
    )
    with contextlib.suppress(curses.error):
        stdscr.addnstr(0, 0, header.ljust(width - 1), width - 1, curses.A_REVERSE | curses.A_BOLD)

    body_top = 1
    body_bottom = height - 2
    body_height = max(1, body_bottom - body_top)
    left_width = max(24, min(38, width // 3))
    right_x = left_width + 3
    right_width = max(10, width - right_x - 1)

    # Left pane with automatic scrolling around selected item
    left_rows = state.format_left_pane_lines()
    selected_row_idx = 0
    for r_i, (_, it_idx) in enumerate(left_rows):
        if it_idx == state.index:
            selected_row_idx = r_i
            break

    scroll_top = max(0, min(selected_row_idx - body_height // 2, max(0, len(left_rows) - body_height)))
    for row_offset in range(body_height):
        r_idx = scroll_top + row_offset
        y = body_top + row_offset
        with contextlib.suppress(curses.error):
            stdscr.addch(y, left_width + 1, "|")
        if r_idx >= len(left_rows):
            continue
        text, it_idx = left_rows[r_idx]
        attr = curses.A_NORMAL
        if it_idx is None:
            attr = curses.A_BOLD
        elif it_idx == state.index:
            attr = curses.A_REVERSE | curses.A_BOLD
        with contextlib.suppress(curses.error):
            stdscr.addnstr(y, 1, text.ljust(left_width - 1), left_width - 1, attr)

    # Right pane: item details, notes & Hz, params, and code
    right_lines = state.format_right_pane_lines()
    for row_offset, line in enumerate(right_lines[:body_height]):
        y = body_top + row_offset
        attr = curses.A_BOLD if line.endswith(":") or line.startswith("Item:") else curses.A_NORMAL
        with contextlib.suppress(curses.error):
            stdscr.addnstr(y, right_x, line, right_width, attr)

    # Footer status bar
    footer = f" {state.status_message}"
    with contextlib.suppress(curses.error):
        stdscr.addnstr(height - 1, 0, footer.ljust(width - 1), width - 1, curses.A_REVERSE)

    stdscr.refresh()


def run_audition_tui(
    initial_item: Optional[Union[str, AuditionItem]] = None,
    note: Optional[str] = None,
    octave: int = 0,
    amp: Optional[float] = None,
    mode: Optional[str] = None,
    ref_wav: Optional[str] = None,
) -> int:
    """Launches the interactive `curses` picker for `monochord audition`."""
    player = _BackgroundPlayer()
    state = AuditionState(
        initial_item=initial_item,
        note_override=note,
        octave_shift=octave,
        amp_override=amp,
        mode_override=mode,
        ref_wav=ref_wav,
        play_callback=player.play,
    )

    def _curses_main(stdscr: Any) -> None:
        with contextlib.suppress(curses.error):
            curses.curs_set(0)
        stdscr.keypad(True)
        while True:
            _draw_tui(stdscr, state)
            key = stdscr.getch()
            if key == curses.KEY_RESIZE:
                continue
            if not state.handle_key(key):
                break

    try:
        curses.wrapper(_curses_main)
    finally:
        player.stop()
        state.cleanup()
    return 0


def main(
    list_items: bool = False,
    item: Optional[str] = None,
    sample_instrument_dir: Optional[str] = None,
    note: Optional[str] = None,
    octave: int = 0,
    amp: Optional[float] = None,
    mode: Optional[str] = None,
    ref_wav: Optional[str] = None,
    render_all: bool = False,
    output: Optional[str] = None,
    play_after: Optional[bool] = None,
    as_json: bool = False,
    tui: bool = False,
) -> Dict[str, Any]:
    """Entry point for `monochord audition` CLI and TUI."""
    if list_items:
        items = get_audition_items()
        report: Dict[str, Any] = {
            "ok": True,
            "mode": "list",
            "synths": [it.id for it in items if it.category == "synth"],
            "recipes": [it.title for it in items if it.category in ("recipe", "articulation")],
            "items": [
                {
                    "id": it.id,
                    "title": it.title,
                    "category": it.category,
                    "synth": it.synth,
                    "base_note": it.base_note,
                    "default_mode": it.default_mode,
                    "description": it.description,
                }
                for it in items
            ],
        }
        if as_json:
            print(json.dumps(report, indent=2))
        else:
            print(format_audition_list(items))
        return report

    is_tty = sys.stdin.isatty() and sys.stdout.isatty() and not as_json

    if sample_instrument_dir is not None:
        sampler_item = build_sample_instrument_audition_item(sample_instrument_dir)
        has_cli_render_flags = (
            output is not None
            or play_after is not None
            or note is not None
            or octave != 0
            or amp is not None
            or mode is not None
            or as_json
        )
        if is_tty and (tui or not has_cli_render_flags):
            run_audition_tui(
                initial_item=sampler_item,
                note=note,
                octave=octave,
                amp=amp,
                mode=mode,
                ref_wav=ref_wav,
            )
            return {"ok": True, "mode": "tui"}

        effective_play = False if play_after is None else bool(play_after)
        report = render_audition_item(
            item=sampler_item,
            output_file=output,
            note=note,
            octave=octave,
            amp=amp,
            mode=mode,
            play_after=effective_play,
        )
        if as_json:
            print(json.dumps(report, indent=2))
        else:
            print(format_audition_item_report(report))
        return report

    if item is not None:
        if tui and is_tty:
            run_audition_tui(
                initial_item=item,
                note=note,
                octave=octave,
                amp=amp,
                mode=mode,
                ref_wav=ref_wav,
            )
            return {"ok": True, "mode": "tui"}
        effective_play = False if play_after is None else bool(play_after)
        report = render_audition_item(
            item=item,
            output_file=output,
            note=note,
            octave=octave,
            amp=amp,
            mode=mode,
            play_after=effective_play,
        )
        if as_json:
            print(json.dumps(report, indent=2))
        else:
            print(format_audition_item_report(report))
        return report

    # Non-TTY fallback or explicit `--all`: render one labelled WAV per item
    if render_all or not is_tty:
        out_dir = output or "audition"
        report = render_all_audition_items(
            output_dir=out_dir,
            note=note,
            octave=octave,
            amp=amp,
            mode=mode,
        )
        if as_json:
            print(json.dumps(report, indent=2))
        else:
            print(format_audition_all_report(report))
        return report

    run_audition_tui(
        initial_item=item,
        note=note,
        octave=octave,
        amp=amp,
        mode=mode,
        ref_wav=ref_wav,
    )
    return {"ok": True, "mode": "tui"}


if __name__ == "__main__":
    main()
