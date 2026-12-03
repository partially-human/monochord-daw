#!/usr/bin/env python3
"""Deterministic test harness for Monochord's 10-project simulated user test.

Subcommands:
    prepare  -- Nuke and recreate a fresh `test-automation/` directory and write `draws.json`
                (random style seeds and composer personas; the "temperature" of the run).
    validate -- Validate a 10-project brief specification JSON file.
    init     -- Nuke/prepare `test-automation/` and scaffold all 10 projects (7 single + 3 suites).
    verify   -- Verify rendered WAVs, suite.wav files, and FEEDBACK_<version>.md / FEEDBACK.md reports.
"""

import argparse
import ast
import json
import math
import os
import random
import re
import shutil
import struct
import sys
import wave
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import monochord  # noqa: E402
import monochord.theory  # noqa: E402
from monochord.api_spec import _TOPIC_SUBMODULES  # noqa: E402
from monochord.backend.native.fx import FX_NAMES, _FX_ALIASES  # noqa: E402
from monochord.backend.native.oscillators import SYNTH_ALIASES  # noqa: E402
from monochord.core.midi import MidiNote, MidiTrack, write_midi  # noqa: E402
from monochord.core.notes import note_to_hz  # noqa: E402
from monochord.project import Project, _agent_instructions  # noqa: E402

EXPECTED_TOTAL_PROJECTS = 10
EXPECTED_SINGLE_PROJECTS = 7
EXPECTED_SUITE_PROJECTS = 3
EXPECTED_SUITE_MOVEMENTS = 2
MIN_DURATION_MINUTES = 0.5
MAX_DURATION_MINUTES = 11.0
MAX_TOTAL_DURATION_MINUTES = 48.0
SHORT_THRESHOLD_MINUTES = 1.5
LONG_THRESHOLD_MINUTES = 7.0
MIN_SIMPLE_PROMPTS = 2
MIN_ADVANCED_PROMPTS = 2

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
DRAWS_FILENAME = "draws.json"
FEATURE_USAGE_FILENAME = "feature_usage.json"
CONVERGENCE_FILENAME = "convergence.json"
_SKIP_SCAN_DIRS = {"_backups", "repros", "__pycache__", "render", ".git"}

# Subagent sampling temperature can't be set from agy or claude, so variety is injected here:
# `prepare` draws fresh random combinations from these pools on every run (os.urandom seed unless
# --seed is given). Brief generators that are left to choose copy whatever examples they are shown.
_STYLE_AXES: Dict[str, List[str]] = {
    "tradition": [
        "Andean huayno", "Hindustani dhrupad", "Carnatic kriti", "Javanese gamelan", "Balinese kecak",
        "Japanese gagaku", "Korean sanjo", "Chinese guqin", "Mongolian long song", "Persian dastgah",
        "Turkish fasil", "Arabic maqam", "Ethiopian tizita", "Mande griot", "Congolese rumba",
        "South African mbaqanga", "Malagasy salegy", "Celtic reel", "Sephardic romance", "Fado",
        "Flamenco solea", "Tango nuevo", "Brazilian choro", "Cuban danzon", "Trinidad steelpan calypso",
        "Mississippi delta blues", "Bebop", "Gospel", "Appalachian old-time", "Baroque",
        "Renaissance polyphony", "Romantic lied", "Impressionism", "Minimalism", "Spectralism",
        "Musique concrete", "Detroit techno", "UK garage", "Dub", "Footwork", "Vaporwave",
        "Synthwave", "Shoegaze", "Math rock", "Krautrock", "Bossa nova", "Library music", "Italo disco",
    ],
    "ensemble": [
        "solo instrument", "duo", "string quartet", "brass band", "wind ensemble", "percussion only",
        "voices only", "plucked strings", "keyboards only", "one synth voice and drums", "big band",
        "toy instruments", "bells and metal", "drones and one melody", "full orchestra", "sampled kit",
    ],
    "context": [
        "film cue", "lullaby", "video game menu loop", "work song", "wedding dance", "funeral march",
        "radio jingle", "meditation", "sports anthem", "museum installation", "theatre interlude",
        "late-night radio", "children's TV theme", "procession", "dance floor peak", "rainy-day study",
    ],
    "pulse": [
        "free time", "slow 3/4", "fast 2/4", "6/8 lilt", "5/4", "7/8 (2+2+3)", "9/8 (2+2+2+3)",
        "12/8 shuffle", "half-time groove", "accelerating throughout", "tempo changes per section",
        "polyrhythm 3 against 4", "rubato phrases over a steady drone", "very fast (170+ BPM)",
    ],
    "mood": [
        "joyful", "melancholy", "menacing", "tender", "absurd", "triumphant", "eerie", "nostalgic",
        "restless", "serene", "ecstatic", "bitter-sweet", "mechanical", "playful", "solemn",
    ],
    "twist": [
        "uses only five pitches", "one long crescendo", "call and response", "a non-12-TET tuning",
        "silence is part of the form", "ends unresolved", "a melody that keeps getting interrupted",
        "extreme registers (very low and very high)", "everything derived from one 3-note motif",
        "sounds like it is played in a small room", "a sudden key change", "a loop that slowly decays",
        "the user supplied a MIDI sketch to build on", "imitates a natural sound", "no drums at all",
        "dense: many short notes", "sparse: few long notes", "a deliberate wrong note the user wants kept",
    ],
}

_WORKFLOW_PROFILES: List[Dict[str, str]] = [
    {
        "id": "api_only_impatient",
        "model_tier": "flash",
        "complexity_pref": "simple",
        "persona": (
            "Impatient coder: wants a result in very few iterations and skips narrative guides; "
            "relies on `AGENTS.md`, `monochord api`, and error messages, reporting every error or "
            "docstring that did not immediately say how to fix it."
        ),
        "workflow_rule": (
            "**API-only workflow (no guides)**: Rely ONLY on `AGENTS.md`, `monochord inspect --json`, "
            "`monochord api`, and `check` error messages. Do NOT run `monochord guide <topic>` unless "
            "`check` fails twice on the exact same error (except `guide suite` if assigned a suite). "
            "Report any docstring, default, or error message that forced guesswork."
        ),
    },
    {
        "id": "casual_hobbyist",
        "model_tier": "flash",
        "complexity_pref": "simple",
        "persona": (
            "Casual hobbyist: writes a straightforward, compact script using the starter template "
            "and accepts the first clean render that hits the duration with zero warnings."
        ),
        "workflow_rule": (
            "**Minimal-iteration workflow**: Keep `song.py` simple and direct. Start from `AGENTS.md` "
            "(plus at most one `monochord guide` topic if needed), run `check --audio --json` once or "
            "twice to clear warnings, and render without over-polishing."
        ),
    },
    {
        "id": "sonic_pi_migrant",
        "model_tier": "flash",
        "complexity_pref": "simple",
        "persona": (
            "Sonic Pi / live-coding veteran: writes pattern-driven rings, threads, and sample loops "
            "first and reports every idiom or name where Sonic Pi habits do not carry over."
        ),
        "workflow_rule": (
            "**Pattern-coder workflow**: Structure the piece around rings, rhythmic/step patterns, "
            "and parallel threads as a live coder would. Note any friction between Sonic Pi expectations "
            "and Monochord's timeline, thread, or sample semantics."
        ),
    },
    {
        "id": "guide_literalist",
        "model_tier": "flash",
        "complexity_pref": "simple",
        "persona": (
            "Doc reader: reads relevant `monochord guide <topic>` pages closely, adapts their code "
            "patterns verbatim, and quotes any snippet or explanation that fails, warns, or misleads."
        ),
        "workflow_rule": (
            "**Guide-first workflow**: Read the relevant `monochord guide <topic>` pages before writing "
            "`song.py` and build directly from their documented idioms. Quote any guide claim, unit, or "
            "example that produced a warning or unexpected result."
        ),
    },
    {
        "id": "asset_arranger",
        "model_tier": "pro",
        "complexity_pref": "advanced",
        "persona": (
            "Sample & MIDI arranger: inspects every file in `samples/`, `audio/`, and `midi/` first, "
            "builds expressive multi-layered or MIDI-driven parts around user assets, and probes "
            "looping, velocity layers, release tails, and sustain behavior."
        ),
        "workflow_rule": (
            "**Asset-centric workflow**: Run `monochord inspect --json` first and center the arrangement "
            "on the pre-existing files in `samples/`, `audio/`, and/or `midi/`. Exercise velocity layers, "
            "loop bounds, release tails, or MIDI timing/pedal fidelity thoroughly."
        ),
    },
    {
        "id": "revision_debugger",
        "model_tier": "pro",
        "complexity_pref": "advanced",
        "persona": (
            "Mix & arrangement doctor: diagnoses existing scripts or rough drafts systematically with "
            "`check --json` and windowed `check --audio --section`, fixing warnings, clipping, routing, "
            "and timing drift cleanly."
        ),
        "workflow_rule": (
            "**Diagnostic & revision workflow**: Inspect any existing `song.py` or `REVISION_NOTES.md` "
            "first, run `check --json` and windowed `check --audio --section <name> --json` to isolate "
            "flaws, and verify before/after telemetry improvements."
        ),
    },
    {
        "id": "perfectionist_mixer",
        "model_tier": "pro",
        "complexity_pref": "advanced",
        "persona": (
            "Perfectionist mixer: iterates carefully on section-by-section and per-bus `check --audio` "
            "telemetry (LUFS arc, LRA, climax headroom, stereo correlation, spectral tilt) and tests "
            "every relevant mix lever."
        ),
        "workflow_rule": (
            "**Telemetry-driven mix workflow**: Use windowed `check --audio --section <name> --json` "
            "when dialing in sections on longer pieces, check per-bus levels/spectrum/correlation, and "
            "flag any metric or advisory that pushed against musical intent."
        ),
    },
    {
        "id": "theory_microtonalist",
        "model_tier": "pro",
        "complexity_pref": "advanced",
        "persona": (
            "Theory & tuning specialist: cares deeply about non-12-TET or modal pitch systems, "
            "motivic transformations, odd meters, and formal proportion; reads `guide theory` closely."
        ),
        "workflow_rule": (
            "**Theory & pitch-system workflow**: Read `monochord guide theory` and `guide expressive`, "
            "verify exact pitch/tuning and bar/beat math (`beat()`), and test MIDI/telemetry reporting "
            "on non-standard tunings, glides, or meters."
        ),
    },
    {
        "id": "dsp_edge_explorer",
        "model_tier": "pro",
        "complexity_pref": "advanced",
        "persona": (
            "Sound designer & edge-case explorer: pushes unusual synth parameters, breakpoint envelopes "
            "on synths and FX, extreme tempos (30–220 BPM), deep bus nesting, and checks `check` vs `render` parity."
        ),
        "workflow_rule": (
            "**Stress-test & DSP workflow**: Exercise breakpoint automation, extreme tempo/register/density "
            "contrasts, and nested `bus`/`fx` routing; explicitly compare `check --audio --json` against "
            "`render --json` for parity."
        ),
    },
    {
        "id": "broadcast_producer",
        "model_tier": "pro",
        "complexity_pref": "advanced",
        "persona": (
            "Broadcast & deliverables producer: thinks in stems, bus architecture, loudness range, "
            "MIDI round-trips, and deliverable specs (`--stems`, `--bus-stems`, mono/`pcm24`, `compare`)."
        ),
        "workflow_rule": (
            "**Deliverables & stem-verification workflow**: Export stems/bus-stems or MIDI alongside the "
            "main render (honoring any mono or 24-bit deliverable requirement) and verify stem/master "
            "consistency via JSON reports or `monochord compare`."
        ),
    },
]

_PERSONAS: List[str] = [p["persona"] for p in _WORKFLOW_PROFILES]

# Stratified starting states / asset archetypes across the 10 projects (7 single + 3 suite)
_SINGLE_MODE_SPECS: List[Dict[str, Any]] = [
    {
        "mode": "sampled_velocity_instrument",
        "preferred_workflow": "asset_arranger",
        "asset_hint": (
            "Pre-populated multi-sample keyboard folder in `samples/klavier/` with `p/` and `f/` "
            "velocity layers (`C3`, `G3`, `D4`, `A4`, including 48 kHz WAVs) and `rel/` key-off release "
            "samples — build the piece around this sampled instrument."
        ),
    },
    {
        "mode": "midi_pedal_sketch",
        "preferred_workflow": "theory_microtonalist",
        "asset_hint": (
            "Pre-populated user MIDI file `midi/sketch.mid` containing an 8-bar harmonic/melodic sketch "
            "with CC64 sustain-pedal gestures and an embedded tempo change — inspect, import, and "
            "re-imagine or accompany it."
        ),
    },
    {
        "mode": "ir_and_stem_loop",
        "preferred_workflow": "sonic_pi_migrant",
        "asset_hint": (
            "Pre-populated `audio/chamber_ir.wav` (stereo room impulse response) and `audio/perc_loop.wav` "
            "(48 kHz rhythmic audio stem) — incorporate the acoustic IR space and sliced/time-windowed "
            "stem audio into the piece."
        ),
    },
    {
        "mode": "reference_tone_match",
        "preferred_workflow": "dsp_edge_explorer",
        "asset_hint": (
            "Pre-populated `audio/bell_ref.wav` (struck inharmonic reference recording) — analyze/fit "
            "its spectral character with `monochord compare` and weave a matching synthesized voice "
            "into the composition."
        ),
    },
    {
        "mode": "brownfield_revision",
        "preferred_workflow": "revision_debugger",
        "asset_hint": (
            "Brownfield revision task: `song.py` already contains an existing rough draft with mix "
            "clipping, shared nonlinear FX mud, a section timing overrun, and an abrupt ending, paired "
            "with `REVISION_NOTES.md` — diagnose, fix, and expand it to the target duration."
        ),
    },
    {
        "mode": "mono_or_24bit_deliverable",
        "preferred_workflow": "broadcast_producer",
        "asset_hint": (
            "Broadcast deliverable constraint: render `render/song.wav` in 24-bit PCM (`--format pcm24`), "
            "export bus stems (`--bus-stems render/bus_stems`), and render a mono broadcast check mix "
            "`render/song_mono.wav` (`--channels 1`) verifying clean mono translation."
        ),
    },
    {
        "mode": "pure_synth_greenfield",
        "preferred_workflow": None,
        "asset_hint": "Greenfield project (no external user files; use native synthesis and/or starter kit).",
    },
]

_SUITE_MODE_SPECS: List[Dict[str, Any]] = [
    {
        "mode": "sampled_manifest_loop",
        "preferred_workflow": "perfectionist_mixer",
        "asset_hint": (
            "Pre-populated sustained acoustic consort samples in `samples/reed_consort/` with a "
            "`samples/reed_consort/regions.json` manifest (explicit loop bounds and fractional/tuned "
            "roots) available to both movements."
        ),
    },
    {
        "mode": "midi_multitrack",
        "preferred_workflow": "guide_literalist",
        "asset_hint": (
            "Pre-populated Format 1 multi-track MIDI motif `midi/duet_sketch.mid` (two named contrapuntal "
            "voices with subtle pitch-bend inflections) to develop across both movements."
        ),
    },
    {
        "mode": "pure_synth_suite",
        "preferred_workflow": None,
        "asset_hint": "Greenfield 2-movement suite (shared `palette.py` synthesis, motifs, and acoustic space).",
    },
]

VALID_PROJECT_MODES: Set[str] = (
    {m["mode"] for m in _SINGLE_MODE_SPECS}
    | {m["mode"] for m in _SUITE_MODE_SPECS}
    | {"greenfield"}
)


def draw_run_parameters(seed: Optional[int] = None, count: int = EXPECTED_TOTAL_PROJECTS) -> Dict[str, Any]:
    """Draws stratified style seeds, orthogonal workflow personas, model tiers, and project modes.

    All six axes in `_STYLE_AXES` are sampled without replacement so no ensemble, context, pulse,
    mood, tradition, or twist repeats within a 10-project run. Also produces a 10-slot `slot_plan`
    pairing 7 singles + 3 suites, 4 simple + 6 advanced prompts, 4 `flash` + 6 `pro` model tiers,
    a ~30-minute total duration budget (spanning <=1.5m miniatures, mid-length, and >=7.0m long-form),
    and 10 distinct asset/starting-state modes.
    """
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "big")
    rng = random.Random(seed)

    sampled_axes: Dict[str, List[str]] = {}
    for axis, pool in _STYLE_AXES.items():
        if count <= len(pool):
            sampled_axes[axis] = rng.sample(pool, count)
        else:
            vals = rng.sample(pool, len(pool))
            while len(vals) < count:
                vals.append(rng.choice(pool))
            sampled_axes[axis] = vals

    style_seeds = [
        {axis: sampled_axes[axis][i] for axis in ("tradition", "ensemble", "context", "pulse", "mood", "twist")}
        for i in range(count)
    ]

    if count != EXPECTED_TOTAL_PROJECTS:
        profiles = rng.sample(_WORKFLOW_PROFILES, min(count, len(_WORKFLOW_PROFILES)))
        while len(profiles) < count:
            profiles.append(rng.choice(_WORKFLOW_PROFILES))
        return {
            "seed": seed,
            "style_seeds": style_seeds,
            "personas": [p["persona"] for p in profiles],
            "workflow_ids": [p["id"] for p in profiles],
            "model_tiers": [p["model_tier"] for p in profiles],
        }

    # Build a balanced, randomized 10-slot blueprint (~30.0 min total across 13 scripts)
    single_durations = [0.75, 1.0, 1.5, 2.0, 2.5, 3.5, 7.5]
    rng.shuffle(single_durations)
    suite_mvt_durations = [(1.0, 1.5), (1.25, 2.25), (1.75, 2.75)]
    rng.shuffle(suite_mvt_durations)

    single_modes = list(_SINGLE_MODE_SPECS)
    rng.shuffle(single_modes)
    suite_modes = list(_SUITE_MODE_SPECS)
    rng.shuffle(suite_modes)

    profiles_by_id = {p["id"]: p for p in _WORKFLOW_PROFILES}
    used_wf: Set[str] = set()
    raw_slots: List[Dict[str, Any]] = []

    for m_spec, dur in zip(single_modes, single_durations):
        pref = m_spec["preferred_workflow"]
        wf = profiles_by_id[pref] if (pref and pref not in used_wf) else None
        if wf is not None:
            used_wf.add(wf["id"])
        raw_slots.append(
            {
                "type": "single",
                "mode": m_spec["mode"],
                "asset_hint": m_spec["asset_hint"],
                "target_duration_minutes": dur,
                "_wf": wf,
            }
        )

    for m_spec, (d1, d2) in zip(suite_modes, suite_mvt_durations):
        pref = m_spec["preferred_workflow"]
        wf = profiles_by_id[pref] if (pref and pref not in used_wf) else None
        if wf is not None:
            used_wf.add(wf["id"])
        raw_slots.append(
            {
                "type": "suite",
                "mode": m_spec["mode"],
                "asset_hint": m_spec["asset_hint"],
                "target_duration_minutes": round(d1 + d2, 2),
                "movement_durations_minutes": [d1, d2],
                "_wf": wf,
            }
        )

    remaining_profiles = [p for p in _WORKFLOW_PROFILES if p["id"] not in used_wf]
    rng.shuffle(remaining_profiles)
    for slot in raw_slots:
        if slot["_wf"] is None:
            slot["_wf"] = remaining_profiles.pop()

    # Keep brownfield_revision and asset-heavy advanced modes on 'advanced' complexity;
    # assign 4 'simple' prompts to the 4 flash/simple-preference profiles unless mode requires advanced.
    forced_advanced_modes = {
        "brownfield_revision",
        "reference_tone_match",
        "mono_or_24bit_deliverable",
        "sampled_velocity_instrument",
        "sampled_manifest_loop",
    }
    simple_candidates = [
        i for i, s in enumerate(raw_slots) if s["mode"] not in forced_advanced_modes
    ]
    simple_candidates.sort(key=lambda i: (0 if raw_slots[i]["_wf"]["complexity_pref"] == "simple" else 1))
    simple_indices = set(simple_candidates[:4])

    rng.shuffle(raw_slots)
    # Recompute simple_indices after shuffle using the chosen 4 slots
    simple_modes_chosen: List[int] = []
    cand_after = [i for i, s in enumerate(raw_slots) if s["mode"] not in forced_advanced_modes]
    cand_after.sort(key=lambda i: (0 if raw_slots[i]["_wf"]["complexity_pref"] == "simple" else 1))
    simple_set = set(cand_after[:4])

    slot_plan: List[Dict[str, Any]] = []
    personas: List[str] = []
    workflow_ids: List[str] = []
    model_tiers: List[str] = []
    project_modes: List[str] = []

    for idx, s in enumerate(raw_slots):
        wf = s.pop("_wf")
        complexity = "simple" if idx in simple_set else "advanced"
        personas.append(wf["persona"])
        workflow_ids.append(wf["id"])
        model_tiers.append(wf["model_tier"])
        project_modes.append(s["mode"])
        entry: Dict[str, Any] = {
            "slot": idx + 1,
            "type": s["type"],
            "complexity": complexity,
            "mode": s["mode"],
            "workflow_id": wf["id"],
            "model_tier": wf["model_tier"],
            "target_duration_minutes": s["target_duration_minutes"],
            "asset_hint": s["asset_hint"],
        }
        if "movement_durations_minutes" in s:
            entry["movement_durations_minutes"] = s["movement_durations_minutes"]
        slot_plan.append(entry)

    return {
        "seed": seed,
        "style_seeds": style_seeds,
        "personas": personas,
        "workflow_ids": workflow_ids,
        "model_tiers": model_tiers,
        "project_modes": project_modes,
        "slot_plan": slot_plan,
    }


def _read_draws(root_dir: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(root_dir, DRAWS_FILENAME)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_draws(root_dir: str, draws: Dict[str, Any]) -> str:
    path = os.path.join(root_dir, DRAWS_FILENAME)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(draws, f, indent=2)
        f.write("\n")
    return path


def _extract_duration_minutes(item: Dict[str, Any], context: str) -> float:
    """Extracts and validates target duration in minutes from a project or movement dict."""
    for key in ("target_duration_minutes", "duration_minutes", "target_minutes"):
        if key in item and item[key] is not None:
            try:
                val = float(item[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{context}: invalid numeric duration in '{key}': {item[key]!r}") from exc
            return val
    for key in ("target_duration_seconds", "duration_seconds", "target_seconds"):
        if key in item and item[key] is not None:
            try:
                val = float(item[key]) / 60.0
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{context}: invalid numeric duration in '{key}': {item[key]!r}") from exc
            return val
    raise ValueError(
        f"{context}: missing target duration (expected 'target_duration_minutes' or 'target_duration_seconds')."
    )


def _validate_slug(slug: Any, context: str) -> str:
    if not isinstance(slug, str) or not slug.strip():
        raise ValueError(f"{context}: 'slug' must be a non-empty string.")
    cleaned = slug.strip()
    if not _SLUG_RE.match(cleaned):
        raise ValueError(
            f"{context}: invalid slug {cleaned!r}; must match lowercase alphanumeric/hyphen/underscore "
            f"pattern {_SLUG_RE.pattern}."
        )
    return cleaned


def _load_and_merge_specs(spec_paths: Sequence[str]) -> Dict[str, Any]:
    """Loads one or more JSON spec files and merges their `projects` lists in order."""
    if not spec_paths:
        raise ValueError("At least one --spec path is required.")
    merged_projects: List[Dict[str, Any]] = []
    spec_version: Optional[str] = None
    for sp in spec_paths:
        with open(sp, encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            if spec_version is None and raw.get("version"):
                spec_version = str(raw["version"])
            items = raw.get("projects")
        elif isinstance(raw, list):
            items = raw
        else:
            raise ValueError(f"{sp}: expected JSON object with 'projects' or a JSON list.")
        if not isinstance(items, list):
            raise ValueError(f"{sp}: 'projects' must be a list.")
        merged_projects.extend(items)
    out: Dict[str, Any] = {"projects": merged_projects}
    if spec_version is not None:
        out["version"] = spec_version
    return out


def validate_projects_spec(spec_data: Any) -> List[Dict[str, Any]]:
    """Validates and normalizes the 10-project specification.

    Enforces:
      - Exactly 10 projects total: 7 'single' and 3 'suite' (each with 2 movements).
      - Unique valid directory slugs and 10 distinct musical styles/genres.
      - Mix of 'simple' and 'advanced' prompt complexities (at least 2 of each).
      - Every individual song.py target duration in [0.5, 11.0] minutes (30 s to 660 s),
        and total duration across all scripts <= MAX_TOTAL_DURATION_MINUTES.
      - Duration spread across the set includes short (<= 1.5 min), medium (1.5..7.0 min),
        and long (>= 7.0 min) pieces.
    """
    if isinstance(spec_data, dict):
        projects = spec_data.get("projects")
    elif isinstance(spec_data, list):
        projects = spec_data
    else:
        raise ValueError("Specification must be a JSON object with a 'projects' list or a JSON list of projects.")

    if not isinstance(projects, list):
        raise ValueError("'projects' must be a list of project objects.")

    if len(projects) != EXPECTED_TOTAL_PROJECTS:
        raise ValueError(
            f"Expected exactly {EXPECTED_TOTAL_PROJECTS} projects, got {len(projects)}."
        )

    normalized: List[Dict[str, Any]] = []
    seen_slugs: set[str] = set()
    seen_styles: set[str] = set()
    all_song_durations: List[float] = []
    single_count = 0
    suite_count = 0
    simple_count = 0
    advanced_count = 0

    for idx, raw in enumerate(projects, start=1):
        ctx = f"Project #{idx}"
        if not isinstance(raw, dict):
            raise ValueError(f"{ctx}: must be a JSON object.")

        slug = _validate_slug(raw.get("slug"), ctx)
        if slug in seen_slugs:
            raise ValueError(f"{ctx}: duplicate project slug {slug!r}.")
        seen_slugs.add(slug)
        ctx = f"Project #{idx} ({slug})"

        ptype = str(raw.get("type", "single")).strip().lower()
        if ptype not in ("single", "suite"):
            raise ValueError(f"{ctx}: 'type' must be 'single' or 'suite', got {ptype!r}.")

        style = str(raw.get("style") or raw.get("genre") or "").strip()
        if not style:
            raise ValueError(f"{ctx}: 'style' (or 'genre') must be a non-empty string.")
        style_key = style.lower()
        if style_key in seen_styles:
            raise ValueError(f"{ctx}: duplicate musical style {style!r}; all 10 projects must have distinct styles.")
        seen_styles.add(style_key)

        complexity = str(raw.get("complexity") or raw.get("prompt_style") or "").strip().lower()
        if complexity not in ("simple", "advanced"):
            raise ValueError(
                f"{ctx}: 'complexity' (or 'prompt_style') must be 'simple' or 'advanced', got {complexity!r}."
            )
        if complexity == "simple":
            simple_count += 1
        else:
            advanced_count += 1

        prompt = str(raw.get("prompt") or raw.get("brief") or "").strip()
        if not prompt:
            raise ValueError(f"{ctx}: 'prompt' (or 'brief') must be a non-empty string.")

        title = str(raw.get("title") or slug.replace("_", " ").replace("-", " ").title()).strip()
        persona = str(raw.get("persona") or "").strip()
        mode = str(raw.get("mode") or "").strip()
        if mode and mode not in VALID_PROJECT_MODES:
            raise ValueError(
                f"{ctx}: invalid 'mode' {mode!r}; expected one of {sorted(VALID_PROJECT_MODES)}."
            )
        workflow_id = str(raw.get("workflow_id") or "").strip()
        model_tier = str(raw.get("model_tier") or "").strip()
        features = raw.get("features") or raw.get("target_features") or []
        if isinstance(features, str):
            features = [features]

        extra_meta: Dict[str, Any] = {}
        if mode:
            extra_meta["mode"] = mode
        if workflow_id:
            extra_meta["workflow_id"] = workflow_id
        if model_tier:
            extra_meta["model_tier"] = model_tier

        if ptype == "single":
            single_count += 1
            dur_min = _extract_duration_minutes(raw, ctx)
            if not (MIN_DURATION_MINUTES <= dur_min <= MAX_DURATION_MINUTES):
                raise ValueError(
                    f"{ctx}: target duration {dur_min:.2f} min is outside allowed range "
                    f"[{MIN_DURATION_MINUTES}, {MAX_DURATION_MINUTES}] minutes (30s to 660s)."
                )
            all_song_durations.append(dur_min)
            normalized.append(
                {
                    "slug": slug,
                    "title": title,
                    "type": "single",
                    "style": style,
                    "complexity": complexity,
                    "target_duration_minutes": round(dur_min, 2),
                    "target_duration_seconds": round(dur_min * 60.0, 1),
                    "features": list(features),
                    "persona": persona,
                    "prompt": prompt,
                    **extra_meta,
                }
            )
        else:
            suite_count += 1
            raw_mvts = raw.get("movements")
            if not isinstance(raw_mvts, list) or len(raw_mvts) != EXPECTED_SUITE_MOVEMENTS:
                raise ValueError(
                    f"{ctx}: suite project must define exactly {EXPECTED_SUITE_MOVEMENTS} movements in 'movements'."
                )
            norm_mvts: List[Dict[str, Any]] = []
            seen_mvt_slugs: set[str] = set()
            for m_idx, m_raw in enumerate(raw_mvts, start=1):
                m_ctx = f"{ctx} movement #{m_idx}"
                if not isinstance(m_raw, dict):
                    raise ValueError(f"{m_ctx}: must be a JSON object.")
                m_slug = _validate_slug(m_raw.get("slug"), m_ctx)
                if m_slug in seen_mvt_slugs:
                    raise ValueError(f"{m_ctx}: duplicate movement slug {m_slug!r} in suite {slug!r}.")
                seen_mvt_slugs.add(m_slug)
                m_dur = _extract_duration_minutes(m_raw, f"{m_ctx} ({m_slug})")
                if not (MIN_DURATION_MINUTES <= m_dur <= MAX_DURATION_MINUTES):
                    raise ValueError(
                        f"{m_ctx} ({m_slug}): target duration {m_dur:.2f} min is outside allowed range "
                        f"[{MIN_DURATION_MINUTES}, {MAX_DURATION_MINUTES}] minutes (30s to 660s)."
                    )
                all_song_durations.append(m_dur)
                m_title = str(m_raw.get("title") or m_slug.replace("_", " ").replace("-", " ").title()).strip()
                m_prompt = str(m_raw.get("prompt") or m_raw.get("description") or m_raw.get("brief") or "").strip()
                norm_mvts.append(
                    {
                        "slug": m_slug,
                        "title": m_title,
                        "target_duration_minutes": round(m_dur, 2),
                        "target_duration_seconds": round(m_dur * 60.0, 1),
                        "prompt": m_prompt,
                    }
                )
            total_suite_min = sum(m["target_duration_minutes"] for m in norm_mvts)
            normalized.append(
                {
                    "slug": slug,
                    "title": title,
                    "type": "suite",
                    "style": style,
                    "complexity": complexity,
                    "target_duration_minutes": round(total_suite_min, 2),
                    "target_duration_seconds": round(total_suite_min * 60.0, 1),
                    "features": list(features),
                    "persona": persona,
                    "prompt": prompt,
                    "movements": norm_mvts,
                    **extra_meta,
                }
            )

    if single_count != EXPECTED_SINGLE_PROJECTS or suite_count != EXPECTED_SUITE_PROJECTS:
        raise ValueError(
            f"Expected {EXPECTED_SINGLE_PROJECTS} 'single' projects and {EXPECTED_SUITE_PROJECTS} 'suite' projects; "
            f"got {single_count} 'single' and {suite_count} 'suite'."
        )

    if simple_count < MIN_SIMPLE_PROMPTS or advanced_count < MIN_ADVANCED_PROMPTS:
        raise ValueError(
            f"Expected a mix of 'simple' (>={MIN_SIMPLE_PROMPTS}) and 'advanced' (>={MIN_ADVANCED_PROMPTS}) prompts; "
            f"got {simple_count} 'simple' and {advanced_count} 'advanced'."
        )

    if not any(d <= SHORT_THRESHOLD_MINUTES for d in all_song_durations):
        raise ValueError(
            f"Duration spread must include at least one short miniature (<= {SHORT_THRESHOLD_MINUTES} min); "
            f"min duration was {min(all_song_durations):.2f} min."
        )
    if not any(SHORT_THRESHOLD_MINUTES < d < LONG_THRESHOLD_MINUTES for d in all_song_durations):
        raise ValueError(
            f"Duration spread must include at least one mid-length piece ({SHORT_THRESHOLD_MINUTES}..{LONG_THRESHOLD_MINUTES} min)."
        )
    if not any(d >= LONG_THRESHOLD_MINUTES for d in all_song_durations):
        raise ValueError(
            f"Duration spread must include at least one long-form piece (>= {LONG_THRESHOLD_MINUTES} min); "
            f"max duration was {max(all_song_durations):.2f} min."
        )

    total_dur = sum(all_song_durations)
    if total_dur > MAX_TOTAL_DURATION_MINUTES + 1e-6:
        raise ValueError(
            f"Total target duration across all 13 scripts ({total_dur:.2f} min) exceeds "
            f"run budget ceiling ({MAX_TOTAL_DURATION_MINUTES:.1f} min)."
        )

    return normalized


def nuke_workspace(root_dir: str) -> str:
    """Deletes `root_dir` completely if it exists and recreates an empty directory."""
    abs_root = os.path.abspath(root_dir)
    if abs_root in ("/", REPO_ROOT, os.path.expanduser("~")):
        raise ValueError(f"Refusing to nuke protected directory: {abs_root}")
    if os.path.exists(abs_root):
        shutil.rmtree(abs_root)
    os.makedirs(abs_root, exist_ok=True)
    return abs_root


def _write_pcm16_wav(path: str, samples: np.ndarray, sample_rate: int = 44100) -> None:
    """Writes a 1D (mono) or 2D `(frames, channels)` float array in [-1, 1] to a 16-bit PCM WAV."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        channels = 1
        clipped = np.clip(arr, -0.98, 0.98)
    else:
        channels = int(arr.shape[1])
        clipped = np.clip(arr.reshape(-1), -0.98, 0.98)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def _encode_vlq(value: int) -> bytes:
    val = max(0, int(value))
    out = [val & 0x7F]
    val >>= 7
    while val:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    out.reverse()
    return bytes(out)


def _write_pedal_sketch_midi(path: str, seed: int) -> None:
    """Writes a deterministic 8-bar SMF Format 0 sketch with CC64 sustain pedal and a tempo shift."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    rng = random.Random(seed ^ 0x51A7)
    tpq = 480
    # Events: (abs_tick, sort_order, raw_bytes)
    events: List[Tuple[int, int, bytes]] = []
    # Initial tempo 96 BPM, 4/4 time signature
    us_per_qn_1 = int(round(60_000_000 / 96.0))
    us_per_qn_2 = int(round(60_000_000 / 84.0))
    events.append((0, 0, b"\xFF\x58\x04\x04\x02\x18\x08"))
    events.append((0, 0, b"\xFF\x51\x03" + us_per_qn_1.to_bytes(3, "big")))
    # Ritardando / shift at bar 5 (beat 16)
    events.append((16 * tpq, 0, b"\xFF\x51\x03" + us_per_qn_2.to_bytes(3, "big")))

    bar_roots = [48, 53, 55, 45, 48, 50, 55, 48]  # C3, F3, G3, A2, C3, D3, G3, C3
    intervals_pool = [[0, 7, 12, 16], [0, 7, 12, 15], [0, 7, 11, 14]]
    for bar_idx, root in enumerate(bar_roots):
        bar_tick = bar_idx * 4 * tpq
        # Sustain pedal down at beat 0.0, pedal lift & re-pedal at beat 3.75
        events.append((bar_tick, 1, bytes([0xB0, 64, 127])))
        events.append((bar_tick + int(3.75 * tpq), 1, bytes([0xB0, 64, 0])))
        iv = intervals_pool[bar_idx % len(intervals_pool)]
        for step_idx, semi in enumerate(iv):
            onset = bar_tick + int(step_idx * 0.75 * tpq)
            # Short finger release (0.25 beat) so CC64 sustain is what carries the harmony!
            off = onset + int(0.25 * tpq)
            pitch = root + semi + (12 if (step_idx == 3 and rng.random() < 0.4) else 0)
            vel = 68 + ((bar_idx * 5 + step_idx * 7) % 34)
            events.append((onset, 2, bytes([0x90, pitch, vel])))
            events.append((off, 3, bytes([0x80, pitch, 0])))

    events.sort(key=lambda x: (x[0], x[1]))
    body = bytearray()
    prev_tick = 0
    for tick, _ord, payload in events:
        body.extend(_encode_vlq(tick - prev_tick))
        body.extend(payload)
        prev_tick = tick
    end_tick = max(prev_tick, 32 * tpq)
    body.extend(_encode_vlq(end_tick - prev_tick))
    body.extend(b"\xFF\x2F\x00")

    header = struct.pack(">4sIHHH", b"MThd", 6, 0, 1, tpq)
    track_chunk = struct.pack(">4sI", b"MTrk", len(body)) + bytes(body)
    with open(path, "wb") as f:
        f.write(header + track_chunk)


def _seed_project_mode_assets(proj_dir: str, proj: Dict[str, Any], seed: int) -> List[str]:
    """Deterministically populates user assets or a brownfield draft according to `proj['mode']`."""
    os.makedirs(os.path.join(proj_dir, "repros"), exist_ok=True)
    mode = proj.get("mode") or "greenfield"
    np_rng = np.random.default_rng(seed)
    seeded: List[str] = []

    if mode == "sampled_velocity_instrument":
        inst_dir = os.path.join(proj_dir, "samples", "klavier")
        pitches = [("C3", 48), ("G3", 55), ("D4", 62), ("A4", 69)]
        for layer, amp_scale, bright, sr in [("p", 0.42, 3, 44100), ("f", 0.78, 7, 48000)]:
            dur = 1.15
            t = np.arange(int(dur * sr), dtype=np.float64) / sr
            for name, midi_n in pitches:
                f0 = note_to_hz(midi_n)
                sig = np.zeros_like(t)
                for h in range(1, bright + 1):
                    inharm = h * math.sqrt(1.0 + 0.00025 * h * h)
                    if f0 * inharm >= 0.45 * sr:
                        break
                    env_h = np.exp(-t * (1.8 + 0.65 * h))
                    sig += (amp_scale / (h ** 1.15)) * np.sin(2.0 * math.pi * f0 * inharm * t) * env_h
                attack_env = np.minimum(1.0, t / 0.006)
                fade_out = np.minimum(1.0, (dur - t) / 0.04)
                mono = sig * attack_env * fade_out
                # Subtle stereo image on forte layer
                if layer == "f":
                    pan_diff = 0.015 * np.sin(2.0 * math.pi * 2.5 * t)
                    stereo = np.column_stack([mono * (1.0 - pan_diff), mono * (1.0 + pan_diff)])
                    rel_path = os.path.join("samples", "klavier", layer, f"{name}.wav")
                    _write_pcm16_wav(os.path.join(proj_dir, rel_path), stereo, sample_rate=sr)
                else:
                    rel_path = os.path.join("samples", "klavier", layer, f"{name}.wav")
                    _write_pcm16_wav(os.path.join(proj_dir, rel_path), mono, sample_rate=sr)
                seeded.append(rel_path)
        # Key-off release samples
        sr_rel = 44100
        t_rel = np.arange(int(0.22 * sr_rel), dtype=np.float64) / sr_rel
        for name, midi_n in [("C3", 48), ("D4", 62)]:
            f0 = note_to_hz(midi_n)
            thump = 0.16 * np.sin(2.0 * math.pi * (f0 * 0.5) * t_rel) * np.exp(-t_rel * 28.0)
            felt = 0.06 * np_rng.normal(0.0, 1.0, size=t_rel.shape[0]) * np.exp(-t_rel * 36.0)
            rel_path = os.path.join("samples", "klavier", "rel", f"{name}.wav")
            _write_pcm16_wav(os.path.join(proj_dir, rel_path), thump + felt, sample_rate=sr_rel)
            seeded.append(rel_path)

    elif mode == "sampled_manifest_loop":
        target_roots = [proj_dir]
        if proj["type"] == "suite":
            for mvt in proj.get("movements", []):
                target_roots.append(os.path.join(proj_dir, mvt["slug"]))
        sr = 44100
        dur = 1.4
        t = np.arange(int(dur * sr), dtype=np.float64) / sr
        voices = [
            ("drone_d3.wav", 50.0, "mp", 0.25, 1.05),
            ("cantus_a3.wav", 57.02, "mf", 0.22, 1.02),
            ("altus_e4.wav", 64.0, "f", 0.20, 1.00),
        ]
        manifest_entries: List[Dict[str, Any]] = []
        wav_arrays: Dict[str, np.ndarray] = {}
        for fname, root_midi, vel_mark, ls, le in voices:
            # Choose fundamental quantized lightly so loop window [ls, le] is smooth
            f0 = note_to_hz(root_midi)
            sig = np.zeros_like(t)
            for h, w in [(1, 0.50), (2, 0.22), (3, 0.16), (4, 0.07), (5, 0.05)]:
                sig += w * np.sin(2.0 * math.pi * f0 * h * t)
            att = np.minimum(1.0, t / 0.08)
            rel = np.minimum(1.0, np.maximum(0.0, (dur - t) / 0.18))
            wav_arrays[fname] = 0.65 * sig * att * rel
            manifest_entries.append(
                {
                    "file": fname,
                    "root": root_midi,
                    "velocity": vel_mark,
                    "loop_start": ls,
                    "loop_end": le,
                }
            )
        for base_dir in target_roots:
            consort_dir = os.path.join(base_dir, "samples", "reed_consort")
            os.makedirs(consort_dir, exist_ok=True)
            for fname, arr in wav_arrays.items():
                _write_pcm16_wav(os.path.join(consort_dir, fname), arr, sample_rate=sr)
            with open(os.path.join(consort_dir, "regions.json"), "w", encoding="utf-8") as f:
                json.dump(manifest_entries, f, indent=2)
                f.write("\n")
        for fname, *_ in voices:
            seeded.append(f"samples/reed_consort/{fname}")
        seeded.append("samples/reed_consort/regions.json")

    elif mode == "midi_pedal_sketch":
        rel_mid = os.path.join("midi", "sketch.mid")
        _write_pedal_sketch_midi(os.path.join(proj_dir, rel_mid), seed)
        seeded.append(rel_mid)

    elif mode == "midi_multitrack":
        target_roots = [proj_dir]
        if proj["type"] == "suite":
            for mvt in proj.get("movements", []):
                target_roots.append(os.path.join(proj_dir, mvt["slug"]))
        cantus = MidiTrack(
            index=1,
            name="cantus",
            notes=[
                MidiNote(note=62, start_beat=0.0, duration_beats=1.5, velocity=86, channel=0),
                MidiNote(note=65, start_beat=1.5, duration_beats=1.5, velocity=82, pitch_bend_cents=-14.0, channel=0),
                MidiNote(note=69, start_beat=3.0, duration_beats=2.0, velocity=92, channel=0),
                MidiNote(note=67, start_beat=5.0, duration_beats=1.0, velocity=78, channel=0),
                MidiNote(note=64, start_beat=6.0, duration_beats=2.0, velocity=84, pitch_bend_cents=12.0, channel=0),
                MidiNote(note=62, start_beat=8.0, duration_beats=4.0, velocity=76, channel=0),
            ],
        )
        tenor = MidiTrack(
            index=2,
            name="tenor",
            notes=[
                MidiNote(note=50, start_beat=0.0, duration_beats=3.0, velocity=74, channel=1),
                MidiNote(note=57, start_beat=3.0, duration_beats=3.0, velocity=78, channel=1),
                MidiNote(note=53, start_beat=6.0, duration_beats=2.0, velocity=72, pitch_bend_cents=-14.0, channel=1),
                MidiNote(note=50, start_beat=8.0, duration_beats=4.0, velocity=70, channel=1),
            ],
        )
        for base_dir in target_roots:
            mid_out = os.path.join(base_dir, "midi", "duet_sketch.mid")
            os.makedirs(os.path.dirname(mid_out), exist_ok=True)
            write_midi(tracks=[cantus, tenor], output_path=mid_out, bpm=108.0, time_signature=(3, 4), format=1)
        seeded.append("midi/duet_sketch.mid")

    elif mode == "ir_and_stem_loop":
        # 1. Stereo room impulse response (1.0 s)
        sr_ir = 44100
        t_ir = np.arange(sr_ir, dtype=np.float64) / sr_ir
        ir_l = np_rng.normal(0.0, 0.35, size=sr_ir) * np.exp(-t_ir * 6.8)
        ir_r = np_rng.normal(0.0, 0.35, size=sr_ir) * np.exp(-t_ir * 6.5)
        ir_l[0], ir_r[0] = 0.85, 0.85
        for tap_ms, gain in [(11, 0.38), (19, -0.26), (31, 0.19), (47, 0.14)]:
            idx = int(tap_ms * 0.001 * sr_ir)
            ir_l[idx] += gain
            ir_r[min(sr_ir - 1, idx + 17)] += gain * 0.94
        rel_ir = os.path.join("audio", "chamber_ir.wav")
        _write_pcm16_wav(os.path.join(proj_dir, rel_ir), np.column_stack([ir_l, ir_r]), sample_rate=sr_ir)
        seeded.append(rel_ir)

        # 2. 48 kHz 4-second rhythmic transient stem (8 half-second hits)
        sr_loop = 48000
        n_loop = 4 * sr_loop
        loop_l = np.zeros(n_loop, dtype=np.float64)
        loop_r = np.zeros(n_loop, dtype=np.float64)
        hit_freqs = [110.0, 320.0, 190.0, 540.0, 110.0, 410.0, 240.0, 660.0]
        for step, hf in enumerate(hit_freqs):
            i0 = int(step * 0.5 * sr_loop)
            hlen = int(0.32 * sr_loop)
            ht = np.arange(hlen, dtype=np.float64) / sr_loop
            burst = (
                0.55 * np.sin(2.0 * math.pi * hf * np.exp(-ht * 4.0) * ht) * np.exp(-ht * 14.0)
                + 0.18 * np_rng.normal(0.0, 1.0, size=hlen) * np.exp(-ht * 35.0)
            )
            pan = -0.25 if step % 2 == 0 else 0.25
            loop_l[i0 : i0 + hlen] += burst * (0.5 - 0.5 * pan)
            loop_r[i0 : i0 + hlen] += burst * (0.5 + 0.5 * pan)
        rel_loop = os.path.join("audio", "perc_loop.wav")
        _write_pcm16_wav(os.path.join(proj_dir, rel_loop), np.column_stack([loop_l, loop_r]), sample_rate=sr_loop)
        seeded.append(rel_loop)

    elif mode == "reference_tone_match":
        sr = 44100
        dur = 1.6
        t = np.arange(int(dur * sr), dtype=np.float64) / sr
        f0 = 293.665  # D4
        modal_partials = [(1.0, 0.55, 2.2), (2.756, 0.28, 4.5), (4.07, 0.18, 7.0), (5.404, 0.11, 10.5)]
        sig = np.zeros_like(t)
        for ratio, amp, dec in modal_partials:
            sig += amp * np.sin(2.0 * math.pi * f0 * ratio * t) * np.exp(-t * dec)
        sig *= np.minimum(1.0, t / 0.003)
        rel_ref = os.path.join("audio", "bell_ref.wav")
        _write_pcm16_wav(os.path.join(proj_dir, rel_ref), sig, sample_rate=sr)
        seeded.append(rel_ref)

    elif mode == "brownfield_revision" and proj["type"] == "single":
        draft_code = (
            '"""Rough user draft needing diagnosis, cleanup, and full-length arrangement."""\n\n'
            'from monochord import *\n\n'
            'with run_track("render/song.wav", play_after=False):\n'
            '    use_bpm(112)\n\n'
            '    # FIXME: Multiple threads routed into shared distortion + hot amps clip badly\n'
            '    with bus("grit_bus", fx=fx("distortion", distort=0.75, mix=0.8)):\n'
            '        @in_thread(name="bass")\n'
            '        def bass():\n'
            '            for _ in range(16):\n'
            '                play("C2", synth="saw", sustain=0.8, release=0.4, amp=0.85)\n'
            '                sleep(1.0)\n\n'
            '        @in_thread(name="chords")\n'
            '        def chords():\n'
            '            for _ in range(8):\n'
            '                play(chord("C4", "minor7"), synth="dsaw", sustain=1.5, release=0.8, amp=0.75)\n'
            '                sleep(2.0)\n\n'
            '    # FIXME: Section declared as 2 bars (8 beats) but body sleeps 10 beats\n'
            '    with section("sketch_open", bars=2):\n'
            '        for n in ["G4", "Bb4", "C5", "D5", "Eb5"]:\n'
            '            play(n, synth="pluck", release=1.2, amp=0.6)\n'
            '            sleep(2.0)\n'
        )
        with open(os.path.join(proj_dir, "song.py"), "w", encoding="utf-8") as f:
            f.write(draft_code)
        notes_md = (
            "# Revision Notes on Existing `song.py`\n\n"
            "1. Run `monochord check song.py --audio --json` first to inspect what is currently broken "
            "(master clipping, shared nonlinear bus mud, section beat overrun, and truncated form).\n"
            "2. Clean up the routing, gain staging, and section timing so zero warnings remain.\n"
            "3. Re-arrange and expand the draft to fulfill `PROMPT.md` at the requested target duration.\n"
        )
        with open(os.path.join(proj_dir, "REVISION_NOTES.md"), "w", encoding="utf-8") as f:
            f.write(notes_md)
        seeded.extend(["song.py (flawed draft)", "REVISION_NOTES.md"])

    return seeded


def _workflow_rule_for_project(proj: Dict[str, Any]) -> str:
    wf_id = proj.get("workflow_id") or ""
    for p in _WORKFLOW_PROFILES:
        if p["id"] == wf_id:
            return p["workflow_rule"]
    return ""


def _persona_block(proj: Dict[str, Any]) -> str:
    if not proj.get("persona"):
        return ""
    wf_rule = _workflow_rule_for_project(proj)
    wf_line = f"\n- {wf_rule}\n" if wf_rule else ""
    return (
        "## Your Persona\n\n"
        f"{proj['persona']}\n"
        f"{wf_line}\n"
        "Stay in this persona while you work: it decides how you use the tool, and so which bugs you find.\n\n"
    )


def _seeded_assets_block(seeded_assets: Sequence[str], proj: Dict[str, Any]) -> str:
    lines: List[str] = []
    if seeded_assets:
        lines.append("## Pre-Existing Project Files")
        lines.append("")
        lines.append("The following user files are already in your project folder (run `inspect --json` to examine them):")
        for rel in seeded_assets:
            lines.append(f"- `{rel}`")
        lines.append("")
    if proj.get("mode") == "mono_or_24bit_deliverable":
        lines.append("## Deliverable Format Requirements")
        lines.append("")
        lines.append("- Render the primary `render/song.wav` as 24-bit PCM (`--format pcm24`) with `--bus-stems render/bus_stems`.")
        lines.append("- Also render a mono broadcast check file `render/song_mono.wav` (`-o render/song_mono.wav --channels 1 --json`).")
        lines.append("")
    return "\n".join(lines) + ("\n" if lines else "")


def _feedback_sections(scope: str) -> str:
    """The feedback template shared by single and suite briefs (raises the bar for feature requests)."""
    return (
        "Spend your words on what broke, misled or surprised you. Keep praise to one short list "
        "(at most 5 bullets) at the end. Facts only: you cannot hear the audio, so don't describe how it sounds.\n\n"
        f"1. **Summary & Telemetry**: {scope}\n"
        "2. **Bugs**: for each one, save a minimal runnable repro script inside `repros/` (e.g. `repros/bug_1.py`, "
        "**never** `/tmp/`) that **you actually ran**, paste its exact CLI output, and state what you expected. "
        "Give a root cause only if you proved it from CLI behaviour; otherwise write \"cause unknown\". "
        "Don't guess at internals.\n"
        "3. **Friction**: confusing units, error messages that didn't say how to fix the problem, docs that misled "
        "you (quote them), and things that took more than one iteration to get right.\n"
        "4. **Report accuracy**: cases where a report number, advisory or `compare` suggestion disagreed with your "
        "musical intent, or pushed you toward a worse piece.\n"
        "5. **Feature requests (high bar; at most 3, and zero is fine)**: only for gaps you hit in *this* piece. "
        "For each, give (a) the `song.py` line where you hit it, (b) the workaround you used, with its code, and "
        "(c) why that workaround is more than 5 lines or impossible. If your workaround was 5 lines or fewer, "
        "list it under **Recipe suggestions** instead.\n"
        "6. **Timings**: wall-clock for `check`, `check --audio` (noting any `--section` windowed checks), `render` "
        "(and `stitch`), and the `estimated_render_seconds` that `check` printed.\n"
        "7. **Structured Triage Metadata**: end the file with a fenced `json` block summarizing your findings for "
        "automated cross-agent convergence analysis:\n"
        "```json\n"
        "{\n"
        '  "bugs": [{"title": "short summary", "area": "sampler|midi|fx|synth|dsl|telemetry|cli|docs", "repro": "repros/bug_1.py"}],\n'
        '  "friction": [{"area": "sampler|midi|fx|synth|dsl|telemetry|cli|docs", "summary": "what slowed you down"}],\n'
        '  "feature_requests": [{"title": "primitive needed", "area": "sampler|midi|fx|synth|dsl|telemetry|cli", "workaround_lines": 8}]\n'
        "}\n"
        "```\n"
    )


def _render_single_prompt_md(
    proj: Dict[str, Any],
    version: str,
    venv_monochord: str,
    seeded_assets: Optional[Sequence[str]] = None,
) -> str:
    features_block = ""
    if proj.get("features"):
        feat_lines = "\n".join(f"- `{f}`" for f in proj["features"])
        features_block = f"\n## Target Features / Techniques to Exercise\n{feat_lines}\n"

    assets_block = _seeded_assets_block(seeded_assets or (), proj)
    wf_id = proj.get("workflow_id") or ""
    guide_bullet = (
        f"   -*(Follow your Persona rule above: skip `guide` unless blocked twice)*\n"
        if wf_id == "api_only_impatient"
        else f"   - `{venv_monochord} guide <topic>` (`sounds`, `expressive`, `groove`, `theory`, `sounddesign`, `midi`)\n"
    )

    return (
        f"# Project Brief: {proj['title']} (`{proj['slug']}`)\n\n"
        f"- **Type**: Standalone project (`song.py` -> `render/song.wav`)\n"
        f"- **Musical Style / Palette**: {proj['style']}\n"
        f"- **Prompt Style**: `{proj['complexity']}`\n"
        f"- **Target Duration**: **{proj['target_duration_minutes']} minutes** "
        f"(~{proj['target_duration_seconds']:.0f} seconds)\n"
        f"- **Monochord Version**: `{version}`\n\n"
        f"## User Prompt\n\n"
        f"{proj['prompt']}\n"
        f"{features_block}\n"
        f"{assets_block}"
        f"{_persona_block(proj)}"
        f"## Working & Isolation Rules\n\n"
        f"1. Work **strictly inside this project folder** (`{proj['slug']}/`). Save any bug repro scripts in `repros/` (never `/tmp/`).\n"
        f"2. Read `AGENTS.md` in this directory and use `{venv_monochord}` according to your Persona:\n"
        f"   - `{venv_monochord} inspect --json` and `{venv_monochord} api --json` (or `api --name <symbol>`)\n"
        f"{guide_bullet}"
        f"   - `{venv_monochord} check song.py --json` for fast dry-run validation (< 1 s)\n"
        f"   - On pieces > 2.5 minutes, iterate on mix/sections quickly with `{venv_monochord} check song.py --audio --section <name> --json` "
        f"(or `--from-beat A --to-beat B`), then run full `{venv_monochord} check song.py --audio --json` before rendering\n"
        f"   - `{venv_monochord} render song.py --json`\n"
        f"3. **Do NOT read Monochord's internal source tree** (`monochord/*.py`, `tests/`, or `project-plan.md`). "
        f"Experience the tool strictly as an external user.\n"
        f"4. Ensure `render/song.wav` is rendered with zero warnings and close to the target duration "
        f"(~{proj['target_duration_seconds']:.0f}s).\n\n"
        f"## Mandatory Deliverable: `FEEDBACK_{version}.md` (and `FEEDBACK.md`)\n\n"
        f"When your composition and final render are complete, write a feedback report to "
        f"`FEEDBACK_{version}.md` (and copy it to `FEEDBACK.md`) in this project root:\n\n"
        + _feedback_sections(
            "what you composed, synths/samples/FX used, target vs actual `duration_seconds` / "
            "`timeline_seconds`, `lufs`, `loudness_range_lu`, `climax_headroom_db`, `pre_limiter_peak`."
        )
    )


def _render_suite_prompt_md(
    proj: Dict[str, Any],
    version: str,
    venv_monochord: str,
    seeded_assets: Optional[Sequence[str]] = None,
) -> str:
    mvts = proj["movements"]
    m1, m2 = mvts[0], mvts[1]
    features_block = ""
    if proj.get("features"):
        feat_lines = "\n".join(f"- `{f}`" for f in proj["features"])
        features_block = f"\n## Target Features / Techniques to Exercise\n{feat_lines}\n"

    assets_block = _seeded_assets_block(seeded_assets or (), proj)
    mvt_lines: List[str] = []
    for idx, m in enumerate(mvts, start=1):
        desc = f" — {m['prompt']}" if m.get("prompt") else ""
        mvt_lines.append(
            f"{idx}. **`{m['slug']}/song.py`** (*{m['title']}*): "
            f"**{m['target_duration_minutes']} min** (~{m['target_duration_seconds']:.0f}s){desc}"
        )
    mvt_block = "\n".join(mvt_lines)

    return (
        f"# Suite Project Brief: {proj['title']} (`{proj['slug']}`)\n\n"
        f"- **Type**: 2-Movement Suite (`palette.py` + 2 movements stitched into `suite.wav`)\n"
        f"- **Musical Style / Palette**: {proj['style']}\n"
        f"- **Prompt Style**: `{proj['complexity']}`\n"
        f"- **Total Target Duration**: **{proj['target_duration_minutes']} minutes** "
        f"(~{proj['target_duration_seconds']:.0f} seconds across 2 movements)\n"
        f"- **Monochord Version**: `{version}`\n\n"
        f"## Suite User Prompt\n\n"
        f"{proj['prompt']}\n\n"
        f"## Movements\n\n"
        f"{mvt_block}\n"
        f"{features_block}\n"
        f"{assets_block}"
        f"{_persona_block(proj)}"
        f"## Suite Architecture & Isolation Rules\n\n"
        f"1. Work **strictly inside this suite folder** (`{proj['slug']}/`). Save any bug repro scripts in `repros/` (never `/tmp/`).\n"
        f"2. Run `{venv_monochord} guide suite` first to review the multi-movement suite workflow.\n"
        f"3. Create a shared `palette.py` in `{proj['slug']}/palette.py` containing shared motifs, tuning/scale cells, "
        f"shared instrument functions, and a shared acoustic space (`bus(...)`).\n"
        f"4. Compose, check (using `--section <name>` on longer movements while iterating, then full `check --audio`), and render both movements:\n"
        f"   - `{m1['slug']}/song.py` -> `{m1['slug']}/render/song.wav`\n"
        f"   - `{m2['slug']}/song.py` -> `{m2['slug']}/render/song.wav`\n"
        f"5. Stitch both movements into `{proj['slug']}/suite.wav`:\n"
        f"   - `{venv_monochord} stitch {m1['slug']}/render/song.wav {m2['slug']}/render/song.wav -o suite.wav --json`\n"
        f"6. **Do NOT read Monochord's internal source tree** (`monochord/*.py`, `tests/`, or `project-plan.md`). "
        f"Experience the tool strictly as an external user.\n\n"
        f"## Mandatory Deliverable: `FEEDBACK_{version}.md` (and `FEEDBACK.md`)\n\n"
        f"When both movements and `suite.wav` are rendered, write a feedback report to "
        f"`FEEDBACK_{version}.md` (and copy it to `FEEDBACK.md`) in this suite root (`{proj['slug']}/`):\n\n"
        + _feedback_sections(
            f"the shared `palette.py` design, target vs actual durations for `{m1['slug']}`, `{m2['slug']}` "
            "and `suite.wav`, per-movement `lufs`, `loudness_range_lu`, `climax_headroom_db`, and `lufs_spread_db`."
        )
    )


def _suite_root_agents_md() -> str:
    suite_header = (
        "# Monochord Multi-Movement Suite\n\n"
        "This folder is a multi-movement suite root. Keep shared motifs, instruments, and reverb buses in "
        "`palette.py` at this root, compose each movement in its own `<movement>/song.py` subfolder, and stitch "
        "the rendered movement WAVs into `suite.wav` using `monochord stitch`.\n"
        "Run `monochord guide suite` for the full suite guide.\n\n"
    )
    return suite_header + _agent_instructions()


def scaffold_projects(
    spec_data: Any,
    root_dir: str,
    version: Optional[str] = None,
    clean: bool = True,
) -> Dict[str, Any]:
    """Validates `spec_data`, optionally nukes `root_dir`, and scaffolds all 10 projects."""
    normalized = validate_projects_spec(spec_data)
    ver = version or monochord.__version__
    abs_root = os.path.abspath(root_dir)
    draws = _read_draws(abs_root)
    base_seed = int(draws["seed"]) if (draws and draws.get("seed") is not None) else 424242

    if draws:
        personas = draws.get("personas") or []
        wf_ids = draws.get("workflow_ids") or []
        m_tiers = draws.get("model_tiers") or []
        p_modes = draws.get("project_modes") or []
        for idx, proj in enumerate(normalized):
            if personas and not proj.get("persona"):
                proj["persona"] = personas[idx % len(personas)]
            if wf_ids and not proj.get("workflow_id"):
                proj["workflow_id"] = wf_ids[idx % len(wf_ids)]
            if m_tiers and not proj.get("model_tier"):
                proj["model_tier"] = m_tiers[idx % len(m_tiers)]
            if p_modes and not proj.get("mode"):
                cand_mode = p_modes[idx % len(p_modes)]
                # Only apply brownfield_revision to single projects
                if cand_mode == "brownfield_revision" and proj["type"] != "single":
                    cand_mode = "pure_synth_suite"
                proj["mode"] = cand_mode

    if clean:
        nuke_workspace(abs_root)
    else:
        os.makedirs(abs_root, exist_ok=True)

    venv_monochord = os.path.join(REPO_ROOT, ".venv", "bin", "monochord")
    if not os.path.exists(venv_monochord):
        venv_monochord = "monochord"

    if draws:
        _write_draws(abs_root, draws)

    spec_out_path = os.path.join(abs_root, "projects.json")
    with open(spec_out_path, "w", encoding="utf-8") as f:
        json.dump({"version": ver, "projects": normalized}, f, indent=2)
        f.write("\n")

    created_projects: List[Dict[str, Any]] = []
    for idx, proj in enumerate(normalized):
        proj_dir = os.path.join(abs_root, proj["slug"])
        proj_seed = base_seed + (idx + 1) * 1009
        if proj["type"] == "single":
            Project.init(proj_dir, template=True, agent_docs=True)
            seeded_assets = _seed_project_mode_assets(proj_dir, proj, proj_seed)
            prompt_path = os.path.join(proj_dir, "PROMPT.md")
            with open(prompt_path, "w", encoding="utf-8") as f:
                f.write(_render_single_prompt_md(proj, ver, venv_monochord, seeded_assets=seeded_assets))
            created_projects.append(
                {
                    "slug": proj["slug"],
                    "type": "single",
                    "mode": proj.get("mode", "greenfield"),
                    "model_tier": proj.get("model_tier", "inherit"),
                    "workflow_id": proj.get("workflow_id", ""),
                    "seeded_assets": seeded_assets,
                    "path": proj_dir,
                    "prompt_path": prompt_path,
                    "target_duration_minutes": proj["target_duration_minutes"],
                }
            )
        else:
            os.makedirs(proj_dir, exist_ok=True)
            with open(os.path.join(proj_dir, "AGENTS.md"), "w", encoding="utf-8") as f:
                f.write(_suite_root_agents_md())
            with open(os.path.join(proj_dir, "CLAUDE.md"), "w", encoding="utf-8") as f:
                f.write("@AGENTS.md\n")

            mvt_paths: List[str] = []
            for mvt in proj["movements"]:
                mvt_dir = os.path.join(proj_dir, mvt["slug"])
                Project.init(mvt_dir, template=True, agent_docs=True)
                mvt_paths.append(mvt_dir)

            seeded_assets = _seed_project_mode_assets(proj_dir, proj, proj_seed)
            prompt_path = os.path.join(proj_dir, "PROMPT.md")
            with open(prompt_path, "w", encoding="utf-8") as f:
                f.write(_render_suite_prompt_md(proj, ver, venv_monochord, seeded_assets=seeded_assets))

            for mvt, mvt_dir in zip(proj["movements"], mvt_paths):
                mvt_prompt_path = os.path.join(mvt_dir, "PROMPT.md")
                with open(mvt_prompt_path, "w", encoding="utf-8") as f:
                    f.write(
                        f"# Movement: {mvt['title']} (`{mvt['slug']}`)\n\n"
                        f"- **Suite**: {proj['title']} (`../PROMPT.md`)\n"
                        f"- **Target Duration**: **{mvt['target_duration_minutes']} minutes** "
                        f"(~{mvt['target_duration_seconds']:.0f} seconds)\n\n"
                        f"{mvt.get('prompt') or proj['prompt']}\n\n"
                        f"Import shared motifs/instruments from `../palette.py` (`from palette import ...`).\n"
                    )

            created_projects.append(
                {
                    "slug": proj["slug"],
                    "type": "suite",
                    "mode": proj.get("mode", "greenfield"),
                    "model_tier": proj.get("model_tier", "inherit"),
                    "workflow_id": proj.get("workflow_id", ""),
                    "seeded_assets": seeded_assets,
                    "path": proj_dir,
                    "prompt_path": prompt_path,
                    "movements": [m["slug"] for m in proj["movements"]],
                    "movement_paths": mvt_paths,
                    "target_duration_minutes": proj["target_duration_minutes"],
                }
            )

    return {
        "ok": True,
        "version": ver,
        "root": abs_root,
        "spec_path": spec_out_path,
        "projects_count": len(created_projects),
        "projects": created_projects,
    }


def _inspect_wav(path: str) -> Tuple[bool, float, str]:
    """Returns (is_valid_non_empty, duration_seconds, error_msg) for a WAV file."""
    if not os.path.isfile(path):
        return False, 0.0, "missing"
    if os.path.getsize(path) <= 44:
        return False, 0.0, "empty (<45 bytes)"
    try:
        with wave.open(path, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if frames <= 0 or rate <= 0:
                return False, 0.0, "0 frames"
            return True, round(frames / float(rate), 2), ""
    except Exception as exc:
        return False, 0.0, f"invalid WAV: {exc}"


def _sync_and_check_feedback(
    proj_dir: str,
    version: str,
    spec_version: Optional[str] = None,
) -> Tuple[bool, str, str]:
    """Ensures both `FEEDBACK_<version>.md` and `FEEDBACK.md` exist if either was written for `version`.

    Refuses to relabel stale feedback when `spec_version` is present and differs from `version`.
    Returns (ok, headline, error_msg).
    """
    if spec_version and spec_version != version:
        return (
            False,
            "",
            f"version mismatch: workspace spec is v{spec_version}, current Monochord is v{version}",
        )

    fb_versioned = os.path.join(proj_dir, f"FEEDBACK_{version}.md")
    fb_plain = os.path.join(proj_dir, "FEEDBACK.md")

    has_ver = os.path.isfile(fb_versioned) and os.path.getsize(fb_versioned) > 0
    has_plain = os.path.isfile(fb_plain) and os.path.getsize(fb_plain) > 0

    if not has_ver and not has_plain:
        # Only fall back to another FEEDBACK_*.md when spec_version was not pinned
        if spec_version is None and os.path.isdir(proj_dir):
            for fname in sorted(os.listdir(proj_dir)):
                if fname.startswith("FEEDBACK_") and fname.endswith(".md"):
                    cand = os.path.join(proj_dir, fname)
                    if os.path.isfile(cand) and os.path.getsize(cand) > 0:
                        shutil.copyfile(cand, fb_versioned)
                        has_ver = True
                        break

    if has_ver and not has_plain:
        shutil.copyfile(fb_versioned, fb_plain)
        has_plain = True
    elif has_plain and not has_ver:
        shutil.copyfile(fb_plain, fb_versioned)
        has_ver = True

    if not (has_ver and has_plain):
        return False, "", f"missing FEEDBACK_{version}.md / FEEDBACK.md"

    with open(fb_versioned, encoding="utf-8", errors="replace") as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]
    headline = lines[0].lstrip("#").strip() if lines else "Feedback present"
    return True, headline[:100], ""


def _exported_symbol_catalog() -> Dict[str, str]:
    """Returns mapping of exported symbol name -> canonical module path."""
    catalog: Dict[str, str] = {}
    for sym in monochord.__all__:
        catalog[sym] = "monochord"
    for sym in getattr(monochord.theory, "__all__", ()):
        if sym not in catalog:
            catalog[sym] = "monochord.theory"
    for _topic, (mod_path, sym_names) in _TOPIC_SUBMODULES.items():
        for sym in sym_names:
            if sym not in catalog:
                catalog[sym] = mod_path
    return catalog


def _canonical_synths() -> List[str]:
    return sorted(set(SYNTH_ALIASES.values()) | {"modal"})


def _canonical_fx() -> List[str]:
    return sorted(FX_NAMES)


def _normalize_synth_name(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    s = raw.lstrip(":").strip().lower()
    if s == "modal":
        return "modal"
    return SYNTH_ALIASES.get(s)


def _normalize_fx_name(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    s = raw.lstrip(":").strip().lower()
    return _FX_ALIASES.get(s)


def _iter_project_script_files(proj_dir: str) -> List[str]:
    """Finds all `song.py` and `palette.py` files under `proj_dir`, excluding `_backups/` and `repros/`."""
    if not os.path.isdir(proj_dir):
        return []
    found: List[str] = []
    for dirpath, dirnames, filenames in os.walk(proj_dir):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in _SKIP_SCAN_DIRS and not d.startswith(".") and not d.startswith("_")
        )
        for fname in sorted(filenames):
            if fname in ("song.py", "palette.py"):
                found.append(os.path.join(dirpath, fname))
    return found


def _extract_expr_strings(expr: ast.AST, var_strings: Dict[str, Set[str]]) -> List[str]:
    """Extracts string literals and resolved string variable values from an AST expression."""
    out: List[str] = []
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            out.append(sub.value)
        elif isinstance(sub, ast.Name) and sub.id in var_strings:
            out.extend(sorted(var_strings[sub.id]))
    return out


def _scan_python_file_ast(
    path: str,
    symbol_catalog: Dict[str, str],
) -> Tuple[Set[str], Set[str], Set[str]]:
    """Parses a Python script with `ast.parse` and returns `(used_symbols, used_synths, used_fx)`."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            source = f.read()
        tree = ast.parse(source, filename=path)
    except Exception:
        return set(), set(), set()

    explicit_imports: Dict[str, str] = {}
    module_aliases: Set[str] = {"monochord", "theory", "midi", "production", "notes", "dsl"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "monochord" or alias.name.startswith("monochord."):
                    module_aliases.add(alias.asname or alias.name.split(".")[-1])
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "monochord" or mod.startswith("monochord."):
                for alias in node.names:
                    if alias.name in symbol_catalog:
                        local_name = alias.asname or alias.name
                        explicit_imports[local_name] = alias.name
                    elif alias.name in ("theory", "midi", "production", "notes", "dsl"):
                        module_aliases.add(alias.asname or alias.name)

    user_defs: Set[str] = set()
    stored_names: Set[str] = set()
    var_strings: Dict[str, Set[str]] = {}

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name not in explicit_imports:
                user_defs.add(node.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                all_args = list(node.args.posonlyargs) + list(node.args.args)
                defaults = list(node.args.defaults)
                default_offset = len(all_args) - len(defaults)
                for idx, arg in enumerate(all_args):
                    if arg.arg not in explicit_imports:
                        stored_names.add(arg.arg)
                    if idx >= default_offset:
                        def_expr = defaults[idx - default_offset]
                        for s in _extract_expr_strings(def_expr, {}):
                            var_strings.setdefault(arg.arg, set()).add(s)
                for kw_arg, kw_def in zip(node.args.kwonlyargs, node.args.kw_defaults):
                    if kw_arg.arg not in explicit_imports:
                        stored_names.add(kw_arg.arg)
                    if kw_def is not None:
                        for s in _extract_expr_strings(kw_def, {}):
                            var_strings.setdefault(kw_arg.arg, set()).add(s)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            if node.id not in explicit_imports:
                stored_names.add(node.id)
        elif isinstance(node, ast.Assign):
            if not isinstance(node.value, ast.Dict):
                strs = _extract_expr_strings(node.value, {})
                if strs:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            var_strings.setdefault(tgt.id, set()).update(strs)

    used_symbols: Set[str] = set()
    used_synths: Set[str] = set()
    used_fx: Set[str] = set()

    for node in ast.walk(tree):
        # 1. Symbol detection
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fn = node.func.id
                if fn in explicit_imports:
                    used_symbols.add(explicit_imports[fn])
                elif fn in symbol_catalog and fn not in user_defs:
                    used_symbols.add(fn)
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr in symbol_catalog:
                    val = node.func.value
                    if (isinstance(val, ast.Name) and val.id in module_aliases) or (
                        isinstance(val, ast.Attribute) and val.attr in module_aliases
                    ):
                        used_symbols.add(attr)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            attr = node.attr
            if attr in symbol_catalog:
                val = node.value
                if (isinstance(val, ast.Name) and val.id in module_aliases) or (
                    isinstance(val, ast.Attribute) and val.attr in module_aliases
                ):
                    used_symbols.add(attr)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            nm = node.id
            if nm in explicit_imports:
                used_symbols.add(explicit_imports[nm])
            elif nm in symbol_catalog and nm not in user_defs and nm not in stored_names:
                used_symbols.add(nm)

        # 2. Synth & FX detection on Calls, FunctionDefs, and Dicts
        if isinstance(node, ast.Call):
            call_name: Optional[str] = None
            if isinstance(node.func, ast.Name):
                call_name = explicit_imports.get(node.func.id, node.func.id)
            elif isinstance(node.func, ast.Attribute):
                call_name = node.func.attr

            if call_name == "use_synth":
                if node.args:
                    for s in _extract_expr_strings(node.args[0], var_strings):
                        ns = _normalize_synth_name(s)
                        if ns:
                            used_synths.add(ns)
                for kw in node.keywords:
                    if kw.arg in ("synth", "name", None) and kw.value is not None:
                        for s in _extract_expr_strings(kw.value, var_strings):
                            ns = _normalize_synth_name(s)
                            if ns:
                                used_synths.add(ns)
            elif call_name == "Voice" and len(node.args) >= 2:
                for s in _extract_expr_strings(node.args[1], var_strings):
                    ns = _normalize_synth_name(s)
                    if ns:
                        used_synths.add(ns)

            if call_name in ("fx", "set_fx"):
                if node.args:
                    for s in _extract_expr_strings(node.args[0], var_strings):
                        nf = _normalize_fx_name(s)
                        if nf:
                            used_fx.add(nf)
                for kw in node.keywords:
                    if kw.arg == "name" and kw.value is not None:
                        for s in _extract_expr_strings(kw.value, var_strings):
                            nf = _normalize_fx_name(s)
                            if nf:
                                used_fx.add(nf)

            if call_name == "bus":
                for kw in node.keywords:
                    if kw.arg == "fx" and kw.value is not None:
                        items = (
                            kw.value.elts
                            if isinstance(kw.value, (ast.List, ast.Tuple))
                            else [kw.value]
                        )
                        for item in items:
                            if not isinstance(item, ast.Call):
                                for s in _extract_expr_strings(item, var_strings):
                                    nf = _normalize_fx_name(s)
                                    if nf:
                                        used_fx.add(nf)

            for kw in node.keywords:
                if kw.arg == "synth" and kw.value is not None:
                    for s in _extract_expr_strings(kw.value, var_strings):
                        ns = _normalize_synth_name(s)
                        if ns:
                            used_synths.add(ns)

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_args = list(node.args.posonlyargs) + list(node.args.args)
            defaults = list(node.args.defaults)
            default_offset = len(all_args) - len(defaults)
            for idx, arg in enumerate(all_args):
                if arg.arg == "synth" and idx >= default_offset:
                    for s in _extract_expr_strings(defaults[idx - default_offset], var_strings):
                        ns = _normalize_synth_name(s)
                        if ns:
                            used_synths.add(ns)
            for kw_arg, kw_def in zip(node.args.kwonlyargs, node.args.kw_defaults):
                if kw_arg.arg == "synth" and kw_def is not None:
                    for s in _extract_expr_strings(kw_def, var_strings):
                        ns = _normalize_synth_name(s)
                        if ns:
                            used_synths.add(ns)

        elif isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == "synth" and v is not None:
                    for s in _extract_expr_strings(v, var_strings):
                        ns = _normalize_synth_name(s)
                        if ns:
                            used_synths.add(ns)

    return used_symbols, used_synths, used_fx


def _parse_prompted_features(
    proj: Dict[str, Any],
    symbol_catalog: Dict[str, str],
) -> Tuple[Set[str], Set[str], Set[str]]:
    """Determines which `(symbols, synths, fx)` were explicitly prompted in an `'advanced'` project's `features`."""
    complexity = str(proj.get("complexity") or proj.get("prompt_style") or "").strip().lower()
    if complexity != "advanced":
        return set(), set(), set()

    raw_features = proj.get("features") or proj.get("target_features") or []
    if isinstance(raw_features, str):
        raw_features = [raw_features]

    prompted_symbols: Set[str] = set()
    prompted_synths: Set[str] = set()
    prompted_fx: Set[str] = set()

    for entry in raw_features:
        text = str(entry)
        all_tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text))
        all_lower = {t.lower() for t in all_tokens}

        for sym in symbol_catalog:
            if sym in all_tokens or (sym != "Voice" and sym.lower() in all_lower):
                prompted_symbols.add(sym)

        # Strip keyword argument prefixes like `amp=` inside `bus(amp=...)` before matching synths/FX
        text_no_kwargs = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\s*=", " ", text)
        raw_tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text_no_kwargs))
        for tok in raw_tokens:
            if tok == "Voice":
                continue
            ns = _normalize_synth_name(tok)
            if ns:
                prompted_synths.add(ns)
            nf = _normalize_fx_name(tok)
            if nf:
                prompted_fx.add(nf)

    return prompted_symbols, prompted_synths, prompted_fx


def collect_feature_usage(
    root_dir: str,
    projects: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Scans all projects' final `song.py` and `palette.py` via AST and aggregates feature usage."""
    abs_root = os.path.abspath(root_dir)
    symbol_catalog = _exported_symbol_catalog()
    canonical_synths = _canonical_synths()
    canonical_fx = _canonical_fx()

    symbols_report: Dict[str, Dict[str, Any]] = {
        sym: {
            "total": 0,
            "organic": 0,
            "prompted": 0,
            "module": mod_name,
            "projects": [],
            "organic_projects": [],
            "prompted_projects": [],
        }
        for sym, mod_name in symbol_catalog.items()
    }
    synths_report: Dict[str, Dict[str, Any]] = {
        s: {
            "total": 0,
            "organic": 0,
            "prompted": 0,
            "projects": [],
            "organic_projects": [],
            "prompted_projects": [],
        }
        for s in canonical_synths
    }
    fx_report: Dict[str, Dict[str, Any]] = {
        f: {
            "total": 0,
            "organic": 0,
            "prompted": 0,
            "projects": [],
            "organic_projects": [],
            "prompted_projects": [],
        }
        for f in canonical_fx
    }

    for proj in projects:
        slug = proj["slug"]
        proj_dir = os.path.join(abs_root, slug)
        script_files = _iter_project_script_files(proj_dir)

        proj_symbols: Set[str] = set()
        proj_synths: Set[str] = set()
        proj_fx: Set[str] = set()
        for py_path in script_files:
            f_syms, f_synths, f_fx = _scan_python_file_ast(py_path, symbol_catalog)
            proj_symbols.update(f_syms)
            proj_synths.update(f_synths)
            proj_fx.update(f_fx)

        prompted_syms, prompted_synths, prompted_fx = _parse_prompted_features(proj, symbol_catalog)

        for sym in sorted(proj_symbols):
            entry = symbols_report[sym]
            entry["total"] += 1
            entry["projects"].append(slug)
            if sym in prompted_syms:
                entry["prompted"] += 1
                entry["prompted_projects"].append(slug)
            else:
                entry["organic"] += 1
                entry["organic_projects"].append(slug)

        for s in sorted(proj_synths):
            if s not in synths_report:
                synths_report[s] = {
                    "total": 0,
                    "organic": 0,
                    "prompted": 0,
                    "projects": [],
                    "organic_projects": [],
                    "prompted_projects": [],
                }
            entry = synths_report[s]
            entry["total"] += 1
            entry["projects"].append(slug)
            if s in prompted_synths:
                entry["prompted"] += 1
                entry["prompted_projects"].append(slug)
            else:
                entry["organic"] += 1
                entry["organic_projects"].append(slug)

        for f in sorted(proj_fx):
            if f not in fx_report:
                fx_report[f] = {
                    "total": 0,
                    "organic": 0,
                    "prompted": 0,
                    "projects": [],
                    "organic_projects": [],
                    "prompted_projects": [],
                }
            entry = fx_report[f]
            entry["total"] += 1
            entry["projects"].append(slug)
            if f in prompted_fx:
                entry["prompted"] += 1
                entry["prompted_projects"].append(slug)
            else:
                entry["organic"] += 1
                entry["organic_projects"].append(slug)

    unused_exports = sorted(
        sym for sym, info in symbols_report.items() if info["total"] == 0
    )

    return {
        "total_projects": len(projects),
        "symbols": symbols_report,
        "synths": synths_report,
        "fx": fx_report,
        "unused_exports": unused_exports,
    }


def _format_feature_usage_markdown(feature_usage: Dict[str, Any]) -> List[str]:
    """Formats a compact Markdown summary of AST feature usage."""
    total_proj = feature_usage.get("total_projects", 0)
    symbols = feature_usage.get("symbols", {})
    synths = feature_usage.get("synths", {})
    fx_map = feature_usage.get("fx", {})
    unused = feature_usage.get("unused_exports", [])

    lines: List[str] = [
        "",
        "## Feature Usage (AST Scan)",
        "",
        "| Symbol | Module | Total | Organic | Prompted |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    used_syms = [
        (sym, info) for sym, info in symbols.items() if info["total"] > 0
    ]
    used_syms.sort(key=lambda item: (-item[1]["total"], -item[1]["organic"], item[0]))
    for sym, info in used_syms:
        lines.append(
            f"| `{sym}` | `{info['module']}` | {info['total']}/{total_proj} | "
            f"{info['organic']} | {info['prompted']} |"
        )

    used_synths = [
        f"`{k}` ({v['total']}: {v['organic']} org / {v['prompted']} prm)"
        for k, v in sorted(synths.items(), key=lambda x: (-x[1]["total"], x[0]))
        if v["total"] > 0
    ]
    unused_synths = [f"`{k}`" for k, v in sorted(synths.items()) if v["total"] == 0]
    lines.append("")
    lines.append(
        "- **Synths used**: " + (", ".join(used_synths) if used_synths else "none")
    )
    if unused_synths:
        lines.append("- **Synths unused (0/" + str(total_proj) + ")**: " + ", ".join(unused_synths))

    used_fx = [
        f"`{k}` ({v['total']}: {v['organic']} org / {v['prompted']} prm)"
        for k, v in sorted(fx_map.items(), key=lambda x: (-x[1]["total"], x[0]))
        if v["total"] > 0
    ]
    unused_fx = [f"`{k}`" for k, v in sorted(fx_map.items()) if v["total"] == 0]
    lines.append(
        "- **FX used**: " + (", ".join(used_fx) if used_fx else "none")
    )
    if unused_fx:
        lines.append("- **FX unused (0/" + str(total_proj) + ")**: " + ", ".join(unused_fx))

    unused_str = ", ".join(f"`{u}`" for u in unused) if unused else "none"
    lines.append(
        f"- **Unused exports ({len(unused)}/{len(symbols)} with 0/{total_proj} usage)**: {unused_str}"
    )
    return lines


_FENCED_JSON_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


def _iter_repro_scripts(proj_dir: str) -> List[str]:
    """Finds runnable bug repro Python scripts under `repros/` or `_probe*.py` / `_repro*.py`."""
    if not os.path.isdir(proj_dir):
        return []
    found: List[str] = []
    repros_dir = os.path.join(proj_dir, "repros")
    if os.path.isdir(repros_dir):
        for dirpath, dirnames, filenames in os.walk(repros_dir):
            dirnames[:] = sorted(
                d for d in dirnames if d not in _SKIP_SCAN_DIRS and not d.startswith(".") and not d.startswith("_")
            )
            for fname in sorted(filenames):
                if fname.endswith(".py"):
                    found.append(os.path.relpath(os.path.join(dirpath, fname), proj_dir))
    for fname in sorted(os.listdir(proj_dir)):
        if fname.endswith(".py") and (
            fname.startswith("_probe") or fname.startswith("_repro") or fname.startswith("repro_")
        ):
            found.append(fname)
    return sorted(set(found))


def _parse_feedback_triage_metadata(fb_path: str) -> Dict[str, List[Dict[str, Any]]]:
    """Extracts structured triage JSON from the last ```json``` block in `fb_path`, with Markdown fallback."""
    empty: Dict[str, List[Dict[str, Any]]] = {"bugs": [], "friction": [], "feature_requests": []}
    if not os.path.isfile(fb_path):
        return empty
    try:
        with open(fb_path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except Exception:
        return empty

    matches = _FENCED_JSON_RE.findall(text)
    for raw_json in reversed(matches):
        try:
            parsed = json.loads(raw_json)
        except Exception:
            continue
        if isinstance(parsed, dict) and any(k in parsed for k in ("bugs", "friction", "feature_requests")):
            out: Dict[str, List[Dict[str, Any]]] = {"bugs": [], "friction": [], "feature_requests": []}
            for key in ("bugs", "friction", "feature_requests"):
                items = parsed.get(key)
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict):
                            out[key].append(item)
            return out

    # Markdown fallback when no structured JSON block was included
    section = ""
    for line in text.splitlines():
        stripped = line.strip()
        low = stripped.lower()
        if stripped.startswith("## "):
            if "bug" in low:
                section = "bugs"
            elif "friction" in low:
                section = "friction"
            elif "feature" in low:
                section = "feature_requests"
            else:
                section = ""
        elif stripped.startswith("### ") and section in ("bugs", "feature_requests"):
            heading = stripped.lstrip("#").strip()
            if "recipe" in heading.lower() or heading.lower().startswith("none"):
                if "recipe" in heading.lower():
                    section = ""
                continue
            empty[section].append({"title": heading, "area": "unspecified"})
    return empty


def collect_convergence_and_repros(
    root_dir: str,
    projects: List[Dict[str, Any]],
    version: str,
) -> Dict[str, Any]:
    """Aggregates repro scripts and cross-agent convergence across orthogonal personas, models, and modes."""
    abs_root = os.path.abspath(root_dir)
    per_project: Dict[str, Any] = {}
    area_buckets: Dict[str, Dict[str, Any]] = {}
    all_repros: List[str] = []
    total_bugs = 0
    total_feature_reqs = 0

    for proj in projects:
        slug = proj["slug"]
        proj_dir = os.path.join(abs_root, slug)
        repros = _iter_repro_scripts(proj_dir)
        for rp in repros:
            all_repros.append(f"{slug}/{rp}")

        fb_cand = os.path.join(proj_dir, f"FEEDBACK_{version}.md")
        if not os.path.isfile(fb_cand):
            fb_cand = os.path.join(proj_dir, "FEEDBACK.md")
        meta = _parse_feedback_triage_metadata(fb_cand)
        bugs = meta["bugs"]
        friction = meta["friction"]
        freq = meta["feature_requests"]
        total_bugs += len(bugs)
        total_feature_reqs += len(freq)

        model_tier = proj.get("model_tier") or "inherit"
        wf_id = proj.get("workflow_id") or "default"
        mode = proj.get("mode") or "greenfield"
        complexity = proj.get("complexity") or "unknown"

        per_project[slug] = {
            "mode": mode,
            "model_tier": model_tier,
            "workflow_id": wf_id,
            "complexity": complexity,
            "repros": repros,
            "bugs": bugs,
            "friction": friction,
            "feature_requests": freq,
        }

        for kind, items in [("bugs", bugs), ("friction", friction), ("feature_requests", freq)]:
            for item in items:
                raw_area = str(item.get("area") or "unspecified").strip().lower()
                area = raw_area.split("|")[0].strip() or "unspecified"
                bucket = area_buckets.setdefault(
                    area,
                    {
                        "projects": set(),
                        "model_tiers": set(),
                        "workflow_ids": set(),
                        "modes": set(),
                        "complexities": set(),
                        "bugs": [],
                        "friction": [],
                        "feature_requests": [],
                    },
                )
                bucket["projects"].add(slug)
                bucket["model_tiers"].add(model_tier)
                bucket["workflow_ids"].add(wf_id)
                bucket["modes"].add(mode)
                bucket["complexities"].add(complexity)
                label = str(item.get("title") or item.get("summary") or "").strip()
                if label:
                    bucket[kind].append({"project": slug, "model_tier": model_tier, "workflow_id": wf_id, "text": label})

    serialized_areas: Dict[str, Any] = {}
    for area, b in sorted(
        area_buckets.items(),
        key=lambda kv: (-len(kv[1]["projects"]), -len(kv[1]["workflow_ids"]), kv[0]),
    ):
        serialized_areas[area] = {
            "project_count": len(b["projects"]),
            "distinct_models": sorted(b["model_tiers"]),
            "distinct_workflows": sorted(b["workflow_ids"]),
            "distinct_modes": sorted(b["modes"]),
            "distinct_complexities": sorted(b["complexities"]),
            "orthogonal_convergence": (
                len(b["projects"]) >= 2 and len(b["workflow_ids"]) >= 2
            ),
            "cross_model_convergence": len(b["model_tiers"]) >= 2,
            "projects": sorted(b["projects"]),
            "bugs": b["bugs"],
            "friction": b["friction"],
            "feature_requests": b["feature_requests"],
        }

    return {
        "total_reported_bugs": total_bugs,
        "total_reported_feature_requests": total_feature_reqs,
        "repro_scripts": all_repros,
        "by_area": serialized_areas,
        "projects": per_project,
    }


def _format_convergence_markdown(convergence: Dict[str, Any]) -> List[str]:
    lines: List[str] = [
        "",
        "## Triage & Cross-Agent Convergence",
        "",
        f"- **Reported bugs**: {convergence.get('total_reported_bugs', 0)} "
        f"| **Reported feature requests**: {convergence.get('total_reported_feature_requests', 0)} "
        f"| **Runnable repro scripts**: {len(convergence.get('repro_scripts', []))}",
    ]
    repros = convergence.get("repro_scripts") or []
    if repros:
        lines.append("- **Repro files**: " + ", ".join(f"`{r}`" for r in repros))
    by_area = convergence.get("by_area") or {}
    if by_area:
        lines.extend(
            [
                "",
                "| Area | Projects | Models | Personas/Workflows | Bugs | Feature Reqs | Signal |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for area, info in by_area.items():
            sig_parts: List[str] = []
            if info.get("cross_model_convergence"):
                sig_parts.append("cross-model")
            if info.get("orthogonal_convergence"):
                sig_parts.append("multi-persona")
            sig = ", ".join(sig_parts) if sig_parts else "single-source"
            lines.append(
                f"| `{area}` | {info['project_count']} | {len(info['distinct_models'])} "
                f"({','.join(info['distinct_models'])}) | {len(info['distinct_workflows'])} | "
                f"{len(info['bugs'])} | {len(info['feature_requests'])} | {sig} |"
            )
    return lines


def verify_workspace(
    root_dir: str,
    spec_path: Optional[str] = None,
    version: Optional[str] = None,
) -> Dict[str, Any]:
    """Verifies all 10 projects under `root_dir` against `projects.json`."""
    abs_root = os.path.abspath(root_dir)
    ver = version or monochord.__version__
    resolved_spec = spec_path or os.path.join(abs_root, "projects.json")

    if not os.path.isfile(resolved_spec):
        return {
            "ok": False,
            "version": ver,
            "root": abs_root,
            "errors": [f"Specification file not found: {resolved_spec}"],
            "projects": [],
            "markdown_table": f"Specification file not found: {resolved_spec}",
        }

    with open(resolved_spec, encoding="utf-8") as f:
        raw_spec = json.load(f)

    spec_version: Optional[str] = None
    if isinstance(raw_spec, dict) and raw_spec.get("version"):
        spec_version = str(raw_spec["version"])

    projects = validate_projects_spec(raw_spec)
    results: List[Dict[str, Any]] = []
    errors: List[str] = []
    wavs_expected = 0
    wavs_rendered = 0
    feedback_ready = 0

    for proj in projects:
        slug = proj["slug"]
        proj_dir = os.path.join(abs_root, slug)
        proj_errors: List[str] = []

        if not os.path.isdir(proj_dir):
            proj_errors.append(f"Project directory missing: {proj_dir}")

        fb_ok, fb_headline, fb_err = _sync_and_check_feedback(proj_dir, ver, spec_version=spec_version)
        if fb_ok:
            feedback_ready += 1
        else:
            proj_errors.append(fb_err)

        if proj["type"] == "single":
            wavs_expected += 1
            script_path = os.path.join(proj_dir, "song.py")
            if not os.path.isfile(script_path):
                proj_errors.append("missing song.py")
            wav_path = os.path.join(proj_dir, "render", "song.wav")
            wav_ok, actual_sec, wav_err = _inspect_wav(wav_path)
            if wav_ok:
                wavs_rendered += 1
            else:
                proj_errors.append(f"render/song.wav: {wav_err}")

            proj_ok = len(proj_errors) == 0
            for err in proj_errors:
                errors.append(f"{slug}: {err}")

            results.append(
                {
                    "slug": slug,
                    "title": proj["title"],
                    "type": "single",
                    "mode": proj.get("mode", "greenfield"),
                    "model_tier": proj.get("model_tier", "inherit"),
                    "style": proj["style"],
                    "complexity": proj["complexity"],
                    "target_duration_minutes": proj["target_duration_minutes"],
                    "target_duration_seconds": proj["target_duration_seconds"],
                    "actual_duration_seconds": actual_sec,
                    "wav_ok": wav_ok,
                    "feedback_ok": fb_ok,
                    "feedback_headline": fb_headline,
                    "ok": proj_ok,
                    "errors": proj_errors,
                }
            )
        else:
            # Suite: 2 movement WAVs + 1 stitched suite.wav = 3 WAVs
            wavs_expected += len(proj["movements"]) + 1
            palette_ok = os.path.isfile(os.path.join(proj_dir, "palette.py"))
            if not palette_ok:
                proj_errors.append("missing palette.py")

            mvt_results: List[Dict[str, Any]] = []
            for mvt in proj["movements"]:
                m_slug = mvt["slug"]
                m_dir = os.path.join(proj_dir, m_slug)
                m_script = os.path.join(m_dir, "song.py")
                if not os.path.isfile(m_script):
                    proj_errors.append(f"{m_slug}: missing song.py")
                m_wav = os.path.join(m_dir, "render", "song.wav")
                m_ok, m_sec, m_err = _inspect_wav(m_wav)
                if m_ok:
                    wavs_rendered += 1
                else:
                    proj_errors.append(f"{m_slug}/render/song.wav: {m_err}")
                mvt_results.append(
                    {
                        "slug": m_slug,
                        "target_duration_seconds": mvt["target_duration_seconds"],
                        "actual_duration_seconds": m_sec,
                        "wav_ok": m_ok,
                    }
                )

            suite_wav = os.path.join(proj_dir, "suite.wav")
            alt_suite_wav = os.path.join(proj_dir, "render", "suite.wav")
            if not os.path.isfile(suite_wav) and os.path.isfile(alt_suite_wav):
                shutil.copyfile(alt_suite_wav, suite_wav)
            s_ok, s_sec, s_err = _inspect_wav(suite_wav)
            if s_ok:
                wavs_rendered += 1
            else:
                proj_errors.append(f"suite.wav: {s_err}")

            proj_ok = len(proj_errors) == 0
            for err in proj_errors:
                errors.append(f"{slug}: {err}")

            results.append(
                {
                    "slug": slug,
                    "title": proj["title"],
                    "type": "suite",
                    "mode": proj.get("mode", "greenfield"),
                    "model_tier": proj.get("model_tier", "inherit"),
                    "style": proj["style"],
                    "complexity": proj["complexity"],
                    "target_duration_minutes": proj["target_duration_minutes"],
                    "target_duration_seconds": proj["target_duration_seconds"],
                    "actual_duration_seconds": s_sec,
                    "palette_ok": palette_ok,
                    "movements": mvt_results,
                    "suite_wav_ok": s_ok,
                    "feedback_ok": fb_ok,
                    "feedback_headline": fb_headline,
                    "ok": proj_ok,
                    "errors": proj_errors,
                }
            )

    projects_passed = sum(1 for r in results if r["ok"])
    overall_ok = projects_passed == len(projects) and len(errors) == 0

    table_lines = [
        f"# Simulated User Test Summary (Monochord v{ver})",
        "",
        f"- **Projects passed**: {projects_passed}/{len(projects)}",
        f"- **WAV files rendered**: {wavs_rendered}/{wavs_expected} (13 movement/single WAVs + 3 stitched `suite.wav`)",
        f"- **Feedback reports (`FEEDBACK_{ver}.md` & `FEEDBACK.md`)**: {feedback_ready}/{len(projects)}",
        "",
        "| # | Slug | Type | Mode | Tier | Prompt | Style | Target | Actual | Render | Feedback |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for idx, r in enumerate(results, start=1):
        target_str = f"{r['target_duration_minutes']:.1f}m ({r['target_duration_seconds']:.0f}s)"
        if r["type"] == "single":
            actual_str = f"{r['actual_duration_seconds']:.1f}s" if r["wav_ok"] else "-"
            render_str = "PASS" if r["wav_ok"] else "FAIL"
        else:
            m_secs = "/".join(f"{m['actual_duration_seconds']:.0f}s" for m in r["movements"])
            actual_str = f"{r['actual_duration_seconds']:.1f}s ({m_secs})" if r["suite_wav_ok"] else f"- ({m_secs})"
            all_m_ok = all(m["wav_ok"] for m in r["movements"]) and r["suite_wav_ok"] and r["palette_ok"]
            render_str = "PASS" if all_m_ok else "FAIL"
        fb_str = f"`FEEDBACK_{ver}.md`" if r["feedback_ok"] else "MISSING"
        table_lines.append(
            f"| {idx} | `{r['slug']}` | {r['type']} | `{r['mode']}` | `{r['model_tier']}` | {r['complexity']} | {r['style']} | "
            f"{target_str} | {actual_str} | {render_str} | {fb_str} |"
        )

    if errors:
        table_lines.append("")
        table_lines.append("## Verification Errors")
        for err in errors:
            table_lines.append(f"- {err}")

    feature_usage = collect_feature_usage(abs_root, projects)
    convergence = collect_convergence_and_repros(abs_root, projects, ver)
    feature_usage_path = os.path.join(abs_root, FEATURE_USAGE_FILENAME)
    convergence_path = os.path.join(abs_root, CONVERGENCE_FILENAME)
    if os.path.isdir(abs_root):
        with open(feature_usage_path, "w", encoding="utf-8") as f:
            json.dump(feature_usage, f, indent=2)
            f.write("\n")
        with open(convergence_path, "w", encoding="utf-8") as f:
            json.dump(convergence, f, indent=2)
            f.write("\n")

    table_lines.extend(_format_convergence_markdown(convergence))
    table_lines.extend(_format_feature_usage_markdown(feature_usage))

    return {
        "ok": overall_ok,
        "version": ver,
        "root": abs_root,
        "projects_total": len(projects),
        "projects_passed": projects_passed,
        "wavs_expected": wavs_expected,
        "wavs_rendered": wavs_rendered,
        "feedback_files_ready": feedback_ready,
        "errors": errors,
        "projects": results,
        "feature_usage": feature_usage,
        "feature_usage_path": feature_usage_path,
        "convergence": convergence,
        "convergence_path": convergence_path,
        "markdown_table": "\n".join(table_lines),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Monochord 10-project automated simulated-user test harness."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    default_root = os.path.join(REPO_ROOT, "test-automation")

    p_prep = sub.add_parser("prepare", help="Nuke and recreate a clean test-automation/ directory.")
    p_prep.add_argument("--root", default=default_root, help="Target test-automation directory.")
    p_prep.add_argument("--seed", type=int, default=None, help="Reproduce an earlier run's draws.")
    p_prep.add_argument("--json", action="store_true", help="Output JSON.")

    p_val = sub.add_parser("validate", help="Validate one or more project specification JSON files.")
    p_val.add_argument("--spec", action="append", required=True, help="Path to projects.json (repeatable to merge split specs).")
    p_val.add_argument("--json", action="store_true", help="Output JSON.")

    p_init = sub.add_parser("init", help="Validate spec(s), clean root, and scaffold all 10 projects with assets.")
    p_init.add_argument("--spec", action="append", required=True, help="Path to projects.json (repeatable to merge split specs).")
    p_init.add_argument("--root", default=default_root, help="Target test-automation directory.")
    p_init.add_argument("--no-clean", action="store_true", help="Do not nuke existing root before scaffolding.")
    p_init.add_argument("--json", action="store_true", help="Output JSON.")

    p_ver = sub.add_parser("verify", help="Verify all 10 projects, WAV renders, and FEEDBACK reports.")
    p_ver.add_argument("--root", default=default_root, help="Target test-automation directory.")
    p_ver.add_argument("--spec", default=None, help="Optional path to projects.json.")
    p_ver.add_argument("--json", action="store_true", help="Output JSON.")

    args = parser.parse_args(argv)

    try:
        if args.command == "prepare":
            abs_root = nuke_workspace(args.root)
            draws = draw_run_parameters(args.seed)
            draws_path = _write_draws(abs_root, draws)
            payload = {
                "ok": True,
                "version": monochord.__version__,
                "root": abs_root,
                "draws_path": draws_path,
                **draws,
            }
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                print(
                    f"Prepared clean workspace at {abs_root} (Monochord v{monochord.__version__}); "
                    f"draws (seed {draws['seed']}) in {draws_path}"
                )
            return 0

        if args.command == "validate":
            raw = _load_and_merge_specs(args.spec)
            normalized = validate_projects_spec(raw)
            payload = {"ok": True, "version": monochord.__version__, "projects_count": len(normalized), "projects": normalized}
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"Validated {len(normalized)} projects (7 single + 3 two-movement suites).")
            return 0

        if args.command == "init":
            raw = _load_and_merge_specs(args.spec)
            res = scaffold_projects(raw, args.root, clean=not args.no_clean)
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                print(
                    f"Initialized {res['projects_count']} projects in {res['root']} "
                    f"(Monochord v{res['version']})."
                )
            return 0

        if args.command == "verify":
            res = verify_workspace(args.root, spec_path=args.spec)
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                print(res["markdown_table"])
            return 0 if res["ok"] else 1

    except Exception as exc:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
