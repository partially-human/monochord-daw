"""Monochord progressive disclosure guide system.

Displays topic-specific guides for agents and users, keeping the core
context window small while providing deep reference on demand.
"""

import os
import sys
from typing import Dict, List, Optional

TOPICS: Dict[str, str] = {
    "sounds": "Palette of ~15 instrument recipes across genres (piano, rhodes, organ, bass, synths, mallets, winds, pads)",
    "expressive": "Rubato, vibrato, phrasing, vocal expression, and continuous dynamics",
    "groove": "Swing, groove presets, microtiming, and humanization",
    "theory": "Serialism (ToneRow), tuplets, harmonic series, modes, and world scales",
    "sounddesign": "Routing (bus, sidechain), automation, procedural generators, and EQ",
    "midi": "MIDI file ingestion, playback, layering, and sequence inspection",
    "suite": "Multi-movement suites: shared palette.py, exact movement length/tails, and monochord stitch",
    "suggest": "Interactive A/B suggestion proposals (_suggestions/), review player, and implementing approved changes",
}

_TOPIC_ALIASES: Dict[str, str] = {
    "sampling": "sounds",
    "samples": "sounds",
}

_GUIDES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "guides")


def list_topics() -> str:
    """Returns a one-line description for each available topic."""
    lines = ["Available topic guides (use 'monochord guide <topic>'):"]
    max_len = max(len(t) for t in TOPICS)
    for topic, desc in sorted(TOPICS.items()):
        lines.append(f"  {topic.ljust(max_len)} - {desc}")
    return "\n".join(lines)


def get_topic_content(topic: str) -> str:
    """Loads and returns markdown content for the given topic name."""
    clean_topic = _TOPIC_ALIASES.get(topic.lower().strip(), topic.lower().strip())
    if clean_topic not in TOPICS:
        valid = ", ".join(sorted(TOPICS.keys()))
        raise ValueError(
            f"Unknown topic '{topic}'. Valid choices: {valid}"
        )
    file_path = os.path.join(_GUIDES_DIR, f"{clean_topic}.md")
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Guide file not found for topic '{clean_topic}': {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def show_guide(topic: Optional[str] = None) -> int:
    """CLI handler for `monochord guide [topic]`."""
    if not topic:
        print(list_topics())
        return 0
    try:
        content = get_topic_content(topic)
        print(content)
        return 0
    except ValueError as e:
        print(f"monochord guide: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"monochord guide error: {e}", file=sys.stderr)
        return 1
