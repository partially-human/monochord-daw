#!/usr/bin/env python3
"""Monochord Demonstration Track (`monochord demo`).

Renders (and optionally plays) a multi-section demonstration track showcasing
native synths, chords, electronic drums, sliced loops, and effects.
For auditioning individual synths and sound palette recipes, use `monochord audition`.
"""

import contextlib
import io
import json
import os
from typing import Any, Dict, Optional

from monochord import (
    chord,
    fx,
    play,
    run_track,
    sample,
    scale,
    sleep,
    use_bpm,
    use_random_seed,
    use_synth,
)


def play_drums():
    """Demonstrates audio samples: punchy drums and sliced Amen break."""
    # 2 bars of classic beat
    for _ in range(2):
        for step in range(8):
            if step in (0, 4):
                sample("kick", amp=0.9)
            if step in (2, 6):
                sample("snare", amp=0.8, pan=0.1)
            if step % 2 == 1:
                sample("hat_closed", amp=0.4, pan=-0.2)
            sleep(0.25)

    # Sliced Amen break fill
    amen_slices = [0, 2, 4, 6, 8, 10, 12, 15]
    for s in amen_slices:
        sample("loop_amen", beat_stretch=2, num_slices=16, slice=s, amp=0.85)
        sleep(0.25)


def play_chords():
    """Plays an evocative chord progression with reverb using the lush :dsaw / :prophet synth."""
    use_synth("dsaw")
    progression = [
        ("A3", "minor7"),
        ("F3", "maj7"),
        ("C3", "major"),
        ("G3", "7"),
    ]

    with fx("reverb", room=0.75, damp=0.4):
        for root, chord_type in progression:
            ch = chord(root, chord_type)
            play(ch, amp=0.5, attack=0.1, sustain=1.0, release=1.0, detune=12)
            sleep(2.0)


def play_bassline():
    """Plays an energetic rolling bassline using the :saw synth."""
    use_synth("saw")
    bass_notes = ["A2", "A2", "C3", "A2", "F2", "F2", "A2", "F2",
                  "C2", "C2", "E2", "C2", "G2", "G2", "B2", "G2"]

    for note in bass_notes:
        play(note, amp=0.7, attack=0.01, release=0.35, pan=-0.2, cutoff=95)
        sleep(0.5)


def play_melody():
    """Plays an arpeggiated melodic lead with sync'd echo using the :fm and :beep synths."""
    notes = scale("A4", "minor_pentatonic")
    # Pattern of scale indices
    pattern = [0, 2, 4, 3, 2, 4, 5, 4, 3, 1, 2, 0, 4, 3, 2, 1]

    with fx("echo", phase=0.25, decay=1.5, mix=0.4):
        use_synth("fm")
        for i, idx in enumerate(pattern):
            n = notes[idx % len(notes)]
            # Alternate stereo panning across ears
            p = -0.6 if i % 2 == 0 else 0.6
            play(n, amp=0.45, attack=0.01, release=0.4, pan=p, mod_index=1.8)
            sleep(0.25)

        use_synth("beep")
        for i, idx in enumerate(reversed(pattern)):
            n = notes[idx % len(notes)]
            p = 0.5 if i % 2 == 0 else -0.5
            play(n + 12, amp=0.35, attack=0.02, release=0.3, pan=p)
            sleep(0.25)


def render_demo_track(
    output_file: str = "demo_track.wav",
    play_after: bool = True,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Renders (and optionally plays) the bundled multi-section demo track."""
    buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.ExitStack() as stack:
        if quiet:
            stack.enter_context(contextlib.redirect_stdout(buf))
            stack.enter_context(contextlib.redirect_stderr(err_buf))
        print("==================================================")
        print("      🎹 Monochord (an agent-driven Linux DAW) 🎵 ")
        print("==================================================")

        with run_track(output_file, play_after=play_after) as session:
            use_random_seed(0)
            use_bpm(124)
            clock = session.clock

            print("1. Intro: Warm pad chords...")
            play_chords()

            print("2. Section A: Rolling synth bassline...")
            play_bassline()

            print("3. Section B: Electronic drums & sliced Amen break...")
            play_drums()

            print("4. Section C: Arpeggiated FM melody...")
            play_melody()

            print("5. Outro: Final chord fade...")
            use_synth("dsaw")
            play(chord("A3", "minor"), amp=0.6, attack=0.4, sustain=1.5, release=3.0)
            sleep(3.0)

            total_beats = round(clock.logical_beats, 3)
            total_seconds = round(clock.logical_seconds, 3)
            if (
                hasattr(session.backend, "total_frames")
                and getattr(session.backend, "sample_rate", 0) > 0
            ):
                total_seconds = round(
                    max(total_seconds, session.backend.total_frames / session.backend.sample_rate),
                    3,
                )

        print("==================================================")
        print(f"🎉 Done! Audio generated at: {output_file}")
        print(f"👉 To play it anytime on your system, run:")
        print(f"   pw-play {output_file}   # or: aplay {output_file}")
        print("==================================================")

    return {
        "ok": True,
        "mode": "track",
        "output": os.path.abspath(output_file),
        "bpm": 124.0,
        "duration_beats": total_beats,
        "duration_seconds": total_seconds,
    }


def main(
    output_file: Optional[str] = None,
    play_after: Optional[bool] = None,
    as_json: bool = False,
) -> Dict[str, Any]:
    """Entry point for `monochord demo`."""
    out = output_file or "demo_track.wav"
    effective_play = True if play_after is None else bool(play_after)
    report = render_demo_track(output_file=out, play_after=effective_play, quiet=as_json)

    if as_json:
        print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
