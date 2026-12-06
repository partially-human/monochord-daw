"""Command line entry point: `monochord run|play|suggest|check|render|compare|stitch|inspect|api|guide|init|doctor|demo|audition`."""

import argparse
import contextlib
import io
import json
import math
import os
import runpy
import sys
import traceback
from typing import Any, List, Optional

# Ensure the repository root is on sys.path when invoked directly as `python3 monochord/cli.py`
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _json_dumps(obj: Any, indent: Optional[int] = 2, separators: Optional[tuple] = None) -> str:
    return json.dumps(
        _sanitize_json_value(obj),
        indent=indent,
        separators=separators,
        allow_nan=False,
    )


def get_version_string() -> str:
    import numpy as np
    from monochord import __version__

    np_info = f"numpy: {getattr(np, '__version__', 'installed')}, vectorized"
    return f"monochord {__version__} ({np_info})"


def _run_suggest_cli(tokens: List[str]) -> int:
    """Parses and executes `monochord suggest [target | render | status | clear]`."""
    from monochord.suggest import (
        clear_suggestions,
        format_suggest_clear_report,
        format_suggest_render_report,
        format_suggest_status_report,
        get_suggestions_status,
        render_suggestions,
        resolve_render_cli_args,
        run_suggest_app,
    )

    subcmd: Optional[str] = None
    sub_tokens: List[str] = list(tokens)
    has_start_flag = False
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--":
            break
        if tok == "--start":
            has_start_flag = True
            i += 2
            continue
        if tok.startswith("--start="):
            has_start_flag = True
            i += 1
            continue
        if tok.startswith("-"):
            i += 1
            continue
        if tok in ("render", "status", "clear") and not has_start_flag:
            subcmd = tok
            sub_tokens = tokens[:i] + tokens[i + 1 :]
        break

    if subcmd == "render":
        r_parser = argparse.ArgumentParser(
            prog="monochord suggest render",
            description="Validate and fast-render suggestion excerpt clips and diffs under _suggestions/",
        )
        r_parser.add_argument(
            "pos",
            nargs="*",
            default=[],
            metavar="TARGET_OR_ID",
            help="optional target directory/script and/or suggestion ID (e.g. [target] [id])",
        )
        r_parser.add_argument(
            "--all",
            action="store_true",
            help="render all suggestions in _suggestions/ (default when no ID is given)",
        )
        r_parser.add_argument(
            "--render-baseline",
            action="store_true",
            help="render baseline WAV first if render/song.wav does not exist yet",
        )
        r_parser.add_argument(
            "--json",
            action="store_true",
            help="machine-readable JSON report",
        )
        r_args = r_parser.parse_args(sub_tokens)
        try:
            target_arg, sug_id, eff_all = resolve_render_cli_args(
                r_args.pos, render_all=bool(r_args.all)
            )
            report = render_suggestions(
                target=target_arg,
                suggestion_id=sug_id,
                render_all=eff_all,
                render_baseline=bool(r_args.render_baseline),
            )
        except FileNotFoundError as err:
            if r_args.json:
                print(
                    _json_dumps(
                        {
                            "ok": False,
                            "error": str(err),
                            "errors": [{"id": None, "type": "FileNotFoundError", "message": str(err)}],
                        },
                        indent=2,
                    )
                )
            else:
                print(f"monochord suggest render: {err}", file=sys.stderr)
            return 2
        except (ValueError, TypeError, RuntimeError, OSError) as err:
            if r_args.json:
                print(
                    _json_dumps(
                        {
                            "ok": False,
                            "error": str(err),
                            "errors": [{"id": None, "type": type(err).__name__, "message": str(err)}],
                        },
                        indent=2,
                    )
                )
            else:
                print(f"monochord suggest render: {err}", file=sys.stderr)
            return 1

        if r_args.json:
            print(_json_dumps(report, indent=2))
        else:
            print(format_suggest_render_report(report))
        return 0 if report.get("ok") else 1

    if subcmd == "status":
        s_parser = argparse.ArgumentParser(
            prog="monochord suggest status",
            description="Show all suggestions merged with _suggestions/decisions.json and staleness checks",
        )
        s_parser.add_argument(
            "target",
            nargs="?",
            default=".",
            help="project/movement directory or .py script (default: .)",
        )
        s_parser.add_argument(
            "--json",
            action="store_true",
            help="machine-readable JSON status report",
        )
        s_args = s_parser.parse_args(sub_tokens)
        try:
            report = get_suggestions_status(target=s_args.target)
        except FileNotFoundError as err:
            if s_args.json:
                print(
                    _json_dumps(
                        {
                            "ok": False,
                            "error": str(err),
                            "errors": [{"id": None, "type": "FileNotFoundError", "message": str(err)}],
                        },
                        indent=2,
                    )
                )
            else:
                print(f"monochord suggest status: {err}", file=sys.stderr)
            return 2
        except (ValueError, TypeError, RuntimeError, OSError) as err:
            if s_args.json:
                print(
                    _json_dumps(
                        {
                            "ok": False,
                            "error": str(err),
                            "errors": [{"id": None, "type": type(err).__name__, "message": str(err)}],
                        },
                        indent=2,
                    )
                )
            else:
                print(f"monochord suggest status: {err}", file=sys.stderr)
            return 1

        if s_args.json:
            print(_json_dumps(report, indent=2))
        else:
            print(format_suggest_status_report(report))
        return 0

    if subcmd == "clear":
        c_parser = argparse.ArgumentParser(
            prog="monochord suggest clear",
            description="Delete _suggestions/ directory for a project or movement script",
        )
        c_parser.add_argument(
            "target",
            nargs="?",
            default=".",
            help="project/movement directory or .py script (default: .)",
        )
        c_parser.add_argument(
            "--json",
            action="store_true",
            help="machine-readable JSON output",
        )
        c_args = c_parser.parse_args(sub_tokens)
        try:
            report = clear_suggestions(target=c_args.target)
        except FileNotFoundError as err:
            if c_args.json:
                print(
                    _json_dumps(
                        {
                            "ok": False,
                            "error": str(err),
                            "errors": [{"id": None, "type": "FileNotFoundError", "message": str(err)}],
                        },
                        indent=2,
                    )
                )
            else:
                print(f"monochord suggest clear: {err}", file=sys.stderr)
            return 2
        except (ValueError, TypeError, RuntimeError, OSError) as err:
            if c_args.json:
                print(
                    _json_dumps(
                        {
                            "ok": False,
                            "error": str(err),
                            "errors": [{"id": None, "type": type(err).__name__, "message": str(err)}],
                        },
                        indent=2,
                    )
                )
            else:
                print(f"monochord suggest clear: {err}", file=sys.stderr)
            return 1

        if c_args.json:
            print(_json_dumps(report, indent=2))
        else:
            print(format_suggest_clear_report(report))
        return 0

    g_parser = argparse.ArgumentParser(
        prog="monochord suggest",
        description=(
            "Open interactive A/B suggestion review player, or manage _suggestions/ via "
            "'monochord suggest render|status|clear'."
        ),
    )
    g_parser.add_argument(
        "target",
        nargs="?",
        default=".",
        help="project/movement folder or .py script (default: .); or subcommand: render | status | clear",
    )
    g_parser.add_argument(
        "--start",
        type=float,
        default=0.0,
        help="initial playback position in seconds (default: 0.0)",
    )
    g_parser.add_argument(
        "-w",
        "--windowed",
        action="store_true",
        help="open in a resizable desktop window instead of full-screen mode (F11 toggles)",
    )
    g_args = g_parser.parse_args(sub_tokens)
    try:
        return run_suggest_app(
            target=g_args.target,
            start_seconds=g_args.start,
            fullscreen=not getattr(g_args, "windowed", False),
        )
    except FileNotFoundError as err:
        print(f"monochord suggest: {err}", file=sys.stderr)
        return 2
    except (ValueError, TypeError, RuntimeError, OSError) as err:
        print(f"monochord suggest: {err}", file=sys.stderr)
        return 1


def main(argv: Optional[List[str]] = None) -> int:
    eff_argv = list(argv) if argv is not None else sys.argv[1:]
    if eff_argv and eff_argv[0] == "suggest":
        return _run_suggest_cli(eff_argv[1:])

    parser = argparse.ArgumentParser(prog="monochord", description="Monochord, an agent-driven Linux DAW")
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=get_version_string(),
        help="show version number and exit",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="run a Python script that uses monochord")
    run_cmd.add_argument("script")
    run_cmd.add_argument("--json", action="store_true", help="machine-readable execution output")
    run_cmd.add_argument("--play", dest="play", action="store_true", default=None, help="force playback even if play_after=False")
    run_cmd.add_argument("--no-play", dest="play", action="store_false", help="force silent render without playback")
    run_cmd.add_argument("--no-backup", action="store_true", help="skip copying the script to _backups/")

    play_cmd = sub.add_parser(
        "play",
        help="open full-screen interactive score, stem scroller, and spectrogram player for rendered audio",
    )
    play_cmd.add_argument(
        "target",
        nargs="?",
        default=".",
        help="project folder, suite folder, script (.py), or rendered WAV/MP3 (default: .)",
    )
    play_cmd.add_argument(
        "--start",
        type=float,
        default=0.0,
        help="initial playback position in seconds (default: 0.0)",
    )
    play_cmd.add_argument(
        "-w",
        "--windowed",
        action="store_true",
        help="open in a resizable desktop window instead of full-screen mode (F11 toggles)",
    )

    sub.add_parser(
        "suggest",
        help="interactive A/B suggestion review player and suggestion workspace CLI (render, status, clear)",
    )

    inspect_cmd = sub.add_parser(
        "inspect", help="inspect project folder assets (audio, MIDI, scripts) or a .json region list"
    )
    inspect_cmd.add_argument(
        "project_dir",
        nargs="?",
        default=".",
        help="project directory or .json region list to inspect (default: .)",
    )
    inspect_cmd.add_argument("--json", action="store_true", help="output structured JSON manifest")
    inspect_cmd.add_argument(
        "--no-audio-analysis", action="store_true", help="skip computing peak and RMS dB for audio"
    )

    init_cmd = sub.add_parser("init", help="initialize one or more project directory structures")
    init_cmd.add_argument(
        "project_dir",
        nargs="*",
        default=["."],
        help="project directory or directories to initialize (default: .)",
    )
    init_cmd.add_argument("--no-template", action="store_true", help="skip generating starter song.py script")
    init_cmd.add_argument(
        "--no-agent-docs", action="store_true", help="skip generating AGENTS.md and CLAUDE.md for AI agents"
    )

    demo_cmd = sub.add_parser(
        "demo", help="render and play the bundled demonstration track"
    )
    demo_cmd.add_argument(
        "-o",
        "--output",
        default=None,
        help="WAV output path (default: demo_track.wav)",
    )
    demo_cmd.add_argument(
        "--play",
        dest="play",
        action="store_true",
        default=None,
        help="play audio after rendering",
    )
    demo_cmd.add_argument(
        "--no-play",
        dest="play",
        action="store_false",
        help="render WAV without triggering audio playback",
    )
    demo_cmd.add_argument(
        "--json",
        action="store_true",
        help="machine-readable JSON output",
    )

    audition_cmd = sub.add_parser(
        "audition",
        help="interactive TUI picker and CLI WAV renderer for synths and sound recipes",
    )
    audition_cmd.add_argument(
        "--list",
        action="store_true",
        help="list all canonical native synths and sound palette recipes",
    )
    audition_cmd.add_argument(
        "--item",
        default=None,
        help="render a specific synth, recipe, or sample instrument folder by ID, name, number, or path",
    )
    audition_cmd.add_argument(
        "-s",
        "--sample-instrument",
        dest="sample_instrument",
        metavar="DIR",
        default=None,
        help="audition a multi-sample instrument folder (e.g. piano/ or samples/piano/)",
    )
    audition_cmd.add_argument(
        "--tui",
        action="store_true",
        help="launch interactive curses TUI even when --item or --sample-instrument is given",
    )
    audition_cmd.add_argument(
        "--note",
        default=None,
        help="override root note (e.g. C2, A4)",
    )
    audition_cmd.add_argument(
        "--octave",
        type=int,
        default=0,
        help="octave transposition offset (e.g. -1, +1)",
    )
    audition_cmd.add_argument(
        "--amp",
        type=float,
        default=None,
        help="override velocity / amplitude (0.0..1.0)",
    )
    audition_cmd.add_argument(
        "--mode",
        choices=["note", "chord", "phrase"],
        default=None,
        help="override audition mode: single note, chord, or short phrase",
    )
    audition_cmd.add_argument(
        "--ref",
        default=None,
        help="reference WAV file for A/B toggle in the interactive TUI",
    )
    audition_cmd.add_argument(
        "--all",
        action="store_true",
        help="render one labelled WAV per item (headless / CI fallback)",
    )
    audition_cmd.add_argument(
        "-o",
        "--output",
        default=None,
        help="output WAV file path (with --item) or directory (with --all)",
    )
    audition_cmd.add_argument(
        "--play",
        dest="play",
        action="store_true",
        default=None,
        help="play audio after rendering in CLI mode",
    )
    audition_cmd.add_argument(
        "--no-play",
        dest="play",
        action="store_false",
        help="render WAV without triggering audio playback",
    )
    audition_cmd.add_argument(
        "--json",
        action="store_true",
        help="machine-readable JSON output",
    )

    check_cmd = sub.add_parser(
        "check", help="dry-run a script: report errors, duration and peak level; writes nothing")
    check_cmd.add_argument("script")
    check_cmd.add_argument("--json", action="store_true", help="machine-readable output")
    check_cmd.add_argument("--timeout", type=float, default=60.0, help="seconds before giving up on script evaluation (default 60)")
    check_cmd.add_argument("--audio-timeout", type=float, default=None, help="seconds before giving up on audio synthesis (default: no timeout)")
    check_cmd.add_argument("--audio", "-a", action="store_true", help="synthesize audio in-memory to verify sound design, levels and clipping")
    check_cmd.add_argument("--no-audio", "-n", dest="no_audio", action="store_true", help="fast dry-run: syntax and note structure only, skip audio rendering (default behavior)")
    check_cmd.add_argument("--from-beat", type=float, default=None, help="analyze audio window starting at this beat (requires --audio)")
    check_cmd.add_argument("--to-beat", type=float, default=None, help="analyze audio window ending at this beat (requires --audio)")
    check_cmd.add_argument("--section", type=str, default=None, help="analyze audio window of the specified section (requires --audio)")
    check_cmd.add_argument("--progress", action="store_true", help="emit line-delimited JSON progress events to stderr")

    render_cmd = sub.add_parser(
        "render", help="deterministic offline render of a script to WAV (never plays audio)")
    render_cmd.add_argument("script")
    render_cmd.add_argument("-o", "--output", help="WAV path (overrides the path in run_track)")
    render_cmd.add_argument("--stems", metavar="DIR", help="also write one WAV per thread / main timeline")
    render_cmd.add_argument("--midi", metavar="DIR", help="also write Type 1 SMF alongside stems (directory or .mid path)")
    render_cmd.add_argument("--no-midi", action="store_true", help="skip MIDI export even when run_track(midi=...) is set")
    render_cmd.add_argument("--no-backup", action="store_true", help="skip copying the script to _backups/")
    render_cmd.add_argument("--mono", action="store_true", help="sum master and stem outputs to 1-channel mono WAV after the limiter")
    render_cmd.add_argument(
        "--format",
        default="pcm16",
        metavar="FMT",
        help="WAV sample encoding: pcm16 (default, TPDF-dithered), pcm24, or float32",
    )
    render_cmd.add_argument("--bus-stems", action="store_true", help="include bus stems (submixes) in addition to thread stems (requires --stems DIR)")
    render_cmd.add_argument("--timeout", type=float, default=60.0, help="seconds before giving up on script execution (default 60)")
    render_cmd.add_argument("--audio-timeout", type=float, default=None, help="seconds before giving up on audio synthesis (default: no timeout)")
    render_cmd.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    render_cmd.add_argument("--no-lufs", action="store_true", help="skip the LUFS measurement (faster)")
    render_cmd.add_argument("--clean", action="store_true", help="purge existing .wav files in stems directory before writing")
    render_cmd.add_argument("--from-beat", type=float, default=None, help="render excerpt starting at this beat")
    render_cmd.add_argument("--to-beat", type=float, default=None, help="render excerpt ending at this beat")
    render_cmd.add_argument("--section", type=str, default=None, help="render excerpt of the specified section")
    render_cmd.add_argument("--progress", action="store_true", help="emit line-delimited JSON progress events to stderr")
    render_cmd.add_argument("--json", action="store_true", help="machine-readable output")

    guide_cmd = sub.add_parser("guide", help="display core agent guide or topic deep-dives")
    guide_cmd.add_argument("topic", nargs="?", default=None, help="topic name (sounds, expressive, groove, theory, sounddesign, midi, suite, suggest)")

    stitch_cmd = sub.add_parser(
        "stitch",
        help="stitch movement WAVs into a suite with attacca tail overlap and LUFS spread report",
    )
    stitch_cmd.add_argument(
        "inputs",
        nargs="+",
        metavar="WAV",
        help="input movement WAV files in playback order",
    )
    stitch_cmd.add_argument(
        "-o",
        "--output",
        default="suite.wav",
        help="output stitched WAV path (default: suite.wav)",
    )
    stitch_cmd.add_argument(
        "--overlap",
        type=str,
        default=None,
        metavar="SPEC",
        help="overlap in seconds, 'auto', or comma-separated per-transition list (e.g. auto,auto,0,auto)",
    )
    stitch_cmd.add_argument(
        "--gap",
        type=str,
        default=None,
        metavar="SPEC",
        help="silence gap in seconds (>= 0.0) or comma-separated per-transition list (e.g. 1.5 or 0,1.5,0)",
    )
    stitch_cmd.add_argument(
        "--json",
        action="store_true",
        help="machine-readable JSON output",
    )

    api_cmd = sub.add_parser("api", help="describe the DSL (functions, synths, fx, samples)")
    api_cmd.add_argument("--json", action="store_true", help="output JSON")
    api_cmd.add_argument("--pretty", action="store_true", help="pretty-printed indented JSON")
    api_cmd.add_argument("--text", action="store_true", help="human-readable text output")
    api_cmd.add_argument("--full", action="store_true", help="output full uncompacted API specification")
    api_cmd.add_argument("--topic", help="filter API spec by topic/category (e.g. groove, expressive, theory)")
    api_cmd.add_argument("--name", action="append", default=None, help="filter API spec by function, synth or fx name (repeatable)")
    api_cmd.add_argument("--synths", nargs="?", const=True, default=False, metavar="NAME", help="list available synths")
    api_cmd.add_argument("--fx", nargs="?", const=True, default=False, metavar="NAME", help="list available audio effects")
    api_cmd.add_argument("--samples", action="store_true", help="list available bundled samples")

    doctor_cmd = sub.add_parser("doctor", help="inspect environment, audio backends, and dependencies")
    doctor_cmd.add_argument("project_dir", nargs="?", default=".", help="project directory to inspect (default: .)")
    doctor_cmd.add_argument("--json", action="store_true", help="machine-readable diagnostic report")

    compare_cmd = sub.add_parser(
        "compare",
        help="compare a reference WAV against a rendered synth or compare two full mixes (--mix)",
    )
    compare_cmd.add_argument(
        "ref_wav",
        nargs="?",
        default=None,
        help="path to reference WAV file (or rendered WAV when --mix is used)",
    )
    compare_cmd.add_argument(
        "--mix",
        action="store_true",
        help="compare two full-track or stem WAVs (rendered.wav vs reference.wav) across LUFS, dynamics, 6-band spectrum, and stereo correlation",
    )
    compare_cmd.add_argument(
        "--synth",
        "-s",
        default=None,
        help="synth name or alias to render and compare (optional when --fit additive|modal is used)",
    )
    compare_cmd.add_argument(
        "--note",
        "-n",
        default=None,
        help="target note name (e.g. C4), MIDI number (60), or Hz (440Hz); auto-detected from ref_wav if omitted",
    )
    compare_cmd.add_argument(
        "--fit",
        choices=["additive", "modal"],
        default=None,
        help="extract additive/modal synthesis parameters (partials, partial_decay, inharmonicity) from ref_wav",
    )
    compare_cmd.add_argument(
        "--param",
        "-p",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="synth parameter override (can be repeated, or passed as positional key=value tokens)",
    )
    compare_cmd.add_argument(
        "--bpm",
        type=float,
        default=None,
        help="tempo in BPM for beat-unit synth parameters (default: 120.0)",
    )
    compare_cmd.add_argument(
        "-o",
        "--output",
        default=None,
        help="optional path to write the rendered comparison synth WAV",
    )
    compare_cmd.add_argument(
        "--json",
        action="store_true",
        help="machine-readable JSON comparison report",
    )
    compare_cmd.add_argument(
        "params",
        nargs="*",
        default=[],
        help="reference WAV path when --mix is used, or optional synth parameters as key=value tokens (e.g. brightness=0.7 partials=1,0.5,0.25)",
    )

    args, extra_tokens = parser.parse_known_args(argv)
    if extra_tokens and args.command != "compare":
        parser.error(f"unrecognized arguments: {' '.join(extra_tokens)}")

    if args.command == "run":
        if not os.path.isfile(args.script):
            if getattr(args, "json", False):
                import json
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": {
                                "type": "FileNotFoundError",
                                "message": f"monochord: no such file: {args.script}",
                                "traceback": "",
                            },
                        },
                        indent=2,
                    ),
                    file=sys.stderr,
                )
            else:
                print(f"monochord: no such file: {args.script}", file=sys.stderr)
            return 2
        from monochord.dsl.api import set_play_override
        from monochord.core.samples import set_active_project_path, get_active_project_path

        script_path = os.path.abspath(args.script)
        script_dir = os.path.dirname(script_path)
        parent_dir = os.path.dirname(script_dir)
        has_parent_palette = bool(
            parent_dir
            and parent_dir != script_dir
            and os.path.isfile(os.path.join(parent_dir, "palette.py"))
        )
        prev_cwd = os.getcwd()
        prev_proj = get_active_project_path()
        prev_play = set_play_override(args.play)
        added_parent_path = False
        if has_parent_palette and parent_dir not in sys.path:
            sys.path.insert(0, parent_dir)
            added_parent_path = True
        added_path = script_dir not in sys.path
        if added_path:
            sys.path.insert(0, script_dir)
        if "palette" in sys.modules:
            pal_file = getattr(sys.modules["palette"], "__file__", None)
            if pal_file:
                pal_dir = os.path.dirname(os.path.abspath(pal_file))
                if pal_dir not in (script_dir, parent_dir):
                    del sys.modules["palette"]

        os.chdir(script_dir)
        set_active_project_path(script_dir)
        from monochord.dsl.threads import _clear_written_wavs, _reset_written_wavs
        from monochord.render import backup_script
        written_wavs = _reset_written_wavs()
        try:
            if getattr(args, "json", False):
                import json
                script_stdout = io.StringIO()
                try:
                    try:
                        with contextlib.redirect_stdout(script_stdout):
                            runpy.run_path(script_path, run_name="__main__")
                    except SystemExit as e:
                        code = e.code if e.code is not None else 0
                        if code != 0:
                            exit_code = code if isinstance(code, int) else 1
                            print(
                                json.dumps(
                                    {
                                        "ok": False,
                                        "error": {
                                            "type": "SystemExit",
                                            "message": str(code),
                                            "code": code,
                                        },
                                        "stdout": script_stdout.getvalue(),
                                    },
                                    indent=2,
                                ),
                                file=sys.stderr,
                            )
                            return exit_code
                    backup_warn = None
                    if not getattr(args, "no_backup", False) and written_wavs and all(os.path.isfile(p) for p in written_wavs):
                        backup_warn = backup_script(script_path)
                    payload = {
                        "ok": True,
                        "script": args.script,
                        "stdout": script_stdout.getvalue(),
                    }
                    if backup_warn:
                        payload["warnings"] = [backup_warn]
                    print(json.dumps(payload, indent=2))
                    return 0
                except Exception as e:
                    tb_lines = traceback.format_exception(*sys.exc_info())
                    print(
                        json.dumps(
                            {
                                "ok": False,
                                "error": {
                                    "type": type(e).__name__,
                                    "message": str(e),
                                    "traceback": "".join(tb_lines),
                                },
                                "stdout": script_stdout.getvalue(),
                            },
                            indent=2,
                        ),
                        file=sys.stderr,
                    )
                    return 1
            else:
                try:
                    runpy.run_path(script_path, run_name="__main__")
                except SystemExit as e:
                    code = e.code if e.code is not None else 0
                    if code == 0 and not getattr(args, "no_backup", False) and written_wavs and all(os.path.isfile(p) for p in written_wavs):
                        backup_warn = backup_script(script_path)
                        if backup_warn:
                            print(f"  warning: {backup_warn}", file=sys.stderr)
                    raise
                else:
                    if not getattr(args, "no_backup", False) and written_wavs and all(os.path.isfile(p) for p in written_wavs):
                        backup_warn = backup_script(script_path)
                        if backup_warn:
                            print(f"  warning: {backup_warn}", file=sys.stderr)
        finally:
            _clear_written_wavs()
            set_play_override(prev_play)
            set_active_project_path(prev_proj)
            os.chdir(prev_cwd)
            if added_path and script_dir in sys.path:
                sys.path.remove(script_dir)
            if added_parent_path and parent_dir in sys.path:
                sys.path.remove(parent_dir)
    elif args.command == "inspect":
        import json
        from monochord.project import Project, format_inspect_markdown, inspect_region_list
        project_dir = args.project_dir
        analyze_audio = not getattr(args, "no_audio_analysis", False)
        if os.path.isfile(project_dir) and project_dir.lower().endswith(".json"):
            try:
                data = inspect_region_list(project_dir, analyze_audio=analyze_audio)
            except (ValueError, FileNotFoundError) as exc:
                if getattr(args, "json", False):
                    print(
                        json.dumps(
                            {
                                "ok": False,
                                "error": {
                                    "type": type(exc).__name__,
                                    "message": str(exc),
                                },
                            },
                            indent=2,
                        ),
                        file=sys.stderr,
                    )
                else:
                    print(f"monochord: {exc}", file=sys.stderr)
                return 2
            if args.json:
                print(_json_dumps(data, indent=2))
            else:
                print(format_inspect_markdown(data))
            return 0
        if not os.path.isdir(project_dir):
            if getattr(args, "json", False):
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": {
                                "type": "NotADirectoryError",
                                "message": f"monochord: not a directory: {project_dir}",
                            },
                        },
                        indent=2,
                    ),
                    file=sys.stderr,
                )
            else:
                print(f"monochord: not a directory: {project_dir}", file=sys.stderr)
            return 2
        proj = Project(project_dir)
        data = proj.inspect(analyze_audio=analyze_audio)
        if args.json:
            print(_json_dumps(data, indent=2))
        else:
            print(proj.to_markdown(data))
        return 0
    elif args.command == "init":
        from monochord.project import Project
        dirs = args.project_dir if isinstance(args.project_dir, list) else [args.project_dir]
        if not dirs:
            dirs = ["."]
        for d in dirs:
            proj = Project.init(
                d, template=not args.no_template, agent_docs=not args.no_agent_docs
            )
            print(f"[monochord] ✨ Initialized Monochord project at: {proj.path}")
            print("  📁 samples/  (one-shots, drum kits)")
            print("  📁 audio/    (recordings, stems, ambience)")
            print("  📁 midi/     (MIDI clips and sequences)")
            print("  📁 stems/    (rendered audio stems)")
            print("  📁 render/   (rendered outputs)")
            if not args.no_template:
                print("  📄 song.py   (starter composition script)")
            if not args.no_agent_docs:
                print("  📄 AGENTS.md (instructions for AI agents; CLAUDE.md points to it)")
        return 0
    elif args.command == "check":
        from monochord.check import check_script, format_report
        analyze_audio = bool(getattr(args, "audio", False) and not getattr(args, "no_audio", False))
        try:
            report = check_script(
                args.script,
                timeout=args.timeout,
                audio_timeout=args.audio_timeout,
                analyze_audio=analyze_audio,
                progress=args.progress,
                from_beat=getattr(args, "from_beat", None),
                to_beat=getattr(args, "to_beat", None),
                section=getattr(args, "section", None),
            )
        except (ValueError, TypeError) as err:
            if getattr(args, "json", False):
                err_report = {
                    "script": os.path.abspath(args.script),
                    "ok": False,
                    "errors": [
                        {
                            "type": type(err).__name__,
                            "message": str(err),
                            "line": None,
                            "where": "cli",
                        }
                    ],
                    "warnings": [],
                    "info": [],
                    "stdout": "",
                    "tracks": [],
                    "estimated_render_seconds": 0.0,
                }
                print(_json_dumps(err_report, indent=2))
            else:
                print(f"monochord check: {err}", file=sys.stderr)
            return 1
        print(_json_dumps(report, indent=2) if args.json else format_report(report))
        return 0 if report["ok"] else 1
    elif args.command == "render":
        from monochord.render import render_script, format_render_report
        stems_dir = args.stems
        bus_stems = getattr(args, "bus_stems", False)
        if stems_dir == "buses":
            stems_dir = "stems"
            bus_stems = True
        try:
            report = render_script(
                args.script,
                output=args.output,
                stems_dir=stems_dir,
                bus_stems=bus_stems,
                seed=args.seed,
                lufs=not args.no_lufs,
                progress=args.progress,
                clean=args.clean,
                from_beat=args.from_beat,
                to_beat=args.to_beat,
                section=args.section,
                timeout=args.timeout,
                audio_timeout=args.audio_timeout,
                midi=getattr(args, "midi", None),
                no_midi=getattr(args, "no_midi", False),
                no_backup=getattr(args, "no_backup", False),
                mono=getattr(args, "mono", False),
                format=getattr(args, "format", "pcm16"),
            )
        except (ValueError, TypeError) as err:
            if getattr(args, "json", False):
                err_report = {
                    "script": os.path.abspath(args.script),
                    "ok": False,
                    "seed": args.seed,
                    "errors": [
                        {
                            "type": type(err).__name__,
                            "message": str(err),
                            "line": None,
                            "where": "cli",
                        }
                    ],
                    "warnings": [],
                    "info": [],
                    "stdout": "",
                    "tracks": [],
                    "estimated_render_seconds": 0.0,
                }
                print(_json_dumps(err_report, indent=2))
            else:
                print(f"monochord render: {err}", file=sys.stderr)
            return 1
        print(_json_dumps(report, indent=2) if args.json else format_render_report(report))
        return 0 if report["ok"] else 1
    elif args.command == "doctor":
        from monochord.doctor import run_doctor, format_doctor
        data = run_doctor(args.project_dir)
        print(_json_dumps(data, indent=2) if args.json else format_doctor(data))
    elif args.command == "guide":
        from monochord.guide import show_guide
        return show_guide(getattr(args, "topic", None))
    elif args.command == "api":
        import json
        from monochord.api_spec import build_api_spec, format_api
        from monochord.backend.native.fx import FX_NAMES, _FX_ALIASES
        from monochord.backend.native.oscillators import SYNTH_ALIASES
        from monochord.core.samples import SAMPLE_ALIASES, _bundled_samples_dirs

        synths_flag = getattr(args, "synths", False)
        fx_flag = getattr(args, "fx", False)
        name = getattr(args, "name", None)
        if isinstance(name, list):
            if len(name) == 0:
                name = None
            elif len(name) == 1:
                name = name[0]
        if isinstance(synths_flag, str) and not name:
            name = synths_flag
            synths_flag = False
        if isinstance(fx_flag, str) and not name:
            name = fx_flag
            fx_flag = False

        if synths_flag and not name:
            canonical = sorted(set(SYNTH_ALIASES.values()))
            if getattr(args, "json", False):
                print(json.dumps({"synths": canonical, "aliases": {a: c for a, c in sorted(SYNTH_ALIASES.items()) if a != c}}, indent=2 if getattr(args, "pretty", False) else None))
            else:
                lines = ["Native synths:"]
                for s in canonical:
                    aliases = [a for a, c in sorted(SYNTH_ALIASES.items()) if c == s and a != s]
                    if aliases:
                        lines.append(f"  {s} (aliases: {', '.join(aliases)})")
                    else:
                        lines.append(f"  {s}")
                print("\n".join(lines))
            return 0

        if fx_flag and not name:
            if getattr(args, "json", False):
                print(json.dumps({"fx": FX_NAMES, "aliases": {a: c for a, c in sorted(_FX_ALIASES.items()) if a != c}}, indent=2 if getattr(args, "pretty", False) else None))
            else:
                lines = ["Effects:"]
                for fx_name in FX_NAMES:
                    aliases = [a for a, c in sorted(_FX_ALIASES.items()) if c == fx_name and a != fx_name]
                    if aliases:
                        lines.append(f"  {fx_name} (aliases: {', '.join(aliases)})")
                    else:
                        lines.append(f"  {fx_name}")
                print("\n".join(lines))
            return 0

        if getattr(args, "samples", False) and not name:
            samples = []
            for d in _bundled_samples_dirs():
                samples.extend(f[:-4] for f in sorted(os.listdir(d)) if f.lower().endswith(".wav"))
            samples = sorted(set(samples))
            sample_aliases = {a: c for a, c in sorted(SAMPLE_ALIASES.items()) if a != c}
            if getattr(args, "json", False):
                print(json.dumps({"bundled": samples, "aliases": sample_aliases}, indent=2 if getattr(args, "pretty", False) else None))
            else:
                lines = ["Bundled samples:"]
                lines.append("  " + ", ".join(samples))
                if sample_aliases:
                    lines.append("\nAliases:")
                    for a, c in sample_aliases.items():
                        lines.append(f"  {a} -> {c}")
                print("\n".join(lines))
            return 0

        topic = getattr(args, "topic", None)
        full = getattr(args, "full", False)
        try:
            spec = build_api_spec(topic=topic, name=name, full=full)
        except ValueError as err:
            if getattr(args, "json", False) or not getattr(args, "text", False):
                print(json.dumps({"ok": False, "error": str(err)}), file=sys.stderr)
            else:
                print(f"Error: {err}", file=sys.stderr)
            return 1
        if getattr(args, "json", False):
            if getattr(args, "pretty", False):
                print(json.dumps(spec, indent=2))
            else:
                print(json.dumps(spec, separators=(",", ":")))
        elif getattr(args, "pretty", False):
            print(json.dumps(spec, indent=2))
        else:
            # Default is compact text (<= 5 KB)
            print(format_api(spec))
        return 0
    elif args.command == "audition":
        import json
        from monochord.audition import main as audition_main
        try:
            audition_main(
                list_items=getattr(args, "list", False),
                item=getattr(args, "item", None),
                sample_instrument_dir=getattr(args, "sample_instrument", None),
                note=getattr(args, "note", None),
                octave=getattr(args, "octave", 0),
                amp=getattr(args, "amp", None),
                mode=getattr(args, "mode", None),
                ref_wav=getattr(args, "ref", None),
                render_all=getattr(args, "all", False),
                output=getattr(args, "output", None),
                play_after=getattr(args, "play", None),
                as_json=getattr(args, "json", False),
                tui=getattr(args, "tui", False),
            )
            return 0
        except (ValueError, TypeError, FileNotFoundError) as err:
            if getattr(args, "json", False):
                print(json.dumps({"ok": False, "error": str(err)}, indent=2), file=sys.stderr)
            else:
                print(f"monochord audition: {err}", file=sys.stderr)
            return 1
    elif args.command == "compare":
        import json
        from monochord.compare import main as compare_main, parse_cli_param_tokens
        try:
            if getattr(args, "mix", False):
                incompatible = []
                if getattr(args, "synth", None) is not None:
                    incompatible.append("--synth")
                if getattr(args, "fit", None) is not None:
                    incompatible.append("--fit")
                if getattr(args, "note", None) is not None:
                    incompatible.append("--note")
                if getattr(args, "param", None):
                    incompatible.append("--param")
                if getattr(args, "bpm", None) is not None:
                    incompatible.append("--bpm")
                if getattr(args, "output", None) is not None:
                    incompatible.append("--output")
                if incompatible:
                    raise ValueError(
                        f"Cannot combine --mix with single-note options ({', '.join(incompatible)}). "
                        "Usage: monochord compare <rendered.wav> <reference.wav> --mix [--json]"
                    )
                pos_tokens = (
                    ([args.ref_wav] if args.ref_wav is not None else [])
                    + list(getattr(args, "params", None) or [])
                    + list(extra_tokens)
                )
                unexpected_flags = [t for t in pos_tokens if t.startswith("-")]
                if unexpected_flags:
                    raise ValueError(
                        f"Unrecognized arguments for --mix: {' '.join(unexpected_flags)}. "
                        "Usage: monochord compare <rendered.wav> <reference.wav> --mix [--json]"
                    )
                if len(pos_tokens) != 2:
                    raise ValueError(
                        "Usage: monochord compare <rendered.wav> <reference.wav> --mix [--json]"
                    )
                compare_main(
                    ref_wav=pos_tokens[0],
                    reference_wav=pos_tokens[1],
                    mix=True,
                    as_json=getattr(args, "json", False),
                )
                return 0

            if not args.ref_wav:
                raise ValueError(
                    "Missing reference WAV path. Usage: monochord compare <ref.wav> --synth <synth> | --fit additive|modal"
                )
            combined_tokens = list(getattr(args, "param", None) or []) + list(getattr(args, "params", None) or []) + list(extra_tokens)
            parsed_params = parse_cli_param_tokens(combined_tokens)
            compare_main(
                ref_wav=args.ref_wav,
                synth=getattr(args, "synth", None),
                note=getattr(args, "note", None),
                params=parsed_params,
                fit=getattr(args, "fit", None),
                bpm=args.bpm if getattr(args, "bpm", None) is not None else 120.0,
                output_file=getattr(args, "output", None),
                as_json=getattr(args, "json", False),
            )
            return 0
        except FileNotFoundError as err:
            if getattr(args, "json", False):
                print(json.dumps({"ok": False, "error": str(err)}, indent=2), file=sys.stderr)
            else:
                print(f"monochord compare: {err}", file=sys.stderr)
            return 2
        except (ValueError, TypeError) as err:
            if getattr(args, "json", False):
                print(json.dumps({"ok": False, "error": str(err)}, indent=2), file=sys.stderr)
            else:
                print(f"monochord compare: {err}", file=sys.stderr)
            return 1
    elif args.command == "stitch":
        import json
        from monochord.stitch import format_stitch_report, stitch_movements
        try:
            report = stitch_movements(
                input_paths=args.inputs,
                output_path=args.output,
                overlap=args.overlap,
                gap=args.gap,
            )
            if getattr(args, "json", False):
                print(_json_dumps(report, indent=2))
            else:
                print(format_stitch_report(report))
            return 0
        except FileNotFoundError as err:
            if getattr(args, "json", False):
                print(json.dumps({"ok": False, "error": str(err)}, indent=2), file=sys.stderr)
            else:
                print(f"monochord stitch: {err}", file=sys.stderr)
            return 2
        except (ValueError, TypeError, OSError) as err:
            if getattr(args, "json", False):
                print(json.dumps({"ok": False, "error": str(err)}, indent=2), file=sys.stderr)
            else:
                print(f"monochord stitch: {err}", file=sys.stderr)
            return 1
    elif args.command == "play":
        from monochord.player_gui import run_player_app
        try:
            return run_player_app(
                target=args.target,
                start_seconds=args.start,
                fullscreen=not getattr(args, "windowed", False),
            )
        except FileNotFoundError as err:
            print(f"monochord play: {err}", file=sys.stderr)
            return 2
        except (ValueError, TypeError, RuntimeError, OSError) as err:
            print(f"monochord play: {err}", file=sys.stderr)
            return 1
    else:
        from monochord.demo import main as demo_main
        demo_main(
            output_file=getattr(args, "output", None),
            play_after=getattr(args, "play", None),
            as_json=getattr(args, "json", False),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
