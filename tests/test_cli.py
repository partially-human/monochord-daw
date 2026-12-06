"""Tests for `monochord audition` (interactive TUI & headless CLI) and `monochord demo`."""

from contextlib import redirect_stderr, redirect_stdout
import curses
import io
import json
import os
import struct
import tempfile
import unittest
import wave

from monochord.audition import (
    RECIPE_ITEMS,
    AuditionState,
    _draw_tui,
    get_audition_items,
    render_audition_item,
)
from monochord.backend.native.oscillators import SYNTH_ALIASES
from monochord.cli import main as cli_main


class _FakeCursesScreen:
    """Minimal mock of a curses window for testing `_draw_tui` without a real TTY."""

    def __init__(self, height: int = 32, width: int = 110) -> None:
        self.height = height
        self.width = width
        self.drawn_strings = []
        self.erased = False
        self.refreshed = False

    def erase(self) -> None:
        self.erased = True
        self.drawn_strings.clear()

    def getmaxyx(self):
        return (self.height, self.width)

    def addnstr(self, y: int, x: int, text: str, n: int, attr: int = 0) -> None:
        self.drawn_strings.append((y, x, text[:n], attr))

    def addch(self, y: int, x: int, ch: str, attr: int = 0) -> None:
        self.drawn_strings.append((y, x, ch, attr))

    def refresh(self) -> None:
        self.refreshed = True

    def full_text(self) -> str:
        return "\n".join(t for _, _, t, _ in self.drawn_strings)


class TestAuditionAndDemoCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def run_cli(self, *args: str):
        buf = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(err):
            try:
                rc = cli_main(list(args))
            except SystemExit as exc:
                rc = int(exc.code) if exc.code is not None else 1
        return rc, buf.getvalue(), err.getvalue()

    def test_audition_list_text_and_json(self):
        rc, out, _ = self.run_cli("audition", "--list")
        self.assertEqual(rc, 0)
        canonical_synths = set(SYNTH_ALIASES.values())
        for synth_name in canonical_synths:
            self.assertIn(synth_name, out, f"Canonical synth {synth_name!r} missing from --list output")
        self.assertEqual(len(RECIPE_ITEMS), 18)
        for item in RECIPE_ITEMS:
            self.assertIn(item.title, out)
            self.assertIn(item.id, out)

        rc_json, out_json, _ = self.run_cli("audition", "--list", "--json")
        self.assertEqual(rc_json, 0)
        data = json.loads(out_json)
        self.assertTrue(data["ok"])
        self.assertEqual(data["mode"], "list")
        self.assertEqual(set(data["synths"]), canonical_synths)
        self.assertEqual(len(data["recipes"]), 18)
        self.assertEqual(len(data["items"]), len(canonical_synths) + 18)

    def test_audition_single_item_note_octave_amp_mode_and_errors(self):
        out_wav = os.path.join(self.tmp.name, "piano_c2.wav")
        rc, out, _ = self.run_cli("audition", "--item", "piano", "--note", "C2", "-o", out_wav)
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.isfile(out_wav))
        self.assertIn("Synth:       piano", out)
        self.assertIn("C2 (65.4 Hz)", out)
        self.assertIn('play("C2", synth="piano"', out)

        with wave.open(out_wav, "rb") as wf:
            self.assertEqual(wf.getnchannels(), 2)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 44100)
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
        samples = struct.unpack(f"<{n_frames * 2}h", raw)
        self.assertGreater(max(abs(s) for s in samples), 1000)

        # Test JSON output + octave, amp, mode overrides + recipe number lookup
        out_rhodes = os.path.join(self.tmp.name, "rhodes_chord.wav")
        rc2, out2, _ = self.run_cli(
            "audition",
            "--item",
            "2",
            "--octave",
            "-1",
            "--amp",
            "0.35",
            "--mode",
            "chord",
            "-o",
            out_rhodes,
            "--json",
        )
        self.assertEqual(rc2, 0)
        rep = json.loads(out2)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["id"], "rhodes")
        self.assertEqual(rep["synth"], "fm")
        self.assertEqual(rep["root_note"], "E3")
        self.assertEqual(rep["octave"], -1)
        self.assertEqual(rep["amp"], 0.35)
        self.assertEqual(rep["audition_mode"], "chord")
        self.assertGreaterEqual(len(rep["notes"]), 3)
        self.assertIn('chord("E3", "minor7")', rep["code"])

        # Unknown item raises loud error listing valid choices
        rc_bad, _, err_bad = self.run_cli("audition", "--item", "nonexistent_synth")
        self.assertNotEqual(rc_bad, 0)
        self.assertIn("Unknown audition item 'nonexistent_synth'", err_bad)

    def test_audition_headless_all_renders_every_synth_and_recipe(self):
        out_dir = os.path.join(self.tmp.name, "all_wavs")
        rc, out, _ = self.run_cli("audition", "--all", "-o", out_dir, "--json")
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertTrue(data["ok"])
        self.assertEqual(data["mode"], "all")

        expected_items = get_audition_items()
        self.assertEqual(data["count"], len(expected_items))
        self.assertEqual(set(data["synths"]), set(SYNTH_ALIASES.values()))
        self.assertEqual(len(data["recipes"]), 18)

        for item_rep in data["items"]:
            wav_path = item_rep["output"]
            self.assertTrue(os.path.isfile(wav_path), f"Missing WAV for {item_rep['id']}")
            self.assertGreater(item_rep["duration_seconds"], 0.2)
            self.assertGreater(
                item_rep["peak"],
                0.01,
                f"Audition item {item_rep['id']!r} rendered silent (peak={item_rep['peak']})",
            )

    def test_audition_item_deterministic(self):
        wav1 = os.path.join(self.tmp.name, "det1.wav")
        wav2 = os.path.join(self.tmp.name, "det2.wav")
        rep1 = render_audition_item("piano", output_file=wav1, note="C4", play_after=False)
        rep2 = render_audition_item("piano", output_file=wav2, note="C4", play_after=False)
        self.assertEqual(rep1["notes"], rep2["notes"])
        self.assertEqual(rep1["peak"], rep2["peak"])
        with open(wav1, "rb") as f1, open(wav2, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

    def test_audition_tui_state_and_drawing(self):
        ref_wav = os.path.join(self.tmp.name, "ref.wav")
        render_audition_item("sine", output_file=ref_wav, note="A4", play_after=False)

        played_files = []

        def fake_play(path: str) -> str:
            played_files.append(path)
            return "mock_player"

        state = AuditionState(initial_item="piano", ref_wav=ref_wav, play_callback=fake_play)
        self.addCleanup(state.cleanup)

        self.assertEqual(state.current_item.id, "piano")
        cue0 = state.current_cue()
        self.assertEqual(cue0["root_note"], "C4")
        self.assertAlmostEqual(cue0["notes"][0]["hz"], 261.6, places=1)

        # Draw TUI onto mock screen and verify left and right panes
        scr = _FakeCursesScreen(height=36, width=120)
        _draw_tui(scr, state)
        self.assertTrue(scr.erased)
        self.assertTrue(scr.refreshed)
        rendered_tui = scr.full_text()
        self.assertIn("Native Synths", rendered_tui)
        self.assertIn("Sound Palette", rendered_tui)
        self.assertIn("Item:         piano", rendered_tui)
        self.assertIn("C4    ( 261.6 Hz, MIDI 60)", rendered_tui)
        self.assertIn('play("C4", synth="piano"', rendered_tui)

        # Test octave shift keys ('-' and '+')
        state.handle_key(ord("-"))
        self.assertEqual(state.octave_shift, -1)
        self.assertEqual(state.current_cue()["root_note"], "C3")
        state.handle_key(ord("+"))
        state.handle_key(ord("]"))
        self.assertEqual(state.octave_shift, 1)
        self.assertEqual(state.current_cue()["root_note"], "C5")

        # Test velocity (amp) adjustment and preset cycling
        state.handle_key(ord("."))
        self.assertAlmostEqual(state.current_cue()["amp"], 0.55, places=2)
        state.handle_key(ord("v"))
        self.assertIn(state.current_cue()["amp"], (0.15, 0.30, 0.50, 0.75, 0.95))

        # Test mode switching (note -> chord -> phrase)
        state.handle_key(ord("c"))
        self.assertEqual(state.current_cue()["mode"], "chord")
        self.assertGreaterEqual(len(state.current_cue()["notes"]), 3)
        state.handle_key(ord("p"))
        self.assertEqual(state.current_cue()["mode"], "phrase")
        self.assertIn("for n in", state.current_cue()["code"])

        # Test Enter (render & play source A)
        state.handle_key(10)
        self.assertEqual(len(played_files), 1)
        self.assertTrue(os.path.isfile(played_files[-1]))
        self.assertIsNotNone(state.last_report)
        self.assertLess(state.last_report["render_ms"], 5000.0)

        # Test A/B toggle to reference WAV ('b') and play
        state.handle_key(ord("b"))
        self.assertEqual(state.ab_source, "b")
        state.handle_key(ord(" "))
        self.assertEqual(played_files[-1], os.path.abspath(ref_wav))

        # Test reset ('r') and navigation ('j' / 'k')
        state.handle_key(ord("r"))
        self.assertEqual(state.octave_shift, 0)
        self.assertEqual(state.ab_source, "a")
        prev_idx = state.index
        state.handle_key(ord("j"))
        self.assertEqual(state.index, prev_idx + 1)
        state.handle_key(curses.KEY_UP)
        self.assertEqual(state.index, prev_idx)

        # Small terminal graceful fallback
        small_scr = _FakeCursesScreen(height=4, width=40)
        _draw_tui(small_scr, state)
        self.assertIn("too small", small_scr.full_text())

        # Quit returns False
        self.assertFalse(state.handle_key(ord("q")))

    def test_audition_sample_instrument_cli_and_tui(self):
        import struct
        import wave
        from monochord.audition import AuditionState, build_sample_instrument_audition_item

        inst_dir = os.path.join(self.tmp.name, "test_piano")
        os.makedirs(inst_dir, exist_ok=True)
        for name, freq in [("C3.wav", 130.81), ("C4_pp.wav", 261.63), ("C4_ff.wav", 261.63), ("G4.wav", 392.0)]:
            p = os.path.join(inst_dir, name)
            n_frames = 44100 // 4
            with wave.open(p, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(44100)
                wf.writeframes(struct.pack(f"<{n_frames}h", *([4000] * n_frames)))

        out_wav = os.path.join(self.tmp.name, "sampler_audition.wav")
        rc, out, err = self.run_cli(
            "audition",
            "--sample-instrument",
            inst_dir,
            "--mode",
            "note",
            "--note",
            "E4",
            "--no-play",
            "-o",
            out_wav,
            "--json",
        )
        self.assertEqual(rc, 0, err)
        self.assertTrue(os.path.isfile(out_wav))
        data = json.loads(out)
        self.assertTrue(data["ok"])
        self.assertEqual(data["id"], "sampler:test_piano")
        self.assertIn("sample_instrument(", data["code"])

        # Also verify TUI state with a sample instrument item
        item = build_sample_instrument_audition_item(inst_dir)
        state = AuditionState(items=[item], mode_override="phrase", play_callback=lambda p: "mock")
        self.addCleanup(state.cleanup)
        state.handle_key(ord(" "))
        self.assertIsNotNone(state.last_report)
        self.assertGreater(state.last_report["peak"], 0.01)

    def test_demo_track_only_and_palette_flag_removed(self):
        # `--palette` was removed in favour of `monochord audition`
        rc_pal, _, err_pal = self.run_cli("demo", "--palette")
        self.assertNotEqual(rc_pal, 0)
        self.assertIn("unrecognized arguments: --palette", err_pal)

        out_wav = os.path.join(self.tmp.name, "track.wav")
        rc, out, _ = self.run_cli("demo", "--no-play", "-o", out_wav, "--json")
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.isfile(out_wav))
        data = json.loads(out)
        self.assertTrue(data["ok"])
        self.assertEqual(data["mode"], "track")
        self.assertGreater(data["duration_seconds"], 10.0)

    def test_compare_cli(self):
        ref_wav = os.path.join(self.tmp.name, "ref_note.wav")
        self.run_cli("audition", "--item", "bell", "--mode", "note", "--note", "C4", "--no-play", "-o", ref_wav)
        self.assertTrue(os.path.isfile(ref_wav))

        # 1. Text report with --synth and extra params
        rc, out, err = self.run_cli(
            "compare",
            ref_wav,
            "--synth",
            "additive",
            "--note",
            "C4",
            "partials=1,0.5,0.25",
            "--partial-decay",
            "2.0",
        )
        self.assertEqual(rc, 0, err)
        self.assertIn("Monochord Reference Comparison", out)
        self.assertIn("Spectral Envelope per Octave Band", out)
        self.assertIn("Harmonic Partials 1–16 Over Time & Decay Rates", out)

        # 2. JSON report with --fit additive
        rc_fit, out_fit, err_fit = self.run_cli("compare", ref_wav, "--fit", "additive", "--json")
        self.assertEqual(rc_fit, 0, err_fit)
        data_fit = json.loads(out_fit)
        self.assertTrue(data_fit["ok"])
        self.assertEqual(data_fit["synth"], "additive")
        self.assertEqual(data_fit["fit_mode"], "additive")
        self.assertIn("partials", data_fit["fit"])
        self.assertIn("partial_decay", data_fit["fit"])
        self.assertIn("inharmonicity", data_fit["fit"])
        self.assertIn('synth="additive"', data_fit["fit"]["code"])

        # 2b. Text and JSON report with --fit modal
        rc_mod, out_mod, err_mod = self.run_cli("compare", ref_wav, "--fit", "modal")
        self.assertEqual(rc_mod, 0, err_mod)
        self.assertIn("Target Synth:   modal", out_mod)
        self.assertIn("Fitted Modal Parameters (`--fit modal`)", out_mod)
        self.assertIn('synth="modal"', out_mod)

        # 3. Missing file returns exit code 2
        rc_miss, _, err_miss = self.run_cli("compare", os.path.join(self.tmp.name, "nope.wav"), "--synth", "sine")
        self.assertEqual(rc_miss, 2)
        self.assertIn("not found", err_miss)

        # 4. Unknown synth returns exit code 1 with valid choices
        rc_syn, _, err_syn = self.run_cli("compare", ref_wav, "--synth", "nonexistent_synth")
        self.assertEqual(rc_syn, 1)
        self.assertIn("Unknown synth", err_syn)

        # 5. Unknown parameter returns exit code 1 with valid parameters
        rc_par, _, err_par = self.run_cli("compare", ref_wav, "--synth", "sine", "bogus_param=1.0")
        self.assertEqual(rc_par, 1)
        self.assertIn("bogus_param", err_par)

    def test_guide_suggest_cli_and_help(self):
        rc_list, out_list, err_list = self.run_cli("guide")
        self.assertEqual(rc_list, 0, err_list)
        self.assertIn("suggest", out_list)

        rc_help, out_help, _ = self.run_cli("guide", "--help")
        self.assertEqual(rc_help, 0)
        self.assertIn(
            "sounds, expressive, groove, theory, sounddesign, midi, suite, suggest",
            " ".join(out_help.split()),
        )

        rc_sug, out_sug, err_sug = self.run_cli("guide", "suggest")
        self.assertEqual(rc_sug, 0, err_sug)
        self.assertIn("_suggestions/<id>/suggestion.json", out_sug)
        self.assertIn("monochord suggest status --json", out_sug)

        rc_bad, _, err_bad = self.run_cli("guide", "nonexistent_topic")
        self.assertEqual(rc_bad, 1)
        self.assertIn("Unknown topic 'nonexistent_topic'", err_bad)
        self.assertIn("suggest", err_bad)


if __name__ == "__main__":
    unittest.main()
