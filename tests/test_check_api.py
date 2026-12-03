"""`monochord check` (dry run) and `monochord api` (DSL description)."""

import io
import json
import os
import tempfile
import threading
import unittest
import wave
from contextlib import redirect_stdout

from monochord.api_spec import build_api_spec, format_api
from monochord.check import check_script, format_report, estimate_render_time
from monochord.cli import main as cli_main
from monochord.dsl import api
from monochord.render import render_script


class CheckTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def script(self, body: str, name: str = "song.py") -> str:
        path = os.path.join(self.tmp.name, name)
        with open(path, "w") as f:
            f.write(body)
        return path


class TestCheck(CheckTestCase):
    def test_valid_track_reports_stats_and_writes_nothing(self):
        out = os.path.join(self.tmp.name, "never.wav")
        path = self.script(
            "from monochord import *\n"
            f"with run_track({out!r}, play_after=False):\n"
            "    use_synth('saw')\n"
            "    with section('intro', bars=1):\n"
            "        with fx('reverb'):\n"
            "            play(['C4', 'E4'], release=0.5)\n"
            "        sleep(4)\n"
            "print('hi')\n"
        )
        report = check_script(path)
        self.assertTrue(report["ok"], report)
        self.assertFalse(os.path.exists(out))
        track = report["tracks"][0]
        self.assertEqual(track["notes"], 2)
        self.assertEqual(track["synths"], ["saw"])
        self.assertEqual(track["fx"], ["reverb"])
        self.assertIsNone(track["peak"])
        for key in (
            "spectrum_db",
            "loudness_range_lu",
            "climax_headroom_db",
            "max_short_term_lufs",
            "stereo_correlation",
            "stereo_correlation_low",
            "stereo_correlation_high",
            "lr_balance_db",
        ):
            self.assertIsNone(track[key])
        self.assertNotIn("dynamic_range_db", track)
        self.assertIn("hi", report["stdout"])
        json.dumps(report)  # serializable

        audio_report = check_script(path, analyze_audio=True)
        at = audio_report["tracks"][0]
        self.assertGreater(at["peak"], 0.0)
        for key in (
            "spectrum_db",
            "loudness_range_lu",
            "climax_headroom_db",
            "stereo_correlation",
            "stereo_correlation_low",
            "stereo_correlation_high",
            "lr_balance_db",
        ):
            self.assertIn(key, at)
            self.assertIsNotNone(at[key])
            self.assertIn(key, at["sections"][0])
            self.assertIsNotNone(at["sections"][0][key])
            self.assertIn(key, at["threads"][0])
            self.assertIsNotNone(at["threads"][0][key])
            self.assertIn(key, at["stems"][0])
            self.assertIsNotNone(at["stems"][0][key])
        self.assertNotIn("dynamic_range_db", at)
        self.assertNotIn("dynamic_range_db", at["sections"][0])
        self.assertNotIn("dynamic_range_db", at["threads"][0])
        self.assertNotIn("dynamic_range_db", at["stems"][0])
        self.assertIn("max_short_term_lufs", at)
        self.assertIn("max_short_term_lufs", at["sections"][0])

    def test_library_helpers_do_not_trigger_fx_loop_warning(self):
        path = self.script(
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    for _ in range(6):\n"
            "        with bus('sweep', fx=fx('lpf', cutoff=800, cutoff_end=4000)):\n"
            "            play('C4', synth='pink_noise', release=2)\n"
            "        sleep(4)\n"
        )
        report = check_script(path)
        self.assertTrue(report["ok"], report)
        self.assertEqual([w for w in report["warnings"] if "per note" in w], [])

    def test_low_pluck_damp_warns(self):
        path = self.script(
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    play(50, synth='karplus', damp=0.2)\n"
            "    play(50, synth='pluck', damp=0.3, sustain=0.2, release=0.1)\n"
            "    play(50, synth='pluck', damp=0.99)\n"
            "    play(50, synth='pluck', damp=0.1, release=0.1)\n"
            "    play(50, synth='pluck', damp=0.1, sustain=0.1, release=0.15)\n"
            "    Voice('click', synth='pluck').play(50, dur=0.1, damp=0.1)\n"
            "    sleep(1)\n"
        )
        report = check_script(path)
        self.assertTrue(report["ok"], report)
        msgs = [w for w in report["warnings"] if "pluck damp" in w]
        self.assertEqual(len(msgs), 1, report["warnings"])
        self.assertIn("damp=0.2 on 2 notes", msgs[0])

        click_only = self.script(
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    use_bpm(60)\n"
            "    play(50, synth='pluck', damp=0.5, release=0.1)\n"
            "    play(50, synth='pluck', damp=0.5, sustain=0.1, release=0.15)\n"
            "    Voice('click', synth='pluck').play(50, dur=0.1, damp=0.5)\n"
            "    sleep(1)\n"
        )
        click_report = check_script(click_only)
        self.assertTrue(click_report["ok"], click_report)
        self.assertEqual([w for w in click_report["warnings"] if "pluck damp" in w], [])

        # pluck_decay is in seconds, so pluck_decay=0.3 (300 ms) must not trigger low-damp warning
        decay_sec_script = self.script(
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    play(60, synth='pluck', pluck_decay=0.3, sustain=0.5, release=0.5)\n"
            "    sleep(1)\n"
        )
        decay_sec_report = check_script(decay_sec_script)
        self.assertTrue(decay_sec_report["ok"], decay_sec_report)
        self.assertEqual([w for w in decay_sec_report["warnings"] if "pluck damp" in w], [])

        # Invalid pluck_decay <= 0 fails in check
        bad_decay_script = self.script(
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    play(60, synth='pluck', pluck_decay=-0.5)\n"
        )
        bad_decay_report = check_script(bad_decay_script)
        self.assertFalse(bad_decay_report["ok"])
        self.assertEqual(bad_decay_report["errors"][0]["type"], "ValueError")

    def test_pluck_glides_vibrato_and_acoustic_params_validation(self):
        # Pluck glides and vibrato are supported and succeed cleanly
        ok_path = self.script(
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    play(60, synth='pluck', slide=2, slide_dur=0.5, vibrato_rate=5.5, vibrato_depth=0.25)\n"
            "    play(60, synth='pluck', target_note='D4', slide_dur=0.5)\n"
            "    Voice('lutist', synth='pluck', vibrato_rate=5.0, vibrato_depth=0.2).play('C4', dur=1.0)\n"
            "    play('A3', synth='formant', vowel='a', target_vowel='i', vowel_dur=0.5)\n"
            "    play('G3', synth='saw', body='violin', noise=0.1, noise_cutoff=2800)\n"
            "    play('C5', synth='additive', partials=(1.0, 0.5, 0.25), ratios=(1.0, 2.76, 5.4), partial_decay=(0.5, 2.0, 5.0))\n"
        )
        ok_report = check_script(ok_path)
        self.assertTrue(ok_report["ok"], ok_report)

        # Invalid acoustic params fail in check with ValueError
        bad_cases = [
            ("bad_target_vowel", "play(60, synth='formant', vowel='a', target_vowel='y')\n"),
            ("bad_vowel_dur", "play(60, synth='formant', vowel='a', target_vowel='i', vowel_dur=0)\n"),
            ("bad_noise", "play(60, synth='saw', noise=1.5)\n"),
            ("bad_body", "play(60, synth='saw', body='kazoo_box')\n"),
            ("bad_ratios_len", "play(60, synth='additive', partials=(1.0, 0.5), ratios=(1.0, 2.0, 3.0))\n"),
        ]
        for name, code in bad_cases:
            with self.subTest(case=name):
                path = self.script(
                    "from monochord import *\n"
                    "with run_track('x.wav', play_after=False):\n"
                    f"    {code}"
                )
                report = check_script(path)
                self.assertFalse(report["ok"], f"Expected check to fail for {name}")
                self.assertEqual(report["errors"][0]["type"], "ValueError")

    def test_error_reports_type_message_and_line(self):
        path = self.script(
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    play(60)\n"
            "    use_synth('kazoo')\n"
        )
        report = check_script(path)
        self.assertFalse(report["ok"])
        err = report["errors"][0]
        self.assertEqual((err["type"], err["line"]), ("ValueError", 4))
        self.assertIn("kazoo", err["message"])
        self.assertIn("Available", err["message"])

    def test_name_error_suggests_submodule_import(self):
        path = self.script(
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    m = read_midi('clip.mid')\n"
        )
        report = check_script(path)
        self.assertFalse(report["ok"])
        err = report["errors"][0]
        self.assertEqual(err["type"], "NameError")
        self.assertEqual(err["line"], 3)
        self.assertIn("import it with 'from monochord.core.midi import read_midi'", err["message"])
        formatted = format_report(report)
        self.assertIn("import it with 'from monochord.core.midi import read_midi'", formatted)

        path2 = self.script(
            "from monochord import *\n"
            "row = ToneRow([0, 1, 2])\n"
        )
        report2 = check_script(path2)
        self.assertFalse(report2["ok"])
        self.assertIn("import it with 'from monochord.theory import ToneRow'", report2["errors"][0]["message"])

        path3 = self.script(
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    use_seed(42)\n"
        )
        report3 = check_script(path3)
        self.assertFalse(report3["ok"])
        self.assertEqual(report3["errors"][0]["type"], "NameError")
        self.assertIn("use 'use_random_seed(seed)'", report3["errors"][0]["message"])

        for retired_call, expected_hint in [
            ("with sidechain(trigger='kick'):\n        play('C4')", 'fx("sidechain"'),
            ("with automate(cutoff=80):\n        play('C4')", "[(beat, value), ...]"),
            ("play('C4', cutoff=sweep(40, 100, beats=4))", "[(beat, value), ...]"),
            ("play('C4', cutoff=lfo(rate_beats=2))", "[(beat, value), ...]"),
            ("riser(4)", "synth='pink_noise'"),
            ("sub_drop(beats=2)", "play_hz([(0, 120), (2, 30)]"),
            ("noise(beats=4)", "synth='pink_noise'"),
            ("breath(beats=0.25)", "synth='noise'"),
            ("Project('.')", "from monochord.project import Project"),
            ("midi('clip.mid')", "play_midi(path)"),
            ("get_current_clock()", "get_clock()"),
            ("load_sample('kick')", "sample_duration(name)"),
            ("set_fx('lpf', cutoff=800)", "with fx(name"),
            ("RAGAS", "scale(root, name)"),
            ("MAQAMAT", "scale(root, name)"),
            ("clear_groove()", "use_groove(None)"),
            ("clear_tempo_map()", "use_tempo_map(None)"),
            ("clear_dynamics()", "use_dynamics(None)"),
        ]:
            rep_ret = check_script(
                self.script(
                    "from monochord import *\n"
                    "with run_track('x.wav', play_after=False):\n"
                    f"    {retired_call}\n"
                )
            )
            self.assertFalse(rep_ret["ok"])
            self.assertEqual(rep_ret["errors"][0]["type"], "NameError")
            self.assertIn(expected_hint, rep_ret["errors"][0]["message"])

        guide_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "monochord", "agent_guide.md")
        with open(guide_path, "r", encoding="utf-8") as gf:
            self.assertIn("use_random_seed(seed)", gf.read())

    def test_clear_helpers_removed_from_exports_and_api(self):
        import monochord

        removed = ("clear_dynamics", "clear_tempo_map", "clear_groove")
        for name in removed:
            self.assertNotIn(name, monochord.__all__)
            self.assertFalse(hasattr(monochord, name), f"monochord still exposes {name}")
            self.assertFalse(hasattr(api, name), f"monochord.dsl.api still exposes {name}")
        self.assertEqual(len(monochord.__all__), 52)

        spec = build_api_spec(compact=False)
        dsl_names = {
            fn["name"]
            for group in spec["functions"].values()
            for fn in group
        }
        for name in removed:
            self.assertNotIn(name, dsl_names)

        rendered = format_api(spec)
        for name in removed:
            self.assertNotIn(f"{name}(", rendered)

    def test_top_level_star_import_exports_pinned(self):
        """Pins the exact `from monochord import *` export list and verifies removed names stay out of `monochord api`."""
        import monochord

        expected_exports = frozenset({
            # Timeline & sections
            "bars",
            "beat",
            "get_clock",
            "section",
            "use_time_signature",
            # Playback & audio
            "play",
            "play_hz",
            "Voice",
            "sleep",
            "use_bpm",
            "with_bpm",
            "use_synth",
            "fx",
            "bus",
            "sample",
            "sample_instrument",
            "sample_duration",
            "use_sample_dir",
            "steps",
            "in_thread",
            "run_track",
            # Rings & chance
            "ring",
            "spread",
            "choose",
            "shuffle",
            "rand",
            "rand_i",
            "rrand",
            "rrand_i",
            "dice",
            "one_in",
            "use_random_seed",
            # Music theory basics
            "chord",
            "scale",
            "transpose",
            "invert",
            "retrograde",
            "note_to_midi",
            "midi_to_hz",
            "note_to_hz",
            "midi_to_note",
            "hz_to_midi",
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
            "crescendo",
            "decrescendo",
            # MIDI
            "play_midi",
        })
        self.assertEqual(len(monochord.__all__), len(set(monochord.__all__)), "Duplicate entries in monochord.__all__")
        self.assertEqual(frozenset(monochord.__all__), expected_exports)
        self.assertEqual(len(expected_exports), 52)

        ns = {}
        exec("from monochord import *", ns)
        imported = {k for k in ns if k != "__builtins__"}
        self.assertEqual(imported, expected_exports)

        spec = build_api_spec(compact=False)
        rendered = format_api(spec)
        jtext = json.dumps(spec)
        for removed_sym in (
            "clear_dynamics",
            "clear_tempo_map",
            "clear_groove",
            "register_groove",
            "tuplet_sleep",
            "CHORD_INTERVALS",
            "SCALE_INTERVALS",
            "Voice.play_tuplet",
            "Voice.set_dynamics",
            "Voice.clear_dynamics",
            "Voice.get_amp_at",
        ):
            self.assertNotIn(removed_sym, rendered)
            self.assertNotIn(removed_sym, jtext)
        self.assertEqual(spec["grooves"]["presets"], ["light_swing", "straight", "swing", "triplet"])
        self.assertEqual(spec["samples"]["aliases"], {"hat": "hat_closed"})

    def test_syntax_error_has_line(self):
        report = check_script(self.script("play(\n"))
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"][0]["type"], "SyntaxError")
        self.assertIsNotNone(report["errors"][0]["line"])

    def test_missing_file(self):
        report = check_script(os.path.join(self.tmp.name, "nope.py"))
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"][0]["type"], "FileNotFoundError")

    def test_non_py_file_rejected(self):
        wav_path = os.path.join(self.tmp.name, "out.wav")
        with open(wav_path, "wb") as f:
            f.write(b"RIFF....WAVEfmt ")
        report = check_script(wav_path)
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"][0]["type"], "ValueError")
        self.assertEqual(report["errors"][0]["message"], "expected a Python script, got 'out.wav'")
        self.assertEqual(report["errors"][0]["where"], "cli")

    def test_undecodable_file_rejected(self):
        corrupt_path = os.path.join(self.tmp.name, "corrupt.py")
        with open(corrupt_path, "wb") as f:
            f.write(b"\x80\x81\xff\xfe")
        report = check_script(corrupt_path)
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"][0]["type"], "ValueError")
        self.assertEqual(report["errors"][0]["message"], "expected a Python script, got 'corrupt.py'")
        self.assertEqual(report["errors"][0]["where"], "cli")

    def test_unknown_sample_and_fx_and_param(self):
        for body, needle in [
            ("sample('no_such_sample')", "no_such_sample"),
            ("fx('nope').__enter__()", "Unknown effect"),
            ("play(60, bogus=1)", "bogus"),
            ("play(60, synth='sine', vowel='a', damp=0.5)", "vowel"),
            ("play(60, synth='formant', vowl='a')", "vowel"),
        ]:
            with self.subTest(body=body):
                report = check_script(self.script("from monochord import *\n" + body + "\n"))
                self.assertFalse(report["ok"])
                self.assertIn(needle, report["errors"][0]["message"])

    def test_empty_and_silent_scripts_warn(self):
        report = check_script(self.script("x = 1\n"))
        self.assertTrue(report["ok"])
        self.assertTrue(any("schedules no notes" in w for w in report["warnings"]))
        report = check_script(self.script("from monochord import *\nplay(60, amp=0)\n"))
        self.assertTrue(any("silence" in w for w in report["warnings"]))

    def test_clipping_warns(self):
        path = self.script(
            "from monochord import *\n"
            "for _ in range(12):\n    play(60, amp=1.0, release=1)\n"
        )
        report = check_script(path, analyze_audio=True)
        self.assertTrue(any("limiter" in w for w in report["warnings"]), report)

    def test_audio_overflow_reports_error_naming_thread_and_synth(self):
        path = self.script(
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    @in_thread(name='lead')\n"
            "    def l():\n"
            "        play(60, synth='pluck', amp=1000)\n"
        )
        report = check_script(path, analyze_audio=True)
        self.assertFalse(report["ok"])
        self.assertTrue(any(e["type"] == "AudioOverflowError" for e in report["errors"]))
        err = next(e for e in report["errors"] if e["type"] == "AudioOverflowError")
        self.assertIn("lead", err["message"])
        self.assertIn("pluck", err["message"])
        self.assertFalse(any("-110" in w or "gain reduction" in w for w in report["warnings"]))

    def test_audio_overflow_nan_inf(self):
        path = self.script(
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    play(60, synth='sine', amp=float('inf'))\n"
        )
        report = check_script(path, analyze_audio=True)
        self.assertFalse(report["ok"])
        err = next(e for e in report["errors"] if e["type"] == "AudioOverflowError")
        self.assertIn("main", err["message"])
        self.assertIn("sine", err["message"])

    def test_infinite_loop_times_out(self):
        report = check_script(self.script("while True:\n    pass\n"), timeout=0.08)
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"][0]["type"], "Timeout")
        self.assertNotIn("could not be stopped", report["errors"][0]["message"])
        # the runaway thread must really be gone, or it would keep burning CPU
        self.assertFalse(any(t.name == "monochord-check" and t.is_alive() for t in threading.enumerate()))

    def test_audio_analysis_times_out(self):
        from unittest.mock import patch
        import time

        def slow_render_pcm(*args, **kwargs):
            for _ in range(50):
                time.sleep(0.01)

        path = self.script("from monochord import *\nwith run_track('x.wav', play_after=False):\n    play(60)\n")
        with patch("monochord.backend.native.engine.NativeSynthBackend.render_pcm", side_effect=slow_render_pcm):
            report = check_script(path, analyze_audio=True, audio_timeout=0.05)
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"][0]["type"], "Timeout")
        self.assertEqual(report["errors"][0]["where"], "audio analysis")
        self.assertIn("audio analysis timed out after", report["errors"][0]["message"])

    def test_sys_exit_zero_is_not_an_error(self):
        report = check_script(self.script("import sys\nsys.exit(0)\n"))
        self.assertTrue(report["ok"])
        report = check_script(self.script("import sys\nsys.exit(3)\n"))
        self.assertFalse(report["ok"])

    def test_global_state_restored(self):
        before_session, before_dry = api.get_session(), api._DRY_RUN
        check_script(self.script("from monochord import *\nuse_bpm(200)\nplay(60)\n"))
        check_script(self.script("raise RuntimeError('x')\n"))
        self.assertIs(api.get_session(), before_session)
        self.assertEqual(api._DRY_RUN, before_dry)
        self.assertEqual(before_session.clock.bpm, 120.0)

    def test_future_annotations_with_dataclass(self):
        import sys

        path = self.script(
            "from __future__ import annotations\n"
            "from dataclasses import dataclass, InitVar\n"
            "from typing import ClassVar\n"
            "from monochord import *\n"
            "@dataclass\n"
            "class Spec:\n"
            "    note: str = 'C4'\n"
            "    default_amp: ClassVar[float] = 0.25\n"
            "    scale: InitVar[float] = 1.0\n"
            "s = Spec()\n"
            "with run_track('x.wav', play_after=False):\n"
            "    play(s.note, amp=Spec.default_amp, release=0.1)\n"
        )
        check_rep = check_script(path)
        self.assertTrue(check_rep["ok"], check_rep)
        self.assertEqual(check_rep["tracks"][0]["notes"], 1)
        self.assertNotIn("__monochord_check__", sys.modules)
        self.assertNotIn("__monochord__", sys.modules)

        out_wav = os.path.join(self.tmp.name, "dc_out.wav")
        render_rep = render_script(path, output=out_wav, lufs=False)
        self.assertTrue(render_rep["ok"], render_rep)
        self.assertEqual(render_rep["tracks"][0]["notes"], 1)
        self.assertNotIn("__monochord_render__", sys.modules)
        self.assertNotIn("__monochord__", sys.modules)

        # Also verify sys.modules cleanup when script raises an exception
        err_path = self.script(
            "from __future__ import annotations\n"
            "from dataclasses import dataclass\n"
            "@dataclass\n"
            "class Bad:\n"
            "    x: int = 1\n"
            "raise RuntimeError('boom')\n",
            name="bad.py",
        )
        err_check = check_script(err_path)
        self.assertFalse(err_check["ok"])
        self.assertEqual(err_check["errors"][0]["type"], "RuntimeError")
        self.assertNotIn("__monochord_check__", sys.modules)

        err_render = render_script(err_path, output=out_wav, lufs=False)
        self.assertFalse(err_render["ok"])
        self.assertEqual(err_render["errors"][0]["type"], "RuntimeError")
        self.assertNotIn("__monochord_render__", sys.modules)

    def test_format_report_mentions_key_facts(self):
        report = check_script(self.script("from monochord import *\nplay(60)\n"))
        text = format_report(report)
        self.assertIn("OK", text)
        self.assertIn("1 notes", text)

    def test_pre_limiter_peak_and_section_telemetry(self):
        path = self.script(
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    with section('intro', bars=1):\n"
            "        for _ in range(12):\n"
            "            play(60, amp=1.0, release=1)\n"
            "        sleep(4)\n"
        )
        report = check_script(path, analyze_audio=True)
        self.assertTrue(report["ok"])
        track = report["tracks"][0]
        self.assertGreater(track["pre_limiter_peak"], 1.0)
        self.assertLess(track["suggested_gain_reduction_db"], 0.0)
        self.assertEqual(len(track["sections"]), 1)
        self.assertEqual(track["sections"][0]["name"], "intro")
        self.assertIn("peak_db", track["sections"][0])
        self.assertIn("rms_db", track["sections"][0])
        self.assertGreater(track["sections"][0]["pre_limiter_peak"], 1.0)
        self.assertLessEqual(track["sections"][0]["peak_db"], 0.0)
        self.assertEqual(track["sections"][0]["peak_db"], track["peak_db"])
        self.assertLessEqual(track["sections"][0]["rms_db"], track["sections"][0]["peak_db"])
        text = format_report(report)
        self.assertIn("pre-limiter", text)
        self.assertIn("gain reduction", text)

        # Saw chord at amp=0.9: section peak_db is post-limiter (0.0 dBFS), pre_limiter_peak > 1.0
        saw_path = self.script(
            "from monochord import *\n"
            "with run_track('saw_chaconne.wav', play_after=False):\n"
            "    use_synth('saw')\n"
            "    with section('chaconne', beats=1):\n"
            "        play(['C3', 'G3', 'Eb4'], amp=0.9, sustain=0.8, release=0.2)\n"
            "        sleep(1)\n",
            name="saw_chaconne.py",
        )
        saw_rep = check_script(saw_path, analyze_audio=True)
        self.assertTrue(saw_rep["ok"])
        saw_track = saw_rep["tracks"][0]
        saw_sec = saw_track["sections"][0]
        self.assertGreater(saw_sec["pre_limiter_peak"], 1.5)
        self.assertEqual(saw_sec["pre_limiter_peak"], saw_track["pre_limiter_peak"])
        self.assertEqual(saw_sec["peak_db"], 0.0)
        self.assertEqual(saw_sec["peak_db"], saw_track["peak_db"])
        self.assertLessEqual(saw_sec["rms_db"], saw_sec["peak_db"])

    def test_section_thread_note_attribution_by_onset_not_tail(self):
        code = (
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    with section('intro', bars=1):\n"
            "        sleep(3.5)\n"
            "        play(60, release=2.0)\n"
            "        sample('kick')\n"
            "        sleep(0.5)\n"
            "    with section('verse', bars=1):\n"
            "        sleep(4)\n"
        )
        path = self.script(code)
        # Dry run without audio analysis
        rep_check = check_script(path, analyze_audio=False)
        self.assertTrue(rep_check["ok"])
        secs_check = rep_check["tracks"][0]["sections"]
        self.assertEqual(len(secs_check), 2)
        self.assertEqual(secs_check[0]["threads"], {"main": 2})
        self.assertEqual(secs_check[1]["threads"], {})

        # Audio analysis (backend section_stats)
        rep_audio = check_script(path, analyze_audio=True)
        self.assertTrue(rep_audio["ok"])
        secs_audio = rep_audio["tracks"][0]["sections"]
        self.assertEqual(len(secs_audio), 2)
        self.assertEqual(secs_audio[0]["threads"], {"main": 2})
        self.assertEqual(secs_audio[1]["threads"], {})
        # Audio levels still capture the ringing tail
        self.assertGreater(secs_audio[1]["peak_db"], -100.0)

    def test_section_density_and_stacking_metrics_check(self):
        code = (
            "from monochord import *\n"
            "from monochord import bus\n"
            "with run_track('x.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    with section('stacked_intro', bars=1):\n"
            "        # 8 simultaneous voices in one 10ms window over a 4-beat section\n"
            "        play([60, 62, 64, 65, 67, 69, 71, 72], release=0.25, amp=0.6)\n"
            "        sleep(4)\n"
            "    with tempo_map([(0, 120), (4, 96)], curve='linear'):\n"
            "        with bus('verb', fx=fx('reverb', room=0.5, mix=0.25)):\n"
            "            with section('humanised_verse', bars=1):\n"
            "                # 8 voices spread by 0.05 beats (>= 25 ms apart) so max_onsets_10ms == 1\n"
            "                for n in [60, 62, 64, 65, 67, 69, 71, 72]:\n"
            "                    play(n, sustain=1.0, release=0.5, amp=0.1)\n"
            "                    sleep(0.05)\n"
            "                sleep(4.0 - 8 * 0.05)\n"
        )
        path = self.script(code)
        rep_dry = check_script(path, analyze_audio=False)
        self.assertTrue(rep_dry["ok"], rep_dry.get("errors"))
        secs_dry = rep_dry["tracks"][0]["sections"]
        self.assertEqual(len(secs_dry), 2)

        # Section 1: 8 simultaneous voices at beat 0, short release -> low mean polyphony, 8 onsets in 10ms
        self.assertEqual(secs_dry[0]["name"], "stacked_intro")
        self.assertEqual(secs_dry[0]["max_polyphony"], 8)
        self.assertEqual(secs_dry[0]["max_onsets_10ms"], 8)
        self.assertAlmostEqual(secs_dry[0]["mean_polyphony"], 8 * 0.25 / 4.0, places=2)

        # Section 2: 8 spread voices inside mid-piece tempo_map and bus(fx=...)
        self.assertEqual(secs_dry[1]["name"], "humanised_verse")
        self.assertEqual(secs_dry[1]["max_polyphony"], 8)
        self.assertEqual(secs_dry[1]["max_onsets_10ms"], 1)
        self.assertGreater(secs_dry[1]["mean_polyphony"], 2.0)

        # Onset stacking info emitted for 'stacked_intro' only, pointing to humanised onsets
        stack_infos = [msg for msg in rep_dry["info"] if "10 ms window" in msg]
        self.assertEqual(len(stack_infos), 1, rep_dry["info"])
        self.assertIn("stacked_intro", stack_infos[0])
        self.assertIn("8 onsets stacked in one 10 ms window", stack_infos[0])
        self.assertIn("after groove(jitter=...)", stack_infos[0])
        self.assertIn("beat: 0.0", stack_infos[0])
        self.assertIn("seconds: 0.0", stack_infos[0])
        self.assertIn("synth: 8, sample: 0", stack_infos[0])
        self.assertIn("threads: {main: 8}", stack_infos[0])
        self.assertIn("monochord guide expressive", stack_infos[0])

        # Multi-thread synth/sample stacking at a mid-piece beat vs jittered chord not reported as stacked
        multi_code = (
            "from monochord import *\n"
            "with run_track('y.wav', play_after=False):\n"
            "    use_random_seed(0)\n"
            "    use_bpm(120)\n"
            "    @in_thread\n"
            "    def s3_beds():\n"
            "        sleep(2)\n"
            "        play([60, 62, 64, 65, 67, 69], release=0.25, amp=0.3)\n"
            "    @in_thread\n"
            "    def s3_sub():\n"
            "        sleep(2)\n"
            "        sample(['kick', 'snare', 'hat_closed'], amp=0.3)\n"
            "    with section('multi_stack', bars=1):\n"
            "        sleep(4)\n"
            "    with groove(jitter=0.04):\n"
            "        with section('jittered_chord', bars=1):\n"
            "            play([60, 62, 64, 65, 67, 69, 71, 72], release=0.25, amp=0.6)\n"
            "            sleep(4)\n"
        )
        multi_rep = check_script(self.script(multi_code, "multi_stack.py"), analyze_audio=False)
        self.assertTrue(multi_rep["ok"], multi_rep.get("errors"))
        m_secs = {s["name"]: s for s in multi_rep["tracks"][0]["sections"]}
        self.assertEqual(m_secs["multi_stack"]["max_onsets_10ms"], 9)
        self.assertEqual(m_secs["multi_stack"]["max_onsets_10ms_beat"], 2.0)
        self.assertEqual(m_secs["multi_stack"]["max_onsets_10ms_seconds"], 1.0)
        self.assertEqual(m_secs["multi_stack"]["max_onsets_10ms_synth"], 6)
        self.assertEqual(m_secs["multi_stack"]["max_onsets_10ms_sample"], 3)
        self.assertEqual(m_secs["multi_stack"]["max_onsets_10ms_threads"], {"s3_beds": 6, "s3_sub": 3})
        self.assertLess(m_secs["jittered_chord"]["max_onsets_10ms"], 6)
        m_infos = [msg for msg in multi_rep["info"] if "10 ms window" in msg]
        self.assertEqual(len(m_infos), 1, multi_rep["info"])
        self.assertIn("multi_stack", m_infos[0])
        self.assertNotIn("jittered_chord", m_infos[0])
        self.assertIn("beat: 2.0, seconds: 1.0, synth: 6, sample: 3, threads: {s3_beds: 6, s3_sub: 3}", m_infos[0])

        # Audio check agrees on polyphony/onsets and adds per-section lufs and pre_limiter_peak
        rep_audio = check_script(path, analyze_audio=True)
        self.assertTrue(rep_audio["ok"], rep_audio.get("errors"))
        secs_audio = rep_audio["tracks"][0]["sections"]
        self.assertEqual(len(secs_audio), 2)
        for sd, sa in zip(secs_dry, secs_audio):
            self.assertEqual(sa["max_polyphony"], sd["max_polyphony"])
            self.assertEqual(sa["mean_polyphony"], sd["mean_polyphony"])
            self.assertEqual(sa["max_onsets_10ms"], sd["max_onsets_10ms"])
            self.assertIn("lufs", sa)
            self.assertIsNotNone(sa["lufs"])
            self.assertLess(sa["lufs"], 0.0)
            self.assertIn("pre_limiter_peak", sa)
            self.assertGreater(sa["pre_limiter_peak"], 0.0)
        self.assertGreater(secs_audio[0]["pre_limiter_peak"], 1.0)

        text = format_report(rep_audio)
        self.assertIn("LUFS", text)
        self.assertIn("polyphony max 8", text)
        self.assertIn("max 10ms onsets 8", text)
        self.assertIn("(pre-limiter", text)

    def test_warn_fx_created_per_note_in_loop(self):
        path = self.script(
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    for n in [60, 62, 64, 65]:\n"
            "        with fx('reverb', room=0.8):\n"
            "            play(n)\n"
            "            sleep(0.5)\n"
        )
        report = check_script(path)
        self.assertTrue(report["ok"])
        warns = [w for w in report["warnings"] if "created per note inside a loop" in w]
        self.assertEqual(len(warns), 1, report["warnings"])
        self.assertIn("line 4", warns[0])
        self.assertIn("reverb", warns[0])
        self.assertIn("estimated render time", warns[0])
        self.assertGreater(report["estimated_render_seconds"], 0.0)
        self.assertGreater(report["tracks"][0]["estimated_render_seconds"], 0.0)

    def test_no_warning_when_fx_wraps_loop(self):
        path = self.script(
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    with fx('reverb', room=0.8):\n"
            "        for n in [60, 62, 64, 65]:\n"
            "            play(n)\n"
            "            sleep(0.5)\n"
        )
        report = check_script(path)
        self.assertTrue(report["ok"])
        warns = [w for w in report["warnings"] if "created per note" in w]
        self.assertEqual(len(warns), 0, report["warnings"])

    def test_bus_with_repeated_fx_type_does_not_warn_per_note_loop(self):
        path = self.script(
            "from monochord import *\n"
            "from monochord import bus\n"
            "with run_track('x.wav', play_after=False):\n"
            "    @in_thread(name='pad')\n"
            "    def _pad():\n"
            "        with bus('ether', fx=[fx('hpf', cutoff='150hz'), fx('hpf', cutoff='200hz'), fx('reverb')], send=0.3):\n"
            "            for n in [60, 62, 64, 65]:\n"
            "                play(n)\n"
            "                sleep(0.5)\n"
        )
        report = check_script(path)
        self.assertTrue(report["ok"], report)
        warns = [w for w in report["warnings"] if "created per note" in w]
        self.assertEqual(len(warns), 0, report["warnings"])

        # Per-note fx('hpf', ...) inside the loop still warns even inside the bus
        path_loop_fx = self.script(
            "from monochord import *\n"
            "from monochord import bus\n"
            "with run_track('y.wav', play_after=False):\n"
            "    with bus('ether', fx=[fx('hpf', cutoff='150hz'), fx('hpf', cutoff='200hz'), fx('reverb')], send=0.3):\n"
            "        for n in [60, 62, 64, 65]:\n"
            "            with fx('hpf', cutoff='300hz'):\n"
            "                play(n)\n"
            "                sleep(0.5)\n"
        )
        rep_loop_fx = check_script(path_loop_fx)
        self.assertTrue(rep_loop_fx["ok"], rep_loop_fx)
        loop_warns = [w for w in rep_loop_fx["warnings"] if "created per note inside a loop" in w]
        self.assertEqual(len(loop_warns), 1, rep_loop_fx["warnings"])
        self.assertIn("line 6", loop_warns[0])
        self.assertIn("4 nodes created", loop_warns[0])

    def test_estimated_render_time_in_report_and_format(self):
        path = self.script(
            "from monochord import *\n"
            "with run_track('test.wav', play_after=False):\n"
            "    play(60, release=2.0)\n"
            "    sleep(2.0)\n"
        )
        report = check_script(path)
        self.assertTrue(report["ok"])
        self.assertIn("estimated_render_seconds", report)
        self.assertGreater(report["estimated_render_seconds"], 0.0)
        self.assertIn("estimated_render_seconds", report["tracks"][0])
        formatted = format_report(report)
        self.assertIn("estimated render:", formatted)

    def test_check_reports_start_bpm_and_bpm_range_with_tempo_map(self):
        path = self.script(
            "from monochord import *\n"
            "with run_track('test.wav', play_after=False):\n"
            "    use_bpm(72)\n"
            "    use_tempo_map([(0, 58), (6, 70), (158, 154), (192, 42)], curve='cosine')\n"
            "    play(60, release=0.5)\n"
            "    sleep(192)\n"
        )
        report = check_script(path)
        self.assertTrue(report["ok"])
        track = report["tracks"][0]
        self.assertEqual(track["bpm"], 58.0)
        self.assertEqual(track["bpm_range"], [42.0, 154.0])
        formatted = format_report(report)
        self.assertIn("at 58 bpm (range 42-154 bpm)", formatted)

    def test_check_reports_start_bpm_and_bpm_range_with_stepwise_use_bpm(self):
        path = self.script(
            "from monochord import *\n"
            "with run_track('test.wav', play_after=False):\n"
            "    use_bpm(72)\n"
            "    play(60, release=0.5)\n"
            "    sleep(4)\n"
            "    use_bpm(96)\n"
            "    sleep(4)\n"
            "    use_bpm(42)\n"
            "    sleep(4)\n"
        )
        report = check_script(path)
        self.assertTrue(report["ok"])
        track = report["tracks"][0]
        self.assertEqual(track["bpm"], 72.0)
        self.assertEqual(track["bpm_range"], [42.0, 96.0])

    def test_note_above_127_raises_with_hz_hint(self):
        cases = [
            ("play_300", "play(300)\n"),
            ("voice_play_220", "Voice('lead').play(220.0)\n"),
            ("play_tuplet_hz", "from monochord.theory import play_tuplet\n    play_tuplet([220.0, 330.0])\n"),
            ("target_note_hz", "play('C4', target_note=440.0, slide_dur=1.0)\n"),
        ]
        for name, code in cases:
            with self.subTest(case=name):
                path = self.script(
                    "from monochord import *\n"
                    "with run_track('x.wav', play_after=False):\n"
                    f"    {code}",
                    name=f"{name}.py",
                )
                report = check_script(path)
                self.assertFalse(report["ok"], f"Expected check to fail for {name}")
                err = report["errors"][0]
                self.assertEqual(err["type"], "ValueError")
                self.assertIn("play_hz", err["message"])
                self.assertIn("hz_to_midi", err["message"])

    def test_computed_cutoff_in_60_to_135_warns(self):
        # fx('lpf'|'hpf'|'bpf', cutoff=...) with any bare number (int or float) in 20..135 warns
        # and names both readings (e.g. "MIDI 120 = 8372 Hz; for 120 Hz pass '120hz'")
        path_fx = self.script(
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    with fx('hpf', cutoff=120):\n"
            "        play('A1', synth='saw')\n"
            "        sleep(0.5)\n"
            "    with fx('lpf', cutoff=110.5):\n"
            "        play('A1', synth='saw')\n"
            "        sleep(0.5)\n"
            "    with fx('bpf', cutoff=25, cutoff_end=80):\n"
            "        play('A1', synth='saw')\n"
            "        sleep(0.5)\n",
            name="cutoff_fx.py",
        )
        rep_fx = check_script(path_fx)
        self.assertTrue(rep_fx["ok"], rep_fx)
        self.assertTrue(
            any("MIDI 120 = 8372 Hz; for 120 Hz pass '120hz'" in w for w in rep_fx["warnings"]),
            rep_fx["warnings"],
        )
        self.assertTrue(
            any("MIDI 110.5 = 4836 Hz; for 110.5 Hz pass '110.5hz'" in w for w in rep_fx["warnings"]),
            rep_fx["warnings"],
        )
        self.assertTrue(
            any("MIDI 25 = 35 Hz; for 25 Hz pass '25hz'" in w for w in rep_fx["warnings"]),
            rep_fx["warnings"],
        )
        self.assertTrue(
            any("MIDI 80 = 831 Hz; for 80 Hz pass '80hz'" in w for w in rep_fx["warnings"]),
            rep_fx["warnings"],
        )

        # play(), play_hz(), sample(), Voice cutoffs (int, float, or callable) and fx('eq', low_freq=80)
        # never emit a MIDI-vs-Hz cutoff warning
        path_no_warn = self.script(
            "from monochord import *\n"
            "def play_reed(note, cutoff=92):\n"
            "    a = 0.08\n"
            "    r = 0.3\n"
            "    s = 0.8\n"
            "    play(note, synth='tri', attack=a, sustain=s, release=r, amp=0.2, cutoff=cutoff)\n"
            "with run_track('x.wav', play_after=False):\n"
            "    play('C4', synth='saw', cutoff=90)\n"
            "    play('C4', synth='saw', cutoff=68.4)\n"
            "    play('C4', synth='saw', cutoff='110hz')\n"
            "    play('A1', synth='saw', cutoff=lambda b: 68.4 + b * 5)\n"
            "    f0 = 55.25\n"
            "    play_hz(f0, synth='saw', cutoff=f0 * 2)\n"
            "    sample('kick', cutoff=75.5)\n"
            "    v = Voice('lead', synth='saw', cutoff=82.3)\n"
            "    v.play('C4', dur=0.25)\n"
            "    play_reed('D4')\n"
            "    with fx('lpf', cutoff='80hz'):\n"
            "        play('C4', synth='saw')\n"
            "    with fx('eq', low_freq=80, mid_freq=100, high_freq=4000, low_shelf=3):\n"
            "        play('C4', synth='saw')\n"
            "    sleep(1)\n",
            name="cutoff_no_warn.py",
        )
        rep_no_warn = check_script(path_no_warn)
        self.assertTrue(rep_no_warn["ok"], rep_no_warn)
        self.assertEqual(
            [w for w in rep_no_warn["warnings"] if "cutoff" in w or "20–135" in w],
            [],
            rep_no_warn["warnings"],
        )

    def test_check_reports_timeline_seconds_next_to_duration_seconds(self):
        path = self.script(
            "from monochord import *\n"
            "from monochord import bus\n"
            "with run_track('x.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    with bus('verb', fx=fx('reverb', room=0.8), send=0.4):\n"
            "        with section('intro', bars=1):\n"
            "            play('C4', release=0.5)\n"
            "            sleep(4)\n"
            "        with section('outro', bars=1):\n"
            "            play('G4', release=0.5)\n"
            "            sleep(4)\n",
            name="timeline_bus.py",
        )
        report = check_script(path)
        self.assertTrue(report["ok"], report)
        track = report["tracks"][0]
        keys = list(track.keys())
        self.assertIn("timeline_seconds", track)
        self.assertEqual(keys.index("timeline_seconds"), keys.index("duration_seconds") + 1)
        self.assertEqual(track["timeline_seconds"], 4.0)
        self.assertGreater(track["duration_seconds"], 7.0)
        self.assertIn("timeline 4.00s", format_report(report))

        # Child thread advancing its own clock without main-thread sleep also sets timeline_seconds
        path_thread = self.script(
            "from monochord import *\n"
            "with run_track('y.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    @in_thread(name='voice')\n"
            "    def _v():\n"
            "        play('C4', sustain=0.5, release=0.0)\n"
            "        sleep(3)\n",
            name="timeline_thread.py",
        )
        rep_thread = check_script(path_thread)
        self.assertTrue(rep_thread["ok"], rep_thread)
        self.assertEqual(rep_thread["tracks"][0]["timeline_seconds"], 1.5)
        self.assertEqual(rep_thread["tracks"][0]["duration_seconds"], 1.6)

    def test_check_audio_and_render_duration_seconds_agree(self):
        from monochord.render import render_script

        path = self.script(
            "from monochord import *\n"
            "with run_track('two_beats.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    play('C4', release=1.2)\n"
            "    sleep(2)\n"
            "    play('G4', release=1.2)\n",
            name="two_beats.py",
        )
        out_wav = os.path.join(self.tmp.name, "two_beats.wav")
        chk_dry = check_script(path, analyze_audio=False)
        self.assertTrue(chk_dry["ok"], chk_dry)
        chk_audio = check_script(path, analyze_audio=True)
        self.assertTrue(chk_audio["ok"], chk_audio)
        ren = render_script(path, output=out_wav)
        self.assertTrue(ren["ok"], ren)

        t_dry = chk_dry["tracks"][0]
        t_chk = chk_audio["tracks"][0]
        t_ren = ren["tracks"][0]
        self.assertEqual(t_dry["timeline_seconds"], 1.0)
        self.assertEqual(t_chk["timeline_seconds"], 1.0)
        self.assertEqual(t_ren["timeline_seconds"], 1.0)
        self.assertEqual(t_ren["duration_seconds"], 1.7)
        self.assertEqual(t_dry["duration_seconds"], t_ren["duration_seconds"])
        self.assertEqual(t_chk["duration_seconds"], t_ren["duration_seconds"])
        for k in (
            "duration_seconds",
            "timeline_seconds",
            "peak",
            "peak_db",
            "rms_db",
            "centroid_hz",
            "crest_db",
            "lufs",
            "spectrum_db",
            "loudness_range_lu",
            "climax_headroom_db",
            "max_short_term_lufs",
            "stereo_correlation",
            "stereo_correlation_low",
            "stereo_correlation_high",
        ):
            self.assertEqual(t_chk[k], t_ren[k], k)

    def test_use_bpm_and_time_signature_before_run_track_warns(self):
        # 1. use_bpm(60) and use_time_signature(3, 4) before run_track() warn
        path_pre = self.script(
            "from monochord import *\n"
            "use_bpm(60)\n"
            "use_time_signature(3, 4)\n"
            "with run_track('x.wav', play_after=False):\n"
            "    play('C4')\n"
            "    sleep(1)\n",
            name="pre_run_track.py",
        )
        rep_pre = check_script(path_pre, analyze_audio=False)
        self.assertTrue(rep_pre["ok"], rep_pre)
        self.assertIn(
            "use_bpm(60) before run_track() is ignored; call it inside the block",
            rep_pre["warnings"],
        )
        self.assertIn(
            "use_time_signature(3, 4) before run_track() is ignored; call it inside the block",
            rep_pre["warnings"],
        )

        # Single-arg use_time_signature(3) also names the call
        path_ts1 = self.script(
            "from monochord import *\n"
            "use_time_signature(3)\n"
            "with run_track('x.wav', play_after=False):\n"
            "    play('C4')\n"
            "    sleep(1)\n",
            name="pre_ts1.py",
        )
        rep_ts1 = check_script(path_ts1, analyze_audio=False)
        self.assertTrue(rep_ts1["ok"], rep_ts1)
        self.assertIn(
            "use_time_signature(3) before run_track() is ignored; call it inside the block",
            rep_ts1["warnings"],
        )

        # 2. Calling inside run_track() does not warn
        path_in = self.script(
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    use_bpm(60)\n"
            "    use_time_signature(3, 4)\n"
            "    play('C4')\n"
            "    sleep(1)\n",
            name="inside_run_track.py",
        )
        rep_in = check_script(path_in, analyze_audio=False)
        self.assertTrue(rep_in["ok"], rep_in)
        self.assertEqual(
            [w for w in rep_in["warnings"] if "before run_track()" in w],
            [],
            rep_in["warnings"],
        )

        # 3. Calling in a top-level script without run_track() does not warn
        path_top = self.script(
            "from monochord import *\n"
            "use_bpm(60)\n"
            "use_time_signature(3, 4)\n"
            "play('C4')\n"
            "sleep(1)\n",
            name="top_level_no_run_track.py",
        )
        rep_top = check_script(path_top, analyze_audio=False)
        self.assertTrue(rep_top["ok"], rep_top)
        self.assertEqual(
            [w for w in rep_top["warnings"] if "before run_track()" in w],
            [],
            rep_top["warnings"],
        )

    def test_res_open_upper_bound_validation_in_check(self):
        for name, expr in [
            ("play_res_1", "play(60, synth='saw', res=1.0)"),
            ("play_hz_res_1", "play_hz(440.0, synth='saw', res=1.0)"),
            ("lpf_res_1", "with fx('lpf', cutoff=1000, res=1.0):\n        play(60)"),
            ("hpf_res_neg", "with fx('hpf', cutoff=1000, res=-0.1):\n        play(60)"),
            ("bpf_res_nan", "with fx('bpf', cutoff=1000, res=float('nan')):\n        play(60)"),
        ]:
            with self.subTest(case=name):
                rep = check_script(
                    self.script(
                        "from monochord import *\n"
                        "with run_track('render/song.wav', play_after=False):\n"
                        f"    {expr}\n",
                        f"{name}.py",
                    )
                )
                self.assertFalse(rep["ok"], rep)
                self.assertEqual(rep["errors"][0]["type"], "ValueError")
                self.assertIn("res must be in [0.0, 1.0)", rep["errors"][0]["message"])

    def test_compressor_limit_with_ratio_warns_in_check(self):
        path_warn = self.script(
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    with fx('compressor', threshold_db=-6.0, limit=True, ratio=4.0):\n"
            "        play('C4', release=0.5)\n"
            "        sleep(0.5)\n",
            name="comp_limit_ratio.py",
        )
        rep_warn = check_script(path_warn, analyze_audio=False)
        self.assertTrue(rep_warn["ok"], rep_warn)
        self.assertTrue(
            any("limit=True" in w and "ignores ratio" in w for w in rep_warn["warnings"]),
            rep_warn["warnings"],
        )

        # limit=True without ratio, or ratio without limit=True, does not warn
        path_clean = self.script(
            "from monochord import *\n"
            "with run_track('y.wav', play_after=False):\n"
            "    with fx('compressor', threshold_db=-6.0, limit=True):\n"
            "        play('C4', release=0.25)\n"
            "        sleep(0.25)\n"
            "    with fx('compressor', threshold_db=-12.0, ratio=4.0):\n"
            "        play('E4', release=0.25)\n"
            "        sleep(0.25)\n",
            name="comp_clean.py",
        )
        rep_clean = check_script(path_clean, analyze_audio=False)
        self.assertTrue(rep_clean["ok"], rep_clean)
        self.assertEqual(
            [w for w in rep_clean["warnings"] if "ignores ratio" in w],
            [],
            rep_clean["warnings"],
        )

    def test_eq_with_zero_gains_warns_in_check(self):
        # 1. Exact Quickfix 11 repro: frequencies + mid_q with default 0 gains
        path_repro = self.script(
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    with fx('eq', low_freq=200, mid_freq=400, mid_q=2.0, high_freq=5000):\n"
            "        play('C4', release=0.5)\n"
            "        sleep(0.5)\n",
            name="eq_noop_repro.py",
        )
        rep_repro = check_script(path_repro, analyze_audio=False)
        self.assertTrue(rep_repro["ok"], rep_repro)
        eq_warns = [w for w in rep_repro["warnings"] if "fx('eq')" in w and "0 dB" in w]
        self.assertEqual(len(eq_warns), 1, rep_repro["warnings"])
        self.assertIn("low_shelf", eq_warns[0])
        self.assertIn("mid_gain", eq_warns[0])
        self.assertIn("high_shelf", eq_warns[0])

        # 2. Explicit zero gains and bus(fx=fx('eq', ...)) with zero gains also warn
        for case_name, line in [
            ("explicit_zeros", "with fx('eq', low_shelf=0.0, mid_gain=0, high_shelf=0.0):"),
            ("bus_eq_noop", "with bus('b', fx=fx('eq', low_freq=200, high_freq=5000)):"),
        ]:
            with self.subTest(case=case_name):
                p = self.script(
                    "from monochord import *\n"
                    "from monochord import bus\n"
                    "with run_track('x.wav', play_after=False):\n"
                    f"    {line}\n"
                    "        play('C4', release=0.25)\n"
                    "        sleep(0.25)\n",
                    name=f"{case_name}.py",
                )
                rep = check_script(p, analyze_audio=False)
                self.assertTrue(rep["ok"], rep)
                self.assertTrue(
                    any("fx('eq')" in w and "low_shelf" in w and "mid_gain" in w and "high_shelf" in w for w in rep["warnings"]),
                    rep["warnings"],
                )

        # 3. Non-zero gain on any band (direct or on bus) does not warn
        path_ok = self.script(
            "from monochord import *\n"
            "from monochord import bus\n"
            "with run_track('y.wav', play_after=False):\n"
            "    with fx('eq', low_freq=200, low_shelf=-3.0):\n"
            "        play('C4', release=0.25)\n"
            "        sleep(0.25)\n"
            "    with fx('eq', mid_freq=400, mid_q=2.0, mid_gain=2.0):\n"
            "        play('E4', release=0.25)\n"
            "        sleep(0.25)\n"
            "    with bus('b', fx=fx('eq', high_freq=5000, high_shelf=1.5)):\n"
            "        play('G4', release=0.25)\n"
            "        sleep(0.25)\n",
            name="eq_ok.py",
        )
        rep_ok = check_script(path_ok, analyze_audio=False)
        self.assertTrue(rep_ok["ok"], rep_ok)
        self.assertEqual(
            [w for w in rep_ok["warnings"] if "fx('eq')" in w and "0 dB" in w],
            [],
            rep_ok["warnings"],
        )


class TestApiSpec(unittest.TestCase):
    def test_spec_is_json_and_matches_code(self):
        spec = build_api_spec(compact=False)
        json.dumps(spec)
        play = next(f for f in spec["functions"]["notes"] if f["name"] == "play")
        names = [p["name"] for p in play["params"]]
        self.assertIn("release", names)
        self.assertIn("slide", names)
        self.assertIn("slide_dur", names)
        self.assertIn("**extra_params", names)
        self.assertEqual(next(p for p in play["params"] if p["name"] == "release")["default"], 1.0)
        self.assertIn("pulse_width", spec["synths"]["native"]["extra_play_params"])
        self.assertIn("saw", spec["synths"]["native"]["canonical"])
        self.assertEqual({f["name"] for f in spec["fx"]},
                         {"echo", "reverb", "convolve", "distortion", "bitcrusher", "flanger", "lpf", "hpf", "bpf",
                          "pan", "level", "slicer", "sidechain", "eq", "vowel", "body", "compressor"})
        reverb = next(f for f in spec["fx"] if f["name"] == "reverb")
        self.assertIn("room", [p["name"] for p in reverb["params"]])
        self.assertIn("kick", spec["samples"]["bundled"])
        self.assertIn("minor_pentatonic", spec["music_theory"]["scales"])
        # Check canonical helpers in groups
        patterns = {f["name"] for f in spec["functions"]["patterns"]}
        self.assertIn("ring", patterns)
        self.assertIn("spread", patterns)
        notes_funcs = {f["name"] for f in spec["functions"]["notes"]}
        self.assertIn("chord", notes_funcs)
        samples_funcs = {f["name"] for f in spec["functions"]["samples"]}
        self.assertIn("sample", samples_funcs)
        self.assertIn("sample_instrument", samples_funcs)

    def test_compact_index_by_default(self):
        import monochord

        spec = build_api_spec()
        all_funcs = [f for group in spec["functions"].values() for f in group]
        self.assertEqual(len(all_funcs), 63)
        all_func_names = {f["name"] for f in all_funcs}
        self.assertFalse(hasattr(monochord, "_DEPRECATED_SYMBOLS"))
        self.assertIn("get_clock", monochord.__all__)
        self.assertIn("get_clock", all_func_names)
        self.assertIn("play_midi", monochord.__all__)
        self.assertIn("play_midi", all_func_names)
        for pruned in ("Project", "set_fx", "load_sample", "get_current_clock", "midi", "tuplet_sleep"):
            self.assertNotIn(pruned, monochord.__all__)
            self.assertNotIn(pruned, monochord.__dict__)
            self.assertNotIn(pruned, all_func_names)
            with self.assertRaises(ValueError):
                build_api_spec(name=pruned)
        for f in all_funcs:
            self.assertIn("name", f)
            self.assertIn("signature", f)
            self.assertIn("module", f)
            self.assertIn("summary", f)
            self.assertNotIn("params", f)
        # synths and fx should also be compact
        for s in spec["synths"]:
            self.assertIn("name", s)
            self.assertNotIn("params", s)
        for fx in spec["fx"]:
            self.assertIn("name", fx)
            self.assertNotIn("params", fx)

    def test_voice_methods_and_class_inspection(self):
        from monochord import Voice

        for method_name, expected_param in [
            ("Voice.play", "legato"),
            ("Voice.play_line", "line"),
            ("Voice.phrase", "arc"),
        ]:
            info = build_api_spec(name=method_name)
            self.assertEqual(info["name"], method_name)
            self.assertEqual(info["kind"], "method")
            self.assertEqual(info["module"], "monochord")
            param_names = [p["name"] for p in info["params"]]
            self.assertIn(expected_param, param_names)
            self.assertNotIn("self", param_names)
            self.assertTrue(info["example"] and not info["example"].endswith("(...)"))

        # Bare method names unique to Voice also resolve
        self.assertEqual(build_api_spec(name="play_line")["name"], "Voice.play_line")
        self.assertEqual(build_api_spec(name="phrase")["name"], "Voice.phrase")

        # Class inspection lists public methods and excludes removed duplicates
        voice_info = build_api_spec(name="Voice")
        self.assertIn("methods", voice_info)
        method_names = {m["name"] for m in voice_info["methods"]}
        self.assertEqual(method_names, {"Voice.play", "Voice.play_line", "Voice.phrase"})
        for removed in ("play_tuplet", "set_dynamics", "clear_dynamics", "get_amp_at"):
            self.assertFalse(hasattr(Voice, removed), f"Voice.{removed} should be removed")
            self.assertNotIn(f"Voice.{removed}", method_names)
            with self.assertRaises(ValueError):
                build_api_spec(name=f"Voice.{removed}")
        for removed_alias in ("set_dynamics", "clear_dynamics", "get_amp_at"):
            with self.assertRaises(ValueError):
                build_api_spec(name=removed_alias)
        voice_text = format_api(voice_info)
        self.assertIn("Methods:", voice_text)
        self.assertIn("Voice.play(", voice_text)
        self.assertIn("Voice.play_line(", voice_text)
        self.assertIn("Voice.phrase(", voice_text)

    def test_json_includes_submodules(self):
        spec = build_api_spec()
        data = json.loads(json.dumps(spec))
        fn_by_name = {f["name"]: f for f in data["functions"]}
        for sym, mod in [
            ("bus", "monochord"),
            ("tuplet", "monochord.theory"),
            ("play_tuplet", "monochord.theory"),
            ("ToneRow", "monochord.theory"),
            ("register_scale", "monochord.theory"),
            ("degree_shift", "monochord.theory"),
            ("scale_degree", "monochord.theory"),
            ("read_midi", "monochord.core.midi"),
            ("write_midi", "monochord.core.midi"),
            ("MidiNote", "monochord.core.midi"),
            ("MidiTrack", "monochord.core.midi"),
            ("MidiFile", "monochord.core.midi"),
        ]:
            self.assertIn(sym, fn_by_name, f"{sym} missing from JSON functions")
            self.assertEqual(fn_by_name[sym]["module"], mod)
        for retired in (
            "sidechain", "automate", "sweep", "lfo", "Sweep", "LFO", "riser", "sub_drop", "breath",
            "tuplet_sleep", "CHORD_INTERVALS", "SCALE_INTERVALS",
        ):
            self.assertNotIn(retired, fn_by_name)
        self.assertIn("submodules", data)
        self.assertNotIn("monochord.production", data["submodules"])
        self.assertNotIn("monochord.sounddesign", data["submodules"])
        self.assertIn("monochord.theory", data["submodules"])
        self.assertIn("monochord.core.midi", data["submodules"])

    def test_hz_to_midi_and_symbol_examples_not_placeholders(self):
        hz_info = build_api_spec(name="hz_to_midi")
        self.assertNotEqual(hz_info["example"], "hz_to_midi(...)")
        self.assertIn("440", hz_info["example"])
        for f in build_api_spec()["functions"]:
            sym_info = build_api_spec(name=f["name"])
            self.assertNotIn(
                sym_info["example"],
                (f"{f['name']}(...)", f"with {f['name']}(...):\n    pass"),
                f"{f['name']} has placeholder example: {sym_info['example']!r}",
            )

    def test_name_query(self):
        # Function
        play_info = build_api_spec(name="play")
        self.assertEqual(play_info["name"], "play")
        self.assertIn("params", play_info)
        self.assertIn("docstring", play_info)
        self.assertIn("example", play_info)
        self.assertEqual(play_info["module"], "monochord")

        # Synth
        saw_info = build_api_spec(name="saw")
        self.assertEqual(saw_info["name"], "saw")
        self.assertEqual(saw_info["kind"], "synth")
        self.assertIn("params", saw_info)
        self.assertIn("example", saw_info)
        saw_params = {p["name"] for p in saw_info["params"]}
        self.assertIn("slide", saw_params)
        self.assertIn("vibrato_rate", saw_params)

        # Pluck synth advertises slide and vibrato_* as well as damp and pluck_decay
        pluck_info = build_api_spec(name="pluck")
        self.assertEqual(pluck_info["name"], "pluck")
        pluck_params = {p["name"] for p in pluck_info["params"]}
        for supported in (
            "damp",
            "pluck_decay",
            "noise",
            "noise_cutoff",
            "body",
            "slide",
            "slide_dur",
            "vibrato_rate",
            "vibrato_depth",
            "vibrato_delay",
            "vibrato_onset",
        ):
            self.assertIn(supported, pluck_params)

        # Formant synth advertises vowel, target_vowel, vowel_dur
        formant_info = build_api_spec(name="formant")
        formant_params = {p["name"] for p in formant_info["params"]}
        self.assertTrue({"vowel", "target_vowel", "vowel_dur"}.issubset(formant_params))

        # Additive synth advertises partials, ratios, inharmonicity, partial_decay
        additive_info = build_api_spec(name="additive")
        additive_params = {p["name"] for p in additive_info["params"]}
        self.assertTrue({"partials", "ratios", "inharmonicity", "partial_decay"}.issubset(additive_params))

        # Body effect
        body_fx_info = build_api_spec(name="body")
        self.assertEqual(body_fx_info["kind"], "effect")
        self.assertIn("profile", {p["name"] for p in body_fx_info["params"]})

        # Effect
        reverb_info = build_api_spec(name="reverb")
        self.assertEqual(reverb_info["name"], "reverb")
        self.assertEqual(reverb_info["kind"], "effect")
        self.assertIn("params", reverb_info)
        self.assertIn("example", reverb_info)

        # Unknown symbol raises ValueError
        with self.assertRaises(ValueError):
            build_api_spec(name="nonexistent_symbol")

    def test_function_param_metadata_overrides(self):
        # degree_shift(steps=) allows negative steps (range is None), while spread(steps=) stays [0, None]
        ds_info = build_api_spec(name="degree_shift")
        ds_params = {p["name"]: p for p in ds_info["params"]}
        self.assertIsNone(ds_params["steps"]["range"])
        self.assertEqual(ds_params["steps"]["unit"], "degrees")
        self.assertNotIn("range: [0, None]", format_api(ds_info))

        spread_info = build_api_spec(name="spread")
        spread_params = {p["name"]: p for p in spread_info["params"]}
        self.assertEqual(spread_params["steps"]["range"], [0, None])

        # convolve effect spec has ir unit='name' and no internal sample_rate leak
        conv_info = build_api_spec(name="convolve")
        self.assertEqual(conv_info["kind"], "effect")
        conv_params = {p["name"]: p for p in conv_info["params"]}
        self.assertIn("ir", conv_params)
        self.assertEqual(conv_params["ir"]["unit"], "name")
        self.assertNotIn("sample_rate", conv_params)
        self.assertIn("example", conv_info)

        # Quickfix 1: sample/sample_duration/sample_instrument rate range includes reverse [-10.0, -0.1] and forward [0.1, 10.0]
        # Quickfix 2: sample/sample_duration/sample_instrument start and finish have unit="fraction" and range=[0.0, 1.0]
        for fn_name in ("sample", "sample_duration", "sample_instrument"):
            fn_info = build_api_spec(name=fn_name)
            fn_params = {p["name"]: p for p in fn_info["params"]}
            self.assertEqual(fn_params["rate"]["unit"], "ratio")
            self.assertEqual(fn_params["rate"]["range"], [[-10.0, -0.1], [0.1, 10.0]])
            self.assertEqual(fn_params["start"]["unit"], "fraction")
            self.assertEqual(fn_params["start"]["range"], [0.0, 1.0])
            self.assertEqual(fn_params["finish"]["unit"], "fraction")
            self.assertEqual(fn_params["finish"]["range"], [0.0, 1.0])
            self.assertIn("fraction of the file", fn_info["docstring"])

        full_units = build_api_spec(compact=False)["units"]
        self.assertIn("start, finish (samples)", full_units)
        self.assertIn("fraction of the file in [0.0, 1.0]", full_units["start, finish (samples)"])

        # Quickfix 10: res (and resonance) range in monochord api is "[0.0, 1.0)" (open upper bound)
        for sym in ("play", "play_hz", "saw", "sine", "lpf", "hpf", "bpf", "noise"):
            sym_info = build_api_spec(name=sym)
            sym_params = {p["name"]: p for p in sym_info["params"]}
            self.assertEqual(sym_params["res"]["range"], "[0.0, 1.0)", f"{sym} res range")
            self.assertIn("range: [0.0, 1.0)", format_api(sym_info).split("  res")[1].splitlines()[0])

        # Quickfix 11: play_tuplet and Voice.play legato range is "(0.0, 1.0]"
        for sym in ("play_tuplet", "Voice.play"):
            sym_info = build_api_spec(name=sym)
            sym_params = {p["name"]: p for p in sym_info["params"]}
            self.assertEqual(sym_params["legato"]["range"], "(0.0, 1.0]", f"{sym} legato range")

        # Quickfix 19: tempo_map, use_tempo_map, TempoMap list all valid curve names (including 'smooth')
        from monochord.core.tempo import TEMPO_CURVES

        for sym in ("tempo_map", "use_tempo_map", "TempoMap", "dynamics", "use_dynamics"):
            sym_info = build_api_spec(name=sym)
            sym_params = {p["name"]: p for p in sym_info["params"]}
            self.assertEqual(sym_params["curve"]["unit"], "name", f"{sym} curve unit")
            self.assertIn("note", sym_params["curve"], f"{sym} curve note missing")
            text = format_api(sym_info)
            for c in TEMPO_CURVES:
                self.assertIn(f"'{c}'", sym_params["curve"]["note"], f"{sym} curve note missing {c!r}")
                self.assertIn(f"'{c}'", text, f"monochord api --name {sym} text missing {c!r}")
        for c in TEMPO_CURVES:
            self.assertIn(c, full_units["tempo curves"])

    def test_every_listed_function_exists_and_has_summary(self):
        for group, funcs in build_api_spec()["functions"].items():
            for f in funcs:
                self.assertTrue(f["summary"], f"{f['name']} has no docstring")

    def test_text_form(self):
        text = format_api(build_api_spec())
        self.assertIn("play(note", text)
        self.assertIn("Native synths:", text)
        self.assertIn("Effects:", text)
        self.assertLessEqual(len(text.encode("utf-8")), 5120)

        # Single symbol text form
        name_text = format_api(build_api_spec(name="play"))
        self.assertIn("play (function)", name_text)
        self.assertIn("Parameters:", name_text)
        self.assertIn("Example:", name_text)

    def test_build_api_spec_no_deprecation_warnings_and_module_field(self):
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            spec = build_api_spec()
            dep_warnings = [item for item in w if issubclass(item.category, DeprecationWarning)]
            self.assertEqual(dep_warnings, [])

        for group, funcs in spec["functions"].items():
            for f in funcs:
                self.assertIn("module", f)
                self.assertTrue(isinstance(f["module"], str) and len(f["module"]) > 0)

        funcs_by_name = {f["name"]: f for group, funcs in spec["functions"].items() for f in funcs}
        self.assertEqual(funcs_by_name["play"]["module"], "monochord")
        # Submodule symbols resolved via --name
        self.assertEqual(build_api_spec(name="ToneRow")["module"], "monochord.theory")
        with self.assertRaises(ValueError):
            build_api_spec(name="sub_drop")
        self.assertEqual(build_api_spec(name="bus")["module"], "monochord")
        self.assertEqual(build_api_spec(name="read_midi")["module"], "monochord.core.midi")

    def test_priority_6_1_api_metadata_units_aliases_and_ring_methods(self):
        # 1. fx("body") profile choices, fx("vowel") vowel choices, and lpf/hpf/bpf slope choices
        body_info = build_api_spec(name="body")
        body_params = {p["name"]: p for p in body_info["params"]}
        expected_profiles = ["cello", "flute", "guitar", "horn", "oud", "viola", "violin", "voice"]
        self.assertEqual(body_params["profile"]["choices"], expected_profiles)
        body_text = format_api(body_info)
        for prof in expected_profiles:
            self.assertIn(prof, body_text)

        vowel_info = build_api_spec(name="vowel")
        vowel_params = {p["name"]: p for p in vowel_info["params"]}
        self.assertEqual(vowel_params["vowel"]["choices"], ["a", "e", "i", "o", "u"])

        slicer_info = build_api_spec(name="slicer")
        slicer_params = {p["name"]: p for p in slicer_info["params"]}
        self.assertEqual(slicer_params["wave"]["choices"], ["square", "sine", "tri", "saw"])
        self.assertEqual(slicer_params["wave"]["unit"], "name")
        self.assertEqual(slicer_params["wave"]["default"], "square")
        slicer_text = format_api(slicer_info)
        for w in ("square", "sine", "tri", "saw"):
            self.assertIn(w, slicer_text)

        for filt in ("lpf", "hpf"):
            f_params = {p["name"]: p for p in build_api_spec(name=filt)["params"]}
            self.assertEqual(f_params["slope"]["choices"], [12, 24])
            self.assertEqual(f_params["cutoff_end"]["unit"], "midi_or_hz")
        bpf_params = {p["name"]: p for p in build_api_spec(name="bpf")["params"]}
        self.assertEqual(bpf_params["slope"]["choices"], [12])
        self.assertEqual(bpf_params["cutoff_end"]["unit"], "midi_or_hz")

        echo_params = {p["name"]: p for p in build_api_spec(name="echo")["params"]}
        self.assertEqual(echo_params["max_phase"]["unit"], "beats")

        # 2. additive / modal partial_decay unit ("1/s") and type ("number | sequence[number]")
        for s_name in ("additive", "modal"):
            s_info = build_api_spec(name=s_name)
            s_params = {p["name"]: p for p in s_info["params"]}
            self.assertEqual(s_params["partial_decay"]["unit"], "1/s")
            self.assertEqual(s_params["partial_decay"]["type"], "number | sequence[number]")
            s_text = format_api(s_info)
            self.assertIn("unit: 1/s", s_text)
            self.assertIn("number | sequence[number]", s_text)

        # 3. FX aliases (chorus -> flanger, etc.) under --name chorus and --fx
        chorus_info = build_api_spec(name="chorus")
        self.assertEqual(chorus_info["name"], "flanger")
        self.assertEqual(chorus_info["kind"], "effect")
        self.assertEqual(chorus_info["alias_of"], "flanger")
        self.assertIn("chorus", chorus_info["aliases"])
        self.assertIn("chorus", chorus_info["example"])

        spec = build_api_spec()
        self.assertEqual(spec["fx"]["aliases"]["chorus"], "flanger")
        self.assertIn("flanger (aliases: chorus, flange)", format_api(build_api_spec(topic="fx")))

        # 4. Ring public methods under --name ring
        ring_info = build_api_spec(name="ring")
        self.assertIn("methods", ring_info)
        ring_method_names = {m["name"].split(".")[-1] for m in ring_info["methods"]}
        expected_ring_methods = {"take", "drop", "reflect", "mirror", "stretch", "rotate", "tick", "look"}
        self.assertTrue(expected_ring_methods.issubset(ring_method_names))
        ring_text = format_api(ring_info)
        self.assertIn("Methods:", ring_text)
        for m_short in expected_ring_methods:
            self.assertIn(f"Ring.{m_short}(", ring_text)
            m_spec = build_api_spec(name=f"Ring.{m_short}")
            self.assertEqual(m_spec["kind"], "method")

    def test_priority_6_2_modal_synth_reporting_in_check_and_render(self):
        with tempfile.TemporaryDirectory() as td:
            def _write_script(body: str, fname: str) -> str:
                p = os.path.join(td, fname)
                with open(p, "w", encoding="utf-8") as f:
                    f.write(body)
                return p

            out_mod = os.path.join(td, "modal_only.wav")
            sp_mod = _write_script(
                "from monochord import *\n"
                "from monochord.core.midi import MidiNote\n"
                f"with run_track({out_mod!r}, play_after=False):\n"
                "    use_synth('modal')\n"
                "    play('C4', ratios=[1.0, 2.756, 5.404], partials=[1.0, 0.5, 0.25], partial_decay=2.0, release=0.2, amp=0.3)\n"
                "    play('E4', synth='modal', ratios=[1.0, 2.756], partials=[1.0, 0.4], release=0.2, amp=0.2)\n"
                "    play_hz(330.0, synth='modal', ratios=[1.0, 2.756], partials=[1.0, 0.4], release=0.2, amp=0.2)\n"
                "    play_midi([MidiNote(67, 0.0, 0.25)], synth='modal', ratios=[1.0, 2.756], partials=[1.0, 0.4], amp=0.2)\n"
                "    v = Voice('bell', synth='modal', amp=0.2)\n"
                "    v.play('G4', dur=0.25, ratios=[1.0, 2.756], partials=[1.0, 0.5])\n",
                "modal_only.py",
            )
            chk_mod = check_script(sp_mod)
            rnd_mod = render_script(sp_mod, output=out_mod, no_backup=True, no_midi=True)
            self.assertTrue(chk_mod["ok"], chk_mod)
            self.assertTrue(rnd_mod["ok"], rnd_mod)
            self.assertEqual(chk_mod["tracks"][0]["synths"], ["modal"])
            self.assertEqual(rnd_mod["tracks"][0]["synths"], ["modal"])
            self.assertIn("synths modal", format_report(chk_mod))

            out_add = os.path.join(td, "add_only.wav")
            sp_add = _write_script(
                "from monochord import *\n"
                "from monochord.core.midi import MidiNote\n"
                f"with run_track({out_add!r}, play_after=False):\n"
                "    use_synth('additive')\n"
                "    play('C4', ratios=[1.0, 2.756, 5.404], partials=[1.0, 0.5, 0.25], partial_decay=2.0, release=0.2, amp=0.3)\n"
                "    play('E4', synth='additive', ratios=[1.0, 2.756], partials=[1.0, 0.4], release=0.2, amp=0.2)\n"
                "    play_hz(330.0, synth='additive', ratios=[1.0, 2.756], partials=[1.0, 0.4], release=0.2, amp=0.2)\n"
                "    play_midi([MidiNote(67, 0.0, 0.25)], synth='additive', ratios=[1.0, 2.756], partials=[1.0, 0.4], amp=0.2)\n"
                "    v = Voice('bell', synth='additive', amp=0.2)\n"
                "    v.play('G4', dur=0.25, ratios=[1.0, 2.756], partials=[1.0, 0.5])\n",
                "add_only.py",
            )
            chk_add = check_script(sp_add)
            rnd_add = render_script(sp_add, output=out_add, no_backup=True, no_midi=True)
            self.assertTrue(chk_add["ok"], chk_add)
            self.assertTrue(rnd_add["ok"], rnd_add)
            self.assertEqual(chk_add["tracks"][0]["synths"], ["additive"])
            self.assertEqual(rnd_add["tracks"][0]["synths"], ["additive"])
            with open(out_mod, "rb") as fm, open(out_add, "rb") as fa:
                self.assertEqual(fm.read(), fa.read())

            out_both = os.path.join(td, "both_synths.wav")
            sp_both = _write_script(
                "from monochord import *\n"
                f"with run_track({out_both!r}, play_after=False):\n"
                "    play('C4', synth='additive', partials=[1.0, 0.5, 0.25], release=0.2, amp=0.25)\n"
                "    play('G4', synth='modal', ratios=[1.0, 2.756], partials=[1.0, 0.5], release=0.2, amp=0.25)\n"
                "    sleep(0.25)\n",
                "both_synths.py",
            )
            chk_both = check_script(sp_both)
            rnd_both = render_script(sp_both, output=out_both, no_backup=True, no_midi=True)
            self.assertTrue(chk_both["ok"], chk_both)
            self.assertTrue(rnd_both["ok"], rnd_both)
            self.assertEqual(chk_both["tracks"][0]["synths"], ["additive", "modal"])
            self.assertEqual(rnd_both["tracks"][0]["synths"], ["additive", "modal"])

    def test_function_aliases_exist_and_no_nonexistent_with_aliases(self):
        import importlib
        import monochord

        # Quickfix 18: monochord api --name fx/groove/tempo_map/dynamics must not advertise nonexistent with_* aliases
        for sym in ("fx", "groove", "tempo_map", "dynamics", "straight", "decrescendo", "sleep", "bus"):
            info = build_api_spec(name=sym)
            self.assertEqual(info.get("aliases", []), [], f"{sym} advertised aliases: {info.get('aliases')}")
            text = format_api(info)
            self.assertNotIn("Aliases:", text, f"monochord api --name {sym} printed Aliases line: {text}")

        for bad_with in ("with_fx", "with_groove", "with_tempo_map", "with_dynamics", "with_swing"):
            self.assertFalse(hasattr(monochord, bad_with))
            with self.assertRaises(ValueError):
                build_api_spec(name=bad_with)
        self.assertTrue(hasattr(monochord, "with_bpm"))

        # Every function alias advertised anywhere in build_api_spec(compact=False) must exist on its module as the same object
        full_spec = build_api_spec(compact=False)
        for fn in full_spec["functions"]:
            mod = importlib.import_module(fn["module"])
            canon_obj = getattr(mod, fn["name"])
            for alias in fn.get("aliases", []):
                self.assertTrue(
                    hasattr(mod, alias),
                    f"Alias {alias!r} advertised for {fn['module']}.{fn['name']} does not exist on {fn['module']}",
                )
                self.assertIs(
                    getattr(mod, alias),
                    canon_obj,
                    f"Alias {alias!r} on {fn['module']} is not the same callable as {fn['name']!r}",
                )

    def test_sample_instrument_api_spec_ranges_match_validation(self):
        import struct
        from monochord import sample_instrument
        from monochord.backend.native.engine import NativeSynthBackend
        from monochord.core.clock import Clock
        from monochord.dsl.threads import Session, get_session, set_session

        info = build_api_spec(name="sample_instrument")
        params = {p["name"]: p for p in info["params"]}

        # release_amp publishes the enforced unbounded range [0.0, None] and documents typical 0.0..0.3
        self.assertEqual(params["release_amp"]["unit"], "linear")
        self.assertEqual(params["release_amp"]["range"], [0.0, None])
        self.assertIn("typical 0.0..0.3", params["release_amp"]["note"])
        self.assertIn(">= 0.0", params["release_amp"]["note"])
        text = format_api(info)
        rel_line = next(line for line in text.splitlines() if line.strip().startswith("release_amp "))
        self.assertIn("range: [0.0, None]", rel_line)
        self.assertIn("typical 0.0..0.3", rel_line)
        # JSON serialization renders [0.0, null]
        json_data = json.loads(json.dumps(info))
        json_rel = next(p for p in json_data["params"] if p["name"] == "release_amp")
        self.assertEqual(json_rel["range"], [0.0, None])

        # pedal is exposed on sample_instrument with beats unit and [(down_beat, up_beat), ...] docs
        self.assertIn("pedal", params)
        self.assertEqual(params["pedal"]["unit"], "beats")
        self.assertIsNone(params["pedal"]["default"])
        self.assertIn("[(down_beat, up_beat), ...]", params["pedal"]["note"])
        pedal_line = next(line for line in text.splitlines() if line.strip().startswith("pedal "))
        self.assertIn("unit: beats", pedal_line)
        self.assertIn("[(down_beat, up_beat), ...]", pedal_line)

        # Build a minimal 0.5-second mono WAV instrument folder and schedule into an isolated Session
        with tempfile.TemporaryDirectory() as td:
            inst_dir = os.path.join(td, "inst")
            os.makedirs(inst_dir)
            sr = 44100
            n_frames = sr // 2
            wav_path = os.path.join(inst_dir, "C4.wav")
            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(struct.pack("<" + "h" * n_frames, *([1000] * n_frames)))

            prev_session = get_session()
            try:
                def _call(note="C4", **kw):
                    set_session(Session(clock=Clock(bpm=120.0), backend=NativeSynthBackend()))
                    sample_instrument(inst_dir, note, **kw)

                # release_amp: enforced range [0.0, None] — 0.0, 0.3, 3.0, callable >= 0, and None pass;
                # negative, non-finite, bool, and non-numeric fail with ValueError
                for ok_val in (None, 0.0, 0.08, 0.3, 2.0, 3.0, 10.0, lambda _b: 3.0):
                    _call(sustain=0.2, release=0.1, release_amp=ok_val)
                for bad_val in (-0.01, -1.0, float("nan"), float("inf"), float("-inf"), True, "0.5"):
                    with self.subTest(param="release_amp", bad=bad_val):
                        with self.assertRaises(ValueError):
                            _call(sustain=0.2, release=0.1, release_amp=bad_val)

                # Verify every validated sample_instrument param matches its published api_spec range:
                # note: [0, 127]
                self.assertEqual(params["note"]["range"], [0, 127])
                for ok_note in (0, 60, 127):
                    _call(note=ok_note, loop=False)
                for bad_note in (-1, 128, float("inf")):
                    with self.subTest(param="note", bad=bad_note):
                        with self.assertRaises(ValueError):
                            _call(note=bad_note, loop=False)

                # rate: [[-10.0, -0.1], [0.1, 10.0]]
                self.assertEqual(params["rate"]["range"], [[-10.0, -0.1], [0.1, 10.0]])
                for ok_rate in (-10.0, -0.1, 0.1, 10.0):
                    _call(rate=ok_rate, loop=False)
                for bad_rate in (-10.1, -0.05, 0.0, 0.05, 10.1, float("nan"), float("inf")):
                    with self.subTest(param="rate", bad=bad_rate):
                        with self.assertRaises(ValueError):
                            _call(rate=bad_rate, loop=False)

                # start / finish: [0.0, 1.0] fractions or 'Ns'/'Nms' unit strings
                for bound_name in ("start", "finish"):
                    self.assertEqual(params[bound_name]["range"], [0.0, 1.0])
                    for ok_b in (0.0, 0.5, 1.0, "0.25s", "250ms"):
                        _call(**{bound_name: ok_b, "loop": False})
                    for bad_b in (-0.01, 1.01, float("nan"), float("inf"), "0.6s", "-0.1s", "0.25", "bad"):
                        with self.subTest(param=bound_name, bad=bad_b):
                            with self.assertRaises(ValueError):
                                _call(**{bound_name: bad_b, "loop": False})

                # loop_start: [0.0, None] (closed lower bound at 0.0, no artificial upper cap beyond sample duration)
                self.assertEqual(params["loop_start"]["range"], [0.0, None])
                _call(loop=True, loop_start=0.0, loop_end=0.4, sustain=0.5)
                for bad_ls in (-0.01, float("nan"), float("inf")):
                    with self.subTest(param="loop_start", bad=bad_ls):
                        with self.assertRaises(ValueError):
                            _call(loop=True, loop_start=bad_ls, loop_end=0.4, sustain=0.5)

                # loop_end: "(0.0, None)" (open lower bound > 0.0)
                self.assertEqual(params["loop_end"]["range"], "(0.0, None)")
                _call(loop=True, loop_start=0.0, loop_end=0.4, sustain=0.5)
                for bad_le in (0.0, -0.1, float("nan"), float("inf")):
                    with self.subTest(param="loop_end", bad=bad_le):
                        with self.assertRaises(ValueError):
                            _call(loop=True, loop_end=bad_le, sustain=0.5)

                # velocity: normalized [0.0, 1.0], MIDI 1..127, or dynamic string ('pp'..'ff')
                self.assertEqual(params["velocity"]["unit"], "linear_or_midi")
                self.assertEqual(params["velocity"]["range"], [0.0, 1.0])
                for ok_vel in (None, 0.0, 0.5, 1.0, 64, 127, "pp", "mf", "ff", lambda _b: 0.7):
                    _call(velocity=ok_vel, loop=False)
                for bad_vel in (-0.01, 127.1, 128, float("nan"), float("inf"), True, "not_a_dynamic"):
                    with self.subTest(param="velocity", bad=bad_vel):
                        with self.assertRaises(ValueError):
                            _call(velocity=bad_vel, loop=False)

                # loop_crossfade: [0.0, None] (>= 0.0 enforced; values > 0.5 pass validation)
                self.assertEqual(params["loop_crossfade"]["range"], [0.0, None])
                for ok_xf in (0.0, 0.065, 0.5, 1.0):
                    _call(loop=True, loop_crossfade=ok_xf, sustain=0.5)
                for bad_xf in (-0.01, float("nan"), float("inf"), True):
                    with self.subTest(param="loop_crossfade", bad=bad_xf):
                        with self.assertRaises(ValueError):
                            _call(loop=True, loop_crossfade=bad_xf, sustain=0.5)
            finally:
                set_session(prev_session)



class TestCli(CheckTestCase):
    def run_cli(self, *argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(list(argv))
        return rc, buf.getvalue()

    def test_check_exit_codes_and_json(self):
        good = self.script("from monochord import *\nplay(60)\n", "good.py")
        bad = self.script("raise ValueError('nope')\n", "bad.py")
        rc, out = self.run_cli("check", good)
        self.assertEqual(rc, 0)
        self.assertIn("OK", out)
        rc, out = self.run_cli("check", bad, "--json")
        self.assertEqual(rc, 1)
        data = json.loads(out)
        self.assertFalse(data["ok"])
        self.assertEqual(data["errors"][0]["line"], 1)

    def test_render_out_wav_cli_error(self):
        wav_path = os.path.join(self.tmp.name, "out.wav")
        with open(wav_path, "wb") as f:
            f.write(b"RIFF....WAVEfmt ")
        rc, out = self.run_cli("render", wav_path)
        self.assertEqual(rc, 1)
        self.assertIn("expected a Python script, got 'out.wav'", out)

    def test_api_json(self):
        rc, out = self.run_cli("api", "--json")
        self.assertEqual(rc, 0)
        self.assertIn("functions", json.loads(out))

    def test_api_synths_fx_samples_flags(self):
        rc, out = self.run_cli("api", "--synths")
        self.assertEqual(rc, 0)
        self.assertIn("Native synths:", out)
        self.assertIn("saw", out)
        self.assertNotIn("[monochord]", out)

        rc, out = self.run_cli("api", "--synths", "--json")
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertIn("synths", data)
        self.assertNotIn("functions", data)

        rc, out = self.run_cli("api", "--fx")
        self.assertEqual(rc, 0)
        self.assertIn("Effects:", out)
        self.assertIn("reverb", out)
        self.assertIn("flanger (aliases: chorus, flange)", out)

        rc, out = self.run_cli("api", "--fx", "--json")
        self.assertEqual(rc, 0)
        fx_data = json.loads(out)
        self.assertIn("fx", fx_data)
        self.assertEqual(fx_data["aliases"]["chorus"], "flanger")

        rc, out = self.run_cli("api", "--name", "chorus")
        self.assertEqual(rc, 0)
        self.assertIn("flanger (effect)", out)
        self.assertIn("Aliases: chorus, flange", out)

        rc, out = self.run_cli("api", "--fx", "chorus")
        self.assertEqual(rc, 0)
        self.assertIn("flanger (effect)", out)

        rc, out = self.run_cli("api", "--name", "ring")
        self.assertEqual(rc, 0)
        self.assertIn("Methods:", out)
        for m_name in ("take", "drop", "reflect", "mirror", "stretch", "rotate", "tick", "look"):
            self.assertIn(f"Ring.{m_name}(", out)

        rc, out = self.run_cli("api", "--samples")
        self.assertEqual(rc, 0)
        self.assertIn("Bundled samples:", out)
        self.assertIn("kick", out)
        self.assertIn("hat -> hat_closed", out)
        self.assertNotIn("bd_808", out)
        self.assertNotIn("bd_haus", out)

        rc, out = self.run_cli("api", "--samples", "--json")
        self.assertEqual(rc, 0)
        samp_data = json.loads(out)
        self.assertEqual(
            samp_data["bundled"],
            [
                "clap",
                "cowbell",
                "cymbal",
                "hat_closed",
                "hat_open",
                "kick",
                "loop_amen",
                "loop_breakbeat",
                "snare",
                "tom",
            ],
        )
        self.assertEqual(samp_data["aliases"], {"hat": "hat_closed"})

        full_spec = build_api_spec()
        self.assertEqual(full_spec["samples"]["bundled"], samp_data["bundled"])
        self.assertEqual(full_spec["samples"]["aliases"], {"hat": "hat_closed"})

    def test_check_progress_events(self):
        from contextlib import redirect_stderr
        good = self.script("from monochord import *\nplay(60, release=0.5)\n", "good_prog.py")
        buf = io.StringIO()
        with redirect_stderr(buf):
            rc, _ = self.run_cli("check", good, "--progress")
        self.assertEqual(rc, 0)
        lines = [line.strip() for line in buf.getvalue().splitlines() if line.strip()]
        self.assertTrue(len(lines) > 0)
        events = [json.loads(line) for line in lines]
        self.assertEqual(events[0]["type"], "progress")
        self.assertEqual(events[-1]["percent"], 100.0)

    def test_version_flag(self):
        for flag in ["-v", "--version"]:
            buf = io.StringIO()
            with redirect_stdout(buf):
                with self.assertRaises(SystemExit) as cm:
                    cli_main([flag])
                self.assertEqual(cm.exception.code, 0)
            self.assertIn("monochord", buf.getvalue())

    def test_check_structural_silence(self):
        silent = self.script("from monochord import *\nplay(60, amp=0)\n", "silent.py")
        report = check_script(silent)
        self.assertTrue(report["ok"])
        self.assertTrue(any("renders as silence" in w for w in report["warnings"]))

    def test_check_cli_audio_flags(self):
        good = self.script("from monochord import *\nplay(60)\n", "good_audio.py")
        for flag in ["-a", "--audio"]:
            rc, out = self.run_cli("check", good, flag, "--json")
            self.assertEqual(rc, 0)
            data = json.loads(out)
            self.assertIsNotNone(data["tracks"][0]["peak"])
            self.assertGreater(data["tracks"][0]["peak"], 0.0)

    def test_estimate_render_time_calibrated(self):
        class DummyEvent:
            def __init__(self, dur, synth=None, **kwargs):
                self.duration = dur
                self.synth = synth
                for k, v in kwargs.items():
                    setattr(self, k, v)

        notes = [DummyEvent(1.0) for _ in range(100)]
        t_np = estimate_render_time(notes, [], [], 10.0)

        # Fallback rate (no synth specified): 0.006s/s voice + 0.00045/note + 0.018s/s master mix
        self.assertAlmostEqual(t_np, 0.02 + 100 * (0.006 + 0.00045) + 10.0 * 0.018, delta=0.05)

        # Synth-specific calibration: sine < additive < piano < morphing formant
        t_sine = estimate_render_time([DummyEvent(100.0, synth="sine")], [], [], 10.0)
        t_pink = estimate_render_time([DummyEvent(100.0, synth="pink_noise")], [], [], 10.0)
        t_add = estimate_render_time([DummyEvent(100.0, synth="additive")], [], [], 10.0)
        t_add_many = estimate_render_time(
            [DummyEvent(100.0, synth="additive", extra_params={"partials": [1.0] * 12, "partial_decay": 1.5})],
            [],
            [],
            10.0,
        )
        t_piano = estimate_render_time([DummyEvent(100.0, synth="piano")], [], [], 10.0)
        t_formant_static = estimate_render_time([DummyEvent(100.0, synth="formant")], [], [], 10.0)
        t_formant = estimate_render_time(
            [DummyEvent(100.0, synth="formant", extra_params={"vowel": "a", "target_vowel": "o", "vowel_dur": 100.0})],
            [],
            [],
            10.0,
        )
        self.assertLess(t_sine, t_add)
        self.assertLess(t_pink, t_add)
        self.assertLess(t_add, t_add_many)
        self.assertLess(t_add, t_piano)
        self.assertLess(t_formant_static, t_piano)
        self.assertLess(t_piano, t_formant)

        # Per-note DSP modifiers (SVF filter, body resonator, excitation noise)
        t_sine_svf = estimate_render_time(
            [DummyEvent(100.0, synth="sine", cutoff_peak=2000.0)], [], [], 10.0
        )
        t_sine_body = estimate_render_time(
            [DummyEvent(100.0, synth="sine", extra_params={"body": "violin"})], [], [], 10.0
        )
        self.assertGreater(t_sine_svf, t_sine)
        self.assertGreater(t_sine_body, t_sine_svf)

        # Sample cutoff modifier increases estimated sample cost
        t_samp = estimate_render_time([], [DummyEvent(100.0)], [], 10.0)
        t_samp_cut = estimate_render_time([], [DummyEvent(100.0, cutoff=2000.0)], [], 10.0)
        self.assertGreater(t_samp_cut, t_samp)

        # Check in script report
        path = self.script("from monochord import *\nplay(60, release=2)\nsleep(2)\n")
        rep = check_script(path)
        self.assertTrue(rep["ok"])
        self.assertIn("estimated_render_seconds", rep["tracks"][0])
        self.assertGreater(rep["tracks"][0]["estimated_render_seconds"], 0.0)

        # Convolve FX increases estimated render time
        from monochord.backend.base import FXNode
        conv_node = FXNode(fx_id="fx_conv", name="convolve", start_time=0.0, params={"ir": "snare"})
        conv_node.end_time = 10.0
        t_np_conv = estimate_render_time(notes, [], [conv_node], 10.0)
        self.assertGreater(t_np_conv, t_np)

        # Event with both insert_bus and send_bus accounts for both active bus stems
        t_one_bus = estimate_render_time(
            [DummyEvent(10.0, synth="sine", insert_bus="bus_a")], [], [], 100.0
        )
        t_two_buses = estimate_render_time(
            [DummyEvent(10.0, synth="sine", insert_bus="bus_a", send_bus="bus_b")], [], [], 100.0
        )
        self.assertGreater(t_two_buses, t_one_bus)

    def test_estimated_render_seconds_within_50_percent(self):
        import time

        tracks = {
            "pink_fm_reverb": (
                (
                    "from monochord import *\n"
                    "from monochord import bus\n"
                    "use_bpm(120)\n"
                    "@in_thread\n"
                    "def hats():\n"
                    "    use_synth('pink_noise')\n"
                    "    with bus('room', fx='reverb'):\n"
                    "        for _ in range(32):\n"
                    "            play(60, attack=0.005, release=0.2, cutoff=4000, amp=0.3)\n"
                    "            sleep(0.5)\n"
                    "@in_thread\n"
                    "def keys():\n"
                    "    use_synth('fm')\n"
                    "    with bus('room'):\n"
                    "        for _ in range(16):\n"
                    "            play([60, 64, 67, 71], release=1.0, cutoff_peak=3500, cutoff=1200, res=0.3, amp=0.4)\n"
                    "            sleep(1.0)\n"
                ),
                1.45,
            ),
            "additive_body_svf": (
                (
                    "from monochord import *\n"
                    "use_bpm(120)\n"
                    "use_synth('additive')\n"
                    "for i in range(16):\n"
                    "    play(60 + (i % 7), partials=[1, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02], "
                    "partial_decay=1.5, body='cello', noise=0.03, cutoff_peak=3000, cutoff=900, release=1.2)\n"
                    "    sleep(0.5)\n"
                ),
                0.39,
            ),
        }

        run_wall_bench = bool(os.environ.get("MONOCHORD_FULL_BENCHMARK"))
        for name, (code, expected_est) in tracks.items():
            path = self.script(code, name=f"est_{name}.py")
            t0 = time.perf_counter()
            rep_dry = check_script(path, analyze_audio=False)
            t_dry = time.perf_counter() - t0
            self.assertTrue(rep_dry["ok"], msg=rep_dry.get("errors"))

            est_dry = rep_dry["tracks"][0]["estimated_render_seconds"]
            self.assertAlmostEqual(est_dry, expected_est, places=2)

            if run_wall_bench or name == "additive_body_svf":
                t1 = time.perf_counter()
                rep_aud = check_script(path, analyze_audio=True)
                t_aud = time.perf_counter() - t1
                self.assertTrue(rep_aud["ok"], msg=rep_aud.get("errors"))
                est_aud = rep_aud["tracks"][0]["estimated_render_seconds"]
                # Must be strictly deterministic (no wall-clock dependence)
                self.assertEqual(est_dry, est_aud)

            if run_wall_bench:
                actual_render = max(0.05, t_aud - t_dry)
                rel_err = abs(est_aud - actual_render) / actual_render
                self.assertLessEqual(
                    rel_err,
                    0.50,
                    msg=f"{name}: estimated_render_seconds={est_aud:.2f}s vs actual={actual_render:.3f}s (error={rel_err:.1%})",
                )

    def test_estimate_render_time_multibus_fx_calibration(self):
        import math
        from monochord.backend.base import FXNode
        from monochord.render import render_script

        class DummyEvent:
            def __init__(self, dur, synth="saw", **kwargs):
                self.duration = dur
                self.synth = synth
                for k, v in kwargs.items():
                    setattr(self, k, v)

        # Empty track -> 0.0
        self.assertEqual(estimate_render_time([], [], [], 0.0), 0.0)

        # Monotonicity with duration
        n_short = [DummyEvent(1.0, source="a")]
        t_dur_10 = estimate_render_time(n_short, [], [], 10.0)
        t_dur_60 = estimate_render_time(n_short, [], [], 60.0)
        self.assertTrue(math.isfinite(t_dur_10) and t_dur_10 > 0.0)
        self.assertGreater(t_dur_60, t_dur_10)

        # Monotonicity with FX weight: dry < static lpf/comp < echo < chorus/flanger < reverb
        def _fx(fid, name, dur=30.0, **params):
            node = FXNode(fx_id=fid, name=name, start_time=0.0, params=params)
            node.end_time = dur
            return node

        ev1 = [DummyEvent(20.0, source="main", fx_id="fx_1")]
        t_dry = estimate_render_time([DummyEvent(20.0, source="main")], [], [], 30.0)
        t_lpf = estimate_render_time(ev1, [], [_fx("fx_1", "lpf", cutoff=1200.0)], 30.0)
        t_comp = estimate_render_time(ev1, [], [_fx("fx_1", "compressor", threshold_db=-12.0)], 30.0)
        t_echo = estimate_render_time(ev1, [], [_fx("fx_1", "echo", phase=0.5)], 30.0)
        t_chorus = estimate_render_time(ev1, [], [_fx("fx_1", "flanger", mix=0.4)], 30.0)
        t_reverb = estimate_render_time(ev1, [], [_fx("fx_1", "reverb", room=0.7)], 30.0)
        self.assertLess(t_dry, t_lpf)
        self.assertLess(t_dry, t_comp)
        self.assertLess(t_lpf, t_echo)
        self.assertLess(t_echo, t_chorus)
        self.assertLess(t_chorus, t_reverb)

        # Breakpoint-automated FX and true_peak compressor cost strictly more than static counterparts
        t_rev_auto = estimate_render_time(
            ev1, [], [_fx("fx_1", "reverb", room=0.7, _param_envs={"damp": [(0.0, 0.2), (30.0, 0.8)]})], 30.0
        )
        t_lpf_auto = estimate_render_time(
            ev1, [], [_fx("fx_1", "lpf", cutoff=400.0, _param_envs={"cutoff": [(0.0, 400.0), (30.0, 4000.0)]})], 30.0
        )
        t_eq_static = estimate_render_time(ev1, [], [_fx("fx_1", "eq", low_shelf=2.0)], 30.0)
        t_eq_auto = estimate_render_time(
            ev1, [], [_fx("fx_1", "eq", low_shelf=0.0, _param_envs={"low_shelf": [(0.0, 0.0), (30.0, 3.0)]})], 30.0
        )
        t_comp_tp = estimate_render_time(
            ev1, [], [_fx("fx_1", "compressor", threshold_db=-6.0, limit=True, true_peak=True)], 30.0
        )
        self.assertGreater(t_rev_auto, t_reverb)
        self.assertGreater(t_lpf_auto, t_lpf)
        self.assertGreater(t_eq_auto, t_eq_static)
        self.assertGreater(t_comp_tp, t_comp)

        # Raw breakpoint list in params (without _param_envs) also triggers automated rate
        t_eq_raw_auto = estimate_render_time(
            ev1, [], [_fx("fx_1", "eq", low_shelf=[(0.0, 0.0), (30.0, 3.0)])], 30.0
        )
        self.assertEqual(t_eq_raw_auto, t_eq_auto)

        # Bus appearing only on FXNode counts as an active bus stem
        t_no_bus_fx = estimate_render_time([DummyEvent(10.0, source="main")], [], [_fx("fx_1", "lpf")], 30.0)
        bus_only_fx = FXNode(fx_id="fx_1", name="lpf", start_time=0.0, params={}, bus="sub")
        bus_only_fx.end_time = 30.0
        t_bus_only_fx = estimate_render_time([DummyEvent(10.0, source="main")], [], [bus_only_fx], 30.0)
        self.assertGreater(t_bus_only_fx, t_no_bus_fx)

        # Nested insert bus (outer bus wrapping sub-buses) costs more than flat single-bus layout
        inner_fx = FXNode(fx_id="fx_in", name="eq", start_time=0.0, params={"low_shelf": 2.0}, bus="inner")
        inner_fx.end_time = 30.0
        outer_fx = FXNode(fx_id="fx_out", name="compressor", start_time=0.0, params={"threshold_db": -12.0}, bus="outer")
        outer_fx.end_time = 30.0
        two_t_flat = [
            DummyEvent(15.0, source="t0", insert_bus="inner"),
            DummyEvent(15.0, source="t1", insert_bus="outer"),
        ]
        t_flat = estimate_render_time(two_t_flat, [], [inner_fx, outer_fx], 30.0)
        two_t_nested = [
            DummyEvent(15.0, source="t0", insert_bus="inner"),
            DummyEvent(15.0, source="t1", insert_bus="inner"),
        ]
        t_nested = estimate_render_time(
            two_t_nested,
            [],
            [inner_fx, outer_fx],
            30.0,
            bus_parent_bus={"inner": "outer", "outer": None},
            bus_parents={"inner": "fx_out", "outer": None},
        )
        self.assertGreater(t_nested, t_flat)

        # Shared insert FX across 4 threads runs twin per-stem FX processors, so it costs
        # substantially more than a shared send bus (which processes wet signal once)
        shared_rev = _fx("fx_rev", "reverb", dur=30.0, room=0.75)
        four_insert = [DummyEvent(15.0, source=f"t{i}", fx_id="fx_rev") for i in range(4)]
        t_shared_insert = estimate_render_time(four_insert, [], [shared_rev], 30.0)

        send_rev = FXNode(fx_id="fx_send", name="reverb", start_time=0.0, params={"room": 0.75}, bus="hall")
        send_rev.end_time = 30.0
        four_send = [DummyEvent(15.0, source=f"t{i}", send_bus="hall", send=0.3) for i in range(4)]
        t_shared_send = estimate_render_time(
            four_send, [], [send_rev], 30.0, bus_send_levels={"hall": 0.3}
        )
        self.assertGreater(t_shared_insert, t_shared_send * 1.4)

        # Section telemetry adds finite positive cost
        t_no_sec = estimate_render_time(ev1, [], [], 30.0)
        t_with_sec = estimate_render_time(
            ev1,
            [],
            [],
            30.0,
            sections=[{"name": "a", "start_seconds": 0.0, "end_seconds": 30.0}],
        )
        self.assertGreater(t_with_sec, t_no_sec)

        # Multi-bus nested FX script: exact parity across check dry-run, check --audio, and render,
        # and strictly larger than a dry single-bus version with the same notes
        dry_script = (
            "from monochord import *\n"
            "with run_track('dry.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    @in_thread(name='bass')\n"
            "    def bass():\n"
            "        use_synth('saw')\n"
            "        for i in range(6):\n"
            "            play(36 + (i % 4), release=0.4, amp=0.2)\n"
            "            sleep(1.0)\n"
            "    @in_thread(name='keys')\n"
            "    def keys():\n"
            "        use_synth('fm')\n"
            "        for i in range(6):\n"
            "            play([60, 64, 67], release=0.5, amp=0.14)\n"
            "            sleep(1.0)\n"
        )
        multibus_script = (
            "from monochord import *\n"
            "with run_track('mb.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    with bus('mix', fx=[fx('eq', low_shelf=1.5), fx('compressor', threshold_db=-12, ratio=3)]):\n"
            "        with bus('hall', fx=fx('reverb', room=0.75, mix=1.0), send=0.3):\n"
            "            @in_thread(name='bass')\n"
            "            def bass():\n"
            "                use_synth('saw')\n"
            "                with bus('low', fx=[fx('lpf', cutoff=800), fx('distortion', distort=0.2, mix=0.3)]):\n"
            "                    for i in range(6):\n"
            "                        play(36 + (i % 4), release=0.4, amp=0.2, send=0.0)\n"
            "                        sleep(1.0)\n"
            "            @in_thread(name='keys')\n"
            "            def keys():\n"
            "                use_synth('fm')\n"
            "                with bus('keys_b', fx=[fx('chorus', mix=0.3), fx('echo', phase=0.5, mix=0.25)]):\n"
            "                    for i in range(6):\n"
            "                        play([60, 64, 67], release=0.5, amp=0.14, send=0.3)\n"
            "                        sleep(1.0)\n"
        )
        p_dry = self.script(dry_script, name="est_dry_cmp.py")
        p_mb = self.script(multibus_script, name="est_multibus_cmp.py")
        rep_dry_only = check_script(p_dry, analyze_audio=False)
        rep_mb_dry = check_script(p_mb, analyze_audio=False)
        rep_mb_aud = check_script(p_mb, analyze_audio=True)
        self.assertTrue(rep_dry_only["ok"], rep_dry_only.get("errors"))
        self.assertTrue(rep_mb_dry["ok"], rep_mb_dry.get("errors"))
        self.assertTrue(rep_mb_aud["ok"], rep_mb_aud.get("errors"))

        est_dry_script = rep_dry_only["tracks"][0]["estimated_render_seconds"]
        est_mb_dry = rep_mb_dry["tracks"][0]["estimated_render_seconds"]
        est_mb_aud = rep_mb_aud["tracks"][0]["estimated_render_seconds"]

        # Exact check dry / check --audio parity
        self.assertEqual(est_mb_dry, est_mb_aud)
        # Multi-bus FX estimate substantially exceeds dry script (> 2.5x) and sits in realistic range
        self.assertGreater(est_mb_dry, est_dry_script * 2.5)
        self.assertGreaterEqual(est_mb_dry, 0.50)
        self.assertLessEqual(est_mb_dry, 2.00)

        # Render parity (within 0.02s for duration rounding)
        out_wav = os.path.join(self.tmp.name, "mb_render", "song.wav")
        os.makedirs(os.path.dirname(out_wav), exist_ok=True)
        rep_mb_ren = render_script(p_mb, output=out_wav, lufs=False, no_backup=True, no_midi=True)
        self.assertTrue(rep_mb_ren["ok"], rep_mb_ren.get("errors"))
        est_mb_ren = rep_mb_ren["tracks"][0]["estimated_render_seconds"]
        self.assertAlmostEqual(est_mb_ren, est_mb_dry, delta=0.02)

    def test_estimated_render_seconds_window_scaling(self):
        """Windowed check --audio / render scales estimated_render_seconds to active window (start, tempo_map, bus)."""
        from monochord.render import render_script

        # 1. Start vs full piece + mid-piece tempo_map (slow 60 BPM section vs fast 120 BPM section)
        script_tmap = (
            "from monochord import *\n"
            "with run_track('win_tmap.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    with section('fast_start', bars=2):\n"
            "        for _ in range(8):\n"
            "            play([60, 64, 67], synth='additive', partials=[1, 0.5, 0.25, 0.1, 0.05, 0.02], sustain=0.8, release=0.2, amp=0.12)\n"
            "            sleep(1.0)\n"
            "    with tempo_map([(0, 120), (8, 60), (24, 120)]):\n"
            "        with section('slow_mid', bars=2):\n"
            "            for _ in range(8):\n"
            "                play([60, 64, 67], synth='additive', partials=[1, 0.5, 0.25, 0.1, 0.05, 0.02], sustain=0.8, release=0.2, amp=0.12)\n"
            "                sleep(1.0)\n"
            "        with section('tail_end', bars=6):\n"
            "            for _ in range(24):\n"
            "                play([60, 64, 67], synth='additive', partials=[1, 0.5, 0.25, 0.1, 0.05, 0.02], sustain=0.8, release=0.2, amp=0.12)\n"
            "                sleep(1.0)\n"
        )
        p_tmap = self.script(script_tmap, name="est_win_tmap.py")
        rep_full = check_script(p_tmap, analyze_audio=False)
        rep_start = check_script(p_tmap, analyze_audio=True, from_beat=0, to_beat=4)
        rep_fast_sec = check_script(p_tmap, analyze_audio=True, section="fast_start")
        rep_slow_sec = check_script(p_tmap, analyze_audio=True, section="slow_mid")
        for r in (rep_full, rep_start, rep_fast_sec, rep_slow_sec):
            self.assertTrue(r["ok"], r.get("errors"))

        est_full = rep_full["tracks"][0]["estimated_render_seconds"]
        est_start = rep_start["tracks"][0]["estimated_render_seconds"]
        est_fast = rep_fast_sec["tracks"][0]["estimated_render_seconds"]
        est_slow = rep_slow_sec["tracks"][0]["estimated_render_seconds"]

        # 4-beat start window is a small fraction of the 40-beat piece
        self.assertLess(est_start, est_full * 0.30)
        self.assertGreater(est_start, 0.0)
        # 8 beats at 120 BPM (4s) < 8 beats at 60 BPM (8s) < full piece
        self.assertLess(est_fast, est_slow)
        self.assertLess(est_slow, est_full * 0.60)
        # Top-level report estimate matches track estimate
        self.assertEqual(rep_start["estimated_render_seconds"], est_start)
        self.assertEqual(rep_slow_sec["estimated_render_seconds"], est_slow)

        # Render windowed parity with check --audio --section
        out_sec = os.path.join(self.tmp.name, "win_sec", "song.wav")
        os.makedirs(os.path.dirname(out_sec), exist_ok=True)
        rep_ren_sec = render_script(p_tmap, output=out_sec, section="fast_start", lufs=False, no_backup=True, no_midi=True)
        self.assertTrue(rep_ren_sec["ok"], rep_ren_sec.get("errors"))
        self.assertAlmostEqual(rep_ren_sec["tracks"][0]["estimated_render_seconds"], est_fast, delta=0.02)

        # 2. Inside bus(fx=...): mid/late window scales down vs full piece and accounts for FX preroll
        script_bus = (
            "from monochord import *\n"
            "with run_track('win_bus.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    with bus('hall', fx=fx('reverb', room=0.7, mix=1.0), send=0.3):\n"
            "        with section('intro', bars=2):\n"
            "            for _ in range(8):\n"
            "                play([60, 64, 67], synth='fm', sustain=0.8, release=0.2, amp=0.12, send=0.3)\n"
            "                sleep(1.0)\n"
            "        with section('middle', bars=10):\n"
            "            for _ in range(40):\n"
            "                play([62, 65, 69], synth='fm', sustain=0.8, release=0.2, amp=0.12, send=0.3)\n"
            "                sleep(1.0)\n"
            "        with section('outro', bars=2):\n"
            "            for _ in range(8):\n"
            "                play([60, 64, 67], synth='fm', sustain=0.8, release=0.2, amp=0.12, send=0.3)\n"
            "                sleep(1.0)\n"
        )
        p_bus = self.script(script_bus, name="est_win_bus.py")
        rep_bus_full = check_script(p_bus, analyze_audio=False)
        rep_bus_intro = check_script(p_bus, analyze_audio=True, section="intro")
        rep_bus_outro = check_script(p_bus, analyze_audio=True, section="outro")
        for r in (rep_bus_full, rep_bus_intro, rep_bus_outro):
            self.assertTrue(r["ok"], r.get("errors"))

        est_bus_full = rep_bus_full["tracks"][0]["estimated_render_seconds"]
        est_bus_intro = rep_bus_intro["tracks"][0]["estimated_render_seconds"]
        est_bus_outro = rep_bus_outro["tracks"][0]["estimated_render_seconds"]
        # Both 4s sections are much smaller than the 28s+ full piece
        self.assertLess(est_bus_intro, est_bus_full * 0.35)
        self.assertLess(est_bus_outro, est_bus_full * 0.50)
        # Outro has FX preroll so it estimates higher than same-length intro at beat 0
        self.assertGreater(est_bus_outro, est_bus_intro)

    def test_estimated_render_seconds_dsp_weights(self):
        """Heavy additive/modal/fm/pluck voice-seconds and multi-bus FX chains are weighted materially above sine."""
        class DummyEvent:
            def __init__(self, dur, synth="sine", **kwargs):
                self.duration = dur
                self.synth = synth
                for k, v in kwargs.items():
                    setattr(self, k, v)

        t_sine = estimate_render_time([DummyEvent(60.0, synth="sine")], [], [], 20.0)
        t_fm = estimate_render_time([DummyEvent(60.0, synth="fm")], [], [], 20.0)
        t_pluck = estimate_render_time([DummyEvent(60.0, synth="pluck")], [], [], 20.0)
        t_add4 = estimate_render_time(
            [DummyEvent(60.0, synth="additive", extra_params={"partials": [1.0] * 4})], [], [], 20.0
        )
        t_add16 = estimate_render_time(
            [DummyEvent(60.0, synth="additive", extra_params={"partials": [1.0] * 16})], [], [], 20.0
        )
        t_add32 = estimate_render_time(
            [DummyEvent(60.0, synth="additive", extra_params={"partials": [1.0] * 32})], [], [], 20.0
        )
        t_modal8 = estimate_render_time(
            [DummyEvent(60.0, synth="modal", extra_params={"ratios": [1.0 + k for k in range(8)], "partial_decay": 1.5})],
            [],
            [],
            20.0,
        )

        # Calibrated ordering and magnitude: fm, additive, modal, pluck materially exceed sine
        self.assertGreater(t_fm, t_sine * 1.15)
        self.assertGreater(t_add4, t_fm)
        self.assertGreater(t_pluck, t_add4)
        self.assertGreater(t_modal8, t_add4)
        self.assertGreater(t_add16, t_add4 * 1.8)
        # Additive partials are capped at MAX_ADDITIVE_PARTIALS (16)
        self.assertEqual(t_add32, t_add16)
        # Realistic absolute scale for 20s audio (no ~3x underestimate)
        self.assertGreaterEqual(t_sine, 0.40)
        self.assertGreaterEqual(t_add16, 1.50)

    def test_check_section_structure_reporting(self):
        script_code = (
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    with section('intro', bars=2):\n"
            "        for _ in range(4):\n"
            "            play(60, release=0.2)\n"
            "            sleep(2)\n"
            "    with section('break', bars=2):\n"
            "        sleep(8)\n"
        )
        path = self.script(script_code, "sections_song.py")
        report = check_script(path)
        self.assertTrue(report["ok"])
        sections = report["tracks"][0]["sections"]
        self.assertEqual(len(sections), 2)
        self.assertEqual(sections[0]["name"], "intro")
        self.assertEqual(sections[0]["threads"], {"main": 4})
        self.assertEqual(sections[1]["name"], "break")
        self.assertEqual(sections[1]["threads"], {})

        formatted = format_report(report)
        self.assertIn("section intro: beats 0-8 (0.00-4.00s)", formatted)
        self.assertIn("thread main: 4 events", formatted)
        self.assertIn("section break: beats 8-16 (4.00-8.00s)", formatted)
        self.assertIn("(no events)", formatted)

        # Audio check report formatting includes levels
        audio_report = check_script(path, analyze_audio=True)
        self.assertTrue(audio_report["ok"])
        formatted_audio = format_report(audio_report)
        self.assertIn("peak", formatted_audio)
        self.assertIn("rms", formatted_audio)

    def test_api_name_and_full_flags(self):
        # --name with json
        rc, out = self.run_cli("api", "--name", "play", "--json")
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual(data["name"], "play")
        self.assertIn("params", data)

        # --name with text
        rc, out = self.run_cli("api", "--name", "saw", "--text")
        self.assertEqual(rc, 0)
        self.assertIn("saw (synth)", out)

        # --name unknown returns exit code 1
        rc, out = self.run_cli("api", "--name", "nonexistent_symbol")
        self.assertEqual(rc, 1)

        # --full outputs uncompacted index
        rc, out = self.run_cli("api", "--full", "--json")
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertIn("cli", data)
        play_full = next(f for f in data["functions"] if f["name"] == "play")
        self.assertIn("params", play_full)

    def test_check_audio_reports_lufs_peak_db_and_bus_stems(self):
        script_code = (
            "from monochord import *\n"
            "from monochord import bus\n"
            "with run_track('x.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    with bus('verb', fx=fx('reverb', room=0.8), send=0.5):\n"
            "        @in_thread(name='lead')\n"
            "        def _lead():\n"
            "            use_synth('saw')\n"
            "            play('C4', release=0.4, amp=0.5)\n"
            "            sleep(1)\n"
            "        @in_thread(name='pad')\n"
            "        def _pad():\n"
            "            use_synth('tri')\n"
            "            play('G3', release=0.4, amp=0.4)\n"
            "            sleep(1)\n"
        )
        path = self.script(script_code, "bus_audio_check.py")
        report = check_script(path, analyze_audio=True)
        self.assertTrue(report["ok"], report)
        track = report["tracks"][0]
        for key in ("peak_db", "rms_db", "lufs", "centroid_hz", "crest_db"):
            self.assertIn(key, track)
            self.assertIsNotNone(track[key], f"{key} should not be None")
        self.assertGreater(track["peak_db"], -40.0)
        self.assertGreater(track["lufs"], -60.0)

        self.assertIn("stems", track)
        by_src = {s["source"]: s for s in track["stems"]}
        self.assertIn("lead", by_src)
        self.assertIn("pad", by_src)
        self.assertIn("stem_verb", by_src)
        verb_stem = by_src["stem_verb"]
        self.assertFalse(verb_stem["silent"])
        self.assertGreater(verb_stem["peak"], 0.0)
        self.assertGreater(verb_stem["peak_db"], -60.0)
        self.assertGreater(verb_stem["rms_db"], -60.0)

        formatted = format_report(report)
        self.assertIn("LUFS", formatted)
        self.assertIn("stem stem_verb:", formatted)

        # Single-thread with send bus also reports bus stem
        single_code = (
            "from monochord import *\n"
            "from monochord import bus\n"
            "with run_track('y.wav', play_after=False):\n"
            "    with bus('verb', fx=fx('reverb', room=0.8), send=0.5):\n"
            "        play('C4', release=0.4, amp=0.5)\n"
            "        sleep(1)\n"
        )
        single_path = self.script(single_code, "single_bus_audio_check.py")
        single_report = check_script(single_path, analyze_audio=True)
        self.assertTrue(single_report["ok"], single_report)
        single_stems = {s["source"]: s for s in single_report["tracks"][0]["stems"]}
        self.assertIn("main", single_stems)
        self.assertIn("stem_verb", single_stems)
        self.assertFalse(single_stems["stem_verb"]["silent"])
        self.assertGreater(single_stems["stem_verb"]["peak"], 0.0)

    def test_beat_query_and_section_thread_overrun_warning(self):
        # 1. beat() returns current logical beat at start, inside tempo_map mid-piece, inside bus(fx=...), and inside threads
        script_ok = (
            "from monochord import *\n"
            "from monochord import bus\n"
            "with run_track('x.wav', play_after=False):\n"
            "    assert beat() == 0.0\n"
            "    with section('intro', bars=2):\n"
            "        @in_thread(name='drums')\n"
            "        def _drums():\n"
            "            assert beat() == 0.0\n"
            "            for _ in range(8):\n"
            "                sample('kick', amp=0.5)\n"
            "                sleep(1)\n"
            "            assert beat() == 8.0\n"
            "    assert beat() == 8.0\n"
            "    with tempo_map([(0, 120), (4, 90)]):\n"
            "        sleep(2)\n"
            "        assert beat() == 10.0\n"
            "        sleep(2)\n"
            "    assert beat() == 12.0\n"
            "    with bus('verb', fx=fx('reverb', room=0.5)):\n"
            "        play('C4', release=1.0, amp=0.4)\n"
            "        sleep(4)\n"
            "        assert beat() == 16.0\n"
        )
        ok_path = self.script(script_ok, "beat_ok.py")
        ok_report = check_script(ok_path)
        self.assertTrue(ok_report["ok"], ok_report)
        self.assertFalse(
            any("started inside section" in w for w in ok_report["warnings"]),
            ok_report["warnings"],
        )

        # 2. Thread started inside a section whose events cross the section boundary warns in check
        script_overrun = (
            "from monochord import *\n"
            "with run_track('y.wav', play_after=False):\n"
            "    with section('intro', bars=2):\n"
            "        @in_thread(name='lead')\n"
            "        def _lead():\n"
            "            for _ in range(10):\n"
            "                play('C4', release=0.5, amp=0.4)\n"
            "                sleep(1)\n"
            "    with section('verse', bars=2):\n"
            "        play('E4', release=1.0, amp=0.4)\n"
            "        sleep(8)\n"
        )
        overrun_path = self.script(script_overrun, "section_overrun.py")
        overrun_report = check_script(overrun_path)
        self.assertTrue(overrun_report["ok"], overrun_report)
        self.assertTrue(
            any("thread 'lead' started in section 'intro'" in w for w in overrun_report["warnings"]),
            overrun_report["warnings"],
        )

    def test_section_crossing_no_false_positives_on_samples_polytempo_and_multisection(self):
        # Create a 2-second WAV sample for sample_instrument / one-shot sample tail testing
        inst_dir = os.path.join(self.tmp.name, "samples", "plucked_inst")
        os.makedirs(inst_dir, exist_ok=True)
        wav_path = os.path.join(inst_dir, "C4_f.wav")
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(44100)
            wf.writeframes(b"\x10\x00" * (44100 * 2))

        # 1. One-shot sample()/sample_instrument() near section end and sustained sample_instrument
        # with groove(jitter=0.02) on the last beat of a section do NOT emit false warnings;
        # 2. Poly-tempo @in_thread with with_bpm(138) inside a 126 BPM section running for
        # exact physical duration (16 * 138 / 126 child beats) does NOT emit false warning;
        # 3. Multi-section @in_thread spawned in sec1 (0..16) (or top-level) running across
        # sec2 (16..32) and sec3 (32..48) and stopping at beat 46 does NOT emit a false warning against sec1.
        code = (
            "from monochord import *\n"
            "with run_track('qf4.wav', play_after=False):\n"
            "    use_bpm(126)\n"
            "    use_random_seed(42)\n"
            "    @in_thread(name='top_multi_sec')\n"
            "    def _top_multi_sec():\n"
            "        for _ in range(23):\n"
            "            play('C4', sustain=1.0, release=0.2, amp=0.2)\n"
            "            sleep(2)\n"
            "\n"
            "    with section('sec1', bars=4):\n"
            "        @in_thread(name='samples_end')\n"
            "        def _samples_end():\n"
            "            sleep(15)\n"
            f"            sample({wav_path!r}, amp=0.3)\n"
            "            sample('loop_amen', beat_stretch=4, num_slices=16, slice=15, amp=0.3)\n"
            f"            sample_instrument({inst_dir!r}, 'C4', release=1.5, amp=0.3)\n"
            "            with groove(jitter=0.02):\n"
            f"                sample_instrument({inst_dir!r}, 'C4', sustain=1.0, release=0.5, amp=0.3)\n"
            "            sleep(1)\n"
            "\n"
            "        @in_thread(name='poly_tempo')\n"
            "        def _poly_tempo():\n"
            "            with with_bpm(138):\n"
            "                play('C4', sustain=1.0, release=0.2, amp=0.3)\n"
            "                sleep(16 * 138 / 126)\n"
            "\n"
            "        @in_thread(name='multi_sec_arc')\n"
            "        def _multi_sec_arc():\n"
            "            for _ in range(23):\n"
            "                play('G4', sustain=1.0, release=0.2, amp=0.2)\n"
            "                sleep(2)\n"
            "\n"
            "        @in_thread(name='single_sec_overrun')\n"
            "        def _single_sec_overrun():\n"
            "            for _ in range(10):\n"
            "                play('A4', sustain=1.0, release=0.2, amp=0.2)\n"
            "                sleep(2)\n"
            "\n"
            "        sleep(16)\n"
            "    with section('sec2', bars=4):\n"
            "        play('E4', release=0.5, amp=0.2)\n"
            "        sleep(16)\n"
            "    with section('sec3', bars=4):\n"
            "        play('G4', release=0.5, amp=0.2)\n"
            "        sleep(16)\n"
        )
        path = self.script(code, "qf4_ok.py")
        report = check_script(path)
        self.assertTrue(report["ok"], report)
        sec_warnings = [w for w in report["warnings"] if "across the section boundary" in w]
        self.assertEqual(len(sec_warnings), 1, f"Expected only single_sec_overrun to warn, got: {sec_warnings}")
        self.assertIn("thread 'single_sec_overrun' started in section 'sec1'", sec_warnings[0])

        # 4. In a 4-section track (sec1 0..16, sec2 16..32, sec3 32..48, sec4 48..64),
        # a thread spanning sec1+sec2 that overruns into sec3 (beat 36) warns, whereas
        # a thread finishing inside the final section sec4 (beat 62) does not warn.
        four_sec_code = (
            "from monochord import *\n"
            "with run_track('qf4_4sec.wav', play_after=False):\n"
            "    with section('sec1', bars=4):\n"
            "        @in_thread(name='mid_overrun')\n"
            "        def _mid_overrun():\n"
            "            for _ in range(18):\n"
            "                play('C4', sustain=1.0, release=0.2, amp=0.2)\n"
            "                sleep(2)\n"
            "        @in_thread(name='full_arc')\n"
            "        def _full_arc():\n"
            "            for _ in range(31):\n"
            "                play('E4', sustain=1.0, release=0.2, amp=0.2)\n"
            "                sleep(2)\n"
            "        sleep(16)\n"
            "    with section('sec2', bars=4):\n"
            "        sleep(16)\n"
            "    with section('sec3', bars=4):\n"
            "        sleep(16)\n"
            "    with section('sec4', bars=4):\n"
            "        play('G4', release=0.5, amp=0.2)\n"
            "        sleep(16)\n"
        )
        four_sec_path = self.script(four_sec_code, "qf4_4sec.py")
        four_sec_report = check_script(four_sec_path)
        self.assertTrue(four_sec_report["ok"], four_sec_report)
        four_sec_warnings = [w for w in four_sec_report["warnings"] if "across the section boundary" in w]
        self.assertEqual(len(four_sec_warnings), 1, f"Expected only mid_overrun to warn, got: {four_sec_warnings}")
        self.assertIn("thread 'mid_overrun' started in section 'sec1'", four_sec_warnings[0])

    def test_child_in_thread_inherits_parent_origin_for_section_crossings(self):
        # 1. Parent thread defined before the first section calls helpers at beat 6
        # that spawn @in_thread(name='lead') (same name) and @in_thread(name='ornament')
        # (different name) with a 6-beat note ending at beat 12.015 (also inside bus(fx=...)
        # and across a mid-piece tempo_map): child threads inherit the parent's origin
        # and do not emit false section-boundary warnings.
        pre_section_code = (
            "from monochord import *\n"
            "from monochord import bus\n"
            "def play_lead_note():\n"
            "    @in_thread(name='lead')\n"
            "    def _note():\n"
            "        play('C4', attack=0.015, sustain=6.0, release=0.2, amp=0.3)\n"
            "def play_ornament_note():\n"
            "    @in_thread(name='ornament')\n"
            "    def _orn():\n"
            "        with bus('orn_bus', fx=fx('reverb', room=0.4)):\n"
            "            play('G4', attack=0.015, sustain=6.0, release=0.2, amp=0.2)\n"
            "with run_track('child_origin_ok.wav', play_after=False):\n"
            "    @in_thread(name='lead')\n"
            "    def _lead():\n"
            "        sleep(6)\n"
            "        play_lead_note()\n"
            "        play_ornament_note()\n"
            "    with section('a', beats=8):\n"
            "        pass\n"
            "    with section('b', beats=8):\n"
            "        with tempo_map([(0, 120), (8, 96)]):\n"
            "            sleep(8)\n"
        )
        pre_path = self.script(pre_section_code, "child_origin_pre.py")
        pre_report = check_script(pre_path)
        self.assertTrue(pre_report["ok"], pre_report)
        pre_sec_warnings = [w for w in pre_report["warnings"] if "across the section boundary" in w]
        self.assertEqual(pre_sec_warnings, [], f"Expected no section warnings, got: {pre_sec_warnings}")

        # 2. Whole-piece parent thread started at beat 0 inside section 'a' that spans to
        # the end of section 'b' (beat 16) spawns same-name and different-name child
        # @in_thread helpers at beat 6 playing 6-beat notes (ending at beat 12.015):
        # children inherit the whole-piece parent's origin and do not warn.
        # Meanwhile, a thread started in section 'a' from the main timeline ('direct_overrun')
        # and a child @in_thread ('child_overrun') spawned by a section-scoped parent
        # ('sec_scoped_parent' ending at beat 8) still warn when overflowing section 'a'.
        mixed_code = (
            "from monochord import *\n"
            "def helper_same():\n"
            "    @in_thread(name='whole_lead')\n"
            "    def _():\n"
            "        play('C4', attack=0.015, sustain=6.0, release=0.2, amp=0.2)\n"
            "def helper_diff():\n"
            "    @in_thread(name='whole_voice')\n"
            "    def _():\n"
            "        play('E4', attack=0.015, sustain=6.0, release=0.2, amp=0.2)\n"
            "def helper_bad():\n"
            "    @in_thread(name='child_overrun')\n"
            "    def _():\n"
            "        play('A4', attack=0.015, sustain=6.0, release=0.2, amp=0.2)\n"
            "with run_track('child_origin_mixed.wav', play_after=False):\n"
            "    with section('a', beats=8):\n"
            "        @in_thread(name='whole_lead')\n"
            "        def _whole_lead():\n"
            "            play('C3', sustain=1.0, release=0.1, amp=0.2)\n"
            "            sleep(6)\n"
            "            helper_same()\n"
            "            helper_diff()\n"
            "            sleep(10)\n"
            "        @in_thread(name='sec_scoped_parent')\n"
            "        def _sec_scoped_parent():\n"
            "            sleep(6)\n"
            "            helper_bad()\n"
            "            sleep(2)\n"
            "        @in_thread(name='direct_overrun')\n"
            "        def _direct_overrun():\n"
            "            sleep(6)\n"
            "            play('F4', attack=0.015, sustain=6.0, release=0.2, amp=0.2)\n"
            "        sleep(8)\n"
            "    with section('b', beats=8):\n"
            "        sleep(8)\n"
        )
        mixed_path = self.script(mixed_code, "child_origin_mixed.py")
        mixed_report = check_script(mixed_path)
        self.assertTrue(mixed_report["ok"], mixed_report)
        mixed_warnings = [w for w in mixed_report["warnings"] if "across the section boundary" in w]
        self.assertEqual(
            len(mixed_warnings),
            2,
            f"Expected only child_overrun and direct_overrun to warn, got: {mixed_warnings}",
        )
        self.assertTrue(
            any("thread 'child_overrun' started in section 'a' (beats 0-8) but schedules events up to beat 12.015" in w for w in mixed_warnings),
            mixed_warnings,
        )
        self.assertTrue(
            any("thread 'direct_overrun' started in section 'a' (beats 0-8) but schedules events up to beat 12.015" in w for w in mixed_warnings),
            mixed_warnings,
        )

    def test_sidechain_unmatched_trigger_warns(self):
        # 1. Unmatched trigger warns in both check_script and render_script
        bad_code = (
            "from monochord import *\n"
            "with run_track('x.wav', play_after=False):\n"
            "    with fx('sidechain', trigger='nonexistent_trigger', duck_db=-12):\n"
            "        play('C4', release=0.5, amp=0.4)\n"
            "        sleep(1)\n"
        )
        bad_path = self.script(bad_code, "bad_sc.py")
        chk_report = check_script(bad_path)
        self.assertTrue(chk_report["ok"], chk_report)
        self.assertTrue(
            any("sidechain" in w and "nonexistent_trigger" in w for w in chk_report["warnings"]),
            chk_report["warnings"],
        )

        out_wav = os.path.join(self.tmp.name, "bad_sc.wav")
        rnd_report = render_script(bad_path, output=out_wav)
        self.assertTrue(rnd_report["ok"], rnd_report)
        self.assertTrue(
            any("sidechain" in w and "nonexistent_trigger" in w for w in rnd_report["warnings"]),
            rnd_report["warnings"],
        )

        # 2. Generic container directory names ('samples', 'amp') and silent events (amp=0) warn
        false_pos_code = (
            "from monochord import *\n"
            "with run_track('fp.wav', play_after=False):\n"
            "    sample('kick', amp=0.0)\n"
            "    sample('snare', amp=0.5)\n"
            "    with fx('sidechain', trigger='kick', duck_db=-6):\n"
            "        play('C4', release=0.5, amp=0.3)\n"
            "        play('E4', release=0.5, amp=0.3)\n"
            "    with fx('sidechain', trigger='samples', duck_db=-6):\n"
            "        play('G4', release=0.5, amp=0.3)\n"
            "    with fx('sidechain', trigger='amp', duck_db=-6):\n"
            "        play('B4', release=0.5, amp=0.3)\n"
            "    sleep(1)\n"
        )
        fp_path = self.script(false_pos_code, "fp_sc.py")
        fp_report = check_script(fp_path)
        self.assertTrue(fp_report["ok"], fp_report)
        for trig_name in ("'kick'", "'samples'", "'amp'"):
            self.assertTrue(
                any("sidechain" in w and trig_name in w for w in fp_report["warnings"]),
                f"Expected warning for {trig_name}, got: {fp_report['warnings']}",
            )

        # 3. Valid triggers (thread, bus, sample name/alias, sample_instrument folder) do NOT warn
        taiko_dir = os.path.join(self.tmp.name, "samples", "taiko")
        os.makedirs(taiko_dir, exist_ok=True)
        with wave.open(os.path.join(taiko_dir, "C1_f.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(44100)
            wf.writeframes(b"\x00\x00" * 1000)

        good_code = (
            "from monochord import *\n"
            "with run_track('ok.wav', play_after=False):\n"
            "    @in_thread(name='drum_th')\n"
            "    def _d():\n"
            "        sample('kick', amp=0.5)\n"
            "        sample('hat_closed', amp=0.5)\n"
            f"        sample_instrument({taiko_dir!r}, 'C1', amp=0.5)\n"
            "    with bus('bass_bus'):\n"
            "        play('C2', release=0.5, amp=0.4)\n"
            "    with fx('sidechain', trigger='drum_th', duck_db=-6):\n"
            "        play('C4', release=0.5, amp=0.3)\n"
            "        play('E4', release=0.5, amp=0.3)\n"
            "    with fx('sidechain', trigger='bass_bus', duck_db=-6):\n"
            "        play('E4', release=0.5, amp=0.3)\n"
            "    with fx('sidechain', trigger='kick', duck_db=-6):\n"
            "        play('G4', release=0.5, amp=0.3)\n"
            "    with fx('sidechain', trigger='hat', duck_db=-6):\n"
            "        play('B4', release=0.5, amp=0.3)\n"
            "    with fx('sidechain', trigger='taiko', duck_db=-6):\n"
            "        play('D5', release=0.5, amp=0.3)\n"
            "    with fx('sidechain', duck_db=-6):\n"
            "        play('F5', release=0.5, amp=0.3)\n"
            "    sleep(1)\n"
        )
        good_path = self.script(good_code, "good_sc.py")
        good_report = check_script(good_path)
        self.assertTrue(good_report["ok"], good_report)
        sc_warnings = [w for w in good_report["warnings"] if "sidechain" in w]
        self.assertEqual(sc_warnings, [], f"Expected no sidechain warnings, got: {sc_warnings}")

        # 4. Track WITHOUT any 'kick' sample using trigger=None or periodic fx('sidechain', phase=...) does NOT warn
        periodic_code = (
            "from monochord import *\n"
            "with run_track('periodic.wav', play_after=False):\n"
            "    with fx('sidechain', trigger=None, duck_db=-6):\n"
            "        play('C4', release=0.5, amp=0.3)\n"
            "        play('E4', release=0.5, amp=0.3)\n"
            "    with fx('sidechain', phase=1.0, amount=0.8):\n"
            "        play('G4', release=0.5, amp=0.3)\n"
            "    sleep(1)\n"
        )
        periodic_path = self.script(periodic_code, "periodic_sc.py")
        periodic_report = check_script(periodic_path)
        self.assertTrue(periodic_report["ok"], periodic_report)
        periodic_sc_warnings = [w for w in periodic_report["warnings"] if "sidechain" in w]
        self.assertEqual(periodic_sc_warnings, [], f"Expected no sidechain warnings, got: {periodic_sc_warnings}")

    def test_check_peak_and_polyphony_localization(self):
        code = (
            "from monochord import *\n"
            "with run_track('chk_loc.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    with section('seq_rel', beats=2):\n"
            "        play('C4', release=1.0, amp=0.2)\n"
            "        sleep(0.5)\n"
            "        play('E4', release=1.0, amp=0.2)\n"
            "        sleep(1.5)\n"
            "    with section('chord_rel', beats=2):\n"
            "        sleep(1.0)\n"
            "        play(['C4', 'E4', 'G4'], release=0.8, amp=0.5)\n"
            "        sleep(1.0)\n"
        )
        p = self.script(code, "chk_loc.py")

        # Without --audio: peak_seconds and peak_beat are None, section polyphony stats are populated
        rep_dry = check_script(p, analyze_audio=False)
        self.assertTrue(rep_dry["ok"], rep_dry)
        t_dry = rep_dry["tracks"][0]
        self.assertIsNone(t_dry["peak_seconds"])
        self.assertIsNone(t_dry["peak_beat"])
        secs_dry = {s["name"]: s for s in t_dry["sections"]}
        self.assertEqual(secs_dry["seq_rel"]["max_polyphony"], 2)
        self.assertEqual(secs_dry["seq_rel"]["max_gate_polyphony"], 1)
        self.assertAlmostEqual(secs_dry["seq_rel"]["max_polyphony_beat"], 0.5, places=2)
        self.assertEqual(secs_dry["chord_rel"]["max_polyphony"], 3)
        self.assertEqual(secs_dry["chord_rel"]["max_gate_polyphony"], 3)
        self.assertAlmostEqual(secs_dry["chord_rel"]["max_polyphony_beat"], 3.0, places=2)

        # With --audio: peak_seconds and peak_beat are populated on track and sections
        rep_aud = check_script(p, analyze_audio=True)
        self.assertTrue(rep_aud["ok"], rep_aud)
        t_aud = rep_aud["tracks"][0]
        self.assertIsNotNone(t_aud["peak_seconds"])
        self.assertIsNotNone(t_aud["peak_beat"])
        self.assertGreaterEqual(t_aud["peak_beat"], 3.0)
        self.assertLessEqual(t_aud["peak_beat"], 3.8)
        secs_aud = {s["name"]: s for s in t_aud["sections"]}
        self.assertGreaterEqual(secs_aud["chord_rel"]["peak_beat"], 3.0)
        self.assertLessEqual(secs_aud["chord_rel"]["peak_beat"], 3.8)

    def test_mix_health_advisories_in_check_audio(self):
        from monochord.loudness import check_mix_health_advisories, empty_spectrum_db

        # 1. Silent track and dry check must not emit mix-health advisories
        self.assertEqual(
            check_mix_health_advisories(
                {
                    "peak": 0.0,
                    "rms_db": -120.0,
                    "duration_seconds": 120.0,
                    "loudness_range_lu": 0.0,
                    "spectrum_db": empty_spectrum_db(),
                    "stereo_correlation": 1.0,
                }
            ),
            [],
        )
        # Also verify silent dict without peak/rms_db and with silent/mono stems
        self.assertEqual(
            check_mix_health_advisories(
                {
                    "duration_seconds": 120.0,
                    "loudness_range_lu": 0.0,
                    "spectrum_db": empty_spectrum_db(),
                    "stereo_correlation": 1.0,
                },
                stems=[
                    {"source": "silent_bus", "peak": 0.0, "rms_db": -120.0, "stereo_correlation": -0.9},
                    {"source": "mono_bus", "peak": 0.5, "rms_db": -12.0, "stereo_correlation": 1.0},
                ],
            ),
            [],
        )
        # Master-mix stereo_correlation fallback when no stem triggered vs suppression when a stem triggered
        master_phase = check_mix_health_advisories(
            {"peak": 0.5, "rms_db": -10.0, "stereo_correlation": -0.5},
            stems=[{"source": "mono_bus", "peak": 0.5, "rms_db": -12.0, "stereo_correlation": 1.0}],
        )
        self.assertEqual(len(master_phase), 1)
        self.assertIn("master mix has stereo_correlation -0.500 (< -0.2)", master_phase[0])

        stem_and_master_phase = check_mix_health_advisories(
            {"peak": 0.5, "rms_db": -10.0, "stereo_correlation": -0.5},
            stems=[
                {"source": "wide_bus", "peak": 0.5, "rms_db": -12.0, "stereo_correlation": -0.6},
                {"source": "wide_bus", "peak": 0.5, "rms_db": -12.0, "stereo_correlation": -0.6},
            ],
        )
        self.assertEqual(len(stem_and_master_phase), 1)
        self.assertIn("wide_bus", stem_and_master_phase[0])

        # 2. Boxy / muffled mix profile in check_script(..., analyze_audio=True)
        boxy_code = (
            "from monochord import *\n"
            "with run_track('boxy.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    play('G3', synth='saw', cutoff=350, res=0.2, sustain=0.5, release=0.1, amp=0.3)\n"
            "    play('D4', synth='saw', cutoff=350, res=0.2, sustain=0.5, release=0.1, amp=0.3)\n"
            "    sleep(0.5)\n"
        )
        p_boxy = self.script(boxy_code, "boxy_check.py")
        rep_boxy_dry = check_script(p_boxy, analyze_audio=False)
        self.assertFalse(any("boxy / muffled mix profile" in w for w in rep_boxy_dry["warnings"]))

        rep_boxy = check_script(p_boxy, analyze_audio=True)
        self.assertTrue(rep_boxy["ok"], rep_boxy)
        boxy_warns = [w for w in rep_boxy["warnings"] if "boxy / muffled mix profile" in w]
        self.assertEqual(len(boxy_warns), 1, rep_boxy["warnings"])
        self.assertIn("low_mid_250_800", boxy_warns[0])
        self.assertIn("presence_800_4000", boxy_warns[0])
        self.assertIn("brilliance_4k_10k", boxy_warns[0])
        self.assertIn("raise cutoff", boxy_warns[0])
        self.assertNotIn("fx('eq'", boxy_warns[0])
        self.assertIn("boxy / muffled mix profile", format_report(rep_boxy))

        # 2b. Near-silent low_mid_250_800 band (<= -30 dB rel RMS) must NOT fire boxy advisory
        low_sine_code = (
            "from monochord import *\n"
            "with run_track('low_sine.wav', play_after=False):\n"
            "    use_bpm(240)\n"
            "    play(48, synth='sine', sustain=1.0, release=0.1)\n"
        )
        p_low_sine = self.script(low_sine_code, "low_sine_check.py")
        rep_low_sine = check_script(p_low_sine, analyze_audio=True)
        self.assertTrue(rep_low_sine["ok"], rep_low_sine)
        self.assertLessEqual(rep_low_sine["tracks"][0]["spectrum_db"]["low_mid_250_800"], -30.0)
        self.assertEqual(
            [w for w in rep_low_sine["warnings"] if "boxy / muffled mix profile" in w],
            [],
            rep_low_sine["warnings"],
        )
        self.assertEqual(
            check_mix_health_advisories(
                {
                    "peak": 0.5,
                    "rms_db": -10.0,
                    "spectrum_db": {
                        **empty_spectrum_db(),
                        "bass_60_250": 0.0,
                        "low_mid_250_800": -30.0,
                        "presence_800_4000": -50.0,
                        "brilliance_4k_10k": -60.0,
                    },
                }
            ),
            [],
        )
        self.assertEqual(
            len(
                check_mix_health_advisories(
                    {
                        "peak": 0.5,
                        "rms_db": -10.0,
                        "spectrum_db": {
                            **empty_spectrum_db(),
                            "bass_60_250": -1.0,
                            "low_mid_250_800": -29.9,
                            "presence_800_4000": -50.0,
                            "brilliance_4k_10k": -60.0,
                        },
                    }
                )
            ),
            1,
        )

        # 3. Phase cancellation risk on a stereo bus/stem in check_script(..., analyze_audio=True)
        phase_code = (
            "from monochord import *\n"
            "from monochord import bus\n"
            "with run_track('phase.wav', play_after=False):\n"
            "    use_bpm(60)\n"
            "    with bus('wide', fx=fx('level', amp=1.0)):\n"
            "        @in_thread(name='left_ch')\n"
            "        def left_ch():\n"
            "            play_hz(250, synth='saw', cutoff=6000, pan=-1.0, sustain=0.4, release=0.05, amp=0.35)\n"
            "            sleep(0.4)\n"
            "        @in_thread(name='right_ch')\n"
            "        def right_ch():\n"
            "            sleep(0.002)\n"
            "            play_hz(250, synth='saw', cutoff=6000, pan=1.0, sustain=0.4, release=0.05, amp=0.35)\n"
            "            sleep(0.4)\n"
            "        sleep(0.4)\n"
        )
        p_phase = self.script(phase_code, "phase_check.py")
        rep_phase = check_script(p_phase, analyze_audio=True)
        self.assertTrue(rep_phase["ok"], rep_phase)
        phase_warns = [w for w in rep_phase["warnings"] if "phase cancellation risk" in w]
        self.assertEqual(len(phase_warns), 1, rep_phase["warnings"])
        self.assertIn("wide", phase_warns[0])
        self.assertIn("stereo_correlation", phase_warns[0])
        self.assertIn("phase cancellation risk", format_report(rep_phase))

        # 4. Loud plateau (> 60s track with climax_headroom_db < 3.0 or > 40% active time within 1 dB of max)
        flat_code = (
            "from monochord import *\n"
            "with run_track('flat.wav', play_after=False):\n"
            "    use_bpm(60)\n"
            "    play_hz(1200, synth='sine', sustain=3.5, release=0.1, amp=0.3)\n"
            "    sleep(57.5)\n"
            "    play_hz(1200, synth='sine', sustain=3.5, release=2.5, amp=0.3)\n"
            "    sleep(3.5)\n"
        )
        p_flat = self.script(flat_code, "flat_check.py")
        rep_flat = check_script(p_flat, analyze_audio=True)
        self.assertTrue(rep_flat["ok"], rep_flat)
        self.assertEqual(rep_flat["tracks"][0]["timeline_seconds"], 61.0)
        self.assertGreater(rep_flat["tracks"][0]["duration_seconds"], 63.0)
        flat_warns = [w for w in rep_flat["warnings"] if "loud plateau" in w]
        self.assertEqual(len(flat_warns), 1, rep_flat["warnings"])
        self.assertIn("climax_headroom_db", flat_warns[0])
        self.assertIn("over 61.0s", flat_warns[0])
        self.assertIn("decrescendo()", flat_warns[0])
        self.assertNotIn("bus(amp=...)", flat_warns[0])
        self.assertNotIn("fx('compressor')", flat_warns[0])
        self.assertIn("loud plateau", format_report(rep_flat))

        # 4b. 60.0s timeline with a 2.5s tail (duration_seconds = 62.5s) is NOT > 60s and must not trigger loud plateau
        tail60_code = (
            "from monochord import *\n"
            "with run_track('tail60.wav', play_after=False):\n"
            "    use_bpm(60)\n"
            "    play_hz(1200, synth='sine', sustain=3.5, release=0.1, amp=0.3)\n"
            "    sleep(56.5)\n"
            "    play_hz(1200, synth='sine', sustain=3.5, release=2.5, amp=0.3)\n"
            "    sleep(3.5)\n"
        )
        p_tail60 = self.script(tail60_code, "tail60_check.py")
        rep_tail60 = check_script(p_tail60, analyze_audio=True)
        self.assertTrue(rep_tail60["ok"], rep_tail60)
        self.assertEqual(rep_tail60["tracks"][0]["timeline_seconds"], 60.0)
        self.assertGreater(rep_tail60["tracks"][0]["duration_seconds"], 62.0)
        self.assertEqual(
            [w for w in rep_tail60["warnings"] if "loud plateau" in w],
            [],
            f"60.0s timeline with 2.5s tail must not trigger loud plateau: {rep_tail60['warnings']}",
        )
        self.assertEqual(
            check_mix_health_advisories(
                {
                    "peak": 0.5,
                    "rms_db": -12.0,
                    "timeline_seconds": 60.0,
                    "duration_seconds": 62.5,
                    "climax_headroom_db": 1.5,
                    "_loud_plateau_ratio": 0.8,
                }
            ),
            [],
        )

        # 5. Multi-movement script: balanced track + boxy track keep per-track warnings isolated
        multi_code = (
            "from monochord import *\n"
            "with run_track('mov1_boxy.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    play('G3', synth='saw', cutoff=350, res=0.2, sustain=0.5, release=0.1, amp=0.3)\n"
            "    play('D4', synth='saw', cutoff=350, res=0.2, sustain=0.5, release=0.1, amp=0.3)\n"
            "    sleep(0.5)\n"
            "with run_track('mov2_bal.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    play('C3', synth='saw', cutoff=5000, sustain=0.5, release=0.1, amp=0.3)\n"
            "    play('E5', synth='saw', cutoff=9000, sustain=0.5, release=0.1, amp=0.25)\n"
            "    sleep(0.5)\n"
        )
        p_multi = self.script(multi_code, "multi_check.py")
        rep_multi = check_script(p_multi, analyze_audio=True)
        self.assertTrue(rep_multi["ok"], rep_multi)
        self.assertEqual(len(rep_multi["tracks"]), 2)
        t0_boxy = [w for w in rep_multi["tracks"][0]["warnings"] if "boxy / muffled mix profile" in w]
        t1_boxy = [w for w in rep_multi["tracks"][1]["warnings"] if "boxy / muffled mix profile" in w]
        top_boxy = [w for w in rep_multi["warnings"] if "boxy / muffled mix profile" in w]
        self.assertEqual(len(t0_boxy), 1, rep_multi["tracks"][0]["warnings"])
        self.assertEqual(t1_boxy, [], rep_multi["tracks"][1]["warnings"])
        self.assertEqual(len(top_boxy), 1, rep_multi["warnings"])

        # 6. Balanced mix with dynamic arc has zero mix-health advisories (and short steady renders <= 60s do not trigger loud plateau)
        balanced_code = (
            "from monochord import *\n"
            "with run_track('balanced.wav', play_after=False):\n"
            "    use_bpm(60)\n"
            "    play('C3', synth='saw', cutoff=5000, sustain=1.5, release=0.1, amp=0.3)\n"
            "    play('E5', synth='saw', cutoff=9000, sustain=1.5, release=0.1, amp=0.25)\n"
            "    sleep(1.5)\n"
        )
        p_bal = self.script(balanced_code, "balanced_check.py")
        rep_bal = check_script(p_bal, analyze_audio=True)
        self.assertTrue(rep_bal["ok"], rep_bal)
        health_warns = [
            w
            for w in rep_bal["warnings"]
            if any(k in w for k in ("boxy / muffled mix profile", "loud plateau", "phase cancellation risk"))
        ]
        self.assertEqual(health_warns, [], rep_bal["warnings"])

    def test_boxy_muffled_single_voice_piano_masters_and_levers(self):
        from monochord.loudness import check_mix_health_advisories, empty_spectrum_db

        # 1. Single-voice tracks must NOT trigger boxy / muffled warning:
        # 1a. A single default sine note (bunkbed repro)
        p_one_sine = self.script(
            "from monochord import *\n"
            "with run_track('one_sine.wav', play_after=False):\n"
            "    play('C4')\n"
            "    sleep(1.0)\n",
            "one_sine_check.py",
        )
        rep_one_sine = check_script(p_one_sine, analyze_audio=True)
        self.assertTrue(rep_one_sine["ok"], rep_one_sine)
        self.assertEqual(
            [w for w in rep_one_sine["warnings"] if "boxy / muffled mix profile" in w],
            [],
            rep_one_sine["warnings"],
        )

        # 1b. A bare tom sample and sequential pitched tom hits across threads (steppe tom_pitch repro)
        p_tom = self.script(
            "from monochord import *\n"
            "with run_track('tom_pitch.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    for i, p in enumerate([0, -6, 6, 12, -12]):\n"
            "        @in_thread(name=f'tom_{p}')\n"
            "        def t(p=p):\n"
            "            sleep(2 * i)\n"
            "            sample('tom', pitch=p, amp=0.4)\n"
            "    sleep(10)\n",
            "tom_pitch_check.py",
        )
        rep_tom = check_script(p_tom, analyze_audio=True)
        self.assertTrue(rep_tom["ok"], rep_tom)
        self.assertEqual(
            [w for w in rep_tom["warnings"] if "boxy / muffled mix profile" in w],
            [],
            rep_tom["warnings"],
        )

        # 1c. A monophonic melody line whose release tails overlap (max_gate_polyphony == 1)
        p_mono_mel = self.script(
            "from monochord import *\n"
            "with run_track('mono_mel.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    for n in [60, 62, 64, 65]:\n"
            "        play(n, synth='saw', cutoff=350, res=0.2, sustain=0.5, release=0.4, amp=0.3)\n"
            "        sleep(0.5)\n",
            "mono_mel_check.py",
        )
        rep_mono_mel = check_script(p_mono_mel, analyze_audio=True)
        self.assertTrue(rep_mono_mel["ok"], rep_mono_mel)
        self.assertEqual(
            [w for w in rep_mono_mel["warnings"] if "boxy / muffled mix profile" in w],
            [],
            rep_mono_mel["warnings"],
        )

        # 1d. Pure sine test tones across two threads with no cutoff/eq (steppe cresc_thread repro)
        p_two_sines = self.script(
            "from monochord import *\n"
            "with run_track('two_sines.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    @in_thread(name='before')\n"
            "    def before():\n"
            "        play('C4', synth='sine', sustain=0.5, release=0.2, amp=0.4)\n"
            "        sleep(0.5)\n"
            "    @in_thread(name='inside')\n"
            "    def inside():\n"
            "        play('C5', synth='sine', sustain=0.5, release=0.2, amp=0.4)\n"
            "        sleep(0.5)\n"
            "    sleep(0.5)\n",
            "two_sines_check.py",
        )
        rep_two_sines = check_script(p_two_sines, analyze_audio=True)
        self.assertTrue(rep_two_sines["ok"], rep_two_sines)
        self.assertEqual(
            [w for w in rep_two_sines["warnings"] if "boxy / muffled mix profile" in w],
            [],
            rep_two_sines["warnings"],
        )

        # 2. Five commercial piano reference masters (FEEDBACK_0.11.0_COMPARE_MIX.md §3.2):
        # Measured 6-band values from `monochord compare --mix`:
        piano_masters = {
            "freire_decca_chopin_op9_no1": {
                "sub_20_60": -27.7,
                "bass_60_250": -4.6,
                "low_mid_250_800": -3.9,
                "presence_800_4000": -6.1,
                "brilliance_4k_10k": -41.4,
                "air_10k_20k": -60.9,
            },
            "olafsson_dg_brahms_op116_no4": {
                "sub_20_60": -30.3,
                "bass_60_250": -4.8,
                "low_mid_250_800": -2.6,
                "presence_800_4000": -9.1,
                "brilliance_4k_10k": -44.6,
                "air_10k_20k": -56.2,
            },
            "lugansky_hm_rachmaninoff_op3_no2": {
                "sub_20_60": -30.3,
                "bass_60_250": -6.3,
                "low_mid_250_800": -2.1,
                "presence_800_4000": -8.2,
                "brilliance_4k_10k": -32.1,
                "air_10k_20k": -59.8,
            },
            "olafsson_dg_debussy_pour_le_piano": {
                "sub_20_60": -27.5,
                "bass_60_250": -6.7,
                "low_mid_250_800": -1.9,
                "presence_800_4000": -8.5,
                "brilliance_4k_10k": -32.4,
                "air_10k_20k": -60.7,
            },
            "schiff_ecm_1859_bluthner_brahms_op118_no6": {
                "sub_20_60": -32.5,
                "bass_60_250": -7.7,
                "low_mid_250_800": -1.8,
                "presence_800_4000": -7.9,
                "brilliance_4k_10k": -37.5,
                "air_10k_20k": -65.1,
            },
        }
        for name, spec_bands in piano_masters.items():
            # Exact measured bands
            self.assertEqual(
                check_mix_health_advisories({"peak": 0.85, "rms_db": -20.0, "spectrum_db": spec_bands}),
                [],
                f"Reference piano master {name} triggered advisory on exact bands",
            )
            # Even in an una corda passage where low_mid - presence > 10 dB, the reference master's
            # brilliance_4k_10k (-32.1 to -44.6 dB) must NOT trigger the boxy/muffled gate:
            una_corda_bands = {**spec_bands, "presence_800_4000": spec_bands["low_mid_250_800"] - 11.0}
            self.assertEqual(
                check_mix_health_advisories({"peak": 0.85, "rms_db": -20.0, "spectrum_db": una_corda_bands}),
                [],
                f"Reference piano master {name} brilliance ({spec_bands['brilliance_4k_10k']} dB) triggered boxy gate",
            )

        # Also check 2-innamorato.py's measured bands from FEEDBACK_0.11.0_COMPARE_MIX.md §3.2
        innamorato_bands = {
            "sub_20_60": -28.9,
            "bass_60_250": -8.0,
            "low_mid_250_800": -1.1,
            "presence_800_4000": -11.4,
            "brilliance_4k_10k": -37.8,
            "air_10k_20k": -62.9,
        }
        self.assertEqual(
            check_mix_health_advisories({"peak": 0.8, "rms_db": -20.4, "spectrum_db": innamorato_bands}),
            [],
        )

        # 3. Warning names ONLY levers present in the script:
        # 3a. Script with fx('eq') and NO cutoff/lpf -> names fx('eq', mid_gain=...) and high_shelf, NOT 'raise cutoff'
        p_eq_only = self.script(
            "from monochord import *\n"
            "with run_track('eq_boxy.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    with fx('eq', mid_gain=6.0, mid_freq=400, high_shelf=-12.0):\n"
            "        play('G3', synth='tri', sustain=0.5, release=0.1, amp=0.3)\n"
            "        play('D4', synth='sine', sustain=0.5, release=0.1, amp=0.3)\n"
            "        sleep(0.5)\n",
            "eq_boxy_check.py",
        )
        rep_eq = check_script(p_eq_only, analyze_audio=True)
        self.assertTrue(rep_eq["ok"], rep_eq)
        eq_warns = [w for w in rep_eq["warnings"] if "boxy / muffled mix profile" in w]
        self.assertEqual(len(eq_warns), 1, rep_eq["warnings"])
        self.assertIn("fx('eq', mid_gain=...)", eq_warns[0])
        self.assertIn("high_shelf", eq_warns[0])
        self.assertNotIn("raise cutoff", eq_warns[0])

        # 3b. Script with both fx('eq') and cutoff -> names both
        p_both = self.script(
            "from monochord import *\n"
            "with run_track('both_boxy.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    with fx('eq', mid_gain=3.0, mid_freq=400):\n"
            "        play('G3', synth='saw', cutoff=350, res=0.2, sustain=0.5, release=0.1, amp=0.3)\n"
            "        play('D4', synth='saw', cutoff=350, res=0.2, sustain=0.5, release=0.1, amp=0.3)\n"
            "        sleep(0.5)\n",
            "both_boxy_check.py",
        )
        rep_both = check_script(p_both, analyze_audio=True)
        self.assertTrue(rep_both["ok"], rep_both)
        both_warns = [w for w in rep_both["warnings"] if "boxy / muffled mix profile" in w]
        self.assertEqual(len(both_warns), 1, rep_both["warnings"])
        self.assertIn("fx('eq', mid_gain=...)", both_warns[0])
        self.assertIn("raise cutoff", both_warns[0])
        self.assertIn("high_shelf", both_warns[0])

        # 3c. Multi-voice boxy script with neither fx('eq') nor cutoff -> names amp, NOT 'raise cutoff' or fx('eq')
        p_no_filter = self.script(
            "from monochord import *\n"
            "with run_track('nofilter_boxy.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    play('G3', synth='tri', sustain=0.5, release=0.1, amp=0.35)\n"
            "    play('D4', synth='sine', sustain=0.5, release=0.1, amp=0.35)\n"
            "    sleep(0.5)\n",
            "nofilter_boxy_check.py",
        )
        rep_nf = check_script(p_no_filter, analyze_audio=True)
        self.assertTrue(rep_nf["ok"], rep_nf)
        nf_warns = [w for w in rep_nf["warnings"] if "boxy / muffled mix profile" in w]
        self.assertEqual(len(nf_warns), 1, rep_nf["warnings"])
        self.assertIn("amp", nf_warns[0])
        self.assertNotIn("raise cutoff", nf_warns[0])
        self.assertNotIn("fx('eq'", nf_warns[0])

    def test_dynamic_arc_fixture_and_api_units(self):
        import numpy as np
        from monochord.loudness import analyze_audio, check_mix_health_advisories

        spec = build_api_spec(compact=False)
        units = spec["units"]
        self.assertIn("loudness_range_lu", units)
        self.assertIn("climax_headroom_db", units)
        self.assertNotIn("dynamic_range_db", units)

        fs = 8000
        s1 = np.sin(2.0 * np.pi * 997.0 * (np.arange(fs, dtype=np.float64) / fs))
        # 1. Short steady render (10s <= 60s): climax_headroom_db == 0.0 dB and plateau_ratio == 1.0,
        # but duration <= 60s so it must NOT trigger "loud plateau".
        sig_short_steady = 0.2 * np.tile(s1, 10)
        stats_short = analyze_audio([sig_short_steady, sig_short_steady], fs, lufs=True)
        self.assertLessEqual(stats_short["climax_headroom_db"], 0.2)
        self.assertEqual(
            [w for w in check_mix_health_advisories(stats_short) if "loud plateau" in w],
            [],
            f"Short steady piece (10s <= 60s) must not trigger loud plateau: {check_mix_health_advisories(stats_short)}",
        )

        # 2. Dynamic arc before: 54s body at -22 LUFS (amp ~ 0.0794 at 997 Hz), 10s climax at -13.8 LUFS (+8.2 dB -> amp ~ 0.204)
        # Total duration = 64s (> 60s). Median short-term LUFS is at the body level, so climax_headroom_db ~= 8.2 dB.
        s54 = np.tile(s1, 54)
        s10 = np.tile(s1, 10)
        amp_body_before = 0.0794328
        amp_climax = amp_body_before * (10.0 ** (8.2 / 20.0))
        sig_before = np.concatenate([
            amp_body_before * s54,
            amp_climax * s10,
        ])
        stats_before = analyze_audio([sig_before, sig_before], fs, lufs=True)
        self.assertAlmostEqual(stats_before["climax_headroom_db"], 8.2, delta=0.3)
        self.assertNotIn("dynamic_range_db", stats_before)
        adv_before = check_mix_health_advisories(stats_before)
        self.assertFalse(
            any("loud plateau" in w for w in adv_before),
            f"Before fixture (8.2 dB climax headroom) should not trigger loud plateau: {adv_before}",
        )

        # 3. Dynamic arc after: non-climax sections scaled up by 1.35–1.55x so body sits only 2.2 dB below climax
        # climax_headroom_db drops from 8.2 dB -> 2.2 dB on a 64s piece -> must flip the "loud plateau" advisory!
        amp_body_after = amp_climax * (10.0 ** (-2.2 / 20.0))
        sig_after = np.concatenate([
            amp_body_after * s54,
            amp_climax * s10,
        ])
        stats_after = analyze_audio([sig_after, sig_after], fs, lufs=True)
        self.assertAlmostEqual(stats_after["climax_headroom_db"], 2.2, delta=0.3)
        self.assertNotIn("dynamic_range_db", stats_after)
        adv_after = check_mix_health_advisories(stats_after)
        plateau_warns = [w for w in adv_after if "loud plateau" in w]
        self.assertEqual(
            len(plateau_warns),
            1,
            f"After fixture (2.2 dB climax headroom) must trigger loud plateau: {adv_after}",
        )
        self.assertIn("2.2 dB", plateau_warns[0])

        # 4. Long piece (> 60s) with climax_headroom_db >= 3.0 dB (~6.0 dB) but > 40% of active time within 1 dB of max:
        # 36s at -20 LUFS (amp 0.1) + 28s at -14 LUFS (amp 0.2) = 64s (> 60s).
        # Median is in the -20 LUFS half so climax_headroom_db ~= 6.0 dB (>= 3.0), while ~44% of windows sit at -14 LUFS (> 40%).
        sig_high_plateau = np.concatenate([
            0.1 * np.tile(s1, 36),
            0.2 * np.tile(s1, 28),
        ])
        stats_hp = analyze_audio([sig_high_plateau, sig_high_plateau], fs, lufs=True)
        self.assertGreaterEqual(stats_hp["climax_headroom_db"], 5.5)
        adv_hp = check_mix_health_advisories(stats_hp)
        hp_warns = [w for w in adv_hp if "loud plateau" in w]
        self.assertEqual(
            len(hp_warns),
            1,
            f"Long piece with >40% active time within 1 dB of max must trigger loud plateau: {adv_hp}",
        )
        self.assertIn("within 1.0 dB of max_short_term_lufs (> 40%)", hp_warns[0])

    def test_loud_plateau_mentions_compressor_and_gates_bus_hint(self):
        from monochord.loudness import check_mix_health_advisories
        from monochord.render import render_script

        base = {
            "peak": 0.6,
            "rms_db": -14.0,
            "timeline_seconds": 64.0,
            "climax_headroom_db": 1.2,
            "_loud_plateau_ratio": 0.65,
        }

        # (a) Heavy compressor (GR max >= 6.0 dB) + buses present
        adv_comp_bus = check_mix_health_advisories(
            {
                **base,
                "gain_reduction_db": {"max": 11.1, "mean": 6.5},
                "buses": {"b": {"peak": 0.6, "rms_db": -14.0}},
            }
        )
        self.assertEqual(len(adv_comp_bus), 1, adv_comp_bus)
        self.assertIn("loud plateau", adv_comp_bus[0])
        self.assertIn("fx('compressor')", adv_comp_bus[0])
        self.assertIn("threshold_db", adv_comp_bus[0])
        self.assertIn("ratio", adv_comp_bus[0])
        self.assertIn("bus(amp=...)", adv_comp_bus[0])
        self.assertIn("dynamics()/crescendo()/decrescendo()", adv_comp_bus[0])

        # (b) Heavy compressor (exact 6.0 dB threshold) + NO buses
        adv_comp_nobus = check_mix_health_advisories(
            {
                **base,
                "gain_reduction_db": {"max": 6.0, "mean": 3.0},
                "buses": {},
            }
        )
        self.assertEqual(len(adv_comp_nobus), 1, adv_comp_nobus)
        self.assertIn("fx('compressor')", adv_comp_nobus[0])
        self.assertIn("threshold_db", adv_comp_nobus[0])
        self.assertIn("ratio", adv_comp_nobus[0])
        self.assertNotIn("bus(amp=...)", adv_comp_nobus[0])
        self.assertIn("dynamics()/crescendo()/decrescendo()", adv_comp_nobus[0])

        # (c) Light/no compressor (< 6.0 dB) + buses present
        for gr_max in (0.0, 5.9):
            adv_nocomp_bus = check_mix_health_advisories(
                {
                    **base,
                    "gain_reduction_db": {"max": gr_max, "mean": gr_max * 0.5},
                    "buses": {"b": {"peak": 0.6, "rms_db": -14.0}},
                }
            )
            self.assertEqual(len(adv_nocomp_bus), 1, adv_nocomp_bus)
            self.assertNotIn("fx('compressor')", adv_nocomp_bus[0])
            self.assertIn("bus(amp=...)", adv_nocomp_bus[0])
            self.assertIn("dynamics()/crescendo()/decrescendo()", adv_nocomp_bus[0])

        # (d) No compressor + NO buses
        adv_nocomp_nobus = check_mix_health_advisories(
            {
                **base,
                "gain_reduction_db": {"max": 0.0, "mean": 0.0},
                "buses": {},
            }
        )
        self.assertEqual(len(adv_nocomp_nobus), 1, adv_nocomp_nobus)
        self.assertNotIn("fx('compressor')", adv_nocomp_nobus[0])
        self.assertNotIn("bus(amp=...)", adv_nocomp_nobus[0])
        self.assertIn("dynamics()/crescendo()/decrescendo()", adv_nocomp_nobus[0])

        # (e) Fallback to per-bus gain_reduction_db when track-level max is None / non-finite
        for bad_track_gr in ({"max": None, "mean": None}, {"max": float("nan"), "mean": 0.0}):
            adv_fallback = check_mix_health_advisories(
                {
                    **base,
                    "gain_reduction_db": bad_track_gr,
                    "buses": {"b": {"gain_reduction_db": {"max": 8.4, "mean": 4.2}}},
                }
            )
            self.assertEqual(len(adv_fallback), 1, adv_fallback)
            self.assertIn("fx('compressor')", adv_fallback[0])
            self.assertIn("8.4 dB", adv_fallback[0])
            self.assertIn("bus(amp=...)", adv_fallback[0])

        # End-to-end check --audio and render parity on compressed plateau repro
        comp_wav = os.path.join(self.tmp.name, "comp_plateau.wav")
        comp_code = (
            "from monochord import *\n"
            f"with run_track({comp_wav!r}, play_after=False):\n"
            "    use_bpm(60)\n"
            "    with bus('b', fx=fx('compressor', threshold_db=-24, ratio=6.0, makeup_db=6.0)):\n"
            "        play('C4', synth='sine', sustain=3.5, release=0.1, amp=0.5)\n"
            "        sleep(57.5)\n"
            "        play('C4', synth='sine', sustain=3.5, release=0.1, amp=0.5)\n"
            "        sleep(3.5)\n"
        )
        p_comp = self.script(comp_code, "comp_plateau.py")
        c_rep = check_script(p_comp, analyze_audio=True)
        r_rep = render_script(p_comp, output=comp_wav, lufs=False)
        for rep in (c_rep, r_rep):
            self.assertTrue(rep["ok"], rep)
            self.assertGreaterEqual(rep["tracks"][0]["gain_reduction_db"]["max"], 6.0)
            p_warns = [w for w in rep["warnings"] if "loud plateau" in w]
            self.assertEqual(len(p_warns), 1, rep["warnings"])
            self.assertIn("fx('compressor')", p_warns[0])
            self.assertIn("threshold_db", p_warns[0])
            self.assertIn("ratio", p_warns[0])
            self.assertIn("bus(amp=...)", p_warns[0])

    def test_run_track_length_bars_overrun_warns(self):
        # 1. Meter-aware length=bars(10) with inner use_time_signature(10, 8) resolves to 50 beats (30s) -> no warning
        sec_ok_code = (
            "from monochord import *\n"
            "with run_track('repro.wav', play_after=False, length=bars(10), tail='keep'):\n"
            "    use_time_signature(10, 8)\n"
            "    use_bpm(100)\n"
            "    with section('main', bars=10):\n"
            "        play('C4', sustain=1.0, amp=0.3)\n"
            "        sleep(bars(10))\n"
        )
        p_sec = self.script(sec_ok_code, "length_sec_ok.py")
        rep_sec = check_script(p_sec, analyze_audio=False)
        self.assertTrue(rep_sec["ok"], rep_sec)
        self.assertEqual(rep_sec["warnings"], [], rep_sec["warnings"])
        self.assertAlmostEqual(rep_sec["tracks"][0]["timeline_seconds"], 30.0, places=3)

        # 2. Notes matching length=bars(10) in 10/8 without explicit section() -> no warning
        note_ok_code = (
            "from monochord import *\n"
            "with run_track('repro_note.wav', play_after=False, length=bars(10), tail='keep'):\n"
            "    use_time_signature(10, 8)\n"
            "    use_bpm(100)\n"
            "    for _ in range(10):\n"
            "        play('C4', sustain=bars(1), amp=0.3)\n"
            "        sleep(bars(1))\n"
        )
        p_note = self.script(note_ok_code, "length_note_ok.py")
        rep_note = check_script(p_note, analyze_audio=False)
        self.assertTrue(rep_note["ok"], rep_note)
        self.assertEqual(rep_note["warnings"], [], rep_note["warnings"])
        self.assertAlmostEqual(rep_note["tracks"][0]["timeline_seconds"], 30.0, places=3)

        # 3. Note inside a section genuinely overrunning length=bars(8) (40 beats = 24s) warns cleanly without blaming 4/4
        note_in_sec_code = (
            "from monochord import *\n"
            "with run_track('repro_in_sec.wav', play_after=False, length=bars(8), tail='keep'):\n"
            "    use_time_signature(10, 8)\n"
            "    use_bpm(100)\n"
            "    with section('coda', bars=8):\n"
            "        play('C4', sustain=bars(10), amp=0.3)\n"
            "        sleep(bars(8))\n"
        )
        p_in_sec = self.script(note_in_sec_code, "length_note_in_sec.py")
        rep_in_sec = check_script(p_in_sec, analyze_audio=False)
        self.assertTrue(rep_in_sec["ok"], rep_in_sec)
        in_sec_warns = [w for w in rep_in_sec["warnings"] if "after run_track(length=40)" in w]
        self.assertEqual(len(in_sec_warns), 1, rep_in_sec["warnings"])
        self.assertIn("coda", in_sec_warns[0])
        self.assertIn("30s", in_sec_warns[0])
        self.assertIn("24s", in_sec_warns[0])
        self.assertNotIn("before `run_track`", in_sec_warns[0])

        # 4. Exact boundary with release tail (tail='keep') and use_time_signature before run_track (legacy) still does not warn
        ok_code = (
            "from monochord import *\n"
            "use_time_signature(10, 8)\n"
            "with run_track('repro_ok.wav', play_after=False, length=bars(10), tail='keep'):\n"
            "    use_bpm(100)\n"
            "    with section('main', bars=10):\n"
            "        play('C4', sustain=48.0, release=4.0, amp=0.3)\n"
            "        sleep(bars(10))\n"
        )
        p_ok = self.script(ok_code, "length_ok.py")
        rep_ok = check_script(p_ok, analyze_audio=False)
        self.assertTrue(rep_ok["ok"], rep_ok)
        self.assertEqual(rep_ok["warnings"], [], rep_ok["warnings"])
        self.assertEqual(rep_ok["tracks"][0]["timeline_seconds"], 30.0)
        self.assertEqual(rep_ok["tracks"][0]["sections"][0]["end_beat"], 50.0)
        self.assertEqual(rep_ok["tracks"][0]["sections"][0]["end_seconds"], 30.0)

        # 5. Plain numeric length in beats warns on overrun without mentioning bars()
        beats_len_code = (
            "from monochord import *\n"
            "with run_track('render/c1.wav', play_after=False, length=4):\n"
            "    use_time_signature(7, 8)\n"
            "    play(60, sustain=8, release=1, amp=0.3); sleep(4)\n"
        )
        p_beats = self.script(beats_len_code, "length_beats_overrun.py")
        rep_beats = check_script(p_beats, analyze_audio=False)
        self.assertTrue(rep_beats["ok"], rep_beats)
        beats_warns = [w for w in rep_beats["warnings"] if "after run_track(length=4)" in w]
        self.assertEqual(len(beats_warns), 1, rep_beats["warnings"])
        self.assertNotIn("bars()", beats_warns[0])

        # 5b. Plain numeric length with section overrun also omits bars()
        beats_sec_code = (
            "from monochord import *\n"
            "with run_track('render/c2.wav', play_after=False, length=4):\n"
            "    use_time_signature(7, 8)\n"
            "    with section('verse', beats=8):\n"
            "        play(60, sustain=1, amp=0.3); sleep(8)\n"
        )
        p_beats_sec = self.script(beats_sec_code, "length_beats_sec_overrun.py")
        rep_beats_sec = check_script(p_beats_sec, analyze_audio=False)
        self.assertTrue(rep_beats_sec["ok"], rep_beats_sec)
        beats_sec_warns = [w for w in rep_beats_sec["warnings"] if "after run_track(length=4)" in w]
        self.assertEqual(len(beats_sec_warns), 1, rep_beats_sec["warnings"])
        self.assertNotIn("bars()", beats_sec_warns[0])

        # 5c. 7/8 script with length=bars(1) resolves to 3.5 beats and warns cleanly on 8-beat note overrun
        bars_len_code = (
            "from monochord import *\n"
            "with run_track('render/c3.wav', play_after=False, length=bars(1)):\n"
            "    use_time_signature(7, 8)\n"
            "    play(60, sustain=8, release=1, amp=0.3); sleep(4)\n"
        )
        p_bars_len = self.script(bars_len_code, "length_bars1_overrun.py")
        rep_bars_len = check_script(p_bars_len, analyze_audio=False)
        self.assertTrue(rep_bars_len["ok"], rep_bars_len)
        bars_len_warns = [w for w in rep_bars_len["warnings"] if "after run_track(length=3.5)" in w]
        self.assertEqual(len(bars_len_warns), 1, rep_bars_len["warnings"])
        self.assertNotIn("before `run_track`", bars_len_warns[0])

        # 6. run_track(length=bars(N)) with inner use_time_signature(2, 4) / (3, 4) / (6, 8)
        #    resolves to the inner meter in both check and render with zero warnings.
        from monochord.render import render_script

        for meter_label, ts_args, n_bars, bpm_val, exp_end_s in [
            ("2_4", "2, 4", 4, 120, 4.0),
            ("3_4", "3, 4", 4, 120, 6.0),
            ("6_8", "6, 8", 4, 120, 6.0),
        ]:
            with self.subTest(meter=meter_label, placement="inner"):
                inner_code = (
                    "from monochord import *\n"
                    f"with run_track('render/inner_{meter_label}.wav', play_after=False, length=bars({n_bars})):\n"
                    f"    use_bpm({bpm_val}); use_time_signature({ts_args})\n"
                    f"    for _ in range({n_bars}):\n"
                    "        play('C4', amp=0.3, sustain=0.5, release=0.25)\n"
                    "        sleep(bars(1))\n"
                )
                p_in = self.script(inner_code, f"length_inner_{meter_label}.py")
                c_in = check_script(p_in, analyze_audio=False)
                r_in = render_script(p_in, lufs=False, no_backup=True, no_midi=True)
                self.assertEqual(c_in["warnings"], [], c_in["warnings"])
                self.assertEqual(r_in["warnings"], [], r_in["warnings"])
                self.assertAlmostEqual(c_in["tracks"][0]["timeline_seconds"], exp_end_s, places=2)
                self.assertAlmostEqual(r_in["tracks"][0]["duration_seconds"], exp_end_s, places=2)

            with self.subTest(meter=meter_label, placement="outer"):
                outer_code = (
                    "from monochord import *\n"
                    f"use_time_signature({ts_args})\n"
                    f"with run_track('render/outer_{meter_label}.wav', play_after=False, length=bars({n_bars})):\n"
                    f"    use_bpm({bpm_val})\n"
                    f"    with section('all', bars={n_bars}):\n"
                    "        play('C4', amp=0.3, sustain=0.5, release=0.25)\n"
                )
                p_out = self.script(outer_code, f"length_outer_{meter_label}.py")
                c_out = check_script(p_out, analyze_audio=False)
                r_out = render_script(p_out, lufs=False, no_backup=True, no_midi=True)
                self.assertEqual(c_out["warnings"], [], c_out["warnings"])
                self.assertEqual(r_out["warnings"], [], r_out["warnings"])
                self.assertAlmostEqual(r_out["tracks"][0]["duration_seconds"], exp_end_s, places=2)

    def test_sample_rate_validation_in_check(self):
        # Quickfix 1 repro: sample("tom", rate=0) must fail in check with valid range
        repro_code = (
            "from monochord import *\n"
            "with run_track('render/song.wav', play_after=False):\n"
            "    sample('tom', rate=0); sleep(1)\n"
        )
        rep = check_script(self.script(repro_code, "rate_zero.py"))
        self.assertFalse(rep["ok"], rep)
        err = rep["errors"][0]
        self.assertEqual(err["type"], "ValueError")
        self.assertIn("0", err["message"])
        self.assertIn("[-10.0, -0.1]", err["message"])
        self.assertIn("[0.1, 10.0]", err["message"])

        for name, expr in [
            ("rate_too_small", "sample('tom', rate=0.05)"),
            ("rate_too_negative", "sample('tom', rate=-20)"),
            ("rate_nan", "sample('tom', rate=float('nan'))"),
            ("rate_inf", "sample('tom', rate=float('inf'))"),
            ("sample_duration_zero", "sample_duration('tom', rate=0)"),
        ]:
            with self.subTest(case=name):
                r = check_script(
                    self.script(
                        "from monochord import *\n"
                        "with run_track('render/song.wav', play_after=False):\n"
                        f"    {expr}\n",
                        f"{name}.py",
                    )
                )
                self.assertFalse(r["ok"], r)
                self.assertEqual(r["errors"][0]["type"], "ValueError")
                self.assertIn("[-10.0, -0.1]", r["errors"][0]["message"])
                self.assertIn("[0.1, 10.0]", r["errors"][0]["message"])

        # Documented reverse rate=-1 passes check and audio check
        rev_path = self.script(
            "from monochord import *\n"
            "with run_track('render/song.wav', play_after=False):\n"
            "    sample('tom', rate=-1); sleep(1)\n",
            "rate_reverse.py",
        )
        rep_rev = check_script(rev_path, analyze_audio=True)
        self.assertTrue(rep_rev["ok"], rep_rev)

    def test_sample_start_finish_validation_in_check(self):
        # Quickfix 2 repro: sample("kick", start=2, finish=4) and sample_duration("kick", start=2, finish=4)
        for name, expr, bad_param, bad_val in [
            ("repro_sample", "sample('kick', start=2, finish=4)", "start", "2"),
            ("repro_duration", "sample_duration('kick', start=2, finish=4)", "start", "2"),
            ("finish_gt_one", "sample('kick', start=0.2, finish=4)", "finish", "4"),
            ("start_negative", "sample('kick', start=-0.5, finish=0.8)", "start", "-0.5"),
            ("finish_negative", "sample('kick', start=0.0, finish=-0.2)", "finish", "-0.2"),
            ("start_nan", "sample('kick', start=float('nan'))", "start", "nan"),
            ("finish_inf", "sample('kick', finish=float('inf'))", "finish", "inf"),
        ]:
            with self.subTest(case=name):
                rep = check_script(
                    self.script(
                        "from monochord import *\n"
                        "with run_track('render/song.wav', play_after=False):\n"
                        f"    {expr}; sleep(1)\n",
                        f"{name}.py",
                    )
                )
                self.assertFalse(rep["ok"], rep)
                err = rep["errors"][0]
                self.assertEqual(err["type"], "ValueError")
                self.assertIn(bad_param, err["message"])
                self.assertIn(bad_val, err["message"])
                self.assertIn("[0.0, 1.0]", err["message"])
                self.assertIn("fraction of the file", err["message"])

        # Valid forward and reverse [start, finish] windows pass check and audio check
        ok_path = self.script(
            "from monochord import *\n"
            "with run_track('render/song.wav', play_after=False):\n"
            "    sample('kick', start=0.1, finish=0.8)\n"
            "    sample('kick', start=0.8, finish=0.1)\n"
            "    sleep(sample_duration('kick', start=0.1, finish=0.8))\n",
            "bounds_ok.py",
        )
        rep_ok = check_script(ok_path, analyze_audio=True)
        self.assertTrue(rep_ok["ok"], rep_ok)

    def test_bare_tempo_map_warns_in_check(self):
        # 1. Bare tempo_map([...]) inside run_track warns
        bare_in_path = self.script(
            "from monochord import *\n"
            "with run_track('render/song.wav', play_after=False):\n"
            "    tempo_map([(0, 60), (8, 120)])\n"
            "    play(60)\n"
            "    sleep(1)\n",
            "bare_tempo_map_in.py",
        )
        rep_in = check_script(bare_in_path)
        self.assertTrue(rep_in["ok"], rep_in)
        in_warns = [w for w in rep_in["warnings"] if "tempo_map" in w and "never entered" in w]
        self.assertEqual(len(in_warns), 1, rep_in["warnings"])
        self.assertIn("with tempo_map", in_warns[0])

        # 2. Bare tempo_map([...]) before run_track warns
        bare_pre_path = self.script(
            "from monochord import *\n"
            "tempo_map([(0, 60), (8, 120)])\n"
            "with run_track('render/song.wav', play_after=False):\n"
            "    play(60)\n"
            "    sleep(1)\n",
            "bare_tempo_map_pre.py",
        )
        rep_pre = check_script(bare_pre_path)
        self.assertTrue(rep_pre["ok"], rep_pre)
        pre_warns = [w for w in rep_pre["warnings"] if "tempo_map" in w and "never entered" in w]
        self.assertEqual(len(pre_warns), 1, rep_pre["warnings"])
        self.assertIn("with tempo_map", pre_warns[0])

        # 3. Bare tempo_map([...]) in top-level script without run_track warns
        bare_top_path = self.script(
            "from monochord import *\n"
            "tempo_map([(0, 60), (8, 120)])\n"
            "play(60)\n"
            "sleep(1)\n",
            "bare_tempo_map_top.py",
        )
        rep_top = check_script(bare_top_path)
        self.assertTrue(rep_top["ok"], rep_top)
        top_warns = [w for w in rep_top["warnings"] if "tempo_map" in w and "never entered" in w]
        self.assertEqual(len(top_warns), 1, rep_top["warnings"])

        # 4. with tempo_map([...]): and @tempo_map([...]) (when called) do NOT warn
        ok_path = self.script(
            "from monochord import *\n"
            "@tempo_map([(0, 80), (4, 120)])\n"
            "def intro():\n"
            "    play(60)\n"
            "    sleep(1)\n"
            "with run_track('render/song.wav', play_after=False):\n"
            "    intro()\n"
            "    with tempo_map([(0, 60), (8, 120)]):\n"
            "        play(62)\n"
            "        sleep(1)\n",
            "entered_tempo_map_ok.py",
        )
        rep_ok = check_script(ok_path)
        self.assertTrue(rep_ok["ok"], rep_ok)
        ok_warns = [w for w in rep_ok["warnings"] if "tempo_map" in w]
        self.assertEqual(ok_warns, [], rep_ok["warnings"])

        # 5. Quickfix 19: tempo_map(curve='smooth') matches 'cosine' and invalid curve error lists 'smooth'
        smooth_path = self.script(
            "from monochord import *\n"
            "with run_track('render/x.wav', play_after=False):\n"
            "    with tempo_map([(0, 132), (8, 72)], curve='smooth'):\n"
            "        play('C4'); sleep(8)\n",
            "curve_smooth.py",
        )
        cosine_path = self.script(
            "from monochord import *\n"
            "with run_track('render/x.wav', play_after=False):\n"
            "    with tempo_map([(0, 132), (8, 72)], curve='cosine'):\n"
            "        play('C4'); sleep(8)\n",
            "curve_cosine.py",
        )
        rep_smooth = check_script(smooth_path)
        rep_cosine = check_script(cosine_path)
        self.assertTrue(rep_smooth["ok"], rep_smooth)
        self.assertEqual(
            rep_smooth["tracks"][0]["timeline_seconds"],
            rep_cosine["tracks"][0]["timeline_seconds"],
        )
        banana_path = self.script(
            "from monochord import *\n"
            "with run_track('render/x.wav', play_after=False):\n"
            "    with tempo_map([(0, 132), (8, 72)], curve='banana'):\n"
            "        play('C4'); sleep(8)\n",
            "curve_banana.py",
        )
        rep_banana = check_script(banana_path)
        self.assertFalse(rep_banana["ok"])
        self.assertEqual(rep_banana["errors"][0]["type"], "ValueError")
        self.assertIn("'smooth'", rep_banana["errors"][0]["message"])

    def test_quickfix_11_validation_in_check(self):
        # 1. fx("vowel", vowel="zz") and breakpoint list on fx("vowel")
        for name, v_expr, bad_str in [
            ("vowel_fx_unknown", "'zz'", "'zz'"),
            ("vowel_fx_list", "[(0, 'a'), (2, 'i')]", "[(0, 'a'), (2, 'i')]"),
        ]:
            with self.subTest(case=name):
                rep = check_script(
                    self.script(
                        "from monochord import *\n"
                        "with run_track('render/song.wav', play_after=False):\n"
                        f"    with fx('vowel', vowel={v_expr}):\n"
                        "        play('C3', synth='saw', sustain=0.5, release=0.2)\n",
                        f"{name}.py",
                    )
                )
                self.assertFalse(rep["ok"], rep)
                err = rep["errors"][0]
                self.assertEqual(err["type"], "ValueError")
                self.assertIn(bad_str, err["message"])
                self.assertIn("['a', 'e', 'i', 'o', 'u']", err["message"])

        # 2. play(..., synth="formant", vowel=[(0,"a"),(1,"o")], target_vowel="i") conflicts
        rep_conflict = check_script(
            self.script(
                "from monochord import *\n"
                "with run_track('render/song.wav', play_after=False):\n"
                "    play('A3', synth='formant', vowel=[(0, 'a'), (1, 'o')], target_vowel='i')\n",
                "vowel_conflict.py",
            )
        )
        self.assertFalse(rep_conflict["ok"], rep_conflict)
        err_c = rep_conflict["errors"][0]
        self.assertEqual(err_c["type"], "ValueError")
        self.assertIn("target_vowel", err_c["message"])
        self.assertIn("vowel", err_c["message"])

        # 3. play_tuplet(notes, 2, legato="xyz" | 50 | -1) and Voice.play
        for name, call_expr, bad_str in [
            ("tuplet_str", "play_tuplet([60, 62, 64], 2, legato='xyz')", "'xyz'"),
            ("tuplet_high", "play_tuplet([60, 62, 64], 2, legato=50)", "50"),
            ("tuplet_neg", "play_tuplet([60, 62, 64], 2, legato=-1)", "-1"),
            ("tuplet_zero", "play_tuplet([60, 62, 64], 2, legato=0)", "0"),
            ("tuplet_bool", "play_tuplet([60, 62, 64], 2, legato=True)", "True"),
            ("tuplet_list", "play_tuplet([60, 62, 64], 2, legato=[0.5, 1.0])", "[0.5, 1.0]"),
            ("voice_str", "Voice('v').play('C4', dur=1.0, legato='xyz')", "'xyz'"),
            ("voice_high", "Voice('v').play('C4', dur=1.0, legato=50)", "50"),
            ("voice_neg", "Voice('v').play('C4', dur=1.0, legato=-1)", "-1"),
        ]:
            with self.subTest(case=name):
                rep_l = check_script(
                    self.script(
                        "from monochord import *\n"
                        "from monochord.theory import play_tuplet\n"
                        "with run_track('render/song.wav', play_after=False):\n"
                        f"    {call_expr}\n",
                        f"{name}.py",
                    )
                )
                self.assertFalse(rep_l["ok"], rep_l)
                err_l = rep_l["errors"][0]
                self.assertEqual(err_l["type"], "ValueError")
                self.assertIn("legato", err_l["message"])
                self.assertIn(bad_str, err_l["message"])
                self.assertIn("(0.0, 1.0]", err_l["message"])
                self.assertIn("'staccato'", err_l["message"])
                self.assertIn("'tenuto'", err_l["message"])

        # 4. register_scale("major", [0, 1, 2]) and register_scale("weird", [0, 2.5, 13, -1])
        for name, reg_expr, expected_substr in [
            ("builtin_major", "register_scale('major', [0, 1, 2])", "major"),
            ("builtin_hirajoshi", "register_scale('hirajoshi', [0, 2, 3, 7, 8])", "hirajoshi"),
            ("non_ascending", "register_scale('weird', [0, 2.5, 13, -1])", "ascending"),
            ("duplicate_step", "register_scale('dup_sc', [0, 2, 2, 5, 7])", "ascending"),
            ("not_starting_at_zero", "register_scale('no_zero', [2, 4, 7, 9])", "0"),
            ("empty_intervals", "register_scale('empty_sc', [])", "empty"),
            ("single_zero", "register_scale('single_sc', [0])", "at least 2"),
            ("bool_interval", "register_scale('bool_sc', [0, True, 5])", "True"),
        ]:
            with self.subTest(case=name):
                rep_s = check_script(
                    self.script(
                        "from monochord import *\n"
                        "from monochord.theory import register_scale\n"
                        f"{reg_expr}\n"
                        "with run_track('render/song.wav', play_after=False):\n"
                        "    play(60); sleep(1)\n",
                        f"{name}.py",
                    )
                )
                self.assertFalse(rep_s["ok"], rep_s)
                err_s = rep_s["errors"][0]
                self.assertEqual(err_s["type"], "ValueError")
                self.assertIn(expected_substr, err_s["message"])

    def test_quickfix_15_report_and_hint_fixes(self):
        # 1. NameError hints for Sonic Pi names: note, live_loop, with_fx, play_pattern_timed
        for name, stmt, expected_hint_substr in [
            ("note", "x = note('C4')", "note_to_midi"),
            ("live_loop", "live_loop('drums')", "@in_thread"),
            ("with_fx", "with with_fx('reverb'):\n        play('C4')", "with fx("),
            ("play_pattern_timed", "play_pattern_timed(['C4', 'E4'], [0.5, 0.5])", "Voice("),
        ]:
            with self.subTest(sonic_pi_name=name):
                rep = check_script(
                    self.script(
                        "from monochord import *\n"
                        "with run_track('render/song.wav', play_after=False):\n"
                        f"    {stmt}\n",
                        f"hint_{name}.py",
                    )
                )
                self.assertFalse(rep["ok"], rep)
                err = rep["errors"][0]
                self.assertEqual(err["type"], "NameError")
                self.assertIn(expected_hint_substr, err["message"])

        # 2. groove(0, ...) error message states open interval (0.0, 1.0) / (0, 100) and how to omit ratio
        rep_g = check_script(
            self.script(
                "from monochord import *\n"
                "with run_track('render/song.wav', play_after=False):\n"
                "    with groove(0, jitter=0.03):\n"
                "        play('C4')\n",
                "groove_zero.py",
            )
        )
        self.assertFalse(rep_g["ok"], rep_g)
        err_g = rep_g["errors"][0]
        self.assertEqual(err_g["type"], "ValueError")
        self.assertIn("(0.0, 1.0)", err_g["message"])
        self.assertIn("(0, 100)", err_g["message"])
        self.assertIn("omit ratio for jitter only", err_g["message"])
        self.assertNotIn("percentage 0 to 100", err_g["message"])

        # 3. use_random_seed(1931) at top level before run_track sets tracks[0].seed to 1931 in check
        rep_seed = check_script(
            self.script(
                "from monochord import *\n"
                "use_random_seed(1931)\n"
                "with run_track('render/song.wav', play_after=False):\n"
                "    play(choose([60, 64, 67]), release=0.05)\n",
                "seed_top.py",
            )
        )
        self.assertTrue(rep_seed["ok"], rep_seed)
        self.assertEqual(rep_seed["tracks"][0]["seed"], 1931)

    def test_quickfix_16_no_sections_emits_empty_list_and_thread_stem_lufs(self):
        # A script with no section() emits tracks[].sections == [] in both check and check --audio,
        # and populates lufs on threads and stems under check --audio
        path = self.script(
            "from monochord import *\n"
            "with run_track('render/song.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    play('C4', amp=0.4, sustain=1.0, release=0.2)\n"
            "    sleep(1.2)\n",
            "no_sections.py",
        )
        rep_dry = check_script(path, analyze_audio=False)
        self.assertTrue(rep_dry["ok"], rep_dry)
        self.assertIn("sections", rep_dry["tracks"][0])
        self.assertEqual(rep_dry["tracks"][0]["sections"], [])
        self.assertIn("lufs", rep_dry["tracks"][0]["threads"][0])
        self.assertIsNone(rep_dry["tracks"][0]["threads"][0]["lufs"])

        rep_aud = check_script(path, analyze_audio=True)
        self.assertTrue(rep_aud["ok"], rep_aud)
        self.assertIn("sections", rep_aud["tracks"][0])
        self.assertEqual(rep_aud["tracks"][0]["sections"], [])
        self.assertIn("lufs", rep_aud["tracks"][0]["threads"][0])
        self.assertIsNotNone(rep_aud["tracks"][0]["threads"][0]["lufs"])
        self.assertLess(rep_aud["tracks"][0]["threads"][0]["lufs"], 0.0)
        self.assertIn("lufs", rep_aud["tracks"][0]["stems"][0])
        self.assertIsNotNone(rep_aud["tracks"][0]["stems"][0]["lufs"])
        self.assertLess(rep_aud["tracks"][0]["stems"][0]["lufs"], 0.0)

    def test_release_zero_and_tiny_report_micro_taper_duration(self):
        """Lead 2 (danzon p05_modal_extremes): release=0.0 and release=0.001 report 0.006s last_seconds, not 0.0s."""
        path = self.script(
            "from monochord import *\n"
            "BAR = (1.0, 2.756, 5.404, 8.933)\n"
            "with run_track('render/p05.wav', play_after=False):\n"
            "    use_bpm(60)\n"
            "    @in_thread(name='rel_zero')\n"
            "    def _rz():\n"
            "        play('C6', synth='modal', partials=(1, .45, .25, .1), ratios=BAR, release=0.0, amp=0.3)\n"
            "    @in_thread(name='rel_tiny')\n"
            "    def _rt():\n"
            "        play('C6', synth='modal', partials=(1, .45, .25, .1), ratios=BAR, release=0.001, amp=0.3)\n"
            "    with section('s', beats=1):\n"
            "        pass\n",
            "p05_rel_zero.py",
        )
        rep = check_script(path, analyze_audio=True)
        self.assertTrue(rep["ok"], rep)
        t0 = rep["tracks"][0]
        threads = {th["thread"]: th for th in t0["threads"]}
        self.assertEqual(threads["rel_zero"]["first_seconds"], 0.0)
        self.assertEqual(threads["rel_zero"]["last_seconds"], 0.006)
        self.assertGreater(threads["rel_zero"]["peak"], 0.1)
        self.assertEqual(threads["rel_tiny"]["first_seconds"], 0.0)
        self.assertEqual(threads["rel_tiny"]["last_seconds"], 0.006)
        self.assertAlmostEqual(threads["rel_zero"]["peak"], threads["rel_tiny"]["peak"], places=4)
        self.assertEqual(t0["sections"][0]["max_polyphony"], 2)

    def test_cli_json_overflow_rfc8259_track_warnings_and_cut_tail(self):
        import contextlib
        import io
        import json
        import math
        from monochord.api_spec import build_api_spec
        from monochord.cli import main as cli_main

        # 1. AudioOverflowError via CLI `check --audio --json` emits strict RFC 8259 JSON (no NaN / Infinity)
        overflow_path = self.script(
            "from monochord import *\n"
            "with run_track('render/ovf.wav', play_after=False):\n"
            "    play('A4', synth='sine', sustain=0.2, release=0.05, amp=250.0)\n"
            "    sleep(0.25)\n",
            "ovf_json.py",
        )
        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf):
            rc = cli_main(["check", overflow_path, "--audio", "--json"])
        self.assertEqual(rc, 1)

        def _reject_nonfinite(tok: str):
            raise ValueError(f"Non-RFC8259 token in JSON: {tok}")

        parsed = json.loads(out_buf.getvalue(), parse_constant=_reject_nonfinite)
        self.assertFalse(parsed["ok"])
        self.assertEqual(parsed["errors"][0]["type"], "AudioOverflowError")

        # 2. Track-level `warnings` parity on silence and limiter saturation + conservative gain reduction floor
        silent_path = self.script(
            "from monochord import *\n"
            "with run_track('render/sil.wav', play_after=False):\n"
            "    play('C4', synth='sine', sustain=0.2, release=0.05, amp=0.0)\n"
            "    sleep(0.25)\n",
            "sil_warn.py",
        )
        rep_sil = check_script(silent_path, analyze_audio=True)
        self.assertIn("renders as silence", rep_sil["tracks"][0]["warnings"])

        hot_path = self.script(
            "from monochord import *\n"
            "with run_track('render/hot.wav', play_after=False):\n"
            "    play('A4', synth='sine', attack=0.01, sustain=0.2, release=0.05, amp=1.5745)\n"
            "    sleep(0.25)\n",
            "hot_warn.py",
        )
        rep_hot = check_script(hot_path, analyze_audio=True)
        t_hot = rep_hot["tracks"][0]
        self.assertTrue(any("the limiter is saturating" in w for w in t_hot["warnings"]), t_hot["warnings"])
        pre_pk = t_hot["pre_limiter_peak"]
        sugg_db = t_hot["suggested_gain_reduction_db"]
        self.assertLessEqual(pre_pk * (10.0 ** (sugg_db / 20.0)), 1.0 + 1e-6)

        # 3. `tail="cut"` intentionally sustaining a note across the hard cut boundary does not warn
        cut_ok_path = self.script(
            "from monochord import *\n"
            "with run_track('render/cut_ok.wav', play_after=False, length=8.0, tail='cut'):\n"
            "    use_bpm(120)\n"
            "    @in_thread(name='brass')\n"
            "    def _brass():\n"
            "        sleep(4.0)\n"
            "        play('D4', synth='saw', attack=0.05, sustain=6.0, release=2.0, amp=0.2)\n"
            "        sleep(4.0)\n"
            "    with section('a', bars=1):\n"
            "        sleep(bars(1))\n"
            "    use_bpm(60)\n"
            "    with section('b', bars=1):\n"
            "        sleep(bars(1))\n",
            "cut_ok.py",
        )
        rep_cut = check_script(cut_ok_path)
        self.assertEqual(rep_cut["warnings"], [], rep_cut["warnings"])

        # 4. `flanger` `depth` unit in `monochord api` is `"seconds"`
        full_spec = build_api_spec(compact=False)
        flanger_item = next(f for f in full_spec["fx"] if f["name"] == "flanger")
        depth_p = next(p for p in flanger_item["params"] if p["name"] == "depth")
        self.assertEqual(depth_p["unit"], "seconds")

    def test_check_audio_windowed_cli_and_smoke(self):
        """Priority 4.1: `monochord check --audio --from-beat/--to-beat/--section` smoke & validation."""
        import contextlib

        proj_dir = os.path.join(self.tmp.name, "win_proj")
        os.makedirs(proj_dir, exist_ok=True)
        script_path = os.path.join(proj_dir, "song.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('render/out.wav', midi='render/out.mid', play_after=False):\n"
                "    use_bpm(120)\n"
                "    @in_thread(name='quiet_lead')\n"
                "    def _quiet():\n"
                "        play('A4', synth='sine', attack=0.01, sustain=1.6, release=0.05, amp=0.15)\n"
                "        sleep(2.0)\n"
                "    @in_thread(name='loud_bass')\n"
                "    def _loud():\n"
                "        sleep(4.0)\n"
                "        play('A2', synth='saw', cutoff=1200, attack=0.01, sustain=1.6, release=0.05, amp=0.65)\n"
                "        sleep(2.0)\n"
                "    with section('intro', beats=2.0):\n"
                "        sleep(2.0)\n"
                "    with section('rest', beats=2.0):\n"
                "        sleep(2.0)\n"
                "    with section('climax', beats=2.0):\n"
                "        sleep(2.0)\n"
            )

        def _reject_nonfinite(tok: str):
            raise ValueError(f"Non-RFC8259 token in JSON: {tok}")

        # 1. Windowed beat range via CLI `--audio --from-beat --to-beat --json` writes zero files
        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf):
            rc = cli_main(["check", script_path, "--audio", "--from-beat", "4", "--to-beat", "6", "--json"])
        self.assertEqual(rc, 0, out_buf.getvalue())
        rep_climax = json.loads(out_buf.getvalue(), parse_constant=_reject_nonfinite)
        self.assertTrue(rep_climax["ok"], rep_climax)
        t_climax = rep_climax["tracks"][0]
        self.assertEqual(t_climax["excerpt"]["from_beat"], 4.0)
        self.assertEqual(t_climax["excerpt"]["to_beat"], 6.0)
        self.assertAlmostEqual(t_climax["duration_seconds"], 1.0, places=2)
        for key in (
            "peak_db", "true_peak_db", "rms_db", "lufs", "spectrum_db",
            "stereo_correlation", "pre_limiter_peak", "crest_db",
            "distortion_db", "gain_reduction_db", "threads", "stems",
        ):
            self.assertIn(key, t_climax)
        self.assertIsNotNone(t_climax["peak_db"])
        self.assertIsNotNone(t_climax["lufs"])
        stems_by_src = {s["source"]: s for s in t_climax["stems"]}
        self.assertFalse(stems_by_src["loud_bass"]["silent"])
        self.assertTrue(stems_by_src["quiet_lead"]["silent"])
        # Zero files written (no render/, no stems/, no _backups/)
        self.assertEqual(os.listdir(proj_dir), ["song.py"])

        # 2. `--section` via CLI text output formats excerpt cleanly and isolates section audio
        rc_sec, txt_sec = self.run_cli("check", script_path, "--audio", "--section", "intro")
        self.assertEqual(rc_sec, 0, txt_sec)
        self.assertIn("[excerpt: section 'intro', beats 0-2, 0.00-1.00s]", txt_sec)
        rep_intro = check_script(script_path, analyze_audio=True, section="intro")
        self.assertTrue(rep_intro["ok"], rep_intro)
        t_intro = rep_intro["tracks"][0]
        self.assertEqual(t_intro["excerpt"]["section"], "intro")
        self.assertLess(t_intro["peak"], t_climax["peak"])
        self.assertEqual(os.listdir(proj_dir), ["song.py"])

        # 3. Pure-silence window (`rest`, beats 2..4) succeeds with strict RFC 8259 JSON
        sil_buf = io.StringIO()
        with contextlib.redirect_stdout(sil_buf):
            rc_sil = cli_main(["check", script_path, "--audio", "--section", "rest", "--json"])
        self.assertEqual(rc_sil, 0, sil_buf.getvalue())
        rep_sil = json.loads(sil_buf.getvalue(), parse_constant=_reject_nonfinite)
        self.assertTrue(rep_sil["ok"], rep_sil)
        self.assertEqual(rep_sil["tracks"][0]["peak"], 0.0)
        self.assertEqual(rep_sil["tracks"][0]["peak_db"], -120.0)
        self.assertIsNone(rep_sil["tracks"][0]["lufs"])

        # 4. Loud validation errors (without --audio, combining --section + beats, bad range, unknown section)
        with self.assertRaises(ValueError) as cm:
            check_script(script_path, analyze_audio=False, from_beat=0.0)
        self.assertIn("--audio", str(cm.exception))

        err_buf = io.StringIO()
        with contextlib.redirect_stdout(err_buf):
            rc_no_audio = cli_main(["check", script_path, "--from-beat", "2", "--json"])
        self.assertEqual(rc_no_audio, 1)
        err_json = json.loads(err_buf.getvalue(), parse_constant=_reject_nonfinite)
        self.assertFalse(err_json["ok"])
        self.assertIn("--audio", err_json["errors"][0]["message"])

        stderr_buf = io.StringIO()
        with contextlib.redirect_stderr(stderr_buf):
            rc_comb = cli_main(["check", script_path, "--audio", "--section", "intro", "--from-beat", "0"])
        self.assertEqual(rc_comb, 1)
        self.assertIn("--section", stderr_buf.getvalue())

        for bad_kwargs in (
            {"from_beat": -1.0},
            {"from_beat": float("nan")},
            {"to_beat": float("inf")},
            {"from_beat": 4.0, "to_beat": 4.0},
            {"from_beat": 6.0, "to_beat": 2.0},
            {"section": "intro", "to_beat": 2.0},
        ):
            with self.assertRaises(ValueError, msg=str(bad_kwargs)):
                check_script(script_path, analyze_audio=True, **bad_kwargs)

        rep_bad_sec = check_script(script_path, analyze_audio=True, section="nonexistent")
        self.assertFalse(rep_bad_sec["ok"])
        self.assertIn("unknown section 'nonexistent'", rep_bad_sec["errors"][0]["message"])
        self.assertIn("intro", rep_bad_sec["errors"][0]["message"])

        rep_oob = check_script(script_path, analyze_audio=True, from_beat=100.0, to_beat=104.0)
        self.assertFalse(rep_oob["ok"])
        self.assertEqual(rep_oob["errors"][0]["where"], "cli")

        # 5. Excerpt suppresses full-piece-only `loud plateau` advisory (`_is_excerpt=True`)
        flat_path = self.script(
            "from monochord import *\n"
            "with run_track('flat.wav', play_after=False):\n"
            "    use_bpm(60)\n"
            "    play_hz(1200, synth='sine', sustain=3.5, release=0.1, amp=0.3)\n"
            "    sleep(57.5)\n"
            "    play_hz(1200, synth='sine', sustain=3.5, release=0.5, amp=0.3)\n"
            "    sleep(3.5)\n",
            "flat_excerpt_check.py",
        )
        rep_flat_exc = check_script(flat_path, analyze_audio=True, from_beat=0.0, to_beat=61.0)
        self.assertTrue(rep_flat_exc["ok"], rep_flat_exc)
        self.assertFalse(
            any("loud plateau" in w for w in rep_flat_exc["warnings"]),
            rep_flat_exc["warnings"],
        )


class TestCheckAudioWindowed(CheckTestCase):
    """Priority 4.2: parity with `render`, tempo-map resolution, silence windows, and invalid args."""

    @staticmethod
    def _strict_json_loads(raw: str):
        def _reject_nonfinite(tok: str):
            raise ValueError(f"Non-RFC8259 token in JSON: {tok}")

        return json.loads(raw, parse_constant=_reject_nonfinite)

    @staticmethod
    def _run_cli_capture(*argv):
        import contextlib

        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            rc = cli_main(list(argv))
        return rc, out_buf.getvalue(), err_buf.getvalue()

    def _assert_track_parity(self, chk_t, rnd_t, *, check_stems: bool = False, msg: str = ""):
        ctx = f" [{msg}]" if msg else ""
        self.assertEqual(chk_t["channels"], rnd_t["channels"], f"channels mismatch{ctx}")
        self.assertAlmostEqual(
            chk_t["duration_seconds"], rnd_t["duration_seconds"], places=3, msg=f"duration_seconds{ctx}"
        )
        self.assertAlmostEqual(
            chk_t["timeline_seconds"], rnd_t["timeline_seconds"], places=3, msg=f"timeline_seconds{ctx}"
        )
        for key, places in (
            ("peak", 4),
            ("peak_db", 2),
            ("true_peak_db", 2),
            ("rms_db", 2),
            ("stereo_correlation", 3),
            ("stereo_correlation_low", 3),
            ("stereo_correlation_high", 3),
            ("lr_balance_db", 1),
            ("pre_limiter_peak", 4),
        ):
            self.assertAlmostEqual(chk_t[key], rnd_t[key], places=places, msg=f"{key}{ctx}")

        for opt_key, places in (("lufs", 2), ("peak_seconds", 3), ("peak_beat", 3)):
            if rnd_t[opt_key] is None:
                self.assertIsNone(chk_t[opt_key], f"{opt_key}{ctx}")
            else:
                self.assertIsNotNone(chk_t[opt_key], f"{opt_key}{ctx}")
                self.assertAlmostEqual(chk_t[opt_key], rnd_t[opt_key], places=places, msg=f"{opt_key}{ctx}")

        self.assertEqual(
            set(chk_t["spectrum_db"].keys()),
            set(rnd_t["spectrum_db"].keys()),
            f"spectrum_db keys{ctx}",
        )
        for band, val in rnd_t["spectrum_db"].items():
            self.assertAlmostEqual(
                chk_t["spectrum_db"][band], val, places=2, msg=f"spectrum_db[{band}]{ctx}"
            )

        for stat_key in ("gain_reduction_db", "distortion_db"):
            for sub in ("max", "mean"):
                self.assertAlmostEqual(
                    chk_t[stat_key][sub],
                    rnd_t[stat_key][sub],
                    places=2,
                    msg=f"{stat_key}.{sub}{ctx}",
                )

        # Per-thread levels
        chk_threads = {th["thread"]: th for th in chk_t["threads"]}
        rnd_threads = {th["thread"]: th for th in rnd_t["threads"]}
        self.assertEqual(set(chk_threads.keys()), set(rnd_threads.keys()), f"threads keys{ctx}")
        for th_name, r_th in rnd_threads.items():
            c_th = chk_threads[th_name]
            for key, places in (
                ("peak", 4),
                ("peak_db", 2),
                ("true_peak_db", 2),
                ("rms_db", 2),
                ("stereo_correlation", 3),
                ("lr_balance_db", 1),
            ):
                self.assertAlmostEqual(
                    c_th[key], r_th[key], places=places, msg=f"thread[{th_name}].{key}{ctx}"
                )
            if r_th["lufs"] is None:
                self.assertIsNone(c_th["lufs"], f"thread[{th_name}].lufs{ctx}")
            else:
                self.assertAlmostEqual(
                    c_th["lufs"], r_th["lufs"], places=2, msg=f"thread[{th_name}].lufs{ctx}"
                )

        # Per-bus levels & broadcast telemetry
        self.assertEqual(
            set(chk_t["buses"].keys()), set(rnd_t["buses"].keys()), f"buses keys{ctx}"
        )
        for b_name, r_bus in rnd_t["buses"].items():
            c_bus = chk_t["buses"][b_name]
            for key, places in (
                ("peak", 4),
                ("peak_db", 2),
                ("true_peak_db", 2),
                ("rms_db", 2),
                ("stereo_correlation", 3),
                ("stereo_correlation_low", 3),
                ("stereo_correlation_high", 3),
                ("lr_balance_db", 1),
            ):
                self.assertAlmostEqual(
                    c_bus[key], r_bus[key], places=places, msg=f"bus[{b_name}].{key}{ctx}"
                )
            if r_bus["lufs"] is None:
                self.assertIsNone(c_bus["lufs"], f"bus[{b_name}].lufs{ctx}")
            else:
                self.assertAlmostEqual(
                    c_bus["lufs"], r_bus["lufs"], places=2, msg=f"bus[{b_name}].lufs{ctx}"
                )
            self.assertEqual(
                set(c_bus["spectrum_db"].keys()),
                set(r_bus["spectrum_db"].keys()),
                f"bus[{b_name}].spectrum_db keys{ctx}",
            )
            for band, r_val in r_bus["spectrum_db"].items():
                self.assertAlmostEqual(
                    c_bus["spectrum_db"][band],
                    r_val,
                    places=2,
                    msg=f"bus[{b_name}].spectrum_db[{band}]{ctx}",
                )
            for stat_key in ("gain_reduction_db", "distortion_db"):
                for sub in ("max", "mean"):
                    self.assertAlmostEqual(
                        c_bus[stat_key][sub],
                        r_bus[stat_key][sub],
                        places=2,
                        msg=f"bus[{b_name}].{stat_key}.{sub}{ctx}",
                    )

        # Per-stem levels (when render_script wrote stems; 16-bit TPDF dither on stem WAVs can shift peak by ±1 LSB ≈ 1e-4)
        if check_stems:
            chk_stems = {s["source"]: s for s in chk_t["stems"]}
            rnd_stems = {s["source"]: s for s in rnd_t["stems"]}
            self.assertEqual(set(chk_stems.keys()), set(rnd_stems.keys()), f"stems keys{ctx}")
            for src, r_st in rnd_stems.items():
                c_st = chk_stems[src]
                self.assertEqual(c_st["silent"], r_st["silent"], f"stem[{src}].silent{ctx}")
                for key, places in (
                    ("peak", 3),
                    ("peak_db", 2),
                    ("true_peak_db", 2),
                    ("rms_db", 2),
                    ("stereo_correlation", 3),
                    ("lr_balance_db", 1),
                ):
                    self.assertAlmostEqual(
                        c_st[key], r_st[key], places=places, msg=f"stem[{src}].{key}{ctx}"
                    )
                if r_st["lufs"] is None:
                    self.assertIsNone(c_st["lufs"], f"stem[{src}].lufs{ctx}")
                else:
                    self.assertAlmostEqual(
                        c_st["lufs"], r_st["lufs"], places=2, msg=f"stem[{src}].lufs{ctx}"
                    )

    @staticmethod
    def _parity_script_body() -> str:
        return (
            "from monochord import *\n"
            "with run_track('render/song.wav', midi='render/song.mid', play_after=False, tail='cut'):\n"
            "    use_bpm(240)\n"
            "    @in_thread(name='chord_verb')\n"
            "    def _chord():\n"
            "        with bus('verb_send', fx=fx('reverb', room=0.8, mix=1.0), send=0.65):\n"
            "            play(['C4', 'G4'], synth='saw', cutoff=2400, attack=0.01, sustain=0.6, release=0.2, amp=0.35)\n"
            "        sleep(2.0)\n"
            "    @in_thread(name='comp_bass')\n"
            "    def _bass():\n"
            "        sleep(4.0)\n"
            "        with bus('bass_ins', fx=[fx('compressor', threshold_db=-24.0, ratio=4.0), fx('distortion', distort=0.35)]):\n"
            "            play('A2', synth='saw', cutoff=1400, attack=0.01, sustain=1.6, release=0.1, amp=0.55)\n"
            "            sleep(2.0)\n"
            "    with section('intro', beats=2.0):\n"
            "        sleep(2.0)\n"
            "    with section('tail_win', beats=2.0):\n"
            "        sleep(2.0)\n"
            "    with section('climax', beats=2.0):\n"
            "        sleep(2.0)\n"
        )

    def test_windowed_parity_api_windows_buses_and_preroll(self):
        """Python API parity across beat windows, open-ended bounds, --section, FX preroll bleed, and insert/send buses."""
        chk_proj = os.path.join(self.tmp.name, "parity_api_proj")
        os.makedirs(chk_proj, exist_ok=True)
        script_path = os.path.join(chk_proj, "song.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(self._parity_script_body())

        out_dir = os.path.join(self.tmp.name, "parity_api_renders")
        os.makedirs(out_dir, exist_ok=True)

        # At 240 BPM, 2 beats = 0.5s
        cases = [
            ("beat_window", {"from_beat": 4.0, "to_beat": 6.0}, {"from_beat": 4.0, "to_beat": 6.0, "from_seconds": 1.0, "to_seconds": 1.5}),
            ("open_from_only", {"from_beat": 2.0}, {"from_beat": 2.0, "from_seconds": 0.5}),
            ("open_to_only", {"to_beat": 4.0}, {"from_beat": 0.0, "to_beat": 4.0, "from_seconds": 0.0, "to_seconds": 1.0}),
            ("section_intro", {"section": "intro"}, {"section": "intro", "from_beat": 0.0, "to_beat": 2.0, "from_seconds": 0.0, "to_seconds": 0.5}),
            ("section_tail_bleed", {"section": "tail_win"}, {"section": "tail_win", "from_beat": 2.0, "to_beat": 4.0, "from_seconds": 0.5, "to_seconds": 1.0}),
        ]

        for label, kwargs, expected_exc in cases:
            with self.subTest(case=label):
                wav_out = os.path.join(out_dir, f"{label}.wav")
                stems_out = os.path.join(out_dir, f"stems_{label}")
                rep_chk = check_script(script_path, analyze_audio=True, **kwargs)
                rep_rnd = render_script(
                    script_path,
                    output=wav_out,
                    stems_dir=stems_out,
                    seed=0,
                    lufs=True,
                    no_backup=True,
                    no_midi=True,
                    **kwargs,
                )
                self.assertTrue(rep_chk["ok"], rep_chk)
                self.assertTrue(rep_rnd["ok"], rep_rnd)
                chk_t = rep_chk["tracks"][0]
                rnd_t = rep_rnd["tracks"][0]
                self._assert_track_parity(chk_t, rnd_t, check_stems=True, msg=label)
                self.assertIsNotNone(chk_t["lufs"], f"expected finite LUFS for {label}")

                exc = chk_t.get("excerpt")
                self.assertIsInstance(exc, dict, f"missing excerpt metadata for {label}")
                for ek, ev in expected_exc.items():
                    if isinstance(ev, float):
                        self.assertAlmostEqual(exc[ek], ev, places=3, msg=f"{label}.excerpt[{ek}]")
                    else:
                        self.assertEqual(exc[ek], ev, msg=f"{label}.excerpt[{ek}]")

                if label == "section_tail_bleed":
                    # No note starts inside beats 2..4, yet FX preroll captures the reverb tail identically
                    self.assertGreater(chk_t["peak"], 0.01)
                    self.assertGreater(chk_t["buses"]["verb_send"]["peak"], 0.005)
                if label == "beat_window":
                    # Insert bus compressor & distortion telemetry match render_script
                    self.assertGreater(chk_t["buses"]["bass_ins"]["gain_reduction_db"]["max"], 0.0)
                    self.assertGreater(chk_t["buses"]["bass_ins"]["distortion_db"]["max"], -120.0)

        # Zero files written inside the check project directory (no render/, stems/, _backups/, WAV, MIDI)
        self.assertEqual(os.listdir(chk_proj), ["song.py"])

    def test_windowed_parity_cli_json_and_zero_writes(self):
        """CLI `monochord check --audio --json` matches `monochord render --json` and writes zero files."""
        chk_proj = os.path.join(self.tmp.name, "parity_cli_proj")
        os.makedirs(chk_proj, exist_ok=True)
        script_path = os.path.join(chk_proj, "song.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(self._parity_script_body())

        out_dir = os.path.join(self.tmp.name, "parity_cli_renders")
        os.makedirs(out_dir, exist_ok=True)

        for label, cli_flags in (
            ("cli_beats", ["--from-beat", "4", "--to-beat", "6"]),
            ("cli_open_from", ["--from-beat", "2"]),
            ("cli_open_to", ["--to-beat", "4"]),
            ("cli_section", ["--section", "tail_win"]),
        ):
            with self.subTest(case=label):
                rc_c, out_c, err_c = self._run_cli_capture(
                    "check", script_path, "--audio", *cli_flags, "--json"
                )
                self.assertEqual(rc_c, 0, err_c or out_c)
                cli_chk = self._strict_json_loads(out_c)
                self.assertIsInstance(cli_chk["tracks"][0].get("excerpt"), dict)

                cli_wav = os.path.join(out_dir, f"{label}.wav")
                rc_r, out_r, err_r = self._run_cli_capture(
                    "render", script_path, "-o", cli_wav, *cli_flags, "--no-backup", "--no-midi", "--json"
                )
                self.assertEqual(rc_r, 0, err_r or out_r)
                cli_rnd = self._strict_json_loads(out_r)

                self._assert_track_parity(
                    cli_chk["tracks"][0], cli_rnd["tracks"][0], check_stems=False, msg=label
                )

        # Zero files written inside the check project directory
        self.assertEqual(os.listdir(chk_proj), ["song.py"])

    def test_windowed_parity_tail_modes_and_mono(self):
        """Parity for `run_track(..., length=..., tail='cut'|'fade')` and mono (`channels=1`, `lufs_note`)."""
        from monochord.loudness import MONO_LUFS_NOTE, MONO_LUFS_TEXT_SUFFIX

        out_dir = os.path.join(self.tmp.name, "tail_mono_renders")
        os.makedirs(out_dir, exist_ok=True)

        # 1. `tail='cut'` vs `tail='fade'` with sustaining note past length=4.0 (2.0s at 120 BPM)
        tail_peaks = {}
        for tail_mode in ("cut", "fade"):
            p = self.script(
                "from monochord import *\n"
                f"with run_track('render/tail_{tail_mode}.wav', length=4.0, tail={tail_mode!r}, play_after=False):\n"
                "    use_bpm(120)\n"
                "    play('A3', synth='saw', cutoff=2000, attack=0.01, sustain=8.0, release=2.0, amp=0.4)\n"
                "    sleep(4.0)\n",
                f"tail_{tail_mode}.py",
            )
            for win_label, kwargs in (
                ("bounded", {"from_beat": 2.0, "to_beat": 4.0}),
                ("open_end", {"from_beat": 2.0}),
            ):
                with self.subTest(tail=tail_mode, win=win_label):
                    rep_chk = check_script(p, analyze_audio=True, **kwargs)
                    rep_rnd = render_script(
                        p,
                        output=os.path.join(out_dir, f"{tail_mode}_{win_label}.wav"),
                        seed=0,
                        lufs=True,
                        no_backup=True,
                        **kwargs,
                    )
                    self.assertTrue(rep_chk["ok"], rep_chk)
                    self.assertTrue(rep_rnd["ok"], rep_rnd)
                    self._assert_track_parity(
                        rep_chk["tracks"][0], rep_rnd["tracks"][0], msg=f"{tail_mode}_{win_label}"
                    )
                    self.assertAlmostEqual(rep_chk["tracks"][0]["duration_seconds"], 1.0, places=3)
                    self.assertAlmostEqual(rep_chk["tracks"][0]["excerpt"]["to_seconds"], 2.0, places=3)
                    if win_label == "bounded":
                        tail_peaks[tail_mode] = rep_chk["tracks"][0]["rms_db"]

        # `tail='fade'` attenuates the tail relative to `tail='cut'`
        self.assertLess(tail_peaks["fade"], tail_peaks["cut"])

        # 2. Mono (`channels=1`): parity + `lufs_note` in JSON and mono LUFS suffix in text output
        mono_proj = os.path.join(self.tmp.name, "mono_chk_proj")
        os.makedirs(mono_proj, exist_ok=True)
        mono_script = os.path.join(mono_proj, "mono_song.py")
        with open(mono_script, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('render/mono.wav', channels=1, play_after=False):\n"
                "    use_bpm(120)\n"
                "    with section('a', beats=2.0):\n"
                "        play('C4', synth='sine', attack=0.01, sustain=1.6, release=0.05, amp=0.35)\n"
                "        sleep(2.0)\n"
                "    with section('b', beats=2.0):\n"
                "        play('G4', synth='saw', cutoff=2200, attack=0.01, sustain=1.6, release=0.05, amp=0.35)\n"
                "        sleep(2.0)\n"
            )
        rep_chk = check_script(mono_script, analyze_audio=True, from_beat=2.0, to_beat=4.0)
        rep_rnd = render_script(
            mono_script,
            output=os.path.join(out_dir, "mono.wav"),
            seed=0,
            lufs=True,
            no_backup=True,
            from_beat=2.0,
            to_beat=4.0,
        )
        self.assertTrue(rep_chk["ok"], rep_chk)
        self.assertTrue(rep_rnd["ok"], rep_rnd)
        chk_t = rep_chk["tracks"][0]
        rnd_t = rep_rnd["tracks"][0]
        self._assert_track_parity(chk_t, rnd_t, msg="mono")
        self.assertEqual(chk_t["channels"], 1)
        self.assertEqual(chk_t["lufs_note"], MONO_LUFS_NOTE)
        self.assertEqual(rnd_t["lufs_note"], MONO_LUFS_NOTE)
        rc_txt, txt_out, err_out = self._run_cli_capture(
            "check", mono_script, "--audio", "--from-beat", "2", "--to-beat", "4"
        )
        self.assertEqual(rc_txt, 0, err_out or txt_out)
        self.assertIn(MONO_LUFS_TEXT_SUFFIX, txt_out)
        self.assertEqual(os.listdir(mono_proj), ["mono_song.py"])

    def test_windowed_tempo_map_and_stepped_bpm_resolution(self):
        """Exact analytical beat-to-second resolution at piece start, mid-piece tempo_map (+ bus), and stepped BPM."""
        import math

        out_dir = os.path.join(self.tmp.name, "tempo_renders")
        os.makedirs(out_dir, exist_ok=True)

        # 1. Piece start (constant 180 BPM: 1 beat = 1/3 s)
        const_p = self.script(
            "from monochord import *\n"
            "with run_track('render/const180.wav', play_after=False):\n"
            "    use_bpm(180)\n"
            "    play('C4', synth='saw', cutoff=1800, sustain=3.6, release=0.1, amp=0.35)\n"
            "    sleep(4.0)\n",
            "const180.py",
        )
        rep_c = check_script(const_p, analyze_audio=True, from_beat=1.5, to_beat=3.5)
        rep_r = render_script(
            const_p,
            output=os.path.join(out_dir, "const180.wav"),
            seed=0,
            lufs=True,
            no_backup=True,
            from_beat=1.5,
            to_beat=3.5,
        )
        self.assertTrue(rep_c["ok"], rep_c)
        self.assertTrue(rep_r["ok"], rep_r)
        self._assert_track_parity(rep_c["tracks"][0], rep_r["tracks"][0], msg="const180")
        exc_c = rep_c["tracks"][0]["excerpt"]
        self.assertAlmostEqual(exc_c["from_seconds"], 0.5, places=4)
        self.assertAlmostEqual(exc_c["to_seconds"], 3.5 * (60.0 / 180.0), places=4)

        # 2. Mid-piece tempo_map (accelerando 240->480 + ritardando 480->240) with bus(fx=...) inside tempo_map
        # Analytical integrals for linear BPM(u): integral(60 / BPM(u)) du = (60*db / d_bpm) * ln(bpm1 / bpm0)
        t_b2 = 0.25  # beats 0..2 at 480 BPM
        t_b4 = t_b2 + 1.0 * math.log(360.0 / 240.0)  # midpoint of linear 240->480 over 4 beats
        t_b6 = t_b2 + 1.0 * math.log(480.0 / 240.0)  # end of accelerando
        t_b8 = t_b6 + 1.0 * math.log(480.0 / 360.0)  # midpoint of linear 480->240 over 4 beats
        t_b10 = t_b6 + 1.0 * math.log(480.0 / 240.0)  # end of ritardando

        tmap_p = self.script(
            "from monochord import *\n"
            "with run_track('render/tmap.wav', play_after=False):\n"
            "    use_bpm(480)\n"
            "    with section('lead_in', beats=2.0):\n"
            "        play('C4', synth='sine', sustain=1.5, release=0.1, amp=0.3)\n"
            "        sleep(2.0)\n"
            "    with tempo_map([(0, 240), (4, 480)], curve='linear'):\n"
            "        with bus('accel_bus', fx=fx('echo', phase=0.5, decay=1.0, mix=0.35)):\n"
            "            with section('accel', beats=4.0):\n"
            "                for n in ('C4', 'D4', 'E4', 'G4'):\n"
            "                    play(n, synth='saw', cutoff=2000, sustain=0.6, release=0.1, amp=0.3)\n"
            "                    sleep(1.0)\n"
            "    with tempo_map([(0, 480), (4, 240)], curve='linear'):\n"
            "        with bus('rit_bus', fx=fx('lpf', cutoff=1800)):\n"
            "            with section('rit', beats=4.0):\n"
            "                for n in ('G4', 'E4', 'D4', 'C4'):\n"
            "                    play(n, synth='tri', sustain=0.6, release=0.1, amp=0.35)\n"
            "                    sleep(1.0)\n",
            "mid_tempo_map.py",
        )

        tmap_cases = [
            ("accel_first_half", {"from_beat": 2.0, "to_beat": 4.0}, t_b2, t_b4),
            ("accel_second_half", {"from_beat": 4.0, "to_beat": 6.0}, t_b4, t_b6),
            ("rit_first_half", {"from_beat": 6.0, "to_beat": 8.0}, t_b6, t_b8),
            ("sec_accel", {"section": "accel"}, t_b2, t_b6),
            ("sec_rit", {"section": "rit"}, t_b6, t_b10),
        ]
        for label, kwargs, exp_s0, exp_s1 in tmap_cases:
            with self.subTest(case=label):
                rep_c = check_script(tmap_p, analyze_audio=True, **kwargs)
                rep_r = render_script(
                    tmap_p,
                    output=os.path.join(out_dir, f"tmap_{label}.wav"),
                    seed=0,
                    lufs=True,
                    no_backup=True,
                    no_midi=True,
                    **kwargs,
                )
                self.assertTrue(rep_c["ok"], rep_c)
                self.assertTrue(rep_r["ok"], rep_r)
                self._assert_track_parity(rep_c["tracks"][0], rep_r["tracks"][0], msg=f"tmap_{label}")
                exc = rep_c["tracks"][0]["excerpt"]
                self.assertAlmostEqual(exc["from_seconds"], exp_s0, places=3, msg=f"{label} from_seconds")
                self.assertAlmostEqual(exc["to_seconds"], exp_s1, places=3, msg=f"{label} to_seconds")

        # 3. Stepped `use_bpm` / `with_bpm` across multiple tempo regions
        # Beats 0..2 @ 480 BPM (0..0.25s), 2..4 @ 240 BPM via with_bpm (0.25..0.75s),
        # 4..6 @ 480 BPM restored (0.75..1.0s), 6..8 @ 320 BPM via use_bpm (1.0..1.375s)
        step_p = self.script(
            "from monochord import *\n"
            "with run_track('render/step_bpm.wav', play_after=False):\n"
            "    use_bpm(480)\n"
            "    play('C4', synth='sine', sustain=1.5, release=0.1, amp=0.3)\n"
            "    sleep(2.0)\n"
            "    with with_bpm(240):\n"
            "        play('E4', synth='saw', cutoff=2200, sustain=1.5, release=0.1, amp=0.35)\n"
            "        sleep(2.0)\n"
            "    play('G4', synth='tri', sustain=1.5, release=0.1, amp=0.35)\n"
            "    sleep(2.0)\n"
            "    use_bpm(320)\n"
            "    play('C5', synth='saw', cutoff=2500, sustain=1.5, release=0.1, amp=0.35)\n"
            "    sleep(2.0)\n",
            "step_bpm.py",
        )
        for label, fb, tb, exp_s0, exp_s1 in (
            ("straddle_480_240", 1.0, 3.0, 0.125, 0.5),
            ("inside_with_bpm_240", 2.0, 4.0, 0.25, 0.75),
            ("straddle_480_320", 5.0, 8.0, 0.875, 1.375),
        ):
            with self.subTest(case=label):
                rep_c = check_script(step_p, analyze_audio=True, from_beat=fb, to_beat=tb)
                rep_r = render_script(
                    step_p,
                    output=os.path.join(out_dir, f"step_{label}.wav"),
                    seed=0,
                    lufs=True,
                    no_backup=True,
                    no_midi=True,
                    from_beat=fb,
                    to_beat=tb,
                )
                self.assertTrue(rep_c["ok"], rep_c)
                self.assertTrue(rep_r["ok"], rep_r)
                self._assert_track_parity(rep_c["tracks"][0], rep_r["tracks"][0], msg=label)
                exc = rep_c["tracks"][0]["excerpt"]
                self.assertAlmostEqual(exc["from_seconds"], exp_s0, places=4)
                self.assertAlmostEqual(exc["to_seconds"], exp_s1, places=4)

    def test_windowed_silence_measurement_and_reverb_bleed_detection(self):
        """Pure digital silence window vs reverb-tail bleed window, strict RFC 8259 JSON, and stem isolation."""
        out_dir = os.path.join(self.tmp.name, "silence_renders")
        os.makedirs(out_dir, exist_ok=True)

        def _make_script(name: str, with_reverb: bool) -> str:
            if with_reverb:
                part_a = (
                    "        with fx('reverb', room=0.85, mix=0.7):\n"
                    "            play(['C4', 'G4'], synth='saw', cutoff=2600, attack=0.01, sustain=0.6, release=0.1, amp=0.4)\n"
                )
            else:
                part_a = (
                    "        play(['C4', 'G4'], synth='sine', attack=0.01, sustain=0.6, release=0.05, amp=0.4)\n"
                )
            return self.script(
                "from monochord import *\n"
                f"with run_track('render/{name}.wav', play_after=False):\n"
                "    use_bpm(120)\n"
                "    @in_thread(name='part_a')\n"
                "    def _a():\n"
                f"{part_a}"
                "        sleep(2.0)\n"
                "    @in_thread(name='part_b')\n"
                "    def _b():\n"
                "        sleep(4.0)\n"
                "        play('A3', synth='saw', cutoff=2200, attack=0.01, sustain=1.5, release=0.05, amp=0.45)\n"
                "        sleep(2.0)\n"
                "    with section('a', beats=2.0):\n"
                "        sleep(2.0)\n"
                "    with section('gap', beats=2.0):\n"
                "        sleep(2.0)\n"
                "    with section('b', beats=2.0):\n"
                "        sleep(2.0)\n",
                f"{name}.py",
            )

        dry_p = _make_script("dry_silence", with_reverb=False)
        wet_p = _make_script("wet_bleed", with_reverb=True)

        # 1. Pure digital silence window (`gap`, beats 2..4): API + CLI JSON + render parity
        rep_dry_chk = check_script(dry_p, analyze_audio=True, from_beat=2.0, to_beat=4.0)
        rep_dry_rnd = render_script(
            dry_p,
            output=os.path.join(out_dir, "dry_gap.wav"),
            stems_dir=os.path.join(out_dir, "dry_gap_stems"),
            seed=0,
            lufs=True,
            no_backup=True,
            from_beat=2.0,
            to_beat=4.0,
        )
        self.assertTrue(rep_dry_chk["ok"], rep_dry_chk)
        self.assertTrue(rep_dry_rnd["ok"], rep_dry_rnd)
        dry_t = rep_dry_chk["tracks"][0]
        self._assert_track_parity(dry_t, rep_dry_rnd["tracks"][0], check_stems=True, msg="dry_gap")
        self.assertEqual(dry_t["peak"], 0.0)
        self.assertEqual(dry_t["peak_db"], -120.0)
        self.assertEqual(dry_t["true_peak_db"], -120.0)
        self.assertEqual(dry_t["rms_db"], -120.0)
        self.assertIsNone(dry_t["lufs"])
        self.assertEqual(dry_t["pre_limiter_peak"], 0.0)
        self.assertIsNone(dry_t["peak_seconds"])
        self.assertIsNone(dry_t["peak_beat"])
        self.assertIn("renders as silence", dry_t["warnings"])
        # All stems silent in pure-silence gap
        gap_stems = {s["source"]: s for s in dry_t["stems"]}
        self.assertTrue(gap_stems["part_a"]["silent"])
        self.assertTrue(gap_stems["part_b"]["silent"])

        # CLI `--section gap --json` emits strict RFC 8259 JSON (no NaN/Infinity)
        rc_sil, out_sil, err_sil = self._run_cli_capture(
            "check", dry_p, "--audio", "--section", "gap", "--json"
        )
        self.assertEqual(rc_sil, 0, err_sil or out_sil)
        cli_sil = self._strict_json_loads(out_sil)
        self.assertTrue(cli_sil["ok"])
        self.assertEqual(cli_sil["tracks"][0]["peak"], 0.0)
        self.assertEqual(cli_sil["tracks"][0]["peak_db"], -120.0)
        self.assertIsNone(cli_sil["tracks"][0]["lufs"])

        # Active vs silent thread/stem differentiation in sections `a` and `b`
        rep_a = check_script(dry_p, analyze_audio=True, section="a")
        stems_a = {s["source"]: s for s in rep_a["tracks"][0]["stems"]}
        self.assertFalse(stems_a["part_a"]["silent"])
        self.assertTrue(stems_a["part_b"]["silent"])
        rep_b = check_script(dry_p, analyze_audio=True, section="b")
        stems_b = {s["source"]: s for s in rep_b["tracks"][0]["stems"]}
        self.assertTrue(stems_b["part_a"]["silent"])
        self.assertFalse(stems_b["part_b"]["silent"])

        # 2. Reverb-tail window vs dry-silence window comparison on the exact same beat window (beats 2..4)
        rep_wet_chk = check_script(wet_p, analyze_audio=True, from_beat=2.0, to_beat=4.0)
        rep_wet_rnd = render_script(
            wet_p,
            output=os.path.join(out_dir, "wet_gap.wav"),
            stems_dir=os.path.join(out_dir, "wet_gap_stems"),
            seed=0,
            lufs=True,
            no_backup=True,
            from_beat=2.0,
            to_beat=4.0,
        )
        self.assertTrue(rep_wet_chk["ok"], rep_wet_chk)
        self.assertTrue(rep_wet_rnd["ok"], rep_wet_rnd)
        wet_t = rep_wet_chk["tracks"][0]
        self._assert_track_parity(wet_t, rep_wet_rnd["tracks"][0], check_stems=True, msg="wet_gap")
        self.assertGreater(wet_t["peak"], 0.01)
        self.assertGreater(wet_t["peak_db"], dry_t["peak_db"] + 60.0)
        self.assertGreater(wet_t["rms_db"], dry_t["rms_db"] + 40.0)
        self.assertNotIn("renders as silence", wet_t["warnings"])
        wet_stems = {s["source"]: s for s in wet_t["stems"]}
        self.assertFalse(wet_stems["part_a"]["silent"])
        self.assertTrue(wet_stems["part_b"]["silent"])

    def test_windowed_invalid_args_and_boundary_handling(self):
        """Loud validation errors for all invalid flag/type/range combinations plus partial-overlap clamping."""
        p = self.script(
            "from monochord import *\n"
            "with run_track('render/valid.wav', length=4.0, tail='cut', play_after=False):\n"
            "    use_bpm(120)\n"
            "    with section('intro', beats=2.0):\n"
            "        play('C4', synth='sine', sustain=1.5, release=0.05, amp=0.3)\n"
            "        sleep(2.0)\n"
            "    with section('verse', beats=2.0):\n"
            "        play('G4', synth='saw', cutoff=2000, sustain=1.5, release=0.05, amp=0.35)\n"
            "        sleep(2.0)\n",
            "valid_bounds.py",
        )

        # 1. Window flags without `--audio` (Python API & CLI text + JSON, including `--audio --no-audio`)
        for kwargs, expected_flag in (
            ({"from_beat": 0.0}, "--from-beat"),
            ({"to_beat": 2.0}, "--to-beat"),
            ({"section": "intro"}, "--section"),
            ({"from_beat": 0.0, "to_beat": 2.0}, "--from-beat, --to-beat"),
        ):
            with self.subTest(no_audio_api=kwargs):
                with self.assertRaises(ValueError) as cm:
                    check_script(p, analyze_audio=False, **kwargs)
                self.assertIn(expected_flag, str(cm.exception))
                self.assertIn("--audio", str(cm.exception))

        for cli_args in (
            ["check", p, "--from-beat", "2"],
            ["check", p, "--to-beat", "4"],
            ["check", p, "--section", "intro"],
            ["check", p, "--audio", "--no-audio", "--from-beat", "2"],
        ):
            with self.subTest(no_audio_cli=cli_args):
                rc_t, _, err_t = self._run_cli_capture(*cli_args)
                self.assertEqual(rc_t, 1)
                self.assertIn("--audio", err_t)

                rc_j, out_j, _ = self._run_cli_capture(*cli_args, "--json")
                self.assertEqual(rc_j, 1)
                parsed = self._strict_json_loads(out_j)
                self.assertFalse(parsed["ok"])
                self.assertEqual(parsed["errors"][0]["type"], "ValueError")
                self.assertEqual(parsed["errors"][0]["where"], "cli")
                self.assertIn("--audio", parsed["errors"][0]["message"])

        # 2. Combining `--section` with `--from-beat` and/or `--to-beat`
        for combo in (
            {"section": "intro", "from_beat": 0.0},
            {"section": "intro", "to_beat": 2.0},
            {"section": "intro", "from_beat": 0.0, "to_beat": 2.0},
        ):
            with self.subTest(combo=combo):
                with self.assertRaises(ValueError) as cm:
                    check_script(p, analyze_audio=True, **combo)
                self.assertIn("--section", str(cm.exception))

        rc_comb, out_comb, _ = self._run_cli_capture(
            "check", p, "--audio", "--section", "intro", "--from-beat", "0", "--to-beat", "2", "--json"
        )
        self.assertEqual(rc_comb, 1)
        comb_json = self._strict_json_loads(out_comb)
        self.assertFalse(comb_json["ok"])
        self.assertEqual(comb_json["errors"][0]["where"], "cli")
        self.assertIn("--section", comb_json["errors"][0]["message"])

        # 3. Unknown `--section` lists valid sections; empty/whitespace/non-string section rejected
        rep_unk = check_script(p, analyze_audio=True, section="chorus")
        self.assertFalse(rep_unk["ok"])
        self.assertEqual(rep_unk["errors"][0]["where"], "cli")
        self.assertIn("unknown section 'chorus'", rep_unk["errors"][0]["message"])
        self.assertIn("intro", rep_unk["errors"][0]["message"])
        self.assertIn("verse", rep_unk["errors"][0]["message"])

        rc_unk, out_unk, _ = self._run_cli_capture(
            "check", p, "--audio", "--section", "chorus", "--json"
        )
        self.assertEqual(rc_unk, 1)
        unk_json = self._strict_json_loads(out_unk)
        self.assertFalse(unk_json["ok"])
        self.assertIn("intro", unk_json["errors"][0]["message"])
        self.assertIn("verse", unk_json["errors"][0]["message"])

        for bad_sec in ("", "   "):
            with self.assertRaises(ValueError):
                check_script(p, analyze_audio=True, section=bad_sec)
            rc_es, _, err_es = self._run_cli_capture("check", p, "--audio", "--section", bad_sec)
            self.assertEqual(rc_es, 1)
            self.assertIn("section", err_es)

        with self.assertRaises(TypeError):
            check_script(p, analyze_audio=True, section=123)  # type: ignore[arg-type]

        # 4. Invalid beat values (ValueError) and invalid types (TypeError)
        for bad_val_kwargs in (
            {"from_beat": -0.5},
            {"to_beat": -1.0},
            {"to_beat": 0.0},
            {"from_beat": 2.0, "to_beat": 2.0},
            {"from_beat": 4.0, "to_beat": 2.0},
            {"from_beat": float("nan")},
            {"from_beat": float("inf")},
            {"from_beat": float("-inf")},
            {"to_beat": float("nan")},
            {"to_beat": float("inf")},
            {"to_beat": float("-inf")},
        ):
            with self.subTest(bad_val=bad_val_kwargs):
                with self.assertRaises(ValueError):
                    check_script(p, analyze_audio=True, **bad_val_kwargs)

        for cli_bad in (
            ["check", p, "--audio", "--from-beat", "-1", "--json"],
            ["check", p, "--audio", "--to-beat", "0", "--json"],
            ["check", p, "--audio", "--from-beat", "4", "--to-beat", "2", "--json"],
            ["check", p, "--audio", "--from-beat", "nan", "--json"],
            ["check", p, "--audio", "--to-beat", "inf", "--json"],
        ):
            with self.subTest(cli_bad=cli_bad):
                rc_b, out_b, _ = self._run_cli_capture(*cli_bad)
                self.assertEqual(rc_b, 1)
                parsed_b = self._strict_json_loads(out_b)
                self.assertFalse(parsed_b["ok"])
                self.assertEqual(parsed_b["errors"][0]["where"], "cli")

        for bad_type_kwargs in (
            {"analyze_audio": True, "from_beat": True},
            {"analyze_audio": True, "from_beat": "2"},
            {"analyze_audio": True, "to_beat": False},
            {"analyze_audio": True, "to_beat": "4"},
            {"analyze_audio": 1, "from_beat": 0.0},
        ):
            with self.subTest(bad_type=bad_type_kwargs):
                with self.assertRaises(TypeError):
                    check_script(p, **bad_type_kwargs)

        # 5. Past track end / empty track / empty script -> loud `ok: False, where: "cli"` error
        for oob_kwargs in (
            {"from_beat": 20.0, "to_beat": 24.0},
            {"from_beat": 20.0},
        ):
            with self.subTest(oob=oob_kwargs):
                rep_oob = check_script(p, analyze_audio=True, **oob_kwargs)
                self.assertFalse(rep_oob["ok"])
                self.assertEqual(rep_oob["errors"][0]["type"], "ValueError")
                self.assertEqual(rep_oob["errors"][0]["where"], "cli")
                self.assertIn("past track end", rep_oob["errors"][0]["message"])

        # Section cut off past `run_track(..., length=..., tail='cut')`
        cut_sec_p = self.script(
            "from monochord import *\n"
            "with run_track('render/cutsec.wav', length=2.0, tail='cut', play_after=False):\n"
            "    use_bpm(120)\n"
            "    with section('kept', beats=2.0):\n"
            "        play('C4', sustain=1.0, release=0.05, amp=0.3)\n"
            "        sleep(2.0)\n"
            "    with section('trimmed', beats=2.0):\n"
            "        play('G4', sustain=1.0, release=0.05, amp=0.3)\n"
            "        sleep(2.0)\n",
            "cut_section.py",
        )
        rep_cut_sec = check_script(cut_sec_p, analyze_audio=True, section="trimmed")
        self.assertFalse(rep_cut_sec["ok"])
        self.assertEqual(rep_cut_sec["errors"][0]["where"], "cli")

        # Empty `run_track` block and script with no events/tracks at all
        empty_track_p = self.script(
            "from monochord import *\n"
            "with run_track('render/empty.wav', play_after=False):\n"
            "    pass\n",
            "empty_track.py",
        )
        rep_et = check_script(empty_track_p, analyze_audio=True, from_beat=0.0, to_beat=2.0)
        self.assertFalse(rep_et["ok"])
        self.assertEqual(rep_et["errors"][0]["where"], "cli")

        no_events_p = self.script("x = 42\n", "no_events.py")
        for kw in ({"from_beat": 0.0, "to_beat": 2.0}, {"section": "intro"}):
            with self.subTest(no_events=kw):
                rep_ne = check_script(no_events_p, analyze_audio=True, **kw)
                self.assertFalse(rep_ne["ok"])
                self.assertEqual(rep_ne["errors"][0]["where"], "cli")

        # 6. Partial overlap (`to_beat` past track end) clamps identically to `render_script`
        rep_part_chk = check_script(p, analyze_audio=True, from_beat=2.0, to_beat=10.0)
        rep_part_rnd = render_script(
            p,
            output=os.path.join(self.tmp.name, "partial_clamp.wav"),
            seed=0,
            lufs=True,
            no_backup=True,
            from_beat=2.0,
            to_beat=10.0,
        )
        self.assertTrue(rep_part_chk["ok"], rep_part_chk)
        self.assertTrue(rep_part_rnd["ok"], rep_part_rnd)
        self._assert_track_parity(rep_part_chk["tracks"][0], rep_part_rnd["tracks"][0], msg="partial_clamp")
        self.assertAlmostEqual(rep_part_chk["tracks"][0]["duration_seconds"], 1.0, places=3)
        self.assertAlmostEqual(rep_part_chk["tracks"][0]["excerpt"]["to_seconds"], 2.0, places=3)
        self.assertAlmostEqual(rep_part_chk["tracks"][0]["excerpt"]["to_beat"], 4.0, places=3)

    def test_windowed_excerpt_advisory_suppression_and_clipping_retention(self):
        """`loud plateau` fires on full check and is suppressed on excerpts, while clipping warnings stay active."""
        # 1. >60s flat track: full check emits `loud plateau`; beat-window and --section excerpts suppress it
        flat_p = self.script(
            "from monochord import *\n"
            "with run_track('render/flat61.wav', play_after=False):\n"
            "    use_bpm(60)\n"
            "    with section('full_span', beats=61.0):\n"
            "        play_hz(1200, synth='sine', sustain=3.5, release=0.1, amp=0.3)\n"
            "        sleep(57.5)\n"
            "        play_hz(1200, synth='sine', sustain=3.5, release=0.5, amp=0.3)\n"
            "        sleep(3.5)\n",
            "flat61_excerpt.py",
        )
        rep_full = check_script(flat_p, analyze_audio=True)
        self.assertTrue(rep_full["ok"], rep_full)
        self.assertTrue(
            any("loud plateau" in w for w in rep_full["warnings"]),
            f"Expected loud plateau on full check, got: {rep_full['warnings']}",
        )

        for label, kwargs in (
            ("beat_window", {"from_beat": 0.0, "to_beat": 61.0}),
            ("section_window", {"section": "full_span"}),
        ):
            with self.subTest(case=label):
                rep_exc = check_script(flat_p, analyze_audio=True, **kwargs)
                self.assertTrue(rep_exc["ok"], rep_exc)
                self.assertFalse(
                    any("loud plateau" in w for w in rep_exc["warnings"]),
                    f"loud plateau must be suppressed on {label}: {rep_exc['warnings']}",
                )

        # 2. Real clipping / limiter saturation warnings remain active inside excerpts
        hot_p = self.script(
            "from monochord import *\n"
            "with run_track('render/hot_exc.wav', play_after=False):\n"
            "    use_bpm(240)\n"
            "    with section('quiet', beats=2.0):\n"
            "        play('A4', synth='sine', attack=0.01, sustain=1.5, release=0.05, amp=0.2)\n"
            "        sleep(2.0)\n"
            "    with section('hot', beats=2.0):\n"
            "        play(['A3', 'E4', 'A4'], synth='saw', cutoff=3000, attack=0.01, sustain=1.5, release=0.05, amp=0.95)\n"
            "        sleep(2.0)\n",
            "hot_excerpt.py",
        )
        rep_quiet = check_script(hot_p, analyze_audio=True, section="quiet")
        self.assertTrue(rep_quiet["ok"], rep_quiet)
        self.assertLess(rep_quiet["tracks"][0]["pre_limiter_peak"], 0.5)
        self.assertFalse(
            any("limiter is saturating" in w for w in rep_quiet["warnings"]),
            rep_quiet["warnings"],
        )

        for label, kwargs in (
            ("hot_section", {"section": "hot"}),
            ("hot_beats", {"from_beat": 2.0, "to_beat": 4.0}),
        ):
            with self.subTest(case=label):
                rep_hot_chk = check_script(hot_p, analyze_audio=True, **kwargs)
                rep_hot_rnd = render_script(
                    hot_p,
                    output=os.path.join(self.tmp.name, f"{label}.wav"),
                    seed=0,
                    lufs=True,
                    no_backup=True,
                    **kwargs,
                )
                self.assertTrue(rep_hot_chk["ok"], rep_hot_chk)
                self.assertTrue(rep_hot_rnd["ok"], rep_hot_rnd)
                self._assert_track_parity(rep_hot_chk["tracks"][0], rep_hot_rnd["tracks"][0], msg=label)
                self.assertGreater(rep_hot_chk["tracks"][0]["pre_limiter_peak"], 1.0)
                self.assertLess(rep_hot_chk["tracks"][0]["suggested_gain_reduction_db"], 0.0)
                self.assertTrue(
                    any("limiter is saturating" in w for w in rep_hot_chk["warnings"]),
                    rep_hot_chk["warnings"],
                )
                self.assertTrue(
                    any("limiter is saturating" in w for w in rep_hot_chk["tracks"][0]["warnings"]),
                    rep_hot_chk["tracks"][0]["warnings"],
                )

    def test_silent_section_peak_time_and_beat_are_none(self):
        """Silent sections (pre_limiter_peak == 0.0) report peak_seconds=None and peak_beat=None."""
        from monochord.check import format_report
        from monochord.render import format_render_report

        # 1. Exact repro: audible section s1 [0..2], silent section s2_silent [2..4]
        repro_p = self.script(
            "from monochord import *\n"
            "with run_track('render/t.wav', play_after=False):\n"
            "    use_bpm(240)\n"
            "    with section('s1', beats=2):\n"
            "        play('A4', synth='sine', sustain=1.0, release=0.02, amp=0.5)\n"
            "        sleep(2.0)\n"
            "    with section('s2_silent', beats=2):\n"
            "        sleep(2.0)\n",
            "silent_sec_repro.py",
        )
        out_dir = os.path.join(self.tmp.name, "silent_sec_out")
        os.makedirs(out_dir, exist_ok=True)

        rep_chk = check_script(repro_p, analyze_audio=True)
        rep_rnd = render_script(
            repro_p,
            output=os.path.join(out_dir, "t.wav"),
            seed=0,
            lufs=True,
            no_backup=True,
            no_midi=True,
        )
        self.assertTrue(rep_chk["ok"], rep_chk)
        self.assertTrue(rep_rnd["ok"], rep_rnd)
        self._assert_track_parity(rep_chk["tracks"][0], rep_rnd["tracks"][0], msg="repro_full")

        for label, rep in (("check", rep_chk), ("render", rep_rnd)):
            secs = {s["name"]: s for s in rep["tracks"][0]["sections"]}
            s1 = secs["s1"]
            s2 = secs["s2_silent"]
            self.assertGreater(s1["pre_limiter_peak"], 0.0, label)
            self.assertIsNotNone(s1["peak_seconds"], label)
            self.assertIsNotNone(s1["peak_beat"], label)
            self.assertGreaterEqual(s1["peak_seconds"], 0.0, label)
            self.assertLessEqual(s1["peak_seconds"], 2.0, label)
            self.assertGreaterEqual(s1["peak_beat"], 0.0, label)
            self.assertLessEqual(s1["peak_beat"], 2.0, label)

            self.assertEqual(s2["pre_limiter_peak"], 0.0, label)
            self.assertIsNone(s2["peak_seconds"], f"{label} s2_silent.peak_seconds")
            self.assertIsNone(s2["peak_beat"], f"{label} s2_silent.peak_beat")
            self.assertIsNone(s2["lufs"], f"{label} s2_silent.lufs")

        # Human-readable formatters and CLI text/JSON outputs do not crash
        txt_chk = format_report(rep_chk)
        txt_rnd = format_render_report(rep_rnd)
        self.assertIn("section s2_silent:", txt_chk)
        self.assertIn("section s2_silent:", txt_rnd)

        rc_ct, out_ct, err_ct = self._run_cli_capture("check", repro_p, "--audio")
        self.assertEqual(rc_ct, 0, err_ct or out_ct)
        self.assertIn("section s2_silent:", out_ct)
        rc_cj, out_cj, err_cj = self._run_cli_capture("check", repro_p, "--audio", "--json")
        self.assertEqual(rc_cj, 0, err_cj or out_cj)
        cli_chk = self._strict_json_loads(out_cj)
        cli_s2 = {s["name"]: s for s in cli_chk["tracks"][0]["sections"]}["s2_silent"]
        self.assertIsNone(cli_s2["peak_seconds"])
        self.assertIsNone(cli_s2["peak_beat"])

        rc_rt, out_rt, err_rt = self._run_cli_capture(
            "render", repro_p, "-o", os.path.join(out_dir, "cli_t.wav"), "--no-backup", "--no-midi"
        )
        self.assertEqual(rc_rt, 0, err_rt or out_rt)
        self.assertIn("section s2_silent:", out_rt)

        # Windowed query via --section s2_silent and --from-beat/--to-beat
        for win_label, kwargs in (
            ("section_s2", {"section": "s2_silent"}),
            ("beats_2_4", {"from_beat": 2.0, "to_beat": 4.0}),
        ):
            with self.subTest(window=win_label):
                w_chk = check_script(repro_p, analyze_audio=True, **kwargs)
                w_rnd = render_script(
                    repro_p,
                    output=os.path.join(out_dir, f"{win_label}.wav"),
                    seed=0,
                    lufs=True,
                    no_backup=True,
                    no_midi=True,
                    **kwargs,
                )
                self.assertTrue(w_chk["ok"], w_chk)
                self.assertTrue(w_rnd["ok"], w_rnd)
                self._assert_track_parity(w_chk["tracks"][0], w_rnd["tracks"][0], msg=win_label)
                for lbl, wrep in (("check", w_chk), ("render", w_rnd)):
                    wt = wrep["tracks"][0]
                    self.assertEqual(wt["pre_limiter_peak"], 0.0, lbl)
                    self.assertIsNone(wt["peak_seconds"], f"{lbl} track.peak_seconds")
                    self.assertIsNone(wt["peak_beat"], f"{lbl} track.peak_beat")
                    wsecs = {s["name"]: s for s in wt["sections"]}
                    self.assertIsNone(wsecs["s2_silent"]["peak_seconds"], lbl)
                    self.assertIsNone(wsecs["s2_silent"]["peak_beat"], lbl)
                    self.assertIsNone(wsecs["s1"]["peak_seconds"], lbl)
                    self.assertIsNone(wsecs["s1"]["peak_beat"], lbl)

        # 2. Completely silent tracks: (a) total == 0 (no audio events, windowed check + render)
        #    and (b) total > 0 with amp=0.0 (both full check --audio and render)
        empty_p = self.script(
            "from monochord import *\n"
            "with run_track('render/empty.wav', play_after=False):\n"
            "    use_bpm(60)\n"
            "    with section('only_silent', beats=2):\n"
            "        sleep(2.0)\n",
            "silent_empty_track.py",
        )
        e_chk_win = check_script(empty_p, analyze_audio=True, section="only_silent")
        e_rnd = render_script(
            empty_p,
            output=os.path.join(out_dir, "empty.wav"),
            seed=0,
            lufs=True,
            no_backup=True,
            no_midi=True,
        )
        self.assertTrue(e_chk_win["ok"], e_chk_win)
        self.assertTrue(e_rnd["ok"], e_rnd)
        for lbl, erep in (("check_empty_win", e_chk_win), ("render_empty", e_rnd)):
            et = erep["tracks"][0]
            self.assertIsNone(et["peak_seconds"], lbl)
            self.assertIsNone(et["peak_beat"], lbl)
            esec = et["sections"][0]
            self.assertEqual(esec["pre_limiter_peak"], 0.0, lbl)
            self.assertIsNone(esec["peak_seconds"], lbl)
            self.assertIsNone(esec["peak_beat"], lbl)
        self.assertIn("section only_silent:", format_report(e_chk_win))
        self.assertIn("section only_silent:", format_render_report(e_rnd))

        amp0_p = self.script(
            "from monochord import *\n"
            "with run_track('render/amp0.wav', play_after=False):\n"
            "    use_bpm(60)\n"
            "    with section('only_amp0', beats=2):\n"
            "        play('A4', synth='sine', sustain=1.0, release=0.02, amp=0.0)\n"
            "        sleep(2.0)\n",
            "silent_amp0_track.py",
        )
        a0_chk = check_script(amp0_p, analyze_audio=True)
        a0_rnd = render_script(
            amp0_p,
            output=os.path.join(out_dir, "amp0.wav"),
            seed=0,
            lufs=True,
            no_backup=True,
            no_midi=True,
        )
        self.assertTrue(a0_chk["ok"], a0_chk)
        self.assertTrue(a0_rnd["ok"], a0_rnd)
        self._assert_track_parity(a0_chk["tracks"][0], a0_rnd["tracks"][0], msg="amp0")
        for lbl, arep in (("check_amp0", a0_chk), ("render_amp0", a0_rnd)):
            at = arep["tracks"][0]
            self.assertIsNone(at["peak_seconds"], lbl)
            self.assertIsNone(at["peak_beat"], lbl)
            asec = at["sections"][0]
            self.assertEqual(asec["pre_limiter_peak"], 0.0, lbl)
            self.assertIsNone(asec["peak_seconds"], lbl)
            self.assertIsNone(asec["peak_beat"], lbl)
        self.assertIn("section only_amp0:", format_report(a0_chk))
        self.assertIn("section only_amp0:", format_render_report(a0_rnd))

        # 3. Beat-position matrix: silent section at start, inside mid-piece tempo_map, and inside bus(fx=...)
        matrix_p = self.script(
            "from monochord import *\n"
            "with run_track('render/matrix.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    with section('start_silent', beats=2):\n"
            "        sleep(2.0)\n"
            "    with section('start_audible', beats=2):\n"
            "        play('C4', synth='sine', sustain=0.5, release=0.02, amp=0.4)\n"
            "        sleep(2.0)\n"
            "    with tempo_map([(0, 120), (4, 60)]):\n"
            "        with section('tmap_silent', beats=2):\n"
            "            sleep(2.0)\n"
            "        with section('tmap_audible', beats=2):\n"
            "            play('E4', synth='sine', sustain=0.5, release=0.02, amp=0.4)\n"
            "            sleep(2.0)\n"
            "    with bus('fx_bus', fx=fx('lpf', cutoff=1800)):\n"
            "        with section('bus_silent', beats=2):\n"
            "            sleep(2.0)\n"
            "        with section('bus_audible', beats=2):\n"
            "            play('G4', synth='sine', sustain=0.5, release=0.02, amp=0.4)\n"
            "            sleep(2.0)\n",
            "silent_sec_matrix.py",
        )
        m_chk = check_script(matrix_p, analyze_audio=True)
        m_rnd = render_script(
            matrix_p,
            output=os.path.join(out_dir, "matrix.wav"),
            seed=0,
            lufs=True,
            no_backup=True,
            no_midi=True,
        )
        self.assertTrue(m_chk["ok"], m_chk)
        self.assertTrue(m_rnd["ok"], m_rnd)
        self._assert_track_parity(m_chk["tracks"][0], m_rnd["tracks"][0], msg="matrix")

        for lbl, mrep in (("check", m_chk), ("render", m_rnd)):
            msecs = {s["name"]: s for s in mrep["tracks"][0]["sections"]}
            for silent_name in ("start_silent", "tmap_silent", "bus_silent"):
                s = msecs[silent_name]
                self.assertEqual(s["pre_limiter_peak"], 0.0, f"{lbl} {silent_name}")
                self.assertIsNone(s["peak_seconds"], f"{lbl} {silent_name}.peak_seconds")
                self.assertIsNone(s["peak_beat"], f"{lbl} {silent_name}.peak_beat")
            for aud_name, lo_b, hi_b in (
                ("start_audible", 2.0, 4.0),
                ("tmap_audible", 6.0, 8.0),
                ("bus_audible", 10.0, 12.0),
            ):
                s = msecs[aud_name]
                self.assertGreater(s["pre_limiter_peak"], 0.0, f"{lbl} {aud_name}")
                self.assertIsNotNone(s["peak_seconds"], f"{lbl} {aud_name}")
                self.assertIsNotNone(s["peak_beat"], f"{lbl} {aud_name}")
                self.assertGreaterEqual(s["peak_beat"], lo_b, f"{lbl} {aud_name}")
                self.assertLessEqual(s["peak_beat"], hi_b, f"{lbl} {aud_name}")

    def test_api_repeatable_name_flag(self):
        """monochord api --name bus --name fx returns all requested symbols in text and JSON."""
        import io
        import json
        from contextlib import redirect_stderr, redirect_stdout
        from monochord import cli

        # Single name preserves exact single-symbol dict shape
        single = build_api_spec(name="bus")
        self.assertEqual(single["name"], "bus")
        self.assertEqual(build_api_spec(name=["bus"])["name"], "bus")

        # Multiple names via build_api_spec & format_api
        multi = build_api_spec(name=["bus", "fx"])
        self.assertIn("symbols", multi)
        self.assertEqual([s["name"] for s in multi["symbols"]], ["bus", "fx"])
        multi_text = format_api(multi)
        self.assertIn("bus (context manager)", multi_text)
        self.assertIn("fx (context manager)", multi_text)

        # CLI --name bus --name fx (JSON)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["api", "--name", "bus", "--name", "fx", "--json"])
        self.assertEqual(rc, 0)
        cli_json = json.loads(buf.getvalue())
        self.assertEqual([s["name"] for s in cli_json["symbols"]], ["bus", "fx"])

        # CLI --name bus --name fx (default text)
        buf_txt = io.StringIO()
        with redirect_stdout(buf_txt):
            rc_txt = cli.main(["api", "--name", "bus", "--name", "fx"])
        self.assertEqual(rc_txt, 0)
        self.assertIn("bus (context manager)", buf_txt.getvalue())
        self.assertIn("fx (context manager)", buf_txt.getvalue())

        # CLI single --name bus --json keeps single-object JSON backwards compat
        buf_one = io.StringIO()
        with redirect_stdout(buf_one):
            rc_one = cli.main(["api", "--name", "bus", "--json"])
        self.assertEqual(rc_one, 0)
        self.assertEqual(json.loads(buf_one.getvalue())["name"], "bus")

        # Unknown symbol among repeated --name flags fails loudly naming the bad symbol
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            rc_bad = cli.main(["api", "--name", "bus", "--name", "not_a_symbol", "--json"])
        self.assertEqual(rc_bad, 1)
        self.assertIn("not_a_symbol", err_buf.getvalue())

        with self.assertRaises(ValueError) as ctx_multi_bad:
            build_api_spec(name=["bus", "bad_one", "bad_two"])
        self.assertIn("bad_one", str(ctx_multi_bad.exception))
        self.assertIn("bad_two", str(ctx_multi_bad.exception))

    def test_api_section_positive_beats_and_bars(self):
        """monochord api --name section reports strictly positive (0.0, None) ranges for beats and bars."""
        sec_spec = build_api_spec(name="section")
        params = {p["name"]: p for p in sec_spec["params"]}
        self.assertEqual(params["beats"]["range"], "(0.0, None)")
        self.assertEqual(params["bars"]["range"], "(0.0, None)")
        sec_text = format_api(sec_spec)
        self.assertIn("range: (0.0, None)", sec_text.split("  beats (")[1].splitlines()[0])
        self.assertIn("range: (0.0, None)", sec_text.split("  bars (")[1].splitlines()[0])

        # Verify runtime agrees: 0.0 raises ValueError, fractional positive bars=0.5 succeeds
        for bad_call in ("section('z', beats=0.0)", "section('z', bars=0.0)"):
            p = self.script(
                "from monochord import *\n"
                "with run_track('render/sec.wav', play_after=False):\n"
                f"    with {bad_call}:\n"
                "        pass\n",
                f"sec_{'beats' if 'beats' in bad_call else 'bars'}_zero.py",
            )
            rep = check_script(p)
            self.assertFalse(rep["ok"])
            self.assertIn("positive length", rep["errors"][0]["message"])

        ok_p = self.script(
            "from monochord import *\n"
            "with run_track('render/sec_half.wav', play_after=False):\n"
            "    with section('pickup', bars=0.5):\n"
            "        play('C4', release=0.5, amp=0.3)\n",
            "sec_half_bar.py",
        )
        self.assertTrue(check_script(ok_p)["ok"])

    def test_pre_limiter_peak_above_one_warns_consistently(self):
        """pre_limiter_peak > 1.0 (e.g. 1.0607, peak=0.9725 < 0.98) warns in both check --audio and render, and gain_db clears it."""
        hot_p = self.script(
            "from monochord import *\n"
            "with run_track('render/hot106.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    play('A4', synth='sine', attack=0.01, sustain=0.4, release=0.05, amp=1.5)\n"
            "    sleep(0.5)\n",
            "hot106.py",
        )
        chk = check_script(hot_p, analyze_audio=True)
        rnd = render_script(
            hot_p,
            output=os.path.join(self.tmp.name, "hot106.wav"),
            seed=0,
            lufs=False,
            no_backup=True,
            no_midi=True,
        )
        self.assertTrue(chk["ok"], chk)
        self.assertTrue(rnd["ok"], rnd)
        for lbl, rep in (("check", chk), ("render", rnd)):
            tr = rep["tracks"][0]
            self.assertAlmostEqual(tr["pre_limiter_peak"], 1.0607, delta=0.01, msg=lbl)
            self.assertLess(tr["peak"], 0.98, msg=lbl)
            self.assertLess(tr["suggested_gain_reduction_db"], 0.0, msg=lbl)
            self.assertTrue(
                any("the limiter is saturating" in w and "pre-limiter 1.06" in w for w in rep["warnings"]),
                f"{lbl} missing limiter warning: {rep['warnings']}",
            )
            self.assertTrue(
                any("the limiter is saturating" in w for w in tr["warnings"]),
                f"{lbl} track missing limiter warning: {tr['warnings']}",
            )

        # Applying suggested_gain_reduction_db clears the warning in both check and render
        sugg = chk["tracks"][0]["suggested_gain_reduction_db"]
        fixed_p = self.script(
            "from monochord import *\n"
            f"with run_track('render/fixed106.wav', play_after=False, gain_db={sugg}):\n"
            "    use_bpm(120)\n"
            "    play('A4', synth='sine', attack=0.01, sustain=0.4, release=0.05, amp=1.5)\n"
            "    sleep(0.5)\n",
            "fixed106.py",
        )
        chk_fix = check_script(fixed_p, analyze_audio=True)
        rnd_fix = render_script(
            fixed_p,
            output=os.path.join(self.tmp.name, "fixed106.wav"),
            seed=0,
            lufs=False,
            no_backup=True,
            no_midi=True,
        )
        for lbl, rep in (("check_fixed", chk_fix), ("render_fixed", rnd_fix)):
            tr = rep["tracks"][0]
            self.assertLessEqual(tr["pre_limiter_peak"], 1.0, msg=lbl)
            self.assertEqual(tr["suggested_gain_reduction_db"], 0.0, msg=lbl)
            self.assertEqual(rep["warnings"], [], f"{lbl} still warned: {rep['warnings']}")

        # A clean -1 dBFS track (pre_limiter_peak ~ 0.89) does NOT trigger a limiter warning
        clean_p = self.script(
            "from monochord import *\n"
            "with run_track('render/clean_m1db.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    play('A4', synth='sine', attack=0.01, sustain=0.4, release=0.05, amp=1.25)\n"
            "    sleep(0.5)\n",
            "clean_m1db.py",
        )
        chk_clean = check_script(clean_p, analyze_audio=True)
        self.assertGreater(chk_clean["tracks"][0]["pre_limiter_peak"], 0.85)
        self.assertLessEqual(chk_clean["tracks"][0]["pre_limiter_peak"], 0.95)
        self.assertEqual(chk_clean["tracks"][0]["suggested_gain_reduction_db"], 0.0)
        self.assertEqual(chk_clean["warnings"], [])

    def test_lr_balance_db_check_render_windowed_and_mono_parity(self):
        """Priority 5.1: lr_balance_db matches between check --audio and render across stereo, windowed, silent, and mono tracks."""
        p = self.script(
            "from monochord import *\n"
            "with run_track('render/lr_bal.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    with section('left', beats=2):\n"
            "        play('C4', synth='sine', sustain=1.6, release=0.2, amp=0.5, pan=-0.6)\n"
            "        sleep(2)\n"
            "    with section('center', beats=2):\n"
            "        play('E4', synth='sine', sustain=1.6, release=0.2, amp=0.5, pan=0.0)\n"
            "        sleep(2)\n"
            "    with section('right', beats=2):\n"
            "        play('G4', synth='sine', sustain=1.6, release=0.2, amp=0.5, pan=0.6)\n"
            "        sleep(2)\n"
            "    with section('silent', beats=2):\n"
            "        sleep(2)\n",
            "lr_bal.py",
        )
        # Dry-run without --audio leaves lr_balance_db as None
        dry = check_script(p, analyze_audio=False)
        self.assertTrue(dry["ok"], dry)
        self.assertIsNone(dry["tracks"][0]["lr_balance_db"])
        self.assertIsNone(dry["tracks"][0]["threads"][0]["lr_balance_db"])

        # Full stereo check --audio vs render parity
        chk = check_script(p, analyze_audio=True)
        rnd = render_script(
            p,
            output=os.path.join(self.tmp.name, "lr_bal.wav"),
            seed=0,
            no_backup=True,
            no_midi=True,
        )
        self.assertTrue(chk["ok"], chk)
        self.assertTrue(rnd["ok"], rnd)
        ct = chk["tracks"][0]
        rt = rnd["tracks"][0]
        self.assertEqual(ct["lr_balance_db"], rt["lr_balance_db"])
        self.assertAlmostEqual(ct["lr_balance_db"], 0.0, delta=0.2)
        self.assertEqual(chk["warnings"], [])
        self.assertEqual(rnd["warnings"], [])
        json.dumps(chk, allow_nan=False)
        json.dumps(rnd, allow_nan=False)

        c_secs = {s["name"]: s for s in ct["sections"]}
        r_secs = {s["name"]: s for s in rt["sections"]}
        for name in ("left", "center", "right", "silent"):
            self.assertEqual(c_secs[name]["lr_balance_db"], r_secs[name]["lr_balance_db"])
        self.assertLess(c_secs["left"]["lr_balance_db"], -3.0)
        self.assertEqual(c_secs["center"]["lr_balance_db"], 0.0)
        self.assertGreater(c_secs["right"]["lr_balance_db"], 3.0)
        self.assertEqual(c_secs["silent"]["lr_balance_db"], 0.0)
        self.assertAlmostEqual(
            c_secs["left"]["lr_balance_db"], -c_secs["right"]["lr_balance_db"], delta=0.2
        )

        # Windowed check --audio --section vs render --section parity
        chk_win = check_script(p, analyze_audio=True, section="left")
        rnd_win = render_script(
            p,
            output=os.path.join(self.tmp.name, "lr_bal_left.wav"),
            section="left",
            seed=0,
            no_backup=True,
            no_midi=True,
        )
        self.assertTrue(chk_win["ok"], chk_win)
        self.assertTrue(rnd_win["ok"], rnd_win)
        self.assertEqual(
            chk_win["tracks"][0]["lr_balance_db"],
            rnd_win["tracks"][0]["lr_balance_db"],
        )
        self.assertLess(chk_win["tracks"][0]["lr_balance_db"], -3.0)
        win_secs = {s["name"]: s for s in chk_win["tracks"][0]["sections"]}
        self.assertLess(win_secs["left"]["lr_balance_db"], -3.0)
        self.assertIsNone(win_secs["right"]["lr_balance_db"])

        # Windowed check --audio --from-beat/--to-beat on right section
        chk_r = check_script(p, analyze_audio=True, from_beat=4, to_beat=6)
        rnd_r = render_script(
            p,
            output=os.path.join(self.tmp.name, "lr_bal_right.wav"),
            from_beat=4,
            to_beat=6,
            seed=0,
            no_backup=True,
            no_midi=True,
        )
        self.assertEqual(
            chk_r["tracks"][0]["lr_balance_db"],
            rnd_r["tracks"][0]["lr_balance_db"],
        )
        self.assertGreater(chk_r["tracks"][0]["lr_balance_db"], 3.0)

        # Mono (channels=1) forces lr_balance_db == 0.0 even with pan=-0.8
        p_mono = self.script(
            "from monochord import *\n"
            "with run_track('render/lr_mono.wav', play_after=False, channels=1):\n"
            "    use_bpm(120)\n"
            "    with section('a', beats=2):\n"
            "        play('C4', synth='sine', sustain=1.0, release=0.2, amp=0.5, pan=-0.8)\n"
            "        sleep(2)\n",
            "lr_mono.py",
        )
        chk_m = check_script(p_mono, analyze_audio=True)
        rnd_m = render_script(
            p_mono,
            output=os.path.join(self.tmp.name, "lr_mono.wav"),
            seed=0,
            no_backup=True,
            no_midi=True,
        )
        self.assertEqual(chk_m["tracks"][0]["lr_balance_db"], 0.0)
        self.assertEqual(rnd_m["tracks"][0]["lr_balance_db"], 0.0)
        self.assertEqual(chk_m["tracks"][0]["sections"][0]["lr_balance_db"], 0.0)
        self.assertEqual(rnd_m["tracks"][0]["sections"][0]["lr_balance_db"], 0.0)

    def test_duplicate_section_name_errors_loudly_instead_of_checking_only_first(self):
        """Duplicate `--section` names fail loudly with all beat ranges instead of silently checking only the first."""
        # Covers all three beat-measured contexts: at start, inside a mid-piece tempo_map, and inside a bus(fx=...).
        p = self.script(
            "from monochord import *\n"
            "with run_track('render/dup_sec.wav', length=6.0, tail='cut', play_after=False):\n"
            "    use_bpm(240)\n"
            "    with bus('main_bus', fx=[fx('lpf', cutoff=6000)]):\n"
            "        with section('refrain', beats=2.0):\n"
            "            play('C4', synth='sine', sustain=1.0, release=0.05, amp=0.25)\n"
            "            sleep(2.0)\n"
            "        with section('verse', beats=2.0):\n"
            "            play('G4', synth='sine', sustain=1.0, release=0.05, amp=0.25)\n"
            "            sleep(2.0)\n"
            "        with tempo_map([(0.0, 240.0), (2.0, 120.0)]):\n"
            "            with section('refrain', beats=2.0):\n"
            "                for n in ('C4', 'E4', 'G4', 'C5', 'E5', 'G5'):\n"
            "                    play(n, synth='saw', sustain=1.0, release=0.05, amp=0.6)\n"
            "                sleep(2.0)\n",
            "dup_section_clip.py",
        )

        # 1. `check_script(..., analyze_audio=True, section='refrain')` fails loudly with both beat ranges
        rep = check_script(p, analyze_audio=True, section="refrain")
        self.assertFalse(rep["ok"], rep)
        self.assertEqual(rep["errors"][0]["type"], "ValueError")
        self.assertEqual(rep["errors"][0]["where"], "cli")
        msg = rep["errors"][0]["message"]
        self.assertIn("refrain", msg)
        self.assertIn("0-2", msg)
        self.assertIn("4-6", msg)
        self.assertIn("--from-beat", msg)

        # 2. CLI `check --audio --section refrain` fails loudly in both text and `--json` modes
        rc_t, out_t, _ = self._run_cli_capture("check", p, "--audio", "--section", "refrain")
        self.assertEqual(rc_t, 1)
        self.assertIn("refrain", out_t)
        self.assertIn("0-2", out_t)
        self.assertIn("4-6", out_t)

        rc_j, out_j, _ = self._run_cli_capture("check", p, "--audio", "--section", "refrain", "--json")
        self.assertEqual(rc_j, 1)
        parsed = self._strict_json_loads(out_j)
        self.assertFalse(parsed["ok"])
        self.assertEqual(parsed["errors"][0]["type"], "ValueError")
        self.assertEqual(parsed["errors"][0]["where"], "cli")
        self.assertIn("0-2", parsed["errors"][0]["message"])
        self.assertIn("4-6", parsed["errors"][0]["message"])

        # 3. `render_script(..., section='refrain')` agrees and fails loudly too
        rnd_dup = render_script(
            p,
            output=os.path.join(self.tmp.name, "dup_sec.wav"),
            section="refrain",
            lufs=False,
            no_backup=True,
            no_midi=True,
        )
        self.assertFalse(rnd_dup["ok"], rnd_dup)
        self.assertEqual(rnd_dup["errors"][0]["type"], "ValueError")
        self.assertEqual(rnd_dup["errors"][0]["where"], "cli")
        self.assertIn("0-2", rnd_dup["errors"][0]["message"])
        self.assertIn("4-6", rnd_dup["errors"][0]["message"])

        # 4. Unique `--section verse` still works unchanged, and `--from-beat 4 --to-beat 6` catches the 2nd refrain clipping
        rep_verse = check_script(p, analyze_audio=True, section="verse")
        self.assertTrue(rep_verse["ok"], rep_verse)
        self.assertEqual(rep_verse["tracks"][0]["excerpt"]["section"], "verse")
        self.assertEqual(rep_verse["tracks"][0]["excerpt"]["from_beat"], 2.0)
        self.assertEqual(rep_verse["tracks"][0]["excerpt"]["to_beat"], 4.0)

        rep_ref2 = check_script(p, analyze_audio=True, from_beat=4.0, to_beat=6.0)
        self.assertTrue(rep_ref2["ok"], rep_ref2)
        self.assertGreater(rep_ref2["tracks"][0]["pre_limiter_peak"], 1.0)
        self.assertTrue(any("limiter is saturating" in w for w in rep_ref2["warnings"]), rep_ref2["warnings"])


class TestPerBusBroadcastTelemetry(unittest.TestCase):
    """Priority 5.2: Per-bus broadcast telemetry (`lufs`, `spectrum_db`, `stereo_correlation*`, `lr_balance_db`) in `tracks[*].buses.<name>`."""

    BUS_BROADCAST_KEYS = (
        "lufs",
        "spectrum_db",
        "stereo_correlation",
        "stereo_correlation_low",
        "stereo_correlation_high",
        "lr_balance_db",
    )

    @classmethod
    def setUpClass(cls):
        import numpy as np

        cls._class_tmp = tempfile.TemporaryDirectory()
        # Shared deterministic stereo WAV: 80 Hz phase-inverted (L=+sin, R=-sin) + 2000 Hz in-phase (L=+sin, R=+sin)
        sr = 44100
        dur_sec = 0.5  # >= 400ms for BS.1770 LUFS gating
        n = int(sr * dur_sec)
        t = np.arange(n, dtype=np.float64) / sr
        low = 0.35 * np.sin(2.0 * np.pi * 80.0 * t)
        high = 0.35 * np.sin(2.0 * np.pi * 2000.0 * t)
        left = low + high
        right = -low + high
        interleaved = np.empty(2 * n, dtype=np.int16)
        interleaved[0::2] = np.round(np.clip(left, -1.0, 1.0) * 32767.0).astype(np.int16)
        interleaved[1::2] = np.round(np.clip(right, -1.0, 1.0) * 32767.0).astype(np.int16)
        cls.inv_wav = os.path.join(cls._class_tmp.name, "inv_low_inphase_high.wav")
        with wave.open(cls.inv_wav, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(interleaved.tobytes())

    @classmethod
    def tearDownClass(cls):
        cls._class_tmp.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _script(self, body: str, name: str = "song.py") -> str:
        p = os.path.join(self.tmp.name, name)
        with open(p, "w", encoding="utf-8") as f:
            f.write(body)
        return p

    def _assert_bus_matches_stem(
        self, bus_info: dict, stem_info: dict, label: str = "", exact_bands: bool = False
    ) -> None:
        ctx = f" ({label})" if label else ""
        for k, delta in (
            ("peak_db", 0.1),
            ("true_peak_db", 0.15),
            ("rms_db", 0.1),
            ("stereo_correlation", 0.005),
            ("stereo_correlation_low", 0.005),
            ("stereo_correlation_high", 0.005),
            ("lr_balance_db", 0.2),
        ):
            self.assertAlmostEqual(bus_info[k], stem_info[k], delta=delta, msg=f"{k}{ctx}")
        if stem_info["lufs"] is None:
            self.assertIsNone(bus_info["lufs"], f"lufs{ctx}")
        else:
            self.assertIsNotNone(bus_info["lufs"], f"lufs{ctx}")
            self.assertAlmostEqual(bus_info["lufs"], stem_info["lufs"], delta=0.15, msg=f"lufs{ctx}")
        self.assertEqual(
            set(bus_info["spectrum_db"].keys()),
            set(stem_info["spectrum_db"].keys()),
            f"spectrum_db keys{ctx}",
        )
        band_floor = -121.0 if exact_bands else -60.0
        band_delta = 0.1 if exact_bands else 0.2
        for band, s_val in stem_info["spectrum_db"].items():
            if s_val > band_floor:
                self.assertAlmostEqual(
                    bus_info["spectrum_db"][band], s_val, delta=band_delta, msg=f"spectrum_db[{band}]{ctx}"
                )

    def test_insert_fx_fxless_nested_multithread_send_and_silent_bus_parity(self):
        """Insert (with FX, FX-less, nested, multi-thread), send, and silent buses expose full broadcast telemetry matching --bus-stems WAVs."""
        from monochord.loudness import analyze_wav, empty_spectrum_db

        p = self._script(
            "from monochord import *\n"
            "with run_track('render/bus_tel.wav', play_after=False, tail='cut'):\n"
            "    use_bpm(240)\n"
            "    with bus('outer_fx', fx=fx('lpf', cutoff=3200)):\n"
            "        with bus('inner_plain', amp=0.8):\n"
            "            @in_thread(name='t_bass')\n"
            "            def _t1():\n"
            "                play('C3', synth='saw', sustain=1.6, release=0.2, amp=0.4, pan=-0.6)\n"
            "                sleep(2.0)\n"
            "            @in_thread(name='t_lead')\n"
            "            def _t2():\n"
            "                play('G4', synth='saw', sustain=1.6, release=0.2, amp=0.35, pan=0.4)\n"
            "                sleep(2.0)\n"
            "    with bus('dry_only', amp=0.65):\n"
            "        @in_thread(name='t_dry')\n"
            "        def _td():\n"
            "            play('E4', synth='sine', sustain=1.6, release=0.2, amp=0.5, pan=0.8)\n"
            "            sleep(2.0)\n"
            "    with bus('verb_send', fx=fx('reverb', room=0.5, mix=1.0), send=0.5):\n"
            "        @in_thread(name='t_verb')\n"
            "        def _tv():\n"
            "            play('A3', synth='saw', sustain=1.2, release=0.2, amp=0.4, pan=-0.3)\n"
            "            sleep(2.0)\n"
            "    with bus('silent_bus', fx=fx('lpf', cutoff=1000)):\n"
            "        pass\n"
            "    sleep(2.0)\n",
            "bus_tel.py",
        )

        # Dry-run check preserves empty buses dict
        chk_dry = check_script(p, analyze_audio=False)
        self.assertTrue(chk_dry["ok"], chk_dry)
        self.assertEqual(chk_dry["tracks"][0]["buses"], {})

        # check --audio, render (no --bus-stems), and render --bus-stems
        chk = check_script(p, analyze_audio=True)
        out_no = os.path.join(self.tmp.name, "bus_tel_no.wav")
        rnd_no = render_script(p, output=out_no, seed=0, no_backup=True, no_midi=True)
        out_bst = os.path.join(self.tmp.name, "bus_tel_bst.wav")
        stems_dir = os.path.join(self.tmp.name, "bus_tel_stems")
        rnd_bst = render_script(
            p, output=out_bst, stems_dir=stems_dir, bus_stems=True, seed=0, no_backup=True, no_midi=True
        )
        self.assertTrue(chk["ok"], chk)
        self.assertTrue(rnd_no["ok"], rnd_no)
        self.assertTrue(rnd_bst["ok"], rnd_bst)

        c_buses = chk["tracks"][0]["buses"]
        r_no_buses = rnd_no["tracks"][0]["buses"]
        r_bst_buses = rnd_bst["tracks"][0]["buses"]
        expected_names = ["dry_only", "inner_plain", "outer_fx", "silent_bus", "verb_send"]
        self.assertEqual(sorted(c_buses.keys()), expected_names)
        self.assertEqual(c_buses, r_no_buses)
        self.assertEqual(c_buses, r_bst_buses)

        stems_by_src = {s["source"]: s for s in rnd_bst["tracks"][0]["stems"]}
        for b_name in expected_names:
            b_info = c_buses[b_name]
            for k in self.BUS_BROADCAST_KEYS:
                self.assertIn(k, b_info, f"missing {k} on bus {b_name}")
            # Exact parity with exported stem_<bus>.wav telemetry
            st_info = stems_by_src[f"stem_{b_name}"]
            self._assert_bus_matches_stem(b_info, st_info, label=b_name)
            if not st_info["silent"]:
                wav_stats = analyze_wav(st_info["path"], lufs=True)
                self._assert_bus_matches_stem(b_info, wav_stats, label=f"{b_name}:wav")

        # Float32 --bus-stems has zero quantization/dither floor, so all 6 spectrum bands match exactly
        rnd_f32 = render_script(
            p,
            output=os.path.join(self.tmp.name, "bus_tel_f32.wav"),
            stems_dir=os.path.join(self.tmp.name, "bus_tel_stems_f32"),
            bus_stems=True,
            format="float32",
            seed=0,
            no_backup=True,
            no_midi=True,
        )
        self.assertTrue(rnd_f32["ok"], rnd_f32)
        f32_stems = {s["source"]: s for s in rnd_f32["tracks"][0]["stems"]}
        for b_name in expected_names:
            self._assert_bus_matches_stem(
                c_buses[b_name], f32_stems[f"stem_{b_name}"], label=f"{b_name}:f32", exact_bands=True
            )

        # Active buses have finite LUFS and meaningful stereo/balance values
        for b_name in ("dry_only", "inner_plain", "outer_fx", "verb_send"):
            self.assertIsNotNone(c_buses[b_name]["lufs"], b_name)
            self.assertGreater(c_buses[b_name]["lufs"], -60.0, b_name)
        self.assertGreater(c_buses["dry_only"]["lr_balance_db"], 6.0)
        # Quickfix 6: inner_plain is metered at its own output before outer_fx 3.2 kHz LPF
        self.assertAlmostEqual(
            c_buses["inner_plain"]["spectrum_db"]["bass_60_250"],
            c_buses["outer_fx"]["spectrum_db"]["bass_60_250"],
            delta=0.2,
        )
        self.assertGreater(
            c_buses["inner_plain"]["spectrum_db"]["air_10k_20k"]
            - c_buses["outer_fx"]["spectrum_db"]["air_10k_20k"],
            20.0,
        )

        # Silent bus matches silent _AudioTelemetryAccumulator.finalize() defaults
        sb = c_buses["silent_bus"]
        self.assertIsNone(sb["lufs"])
        self.assertEqual(sb["spectrum_db"], empty_spectrum_db())
        self.assertEqual(sb["stereo_correlation"], 1.0)
        self.assertEqual(sb["stereo_correlation_low"], 1.0)
        self.assertEqual(sb["stereo_correlation_high"], 1.0)
        self.assertEqual(sb["lr_balance_db"], 0.0)

        # render(..., lufs=False) reports lufs=None on buses while keeping spectrum/correlation/balance
        rnd_nolufs = render_script(
            p,
            output=os.path.join(self.tmp.name, "bus_tel_nolufs.wav"),
            seed=0,
            lufs=False,
            no_backup=True,
            no_midi=True,
        )
        self.assertTrue(rnd_nolufs["ok"], rnd_nolufs)
        for b_name in expected_names:
            bn = rnd_nolufs["tracks"][0]["buses"][b_name]
            self.assertIsNone(bn["lufs"])
            self.assertEqual(bn["spectrum_db"], c_buses[b_name]["spectrum_db"])
            self.assertEqual(bn["stereo_correlation"], c_buses[b_name]["stereo_correlation"])
            self.assertEqual(bn["lr_balance_db"], c_buses[b_name]["lr_balance_db"])

        # CLI `check --audio --json` and `render --json` (no --bus-stems) expose all fields
        buf_c = io.StringIO()
        with redirect_stdout(buf_c):
            rc_c = cli_main(["check", p, "--audio", "--json"])
        self.assertEqual(rc_c, 0)
        cli_chk = json.loads(buf_c.getvalue())
        cli_out = os.path.join(self.tmp.name, "bus_tel_cli.wav")
        buf_r = io.StringIO()
        with redirect_stdout(buf_r):
            rc_r = cli_main(["render", p, "-o", cli_out, "--seed", "0", "--no-backup", "--no-midi", "--json"])
        self.assertEqual(rc_r, 0)
        cli_rnd = json.loads(buf_r.getvalue())
        self.assertEqual(cli_chk["tracks"][0]["buses"], cli_rnd["tracks"][0]["buses"])
        self.assertEqual(cli_chk["tracks"][0]["buses"], c_buses)

    def test_phase_inverted_panned_send_insert_and_mono_bus_telemetry(self):
        """Verify stereo_correlation_low/high, lufs, spectrum_db, lr_balance_db across insert, send, hard-panned, phase-inverted, and mono buses."""
        from monochord.loudness import analyze_wav

        inv_wav = self.inv_wav
        p = self._script(
            "from monochord import *\n"
            "with run_track('render/bus_phase_send.wav', play_after=False, tail='cut'):\n"
            "    use_bpm(240)\n"
            "    with bus('phase_bus'):\n"
            "        @in_thread(name='t_phase')\n"
            "        def _tp():\n"
            f"            sample({inv_wav!r}, amp=0.9)\n"
            "            sleep(2.0)\n"
            "    with bus('left_bus'):\n"
            "        @in_thread(name='t_left')\n"
            "        def _tl():\n"
            "            play('C4', synth='sine', sustain=1.8, release=0.1, amp=0.45, pan=-0.9)\n"
            "            sleep(2.0)\n"
            "    with bus('right_bus'):\n"
            "        @in_thread(name='t_right')\n"
            "        def _tr():\n"
            "            play('C4', synth='sine', sustain=1.8, release=0.1, amp=0.45, pan=0.9)\n"
            "            sleep(2.0)\n"
            "    with bus('ins_bass', fx=fx('lpf', cutoff=300)):\n"
            "        @in_thread(name='t_ins_bass')\n"
            "        def _ib():\n"
            "            play('E2', synth='saw', sustain=1.8, release=0.1, amp=0.45, pan=0.0)\n"
            "            sleep(2.0)\n"
            "    with bus('send_phase_hi', fx=fx('lpf', cutoff=4000), send=0.8):\n"
            "        @in_thread(name='t_sp_hi')\n"
            "        def _sph():\n"
            f"            sample({inv_wav!r}, amp=0.8)\n"
            "            sleep(2.0)\n"
            "    with bus('send_phase_lo', fx=fx('lpf', cutoff=4000), send=0.4):\n"
            "        @in_thread(name='t_sp_lo')\n"
            "        def _spl():\n"
            f"            sample({inv_wav!r}, amp=0.8)\n"
            "            sleep(2.0)\n"
            "    with bus('send_verb_bass', fx=fx('reverb', room=0.75, damp=0.2, mix=1.0), send=0.7):\n"
            "        @in_thread(name='t_svb')\n"
            "        def _svb():\n"
            "            play('E2', synth='saw', sustain=1.6, release=0.2, amp=0.45, pan=0.0)\n"
            "            sleep(2.0)\n"
            "    with bus('send_pan', fx=fx('pan', pan=0.6), send=0.6):\n"
            "        @in_thread(name='t_span')\n"
            "        def _span():\n"
            "            play('C4', synth='sine', sustain=1.8, release=0.1, amp=0.45, pan=0.0)\n"
            "            sleep(2.0)\n"
            "    sleep(2.0)\n",
            "bus_phase_send.py",
        )

        chk = check_script(p, analyze_audio=True)
        out_bst = os.path.join(self.tmp.name, "bus_phase_send.wav")
        stems_dir = os.path.join(self.tmp.name, "bus_phase_send_stems")
        rnd_bst = render_script(
            p, output=out_bst, stems_dir=stems_dir, bus_stems=True, seed=0, no_backup=True, no_midi=True
        )
        self.assertTrue(chk["ok"], chk)
        self.assertTrue(rnd_bst["ok"], rnd_bst)
        c_buses = chk["tracks"][0]["buses"]
        self.assertEqual(c_buses, rnd_bst["tracks"][0]["buses"])
        stems_by_src = {s["source"]: s for s in rnd_bst["tracks"][0]["stems"]}

        for b_name in (
            "phase_bus",
            "left_bus",
            "right_bus",
            "ins_bass",
            "send_phase_hi",
            "send_phase_lo",
            "send_verb_bass",
            "send_pan",
        ):
            b_info = c_buses[b_name]
            st_info = stems_by_src[f"stem_{b_name}"]
            self._assert_bus_matches_stem(b_info, st_info, label=b_name)
            if b_name in ("ins_bass", "send_phase_hi", "send_verb_bass"):
                wav_stats = analyze_wav(st_info["path"], lufs=True)
                self._assert_bus_matches_stem(b_info, wav_stats, label=f"{b_name}:wav")

        # Insert phase-inverted 80 Hz + in-phase 2000 Hz
        pb = c_buses["phase_bus"]
        self.assertLess(pb["stereo_correlation_low"], -0.9)
        self.assertGreater(pb["stereo_correlation_high"], 0.9)
        self.assertAlmostEqual(pb["lr_balance_db"], 0.0, delta=0.2)

        # Hard-panned L/R insert buses
        lb = c_buses["left_bus"]
        rb = c_buses["right_bus"]
        self.assertLess(lb["lr_balance_db"], -10.0)
        self.assertGreater(rb["lr_balance_db"], 10.0)
        self.assertAlmostEqual(lb["lr_balance_db"], -rb["lr_balance_db"], delta=0.2)

        # Insert mono bass: highly correlated low end, centered balance
        ib = c_buses["ins_bass"]
        self.assertGreater(ib["stereo_correlation_low"], 0.99)
        self.assertEqual(ib["lr_balance_db"], 0.0)
        self.assertIsNotNone(ib["lufs"])

        # Send buses with phase-inverted 80 Hz + in-phase 2000 Hz: low corr < -0.9, high corr > +0.9, centered balance
        sph = c_buses["send_phase_hi"]
        spl = c_buses["send_phase_lo"]
        for name, info in (("send_phase_hi", sph), ("send_phase_lo", spl)):
            self.assertLess(info["stereo_correlation_low"], -0.9, name)
            self.assertGreater(info["stereo_correlation_high"], 0.9, name)
            self.assertAlmostEqual(info["lr_balance_db"], 0.0, delta=0.2, msg=name)
            self.assertIsNotNone(info["lufs"], name)
        # send=0.8 vs send=0.4 is a 2:1 gain ratio -> +6.02 dB LUFS difference
        self.assertAlmostEqual(sph["lufs"] - spl["lufs"], 6.02, delta=0.25)

        # Stereo reverb send fed by E2 bass decorrelates <200 Hz compared to dry mono insert bass
        svb = c_buses["send_verb_bass"]
        self.assertIsNotNone(svb["lufs"])
        self.assertLess(svb["stereo_correlation_low"], 0.9)

        # Panned send return reports right-heavy lr_balance_db
        sp = c_buses["send_pan"]
        self.assertIsNotNone(sp["lufs"])
        self.assertGreater(sp["lr_balance_db"], 3.0)

        # Mono track (channels=1): bus telemetry matches check --audio, render, and --bus-stems WAV
        p_mono = self._script(
            "from monochord import *\n"
            "with run_track('render/bus_mono.wav', play_after=False, channels=1):\n"
            "    use_bpm(240)\n"
            "    with bus('mono_ins', fx=fx('lpf', cutoff=2400)):\n"
            "        play('C4', synth='saw', sustain=1.8, release=0.2, amp=0.45, pan=0.0)\n"
            "        sleep(2.0)\n",
            "bus_mono.py",
        )
        chk_m = check_script(p_mono, analyze_audio=True)
        rnd_m_bst = render_script(
            p_mono,
            output=os.path.join(self.tmp.name, "bus_mono_bst.wav"),
            stems_dir=os.path.join(self.tmp.name, "bus_mono_stems"),
            bus_stems=True,
            seed=0,
            no_backup=True,
            no_midi=True,
        )
        self.assertTrue(chk_m["ok"], chk_m)
        self.assertTrue(rnd_m_bst["ok"], rnd_m_bst)
        cm_bus = chk_m["tracks"][0]["buses"]["mono_ins"]
        self.assertEqual(cm_bus, rnd_m_bst["tracks"][0]["buses"]["mono_ins"])
        self.assertIsNotNone(cm_bus["lufs"])
        self.assertEqual(cm_bus["lr_balance_db"], 0.0)
        self.assertAlmostEqual(cm_bus["stereo_correlation"], 1.0, places=3)
        st_m = {s["source"]: s for s in rnd_m_bst["tracks"][0]["stems"]}["stem_mono_ins"]
        self._assert_bus_matches_stem(cm_bus, st_m, label="mono_ins")

    def test_windowed_check_audio_and_render_bus_telemetry_gating(self):
        """Windowed check --audio and render accumulate per-bus telemetry strictly over the requested excerpt window."""
        from monochord.loudness import empty_spectrum_db

        p = self._script(
            "from monochord import *\n"
            "with run_track('render/bus_win.wav', play_after=False):\n"
            "    use_bpm(240)\n"
            "    @in_thread(name='part_a')\n"
            "    def _a():\n"
            "        with bus('bus_early', fx=fx('lpf', cutoff=2200)):\n"
            "            play('C3', synth='saw', sustain=1.8, release=0.1, amp=0.5, pan=-0.7)\n"
            "            sleep(2.0)\n"
            "    @in_thread(name='part_b')\n"
            "    def _b():\n"
            "        sleep(2.0)\n"
            "        with bus('bus_late', amp=0.8):\n"
            "            play('G4', synth='sine', sustain=1.8, release=0.1, amp=0.5, pan=0.7)\n"
            "            sleep(2.0)\n"
            "    with section('sec_early', beats=2.0):\n"
            "        sleep(2.0)\n"
            "    with section('sec_late', beats=2.0):\n"
            "        sleep(2.0)\n",
            "bus_win.py",
        )

        # Window 1: beats 0..2 (--section sec_early) -> bus_early active, bus_late silent
        chk_e = check_script(p, analyze_audio=True, section="sec_early")
        rnd_e = render_script(
            p,
            output=os.path.join(self.tmp.name, "win_early.wav"),
            stems_dir=os.path.join(self.tmp.name, "win_early_stems"),
            bus_stems=True,
            section="sec_early",
            seed=0,
            no_backup=True,
            no_midi=True,
        )
        self.assertTrue(chk_e["ok"], chk_e)
        self.assertTrue(rnd_e["ok"], rnd_e)
        ce = chk_e["tracks"][0]["buses"]
        self.assertEqual(ce, rnd_e["tracks"][0]["buses"])
        self.assertIsNotNone(ce["bus_early"]["lufs"])
        self.assertLess(ce["bus_early"]["lr_balance_db"], -5.0)
        self.assertIsNone(ce["bus_late"]["lufs"])
        self.assertEqual(ce["bus_late"]["spectrum_db"], empty_spectrum_db())
        self.assertEqual(ce["bus_late"]["stereo_correlation"], 1.0)
        self.assertEqual(ce["bus_late"]["lr_balance_db"], 0.0)
        st_e = {s["source"]: s for s in rnd_e["tracks"][0]["stems"]}
        self._assert_bus_matches_stem(ce["bus_early"], st_e["stem_bus_early"], label="win_early")

        # Window 2: beats 2..4 (--from-beat 2 --to-beat 4) -> bus_early silent, bus_late active
        chk_l = check_script(p, analyze_audio=True, from_beat=2.0, to_beat=4.0)
        rnd_l = render_script(
            p,
            output=os.path.join(self.tmp.name, "win_late.wav"),
            stems_dir=os.path.join(self.tmp.name, "win_late_stems"),
            bus_stems=True,
            from_beat=2.0,
            to_beat=4.0,
            seed=0,
            no_backup=True,
            no_midi=True,
        )
        self.assertTrue(chk_l["ok"], chk_l)
        self.assertTrue(rnd_l["ok"], rnd_l)
        cl = chk_l["tracks"][0]["buses"]
        self.assertEqual(cl, rnd_l["tracks"][0]["buses"])
        self.assertIsNone(cl["bus_early"]["lufs"])
        self.assertEqual(cl["bus_early"]["spectrum_db"], empty_spectrum_db())
        self.assertEqual(cl["bus_early"]["lr_balance_db"], 0.0)
        self.assertIsNotNone(cl["bus_late"]["lufs"])
        self.assertGreater(cl["bus_late"]["lr_balance_db"], 5.0)
        st_l = {s["source"]: s for s in rnd_l["tracks"][0]["stems"]}
        self._assert_bus_matches_stem(cl["bus_late"], st_l["stem_bus_late"], label="win_late")

    def test_tempo_map_mid_piece_insert_and_send_bus_telemetry_parity(self):
        """Mid-piece tempo_map with insert + send buses preserves beat-aligned bus telemetry and check/render parity."""
        from monochord.loudness import analyze_wav, empty_spectrum_db

        p = self._script(
            "from monochord import *\n"
            "with run_track('render/tm_bus.wav', play_after=False, tail='cut'):\n"
            "    use_bpm(240)\n"
            "    @in_thread(name='t_intro')\n"
            "    def _ti():\n"
            "        with bus('ins_lead', fx=fx('lpf', cutoff=2400)):\n"
            "            play('C4', synth='saw', sustain=1.8, release=0.1, amp=0.45, pan=-0.7)\n"
            "            sleep(2.0)\n"
            "    @in_thread(name='t_ritard')\n"
            "    def _tr():\n"
            "        sleep(2.0)\n"
            "        with bus('ins_bass', fx=fx('eq', low_shelf=3.0)):\n"
            "            play('E2', synth='saw', sustain=1.8, release=0.1, amp=0.45, pan=0.7)\n"
            "            sleep(2.0)\n"
            "    @in_thread(name='t_send')\n"
            "    def _ts():\n"
            "        with bus('snd_space', fx=fx('reverb', room=0.55, mix=1.0), send=0.5):\n"
            "            play('G3', synth='saw', sustain=1.0, release=0.2, amp=0.4, pan=0.0)\n"
            "            sleep(2.0)\n"
            "            play('E2', synth='saw', sustain=1.8, release=0.1, amp=0.45, pan=0.0)\n"
            "            sleep(2.0)\n"
            "    with section('intro', beats=2.0):\n"
            "        sleep(2.0)\n"
            "    with tempo_map([(0, 240), (2, 120)]):\n"
            "        with section('ritard', beats=2.0):\n"
            "            sleep(2.0)\n",
            "tm_bus.py",
        )

        # 1. Full piece: check --audio == render --bus-stems, matching written WAVs
        chk = check_script(p, analyze_audio=True)
        rnd_bst = render_script(
            p,
            output=os.path.join(self.tmp.name, "tm_bus_bst.wav"),
            stems_dir=os.path.join(self.tmp.name, "tm_bus_stems"),
            bus_stems=True,
            seed=0,
            no_backup=True,
            no_midi=True,
        )
        self.assertTrue(chk["ok"], chk)
        self.assertTrue(rnd_bst["ok"], rnd_bst)
        c_buses = chk["tracks"][0]["buses"]
        self.assertEqual(c_buses, rnd_bst["tracks"][0]["buses"])
        self.assertEqual(chk["tracks"][0]["lr_balance_db"], rnd_bst["tracks"][0]["lr_balance_db"])

        # Confirm mid-piece tempo_map actually decelerated beats 2..4 (2 beats at 240->120 BPM > 0.65 s vs 0.5 s at 240 BPM)
        secs_by_name = {s["name"]: s for s in chk["tracks"][0]["sections"]}
        self.assertAlmostEqual(secs_by_name["intro"]["end_seconds"] - secs_by_name["intro"]["start_seconds"], 0.5, delta=0.05)
        self.assertGreater(secs_by_name["ritard"]["end_seconds"] - secs_by_name["ritard"]["start_seconds"], 0.65)

        stems_full = {s["source"]: s for s in rnd_bst["tracks"][0]["stems"]}
        for b_name in ("ins_lead", "ins_bass", "snd_space"):
            st = stems_full[f"stem_{b_name}"]
            self._assert_bus_matches_stem(c_buses[b_name], st, label=f"full:{b_name}")
            self._assert_bus_matches_stem(
                c_buses[b_name], analyze_wav(st["path"], lufs=True), label=f"full_wav:{b_name}"
            )
        self.assertLess(c_buses["ins_lead"]["lr_balance_db"], -5.0)
        self.assertGreater(c_buses["ins_bass"]["lr_balance_db"], 5.0)
        self.assertIsNotNone(c_buses["snd_space"]["lufs"])

        # 2. Beat-windowed (--section ritard and --from-beat 2 --to-beat 4) across the mid-piece tempo_map
        chk_sec = check_script(p, analyze_audio=True, section="ritard")
        chk_fb = check_script(p, analyze_audio=True, from_beat=2.0, to_beat=4.0)
        rnd_sec = render_script(
            p,
            output=os.path.join(self.tmp.name, "tm_bus_rit.wav"),
            stems_dir=os.path.join(self.tmp.name, "tm_bus_rit_stems"),
            bus_stems=True,
            section="ritard",
            seed=0,
            no_backup=True,
            no_midi=True,
        )
        self.assertTrue(chk_sec["ok"], chk_sec)
        self.assertTrue(chk_fb["ok"], chk_fb)
        self.assertTrue(rnd_sec["ok"], rnd_sec)
        cs_buses = chk_sec["tracks"][0]["buses"]
        self.assertEqual(cs_buses, chk_fb["tracks"][0]["buses"])
        self.assertEqual(cs_buses, rnd_sec["tracks"][0]["buses"])
        self.assertEqual(chk_sec["tracks"][0]["lr_balance_db"], rnd_sec["tracks"][0]["lr_balance_db"])
        self.assertGreater(chk_sec["tracks"][0]["lr_balance_db"], 1.0)

        # ins_lead ended before beat 2 -> silent in ritard window
        self.assertIsNone(cs_buses["ins_lead"]["lufs"])
        self.assertEqual(cs_buses["ins_lead"]["spectrum_db"], empty_spectrum_db())
        self.assertEqual(cs_buses["ins_lead"]["lr_balance_db"], 0.0)

        # ins_bass and snd_space are active in ritard window and match stem WAVs
        stems_rit = {s["source"]: s for s in rnd_sec["tracks"][0]["stems"]}
        for b_name in ("ins_bass", "snd_space"):
            self.assertIsNotNone(cs_buses[b_name]["lufs"], b_name)
            st = stems_rit[f"stem_{b_name}"]
            self._assert_bus_matches_stem(cs_buses[b_name], st, label=f"rit:{b_name}")
            self._assert_bus_matches_stem(
                cs_buses[b_name], analyze_wav(st["path"], lufs=True), label=f"rit_wav:{b_name}"
            )
        self.assertGreater(cs_buses["ins_bass"]["lr_balance_db"], 5.0)
        self.assertLess(cs_buses["snd_space"]["stereo_correlation_low"], 0.95)


if __name__ == "__main__":
    unittest.main()

