"""`monochord render`, stems, bar helpers, strict params and loudness."""

import io
import json
import math
import os
import struct
import tempfile
import unittest
import wave
from array import array
from contextlib import redirect_stderr, redirect_stdout

import numpy as np

from monochord.check import check_script
from monochord.cli import main as cli_main
from monochord.dsl import api
from monochord.loudness import SPECTRUM_BANDS, analyze_audio, analyze_pcm, analyze_wav
from monochord.render import render_script, format_render_report


def _read(path):
    with wave.open(path, "rb") as wf:
        return wf.getframerate(), wf.getnframes(), wf.readframes(wf.getnframes())


class RenderCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def script(self, body, name="song.py"):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w") as f:
            f.write("from monochord import *\n" + body)
        return path

    def out(self, name="out.wav"):
        return os.path.join(self.tmp.name, name)


class TestRender(RenderCase):
    BODY = (
        "with run_track('ignored.wav', play_after=False):\n"
        "    use_bpm(120)\n"
        "    @in_thread(name='bass')\n"
        "    def bass():\n"
        "        use_synth('saw')\n"
        "        for _ in range(8):\n"
        "            play(choose(['C2', 'E2', 'G2']), release=0.2)\n"
        "            sleep(0.5)\n"
        "    with section('a', bars=1):\n"
        "        play('C4')\n"
    )

    def test_render_writes_wav_with_stats(self):
        report = render_script(self.script(self.BODY), output=self.out())
        self.assertTrue(report["ok"], report)
        t = report["tracks"][0]
        rate, frames, _ = _read(self.out())
        self.assertEqual(rate, 44100)
        self.assertAlmostEqual(frames / rate, t["duration_seconds"], places=2)
        self.assertGreater(t["peak"], 0.0)
        self.assertIsNotNone(t["lufs"])
        self.assertEqual(t["sections"][0]["name"], "a")
        self.assertEqual(t["sections"][0]["end_beat"], 4.0)
        for key in (
            "spectrum_db",
            "loudness_range_lu",
            "climax_headroom_db",
            "max_short_term_lufs",
            "stereo_correlation",
            "stereo_correlation_low",
            "stereo_correlation_high",
        ):
            self.assertIn(key, t)
            self.assertIn(key, t["sections"][0])
        self.assertNotIn("dynamic_range_db", t)
        self.assertNotIn("dynamic_range_db", t["sections"][0])
        for th in t["threads"]:
            for key in (
                "spectrum_db",
                "loudness_range_lu",
                "climax_headroom_db",
                "stereo_correlation",
                "stereo_correlation_low",
                "stereo_correlation_high",
            ):
                self.assertIn(key, th)
                self.assertIsNotNone(th[key])
            self.assertNotIn("dynamic_range_db", th)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "ignored.wav")))
        json.dumps(report)

    def test_thread_notes_render_in_track(self):
        report = render_script(self.script(self.BODY), output=self.out())
        # 1 bar at 120 bpm = 2 s; the thread sleeps half a beat (0.25 s): 8 bass notes + 1 lead note
        self.assertEqual(report["tracks"][0]["notes"], 9)

    def test_same_seed_is_byte_identical_and_seed_changes_audio(self):
        path = self.script(self.BODY)
        render_script(path, output=self.out("a.wav"), seed=1)
        render_script(path, output=self.out("b.wav"), seed=1)
        render_script(path, output=self.out("c.wav"), seed=2)
        a, b, c = (_read(self.out(n))[2] for n in ("a.wav", "b.wav", "c.wav"))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_stems_per_thread_and_main(self):
        stems = os.path.join(self.tmp.name, "stems")
        report = render_script(self.script(self.BODY), output=self.out(), stems_dir=stems)
        names = sorted(s["source"] for s in report["tracks"][0]["stems"])
        self.assertEqual(names, ["bass", "main"])
        for st_entry in report["tracks"][0]["stems"]:
            for key in (
                "spectrum_db",
                "loudness_range_lu",
                "climax_headroom_db",
                "stereo_correlation",
                "stereo_correlation_low",
                "stereo_correlation_high",
            ):
                self.assertIn(key, st_entry)
                self.assertIsNotNone(st_entry[key])
            self.assertNotIn("dynamic_range_db", st_entry)
        frames = {n: _read(os.path.join(stems, n + ".wav"))[1] for n in names}
        self.assertEqual(frames["bass"], frames["main"])
        self.assertEqual(frames["bass"], _read(self.out())[1])

    def test_stems_sum_to_mix(self):
        body = ("with run_track('x.wav', play_after=False):\n"
                "    @in_thread(name='a')\n    def a():\n        for _ in range(4):\n            play(60, amp=0.1, release=0.2)\n            sleep(0.5)\n"
                "    play(67, amp=0.1)\n    sleep(2)\n")
        stems = os.path.join(self.tmp.name, "stems")
        render_script(self.script(body), output=self.out(), stems_dir=stems)
        mix = array("h"); mix.frombytes(_read(self.out())[2])
        parts = []
        for n in ("a", "main"):
            p = array("h"); p.frombytes(_read(os.path.join(stems, n + ".wav"))[2]); parts.append(p)
        worst = max(abs(m - (x + y)) for m, x, y in zip(mix, *parts))
        self.assertLessEqual(worst, 600)  # soft limiter bends the sum slightly

    def test_stems_clean_flag(self):
        stems = os.path.join(self.tmp.name, "stems_clean")
        os.makedirs(stems, exist_ok=True)
        stale_file = os.path.join(stems, "stale_lead.wav")
        with open(stale_file, "wb") as f:
            f.write(b"RIFF....WAVE")
        self.assertTrue(os.path.exists(stale_file))

        # Render without clean: stale file remains
        render_script(self.script(self.BODY), output=self.out(), stems_dir=stems, clean=False)
        self.assertTrue(os.path.exists(stale_file))

        # Render with clean: stale file purged, only active stems remain
        render_script(self.script(self.BODY), output=self.out(), stems_dir=stems, clean=True)
        self.assertFalse(os.path.exists(stale_file))
        self.assertTrue(os.path.exists(os.path.join(stems, "bass.wav")))
        self.assertTrue(os.path.exists(os.path.join(stems, "main.wav")))

        # Test CLI --clean option
        with open(stale_file, "wb") as f:
            f.write(b"RIFF....WAVE")
        code = cli_main(["render", self.script(self.BODY), "-o", self.out(), "--stems", stems, "--clean", "--no-lufs"])
        self.assertEqual(code, 0)
        self.assertFalse(os.path.exists(stale_file))

    def test_silent_stems_not_written_and_reported_silent(self):
        body = (
            "with run_track('x.wav', play_after=False):\n"
            "    @in_thread(name='audible')\n"
            "    def audible():\n"
            "        play(60, amp=0.5, release=0.2)\n"
            "        sleep(1)\n"
            "    @in_thread(name='silent_muted')\n"
            "    def silent_muted():\n"
            "        play(60, amp=0.0, release=0.2)\n"
            "        sleep(1)\n"
            "    @in_thread(name='silent_empty')\n"
            "    def silent_empty():\n"
            "        sleep(1)\n"
            "    play(67, amp=0.5, release=0.2)\n"
            "    sleep(1)\n"
        )
        stems = os.path.join(self.tmp.name, "stems_silent")
        os.makedirs(stems, exist_ok=True)
        # Put a stale file for silent_muted to verify it gets removed
        stale = os.path.join(stems, "silent_muted.wav")
        with open(stale, "wb") as f:
            f.write(b"RIFF....WAVE")

        report = render_script(self.script(body), output=self.out(), stems_dir=stems, clean=False, lufs=False)
        self.assertTrue(report["ok"], report)
        track = report["tracks"][0]
        st_map = {s["source"]: s for s in track["stems"]}

        # Audible stems written to disk
        self.assertTrue(os.path.exists(os.path.join(stems, "audible.wav")))
        self.assertTrue(os.path.exists(os.path.join(stems, "main.wav")))
        self.assertFalse(st_map["audible"]["silent"])
        self.assertIsNotNone(st_map["audible"]["path"])
        self.assertGreater(st_map["audible"]["peak"], 0.0)

        # Silent stems not written to disk
        self.assertFalse(os.path.exists(os.path.join(stems, "silent_muted.wav")))
        self.assertFalse(os.path.exists(os.path.join(stems, "silent_empty.wav")))
        self.assertTrue(st_map["silent_muted"]["silent"])
        self.assertIsNone(st_map["silent_muted"]["path"])
        self.assertEqual(st_map["silent_muted"]["peak"], 0.0)
        self.assertEqual(st_map["silent_muted"]["peak_db"], -120.0)

        self.assertTrue(st_map["silent_empty"]["silent"])
        self.assertIsNone(st_map["silent_empty"]["path"])
        self.assertEqual(st_map["silent_empty"]["peak"], 0.0)
        self.assertEqual(st_map["silent_empty"]["peak_db"], -120.0)

        # Check format_render_report output
        rep_text = format_render_report(report)
        self.assertIn("stem silent_muted: (silent)", rep_text)
        self.assertIn("stem silent_empty: (silent)", rep_text)
        self.assertIn("stem audible:", rep_text)

    def test_render_midi_dir_export(self):
        midi_dir = os.path.join(self.tmp.name, "midi_out")
        report = render_script(self.script(self.BODY), output=self.out(), midi=midi_dir, lufs=False)
        self.assertTrue(report["ok"], report)
        t = report["tracks"][0]
        self.assertIsNotNone(t.get("midi"))
        self.assertTrue(os.path.isfile(t["midi"]))
        self.assertEqual(os.path.dirname(t["midi"]), midi_dir)

        # Check format_render_report output includes midi
        rep_text = format_render_report(report)
        self.assertIn("midi:", rep_text)

    def test_render_cli_midi_option(self):
        midi_dir = os.path.join(self.tmp.name, "cli_midi")
        code = cli_main(["render", self.script(self.BODY), "-o", self.out(), "--midi", midi_dir, "--no-lufs"])
        self.assertEqual(code, 0)
        expected_mid = os.path.join(midi_dir, "out.mid")
        self.assertTrue(os.path.isfile(expected_mid))

    def test_render_relative_output_and_stems_resolve_against_cwd(self):
        sub_dir = os.path.join(self.tmp.name, "sub")
        os.makedirs(sub_dir, exist_ok=True)
        script_file = os.path.join(sub_dir, "song.py")
        with open(script_file, "w") as f:
            f.write("from monochord import *\n" + self.BODY)

        workdir = os.path.join(self.tmp.name, "workdir")
        os.makedirs(workdir, exist_ok=True)
        orig_cwd = os.getcwd()
        try:
            os.chdir(workdir)
            rel_script = os.path.relpath(script_file, workdir)
            report = render_script(rel_script, output="relative_out.wav", stems_dir="relative_stems")
            self.assertTrue(report["ok"])
            self.assertTrue(os.path.isfile(os.path.join(workdir, "relative_out.wav")))
            self.assertTrue(os.path.isdir(os.path.join(workdir, "relative_stems")))
            self.assertFalse(os.path.exists(os.path.join(sub_dir, "relative_out.wav")))
            self.assertFalse(os.path.exists(os.path.join(sub_dir, "relative_stems")))
        finally:
            os.chdir(orig_cwd)

    def test_render_pre_limiter_peak_and_section_telemetry(self):
        body = (
            "with run_track('x.wav', play_after=False):\n"
            "    with section('intro', bars=1):\n"
            "        for _ in range(12):\n"
            "            play(60, amp=1.0, release=1)\n"
            "        sleep(4)\n"
        )
        report = render_script(self.script(body), output=self.out(), lufs=False)
        self.assertTrue(report["ok"], report)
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

        saw_body = (
            "with run_track('saw_chaconne.wav', play_after=False):\n"
            "    use_synth('saw')\n"
            "    with section('chaconne', beats=1):\n"
            "        play(['C3', 'G3', 'Eb4'], amp=0.9, sustain=0.8, release=0.2)\n"
            "        sleep(1)\n"
        )
        saw_rep = render_script(self.script(saw_body), output=self.out("saw_chaconne.wav"), lufs=False)
        self.assertTrue(saw_rep["ok"], saw_rep)
        saw_track = saw_rep["tracks"][0]
        saw_sec = saw_track["sections"][0]
        self.assertGreater(saw_sec["pre_limiter_peak"], 1.5)
        self.assertEqual(saw_sec["pre_limiter_peak"], saw_track["pre_limiter_peak"])
        self.assertEqual(saw_sec["peak_db"], 0.0)
        self.assertEqual(saw_sec["peak_db"], saw_track["peak_db"])
        self.assertLessEqual(saw_sec["rms_db"], saw_sec["peak_db"])

    def test_error_reports_line_and_writes_nothing(self):
        path = self.script("with run_track('x.wav', play_after=False):\n    play('H9')\n")
        report = render_script(path, output=self.out())
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"][0]["line"], 3)
        self.assertFalse(os.path.exists(self.out()))

    def test_beats_argument_sets_track_length(self):
        path = self.script("with run_track('x.wav', play_after=False, beats=4):\n"
                           "    @in_thread(name='l')\n    def l():\n        for _ in range(4):\n            play(60, release=0.1)\n            sleep(1)\n")
        report = render_script(path, output=self.out())
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["tracks"][0]["notes"], 4)

    def test_run_track_gain_db_reduces_master_and_stems(self):
        stems_a = os.path.join(self.tmp.name, "stems_a")
        stems_b = os.path.join(self.tmp.name, "stems_b")
        body_a = (
            "with run_track('a.wav', play_after=False):\n"
            "    @in_thread(name='lead')\n"
            "    def lead():\n"
            "        play(60, amp=0.5, release=1.0)\n"
            "    sleep(1)\n"
        )
        body_b = (
            "with run_track('b.wav', play_after=False, gain_db=-6.0):\n"
            "    @in_thread(name='lead')\n"
            "    def lead():\n"
            "        play(60, amp=0.5, release=1.0)\n"
            "    sleep(1)\n"
        )
        rep_a = render_script(self.script(body_a), output=self.out("a.wav"), stems_dir=stems_a, lufs=False)
        rep_b = render_script(self.script(body_b), output=self.out("b.wav"), stems_dir=stems_b, lufs=False)
        self.assertTrue(rep_a["ok"])
        self.assertTrue(rep_b["ok"])

        # Master mix RMS reduced by ~6 dB
        diff_mix = rep_b["tracks"][0]["rms_db"] - rep_a["tracks"][0]["rms_db"]
        self.assertAlmostEqual(diff_mix, -6.0, delta=0.2)

        # Stem RMS reduced by ~6 dB
        lead_a = next(s for s in rep_a["tracks"][0]["stems"] if s["source"] == "lead")
        lead_b = next(s for s in rep_b["tracks"][0]["stems"] if s["source"] == "lead")
        diff_stem = lead_b["rms_db"] - lead_a["rms_db"]
        self.assertAlmostEqual(diff_stem, -6.0, delta=0.2)

    def test_run_track_gain_db_eliminates_clipping(self):
        body_clip = (
            "with run_track('clip.wav', play_after=False):\n"
            "    for _ in range(12):\n"
            "        play(60, amp=1.0, release=1.0)\n"
            "    sleep(1)\n"
        )
        rep_clip = render_script(self.script(body_clip), output=self.out("clip.wav"), lufs=False)
        t_clip = rep_clip["tracks"][0]
        self.assertGreater(t_clip["pre_limiter_peak"], 1.0)
        sugg = t_clip["suggested_gain_reduction_db"]
        self.assertLess(sugg, 0.0)

        # Applying suggested gain reduction eliminates clipping
        body_fixed = (
            f"with run_track('fixed.wav', play_after=False, gain_db={sugg - 0.1:.1f}):\n"
            "    for _ in range(12):\n"
            "        play(60, amp=1.0, release=1.0)\n"
            "    sleep(1)\n"
        )
        rep_fixed = render_script(self.script(body_fixed), output=self.out("fixed.wav"), lufs=False)
        t_fixed = rep_fixed["tracks"][0]
        self.assertLessEqual(t_fixed["pre_limiter_peak"], 1.0)
        self.assertEqual(t_fixed["suggested_gain_reduction_db"], 0.0)

    def test_run_track_gain_db_validation(self):
        body_str = "with run_track('x.wav', play_after=False, gain_db='loud'):\n    play(60)\n"
        rep_str = check_script(self.script(body_str))
        self.assertFalse(rep_str["ok"])
        self.assertIn("gain_db must be a number", rep_str["errors"][0]["message"])

        body_nan = "with run_track('x.wav', play_after=False, gain_db=float('nan')):\n    play(60)\n"
        rep_nan = check_script(self.script(body_nan))
        self.assertFalse(rep_nan["ok"])
        self.assertIn("gain_db must be finite", rep_nan["errors"][0]["message"])

    def test_no_run_track_warns(self):
        report = render_script(self.script("play(60)\n"), output=self.out())
        self.assertTrue(any("nothing was rendered" in w for w in report["warnings"]))
        self.assertTrue(any("no run_track block" in w for w in report["warnings"]))

    def test_render_unknown_section_reports_cli_error(self):
        report = render_script(self.script(self.BODY), output=self.out(), section="bad")
        self.assertFalse(report["ok"])
        self.assertEqual(len(report["errors"]), 1)
        err = report["errors"][0]
        self.assertEqual(err["where"], "cli")
        self.assertIsNone(err["line"])
        self.assertIn("unknown section 'bad'", err["message"])
        formatted = format_render_report(report)
        self.assertIn("error: cli: ValueError: unknown section 'bad'", formatted)

    def test_render_non_py_file_rejected(self):
        wav_path = os.path.join(self.tmp.name, "out.wav")
        with open(wav_path, "wb") as f:
            f.write(b"RIFF....WAVEfmt ")
        report = render_script(wav_path, output=self.out())
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"][0]["type"], "ValueError")
        self.assertEqual(report["errors"][0]["message"], "expected a Python script, got 'out.wav'")
        self.assertEqual(report["errors"][0]["where"], "cli")

    def test_render_timeout_during_synthesis_reports_phase(self):
        from unittest.mock import patch
        import time

        def slow_render_wav(*args, **kwargs):
            for _ in range(50):
                time.sleep(0.01)

        path = self.script("with run_track('x.wav', play_after=False):\n    play(60)\n")
        with patch("monochord.backend.native.engine.NativeSynthBackend.render_wav", side_effect=slow_render_wav):
            report = render_script(path, output=self.out(), timeout=1.0, audio_timeout=0.05)

        self.assertFalse(report["ok"])
        self.assertEqual(len(report["errors"]), 1)
        err = report["errors"][0]
        self.assertEqual(err["type"], "Timeout")
        self.assertEqual(err["where"], "audio rendering")
        self.assertIn("audio rendering timed out after", err["message"])
        self.assertNotIn("infinite loop", err["message"])

    def test_render_timeout_in_script_reports_script_phase(self):
        path = self.script("while True:\n    pass\n")
        report = render_script(path, output=self.out(), timeout=0.1)
        self.assertFalse(report["ok"])
        self.assertEqual(len(report["errors"]), 1)
        err = report["errors"][0]
        self.assertEqual(err["type"], "Timeout")
        self.assertEqual(err["where"], "script")
        self.assertIn("infinite loop", err["message"])

    def test_render_run_track_none_without_output_warns_no_output_path(self):
        path = self.script("with run_track(None, play_after=False):\n    play(60)\n")
        report = render_script(path, output=None)
        self.assertTrue(report["ok"])
        self.assertEqual(len(report["tracks"]), 0)
        self.assertFalse(any("no run_track block" in w for w in report["warnings"]))
        self.assertTrue(any("run_track has no output path" in w for w in report["warnings"]))

    def test_cli_json_and_exit_codes(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["render", self.script(self.BODY), "-o", self.out(), "--json", "--no-lufs"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertIsNone(data["tracks"][0]["lufs"])
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cli_main(["render", self.script("1/0\n"), "-o", self.out()]), 1)

    def test_render_progress_events(self):
        from contextlib import redirect_stderr
        buf = io.StringIO()
        with redirect_stderr(buf):
            code = cli_main(["render", self.script(self.BODY), "-o", self.out(), "--progress", "--no-lufs"])
        self.assertEqual(code, 0)
        lines = [line.strip() for line in buf.getvalue().splitlines() if line.strip()]
        self.assertTrue(len(lines) > 0)
        events = [json.loads(line) for line in lines]
        self.assertEqual(events[0]["type"], "progress")
        self.assertIn("percent", events[0])
        self.assertIn("rendered_seconds", events[0])
        self.assertIn("total_seconds", events[0])
        self.assertEqual(events[-1]["percent"], 100.0)

    def test_check_sees_threads_inside_run_track(self):
        report = check_script(self.script(self.BODY))
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["tracks"][0]["notes"], 9)

    def test_thread_stats_measured_levels(self):
        body = (
            "with run_track('x.wav', play_after=False):\n"
            "    @in_thread(name='lead')\n"
            "    def lead():\n"
            "        play(60, amp=0.5, release=0.2)\n"
            "    @in_thread(name='bass')\n"
            "    def bass():\n"
            "        with dynamics([(0, 0.5), (1, 0.5)]):\n"
            "            play(40, amp=0.6, release=0.2)\n"
            "    sleep(0.5)\n"
        )
        script_path = self.script(body)
        chk = check_script(script_path)
        self.assertTrue(chk["ok"])
        for th in chk["tracks"][0]["threads"]:
            self.assertNotIn("peak_amp", th)
            self.assertIsNone(th["peak"])

        report = render_script(script_path, output=self.out())
        self.assertTrue(report["ok"])
        lead = next(t for t in report["tracks"][0]["threads"] if t["thread"] == "lead")
        bass = next(t for t in report["tracks"][0]["threads"] if t["thread"] == "bass")
        self.assertNotIn("peak_amp", lead)
        self.assertNotIn("peak_amp", bass)
        self.assertEqual(lead["max_amp_arg"], 0.5)
        self.assertIsNotNone(lead["peak"])
        self.assertIsNotNone(lead["peak_db"])
        self.assertIsNotNone(lead["rms_db"])
        self.assertEqual(bass["max_amp_arg"], 0.3)
        self.assertIsNotNone(bass["peak"])
        self.assertIsNotNone(bass["peak_db"])
        self.assertIsNotNone(bass["rms_db"])
        formatted = format_render_report(report)
        self.assertIn("thread lead:", formatted)
        self.assertIn("dBFS", formatted)
        self.assertIn("rms", formatted)
        self.assertIn("centroid", formatted)
        self.assertIn("crest", formatted)

    def test_max_amp_arg_matches_peak_of_amp_env_under_ramping_dynamics(self):
        """Scalar amp and equivalent breakpoint amp report identical max_amp_arg under ramping dynamics."""
        body = (
            "with run_track('x.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    with dynamics([(0, 0.2), (8, 1.0)], curve='linear'):\n"
            "        @in_thread(name='scalar')\n"
            "        def _s():\n"
            "            play('D3', synth='sine', sustain=7.5, release=0.5, amp=0.4); sleep(8)\n"
            "        @in_thread(name='env')\n"
            "        def _e():\n"
            "            play('D3', synth='sine', sustain=7.5, release=0.5, amp=[(0, 0.4), (8, 0.4)]); sleep(8)\n"
            "    with dynamics([(0, 0.5), (2, 0.5)], curve='linear'):\n"
            "        @in_thread(name='const_scalar')\n"
            "        def _cs():\n"
            "            play('D3', synth='sine', sustain=1.5, release=0.5, amp=0.4); sleep(2)\n"
            "        @in_thread(name='const_env')\n"
            "        def _ce():\n"
            "            play('D3', synth='sine', sustain=1.5, release=0.5, amp=[(0, 0.4), (2, 0.4)]); sleep(2)\n"
            "    @in_thread(name='plain_scalar')\n"
            "    def _ps():\n"
            "        play('D3', synth='sine', sustain=0.5, release=0.5, amp=0.4); sleep(1)\n"
            "    @in_thread(name='plain_env')\n"
            "    def _pe():\n"
            "        play('D3', synth='sine', sustain=0.5, release=0.5, amp=[(0, 0.1), (1, 0.4)]); sleep(1)\n"
        )
        script_path = self.script(body)
        chk_dry = check_script(script_path, analyze_audio=False)
        chk_aud = check_script(script_path, analyze_audio=True)
        ren = render_script(script_path, output=self.out(), lufs=False, no_midi=True, no_backup=True)

        for label, rep in (("dry", chk_dry), ("audio_check", chk_aud), ("render", ren)):
            self.assertTrue(rep["ok"], (label, rep))
            by_name = {t["thread"]: t for t in rep["tracks"][0]["threads"]}
            self.assertEqual(by_name["scalar"]["max_amp_arg"], 0.4, label)
            self.assertEqual(by_name["env"]["max_amp_arg"], 0.4, label)
            self.assertEqual(by_name["const_scalar"]["max_amp_arg"], 0.2, label)
            self.assertEqual(by_name["const_env"]["max_amp_arg"], 0.2, label)
            self.assertEqual(by_name["plain_scalar"]["max_amp_arg"], 0.4, label)
            self.assertEqual(by_name["plain_env"]["max_amp_arg"], 0.4, label)
            if label != "dry":
                self.assertEqual(by_name["scalar"]["peak_db"], by_name["env"]["peak_db"], label)
                self.assertEqual(by_name["scalar"]["rms_db"], by_name["env"]["rms_db"], label)

    def test_max_amp_arg_dynamics_crescendo_decrescendo_samples_tempo_map_and_bus(self):
        """max_amp_arg uses effective amp_env peak across notes/samples, crescendo/decrescendo, tempo_map, and bus(fx=...)."""
        import math
        import struct
        import wave
        from monochord import (
            crescendo,
            decrescendo,
            dynamics,
            fx,
            in_thread,
            play,
            run_track,
            sample,
            sample_instrument,
            sleep,
            tempo_map,
            use_bpm,
        )
        from monochord.backend.base import SampleEvent
        from monochord.core.samples import get_sample
        from monochord import bus

        sr = 44100
        n_frames = int(0.25 * sr)
        inst_dir = os.path.join(self.tmp.name, "dyn_norm_inst")
        os.makedirs(inst_dir, exist_ok=True)
        # Quiet sample (~-29 dBFS peak -> normalization_gain > 10.0)
        quiet_samples = [
            int(round(0.035 * math.sin(2.0 * math.pi * 261.63 * i / sr) * 32767))
            for i in range(n_frames)
        ]
        c4_path = os.path.join(inst_dir, "C4.wav")
        with wave.open(c4_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack(f"<{n_frames}h", *quiet_samples))
        self.assertGreater(get_sample(c4_path).normalization_gain(), 5.0)

        with run_track(None, play_after=False) as s:
            use_bpm(240)

            # 1. Piece start: crescendo (0.0 -> 1.0, onset is 0.0!) and decrescendo (1.0 -> 0.2)
            # covering notes, sample(), and sample_instrument() with normalize=False and normalize=True
            with crescendo(0.0, 1.0, beats=4, curve="exponential"):
                @in_thread(name="start_note_cresc")
                def _t1():
                    play("C4", synth="sine", sustain=3.5, release=0.5, amp=0.4)

                @in_thread(name="start_smp_cresc")
                def _t2():
                    sample(c4_path, sustain=3.5, release=0.5, loop=True, amp=0.4)

                @in_thread(name="start_smp_norm_cresc")
                def _t3():
                    sample(c4_path, sustain=3.5, release=0.5, loop=True, amp=0.4, normalize=True)

                @in_thread(name="start_inst_norm_cresc")
                def _t4():
                    sample_instrument(inst_dir, "C4", sustain=3.5, release=0.5, loop=True, amp=0.4, normalize=True)

            with decrescendo(1.0, 0.2, beats=4, curve="cosine"):
                @in_thread(name="start_note_decresc")
                def _t5():
                    play("C4", synth="sine", sustain=3.5, release=0.5, amp=0.4)

                @in_thread(name="start_smp_norm_decresc")
                def _t6():
                    sample(c4_path, sustain=3.5, release=0.5, loop=True, amp=0.4, normalize=True)

            # 2. Mid-piece tempo_map with hairpin dynamics([(0, 0.2), (2, 1.0), (4, 0.2)])
            sleep(4)
            with tempo_map([(0, 120), (4, 240)]):
                with dynamics([(0, 0.2), (2, 1.0), (4, 0.2)], curve="cosine"):
                    @in_thread(name="tm_note_scalar")
                    def _t7():
                        play("E4", synth="sine", sustain=3.5, release=0.5, amp=0.4)

                    @in_thread(name="tm_note_env")
                    def _t8():
                        play("E4", synth="sine", sustain=3.5, release=0.5, amp=[(0, 0.4), (4, 0.4)])

                    @in_thread(name="tm_smp_scalar")
                    def _t9():
                        sample(c4_path, sustain=3.5, release=0.5, loop=True, amp=0.4, normalize=True)

                    @in_thread(name="tm_smp_env")
                    def _t10():
                        sample(c4_path, sustain=3.5, release=0.5, loop=True, amp=[(0, 0.4), (4, 0.4)], normalize=True)

            # 3. Inside bus(fx=..., amp=0.5) with ramping crescendo
            sleep(4)
            with bus("swell_bus", fx=fx("reverb", mix=0.1), amp=0.5):
                with crescendo(0.2, 1.0, beats=4, curve="linear"):
                    @in_thread(name="bus_note_scalar")
                    def _t11():
                        play("G4", synth="sine", sustain=3.5, release=0.5, amp=0.4)

                    @in_thread(name="bus_note_env")
                    def _t12():
                        play("G4", synth="sine", sustain=3.5, release=0.5, amp=[(0, 0.4), (4, 0.4)])

                    @in_thread(name="bus_smp_scalar")
                    def _t13():
                        sample(c4_path, sustain=3.5, release=0.5, loop=True, amp=0.4, normalize=True)

                    @in_thread(name="bus_smp_env")
                    def _t14():
                        sample(c4_path, sustain=3.5, release=0.5, loop=True, amp=[(0, 0.4), (4, 0.4)], normalize=True)

            # 4. Direct SampleEvent with amp_env and no explicit raw_amp
            s.backend.schedule_sample(
                SampleEvent(
                    c4_path,
                    0.0,
                    amp=0.08,
                    amp_env=[(0.0, 0.08), (1.0, 0.4)],
                    source="direct_sev",
                )
            )

        by_name = {t["thread"]: t["max_amp_arg"] for t in s.backend.thread_stats()}
        for name in (
            "start_note_cresc",
            "start_smp_cresc",
            "start_smp_norm_cresc",
            "start_inst_norm_cresc",
            "start_note_decresc",
            "start_smp_norm_decresc",
            "tm_note_scalar",
            "tm_note_env",
            "tm_smp_scalar",
            "tm_smp_env",
            "direct_sev",
        ):
            self.assertAlmostEqual(by_name[name], 0.4, places=3, msg=name)
        for name in ("bus_note_scalar", "bus_note_env", "bus_smp_scalar", "bus_smp_env"):
            self.assertAlmostEqual(by_name[name], 0.4, places=3, msg=name)

    def test_max_amp_arg_oneshot_samples_short_notes_retiming_and_zero_amp(self):
        """One-shot samples and short notes clamp scalar-dynamics max_amp_arg to [0, duration], update on retiming, and handle all-zero amps."""
        import math
        import struct
        import wave
        from monochord import (
            crescendo,
            dynamics,
            in_thread,
            play,
            run_track,
            sample,
            sample_instrument,
            sleep,
            tempo_map,
            use_bpm,
        )
        from monochord.core.samples import get_sample

        sr = 44100
        n_frames = int(0.25 * sr)  # exact 0.25 s one-shot
        inst_dir = os.path.join(self.tmp.name, "oneshot_dyn_inst")
        os.makedirs(inst_dir, exist_ok=True)
        quiet_samples = [
            int(round(0.035 * math.sin(2.0 * math.pi * 261.63 * i / sr) * 32767))
            for i in range(n_frames)
        ]
        c4_path = os.path.join(inst_dir, "C4.wav")
        with wave.open(c4_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack(f"<{n_frames}h", *quiet_samples))
        self.assertGreater(get_sample(c4_path).normalization_gain(), 5.0)

        # 1. One-shot samples (0.25s = 0.5 beat at 120 BPM -> peak = 0.4 * (0.2 + 0.5/8 * 0.8) = 0.1),
        #    short 1-beat note (-> peak = 0.4 * (0.2 + 1/8 * 0.8) = 0.12), and all-zero edge cases
        with run_track(None, play_after=False) as s1:
            use_bpm(120)
            with dynamics([(0, 0.2), (8, 1.0)], curve="linear"):
                @in_thread(name="os_smp")
                def _os1():
                    sample(c4_path, amp=0.4)

                @in_thread(name="os_smp_norm")
                def _os2():
                    sample(c4_path, amp=0.4, normalize=True)

                @in_thread(name="os_smp_equiv_env")
                def _os3():
                    sample(c4_path, amp=[(0, 0.4), (0.5, 0.4)])

                @in_thread(name="os_inst")
                def _os4():
                    sample_instrument(inst_dir, "C4", amp=0.4)

                @in_thread(name="os_inst_norm")
                def _os5():
                    sample_instrument(inst_dir, "C4", amp=0.4, normalize=True)

                @in_thread(name="os_inst_equiv_env")
                def _os6():
                    sample_instrument(inst_dir, "C4", amp=[(0, 0.4), (0.5, 0.4)])

                @in_thread(name="short_note")
                def _sn():
                    play("D3", synth="sine", sustain=0.5, release=0.5, amp=0.4)

                @in_thread(name="zero_note_ramp")
                def _zn():
                    play("D3", synth="sine", sustain=1.5, release=0.5, amp=0.0)

                @in_thread(name="zero_smp_ramp")
                def _zs():
                    sample(c4_path, amp=0.0, normalize=True)

            with crescendo(0.0, 0.0, beats=4, curve="linear"):
                @in_thread(name="zero_cresc_note_scalar")
                def _zcn1():
                    play("D3", synth="sine", sustain=3.5, release=0.5, amp=0.4)

                @in_thread(name="zero_cresc_note_env")
                def _zcn2():
                    play("D3", synth="sine", sustain=3.5, release=0.5, amp=[(0, 0.4), (4, 0.4)])

                @in_thread(name="zero_cresc_smp_scalar")
                def _zcs1():
                    sample(c4_path, sustain=3.5, release=0.5, loop=True, amp=0.4, normalize=True)

                @in_thread(name="zero_cresc_smp_env")
                def _zcs2():
                    sample(c4_path, sustain=3.5, release=0.5, loop=True, amp=[(0, 0.4), (4, 0.4)], normalize=True)

        by_name1 = {t["thread"]: t["max_amp_arg"] for t in s1.backend.thread_stats()}
        for name in (
            "os_smp",
            "os_smp_norm",
            "os_smp_equiv_env",
            "os_inst",
            "os_inst_norm",
            "os_inst_equiv_env",
        ):
            self.assertAlmostEqual(by_name1[name], 0.1, places=4, msg=name)
        self.assertAlmostEqual(by_name1["short_note"], 0.12, places=4)
        for name in (
            "zero_note_ramp",
            "zero_smp_ramp",
            "zero_cresc_note_scalar",
            "zero_cresc_note_env",
            "zero_cresc_smp_scalar",
            "zero_cresc_smp_env",
        ):
            self.assertEqual(by_name1[name], 0.0, msg=name)

        # 2. Retiming via conductor tempo_map: worker starts at 120 BPM (0.25s = 0.5 beat -> 0.1),
        #    then conductor applies tempo_map at 240 BPM (0.25s = 1.0 beat -> 0.4 * (0.2 + 1/8 * 0.8) = 0.12)
        with run_track(None, play_after=False) as s2:
            use_bpm(120)

            @in_thread(name="retime_smp")
            def _rt1():
                with dynamics([(0, 0.2), (8, 1.0)], curve="linear"):
                    sample(c4_path, amp=0.4)
                    sleep(8)

            @in_thread(name="retime_smp_norm")
            def _rt2():
                with dynamics([(0, 0.2), (8, 1.0)], curve="linear"):
                    sample(c4_path, amp=0.4, normalize=True)
                    sleep(8)

            @in_thread(name="retime_inst")
            def _rt3():
                with dynamics([(0, 0.2), (8, 1.0)], curve="linear"):
                    sample_instrument(inst_dir, "C4", amp=0.4)
                    sleep(8)

            @in_thread(name="retime_inst_norm")
            def _rt4():
                with dynamics([(0, 0.2), (8, 1.0)], curve="linear"):
                    sample_instrument(inst_dir, "C4", amp=0.4, normalize=True)
                    sleep(8)

            with tempo_map([(0, 240), (8, 240)]):
                sleep(8)

        by_name2 = {t["thread"]: t["max_amp_arg"] for t in s2.backend.thread_stats()}
        for name in ("retime_smp", "retime_smp_norm", "retime_inst", "retime_inst_norm"):
            self.assertAlmostEqual(by_name2[name], 0.12, places=4, msg=name)

    def test_timbre_telemetry_threads_and_stems(self):
        body = (
            "with run_track('x.wav', play_after=False):\n"
            "    @in_thread(name='bright')\n"
            "    def bright():\n"
            "        use_synth('saw')\n"
            "        play(60, amp=0.4, sustain=0.5, release=0.1)\n"
            "    @in_thread(name='dark')\n"
            "    def dark():\n"
            "        use_synth('saw')\n"
            "        play(60, amp=0.4, cutoff=350, sustain=0.5, release=0.1)\n"
            "    @in_thread(name='plucked')\n"
            "    def plucked():\n"
            "        use_synth('pluck')\n"
            "        play(60, amp=0.4, release=0.5)\n"
            "    @in_thread(name='sustained')\n"
            "    def sustained():\n"
            "        use_synth('sine')\n"
            "        play(60, amp=0.4, sustain=0.5, release=0.05)\n"
            "    @in_thread(name='silent_th')\n"
            "    def silent_th():\n"
            "        sleep(0.1)\n"
            "    sleep(0.8)\n"
        )
        script_path = self.script(body)
        chk = check_script(script_path)
        self.assertTrue(chk["ok"], chk)
        for th in chk["tracks"][0]["threads"]:
            self.assertIsNone(th["centroid_hz"])
            self.assertIsNone(th["crest_db"])

        stems = os.path.join(self.tmp.name, "stems")
        report = render_script(script_path, output=self.out(), stems_dir=stems, lufs=False)
        self.assertTrue(report["ok"], report)
        track = report["tracks"][0]
        self.assertGreater(track["centroid_hz"], 0.0)
        self.assertGreater(track["crest_db"], 0.0)

        threads = {t["thread"]: t for t in track["threads"]}
        self.assertGreater(threads["bright"]["centroid_hz"], threads["dark"]["centroid_hz"] * 1.5)
        self.assertGreater(threads["plucked"]["crest_db"], threads["sustained"]["crest_db"] + 3.0)

        stem_map = {s["source"]: s for s in track["stems"]}
        self.assertGreater(stem_map["bright"]["centroid_hz"], stem_map["dark"]["centroid_hz"] * 1.5)
        self.assertGreater(stem_map["plucked"]["crest_db"], stem_map["sustained"]["crest_db"] + 3.0)
        self.assertEqual(stem_map["silent_th"]["centroid_hz"], 0.0)
        self.assertEqual(stem_map["silent_th"]["crest_db"], 0.0)

        formatted = format_render_report(report)
        self.assertIn("centroid", formatted)
        self.assertIn("crest", formatted)

    def test_bus_stems_cli_options(self):
        body = (
            "from monochord import bus\n"
            "with run_track('x.wav', play_after=False):\n"
            "    with bus('reverb'):\n"
            "        play(60, amp=0.2, release=0.2)\n"
            "    sleep(0.3)\n"
        )
        stems = os.path.join(self.tmp.name, "stems")
        # By default, bus stems are not rendered
        rep1 = render_script(self.script(body), output=self.out("1.wav"), stems_dir=stems)
        sources1 = [s["source"] for s in rep1["tracks"][0]["stems"]]
        self.assertNotIn("stem_reverb", sources1)

        # With bus_stems=True, bus stems are rendered
        stems2 = os.path.join(self.tmp.name, "stems2")
        rep2 = render_script(self.script(body), output=self.out("2.wav"), stems_dir=stems2, bus_stems=True)
        sources2 = [s["source"] for s in rep2["tracks"][0]["stems"]]
        self.assertIn("stem_reverb", sources2)

    def test_render_default_run_track_and_rejects_input_folders(self):
        script_path = self.script(
            "with run_track(play_after=False, midi='exported.mid'):\n"
            "    play(60, release=0.1)\n"
            "    sleep(0.2)\n"
        )
        cwd = os.getcwd()
        try:
            os.chdir(self.tmp.name)
            rep = render_script(script_path, lufs=False)
            self.assertTrue(rep["ok"], rep)
            self.assertTrue(os.path.isfile(os.path.join(self.tmp.name, "render", "song.wav")))
            self.assertTrue(os.path.isfile(os.path.join(self.tmp.name, "render", "exported.mid")))

            # Reject CLI output/midi/stems targeting input folders
            rep_bad_out = render_script(script_path, output="audio/out.wav", lufs=False)
            self.assertFalse(rep_bad_out["ok"])
            self.assertIn("audio/", rep_bad_out["errors"][0]["message"])

            rep_bad_mid = render_script(script_path, output="render/ok.wav", midi="midi", lufs=False)
            self.assertFalse(rep_bad_mid["ok"])
            self.assertIn("midi/", rep_bad_mid["errors"][0]["message"])

            rep_bad_stems = render_script(script_path, output="render/ok.wav", stems_dir="samples", lufs=False)
            self.assertFalse(rep_bad_stems["ok"])
            self.assertIn("samples/", rep_bad_stems["errors"][0]["message"])
        finally:
            os.chdir(cwd)

    def test_relative_paths_resolve_against_script_dir(self):
        suite_dir = os.path.join(self.tmp.name, "suite")
        mov_dir = os.path.join(suite_dir, "movement_1")
        os.makedirs(mov_dir, exist_ok=True)
        with open(os.path.join(mov_dir, "local.txt"), "w", encoding="utf-8") as f:
            f.write("60\n")
        song_path = os.path.join(mov_dir, "song.py")
        with open(song_path, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "with open('local.txt', encoding='utf-8') as f:\n"
                "    pitch = int(f.read().strip())\n"
                "with run_track('render/song.wav', play_after=False, midi='render/song.mid'):\n"
                "    use_bpm(120)\n"
                "    play(pitch, sustain=0.5)\n"
            )

        prev_cwd = os.getcwd()
        try:
            os.chdir(suite_dir)
            chk = check_script("movement_1/song.py")
            self.assertEqual(os.getcwd(), suite_dir)
            self.assertTrue(chk["ok"], chk)

            rep = render_script("movement_1/song.py")
            self.assertEqual(os.getcwd(), suite_dir)
            self.assertTrue(rep["ok"], rep)
            self.assertTrue(os.path.isfile(os.path.join(mov_dir, "render", "song.wav")))
            self.assertTrue(os.path.isfile(os.path.join(mov_dir, "render", "song.mid")))
            self.assertFalse(os.path.exists(os.path.join(suite_dir, "render")))

            os.remove(os.path.join(mov_dir, "render", "song.mid"))
            rep2 = render_script(
                "movement_1/song.py",
                output="caller_out/custom.wav",
                stems_dir="caller_stems",
            )
            self.assertEqual(os.getcwd(), suite_dir)
            self.assertTrue(rep2["ok"], rep2)
            self.assertTrue(os.path.isfile(os.path.join(suite_dir, "caller_out", "custom.wav")))
            self.assertTrue(os.path.isfile(os.path.join(suite_dir, "caller_out", "song.mid")))
            self.assertTrue(os.path.isdir(os.path.join(suite_dir, "caller_stems")))
            self.assertFalse(os.path.exists(os.path.join(mov_dir, "render", "song.mid")))
            self.assertFalse(os.path.exists(os.path.join(suite_dir, "render")))
        finally:
            os.chdir(prev_cwd)

    def test_hard_panned_stereo_correlation_check_render_parity(self):
        from monochord.backend.base import NoteEvent
        from monochord.backend.native.engine import NativeSynthBackend

        # 1. Exact repro: hard-panned C4 (261.6 Hz) sine at pan=-1.0
        p_c4 = self.script(
            "with run_track('ignored.wav', play_after=False):\n"
            "    use_bpm(60)\n"
            "    play('C4', synth='sine', sustain=1.0, release=0.0, amp=0.4, pan=-1.0)\n"
            "    sleep(1.0)\n",
            "hard_pan_c4.py",
        )
        chk_c4 = check_script(p_c4, analyze_audio=True)
        ren_c4 = render_script(p_c4, output=self.out("hard_pan_c4.wav"))
        self.assertTrue(chk_c4["ok"], chk_c4)
        self.assertTrue(ren_c4["ok"], ren_c4)
        for rep in (chk_c4, ren_c4):
            tr = rep["tracks"][0]
            self.assertEqual(tr["stereo_correlation"], 0.0)
            self.assertEqual(tr["stereo_correlation_low"], 0.0)
            self.assertEqual(tr["stereo_correlation_high"], 0.0)
            self.assertEqual(rep["warnings"], [])
            self.assertEqual(tr["threads"][0]["stereo_correlation"], 0.0)
            self.assertEqual(tr["threads"][0]["stereo_correlation_low"], 0.0)
            self.assertEqual(tr["threads"][0]["stereo_correlation_high"], 0.0)
        for k in ("stereo_correlation", "stereo_correlation_low", "stereo_correlation_high"):
            self.assertEqual(chk_c4["tracks"][0][k], ren_c4["tracks"][0][k], k)

        # 2. Hard-panned right broadband saw (energy in both <200 Hz and >2 kHz)
        p_saw = self.script(
            "with run_track('ignored.wav', play_after=False):\n"
            "    use_bpm(60)\n"
            "    play('C3', synth='saw', sustain=1.0, release=0.05, amp=0.35, pan=1.0)\n"
            "    sleep(1.0)\n",
            "hard_pan_saw.py",
        )
        chk_saw = check_script(p_saw, analyze_audio=True)
        ren_saw = render_script(p_saw, output=self.out("hard_pan_saw.wav"))
        self.assertTrue(chk_saw["ok"], chk_saw)
        self.assertTrue(ren_saw["ok"], ren_saw)
        for rep in (chk_saw, ren_saw):
            tr = rep["tracks"][0]
            self.assertEqual(tr["stereo_correlation"], 0.0)
            self.assertEqual(tr["stereo_correlation_low"], 0.0)
            self.assertEqual(tr["stereo_correlation_high"], 0.0)
            self.assertEqual(
                [w for w in rep["warnings"] if "phase cancellation" in w or "stereo_correlation" in w],
                [],
            )

        # 3. Mono output (channels=1) of hard-panned signal keeps output corr 1.0,
        #    while engine pre_downmix_stereo_correlation accurately reads 0.0
        backend = NativeSynthBackend(sample_rate=44100)
        backend.set_channels(1)
        backend.schedule_note(
            NoteEvent(
                synth="sine",
                freq=261.625565,
                start_time=0.0,
                amp=0.4,
                pan=-1.0,
                sustain=1.0,
                release=0.0,
            )
        )
        list(backend.render_blocks())
        self.assertEqual(backend.pre_downmix_stereo_correlation, 0.0)
        self.assertEqual(backend.pre_downmix_stereo_correlation_high, 0.0)


class TestAgentGuide(RenderCase):
    def test_template_in_guide_checks_and_renders(self):
        import re
        guide = os.path.join(os.path.dirname(__file__), "..", "monochord", "agent_guide.md")
        with open(guide, encoding="utf-8") as f:
            code = re.search(r"## Template\n\n```python\n(.*?)```", f.read(), re.S).group(1)
        path = self.script(code.replace("from monochord import *\n", "", 1))
        cwd = os.getcwd()
        os.chdir(self.tmp.name)  # the template writes render/song.mid relative to cwd
        self.addCleanup(os.chdir, cwd)
        report = check_script(path)
        self.assertTrue(report["ok"], report)
        report = render_script(path, output=self.out(), to_beat=4.0, lufs=False)
        self.assertTrue(report["ok"], report)
        self.assertEqual([s["name"] for s in report["tracks"][0]["sections"]], ["intro", "groove"])
        self.assertTrue(os.path.exists(os.path.join(self.tmp.name, "song.mid")))


class TestBarHelpers(RenderCase):
    def run_body(self, body):
        report = render_script(self.script("with run_track('x.wav', play_after=False):\n" + body), output=self.out())
        return report

    def test_bars_and_time_signature(self):
        with api.run_track(None, play_after=False) as s:
            self.assertEqual(api.bars(2), 8.0)
            api.use_time_signature(3)
            self.assertEqual(api.bars(2), 6.0)
            api.use_time_signature(3, 4)
            self.assertEqual(api.bars(2), 6.0)
            api.use_time_signature("12/8")
            self.assertEqual(api.bars(2), 12.0)
            api.use_time_signature(12, 8)
            self.assertEqual(api.bars(2), 12.0)
            api.use_time_signature((6, 8))
            self.assertEqual(api.bars(2), 6.0)
        with self.assertRaises(ValueError):
            with api.run_track(None, play_after=False):
                api.use_time_signature(0)
        with self.assertRaises(ValueError):
            with api.run_track(None, play_after=False):
                api.use_time_signature(-3)
        with self.assertRaises(ValueError):
            with api.run_track(None, play_after=False):
                api.use_time_signature(4, 0)
        with self.assertRaises(ValueError):
            with api.run_track(None, play_after=False):
                api.use_time_signature("bad")
        with self.assertRaises(ValueError):
            with api.run_track(None, play_after=False):
                api.use_time_signature("4/0")

    def test_sections_advance_clock_and_report_positions(self):
        report = self.run_body(
            "    with section('verse', bars=2):\n        play(60)\n"
            "    with section('chorus', beats=4):\n        play(62)\n")
        secs = report["tracks"][0]["sections"]
        self.assertEqual([(s["name"], s["start_beat"], s["end_beat"]) for s in secs],
                         [("verse", 0.0, 8.0), ("chorus", 8.0, 12.0)])
        self.assertEqual(report["tracks"][0]["timeline_seconds"], 6.0)
        self.assertAlmostEqual(report["tracks"][0]["duration_seconds"], 6.1, places=1)  # 12 beats = 6.0 s, plus tail

    def test_render_section_density_lufs_and_pre_limiter_peak(self):
        from monochord.render import format_render_report

        code = (
            "from monochord import bus\n"
            "with run_track('x.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    with section('stacked', bars=1):\n"
            "        play([60, 62, 64, 65, 67, 69, 71, 72], release=0.25, amp=0.6)\n"
            "        sleep(4)\n"
            "    with tempo_map([(0, 120), (4, 96)], curve='linear'):\n"
            "        with bus('verb', fx=fx('reverb', room=0.5, mix=0.25)):\n"
            "            with section('spread', bars=1):\n"
            "                for n in [60, 62, 64, 65, 67, 69, 71, 72]:\n"
            "                    play(n, sustain=1.0, release=0.5, amp=0.1)\n"
            "                    sleep(0.05)\n"
            "                sleep(4.0 - 8 * 0.05)\n"
        )
        script_path = self.script(code)
        report = render_script(script_path, output=self.out("density.wav"))
        self.assertTrue(report["ok"], report.get("errors"))
        secs = report["tracks"][0]["sections"]
        self.assertEqual(len(secs), 2)

        self.assertEqual(secs[0]["name"], "stacked")
        self.assertEqual(secs[0]["max_polyphony"], 8)
        self.assertEqual(secs[0]["max_onsets_10ms"], 8)
        self.assertAlmostEqual(secs[0]["mean_polyphony"], 0.5, places=2)
        self.assertIsNotNone(secs[0]["lufs"])
        self.assertLess(secs[0]["lufs"], 0.0)
        self.assertGreater(secs[0]["pre_limiter_peak"], 1.0)

        self.assertEqual(secs[1]["name"], "spread")
        self.assertEqual(secs[1]["max_polyphony"], 8)
        self.assertEqual(secs[1]["max_onsets_10ms"], 1)
        self.assertGreater(secs[1]["mean_polyphony"], 2.0)
        self.assertIsNotNone(secs[1]["lufs"])
        self.assertLess(secs[1]["lufs"], 0.0)
        self.assertGreater(secs[1]["pre_limiter_peak"], 0.0)

        stack_infos = [msg for msg in report["info"] if "10 ms window" in msg]
        self.assertEqual(len(stack_infos), 1, report["info"])
        self.assertIn("stacked", stack_infos[0])
        self.assertIn("after groove(jitter=...)", stack_infos[0])
        self.assertIn("beat: 0.0, seconds: 0.0, synth: 8, sample: 0, threads: {main: 8}", stack_infos[0])
        self.assertIn("monochord guide expressive", stack_infos[0])

        text = format_render_report(report)
        self.assertIn("LUFS", text)
        self.assertIn("polyphony max 8", text)
        self.assertIn("max 10ms onsets 8", text)
        self.assertIn("(pre-limiter", text)

        # --no-lufs (lufs=False) sets per-section lufs to None while preserving density & peak metrics
        report_no_lufs = render_script(script_path, output=self.out("density_nolufs.wav"), lufs=False)
        self.assertTrue(report_no_lufs["ok"])
        for sec in report_no_lufs["tracks"][0]["sections"]:
            self.assertIsNone(sec["lufs"])
            self.assertIn("pre_limiter_peak", sec)
            self.assertEqual(sec["max_polyphony"], 8)

    def test_section_overrun_is_an_error(self):
        report = self.run_body("    with section('s', bars=1):\n        sleep(5)\n")
        self.assertFalse(report["ok"])
        self.assertIn("past the end", report["errors"][0]["message"])

    def test_section_needs_exactly_one_length(self):
        report = self.run_body("    with section('s'):\n        pass\n")
        self.assertIn("exactly one", report["errors"][0]["message"])

    def test_render_timeout(self):
        body = (
            "import time\n"
            "while True:\n"
            "    time.sleep(0.01)\n"
        )
        report = render_script(self.script(body), output=self.out(), timeout=0.08)
        self.assertFalse(report["ok"])
        self.assertTrue(any(e["type"] == "Timeout" for e in report["errors"]))

    def test_render_cleanup_active_temp_files_on_error(self):
        from monochord.backend.native.engine import _ACTIVE_TEMP_FILES, _TEMP_FILES_LOCK
        temp_dummy = os.path.join(self.tmp.name, "out.wav.tmp.9999_9999")
        with open(temp_dummy, "wb") as f:
            f.write(b"data")
        with _TEMP_FILES_LOCK:
            _ACTIVE_TEMP_FILES.add(temp_dummy)

        body = "raise RuntimeError('Crash during execution')\n"
        report = render_script(self.script(body), output=self.out())
        self.assertFalse(report["ok"])
        self.assertFalse(os.path.exists(temp_dummy))


class TestStrictParams(RenderCase):
    def test_unknown_fx_param_lists_valid_ones(self):
        report = check_script(self.script("with fx('reverb', roomsize=1):\n    play(60)\n"))
        self.assertFalse(report["ok"])
        self.assertIn("valid parameters are", report["errors"][0]["message"])
        self.assertIn("room", report["errors"][0]["message"])

    def test_fx_alias_still_validated(self):
        report = check_script(self.script("with fx('low_pass', cutoff=80):\n    play(60)\n"))
        self.assertTrue(report["ok"], report)

    def test_unknown_sample_param_raises(self):
        report = check_script(self.script("sample('kick', ampp=1)\n"))
        self.assertFalse(report["ok"])
        self.assertIn("unexpected parameter", report["errors"][0]["message"])


class TestExcerptFastForward(RenderCase):
    def test_excerpt_no_fx_matches_full_slice_including_sustained_voices(self):
        import numpy as np
        body = (
            "with run_track('x.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    # Early note that finishes well before the excerpt\n"
            "    play(48, sustain=0.5, release=0.5, amp=0.2)\n"
            "    # Long sustained unfiltered, filtered, and excitation-noise notes starting at beat 0\n"
            "    use_synth('sine')\n"
            "    play(60, attack=0.5, sustain=12.0, release=2.0, amp=0.15, vibrato_rate=5.0, vibrato_depth=0.2)\n"
            "    use_synth('saw')\n"
            "    play(67, attack=0.2, sustain=12.0, release=2.0, cutoff=80, amp=0.12)\n"
            "    play(64, attack=0.1, sustain=12.0, release=2.0, noise=0.25, amp=0.12)\n"
            "    # Looping sample starting at beat 0 and sustaining across excerpt\n"
            "    sample('hat', loop=True, sustain=14.0, amp=0.1)\n"
            "    # Piano note starting ~200 frames before block 53 (preroll_start=217088) so its\n"
            "    # 14ms hammer transient straddles both preroll_start and from_seconds=4.925\n"
            "    sleep(9.8362)\n"
            "    use_synth('piano')\n"
            "    play(72, sustain=2.0, release=1.0, amp=0.2)\n"
            "    sleep(0.1638)\n"
            "    # Note triggered inside the excerpt [10..12] beats ([5.0..6.0] s)\n"
            "    use_synth('saw')\n"
            "    play(76, sustain=1.0, release=0.5, amp=0.15)\n"
            "    sleep(4.0)\n"
        )
        script_path = self.script(body)
        full_wav = self.out("full.wav")
        exc_wav = self.out("exc.wav")
        exc_hammer_wav = self.out("exc_hammer.wav")
        rep_full = render_script(script_path, output=full_wav, seed=42, lufs=False)
        rep_exc = render_script(
            script_path, output=exc_wav, seed=42, from_beat=10.0, to_beat=12.0, lufs=False
        )
        rep_hammer = render_script(
            script_path, output=exc_hammer_wav, seed=42, from_beat=9.85, to_beat=11.85, lufs=False
        )
        self.assertTrue(rep_full["ok"], rep_full)
        self.assertTrue(rep_exc["ok"], rep_exc)
        self.assertTrue(rep_hammer["ok"], rep_hammer)

        sr, _, full_bytes = _read(full_wav)
        _, exc_frames, exc_bytes = _read(exc_wav)
        _, ham_frames, ham_bytes = _read(exc_hammer_wav)
        self.assertEqual(exc_frames, sr)  # 2 beats at 120 BPM = 1.0 s

        full_arr = np.frombuffer(full_bytes, dtype="<i2").reshape(-1, 2)
        exc_arr = np.frombuffer(exc_bytes, dtype="<i2").reshape(-1, 2)
        full_slice = full_arr[5 * sr : 6 * sr]
        np.testing.assert_allclose(exc_arr, full_slice, atol=2)

        ham_arr = np.frombuffer(ham_bytes, dtype="<i2").reshape(-1, 2)
        f0 = int(round(4.925 * sr))
        f1 = int(round(5.925 * sr))
        self.assertEqual(ham_frames, f1 - f0)
        np.testing.assert_allclose(ham_arr, full_arr[f0:f1], atol=2)

    def test_excerpt_with_fx_preserves_phase_and_preroll_tail(self):
        import numpy as np
        body = (
            "from monochord import bus\n"
            "with run_track('x.wav', play_after=False):\n"
            "    use_bpm(240)\n"
            "    @in_thread(name='kick_th')\n"
            "    def kick_th():\n"
            "        for _ in range(14):\n"
            "            sample('kick', amp=0.4)\n"
            "            sleep(1.0)\n"
            "    @in_thread(name='pad_th')\n"
            "    def pad_th():\n"
            "        with fx('sidechain', sample='kick', amount=0.7, attack=0.01, release=0.2):\n"
            "            with fx('slicer', phase=0.5, mix=1.0):\n"
            "                with fx('flanger', phase=2.0, depth=0.003, mix=0.5):\n"
            "                    with fx('lpf', cutoff=65, cutoff_end=95):\n"
            "                        use_synth('saw')\n"
            "                        play(60, sustain=13.0, release=1.0, amp=0.25)\n"
            "                        sleep(14.0)\n"
            "    @in_thread(name='echo_th')\n"
            "    def echo_th():\n"
            "        with fx('echo', phase=0.5, decay=2.0, mix=0.5):\n"
            "            sleep(9.0)\n"
            "            # Played at beat 9.0 (2.25s), inside the pre-roll window before beat 10.0 (2.5s)\n"
            "            play(72, release=0.2, amp=0.3)\n"
            "            sleep(5.0)\n"
            "    sleep(14.0)\n"
        )
        script_path = self.script(body)
        full_wav = self.out("full_fx.wav")
        exc_wav = self.out("exc_fx.wav")
        rep_full = render_script(script_path, output=full_wav, seed=7, lufs=False)
        rep_exc = render_script(
            script_path, output=exc_wav, seed=7, from_beat=10.0, to_beat=12.0, lufs=False
        )
        self.assertTrue(rep_full["ok"], rep_full)
        self.assertTrue(rep_exc["ok"], rep_exc)

        sr, _, full_bytes = _read(full_wav)
        _, exc_frames, exc_bytes = _read(exc_wav)
        self.assertEqual(exc_frames, sr // 2)

        full_arr = np.frombuffer(full_bytes, dtype="<i2").reshape(-1, 2)
        exc_arr = np.frombuffer(exc_bytes, dtype="<i2").reshape(-1, 2)
        full_slice = full_arr[int(2.5 * sr) : int(3.0 * sr)]
        np.testing.assert_allclose(exc_arr, full_slice, atol=5)

    def test_late_excerpt_fast_forward_speed(self):
        import time
        body = (
            "from monochord import bus\n"
            "with run_track('x.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    @in_thread(name='drums')\n"
            "    def drums():\n"
            "        with bus('drums', fx=fx('reverb', room=0.4, mix=0.2)):\n"
            "            for _ in range(420):\n"
            "                sample('kick', amp=0.4)\n"
            "                sleep(0.5)\n"
            "                sample('hat', amp=0.2)\n"
            "                sleep(0.5)\n"
            "    @in_thread(name='bass')\n"
            "    def bass():\n"
            "        use_synth('saw')\n"
            "        with bus('bass', fx=[fx('lpf', cutoff=70), fx('slicer', phase=0.5, mix=0.3)]):\n"
            "            for _ in range(420):\n"
            "                play(36, sustain=0.4, release=0.2, amp=0.3)\n"
            "                sleep(1.0)\n"
            "    sleep(420)\n"
        )
        script_path = self.script(body)
        exc_wav = self.out("late_exc.wav")
        t0 = time.perf_counter()
        rep = render_script(
            script_path, output=exc_wav, seed=1, from_beat=400.0, to_beat=404.0, lufs=False
        )
        elapsed = time.perf_counter() - t0
        self.assertTrue(rep["ok"], rep)
        self.assertLess(elapsed, 2.0, f"Late excerpt took {elapsed:.2f}s (expected < 2.0s)")
        sr, frames, _ = _read(exc_wav)
        self.assertEqual(frames, 2 * sr)  # 4 beats at 120 BPM = 2.0 s
        self.assertGreater(rep["tracks"][0]["peak"], 0.05)

    def test_peak_and_polyphony_localization_three_contexts(self):
        path = self.script(
            "from monochord import bus\n"
            "with run_track('loc.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    lead = Voice('sine', amp=0.25)\n"
            "    with section('intro', beats=2):\n"
            "        lead.play('C4', dur=1.0, release=0.35)\n"
            "        lead.play('D4', dur=1.0, release=0.35)\n"
            "    with section('mid', beats=2):\n"
            "        with tempo_map([(0, 60), (2, 60)]):\n"
            "            play('C4', amp=0.1, sustain=1.0, release=0.35)\n"
            "            sleep(1.0)\n"
            "            play(['C4', 'E4', 'G4'], amp=0.35, sustain=0.5, release=0.1)\n"
            "            sleep(1.0)\n"
            "    with section('outro', beats=2):\n"
            "        with bus('lead_bus', fx=[fx('reverb', mix=0.2, room=0.3)]):\n"
            "            play('A3', amp=0.1, sustain=0.5, release=0.2)\n"
            "            sleep(1.0)\n"
            "            play(['C5', 'G5'], amp=0.8, attack=0.0, sustain=0.25, release=0.1)\n"
            "            sleep(1.0)\n"
        )
        report = render_script(path, output=self.out("loc.wav"))
        self.assertTrue(report["ok"], report)
        track = report["tracks"][0]
        secs = {s["name"]: s for s in track["sections"]}

        # 1. At the start (120 BPM, beats 0..2 = 0.0..1.0 s):
        # Monophonic Voice with dur=1.0, release=0.35 overlaps only during release tail at beat 1.0
        intro = secs["intro"]
        self.assertEqual(intro["max_polyphony"], 2)
        self.assertEqual(intro["max_gate_polyphony"], 1)
        self.assertAlmostEqual(intro["max_polyphony_beat"], 1.0, places=2)
        self.assertGreaterEqual(intro["peak_seconds"], 0.45)
        self.assertLessEqual(intro["peak_seconds"], 0.75)
        self.assertGreaterEqual(intro["peak_beat"], 0.9)
        self.assertLessEqual(intro["peak_beat"], 1.5)

        # 2. Inside a tempo_map entered mid-piece (60 BPM starting at beat 2 = 1.0 s, beats 2..4 = 1.0..3.0 s):
        # Note 1 release tail (beats 3.0..3.35 = 2.0..2.35 s) overlaps 3-note chord at beat 3.0 (2.0 s)
        mid = secs["mid"]
        self.assertEqual(mid["max_polyphony"], 4)
        self.assertEqual(mid["max_gate_polyphony"], 3)
        self.assertAlmostEqual(mid["max_polyphony_beat"], 3.0, places=2)
        self.assertGreaterEqual(mid["peak_seconds"], 2.0)
        self.assertLessEqual(mid["peak_seconds"], 2.6)
        self.assertGreaterEqual(mid["peak_beat"], 3.0)
        self.assertLessEqual(mid["peak_beat"], 3.6)

        # 3. Inside a bus(fx=...) (restored to 120 BPM, beats 4..6 = 3.0..4.0 s):
        # Loudest 2-note spike at beat 5.0 (3.5 s)
        outro = secs["outro"]
        self.assertEqual(outro["max_polyphony"], 2)
        self.assertEqual(outro["max_gate_polyphony"], 2)
        self.assertAlmostEqual(outro["max_polyphony_beat"], 5.0, places=2)
        self.assertGreaterEqual(outro["peak_seconds"], 3.5)
        self.assertLessEqual(outro["peak_seconds"], 3.8)
        self.assertGreaterEqual(outro["peak_beat"], 5.0)
        self.assertLessEqual(outro["peak_beat"], 5.6)

        # Master track peak corresponds to the beat 5.0 spike (3.5 s)
        self.assertGreaterEqual(track["peak_seconds"], 3.5)
        self.assertLessEqual(track["peak_seconds"], 3.8)
        self.assertGreaterEqual(track["peak_beat"], 5.0)
        self.assertLessEqual(track["peak_beat"], 5.6)

        # Excerpt render [4..6] beats preserves absolute peak_seconds and peak_beat
        exc_report = render_script(
            path, output=self.out("loc_exc.wav"), from_beat=4.0, to_beat=6.0, lufs=False
        )
        self.assertTrue(exc_report["ok"], exc_report)
        exc_track = exc_report["tracks"][0]
        self.assertAlmostEqual(exc_track["peak_seconds"], track["peak_seconds"], places=3)
        self.assertAlmostEqual(exc_track["peak_beat"], track["peak_beat"], places=3)

        # Groove jitter on monophonic line vs zero-sustain chord, and trailing tempo_map with @in_thread
        jitter_path = self.script(
            "with run_track('jit.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    with groove(jitter=0.03):\n"
            "        with section('mono_jitter', beats=2):\n"
            "            play('C4', amp=0.2, sustain=1.0, release=0.35)\n"
            "            sleep(1.0)\n"
            "            play('D4', amp=0.2, sustain=1.0, release=0.35)\n"
            "            sleep(1.0)\n"
            "        with section('chord_jitter', beats=2):\n"
            "            sleep(1.0)\n"
            "            play(['C4', 'E4', 'G4'], amp=0.3, attack=0.0, sustain=0.0, release=0.5)\n"
            "            sleep(1.0)\n"
            "    with tempo_map([(0, 60), (2, 60)]):\n"
            "        with section('thread_tm', beats=2):\n"
            "            @in_thread\n"
            "            def worker():\n"
            "                sleep(1.0)\n"
            "                play(['C5', 'G5'], amp=0.9, attack=0.0, sustain=0.2, release=0.1)\n"
            "                sleep(1.0)\n"
        )
        jit_rep = render_script(jitter_path, output=self.out("jit.wav"), lufs=False)
        self.assertTrue(jit_rep["ok"], jit_rep)
        jit_track = jit_rep["tracks"][0]
        jit_secs = {s["name"]: s for s in jit_track["sections"]}
        self.assertEqual(jit_secs["mono_jitter"]["max_polyphony"], 2)
        self.assertEqual(jit_secs["mono_jitter"]["max_gate_polyphony"], 1)
        self.assertEqual(jit_secs["chord_jitter"]["max_polyphony"], 3)
        self.assertEqual(jit_secs["chord_jitter"]["max_gate_polyphony"], 3)
        self.assertAlmostEqual(jit_secs["thread_tm"]["max_polyphony_beat"], 5.0, places=2)
        self.assertGreaterEqual(jit_track["peak_beat"], 5.0)
        self.assertLessEqual(jit_track["peak_beat"], 5.4)

    def test_mix_health_advisories_in_render(self):
        # 1. Boxy / muffled mix profile
        boxy_wav = self.out("boxy_render.wav")
        p_boxy = self.script(
            f"from monochord import *\n"
            f"with run_track({boxy_wav!r}, play_after=False):\n"
            f"    use_bpm(120)\n"
            f"    play('G3', synth='saw', cutoff=350, res=0.2, sustain=0.5, release=0.1, amp=0.3)\n"
            f"    play('D4', synth='saw', cutoff=350, res=0.2, sustain=0.5, release=0.1, amp=0.3)\n"
            f"    sleep(0.5)\n",
            "boxy_render.py",
        )
        rep_boxy = render_script(p_boxy, output=boxy_wav, lufs=False)
        self.assertTrue(rep_boxy["ok"], rep_boxy)
        boxy_warns = [w for w in rep_boxy["warnings"] if "boxy / muffled mix profile" in w]
        self.assertEqual(len(boxy_warns), 1, rep_boxy["warnings"])
        self.assertIn("low_mid_250_800", boxy_warns[0])
        self.assertIn("presence_800_4000", boxy_warns[0])
        self.assertIn("brilliance_4k_10k", boxy_warns[0])
        self.assertIn("raise cutoff", boxy_warns[0])
        self.assertNotIn("fx('eq'", boxy_warns[0])
        self.assertTrue(
            any("boxy / muffled mix profile" in w for w in rep_boxy["tracks"][0]["warnings"]),
            rep_boxy["tracks"][0]["warnings"],
        )
        self.assertIn("boxy / muffled mix profile", format_render_report(rep_boxy))

        # 2. Phase cancellation risk on a stereo bus/stem (without and with stems_dir)
        phase_wav = self.out("phase_render.wav")
        p_phase = self.script(
            f"from monochord import *\n"
            f"from monochord import bus\n"
            f"with run_track({phase_wav!r}, play_after=False):\n"
            f"    use_bpm(60)\n"
            f"    with bus('wide', fx=fx('level', amp=1.0)):\n"
            f"        @in_thread(name='left_ch')\n"
            f"        def left_ch():\n"
            f"            play_hz(250, synth='saw', cutoff=6000, pan=-1.0, sustain=0.4, release=0.05, amp=0.35)\n"
            f"            sleep(0.4)\n"
            f"        @in_thread(name='right_ch')\n"
            f"        def right_ch():\n"
            f"            sleep(0.002)\n"
            f"            play_hz(250, synth='saw', cutoff=6000, pan=1.0, sustain=0.4, release=0.05, amp=0.35)\n"
            f"            sleep(0.4)\n"
            f"        sleep(0.4)\n",
            "phase_render.py",
        )
        rep_phase = render_script(p_phase, output=phase_wav, lufs=False)
        self.assertTrue(rep_phase["ok"], rep_phase)
        phase_warns = [w for w in rep_phase["warnings"] if "phase cancellation risk" in w]
        self.assertEqual(len(phase_warns), 1, rep_phase["warnings"])
        self.assertIn("wide", phase_warns[0])
        self.assertIn("stereo_correlation", phase_warns[0])
        self.assertIn("phase cancellation risk", format_render_report(rep_phase))

        stems_dir = self.out("phase_stems")
        rep_phase_stems = render_script(p_phase, output=phase_wav, stems_dir=stems_dir, bus_stems=True, lufs=False)
        self.assertTrue(rep_phase_stems["ok"], rep_phase_stems)
        phase_stems_warns = [w for w in rep_phase_stems["warnings"] if "phase cancellation risk" in w]
        self.assertEqual(len(phase_stems_warns), 1, rep_phase_stems["warnings"])
        self.assertIn("check pan", phase_warns[0])
        self.assertNotIn("fx('chorus')", phase_warns[0])
        self.assertNotIn("fx('flanger')", phase_warns[0])
        self.assertNotIn("fx('echo')", phase_warns[0])

        # 2b. 100%-wet fx('reverb', mix=1.0) send bus (`hall_bus`) with master stereo_correlation >= 0.0
        #     must NOT emit a false-positive per-stem phase cancellation warning
        hall_wav = self.out("hall_send.wav")
        p_hall = self.script(
            f"from monochord import *\n"
            f"from monochord import bus\n"
            f"with run_track({hall_wav!r}, play_after=False, tail='cut'):\n"
            f"    use_bpm(240)\n"
            f"    with bus('hall', fx=[fx('hpf', cutoff='180hz'), fx('reverb', room=0.88, damp=0.45, mix=1.0)], send=0.25):\n"
            f"        play(62, synth='modal', ratios=[1.0, 2.0, 3.0], partials=[1.0, 0.5, 0.25], partial_decay=1.5,\n"
            f"             amp=0.3, attack=0.01, sustain=2.0, release=1.0, send=0.35)\n"
            f"        sleep(3)\n",
            "hall_send.py",
        )
        rep_hall = render_script(p_hall, output=hall_wav, lufs=False)
        self.assertTrue(rep_hall["ok"], rep_hall)
        self.assertGreaterEqual(rep_hall["tracks"][0]["stereo_correlation"], 0.0)
        self.assertEqual(
            [w for w in rep_hall["warnings"] if "stereo_correlation" in w or "phase cancellation" in w],
            [],
            rep_hall["warnings"],
        )

        # 2c. Quiet stem (> 12 dB below master RMS) with negative correlation when master >= 0.0 -> zero warning;
        #     dominant stem / master with negative correlation -> warns and names only levers present in script
        from monochord.loudness import check_mix_health_advisories

        self.assertEqual(
            check_mix_health_advisories(
                {"peak": 0.6, "rms_db": -12.0, "stereo_correlation": 0.75},
                stems=[
                    {"source": "main", "peak": 0.6, "rms_db": -12.2, "stereo_correlation": 0.95},
                    {"source": "quiet_pad", "peak": 0.05, "rms_db": -26.0, "stereo_correlation": -0.45},
                ],
            ),
            [],
        )
        self.assertEqual(
            check_mix_health_advisories(
                {"peak": 0.6, "rms_db": -12.0, "stereo_correlation": 0.79},
                stems=[{"source": "stem_hall", "peak": 0.4, "rms_db": -14.0, "stereo_correlation": -0.34}],
                context={"send_buses": ["hall"]},
            ),
            [],
        )
        dom_chorus = check_mix_health_advisories(
            {"peak": 0.6, "rms_db": -12.0, "stereo_correlation": -0.35, "fx": ["chorus"]},
            stems=[{"source": "lead", "peak": 0.6, "rms_db": -12.5, "stereo_correlation": -0.45}],
        )
        self.assertEqual(len(dom_chorus), 1, dom_chorus)
        self.assertIn("fx('chorus')", dom_chorus[0])
        self.assertNotIn("pan", dom_chorus[0])
        self.assertNotIn("fx('echo')", dom_chorus[0])

        dom_dsaw = check_mix_health_advisories(
            {"peak": 0.6, "rms_db": -12.0, "stereo_correlation": -0.35, "synths": ["dsaw"]},
        )
        self.assertEqual(len(dom_dsaw), 1, dom_dsaw)
        self.assertIn("dsaw(detune=...)", dom_dsaw[0])
        self.assertNotIn("pan", dom_dsaw[0])
        self.assertNotIn("fx('chorus')", dom_dsaw[0])

        dom_none = check_mix_health_advisories(
            {"peak": 0.6, "rms_db": -12.0, "stereo_correlation": -0.35, "synths": ["sine"], "fx": []},
        )
        self.assertEqual(len(dom_none), 1, dom_none)
        self.assertIn("check stereo width or L/R phase inversion", dom_none[0])
        self.assertNotIn("fx('chorus')", dom_none[0])

        # 3. Loud plateau (> 60s track with climax_headroom_db < 3.0)
        flat_wav = self.out("flat_render.wav")
        p_flat = self.script(
            f"from monochord import *\n"
            f"with run_track({flat_wav!r}, play_after=False):\n"
            f"    use_bpm(60)\n"
            f"    play_hz(1200, synth='sine', sustain=3.5, release=0.1, amp=0.3)\n"
            f"    sleep(57.5)\n"
            f"    play_hz(1200, synth='sine', sustain=3.5, release=2.5, amp=0.3)\n"
            f"    sleep(3.5)\n",
            "flat_render.py",
        )
        rep_flat = render_script(p_flat, output=flat_wav, lufs=False)
        self.assertTrue(rep_flat["ok"], rep_flat)
        flat_warns = [w for w in rep_flat["warnings"] if "loud plateau" in w]
        self.assertEqual(len(flat_warns), 1, rep_flat["warnings"])
        self.assertIn("climax_headroom_db", flat_warns[0])
        self.assertIn("over 61.0s", flat_warns[0])
        self.assertIn("loud plateau", format_render_report(rep_flat))

        # 4. Balanced short mix and multi-movement script (per-track warning isolation)
        bal_wav = self.out("bal_render.wav")
        multi_boxy_wav = self.out("multi_boxy.wav")
        p_multi = self.script(
            f"from monochord import *\n"
            f"with run_track({multi_boxy_wav!r}, play_after=False):\n"
            f"    use_bpm(120)\n"
            f"    play('G3', synth='saw', cutoff=350, res=0.2, sustain=0.5, release=0.1, amp=0.3)\n"
            f"    play('D4', synth='saw', cutoff=350, res=0.2, sustain=0.5, release=0.1, amp=0.3)\n"
            f"    sleep(0.5)\n"
            f"with run_track({bal_wav!r}, play_after=False):\n"
            f"    use_bpm(120)\n"
            f"    play('C3', synth='saw', cutoff=5000, sustain=0.5, release=0.1, amp=0.3)\n"
            f"    play('E5', synth='saw', cutoff=9000, sustain=0.5, release=0.1, amp=0.25)\n"
            f"    sleep(0.5)\n",
            "multi_render.py",
        )
        rep_multi = render_script(p_multi, lufs=False)
        self.assertTrue(rep_multi["ok"], rep_multi)
        self.assertEqual(len(rep_multi["tracks"]), 2)
        t0_health = [
            w
            for w in rep_multi["tracks"][0]["warnings"]
            if any(k in w for k in ("boxy / muffled mix profile", "loud plateau", "phase cancellation risk"))
        ]
        t1_health = [
            w
            for w in rep_multi["tracks"][1]["warnings"]
            if any(k in w for k in ("boxy / muffled mix profile", "loud plateau", "phase cancellation risk"))
        ]
        top_health = [
            w
            for w in rep_multi["warnings"]
            if any(k in w for k in ("boxy / muffled mix profile", "loud plateau", "phase cancellation risk"))
        ]
        self.assertEqual(len(t0_health), 1, rep_multi["tracks"][0]["warnings"])
        self.assertIn("boxy / muffled mix profile", t0_health[0])
        self.assertEqual(t1_health, [], rep_multi["tracks"][1]["warnings"])
        self.assertEqual(len(top_health), 1, rep_multi["warnings"])


class TestLoudness(unittest.TestCase):
    def sine(self, amp, seconds=3, fs=44100, freq=1000):
        pcm = array("h")
        for i in range(int(seconds * fs)):
            v = int(amp * 32767 * math.sin(2 * math.pi * freq * i / fs))
            pcm.extend((v, v))
        return pcm

    def test_reference_sine_lufs(self):
        # BS.1770: a 997 Hz stereo sine at -20 dBFS (per channel) measures -20.0 LUFS (EBU Tech 3341)
        stats = analyze_pcm(self.sine(0.1, freq=997), 2, 44100)
        self.assertAlmostEqual(stats["lufs"], -20.0, delta=0.15)
        self.assertAlmostEqual(stats["peak_db"], -20.0, delta=0.1)
        self.assertAlmostEqual(stats["rms_db"], -23.0, delta=0.1)

    def test_streaming_analyze_wav_matches_analyze_pcm(self):
        pcm = array("h")
        for i in range(44100 * 3):
            l = int(9000 * math.sin(2 * math.pi * 220 * i / 44100) * (1 + math.sin(i / 30000.0)))
            pcm.extend((l, -l // 2))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.wav")
            with wave.open(path, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(44100)
                wf.writeframes(pcm.tobytes())
            self.assertEqual(analyze_wav(path), analyze_pcm(pcm, 2, 44100))

    def test_silence_and_short_audio(self):
        stats = analyze_pcm(array("h", [0] * 44100 * 2), 2, 44100)
        self.assertEqual(stats["peak"], 0.0)
        self.assertEqual(stats["centroid_hz"], 0.0)
        self.assertEqual(stats["crest_db"], 0.0)
        self.assertIsNone(stats["lufs"])
        self.assertIsNone(analyze_pcm(self.sine(0.1, seconds=0.1), 2, 44100)["lufs"])
        empty_stats = analyze_pcm(array("h"), 2, 44100)
        self.assertEqual(empty_stats["centroid_hz"], 0.0)
        self.assertEqual(empty_stats["crest_db"], 0.0)

    def test_centroid_and_crest_pure_sine(self):
        s440 = analyze_pcm(self.sine(0.5, seconds=1.0, freq=440), 2, 44100, lufs=False)
        s1760 = analyze_pcm(self.sine(0.5, seconds=1.0, freq=1760), 2, 44100, lufs=False)
        self.assertAlmostEqual(s440["centroid_hz"], 440.0, delta=1.0)
        self.assertAlmostEqual(s440["crest_db"], 3.0, delta=0.1)
        self.assertAlmostEqual(s1760["centroid_hz"], 1760.0, delta=2.0)
        self.assertAlmostEqual(s1760["crest_db"], 3.0, delta=0.1)

    def test_analyze_wav_rejects_non_16bit(self):
        with tempfile.TemporaryDirectory() as d:
            # 24-bit PCM is supported; 8-bit unsigned PCM is rejected by analyze_wav
            p24 = os.path.join(d, "ok24.wav")
            with wave.open(p24, "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(3); wf.setframerate(44100)
                wf.writeframes(b"\0" * 300)
            self.assertEqual(analyze_wav(p24)["peak"], 0.0)

            path = os.path.join(d, "x8.wav")
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(1); wf.setframerate(44100)
                wf.writeframes(b"\x80" * 100)
            with self.assertRaises(ValueError):
                analyze_wav(path)

    def test_spectrum_db_six_bands_and_scale_invariance(self):
        import numpy as np

        fs = 44100
        t = np.arange(fs, dtype=np.float64) / fs
        band_Names = [name for name, _, _ in SPECTRUM_BANDS]
        test_freqs = [
            ("sub_20_60", 40.0),
            ("bass_60_250", 100.0),
            ("low_mid_250_800", 500.0),
            ("presence_800_4000", 2000.0),
            ("brilliance_4k_10k", 6000.0),
            ("air_10k_20k", 14000.0),
        ]
        for target_band, freq in test_freqs:
            sig = 0.5 * np.sin(2.0 * np.pi * freq * t)
            stats = analyze_audio([sig, sig], fs, lufs=False)
            spec = stats["spectrum_db"]
            self.assertEqual(list(spec.keys()), band_Names)
            self.assertAlmostEqual(spec[target_band], 0.0, delta=0.3, msg=f"{target_band} at {freq}Hz: {spec}")
            for other_band in band_Names:
                if other_band != target_band:
                    self.assertLess(spec[other_band], -20.0, msg=f"{other_band} leak for {freq}Hz: {spec}")

        # Scale invariance: amp=0.1 vs amp=0.8 gives identical spectrum_db
        sig_quiet = 0.1 * np.sin(2.0 * np.pi * 100.0 * t) + 0.05 * np.sin(2.0 * np.pi * 2000.0 * t)
        sig_loud = 8.0 * sig_quiet
        spec_q = analyze_audio([sig_quiet, sig_quiet], fs, lufs=False)["spectrum_db"]
        spec_l = analyze_audio([sig_loud, sig_loud], fs, lufs=False)["spectrum_db"]
        self.assertEqual(spec_q, spec_l)

    def test_loudness_range_lu_and_max_short_term_lufs(self):
        import numpy as np

        fs = 44100
        # 1. Steady-state 6s sine wave -> ~0.0 LU loudness range and climax_headroom_db ~= 0.0 dB
        t6 = np.arange(6 * fs, dtype=np.float64) / fs
        steady = 0.2 * np.sin(2.0 * np.pi * 997.0 * t6)
        st_steady = analyze_audio([steady, steady], fs, lufs=True)
        self.assertLessEqual(st_steady["loudness_range_lu"], 0.2)
        self.assertNotIn("dynamic_range_db", st_steady)
        self.assertLessEqual(st_steady["climax_headroom_db"], 0.2)
        self.assertIsNotNone(st_steady["max_short_term_lufs"])
        self.assertAlmostEqual(st_steady["max_short_term_lufs"], st_steady["lufs"], delta=0.2)

        # 2. Two-part signal: 6s at amp=0.1 followed by 4s at amp=0.35 (~10.9 dB jump)
        t4 = np.arange(4 * fs, dtype=np.float64) / fs
        part1 = 0.1 * np.sin(2.0 * np.pi * 997.0 * t6)
        part2 = 0.35 * np.sin(2.0 * np.pi * 997.0 * t4)
        two_part = np.concatenate([part1, part2])
        st_dyn = analyze_audio([two_part, two_part], fs, lufs=True)
        self.assertGreater(st_dyn["loudness_range_lu"], 8.0)
        self.assertNotIn("dynamic_range_db", st_dyn)
        self.assertGreater(st_dyn["climax_headroom_db"], 5.0)
        self.assertIsNotNone(st_dyn["max_short_term_lufs"])
        self.assertGreater(st_dyn["max_short_term_lufs"], st_dyn["lufs"] + 1.0)

        # 3. EBU R128 -20 LU relative gate: a very quiet tail (-45 dBFS, >25 LU below the -14 LUFS main signal)
        # is excluded by the -20 LU relative gate so it does not artificially inflate loudness_range_lu (~36 LU ungated)
        quiet_tail = 0.003 * np.sin(2.0 * np.pi * 997.0 * t4)
        steady_with_tail = np.concatenate([steady, quiet_tail])
        st_gated = analyze_audio([steady_with_tail, steady_with_tail], fs, lufs=True)
        self.assertLess(st_gated["loudness_range_lu"], 7.5)
        self.assertNotIn("dynamic_range_db", st_gated)

        # 4. 2-second signal with lufs=False still computes loudness_range_lu via 1s RMS windows
        t1 = np.arange(fs, dtype=np.float64) / fs
        short_dyn = np.concatenate([
            0.1 * np.sin(2.0 * np.pi * 440.0 * t1),
            0.5 * np.sin(2.0 * np.pi * 440.0 * t1),
        ])
        st_short = analyze_audio([short_dyn, short_dyn], fs, lufs=False)
        self.assertIsNone(st_short["max_short_term_lufs"])
        self.assertGreater(st_short["loudness_range_lu"], 8.0)
        self.assertNotIn("dynamic_range_db", st_short)
        self.assertGreater(st_short["climax_headroom_db"], 2.0)

    def test_short_buffer_lufs_true_does_not_fallback_to_1s_rms(self):
        import numpy as np
        from monochord.check import check_script
        from monochord.loudness import _AudioTelemetryAccumulator

        fs = 44100

        def _make_two_level(seconds: float) -> np.ndarray:
            n = int(round(seconds * fs))
            half = n // 2
            t_a = np.arange(half, dtype=np.float64) / fs
            t_b = np.arange(n - half, dtype=np.float64) / fs
            return np.concatenate([
                0.08 * np.sin(2.0 * np.pi * 440.0 * t_a),
                0.45 * np.sin(2.0 * np.pi * 440.0 * t_b),
            ])

        def _stream_analyze(sig: np.ndarray, lufs: bool, chunk: int = 4096) -> dict:
            acc = _AudioTelemetryAccumulator(fs, channels=2, lufs=lufs, compute_diff=True)
            for s in range(0, len(sig), chunk):
                sl = sig[s : s + chunk]
                acc.feed_stereo(sl, sl)
            return acc.finalize()

        # 1. Buffers < 3.0s (1.5s, 2.5s) with lufs=True: no 3s short-term LUFS window exists,
        # so max_short_term_lufs is None and loudness_range_lu / climax_headroom_db are 0.0
        # (never synthesized from 1.0s unweighted raw-RMS fallback windows).
        for dur in (1.5, 2.5):
            sig = _make_two_level(dur)
            batch = analyze_audio([sig, sig], fs, lufs=True)
            stream = _stream_analyze(sig, lufs=True)
            self.assertEqual(batch, stream, f"batch vs stream mismatch for lufs=True at {dur}s")
            self.assertIsNotNone(batch["lufs"])
            self.assertIsNone(batch["max_short_term_lufs"])
            self.assertEqual(batch["loudness_range_lu"], 0.0)
            self.assertEqual(batch["climax_headroom_db"], 0.0)

            # With lufs=False, raw-RMS fallback remains active and batch/stream still agree.
            batch_nl = analyze_audio([sig, sig], fs, lufs=False)
            stream_nl = _stream_analyze(sig, lufs=False)
            self.assertEqual(batch_nl, stream_nl, f"batch vs stream mismatch for lufs=False at {dur}s")
            self.assertIsNone(batch_nl["max_short_term_lufs"])
            self.assertGreater(batch_nl["loudness_range_lu"], 0.0)

        # 2. Exact 3.0s buffer (single 3s short-term LUFS window): max_short_term_lufs is populated,
        # and single-window spread is 0.0 (no fallback to 1.0s raw RMS).
        sig_3s = _make_two_level(3.0)
        batch_3s = analyze_audio([sig_3s, sig_3s], fs, lufs=True)
        stream_3s = _stream_analyze(sig_3s, lufs=True)
        self.assertEqual(batch_3s, stream_3s)
        self.assertIsNotNone(batch_3s["max_short_term_lufs"])
        self.assertEqual(batch_3s["loudness_range_lu"], 0.0)
        self.assertEqual(batch_3s["climax_headroom_db"], 0.0)

        # 3. >= 3.1s (4.0s) dynamic buffer with lufs=True computes all three from 3s short-term LUFS.
        sig_4s = _make_two_level(4.0)
        batch_4s = analyze_audio([sig_4s, sig_4s], fs, lufs=True)
        stream_4s = _stream_analyze(sig_4s, lufs=True)
        self.assertEqual(batch_4s, stream_4s)
        self.assertIsNotNone(batch_4s["max_short_term_lufs"])
        self.assertGreater(batch_4s["loudness_range_lu"], 2.0)
        self.assertGreater(batch_4s["climax_headroom_db"], 1.0)

        # 4. Exact 1.5s section repro through both check --audio and render.
        with tempfile.TemporaryDirectory() as tmp:
            render_dir = os.path.join(tmp, "render")
            os.makedirs(render_dir, exist_ok=True)
            sp = os.path.join(tmp, "short_section.py")
            out_wav = os.path.join(render_dir, "t.wav")
            with open(sp, "w", encoding="utf-8") as f:
                f.write(
                    "from monochord import *\n"
                    f"with run_track({out_wav!r}, play_after=False):\n"
                    "    use_bpm(40)\n"
                    "    with section('short_1beat', beats=1):\n"
                    "        play('D4', synth='modal', partials=(1.0, 0.5), ratios=(1.0, 2.756),\n"
                    "             partial_decay=(2.4, 5.5), attack=0.002, sustain=0.2, release=0.72, amp=0.4)\n"
                    "        sleep(1)\n"
                )
            chk = check_script(sp, analyze_audio=True)
            ren = render_script(sp, output=out_wav, lufs=True, no_backup=True, no_midi=True)
            self.assertTrue(chk["ok"], chk)
            self.assertTrue(ren["ok"], ren)
            for label, rep in (("check", chk), ("render", ren)):
                t = rep["tracks"][0]
                sec = t["sections"][0]
                self.assertEqual(sec["name"], "short_1beat")
                for scope, obj in ((f"{label}.track", t), (f"{label}.section", sec)):
                    self.assertIsNotNone(obj["lufs"], scope)
                    self.assertIsNone(obj["max_short_term_lufs"], scope)
                    self.assertEqual(obj["loudness_range_lu"], 0.0, scope)
                    self.assertEqual(obj["climax_headroom_db"], 0.0, scope)
            for k in ("lufs", "loudness_range_lu", "climax_headroom_db", "max_short_term_lufs"):
                self.assertEqual(chk["tracks"][0][k], ren["tracks"][0][k])
                self.assertEqual(chk["tracks"][0]["sections"][0][k], ren["tracks"][0]["sections"][0][k])

    def test_stereo_correlation_overall_low_and_high(self):
        import numpy as np

        fs = 44100
        t = np.arange(fs, dtype=np.float64) / fs
        low_sig = 0.3 * np.sin(2.0 * np.pi * 100.0 * t)
        high_sig = 0.3 * np.sin(2.0 * np.pi * 4000.0 * t)
        mix = low_sig + high_sig

        # Identical L and R -> 1.0 across all three
        st_same = analyze_audio([mix, mix], fs, lufs=False)
        self.assertAlmostEqual(st_same["stereo_correlation"], 1.0, places=2)
        self.assertAlmostEqual(st_same["stereo_correlation_low"], 1.0, places=2)
        self.assertAlmostEqual(st_same["stereo_correlation_high"], 1.0, places=2)

        # Inverted R = -L -> -1.0 across all three
        st_inv = analyze_audio([mix, -mix], fs, lufs=False)
        self.assertAlmostEqual(st_inv["stereo_correlation"], -1.0, places=2)
        self.assertAlmostEqual(st_inv["stereo_correlation_low"], -1.0, places=2)
        self.assertAlmostEqual(st_inv["stereo_correlation_high"], -1.0, places=2)

        # Orthogonal L and R (sine vs cosine) -> ~0.0
        ortho_l = 0.3 * np.sin(2.0 * np.pi * 100.0 * t) + 0.3 * np.sin(2.0 * np.pi * 4000.0 * t)
        ortho_r = 0.3 * np.cos(2.0 * np.pi * 100.0 * t) + 0.3 * np.cos(2.0 * np.pi * 4000.0 * t)
        st_ortho = analyze_audio([ortho_l, ortho_r], fs, lufs=False)
        self.assertAlmostEqual(st_ortho["stereo_correlation"], 0.0, delta=0.05)
        self.assertAlmostEqual(st_ortho["stereo_correlation_low"], 0.0, delta=0.05)
        self.assertAlmostEqual(st_ortho["stereo_correlation_high"], 0.0, delta=0.05)

        # Frequency-split phase: in-phase 100 Hz bass + out-of-phase 4000 Hz highs
        split_l = low_sig + high_sig
        split_r = low_sig - high_sig
        st_split = analyze_audio([split_l, split_r], fs, lufs=False)
        self.assertGreater(st_split["stereo_correlation_low"], 0.95)
        self.assertLess(st_split["stereo_correlation_high"], -0.95)
        self.assertAlmostEqual(st_split["stereo_correlation"], 0.0, delta=0.05)

        # Mono audio -> 1.0 for all three
        st_mono = analyze_audio([mix], fs, lufs=False)
        self.assertEqual(st_mono["stereo_correlation"], 1.0)
        self.assertEqual(st_mono["stereo_correlation_low"], 1.0)
        self.assertEqual(st_mono["stereo_correlation_high"], 1.0)

    def test_stereo_correlation_hard_panned_single_channel(self):
        import numpy as np
        from monochord.loudness import (
            _AudioTelemetryAccumulator,
            analyze_pcm,
            check_mix_health_advisories,
        )

        fs = 44100
        t = np.arange(fs, dtype=np.float64) / fs
        low_sig = 0.4 * np.sin(2.0 * np.pi * 100.0 * t)
        high_sig = 0.4 * np.sin(2.0 * np.pi * 4000.0 * t)
        broad = 0.3 * np.sin(2.0 * np.pi * 100.0 * t) + 0.3 * np.sin(2.0 * np.pi * 4000.0 * t)
        zeros = np.zeros(fs, dtype=np.float64)

        def stream_analyze(ch_l, ch_r, chunk=2048):
            acc = _AudioTelemetryAccumulator(fs, channels=2, lufs=False)
            for s in range(0, len(ch_l), chunk):
                acc.feed_stereo(ch_l[s : s + chunk], ch_r[s : s + chunk])
            return acc.finalize()

        def pcm_analyze(ch_l, ch_r):
            inter = np.empty(2 * len(ch_l), dtype=np.int16)
            inter[0::2] = np.round(np.clip(ch_l, -1.0, 1.0) * 32767.0).astype(np.int16)
            inter[1::2] = np.round(np.clip(ch_r, -1.0, 1.0) * 32767.0).astype(np.int16)
            return analyze_pcm(inter, channels=2, fs=fs, lufs=False)

        # Hard-panned left and right for low (<200 Hz), high (>2 kHz), and broadband signals
        cases = [
            ("low_left", low_sig, zeros, 0.0, 0.0, 1.0),
            ("low_right", zeros, low_sig, 0.0, 0.0, 1.0),
            ("high_left", high_sig, zeros, 0.0, 1.0, 0.0),
            ("high_right", zeros, high_sig, 0.0, 1.0, 0.0),
            ("broad_left", broad, zeros, 0.0, 0.0, 0.0),
            ("broad_right", zeros, broad, 0.0, 0.0, 0.0),
        ]
        for label, ch_l, ch_r, exp_all, exp_low, exp_high in cases:
            for mode, st in [
                ("batch", analyze_audio([ch_l, ch_r], fs, lufs=False)),
                ("stream", stream_analyze(ch_l, ch_r)),
                ("pcm", pcm_analyze(ch_l, ch_r)),
            ]:
                with self.subTest(case=label, mode=mode):
                    self.assertEqual(st["stereo_correlation"], exp_all)
                    self.assertEqual(st["stereo_correlation_low"], exp_low)
                    self.assertEqual(st["stereo_correlation_high"], exp_high)

        # Completely silent stereo buffer -> 1.0 for all three (batch and streaming)
        for mode, st_sil in [
            ("batch", analyze_audio([zeros, zeros], fs, lufs=False)),
            ("stream", stream_analyze(zeros, zeros)),
        ]:
            with self.subTest(case="silent_stereo", mode=mode):
                self.assertEqual(st_sil["stereo_correlation"], 1.0)
                self.assertEqual(st_sil["stereo_correlation_low"], 1.0)
                self.assertEqual(st_sil["stereo_correlation_high"], 1.0)

        # Mono, identical dual-mono, and inverted stereo keep expected values across batch & streaming
        st_mono = analyze_audio([broad], fs, lufs=False)
        self.assertEqual(st_mono["stereo_correlation"], 1.0)
        self.assertEqual(st_mono["stereo_correlation_low"], 1.0)
        self.assertEqual(st_mono["stereo_correlation_high"], 1.0)

        for mode, st_same in [
            ("batch", analyze_audio([broad, broad], fs, lufs=False)),
            ("stream", stream_analyze(broad, broad)),
        ]:
            with self.subTest(case="dual_mono", mode=mode):
                self.assertEqual(st_same["stereo_correlation"], 1.0)
                self.assertEqual(st_same["stereo_correlation_low"], 1.0)
                self.assertEqual(st_same["stereo_correlation_high"], 1.0)

        for mode, st_inv in [
            ("batch", analyze_audio([broad, -broad], fs, lufs=False)),
            ("stream", stream_analyze(broad, -broad)),
        ]:
            with self.subTest(case="inverted", mode=mode):
                self.assertAlmostEqual(st_inv["stereo_correlation"], -1.0, places=2)
                self.assertAlmostEqual(st_inv["stereo_correlation_low"], -1.0, places=2)
                self.assertAlmostEqual(st_inv["stereo_correlation_high"], -1.0, places=2)

        # stereo_correlation == 0.0 must NOT trigger phase-cancellation advisories
        advisories = check_mix_health_advisories(
            {"peak": 0.4, "rms_db": -14.0, "stereo_correlation": 0.0},
            stems=[{"source": "lead", "peak": 0.4, "rms_db": -14.0, "stereo_correlation": 0.0}],
        )
        self.assertEqual(
            [w for w in advisories if "phase cancellation" in w or "stereo_correlation" in w],
            [],
        )


class TestScriptBackup(RenderCase):
    def test_backup_on_render_deduplication_edit_and_readme(self):
        import re
        from monochord import __version__

        body_v1 = "with run_track('x.wav', play_after=False):\n    play(60, release=0.05)\n"
        path = self.script(body_v1, name="song.py")
        backups_dir = os.path.join(self.tmp.name, "_backups")

        # 1. First render creates _backups/, README.md, and exactly one timestamped backup
        r1 = render_script(path, output=self.out("1.wav"), lufs=False)
        self.assertTrue(r1["ok"], r1)
        self.assertTrue(os.path.isdir(backups_dir))

        readme_path = os.path.join(backups_dir, "README.md")
        self.assertTrue(os.path.isfile(readme_path))
        expected_readme = (
            "Automatic copies of the script at each successful `monochord render`/`monochord run`, "
            "named `<stem>_<timestamp>_v<version>.py`. Restore one by copying it over `song.py`. "
            "Safe to delete.\n"
        )
        with open(readme_path, encoding="utf-8") as f:
            self.assertEqual(f.read(), expected_readme)

        # Write a sentinel into README.md to verify it is created once and not overwritten
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write("custom sentinel\n")

        py_backups = sorted(f for f in os.listdir(backups_dir) if f.endswith(".py"))
        self.assertEqual(len(py_backups), 1)
        pat = re.compile(rf"^song_(\d{{8}}-\d{{6}})_v{re.escape(__version__)}\.py$")
        self.assertRegex(py_backups[0], pat)
        with open(os.path.join(backups_dir, py_backups[0]), "rb") as f1, open(path, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

        # 2. Second identical render adds no new backup
        r2 = render_script(path, output=self.out("2.wav"), lufs=False)
        self.assertTrue(r2["ok"], r2)
        py_backups_after_same = sorted(f for f in os.listdir(backups_dir) if f.endswith(".py"))
        self.assertEqual(py_backups_after_same, py_backups)

        # 3. Edited script adds a new backup (even within the same second) and preserves README.md
        body_v2 = "with run_track('x.wav', play_after=False):\n    play(64, release=0.05)\n"
        self.script(body_v2, name="song.py")
        r3 = render_script(path, output=self.out("3.wav"), lufs=False)
        self.assertTrue(r3["ok"], r3)
        py_backups_after_edit = sorted(f for f in os.listdir(backups_dir) if f.endswith(".py"))
        self.assertEqual(len(py_backups_after_edit), 2)
        self.assertRegex(py_backups_after_edit[1], pat)
        self.assertGreater(py_backups_after_edit[1], py_backups_after_edit[0])
        with open(os.path.join(backups_dir, py_backups_after_edit[1]), "rb") as f1, open(path, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())
        with open(readme_path, encoding="utf-8") as f:
            self.assertEqual(f.read(), "custom sentinel\n")

        # 4. Pre-existing backup from an older version or another stem does not suppress backup for current stem+version
        other_script = self.script(body_v2, name="movement2.py")
        with open(os.path.join(backups_dir, "movement2_20990101-000000_v0.0.1.py"), "wb") as f:
            with open(other_script, "rb") as src:
                f.write(src.read())
        r4 = render_script(other_script, output=self.out("4.wav"), lufs=False)
        self.assertTrue(r4["ok"], r4)
        m2_backups = sorted(
            f for f in os.listdir(backups_dir)
            if f.startswith("movement2_") and f.endswith(f"_v{__version__}.py")
        )
        self.assertEqual(len(m2_backups), 1)

    def test_backup_on_monochord_run_and_skipped_on_check_or_failure(self):
        from monochord import __version__

        backups_dir = os.path.join(self.tmp.name, "_backups")

        # 1. Failing render adds no backup
        bad_path = self.script("1/0\n", name="bad.py")
        r_bad = render_script(bad_path, output=self.out("bad.wav"), lufs=False)
        self.assertFalse(r_bad["ok"])
        self.assertFalse(os.path.exists(backups_dir))

        # 2. `monochord check` adds no backup
        good_body = "with run_track('run_out.wav', play_after=False):\n    play(60, release=0.05)\n"
        good_path = self.script(good_body, name="song.py")
        chk = check_script(good_path)
        self.assertTrue(chk["ok"])
        self.assertFalse(os.path.exists(backups_dir))

        # 3. Direct `run_track` execution (outside `monochord render`/`monochord run`) adds no backup
        from contextlib import redirect_stderr
        prev_cwd = os.getcwd()
        try:
            os.chdir(self.tmp.name)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                with api.run_track(self.out("direct.wav"), play_after=False):
                    api.play(60, release=0.05)
        finally:
            os.chdir(prev_cwd)
        self.assertFalse(os.path.exists(backups_dir))

        # 3b. `monochord run` on a script without `run_track` or with `run_track(None)` adds no backup
        no_wav_path = self.script("with run_track(None, play_after=False):\n    play(60, release=0.05)\n", name="nowav.py")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc_nowav = cli_main(["run", "--no-play", no_wav_path])
        self.assertEqual(rc_nowav, 0)
        self.assertFalse(os.path.exists(backups_dir))

        # 4. `monochord run` writes a backup on success when a master WAV was written
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc = cli_main(["run", "--no-play", good_path])
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.isdir(backups_dir))
        py_backups = sorted(f for f in os.listdir(backups_dir) if f.endswith(".py"))
        self.assertEqual(len(py_backups), 1)
        self.assertTrue(py_backups[0].startswith("song_"))
        self.assertTrue(py_backups[0].endswith(f"_v{__version__}.py"))

        # 5. Failing `monochord run` adds no backup
        fail_run_path = self.script("raise RuntimeError('boom')\n", name="fail_run.py")
        with self.assertRaises(RuntimeError):
            cli_main(["run", "--no-play", fail_run_path])
        self.assertEqual(
            [f for f in os.listdir(backups_dir) if f.startswith("fail_run_")],
            [],
        )

    def test_failed_backup_warns_and_does_not_fail_render(self):
        sub_dir = os.path.join(self.tmp.name, "ro_proj")
        os.makedirs(sub_dir)
        script_path = os.path.join(sub_dir, "song.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write("from monochord import *\nwith run_track('x.wav', play_after=False):\n    play(60, release=0.05)\n")

        out_wav = self.out("ro_out.wav")
        os.chmod(sub_dir, 0o555)
        self.addCleanup(lambda: os.chmod(sub_dir, 0o755))

        report = render_script(script_path, output=out_wav, lufs=False)
        self.assertTrue(report["ok"], report)
        self.assertTrue(os.path.isfile(out_wav))
        backup_warnings = [w for w in report["warnings"] if "_backups" in w]
        self.assertEqual(len(backup_warnings), 1, report["warnings"])

    def test_erofs_backup_fails_render_and_run(self):
        import errno
        from contextlib import redirect_stderr
        from unittest.mock import patch

        sub_dir = os.path.join(self.tmp.name, "mvt5_symbiosis")
        os.makedirs(sub_dir)
        out_wav = os.path.join(self.tmp.name, "mvt5_symbiosis.wav")
        script_path = os.path.join(sub_dir, "song.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(
                "import os\nfrom monochord import *\n"
                "OUTPUT_WAV = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'mvt5_symbiosis.wav'))\n"
                "with run_track(OUTPUT_WAV, play_after=False):\n"
                "    play(60, release=0.05)\n"
            )

        backups_dir = os.path.join(sub_dir, "_backups")
        real_makedirs = os.makedirs

        def _makedirs_erofs(name, mode=0o777, exist_ok=False):
            if os.path.abspath(name).startswith(os.path.abspath(backups_dir)):
                raise OSError(errno.EROFS, os.strerror(errno.EROFS), name)
            return real_makedirs(name, mode=mode, exist_ok=exist_ok)

        with patch("os.makedirs", side_effect=_makedirs_erofs):
            report = render_script(script_path, lufs=False)
            self.assertFalse(report["ok"], report)
            self.assertTrue(any("_backups" in e.get("message", "") for e in report["errors"]), report["errors"])
            self.assertTrue(any("--no-backup" in e.get("message", "") for e in report["errors"]), report["errors"])

            # With --no-backup / no_backup=True, EROFS on _backups/ is bypassed and render succeeds
            rep_nb = render_script(script_path, lufs=False, no_backup=True)
            self.assertTrue(rep_nb["ok"], rep_nb)

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_render_nb = cli_main(["render", "--no-lufs", "--no-backup", script_path])
            self.assertEqual(rc_render_nb, 0)

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_run_nb = cli_main(["run", "--no-play", "--no-backup", "--json", script_path])
            self.assertEqual(rc_run_nb, 0)

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_render = cli_main(["render", "--no-lufs", script_path])
            self.assertEqual(rc_render, 1)

            buf_json = io.StringIO()
            with redirect_stdout(buf_json), redirect_stderr(io.StringIO()):
                rc_render_json = cli_main(["render", "--no-lufs", "--json", script_path])
            self.assertEqual(rc_render_json, 1)
            self.assertIn("--no-backup", buf_json.getvalue())

            err_run = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err_run):
                rc_run = cli_main(["run", "--no-play", "--json", script_path])
            self.assertEqual(rc_run, 1)
            self.assertIn("--no-backup", err_run.getvalue())

            with self.assertRaises(OSError) as ctx_run_plain:
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    cli_main(["run", "--no-play", script_path])
            self.assertEqual(ctx_run_plain.exception.errno, errno.EROFS)
            self.assertIn("--no-backup", str(ctx_run_plain.exception))

            import runpy
            other_tmp = os.path.join(self.tmp.name, "isolated_tmp")
            os.makedirs(other_tmp, exist_ok=True)
            with patch("tempfile.gettempdir", return_value=other_tmp):
                with self.assertRaises(OSError) as ctx:
                    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                        runpy.run_path(script_path, run_name="__main__")
                self.assertEqual(ctx.exception.errno, errno.EROFS)
                self.assertIn("--no-backup", str(ctx.exception))

        # Also verify when `_backups/` and `README.md` already exist on a read-only mount and writing a new backup hits EROFS
        rep_initial = render_script(script_path, lufs=False)
        self.assertTrue(rep_initial["ok"], rep_initial)
        self.assertTrue(os.path.isdir(backups_dir))
        with open(script_path, "a", encoding="utf-8") as f:
            f.write("    play(64, release=0.05)\n")

        real_open = open

        def _open_erofs(file, mode="r", *args, **kwargs):
            if ("w" in mode or "a" in mode) and os.path.abspath(str(file)).startswith(os.path.abspath(backups_dir)):
                raise OSError(errno.EROFS, os.strerror(errno.EROFS), str(file))
            return real_open(file, mode, *args, **kwargs)

        with patch("builtins.open", side_effect=_open_erofs):
            report_existing = render_script(script_path, lufs=False)
            self.assertFalse(report_existing["ok"], report_existing)
            self.assertTrue(
                any("_backups" in e.get("message", "") and "--no-backup" in e.get("message", "") for e in report_existing["errors"]),
                report_existing["errors"],
            )

    def test_render_output_elsewhere_midi_no_midi_no_backup_and_dotfiles(self):
        import runpy
        from contextlib import redirect_stderr
        from unittest.mock import patch

        proj_dir = os.path.join(self.tmp.name, "vitrine_proj")
        elsewhere_dir = os.path.join(self.tmp.name, "elsewhere")
        os.makedirs(proj_dir, exist_ok=True)
        os.makedirs(elsewhere_dir, exist_ok=True)

        script_path = os.path.join(proj_dir, "s.py")
        body = (
            "from monochord import *\n"
            "with run_track('render/s.wav', play_after=False, midi='render/s.mid'):\n"
            "    with section('a', beats=1):\n"
            "        play(60, release=0.05)\n"
            "    with section('b', beats=1):\n"
            "        play(64, release=0.05)\n"
        )
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(body)

        # 1. `monochord render s.py --section b -o /elsewhere/ex.wav --no-backup --json`
        # writes `s.mid` next to `-o` and writes NOTHING inside `proj_dir`
        ex_wav = os.path.join(elsewhere_dir, "ex.wav")
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(io.StringIO()):
            rc = cli_main([
                "render",
                script_path,
                "--section",
                "b",
                "-o",
                ex_wav,
                "--no-backup",
                "--no-lufs",
                "--json",
            ])
        self.assertEqual(rc, 0, buf.getvalue())
        rep = json.loads(buf.getvalue())
        self.assertTrue(rep["ok"], rep)
        self.assertTrue(os.path.isfile(ex_wav))
        expected_mid = os.path.join(elsewhere_dir, "s.mid")
        self.assertTrue(os.path.isfile(expected_mid))
        self.assertEqual(rep["tracks"][0]["midi"], os.path.abspath(expected_mid))
        self.assertEqual(os.listdir(proj_dir), ["s.py"])

        # 2. `--no-midi` skips MIDI export completely
        ex_nomidi_wav = os.path.join(elsewhere_dir, "ex_nomidi.wav")
        os.remove(expected_mid)
        buf2 = io.StringIO()
        with redirect_stdout(buf2), redirect_stderr(io.StringIO()):
            rc2 = cli_main([
                "render",
                script_path,
                "--section",
                "b",
                "-o",
                ex_nomidi_wav,
                "--no-midi",
                "--no-backup",
                "--no-lufs",
                "--json",
            ])
        self.assertEqual(rc2, 0, buf2.getvalue())
        rep2 = json.loads(buf2.getvalue())
        self.assertTrue(rep2["ok"], rep2)
        self.assertTrue(os.path.isfile(ex_nomidi_wav))
        self.assertFalse(os.path.exists(expected_mid))
        self.assertIsNone(rep2["tracks"][0]["midi"])
        self.assertEqual(os.listdir(proj_dir), ["s.py"])

        # 3. Dot-file scripts (`.audit_*.py`) skip `_backups/` automatically across render, run, and direct python execution
        dot_script = os.path.join(proj_dir, ".audit_p01.py")
        dot_wav = os.path.join(elsewhere_dir, "dot_out.wav")
        with open(dot_script, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track({dot_wav!r}, play_after=False):\n"
                "    play(60, release=0.05)\n"
            )
        rep_dot = render_script(dot_script, output=dot_wav, lufs=False)
        self.assertTrue(rep_dot["ok"], rep_dot)
        self.assertFalse(os.path.exists(os.path.join(proj_dir, "_backups")))

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc_dot_run = cli_main(["run", "--no-play", dot_script])
        self.assertEqual(rc_dot_run, 0)
        self.assertFalse(os.path.exists(os.path.join(proj_dir, "_backups")))

        other_tmp = os.path.join(self.tmp.name, "isolated_tmp2")
        os.makedirs(other_tmp, exist_ok=True)
        with patch("tempfile.gettempdir", return_value=other_tmp):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                runpy.run_path(dot_script, run_name="__main__")
        self.assertFalse(os.path.exists(os.path.join(proj_dir, "_backups")))

    def test_direct_python_script_execution_writes_backup(self):
        import runpy
        from contextlib import redirect_stderr
        from unittest.mock import patch
        from monochord import __version__

        proj_dir = os.path.join(self.tmp.name, "mvt2_glass_towers")
        os.makedirs(proj_dir)
        out_wav = os.path.join(self.tmp.name, "mvt2_glass_towers.wav")
        script_path = os.path.join(proj_dir, "song.py")
        body_v1 = (
            "from monochord import *\n"
            f"with run_track({out_wav!r}, play_after=False):\n"
            "    play(60, release=0.05)\n"
        )
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(body_v1)

        backups_dir = os.path.join(proj_dir, "_backups")

        # 1. Script inside tempfile.gettempdir() does NOT create _backups/ on direct execution
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            runpy.run_path(script_path, run_name="__main__")
        self.assertFalse(os.path.exists(backups_dir))

        # 2. Direct `python song.py` execution outside tempfile.gettempdir() writes _backups/
        other_tmp = os.path.join(self.tmp.name, "isolated_tmp")
        os.makedirs(other_tmp, exist_ok=True)
        with patch("tempfile.gettempdir", return_value=other_tmp):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                runpy.run_path(script_path, run_name="__main__")
            self.assertTrue(os.path.isdir(backups_dir))
            self.assertTrue(os.path.isfile(os.path.join(backups_dir, "README.md")))
            py_backups = sorted(f for f in os.listdir(backups_dir) if f.endswith(".py"))
            self.assertEqual(len(py_backups), 1)
            self.assertTrue(py_backups[0].startswith("song_"))
            self.assertTrue(py_backups[0].endswith(f"_v{__version__}.py"))

            # 3. Second identical direct run deduplicates
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                runpy.run_path(script_path, run_name="__main__")
            self.assertEqual(
                sorted(f for f in os.listdir(backups_dir) if f.endswith(".py")),
                py_backups,
            )

            # 4. Edited script (including `run_track` inside a `def main():` helper) adds a new backup on direct run
            body_v2 = (
                "from monochord import *\n"
                "def main():\n"
                f"    with run_track({out_wav!r}, play_after=False):\n"
                "        play(64, release=0.05)\n"
                "main()\n"
            )
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(body_v2)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                runpy.run_path(script_path, run_name="__main__")
            py_backups_v2 = sorted(f for f in os.listdir(backups_dir) if f.endswith(".py"))
            self.assertEqual(len(py_backups_v2), 2)

            # 5. Internal tools (`audition`, `compare`) that render via `run_track` never create `_backups/`
            from monochord.audition import render_audition_item
            aud_dir = os.path.join(self.tmp.name, "aud_dir")
            os.makedirs(aud_dir, exist_ok=True)
            aud_wav = os.path.join(aud_dir, "aud.wav")
            render_audition_item("sine", output_file=aud_wav, play_after=False)
            self.assertFalse(os.path.exists(os.path.join(aud_dir, "_backups")))

    def test_rendering_or_running_backup_does_not_create_nested_backups(self):
        import runpy
        from contextlib import redirect_stderr
        from unittest.mock import patch

        backups_dir = os.path.join(self.tmp.name, "_backups")
        os.makedirs(backups_dir, exist_ok=True)
        out_wav = self.out("from_backup.wav")
        backup_script_path = os.path.join(backups_dir, "song_20261104-070218_v0.10.0.py")
        with open(backup_script_path, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track({out_wav!r}, play_after=False):\n"
                "    play(60, release=0.05)\n"
            )

        nested_backups_dir = os.path.join(backups_dir, "_backups")

        # 1. `monochord render _backups/song_...py` does not create `_backups/_backups/`
        rep = render_script(backup_script_path, output=out_wav, lufs=False)
        self.assertTrue(rep["ok"], rep)
        self.assertFalse(os.path.exists(nested_backups_dir))
        self.assertEqual(os.listdir(backups_dir), ["song_20261104-070218_v0.10.0.py"])

        # 2. `monochord run _backups/song_...py` does not create `_backups/_backups/`
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc = cli_main(["run", "--no-play", backup_script_path])
        self.assertEqual(rc, 0)
        self.assertFalse(os.path.exists(nested_backups_dir))
        self.assertEqual(os.listdir(backups_dir), ["song_20261104-070218_v0.10.0.py"])

        # 3. Direct `python _backups/song_...py` execution does not create `_backups/_backups/`
        other_tmp = os.path.join(self.tmp.name, "isolated_tmp")
        os.makedirs(other_tmp, exist_ok=True)
        with patch("tempfile.gettempdir", return_value=other_tmp):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                runpy.run_path(backup_script_path, run_name="__main__")
        self.assertFalse(os.path.exists(nested_backups_dir))
        self.assertEqual(os.listdir(backups_dir), ["song_20261104-070218_v0.10.0.py"])


    def test_render_report_seed_matches_use_random_seed(self):
        # 1. use_random_seed(1931) inside run_track
        p_in = self.script(
            "with run_track('in.wav', play_after=False):\n"
            "    use_random_seed(1931)\n"
            "    play(choose([60, 64, 67]), release=0.05)\n",
            name="seed_inside.py",
        )
        rep_in = render_script(p_in, output=self.out("in.wav"), lufs=False)
        self.assertTrue(rep_in["ok"], rep_in)
        self.assertEqual(rep_in["seed"], 1931)
        self.assertEqual(rep_in["tracks"][0]["seed"], 1931)
        self.assertIn("(seed 1931)", format_render_report(rep_in))

        # 2. use_random_seed(1931) at top level before run_track
        p_pre = self.script(
            "use_random_seed(1931)\n"
            "with run_track('pre.wav', play_after=False):\n"
            "    play(choose([60, 64, 67]), release=0.05)\n",
            name="seed_pre.py",
        )
        rep_pre = render_script(p_pre, output=self.out("pre.wav"), lufs=False)
        self.assertTrue(rep_pre["ok"], rep_pre)
        self.assertEqual(rep_pre["seed"], 1931)
        self.assertEqual(rep_pre["tracks"][0]["seed"], 1931)

    def test_quickfix_16_report_fields_render(self):
        # 1. render_script reports non-null estimated_render_seconds on report and track,
        #    and fills lufs on audible stems and threads when lufs=True (None when lufs=False or silent)
        stems_dir = os.path.join(self.tmp.name, "qf16_stems")
        p_stems = self.script(
            "with run_track('qf16.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    @in_thread(name='lead')\n"
            "    def lead():\n"
            "        play(60, amp=0.4, sustain=1.0, release=0.2)\n"
            "        sleep(1.2)\n"
            "    @in_thread(name='silent_th')\n"
            "    def silent_th():\n"
            "        play(60, amp=0.0, sustain=1.0, release=0.2)\n"
            "        sleep(1.2)\n"
            "    play(48, amp=0.3, sustain=1.0, release=0.2)\n"
            "    sleep(1.2)\n",
            name="qf16_stems.py",
        )
        rep = render_script(p_stems, output=self.out("qf16.wav"), stems_dir=stems_dir, lufs=True)
        self.assertTrue(rep["ok"], rep)
        self.assertIsNotNone(rep.get("estimated_render_seconds"))
        self.assertGreater(rep["estimated_render_seconds"], 0.0)
        t = rep["tracks"][0]
        self.assertIsNotNone(t.get("estimated_render_seconds"))
        self.assertGreater(t["estimated_render_seconds"], 0.0)
        self.assertEqual(t["sections"], [])

        stems_by_src = {s["source"]: s for s in t["stems"]}
        for src in ("lead", "main"):
            self.assertIn("lufs", stems_by_src[src])
            self.assertIsNotNone(stems_by_src[src]["lufs"], f"stem {src} lufs should not be None")
            self.assertLess(stems_by_src[src]["lufs"], 0.0)
        self.assertIn("lufs", stems_by_src["silent_th"])
        self.assertIsNone(stems_by_src["silent_th"]["lufs"])

        threads_by_name = {th["thread"]: th for th in t["threads"]}
        for th_name in ("lead", "main"):
            self.assertIn("lufs", threads_by_name[th_name])
            self.assertIsNotNone(threads_by_name[th_name]["lufs"], f"thread {th_name} lufs should not be None")
            self.assertLess(threads_by_name[th_name]["lufs"], 0.0)
        self.assertIn("lufs", threads_by_name["silent_th"])
        self.assertIsNone(threads_by_name["silent_th"]["lufs"])

        # With lufs=False, lufs key is present and None on stems and threads
        rep_nolufs = render_script(
            p_stems, output=self.out("qf16_nolufs.wav"), stems_dir=stems_dir, lufs=False
        )
        self.assertTrue(rep_nolufs["ok"], rep_nolufs)
        for s in rep_nolufs["tracks"][0]["stems"]:
            self.assertIn("lufs", s)
            self.assertIsNone(s["lufs"])
        for th in rep_nolufs["tracks"][0]["threads"]:
            self.assertIn("lufs", th)
            self.assertIsNone(th["lufs"])

        # 2. Excerpt render (--section b): skipped section 'a' has None for pre_limiter_peak,
        #    climax_headroom_db, peak_db, rms_db, lufs, loudness_range_lu, etc.
        p_sec = self.script(
            "with run_track('qf16_sec.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    with section('a', beats=2):\n"
            "        play(60, amp=0.5, sustain=1.5, release=0.2)\n"
            "        sleep(2)\n"
            "    with section('b', beats=2):\n"
            "        play(67, amp=0.5, sustain=1.5, release=0.2)\n"
            "        sleep(2)\n",
            name="qf16_sec.py",
        )
        rep_exc = render_script(p_sec, output=self.out("qf16_sec.wav"), section="b", lufs=True)
        self.assertTrue(rep_exc["ok"], rep_exc)
        secs = {s["name"]: s for s in rep_exc["tracks"][0]["sections"]}
        sec_a = secs["a"]
        sec_b = secs["b"]
        for audio_key in (
            "peak_db",
            "true_peak_db",
            "rms_db",
            "lufs",
            "pre_limiter_peak",
            "peak_seconds",
            "peak_beat",
            "spectrum_db",
            "loudness_range_lu",
            "climax_headroom_db",
            "max_short_term_lufs",
            "stereo_correlation",
            "stereo_correlation_low",
            "stereo_correlation_high",
            "gain_reduction_db",
            "distortion_db",
        ):
            self.assertIn(audio_key, sec_a)
            self.assertIsNone(sec_a[audio_key], f"skipped section 'a' {audio_key} must be None")
        self.assertNotIn("dynamic_range_db", sec_a)
        self.assertNotIn("dynamic_range_db", sec_b)
        # Event-based metrics on skipped section 'a' are still populated
        self.assertEqual(sec_a["max_polyphony"], 1)
        # Rendered section 'b' has measured audio fields
        self.assertIsNotNone(sec_b["lufs"])
        self.assertIsNotNone(sec_b["pre_limiter_peak"])
        self.assertGreater(sec_b["pre_limiter_peak"], 0.0)
        self.assertIsNotNone(sec_b["climax_headroom_db"])
        self.assertIsNotNone(sec_b["peak_db"])
        self.assertIsNotNone(sec_b["true_peak_db"])
        self.assertGreaterEqual(sec_b["true_peak_db"], sec_b["peak_db"])
        self.assertIsNotNone(sec_b["rms_db"])
        # format_render_report handles skipped sections cleanly
        formatted = format_render_report(rep_exc)
        self.assertIn("section a:", formatted)
        self.assertIn("section b:", formatted)

    def test_dynamic_range_db_removed_from_all_reports(self):
        from monochord.check import check_script
        from monochord.compare import compare_mix_wav
        from monochord.stitch import stitch_movements

        def _assert_no_dynamic_range_db(obj, path="root"):
            if isinstance(obj, dict):
                self.assertNotIn("dynamic_range_db", obj, f"found dynamic_range_db at {path}")
                for k, v in obj.items():
                    _assert_no_dynamic_range_db(v, f"{path}.{k}")
            elif isinstance(obj, (list, tuple)):
                for i, v in enumerate(obj):
                    _assert_no_dynamic_range_db(v, f"{path}[{i}]")

        script_path = self.script(TestRender.BODY, name="qf21.py")
        out_wav = self.out("qf21.wav")
        stems_dir = os.path.join(self.tmp.name, "qf21_stems")

        chk_dry = check_script(script_path, analyze_audio=False)
        _assert_no_dynamic_range_db(chk_dry, "check_dry")

        chk_audio = check_script(script_path, analyze_audio=True)
        _assert_no_dynamic_range_db(chk_audio, "check_audio")

        ren_rep = render_script(script_path, output=out_wav, stems_dir=stems_dir)
        _assert_no_dynamic_range_db(ren_rep, "render")

        cmp_rep = compare_mix_wav(out_wav, out_wav)
        _assert_no_dynamic_range_db(cmp_rep, "compare_mix")

        suite_wav = self.out("qf21_suite.wav")
        st_rep = stitch_movements([out_wav, out_wav], output_path=suite_wav, overlap=0.0)
        _assert_no_dynamic_range_db(st_rep, "stitch")

    def test_true_peak_db_bs1770_isp_monotonicity_and_chunk_continuity(self):
        from monochord.loudness import _AudioTelemetryAccumulator, analyze_audio, analyze_pcm, analyze_wav

        sr = 44100
        n = 4096
        idx = np.arange(n, dtype=np.float64)

        # 1. Priority 3.6 criterion: fs/4 sine at 45 deg phase reads +3.0 dB over sample peak
        #    Sample values are +/- 0.5 * cos(pi/4) = +/- 0.35355 (-9.0 dBFS); true peak is 0.5 (-6.0 dBTP).
        taper = np.ones(n, dtype=np.float64)
        ramp = np.sin(0.5 * math.pi * np.arange(64, dtype=np.float64) / 64.0) ** 2
        taper[:64] = ramp
        taper[-64:] = ramp[::-1]
        isp = 0.5 * taper * np.cos(0.5 * math.pi * idx + 0.25 * math.pi)
        st_float = analyze_audio([isp, isp], sr, lufs=False)
        self.assertAlmostEqual(st_float["peak_db"], -9.0, places=1)
        self.assertAlmostEqual(st_float["true_peak_db"], -6.0, places=1)
        self.assertAlmostEqual(st_float["true_peak_db"] - st_float["peak_db"], 3.0, delta=0.15)

        # Verify through 16-bit PCM and WAV paths too
        isp_i16 = np.round(np.clip(isp, -1.0, 0.999969) * 32767.0).astype("<i2")
        interleaved = np.empty(2 * n, dtype="<i2")
        interleaved[0::2] = isp_i16
        interleaved[1::2] = isp_i16
        st_pcm = analyze_pcm(interleaved, 2, sr, lufs=False)
        self.assertAlmostEqual(st_pcm["true_peak_db"] - st_pcm["peak_db"], 3.0, delta=0.15)

        isp_wav = self.out("isp_fs4.wav")
        with wave.open(isp_wav, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(interleaved.tobytes())
        st_wav = analyze_wav(isp_wav, lufs=False)
        self.assertAlmostEqual(st_wav["true_peak_db"] - st_wav["peak_db"], 3.0, delta=0.15)

        # 2. Monotonicity (`true_peak_db >= peak_db`) across diverse signals
        rng = np.random.default_rng(12345)
        imp_start = np.zeros(256, dtype=np.float64)
        imp_start[0] = 0.75
        imp_mid = np.zeros(256, dtype=np.float64)
        imp_mid[128] = -0.75
        imp_end = np.zeros(256, dtype=np.float64)
        imp_end[-1] = 0.75
        sparse_imp = np.zeros(sr * 2, dtype=np.float64)
        sparse_imp[100] = 2e-5  # peak > 1e-6 while RMS <= 1e-6
        dc = np.full(512, 0.42, dtype=np.float64)
        square = np.where((np.arange(512) // 4) % 2 == 0, 0.6, -0.6)
        noise = 0.35 * rng.standard_normal(2048)
        sine_low = 0.8 * np.sin(2.0 * math.pi * 440.0 * np.arange(2048) / sr)

        for label, sig in (
            ("empty", np.zeros(0, dtype=np.float64)),
            ("zeros", np.zeros(512, dtype=np.float64)),
            ("imp_start", imp_start),
            ("imp_mid", imp_mid),
            ("imp_end", imp_end),
            ("sparse_imp", sparse_imp),
            ("dc", dc),
            ("square", square),
            ("noise", noise),
            ("sine_low", sine_low),
        ):
            with self.subTest(signal=label):
                res = analyze_audio([sig, sig], sr, lufs=False)
                keys = list(res.keys())
                self.assertEqual(keys[keys.index("peak_db") + 1], "true_peak_db")
                self.assertGreaterEqual(res["true_peak_db"], res["peak_db"])
                if label in ("empty", "zeros"):
                    self.assertEqual(res["peak_db"], -120.0)
                    self.assertEqual(res["true_peak_db"], -120.0)
        # Square wave Gibbs overshoot > sample peak
        sq_res = analyze_audio([square, square], sr, lufs=False)
        self.assertGreater(sq_res["true_peak_db"], sq_res["peak_db"] + 1.0)

        # NaN and Inf match peak_db
        nan_sig = np.array([0.1, float("nan"), 0.2], dtype=np.float64)
        nan_res = analyze_audio([nan_sig, nan_sig], sr, lufs=False)
        self.assertTrue(math.isnan(nan_res["peak_db"]))
        self.assertTrue(math.isnan(nan_res["true_peak_db"]))
        inf_sig = np.array([0.1, float("inf"), 0.2], dtype=np.float64)
        inf_res = analyze_audio([inf_sig, inf_sig], sr, lufs=False)
        self.assertTrue(math.isinf(inf_res["peak_db"]))
        self.assertTrue(math.isinf(inf_res["true_peak_db"]))

        # 3. Streaming continuity across chunk boundaries, feed_zeros, and final-sample flush
        #    Construct a signal whose ISP happens right across index 64 and right before zeros at index 128
        sig_l = np.zeros(256, dtype=np.float64)
        sig_r = np.zeros(256, dtype=np.float64)
        sig_l[60:64] = [0.5, 0.5, 0.5, 0.5]
        sig_l[64:68] = [-0.5, -0.5, -0.5, -0.5]
        # Second burst at the very end of non-zero region (124..128) followed by zeros (128..256)
        sig_r[124:128] = [0.6, 0.6, -0.6, 0.6]
        ref_acc = _AudioTelemetryAccumulator(sr, channels=2, lufs=False)
        ref_acc.feed_stereo(sig_l, sig_r)
        ref_res = ref_acc.finalize()

        for step_sz in (1, 3, 7, 11, 12, 64):
            acc = _AudioTelemetryAccumulator(sr, channels=2, lufs=False)
            for s in range(0, 128, step_sz):
                e = min(128, s + step_sz)
                acc.feed_stereo(sig_l[s:e], sig_r[s:e])
            acc.feed_zeros(128)
            chunk_res = acc.finalize()
            self.assertAlmostEqual(acc.true_peak, ref_acc.true_peak, places=12)
            self.assertEqual(chunk_res["true_peak_db"], ref_res["true_peak_db"])

        # Finalize right at index 128 (without feed_zeros) flushes the 11-sample FIR tail identically
        tail_acc = _AudioTelemetryAccumulator(sr, channels=2, lufs=False)
        tail_acc.feed_stereo(sig_l[:128], sig_r[:128])
        tail_res = tail_acc.finalize()
        self.assertEqual(tail_res["true_peak_db"], ref_res["true_peak_db"])
        # Calling finalize() a second time is idempotent
        self.assertEqual(tail_acc.finalize()["true_peak_db"], ref_res["true_peak_db"])

        # Mono feed_channels with silent middle chunk (exercises _use_step_lufs=True zero chunk path)
        mono_acc = _AudioTelemetryAccumulator(sr, channels=1, lufs=True)
        mono_acc.feed_channels([sig_r[:128]])
        mono_acc.feed_channels([np.zeros(128, dtype=np.float64)])
        mono_res = mono_acc.finalize()
        self.assertEqual(mono_res["true_peak_db"], ref_res["true_peak_db"])

    def test_true_peak_db_in_render_check_sections_stems_threads_and_buses(self):
        from monochord.check import check_script, format_report

        # Write a short fs/4 45-deg ISP sample so sample playback produces a clear +3 dB true-peak delta
        sr = 44100
        n = 4410  # 0.1 s
        taper = np.ones(n, dtype=np.float64)
        ramp = np.sin(0.5 * math.pi * np.arange(64, dtype=np.float64) / 64.0) ** 2
        taper[:64] = ramp
        taper[-64:] = ramp[::-1]
        isp = 0.5 * taper * np.cos(0.5 * math.pi * np.arange(n, dtype=np.float64) + 0.25 * math.pi)
        isp_i16 = np.round(isp * 32767.0).astype("<i2")
        samp_dir = os.path.join(self.tmp.name, "samples")
        os.makedirs(samp_dir, exist_ok=True)
        isp_samp_path = os.path.join(samp_dir, "isp_tone.wav")
        with wave.open(isp_samp_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(isp_i16.tobytes())

        script_body = (
            "from monochord import bus\n"
            "with run_track('tp_rep.wav', play_after=False):\n"
            f"    use_sample_dir({samp_dir!r})\n"
            "    use_bpm(120)\n"
            "    with bus('aux', fx=fx('pan', pan=0.2), send=0.25):\n"
            "        @in_thread(name='isp_part')\n"
            "        def isp_part():\n"
            "            sample('isp_tone', amp=1.0, send=0.0)\n"
            "        @in_thread(name='silent_part')\n"
            "        def silent_part():\n"
            "            play(60, amp=0.0, release=0.1)\n"
            "        with section('active_sec', beats=1):\n"
            "            play(60, synth='sine', amp=0.2, sustain=0.2, release=0.1)\n"
            "            sleep(1)\n"
            "        with section('silent_sec', beats=1):\n"
            "            sleep(1)\n"
        )
        sp = self.script(script_body, name="tp_rep.py")
        out_wav = self.out("tp_rep.wav")
        stems_dir = os.path.join(self.tmp.name, "tp_stems")

        # 1. Dry check sets true_peak_db=None right next to peak_db=None
        chk_dry = check_script(sp, analyze_audio=False)
        self.assertTrue(chk_dry["ok"], chk_dry)
        t_dry = chk_dry["tracks"][0]
        dry_keys = list(t_dry.keys())
        self.assertEqual(dry_keys[dry_keys.index("peak_db") + 1], "true_peak_db")
        self.assertIsNone(t_dry["peak_db"])
        self.assertIsNone(t_dry["true_peak_db"])

        # 2. Audio check and full render with stems agree and place true_peak_db next to peak_db everywhere
        chk_aud = check_script(sp, analyze_audio=True)
        self.assertTrue(chk_aud["ok"], chk_aud)
        ren = render_script(sp, output=out_wav, stems_dir=stems_dir, bus_stems=True)
        self.assertTrue(ren["ok"], ren)

        t_chk = chk_aud["tracks"][0]
        t_ren = ren["tracks"][0]
        self.assertEqual(t_chk["true_peak_db"], t_ren["true_peak_db"])
        self.assertGreater(t_ren["true_peak_db"], t_ren["peak_db"] + 1.5)

        for label, rep_t in (("check_audio", t_chk), ("render", t_ren)):
            t_keys = list(rep_t.keys())
            self.assertEqual(t_keys[t_keys.index("peak_db") + 1], "true_peak_db", label)
            self.assertGreaterEqual(rep_t["true_peak_db"], rep_t["peak_db"])

            secs = {s["name"]: s for s in rep_t["sections"]}
            for s_name, s_dict in secs.items():
                s_keys = list(s_dict.keys())
                self.assertEqual(s_keys[s_keys.index("peak_db") + 1], "true_peak_db", f"{label}.{s_name}")
                self.assertGreaterEqual(s_dict["true_peak_db"], s_dict["peak_db"])
            self.assertGreater(secs["active_sec"]["true_peak_db"], secs["active_sec"]["peak_db"] + 1.5)
            self.assertEqual(secs["silent_sec"]["peak_db"], -120.0)
            self.assertEqual(secs["silent_sec"]["true_peak_db"], -120.0)

            for st in rep_t["stems"]:
                st_keys = list(st.keys())
                self.assertEqual(st_keys[st_keys.index("peak_db") + 1], "true_peak_db", f"{label}.stem.{st['source']}")
                self.assertGreaterEqual(st["true_peak_db"], st["peak_db"])
            stems_by_src = {s["source"]: s for s in rep_t["stems"]}
            self.assertGreater(stems_by_src["isp_part"]["true_peak_db"] - stems_by_src["isp_part"]["peak_db"], 2.5)
            self.assertEqual(stems_by_src["silent_part"]["true_peak_db"], -120.0)

            for th in rep_t["threads"]:
                th_keys = list(th.keys())
                self.assertEqual(th_keys[th_keys.index("peak_db") + 1], "true_peak_db", f"{label}.thread.{th['thread']}")
                self.assertGreaterEqual(th["true_peak_db"], th["peak_db"])

            for b_name, b_dict in rep_t["buses"].items():
                b_keys = list(b_dict.keys())
                self.assertEqual(b_keys[b_keys.index("peak_db") + 1], "true_peak_db", f"{label}.bus.{b_name}")
                self.assertGreaterEqual(b_dict["true_peak_db"], b_dict["peak_db"])

        ren_txt = format_render_report(ren)
        chk_txt = format_report(chk_aud)
        self.assertIn("true peak", ren_txt)
        self.assertIn("dBTP", ren_txt)
        self.assertIn("true peak", chk_txt)
        self.assertIn("dBTP", chk_txt)
        ren_sec_line = [ln for ln in ren_txt.splitlines() if "section active_sec:" in ln][0]
        chk_sec_line = [ln for ln in chk_txt.splitlines() if "section active_sec:" in ln][0]
        self.assertIn("true peak", ren_sec_line)
        self.assertIn("dBTP", ren_sec_line)
        self.assertIn("true peak", chk_sec_line)
        self.assertIn("dBTP", chk_sec_line)

        # 3. Excerpt render sets outside-excerpt section true_peak_db=None right next to peak_db=None
        exc_wav = self.out("tp_exc.wav")
        ren_exc = render_script(sp, output=exc_wav, from_beat=0.0, to_beat=1.0)
        self.assertTrue(ren_exc["ok"], ren_exc)
        exc_secs = {s["name"]: s for s in ren_exc["tracks"][0]["sections"]}
        exc_keys = list(exc_secs["silent_sec"].keys())
        self.assertEqual(exc_keys[exc_keys.index("peak_db") + 1], "true_peak_db")
        self.assertIsNone(exc_secs["silent_sec"]["peak_db"])
        self.assertIsNone(exc_secs["silent_sec"]["true_peak_db"])


class TestMonoOutput(RenderCase):
    """Priority 3.3 & 3.6: mono output (`run_track(..., channels=1)` and `render --mono`),
    post-limiter downmix, byte-identical determinism, BS.1770 mono LUFS (-3.01 LU vs dual-mono stereo),
    `lufs_note` placement, section telemetry, phase-cancellation advisories, and strict validation.
    """

    def test_mono_wav_format_determinism_cli_and_block_continuity(self):
        from monochord.backend.native.engine import NativeSynthBackend, NoteEvent

        mono_wav_1 = self.out("mono_1.wav")
        mono_wav_2 = self.out("mono_2.wav")
        sp_mono = self.script(
            f"with run_track({mono_wav_1!r}, play_after=False, channels=1):\n"
            "    use_random_seed(42)\n"
            "    use_bpm(120)\n"
            "    play('A4', synth='saw', amp=0.5, sustain=0.8, release=0.2)\n"
            "    sleep(1.0)\n",
            "mono_track.py",
        )
        rep1 = render_script(sp_mono, output=mono_wav_1)
        rep2 = render_script(sp_mono, output=mono_wav_2)
        self.assertTrue(rep1["ok"], rep1)
        self.assertTrue(rep2["ok"], rep2)
        self.assertEqual(rep1["tracks"][0]["channels"], 1)

        with wave.open(mono_wav_1, "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 44100)
            frames_1 = wf.readframes(wf.getnframes())
        with open(mono_wav_1, "rb") as f1, open(mono_wav_2, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())
        self.assertGreater(len(frames_1), 0)

        # CLI `monochord render --mono` overrides a default stereo `run_track(...)` and is byte-identical across runs
        sp_stereo = self.script(
            "with run_track('ignored.wav', play_after=False, channels=2):\n"
            "    use_random_seed(42)\n"
            "    use_bpm(120)\n"
            "    play('A4', synth='saw', amp=0.5, sustain=0.8, release=0.2)\n"
            "    sleep(1.0)\n",
            "stereo_track.py",
        )
        cli_m1 = self.out("cli_mono_1.wav")
        cli_m2 = self.out("cli_mono_2.wav")
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc1 = cli_main(["render", sp_stereo, "-o", cli_m1, "--mono", "--json"])
        self.assertEqual(rc1, 0, buf.getvalue())
        cli_rep = json.loads(buf.getvalue())
        self.assertEqual(cli_rep["tracks"][0]["channels"], 1)
        with wave.open(cli_m1, "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = cli_main(["render", sp_stereo, "-o", cli_m2, "--mono", "--json"])
        self.assertEqual(rc2, 0)
        with open(cli_m1, "rb") as f1, open(cli_m2, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())
        with open(mono_wav_1, "rb") as fm, open(cli_m1, "rb") as fc:
            self.assertEqual(fm.read(), fc.read())

        # `monochord run --no-play` also writes 1-channel WAV for `run_track(..., channels=1)`
        run_wav = self.out("run_mono.wav")
        sp_run = self.script(
            f"with run_track({run_wav!r}, play_after=False, channels=1):\n"
            "    use_bpm(120)\n"
            "    play('C4', synth='sine', amp=0.4, sustain=0.5, release=0.1)\n"
            "    sleep(0.6)\n",
            "run_mono.py",
        )
        with redirect_stdout(io.StringIO()):
            rc_run = cli_main(["run", "--no-play", sp_run, "--json"])
        self.assertEqual(rc_run, 0)
        with wave.open(run_wav, "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)

        # Block continuity: 4096-frame blocks equal single-pass block rendering in mono
        b_chunked = NativeSynthBackend()
        b_chunked.set_channels(1)
        b_chunked.schedule_note(
            NoteEvent(synth="saw", freq=440.0, start_time=0.0, amp=0.5, pan=-0.3, attack=0.01, decay=0.05, sustain=0.2, release=0.1)
        )
        pcm_4096 = b"".join(b_chunked.render_blocks(block_frames=4096))

        b_single = NativeSynthBackend()
        b_single.set_channels(1)
        b_single.schedule_note(
            NoteEvent(synth="saw", freq=440.0, start_time=0.0, amp=0.5, pan=-0.3, attack=0.01, decay=0.05, sustain=0.2, release=0.1)
        )
        pcm_all = b"".join(b_single.render_blocks(block_frames=65536))
        self.assertEqual(pcm_4096, pcm_all)

    def test_centred_source_mono_matches_stereo_samples_and_lufs_is_minus_3_01_lu(self):
        from monochord.loudness import (
            MONO_LUFS_NOTE,
            MONO_LUFS_TEXT_SUFFIX,
            _weighted_square,
        )
        from monochord.check import format_report

        sp = self.script(
            "with run_track('ignored.wav', play_after=False):\n"
            "    use_bpm(60)\n"
            "    play('A4', synth='sine', pan=0.0, amp=0.5, attack=0.02, sustain=1.4, release=0.08)\n"
            "    sleep(1.5)\n",
            "centred.py",
        )
        st_wav = self.out("centred_stereo.wav")
        mo_wav = self.out("centred_mono.wav")
        rep_st = render_script(sp, output=st_wav, mono=False)
        rep_mo = render_script(sp, output=mo_wav, mono=True)
        self.assertTrue(rep_st["ok"], rep_st)
        self.assertTrue(rep_mo["ok"], rep_mo)

        t_st = rep_st["tracks"][0]
        t_mo = rep_mo["tracks"][0]
        self.assertEqual(t_st["channels"], 2)
        self.assertEqual(t_mo["channels"], 1)

        with wave.open(st_wav, "rb") as wf_st:
            self.assertEqual(wf_st.getnchannels(), 2)
            st_i16 = np.frombuffer(wf_st.readframes(wf_st.getnframes()), dtype="<i2")
        with wave.open(mo_wav, "rb") as wf_mo:
            self.assertEqual(wf_mo.getnchannels(), 1)
            mo_i16 = np.frombuffer(wf_mo.readframes(wf_mo.getnframes()), dtype="<i2")

        # Centred source (L == R): 16-bit PCM samples agree within <= 2 LSB across independent per-channel TPDF dither,
        # and float32 samples match bit-for-bit.
        self.assertLessEqual(int(np.max(np.abs(mo_i16.astype(np.int32) - st_i16[0::2].astype(np.int32)))), 2)
        self.assertLessEqual(int(np.max(np.abs(mo_i16.astype(np.int32) - st_i16[1::2].astype(np.int32)))), 2)

        st_f32_wav = self.out("centred_stereo_f32.wav")
        mo_f32_wav = self.out("centred_mono_f32.wav")
        self.assertTrue(render_script(sp, output=st_f32_wav, mono=False, format="float32")["ok"])
        self.assertTrue(render_script(sp, output=mo_f32_wav, mono=True, format="float32")["ok"])
        from monochord.loudness import WavStreamReader
        with WavStreamReader(st_f32_wav) as r_st_f, WavStreamReader(mo_f32_wav) as r_mo_f:
            st_f_ch = r_st_f.read_all_channels()
            mo_f_ch = r_mo_f.read_all_channels()
        np.testing.assert_array_equal(mo_f_ch[0], st_f_ch[0])
        np.testing.assert_array_equal(mo_f_ch[0], st_f_ch[1])

        # Peak, true peak, and RMS match identically
        self.assertEqual(t_mo["peak"], t_st["peak"])
        self.assertEqual(t_mo["peak_db"], t_st["peak_db"])
        self.assertEqual(t_mo["true_peak_db"], t_st["true_peak_db"])
        self.assertEqual(t_mo["rms_db"], t_st["rms_db"])

        # BS.1770 counts 1 mono channel once vs summing 2 equal stereo channels:
        # exact unrounded difference is -10 * log10(2) = -3.0103 LU
        sq_m = _weighted_square(mo_i16.astype(np.float64) / 32768.0, 44100)
        sq_l = _weighted_square(st_i16[0::2].astype(np.float64) / 32768.0, 44100)
        sq_r = _weighted_square(st_i16[1::2].astype(np.float64) / 32768.0, 44100)
        exact_mono_lufs = -0.691 + 10.0 * math.log10(float(np.mean(sq_m)))
        exact_stereo_lufs = -0.691 + 10.0 * math.log10(float(np.mean(sq_l) + np.mean(sq_r)))
        self.assertAlmostEqual(exact_mono_lufs - exact_stereo_lufs, -3.0103, places=4)
        self.assertAlmostEqual(t_mo["lufs"] - t_st["lufs"], -3.01, delta=0.11)

        # JSON report places `lufs_note` right next to `lufs` for mono, and omits it for stereo
        mo_keys = list(t_mo.keys())
        self.assertEqual(mo_keys[mo_keys.index("lufs") + 1], "lufs_note")
        self.assertEqual(t_mo["lufs_note"], MONO_LUFS_NOTE)
        self.assertNotIn("lufs_note", t_st)

        # Human-readable report prints the BS.1770 mono note right next to LUFS
        txt_mo = format_render_report(rep_mo)
        txt_st = format_render_report(rep_st)
        self.assertIn(f"{t_mo['lufs']:g} LUFS{MONO_LUFS_TEXT_SUFFIX}", txt_mo)
        self.assertNotIn("mono BS.1770", txt_st)

        # Dry check and `check --audio` on `channels=1` also place `lufs_note` next to `lufs`
        sp_ch1 = self.script(
            "with run_track('ignored.wav', play_after=False, channels=1):\n"
            "    use_bpm(60)\n"
            "    play('A4', synth='sine', pan=0.0, amp=0.5, attack=0.02, sustain=1.4, release=0.08)\n"
            "    sleep(1.5)\n",
            "centred_ch1.py",
        )
        chk_dry = check_script(sp_ch1, analyze_audio=False)
        chk_aud = check_script(sp_ch1, analyze_audio=True)
        for chk_rep in (chk_dry, chk_aud):
            self.assertTrue(chk_rep["ok"], chk_rep)
            ct = chk_rep["tracks"][0]
            self.assertEqual(ct["channels"], 1)
            ct_keys = list(ct.keys())
            self.assertEqual(ct_keys[ct_keys.index("lufs") + 1], "lufs_note")
            self.assertEqual(ct["lufs_note"], MONO_LUFS_NOTE)
        self.assertEqual(chk_aud["tracks"][0]["lufs"], t_mo["lufs"])
        chk_txt = format_report(chk_aud)
        self.assertIn(f"{t_mo['lufs']:g} LUFS{MONO_LUFS_TEXT_SUFFIX}", chk_txt)

    def test_hard_panned_and_post_limiter_mono_sum(self):
        from monochord.backend.native.engine import soft_limit

        # 1. Hard-panned source (pan=-1.0) below limiter knee: mono = 0.5 * L (-6.02 dB vs stereo peak)
        sp_pan = self.script(
            "with run_track('ignored.wav', play_after=False):\n"
            "    use_bpm(60)\n"
            "    play('A4', synth='sine', pan=-1.0, amp=0.5, attack=0.02, sustain=1.1, release=0.08)\n"
            "    sleep(1.2)\n",
            "hard_pan.py",
        )
        rep_pan_st = render_script(sp_pan, output=self.out("pan_st.wav"), mono=False)
        rep_pan_mo = render_script(sp_pan, output=self.out("pan_mo.wav"), mono=True)
        self.assertAlmostEqual(
            rep_pan_mo["tracks"][0]["peak_db"] - rep_pan_st["tracks"][0]["peak_db"],
            -6.0,
            delta=0.15,
        )

        # 2. Hot asymmetric L/R signal hitting the master soft limiter:
        #    `mono = 0.5 * (soft_limit(L) + soft_limit(R))` (post-limiter sum), NOT `soft_limit(0.5 * (L + R))`,
        #    and two hot channels hitting the limiter never exceed 1.0 (0.0 dBFS).
        sp_hot_asym = self.script(
            "with run_track('ignored.wav', play_after=False):\n"
            "    use_bpm(60)\n"
            "    @in_thread(name='left_hot')\n"
            "    def _l():\n"
            "        play_hz(440.0, synth='sine', pan=-1.0, amp=1.9, attack=0.01, sustain=0.5, release=0.05)\n"
            "    @in_thread(name='right_mild')\n"
            "    def _r():\n"
            "        play_hz(440.0, synth='sine', pan=1.0, amp=0.2, attack=0.01, sustain=0.5, release=0.05)\n"
            "    sleep(0.6)\n",
            "hot_asym.py",
        )
        hot_st_wav = self.out("hot_asym_st.wav")
        hot_mo_wav = self.out("hot_asym_mo.wav")
        rep_hot_st = render_script(sp_hot_asym, output=hot_st_wav, mono=False, lufs=False)
        rep_hot_mo = render_script(sp_hot_asym, output=hot_mo_wav, mono=True, lufs=False)
        self.assertTrue(rep_hot_st["ok"], rep_hot_st)
        self.assertTrue(rep_hot_mo["ok"], rep_hot_mo)

        # Pre-limiter telemetry and limiter distortion match stereo
        self.assertGreater(rep_hot_mo["tracks"][0]["pre_limiter_peak"], 1.5)
        self.assertEqual(
            rep_hot_mo["tracks"][0]["pre_limiter_peak"],
            rep_hot_st["tracks"][0]["pre_limiter_peak"],
        )
        self.assertLessEqual(rep_hot_mo["tracks"][0]["peak"], 1.0)
        self.assertLessEqual(rep_hot_mo["tracks"][0]["peak_db"], 0.0)

        with wave.open(hot_st_wav, "rb") as wf_st:
            st_i16 = np.frombuffer(wf_st.readframes(wf_st.getnframes()), dtype="<i2")
        with wave.open(hot_mo_wav, "rb") as wf_mo:
            mo_i16 = np.frombuffer(wf_mo.readframes(wf_mo.getnframes()), dtype="<i2")

        # Post-limiter sum of the stereo channels matches mono WAV within <= 2 LSB (accounting for TPDF dither),
        # whereas pre-limiter `soft_limit(0.5 * (L + R))` would produce a ~0.075 higher peak (+2400 LSB)!
        expected_post_lim = np.round(0.5 * (st_i16[0::2].astype(np.float64) + st_i16[1::2].astype(np.float64)))
        max_lsb_diff = int(np.max(np.abs(mo_i16.astype(np.float64) - expected_post_lim)))
        self.assertLessEqual(max_lsb_diff, 2)

        raw_l_pk = rep_hot_mo["tracks"][0]["pre_limiter_peak"]
        raw_r_pk = raw_l_pk * (0.2 / 1.9)
        post_lim_pk = 0.5 * (soft_limit(raw_l_pk) + soft_limit(raw_r_pk))
        pre_lim_pk = soft_limit(0.5 * (raw_l_pk + raw_r_pk))
        self.assertGreater(abs(pre_lim_pk - post_lim_pk), 0.04)
        self.assertAlmostEqual(rep_hot_mo["tracks"][0]["peak"], post_lim_pk, delta=0.002)

        # Two hot channels simultaneously hitting the limiter still never clip (> 1.0)
        sp_both_hot = self.script(
            "with run_track('ignored.wav', play_after=False, channels=1):\n"
            "    use_bpm(60)\n"
            "    play_hz(440.0, synth='sine', pan=0.0, amp=3.0, attack=0.01, sustain=0.4, release=0.05)\n"
            "    sleep(0.5)\n",
            "both_hot.py",
        )
        rep_bh = render_script(sp_both_hot, output=self.out("both_hot.wav"), lufs=False)
        self.assertTrue(rep_bh["ok"], rep_bh)
        self.assertGreater(rep_bh["tracks"][0]["pre_limiter_peak"], 2.0)
        self.assertLessEqual(rep_bh["tracks"][0]["peak"], 1.0)
        self.assertLessEqual(rep_bh["tracks"][0]["peak_db"], 0.0)

        # 3. Hard-panned hot signal in mono (`pan=-1.0, amp=2.5`) slams L's soft limiter (`pre_limiter_peak=2.50`)
        #    while post-limiter mono output peaks at `0.50 < 0.98`: both `check --audio` and `render` MUST still warn!
        sp_panned_sat = self.script(
            "with run_track('ignored.wav', play_after=False, channels=1):\n"
            "    use_bpm(60)\n"
            "    play_hz(440.0, synth='sine', pan=-1.0, amp=2.5, attack=0.01, sustain=0.4, release=0.05)\n"
            "    sleep(0.5)\n",
            "panned_sat_mono.py",
        )
        rep_ps = render_script(sp_panned_sat, output=self.out("panned_sat.wav"), lufs=False)
        chk_ps = check_script(sp_panned_sat, analyze_audio=True)
        self.assertTrue(rep_ps["ok"], rep_ps)
        self.assertTrue(chk_ps["ok"], chk_ps)
        self.assertAlmostEqual(rep_ps["tracks"][0]["peak"], 0.5, delta=0.02)
        self.assertAlmostEqual(rep_ps["tracks"][0]["pre_limiter_peak"], 2.5, delta=0.02)
        self.assertTrue(
            any("the limiter is saturating" in w and "pre-limiter 2.50" in w for w in rep_ps["warnings"]),
            rep_ps["warnings"],
        )
        self.assertTrue(
            any("the limiter is saturating" in w and "pre-limiter 2.50" in w for w in chk_ps["warnings"]),
            chk_ps["warnings"],
        )

        # 4. Extreme overflow in mono mode raises AudioOverflowError cleanly without RuntimeWarning in render_pcm
        import warnings as py_warnings
        from monochord.backend.native.engine import NativeSynthBackend, NoteEvent

        b_ovf = NativeSynthBackend()
        b_ovf.set_channels(1)
        b_ovf.schedule_note(NoteEvent(synth="sine", freq=440.0, start_time=0.0, amp=1e200, sustain=0.1, release=0.05))
        with py_warnings.catch_warnings(record=True) as caught:
            py_warnings.simplefilter("always")
            b_ovf.render_pcm()
        dot_warns = [w for w in caught if "overflow encountered in dot" in str(w.message)]
        self.assertEqual(dot_warns, [])

        sp_ovf = self.script(
            "with run_track('ignored.wav', play_after=False, channels=1):\n"
            "    play_hz(440.0, synth='sine', amp=1e200, sustain=0.1, release=0.05)\n",
            "mono_ovf.py",
        )
        chk_ovf = check_script(sp_ovf, analyze_audio=True)
        self.assertFalse(chk_ovf["ok"])
        self.assertEqual(chk_ovf["errors"][0]["type"], "AudioOverflowError")

    def test_mono_stems_honour_channels_1_and_report_pre_folddown_stereo_correlation(self):
        # Quickfix 3: `channels=1` and `render --mono` write 1-channel WAVs for master, thread stems,
        # and bus stems, and report pre-folddown `stereo_correlation` (overall, low, high) rather than
        # post-folddown `1.0`, while keeping phase-cancellation warnings working across check/render.
        from monochord.backend.native.engine import NativeSynthBackend, NoteEvent
        from monochord.loudness import read_wav_info

        # 1. Anti-phase L/R across two threads + single-thread stereo anti-phase
        pos_wav = self.out("pos_src.wav")
        neg_wav = self.out("neg_src.wav")
        sr = 44100
        n_frames = int(0.6 * sr)
        t = np.arange(n_frames, dtype=np.float64) / sr
        sig_pos = np.round(0.6 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0).astype("<i2")
        sig_neg = (-sig_pos).astype("<i2")
        for p, arr in ((pos_wav, sig_pos), (neg_wav, sig_neg)):
            with wave.open(p, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(arr.tobytes())

        sp_cancel = self.script(
            "with run_track('ignored.wav', play_after=False, channels=1):\n"
            "    use_bpm(60)\n"
            "    @in_thread(name='left_pos')\n"
            "    def _lp():\n"
            f"        sample({pos_wav!r}, pan=-1.0, amp=1.0)\n"
            "    @in_thread(name='right_neg')\n"
            "    def _rn():\n"
            f"        sample({neg_wav!r}, pan=1.0, amp=1.0)\n"
            "    sleep(0.6)\n",
            "anti_phase.py",
        )
        chk = check_script(sp_cancel, analyze_audio=True)
        self.assertTrue(chk["ok"], chk)
        self.assertAlmostEqual(chk["tracks"][0]["stereo_correlation"], -1.0, places=2)
        self.assertTrue(
            any("phase cancellation risk in mono" in w for w in chk["warnings"]),
            chk["warnings"],
        )

        ren_no_stems = render_script(sp_cancel, output=self.out("cancel_mono.wav"))
        self.assertTrue(ren_no_stems["ok"], ren_no_stems)
        self.assertLess(ren_no_stems["tracks"][0]["peak"], 1e-4)
        self.assertAlmostEqual(ren_no_stems["tracks"][0]["stereo_correlation"], -1.0, places=2)
        self.assertEqual(
            chk["tracks"][0]["stereo_correlation"],
            ren_no_stems["tracks"][0]["stereo_correlation"],
        )
        self.assertTrue(
            any("phase cancellation risk in mono" in w for w in ren_no_stems["warnings"]),
            ren_no_stems["warnings"],
        )

        stems_dir = os.path.join(self.tmp.name, "mono_stems")
        ren_stems = render_script(sp_cancel, output=self.out("cancel_with_stems.wav"), stems_dir=stems_dir)
        self.assertTrue(ren_stems["ok"], ren_stems)
        self.assertAlmostEqual(ren_stems["tracks"][0]["stereo_correlation"], -1.0, places=2)
        self.assertTrue(
            any("phase cancellation risk in mono" in w for w in ren_stems["warnings"]),
            ren_stems["warnings"],
        )
        with wave.open(self.out("cancel_with_stems.wav"), "rb") as wf_m:
            self.assertEqual(wf_m.getnchannels(), 1)
        self.assertEqual(len(ren_stems["tracks"][0]["stems"]), 2)
        for stem_entry in ren_stems["tracks"][0]["stems"]:
            self.assertFalse(stem_entry["silent"])
            self.assertEqual(stem_entry["stereo_correlation"], 0.0)
            with wave.open(stem_entry["path"], "rb") as wf_s:
                self.assertEqual(wf_s.getnchannels(), 1)
                self.assertGreater(wf_s.getnframes(), 0)

        # Single-thread internal stereo anti-phase (2-channel WAV with R == -L) reports -1.0 and warns
        anti_stereo_wav = self.out("anti_stereo_src.wav")
        inter_anti = np.empty(2 * n_frames, dtype="<i2")
        inter_anti[0::2] = sig_pos
        inter_anti[1::2] = sig_neg
        with wave.open(anti_stereo_wav, "wb") as wf_as:
            wf_as.setnchannels(2)
            wf_as.setsampwidth(2)
            wf_as.setframerate(sr)
            wf_as.writeframes(inter_anti.tobytes())

        sp_single_anti = self.script(
            "with run_track('ignored.wav', play_after=False, channels=1):\n"
            "    use_bpm(60)\n"
            f"    sample({anti_stereo_wav!r}, amp=1.0)\n"
            "    sleep(0.6)\n",
            "single_anti.py",
        )
        chk_sa = check_script(sp_single_anti, analyze_audio=True)
        ren_sa = render_script(sp_single_anti, output=self.out("single_anti_out.wav"))
        self.assertTrue(chk_sa["ok"], chk_sa)
        self.assertTrue(ren_sa["ok"], ren_sa)
        self.assertAlmostEqual(chk_sa["tracks"][0]["stereo_correlation"], -1.0, places=2)
        self.assertAlmostEqual(ren_sa["tracks"][0]["stereo_correlation"], -1.0, places=2)
        self.assertTrue(
            any("phase cancellation risk in mono" in w for w in ren_sa["warnings"]),
            ren_sa["warnings"],
        )

        # 2. Multi-thread + bus(fx=...) stereo mix: `channels=1` and CLI `--mono --stems DIR --bus-stems`
        #    write 1-channel master, thread stems, and bus stems, and report pre-folddown stereo_correlation*
        wide_tpl = (
            "from monochord import bus\n"
            "with run_track('ignored.wav', play_after=False, channels={ch}):\n"
            "    use_bpm(120)\n"
            "    @in_thread(name='bass_left')\n"
            "    def _bl():\n"
            "        with bus('wide_bus', fx=fx('lpf', cutoff='6000hz')):\n"
            "            play('C2', synth='saw', pan=-1.0, amp=0.35, attack=0.01, sustain=1.6, release=0.1)\n"
            "            sleep(1.8)\n"
            "    @in_thread(name='lead_right')\n"
            "    def _lr():\n"
            "        with bus('wide_bus'):\n"
            "            play('G5', synth='saw', pan=1.0, amp=0.35, attack=0.01, sustain=1.6, release=0.1)\n"
            "            sleep(1.8)\n"
            "    sleep(1.8)\n"
        )
        sp_wide_st = self.script(wide_tpl.format(ch=2), "wide_st.py")
        sp_wide_mo = self.script(wide_tpl.format(ch=1), "wide_mo.py")

        ren_wide_st = render_script(sp_wide_st, output=self.out("wide_st.wav"))
        self.assertTrue(ren_wide_st["ok"], ren_wide_st)
        st_tr = ren_wide_st["tracks"][0]
        self.assertLess(st_tr["stereo_correlation"], 0.2)
        self.assertLess(st_tr["stereo_correlation_low"], 0.2)
        self.assertLess(st_tr["stereo_correlation_high"], 0.2)

        # 2a. `run_track(..., channels=1)` with `stems_dir` + `bus_stems=True` + `check --audio`
        mo_stems_dir = os.path.join(self.tmp.name, "wide_mo_stems")
        mo_wav = self.out("wide_mo.wav")
        ren_wide_mo = render_script(
            sp_wide_mo, output=mo_wav, stems_dir=mo_stems_dir, bus_stems=True
        )
        chk_wide_mo = check_script(sp_wide_mo, analyze_audio=True)
        self.assertTrue(ren_wide_mo["ok"], ren_wide_mo)
        self.assertTrue(chk_wide_mo["ok"], chk_wide_mo)

        mo_tr = ren_wide_mo["tracks"][0]
        ck_tr = chk_wide_mo["tracks"][0]
        self.assertEqual(mo_tr["channels"], 1)
        self.assertEqual(ck_tr["channels"], 1)

        # Master, thread stems, and bus stems are all 1-channel non-silent WAVs
        self.assertEqual(read_wav_info(mo_wav)["channels"], 1)
        stems_by_src = {s["source"]: s for s in mo_tr["stems"]}
        self.assertEqual(set(stems_by_src.keys()), {"bass_left", "lead_right", "stem_wide_bus"})
        for src, entry in stems_by_src.items():
            self.assertFalse(entry["silent"], src)
            info = read_wav_info(entry["path"])
            self.assertEqual(info["channels"], 1, f"stem {src} should be 1-channel mono")
            self.assertGreater(info["n_frames"], 0, src)
            self.assertGreater(entry["peak"], 0.05, src)

        # Pre-folddown stereo correlation matches stereo baseline and agrees between check & render
        for k in ("stereo_correlation", "stereo_correlation_low", "stereo_correlation_high"):
            self.assertAlmostEqual(mo_tr[k], st_tr[k], delta=0.005, msg=f"render {k}")
            self.assertEqual(ck_tr[k], mo_tr[k], f"check vs render {k}")
            self.assertLess(mo_tr[k], 0.2, f"pre-folddown {k} must not be 1.0")

        # Bus stem matches `buses['wide_bus']` and `check --audio` stem stats on levels + pre-folddown corr
        bus_mo = mo_tr["buses"]["wide_bus"]
        bus_stem = stems_by_src["stem_wide_bus"]
        for k in ("peak_db", "rms_db", "lufs", "stereo_correlation", "stereo_correlation_low", "stereo_correlation_high"):
            self.assertAlmostEqual(bus_stem[k], bus_mo[k], delta=0.05, msg=f"bus stem vs buses {k}")
        ck_stems_by_src = {s["source"]: s for s in ck_tr["stems"]}
        for src in ("bass_left", "lead_right"):
            for k in ("peak_db", "rms_db", "lufs", "stereo_correlation", "stereo_correlation_low", "stereo_correlation_high"):
                self.assertAlmostEqual(
                    ck_stems_by_src[src][k], stems_by_src[src][k], delta=0.05, msg=f"check vs render stem {src}.{k}"
                )

        # Mono thread stems sum to the mono master below the limiter knee (in float32)
        f32_stems_dir = os.path.join(self.tmp.name, "wide_mo_f32_stems")
        f32_master = self.out("wide_mo_f32.wav")
        ren_f32 = render_script(
            sp_wide_mo, output=f32_master, stems_dir=f32_stems_dir, bus_stems=True, format="float32"
        )
        self.assertTrue(ren_f32["ok"], ren_f32)
        from monochord.loudness import WavStreamReader
        with WavStreamReader(f32_master) as rm:
            self.assertEqual(rm.channels, 1)
            m_arr = rm.read_all_channels()[0]
        with WavStreamReader(os.path.join(f32_stems_dir, "bass_left.wav")) as r1, \
             WavStreamReader(os.path.join(f32_stems_dir, "lead_right.wav")) as r2, \
             WavStreamReader(os.path.join(f32_stems_dir, "stem_wide_bus.wav")) as rb:
            self.assertEqual(r1.channels, 1)
            self.assertEqual(r2.channels, 1)
            self.assertEqual(rb.channels, 1)
            s_sum = r1.read_all_channels()[0] + r2.read_all_channels()[0]
            b_arr = rb.read_all_channels()[0]
        np.testing.assert_allclose(s_sum, m_arr, atol=1e-5)
        np.testing.assert_allclose(b_arr, m_arr, atol=1e-5)

        # 2b. CLI `monochord render --mono --stems DIR --bus-stems --json` on stereo script
        cli_stems_dir = os.path.join(self.tmp.name, "cli_mono_stems")
        cli_master = self.out("cli_wide_mono.wav")
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main([
                "render", sp_wide_st, "-o", cli_master,
                "--mono", "--stems", cli_stems_dir, "--bus-stems", "--json",
            ])
        self.assertEqual(rc, 0, buf.getvalue())
        cli_rep = json.loads(buf.getvalue())
        cli_tr = cli_rep["tracks"][0]
        self.assertEqual(cli_tr["channels"], 1)
        self.assertEqual(read_wav_info(cli_master)["channels"], 1)
        for k in ("stereo_correlation", "stereo_correlation_low", "stereo_correlation_high"):
            self.assertEqual(cli_tr[k], mo_tr[k], f"CLI --mono {k}")
        cli_stems = {s["source"]: s for s in cli_tr["stems"]}
        self.assertEqual(set(cli_stems.keys()), {"bass_left", "lead_right", "stem_wide_bus"})
        for src, entry in cli_stems.items():
            self.assertEqual(read_wav_info(entry["path"])["channels"], 1, f"CLI --mono stem {src}")
            self.assertEqual(entry["stereo_correlation"], stems_by_src[src]["stereo_correlation"])

        # 2c. Direct `backend.render_stem` honours `channels=1`
        b_mono = NativeSynthBackend(sample_rate=44100)
        b_mono.set_channels(1)
        b_mono.schedule_note(
            NoteEvent(synth="sine", freq=440.0, start_time=0.0, amp=0.4, pan=-0.8, sustain=0.2, release=0.05, source="solo")
        )
        direct_stem_wav = self.out("direct_mono_stem.wav")
        b_mono.render_stem(direct_stem_wav, "solo")
        self.assertEqual(read_wav_info(direct_stem_wav)["channels"], 1)

        # 3. Genuinely mono (centred L == R) track under `channels=1` reports 1.0 in check & render
        sp_centred_mo = self.script(
            "with run_track('ignored.wav', play_after=False, channels=1):\n"
            "    use_bpm(120)\n"
            "    play('A4', synth='saw', pan=0.0, amp=0.4, attack=0.01, sustain=0.8, release=0.05)\n"
            "    sleep(0.9)\n",
            "centred_mono_corr.py",
        )
        chk_cm = check_script(sp_centred_mo, analyze_audio=True)
        ren_cm = render_script(sp_centred_mo, output=self.out("centred_mono_corr.wav"))
        self.assertTrue(chk_cm["ok"] and ren_cm["ok"])
        for rep in (chk_cm, ren_cm):
            for k in ("stereo_correlation", "stereo_correlation_low", "stereo_correlation_high"):
                self.assertEqual(rep["tracks"][0][k], 1.0, k)

    def test_mono_sections_tempo_map_bus_fx_and_check_render_agreement(self):
        from monochord.loudness import MONO_LUFS_NOTE, MONO_LUFS_TEXT_SUFFIX

        # Tests AGENTS.md three-places rule (start, mid-piece tempo_map, bus(fx=...)) + section telemetry
        body_tpl = (
            "from monochord import bus\n"
            "with run_track('ignored.wav', play_after=False, channels={ch}):\n"
            "    use_bpm(180)\n"
            "    with bus('lead_bus', fx=[fx('lpf', cutoff='2500hz', slope=24)]):\n"
            "        with section('centred_start', beats=2):\n"
            "            play('A4', synth='saw', bus='lead_bus', pan=0.0, amp=0.45, attack=0.02, sustain=1.8, release=0.1)\n"
            "            sleep(2)\n"
            "        with tempo_map([(0, 180), (2, 240)]):\n"
            "            with section('panned_tempo', beats=2):\n"
            "                play('E4', synth='saw', bus='lead_bus', pan=-1.0, amp=0.45, attack=0.02, sustain=1.8, release=0.1)\n"
            "                sleep(2)\n"
        )
        sp_st = self.script(body_tpl.format(ch=2), "sec_st.py")
        sp_mo = self.script(body_tpl.format(ch=1), "sec_mo.py")

        ren_st = render_script(sp_st, output=self.out("sec_st.wav"))
        ren_mo = render_script(sp_mo, output=self.out("sec_mo.wav"))
        chk_mo = check_script(sp_mo, analyze_audio=True)
        self.assertTrue(ren_st["ok"], ren_st)
        self.assertTrue(ren_mo["ok"], ren_mo)
        self.assertTrue(chk_mo["ok"], chk_mo)

        tm = ren_mo["tracks"][0]
        tc = chk_mo["tracks"][0]
        ts = ren_st["tracks"][0]

        # `check --audio` and `render` agree on mono track & section telemetry
        for field in (
            "channels",
            "duration_seconds",
            "timeline_seconds",
            "peak_db",
            "true_peak_db",
            "rms_db",
            "lufs",
            "lufs_note",
            "stereo_correlation",
            "stereo_correlation_low",
            "stereo_correlation_high",
        ):
            self.assertEqual(tm[field], tc[field], field)
        self.assertAlmostEqual(tm["stereo_correlation"], ts["stereo_correlation"], delta=0.005)

        secs_st = {s["name"]: s for s in ts["sections"]}
        secs_mo = {s["name"]: s for s in tm["sections"]}
        secs_ck = {s["name"]: s for s in tc["sections"]}

        # Section 1 (centred): peak_db, true_peak_db, rms_db match stereo; section LUFS is 3.0 LU lower
        self.assertEqual(secs_mo["centred_start"]["peak_db"], secs_st["centred_start"]["peak_db"])
        self.assertEqual(secs_mo["centred_start"]["true_peak_db"], secs_st["centred_start"]["true_peak_db"])
        self.assertEqual(secs_mo["centred_start"]["rms_db"], secs_st["centred_start"]["rms_db"])
        self.assertEqual(secs_mo["centred_start"]["stereo_correlation"], 1.0)
        self.assertAlmostEqual(
            secs_mo["centred_start"]["lufs"] - secs_st["centred_start"]["lufs"],
            -3.01,
            delta=0.11,
        )

        # Section 2 (hard-panned inside mid-piece tempo_map + bus(fx=...)): mono peak_db is -6.0 dB vs stereo
        # and pre-folddown stereo_correlation matches stereo (0.0, not 1.0)
        self.assertAlmostEqual(
            secs_mo["panned_tempo"]["peak_db"] - secs_st["panned_tempo"]["peak_db"],
            -6.0,
            delta=0.15,
        )
        self.assertAlmostEqual(
            secs_mo["panned_tempo"]["stereo_correlation"],
            secs_st["panned_tempo"]["stereo_correlation"],
            delta=0.005,
        )
        self.assertLess(secs_mo["panned_tempo"]["stereo_correlation"], 0.1)
        for s_name in ("centred_start", "panned_tempo"):
            s_keys = list(secs_mo[s_name].keys())
            self.assertEqual(s_keys[s_keys.index("lufs") + 1], "lufs_note")
            self.assertEqual(secs_mo[s_name]["lufs_note"], MONO_LUFS_NOTE)
            self.assertNotIn("lufs_note", secs_st[s_name])
            self.assertEqual(secs_mo[s_name]["lufs"], secs_ck[s_name]["lufs"])
            self.assertEqual(secs_mo[s_name]["peak_db"], secs_ck[s_name]["peak_db"])
            self.assertEqual(secs_mo[s_name]["stereo_correlation"], secs_ck[s_name]["stereo_correlation"])

        sec_txt = format_render_report(ren_mo)
        sec_line = [ln for ln in sec_txt.splitlines() if "section centred_start:" in ln][0]
        self.assertIn(MONO_LUFS_TEXT_SUFFIX, sec_line)

        # Excerpt render on mono track keeps `lufs_note` next to `lufs=None` on outside-excerpt sections
        ren_exc = render_script(sp_mo, output=self.out("sec_mo_exc.wav"), from_beat=0.0, to_beat=2.0)
        self.assertTrue(ren_exc["ok"], ren_exc)
        exc_secs = {s["name"]: s for s in ren_exc["tracks"][0]["sections"]}
        out_keys = list(exc_secs["panned_tempo"].keys())
        self.assertEqual(out_keys[out_keys.index("lufs") + 1], "lufs_note")
        self.assertIsNone(exc_secs["panned_tempo"]["lufs"])
        self.assertEqual(exc_secs["panned_tempo"]["lufs_note"], MONO_LUFS_NOTE)

    def test_invalid_channels_and_mono_flag_fail_loudly_and_api_spec_documents_channels(self):
        from monochord.api_spec import build_api_spec
        from monochord.backend.native.engine import NativeSynthBackend

        backend = NativeSynthBackend()
        for bad_type in (True, False, 1.5, "mono", "1", None, [1]):
            with self.subTest(bad_type=bad_type):
                with self.assertRaises(TypeError):
                    backend.set_channels(bad_type)  # type: ignore[arg-type]
        for bad_val in (0, -1, 3, 4):
            with self.subTest(bad_val=bad_val):
                with self.assertRaises(ValueError) as ctx:
                    backend.set_channels(bad_val)
                self.assertIn("valid choices: 1, 2", str(ctx.exception))

        # `check` and `render` both reject invalid `run_track(..., channels=...)`
        for expr, expected_exc in [
            ("0", "ValueError"),
            ("3", "ValueError"),
            ("-1", "ValueError"),
            ("True", "TypeError"),
            ("'mono'", "TypeError"),
            ("1.5", "TypeError"),
        ]:
            with self.subTest(expr=expr):
                sp_bad = self.script(
                    f"with run_track('ignored.wav', play_after=False, channels={expr}):\n"
                    "    play('C4')\n",
                    f"bad_ch_{abs(hash(expr))}.py",
                )
                chk_bad = check_script(sp_bad)
                self.assertFalse(chk_bad["ok"], chk_bad)
                self.assertEqual(chk_bad["errors"][0]["type"], expected_exc)
                if expected_exc == "ValueError":
                    self.assertIn("1, 2", chk_bad["errors"][0]["message"])

                ren_bad = render_script(sp_bad, output=self.out("bad.wav"))
                self.assertFalse(ren_bad["ok"], ren_bad)
                self.assertEqual(ren_bad["errors"][0]["type"], expected_exc)

        # `render_script(..., mono=...)` strictly requires a bool
        sp_ok = self.script(
            "with run_track('ignored.wav', play_after=False):\n"
            "    play('C4', release=0.1)\n",
            "ok_for_mono_flag.py",
        )
        for bad_mono in (1, "mono", None):
            with self.assertRaises(TypeError):
                render_script(sp_ok, output=self.out("bad_mono.wav"), mono=bad_mono)  # type: ignore[arg-type]

        # `np.int64(1)` is accepted as an integer channel count
        sp_np = self.script(
            "import numpy as np\n"
            "with run_track('ignored.wav', play_after=False, channels=np.int64(1)):\n"
            "    play('C4', release=0.1)\n"
            "    sleep(0.2)\n",
            "np_ch.py",
        )
        chk_np = check_script(sp_np)
        self.assertTrue(chk_np["ok"], chk_np)
        self.assertEqual(chk_np["tracks"][0]["channels"], 1)

        # `monochord api` documents `run_track(..., channels=2)` and `monochord render --mono`
        rt_spec = build_api_spec(name="run_track", compact=False)
        ch_param = next(p for p in rt_spec["params"] if p["name"] == "channels")
        self.assertEqual(ch_param["default"], 2)
        self.assertEqual(ch_param["unit"], "count")
        self.assertEqual(ch_param["range"], [1, 2])
        self.assertIn("3.0 LU lower", ch_param["note"])

        full_spec = build_api_spec(compact=False)
        self.assertTrue(any("--mono" in k for k in full_spec["cli"]))
        self.assertTrue(any("--format pcm16|pcm24|float32" in k for k in full_spec["cli"]))


class TestAudioFormatsAndDither(unittest.TestCase):
    """Priority 3.4: `render --format pcm16|pcm24|float32`, deterministic stateless TPDF dither, and downstream WAV readers."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def out(self, name: str) -> str:
        return os.path.join(self.tmp.name, name)

    def script(self, body: str, name: str = "song.py") -> str:
        p = os.path.join(self.tmp.name, name)
        with open(p, "w", encoding="utf-8") as f:
            f.write("from monochord import *\n" + body)
        return p

    @staticmethod
    def _parse_riff_chunks(path: str):
        with open(path, "rb") as f:
            raw = f.read()
        if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
            raise AssertionError(f"{path}: invalid RIFF/WAVE header")
        riff_size = struct.unpack("<I", raw[4:8])[0]
        chunks = []
        pos = 12
        while pos + 8 <= len(raw):
            cid = raw[pos : pos + 4]
            csize = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
            payload = raw[pos + 8 : pos + 8 + csize]
            chunks.append((cid, csize, payload))
            pos += 8 + csize + (csize & 1)
        return riff_size, len(raw), chunks

    def test_wav_headers_chunks_and_ffmpeg_decode_across_formats(self):
        import shutil
        import subprocess
        from monochord.cli import main as cli_main
        from monochord.loudness import read_wav_info
        from monochord.stitch import _read_wav_timeline_seconds

        # Use 121 BPM so 1 beat = 21867.77 frames -> odd frame count in mono pcm24 tests RIFF pad byte too!
        sp = self.script(
            "with run_track('ignored.wav', play_after=False, length=1, tail='cut'):\n"
            "    use_bpm(121)\n"
            "    @in_thread(name='lead')\n"
            "    def _lead():\n"
            "        play('A4', synth='sine', pan=0.2, amp=0.4, attack=0.01, sustain=0.8, release=0.05)\n"
            "    @in_thread(name='silent_part')\n"
            "    def _sil():\n"
            "        sleep(0.5)\n"
            "    sleep(1)\n",
            "fmt_hdr.py",
        )
        ffmpeg_bin = shutil.which("ffmpeg")
        ffmpeg_check_paths = []
        expected_spec = {
            "pcm16": (1, 16, 2, False),
            "pcm24": (1, 24, 3, False),
            "float32": (3, 32, 4, True),
        }

        for fmt, (exp_tag, exp_bits, exp_bps, exp_fact) in expected_spec.items():
            for mono_flag in (False, True):
                ch = 1 if mono_flag else 2
                wav_path = self.out(f"hdr_{fmt}_{ch}ch.wav")
                stems_dir = self.out(f"stems_{fmt}_{ch}ch")
                argv = ["render", sp, "-o", wav_path, "--format", fmt, "--stems", stems_dir, "--no-backup", "--json"]
                if mono_flag:
                    argv.append("--mono")
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli_main(argv)
                self.assertEqual(rc, 0, buf.getvalue())
                rep = json.loads(buf.getvalue())
                self.assertTrue(rep["ok"], rep)
                tr = rep["tracks"][0]
                self.assertEqual(tr["format"], fmt)
                self.assertEqual(tr["channels"], ch)

                riff_size, file_len, chunks = self._parse_riff_chunks(wav_path)
                self.assertEqual(riff_size, file_len - 8)
                chunk_map = {cid: (csize, payload) for cid, csize, payload in chunks}
                self.assertIn(b"fmt ", chunk_map)
                self.assertIn(b"data", chunk_map)
                self.assertIn(b"LIST", chunk_map)

                fmt_size, fmt_payload = chunk_map[b"fmt "]
                self.assertEqual(fmt_size, 16)
                tag, w_ch, sr, byte_rate, block_align, bits = struct.unpack("<HHIIHH", fmt_payload)
                self.assertEqual(tag, exp_tag)
                self.assertEqual(w_ch, ch)
                self.assertEqual(sr, 44100)
                self.assertEqual(bits, exp_bits)
                self.assertEqual(block_align, exp_bps * ch)
                self.assertEqual(byte_rate, 44100 * exp_bps * ch)

                data_size, _ = chunk_map[b"data"]
                self.assertEqual(data_size % block_align, 0)
                n_frames = data_size // block_align
                self.assertGreater(n_frames, 20000)

                if exp_fact:
                    self.assertIn(b"fact", chunk_map)
                    fact_size, fact_payload = chunk_map[b"fact"]
                    self.assertEqual(fact_size, 4)
                    self.assertEqual(struct.unpack("<I", fact_payload)[0], n_frames)
                else:
                    self.assertNotIn(b"fact", chunk_map)

                tl_sec = _read_wav_timeline_seconds(wav_path)
                self.assertIsNotNone(tl_sec)
                self.assertAlmostEqual(tl_sec, 60.0 / 121.0, places=4)

                info = read_wav_info(wav_path)
                self.assertEqual(info["audio_format"], fmt)
                self.assertEqual(info["channels"], ch)
                self.assertEqual(info["n_frames"], n_frames)

                # Silent stem is pruned in all formats (including pcm16 with TPDF dither); active stem uses `fmt` and `ch`
                self.assertFalse(os.path.exists(os.path.join(stems_dir, "silent_part.wav")))
                lead_stem = os.path.join(stems_dir, "lead.wav")
                self.assertTrue(os.path.isfile(lead_stem))
                self.assertEqual(read_wav_info(lead_stem)["audio_format"], fmt)
                self.assertEqual(read_wav_info(lead_stem)["channels"], ch)
                ffmpeg_check_paths.extend([wav_path, lead_stem])

        if ffmpeg_bin and ffmpeg_check_paths:
            ff_cmd = [ffmpeg_bin, "-v", "error"]
            for check_p in ffmpeg_check_paths:
                ff_cmd.extend(["-i", check_p])
            ff_cmd.extend(["-f", "null", "-"])
            proc = subprocess.run(ff_cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stderr.strip(), "", proc.stderr)

    def test_byte_identical_across_runs_and_stems_invariance(self):
        sp = self.script(
            "with run_track('ignored.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    @in_thread(name='bass')\n"
            "    def _b():\n"
            "        play('C2', synth='saw', cutoff=600, amp=0.35, attack=0.01, sustain=0.25, release=0.08)\n"
            "    @in_thread(name='bell')\n"
            "    def _m():\n"
            "        play('G4', synth='fm', pan=0.35, amp=0.25, attack=0.01, sustain=0.25, release=0.08)\n"
            "    sleep(0.4)\n",
            "det_fmt.py",
        )
        lufs_by_mode = {}
        tp_by_mode = {}
        for fmt in ("pcm16", "pcm24", "float32"):
            for mono_flag in (False, True):
                w1 = self.out(f"run1_{fmt}_{int(mono_flag)}.wav")
                w2 = self.out(f"run2_{fmt}_{int(mono_flag)}.wav")
                w_st = self.out(f"run_st_{fmt}_{int(mono_flag)}.wav")
                st_dir = self.out(f"st_{fmt}_{int(mono_flag)}")

                r1 = render_script(sp, output=w1, mono=mono_flag, format=fmt, seed=7, no_backup=True)
                r2 = render_script(sp, output=w2, mono=mono_flag, format=fmt, seed=7, no_backup=True)
                r_st = render_script(sp, output=w_st, stems_dir=st_dir, mono=mono_flag, format=fmt, seed=7, no_backup=True)
                self.assertTrue(r1["ok"] and r2["ok"] and r_st["ok"])

                with open(w1, "rb") as f1, open(w2, "rb") as f2, open(w_st, "rb") as fst:
                    b1, b2, bst = f1.read(), f2.read(), fst.read()
                self.assertEqual(b1, b2, f"{fmt} mono={mono_flag} not byte-identical across runs")
                self.assertEqual(b1, bst, f"{fmt} mono={mono_flag} master changed when --stems enabled")

                lufs_by_mode[(fmt, mono_flag)] = r1["tracks"][0]["lufs"]
                tp_by_mode[(fmt, mono_flag)] = r1["tracks"][0]["true_peak_db"]

        # Signal path is identical across pcm16, pcm24, and float32: LUFS and true_peak_db match closely
        for mono_flag in (False, True):
            self.assertAlmostEqual(tp_by_mode[("pcm16", mono_flag)], tp_by_mode[("float32", mono_flag)], delta=0.05)
            self.assertAlmostEqual(tp_by_mode[("pcm24", mono_flag)], tp_by_mode[("float32", mono_flag)], delta=0.02)

    def test_tpdf_dither_seed_sensitivity_sub_lsb_recovery_and_digital_silence(self):
        from monochord.loudness import WavStreamReader

        # 1. Sub-LSB sine (~ -102 dBFS, ~0.26 of a 16-bit LSB; truncates to dead 0 without dither)
        #    Preceded by 0.2s of exact digital silence to verify digital silence stays bit-exact 0!
        sp_quiet = self.script(
            "with run_track('ignored.wav', play_after=False):\n"
            "    use_bpm(60)\n"
            "    sleep(0.2)\n"
            "    play_hz(997.0, synth='sine', amp=1.13e-5, attack=0.01, decay=0.0, sustain=0.5, release=0.01)\n"
            "    sleep(0.55)\n",
            "quiet_sine.py",
        )
        w16_s1 = self.out("q16_s1.wav")
        w16_s1b = self.out("q16_s1b.wav")
        w16_s2 = self.out("q16_s2.wav")
        w24 = self.out("q24.wav")
        wf32 = self.out("qf32.wav")

        render_script(sp_quiet, output=w16_s1, format="pcm16", seed=101, lufs=False, no_backup=True)
        render_script(sp_quiet, output=w16_s1b, format="pcm16", seed=101, lufs=False, no_backup=True)
        render_script(sp_quiet, output=w16_s2, format="pcm16", seed=202, lufs=False, no_backup=True)
        render_script(sp_quiet, output=w24, format="pcm24", seed=101, lufs=False, no_backup=True)
        render_script(sp_quiet, output=wf32, format="float32", seed=101, lufs=False, no_backup=True)

        with open(w16_s1, "rb") as f1, open(w16_s1b, "rb") as f1b, open(w16_s2, "rb") as f2:
            b_s1, b_s1b, b_s2 = f1.read(), f1b.read(), f2.read()
        self.assertEqual(b_s1, b_s1b)
        self.assertNotEqual(b_s1, b_s2, "pcm16 TPDF dither should vary deterministically with --seed")

        with WavStreamReader(w16_s1) as r16, WavStreamReader(w24) as r24, WavStreamReader(wf32) as rf32:
            c16 = r16.read_all_channels()[0]
            c24 = r24.read_all_channels()[0]
            cf32 = rf32.read_all_channels()[0]

        # Exact digital-silence lead-in (first 0.19s = 8379 frames) is bit-exact 0.0 in all 3 formats
        lead_frames = int(0.19 * 44100)
        self.assertFalse(np.any(c16[:lead_frames]), "pcm16 dither leaked into digital silence lead-in")
        self.assertFalse(np.any(c24[:lead_frames]))
        self.assertFalse(np.any(cf32[:lead_frames]))

        # Steady-state window inside the -102 dBFS sine (0.25s..0.65s = 16384 frames)
        n_fft = 16384
        i0 = int(0.25 * 44100)
        seg16 = c16[i0 : i0 + n_fft]
        seg24 = c24[i0 : i0 + n_fft]
        segf32 = cf32[i0 : i0 + n_fft]

        # Without dither a 0.26-LSB sine rounds to all zeros; with TPDF dither pcm16 has active +-1 LSB transitions
        self.assertTrue(np.any(seg16 != 0.0))

        # Quantization noise error vs float32 reference: pcm24 noise floor is > 35 dB below pcm16
        err16_rms = float(np.sqrt(np.mean((seg16 - segf32) ** 2)))
        err24_rms = float(np.sqrt(np.mean((seg24 - segf32) ** 2)))
        self.assertGreater(20.0 * math.log10(err16_rms / max(err24_rms, 1e-18)), 35.0)

        # FFT of pcm16 recovers the sub-LSB 997 Hz fundamental > 22 dB above surrounding noise bins
        win = np.hanning(n_fft)
        win_gain = float(np.mean(win))
        spec16 = np.abs(np.fft.rfft(seg16 * win)) * (2.0 / (n_fft * win_gain))
        specf32 = np.abs(np.fft.rfft(segf32 * win)) * (2.0 / (n_fft * win_gain))
        freqs = np.fft.rfftfreq(n_fft, 1.0 / 44100.0)
        bin_f0 = int(np.argmin(np.abs(freqs - 997.0)))
        pk16_db = 20.0 * math.log10(float(np.max(spec16[bin_f0 - 1 : bin_f0 + 2])) + 1e-18)
        pkf32_db = 20.0 * math.log10(float(np.max(specf32[bin_f0 - 1 : bin_f0 + 2])) + 1e-18)
        self.assertAlmostEqual(pk16_db, pkf32_db, delta=1.5)

        noise_bins = np.concatenate([spec16[20 : bin_f0 - 5], spec16[bin_f0 + 6 : 2000]])
        median_noise_db = 20.0 * math.log10(float(np.median(noise_bins)) + 1e-18)
        self.assertGreater(pk16_db - median_noise_db, 22.0)

        # 2. Completely silent track still reports peak == 0.0 and emits "renders as silence"
        sp_sil = self.script(
            "with run_track('ignored.wav', play_after=False):\n"
            "    sleep(0.25)\n",
            "all_silent.py",
        )
        for fmt in ("pcm16", "pcm24", "float32"):
            rep_sil = render_script(sp_sil, output=self.out(f"sil_{fmt}.wav"), format=fmt, lufs=False, no_backup=True)
            self.assertTrue(rep_sil["ok"])
            self.assertEqual(rep_sil["tracks"][0]["peak"], 0.0)
            self.assertTrue(any("renders as silence" in w for w in rep_sil["warnings"]))

    def test_downstream_readers_sample_inspect_compare_stitch_and_hot_float32(self):
        from monochord.compare import compare_mix_wav
        from monochord.core.samples import load_sample
        from monochord.loudness import read_wav_info
        from monochord.project import Project
        from monochord.stitch import stitch_movements

        proj_dir = os.path.join(self.tmp.name, "proj")
        audio_dir = os.path.join(proj_dir, "audio")
        os.makedirs(audio_dir, exist_ok=True)

        sp_mvt1 = self.script(
            "with run_track('ignored.wav', play_after=False, length=1, tail='keep'):\n"
            "    use_bpm(120)\n"
            "    play('C4', synth='sine', amp=0.45, attack=0.01, sustain=0.8, release=0.25)\n"
            "    sleep(1)\n",
            "mvt1.py",
        )
        sp_mvt2 = self.script(
            "with run_track('ignored.wav', play_after=False, length=1, tail='fade'):\n"
            "    use_bpm(120)\n"
            "    play('G4', synth='sine', amp=0.4, attack=0.01, sustain=0.8, release=0.1)\n"
            "    sleep(1)\n",
            "mvt2.py",
        )

        rendered = {}
        for fmt in ("pcm16", "pcm24", "float32"):
            m1 = os.path.join(audio_dir, f"m1_{fmt}.wav")
            m2 = os.path.join(audio_dir, f"m2_{fmt}.wav")
            m1_mono = os.path.join(audio_dir, f"m1_{fmt}_mono.wav")
            self.assertTrue(render_script(sp_mvt1, output=m1, format=fmt, no_backup=True)["ok"])
            self.assertTrue(render_script(sp_mvt2, output=m2, format=fmt, no_backup=True)["ok"])
            self.assertTrue(render_script(sp_mvt1, output=m1_mono, format=fmt, mono=True, no_backup=True)["ok"])
            rendered[fmt] = (m1, m2, m1_mono)

            # `load_sample` and `sample("...")` inside a script read rendered WAVs in all 3 formats (stereo & mono)
            sb_st = load_sample(m1)
            sb_mo = load_sample(m1_mono)
            self.assertEqual(sb_st.channels, 2)
            self.assertEqual(sb_mo.channels, 1)

            sp_use_samp = self.script(
                f"with run_track('ignored.wav', play_after=False):\n"
                f"    sample({m1!r}, finish=0.2)\n"
                f"    sample({m1_mono!r}, finish=0.2)\n"
                f"    sleep(0.25)\n",
                f"use_samp_{fmt}.py",
            )
            rep_samp = render_script(sp_use_samp, output=self.out(f"resamp_{fmt}.wav"), format=fmt, lufs=False, no_backup=True)
            self.assertTrue(rep_samp["ok"], rep_samp)
            self.assertGreater(rep_samp["tracks"][0]["peak"], 0.1)

            # `monochord stitch` preserves pcm24 and float32 when all input movements share that format
            suite_out = self.out(f"suite_{fmt}.wav")
            st_rep = stitch_movements([m1, m2], output_path=suite_out)
            self.assertTrue(st_rep["ok"])
            self.assertEqual(read_wav_info(suite_out)["audio_format"], fmt)
            self.assertAlmostEqual(st_rep["timeline_seconds"], 1.0, places=2)
            if fmt != "pcm16":
                self.assertEqual(st_rep["format"], fmt)
            else:
                self.assertNotIn("format", st_rep)

        # `monochord compare --mix` works seamlessly across pcm16, pcm24, and float32
        cmp_24_f32 = compare_mix_wav(rendered["pcm24"][0], rendered["float32"][0])
        self.assertTrue(cmp_24_f32["ok"])
        self.assertAlmostEqual(cmp_24_f32["diff"]["lufs"], 0.0, delta=0.05)

        # `monochord inspect` reads all pcm16, pcm24, and float32 assets cleanly
        insp = Project(proj_dir).inspect()
        self.assertEqual(len(insp["audio"]), 9)
        self.assertTrue(all("error" not in entry for entry in insp["audio"]), insp["audio"])

        # `analyze_wav` does NOT clip external hot > 1.0 float32 WAVs (+6.02 dBFS) and supports WAVE_FORMAT_EXTENSIBLE
        hot_f32 = self.out("hot_external_f32.wav")
        t = np.arange(22050, dtype=np.float64) / 44100.0
        hot_samples = (2.0 * np.sin(2.0 * math.pi * 440.0 * t)).astype("<f4")
        raw_data = hot_samples.tobytes()
        with open(hot_f32, "wb") as f:
            # Write WAVE_FORMAT_EXTENSIBLE (0xFFFE) with IEEE_FLOAT subformat GUID (tag 3)
            subformat_ieee = struct.pack("<I", 3) + b"\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
            fmt_ext = struct.pack("<HHIIHHHHI", 0xFFFE, 1, 44100, 44100 * 4, 4, 32, 22, 32, 0x4) + subformat_ieee
            fact_c = b"fact" + struct.pack("<II", 4, len(hot_samples))
            body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt_ext)) + fmt_ext + fact_c + b"data" + struct.pack("<I", len(raw_data)) + raw_data
            f.write(b"RIFF" + struct.pack("<I", len(body)) + body)

        hot_stats = analyze_wav(hot_f32, lufs=False)
        self.assertAlmostEqual(hot_stats["peak"], 2.0, delta=0.001)
        self.assertAlmostEqual(hot_stats["peak_db"], 6.02, delta=0.1)
        self.assertGreaterEqual(hot_stats["true_peak_db"], hot_stats["peak_db"] - 0.05)

    def test_three_contexts_start_tempo_map_and_bus_fx(self):
        from monochord.loudness import read_wav_info

        sp = self.script(
            "from monochord import bus\n"
            "tmap = tempo_map([(0, 120), (1, 90)])\n"
            "with run_track('ignored.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    play('C4', synth='sine', amp=0.3, sustain=0.2, release=0.05)\n"
            "    sleep(1)\n"
            "    with tmap:\n"
            "        play('E4', synth='sine', amp=0.3, sustain=0.2, release=0.05)\n"
            "        sleep(0.5)\n"
            "        with bus('sub', fx=fx('lpf', cutoff=1500)):\n"
            "            play('G4', synth='saw', amp=0.3, sustain=0.2, release=0.05)\n"
            "            sleep(0.5)\n",
            "three_ctx_fmt.py",
        )
        for fmt in ("pcm16", "pcm24", "float32"):
            w = self.out(f"ctx_{fmt}.wav")
            rep = render_script(sp, output=w, format=fmt, lufs=False, no_backup=True)
            self.assertTrue(rep["ok"], rep)
            self.assertEqual(rep["tracks"][0]["format"], fmt)
            self.assertEqual(read_wav_info(w)["audio_format"], fmt)

    def test_invalid_format_rejected_in_cli_render_script_and_backend(self):
        from monochord.backend.native.engine import NativeSynthBackend
        from monochord.cli import main as cli_main

        sp = self.script(
            "with run_track('ignored.wav', play_after=False):\n"
            "    play('C4', release=0.05)\n",
            "valid_song.py",
        )
        backend = NativeSynthBackend()
        for bad in ("pcm8", "mp3", "int16", "16", "", 16, None, True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as ctx1:
                    backend.set_audio_format(bad)  # type: ignore[arg-type]
                self.assertIn("pcm16", str(ctx1.exception))
                self.assertIn("pcm24", str(ctx1.exception))
                self.assertIn("float32", str(ctx1.exception))

                with self.assertRaises(ValueError) as ctx2:
                    render_script(sp, output=self.out("never.wav"), format=bad, no_backup=True)  # type: ignore[arg-type]
                self.assertIn("pcm16", str(ctx2.exception))
                self.assertIn("pcm24", str(ctx2.exception))
                self.assertIn("float32", str(ctx2.exception))

        for cli_bad in ("pcm8", "mp3", "int16", "16"):
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc = cli_main(["render", sp, "-o", self.out("never.wav"), "--format", cli_bad, "--no-backup"])
            self.assertEqual(rc, 1)
            self.assertIn(cli_bad, err_buf.getvalue())
            self.assertIn("float32", err_buf.getvalue())

            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                rc_j = cli_main(["render", sp, "-o", self.out("never.wav"), "--format", cli_bad, "--no-backup", "--json"])
            self.assertEqual(rc_j, 1)
            j_rep = json.loads(out_buf.getvalue())
            self.assertFalse(j_rep["ok"])
            self.assertEqual(j_rep["errors"][0]["type"], "ValueError")
            self.assertIn("pcm24", j_rep["errors"][0]["message"])


class TestPriority3DeliverableMasters(RenderCase):
    """Priority 3.6: unified spec verification (3.1–3.5) and end-to-end mono deliverable-master pipeline."""

    def _run_cli_json(self, argv):
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with redirect_stdout(out_buf), redirect_stderr(err_buf):
            rc = cli_main(argv)
        self.assertEqual(rc, 0, err_buf.getvalue() or out_buf.getvalue())
        return json.loads(out_buf.getvalue())

    def test_spec_clause_1_mono_and_float_formats_byte_identical_across_runs(self):
        from monochord.loudness import read_wav_info

        sp_ch1 = self.script(
            "with run_track('ignored.wav', play_after=False, channels=1):\n"
            "    use_random_seed(12)\n"
            "    use_bpm(120)\n"
            "    play('C4', synth='saw', cutoff=1400, amp=0.35, attack=0.01, sustain=0.10, release=0.04)\n"
            "    play('G4', synth='fm', pan=0.25, amp=0.25, attack=0.01, sustain=0.10, release=0.04)\n"
            "    sleep(0.15)\n",
            "p36_ch1.py",
        )
        sp_st = self.script(
            "with run_track('ignored.wav', play_after=False, channels=2):\n"
            "    use_random_seed(12)\n"
            "    use_bpm(120)\n"
            "    play('C4', synth='saw', cutoff=1400, amp=0.35, attack=0.01, sustain=0.10, release=0.04)\n"
            "    play('G4', synth='fm', pan=0.25, amp=0.25, attack=0.01, sustain=0.10, release=0.04)\n"
            "    sleep(0.15)\n",
            "p36_st.py",
        )

        # Verify byte-identical renders across repeated runs for float32, pcm24, and pcm16 in both stereo and mono
        for fmt in ("float32", "pcm24", "pcm16"):
            for mono_flag in (False, True):
                w1 = self.out(f"c1_{fmt}_{int(mono_flag)}_a.wav")
                w2 = self.out(f"c1_{fmt}_{int(mono_flag)}_b.wav")
                r1 = render_script(
                    sp_st, output=w1, mono=mono_flag, format=fmt, seed=12, lufs=False, no_backup=True, no_midi=True
                )
                r2 = render_script(
                    sp_st, output=w2, mono=mono_flag, format=fmt, seed=12, lufs=False, no_backup=True, no_midi=True
                )
                self.assertTrue(r1["ok"] and r2["ok"])
                with open(w1, "rb") as f1, open(w2, "rb") as f2:
                    raw1, raw2 = f1.read(), f2.read()
                self.assertEqual(raw1, raw2, f"{fmt} mono={mono_flag} differed across runs")
                info = read_wav_info(w1)
                self.assertEqual(info["audio_format"], fmt)
                self.assertEqual(info["channels"], 1 if mono_flag else 2)

                # `run_track(..., channels=1)` matches CLI `--mono` byte-for-byte
                if mono_flag and fmt in ("float32", "pcm16"):
                    w_ch1 = self.out(f"c1_{fmt}_dsl_ch1.wav")
                    w_cli = self.out(f"c1_{fmt}_cli_mono.wav")
                    self.assertTrue(
                        render_script(
                            sp_ch1, output=w_ch1, format=fmt, seed=12, lufs=False, no_backup=True, no_midi=True
                        )["ok"]
                    )
                    self._run_cli_json(
                        [
                            "render", sp_st, "-o", w_cli, "--mono", "--format", fmt,
                            "--seed", "12", "--no-lufs", "--no-backup", "--no-midi", "--json",
                        ]
                    )
                    with open(w_ch1, "rb") as fd, open(w_cli, "rb") as fc:
                        self.assertEqual(raw1, fd.read())
                        self.assertEqual(raw1, fc.read())

    def test_spec_clause_2_centred_mono_lufs_equals_stereo_minus_3_01_with_note(self):
        from monochord.loudness import MONO_LUFS_NOTE, WavStreamReader, _weighted_square

        # amp=0.52 gives stereo LUFS ~ -6.40 LUFS and mono LUFS ~ -9.41 LUFS (away from .x5 rounding edges)
        sp_centred = self.script(
            "with run_track('ignored.wav', play_after=False):\n"
            "    use_bpm(60)\n"
            "    with section('phrase', beats=0.6):\n"
            "        play('A4', synth='sine', pan=0.0, amp=0.52, attack=0.01, sustain=0.55, release=0.04)\n"
            "        sleep(0.6)\n",
            "p36_centred.py",
        )
        st_wav = self.out("c2_stereo.wav")
        mo_wav = self.out("c2_mono.wav")
        rep_st = render_script(sp_centred, output=st_wav, mono=False, format="float32", no_backup=True, no_midi=True)
        rep_mo = render_script(sp_centred, output=mo_wav, mono=True, format="float32", no_backup=True, no_midi=True)
        self.assertTrue(rep_st["ok"] and rep_mo["ok"])

        t_st = rep_st["tracks"][0]
        t_mo = rep_mo["tracks"][0]
        self.assertEqual(t_st["channels"], 2)
        self.assertEqual(t_mo["channels"], 1)
        self.assertNotIn("lufs_note", t_st)
        self.assertEqual(t_mo["lufs_note"], MONO_LUFS_NOTE)
        self.assertEqual(t_mo["sections"][0]["lufs_note"], MONO_LUFS_NOTE)

        # Exact unrounded BS.1770 K-weighted loudness difference is -10 * log10(2) = -3.0103 LU
        with WavStreamReader(st_wav) as rst, WavStreamReader(mo_wav) as rmo:
            ch_st = rst.read_all_channels()
            ch_mo = rmo.read_all_channels()
        np.testing.assert_array_equal(ch_mo[0], ch_st[0])
        np.testing.assert_array_equal(ch_mo[0], ch_st[1])
        sq_m = _weighted_square(ch_mo[0], 44100)
        sq_l = _weighted_square(ch_st[0], 44100)
        sq_r = _weighted_square(ch_st[1], 44100)
        exact_diff_lu = (-0.691 + 10.0 * math.log10(float(np.mean(sq_m)))) - (
            -0.691 + 10.0 * math.log10(float(np.mean(sq_l) + np.mean(sq_r)))
        )
        self.assertAlmostEqual(exact_diff_lu, -10.0 * math.log10(2.0), delta=1e-4)
        self.assertAlmostEqual(t_mo["lufs"] - t_st["lufs"], -3.01, delta=0.05)
        self.assertAlmostEqual(
            t_mo["sections"][0]["lufs"] - t_st["sections"][0]["lufs"],
            -3.01,
            delta=0.05,
        )

    def test_spec_clause_3_true_peak_monotonicity_and_fs4_45deg_isp_plus_3db(self):
        from monochord.backend.native.engine import _WavWriter
        from monochord.loudness import _AudioTelemetryAccumulator
        from monochord.stitch import stitch_movements

        sr = 44100
        n = 8820  # 0.2 s
        idx = np.arange(n, dtype=np.float64)
        # Known BS.1770-4 inter-sample-peak test signal: fs/4 (11025 Hz) sine at 45° sample phase
        # Samples cycle [cos(pi/4), cos(3*pi/4), cos(5*pi/4), cos(7*pi/4)] = [+/-0.70710678] (-3.01 dBFS),
        # while the continuous reconstructed waveform peaks at 1.0000 (0.00 dBTP = +3.01 dB over sample peak).
        taper = np.ones(n, dtype=np.float64)
        ramp = np.sin(0.5 * np.pi * np.arange(64, dtype=np.float64) / 64.0) ** 2
        taper[:64] = ramp
        taper[-64:] = ramp[::-1]
        isp_sig = taper * np.cos(0.5 * np.pi * idx + 0.25 * np.pi)
        self.assertAlmostEqual(float(np.max(np.abs(isp_sig))), math.cos(math.pi / 4.0), places=6)

        acc = _AudioTelemetryAccumulator(sr, channels=2, lufs=False)
        acc.feed_stereo(isp_sig, isp_sig)
        isp_stats = acc.finalize()
        exact_isp_delta_db = 20.0 * math.log10(acc.true_peak / acc.peak)
        # BS.1770-4 Table 3 48-tap polyphase FIR has +0.045 dB passband ripple at fs/4 (within +/-0.1 dB spec)
        self.assertAlmostEqual(exact_isp_delta_db, 10.0 * math.log10(2.0), delta=0.06)
        self.assertAlmostEqual(isp_stats["peak_db"], -3.0, delta=0.06)
        self.assertAlmostEqual(isp_stats["true_peak_db"], 0.0, delta=0.06)
        self.assertAlmostEqual(isp_stats["true_peak_db"] - isp_stats["peak_db"], 3.0, delta=0.06)

        # Write stereo float32 ISP sample (peak 0.7071 < 0.8 soft-limiter knee -> linear unity playback)
        isp_wav = self.out("isp_fs4_45deg.wav")
        inter_f32 = np.empty(2 * n, dtype="<f4")
        inter_f32[0::2] = isp_sig.astype("<f4")
        inter_f32[1::2] = isp_sig.astype("<f4")
        with _WavWriter(isp_wav, 2, sr, "float32") as wf:
            wf.writeframes(inter_f32.tobytes())

        sp_isp = self.script(
            f"with run_track('ignored.wav', play_after=False, length=0.45, tail='cut'):\n"
            "    use_bpm(60)\n"
            "    with section('isp_sec', beats=0.25):\n"
            f"        sample({isp_wav!r}, amp=1.0, pan=0.0)\n"
            "        sleep(0.25)\n"
            "    with section('sine_sec', beats=0.20):\n"
            "        play('A4', synth='sine', amp=0.5, attack=0.01, sustain=0.15, release=0.03)\n"
            "        sleep(0.20)\n",
            "p36_isp_track.py",
        )
        rendered_isp_wav = self.out("rendered_isp.wav")
        rep = render_script(sp_isp, output=rendered_isp_wav, format="float32", lufs=False, no_backup=True)
        self.assertTrue(rep["ok"], rep)
        tr = rep["tracks"][0]
        self.assertGreaterEqual(tr["true_peak_db"], tr["peak_db"])
        self.assertAlmostEqual(tr["peak_db"], -3.0, delta=0.1)
        self.assertAlmostEqual(tr["true_peak_db"], 0.0, delta=0.1)
        self.assertAlmostEqual(tr["true_peak_db"] - tr["peak_db"], 3.0, delta=0.1)

        secs = {s["name"]: s for s in tr["sections"]}
        for sec in secs.values():
            self.assertGreaterEqual(sec["true_peak_db"], sec["peak_db"])
        self.assertAlmostEqual(secs["isp_sec"]["true_peak_db"] - secs["isp_sec"]["peak_db"], 3.0, delta=0.1)

        # Stitch report also preserves true_peak_db >= peak_db and +3.0 dB ISP detection
        suite_wav = self.out("stitched_isp.wav")
        st_rep = stitch_movements([rendered_isp_wav, rendered_isp_wav], output_path=suite_wav, overlap=0.0, gap=0.1)
        self.assertTrue(st_rep["ok"], st_rep)
        self.assertGreaterEqual(st_rep["true_peak_db"], st_rep["peak_db"])
        self.assertAlmostEqual(st_rep["true_peak_db"] - st_rep["peak_db"], 3.0, delta=0.1)
        for mov in st_rep["movements"]:
            self.assertGreaterEqual(mov["true_peak_db"], mov["peak_db"])
            self.assertAlmostEqual(mov["true_peak_db"] - mov["peak_db"], 3.0, delta=0.1)

    def test_spec_clause_4_slope24_butterworth_hpf_and_lpf_cutoff_and_rolloff(self):
        from monochord.backend.native.engine import NativeSynthBackend
        from monochord.dsl.api import Session, fx, play_hz, set_session, sleep, use_bpm

        sr = 44100

        dry_cache = {}

        def _dsl_filter_gain_db(mode: str, cutoff: str, freq_hz: float, res: float = 0.0):
            def _run(with_filter: bool) -> np.ndarray:
                b = NativeSynthBackend(sample_rate=sr)
                b.set_audio_format("float32")
                s = Session(backend=b)
                prev = set_session(s)
                api._clear_thread_context()
                try:
                    use_bpm(60)
                    if with_filter:
                        with fx(mode, cutoff=cutoff, slope=24, res=res):
                            play_hz(freq_hz, synth="sine", amp=0.4, attack=0.004, sustain=0.13, release=0.01)
                            sleep(0.14)
                    else:
                        play_hz(freq_hz, synth="sine", amp=0.4, attack=0.004, sustain=0.13, release=0.01)
                        sleep(0.14)
                    raw = b"".join(b.render_blocks(block_frames=4096))
                    return np.frombuffer(raw, dtype="<f4")[0::2]
                finally:
                    set_session(prev)
                    api._clear_thread_context()

            if freq_hz not in dry_cache:
                dry_cache[freq_hz] = _run(False)
            dry = dry_cache[freq_hz]
            wet = _run(True)
            i0, i1 = int(0.045 * sr), int(0.125 * sr)
            rms_dry = float(np.sqrt(np.mean(dry[i0:i1].astype(np.float64) ** 2)))
            rms_wet = float(np.sqrt(np.mean(wet[i0:i1].astype(np.float64) ** 2)))
            return 20.0 * math.log10(max(rms_wet / rms_dry, 1e-12)), wet

        # 1. fx("lpf", cutoff="500hz", slope=24): flat passband (zero resonance bump regardless of res),
        #    -3.01 dB at cutoff, and -24.08 dB/octave stopband rolloff
        lpf_pass_r0, wet_lpf_r0 = _dsl_filter_gain_db("lpf", "500hz", 500.0 / math.sqrt(2.0), res=0.0)
        lpf_pass_r6, wet_lpf_r6 = _dsl_filter_gain_db("lpf", "500hz", 500.0 / math.sqrt(2.0), res=0.6)
        np.testing.assert_array_equal(wet_lpf_r0, wet_lpf_r6)
        self.assertLessEqual(lpf_pass_r0, 0.01, "LPF slope=24 must have zero resonance bump")
        lpf_fc_db, _ = _dsl_filter_gain_db("lpf", "500hz", 500.0)
        lpf_1oct_db, _ = _dsl_filter_gain_db("lpf", "500hz", 1000.0)
        lpf_2oct_db, _ = _dsl_filter_gain_db("lpf", "500hz", 2000.0)
        self.assertAlmostEqual(lpf_fc_db, -3.01, delta=0.15)
        self.assertAlmostEqual(lpf_1oct_db, -24.08, delta=0.6)
        self.assertAlmostEqual(lpf_2oct_db - lpf_1oct_db, -24.08, delta=0.6)

        # 2. fx("hpf", cutoff="1000hz", slope=24): flat passband (zero resonance bump regardless of res),
        #    -3.01 dB at cutoff, and -24.08 dB/octave stopband rolloff
        hpf_pass_r0, wet_hpf_r0 = _dsl_filter_gain_db("hpf", "1000hz", 1000.0 * math.sqrt(2.0), res=0.0)
        hpf_pass_r6, wet_hpf_r6 = _dsl_filter_gain_db("hpf", "1000hz", 1000.0 * math.sqrt(2.0), res=0.6)
        np.testing.assert_array_equal(wet_hpf_r0, wet_hpf_r6)
        self.assertLessEqual(hpf_pass_r0, 0.01, "HPF slope=24 must have zero resonance bump")
        hpf_fc_db, _ = _dsl_filter_gain_db("hpf", "1000hz", 1000.0)
        hpf_1oct_db, _ = _dsl_filter_gain_db("hpf", "1000hz", 500.0)
        hpf_2oct_db, _ = _dsl_filter_gain_db("hpf", "1000hz", 250.0)
        self.assertAlmostEqual(hpf_fc_db, -3.01, delta=0.15)
        self.assertAlmostEqual(hpf_1oct_db, -24.08, delta=0.6)
        self.assertAlmostEqual(hpf_2oct_db - hpf_1oct_db, -24.08, delta=0.6)

    def test_mono_deliverable_master_end_to_end_pipeline(self):
        from monochord.loudness import MONO_LUFS_NOTE, WavStreamReader, read_wav_info
        from monochord.stitch import stitch_movements

        # 1. Render two short hymn-chord premasters as stereo float32 (--format float32)
        premaster_wavs = []
        chord_specs = [
            ("hymn_01", "['F3', 'A3', 'C4', 'F4']", 0.16),
            ("hymn_02", "['C3', 'G3', 'Bb3', 'E4']", 0.15),
        ]
        for label, notes_expr, amp_val in chord_specs:
            sp_pre = self.script(
                "with run_track('ignored.wav', play_after=False, length=0.44, tail='keep'):\n"
                "    use_bpm(60)\n"
                "    with fx('eq', low_shelf=-1.5, mid_gain=1.5, mid_freq=1800, mid_q=0.8, high_shelf=2.0):\n"
                f"        play({notes_expr}, synth='saw', cutoff=2400, pan=0.0, amp={amp_val}, attack=0.01, sustain=0.35, release=0.06)\n"
                "        sleep(0.44)\n",
                f"{label}_premaster.py",
            )
            pre_wav = self.out(f"{label}_premaster_f32.wav")
            pre_rep = self._run_cli_json(
                ["render", sp_pre, "-o", pre_wav, "--format", "float32", "--no-lufs", "--no-backup", "--no-midi", "--json"]
            )
            self.assertEqual(pre_rep["tracks"][0]["format"], "float32")
            self.assertEqual(pre_rep["tracks"][0]["channels"], 2)
            self.assertEqual(read_wav_info(pre_wav)["audio_format"], "float32")
            premaster_wavs.append(pre_wav)

        # 2. Feed each float32 premaster through the mono device mastering chain:
        #    sample(premaster) -> hpf(170hz, slope=24) -> lpf(13500hz, slope=24) ->
        #    compressor(threshold_db=-1.0, limit=True, true_peak=True) -> mono pcm16 & pcm24
        device_masters = {"pcm16": [], "pcm24": []}
        for idx, pre_wav in enumerate(premaster_wavs, start=1):
            sp_dev = self.script(
                "from monochord import bus\n"
                "with run_track('ignored.wav', play_after=False, channels=1, length=0.44, tail='fade'):\n"
                "    use_bpm(60)\n"
                "    with bus(\n"
                "        'device',\n"
                "        fx=[\n"
                "            fx('hpf', cutoff='170hz', slope=24),\n"
                "            fx('eq', mid_gain=1.5, mid_freq=1800, mid_q=0.8, high_shelf=2.0),\n"
                "            fx('lpf', cutoff='13500hz', slope=24),\n"
                "            fx('compressor', threshold_db=-1.0, limit=True, true_peak=True),\n"
                "        ],\n"
                "    ):\n"
                f"        sample({pre_wav!r}, amp=2.0)\n"
                "        sleep(0.44)\n",
                f"device_master_{idx}.py",
            )
            for fmt in ("pcm16", "pcm24"):
                dev_a = self.out(f"dev_{idx}_{fmt}_a.wav")
                r_a = render_script(sp_dev, output=dev_a, format=fmt, seed=42, no_backup=True, no_midi=True)
                self.assertTrue(r_a["ok"], r_a)
                if idx == 1:
                    dev_b = self.out(f"dev_{idx}_{fmt}_b.wav")
                    r_b = render_script(sp_dev, output=dev_b, format=fmt, seed=42, no_backup=True, no_midi=True)
                    self.assertTrue(r_b["ok"], r_b)
                    with open(dev_a, "rb") as fa, open(dev_b, "rb") as fb:
                        self.assertEqual(fa.read(), fb.read(), f"device master {fmt} not byte-identical")

                tr = r_a["tracks"][0]
                info = read_wav_info(dev_a)
                self.assertEqual(tr["channels"], 1)
                self.assertEqual(tr["format"], fmt)
                self.assertEqual(info["channels"], 1)
                self.assertEqual(info["audio_format"], fmt)
                self.assertEqual(tr["lufs_note"], MONO_LUFS_NOTE)
                self.assertIsNotNone(tr["lufs"])
                self.assertGreater(tr["buses"]["device"]["gain_reduction_db"]["max"], 1.0)
                self.assertLessEqual(tr["true_peak_db"], -0.9)
                self.assertGreaterEqual(tr["true_peak_db"], tr["peak_db"])
                device_masters[fmt].append(dev_a)

        # 3. Stitch the two 1ch mono device masters with overlap=0, gap=1.0 (Python API + CLI --json)
        for fmt in ("pcm16", "pcm24"):
            m1_dev, m2_dev = device_masters[fmt]
            suite_wav = self.out(f"preview_{fmt}.wav")
            rep_st = stitch_movements([m1_dev, m2_dev], output_path=suite_wav, overlap=0, gap=1.0)
            self.assertTrue(rep_st["ok"])
            if fmt == "pcm16":
                suite_cli = self.out("preview_pcm16_cli.wav")
                rep_cli = self._run_cli_json(
                    ["stitch", m1_dev, m2_dev, "-o", suite_cli, "--overlap", "0", "--gap", "1.0", "--json"]
                )
                self.assertTrue(rep_cli["ok"])
                with open(suite_wav, "rb") as fa, open(suite_cli, "rb") as fc:
                    self.assertEqual(fa.read(), fc.read())
                self.assertEqual(rep_cli["movements"][0]["gap_seconds"], 1.0)

            st_info = read_wav_info(suite_wav)
            self.assertEqual(st_info["channels"], 1)
            self.assertEqual(st_info["audio_format"], fmt)
            self.assertEqual(rep_st["channels"], 1)
            self.assertEqual(rep_st["lufs_note"], MONO_LUFS_NOTE)
            self.assertEqual(rep_st["movements"][0]["overlap_seconds"], 0.0)
            self.assertEqual(rep_st["movements"][0]["gap_seconds"], 1.0)
            self.assertAlmostEqual(rep_st["duration_seconds"], 0.44 + 1.0 + 0.44, places=3)
            self.assertIsNotNone(rep_st["lufs_spread_db"])
            self.assertLessEqual(rep_st["lufs_spread_db"], 2.0)
            self.assertLessEqual(rep_st["true_peak_db"], -0.9)
            self.assertGreaterEqual(rep_st["true_peak_db"], rep_st["peak_db"])

            # Verify exact 1.0 s (44100 frames) of bit-exact digital silence between the two 0.44 s tracks
            n_m1 = read_wav_info(m1_dev)["n_frames"]
            gap_frames = int(round(1.0 * 44100))
            with WavStreamReader(suite_wav) as rs:
                suite_mono = rs.read_all_channels()[0]
            self.assertEqual(len(suite_mono), n_m1 + gap_frames + read_wav_info(m2_dev)["n_frames"])
            self.assertFalse(np.any(suite_mono[n_m1 : n_m1 + gap_frames]))

    def test_render_track_includes_synths_sample_files_and_fx_matching_check(self):
        inst_dir = os.path.join(self.tmp.name, "inst_manifest")
        os.makedirs(inst_dir, exist_ok=True)
        sr = 44100
        t = np.arange(4410, dtype=np.float64) / sr
        pcm = np.round(0.4 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype("<i2").tobytes()
        for fname in ("C4_p.wav", "C4_mf.wav", "C4_rel.wav"):
            with wave.open(os.path.join(inst_dir, fname), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm)

        sp = self.script(
            f"with run_track('ignored.wav', play_after=False):\n"
            f"    use_bpm(120)\n"
            f"    with fx('reverb', mix=0.2):\n"
            f"        with fx('lpf', cutoff=2400):\n"
            f"            play('C4', synth='saw', amp=0.2, sustain=0.1, release=0.05)\n"
            f"            play('E4', synth='sine', amp=0.2, sustain=0.1, release=0.05)\n"
            f"            sample('kick', amp=0.2)\n"
            f"            sample_instrument({inst_dir!r}, 'C4', velocity=0.46, loop=False, sustain=0.1, release=0.05, release_amp=0.2)\n"
            f"            sleep(0.25)\n",
            "manifest_track.py",
        )
        out_wav = self.out("manifest_out.wav")
        chk = check_script(sp)
        rnd = render_script(sp, output=out_wav, no_backup=True, no_midi=True)
        self.assertTrue(chk["ok"], chk)
        self.assertTrue(rnd["ok"], rnd)
        ct = chk["tracks"][0]
        rt = rnd["tracks"][0]
        for key in ("synths", "sample_files", "fx"):
            self.assertIn(key, rt)
            self.assertEqual(rt[key], ct[key])
        self.assertEqual(rt["synths"], ["saw", "sine"])
        self.assertEqual(rt["fx"], ["lpf", "reverb"])
        self.assertEqual(
            rt["sample_files"],
            ["C4_mf.wav", "C4_p.wav", "C4_rel.wav", "kick.wav"],
        )

    def test_render_section_unrounded_boundary_and_no_excerpt_loud_plateau(self):
        from monochord.loudness import check_mix_health_advisories

        # 1. Fractional section boundary (`start_seconds` rounds up to 0.356 while `_start_seconds` is 0.3555...)
        #    must not leak a loud event starting at section B's exact boundary into `--section sec_a`.
        sp = self.script(
            "with run_track('ignored.wav', play_after=False):\n"
            "    use_bpm(135)\n"
            "    @in_thread(name='events')\n"
            "    def _ev():\n"
            "        play('C4', synth='sine', sustain=0.4, release=0.02, amp=0.15)\n"
            "        sleep(0.8)\n"
            "        play('C6', synth='saw', attack=0.0, sustain=0.4, release=0.02, amp=0.85)\n"
            "        sleep(0.8)\n"
            "    with section('sec_a', beats=0.8):\n"
            "        sleep(0.8)\n"
            "    with section('sec_b', beats=0.8):\n"
            "        sleep(0.8)\n",
            "sec_boundary.py",
        )
        out_a = self.out("sec_a_only.wav")
        rnd_a = render_script(sp, output=out_a, section="sec_a", lufs=False, no_backup=True, no_midi=True)
        self.assertTrue(rnd_a["ok"], rnd_a)
        # Only `sec_a`'s quiet 0.15 sine should be present, never `sec_b`'s 0.85 saw spike,
        # and `sec_b` does not overlap the unrounded excerpt boundary (`peak_db` is None).
        self.assertLess(rnd_a["tracks"][0]["peak"], 0.25)
        secs_by_name = {s["name"]: s for s in rnd_a["tracks"][0]["sections"]}
        self.assertIsNotNone(secs_by_name["sec_a"]["peak_db"])
        self.assertIsNone(secs_by_name["sec_b"]["peak_db"])

        # 2. Excerpt renders (`_is_excerpt=True`) suppress whole-piece >60s loud-plateau advisory
        base_stats = {
            "peak": 0.5,
            "rms_db": -14.0,
            "duration_seconds": 75.0,
            "climax_headroom_db": 1.5,
            "_loud_plateau_ratio": 0.65,
            "stereo_correlation": 0.8,
            "spectrum_db": {
                "sub_20_60": -24.0,
                "bass_60_250": -16.0,
                "low_mid_250_800": -16.0,
                "presence_800_4000": -16.0,
                "brilliance_4k_10k": -24.0,
                "air_10k_20k": -32.0,
            },
        }
        full_adv = check_mix_health_advisories(base_stats, [])
        excerpt_adv = check_mix_health_advisories({**base_stats, "_is_excerpt": True}, [])
        self.assertTrue(any("loud plateau" in w for w in full_adv), full_adv)
        self.assertFalse(any("loud plateau" in w for w in excerpt_adv), excerpt_adv)

    def test_bus_stems_without_stems_dir_fails_fast(self):
        """`--bus-stems` without `--stems <DIR>` fails fast in CLI (text & JSON) and `render_script`."""
        import contextlib
        from monochord.cli import main as cli_main

        p = self.script(
            "from monochord import bus\n"
            "with run_track('x.wav', play_after=False):\n"
            "    with bus('reverb'):\n"
            "        play(60, amp=0.2, release=0.1)\n"
            "    sleep(0.2)\n",
            "bus_stems_only.py",
        )

        # 1. Programmatic `render_script(..., bus_stems=True)` without `stems_dir`
        for bad_stems in (None, "", "   "):
            with self.subTest(stems_dir=bad_stems):
                with self.assertRaises(ValueError) as cm:
                    render_script(p, output=self.out("no_stems.wav"), stems_dir=bad_stems, bus_stems=True, lufs=False)
                self.assertIn("--bus-stems", str(cm.exception))
                self.assertIn("--stems", str(cm.exception))

        # 2. CLI text mode: non-zero exit code + actionable stderr message
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            rc_txt = cli_main(["render", p, "--bus-stems", "--no-backup"])
        self.assertEqual(rc_txt, 1)
        self.assertIn("--bus-stems requires --stems", err_buf.getvalue())

        # 3. CLI `--json` mode: non-zero exit code + structured JSON error
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            rc_json = cli_main(["render", p, "--bus-stems", "--no-backup", "--json"])
        self.assertEqual(rc_json, 1)
        parsed = json.loads(out_buf.getvalue())
        self.assertFalse(parsed["ok"])
        self.assertEqual(parsed["errors"][0]["type"], "ValueError")
        self.assertEqual(parsed["errors"][0]["where"], "cli")
        self.assertIn("--bus-stems requires --stems", parsed["errors"][0]["message"])


if __name__ == "__main__":
    unittest.main()
