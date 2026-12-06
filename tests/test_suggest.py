"""Unit tests for Priority 1.1: `monochord suggest` workspace, excerpt render, diff analysis, and CLI."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

import monochord
from monochord.cli import main as cli_main
from monochord.loudness import WavStreamReader, read_wav_info
from monochord.player import SeekableWavReader, resolve_play_target
from monochord.project import Project
from monochord.render import render_script
from monochord.stitch import stitch_movements
from monochord.suggest import (
     resolve_suggest_target,
     save_decision,
)


_BASE_SONG = """from monochord import *
from palette import LEAD_GAIN


def bass_motif():
    play("C2", synth="sine", sustain=0.6, release=0.1, amp=0.25)
    sleep(1.0)


def lead_phrase(mult=1.0):
    for n in ("E4", "G4"):
        play(n, synth="sine", sustain=0.6, release=0.1, amp=LEAD_GAIN * mult)
        sleep(1.0)


with run_track("render/song.wav", midi="render/song.mid", play_after=False):
    use_bpm(120)

    @in_thread
    def drums():
        for _ in range(14):
            play("C3", synth="tri", sustain=0.05, release=0.05, amp=0.2)
            sleep(2.0)

    @in_thread
    def bass():
        for _ in range(28):
            bass_motif()

    @in_thread
    def lead():
        for _ in range(14):
            lead_phrase(1.0)
"""

_BASE_PALETTE = "LEAD_GAIN = 0.22\n"


def _run_cli(*args: str):
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            rc = cli_main(list(args))
        except SystemExit as exc:
            rc = int(exc.code) if exc.code is not None else 1
    return rc, out.getvalue(), err.getvalue()


def _write_suggestion(
    proj_dir: str,
    sug_id: str,
    song_code: str,
    meta_overrides: dict = None,
) -> str:
    sug_dir = os.path.join(proj_dir, "_suggestions", sug_id)
    os.makedirs(sug_dir, exist_ok=True)
    with open(os.path.join(sug_dir, "song.py"), "w", encoding="utf-8") as f:
        f.write(song_code)
    meta = {
        "id": sug_id,
        "title": "Brighter upper-octave lead motif",
        "summary": "Raise lead motif an octave with saw harmonics in middle section",
        "rationale": "Separates the lead melody from the bass harmonics.",
        "start_s": 2.0,
        "duration_s": 10.0,
        "section": "Main",
        "scope": "lead",
    }
    if meta_overrides is not None:
        for k, v in meta_overrides.items():
            if v is None and k not in ("section", "scope", "implementation"):
                meta.pop(k, None)
            else:
                meta[k] = v
    with open(os.path.join(sug_dir, "suggestion.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return sug_dir


class TestMonochordSuggest(unittest.TestCase):
    """Tests workspace hygiene, schema bounds, fast excerpt rendering, timing/stem diffs, and CLI."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._shared_tmp = tempfile.TemporaryDirectory()
        cls.template_proj = os.path.join(cls._shared_tmp.name, "template_proj")
        os.makedirs(os.path.join(cls.template_proj, "samples"), exist_ok=True)
        with open(os.path.join(cls.template_proj, "palette.py"), "w", encoding="utf-8") as f:
            f.write(_BASE_PALETTE)
        script_p = os.path.join(cls.template_proj, "song.py")
        with open(script_p, "w", encoding="utf-8") as f:
            f.write(_BASE_SONG)
        from monochord.player import _trace_movement_script_impl

        _, tmpl_sess = _trace_movement_script_impl(script_p, raise_on_error=True)
        assert tmpl_sess is not None
        tmpl_sess.backend.compute_lufs = False
        tmpl_sess.backend.render_wav(
            os.path.join(cls.template_proj, "render", "song.wav"),
            collect_stem_stats=False,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._shared_tmp.cleanup()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _clone_project(self, name: str = "proj") -> str:
        dst = os.path.join(self.tmp.name, name)
        shutil.copytree(self.template_proj, dst)
        return dst

    def test_zero_new_dsl_exports(self) -> None:
        exported = set(monochord.__all__)
        for name in exported:
            self.assertNotIn("suggest", name.lower())

    def test_workspace_hygiene_inspect_and_play_ignore_suggestions(self) -> None:
        proj_dir = self._clone_project("hygiene_proj")
        sug_dir = _write_suggestion(
            proj_dir,
            "s01_test",
            _BASE_SONG.replace('synth="sine", sustain=0.6, release=0.1, amp=LEAD_GAIN', 'synth="tri", sustain=0.6, release=0.1, amp=0.45'),
        )
        # Copy rendered WAV into _suggestions both as clip.wav and pitched-looking C4.wav
        base_wav = os.path.join(proj_dir, "render", "song.wav")
        shutil.copyfile(base_wav, os.path.join(sug_dir, "clip.wav"))
        shutil.copyfile(base_wav, os.path.join(sug_dir, "C4.wav"))

        manifest = Project(proj_dir).inspect(analyze_audio=False)
        self.assertEqual(manifest["counts"]["audio"], 0)
        self.assertEqual(manifest["counts"]["instruments"], 0)
        script_names = [s["name"] for s in manifest["scripts"]]
        self.assertEqual(sorted(script_names), ["palette.py", "song.py"])
        self.assertIsNone(Project(proj_dir).resolve_sample("clip"))
        self.assertIsNone(Project(proj_dir).resolve_sample("C4"))

        play_target = resolve_play_target(proj_dir)
        self.assertEqual(len(play_target.audio_slots), 1)
        self.assertEqual(play_target.audio_slots[0].filename, "song.wav")

    def test_suite_rejection_and_single_movement_acceptance(self) -> None:
        # 1. Subfolder multi-movement suite with suite.wav
        suite_dir = os.path.join(self.tmp.name, "symphony_suite")
        m1_dir = os.path.join(suite_dir, "01_prelude")
        m2_dir = os.path.join(suite_dir, "02_fugue")
        os.makedirs(os.path.join(m1_dir, "render"), exist_ok=True)
        os.makedirs(os.path.join(m2_dir, "render"), exist_ok=True)
        for m_d in (m1_dir, m2_dir):
            with open(os.path.join(m_d, "song.py"), "w", encoding="utf-8") as f:
                f.write(_BASE_SONG)
            import wave as _wave

            with _wave.open(os.path.join(m_d, "render", "song.wav"), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(44100)
                wf.writeframes(b"\x10\x00" * (44100 // 2))
        suite_wav = os.path.join(suite_dir, "suite.wav")
        stitch_movements(
            [os.path.join(m1_dir, "render", "song.wav"), os.path.join(m2_dir, "render", "song.wav")],
            output_path=suite_wav,
        )

        with self.assertRaises(ValueError) as ctx_dir:
            resolve_suggest_target(suite_dir)
        self.assertIn("01_prelude/song.py", str(ctx_dir.exception))
        self.assertIn("02_fugue/song.py", str(ctx_dir.exception))

        with self.assertRaises(ValueError) as ctx_wav:
            resolve_suggest_target(suite_wav)
        self.assertIn("01_prelude/song.py", str(ctx_wav.exception))

        rc, out, _ = _run_cli("suggest", "status", suite_dir, "--json")
        self.assertEqual(rc, 1)
        err_json = json.loads(out)
        self.assertFalse(err_json["ok"])
        self.assertIn("01_prelude/song.py", err_json["error"])

        # Passing an individual movement folder or script inside the suite succeeds
        t_m1 = resolve_suggest_target(m1_dir)
        self.assertEqual(t_m1.script_path, os.path.abspath(os.path.join(m1_dir, "song.py")))
        self.assertEqual(t_m1.suggestions_dir, os.path.abspath(os.path.join(m1_dir, "_suggestions")))

        # 2. Flat multi-script suite directory without single song.py
        flat_dir = os.path.join(self.tmp.name, "flat_suite")
        os.makedirs(flat_dir, exist_ok=True)
        for nm in ("01_opening.py", "02_coda.py", "palette.py"):
            with open(os.path.join(flat_dir, nm), "w", encoding="utf-8") as f:
                f.write(_BASE_PALETTE if nm == "palette.py" else _BASE_SONG)

        with self.assertRaises(ValueError) as ctx_flat:
            resolve_suggest_target(flat_dir)
        self.assertIn("01_opening.py", str(ctx_flat.exception))
        self.assertIn("02_coda.py", str(ctx_flat.exception))
        self.assertNotIn("palette.py", str(ctx_flat.exception))

        t_flat_m1 = resolve_suggest_target(os.path.join(flat_dir, "01_opening.py"))
        self.assertTrue(t_flat_m1.script_path.endswith("01_opening.py"))

        # 3. Subfolder suite using named `<mvt>/<name>.py` scripts + `render/suite.wav` (no `song.py`)
        named_suite = os.path.join(self.tmp.name, "named_sub_suite")
        os.makedirs(os.path.join(named_suite, "mov1"), exist_ok=True)
        os.makedirs(os.path.join(named_suite, "mov2"), exist_ok=True)
        os.makedirs(os.path.join(named_suite, "render"), exist_ok=True)
        with open(os.path.join(named_suite, "mov1", "01_part1.py"), "w", encoding="utf-8") as f:
            f.write(_BASE_SONG)
        with open(os.path.join(named_suite, "mov2", "02_part2.py"), "w", encoding="utf-8") as f:
            f.write(_BASE_SONG)
        shutil.copyfile(suite_wav, os.path.join(named_suite, "render", "suite.wav"))

        with self.assertRaises(ValueError) as ctx_named:
            resolve_suggest_target(named_suite)
        self.assertIn("mov1/01_part1.py", str(ctx_named.exception))
        self.assertIn("mov2/02_part2.py", str(ctx_named.exception))

    def test_duration_bounds_and_schema_validation(self) -> None:
        proj_dir = self._clone_project("bounds_proj")
        edited = _BASE_SONG.replace('("E4", "G4")', '("B5", "D6")')

        # 1..3) <10s when >=10s remains, >20s, and empty required field all rejected in --all
        _write_suggestion(proj_dir, "s01_too_short", edited, {"start_s": 1.0, "duration_s": 6.0})
        _write_suggestion(proj_dir, "s02_too_long", edited, {"start_s": 0.0, "duration_s": 21.5})
        _write_suggestion(proj_dir, "s03_bad_meta", edited, {"rationale": ""})
        # 4) < 10s ALLOWED when < 10s remains before track end (start_s=9.5 -> ~5.0s remaining)
        _write_suggestion(proj_dir, "s04_near_end", edited, {"start_s": 9.5, "duration_s": 4.0})

        rc_all, out_all, _ = _run_cli("suggest", "render", proj_dir, "--all", "--json")
        self.assertEqual(rc_all, 1)
        rep_all = json.loads(out_all)
        self.assertFalse(rep_all["ok"])
        errs_by_id = {e["id"]: e["message"] for e in rep_all["errors"]}
        self.assertIn("duration_s", errs_by_id["s01_too_short"])
        self.assertIn("20", errs_by_id["s02_too_long"])
        self.assertIn("rationale", errs_by_id["s03_bad_meta"])
        self.assertEqual([r["id"] for r in rep_all["rendered"]], ["s04_near_end"])
        self.assertAlmostEqual(rep_all["rendered"][0]["duration_s"], 4.0, places=3)

    def test_excerpt_render_parity_no_leftovers_and_helper_stem_attribution(self) -> None:
        proj_dir = self._clone_project("render_proj")
        # Edit ONLY inside helper `def lead_phrase(...)` -> should attribute ONLY stem `lead`, excluding `drums` and `bass`
        sug_code = _BASE_SONG.replace(
            'play(n, synth="sine", sustain=0.6, release=0.1, amp=LEAD_GAIN * mult)',
            'play(transpose(n, 12), synth="tri", sustain=0.6, release=0.1, amp=0.38 * mult)\n        # bright octave',
        )
        sug_dir = _write_suggestion(
            proj_dir,
            "s01_helper_edit",
            sug_code,
            {"start_s": 0.06, "duration_s": 10.0},
        )

        prev_cwd = os.getcwd()
        try:
            os.chdir(proj_dir)
            rc, out, err = _run_cli("suggest", "render", "s01_helper_edit", "--json")
        finally:
            os.chdir(prev_cwd)

        self.assertEqual(rc, 0, err or out)
        rep = json.loads(out)
        self.assertTrue(rep["ok"])
        item = rep["rendered"][0]

        # Helper function edit maps strictly to calling `@in_thread` stem `lead`
        self.assertEqual(item["diff_stems"], ["lead"])
        self.assertTrue(item["timing_matches"])
        self.assertAlmostEqual(item["pad_pre_s"], 0.025, places=3)
        self.assertAlmostEqual(item["clip_start_s"], 0.035, places=3)
        self.assertAlmostEqual(item["pad_post_s"], 0.025, places=3)
        self.assertGreaterEqual(item["detected_change_s"], 0.06)
        self.assertGreater(item["diff_lines"], 0)
        self.assertIn("lines", item["line_status"])
        self.assertTrue(any(v in ("modified", "added") for v in item["line_status"]["lines"].values()))

        # Verify files written in `_suggestions/s01_helper_edit/`
        clip_wav = os.path.join(sug_dir, "clip.wav")
        diff_file = os.path.join(sug_dir, "song.diff")
        meta_file = os.path.join(sug_dir, "suggestion.json")
        self.assertTrue(os.path.isfile(clip_wav))
        self.assertTrue(os.path.isfile(diff_file))
        self.assertTrue(os.path.isfile(meta_file))
        with open(meta_file, "r", encoding="utf-8") as f:
            persisted = json.load(f)
        for key in (
            "clip_start_s",
            "clip_end_s",
            "pad_pre_s",
            "pad_post_s",
            "detected_change_s",
            "timing_matches",
            "orig_duration_s",
            "sug_duration_s",
            "diff_stems",
            "diff_lines",
            "line_status",
            "baseline_sha",
            "rendered_at",
            "warnings",
        ):
            self.assertIn(key, persisted)

        # Idempotent re-render when `suggestion.json` already contains all `COMPUTED_FIELDS`
        rc_idem, out_idem, _ = _run_cli("suggest", "render", proj_dir, "s01_helper_edit", "--json")
        self.assertEqual(rc_idem, 0, out_idem)
        with open(meta_file, "r", encoding="utf-8") as f:
            persisted = json.load(f)

        # Verify ZERO `.suggest_*`, `_backups/`, or MIDI files leaked into project directory
        root_entries = os.listdir(proj_dir)
        self.assertFalse(any(e.startswith(".suggest_") for e in root_entries), root_entries)
        self.assertFalse(os.path.exists(os.path.join(proj_dir, "_backups")))
        self.assertFalse(os.path.exists(os.path.join(proj_dir, "render", "song.mid")))

        # Verify frame-exact alignment via persisted `suggestion.json["clip_start_s"]` at 0.06s (.5-frame boundary)
        from monochord.player import _trace_movement_script_impl

        full_sug_wav = os.path.join(self.tmp.name, "full_sug.wav")
        ref_script = os.path.join(proj_dir, ".ref_full_check.py")
        shutil.copyfile(os.path.join(sug_dir, "song.py"), ref_script)
        try:
            _, full_sess = _trace_movement_script_impl(ref_script, raise_on_error=True)
            assert full_sess is not None
            full_sess.backend.compute_lufs = False
            full_sess.backend.render_wav(full_sug_wav, collect_stem_stats=False)
        finally:
            if os.path.exists(ref_script):
                os.remove(ref_script)
        with SeekableWavReader(full_sug_wav) as full_r, SeekableWavReader(clip_wav) as clip_r:
            self.assertEqual(clip_r.sample_rate, 44100)
            self.assertEqual(clip_r.channels, 2)
            f0 = int(round(persisted["clip_start_s"] * clip_r.sample_rate))
            ref_slice = full_r.read_stereo_f32(f0, clip_r.n_frames)
            exc_slice = clip_r.read_stereo_f32(0, clip_r.n_frames)
            rms_err = float(np.sqrt(np.mean((ref_slice - exc_slice) ** 2)))
            self.assertLess(rms_err, 5e-5)

    def test_mono_baseline_and_render_baseline_flag(self) -> None:
        proj_dir = os.path.join(self.tmp.name, "mono_proj")
        os.makedirs(proj_dir, exist_ok=True)
        mono_song = (
            'from monochord import *\n'
            'with run_track("render/song.wav", channels=1, play_after=False):\n'
            '    use_bpm(120)\n'
            '    for _ in range(12):\n'
            '        play("C4", synth="sine", sustain=1.5, release=0.2, amp=0.3)\n'
            '        sleep(2.0)\n'
        )
        with open(os.path.join(proj_dir, "song.py"), "w", encoding="utf-8") as f:
            f.write(mono_song)

        sug_dir = _write_suggestion(
            proj_dir,
            "s01_mono_oct",
            mono_song.replace('"C4"', '"G4"'),
            {"start_s": 1.0, "duration_s": 10.0},
        )

        # Without --render-baseline when render/song.wav is missing -> exit code 2
        rc_miss, out_miss, _ = _run_cli("suggest", "render", proj_dir, "--all", "--json")
        self.assertEqual(rc_miss, 2)
        self.assertIn("--render-baseline", json.loads(out_miss)["error"])

        # With --render-baseline -> renders 1ch baseline and 1ch clip.wav
        rc_ok, out_ok, _ = _run_cli(
            "suggest", "render", proj_dir, "--all", "--render-baseline", "--json"
        )
        self.assertEqual(rc_ok, 0, out_ok)
        base_info = read_wav_info(os.path.join(proj_dir, "render", "song.wav"))
        clip_info = read_wav_info(os.path.join(sug_dir, "clip.wav"))
        self.assertEqual(base_info["channels"], 1)
        self.assertEqual(clip_info["channels"], 1)

    def test_silent_identical_proposal_fails_loudly(self) -> None:
        proj_dir = self._clone_project("silent_proj")
        sug_dir = _write_suggestion(
            proj_dir,
            "s01_noop",
            _BASE_SONG + "\n# comment-only edit\n",
            {"start_s": 2.0, "duration_s": 10.0},
        )
        rc, out, _ = _run_cli("suggest", "render", proj_dir, "--all", "--json")
        self.assertEqual(rc, 1)
        rep = json.loads(out)
        self.assertFalse(rep["ok"])
        self.assertIn("no audible difference", rep["errors"][0]["message"])
        self.assertFalse(os.path.exists(os.path.join(sug_dir, "clip.wav")))

    def test_timing_matches_false_for_tempo_and_sleep_edits(self) -> None:
        proj_dir = self._clone_project("timing_proj")
        # 1) Tempo change (`use_bpm(120)` -> `use_bpm(100)`)
        tempo_sug = _BASE_SONG.replace("use_bpm(120)", "use_bpm(100)")
        _write_suggestion(proj_dir, "s01_slower_bpm", tempo_sug, {"start_s": 1.0, "duration_s": 10.0})

        # 2) Sleep duration change (`sleep(1.0)` -> `sleep(1.5)` in lead_phrase extends track from 14s to 21s)
        sleep_sug = _BASE_SONG.replace(
            '        play(n, synth="sine", sustain=0.6, release=0.1, amp=LEAD_GAIN * mult)\n        sleep(1.0)',
            '        play(n, synth="tri", sustain=0.6, release=0.1, amp=0.35 * mult)\n        sleep(1.5)',
        )
        _write_suggestion(proj_dir, "s02_longer_sleep", sleep_sug, {"start_s": 1.0, "duration_s": 10.0})

        rc, out, _ = _run_cli("suggest", "render", proj_dir, "--all", "--json")
        self.assertEqual(rc, 0, out)
        rep = json.loads(out)
        by_id = {r["id"]: r for r in rep["rendered"]}
        self.assertFalse(by_id["s01_slower_bpm"]["timing_matches"])
        self.assertFalse(by_id["s02_longer_sleep"]["timing_matches"])

    def test_status_decisions_stale_detection_clear_and_gui_dispatch(self) -> None:
        proj_dir = self._clone_project("workflow_proj")
        sug1 = _BASE_SONG.replace('("E4", "G4")', '("A4", "C5")')
        sug2 = _BASE_SONG.replace('play("C2", synth="sine"', 'play("G2", synth="tri"')
        _write_suggestion(proj_dir, "s01_lead_alt", sug1, {"start_s": 2.0, "duration_s": 10.0})
        _write_suggestion(proj_dir, "s02_bass_alt", sug2, {"start_s": 2.0, "duration_s": 10.0})

        rc_r, out_r, _ = _run_cli("suggest", "render", proj_dir, "--all", "--json")
        self.assertEqual(rc_r, 0, out_r)

        sug_root = os.path.join(proj_dir, "_suggestions")
        base_sha = json.loads(out_r)["baseline_sha"]
        save_decision(sug_root, "s01_lead_alt", "accepted", baseline_sha=base_sha)
        save_decision(sug_root, "s02_bass_alt", "rejected", baseline_sha=base_sha)

        rc_s, out_s, _ = _run_cli("suggest", "status", proj_dir, "--json")
        self.assertEqual(rc_s, 0)
        st = json.loads(out_s)
        self.assertTrue(st["ok"])
        self.assertEqual(st["counts"]["total"], 2)
        self.assertEqual(st["counts"]["accepted"], 1)
        self.assertEqual(st["counts"]["rejected"], 1)
        self.assertEqual(st["counts"]["stale"], 0)
        by_id = {s["id"]: s for s in st["suggestions"]}
        self.assertEqual(by_id["s01_lead_alt"]["status"], "accepted")
        self.assertFalse(by_id["s01_lead_alt"]["stale"])
        self.assertEqual(by_id["s01_lead_alt"]["diff_stems"], ["lead"])
        self.assertEqual(by_id["s02_bass_alt"]["status"], "rejected")
        self.assertEqual(by_id["s02_bass_alt"]["diff_stems"], ["bass"])

        # Edit live song.py -> suggestions become stale
        with open(os.path.join(proj_dir, "song.py"), "a", encoding="utf-8") as f:
            f.write("\n# user modified song.py\n")

        rc_s2, out_s2, _ = _run_cli("suggest", "status", proj_dir, "--json")
        self.assertEqual(rc_s2, 0)
        st2 = json.loads(out_s2)
        self.assertEqual(st2["counts"]["stale"], 2)
        self.assertTrue(all(s["stale"] for s in st2["suggestions"]))

        # Verify GUI CLI dispatch: `monochord suggest <proj> --start 3.5 --windowed`
        with mock.patch("monochord.suggest.run_suggest_app", return_value=0) as mocked_gui:
            rc_g, _, _ = _run_cli("suggest", proj_dir, "--start", "3.5", "--windowed")
            self.assertEqual(rc_g, 0)
            mocked_gui.assert_called_once_with(
                target=proj_dir,
                start_seconds=3.5,
                fullscreen=False,
            )

        # Also verify human-readable text output & `deleted_after` in line_status
        del_song = _BASE_SONG.replace('    sleep(1.0)\n', '', 1)
        _write_suggestion(proj_dir, "s03_deleted_ln", del_song, {"start_s": 1.0, "duration_s": 10.0})
        rc_txt_r, out_txt_r, _ = _run_cli("suggest", "render", proj_dir, "s03_deleted_ln")
        self.assertEqual(rc_txt_r, 0, out_txt_r)
        self.assertIn("s03_deleted_ln", out_txt_r)
        with open(os.path.join(sug_root, "s03_deleted_ln", "suggestion.json"), "r", encoding="utf-8") as f:
            del_meta = json.load(f)
        self.assertTrue(bool(del_meta["line_status"]["deleted_after"]))

        rc_txt_s, out_txt_s, _ = _run_cli("suggest", "status", proj_dir)
        self.assertEqual(rc_txt_s, 0)
        self.assertIn("STALE", out_txt_s)

        # Clear _suggestions/
        rc_c, out_c, _ = _run_cli("suggest", "clear", proj_dir, "--json")
        self.assertEqual(rc_c, 0)
        clr = json.loads(out_c)
        self.assertTrue(clr["ok"])
        self.assertTrue(clr["cleared"])
        self.assertEqual(clr["removed_count"], 3)
        self.assertFalse(os.path.exists(sug_root))

    def test_convolve_ir_outside_cwd_pcm24_shared_helper_and_syntax_error(self) -> None:
        proj_dir = os.path.join(self.tmp.name, "conv_proj")
        ir_dir = os.path.join(proj_dir, "custom_irs")
        os.makedirs(ir_dir, exist_ok=True)
        os.makedirs(os.path.join(proj_dir, "render"), exist_ok=True)

        # Tiny 16-sample impulse WAV in `custom_irs/room_ir.wav`
        import wave as _wave

        ir_wav = os.path.join(ir_dir, "room_ir.wav")
        ir_samples = np.zeros(16, dtype="<i2")
        ir_samples[0] = 24000
        ir_samples[4] = 8000
        with _wave.open(ir_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(44100)
            wf.writeframes(ir_samples.tobytes())

        base_conv_song = """from monochord import *

MOD_BASS, MOD_LEAD = 0.5, 1.0


def play_shared(role):
    if role == "lead":
        play("E4", synth="fm", mod_index=MOD_LEAD, sustain=0.6, release=0.1, amp=0.25)
    else:
        play("C2", synth="fm", mod_index=MOD_BASS, sustain=0.6, release=0.1, amp=0.25)
    sleep(2.0)


with run_track("render/song.wav", play_after=False):
    use_bpm(120)
    use_sample_dir("custom_irs")

    @in_thread
    def bass():
        with fx("echo", phase=0.5, mix=0.25):
            for _ in range(12):
                play_shared("bass")

    @in_thread
    def lead():
        with fx("convolve", ir="room_ir", mix=0.35):
            for _ in range(12):
                play_shared("lead")
"""
        script_p = os.path.join(proj_dir, "song.py")
        with open(script_p, "w", encoding="utf-8") as f:
            f.write(base_conv_song)

        # Render 24-bit PCM baseline WAV
        from monochord.core.samples import get_active_project_path, set_active_project_path
        from monochord.dsl.threads import set_session
        from monochord.player import _trace_movement_script_impl

        _, conv_sess = _trace_movement_script_impl(script_p, raise_on_error=True)
        assert conv_sess is not None
        conv_sess.backend.set_audio_format("pcm24")
        conv_sess.backend.compute_lufs = False
        prev_p = get_active_project_path()
        prev_s = set_session(conv_sess)
        set_active_project_path(proj_dir)
        try:
            conv_sess.backend.render_wav(
                os.path.join(proj_dir, "render", "song.wav"),
                collect_stem_stats=False,
            )
        finally:
            set_active_project_path(prev_p)
            set_session(prev_s)

        # Edit tuple-unpacked `MOD_LEAD` and the `role == "lead"` branch of `play_shared`; `bass` is untouched!
        sug_conv = base_conv_song.replace(
            "MOD_BASS, MOD_LEAD = 0.5, 1.0",
            "MOD_BASS, MOD_LEAD = 0.5, 6.5",
        )
        sug_dir = _write_suggestion(
            proj_dir,
            "s01_fm_conv",
            sug_conv,
            {"start_s": 1.0, "duration_s": 10.0},
        )

        # Also add a broken suggestion with a SyntaxError to verify error filename sanitization
        _write_suggestion(
            proj_dir,
            "s02_syntax_err",
            "from monochord import *\ndef broken(:\n    pass\n",
            {"start_s": 1.0, "duration_s": 10.0},
        )

        outside_cwd = os.path.join(self.tmp.name, "outside_dir")
        os.makedirs(outside_cwd, exist_ok=True)
        prev_cwd = os.getcwd()
        try:
            os.chdir(outside_cwd)
            rc, out, _ = _run_cli("suggest", "render", proj_dir, "--all", "--json")
        finally:
            os.chdir(prev_cwd)

        self.assertEqual(rc, 1)
        rep = json.loads(out)
        self.assertEqual([r["id"] for r in rep["rendered"]], ["s01_fm_conv"])
        rendered_item = rep["rendered"][0]
        # `bass` shares `play_shared` and tuple assignment line, yet its events did not change -> excluded!
        self.assertEqual(rendered_item["diff_stems"], ["lead"])

        with WavStreamReader(os.path.join(sug_dir, "clip.wav")) as probe:
            self.assertEqual(probe.audio_format, "pcm24")

        self.assertEqual(len(rep["errors"]), 1)
        err_msg = rep["errors"][0]["message"]
        self.assertIn("_suggestions/s02_syntax_err/song.py", err_msg)
        self.assertNotIn(".suggest_", err_msg)


if __name__ == "__main__":
    unittest.main()
