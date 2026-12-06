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
    SuggestController,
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


def _write_f32_stereo_wav(path: str, samples: np.ndarray, sample_rate: int = 44100) -> None:
    import struct as _struct

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arr = np.ascontiguousarray(samples, dtype="<f4")
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    n_frames, ch = arr.shape
    raw = arr.tobytes()
    hdr = _struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(raw),
        b"WAVE",
        b"fmt ",
        16,
        3,  # IEEE float32
        ch,
        sample_rate,
        sample_rate * ch * 4,
        ch * 4,
        32,
        b"data",
        len(raw),
    )
    with open(path, "wb") as f:
        f.write(hdr + raw)


def _make_synthetic_suggest_project(
    root_dir: str,
    sr: int = 44100,
    orig_dur_s: float = 4.0,
) -> str:
    os.makedirs(os.path.join(root_dir, "render"), exist_ok=True)
    with open(os.path.join(root_dir, "song.py"), "w", encoding="utf-8") as f:
        f.write(_BASE_SONG)
    n_orig = int(round(orig_dur_s * sr))
    orig = np.empty((n_orig, 2), dtype=np.float32)
    orig[:, 0] = 0.40
    orig[:, 1] = -0.30
    _write_f32_stereo_wav(os.path.join(root_dir, "render", "song.wav"), orig, sample_rate=sr)
    return root_dir


def _add_synthetic_suggestion(
    proj_dir: str,
    sug_id: str,
    start_s: float,
    duration_s: float,
    clip_samples: np.ndarray,
    sr: int = 44100,
    pad_pre_s: float = 0.025,
    timing_matches: bool = True,
    orig_duration_s: float = 4.0,
    sug_duration_s: float = None,
    title: str = "Synthetic Suggestion",
    rationale: str = "Test rationale.",
    diff_stems: list = None,
    song_code: str = None,
) -> str:
    sug_dir = os.path.join(proj_dir, "_suggestions", sug_id)
    os.makedirs(sug_dir, exist_ok=True)
    code = song_code if song_code is not None else _BASE_SONG
    with open(os.path.join(sug_dir, "song.py"), "w", encoding="utf-8") as f:
        f.write(code)
    clip_start_frame = max(0, int(round(max(0.0, start_s - pad_pre_s) * sr)))
    clip_start_s = round(clip_start_frame / float(sr), 6)
    actual_pre = round(max(0.0, start_s - clip_start_s), 6)
    clip_path = os.path.join(sug_dir, "clip.wav")
    _write_f32_stereo_wav(clip_path, clip_samples, sample_rate=sr)
    clip_end_s = round((clip_start_frame + len(clip_samples)) / float(sr), 6)
    eff_sug_dur = sug_duration_s if sug_duration_s is not None else (orig_duration_s if timing_matches else clip_end_s)
    meta = {
        "id": sug_id,
        "title": title,
        "summary": f"Summary for {sug_id}",
        "rationale": rationale,
        "start_s": start_s,
        "duration_s": duration_s,
        "clip_start_s": clip_start_s,
        "clip_end_s": clip_end_s,
        "pad_pre_s": actual_pre,
        "pad_post_s": round(max(0.0, clip_end_s - (start_s + duration_s)), 6),
        "detected_change_s": start_s,
        "timing_matches": timing_matches,
        "orig_duration_s": orig_duration_s,
        "sug_duration_s": eff_sug_dur,
        "diff_stems": diff_stems if diff_stems is not None else ["lead"],
        "diff_lines": 2,
        "line_status": {"lines": {"12": "modified"}, "deleted_after": {}},
        "rendered_at": "2026-12-06T00:00:00Z",
        "warnings": [],
    }
    with open(os.path.join(sug_dir, "suggestion.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(sug_dir, "song.diff"), "w", encoding="utf-8") as f:
        f.write("--- song.py\n+++ _suggestions/song.py\n@@ -12 +12 @@\n-old\n+new\n")
    return sug_dir


class TestSuggestControllerTransport(unittest.TestCase):
    """Priority 1.2 headless tests: splice crossfades, A/B flip, timing-mismatch fade/pause, browse, snapshot, decisions."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_splice_crossfades_phase_alignment_isolation_and_chunk_invariance(self) -> None:
        sr = 44100
        proj = _make_synthetic_suggest_project(os.path.join(self.tmp.name, "splice_proj"), sr=sr, orig_dur_s=4.0)

        # s01: [1.0s, 2.0s] with 25ms pre/post pad -> clip covers [0.975s, 2.025s], constant (-0.50, +0.60)
        n_c1 = int(round(1.050 * sr))
        c1 = np.empty((n_c1, 2), dtype=np.float32)
        c1[:, 0] = -0.50
        c1[:, 1] = 0.60
        _add_synthetic_suggestion(proj, "s01_first", 1.0, 1.0, c1, sr=sr, pad_pre_s=0.025, timing_matches=True)

        # s02: [2.6s, 3.6s] -> must remain completely bypassed while s01 is selected!
        c2 = np.full((n_c1, 2), 0.90, dtype=np.float32)
        _add_synthetic_suggestion(proj, "s02_second", 2.6, 1.0, c2, sr=sr, pad_pre_s=0.025, timing_matches=True)

        with SuggestController(proj) as ctrl:
            self.assertEqual(ctrl.selected_index, 0)
            self.assertEqual(ctrl.source_mode, "suggestion")
            ctrl.set_playing(True)
            full_one_shot = ctrl.read_audio_frames(sr * 5)
            self.assertEqual(len(full_one_shot), 4 * sr)
            self.assertFalse(ctrl.playing)

        # Chunk-size invariance: streaming in 257-frame prime chunks matches one-shot bit-for-bit
        with SuggestController(proj) as ctrl_chunked:
            ctrl_chunked.set_playing(True)
            pieces = []
            while ctrl_chunked.playing:
                blk = ctrl_chunked.read_audio_frames(257)
                if len(blk) == 0:
                    break
                pieces.append(blk)
            full_chunked = np.vstack(pieces)
        self.assertTrue(np.array_equal(full_one_shot, full_chunked))

        xf = int(round(0.020 * sr))
        f_start = 1 * sr
        f_end = 2 * sr

        # 1) Pure baseline before 1.0s
        np.testing.assert_allclose(full_one_shot[:f_start, 0], 0.40, atol=1e-6)
        np.testing.assert_allclose(full_one_shot[:f_start, 1], -0.30, atol=1e-6)

        # 2) Click-free ~20ms crossfade across start_s (0.90 full-scale jump smoothed to <0.002/sample)
        entry_region = full_one_shot[f_start - 16 : f_start + xf + 16]
        max_entry_step = float(np.max(np.abs(np.diff(entry_region, axis=0))))
        self.assertLess(max_entry_step, 0.003)

        # 3) Pure suggestion interior [1.02s, 2.00s)
        np.testing.assert_allclose(full_one_shot[f_start + xf : f_end, 0], -0.50, atol=1e-6)
        np.testing.assert_allclose(full_one_shot[f_start + xf : f_end, 1], 0.60, atol=1e-6)

        # 4) Click-free ~20ms exit crossfade at end_s=2.0s back to baseline, continuing to 4.0s
        exit_region = full_one_shot[f_end - 16 : f_end + xf + 16]
        max_exit_step = float(np.max(np.abs(np.diff(exit_region, axis=0))))
        self.assertLess(max_exit_step, 0.003)

        # 5) Post-window [2.02s, 4.00s) plays baseline and strictly bypasses unselected s02 at [2.6s, 3.6s]!
        np.testing.assert_allclose(full_one_shot[f_end + xf :, 0], 0.40, atol=1e-6)
        np.testing.assert_allclose(full_one_shot[f_end + xf :, 1], -0.30, atol=1e-6)

        # 6) Verify exact sample phase alignment (`clip_idx = f - clip_start_frame`) & start_s=0.0 edge case
        sine_proj = _make_synthetic_suggest_project(os.path.join(self.tmp.name, "phase_proj"), sr=sr, orig_dur_s=3.0)
        clip_f0 = int(round((0.8 - 0.025) * sr))
        n_sine = int(round(1.05 * sr))
        song_frames = np.arange(clip_f0, clip_f0 + n_sine, dtype=np.float64)
        sine_wave = (0.5 * np.sin(2.0 * np.pi * 440.0 * song_frames / sr)).astype(np.float32)
        sine_stereo = np.column_stack([sine_wave, -sine_wave])
        _add_synthetic_suggestion(sine_proj, "s01_phase", 0.8, 1.0, sine_stereo, sr=sr, pad_pre_s=0.025, orig_duration_s=3.0)
        _add_synthetic_suggestion(
            sine_proj,
            "s02_zero_start",
            0.0,
            1.0,
            np.full((sr, 2), -0.25, dtype=np.float32),
            sr=sr,
            pad_pre_s=0.0,
            orig_duration_s=3.0,
        )

        with SuggestController(sine_proj) as p_ctrl:
            p_ctrl.set_playing(True)
            rendered_p = p_ctrl.read_audio_frames(3 * sr)
            mid_lo = int(round(0.85 * sr))
            mid_hi = int(round(1.75 * sr))
            expected_t = np.arange(mid_lo, mid_hi, dtype=np.float64)
            expected_l = (0.5 * np.sin(2.0 * np.pi * 440.0 * expected_t / sr)).astype(np.float32)
            np.testing.assert_allclose(rendered_p[mid_lo:mid_hi, 0], expected_l, atol=1e-6)

            # Switch to s02_zero_start (start_s=0.0, pad_pre_s=0.0, pad_post_s=0.0)
            p_ctrl.select_suggestion(1)
            p_ctrl.audition_selected()
            self.assertEqual(p_ctrl.position_seconds, 0.0)
            zero_out = p_ctrl.read_audio_frames(2 * sr)
            np.testing.assert_allclose(zero_out[: sr - xf, 0], -0.25, atol=1e-6)
            self.assertLess(float(np.max(np.abs(np.diff(zero_out[sr - xf - 8 : sr + 8], axis=0)))), 0.003)

    def test_mid_window_tab_ab_flip_sample_continuity_and_flush_epoch(self) -> None:
        sr = 44100
        proj = _make_synthetic_suggest_project(os.path.join(self.tmp.name, "ab_proj"), sr=sr, orig_dur_s=4.0)
        clip = np.full((int(round(2.05 * sr)), 2), -0.50, dtype=np.float32)
        _add_synthetic_suggestion(proj, "s01_ab", 1.0, 2.0, clip, sr=sr, pad_pre_s=0.025)

        with SuggestController(proj) as ctrl:
            ctrl.set_playing(True)
            # 1) Outside window (at 0.2s < 1.0s): Tab arms "original" without flushing queue
            ctrl.read_audio_frames(int(0.2 * sr))
            ep_before_outside = ctrl.flush_epoch
            self.assertEqual(ctrl.flip_source(), "original")
            self.assertEqual(ctrl.flush_epoch, ep_before_outside)
            self.assertEqual(ctrl.flip_source(), "suggestion")

            # Advance into middle of suggestion window (up to 1.4s)
            to_mid = int(1.4 * sr) - ctrl.cursor_frame
            pre_flip = ctrl.read_audio_frames(to_mid)
            self.assertAlmostEqual(float(pre_flip[-1, 0]), -0.50, places=5)
            cur_before_tab = ctrl.cursor_frame
            ep0 = ctrl.audio_flush_generation

            # 2) Mid-window Tab -> "original": zero cursor jump, flush_epoch increments, smooth ~20ms crossfade
            mode1 = ctrl.flip_source()
            self.assertEqual(mode1, "original")
            self.assertEqual(ctrl.cursor_frame, cur_before_tab)
            self.assertEqual(ctrl.audio_flush_generation, ep0 + 1)

            post_flip_orig = ctrl.read_audio_frames(int(0.2 * sr))
            seam1 = np.vstack([pre_flip[-8:], post_flip_orig[: int(0.025 * sr)]])
            self.assertLess(float(np.max(np.abs(np.diff(seam1, axis=0)))), 0.003)
            np.testing.assert_allclose(post_flip_orig[-64:, 0], 0.40, atol=1e-6)

            # 3) Mid-window Tab -> "suggestion": smooth ~20ms crossfade back to suggestion (-0.50)
            ep1 = ctrl.flush_epoch
            mode2 = ctrl.flip_source()
            self.assertEqual(mode2, "suggestion")
            self.assertEqual(ctrl.flush_epoch, ep1 + 1)

            post_flip_sug = ctrl.read_audio_frames(int(0.2 * sr))
            seam2 = np.vstack([post_flip_orig[-8:], post_flip_sug[: int(0.025 * sr)]])
            self.assertLess(float(np.max(np.abs(np.diff(seam2, axis=0)))), 0.003)
            np.testing.assert_allclose(post_flip_sug[-64:, 0], -0.50, atol=1e-6)

            # 4) Hardware queue latency compensation (`queued_seconds=0.10`): rewinds cursor to audible frame
            fed_cursor = ctrl.cursor_frame
            q_sec = 0.10
            ctrl.set_source_mode("original", queued_seconds=q_sec)
            self.assertEqual(ctrl.cursor_frame, fed_cursor - int(round(q_sec * sr)))

    def test_timing_matches_false_fadeout_autopause_and_extended_window(self) -> None:
        sr = 44100
        proj = _make_synthetic_suggest_project(os.path.join(self.tmp.name, "tm_proj"), sr=sr, orig_dur_s=4.0)

        # s01: timing_matches=False ending BEFORE baseline end (start=1.0s, dur=1.2s -> end=2.2s < 4.0s)
        c_short = np.full((int(round(1.25 * sr)), 2), -0.60, dtype=np.float32)
        _add_synthetic_suggestion(
            proj, "s01_tempo_mid", 1.0, 1.2, c_short, sr=sr, timing_matches=False, orig_duration_s=4.0, sug_duration_s=3.5
        )

        # s02: timing_matches=False extending PAST baseline end (start=2.5s, dur=3.0s -> end=5.5s > 4.0s)
        c_long = np.full((int(round(3.05 * sr)), 2), -0.45, dtype=np.float32)
        _add_synthetic_suggestion(
            proj, "s02_extended", 2.5, 3.0, c_long, sr=sr, timing_matches=False, orig_duration_s=4.0, sug_duration_s=6.0
        )

        with SuggestController(proj) as ctrl:
            # Case B1: play s01 across end_s=2.2s -> ~30ms fade to 0.0 and automatic pause at 2.2s
            ctrl.seek(0.9)
            ctrl.set_playing(True)
            out1 = ctrl.read_audio_frames(sr * 3)
            expected_len1 = int(round(2.2 * sr)) - int(round(0.9 * sr))
            self.assertEqual(len(out1), expected_len1)
            self.assertFalse(ctrl.playing)
            self.assertAlmostEqual(ctrl.position_seconds, 2.2, places=4)

            # Verify ~30ms fade-out ends at 0.0 without click
            fade_f = int(round(0.030 * sr))
            np.testing.assert_allclose(out1[-fade_f - 20 : -fade_f, 0], -0.60, atol=1e-5)
            self.assertLess(abs(float(out1[-1, 0])), 1e-5)
            self.assertLess(float(np.max(np.abs(np.diff(out1[-fade_f - 10 :], axis=0)))), 0.002)

            # Subsequent read while auto-paused MUST NOT read misaligned baseline frames after 2.2s
            after_pause = ctrl.read_audio_frames(2048)
            self.assertEqual(len(after_pause), 0)
            self.assertAlmostEqual(ctrl.position_seconds, 2.2, places=4)

            # Case B2: select s02 (end_s=5.5s > baseline 4.0s), play past 4.0s all the way to 5.5s
            ctrl.select_suggestion(1)
            ctrl.audition_selected(preroll_seconds=0.5)  # seeks to 2.0s
            self.assertAlmostEqual(ctrl.position_seconds, 2.0, places=4)
            self.assertAlmostEqual(ctrl.total_seconds, 5.5, places=4)

            # Play up to 4.8s (> 4.0s baseline) and verify Tab flip to "original" clamps safely to 4.0s
            to_4p8 = int(round(2.8 * sr))
            chunk_4p8 = ctrl.read_audio_frames(to_4p8)
            self.assertEqual(len(chunk_4p8), to_4p8)
            self.assertAlmostEqual(ctrl.position_seconds, 4.8, places=4)
            self.assertTrue(ctrl.playing)

            ep_pre = ctrl.flush_epoch
            ctrl.flip_source()  # -> "original" while at 4.8s > 4.0s
            self.assertEqual(ctrl.source_mode, "original")
            self.assertAlmostEqual(ctrl.position_seconds, 4.0, places=4)
            self.assertFalse(ctrl.playing)
            self.assertEqual(ctrl.flush_epoch, ep_pre + 1)

            # Now play s02 all the way to 5.5s fade-out and auto-pause
            ctrl.audition_selected(preroll_seconds=0.2)  # seeks to 2.3s
            rem = ctrl.read_audio_frames(sr * 5)
            self.assertEqual(len(rem), int(round((5.5 - 2.3) * sr)))
            self.assertFalse(ctrl.playing)
            self.assertAlmostEqual(ctrl.position_seconds, 5.5, places=4)
            self.assertLess(abs(float(rem[-1, 0])), 1e-5)

    def test_browse_jk_non_interrupting_vs_enter_preroll_and_jump_to_change(self) -> None:
        sr = 44100
        proj = _make_synthetic_suggest_project(os.path.join(self.tmp.name, "nav_proj"), sr=sr, orig_dur_s=8.0)
        c1 = np.full((int(round(2.05 * sr)), 2), -0.55, dtype=np.float32)
        c2 = np.full((int(round(2.05 * sr)), 2), 0.75, dtype=np.float32)
        _add_synthetic_suggestion(
            proj, "s01_early", 1.2, 2.0, c1, sr=sr, orig_duration_s=8.0, title="Early Lead", diff_stems=["lead"]
        )
        _add_synthetic_suggestion(
            proj, "s02_late", 5.0, 2.0, c2, sr=sr, orig_duration_s=8.0, title="Late Bass", diff_stems=["bass"]
        )

        with SuggestController(proj) as ctrl:
            # Enter on s01 (start_s=1.2 < 3.0) -> clamps pre-roll seek to 0.0s
            pos0 = ctrl.audition_selected(preroll_seconds=3.0)
            self.assertEqual(pos0, 0.0)
            self.assertTrue(ctrl.playing)
            self.assertEqual(ctrl.source_mode, "suggestion")

            # Advance to 1.8s (mid-splice inside s01)
            before_j = ctrl.read_audio_frames(int(round(1.8 * sr)))
            self.assertAlmostEqual(float(before_j[-1, 0]), -0.55, places=5)
            pos_at_j = ctrl.position_seconds

            # Press `j` (`select_delta(+1)`): updates selection WITHOUT seeking or pausing,
            # and smoothly crossfades (~20ms) from s01 clip (-0.55) back to baseline (+0.40)!
            sel2 = ctrl.select_delta(1)
            self.assertIsNotNone(sel2)
            self.assertEqual(ctrl.selected_index, 1)
            self.assertEqual(sel2.id, "s02_late")
            self.assertEqual(sel2.title, "Late Bass")
            self.assertEqual(sel2.diff_stems, ("bass",))
            self.assertAlmostEqual(ctrl.position_seconds, pos_at_j, places=6)
            self.assertTrue(ctrl.playing)

            after_j = ctrl.read_audio_frames(int(round(0.1 * sr)))
            seam_j = np.vstack([before_j[-8:], after_j[: int(round(0.025 * sr))]])
            self.assertLess(float(np.max(np.abs(np.diff(seam_j, axis=0)))), 0.003)
            np.testing.assert_allclose(after_j[-32:, 0], 0.40, atol=1e-6)

            # Press `Enter` (`audition_selected`) on s02 (start_s=5.0s) -> seeks to 2.0s (3.0s pre-roll)
            ep_before_enter = ctrl.flush_epoch
            pos_enter = ctrl.audition_selected(preroll_seconds=3.0)
            self.assertAlmostEqual(pos_enter, 2.0, places=4)
            self.assertEqual(ctrl.source_mode, "suggestion")
            self.assertTrue(ctrl.playing)
            self.assertEqual(ctrl.flush_epoch, ep_before_enter + 1)

            # Press `c` (`jump_to_change`) -> seeks straight to 5.0s (`start_s`)
            pos_c = ctrl.jump_to_change()
            self.assertAlmostEqual(pos_c, 5.0, places=4)
            self.assertEqual(ctrl.source_mode, "suggestion")
            self.assertTrue(ctrl.playing)
            direct_sug = ctrl.read_audio_frames(256)
            np.testing.assert_allclose(direct_sug[:, 0], 0.75, atol=1e-6)

    def test_snapshot_switches_movement_trace_without_leaking_temp_files(self) -> None:
        proj = _make_synthetic_suggest_project(
            os.path.join(self.tmp.name, "snap_proj"), sr=44100, orig_dur_s=14.0
        )
        with open(os.path.join(proj, "palette.py"), "w", encoding="utf-8") as f:
            f.write(_BASE_PALETTE)

        sug_code = _BASE_SONG.replace(
            "use_bpm(120)", 'use_bpm(96)\n    with section("Bridge", bars=7):\n        pass'
        ).replace(
            'play(n, synth="sine", sustain=0.6, release=0.1, amp=LEAD_GAIN * mult)',
            'play(transpose(n, 7), synth="tri", sustain=0.6, release=0.1, amp=0.35 * mult)',
        )
        c_buf = np.full((44100 * 10, 2), 0.15, dtype=np.float32)
        _add_synthetic_suggestion(
            proj,
            "s01_tempo_bridge",
            start_s=2.0,
            duration_s=10.0,
            clip_samples=c_buf,
            pad_pre_s=0.0,
            timing_matches=False,
            orig_duration_s=14.0,
            sug_duration_s=17.5,
            diff_stems=["lead"],
            song_code=sug_code,
        )

        with SuggestController(proj) as ctrl:
            # 1) Before start_s (at 0.5s): suggestion_audible is False -> orig_trace (120 BPM)
            ctrl.seek(0.5)
            snap_pre = ctrl.snapshot()
            self.assertFalse(snap_pre.in_suggestion_window)
            self.assertFalse(snap_pre.suggestion_audible)
            self.assertIs(snap_pre.trace, snap_pre.orig_trace)
            self.assertAlmostEqual(snap_pre.position.bpm, 120.0, places=2)
            self.assertEqual(snap_pre.line_status, {"lines": {}, "deleted_after": {}})

            # 2) Inside [2.0s, 12.0s] with source_mode="suggestion" -> sug_trace (96 BPM)
            ctrl.seek(4.0)
            snap_sug = ctrl.snapshot()
            self.assertTrue(snap_sug.in_suggestion_window)
            self.assertTrue(snap_sug.suggestion_audible)
            self.assertIs(snap_sug.trace, snap_sug.sug_trace)
            self.assertIsNot(snap_sug.orig_trace, snap_sug.sug_trace)
            self.assertAlmostEqual(snap_sug.position.bpm, 96.0, places=2)
            self.assertIsNotNone(snap_sug.section)
            self.assertEqual(snap_sug.section.name, "Bridge")
            self.assertEqual(snap_sug.diff_stem_names, ("lead",))
            self.assertEqual(len(snap_sug.diff_stems), 1)
            self.assertEqual(snap_sug.diff_stems[0].name, "lead")
            self.assertEqual(len(snap_sug.diff_stem_states), 1)
            self.assertEqual(snap_sug.line_status["lines"], {"12": "modified"})
            self.assertGreater(len(snap_sug.diff_lines), 0)

            # 3) Flip to "original" at 4.0s -> suggestion_audible becomes False -> orig_trace (120 BPM)
            ctrl.set_source_mode("original")
            snap_orig = ctrl.snapshot()
            self.assertTrue(snap_orig.in_suggestion_window)
            self.assertFalse(snap_orig.suggestion_audible)
            self.assertIs(snap_orig.trace, snap_orig.orig_trace)
            self.assertAlmostEqual(snap_orig.position.bpm, 120.0, places=2)
            self.assertEqual(snap_orig.line_status, {"lines": {}, "deleted_after": {}})

            # Verify sug_trace points cleanly to _suggestions/<id>/song.py and zero temp .py files leaked
            assert snap_sug.sug_trace is not None
            self.assertTrue(
                str(snap_sug.sug_trace.script_path).endswith(
                    os.path.join("_suggestions", "s01_tempo_bridge", "song.py")
                )
            )
            entries = os.listdir(proj)
            self.assertFalse(any(e.startswith(".suggest") for e in entries), entries)

    def test_single_key_atomic_decisions_persistence(self) -> None:
        proj = _make_synthetic_suggest_project(os.path.join(self.tmp.name, "dec_proj"))
        clip = np.full((44100, 2), 0.2, dtype=np.float32)
        _add_synthetic_suggestion(proj, "s01_alpha", 1.0, 1.0, clip, title="Alpha Proposal")
        _add_synthetic_suggestion(proj, "s02_beta", 2.0, 1.0, clip, title="Beta Proposal")

        dec_file = os.path.join(proj, "_suggestions", "decisions.json")
        with SuggestController(proj) as ctrl:
            self.assertEqual(ctrl.selected_suggestion.status, "pending")

            # `y` -> accepted
            item_acc = ctrl.set_decision("accepted")
            self.assertEqual(item_acc.status, "accepted")
            self.assertEqual(ctrl.selected_suggestion.status, "accepted")
            self.assertEqual(ctrl.snapshot().suggestions[0].status, "accepted")

            # `x` on s02 -> rejected
            ctrl.select_delta(1)
            item_rej = ctrl.set_decision("rejected")
            self.assertEqual(item_rej.status, "rejected")

            # `u` on s02 -> back to pending, then rejected again
            self.assertEqual(ctrl.set_decision("pending").status, "pending")
            ctrl.set_decision("rejected")

            with self.assertRaises(ValueError):
                ctrl.set_decision("maybe")

            expected_sha = ctrl.baseline_sha

        # Verify atomic decisions.json structure and zero leftover .tmp files
        sug_entries = os.listdir(os.path.join(proj, "_suggestions"))
        self.assertFalse(any(".tmp." in e for e in sug_entries), sug_entries)
        with open(dec_file, "r", encoding="utf-8") as f:
            raw_dec = json.load(f)
        decisions = raw_dec["decisions"]
        self.assertEqual(decisions["s01_alpha"]["status"], "accepted")
        self.assertEqual(decisions["s01_alpha"]["title"], "Alpha Proposal")
        self.assertEqual(decisions["s01_alpha"]["baseline_sha"], expected_sha)
        self.assertRegex(decisions["s01_alpha"]["decided_at"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
        self.assertEqual(decisions["s02_beta"]["status"], "rejected")
        self.assertEqual(decisions["s02_beta"]["title"], "Beta Proposal")

        # Reload in fresh controller -> decisions persist
        with SuggestController(proj) as ctrl2:
            self.assertEqual([s.status for s in ctrl2.suggestions], ["accepted", "rejected"])

    def test_sdl_lookahead_queue_edge_cases_and_empty_unrendered_safety(self) -> None:
        sr = 44100
        proj = _make_synthetic_suggest_project(os.path.join(self.tmp.name, "queue_proj"), sr=sr, orig_dur_s=6.0)
        c1 = np.full((int(round(1.55 * sr)), 2), -0.60, dtype=np.float32)
        c2 = np.full((int(round(1.55 * sr)), 2), 0.85, dtype=np.float32)
        # Overlapping suggestions: s01=[1.0s, 2.5s] (timing_matches=True), s02=[1.0s, 2.5s] (timing_matches=True)
        _add_synthetic_suggestion(proj, "s01_ov", 1.0, 1.5, c1, sr=sr, pad_pre_s=0.025, orig_duration_s=6.0)
        _add_synthetic_suggestion(proj, "s02_ov", 1.0, 1.5, c2, sr=sr, pad_pre_s=0.025, orig_duration_s=6.0)
        # s03=[3.5s, 4.7s] with timing_matches=False (ends before baseline 6.0s)
        c3 = np.full((int(round(1.25 * sr)), 2), -0.50, dtype=np.float32)
        _add_synthetic_suggestion(
            proj, "s03_tm_false", 3.5, 1.2, c3, sr=sr, pad_pre_s=0.025, timing_matches=False, orig_duration_s=6.0, sug_duration_s=5.2
        )

        with SuggestController(proj) as ctrl:
            # 1a) Lookahead queue crossed prev_sel.start_s (`audible_f=0.95s < 1.0s < cursor=1.05s`), press `j`:
            ctrl.seek(0.90)
            ctrl.set_source_mode("suggestion")
            ctrl.set_playing(True)
            fed_pre = ctrl.read_audio_frames(int(round(0.15 * sr)))  # cursor now at 1.05s (inside s01!)
            audible_rel = int(round(0.05 * sr))  # audible is at 0.95s -> queued_seconds = 0.10s
            ep0 = ctrl.flush_epoch
            ctrl.select_suggestion(2, queued_seconds=0.10)  # switch to s03 [3.5s, 4.7s]
            self.assertEqual(ctrl.flush_epoch, ep0 + 1)
            self.assertEqual(ctrl.cursor_frame, int(round(0.95 * sr)))
            after_lookahead_j = ctrl.read_audio_frames(int(round(0.20 * sr)))
            seam_la = np.vstack([fed_pre[:audible_rel][-8:], after_lookahead_j[:64]])
            self.assertLess(float(np.max(np.abs(np.diff(seam_la, axis=0)))), 1e-5)
            np.testing.assert_allclose(after_lookahead_j[:, 0], 0.40, atol=1e-6)

            # 1b) Overlapping s01 & s02 mid-splice `j` browse: crossfades to baseline (0.40), NEVER jumps into s02 (0.85)!
            ctrl.select_suggestion(0)
            ctrl.audition_selected(preroll_seconds=0.2)  # seeks to 0.8s
            played_ov = ctrl.read_audio_frames(int(round(0.8 * sr)))  # cursor at 1.6s, pure s01 (-0.60)
            audible_cut = len(played_ov) - int(round(0.08 * sr))  # audible at 1.52s
            ctrl.select_delta(1, queued_seconds=0.08)  # browse to overlapping s02 [1.0s, 2.5s]
            self.assertEqual(ctrl.selected_index, 1)
            self.assertEqual(ctrl.source_mode, "original")
            self.assertEqual(ctrl.cursor_frame, int(round(1.52 * sr)))
            after_ov_j = ctrl.read_audio_frames(int(round(0.10 * sr)))
            seam_ov = np.vstack([played_ov[:audible_cut][-8:], after_ov_j[: int(round(0.025 * sr))]])
            self.assertLess(float(np.max(np.abs(np.diff(seam_ov, axis=0)))), 0.003)
            np.testing.assert_allclose(after_ov_j[-32:, 0], 0.40, atol=1e-6)

            # 1c) `j`/`k` while inside new_sel's 20ms exit crossfade tail [2.500s, 2.520s) disarms cleanly
            ctrl.select_suggestion(2)  # s03 at [3.5s, 4.7s]
            ctrl.seek(2.505)
            ctrl.set_source_mode("suggestion")
            ctrl.set_playing(True)
            ctrl.select_suggestion(1)  # s02 whose exit tail covers [2.500s, 2.520s)
            self.assertEqual(ctrl.source_mode, "original")

            # 2a) Pause queue-rewind across `start_s`: jump_to_change (1.0s) -> read 40ms -> pause w/ queued_seconds=0.08 -> resume
            ctrl.select_suggestion(0)
            ctrl.jump_to_change()  # cursor at 1.00s, _skip_entry_xfade=True
            ctrl.read_audio_frames(int(round(0.04 * sr)))  # cursor at 1.04s
            ctrl.set_playing(False, queued_seconds=0.08)  # rewinds cursor to 0.96s (< 1.00s!)
            self.assertAlmostEqual(ctrl.position_seconds, 0.96, places=4)
            ctrl.set_playing(True)
            resumed_across_start = ctrl.read_audio_frames(int(round(0.10 * sr)))
            self.assertLess(float(np.max(np.abs(np.diff(resumed_across_start, axis=0)))), 0.003)
            np.testing.assert_allclose(resumed_across_start[-16:, 0], -0.60, atol=1e-6)

            # 2b) Pause mid-entry-crossfade (at 1.008s) after audition_selected and resume -> starts in suggestion
            ctrl.audition_selected(preroll_seconds=0.1)  # 0.90s
            ctrl.read_audio_frames(int(round(0.108 * sr)))  # 1.008s
            ctrl.set_playing(False)
            ctrl.set_playing(True)
            resumed_mid_in = ctrl.read_audio_frames(64)
            np.testing.assert_allclose(resumed_mid_in[:, 0], -0.60, atol=1e-6)

            # 3) Rapid double-Tab mid-crossfade when SDL already pumped 2048 frames (>20ms xfade) ahead!
            ctrl.seek(1.40)
            ctrl.set_source_mode("suggestion")
            ctrl.set_playing(True)
            ctrl.read_audio_frames(512)  # pure s01 (-0.60) up to ~1.4116s
            f_tab1 = ctrl.cursor_frame
            ctrl.flip_source()  # Tab #1 at f_tab1: starts 20ms (882f) xfade [-0.60 -> +0.40]
            pumped_2048 = ctrl.read_audio_frames(2048)  # pumps 46.4ms (> 20ms xfade_end!)
            # User presses Tab #2 only 220 frames (~5ms) into the crossfade (`queued_seconds = (2048 - 220) / sr`)!
            q_double = (2048 - 220) / float(sr)
            ctrl.flip_source(queued_seconds=q_double)  # Tab #2 at f_tab1 + 220 -> reverses smoothly back to -0.60!
            self.assertEqual(ctrl.cursor_frame, f_tab1 + 220)
            post_tab2 = ctrl.read_audio_frames(2048)
            seam_dtab = np.vstack([pumped_2048[:220][-8:], post_tab2[: int(round(0.025 * sr))]])
            self.assertLess(float(np.max(np.abs(np.diff(seam_dtab, axis=0)))), 0.003)
            np.testing.assert_allclose(post_tab2[-64:, 0], -0.60, atol=1e-6)

            # 4) Transport keys (`Space`, `Tab`, `j`, `begin_scrub`) during `_auto_stopped` SDL drain (`queued_seconds > 0`)
            ctrl.select_suggestion(2)  # s03_tm_false [3.5s, 4.7s]
            ctrl.seek(4.50)
            ctrl.set_source_mode("suggestion")
            ctrl.set_playing(True)
            drained_1 = ctrl.read_audio_frames(sr)  # hits stop_frame at 4.70s -> _playing=False, _auto_stopped=True
            self.assertFalse(ctrl.playing)
            self.assertTrue(ctrl.snapshot(queued_seconds=0.10).playing)

            # 4a) `Space` (`toggle_play_pause`) during drain pauses immediately at audible 4.60s!
            ep_sp = ctrl.flush_epoch
            now_p = ctrl.toggle_play_pause(queued_seconds=0.10)
            self.assertFalse(now_p)
            self.assertFalse(ctrl.snapshot(queued_seconds=0.10).playing)
            self.assertAlmostEqual(ctrl.position_seconds, 4.60, places=4)
            self.assertEqual(ctrl.flush_epoch, ep_sp + 1)

            # 4b) `Tab` (`flip_source`) during drain flips to "original" at audible 4.60s, crossfades, and keeps playing to 6.0s!
            ctrl.set_playing(True)
            ctrl.read_audio_frames(sr)  # auto-stops at 4.70s again
            audible_keep = int(round(0.10 * sr))
            ctrl.flip_source(queued_seconds=0.10)  # audible at 4.60s -> switches to "original" & resumes!
            self.assertTrue(ctrl.playing)
            self.assertEqual(ctrl.source_mode, "original")
            self.assertAlmostEqual(ctrl.position_seconds, 4.60, places=4)
            cont_orig = ctrl.read_audio_frames(sr * 2)
            self.assertEqual(len(cont_orig), int(round(1.40 * sr)))  # plays 4.60s..6.00s!
            seam_drain_tab = np.vstack([drained_1[-audible_keep - 8 : -audible_keep], cont_orig[: int(round(0.025 * sr))]])
            self.assertLess(float(np.max(np.abs(np.diff(seam_drain_tab, axis=0)))), 0.003)

            # 4c) `j`/`k` (`select_delta`) during drain crossfades back to baseline and keeps playing!
            ctrl.audition_selected(preroll_seconds=0.0)
            ctrl.seek(4.50)
            ctrl.set_playing(True)
            ctrl.read_audio_frames(sr)  # auto-stops at 4.70s
            ctrl.select_delta(-1, queued_seconds=0.10)  # audible at 4.60s -> switches to s02, crossfades to original, keeps playing!
            self.assertTrue(ctrl.playing)
            self.assertEqual(ctrl.selected_index, 1)
            self.assertAlmostEqual(ctrl.position_seconds, 4.60, places=4)

            # 4d) `begin_scrub` / `end_scrub` during drain remembers audibly-playing state and resumes!
            ctrl.select_suggestion(2)
            ctrl.seek(4.55)
            ctrl.set_source_mode("suggestion")
            ctrl.set_playing(True)
            ctrl.read_audio_frames(sr)  # auto-stops at 4.70s
            ctrl.begin_scrub(1.0, queued_seconds=0.08)
            self.assertFalse(ctrl.playing)
            self.assertTrue(ctrl.end_scrub())
            self.assertTrue(ctrl.playing)
            ctrl.set_playing(False)

            # 5) Manual seek past `end_s` when `timing_matches=False` plays baseline [5.0s, 6.0s] cleanly
            ctrl.select_suggestion(2)  # s03 ends at 4.7s, baseline is 6.0s
            ctrl.set_source_mode("suggestion")
            ctrl.seek(5.0)
            self.assertFalse(ctrl.snapshot().suggestion_audible)
            ctrl.set_playing(True)
            tail_orig = ctrl.read_audio_frames(sr * 2)
            self.assertEqual(len(tail_orig), int(round(1.0 * sr)))
            np.testing.assert_allclose(tail_orig[:, 0], 0.40, atol=1e-6)

        # 6) Zero-suggestion & unrendered `_suggestions/` safety + live `reload_suggestions()`
        empty_proj = _make_synthetic_suggest_project(os.path.join(self.tmp.name, "empty_proj"), sr=sr, orig_dur_s=2.0)
        with open(os.path.join(empty_proj, "palette.py"), "w", encoding="utf-8") as f:
            f.write(_BASE_PALETTE)
        # Add an unrendered draft folder (missing clip.wav)
        _write_suggestion(empty_proj, "s01_unrendered_draft", _BASE_SONG)

        with SuggestController(empty_proj) as e_ctrl:
            self.assertEqual(e_ctrl.suggestions, ())
            self.assertEqual(e_ctrl.selected_index, -1)
            self.assertIsNone(e_ctrl.selected_suggestion)
            self.assertIsNone(e_ctrl.select_delta(1))
            self.assertEqual(e_ctrl.audition_selected(), 0.0)
            self.assertTrue(e_ctrl.playing)
            e_audio = e_ctrl.read_audio_frames(512)
            self.assertEqual(len(e_audio), 512)
            np.testing.assert_allclose(e_audio[:, 0], 0.40, atol=1e-6)
            e_snap = e_ctrl.snapshot()
            self.assertFalse(e_snap.suggestion_audible)
            self.assertIs(e_snap.trace, e_snap.orig_trace)
            with self.assertRaises(ValueError):
                e_ctrl.set_decision("accepted")

            # Now write clip.wav for s01_unrendered_draft and reload_suggestions()
            _write_f32_stereo_wav(
                os.path.join(empty_proj, "_suggestions", "s01_unrendered_draft", "clip.wav"),
                np.full((sr, 2), -0.20, dtype=np.float32),
                sample_rate=sr,
            )
            self.assertEqual(e_ctrl.reload_suggestions(), 1)
            self.assertEqual(e_ctrl.selected_index, 0)
            self.assertEqual(e_ctrl.selected_suggestion.id, "s01_unrendered_draft")


if __name__ == "__main__":
    unittest.main()
