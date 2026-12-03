"""Tests for Priority 4: Multi-movement suites:
1. `run_track(length=beats, tail="cut"|"fade"|"keep")` and `timeline_seconds` / `duration_seconds`
   tested at the start, inside a mid-piece `tempo_map`, and inside a `bus(fx=...)`.
2. Block continuity for `tail` modes.
3. `monochord stitch` CLI and `stitch_movements` (attacca auto-overlap, explicit `--overlap`,
   per-movement LUFS and `lufs_spread_db`, and loud error handling).
4. Shared `palette.py` parent-directory import across `check`, `render`, and `run`.
5. `monochord guide suite`.
"""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
import struct
import tempfile
import unittest
import wave

from monochord.check import check_script
from monochord.cli import main as cli_main
from monochord.dsl import api
from monochord import bus
from monochord.render import render_script
from monochord.stitch import stitch_movements


import numpy as np


def _read_wav_pcm(path: str):
    with wave.open(path, "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    samples = np.frombuffer(raw, dtype="<i2")
    return sr, ch, sw, n, samples, raw


class TestSuiteFeatures(unittest.TestCase):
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

    def test_run_track_length_and_tail_validation(self):
        with self.assertRaises(ValueError) as ctx:
            with api.run_track(None, play_after=False, length=4, tail="trim"):
                api.play("C4")
        self.assertIn("unknown tail mode 'trim'", str(ctx.exception))
        self.assertIn("'cut', 'fade', 'keep'", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx2:
            with api.run_track(None, play_after=False, length=0):
                api.play("C4")
        self.assertIn("positive number of beats", str(ctx2.exception))

        with self.assertRaises(ValueError) as ctx3:
            with api.run_track(None, play_after=False, length=-2.5):
                api.play("C4")
        self.assertIn("positive number of beats", str(ctx3.exception))

        with self.assertRaises((ValueError, TypeError)) as ctx4:
            with api.run_track(None, play_after=False, length=True):
                api.play("C4")
        self.assertIn("number of beats", str(ctx4.exception))

    def test_length_and_tail_at_start_constant_bpm(self):
        """Context 1: `run_track(length=..., tail=...)` at the start of a track."""
        for tail_mode in ("keep", "cut", "fade"):
            script_path = os.path.join(self.tmp.name, f"start_{tail_mode}.py")
            out_wav = os.path.join(self.tmp.name, f"start_{tail_mode}.wav")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(
                    f"""from monochord import *
with run_track({out_wav!r}, play_after=False, length=4, tail={tail_mode!r}):
    use_bpm(120)
    with fx("reverb", room=0.5, mix=0.5):
        play("C4", sustain=3.5, release=2.0, amp=0.5)
        sleep(4)
"""
                )
            chk_dry = check_script(script_path, analyze_audio=False)
            self.assertTrue(chk_dry["ok"], chk_dry["errors"])
            ren = render_script(script_path, output=out_wav, lufs=False)
            self.assertTrue(ren["ok"], ren["errors"])

            t_dry = chk_dry["tracks"][0]
            t_ren = ren["tracks"][0]

            # 4 beats at 120 BPM = 2.0 seconds timeline
            self.assertAlmostEqual(t_dry["timeline_seconds"], 2.0, places=2)
            self.assertAlmostEqual(t_ren["timeline_seconds"], 2.0, places=2)

            sr, ch, sw, n_frames, samples, _ = _read_wav_pcm(out_wav)
            self.assertEqual(sr, 44100)
            self.assertEqual(ch, 2)
            self.assertEqual(sw, 2)
            self.assertGreater(int(np.max(np.abs(samples))), 2000)

            if tail_mode == "keep":
                self.assertGreater(t_ren["duration_seconds"], 3.0)
                self.assertGreater(n_frames, int(3.0 * 44100))
            else:
                self.assertAlmostEqual(t_dry["duration_seconds"], 2.0, places=2)
                self.assertAlmostEqual(t_ren["duration_seconds"], 2.0, places=2)
                self.assertEqual(n_frames, 2 * 44100)
                # Final stereo sample must be 0 due to cut/fade ramp
                self.assertEqual(int(samples[-2]), 0)
                self.assertEqual(int(samples[-1]), 0)
                if tail_mode == "fade":
                    # In fade mode, the last 10ms should be much quieter than mid-track
                    mid_seg = samples[44100 * 2 : 44100 * 3].astype(np.float64)
                    end_seg = samples[-441 * 2 :].astype(np.float64)
                    mid_rms = float(np.dot(mid_seg, mid_seg)) / 44100
                    end_rms = float(np.dot(end_seg, end_seg)) / 441
                    self.assertLess(end_rms, mid_rms * 0.05)

    def test_length_and_tail_inside_mid_piece_tempo_map(self):
        """Context 2: `run_track(length=..., tail=...)` with a mid-piece `tempo_map` (main & thread)."""
        # 4 beats at 240 BPM (1.0s) + 4 beats at 120 BPM via tempo_map (2.0s) = 8 beats (3.0s).
        # Also test length=6 (midway through the tempo_map = 1.0s + 1.0s = 2.0s).
        for target_beats, expected_sec in [(8, 3.0), (6, 2.0)]:
            script_path = os.path.join(self.tmp.name, f"tmap_{target_beats}.py")
            out_wav = os.path.join(self.tmp.name, f"tmap_{target_beats}.wav")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(
                    f"""from monochord import *
with run_track({out_wav!r}, play_after=False, length={target_beats}, tail="cut"):
    use_bpm(240)

    @in_thread(name="sub")
    def sub():
        sleep(4)
        with tempo_map([(0, 120), (4, 120)]):
            play("G3", sustain=4, release=3.0, amp=0.3)
            sleep(4)

    play("C4", sustain=2, release=1.0, amp=0.3)
    sleep(4)
    with tempo_map([(0, 120), (4, 120)]):
        play("E4", sustain=4, release=3.0, amp=0.3)
        sleep(4)
"""
                )
            chk = check_script(script_path, analyze_audio=False)
            self.assertTrue(chk["ok"], chk["errors"])
            ren = render_script(script_path, output=out_wav, lufs=False)
            self.assertTrue(ren["ok"], ren["errors"])

            self.assertAlmostEqual(chk["tracks"][0]["timeline_seconds"], expected_sec, places=2)
            self.assertAlmostEqual(chk["tracks"][0]["duration_seconds"], expected_sec, places=2)
            self.assertAlmostEqual(ren["tracks"][0]["timeline_seconds"], expected_sec, places=2)
            self.assertAlmostEqual(ren["tracks"][0]["duration_seconds"], expected_sec, places=2)

            sr, _, _, n_frames, samples, _ = _read_wav_pcm(out_wav)
            self.assertEqual(n_frames, int(round(expected_sec * sr)))
            self.assertGreater(int(np.max(np.abs(samples))), 2000)

    def test_length_and_tail_inside_bus_fx_and_stems(self):
        """Context 3: `run_track(length=..., tail=...)` with `bus(fx=...)` and stem rendering."""
        script_path = os.path.join(self.tmp.name, "bus_tail.py")
        out_wav = os.path.join(self.tmp.name, "bus_tail.wav")
        stems_dir = os.path.join(self.tmp.name, "stems")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(
                f"""from monochord import *
from monochord import bus

with run_track({out_wav!r}, play_after=False, length=4, tail="fade"):
    use_bpm(120)
    with bus("hall", fx=fx("reverb", room=0.9, mix=1.0), send=0.4):
        @in_thread(name="lead")
        def lead():
            play("A4", sustain=3.0, release=3.0, amp=0.4)
            sleep(4)
        sleep(4)
"""
            )
        chk = check_script(script_path, analyze_audio=True)
        self.assertTrue(chk["ok"], chk["errors"])
        ren = render_script(script_path, output=out_wav, stems_dir=stems_dir, bus_stems=True)
        self.assertTrue(ren["ok"], ren["errors"])

        self.assertAlmostEqual(chk["tracks"][0]["duration_seconds"], 2.0, places=2)
        self.assertAlmostEqual(ren["tracks"][0]["duration_seconds"], 2.0, places=2)

        _, _, _, main_frames, _, _ = _read_wav_pcm(out_wav)
        self.assertEqual(main_frames, 2 * 44100)

        for stem_info in ren["tracks"][0]["stems"]:
            if stem_info.get("path"):
                _, _, _, stem_frames, stem_samples, _ = _read_wav_pcm(stem_info["path"])
                self.assertEqual(stem_frames, 2 * 44100)
                self.assertEqual(stem_samples[-2], 0)
                self.assertEqual(stem_samples[-1], 0)

    def test_block_continuity_and_numpy_parity_for_tail_modes(self):
        """Verify 4096-frame block continuity for tail modes."""
        for tail_mode in ("keep", "cut", "fade"):
            with self.subTest(tail=tail_mode):
                def _build_session():
                    captured = []
                    prev = api.set_session(api.Session())
                    prev_dry = api.set_dry_run(True, lambda s, o: captured.append(s))
                    try:
                        with api.run_track(None, play_after=False, length=1, tail=tail_mode):
                            api.use_bpm(120)
                            with bus("verb", fx=api.fx("reverb", room=0.4, mix=1.0), send=0.3):
                                api.play("C4", synth="saw", sustain=0.75, release=0.75, amp=0.4)
                                api.sleep(1)
                        return captured[0]
                    finally:
                        api.set_dry_run(*prev_dry)
                        api.set_session(prev)

                s_chunked = _build_session()
                pcm_chunked = b"".join(s_chunked.backend.render_blocks(block_frames=4096))

                s_single = _build_session()
                total_f = s_single.backend.total_frames
                pcm_single = b"".join(s_single.backend.render_blocks(block_frames=total_f + 100))

                self.assertEqual(len(pcm_chunked), len(pcm_single))
                self.assertEqual(pcm_chunked, pcm_single)

    def test_stitch_movements_auto_overlap_explicit_overlap_and_lufs_spread(self):
        """Verify `monochord stitch` attacca overlap, `--overlap`, and LUFS spread."""
        mvt1_py = os.path.join(self.tmp.name, "mvt1.py")
        mvt2_py = os.path.join(self.tmp.name, "mvt2.py")
        mvt1_wav = os.path.join(self.tmp.name, "mvt1.wav")
        mvt2_wav = os.path.join(self.tmp.name, "mvt2.wav")

        # Movement 1: louder (amp=0.65), 2 beats at 120 BPM (1.0s body) + short reverb/release tail
        with open(mvt1_py, "w", encoding="utf-8") as f:
            f.write(
                f"""from monochord import *
with run_track({mvt1_wav!r}, play_after=False, length=2, tail="keep"):
    use_bpm(120)
    with fx("reverb", room=0.4, mix=0.5):
        for _ in range(2):
            play("C4", synth="saw", sustain=0.8, release=1.2, cutoff=1800, amp=0.65)
            sleep(1)
"""
            )
        # Movement 2: quieter (amp=0.20), 2 beats at 120 BPM (1.0s body)
        with open(mvt2_py, "w", encoding="utf-8") as f:
            f.write(
                f"""from monochord import *
with run_track({mvt2_wav!r}, play_after=False, length=2, tail="fade"):
    use_bpm(120)
    for _ in range(2):
        play("G4", synth="tri", sustain=0.8, release=0.2, amp=0.20)
        sleep(1)
"""
            )

        r1 = render_script(mvt1_py, output=mvt1_wav, lufs=False)
        r2 = render_script(mvt2_py, output=mvt2_wav, lufs=False)
        self.assertTrue(r1["ok"])
        self.assertTrue(r2["ok"])
        dur1 = r1["tracks"][0]["duration_seconds"]
        dur2 = r2["tracks"][0]["duration_seconds"]
        self.assertGreater(dur1, 1.5)
        self.assertAlmostEqual(dur2, 1.0, places=2)

        # 1. Auto-overlap (attacca) via CLI --json
        suite_auto = os.path.join(self.tmp.name, "suite_auto.wav")
        rc, out, err = self.run_cli("stitch", mvt1_wav, mvt2_wav, "-o", suite_auto, "--json")
        self.assertEqual(rc, 0, err)
        rep_auto = json.loads(out)
        self.assertTrue(rep_auto["ok"])
        ov_sec = rep_auto["movements"][0]["overlap_seconds"]
        self.assertGreater(ov_sec, 0.2, "Expected auto tail detection to overlap mvt1's reverb tail")
        self.assertAlmostEqual(rep_auto["duration_seconds"], dur1 + dur2 - ov_sec, places=2)

        # Verify LUFS per movement and spread
        lufs1 = rep_auto["movements"][0]["lufs"]
        lufs2 = rep_auto["movements"][1]["lufs"]
        self.assertIsNotNone(lufs1)
        self.assertIsNotNone(lufs2)
        self.assertGreater(lufs1, lufs2 + 5.0)
        self.assertAlmostEqual(rep_auto["lufs_spread_db"], round(lufs1 - lufs2, 1), places=1)
        self.assertEqual([m["name"] for m in rep_auto["movements"]], ["mvt1.wav", "mvt2.wav"])

        # 2. Explicit overlap=0.0 (end-to-end concatenation)
        suite_zero = os.path.join(self.tmp.name, "suite_zero.wav")
        rep_zero = stitch_movements([mvt1_wav, mvt2_wav], output_path=suite_zero, overlap=0.0)
        self.assertAlmostEqual(rep_zero["duration_seconds"], dur1 + dur2, places=2)
        self.assertEqual(rep_zero["movements"][0]["overlap_seconds"], 0.0)

        # 3. Explicit overlap=0.5
        suite_one = os.path.join(self.tmp.name, "suite_one.wav")
        rep_one = stitch_movements([mvt1_wav, mvt2_wav], output_path=suite_one, overlap=0.5)
        self.assertAlmostEqual(rep_one["duration_seconds"], dur1 + dur2 - 0.5, places=2)
        self.assertAlmostEqual(rep_one["movements"][0]["overlap_seconds"], 0.5, places=2)

        # 4. Loud error handling
        rc_miss, _, err_miss = self.run_cli("stitch", os.path.join(self.tmp.name, "missing.wav"))
        self.assertEqual(rc_miss, 2)
        self.assertIn("movement WAV file not found", err_miss)

        rc_neg, _, err_neg = self.run_cli("stitch", mvt1_wav, mvt2_wav, "--overlap", "-1.0")
        self.assertEqual(rc_neg, 1)
        self.assertIn("overlap must be >= 0.0 seconds", err_neg)
        with self.assertRaises(ValueError) as ctx:
            stitch_movements([mvt1_wav, mvt2_wav], output_path=suite_one, overlap=-1.0)
        self.assertIn("overlap must be >= 0.0 seconds", str(ctx.exception))

        # 5. Human-readable CLI output and movement naming when files sit in <mvt>/render/song.wav
        import shutil
        mvt1_render_wav = os.path.join(self.tmp.name, "mvt1_intro", "render", "song.wav")
        mvt2_render_wav = os.path.join(self.tmp.name, "mvt2_finale", "render", "song.wav")
        os.makedirs(os.path.dirname(mvt1_render_wav), exist_ok=True)
        os.makedirs(os.path.dirname(mvt2_render_wav), exist_ok=True)
        shutil.copyfile(mvt1_wav, mvt1_render_wav)
        shutil.copyfile(mvt2_wav, mvt2_render_wav)

        suite_named = os.path.join(self.tmp.name, "suite_named.wav")
        rc_txt, out_txt, err_txt = self.run_cli(
            "stitch", mvt1_render_wav, mvt2_render_wav, "-o", suite_named
        )
        self.assertEqual(rc_txt, 0, err_txt)
        self.assertIn("2 movements", out_txt)
        self.assertIn("spread=", out_txt)
        self.assertIn("movement loudness spread", out_txt)
        self.assertIn("mvt1_intro", out_txt)
        self.assertIn("mvt2_finale", out_txt)

    def test_shared_palette_parent_import_and_suite_guide(self):
        """Verify movement scripts in `mvtN/song.py` import root `palette.py` in check, render, and run."""
        suite_dir = os.path.join(self.tmp.name, "my_suite")
        mvt1_dir = os.path.join(suite_dir, "mvt1_opening")
        os.makedirs(mvt1_dir, exist_ok=True)

        palette_path = os.path.join(suite_dir, "palette.py")
        with open(palette_path, "w", encoding="utf-8") as f:
            f.write(
                """from monochord import *
THEME_NOTES = ["C4", "E4", "G4"]
def play_theme_note(n):
    play(n, synth="tri", release=0.4, amp=0.4)
"""
            )

        song_path = os.path.join(mvt1_dir, "song.py")
        out_wav = os.path.join(mvt1_dir, "render", "song.wav")
        with open(song_path, "w", encoding="utf-8") as f:
            f.write(
                """from monochord import *
from palette import THEME_NOTES, play_theme_note

with run_track("render/song.wav", play_after=False, length=3, tail="fade"):
    use_bpm(120)
    for n in THEME_NOTES:
        play_theme_note(n)
        sleep(1)
"""
            )

        # Test from an unrelated working directory
        chk = check_script(song_path, analyze_audio=True)
        self.assertTrue(chk["ok"], chk["errors"])
        self.assertEqual(chk["tracks"][0]["notes"], 3)
        self.assertAlmostEqual(chk["tracks"][0]["duration_seconds"], 1.5, places=2)

        ren = render_script(song_path)
        self.assertTrue(ren["ok"], ren["errors"])
        self.assertTrue(os.path.isfile(out_wav))

        os.remove(out_wav)
        rc_run, _, err_run = self.run_cli("run", "--no-play", song_path)
        self.assertEqual(rc_run, 0, err_run)
        self.assertTrue(os.path.isfile(out_wav))

        # Also test `monochord guide suite`
        rc_g, out_g, err_g = self.run_cli("guide", "suite")
        self.assertEqual(rc_g, 0, err_g)
        self.assertIn("palette.py", out_g)
        self.assertIn("monochord stitch", out_g)

    def test_stitch_timeline_seams_and_per_transition_overlap(self):
        """Verify timeline-exact stitching (390/390/330/300/390 -> 1800s), sidecar fallback, and per-transition `--overlap`."""
        from array import array
        from monochord.backend.native.engine import _append_wav_timeline_chunk
        from monochord.stitch import _read_wav_timeline_seconds

        # 1. Verify `run_track` with tail="cut" ending in silence embeds timeline_seconds
        #    and does NOT get false-positive tail overlap under auto stitch.
        quiet_end_py = os.path.join(self.tmp.name, "quiet_end.py")
        quiet_end_wav = os.path.join(self.tmp.name, "quiet_end.wav")
        with open(quiet_end_py, "w", encoding="utf-8") as f:
            f.write(
                f"""from monochord import *
with run_track({quiet_end_wav!r}, play_after=False, length=4, tail="cut"):
    use_bpm(240)
    play("C4", synth="sine", sustain=0.5, release=0.1, amp=0.6)
    sleep(4)
"""
            )
        r_qe = render_script(quiet_end_py, output=quiet_end_wav, lufs=False)
        self.assertTrue(r_qe["ok"])
        with open(quiet_end_wav, "rb") as wf_raw:
            raw_bytes = wf_raw.read()
        self.assertIn(b"monochord:timeline_seconds=", raw_bytes)
        self.assertAlmostEqual(_read_wav_timeline_seconds(quiet_end_wav), 1.0, places=3)

        # Verify non-monochord WAV marker prefixes are ignored
        legacy_wav = os.path.join(self.tmp.name, "legacy_marker.wav")
        with open(legacy_wav, "wb") as lf:
            lf.write(raw_bytes.replace(b"monochord:timeline_seconds=", b"otherpkg:timeline_seconds="))
        self.assertIsNone(_read_wav_timeline_seconds(legacy_wav))

        suite_qe = os.path.join(self.tmp.name, "suite_qe.wav")
        rep_qe = stitch_movements([quiet_end_wav, quiet_end_wav], output_path=suite_qe, overlap="auto")
        self.assertEqual(rep_qe["movements"][0]["overlap_seconds"], 0.0)
        self.assertAlmostEqual(rep_qe["movements"][1]["start_seconds"], 1.0, places=3)
        self.assertAlmostEqual(rep_qe["timeline_seconds"], 2.0, places=3)
        self.assertAlmostEqual(rep_qe["duration_seconds"], 2.0, places=3)
        self.assertAlmostEqual(_read_wav_timeline_seconds(suite_qe), 2.0, places=3)

        # 2. Five movements with 390/390/330/300/390 s timelines and reverb tails -> exact 1800.0 s
        sr = 20
        timelines = [390.0, 390.0, 330.0, 300.0, 390.0]
        tails = [3.5, 4.0, 2.5, 3.0, 0.0]
        mvt_paths = []
        for idx, (tl_s, tail_s) in enumerate(zip(timelines, tails), start=1):
            p = os.path.join(self.tmp.name, f"five_mvt_{idx}.wav")
            n_body = int(round(tl_s * sr))
            n_tail = int(round(tail_s * sr))
            samples = array("h", [8000, 8000] * n_body + [1000, 1000] * n_tail)
            with wave.open(p, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(samples.tobytes())
            if idx == 4:
                # Test JSON sidecar fallback on movement 4 (no RIFF LIST chunk in WAV)
                with open(os.path.splitext(p)[0] + ".json", "w", encoding="utf-8") as jf:
                    json.dump({"timeline_seconds": tl_s}, jf)
            else:
                _append_wav_timeline_chunk(p, tl_s)
            mvt_paths.append(p)

        suite_1800 = os.path.join(self.tmp.name, "suite_1800.wav")
        rep_1800 = stitch_movements(mvt_paths, output_path=suite_1800)
        self.assertAlmostEqual(rep_1800["timeline_seconds"], 1800.0, places=2)
        self.assertAlmostEqual(rep_1800["duration_seconds"], 1800.0, places=2)
        self.assertEqual(
            [m["start_seconds"] for m in rep_1800["movements"]],
            [0.0, 390.0, 780.0, 1110.0, 1410.0],
        )
        self.assertEqual(
            [m["overlap_seconds"] for m in rep_1800["movements"]],
            [3.5, 4.0, 2.5, 3.0, 0.0],
        )

        # 3. Per-transition `--overlap auto,auto,0,auto` via CLI and Python API
        suite_per = os.path.join(self.tmp.name, "suite_per.wav")
        rc_p, out_p, err_p = self.run_cli(
            "stitch",
            *mvt_paths,
            "--overlap",
            "auto,auto,0,auto",
            "-o",
            suite_per,
            "--json",
        )
        self.assertEqual(rc_p, 0, err_p)
        rep_per = json.loads(out_p)
        # Seam 3 (after movement 3, which has 330s timeline + 2.5s tail = 332.5s) has 0 overlap,
        # so movement 4 starts at 780 + 332.5 = 1112.5s and suite totals 1802.5s.
        self.assertEqual(
            [m["overlap_seconds"] for m in rep_per["movements"]],
            [3.5, 4.0, 0.0, 3.0, 0.0],
        )
        self.assertEqual(
            [m["start_seconds"] for m in rep_per["movements"]],
            [0.0, 390.0, 780.0, 1112.5, 1412.5],
        )
        self.assertAlmostEqual(rep_per["duration_seconds"], 1802.5, places=2)

        # Verify sequence form with per-transition overlap
        s_seq = os.path.join(self.tmp.name, "s_per_seq.wav")
        rep_seq = stitch_movements(mvt_paths, output_path=s_seq, overlap=["auto", 1.5, 0, "auto"])
        self.assertEqual(
            [m["overlap_seconds"] for m in rep_seq["movements"]],
            [3.5, 1.5, 0.0, 3.0, 0.0],
        )

        # 4. External WAVs without timeline metadata fall back to tail detection
        ext1 = os.path.join(self.tmp.name, "ext1.wav")
        ext2 = os.path.join(self.tmp.name, "ext2.wav")
        ext_pcm = array("h", [12000, 12000] * (2 * sr) + [500, 500] * (1 * sr)).tobytes()
        for ep in (ext1, ext2):
            with wave.open(ep, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(ext_pcm)
        self.assertIsNone(_read_wav_timeline_seconds(ext1))
        rep_ext = stitch_movements([ext1, ext2], output_path=os.path.join(self.tmp.name, "suite_ext.wav"))
        self.assertAlmostEqual(rep_ext["movements"][0]["overlap_seconds"], 1.0, places=2)

        # 5. Loud error handling on malformed per-transition `--overlap`
        rc_cnt, _, err_cnt = self.run_cli("stitch", *mvt_paths, "--overlap", "auto,0")
        self.assertEqual(rc_cnt, 1)
        self.assertIn("expected 4 for 5 movements", err_cnt)

        rc_bad, _, err_bad = self.run_cli("stitch", *mvt_paths, "--overlap", "auto,foo,0,auto")
        self.assertEqual(rc_bad, 1)
        self.assertIn("invalid overlap token", err_bad)

    def test_stitch_limits_only_overlap_regions(self):
        """Verify `monochord stitch` soft-limits only summed overlap regions and preserves peaks > 0.8 elsewhere."""
        from array import array

        sr = 1000
        peak_i16 = int(round(0.945 * 32767))  # 30965 -> 0.9450
        mid_i16 = int(round(0.500 * 32767))   # 16384 -> 0.5000
        tail_i16 = int(round(0.100 * 32767))  # 3277  -> 0.1000
        hot_i16 = int(round(0.750 * 32767))   # 24575 -> 0.7500

        mvt1_wav = os.path.join(self.tmp.name, "chaconne_mvt1.wav")
        mvt2_wav = os.path.join(self.tmp.name, "chaconne_mvt2.wav")

        # mvt1: 0.8s body at 0.5 + 0.2s tail at 0.1
        mvt1_samples = array("h", [mid_i16, -mid_i16] * 800 + [tail_i16, -tail_i16] * 200)
        # mvt2: 0.2s intro at 0.1 + 0.8s body with 0.945 peak far from overlap
        mvt2_samples = array("h", [tail_i16, -tail_i16] * 200 + [peak_i16, -peak_i16] * 800)

        for path, samples in ((mvt1_wav, mvt1_samples), (mvt2_wav, mvt2_samples)):
            with wave.open(path, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(samples.tobytes())

        # 1. With overlap=0.0, all samples are outside overlap and must be preserved unchanged
        suite_zero = os.path.join(self.tmp.name, "suite_zero_limit.wav")
        rep_zero = stitch_movements([mvt1_wav, mvt2_wav], output_path=suite_zero, overlap=0.0)
        self.assertAlmostEqual(rep_zero["movements"][1]["peak"], 0.945, places=3)
        self.assertAlmostEqual(rep_zero["peak"], 0.945, places=3)
        _, _, _, _, zero_samples, _ = _read_wav_pcm(suite_zero)
        self.assertEqual(list(zero_samples), list(mvt1_samples) + list(mvt2_samples))

        # 2. With overlap=0.2, peak 0.945 outside overlap stays 0.945 (not re-limited to 0.924)
        suite_ov = os.path.join(self.tmp.name, "suite_ov_limit.wav")
        rep_ov = stitch_movements([mvt1_wav, mvt2_wav], output_path=suite_ov, overlap=0.2)
        self.assertAlmostEqual(rep_ov["peak"], 0.945, places=3)
        _, _, _, _, ov_samples, _ = _read_wav_pcm(suite_ov)
        # Non-overlap regions: frames [0, 800) from mvt1 and frames [1000, 1800) from mvt2[200:]
        self.assertEqual(list(ov_samples[: 800 * 2]), list(mvt1_samples[: 800 * 2]))
        self.assertEqual(list(ov_samples[1000 * 2 :]), list(mvt2_samples[200 * 2 :]))

        # 3. Hot overlap region where two movements sum above 1.0 is soft-limited without hard clipping
        hot1_wav = os.path.join(self.tmp.name, "hot1.wav")
        hot2_wav = os.path.join(self.tmp.name, "hot2.wav")
        hot1_samples = array("h", [mid_i16, -mid_i16] * 800 + [hot_i16, -hot_i16] * 200)
        hot2_samples = array("h", [hot_i16, -hot_i16] * 200 + [peak_i16, -peak_i16] * 800)
        for path, samples in ((hot1_wav, hot1_samples), (hot2_wav, hot2_samples)):
            with wave.open(path, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(samples.tobytes())

        suite_hot = os.path.join(self.tmp.name, "suite_hot.wav")
        rep_hot = stitch_movements([hot1_wav, hot2_wav], output_path=suite_hot, overlap=0.2)
        self.assertGreater(rep_hot["pre_limiter_peak"], 1.3)
        self.assertTrue(any("overlap sum peaked" in w for w in rep_hot["warnings"]))
        _, _, _, _, hot_out_samples, _ = _read_wav_pcm(suite_hot)
        # Non-overlap frames still preserve exact 0.945 PCM values
        self.assertEqual(list(hot_out_samples[: 800 * 2]), list(hot1_samples[: 800 * 2]))
        self.assertEqual(list(hot_out_samples[1000 * 2 :]), list(hot2_samples[200 * 2 :]))
        # Mid-overlap frame (away from 5ms edge ramp) is soft-limited below full scale (< 32767)
        mid_ov_sample = abs(hot_out_samples[900 * 2])
        self.assertGreater(mid_ov_sample, int(round(0.8 * 32767)))
        self.assertLess(mid_ov_sample, 32767)

    def test_stitch_reports_true_peak_db_for_suite_and_movements(self):
        """Verify `monochord stitch` reports BS.1770-4 `true_peak_db` next to `peak_db` on suite and movements."""
        from monochord.stitch import format_stitch_report

        sr = 44100
        n = 8820  # 0.2 s
        idx = np.arange(n, dtype=np.float64)
        taper = np.ones(n, dtype=np.float64)
        ramp = np.sin(0.5 * np.pi * np.arange(64, dtype=np.float64) / 64.0) ** 2
        taper[:64] = ramp
        taper[-64:] = ramp[::-1]

        # Movement 1: low-frequency sine (true_peak_db == peak_db == -6.0 dB)
        s1 = 0.5 * taper * np.sin(2.0 * np.pi * 440.0 * idx / sr)
        # Movement 2: fs/4 sine at 45 deg phase (peak_db == -9.0 dB, true_peak_db == -6.0 dBTP = +3.0 dB)
        s2 = 0.5 * taper * np.cos(0.5 * np.pi * idx + 0.25 * np.pi)

        paths = []
        for i, sig in enumerate((s1, s2), start=1):
            p = os.path.join(self.tmp.name, f"tp_mvt{i}.wav")
            q = np.round(sig * 32767.0).astype("<i2")
            inter = np.empty(2 * n, dtype="<i2")
            inter[0::2] = q
            inter[1::2] = q
            with wave.open(p, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(inter.tobytes())
            paths.append(p)

        suite_out = os.path.join(self.tmp.name, "tp_suite.wav")
        rep = stitch_movements(paths, output_path=suite_out, overlap=0.0)
        self.assertTrue(rep["ok"])

        top_keys = list(rep.keys())
        self.assertEqual(top_keys[top_keys.index("peak_db") + 1], "true_peak_db")
        self.assertGreaterEqual(rep["true_peak_db"], rep["peak_db"])

        m1, m2 = rep["movements"]
        for m in (m1, m2):
            m_keys = list(m.keys())
            self.assertEqual(m_keys[m_keys.index("peak_db") + 1], "true_peak_db")
            self.assertGreaterEqual(m["true_peak_db"], m["peak_db"])

        self.assertAlmostEqual(m1["peak_db"], -6.0, places=1)
        self.assertAlmostEqual(m1["true_peak_db"], -6.0, places=1)
        self.assertAlmostEqual(m2["peak_db"], -9.0, places=1)
        self.assertAlmostEqual(m2["true_peak_db"], -6.0, places=1)
        self.assertAlmostEqual(m2["true_peak_db"] - m2["peak_db"], 3.0, delta=0.15)

        txt = format_stitch_report(rep)
        self.assertIn("true_peak=-6.0dBTP", txt)

    def test_stitch_mono_movements_preserves_mono_wav_and_reports_mono_lufs_note(self):
        """Priority 3.3: stitching 1-channel mono WAVs writes a 1-channel suite WAV and reports mono BS.1770 LUFS."""
        from monochord.loudness import MONO_LUFS_NOTE, MONO_LUFS_TEXT_SUFFIX
        from monochord.stitch import format_stitch_report

        m1_py = os.path.join(self.tmp.name, "mono_m1.py")
        m2_py = os.path.join(self.tmp.name, "mono_m2.py")
        m1_wav = os.path.join(self.tmp.name, "mono_m1.wav")
        m2_wav = os.path.join(self.tmp.name, "mono_m2.wav")
        st1_wav = os.path.join(self.tmp.name, "stereo_m1.wav")

        for py_path, note_name, amp in ((m1_py, "A4", 0.5), (m2_py, "E4", 0.35)):
            with open(py_path, "w", encoding="utf-8") as f:
                f.write(
                    f"""from monochord import *
with run_track("ignored.wav", play_after=False, length=2, tail="cut"):
    use_bpm(60)
    play({note_name!r}, synth="sine", pan=0.0, amp={amp}, attack=0.02, sustain=1.8, release=0.1)
    sleep(2)
"""
                )

        r_m1 = render_script(m1_py, output=m1_wav, mono=True)
        r_m2 = render_script(m2_py, output=m2_wav, mono=True)
        r_st1 = render_script(m1_py, output=st1_wav, mono=False)
        self.assertTrue(r_m1["ok"], r_m1)
        self.assertTrue(r_m2["ok"], r_m2)
        self.assertTrue(r_st1["ok"], r_st1)

        mono_suite = os.path.join(self.tmp.name, "mono_suite.wav")
        rep_mono = stitch_movements([m1_wav, m2_wav], output_path=mono_suite, overlap=0.0)
        self.assertTrue(rep_mono["ok"], rep_mono)
        self.assertEqual(rep_mono["channels"], 1)

        with wave.open(mono_suite, "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 44100)

        top_keys = list(rep_mono.keys())
        self.assertEqual(top_keys[top_keys.index("lufs") + 1], "lufs_note")
        self.assertEqual(rep_mono["lufs_note"], MONO_LUFS_NOTE)

        for mov in rep_mono["movements"]:
            self.assertEqual(mov["channels"], 1)
            m_keys = list(mov.keys())
            self.assertEqual(m_keys[m_keys.index("lufs") + 1], "lufs_note")
            self.assertEqual(mov["lufs_note"], MONO_LUFS_NOTE)

        # Movement 1 in mono stitch is 3.01 LU below its dual-mono stereo counterpart
        stereo_suite = os.path.join(self.tmp.name, "stereo_suite.wav")
        rep_stereo = stitch_movements([st1_wav, st1_wav], output_path=stereo_suite, overlap=0.0)
        self.assertNotIn("lufs_note", rep_stereo)
        self.assertNotIn("lufs_note", rep_stereo["movements"][0])
        self.assertAlmostEqual(
            rep_mono["movements"][0]["lufs"] - rep_stereo["movements"][0]["lufs"],
            -3.01,
            delta=0.11,
        )

        txt_mono = format_stitch_report(rep_mono)
        txt_stereo = format_stitch_report(rep_stereo)
        self.assertIn(MONO_LUFS_TEXT_SUFFIX, txt_mono)
        self.assertNotIn("mono BS.1770", txt_stereo)

    def test_stitch_mixed_mono_and_stereo_movements_normalizes_bs1770_spread(self):
        """Mixed 1ch + 2ch stitch normalizes 1ch movements by +3.01 LU (dual-mono upmix) for spread & warnings."""
        from monochord.loudness import MONO_LUFS_NOTE

        eq_py = os.path.join(self.tmp.name, "eq_mvt.py")
        quiet_py = os.path.join(self.tmp.name, "quiet_mvt.py")
        m_eq_1ch = os.path.join(self.tmp.name, "m_eq_1ch.wav")
        m_eq_2ch = os.path.join(self.tmp.name, "m_eq_2ch.wav")
        m_quiet_1ch = os.path.join(self.tmp.name, "m_quiet_1ch.wav")

        for py_path, amp in ((eq_py, 0.5), (quiet_py, 0.12)):
            with open(py_path, "w", encoding="utf-8") as f:
                f.write(
                    f"""from monochord import *
with run_track("ignored.wav", play_after=False, length=2, tail="cut"):
    use_bpm(60)
    play("A4", synth="sine", pan=0.0, amp={amp}, attack=0.02, sustain=1.8, release=0.1)
    sleep(2)
"""
                )

        self.assertTrue(render_script(eq_py, output=m_eq_1ch, mono=True)["ok"])
        self.assertTrue(render_script(eq_py, output=m_eq_2ch, mono=False)["ok"])
        self.assertTrue(render_script(quiet_py, output=m_quiet_1ch, mono=True)["ok"])

        # 1. Equal-amplitude 1ch + 2ch: in stereo `suite.wav`, 1ch is duplicated to L & R so both play
        #    at identical dual-mono loudness; spread must be ~0.0 LU with no false >4.0 LU warning.
        mixed_bal_wav = os.path.join(self.tmp.name, "mixed_bal.wav")
        rep_bal = stitch_movements([m_eq_1ch, m_eq_2ch], output_path=mixed_bal_wav, overlap=0.0)
        self.assertTrue(rep_bal["ok"], rep_bal)
        with wave.open(mixed_bal_wav, "rb") as wf:
            self.assertEqual(wf.getnchannels(), 2)
        self.assertNotIn("channels", rep_bal)
        self.assertNotIn("lufs_note", rep_bal)

        mov1, mov2 = rep_bal["movements"]
        self.assertEqual(mov1["channels"], 1)
        self.assertEqual(mov1["lufs_note"], MONO_LUFS_NOTE)
        self.assertNotIn("lufs_note", mov2)
        self.assertAlmostEqual(mov1["lufs"] - mov2["lufs"], -3.01, delta=0.11)

        # Suite-equivalent spread normalizes mov1 (+3.01 LU), matching suite["lufs"] and mov2["lufs"]
        self.assertLessEqual(rep_bal["lufs_spread_db"], 0.1)
        self.assertAlmostEqual(rep_bal["lufs"], rep_bal["lufs_max"], delta=0.15)
        self.assertEqual(rep_bal["warnings"], [])

        # 2. Genuinely unbalanced 1ch (-12.4 dB) + 2ch: warning fires and explicitly cites mono upmix
        mixed_unbal_wav = os.path.join(self.tmp.name, "mixed_unbal.wav")
        rep_unbal = stitch_movements([m_quiet_1ch, m_eq_2ch], output_path=mixed_unbal_wav, overlap=0.0)
        self.assertTrue(rep_unbal["ok"], rep_unbal)
        self.assertGreater(rep_unbal["lufs_spread_db"], 10.0)
        self.assertEqual(len(rep_unbal["warnings"]), 1)
        self.assertIn("mono upmixed to dual-mono", rep_unbal["warnings"][0])

    @staticmethod
    def _read_riff_data_chunk(path: str) -> bytes:
        with open(path, "rb") as f:
            hdr = f.read(12)
            riff, _, wave_tag = struct.unpack("<4sI4s", hdr)
            assert riff == b"RIFF" and wave_tag == b"WAVE"
            while True:
                chdr = f.read(8)
                if len(chdr) < 8:
                    raise AssertionError(f"no data chunk in {path}")
                cid, csize = struct.unpack("<4sI", chdr)
                if cid == b"data":
                    return f.read(csize)
                f.seek(csize + (csize % 2), os.SEEK_CUR)

    def test_stitch_gap_uniform_formats_mono_bit_exact_and_lufs_invariance(self):
        """Priority 3.5: `--gap 1.5` (alone and with `--overlap 0 --json`) across pcm16, pcm24, float32, and mono."""
        from monochord.api_spec import build_api_spec
        from monochord.backend.native.engine import _WavWriter, _append_wav_timeline_chunk
        from monochord.loudness import read_wav_info
        from monochord.stitch import (
            _encode_stitched_mono,
            _encode_stitched_stereo,
            _read_wav_timeline_seconds,
            format_stitch_report,
        )

        sr = 44100
        n1 = int(round(0.6 * sr))   # 0.5s musical timeline + 0.1s reverb tail
        n2 = int(round(0.5 * sr))   # 0.5s musical timeline (>= 400ms BS.1770 LUFS block)
        gap_sec = 0.25
        gap_frames = int(round(gap_sec * sr))

        t1 = np.arange(n1, dtype=np.float64) / sr
        t2 = np.arange(n2, dtype=np.float64) / sr
        m1_l = 0.65 * np.sin(2.0 * np.pi * 440.0 * t1)
        m1_r = 0.55 * np.cos(2.0 * np.pi * 440.0 * t1)
        # Attenuate last 0.1s of m1 to simulate a decaying tail
        tail_start = int(round(0.5 * sr))
        m1_l[tail_start:] *= 0.2
        m1_r[tail_start:] *= 0.2
        m2_l = 0.25 * np.sin(2.0 * np.pi * 660.0 * t2)
        m2_r = -0.25 * np.sin(2.0 * np.pi * 660.0 * t2)
        m1_mono_sig = 0.60 * np.sin(2.0 * np.pi * 440.0 * t1)
        m2_mono_sig = 0.25 * np.sin(2.0 * np.pi * 660.0 * t2)

        for fmt, bps in (("pcm16", 2), ("pcm24", 3), ("float32", 4)):
            for channels in (2, 1):
                with self.subTest(format=fmt, channels=channels):
                    m1_path = os.path.join(self.tmp.name, f"gap_m1_{fmt}_{channels}ch.wav")
                    m2_path = os.path.join(self.tmp.name, f"gap_m2_{fmt}_{channels}ch.wav")
                    if channels == 1:
                        b1 = _encode_stitched_mono(m1_mono_sig, n1, fmt)
                        b2 = _encode_stitched_mono(m2_mono_sig, n2, fmt)
                    else:
                        b1 = _encode_stitched_stereo(m1_l, m1_r, n1, fmt)
                        b2 = _encode_stitched_stereo(m2_l, m2_r, n2, fmt)

                    with _WavWriter(m1_path, channels, sr, fmt) as wf:
                        wf.writeframes(b1)
                    _append_wav_timeline_chunk(m1_path, 0.5)

                    with _WavWriter(m2_path, channels, sr, fmt) as wf:
                        wf.writeframes(b2)
                    _append_wav_timeline_chunk(m2_path, 0.5)

                    # 1. CLI `--gap 0.25` (with `--overlap` omitted) in text mode
                    out_cli_text = os.path.join(self.tmp.name, f"suite_gap_txt_{fmt}_{channels}ch.wav")
                    rc1, txt_out, err1 = self.run_cli(
                        "stitch", m1_path, m2_path, "-o", out_cli_text, "--gap", "0.25"
                    )
                    self.assertEqual(rc1, 0, err1)
                    self.assertIn("overlap=0.00s gap=0.25s", txt_out)
                    txt_lines = txt_out.strip().splitlines()
                    self.assertIn("gap=0.25s", txt_lines[1])
                    self.assertNotIn("gap=", txt_lines[2])

                    # 2. CLI `--overlap 0 --gap 0.25 --json`
                    out_cli_json = os.path.join(self.tmp.name, f"suite_gap_json_{fmt}_{channels}ch.wav")
                    rc2, json_out, err2 = self.run_cli(
                        "stitch", m1_path, m2_path, "-o", out_cli_json, "--overlap", "0", "--gap", "0.25", "--json"
                    )
                    self.assertEqual(rc2, 0, err2)
                    rep_gap = json.loads(json_out)
                    self.assertTrue(rep_gap["ok"])

                    # Byte-identical deterministic WAV output across repeated runs (`--gap 0.25` vs `--overlap 0 --gap 0.25`)
                    with open(out_cli_text, "rb") as f_a, open(out_cli_json, "rb") as f_b:
                        self.assertEqual(f_a.read(), f_b.read())

                    # Verify exact frame count and format/channel preservation
                    info = read_wav_info(out_cli_json)
                    self.assertEqual(info["audio_format"], fmt)
                    self.assertEqual(info["channels"], channels)
                    self.assertEqual(info["n_frames"], n1 + gap_frames + n2)

                    # Verify bit-exact input samples on both sides and exact digital silence in the gap
                    raw_suite = self._read_riff_data_chunk(out_cli_json)
                    fb = channels * bps
                    self.assertEqual(len(raw_suite), (n1 + gap_frames + n2) * fb)
                    self.assertEqual(raw_suite[: n1 * fb], b1)
                    gap_bytes = raw_suite[n1 * fb : (n1 + gap_frames) * fb]
                    self.assertEqual(gap_bytes, b"\x00" * (gap_frames * fb))
                    if fmt == "float32":
                        gap_f32 = np.frombuffer(gap_bytes, dtype="<f4")
                        self.assertTrue(np.all(gap_f32 == 0.0))
                        # Ensure +0.0 (not -0.0)
                        self.assertTrue(np.all(np.copysign(1.0, gap_f32) == 1.0))
                    self.assertEqual(raw_suite[(n1 + gap_frames) * fb :], b2)

                    # Verify report structure, key ordering, timeline_seconds, and LUFS invariance vs `--gap 0`
                    mov1, mov2 = rep_gap["movements"]
                    m1_keys = list(mov1.keys())
                    self.assertEqual(m1_keys[m1_keys.index("overlap_seconds") + 1], "gap_seconds")
                    self.assertEqual(mov1["start_seconds"], 0.0)
                    self.assertEqual(mov1["timeline_seconds"], 0.5)
                    self.assertEqual(mov1["duration_seconds"], 0.6)
                    self.assertEqual(mov1["overlap_seconds"], 0.0)
                    self.assertEqual(mov1["gap_seconds"], 0.25)

                    self.assertEqual(mov2["start_seconds"], 0.85)
                    self.assertEqual(mov2["timeline_seconds"], 0.5)
                    self.assertEqual(mov2["duration_seconds"], 0.5)
                    self.assertEqual(mov2["overlap_seconds"], 0.0)
                    self.assertEqual(mov2["gap_seconds"], 0.0)

                    # Suite timeline_seconds = mov2 start (0.85s) + mov2 timeline (0.5s) = 1.35s
                    self.assertEqual(rep_gap["timeline_seconds"], 1.35)
                    self.assertEqual(rep_gap["duration_seconds"], 1.35)
                    self.assertAlmostEqual(_read_wav_timeline_seconds(out_cli_json), 1.35, places=3)

                    # Compare against `--overlap 0` with zero gap: per-movement LUFS & spread must be identical
                    out_nogap = os.path.join(self.tmp.name, f"suite_nogap_{fmt}_{channels}ch.wav")
                    rep_nogap = stitch_movements([m1_path, m2_path], output_path=out_nogap, overlap=0.0, gap=0.0)
                    self.assertEqual(rep_nogap["movements"][0]["gap_seconds"], 0.0)
                    self.assertNotIn("gap=", format_stitch_report(rep_nogap))
                    self.assertIsNotNone(mov1["lufs"])
                    self.assertIsNotNone(mov2["lufs"])
                    self.assertEqual(mov1["lufs"], rep_nogap["movements"][0]["lufs"])
                    self.assertEqual(mov2["lufs"], rep_nogap["movements"][1]["lufs"])
                    self.assertEqual(rep_gap["lufs_min"], rep_nogap["lufs_min"])
                    self.assertEqual(rep_gap["lufs_max"], rep_nogap["lufs_max"])
                    self.assertEqual(rep_gap["lufs_spread_db"], rep_nogap["lufs_spread_db"])

        # Verify `monochord guide suite` and `monochord api --full` document `--gap`
        rc_g, out_g, err_g = self.run_cli("guide", "suite")
        self.assertEqual(rc_g, 0, err_g)
        self.assertIn("--gap", out_g)
        self.assertIn("gap_seconds", out_g)
        full_spec = build_api_spec(compact=False)
        self.assertTrue(any("--gap" in k for k in full_spec["cli"]))

    def test_stitch_per_transition_gap_mixed_with_attacca_and_single_file(self):
        """Priority 3.5: per-transition `--gap 0,1.25,0` mixes auto-attacca overlaps with exact silence gaps, plus single-file handling."""
        from array import array
        from monochord.backend.native.engine import _append_wav_timeline_chunk

        sr = 1000
        # 4 movements: (timeline_s, tail_s, body_amp_i16)
        specs = [
            (2.0, 0.4, 12000),  # a: 2.0s timeline + 0.4s tail = 2.4s
            (1.5, 0.3, 10000),  # b: 1.5s timeline + 0.3s tail = 1.8s
            (2.0, 0.5, 14000),  # c: 2.0s timeline + 0.5s tail = 2.5s
            (1.0, 0.2, 9000),   # d: 1.0s timeline + 0.2s tail = 1.2s
        ]
        paths = []
        raw_samples = []
        for idx, (tl_s, tail_s, amp_i16) in enumerate(specs, start=1):
            p = os.path.join(self.tmp.name, f"mix_gap_{idx}.wav")
            n_body = int(round(tl_s * sr))
            n_tail = int(round(tail_s * sr))
            arr = array("h", [amp_i16, -amp_i16] * n_body + [1200, -1200] * n_tail)
            with wave.open(p, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(arr.tobytes())
            _append_wav_timeline_chunk(p, tl_s)
            paths.append(p)
            raw_samples.append(arr)

        # CLI `--gap 0,1.25,0` (a->b attacca, b->c 1.25s silence gap, c->d attacca)
        out_cli = os.path.join(self.tmp.name, "mix_gap_cli.wav")
        rc, out_json, err = self.run_cli("stitch", *paths, "--gap", "0,1.25,0", "-o", out_cli, "--json")
        self.assertEqual(rc, 0, err)
        rep = json.loads(out_json)
        self.assertTrue(rep["ok"])

        # Expected timeline:
        # a starts at 0.00s, overlaps 0.40s into b -> b starts at 2.00s
        # b plays full 1.80s (2.00..3.80s), then 1.25s silence (3.80..5.05s) -> c starts at 5.05s
        # c overlaps 0.50s into d -> d starts at 5.05 + 2.00 = 7.05s
        # d has 1.00s timeline (suite timeline = 8.05s) and 1.20s duration (suite duration = 8.25s)
        self.assertEqual([m["start_seconds"] for m in rep["movements"]], [0.0, 2.0, 5.05, 7.05])
        self.assertEqual([m["overlap_seconds"] for m in rep["movements"]], [0.4, 0.0, 0.5, 0.0])
        self.assertEqual([m["gap_seconds"] for m in rep["movements"]], [0.0, 1.25, 0.0, 0.0])
        self.assertAlmostEqual(rep["timeline_seconds"], 8.05, places=3)
        self.assertAlmostEqual(rep["duration_seconds"], 8.25, places=3)

        # Verify Python list `[0, 1.25, 0]` and tuple `(None, "1.25", 0.0)` match CLI byte-for-byte
        out_list = os.path.join(self.tmp.name, "mix_gap_list.wav")
        out_tuple = os.path.join(self.tmp.name, "mix_gap_tuple.wav")
        stitch_movements(paths, output_path=out_list, gap=[0, 1.25, 0])
        stitch_movements(paths, output_path=out_tuple, gap=(None, "1.25", 0.0))
        with open(out_cli, "rb") as f1, open(out_list, "rb") as f2, open(out_tuple, "rb") as f3:
            b_cli = f1.read()
            self.assertEqual(b_cli, f2.read())
            self.assertEqual(b_cli, f3.read())

        # Verify exact digital silence in frames [3800, 5050) and untouched tail/onset around the gap
        _, _, _, n_frames, samples, _ = _read_wav_pcm(out_cli)
        self.assertEqual(n_frames, 8250)
        gap_slice = samples[3800 * 2 : 5050 * 2]
        self.assertTrue(np.all(gap_slice == 0))
        # Tail of movement b right before the gap (frames [3500, 3800)) has no fade_out ramp applied
        self.assertEqual(list(samples[3500 * 2 : 3800 * 2]), [1200, -1200] * 300)
        # Start of movement c right after the gap (frames [5050, 7050)) has no fade_in ramp applied
        self.assertEqual(list(samples[5050 * 2 : 7050 * 2]), [14000, -14000] * 2000)

        # Single-file input: `--gap 1.5` succeeds with 0 transitions; `--gap 1.0,2.0` fails loudly
        single_out = os.path.join(self.tmp.name, "single_gap.wav")
        rc_s, out_s, err_s = self.run_cli("stitch", paths[0], "--gap", "1.5", "-o", single_out, "--json")
        self.assertEqual(rc_s, 0, err_s)
        rep_s = json.loads(out_s)
        self.assertTrue(rep_s["ok"])
        self.assertEqual(len(rep_s["movements"]), 1)
        self.assertEqual(rep_s["movements"][0]["gap_seconds"], 0.0)
        self.assertEqual(rep_s["movements"][0]["overlap_seconds"], 0.0)
        self.assertAlmostEqual(rep_s["duration_seconds"], 2.4, places=3)

        rep_s_empty_seq = stitch_movements([paths[0]], output_path=single_out, gap=[])
        self.assertTrue(rep_s_empty_seq["ok"])

        rc_s_bad, _, err_s_bad = self.run_cli("stitch", paths[0], "--gap", "1.0,2.0", "--json")
        self.assertEqual(rc_s_bad, 1)
        err_s_payload = json.loads(err_s_bad)
        self.assertFalse(err_s_payload["ok"])
        self.assertIn("expected 0 for 1 movements", err_s_payload["error"])

        with self.assertRaises(ValueError) as ctx_s:
            stitch_movements([paths[0]], output_path=single_out, gap=[1.0])
        self.assertIn("expected 0 for 1 movements", str(ctx_s.exception))

    def test_stitch_gap_error_handling_python_and_cli(self):
        """Priority 3.5: loud validation for negative, NaN/Inf, bool, 'auto'/garbage, wrong count, and overlap+gap conflict."""
        from array import array

        sr = 1000
        paths = []
        for idx in range(1, 4):
            p = os.path.join(self.tmp.name, f"err_m{idx}.wav")
            with wave.open(p, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(array("h", [4000, -4000] * 200).tobytes())
            paths.append(p)
        out_wav = os.path.join(self.tmp.name, "err_suite.wav")

        # 1. TypeError on bool or unsupported types
        for bad_type in (True, False, [True], [0.0, False], {"gap": 1.0}, [object()]):
            with self.subTest(bad_type=repr(bad_type)):
                with self.assertRaises(TypeError):
                    stitch_movements(paths[:2] if not isinstance(bad_type, list) or len(bad_type) == 1 else paths, output_path=out_wav, gap=bad_type)

        # 2. ValueError on negative, NaN/Inf, empty, "auto", garbage, and wrong transition count (Python API)
        invalid_py_cases = [
            (paths[:2], -0.5, ">= 0.0 seconds"),
            (paths, [0.0, -0.25], ">= 0.0 seconds"),
            (paths[:2], float("nan"), "finite"),
            (paths[:2], float("inf"), "finite"),
            (paths[:2], float("-inf"), "finite"),
            (paths, [0.0, float("nan")], "finite"),
            (paths[:2], "", "cannot be empty"),
            (paths[:2], "   ", "cannot be empty"),
            (paths[:2], "auto", "'auto' is not valid for gap"),
            (paths, "0,auto", "'auto' is not valid for gap"),
            (paths, ["0", "auto"], "'auto' is not valid for gap"),
            (paths[:2], "garbage", "invalid gap"),
            (paths, "0,garbage", "invalid gap token"),
            (paths, ["0", "garbage"], "invalid gap item"),
            (paths, "1.0,", "empty token"),
            (paths, ["", "1.0"], "empty gap item"),
            (paths[:2], "1.0,2.0", "expected 1 for 2 movements"),
            (paths[:2], [1.0, 2.0], "expected 1 for 2 movements"),
            (paths, "0,1.0,2.0", "expected 2 for 3 movements"),
        ]
        for in_p, bad_gap, substr in invalid_py_cases:
            with self.subTest(gap=repr(bad_gap)):
                with self.assertRaises(ValueError) as ctx:
                    stitch_movements(in_p, output_path=out_wav, gap=bad_gap)
                self.assertIn(substr, str(ctx.exception))

        # 3. Conflict between positive overlap and positive gap (uniform and per-transition)
        with self.assertRaises(ValueError) as ctx_conf1:
            stitch_movements(paths[:2], output_path=out_wav, overlap=1.0, gap=1.0)
        self.assertIn("transition 1", str(ctx_conf1.exception))
        self.assertIn("overlap=0", str(ctx_conf1.exception))

        with self.assertRaises(ValueError) as ctx_conf2:
            stitch_movements(paths, output_path=out_wav, overlap=[0, 0.5], gap=[0, 1.0])
        self.assertIn("transition 2", str(ctx_conf2.exception))
        self.assertIn("0.5s", str(ctx_conf2.exception))
        self.assertIn("1.0s", str(ctx_conf2.exception))
        self.assertIn("overlap=0", str(ctx_conf2.exception))

        # 4. CLI exit codes != 0 in both text and `--json` modes
        cli_error_cases = [
            (["stitch", paths[0], paths[1], "--gap", "-0.5"], ">= 0.0 seconds"),
            (["stitch", paths[0], paths[1], "--gap", "nan"], "finite"),
            (["stitch", paths[0], paths[1], "--gap", "inf"], "finite"),
            (["stitch", paths[0], paths[1], "--gap", "auto"], "'auto' is not valid for gap"),
            (["stitch", paths[0], paths[1], "--gap", "foo"], "invalid gap"),
            (["stitch", paths[0], paths[1], "--gap", "1.0,2.0"], "expected 1 for 2 movements"),
            (["stitch", paths[0], paths[1], "--overlap", "1.0", "--gap", "1.0"], "transition 1"),
            (["stitch", *paths, "--overlap", "0,0.5", "--gap", "0,1.0"], "transition 2"),
        ]
        for cmd_args, substr in cli_error_cases:
            with self.subTest(cli=cmd_args):
                rc_t, _, err_t = self.run_cli(*cmd_args, "-o", out_wav)
                self.assertEqual(rc_t, 1)
                self.assertIn(substr, err_t)

                rc_j, _, err_j = self.run_cli(*cmd_args, "-o", out_wav, "--json")
                self.assertEqual(rc_j, 1)
                payload = json.loads(err_j)
                self.assertFalse(payload["ok"])
                self.assertIn(substr, payload["error"])

    def test_stitch_json_includes_loudness_range_and_climax_headroom(self):
        """`monochord stitch --json` includes `loudness_range_lu` and `climax_headroom_db` matching `analyze_wav`."""
        import wave
        import numpy as np
        from monochord.loudness import analyze_wav
        from monochord.stitch import format_stitch_report

        sr = 44100

        def _write_stereo_wav(path: str, samples_l: np.ndarray, samples_r: np.ndarray) -> None:
            inter = np.empty(2 * len(samples_l), dtype="<i2")
            inter[0::2] = np.clip(np.round(samples_l * 32767.0), -32767, 32767).astype("<i2")
            inter[1::2] = np.clip(np.round(samples_r * 32767.0), -32767, 32767).astype("<i2")
            with wave.open(path, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(inter.tobytes())

        # Movement 1: 4.0s quiet sine (-26 dBFS); Movement 2: 4.0s loud sine (-8 dBFS) with a brief climax (-3 dBFS)
        t4 = np.arange(4 * sr, dtype=np.float64) / sr
        m1_sig = 0.05 * np.sin(2.0 * np.pi * 440.0 * t4)
        m2_env = np.full(4 * sr, 0.35, dtype=np.float64)
        m2_env[sr : 2 * sr] = 0.70
        m2_sig = m2_env * np.sin(2.0 * np.pi * 550.0 * t4)

        m1_wav = os.path.join(self.tmp.name, "dyn_m1.wav")
        m2_wav = os.path.join(self.tmp.name, "dyn_m2.wav")
        _write_stereo_wav(m1_wav, m1_sig, m1_sig)
        _write_stereo_wav(m2_wav, m2_sig, m2_sig)

        suite_wav = os.path.join(self.tmp.name, "dyn_suite.wav")
        rc, out_json, err = self.run_cli("stitch", m1_wav, m2_wav, "-o", suite_wav, "--overlap", "0", "--json")
        self.assertEqual(rc, 0, err)
        rep = json.loads(out_json)
        self.assertTrue(rep["ok"])

        expected_suite = analyze_wav(suite_wav, lufs=True)
        expected_m1 = analyze_wav(m1_wav, lufs=True)
        expected_m2 = analyze_wav(m2_wav, lufs=True)

        self.assertIn("loudness_range_lu", rep)
        self.assertIn("climax_headroom_db", rep)
        self.assertEqual(rep["loudness_range_lu"], expected_suite["loudness_range_lu"])
        self.assertEqual(rep["climax_headroom_db"], expected_suite["climax_headroom_db"])
        self.assertGreater(rep["loudness_range_lu"], 5.0)
        self.assertGreater(rep["climax_headroom_db"], 0.0)

        for m_rep, m_exp in zip(rep["movements"], (expected_m1, expected_m2)):
            self.assertIn("loudness_range_lu", m_rep)
            self.assertIn("climax_headroom_db", m_rep)
            self.assertEqual(m_rep["loudness_range_lu"], m_exp["loudness_range_lu"])
            self.assertEqual(m_rep["climax_headroom_db"], m_exp["climax_headroom_db"])

        txt = format_stitch_report(rep)
        self.assertIn(f"LRA={rep['loudness_range_lu']:.1f}LU", txt)

        # Silent and very short (< 3s) inputs report finite 0.0 matching analyze_wav
        sil_wav = os.path.join(self.tmp.name, "sil.wav")
        short_wav = os.path.join(self.tmp.name, "short.wav")
        zeros = np.zeros(sr // 2, dtype=np.float64)
        short_sig = 0.2 * np.sin(2.0 * np.pi * 440.0 * (np.arange(sr // 2, dtype=np.float64) / sr))
        _write_stereo_wav(sil_wav, zeros, zeros)
        _write_stereo_wav(short_wav, short_sig, short_sig)

        sil_suite = os.path.join(self.tmp.name, "sil_suite.wav")
        rep_sil = stitch_movements([sil_wav, short_wav], output_path=sil_suite, overlap=0.0)
        exp_sil = analyze_wav(sil_suite, lufs=True)
        self.assertEqual(rep_sil["loudness_range_lu"], 0.0)
        self.assertEqual(rep_sil["climax_headroom_db"], 0.0)
        self.assertEqual(rep_sil["loudness_range_lu"], exp_sil["loudness_range_lu"])
        self.assertEqual(rep_sil["climax_headroom_db"], exp_sil["climax_headroom_db"])
        self.assertEqual(rep_sil["movements"][0]["loudness_range_lu"], 0.0)
        self.assertEqual(rep_sil["movements"][0]["climax_headroom_db"], 0.0)


class TestMeterAwareRunTrackBars(unittest.TestCase):
    """Tests for meter-aware `run_track(length=bars(N))` with `use_time_signature()` inside the block."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _write(self, name: str, code: str) -> str:
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        return path

    def test_bars_float_subclass_transparency_and_arithmetic(self):
        """`bars(4)` is a JSON-serializable `float`; arithmetic yields plain `float` literal beats."""
        b = api.bars(4)
        self.assertIsInstance(b, float)
        self.assertEqual(b, 16.0)
        self.assertEqual(json.dumps({"b": b}), '{"b": 16.0}')

        arith = b + 1.0
        self.assertIs(type(arith), float)
        self.assertEqual(arith, 17.0)
        self.assertIs(type(b * 2), float)
        self.assertIs(type(b - 1.0), float)

        # Plain float and `bars(4) + 1.0` both behave as literal beats (not re-resolved as bars)
        for label, expr, expected_beats in [
            ("plain_float", "12.0", 12.0),
            ("bars_plus_one", "bars(4) + 1.0", 17.0),
        ]:
            with self.subTest(case=label):
                wav_path = os.path.join(self.tmp.name, f"{label}.wav")
                p = self._write(
                    f"{label}.py",
                    f"from monochord import *\n"
                    f"with run_track({wav_path!r}, play_after=False, length={expr}, tail='cut'):\n"
                    f"    use_time_signature(3, 4)\n"
                    f"    use_bpm(240)\n"
                    f"    play('C4', sustain=1.0, release=0.2, amp=0.3)\n"
                    f"    sleep({expected_beats})\n",
                )
                chk = check_script(p, analyze_audio=False)
                self.assertTrue(chk["ok"], chk["errors"])
                self.assertEqual(chk["warnings"], [], chk["warnings"])
                # At 240 BPM, 1 beat = 0.25s
                self.assertAlmostEqual(
                    chk["tracks"][0]["timeline_seconds"],
                    expected_beats * 0.25,
                    places=3,
                )

    def test_run_track_length_bars_3_4_check_audio_and_render_agree(self):
        """`run_track(length=bars(4))` + inner `use_time_signature(3, 4)` resolves to 12 beats everywhere."""
        wav_path = os.path.join(self.tmp.name, "waltz.wav")
        p = self._write(
            "waltz.py",
            f"from monochord import *\n"
            f"with run_track({wav_path!r}, play_after=False, length=bars(4), tail='keep'):\n"
            f"    use_time_signature(3, 4)\n"
            f"    use_bpm(240)\n"
            f"    with section('waltz', bars=4):\n"
            f"        for _ in range(4):\n"
            f"            play('C4', sustain=0.5, release=0.25, amp=0.3)\n"
            f"            sleep(bars(1))\n",
        )
        chk_dry = check_script(p, analyze_audio=False)
        chk_aud = check_script(p, analyze_audio=True)
        ren = render_script(p, output=wav_path, lufs=False, no_backup=True, no_midi=True)

        # 4 bars of 3/4 = 12 beats; at 240 BPM = 3.0s (NOT 16 beats = 4.0s)
        for label, rep in [("check", chk_dry), ("check_audio", chk_aud), ("render", ren)]:
            with self.subTest(mode=label):
                self.assertTrue(rep["ok"], rep.get("errors"))
                self.assertEqual(rep["warnings"], [], rep["warnings"])
                t0 = rep["tracks"][0]
                self.assertAlmostEqual(t0["timeline_seconds"], 3.0, places=3)
                self.assertAlmostEqual(t0["sections"][0]["end_beat"], 12.0, places=3)
                self.assertAlmostEqual(t0["sections"][0]["end_seconds"], 3.0, places=3)
        self.assertAlmostEqual(
            chk_aud["tracks"][0]["duration_seconds"],
            ren["tracks"][0]["duration_seconds"],
            places=2,
        )

    def test_non_4_4_meters_and_tail_modes(self):
        """Non-4/4 meters (`3/4`, `5/4`, `7/8`, `6/8`) resolve accurately across `keep`, `cut`, `fade`."""
        cases = [
            ("3_4", "3, 4", 4, 12.0, "keep"),
            ("5_4", "5, 4", 2, 10.0, "cut"),
            ("7_8", "7, 8", 2, 7.0, "fade"),
            ("6_8", "6, 8", 4, 12.0, "keep"),
        ]
        for label, ts_args, n_bars, exp_beats, tail_mode in cases:
            with self.subTest(meter=label, tail=tail_mode):
                wav_path = os.path.join(self.tmp.name, f"m_{label}_{tail_mode}.wav")
                p = self._write(
                    f"m_{label}_{tail_mode}.py",
                    f"from monochord import *\n"
                    f"with run_track({wav_path!r}, play_after=False, length=bars({n_bars}), tail={tail_mode!r}):\n"
                    f"    use_time_signature({ts_args})\n"
                    f"    use_bpm(240)\n"
                    f"    with section('main', bars={n_bars}):\n"
                    f"        play('C4', sustain=1.0, release=2.0, amp=0.3)\n"
                    f"        sleep(bars({n_bars}))\n",
                )
                chk = check_script(p, analyze_audio=False)
                ren = render_script(p, output=wav_path, lufs=False, no_backup=True, no_midi=True)
                exp_sec = exp_beats * 0.25  # 240 BPM -> 0.25s/beat
                for rep in (chk, ren):
                    self.assertTrue(rep["ok"], rep.get("errors"))
                    self.assertEqual(rep["warnings"], [], rep["warnings"])
                    self.assertAlmostEqual(rep["tracks"][0]["timeline_seconds"], exp_sec, places=3)
                if tail_mode in ("cut", "fade"):
                    self.assertAlmostEqual(ren["tracks"][0]["duration_seconds"], exp_sec, places=2)
                else:
                    self.assertGreaterEqual(ren["tracks"][0]["duration_seconds"], exp_sec - 0.01)

    def test_mixed_meter_mid_track_length_bars(self):
        """Mixed meter mid-track: 2 bars of 3/4 (6 beats) + 2 bars of 4/4 (8 beats) -> `bars(4)` = 14 beats."""
        wav_path = os.path.join(self.tmp.name, "mixed.wav")
        p = self._write(
            "mixed.py",
            f"from monochord import *\n"
            f"with run_track({wav_path!r}, play_after=False, length=bars(4), tail='cut'):\n"
            f"    use_bpm(240)\n"
            f"    use_time_signature(3, 4)\n"
            f"    with section('part_a', bars=2):\n"
            f"        play('C4', sustain=1.0, release=0.2, amp=0.3)\n"
            f"        sleep(bars(2))\n"
            f"    use_time_signature(4, 4)\n"
            f"    with section('part_b', bars=2):\n"
            f"        play('G4', sustain=1.0, release=0.2, amp=0.3)\n"
            f"        sleep(bars(2))\n",
        )
        chk = check_script(p, analyze_audio=False)
        ren = render_script(p, output=wav_path, lufs=False, no_backup=True, no_midi=True)
        # 14 beats at 240 BPM = 3.5s
        for rep in (chk, ren):
            self.assertTrue(rep["ok"], rep.get("errors"))
            self.assertEqual(rep["warnings"], [], rep["warnings"])
            self.assertAlmostEqual(rep["tracks"][0]["timeline_seconds"], 3.5, places=3)
            self.assertAlmostEqual(rep["tracks"][0]["duration_seconds"], 3.5, places=2)

    def test_length_bars_with_mid_piece_tempo_map_and_bus_fx(self):
        """Meter-aware `length=bars(N)` inside mid-piece `tempo_map` and inside `bus(fx=...)`."""
        # Context 2: mid-piece tempo_map in 3/4
        # 2 bars of 3/4 (6 beats) at 240 BPM = 1.5s, then 2 bars of 3/4 (6 beats) at 120 BPM = 3.0s -> 4.5s total
        wav_tm = os.path.join(self.tmp.name, "tm_3_4.wav")
        p_tm = self._write(
            "tm_3_4.py",
            f"from monochord import *\n"
            f"with run_track({wav_tm!r}, play_after=False, length=bars(4), tail='cut'):\n"
            f"    use_time_signature(3, 4)\n"
            f"    use_bpm(240)\n"
            f"    play('C4', sustain=1.0, release=0.5, amp=0.3)\n"
            f"    sleep(bars(2))\n"
            f"    with tempo_map([(0, 120), (6, 120)]):\n"
            f"        play('E4', sustain=2.0, release=1.0, amp=0.3)\n"
            f"        sleep(bars(2))\n",
        )
        chk_tm = check_script(p_tm, analyze_audio=False)
        ren_tm = render_script(p_tm, output=wav_tm, lufs=False, no_backup=True, no_midi=True)
        for rep in (chk_tm, ren_tm):
            self.assertTrue(rep["ok"], rep.get("errors"))
            self.assertEqual(rep["warnings"], [], rep["warnings"])
            self.assertAlmostEqual(rep["tracks"][0]["timeline_seconds"], 4.5, places=3)
            self.assertAlmostEqual(rep["tracks"][0]["duration_seconds"], 4.5, places=2)

        # Context 3: inside bus(fx=...) in 5/4
        # 2 bars of 5/4 = 10 beats at 240 BPM = 2.5s
        wav_bus = os.path.join(self.tmp.name, "bus_5_4.wav")
        p_bus = self._write(
            "bus_5_4.py",
            f"from monochord import *\n"
            f"with run_track({wav_bus!r}, play_after=False, length=bars(2), tail='fade'):\n"
            f"    use_bpm(240)\n"
            f"    with bus('hall', fx=fx('reverb', room=0.5, mix=0.5)):\n"
            f"        use_time_signature(5, 4)\n"
            f"        with section('a', bars=2):\n"
            f"            play('C4', sustain=1.0, release=1.0, amp=0.3)\n"
            f"            sleep(bars(2))\n",
        )
        chk_bus = check_script(p_bus, analyze_audio=True)
        ren_bus = render_script(p_bus, output=wav_bus, lufs=False, no_backup=True, no_midi=True)
        for rep in (chk_bus, ren_bus):
            self.assertTrue(rep["ok"], rep.get("errors"))
            self.assertEqual(rep["warnings"], [], rep["warnings"])
            self.assertAlmostEqual(rep["tracks"][0]["timeline_seconds"], 2.5, places=3)
            self.assertAlmostEqual(rep["tracks"][0]["duration_seconds"], 2.5, places=2)

    def test_multi_track_script_different_meters(self):
        """Two `run_track(..., length=bars(4))` blocks in one script with `3/4` and `5/4`."""
        w1 = os.path.join(self.tmp.name, "mt1.wav")
        w2 = os.path.join(self.tmp.name, "mt2.wav")
        p = self._write(
            "multi_meter.py",
            f"from monochord import *\n"
            f"with run_track({w1!r}, play_after=False, length=bars(4), tail='cut'):\n"
            f"    use_time_signature(3, 4)\n"
            f"    use_bpm(240)\n"
            f"    with section('m1', bars=4):\n"
            f"        play('C4', sustain=1.0, release=0.2, amp=0.3)\n"
            f"        sleep(bars(4))\n"
            f"with run_track({w2!r}, play_after=False, length=bars(4), tail='cut'):\n"
            f"    use_time_signature(5, 4)\n"
            f"    use_bpm(240)\n"
            f"    with section('m2', bars=4):\n"
            f"        play('G4', sustain=1.0, release=0.2, amp=0.3)\n"
            f"        sleep(bars(4))\n",
        )
        chk = check_script(p, analyze_audio=False)
        ren = render_script(p, lufs=False, no_backup=True, no_midi=True)
        for rep in (chk, ren):
            self.assertTrue(rep["ok"], rep.get("errors"))
            self.assertEqual(rep["warnings"], [], rep["warnings"])
            self.assertEqual(len(rep["tracks"]), 2)
            # Track 1: 4 bars of 3/4 = 12 beats @ 240 BPM = 3.0s
            self.assertAlmostEqual(rep["tracks"][0]["timeline_seconds"], 3.0, places=3)
            # Track 2: 4 bars of 5/4 = 20 beats @ 240 BPM = 5.0s
            self.assertAlmostEqual(rep["tracks"][1]["timeline_seconds"], 5.0, places=3)


if __name__ == "__main__":
    unittest.main()
