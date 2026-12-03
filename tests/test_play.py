"""Tests for `monochord play` (`monochord/player.py` and `monochord/player_gui.py`):
1. Target and `suite.wav` / `render/song.wav` resolution (including `mcpl` RIFF manifest
   and fallback auto-discovery across subfolder and natural-sorted flat suites).
2. Real-engine dry-run stem line attribution (including calls through `palette.py` helpers
   and multi-line AST statement spans).
3. Bar, beat, BPM, and meter tracking at piece start, across `use_tempo_map` / `with_bpm`,
   across `use_time_signature` changes, inside `bus(fx=...)`, and in post-timeline tails.
4. Structural comment-section extraction (`# === SECTION ... ===`, box banners, `[Coda]`),
   ignoring `#` in note strings like `"F#4"` and deduplicating across stems.
5. Random-access `SeekableWavReader` (`pcm16`, `pcm24`, `float32`, mono/stereo) and
   vectorized `StreamingSpectrogram` frequency localization.
6. `PlayerController` transport/scrubber state machine, offscreen `CairoFrameRenderer`
   hit-testing, headless `SDL_VIDEODRIVER=dummy` loop, and zero leaked threads.
"""

from contextlib import redirect_stderr, redirect_stdout
import ctypes.util
import io
import os
import shutil
import struct
import subprocess
import tempfile
import threading
import unittest
from unittest import mock
import wave

import numpy as np

from monochord.cli import main as cli_main
from monochord.dsl.threads import _GLOBAL_DEFAULT_SESSION
from monochord.player import (
    PlayerController,
    SeekableWavReader,
    StreamingSpectrogram,
    format_beat_in_bar,
    resolve_play_target,
    trace_movement_script,
)
from monochord.render import render_script
from monochord.stitch import read_wav_suite_manifest, stitch_movements


def _has_cairo_pango() -> bool:
    return all(
        ctypes.util.find_library(name)
        for name in ("cairo", "pango-1.0", "pangocairo-1.0", "gobject-2.0")
    )


def _has_sdl2() -> bool:
    return bool(ctypes.util.find_library("SDL2-2.0")) and _has_cairo_pango()


def _has_ffmpeg() -> bool:
    return bool(shutil.which("ffmpeg"))


def _write_tone_wav(path: str, duration_sec: float, freq_hz: float = 440.0, sr: int = 44100, channels: int = 2) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n_frames = max(1, int(round(duration_sec * sr)))
    t = np.arange(n_frames, dtype=np.float64) / float(sr)
    sig = (np.sin(2.0 * np.pi * freq_hz * t) * 14000.0).astype("<i2")
    if channels == 2:
        data = np.column_stack([sig, sig]).reshape(-1)
    else:
        data = sig
    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(data.tobytes())
    return path


def _encode_wav_to_mp3(wav_path: str, mp3_path: str) -> str:
    os.makedirs(os.path.dirname(mp3_path), exist_ok=True)
    res = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", wav_path, "-b:a", "128k", mp3_path],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg encode failed: {res.stderr}")
    return mp3_path


class TestMonochordPlay(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _write_file(self, rel_path: str, content: str) -> str:
        full = os.path.join(self.tmp.name, rel_path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content)
        return full

    def test_target_resolution_project_custom_output_and_missing_wav_errors(self) -> None:
        proj_dir = os.path.join(self.tmp.name, "solo_proj")
        os.makedirs(proj_dir, exist_ok=True)
        script_path = self._write_file(
            "solo_proj/song.py",
            """from monochord import *
with run_track("render/song.wav", play_after=False):
    use_bpm(120)
    play("C4", sustain=0.5, release=0.2)
    sleep(1)
""",
        )

        # Before rendering: loud FileNotFoundError suggesting `monochord render`
        with self.assertRaises(FileNotFoundError) as ctx_dir:
            resolve_play_target(proj_dir)
        self.assertIn("monochord render", str(ctx_dir.exception))

        with self.assertRaises(FileNotFoundError) as ctx_py:
            resolve_play_target(script_path)
        self.assertIn("monochord render", str(ctx_py.exception))

        # CLI `monochord play` returns exit code 2 on missing WAV
        err_buf = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err_buf):
            rc = cli_main(["play", proj_dir])
        self.assertEqual(rc, 2)
        self.assertIn("monochord render", err_buf.getvalue())

        # Render and verify resolution from directory, script, and WAV
        rep = render_script(script_path, lufs=False, no_backup=True)
        self.assertTrue(rep["ok"])

        t_dir = resolve_play_target(proj_dir)
        self.assertEqual(t_dir.mode, "project")
        self.assertEqual(t_dir.wav_path, os.path.join(proj_dir, "render", "song.wav"))
        self.assertEqual(len(t_dir.movements), 1)
        self.assertEqual(t_dir.movements[0].script_path, script_path)

        t_py = resolve_play_target(script_path)
        self.assertEqual(t_py.wav_path, t_dir.wav_path)

        # Custom `run_track("render/custom_mix.wav")` resolves cleanly without `render/song.wav`
        cust_script = self._write_file(
            "custom_proj/song.py",
            """from monochord import *
with run_track("render/custom_mix.wav", play_after=False):
    play("A4", sustain=0.25, release=0.1)
    sleep(0.5)
""",
        )
        render_script(cust_script, lufs=False, no_backup=True)
        t_cust = resolve_play_target(os.path.dirname(cust_script))
        self.assertEqual(
            t_cust.wav_path,
            os.path.join(os.path.dirname(cust_script), "render", "custom_mix.wav"),
        )

    def test_suite_resolution_with_manifest_and_legacy_fallback_natural_sort(self) -> None:
        suite_dir = os.path.join(self.tmp.name, "suite_proj")
        self._write_file(
            "suite_proj/palette.py",
            """from monochord import *
def play_bell(note, dur=0.5):
    play(note, synth="fm", sustain=dur * 0.6, release=dur * 0.4, amp=0.35)
""",
        )

        # Create 3 numbered flat scripts including `10-finale.py` to test natural sort (`2` before `10`)
        names = ["1-opening", "2-scherzo", "10-finale"]
        wavs = []
        for idx, stem in enumerate(names, start=1):
            sp = self._write_file(
                f"suite_proj/{stem}.py",
                f"""from monochord import *
from palette import play_bell
with run_track("render/{stem}.wav", play_after=False, length={idx}, tail="keep"):
    use_bpm(240)
    with fx("reverb", room=0.4, mix=0.3):
        play_bell("C4", dur=0.5)
        sleep({idx})
""",
            )
            rep = render_script(sp, lufs=False, no_backup=True, no_midi=True)
            self.assertTrue(rep["ok"])
            wavs.append(os.path.join(suite_dir, "render", f"{stem}.wav"))

        suite_wav = os.path.join(suite_dir, "suite.wav")
        st_rep = stitch_movements(wavs, output_path=suite_wav, gap=[0.0, 0.5])
        self.assertTrue(st_rep["ok"])

        # 1. Manifest chunk embedded by stitch_movements preserves exact gap & start_seconds
        manifest = read_wav_suite_manifest(suite_wav)
        self.assertIsNotNone(manifest)
        assert manifest is not None
        self.assertAlmostEqual(manifest[1]["gap_seconds"], 0.5, places=3)

        target_m = resolve_play_target(suite_dir)
        self.assertEqual(target_m.mode, "suite")
        self.assertEqual(len(target_m.movements), 3)
        self.assertEqual([m.name for m in target_m.movements], ["1-opening", "2-scherzo", "10-finale"])
        self.assertEqual(
            [os.path.basename(m.script_path or "") for m in target_m.movements],
            ["1-opening.py", "2-scherzo.py", "10-finale.py"],
        )
        self.assertEqual(
            [round(m.suite_start, 3) for m in target_m.movements],
            [round(m["start_seconds"], 3) for m in st_rep["movements"]],
        )

        # 2. Legacy `suite.wav` without `mcpl` chunk auto-discovers movements in natural order
        legacy_suite = os.path.join(suite_dir, "legacy_suite.wav")
        stitch_movements(wavs, output_path=legacy_suite)
        # Strip the `mcpl` chunk to simulate a pre-0.14.0 suite.wav
        with open(legacy_suite, "rb") as f:
            raw = f.read()
        idx_mcpl = raw.find(b"mcpl")
        self.assertGreater(idx_mcpl, 44)
        trimmed = bytearray(raw[:idx_mcpl])
        struct.pack_into("<I", trimmed, 4, len(trimmed) - 8)
        os.replace(legacy_suite, suite_wav)
        with open(suite_wav, "wb") as f:
            f.write(trimmed)

        self.assertIsNone(read_wav_suite_manifest(suite_wav))
        target_fb = resolve_play_target(suite_dir)
        self.assertEqual(len(target_fb.movements), 3)
        self.assertEqual([m.name for m in target_fb.movements], ["1-opening", "2-scherzo", "10-finale"])
        # Movement 1 length=1 beat @ 240 BPM = 0.25s timeline -> Movement 2 starts at ~0.25s!
        self.assertAlmostEqual(target_fb.movements[0].suite_start, 0.0, places=2)
        self.assertAlmostEqual(target_fb.movements[1].suite_start, 0.25, places=2)

    def test_tracer_stem_lines_palette_helpers_tempo_map_meter_and_comments(self) -> None:
        self._write_file(
            "mvt_proj/palette.py",
            """from monochord import *
def lead_phrase(note, dur=1.0):
    with bus("lead_bus", fx=fx("echo", phase=0.5, decay=1.0, mix=0.2)):
        play(note, synth="saw", cutoff=1200, sustain=dur * 0.7, release=dur * 0.3, amp=0.3)
""",
        )
        script = self._write_file(
            "mvt_proj/mvt1/song.py",
            """from monochord import *
from palette import lead_phrase

def delegated_perc():
    sample("kick", amp=0.4)
    sleep(2.0)
    sample("snare", amp=0.35)
    sleep(2.0)

with run_track("render/song.wav", play_after=False, length=15.0, tail="keep"):
    use_time_signature(4, 4)
    use_tempo_map([(0, 120), (8, 60)], curve="linear")

    # --- LEAD THREAD: must not become a section ---
    @in_thread(name="lead")
    def lead_part():
        # === SECTION I (Beats 0-8): Opening Sharp Motif F#4 ===
        lead_phrase(
            "F#4",
            dur=2.0,
        )
        sleep(6.0)
        # === SECTION II (Beats 8-15): Odd Meter 7/8 Bridge ===
        lead_phrase("C#5", dur=1.5)
        sleep(5.5)

    @in_thread(name="bass")
    def bass_part():
        # === SECTION I (Beats 0-8): Opening Sharp Motif F#4 ===
        play("F#2", sustain=3.5, release=0.5, amp=0.35)
        sleep(8.0)
        # === SECTION II (Beats 8-15): Odd Meter 7/8 Bridge ===
        play("C#2", sustain=3.0, release=0.5, amp=0.35)
        sleep(7.0)

    @in_thread(name="drums")
    def drums_part():
        delegated_perc()

    sleep(8.0)
    use_time_signature(7, 8)
    sleep(7.0)
""",
        )

        tr = trace_movement_script(script)
        self.assertEqual([s.name for s in tr.stems], ["lead", "bass", "drums"])

        # 1. `lead` calls `lead_phrase("F#4", dur=2.0)` across lines 18..21 -> highlights multi-line call in song.py!
        lead_stem = next(s for s in tr.stems if s.name == "lead")
        self.assertEqual(len(lead_stem.events), 2)
        ev0 = lead_stem.events[0]
        self.assertEqual((ev0.stmt_start, ev0.stmt_end), (18, 21))
        self.assertTrue(18 <= ev0.line <= 21)

        # 2. `drums` delegates its whole body through `delegated_perc()` -> resolves lines 5 & 7 inside `delegated_perc`!
        drums_stem = next(s for s in tr.stems if s.name == "drums")
        self.assertEqual([e.line for e in drums_stem.events], [5, 7])

        # 3. Comment sections: `# --- LEAD THREAD ---` and `"F#4"` / `"C#5"` are ignored;
        # duplicate SECTION I & SECTION II across `lead` and `bass` deduplicate into 2 clean sections!
        self.assertEqual(len(tr.sections), 2)
        self.assertIn("SECTION I", tr.sections[0].name)
        self.assertAlmostEqual(tr.sections[0].start_beat, 0.0, places=2)
        self.assertIn("SECTION II", tr.sections[1].name)
        self.assertAlmostEqual(tr.sections[1].start_beat, 8.0, places=2)
        self.assertEqual(tr.sections[0].kind, "comment")

        # 4. Bar / Beat / Tempo / Meter across `tempo_map` + mid-piece `7/8` meter change + tail!
        pos_start = tr.meter_map.position_at(0.0)
        self.assertEqual((pos_start.bar, round(pos_start.beat_in_bar, 1), pos_start.ts_num, pos_start.ts_den), (1, 1.0, 4, 4))
        self.assertAlmostEqual(pos_start.bpm, 120.0, places=1)

        # At beat 8.0, time signature switches to 7/8 (Bar 3, since Bars 1-2 = 8 quarter-beats in 4/4)
        sec_b8 = tr.meter_map.beat_to_seconds(8.0)
        pos_b8 = tr.meter_map.position_at(sec_b8 + 0.001)
        self.assertEqual(pos_b8.bar, 3)
        self.assertEqual((pos_b8.ts_num, pos_b8.ts_den), (7, 8))
        self.assertAlmostEqual(pos_b8.bpm, 60.0, places=1)

        # Halfway through Bar 3 in 7/8: beat = 8.0 + 1.5 quarter-beats = 3 eighth-pulses -> Beat 4.0 of 7/8!
        sec_b9_5 = tr.meter_map.beat_to_seconds(9.5)
        pos_b9_5 = tr.meter_map.position_at(sec_b9_5)
        self.assertEqual(pos_b9_5.bar, 3)
        self.assertAlmostEqual(pos_b9_5.beat_in_bar, 4.0, places=1)

        # Bar 4 in 7/8 starts at beat 8.0 + 3.5 = 11.5
        sec_b11_5 = tr.meter_map.beat_to_seconds(11.5)
        pos_b11_5 = tr.meter_map.position_at(sec_b11_5 + 0.001)
        self.assertEqual(pos_b11_5.bar, 4)

        # Post-timeline tail flag
        pos_tail = tr.meter_map.position_at(tr.timeline_seconds + 0.75)
        self.assertTrue(pos_tail.in_tail)
        self.assertAlmostEqual(pos_tail.tail_seconds, 0.75, places=2)

    def test_wav_reader_formats_spectrogram_peak_and_controller_transport(self) -> None:
        # Verify pcm16, pcm24, float32, and mono WAV decoding + 440 Hz spectrogram peak localization
        for fmt, mono in (("pcm16", False), ("pcm24", False), ("float32", True)):
            sc = self._write_file(
                f"fmt_{fmt}_{int(mono)}/song.py",
                """from monochord import *
with run_track("render/song.wav", play_after=False, length=2.0, tail="cut"):
    use_bpm(120)
    with section("tone_a4", beats=2.0):
        play("A4", synth="sine", sustain=1.8, release=0.1, amp=0.6)
        sleep(2.0)
""",
            )
            rep = render_script(sc, format=fmt, mono=mono, lufs=False, no_backup=True)
            self.assertTrue(rep["ok"])
            wav_p = rep["tracks"][0]["output"]

            with SeekableWavReader(wav_p) as rdr:
                self.assertAlmostEqual(rdr.duration_seconds, 1.0, places=2)
                st = rdr.read_stereo_f32(1000, 512)
                self.assertEqual(st.shape, (512, 2))
                self.assertGreater(float(np.max(np.abs(st))), 0.2)

                spec = StreamingSpectrogram(rdr, n_bins=120, tile_seconds=2.0, background_prefetch=False)
                try:
                    tile = spec.get_tile(0)
                    self.assertEqual(tile.argb32.shape, (120, tile.n_cols))
                    # Verify the brightest row at t=0.4s sits right near 440 Hz!
                    col_i = int(0.4 * spec.fps)
                    # Convert ARGB32 brightness (R+G+B sum) along column col_i
                    px_col = tile.argb32[:, col_i]
                    r_c = ((px_col >> 16) & 0xFF).astype(np.int32)
                    g_c = ((px_col >> 8) & 0xFF).astype(np.int32)
                    b_c = (px_col & 0xFF).astype(np.int32)
                    top_row = int(np.argmax(r_c + g_c + b_c))
                    detected_bin = (spec.n_bins - 1) - top_row
                    detected_hz = float(spec.freqs[detected_bin])
                    self.assertTrue(390.0 <= detected_hz <= 495.0, f"expected ~440 Hz peak, got {detected_hz:.1f} Hz")
                finally:
                    spec.close()

        # Verify PlayerController transport, ±5s clamp, scrub state preservation, and zero leaked threads
        sc_long = self._write_file(
            "ctrl_proj/song.py",
            """from monochord import *
with run_track("render/song.wav", play_after=False, length=24.0, tail="cut"):
    use_bpm(120)
    @in_thread(name="arp")
    def arp():
        for n in ["C4", "E4", "G4", "B4"] * 6:
            play(n, sustain=0.5, release=0.2, amp=0.3)
            sleep(1.0)
    with section("part_a", beats=12):
        sleep(12)
    with section("part_b", beats=12):
        sleep(12)
""",
        )
        render_script(sc_long, lufs=False, no_backup=True)
        threads_before = {t.ident for t in threading.enumerate()}

        target = resolve_play_target(os.path.dirname(sc_long))
        with PlayerController(target, initial_seconds=0.0, background_prefetch=True) as ctrl:
            self.assertAlmostEqual(ctrl.total_seconds, 12.0, places=2)
            self.assertFalse(ctrl.playing)
            ctrl.toggle_play()
            self.assertTrue(ctrl.playing)

            # Arrow right +5s, left -5s, clamp at [0, total]
            self.assertAlmostEqual(ctrl.jump(5.0), 5.0, places=3)
            self.assertAlmostEqual(ctrl.jump(20.0), ctrl.total_seconds, places=3)
            self.assertAlmostEqual(ctrl.jump(-5.0), ctrl.total_seconds - 5.0, places=3)
            self.assertAlmostEqual(ctrl.jump(-50.0), 0.0, places=3)

            # Section jump: part_a (0s) -> part_b (6.0s) -> back to part_a (0s)
            self.assertAlmostEqual(ctrl.jump_section(1), 6.0, places=2)
            snap = ctrl.snapshot_at()
            self.assertIsNotNone(snap.section)
            assert snap.section is not None
            self.assertEqual(snap.section.name, "Part a" if snap.abs_seconds < 5.9 else "Part b")
            self.assertIn("arp:L7", snap.agent_ref)
            self.assertIn("Bar 4", snap.agent_ref)

            # Drag timeline scrubber preserves playing=True on release
            ctrl.begin_scrub(3.2)
            self.assertTrue(ctrl.scrubbing)
            ctrl.update_scrub(8.4)
            self.assertAlmostEqual(ctrl.position_seconds, 8.4, places=3)
            resumed = ctrl.end_scrub()
            self.assertTrue(resumed)
            self.assertFalse(ctrl.scrubbing)
            self.assertTrue(ctrl.playing)

        threads_after = {t.ident for t in threading.enumerate()}
        self.assertEqual(threads_after - threads_before, set())

    def test_external_wav_without_script_and_cairo_sdl_headless_render(self) -> None:
        # Pure external WAV with no .py script anywhere nearby
        ext_wav = os.path.join(self.tmp.name, "external_only", "field_recording.wav")
        os.makedirs(os.path.dirname(ext_wav), exist_ok=True)
        sr = 44100
        t = np.arange(sr, dtype=np.float64) / sr
        pcm = (np.sin(2.0 * np.pi * 220.0 * t) * 12000.0).astype("<i2")
        with wave.open(ext_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

        ext_target = resolve_play_target(ext_wav)
        self.assertEqual(ext_target.mode, "wav")
        self.assertIsNone(ext_target.movements[0].script_path)

        if _has_cairo_pango():
            from monochord.player_gui import CairoFrameRenderer

            with PlayerController(ext_target, background_prefetch=False) as ctrl_ext:
                r_ext = CairoFrameRenderer(ctrl_ext, logical_w=1280, logical_h=720)
                try:
                    snap_ext = r_ext.render_frame(0.3)
                    self.assertEqual(snap_ext.stem_states, ())
                    self.assertGreater(int(np.count_nonzero(r_ext.pixels)), 1000)
                finally:
                    r_ext.close()

        if _has_sdl2():
            from monochord.player_gui import CairoFrameRenderer, run_player_app

            sc = self._write_file(
                "gui_proj/song.py",
                """from monochord import *
with run_track("render/song.wav", play_after=False, length=8.0, tail="cut"):
    use_bpm(120)
    @in_thread(name="keys")
    def keys():
        play(["C4", "E4", "G4"], sustain=2.0, release=0.5, amp=0.3)
        sleep(4.0)
        play(["D4", "F4", "A4"], sustain=2.0, release=0.5, amp=0.3)
        sleep(4.0)
    # === SECTION I: Chordal Prelude ===
    sleep(8.0)
""",
            )
            render_script(sc, lufs=False, no_backup=True)
            proj_dir = os.path.dirname(sc)

            # Test CairoFrameRenderer hit zones (scrubber, spectrogram, copy button, stem line)
            with PlayerController(resolve_play_target(proj_dir), background_prefetch=False) as ctrl:
                ui = CairoFrameRenderer(ctrl, logical_w=1600, logical_h=900)
                try:
                    ui.render_frame(1.0)
                    sx, sy, sw, sh = ui.scrubber_rect
                    scrub_mid = ui.hit_test_scrubber(sx + sw * 0.5, sy + sh * 0.5)
                    self.assertIsNotNone(scrub_mid)
                    assert scrub_mid is not None
                    self.assertAlmostEqual(scrub_mid, ctrl.total_seconds * 0.5, places=2)

                    px, py, pw, ph = ui.spec_plot_rect
                    self.assertAlmostEqual(ui.PLAYHEAD_FRAC, 0.50, places=3)
                    spec_hit = ui.hit_test_spectrogram(px + pw * 0.50, py + ph * 0.5)
                    self.assertIsNotNone(spec_hit)
                    assert spec_hit is not None
                    self.assertAlmostEqual(spec_hit, 1.0, places=2)
                    spec_future = ui.hit_test_spectrogram(px + pw * 0.75, py + ph * 0.5)
                    self.assertIsNotNone(spec_future)
                    assert spec_future is not None
                    self.assertAlmostEqual(
                        spec_future,
                        min(ctrl.total_seconds, 1.0 + ui.SPEC_WINDOW_SEC * 0.25),
                        places=2,
                    )

                    bx, by, bw, bh = ui.copy_btn_rect
                    self.assertTrue(ui.hit_test_copy_btn(bx + bw * 0.5, by + bh * 0.5))

                    ph0 = ui.stem_panel_hit[0]
                    vx, vy, vw, vh = ph0["vp_rect"]
                    stem_hit = ui.hit_test_stem_line(vx + vw * 0.5, vy + vh * 0.42)
                    self.assertIsNotNone(stem_hit)
                    assert stem_hit is not None
                    self.assertEqual(stem_hit[0], "keys")
                finally:
                    ui.close()

            # Test full SDL2 window + audio loop headlessly using SDL dummy drivers
            prev_vd = os.environ.get("SDL_VIDEODRIVER")
            prev_ad = os.environ.get("SDL_AUDIODRIVER")
            os.environ["SDL_VIDEODRIVER"] = "dummy"
            os.environ["SDL_AUDIODRIVER"] = "dummy"
            try:
                rc = run_player_app(proj_dir, start_seconds=0.5, fullscreen=False, max_frames=3, auto_play=True)
                self.assertEqual(rc, 0)
            finally:
                if prev_vd is None:
                    os.environ.pop("SDL_VIDEODRIVER", None)
                else:
                    os.environ["SDL_VIDEODRIVER"] = prev_vd
                if prev_ad is None:
                    os.environ.pop("SDL_AUDIODRIVER", None)
                else:
                    os.environ["SDL_AUDIODRIVER"] = prev_ad

    def test_decorated_threads_long_samples_paged_cairo_nan_guards_and_session_isolation(self) -> None:
        # 1. Verify _GLOBAL_DEFAULT_SESSION is completely untouched by trace_movement_script,
        #    and verify @groove/@fx-decorated @in_thread + imported palette.py thread function
        #    + long one-shot sample (> 2s) + Beat 4.9 -> never Beat 5.0 in 4/4!
        _GLOBAL_DEFAULT_SESSION.reset()
        events_before = len(_GLOBAL_DEFAULT_SESSION.backend.events)

        # Create a 2.4-second WAV sample for long one-shot active state testing
        sr = 44100
        long_smp = os.path.join(self.tmp.name, "dec_proj", "samples", "gong_long.wav")
        os.makedirs(os.path.dirname(long_smp), exist_ok=True)
        t_arr = np.arange(int(sr * 2.4), dtype=np.float64) / sr
        gong_pcm = (np.sin(2.0 * np.pi * 196.0 * t_arr) * np.exp(-t_arr * 0.4) * 16000.0).astype("<i2")
        with wave.open(long_smp, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(gong_pcm.tobytes())

        self._write_file(
            "dec_proj/palette.py",
            """from monochord import *
def pad_drone():
    play("C3", synth="prophet", attack=0.2, sustain=3.0, release=0.5, amp=0.25)
    sleep(4.0)
""",
        )
        dec_script = self._write_file(
            "dec_proj/song.py",
            """from monochord import *
from palette import pad_drone

with run_track("render/custom_out.wav", play_after=False, length=8.0, tail="cut"):
    use_bpm(120)
    use_time_signature(4, 4)

    @in_thread(name="grooved_lead")
    @groove(0.58, jitter=0.01)
    def grooved_lead():
        play("E4", sustain=0.6, release=0.2, amp=0.3)
        sleep(2.0)
        play("G4", sustain=0.6, release=0.2, amp=0.3)
        sleep(2.0)

    @in_thread(name="gong")
    def gong_part():
        sample("samples/gong_long.wav", amp=0.5)
        sleep(6.0)

    in_thread(pad_drone, name="ext_pad")

    with section("intro_sec", beats=4.0):
        sleep(4.0)
    sleep(4.0)
""",
        )
        # Also write a stale `render/song.wav` to verify custom `run_track("render/custom_out.wav")` wins!
        stale_song = os.path.join(os.path.dirname(dec_script), "render", "song.wav")
        os.makedirs(os.path.dirname(stale_song), exist_ok=True)
        with wave.open(stale_song, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(gong_pcm[:4410].tobytes())

        rep = render_script(dec_script, lufs=False, no_backup=True)
        self.assertTrue(rep["ok"], msg=str(rep.get("errors")))

        resolved = resolve_play_target(os.path.dirname(dec_script))
        self.assertEqual(
            resolved.wav_path,
            os.path.join(os.path.dirname(dec_script), "render", "custom_out.wav"),
        )

        tr = trace_movement_script(dec_script)
        self.assertEqual(len(_GLOBAL_DEFAULT_SESSION.backend.events), events_before)
        self.assertIsNone(_GLOBAL_DEFAULT_SESSION._trace_event_hook)
        self.assertIsNone(_GLOBAL_DEFAULT_SESSION.backend._trace_event_hook)

        # Decorated `@in_thread` + `@groove(0.58, ...)` resolves exact lines inside `song.py` (lines 11 & 13)
        gl_stem = next(s for s in tr.stems if s.name == "grooved_lead")
        self.assertEqual([e.line for e in gl_stem.events], [11, 13])
        self.assertEqual(gl_stem.fn_start, 8)
        self.assertGreaterEqual(gl_stem.fn_end, 14)

        # Imported `palette.py` callable passed to `in_thread(pad_drone, name="ext_pad")` anchors on call line 21!
        ext_stem = next(s for s in tr.stems if s.name == "ext_pad")
        self.assertEqual(ext_stem.fn_start, 21)
        self.assertEqual(ext_stem.events[0].line, 21)

        # Long 2.4s one-shot sample stays `playing=True` well past 0.8s (at t=1.8s)!
        gong_stem = next(s for s in tr.stems if s.name == "gong")
        self.assertTrue(gong_stem.active_at(1.8).playing)
        self.assertGreater(gong_stem.active_at(1.8).level, 0.2)

        # `section_at` returns None once past `intro_sec` (beats 0..4 = 0..2.0s) at t=3.2s!
        self.assertIsNotNone(tr.section_at(1.0))
        self.assertIsNone(tr.section_at(3.2))

        # `format_beat_in_bar` at beat 3.99 in 4/4 formats as "4.9", never "5.0"!
        pos_end_of_bar = tr.meter_map.position_at(tr.meter_map.beat_to_seconds(3.99))
        self.assertEqual(pos_end_of_bar.bar, 1)
        self.assertEqual(format_beat_in_bar(pos_end_of_bar), "4.9")

        # 2. NaN / Inf / negative `--start` and `seek()` safety
        for bad_start in (-1.0, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                PlayerController(resolved, initial_seconds=bad_start, background_prefetch=False)
            err_b = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err_b):
                rc_bad = cli_main(["play", os.path.dirname(dec_script), f"--start={bad_start}"])
            self.assertEqual(rc_bad, 1)

        with PlayerController(resolved, initial_seconds=1.2, background_prefetch=False) as ctrl:
            self.assertAlmostEqual(ctrl.seek(float("nan")), 1.2, places=3)
            self.assertAlmostEqual(ctrl.seek(float("inf")), 1.2, places=3)
            self.assertAlmostEqual(ctrl.jump(float("nan")), 1.2, places=3)

        # 3. 1,800-line script renders in CairoFrameRenderer via paged surfaces without exceeding 32767 px
        if _has_cairo_pango():
            from monochord.player_gui import CairoFrameRenderer, _PreRenderedStemSurface

            body_lines = [
                "from monochord import *",
                'with run_track("render/song.wav", play_after=False, length=4.0, tail="cut"):',
                "    @in_thread(name='tall')",
                "    def tall():",
            ]
            for idx_c in range(1780):
                body_lines.append(f"        # filler comment line {idx_c}\twith\ttabs")
            body_lines.append('        play("C4", sustain=1.0, release=0.2, amp=0.3)')
            body_lines.append("        sleep(4.0)")
            body_lines.append("    with section('sec_one', beats=2.0):")
            body_lines.append("        sleep(2.0)")
            body_lines.append("    with section('sec_two', beats=2.0):")
            body_lines.append("        sleep(2.0)")
            tall_sc = self._write_file("tall_proj/song.py", "\n".join(body_lines) + "\n")
            render_script(tall_sc, lufs=False, no_backup=True)

            with PlayerController(resolve_play_target(os.path.dirname(tall_sc)), background_prefetch=False) as ctrl_tall:
                ui_tall = CairoFrameRenderer(ctrl_tall, logical_w=1440, logical_h=900)
                try:
                    snap_t = ui_tall.render_frame(0.5)
                    self.assertEqual(snap_t.stem_states[0].line, 1785)
                    for surf_entry in ui_tall._stem_surfaces.values():
                        self.assertLessEqual(surf_entry.surf_h, _PreRenderedStemSurface.PAGE_SPAN * 24)
                    # Verify footer span pill rect and scrubber rect do not collide!
                    self.assertGreaterEqual(len(ui_tall.span_pill_rects), 2)
                    px0, py0, pw0, ph0, p_start = ui_tall.span_pill_rects[1]
                    pill_mid_x, pill_mid_y = px0 + pw0 * 0.5, py0 + ph0 * 0.5
                    self.assertAlmostEqual(ui_tall.hit_test_span_pill(pill_mid_x, pill_mid_y) or -1.0, p_start, places=3)
                    self.assertIsNone(ui_tall.hit_test_scrubber(pill_mid_x, pill_mid_y))
                finally:
                    ui_tall.close()

    def test_stem_selector_picker_toggle_solo_reset_and_max_cap(self) -> None:
        if not _has_cairo_pango():
            self.skipTest("Cairo/Pango libraries not available")
        from monochord.player_gui import CairoFrameRenderer

        stem_names = [f"voice_{i}" for i in range(1, 9)]
        lines = [
            "from monochord import *",
            'with run_track("render/song.wav", play_after=False, length=4.0, tail="cut"):',
            "    use_bpm(120)",
        ]
        for idx, nm in enumerate(stem_names):
            midi_note = 48 + idx * 3
            lines.extend([
                f'    @in_thread(name="{nm}")',
                f"    def fn_{nm}():",
                f'        play({midi_note}, sustain=1.5, release=0.2, amp=0.12)',
                "        sleep(4.0)",
            ])
        lines.append("    sleep(4.0)")
        sc = self._write_file("multi_stem/song.py", "\n".join(lines) + "\n")
        rep = render_script(sc, lufs=False, no_backup=True)
        self.assertTrue(rep["ok"], msg=str(rep.get("errors")))

        with PlayerController(resolve_play_target(os.path.dirname(sc)), background_prefetch=False) as ctrl:
            ui = CairoFrameRenderer(ctrl, logical_w=1600, logical_h=900)
            try:
                snap = ui.render_frame(0.5)
                stems = snap.trace.stems
                mvt_idx = snap.movement.index
                self.assertEqual([s.name for s in stems], stem_names)

                # Default view shows first MAX_VISIBLE_STEMS (6) stems and selector pills for All + 8 stems
                self.assertEqual(
                    [p["stem_name"] for p in ui.stem_panel_hit],
                    stem_names[: ui.MAX_VISIBLE_STEMS],
                )
                reset_pills = [p for p in ui.stem_pill_rects if p["action"] == "reset"]
                toggle_pills = [p for p in ui.stem_pill_rects if p["action"] == "toggle"]
                self.assertEqual(len(reset_pills), 1)
                self.assertEqual([p["stem_name"] for p in toggle_pills], stem_names)

                # Hit-testing a stem pill returns the right stem and does not collide with stem panel body
                p8 = next(p for p in toggle_pills if p["stem_name"] == "voice_8")
                rx, ry, rw, rh = p8["rect"]
                hit = ui.hit_test_stem_pill(rx + rw * 0.5, ry + rh * 0.5)
                self.assertIsNotNone(hit)
                assert hit is not None
                self.assertEqual(hit["stem_name"], "voice_8")
                self.assertIsNone(ui.hit_test_stem_line(rx + rw * 0.5, ry + rh * 0.5))

                # Picking voice_8 when 6 are already visible swaps it in while keeping <= MAX_VISIBLE_STEMS
                ui.toggle_stem(mvt_idx, stems, "voice_8", solo=False)
                ui.render_frame(0.5)
                vis_after_add = [p["stem_name"] for p in ui.stem_panel_hit]
                self.assertEqual(len(vis_after_add), ui.MAX_VISIBLE_STEMS)
                self.assertIn("voice_8", vis_after_add)
                self.assertNotIn("voice_1", vis_after_add)

                # Toggling off a visible stem hides it
                ui.toggle_stem(mvt_idx, stems, "voice_3", solo=False)
                ui.render_frame(0.5)
                vis_after_hide = [p["stem_name"] for p in ui.stem_panel_hit]
                self.assertNotIn("voice_3", vis_after_hide)
                self.assertEqual(len(vis_after_hide), ui.MAX_VISIBLE_STEMS - 1)

                # Soloing voice_7 displays only voice_7, and toggling it off keeps >= 1 stem visible
                ui.toggle_stem(mvt_idx, stems, "voice_7", solo=True)
                ui.render_frame(0.5)
                self.assertEqual([p["stem_name"] for p in ui.stem_panel_hit], ["voice_7"])

                ui.toggle_stem(mvt_idx, stems, "voice_7", solo=False)
                ui.render_frame(0.5)
                self.assertEqual([p["stem_name"] for p in ui.stem_panel_hit], ["voice_7"])

                # Soloing voice_7 a second time restores default selection
                ui.toggle_stem(mvt_idx, stems, "voice_7", solo=True)
                ui.render_frame(0.5)
                self.assertEqual(
                    [p["stem_name"] for p in ui.stem_panel_hit],
                    stem_names[: ui.MAX_VISIBLE_STEMS],
                )

                # Explicit reset + cycle_stem_page work cleanly
                ui.toggle_stem(mvt_idx, stems, "voice_2", solo=True)
                ui.reset_stem_selection(mvt_idx, stems)
                ui.render_frame(0.5)
                self.assertEqual(
                    [p["stem_name"] for p in ui.stem_panel_hit],
                    stem_names[: ui.MAX_VISIBLE_STEMS],
                )
                ui.cycle_stem_page(1, snap)
                ui.render_frame(0.5)
                self.assertEqual(
                    [p["stem_name"] for p in ui.stem_panel_hit],
                    stem_names[1 : 1 + ui.MAX_VISIBLE_STEMS],
                )
            finally:
                ui.close()

    def test_backup_audio_discovery_ordering_mp3_fallback_and_exclusions(self) -> None:
        proj_dir = os.path.join(self.tmp.name, "ab_proj")
        sc = self._write_file(
            "ab_proj/song.py",
            """from monochord import *
with run_track("render/song.wav", play_after=False, length=4.0, tail="cut"):
    use_bpm(120)
    @in_thread(name="lead")
    def lead():
        play("C4", sustain=1.0, release=0.2, amp=0.3)
        sleep(4.0)
    sleep(4.0)
""",
        )
        rep = render_script(sc, lufs=False, no_backup=True, no_midi=True)
        self.assertTrue(rep["ok"])
        render_dir = os.path.join(proj_dir, "render")
        song_wav = os.path.join(render_dir, "song.wav")

        # Create primary .mp3 + two backup pairs + subfolder stem + corrupt 0-byte file
        if _has_ffmpeg():
            song_mp3 = _encode_wav_to_mp3(song_wav, os.path.join(render_dir, "song.mp3"))
            old_wav = _write_tone_wav(os.path.join(render_dir, "mix_old.wav"), 1.0, 220.0)
            old_mp3 = _encode_wav_to_mp3(old_wav, os.path.join(render_dir, "mix_old.mp3"))
            new_wav = _write_tone_wav(os.path.join(render_dir, "mix_new.wav"), 1.0, 330.0)
            new_mp3 = _encode_wav_to_mp3(new_wav, os.path.join(render_dir, "mix_new.mp3"))
        else:
            song_mp3 = self._write_file("ab_proj/render/song.mp3", "ID3dummy")
            old_wav = _write_tone_wav(os.path.join(render_dir, "mix_old.wav"), 1.0, 220.0)
            old_mp3 = self._write_file("ab_proj/render/mix_old.mp3", "ID3dummy")
            new_wav = _write_tone_wav(os.path.join(render_dir, "mix_new.wav"), 1.0, 330.0)
            new_mp3 = self._write_file("ab_proj/render/mix_new.mp3", "ID3dummy")

        # Subfolder render/stems/ and 0-byte corrupt file must be ignored
        _write_tone_wav(os.path.join(render_dir, "stems", "lead.wav"), 1.0, 440.0)
        self._write_file("ab_proj/render/broken.wav", "")

        # Set explicit mtimes: mix_old pair max=1000, mix_new.wav=900 but mix_new.mp3=2000 (pair max=2000!)
        os.utime(old_wav, (1000, 1000))
        os.utime(old_mp3, (1000, 1000))
        os.utime(new_wav, (900, 900))
        os.utime(new_mp3, (2000, 2000))

        target = resolve_play_target(proj_dir)
        self.assertEqual(
            [s.filename for s in target.audio_slots],
            ["song.wav", "song.mp3", "mix_new.wav", "mix_new.mp3", "mix_old.wav", "mix_old.mp3"],
        )
        self.assertEqual([s.slot_index for s in target.audio_slots], [1, 2, 3, 4, 5, 6])
        self.assertTrue(target.audio_slots[0].is_primary)
        self.assertFalse(target.audio_slots[1].is_primary)

        # Delete song.wav -> song.mp3 becomes slot 1 with full script_path for DSL scrollers
        if _has_ffmpeg():
            os.remove(song_wav)
            target_mp3 = resolve_play_target(proj_dir)
            self.assertEqual(target_mp3.wav_path, song_mp3)
            self.assertEqual(target_mp3.mode, "project")
            self.assertEqual(target_mp3.movements[0].script_path, sc)
            self.assertEqual(
                [s.filename for s in target_mp3.audio_slots],
                ["song.mp3", "mix_new.wav", "mix_new.mp3", "mix_old.wav", "mix_old.mp3"],
            )
            # Explicit .mp3 path also resolves cleanly
            target_direct_mp3 = resolve_play_target(song_mp3)
            self.assertEqual(target_direct_mp3.wav_path, song_mp3)
            self.assertEqual(target_direct_mp3.movements[0].script_path, sc)

        # Flat multi-script folder: sibling movement outputs are ignored
        flat_dir = os.path.join(self.tmp.name, "flat_multi")
        m1_py = self._write_file(
            "flat_multi/1-opening.py",
            """from monochord import *
with run_track("render/1-opening.wav", play_after=False, length=2.0, tail="cut"):
    play("C4", sustain=0.5, release=0.2)
    sleep(2.0)
""",
        )
        m2_py = self._write_file(
            "flat_multi/2-scherzo.py",
            """from monochord import *
with run_track("render/2-scherzo.wav", play_after=False, length=2.0, tail="cut"):
    play("E4", sustain=0.5, release=0.2)
    sleep(2.0)
""",
        )
        render_script(m1_py, lufs=False, no_backup=True, no_midi=True)
        render_script(m2_py, lufs=False, no_backup=True, no_midi=True)
        _write_tone_wav(os.path.join(flat_dir, "render", "1-opening_v1.wav"), 1.0, 261.6)
        _write_tone_wav(os.path.join(flat_dir, "render", "2-scherzo_v1.wav"), 1.0, 329.6)

        t_m1 = resolve_play_target(m1_py)
        self.assertEqual([s.filename for s in t_m1.audio_slots], ["1-opening.wav", "1-opening_v1.wav"])

        # Stitched suite.wav disables backup discovery
        suite_wav = os.path.join(flat_dir, "suite.wav")
        stitch_movements(
            [os.path.join(flat_dir, "render", "1-opening.wav"), os.path.join(flat_dir, "render", "2-scherzo.wav")],
            output_path=suite_wav,
        )
        t_suite = resolve_play_target(flat_dir)
        self.assertEqual(t_suite.mode, "suite")
        self.assertEqual(len(t_suite.audio_slots), 1)
        with PlayerController(t_suite, background_prefetch=False) as ctrl_s:
            self.assertFalse(ctrl_s.has_audio_switcher)

    def test_mp3_reader_decode_seek_and_temp_cleanup(self) -> None:
        if not _has_ffmpeg():
            self.skipTest("ffmpeg not available")
        wav_src = _write_tone_wav(os.path.join(self.tmp.name, "mp3_test", "tone.wav"), 1.0, 440.0, sr=44100, channels=2)
        mp3_path = _encode_wav_to_mp3(wav_src, os.path.join(self.tmp.name, "mp3_test", "tone.mp3"))

        rdr = SeekableWavReader(mp3_path)
        tmp_path = getattr(rdr, "_temp_wav_path", None)
        try:
            self.assertEqual(rdr.sample_rate, 44100)
            self.assertEqual(rdr.channels, 2)
            self.assertGreater(rdr.total_frames, 30000)
            self.assertAlmostEqual(rdr.duration_seconds, 1.0, delta=0.1)
            self.assertEqual(rdr.format_label, "MP3")
            st = rdr.read_stereo_f32(4000, 512)
            self.assertEqual(st.shape, (512, 2))
            self.assertGreater(float(np.max(np.abs(st))), 0.15)
            mono = rdr.read_mono_padded_f32(-64, 256)
            self.assertEqual(mono.shape, (256,))
            self.assertEqual(float(np.max(np.abs(mono[:64]))), 0.0)
        finally:
            rdr.close()
        if tmp_path is not None:
            self.assertFalse(os.path.exists(tmp_path))

        # Actionable RuntimeError when neither soundfile nor ffmpeg is available
        with mock.patch("monochord.player.shutil.which", return_value=None), mock.patch(
            "monochord.player._try_open_soundfile", return_value=None
        ):
            with self.assertRaises(RuntimeError) as ctx:
                SeekableWavReader(mp3_path)
            self.assertIn("ffmpeg", str(ctx.exception).lower())

    def test_inflight_ab_switch_short_refusal_longer_expansion_and_agent_ref(self) -> None:
        proj_dir = os.path.join(self.tmp.name, "switch_proj")
        sc = self._write_file(
            "switch_proj/song.py",
            """from monochord import *
with run_track("render/song.wav", play_after=False, length=8.0, tail="cut"):
    use_bpm(120)
    @in_thread(name="melody")
    def melody():
        play("C4", sustain=1.5, release=0.2, amp=0.35)
        sleep(4.0)
        play("G4", sustain=1.5, release=0.2, amp=0.35)
        sleep(4.0)
    with section("verse", beats=4.0):
        sleep(4.0)
    with section("chorus", beats=4.0):
        sleep(4.0)
""",
        )
        rep = render_script(sc, lufs=False, no_backup=True, no_midi=True)
        self.assertTrue(rep["ok"])
        render_dir = os.path.join(proj_dir, "render")
        short_wav = _write_tone_wav(os.path.join(render_dir, "excerpt.wav"), 1.5, 440.0, sr=44100)
        long_wav = _write_tone_wav(os.path.join(render_dir, "longer_backup.wav"), 6.5, 330.0, sr=48000)
        os.utime(long_wav, (2000, 2000))
        os.utime(short_wav, (1000, 1000))

        target = resolve_play_target(proj_dir)
        self.assertEqual([s.filename for s in target.audio_slots], ["song.wav", "longer_backup.wav", "excerpt.wav"])

        with PlayerController(target, initial_seconds=2.5, background_prefetch=False) as ctrl:
            self.assertTrue(ctrl.has_audio_switcher)
            ctrl.set_playing(True)
            self.assertAlmostEqual(ctrl.total_seconds, 4.0, places=2)

            # Out-of-bounds protection: excerpt.wav ends at 00:01.5 < 2.5s -> refused without losing timestamp
            ok_short, msg_short = ctrl.switch_audio_slot(3)
            self.assertFalse(ok_short)
            self.assertIn("⚠ excerpt.wav ends at 00:01.5", msg_short)
            self.assertEqual(ctrl.active_slot_index, 0)
            self.assertAlmostEqual(ctrl.position_seconds, 2.5, places=3)
            self.assertTrue(ctrl.playing)

            # Switch to longer_backup.wav (48 kHz, 6.5s) at exact same timestamp 2.5s
            ok_long, msg_long = ctrl.switch_audio_slot(2)
            self.assertTrue(ok_long)
            self.assertIn("longer_backup.wav", msg_long)
            self.assertEqual(ctrl.active_slot_index, 1)
            self.assertTrue(ctrl.is_backup_active)
            self.assertAlmostEqual(ctrl.position_seconds, 2.5, places=3)
            self.assertAlmostEqual(ctrl.total_seconds, 6.5, places=2)

            snap_bak = ctrl.snapshot_at()
            self.assertTrue(snap_bak.is_backup_active)
            self.assertIn("longer_backup.wav", snap_bak.agent_ref)
            self.assertIn("Bar 2", snap_bak.agent_ref)
            self.assertIn("Chorus", snap_bak.agent_ref)

            # Scrub into extended tail past song.py's 4.0s timeline_seconds -> +1.5s tail
            ctrl.seek(5.5)
            snap_tail = ctrl.snapshot_at()
            self.assertTrue(snap_tail.position.in_tail)
            self.assertAlmostEqual(snap_tail.position.tail_seconds, 1.5, places=2)

            # Switching back to slot 1 while at 5.5s (> 4.0s) is refused!
            ok_back_oob, msg_back_oob = ctrl.switch_audio_slot(1)
            self.assertFalse(ok_back_oob)
            self.assertIn("⚠ song.wav ends at 00:04.0", msg_back_oob)
            self.assertEqual(ctrl.active_slot_index, 1)
            self.assertAlmostEqual(ctrl.position_seconds, 5.5, places=3)

            # Seek back inside 4.0s and return to slot 1
            ctrl.seek(2.0)
            ok_back, _ = ctrl.switch_audio_slot(1)
            self.assertTrue(ok_back)
            self.assertEqual(ctrl.active_slot_index, 0)
            self.assertAlmostEqual(ctrl.total_seconds, 4.0, places=2)
            self.assertNotIn("longer_backup.wav", ctrl.snapshot_at().agent_ref)

            # Verify SDLSeekableAudio.swap_reader handles same and differing sample rates + 3.5 ms fade ramp
            if _has_sdl2():
                from monochord.player_gui import SDLSeekableAudio, _get_sdl

                prev_ad = os.environ.get("SDL_AUDIODRIVER")
                os.environ["SDL_AUDIODRIVER"] = "dummy"
                audio = None
                try:
                    audio = SDLSeekableAudio(_get_sdl(), ctrl.wav_reader)
                    self.assertEqual(audio.sr, 44100)
                    audio.set_playing(True, 1.0)
                    # Swap to 48 kHz longer backup -> reopens seamlessly & arms 3.5 ms fade ramp
                    ctrl.switch_audio_slot(2)
                    audio.swap_reader(ctrl.wav_reader, 1.0)
                    self.assertEqual(audio.sr, 48000)
                    self.assertEqual(len(audio._fade_ramp), int(round(48000 * 0.0035)))
                    # Swap back to 44.1 kHz primary
                    ctrl.switch_audio_slot(1)
                    audio.swap_reader(ctrl.wav_reader, 1.0)
                    self.assertEqual(audio.sr, 44100)
                finally:
                    if audio is not None:
                        audio.close()
                    if prev_ad is None:
                        os.environ.pop("SDL_AUDIODRIVER", None)
                    else:
                        os.environ["SDL_AUDIODRIVER"] = prev_ad

    def test_cairo_audio_switcher_pills_backup_panel_and_wasd_1_9_keys(self) -> None:
        if not _has_cairo_pango():
            self.skipTest("Cairo/Pango libraries not available")
        from monochord.player_gui import (
            CairoFrameRenderer,
            SDLK_0,
            SDLK_1,
            SDLK_2,
            SDLK_a,
            SDLK_d,
            SDLK_s,
            SDLK_w,
            _dispatch_keydown,
        )

        # 1. Single project with backups: test Cairo audio pill bar, backup panel, and 1-9/A/D keys
        proj_dir = os.path.join(self.tmp.name, "gui_ab")
        sc = self._write_file(
            "gui_ab/song.py",
            """from monochord import *
with run_track("render/song.wav", play_after=False, length=12.0, tail="cut"):
    use_bpm(120)
    @in_thread(name="lead")
    def lead():
        play("C4", sustain=1.0, release=0.2, amp=0.3)
        sleep(6.0)
        play("G4", sustain=1.0, release=0.2, amp=0.3)
        sleep(6.0)
    @in_thread(name="bass")
    def bass():
        play("C2", sustain=2.0, release=0.2, amp=0.3)
        sleep(12.0)
    with section("intro", beats=6.0):
        sleep(6.0)
    with section("outro", beats=6.0):
        sleep(6.0)
""",
        )
        render_script(sc, lufs=False, no_backup=True, no_midi=True)
        _write_tone_wav(os.path.join(proj_dir, "render", "song_alt.wav"), 6.0, 330.0)

        with PlayerController(resolve_play_target(proj_dir), background_prefetch=False) as ctrl:
            ui = CairoFrameRenderer(ctrl, logical_w=1440, logical_h=900)
            try:
                # Slot 1: audio switcher pills + stem picker pills + stem scrollers visible
                ui.render_frame(0.5)
                self.assertEqual([p["filename"] for p in ui.audio_pill_rects], ["song.wav", "song_alt.wav"])
                self.assertGreaterEqual(len(ui.stem_pill_rects), 2)
                self.assertEqual([p["stem_name"] for p in ui.stem_panel_hit], ["lead", "bass"])

                # Hit-test audio pill 2
                p2 = ui.audio_pill_rects[1]
                rx, ry, rw, rh = p2["rect"]
                hit_p2 = ui.hit_test_audio_pill(rx + rw * 0.5, ry + rh * 0.5)
                self.assertIsNotNone(hit_p2)
                assert hit_p2 is not None
                self.assertEqual(hit_p2["slot_index"], 2)

                # Key '2' switches to backup slot 2 (NOT toggling stem 2!)
                swapped: list = []
                _dispatch_keydown(
                    SDLK_2, 0, 0, ctrl, ui,
                    sync_seek=lambda s: ctrl.seek(s),
                    switch_slot=lambda n: swapped.append(n) or ctrl.switch_audio_slot(n),
                    toggle_play=lambda: None,
                    copy_ref=lambda: None,
                    toggle_fullscreen=lambda: None,
                )
                self.assertEqual(swapped, [2])
                self.assertEqual(ctrl.active_slot_index, 1)

                # Slot 2: stem picker & stem scrollers hidden, backup panel rendered
                ui.render_frame(0.5)
                self.assertEqual(ui.stem_pill_rects, [])
                self.assertEqual(ui.stem_panel_hit, [])
                self.assertGreater(int(np.count_nonzero(ui.pixels)), 1000)

                # Key '1' returns to primary slot 1
                _dispatch_keydown(
                    SDLK_1, 0, 0, ctrl, ui,
                    sync_seek=lambda s: ctrl.seek(s),
                    switch_slot=lambda n: ctrl.switch_audio_slot(n),
                    toggle_play=lambda: None,
                    copy_ref=lambda: None,
                    toggle_fullscreen=lambda: None,
                )
                self.assertEqual(ctrl.active_slot_index, 0)

                # Key '0' targets slot 10 (no-op when only 2 slots, does NOT reset stems)
                slot_calls: list = []
                _dispatch_keydown(
                    SDLK_0, 0, 0, ctrl, ui,
                    sync_seek=lambda s: ctrl.seek(s),
                    switch_slot=lambda n: slot_calls.append(n),
                    toggle_play=lambda: None,
                    copy_ref=lambda: None,
                    toggle_fullscreen=lambda: None,
                )
                self.assertEqual(slot_calls, [10])

                # A / D jump previous / next section; old '[' / ']' do nothing
                ctrl.seek(0.5)
                _dispatch_keydown(
                    SDLK_d, 0, 0, ctrl, ui,
                    sync_seek=lambda s: ctrl.seek(s),
                    switch_slot=lambda n: None,
                    toggle_play=lambda: None,
                    copy_ref=lambda: None,
                    toggle_fullscreen=lambda: None,
                )
                self.assertAlmostEqual(ctrl.position_seconds, 3.0, places=2)

                _dispatch_keydown(
                    SDLK_a, 0, 0, ctrl, ui,
                    sync_seek=lambda s: ctrl.seek(s),
                    switch_slot=lambda n: None,
                    toggle_play=lambda: None,
                    copy_ref=lambda: None,
                    toggle_fullscreen=lambda: None,
                )
                self.assertAlmostEqual(ctrl.position_seconds, 0.0, places=2)

                # Old bracket key 0x5D (']') must NOT jump section
                _dispatch_keydown(
                    0x5D, 0, 0, ctrl, ui,
                    sync_seek=lambda s: ctrl.seek(s),
                    switch_slot=lambda n: None,
                    toggle_play=lambda: None,
                    copy_ref=lambda: None,
                    toggle_fullscreen=lambda: None,
                )
                self.assertAlmostEqual(ctrl.position_seconds, 0.0, places=2)
            finally:
                ui.close()

        # 2. Stitched suite: W = next movement (+1), S = previous movement (-1)
        suite_dir = os.path.join(self.tmp.name, "wasd_suite")
        w1 = _write_tone_wav(os.path.join(suite_dir, "render", "1-first.wav"), 2.0, 261.6)
        w2 = _write_tone_wav(os.path.join(suite_dir, "render", "2-second.wav"), 2.0, 329.6)
        suite_wav = os.path.join(suite_dir, "suite.wav")
        stitch_movements([w1, w2], output_path=suite_wav)

        with PlayerController(resolve_play_target(suite_dir), background_prefetch=False) as ctrl_sw:
            ui_sw = CairoFrameRenderer(ctrl_sw, logical_w=1280, logical_h=720)
            try:
                self.assertEqual(ctrl_sw.movement_at(ctrl_sw.position_seconds).index, 1)
                _dispatch_keydown(
                    SDLK_w, 0, 0, ctrl_sw, ui_sw,
                    sync_seek=lambda s: ctrl_sw.seek(s),
                    switch_slot=lambda n: None,
                    toggle_play=lambda: None,
                    copy_ref=lambda: None,
                    toggle_fullscreen=lambda: None,
                )
                self.assertEqual(ctrl_sw.movement_at(ctrl_sw.position_seconds).index, 2)

                _dispatch_keydown(
                    SDLK_s, 0, 0, ctrl_sw, ui_sw,
                    sync_seek=lambda s: ctrl_sw.seek(s),
                    switch_slot=lambda n: None,
                    toggle_play=lambda: None,
                    copy_ref=lambda: None,
                    toggle_fullscreen=lambda: None,
                )
                self.assertEqual(ctrl_sw.movement_at(ctrl_sw.position_seconds).index, 1)
            finally:
                ui_sw.close()

    def test_slot_switch_noop_no_stutter_and_short_backup_section_pills(self) -> None:
        if not _has_cairo_pango():
            self.skipTest("Cairo/Pango libraries not available")
        from monochord.player_gui import (
            CairoFrameRenderer,
            SDLK_1,
            SDLK_2,
            _dispatch_keydown,
            _perform_slot_switch,
        )

        proj_dir = os.path.join(self.tmp.name, "gui_short_bak")
        sc = self._write_file(
            "gui_short_bak/song.py",
            """from monochord import *
with run_track("render/song.wav", play_after=False, length=12.0, tail="cut"):
    use_bpm(120)
    @in_thread(name="lead")
    def lead():
        play("C4", sustain=1.0, release=0.2, amp=0.3)
        sleep(6.0)
        play("G4", sustain=1.0, release=0.2, amp=0.3)
        sleep(6.0)
    with section("intro", beats=6.0):
        sleep(6.0)
    with section("outro", beats=6.0):
        sleep(6.0)
""",
        )
        rep = render_script(sc, lufs=False, no_backup=True, no_midi=True)
        self.assertTrue(rep["ok"])
        # Shorter backup (2.0s < outro start at 3.0s)
        _write_tone_wav(os.path.join(proj_dir, "render", "short_alt.wav"), 2.0, 330.0)

        with PlayerController(resolve_play_target(proj_dir), background_prefetch=False) as ctrl:
            ui = CairoFrameRenderer(ctrl, logical_w=1440, logical_h=900)
            fake_audio = mock.MagicMock()
            try:
                # 1. No-op keypress/click on already-active slot 1 must NOT call swap_reader
                with mock.patch.object(ui, "reset_wheel_offsets") as reset_mock:
                    _dispatch_keydown(
                        SDLK_1, 0, 0, ctrl, ui,
                        sync_seek=lambda s: ctrl.seek(s),
                        switch_slot=lambda n: _perform_slot_switch(n, ctrl, fake_audio, ui),
                        toggle_play=lambda: None,
                        copy_ref=lambda: None,
                        toggle_fullscreen=lambda: None,
                    )
                    fake_audio.swap_reader.assert_not_called()
                    reset_mock.assert_not_called()

                    # Switching to slot 2 (short_alt.wav) DOES call swap_reader once
                    _dispatch_keydown(
                        SDLK_2, 0, 0, ctrl, ui,
                        sync_seek=lambda s: ctrl.seek(s),
                        switch_slot=lambda n: _perform_slot_switch(n, ctrl, fake_audio, ui),
                        toggle_play=lambda: None,
                        copy_ref=lambda: None,
                        toggle_fullscreen=lambda: None,
                    )
                    self.assertEqual(ctrl.active_slot_index, 1)
                    self.assertEqual(fake_audio.swap_reader.call_count, 1)
                    self.assertEqual(reset_mock.call_count, 1)

                    # Clicking/pressing already-active slot 2 again is a no-op -> no swap_reader
                    changed = _perform_slot_switch(2, ctrl, fake_audio, ui)
                    self.assertFalse(changed)
                    self.assertEqual(fake_audio.swap_reader.call_count, 1)
                    self.assertEqual(reset_mock.call_count, 1)

                # 2. Shorter backup active (2.0s): "outro" (start_sec=3.0 >= 2.0) must be skipped
                ui.render_frame(0.5)
                bar_x, _, bar_w, _ = ui.scrubber_rect
                self.assertEqual(len(ui.span_pill_rects), 1)
                for px, _py, pw, _ph, t0 in ui.span_pill_rects:
                    self.assertLess(t0, ctrl.total_seconds)
                    self.assertGreaterEqual(px, bar_x - 1e-6)
                    self.assertLessEqual(px + pw, bar_x + bar_w + 1e-6)
            finally:
                ui.close()

    def test_swap_reader_stops_cli_pipe_before_mutating_reader(self) -> None:
        from monochord.player_gui import SDLSeekableAudio

        wav_a = _write_tone_wav(os.path.join(self.tmp.name, "cli_swap", "a.wav"), 1.0, 440.0, sr=44100)
        wav_b = _write_tone_wav(os.path.join(self.tmp.name, "cli_swap", "b.wav"), 1.5, 330.0, sr=44100)
        rdr_a = SeekableWavReader(wav_a)
        rdr_b = SeekableWavReader(wav_b)
        try:
            audio = SDLSeekableAudio.__new__(SDLSeekableAudio)
            audio._sdl = None
            audio._dev_id = 0
            audio._cli_cmd = None
            audio._cli_proc = None
            audio._cli_thread = None
            audio._cli_stop = None
            audio._playing = False
            audio.reader = rdr_a
            audio.sr = rdr_a.sample_rate
            audio.total_frames = rdr_a.n_frames
            audio._fade_ramp = audio._build_fade_ramp(audio.sr)

            seen_readers: list = []

            def _record_stop() -> None:
                seen_readers.append(audio.reader)

            audio._stop_cli_pipe = _record_stop  # type: ignore[method-assign]
            audio.seek = lambda _sec: None  # type: ignore[method-assign]
            audio.swap_reader(rdr_b, 0.2)

            self.assertEqual(seen_readers, [rdr_a])
            self.assertIs(audio.reader, rdr_b)
            self.assertEqual(audio.total_frames, rdr_b.n_frames)
        finally:
            rdr_a.close()
            rdr_b.close()


if __name__ == "__main__":
    unittest.main()
