"""Unit tests for TempoMap, continuous rubato, and clock synchronization."""

import os
import math
import tempfile
import unittest
from monochord.core.tempo import TempoMap
from monochord.check import check_script
from monochord.render import render_script
from monochord.core.clock import Clock
from monochord.dsl.api import (
    run_track,
    sleep,
    play,
    play_hz,
    sample,
    bus,
    fx,
    in_thread,
    tempo_map,
    use_tempo_map,
    get_current_tempo_map,
    use_bpm,
    with_bpm,
    get_session,
    get_current_clock,
)


class TestTempoMap(unittest.TestCase):
    def test_construction_and_validation(self):
        # Empty points
        with self.assertRaises(ValueError):
            TempoMap([])

        # Negative beat
        with self.assertRaises(ValueError):
            TempoMap([(-1.0, 120.0)])

        # Zero or negative BPM
        with self.assertRaises(ValueError):
            TempoMap([(0.0, 0.0)])
        with self.assertRaises(ValueError):
            TempoMap([(0.0, -60.0)])

        # Invalid curve lists all valid curves including 'smooth'
        from monochord.core.tempo import TEMPO_CURVES
        self.assertEqual(
            TEMPO_CURVES,
            ("cosine", "linear", "step", "ease_in", "ease_out", "ease_in_out", "smooth"),
        )
        for bad_curve in ("invalid_curve", "banana", "hold"):
            with self.assertRaises(ValueError) as cm:
                TempoMap([(0.0, 120.0)], curve=bad_curve)
            for valid_c in TEMPO_CURVES:
                self.assertIn(f"'{valid_c}'", str(cm.exception))

        # Every curve in TEMPO_CURVES is accepted, and 'smooth' matches 'cosine'
        for valid_c in TEMPO_CURVES:
            tm_c = TempoMap([(0.0, 132.0), (8.0, 72.0)], curve=valid_c)
            self.assertEqual(tm_c.curve, valid_c)
        tm_cos = TempoMap([(0.0, 132.0), (8.0, 72.0)], curve="cosine")
        tm_smooth = TempoMap([(0.0, 132.0), (8.0, 72.0)], curve="smooth")
        for b in (0.0, 2.0, 4.0, 6.0, 8.0):
            self.assertAlmostEqual(tm_cos.bpm_at(b), tm_smooth.bpm_at(b), places=9)
            self.assertAlmostEqual(tm_cos.beat_to_seconds(b), tm_smooth.beat_to_seconds(b), places=9)

        # Automatic beat 0 insertion if not present
        tm = TempoMap([(4.0, 100.0), (8.0, 140.0)])
        self.assertEqual(len(tm.points), 3)
        self.assertEqual(tm.points[0], (0.0, 100.0))

        # Deduplication of duplicate beats
        tm2 = TempoMap([(0.0, 60.0), (0.0, 80.0), (4.0, 120.0)])
        self.assertEqual(len(tm2.points), 2)
        self.assertEqual(tm2.points[0], (0.0, 80.0))

    def test_bpm_evaluation_curves(self):
        # Linear ramp from beat 0 (60 BPM) to beat 10 (120 BPM)
        tm_linear = TempoMap([(0.0, 60.0), (10.0, 120.0)], curve="linear")
        self.assertAlmostEqual(tm_linear.bpm_at(-1.0), 60.0)
        self.assertAlmostEqual(tm_linear.bpm_at(0.0), 60.0)
        self.assertAlmostEqual(tm_linear.bpm_at(5.0), 90.0)
        self.assertAlmostEqual(tm_linear.bpm_at(10.0), 120.0)
        self.assertAlmostEqual(tm_linear.bpm_at(15.0), 120.0)

        # Step curve
        tm_step = TempoMap([(0.0, 60.0), (10.0, 120.0)], curve="step")
        self.assertAlmostEqual(tm_step.bpm_at(5.0), 60.0)
        self.assertAlmostEqual(tm_step.bpm_at(9.99), 60.0)
        self.assertAlmostEqual(tm_step.bpm_at(10.0), 120.0)

        # Cosine curve
        tm_cos = TempoMap([(0.0, 60.0), (10.0, 120.0)], curve="cosine")
        self.assertAlmostEqual(tm_cos.bpm_at(5.0), 90.0)

    def test_integration_and_inversion(self):
        # Constant BPM 60: 1 beat = 1 second
        tm60 = TempoMap([(0.0, 60.0), (10.0, 60.0)])
        self.assertAlmostEqual(tm60.beat_to_seconds(0.0), 0.0)
        self.assertAlmostEqual(tm60.beat_to_seconds(4.0), 4.0, places=5)
        self.assertAlmostEqual(tm60.seconds_to_beat(4.0), 4.0, places=5)

        # Constant BPM 120: 1 beat = 0.5 seconds
        tm120 = TempoMap([(0.0, 120.0), (10.0, 120.0)])
        self.assertAlmostEqual(tm120.beat_to_seconds(4.0), 2.0, places=5)
        self.assertAlmostEqual(tm120.seconds_to_beat(2.0), 4.0, places=5)

        # Accelerando from 60 to 120 over 10 beats: round-trip inversion
        tm_accel = TempoMap([(0.0, 60.0), (10.0, 120.0)], curve="cosine")
        for b in [0.0, 1.5, 3.7, 7.2, 10.0, 14.5]:
            sec = tm_accel.beat_to_seconds(b)
            b_rev = tm_accel.seconds_to_beat(sec)
            self.assertAlmostEqual(b, b_rev, places=4)

        # Duration between beats
        self.assertAlmostEqual(
            tm_accel.duration_seconds(2.0, 6.0),
            tm_accel.beat_to_seconds(6.0) - tm_accel.beat_to_seconds(2.0),
            places=6,
        )

    def test_step_curve_integration_accuracy(self):
        # Step curve with multiple tempo transitions
        # From beat 0 to 2 at 60 BPM: 2 * (60/60) = 2.0s
        # From beat 2 to 4 at 120 BPM: 2 * (60/120) = 1.0s (cumulative 3.0s)
        # From beat 4 to 6 at 80 BPM: 2 * (60/80) = 1.5s (cumulative 4.5s)
        tm = TempoMap([(0.0, 60.0), (2.0, 120.0), (4.0, 80.0), (6.0, 80.0)], curve="step")
        self.assertAlmostEqual(tm.beat_to_seconds(2.0), 2.0, places=5)
        self.assertAlmostEqual(tm.beat_to_seconds(4.0), 3.0, places=5)
        self.assertAlmostEqual(tm.beat_to_seconds(6.0), 4.5, places=5)

        # Non-grid-aligned jump at 1.505 beats
        tm_non_aligned = TempoMap([(0.0, 60.0), (1.505, 120.0), (3.0, 120.0)], curve="step", step=0.01)
        expected_sec = 1.505 * 1.0 + (3.0 - 1.505) * 0.5
        self.assertAlmostEqual(tm_non_aligned.beat_to_seconds(3.0), expected_sec, places=5)

    def test_clock_integration(self):
        clock = Clock(bpm=60.0)
        tm = TempoMap([(0.0, 60.0), (4.0, 120.0)], curve="linear")
        clock.set_tempo_map(tm)
        self.assertIs(clock.tempo_map, tm)

        # Logical seconds after advancing 4 beats
        expected_sec = tm.duration_seconds(0.0, 4.0)
        clock.advance_beats(4.0)
        self.assertAlmostEqual(clock.logical_seconds, expected_sec, places=6)
        self.assertAlmostEqual(clock.bpm, 120.0, places=5)

        # Fork inherits tempo map and logical state
        child = clock.fork()
        self.assertIs(child.tempo_map, tm)
        self.assertAlmostEqual(child.logical_beats, 4.0)
        self.assertAlmostEqual(child.logical_seconds, expected_sec, places=6)

    def test_dsl_context_and_multi_thread_synchronization(self):
        with run_track(None, play_after=False):
            with tempo_map([(0.0, 60.0), (4.0, 120.0), (8.0, 60.0)], curve="cosine") as tm:
                self.assertIs(get_current_tempo_map(), tm)

                thread1_end_sec = []
                thread2_end_sec = []

                @in_thread(name="voice1")
                def voice1():
                    # 4 separate 1-beat steps
                    for _ in range(4):
                        play(60, sustain=0.5, release=0.5)
                        sleep(1.0)
                    thread1_end_sec.append(get_current_clock().logical_seconds)

                @in_thread(name="voice2")
                def voice2():
                    # 2 separate 2-beat steps
                    for _ in range(2):
                        play(67, sustain=1.0, release=1.0)
                        sleep(2.0)
                    thread2_end_sec.append(get_current_clock().logical_seconds)

                # Main conductor also advances 4 beats
                sleep(4.0)
                main_sec = get_current_clock().logical_seconds

                # Both threads and main must have identical physical timestamps down to float precision
                self.assertEqual(len(thread1_end_sec), 1)
                self.assertEqual(len(thread2_end_sec), 1)
                self.assertAlmostEqual(thread1_end_sec[0], main_sec, places=6)
                self.assertAlmostEqual(thread2_end_sec[0], main_sec, places=6)

    def test_tempo_map_context_decorator(self):
        with run_track(None, play_after=False):
            self.assertIsNone(get_current_tempo_map())

            with tempo_map([(0.0, 80.0), (8.0, 140.0)]):
                self.assertIsNotNone(get_current_tempo_map())
                self.assertAlmostEqual(get_current_clock().bpm, 80.0, places=2)

            self.assertIsNone(get_current_tempo_map())

    def test_tempo_map_context_and_nesting(self):
        # TempoMap should not be a context manager directly
        self.assertFalse(hasattr(TempoMap, "__enter__"))
        self.assertFalse(hasattr(TempoMap, "__exit__"))

        with run_track(None, play_after=False):
            self.assertIsNone(get_current_tempo_map())
            with tempo_map([(0.0, 60.0), (4.0, 120.0)]) as tm1:
                self.assertIs(get_current_tempo_map(), tm1)
                with tempo_map([(0.0, 100.0), (4.0, 140.0)]) as tm2:
                    self.assertIs(get_current_tempo_map(), tm2)
                self.assertIs(get_current_tempo_map(), tm1)
            self.assertIsNone(get_current_tempo_map())

    def test_tempo_map_restores_previous_bpm(self):
        with run_track(None, play_after=False):
            use_bpm(120.0)
            self.assertEqual(get_current_clock().bpm, 120.0)
            with tempo_map([(0.0, 80.0), (4.0, 140.0)]):
                sleep(4.0)
                self.assertAlmostEqual(get_current_clock().bpm, 140.0, places=2)
            self.assertIsNone(get_current_tempo_map())
            self.assertEqual(get_current_clock().bpm, 120.0)

    def test_with_bpm_restores_active_tempo_map(self):
        with run_track(None, play_after=False):
            use_bpm(120.0)
            tm = use_tempo_map([(0.0, 80.0), (8.0, 140.0)])
            self.assertIs(get_current_tempo_map(), tm)
            with with_bpm(60.0):
                sleep(1.0)
                self.assertEqual(get_current_clock().bpm, 60.0)
                self.assertIsNone(get_current_tempo_map())
            self.assertIs(get_current_tempo_map(), tm)

    def _emit_beat_param_events(self):
        play(
            "C4",
            synth="fm",
            cutoff=80,
            cutoff_peak=110,
            cutoff_decay=1.0,
            mod_index_peak=3.0,
            mod_decay=1.0,
            vibrato_rate=5.0,
            vibrato_depth=0.5,
            vibrato_delay=1.0,
            vibrato_onset=1.0,
            slide=12,
            slide_dur=1.0,
        )
        play_hz(
            440.0,
            synth="fm",
            cutoff=80,
            cutoff_peak=110,
            cutoff_decay=1.0,
            mod_index_peak=3.0,
            mod_decay=1.0,
            vibrato_rate=5.0,
            vibrato_depth=0.5,
            vibrato_delay=1.0,
            vibrato_onset=1.0,
            target_hz=880.0,
            slide_dur=1.0,
        )
        sample("kick", attack=0.1, decay=0.1, sustain=0.1, release=0.1)

    def _assert_beat_param_events(self, note_ev, hz_ev, samp_ev, expected_beat_sec: float = 1.0):
        for ev in (note_ev, hz_ev):
            self.assertAlmostEqual(ev.cutoff_decay, expected_beat_sec, places=5)
            self.assertAlmostEqual(ev.extra_params["mod_decay"], expected_beat_sec, places=5)
            self.assertAlmostEqual(ev.extra_params["vibrato_delay"], expected_beat_sec, places=5)
            self.assertAlmostEqual(ev.extra_params["vibrato_onset"], expected_beat_sec, places=5)
            self.assertAlmostEqual(ev.slide_dur, expected_beat_sec, places=5)
        self.assertAlmostEqual(samp_ev.attack, 0.1 * expected_beat_sec, places=5)
        self.assertAlmostEqual(samp_ev.decay, 0.1 * expected_beat_sec, places=5)
        self.assertAlmostEqual(samp_ev.sustain, 0.1 * expected_beat_sec, places=5)
        self.assertAlmostEqual(samp_ev.release, 0.1 * expected_beat_sec, places=5)

    def test_beat_params_at_start_mid_piece_tempo_map_and_bus(self):
        # 1. At the start of the track
        with run_track(None, play_after=False):
            with tempo_map([(0, 60), (8, 240)], curve="step"):
                self._emit_beat_param_events()
            backend = get_session().backend
            self._assert_beat_param_events(
                backend.events[0], backend.events[1], backend.sample_events[0], 1.0
            )

        # 2. Inside a tempo_map entered mid-piece (sleep(8) before block)
        with run_track(None, play_after=False):
            sleep(8.0)
            with tempo_map([(0, 60), (8, 240)], curve="step"):
                self._emit_beat_param_events()
            backend = get_session().backend
            self._assert_beat_param_events(
                backend.events[0], backend.events[1], backend.sample_events[0], 1.0
            )

        # 3. Inside a bus(fx=...) entered mid-piece inside a tempo_map
        with run_track(None, play_after=False):
            sleep(8.0)
            with tempo_map([(0, 60), (8, 240)], curve="step"):
                with bus("lead", fx=fx("echo", phase=1.0, decay=2.0)):
                    self._emit_beat_param_events()
            backend = get_session().backend
            self._assert_beat_param_events(
                backend.events[0], backend.events[1], backend.sample_events[0], 1.0
            )

    def test_threads_follow_main_timeline_use_bpm(self):
        # Thread defined at beat 0 spans beats 0..8 while main timeline switches BPM at beat 4
        with run_track(None, play_after=False):
            use_bpm(120)  # 0.5 s / beat for beats 0..4 (0.0..2.0 s)

            with bus("verb", fx=fx("echo", phase=1.0, decay=2.0), amp=[(4, 0.5), (8, 0.0)]):
                @in_thread(name="lead")
                def _lead():
                    for i in range(8):
                        play(
                            [(0, "C4"), (0.5, "E4")],
                            sustain=0.5,
                            release=0.5,
                            target_note="G4",
                            slide_dur=0.5,
                            vibrato_delay=0.5,
                            amp=0.3,
                        )
                        sample("kick", sustain=0.5, release=0.5, amp=0.3)
                        sleep(1.0)

                sleep(4.0)
                with tempo_map([(0, 120), (2, 60)], curve="step"):
                    sleep(2.0)
                # After exiting tempo_map at beat 6, main timeline sets 60 bpm (1.0 s / beat)
                use_bpm(60)
                sleep(2.0)

            backend = get_session().backend
            notes = backend.events
            samples = backend.sample_events
            self.assertEqual(len(notes), 8)
            self.assertEqual(len(samples), 8)

            # Beats 0..4 at 120 bpm -> 0.0, 0.5, 1.0, 1.5, 2.0s
            for i in range(4):
                self.assertAlmostEqual(notes[i].start_time, i * 0.5, places=5)
                self.assertAlmostEqual(notes[i].sustain, 0.25, places=5)
                self.assertAlmostEqual(notes[i].release, 0.25, places=5)
                self.assertAlmostEqual(notes[i].slide_dur, 0.25, places=5)
                self.assertAlmostEqual(notes[i].extra_params["vibrato_delay"], 0.25, places=5)
                self.assertAlmostEqual(notes[i].freq_env[1][0], 0.25, places=5)
                self.assertAlmostEqual(samples[i].start_time, i * 0.5, places=5)
                self.assertAlmostEqual(samples[i].sustain, 0.25, places=5)

            # Beats 6..8 at 60 bpm (1.0 s / beat); beat 6 is at 2.0 + 1.0 = 3.0s
            self.assertAlmostEqual(notes[6].start_time, 3.0, places=5)
            self.assertAlmostEqual(notes[6].sustain, 0.5, places=5)
            self.assertAlmostEqual(notes[6].release, 0.5, places=5)
            self.assertAlmostEqual(notes[6].slide_dur, 0.5, places=5)
            self.assertAlmostEqual(notes[6].extra_params["vibrato_delay"], 0.5, places=5)
            self.assertAlmostEqual(notes[6].freq_env[1][0], 0.5, places=5)
            self.assertAlmostEqual(samples[6].start_time, 3.0, places=5)
            self.assertAlmostEqual(samples[6].sustain, 0.5, places=5)

            self.assertAlmostEqual(notes[7].start_time, 4.0, places=5)

    def test_per_thread_poly_tempo_ignores_conductor_use_bpm(self):
        with run_track(None, play_after=False):
            use_bpm(120)

            @in_thread(name="poly")
            def _poly():
                use_bpm(60)  # independent 1.0s/beat inside this thread
                for _ in range(4):
                    play("C4", release=0.5, amp=0.3)
                    sleep(1.0)

            sleep(2.0)
            use_bpm(240)
            sleep(2.0)

            notes = get_session().backend.events
            self.assertEqual(len(notes), 4)
            for i, ev in enumerate(notes):
                self.assertAlmostEqual(ev.start_time, i * 1.0, places=5)
                self.assertAlmostEqual(ev.release, 0.5, places=5)

    def test_thread_tempo_does_not_corrupt_run_track_length(self):
        """Priority 4.1: a child thread's tempo_map / use_bpm / with_bpm / use_tempo_map must not stretch run_track(length=...)."""
        import wave

        cases = [
            ("control", "if True:"),
            ("tempo_map", "with tempo_map([(0, 60), (4, 30)], curve='linear'):"),
            ("use_bpm", "use_bpm(30)\n        if True:"),
            ("with_bpm", "with with_bpm(30):"),
            ("use_tempo_map", "use_tempo_map([(0, 60), (4, 30)], curve='linear')\n        if True:"),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            for name, header in cases:
                with self.subTest(case=name):
                    script_path = os.path.join(tmp_dir, f"r1_{name}.py")
                    out_wav = os.path.join(tmp_dir, f"r1_{name}.wav")
                    with open(script_path, "w", encoding="utf-8") as f:
                        f.write(
                            f"""from monochord import *

with run_track({out_wav!r}, play_after=False, length=20, tail="fade"):
    use_bpm(60)

    @in_thread(name="solo")
    def solo():
        sleep(2)
        {header}
            for _ in range(4):
                play("C5", release=0.5, amp=0.3)
                sleep(1)

    @in_thread(name="clock")
    def clock():
        for _ in range(20):
            play("C6", release=0.1, amp=0.1)
            sleep(1)

    with section("a", beats=10):
        pass
    with section("b", beats=10):
        pass
"""
                        )

                    chk = check_script(script_path, analyze_audio=False)
                    self.assertTrue(chk["ok"], chk["errors"])
                    t_chk = chk["tracks"][0]
                    self.assertAlmostEqual(t_chk["timeline_seconds"], 20.0, places=3)
                    self.assertAlmostEqual(t_chk["duration_seconds"], 20.0, places=3)
                    self.assertEqual(t_chk["bpm_range"], [60.0, 60.0])
                    self.assertEqual(chk["warnings"], [])

                    if name in ("tempo_map", "use_bpm"):
                        ren = render_script(script_path, output=out_wav, lufs=False)
                        self.assertTrue(ren["ok"], ren["errors"])
                        t_ren = ren["tracks"][0]
                        self.assertAlmostEqual(t_ren["timeline_seconds"], 20.0, places=3)
                        self.assertAlmostEqual(t_ren["duration_seconds"], 20.0, places=3)
                        with wave.open(out_wav, "rb") as wf:
                            self.assertEqual(wf.getnframes(), 20 * 44100)

        # Verify child thread's own poly-tempo timing is still preserved while main thread governs length
        with run_track(None, play_after=False, length=20, tail="fade") as sess:
            use_bpm(60)

            @in_thread(name="solo_bpm")
            def solo_bpm():
                sleep(2)
                use_bpm(30)
                for _ in range(4):
                    play("C5", release=0.5, amp=0.3)
                    sleep(1)

            @in_thread(name="solo_tm")
            def solo_tm():
                sleep(2)
                with tempo_map([(0, 60), (4, 30)], curve="linear"):
                    for _ in range(4):
                        play("E5", release=0.5, amp=0.3)
                        sleep(1)

            sleep(20)

        self.assertAlmostEqual(sess.target_length_seconds, 20.0, places=5)
        self.assertAlmostEqual(sess.timeline_seconds, 20.0, places=5)
        bpm_notes = [e for e in sess.backend.events if e.source == "solo_bpm"]
        tm_notes = [e for e in sess.backend.events if e.source == "solo_tm"]
        self.assertEqual(len(bpm_notes), 4)
        self.assertEqual(len(tm_notes), 4)
        # solo_bpm: beat 2 is 2.0s, then 30 bpm = 2.0s per beat -> 2.0, 4.0, 6.0, 8.0s
        for idx, expected_t in enumerate((2.0, 4.0, 6.0, 8.0)):
            self.assertAlmostEqual(bpm_notes[idx].start_time, expected_t, places=4)
            self.assertAlmostEqual(bpm_notes[idx].release, 1.0, places=4)
        # solo_tm: starts at 2.0s, slows down so last onset is > 5.0s
        self.assertAlmostEqual(tm_notes[0].start_time, 2.0, places=4)
        self.assertGreater(tm_notes[3].start_time, 5.5)

        # Verify main thread's own use_bpm and tempo_map (at start, mid-piece, and inside bus(fx=...))
        # still govern run_track(length=...) even when a child thread enters its own tempo_map / use_bpm
        with run_track(None, play_after=False, length=16, tail="fade") as sess_main:
            use_bpm(60)  # beats 0..4: 4.0s

            @in_thread(name="poly_sub")
            def poly_sub():
                sleep(1)
                use_bpm(15)
                with tempo_map([(0, 15), (4, 10)], curve="linear"):
                    for _ in range(2):
                        play("G4", release=0.2, amp=0.2)
                        sleep(1)

            sleep(4)  # 4.0s
            with tempo_map([(0, 120), (4, 120)], curve="step"):  # beats 4..8 @ 120 bpm: 2.0s
                sleep(4)
            with bus("lead", fx=fx("echo", phase=1.0, decay=2.0)):
                use_bpm(120)  # beats 8..16 @ 120 bpm: 4.0s
                sleep(8)

        # Total main-thread duration for 16 beats: 4.0 + 2.0 + 4.0 = 10.0s
        self.assertAlmostEqual(sess_main.target_length_seconds, 10.0, places=4)
        self.assertAlmostEqual(sess_main.timeline_seconds, 10.0, places=4)

        # Verify a poly-tempo child thread that enters and exits with_bpm / tempo_map
        # does not hijack the conductor clock after exiting its blocks
        with run_track(None, play_after=False, length=8, tail="fade") as sess_exit:
            use_bpm(60)
            sleep(4)  # 4.0s

            @in_thread(name="poly_exit")
            def poly_exit():
                with with_bpm(30):
                    play("C4", release=0.2, amp=0.2)
                    sleep(1)
                with tempo_map([(0, 30), (2, 20)], curve="linear"):
                    play("D4", release=0.2, amp=0.2)
                    sleep(1)
                play("E4", release=0.2, amp=0.2)
                sleep(1)

            with tempo_map([(0, 120), (4, 120)], curve="step"):
                play("A4", sustain=4, release=0.1, amp=0.2)
                sleep(4)  # beats 4..8 @ 120 bpm = 2.0s

        self.assertAlmostEqual(sess_exit.target_length_seconds, 6.0, places=4)
        self.assertAlmostEqual(sess_exit.timeline_seconds, 6.0, places=4)
        self.assertEqual(sess_exit.clock.bpm_range, (60.0, 120.0))

    def test_tempo_map_validation_chronological_and_bpm_bounds(self):
        # Unsorted points must raise ValueError naming the out-of-order beat
        with self.assertRaises(ValueError) as cm:
            TempoMap([(4.0, 100.0), (2.0, 80.0)])
        self.assertIn("non-decreasing beat order", str(cm.exception))
        self.assertIn("2.0", str(cm.exception))
        self.assertIn("4.0", str(cm.exception))

        # Extreme BPM (> 10000.0) must raise ValueError
        with self.assertRaises(ValueError) as cm:
            TempoMap([(0.0, 100000.0)])
        self.assertIn("(0, 10000]", str(cm.exception))

        # Non-finite BPM and beats, and boolean rejection
        with self.assertRaises(ValueError):
            TempoMap([(0.0, float("nan"))])
        with self.assertRaises(ValueError):
            TempoMap([(0.0, float("inf"))])
        with self.assertRaises(ValueError):
            TempoMap([(float("nan"), 120.0)])
        with self.assertRaises(ValueError):
            TempoMap([(float("inf"), 120.0)])
        with self.assertRaises(TypeError):
            TempoMap([(True, 120.0)])
        with self.assertRaises(TypeError):
            TempoMap([(0.0, False)])

        # Jump on the first explicit beat when b0 > 0 (beat 0.0 is prepended at pre-jump BPM)
        tm_first_jump = TempoMap([(4.0, 60.0), (4.0, 120.0), (8.0, 120.0)], curve="linear")
        self.assertEqual(tm_first_jump.points, [(0.0, 60.0), (4.0, 60.0), (4.0, 120.0), (8.0, 120.0)])
        self.assertAlmostEqual(tm_first_jump.beat_to_seconds(4.0), 4.0, places=4)
        self.assertAlmostEqual(tm_first_jump.beat_to_seconds(8.0), 6.0, places=4)

        # Sub-1e-9 jitter clamps to monotonic _beat_keys; cumulative drift > 1e-9 raises ValueError
        tm_jitter = TempoMap([(1.0, 60.0), (1.0 - 6e-10, 80.0), (2.0, 100.0)])
        self.assertEqual(tm_jitter._beat_keys, sorted(tm_jitter._beat_keys))
        with self.assertRaises(ValueError):
            TempoMap([(1.0, 60.0), (1.0 - 6e-10, 80.0), (1.0 - 1.2e-9, 100.0), (2.0, 100.0)])

    def test_instantaneous_jump_repro_quickfix_4(self):
        pts = [(0, 30), (12, 36), (12, 220), (13, 220), (13, 36), (25, 30)]
        tm = TempoMap(pts, curve="linear")

        # Two points at beat 12 and beat 13 must both be preserved
        self.assertEqual(len(tm.points), 6)
        self.assertEqual(
            tm.points,
            [(0.0, 30.0), (12.0, 36.0), (12.0, 220.0), (13.0, 220.0), (13.0, 36.0), (25.0, 30.0)],
        )

        # bpm_at verification: right-continuous at jump points
        self.assertAlmostEqual(tm.bpm_at(0.0), 30.0)
        self.assertAlmostEqual(tm.bpm_at(6.0), 33.0)
        self.assertAlmostEqual(tm.bpm_at(12.0), 220.0)
        self.assertAlmostEqual(tm.bpm_at(12.5), 220.0)
        self.assertAlmostEqual(tm.bpm_at(13.0), 36.0)
        self.assertAlmostEqual(tm.bpm_at(19.0), 33.0)
        self.assertAlmostEqual(tm.bpm_at(25.0), 30.0)

        # Integration: 0..12 beats linear ramp 30 -> 36 is analytically 120 * ln(36/30) ≈ 21.8786 s
        analytical_t12 = 120.0 * math.log(36.0 / 30.0)
        self.assertAlmostEqual(tm.beat_to_seconds(12.0), analytical_t12, places=4)
        self.assertAlmostEqual(round(tm.beat_to_seconds(12.0), 2), 21.88)

        # Full 25 beats: 21.8786 + (60/220) + 21.8786 ≈ 44.03 s
        analytical_t25 = analytical_t12 + (60.0 / 220.0) + analytical_t12
        self.assertAlmostEqual(tm.beat_to_seconds(25.0), analytical_t25, places=3)
        self.assertAlmostEqual(round(tm.beat_to_seconds(25.0), 2), 44.03)

        # Inversion round-trip across jump points
        for b in [0.0, 6.0, 11.99, 12.0, 12.5, 13.0, 19.0, 25.0]:
            sec = tm.beat_to_seconds(b)
            self.assertAlmostEqual(b, tm.seconds_to_beat(sec), places=4)

        # End-to-end check_script and render_script agreement
        with tempfile.TemporaryDirectory() as tmp_dir:
            script_path = os.path.join(tmp_dir, "song.py")
            out_wav = os.path.join(tmp_dir, "out.wav")
            with open(script_path, "w") as f:
                f.write(
                    "from monochord import *\n"
                    "with run_track():\n"
                    "    use_time_signature(12, 8)\n"
                    "    use_tempo_map([(0, 30), (12, 36), (12, 220), (13, 220), (13, 36), (25, 30)], curve='linear')\n"
                    "    with section('a', bars=2):\n"
                    "        play(60, release=0.1)\n"
                )
            chk = check_script(script_path, analyze_audio=False)
            self.assertTrue(chk["ok"], msg=chk.get("errors"))
            chk_sec = chk["tracks"][0]["sections"][0]["end_seconds"]
            self.assertAlmostEqual(chk_sec, 21.88, places=2)

            ren = render_script(script_path, output=out_wav, lufs=False)
            self.assertTrue(ren["ok"], msg=ren.get("errors"))
            ren_sec = ren["tracks"][0]["sections"][0]["end_seconds"]
            self.assertAlmostEqual(ren_sec, 21.88, places=2)
            self.assertEqual(chk_sec, ren_sec)

    def test_instantaneous_jump_non_step_aligned(self):
        # Jump at beat 1.505 not aligned to step=0.01
        tm = TempoMap([(0.0, 60.0), (1.505, 60.0), (1.505, 120.0), (3.0, 120.0)], curve="linear", step=0.01)
        self.assertEqual(len(tm.points), 4)
        self.assertAlmostEqual(tm.bpm_at(1.505), 120.0)

        # Analytical: 1.505 beats @ 60 bpm = 1.505 s; 1.495 beats @ 120 bpm = 0.7475 s; total = 2.2525 s
        self.assertAlmostEqual(tm.beat_to_seconds(1.505), 1.505, places=2)
        self.assertAlmostEqual(tm.beat_to_seconds(3.0), 2.2525, places=2)

        # seconds_to_beat round-trip across non-aligned jump
        for b in [0.0, 0.5, 1.0, 1.504, 1.505, 1.506, 2.0, 3.0]:
            sec = tm.beat_to_seconds(b)
            self.assertAlmostEqual(b, tm.seconds_to_beat(sec), places=3)

    def test_tempo_map_jump_at_start_mid_piece_and_bus(self):
        jump_pts = [(0.0, 60.0), (2.0, 60.0), (2.0, 120.0), (4.0, 120.0)]
        # Beats 0..2 at 60 bpm (1s/beat): note at 0.0s, note at 1.0s
        # Beats 2..4 at 120 bpm (0.5s/beat): note at 2.0s, note at 2.5s

        # 1. At the start of the track
        with run_track(None, play_after=False):
            with tempo_map(jump_pts, curve="linear"):
                play("C4", release=0.1)
                sleep(1.0)
                play("D4", release=0.1)
                sleep(1.0)
                play("E4", release=0.1)
                sleep(1.0)
                play("F4", release=0.1)
            notes = get_session().backend.events
            self.assertEqual(len(notes), 4)
            self.assertAlmostEqual(notes[0].start_time, 0.0, places=4)
            self.assertAlmostEqual(notes[1].start_time, 1.0, places=4)
            self.assertAlmostEqual(notes[2].start_time, 2.0, places=4)
            self.assertAlmostEqual(notes[3].start_time, 2.5, places=4)

        # 2. Inside a tempo_map entered mid-piece (sleep(4) at 120 bpm -> 2.0s)
        with run_track(None, play_after=False):
            use_bpm(120)
            sleep(4.0)
            with tempo_map(jump_pts, curve="linear"):
                play("C4", release=0.1)
                sleep(1.0)
                play("D4", release=0.1)
                sleep(1.0)
                play("E4", release=0.1)
                sleep(1.0)
                play("F4", release=0.1)
            notes = get_session().backend.events
            self.assertEqual(len(notes), 4)
            self.assertAlmostEqual(notes[0].start_time, 2.0, places=4)
            self.assertAlmostEqual(notes[1].start_time, 3.0, places=4)
            self.assertAlmostEqual(notes[2].start_time, 4.0, places=4)
            self.assertAlmostEqual(notes[3].start_time, 4.5, places=4)

        # 3. Inside a bus(fx=...) entered mid-piece
        with run_track(None, play_after=False):
            with bus("lead", fx=fx("echo", phase=1.0, decay=2.0)):
                sleep(4.0)
                with tempo_map(jump_pts, curve="linear"):
                    play("C4", release=0.1)
                    sleep(1.0)
                    play("D4", release=0.1)
                    sleep(1.0)
                    play("E4", release=0.1)
                    sleep(1.0)
                    play("F4", release=0.1)
            notes = get_session().backend.events
            self.assertEqual(len(notes), 4)
            # Default bpm before tempo_map is 120 (4 beats = 2.0s)
            self.assertAlmostEqual(notes[0].start_time, 2.0, places=4)
            self.assertAlmostEqual(notes[1].start_time, 3.0, places=4)
            self.assertAlmostEqual(notes[2].start_time, 4.0, places=4)
            self.assertAlmostEqual(notes[3].start_time, 4.5, places=4)

    def test_bus_amp_envelope_relative_to_entry_at_start_mid_piece_tempo_map_and_bus_fx(self):
        """QUICKFIXES #15: bus(amp=[(beat, v)]) beats are relative to the bus block's entry beat in all 3 places."""
        import numpy as np

        sr = 44100

        def _render_mono(bk):
            return np.frombuffer(bk.render_pcm(), dtype="<i2").reshape(-1, 2)[:, 0].astype(np.float64) / 32767.0

        # 1. At the start of the piece (beat 0, 120 BPM -> 0.5s/beat; opens at beat 2.01 -> 1.005s)
        with run_track(None, play_after=False):
            use_bpm(120)
            with bus("b", amp=[(0, 0.0), (2, 0.0), (2.01, 1.0)]):
                for _ in range(4):
                    play("A4", synth="sine", sustain=0.8, release=0.1, amp=0.5)
                    sleep(1.0)
            backend = get_session().backend
            pts = backend._bus_amp_envs["b"]
            self.assertEqual(len(pts), 3)
            self.assertAlmostEqual(pts[0][0] / sr, 0.0, places=4)
            self.assertAlmostEqual(pts[1][0] / sr, 1.0, places=4)
            self.assertAlmostEqual(pts[2][0] / sr, 1.005, places=4)
            audio = _render_mono(backend)
            pre_rms = float(np.sqrt(np.mean(audio[int(0.1 * sr) : int(0.9 * sr)] ** 2)))
            post_rms = float(np.sqrt(np.mean(audio[int(1.1 * sr) : int(1.8 * sr)] ** 2)))
            self.assertLess(pre_rms, 1e-5)
            self.assertGreater(post_rms, 0.05)

        # 2a. Inside a tempo_map entered mid-piece: bus entered at beat 8 with (8.01, 1.0) opens at timeline beat 16.01
        with run_track(None, play_after=False):
            use_bpm(120)
            sleep(8.0)  # 4.0s elapsed at beat 8
            with tempo_map([(0, 60), (12, 60)], curve="linear"):  # 1.0s/beat from beat 8
                with bus("b", amp=[(0, 0.0), (8, 0.0), (8.01, 1.0)]):
                    sleep(6.0)  # beat 14 (still muted)
                    play("A4", synth="sine", sustain=1.0, release=0.1, amp=0.5)
                    sleep(2.5)  # beat 16.5 (open at 16.01 -> 4.0 + 8.01 = 12.01s)
                    play("A4", synth="sine", sustain=1.0, release=0.1, amp=0.5)
                    sleep(1.5)
            backend = get_session().backend
            pts = backend._bus_amp_envs["b"]
            self.assertEqual(len(pts), 3)
            self.assertAlmostEqual(pts[0][0] / sr, 4.0, places=4)
            self.assertAlmostEqual(pts[1][0] / sr, 12.0, places=4)
            self.assertAlmostEqual(pts[2][0] / sr, 12.01, places=4)
            audio = _render_mono(backend)
            muted_rms = float(np.sqrt(np.mean(audio[int(10.1 * sr) : int(11.0 * sr)] ** 2)))
            open_rms = float(np.sqrt(np.mean(audio[int(12.6 * sr) : int(13.4 * sr)] ** 2)))
            self.assertLess(muted_rms, 1e-5)
            self.assertGreater(open_rms, 0.05)

        # 2b. Bus opened at beat 0 with a mid-piece tempo_map inside the bus (retime replaces points without duplicates)
        with run_track(None, play_after=False):
            use_bpm(120)
            with bus("b", amp=[(0, 0.0), (4, 0.0), (4.01, 1.0)]):
                sleep(2.0)  # 1.0s elapsed at beat 2
                with tempo_map([(0, 60), (4, 60)], curve="linear"):  # 1.0s/beat from beat 2..6
                    sleep(1.0)  # beat 3 (2.0s, still < beat 4 so must stay muted!)
                    play("A4", synth="sine", sustain=0.5, release=0.1, amp=0.5)
                    sleep(1.5)  # beat 4.5 (3.5s, > beat 4.01 so open!)
                    play("A4", synth="sine", sustain=0.5, release=0.1, amp=0.5)
                    sleep(1.5)
            backend = get_session().backend
            pts = backend._bus_amp_envs["b"]
            self.assertEqual(len(pts), 3)
            self.assertAlmostEqual(pts[0][0] / sr, 0.0, places=4)
            self.assertAlmostEqual(pts[1][0] / sr, 3.0, places=4)
            self.assertAlmostEqual(pts[2][0] / sr, 3.01, places=4)
            audio = _render_mono(backend)
            muted_rms = float(np.sqrt(np.mean(audio[int(2.05 * sr) : int(2.45 * sr)] ** 2)))
            open_rms = float(np.sqrt(np.mean(audio[int(3.55 * sr) : int(3.95 * sr)] ** 2)))
            self.assertLess(muted_rms, 1e-5)
            self.assertGreater(open_rms, 0.05)

        # 3. Inside a bus(fx=...) entered mid-piece inside a tempo_map
        with run_track(None, play_after=False):
            use_bpm(120)
            sleep(8.0)  # 4.0s elapsed at beat 8
            with bus("outer", fx=fx("lpf", cutoff="4000hz")):
                with tempo_map([(0, 60), (12, 60)], curve="linear"):
                    with bus(
                        "inner",
                        fx=fx("echo", phase=0.5, decay=1.0, mix=0.2),
                        amp=[(0, 0.0), (8, 0.0), (8.01, 1.0)],
                    ):
                        sleep(6.0)  # beat 14 (muted)
                        play("A4", synth="sine", sustain=0.8, release=0.1, amp=0.5)
                        sleep(2.5)  # beat 16.5 (open at timeline beat 16.01 -> 12.01s)
                        play("A4", synth="sine", sustain=0.8, release=0.1, amp=0.5)
                        sleep(1.5)
            backend = get_session().backend
            pts = backend._bus_amp_envs["inner"]
            self.assertEqual(len(pts), 3)
            self.assertAlmostEqual(pts[0][0] / sr, 4.0, places=4)
            self.assertAlmostEqual(pts[1][0] / sr, 12.0, places=4)
            self.assertAlmostEqual(pts[2][0] / sr, 12.01, places=4)
            audio = _render_mono(backend)
            muted_rms = float(np.sqrt(np.mean(audio[int(10.1 * sr) : int(10.8 * sr)] ** 2)))
            open_rms = float(np.sqrt(np.mean(audio[int(12.6 * sr) : int(13.2 * sr)] ** 2)))
            self.assertLess(muted_rms, 1e-5)
            self.assertGreater(open_rms, 0.05)

    def test_tempo_map_beat_coordinates_at_start_mid_piece_and_bus_fx(self):
        """QUICKFIXES #15: tempo_map([(0, bpm0), ...]) is relative to block entry beat (and >0 is absolute) in all 3 places."""
        # 1. At the start of the piece
        with run_track(None, play_after=False):
            with tempo_map([(0, 60), (2, 120)], curve="step"):
                play("C4", release=0.1)
                sleep(2.0)  # 2 beats @ 60 bpm = 2.0s
                play("D4", release=0.1)
                sleep(2.0)  # 2 beats @ 120 bpm = 1.0s -> 3.0s
                play("E4", release=0.1)
            notes = get_session().backend.events
            self.assertAlmostEqual(notes[0].start_time, 0.0, places=4)
            self.assertAlmostEqual(notes[1].start_time, 2.0, places=4)
            self.assertAlmostEqual(notes[2].start_time, 3.0, places=4)

        # 2. Entered mid-piece (after sleep(8.0) at 120 bpm = 4.0s):
        #    (a) [(0, 60), (2, 120)] is relative to entry beat 8 (switches at timeline beat 10 -> 6.0s)
        with run_track(None, play_after=False):
            use_bpm(120)
            sleep(8.0)  # 4.0s
            with tempo_map([(0, 60), (2, 120)], curve="step"):
                play("C4", release=0.1)
                sleep(2.0)  # beats 8..10 @ 60 bpm = +2.0s -> 6.0s
                play("D4", release=0.1)
                sleep(2.0)  # beats 10..12 @ 120 bpm = +1.0s -> 7.0s
                play("E4", release=0.1)
            notes = get_session().backend.events
            self.assertAlmostEqual(notes[0].start_time, 4.0, places=4)
            self.assertAlmostEqual(notes[1].start_time, 6.0, places=4)
            self.assertAlmostEqual(notes[2].start_time, 7.0, places=4)

        #    (b) [(8, 60), (10, 120)] with first beat > 0 is evaluated at absolute timeline beats 8 and 10
        with run_track(None, play_after=False):
            use_bpm(120)
            sleep(8.0)  # 4.0s
            with tempo_map([(8, 60), (10, 120)], curve="step"):
                play("C4", release=0.1)
                sleep(2.0)  # beats 8..10 @ 60 bpm = +2.0s -> 6.0s
                play("D4", release=0.1)
                sleep(2.0)  # beats 10..12 @ 120 bpm = +1.0s -> 7.0s
                play("E4", release=0.1)
            notes = get_session().backend.events
            self.assertAlmostEqual(notes[0].start_time, 4.0, places=4)
            self.assertAlmostEqual(notes[1].start_time, 6.0, places=4)
            self.assertAlmostEqual(notes[2].start_time, 7.0, places=4)

        # 3. Inside a bus(fx=...) entered mid-piece
        with run_track(None, play_after=False):
            use_bpm(120)
            sleep(8.0)  # 4.0s
            with bus("sub", fx=fx("echo", phase=1.0, decay=2.0)):
                with tempo_map([(0, 60), (2, 120)], curve="step"):
                    with fx("echo", phase=1.0, decay=2.0) as echo_ctx:
                        play("C4", release=0.1)
                        sleep(2.0)
                        play("D4", release=0.1)
                        sleep(2.0)
                        play("E4", release=0.1)
            backend = get_session().backend
            notes = backend.events
            self.assertAlmostEqual(notes[0].start_time, 4.0, places=4)
            self.assertAlmostEqual(notes[1].start_time, 6.0, places=4)
            self.assertAlmostEqual(notes[2].start_time, 7.0, places=4)
            self.assertAlmostEqual(echo_ctx._node.params["phase"], 1.0, places=4)
            self.assertAlmostEqual(echo_ctx._node.params["decay"], 2.0, places=4)

    def test_section_report_beats_use_conductor_map_when_thread_has_bpm(self):
        """Priority 4.2: section peak_beat, max_polyphony_beat, max_onsets_10ms_beat, and threads must use the conductor's map."""
        from monochord.backend.native.engine import compute_section_event_stats
        from monochord.core.midi import read_midi
        from monochord.dsl.api import groove, section

        # 1. Repro r2_section_counts_thread_bpm.py across use_bpm, with_bpm, tempo_map, use_tempo_map
        cases = [
            ("use_bpm", "use_bpm(120)\n        if True:"),
            ("with_bpm", "with with_bpm(120):"),
            ("tempo_map", "with tempo_map([(0, 120), (4, 120)], curve='linear'):"),
            ("use_tempo_map", "use_tempo_map([(0, 120), (4, 120)], curve='linear')\n        if True:"),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            for name, header in cases:
                with self.subTest(case=name):
                    script_path = os.path.join(tmp_dir, f"r2_{name}.py")
                    out_wav = os.path.join(tmp_dir, f"r2_{name}.wav")
                    with open(script_path, "w", encoding="utf-8") as f:
                        f.write(
                            f"""from monochord import *

with run_track({out_wav!r}, play_after=False):
    use_bpm(240)  # 1 beat = 0.25s

    @in_thread(name="solo")
    def solo():
        sleep(8)
        {header}
            play("C5", release=0.5, amp=0.5)   # 2.0s = conductor beat 8 (in section a)
            sleep(1)
            play("D5", release=0.5, amp=0.5)   # 2.5s = conductor beat 10 (in section b)
            sleep(1)
            play("E5", release=0.5, amp=0.5)   # 3.0s = conductor beat 12 (in section b)
            sleep(1)
            play("F5", release=0.5, amp=0.9)   # 3.5s = conductor beat 14 (loudest in b)
            sleep(1)

    with section("a", beats=10):
        play("C4", release=0.5, amp=0.2)
    with section("b", beats=10):
        play("E4", release=0.5, amp=0.2)
"""
                        )

                    chk = check_script(script_path, analyze_audio=(name in ("use_bpm", "tempo_map")))
                    self.assertTrue(chk["ok"], chk["errors"])
                    t_chk = chk["tracks"][0]
                    sec_a, sec_b = t_chk["sections"][0], t_chk["sections"][1]

                    self.assertEqual(sec_a["threads"], {"solo": 1, "main": 1})
                    self.assertEqual(sec_b["threads"], {"solo": 3, "main": 1})
                    self.assertEqual(sec_a["max_polyphony"], 1)
                    self.assertEqual(sec_a["max_polyphony_beat"], 0.0)
                    self.assertEqual(sec_b["max_polyphony"], 2)
                    self.assertEqual(sec_b["max_polyphony_beat"], 10.0)
                    self.assertEqual(sec_b["max_onsets_10ms"], 2)
                    self.assertEqual(sec_b["max_onsets_10ms_beat"], 10.0)

                    if name in ("use_bpm", "tempo_map"):
                        self.assertAlmostEqual(sec_a["peak_beat"], sec_a["peak_seconds"] * 4.0, places=2)
                        self.assertGreaterEqual(sec_a["peak_beat"], 8.0)
                        self.assertLessEqual(sec_a["peak_beat"], 8.1)
                        self.assertAlmostEqual(sec_b["peak_beat"], sec_b["peak_seconds"] * 4.0, places=2)
                        self.assertGreaterEqual(sec_b["peak_beat"], 14.0)
                        self.assertLessEqual(sec_b["peak_beat"], 14.1)
                        self.assertAlmostEqual(t_chk["peak_beat"], t_chk["peak_seconds"] * 4.0, places=2)

                    if name == "use_bpm":
                        ren = render_script(script_path, output=out_wav, lufs=False, no_backup=True, no_midi=True)
                        self.assertTrue(ren["ok"], ren["errors"])
                        t_ren = ren["tracks"][0]
                        r_sec_a, r_sec_b = t_ren["sections"][0], t_ren["sections"][1]
                        self.assertEqual(r_sec_a["threads"], {"solo": 1, "main": 1})
                        self.assertEqual(r_sec_b["threads"], {"solo": 3, "main": 1})
                        self.assertAlmostEqual(r_sec_b["peak_beat"], r_sec_b["peak_seconds"] * 4.0, places=2)
                        self.assertEqual(r_sec_b["peak_beat"], sec_b["peak_beat"])
                        self.assertEqual(r_sec_b["max_polyphony_beat"], 10.0)
                        self.assertEqual(r_sec_b["max_onsets_10ms_beat"], 10.0)
                        self.assertAlmostEqual(t_ren["peak_beat"], t_ren["peak_seconds"] * 4.0, places=2)

        # 2. Test in the three places (at start, inside a mid-piece conductor tempo_map, and inside bus(fx=...))
        with tempfile.TemporaryDirectory() as tmp_dir:
            script_3places = os.path.join(tmp_dir, "three_places.py")
            with open(script_3places, "w", encoding="utf-8") as f:
                f.write(
                    """from monochord import *
from monochord import bus

with run_track(play_after=False):
    use_bpm(60)  # beats 0..4 @ 60 bpm (0..4s)

    @in_thread(name="poly")
    def poly():
        use_bpm(30)  # 1 poly beat = 2.0s
        # t = 1.0s (conductor beat 1.0, in sec_start)
        sleep(0.5)
        play(["C5", "E5"], sustain=0.2, release=0.1, amp=0.8)
        # t = 5.0s (4.0s + 1.0s; conductor is at 120 bpm in sec_mid so 5.0s = conductor beat 6.0)
        sleep(2.0)
        play(["D5", "F5", "A5"], sustain=0.2, release=0.1, amp=0.85)
        # t = 7.0s (6.0s + 1.0s; conductor is at 120 bpm in sec_bus so 7.0s = conductor beat 10.0)
        sleep(1.0)
        play(["G5", "B5", "D6"], sustain=0.2, release=0.1, amp=0.9)

    # Place 1: at the start (beats 0..4, 0.0..4.0s)
    with section("sec_start", beats=4):
        play("C3", sustain=3.5, release=0.2, amp=0.2)

    # Place 2: inside a tempo_map entered mid-piece (beats 4..8 @ 120 bpm, 4.0..6.0s)
    with tempo_map([(0, 120), (4, 120)], curve="step"):
        with section("sec_mid", beats=4):
            play("E3", sustain=3.5, release=0.2, amp=0.2)

    # Place 3: inside a bus(fx=...) entered mid-piece inside a tempo_map (beats 8..12 @ 120 bpm, 6.0..8.0s)
    with tempo_map([(0, 120), (4, 120)], curve="step"):
        with bus("lead", fx=fx("lpf", cutoff=4000)):
            with section("sec_bus", beats=4):
                play("G3", sustain=3.5, release=0.2, amp=0.2)
"""
                )
            chk3 = check_script(script_3places, analyze_audio=True)
            self.assertTrue(chk3["ok"], chk3["errors"])
            s_start, s_mid, s_bus = chk3["tracks"][0]["sections"]

            # sec_start (beats 0..4): poly chord at t=1.0s -> conductor beat 1.0
            self.assertEqual(s_start["max_polyphony"], 3)
            self.assertAlmostEqual(s_start["max_polyphony_beat"], 1.0, places=2)
            self.assertGreaterEqual(s_start["peak_beat"], 1.0)
            self.assertLess(s_start["peak_beat"], 2.0)

            # sec_mid (beats 4..8, 4.0..6.0s @ 120 bpm): poly chord at t=5.0s -> conductor beat 6.0
            self.assertEqual(s_mid["max_polyphony"], 4)
            self.assertAlmostEqual(s_mid["max_polyphony_beat"], 6.0, places=2)
            self.assertEqual(s_mid["max_onsets_10ms"], 3)
            self.assertAlmostEqual(s_mid["max_onsets_10ms_beat"], 6.0, places=2)
            self.assertGreaterEqual(s_mid["peak_beat"], 6.0)
            self.assertLess(s_mid["peak_beat"], 7.0)

            # sec_bus (beats 8..12, 6.0..8.0s @ 120 bpm): poly chord at t=7.0s -> conductor beat 10.0
            self.assertEqual(s_bus["max_polyphony"], 4)
            self.assertAlmostEqual(s_bus["max_polyphony_beat"], 10.0, places=2)
            self.assertEqual(s_bus["max_onsets_10ms"], 3)
            self.assertAlmostEqual(s_bus["max_onsets_10ms_beat"], 10.0, places=2)
            self.assertGreaterEqual(s_bus["peak_beat"], 10.0)
            self.assertLess(s_bus["peak_beat"], 11.0)

        # 3. Poly-tempo thread with groove jitter and fallback_clock (clock=None) + fast poly-tempo MIDI export
        with tempfile.TemporaryDirectory() as tmp_dir:
            mid_path = os.path.join(tmp_dir, "poly_fast.mid")
            with run_track(None, midi=mid_path, play_after=False) as sess:
                use_bpm(60)  # 1 beat = 1.0s

                @in_thread(name="solo_jitter")
                def solo_jitter():
                    sleep(8)
                    use_bpm(30)  # 1 beat = 2.0s
                    with groove("straight", jitter=0.003):
                        sleep(1)  # nominal t = 10.0s (conductor beat 10.0, solo beat 9.0)
                        play(["C5", "E5", "G5", "B5"], sustain=0.5, release=0.2, amp=0.5)

                @in_thread(name="fast_arp")
                def fast_arp():
                    use_bpm(240)  # 4 beats/sec; 20 local beats = 5.0s (conductor beat 5.0)
                    for _ in range(20):
                        play("C6", sustain=0.1, release=0.05, amp=0.1)
                        sleep(1)

                with section("a", beats=10):
                    @in_thread(name="fast_in_sec")
                    def fast_in_sec():
                        use_bpm(240)  # 20 local beats = 5.0s <= 10.0s of section "a"
                        for _ in range(20):
                            play("G5", sustain=0.1, release=0.05, amp=0.1)
                            sleep(1)

                    @in_thread(name="slow_pluck")
                    def slow_pluck():
                        use_bpm(30)  # 0.2 local beats = 0.4s, still <= 0.25 local beats
                        play("A4", synth="pluck", damp=0.5, sustain=0.1, release=0.1, amp=0.2)

                with section("b", beats=10):
                    pass

            from monochord.check import _check_pluck_damp, _check_thread_section_crossings

            self.assertEqual(_check_thread_section_crossings(sess), [])
            self.assertEqual(_check_pluck_damp(sess.backend.events, sess.clock), [])

            solo_evs = [e for e in sess.backend.events if e.source == "solo_jitter"]
            # Call compute_section_event_stats with clock=None so it must discover conductor via fallback_clock
            st_b = compute_section_event_stats(10.0, 20.0, solo_evs, [], clock=None)
            self.assertEqual(st_b["max_polyphony"], 4)
            self.assertAlmostEqual(st_b["max_polyphony_beat"], 10.0, places=2)
            self.assertEqual(st_b["max_onsets_10ms"], 4)
            # Nominal conductor beat must be 10.0 (not solo beat 9.0 and not jittered < 10.0)
            self.assertEqual(st_b["max_onsets_10ms_beat"], 10.0)

            # Fast poly-tempo thread (20 local beats = 5.0s) must not inflate MIDI duration_beats past 20.0
            mf = read_midi(mid_path)
            self.assertLessEqual(mf.duration_beats, 20.0 + 1e-3)

    def test_priority4_poly_tempo_three_places(self):
        """Priority 4.3: Test poly-tempo beat resolution in all three places (at start, mid-piece tempo_map, bus(fx=...))."""
        import wave

        import numpy as np

        from monochord.check import check_script
        from monochord.render import render_script

        # Places 1 & 2: At the start (beats 0..4 @ 60 BPM) and inside a mid-piece tempo_map (beats 4..8 @ 120 BPM)
        # with concurrent poly-tempo child threads using both use_bpm(30) and tempo_map.
        with tempfile.TemporaryDirectory() as tmp_dir:
            script_p12 = os.path.join(tmp_dir, "places_1_and_2.py")
            with open(script_p12, "w", encoding="utf-8") as f:
                f.write(
                    """from monochord import *

with run_track(length=8, play_after=False):
    use_bpm(120)  # Place 1: beats 0..4 @ 120 BPM -> 0.0..2.0s

    @in_thread(name="poly_bpm")
    def poly_bpm():
        use_bpm(60)  # 1 local beat = 1.0s (8 beats would be 8s if hijacked)
        # t = 0.5s (conductor beat 1.0 in start_sec): 2-note chord
        sleep(0.5)
        play(["C5", "E5"], attack=0.001, sustain=0.1, release=0.05, amp=0.45)
        # t = 2.5s (conductor beat 6.0 inside mid-piece 240 BPM tempo_map): 3-note loud chord
        sleep(2.0)
        play(["D5", "F#5", "A5"], attack=0.001, sustain=0.1, release=0.05, amp=0.9)

    @in_thread(name="poly_map")
    def poly_map():
        with tempo_map([(0, 240), (16, 240)], curve="step"):  # 1 local beat = 0.25s
            # t = 1.0s (conductor beat 2.0 in start_sec)
            sleep(4.0)
            play("G4", attack=0.001, sustain=0.1, release=0.05, amp=0.2)
            # t = 2.25s (conductor beat 5.0 in mid_sec)
            sleep(5.0)
            play("A4", attack=0.001, sustain=0.1, release=0.05, amp=0.2)

    # Place 1: at the start (conductor beats 0..4, 0.0..2.0s)
    with section("start_sec", beats=4):
        play("C3", sustain=3.5, release=0.1, amp=0.15)
        sleep(4)

    # Place 2: inside a tempo_map entered mid-piece at beat 4 (beats 4..8 @ 240 BPM, 2.0..3.0s)
    with tempo_map([(0, 240), (4, 240)], curve="step"):
        with section("mid_sec", beats=4):
            play("E3", sustain=3.5, release=0.1, amp=0.15)
            sleep(4)
"""
                )

            chk = check_script(script_p12, analyze_audio=True)
            self.assertTrue(chk["ok"], chk["errors"])
            t_chk = chk["tracks"][0]
            # run_track(length=8) must be 3.0s (4 beats @ 120 BPM + 4 beats @ 240 BPM), not 8.0s from use_bpm(60)
            self.assertAlmostEqual(t_chk["duration_seconds"], 3.0, places=2)

            s_start_c, s_mid_c = t_chk["sections"]
            # Place 1 (start_sec, beats 0..4, 0.0..2.0s):
            # 1 conductor note + 2 poly_bpm chord notes at t=0.5s (beat 1.0) + 1 poly_map note at t=1.0s (beat 2.0) = 4 notes
            self.assertEqual(t_chk["notes"], 9)
            self.assertEqual(s_start_c["threads"], {"main": 1, "poly_bpm": 2, "poly_map": 1})
            self.assertEqual(s_start_c["max_polyphony"], 3)
            self.assertAlmostEqual(s_start_c["max_polyphony_beat"], 1.0, places=2)
            self.assertEqual(s_start_c["max_onsets_10ms"], 2)
            self.assertAlmostEqual(s_start_c["max_onsets_10ms_beat"], 1.0, places=2)
            self.assertGreaterEqual(s_start_c["peak_beat"], 1.0)
            self.assertLess(s_start_c["peak_beat"], 1.5)

            # Place 2 (mid_sec, beats 4..8, 2.0..3.0s @ 240 BPM):
            # 1 conductor note + 1 poly_map note at t=2.25s (beat 5.0) + 3 poly_bpm chord notes at t=2.5s (beat 6.0) = 5 notes
            self.assertEqual(s_mid_c["threads"], {"main": 1, "poly_bpm": 3, "poly_map": 1})
            self.assertEqual(s_mid_c["max_polyphony"], 4)
            self.assertAlmostEqual(s_mid_c["max_polyphony_beat"], 6.0, places=2)
            self.assertEqual(s_mid_c["max_onsets_10ms"], 3)
            self.assertAlmostEqual(s_mid_c["max_onsets_10ms_beat"], 6.0, places=2)
            self.assertGreaterEqual(s_mid_c["peak_beat"], 6.0)
            self.assertLess(s_mid_c["peak_beat"], 6.5)
            self.assertGreaterEqual(t_chk["peak_beat"], 6.0)
            self.assertLess(t_chk["peak_beat"], 6.5)

            # Full render must agree with check on duration, section beats, and track peak/polyphony beats
            out_wav = os.path.join(tmp_dir, "render_full.wav")
            ren = render_script(script_p12, output=out_wav, lufs=False, no_backup=True, no_midi=True)
            self.assertTrue(ren["ok"], ren.get("errors"))
            t_ren = ren["tracks"][0]
            self.assertAlmostEqual(t_ren["duration_seconds"], 3.0, places=2)
            self.assertEqual(t_ren["notes"], 9)
            s_start_r, s_mid_r = t_ren["sections"]
            self.assertEqual(s_start_r["threads"], {"main": 1, "poly_bpm": 2, "poly_map": 1})
            self.assertAlmostEqual(s_start_r["max_polyphony_beat"], 1.0, places=2)
            self.assertAlmostEqual(s_start_r["peak_beat"], s_start_c["peak_beat"], places=2)
            self.assertEqual(s_mid_r["threads"], {"main": 1, "poly_bpm": 3, "poly_map": 1})
            self.assertAlmostEqual(s_mid_r["max_polyphony_beat"], 6.0, places=2)
            self.assertAlmostEqual(s_mid_r["max_onsets_10ms_beat"], 6.0, places=2)
            self.assertAlmostEqual(s_mid_r["peak_beat"], s_mid_c["peak_beat"], places=2)
            self.assertAlmostEqual(t_ren["peak_beat"], t_chk["peak_beat"], places=2)

            # Excerpt render (--from-beat 4 --to-beat 8) inside mid-piece tempo_map must span 2.0..3.0s (1.0s)
            out_exc = os.path.join(tmp_dir, "render_excerpt.wav")
            ren_exc = render_script(
                script_p12, output=out_exc, from_beat=4.0, to_beat=8.0, lufs=False, no_backup=True, no_midi=True
            )
            self.assertTrue(ren_exc["ok"], ren_exc.get("errors"))
            t_exc = ren_exc["tracks"][0]
            self.assertAlmostEqual(t_exc["duration_seconds"], 1.0, places=2)
            with wave.open(t_exc["output"], "rb") as wf:
                sr = wf.getframerate()
                exc_frames = wf.getnframes()
                raw_pcm = np.frombuffer(wf.readframes(exc_frames), dtype=np.int16).reshape(-1, wf.getnchannels())
            self.assertAlmostEqual(exc_frames / float(sr), 1.0, places=2)
            # The loud chord at t=2.5s (conductor beat 6.0) is 0.5s into the [2.0s, 3.0s] excerpt
            env_exc = np.max(np.abs(raw_pcm.astype(np.float64)), axis=1)
            peak_exc_sec = float(np.argmax(env_exc)) / float(sr)
            self.assertGreaterEqual(peak_exc_sec, 0.48)
            self.assertLess(peak_exc_sec, 0.65)

        # Place 3: Inside a shared bus(fx=[fx("echo", phase=0.5, decay=2, mix=0.5)]) entered both at the start
        # (60 BPM -> 0.50s echo delay) and inside a mid-piece tempo_map (120 BPM -> 0.25s echo delay),
        # while a poly-tempo child thread (use_bpm(30)) also opens and routes through the same bus.
        with tempfile.TemporaryDirectory() as tmp_dir:
            script_p3 = os.path.join(tmp_dir, "place_3_bus_fx.py")
            with open(script_p3, "w", encoding="utf-8") as f:
                f.write(
                    """from monochord import *
from monochord import bus

with run_track(length=8, tail="cut", play_after=False):
    use_bpm(60)  # beats 0..4 @ 60 BPM (1 beat = 1.0s; echo phase=0.5 beats = 0.50s)

    @in_thread(name="poly_bus")
    def poly_bus():
        with bus("ens", fx=[fx("echo", phase=0.5, decay=2, mix=0.5)]):
            use_bpm(30)  # 1 local beat = 2.0s (echo phase=0.5 would be 1.00s if hijacked!)
            # Play a short impulse at t = 0.0s (conductor beat 0.0)
            play("C5", attack=0.001, sustain=0.01, release=0.01, amp=0.8)
            sleep(1.0)  # 2.0s physical

    with bus("ens", fx=[fx("echo", phase=0.5, decay=2, mix=0.5)]):
        with section("bus_start", beats=4):
            # Conductor impulse at beat 0.0 (t = 0.0s): with poly_bus impulse, max_polyphony = 2 at beat 0.0
            play("G5", attack=0.001, sustain=0.01, release=0.01, amp=0.8)
            sleep(4)

    # Mid-piece tempo_map at beat 4: 120 BPM (1 beat = 0.5s; echo phase=0.5 beats = 0.25s)
    with tempo_map([(0, 120), (4, 120)], curve="step"):
        with bus("ens", fx=[fx("echo", phase=0.5, decay=2, mix=0.5)]):
            with section("bus_mid", beats=4):
                sleep(1)  # conductor beat 5.0 (t = 4.5s)
                play(["C6", "E6", "G6"], attack=0.001, sustain=0.01, release=0.01, amp=0.9)
                sleep(3)
"""
                )

            chk_bus = check_script(script_p3, analyze_audio=True)
            self.assertTrue(chk_bus["ok"], chk_bus["errors"])
            t_cb = chk_bus["tracks"][0]
            self.assertAlmostEqual(t_cb["duration_seconds"], 6.0, places=2)
            sb_start, sb_mid = t_cb["sections"]
            self.assertEqual(sb_start["max_polyphony"], 2)
            self.assertAlmostEqual(sb_start["max_polyphony_beat"], 0.0, places=2)
            self.assertLess(sb_start["peak_beat"], 0.2)
            self.assertEqual(sb_mid["max_polyphony"], 3)
            self.assertAlmostEqual(sb_mid["max_polyphony_beat"], 5.0, places=2)
            self.assertGreaterEqual(sb_mid["peak_beat"], 5.0)
            self.assertLess(sb_mid["peak_beat"], 5.2)

            out_bus = os.path.join(tmp_dir, "render_bus.wav")
            ren_bus = render_script(script_p3, output=out_bus, lufs=False, no_backup=True)
            self.assertTrue(ren_bus["ok"], ren_bus.get("errors"))
            t_rb = ren_bus["tracks"][0]
            self.assertAlmostEqual(t_rb["duration_seconds"], 6.0, places=2)
            with wave.open(t_rb["output"], "rb") as wf:
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).reshape(-1, wf.getnchannels())
            mono = np.max(np.abs(pcm.astype(np.float64)), axis=1) / 32768.0

            def _win_peak(t_center: float, half_w: float = 0.03) -> float:
                i0 = max(0, int((t_center - half_w) * sr))
                i1 = min(len(mono), int((t_center + half_w) * sr))
                return float(np.max(mono[i0:i1])) if i1 > i0 else 0.0

            # At start (beat 0.0, t=0.0s, conductor 60 BPM):
            # Dry onset at 0.0s, first echo (phase=0.5 beats @ 60 BPM) at t=0.50s, second echo at t=1.00s.
            # If hijacked by poly_bus use_bpm(30), t=0.50s would be silent and first echo would be at t=1.00s!
            self.assertGreater(_win_peak(0.01, 0.02), 0.15)
            self.assertLess(_win_peak(0.25, 0.03), 0.01)
            self.assertGreater(_win_peak(0.50, 0.03), 0.05)
            self.assertGreater(_win_peak(0.50, 0.03), _win_peak(1.00, 0.03))

            # Inside mid-piece tempo_map (beat 5.0, t=4.50s, conductor 120 BPM):
            # Dry onset at t=4.50s, first echo (phase=0.5 beats @ 120 BPM = 0.25s) at t=4.75s, second at t=5.00s.
            self.assertGreater(_win_peak(4.51, 0.02), 0.15)
            self.assertLess(_win_peak(4.62, 0.03), 0.01)
            self.assertGreater(_win_peak(4.75, 0.03), 0.05)
            self.assertGreater(_win_peak(5.00, 0.03), 0.01)

        # Edge cases:
        # (a) Child thread sleeps 2 conductor beats (before conductor sets use_bpm(60)), enters bus(fx=...) while
        #     _follows_conductor is True, and calls use_bpm(30) mid-block before conductor tempo changes;
        # (b) Per-thread tempo_map inside a child thread vs mid-piece conductor tempo_map wrapping a child thread.
        with run_track(None, length=8, tail="cut", play_after=False) as sess_edge:
            @in_thread(name="mid_block_bpm")
            def mid_block_bpm():
                sleep(2)  # 2 conductor beats (1.0s at 120 BPM before conductor calls use_bpm(60) -> 2.0s after)
                with bus("b_edge", fx=[fx("echo", phase=0.5, decay=2, mix=0.5)]):
                    use_bpm(30)  # switches _follows_conductor from True to False mid-block!
                    play("C5", attack=0.001, sustain=0.05, release=0.05, amp=0.5)
                    sleep(1)  # 1 local beat @ 30 BPM = 2.0s (ends at 4.0s after conductor retime)

            @in_thread(name="child_tm_bus")
            def child_tm_bus():
                with tempo_map([(0, 30), (4, 30)], curve="step"):
                    with bus("b_tm", fx=[fx("echo", phase=0.5, decay=2, mix=0.5)]):
                        play("E5", attack=0.001, sustain=0.05, release=0.05, amp=0.5)
                        sleep(1)  # 2.0s physical

            use_bpm(60)  # Conductor sets 60 BPM at beat 0 (retimes mid_block_bpm from 1.0..3.0s to 2.0..4.0s)
            sleep(4)  # 4.0s
            with tempo_map([(0, 120), (4, 120)], curve="step"):
                @in_thread(name="cond_child_in_tm")
                def cond_child_in_tm():
                    with bus("b_tm", fx=[fx("echo", phase=0.5, decay=2, mix=0.5)]):
                        play("G5", attack=0.001, sustain=0.05, release=0.05, amp=0.5)
                        sleep(4)  # 4 conductor beats @ 120 BPM = 2.0s (4.0..6.0s)
                sleep(4)

        b_edge_node = sess_edge._bus_fx_nodes["b_edge"][0]
        self.assertAlmostEqual(b_edge_node.start_time, 2.0, places=3)
        self.assertGreaterEqual(b_edge_node.end_time, 4.0)
        self.assertAlmostEqual(b_edge_node.params["phase"], 0.5, places=3)

        b_tm_node = sess_edge._bus_fx_nodes["b_tm"][0]
        self.assertAlmostEqual(b_tm_node.start_time, 0.0, places=3)
        self.assertGreaterEqual(b_tm_node.end_time, 6.0)
        self.assertEqual(sess_edge.clock.bpm_range, (60.0, 120.0))

    def test_sequential_use_bpm_with_fx_and_in_thread_does_not_pad_duration(self):
        """Sequential use_bpm() inside or after fx/bus/tempo_map with @in_thread shrinks inflated fx_node.end_time."""
        from monochord import bus

        # 1a. Open `with fx("hpf")` at start with @in_thread worker and sequential use_bpm(150 -> 30 -> 150)
        with run_track(None, play_after=False) as sess_dry:
            use_bpm(150)
            @in_thread
            def worker_dry():
                for _ in range(16):
                    play("C4", release=0.2, amp=0.2)
                    sleep(1)
            sleep(4)
            use_bpm(30)
            sleep(4)
            use_bpm(150)
            sleep(8)

        with run_track(None, play_after=False) as sess_fx:
            use_bpm(150)
            with fx("hpf", cutoff="40hz"):
                @in_thread
                def worker_fx():
                    for _ in range(16):
                        play("C4", release=0.2, amp=0.2)
                        sleep(1)
                sleep(4)
                use_bpm(30)
                sleep(4)
                use_bpm(150)
                sleep(8)

        dry_dur = sess_dry.backend.total_frames / sess_dry.backend.sample_rate
        fx_dur = sess_fx.backend.total_frames / sess_fx.backend.sample_rate
        self.assertAlmostEqual(dry_dur, 12.9, places=2)
        # hpf has 0.1s tail_seconds; must not stay inflated at ~24.7s from temporary use_bpm(30)
        self.assertAlmostEqual(fx_dur, dry_dur + 0.1, delta=0.05)

        # 1b. Literal snippet where `worker()` is also called on the conductor before sleep/use_bpm
        with run_track(None, play_after=False) as sess_lit_dry:
            use_bpm(150)
            @in_thread
            def worker_lit_dry():
                for _ in range(16):
                    play("C4", release=0.2, amp=0.2)
                    sleep(1)
            worker_lit_dry()
            sleep(4)
            use_bpm(30)
            sleep(4)
            use_bpm(150)
            sleep(8)

        with run_track(None, play_after=False) as sess_lit_fx:
            use_bpm(150)
            with fx("hpf", cutoff="40hz"):
                @in_thread
                def worker_lit_fx():
                    for _ in range(16):
                        play("C4", release=0.2, amp=0.2)
                        sleep(1)
                worker_lit_fx()
                sleep(4)
                use_bpm(30)
                sleep(4)
                use_bpm(150)
                sleep(8)

        lit_dry_dur = sess_lit_dry.backend.total_frames / sess_lit_dry.backend.sample_rate
        lit_fx_dur = sess_lit_fx.backend.total_frames / sess_lit_fx.backend.sample_rate
        self.assertAlmostEqual(lit_dry_dur, 19.3, places=2)
        self.assertAlmostEqual(lit_fx_dur, lit_dry_dur + 0.1, delta=0.05)

        # 2. Closed `with fx(...)` before use_bpm(30) -> use_bpm(150), with worker events extending past fx exit
        with run_track(None, play_after=False) as sess_closed:
            use_bpm(150)
            with fx("hpf", cutoff="40hz") as hpf_closed:
                @in_thread
                def worker_closed():
                    for _ in range(16):
                        play("C4", release=0.2, amp=0.2)
                        sleep(1)
                sleep(4)  # fx block closes at beat 4 (1.6s), while worker continues to beat 16
            use_bpm(30)
            sleep(4)
            use_bpm(150)
            sleep(4)  # conductor stops at beat 12 (11.2s); worker's beat-15 note ends around 12.66s

        closed_node = hpf_closed._node
        last_ev_end = max(e.end_time for e in sess_closed.backend.events)
        self.assertGreater(last_ev_end, 12.4)
        self.assertLess(last_ev_end, 12.8)
        # Must cover the worker's valid event tail past beat 4/12, but shrink from the 30 BPM ~24.6s value
        self.assertAlmostEqual(closed_node.end_time, last_ev_end + 0.1, places=2)

        # 3. Inside a mid-piece tempo_map and inside bus(fx=...) (including bus FX registered after @in_thread)
        with run_track(None, play_after=False) as sess_tm_bus:
            use_bpm(120)
            sleep(4)  # 2.0s
            with tempo_map([(0, 150), (4, 150)], curve="step"):
                with fx("hpf", cutoff="40hz") as outer_hpf:
                    @in_thread
                    def worker_bus():
                        with bus("sub"):
                            for _ in range(16):
                                play("C4", release=0.2, amp=0.2)
                                sleep(1)
                    with bus("sub", fx=[fx("lpf", cutoff="2000hz"), fx("hpf", cutoff="40hz")]):
                        sleep(4)
                        use_bpm(30)
                        sleep(4)
                        use_bpm(150)
                        sleep(8)

        tm_bus_dur = sess_tm_bus.backend.total_frames / sess_tm_bus.backend.sample_rate
        # 2.0s (beats 0..4 @ 120) + 12.8s (beats 4..20 @ 150/30/150) + TAIL_SECONDS (0.08s) + FX tails (<= 0.3s)
        self.assertLess(tm_bus_dur, 15.3)
        self.assertGreaterEqual(outer_hpf._node.end_time, 14.9)
        self.assertLess(outer_hpf._node.end_time, 15.2)

        # 4. Poly-tempo child thread with its own BPM and FX block preserves its end_time across conductor retimes
        with run_track(None, play_after=False) as sess_poly:
            use_bpm(150)
            @in_thread
            def poly_worker():
                use_bpm(60)
                with fx("hpf", cutoff="40hz") as poly_hpf_inner:
                    play("C4", release=0.2, amp=0.2)
                    sleep(6)  # 6.0s physical on poly_worker's own 60 BPM clock
                sess_poly._poly_node = poly_hpf_inner._node
            sleep(4)
            use_bpm(30)
            sleep(4)
            use_bpm(150)
            sleep(8)

        self.assertAlmostEqual(sess_poly._poly_node.end_time, 6.1, places=2)

    def test_post_timeline_echo_tail_uses_end_bpm_under_tempo_map(self):
        """Post-timeline beat-based FX tail converts from timeline end beat (end BPM, not beat-0 BPM) in check, check --audio, and render."""
        import os
        import tempfile
        import wave
        import numpy as np
        from monochord.check import check_script
        from monochord.render import render_script

        # Exact repro: beat 0..1 @ 30 BPM (2.0s), beats 1..17 @ 220 BPM (16 * 60/220 = 4.3636s)
        # -> timeline_seconds = 6.364s. decay=8.0 beats @ 220 BPM = 2.1818s (+0.1s TAIL_SECONDS = 8.6455s),
        # NOT 8.0 beats @ 30 BPM (+16.0s -> 22.464s).
        expected_tl = 2.0 + 16.0 * (60.0 / 220.0)
        expected_dur = expected_tl + 8.0 * (60.0 / 220.0) + 0.1

        with tempfile.TemporaryDirectory() as tmp_dir:
            script_path = os.path.join(tmp_dir, "echo_tail_repro.py")
            out_wav = os.path.join(tmp_dir, "out.wav")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(
                    """from monochord import *

with run_track("out.wav", play_after=False):
    use_tempo_map([(0.0, 30.0), (1.0, 220.0)], curve="step")
    with fx("echo", phase=0.5, decay=8.0):
        for _ in range(17):
            play("C4", release=0.25, amp=0.5)
            sleep(1.0)
"""
                )

            chk_dry = check_script(script_path, analyze_audio=False)
            self.assertTrue(chk_dry["ok"], chk_dry.get("errors"))
            t_dry = chk_dry["tracks"][0]
            self.assertAlmostEqual(t_dry["timeline_seconds"], round(expected_tl, 3), places=3)
            self.assertAlmostEqual(t_dry["duration_seconds"], expected_dur, places=2)

            chk_aud = check_script(script_path, analyze_audio=True)
            self.assertTrue(chk_aud["ok"], chk_aud.get("errors"))
            t_aud = chk_aud["tracks"][0]
            self.assertAlmostEqual(t_aud["timeline_seconds"], round(expected_tl, 3), places=3)
            self.assertAlmostEqual(t_aud["duration_seconds"], expected_dur, places=2)

            ren = render_script(script_path, output=out_wav, lufs=True, no_backup=True)
            self.assertTrue(ren["ok"], ren.get("errors"))
            t_ren = ren["tracks"][0]
            self.assertAlmostEqual(t_ren["timeline_seconds"], round(expected_tl, 3), places=3)
            self.assertAlmostEqual(t_ren["duration_seconds"], expected_dur, places=2)
            # check --audio and render must agree on duration and RMS
            self.assertAlmostEqual(t_aud["duration_seconds"], t_ren["duration_seconds"], places=3)
            self.assertAlmostEqual(t_aud["rms_db"], t_ren["rms_db"], places=2)

            # Verify echo tail rings smoothly past timeline end (~6.5-8.0s) without dead silence
            with wave.open(out_wav, "rb") as wf:
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").reshape(
                    -1, wf.getnchannels()
                ).astype(np.float64) / 32768.0
            self.assertAlmostEqual(len(pcm) / float(sr), expected_dur, places=2)
            tail_mid = pcm[int(6.8 * sr) : int(7.3 * sr)]
            self.assertGreater(float(np.max(np.abs(tail_mid))), 0.01)

    def test_post_timeline_fx_tail_three_places_and_slow_end_preserved(self):
        """Beat-based FX tails work at start, mid-piece tempo_map/use_bpm/with_bpm, insert/send bus(fx=...), slow-end, and sidechain."""
        import numpy as np
        from monochord import bus

        # 1. Fast start (220 BPM) -> slow end (30 BPM): tail MUST use end-of-piece 30 BPM and NOT cut off early!
        # Beats 0..4 @ 220 BPM (1.0909s) + beat 4..5 @ 30 BPM (2.0s) = 3.0909s.
        # decay=4.0 beats @ 30 BPM = 8.0s -> total ~11.1909s (not 4.0 @ 220 BPM = 1.09s -> ~4.28s).
        with run_track(None, play_after=False) as sess_slow_end:
            use_tempo_map([(0.0, 220.0), (4.0, 30.0)], curve="step")
            with fx("echo", phase=0.5, decay=4.0):
                for _ in range(5):
                    play("C4", release=0.25, amp=0.5)
                    sleep(1.0)
        tl_slow = 4.0 * (60.0 / 220.0) + 2.0
        exp_slow = tl_slow + 4.0 * (60.0 / 30.0) + 0.1
        self.assertAlmostEqual(sess_slow_end.backend.duration_seconds, exp_slow, places=2)
        # Verify audible echo taps actually ring out well past the fast-BPM tail (e.g., around t = 6.5s)
        sr = sess_slow_end.backend.sample_rate
        pcm_slow = np.frombuffer(sess_slow_end.backend.render_pcm(), dtype="<i2").reshape(-1, 2).astype(
            np.float64
        ) / 32768.0
        self.assertGreater(float(np.max(np.abs(pcm_slow[int(6.0 * sr) : int(8.5 * sr)]))), 0.005)

        # 1b. Slapback echo (decay=0.0 -> uses phase=0.5 beats): slow->fast vs fast->slow
        with run_track(None, play_after=False) as sess_slap_fast:
            use_tempo_map([(0.0, 30.0), (1.0, 220.0)], curve="step")
            with fx("echo", phase=0.5, decay=0.0):
                play("C4", release=0.1, amp=0.5)
                sleep(2.0)  # 2.0s + 60/220 = 2.2727s
        exp_slap_fast = 2.0 + 1.0 * (60.0 / 220.0) + 0.5 * (60.0 / 220.0) + 0.1
        self.assertAlmostEqual(sess_slap_fast.backend.duration_seconds, exp_slap_fast, places=2)

        with run_track(None, play_after=False) as sess_slap_slow:
            use_tempo_map([(0.0, 220.0), (1.0, 30.0)], curve="step")
            with fx("echo", phase=0.5, decay=0.0):
                play("C4", release=0.1, amp=0.5)
                sleep(2.0)  # 60/220 + 2.0s = 2.2727s
        exp_slap_slow = 1.0 * (60.0 / 220.0) + 2.0 + 0.5 * (60.0 / 30.0) + 0.1
        self.assertAlmostEqual(sess_slap_slow.backend.duration_seconds, exp_slap_slow, places=2)

        # 2. Mid-piece tempo_map, use_bpm, and with_bpm (slow start 30 BPM -> fast end 220 BPM)
        exp_mid_tl = 2.0 + 4.0 * (60.0 / 220.0)
        exp_mid_dur = exp_mid_tl + 8.0 * (60.0 / 220.0) + 0.1

        # 2a. fx wrapping a mid-piece `with tempo_map(...)` that runs to end of piece
        with run_track(None, play_after=False) as sess_mid_tm:
            use_bpm(30)
            with fx("echo", phase=0.5, decay=8.0):
                play("C4", release=0.25, amp=0.5)
                sleep(1.0)
                with tempo_map([(0.0, 220.0), (4.0, 220.0)], curve="step"):
                    for _ in range(4):
                        play("C4", release=0.25, amp=0.5)
                        sleep(1.0)
        self.assertAlmostEqual(sess_mid_tm.backend.duration_seconds, exp_mid_dur, places=2)

        # 2b. fx wrapping a mid-piece `use_bpm(220)`
        with run_track(None, play_after=False) as sess_mid_bpm:
            use_bpm(30)
            with fx("echo", phase=0.5, decay=8.0):
                play("C4", release=0.25, amp=0.5)
                sleep(1.0)
                use_bpm(220)
                for _ in range(4):
                    play("C4", release=0.25, amp=0.5)
                    sleep(1.0)
        self.assertAlmostEqual(sess_mid_bpm.backend.duration_seconds, exp_mid_dur, places=2)

        # 2c. fx wrapping a mid-piece `with with_bpm(220):` ending at piece end
        with run_track(None, play_after=False) as sess_mid_wbpm:
            use_bpm(30)
            with fx("echo", phase=0.5, decay=8.0):
                play("C4", release=0.25, amp=0.5)
                sleep(1.0)
                with with_bpm(220):
                    for _ in range(4):
                        play("C4", release=0.25, amp=0.5)
                        sleep(1.0)
        self.assertAlmostEqual(sess_mid_wbpm.backend.duration_seconds, exp_mid_dur, places=2)

        # 2d. Custom-tempo child thread calling use_bpm(30) -> use_bpm(220) inside fx("echo")
        with run_track(None, play_after=False) as sess_child_bpm:
            @in_thread(name="solo")
            def solo():
                use_bpm(30)
                with fx("echo", phase=0.5, decay=8.0):
                    play("C4", release=0.25, amp=0.5)
                    sleep(1.0)
                    use_bpm(220)
                    for _ in range(4):
                        play("C4", release=0.25, amp=0.5)
                        sleep(1.0)
        self.assertAlmostEqual(sess_child_bpm.backend.duration_seconds, exp_mid_dur, places=2)

        # 2e. Child thread inherits conductor's use_bpm(30), opens fx("echo"), then calls use_bpm(220)
        with run_track(None, play_after=False) as sess_inherit_bpm:
            use_bpm(30)

            @in_thread(name="inherited_solo")
            def inherited_solo():
                with fx("echo", phase=0.5, decay=8.0):
                    play("C4", release=0.25, amp=0.5)
                    sleep(1.0)
                    use_bpm(220)
                    for _ in range(4):
                        play("C4", release=0.25, amp=0.5)
                        sleep(1.0)
        self.assertAlmostEqual(sess_inherit_bpm.backend.duration_seconds, exp_mid_dur, places=2)

        # 3. Insert bus and send bus with echo under use_tempo_map (and chained reverb+echo)
        for is_send in (False, True):
            with self.subTest(bus_kind="send" if is_send else "insert"):
                with run_track(None, play_after=False) as sess_bus:
                    use_tempo_map([(0.0, 30.0), (1.0, 220.0)], curve="step")
                    bus_kw = dict(fx=fx("echo", phase=0.5, decay=8.0))
                    if is_send:
                        bus_kw["send"] = 0.4
                    with bus("dly", **bus_kw):
                        for _ in range(5):
                            play("C4", release=0.25, amp=0.5)
                            sleep(1.0)
                self.assertAlmostEqual(sess_bus.backend.duration_seconds, exp_mid_dur, places=2)

        # 3b. Insert bus entered mid-piece inside tempo_map with chained [reverb, echo]
        with run_track(None, play_after=False) as sess_chain:
            use_bpm(30)
            sleep(1.0)  # 2.0s
            with tempo_map([(0.0, 220.0), (4.0, 220.0)], curve="step"):
                with bus("chain", fx=[fx("reverb", room=0.3, mix=0.4), fx("echo", phase=0.5, decay=8.0)]):
                    for _ in range(4):
                        play("C4", release=0.25, amp=0.5)
                        sleep(1.0)
        # reverb room=0.3 tail is ~1.1s, echo decay=8.0 @ 220 BPM is 2.182s (total ~6.5s, nowhere near 30 BPM's +16s)
        self.assertLess(sess_chain.backend.duration_seconds, 8.0)
        self.assertGreater(sess_chain.backend.duration_seconds, exp_mid_dur)

        # 4. Sidechain beat-based attack/release tail uses end-of-piece BPM while preserving slow-section lookback
        with run_track(None, play_after=False) as sess_sc:
            use_tempo_map([(0.0, 30.0), (1.0, 220.0)], curve="step")

            @in_thread(name="kick")
            def kick():
                play("C2", release=0.05, amp=0.01)  # trigger at beat 0 (30 BPM -> release 2 beats spans t=0..2.27s)
                sleep(5.0)

            with fx("sidechain", trigger="kick", attack=0.05, release=2.0, duck_db=-24.0, curve="linear"):
                play("C4", synth="sine", attack=0.001, sustain=5.0, release=0.01, amp=0.5)
                sleep(5.0)

        # Tail at end (beat 5, 220 BPM): (0.05 + 2.0) * 60/220 = 0.559s -> ~3.75s (NOT 2.05 * 2.0 = 4.1s -> ~7.3s!)
        exp_sc_dur = exp_mid_tl + 2.05 * (60.0 / 220.0) + 0.1
        self.assertAlmostEqual(sess_sc.backend.duration_seconds, exp_sc_dur, places=2)
        # Verify trigger at beat 0 (t=0s) STILL ducks audio at t=1.5s (0.75 beats @ 30 BPM < 2.05 beats)
        pcm_sc = np.frombuffer(sess_sc.backend.render_pcm(), dtype="<i2").reshape(-1, 2)[:, 0].astype(
            np.float64
        ) / 32768.0
        rms_ducked = float(np.sqrt(np.mean(pcm_sc[int(1.4 * sr) : int(1.6 * sr)] ** 2)))
        rms_full = float(np.sqrt(np.mean(pcm_sc[int(2.6 * sr) : int(2.8 * sr)] ** 2)))
        self.assertGreater(rms_full, rms_ducked * 1.4)


if __name__ == "__main__":
    unittest.main()
