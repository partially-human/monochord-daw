"""Unit tests for the Monochord Groove and Swing Engine."""

import math
import os
import random
import tempfile
import unittest

from monochord import (
    groove,
    straight,
    use_groove,
)
from monochord.core.groove import (
    GRID_ALIASES,
    GROOVE_PRESETS,
    Groove,
    parse_grid,
    parse_ratio,
    resolve_groove,
)
from monochord.dsl.api import get_current_groove
from monochord.dsl import api
from monochord.dsl.api import (
    Session,
    Voice,
    bus,
    fx,
    get_session,
    in_thread,
    play,
    play_hz,
    play_midi,
    run_track,
    sample,
    sample_instrument,
    section,
    set_session,
    sleep,
    tempo_map,
    use_bpm,
    use_random_seed,
    with_bpm,
)


class TestGrooveMath(unittest.TestCase):
    """Verifies the core mathematical properties of the Groove engine."""

    def test_grid_parsing(self):
        self.assertEqual(parse_grid(0.5), 0.5)
        self.assertEqual(parse_grid("8th"), 0.5)
        self.assertEqual(parse_grid("eighth"), 0.5)
        self.assertEqual(parse_grid("16th"), 0.25)
        self.assertEqual(parse_grid("quarter"), 1.0)
        self.assertEqual(parse_grid("half"), 2.0)
        self.assertEqual(parse_grid("bar"), 4.0)

        with self.assertRaises(ValueError):
            parse_grid(0.0)
        with self.assertRaises(ValueError):
            parse_grid(-1.0)
        with self.assertRaises(ValueError):
            parse_grid("invalid_grid")
        with self.assertRaises(TypeError):
            parse_grid(None)

    def test_ratio_parsing(self):
        self.assertAlmostEqual(parse_ratio(0.58), 0.58)
        self.assertAlmostEqual(parse_ratio(58), 0.58)
        self.assertAlmostEqual(parse_ratio("66.7"), 0.667)
        self.assertAlmostEqual(parse_ratio(2 / 3), 2 / 3)

        with self.assertRaises(ValueError) as ctx:
            parse_ratio(0.0)
        self.assertIn("(0.0, 1.0)", str(ctx.exception))
        self.assertIn("(0, 100)", str(ctx.exception))
        self.assertIn("omit ratio for jitter only", str(ctx.exception))
        self.assertNotIn("percentage 0 to 100", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx_g:
            with groove(0, jitter=0.03):
                pass
        self.assertIn("(0.0, 1.0)", str(ctx_g.exception))
        self.assertIn("(0, 100)", str(ctx_g.exception))
        self.assertIn("omit ratio for jitter only", str(ctx_g.exception))
        with self.assertRaises(ValueError):
            parse_ratio(1.0)
        with self.assertRaises(ValueError):
            parse_ratio(-0.5)
        with self.assertRaises(ValueError):
            parse_ratio(105)

    def test_warp_and_unwarp_invertibility(self):
        """Warp and unwarp must be exact inverses across multiple cycles."""
        for ratio in (0.50, 0.58, 2 / 3, 0.75):
            for grid in (0.25, 0.5, 1.0):
                g = Groove(ratio=ratio, grid=grid)
                for beat in [0.0, 0.1, 0.25, 0.5, 0.73, 1.0, 1.5, 2.0, 3.8, 7.99, 8.0]:
                    swung = g.warp_time(beat)
                    unswung = g.unwarp_time(swung)
                    self.assertAlmostEqual(
                        beat,
                        unswung,
                        places=6,
                        msg=f"Failed roundtrip for beat={beat}, ratio={ratio}, grid={grid}",
                    )

    def test_cycle_boundaries_are_fixed_points(self):
        """Cycle boundaries (downbeats) must remain exactly locked."""
        g = Groove(ratio=0.67, grid=0.5)  # cycle = 1.0 beat
        for beat in [0.0, 1.0, 2.0, 3.0, 4.0, 16.0]:
            self.assertAlmostEqual(g.warp_time(beat), beat, places=7)

        g16 = Groove(ratio=0.60, grid=0.25)  # cycle = 0.5 beats
        for beat in [0.0, 0.5, 1.0, 1.5, 2.0, 8.0]:
            self.assertAlmostEqual(g16.warp_time(beat), beat, places=7)

    def test_monotonicity(self):
        """Warped time must be strictly monotonically increasing."""
        g = Groove(ratio=0.70, grid=0.5)
        prev = -1.0
        for i in range(100):
            t = i * 0.05
            w = g.warp_time(t)
            self.assertGreater(w, prev)
            prev = w

    def test_step_duration(self):
        """Checks duration of downbeat step vs upbeat step."""
        g = Groove(ratio=0.60, grid=0.5)  # cycle = 1.0
        downbeat_dur = g.step_duration(0.0, 0.5)
        upbeat_dur = g.step_duration(downbeat_dur, 0.5)
        self.assertAlmostEqual(downbeat_dur, 0.60, places=5)
        self.assertAlmostEqual(upbeat_dur, 0.40, places=5)
        self.assertAlmostEqual(downbeat_dur + upbeat_dur, 1.0, places=5)

    def test_step_delta_negative_feedback_drift_compensation(self):
        """16 consecutive swung 8th steps must land on beat 8.0 with zero drift."""
        g = Groove(ratio=0.58, grid=0.5)
        clock = 0.0
        for _ in range(16):
            delta = g.step_delta(clock, 0.5)
            clock += delta
        self.assertAlmostEqual(clock, 8.0, places=5)

    def test_step_delta_with_jitter_and_downbeat_lock(self):
        """Microtiming jitter must not cause cumulative drift, and downbeats must lock."""
        rng = random.Random(42)
        g = Groove(ratio=0.60, grid=0.5, jitter=0.015, downbeat_lock=True)
        clock = 0.0
        for i in range(40):
            delta = g.step_delta(clock, 0.5, rng=rng)
            clock += delta
            # Every even step is a downbeat and should land exactly on integer beat
            if (i + 1) % 2 == 0:
                expected_downbeat = (i + 1) * 0.5
                self.assertAlmostEqual(
                    clock,
                    expected_downbeat,
                    places=4,
                    msg=f"Downbeat drift at step {i + 1}",
                )
        self.assertAlmostEqual(clock, 20.0, places=4)


class TestGroovePresets(unittest.TestCase):
    """Verifies groove presets and removed genre preset errors."""

    def test_presets_exist(self):
        self.assertEqual(
            set(GROOVE_PRESETS.keys()),
            {"straight", "light_swing", "swing", "triplet"},
        )
        expected = {
            "straight": (0.50, 0.5),
            "light_swing": (0.54, 0.5),
            "swing": (0.58, 0.5),
            "triplet": (2.0 / 3.0, 0.5),
        }
        for name, (exp_ratio, exp_grid) in expected.items():
            g = resolve_groove(name)
            self.assertIsInstance(g, Groove)
            self.assertAlmostEqual(g.ratio, exp_ratio)
            self.assertAlmostEqual(g.grid, exp_grid)

    def test_preset_overrides(self):
        g = resolve_groove("swing", ratio=0.62, grid=0.25, jitter=0.01)
        self.assertAlmostEqual(g.ratio, 0.62)
        self.assertAlmostEqual(g.jitter, 0.01)
        self.assertEqual(g.grid, 0.25)

    def test_register_groove_removed(self):
        import monochord
        import monochord.core.groove as groove_mod
        from monochord.api_spec import build_api_spec

        self.assertFalse(hasattr(groove_mod, "register_groove"))
        self.assertFalse(hasattr(monochord, "register_groove"))
        self.assertNotIn("register_groove", monochord.__all__)
        spec = build_api_spec()
        all_func_names = {
            f["name"]
            for funcs in spec["functions"].values()
            for f in funcs
        }
        self.assertNotIn("register_groove", all_func_names)

    def test_removed_presets_raise_with_equivalent_call(self):
        removed = {
            "jazz": ("groove(0.58, grid=0.5)", 0.58, 0.5, 0.0),
            "jazz_swing": ("groove(0.58, grid=0.5)", 0.58, 0.5, 0.0),
            "hard_swing": ("groove(2/3, grid=0.5)", 2.0 / 3.0, 0.5, 0.0),
            "blues": ("groove(2/3, grid=0.5)", 2.0 / 3.0, 0.5, 0.0),
            "laidback": ("groove(0.54, grid=0.5)", 0.54, 0.5, 0.0),
            "mpc": ("groove(0.58, grid=0.25)", 0.58, 0.25, 0.0),
            "mpc_16th": ("groove(0.58, grid=0.25)", 0.58, 0.25, 0.0),
            "hiphop": ("groove(0.58, grid=0.25)", 0.58, 0.25, 0.0),
            "mpc_shuffle": ("groove(0.62, grid=0.25)", 0.62, 0.25, 0.0),
            "funk": ("groove(0.56, grid=0.25)", 0.56, 0.25, 0.0),
            "dilla": ("groove(0.57, grid=0.25, jitter=0.012)", 0.57, 0.25, 0.012),
            "none": ("groove(0.5, grid=0.5)", 0.50, 0.5, 0.0),
        }
        for name, (equiv, exp_ratio, exp_grid, exp_jitter) in removed.items():
            for caller in (
                lambda n=name: resolve_groove(n),
                lambda n=name: groove(n),
                lambda n=name: use_groove(n),
            ):
                with self.assertRaises(ValueError) as ctx:
                    caller()
                msg = str(ctx.exception)
                self.assertIn(name, msg)
                self.assertIn(equiv, msg)
                for valid in ("straight", "light_swing", "swing", "triplet"):
                    self.assertIn(valid, msg)

            # Verify the suggested call itself is valid and matches the removed preset
            equiv_g = eval(equiv, {"groove": groove}).groove
            self.assertAlmostEqual(equiv_g.ratio, exp_ratio)
            self.assertAlmostEqual(equiv_g.grid, exp_grid)
            self.assertAlmostEqual(equiv_g.jitter, exp_jitter)

        # Case-insensitive and colon-prefixed forms also report the equivalent call
        with self.assertRaises(ValueError) as ctx:
            groove(":DILLA")
        self.assertIn("groove(0.57, grid=0.25, jitter=0.012)", str(ctx.exception))

    def test_unknown_preset_raises(self):
        with self.assertRaises(ValueError) as ctx:
            resolve_groove("non_existent_preset_xyz")
        msg = str(ctx.exception)
        for valid in ("straight", "light_swing", "swing", "triplet"):
            self.assertIn(valid, msg)


class TestGrooveDSL(unittest.TestCase):
    """Verifies DSL context managers, decorators, and state isolation."""

    def setUp(self):
        self.prev_session = get_session()
        set_session(Session())

    def tearDown(self):
        use_groove(None)
        set_session(self.prev_session)

    def test_with_groove_context_manager(self):
        self.assertIsNone(get_current_groove())
        with groove(0.58):
            g = get_current_groove()
            self.assertIsNotNone(g)
            self.assertAlmostEqual(g.ratio, 0.58)
        self.assertIsNone(get_current_groove())

    def test_groove_preset(self):
        with groove("swing"):
            g = get_current_groove()
            self.assertIsNotNone(g)
            self.assertAlmostEqual(g.ratio, 0.58)
        self.assertIsNone(get_current_groove())

    def test_groove_default_is_straight_when_no_preset_or_ratio(self):
        with groove(humanize_amp=0.05):
            g = get_current_groove()
            self.assertIsNotNone(g)
            self.assertAlmostEqual(g.ratio, 0.50)
            self.assertAlmostEqual(g.humanize_amp, 0.05)
            sleep(0.5)
            self.assertAlmostEqual(get_session().clock.logical_beats, 0.50)

        g2 = use_groove(jitter=0.01)
        self.assertAlmostEqual(g2.ratio, 0.50)
        self.assertAlmostEqual(g2.jitter, 0.01)
        use_groove(None)

        g3 = Groove(humanize_cents=5.0)
        self.assertAlmostEqual(g3.ratio, 0.50)

        with groove(ratio=0.62):
            g4 = get_current_groove()
            self.assertAlmostEqual(g4.ratio, 0.62)

    def test_groove_preset_override_zero_jitter_and_humanize(self):
        base = Groove(ratio=0.57, grid=0.25, jitter=0.012, humanize_cents=15.0, humanize_amp=0.2)
        with groove(base, jitter=0):
            g = get_current_groove()
            self.assertEqual(g.jitter, 0.0)

        with groove(base, humanize_cents=0, humanize_amp=0):
            g = get_current_groove()
            self.assertEqual(g.humanize_cents, 0.0)
            self.assertEqual(g.humanize_amp, 0.0)

        g = use_groove(base, jitter=0)
        self.assertEqual(g.jitter, 0.0)
        use_groove(None)

    def test_with_groove_decorator(self):
        executed = []

        @groove(0.58, grid="16th", jitter=0.005)
        def my_section():
            g = get_current_groove()
            self.assertIsNotNone(g)
            self.assertEqual(g.grid, 0.25)
            self.assertAlmostEqual(g.jitter, 0.005)
            executed.append(True)

        self.assertIsNone(get_current_groove())
        my_section()
        self.assertEqual(executed, [True])
        self.assertIsNone(get_current_groove())

    def test_use_groove_and_clear_with_none(self):
        use_groove(0.65)
        self.assertIsNotNone(get_current_groove())
        self.assertAlmostEqual(get_current_groove().ratio, 0.65)

        # Verify swung timing before clearing
        clock = get_session().clock
        sleep(0.5)
        self.assertAlmostEqual(clock.logical_beats, 0.65, places=4)
        sleep(0.5)
        self.assertAlmostEqual(clock.logical_beats, 1.0, places=4)

        res = use_groove(None)
        self.assertIsNone(res)
        self.assertIsNone(get_current_groove())
        self.assertIsNone(get_session().default_groove)

        # Verify straight timing is restored after clearing
        sleep(0.5)
        self.assertAlmostEqual(clock.logical_beats, 1.5, places=4)
        sleep(0.5)
        self.assertAlmostEqual(clock.logical_beats, 2.0, places=4)

    def test_straight_suspends_groove(self):
        with groove(0.58):
            self.assertIsNotNone(get_current_groove())
            with straight():
                self.assertIsNone(get_current_groove())
            # Restored
            self.assertIsNotNone(get_current_groove())
            self.assertAlmostEqual(get_current_groove().ratio, 0.58)

    def test_straight_decorator(self):
        @straight()
        def straight_solo():
            self.assertIsNone(get_current_groove())

        with groove(0.60):
            self.assertIsNotNone(get_current_groove())
            straight_solo()
            self.assertIsNotNone(get_current_groove())

    def test_sleep_warping_in_session(self):
        """Verifies that sleep() advances logical time according to swung grid."""
        session = get_session()
        clock = session.clock

        with groove(0.60, grid=0.5):
            self.assertAlmostEqual(clock.logical_beats, 0.0)
            sleep(0.5)
            self.assertAlmostEqual(clock.logical_beats, 0.60, places=4)
            sleep(0.5)
            self.assertAlmostEqual(clock.logical_beats, 1.00, places=4)
            sleep(0.5)
            self.assertAlmostEqual(clock.logical_beats, 1.60, places=4)
            sleep(0.5)
            self.assertAlmostEqual(clock.logical_beats, 2.00, places=4)

    def test_in_thread_groove_inheritance_and_isolation(self):
        """Child threads inherit the ambient groove, but changes inside threads do not leak."""
        child_grooves = []

        with groove(0.62, grid="8th"):
            @in_thread
            def child():
                child_grooves.append(get_current_groove().ratio)
                use_groove(0.70)
                child_grooves.append(get_current_groove().ratio)

            # Main thread must retain 0.62
            self.assertAlmostEqual(get_current_groove().ratio, 0.62)

        self.assertEqual(len(child_grooves), 2)
        self.assertAlmostEqual(child_grooves[0], 0.62)
        self.assertAlmostEqual(child_grooves[1], 0.70)


class TestGrooveAudioAndHumanize(unittest.TestCase):
    """Verifies audio generation, detuning, velocity humanization, and Voice envelope scaling."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_humanize_cents_and_amp_in_play(self):
        test_session = Session()
        set_session(test_session)
        use_random_seed(4321)
        with groove(ratio=0.50, humanize_cents=25.0, humanize_amp=0.15):
            play(69, amp=0.5)  # A4 = 440 Hz

        event = test_session.backend.events[0]
        # Frequency should be detuned from 440.0
        self.assertNotEqual(event.freq, 440.0)
        self.assertTrue(430.0 < event.freq < 450.0)
        # Amp should be varied around 0.5 (within 15%)
        self.assertNotEqual(event.amp, 0.5)
        self.assertTrue(0.40 < event.amp < 0.60)

    def test_voice_envelope_scaling_with_groove(self):
        """Voice legato notes should adapt sustain/release durations to asymmetric swing steps."""
        test_session = Session()
        set_session(test_session)

        v = Voice("lead", synth="saw", amp=0.3)
        with groove(0.65, grid=0.5):
            v.play(60, 0.5, legato=0.9)
            v.play(62, 0.5, legato=0.9)

        events = test_session.backend.events
        self.assertEqual(len(events), 2)
        # Downbeat note duration should be longer than upbeat note duration
        downbeat_note_dur = events[0].end_time - events[0].start_time
        upbeat_note_dur = events[1].end_time - events[1].start_time
        self.assertGreater(downbeat_note_dur, upbeat_note_dur)
        self.assertAlmostEqual(downbeat_note_dur + upbeat_note_dur, 1.0 * (60.0 / 120.0), places=4)

    def test_deterministic_render_with_groove(self):
        """Two renders with the same seed must produce bit-identical audio."""
        wav1 = os.path.join(self.tmp.name, "render1.wav")
        wav2 = os.path.join(self.tmp.name, "render2.wav")

        for path in (wav1, wav2):
            with run_track(path, play_after=False):
                use_random_seed(999)
                with groove("swing", jitter=0.005, humanize_cents=10.0, humanize_amp=0.05):
                    for _ in range(4):
                        play(60, release=0.2)
                        sleep(0.5)
                        sample("kick")
                        sleep(0.5)

        with open(wav1, "rb") as f1, open(wav2, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())


class TestGrooveIntegration(unittest.TestCase):
    """Verifies integration with MIDI, monochord check dry-run, and monochord api."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_play_midi_groove_warping(self):
        from monochord.core.midi import MidiNote
        test_session = Session()
        set_session(test_session)

        notes = [
            MidiNote(note=60, start_beat=0.0, duration_beats=0.5, start_time=0.0, duration=0.25, velocity=80),
            MidiNote(note=62, start_beat=0.5, duration_beats=0.5, start_time=0.25, duration=0.25, velocity=80),
        ]

        with groove(0.60, grid=0.5):
            play_midi(notes, advance=True)

        events = test_session.backend.events
        self.assertEqual(len(events), 2)
        # First note at beat 0 -> time 0.0
        self.assertAlmostEqual(events[0].start_time, 0.0)
        # Second note at nominal beat 0.5 -> warped to beat 0.60 -> time 0.60 * (60/120) = 0.30s
        self.assertAlmostEqual(events[1].start_time, 0.30, places=4)
        # Clock advanced to nominal end beat 1.0 -> warped to 1.0 beat
        self.assertAlmostEqual(test_session.clock.logical_beats, 1.0)

    def test_check_script_with_groove(self):
        from monochord.check import check_script
        script_path = os.path.join(self.tmp.name, "swung_song.py")
        with open(script_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('out.wav', play_after=False):\n"
                "    with groove(0.58, grid='8th'):\n"
                "        for _ in range(4):\n"
                "            play(60, release=0.2)\n"
                "            sleep(0.5)\n"
            )
        report = check_script(script_path)
        self.assertTrue(report["ok"], report.get("errors"))
        self.assertEqual(len(report["tracks"]), 1)
        self.assertEqual(report["tracks"][0]["notes"], 4)

    def test_api_spec_includes_grooves(self):
        from monochord.api_spec import build_api_spec, format_api
        spec = build_api_spec()
        self.assertIn("groove", spec["functions"])
        groove_func_names = {f["name"] for f in spec["functions"]["groove"]}
        self.assertIn("use_groove", groove_func_names)
        self.assertIn("straight", groove_func_names)
        self.assertIn("grooves", spec)
        self.assertEqual(
            spec["grooves"]["presets"],
            ["light_swing", "straight", "swing", "triplet"],
        )

        text = format_api(spec)
        self.assertIn("use_groove", text)
        self.assertIn("Groove presets:", text)
        topic_text = format_api(build_api_spec(topic="groove"))
        self.assertIn("[groove]", topic_text)


class TestEnsembleHumanizationPriority3(unittest.TestCase):
    """Priority 3: Per-onset jitter and per-note humanize_amp across synths and samples."""

    def setUp(self):
        self.prev_session = get_session()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.inst_dir = os.path.join(self.tmp.name, "test_strings")
        os.makedirs(self.inst_dir, exist_ok=True)
        self._write_test_wav(os.path.join(self.inst_dir, "vln_C4_p.wav"), amp_i16=8000)
        self._write_test_wav(os.path.join(self.inst_dir, "vln_C4_f.wav"), amp_i16=20000)
        self._write_test_wav(os.path.join(self.inst_dir, "vln_G4_p.wav"), amp_i16=8000)
        self._write_test_wav(os.path.join(self.inst_dir, "vln_G4_f.wav"), amp_i16=20000)

    def tearDown(self):
        use_groove(None)
        set_session(self.prev_session)

    @staticmethod
    def _write_test_wav(path: str, amp_i16: int = 16000, frames: int = 4410) -> None:
        import struct
        import wave

        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(44100)
            data = [
                int(amp_i16 * math.sin(2.0 * math.pi * 440.0 * i / 44100.0))
                for i in range(frames)
            ]
            wf.writeframes(struct.pack(f"<{frames}h", *data))

    def test_onset_jitter_math_and_downbeat_lock(self):
        """onset_jitter applies on all beats (including beat 0 and downbeats) without clamping to 0."""
        g_zero = Groove(jitter=0.0)
        rng = random.Random(123)
        state_before = rng.getstate()
        self.assertEqual(g_zero.onset_jitter(0.0, rng), 0.0)
        self.assertEqual(rng.getstate(), state_before)

        g = Groove(ratio=0.50, grid=0.5, jitter=0.02, downbeat_lock=True)
        self.assertEqual(g.onset_jitter(0.0, None), 0.0)

        # At beat 0.0, window shifts to [0.0, 2*jitter] = [0.0, 0.04]: full 2*jitter spread, all >= 0.0
        offsets_b0 = [g.onset_jitter(0.0, random.Random(seed)) for seed in range(50)]
        self.assertTrue(all(0.0 <= x <= 0.04 for x in offsets_b0))
        self.assertGreater(max(offsets_b0) - min(offsets_b0), 0.03)
        self.assertEqual(len(set(offsets_b0)), len(offsets_b0))

        # At beat 1.0 (a cycle downbeat), window is [-0.02, +0.02] even though downbeat_lock=True
        offsets_b1 = [g.onset_jitter(1.0, random.Random(seed)) for seed in range(50)]
        self.assertTrue(all(-0.02 <= x <= 0.02 for x in offsets_b1))
        self.assertTrue(any(x < 0.0 for x in offsets_b1))
        self.assertTrue(any(x > 0.0 for x in offsets_b1))

    def test_per_note_jitter_and_humanize_amp_across_play_play_hz_sample_and_sample_instrument(self):
        """Chords and multi-item calls spread start_time and amp per note without advancing clock."""
        s = Session()
        set_session(s)
        use_random_seed(2026)

        with groove(jitter=0.02, humanize_amp=0.10, humanize_cents=5.0):
            # 1. play chord with amp_env
            play(["C4", "E4", "G4", "B4"], amp=[(0, 0.2), (1, 0.4)], release=0.5)
            self.assertAlmostEqual(s.clock.logical_beats, 0.0)
            note_events = list(s.backend.events)
            self.assertEqual(len(note_events), 4)
            self.assertEqual(len({round(e.start_time, 9) for e in note_events}), 4)
            self.assertEqual(len({round(e.amp, 9) for e in note_events}), 4)
            for e in note_events:
                self.assertAlmostEqual(e.amp_env[1][1] / e.amp_env[0][1], 2.0, places=6)
            self.assertEqual(len({round(e.amp_env[1][1], 9) for e in note_events}), 4)

            # 2. play_hz chord
            s.backend.events.clear()
            play_hz([220.0, 330.0, 440.0], amp=0.3, release=0.5)
            self.assertAlmostEqual(s.clock.logical_beats, 0.0)
            hz_events = list(s.backend.events)
            self.assertEqual(len(hz_events), 3)
            self.assertEqual(len({round(e.start_time, 9) for e in hz_events}), 3)
            self.assertEqual(len({round(e.amp, 9) for e in hz_events}), 3)

            # 3. sample list with amp_env
            s.backend.sample_events.clear()
            sample(["kick", "snare", "hat"], amp=[(0, 0.4), (0.5, 0.2)])
            self.assertAlmostEqual(s.clock.logical_beats, 0.0)
            smp_events = list(s.backend.sample_events)
            self.assertEqual(len(smp_events), 3)
            self.assertEqual(len({round(e.start_time, 9) for e in smp_events}), 3)
            self.assertEqual(len({round(e.amp, 9) for e in smp_events}), 3)
            self.assertEqual(len({round(e.amp_env[0][1], 9) for e in smp_events}), 3)

            # 4. sample_instrument chord (including velocity layer selection from humanized amp)
            s.backend.sample_events.clear()
            # Threshold between 2 layers (p=1, f=2) is 0.5; amp=0.5 with humanize_amp=0.25 crosses 0.5
            with groove(jitter=0.02, humanize_amp=0.25, humanize_cents=4.0):
                sample_instrument(
                    self.inst_dir,
                    ["C4", "E4", "G4", "B4", "C5", "E5", "G5", "B5"],
                    amp=[(0, 0.5), (1, 0.25)],
                    release=0.3,
                )
            self.assertAlmostEqual(s.clock.logical_beats, 0.0)
            inst_events = list(s.backend.sample_events)
            self.assertEqual(len(inst_events), 8)
            self.assertEqual(len({round(e.start_time, 9) for e in inst_events}), 8)
            self.assertEqual(len({round(e.amp, 9) for e in inst_events}), 8)
            self.assertEqual(len({round(e.amp_env[0][1], 9) for e in inst_events}), 8)
            chosen_layers = {os.path.basename(e.sample_path).split("_")[-1] for e in inst_events}
            self.assertEqual(chosen_layers, {"p.wav", "f.wav"})

    def test_multi_thread_downbeat_spread_and_section_lock(self):
        """Three @in_thread voices under groove(jitter=0.02) spread on downbeats while section stays exact."""
        s = Session()
        set_session(s)
        use_random_seed(77)

        with groove(jitter=0.02, humanize_amp=0.08, downbeat_lock=True):
            for v_idx in range(3):
                @in_thread
                def worker(idx=v_idx):
                    for _ in range(4):
                        sample_instrument(self.inst_dir, "C4", amp=0.2, release=0.2)
                        sleep(1.0)

            with section("four_bars", beats=4):
                sleep(4.0)

        self.assertAlmostEqual(s.clock.logical_beats, 4.0, places=6)
        events = list(s.backend.sample_events)
        self.assertEqual(len(events), 12)
        # Group by nominal beat (0, 1, 2, 3): all 3 threads on each beat must have distinct start_time and amp
        for beat_idx in range(4):
            beat_events = [e for e in events if abs(e._onset_beat - beat_idx) < 0.05]
            self.assertEqual(len(beat_events), 3)
            self.assertEqual(len({round(e.start_time, 9) for e in beat_events}), 3)
            self.assertEqual(len({round(e.amp, 9) for e in beat_events}), 3)

    def test_onset_jitter_survives_retimed_callbacks(self):
        """Onset jitter on worker threads survives conductor tempo changes via _retimed_callbacks."""
        # First measure exact jitter in beats at 60 BPM (1 beat = 1.0 s)
        s_ref = Session()
        set_session(s_ref)
        use_bpm(60)
        use_random_seed(555)
        with groove(jitter=0.03):
            @in_thread
            def worker():
                sleep(2.0)
                play("C4", release=0.2)
                sample("kick")
                sample_instrument(self.inst_dir, "C4", release=0.2)

        ref_note_t = s_ref.backend.events[0].start_time
        ref_smp_t = s_ref.backend.sample_events[0].start_time
        ref_inst_t = s_ref.backend.sample_events[1].start_time
        # At 60 BPM, beat 2.0 is 2.0s, and jitter is non-zero
        self.assertNotAlmostEqual(ref_note_t, 2.0, places=5)
        self.assertNotAlmostEqual(ref_smp_t, 2.0, places=5)
        self.assertNotAlmostEqual(ref_inst_t, 2.0, places=5)

        # Now run with default 120 BPM when worker executes, then conductor sets use_bpm(60)
        s_retime = Session()
        set_session(s_retime)
        use_random_seed(555)
        with groove(jitter=0.03):
            @in_thread
            def worker():
                sleep(2.0)
                play("C4", release=0.2)
                sample("kick")
                sample_instrument(self.inst_dir, "C4", release=0.2)

        # Conductor changes BPM to 60 and triggers _retimed_callbacks
        use_bpm(60)
        sleep(4.0)

        self.assertAlmostEqual(s_retime.backend.events[0].start_time, ref_note_t, places=7)
        self.assertAlmostEqual(s_retime.backend.sample_events[0].start_time, ref_smp_t, places=7)
        self.assertAlmostEqual(s_retime.backend.sample_events[1].start_time, ref_inst_t, places=7)

    def test_onset_jitter_three_contexts_and_deterministic_audio(self):
        """Tests onset jitter at the start, inside a mid-piece tempo_map, and inside bus(fx=...)."""
        import numpy as np

        def run_three_contexts(bpm_scale: float = 1.0):
            s = Session()
            set_session(s)
            use_random_seed(1234)
            use_bpm(120.0 * bpm_scale)

            with groove(jitter=0.02, humanize_amp=0.08, humanize_cents=4.0):
                # Context 1: At the start (beat 0)
                play(["C4", "E4"], amp=0.2, release=0.2)
                sample("kick", amp=0.2)
                sample_instrument(self.inst_dir, ["C4", "G4"], amp=0.2, release=0.2)

                sleep(2.0)

                # Context 2: Inside a mid-piece tempo_map (entered at beat 2.0, at 60*bpm_scale BPM)
                with tempo_map([(0, 60.0 * bpm_scale), (4, 60.0 * bpm_scale)]):
                    play(["D4", "F4"], amp=0.2, release=0.2)
                    sample("snare", amp=0.2)
                    sample_instrument(self.inst_dir, ["C4", "G4"], amp=0.2, release=0.2)
                    sleep(1.0)

                    # Context 3: Inside bus(fx=...) inside mid-piece tempo_map (at beat 3.0)
                    with bus("ens", fx=fx("reverb", room=0.3, mix=0.2)):
                        play(["E4", "G4"], amp=0.2, release=0.2)
                        sample("hat", amp=0.2)
                        sample_instrument(self.inst_dir, ["C4", "G4"], amp=0.2, release=0.2)
                        sleep(1.0)

            audio = np.frombuffer(b"".join(s.backend.render_blocks()), dtype=np.int16)
            return s, audio

        s1, audio1 = run_three_contexts(bpm_scale=1.0)
        s1_dup, audio1_dup = run_three_contexts(bpm_scale=1.0)
        s_half, _ = run_three_contexts(bpm_scale=0.5)

        # Deterministic byte-identical output for the same seed
        self.assertGreater(audio1.shape[0], 44100)
        self.assertGreater(float(np.max(np.abs(audio1))), 0.01)
        np.testing.assert_array_equal(audio1, audio1_dup)

        # Verify all 3 contexts have non-zero jitter that scales inverse-proportionally with BPM
        # At bpm_scale=0.5 (half tempo), every physical timestamp (base + jitter) is exactly 2x bpm_scale=1.0
        self.assertEqual(len(s1.backend.events), 6)
        for ev1, ev_half in zip(s1.backend.events, s_half.backend.events):
            self.assertAlmostEqual(ev_half.start_time, ev1.start_time * 2.0, places=7)

        self.assertEqual(len(s1.backend.sample_events), 9)
        for sev1, sev_half in zip(s1.backend.sample_events, s_half.backend.sample_events):
            self.assertAlmostEqual(sev_half.start_time, sev1.start_time * 2.0, places=7)

        # Specifically check Context 2 (beat 2.0, after 2 beats at 120 BPM = 1.0s, entering 60 BPM tempo_map):
        # Even without sleeping before the first event in tempo_map, jitter offset from 1.0s is scaled at 60 BPM!
        c2_notes = s1.backend.events[2:4]
        self.assertNotAlmostEqual(c2_notes[0].start_time, 1.0, places=5)
        self.assertNotAlmostEqual(c2_notes[0].start_time, c2_notes[1].start_time, places=5)
        # Compare against a run where the mid-piece tempo_map is 120 BPM instead of 60 BPM:
        # The jitter offset (start_time - 1.0) at 60 BPM must be 2x the jitter offset at 120 BPM!
        s_flat = Session()
        set_session(s_flat)
        use_random_seed(1234)
        use_bpm(120.0)
        with groove(jitter=0.02, humanize_amp=0.08, humanize_cents=4.0):
            play(["C4", "E4"], amp=0.2, release=0.2)
            sample("kick", amp=0.2)
            sample_instrument(self.inst_dir, ["C4", "G4"], amp=0.2, release=0.2)
            sleep(2.0)
            with tempo_map([(0, 120.0), (4, 120.0)]):
                play(["D4", "F4"], amp=0.2, release=0.2)
                sample("snare", amp=0.2)
                sample_instrument(self.inst_dir, ["C4", "G4"], amp=0.2, release=0.2)

        for ev_tm60, ev_tm120 in zip(s1.backend.events[2:4], s_flat.backend.events[2:4]):
            dt_60 = ev_tm60.start_time - 1.0
            dt_120 = ev_tm120.start_time - 1.0
            self.assertNotAlmostEqual(dt_120, 0.0, places=5)
            self.assertAlmostEqual(dt_60, dt_120 * 2.0, places=7)

    def test_section_event_stats_with_negative_downbeat_onset_jitter(self):
        """Events on a section downbeat with negative onset_jitter are attributed to their own section, not the preceding one."""
        from monochord.backend.native.engine import compute_section_event_stats

        s = Session()
        set_session(s)
        use_random_seed(42)
        with groove(jitter=0.02):
            with section("intro", bars=1):
                sleep(4.0)
            with section("verse", bars=1):
                play(["C4", "E4", "G4", "B4"], release=0.5)
                sleep(4.0)

        # At least one note in the chord has negative jitter (< 2.0s)
        self.assertTrue(any(e.start_time < 2.0 - 1e-4 for e in s.backend.events))

        intro_stats = compute_section_event_stats(
            0.0, 2.0, s.backend.events, s.backend.sample_events
        )
        verse_stats = compute_section_event_stats(
            2.0, 4.0, s.backend.events, s.backend.sample_events
        )

        self.assertEqual(intro_stats["threads"], {})
        self.assertEqual(intro_stats["max_polyphony"], 0)
        self.assertEqual(intro_stats["mean_polyphony"], 0.0)
        self.assertEqual(intro_stats["max_onsets_10ms"], 0)

        self.assertEqual(verse_stats["threads"], {"main": 4})
        self.assertEqual(verse_stats["max_polyphony"], 4)
        self.assertGreaterEqual(verse_stats["max_onsets_10ms"], 1)

    def test_retime_propagates_jittered_bounds_to_fx_timelines(self):
        """Retiming notes and samples inside with fx(...) re-widens fx_node.start_time and fx_node.end_time."""
        s = Session()
        set_session(s)
        use_random_seed(42)
        with groove(jitter=0.04):
            @in_thread
            def worker():
                sleep(2.0)
                with fx("reverb", room=0.4, mix=0.3):
                    play(["C4", "E4", "G4", "B4"], release=0.5)
                    sample(["kick", "snare", "hat", "clap"])
                    sample_instrument(self.inst_dir, ["C4", "G4"], release=0.5)
                    sleep(1.0)

        # Conductor changes tempo, triggering _retime_fx and _retime/_retime_sample/_retime_inst_sample
        use_bpm(60)
        sleep(4.0)

        self.assertTrue(any(e.start_time < 2.0 for e in s.backend.events))
        self.assertTrue(any(e.start_time < 2.0 for e in s.backend.sample_events))
        for ev in list(s.backend.events) + list(s.backend.sample_events):
            self.assertIsNotNone(ev.fx_id)
            fx_node = s.backend._fx_nodes[ev.fx_id]
            self.assertLessEqual(fx_node.start_time, ev.start_time)
            self.assertGreaterEqual(fx_node.end_time, ev.end_time)


class TestGrooveOddMetersPriority5_1(unittest.TestCase):
    """Priority 5.1: Swing in odd meters restarts the swing grid at each bar line."""

    def setUp(self):
        self.prev_session = get_session()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        set_session(Session())

    def tearDown(self):
        use_groove(None)
        set_session(self.prev_session)

    def test_swing78_repro_script_and_midi(self):
        """Exact steppe_sting_seven/repros/swing78.py passes check and keeps bar 2 downbeat at 3.5."""
        from monochord.check import check_script
        from monochord.core.midi import read_midi

        script_path = os.path.join(self.tmp.name, "swing78.py")
        wav_path = os.path.join(self.tmp.name, "swing78.wav")
        mid_path = os.path.join(self.tmp.name, "swing78.mid")

        with open(script_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord.core.midi import read_midi\n"
                f"with run_track({wav_path!r}, play_after=False, midi={mid_path!r}):\n"
                "    use_bpm(120)\n"
                "    use_time_signature(7, 8)\n"
                "    with groove('light_swing'):\n"
                "        for bar in range(2):\n"
                "            with section(f'bar{bar + 1}', bars=1):\n"
                "                for i in range(7):\n"
                "                    play(60 + i, synth='tri', release=0.2, amp=0.3)\n"
                "                    sleep(0.5)\n"
                f"m = read_midi({mid_path!r})\n"
                "print([round(n.start_beat, 3) for n in m.tracks[1].notes])\n"
            )

        report = check_script(script_path)
        self.assertTrue(report["ok"], report.get("errors"))
        self.assertEqual(report["warnings"], [])
        expected_onsets = [
            0.0, 0.54, 1.0, 1.54, 2.0, 2.54, 3.0,
            3.5, 4.04, 4.5, 5.04, 5.5, 6.04, 6.5,
        ]
        self.assertEqual(report["stdout"].strip(), str(expected_onsets))
        sections = report["tracks"][0]["sections"]
        self.assertEqual(len(sections), 2)
        self.assertAlmostEqual(sections[0]["start_beat"], 0.0)
        self.assertAlmostEqual(sections[0]["end_beat"], 3.5)
        self.assertAlmostEqual(sections[1]["start_beat"], 3.5)
        self.assertAlmostEqual(sections[1]["end_beat"], 7.0)

    def test_odd_meters_math_invertibility_monotonicity_and_bar_locks(self):
        """Verifies warp/unwarp invertibility, strict monotonicity, and bar-line locking across odd meters."""
        for bpb in (2.5, 3.5, 4.5, 5.0, 3.0, 1.75):  # 5/8, 7/8, 9/8, 5/4, 3/4, 7/16
            for grid in (0.25, 0.5, 1.0):
                for ratio in (0.54, 0.62, 2.0 / 3.0):
                    g = Groove(ratio=ratio, grid=grid)
                    # Bar lines are exact fixed points
                    for bar_idx in range(6):
                        bar_line = bar_idx * bpb
                        self.assertAlmostEqual(
                            g.warp_time(bar_line, bar_beats=bpb),
                            bar_line,
                            places=7,
                        )
                        self.assertAlmostEqual(
                            g.unwarp_time(bar_line, bar_beats=bpb),
                            bar_line,
                            places=7,
                        )

                    # Strict monotonicity and exact roundtrip invertibility
                    prev_w = -1.0
                    for step in range(int(bpb * 40) + 1):
                        t = step * 0.05
                        w = g.warp_time(t, bar_beats=bpb)
                        self.assertGreater(w, prev_w)
                        prev_w = w
                        u = g.unwarp_time(w, bar_beats=bpb)
                        self.assertAlmostEqual(
                            t,
                            u,
                            places=6,
                            msg=f"Roundtrip failed for bpb={bpb}, grid={grid}, ratio={ratio}, t={t}",
                        )

    def test_odd_meters_5_8_7_8_9_8_and_5_4_with_jitter_and_voice(self):
        """Verifies 5/8, 7/8, 9/8, and 5/4 with jitter, downbeat_lock, and Voice legato."""
        from monochord.dsl.time import bars, beat, use_time_signature

        for num, den, eighths_per_bar in ((5, 8, 5), (7, 8, 7), (9, 8, 9), (5, 4, 10)):
            s = Session()
            set_session(s)
            use_random_seed(101)
            use_time_signature(num, den)
            bpb = bars(1)
            v = Voice("lead", synth="tri", amp=0.25)

            with groove("light_swing", jitter=0.015, downbeat_lock=True):
                for bar_idx in range(4):
                    with section(f"bar_{bar_idx}", bars=1):
                        self.assertAlmostEqual(beat(), bar_idx * bpb, places=6)
                        for _ in range(eighths_per_bar):
                            v.play("C4", 0.5, legato=0.9)
                    self.assertAlmostEqual(beat(), (bar_idx + 1) * bpb, places=6)

    def test_odd_meter_swing_three_contexts_and_deterministic_audio(self):
        """Tests 7/8 swing at the start, inside a mid-piece tempo_map, and inside bus(fx=...)."""
        import numpy as np
        from monochord.dsl.time import beat, use_time_signature

        def run_three_contexts(seed: int = 2026):
            s = Session()
            set_session(s)
            use_random_seed(seed)
            use_bpm(120.0)
            use_time_signature(7, 8)  # 3.5 beats/bar

            with groove("light_swing"):
                # Context 1: At the start (Bar 1: beats 0.0 .. 3.5 at 120 BPM -> 0.0 .. 1.75s)
                with section("start_bar", bars=1):
                    for i in range(7):
                        play(60 + i, synth="tri", sustain=0.1, release=0.1, amp=0.2)
                        sleep(0.5)
                self.assertAlmostEqual(beat(), 3.5, places=6)

                # Context 2: Inside a mid-piece tempo_map entered at Bar 2 (beat 3.5, 60 BPM -> 1.75 .. 5.25s)
                with tempo_map([(0, 60.0), (7.0, 60.0)]):
                    with section("tempo_map_bar", bars=1):
                        for i in range(7):
                            play(67 + i, synth="tri", sustain=0.1, release=0.1, amp=0.2)
                            sleep(0.5)
                    self.assertAlmostEqual(beat(), 7.0, places=6)

                    # Context 3: Inside bus(fx=...) at Bar 3 (beat 7.0 .. 10.5 at 60 BPM -> 5.25 .. 8.75s)
                    with bus("swung_bus", fx=fx("reverb", room=0.3, mix=0.2)):
                        with section("bus_fx_bar", bars=1):
                            for i in range(7):
                                play(60 + i, synth="tri", sustain=0.1, release=0.1, amp=0.2)
                                sleep(0.5)
                        self.assertAlmostEqual(beat(), 10.5, places=6)

            audio = np.frombuffer(b"".join(s.backend.render_blocks()), dtype=np.int16)
            return s, audio

        s1, audio1 = run_three_contexts()
        s2, audio2 = run_three_contexts()

        self.assertGreater(audio1.shape[0], 44100 * 8)
        self.assertGreater(float(np.max(np.abs(audio1))), 100)
        np.testing.assert_array_equal(audio1, audio2)

        rel_bar_beats = [0.0, 0.54, 1.0, 1.54, 2.0, 2.54, 3.0]
        events = s1.backend.events
        self.assertEqual(len(events), 21)

        # Bar 1 (at start, 120 BPM => 0.5s/beat from t=0.0s, b=0.0)
        for idx, rel_b in enumerate(rel_bar_beats):
            self.assertAlmostEqual(events[idx]._onset_beat, rel_b, places=6)
            self.assertAlmostEqual(events[idx].start_time, rel_b * 0.5, places=6)

        # Bar 2 (inside mid-piece tempo_map at 60 BPM => 1.0s/beat from t=1.75s, b=3.5)
        for idx, rel_b in enumerate(rel_bar_beats):
            ev = events[7 + idx]
            self.assertAlmostEqual(ev._onset_beat, 3.5 + rel_b, places=6)
            self.assertAlmostEqual(ev.start_time, 1.75 + rel_b * 1.0, places=6)

        # Bar 3 (inside bus(fx=...) in tempo_map at 60 BPM => 1.0s/beat from t=5.25s, b=7.0)
        for idx, rel_b in enumerate(rel_bar_beats):
            ev = events[14 + idx]
            self.assertAlmostEqual(ev._onset_beat, 7.0 + rel_b, places=6)
            self.assertAlmostEqual(ev.start_time, 5.25 + rel_b * 1.0, places=6)
            self.assertEqual(ev.bus, "swung_bus")
            self.assertIsNotNone(ev.fx_id)

    def test_mid_piece_time_signature_change_under_groove(self):
        """Switching from 4/4 to 7/8 mid-piece aligns new bars to the time signature change beat."""
        from monochord.dsl.time import beat, use_time_signature

        s = Session()
        set_session(s)
        use_bpm(120.0)
        use_time_signature(4, 4)

        with groove("light_swing"):
            with section("bar_4_4", bars=1):
                for _ in range(8):
                    play(60, release=0.1)
                    sleep(0.5)
            self.assertAlmostEqual(beat(), 4.0, places=6)

            use_time_signature(7, 8)
            for bar_idx in range(2):
                with section(f"bar_7_8_{bar_idx}", bars=1):
                    for _ in range(7):
                        play(62, release=0.1)
                        sleep(0.5)
                self.assertAlmostEqual(beat(), 4.0 + (bar_idx + 1) * 3.5, places=6)

        onsets = [round(e._onset_beat, 3) for e in s.backend.events]
        expected_4_4 = [0.0, 0.54, 1.0, 1.54, 2.0, 2.54, 3.0, 3.54]
        expected_7_8_bar1 = [4.0, 4.54, 5.0, 5.54, 6.0, 6.54, 7.0]
        expected_7_8_bar2 = [7.5, 8.04, 8.5, 9.04, 9.5, 10.04, 10.5]
        self.assertEqual(onsets, expected_4_4 + expected_7_8_bar1 + expected_7_8_bar2)

        # Evaluating warp_time/unwarp_time at beats before bar_origin (4.0) uses the earlier 4/4 segment
        g = Groove(ratio=0.54, grid=0.5)
        self.assertAlmostEqual(g.warp_time(3.5), 3.54, places=7)
        self.assertAlmostEqual(g.unwarp_time(3.54), 3.5, places=7)
        self.assertAlmostEqual(g.warp_time(7.5), 7.5, places=7)
        self.assertAlmostEqual(g.unwarp_time(7.5), 7.5, places=7)

    def test_boundary_continuity_and_play_midi_after_mid_piece_meter_change(self):
        """Verifies sub-1e-12 boundary continuity and play_midi under groove after mid-piece meter change."""
        from monochord.core.midi import MidiNote
        from monochord.dsl.time import beat, use_time_signature

        g = Groove(ratio=0.54, grid=0.5)
        for boundary in (3.0, 3.5, 4.0):
            for bpb in (3.5, 4.0):
                w_at = g.warp_time(boundary, bar_beats=bpb)
                for eps in (1e-6, 1e-9, 5e-13, 1e-13):
                    w_below = g.warp_time(boundary - eps, bar_beats=bpb)
                    self.assertLess(w_below, w_at)
                    self.assertAlmostEqual(
                        g.unwarp_time(w_below, bar_beats=bpb),
                        boundary - eps,
                        places=12,
                    )

        # Float use_time_signature(3.5) mid-piece at beat 4.0 + play_midi in 7/8
        s = Session()
        set_session(s)
        use_bpm(120.0)
        use_time_signature(4, 4)
        sleep(4.0)
        use_time_signature(3.5)

        notes = [
            MidiNote(
                note=60 + i,
                start_beat=i * 0.5,
                duration_beats=0.5,
                start_time=i * 0.25,
                duration=0.25,
                velocity=80,
            )
            for i in range(7)
        ]
        with groove("light_swing"):
            with section("midi_7_8", bars=1):
                play_midi(notes, timing="beats", advance=True)
            self.assertAlmostEqual(beat(), 7.5, places=6)

        onsets = [round(e._onset_beat, 3) for e in s.backend.events]
        self.assertEqual(onsets, [4.0, 4.54, 5.0, 5.54, 6.0, 6.54, 7.0])


class TestStraightInsideGroovePriority5_2(unittest.TestCase):
    """Priority 5.2: straight() and nested groove() inside groove() preserve nominal beat and swing."""

    def setUp(self):
        self.prev_session = get_session()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        set_session(Session())

    def tearDown(self):
        use_groove(None)
        set_session(self.prev_session)

    def test_clockwork_repros_off0_off05_off1_and_guide_verbatim(self):
        """Verifies r5_straight_off0.py, r5_straight_off0.5.py, r5_straight_off1.py, and r2_groove_guide_verbatim.py."""
        from monochord.check import check_script
        from monochord.dsl.time import beat

        # 1. r5_straight_off0.py: groove entered at beat 0.0
        s0 = Session()
        set_session(s0)
        use_bpm(60)
        with groove(0.62):
            play(60, sustain=0.05, release=0.05)
            sleep(0.5)
            with straight():
                play(62, sustain=0.05, release=0.05)
                sleep(0.5)
            play(64, sustain=0.05, release=0.05)
            sleep(0.5)
            play(65, sustain=0.05, release=0.05)
            sleep(0.5)
            play(67, sustain=0.05, release=0.05)
        self.assertAlmostEqual(beat(), 2.0, places=6)
        onsets0 = [round(e._onset_beat, 6) for e in s0.backend.events]
        self.assertEqual(onsets0, [0.0, 0.62, 1.0, 1.62, 2.0])
        diffs0 = [round(onsets0[i + 1] - onsets0[i], 6) for i in range(len(onsets0) - 1)]
        self.assertEqual(diffs0, [0.62, 0.38, 0.62, 0.38])

        # 2. r5_straight_off0.5.py: groove entered at offbeat 0.5
        s05 = Session()
        set_session(s05)
        use_bpm(60)
        sleep(0.5)
        with groove(0.62):
            play(60, sustain=0.05, release=0.05)
            sleep(0.5)
            with straight():
                play(62, sustain=0.05, release=0.05)
                sleep(0.5)
            play(64, sustain=0.05, release=0.05)
            sleep(0.5)
            play(65, sustain=0.05, release=0.05)
            sleep(0.5)
            play(67, sustain=0.05, release=0.05)
        self.assertAlmostEqual(beat(), 2.62, places=6)
        onsets05 = [round(e._onset_beat, 6) for e in s05.backend.events]
        self.assertEqual(onsets05, [0.5, 1.0, 1.5, 2.0, 2.62])
        diffs05 = [round(onsets05[i + 1] - onsets05[i], 6) for i in range(len(onsets05) - 1)]
        self.assertEqual(diffs05, [0.5, 0.5, 0.5, 0.62])

        # 3. r5_straight_off1.py: groove entered at beat 1.0
        s1 = Session()
        set_session(s1)
        use_bpm(60)
        sleep(1.0)
        with groove(0.62):
            play(60, sustain=0.05, release=0.05)
            sleep(0.5)
            with straight():
                play(62, sustain=0.05, release=0.05)
                sleep(0.5)
            play(64, sustain=0.05, release=0.05)
            sleep(0.5)
            play(65, sustain=0.05, release=0.05)
            sleep(0.5)
            play(67, sustain=0.05, release=0.05)
        self.assertAlmostEqual(beat(), 3.0, places=6)
        onsets1 = [round(e._onset_beat, 6) for e in s1.backend.events]
        self.assertEqual(onsets1, [1.0, 1.62, 2.0, 2.62, 3.0])

        # 4. r2_groove_guide_verbatim.py: all 4 guide blocks run sequentially
        script_path = os.path.join(self.tmp.name, "r2_guide.py")
        wav_path = os.path.join(self.tmp.name, "r2.wav")
        with open(script_path, "w") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track({wav_path!r}, play_after=False):\n"
                "    use_groove('swing')\n"
                "    use_groove(None)\n"
                "    with groove(0.58, grid='16th', jitter=0.008, humanize_amp=0.05):\n"
                "        for n in [60, 62, 64, 65]:\n"
                "            play(n, release=0.2)\n"
                "            sleep(0.25)\n"
                "        for _ in range(2):\n"
                "            sample('kick'); sleep(1)\n"
                "            sample('snare', amp=0.8); sleep(0.25)\n"
                "    with groove(0.58, grid='8th', jitter=0.012, humanize_cents=8, humanize_amp=0.05):\n"
                "        play([60, 64, 67], release=0.5)\n"
                "    with groove(0.62):\n"
                "        play(60); sleep(0.5)\n"
                "        with straight():\n"
                "            play(62); sleep(0.5)\n"
                "        play(64); sleep(0.5)\n"
                "    print('END_BEAT', beat())\n"
            )
        report = check_script(script_path)
        self.assertTrue(report["ok"], report.get("errors"))
        self.assertEqual(report["warnings"], [])
        self.assertEqual(report["stdout"].strip(), "END_BEAT 5.0")

    def test_bypassing_groove_guide_example_and_subdivisions(self):
        """Tests the guide's Bypassing Groove block and sub-cycle steps inside straight()."""
        from monochord.dsl.time import beat

        # Guide's Bypassing Groove block followed by another sleep(0.5) to complete 2 beats
        s = Session()
        set_session(s)
        with groove(0.62):
            play(60)
            sleep(0.5)
            with straight():
                play(62)
                sleep(0.5)
            play(64)
            sleep(0.5)
            play(65)
            sleep(0.5)
        self.assertAlmostEqual(beat(), 2.0, places=6)
        self.assertEqual(
            [round(e._onset_beat, 6) for e in s.backend.events],
            [0.0, 0.62, 1.0, 1.62],
        )

        # Sub-cycle 16th-note subdivisions inside straight() entered at swung offbeat 0.5 (clock 0.62)
        s_sub = Session()
        set_session(s_sub)
        with groove(0.62):
            play(60)
            sleep(0.5)  # nom=0.5, clock=0.62
            with straight():
                play(61)
                sleep(0.25)  # nom=0.75, clock=0.81 (halfway from 0.62 to 1.0)
                play(62)
                sleep(0.25)  # nom=1.0, clock=1.0
            play(64)
            sleep(0.5)  # nom=1.5, clock=1.62
            play(65)
            sleep(0.5)  # nom=2.0, clock=2.0
        self.assertAlmostEqual(beat(), 2.0, places=6)
        self.assertEqual(
            [round(e._onset_beat, 6) for e in s_sub.backend.events],
            [0.0, 0.62, 0.81, 1.0, 1.62],
        )

        # Exiting straight() mid-cycle (at nom=0.75) back into groove(0.62) for the final 0.25 to downbeat 1.0
        s_mid = Session()
        set_session(s_mid)
        with groove(0.62):
            play(60)
            sleep(0.5)  # nom=0.5, clock=0.62
            with straight():
                play(61)
                sleep(0.25)  # nom=0.75, clock=0.81
            play(62)
            sleep(0.25)  # nom=1.0, clock=1.0
            play(64)
            sleep(0.5)  # nom=1.5, clock=1.62
            play(65)
            sleep(0.5)  # nom=2.0, clock=2.0
        self.assertAlmostEqual(beat(), 2.0, places=6)
        self.assertEqual(
            [round(e._onset_beat, 6) for e in s_mid.backend.events],
            [0.0, 0.62, 0.81, 1.0, 1.62],
        )

    def test_nested_groove_inside_groove(self):
        """Nested with groove(...) inside with groove(...) preserves nominal beat and outer swing."""
        from monochord.dsl.time import beat

        # 1. Nested groove on same 8th-note grid (0.62 outer, 0.54 inner)
        s = Session()
        set_session(s)
        with groove(0.62):
            play(60)
            sleep(0.5)  # nom=0.5, clock=0.62
            with groove(0.54):
                play(62)
                sleep(0.5)  # nom=1.0, clock=1.0
                play(63)
                sleep(0.5)  # nom=1.5, clock=1.54
                play(64)
                sleep(0.5)  # nom=2.0, clock=2.0
            play(65)
            sleep(0.5)  # nom=2.5, clock=2.62
            play(67)
            sleep(0.5)  # nom=3.0, clock=3.0
        self.assertAlmostEqual(beat(), 3.0, places=6)
        self.assertEqual(
            [round(e._onset_beat, 6) for e in s.backend.events],
            [0.0, 0.62, 1.0, 1.54, 2.0, 2.62],
        )

        # 2. Nested 16th-note groove (ratio=0.58, grid=0.25) entered at swung 8th offbeat 0.5
        s_mpc = Session()
        set_session(s_mpc)
        with groove(0.62, grid="8th"):
            play(60)
            sleep(0.5)  # nom=0.5, clock=0.62
            with groove(0.58, grid=0.25):
                play(61)
                sleep(0.25)  # nom=0.75, interpolated within [0.62, 1.0] with 0.58 ratio -> 0.62 + 0.58*0.38 = 0.8404
                play(62)
                sleep(0.25)  # nom=1.0, clock=1.0
            play(64)
            sleep(0.5)  # nom=1.5, clock=1.62
            play(65)
            sleep(0.5)  # nom=2.0, clock=2.0
        self.assertAlmostEqual(beat(), 2.0, places=6)
        self.assertEqual(
            [round(e._onset_beat, 4) for e in s_mpc.backend.events],
            [0.0, 0.62, 0.8404, 1.0, 1.62],
        )

    def test_voice_play_inside_straight_and_nested_groove(self):
        """Voice.play() inside straight() nested in groove() uses exact step duration and preserves swing."""
        from monochord.dsl.time import beat

        s = Session()
        set_session(s)
        use_bpm(60)  # 1 beat = 1 second
        v = Voice("lead", synth="sine", amp=0.3, attack=0.0)
        with groove(0.62):
            v.play("C4", dur=0.5, legato=0.9)  # 0.0 -> 0.62 (step_dur = 0.62)
            with straight():
                v.play("D4", dur=0.5, legato=0.9)  # 0.62 -> 1.0 (step_dur = 0.38)
            v.play("E4", dur=0.5, legato=0.9)  # 1.0 -> 1.62 (step_dur = 0.62)
            v.play("F4", dur=0.5, legato=0.9)  # 1.62 -> 2.0 (step_dur = 0.38)

        self.assertAlmostEqual(beat(), 2.0, places=6)
        evs = s.backend.events
        self.assertEqual(len(evs), 4)
        expected_starts = [0.0, 0.62, 1.0, 1.62]
        expected_durs = [0.62, 0.38, 0.62, 0.38]
        for ev, st, dur in zip(evs, expected_starts, expected_durs):
            self.assertAlmostEqual(ev._onset_beat, st, places=6)
            self.assertAlmostEqual(ev.attack + ev.sustain + ev.release, dur, places=6)
            self.assertAlmostEqual(ev.sustain, dur * 0.9, places=6)

    def test_straight_inside_groove_in_odd_meter_7_8(self):
        """straight() inside groove() in 7/8 keeps bar lines locked at 3.5 and 7.0."""
        from monochord.dsl.time import beat, use_time_signature

        s = Session()
        set_session(s)
        use_bpm(120)
        use_time_signature(7, 8)  # 3.5 beats per bar

        with groove("light_swing"):  # ratio=0.54, grid=0.5
            with section("bar1", bars=1):
                play(60); sleep(0.5)  # 0.0 -> 0.54
                with straight():
                    play(61); sleep(0.5)  # 0.54 -> 1.0
                    play(62); sleep(0.5)  # 1.0 -> 1.5
                play(63); sleep(0.5)  # 1.5 -> 2.0
                play(64); sleep(0.5)  # 2.0 -> 2.54
                with straight():
                    play(65); sleep(0.5)  # 2.54 -> 3.0
                play(66); sleep(0.5)  # 3.0 -> 3.5 (7th eighth of 7/8)
            self.assertAlmostEqual(beat(), 3.5, places=6)

            with section("bar2", bars=1):
                for i in range(7):
                    play(67 + i); sleep(0.5)
            self.assertAlmostEqual(beat(), 7.0, places=6)

        onsets = [round(e._onset_beat, 3) for e in s.backend.events]
        self.assertEqual(
            onsets,
            [
                0.0, 0.54, 1.0, 1.5, 2.0, 2.54, 3.0,
                3.5, 4.04, 4.5, 5.04, 5.5, 6.04, 6.5,
            ],
        )

    def test_straight_inside_groove_three_contexts_and_deterministic_audio(self):
        """Tests straight() inside groove() at start, inside mid-piece tempo_map, and inside bus(fx=...)."""
        import numpy as np
        from monochord.dsl.time import beat

        def run_three_contexts(seed: int = 4242):
            s = Session()
            set_session(s)
            use_random_seed(seed)
            use_bpm(120.0)  # 0.5s per beat

            with groove(0.62):
                # Context 1: At the start (beats 0.0 .. 2.0 at 120 BPM -> 0.0 .. 1.0s)
                play(60, synth="tri", sustain=0.05, release=0.05, amp=0.2)
                sleep(0.5)
                with straight():
                    play(62, synth="tri", sustain=0.05, release=0.05, amp=0.2)
                    sleep(0.5)
                play(64, synth="tri", sustain=0.05, release=0.05, amp=0.2)
                sleep(0.5)
                play(65, synth="tri", sustain=0.05, release=0.05, amp=0.2)
                sleep(0.5)
                self.assertAlmostEqual(beat(), 2.0, places=6)

                # Context 2: Inside a mid-piece tempo_map entered at beat 2.0 (60 BPM -> 1.0 .. 3.0s)
                with tempo_map([(0, 60.0), (4.0, 60.0)]):
                    play(67, synth="tri", sustain=0.05, release=0.05, amp=0.2)
                    sleep(0.5)
                    with straight():
                        play(69, synth="tri", sustain=0.05, release=0.05, amp=0.2)
                        sleep(0.5)
                    play(71, synth="tri", sustain=0.05, release=0.05, amp=0.2)
                    sleep(0.5)
                    play(72, synth="tri", sustain=0.05, release=0.05, amp=0.2)
                    sleep(0.5)
                    self.assertAlmostEqual(beat(), 4.0, places=6)

                    # Context 3: Inside bus(fx=...) at beat 4.0 .. 6.0 (60 BPM -> 3.0 .. 5.0s)
                    with bus("straight_in_groove", fx=fx("reverb", room=0.3, mix=0.2)):
                        play(60, synth="tri", sustain=0.05, release=0.05, amp=0.2)
                        sleep(0.5)
                        with straight():
                            play(62, synth="tri", sustain=0.05, release=0.05, amp=0.2)
                            sleep(0.5)
                        play(64, synth="tri", sustain=0.05, release=0.05, amp=0.2)
                        sleep(0.5)
                        play(65, synth="tri", sustain=0.05, release=0.05, amp=0.2)
                        sleep(0.5)
                        self.assertAlmostEqual(beat(), 6.0, places=6)

            audio = np.frombuffer(b"".join(s.backend.render_blocks()), dtype=np.int16)
            return s, audio

        s1, audio1 = run_three_contexts()
        s2, audio2 = run_three_contexts()

        self.assertGreater(audio1.shape[0], 44100 * 4)
        self.assertGreater(float(np.max(np.abs(audio1))), 100)
        np.testing.assert_array_equal(audio1, audio2)

        rel_beats = [0.0, 0.62, 1.0, 1.62]
        evs = s1.backend.events
        self.assertEqual(len(evs), 12)

        # Context 1 (at start, 120 BPM => 0.5s/beat from t=0.0s, b=0.0)
        for idx, rb in enumerate(rel_beats):
            self.assertAlmostEqual(evs[idx]._onset_beat, rb, places=6)
            self.assertAlmostEqual(evs[idx].start_time, rb * 0.5, places=6)

        # Context 2 (mid-piece tempo_map at 60 BPM => 1.0s/beat from t=1.0s, b=2.0)
        for idx, rb in enumerate(rel_beats):
            ev = evs[4 + idx]
            self.assertAlmostEqual(ev._onset_beat, 2.0 + rb, places=6)
            self.assertAlmostEqual(ev.start_time, 1.0 + rb * 1.0, places=6)

        # Context 3 (bus(fx=...) in tempo_map at 60 BPM => 1.0s/beat from t=3.0s, b=4.0)
        for idx, rb in enumerate(rel_beats):
            ev = evs[8 + idx]
            self.assertAlmostEqual(ev._onset_beat, 4.0 + rb, places=6)
            self.assertAlmostEqual(ev.start_time, 3.0 + rb * 1.0, places=6)
            self.assertEqual(ev.bus, "straight_in_groove")
            self.assertIsNotNone(ev.fx_id)

    def test_use_groove_in_thread_fork_and_section_check(self):
        """Verifies use_groove() + straight(), in_thread forked at swung offbeat, and section(bars=1) check."""
        from monochord.check import check_script
        from monochord.dsl.time import beat

        # 1. Imperative use_groove(0.62) with straight() block inside it
        s_imp = Session()
        set_session(s_imp)
        use_groove(0.62)
        play(60)
        sleep(0.5)
        with straight():
            play(62)
            sleep(0.5)
        play(64)
        sleep(0.5)
        play(65)
        sleep(0.5)
        self.assertAlmostEqual(beat(), 2.0, places=6)
        self.assertEqual(
            [round(e._onset_beat, 6) for e in s_imp.backend.events],
            [0.0, 0.62, 1.0, 1.62],
        )
        use_groove(None)

        # 2. in_thread forked on a swung offbeat (nominal=0.5, clock=0.62) inherits nominal & cycle_end
        s_thr = Session()
        set_session(s_thr)
        child_end_beats = []
        with groove(0.62):
            play(60)
            sleep(0.5)  # parent is at nom=0.5, clock=0.62

            @in_thread
            def child_swung():
                play(62)
                sleep(0.5)  # 0.62 -> 1.0
                play(64)
                sleep(0.5)  # 1.0 -> 1.62
                play(65)
                sleep(0.5)  # 1.62 -> 2.0
                child_end_beats.append(beat())

            @in_thread
            def child_straight():
                with straight():
                    play(72)
                    sleep(0.5)  # 0.62 -> 1.0
                play(74)
                sleep(0.5)  # 1.0 -> 1.62
                play(76)
                sleep(0.5)  # 1.62 -> 2.0
                child_end_beats.append(beat())

            sleep(1.5)  # parent advances 0.5 -> 2.0
        self.assertAlmostEqual(beat(), 2.0, places=6)
        self.assertEqual(child_end_beats, [2.0, 2.0])

        # 3. section(bars=1) with groove() + straight() and @in_thread passes check_script with 0 warnings
        sec_script = os.path.join(self.tmp.name, "sec_groove_straight.py")
        sec_wav = os.path.join(self.tmp.name, "sec_groove_straight.wav")
        with open(sec_script, "w") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track({sec_wav!r}, play_after=False):\n"
                "    use_groove(0.62)\n"
                "    with section('bar1', bars=1):\n"
                "        @in_thread\n"
                "        def drums():\n"
                "            for _ in range(2):\n"
                "                sample('kick'); sleep(0.5)\n"
                "                with straight():\n"
                "                    sample('snare'); sleep(0.5)\n"
                "                sample('hat_closed'); sleep(0.5)\n"
                "                sample('hat_closed'); sleep(0.5)\n"
                "        for _ in range(2):\n"
                "            play(60, release=0.1); sleep(0.5)\n"
                "            with straight():\n"
                "                play(62, release=0.1); sleep(0.5)\n"
                "            play(64, release=0.1); sleep(0.5)\n"
                "            play(65, release=0.1); sleep(0.5)\n"
                "    print('SEC_END', beat())\n"
            )
        rep = check_script(sec_script)
        self.assertTrue(rep["ok"], rep.get("errors"))
        self.assertEqual(rep["warnings"], [])
        self.assertEqual(rep["stdout"].strip(), "SEC_END 4.0")


class TestEditLocalHumanizePriority7(unittest.TestCase):
    """Priority 7.1 & 7.3: Edit-local humanize seeding, spawn-beat child seeds, sequential rand()/choose(), and rendered audio bit-identity."""

    def setUp(self):
        self.prev_session = get_session()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.inst_dir = os.path.join(self.tmp.name, "test_inst")
        os.makedirs(self.inst_dir, exist_ok=True)
        TestEnsembleHumanizationPriority3._write_test_wav(
            os.path.join(self.inst_dir, "vln_C4_p.wav"), amp_i16=8000
        )
        TestEnsembleHumanizationPriority3._write_test_wav(
            os.path.join(self.inst_dir, "vln_C4_f.wav"), amp_i16=20000
        )
        set_session(Session())

    def tearDown(self):
        use_groove(None)
        set_session(self.prev_session)

    def test_derive_humanize_seed_and_child_seed_primitives(self):
        """derive_humanize_seed and derive_child_seed round beats to 1e-6 and vary on every key component."""
        from monochord.core.groove import derive_humanize_seed
        from monochord.dsl.context import derive_child_seed

        # Sub-1e-6 floating-point noise rounds to identical seed
        s0 = derive_humanize_seed(101, "lead", 2.0, 60, 0)
        s_eps = derive_humanize_seed(101, "lead", 2.0 + 4e-7, 60.0, 0)
        self.assertEqual(s0, s_eps)

        # Varying any component produces a distinct seed
        self.assertNotEqual(s0, derive_humanize_seed(102, "lead", 2.0, 60, 0))
        self.assertNotEqual(s0, derive_humanize_seed(101, "bass", 2.0, 60, 0))
        self.assertNotEqual(s0, derive_humanize_seed(101, "lead", 2.000001, 60, 0))
        self.assertNotEqual(s0, derive_humanize_seed(101, "lead", 2.0, 62, 0))
        self.assertNotEqual(s0, derive_humanize_seed(101, "lead", 2.0, 60, 1))

        # Child seed rounds spawn_beat to 1e-6 and varies on parent_seed, name, spawn_beat
        c0 = derive_child_seed(101, "voice", 4.0)
        self.assertEqual(c0, derive_child_seed(101, "voice", 4.0 - 3e-7))
        self.assertNotEqual(c0, derive_child_seed(102, "voice", 4.0))
        self.assertNotEqual(c0, derive_child_seed(101, "other", 4.0))
        self.assertNotEqual(c0, derive_child_seed(101, "voice", 4.5))
        self.assertNotEqual(c0, derive_child_seed(101, "voice", 4.0, same_beat_index=1))

    def test_deleting_note_leaves_all_other_onsets_bit_identical(self):
        """Deleting a note or chord member leaves every other onset bit-identical across play, play_hz, sample, sample_instrument, and play_midi."""
        from monochord.core.midi import MidiNote

        def run_sequence(include_middle: bool, merge_sleeps: bool = False):
            s = Session()
            set_session(s)
            use_random_seed(2026)
            with groove(0.58, grid=0.5, jitter=0.02, humanize_amp=0.10, humanize_cents=6.0):
                # Beat 0.0
                play(["C4", "E4", "G4"] if include_middle else ["C4", "G4"], amp=0.3, release=0.2)
                play_hz(220.0, amp=0.2, release=0.2)
                sample("kick", amp=0.4)
                sample_instrument(self.inst_dir, "C4", amp=0.3, release=0.2)

                if include_middle:
                    sleep(0.5)
                    # Beat 0.5 (to be deleted)
                    play("D4", amp=0.3, release=0.2)
                    play_hz(330.0, amp=0.2, release=0.2)
                    sample("snare", amp=0.4)
                    sample_instrument(self.inst_dir, "G4", amp=0.3, release=0.2)
                    sleep(0.25)
                elif merge_sleeps:
                    sleep(0.75)
                else:
                    sleep(0.5)
                    sleep(0.25)

                # Beat 0.75 (offbeat arrival)
                play("F4", amp=0.3, release=0.2)
                play_hz(440.0, amp=0.2, release=0.2)
                sample("hat", amp=0.4)
                sample_instrument(self.inst_dir, "C4", amp=0.3, release=0.2)
                sleep(0.25)

                # Beat 1.0 (downbeat arrival)
                play("A4", amp=0.3, release=0.2)
            return s

        s_full = run_sequence(include_middle=True)
        s_del_unmerged = run_sequence(include_middle=False, merge_sleeps=False)
        s_del_merged = run_sequence(include_middle=False, merge_sleeps=True)

        def note_sig(ev):
            return (round(ev._onset_beat, 6), round(ev.start_time, 12), round(ev.freq, 9), round(ev.amp, 12))

        def smp_sig(ev):
            return (round(ev._onset_beat, 6), round(ev.start_time, 12), round(ev.rate, 9), round(ev.amp, 12))

        # Full has: C4, E4, G4, 220Hz at b=0; D4, 330Hz at b=0.5; F4, 440Hz at b=0.75; A4 at b=1.0
        # Deleted has: C4, G4, 220Hz at b=0; F4, 440Hz at b=0.75; A4 at b=1.0
        kept_full_notes = [
            s_full.backend.events[0],  # C4 @ 0
            s_full.backend.events[2],  # G4 @ 0
            s_full.backend.events[3],  # 220Hz @ 0
            s_full.backend.events[6],  # F4 @ 0.75
            s_full.backend.events[7],  # 440Hz @ 0.75
            s_full.backend.events[8],  # A4 @ 1.0
        ]
        self.assertEqual([note_sig(e) for e in kept_full_notes], [note_sig(e) for e in s_del_unmerged.backend.events])
        self.assertEqual([note_sig(e) for e in kept_full_notes], [note_sig(e) for e in s_del_merged.backend.events])

        kept_full_samples = [
            s_full.backend.sample_events[0],  # kick @ 0
            s_full.backend.sample_events[1],  # inst C4 @ 0
            s_full.backend.sample_events[4],  # hat @ 0.75
            s_full.backend.sample_events[5],  # inst C4 @ 0.75
        ]
        self.assertEqual([smp_sig(e) for e in kept_full_samples], [smp_sig(e) for e in s_del_unmerged.backend.sample_events])
        self.assertEqual([smp_sig(e) for e in kept_full_samples], [smp_sig(e) for e in s_del_merged.backend.sample_events])

        # Also verify play_midi edit-locality when a middle note is removed
        notes_full = [
            MidiNote(note=60, start_beat=0.0, duration_beats=0.5, start_time=0.0, duration=0.25, velocity=90),
            MidiNote(note=62, start_beat=0.5, duration_beats=0.5, start_time=0.25, duration=0.25, velocity=90),
            MidiNote(note=64, start_beat=1.0, duration_beats=0.5, start_time=0.5, duration=0.25, velocity=90),
        ]
        notes_del = [notes_full[0], notes_full[2]]

        s_m1 = Session()
        set_session(s_m1)
        use_random_seed(808)
        with groove(humanize_amp=0.12, humanize_cents=8.0):
            play_midi(notes_full)

        s_m2 = Session()
        set_session(s_m2)
        use_random_seed(808)
        with groove(humanize_amp=0.12, humanize_cents=8.0):
            play_midi(notes_del)

        self.assertEqual(
            [note_sig(s_m1.backend.events[0]), note_sig(s_m1.backend.events[2])],
            [note_sig(s_m2.backend.events[0]), note_sig(s_m2.backend.events[1])],
        )

    def test_adding_or_removing_thread_leaves_other_threads_bit_identical(self):
        """Spawning or removing a helper thread at another beat leaves other threads' RNG and humanization bit-identical."""
        from monochord.dsl.api import choose, rand

        def run_with_threads(spawn_extra_early: bool):
            s = Session()
            set_session(s)
            use_random_seed(5150)
            thread_draws = {}

            with groove(jitter=0.02, humanize_amp=0.08, humanize_cents=5.0):
                @in_thread(name="voice_b0")
                def v0():
                    thread_draws["v0"] = (rand(), choose([10, 20, 30, 40]))
                    play("C4", amp=0.3, release=0.2)

                sleep(1.0)
                if spawn_extra_early:
                    @in_thread
                    def extra_helper():
                        _ = [rand() for _ in range(5)]
                        play("D4", amp=0.3, release=0.2)

                sleep(1.0)
                @in_thread
                def per_note_helper():
                    thread_draws["b2"] = (rand(), choose(["a", "b", "c", "d"]))
                    play("E4", amp=0.3, release=0.2)
                    sleep(0.5)
                    play("G4", amp=0.3, release=0.2)

            return s, thread_draws

        s_base, draws_base = run_with_threads(spawn_extra_early=False)
        s_extra, draws_extra = run_with_threads(spawn_extra_early=True)

        self.assertEqual(draws_base["v0"], draws_extra["v0"])
        self.assertEqual(draws_base["b2"], draws_extra["b2"])

        def ev_by_source(sess, src):
            return [
                (round(e.start_time, 12), round(e.freq, 9), round(e.amp, 12))
                for e in sess.backend.events
                if e.source == src
            ]

        self.assertEqual(ev_by_source(s_base, "voice_b0"), ev_by_source(s_extra, "voice_b0"))
        self.assertEqual(ev_by_source(s_base, "per_note_helper"), ev_by_source(s_extra, "per_note_helper"))

    def test_rand_and_choose_stay_on_sequential_stream_unaffected_by_humanize(self):
        """User calls to rand()/rrand()/choose() stay on the sequential stream regardless of humanize draws."""
        from monochord.dsl.api import choose, rand, rrand

        def collect_draws(with_humanize: bool):
            s = Session()
            set_session(s)
            use_random_seed(9001)
            draws = []
            if with_humanize:
                with groove(0.60, jitter=0.025, humanize_amp=0.15, humanize_cents=12.0):
                    draws.append(rand())
                    play(["C4", "E4", "G4"], release=0.1)
                    draws.append(choose(["x", "y", "z", "w"]))
                    sleep(0.5)
                    sample(["kick", "hat"])
                    draws.append(rrand(10.0, 20.0))
                    sleep(0.5)
                    play_hz(440.0, release=0.1)
                    draws.append(rand())
            else:
                draws.append(rand())
                draws.append(choose(["x", "y", "z", "w"]))
                draws.append(rrand(10.0, 20.0))
                draws.append(rand())
            return draws

        self.assertEqual(collect_draws(with_humanize=True), collect_draws(with_humanize=False))

    def test_stochastic_synth_excitation_is_edit_local_across_threads_and_notes(self):
        """Deleting a note in an earlier thread leaves pluck/piano/formant-noise PCM audio bit-identical in other threads and outside the edited window."""
        import numpy as np

        def render_piece(include_extra_note_in_first_thread: bool):
            s = Session()
            set_session(s)
            use_random_seed(4242)
            use_bpm(120)
            with groove(0.58, jitter=0.015, humanize_amp=0.08, humanize_cents=5.0):
                @in_thread(name="fluid_piano")
                def piano_part():
                    sleep(2.0)  # 1.0s into the piece
                    if include_extra_note_in_first_thread:
                        play("C4", synth="piano", amp=0.25, sustain=0.1, release=0.1)

                @in_thread(name="strings_grit")
                def strings_part():
                    # Plays at beat 0.0 (0.0s .. 0.4s), well before fluid_piano's edit at beat 2.0 (1.0s)
                    play("A3", synth="pluck", amp=0.25, release=0.25)
                    play("A3", synth="formant", vowel="o", noise=0.14, amp=0.2, sustain=0.1, release=0.15)
                    sleep(3.0)
                    # Plays at beat 3.0 (1.5s .. 1.9s), after fluid_piano's edit at beat 2.0 has decayed
                    play("E4", synth="pluck", amp=0.25, release=0.25)

            return np.frombuffer(s.backend.render_pcm(), dtype=np.int16).reshape(-1, 2)

        arr_with = render_piece(True)
        arr_without = render_piece(False)
        sr = 44100
        # Window 0.0s..0.8s (before the edited note at 1.0s) must be bit-identical
        np.testing.assert_array_equal(arr_with[: int(0.8 * sr)], arr_without[: int(0.8 * sr)])
        # Window 1.45s..end (after the edited note at 1.0s..1.25s has finished) must be bit-identical
        np.testing.assert_array_equal(arr_with[int(1.45 * sr) :], arr_without[int(1.45 * sr) :])

    def test_deleting_middle_note_or_chord_note_leaves_rendered_audio_bit_identical(self):
        """Priority 7.3: Deleting a middle note (merged or unmerged sleep) or a chord member leaves rendered PCM bit-identical before and after that note's window."""
        import numpy as np

        sr = 44100

        def render_multi_bar(
            include_middle_note: bool = True,
            merge_sleeps: bool = True,
            include_middle_chord_member: bool = True,
        ) -> np.ndarray:
            s = Session()
            set_session(s)
            use_random_seed(2026)
            use_bpm(120)  # 1 beat = 0.5s; 2 bars (8 beats) = 4.0s
            with groove(0.58, grid=0.5, jitter=0.015, humanize_amp=0.10, humanize_cents=6.0):
                # Bar 1, beats 0.0, 0.5, 1.0 (0.0s .. 0.65s)
                for n in ("C4", "D4", "E4"):
                    play(n, synth="piano", amp=0.22, sustain=0.06, release=0.06)
                    sample("hat_closed", amp=0.15)
                    sleep(0.5)

                # Beat 1.5 (0.79s): note right before the deleted beat-2.0 note
                play("G4", synth="piano", amp=0.22, sustain=0.06, release=0.06)
                sample("hat_closed", amp=0.15)

                # Beat 2.0 (1.0s): target of middle-note deletion or chord-member deletion
                if include_middle_note:
                    sleep(0.5)
                    chord_notes = ["C4", "E4", "G4"] if include_middle_chord_member else ["C4", "G4"]
                    play(chord_notes, synth="pluck", amp=0.22, sustain=0.06, release=0.06)
                    play_hz(330.0, amp=0.15, sustain=0.06, release=0.06)
                    sample_instrument(self.inst_dir, "C4", amp=0.22, sustain=0.06, release=0.06)
                    sleep(0.5)
                elif merge_sleeps:
                    # Merged sleep across the deleted beat-2.0 note (1.5 -> 2.5 in one step)
                    sleep(1.0)
                else:
                    # Unmerged sleeps across the deleted beat-2.0 note (1.5 -> 2.0 -> 2.5)
                    sleep(0.5)
                    sleep(0.5)

                # Beat 2.5 (1.29s)
                play("A4", synth="piano", amp=0.22, sustain=0.06, release=0.06)
                sleep(0.5)

                # Rest of Bar 1 (beats 3.0, 3.5) and Bar 2 (beats 4.0 .. 7.5)
                for n in ("B4", "C5", "G4", "F4", "E4", "D4", "C4", "G3"):
                    play(n, synth="pluck", amp=0.22, sustain=0.06, release=0.06)
                    play_hz(220.0, amp=0.12, sustain=0.06, release=0.06)
                    sample("kick", amp=0.18)
                    sleep(0.5)

            return np.frombuffer(s.backend.render_pcm(), dtype=np.int16).reshape(-1, 2)

        arr_full = render_multi_bar(include_middle_note=True, include_middle_chord_member=True)
        arr_del_merged = render_multi_bar(include_middle_note=False, merge_sleeps=True)
        arr_del_unmerged = render_multi_bar(include_middle_note=False, merge_sleeps=False)
        arr_chord_del = render_multi_bar(include_middle_note=True, include_middle_chord_member=False)

        self.assertEqual(arr_full.shape, arr_del_merged.shape)
        self.assertEqual(arr_full.shape, arr_del_unmerged.shape)
        self.assertEqual(arr_full.shape, arr_chord_del.shape)

        # Beat 2.0 is at 1.0s; with jitter=0.015 (0.0075s) and sustain+release=0.12 beats (0.06s) + sample_instrument release,
        # the beat 2.0 event is strictly inside [0.96s, 1.22s], and beat 2.5 starts around (2.58 - 0.015)*0.5 = 1.2825s.
        pre_end = int(0.95 * sr)
        win_start = int(0.98 * sr)
        win_end = int(1.12 * sr)
        post_start = int(1.25 * sr)

        # 1. Deleting the middle note at beat 2.0 (both merged and unmerged sleep)
        np.testing.assert_array_equal(arr_full[:pre_end], arr_del_merged[:pre_end])
        np.testing.assert_array_equal(arr_full[:pre_end], arr_del_unmerged[:pre_end])
        self.assertFalse(np.array_equal(arr_full[win_start:win_end], arr_del_merged[win_start:win_end]))
        np.testing.assert_array_equal(arr_full[post_start:], arr_del_merged[post_start:])
        np.testing.assert_array_equal(arr_full[post_start:], arr_del_unmerged[post_start:])

        # 2. Deleting one note ("E4") from the chord at beat 2.0
        np.testing.assert_array_equal(arr_full[:pre_end], arr_chord_del[:pre_end])
        self.assertFalse(np.array_equal(arr_full[win_start:win_end], arr_chord_del[win_start:win_end]))
        np.testing.assert_array_equal(arr_full[post_start:], arr_chord_del[post_start:])

    def test_adding_or_removing_thread_and_per_note_helpers_leaves_other_thread_stems_bit_identical(self):
        """Priority 7.3: Adding/removing a thread or a per-note @in_thread helper leaves every other thread's stem WAV/PCM bit-identical."""
        import numpy as np
        from monochord.dsl.api import choose, rand

        sr = 44100

        def render_with_stems(tag: str, include_extra_thread: bool, include_middle_helper: bool):
            s = Session()
            set_session(s)
            use_random_seed(5150)
            use_bpm(120)  # 1 beat = 0.5s

            with groove(0.58, grid=0.5, jitter=0.015, humanize_amp=0.08, humanize_cents=5.0):
                # Thread 1: defined first, runs across beats 0..4
                @in_thread(name="bass_drone")
                def bass_part():
                    for p in ("C2", "G2", "A2", "F2"):
                        amp_jitter = 0.20 + 0.05 * rand()
                        synth_name = choose(["pluck", "piano"])
                        play(p, synth=synth_name, amp=amp_jitter, sustain=0.1, release=0.1)
                        sleep(1.0)

                # Optional Thread 2: defined between bass_drone and strings_grit at beat 0
                if include_extra_thread:
                    @in_thread(name="extra_counterline")
                    def extra_part():
                        for _ in range(3):
                            _ = [rand(), choose([1, 2, 3, 4])]
                            play("D4", synth="piano", amp=0.18, sustain=0.08, release=0.08)
                            sleep(1.0)

                # Thread 3: defined after extra_counterline at beat 0, runs across beats 0..4
                @in_thread(name="strings_grit")
                def strings_part():
                    for p in ("E3", "B3", "C4", "G3"):
                        vowel = choose(["a", "o", "e"])
                        play(p, synth="formant", vowel=vowel, noise=0.12, amp=0.18 + 0.03 * rand(), sustain=0.1, release=0.1)
                        sample_instrument(self.inst_dir, "C4", amp=0.18, sustain=0.08, release=0.08)
                        sleep(1.0)

                # Per-note @in_thread helper pattern
                def spawn_bell(note_name: str):
                    @in_thread
                    def _bell_note():
                        detune = (rand() - 0.5) * 0.02
                        play(note_name, synth="piano", amp=0.20 + detune, sustain=0.06, release=0.06)

                # Beat 0.0 helper note
                spawn_bell("G4")
                sleep(1.0)

                # Beat 1.0 (0.5s): optional per-note helper thread
                if include_middle_helper:
                    spawn_bell("A4")
                sleep(0.5)

                # Beat 1.5 (0.79s): Thread 4 spawned later in musical time than the optional helper
                @in_thread(name="high_arch")
                def high_part():
                    for p in ("C5", "E5", "G5"):
                        _ = choose(["x", "y", "z"])
                        play(p, synth="pluck", amp=0.18 + 0.04 * rand(), sustain=0.08, release=0.08)
                        sample("hat_closed", amp=0.12)
                        sleep(0.5)

                sleep(0.5)
                # Beat 2.0 (1.0s): later per-note helper thread
                spawn_bell("B4")
                sleep(2.0)

            master_wav = os.path.join(self.tmp.name, f"master_{tag}.wav")
            stem_names = ("bass_drone", "strings_grit", "high_arch", "_bell_note")
            stem_targets = {
                name: os.path.join(self.tmp.name, f"stem_{tag}_{name}.wav")
                for name in stem_names
            }
            s.backend.render_wav(master_wav, stem_targets=stem_targets)
            return master_wav, stem_targets

        _, stems_base = render_with_stems("base", include_extra_thread=False, include_middle_helper=False)
        _, stems_both = render_with_stems("both", include_extra_thread=True, include_middle_helper=True)

        # Every other thread's stem WAV and PCM must be 100% byte-identical across the entire piece
        for kept_stem in ("bass_drone", "strings_grit", "high_arch"):
            with open(stems_base[kept_stem], "rb") as f1, open(stems_both[kept_stem], "rb") as f2:
                bytes_base = f1.read()
                bytes_both = f2.read()
            self.assertEqual(
                bytes_base,
                bytes_both,
                msg=f"Stem WAV for {kept_stem!r} changed when adding another thread / per-note helper",
            )

        # For the per-note helper stem ("_bell_note"), audio before beat 1.0 (0.0s..0.45s) and
        # after the beat-1.0 note decays (0.70s..end, including the beat-2.0 helper note at 1.0s) must be bit-identical
        import wave

        def read_wav_i16(path: str) -> np.ndarray:
            with wave.open(path, "rb") as wf:
                return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).reshape(-1, 2)

        bell_base = read_wav_i16(stems_base["_bell_note"])
        bell_both = read_wav_i16(stems_both["_bell_note"])
        self.assertEqual(bell_base.shape, bell_both.shape)
        np.testing.assert_array_equal(bell_base[: int(0.45 * sr)], bell_both[: int(0.45 * sr)])
        self.assertFalse(np.array_equal(bell_base[int(0.49 * sr) : int(0.62 * sr)], bell_both[int(0.49 * sr) : int(0.62 * sr)]))
        np.testing.assert_array_equal(bell_base[int(0.70 * sr) :], bell_both[int(0.70 * sr) :])

    def test_same_seed_gives_byte_identical_wav_and_different_seed_differs(self):
        """Priority 7.3: Same seed produces byte-identical WAV output; different seed produces distinct output."""
        from monochord.dsl.api import choose, rand

        def render_seeded_wav(name: str, seed_val: int) -> str:
            wav_path = os.path.join(self.tmp.name, name)
            with run_track(wav_path, play_after=False):
                use_random_seed(seed_val)
                use_bpm(120)
                with groove(0.60, grid=0.5, jitter=0.02, humanize_amp=0.10, humanize_cents=8.0):
                    @in_thread
                    def voice():
                        play(["C4", "E4", "G4"], synth="piano", amp=0.2 + 0.05 * rand(), sustain=0.08, release=0.08)
                        sleep(0.5)
                        play(choose(["D4", "F4", "A4"]), synth="pluck", amp=0.22, sustain=0.08, release=0.08)

                    @in_thread
                    def voice():  # intentionally same function name at same beat to exercise same_beat_index
                        play_hz(220.0, amp=0.15, sustain=0.08, release=0.08)
                        sample("kick", amp=0.25)
                        sample_instrument(self.inst_dir, "C4", amp=0.2, sustain=0.08, release=0.08)

                    sleep(1.5)
            return wav_path

        wav1 = render_seeded_wav("seed_2026_a.wav", 2026)
        wav2 = render_seeded_wav("seed_2026_b.wav", 2026)
        wav3 = render_seeded_wav("seed_2027.wav", 2027)

        with open(wav1, "rb") as f1, open(wav2, "rb") as f2, open(wav3, "rb") as f3:
            b1, b2, b3 = f1.read(), f2.read(), f3.read()

        self.assertEqual(b1, b2)
        self.assertNotEqual(b1, b3)

    def test_edit_local_humanize_three_contexts_start_tempo_map_and_bus_fx(self):
        """Priority 7.3 (AGENTS.md 3 contexts): Edit-local humanize onset & audio bit-identity at start, inside mid-piece tempo_map, and inside bus(fx=...)."""
        import numpy as np

        sr = 44100

        def run_three_contexts(include_middle_notes: bool):
            s = Session()
            set_session(s)
            use_random_seed(7777)
            use_bpm(120.0)  # 0.5s/beat for beats 0.0 .. 2.0 (0.0s .. 1.0s)

            with groove(0.58, grid=0.5, jitter=0.015, humanize_amp=0.10, humanize_cents=6.0):
                # Context 1: At the start of the piece (beats 0.0 .. 2.0 -> 0.0s .. 1.0s)
                play(["C4", "E4"], synth="piano", amp=0.22, sustain=0.06, release=0.06)
                sample("kick", amp=0.20)
                if include_middle_notes:
                    sleep(1.0)
                    # Beat 1.0 (0.5s): middle note to delete in Context 1
                    play("D4", synth="pluck", amp=0.25, sustain=0.06, release=0.06)
                    sleep(0.5)
                else:
                    sleep(1.5)
                # Beat 1.5 (0.79s): kept note after deletion in Context 1
                play("G4", synth="piano", amp=0.22, sustain=0.06, release=0.06)
                sleep(0.5)

                # Context 2: Inside a tempo_map entered mid-piece at beat 2.0 (60 BPM -> 1.0s/beat, beats 2.0 .. 4.0 -> 1.0s .. 3.0s)
                with tempo_map([(0, 60.0), (4.0, 60.0)]):
                    play(["A3", "C4"], synth="pluck", amp=0.22, sustain=0.05, release=0.05)
                    sample_instrument(self.inst_dir, "C4", amp=0.20, sustain=0.05, release=0.05)
                    if include_middle_notes:
                        sleep(0.5)
                        # Beat 2.5 (1.58s): middle note to delete in Context 2
                        play("B3", synth="piano", amp=0.25, sustain=0.05, release=0.05)
                        sleep(0.5)
                    else:
                        sleep(1.0)
                    # Beat 3.0 (2.0s): kept note after deletion in Context 2
                    play("E4", synth="pluck", amp=0.22, sustain=0.05, release=0.05)
                    sleep(1.0)

                    # Context 3: Inside bus(fx=...) at beats 4.0 .. 6.0 (60 BPM -> 3.0s .. 5.0s)
                    with bus("ens_fx", fx=fx("slicer", phase=0.25, wave="sine", mix=0.4)):
                        play(["F4", "A4"], synth="piano", amp=0.22, sustain=0.05, release=0.05)
                        sample("hat_closed", amp=0.18)
                        if include_middle_notes:
                            sleep(0.5)
                            # Beat 4.5 (3.58s): middle note to delete in Context 3
                            play("G4", synth="pluck", amp=0.25, sustain=0.05, release=0.05)
                            sleep(0.5)
                        else:
                            sleep(1.0)
                        # Beat 5.0 (4.0s): kept note after deletion in Context 3
                        play("C5", synth="piano", amp=0.22, sustain=0.05, release=0.05)
                        sleep(1.0)

            pcm = np.frombuffer(s.backend.render_pcm(), dtype=np.int16).reshape(-1, 2)
            return s, pcm

        s_full, pcm_full = run_three_contexts(include_middle_notes=True)
        s_del, pcm_del = run_three_contexts(include_middle_notes=False)

        def ev_sig(e):
            return (round(e._onset_beat, 6), round(e.start_time, 12), round(e.freq, 9), round(e.amp, 12), e.bus)

        # Kept events in s_full: indices 0,1 (b=0.0), 3 (b=1.5), 4,5 (b=2.0), 7 (b=3.0), 8,9 (b=4.0), 11 (b=5.0)
        kept_full = [s_full.backend.events[i] for i in (0, 1, 3, 4, 5, 7, 8, 9, 11)]
        self.assertEqual([ev_sig(e) for e in kept_full], [ev_sig(e) for e in s_del.backend.events])

        # Verify audio bit-identity in all 3 contexts before and after each deleted middle note:
        self.assertEqual(pcm_full.shape, pcm_del.shape)
        # Context 1: kept b=0.0 (0.0s..0.45s), deleted b=1.0 (0.49s..0.58s), kept b=1.5 (0.72s..0.95s)
        np.testing.assert_array_equal(pcm_full[: int(0.45 * sr)], pcm_del[: int(0.45 * sr)])
        self.assertFalse(np.array_equal(pcm_full[int(0.49 * sr) : int(0.58 * sr)], pcm_del[int(0.49 * sr) : int(0.58 * sr)]))
        np.testing.assert_array_equal(pcm_full[int(0.72 * sr) : int(0.95 * sr)], pcm_del[int(0.72 * sr) : int(0.95 * sr)])

        # Context 2 (mid-piece tempo_map): kept b=2.0 (1.0s..1.45s), deleted b=2.5 (1.56s..1.72s), kept b=3.0 (1.90s..2.85s)
        np.testing.assert_array_equal(pcm_full[int(1.00 * sr) : int(1.45 * sr)], pcm_del[int(1.00 * sr) : int(1.45 * sr)])
        self.assertFalse(np.array_equal(pcm_full[int(1.56 * sr) : int(1.72 * sr)], pcm_del[int(1.56 * sr) : int(1.72 * sr)]))
        np.testing.assert_array_equal(pcm_full[int(1.90 * sr) : int(2.85 * sr)], pcm_del[int(1.90 * sr) : int(2.85 * sr)])

        # Context 3 (bus(fx=...)): kept b=4.0 (3.0s..3.45s), deleted b=4.5 (3.56s..3.72s), kept b=5.0 (3.90s..end)
        np.testing.assert_array_equal(pcm_full[int(3.00 * sr) : int(3.45 * sr)], pcm_del[int(3.00 * sr) : int(3.45 * sr)])
        self.assertFalse(np.array_equal(pcm_full[int(3.56 * sr) : int(3.72 * sr)], pcm_del[int(3.56 * sr) : int(3.72 * sr)]))
        np.testing.assert_array_equal(pcm_full[int(3.90 * sr) :], pcm_del[int(3.90 * sr) :])


if __name__ == "__main__":
    unittest.main()
