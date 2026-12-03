"""Unit tests for the steps(...) step-sequencer DSL function."""

import unittest

from monochord import *
from monochord.dsl.threads import get_session
from monochord.dsl.notes import DEFAULT_ACCENTS


class TestSteps(unittest.TestCase):
    def setUp(self):
        get_session().reset()
        use_bpm(120)

    def test_sample_steps_timing(self):
        with run_track(None, play_after=False):
            steps("x..x", sample="kick", step=0.25)
            clock = get_session().clock
            self.assertAlmostEqual(clock.logical_beats, 1.0)
            events = get_session().backend.sample_events
            self.assertEqual(len(events), 2)
            # 120 bpm = 0.5s per beat; step 0 is at 0.0s, step 3 is at 0.75 beats = 0.375s
            self.assertAlmostEqual(events[0].start_time, 0.0)
            self.assertAlmostEqual(events[1].start_time, 0.375)
            self.assertIn("kick", events[0].sample_path)
            self.assertIn("kick", events[1].sample_path)

    def test_note_steps_timing(self):
        with run_track(None, play_after=False):
            steps("x.x.", note="C2", step=0.5, synth="saw")
            clock = get_session().clock
            self.assertAlmostEqual(clock.logical_beats, 2.0)
            events = get_session().backend.events
            self.assertEqual(len(events), 2)
            self.assertAlmostEqual(events[0].start_time, 0.0)
            self.assertAlmostEqual(events[1].start_time, 0.5)  # 1.0 beat = 0.5s at 120 bpm
            self.assertEqual(events[0].synth, "saw")
            self.assertEqual(events[1].synth, "saw")

    def test_accents_and_dynamics(self):
        with run_track(None, play_after=False):
            # Test accent characters: x, X, ^, *, O, o, :, and rests ., -, _, ~, 0
            steps("xX^*Oo:.-_~0", sample="kick", step=0.25, amp=0.5)
            events = get_session().backend.sample_events
            self.assertEqual(len(events), 7)
            # x -> 1.0 * 0.5 = 0.5
            self.assertAlmostEqual(events[0].amp, 0.5 * 1.0)
            # X -> 1.3 * 0.5 = 0.65
            self.assertAlmostEqual(events[1].amp, 0.5 * 1.3)
            # ^ -> 1.3 * 0.5 = 0.65
            self.assertAlmostEqual(events[2].amp, 0.5 * 1.3)
            # * -> 1.2 * 0.5 = 0.6
            self.assertAlmostEqual(events[3].amp, 0.5 * 1.2)
            # O -> 0.8 * 0.5 = 0.4
            self.assertAlmostEqual(events[4].amp, 0.5 * 0.8)
            # o -> 0.6 * 0.5 = 0.3
            self.assertAlmostEqual(events[5].amp, 0.5 * 0.6)
            # : -> 0.4 * 0.5 = 0.2
            self.assertAlmostEqual(events[6].amp, 0.5 * 0.4)

    def test_digit_dynamics(self):
        with run_track(None, play_after=False):
            steps("159", sample="snare", step=0.25)
            events = get_session().backend.sample_events
            self.assertEqual(len(events), 3)
            self.assertAlmostEqual(events[0].amp, DEFAULT_ACCENTS["1"])
            self.assertAlmostEqual(events[1].amp, DEFAULT_ACCENTS["5"])
            self.assertAlmostEqual(events[2].amp, 1.0)

    def test_custom_accents(self):
        with run_track(None, play_after=False):
            steps("!x?", sample="kick", step=0.25, accents={"!": 1.5, "?": 0.1})
            events = get_session().backend.sample_events
            self.assertEqual(len(events), 3)
            self.assertAlmostEqual(events[0].amp, 1.5)
            self.assertAlmostEqual(events[1].amp, 1.0)
            self.assertAlmostEqual(events[2].amp, 0.1)

    def test_bars_looping(self):
        with run_track(None, play_after=False):
            # 2 bars in 4/4 = 8 beats = 32 steps of 0.25
            steps("x...", sample="kick", step=0.25, bars=2)
            clock = get_session().clock
            self.assertAlmostEqual(clock.logical_beats, 8.0)
            events = get_session().backend.sample_events
            self.assertEqual(len(events), 8)

    def test_reps_looping(self):
        with run_track(None, play_after=False):
            steps("x..", sample="kick", step=0.25, reps=3)
            clock = get_session().clock
            self.assertAlmostEqual(clock.logical_beats, 2.25)
            events = get_session().backend.sample_events
            self.assertEqual(len(events), 3)

    def test_whitespace_and_pipes(self):
        with run_track(None, play_after=False):
            steps("x . . x | . . x .", sample="kick", step=0.25)
            clock = get_session().clock
            self.assertAlmostEqual(clock.logical_beats, 2.0)
            events = get_session().backend.sample_events
            self.assertEqual(len(events), 3)

    def test_ring_and_callable_sound(self):
        with run_track(None, play_after=False):
            # Sequence through notes using ring
            pitches = ring("C2", "Eb2", "G2")
            steps("x.x.x.", note=pitches, step=0.25)
            events = get_session().backend.events
            self.assertEqual(len(events), 3)
            self.assertAlmostEqual(events[0].freq, note_to_hz("C2"))
            self.assertAlmostEqual(events[1].freq, note_to_hz("Eb2"))
            self.assertAlmostEqual(events[2].freq, note_to_hz("G2"))

        get_session().reset()
        with run_track(None, play_after=False):
            # Sequence samples using ring
            drum_ring = ring("kick", "snare")
            steps("x.x.", sample=drum_ring, step=0.25)
            events = get_session().backend.sample_events
            self.assertEqual(len(events), 2)
            self.assertIn("kick", events[0].sample_path)
            self.assertIn("snare", events[1].sample_path)

    def test_polyphonic_chord_steps(self):
        with run_track(None, play_after=False):
            steps("x.", note=["C4", "E4", "G4"], step=0.5)
            events = get_session().backend.events
            self.assertEqual(len(events), 3)
            freqs = {round(e.freq, 2) for e in events}
            expected = {round(note_to_hz(n), 2) for n in ["C4", "E4", "G4"]}
            self.assertEqual(freqs, expected)

    def test_kwargs_passthrough(self):
        with run_track(None, play_after=False):
            steps("x.", note="A3", step=0.5, cutoff=80, pan=-0.5)
            events = get_session().backend.events
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0].cutoff, 80)
            self.assertAlmostEqual(events[0].pan, -0.5)

    def test_validation_errors(self):
        # Neither sample nor note
        with self.assertRaises(ValueError) as cm:
            steps("x..x")
        self.assertIn("requires either 'sample' or 'note'", str(cm.exception))

        # Both sample and note
        with self.assertRaises(ValueError) as cm:
            steps("x..x", sample="kick", note="C2")
        self.assertIn("requires either 'sample' or 'note'", str(cm.exception))

        # Unknown accent character
        with self.assertRaises(ValueError) as cm:
            steps("x?x", sample="kick")
        self.assertIn("Unknown step accent character '?'", str(cm.exception))
        self.assertIn("Valid accent characters are:", str(cm.exception))

        # Non-positive step
        with self.assertRaises(ValueError) as cm:
            steps("x", sample="kick", step=0)
        self.assertIn("step must be positive", str(cm.exception))

        # Non-positive bars
        with self.assertRaises(ValueError) as cm:
            steps("x", sample="kick", bars=-1)
        self.assertIn("bars must be positive", str(cm.exception))

        # Non-positive reps
        with self.assertRaises(ValueError) as cm:
            steps("x", sample="kick", reps=0)
        self.assertIn("reps must be positive", str(cm.exception))

        # Both bars and reps
        with self.assertRaises(ValueError) as cm:
            steps("x", sample="kick", bars=2, reps=4)
        self.assertIn("accepts either 'bars' or 'reps', not both", str(cm.exception))

        # Empty pattern
        with self.assertRaises(ValueError) as cm:
            steps("   |  | ", sample="kick")
        self.assertIn("pattern contains no steps", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
