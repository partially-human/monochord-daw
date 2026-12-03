"""Unit tests for DynamicEnvelope, crescendo/decrescendo DSL, Voice articulation, and section tolerance."""

import unittest
from monochord.core.dynamics import DynamicEnvelope, crescendo, decrescendo
from monochord.dsl.api import (
    run_track,
    sleep,
    play,
    Voice,
    in_thread,
    section,
    use_bpm,
    use_dynamics,
    dynamics,
    get_current_dynamics,
    get_current_clock,
    get_session,
    ARTICULATION_MAP,
    sample,
    bus,
    fx,
    tempo_map,
)


class TestDynamicsAndArticulation(unittest.TestCase):
    def test_dynamic_envelope_curves(self):
        # Validation
        with self.assertRaises(ValueError):
            DynamicEnvelope([])
        with self.assertRaises(ValueError):
            DynamicEnvelope([(-1.0, 0.5)])
        with self.assertRaises(ValueError):
            DynamicEnvelope([(0.0, -0.5)])
        with self.assertRaises(ValueError):
            DynamicEnvelope([(0.0, 0.5)], curve="invalid")

        # Linear curve: 0.1 at beat 0 to 0.5 at beat 4
        env_linear = DynamicEnvelope([(0.0, 0.1), (4.0, 0.5)], curve="linear")
        self.assertAlmostEqual(env_linear.amp_at(-1.0), 0.1)
        self.assertAlmostEqual(env_linear.amp_at(0.0), 0.1)
        self.assertAlmostEqual(env_linear.amp_at(2.0), 0.3)
        self.assertAlmostEqual(env_linear.amp_at(4.0), 0.5)
        self.assertAlmostEqual(env_linear.amp_at(5.0), 0.5)

        # Cosine curve
        env_cos = DynamicEnvelope([(0.0, 0.2), (10.0, 0.8)], curve="cosine")
        self.assertAlmostEqual(env_cos.amp_at(5.0), 0.5)

        # Step curve
        env_step = DynamicEnvelope([(0.0, 0.2), (10.0, 0.8)], curve="step")
        self.assertAlmostEqual(env_step.amp_at(5.0), 0.2)
        self.assertAlmostEqual(env_step.amp_at(10.0), 0.8)

    def test_crescendo_decrescendo_dsl(self):
        with run_track(None, play_after=False):
            use_bpm(60)
            self.assertIsNone(get_current_dynamics())

            # Swell from 0.15 to 0.35 over 4 beats
            with crescendo(0.15, 0.35, beats=4, curve="linear"):
                dyn = get_current_dynamics()
                self.assertIsNotNone(dyn)
                self.assertAlmostEqual(dyn.amp_at(0.0), 0.15)
                self.assertAlmostEqual(dyn.amp_at(2.0), 0.25)
                self.assertAlmostEqual(dyn.amp_at(4.0), 0.35)

                # Note with no amp specified uses dynamic envelope
                play("C4", sustain=0.5, release=0.5)
                sleep(2.0)
                # Next note at beat 2 should sound at ~0.25 * default_amp
                play("E4", sustain=0.5, release=0.5)

            # Restored to None after block
            self.assertIsNone(get_current_dynamics())

            # Check that scheduled note amplitudes reflect the dynamic curve
            events = get_session().backend.events
            self.assertEqual(len(events), 2)
            self.assertAlmostEqual(events[0].amp, 0.15, places=5)
            self.assertAlmostEqual(events[1].amp, 0.25, places=5)

    def test_voice_attack_and_envelope_shaping(self):
        with run_track(None, play_after=False):
            use_bpm(60)
            v = Voice("flute", synth="sine", amp=0.4, attack=0.05)
            self.assertEqual(v.attack, 0.05)

            # Play 1-beat note with legato=0.8
            # total_sounding = 1.0 * 0.8 = 0.8 beats
            # sus = max(0.0, 0.8 - 0.05) = 0.75 beats
            # rel = max(0.0, 1.0 - (0.05 + 0.75)) = 0.2 beats
            # Total envelope duration = 0.05 + 0.75 + 0.2 = 1.0 beat (1.0 second at 60 BPM)
            v.play("A4", dur=1.0, legato=0.8)

            events = get_session().backend.events
            self.assertEqual(len(events), 1)
            ev = events[0]
            self.assertAlmostEqual(ev.attack, 0.05, places=5)
            self.assertAlmostEqual(ev.sustain, 0.75, places=5)
            self.assertAlmostEqual(ev.release, 0.2, places=5)
            self.assertAlmostEqual(ev.attack + ev.sustain + ev.release, 1.0, places=5)

    def test_voice_per_note_attack_override(self):
        with run_track(None, play_after=False):
            use_bpm(60)
            v = Voice("strings", synth="saw", amp=0.5, attack=0.02)
            # Per-note override with 0.10 attack
            v.play("C4", dur=2.0, legato=0.9, attack=0.10)

            events = get_session().backend.events
            self.assertEqual(len(events), 1)
            ev = events[0]
            # total_sounding = 2.0 * 0.9 = 1.8s
            # sus = 1.8 - 0.10 = 1.70s
            # rel = 2.0 - (0.10 + 1.70) = 0.20s
            self.assertAlmostEqual(ev.attack, 0.10, places=5)
            self.assertAlmostEqual(ev.sustain, 1.70, places=5)
            self.assertAlmostEqual(ev.release, 0.20, places=5)

    def test_voice_play_line_flexible_tuples(self):
        with run_track(None, play_after=False):
            use_bpm(60)
            v = Voice("lead", synth="sine", amp=0.4)

            # Test 1, 2, 3, and 4 element tuples, plus rests
            v.play_line([
                "C4",                             # 1 item: 1 beat, normal legato (0.9)
                ("D4", 2.0),                      # 2 items: 2 beats, normal legato (0.9)
                ("E4", 1.0, 0.5),                 # 3 items with float legato
                ("F4", 1.0, "staccato"),          # 3 items with string articulation
                ("G4", 1.0, "accent", 1.25),      # 4 items with articulation + amp weight
                ("r", 1.0),                       # rest
            ])

            events = get_session().backend.events
            self.assertEqual(len(events), 5)

            # C4: 1.0 dur, legato 0.9 -> sus 0.9, rel 0.1
            self.assertAlmostEqual(events[0].sustain, 0.9, places=5)
            self.assertAlmostEqual(events[0].release, 0.1, places=5)

            # D4: 2.0 dur, legato 0.9 -> sus 1.8, rel 0.2
            self.assertAlmostEqual(events[1].sustain, 1.8, places=5)
            self.assertAlmostEqual(events[1].release, 0.2, places=5)

            # E4: 1.0 dur, legato 0.5 -> sus 0.5, rel 0.5
            self.assertAlmostEqual(events[2].sustain, 0.5, places=5)
            self.assertAlmostEqual(events[2].release, 0.5, places=5)

            # F4: staccato -> legato 0.5, weight 1.0
            stacc_legato, _ = ARTICULATION_MAP["staccato"]
            self.assertAlmostEqual(events[3].sustain, 1.0 * stacc_legato, places=5)

            # G4: accent -> legato 0.9, weight 1.25, amp_weight 1.25 -> total weight 1.25 * 1.25 = 1.5625
            acc_legato, acc_weight = ARTICULATION_MAP["accent"]
            self.assertAlmostEqual(events[4].sustain, 1.0 * acc_legato, places=5)
            self.assertAlmostEqual(events[4].amp, 0.4 * acc_weight * 1.25, places=5)

            # Clock advanced by total duration: 1 + 2 + 1 + 1 + 1 + 1 = 7 beats
            self.assertAlmostEqual(get_current_clock().logical_beats, 7.0, places=5)

    def test_voice_dynamics_and_gain(self):
        with run_track(None, play_after=False):
            use_bpm(60)
            v = Voice(
                "solo",
                synth="saw",
                amp=0.2,
                gain=1.5,
                dynamics=DynamicEnvelope([(0.0, 0.2), (4.0, 0.4)], curve="linear"),
            )

            # At beat 0: v.amp 0.2 * dyn 0.2 * gain 1.5 = 0.06
            v.play("C4", dur=2.0)
            # At beat 2: v.amp 0.2 * dyn 0.3 * gain 1.5 = 0.09
            v.play("D4", dur=2.0)

            events = get_session().backend.events
            self.assertEqual(len(events), 2)
            self.assertAlmostEqual(events[0].amp, 0.06, places=5)
            self.assertAlmostEqual(events[1].amp, 0.09, places=5)

    def test_dynamics_amp_multiplication(self):
        with run_track(None, play_after=False):
            use_bpm(60)
            with crescendo(0.2, 0.8, beats=4, curve="linear"):
                # Beat 0: dyn = 0.2, no amp -> accent = 1.0 -> 1.0 * 0.2 = 0.2
                play("C4")
                sleep(1.0)
                # Beat 1: dyn = 0.35, amp = 0.5 -> 0.5 * 0.35 = 0.175
                play("D4", amp=0.5)
                sleep(1.0)
                # Beat 2: dyn = 0.5, amp = 1.5 -> 1.5 * 0.5 = 0.75
                play("E4", amp=1.5)
                sleep(1.0)
                # Beat 3: dyn = 0.65, dynamics=False -> amp = 0.4 directly
                play("F4", amp=0.4, dynamics=False)
                sleep(1.0)

            events = get_session().backend.events
            self.assertEqual(len(events), 4)
            self.assertAlmostEqual(events[0].amp, 0.2, places=5)
            self.assertAlmostEqual(events[1].amp, 0.175, places=5)
            self.assertAlmostEqual(events[2].amp, 0.75, places=5)
            self.assertAlmostEqual(events[3].amp, 0.4, places=5)

    def test_voice_in_ambient_crescendo(self):
        with run_track(None, play_after=False):
            use_bpm(60)
            v = Voice("solo", synth="saw", amp=0.4, gain=1.2)
            with crescendo(0.2, 0.8, beats=4, curve="linear"):
                # Beat 0: dyn = 0.2, v.amp = 0.4 -> 0.4 * 0.2 * 1.2 = 0.096
                v.play("C4", dur=1.0)
                # Beat 1: dyn = 0.35, explicit amp = 1.5 -> 1.5 * 0.35 * 1.2 = 0.63
                v.play("D4", dur=1.0, amp=1.5)
                # Beat 2: dyn = 0.5, dynamics=False -> explicit amp = 0.5 -> 0.5 * 1.2 = 0.6
                v.play("E4", dur=1.0, amp=0.5, dynamics=False)
                # Beat 3: dyn = 0.65, dynamics=False, no amp -> v.amp 0.4 * 1.2 = 0.48
                v.play("F4", dur=1.0, dynamics=False)

            events = get_session().backend.events
            self.assertEqual(len(events), 4)
            self.assertAlmostEqual(events[0].amp, 0.096, places=5)
            self.assertAlmostEqual(events[1].amp, 0.63, places=5)
            self.assertAlmostEqual(events[2].amp, 0.6, places=5)
            self.assertAlmostEqual(events[3].amp, 0.48, places=5)

    def test_sample_dynamics_multiplication(self):
        with run_track(None, play_after=False):
            use_bpm(60)
            with crescendo(0.2, 0.8, beats=4, curve="linear"):
                # Beat 0: dyn = 0.2, sample without explicit amp -> default accent = 1.0 -> 0.2
                sample("kick")
                sleep(1.0)
                # Beat 1: dyn = 0.35, sample with amp = 0.5 -> 0.5 * 0.35 = 0.175
                sample("snare", amp=0.5)
                sleep(1.0)
                # Beat 2: dyn = 0.5, sample with amp = 1.5 -> 1.5 * 0.5 = 0.75
                sample("clap", amp=1.5)
                sleep(1.0)
                # Beat 3: dyn = 0.65, dynamics=False -> amp = 0.4 directly
                sample("kick", amp=0.4, dynamics=False)
                sleep(1.0)

            sample_events = get_session().backend.sample_events
            self.assertEqual(len(sample_events), 4)
            self.assertAlmostEqual(sample_events[0].amp, 0.2, places=5)
            self.assertAlmostEqual(sample_events[1].amp, 0.175, places=5)
            self.assertAlmostEqual(sample_events[2].amp, 0.75, places=5)
            self.assertAlmostEqual(sample_events[3].amp, 0.4, places=5)

    def test_section_auto_advance_and_tolerance(self):
        with run_track(None, play_after=False):
            use_bpm(120)

            # section with empty body (pass) automatically advances to end
            with section("intro", beats=8):
                pass
            self.assertAlmostEqual(get_current_clock().logical_beats, 8.0, places=6)

            # section with tiny float deviation (within 1e-6) succeeds
            with section("verse", beats=4):
                sleep(4.0 + 1e-7)
            self.assertAlmostEqual(get_current_clock().logical_beats, 12.0, places=6)

            # section exceeding tolerance (1e-5) raises ValueError
            with self.assertRaises(ValueError):
                with section("chorus", beats=4):
                    sleep(4.0 + 1e-4)

    def test_dynamics_context_and_nesting(self):
        # DynamicEnvelope should not be a context manager directly
        self.assertFalse(hasattr(DynamicEnvelope, "__enter__"))
        self.assertFalse(hasattr(DynamicEnvelope, "__exit__"))

        with run_track(None, play_after=False):
            self.assertIsNone(get_current_dynamics())
            with dynamics([(0.0, 0.2), (4.0, 0.4)]) as d1:
                self.assertIs(get_current_dynamics(), d1)
                with dynamics([(0.0, 0.5), (4.0, 0.8)]) as d2:
                    self.assertIs(get_current_dynamics(), d2)
                self.assertIs(get_current_dynamics(), d1)
            self.assertIsNone(get_current_dynamics())

            # Test using dynamics alias
            with dynamics([(0.0, 0.1), (4.0, 0.3)]) as d3:
                self.assertIs(get_current_dynamics(), d3)
            self.assertIsNone(get_current_dynamics())

    def test_dynamics_block_relative(self):
        with run_track(None, play_after=False):
            use_bpm(120)
            # 1. At track start (beat 0)
            with dynamics([(0, 0.4), (4, 0.1)], curve="linear"):
                play("C4")
                sleep(2.0)
                play("D4")
                sleep(2.0)
                play("E4")

            # 2. Mid-piece inside a tempo_map entered after sleep(8)
            sleep(8.0)
            with tempo_map([(0, 120), (4, 90)]):
                with dynamics([(0, 0.4), (4, 0.1)], curve="linear"):
                    play("C4")
                    sleep(2.0)
                    play("D4")
                    sleep(2.0)
                    play("E4")

            # 3. Inside a bus(fx=...) entered mid-piece (at beat 300)
            sleep(284.0)
            self.assertAlmostEqual(get_current_clock().logical_beats, 300.0, places=5)
            with bus("lead", fx=fx("reverb")):
                with dynamics([(0, 0.4), (4, 0.1)], curve="linear"):
                    play("C4")
                    sleep(2.0)
                    play("D4")
                    sleep(2.0)
                    play("E4")

            # 4. Voice.play and sample inside a mid-piece with dynamics(...) block
            v = Voice("solo", synth="sine", amp=1.0)
            with dynamics([(0, 0.4), (4, 0.1)], curve="linear"):
                v.play("C4", dur=2.0)
                sample("kick")
                v.play("D4", dur=2.0)
                sample("snare")

            events = get_session().backend.events
            self.assertEqual(len(events), 11)
            for offset in (0, 3, 6):
                self.assertAlmostEqual(events[offset + 0].amp, 0.4, places=5)
                self.assertAlmostEqual(events[offset + 1].amp, 0.25, places=5)
                self.assertAlmostEqual(events[offset + 2].amp, 0.1, places=5)
            # Voice events at start and mid of block
            self.assertAlmostEqual(events[9].amp, 0.4, places=5)
            self.assertAlmostEqual(events[10].amp, 0.25, places=5)

            sample_events = get_session().backend.sample_events
            self.assertEqual(len(sample_events), 2)
            self.assertAlmostEqual(sample_events[0].amp, 0.25, places=5)
            self.assertAlmostEqual(sample_events[1].amp, 0.1, places=5)
            self.assertEqual(get_session().warnings, [])

    def test_dynamics_past_breakpoints_warning(self):
        # 1. use_dynamics([(0, 0.4), (43, 0.15)]) after sleep(300)
        with run_track(None, play_after=False):
            sleep(300.0)
            use_dynamics([(0, 0.4), (43, 0.15)])
            play("C4")
            warnings = get_session().warnings
            self.assertEqual(len(warnings), 1)
            self.assertIn("dynamics envelope breakpoints", warnings[0])
            self.assertIn("in the past", warnings[0])

        # 2. Voice(..., dynamics=[(0, 0.4), (43, 0.15)]) constructed after sleep(300)
        with run_track(None, play_after=False):
            sleep(300.0)
            v = Voice("lead", synth="sine", amp=0.5, dynamics=[(0, 0.4), (43, 0.15)])
            v.play("C4", dur=1.0)
            warnings = get_session().warnings
            self.assertEqual(len(warnings), 1)
            self.assertIn("dynamics envelope breakpoints", warnings[0])

        # 3. v = Voice(..., dynamics=...) at beat 0, first played at beat 300
        with run_track(None, play_after=False):
            v = Voice("lead", synth="sine", amp=0.5, dynamics=[(0, 0.4), (43, 0.15)])
            self.assertEqual(get_session().warnings, [])
            sleep(300.0)
            v.play("C4", dur=1.0)
            warnings = get_session().warnings
            self.assertEqual(len(warnings), 1)
            self.assertIn("dynamics envelope breakpoints", warnings[0])

        # 4. Entering with dynamics([(0, 0.4), (10, 0.15)]): and sleeping past it before first note
        with run_track(None, play_after=False):
            with dynamics([(0, 0.4), (10, 0.15)]):
                sleep(20.0)
                play("C4")
            warnings = get_session().warnings
            self.assertEqual(len(warnings), 1)
            self.assertIn("dynamics envelope breakpoints", warnings[0])

    def test_dynamics_per_thread_scoping_and_recipes(self):
        with run_track(None, play_after=False):
            use_bpm(120)

            @in_thread(name="before")
            def _before():
                for _ in range(4):
                    play("C4", synth="sine", release=0.4, amp=0.5)
                    sleep(1.0)

            with crescendo(0.1, 1.0, beats=4, curve="linear"):
                @in_thread(name="inside")
                def _inside():
                    for _ in range(4):
                        play("C5", synth="sine", release=0.4, amp=0.5)
                        sleep(1.0)

                sleep(4.0)

            events = get_session().backend.events
            before_amps = [ev.amp for ev in events if ev.source == "before"]
            inside_amps = [ev.amp for ev in events if ev.source == "inside"]
            self.assertEqual(len(before_amps), 4)
            self.assertEqual(len(inside_amps), 4)
            for a in before_amps:
                self.assertAlmostEqual(a, 0.5, places=5)
            self.assertAlmostEqual(inside_amps[0], 0.5 * 0.1, places=5)
            self.assertAlmostEqual(inside_amps[-1], 0.5 * 0.775, places=5)



if __name__ == "__main__":
    unittest.main()
