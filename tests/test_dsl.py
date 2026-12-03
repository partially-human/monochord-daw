"""Unit tests for the DSL and the clock."""

import os
import tempfile
import unittest
import wave

from monochord import (
    chord,
    groove,
    play,
    play_hz,
    ring,
    Voice,
    run_track,
    sleep,
    use_bpm,
    use_synth,
)
from monochord.core.clock import Clock
from monochord.dsl.threads import Session, get_session, set_session
from monochord.theory import tuplet, play_tuplet
from monochord.cli import main as cli_main
from monochord.core.notes import midi_to_hz, note_to_midi


class TestClock(unittest.TestCase):

    def test_tempo_change_only_affects_future_time(self):
        clock = Clock(bpm=60)
        clock.advance_beats(2)  # 2 s
        clock.set_bpm(120)
        clock.advance_beats(2)  # 1 s
        self.assertAlmostEqual(clock.logical_seconds, 3.0)
        self.assertAlmostEqual(clock.logical_beats, 4.0)

    def test_invalid_bpm(self):
        with self.assertRaises(ValueError):
            Clock().set_bpm(0)


class TestDSL(unittest.TestCase):

    def setUp(self):
        self.session = Session()
        self.previous = set_session(self.session)

    def tearDown(self):
        set_session(self.previous)

    def events(self):
        return self.session.backend.events

    def test_play_chord_and_sleep(self):
        use_bpm(120)
        play(chord("C4", "major"))
        sleep(2)
        play("C4")
        evs = self.events()
        self.assertEqual(len(evs), 4)
        self.assertEqual({e.start_time for e in evs[:3]}, {0.0})
        self.assertAlmostEqual(evs[3].start_time, 1.0)
        self.assertAlmostEqual(evs[0].freq, midi_to_hz(60))

    def test_envelope_is_in_beats(self):
        use_bpm(60)
        play("A4", attack=1, sustain=2, release=0.5, sustain_level=0.4)
        e = self.events()[0]
        self.assertEqual((e.attack, e.sustain, e.release), (1.0, 2.0, 0.5))
        self.assertEqual(e.sustain_level, 0.4)
        self.assertAlmostEqual(e.end_time, 3.5)

    def test_bpm_change_between_notes(self):
        use_bpm(60)
        play("C4")
        sleep(1)
        use_bpm(120)
        play("C4")
        sleep(1)
        play("C4")
        starts = [e.start_time for e in self.events()]
        self.assertEqual(starts, [0.0, 1.0, 1.5])

    def test_synth_selection_and_validation(self):
        use_synth(":Prophet")
        play("C4")
        self.assertEqual(self.events()[0].synth, "dsaw")
        with self.assertRaises(ValueError):
            use_synth("kazoo")

    def test_unknown_parameter_is_rejected(self):
        with self.assertRaises(TypeError):
            play("C4", reverb=0.5)

    def test_per_synth_parameter_validation_and_close_match(self):
        # Synth-specific parameters for other synths must be rejected and list real valid parameters
        with self.assertRaises(TypeError) as ctx:
            play(60, synth="sine", vowel="a", damp=0.5)
        self.assertIn("damp", str(ctx.exception))
        self.assertIn("vowel", str(ctx.exception))
        self.assertNotIn("valid parameters are []", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            play(60, synth="saw", vowel="a")
        msg_saw = str(ctx.exception)
        self.assertIn("play() with synth 'saw'", msg_saw)
        self.assertIn("'vowel' is for synth 'formant'", msg_saw)
        self.assertNotIn("valid parameters are []", msg_saw)
        for common_p in ("'amp'", "'cutoff'", "'res'", "'release'", "'vibrato_rate'", "'noise'", "'body'", "'target_note'"):
            self.assertIn(common_p, msg_saw)
        self.assertNotIn("'target_hz'", msg_saw)

        with self.assertRaises(TypeError) as ctx:
            play_hz(440.0, synth="saw", vowel="a")
        msg_hz = str(ctx.exception)
        self.assertNotIn("valid parameters are []", msg_hz)
        self.assertIn("'target_hz'", msg_hz)
        self.assertNotIn("'target_note'", msg_hz)

        # Close match ("did you mean") suggestion + common + synth-specific parameters listed
        with self.assertRaises(TypeError) as ctx:
            play(60, synth="formant", vowl="a")
        msg_formant = str(ctx.exception)
        self.assertIn("vowel", msg_formant)
        self.assertIn("did you mean", msg_formant.lower())
        self.assertIn("'amp'", msg_formant)
        self.assertIn("'target_vowel'", msg_formant)

        with self.assertRaises(TypeError) as ctx:
            play(60, synth="dsaw", detun=0.2)
        self.assertIn("detune", str(ctx.exception))
        self.assertIn("did you mean", str(ctx.exception).lower())

        # Valid synth-specific parameters succeed for their own synth
        play(60, synth="formant", vowel="a")
        play(60, synth="pluck", damp=0.95, pluck_decay=0.5)
        play(60, synth="fm", mod_index=2.0, mod_ratio=3.0)
        play(60, synth="square", pulse_width=0.3)
        play(60, synth="dsaw", detune=0.2)

    def test_cutoff_and_synth_params_reach_event(self):
        play("C4", synth="dsaw", cutoff=90, detune=0.1)
        e = self.events()[0]
        self.assertEqual(e.cutoff, 90.0)
        self.assertEqual(e.extra_params, {"detune": 0.1})

    def test_cutoff_hz_string_parsing_and_filtering(self):
        import math
        from monochord.backend.native.fx import FilterFX, _to_hz
        from monochord.backend.native.engine import NativeSynthBackend
        from monochord.dsl.api import fx, sample

        # Direct _to_hz parsing
        self.assertAlmostEqual(_to_hz("110hz"), 110.0)
        self.assertAlmostEqual(_to_hz("440Hz"), 440.0)
        self.assertAlmostEqual(_to_hz("2.5khz"), 2500.0)
        self.assertAlmostEqual(_to_hz("1.2kHz"), 1200.0)
        self.assertAlmostEqual(_to_hz("110.5hz"), 110.5)
        self.assertAlmostEqual(_to_hz(" 80 hz "), 80.0)
        self.assertAlmostEqual(_to_hz(110), midi_to_hz(110))
        self.assertGreater(_to_hz(110), 4600.0)

        # Invalid Hz strings raise ValueError everywhere
        for bad in ("0hz", "-50hz", "abchz", "hz", "khz", "-1.5khz"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    _to_hz(bad)
                with self.assertRaises(ValueError):
                    play("C4", cutoff=bad)
                with self.assertRaises(ValueError):
                    play_hz(220.0, cutoff=bad)
                with self.assertRaises(ValueError):
                    sample("kick", cutoff=bad)
                with self.assertRaises(ValueError):
                    with fx("lpf", cutoff=bad):
                        play("C4")

        # Valid string cutoffs in play, play_hz, sample, and FilterFX
        play("C4", cutoff="110hz")
        self.assertEqual(self.events()[-1].cutoff, "110hz")
        play_hz(220.0, cutoff="2.5khz")
        self.assertEqual(self.events()[-1].cutoff, "2.5khz")
        sample("kick", cutoff="110hz")
        self.assertEqual(self.session.backend.sample_events[-1].cutoff, "110hz")

        lpf = FilterFX(44100, mode="lpf", cutoff="110hz")
        self.assertAlmostEqual(lpf.cutoff_hz, 110.0)
        hpf = FilterFX(44100, mode="hpf", cutoff="80Hz")
        self.assertAlmostEqual(hpf.cutoff_hz, 80.0)
        bpf = FilterFX(44100, mode="bpf", cutoff="1.2khz")
        self.assertAlmostEqual(bpf.cutoff_hz, 1200.0)

        # Audio verification: cutoff="110hz" (110 Hz LPF) is much darker than cutoff=110 (MIDI 110 = 4.7 kHz)
        def _rms_for_cutoff(c_val):
            b = NativeSynthBackend()
            s = Session(backend=b)
            prev_s = set_session(s)
            try:
                use_bpm(60)
                play("A4", synth="saw", sustain=0.2, release=0.05, cutoff=c_val)
            finally:
                set_session(prev_s)
            pcm = b.render_pcm()
            vals = [
                int.from_bytes(pcm[i : i + 2], "little", signed=True) / 32767.0
                for i in range(0, len(pcm), 2)
            ]
            return math.sqrt(sum(x * x for x in vals) / max(1, len(vals)))

        rms_midi_110 = _rms_for_cutoff(110)
        rms_110_hz = _rms_for_cutoff("110hz")
        self.assertGreater(rms_midi_110, rms_110_hz * 2.5)

    def test_play_detune_cents(self):
        play("A4", detune_cents=50.0)
        e = self.events()[0]
        expected_freq = 440.0 * (2.0 ** (50.0 / 1200.0))
        self.assertAlmostEqual(e.freq, expected_freq, places=3)

    def test_play_per_note_synth_override(self):
        use_synth("saw")
        play("C4", synth="sine")
        play("D4")
        evs = self.events()
        self.assertEqual(len(evs), 2)
        self.assertEqual(evs[0].synth, "sine")
        self.assertEqual(evs[1].synth, "saw")

    def test_play_fractional_midi_note(self):
        play(60.5)
        e = self.events()[0]
        expected_freq = midi_to_hz(60.5)
        self.assertAlmostEqual(e.freq, expected_freq, places=3)

    def test_play_hz(self):
        use_bpm(60)
        play_hz(432.0, amp=0.8, release=0.5)
        e = self.events()[0]
        self.assertAlmostEqual(e.freq, 432.0)
        self.assertEqual(e.release, 0.5)

    def test_voice_abstraction(self):
        use_bpm(60)
        v = Voice("lead", synth="saw", amp=0.4, pan=-0.3)
        v.play("C4", dur=1.0, legato=0.8)
        evs = self.events()
        self.assertEqual(len(evs), 1)
        self.assertEqual(evs[0].synth, "saw")
        self.assertEqual(evs[0].pan, -0.3)
        self.assertAlmostEqual(evs[0].sustain, 0.8)
        self.assertAlmostEqual(evs[0].release, 0.2)
        self.assertAlmostEqual(self.session.clock.logical_beats, 1.0)

        # Test play_line with notes and rests
        v.play_line([("D4", 1.0), ("r", 0.5), (None, 0.5), ("E4", 2.0)], legato=0.9)
        evs = self.events()
        # 1 earlier note + 2 notes in line (2 rests skipped)
        self.assertEqual(len(evs), 3)
        # Check start times:
        # evs[0]: t=0.0
        # evs[1]: t=1.0 (D4, dur=1.0, sus=0.9, rel=0.1)
        # rests advance beats by 0.5 + 0.5 = 1.0 beat (to t=3.0)
        # evs[2]: t=3.0 (E4, dur=2.0, sus=1.8, rel=0.2)
        self.assertAlmostEqual(evs[1].start_time, 1.0)
        self.assertAlmostEqual(evs[1].sustain, 0.9)
        self.assertAlmostEqual(evs[1].release, 0.1)

        self.assertAlmostEqual(evs[2].start_time, 3.0)
        self.assertAlmostEqual(evs[2].sustain, 1.8)
        self.assertAlmostEqual(evs[2].release, 0.2)
        self.assertAlmostEqual(self.session.clock.logical_beats, 5.0)

    def test_play_slide(self):
        use_bpm(60)
        # Semitone slide string/int
        play("F2", slide="-24", slide_dur=0.04)
        e = self.events()[-1]
        self.assertIsNotNone(e.target_freq)
        self.assertAlmostEqual(e.target_freq, midi_to_hz(note_to_midi("F2") - 24))
        self.assertAlmostEqual(e.slide_dur, 0.04)

        # Target note string
        play("C4", target_note="G4")
        e2 = self.events()[-1]
        self.assertAlmostEqual(e2.target_freq, midi_to_hz(note_to_midi("G4")))

        # Per-voice target_note list matching chord length
        play(["C4", "E4", "G4"], target_note=["D4", "F4", "A4"], slide_dur=0.5)
        evs_chord = self.events()[-3:]
        self.assertAlmostEqual(evs_chord[0].freq, midi_to_hz(note_to_midi("C4")))
        self.assertAlmostEqual(evs_chord[0].target_freq, midi_to_hz(note_to_midi("D4")))
        self.assertAlmostEqual(evs_chord[1].freq, midi_to_hz(note_to_midi("E4")))
        self.assertAlmostEqual(evs_chord[1].target_freq, midi_to_hz(note_to_midi("F4")))
        self.assertAlmostEqual(evs_chord[2].freq, midi_to_hz(note_to_midi("G4")))
        self.assertAlmostEqual(evs_chord[2].target_freq, midi_to_hz(note_to_midi("A4")))

        # Works with chord() and ring() sequences
        play(chord("C4", "major"), target_note=ring("D4", "F4", "A4"), slide_dur=0.5)
        evs_ring = self.events()[-3:]
        self.assertAlmostEqual(evs_ring[0].target_freq, midi_to_hz(note_to_midi("D4")))
        self.assertAlmostEqual(evs_ring[2].target_freq, midi_to_hz(note_to_midi("A4")))

        # Scalar target_note with chord (all voices glide to same target)
        play(["C4", "E4"], target_note="G4", slide_dur=0.25)
        evs_scalar_target = self.events()[-2:]
        self.assertAlmostEqual(evs_scalar_target[0].target_freq, midi_to_hz(note_to_midi("G4")))
        self.assertAlmostEqual(evs_scalar_target[1].target_freq, midi_to_hz(note_to_midi("G4")))

        # Mismatched target_note length raises clear ValueError
        with self.assertRaises(ValueError) as ctx_len:
            play(["C4", "E4", "G4"], target_note=["D4", "F4"])
        self.assertIn("target_note", str(ctx_len.exception))
        self.assertIn("2", str(ctx_len.exception))
        self.assertIn("3", str(ctx_len.exception))

        with self.assertRaises(ValueError) as ctx_scalar:
            play("C4", target_note=["D4", "F4"])
        self.assertIn("target_note", str(ctx_scalar.exception))

        # Voice chord portamento zips per voice
        v = Voice("strings", synth="saw")
        v.play(["C4", "E4"], dur=1.0)
        v.play(["D4", "F4"], dur=1.0, legato="portamento")
        evs_v = self.events()[-2:]
        self.assertAlmostEqual(evs_v[0].freq, midi_to_hz(note_to_midi("C4")))
        self.assertAlmostEqual(evs_v[0].target_freq, midi_to_hz(note_to_midi("D4")))
        self.assertAlmostEqual(evs_v[1].freq, midi_to_hz(note_to_midi("E4")))
        self.assertAlmostEqual(evs_v[1].target_freq, midi_to_hz(note_to_midi("F4")))

    def test_play_hz_slide(self):
        use_bpm(60)
        play_hz(160.0, target_hz=42.0, slide_dur=0.035)
        e = self.events()[-1]
        self.assertAlmostEqual(e.freq, 160.0)
        self.assertAlmostEqual(e.target_freq, 42.0)
        self.assertAlmostEqual(e.slide_dur, 0.035)

        # Semitone slide (+12 semitones = 1 octave = 200.0 Hz)
        play_hz(100.0, slide=12.0)
        e2 = self.events()[-1]
        self.assertAlmostEqual(e2.target_freq, 200.0)

        # Per-voice target_hz list matching freq list length
        play_hz([220.0, 330.0, 440.0], target_hz=[110.0, 165.0, 220.0], slide_dur=0.5)
        evs_hz = self.events()[-3:]
        self.assertAlmostEqual(evs_hz[0].freq, 220.0)
        self.assertAlmostEqual(evs_hz[0].target_freq, 110.0)
        self.assertAlmostEqual(evs_hz[1].freq, 330.0)
        self.assertAlmostEqual(evs_hz[1].target_freq, 165.0)
        self.assertAlmostEqual(evs_hz[2].freq, 440.0)
        self.assertAlmostEqual(evs_hz[2].target_freq, 220.0)

        # Scalar target_hz with freq list (all voices glide to same target)
        play_hz([220.0, 330.0], target_hz=110.0, slide_dur=0.25)
        evs_scalar_hz = self.events()[-2:]
        self.assertAlmostEqual(evs_scalar_hz[0].target_freq, 110.0)
        self.assertAlmostEqual(evs_scalar_hz[1].target_freq, 110.0)

        # Mismatched target_hz length raises clear ValueError
        with self.assertRaises(ValueError) as ctx_hz_len:
            play_hz([220.0, 330.0, 440.0], target_hz=[110.0, 165.0])
        self.assertIn("target_hz", str(ctx_hz_len.exception))
        self.assertIn("2", str(ctx_hz_len.exception))
        self.assertIn("3", str(ctx_hz_len.exception))

        with self.assertRaises(ValueError) as ctx_hz_scalar:
            play_hz(220.0, target_hz=[110.0, 165.0])
        self.assertIn("target_hz", str(ctx_hz_scalar.exception))

    def test_target_hz_and_target_note_shifted_by_detune_and_humanize_cents(self):
        use_bpm(60)
        ratio_40 = 2.0 ** (40.0 / 1200.0)

        # play_hz(440, target_hz=440, detune_cents=40) shifts both ends equally (no accidental glide)
        play_hz(440.0, target_hz=440.0, detune_cents=40.0)
        e_same = self.events()[-1]
        self.assertAlmostEqual(e_same.freq, 440.0 * ratio_40)
        self.assertAlmostEqual(e_same.target_freq, 440.0 * ratio_40)

        # play_hz with distinct target_hz and detune_cents preserves the frequency ratio
        play_hz(220.0, target_hz=330.0, detune_cents=40.0, slide_dur=0.5)
        e_glide = self.events()[-1]
        self.assertAlmostEqual(e_glide.freq, 220.0 * ratio_40)
        self.assertAlmostEqual(e_glide.target_freq, 330.0 * ratio_40)

        # groove humanize_cents shifts both freq and target_hz by the same random offset
        with groove(humanize_cents=30.0):
            play_hz(440.0, target_hz=440.0, slide_dur=0.5)
            e_hum_same = self.events()[-1]
            self.assertNotAlmostEqual(e_hum_same.freq, 440.0)
            self.assertAlmostEqual(e_hum_same.freq, e_hum_same.target_freq)

            play_hz(220.0, target_hz=330.0, slide_dur=0.5)
            e_hum_glide = self.events()[-1]
            self.assertAlmostEqual(e_hum_glide.target_freq / e_hum_glide.freq, 330.0 / 220.0)

        # play() with target_note also shifts both ends with detune_cents and humanize_cents
        play("A4", target_note="A4", detune_cents=40.0)
        e_play_same = self.events()[-1]
        self.assertAlmostEqual(e_play_same.freq, 440.0 * ratio_40)
        self.assertAlmostEqual(e_play_same.target_freq, 440.0 * ratio_40)

        with groove(humanize_cents=30.0):
            play("A4", target_note="A4", slide_dur=0.5)
            e_play_hum = self.events()[-1]
            self.assertNotAlmostEqual(e_play_hum.freq, 440.0)
            self.assertAlmostEqual(e_play_hum.freq, e_play_hum.target_freq)

    def test_play_hz_detune_cents_vibrato_and_error_caller_name(self):
        use_bpm(60)
        # detune_cents on play_hz with explicit synth
        play_hz(220.0, synth="saw", detune_cents=50.0)
        e = self.events()[-1]
        self.assertEqual(e.synth, "saw")
        self.assertAlmostEqual(e.freq, 220.0 * (2.0 ** (50.0 / 1200.0)))

        # callable detune_cents automation on play_hz
        play_hz(220.0, detune_cents=lambda b: 25.0)
        e_auto = self.events()[-1]
        self.assertAlmostEqual(e_auto.freq, 220.0 * (2.0 ** (25.0 / 1200.0)))

        # vibrato_* explicit params on play_hz
        play_hz(
            220.0,
            synth="formant",
            vibrato_rate=5.5,
            vibrato_depth=0.35,
            vibrato_delay=0.5,
            vibrato_onset=0.25,
        )
        e_vib = self.events()[-1]
        self.assertEqual(e_vib.synth, "formant")
        self.assertAlmostEqual(e_vib.extra_params["vibrato_rate"], 5.5)
        self.assertAlmostEqual(e_vib.extra_params["vibrato_depth"], 0.35)
        self.assertAlmostEqual(e_vib.extra_params["vibrato_delay"], 0.5)
        self.assertAlmostEqual(e_vib.extra_params["vibrato_onset"], 0.25)

        # pluck supports vibrato_* and target_hz on play_hz
        play_hz(220.0, synth="pluck", vibrato_depth=0.5, target_hz=246.94, slide_dur=0.5)
        e_pluck = self.events()[-1]
        self.assertEqual(e_pluck.synth, "pluck")
        self.assertAlmostEqual(e_pluck.extra_params["vibrato_depth"], 0.5)
        self.assertAlmostEqual(e_pluck.target_freq, 246.94)

        # play_hz error messages name play_hz() instead of play()
        with self.assertRaises(TypeError) as ctx_err:
            play_hz(220.0, synth="saw", bogus=1)
        self.assertIn("play_hz() with synth 'saw'", str(ctx_err.exception))
        self.assertNotIn("play() with synth", str(ctx_err.exception))

        with self.assertRaises(TypeError) as ctx_cross:
            play_hz(220.0, synth="saw", vowel="a")
        self.assertIn("play_hz() with synth 'saw'", str(ctx_cross.exception))
        self.assertNotIn("play() with synth", str(ctx_cross.exception))

        # monochord api introspects explicit params on play_hz
        from monochord.api_spec import build_api_spec
        spec = build_api_spec(name="play_hz")
        play_hz_params = {p["name"]: p for p in spec["params"]}
        for p_name in (
            "detune_cents",
            "vibrato_rate",
            "vibrato_depth",
            "vibrato_delay",
            "vibrato_onset",
        ):
            self.assertIn(p_name, play_hz_params)
            self.assertIn(p_name, spec["docstring"])

    def test_tuplet_helpers(self):
        use_bpm(60)
        t = tuplet(["C4", "E4", "G4"], in_beats=1.0)
        self.assertEqual(len(t), 3)
        self.assertEqual(t[0][0], "C4")
        self.assertAlmostEqual(t[0][1], 1.0 / 3.0)

        # play_tuplet
        beats_before = self.session.clock.logical_beats
        play_tuplet(["C4", "Eb4", "G4"], in_beats=1.5, legato=0.8)
        self.assertAlmostEqual(self.session.clock.logical_beats, beats_before + 1.5)
        evs = self.events()[-3:]
        self.assertEqual(len(evs), 3)
        self.assertAlmostEqual(evs[0].sustain, 0.5 * 0.8)
        self.assertAlmostEqual(evs[0].release, 0.5 * 0.2)

    def test_play_tuplet_accent_without_amp(self):
        # Default note amp is 0.8; accent weight is 1.25 -> expected 1.0
        play_tuplet(["C4", "D4"], in_beats=1.0, legato="accent")
        evs = self.events()[-2:]
        self.assertAlmostEqual(evs[0].amp, 0.8 * 1.25)
        self.assertAlmostEqual(evs[1].amp, 0.8 * 1.25)

        # When explicit amp=0.4 is passed: 0.4 * 1.25 -> 0.5
        play_tuplet(["E4", "F4"], in_beats=1.0, legato="accent", amp=0.4)
        evs2 = self.events()[-2:]
        self.assertAlmostEqual(evs2[0].amp, 0.4 * 1.25)
        self.assertAlmostEqual(evs2[1].amp, 0.4 * 1.25)

    def test_play_tuplet_and_voice_legato_validation(self):
        v = Voice("lead", synth="saw", amp=0.4)
        for bad_legato in ("xyz", 50, -1, 0, 0.0, 1.01, True, False, float("nan"), float("inf"), [0.5, 1.0]):
            with self.subTest(legato=bad_legato):
                with self.assertRaises(ValueError) as ctx1:
                    play_tuplet(["C4", "D4"], 2, legato=bad_legato)
                self.assertIn("legato", str(ctx1.exception))
                self.assertIn("(0.0, 1.0]", str(ctx1.exception))
                self.assertIn("'staccato'", str(ctx1.exception))

                with self.assertRaises(ValueError) as ctx2:
                    v.play("C4", dur=1.0, legato=bad_legato)
                self.assertIn("legato", str(ctx2.exception))

    def test_formant_vowel_env_and_target_vowel_conflict_and_vowel_fx_validation(self):
        from monochord.backend.native.fx import VowelFX
        from monochord.backend.native.oscillators import Oscillator
        from monochord.dsl.fx import fx

        with self.assertRaises(ValueError) as ctx_fx:
            with fx("vowel", vowel="zz"):
                play("C4")
        self.assertIn("'zz'", str(ctx_fx.exception))
        self.assertIn("['a', 'e', 'i', 'o', 'u']", str(ctx_fx.exception))

        with self.assertRaises(ValueError) as ctx_vfx:
            VowelFX(44100, vowel="zz")
        self.assertIn("'zz'", str(ctx_vfx.exception))
        self.assertIn("['a', 'e', 'i', 'o', 'u']", str(ctx_vfx.exception))

        with self.assertRaises(ValueError) as ctx_play:
            play("A3", synth="formant", vowel=[(0, "a"), (1, "o")], target_vowel="i")
        self.assertIn("target_vowel", str(ctx_play.exception))
        self.assertIn("vowel", str(ctx_play.exception))

        with self.assertRaises(ValueError) as ctx_osc:
            Oscillator("formant", 220.0, 44100, vowel=[(0.0, "a"), (0.5, "o")], target_vowel="i")
        self.assertIn("target_vowel", str(ctx_osc.exception))

    def test_use_backend_native_and_custom_seam_only(self):
        import monochord
        from monochord.backend.base import AudioBackend
        from monochord.backend.native.engine import NativeSynthBackend
        from monochord.dsl.api import use_backend

        class CustomBackend(AudioBackend):
            def __init__(self):
                self.events = []

            def schedule_note(self, event):
                self.events.append(event)

            def render_wav(self, filename, on_progress=None):
                pass

            def reset(self):
                self.events.clear()

            def close(self):
                pass

        # use_backend("native") returns a NativeSynthBackend
        native = use_backend("native")
        self.assertIsInstance(native, NativeSynthBackend)
        self.assertIs(self.session.backend, native)

        # use_backend(custom_backend) accepts an AudioBackend instance (internal seam)
        custom = CustomBackend()
        ret = use_backend(custom)
        self.assertIs(ret, custom)
        self.assertIs(self.session.backend, custom)

        # Unknown backend name raises ValueError
        with self.assertRaises(ValueError):
            use_backend("unknown_backend")


class TestRunTrack(unittest.TestCase):

    def setUp(self):
        self.prev = set_session(Session())

    def tearDown(self):
        set_session(self.prev)

    def test_run_track_isolates_and_restores_session(self):
        before = get_session()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.wav")
            with run_track(path, play_after=False) as session:
                self.assertIsNot(session, before)
                self.assertIs(get_session(), session)
                use_synth("saw")
                play("C4", release=0.1)
                sleep(0.5)
            with wave.open(path, "rb") as wf:
                self.assertGreater(wf.getnframes(), 0)
        self.assertIs(get_session(), before)
        self.assertEqual(before.backend.events, [])

    def test_failed_track_renders_nothing_and_restores_session(self):
        before = get_session()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.wav")
            with self.assertRaises(RuntimeError):
                with run_track(path, play_after=False):
                    raise RuntimeError("boom")
            self.assertFalse(os.path.exists(path))
        self.assertIs(get_session(), before)

    def test_cli_run_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "tune.py")
            out = os.path.join(tmp, "tune.wav")
            with open(script, "w") as f:
                f.write(
                    "from monochord import play, sleep, run_track\n"
                    f"with run_track({out!r}, play_after=False):\n"
                    "    play('C4', release=0.1)\n    sleep(0.25)\n"
                )
            self.assertEqual(cli_main(["run", script]), 0)
            self.assertTrue(os.path.exists(out))
            self.assertEqual(cli_main(["run", os.path.join(tmp, "missing.py")]), 2)

    def test_cli_play_overrides(self):
        from unittest.mock import patch
        from monochord.dsl.threads import get_play_override

        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "tune.py")
            out = os.path.join(tmp, "tune.wav")
            with open(script, "w") as f:
                f.write(
                    "from monochord import play, sleep, run_track\n"
                    f"with run_track({out!r}, play_after=True):\n"
                    "    play('C4', release=0.1)\n    sleep(0.1)\n"
                )

            with patch("monochord.backend.native.engine.NativeSynthBackend.play_file", return_value=True) as mock_play:
                # --no-play should override play_after=True
                ret = cli_main(["run", script, "--no-play"])
                self.assertEqual(ret, 0)
                mock_play.assert_not_called()
                self.assertIsNone(get_play_override())

                # --play should ensure play_file is called
                ret = cli_main(["run", script, "--play"])
                self.assertEqual(ret, 0)
                mock_play.assert_called_once_with(out)
                self.assertIsNone(get_play_override())

    def test_cli_working_directory_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            sub = os.path.join(tmp, "project_sub")
            os.makedirs(sub, exist_ok=True)
            script = os.path.join(sub, "song.py")
            rel_out = "rendered_relative.wav"
            with open(script, "w") as f:
                f.write(
                    "from monochord import play, sleep, run_track\n"
                    f"with run_track({rel_out!r}, play_after=False):\n"
                    "    play('C4', release=0.1)\n    sleep(0.1)\n"
                )

            prev_cwd = os.getcwd()
            ret = cli_main(["run", script])
            self.assertEqual(ret, 0)
            # Verify file was written inside project_sub/rendered_relative.wav
            expected_out = os.path.join(sub, rel_out)
            self.assertTrue(os.path.exists(expected_out))
            # Verify current working directory did not drift
            self.assertEqual(os.getcwd(), prev_cwd)

    def test_run_track_defaults_to_render_song_wav_and_midi_under_render(self):
        import inspect
        from monochord.core.samples import set_active_project_path

        sig = inspect.signature(run_track)
        self.assertEqual(sig.parameters["output_wav"].default, "render/song.wav")

        with tempfile.TemporaryDirectory() as tmp:
            set_active_project_path(tmp)
            try:
                with run_track(play_after=False, midi="piece.mid") as session:
                    self.assertEqual(session.midi_path, os.path.join("render", "piece.mid"))
                    play("C4", release=0.1)
                    sleep(0.2)
                self.assertTrue(os.path.isfile(os.path.join(tmp, "render", "song.wav")))
                self.assertTrue(os.path.isfile(os.path.join(tmp, "render", "piece.mid")))
                self.assertFalse(os.path.exists(os.path.join(tmp, "output.wav")))
            finally:
                set_active_project_path(None)

    def test_run_track_rejects_input_folders(self):
        from monochord.core.samples import set_active_project_path

        with tempfile.TemporaryDirectory() as tmp:
            set_active_project_path(tmp)
            try:
                for bad_wav in ("midi/out.wav", "samples/out.wav", "audio/out.wav"):
                    with self.subTest(bad_wav=bad_wav):
                        with self.assertRaises(ValueError) as ctx:
                            with run_track(bad_wav, play_after=False):
                                play("C4")
                        self.assertIn("render/", str(ctx.exception))

                for bad_mid in ("midi/out.mid", "samples/out.mid", "audio/out.mid"):
                    with self.subTest(bad_mid=bad_mid):
                        with self.assertRaises(ValueError) as ctx:
                            with run_track(None, midi=bad_mid, play_after=False):
                                play("C4")
                        self.assertIn("render/", str(ctx.exception))
            finally:
                set_active_project_path(None)



if __name__ == "__main__":
    unittest.main()


class TestNegativeSleep(unittest.TestCase):
    def test_clocks_reject_negative_beats(self):
        from monochord.core.clock import Clock
        clock = Clock()
        with self.assertRaises(ValueError):
            clock.advance_beats(-1)
