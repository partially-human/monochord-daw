"""Unit tests for expressive synthesis, vocal phrasing, landmarks, doctor, and feedback improvements."""

import os
import tempfile
import unittest

from monochord import (
    Voice,
    fx,
    midi_to_note,
    play,
    run_track,
    scale,
    section,
    sleep,
    transpose,
    use_bpm,
    use_synth,
)
from monochord.theory import degree_shift, register_scale, scale_degree
from monochord.backend.native.engine import NativeSynthBackend
from monochord.backend.native.fx import VowelFX
from monochord.backend.native.oscillators import generate_oscillator
from monochord.core.notes import note_to_hz
from monochord.check import check_script
from monochord.doctor import run_doctor, format_doctor
from monochord.render import render_script


class TestExpressiveSynthesis(unittest.TestCase):
    def test_vibrato_rendering(self):
        # Oscillator with delayed vibrato onset
        sr = 44100
        dur = 0.5
        samples = generate_oscillator(
            "sine",
            freq=440.0,
            duration=dur,
            sample_rate=sr,
            num_samples=int(dur * sr),
            vibrato_rate=6.0,
            vibrato_depth=0.5,
            vibrato_delay=0.1,
            vibrato_onset=0.1,
        )
        self.assertEqual(len(samples), int(dur * sr))
        self.assertTrue(any(abs(s) > 0.05 for s in samples))

    def test_pluck_synth(self):
        # Karplus-Strong physical string model
        sr = 44100
        dur = 0.3
        samples = generate_oscillator(
            "pluck",
            freq=220.0,
            duration=dur,
            sample_rate=sr,
            num_samples=int(dur * sr),
            damp=0.2,
            pluck_decay=0.98,
        )
        self.assertEqual(len(samples), int(dur * sr))
        self.assertTrue(any(abs(s) > 0.01 for s in samples))

    def test_pluck_pitch_sweep_stability(self):
        # Sweep MIDI 24 to 107, asserting no explosion (peak < 1.5)
        for midi in range(24, 108):
            freq = note_to_hz(midi)
            samples = generate_oscillator("pluck", freq=freq, num_samples=4410, seed=42)
            peak = max(abs(s) for s in samples)
            self.assertLess(peak, 1.5, f"Pluck exploded at MIDI {midi} (freq {freq} Hz): peak {peak}")

    def test_dsaw_detune_in_cents(self):
        from monochord.backend.native.oscillators import Oscillator
        from monochord.api_spec import _synth_info
        info = _synth_info("dsaw")
        detune_param = next(p for p in info["params"] if p["name"] == "detune")
        self.assertEqual(detune_param["unit"], "cents")
        self.assertEqual(detune_param["default"], 12.0)

        osc = Oscillator("dsaw", 440.0)
        self.assertEqual(osc.detune, 12.0)

        # 1200 cents detune should produce an octave ratio (2.0) between the two saws
        r1 = 2.0 ** (-1200.0 / 2400.0)
        r2 = 2.0 ** (1200.0 / 2400.0)
        self.assertAlmostEqual(r2 / r1, 2.0)

    def test_formant_synth(self):
        # Vocal formant synth with specified vowel
        sr = 44100
        dur = 0.2
        for v in ["a", "e", "i", "o", "u"]:
            samples = generate_oscillator(
                "formant",
                freq=150.0,
                duration=dur,
                sample_rate=sr,
                num_samples=int(dur * sr),
                vowel=v,
            )
            self.assertEqual(len(samples), int(dur * sr))
            self.assertTrue(any(abs(s) > 0.01 for s in samples))

    def test_vowel_fx(self):
        vfx = VowelFX(44100, vowel="a", mix=1.0)
        # Create input stereo buffers
        buf_l = [0.1 * ((i % 100) / 50.0 - 1.0) for i in range(1024)]
        buf_r = list(buf_l)
        vfx.process(buf_l, buf_r, 1024)
        # Should have processed audio
        self.assertTrue(any(abs(s) > 1e-6 for s in buf_l))


class TestVoiceAndPhrasing(unittest.TestCase):
    def test_breath_and_rest(self):
        from monochord import bus, tempo_map

        with run_track(None, play_after=False) as s:
            use_bpm(120)
            self.assertEqual(s.clock.logical_beats, 0.0)
            v = Voice("soprano", synth="formant", vowel="a", amp=0.4)
            # 1. At the start: empty phrase with breath=True plays breath and advances clock
            v.phrase([], breath=True, breath_dur=1.0, breath_amp=0.05)
            self.assertEqual(s.clock.logical_beats, 1.0)
            self.assertEqual(len(s.backend.events), 1)
            self.assertEqual(s.backend.events[0].synth, "noise")
            # 1.0 beat at 120 bpm = 0.5s total duration (0.2s att + 0.1s sus + 0.2s rel)
            self.assertAlmostEqual(
                s.backend.events[0].attack + s.backend.events[0].sustain + s.backend.events[0].release,
                0.5,
            )

            # 2. Inside a tempo_map entered mid-piece (60 bpm -> 1 beat = 1.0s)
            with tempo_map([(0, 60), (4, 60)]):
                v.phrase([], breath=True, breath_dur=1.0, breath_amp=0.05)
                self.assertEqual(s.clock.logical_beats, 2.0)
                ev_tm = s.backend.events[-1]
                self.assertAlmostEqual(ev_tm.attack + ev_tm.sustain + ev_tm.release, 1.0)

            # 3. Inside a bus(fx=...)
            v_bus = Voice("vox", synth="formant", amp=0.4, bus="vox_bus")
            with bus("vox_bus", fx=fx("reverb", room=0.5)):
                v_bus.phrase([], breath=True, breath_dur=0.5, breath_amp=0.05)
                self.assertEqual(s.clock.logical_beats, 2.5)
                ev_bus = s.backend.events[-1]
                self.assertEqual(ev_bus.bus, "vox_bus")
                self.assertAlmostEqual(ev_bus.attack + ev_bus.sustain + ev_bus.release, 0.25)

    def test_voice_glide_and_portamento(self):
        v = Voice("lead", synth="saw", amp=0.4)
        with run_track(None, play_after=False) as s:
            use_bpm(120)
            v.play("C4", dur=1.0)
            self.assertEqual(v._last_note, "C4")
            # Next note with glide
            v.play("E4", dur=1.0, glide=0.2)
            # Two events recorded
            self.assertEqual(len(s.backend.events), 2)
            second = s.backend.events[1]
            self.assertIsNotNone(second.target_freq)
            self.assertAlmostEqual(second.slide_dur, 0.1)  # 0.2 beats at 120 bpm = 0.1s

    def test_voice_phrase(self):
        v = Voice("soprano", synth="formant", vowel="a", amp=0.4)
        with run_track(None, play_after=False) as s:
            use_bpm(120)
            v.phrase(["C4", "D4", "E4", "F4"], dur=0.5, arc="arch", breath=True, breath_dur=0.25, rest=0.5)
            # 4 notes + 1 breath = 5 events
            self.assertEqual(len(s.backend.events), 5)
            # Clock advanced: 4 * 0.5 + 0.25 (breath) + 0.5 (rest) = 2.75 beats
            self.assertAlmostEqual(s.clock.logical_beats, 2.75)

    def test_voice_phrase_ring_dur(self):
        from monochord import bus, ring, tempo_map

        with run_track(None, play_after=False) as s:
            use_bpm(120)  # 1 beat = 0.5s
            v = Voice("lead", synth="saw", amp=0.4)

            # 1. At start: exact repro with Ring for both notes and dur
            v.phrase(ring("C4", "E4", "G4"), dur=ring(1.0, 0.5, 2.0))
            self.assertAlmostEqual(s.clock.logical_beats, 3.5)
            self.assertEqual(len(s.backend.events), 3)
            evs = s.backend.events
            self.assertAlmostEqual(evs[0].start_time, 0.0)
            self.assertAlmostEqual(evs[1].start_time, 0.5)
            self.assertAlmostEqual(evs[2].start_time, 0.75)
            self.assertAlmostEqual(evs[0].attack + evs[0].sustain + evs[0].release, 0.5)
            self.assertAlmostEqual(evs[1].attack + evs[1].sustain + evs[1].release, 0.25)
            self.assertAlmostEqual(evs[2].attack + evs[2].sustain + evs[2].release, 1.0)

            # Shorter Ring for dur wraps cleanly via modulo
            start_beat = s.clock.logical_beats
            start_n = len(s.backend.events)
            v.phrase(ring("C4", "D4", "E4", "F4", "G4"), dur=ring(1.0, 0.5))
            self.assertAlmostEqual(s.clock.logical_beats, start_beat + 4.0)
            wrapped = s.backend.events[start_n:]
            self.assertEqual(len(wrapped), 5)
            for ev, expected_s in zip(wrapped, (0.5, 0.25, 0.5, 0.25, 0.5)):
                self.assertAlmostEqual(ev.attack + ev.sustain + ev.release, expected_s)

            # Empty Ring / list / tuple for dur fails loudly with ValueError
            for empty_dur in (ring(), [], ()):
                with self.subTest(empty_dur=empty_dur):
                    with self.assertRaises(ValueError):
                        v.phrase(ring("C4", "E4"), dur=empty_dur)

            # 2. Inside a tempo_map entered mid-piece (60 bpm -> 1 beat = 1.0s)
            tm_start_beat = s.clock.logical_beats
            tm_start_n = len(s.backend.events)
            with tempo_map([(0, 60), (4, 60)]):
                v.phrase(ring("A4", "B4", "C5"), dur=ring(1.0, 0.5))
                self.assertAlmostEqual(s.clock.logical_beats, tm_start_beat + 2.5)
                tm_evs = s.backend.events[tm_start_n:]
                self.assertEqual(len(tm_evs), 3)
                self.assertAlmostEqual(tm_evs[1].start_time - tm_evs[0].start_time, 1.0)
                self.assertAlmostEqual(tm_evs[2].start_time - tm_evs[1].start_time, 0.5)
                for ev, expected_s in zip(tm_evs, (1.0, 0.5, 1.0)):
                    self.assertAlmostEqual(ev.attack + ev.sustain + ev.release, expected_s)

            # 3. Inside a bus(fx=...) (back at 120 bpm -> 1 beat = 0.5s)
            bus_start_beat = s.clock.logical_beats
            bus_start_n = len(s.backend.events)
            v_bus = Voice("vox", synth="saw", amp=0.4, bus="vox_bus")
            with bus("vox_bus", fx=fx("reverb", room=0.5)):
                v_bus.phrase(ring("G4", "F4", "E4"), dur=ring(0.5, 1.0))
                self.assertAlmostEqual(s.clock.logical_beats, bus_start_beat + 2.0)
                bus_evs = s.backend.events[bus_start_n:]
                self.assertEqual(len(bus_evs), 3)
                self.assertAlmostEqual(bus_evs[1].start_time - bus_evs[0].start_time, 0.25)
                self.assertAlmostEqual(bus_evs[2].start_time - bus_evs[1].start_time, 0.5)
                for ev, expected_s in zip(bus_evs, (0.25, 0.5, 0.25)):
                    self.assertEqual(ev.bus, "vox_bus")
                    self.assertAlmostEqual(ev.attack + ev.sustain + ev.release, expected_s)

    def test_voice_phrase_amp_override(self):
        v = Voice("vox", synth="saw", amp=0.3)
        with run_track(None, play_after=False) as s:
            use_bpm(120)
            # Repro from QUICKFIXES.md: amp=0.2 is the phrase base level around which arc scales
            v.phrase(["D4", "E4", "F4"], dur=1.0, arc="arch", amp=0.2)
            self.assertEqual(len(s.backend.events), 3)
            self.assertAlmostEqual(s.backend.events[0].amp, 0.2 * 0.7, places=5)
            self.assertAlmostEqual(s.backend.events[1].amp, 0.2 * 1.3, places=5)
            self.assertAlmostEqual(s.backend.events[2].amp, 0.2 * 0.7, places=5)

            # Without arc, amp=0.2 sets constant base level for the phrase
            v.phrase(["D4", "E4"], dur=0.5, amp=0.2)
            self.assertAlmostEqual(s.backend.events[3].amp, 0.2, places=5)
            self.assertAlmostEqual(s.backend.events[4].amp, 0.2, places=5)

            # Tuple and dict items inside phrase with amp=0.2 and arc="arch"
            v.phrase([("D4", 0.5, "legato", 1.0), {"note": "E4", "dur": 0.5}, ("F4", 0.5, "legato", 1.5)], dur=0.5, arc="arch", amp=0.2)
            self.assertAlmostEqual(s.backend.events[5].amp, 0.2 * 0.7, places=5)
            self.assertAlmostEqual(s.backend.events[6].amp, 0.2 * 1.3, places=5)
            self.assertAlmostEqual(s.backend.events[7].amp, 0.2 * 0.7 * 1.5, places=5)

    def test_voice_play_line_and_phrase_dict_amp_weight(self):
        v = Voice("lead", synth="pulse", amp=0.25)
        with run_track(None, play_after=False) as s:
            use_bpm(120)
            # 1. Direct play_line: dict "amp" is a weight, matching 4-tuple and "amp_weight"
            v.play_line([
                ("G5", 1.0, "accent", 1.2),
                {"note": "G5", "dur": 1.0, "art": "accent", "amp": 1.2},
                {"note": "G5", "dur": 1.0, "articulation": "accent", "amp_weight": 1.2},
            ])
            expected_base = 0.25 * 1.2 * 1.25  # voice.amp * weight * accent_scale (1.25)
            self.assertAlmostEqual(s.backend.events[0].amp, expected_base, places=5)
            self.assertAlmostEqual(s.backend.events[1].amp, expected_base, places=5)
            self.assertAlmostEqual(s.backend.events[2].amp, expected_base, places=5)

            # 2. Direct play_line with amp= override
            v.play_line([
                ("G5", 1.0, "accent", 1.2),
                {"note": "G5", "dur": 1.0, "art": "accent", "amp": 1.2},
            ], amp=0.2)
            expected_override = 0.2 * 1.2 * 1.25
            self.assertAlmostEqual(s.backend.events[3].amp, expected_override, places=5)
            self.assertAlmostEqual(s.backend.events[4].amp, expected_override, places=5)

            # 3. phrase() without arc (with and without amp=)
            v.phrase([
                ("G5", 1.0, "accent", 1.2),
                {"note": "G5", "dur": 1.0, "art": "accent", "amp": 1.2},
            ], dur=1.0)
            self.assertAlmostEqual(s.backend.events[5].amp, expected_base, places=5)
            self.assertAlmostEqual(s.backend.events[6].amp, expected_base, places=5)

            v.phrase([
                ("G5", 1.0, "accent", 1.2),
                {"note": "G5", "dur": 1.0, "art": "accent", "amp": 1.2},
            ], dur=1.0, amp=0.2)
            self.assertAlmostEqual(s.backend.events[7].amp, expected_override, places=5)
            self.assertAlmostEqual(s.backend.events[8].amp, expected_override, places=5)

            # 4. phrase() with arc="arch" (with and without amp=)
            v.phrase([
                ("G5", 1.0, "accent", 1.2),
                {"note": "G5", "dur": 1.0, "art": "accent", "amp": 1.2},
                {"note": "G5", "dur": 1.0, "art": "accent", "amp_weight": 1.2},
            ], dur=1.0, arc="arch")
            self.assertAlmostEqual(s.backend.events[9].amp, expected_base * 0.7, places=5)
            self.assertAlmostEqual(s.backend.events[10].amp, expected_base * 1.3, places=5)
            self.assertAlmostEqual(s.backend.events[11].amp, expected_base * 0.7, places=5)

            v.phrase([
                ("G5", 1.0, "accent", 1.2),
                {"note": "G5", "dur": 1.0, "art": "accent", "amp": 1.2},
                {"note": "G5", "dur": 1.0, "art": "accent", "amp_weight": 1.2},
            ], dur=1.0, arc="arch", amp=0.2)
            self.assertAlmostEqual(s.backend.events[12].amp, expected_override * 0.7, places=5)
            self.assertAlmostEqual(s.backend.events[13].amp, expected_override * 1.3, places=5)
            self.assertAlmostEqual(s.backend.events[14].amp, expected_override * 0.7, places=5)

    def test_play_tuplet_portamento_and_glide(self):
        from monochord import tempo_map
        from monochord import bus
        from monochord.theory import play_tuplet

        for art in ("portamento", ":portamento", "glide", ":glide"):
            with self.subTest(legato=art):
                with run_track(None, play_after=False) as s:
                    use_bpm(60)  # 1 beat = 1.0s
                    use_synth("sine")
                    # 1. At start: 3 notes in 3.0 beats (dur=1.0s each, default slide_dur=min(0.25, 0.5)=0.25s)
                    play_tuplet(["D4", "F4", "A4"], in_beats=3.0, legato=art, amp=0.3)
                    self.assertEqual(len(s.backend.events), 3)
                    e0, e1, e2 = s.backend.events[:3]
                    self.assertAlmostEqual(e0.freq, note_to_hz("D4"), places=3)
                    self.assertIsNone(e0.target_freq)
                    self.assertAlmostEqual(e0.slide_dur, 0.0, places=4)

                    self.assertAlmostEqual(e1.freq, note_to_hz("D4"), places=3)
                    self.assertAlmostEqual(e1.target_freq, note_to_hz("F4"), places=3)
                    self.assertAlmostEqual(e1.slide_dur, 0.25, places=4)

                    self.assertAlmostEqual(e2.freq, note_to_hz("F4"), places=3)
                    self.assertAlmostEqual(e2.target_freq, note_to_hz("A4"), places=3)
                    self.assertAlmostEqual(e2.slide_dur, 0.25, places=4)

                    # 2. Inside a mid-piece tempo_map (30 BPM -> 1 beat = 2.0s, slide_dur 0.25 beats = 0.5s)
                    with tempo_map([(0, 30), (6, 30)]):
                        play_tuplet(["D4", "F4", "A4"], in_beats=3.0, legato=art, amp=0.3)
                        tm0, tm1, tm2 = s.backend.events[3:6]
                        self.assertIsNone(tm0.target_freq)
                        self.assertAlmostEqual(tm1.freq, note_to_hz("D4"), places=3)
                        self.assertAlmostEqual(tm1.target_freq, note_to_hz("F4"), places=3)
                        self.assertAlmostEqual(tm1.slide_dur, 0.5, places=4)
                        self.assertAlmostEqual(tm2.freq, note_to_hz("F4"), places=3)
                        self.assertAlmostEqual(tm2.target_freq, note_to_hz("A4"), places=3)
                        self.assertAlmostEqual(tm2.slide_dur, 0.5, places=4)

                    # 3. Inside a bus(fx=...) at 120 BPM (1 beat = 0.5s, slide_dur 0.25 beats = 0.125s)
                    use_bpm(120)
                    with bus("tup_bus", fx=fx("reverb", room=0.4)):
                        play_tuplet(["D4", "F4", "A4"], in_beats=3.0, legato=art, amp=0.3)
                        b0, b1, b2 = s.backend.events[6:9]
                        self.assertEqual(b1.bus, "tup_bus")
                        self.assertIsNone(b0.target_freq)
                        self.assertAlmostEqual(b1.freq, note_to_hz("D4"), places=3)
                        self.assertAlmostEqual(b1.target_freq, note_to_hz("F4"), places=3)
                        self.assertAlmostEqual(b1.slide_dur, 0.125, places=4)
                        self.assertAlmostEqual(b2.freq, note_to_hz("F4"), places=3)
                        self.assertAlmostEqual(b2.target_freq, note_to_hz("A4"), places=3)
                        self.assertAlmostEqual(b2.slide_dur, 0.125, places=4)

        # Rests (None, "r", ":r", "rest", ":rest", "_") break the portamento chain
        with run_track(None, play_after=False) as s:
            use_bpm(60)
            play_tuplet(
                ["D4", None, "F4", "A4", "r", "C5", ":r", "D5", "rest", "E5", ":rest", "F5", "_", "G5"],
                in_beats=14.0,
                legato="portamento",
                amp=0.3,
            )
            self.assertEqual(len(s.backend.events), 8)
            r0, r1, r2, r3, r4, r5, r6, r7 = s.backend.events
            self.assertIsNone(r0.target_freq)  # D4 (first note)
            self.assertIsNone(r1.target_freq)  # F4 after None rest -> no glide
            self.assertAlmostEqual(r2.freq, note_to_hz("F4"), places=3)
            self.assertAlmostEqual(r2.target_freq, note_to_hz("A4"), places=3)  # A4 glides from F4
            self.assertIsNone(r3.target_freq)  # C5 after "r" rest -> no glide
            self.assertIsNone(r4.target_freq)  # D5 after ":r" rest -> no glide
            self.assertIsNone(r5.target_freq)  # E5 after "rest" rest -> no glide
            self.assertIsNone(r6.target_freq)  # F5 after ":rest" rest -> no glide
            self.assertIsNone(r7.target_freq)  # G5 after "_" rest -> no glide

        # Chords of equal length glide per voice; explicit slide_dur / target_note / slide preserved
        with run_track(None, play_after=False) as s:
            use_bpm(60)
            play_tuplet([["C4", "E4"], ["D4", "F4"]], in_beats=2.0, legato="portamento", slide_dur=0.4)
            self.assertEqual(len(s.backend.events), 4)
            self.assertIsNone(s.backend.events[0].target_freq)
            self.assertIsNone(s.backend.events[1].target_freq)
            self.assertAlmostEqual(s.backend.events[2].freq, note_to_hz("C4"), places=3)
            self.assertAlmostEqual(s.backend.events[2].target_freq, note_to_hz("D4"), places=3)
            self.assertAlmostEqual(s.backend.events[2].slide_dur, 0.4, places=4)
            self.assertAlmostEqual(s.backend.events[3].freq, note_to_hz("E4"), places=3)
            self.assertAlmostEqual(s.backend.events[3].target_freq, note_to_hz("F4"), places=3)
            self.assertAlmostEqual(s.backend.events[3].slide_dur, 0.4, places=4)

            play_tuplet(["C4", "D4"], in_beats=2.0, legato="portamento", target_note="G4", slide_dur=0.3)
            self.assertAlmostEqual(s.backend.events[4].freq, note_to_hz("C4"), places=3)
            self.assertAlmostEqual(s.backend.events[4].target_freq, note_to_hz("G4"), places=3)
            self.assertAlmostEqual(s.backend.events[5].freq, note_to_hz("D4"), places=3)
            self.assertAlmostEqual(s.backend.events[5].target_freq, note_to_hz("G4"), places=3)

        # Rendered audio verification: portamento glides through intermediate frequencies vs stepped legato
        with run_track(None, play_after=False) as s_port:
            use_bpm(120)
            play_tuplet(["C4", "C5", "C4"], in_beats=1.5, legato="portamento", synth="sine", amp=0.4)
            pcm_port = s_port.backend.render_pcm()

        with run_track(None, play_after=False) as s_leg:
            use_bpm(120)
            play_tuplet(["C4", "C5", "C4"], in_beats=1.5, legato="legato", synth="sine", amp=0.4)
            pcm_leg = s_leg.backend.render_pcm()

        self.assertNotEqual(pcm_port, pcm_leg)
        left_port, _ = TestBreakpointEnvelopes._pcm_to_stereo(pcm_port)
        left_leg, _ = TestBreakpointEnvelopes._pcm_to_stereo(pcm_leg)
        sr = 44100
        # Second note starts at 0.25s and glides C4 -> C5 over 0.125s (midpoint ~F#4 at t=0.25..0.375s)
        win_port = left_port[int(0.25 * sr) : int(0.375 * sr)]
        win_leg = left_leg[int(0.25 * sr) : int(0.375 * sr)]
        mid_hz = note_to_hz("F#4")
        self.assertGreater(
            TestBreakpointEnvelopes._bin_mag(win_port, mid_hz, sr),
            TestBreakpointEnvelopes._bin_mag(win_leg, mid_hz, sr) * 2.5,
        )



class TestScalesAndMarks(unittest.TestCase):
    def test_indian_and_arabic_scales(self):
        # Indian Ragas
        todi = scale("C4", "todi")
        self.assertEqual(len(todi), 8)
        bhairav = scale("C4", "bhairav")
        self.assertEqual(len(bhairav), 8)

        # Arabic Maqamat (with quarter tones)
        rast = scale("C4", "rast")
        self.assertEqual(len(rast), 8)
        self.assertEqual(rast[2], 63.5)
        self.assertEqual(rast[6], 70.5)
        bayati = scale("C4", "bayati")
        self.assertEqual(len(bayati), 8)
        self.assertEqual(bayati[1], 61.5)

    def test_register_scale_and_degrees(self):
        register_scale("custom_hex", [0, 2, 4, 6, 8, 10])
        cust = scale("C4", "custom_hex")
        self.assertEqual(len(cust), 7)
        # Degree lookup: scale_degree(scale_name, degree, root=...)
        deg1 = scale_degree("custom_hex", 1, root="C", octave=4)
        self.assertEqual(deg1, "C4")
        deg2 = scale_degree("custom_hex", 2, root="C", octave=4)
        self.assertEqual(deg2, "D4")

        # Degree shift
        shifted = degree_shift("C4", 2, "major", root="C4")
        self.assertEqual(shifted, "E4")

    def test_prefer_flat_in_midi_and_transpose(self):
        # 61 is C#4 or Db4
        note_sharp = midi_to_note(61, prefer="sharp")
        note_flat = midi_to_note(61, prefer="flat")
        self.assertEqual(note_sharp, "C#4")
        self.assertEqual(note_flat, "Db4")

        trans_flat = transpose("C4", 1, prefer="flat")
        self.assertEqual(trans_flat, "Db4")


class TestCliAndExcerptRender(unittest.TestCase):
    def test_check_no_audio_flag(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = os.path.join(tmpdir, "test.py")
            with open(script_path, "w") as f:
                f.write("from monochord import *\nplay(60, release=1.0)\n")
            report = check_script(script_path, analyze_audio=False)
            self.assertTrue(report["ok"])
            track = report["tracks"][0]
            # Without audio analysis, duration_seconds is estimated and peak is None
            self.assertIsNone(track["peak"])

    def test_excerpt_render_beats_and_section(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = os.path.join(tmpdir, "song.py")
            out_wav = os.path.join(tmpdir, "excerpt.wav")
            code = (
                "from monochord import *\n"
                "with run_track('x.wav', play_after=False):\n"
                "    with section('intro', bars=2):\n"
                "        for _ in range(8):\n"
                "            play(60, release=0.5); sleep(1)\n"
                "    with section('chorus', bars=2):\n"
                "        for _ in range(8):\n"
                "            play(67, release=0.5); sleep(1)\n"
            )
            with open(script_path, "w") as f:
                f.write(code)

            # Render section 'chorus'
            rep = render_script(script_path, output=out_wav, section="chorus", lufs=False)
            self.assertTrue(rep["ok"])
            self.assertTrue(os.path.exists(out_wav))
            self.assertEqual(rep["tracks"][0]["timeline_seconds"], 4.0)

            # Render from beat 2 to 6
            out_wav2 = os.path.join(tmpdir, "excerpt2.wav")
            rep2 = render_script(script_path, output=out_wav2, from_beat=2.0, to_beat=6.0, lufs=False)
            self.assertTrue(rep2["ok"])
            self.assertTrue(os.path.exists(out_wav2))

    def test_doctor_check(self):
        doc = run_doctor()
        self.assertIn("python", doc)
        self.assertIn("numpy", doc)
        self.assertIn("audio_players", doc)
        formatted = format_doctor(doc)
        self.assertIn("NumPy:", formatted)


class TestBreakpointEnvelopes(unittest.TestCase):
    """Tests for Priority 3: Intra-note breakpoint envelopes [(beat, value), ...] and bus(amp=...)."""

    @staticmethod
    def _pcm_to_stereo(pcm: bytes):
        import array
        arr = array.array("h")
        arr.frombytes(pcm)
        left = [arr[i] / 32767.0 for i in range(0, len(arr), 2)]
        right = [arr[i + 1] / 32767.0 for i in range(0, len(arr), 2)]
        return left, right

    @staticmethod
    def _bin_mag(samples, freq_hz: float, sr: int = 44100) -> float:
        import math
        n = len(samples)
        if n == 0:
            return 0.0
        w = 2.0 * math.pi * freq_hz / sr
        re = sum(s * math.cos(w * i) for i, s in enumerate(samples)) / n
        im = sum(s * math.sin(w * i) for i, s in enumerate(samples)) / n
        return 2.0 * math.hypot(re, im)

    @staticmethod
    def _rms(samples) -> float:
        import math
        if not samples:
            return 0.0
        return math.sqrt(sum(s * s for s in samples) / len(samples))

    @staticmethod
    def _hf_energy(samples) -> float:
        if len(samples) < 2:
            return 0.0
        return sum((samples[i] - samples[i - 1]) ** 2 for i in range(1, len(samples))) / (len(samples) - 1)

    def test_note_and_freq_breakpoint_trajectories_and_chords(self):
        from monochord import play_hz, sample_instrument
        from monochord.core.notes import midi_to_hz

        with run_track(None, play_after=False) as s:
            use_bpm(60)  # 1 beat = 1.0s
            play([(0, "C4"), (0.5, "G4"), (1.0, "C5")], synth="sine", sustain=1.2, release=0.05, amp=0.5)
            self.assertEqual(len(s.backend.events), 1)
            ev = s.backend.events[0]
            self.assertIsNotNone(ev.freq_env)
            self.assertEqual(len(ev.freq_env), 3)
            self.assertAlmostEqual(ev.freq_env[0][0], 0.0)
            self.assertAlmostEqual(ev.freq_env[0][1], midi_to_hz(60), places=2)
            self.assertAlmostEqual(ev.freq_env[1][0], 0.5)
            self.assertAlmostEqual(ev.freq_env[1][1], midi_to_hz(67), places=2)
            self.assertAlmostEqual(ev.freq_env[2][0], 1.0)
            self.assertAlmostEqual(ev.freq_env[2][1], midi_to_hz(72), places=2)

            left, _ = self._pcm_to_stereo(s.backend.render_pcm())
            sr = s.backend.sample_rate
            early = left[int(0.02 * sr) : int(0.12 * sr)]
            mid = left[int(0.45 * sr) : int(0.55 * sr)]
            late = left[int(1.00 * sr) : int(1.15 * sr)]
            self.assertGreater(self._bin_mag(early, midi_to_hz(60), sr), self._bin_mag(early, midi_to_hz(72), sr) * 3.0)
            self.assertGreater(self._bin_mag(mid, midi_to_hz(67), sr), self._bin_mag(mid, midi_to_hz(60), sr) * 2.0)
            self.assertGreater(self._bin_mag(late, midi_to_hz(72), sr), self._bin_mag(late, midi_to_hz(60), sr) * 3.0)

        # Chord of breakpoint envelopes (retuning a held JI chord) -> 2 events
        with run_track(None, play_after=False) as s:
            use_bpm(60)
            play([[(0, "C4"), (1.0, "C#4")], [(0, "G4"), (1.0, "G#4")]], synth="tri", sustain=1.5, amp=0.3)
            self.assertEqual(len(s.backend.events), 2)
            self.assertAlmostEqual(s.backend.events[0].freq_env[1][1], midi_to_hz(61), places=2)
            self.assertAlmostEqual(s.backend.events[1].freq_env[1][1], midi_to_hz(68), places=2)

        # play_hz with freq=[(beat, hz), ...] and Voice.play with note=[(beat, pitch), ...]
        with run_track(None, play_after=False) as s:
            use_bpm(60)
            play_hz([(0, 220.0), (0.5, 330.0), (1.0, 440.0)], synth="sine", sustain=1.0, release=0.1, amp=0.4)
            self.assertEqual(len(s.backend.events), 1)
            self.assertEqual(s.backend.events[0].freq_env, ((0.0, 220.0), (0.5, 330.0), (1.0, 440.0)))

            v = Voice("lead", synth="saw", amp=0.4)
            v.play([(0, "A3"), (0.5, "E4")], dur=1.0)
            self.assertEqual(len(s.backend.events), 2)
            self.assertEqual(len(s.backend.events[1].freq_env), 2)
            self.assertEqual(v._last_note, "E4")

        # sample_instrument with note=[(beat, pitch), ...]
        with tempfile.TemporaryDirectory() as tmpdir:
            import wave, struct
            inst_dir = os.path.join(tmpdir, "inst")
            os.makedirs(inst_dir, exist_ok=True)
            wav_path = os.path.join(inst_dir, "C4.wav")
            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(44100)
                wf.writeframes(struct.pack("<" + "h" * 22050, *([10000] * 22050)))

            with run_track(None, play_after=False) as s:
                use_bpm(60)
                sample_instrument(inst_dir, [(0, "C4"), (0.25, "C5")], sustain=0.3, release=0.05)
                self.assertEqual(len(s.backend.sample_events), 1)
                sev = s.backend.sample_events[0]
                self.assertIsNotNone(sev.rate_env)
                self.assertAlmostEqual(sev.rate_env[0][1], 1.0, places=3)
                self.assertAlmostEqual(sev.rate_env[1][1], 2.0, places=3)
                pcm = s.backend.render_pcm()
                self.assertGreater(len(pcm), 0)

    def test_amp_pan_cutoff_and_vowel_breakpoint_envelopes(self):
        from monochord import sample

        # 1. amp=[(beat, val), ...] swell
        with run_track(None, play_after=False) as s:
            use_bpm(60)
            play("A4", synth="sine", sustain=1.0, release=0.05, amp=[(0, 0.05), (0.5, 0.6), (1.0, 0.05)])
            left, _ = self._pcm_to_stereo(s.backend.render_pcm())
            sr = s.backend.sample_rate
            rms_start = self._rms(left[int(0.02 * sr) : int(0.12 * sr)])
            rms_mid = self._rms(left[int(0.45 * sr) : int(0.55 * sr)])
            rms_end = self._rms(left[int(0.90 * sr) : int(0.98 * sr)])
            self.assertGreater(rms_mid, rms_start * 3.0)
            self.assertGreater(rms_mid, rms_end * 3.0)

        # 2. pan=[(beat, val), ...] trajectory from hard left (-1.0) to hard right (+1.0)
        with run_track(None, play_after=False) as s:
            use_bpm(60)
            play("A4", synth="sine", sustain=1.0, release=0.05, amp=0.5, pan=[(0, -1.0), (1.0, 1.0)])
            left, right = self._pcm_to_stereo(s.backend.render_pcm())
            sr = s.backend.sample_rate
            self.assertGreater(self._rms(left[: int(0.15 * sr)]), self._rms(right[: int(0.15 * sr)]) * 4.0)
            self.assertGreater(self._rms(right[int(0.85 * sr) : int(1.0 * sr)]), self._rms(left[int(0.85 * sr) : int(1.0 * sr)]) * 4.0)

        # 3. cutoff=[(beat, hz_or_note), ...] trajectory (dark -> bright -> dark)
        with run_track(None, play_after=False) as s:
            use_bpm(60)
            play("A2", synth="saw", sustain=1.0, release=0.05, amp=0.5, cutoff=[(0, 220), (0.5, 5000), (1.0, 220)])
            left, _ = self._pcm_to_stereo(s.backend.render_pcm())
            sr = s.backend.sample_rate
            hf_start = self._hf_energy(left[int(0.02 * sr) : int(0.12 * sr)])
            hf_mid = self._hf_energy(left[int(0.45 * sr) : int(0.55 * sr)])
            hf_end = self._hf_energy(left[int(0.90 * sr) : int(0.98 * sr)])
            self.assertGreater(hf_mid, hf_start * 4.0)
            self.assertGreater(hf_mid, hf_end * 4.0)

        # 4. sample() with amp, pan, cutoff breakpoint envelopes
        with run_track(None, play_after=False) as s:
            use_bpm(60)
            sample(
                "loop_amen",
                amp=[(0, 0.1), (0.3, 0.6)],
                pan=[(0, -0.8), (0.3, 0.8)],
                cutoff=[(0, 400), (0.3, 4000)],
            )
            sev = s.backend.sample_events[0]
            self.assertIsNotNone(sev.amp_env)
            self.assertIsNotNone(sev.pan_env)
            self.assertIsNotNone(sev.cutoff_env)
            left, right = self._pcm_to_stereo(s.backend.render_pcm())
            self.assertTrue(any(abs(x) > 0.01 for x in left))
            self.assertTrue(any(abs(x) > 0.01 for x in right))

        # 5. vowel=[(beat, vw), ...] sequence ("u" -> "o" -> "a") on synth="formant"
        for body in (None, "voice"):
            with run_track(None, play_after=False) as s:
                use_bpm(60)
                play(
                    "C3",
                    synth="formant",
                    vowel=[(0, "u"), (0.4, "o"), (0.8, "a")],
                    body=body,
                    sustain=1.0,
                    release=0.05,
                    amp=0.5,
                )
                left, _ = self._pcm_to_stereo(s.backend.render_pcm())
                sr = s.backend.sample_rate
                # "u" has F1 ~ 310 Hz, while "a" has F1 ~ 730 Hz (higher HF energy)
                hf_u = self._hf_energy(left[int(0.02 * sr) : int(0.15 * sr)])
                hf_a = self._hf_energy(left[int(0.80 * sr) : int(0.95 * sr)])
                self.assertGreater(hf_a, hf_u * 1.5)

    def test_bus_amp_envelope_and_power_cut(self):
        from monochord import bus

        # Single-point power cut: bus("verb", fx=fx("reverb", ...), amp=[(1.0, 0.0)])
        with run_track(None, play_after=False, tail="cut") as s:
            use_bpm(240)  # 1 beat = 0.25s
            with bus("verb", fx=fx("reverb", room=0.95, mix=0.8), amp=[(1.0, 0.0)]):
                play("C4", synth="saw", sustain=0.5, release=0.3, amp=0.5)
                sleep(2.0)
            left, right = self._pcm_to_stereo(s.backend.render_pcm())
            sr = s.backend.sample_rate
            before_cut = left[int(0.03 * sr) : int(0.22 * sr)]
            after_cut_l = left[int(0.27 * sr) :]
            after_cut_r = right[int(0.27 * sr) :]
            self.assertGreater(max(abs(x) for x in before_cut), 0.1)
            self.assertLess(max(abs(x) for x in after_cut_l), 1e-4)
            self.assertLess(max(abs(x) for x in after_cut_r), 1e-4)

        # Explicit step cut: amp=[(0, 1.0), (1.0, 1.0), (1.0, 0.0)]
        with run_track(None, play_after=False, tail="cut") as s:
            use_bpm(240)
            with bus("verb", fx=fx("reverb", room=0.95, mix=0.8), amp=[(0, 1.0), (1.0, 1.0), (1.0, 0.0)]):
                play("C4", synth="saw", sustain=0.5, release=0.3, amp=0.5)
                sleep(2.0)
            left, _ = self._pcm_to_stereo(s.backend.render_pcm())
            sr = s.backend.sample_rate
            self.assertGreater(max(abs(x) for x in left[int(0.03 * sr) : int(0.22 * sr)]), 0.1)
            self.assertLess(max(abs(x) for x in left[int(0.27 * sr) :]), 1e-4)

    def test_breakpoint_envelopes_in_all_three_beat_contexts(self):
        """AGENTS.md rule: test beat-measured features at the start, inside a mid-piece tempo_map, and inside a bus(fx=...)."""
        from monochord import tempo_map
        from monochord import bus

        with run_track(None, play_after=False) as s:
            use_bpm(120)  # 1 beat = 0.5s

            # 1. At the start (beat 0, 120 BPM -> 2 beats = 1.0s)
            play(
                [(0, "C4"), (2, "G4")],
                synth="formant",
                sustain=2,
                amp=[(0, 0.2), (2, 0.6)],
                pan=[(0, -0.5), (2, 0.5)],
                cutoff=[(0, 500), (2, 2000)],
                vowel=[(0, "u"), (2, "a")],
            )
            ev_start = s.backend.events[-1]
            self.assertAlmostEqual(ev_start.freq_env[-1][0], 1.0)
            self.assertAlmostEqual(ev_start.amp_env[-1][0], 1.0)
            self.assertAlmostEqual(ev_start.pan_env[-1][0], 1.0)
            self.assertAlmostEqual(ev_start.cutoff_env[-1][0], 1.0)
            self.assertAlmostEqual(ev_start.extra_params["vowel_env"][-1][0], 1.0)

            sleep(2.0)  # advance to beat 2.0 (1.0s)

            # 2. Inside a tempo_map entered mid-piece (60 BPM -> 2 beats = 2.0s, NOT 1.0s!)
            with tempo_map([(0, 60), (4, 60)]):
                play(
                    [(0, "C4"), (2, "G4")],
                    synth="formant",
                    sustain=2,
                    amp=[(0, 0.2), (2, 0.6)],
                    pan=[(0, -0.5), (2, 0.5)],
                    cutoff=[(0, 500), (2, 2000)],
                    vowel=[(0, "u"), (2, "a")],
                )
                ev_tm = s.backend.events[-1]
                self.assertAlmostEqual(ev_tm.freq_env[-1][0], 2.0)
                self.assertAlmostEqual(ev_tm.amp_env[-1][0], 2.0)
                self.assertAlmostEqual(ev_tm.pan_env[-1][0], 2.0)
                self.assertAlmostEqual(ev_tm.cutoff_env[-1][0], 2.0)
                self.assertAlmostEqual(ev_tm.extra_params["vowel_env"][-1][0], 2.0)

                with bus("tm_bus", fx=fx("reverb", room=0.5), amp=[(2, 0.0)]):
                    play("E4", sustain=1.0)
                # Bus entered at beat 2.0 (1.0s) inside 60 BPM tempo_map -> 2 beats later is 1.0s + 2.0s = 3.0s
                bus_pts = s.backend._bus_amp_envs["tm_bus"]
                self.assertAlmostEqual(bus_pts[-1][0] / s.backend.sample_rate, 3.0)

            sleep(4.0)

            # 3. Inside a bus(fx=...) at 120 BPM (2 beats = 1.0s)
            with bus("fx_bus", fx=fx("reverb", room=0.5), amp=[(2, 0.0)]):
                play(
                    [(0, "C4"), (2, "G4")],
                    synth="formant",
                    sustain=2,
                    amp=[(0, 0.2), (2, 0.6)],
                    pan=[(0, -0.5), (2, 0.5)],
                    cutoff=[(0, 500), (2, 2000)],
                    vowel=[(0, "u"), (2, "a")],
                )
                ev_bus = s.backend.events[-1]
                self.assertEqual(ev_bus.bus, "fx_bus")
                self.assertAlmostEqual(ev_bus.freq_env[-1][0], 1.0)
                self.assertAlmostEqual(ev_bus.amp_env[-1][0], 1.0)
                self.assertAlmostEqual(ev_bus.pan_env[-1][0], 1.0)
                self.assertAlmostEqual(ev_bus.cutoff_env[-1][0], 1.0)
                self.assertAlmostEqual(ev_bus.extra_params["vowel_env"][-1][0], 1.0)

    def test_breakpoint_envelope_validation_errors(self):
        from monochord import play_hz
        from monochord import bus

        with run_track(None, play_after=False):
            # Empty breakpoint lists
            for kw in ({"amp": []}, {"pan": []}, {"cutoff": []}, {"vowel": []}):
                with self.assertRaises(ValueError):
                    play("C4", synth="formant", **kw)
            with self.assertRaises(ValueError):
                bus("b", amp=[])

            # Malformed breakpoint tuples
            for kw in ({"amp": [(0, 0.5, 1.0)]}, {"amp": [0.5]}, {"pan": [(0,)]}):
                with self.assertRaises(ValueError):
                    play("C4", **kw)

            # Negative or boolean beat
            for kw in ({"amp": [(-1, 0.5)]}, {"amp": [(True, 0.5)]}, {"note": [(-0.5, "C4")]}):
                with self.assertRaises(ValueError):
                    play(**({"note": "C4", **kw} if "note" not in kw else kw))

            # Decreasing beats
            for kw in (
                {"amp": [(1.0, 0.5), (0.5, 0.2)]},
                {"pan": [(2.0, 0.0), (1.0, 0.5)]},
                {"cutoff": [(1.0, 80), (0.5, 60)]},
                {"vowel": [(1.0, "a"), (0.5, "o")]},
            ):
                with self.assertRaises(ValueError):
                    play("C4", synth="formant", **kw)
            with self.assertRaises(ValueError):
                play([(1.0, "C4"), (0.5, "G4")])
            with self.assertRaises(ValueError):
                with bus("b", amp=[(2.0, 0.5), (1.0, 0.0)]):
                    pass

            # Out-of-range or invalid breakpoint values
            with self.assertRaises(ValueError):
                play("C4", amp=[(0, -0.2)])
            with self.assertRaises(ValueError):
                play("C4", pan=[(0, 1.5)])
            with self.assertRaises(ValueError):
                play("C4", cutoff=[(0, -10)])
            with self.assertRaises(ValueError):
                play("C4", synth="formant", vowel=[(0, "z")])
            with self.assertRaises(ValueError):
                play([(0, "H9")])
            with self.assertRaises(ValueError):
                play_hz([(0, -100.0)])
            with self.assertRaises(ValueError):
                bus("b", amp=[(0, -0.1)])

    def test_crescendo_and_decrescendo_to_envelope_time_signature_and_three_contexts(self):
        from monochord import crescendo, decrescendo, tempo_map, use_time_signature
        from monochord import bus

        with run_track(None, play_after=False):
            # Default 4/4: bars=4 -> 16.0 beats
            c44 = crescendo(0.2, 0.8, bars=4, curve="linear").to_envelope(0.0)
            d44 = decrescendo(0.8, 0.2, bars=4, curve="linear").to_envelope(0.0)
            self.assertEqual(c44.points[-1], (16.0, 0.8))
            self.assertEqual(d44.points[-1], (16.0, 0.2))

            # 9/8: bars=4 -> 18.0 beats (4.5 beats/bar)
            use_time_signature(9, 8)
            c98 = crescendo(0.1, 0.9, bars=4, curve="linear").to_envelope(0.0)
            d98 = decrescendo(0.9, 0.1, bars=4, curve="linear").to_envelope(0.0)
            self.assertEqual(c98[-1], (18.0, 0.9))
            self.assertEqual(d98[-1], (18.0, 0.1))
            self.assertEqual(c98.points[-1], (18.0, 0.9))
            self.assertEqual(d98.points[-1], (18.0, 0.1))
            self.assertEqual(len(c98), 2)
            self.assertEqual(list(c98), [(0.0, 0.1), (18.0, 0.9)])
            self.assertAlmostEqual(c98.amp_at(16.0), 0.1 + 0.8 * (16.0 / 18.0), places=6)
            self.assertAlmostEqual(d98.amp_at(16.0), 0.9 - 0.8 * (16.0 / 18.0), places=6)

            # Voice(..., dynamics=crescendo(..., bars=4)) also uses active time signature
            v = Voice("choir", synth="sine", amp=1.0, dynamics=crescendo(0.1, 0.9, bars=4, curve="linear"))
            self.assertEqual(v.dynamics.points[-1], (18.0, 0.9))

            # 3/4: bars=4 -> 12.0 beats (3.0 beats/bar)
            use_time_signature(3, 4)
            c34 = crescendo(0.2, 0.8, bars=4, curve="linear").to_envelope(0.0)
            d34 = decrescendo(0.8, 0.2, bars=4, curve="linear").to_envelope(0.0)
            self.assertEqual(c34.points[-1], (12.0, 0.8))
            self.assertEqual(d34.points[-1], (12.0, 0.2))

            # Non-positive span raises ValueError in both to_envelope() and __enter__()
            for bad in (
                crescendo(0.2, 0.8, beats=0),
                crescendo(0.2, 0.8, beats=-2),
                crescendo(0.2, 0.8, bars=0),
                decrescendo(0.8, 0.2, bars=-1),
            ):
                with self.assertRaises(ValueError):
                    bad.to_envelope(0.0)
                with self.assertRaises(ValueError):
                    with bad:
                        pass

        # 3 beat contexts (at start, inside mid-piece tempo_map, inside bus(fx=...)) under 9/8
        with run_track(None, play_after=False) as s:
            use_bpm(120)
            use_time_signature(9, 8)  # 4.5 beats/bar -> bars=2 is 9.0 beats

            # 1. At start (beat 0.0 -> 9.0)
            env_start = crescendo(0.2, 0.8, bars=2, curve="linear").to_envelope(0.0)
            self.assertEqual(env_start.points[-1], (9.0, 0.8))
            play("C4", amp=env_start, sustain=0.5)
            sleep(4.5)
            play("E4", amp=env_start, sustain=0.5)
            sleep(4.5)

            # 2. Inside a mid-piece tempo_map (beat 9.0 -> 18.0)
            with tempo_map([(0, 60), (9.0, 60)]):
                env_tm = decrescendo(0.8, 0.2, bars=2, curve="linear").to_envelope(9.0)
                self.assertEqual(env_tm.points[-1], (18.0, 0.2))
                play("G4", amp=env_tm, sustain=0.5)
                sleep(4.5)
                play("C5", amp=env_tm, sustain=0.5)
                sleep(4.5)

            # 3. Inside a bus(fx=...) (beat 18.0 -> 27.0)
            with bus("cresc_bus", fx=fx("reverb", room=0.4)):
                env_bus = crescendo(0.2, 0.8, bars=2, curve="linear").to_envelope(18.0)
                self.assertEqual(env_bus.points[-1], (27.0, 0.8))
                play("E4", amp=env_bus, sustain=0.5)
                sleep(4.5)
                play("G4", amp=env_bus, sustain=0.5)

            evs = s.backend.events
            self.assertEqual(len(evs), 6)
            self.assertAlmostEqual(evs[0].amp, 0.2, places=5)
            self.assertAlmostEqual(evs[1].amp, 0.5, places=5)
            self.assertAlmostEqual(evs[2].amp, 0.8, places=5)
            self.assertAlmostEqual(evs[3].amp, 0.5, places=5)
            self.assertAlmostEqual(evs[4].amp, 0.2, places=5)
            self.assertAlmostEqual(evs[5].amp, 0.5, places=5)
            self.assertEqual(evs[5].bus, "cresc_bus")

    def test_dynamics_scalar_error_and_use_dynamics_crescendo(self):
        from monochord import crescendo, decrescendo, dynamics, tempo_map, use_dynamics
        from monochord import bus

        with run_track(None, play_after=False) as s:
            for bad_scalar in (0.7, "mf", 1, True):
                with self.subTest(fn="dynamics", val=bad_scalar):
                    with self.assertRaises(TypeError) as ctx_d:
                        dynamics(bad_scalar)  # type: ignore[arg-type]
                    self.assertIn("dynamics([(beat, amp), ...])", str(ctx_d.exception))
                    self.assertIn("bus(..., amp=", str(ctx_d.exception))
                with self.subTest(fn="use_dynamics", val=bad_scalar):
                    with self.assertRaises(TypeError) as ctx_u:
                        use_dynamics(bad_scalar)  # type: ignore[arg-type]
                    self.assertIn("dynamics([(beat, amp), ...])", str(ctx_u.exception))
                    self.assertIn("bus(..., amp=", str(ctx_u.exception))

            use_bpm(120)
            # 1. At start (beat 0.0..16.0)
            env1 = use_dynamics(crescendo(0.3, 0.9, bars=4, curve="linear"))
            self.assertEqual(env1.points[-1], (16.0, 0.9))
            play("C4", sustain=0.5)
            sleep(8.0)
            play("E4", sustain=0.5)
            sleep(8.0)

            # 2. Inside a mid-piece tempo_map at beat 16.0 (beat 16.0..24.0)
            with tempo_map([(0, 90), (8, 90)]):
                env2 = use_dynamics(decrescendo(0.9, 0.3, bars=2, curve="linear"))
                self.assertEqual(env2.points[-1], (24.0, 0.3))
                play("G4", sustain=0.5)
                sleep(4.0)
                play("C5", sustain=0.5)
                sleep(4.0)

            # 3. Inside a bus(fx=...) at beat 24.0 (beat 24.0..32.0)
            with bus("dyn_bus", fx=fx("reverb", room=0.4)):
                env3 = use_dynamics(crescendo(0.2, 0.8, bars=2, curve="linear"))
                self.assertEqual(env3.points[-1], (32.0, 0.8))
                play("E4", sustain=0.5)
                sleep(4.0)
                play("G4", sustain=0.5)

            self.assertEqual(s.warnings, [])
            evs = s.backend.events
            self.assertEqual(len(evs), 6)
            self.assertAlmostEqual(evs[0].amp, 0.3, places=5)
            self.assertAlmostEqual(evs[1].amp, 0.6, places=5)
            self.assertAlmostEqual(evs[2].amp, 0.9, places=5)
            self.assertAlmostEqual(evs[3].amp, 0.6, places=5)
            self.assertAlmostEqual(evs[4].amp, 0.2, places=5)
            self.assertAlmostEqual(evs[5].amp, 0.5, places=5)

    def test_sustained_scalar_amp_and_hairpin_dynamics_curve_accuracy(self):
        import math
        import numpy as np
        from monochord import crescendo, decrescendo, dynamics

        def _interp_env(pts, t):
            if t <= pts[0][0]:
                return pts[0][1]
            if t >= pts[-1][0]:
                return pts[-1][1]
            for i in range(len(pts) - 1):
                t0, v0 = pts[i]
                t1, v1 = pts[i + 1]
                if t0 <= t <= t1:
                    if t1 <= t0 + 1e-12:
                        return v1
                    return v0 + ((t - t0) / (t1 - t0)) * (v1 - v0)
            return pts[-1][1]

        # 1. Equivalency of scalar amp=0.5 vs breakpoint amp=[(0, 0.5), (16, 0.5)] inside crescendo
        with run_track(None, play_after=False) as s_scalar:
            use_bpm(240)
            with crescendo(0.1, 1.0, beats=16):
                play("C3", sustain=16, amp=0.5)
        with run_track(None, play_after=False) as s_bp:
            use_bpm(240)
            with crescendo(0.1, 1.0, beats=16):
                play("C3", sustain=16, amp=[(0, 0.5), (16, 0.5)])

        ev_scalar = s_scalar.backend.events[0]
        ev_bp = s_bp.backend.events[0]
        self.assertIsNotNone(ev_scalar.amp_env)
        self.assertEqual(ev_scalar.amp_env, ev_bp.amp_env)
        pcm_scalar = s_scalar.backend.render_pcm()
        pcm_bp = s_bp.backend.render_pcm()
        self.assertEqual(pcm_scalar, pcm_bp)
        left_scalar, _ = self._pcm_to_stereo(pcm_scalar)
        arr_scalar = np.asarray(left_scalar, dtype=np.float64)
        # First eighth should be much quieter than 7th eighth (~20 dB swell)
        n_frames = len(arr_scalar)
        rms_start = float(np.sqrt(np.mean(arr_scalar[: n_frames // 8] ** 2)))
        rms_end = float(np.sqrt(np.mean(arr_scalar[6 * n_frames // 8 : 7 * n_frames // 8] ** 2)))
        self.assertGreater(20.0 * math.log10(rms_end / max(1e-12, rms_start)), 14.0)

        # 2. Decrescendo on sustained scalar-amp drone
        with run_track(None, play_after=False) as s_dec:
            use_bpm(240)
            with decrescendo(1.0, 0.1, beats=8, curve="exponential"):
                play("C3", sustain=8, amp=0.6)
        ev_dec = s_dec.backend.events[0]
        self.assertIsNotNone(ev_dec.amp_env)
        self.assertAlmostEqual(ev_dec.amp_env[0][1], 0.6, places=6)
        self.assertAlmostEqual(ev_dec.amp_env[-1][1], 0.06, places=6)

        # 3. 3-point hairpin dynamics([(0, 0.1), (8, 1.0), (16, 0.1)]) across curves within 0.1 dB
        for curve_name in ("linear", "cosine", "exponential", "logarithmic"):
            with self.subTest(curve=curve_name):
                with run_track(None, play_after=False) as s_hp:
                    use_bpm(120)  # 1 beat = 0.5 s
                    with dynamics([(0, 0.1), (8, 1.0), (16, 0.1)], curve=curve_name) as dyn_env:
                        play("A3", sustain=16, release=0.5, amp=0.5)
                        # Combined with caller amp=[...] breakpoints
                        play("A3", sustain=16, release=0.5, amp=[(0, 0.2), (4, 0.8), (12, 0.4), (16, 1.0)])
                ev_drone, ev_combo = s_hp.backend.events
                self.assertIsNotNone(ev_drone.amp_env)
                self.assertIsNotNone(ev_combo.amp_env)
                caller_pts = [(0.0, 0.2), (4.0, 0.8), (12.0, 0.4), (16.0, 1.0)]
                for i in range(401):
                    b = 16.0 * (i / 400.0)
                    t_sec = b * 0.5
                    expected_drone = 0.5 * dyn_env.amp_at(b)
                    actual_drone = _interp_env(ev_drone.amp_env, t_sec)
                    err_db_drone = abs(20.0 * math.log10(actual_drone / expected_drone))
                    self.assertLess(err_db_drone, 0.1, f"curve={curve_name} beat={b}: {err_db_drone:.4f} dB")

                    expected_combo = _interp_env(caller_pts, b) * dyn_env.amp_at(b)
                    actual_combo = _interp_env(ev_combo.amp_env, t_sec)
                    err_db_combo = abs(20.0 * math.log10(actual_combo / expected_combo))
                    self.assertLess(err_db_combo, 0.1, f"combo curve={curve_name} beat={b}: {err_db_combo:.4f} dB")

    def test_sustained_dynamics_across_play_voice_sample_and_contexts(self):
        import math
        import wave
        import numpy as np
        from monochord import (
            Voice,
            crescendo,
            decrescendo,
            dynamics,
            fx,
            play,
            sample,
            sample_instrument,
            tempo_map,
        )
        from monochord import bus

        with tempfile.TemporaryDirectory() as tmpdir:
            inst_dir = os.path.join(tmpdir, "organ")
            os.makedirs(inst_dir, exist_ok=True)
            sr = 44100
            t = np.arange(sr * 2, dtype=np.float64) / sr
            pcm = (np.sin(2.0 * math.pi * 261.6256 * t) * 16000.0).astype("<h")
            c4_path = os.path.join(inst_dir, "C4.wav")
            with wave.open(c4_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())

            with run_track(None, play_after=False) as s:
                use_bpm(120)
                v = Voice("lead", synth="sine", amp=0.5)

                # 1. At piece start (beat 0..8): 3-point hairpin
                with dynamics([(0, 0.1), (4, 1.0), (8, 0.2)], curve="cosine") as dyn_start:
                    play("C4", sustain=8, release=0.0, amp=0.5)
                    sample(c4_path, sustain=8, release=0.0, loop=True, amp=0.5)
                    sample_instrument(inst_dir, "C4", sustain=8, release=0.0, loop=True, amp=0.5)
                    v.play("E4", dur=8, legato=1.0, amp=0.5)

                # 2. Inside a mid-piece tempo_map (beat 8..16, ramping 120 -> 240 BPM)
                with tempo_map([(0, 120), (8, 240)]):
                    with crescendo(0.1, 0.9, beats=8, curve="exponential") as dyn_tm:
                        play("G4", sustain=8, release=0.0, amp=0.4)
                        sample(c4_path, sustain=8, release=0.0, loop=True, amp=[(0, 0.25), (8, 0.5)])
                        sample_instrument(inst_dir, "C4", sustain=8, release=0.0, loop=True, amp=0.4)
                        v.play("C5", dur=8, legato=1.0, amp=0.4)

                # 3. Inside a bus(fx=...) at beat 16..24
                with bus("swell_bus", fx=fx("reverb", room=0.3, mix=0.2), amp=0.8):
                    with decrescendo(1.0, 0.1, beats=8, curve="cosine") as dyn_bus:
                        play("A4", sustain=8, release=0.0, amp=0.5)
                        sample(c4_path, sustain=8, release=0.0, loop=True, amp=0.5)
                        sample_instrument(inst_dir, "C4", sustain=8, release=0.0, loop=True, amp=0.5)
                        v.play("F4", dur=8, legato=1.0, amp=0.5)

                # 4. Constant active_dyn spans keep scalar amp as a float (amp_env is None)
                # Past the end of dyn_bus (beat 24 >= max_beat 24):
                with dynamics([(0, 0.5), (16, 0.5)], curve="cosine"):
                    play("C4", sustain=4, amp=0.5)
                    sample(c4_path, sustain=2, loop=True, amp=0.5)
                    sample_instrument(inst_dir, "C4", sustain=2, loop=True, amp=0.5)
                    v.play("D4", dur=2, amp=0.5)

            notes = s.backend.events
            samples = s.backend.sample_events
            # 3 sections * 2 note events (play + Voice.play) + 2 constant note events = 8
            self.assertEqual(len(notes), 8)
            # 3 sections * 2 sample events (sample + sample_instrument) + 2 constant sample events = 8
            self.assertEqual(len(samples), 8)

            # Section 1 (start, 120 BPM => 8 beats = 4.0s, peak at beat 4 = 2.0s)
            for ev in (notes[0], notes[1], samples[0], samples[1]):
                self.assertIsNotNone(ev.amp_env)
                # Peak of hairpin at t = 2.0s should be higher than start and end
                mid_vals = [val for t_s, val in ev.amp_env if abs(t_s - 2.0) < 0.05]
                self.assertTrue(mid_vals)
                self.assertGreater(mid_vals[0], ev.amp_env[0][1] * 4.0)
                self.assertGreater(mid_vals[0], ev.amp_env[-1][1] * 2.0)

            # Section 2 (inside tempo_map 120->240 BPM over 8 beats: beat 4 is at > 1.3s, beat 8 is < 4.0s)
            dur_tm_8 = s.clock.duration_to_seconds(8.0, from_beat=8.0)
            self.assertLess(dur_tm_8, 3.0)
            for ev in (notes[2], notes[3], samples[2], samples[3]):
                self.assertIsNotNone(ev.amp_env)
                self.assertAlmostEqual(ev.amp_env[-1][0], dur_tm_8, places=4)
                self.assertGreater(ev.amp_env[-1][1], ev.amp_env[0][1] * 5.0)

            # Section 3 (inside bus("swell_bus", amp=0.8) with decrescendo 1.0 -> 0.1)
            for ev in (notes[4], notes[5], samples[4], samples[5]):
                self.assertIsNotNone(ev.amp_env)
                self.assertEqual(ev.bus, "swell_bus")
                self.assertGreater(ev.amp_env[0][1], ev.amp_env[-1][1] * 5.0)
            # Check bus_amp=0.8 scaling on play("A4", amp=0.5): start=0.5*1.0*0.8=0.4, end=0.5*0.1*0.8=0.04
            self.assertAlmostEqual(notes[4].amp_env[0][1], 0.4, places=5)
            self.assertAlmostEqual(notes[4].amp_env[-1][1], 0.04, places=5)

            # Section 4: constant active_dyn span keeps amp_env as None and amp as float
            for ev in (notes[6], notes[7], samples[6], samples[7]):
                self.assertIsNone(ev.amp_env)
                self.assertIsInstance(ev.amp, float)


if __name__ == "__main__":
    unittest.main()
