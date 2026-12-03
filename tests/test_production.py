"""Unit tests for production features: sidechain, EQ, procedural generators, automation, sub-buses."""

import math
import os
import tempfile
import unittest
import wave
from array import array

from monochord.backend.base import FXNode, NoteEvent, SampleEvent
from monochord.backend.native.engine import NativeSynthBackend
from monochord.backend.native.fx import SidechainFX, EQFX, FilterFX
import numpy as np
from monochord.dsl import api
from monochord.dsl.api import (
    Session,
    bus,
    fx,
    get_session,
    in_thread,
    play,
    play_hz,
    run_track,
    sample,
    sample_instrument,
    set_session,
    sleep,
    tempo_map,
    use_bpm,
    use_synth,
    Voice,
)
from monochord.render import render_script

SR = 44100


class TestSidechainFX(unittest.TestCase):
    def test_sidechain_ducking_with_triggers(self):
        # 1-second buffer of steady sine wave
        frames = SR
        freq = 440.0
        buf_l = array("f", [0.5 * math.sin(2.0 * math.pi * freq * i / SR) for i in range(frames)])
        buf_r = array("f", [0.5 * math.sin(2.0 * math.pi * freq * i / SR) for i in range(frames)])

        sc = SidechainFX(sample_rate=SR, duck_db=-24.0, attack=0.005, release=0.1)
        # Set a trigger at 0.25 seconds
        sc.set_trigger_times([0.25])

        out_l, out_r = sc.process(buf_l, buf_r, frames)

        # Before trigger (at 0.1s), gain should be ~1.0
        idx_before = int(0.1 * SR)
        self.assertAlmostEqual(abs(out_l[idx_before]), abs(buf_l[idx_before]), delta=0.05)

        # Right after trigger at 0.26s, gain should be strongly ducked (-24dB is ~0.063 multiplier)
        idx_ducked = int(0.26 * SR)
        self.assertLess(abs(out_l[idx_ducked]), abs(buf_l[idx_ducked]) * 0.25)

        # After release at 0.5s, gain should have recovered
        idx_recovered = int(0.5 * SR)
        self.assertAlmostEqual(abs(out_l[idx_recovered]), abs(buf_l[idx_recovered]), delta=0.1)

    def test_sidechain_fallback_pumping(self):
        # Without explicit triggers, sidechain acts as a rhythmic pumping LFO
        frames = SR
        buf_l = array("f", [0.5] * frames)
        buf_r = array("f", [0.5] * frames)

        sc = SidechainFX(sample_rate=SR, duck_db=-18.0, attack=0.01, release=0.15, phase=0.25)
        out_l, out_r = sc.process(buf_l, buf_r, frames)

        # Signal should vary between ducked and recovered
        min_val = min(out_l)
        max_val = max(out_l)
        self.assertLess(min_val, 0.2)
        self.assertGreater(max_val, 0.4)

    @staticmethod
    def _write_short_wav(path: str, frames: int = 2205) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SR)
            # Silent sample so it doesn't add energy to the mix while acting as trigger
            wf.writeframes(b"\x00\x00" * frames)

    def test_sidechain_trigger_matches_sample_instrument_folder_three_contexts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            taiko_dir = os.path.join(tmpdir, "samples", "taiko")
            self._write_short_wav(os.path.join(taiko_dir, "C1_f.wav"))
            # Also a velocity subfolder instrument
            daf_dir = os.path.join(tmpdir, "samples", "daf")
            self._write_short_wav(os.path.join(daf_dir, "ff", "D2.wav"))

            def _render_context(mode: str, with_sidechain: bool) -> np.ndarray:
                session = Session(backend=NativeSynthBackend(sample_rate=SR))
                prev = set_session(session)
                api._clear_thread_context()
                try:
                    use_bpm(120)  # 1 beat = 0.5s
                    if mode == "start":
                        @in_thread(name="perc_thread")
                        def _perc():
                            sleep(0.5)
                            sample_instrument(taiko_dir, "C1", amp=0.8)

                        if with_sidechain:
                            with fx("sidechain", trigger="taiko", duck_db=-24.0, attack=0.005, release=0.25):
                                play("A3", sustain=1.5, release=0.1, amp=0.5)
                                sleep(1.6)
                        else:
                            play("A3", sustain=1.5, release=0.1, amp=0.5)
                            sleep(1.6)
                    elif mode == "tempo_map_mid_piece":
                        sleep(1.0)  # 0.5s into the piece (> 4096 frames)
                        with tempo_map([(0, 120), (2, 90)]):
                            @in_thread(name="perc_thread")
                            def _perc():
                                sleep(0.5)
                                sample_instrument(daf_dir, "D2", velocity=115, amp=0.8)

                            if with_sidechain:
                                with fx("sidechain", trigger="daf", duck_db=-24.0, attack=0.005, release=0.25):
                                    play("A3", sustain=1.5, release=0.1, amp=0.5)
                                    sleep(1.6)
                            else:
                                play("A3", sustain=1.5, release=0.1, amp=0.5)
                                sleep(1.6)
                    elif mode == "bus_fx":
                        @in_thread(name="perc_thread")
                        def _perc():
                            sleep(0.5)
                            sample_instrument(taiko_dir, "C1", amp=0.8)

                        fx_list = [fx("sidechain", trigger="taiko", duck_db=-24.0, attack=0.005, release=0.25)] if with_sidechain else []
                        with bus("pad_bus", fx=fx_list):
                            play("A3", sustain=1.5, release=0.1, amp=0.5)
                            sleep(1.6)

                    pcm = session.backend.render_pcm()
                    return np.frombuffer(pcm, dtype="<i2").reshape(-1, 2).astype(np.float32) / 32768.0
                finally:
                    set_session(prev)
                    api._clear_thread_context()

            for mode, hit_sec in [
                ("start", 0.25),
                ("tempo_map_mid_piece", 0.5 + 0.25),
                ("bus_fx", 0.25),
            ]:
                dry = _render_context(mode, with_sidechain=False)
                wet = _render_context(mode, with_sidechain=True)
                w0 = int((hit_sec + 0.01) * SR)
                w1 = int((hit_sec + 0.08) * SR)
                dry_rms = float(np.sqrt(np.mean(dry[w0:w1, 0] ** 2)))
                wet_rms = float(np.sqrt(np.mean(wet[w0:w1, 0] ** 2)))
                self.assertGreater(dry_rms, 0.1, f"{mode}: expected audible dry signal")
                self.assertLess(
                    wet_rms,
                    dry_rms * 0.35,
                    f"{mode}: expected sidechain(trigger=...) to duck audio (wet_rms={wet_rms:.4f}, dry_rms={dry_rms:.4f})",
                )

    def test_sidechain_implicit_vs_explicit_unmatched_trigger(self):
        def _render_mode(mode: str) -> np.ndarray:
            session = Session(backend=NativeSynthBackend(sample_rate=SR))
            prev = set_session(session)
            api._clear_thread_context()
            try:
                use_bpm(120)
                if mode == "dry":
                    play("A3", sustain=1.0, release=0.1, amp=0.5)
                    sleep(1.1)
                elif mode == "implicit_phase":
                    with fx("sidechain", phase=0.5, amount=0.9, attack=0.005, release=0.2):
                        play("A3", sustain=1.0, release=0.1, amp=0.5)
                        sleep(1.1)
                elif mode == "explicit_nonexistent":
                    with fx("sidechain", trigger="nonexistent_inst", phase=0.5, amount=0.9, attack=0.005, release=0.2):
                        play("A3", sustain=1.0, release=0.1, amp=0.5)
                        sleep(1.1)
                pcm = session.backend.render_pcm()
                return np.frombuffer(pcm, dtype="<i2").reshape(-1, 2).astype(np.float32) / 32768.0
            finally:
                set_session(prev)
                api._clear_thread_context()

        dry = _render_mode("dry")
        implicit_wet = _render_mode("implicit_phase")
        explicit_wet = _render_mode("explicit_nonexistent")

        # Implicit trigger ('kick' default) with no kick in track falls back to periodic pumping
        w0, w1 = int(0.01 * SR), int(0.06 * SR)
        self.assertLess(
            float(np.sqrt(np.mean(implicit_wet[w0:w1, 0] ** 2))),
            float(np.sqrt(np.mean(dry[w0:w1, 0] ** 2))) * 0.35,
        )
        # Explicit unmatched trigger applies zero ducking
        n = min(len(explicit_wet), len(dry))
        np.testing.assert_allclose(explicit_wet[:n], dry[:n], atol=1e-4)



class TestEQFX(unittest.TestCase):
    def test_eq_neutral_unity_gain(self):
        frames = 4000
        freq = 440.0
        buf_l = array("f", [math.sin(2.0 * math.pi * freq * i / SR) for i in range(frames)])
        buf_r = array("f", [math.sin(2.0 * math.pi * freq * i / SR) for i in range(frames)])

        eq = EQFX(sample_rate=SR, low_shelf=0.0, high_shelf=0.0, mid_gain=0.0)
        out_l, out_r = eq.process(buf_l, buf_r, frames)

        # After transient settling (skip first 200 samples), output should equal input within small delta
        for i in range(200, frames):
            self.assertAlmostEqual(out_l[i], buf_l[i], delta=1e-3)

    def test_eq_low_shelf_boost(self):
        # 100 Hz tone (low) vs 5000 Hz tone (high)
        frames = 4000
        low_tone = array("f", [math.sin(2.0 * math.pi * 100.0 * i / SR) for i in range(frames)])
        high_tone = array("f", [math.sin(2.0 * math.pi * 5000.0 * i / SR) for i in range(frames)])

        eq_boost = EQFX(sample_rate=SR, low_shelf=6.0, mid_gain=0.0, high_shelf=0.0, low_freq=250.0)
        out_low, _ = eq_boost.process(low_tone, low_tone, frames)

        eq_boost_high = EQFX(sample_rate=SR, low_shelf=6.0, mid_gain=0.0, high_shelf=0.0, low_freq=250.0)
        out_high, _ = eq_boost_high.process(high_tone, high_tone, frames)

        peak_orig_low = max(low_tone[500:])
        peak_boost_low = max(out_low[500:])
        # 6 dB boost is ~2x gain
        self.assertGreater(peak_boost_low / peak_orig_low, 1.8)

        peak_orig_high = max(high_tone[500:])
        peak_boost_high = max(out_high[500:])
        # High frequencies should remain around unity
        self.assertAlmostEqual(peak_boost_high / peak_orig_high, 1.0, delta=0.1)

    def test_eq_stability_high_freq(self):
        import random
        random.seed(42)
        frames = 44100
        noise = [random.uniform(-1, 1) for _ in range(frames)]
        eq = EQFX(sample_rate=SR, low_shelf=0.0, mid_gain=0.0, high_shelf=6.0, high_freq=12000)
        out_l, out_r = eq.process(noise, noise, frames)
        self.assertTrue(all(math.isfinite(x) for x in out_l))
        self.assertTrue(all(math.isfinite(x) for x in out_r))
        self.assertLess(max(abs(x) for x in out_l), 10.0)

    @staticmethod
    def _analytical_rbj_cascade_db(
        freqs: np.ndarray,
        sr: int,
        low_shelf: float,
        mid_gain: float,
        high_shelf: float,
        low_freq: float,
        mid_freq: float,
        mid_q: float,
        high_freq: float,
    ) -> np.ndarray:
        from monochord.backend.native.fx import _rbj_low_shelf, _rbj_peaking, _rbj_high_shelf

        coeffs = [
            _rbj_low_shelf(low_freq, low_shelf, sr),
            _rbj_peaking(mid_freq, mid_gain, mid_q, sr),
            _rbj_high_shelf(high_freq, high_shelf, sr),
        ]
        w = 2.0 * np.pi * freqs / float(sr)
        z1 = np.exp(-1j * w)
        z2 = np.exp(-2j * w)
        h_total = np.ones_like(w, dtype=np.complex128)
        for b0, b1, b2, a1, a2 in coeffs:
            num = b0 + b1 * z1 + b2 * z2
            den = 1.0 + a1 * z1 + a2 * z2
            h_total *= num / den
        return 20.0 * np.log10(np.maximum(np.abs(h_total), 1e-12))

    def test_eq_rbj_magnitude_response_20_probes(self):
        probe_freqs = np.geomspace(25.0, 18000.0, 20)
        n_fft = 16384
        impulse = np.zeros(n_fft, dtype=np.float64)
        impulse[0] = 1.0
        n_idx = np.arange(n_fft, dtype=np.float64)

        configs = [
            dict(low_shelf=6.0, mid_gain=-4.0, high_shelf=8.0, low_freq=180.0, mid_freq=1200.0, mid_q=1.2, high_freq=4500.0),
            dict(low_shelf=-6.0, mid_gain=5.0, high_shelf=-4.0, low_freq=200.0, mid_freq=None, mid_q=0.7, high_freq=4000.0),
            dict(low_shelf=3.0, mid_gain=-8.0, high_shelf=4.0, low_freq=80.0, mid_freq=650.0, mid_q=0.25, high_freq=8000.0),
        ]
        for cfg in configs:
            eq = EQFX(sample_rate=SR, **cfg)
            ir_l, _ = eq.process(impulse.copy(), impulse.copy(), n_fft)
            # Evaluate exact DTFT of impulse response at the 20 probe frequencies
            exponents = np.exp(-1j * 2.0 * np.pi * probe_freqs[:, None] * n_idx[None, :] / float(SR))
            h_meas = exponents @ ir_l
            meas_db = 20.0 * np.log10(np.maximum(np.abs(h_meas), 1e-12))
            resolved_mid = eq.mid_freq_hz
            target_db = self._analytical_rbj_cascade_db(
                probe_freqs,
                SR,
                cfg["low_shelf"],
                cfg["mid_gain"],
                cfg["high_shelf"],
                cfg["low_freq"],
                resolved_mid,
                cfg["mid_q"],
                cfg["high_freq"],
            )
            max_err = float(np.max(np.abs(meas_db - target_db)))
            self.assertLess(
                max_err,
                0.3,
                f"Magnitude error {max_err:.4f} dB exceeds 0.3 dB for {cfg}",
            )

        # Also check steady-state sine tone RMS at probe frequencies
        eq_sine = EQFX(sample_rate=SR, low_shelf=6.0, mid_gain=-4.0, high_shelf=6.0, low_freq=200.0, mid_freq=1000.0, mid_q=0.7, high_freq=4000.0)
        for f_test in (60.0, 1000.0, 10000.0):
            eq_s = EQFX(sample_rate=SR, low_shelf=6.0, mid_gain=-4.0, high_shelf=6.0, low_freq=200.0, mid_freq=1000.0, mid_q=0.7, high_freq=4000.0)
            t = np.arange(8192, dtype=np.float64) / float(SR)
            sine = np.sin(2.0 * np.pi * f_test * t)
            out_s, _ = eq_s.process(sine, sine, len(sine))
            rms_in = float(np.sqrt(np.mean(sine[2048:] ** 2)))
            rms_out = float(np.sqrt(np.mean(out_s[2048:] ** 2)))
            meas_sine_db = 20.0 * math.log10(rms_out / rms_in)
            exp_sine_db = float(
                self._analytical_rbj_cascade_db(
                    np.array([f_test]), SR, 6.0, -4.0, 6.0, 200.0, 1000.0, 0.7, 4000.0
                )[0]
            )
            self.assertAlmostEqual(meas_sine_db, exp_sine_db, delta=0.15)

    def test_eq_positive_gains_never_dip_below_zero_db(self):
        n_fft = 8192
        impulse = np.zeros(n_fft, dtype=np.float64)
        impulse[0] = 1.0

        positive_cases = [
            dict(low_shelf=0.0, mid_gain=0.0, high_shelf=6.0),
            dict(low_shelf=0.0, mid_gain=0.0, high_shelf=12.0),
            dict(low_shelf=6.0, mid_gain=0.0, high_shelf=0.0),
            dict(low_shelf=0.0, mid_gain=6.0, high_shelf=0.0),
            dict(low_shelf=6.0, mid_gain=4.0, high_shelf=6.0),
        ]
        for kwargs in positive_cases:
            eq = EQFX(sample_rate=SR, **kwargs)
            ir_l, _ = eq.process(impulse.copy(), impulse.copy(), n_fft)
            mag_db = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(ir_l)), 1e-12))
            min_db = float(np.min(mag_db))
            self.assertGreaterEqual(
                min_db,
                -0.02,
                f"Positive EQ case {kwargs} dipped to {min_db:.3f} dB",
            )

        # Verify mid_gain=-4 cuts -4.0 dB at mid_freq (not -5 dB)
        eq_cut = EQFX(sample_rate=SR, low_shelf=0.0, mid_gain=-4.0, high_shelf=0.0, mid_freq=1000.0, mid_q=0.7)
        ir_cut, _ = eq_cut.process(impulse.copy(), impulse.copy(), n_fft)
        w = 2.0 * math.pi * 1000.0 / float(SR)
        h_1k = np.sum(ir_cut * np.exp(-1j * w * np.arange(n_fft)))
        db_1k = 20.0 * math.log10(abs(h_1k))
        self.assertAlmostEqual(db_1k, -4.0, delta=0.05)

    def test_eq_frequencies_always_hz_and_contexts(self):
        # Bare numbers < 135 are Hz on EQFX, not MIDI notes
        eq_num = EQFX(sample_rate=SR, low_freq=62.0, mid_freq=100, high_freq=120)
        self.assertAlmostEqual(eq_num.low_freq_hz, 62.0)
        self.assertAlmostEqual(eq_num.mid_freq_hz, 100.0)
        self.assertAlmostEqual(eq_num.high_freq_hz, 120.0)

        # Default mid_freq is geometric mean of low_freq and high_freq
        eq_def = EQFX(sample_rate=SR, low_freq=100.0, high_freq=4000.0)
        self.assertAlmostEqual(eq_def.mid_freq_hz, math.sqrt(100.0 * 4000.0))

        # Note names and "<N>hz"/"<N>khz" strings are accepted
        eq_str = EQFX(sample_rate=SR, low_freq="C2", mid_freq="1000hz", high_freq="8khz")
        self.assertAlmostEqual(eq_str.low_freq_hz, 440.0 * (2.0 ** ((36.0 - 69.0) / 12.0)), places=3)
        self.assertAlmostEqual(eq_str.mid_freq_hz, 1000.0)
        self.assertAlmostEqual(eq_str.high_freq_hz, 8000.0)

        # Render fx("eq") in three places: at start, inside mid-piece tempo_map, and inside bus(fx=...)
        backend = NativeSynthBackend(sample_rate=SR)
        s = Session(backend=backend)
        prev = set_session(s)
        api._clear_thread_context()
        try:
            use_bpm(120)
            with fx("eq", low_freq=62.0, mid_freq=1000, mid_q=1.0, high_freq=8000, low_shelf=4.0, mid_gain=-3.0, high_shelf=3.0):
                play("A3", release=0.5, amp=0.4)
                sleep(0.5)
            with tempo_map([(0, 120), (1, 90)]):
                with fx("eq", low_freq="C2", mid_freq="1000hz", high_freq=6000, low_shelf=3.0, mid_gain=-2.0, high_shelf=2.0):
                    play("A3", release=0.5, amp=0.4)
                    sleep(0.5)
            with bus("eq_bus", fx=fx("eq", low_freq=80, mid_freq=1200, mid_q=0.8, high_freq=6000, low_shelf=3.0)):
                play("A3", release=0.5, amp=0.4)
                sleep(0.5)
            pcm = backend.render_pcm()
            audio = np.frombuffer(pcm, dtype="<i2").reshape(-1, 2).astype(np.float32) / 32768.0
            self.assertGreater(len(audio), int(SR * 0.5))
            self.assertGreater(float(np.max(np.abs(audio))), 0.05)
        finally:
            set_session(prev)
            api._clear_thread_context()


class TestModulation(unittest.TestCase):
    def setUp(self):
        self.session = Session()
        self.previous = set_session(self.session)
        api._clear_thread_context()

    def tearDown(self):
        set_session(self.previous)
        api._clear_thread_context()

    def test_bus_promoted_to_monochord_and_legacy_production_wrappers_retired(self):
        import monochord
        import monochord.production as prod

        self.assertIn("bus", monochord.__all__)
        self.assertIs(monochord.bus, bus)
        self.assertIs(prod.bus, bus)
        self.assertEqual(prod.__all__, ["bus"])
        for retired in ("automate", "sweep", "lfo", "Sweep", "LFO", "sidechain"):
            self.assertNotIn(retired, monochord.__all__)
            self.assertFalse(hasattr(prod, retired))
            self.assertFalse(hasattr(api, retired))

    def test_check_warns_on_deprecated_monochord_production_import(self):
        from monochord.check import check_script

        expected_warning = "monochord.production is deprecated: use 'from monochord import bus'"
        with tempfile.TemporaryDirectory() as tmp:
            # 1. `from monochord.production import bus` warns deterministically across repeated runs
            legacy_from = os.path.join(tmp, "legacy_from.py")
            with open(legacy_from, "w", encoding="utf-8") as f:
                f.write(
                    "from monochord import *\n"
                    "from monochord.production import bus\n"
                    "with run_track('out.wav'):\n"
                    "    with bus('lead'):\n"
                    "        play('C4', release=0.25)\n"
                )
            for _ in range(2):
                rep = check_script(legacy_from)
                self.assertTrue(rep["ok"], rep["errors"])
                self.assertEqual(rep["tracks"][0]["notes"], 1)
                self.assertIn(expected_warning, rep["warnings"])
                self.assertEqual(rep["warnings"].count(expected_warning), 1)

            # 2. `import monochord.production` warns
            legacy_import = os.path.join(tmp, "legacy_import.py")
            with open(legacy_import, "w", encoding="utf-8") as f:
                f.write(
                    "from monochord import *\n"
                    "import monochord.production as prod\n"
                    "with run_track('out.wav'):\n"
                    "    with prod.bus('lead'):\n"
                    "        play('C4', release=0.25)\n"
                )
            rep_imp = check_script(legacy_import)
            self.assertTrue(rep_imp["ok"], rep_imp["errors"])
            self.assertIn(expected_warning, rep_imp["warnings"])

            # 3. Local helper module (e.g., palette.py) importing monochord.production warns
            helper_dir = os.path.join(tmp, "suite")
            os.makedirs(helper_dir)
            with open(os.path.join(helper_dir, "palette.py"), "w", encoding="utf-8") as f:
                f.write("from monochord.production import bus\n")
            song_with_palette = os.path.join(helper_dir, "song.py")
            with open(song_with_palette, "w", encoding="utf-8") as f:
                f.write(
                    "from monochord import *\n"
                    "from palette import bus\n"
                    "with run_track('out.wav'):\n"
                    "    with bus('lead'):\n"
                    "        play('C4', release=0.25)\n"
                )
            rep_pal = check_script(song_with_palette)
            self.assertTrue(rep_pal["ok"], rep_pal["errors"])
            self.assertIn(expected_warning, rep_pal["warnings"])

            # 4. `from monochord import bus` does NOT emit the deprecation warning
            modern = os.path.join(tmp, "modern.py")
            with open(modern, "w", encoding="utf-8") as f:
                f.write(
                    "from monochord import play, run_track\n"
                    "from monochord import bus\n"
                    "with run_track('out.wav'):\n"
                    "    with bus('lead'):\n"
                    "        play('C4', release=0.25)\n"
                )
            rep_mod = check_script(modern)
            self.assertTrue(rep_mod["ok"], rep_mod["errors"])
            self.assertNotIn(expected_warning, rep_mod["warnings"])

    def test_callable_parameter_passed_directly(self):
        # Pass callable directly to cutoff (evaluated at note onset beat)
        cut_fn = lambda b: 80.0 + 20.0 * b
        play("C4", cutoff=cut_fn, release=1)
        sleep(1)
        play("C4", cutoff=cut_fn, release=1)

        events = self.session.backend.events
        self.assertEqual(len(events), 2)
        self.assertAlmostEqual(events[0].cutoff, 80.0)
        self.assertAlmostEqual(events[1].cutoff, 100.0)


class TestProceduralGenerators(unittest.TestCase):
    def setUp(self):
        self.session = Session()
        self.previous = set_session(self.session)
        api._clear_thread_context()

    def tearDown(self):
        set_session(self.previous)
        api._clear_thread_context()

    def test_sounddesign_module_and_wrappers_retired(self):
        import importlib
        import monochord
        import monochord.dsl.fx as dsl_fx

        with self.assertRaises(ImportError):
            importlib.import_module("monochord.sounddesign")

        for retired in ("riser", "sub_drop", "noise", "breath"):
            self.assertNotIn(retired, monochord.__all__)
            self.assertNotIn(retired, api.__all__)
            self.assertFalse(hasattr(api, retired))
            self.assertFalse(hasattr(dsl_fx, retired))

    def test_sub_drop_and_noise_sweep_recipes(self):
        play_hz([(0, 110), (2, 32)], synth="sine", attack=0.005, release=2.0, amp=0.45)
        play("C4", synth="pink_noise", attack=3.8, release=0.2, cutoff=[(0, 250), (4, 8000)], res=0.5, amp=0.2)
        play("C4", synth="noise", attack=0.1, sustain=0.05, release=0.1, cutoff=3200, amp=0.08)

        events = self.session.backend.events
        self.assertEqual(len(events), 3)
        self.assertEqual(events[0].synth, "sine")
        self.assertAlmostEqual(events[0].freq, 110.0)
        self.assertIsNotNone(events[0].freq_env)
        self.assertAlmostEqual(events[0].freq_env[-1][1], 32.0)
        self.assertEqual(events[1].synth, "pink_noise")
        self.assertIsNotNone(events[1].cutoff_env)
        self.assertEqual(events[2].synth, "noise")
        self.assertAlmostEqual(events[2].cutoff, 3200.0)


class TestSubBusAndRouting(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_bus_context_and_thread_tagging(self):
        session = Session()
        set_session(session)
        api._clear_thread_context()

        with bus("bass_group", amp=0.8):
            play("C2", release=0.5)

        events = session.backend.events
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].bus, "bass_group")

    def test_bus_amp_and_pan_applied(self):
        session = Session()
        set_session(session)
        api._clear_thread_context()

        with bus("drums", amp=0.5, pan=0.2):
            play("C4", amp=0.8, pan=0.1)
            sample("kick", amp=0.6, pan=-0.1)

            with bus("sub_drums", amp=0.5, pan=0.1):
                play("D4", amp=0.8, pan=0.0)

            # Explicit routing to another bus bypasses current bus amp/pan
            play("E4", amp=0.8, pan=0.0, bus="leads")

            @in_thread(name="bus_thread")
            def _th():
                play("F4", amp=0.8, pan=0.0)

        events = session.backend.events
        sample_events = session.backend.sample_events

        # First note: play("C4", amp=0.8, pan=0.1) on drums (amp=0.5, pan=0.2)
        self.assertAlmostEqual(events[0].amp, 0.4)
        self.assertAlmostEqual(events[0].pan, 0.3)
        self.assertEqual(events[0].bus, "drums")

        # Sample: sample("kick", amp=0.6, pan=-0.1) on drums
        self.assertAlmostEqual(sample_events[0].amp, 0.3)
        self.assertAlmostEqual(sample_events[0].pan, 0.1)
        self.assertEqual(sample_events[0].bus, "drums")

        # Nested note: play("D4", amp=0.8, pan=0.0) on sub_drums (0.5 * 0.5 = 0.25 amp, 0.2 + 0.1 = 0.3 pan)
        self.assertAlmostEqual(events[1].amp, 0.2)
        self.assertAlmostEqual(events[1].pan, 0.3)
        self.assertEqual(events[1].bus, "sub_drums")

        # Bypassed note: play("E4", amp=0.8, pan=0.0, bus="leads")
        self.assertAlmostEqual(events[2].amp, 0.8)
        self.assertAlmostEqual(events[2].pan, 0.0)
        self.assertEqual(events[2].bus, "leads")

        # Thread note: play("F4", amp=0.8, pan=0.0) inherits drums bus amp=0.5, pan=0.2
        self.assertAlmostEqual(events[3].amp, 0.4)
        self.assertAlmostEqual(events[3].pan, 0.2)
        self.assertEqual(events[3].bus, "drums")

    def test_bus_stems_rendering(self):
        script_body = (
            "from monochord import *\n"
            "from monochord import bus\n"
            "with run_track('ignored.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    with bus('drums', fx=[fx('distortion', distort=0.1)]):\n"
            "        @in_thread(name='kick_part')\n"
            "        def k():\n"
            "            sample('kick', amp=0.5)\n"
            "        @in_thread(name='snare_part')\n"
            "        def s():\n"
            "            sleep(1)\n"
            "            sample('snare', amp=0.4)\n"
            "    with section('main', bars=1):\n"
            "        sleep(bars(1))\n"
        )
        script_path = os.path.join(self.tmp.name, "song.py")
        with open(script_path, "w") as f:
            f.write(script_body)

        out_wav = os.path.join(self.tmp.name, "master.wav")
        stems_dir = os.path.join(self.tmp.name, "stems")
        report = render_script(script_path, output=out_wav, stems_dir=stems_dir, bus_stems=True)

        self.assertTrue(report["ok"], report)
        # Bus stem 'stem_drums.wav' must exist
        bus_stem = os.path.join(stems_dir, "stem_drums.wav")
        self.assertTrue(os.path.isfile(bus_stem), f"Expected {bus_stem} to exist")

        with wave.open(bus_stem, "rb") as wf:
            self.assertEqual(wf.getframerate(), 44100)
            self.assertGreater(wf.getnframes(), 0)


class TestResilienceAndCleanup(unittest.TestCase):
    def test_exception_in_nested_fx_cleans_up(self):
        session = Session()
        set_session(session)
        api._clear_thread_context()

        try:
            with fx("reverb"):
                with fx("echo"):
                    with fx("distortion"):
                        raise RuntimeError("simulated crash inside deep fx")
        except RuntimeError:
            pass

        # Thread local fx stack must be completely empty
        self.assertEqual(getattr(api._THREAD_LOCAL, "fx_stack", []), [])

    def test_clear_thread_context(self):
        api._THREAD_LOCAL.synth = "saw"
        api._THREAD_LOCAL.bus_name = "test_bus"
        api._THREAD_LOCAL.automations = {"cutoff": lambda b: 80}
        api._clear_thread_context()

        self.assertEqual(getattr(api._THREAD_LOCAL, "synth", "beep"), "beep")
        self.assertIsNone(getattr(api._THREAD_LOCAL, "bus_name", None))
        self.assertEqual(getattr(api._THREAD_LOCAL, "automations", {}), {})


class TestCompressorFX(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    @staticmethod
    def _harmonic_distortion_ratio(sig: np.ndarray, f0: float, sr: int) -> float:
        """Ratio of harmonic amplitude at 2*f0..5*f0 to fundamental f0 in steady state."""
        n = len(sig)
        idx = np.arange(n, dtype=np.float64)
        w = np.hanning(n)
        s_w = sig * w
        c1 = np.abs(np.dot(s_w, np.exp(-1j * 2.0 * np.pi * f0 * idx / sr)))
        if c1 <= 1e-12:
            return 0.0
        harm_sq = 0.0
        for k in (2, 3, 4, 5):
            ck = np.abs(np.dot(s_w, np.exp(-1j * 2.0 * np.pi * (k * f0) * idx / sr)))
            harm_sq += float(ck * ck)
        return math.sqrt(harm_sq) / float(c1)

    def test_compressor_normal_and_limiter_modes_without_harmonic_distortion(self):
        from monochord.backend.native.fx import CompressorFX, DistortionFX

        n = 22050
        f0 = 220.0
        t = np.arange(n, dtype=np.float64) / SR
        # 0.8 peak sine wave (-1.94 dBFS)
        x = 0.8 * np.sin(2.0 * np.pi * f0 * t)

        # 1. Normal compression (threshold=-14 dBFS, ratio=4:1 -> ~9.05 dB reduction -> ~-11.0 dBFS output)
        comp = CompressorFX(SR, threshold_db=-14.0, ratio=4.0, attack=0.005, release=0.1, limit=False)
        out_l, out_r = comp.process(x, x, n)
        steady = out_l[4410:]
        steady_peak_db = 20.0 * math.log10(float(np.max(np.abs(steady))))
        self.assertAlmostEqual(steady_peak_db, -11.0, delta=0.4)
        self.assertLess(self._harmonic_distortion_ratio(steady, f0, SR), 0.002)

        # 2. Brickwall limiter mode (threshold=-12 dBFS, limit=True -> clamped to -12.0 dBFS from frame 0)
        lim = CompressorFX(SR, threshold_db=-12.0, attack=0.001, release=0.1, limit=True)
        lim_l, _ = lim.process(x, x, n)
        full_peak_db = 20.0 * math.log10(float(np.max(np.abs(lim_l))))
        self.assertAlmostEqual(full_peak_db, -12.0, delta=0.15)
        self.assertLess(self._harmonic_distortion_ratio(lim_l[4410:], f0, SR), 0.002)

        # Contrast with DistortionFX which introduces heavy odd-harmonic saturation (>10% THD)
        dist = DistortionFX(SR, distort=0.7)
        dist_l, _ = dist.process(x, x, n)
        self.assertGreater(self._harmonic_distortion_ratio(dist_l[4410:], f0, SR), 0.10)

    def test_compressor_linked_stereo_preserves_panning(self):
        from monochord.backend.native.fx import CompressorFX

        n = 16384
        t = np.arange(n, dtype=np.float64) / SR
        in_l = 0.8 * np.sin(2.0 * np.pi * 330.0 * t)
        in_r = 0.2 * np.sin(2.0 * np.pi * 330.0 * t)

        for limit_mode in (False, True):
            comp = CompressorFX(SR, threshold_db=-16.0, ratio=6.0, attack=0.003, release=0.08, limit=limit_mode)
            out_l, out_r = comp.process(in_l, in_r, n)
            # Linked stereo gain means out_l / out_r ratio is identically 4:1 at every frame
            self.assertLess(float(np.max(np.abs(out_l - 4.0 * out_r))), 1e-12)

    def test_compressor_attack_and_release_in_seconds_across_bpm_tempo_map_and_bus(self):
        from monochord import tempo_map, use_bpm, use_tempo_map

        for bpm_val in (60, 180):
            session = Session()
            set_session(session)
            api._clear_thread_context()
            use_bpm(bpm_val)

            # 1. At piece start
            with fx("compressor", threshold_db=-15.0, ratio=4.0, attack=0.015, release=0.12) as c1:
                play("C4", release=0.5)
            self.assertAlmostEqual(c1._node.params["attack"], 0.015, places=6)
            self.assertAlmostEqual(c1._node.params["release"], 0.12, places=6)

            # 2. Inside a mid-piece tempo_map
            with tempo_map([(0, 60), (4, 200)]):
                api.sleep(4)
                with fx("compressor", threshold_db=-12.0, ratio=3.0, attack=0.025, release=0.2) as c2:
                    play("E4", release=0.5)
                self.assertAlmostEqual(c2._node.params["attack"], 0.025, places=6)
                self.assertAlmostEqual(c2._node.params["release"], 0.2, places=6)

            # 3. Inside bus(fx=...)
            with bus("drums", fx=fx("compressor", threshold_db=-16.0, ratio=5.0, attack=0.008, release=0.09)):
                play("G2", release=0.5)
            bus_comp_nodes = [
                n for n in session.backend._fx_nodes.values()
                if n.name == "compressor" and (getattr(n, "bus", None) == "drums" or n.params.get("bus") == "drums")
            ]
            self.assertEqual(len(bus_comp_nodes), 1)
            self.assertAlmostEqual(bus_comp_nodes[0].params["attack"], 0.008, places=6)
            self.assertAlmostEqual(bus_comp_nodes[0].params["release"], 0.09, places=6)
            use_tempo_map(None)

    def test_compressor_gain_reduction_db_reported_per_bus_and_section(self):
        from monochord.check import check_script, format_report
        from monochord.render import format_render_report

        script_body = (
            "from monochord import *\n"
            "from monochord import bus\n"
            "with run_track('out.wav', play_after=False, tail='cut'):\n"
            "    use_bpm(240)\n"
            "    with section('loud_sec', bars=1):\n"
            "        with bus('drums', fx=fx('compressor', threshold_db=-18.0, ratio=4.0, attack=0.002, release=0.05)):\n"
            "            for _ in range(4):\n"
            "                play('C3', synth='sine', sustain=0.8, release=0.1, amp=0.85)\n"
            "                sleep(1)\n"
            "        with bus('pad', fx=fx('reverb', room=0.4, mix=0.2)):\n"
            "            play('G4', synth='sine', sustain=1.0, release=0.2, amp=0.2)\n"
            "    with section('quiet_sec', bars=1):\n"
            "        with bus('pad', fx=fx('reverb', room=0.4, mix=0.2)):\n"
            "            play('C4', synth='sine', sustain=2.0, release=0.5, amp=0.15)\n"
            "            sleep(4)\n"
        )
        script_path = os.path.join(self.tmp.name, "comp_song.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script_body)

        out_wav = os.path.join(self.tmp.name, "out.wav")
        stems_dir = os.path.join(self.tmp.name, "stems")
        r_rep = render_script(script_path, output=out_wav, stems_dir=stems_dir, bus_stems=True)
        self.assertTrue(r_rep["ok"], r_rep)
        r_track = r_rep["tracks"][0]

        # Track-level and bus-level gain_reduction_db
        self.assertGreater(r_track["gain_reduction_db"]["max"], 6.0)
        self.assertGreater(r_track["gain_reduction_db"]["mean"], 3.0)
        self.assertIn("drums", r_track["buses"])
        self.assertGreater(r_track["buses"]["drums"]["gain_reduction_db"]["max"], 6.0)
        self.assertGreater(r_track["buses"]["drums"]["gain_reduction_db"]["mean"], 3.0)
        self.assertEqual(r_track["buses"]["pad"]["gain_reduction_db"], {"max": 0.0, "mean": 0.0})

        # Section-level gain_reduction_db: loud_sec has compression, quiet_sec has 0.0 dB
        secs = {s["name"]: s for s in r_track["sections"]}
        self.assertGreater(secs["loud_sec"]["gain_reduction_db"]["max"], 6.0)
        self.assertGreater(secs["loud_sec"]["gain_reduction_db"]["mean"], 3.0)
        self.assertEqual(secs["quiet_sec"]["gain_reduction_db"], {"max": 0.0, "mean": 0.0})

        # Bus stem entry also carries gain_reduction_db
        stems_by_src = {s["source"]: s for s in r_track["stems"]}
        self.assertIn("stem_drums", stems_by_src)
        self.assertEqual(
            stems_by_src["stem_drums"]["gain_reduction_db"],
            r_track["buses"]["drums"]["gain_reduction_db"],
        )

        # Check --audio agrees with render_script
        c_rep = check_script(script_path, analyze_audio=True)
        self.assertTrue(c_rep["ok"], c_rep)
        c_track = c_rep["tracks"][0]
        self.assertEqual(c_track["buses"]["drums"]["gain_reduction_db"], r_track["buses"]["drums"]["gain_reduction_db"])
        c_secs = {s["name"]: s for s in c_track["sections"]}
        self.assertEqual(c_secs["loud_sec"]["gain_reduction_db"], secs["loud_sec"]["gain_reduction_db"])
        self.assertEqual(c_secs["quiet_sec"]["gain_reduction_db"], {"max": 0.0, "mean": 0.0})

        # Human-readable reports format gain reduction when active
        self.assertIn("gain reduction max", format_render_report(r_rep))
        self.assertIn("gain reduction max", format_report(c_rep))

    def test_thread_insert_compressor_not_attributed_to_enclosing_bus(self):
        """A thread or block's insert `with fx('compressor')` is not reported as an enclosing bus's `gain_reduction_db`."""
        from monochord.check import check_script, format_report
        from monochord.render import format_render_report

        script_body = (
            "from monochord import *\n"
            "from monochord import bus\n"
            "with run_track('out.wav', play_after=False):\n"
            "    use_bpm(240)\n"
            "    with section('sec_send_and_grp', beats=2):\n"
            "        with bus('verb', fx=fx('reverb', room=0.4), send=0.2):\n"
            "            @in_thread(name='rhodes')\n"
            "            def _rhodes():\n"
            "                with fx('compressor', threshold_db=-24.0, ratio=8.0, attack=0.001, release=0.04):\n"
            "                    play('C4', synth='sine', sustain=0.8, release=0.1, amp=0.9)\n"
            "                    sleep(1)\n"
            "        with bus('grp', fx=fx('lpf', cutoff='2000hz')):\n"
            "            @in_thread(name='bass')\n"
            "            def _bass():\n"
            "                sleep(1)\n"
            "                with fx('compressor', threshold_db=-24.0, ratio=8.0, attack=0.001, release=0.04):\n"
            "                    play('C2', synth='sine', sustain=0.8, release=0.1, amp=0.9)\n"
            "                    sleep(1)\n"
            "        sleep(2)\n"
            "    with section('sec_bus_comp', beats=1):\n"
            "        with bus('comp_bus', fx=[fx('hpf', cutoff='60hz'), fx('compressor', threshold_db=-20.0, ratio=6.0, attack=0.001, release=0.04)]):\n"
            "            play('G3', synth='sine', sustain=0.8, release=0.1, amp=0.9)\n"
            "            sleep(1)\n"
        )
        script_path = os.path.join(self.tmp.name, "bus_insert_comp.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script_body)

        out_wav = os.path.join(self.tmp.name, "bus_insert_comp.wav")
        stems_dir = os.path.join(self.tmp.name, "bus_insert_stems")
        r_rep = render_script(script_path, output=out_wav, stems_dir=stems_dir, bus_stems=True, lufs=False)
        self.assertTrue(r_rep["ok"], r_rep)
        r_track = r_rep["tracks"][0]

        # Enclosing buses without a compressor on their own `fx=` chain report 0.0 dB gain reduction
        self.assertEqual(r_track["buses"]["verb"]["gain_reduction_db"], {"max": 0.0, "mean": 0.0})
        self.assertEqual(r_track["buses"]["grp"]["gain_reduction_db"], {"max": 0.0, "mean": 0.0})

        # Bus whose own `fx=` chain contains fx('compressor') still reports gain_reduction_db
        self.assertGreater(r_track["buses"]["comp_bus"]["gain_reduction_db"]["max"], 6.0)
        self.assertGreater(r_track["buses"]["comp_bus"]["gain_reduction_db"]["mean"], 3.0)

        # Section and track gain_reduction_db still record the thread insert compressors
        secs = {s["name"]: s for s in r_track["sections"]}
        self.assertGreater(secs["sec_send_and_grp"]["gain_reduction_db"]["max"], 6.0)
        self.assertGreater(secs["sec_send_and_grp"]["gain_reduction_db"]["mean"], 3.0)
        self.assertGreater(secs["sec_bus_comp"]["gain_reduction_db"]["max"], 6.0)
        self.assertGreater(r_track["gain_reduction_db"]["max"], 6.0)

        # Bus stems agree with buses dict
        stems_by_src = {s["source"]: s for s in r_track["stems"]}
        self.assertEqual(stems_by_src["stem_verb"]["gain_reduction_db"], {"max": 0.0, "mean": 0.0})
        self.assertEqual(stems_by_src["stem_grp"]["gain_reduction_db"], {"max": 0.0, "mean": 0.0})
        self.assertEqual(
            stems_by_src["stem_comp_bus"]["gain_reduction_db"],
            r_track["buses"]["comp_bus"]["gain_reduction_db"],
        )

        # `monochord check --audio` agrees with `monochord render`
        c_rep = check_script(script_path, analyze_audio=True)
        self.assertTrue(c_rep["ok"], c_rep)
        c_track = c_rep["tracks"][0]
        self.assertEqual(c_track["buses"]["verb"]["gain_reduction_db"], {"max": 0.0, "mean": 0.0})
        self.assertEqual(c_track["buses"]["grp"]["gain_reduction_db"], {"max": 0.0, "mean": 0.0})
        self.assertEqual(
            c_track["buses"]["comp_bus"]["gain_reduction_db"],
            r_track["buses"]["comp_bus"]["gain_reduction_db"],
        )

        # Human-readable reports only print bus gain reduction for comp_bus
        for formatted in (format_render_report(r_rep), format_report(c_rep)):
            self.assertNotIn("bus verb:", formatted)
            self.assertNotIn("bus grp:", formatted)
            self.assertIn("bus comp_bus:", formatted)

    def test_compressor_validation_and_settled_state(self):
        from monochord.backend.native.fx import CompressorFX

        with self.assertRaises(ValueError):
            CompressorFX(SR, ratio=0.5)
        with self.assertRaises(ValueError):
            CompressorFX(SR, attack=-0.01)
        with self.assertRaises(ValueError):
            CompressorFX(SR, release=0.0)

        session = Session()
        set_session(session)
        with self.assertRaises(TypeError):
            with fx("compressor", unknown_param=1.0):
                play("C4")

        comp = CompressorFX(SR, threshold_db=-18.0, ratio=4.0, attack=0.002, release=0.02)
        self.assertTrue(comp._settled)
        loud = np.full(4096, 0.5, dtype=np.float64)
        comp.process(loud, loud, 4096)
        self.assertFalse(comp._settled)
        zeros = np.zeros(4096, dtype=np.float64)
        for _ in range(6):
            comp.process(zeros, zeros, 4096)
        self.assertTrue(comp._settled)

    def test_distortion_residual_telemetry_warnings_and_stems_three_places(self):
        from monochord.check import check_script, format_report
        from monochord.render import render_script, format_render_report

        script_body = (
            "from monochord import *\n"
            "from monochord import bus\n"
            "with run_track(output_wav='dist_three.wav', play_after=False):\n"
            "    use_bpm(240)\n"
            "    with section('sec_start', beats=1):\n"
            "        with fx('distortion', distort=0.35, mix=0.92, amp=0.5):\n"
            "            @in_thread(name='part_a')\n"
            "            def _a1():\n"
            "                play('C4', synth='sine', sustain=0.8, release=0.1, amp=0.55)\n"
            "            @in_thread(name='part_b')\n"
            "            def _b1():\n"
            "                play('G4', synth='sine', sustain=0.8, release=0.1, amp=0.55)\n"
            "            sleep(1)\n"
            "    with section('sec_clean', beats=1):\n"
            "        with bus('clean_bus', fx=fx('eq', low_shelf=0.0)):\n"
            "            @in_thread(name='part_a')\n"
            "            def _a2():\n"
            "                play('C4', synth='sine', sustain=0.8, release=0.1, amp=0.25)\n"
            "            @in_thread(name='part_b')\n"
            "            def _b2():\n"
            "                play('G4', synth='sine', sustain=0.8, release=0.1, amp=0.25)\n"
            "            sleep(1)\n"
            "    with tempo_map([(0, 240), (1, 300)]):\n"
            "        with section('sec_tempo', beats=1):\n"
            "            with fx('distortion', distort=0.35, mix=0.92, amp=0.5):\n"
            "                @in_thread(name='part_a')\n"
            "                def _a3():\n"
            "                    play('D4', synth='sine', sustain=0.8, release=0.1, amp=0.55)\n"
            "                @in_thread(name='part_b')\n"
            "                def _b3():\n"
            "                    play('A4', synth='sine', sustain=0.8, release=0.1, amp=0.55)\n"
            "                sleep(1)\n"
            "    with section('sec_bus', beats=1):\n"
            "        with bus('dist_bus', fx=fx('distortion', distort=0.35, mix=0.92, amp=0.5)):\n"
            "            @in_thread(name='part_a')\n"
            "            def _a4():\n"
            "                play('E4', synth='sine', sustain=0.8, release=0.1, amp=0.55)\n"
            "            @in_thread(name='part_b')\n"
            "            def _b4():\n"
            "                play('B4', synth='sine', sustain=0.8, release=0.1, amp=0.55)\n"
            "            sleep(1)\n"
            "    with section('sec_single_part', beats=1):\n"
            "        @in_thread(name='solo_arp')\n"
            "        def _arp():\n"
            "            with fx('distortion', distort=0.3, mix=0.4, amp=0.4):\n"
            "                play('C5', synth='sine', sustain=0.8, release=0.1, amp=0.5)\n"
            "        sleep(1)\n"
        )
        script_path = os.path.join(self.tmp.name, "dist_three.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script_body)

        out_wav = os.path.join(self.tmp.name, "dist_three.wav")
        stems_dir = os.path.join(self.tmp.name, "dist_three_stems")
        r_rep = render_script(script_path, output=out_wav, stems_dir=stems_dir, bus_stems=True, lufs=False)
        self.assertTrue(r_rep["ok"], r_rep)
        c_rep = check_script(script_path, analyze_audio=True)
        self.assertTrue(c_rep["ok"], c_rep)

        for rep in (r_rep, c_rep):
            t = rep["tracks"][0]
            self.assertIn("distortion_db", t)
            self.assertGreater(t["distortion_db"]["max"], -25.0)
            self.assertGreater(t["distortion_db"]["mean"], -30.0)

            secs = {s["name"]: s for s in t["sections"]}
            for sec_name in ("sec_start", "sec_tempo", "sec_bus"):
                self.assertGreater(secs[sec_name]["distortion_db"]["max"], -25.0, sec_name)
                self.assertGreater(secs[sec_name]["distortion_db"]["mean"], -30.0, sec_name)
            self.assertEqual(secs["sec_clean"]["distortion_db"], {"max": -120.0, "mean": -120.0})
            # Single-part distortion is measured in section distortion_db...
            self.assertGreater(secs["sec_single_part"]["distortion_db"]["max"], -40.0)

            # Bus distortion telemetry
            self.assertGreater(t["buses"]["dist_bus"]["distortion_db"]["max"], -25.0)
            self.assertEqual(t["buses"]["clean_bus"]["distortion_db"], {"max": -120.0, "mean": -120.0})

            # Warnings fire for sec_start, sec_tempo, and sec_bus, but NOT for sec_clean or sec_single_part
            warnings_str = "\n".join(rep["warnings"])
            self.assertIn("in section 'sec_start'", warnings_str)
            self.assertIn("in section 'sec_tempo'", warnings_str)
            self.assertIn("in section 'sec_bus'", warnings_str)
            self.assertIn("on bus 'dist_bus'", warnings_str)
            self.assertIn("on bus 'master' (top-level)", warnings_str)
            self.assertIn("input peak", warnings_str)
            self.assertIn("`amp`", warnings_str)
            self.assertIn("`distort`", warnings_str)
            self.assertIn("`mix`", warnings_str)
            self.assertNotIn("sec_clean", warnings_str)
            self.assertNotIn("sec_single_part", warnings_str)
            self.assertNotIn("distort=0.3,", warnings_str)

            # Thread stems that pass through shared nonlinear FX carry the intermodulation note
            stems_by_src = {s["source"]: s for s in t["stems"]}
            for th_src in ("part_a", "part_b"):
                self.assertEqual(stems_by_src[th_src].get("shared_nonlinear_fx"), ["distortion"])
                self.assertIn("lacks intermodulation between parts", stems_by_src[th_src].get("note", ""))
            # Single-part distortion thread stem does NOT get the shared nonlinear FX note
            self.assertNotIn("shared_nonlinear_fx", stems_by_src["solo_arp"])
            self.assertNotIn("note", stems_by_src["solo_arp"])

        for formatted in (format_render_report(r_rep), format_report(c_rep)):
            self.assertIn("distortion max", formatted)
            self.assertIn("bus dist_bus:", formatted)
            self.assertIn("lacks intermodulation between parts, so listen to the mix", formatted)

    def test_single_thread_distortion_bus_no_shared_warning_and_shared_cases_warn(self):
        from monochord.check import check_script
        from monochord.render import render_script

        # 1. Single-thread buses (main thread at top-level, single @in_thread inside
        # top-level bus, bus opened inside @in_thread, nested `with fx('distortion')` inside
        # top-level bus, and single-thread send bus) must NOT emit "Shared fx('distortion')".
        single_script = (
            "from monochord import *\n"
            "with run_track(output_wav='single_dist.wav', play_after=False):\n"
            "    use_bpm(240)\n"
            "    with bus('snare_bus', fx=fx('distortion', distort=0.45, mix=0.5)):\n"
            "        sample('snare', amp=0.4)\n"
            "        sleep(0.5)\n"
            "    with bus('lead_bus', fx=fx('distortion', distort=0.5, mix=0.8)):\n"
            "        @in_thread(name='lead')\n"
            "        def _lead():\n"
            "            play('C4', synth='sine', sustain=0.4, release=0.05, amp=0.6)\n"
            "        sleep(0.5)\n"
            "    @in_thread(name='bass')\n"
            "    def _bass():\n"
            "        with bus('bass_bus', fx=fx('distortion', distort=0.5, mix=0.8)):\n"
            "            play('C3', synth='sine', sustain=0.4, release=0.05, amp=0.6)\n"
            "    sleep(0.5)\n"
            "    with bus('nested_solo'):\n"
            "        with fx('distortion', distort=0.5, mix=0.8):\n"
            "            play('E4', synth='sine', sustain=0.4, release=0.05, amp=0.6)\n"
            "            sleep(0.5)\n"
            "    with bus('solo_send', fx=fx('distortion', distort=0.5, mix=0.9), send=0.8):\n"
            "        play('G4', synth='sine', sustain=0.4, release=0.05, amp=0.6)\n"
            "        sleep(0.5)\n"
        )
        single_path = os.path.join(self.tmp.name, "single_dist.py")
        with open(single_path, "w", encoding="utf-8") as f:
            f.write(single_script)
        single_wav = os.path.join(self.tmp.name, "single_dist.wav")
        c_single = check_script(single_path, analyze_audio=True)
        r_single = render_script(single_path, output=single_wav, lufs=False)
        for rep in (c_single, r_single):
            self.assertTrue(rep["ok"], rep)
            shared_warns = [w for w in rep["warnings"] if "Shared fx('distortion'" in w]
            self.assertEqual(shared_warns, [], f"Single-thread buses must not warn: {rep['warnings']}")
            buses = rep["tracks"][0]["buses"]
            for b_name in ("snare_bus", "lead_bus", "bass_bus", "solo_send"):
                self.assertGreater(buses[b_name]["distortion_db"]["max"], -25.0, b_name)

        # 2. Actually shared distortion MUST still warn: multi-thread bus (len(t_set) > 1),
        # multi-thread nested `with fx('distortion')` inside a bus (labeled with that bus, not
        # 'master'), multi-thread send bus, top-level master fx('distortion'), and a bus
        # receiving a child bus return.
        shared_script = (
            "from monochord import *\n"
            "with run_track(output_wav='shared_dist.wav', play_after=False):\n"
            "    use_bpm(240)\n"
            "    with section('sec_multi_bus', beats=1):\n"
            "        with bus('multi_bus', fx=fx('distortion', distort=0.45, mix=0.9)):\n"
            "            @in_thread(name='p1')\n"
            "            def _p1():\n"
            "                play('C4', synth='sine', sustain=0.8, release=0.05, amp=0.5)\n"
            "            @in_thread(name='p2')\n"
            "            def _p2():\n"
            "                play('G4', synth='sine', sustain=0.8, release=0.05, amp=0.5)\n"
            "            sleep(1)\n"
            "    with section('sec_nested_multi', beats=1):\n"
            "        with bus('drums'):\n"
            "            with fx('distortion', distort=0.45, mix=0.9):\n"
            "                @in_thread(name='d1')\n"
            "                def _d1():\n"
            "                    play('C3', synth='sine', sustain=0.8, release=0.05, amp=0.5)\n"
            "                @in_thread(name='d2')\n"
            "                def _d2():\n"
            "                    play('G3', synth='sine', sustain=0.8, release=0.05, amp=0.5)\n"
            "                sleep(1)\n"
            "    with section('sec_multi_send', beats=1):\n"
            "        with bus('send_dist', fx=fx('distortion', distort=0.45, mix=0.9), send=0.8):\n"
            "            @in_thread(name='s1')\n"
            "            def _s1():\n"
            "                play('C4', synth='sine', sustain=0.8, release=0.05, amp=0.5)\n"
            "            @in_thread(name='s2')\n"
            "            def _s2():\n"
            "                play('G4', synth='sine', sustain=0.8, release=0.05, amp=0.5)\n"
            "            sleep(1)\n"
            "    with section('sec_top_master', beats=1):\n"
            "        with fx('distortion', distort=0.45, mix=0.9):\n"
            "            play('D4', synth='sine', sustain=0.8, release=0.05, amp=0.6)\n"
            "            sleep(1)\n"
            "    with section('sec_nested_return', beats=1):\n"
            "        with bus('outer_dist', fx=fx('distortion', distort=0.45, mix=0.9)):\n"
            "            with bus('inner_src'):\n"
            "                play('E4', synth='sine', sustain=0.8, release=0.05, amp=0.6)\n"
            "                sleep(1)\n"
        )
        shared_path = os.path.join(self.tmp.name, "shared_dist.py")
        with open(shared_path, "w", encoding="utf-8") as f:
            f.write(shared_script)
        shared_wav = os.path.join(self.tmp.name, "shared_dist.wav")
        c_shared = check_script(shared_path, analyze_audio=True)
        r_shared = render_script(shared_path, output=shared_wav, lufs=False)
        for rep in (c_shared, r_shared):
            self.assertTrue(rep["ok"], rep)
            dist_warns = [w for w in rep["warnings"] if "Shared fx('distortion'" in w]
            warns_str = "\n".join(dist_warns)
            self.assertIn("on bus 'multi_bus'", warns_str)
            self.assertIn("in section 'sec_multi_bus'", warns_str)
            nested_warns = [w for w in dist_warns if "in section 'sec_nested_multi'" in w]
            self.assertEqual(len(nested_warns), 1, dist_warns)
            self.assertIn("on bus 'drums'", nested_warns[0])
            self.assertNotIn("on bus 'master'", nested_warns[0])
            self.assertIn("on bus 'send_dist'", warns_str)
            self.assertIn("in section 'sec_multi_send'", warns_str)
            self.assertIn("on bus 'master' (top-level)", warns_str)
            self.assertIn("in section 'sec_top_master'", warns_str)
            self.assertIn("on bus 'outer_dist'", warns_str)
            self.assertIn("in section 'sec_nested_return'", warns_str)

    def test_distortion_metric_is_invariant_to_post_fx_level_and_tracks_master_limiter(self):
        from monochord.backend.native.fx import DistortionFX
        from monochord.check import check_script

        rng = np.random.default_rng(42)
        in_l = 0.6 * np.sin(np.linspace(0.0, 20.0 * np.pi, 4096))
        in_r = 0.6 * np.cos(np.linspace(0.0, 27.0 * np.pi, 4096)) + 0.05 * rng.standard_normal(4096)

        fx_quiet = DistortionFX(SR, distort=0.25, mix=0.9, amp=0.25)
        fx_loud = DistortionFX(SR, distort=0.25, mix=0.9, amp=1.95)
        fx_quiet.process(in_l, in_r, 4096)
        fx_loud.process(in_l, in_r, 4096)
        r_quiet, sum_q, pk_q, cnt_q = fx_quiet.get_block_distortion_stats(0, 4096)
        r_loud, sum_l, pk_l, cnt_l = fx_loud.get_block_distortion_stats(0, 4096)
        self.assertEqual(cnt_q, 4096)
        self.assertEqual(cnt_l, 4096)
        self.assertAlmostEqual(r_quiet, r_loud, places=9)
        self.assertAlmostEqual(sum_q, sum_l, places=6)
        self.assertAlmostEqual(pk_q, pk_l, places=9)

        # Master soft limiter distortion is -120 dB below the 0.8 knee and > -120 dB when driven above 0.8
        clean_script = (
            "from monochord import *\n"
            "with run_track(output_wav='lim_test.wav', play_after=False):\n"
            "    use_bpm(240)\n"
            "    with section('below_knee', beats=1):\n"
            "        play('C4', synth='sine', sustain=0.8, release=0.1, amp=0.4)\n"
            "        sleep(1)\n"
            "    with section('above_knee', beats=1):\n"
            "        play('C4', synth='sine', sustain=0.8, release=0.1, amp=0.95)\n"
            "        play('G4', synth='sine', sustain=0.8, release=0.1, amp=0.95)\n"
            "        sleep(1)\n"
        )
        lim_path = os.path.join(self.tmp.name, "lim_test.py")
        with open(lim_path, "w", encoding="utf-8") as f:
            f.write(clean_script)
        c_rep = check_script(lim_path, analyze_audio=True)
        self.assertTrue(c_rep["ok"], c_rep)
        secs = {s["name"]: s for s in c_rep["tracks"][0]["sections"]}
        self.assertEqual(secs["below_knee"]["distortion_db"], {"max": -120.0, "mean": -120.0})
        self.assertGreater(secs["above_knee"]["distortion_db"]["max"], -60.0)

    def test_compressor_true_peak_validation_and_isp_clamping_across_three_places(self):
        import wave
        from monochord.backend.native.fx import CompressorFX
        from monochord.check import check_script
        from monochord.loudness import analyze_audio
        from monochord.render import render_script

        # 1. Strict boolean validation in both CompressorFX and DSL fx("compressor", ...)
        for bad_val in (1, 0, "true", None, 0.5):
            with self.subTest(bad_true_peak=bad_val):
                with self.assertRaises(TypeError) as ctx_proc:
                    CompressorFX(SR, limit=True, true_peak=bad_val)
                self.assertIn("true_peak must be a bool", str(ctx_proc.exception))

                bad_py = os.path.join(self.tmp.name, "bad_tp.py")
                with open(bad_py, "w", encoding="utf-8") as f:
                    f.write(
                        "from monochord import *\n"
                        "with run_track('x.wav', play_after=False):\n"
                        f"    with fx('compressor', limit=True, true_peak={bad_val!r}):\n"
                        "        play(60, release=0.05)\n"
                    )
                rep_bad = check_script(bad_py, analyze_audio=False)
                self.assertFalse(rep_bad["ok"])
                self.assertEqual(rep_bad["errors"][0]["type"], "TypeError")
                self.assertIn("true_peak must be a bool", rep_bad["errors"][0]["message"])

        # 2. Direct DSP verification: fs/4 sine at 45 deg phase with amplitude 1.2
        #    Sample peak is 1.2 * cos(pi/4) = 0.8485 (-1.43 dBFS < -1.0 dB threshold),
        #    while true peak is 1.2 (+1.58 dBTP > -1.0 dB threshold).
        n = 8192
        taper = np.ones(n, dtype=np.float64)
        ramp = np.sin(0.5 * np.pi * np.arange(1024, dtype=np.float64) / 1024.0) ** 2
        taper[:1024] = ramp
        taper[-1024:] = ramp[::-1]
        sig = 1.2 * taper * np.cos(0.5 * np.pi * np.arange(n, dtype=np.float64) + 0.25 * np.pi)
        lim_sample = CompressorFX(SR, threshold_db=-1.0, limit=True, true_peak=False)
        out_s_l, out_s_r = lim_sample.process(sig, sig, n)
        st_s = analyze_audio([out_s_l, out_s_r], SR, lufs=False)
        # Sample-peak limiter sees -1.43 dBFS < -1.0 dB threshold and lets +1.6 dBTP through
        self.assertAlmostEqual(st_s["true_peak_db"], 1.6, delta=0.15)

        lim_tp = CompressorFX(SR, threshold_db=-1.0, limit=True, true_peak=True)
        out_tp_l, out_tp_r = lim_tp.process(sig, sig, n)
        st_tp = analyze_audio([out_tp_l, out_tp_r], SR, lufs=False)
        # True-peak limiter catches the +1.58 dBTP ISP and clamps steady-state true peak to -1.0 dBTP
        self.assertAlmostEqual(st_tp["true_peak_db"], -1.0, delta=0.15)
        self.assertLess(st_tp["true_peak_db"], st_s["true_peak_db"] - 2.3)

        # 3. End-to-end test in all 3 AGENTS.md contexts: at start, inside mid-piece tempo_map, and inside bus(fx=...)
        #    Create a sample with fs/4 45-deg phase at peak 0.7071 (-3.0 dBFS sample peak, 0.0 dBTP true peak)
        #    and limit at threshold_db=-4.0 dB: sample peak (-3.0 dBFS) only triggers 1 dB GR on true_peak=False
        #    (leaving ~-1.0 dBTP), whereas true_peak=True triggers 4 dB GR (clamping to ~-4.0 dBTP).
        n_samp = 8820  # 0.2 s
        ramp_samp = np.sin(0.5 * np.pi * np.arange(128, dtype=np.float64) / 128.0) ** 2
        taper_samp = np.ones(n_samp, dtype=np.float64)
        taper_samp[:128] = ramp_samp
        taper_samp[-128:] = ramp_samp[::-1]
        isp_wav_sig = taper_samp * np.cos(0.5 * np.pi * np.arange(n_samp, dtype=np.float64) + 0.25 * np.pi)
        isp_i16 = np.round(np.clip(isp_wav_sig, -0.9999, 0.9999) * 32767.0).astype("<i2")
        samp_dir = os.path.join(self.tmp.name, "tp_samples")
        os.makedirs(samp_dir, exist_ok=True)
        with wave.open(os.path.join(samp_dir, "isp_burst.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SR)
            wf.writeframes(isp_i16.tobytes())

        results = {}
        for tp_flag in (False, True):
            sp = os.path.join(self.tmp.name, f"tp_three_{tp_flag}.py")
            out_wav = os.path.join(self.tmp.name, f"tp_three_{tp_flag}.wav")
            with open(sp, "w", encoding="utf-8") as f:
                f.write(
                    "from monochord import *\n"
                    "from monochord import bus\n"
                    f"with run_track({out_wav!r}, play_after=False):\n"
                    f"    use_sample_dir({samp_dir!r})\n"
                    "    use_bpm(120)\n"
                    "    with section('at_start', beats=1):\n"
                    f"        with fx('compressor', threshold_db=-4.0, attack=0.001, release=0.05, limit=True, true_peak={tp_flag!r}):\n"
                    "            sample('isp_burst', amp=1.4142, attack=0.02, release=0.02)\n"
                    "            sleep(1)\n"
                    "    with section('in_tempo_map', beats=1):\n"
                    "        with tempo_map([(0, 120), (1, 90)]):\n"
                    f"            with fx('compressor', threshold_db=-4.0, attack=0.001, release=0.05, limit=True, true_peak={tp_flag!r}):\n"
                    "                sample('isp_burst', amp=1.4142, attack=0.02, release=0.02)\n"
                    "                sleep(1)\n"
                    "    with section('in_bus', beats=1):\n"
                    f"        with bus('tp_bus', fx=fx('compressor', threshold_db=-4.0, attack=0.001, release=0.05, limit=True, true_peak={tp_flag!r})):\n"
                    "            sample('isp_burst', amp=1.4142, attack=0.02, release=0.02)\n"
                    "            sleep(1)\n"
                )
            rep = render_script(sp, output=out_wav, lufs=False, no_backup=True)
            self.assertTrue(rep["ok"], rep)
            results[tp_flag] = rep["tracks"][0]

        secs_false = {s["name"]: s for s in results[False]["sections"]}
        secs_true = {s["name"]: s for s in results[True]["sections"]}
        for sec_name in ("at_start", "in_tempo_map", "in_bus"):
            with self.subTest(section=sec_name):
                # Without true_peak=True, +3 dB ISP escapes ~2.5-3.0 dB above the -4.0 dB threshold (~-1.0 dBTP)
                self.assertGreater(secs_false[sec_name]["true_peak_db"], -1.6)
                # With true_peak=True, rendered true_peak_db is clamped right around -4.0 dBTP
                self.assertLessEqual(secs_true[sec_name]["true_peak_db"], -3.7)
                self.assertLess(
                    secs_true[sec_name]["true_peak_db"],
                    secs_false[sec_name]["true_peak_db"] - 2.2,
                )
                self.assertGreater(
                    secs_true[sec_name]["gain_reduction_db"]["max"],
                    secs_false[sec_name]["gain_reduction_db"]["max"] + 2.0,
                )
        self.assertGreater(
            results[True]["buses"]["tp_bus"]["gain_reduction_db"]["max"],
            results[False]["buses"]["tp_bus"]["gain_reduction_db"]["max"] + 2.0,
        )

    def test_compressor_true_peak_subblock_boundary_transients_and_short_chunks(self):
        from monochord.backend.native.fx import CompressorFX, _TP_GROUP_DELAY
        from monochord.backend.native.oscillators import Oscillator
        from monochord.loudness import analyze_audio

        # 1. true_peak=False keeps exact zero delay
        comp_no_tp = CompressorFX(SR, threshold_db=0.0, limit=True, true_peak=False)
        probe = np.array([0.25, -0.15, 0.05, 0.0], dtype=np.float64)
        out_no_tp_l, _ = comp_no_tp.process(probe, probe, len(probe))
        np.testing.assert_allclose(out_no_tp_l, probe, atol=1e-15)

        # 2. Fast-attack (~0.5 ms and ~1.0 ms) and unwindowed sharp fs/4 45-deg ISP bursts
        #    across ALL 32 subblock offsets (0..31), plus 4096-frame chunk boundary offsets
        n = 2048
        burst_len = 512
        b_idx = np.arange(burst_len, dtype=np.float64)
        carrier = 1.2 * np.cos(0.5 * np.pi * b_idx + 0.25 * np.pi)
        fade_out = np.linspace(1.0, 0.0, 64)

        env_half_ms = np.ones(burst_len, dtype=np.float64)
        env_half_ms[:22] = np.linspace(0.0, 1.0, 22)
        env_half_ms[-64:] = fade_out

        env_one_ms = np.ones(burst_len, dtype=np.float64)
        env_one_ms[:44] = np.linspace(0.0, 1.0, 44)
        env_one_ms[-64:] = fade_out

        env_unwindowed = np.ones(burst_len, dtype=np.float64)
        env_unwindowed[-64:] = fade_out

        for label, env in (
            ("0.5ms_attack", env_half_ms),
            ("1.0ms_attack", env_one_ms),
            ("unwindowed_step", env_unwindowed),
        ):
            burst = env * carrier
            for k in range(32):
                sig = np.zeros(n, dtype=np.float64)
                off = 64 + k
                sig[off : off + burst_len] = burst
                lim = CompressorFX(SR, threshold_db=-1.0, release=0.02, limit=True, true_peak=True)
                ol, or_ = lim.process(sig, sig, n)
                tp_db = analyze_audio([ol, or_], SR, lufs=False)["true_peak_db"]
                self.assertLessEqual(tp_db, -1.0, f"{label} offset={k} got {tp_db} dBTP")

        # Also test offsets 23..31 right at a 4096-frame block boundary (4087..4095) across two 4096-frame calls
        n_two_blocks = 8192
        burst_step = env_unwindowed * carrier
        for k in range(23, 32):
            sig = np.zeros(n_two_blocks, dtype=np.float64)
            off = 4064 + k  # 4087..4095 right before the 4096 chunk split
            sig[off : off + burst_len] = burst_step
            lim_chunked = CompressorFX(SR, threshold_db=-1.0, release=0.02, limit=True, true_peak=True)
            l0, r0 = lim_chunked.process(sig[:4096], sig[:4096], 4096)
            l1, r1 = lim_chunked.process(sig[4096:], sig[4096:], 4096)
            ol = np.concatenate((l0, l1))
            or_ = np.concatenate((r0, r1))
            tp_db = analyze_audio([ol, or_], SR, lufs=False)["true_peak_db"]
            self.assertLessEqual(tp_db, -1.0, f"block-boundary offset={off} got {tp_db} dBTP")

        # Hot piano, fm, and saw notes across subblock boundary offsets
        for synth_name in ("piano", "fm", "saw"):
            osc = Oscillator(synth_name, 880.0, SR, amp=2.5)
            raw_note = osc.render_array(1024)
            raw_note[-64:] *= fade_out
            for k in (0, 15, 24, 25, 26, 28, 30, 31):
                sig = np.zeros(n, dtype=np.float64)
                sig[64 + k : 64 + k + 1024] = raw_note
                lim = CompressorFX(SR, threshold_db=-1.0, release=0.02, limit=True, true_peak=True)
                ol, or_ = lim.process(sig, sig, n)
                tp_db = analyze_audio([ol, or_], SR, lufs=False)["true_peak_db"]
                self.assertLessEqual(tp_db, -1.0, f"synth={synth_name} offset={k} got {tp_db} dBTP")

        # 3. Short chunks (frames < _TP_GROUP_DELAY: 1, 3, 5 samples) + trailing zero flush + advance_frames
        #    (a) Below threshold (unity gain) with parallel mix=0.7: sample-exact continuity & peak detection
        short_len = 256
        s_idx = np.arange(short_len, dtype=np.float64)
        short_l = np.zeros(short_len, dtype=np.float64)
        short_r = np.zeros(short_len, dtype=np.float64)
        # Active ISP burst in [10:180], followed by 76 trailing zeros to verify partial zero-chunk tail flush
        short_l[10:180] = 0.4 * np.cos(0.5 * np.pi * s_idx[:170] + 0.25 * np.pi)
        short_r[10:180] = 0.35 * np.cos(0.5 * np.pi * s_idx[:170] - 0.25 * np.pi)

        kw_unity = dict(threshold_db=0.0, limit=True, true_peak=True, mix=0.7, amp=0.95)
        ref_proc = CompressorFX(SR, **kw_unity)
        ref_l, ref_r = ref_proc.process(short_l, short_r, short_len)
        ref_max_pk = float(np.max(ref_proc._last_in_peaks_sub))

        chunk_proc = CompressorFX(SR, **kw_unity)
        parts_l, parts_r = [], []
        seen_max_pk = 0.0
        pos = 0
        step_cycle = (1, 3, 5, 2, 4, 6)
        ci = 0
        while pos < short_len:
            step = min(step_cycle[ci % len(step_cycle)], short_len - pos)
            cl, cr = chunk_proc.process(short_l[pos : pos + step], short_r[pos : pos + step], step)
            parts_l.append(cl)
            parts_r.append(cr)
            if len(chunk_proc._last_in_peaks_sub) > 0:
                seen_max_pk = max(seen_max_pk, float(np.max(chunk_proc._last_in_peaks_sub)))
            pos += step
            ci += 1

        cat_l = np.concatenate(parts_l)
        cat_r = np.concatenate(parts_r)
        self.assertLess(float(np.max(np.abs(ref_l - cat_l))), 1e-12)
        self.assertLess(float(np.max(np.abs(ref_r - cat_r))), 1e-12)
        self.assertAlmostEqual(seen_max_pk, ref_max_pk, places=12)
        self.assertFalse(np.any(chunk_proc._tp_delay_l))
        self.assertFalse(np.any(chunk_proc._tp_delay_r))
        self.assertFalse(np.any(chunk_proc._tp_hist_l))
        self.assertFalse(np.any(chunk_proc._tp_hist_r))
        chunk_proc.process(np.zeros(16384, dtype=np.float64), np.zeros(16384, dtype=np.float64), 16384)
        self.assertTrue(chunk_proc._settled)

        #    (b) Active limiting in 1, 3, 5 sample chunks clamps +1.6 dBTP ISP burst cleanly to <= -1.0 dBTP
        hot_short = np.zeros(short_len, dtype=np.float64)
        hot_short[12:192] = 1.2 * np.cos(0.5 * np.pi * np.arange(180, dtype=np.float64) + 0.25 * np.pi)
        hot_short[12:34] *= np.linspace(0.0, 1.0, 22)
        hot_short[170:192] *= np.linspace(1.0, 0.0, 22)
        lim_short = CompressorFX(SR, threshold_db=-1.0, release=0.05, limit=True, true_peak=True)
        h_parts_l, h_parts_r = [], []
        pos = 0
        ci = 0
        while pos < short_len:
            step = min((1, 3, 5)[ci % 3], short_len - pos)
            hl, hr = lim_short.process(hot_short[pos : pos + step], hot_short[pos : pos + step], step)
            h_parts_l.append(hl)
            h_parts_r.append(hr)
            pos += step
            ci += 1
        hl_all = np.concatenate(h_parts_l)
        hr_all = np.concatenate(h_parts_r)
        self.assertLessEqual(analyze_audio([hl_all, hr_all], SR, lufs=False)["true_peak_db"], -1.0)

        #    (c) advance_frames(< _TP_GROUP_DELAY) shifts _tp_delay_* without corrupting remaining samples
        adv_proc = CompressorFX(SR, threshold_db=0.0, limit=True, true_peak=True)
        adv_in = np.arange(1, _TP_GROUP_DELAY + 1, dtype=np.float64) * 0.05
        adv_proc.process(adv_in, adv_in, _TP_GROUP_DELAY)
        adv_proc.advance_frames(3)
        rem_count = _TP_GROUP_DELAY - 3
        rem_out_l, _ = adv_proc.process(
            np.zeros(rem_count, dtype=np.float64),
            np.zeros(rem_count, dtype=np.float64),
            rem_count,
        )
        np.testing.assert_allclose(rem_out_l, adv_in[3:], atol=1e-15)

    def test_compressor_tail_seconds_and_chained_stages_no_silence_padding(self):
        from monochord.backend.native.engine import TAIL_SECONDS
        from monochord.backend.native.fx import CompressorFX
        from monochord.check import check_script

        comp_default = CompressorFX(SR, threshold_db=-20.0, ratio=2.0, release=0.25)
        self.assertEqual(comp_default.tail_seconds, 0.0)
        self.assertEqual(comp_default._lookahead_frames, 0)

        comp_tp = CompressorFX(SR, threshold_db=-12.0, limit=True, true_peak=True, release=0.25)
        self.assertEqual(comp_tp._lookahead_frames, 12)
        self.assertAlmostEqual(comp_tp.tail_seconds, 12.0 / SR, places=9)

        with run_track(None, play_after=False) as sess_tp:
            use_bpm(120)
            with fx("compressor", threshold_db=-12, limit=True, true_peak=True):
                play("C4", amp=0.8, sustain=1.0, release=0.0)
                api.sleep(1)
        self.assertAlmostEqual(
            sess_tp.backend.duration_seconds, 0.5 + (12.0 / SR) + TAIL_SECONDS, places=6
        )

        # Quickfix 4 repro: 3 chained compressor stages do not pad duration_seconds by 3 * release * 3 (0.90s)
        # or distort loudness_range_lu with trailing silence.
        repro_py = os.path.join(self.tmp.name, "qf4_repro.py")
        out_wav = os.path.join(self.tmp.name, "qf4_out.wav")
        with open(repro_py, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track({out_wav!r}, play_after=False):\n"
                "    use_bpm(120)\n"
                "    with fx('compressor', threshold_db=-20, ratio=2.0):\n"
                "        with fx('compressor', threshold_db=-16, ratio=4.0):\n"
                "            with fx('compressor', threshold_db=-12, limit=True):\n"
                "                play('C4', amp=0.8, attack=0.01, sustain=7.98, release=0.01); sleep(8)\n"
            )
        rep = check_script(repro_py, analyze_audio=True)
        self.assertTrue(rep["ok"], rep)
        t = rep["tracks"][0]
        self.assertAlmostEqual(t["timeline_seconds"], 4.0, places=3)
        self.assertAlmostEqual(t["duration_seconds"], 4.0 + TAIL_SECONDS, places=4)
        self.assertEqual(t["loudness_range_lu"], 0.0)

    def test_p07_send_bus_vs_enclosing_fx_repro(self):
        """Priority 6.1: p07_send_bus_vs_enclosing_fx repro measures post-enclosing-FX level in buses.verb, stem_verb, and stem_verb.wav."""
        import wave
        from monochord.check import check_script
        from monochord.render import render_script

        def _read_wav_float(path: str) -> np.ndarray:
            with wave.open(path, "rb") as wf:
                raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64) / 32767.0
                return raw.reshape(-1, wf.getnchannels())

        script_path = os.path.join(self.tmp.name, "p07_repro.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('render/p07.wav', play_after=False):\n"
                "    use_bpm(60)\n"
                "    with fx('eq', high_shelf=-24, high_freq=500, low_shelf=-24, low_freq=400):\n"
                "        with bus('verb', fx=fx('reverb', room=0.8, mix=1.0), send=1.0):\n"
                "            @in_thread(name='tick')\n"
                "            def tick():\n"
                "                for _ in range(4):\n"
                "                    play('C6', synth='sine', release=0.3, amp=0.5); sleep(1)\n"
                "    sleep(4)\n"
            )

        w_no = os.path.join(self.tmp.name, "p07_no_stems.wav")
        w_st = os.path.join(self.tmp.name, "p07_stems.wav")
        st_dir = os.path.join(self.tmp.name, "p07_stems_dir")

        chk = check_script(script_path, analyze_audio=True)
        r_no = render_script(script_path, output=w_no, stems_dir=None, lufs=False)
        r_st = render_script(script_path, output=w_st, stems_dir=st_dir, lufs=False)
        self.assertTrue(chk["ok"], chk)
        self.assertTrue(r_no["ok"], r_no)
        self.assertTrue(r_st["ok"], r_st)

        # Master WAV is byte-identical with and without --stems
        with open(w_no, "rb") as f1, open(w_st, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

        for rep in (chk, r_no, r_st):
            tr = rep["tracks"][0]
            self.assertAlmostEqual(tr["rms_db"], -42.4, delta=1.0)
            # buses.verb reflects the post-enclosing-EQ level (~ -42.2 dB, never the pre-EQ -19.6 dB)
            verb_bus = tr["buses"]["verb"]
            self.assertAlmostEqual(verb_bus["rms_db"], -42.2, delta=4.5)
            self.assertAlmostEqual(verb_bus["peak_db"], -27.1, delta=3.5)
            self.assertLess(verb_bus["rms_db"], -35.0)
            threads_by_name = {th["thread"]: th for th in tr["threads"]}
            self.assertAlmostEqual(threads_by_name["tick"]["rms_db"], -49.1, delta=0.3)

        for rep in (chk, r_st):
            tr = rep["tracks"][0]
            verb_bus = tr["buses"]["verb"]
            stems_by_src = {s["source"]: s for s in tr["stems"]}
            self.assertIn("stem_verb", stems_by_src)
            self.assertIn("tick", stems_by_src)
            self.assertAlmostEqual(stems_by_src["stem_verb"]["rms_db"], verb_bus["rms_db"], delta=0.15)
            self.assertAlmostEqual(stems_by_src["stem_verb"]["peak_db"], verb_bus["peak_db"], delta=0.15)
            self.assertAlmostEqual(stems_by_src["tick"]["rms_db"], -49.1, delta=0.3)

        # Rendered tick.wav + stem_verb.wav sum to the master mix
        m_arr = _read_wav_float(w_st)
        tick_arr = _read_wav_float(os.path.join(st_dir, "tick.wav"))
        verb_arr = _read_wav_float(os.path.join(st_dir, "stem_verb.wav"))
        self.assertEqual(m_arr.shape, tick_arr.shape)
        self.assertEqual(m_arr.shape, verb_arr.shape)
        self.assertLessEqual(float(np.max(np.abs((tick_arr + verb_arr) - m_arr))), 4.0 / 32767.0)

    def test_send_bus_under_enclosing_fx_three_places_and_nonlinear(self):
        """Priority 6.1: Send bus (with or without its own fx) under enclosing eq/lpf/echo at start, in tempo_map, and inside outer bus(fx=...)."""
        import wave
        from monochord.check import check_script
        from monochord.render import render_script

        def _read_wav_float(path: str) -> np.ndarray:
            with wave.open(path, "rb") as wf:
                raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64) / 32767.0
                return raw.reshape(-1, wf.getnchannels())

        contexts = [
            ("at_start", "", ""),
            (
                "in_tempo_map",
                "sleep(0.1)\nwith tempo_map([(0, 180), (1, 240)], curve='linear'):\n    sleep(0.1)\n",
                "    ",
            ),
            (
                "in_outer_bus",
                "with bus('outer', fx=fx('lpf', cutoff='600hz', slope=24)):\n",
                "    ",
            ),
        ]

        for ctx_label, prefix, indent in contexts:
            for send_fx_str in ("fx=fx('echo', phase=0.25, decay=0.5, mix=1.0), ", ""):
                sub_label = f"{ctx_label}_sendfx_{bool(send_fx_str)}"
                with self.subTest(case=sub_label):
                    body = (
                        "with fx('lpf', cutoff='250hz', slope=24):\n"
                        "    with fx('eq', high_shelf=-18, high_freq=400):\n"
                        f"        with bus('verb', {send_fx_str}send=0.8):\n"
                        "            @in_thread(name='lead')\n"
                        "            def _lead():\n"
                        "                use_synth('saw')\n"
                        "                play('C5', sustain=0.15, release=0.05, amp=0.4, send=1.0)\n"
                        "                sleep(0.25)\n"
                    )
                    ind_body = "\n".join(indent + l for l in body.splitlines())
                    full_body = "\n".join("    " + l for l in (prefix + ind_body).splitlines())

                    sp = os.path.join(self.tmp.name, f"p61_{sub_label}.py")
                    with open(sp, "w", encoding="utf-8") as f:
                        f.write(
                            "from monochord import *\n"
                            "from monochord import bus\n"
                            "with run_track('out.wav', play_after=False, tail='cut'):\n"
                            "    use_bpm(240)\n"
                            f"{full_body}\n"
                            "    sleep(0.35)\n"
                        )

                    w_no = os.path.join(self.tmp.name, f"p61_{sub_label}_no.wav")
                    w_st = os.path.join(self.tmp.name, f"p61_{sub_label}_st.wav")
                    st_dir = os.path.join(self.tmp.name, f"p61_{sub_label}_stems")

                    chk = check_script(sp, analyze_audio=True)
                    r_no = render_script(sp, output=w_no, stems_dir=None, lufs=False)
                    r_st = render_script(sp, output=w_st, stems_dir=st_dir, lufs=False)
                    self.assertTrue(chk["ok"], chk)
                    self.assertTrue(r_no["ok"], r_no)
                    self.assertTrue(r_st["ok"], r_st)

                    with open(w_no, "rb") as f1, open(w_st, "rb") as f2:
                        self.assertEqual(f1.read(), f2.read())

                    tr_chk = chk["tracks"][0]
                    tr_no = r_no["tracks"][0]
                    tr_st = r_st["tracks"][0]

                    for rep_tr in (tr_chk, tr_no, tr_st):
                        self.assertLess(rep_tr["buses"]["verb"]["rms_db"], -30.0)
                        self.assertEqual(rep_tr["buses"]["verb"]["rms_db"], tr_chk["buses"]["verb"]["rms_db"])
                        self.assertEqual(rep_tr["buses"]["verb"]["peak_db"], tr_chk["buses"]["verb"]["peak_db"])

                    for rep_tr in (tr_chk, tr_st):
                        stems_map = {s["source"]: s for s in rep_tr["stems"]}
                        # C5 saw without LPF/EQ has centroid > 1200 Hz and RMS > -20 dB;
                        # post-enclosing-LPF+EQ stem_verb has centroid < 600 Hz and RMS < -30 dB
                        self.assertLess(stems_map["stem_verb"]["centroid_hz"], 600.0)
                        self.assertAlmostEqual(
                            rep_tr["buses"]["verb"]["rms_db"],
                            stems_map["stem_verb"]["rms_db"],
                            delta=0.15,
                        )
                        self.assertAlmostEqual(
                            rep_tr["buses"]["verb"]["peak_db"],
                            stems_map["stem_verb"]["peak_db"],
                            delta=0.15,
                        )

                    m_arr = _read_wav_float(w_st)
                    lead_arr = _read_wav_float(os.path.join(st_dir, "lead.wav"))
                    verb_arr = _read_wav_float(os.path.join(st_dir, "stem_verb.wav"))
                    self.assertLessEqual(float(np.max(np.abs((lead_arr + verb_arr) - m_arr))), 4.0 / 32767.0)

        # Shared nonlinear enclosing FX around single thread + send bus flags both thread and send-bus stems
        # while preserving the send bus's own gain_reduction_db telemetry.
        nl_sp = os.path.join(self.tmp.name, "p61_nl.py")
        with open(nl_sp, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with fx('compressor', threshold_db=-24, ratio=6):\n"
                "        with bus('verb', fx=[fx('reverb', room=0.5), fx('compressor', threshold_db=-32, ratio=4)], send=0.6):\n"
                "            @in_thread(name='solo')\n"
                "            def _s():\n"
                "                play('C4', synth='saw', sustain=0.2, release=0.05, amp=0.4, send=1.0)\n"
                "                sleep(0.25)\n"
            )
        nl_chk = check_script(nl_sp, analyze_audio=True)
        self.assertTrue(nl_chk["ok"], nl_chk)
        nl_tr = nl_chk["tracks"][0]
        nl_stems = {s["source"]: s for s in nl_tr["stems"]}
        self.assertEqual(nl_stems["solo"].get("shared_nonlinear_fx"), ["compressor"])
        self.assertEqual(nl_stems["stem_verb"].get("shared_nonlinear_fx"), ["compressor"])
        self.assertIn("lacks intermodulation", nl_stems["stem_verb"].get("note", ""))
        self.assertGreater(nl_tr["buses"]["verb"]["gain_reduction_db"]["max"], 0.0)
        self.assertEqual(
            nl_stems["stem_verb"]["gain_reduction_db"],
            nl_tr["buses"]["verb"]["gain_reduction_db"],
        )

    def test_bug3_nested_bus_with_intervening_fx_levels_and_three_places(self):
        """Priority 6.2: `with bus('outer'): with fx('body'): with bus('inner', amp=0.25):` meters inner pre-FX and outer post-FX across all three contexts."""
        from monochord.check import check_script
        from monochord.render import render_script

        # 1. Exact bug3_bus_levels.py repro (scaled to 240 BPM for fast rendering)
        repro_path = os.path.join(self.tmp.name, "bug3_bus_levels.py")
        with open(repro_path, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('render/bug3.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with bus('outer'):\n"
                "        with fx('body', profile='horn', mix=1.0):\n"
                "            with bus('inner', amp=0.25):\n"
                "                @in_thread(name='lead')\n"
                "                def lead():\n"
                "                    for _ in range(2):\n"
                "                        play('A3', synth='saw', sustain=1.5, release=0.3, amp=0.4, cutoff=88)\n"
                "                        sleep(2)\n"
                "    sleep(4)\n"
            )
        w_no = os.path.join(self.tmp.name, "bug3_no.wav")
        w_st = os.path.join(self.tmp.name, "bug3_st.wav")
        w_bst = os.path.join(self.tmp.name, "bug3_bst.wav")
        st_dir = os.path.join(self.tmp.name, "bug3_st_dir")
        bst_dir = os.path.join(self.tmp.name, "bug3_bst_dir")

        chk = check_script(repro_path, analyze_audio=True)
        r_no = render_script(repro_path, output=w_no, stems_dir=None, lufs=False)
        r_st = render_script(repro_path, output=w_st, stems_dir=st_dir, lufs=False)
        r_bst = render_script(repro_path, output=w_bst, stems_dir=bst_dir, bus_stems=True, lufs=False)
        self.assertTrue(chk["ok"], chk)
        self.assertTrue(r_no["ok"], r_no)
        self.assertTrue(r_st["ok"], r_st)
        self.assertTrue(r_bst["ok"], r_bst)

        with open(w_no, "rb") as f1, open(w_st, "rb") as f2, open(w_bst, "rb") as f3:
            b_master = f1.read()
            self.assertEqual(b_master, f2.read())
            self.assertEqual(b_master, f3.read())

        for rep in (chk, r_no, r_st, r_bst):
            tr = rep["tracks"][0]
            b_in = tr["buses"]["inner"]
            b_out = tr["buses"]["outer"]
            # Quickfix 6: inner is metered pre-enclosing fx('body') (~0.0699 peak), while outer is post-fx('body') (~0.0822 peak, matching master).
            self.assertAlmostEqual(b_in["peak"], 0.0699, delta=0.002)
            self.assertNotAlmostEqual(b_in["peak"], tr["peak"], delta=0.005)
            self.assertAlmostEqual(b_out["peak"], tr["peak"], delta=0.001)
            self.assertAlmostEqual(b_out["peak_db"], tr["peak_db"], delta=0.15)
            self.assertAlmostEqual(b_out["rms_db"], tr["rms_db"], delta=0.15)

        stems_bst = {s["source"]: s for s in r_bst["tracks"][0]["stems"]}
        self.assertAlmostEqual(stems_bst["stem_inner"]["peak_db"], r_bst["tracks"][0]["buses"]["inner"]["peak_db"], delta=0.15)
        self.assertAlmostEqual(stems_bst["stem_inner"]["rms_db"], r_bst["tracks"][0]["buses"]["inner"]["rms_db"], delta=0.15)
        self.assertAlmostEqual(stems_bst["stem_outer"]["peak_db"], r_bst["tracks"][0]["buses"]["outer"]["peak_db"], delta=0.15)
        self.assertAlmostEqual(stems_bst["stem_outer"]["rms_db"], r_bst["tracks"][0]["buses"]["outer"]["rms_db"], delta=0.15)

        # 2. Nested buses with beat-timed FX/automation between them in the three places from AGENTS.md:
        #    at start, inside a mid-piece tempo_map, and inside an enclosing bus(fx=...).
        contexts = [
            ("at_start", "", ""),
            (
                "in_tempo_map",
                "sleep(0.1)\nwith tempo_map([(0, 180), (1, 240)], curve='linear'):\n    sleep(0.1)\n",
                "    ",
            ),
            (
                "in_band_bus",
                "with bus('band', fx=fx('hpf', cutoff='80hz')):\n",
                "    ",
            ),
        ]
        for ctx_label, prefix, indent in contexts:
            with self.subTest(context=ctx_label):
                body = (
                    "with bus('outer', amp=[(0, 0.5), (1, 0.5)]):\n"
                    "    with fx('lpf', cutoff='300hz', slope=24):\n"
                    "        with fx('echo', phase=0.125, decay=0.25, mix=0.4):\n"
                    "            with bus('inner', amp=0.5):\n"
                    "                @in_thread(name='lead')\n"
                    "                def _lead():\n"
                    "                    play('C5', synth='saw', sustain=0.15, release=0.05, amp=0.6)\n"
                    "                    sleep(0.25)\n"
                )
                ind_body = "\n".join(indent + l for l in body.splitlines())
                full_body = "\n".join("    " + l for l in (prefix + ind_body).splitlines())
                sp = os.path.join(self.tmp.name, f"p62_{ctx_label}.py")
                with open(sp, "w", encoding="utf-8") as f:
                    f.write(
                        "from monochord import *\n"
                        "from monochord import bus\n"
                        "with run_track('out.wav', play_after=False, tail='cut'):\n"
                        "    use_bpm(240)\n"
                        f"{full_body}\n"
                        "    sleep(0.35)\n"
                    )
                w_c_no = os.path.join(self.tmp.name, f"p62_{ctx_label}_no.wav")
                w_c_bst = os.path.join(self.tmp.name, f"p62_{ctx_label}_bst.wav")
                bst_c_dir = os.path.join(self.tmp.name, f"p62_{ctx_label}_bst_dir")
                c_chk = check_script(sp, analyze_audio=True)
                c_no = render_script(sp, output=w_c_no, stems_dir=None, lufs=False)
                c_bst = render_script(sp, output=w_c_bst, stems_dir=bst_c_dir, bus_stems=True, lufs=False)
                self.assertTrue(c_chk["ok"], c_chk)
                self.assertTrue(c_no["ok"], c_no)
                self.assertTrue(c_bst["ok"], c_bst)

                with open(w_c_no, "rb") as f1, open(w_c_bst, "rb") as f2:
                    self.assertEqual(f1.read(), f2.read())

                for rep in (c_chk, c_no, c_bst):
                    tr = rep["tracks"][0]
                    # Quickfix 6: inner is metered at its own output before intervening 300Hz LPF + outer 0.5 amp_env
                    self.assertGreater(tr["buses"]["inner"]["rms_db"] - tr["buses"]["outer"]["rms_db"], 10.0)
                    self.assertAlmostEqual(tr["buses"]["outer"]["rms_db"], tr["rms_db"], delta=0.2)
                    self.assertAlmostEqual(tr["buses"]["outer"]["peak_db"], tr["peak_db"], delta=0.2)
                    self.assertEqual(tr["buses"]["inner"], c_chk["tracks"][0]["buses"]["inner"])
                    self.assertEqual(tr["buses"]["outer"], c_chk["tracks"][0]["buses"]["outer"])

                st_map = {s["source"]: s for s in c_bst["tracks"][0]["stems"]}
                self.assertAlmostEqual(st_map["stem_inner"]["rms_db"], c_bst["tracks"][0]["buses"]["inner"]["rms_db"], delta=0.15)
                self.assertAlmostEqual(st_map["stem_outer"]["rms_db"], c_bst["tracks"][0]["buses"]["outer"]["rms_db"], delta=0.15)
                self.assertGreater(st_map["stem_inner"]["centroid_hz"], 1000.0)
                self.assertLess(st_map["stem_outer"]["centroid_hz"], 600.0)

        # 3. Single bus with scalar and breakpoint amp containing an inner `with fx(...)` block:
        #    amp=0.5 must be applied once (matching identical script without transparent `fx('level', amp=1.0)`),
        #    and outer with both its own `fx=` AND an inner `with fx(...)` around `bus('inner')` chains all FX cleanly.
        for amp_expr in ("0.5", "[(0, 0.5), (1, 0.5)]"):
            with self.subTest(outer_amp=amp_expr):
                sp_plain = os.path.join(self.tmp.name, "p62_plain.py")
                sp_fx = os.path.join(self.tmp.name, "p62_with_fx.py")
                for path, wrap_fx in ((sp_plain, False), (sp_fx, True)):
                    fx_line = "        with fx('level', amp=1.0):\n    " if wrap_fx else ""
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(
                            "from monochord import *\n"
                            "from monochord import bus\n"
                            "with run_track('out.wav', play_after=False, tail='cut'):\n"
                            "    use_bpm(240)\n"
                            f"    with bus('outer', amp={amp_expr}):\n"
                            f"{fx_line}        play('A4', synth='sine', sustain=0.15, release=0.05, amp=0.4)\n"
                            "        play('E4', synth='sine', sustain=0.15, release=0.05, amp=0.2)\n"
                            "    sleep(0.25)\n"
                        )
                chk_plain = check_script(sp_plain, analyze_audio=True)["tracks"][0]
                chk_fx = check_script(sp_fx, analyze_audio=True)["tracks"][0]
                self.assertAlmostEqual(chk_fx["peak_db"], chk_plain["peak_db"], delta=0.05)
                self.assertAlmostEqual(chk_fx["buses"]["outer"]["peak_db"], chk_plain["buses"]["outer"]["peak_db"], delta=0.05)
                self.assertAlmostEqual(chk_fx["buses"]["outer"]["rms_db"], chk_plain["buses"]["outer"]["rms_db"], delta=0.05)

        sp_both = os.path.join(self.tmp.name, "p62_outer_fx_and_inner_fx.py")
        with open(sp_both, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with bus('outer', fx=fx('reverb', room=0.5, mix=0.4), amp=0.5):\n"
                "        with fx('lpf', cutoff='300hz', slope=24):\n"
                "            with bus('inner', amp=0.25):\n"
                "                @in_thread(name='lead')\n"
                "                def _lead():\n"
                "                    play('C5', synth='saw', sustain=0.15, release=0.05, amp=0.6)\n"
                "                    sleep(0.25)\n"
                "    sleep(0.35)\n"
            )
        bst_both_dir = os.path.join(self.tmp.name, "p62_both_bst")
        r_both = render_script(
            sp_both,
            output=os.path.join(self.tmp.name, "p62_both.wav"),
            stems_dir=bst_both_dir,
            bus_stems=True,
            lufs=False,
        )
        self.assertTrue(r_both["ok"], r_both)
        tr_both = r_both["tracks"][0]
        st_both = {s["source"]: s for s in tr_both["stems"]}
        self.assertGreater(tr_both["buses"]["inner"]["rms_db"] - tr_both["buses"]["outer"]["rms_db"], 10.0)
        self.assertAlmostEqual(tr_both["buses"]["outer"]["rms_db"], tr_both["rms_db"], delta=0.15)
        self.assertAlmostEqual(st_both["stem_inner"]["rms_db"], tr_both["buses"]["inner"]["rms_db"], delta=0.15)
        self.assertAlmostEqual(st_both["stem_outer"]["rms_db"], tr_both["buses"]["outer"]["rms_db"], delta=0.15)
        self.assertGreater(st_both["stem_inner"]["centroid_hz"], 1000.0)
        self.assertLess(st_both["stem_outer"]["centroid_hz"], 600.0)

    def test_bus_and_stem_peak_agree_above_limiter_knee(self):
        """Priority 6.2: When a bus or stem exceeds LIMITER_KNEE (0.8), `buses.<bus>.peak` and `stem_<bus>.peak` agree across check and render."""
        import math
        from monochord.check import check_script
        from monochord.render import render_script

        sp = os.path.join(self.tmp.name, "hot_bus_peak.py")
        with open(sp, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False, tail='cut', gain_db=6.0):\n"
                "    use_bpm(240)\n"
                "    with bus('ballroom', fx=fx('level', amp=1.2), send=1.0):\n"
                "        with bus('keys', amp=1.3):\n"
                "            @in_thread(name='piano_rh')\n"
                "            def _p():\n"
                "                play('A4', synth='sine', attack=0.005, sustain=0.2, release=0.05, amp=0.6)\n"
                "                sleep(0.25)\n"
            )
        w_no = os.path.join(self.tmp.name, "hot_no.wav")
        w_st = os.path.join(self.tmp.name, "hot_st.wav")
        w_bst = os.path.join(self.tmp.name, "hot_bst.wav")
        st_dir = os.path.join(self.tmp.name, "hot_st_dir")
        bst_dir = os.path.join(self.tmp.name, "hot_bst_dir")

        chk = check_script(sp, analyze_audio=True)
        r_no = render_script(sp, output=w_no, stems_dir=None, lufs=False)
        r_st = render_script(sp, output=w_st, stems_dir=st_dir, lufs=False)
        r_bst = render_script(sp, output=w_bst, stems_dir=bst_dir, bus_stems=True, lufs=False)
        self.assertTrue(chk["ok"], chk)
        self.assertTrue(r_no["ok"], r_no)
        self.assertTrue(r_st["ok"], r_st)
        self.assertTrue(r_bst["ok"], r_bst)

        # Master pre_limiter_peak is well above 1.0, while bus/stem peaks are post-limiter (in (0.8, 1.0])
        self.assertGreater(chk["tracks"][0]["pre_limiter_peak"], 1.2)
        for b_name in ("ballroom", "keys"):
            b_pk = chk["tracks"][0]["buses"][b_name]["peak"]
            self.assertGreater(b_pk, 0.85)
            self.assertLessEqual(b_pk, 1.0)
            for rep in (r_no, r_st, r_bst):
                self.assertEqual(rep["tracks"][0]["buses"][b_name], chk["tracks"][0]["buses"][b_name])

        # Send-bus stem (`stem_ballroom`) and thread stem (`piano_rh`) agree between `check --audio` and `render --stems`
        chk_stems = {s["source"]: s for s in chk["tracks"][0]["stems"]}
        ren_stems = {s["source"]: s for s in r_st["tracks"][0]["stems"]}
        bst_stems = {s["source"]: s for s in r_bst["tracks"][0]["stems"]}

        for src in ("stem_ballroom", "piano_rh"):
            self.assertAlmostEqual(chk_stems[src]["peak"], ren_stems[src]["peak"], delta=0.001)
            self.assertAlmostEqual(chk_stems[src]["peak_db"], ren_stems[src]["peak_db"], delta=0.1)
            self.assertAlmostEqual(chk_stems[src]["rms_db"], ren_stems[src]["rms_db"], delta=0.1)

        # `buses.<name>.peak` and `stem_<name>.peak` agree for both `ballroom` and `keys`
        for b_name in ("ballroom", "keys"):
            bus_info = r_bst["tracks"][0]["buses"][b_name]
            stem_info = bst_stems[f"stem_{b_name}"]
            self.assertAlmostEqual(bus_info["peak"], stem_info["peak"], delta=0.001)
            self.assertAlmostEqual(bus_info["peak_db"], stem_info["peak_db"], delta=0.1)
            self.assertAlmostEqual(bus_info["true_peak_db"], stem_info["true_peak_db"], delta=0.15)
            self.assertAlmostEqual(bus_info["rms_db"], stem_info["rms_db"], delta=0.1)

    def test_single_stem_idle_limiter_stem_and_master_agree_on_lra_and_climax_headroom(self):
        """Priority 6.3: On a single-stem track with an idle limiter, stem/thread and master agree on loudness_range_lu and climax_headroom_db across check --audio, render, and render --stems."""
        from monochord.check import check_script
        from monochord.loudness import WavStreamReader
        from monochord.render import render_script

        # Modelled on single-thread oud-body piece: quiet drone + dynamic pluck climax + decaying tail
        # with idle master limiter (peak < 0.8) and >= 6s span so 3s BS.1770 LRA windows resolve cleanly.
        sp = os.path.join(self.tmp.name, "tanbur_repro.py")
        with open(sp, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('tanbur.wav', play_after=False):\n"
                "    use_bpm(60)\n"
                "    use_tempo_map([(0, 60), (4.0, 56), (7.7, 60)], curve='linear')\n"
                "    @in_thread(name='tanbur_and_drone')\n"
                "    def tanbur_and_drone():\n"
                "        with fx('body', profile='oud', mix=0.6):\n"
                "            # Quiet opening drone and sparse plucks (~3.1s)\n"
                "            play('D2', synth='saw', amp=0.045, attack=0.2, sustain=2.6, release=0.4, cutoff=550)\n"
                "            play('A2', synth='pluck', amp=0.08, sustain=0.8, release=0.3, pluck_decay=0.85, damp=0.25)\n"
                "            sleep(3.1)\n"
                "            # Short loud climax phrase (~1.5s)\n"
                "            play('D2', synth='saw', amp=0.14, attack=0.05, sustain=1.2, release=0.3, cutoff=950)\n"
                "            for n, a in [('D4', 0.45), ('F4', 0.52), ('A4', 0.58)]:\n"
                "                play(n, synth='pluck', amp=a, sustain=0.35, release=0.15, pluck_decay=0.88, damp=0.2)\n"
                "                sleep(0.5)\n"
                "            # Quiet closing phrase and decaying tail (~3.1s)\n"
                "            play('D2', synth='saw', amp=0.04, attack=0.2, sustain=2.4, release=0.5, cutoff=500)\n"
                "            play('A3', synth='pluck', amp=0.08, sustain=0.8, release=0.4, pluck_decay=0.85, damp=0.3)\n"
                "            sleep(3.1)\n"
            )

        w_st = os.path.join(self.tmp.name, "tanbur_st.wav")
        st_dir = os.path.join(self.tmp.name, "tanbur_stems")
        w_nl = os.path.join(self.tmp.name, "tanbur_nl.wav")
        st_nl_dir = os.path.join(self.tmp.name, "tanbur_stems_nl")

        chk = check_script(sp, analyze_audio=True)
        r_st = render_script(sp, output=w_st, stems_dir=st_dir, lufs=True, no_backup=True, no_midi=True)
        r_nl = render_script(sp, output=w_nl, stems_dir=st_nl_dir, lufs=False, no_backup=True, no_midi=True)

        self.assertTrue(chk["ok"], chk)
        self.assertTrue(r_st["ok"], r_st)
        self.assertTrue(r_nl["ok"], r_nl)

        ct = chk["tracks"][0]
        self.assertLessEqual(ct["pre_limiter_peak"], 0.8)
        self.assertEqual(ct["gain_reduction_db"], {"max": 0.0, "mean": 0.0})
        self.assertGreater(ct["loudness_range_lu"], 5.0)
        self.assertGreater(ct["climax_headroom_db"], 2.0)

        cs = ct["stems"][0]
        cth = ct["threads"][0]
        rt_st = r_st["tracks"][0]
        rs_st = rt_st["stems"][0]
        rth_st = rt_st["threads"][0]

        agreed_keys = (
            "peak",
            "peak_db",
            "true_peak_db",
            "rms_db",
            "lufs",
            "max_short_term_lufs",
            "loudness_range_lu",
            "climax_headroom_db",
            "centroid_hz",
            "crest_db",
            "spectrum_db",
            "stereo_correlation",
            "stereo_correlation_low",
            "stereo_correlation_high",
        )
        for k in agreed_keys:
            ref_val = ct[k]
            for label, obj in (
                ("check.stem", cs),
                ("check.thread", cth),
                ("render_stems.track", rt_st),
                ("render_stems.stem", rs_st),
                ("render_stems.thread", rth_st),
            ):
                self.assertEqual(
                    obj[k],
                    ref_val,
                    f"Mismatch on {k} for {label}: got {obj[k]!r}, expected {ref_val!r}",
                )

        # Single-stem WAV and master WAV have identical PCM sample data
        with WavStreamReader(w_st) as rm, WavStreamReader(rs_st["path"]) as rst:
            ch_m = rm.read_all_channels()
            ch_s = rst.read_all_channels()
        np.testing.assert_array_equal(ch_m[0], ch_s[0])
        np.testing.assert_array_equal(ch_m[1], ch_s[1])

        # With lufs=False, track, stem, and thread also agree on loudness_range_lu and climax_headroom_db
        rt_nl = r_nl["tracks"][0]
        rs_nl = rt_nl["stems"][0]
        rth_nl = rt_nl["threads"][0]
        for k in ("peak", "peak_db", "rms_db", "loudness_range_lu", "climax_headroom_db", "spectrum_db"):
            self.assertEqual(rs_nl[k], rt_nl[k], f"lufs=False stem vs track mismatch on {k}")
            self.assertEqual(rth_nl[k], rt_nl[k], f"lufs=False thread vs track mismatch on {k}")
        # 3s window in lufs=False stays close to 3s K-weighted short-term window (not inflated by 1s windows)
        self.assertAlmostEqual(rt_nl["loudness_range_lu"], ct["loudness_range_lu"], delta=1.5)
        self.assertAlmostEqual(rt_nl["climax_headroom_db"], ct["climax_headroom_db"], delta=1.5)

        # Adding a silent secondary thread (amp=0.0) does not mark a top-level nonlinear FX as shared
        sp_sil = os.path.join(self.tmp.name, "tanbur_silent_th.py")
        with open(sp_sil, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('tanbur_sil.wav', play_after=False):\n"
                "    use_bpm(120)\n"
                "    with fx('compressor', threshold_db=-24.0, ratio=2.0):\n"
                "        @in_thread(name='solo')\n"
                "        def solo():\n"
                "            play('D3', synth='saw', amp=0.04, sustain=2.5, release=0.5, cutoff=600)\n"
                "            sleep(2.0)\n"
                "            play('A4', synth='pluck', amp=0.45, sustain=1.5, release=0.5)\n"
                "            sleep(2.5)\n"
                "        @in_thread(name='muted')\n"
                "        def muted():\n"
                "            play('D2', synth='saw', amp=0.0, sustain=3.0, release=0.5)\n"
                "            sleep(4.5)\n"
            )
        chk_sil = check_script(sp_sil, analyze_audio=True)
        self.assertTrue(chk_sil["ok"], chk_sil)
        t_sil = chk_sil["tracks"][0]
        solo_stem = next(s for s in t_sil["stems"] if s["source"] == "solo")
        self.assertNotIn("shared_nonlinear_fx", solo_stem)
        for k in ("peak", "peak_db", "rms_db", "lufs", "loudness_range_lu", "climax_headroom_db"):
            self.assertEqual(solo_stem[k], t_sil[k], f"solo stem vs track mismatch on {k}")

    def test_reentered_bus_amp_envelope_holds_across_silent_gap_in_all_three_places(self):
        """Re-entering a named bus(..., amp=[...]) holds the previous block's final amp across gaps."""
        from monochord.dsl.time import section

        sr = 44100

        def _render_mono(bk):
            return np.frombuffer(bk.render_pcm(), dtype="<i2").reshape(-1, 2)[:, 0].astype(np.float64) / 32768.0

        # 1. At the start (Quickfix 1 repro with sections, 240 BPM for fast rendering)
        with run_track(None, play_after=False, tail="cut") as s1:
            use_bpm(240)
            with section("cut_1", beats=4):
                with bus("hall", fx=fx("reverb", room=0.95, damp=0.2, mix=1.0), amp=[(0, 1.0), (3.5, 1.0), (4.0, 0.0)]):
                    play("C4", synth="saw", amp=0.5, sustain=3.5, release=0.5)
            with section("silence_gap", beats=4):
                sleep(4)
            with section("cut_2", beats=4):
                with bus("hall", amp=[(0, 1.0), (3.5, 1.0), (4.0, 0.0)]):
                    play("G4", synth="saw", amp=0.5, sustain=3.5, release=0.5)
            s1.backend.sections = s1.sections
            s1.backend.compute_lufs = False
            _render_mono(s1.backend)
            secs = {s["name"]: s for s in s1.backend.section_stats}
            self.assertGreater(secs["cut_1"]["rms_db"], -25.0)
            self.assertEqual(secs["silence_gap"]["rms_db"], -120.0)
            self.assertEqual(secs["silence_gap"]["peak_db"], -120.0)
            self.assertGreater(secs["cut_2"]["rms_db"], -25.0)

        # 2. Inside a tempo_map entered mid-piece
        with run_track(None, play_after=False, tail="cut") as s_tm:
            use_bpm(240)
            sleep(2.0)  # 0.5s elapsed at beat 2
            with tempo_map([(0, 120), (3, 120)], curve="linear"):  # 0.5s/beat from beat 2..5
                with bus(
                    "hall_tm",
                    fx=fx("reverb", room=0.95, damp=0.2, mix=1.0),
                    amp=[(0, 1.0), (0.75, 1.0), (1.0, 0.0)],
                ):
                    play("C4", synth="saw", amp=0.5, sustain=0.75, release=0.25)
                    sleep(1.0)  # beat 3 (1.0s)
                sleep(1.0)  # silent gap beat 3..4 (1.0s..1.5s)
                with bus("hall_tm", amp=[(0, 1.0), (0.75, 1.0), (1.0, 0.0)]):
                    play("G4", synth="saw", amp=0.5, sustain=0.75, release=0.25)
                    sleep(1.0)  # beat 5 (2.0s)
            audio_tm = _render_mono(s_tm.backend)
            self.assertGreater(float(np.max(np.abs(audio_tm[int(0.55 * sr) : int(0.95 * sr)]))), 0.05)
            self.assertEqual(float(np.max(np.abs(audio_tm[int(1.0 * sr) : int(1.5 * sr)]))), 0.0)
            self.assertGreater(float(np.max(np.abs(audio_tm[int(1.55 * sr) : int(1.95 * sr)]))), 0.05)

        # 3. Inside an outer bus(fx=...), and re-entering without explicit amp=[...] restores scalar amp
        with run_track(None, play_after=False, tail="cut") as s_outer:
            use_bpm(240)  # 0.25s/beat
            with bus("outer", fx=fx("lpf", cutoff="4000hz")):
                with bus(
                    "hall_in",
                    fx=fx("reverb", room=0.95, damp=0.2, mix=1.0),
                    amp=[(0, 1.0), (1.5, 1.0), (2.0, 0.0)],
                ):
                    play("C4", synth="saw", amp=0.5, sustain=1.5, release=0.5)
                    sleep(2.0)  # 0.0s..0.5s
                sleep(2.0)  # silent gap 0.5s..1.0s
                with bus("hall_in"):  # scalar default amp=1.0 after envelope block
                    play("G4", synth="saw", amp=0.5, sustain=1.5, release=0.5)
                    sleep(2.0)  # 1.0s..1.5s
            audio_outer = _render_mono(s_outer.backend)
            self.assertGreater(float(np.max(np.abs(audio_outer[int(0.05 * sr) : int(0.45 * sr)]))), 0.05)
            self.assertLess(float(np.max(np.abs(audio_outer[int(0.5 * sr) : int(1.0 * sr)]))), 1e-4)
            self.assertEqual(float(np.max(np.abs(audio_outer[int(0.51 * sr) : int(1.0 * sr)]))), 0.0)
            self.assertGreater(float(np.max(np.abs(audio_outer[int(1.05 * sr) : int(1.45 * sr)]))), 0.05)

    def test_insert_bus_post_enclosing_fx_and_outer_bus_telemetry(self):
        """Priority 2.1: Insert-bus telemetry (`buses.<name>`) and `--bus-stems` (`stem_<bus>.wav`) reflect enclosing `with fx(...)` and outer `bus(..., fx=..., amp=...)` and agree with voice stems and master."""
        from monochord.check import check_script
        from monochord.render import render_script

        # 1. Insert bus inside enclosing `with fx("eq", low_shelf=-12, mid_gain=-12, high_shelf=-12):`
        #    across the three places from AGENTS.md: at start, in mid-piece tempo_map, and inside outer bus(fx=...).
        contexts = [
            ("at_start", "", ""),
            (
                "in_tempo_map",
                "sleep(0.25)\nwith tempo_map([(0, 180), (1, 240)], curve='linear'):\n    sleep(0.25)\n",
                "    ",
            ),
            (
                "in_outer_bus",
                "with bus('band', fx=fx('hpf', cutoff='80hz')):\n",
                "    ",
            ),
        ]
        for ctx_label, prefix, indent in contexts:
            with self.subTest(case="enclosing_eq", context=ctx_label):
                body_eq = (
                    "with fx('eq', low_shelf=-12, mid_gain=-12, high_shelf=-12, mid_freq=500):\n"
                    "    with bus('ins', fx=fx('lpf', cutoff=2000)):\n"
                    "        @in_thread(name='lead')\n"
                    "        def _lead():\n"
                    "            play('C4', synth='saw', sustain=0.3, release=0.05, amp=0.5)\n"
                    "            sleep(0.4)\n"
                )
                body_ref = (
                    "with fx('eq', low_shelf=-12, mid_gain=-12, high_shelf=-12, mid_freq=500):\n"
                    "    with fx('lpf', cutoff=2000):\n"
                    "        @in_thread(name='lead')\n"
                    "        def _lead():\n"
                    "            play('C4', synth='saw', sustain=0.3, release=0.05, amp=0.5)\n"
                    "            sleep(0.4)\n"
                )
                body_no_eq = (
                    "with bus('ins', fx=fx('lpf', cutoff=2000)):\n"
                    "    @in_thread(name='lead')\n"
                    "    def _lead():\n"
                    "        play('C4', synth='saw', sustain=0.3, release=0.05, amp=0.5)\n"
                    "        sleep(0.4)\n"
                )
                paths = {}
                for tag, b_src in (("eq", body_eq), ("ref", body_ref), ("no_eq", body_no_eq)):
                    ind_b = "\n".join(indent + l for l in b_src.splitlines())
                    full_b = "\n".join("    " + l for l in (prefix + ind_b).splitlines())
                    sp = os.path.join(self.tmp.name, f"p21_eq_{ctx_label}_{tag}.py")
                    with open(sp, "w", encoding="utf-8") as f:
                        f.write(
                            "from monochord import *\n"
                            "from monochord import bus\n"
                            "with run_track('out.wav', play_after=False, tail='cut'):\n"
                            "    use_bpm(240)\n"
                            f"{full_b}\n"
                            "    sleep(0.5)\n"
                        )
                    paths[tag] = sp

                w_no = os.path.join(self.tmp.name, f"p21_eq_{ctx_label}_no.wav")
                w_st = os.path.join(self.tmp.name, f"p21_eq_{ctx_label}_st.wav")
                w_bst = os.path.join(self.tmp.name, f"p21_eq_{ctx_label}_bst.wav")
                w_ref = os.path.join(self.tmp.name, f"p21_eq_{ctx_label}_ref.wav")
                st_dir = os.path.join(self.tmp.name, f"p21_eq_{ctx_label}_st_dir")
                bst_dir = os.path.join(self.tmp.name, f"p21_eq_{ctx_label}_bst_dir")

                chk_eq = check_script(paths["eq"], analyze_audio=True)
                chk_no_eq = check_script(paths["no_eq"], analyze_audio=True)
                r_no = render_script(paths["eq"], output=w_no, stems_dir=None, lufs=False)
                r_st = render_script(paths["eq"], output=w_st, stems_dir=st_dir, lufs=False)
                r_bst = render_script(paths["eq"], output=w_bst, stems_dir=bst_dir, bus_stems=True, lufs=False)
                r_ref = render_script(paths["ref"], output=w_ref, stems_dir=None, lufs=False)

                self.assertTrue(chk_eq["ok"], chk_eq)
                self.assertTrue(chk_no_eq["ok"], chk_no_eq)
                self.assertTrue(r_no["ok"], r_no)
                self.assertTrue(r_st["ok"], r_st)
                self.assertTrue(r_bst["ok"], r_bst)
                self.assertTrue(r_ref["ok"], r_ref)

                # Master mix must not double-apply the -12 dB EQ and must match the bus-free reference
                with open(w_no, "rb") as f1, open(w_st, "rb") as f2, open(w_bst, "rb") as f3, open(w_ref, "rb") as f4:
                    b_master = f1.read()
                    self.assertEqual(b_master, f2.read())
                    self.assertEqual(b_master, f3.read())
                    self.assertEqual(b_master, f4.read())

                no_eq_ins_rms = chk_no_eq["tracks"][0]["buses"]["ins"]["rms_db"]
                for rep in (chk_eq, r_no, r_st, r_bst):
                    tr = rep["tracks"][0]
                    b_ins = tr["buses"]["ins"]
                    # Quickfix 6: buses.ins is metered at ins's own output before enclosing -12 dB EQ, while master/lead reflect the EQ
                    self.assertAlmostEqual(b_ins["rms_db"], no_eq_ins_rms, delta=0.15)
                    self.assertGreater(b_ins["rms_db"] - tr["rms_db"], 9.0)

                stems_bst = {s["source"]: s for s in r_bst["tracks"][0]["stems"]}
                tr_bst = r_bst["tracks"][0]
                self.assertAlmostEqual(stems_bst["lead"]["rms_db"], tr_bst["rms_db"], delta=0.15)
                self.assertAlmostEqual(stems_bst["stem_ins"]["rms_db"], tr_bst["buses"]["ins"]["rms_db"], delta=0.15)
                self.assertAlmostEqual(stems_bst["stem_ins"]["peak_db"], tr_bst["buses"]["ins"]["peak_db"], delta=0.15)
                self.assertGreater(stems_bst["stem_ins"]["rms_db"] - stems_bst["lead"]["rms_db"], 9.0)

        # 2. Insert bus nested inside outer `with bus("grp", fx=fx("lpf", cutoff=800), amp=0.25):`
        sp_grp = os.path.join(self.tmp.name, "p21_grp.py")
        sp_grp_ref = os.path.join(self.tmp.name, "p21_grp_ref.py")
        sp_ins_only = os.path.join(self.tmp.name, "p21_ins_only.py")
        with open(sp_grp, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with bus('grp', fx=fx('lpf', cutoff=800), amp=0.25):\n"
                "        with bus('ins', fx=fx('lpf', cutoff=2000)):\n"
                "            @in_thread(name='lead')\n"
                "            def _lead():\n"
                "                play('C5', synth='saw', sustain=0.3, release=0.05, amp=0.5)\n"
                "                sleep(0.4)\n"
                "    sleep(0.5)\n"
            )
        with open(sp_grp_ref, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with fx('lpf', cutoff=800):\n"
                "        with fx('lpf', cutoff=2000):\n"
                "            @in_thread(name='lead')\n"
                "            def _lead():\n"
                "                play('C5', synth='saw', sustain=0.3, release=0.05, amp=0.125)\n"
                "                sleep(0.4)\n"
                "    sleep(0.5)\n"
            )
        with open(sp_ins_only, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with bus('ins', fx=fx('lpf', cutoff=2000)):\n"
                "        @in_thread(name='lead')\n"
                "        def _lead():\n"
                "            play('C5', synth='saw', sustain=0.3, release=0.05, amp=0.5)\n"
                "            sleep(0.4)\n"
                "    sleep(0.5)\n"
            )
        w_grp_no = os.path.join(self.tmp.name, "p21_grp_no.wav")
        w_grp_st = os.path.join(self.tmp.name, "p21_grp_st.wav")
        w_grp_bst = os.path.join(self.tmp.name, "p21_grp_bst.wav")
        w_grp_ref = os.path.join(self.tmp.name, "p21_grp_ref.wav")
        st_grp_dir = os.path.join(self.tmp.name, "p21_grp_st_dir")
        bst_grp_dir = os.path.join(self.tmp.name, "p21_grp_bst_dir")

        chk_grp = check_script(sp_grp, analyze_audio=True)
        chk_ins_only = check_script(sp_ins_only, analyze_audio=True)
        r_grp_no = render_script(sp_grp, output=w_grp_no, stems_dir=None, lufs=False)
        r_grp_st = render_script(sp_grp, output=w_grp_st, stems_dir=st_grp_dir, lufs=False)
        r_grp_bst = render_script(sp_grp, output=w_grp_bst, stems_dir=bst_grp_dir, bus_stems=True, lufs=False)
        r_grp_ref = render_script(sp_grp_ref, output=w_grp_ref, stems_dir=None, lufs=False)

        self.assertTrue(chk_grp["ok"], chk_grp)
        self.assertTrue(r_grp_no["ok"], r_grp_no)
        self.assertTrue(r_grp_st["ok"], r_grp_st)
        self.assertTrue(r_grp_bst["ok"], r_grp_bst)
        self.assertTrue(r_grp_ref["ok"], r_grp_ref)

        with open(w_grp_no, "rb") as f1, open(w_grp_st, "rb") as f2, open(w_grp_bst, "rb") as f3, open(w_grp_ref, "rb") as f4:
            b_grp_m = f1.read()
            self.assertEqual(b_grp_m, f2.read())
            self.assertEqual(b_grp_m, f3.read())
            self.assertEqual(b_grp_m, f4.read())

        ins_only_rms = chk_ins_only["tracks"][0]["buses"]["ins"]["rms_db"]
        for rep in (chk_grp, r_grp_no, r_grp_st, r_grp_bst):
            tr = rep["tracks"][0]
            b_ins = tr["buses"]["ins"]
            b_grp = tr["buses"]["grp"]
            # Quickfix 6: inner ins matches standalone ins_only, while outer grp has amp=0.25 (-12.04 dB) + 800 Hz LPF
            self.assertAlmostEqual(b_ins["rms_db"], ins_only_rms, delta=0.15)
            self.assertGreater(b_ins["rms_db"] - b_grp["rms_db"], 12.0)
            self.assertAlmostEqual(b_grp["rms_db"], tr["rms_db"], delta=0.15)
            self.assertAlmostEqual(b_grp["peak_db"], tr["peak_db"], delta=0.15)

        stems_grp_bst = {s["source"]: s for s in r_grp_bst["tracks"][0]["stems"]}
        tr_grp_bst = r_grp_bst["tracks"][0]
        self.assertAlmostEqual(stems_grp_bst["lead"]["rms_db"], tr_grp_bst["rms_db"], delta=0.15)
        self.assertAlmostEqual(stems_grp_bst["stem_ins"]["rms_db"], tr_grp_bst["buses"]["ins"]["rms_db"], delta=0.15)
        self.assertAlmostEqual(stems_grp_bst["stem_grp"]["rms_db"], tr_grp_bst["buses"]["grp"]["rms_db"], delta=0.15)
        self.assertGreater(stems_grp_bst["stem_ins"]["centroid_hz"], stems_grp_bst["lead"]["centroid_hz"] + 200.0)
        self.assertAlmostEqual(stems_grp_bst["stem_grp"]["centroid_hz"], stems_grp_bst["lead"]["centroid_hz"], delta=1.0)

        # 3. Two sibling insert buses inside outer `grp`: each inner bus reflects outer `grp` on its own signal,
        #    while `grp` reflects their sum (matching master).
        sp_two = os.path.join(self.tmp.name, "p21_two_ins.py")
        with open(sp_two, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with bus('grp', fx=fx('lpf', cutoff=800), amp=0.25):\n"
                "        with bus('ins', fx=fx('lpf', cutoff=2000)):\n"
                "            @in_thread(name='lead')\n"
                "            def _lead():\n"
                "                play('C5', synth='saw', sustain=0.3, release=0.05, amp=0.5)\n"
                "                sleep(0.4)\n"
                "        with bus('ins2', fx=fx('lpf', cutoff=2000)):\n"
                "            @in_thread(name='harmony')\n"
                "            def _harm():\n"
                "                play('E4', synth='saw', sustain=0.3, release=0.05, amp=0.5)\n"
                "                sleep(0.4)\n"
                "    sleep(0.5)\n"
            )
        bst_two_dir = os.path.join(self.tmp.name, "p21_two_bst_dir")
        r_two = render_script(
            sp_two,
            output=os.path.join(self.tmp.name, "p21_two.wav"),
            stems_dir=bst_two_dir,
            bus_stems=True,
            lufs=False,
        )
        self.assertTrue(r_two["ok"], r_two)
        tr_two = r_two["tracks"][0]
        st_two = {s["source"]: s for s in tr_two["stems"]}
        # `ins` in the 2-bus script has the exact same pre-grp level as `ins` in the 1-bus script
        self.assertAlmostEqual(tr_two["buses"]["ins"]["rms_db"], tr_grp_bst["buses"]["ins"]["rms_db"], delta=0.15)
        self.assertAlmostEqual(st_two["stem_ins"]["rms_db"], tr_two["buses"]["ins"]["rms_db"], delta=0.15)
        self.assertAlmostEqual(st_two["stem_ins2"]["rms_db"], tr_two["buses"]["ins2"]["rms_db"], delta=0.15)
        self.assertGreater(st_two["stem_ins"]["rms_db"] - st_two["lead"]["rms_db"], 11.8)
        self.assertGreater(st_two["stem_ins2"]["rms_db"] - st_two["harmony"]["rms_db"], 11.8)
        self.assertAlmostEqual(tr_two["buses"]["grp"]["rms_db"], tr_two["rms_db"], delta=0.15)
        self.assertGreater(tr_two["buses"]["grp"]["rms_db"], st_two["lead"]["rms_db"] + 1.5)

        # 4. Shared nonlinear FX on outer `grp`: flags `stem_ins` and `stem_ins2` (and thread stems) when two
        #    insert buses feed `grp`, does NOT flag `stem_grp` or single-bus `ins -> grp`, and never double-counts GR.
        sp_nl_one = os.path.join(self.tmp.name, "p21_nl_one.py")
        sp_nl_two = os.path.join(self.tmp.name, "p21_nl_two.py")
        with open(sp_nl_one, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with bus('grp', fx=fx('compressor', threshold_db=-24, ratio=6)):\n"
                "        with bus('ins', fx=fx('lpf', cutoff=2000)):\n"
                "            @in_thread(name='lead')\n"
                "            def _lead():\n"
                "                play('C4', synth='saw', sustain=0.3, release=0.05, amp=0.5)\n"
                "                sleep(0.4)\n"
                "    sleep(0.5)\n"
            )
        with open(sp_nl_two, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with bus('grp', fx=fx('compressor', threshold_db=-24, ratio=6)):\n"
                "        with bus('ins', fx=fx('lpf', cutoff=2000)):\n"
                "            @in_thread(name='lead')\n"
                "            def _lead():\n"
                "                play('C4', synth='saw', sustain=0.3, release=0.05, amp=0.5)\n"
                "                sleep(0.4)\n"
                "        with bus('ins2', fx=fx('lpf', cutoff=2000)):\n"
                "            @in_thread(name='harmony')\n"
                "            def _harm():\n"
                "                play('E4', synth='saw', sustain=0.3, release=0.05, amp=0.5)\n"
                "                sleep(0.4)\n"
                "    sleep(0.5)\n"
            )
        r_nl_one = render_script(
            sp_nl_one,
            output=os.path.join(self.tmp.name, "p21_nl_one.wav"),
            stems_dir=os.path.join(self.tmp.name, "p21_nl_one_bst"),
            bus_stems=True,
            lufs=False,
        )
        self.assertTrue(r_nl_one["ok"], r_nl_one)
        st_nl_one = {s["source"]: s for s in r_nl_one["tracks"][0]["stems"]}
        for src_name in ("lead", "stem_ins", "stem_grp"):
            self.assertNotIn("shared_nonlinear_fx", st_nl_one[src_name])

        chk_nl_two = check_script(sp_nl_two, analyze_audio=True)
        r_nl_two_no = render_script(
            sp_nl_two,
            output=os.path.join(self.tmp.name, "p21_nl_two_no.wav"),
            stems_dir=None,
            lufs=False,
        )
        r_nl_two_bst = render_script(
            sp_nl_two,
            output=os.path.join(self.tmp.name, "p21_nl_two_bst.wav"),
            stems_dir=os.path.join(self.tmp.name, "p21_nl_two_bst_dir"),
            bus_stems=True,
            lufs=False,
        )
        self.assertTrue(chk_nl_two["ok"], chk_nl_two)
        self.assertTrue(r_nl_two_no["ok"], r_nl_two_no)
        self.assertTrue(r_nl_two_bst["ok"], r_nl_two_bst)
        st_nl_two = {s["source"]: s for s in r_nl_two_bst["tracks"][0]["stems"]}
        for src_name in ("lead", "harmony"):
            self.assertEqual(st_nl_two[src_name].get("shared_nonlinear_fx"), ["compressor"])
            self.assertIn("lacks intermodulation", st_nl_two[src_name].get("note", ""))
        # Insert bus stems are captured at each bus's own output before parent `grp` compressor, so no twin nonlinearity applies
        for src_name in ("stem_ins", "stem_ins2", "stem_grp"):
            self.assertNotIn("shared_nonlinear_fx", st_nl_two[src_name])
        # Compressor GR telemetry on `grp` and track is identical with and without stems (no Phase 2 double-counting)
        self.assertGreater(r_nl_two_no["tracks"][0]["buses"]["grp"]["gain_reduction_db"]["max"], 1.0)
        self.assertEqual(
            r_nl_two_no["tracks"][0]["buses"]["grp"]["gain_reduction_db"],
            r_nl_two_bst["tracks"][0]["buses"]["grp"]["gain_reduction_db"],
        )
        self.assertEqual(
            r_nl_two_no["tracks"][0]["gain_reduction_db"],
            r_nl_two_bst["tracks"][0]["gain_reduction_db"],
        )

    def test_cumulative_series_and_parallel_compressor_gain_reduction_db(self):
        """Priority 2.2: Series compressors sum concurrent GR along the signal path; parallel branches take max."""
        from monochord.check import check_script
        from monochord.render import render_script

        script_path = os.path.join(self.tmp.name, "p22_series_parallel_gr.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    with tempo_map([(0, 240), (1, 180), (2, 240)]):\n"
                "        # 1. At piece start: 2-stage nested series fx('compressor') with intermediate fx('eq') (~4 dB + ~5 dB = ~9 dB)\n"
                "        with section('sec_2stage_fx', beats=1):\n"
                "            with fx('compressor', threshold_db=-23.0, ratio=2.0, attack=0.0, release=0.2):\n"
                "                with fx('eq', low_shelf=0.0):\n"
                "                    with fx('compressor', threshold_db=-17.0, ratio=2.0, attack=0.0, release=0.2):\n"
                "                        play('C4', synth='sine', attack=0.02, sustain=0.85, release=0.02, amp=0.5)\n"
                "                        sleep(1)\n"
                "        # 2. Inside mid-piece tempo_map: 3-stage series bus compressor (~4 dB + ~5 dB + ~3 dB = ~12 dB)\n"
                "        with section('sec_3stage_bus', beats=1):\n"
                "            with bus('chain3', fx=[\n"
                "                fx('compressor', threshold_db=-17.0, ratio=2.0, attack=0.0, release=0.2),\n"
                "                fx('compressor', threshold_db=-23.0, ratio=2.0, attack=0.0, release=0.2),\n"
                "                fx('compressor', threshold_db=-24.0, ratio=2.0, attack=0.0, release=0.2),\n"
                "            ]):\n"
                "                play('C4', synth='sine', attack=0.02, sustain=0.85, release=0.02, amp=0.5)\n"
                "                sleep(1)\n"
                "        # 3. 2 parallel bus compressors active simultaneously (~4 dB and ~6 dB -> section max ~6 dB, not 10 dB)\n"
                "        with section('sec_parallel', beats=1):\n"
                "            with bus('par_a', fx=fx('compressor', threshold_db=-17.0, ratio=2.0, attack=0.0, release=0.2)):\n"
                "                @in_thread(name='t_par_a')\n"
                "                def _pa():\n"
                "                    play('C4', synth='sine', attack=0.02, sustain=0.85, release=0.02, amp=0.5)\n"
                "                    sleep(1)\n"
                "            with bus('par_b', fx=fx('compressor', threshold_db=-21.0, ratio=2.0, attack=0.0, release=0.2)):\n"
                "                @in_thread(name='t_par_b')\n"
                "                def _pb():\n"
                "                    play('G4', synth='sine', attack=0.02, sustain=0.85, release=0.02, amp=0.5)\n"
                "                    sleep(1)\n"
                "            sleep(1)\n"
                "        # 4. Mixed topology inside outer bus(fx=...): 2 parallel buses (~4 dB, ~6 dB) -> shared outer compressor\n"
                "        with section('sec_mixed', beats=1):\n"
                "            with bus('shared_master', fx=fx('compressor', threshold_db=-23.0, ratio=2.0, attack=0.0, release=0.2)):\n"
                "                with bus('mix_a', fx=fx('compressor', threshold_db=-17.0, ratio=2.0, attack=0.0, release=0.2)):\n"
                "                    @in_thread(name='t_mix_a')\n"
                "                    def _ma():\n"
                "                        play('C4', synth='sine', attack=0.02, sustain=0.85, release=0.02, amp=0.5)\n"
                "                        sleep(1)\n"
                "                with bus('mix_b', fx=fx('compressor', threshold_db=-21.0, ratio=2.0, attack=0.0, release=0.2)):\n"
                "                    @in_thread(name='t_mix_b')\n"
                "                    def _mb():\n"
                "                        play('G4', synth='sine', attack=0.02, sustain=0.85, release=0.02, amp=0.5)\n"
                "                        sleep(1)\n"
                "                sleep(1)\n"
            )

        chk = check_script(script_path, analyze_audio=True)
        r_no_stems = render_script(
            script_path,
            output=os.path.join(self.tmp.name, "p22_no_stems.wav"),
            stems_dir=None,
            lufs=False,
        )
        r_bus_stems = render_script(
            script_path,
            output=os.path.join(self.tmp.name, "p22_bus_stems.wav"),
            stems_dir=os.path.join(self.tmp.name, "p22_stems_dir"),
            bus_stems=True,
            lufs=False,
        )
        self.assertTrue(chk["ok"], chk)
        self.assertTrue(r_no_stems["ok"], r_no_stems)
        self.assertTrue(r_bus_stems["ok"], r_bus_stems)

        tr = r_bus_stems["tracks"][0]
        secs = {s["name"]: s for s in tr["sections"]}
        buses = tr["buses"]
        stems = {s["source"]: s for s in tr["stems"]}

        # check --audio, render without stems, and render with --bus-stems all agree on GR telemetry
        self.assertEqual(chk["tracks"][0]["gain_reduction_db"], tr["gain_reduction_db"])
        self.assertEqual(r_no_stems["tracks"][0]["gain_reduction_db"], tr["gain_reduction_db"])
        for b_name in ("chain3", "par_a", "par_b", "mix_a", "mix_b", "shared_master"):
            self.assertEqual(chk["tracks"][0]["buses"][b_name]["gain_reduction_db"], buses[b_name]["gain_reduction_db"])
            self.assertEqual(r_no_stems["tracks"][0]["buses"][b_name]["gain_reduction_db"], buses[b_name]["gain_reduction_db"])
            self.assertEqual(stems[f"stem_{b_name}"]["gain_reduction_db"], buses[b_name]["gain_reduction_db"])
        for s_name in ("sec_2stage_fx", "sec_3stage_bus", "sec_parallel", "sec_mixed"):
            chk_sec = {s["name"]: s for s in chk["tracks"][0]["sections"]}[s_name]
            no_sec = {s["name"]: s for s in r_no_stems["tracks"][0]["sections"]}[s_name]
            self.assertEqual(chk_sec["gain_reduction_db"], secs[s_name]["gain_reduction_db"])
            self.assertEqual(no_sec["gain_reduction_db"], secs[s_name]["gain_reduction_db"])

        # 1. 2-stage series fx('compressor'): ~4.0 dB + ~5.0 dB = ~9.0 dB cumulative series reduction
        self.assertAlmostEqual(secs["sec_2stage_fx"]["gain_reduction_db"]["max"], 9.0, delta=0.35)
        self.assertAlmostEqual(secs["sec_2stage_fx"]["gain_reduction_db"]["mean"], 9.0, delta=0.45)

        # 2. 3-stage series bus('chain3', fx=[...]): ~4.0 dB + ~5.0 dB + ~3.0 dB = ~12.0 dB cumulative reduction
        self.assertAlmostEqual(buses["chain3"]["gain_reduction_db"]["max"], 12.0, delta=0.45)
        self.assertAlmostEqual(buses["chain3"]["gain_reduction_db"]["mean"], 12.0, delta=0.55)
        self.assertAlmostEqual(
            secs["sec_3stage_bus"]["gain_reduction_db"]["max"],
            buses["chain3"]["gain_reduction_db"]["max"],
            delta=0.05,
        )
        self.assertAlmostEqual(
            secs["sec_3stage_bus"]["gain_reduction_db"]["mean"],
            buses["chain3"]["gain_reduction_db"]["mean"],
            delta=0.05,
        )
        # Adding Stage 3 (~3 dB GR) in series after Stage 1 + Stage 2 lowers section audio rms_db by the same ~3 dB
        self.assertAlmostEqual(
            secs["sec_2stage_fx"]["rms_db"] - secs["sec_3stage_bus"]["rms_db"],
            secs["sec_3stage_bus"]["gain_reduction_db"]["mean"] - secs["sec_2stage_fx"]["gain_reduction_db"]["mean"],
            delta=0.25,
        )

        # 3. 2 parallel bus compressors: par_a is ~4.0 dB, par_b is ~6.0 dB -> section is max(gr_a, gr_b) ≈ 6.0 dB (NOT 10.0 dB)
        gr_a_max = buses["par_a"]["gain_reduction_db"]["max"]
        gr_b_max = buses["par_b"]["gain_reduction_db"]["max"]
        self.assertAlmostEqual(gr_a_max, 4.0, delta=0.3)
        self.assertAlmostEqual(gr_b_max, 6.0, delta=0.3)
        self.assertAlmostEqual(secs["sec_parallel"]["gain_reduction_db"]["max"], gr_b_max, delta=0.1)
        self.assertAlmostEqual(
            secs["sec_parallel"]["gain_reduction_db"]["mean"],
            buses["par_b"]["gain_reduction_db"]["mean"],
            delta=0.15,
        )

        # 4. Mixed topology: parallel mix_a (~4 dB) and mix_b (~6 dB) -> shared_master compressor -> max(gr_a, gr_b) + gr_master
        mix_a_max = buses["mix_a"]["gain_reduction_db"]["max"]
        mix_b_max = buses["mix_b"]["gain_reduction_db"]["max"]
        master_max = buses["shared_master"]["gain_reduction_db"]["max"]
        self.assertAlmostEqual(mix_a_max, 4.0, delta=0.3)
        self.assertAlmostEqual(mix_b_max, 6.0, delta=0.3)
        self.assertGreater(master_max, 3.5)
        expected_mixed_max = max(mix_a_max, mix_b_max) + master_max
        self.assertAlmostEqual(secs["sec_mixed"]["gain_reduction_db"]["max"], expected_mixed_max, delta=0.2)
        # Overall track max is max across sections (sec_3stage_bus ~12 dB or sec_mixed)
        self.assertAlmostEqual(
            tr["gain_reduction_db"]["max"],
            max(s["gain_reduction_db"]["max"] for s in tr["sections"]),
            delta=0.05,
        )


if __name__ == "__main__":
    unittest.main()
