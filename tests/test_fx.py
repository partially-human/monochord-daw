"""Unit tests for native DSP effects and the with fx(...) DSL context manager."""

import math
import os
import tempfile
import unittest
import wave

from monochord.backend.base import FXNode, NoteEvent, SampleEvent
from monochord.backend.native.engine import NativeSynthBackend
from monochord.backend.native.fx import (
    BitcrusherFX,
    ConvolveFX,
    DistortionFX,
    EchoFX,
    FilterFX,
    FlangerFX,
    LevelFX,
    PanFX,
    ReverbFX,
    SidechainFX,
    SlicerFX,
    canonical_fx,
    create_fx_processor,
)
import numpy as np
from monochord.dsl.api import (
    Session,
    fx,
    in_thread,
    play,
    run_track,
    sample,
    set_fx,
    set_session,
    sleep,
    use_bpm,
    use_synth,
)

SR = 44100


class TestFXAliases(unittest.TestCase):

    def test_canonical_fx_aliases(self):
        cases = {
            "echo": "echo",
            "delay": "echo",
            ":echo": "echo",
            ":delay": "echo",
            "reverb": "reverb",
            "gverb": "reverb",
            "reverberation": "reverb",
            ":reverb": "reverb",
            "distort": "distortion",
            "distortion": "distortion",
            "overdrive": "distortion",
            "fuzz": "distortion",
            ":distortion": "distortion",
            "crush": "bitcrusher",
            "bitcrusher": "bitcrusher",
            "bit_crusher": "bitcrusher",
            ":bitcrusher": "bitcrusher",
            "flange": "flanger",
            "flanger": "flanger",
            "chorus": "flanger",
            ":flanger": "flanger",
            "lpf": "lpf",
            "lowpass": "lpf",
            "low_pass": "lpf",
            "hpf": "hpf",
            "highpass": "hpf",
            "high_pass": "hpf",
            "bpf": "bpf",
            "bandpass": "bpf",
            "band_pass": "bpf",
            "pan": "pan",
            "panner": "pan",
            "level": "level",
            "amp": "level",
            "gain": "level",
            "slicer": "slicer",
            "slice": "slicer",
            "wobble": "slicer",
            "gate": "slicer",
            "convolve": "convolve",
            "convolution": "convolve",
            "ir": "convolve",
            ":convolve": "convolve",
        }
        for alias, expected in cases.items():
            self.assertEqual(canonical_fx(alias), expected)
            self.assertEqual(canonical_fx(alias.upper()), expected)

    def test_unknown_fx_raises(self):
        with self.assertRaises(ValueError):
            canonical_fx("autotune")
        with self.assertRaises(ValueError):
            canonical_fx("vocoder")


class TestFXProcessors(unittest.TestCase):

    def test_echo_processor(self):
        proc = EchoFX(SR, phase=0.01, decay=0.05, mix=0.5)  # 441 samples delay
        self.assertAlmostEqual(proc.tail_seconds, 0.05)
        # Impulse input
        n = 1000
        in_l = [1.0] + [0.0] * (n - 1)
        in_r = [1.0] + [0.0] * (n - 1)
        out_l, out_r = proc.process(in_l, in_r, n)
        self.assertEqual(len(out_l), n)
        self.assertAlmostEqual(out_l[0], 0.5)  # dry mix
        # After 441 samples, first reflection should appear
        delay_f = proc.delay_frames
        self.assertGreater(out_l[delay_f], 0.1)

    def test_reverb_processor(self):
        proc = ReverbFX(SR, room=0.7, damp=0.3, mix=0.5)
        self.assertGreater(proc.tail_seconds, 0.5)
        n = 5000
        in_l = [1.0] + [0.0] * (n - 1)
        in_r = [1.0] + [0.0] * (n - 1)
        out_l, out_r = proc.process(in_l, in_r, n)
        self.assertEqual(len(out_l), n)
        # Reverb produces diffusion over time
        tail_sum = sum(abs(x) for x in out_l[1000:])
        self.assertGreater(tail_sum, 0.1)
        # Stereo decorrelation check: left and right channels should differ
        self.assertFalse(np.array_equal(out_l[2000:], out_r[2000:]))

    def test_reverb_tail_derived_from_feedback(self):
        proc_max = ReverbFX(SR, room=1.0)
        self.assertAlmostEqual(proc_max.feedback, 0.98)
        max_delay = max(proc_max.comb_lens_r) / SR
        expected_tail = -3.0 * max_delay / math.log10(proc_max.feedback)
        self.assertAlmostEqual(proc_max.tail_seconds, expected_tail, places=4)
        self.assertGreater(proc_max.tail_seconds, 12.0)

        proc_min = ReverbFX(SR, room=0.0)
        self.assertAlmostEqual(proc_min.feedback, 0.70)
        min_expected_tail = -3.0 * max_delay / math.log10(proc_min.feedback)
        self.assertAlmostEqual(proc_min.tail_seconds, min_expected_tail, places=4)
        self.assertGreater(proc_min.tail_seconds, 0.5)

    def test_distortion_processor(self):
        proc = DistortionFX(SR, drive=0.9, mix=1.0)
        n = 100
        # High amplitude sine wave
        in_l = [2.0 * math.sin(2 * math.pi * i / 20) for i in range(n)]
        in_r = list(in_l)
        out_l, out_r = proc.process(in_l, in_r, n)
        # Output should be smoothly saturated and peak limited <= 1.05
        max_val = max(abs(x) for x in out_l)
        self.assertLessEqual(max_val, 1.05)

    def test_distortion_makeup_gain_rms_and_headroom(self):
        n = 4410
        sine_03 = [0.3 * math.sin(2 * math.pi * 440 * i / SR) for i in range(n)]
        dry_rms_03 = math.sqrt(sum(x * x for x in sine_03) / n)

        for d in (0.0, 0.1, 0.3, 0.5, 0.8, 0.95, 0.99):
            proc = DistortionFX(SR, distort=d, mix=1.0)
            out_l, _ = proc.process(sine_03, sine_03, n)
            wet_rms = math.sqrt(sum(x * x for x in out_l) / n)
            diff_db = abs(20.0 * math.log10(wet_rms / dry_rms_03))
            self.assertLessEqual(
                diff_db,
                3.0,
                f"distort={d} changed amp=0.3 sine RMS by {diff_db:.2f} dB (> 3 dB)",
            )

        # Quiet signal (amp=0.1) into heavy distortion (distort=0.8) must not jump to full scale
        sine_01 = [0.1 * math.sin(2 * math.pi * 440 * i / SR) for i in range(n)]
        proc_08 = DistortionFX(SR, distort=0.8, mix=1.0)
        out_01_l, _ = proc_08.process(sine_01, sine_01, n)
        peak_01 = max(abs(x) for x in out_01_l)
        self.assertLess(peak_01, 0.35, f"amp=0.1 into distort=0.8 peaked at {peak_01:.3f}")

        # End-to-end through NativeSynthBackend / fx("distortion")
        def render_rms_and_peak(amp_val, distort_val=None):
            b = NativeSynthBackend()
            fx_id = None
            if distort_val is not None:
                fx_id = "dist_test"
                b.register_fx(FXNode(fx_id=fx_id, name="distortion", start_time=0.0, params={"distort": distort_val}))
            b.schedule_note(NoteEvent("sine", 440.0, 0.0, amp=amp_val, attack=0.005, sustain=0.2, release=0.005, fx_id=fx_id))
            if fx_id is not None:
                b.end_fx(fx_id, 0.25)
            pcm = b.render_pcm()
            samples = [
                int.from_bytes(pcm[i : i + 2], "little", signed=True) / 32767.0
                for i in range(0, len(pcm), 2)
            ]
            rms = math.sqrt(sum(x * x for x in samples) / len(samples))
            return rms, b.pre_limiter_peak

        dry_note_rms, _ = render_rms_and_peak(0.3, None)
        for d in (0.1, 0.3, 0.5, 0.8, 0.95):
            wet_note_rms, _ = render_rms_and_peak(0.3, d)
            diff_db = abs(20.0 * math.log10(wet_note_rms / dry_note_rms))
            self.assertLessEqual(
                diff_db,
                3.0,
                f"Engine fx('distortion', distort={d}) changed amp=0.3 sine RMS by {diff_db:.2f} dB",
            )

        _, quiet_peak = render_rms_and_peak(0.1, 0.8)
        self.assertLess(quiet_peak, 0.35, f"Engine amp=0.1 into distort=0.8 pre_limiter_peak={quiet_peak:.3f}")

    def test_bitcrusher_processor(self):
        proc = BitcrusherFX(SR, bits=4.0, sample_rate_div=4.0, mix=1.0)
        n = 64
        # Ramp from -1 to 1
        in_l = [-1.0 + 2.0 * i / n for i in range(n)]
        in_r = list(in_l)
        out_l, out_r = proc.process(in_l, in_r, n)
        # Unique quantized levels should be <= 16 (4 bits)
        unique_levels = len(set(round(x, 4) for x in out_l))
        self.assertLessEqual(unique_levels, 16)
        # Sample rate division: consecutive 4 samples should be identical
        self.assertEqual(out_l[0], out_l[1])
        self.assertEqual(out_l[1], out_l[2])
        self.assertEqual(out_l[2], out_l[3])

    def test_bitcrusher_sample_rate_param(self):
        from monochord.api_spec import build_api_spec

        proc = create_fx_processor("bitcrusher", 44100, bits=8, sample_rate=5000)
        self.assertEqual(proc.target_sr, 5000.0)
        self.assertEqual(proc.step, round(44100 / 5000))

        # Legacy aliases remain accepted at runtime on BitcrusherFX, but are hidden from monochord api
        bc_spec = build_api_spec(name="bitcrusher")
        bc_param_names = [p["name"] for p in bc_spec["params"]]
        self.assertEqual(bc_param_names, ["bits", "sample_rate", "mix", "amp"])
        self.assertNotIn("sample_rate_target", bc_param_names)
        self.assertNotIn("sample_rate_in", bc_param_names)
        self.assertEqual(BitcrusherFX(44100, sample_rate_target=8000).target_sr, 8000.0)
        self.assertEqual(BitcrusherFX(44100, sample_rate_in=6000).target_sr, 6000.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = os.path.join(tmpdir, "crush.wav")
            with run_track(wav_path, play_after=False):
                with fx("bitcrusher", bits=4, sample_rate=4000):
                    play("C4", release=0.1)
                sleep(0.1)
            self.assertTrue(os.path.exists(wav_path))

    def test_flanger_processor(self):
        proc = FlangerFX(SR, phase=0.1, depth=0.002, feedback=0.4, mix=0.5)
        n = 2000
        in_l = [math.sin(2 * math.pi * 440 * i / SR) for i in range(n)]
        in_r = list(in_l)
        out_l, out_r = proc.process(in_l, in_r, n)
        self.assertEqual(len(out_l), n)
        # Flanger applies modulation
        self.assertGreater(max(abs(x) for x in out_l), 0.1)

    def test_filter_processor(self):
        # LPF
        lpf = FilterFX(SR, mode="lpf", cutoff=500.0, res=0.3, mix=1.0)
        # 50 Hz vs 5000 Hz
        n = 4410
        low_tone = [math.sin(2 * math.pi * 50 * i / SR) for i in range(n)]
        high_tone = [math.sin(2 * math.pi * 5000 * i / SR) for i in range(n)]
        out_low, _ = lpf.process(low_tone, low_tone, n)
        lpf.reset()
        out_high, _ = lpf.process(high_tone, high_tone, n)
        # Low tone passes through with high energy, high tone is attenuated
        low_energy = sum(x * x for x in out_low[1000:])
        high_energy = sum(x * x for x in out_high[1000:])
        self.assertGreater(low_energy, high_energy * 10)

        # HPF
        hpf = FilterFX(SR, mode="hpf", cutoff=2000.0, res=0.0, mix=1.0)
        out_low_hpf, _ = hpf.process(low_tone, low_tone, n)
        hpf.reset()
        out_high_hpf, _ = hpf.process(high_tone, high_tone, n)
        low_energy_hpf = sum(x * x for x in out_low_hpf[1000:])
        high_energy_hpf = sum(x * x for x in out_high_hpf[1000:])
        self.assertGreater(high_energy_hpf, low_energy_hpf * 10)

        # Cutoff note conversion: "C4" should convert to ~261.6 Hz without error
        lpf_note = FilterFX(SR, mode="lpf", cutoff="C4")
        self.assertAlmostEqual(lpf_note.cutoff_hz, 261.6255653, places=2)

    def test_filter_stability_high_cutoff(self):
        import random
        random.seed(42)
        n = 44100
        noise = [random.uniform(-1, 1) for _ in range(n)]
        lpf = FilterFX(SR, mode="lpf", cutoff=130)
        out_l, out_r = lpf.process(noise, noise, n)
        self.assertTrue(all(math.isfinite(x) for x in out_l))
        self.assertTrue(all(math.isfinite(x) for x in out_r))
        self.assertLess(max(abs(x) for x in out_l), 10.0)

        hpf = FilterFX(SR, mode="hpf", cutoff=125)
        out_l, out_r = hpf.process(noise, noise, n)
        self.assertTrue(all(math.isfinite(x) for x in out_l))
        self.assertTrue(all(math.isfinite(x) for x in out_r))
        self.assertLess(max(abs(x) for x in out_l), 10.0)

    def test_pan_processor(self):
        # Hard left
        pan_left = PanFX(SR, pan=-1.0)
        out_l, out_r = pan_left.process([1.0, 1.0], [1.0, 1.0], 2)
        self.assertAlmostEqual(out_l[0], math.sqrt(2.0), places=4)
        self.assertAlmostEqual(out_r[0], 0.0, places=4)

        # Hard right
        pan_right = PanFX(SR, pan=1.0)
        out_l, out_r = pan_right.process([1.0, 1.0], [1.0, 1.0], 2)
        self.assertAlmostEqual(out_l[0], 0.0, places=4)
        self.assertAlmostEqual(out_r[0], math.sqrt(2.0), places=4)

        # Center
        pan_mid = PanFX(SR, pan=0.0)
        out_l, out_r = pan_mid.process([1.0, 1.0], [1.0, 1.0], 2)
        self.assertAlmostEqual(out_l[0], 1.0, places=4)
        self.assertAlmostEqual(out_r[0], 1.0, places=4)

    def test_level_processor(self):
        proc = LevelFX(SR, amp=0.25)
        out_l, out_r = proc.process([1.0, -0.8], [0.5, 0.0], 2)
        self.assertAlmostEqual(out_l[0], 0.25)
        self.assertAlmostEqual(out_l[1], -0.2)
        self.assertAlmostEqual(out_r[0], 0.125)
        self.assertAlmostEqual(out_r[1], 0.0)

    def test_slicer_processor(self):
        # Square wave gate with 50% pulse width
        n = 400
        proc = SlicerFX(SR, phase=n / SR, pulse_width=0.5, wave=0, mix=1.0)
        in_buf = [1.0] * n
        out_l, _ = proc.process(in_buf, in_buf, n)
        # First half should be open (1.0), second half closed (0.0)
        first_half = out_l[: n // 2]
        second_half = out_l[n // 2 :]
        self.assertTrue(all(x == 1.0 for x in first_half))
        self.assertTrue(all(x == 0.0 for x in second_half))

    def test_convolve_processor(self):
        import struct

        # Missing or empty ir raises ValueError; nonexistent file raises FileNotFoundError
        with self.assertRaises(ValueError):
            ConvolveFX(SR, ir="")
        with self.assertRaises(ValueError):
            ConvolveFX(SR, ir=None)
        with self.assertRaises(FileNotFoundError):
            ConvolveFX(SR, ir="nonexistent_ir_file_12345.wav")

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Delayed unit impulse IR at sample 100 (mono WAV, plus trailing silence that gets trimmed)
            ir_delay_path = os.path.join(tmpdir, "delay_ir.wav")
            delay_samples = 100
            ir_frames = [0] * delay_samples + [32767] + [0] * 50
            with wave.open(ir_delay_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SR)
                wf.writeframes(struct.pack(f"<{len(ir_frames)}h", *ir_frames))

            proc = ConvolveFX(SR, ir=ir_delay_path, mix=1.0)
            # Trailing silence trimmed to 101 samples
            self.assertEqual(proc._ir_len, delay_samples + 1)
            self.assertAlmostEqual(proc.tail_seconds, (delay_samples + 1) / SR, places=6)

            n = 300
            in_l = [1.0] + [0.0] * (n - 1)
            in_r = [1.0] + [0.0] * (n - 1)
            out_l, out_r = proc.process(in_l, in_r, n)
            self.assertAlmostEqual(float(out_l[0]), 0.0, places=6)
            self.assertAlmostEqual(float(out_l[delay_samples]), 1.0, places=5)
            self.assertAlmostEqual(float(out_r[delay_samples]), 1.0, places=5)

            # 2. Stereo IR with different L/R impulse positions (50 vs 120) + 50% dry/wet mix
            ir_stereo_path = os.path.join(tmpdir, "stereo_ir.wav")
            stereo_len = 150
            stereo_pcm = []
            for i in range(stereo_len):
                l_val = 32767 if i == 50 else 0
                r_val = 32767 if i == 120 else 0
                stereo_pcm.extend((l_val, r_val))
            with wave.open(ir_stereo_path, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(SR)
                wf.writeframes(struct.pack(f"<{len(stereo_pcm)}h", *stereo_pcm))

            proc_st = ConvolveFX(SR, ir=ir_stereo_path, mix=0.5)
            out_st_l, out_st_r = proc_st.process(in_l, in_r, n)
            self.assertAlmostEqual(float(out_st_l[0]), 0.5, places=5)
            self.assertAlmostEqual(float(out_st_r[0]), 0.5, places=5)
            self.assertAlmostEqual(float(out_st_l[50]), 0.5, places=5)
            self.assertAlmostEqual(float(out_st_l[120]), 0.0, places=5)
            self.assertAlmostEqual(float(out_st_r[50]), 0.0, places=5)
            self.assertAlmostEqual(float(out_st_r[120]), 0.5, places=5)

            # 3. Resampling from 22050 Hz IR to 44100 Hz engine sample rate
            ir_22k_path = os.path.join(tmpdir, "ir_22k.wav")
            ir_22k_frames = [int(32767 * math.exp(-i / 200.0)) for i in range(500)]
            with wave.open(ir_22k_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(22050)
                wf.writeframes(struct.pack(f"<{len(ir_22k_frames)}h", *ir_22k_frames))

            proc_22k = ConvolveFX(SR, ir=ir_22k_path, mix=1.0)
            self.assertGreater(proc_22k._ir_len, 900)  # ~1000 samples after 2x upsampling
            # Unit L2 energy check
            energy_l = sum(x * x for x in proc_22k.ir_l)
            self.assertAlmostEqual(energy_l, 1.0, places=4)


class TestFXDSL(unittest.TestCase):

    def test_dsl_with_fx_rendering(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = os.path.join(tmpdir, "fx_test.wav")
            with run_track(wav_path, play_after=False):
                use_bpm(120)
                use_synth("beep")
                with fx("echo", phase=0.25, decay=0.5, mix=0.5):
                    play(60, release=0.1)
                sleep(0.5)

            self.assertTrue(os.path.exists(wav_path))
            with wave.open(wav_path, "rb") as wf:
                self.assertEqual(wf.getnchannels(), 2)
                self.assertEqual(wf.getframerate(), SR)
                frames = wf.readframes(wf.getnframes())
                self.assertGreater(len(frames), SR // 2)

    def test_dsl_nested_fx(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = os.path.join(tmpdir, "nested_fx.wav")
            with run_track(wav_path, play_after=False):
                use_bpm(120)
                with fx("reverb", room=0.8):
                    with fx("distortion", distort=0.5):
                        play("C4", release=0.2)
                sleep(0.3)

            self.assertTrue(os.path.exists(wav_path))
            with wave.open(wav_path, "rb") as wf:
                self.assertGreater(wf.getnframes(), 0)



    def test_dsl_fx_decorator(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = os.path.join(tmpdir, "decorator_fx.wav")

            @fx("bitcrusher", bits=4)
            def riff():
                play("G4", release=0.2)

            with run_track(wav_path, play_after=False):
                riff()
                sleep(0.2)
            self.assertTrue(os.path.exists(wav_path))

    def test_dsl_fx_with_sample(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = os.path.join(tmpdir, "sample_fx.wav")
            with run_track(wav_path, play_after=False):
                with fx("distortion", distort=0.6):
                    sample("kick")
                sleep(0.2)
            self.assertTrue(os.path.exists(wav_path))

    def test_dsl_bpm_scaling_for_phase_and_decay(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = os.path.join(tmpdir, "dummy.wav")
            with run_track(wav_path, play_after=False):
                use_bpm(120)  # 1 beat = 0.5 seconds
                with fx("echo", phase=0.5, decay=2.0) as echo_ctx:
                    node = echo_ctx._node
                    self.assertIsNotNone(node)
                    self.assertAlmostEqual(node.params["phase"], 0.25)  # 0.5 * 0.5s = 0.25s
                    self.assertAlmostEqual(node.params["decay"], 1.0)  # 2.0 * 0.5s = 1.0s

    def test_dsl_in_thread_fx_inheritance(self):
        backend = NativeSynthBackend()
        session = Session(backend=backend)
        prev = set_session(session)
        try:
            with fx("echo", phase=0.25) as echo_ctx:
                @in_thread
                def worker():
                    play("C4", release=0.1)

            self.assertEqual(len(backend.events), 1)
            self.assertEqual(backend.events[0].fx_id, echo_ctx._node.fx_id)
        finally:
            set_session(prev)

    def test_dsl_set_fx_global(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = os.path.join(tmpdir, "global_fx.wav")
            with run_track(wav_path, play_after=False):
                set_fx("reverb", room=0.5)
                play("C4", release=0.1)
                sleep(0.2)
            self.assertTrue(os.path.exists(wav_path))

    def test_sidechain_type_annotations(self):
        import typing
        hints = typing.get_type_hints(SidechainFX.set_trigger_times)
        self.assertIn("times", hints)

    def test_dsl_sidechain_attack_release_converted_to_seconds(self):
        prev = Session()
        backend = NativeSynthBackend()
        session = Session(backend=backend)
        set_session(session)
        try:
            use_bpm(120)  # 1 beat = 0.5s

            with fx("sidechain", attack=0.1, release=0.4, phase=1.0) as sc:
                node = sc._node
                self.assertAlmostEqual(node.params["attack"], 0.05)
                self.assertAlmostEqual(node.params["release"], 0.2)
                self.assertAlmostEqual(node.params["phase"], 0.5)

            with fx("sidechain", attack=0.2, release=0.6, phase=2.0) as sc2:
                node2 = sc2._node
                self.assertAlmostEqual(node2.params["attack"], 0.1)
                self.assertAlmostEqual(node2.params["release"], 0.3)
                self.assertAlmostEqual(node2.params["phase"], 1.0)

            set_fx("sidechain", attack=0.4, release=0.8, phase=1.5)
            global_node = backend._fx_nodes["global_sidechain"]
            self.assertAlmostEqual(global_node.params["attack"], 0.2)
            self.assertAlmostEqual(global_node.params["release"], 0.4)
            self.assertAlmostEqual(global_node.params["phase"], 0.75)
        finally:
            set_session(prev)

    def test_dsl_convolve_three_contexts(self):
        import struct
        from monochord import tempo_map
        from monochord import bus

        with tempfile.TemporaryDirectory() as tmpdir:
            ir_path = os.path.join(tmpdir, "hall_ir.wav")
            # Short synthetic hall IR (0.15s exponentially decaying stereo reflections)
            ir_len = int(0.15 * SR)
            pcm_vals = []
            for i in range(ir_len):
                env = math.exp(-i / (0.04 * SR))
                l_v = int(28000 * env * math.sin(i * 0.37))
                r_v = int(28000 * env * math.cos(i * 0.41))
                pcm_vals.extend((l_v, r_v))
            with wave.open(ir_path, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(SR)
                wf.writeframes(struct.pack(f"<{len(pcm_vals)}h", *pcm_vals))

            wav_path = os.path.join(tmpdir, "convolve_three.wav")
            with run_track(wav_path, play_after=False) as session:
                use_bpm(120)
                # 1) At track start
                with fx("convolve", ir=ir_path, mix=0.4) as c1:
                    play("C4", sustain=0.1, release=0.05, amp=0.5)
                    sleep(0.5)
                self.assertAlmostEqual(c1._node.params["mix"], 0.4)

                # 2) Inside a tempo_map entered mid-piece
                with tempo_map([(0, 90), (2, 120)]):
                    with fx("convolve", ir=ir_path, mix=0.5) as c2:
                        play("E4", sustain=0.1, release=0.05, amp=0.5)
                        sleep(0.5)
                self.assertAlmostEqual(c2._node.params["mix"], 0.5)

                # 3) Inside a shared send bus(fx=fx("convolve", ir=...))
                with bus("hall", fx=fx("convolve", ir=ir_path), send=0.35) as b_ctx:
                    play("G4", sustain=0.1, release=0.05, amp=0.5)
                    sleep(0.5)

            # Verify send bus defaulted convolve mix to 1.0 (100% wet on the auxiliary bus)
            bus_fx_nodes = [
                n for n in session.backend._fx_nodes.values()
                if n.name == "convolve" and n.fx_id not in (c1._node.fx_id, c2._node.fx_id)
            ]
            self.assertEqual(len(bus_fx_nodes), 1)
            self.assertAlmostEqual(bus_fx_nodes[0].params["mix"], 1.0)

            self.assertTrue(os.path.exists(wav_path))
            with wave.open(wav_path, "rb") as wf:
                self.assertGreater(wf.getnframes(), int(0.9 * SR))

    def test_default_beat_params_resolved_with_bpm(self):
        """Default beat-based FX parameters (`flanger`, `sidechain`, `slicer`, `echo`) resolve in beats at the active BPM."""
        prev = Session()
        backend = NativeSynthBackend()
        session = Session(backend=backend)
        set_session(session)
        try:
            use_bpm(240)  # 1 beat = 0.25s
            with fx("flanger") as fl:
                self.assertAlmostEqual(fl._node.params["phase"], 0.25, places=6)
                self.assertAlmostEqual(fl._node.params["_phase_beats"], 1.0, places=6)
            with fx("slicer") as sl:
                self.assertAlmostEqual(sl._node.params["phase"], 0.125, places=6)
                self.assertAlmostEqual(sl._node.params["_phase_beats"], 0.5, places=6)
            with fx("sidechain") as sc:
                self.assertAlmostEqual(sc._node.params["phase"], 0.125, places=6)
                self.assertAlmostEqual(sc._node.params["attack"], 0.005 * 0.25, places=6)
                self.assertAlmostEqual(sc._node.params["release"], 0.18 * 0.25, places=6)
            with fx("echo") as ec:
                self.assertAlmostEqual(ec._node.params["phase"], 0.25 * 0.25, places=6)
                self.assertAlmostEqual(ec._node.params["decay"], 2.0 * 0.25, places=6)

            set_fx("flanger")
            self.assertAlmostEqual(backend._fx_nodes["global_flanger"].params["phase"], 0.25, places=6)
            set_fx("sidechain")
            self.assertAlmostEqual(backend._fx_nodes["global_sidechain"].params["phase"], 0.125, places=6)
        finally:
            set_session(prev)

    def test_priority6_echo_follows_tempo_map_repro(self):
        """Priority 6 repro: inside `tempo_map([(0, 60), (8, 240)])`, `fx('echo', phase=1)` opened at beat 0 repeats at beat 7 (~0.27s), matching opening at beat 6 and `bus(fx=...)`."""
        from monochord import tempo_map
        from monochord import bus

        def _measure_echo_repeat(open_at_beat: int, mode: str) -> Tuple[float, float]:
            prev = Session()
            s = Session()
            set_session(s)
            try:
                if mode == "mid_piece":
                    use_bpm(120)
                    with fx("echo", phase=1, decay=2):
                        sleep(2)
                        with tempo_map([(0, 60), (8, 240)]):
                            sleep(6)
                            play(84, synth="sine", attack=0.001, sustain=0.01, release=0.005, amp=0.8)
                            sleep(1.5)
                    b_hit = 8.0
                else:
                    with tempo_map([(0, 60), (8, 240)]):
                        if mode == "bus":
                            with bus("dly", fx=fx("echo", phase=1, decay=2)):
                                sleep(6)
                                play(84, synth="sine", attack=0.001, sustain=0.01, release=0.005, amp=0.8)
                                sleep(1.5)
                        elif open_at_beat == 0:
                            with fx("echo", phase=1, decay=2):
                                sleep(6)
                                play(84, synth="sine", attack=0.001, sustain=0.01, release=0.005, amp=0.8)
                                sleep(1.5)
                        else:
                            sleep(6)
                            with fx("echo", phase=1, decay=2):
                                play(84, synth="sine", attack=0.001, sustain=0.01, release=0.005, amp=0.8)
                                sleep(1.5)
                    b_hit = 6.0

                pcm = np.frombuffer(s.backend.render_pcm(), dtype="<i2").reshape(-1, 2)[:, 0].astype(np.float64)
                sr = s.backend.sample_rate
                t_hit = s.clock.resolve_beat_to_seconds(b_hit)
                t_next = s.clock.resolve_beat_to_seconds(b_hit + 1.0)
                env = np.convolve(np.abs(pcm), np.ones(128) / 128.0, mode="same")
                i_dry = int(t_hit * sr) + int(np.argmax(env[int(t_hit * sr) : int((t_hit + 0.05) * sr)]))
                i_tap_lo = int((t_hit + 0.10) * sr)
                i_tap_hi = int((t_hit + 1.15) * sr)
                i_tap = i_tap_lo + int(np.argmax(env[i_tap_lo:i_tap_hi]))
                return (i_tap - i_dry) / float(sr), t_next - t_hit
            finally:
                set_session(prev)

        dt_b0, exp_b0 = _measure_echo_repeat(0, "fx")
        dt_b6, exp_b6 = _measure_echo_repeat(6, "fx")
        dt_bus, exp_bus = _measure_echo_repeat(0, "bus")
        dt_mid, exp_mid = _measure_echo_repeat(0, "mid_piece")

        for dt, exp in ((dt_b0, exp_b0), (dt_b6, exp_b6), (dt_bus, exp_bus), (dt_mid, exp_mid)):
            self.assertAlmostEqual(dt, exp, delta=0.012)
            self.assertLess(dt, 0.32)
        self.assertAlmostEqual(dt_b0, dt_b6, delta=0.005)
        self.assertAlmostEqual(dt_b0, dt_bus, delta=0.005)

    def test_time_based_fx_three_places(self):
        """Three-place test (at start with use_bpm, inside a mid-piece tempo_map, inside bus(fx=...)) for slicer, flanger, sidechain, and lpf sweep."""
        from monochord import tempo_map
        from monochord import bus

        # 1. Slicer: verify gating period follows tempo at start, in mid-piece tempo_map, and on bus
        def _slicer_gate_ratio_at_beat(context_mode: str) -> Tuple[float, float]:
            prev = Session()
            s = Session()
            set_session(s)
            try:
                use_bpm(60)  # 1 beat = 1.0s
                if context_mode == "start":
                    use_bpm(240)  # 1 beat = 0.25s -> phase=1 beat is open [0..0.125s], closed [0.125..0.25s]
                    with fx("slicer", phase=1.0, wave="square", pulse_width=0.5, mix=1.0):
                        play(69, synth="sine", attack=0.001, sustain=1.0, release=0.001, amp=0.8)
                        sleep(1.0)
                    t_open = 0.06
                    t_closed = 0.19
                elif context_mode == "mid_tempo_map":
                    with fx("slicer", phase=1.0, wave="square", pulse_width=0.5, mix=1.0):
                        sleep(1.0)  # 1 beat at 60 BPM (1.0s)
                        with tempo_map([(0, 240), (4, 240)], curve="step"):
                            play(69, synth="sine", attack=0.001, sustain=1.0, release=0.001, amp=0.8)
                            sleep(1.0)
                    # Beat 1..2 is at 240 BPM (t=1.0s..1.25s): open [1.0..1.125s], closed [1.125..1.25s]
                    t_open = 1.06
                    t_closed = 1.19
                else:  # bus
                    with bus("sl_bus", fx=fx("slicer", phase=1.0, wave="square", pulse_width=0.5, mix=1.0)):
                        sleep(1.0)
                        with tempo_map([(0, 240), (4, 240)], curve="step"):
                            play(69, synth="sine", attack=0.001, sustain=1.0, release=0.001, amp=0.8)
                            sleep(1.0)
                    t_open = 1.06
                    t_closed = 1.19

                pcm = np.frombuffer(s.backend.render_pcm(), dtype="<i2").reshape(-1, 2)[:, 0].astype(np.float64)
                sr = s.backend.sample_rate
                w = int(0.03 * sr)
                rms_open = float(np.sqrt(np.mean(pcm[int(t_open * sr) : int(t_open * sr) + w] ** 2)))
                rms_closed = float(np.sqrt(np.mean(pcm[int(t_closed * sr) : int(t_closed * sr) + w] ** 2)))
                return rms_open, rms_closed
            finally:
                set_session(prev)

        for mode in ("start", "mid_tempo_map", "bus"):
            with self.subTest(fx="slicer", mode=mode):
                ro, rc = _slicer_gate_ratio_at_beat(mode)
                self.assertGreater(ro, 1000.0)
                self.assertLess(rc, 1e-3)

        # 2. Sidechain (periodic LFO): verify ducking period follows tempo in all 3 places
        def _sidechain_duck_at_beat(context_mode: str) -> Tuple[float, float]:
            prev = Session()
            s = Session()
            set_session(s)
            try:
                use_bpm(60)
                sc_kw = dict(phase=1.0, attack=0.05, release=0.35, duck_db=-24.0, curve="linear")
                if context_mode == "start":
                    use_bpm(240)  # 1 beat = 0.25s
                    with fx("sidechain", **sc_kw):
                        play(69, synth="sine", attack=0.001, sustain=1.0, release=0.001, amp=0.8)
                        sleep(1.0)
                    t_ducked = 0.06 * 0.25
                    t_recovered = 0.70 * 0.25
                elif context_mode == "mid_tempo_map":
                    with fx("sidechain", **sc_kw):
                        sleep(1.0)
                        with tempo_map([(0, 240), (4, 240)], curve="step"):
                            play(69, synth="sine", attack=0.001, sustain=1.0, release=0.001, amp=0.8)
                            sleep(1.0)
                    t_ducked = 1.0 + 0.06 * 0.25
                    t_recovered = 1.0 + 0.70 * 0.25
                else:
                    with bus("sc_bus", fx=fx("sidechain", **sc_kw)):
                        sleep(1.0)
                        with tempo_map([(0, 240), (4, 240)], curve="step"):
                            play(69, synth="sine", attack=0.001, sustain=1.0, release=0.001, amp=0.8)
                            sleep(1.0)
                    t_ducked = 1.0 + 0.06 * 0.25
                    t_recovered = 1.0 + 0.70 * 0.25

                pcm = np.frombuffer(s.backend.render_pcm(), dtype="<i2").reshape(-1, 2)[:, 0].astype(np.float64)
                sr = s.backend.sample_rate
                w = int(0.015 * sr)
                rms_duck = float(np.sqrt(np.mean(pcm[int(t_ducked * sr) : int(t_ducked * sr) + w] ** 2)))
                rms_rec = float(np.sqrt(np.mean(pcm[int(t_recovered * sr) : int(t_recovered * sr) + w] ** 2)))
                return rms_duck, rms_rec
            finally:
                set_session(prev)

        for mode in ("start", "mid_tempo_map", "bus"):
            with self.subTest(fx="sidechain", mode=mode):
                rd, rr = _sidechain_duck_at_beat(mode)
                self.assertGreater(rr, rd * 4.0)

        # 3. Flanger & LPF sweep: verify mid-piece tempo_map and bus match direct tempo_map
        for fx_spec in (
            ("flanger", dict(phase=0.5, depth=0.004, delay=0.002, decay=0.5, mix=0.7)),
            ("lpf", dict(cutoff="250hz", cutoff_end="4500hz", res=0.3)),
        ):
            fx_name, fx_kw = fx_spec
            outputs = []
            for mode in ("direct", "bus"):
                prev = Session()
                s = Session()
                set_session(s)
                try:
                    use_bpm(60)
                    ctx = bus("b_fx", fx=fx(fx_name, **fx_kw)) if mode == "bus" else fx(fx_name, **fx_kw)
                    with ctx:
                        sleep(1.0)
                        with tempo_map([(0, 120), (4, 240)]):
                            play(60, synth="saw", attack=0.005, sustain=2.0, release=0.05, amp=0.5)
                            sleep(2.0)
                    pcm = np.frombuffer(s.backend.render_pcm(), dtype="<i2").astype(np.float64)
                    outputs.append(pcm)
                finally:
                    set_session(prev)
            with self.subTest(fx=fx_name):
                self.assertEqual(len(outputs[0]), len(outputs[1]))
                self.assertLess(float(np.max(np.abs(outputs[0] - outputs[1]))), 2.0)

    def test_check_warns_when_fx_cannot_follow_tempo_span(self):
        """`monochord check` warns naming the FX and tempo span when echo phase exceeds explicit max_phase or follows_tempo is False."""
        from monochord.check import _check_fx_tempo_warnings, check_script

        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = os.path.join(tmpdir, "warn_echo_max_phase.py")
            with open(script_path, "w") as f:
                f.write(
                    "from monochord import *\n"
                    "with tempo_map([(0, 120), (8, 40)]):\n"
                    "    with fx('echo', phase=2, max_phase=1.5):\n"
                    "        play(60, sustain=1)\n"
                    "        sleep(8)\n"
                )
            report = check_script(script_path)
            warnings = report.get("warnings", [])
            self.assertTrue(
                any("fx('echo'" in w and "max_phase" in w and "40-120 BPM" in w for w in warnings),
                f"Expected echo max_phase tempo span warning, got {warnings!r}",
            )

            # Also verify warning when a processor has follows_tempo=False
            prev = Session()
            s = Session()
            set_session(prev)
            from monochord.backend.base import FXNode
            from monochord.core.clock import Clock
            from monochord.core.tempo import TempoMap

            clk = Clock(tempo_map=TempoMap([(0, 80), (4, 160)]))
            clk.advance_beats(4)
            node = FXNode(fx_id="custom_1", name="reverb", params={"_clock": clk}, start_time=0.0, line=12)
            node.end_time = clk.logical_seconds

            class _NonFollowingProc:
                follows_tempo = False

            class _DummyBackend:
                _fx_processors = {"custom_1": _NonFollowingProc()}

            w_list = _check_fx_tempo_warnings({"custom_1": node}, clk, _DummyBackend())
            self.assertEqual(len(w_list), 1)
            self.assertIn("fx('reverb')", w_list[0])
            self.assertIn("80-160 BPM", w_list[0])

    def test_priority_3_2_butterworth_24db_filter_response_and_res_docs(self):
        """Priority 3.2: slope=24 gives flat passband, -3.01 dB at cutoff, -24 dB/oct rolloff, ignores res with warning, and leaves slope=12 bit-identical."""
        from monochord.check import check_script
        from monochord.dsl.api import tempo_map
        from monochord.dsl.fx import _resolve_fx_params
        from monochord import bus
        from monochord.render import render_script

        def _steady_gain_db(proc: FilterFX, freq_hz: float, frames: int = 22050) -> float:
            proc.reset()
            t = np.arange(frames, dtype=np.float64) / SR
            x = np.sin(2.0 * math.pi * freq_hz * t)
            y, _ = proc.process(x, x, frames)
            half = frames // 2
            rms_in = float(np.sqrt(np.mean(x[half:] * x[half:])))
            rms_out = float(np.sqrt(np.mean(y[half:] * y[half:])))
            return 20.0 * math.log10(max(rms_out / rms_in, 1e-12))

        # 1. LPF slope=24 frequency response at cutoff=1000 Hz (and 500 Hz for unwarped 2-octave check)
        lpf24 = FilterFX(SR, mode="lpf", cutoff="1000hz", slope=24)
        for f_pass in (100.0, 250.0, 500.0):
            g_db = _steady_gain_db(lpf24, f_pass)
            self.assertAlmostEqual(g_db, 0.0, delta=0.05, msg=f"LPF passband {f_pass} Hz")
            self.assertLessEqual(g_db, 1e-4, "Butterworth passband must never peak above 0 dB")
        self.assertAlmostEqual(_steady_gain_db(lpf24, 1000.0), -3.0103, delta=0.05)
        self.assertAlmostEqual(_steady_gain_db(lpf24, 2000.0), -24.28, delta=0.25)

        lpf24_500 = FilterFX(SR, mode="lpf", cutoff="500hz", slope=24)
        self.assertAlmostEqual(_steady_gain_db(lpf24_500, 500.0), -3.0103, delta=0.05)
        self.assertAlmostEqual(_steady_gain_db(lpf24_500, 1000.0), -24.13, delta=0.2)
        self.assertAlmostEqual(_steady_gain_db(lpf24_500, 2000.0), -48.35, delta=0.35)

        # Contrast with slope=12, res=0 (Q = 1.0 -> +1.25 dB peak near cutoff / sqrt(2))
        lpf12 = FilterFX(SR, mode="lpf", cutoff="1000hz", res=0.0, slope=12)
        self.assertAlmostEqual(_steady_gain_db(lpf12, 707.1), 1.25, delta=0.1)

        # 2. HPF slope=24 frequency response at cutoff=1000 Hz and 2000 Hz
        hpf24 = FilterFX(SR, mode="hpf", cutoff="1000hz", slope=24)
        for f_pass in (2000.0, 4000.0, 10000.0):
            g_db = _steady_gain_db(hpf24, f_pass)
            self.assertAlmostEqual(g_db, 0.0, delta=0.05, msg=f"HPF passband {f_pass} Hz")
            self.assertLessEqual(g_db, 1e-4, "Butterworth passband must never peak above 0 dB")
        self.assertAlmostEqual(_steady_gain_db(hpf24, 1000.0), -3.0103, delta=0.05)
        self.assertAlmostEqual(_steady_gain_db(hpf24, 500.0), -24.14, delta=0.2)
        self.assertAlmostEqual(_steady_gain_db(hpf24, 250.0), -48.22, delta=0.25)

        hpf24_2k = FilterFX(SR, mode="hpf", cutoff="2000hz", slope=24)
        self.assertAlmostEqual(_steady_gain_db(hpf24_2k, 2000.0), -3.0103, delta=0.05)
        self.assertAlmostEqual(_steady_gain_db(hpf24_2k, 1000.0), -24.19, delta=0.25)
        self.assertAlmostEqual(_steady_gain_db(hpf24_2k, 500.0), -48.28, delta=0.3)

        hpf12 = FilterFX(SR, mode="hpf", cutoff="1000hz", res=0.0, slope=12)
        self.assertAlmostEqual(_steady_gain_db(hpf12, 1414.2), 1.25, delta=0.1)

        # 3. Default slope=12 renders bit-identically; mix/amp applied once; slope=24 ignores res
        rng = np.random.default_rng(7)
        sig_l = rng.uniform(-0.8, 0.8, 8192)
        sig_r = rng.uniform(-0.8, 0.8, 8192)
        for mode in ("lpf", "hpf", "bpf"):
            f_def = FilterFX(SR, mode=mode, cutoff="800hz", res=0.05, mix=0.7, amp=0.85)
            f_s12 = FilterFX(SR, mode=mode, cutoff="800hz", res=0.05, slope=12, mix=0.7, amp=0.85)
            d_l, d_r = f_def.process(sig_l, sig_r, 8192)
            s_l, s_r = f_s12.process(sig_l, sig_r, 8192)
            np.testing.assert_array_equal(d_l, s_l)
            np.testing.assert_array_equal(d_r, s_r)

        for mode in ("lpf", "hpf"):
            f_r0 = FilterFX(SR, mode=mode, cutoff="900hz", slope=24, res=0.0, mix=0.6, amp=0.75)
            f_r5 = FilterFX(SR, mode=mode, cutoff="900hz", slope=24, res=0.5, mix=0.6, amp=0.75)
            f_wet = FilterFX(SR, mode=mode, cutoff="900hz", slope=24, mix=1.0, amp=1.0)
            r0_l, r0_r = f_r0.process(sig_l, sig_r, 8192)
            r5_l, r5_r = f_r5.process(sig_l, sig_r, 8192)
            wet_l, _ = f_wet.process(sig_l, sig_r, 8192)
            np.testing.assert_array_equal(r0_l, r5_l)
            np.testing.assert_array_equal(r0_r, r5_r)
            # mix and amp applied once at cascade output (not squared across two stages)
            np.testing.assert_allclose(r0_l, (0.4 * sig_l + 0.6 * wet_l) * 0.75, rtol=0, atol=1e-15)

        # Stability across full range (10 Hz to 0.49 * SR), reset(), and two-stage _settled check
        for mode in ("lpf", "hpf"):
            for fc_hz in (10.0, 60.0, 1000.0, 10000.0, 0.49 * SR):
                st_proc = FilterFX(SR, mode=mode, cutoff=f"{fc_hz}hz", slope=24)
                ol, or_ = st_proc.process(sig_l, sig_r, 8192)
                self.assertTrue(np.all(np.isfinite(ol)) and np.all(np.isfinite(or_)))
                self.assertLess(float(np.max(np.abs(ol))), 1.5)

        settle_proc = FilterFX(SR, mode="lpf", cutoff="200hz", slope=24)
        settle_proc.s1_l = settle_proc.s2_l = 0.0
        settle_proc.s1_b_l = 0.25  # stage 1 zero, stage 2 still active -> must NOT fast-path to zero
        zeros = np.zeros(512, dtype=np.float64)
        tail_l, _ = settle_proc.process(zeros, zeros, 512)
        self.assertGreater(float(np.max(np.abs(tail_l))), 1e-4)
        zeros4k = np.zeros(4096, dtype=np.float64)
        for _ in range(20):
            settle_proc.process(zeros4k, zeros4k, 4096)
        self.assertTrue(settle_proc._settled)
        self.assertEqual(settle_proc.s1_b_l, 0.0)
        settle_proc.s2_b_r = 0.5
        settle_proc.reset()
        self.assertEqual(settle_proc.s2_b_r, 0.0)
        self.assertTrue(settle_proc._settled)

        # 4. Strict validation of invalid slope values (and bpf slope!=12) in FilterFX, check, and render
        for bad_slope in (18, 6, 48, -12, True, False, "24", 12.5, None, float("nan"), float("inf")):
            with self.subTest(bad_slope=bad_slope):
                with self.assertRaises(ValueError):
                    FilterFX(SR, mode="lpf", cutoff="500hz", slope=bad_slope)
                with self.assertRaises(ValueError):
                    _resolve_fx_params("hpf", {"cutoff": "500hz", "slope": bad_slope}, None, None)
        with self.assertRaises(ValueError) as bpf_ctx:
            FilterFX(SR, mode="bpf", cutoff="500hz", slope=24)
        self.assertIn("slope=12", str(bpf_ctx.exception))
        with self.assertRaises(ValueError):
            _resolve_fx_params("bpf", {"cutoff": "500hz", "slope": 24}, None, None)

        with tempfile.TemporaryDirectory() as tmpdir:
            for idx_bad, expr in enumerate([
                "with fx('lpf', cutoff='500hz', slope=18):\n    play(60)\n",
                "with fx('hpf', cutoff='500hz', slope=True):\n    play(60)\n",
                "with fx('lpf', cutoff='500hz', slope='24'):\n    play(60)\n",
                "with fx('bpf', cutoff='500hz', slope=24):\n    play(60)\n",
                "with fx('bandpass', cutoff='500hz', slope=24):\n    play(60)\n",
            ]):
                bad_path = os.path.join(tmpdir, f"bad_{idx_bad}.py")
                with open(bad_path, "w") as f:
                    f.write("from monochord import *\n" + expr)
                chk = check_script(bad_path)
                self.assertFalse(chk["ok"], f"Expected check failure for {expr!r}")
                self.assertTrue(chk["errors"])
                rnd = render_script(bad_path, output=os.path.join(tmpdir, f"bad_{idx_bad}.wav"))
                self.assertFalse(rnd["ok"], f"Expected render failure for {expr!r}")

            # Warning emitted when non-zero res is passed with slope=24 (fx, bus, set_fx); silent when omitted or 0
            warn_path = os.path.join(tmpdir, "warn_res.py")
            with open(warn_path, "w") as f:
                f.write(
                    "from monochord import *\n"
                    "from monochord import bus\n"
                    "with fx('hpf', cutoff='120hz', slope=24, res=0.4):\n"
                    "    play(60, release=0.2)\n"
                    "with bus('b_w', fx=fx('lpf', cutoff='800hz', slope=24, res=0.25)):\n"
                    "    play(60, release=0.2)\n"
                )
            w_rep = check_script(warn_path)
            self.assertTrue(w_rep["ok"])
            self.assertEqual(len([w for w in w_rep["warnings"] if "slope=24" in w and "ignores res" in w]), 2)

            prev_w = Session()
            s_w = Session()
            set_session(s_w)
            try:
                set_fx("lpf", cutoff="500hz", slope=24, res=0.3)
                self.assertEqual(len([w for w in s_w.warnings if "slope=24" in w and "ignores res" in w]), 1)
            finally:
                set_session(prev_w)

            clean_path = os.path.join(tmpdir, "clean_res.py")
            with open(clean_path, "w") as f:
                f.write(
                    "from monochord import *\n"
                    "with fx('hpf', cutoff='120hz', slope=24):\n"
                    "    play(60, release=0.2)\n"
                    "with fx('lpf', cutoff='2000hz', slope=24, res=0.0):\n"
                    "    play(60, release=0.2)\n"
                    "with fx('bpf', cutoff='800hz', slope=12):\n"
                    "    play(60, release=0.2)\n"
                )
            c_rep = check_script(clean_path)
            self.assertTrue(c_rep["ok"])
            self.assertEqual(c_rep["warnings"], [])

        # 5. Swept cutoff_end with slope=24 in all 3 places: track start, mid-piece tempo_map, and bus(fx=...)
        def _render_sweep_mode(place: str):
            prev = Session()
            s = Session()
            set_session(s)
            try:
                use_bpm(120)
                f_kw = dict(cutoff="180hz", cutoff_end="6000hz", slope=24)
                if place == "start":
                    with fx("lpf", **f_kw):
                        play(72, synth="saw", attack=0.002, sustain=2.0, release=0.02, amp=0.5)
                        sleep(2.0)
                    t_early, t_late = 0.08, 0.90
                elif place == "mid_tempo_map":
                    sleep(1.0)
                    with tempo_map([(0, 120), (2, 240)]):
                        with fx("lpf", **f_kw):
                            play(72, synth="saw", attack=0.002, sustain=2.0, release=0.02, amp=0.5)
                            sleep(2.0)
                    t_early, t_late = 0.54, 1.05
                else:
                    sleep(1.0)
                    with tempo_map([(0, 120), (2, 240)]):
                        with bus("b_lpf24", fx=fx("lpf", **f_kw)):
                            play(72, synth="saw", attack=0.002, sustain=2.0, release=0.02, amp=0.5)
                            sleep(2.0)
                    t_early, t_late = 0.54, 1.05
                pcm = np.frombuffer(s.backend.render_pcm(), dtype="<i2").reshape(-1, 2)[:, 0].astype(np.float64)
                w = int(0.04 * SR)
                e_early = float(np.mean(np.diff(pcm[int(t_early * SR) : int(t_early * SR) + w]) ** 2))
                e_late = float(np.mean(np.diff(pcm[int(t_late * SR) : int(t_late * SR) + w]) ** 2))
                return e_early, e_late, pcm
            finally:
                set_session(prev)

        for place in ("start", "mid_tempo_map", "bus"):
            with self.subTest(place=place):
                e0, e1, _ = _render_sweep_mode(place)
                self.assertGreater(e1, e0 * 5.0, f"Sweep did not open high frequencies in {place}")

        # Verify direct fx vs bus(fx=...) wrapping mid-piece tempo_map produce identical PCM
        pcm_pair = []
        for mode_wrap in ("direct", "bus"):
            prev = Session()
            s = Session()
            set_session(s)
            try:
                use_bpm(60)
                kw24 = dict(cutoff="250hz", cutoff_end="4500hz", slope=24)
                ctx = bus("b24", fx=fx("lpf", **kw24)) if mode_wrap == "bus" else fx("lpf", **kw24)
                with ctx:
                    sleep(1.0)
                    with tempo_map([(0, 120), (4, 240)]):
                        play(60, synth="saw", attack=0.005, sustain=2.0, release=0.05, amp=0.5)
                        sleep(2.0)
                pcm_pair.append(np.frombuffer(s.backend.render_pcm(), dtype="<i2").astype(np.float64))
            finally:
                set_session(prev)
        self.assertEqual(len(pcm_pair[0]), len(pcm_pair[1]))
        self.assertLess(float(np.max(np.abs(pcm_pair[0] - pcm_pair[1]))), 2.0)

    def test_caught_invalid_fx_and_sonic_pi_symbol_strings(self):
        from monochord.backend.native.fx import BodyFX, VowelFX
        from monochord.check import check_script
        from monochord.dsl.fx import _resolve_fx_params, bus
        from monochord.dsl.time import tempo_map
        from monochord.render import render_script

        # 1. Sonic Pi :symbol strings accepted in BodyFX, VowelFX, fx("body"), fx("vowel"), and play()
        b_fx = BodyFX(SR, profile=":voice")
        self.assertEqual(b_fx.profile, "voice")
        v_fx = VowelFX(SR, vowel=":a")
        self.assertEqual(v_fx.vowel, "a")
        self.assertEqual(_resolve_fx_params("body", {"profile": ":cello"}, None, None)["profile"], "cello")
        self.assertEqual(_resolve_fx_params("vowel", {"vowel": ":o"}, None, None)["vowel"], "o")

        # 2. Invalid fx("body", profile=...) fails eagerly in _resolve_fx_params and BodyFX
        for bad_prof in ("bad", ":nonexistent", "", ":", 123, None):
            with self.subTest(bad_prof=bad_prof):
                with self.assertRaises(ValueError) as ctx_res:
                    _resolve_fx_params("body", {"profile": bad_prof}, None, None)
                self.assertIn("Valid profiles:", str(ctx_res.exception))
                with self.assertRaises(ValueError) as ctx_cls:
                    BodyFX(SR, profile=bad_prof)
                self.assertIn("Valid profiles:", str(ctx_cls.exception))

        # 3. Caught exception on invalid with fx(...) or with bus(fx=...) must not leave broken FXNode
        # in backend._fx_nodes or session._retimed_callbacks
        prev = Session()
        s = Session()
        set_session(s)
        try:
            with self.assertRaises(ValueError):
                with fx("body", profile="nonexistent"):
                    play("C4", sustain=0.5)
            with self.assertRaises(ValueError):
                with fx("convolve", ir=""):
                    play("C4", sustain=0.5)
            with self.assertRaises(ValueError):
                with bus("bad_bus", fx=[fx("hpf", cutoff="100hz"), fx("convolve", ir="")]):
                    play("C4", sustain=0.5)
            self.assertEqual(s.backend._fx_nodes, {})
            self.assertEqual(s._retimed_callbacks, [])
            with tempo_map([(0, 120), (2, 180)]):
                with fx(":body", profile=":voice"):
                    with fx(":vowel", vowel=":a"):
                        play("C4", synth=":formant", vowel=":a", target_vowel=":o", body=":violin", sustain=0.2)
                        sleep(0.2)
            pcm = s.backend.render_pcm()
            self.assertGreater(len(pcm), 0)
        finally:
            set_session(prev)

        # 4. End-to-end check and render agreement on caught invalid fx and :symbol strings
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = os.path.join(tmpdir, "caught_fx.py")
            out_wav = os.path.join(tmpdir, "out.wav")
            with open(script_path, "w") as f:
                f.write(
                    "from monochord import *\n"
                    f"with run_track({out_wav!r}, play_after=False):\n"
                    "    try:\n"
                    "        with fx(':body', profile='nonexistent'):\n"
                    "            play('C4', sustain=0.2)\n"
                    "    except ValueError:\n"
                    "        play('C4', sustain=0.2)\n"
                    "    try:\n"
                    "        with fx('convolve', ir=''):\n"
                    "            play('E4', sustain=0.2)\n"
                    "    except ValueError:\n"
                    "        pass\n"
                    "    with fx(':body', profile=':voice'):\n"
                    "        play('G4', synth=':formant', vowel=':e', target_vowel=':i', body=':cello', sustain=0.2)\n"
                    "    sleep(0.2)\n"
                )
            rep_dry = check_script(script_path, analyze_audio=False)
            self.assertTrue(rep_dry["ok"], rep_dry)
            self.assertEqual(rep_dry["tracks"][0]["fx"], ["body"])

            rep_rnd = render_script(script_path, output=out_wav)
            self.assertTrue(rep_rnd["ok"], rep_rnd)
            self.assertTrue(os.path.exists(out_wav))

    def test_bus_positional_fx_error(self):
        from monochord.dsl.fx import bus

        for bad_amp in (fx("reverb", room=0.8), [fx("reverb"), fx("echo")]):
            with self.subTest(bad_amp=bad_amp):
                with self.assertRaises((TypeError, ValueError)) as ctx:
                    bus("verb", bad_amp)  # type: ignore[arg-type]
                self.assertIn("pass fx as a keyword argument", str(ctx.exception))
                self.assertIn("bus('verb', fx=...)", str(ctx.exception))


class TestFXBreakpointEnvelopes(unittest.TestCase):
    """Priority 2.1: Unified breakpoint parsing, validation, and tempo-map retiming on fx()."""

    def test_valid_envelopes_all_continuous_fx_params(self):
        from monochord.core.notes import midi_to_hz
        from monochord.dsl.fx import _resolve_fx_params

        prev = Session()
        s = Session()
        set_session(s)
        try:
            use_bpm(120)  # 1 beat = 0.5 s
            clk = s.clock
            bk = s.backend

            # Reverb: room, damp, mix, amp (including duplicate-beat step jump & single-point)
            p_rev = _resolve_fx_params(
                "reverb",
                {
                    "room": [(0, 0.2), (4, 0.9)],
                    "damp": [(0, 0.1), (2, 0.1), (2, 0.95)],
                    "mix": [(1, 0.5)],
                    "amp": [(0, 1.0), (4, 0.0)],
                },
                bk,
                clk,
                from_beat=0.0,
            )
            self.assertAlmostEqual(p_rev["room"], 0.2)
            self.assertAlmostEqual(p_rev["damp"], 0.1)
            self.assertAlmostEqual(p_rev["mix"], 0.5)
            self.assertAlmostEqual(p_rev["amp"], 1.0)
            self.assertEqual(p_rev["_param_env_beats"]["room"], ((0.0, 0.2), (4.0, 0.9)))
            self.assertEqual(p_rev["_param_envs"]["room"], ((0.0, 0.2), (2.0, 0.9)))
            self.assertEqual(p_rev["_param_env_beats"]["damp"], ((0.0, 0.1), (2.0, 0.1), (2.0, 0.95)))
            self.assertEqual(p_rev["_param_envs"]["damp"], ((0.0, 0.1), (1.0, 0.1), (1.0, 0.95)))
            self.assertEqual(p_rev["_param_env_beats"]["mix"], ((1.0, 0.5),))
            self.assertEqual(p_rev["_param_envs"]["mix"], ((0.5, 0.5),))
            self.assertEqual(p_rev["_param_envs"]["amp"], ((0.0, 1.0), (2.0, 0.0)))

            # ReverbFX tail_seconds reserves tail for max room reached in envelope
            rev_proc = create_fx_processor("reverb", SR, **p_rev)
            rev_small = ReverbFX(SR, room=0.2)
            rev_large = ReverbFX(SR, room=0.9)
            self.assertGreater(rev_proc.tail_seconds, rev_small.tail_seconds * 2.0)
            self.assertAlmostEqual(rev_proc.tail_seconds, rev_large.tail_seconds, places=4)
            self.assertEqual(rev_proc._param_envs["room"], ((0.0, 0.2), (2.0, 0.9)))

            # Filters (lpf, hpf, bpf): cutoff in Hz, kHz, MIDI (< 135), note string, and < 135 Hz string
            for mode in ("lpf", "hpf", "bpf"):
                p_flt = _resolve_fx_params(
                    mode,
                    {
                        "cutoff": [(0, "80hz"), (2, "C4"), (4, 60), (6, "2.5khz")],
                        "res": [(0, 0.0), (4, 0.75)],
                        "mix": [(0, 0.5), (4, 1.0)],
                        "amp": [(0, 0.8), (4, 1.2)],
                    },
                    bk,
                    clk,
                    from_beat=0.0,
                )
                c4_hz = midi_to_hz(60)
                self.assertEqual(
                    p_flt["_param_env_beats"]["cutoff"],
                    ((0.0, 80.0), (2.0, c4_hz), (4.0, c4_hz), (6.0, 2500.0)),
                )
                self.assertEqual(
                    p_flt["_param_envs"]["cutoff"],
                    ((0.0, 80.0), (1.0, c4_hz), (2.0, c4_hz), (3.0, 2500.0)),
                )
                # < 135 Hz initial cutoff must NOT be misinterpreted as MIDI note by FilterFX
                flt_proc = create_fx_processor(mode, SR, **p_flt)
                self.assertAlmostEqual(flt_proc.cutoff_hz, 80.0, places=6)
                self.assertAlmostEqual(flt_proc.res, 0.0, places=6)
                self.assertEqual(flt_proc._param_envs["res"], ((0.0, 0.0), (2.0, 0.75)))

            # Cutoff starting at literal Hz >= 135 and low MIDI note (< 135 Hz)
            p_low_midi = _resolve_fx_params("lpf", {"cutoff": [(0, 20), (2, 500)]}, bk, clk, from_beat=0.0)
            proc_low_midi = create_fx_processor("lpf", SR, **p_low_midi)
            self.assertAlmostEqual(proc_low_midi.cutoff_hz, midi_to_hz(20), places=6)

            # Echo: mix, amp
            p_echo = _resolve_fx_params(
                "echo",
                {"phase": 0.5, "decay": 2.0, "mix": [(0, 0.2), (4, 0.7)], "amp": [(0, 1.0), (4, 0.5)]},
                bk,
                clk,
                from_beat=0.0,
            )
            self.assertEqual(p_echo["_param_envs"]["mix"], ((0.0, 0.2), (2.0, 0.7)))
            self.assertEqual(p_echo["_param_envs"]["amp"], ((0.0, 1.0), (2.0, 0.5)))

            # Distortion: distort, mix, amp
            p_dist = _resolve_fx_params(
                "distortion",
                {"distort": [(0, 0.0), (4, 1.0)], "mix": [(0, 0.5), (4, 1.0)], "amp": [(0, 1.0), (4, 0.8)]},
                bk,
                clk,
                from_beat=0.0,
            )
            self.assertEqual(p_dist["_param_envs"]["distort"], ((0.0, 0.0), (2.0, 1.0)))

            # Pan: pan (-1..1), amp
            p_pan = _resolve_fx_params(
                "pan",
                {"pan": [(0, -1.0), (2, 0.0), (4, 1.0)], "amp": [(0, 0.5), (4, 1.0)]},
                bk,
                clk,
                from_beat=0.0,
            )
            self.assertEqual(p_pan["_param_envs"]["pan"], ((0.0, -1.0), (1.0, 0.0), (2.0, 1.0)))

            # Level: amp (>= 0, including > 1.0)
            p_lvl = _resolve_fx_params("level", {"amp": [(0, 0.0), (2, 2.5)]}, bk, clk, from_beat=0.0)
            self.assertEqual(p_lvl["_param_envs"]["amp"], ((0.0, 0.0), (1.0, 2.5)))

            # EQ: low_shelf, mid_gain, high_shelf (dB), mix, amp
            p_eq = _resolve_fx_params(
                "eq",
                {
                    "low_shelf": [(0, -6.0), (4, 3.0)],
                    "mid_gain": [(0, 0.0), (2, -4.5), (4, 2.0)],
                    "high_shelf": [(0, 6.0), (4, -12.0)],
                    "mix": [(0, 0.5), (4, 1.0)],
                    "amp": [(0, 1.0), (4, 0.9)],
                },
                bk,
                clk,
                from_beat=0.0,
            )
            self.assertEqual(p_eq["_param_envs"]["low_shelf"], ((0.0, -6.0), (2.0, 3.0)))
            self.assertEqual(p_eq["_param_envs"]["mid_gain"], ((0.0, 0.0), (1.0, -4.5), (2.0, 2.0)))
            self.assertEqual(p_eq["_param_envs"]["high_shelf"], ((0.0, 6.0), (2.0, -12.0)))

            # Other FX with continuous mix/amp
            for fx_name, extra_kw in (
                ("bitcrusher", {"bits": 6}),
                ("flanger", {"phase": 1.0}),
                ("slicer", {"phase": 0.5}),
                ("sidechain", {"phase": 0.5}),
                ("vowel", {"vowel": "a"}),
                ("body", {"profile": "cello"}),
                ("compressor", {"threshold_db": -12.0}),
            ):
                p_other = _resolve_fx_params(
                    fx_name,
                    {**extra_kw, "mix": [(0, 0.0), (2, 1.0)], "amp": [(0, 1.0), (2, 0.5)]},
                    bk,
                    clk,
                    from_beat=0.0,
                )
                proc = create_fx_processor(fx_name, SR, **p_other)
                self.assertEqual(proc._param_envs["mix"], ((0.0, 0.0), (1.0, 1.0)), fx_name)
                self.assertEqual(proc._param_envs["amp"], ((0.0, 1.0), (1.0, 0.5)), fx_name)
        finally:
            set_session(prev)

    def test_invalid_envelopes_and_domains_fail_loudly_in_check(self):
        from monochord.check import check_script
        from monochord.render import render_script

        bad_cases = [
            # Empty list / malformed tuples / Ring
            ("empty_list", "with fx('reverb', mix=[]): play(60)", "empty"),
            ("malformed_scalar_in_list", "with fx('reverb', mix=[0.5]): play(60)", "pair"),
            ("malformed_triple", "with fx('reverb', mix=[(0, 0.5, 0.8)]): play(60)", "pair"),
            ("ring_not_envelope", "with fx('reverb', mix=ring(0.2, 0.8)): play(60)", "breakpoint"),
            # Beat errors: negative, decreasing, NaN, Inf, bool
            ("neg_beat", "with fx('reverb', mix=[(-1, 0.5)]): play(60)", ">= 0"),
            ("decreasing_beat", "with fx('reverb', mix=[(4, 0.2), (2, 0.8)]): play(60)", "non-decreasing"),
            ("nan_beat", "with fx('reverb', mix=[(float('nan'), 0.5)]): play(60)", "finite"),
            ("inf_beat", "with fx('reverb', mix=[(float('inf'), 0.5)]): play(60)", "finite"),
            ("bool_beat", "with fx('reverb', mix=[(True, 0.5)]): play(60)", "finite"),
            # Value domain errors in envelopes
            ("mix_over_1", "with fx('reverb', mix=[(0, 0.5), (2, 1.5)]): play(60)", "[0.0, 1.0]"),
            ("mix_neg", "with fx('reverb', mix=[(0, -0.1)]): play(60)", "[0.0, 1.0]"),
            ("room_over_1", "with fx('reverb', room=[(0, 1.2)]): play(60)", "[0.0, 1.0]"),
            ("damp_bool", "with fx('reverb', damp=[(0, True)]): play(60)", "[0.0, 1.0]"),
            ("distort_over_1", "with fx('distortion', distort=[(0, 1.1)]): play(60)", "[0.0, 1.0]"),
            ("pan_out_of_range", "with fx('pan', pan=[(0, -1.5), (2, 0.5)]): play(60)", "[-1.0, 1.0]"),
            ("amp_neg", "with fx('level', amp=[(0, 1.0), (2, -0.2)]): play(60)", ">= 0.0"),
            ("amp_inf", "with fx('level', amp=[(0, float('inf'))]): play(60)", ">= 0.0"),
            ("res_eq_1", "with fx('lpf', cutoff='800hz', res=[(0, 0.2), (2, 1.0)]): play(60)", "[0.0, 1.0)"),
            ("res_neg", "with fx('hpf', cutoff='200hz', res=[(0, -0.1)]): play(60)", "[0.0, 1.0)"),
            ("cutoff_neg", "with fx('lpf', cutoff=[(0, -50)]): play(60)", "Cutoff"),
            ("cutoff_bad_str", "with fx('lpf', cutoff=[(0, 'not_a_note')]): play(60)", ""),
            ("cutoff_bool", "with fx('lpf', cutoff=[(0, True)]): play(60)", "frequency"),
            ("eq_nan", "with fx('eq', low_shelf=[(0, float('nan'))]): play(60)", "[-60.0, 60.0]"),
            ("eq_bool", "with fx('eq', mid_gain=[(0, False)]): play(60)", "[-60.0, 60.0]"),
            # Scalar domain errors also caught loudly in check
            ("scalar_mix_over_1", "with fx('reverb', mix=1.5): play(60)", "[0.0, 1.0]"),
            ("scalar_pan_over_1", "with fx('pan', pan=2.0): play(60)", "[-1.0, 1.0]"),
            ("scalar_amp_neg", "with fx('level', amp=-0.5): play(60)", ">= 0.0"),
            ("scalar_room_bool", "with fx('reverb', room=True): play(60)", "[0.0, 1.0]"),
            # Conflict: cutoff envelope + cutoff_end
            (
                "cutoff_env_with_cutoff_end",
                "with fx('lpf', cutoff=[(0, '500hz'), (4, '2000hz')], cutoff_end='4000hz'): play(60)",
                "cutoff_end",
            ),
            # Unsupported non-automatable parameters
            ("slope_env", "with fx('lpf', cutoff='800hz', slope=[(0, 12), (2, 24)]): play(60)", "does not support breakpoint"),
            ("phase_env", "with fx('echo', phase=[(0, 0.25), (2, 0.5)]): play(60)", "does not support breakpoint"),
            ("decay_env", "with fx('echo', decay=[(0, 1.0), (2, 2.0)]): play(60)", "does not support breakpoint"),
            ("ir_env", "with fx('convolve', ir=[(0, 'cymbal')]): play(60)", "does not support breakpoint"),
            ("trigger_env", "with fx('sidechain', trigger=[(0, 'kick')]): play(60)", "does not support breakpoint"),
            ("limit_env", "with fx('compressor', limit=[(0, False), (2, True)]): play(60)", "does not support breakpoint"),
            ("true_peak_env", "with fx('compressor', true_peak=[(0, False)]): play(60)", "does not support breakpoint"),
            ("cutoff_end_env", "with fx('lpf', cutoff='500hz', cutoff_end=[(0, '1000hz')]): play(60)", "does not support breakpoint"),
            ("body_profile_env", "with fx('body', profile=[(0, 'violin')]): play(60)", "does not support breakpoint"),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            for label, line_expr, expected_substr in bad_cases:
                with self.subTest(case=label):
                    script_path = os.path.join(tmpdir, f"bad_{label}.py")
                    with open(script_path, "w") as f:
                        f.write(
                            "from monochord import *\n"
                            "with run_track(None, play_after=False):\n"
                            f"    {line_expr}\n"
                        )
                    rep = check_script(script_path)
                    self.assertFalse(rep["ok"], f"Expected check failure for {label}: {rep}")
                    self.assertTrue(rep["errors"])
                    self.assertEqual(rep["errors"][0]["type"], "ValueError")
                    if expected_substr:
                        self.assertIn(expected_substr, rep["errors"][0]["message"])

            # Verify check and render agree on a representative invalid case
            conflict_path = os.path.join(tmpdir, "bad_cutoff_env_with_cutoff_end.py")
            rnd = render_script(conflict_path, output=os.path.join(tmpdir, "out.wav"))
            self.assertFalse(rnd["ok"])

        # Caught invalid breakpoint inside bus(fx=...) must not leak nodes or retimed callbacks
        prev = Session()
        s = Session()
        set_session(s)
        try:
            from monochord.dsl.fx import bus

            with self.assertRaises(ValueError):
                with bus("leak_bus", fx=[fx("reverb", room=0.5), fx("lpf", cutoff=[])]):
                    play(60, release=0.2)
            self.assertEqual(s.backend._fx_nodes, {})
            self.assertEqual(s._retimed_callbacks, [])
        finally:
            set_session(prev)

    def test_warnings_with_breakpoint_envelopes(self):
        from monochord.check import check_script

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Ambiguous cutoff (bare 20..135) inside cutoff breakpoint envelope warns
            amb_path = os.path.join(tmpdir, "warn_amb_cutoff.py")
            with open(amb_path, "w") as f:
                f.write(
                    "from monochord import *\n"
                    "with run_track(None, play_after=False):\n"
                    "    with fx('lpf', cutoff=[(0, 100), (4, 2000)]):\n"
                    "        play(60, sustain=1)\n"
                )
            rep_amb = check_script(amb_path)
            self.assertTrue(rep_amb["ok"], rep_amb)
            self.assertTrue(
                any("MIDI" in w and "100" in w for w in rep_amb["warnings"]),
                rep_amb["warnings"],
            )

            # 2. slope=24 + res breakpoint envelope with nonzero value warns; all-zero res envelope does not
            res_warn_path = os.path.join(tmpdir, "warn_res_env.py")
            with open(res_warn_path, "w") as f:
                f.write(
                    "from monochord import *\n"
                    "with run_track(None, play_after=False):\n"
                    "    with fx('lpf', cutoff='800hz', slope=24, res=[(0, 0.0), (4, 0.5)]):\n"
                    "        play(60, sustain=1)\n"
                )
            rep_rw = check_script(res_warn_path)
            self.assertTrue(rep_rw["ok"], rep_rw)
            self.assertTrue(
                any("slope=24" in w and "ignores res" in w for w in rep_rw["warnings"]),
                rep_rw["warnings"],
            )

            res_clean_path = os.path.join(tmpdir, "clean_res_env.py")
            with open(res_clean_path, "w") as f:
                f.write(
                    "from monochord import *\n"
                    "with run_track(None, play_after=False):\n"
                    "    with fx('hpf', cutoff='120hz', slope=24, res=[(0, 0.0), (4, 0.0)]):\n"
                    "        play(60, sustain=1)\n"
                )
            rep_rc = check_script(res_clean_path)
            self.assertTrue(rep_rc["ok"], rep_rc)
            self.assertEqual(rep_rc["warnings"], [])

            # 3. All-zero EQ breakpoint envelope warns; non-zero EQ breakpoint envelope does not
            eq_noop_path = os.path.join(tmpdir, "warn_eq_noop_env.py")
            with open(eq_noop_path, "w") as f:
                f.write(
                    "from monochord import *\n"
                    "with run_track(None, play_after=False):\n"
                    "    with fx('eq', low_shelf=[(0, 0.0), (4, 0.0)], mid_gain=[(0, 0), (4, 0)]):\n"
                    "        play(60, sustain=1)\n"
                )
            rep_eq_noop = check_script(eq_noop_path)
            self.assertTrue(rep_eq_noop["ok"], rep_eq_noop)
            self.assertTrue(
                any("fx('eq')" in w and "no-op" in w for w in rep_eq_noop["warnings"]),
                rep_eq_noop["warnings"],
            )

            eq_active_path = os.path.join(tmpdir, "clean_eq_env.py")
            with open(eq_active_path, "w") as f:
                f.write(
                    "from monochord import *\n"
                    "with run_track(None, play_after=False):\n"
                    "    with fx('eq', low_shelf=[(0, 0.0), (4, -6.0)]):\n"
                    "        play(60, sustain=1)\n"
                )
            rep_eq_act = check_script(eq_active_path)
            self.assertTrue(rep_eq_act["ok"], rep_eq_act)
            self.assertEqual(rep_eq_act["warnings"], [])

    def test_tempo_map_retiming_start_mid_piece_and_bus_fx(self):
        """Three-place verification: piece start, mid-piece tempo_map, and bus(fx=...) including bus reuse."""
        from monochord import tempo_map
        from monochord.dsl.fx import bus

        # Place 1: Piece start with constant BPM
        prev = Session()
        s1 = Session()
        set_session(s1)
        try:
            use_bpm(60)  # 1 beat = 1.0 s
            with fx("reverb", mix=[(0, 0.2), (4, 0.8)], damp=[(0, 0.1), (2, 0.9)]) as rev1:
                play(60, sustain=1)
                sleep(4)
            node1 = rev1._node
            proc1 = s1.backend._fx_processors[node1.fx_id]
            self.assertEqual(node1.params["_param_envs"]["mix"], ((0.0, 0.2), (4.0, 0.8)))
            self.assertEqual(node1.params["_param_envs"]["damp"], ((0.0, 0.1), (2.0, 0.9)))
            self.assertEqual(proc1._param_envs["mix"], ((0.0, 0.2), (4.0, 0.8)))
            self.assertEqual(proc1._param_envs["damp"], ((0.0, 0.1), (2.0, 0.9)))
            self.assertAlmostEqual(proc1._param_env_start_time, 0.0, places=6)
        finally:
            set_session(prev)

        # Place 2a: fx() entered INSIDE a mid-piece tempo_map (at beat 2)
        s2a = Session()
        set_session(s2a)
        try:
            use_bpm(120)  # beats 0..2 = 1.0 s
            sleep(2)
            with tempo_map([(0, 60), (4, 120)], curve="linear") as tm:
                with fx("lpf", cutoff=[(0, "400hz"), (2, "1000hz"), (4, "4000hz")]) as flt2a:
                    play(60, sustain=2)
                    sleep(4)
            node2a = flt2a._node
            proc2a = s2a.backend._fx_processors[node2a.fx_id]
            exp_t2 = s2a.clock.duration_to_seconds(2.0, from_beat=2.0)
            exp_t4 = s2a.clock.duration_to_seconds(4.0, from_beat=2.0)
            self.assertAlmostEqual(node2a.start_time, 1.0, places=6)
            self.assertAlmostEqual(proc2a._param_env_start_time, 1.0, places=6)
            self.assertAlmostEqual(node2a.params["_param_envs"]["cutoff"][0][0], 0.0, places=6)
            self.assertAlmostEqual(node2a.params["_param_envs"]["cutoff"][1][0], exp_t2, places=6)
            self.assertAlmostEqual(node2a.params["_param_envs"]["cutoff"][2][0], exp_t4, places=6)
            self.assertAlmostEqual(proc2a._param_envs["cutoff"][2][0], exp_t4, places=6)
            self.assertAlmostEqual(exp_t4, tm.duration_seconds(0.0, 4.0), places=6)
        finally:
            set_session(prev)

        # Place 2b: fx() opened BEFORE a mid-piece tempo_map, then retimed as tempo_map enters AND exits
        s2b = Session()
        set_session(s2b)
        try:
            use_bpm(120)  # 0..2 beats = 1.0 s
            with fx("reverb", mix=[(0, 0.2), (2, 0.4), (6, 0.8), (8, 0.0)]) as rev2b:
                # Initially at 120 BPM: beat 6 -> 3.0s, beat 8 -> 4.0s
                self.assertAlmostEqual(rev2b._node.params["_param_envs"]["mix"][2][0], 3.0, places=6)
                sleep(2)
                with tempo_map([(0, 60), (4, 60)], curve="step"):
                    # Now beats 0..2 @ 120 BPM (1.0s), beats 2..6 @ 60 BPM (4.0s) -> beat 6 = 5.0s!
                    self.assertAlmostEqual(rev2b._node.params["_param_envs"]["mix"][2][0], 5.0, places=6)
                    proc_mid = s2b.backend._fx_processors[rev2b._node.fx_id]
                    self.assertAlmostEqual(proc_mid._param_envs["mix"][2][0], 5.0, places=6)
                    sleep(4)
                # Exited tempo_map (restored 120 BPM); advancing 2 more beats triggers _activate_restored_unlocked
                sleep(2)
            # Beats 0..2 @ 120 (1.0s) + 2..6 @ 60 (4.0s) + 6..8 @ 120 (1.0s) = 6.0s
            node2b = rev2b._node
            proc2b = s2b.backend._fx_processors[node2b.fx_id]
            expected_times = [0.0, 1.0, 5.0, 6.0]
            for idx, exp_t in enumerate(expected_times):
                self.assertAlmostEqual(node2b.params["_param_envs"]["mix"][idx][0], exp_t, places=6)
                self.assertAlmostEqual(proc2b._param_envs["mix"][idx][0], exp_t, places=6)
        finally:
            set_session(prev)

        # Place 2c: child @in_thread with fx() retimed when conductor sets tempo_map
        s2c = Session()
        set_session(s2c)
        try:
            captured = []

            @in_thread(name="pad")
            def pad():
                with fx("reverb", mix=[(0, 0.1), (4, 0.9)]) as r_th:
                    captured.append(r_th._node)
                    play(60, sustain=4)
                    sleep(4)

            # Before conductor tempo change (default 120 BPM -> beat 4 = 2.0s)
            self.assertAlmostEqual(captured[0].params["_param_envs"]["mix"][1][0], 2.0, places=6)
            use_bpm(60)  # Conductor changes to 60 BPM -> beat 4 = 4.0s
            sleep(4)
            self.assertAlmostEqual(captured[0].params["_param_envs"]["mix"][1][0], 4.0, places=6)
            proc_th = s2c.backend._fx_processors[captured[0].fx_id]
            self.assertAlmostEqual(proc_th._param_envs["mix"][1][0], 4.0, places=6)
        finally:
            set_session(prev)

        # Place 3: bus(fx=...) — insert bus, send bus, mid-piece tempo_map, and bus reuse across tempo changes
        s3 = Session()
        set_session(s3)
        try:
            use_bpm(120)
            # 3a. Insert bus with mid-piece tempo_map inside the bus block
            with bus("ins", fx=fx("lpf", cutoff=[(0, "400hz"), (2, "1000hz"), (6, "4000hz")])):
                play(60, sustain=2)
                sleep(2)  # 1.0 s
                with tempo_map([(0, 60), (4, 60)], curve="step"):
                    play(64, sustain=4)
                    sleep(4)  # +4.0 s -> 5.0 s
            ins_node = s3._bus_fx_nodes["ins"][0]
            ins_proc = s3.backend._fx_processors[ins_node.fx_id]
            self.assertAlmostEqual(ins_node.params["_param_envs"]["cutoff"][1][0], 1.0, places=6)
            self.assertAlmostEqual(ins_node.params["_param_envs"]["cutoff"][2][0], 5.0, places=6)
            self.assertAlmostEqual(ins_proc._param_envs["cutoff"][2][0], 5.0, places=6)

            # 3b. Send bus with damp envelope preserves default mix=1.0; send bus with explicit mix envelope keeps it
            with bus("hall_damp", fx=fx("reverb", room=0.8, damp=[(0, 0.2), (4, 0.95)]), send=0.35):
                play(60, sustain=1)
            hd_node = s3._bus_fx_nodes["hall_damp"][0]
            self.assertAlmostEqual(hd_node.params["mix"], 1.0, places=6)
            self.assertEqual(hd_node.params["_param_env_beats"]["damp"], ((0.0, 0.2), (4.0, 0.95)))

            with bus("hall_mix", fx=fx("reverb", room=0.8, mix=[(0, 0.5), (4, 0.0)]), send=0.35):
                play(60, sustain=1)
            hm_node = s3._bus_fx_nodes["hall_mix"][0]
            self.assertAlmostEqual(hm_node.params["mix"], 0.5, places=6)
            self.assertEqual(hm_node.params["_param_env_beats"]["mix"], ((0.0, 0.5), (4.0, 0.0)))
        finally:
            set_session(prev)

        # 3c. Bus reuse across tempo changes compares beat-domain envelopes (not seconds-domain)
        s3c = Session()
        set_session(s3c)
        try:
            use_bpm(120)
            with bus("shared_verb", fx=fx("reverb", mix=[(0, 0.2), (4, 0.8)]), send=0.3):
                play(60, sustain=2)
                sleep(2)  # beat 2, t=1.0s
            first_node = s3c._bus_fx_nodes["shared_verb"][0]
            first_id = first_node.fx_id

            use_bpm(60)  # Beats 2..4 now at 60 BPM -> beat 4 from beat 0 = 1.0 + 2.0 = 3.0s
            with bus("shared_verb", fx=fx("reverb", mix=[(0, 0.2), (4, 0.8)]), send=0.3):
                play(64, sustain=2)
                sleep(2)
            # Same node reused (no duplicate processor created!)
            self.assertEqual(len(s3c.backend._fx_nodes), 1)
            self.assertEqual(s3c._bus_fx_nodes["shared_verb"][0].fx_id, first_id)
            self.assertAlmostEqual(first_node.params["_param_envs"]["mix"][1][0], 3.0, places=6)
            self.assertAlmostEqual(
                s3c.backend._fx_processors[first_id]._param_envs["mix"][1][0], 3.0, places=6
            )

            # Different beat-domain envelope creates a distinct node (does not falsely reuse)
            with bus("shared_verb", fx=fx("reverb", mix=[(0, 0.2), (8, 0.8)]), send=0.3):
                play(67, sustain=1)
            self.assertEqual(len(s3c.backend._fx_nodes), 2)
            self.assertNotEqual(s3c._bus_fx_nodes["shared_verb"][0].fx_id, first_id)
        finally:
            set_session(prev)

        # 3d. Bus originally opened inside a tempo_map still retimes _param_envs on later tempo change
        s3d = Session()
        set_session(s3d)
        try:
            with tempo_map([(0, 120), (4, 120)], curve="step"):
                with bus("tm_verb", fx=fx("reverb", mix=[(0, 0.2), (8, 0.8)]), send=0.3):
                    play(60, sustain=4)
                    sleep(4)  # beat 4, t=2.0s
            tm_node = s3d._bus_fx_nodes["tm_verb"][0]
            self.assertAlmostEqual(tm_node.params["_param_envs"]["mix"][1][0], 4.0, places=6)
            with tempo_map([(0, 60), (4, 60)], curve="step"):
                with bus("tm_verb"):
                    play(64, sustain=4)
                    sleep(4)  # beats 4..8 @ 60 BPM = 4.0s -> beat 8 = 2.0 + 4.0 = 6.0s
            self.assertAlmostEqual(tm_node.params["_param_envs"]["mix"][1][0], 6.0, places=6)
            self.assertAlmostEqual(
                s3d.backend._fx_processors[tm_node.fx_id]._param_envs["mix"][1][0], 6.0, places=6
            )
        finally:
            set_session(prev)

    def test_set_fx_breakpoint_envelopes_and_validation(self):
        from monochord import tempo_map

        prev = Session()
        s = Session()
        set_session(s)
        try:
            with tempo_map([(0, 60), (4, 60)], curve="step"):
                set_fx("reverb", mix=[(0, 0.2), (4, 0.9)], damp=[(0, 0.1), (2, 0.8)])
            node = s.backend._fx_nodes["global_reverb"]
            proc = s.backend._fx_processors["global_reverb"]
            self.assertEqual(node.params["_param_envs"]["mix"], ((0.0, 0.2), (4.0, 0.9)))
            self.assertEqual(proc._param_envs["mix"], ((0.0, 0.2), (4.0, 0.9)))
            self.assertEqual(proc._param_envs["damp"], ((0.0, 0.1), (2.0, 0.8)))

            # set_fx emits warnings for res envelope under slope=24 and all-zero eq envelope
            set_fx("lpf", cutoff="500hz", slope=24, res=[(0, 0.0), (2, 0.4)])
            self.assertTrue(any("slope=24" in w and "ignores res" in w for w in s.warnings))
            set_fx("eq", low_shelf=[(0, 0.0), (2, 0.0)])
            self.assertTrue(any("fx('eq')" in w and "no-op" in w for w in s.warnings))

            # set_fx rejects invalid envelopes loudly
            with self.assertRaises(ValueError):
                set_fx("reverb", mix=[])
            with self.assertRaises(ValueError):
                set_fx("lpf", cutoff=[(0, "400hz"), (2, "2000hz")], cutoff_end="4000hz")
            with self.assertRaises(ValueError):
                set_fx("echo", phase=[(0, 0.25), (2, 0.5)])
        finally:
            set_session(prev)

    def test_check_and_render_end_to_end_with_fx_envelopes(self):
        from monochord.check import check_script
        from monochord.render import render_script

        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = os.path.join(tmpdir, "fx_env_song.py")
            out_wav = os.path.join(tmpdir, "fx_env_song.wav")
            with open(script_path, "w") as f:
                f.write(
                    "from monochord import *\n"
                    f"with run_track({out_wav!r}, play_after=False):\n"
                    "    use_bpm(120)\n"
                    "    with bus('hall', fx=fx('reverb', room=0.7, damp=[(0, 0.2), (4, 0.9)], mix=[(0, 1.0), (4, 0.5)]), send=0.3):\n"
                    "        with fx('lpf', cutoff=[(0, '300hz'), (2, '3000hz')], res=[(0, 0.1), (2, 0.4)]):\n"
                    "            with fx('eq', low_shelf=[(0, -3.0), (2, 2.0)], high_shelf=[(0, 0.0), (2, -4.0)]):\n"
                    "                play('C4', synth='saw', sustain=1.0, release=0.2, amp=0.4)\n"
                    "                sleep(2)\n"
                    "    with tempo_map([(0, 90), (2, 120)]):\n"
                    "        with fx('pan', pan=[(0, -0.8), (2, 0.8)]):\n"
                    "            with fx('level', amp=[(0, 0.5), (2, 1.0)]):\n"
                    "                play('G4', synth='sine', sustain=1.0, release=0.2, amp=0.4)\n"
                    "                sleep(2)\n"
                )
            chk = check_script(script_path)
            self.assertTrue(chk["ok"], chk)
            self.assertEqual(chk["warnings"], [])

            rnd = render_script(script_path, output=out_wav)
            self.assertTrue(rnd["ok"], rnd)
            self.assertTrue(os.path.exists(out_wav))


class TestFXParameterRampsDSP(unittest.TestCase):
    """Priority 2.2: Block-continuous vectorized DSP parameter ramps, stability, and API docs."""

    def test_eval_fx_env_frames_edge_cases(self):
        from monochord.backend.native.fx import _eval_fx_env_at_coords, _eval_fx_env_frames

        # Single-point envelope holds constant everywhere
        out_single = _eval_fx_env_frames([(50.0, 0.75)], 0, 100)
        self.assertTrue(np.allclose(out_single, 0.75))

        # Duplicate-beat step jump: [(0, 1.0), (50, 1.0), (50, 0.0)]
        pts_step = [(0.0, 1.0), (50.0, 1.0), (50.0, 0.0)]
        full = _eval_fx_env_frames(pts_step, 0, 100)
        self.assertTrue(np.allclose(full[:50], 1.0))
        self.assertTrue(np.allclose(full[50:], 0.0))
        # Chunked at non-aligned boundary (37 frames) matches single-call bit-identically
        chunked = np.concatenate([
            _eval_fx_env_frames(pts_step, s, min(37, 100 - s)) for s in range(0, 100, 37)
        ])
        self.assertTrue(np.array_equal(full, chunked))
        # _eval_fx_env_at_coords agrees on every frame
        coords = np.arange(100, dtype=np.float64)
        self.assertTrue(np.allclose(_eval_fx_env_at_coords(pts_step, coords), full))

        # Duplicate-beat step jump followed by ramp: [(10, 1.0), (50, 1.0), (50, 0.2), (90, 0.6)]
        pts_step_ramp = [(10.0, 1.0), (50.0, 1.0), (50.0, 0.2), (90.0, 0.6)]
        sr_full = _eval_fx_env_frames(pts_step_ramp, 0, 100)
        self.assertAlmostEqual(float(sr_full[0]), 1.0)
        self.assertAlmostEqual(float(sr_full[49]), 1.0)
        self.assertAlmostEqual(float(sr_full[50]), 0.2)
        self.assertAlmostEqual(float(sr_full[70]), 0.4)
        self.assertAlmostEqual(float(sr_full[90]), 0.6)
        self.assertAlmostEqual(float(sr_full[99]), 0.6)
        self.assertTrue(np.allclose(_eval_fx_env_at_coords(pts_step_ramp, coords), sr_full))

        # Log-Hz interpolation midpoint: geometric mean sqrt(200 * 3200) = 800 Hz
        pts_log = [(0.0, 200.0), (100.0, 3200.0)]
        log_full = _eval_fx_env_frames(pts_log, 0, 101, log_interp=True)
        self.assertAlmostEqual(float(log_full[0]), 200.0, places=9)
        self.assertAlmostEqual(float(log_full[50]), 800.0, places=9)
        self.assertAlmostEqual(float(log_full[100]), 3200.0, places=9)

    def test_silent_gap_and_mid_tail_mute_block_continuity(self):
        from monochord.backend.native.fx import (
            BodyFX,
            CompressorFX,
            EQFX,
            FilterFX,
            ReverbFX,
            VowelFX,
        )

        sr = 44100
        total = 4 * 4096
        idx = np.arange(total, dtype=np.float64)
        tone_l = 0.4 * np.sin(2 * math.pi * 260.0 * idx / sr) + 0.2 * np.sin(2 * math.pi * 2600.0 * idx / sr)
        tone_r = 0.35 * np.cos(2 * math.pi * 390.0 * idx / sr) + 0.2 * np.cos(2 * math.pi * 3900.0 * idx / sr)
        # Silence in block 0 (tests silent fast-path cursor advance), active in block 1, silent in block 2, active in block 3
        in_l = tone_l.copy()
        in_r = tone_r.copy()
        in_l[:4096] = 0.0
        in_r[:4096] = 0.0
        in_l[2 * 4096 : 3 * 4096] = 0.0
        in_r[2 * 4096 : 3 * 4096] = 0.0

        cases = [
            (
                "reverb_mid_tail_mute",
                ReverbFX,
                dict(
                    room=0.85,
                    damp=0.2,
                    mix=0.8,
                    _param_envs={
                        "mix": [(0.0, 0.8), (0.19, 0.8), (0.19, 0.0), (0.28, 0.0), (0.28, 0.8)],
                        "room": [(0.0, 0.85), (0.35, 0.4)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "eq_silent_gap",
                EQFX,
                dict(
                    low_shelf=0.0,
                    high_shelf=0.0,
                    _param_envs={
                        "low_shelf": [(0.0, 0.0), (0.15, -10.0), (0.35, 8.0)],
                        "high_shelf": [(0.0, 6.0), (0.35, -8.0)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "filter_silent_gap",
                FilterFX,
                dict(
                    mode="lpf",
                    cutoff=400,
                    res=0.1,
                    _param_envs={
                        "cutoff": [(0.0, 300.0), (0.35, 5000.0)],
                        "res": [(0.0, 0.0), (0.35, 0.7)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "vowel_silent_gap",
                VowelFX,
                dict(vowel="a", _param_envs={"mix": [(0.0, 0.2), (0.35, 1.0)], "amp": [(0.0, 0.5), (0.35, 1.0)]}),
                (4096, 1000),
            ),
            (
                "body_silent_gap",
                BodyFX,
                dict(profile="violin", _param_envs={"mix": [(0.0, 0.2), (0.35, 1.0)], "amp": [(0.0, 1.0), (0.35, 0.4)]}),
                (4096, 1000),
            ),
            (
                "compressor_silent_gap",
                CompressorFX,
                dict(
                    threshold_db=-16.0,
                    ratio=4.0,
                    release=0.04,
                    _param_envs={"mix": [(0.0, 0.0), (0.35, 1.0)], "amp": [(0.0, 0.7), (0.35, 1.1)]},
                ),
                (4096,),
            ),
        ]
        for label, cls, kw, chunks in cases:
            p_s = cls(sr, **kw)
            sl, srr = p_s.process(in_l, in_r, total)
            for ch in chunks:
                with self.subTest(case=label, chunk=ch):
                    p_c = cls(sr, **kw)
                    clp, crp = [], []
                    for s in range(0, total, ch):
                        e = min(total, s + ch)
                        cl, cr = p_c.process(in_l[s:e], in_r[s:e], e - s)
                        clp.append(cl)
                        crp.append(cr)
                    self.assertLess(float(np.max(np.abs(sl - np.concatenate(clp)))), 1e-9)
                    self.assertLess(float(np.max(np.abs(srr - np.concatenate(crp)))), 1e-9)

    def test_extreme_sweep_and_step_stability(self):
        from monochord.backend.native.fx import DistortionFX, EQFX, FilterFX, ReverbFX

        sr = 44100
        n = 2 * 4096
        idx = np.arange(n, dtype=np.float64)
        # Full-band multi-register test signal across the MIDI range
        in_l = (
            0.25 * np.sin(2 * math.pi * 55.0 * idx / sr)
            + 0.25 * np.sin(2 * math.pi * 440.0 * idx / sr)
            + 0.25 * np.sin(2 * math.pi * 3520.0 * idx / sr)
        )
        in_r = in_l * 0.9

        # Extreme fast sweeps and step jumps must never produce NaN/Inf or explode
        extreme_cases = [
            (
                "reverb_extreme",
                ReverbFX(
                    sr,
                    room=0.0,
                    damp=0.0,
                    mix=1.0,
                    _param_envs={
                        "room": [(0.0, 0.0), (0.04, 1.0), (0.04, 0.0), (0.08, 1.0)],
                        "damp": [(0.0, 0.0), (0.04, 1.0), (0.04, 0.0), (0.12, 1.0)],
                        "mix": [(0.0, 1.0), (0.05, 0.0), (0.05, 1.0)],
                    },
                ),
                4.0,
            ),
            (
                "lpf12_extreme_sweep_high_res",
                FilterFX(
                    sr,
                    mode="lpf",
                    cutoff=20.0,
                    res=0.95,
                    slope=12,
                    _param_envs={
                        "cutoff": [(0.0, 20.0), (0.04, 18000.0), (0.04, 30.0), (0.12, 15000.0)],
                        "res": [(0.0, 0.0), (0.03, 0.95), (0.06, 0.0), (0.09, 0.95)],
                    },
                ),
                20.0,
            ),
            (
                "hpf24_extreme_sweep",
                FilterFX(
                    sr,
                    mode="hpf",
                    cutoff=18000.0,
                    slope=24,
                    _param_envs={"cutoff": [(0.0, 18000.0), (0.05, 20.0), (0.05, 16000.0), (0.15, 25.0)]},
                ),
                4.0,
            ),
            (
                "bpf12_extreme_sweep",
                FilterFX(
                    sr,
                    mode="bpf",
                    cutoff=60.0,
                    res=0.9,
                    slope=12,
                    _param_envs={
                        "cutoff": [(0.0, 60.0), (0.06, 14000.0), (0.12, 80.0)],
                        "res": [(0.0, 0.9), (0.06, 0.0), (0.12, 0.95)],
                    },
                ),
                20.0,
            ),
            (
                "distortion_extreme",
                DistortionFX(
                    sr,
                    distort=0.0,
                    _param_envs={"distort": [(0.0, 0.0), (0.04, 1.0), (0.04, 0.0), (0.12, 1.0)]},
                ),
                4.0,
            ),
            (
                "eq_extreme_gains",
                EQFX(
                    sr,
                    low_shelf=-24.0,
                    mid_gain=24.0,
                    high_shelf=-24.0,
                    mid_q=0.5,
                    _param_envs={
                        "low_shelf": [(0.0, -24.0), (0.04, 24.0), (0.04, -24.0), (0.12, 18.0)],
                        "mid_gain": [(0.0, 24.0), (0.05, -24.0), (0.10, 0.0), (0.15, 24.0)],
                        "high_shelf": [(0.0, -24.0), (0.06, 24.0), (0.12, -18.0)],
                    },
                ),
                60.0,
            ),
        ]
        for label, proc, peak_bound in extreme_cases:
            with self.subTest(case=label):
                ol, or_ = proc.process(in_l, in_r, n)
                self.assertTrue(np.all(np.isfinite(ol)), label)
                self.assertTrue(np.all(np.isfinite(or_)), label)
                peak = max(float(np.max(np.abs(ol))), float(np.max(np.abs(or_))))
                self.assertLess(peak, peak_bound, f"{label}: peak={peak}")

    def test_functional_audio_movement_all_automated_fx(self):
        from monochord.backend.native.fx import (
            BitcrusherFX,
            BodyFX,
            CompressorFX,
            ConvolveFX,
            DistortionFX,
            EQFX,
            EchoFX,
            FilterFX,
            FlangerFX,
            LevelFX,
            PanFX,
            ReverbFX,
            SidechainFX,
            SlicerFX,
            VowelFX,
            compute_block_distortion_stats,
        )

        sr = 44100

        def _rms(x: np.ndarray) -> float:
            return float(np.sqrt(np.mean(x * x)))

        def _spectral_centroid(x: np.ndarray) -> float:
            mag = np.abs(np.fft.rfft(x * np.hanning(len(x))))
            freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)
            denom = float(np.sum(mag))
            return float(np.sum(freqs * mag) / denom) if denom > 1e-12 else 0.0

        def _band_rms(x: np.ndarray, f_lo: float, f_hi: float) -> float:
            spec = np.fft.rfft(x * np.hanning(len(x)))
            freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)
            mask = (freqs >= f_lo) & (freqs <= f_hi)
            return float(np.sqrt(np.mean(np.abs(spec[mask]) ** 2)))

        # 1. ReverbFX: mix->0 silences tail; damp->1 damps HF tail; room->0 decays tail faster; amp step cuts output
        n_rev = int(0.8 * sr)
        burst = np.zeros(n_rev, dtype=np.float64)
        t_b = np.arange(int(0.08 * sr), dtype=np.float64) / sr
        burst[: len(t_b)] = 0.4 * np.sin(2 * math.pi * 440.0 * t_b) + 0.35 * np.sin(2 * math.pi * 6500.0 * t_b)

        rev_mix = ReverbFX(sr, room=0.85, damp=0.1, mix=1.0, _param_envs={"mix": [(0.0, 1.0), (0.3, 1.0), (0.5, 0.0)]})
        ml, _ = rev_mix.process(burst, burst, n_rev)
        self.assertGreater(_rms(ml[int(0.15 * sr) : int(0.28 * sr)]), 0.02)
        self.assertLess(_rms(ml[int(0.55 * sr) :]), 1e-12)

        rev_bright = ReverbFX(sr, room=0.9, damp=0.0, mix=1.0)
        rev_damped = ReverbFX(sr, room=0.9, damp=0.0, mix=1.0, _param_envs={"damp": [(0.0, 0.0), (0.15, 1.0)]})
        bl, _ = rev_bright.process(burst, burst, n_rev)
        dl, _ = rev_damped.process(burst, burst, n_rev)
        hf_bright = _band_rms(bl[int(0.35 * sr) : int(0.65 * sr)], 4000.0, 10000.0)
        hf_damped = _band_rms(dl[int(0.35 * sr) : int(0.65 * sr)], 4000.0, 10000.0)
        self.assertLess(hf_damped, hf_bright * 0.5)

        rev_long = ReverbFX(sr, room=0.95, damp=0.1, mix=1.0)
        rev_cut_room = ReverbFX(sr, room=0.95, damp=0.1, mix=1.0, _param_envs={"room": [(0.0, 0.95), (0.15, 0.0)]})
        ll, _ = rev_long.process(burst, burst, n_rev)
        rl, _ = rev_cut_room.process(burst, burst, n_rev)
        self.assertLess(_rms(rl[int(0.45 * sr) :]), _rms(ll[int(0.45 * sr) :]) * 0.35)

        rev_amp = ReverbFX(sr, room=0.85, damp=0.1, mix=1.0, _param_envs={"amp": [(0.0, 1.0), (0.3, 1.0), (0.3, 0.0)]})
        al, _ = rev_amp.process(burst, burst, n_rev)
        self.assertGreater(_rms(al[int(0.15 * sr) : int(0.28 * sr)]), 0.02)
        self.assertLess(_rms(al[int(0.31 * sr) :]), 1e-12)

        # 2. FilterFX (lpf/hpf/bpf, slope=12 and slope=24): cutoff shifts centroid, res boosts resonance peak
        n_flt = int(0.4 * sr)
        t_f = np.arange(n_flt, dtype=np.float64) / sr
        # Rich harmonic saw-like signal
        rich = sum((0.3 / k) * np.sin(2 * math.pi * 150.0 * k * t_f) for k in range(1, 28))

        for slope in (12, 24):
            lpf = FilterFX(
                sr,
                mode="lpf",
                cutoff=250.0,
                slope=slope,
                _param_envs={"cutoff": [(0.0, 250.0), (0.4, 6000.0)]},
            )
            fl, _ = lpf.process(rich, rich, n_flt)
            c_early = _spectral_centroid(fl[: int(0.1 * sr)])
            c_late = _spectral_centroid(fl[int(0.3 * sr) :])
            self.assertGreater(c_late, c_early * 2.0, f"lpf slope={slope}")

            hpf = FilterFX(
                sr,
                mode="hpf",
                cutoff=4000.0,
                slope=slope,
                _param_envs={"cutoff": [(0.0, 4000.0), (0.4, 150.0)]},
            )
            hl, _ = hpf.process(rich, rich, n_flt)
            self.assertGreater(_spectral_centroid(hl[: int(0.1 * sr)]), _spectral_centroid(hl[int(0.3 * sr) :]) * 1.5)

        bpf = FilterFX(
            sr,
            mode="bpf",
            cutoff=300.0,
            res=0.5,
            slope=12,
            _param_envs={"cutoff": [(0.0, 300.0), (0.4, 3200.0)]},
        )
        bpl, _ = bpf.process(rich, rich, n_flt)
        self.assertGreater(_spectral_centroid(bpl[int(0.3 * sr) :]), _spectral_centroid(bpl[: int(0.1 * sr)]) * 2.5)

        # res ramp at slope=12 boosts energy around cutoff=1200 Hz
        lpf_res = FilterFX(
            sr,
            mode="lpf",
            cutoff=1200.0,
            res=0.0,
            slope=12,
            _param_envs={"res": [(0.0, 0.0), (0.4, 0.9)]},
        )
        res_l, _ = lpf_res.process(rich, rich, n_flt)
        e_early_1200 = _band_rms(res_l[: int(0.1 * sr)], 1050.0, 1350.0)
        e_late_1200 = _band_rms(res_l[int(0.3 * sr) :], 1050.0, 1350.0)
        self.assertGreater(e_late_1200, e_early_1200 * 2.0)

        # 3. EchoFX: mix ramps up wet echo level; amp cuts output
        n_echo = int(0.5 * sr)
        pulse = np.zeros(n_echo, dtype=np.float64)
        pulse[:1000] = 0.5 * np.sin(2 * math.pi * 440.0 * np.arange(1000) / sr)
        echo_dry = EchoFX(sr, phase=0.1, decay=0.8, mix=0.0, _param_envs={"mix": [(0.0, 0.0), (0.15, 0.0), (0.15, 0.9)]})
        el, _ = echo_dry.process(pulse, pulse, n_echo)
        # First echo at 0.1s has mix=0 -> silent; second echo at 0.2s has mix=0.9 -> audible!
        self.assertLess(_rms(el[int(0.10 * sr) : int(0.13 * sr)]), 1e-12)
        self.assertGreater(_rms(el[int(0.20 * sr) : int(0.23 * sr)]), 0.05)

        # 4. DistortionFX: distort ramp increases nonlinear distortion residual
        n_dist = int(0.3 * sr)
        sine_d = 0.5 * np.sin(2 * math.pi * 220.0 * np.arange(n_dist) / sr)
        dist = DistortionFX(sr, distort=0.0, mix=1.0, _param_envs={"distort": [(0.0, 0.0), (0.3, 0.9)]})
        dsl, dsr = dist.process(sine_d, sine_d, n_dist)
        r_early = compute_block_distortion_stats(sine_d, sine_d, dsl, dsr, lo=0, hi=int(0.05 * sr))[0]
        r_late = compute_block_distortion_stats(sine_d, sine_d, dsl, dsr, lo=int(0.22 * sr), hi=n_dist)[0]
        self.assertGreater(r_late, r_early * 5.0)

        # 5. PanFX: pan sweep -1 -> +1 shifts stereo balance from L-only to R-only
        n_pan = int(0.2 * sr)
        mono_s = 0.4 * np.sin(2 * math.pi * 440.0 * np.arange(n_pan) / sr)
        pan_fx = PanFX(sr, pan=-1.0, _param_envs={"pan": [(0.0, -1.0), (0.2, 1.0)]})
        pl, pr = pan_fx.process(mono_s, mono_s, n_pan)
        self.assertGreater(_rms(pl[:1000]), _rms(pr[:1000]) * 5.0)
        self.assertGreater(_rms(pr[-1000:]), _rms(pl[-1000:]) * 5.0)

        # 6. LevelFX: duplicate-beat step cuts output at exact sample
        step_f = 4000
        lvl = LevelFX(sr, amp=1.0, _param_envs={"amp": [(0.0, 1.0), (step_f / sr, 1.0), (step_f / sr, 0.0)]})
        ll_out, _ = lvl.process(mono_s, mono_s, n_pan)
        self.assertTrue(np.allclose(ll_out[:step_f], mono_s[:step_f]))
        self.assertTrue(np.allclose(ll_out[step_f:], 0.0))

        # 7. EQFX: low_shelf (starting from 0.0!), mid_gain, and high_shelf ramps shift their respective bands
        n_eq = int(0.4 * sr)
        t_eq = np.arange(n_eq, dtype=np.float64) / sr
        tri_tone = (
            0.3 * np.sin(2 * math.pi * 80.0 * t_eq)
            + 0.3 * np.sin(2 * math.pi * 1000.0 * t_eq)
            + 0.3 * np.sin(2 * math.pi * 7000.0 * t_eq)
        )
        eq_low = EQFX(sr, low_shelf=0.0, _param_envs={"low_shelf": [(0.0, 0.0), (0.4, -18.0)]})
        eql, _ = eq_low.process(tri_tone, tri_tone, n_eq)
        self.assertLess(
            _band_rms(eql[int(0.3 * sr) :], 60.0, 120.0),
            _band_rms(eql[: int(0.1 * sr)], 60.0, 120.0) * 0.35,
        )

        eq_mid = EQFX(sr, mid_gain=0.0, mid_freq=1000.0, mid_q=1.5, _param_envs={"mid_gain": [(0.0, -12.0), (0.4, 12.0)]})
        eqm, _ = eq_mid.process(tri_tone, tri_tone, n_eq)
        self.assertGreater(
            _band_rms(eqm[int(0.3 * sr) :], 850.0, 1150.0),
            _band_rms(eqm[: int(0.1 * sr)], 850.0, 1150.0) * 4.0,
        )

        eq_hi = EQFX(sr, high_shelf=0.0, _param_envs={"high_shelf": [(0.0, 0.0), (0.4, -18.0)]})
        eqh, _ = eq_hi.process(tri_tone, tri_tone, n_eq)
        self.assertLess(
            _band_rms(eqh[int(0.3 * sr) :], 5500.0, 8500.0),
            _band_rms(eqh[: int(0.1 * sr)], 5500.0, 8500.0) * 0.35,
        )

        # 8. Remaining FX classes: amp ramp to 0.0 silences tail end and mix=0 matches dry
        n_rem = int(0.2 * sr)
        rem_in = 0.4 * np.sin(2 * math.pi * 440.0 * np.arange(n_rem) / sr)
        rem_envs = {"mix": [(0.0, 0.0), (0.1, 0.0), (0.1, 1.0)], "amp": [(0.0, 1.0), (0.15, 1.0), (0.15, 0.0)]}
        for label, proc in (
            ("convolve", ConvolveFX(sr, ir="snare", _param_envs=rem_envs)),
            ("bitcrusher", BitcrusherFX(sr, bits=4, sample_rate=4000, _param_envs=rem_envs)),
            ("flanger", FlangerFX(sr, phase=0.2, _param_envs=rem_envs)),
            ("slicer", SlicerFX(sr, phase=0.04, wave="square", _param_envs=rem_envs)),
            ("sidechain", SidechainFX(sr, phase=0.05, _param_envs=rem_envs)),
            ("vowel", VowelFX(sr, vowel="a", _param_envs=rem_envs)),
            ("body", BodyFX(sr, profile="cello", _param_envs=rem_envs)),
            ("compressor", CompressorFX(sr, threshold_db=-24.0, ratio=6.0, _param_envs=rem_envs)),
        ):
            with self.subTest(fx=label):
                ol, _ = proc.process(rem_in, rem_in, n_rem)
                # First half has mix=0, amp=1 -> identical to dry input
                self.assertLess(float(np.max(np.abs(ol[: int(0.08 * sr)] - rem_in[: int(0.08 * sr)]))), 1e-12)
                # After 0.15s, amp=0 -> silent
                self.assertLess(float(np.max(np.abs(ol[int(0.16 * sr) :]))), 1e-12)

    def test_three_place_audio_timing_start_tempo_map_and_bus_fx(self):
        """Verify automated FX ramps execute at exact retimed audio timestamps in all 3 places + block continuity."""
        from monochord import tempo_map
        from monochord.dsl.fx import bus

        def _render_stereo(session_obj: Session, block_frames: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
            raw = b"".join(session_obj.backend.render_blocks(block_frames=block_frames))
            pcm = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0
            return pcm[0::2], pcm[1::2]

        prev = Session()
        try:
            # Place 1: Piece start — level amp step at beat 2 (1.0s at 120 BPM) cuts sustained tone at 1.0s
            s1 = Session()
            set_session(s1)
            use_bpm(120)
            with fx("level", amp=[(0, 1.0), (2, 1.0), (2, 0.0)]):
                play(69, synth="sine", amp=0.5, attack=0.0, sustain=4.0, release=0.0)
                sleep(4)
            l1, _ = _render_stereo(s1, block_frames=4096)
            l1_big, _ = _render_stereo(s1, block_frames=65536)
            self.assertTrue(np.array_equal(l1, l1_big))
            self.assertGreater(float(np.sqrt(np.mean(l1[int(0.2 * SR) : int(0.9 * SR)] ** 2))), 0.15)
            self.assertLess(float(np.max(np.abs(l1[int(1.05 * SR) : int(1.9 * SR)]))), 0.005)

            # Place 2: Entered mid-piece inside tempo_map (beat 2 = 1.0s @ 120 BPM, then 60 BPM -> +2 beats = 3.0s)
            s2 = Session()
            set_session(s2)
            use_bpm(120)
            sleep(2)  # 1.0s
            with tempo_map([(0, 60), (4, 60)], curve="step"):
                with fx("level", amp=[(0, 1.0), (2, 1.0), (2, 0.0)]):
                    play(69, synth="sine", amp=0.5, attack=0.0, sustain=4.0, release=0.0)
                    sleep(4)
            l2, _ = _render_stereo(s2, block_frames=4096)
            l2_big, _ = _render_stereo(s2, block_frames=65536)
            self.assertTrue(np.array_equal(l2, l2_big))
            # At t=2.0s (only 1 beat into 60 BPM tempo_map), tone MUST still be loud (not cut at 120 BPM's 2.0s!)
            self.assertGreater(float(np.sqrt(np.mean(l2[int(1.5 * SR) : int(2.8 * SR)] ** 2))), 0.15)
            # After t=3.0s (2 beats into 60 BPM tempo_map), tone MUST be cut to silence!
            self.assertLess(float(np.max(np.abs(l2[int(3.05 * SR) : int(4.5 * SR)]))), 0.005)

            # Place 3: bus(fx=...) with automated pan sweep -1 -> +1 over 2 beats (1.0s at 120 BPM)
            s3 = Session()
            set_session(s3)
            use_bpm(120)
            with bus("panned", fx=fx("pan", pan=[(0, -1.0), (2, 1.0)])):
                play(69, synth="sine", amp=0.5, attack=0.0, sustain=2.0, release=0.0)
                sleep(2)
            l3, r3 = _render_stereo(s3, block_frames=4096)
            l3_big, r3_big = _render_stereo(s3, block_frames=65536)
            self.assertTrue(np.array_equal(l3, l3_big))
            self.assertTrue(np.array_equal(r3, r3_big))
            self.assertGreater(
                float(np.sqrt(np.mean(l3[: int(0.15 * SR)] ** 2))),
                float(np.sqrt(np.mean(r3[: int(0.15 * SR)] ** 2))) * 4.0,
            )
            self.assertGreater(
                float(np.sqrt(np.mean(r3[int(0.85 * SR) : int(0.98 * SR)] ** 2))),
                float(np.sqrt(np.mean(l3[int(0.85 * SR) : int(0.98 * SR)] ** 2))) * 4.0,
            )
        finally:
            set_session(prev)

    def test_monochord_api_documents_fx_breakpoint_automation(self):
        from monochord.api_spec import build_api_spec, format_api
        from monochord.dsl.fx import _FX_PARAM_VALIDATORS

        fx_spec = build_api_spec(name="fx")
        fx_text = format_api(fx_spec)
        self.assertIn("[(beat, value), ...]", fx_spec["summary"])
        self.assertIn("0 = block entry", fx_text)
        self.assertIn("logarithmically in Hz", fx_text)

        full_units = build_api_spec(compact=False)["units"]
        self.assertIn("fx(..., param=[(beat, v), ...])", full_units)
        self.assertIn("0 = block entry", full_units["fx(..., param=[(beat, v), ...])"])

        # Every FX parameter in _FX_PARAM_VALIDATORS is marked automatable in monochord api
        for fx_name, validators in _FX_PARAM_VALIDATORS.items():
            spec = build_api_spec(name=fx_name)
            by_name = {p["name"]: p for p in spec["params"]}
            text = format_api(spec)
            for pname in validators:
                with self.subTest(fx=fx_name, param=pname):
                    self.assertIn(pname, by_name)
                    self.assertTrue(by_name[pname].get("automatable"))
            self.assertIn("automatable: [(beat, val), ...]", text)
            for pname, pinfo in by_name.items():
                if pname not in validators:
                    self.assertFalse(pinfo.get("automatable", False), f"{fx_name}.{pname}")

    def test_param_env_origin_preserved_when_start_time_pulled_earlier(self):
        """Regression: bus(fx=...) entered mid-piece after an earlier thread routed into that bus
        must anchor automation to node._own_start_time (block entry), not pulled-earlier node.start_time."""
        from monochord import tempo_map
        from monochord.backend.native.fx import EchoFX, FilterFX, FlangerFX, LevelFX, ReverbFX
        from monochord.dsl.fx import bus

        def _render_stereo(session_obj: Session, block_frames: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
            raw = b"".join(session_obj.backend.render_blocks(block_frames=block_frames))
            pcm = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0
            return pcm[0::2], pcm[1::2]

        # Direct unit checks: _eval_param_env(frames <= 0) guard & reset()/set_param_envs() separation
        for cls, kw in (
            (LevelFX, dict(amp=0.7)),
            (ReverbFX, dict(room=0.5)),
            (EchoFX, dict(phase=0.25)),
            (FlangerFX, dict(phase=0.5)),
            (FilterFX, dict(mode="lpf", cutoff=800)),
        ):
            proc = cls(
                SR,
                _start_time=0.0,
                _param_env_start_time=2.0,
                _param_envs={"amp": [(0.0, 1.0), (1.0, 0.0)]},
                **kw,
            )
            self.assertEqual(proc._initial_start_frame, 0)
            self.assertAlmostEqual(proc._param_env_start_time, 2.0)
            self.assertEqual(proc._eval_param_env("amp", 0, 0.7), (None, 0.7))
            self.assertEqual(proc._eval_param_env("amp", -5, 0.7), (None, 0.7))
            proc.set_param_envs({"amp": [(0.0, 1.0), (1.0, 0.0)]}, start_time=3.0)
            self.assertEqual(proc._initial_start_frame, 0)
            self.assertAlmostEqual(proc._param_env_start_time, 3.0)
            proc.advance_frames(4096)
            proc.reset()
            self.assertEqual(proc._current_frame, 0)
            self.assertAlmostEqual(proc._param_env_start_time, 3.0)

        prev = Session()
        try:
            # Case A: Constant 240 BPM — earlier thread routes to bus("shared") at beat 0 (t=0s);
            # main thread enters bus("shared", fx=...) at beat 4 (t=1.0s) with amp step at +2 beats (t=1.5s).
            s1 = Session()
            set_session(s1)
            use_bpm(240)

            @in_thread(name="early")
            def early_part():
                with bus("shared"):
                    play(69, synth="sine", amp=0.5, attack=0.0, sustain=8.0, release=0.0)
                    sleep(8)

            sleep(4)  # beat 4 = 1.0s
            with bus("shared", fx=fx("level", amp=[(0, 1.0), (2, 1.0), (2, 0.0)])):
                sleep(4)  # beat 8 = 2.0s

            node1 = s1._bus_fx_nodes["shared"][0]
            self.assertAlmostEqual(node1.start_time, 0.0, places=6)
            self.assertAlmostEqual(node1._own_start_time, 1.0, places=6)

            l1, _ = _render_stereo(s1, block_frames=4096)
            l1_big, _ = _render_stereo(s1, block_frames=65536)
            self.assertTrue(np.array_equal(l1, l1_big))
            # Loud before bus entry (t=0.25s), loud at t=0.75s (would be silent if anchored at t=0!),
            # loud between beat 4 and beat 6 (t=1.25s), and silent after beat 6 (t=1.53s).
            self.assertGreater(float(np.sqrt(np.mean(l1[int(0.2 * SR) : int(0.4 * SR)] ** 2))), 0.15)
            self.assertGreater(float(np.sqrt(np.mean(l1[int(0.7 * SR) : int(0.9 * SR)] ** 2))), 0.15)
            self.assertGreater(float(np.sqrt(np.mean(l1[int(1.2 * SR) : int(1.45 * SR)] ** 2))), 0.15)
            self.assertLess(float(np.max(np.abs(l1[int(1.53 * SR) : int(1.95 * SR)]))), 0.005)

            # Case B: Mid-piece tempo_map — earlier thread routes to bus("shared_tm") at beat 0;
            # beats 0..2 @ 240 BPM (0.5s), beats 2..8 @ 120 BPM (3.0s).
            # Main thread enters bus("shared_tm", fx=...) at beat 4 (t=1.5s) with amp step at +2 beats (beat 6 = t=2.5s).
            s2 = Session()
            set_session(s2)
            use_bpm(240)

            @in_thread(name="early_tm")
            def early_tm_part():
                with bus("shared_tm"):
                    play(69, synth="sine", amp=0.5, attack=0.0, sustain=8.0, release=0.0)
                    sleep(8)

            sleep(2)  # beat 2 = 0.5s
            with tempo_map([(0, 120), (6, 120)], curve="step"):
                sleep(2)  # beat 4 = 1.5s
                with bus("shared_tm", fx=fx("level", amp=[(0, 1.0), (2, 1.0), (2, 0.0)])):
                    sleep(4)  # beat 8 = 3.5s

            node2 = s2._bus_fx_nodes["shared_tm"][0]
            self.assertAlmostEqual(node2.start_time, 0.0, places=6)
            self.assertAlmostEqual(node2._own_start_time, 1.5, places=6)
            self.assertAlmostEqual(
                s2.backend._fx_processors[node2.fx_id]._param_env_start_time, 1.5, places=6
            )

            l2, _ = _render_stereo(s2, block_frames=4096)
            l2_big, _ = _render_stereo(s2, block_frames=65536)
            self.assertTrue(np.array_equal(l2, l2_big))
            # Loud at t=0.75s, t=1.75s, t=2.4s; cut cleanly after beat 6 (t=2.5s).
            self.assertGreater(float(np.sqrt(np.mean(l2[int(0.7 * SR) : int(0.9 * SR)] ** 2))), 0.15)
            self.assertGreater(float(np.sqrt(np.mean(l2[int(1.7 * SR) : int(2.4 * SR)] ** 2))), 0.15)
            self.assertLess(float(np.max(np.abs(l2[int(2.53 * SR) : int(3.4 * SR)]))), 0.005)

            # Case C: Verify stem twin FX processors also preserve _own_start_time when rendering stems
            s3 = Session()
            set_session(s3)
            use_bpm(240)

            @in_thread(name="t_a")
            def part_a():
                with bus("shared_stem"):
                    play(69, synth="sine", amp=0.35, attack=0.0, sustain=8.0, release=0.0)
                    sleep(8)

            @in_thread(name="t_b")
            def part_b():
                with bus("shared_stem"):
                    play(76, synth="sine", amp=0.35, attack=0.0, sustain=8.0, release=0.0)
                    sleep(8)

            sleep(4)  # beat 4 = 1.0s
            with bus("shared_stem", fx=fx("level", amp=[(0, 1.0), (2, 1.0), (2, 0.0)])):
                sleep(4)

            with tempfile.TemporaryDirectory() as tmpdir:
                out_wav = os.path.join(tmpdir, "mix.wav")
                stem_a_wav = os.path.join(tmpdir, "stems", "t_a.wav")
                stem_b_wav = os.path.join(tmpdir, "stems", "t_b.wav")
                s3.backend.render_wav(out_wav, stem_targets={"t_a": stem_a_wav, "t_b": stem_b_wav})
                import wave
                with wave.open(stem_a_wav, "rb") as wf:
                    raw_stem = wf.readframes(wf.getnframes())
                st_pcm = np.frombuffer(raw_stem, dtype="<i2").astype(np.float64) / 32767.0
                st_l = st_pcm[0::2]
                self.assertGreater(float(np.sqrt(np.mean(st_l[int(0.7 * SR) : int(1.4 * SR)] ** 2))), 0.1)
                self.assertLess(float(np.max(np.abs(st_l[int(1.53 * SR) : int(1.95 * SR)]))), 0.005)
        finally:
            set_session(prev)


class TestFXAutomationEndToEnd(unittest.TestCase):
    """Priority 2.3: End-to-end FX automation across piece start, mid-piece tempo_map, and bus(fx=...)."""

    @staticmethod
    def _read_wav_left(path: str) -> np.ndarray:
        with wave.open(path, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            nch = wf.getnchannels()
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0
        return pcm[0::nch]

    @staticmethod
    def _rms(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0

    @staticmethod
    def _band_rms(x: np.ndarray, f_lo: float, f_hi: float) -> float:
        spec = np.fft.rfft(x * np.hanning(len(x)))
        freqs = np.fft.rfftfreq(len(x), d=1.0 / SR)
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        return float(np.sqrt(np.mean(np.abs(spec[mask]) ** 2)))

    @staticmethod
    def _spectral_centroid(x: np.ndarray) -> float:
        mag = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        freqs = np.fft.rfftfreq(len(x), d=1.0 / SR)
        denom = float(np.sum(mag))
        return float(np.sum(freqs * mag) / denom) if denom > 1e-12 else 0.0

    @staticmethod
    def _render_stereo_blocks(session_obj: Session, block_frames: int = 4096):
        raw = b"".join(session_obj.backend.render_blocks(block_frames=block_frames))
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0
        return pcm[0::2], pcm[1::2]

    def test_send_bus_reverb_damp_mix_piece_start_stems_and_reproducibility(self):
        from monochord.check import check_script
        from monochord.render import render_script

        def _make_script(out_wav: str, damp_expr: str) -> str:
            return (
                "from monochord import *\n"
                f"with run_track({out_wav!r}, play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with bus(\n"
                "        'hall',\n"
                f"        fx=fx('reverb', room=0.85, damp={damp_expr}, mix=[(0, 1.0), (4, 1.0), (4, 0.0)]),\n"
                "        send=0.4,\n"
                "    ):\n"
                "        play('C5', synth='saw', attack=0.005, sustain=0.25, release=0.05, amp=0.4)\n"
                "        sleep(4)\n"
                "    sleep(1)\n"
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            auto_script = os.path.join(tmpdir, "auto_hall.py")
            wav_a = os.path.join(tmpdir, "auto_a.wav")
            wav_b = os.path.join(tmpdir, "auto_b.wav")
            stems_a = os.path.join(tmpdir, "stems_a")
            stems_b = os.path.join(tmpdir, "stems_b")
            with open(auto_script, "w", encoding="utf-8") as f:
                f.write(_make_script(wav_a, "[(0, 0.2), (4, 0.95)]"))

            # 1. check --audio succeeds with zero warnings
            chk = check_script(auto_script, analyze_audio=True)
            self.assertTrue(chk["ok"], chk)
            self.assertEqual(chk["warnings"], [])

            # 2. Deterministic byte-identical WAV & stem_hall.wav for same seed
            rnd_a = render_script(auto_script, output=wav_a, stems_dir=stems_a, seed=42, lufs=False, no_backup=True, no_midi=True)
            rnd_b = render_script(auto_script, output=wav_b, stems_dir=stems_b, seed=42, lufs=False, no_backup=True, no_midi=True)
            self.assertTrue(rnd_a["ok"], rnd_a)
            self.assertTrue(rnd_b["ok"], rnd_b)

            stem_hall_a = os.path.join(stems_a, "stem_hall.wav")
            stem_hall_b = os.path.join(stems_b, "stem_hall.wav")
            self.assertTrue(os.path.isfile(stem_hall_a), os.listdir(stems_a))
            self.assertTrue(os.path.isfile(stem_hall_b), os.listdir(stems_b))

            with open(wav_a, "rb") as fa, open(wav_b, "rb") as fb:
                self.assertEqual(fa.read(), fb.read())
            with open(stem_hall_a, "rb") as fa, open(stem_hall_b, "rb") as fb:
                self.assertEqual(fa.read(), fb.read())

            # 3. Stem and master have audible reverb tail before beat 4 (1.0s) and silence after beat 4
            mix_l = self._read_wav_left(wav_a)
            hall_l = self._read_wav_left(stem_hall_a)
            self.assertGreater(self._rms(hall_l[int(0.3 * SR) : int(0.9 * SR)]), 0.008)
            self.assertLess(float(np.max(np.abs(hall_l[int(1.03 * SR) : int(1.22 * SR)]))), 0.002)
            self.assertLess(float(np.max(np.abs(mix_l[int(1.03 * SR) : int(1.22 * SR)]))), 0.002)

            # 4. Automated damp [(0, 0.2), (4, 0.95)] measurably darkens HF tail vs constant damp=0.2
            base_script = os.path.join(tmpdir, "base_hall.py")
            wav_base = os.path.join(tmpdir, "base.wav")
            stems_base = os.path.join(tmpdir, "stems_base")
            with open(base_script, "w", encoding="utf-8") as f:
                f.write(_make_script(wav_base, "0.2"))
            rnd_base = render_script(base_script, output=wav_base, stems_dir=stems_base, seed=42, lufs=False, no_backup=True, no_midi=True)
            self.assertTrue(rnd_base["ok"], rnd_base)
            hall_base_l = self._read_wav_left(os.path.join(stems_base, "stem_hall.wav"))
            hf_auto = self._band_rms(hall_l[int(0.6 * SR) : int(0.95 * SR)], 4000.0, 10000.0)
            hf_base = self._band_rms(hall_base_l[int(0.6 * SR) : int(0.95 * SR)], 4000.0, 10000.0)
            self.assertLess(hf_auto, hf_base * 0.65)

    def test_send_bus_reverb_damp_mix_mid_piece_tempo_map(self):
        from monochord import tempo_map
        from monochord.dsl.fx import bus

        def _build_session(damp_val):
            s = Session()
            set_session(s)
            use_bpm(240)
            sleep(2)  # beat 2 -> t = 0.5s
            with tempo_map([(0, 120), (4, 180)], curve="linear"):
                with bus(
                    "hall",
                    fx=fx("reverb", room=0.9, damp=damp_val, mix=[(0, 1.0), (4, 1.0), (4, 0.0)]),
                    send=0.45,
                ):
                    play("C5", synth="saw", attack=0.005, sustain=0.25, release=0.05, amp=0.4)
                    sleep(2)
                    play("G5", synth="saw", attack=0.005, sustain=0.25, release=0.05, amp=0.4)
                    sleep(2)
            sleep(1)
            s.backend.target_length_seconds = s.clock.logical_seconds
            s.backend.tail_mode = "cut"
            return s

        prev = Session()
        try:
            s_auto = _build_session([(0, 0.2), (4, 0.95)])
            t_cut = s_auto.clock.beat_to_seconds(6.0)
            expected_t_cut = 0.5 + 4.0 * 60.0 / (180.0 - 120.0) * math.log(180.0 / 120.0)
            self.assertAlmostEqual(t_cut, expected_t_cut, places=4)

            # Block continuity on mid-piece tempo_map send bus (4096 vs 20480 share first_blk=20480 at t=0.5s)
            l_4k, r_4k = self._render_stereo_blocks(s_auto, block_frames=4096)
            l_big, r_big = self._render_stereo_blocks(s_auto, block_frames=20480)
            self.assertTrue(np.array_equal(l_4k, l_big))
            self.assertTrue(np.array_equal(r_4k, r_big))

            with tempfile.TemporaryDirectory() as tmpdir:
                mix_auto_wav = os.path.join(tmpdir, "mix_auto.wav")
                hall_auto_wav = os.path.join(tmpdir, "stem_hall_auto.wav")
                s_auto.backend.render_wav(mix_auto_wav, stem_targets={"stem_hall": hall_auto_wav})

                s_base = _build_session(0.2)
                mix_base_wav = os.path.join(tmpdir, "mix_base.wav")
                hall_base_wav = os.path.join(tmpdir, "stem_hall_base.wav")
                s_base.backend.render_wav(mix_base_wav, stem_targets={"stem_hall": hall_base_wav})

                mix_l = self._read_wav_left(mix_auto_wav)
                hall_l = self._read_wav_left(hall_auto_wav)
                hall_base_l = self._read_wav_left(hall_base_wav)

            # Past constant-240-BPM cut (t=1.5s) but before retimed t_cut (~2.12s): tail MUST still be audible
            self.assertGreater(self._rms(hall_l[int(1.55 * SR) : int(1.75 * SR)]), 0.006)
            self.assertGreater(self._rms(mix_l[int(1.55 * SR) : int(1.75 * SR)]), 0.006)

            # Just before retimed t_cut: tail is audible AND HF-damped vs constant damp=0.2
            pre_lo = int((t_cut - 0.25) * SR)
            pre_hi = int((t_cut - 0.03) * SR)
            self.assertGreater(self._rms(hall_l[pre_lo:pre_hi]), 0.004)
            hf_auto = self._band_rms(hall_l[pre_lo:pre_hi], 4000.0, 10000.0)
            hf_base = self._band_rms(hall_base_l[pre_lo:pre_hi], 4000.0, 10000.0)
            self.assertLess(hf_auto, hf_base * 0.65)

            # Just after retimed t_cut: both stem_hall and master drop cleanly to silence
            post_lo = int((t_cut + 0.03) * SR)
            post_hi = int((t_cut + 0.22) * SR)
            self.assertLess(float(np.max(np.abs(hall_l[post_lo:post_hi]))), 0.002)
            self.assertLess(float(np.max(np.abs(mix_l[post_lo:post_hi]))), 0.002)
        finally:
            set_session(prev)

    def test_insert_and_chained_bus_fx_with_mid_piece_tempo_map(self):
        from monochord import tempo_map
        from monochord.check import check_script
        from monochord.dsl.fx import bus

        prev = Session()
        try:
            # 1. Insert bus(fx=...) inside mid-piece ritardando tempo_map
            s_ins = Session()
            set_session(s_ins)
            use_bpm(240)
            sleep(2)  # beat 2 -> t_start = 0.5s
            with tempo_map([(0, 240), (4, 120)], curve="linear"):
                with bus(
                    "pad",
                    fx=fx("lpf", cutoff=[(0, "300hz"), (4, "4500hz")], res=[(0, 0.1), (4, 0.4)]),
                ):
                    play("C3", synth="saw", attack=0.01, sustain=4.0, release=0.05, amp=0.4)
                    sleep(4)
            t_start = s_ins.clock.beat_to_seconds(2.0)
            t_end = s_ins.clock.beat_to_seconds(6.0)
            self.assertAlmostEqual(t_start, 0.5, places=5)
            self.assertAlmostEqual(t_end, 0.5 + 4.0 * 60.0 / 120.0 * math.log(240.0 / 120.0), places=4)

            l_ins, r_ins = self._render_stereo_blocks(s_ins, block_frames=4096)
            l_ins_big, r_ins_big = self._render_stereo_blocks(s_ins, block_frames=65536)
            self.assertTrue(np.array_equal(l_ins, l_ins_big))
            self.assertTrue(np.array_equal(r_ins, r_ins_big))

            c_early = self._spectral_centroid(l_ins[int((t_start + 0.10) * SR) : int((t_start + 0.22) * SR)])
            # At t=1.4..1.5s, un-retimed 240 BPM (t_end=1.5s) would already be fully open; ritardando is still rising
            c_mid = self._spectral_centroid(l_ins[int(1.4 * SR) : int(1.5 * SR)])
            c_late = self._spectral_centroid(l_ins[int((t_end - 0.20) * SR) : int((t_end - 0.08) * SR)])
            self.assertGreater(c_mid, c_early * 1.5)
            self.assertGreater(c_late, c_mid * 1.25)
            self.assertGreater(c_late, c_early * 2.5)

            # 2. Chained bus(fx=[fx("lpf", cutoff=...), fx("reverb", damp=..., mix=...)]) inside mid-piece accelerando
            s_ch = Session()
            set_session(s_ch)
            use_bpm(240)
            sleep(2)  # beat 2 -> t_start = 0.5s
            with tempo_map([(0, 120), (4, 240)], curve="linear"):
                with bus(
                    "chain",
                    fx=[
                        fx("lpf", cutoff=[(0, "300hz"), (2, "4500hz")]),
                        fx(
                            "reverb",
                            room=0.85,
                            damp=[(0, 0.2), (4, 0.95)],
                            mix=[(0, 0.5), (4, 0.5), (4, 0.0)],
                        ),
                    ],
                ):
                    play("C4", synth="saw", attack=0.01, sustain=1.85, release=0.1, amp=0.35)
                    sleep(4)
            sleep(1)
            s_ch.backend.target_length_seconds = s_ch.clock.logical_seconds
            s_ch.backend.tail_mode = "cut"

            t_b0 = s_ch.clock.beat_to_seconds(2.0)
            t_b2 = s_ch.clock.beat_to_seconds(4.0)
            t_b4 = s_ch.clock.beat_to_seconds(6.0)
            chain_nodes = s_ch._bus_fx_nodes["chain"]
            self.assertEqual(len(chain_nodes), 2)
            self.assertAlmostEqual(chain_nodes[0].params["_param_envs"]["cutoff"][1][0], t_b2 - t_b0, places=5)
            self.assertAlmostEqual(chain_nodes[1].params["_param_envs"]["damp"][1][0], t_b4 - t_b0, places=5)
            self.assertAlmostEqual(chain_nodes[1].params["_param_envs"]["mix"][2][0], t_b4 - t_b0, places=5)

            l_ch, r_ch = self._render_stereo_blocks(s_ch, block_frames=4096)
            l_ch_big, r_ch_big = self._render_stereo_blocks(s_ch, block_frames=20480)
            self.assertTrue(np.array_equal(l_ch, l_ch_big))
            self.assertTrue(np.array_equal(r_ch, r_ch_big))

            # First FX (lpf) sweeps centroid upward across beats 0..2
            c_ch_early = self._spectral_centroid(l_ch[int((t_b0 + 0.10) * SR) : int((t_b0 + 0.22) * SR)])
            c_ch_b2 = self._spectral_centroid(l_ch[int((t_b2 - 0.22) * SR) : int((t_b2 - 0.08) * SR)])
            self.assertGreater(c_ch_b2, c_ch_early * 2.0)

            # Second FX (reverb) sustains wet tail after note ends and carves cleanly to silence at retimed beat 4
            self.assertGreater(self._rms(l_ch[int((t_b4 - 0.25) * SR) : int((t_b4 - 0.04) * SR)]), 0.008)
            self.assertLess(
                float(np.max(np.abs(l_ch[int((t_b4 + 0.03) * SR) : int((t_b4 + 0.22) * SR)]))),
                0.002,
            )

            # Verify chained bus tempo_map script passes check --audio with zero warnings
            with tempfile.TemporaryDirectory() as tmpdir:
                p = os.path.join(tmpdir, "chained_bus_tm.py")
                with open(p, "w", encoding="utf-8") as f:
                    f.write(
                        "from monochord import *\n"
                        "with run_track(None, play_after=False, tail='cut'):\n"
                        "    use_bpm(240)\n"
                        "    sleep(2)\n"
                        "    with tempo_map([(0, 120), (4, 240)], curve='linear'):\n"
                        "        with bus(\n"
                        "            'chain',\n"
                        "            fx=[\n"
                        "                fx('lpf', cutoff=[(0, '300hz'), (2, '4500hz')]),\n"
                        "                fx('reverb', room=0.85, damp=[(0, 0.2), (4, 0.95)], mix=[(0, 0.5), (4, 0.5), (4, 0.0)]),\n"
                        "            ],\n"
                        "        ):\n"
                        "            play('C4', synth='saw', attack=0.01, sustain=1.85, release=0.1, amp=0.35)\n"
                        "            sleep(4)\n"
                        "    sleep(1)\n"
                    )
                chk = check_script(p, analyze_audio=True)
                self.assertTrue(chk["ok"], chk)
                self.assertEqual(chk["warnings"], [])
        finally:
            set_session(prev)

    def test_slicer_wave_validation_and_distinct_shapes(self):
        """SlicerFX and fx('slicer') validate wave loudly and render distinct square/sine/tri/saw shapes."""
        from monochord.check import check_script

        n = 400
        in_buf = np.ones(n, dtype=np.float64)

        # 1. Invalid values raise loud ValueError naming bad value and valid choices
        for bad in ("bogus_wave", "", ":unknown", 99, -1, 4, True, False, 0.5, 0.0, None):
            with self.subTest(bad_wave=bad):
                with self.assertRaises(ValueError) as ctx:
                    SlicerFX(SR, phase=n / SR, wave=bad, mix=1.0)
                msg = str(ctx.exception)
                self.assertIn(repr(bad), msg)
                for valid_name in ("square", "sine", "tri", "saw"):
                    self.assertIn(valid_name, msg)

        # 2. Invalid values fail loudly in fx('slicer') and bus(fx=...) during dry-run check & check --audio
        with tempfile.TemporaryDirectory() as tmpdir:
            for idx, snippet in enumerate((
                'with fx("slicer", phase=0.2, wave="bogus_wave", mix=1.0):\n'
                '        play("A3", synth="sine", sustain=0.5, release=0.0, amp=0.4)\n'
                '        sleep(0.5)\n',
                'with fx("slicer", phase=0.2, wave=99, mix=1.0):\n'
                '        play("A3", synth="sine", sustain=0.5, release=0.0, amp=0.4)\n'
                '        sleep(0.5)\n',
                'with bus("sl", fx=fx("slicer", phase=0.2, wave=True, mix=1.0)):\n'
                '        play("A3", synth="sine", sustain=0.5, release=0.0, amp=0.4)\n'
                '        sleep(0.5)\n',
                'with fx("slicer", phase=0.2, wave=["square", "sine"], mix=1.0):\n'
                '        play("A3", synth="sine", sustain=0.5, release=0.0, amp=0.4)\n'
                '        sleep(0.5)\n',
            )):
                p = os.path.join(tmpdir, f"bad_slicer_{idx}.py")
                with open(p, "w", encoding="utf-8") as f:
                    f.write(
                        "from monochord import *\n"
                        "with run_track(None, play_after=False):\n"
                        "    use_bpm(60)\n"
                        f"    {snippet}"
                    )
                for analyze_audio in (False, True):
                    with self.subTest(case=idx, analyze_audio=analyze_audio):
                        res = check_script(p, analyze_audio=analyze_audio)
                        self.assertFalse(res["ok"], res)
                        self.assertTrue(res["errors"], res)
                        err_text = " ".join(str(e) for e in res["errors"])
                        self.assertIn("square", err_text)

        # 3. Alias equivalence for each canonical shape
        alias_groups = [
            ("square", [0, "square", "gate", ":square", "SQUARE", ":gate"]),
            ("sine", [1, "sine", ":sine", "SINE"]),
            ("tri", [2, "tri", "triangle", ":tri", "TRIANGLE"]),
            ("saw", [3, "saw", ":saw", "SAW"]),
        ]
        rendered = {}
        for canon, aliases in alias_groups:
            ref_proc = SlicerFX(SR, phase=n / SR, pulse_width=0.5, wave=canon, mix=1.0)
            ref_l, _ = ref_proc.process(in_buf, in_buf, n)
            rendered[canon] = ref_l
            for al in aliases:
                with self.subTest(canon=canon, alias=al):
                    p = SlicerFX(SR, phase=n / SR, pulse_width=0.5, wave=al, mix=1.0)
                    out_l, _ = p.process(in_buf, in_buf, n)
                    self.assertTrue(np.array_equal(out_l, ref_l))

        # 4. Every distinct canonical waveform produces genuinely distinct output
        shapes = list(rendered.keys())
        for i in range(len(shapes)):
            for j in range(i + 1, len(shapes)):
                a, b = shapes[i], shapes[j]
                with self.subTest(pair=(a, b)):
                    max_diff = float(np.max(np.abs(rendered[a] - rendered[b])))
                    self.assertGreater(max_diff, 0.09, f"{a} and {b} collapsed (max_diff={max_diff})")

        # 5. Exact waveform sample checks at key cycle positions (n=400 -> idx 0, 50, 100, 200, 300)
        self.assertAlmostEqual(float(rendered["square"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(rendered["square"][200]), 0.0, places=6)
        self.assertAlmostEqual(float(rendered["sine"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(rendered["sine"][100]), 0.5, places=6)
        self.assertAlmostEqual(float(rendered["sine"][200]), 0.0, places=6)
        self.assertAlmostEqual(float(rendered["tri"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(rendered["tri"][50]), 0.75, places=6)
        self.assertAlmostEqual(float(rendered["tri"][100]), 0.5, places=6)
        self.assertAlmostEqual(float(rendered["tri"][200]), 0.0, places=6)
        self.assertAlmostEqual(float(rendered["tri"][300]), 0.5, places=6)
        self.assertAlmostEqual(float(rendered["saw"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(rendered["saw"][100]), 0.75, places=6)
        self.assertAlmostEqual(float(rendered["saw"][200]), 0.5, places=6)
        self.assertAlmostEqual(float(rendered["saw"][300]), 0.25, places=6)


if __name__ == "__main__":
    unittest.main()
