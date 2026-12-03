"""Parity and continuity test matrix:
1. Stems summation equals the mix within the limiter's linear region.
2. Excerpt renders equal the exact slice of the full render.
3. Synth loudness parity within +-2 dB of sine and stability across MIDI range.
4. Block continuity across 4096-frame render boundaries.
"""

import array
import math
import os
import tempfile
import unittest
import wave

import numpy as np

from monochord.backend.base import FXNode, NoteEvent
from monochord.backend.native import oscillators
from monochord.backend.native.engine import NativeSynthBackend
from monochord.core.notes import midi_to_hz


def _read_wav_pcm(path: str) -> array.array:
    with wave.open(path, "rb") as w:
        raw = w.readframes(w.getnframes())
    arr = array.array("h")
    arr.frombytes(raw)
    return arr


class TestParity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_stems_sum_to_mix(self):
        b = NativeSynthBackend()
        b.schedule_note(NoteEvent("saw", 60, 0.0, amp=0.2, attack=0.01, release=0.1, source="main", seed=10))
        b.schedule_note(NoteEvent("pluck", 50, 0.05, amp=0.2, attack=0.01, release=0.1, source="bass", seed=20))
        b.schedule_note(NoteEvent("noise", 70, 0.02, amp=0.1, attack=0.01, release=0.1, source="main", seed=30))

        mix_path = os.path.join(self.tmp.name, "mix.wav")
        main_path = os.path.join(self.tmp.name, "main.wav")
        bass_path = os.path.join(self.tmp.name, "bass.wav")

        b.render_wav(mix_path)
        b.render_stem(main_path, "main")
        b.render_stem(bass_path, "bass")

        mix_arr = _read_wav_pcm(mix_path)
        main_arr = _read_wav_pcm(main_path)
        bass_arr = _read_wav_pcm(bass_path)

        self.assertEqual(len(mix_arr), len(main_arr))
        self.assertEqual(len(mix_arr), len(bass_arr))
        stem_sum = [m + bs for m, bs in zip(main_arr, bass_arr)]
        diff = max(abs(s - m) for s, m in zip(stem_sum, mix_arr))
        # With independent per-stream TPDF dither on 16-bit PCM, 2 stems + master differ by <= 4 LSB;
        # verify exact float32 stem summing below as well.
        self.assertLessEqual(diff, 4)

        b.set_audio_format("float32")
        mix_f32_path = os.path.join(self.tmp.name, "mix_f32.wav")
        main_f32_path = os.path.join(self.tmp.name, "main_f32.wav")
        bass_f32_path = os.path.join(self.tmp.name, "bass_f32.wav")
        b.render_wav(mix_f32_path)
        b.render_stem(main_f32_path, "main")
        b.render_stem(bass_f32_path, "bass")
        from monochord.loudness import WavStreamReader
        with WavStreamReader(mix_f32_path) as r_mix, WavStreamReader(main_f32_path) as r_m, WavStreamReader(bass_f32_path) as r_b:
            ch_mix = r_mix.read_all_channels()
            ch_m = r_m.read_all_channels()
            ch_b = r_b.read_all_channels()
        for c in (0, 1):
            self.assertLess(float(np.max(np.abs((ch_m[c] + ch_b[c]) - ch_mix[c]))), 1e-6)

    def test_stems_sum_with_sidechain(self):
        b = NativeSynthBackend()
        node = FXNode(
            fx_id="sc1",
            name="sidechain",
            start_time=0.0,
            params={"trigger": "drums", "duck_db": -12.0, "attack": 0.005, "release": 0.05},
        )
        b.register_fx(node)
        b.schedule_note(NoteEvent("sine", 55, 0.02, amp=0.25, attack=0.001, release=0.08, source="drums", seed=1))
        b.schedule_note(NoteEvent("saw", 45, 0.0, amp=0.2, attack=0.01, release=0.15, source="bass", fx_id="sc1", seed=2))
        b.end_fx("sc1", 0.2)

        mix_path = os.path.join(self.tmp.name, "sc_mix.wav")
        drums_path = os.path.join(self.tmp.name, "sc_drums.wav")
        bass_path = os.path.join(self.tmp.name, "sc_bass.wav")

        b.render_wav(mix_path)
        b.render_stem(drums_path, "drums")
        b.render_stem(bass_path, "bass")

        mix_arr = _read_wav_pcm(mix_path)
        drums_arr = _read_wav_pcm(drums_path)
        bass_arr = _read_wav_pcm(bass_path)

        self.assertEqual(len(mix_arr), len(drums_arr))
        self.assertEqual(len(mix_arr), len(bass_arr))
        stem_sum = [d + bs for d, bs in zip(drums_arr, bass_arr)]
        diff = max(abs(s - m) for s, m in zip(stem_sum, mix_arr))
        self.assertLessEqual(diff, 4)

    def test_excerpt_render_equals_slice_of_full_render(self):
        b = NativeSynthBackend()
        b.schedule_note(NoteEvent("saw", 60, 0.0, amp=0.2, attack=0.01, release=0.1, seed=10))
        b.schedule_note(NoteEvent("pluck", 50, 0.05, amp=0.2, attack=0.01, release=0.1, seed=20))

        full_path = os.path.join(self.tmp.name, "full.wav")
        excerpt_path = os.path.join(self.tmp.name, "excerpt.wav")

        b.render_wav(full_path)
        from_sec, to_sec = 0.05, 0.12
        b.render_wav(excerpt_path, from_seconds=from_sec, to_seconds=to_sec)

        full_arr = _read_wav_pcm(full_path)
        excerpt_arr = _read_wav_pcm(excerpt_path)

        sr = 44100
        start_frame = int(round(from_sec * sr))
        end_frame = int(round(to_sec * sr))
        full_slice = full_arr[start_frame * 2 : end_frame * 2]

        self.assertEqual(len(excerpt_arr), len(full_slice))
        diff = max(abs(e - f) for e, f in zip(excerpt_arr, full_slice))
        self.assertLessEqual(diff, 1)

    def test_all_synths_loudness_within_2db_of_sine(self):
        """Every synth must be within +-2 dB of sine at amp=0.5 across C3, C4, and C5 (first 0.5 s for decaying synths)."""
        synths = list(oscillators.SYNTH_PARAMS)
        decaying_synths = {"pluck", "piano"}

        def measure_synth_rms(synth: str, pitch: int, **extra):
            freq = midi_to_hz(pitch)
            frames = 44100 // 2 if synth in decaying_synths else 44100 // 4
            osc = oscillators.Oscillator(synth, freq=freq, **extra)
            samples = osc.render_array(frames) * 0.5
            rms = float(np.sqrt(np.mean(samples * samples)))
            return 20.0 * math.log10(max(1e-9, rms))

        pitches = [("C3", 48), ("C4", 60), ("C5", 72)]
        sine_ref = {name: measure_synth_rms("sine", midi) for name, midi in pitches}

        for s in synths:
            if s == "formant":
                combos = (
                    [(v, None) for v in ("a", "e", "i", "o", "u")]
                    + [(v, "voice") for v in ("a", "e", "i", "o", "u")]
                    + [("a", b) for b in oscillators.BODY_PROFILES if b != "voice"]
                )
            else:
                combos = [(None, None)]
            for v, body in combos:
                kw = {}
                if v:
                    kw["vowel"] = v
                if body:
                    kw["body"] = body
                if v and body:
                    sub_desc = f"{s} (vowel={v}, body={body})"
                elif v:
                    sub_desc = f"{s} (vowel={v})"
                else:
                    sub_desc = s
                for pitch_name, midi in pitches:
                    with self.subTest(synth=sub_desc, pitch=pitch_name):
                        s_db = measure_synth_rms(s, midi, **kw)
                        ref_db = sine_ref[pitch_name]
                        diff = abs(s_db - ref_db)
                        self.assertLessEqual(
                            diff,
                            2.0,
                            f"{sub_desc} at {pitch_name} ({s_db:.2f} dB) differs from sine ({ref_db:.2f} dB) by {diff:.2f} dB (> 2.0 dB)",
                        )

    def test_all_synths_stability_across_midi_range(self):
        """No synth waveform may peak above 1.5 across MIDI 12..127 at amp=1.0."""
        synths = list(oscillators.SYNTH_PARAMS)
        dense_and_sparse_notes = [*range(12, 37), *range(42, 96, 8), *range(96, 128)]
        medium_notes = [*range(12, 37, 2), *range(42, 96, 8), *range(96, 128, 2), 127]
        sparse_notes = [*range(12, 37, 4), *range(48, 96, 12), *range(96, 128, 4), 127]
        for s in synths:
            if s == "formant":
                combos = [(v, None) for v in ("a", "e", "i", "o", "u")] + [("a", "voice")]
            else:
                combos = [(None, None)]
            for v, body in combos:
                if v in (None, "a") and body is None:
                    notes = dense_and_sparse_notes if s in ("formant", "pluck") else medium_notes
                else:
                    notes = sparse_notes
                for midi_note in notes:
                    freq = midi_to_hz(midi_note)
                    kw = {}
                    if v:
                        kw["vowel"] = v
                    if body:
                        kw["body"] = body
                    osc = oscillators.Oscillator(s, freq=freq, **kw)
                    samples = osc.render_array(4410 if midi_note < 36 else 2048)
                    self.assertTrue(bool(np.all(np.isfinite(samples))))
                    peak = float(np.max(np.abs(samples)))
                    self.assertLessEqual(
                        peak,
                        1.5,
                        f"Synth {s} (vowel={v}, body={body}) peak {peak:.4f} exceeded 1.5 at MIDI {midi_note} ({freq:.1f} Hz)",
                    )

    def test_rendered_notes_loudness_within_2db_of_sine(self):
        """Rendered notes through NativeSynthBackend must be within +-2 dB of sine at amp=0.5."""
        synths = list(oscillators.SYNTH_PARAMS)

        def render_note_rms(synth: str, **extra):
            b = NativeSynthBackend()
            b.schedule_note(NoteEvent(synth, midi_to_hz(48), 0.0, amp=0.5, attack=0.01, release=0.5, seed=1, extra_params=extra if extra else None))
            b.schedule_note(NoteEvent(synth, midi_to_hz(72), 0.5, amp=0.5, attack=0.01, release=0.5, seed=1, extra_params=extra if extra else None))
            pcm = b.render_pcm()
            floats = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32767.0
            rms = float(np.sqrt(np.mean(floats * floats)))
            return 20.0 * math.log10(max(1e-9, rms))

        sine_rms = render_note_rms("sine")
        for s in synths:
            vowels = ["a", "e", "i", "o", "u"] if s == "formant" else [None]
            bodies = [None, "voice"] if s == "formant" else [None]
            for v in vowels:
                for body in bodies:
                    kw = {}
                    if v:
                        kw["vowel"] = v
                    if body:
                        kw["body"] = body
                    if v and body:
                        sub_desc = f"{s} (vowel={v}, body={body})"
                    elif v:
                        sub_desc = f"{s} (vowel={v})"
                    else:
                        sub_desc = s
                    with self.subTest(synth=sub_desc):
                        rms = render_note_rms(s, **kw)
                        diff = abs(rms - sine_rms)
                        self.assertLessEqual(
                            diff,
                            2.0,
                            f"Rendered note {sub_desc} ({rms:.2f} dB) differs from sine ({sine_rms:.2f} dB) by {diff:.2f} dB (> 2.0 dB)",
                        )


class TestBlockContinuity(unittest.TestCase):
    """Oscillators keep their state across render calls (the engine renders in 4096-frame blocks)."""

    def _assert_chunked_equals_single(self, synth, **kw):
        freq = midi_to_hz(57)
        single = oscillators.Oscillator(synth, freq=freq, **kw).render_array(3 * 4096)
        chunked_osc = oscillators.Oscillator(synth, freq=freq, **kw)
        chunked = np.concatenate([chunked_osc.render_array(4096) for _ in range(3)])
        diff = float(np.max(np.abs(single - chunked)))
        self.assertLess(diff, 1e-9, f"{synth} {kw}: block boundary changes the output by {diff:.4f}")

    def test_every_synth_is_block_continuous(self):
        for synth in [*oscillators.SYNTH_PARAMS, "pulse"]:
            vowels = ["a", "e", "i", "o", "u"] if synth == "formant" else [None]
            bodies = [None, "voice"] if synth == "formant" else [None]
            for v in vowels:
                for body in bodies:
                    kw = {}
                    if v:
                        kw["vowel"] = v
                    if body:
                        kw["body"] = body
                    with self.subTest(synth=synth, vowel=v, body=body):
                        self._assert_chunked_equals_single(synth, **kw)

    def test_fm_mod_envelope_is_block_continuous(self):
        self._assert_chunked_equals_single("fm", mod_index=1.5, mod_index_peak=8.0, mod_decay=0.12)
        self._assert_chunked_equals_single("formant", vowel="e", target_vowel="i", vowel_dur=0.2, body="voice")

    def test_pluck_decay_is_block_continuous(self):
        self._assert_chunked_equals_single("pluck", pluck_decay=0.8)
        freq_c7 = midi_to_hz(96)
        single = oscillators.Oscillator("pluck", freq=freq_c7, pluck_decay=1.5).render_array(3 * 4096)
        chunked_osc = oscillators.Oscillator("pluck", freq=freq_c7, pluck_decay=1.5)
        chunked = np.concatenate([chunked_osc.render_array(4096) for _ in range(3)])
        diff = float(np.max(np.abs(single - chunked)))
        self.assertLess(diff, 1e-9)

    def test_breakpoint_envelopes_block_continuity_and_numpy_parity(self):
        from monochord.backend.base import SampleEvent
        from monochord.backend.native.engine import _SampleVoice, _Voice

        sr = 44100
        freq_env = [(0.0, 220.0), (0.08, 330.0), (0.18, 440.0)]
        for synth in ["sine", "saw", "square", "tri", "dsaw", "pulse", "fm", "formant", "additive", "piano", "pluck"]:
            kw = {"freq_env": freq_env, "vibrato_rate": 5.0, "vibrato_depth": 0.2, "seed": 17}
            if synth == "formant":
                kw["vowel_env"] = [(0.0, "u"), (0.09, "o"), (0.18, "a")]
                kw["body"] = "voice"
            with self.subTest(synth=synth):
                s_np = oscillators.Oscillator(synth, freq=220.0, **kw).render_array(3 * 4096)
                c_np_osc = oscillators.Oscillator(synth, freq=220.0, **kw)
                c_np = np.concatenate([c_np_osc.render_array(4096) for _ in range(3)])
                self.assertLess(float(np.max(np.abs(s_np - c_np))), 1e-9)

        # _Voice block continuity with freq_env, amp_env, pan_env, cutoff_env
        ev = NoteEvent(
            "saw",
            220.0,
            0.0,
            amp=0.8,
            attack=0.01,
            sustain=0.22,
            release=0.05,
            cutoff=400.0,
            res=0.6,
            freq_env=[(0.0, 220.0), (0.10, 330.0), (0.20, 440.0)],
            amp_env=[(0.0, 0.2), (0.12, 0.8), (0.24, 0.3)],
            pan_env=[(0.0, -0.8), (0.12, 0.0), (0.24, 0.8)],
            cutoff_env=[(0.0, 350.0), (0.12, 3200.0), (0.24, 700.0)],
        )
        v_single = _Voice(ev, 0, sr, seed=11)
        total = v_single.env.total
        bl1 = np.zeros(total, dtype=np.float64)
        br1 = np.zeros(total, dtype=np.float64)
        v_single.mix_into(bl1, br1, 0)

        v_chunked = _Voice(ev, 0, sr, seed=11)
        bl2 = np.zeros(total, dtype=np.float64)
        br2 = np.zeros(total, dtype=np.float64)
        for start in range(0, total, 4096):
            end = min(total, start + 4096)
            sl = np.zeros(end - start, dtype=np.float64)
            sr_buf = np.zeros(end - start, dtype=np.float64)
            v_chunked.mix_into(sl, sr_buf, start)
            bl2[start:end] = sl
            br2[start:end] = sr_buf
        self.assertLess(float(np.max(np.abs(bl1 - bl2))), 1e-9)
        self.assertLess(float(np.max(np.abs(br1 - br2))), 1e-9)

        # _SampleVoice block continuity with rate_env, amp_env, pan_env, cutoff_env
        sev = SampleEvent(
            "snare",
            start_time=0.0,
            amp=0.8,
            pan=0.0,
            rate=1.0,
            cutoff=500.0,
            amp_env=[(0.0, 0.2), (0.04, 0.8), (0.08, 0.4)],
            pan_env=[(0.0, -0.7), (0.04, 0.2), (0.08, 0.7)],
            cutoff_env=[(0.0, 400.0), (0.04, 2800.0), (0.08, 900.0)],
            rate_env=[(0.0, 1.0), (0.04, 1.5), (0.08, 2.0)],
        )
        n_samp = 2 * 4096
        sv_single = _SampleVoice(sev, 0, sr)
        sbl1 = np.zeros(n_samp, dtype=np.float64)
        sbr1 = np.zeros(n_samp, dtype=np.float64)
        sv_single.mix_into(sbl1, sbr1, 0)

        sv_chunked = _SampleVoice(sev, 0, sr)
        sbl2 = np.zeros(n_samp, dtype=np.float64)
        sbr2 = np.zeros(n_samp, dtype=np.float64)
        for start in range(0, n_samp, 4096):
            end = min(n_samp, start + 4096)
            sl = np.zeros(end - start, dtype=np.float64)
            sr_buf = np.zeros(end - start, dtype=np.float64)
            sv_chunked.mix_into(sl, sr_buf, start)
            sbl2[start:end] = sl
            sbr2[start:end] = sr_buf
        self.assertGreater(float(np.max(np.abs(sbl1))), 0.01)
        self.assertLess(float(np.max(np.abs(sbl1 - sbl2))), 1e-9)
        self.assertLess(float(np.max(np.abs(sbr1 - sbr2))), 1e-9)

    def test_sample_voice_capped_envelope_block_continuity(self):
        import os
        import tempfile
        import wave
        from monochord.backend.base import SampleEvent
        from monochord.backend.native.engine import _SampleVoice

        sr = 44100
        n_frames = sr // 2  # 0.5 s constant-amplitude sample
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = os.path.join(tmp, "C4.wav")
            pcm = np.full(n_frames, 16000, dtype="<i2")
            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())

            cases = [
                ("sustain_overrun", dict(amp=0.5, sustain=1.0, release=0.1, loop=False)),
                ("finish_slice_overrun", dict(amp=0.5, finish=0.5, sustain=1.0, release=0.1, loop=False)),
                (
                    "rate_env_overrun",
                    dict(
                        amp=0.5,
                        sustain=1.0,
                        release=0.1,
                        loop=False,
                        rate_env=[(0.0, 1.0), (0.01, 2.0), (0.9, 2.0)],
                    ),
                ),
                (
                    "attack_decay_overrun",
                    dict(amp=0.5, attack=0.4, decay=0.3, sustain=0.5, sustain_level=0.5, release=0.1, loop=False),
                ),
            ]
            for label, kw in cases:
                with self.subTest(case=label):
                    sev = SampleEvent(wav_path, start_time=0.0, **kw)
                    sv_single = _SampleVoice(sev, 0, sr)
                    total = sv_single.total_frames
                    self.assertEqual(sv_single.env.total, total)
                    n_out = total + 64
                    bl1 = np.zeros(n_out, dtype=np.float64)
                    br1 = np.zeros(n_out, dtype=np.float64)
                    sv_single.mix_into(bl1, br1, 0)

                    sv_chunked = _SampleVoice(sev, 0, sr)
                    bl2 = np.zeros(n_out, dtype=np.float64)
                    br2 = np.zeros(n_out, dtype=np.float64)
                    for start in range(0, n_out, 4096):
                        end = min(n_out, start + 4096)
                        sl = np.zeros(end - start, dtype=np.float64)
                        sr_buf = np.zeros(end - start, dtype=np.float64)
                        sv_chunked.mix_into(sl, sr_buf, start)
                        bl2[start:end] = sl
                        br2[start:end] = sr_buf

                    peak = float(np.max(np.abs(bl1)))
                    self.assertGreater(peak, 0.1)
                    self.assertLess(abs(float(bl1[total - 1])), peak * 0.01)
                    self.assertLess(float(np.max(np.abs(bl1 - bl2))), 1e-9)
                    self.assertLess(float(np.max(np.abs(br1 - br2))), 1e-9)

    def test_sample_voice_explicit_loop_and_rate_env_block_continuity(self):
        from monochord.backend.base import SampleEvent
        from monochord.backend.native.engine import _SampleVoice

        sr = 44100
        n_src = int(0.5 * sr)
        t_src = np.arange(n_src, dtype=np.float64) / float(sr)
        with tempfile.TemporaryDirectory() as tmp:
            wav_a = os.path.join(tmp, "A4_p.wav")
            wav_b = os.path.join(tmp, "A4_f.wav")
            for path, freq in ((wav_a, 440.0), (wav_b, 441.5)):
                pcm = np.clip(np.round(0.55 * np.sin(2.0 * math.pi * freq * t_src) * 32767.0), -32768, 32767).astype("<i2")
                with wave.open(path, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(pcm.tobytes())

            cases = [
                (
                    "interior_loop_with_envelopes",
                    dict(
                        amp=0.8,
                        sustain=0.9,
                        release=0.1,
                        duration=1.0,
                        loop=True,
                        loop_start=0.10,
                        loop_end=0.35,
                        loop_crossfade=0.04,
                        cutoff=600.0,
                        rate_env=[(0.0, 1.0), (0.5, 1.5), (1.0, 1.2)],
                        amp_env=[(0.0, 0.25), (0.5, 0.8), (1.0, 0.3)],
                        pan_env=[(0.0, -0.6), (0.5, 0.0), (1.0, 0.6)],
                        cutoff_env=[(0.0, 450.0), (0.5, 3200.0), (1.0, 900.0)],
                    ),
                ),
                (
                    "zero_loop_start_with_rate_env",
                    dict(
                        amp=0.75,
                        sustain=0.85,
                        release=0.08,
                        duration=0.93,
                        loop=True,
                        loop_start=0.0,
                        loop_end=0.30,
                        loop_crossfade=0.04,
                        rate_env=[(0.0, 1.0), (0.9, 1.6)],
                    ),
                ),
                (
                    "xfade_layers_explicit_loop",
                    dict(
                        amp=0.7,
                        sustain=0.9,
                        release=0.1,
                        duration=1.0,
                        loop=True,
                        loop_start=0.08,
                        loop_end=0.36,
                        loop_crossfade=0.04,
                        rate_env=[(0.0, 1.0), (0.9, 1.4)],
                        xfade_sample_path=wav_b,
                        xfade_gain_primary=0.7071,
                        xfade_gain_secondary=0.7071,
                    ),
                ),
            ]
            for label, kw in cases:
                with self.subTest(case=label):
                    sev = SampleEvent(wav_a, start_time=0.0, **kw)
                    sv_single = _SampleVoice(sev, 0, sr)
                    total = sv_single.total_frames
                    bl1 = np.zeros(total, dtype=np.float64)
                    br1 = np.zeros(total, dtype=np.float64)
                    sv_single.mix_into(bl1, br1, 0)

                    sv_chunked = _SampleVoice(sev, 0, sr)
                    bl2 = np.zeros(total, dtype=np.float64)
                    br2 = np.zeros(total, dtype=np.float64)
                    for start in range(0, total, 4096):
                        end = min(total, start + 4096)
                        sl = np.zeros(end - start, dtype=np.float64)
                        sr_buf = np.zeros(end - start, dtype=np.float64)
                        sv_chunked.mix_into(sl, sr_buf, start)
                        bl2[start:end] = sl
                        br2[start:end] = sr_buf

                    self.assertTrue(bool(np.all(np.isfinite(bl1))))
                    self.assertTrue(bool(np.all(np.isfinite(br1))))
                    self.assertGreater(float(np.max(np.abs(bl1))), 0.1)
                    self.assertLess(float(np.max(np.abs(bl1 - bl2))), 1e-9)
                    self.assertLess(float(np.max(np.abs(br1 - br2))), 1e-9)

    def test_convolve_fx_block_continuity_and_numpy_parity(self):
        from monochord.backend.native.fx import ConvolveFX

        sr = 44100
        total = 3 * 4096
        idx = np.arange(total, dtype=np.float64)
        in_l = 0.4 * np.sin(2 * math.pi * 220 * idx / sr) + 0.2 * np.cos(2 * math.pi * 660 * idx / sr)
        in_r = 0.3 * np.cos(2 * math.pi * 330 * idx / sr) + 0.25 * np.sin(2 * math.pi * 550 * idx / sr)

        proc_single = ConvolveFX(sr, ir="snare", mix=0.65, amp=0.9)
        single_l, single_r = proc_single.process(in_l, in_r, total)

        proc_chunk = ConvolveFX(sr, ir="snare", mix=0.65, amp=0.9)
        chunk_l_parts, chunk_r_parts = [], []
        for start in range(0, total, 4096):
            end = start + 4096
            cl, cr = proc_chunk.process(in_l[start:end], in_r[start:end], 4096)
            chunk_l_parts.append(cl)
            chunk_r_parts.append(cr)
        chunk_l = np.concatenate(chunk_l_parts)
        chunk_r = np.concatenate(chunk_r_parts)

        self.assertLess(float(np.max(np.abs(single_l - chunk_l))), 1e-9)
        self.assertLess(float(np.max(np.abs(single_r - chunk_r))), 1e-9)

    def test_audio_format_and_tpdf_dither_block_continuity(self):
        for fmt in ("pcm16", "pcm24", "float32"):
            for channels in (1, 2):
                for seed in (0, 42):
                    with self.subTest(fmt=fmt, channels=channels, seed=seed):
                        b_chunk = NativeSynthBackend()
                        b_chunk.set_channels(channels)
                        b_chunk.set_audio_format(fmt)
                        b_chunk.set_seed(seed)
                        b_chunk.schedule_note(
                            NoteEvent("sine", 440.0, 0.02, amp=0.25, pan=0.2, attack=0.01, sustain=0.18, release=0.06)
                        )
                        raw_4096 = b"".join(b_chunk.render_blocks(block_frames=4096))

                        b_all = NativeSynthBackend()
                        b_all.set_channels(channels)
                        b_all.set_audio_format(fmt)
                        b_all.set_seed(seed)
                        b_all.schedule_note(
                            NoteEvent("sine", 440.0, 0.02, amp=0.25, pan=0.2, attack=0.01, sustain=0.18, release=0.06)
                        )
                        raw_all = b"".join(b_all.render_blocks(block_frames=65536))
                        if fmt == "float32":
                            self.assertEqual(len(raw_4096), len(raw_all))
                            a_4096 = np.frombuffer(raw_4096, dtype="<f4")
                            a_all = np.frombuffer(raw_all, dtype="<f4")
                            self.assertLess(float(np.max(np.abs(a_4096 - a_all))), 1e-12)
                        else:
                            self.assertEqual(raw_4096, raw_all)

    def test_eq_fx_block_continuity(self):
        from monochord.backend.native.fx import EQFX

        sr = 44100
        total = 3 * 4096
        idx = np.arange(total, dtype=np.float64)
        in_l = 0.35 * np.sin(2 * math.pi * 80 * idx / sr) + 0.3 * np.sin(2 * math.pi * 400 * idx / sr) + 0.25 * np.cos(2 * math.pi * 6000 * idx / sr)
        in_r = 0.30 * np.cos(2 * math.pi * 120 * idx / sr) + 0.25 * np.sin(2 * math.pi * 400 * idx / sr) + 0.2 * np.sin(2 * math.pi * 8000 * idx / sr)

        for mid_q in (0.7, 0.2, 2.5):
            kw = dict(low_shelf=6.0, mid_gain=-5.0, high_shelf=6.0, low_freq=150.0, mid_freq=400.0, high_freq=4500.0, mid_q=mid_q, mix=0.9, amp=0.95)
            proc_single = EQFX(sr, **kw)
            single_l, single_r = proc_single.process(in_l, in_r, total)

            proc_chunk = EQFX(sr, **kw)
            chunk_l_parts, chunk_r_parts = [], []
            for start in range(0, total, 4096):
                end = start + 4096
                cl, cr = proc_chunk.process(in_l[start:end], in_r[start:end], 4096)
                chunk_l_parts.append(cl)
                chunk_r_parts.append(cr)
            chunk_l = np.concatenate(chunk_l_parts)
            chunk_r = np.concatenate(chunk_r_parts)

            self.assertLess(float(np.max(np.abs(single_l - chunk_l))), 1e-12)
            self.assertLess(float(np.max(np.abs(single_r - chunk_r))), 1e-12)

    def test_compressor_fx_block_continuity(self):
        from monochord.backend.native.fx import CompressorFX

        sr = 44100
        total = 3 * 4096
        idx = np.arange(total, dtype=np.float64)
        env = 0.1 + 0.8 * (0.5 + 0.5 * np.sin(2 * math.pi * 3.0 * idx / sr))
        in_l = env * (0.6 * np.sin(2 * math.pi * 110 * idx / sr) + 0.3 * np.cos(2 * math.pi * 440 * idx / sr))
        in_r = env * (0.5 * np.cos(2 * math.pi * 220 * idx / sr) + 0.35 * np.sin(2 * math.pi * 550 * idx / sr))

        for limit_mode in (False, True):
            for tp_mode in (False, True):
                kw = dict(
                    threshold_db=-16.0,
                    ratio=4.0,
                    attack=0.008,
                    release=0.08,
                    makeup_db=1.5,
                    limit=limit_mode,
                    true_peak=tp_mode,
                    mix=0.85,
                    amp=0.95,
                )
                proc_single = CompressorFX(sr, **kw)
                single_l, single_r = proc_single.process(in_l, in_r, total)

                proc_chunk = CompressorFX(sr, **kw)
                chunk_l_parts, chunk_r_parts = [], []
                for start in range(0, total, 4096):
                    end = start + 4096
                    cl, cr = proc_chunk.process(in_l[start:end], in_r[start:end], 4096)
                    chunk_l_parts.append(cl)
                    chunk_r_parts.append(cr)
                chunk_l = np.concatenate(chunk_l_parts)
                chunk_r = np.concatenate(chunk_r_parts)

                self.assertLess(float(np.max(np.abs(single_l - chunk_l))), 1e-12)
                self.assertLess(float(np.max(np.abs(single_r - chunk_r))), 1e-12)

        # Also test true_peak=True across a zero-block gap (FIR tail flush + resume)
        isp_l = 0.85 * np.cos(0.5 * math.pi * idx + 0.25 * math.pi)
        isp_r = 0.80 * np.cos(0.5 * math.pi * idx - 0.25 * math.pi)
        isp_l[4096:8192] = 0.0
        isp_r[4096:8192] = 0.0
        kw_tp = dict(threshold_db=-2.0, limit=True, true_peak=True, release=0.02)
        p1 = CompressorFX(sr, **kw_tp)
        s_l, s_r = p1.process(isp_l, isp_r, total)
        p2 = CompressorFX(sr, **kw_tp)
        c_l = np.concatenate([p2.process(isp_l[s : s + 4096], isp_r[s : s + 4096], 4096)[0] for s in range(0, total, 4096)])
        p3 = CompressorFX(sr, **kw_tp)
        c_r = np.concatenate([p3.process(isp_l[s : s + 4096], isp_r[s : s + 4096], 4096)[1] for s in range(0, total, 4096)])
        self.assertLess(float(np.max(np.abs(s_l - c_l))), 1e-12)
        self.assertLess(float(np.max(np.abs(s_r - c_r))), 1e-12)

    def test_tempo_following_fx_block_continuity(self):
        from monochord.backend.native.fx import EchoFX, FilterFX, FlangerFX, SidechainFX, SlicerFX
        from monochord.core.clock import Clock
        from monochord.core.tempo import TempoMap

        sr = 44100
        total = 4 * 4096
        idx = np.arange(total, dtype=np.float64)
        in_l = 0.4 * np.sin(2 * math.pi * 220.0 * idx / sr) + 0.25 * np.cos(2 * math.pi * 660.0 * idx / sr)
        in_r = 0.35 * np.cos(2 * math.pi * 330.0 * idx / sr) + 0.2 * np.sin(2 * math.pi * 880.0 * idx / sr)

        clock = Clock( tempo_map=TempoMap([(0, 60), (4, 240)], curve="cosine") )
        specs = [
            ("echo", EchoFX, dict(phase=0.1, decay=0.8, mix=0.6, _clock=clock, _phase_beats=0.25, _decay_beats=2.0)),
            ("flanger", FlangerFX, dict(phase=0.2, depth=0.003, delay=0.002, decay=0.4, mix=0.5, _clock=clock, _phase_beats=0.5)),
            ("slicer_square", SlicerFX, dict(phase=0.2, wave="square", mix=0.8, _clock=clock, _phase_beats=0.5)),
            ("slicer_sine", SlicerFX, dict(phase=0.2, wave="sine", mix=0.8, _clock=clock, _phase_beats=0.5)),
            ("slicer_tri", SlicerFX, dict(phase=0.2, wave="tri", mix=0.8, _clock=clock, _phase_beats=0.5)),
            ("slicer_saw", SlicerFX, dict(phase=0.2, wave="saw", mix=0.8, _clock=clock, _phase_beats=0.5)),
            ("sidechain", SidechainFX, dict(phase=0.2, attack=0.01, release=0.08, _clock=clock, _phase_beats=0.5, _attack_beats=0.05, _release_beats=0.2)),
            ("lpf_sweep", FilterFX, dict(mode="lpf", cutoff=300, cutoff_end=4000, res=0.4, _clock=clock, _start_time=0.0)),
            ("lpf_24_sweep", FilterFX, dict(mode="lpf", cutoff=300, cutoff_end=4000, slope=24, _clock=clock, _start_time=0.0)),
            ("hpf_24_sweep", FilterFX, dict(mode="hpf", cutoff=4000, cutoff_end=300, slope=24, _clock=clock, _start_time=0.0)),
        ]
        for label, cls, kw in specs:
            with self.subTest(fx=label):
                proc_single = cls(sr, **kw)
                proc_single.set_duration_frames(total)
                single_l, single_r = proc_single.process(in_l, in_r, total)

                proc_chunk = cls(sr, **kw)
                proc_chunk.set_duration_frames(total)
                chunk_l_parts, chunk_r_parts = [], []
                for start in range(0, total, 4096):
                    end = start + 4096
                    cl, cr = proc_chunk.process(in_l[start:end], in_r[start:end], 4096)
                    chunk_l_parts.append(cl)
                    chunk_r_parts.append(cr)
                chunk_l = np.concatenate(chunk_l_parts)
                chunk_r = np.concatenate(chunk_r_parts)

                self.assertLess(float(np.max(np.abs(single_l - chunk_l))), 1e-12)
                self.assertLess(float(np.max(np.abs(single_r - chunk_r))), 1e-12)

    def test_fx_parameter_ramps_block_continuity(self):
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
        )

        sr = 44100
        total = 3 * 4096
        idx = np.arange(total, dtype=np.float64)
        in_l = (
            0.30 * np.sin(2 * math.pi * 120.0 * idx / sr)
            + 0.25 * np.sin(2 * math.pi * 880.0 * idx / sr)
            + 0.15 * np.cos(2 * math.pi * 5200.0 * idx / sr)
        )
        in_r = (
            0.25 * np.cos(2 * math.pi * 180.0 * idx / sr)
            + 0.20 * np.sin(2 * math.pi * 1320.0 * idx / sr)
            + 0.15 * np.sin(2 * math.pi * 6400.0 * idx / sr)
        )

        # (label, cls, kwargs, chunk_sizes)
        # CompressorFX uses 32-frame subblocks aligned to 4096-frame engine blocks.
        specs = [
            (
                "reverb_all",
                ReverbFX,
                dict(
                    room=0.2,
                    damp=0.1,
                    mix=0.8,
                    amp=1.0,
                    _param_envs={
                        "room": [(0.0, 0.2), (0.12, 0.95), (0.12, 0.15), (0.25, 0.7)],
                        "damp": [(0.0, 0.0), (0.10, 0.95), (0.25, 0.2)],
                        "mix": [(0.0, 0.9), (0.14, 0.0), (0.14, 0.5), (0.25, 0.2)],
                        "amp": [(0.0, 1.0), (0.18, 0.4), (0.25, 1.1)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "lpf_12_all",
                FilterFX,
                dict(
                    mode="lpf",
                    cutoff=300,
                    res=0.1,
                    slope=12,
                    _param_envs={
                        "cutoff": [(0.0, 200.0), (0.12, 7000.0), (0.12, 400.0), (0.25, 3000.0)],
                        "res": [(0.0, 0.0), (0.10, 0.85), (0.25, 0.2)],
                        "mix": [(0.0, 0.4), (0.25, 1.0)],
                        "amp": [(0.0, 0.8), (0.25, 1.2)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "hpf_12_all",
                FilterFX,
                dict(
                    mode="hpf",
                    cutoff=2000,
                    res=0.2,
                    slope=12,
                    _param_envs={
                        "cutoff": [(0.0, 4000.0), (0.15, 120.0), (0.25, 1500.0)],
                        "res": [(0.0, 0.1), (0.25, 0.75)],
                        "mix": [(0.0, 1.0), (0.25, 0.3)],
                        "amp": [(0.0, 1.0), (0.25, 0.6)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "bpf_12_all",
                FilterFX,
                dict(
                    mode="bpf",
                    cutoff=500,
                    res=0.3,
                    slope=12,
                    _param_envs={
                        "cutoff": [(0.0, 250.0), (0.25, 4500.0)],
                        "res": [(0.0, 0.2), (0.25, 0.8)],
                        "mix": [(0.0, 0.5), (0.25, 1.0)],
                        "amp": [(0.0, 0.9), (0.25, 1.1)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "lpf_24_cutoff",
                FilterFX,
                dict(
                    mode="lpf",
                    cutoff=300,
                    slope=24,
                    _param_envs={
                        "cutoff": [(0.0, 250.0), (0.15, 6500.0), (0.25, 500.0)],
                        "mix": [(0.0, 0.5), (0.25, 1.0)],
                        "amp": [(0.0, 0.7), (0.25, 1.1)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "hpf_24_cutoff",
                FilterFX,
                dict(
                    mode="hpf",
                    cutoff=3000,
                    slope=24,
                    _param_envs={
                        "cutoff": [(0.0, 4500.0), (0.15, 100.0), (0.25, 1800.0)],
                        "mix": [(0.0, 1.0), (0.25, 0.4)],
                        "amp": [(0.0, 1.1), (0.25, 0.6)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "echo_mix_amp",
                EchoFX,
                dict(
                    phase=0.05,
                    decay=0.4,
                    _param_envs={
                        "mix": [(0.0, 0.1), (0.12, 0.9), (0.12, 0.2), (0.25, 0.7)],
                        "amp": [(0.0, 1.0), (0.25, 0.4)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "distortion_all",
                DistortionFX,
                dict(
                    distort=0.1,
                    _param_envs={
                        "distort": [(0.0, 0.0), (0.12, 0.95), (0.12, 0.2), (0.25, 1.0)],
                        "mix": [(0.0, 0.2), (0.25, 1.0)],
                        "amp": [(0.0, 0.8), (0.25, 1.1)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "pan_all",
                PanFX,
                dict(
                    pan=-1.0,
                    _param_envs={
                        "pan": [(0.0, -1.0), (0.12, 1.0), (0.12, 0.0), (0.25, -0.5)],
                        "amp": [(0.0, 0.5), (0.25, 1.2)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "level_amp",
                LevelFX,
                dict(
                    amp=1.0,
                    _param_envs={
                        "amp": [(0.0, 1.0), (0.10, 1.0), (0.10, 0.0), (0.20, 0.8)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "eq_all",
                EQFX,
                dict(
                    low_shelf=0.0,
                    mid_gain=0.0,
                    high_shelf=0.0,
                    mid_q=0.7,
                    _param_envs={
                        "low_shelf": [(0.0, 0.0), (0.12, -12.0), (0.12, 6.0), (0.25, 0.0)],
                        "mid_gain": [(0.0, -6.0), (0.15, 8.0), (0.25, -3.0)],
                        "high_shelf": [(0.0, 6.0), (0.15, -12.0), (0.25, 3.0)],
                        "mix": [(0.0, 0.3), (0.25, 1.0)],
                        "amp": [(0.0, 1.0), (0.25, 0.7)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "convolve_mix_amp",
                ConvolveFX,
                dict(
                    ir="snare",
                    _param_envs={
                        "mix": [(0.0, 0.0), (0.25, 1.0)],
                        "amp": [(0.0, 1.0), (0.25, 0.5)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "bitcrusher_mix_amp",
                BitcrusherFX,
                dict(
                    bits=6,
                    sample_rate=6000,
                    _param_envs={
                        "mix": [(0.0, 0.1), (0.25, 1.0)],
                        "amp": [(0.0, 1.0), (0.25, 0.4)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "flanger_mix_amp",
                FlangerFX,
                dict(
                    phase=0.2,
                    _param_envs={
                        "mix": [(0.0, 0.0), (0.25, 0.9)],
                        "amp": [(0.0, 0.8), (0.25, 1.1)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "slicer_mix_amp",
                SlicerFX,
                dict(
                    phase=0.08,
                    wave="sine",
                    _param_envs={
                        "mix": [(0.0, 0.2), (0.25, 1.0)],
                        "amp": [(0.0, 1.0), (0.25, 0.5)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "sidechain_mix_amp",
                SidechainFX,
                dict(
                    phase=0.1,
                    attack=0.005,
                    release=0.05,
                    _param_envs={
                        "mix": [(0.0, 0.0), (0.25, 1.0)],
                        "amp": [(0.0, 1.0), (0.25, 0.6)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "vowel_mix_amp",
                VowelFX,
                dict(
                    vowel="a",
                    _param_envs={
                        "mix": [(0.0, 0.1), (0.25, 1.0)],
                        "amp": [(0.0, 1.0), (0.25, 0.5)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "body_mix_amp",
                BodyFX,
                dict(
                    profile="cello",
                    _param_envs={
                        "mix": [(0.0, 0.1), (0.25, 1.0)],
                        "amp": [(0.0, 1.0), (0.25, 0.5)],
                    },
                ),
                (4096, 1000),
            ),
            (
                "compressor_mix_amp",
                CompressorFX,
                dict(
                    threshold_db=-18.0,
                    ratio=4.0,
                    attack=0.005,
                    release=0.06,
                    _param_envs={
                        "mix": [(0.0, 0.0), (0.25, 1.0)],
                        "amp": [(0.0, 0.8), (0.25, 1.2)],
                    },
                ),
                (4096,),
            ),
        ]

        for label, cls, kw, chunk_sizes in specs:
            proc_single = cls(sr, **kw)
            single_l, single_r = proc_single.process(in_l, in_r, total)
            self.assertTrue(np.all(np.isfinite(single_l)), label)
            self.assertTrue(np.all(np.isfinite(single_r)), label)
            for chunk in chunk_sizes:
                with self.subTest(fx=label, chunk=chunk):
                    proc_chunk = cls(sr, **kw)
                    cl_parts, cr_parts = [], []
                    for start in range(0, total, chunk):
                        end = min(total, start + chunk)
                        cl, cr = proc_chunk.process(in_l[start:end], in_r[start:end], end - start)
                        cl_parts.append(cl)
                        cr_parts.append(cr)
                    chunk_l = np.concatenate(cl_parts)
                    chunk_r = np.concatenate(cr_parts)
                    self.assertLess(float(np.max(np.abs(single_l - chunk_l))), 1e-9)
                    self.assertLess(float(np.max(np.abs(single_r - chunk_r))), 1e-9)


class TestSynthSpecMatchesCode(unittest.TestCase):
    """`monochord api` defaults and per-synth/per-fx params must equal the backend and Oscillator/FXProcessor defaults."""

    def test_synth_param_defaults(self):
        import inspect
        from monochord import api_spec
        from monochord.backend.native.engine import NativeSynthBackend
        sig = inspect.signature(oscillators.Oscillator.__init__).parameters
        backend = NativeSynthBackend()
        common = {
            "amp", "pan", "attack", "decay", "sustain", "release", "sustain_level",
            "cutoff", "cutoff_peak", "cutoff_decay", "res",
            "noise", "noise_cutoff", "body",
            "detune_cents", "slide", "slide_dur",
            "vibrato_rate", "vibrato_depth", "vibrato_delay", "vibrato_onset",
        }
        for synth in oscillators.SYNTH_PARAMS:
            all_names = [p["name"] for p in api_spec._synth_info(synth)["params"]]
            info_params = [n for n in all_names if n not in common]
            with self.subTest(synth=synth):
                self.assertEqual(tuple(info_params), backend.synth_params(synth))
                self.assertIn("slide", all_names)
                self.assertIn("vibrato_rate", all_names)
                self.assertIn("noise", all_names)
                self.assertIn("body", all_names)
            for p in api_spec._synth_info(synth)["params"]:
                if p["name"] in sig and sig[p["name"]].default is not inspect.Parameter.empty:
                    with self.subTest(synth=synth, param=p["name"]):
                        self.assertEqual(p["default"], sig[p["name"]].default)

    def test_fx_param_defaults(self):
        import inspect
        from monochord import api_spec
        from monochord.backend.native.engine import NativeSynthBackend
        from monochord.backend.native.fx import FX_CLASSES, FX_NAMES

        backend = NativeSynthBackend()
        fx_specs = {f["name"]: f for f in api_spec.build_api_spec(topic="fx", full=True)["fx"]}
        for fx_name in FX_NAMES:
            cls = FX_CLASSES[fx_name]
            sig = inspect.signature(cls.__init__).parameters
            fx_spec = fx_specs[fx_name]
            spec_params = fx_spec["params"]
            spec_names = tuple(p["name"] for p in spec_params)
            with self.subTest(fx=fx_name):
                self.assertEqual(spec_names, backend.fx_params(fx_name))
            for p in spec_params:
                pname = p["name"]
                if pname in sig and sig[pname].default is not inspect.Parameter.empty:
                    with self.subTest(fx=fx_name, param=pname):
                        self.assertEqual(p["default"], sig[pname].default)

        eq_spec = {p["name"]: p for p in api_spec.build_api_spec(name="eq")["params"]}
        self.assertIn("mid_freq", eq_spec)
        self.assertIsNone(eq_spec["mid_freq"]["default"])
        self.assertEqual(eq_spec["mid_freq"]["unit"], "hz")
        self.assertIn("mid_q", eq_spec)
        self.assertEqual(eq_spec["mid_q"]["default"], 0.7)
        self.assertEqual(eq_spec["mid_q"]["unit"], "q")
        self.assertEqual(eq_spec["low_freq"]["unit"], "hz")
        self.assertEqual(eq_spec["high_freq"]["unit"], "hz")

        comp_spec = {p["name"]: p for p in api_spec.build_api_spec(name="compressor")["params"]}
        self.assertEqual(comp_spec["threshold_db"]["default"], -18.0)
        self.assertEqual(comp_spec["threshold_db"]["unit"], "db")
        self.assertEqual(comp_spec["ratio"]["default"], 4.0)
        self.assertEqual(comp_spec["ratio"]["unit"], "ratio")
        self.assertEqual(comp_spec["attack"]["default"], 0.01)
        self.assertEqual(comp_spec["attack"]["unit"], "seconds")
        self.assertEqual(comp_spec["release"]["default"], 0.1)
        self.assertEqual(comp_spec["release"]["unit"], "seconds")
        self.assertEqual(comp_spec["makeup_db"]["default"], 0.0)
        self.assertEqual(comp_spec["makeup_db"]["unit"], "db")
        self.assertEqual(comp_spec["limit"]["default"], False)
        self.assertEqual(comp_spec["limit"]["unit"], "boolean")
        self.assertEqual(comp_spec["true_peak"]["default"], False)
        self.assertEqual(comp_spec["true_peak"]["unit"], "boolean")

        body_spec = {p["name"]: p for p in api_spec.build_api_spec(name="body")["params"]}
        self.assertEqual(body_spec["profile"]["choices"], sorted(oscillators.BODY_PROFILES.keys()))
        vowel_spec = {p["name"]: p for p in api_spec.build_api_spec(name="vowel")["params"]}
        self.assertEqual(vowel_spec["vowel"]["choices"], sorted(oscillators.VOWEL_FORMANTS.keys()))
        for filt_name in ("lpf", "hpf"):
            filt_spec = {p["name"]: p for p in api_spec.build_api_spec(name=filt_name)["params"]}
            self.assertEqual(filt_spec["slope"]["choices"], [12, 24])
        bpf_spec = {p["name"]: p for p in api_spec.build_api_spec(name="bpf")["params"]}
        self.assertEqual(bpf_spec["slope"]["choices"], [12])

        ring_spec = api_spec.build_api_spec(name="ring")
        ring_methods = {m["name"].split(".")[-1] for m in ring_spec["methods"]}
        self.assertTrue(
            {"take", "drop", "reflect", "mirror", "stretch", "rotate", "tick", "look"}.issubset(ring_methods)
        )
        self.assertIn("4x oversampled", comp_spec["true_peak"].get("note", ""))

        for filt_name in ("lpf", "hpf"):
            f_spec = {p["name"]: p for p in api_spec.build_api_spec(name=filt_name)["params"]}
            self.assertEqual(f_spec["slope"]["default"], 12)
            self.assertEqual(f_spec["slope"]["unit"], "db_per_oct")
            self.assertEqual(f_spec["slope"]["range"], [12, 24])
            self.assertEqual(f_spec["slope"]["choices"], [12, 24])
            self.assertEqual(f_spec["cutoff_end"]["unit"], "midi_or_hz")
            self.assertIn("+1.25 dB", f_spec["res"].get("note", ""))
            self.assertIn("Q = 1.0", f_spec["res"].get("note", ""))
            self.assertIn("Butterworth", f_spec["slope"].get("note", ""))
            self.assertIn("-24 dB/oct", f_spec["slope"].get("note", ""))
        bpf_spec = {p["name"]: p for p in api_spec.build_api_spec(name="bpf")["params"]}
        self.assertEqual(bpf_spec["slope"]["default"], 12)
        self.assertEqual(bpf_spec["slope"]["unit"], "db_per_oct")
        self.assertEqual(bpf_spec["slope"]["range"], [12])
        self.assertEqual(bpf_spec["slope"]["choices"], [12])
        self.assertEqual(bpf_spec["cutoff_end"]["unit"], "midi_or_hz")
        self.assertIn("slope=12", bpf_spec["slope"].get("note", ""))

        body_spec = {p["name"]: p for p in api_spec.build_api_spec(name="body")["params"]}
        self.assertEqual(
            body_spec["profile"]["choices"],
            ["cello", "flute", "guitar", "horn", "oud", "viola", "violin", "voice"],
        )
        vowel_spec = {p["name"]: p for p in api_spec.build_api_spec(name="vowel")["params"]}
        self.assertEqual(vowel_spec["vowel"]["choices"], ["a", "e", "i", "o", "u"])
        slicer_spec = {p["name"]: p for p in api_spec.build_api_spec(name="slicer")["params"]}
        self.assertEqual(slicer_spec["wave"]["choices"], ["square", "sine", "tri", "saw"])
        self.assertEqual(slicer_spec["wave"]["unit"], "name")
        self.assertEqual(slicer_spec["wave"]["default"], "square")
        self.assertIn("gate", slicer_spec["wave"].get("note", ""))
        echo_spec = {p["name"]: p for p in api_spec.build_api_spec(name="echo")["params"]}
        self.assertEqual(echo_spec["max_phase"]["unit"], "beats")

        for synth_name in ("additive", "modal"):
            add_spec = {p["name"]: p for p in api_spec.build_api_spec(name=synth_name)["params"]}
            self.assertEqual(add_spec["partial_decay"]["unit"], "1/s")
            self.assertEqual(add_spec["partial_decay"]["type"], "number | sequence[number]")
            self.assertEqual(
                add_spec["body"]["choices"],
                ["cello", "flute", "guitar", "horn", "oud", "viola", "violin", "voice"],
            )

    def test_sample_and_sample_instrument_api_spec_matches_code(self):
        import inspect
        import io
        import json
        from contextlib import redirect_stdout
        from monochord import api_spec, cli, sample, sample_instrument
        from monochord.backend.native.engine import NativeSynthBackend

        backend = NativeSynthBackend()
        self.assertEqual(backend.sample_params(), ())

        for fn_name, fn_obj in (("sample", sample), ("sample_instrument", sample_instrument)):
            with self.subTest(func=fn_name):
                sig = inspect.signature(fn_obj)
                spec = api_spec.build_api_spec(name=fn_name)
                text = api_spec.format_api(spec)

                # Verify CLI --json output matches build_api_spec(name=...)
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(["api", "--name", fn_name, "--json"])
                self.assertEqual(rc, 0)
                cli_spec = json.loads(buf.getvalue())
                self.assertEqual(cli_spec["name"], fn_name)
                self.assertEqual(cli_spec["params"], spec["params"])

                # Every parameter name and default in monochord api matches inspect.signature()
                spec_params = {p["name"].lstrip("*"): p for p in spec["params"]}
                sig_names = list(sig.parameters.keys())
                self.assertEqual([p["name"].lstrip("*") for p in spec["params"]], sig_names)
                for pname, p_sig in sig.parameters.items():
                    if p_sig.default is not inspect.Parameter.empty:
                        self.assertEqual(spec_params[pname]["default"], p_sig.default)

                # Explicit loop_start / loop_end / loop_crossfade metadata & notes
                for lp in ("loop_start", "loop_end", "loop_crossfade"):
                    self.assertIn(lp, spec_params)
                    self.assertEqual(spec_params[lp]["unit"], "seconds")
                    self.assertIsNone(spec_params[lp]["default"])
                    self.assertIn(f"  {lp} (", text)
                    self.assertIn("unit: seconds", text.split(f"  {lp} (")[1].splitlines()[0])
                    self.assertIn("default: None", text.split(f"  {lp} (")[1].splitlines()[0])
                self.assertIn("seconds of the source sample", spec_params["loop_start"].get("note", ""))
                self.assertIn("seconds of the source sample", spec_params["loop_end"].get("note", ""))
                self.assertEqual(spec_params["loop_end"]["range"], "(0.0, None)")

        full_units = api_spec.build_api_spec(compact=False)["units"]
        self.assertIn("loop_start, loop_end (samples)", full_units)
        self.assertIn("seconds of the source sample", full_units["loop_start, loop_end (samples)"])
        self.assertIn("start/finish", full_units["loop_start, loop_end (samples)"])
        self.assertIn("loop_crossfade (samples)", full_units)


class TestPerNoteTimbreEnvelopes(unittest.TestCase):
    """Tests for per-note filter envelopes (cutoff_peak, cutoff_decay, res) and FM envelopes (mod_index_peak, mod_decay)."""

    @staticmethod
    def _hf_energy(samples):
        """Mean squared first-difference, a fast proxy for high-frequency brightness."""
        arr = np.asarray(samples, dtype=np.float64)
        if len(arr) < 2:
            return 0.0
        diff = np.diff(arr)
        return float(np.mean(diff * diff))

    def test_cutoff_envelope_decays_brightness(self):
        from monochord.backend.base import NoteEvent
        from monochord.backend.native.engine import _Voice

        sr = 44100
        ev = NoteEvent(
            synth="saw",
            freq=110.0,
            start_time=0.0,
            amp=0.8,
            attack=0.005,
            sustain=0.5,
            release=0.05,
            cutoff=350.0,
            cutoff_peak=6000.0,
            cutoff_decay=0.15,
            res=0.3,
        )
        v = _Voice(ev, 0, sr, seed=1)
        n = v.env.total
        buf_l = np.zeros(n, dtype=np.float64)
        buf_r = np.zeros(n, dtype=np.float64)
        v.mix_into(buf_l, buf_r, 0)

        early = buf_l[int(0.01 * sr):int(0.05 * sr)]
        late = buf_l[int(0.25 * sr):int(0.40 * sr)]
        self.assertGreater(self._hf_energy(early), self._hf_energy(late) * 4.0)

    def test_cutoff_peak_without_cutoff_defaults_cleanly(self):
        from monochord.backend.base import NoteEvent
        from monochord.backend.native.engine import _Voice

        sr = 44100
        ev = NoteEvent(
            synth="saw",
            freq=110.0,
            start_time=0.0,
            amp=0.8,
            attack=0.005,
            sustain=0.4,
            release=0.05,
            cutoff=None,
            cutoff_peak=5000.0,
            cutoff_decay=0.12,
        )
        v = _Voice(ev, 0, sr, seed=1)
        n = v.env.total
        buf_l = np.zeros(n, dtype=np.float64)
        buf_r = np.zeros(n, dtype=np.float64)
        v.mix_into(buf_l, buf_r, 0)
        early = buf_l[int(0.008 * sr):int(0.055 * sr)]
        late = buf_l[int(0.20 * sr):int(0.35 * sr)]
        self.assertGreater(self._hf_energy(early), self._hf_energy(late) * 2.5)

    def test_resonance_boosts_cutoff_and_stays_stable_across_midi_range(self):
        from monochord.backend.base import NoteEvent
        from monochord.backend.native.engine import _Voice
        from monochord.core.notes import midi_to_hz

        sr = 44100
        # Compare resonant vs non-resonant at a harmonic (5th harmonic of 110 Hz = 550 Hz)
        ev_flat = NoteEvent("saw", 110.0, 0.0, amp=0.8, sustain=0.2, release=0.05, cutoff=550.0, cutoff_peak=550.0, res=0.0)
        ev_res = NoteEvent("saw", 110.0, 0.0, amp=0.8, sustain=0.2, release=0.05, cutoff=550.0, cutoff_peak=550.0, res=0.85)
        n = int(0.25 * sr)
        bl_flat, br_flat = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
        bl_res, br_res = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
        _Voice(ev_flat, 0, sr, seed=1).mix_into(bl_flat, br_flat, 0)
        _Voice(ev_res, 0, sr, seed=1).mix_into(bl_res, br_res, 0)
        # Goertzel / correlation at 550 Hz
        w = 2.0 * math.pi * 550.0 / sr
        slice_lo, slice_hi = int(0.05 * sr), int(0.20 * sr)
        idx = np.arange(slice_lo, slice_hi, dtype=np.float64) * w
        cos_w, sin_w = np.cos(idx), np.sin(idx)
        mag_flat = math.hypot(
            float(np.sum(bl_flat[slice_lo:slice_hi] * cos_w)),
            float(np.sum(bl_flat[slice_lo:slice_hi] * sin_w)),
        )
        mag_res = math.hypot(
            float(np.sum(bl_res[slice_lo:slice_hi] * cos_w)),
            float(np.sum(bl_res[slice_lo:slice_hi] * sin_w)),
        )
        self.assertGreater(mag_res, mag_flat * 1.8)

        # Stability across MIDI range even at high resonance (res=0.95)
        for midi_note in range(12, 128, 7):
            f = midi_to_hz(midi_note)
            ev = NoteEvent(
                "saw", f, 0.0, amp=1.0, attack=0.002, sustain=0.08, release=0.02,
                cutoff=max(80.0, min(12000.0, f * 2.0)),
                cutoff_peak=max(200.0, min(16000.0, f * 8.0)),
                cutoff_decay=0.04,
                res=0.95,
            )
            v = _Voice(ev, 0, sr, seed=1)
            m = v.env.total
            bl, br = np.zeros(m, dtype=np.float64), np.zeros(m, dtype=np.float64)
            v.mix_into(bl, br, 0)
            self.assertTrue(bool(np.all(np.isfinite(bl))))
            peak = float(np.max(np.abs(bl)))
            self.assertLessEqual(peak, 1.5, f"MIDI {midi_note} resonant filter peak {peak:.3f} > 1.5")

    def test_svf_block_continuity_and_numpy_parity(self):
        from monochord.backend.base import NoteEvent
        from monochord.backend.native.engine import _Voice

        sr = 44100
        ev = NoteEvent(
            "saw", 146.83, 0.0, amp=0.8, attack=0.01, sustain=0.25, release=0.05,
            cutoff=400.0, cutoff_peak=5000.0, cutoff_decay=0.12, res=0.75,
        )
        v_single = _Voice(ev, 0, sr, seed=7)
        total = v_single.env.total
        bl1 = np.zeros(total, dtype=np.float64)
        br1 = np.zeros(total, dtype=np.float64)
        v_single.mix_into(bl1, br1, 0)

        v_chunked = _Voice(ev, 0, sr, seed=7)
        bl2 = np.zeros(total, dtype=np.float64)
        br2 = np.zeros(total, dtype=np.float64)
        block = 4096
        for start in range(0, total, block):
            end = min(total, start + block)
            sub_l = np.zeros(end - start, dtype=np.float64)
            sub_r = np.zeros(end - start, dtype=np.float64)
            v_chunked.mix_into(sub_l, sub_r, start)
            bl2[start:end] = sub_l
            br2[start:end] = sub_r
        max_diff = float(np.max(np.abs(bl1 - bl2)))
        self.assertLess(max_diff, 1e-12)

    def test_fm_mod_envelope_decays_brightness_and_matches_numpy(self):
        sr = 44100
        n = int(0.4 * sr)
        osc = oscillators.Oscillator("fm", 220.0, sr, mod_index=1.0, mod_index_peak=9.0, mod_decay=0.1)
        samples = osc.render_array(n)

        early = samples[:int(0.03 * sr)]
        late = samples[int(0.20 * sr):int(0.35 * sr)]
        self.assertGreater(self._hf_energy(early), self._hf_energy(late) * 3.0)

    def test_dsl_beats_conversion_and_validation(self):
        from monochord import play, play_hz, use_bpm, Voice
        from monochord.dsl.threads import Session, set_session

        s = Session()
        prev = set_session(s)
        try:
            use_bpm(120)  # 1 beat = 0.5s, so 0.5 beats = 0.25s
            play("C3", synth="saw", cutoff=400, cutoff_peak=4000, cutoff_decay=0.5, res=0.6)
            play_hz(220.0, synth="fm", mod_index=1.5, mod_index_peak=7.0, mod_decay=0.5)
            v = Voice("acid", synth="saw", cutoff=300, cutoff_peak=3500, cutoff_decay=0.25, res=0.7)
            v.play("A2", dur=0.5)

            events = s.backend.events
            self.assertEqual(len(events), 3)
            self.assertAlmostEqual(events[0].cutoff_decay, 0.25, places=6)
            self.assertAlmostEqual(events[0].res, 0.6, places=6)
            self.assertEqual(events[0].cutoff_peak, 4000.0)
            self.assertAlmostEqual(events[1].extra_params["mod_decay"], 0.25, places=6)
            self.assertAlmostEqual(events[1].extra_params["mod_index_peak"], 7.0, places=6)
            self.assertAlmostEqual(events[2].cutoff_decay, 0.125, places=6)
            self.assertAlmostEqual(events[2].res, 0.7, places=6)

            # Reject mod_index_peak / mod_decay on non-fm synths
            with self.assertRaises(TypeError) as ctx:
                play("C4", synth="saw", mod_index_peak=5.0)
            self.assertIn("fm", str(ctx.exception))

            # Reject invalid res, cutoff_decay, mod_decay, mod_index_peak
            with self.assertRaises(ValueError):
                play("C4", synth="saw", cutoff=1000, res=1.0)
            with self.assertRaises(ValueError):
                play("C4", synth="saw", cutoff=1000, res=-0.1)
            with self.assertRaises(ValueError):
                play("C4", synth="saw", cutoff=1000, cutoff_peak=4000, cutoff_decay=-0.2)
            with self.assertRaises(ValueError):
                play("C4", synth="fm", mod_index_peak=-1.0)
            with self.assertRaises(ValueError):
                play("C4", synth="fm", mod_index_peak=4.0, mod_decay=-0.1)
        finally:
            set_session(prev)


class TestPluckRegisterUniformDecay(unittest.TestCase):
    """Tests for register-uniform Karplus-Strong `pluck` decay in seconds and `damp` normalization."""

    @staticmethod
    def _rms_db(samples):
        arr = np.asarray(samples, dtype=np.float64)
        if len(arr) == 0:
            return -120.0
        ms = float(np.mean(arr * arr))
        return 10.0 * math.log10(max(1e-24, ms))

    def test_pluck_decay_uniform_across_registers_with_damp(self):
        sr = 44100
        # Compare A0 (27.5 Hz), 100 Hz, 220 Hz, 440 Hz, 1000 Hz, and C7 (2093 Hz) at default damp=0.992
        pitches_hz = [midi_to_hz(21), 100.0, 220.0, 440.0, 1000.0, midi_to_hz(96)]
        drops = []
        for f in pitches_hz:
            osc = oscillators.Oscillator("pluck", freq=f, sample_rate=sr, damp=0.992, seed=42)
            sig = osc.render_array(int(1.2 * sr))
            db_early = self._rms_db(sig[int(0.15 * sr):int(0.25 * sr)])
            db_late = self._rms_db(sig[int(0.95 * sr):int(1.05 * sr)])
            drop = db_early - db_late
            drops.append((f, drop, db_late))
            # Even at C7 (2093 Hz), the string must still be audible after 1 second (previously -200 dB!)
            self.assertGreater(db_late, -45.0, f"pluck at {f:.1f} Hz died prematurely (db_late={db_late:.1f} dB)")
            # Over 0.80s (t=0.20s to t=1.00s), damp=0.992 (~3.9s RT60) drops ~12-18 dB across all registers
            self.assertGreater(drop, 8.0, f"pluck at {f:.1f} Hz decayed too slowly ({drop:.1f} dB)")
            self.assertLess(drop, 20.0, f"pluck at {f:.1f} Hz decayed too fast ({drop:.1f} dB)")

        # Decay between 100 Hz and 1000 Hz over 0.8s must agree within 4 dB
        drop_100 = next(d for f, d, _ in drops if f == 100.0)
        drop_1000 = next(d for f, d, _ in drops if f == 1000.0)
        self.assertLess(abs(drop_100 - drop_1000), 4.0, f"100 Hz drop ({drop_100:.2f} dB) vs 1000 Hz drop ({drop_1000:.2f} dB)")

    def test_pluck_decay_seconds_param_across_keyboard(self):
        sr = 44100
        # With pluck_decay=2.0s (RT60 = 60 dB in 2.0s -> 30 dB/s), check A0 (27.5 Hz) to C7 (2093 Hz)
        for midi_note in [21, 36, 48, 60, 72, 84, 96]:
            f = midi_to_hz(midi_note)
            osc = oscillators.Oscillator("pluck", freq=f, sample_rate=sr, pluck_decay=2.0, seed=7)
            sig = osc.render_array(int(1.2 * sr))
            db_early = self._rms_db(sig[int(0.15 * sr):int(0.25 * sr)])
            db_late = self._rms_db(sig[int(0.95 * sr):int(1.05 * sr)])
            drop_0_8s = db_early - db_late
            # Expected drop over 0.80s (t=0.20s to t=1.00s) is ~24 dB
            self.assertGreater(drop_0_8s, 18.0, f"MIDI {midi_note} ({f:.1f} Hz) drop={drop_0_8s:.1f} dB too small")
            self.assertLess(drop_0_8s, 32.0, f"MIDI {midi_note} ({f:.1f} Hz) drop={drop_0_8s:.1f} dB too large")

        # Faster pluck_decay (0.4s) decays much faster than longer pluck_decay (2.0s)
        osc_fast = oscillators.Oscillator("pluck", freq=440.0, sample_rate=sr, pluck_decay=0.4, seed=7)
        osc_slow = oscillators.Oscillator("pluck", freq=440.0, sample_rate=sr, pluck_decay=2.0, seed=7)
        sig_fast = osc_fast.render_array(int(0.6 * sr))
        sig_slow = osc_slow.render_array(int(0.6 * sr))
        late_fast = self._rms_db(sig_fast[int(0.4 * sr):int(0.55 * sr)])
        late_slow = self._rms_db(sig_slow[int(0.4 * sr):int(0.55 * sr)])
        self.assertLess(late_fast + 25.0, late_slow)

    def test_pluck_stability_and_validation(self):
        from monochord import play
        from monochord.dsl.threads import Session, set_session

        for midi_note in range(12, 128, 3):
            osc = oscillators.Oscillator("pluck", freq=midi_to_hz(midi_note), seed=1)
            samples = osc.render_array(4410)
            peak = float(np.max(np.abs(samples)))
            self.assertLessEqual(peak, 1.5, f"pluck peak {peak:.4f} > 1.5 at MIDI {midi_note}")

        for bad_decay in (0.0, -0.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                oscillators.Oscillator("pluck", freq=440.0, pluck_decay=bad_decay)

        s = Session()
        prev = set_session(s)
        try:
            play("C6", synth="pluck", pluck_decay=1.5, sustain=1.0, release=0.5)
            self.assertEqual(s.backend.events[-1].extra_params["pluck_decay"], 1.5)
            with self.assertRaises(ValueError):
                play("C4", synth="pluck", pluck_decay=0.0)
            with self.assertRaises(ValueError):
                play("C4", synth="pluck", pluck_decay=-1.0)
        finally:
            set_session(prev)

    def test_pluck_glide_rt60_tracks_instantaneous_pitch(self):
        import os
        import tempfile
        import wave
        from monochord import play, run_track, sleep, tempo_map, use_bpm
        from monochord.core.notes import note_to_hz
        from monochord import bus

        sr = 44100
        f_c2 = note_to_hz("C2")
        f_c5 = note_to_hz("C5")

        for mode_kw in [{"pluck_decay": 2.0}, {"damp": 0.992}]:
            steady_c5 = oscillators.Oscillator("pluck", freq=f_c5, sample_rate=sr, seed=42, **mode_kw).render_array(2 * sr)
            steady_c2 = oscillators.Oscillator("pluck", freq=f_c2, sample_rate=sr, seed=42, **mode_kw).render_array(2 * sr)
            db_steady_c5 = self._rms_db(steady_c5[sr : 2 * sr])
            db_steady_c2 = self._rms_db(steady_c2[sr : 2 * sr])

            glide_up = oscillators.Oscillator(
                "pluck",
                freq=f_c2,
                sample_rate=sr,
                freq_env=[(0.0, f_c2), (0.05, f_c5)],
                seed=42,
                **mode_kw,
            ).render_array(2 * sr)
            glide_down = oscillators.Oscillator(
                "pluck",
                freq=f_c5,
                sample_rate=sr,
                freq_env=[(0.0, f_c5), (0.05, f_c2)],
                seed=42,
                **mode_kw,
            ).render_array(2 * sr)

            db_up = self._rms_db(glide_up[sr : 2 * sr])
            db_down = self._rms_db(glide_down[sr : 2 * sr])
            self.assertLess(abs(db_up - db_steady_c5), 2.0, f"C2->C5 tail {db_up:.2f} dB vs steady C5 {db_steady_c5:.2f} dB ({mode_kw})")
            self.assertLess(abs(db_down - db_steady_c2), 2.0, f"C5->C2 tail {db_down:.2f} dB vs steady C2 {db_steady_c2:.2f} dB ({mode_kw})")

            # Block continuity across wide glides for both pluck_decay and damp
            for f0, f1 in [(f_c2, f_c5), (f_c5, f_c2)]:
                s_arr = oscillators.Oscillator(
                    "pluck", freq=f0, sample_rate=sr, freq_env=[(0.0, f0), (0.05, f1)], seed=42, **mode_kw
                ).render_array(3 * 4096)
                c_osc = oscillators.Oscillator(
                    "pluck", freq=f0, sample_rate=sr, freq_env=[(0.0, f0), (0.05, f1)], seed=42, **mode_kw
                )
                c_arr = np.concatenate([c_osc.render_array(4096) for _ in range(3)])
                self.assertLess(float(np.max(np.abs(s_arr - c_arr))), 1e-9)

        # Beat-measured glide breakpoints tested at start, mid-piece tempo_map, and inside bus(fx=...)
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = os.path.join(tmp, "out.wav")
            with run_track(wav_path, play_after=False):
                # 1. Start (120 BPM: 1 beat = 0.5s, note occupies [0.0s, 0.5s])
                use_bpm(120)
                play([(0, "C2"), (0.05, "C5")], synth="pluck", pluck_decay=0.8, sustain=0.8, release=0.2, amp=0.5)
                sleep(1.0)
                # 2. Mid-piece tempo_map (240 BPM at beat 1: 2 beats = 0.5s, note occupies [0.5s, 1.0s])
                with tempo_map([(0, 240), (2, 240)]):
                    play([(0, "C2"), (0.1, "C5")], synth="pluck", pluck_decay=0.8, sustain=1.6, release=0.4, amp=0.5)
                    sleep(2.0)
                # 3. Inside bus(fx=...) (120 BPM: 1 beat = 0.5s, note occupies [1.0s, 1.5s])
                with bus("pluck_bus", fx=[("lpf", {"cutoff": "12khz"})]):
                    play([(0, "C2"), (0.05, "C5")], synth="pluck", pluck_decay=0.8, sustain=0.8, release=0.2, amp=0.5)
                    sleep(1.0)

            with wave.open(wav_path, "rb") as wf:
                raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
                mono = raw.reshape(-1, wf.getnchannels()).mean(axis=1)

            for idx_seg, t_start in enumerate([0.0, 0.5, 1.0]):
                tail = mono[int((t_start + 0.25) * sr) : int((t_start + 0.4) * sr)]
                tail_db = self._rms_db(tail)
                self.assertGreater(tail_db, -45.0, f"Segment {idx_seg} died prematurely ({tail_db:.1f} dB)")
                self.assertLess(tail_db, -15.0, f"Segment {idx_seg} failed to decay ({tail_db:.1f} dB)")


class TestAdditiveSynth(unittest.TestCase):
    """Tests for the additive / modal synth (`partials`, `inharmonicity`, `partial_decay`)."""

    @staticmethod
    def _bin_magnitude(samples, target_hz: float, sr: int = 44100) -> float:
        """DFT magnitude at an exact frequency `target_hz`."""
        arr = np.asarray(samples, dtype=np.float64)
        n = len(arr)
        if n == 0:
            return 0.0
        w = 2.0 * math.pi * target_hz / sr
        idx = np.arange(n, dtype=np.float64) * w
        re = float(np.mean(arr * np.cos(idx)))
        im = float(np.mean(arr * np.sin(idx)))
        return 2.0 * math.hypot(re, im)

    def test_modal_alias_and_partials_formats(self):
        from monochord import play, use_synth
        from monochord.dsl.threads import Session, set_session

        osc_add = oscillators.Oscillator("additive", freq=220.0, partials=4)
        osc_mod = oscillators.Oscillator("modal", freq=220.0, partials=[1.0, 0.5, 0.25, 0.125])
        self.assertEqual(osc_add.kind, "additive")
        self.assertEqual(osc_mod.kind, "additive")
        self.assertEqual(osc_add.partials, (1.0, 0.5, 1.0 / 3.0, 0.25))
        self.assertEqual(osc_mod.partials, (1.0, 0.5, 0.25, 0.125))

        # Cap at 16 partials
        osc_cap = oscillators.Oscillator("additive", freq=110.0, partials=24)
        self.assertEqual(len(osc_cap.partials), 16)
        osc_cap_seq = oscillators.Oscillator("additive", freq=110.0, partials=[1.0] * 20)
        self.assertEqual(len(osc_cap_seq.partials), 16)

        s = Session()
        prev = set_session(s)
        try:
            use_synth("modal")
            play("A3", partials=(1.0, 0.0, 0.5, 0.0, 0.25), inharmonicity=0.002, partial_decay=3.0)
            ev = s.backend.events[-1]
            self.assertEqual(ev.synth, "additive")
            self.assertEqual(ev.extra_params["partials"], (1.0, 0.0, 0.5, 0.0, 0.25))
            self.assertAlmostEqual(ev.extra_params["inharmonicity"], 0.002)
            self.assertAlmostEqual(ev.extra_params["partial_decay"], 3.0)
        finally:
            set_session(prev)

    def test_inharmonicity_stretches_partial_frequencies(self):
        sr = 44100
        f0 = 200.0
        b_factor = 0.01
        partials = (1.0, 0.0, 0.0, 0.8)  # 1st and 4th partial
        osc_harm = oscillators.Oscillator(
            "additive", freq=f0, sample_rate=sr, partials=partials, inharmonicity=0.0
        )
        osc_inharm = oscillators.Oscillator(
            "additive", freq=f0, sample_rate=sr, partials=partials, inharmonicity=b_factor
        )
        sig_harm = osc_harm.render_array(sr // 2)
        sig_inharm = osc_inharm.render_array(sr // 2)

        f4_harm = 4.0 * f0
        f4_stretched = 4.0 * f0 * math.sqrt(1.0 + b_factor * 16.0)

        # Harmonic oscillator has strong energy at 4*f0, weak at stretched freq
        self.assertGreater(self._bin_magnitude(sig_harm, f4_harm, sr), 0.4)
        self.assertLess(self._bin_magnitude(sig_harm, f4_stretched, sr), 0.05)

        # Inharmonic oscillator shifts energy to f4_stretched = 4 * f0 * sqrt(1 + 16*B)
        self.assertGreater(self._bin_magnitude(sig_inharm, f4_stretched, sr), 0.4)
        self.assertLess(self._bin_magnitude(sig_inharm, f4_harm, sr), 0.05)

    def test_partial_decay_damps_higher_partials_faster(self):
        sr = 44100
        f0 = 220.0
        partials = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)  # 1st and 8th partial equal initial weight
        osc = oscillators.Oscillator(
            "additive", freq=f0, sample_rate=sr, partials=partials, partial_decay=1.5
        )
        sig = osc.render_array(sr)  # 1.0 second
        early = sig[: int(0.1 * sr)]
        late = sig[int(0.8 * sr) : int(0.9 * sr)]

        mag1_early = self._bin_magnitude(early, f0, sr)
        mag8_early = self._bin_magnitude(early, 8.0 * f0, sr)
        mag1_late = self._bin_magnitude(late, f0, sr)
        mag8_late = self._bin_magnitude(late, 8.0 * f0, sr)

        # Initially both partials have comparable energy, but by 0.85s the 8th partial has decayed much more
        self.assertGreater(mag8_early / max(1e-9, mag1_early), 0.5)
        self.assertLess(mag8_late / max(1e-9, mag1_late), 0.01)

    def test_additive_block_continuity_and_numpy_parity_with_params(self):
        freq = midi_to_hz(60)
        kw = {
            "partials": (1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08),
            "inharmonicity": 0.004,
            "partial_decay": 2.5,
            "vibrato_rate": 5.0,
            "vibrato_depth": 0.2,
            "target_freq": midi_to_hz(64),
            "slide_frames": 6000,
        }
        single_np = oscillators.Oscillator("additive", freq=freq, **kw).render_array(3 * 4096)
        chunked_np_osc = oscillators.Oscillator("additive", freq=freq, **kw)
        chunked_np = np.concatenate([chunked_np_osc.render_array(4096) for _ in range(3)])
        diff_np = float(np.max(np.abs(single_np - chunked_np)))
        self.assertLess(diff_np, 1e-9)

    def test_additive_stability_with_16_partials_and_inharmonicity(self):
        for midi_note in range(12, 128, 3):
            osc = oscillators.Oscillator(
                "additive",
                freq=midi_to_hz(midi_note),
                partials=[1.0] * 16,
                inharmonicity=0.02,
                partial_decay=0.5,
            )
            samples = osc.render_array(2048)
            peak = float(np.max(np.abs(samples)))
            self.assertLessEqual(peak, 1.5, f"additive 16-partial peak {peak:.4f} > 1.5 at MIDI {midi_note}")

    def test_additive_validation_errors(self):
        from monochord import play
        from monochord.dsl.threads import Session, set_session

        bad_partials = [
            0,
            -2,
            True,
            (),
            [],
            (0.0, 0.0),
            (1.0, -0.2),
            (1.0, float("nan")),
            (1.0, float("inf")),
            "invalid",
            (1.0, True),
        ]
        for bp in bad_partials:
            with self.subTest(partials=bp):
                with self.assertRaises(ValueError):
                    oscillators.Oscillator("additive", freq=440.0, partials=bp)

        for bad_val in (-0.01, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                oscillators.Oscillator("additive", freq=440.0, inharmonicity=bad_val)
            with self.assertRaises(ValueError):
                oscillators.Oscillator("additive", freq=440.0, partial_decay=bad_val)

        s = Session()
        prev = set_session(s)
        try:
            with self.assertRaises(ValueError):
                play("C4", synth="additive", partials=())
            with self.assertRaises(ValueError):
                play("C4", synth="additive", inharmonicity=-0.1)
            with self.assertRaises(ValueError):
                play("C4", synth="additive", partial_decay=-1.0)
        finally:
            set_session(prev)


class TestPianoSynth(unittest.TestCase):
    """Tests for the modal `piano` synth (stiff-string partials, velocity/brightness, unison strings, two-stage decay, hammer noise)."""

    @staticmethod
    def _hf_ratio(samples):
        arr = np.asarray(samples, dtype=np.float64)
        if len(arr) < 2:
            return 0.0
        diff = np.diff(arr)
        diff_sq = float(np.mean(diff * diff))
        sig_sq = float(np.mean(arr * arr))
        return diff_sq / max(1e-12, sig_sq)

    def test_piano_synth_resolves_and_validates_brightness(self):
        from monochord import play, use_synth
        from monochord.dsl.threads import Session, set_session

        b = NativeSynthBackend()
        self.assertEqual(b.resolve_synth("piano"), "piano")
        self.assertEqual(b.resolve_synth(":piano"), "piano")
        self.assertIn("brightness", b.synth_params("piano"))

        s = Session()
        prev = set_session(s)
        try:
            use_synth("piano")
            play("C4", brightness=0.8, amp=0.7)
            ev = s.backend.events[-1]
            self.assertEqual(ev.synth, "piano")
            self.assertAlmostEqual(ev.extra_params["brightness"], 0.8)

            for bad in (-0.1, 1.1, float("nan"), float("inf"), True, "bright"):
                with self.subTest(brightness=bad):
                    with self.assertRaises(ValueError):
                        play("C4", synth="piano", brightness=bad)
                    with self.assertRaises(ValueError):
                        oscillators.Oscillator("piano", freq=440.0, brightness=bad)
        finally:
            set_session(prev)

    def test_piano_brightness_follows_parameter_and_velocity(self):
        from monochord.backend.native.engine import _Voice

        sr = 44100
        f0 = midi_to_hz(60)
        # Higher brightness parameter increases high-frequency energy ratio
        osc_dark = oscillators.Oscillator("piano", freq=f0, sample_rate=sr, brightness=0.05, velocity=0.4)
        osc_bright = oscillators.Oscillator("piano", freq=f0, sample_rate=sr, brightness=0.95, velocity=0.4)
        sig_dark = osc_dark.render_array(sr // 4)
        sig_bright = osc_bright.render_array(sr // 4)
        self.assertGreater(self._hf_ratio(sig_bright), self._hf_ratio(sig_dark) * 1.35)

        # Higher note amp (velocity) in _Voice automatically brightens the timbre
        ev_soft = NoteEvent("piano", f0, 0.0, amp=0.12, attack=0.002, sustain=0.25, release=0.05)
        ev_loud = NoteEvent("piano", f0, 0.0, amp=0.95, attack=0.002, sustain=0.25, release=0.05)
        v_soft = _Voice(ev_soft, 0, sr, seed=42)
        v_loud = _Voice(ev_loud, 0, sr, seed=42)
        self.assertGreater(v_loud.osc._piano_effective_brightness, v_soft.osc._piano_effective_brightness)

        n = v_soft.env.total
        bl_soft, br_soft = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
        bl_loud, br_loud = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
        v_soft.mix_into(bl_soft, br_soft, 0)
        v_loud.mix_into(bl_loud, br_loud, 0)
        self.assertGreater(self._hf_ratio(bl_loud[: sr // 4]), self._hf_ratio(bl_soft[: sr // 4]) * 1.15)

    def test_piano_unison_strings_and_register_scaling(self):
        sr = 44100
        osc_bass = oscillators.Oscillator("piano", freq=midi_to_hz(36), sample_rate=sr)  # C2
        osc_mid = oscillators.Oscillator("piano", freq=midi_to_hz(60), sample_rate=sr)   # C4
        osc_high = oscillators.Oscillator("piano", freq=midi_to_hz(96), sample_rate=sr)  # C7

        # Fundamental has 3 unison modes, 2nd harmonic has 2 unison modes
        self.assertEqual(osc_mid._piano_hnums.count(1), 3)
        self.assertEqual(osc_mid._piano_hnums.count(2), 2)

        # Register-scaled harmonic count and inharmonicity
        self.assertGreater(osc_bass._piano_max_harmonics, osc_high._piano_max_harmonics)
        self.assertGreater(osc_high._piano_inharmonicity, osc_bass._piano_inharmonicity)

        # Register-scaled two-stage decay: treble decays faster than bass
        sig_bass = osc_bass.render_array(sr)
        sig_high = osc_high.render_array(sr)

        def rms_slice(sig, lo, hi):
            sl = sig[lo:hi]
            return float(np.sqrt(np.mean(sl * sl)))

        bass_retention = rms_slice(sig_bass, int(0.6 * sr), int(0.9 * sr)) / rms_slice(sig_bass, 0, int(0.1 * sr))
        high_retention = rms_slice(sig_high, int(0.6 * sr), int(0.9 * sr)) / rms_slice(sig_high, 0, int(0.1 * sr))
        self.assertGreater(bass_retention, high_retention * 1.8)

        # Two-stage decay: prompt decay rate (0..0.12s) is steeper than aftersound decay rate (0.3..0.9s)
        sig_mid = osc_mid.render_array(sr)
        r0 = rms_slice(sig_mid, int(0.01 * sr), int(0.05 * sr))
        r1 = rms_slice(sig_mid, int(0.12 * sr), int(0.18 * sr))
        r2 = rms_slice(sig_mid, int(0.70 * sr), int(0.80 * sr))
        early_drop_per_sec = math.log(r0 / max(1e-9, r1)) / 0.12
        late_drop_per_sec = math.log(r1 / max(1e-9, r2)) / 0.60
        self.assertGreater(early_drop_per_sec, late_drop_per_sec * 2.0)

    def test_piano_block_continuity_and_numpy_parity_with_modulation(self):
        freq = midi_to_hz(60)
        kw = {
            "brightness": 0.75,
            "velocity": 0.8,
            "seed": 99,
            "vibrato_rate": 4.5,
            "vibrato_depth": 0.15,
            "target_freq": midi_to_hz(62),
            "slide_frames": 4000,
        }
        # Test small chunk size (256 frames) that splits the 14ms (~617 frame) hammer transient across blocks
        single_np = oscillators.Oscillator("piano", freq=freq, **kw).render_array(4 * 256)
        chunked_np_osc = oscillators.Oscillator("piano", freq=freq, **kw)
        chunked_np = np.concatenate([chunked_np_osc.render_array(256) for _ in range(4)])
        diff_np = float(np.max(np.abs(single_np - chunked_np)))
        self.assertLess(diff_np, 1e-9)

    def test_piano_low_register_partials_brightness_parity_and_continuity(self):
        """Priority 7: low-register piano (A0, Db1, A1, C2) caps partials by frequency (~5 kHz) rather than 7 partials."""
        sr = 44100
        frames_half = sr // 2
        frames_short = 4096
        win_short = np.hanning(frames_short)
        freqs_short = np.fft.rfftfreq(frames_short, 1.0 / sr)
        above_250_short = freqs_short >= 250.0

        osc_a0_ref = oscillators.Oscillator("piano", freq=midi_to_hz(21), sample_rate=sr)
        osc_c2_ref = oscillators.Oscillator("piano", freq=midi_to_hz(36), sample_rate=sr)
        self.assertGreater(len(osc_a0_ref._piano_ratios), len(osc_c2_ref._piano_ratios))

        low_notes = [("A0", 21), ("Db1", 25), ("A1", 33), ("C2", 36)]
        for name, midi in low_notes:
            f0 = midi_to_hz(midi)
            sine_sig = oscillators.Oscillator("sine", freq=f0, sample_rate=sr).render_array(frames_half) * 0.5
            sine_db = 20.0 * math.log10(max(1e-9, float(np.sqrt(np.mean(sine_sig * sine_sig)))))

            prev_e250_db = None
            prev_centroid = None
            for b in (0.2, 0.5, 1.0):
                osc = oscillators.Oscillator("piano", freq=f0, sample_rate=sr, brightness=b)
                max_partial_hz = f0 * max(osc._piano_ratios)
                self.assertGreater(
                    max_partial_hz,
                    4500.0,
                    f"{name} highest partial ({max_partial_hz:.1f} Hz) should extend to ~5 kHz",
                )
                n_frames = frames_half if b == 0.5 else frames_short
                sig = osc.render_array(n_frames)
                peak = float(np.max(np.abs(sig)))
                self.assertLessEqual(peak, 1.5, f"{name} (brightness={b}) peak {peak:.3f} > 1.5")

                if b == 0.5:
                    rms_db = 20.0 * math.log10(max(1e-9, float(np.sqrt(np.mean((sig * 0.5) ** 2)))))
                    self.assertLessEqual(
                        abs(rms_db - sine_db),
                        2.0,
                        f"{name} (brightness={b}) RMS {rms_db:.2f} dB differs from sine {sine_db:.2f} dB by > 2.0 dB",
                    )

                sig_short = sig[:frames_short]
                spec = np.abs(np.fft.rfft(sig_short * win_short))
                tot_e = max(1e-15, float(np.sum(spec * spec)))
                e250_db = 10.0 * math.log10(max(1e-15, float(np.sum(spec[above_250_short] ** 2)) / tot_e))
                centroid = float(np.sum(freqs_short * spec) / max(1e-12, float(np.sum(spec))))
                if b >= 0.5:
                    self.assertGreater(
                        e250_db,
                        -25.0,
                        f"{name} (brightness={b}) energy > 250 Hz ({e250_db:.2f} dB) is too weak",
                    )
                if prev_e250_db is not None:
                    self.assertGreater(e250_db, prev_e250_db + 3.0)
                    self.assertGreater(centroid, prev_centroid * 1.3)
                prev_e250_db = e250_db
                prev_centroid = centroid

        # 4096-frame block continuity at A0 (27.5 Hz)
        f_a0 = midi_to_hz(21)
        single = oscillators.Oscillator("piano", freq=f_a0, brightness=1.0, seed=7).render_array(2 * 4096)
        chunked_osc = oscillators.Oscillator("piano", freq=f_a0, brightness=1.0, seed=7)
        chunked = np.concatenate([chunked_osc.render_array(4096) for _ in range(2)])
        self.assertLess(float(np.max(np.abs(single - chunked))), 1e-9)

        # Short-time high-frequency (>= 400 Hz) spectral centroid stability on A0:
        # no Schroeder-phase chirp / dispersion sweep across 256-sample (5.8 ms) windows every 4 ms over the first 72 ms
        st_win_len = 256
        st_hop = int(round(0.004 * sr))
        st_total = int(round(0.072 * sr))
        st_win = np.hanning(st_win_len)
        st_freqs = np.fft.rfftfreq(st_win_len, 1.0 / sr)
        st_hf_mask = st_freqs >= 400.0
        st_centroids = []
        for start in range(0, st_total - st_win_len + 1, st_hop):
            st_spec = np.abs(np.fft.rfft(single[start : start + st_win_len] * st_win))
            hf_spec = st_spec[st_hf_mask]
            st_centroids.append(float(np.sum(st_freqs[st_hf_mask] * hf_spec) / max(1e-12, float(np.sum(hf_spec)))))
        self.assertLess(float(np.std(st_centroids)), 350.0)


class TestAcousticInstrumentSynthesis(unittest.TestCase):
    """Tests for Priority 3.2 acoustic instrument synthesis primitives:
    - Vowel morphing on `formant` (`target_vowel`, `vowel_dur`)
    - Excitation noise (`noise`, `noise_cutoff`)
    - Fixed body-resonance filter (`body` synth param and `fx("body")`)
    - `additive` arbitrary `ratios` and per-partial `partial_decay` sequences
    - `pluck` glide (`slide`, `target_note`, `slide_dur`) and `vibrato_*`
    """

    @staticmethod
    def _bin_mag(samples, target_hz: float, sr: int = 44100) -> float:
        arr = np.asarray(samples, dtype=np.float64)
        n = len(arr)
        if n == 0:
            return 0.0
        w = 2.0 * math.pi * target_hz / sr
        idx = np.arange(n, dtype=np.float64) * w
        re = float(np.mean(arr * np.cos(idx)))
        im = float(np.mean(arr * np.sin(idx)))
        return 2.0 * math.hypot(re, im)

    def test_formant_vowel_morphing_and_three_beat_contexts(self):
        from monochord import play, sleep, tempo_map, use_bpm
        from monochord.dsl.threads import Session, set_session
        from monochord import bus

        sr = 44100
        # 110 Hz fundamental so harmonics fall near 770 Hz (~800 Hz F1 of 'a') and 2200 Hz (~2250 Hz F2 of 'i')
        osc = oscillators.Oscillator(
            "formant", freq=110.0, sample_rate=sr, vowel="a", target_vowel="i", vowel_dur=0.3
        )
        sig = osc.render_array(int(0.5 * sr))
        early = sig[: int(0.08 * sr)]
        late = sig[int(0.35 * sr) : int(0.45 * sr)]

        # 'a' has strong 7th harmonic (770 Hz near F1=800), 'i' has strong 20th harmonic (2200 Hz near F2=2250)
        self.assertGreater(self._bin_mag(early, 770.0, sr), self._bin_mag(late, 770.0, sr) * 2.0)
        self.assertGreater(self._bin_mag(late, 2200.0, sr), self._bin_mag(early, 2200.0, sr) * 2.0)

        # Block continuity for formant morphing
        kw = {"vowel": "o", "target_vowel": "e", "vowel_dur": 0.25}
        single_np = oscillators.Oscillator("formant", freq=146.83, **kw).render_array(3 * 4096)
        chunked_osc = oscillators.Oscillator("formant", freq=146.83, **kw)
        chunked_np = np.concatenate([chunked_osc.render_array(4096) for _ in range(3)])
        self.assertLess(float(np.max(np.abs(single_np - chunked_np))), 1e-9)

        # Test `vowel_dur` beat conversion in all three contexts:
        # 1) At the start, 2) Inside a tempo_map entered mid-piece, 3) Inside a bus(fx=...)
        s = Session()
        prev = set_session(s)
        try:
            use_bpm(120)  # 1 beat = 0.5s
            # (1) At start: 0.5 beats = 0.25s
            play("A2", synth="formant", vowel="a", target_vowel="i", vowel_dur=0.5)
            self.assertAlmostEqual(s.backend.events[-1].extra_params["vowel_dur"], 0.25, places=6)

            # Default vowel_dur when omitted: defaults to note duration in _Voice
            play("A2", synth="formant", vowel="a", target_vowel="u", sustain=0.5, release=0.5)
            self.assertNotIn("vowel_dur", s.backend.events[-1].extra_params)

            # (2) Inside a tempo_map entered mid-piece: at beat 2, enter 60 BPM (1 beat = 1.0s)
            sleep(2.0)
            with tempo_map([(0, 60)]):
                play("A2", synth="formant", vowel="e", target_vowel="o", vowel_dur=0.5)
            self.assertAlmostEqual(s.backend.events[-1].extra_params["vowel_dur"], 0.5, places=6)

            # (3) Inside a bus(fx=...): back at 120 BPM (0.5 beats = 0.25s)
            with bus("choir", fx=[("reverb", {"mix": 0.2})]):
                play("C3", synth="formant", vowel="u", target_vowel="a", vowel_dur=0.5, sustain=0.2, release=0.1)
            bus_ev = s.backend.events[-1]
            self.assertAlmostEqual(bus_ev.extra_params["vowel_dur"], 0.25, places=6)
        finally:
            set_session(prev)

    def test_excitation_noise_and_noise_cutoff(self):
        from monochord import play, use_bpm
        from monochord.dsl.threads import Session, set_session

        sr = 44100
        # Compare pure sine vs sine with excitation noise during attack
        osc_clean = oscillators.Oscillator("sine", freq=220.0, sample_rate=sr, noise=0.0, attack_sec=0.04, seed=11)
        osc_noisy = oscillators.Oscillator(
            "sine", freq=220.0, sample_rate=sr, noise=0.35, noise_cutoff=4000.0, attack_sec=0.04, seed=11
        )
        sig_clean = osc_clean.render_array(int(0.35 * sr))
        sig_noisy = osc_noisy.render_array(int(0.35 * sr))

        # High-frequency energy proxy (mean squared 2nd difference) in attack vs late sustain
        def hf2(buf):
            d2 = np.diff(buf, n=2)
            return float(np.mean(d2 * d2))

        early_clean = hf2(sig_clean[: int(0.04 * sr)])
        early_noisy = hf2(sig_noisy[: int(0.04 * sr)])
        late_noisy = hf2(sig_noisy[int(0.20 * sr) : int(0.30 * sr)])
        self.assertGreater(early_noisy, early_clean * 5.0)
        # Attack burst decays significantly into sustain
        self.assertGreater(early_noisy, late_noisy * 3.0)

        # Block continuity
        kw = {"noise": 0.25, "noise_cutoff": 2600.0, "attack_sec": 0.03, "seed": 23}
        single_np = oscillators.Oscillator("saw", freq=220.0, **kw).render_array(3 * 4096)
        chunked_osc = oscillators.Oscillator("saw", freq=220.0, **kw)
        chunked_np = np.concatenate([chunked_osc.render_array(4096) for _ in range(3)])
        self.assertLess(float(np.max(np.abs(single_np - chunked_np))), 1e-9)

        # DSL validation and MIDI-or-Hz conversion for noise_cutoff
        from monochord.backend.native.engine import _Voice

        s = Session()
        prev = set_session(s)
        try:
            use_bpm(120)
            play("A3", synth="saw", noise=0.15, noise_cutoff=84)
            self.assertAlmostEqual(s.backend.events[-1].extra_params["noise"], 0.15)
            v = _Voice(s.backend.events[-1], 0, sr, seed=1)
            self.assertAlmostEqual(v.osc.noise_cutoff, midi_to_hz(84), places=4)
            with self.assertRaises(ValueError):
                play("A3", synth="saw", noise=1.5)
            with self.assertRaises(ValueError):
                play("A3", synth="saw", noise=-0.1)
        finally:
            set_session(prev)

    def test_body_resonance_synth_param_and_fx(self):
        from monochord import fx, play
        from monochord.backend.native.fx import create_fx_processor
        from monochord.dsl.threads import Session, set_session

        sr = 44100
        left_in = np.sin(2.0 * math.pi * 220.0 * np.arange(2048, dtype=np.float64) / sr) * 0.5
        right_in = left_in.copy()
        for profile in oscillators.BODY_PROFILES:
            with self.subTest(profile=profile):
                osc = oscillators.Oscillator("saw", freq=220.0, sample_rate=sr, body=profile, noise=0.08, seed=5)
                sig = osc.render_array(4096)
                peak = float(np.max(np.abs(sig)))
                self.assertGreater(peak, 0.05)
                self.assertLessEqual(peak, 1.5, f"body={profile} peak {peak:.3f} > 1.5")

                # Block continuity for synth body param
                s1 = oscillators.Oscillator("saw", freq=220.0, body=profile, seed=5).render_array(2 * 4096)
                c_osc = oscillators.Oscillator("saw", freq=220.0, body=profile, seed=5)
                c1 = np.concatenate([c_osc.render_array(4096), c_osc.render_array(4096)])
                self.assertLess(float(np.max(np.abs(s1 - c1))), 1e-9)

                # FX processor block continuity
                proc_single = create_fx_processor("body", sr, profile=profile, mix=0.75, amp=1.0)
                l_single, r_single = proc_single.process(left_in, right_in, len(left_in))
                proc_chunk = create_fx_processor("body", sr, profile=profile, mix=0.75, amp=1.0)
                l1, r1 = proc_chunk.process(left_in[:1024], right_in[:1024], 1024)
                l2, r2 = proc_chunk.process(left_in[1024:], right_in[1024:], 1024)
                self.assertLess(float(np.max(np.abs(l_single - np.concatenate([l1, l2])))), 1e-9)
                self.assertLess(float(np.max(np.abs(r_single - np.concatenate([r1, r2])))), 1e-9)

        # Stability across MIDI range for body="violin"
        for midi_note in range(12, 128, 6):
            osc = oscillators.Oscillator("saw", freq=midi_to_hz(midi_note), body="violin")
            peak = float(np.max(np.abs(osc.render_array(2048))))
            self.assertLessEqual(peak, 1.5, f"MIDI {midi_note} body='violin' peak {peak:.3f} > 1.5")

        # DSL validation for body param and fx("body")
        s = Session()
        prev = set_session(s)
        try:
            play("G3", synth="saw", body="violin", noise=0.08, noise_cutoff=2800)
            self.assertEqual(s.backend.events[-1].extra_params["body"], "violin")
            with fx("body", profile="cello", mix=0.6):
                play("C2", synth="saw")
            with self.assertRaises(ValueError):
                play("G3", synth="saw", body="kazoo_box")
            with self.assertRaises(ValueError):
                with fx("body", profile="kazoo_box"):
                    play("G3")
        finally:
            set_session(prev)

    def test_additive_arbitrary_ratios_and_tuple_partial_decay(self):
        from monochord import play
        from monochord.dsl.threads import Session, set_session

        sr = 44100
        f0 = 200.0
        # Music-box / chime style non-integer ratios + per-partial decay rates
        ratios = (1.0, 2.756, 5.404)
        partials = (1.0, 0.8, 0.8)
        decays = (0.3, 0.5, 6.0)
        osc = oscillators.Oscillator(
            "additive", freq=f0, sample_rate=sr, partials=partials, ratios=ratios, partial_decay=decays
        )
        sig = osc.render_array(sr)
        early = sig[: int(0.1 * sr)]
        late = sig[int(0.6 * sr) : int(0.75 * sr)]

        # Energy is at 200 * 2.756 = 551.2 Hz, not at 2 * 200 = 400 Hz
        self.assertGreater(self._bin_mag(early, f0 * 2.756, sr), 0.25)
        self.assertLess(self._bin_mag(early, f0 * 2.0, sr), 0.05)

        # Third partial (decay=6.0) decays much faster than second partial (decay=0.5)
        m2_early = self._bin_mag(early, f0 * 2.756, sr)
        m3_early = self._bin_mag(early, f0 * 5.404, sr)
        m2_late = self._bin_mag(late, f0 * 2.756, sr)
        m3_late = self._bin_mag(late, f0 * 5.404, sr)
        self.assertGreater(m3_early / max(1e-9, m2_early), 0.5)
        self.assertLess(m3_late / max(1e-9, m2_late), 0.08)

        # Block continuity
        kw = {"partials": partials, "ratios": ratios, "partial_decay": decays}
        s1 = oscillators.Oscillator("additive", freq=f0, **kw).render_array(3 * 4096)
        c_osc = oscillators.Oscillator("additive", freq=f0, **kw)
        c1 = np.concatenate([c_osc.render_array(4096) for _ in range(3)])
        self.assertLess(float(np.max(np.abs(s1 - c1))), 1e-9)

        # Validation: mismatched lengths or invalid ratios raise ValueError
        with self.assertRaises(ValueError):
            oscillators.Oscillator("additive", freq=440.0, partials=(1.0, 0.5), ratios=(1.0, 2.0, 3.0))
        with self.assertRaises(ValueError):
            oscillators.Oscillator("additive", freq=440.0, partials=(1.0, 0.5), partial_decay=(1.0, 2.0, 3.0))
        with self.assertRaises(ValueError):
            oscillators.Oscillator("additive", freq=440.0, partials=(1.0, 0.5), ratios=(1.0, 0.0))

        s = Session()
        prev = set_session(s)
        try:
            play("C4", synth="additive", partials=(1.0, 0.5), ratios=(1.0, 2.76), partial_decay=(0.5, 3.0))
            ev = s.backend.events[-1]
            self.assertEqual(ev.extra_params["ratios"], (1.0, 2.76))
            self.assertEqual(ev.extra_params["partial_decay"], (0.5, 3.0))
            with self.assertRaises(ValueError):
                play("C4", synth="additive", partials=(1.0, 0.5), ratios=(1.0, 2.0, 3.0))
            with self.assertRaises(ValueError):
                play("C4", synth="additive", partials=(1.0, 0.5), partial_decay=(1.0,))
        finally:
            set_session(prev)

    def test_pluck_glide_and_vibrato(self):
        sr = 44100
        f_start = 130.81  # C3
        f_end = 196.00    # G3
        slide_frames = int(0.25 * sr)
        osc = oscillators.Oscillator(
            "pluck",
            freq=f_start,
            sample_rate=sr,
            target_freq=f_end,
            slide_frames=slide_frames,
            pluck_decay=2.5,
            seed=42,
        )
        sig = osc.render_array(int(0.6 * sr))
        early = sig[: int(0.10 * sr)]
        late = sig[int(0.30 * sr) : int(0.50 * sr)]

        # Early slice has fundamental near C3 (130.81 Hz), late slice shifts to G3 (196.00 Hz)
        self.assertGreater(self._bin_mag(early, f_start, sr), self._bin_mag(early, f_end, sr) * 2.0)
        self.assertGreater(self._bin_mag(late, f_end, sr), self._bin_mag(late, f_start, sr) * 2.0)

        # Block continuity for modulated pluck (slide + vibrato)
        kw = {
            "target_freq": midi_to_hz(62),
            "slide_frames": 5000,
            "vibrato_rate": 5.5,
            "vibrato_depth": 0.3,
            "vibrato_delay": 1000,
            "vibrato_onset": 2000,
            "pluck_decay": 2.0,
            "seed": 19,
        }
        s1 = oscillators.Oscillator("pluck", freq=midi_to_hz(60), **kw).render_array(3 * 4096)
        c_osc = oscillators.Oscillator("pluck", freq=midi_to_hz(60), **kw)
        c1 = np.concatenate([c_osc.render_array(4096) for _ in range(3)])
        self.assertLess(float(np.max(np.abs(s1 - c1))), 1e-9)

        # Stability across MIDI range with vibrato + glide
        for midi_note in range(21, 108, 6):
            osc_mod = oscillators.Oscillator(
                "pluck",
                freq=midi_to_hz(midi_note),
                target_freq=midi_to_hz(midi_note + 2),
                slide_frames=2000,
                vibrato_rate=6.0,
                vibrato_depth=0.5,
                seed=7,
            )
            samples = osc_mod.render_array(4096)
            peak = float(np.max(np.abs(samples)))
            self.assertLessEqual(peak, 1.5, f"Modulated pluck peak {peak:.4f} > 1.5 at MIDI {midi_note}")


class TestReverbPitchParity(unittest.TestCase):
    """Priority 8: fx('reverb') steady-state gain is flat across pitches, block-continuous, and stable."""

    def test_reverb_block_continuity_and_advance_frames(self):
        from monochord.backend.native.fx import ReverbFX

        sr = 44100
        n_frames = 4 * 4096 + 1300
        t = np.arange(n_frames, dtype=np.float64) / sr
        sig = 0.2 * np.sin(2.0 * math.pi * midi_to_hz(61) * t)

        rev_single = ReverbFX(sr, room=0.88, damp=0.4, mix=0.5)
        ol_single, or_single = rev_single.process(sig, sig, n_frames)

        rev_4096 = ReverbFX(sr, room=0.88, damp=0.4, mix=0.5)
        chunks_l, chunks_r = [], []
        for idx in range(0, n_frames, 4096):
            b = min(4096, n_frames - idx)
            cl, cr = rev_4096.process(sig[idx : idx + b], sig[idx : idx + b], b)
            chunks_l.append(cl)
            chunks_r.append(cr)
        ol_4096 = np.concatenate(chunks_l)
        or_4096 = np.concatenate(chunks_r)
        self.assertLess(float(np.max(np.abs(ol_single - ol_4096))), 1e-12)
        self.assertLess(float(np.max(np.abs(or_single - or_4096))), 1e-12)

        # Prime-sized chunking (317 frames) also matches single call
        rev_317 = ReverbFX(sr, room=0.88, damp=0.4, mix=0.5)
        chunks_317_l, chunks_317_r = [], []
        for idx in range(0, n_frames, 317):
            b = min(317, n_frames - idx)
            cl, cr = rev_317.process(sig[idx : idx + b], sig[idx : idx + b], b)
            chunks_317_l.append(cl)
            chunks_317_r.append(cr)
        self.assertLess(float(np.max(np.abs(ol_single - np.concatenate(chunks_317_l)))), 1e-12)
        self.assertLess(float(np.max(np.abs(or_single - np.concatenate(chunks_317_r)))), 1e-12)

        # Idle zero blocks vs advance_frames produce identical output
        zeros = np.zeros(4096, dtype=np.float64)
        p_full = ReverbFX(sr, room=0.88, damp=0.4, mix=0.5)
        p_skip = ReverbFX(sr, room=0.88, damp=0.4, mix=0.5)
        p_full.process(zeros, zeros, 4096)
        p_full.process(zeros, zeros, 4096)
        p_skip.advance_frames(8192)
        fl, fr = p_full.process(sig[:4096], sig[:4096], 4096)
        sl, sr_out = p_skip.process(sig[:4096], sig[:4096], 4096)
        self.assertLess(float(np.max(np.abs(fl - sl))), 1e-12)
        self.assertLess(float(np.max(np.abs(fr - sr_out))), 1e-12)

    def test_reverb_steady_state_pitch_flatness_and_stability(self):
        from monochord.backend.native.fx import ReverbFX

        sr = 44100
        dur_frames = int(1.05 * sr)
        total_frames = int(1.50 * sr)
        t = np.arange(dur_frames, dtype=np.float64) / sr
        env = np.ones(dur_frames, dtype=np.float64)
        atk = int(0.01 * sr)
        rel = int(0.05 * sr)
        env[:atk] = np.linspace(0.0, 1.0, atk)
        env[-rel:] = np.linspace(1.0, 0.0, rel)
        s0, s1 = int(0.25 * sr), int(1.00 * sr)
        tail0, tail1 = int(1.10 * sr), int(1.45 * sr)
        tail_win = np.hanning(tail1 - tail0)
        tail_freqs = np.fft.rfftfreq(16384, 1.0 / sr)

        # 1. repros/reverb_gain.py range (A3..A5, MIDI 57..81) at room=0.88, damp=0.4, mix=0.5:
        # test steady-state note-on window, post-note-off reverb tail level, AND tail pitch stability!
        peaks_a3_a5 = []
        rmses_a3_a5 = []
        tail_rmses_a3_a5 = []
        for midi_note in range(57, 82):
            freq = midi_to_hz(midi_note)
            x = np.zeros(total_frames, dtype=np.float64)
            x[:dur_frames] = 0.1419 * np.sin(2.0 * math.pi * freq * t) * env
            rev = ReverbFX(sr, room=0.88, damp=0.4, mix=0.5)
            ol, or_ = rev.process(x, x, total_frames)
            overall_pk = max(float(np.max(np.abs(ol))), float(np.max(np.abs(or_))))
            steady_pk = max(float(np.max(np.abs(ol[s0:s1]))), float(np.max(np.abs(or_[s0:s1]))))
            rms = math.sqrt(0.5 * (float(np.mean(ol[s0:s1] ** 2)) + float(np.mean(or_[s0:s1] ** 2))))
            tail_rms = math.sqrt(0.5 * (float(np.mean(ol[tail0:tail1] ** 2)) + float(np.mean(or_[tail0:tail1] ** 2))))
            tail_rms_db = 20.0 * math.log10(max(1e-12, tail_rms))
            peaks_a3_a5.append(steady_pk)
            rmses_a3_a5.append(rms)
            tail_rmses_a3_a5.append(tail_rms)
            # Peak never rings up to 0.822 as in 0.11.0
            self.assertGreaterEqual(overall_pk, 0.16, f"MIDI {midi_note} peak {overall_pk:.4f} too quiet")
            self.assertLessEqual(overall_pk, 0.40, f"MIDI {midi_note} peak {overall_pk:.4f} resonated")
            # Post-note-off reverb tail must be clearly audible on every note (including MIDI 58 A#3 and MIDI 60 C4)
            self.assertGreaterEqual(
                tail_rms_db,
                -28.0,
                f"MIDI {midi_note} reverb tail {tail_rms_db:.2f} dB is inaudible (< -28.0 dB)",
            )
            # Post-note-off reverb tail must stay in tune (within ±12 cents of input pitch)
            spec = np.abs(np.fft.rfft(ol[tail0:tail1] * tail_win, n=16384)) ** 2 + (
                np.abs(np.fft.rfft(or_[tail0:tail1] * tail_win, n=16384)) ** 2
            )
            mask = (tail_freqs >= 0.7 * freq) & (tail_freqs <= 1.3 * freq)
            f_cent = float(np.sum(tail_freqs[mask] * spec[mask]) / np.sum(spec[mask]))
            cents = 1200.0 * math.log2(f_cent / freq)
            self.assertLessEqual(
                abs(cents),
                12.0,
                f"MIDI {midi_note} reverb tail detuned by {cents:+.2f} cents (> 12 cents)",
            )

        peak_spread_db = 20.0 * math.log10(max(peaks_a3_a5) / min(peaks_a3_a5))
        rms_spread_db = 20.0 * math.log10(max(rmses_a3_a5) / min(rmses_a3_a5))
        tail_spread_db = 20.0 * math.log10(max(tail_rmses_a3_a5) / min(tail_rmses_a3_a5))
        self.assertLessEqual(
            peak_spread_db,
            5.0,
            f"A3..A5 reverb steady-state peak spread {peak_spread_db:.2f} dB exceeds 5.0 dB",
        )
        self.assertLessEqual(
            rms_spread_db,
            5.0,
            f"A3..A5 reverb RMS spread {rms_spread_db:.2f} dB exceeds 5.0 dB",
        )
        self.assertLessEqual(
            tail_spread_db,
            8.5,
            f"A3..A5 post-note-off reverb tail spread {tail_spread_db:.2f} dB exceeds 8.5 dB",
        )

        # 2. Full MIDI range C2..C7 (36..96, step 6) across default, high-room, and 100%-wet configs
        dur_short = int(0.50 * sr)
        t_short = np.arange(dur_short, dtype=np.float64) / sr
        env_short = np.ones(dur_short, dtype=np.float64)
        env_short[:atk] = np.linspace(0.0, 1.0, atk)
        env_short[-rel:] = np.linspace(1.0, 0.0, rel)
        s0_sh, s1_sh = int(0.18 * sr), int(0.45 * sr)
        for room, damp, mix in ((0.6, 0.5, 0.4), (0.88, 0.4, 1.0), (1.0, 0.0, 0.5)):
            with self.subTest(room=room, damp=damp, mix=mix):
                peaks = []
                rmses = []
                for midi_note in range(36, 97, 6):
                    freq = midi_to_hz(midi_note)
                    x = 0.1419 * np.sin(2.0 * math.pi * freq * t_short) * env_short
                    rev = ReverbFX(sr, room=room, damp=damp, mix=mix)
                    ol, or_ = rev.process(x, x, dur_short)
                    self.assertTrue(np.all(np.isfinite(ol)) and np.all(np.isfinite(or_)))
                    overall_pk = max(float(np.max(np.abs(ol))), float(np.max(np.abs(or_))))
                    steady_pk = max(float(np.max(np.abs(ol[s0_sh:s1_sh]))), float(np.max(np.abs(or_[s0_sh:s1_sh]))))
                    rms = math.sqrt(0.5 * (float(np.mean(ol[s0_sh:s1_sh] ** 2)) + float(np.mean(or_[s0_sh:s1_sh] ** 2))))
                    self.assertLessEqual(overall_pk, 1.5, f"Unstable peak {overall_pk:.4f} at MIDI {midi_note}")
                    peaks.append(steady_pk)
                    rmses.append(rms)
                p_sp = 20.0 * math.log10(max(peaks) / min(peaks))
                r_sp = 20.0 * math.log10(max(rmses) / min(rmses))
                self.assertLessEqual(p_sp, 5.5, f"C2..C7 steady-state peak spread {p_sp:.2f} dB > 5.5 dB")
                self.assertLessEqual(r_sp, 5.5, f"C2..C7 RMS spread {r_sp:.2f} dB > 5.5 dB")

    def test_reverb_pitch_balance_at_start_in_tempo_map_and_in_bus(self):
        """Sustained C#4 (previously +15 dB comb peak) vs D4 (previously comb trough) stay within 3.0 dB at start, inside tempo_map, and inside bus(fx=...)."""
        import os
        import tempfile
        from monochord.check import check_script

        scripts = {
            "at_start": (
                "from monochord import *\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(168)\n"
                "    use_synth('sine')\n"
                "    with fx('reverb', room=0.88, damp=0.4, mix=0.5):\n"
                "        @in_thread(name='cs4')\n"
                "        def _a():\n"
                "            play(61, attack=0.05, sustain=2.5, release=0.2, amp=0.2)\n"
                "            sleep(8)\n"
                "        @in_thread(name='d4')\n"
                "        def _b():\n"
                "            sleep(4)\n"
                "            play(62, attack=0.05, sustain=2.5, release=0.2, amp=0.2)\n"
                "            sleep(4)\n"
            ),
            "in_tempo_map": (
                "from monochord import *\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(120)\n"
                "    use_synth('sine')\n"
                "    sleep(0.5)\n"
                "    with tempo_map([(0, 150), (4, 180)], curve='linear'):\n"
                "        with fx('reverb', room=0.88, damp=0.4, mix=0.5):\n"
                "            @in_thread(name='cs4')\n"
                "            def _a():\n"
                "                play(61, attack=0.05, sustain=2.5, release=0.2, amp=0.2)\n"
                "                sleep(8)\n"
                "            @in_thread(name='d4')\n"
                "            def _b():\n"
                "                sleep(4)\n"
                "                play(62, attack=0.05, sustain=2.5, release=0.2, amp=0.2)\n"
                "                sleep(4)\n"
            ),
            "in_bus": (
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(168)\n"
                "    use_synth('sine')\n"
                "    with bus('rev_bus', fx=fx('reverb', room=0.88, damp=0.4, mix=0.5)):\n"
                "        @in_thread(name='cs4', bus='rev_bus')\n"
                "        def _a():\n"
                "            play(61, attack=0.05, sustain=2.5, release=0.2, amp=0.2)\n"
                "            sleep(8)\n"
                "        @in_thread(name='d4', bus='rev_bus')\n"
                "        def _b():\n"
                "            sleep(4)\n"
                "            play(62, attack=0.05, sustain=2.5, release=0.2, amp=0.2)\n"
                "            sleep(4)\n"
            ),
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            for label, code in scripts.items():
                with self.subTest(context=label):
                    sp = os.path.join(tmp_dir, f"rev_{label}.py")
                    with open(sp, "w") as f:
                        f.write(code)
                    res = check_script(sp, analyze_audio=True)
                    self.assertTrue(res["ok"], res)
                    tr = res["tracks"][0]
                    threads = {th["thread"]: th for th in tr["threads"]}
                    self.assertLess(abs(threads["cs4"]["peak_db"] - threads["d4"]["peak_db"]), 3.0)
                    self.assertLess(abs(threads["cs4"]["rms_db"] - threads["d4"]["rms_db"]), 3.0)
                    self.assertLessEqual(tr["pre_limiter_peak"], 0.36)

    def test_reverb_superposition_linearity(self):
        """ReverbFX is strictly linear: Reverb(x + y) == Reverb(x) + Reverb(y) to float precision."""
        from monochord.backend.native.fx import ReverbFX

        sr = 44100
        n_frames = 3 * 4096 + 900
        t = np.arange(n_frames, dtype=np.float64) / sr

        # x: sustained sine at C#4 (MIDI 61)
        x_l = 0.22 * np.sin(2.0 * math.pi * midi_to_hz(61) * t)
        x_r = 0.18 * np.sin(2.0 * math.pi * midi_to_hz(61) * t + 0.3)

        # y: sparse percussive plucks at different times and pitches
        y_l = np.zeros(n_frames, dtype=np.float64)
        y_r = np.zeros(n_frames, dtype=np.float64)
        for onset_sec, note, amp_p in ((0.05, 69, 0.35), (0.14, 74, 0.28), (0.23, 57, 0.40)):
            i0 = int(onset_sec * sr)
            plen = min(int(0.06 * sr), n_frames - i0)
            pt = np.arange(plen, dtype=np.float64) / sr
            burst = amp_p * np.sin(2.0 * math.pi * midi_to_hz(note) * pt) * np.exp(-pt * 45.0)
            y_l[i0 : i0 + plen] += burst
            y_r[i0 : i0 + plen] += 0.85 * burst

        for room, damp, mix in ((0.88, 0.4, 0.5), (0.6, 0.5, 1.0), (1.0, 0.0, 0.4)):
            with self.subTest(room=room, damp=damp, mix=mix):
                rev_x = ReverbFX(sr, room=room, damp=damp, mix=mix)
                rev_y = ReverbFX(sr, room=room, damp=damp, mix=mix)
                rev_xy = ReverbFX(sr, room=room, damp=damp, mix=mix)

                xl_out, xr_out = rev_x.process(x_l, x_r, n_frames)
                yl_out, yr_out = rev_y.process(y_l, y_r, n_frames)
                xyl_out, xyr_out = rev_xy.process(x_l + y_l, x_r + y_r, n_frames)

                self.assertLess(float(np.max(np.abs(xyl_out - (xl_out + yl_out)))), 1e-12)
                self.assertLess(float(np.max(np.abs(xyr_out - (xr_out + yr_out)))), 1e-12)


if __name__ == "__main__":
    unittest.main()
