"""Unit tests for the native software synthesizer."""

import math
import os
import tempfile
import unittest
import wave

from monochord.backend.base import NoteEvent
from monochord.backend.native.engine import NativeSynthBackend, soft_limit
from monochord.backend.native.envelopes import Envelope, generate_adsr
from monochord.backend.native.oscillators import Oscillator, generate_oscillator

SR = 44100


def estimate_freq(samples, sample_rate=SR):
    """Frequency from the average spacing of rising zero crossings (sub-sample accurate)."""
    crossings = []
    for i in range(1, len(samples)):
        a, b = samples[i - 1], samples[i]
        if a < 0.0 <= b:
            crossings.append(i - 1 + (-a) / (b - a))
    return sample_rate * (len(crossings) - 1) / (crossings[-1] - crossings[0])


class TestOscillators(unittest.TestCase):

    def test_generation_length_and_range(self):
        for name in ["sine", "saw", "square", "tri", "dsaw", "fm", "noise"]:
            samples = generate_oscillator(name, 440.0, 4410, SR)
            self.assertEqual(len(samples), 4410, name)
            self.assertLessEqual(max(abs(s) for s in samples), 1.5, name)
            self.assertGreater(max(abs(s) for s in samples), 0.5, name)

    def test_pitch_is_exact_at_high_frequencies(self):
        # Rounding the period to whole samples would put 2 kHz about 4 cents flat.
        for synth in ["sine", "saw", "square", "tri"]:
            for freq in [110.0, 440.0, 2000.0, 3951.07]:
                osc = Oscillator(synth, freq, SR)
                measured = estimate_freq(osc.render(SR))
                cents = 1200 * math.log2(measured / freq)
                self.assertLess(abs(cents), 0.5, f"{synth} {freq}: {cents:.3f} cents")

    def test_unknown_synth_raises(self):
        with self.assertRaises(ValueError):
            Oscillator("kazoo", 440.0)

    def test_synth_aliases(self):
        self.assertEqual(
            Oscillator(":prophet", 220.0).render(64), Oscillator("dsaw", 220.0).render(64)
        )

    def test_oscillator_type_annotations(self):
        import typing
        hints = typing.get_type_hints(Oscillator._filter_formants)
        self.assertIn("x", hints)


class TestEnvelope(unittest.TestCase):

    def test_adsr_shape(self):
        env = generate_adsr(1000, sample_rate=1000, attack=0.1, decay=0.1,
                            sustain_level=0.5, release=0.2)
        self.assertEqual(len(env), 1000)
        self.assertAlmostEqual(env[0], 0.0, places=2)
        self.assertAlmostEqual(max(env), 1.0, places=2)
        self.assertAlmostEqual(env[-1], 0.0, places=2)
        self.assertAlmostEqual(env[500], 0.5, places=2)

    def test_stages_are_continuous(self):
        env = Envelope(SR, attack=0.05, decay=0.05, sustain=0.1, release=0.1, sustain_level=0.4)
        values = env.render(0, env.total)
        biggest_step = max(abs(b - a) for a, b in zip(values, values[1:]))
        self.assertLess(biggest_step, 0.01)
        self.assertEqual(values[0], 0.0)

    def test_oversized_stages_are_scaled_to_fit(self):
        env = generate_adsr(100, sample_rate=1000, attack=1.0, decay=1.0, release=1.0)
        self.assertEqual(len(env), 100)
        self.assertAlmostEqual(env[-1], 0.0, places=1)

    def test_micro_taper_applied_on_zero_attack(self):
        env = Envelope(SR, attack=0.0, decay=0.0, sustain=0.1, release=0.1)
        # Even with attack=0.0, an anti-click micro-taper of at least 3ms is enforced
        self.assertGreaterEqual(env.att, int(0.003 * SR))
        values = env.render(0, int(SR * 0.003))
        self.assertEqual(values[0], 0.0)
        # Smooth rise without a step jump
        self.assertLess(values[1] - values[0], 0.1)

    def test_zero_release_note_event_duration_matches_micro_taper_floor(self):
        """Lead 2 (danzon): release=0.0 with attack=decay=sustain=0 reports the ~6ms micro-taper duration."""
        env = Envelope(SR, attack=0.0, decay=0.0, sustain=0.0, release=0.0)
        ev = NoteEvent("sine", 440.0, 0.0, attack=0.0, decay=0.0, sustain=0.0, release=0.0)
        self.assertAlmostEqual(ev.duration, 0.006, places=4)
        self.assertAlmostEqual(ev.end_time, 0.006, places=4)
        self.assertAlmostEqual(round(env.total / float(SR), 3), round(ev.duration, 3))

        # A backend with only a release=0.0 note must still render the micro-taper burst (not 0 frames)
        backend = NativeSynthBackend()
        backend.schedule_note(ev)
        self.assertGreater(backend.total_frames, 0)
        pcm = backend.render_pcm()
        self.assertGreater(len(pcm), 0)

        # Negative ADSR stages must raise ValueError
        for kw in ({"attack": -0.1}, {"decay": -0.1}, {"sustain": -0.1}, {"release": -0.1}):
            with self.assertRaises(ValueError):
                NoteEvent("sine", 440.0, 0.0, **kw)


class TestBackend(unittest.TestCase):

    def render(self, *events):
        backend = NativeSynthBackend()
        for e in events:
            backend.schedule_note(e)
        return backend, backend.render_pcm()

    def test_soft_limit_is_continuous_and_bounded(self):
        self.assertEqual(soft_limit(0.5), 0.5)
        self.assertAlmostEqual(soft_limit(0.8001), 0.8001, places=3)
        self.assertEqual(soft_limit(-0.3), -0.3)
        self.assertLess(soft_limit(50.0), 1.0 + 1e-9)
        self.assertEqual(soft_limit(-2.0), -soft_limit(2.0))

    def test_frame_count_and_silence_of_empty_backend(self):
        backend = NativeSynthBackend()
        self.assertEqual(backend.render_pcm(), b"")
        backend, pcm = self.render(NoteEvent("sine", 440.0, 0.0, sustain=0.5, release=0.5))
        self.assertEqual(len(pcm), backend.total_frames * 4)

    def test_notes_start_at_their_time(self):
        _, pcm = self.render(NoteEvent("sine", 440.0, 0.5, sustain=0.2, release=0.1))
        first_nonzero = next(i for i in range(0, len(pcm), 4) if pcm[i:i + 4] != b"\0\0\0\0")
        self.assertGreaterEqual(first_nonzero // 4, int(0.5 * SR))

    def test_panning(self):
        _, pcm = self.render(NoteEvent("sine", 440.0, 0.0, pan=-1.0, sustain=0.1, release=0.1))
        right = [int.from_bytes(pcm[i + 2:i + 4], "little", signed=True) for i in range(0, len(pcm), 4)]
        left = [int.from_bytes(pcm[i:i + 2], "little", signed=True) for i in range(0, len(pcm), 4)]
        self.assertGreater(max(map(abs, left)), 1000)
        self.assertLess(max(map(abs, right)), 5)

    def test_lowpass_filter_removes_highs(self):
        def energy(cutoff):
            e = NoteEvent("saw", 2000.0, 0.0, cutoff=cutoff, sustain=0.2, release=0.05)
            _, pcm = self.render(e)
            vals = [int.from_bytes(pcm[i:i + 2], "little", signed=True) for i in range(0, len(pcm), 4)]
            return sum(v * v for v in vals)

        self.assertLess(energy(60), 0.3 * energy(None))

    def test_no_clipping_with_many_voices(self):
        events = [NoteEvent("square", 220.0 * (1 + i / 7), 0.0, amp=1.0, sustain=0.2, release=0.1)
                  for i in range(12)]
        _, pcm = self.render(*events)
        peak = max(abs(int.from_bytes(pcm[i:i + 2], "little", signed=True))
                   for i in range(0, len(pcm), 2))
        self.assertLessEqual(peak, 32767)
        self.assertGreater(peak, 20000)

    def test_render_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "out.wav")
            backend = NativeSynthBackend()
            backend.schedule_note(NoteEvent("tri", 440.0, 0.0, sustain=0.3, release=0.1))
            backend.render_wav(path)
            with wave.open(path, "rb") as wf:
                self.assertEqual((wf.getnchannels(), wf.getsampwidth(), wf.getframerate()),
                                 (2, 2, SR))
                self.assertEqual(wf.getnframes(), backend.total_frames)
                self.assertTrue(any(wf.readframes(wf.getnframes())))

    def test_atomic_wav_write_cleanup_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "out.wav")
            # Create a pre-existing file with known contents
            with open(path, "wb") as f:
                f.write(b"PRE_EXISTING_VALID_FILE")

            backend = NativeSynthBackend()
            backend.schedule_note(NoteEvent("sine", 440.0, 0.0, sustain=0.5, release=0.5))

            # Simulate failure during render_blocks
            def failing_render_blocks(*args, **kwargs):
                yield b"\x00" * 400
                raise RuntimeError("Simulated render failure")

            backend.render_blocks = failing_render_blocks

            with self.assertRaises(RuntimeError):
                backend.render_wav(path)

            # Original file must remain intact, not truncated or overwritten
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"PRE_EXISTING_VALID_FILE")

            # No temporary files left behind
            files = os.listdir(tmp)
            self.assertEqual(files, ["out.wav"])

    def test_partial_wav_preserved_on_sigint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "out.wav")
            backend = NativeSynthBackend()
            backend.schedule_note(NoteEvent("sine", 440.0, 0.0, sustain=0.5, release=0.5))

            def interrupted_render_blocks(*args, **kwargs):
                yield b"\x00" * 400
                raise KeyboardInterrupt("Simulated Ctrl+C interruption")

            backend.render_blocks = interrupted_render_blocks

            with self.assertRaises(KeyboardInterrupt):
                backend.render_wav(path)

            self.assertTrue(os.path.exists(path))
            with wave.open(path, "rb") as wf:
                self.assertGreater(wf.getnframes(), 0)

            files = os.listdir(tmp)
            self.assertEqual(files, ["out.wav"])

    def test_atomic_wav_write_cleanup_on_replace_error(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "out.wav")
            backend = NativeSynthBackend()
            backend.schedule_note(NoteEvent("sine", 440.0, 0.0, sustain=0.1, release=0.1))

            with patch("os.replace", side_effect=OSError("Simulated replace error")):
                with self.assertRaises(OSError):
                    backend.render_wav(path)

            # Temp file must have been unlinked in try/finally
            files = os.listdir(tmp)
            self.assertEqual(files, [])

    def test_progress_callback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "prog.wav")
            backend = NativeSynthBackend()
            backend.schedule_note(NoteEvent("sine", 440.0, 0.0, sustain=0.4, release=0.2))

            progress_calls = []

            def cb(pct, rendered_sec, total_sec):
                progress_calls.append((pct, rendered_sec, total_sec))

            backend.render_wav(path, on_progress=cb)
            self.assertTrue(len(progress_calls) > 0)
            last_pct, last_rend, total = progress_calls[-1]
            self.assertAlmostEqual(last_pct, 100.0)
            self.assertAlmostEqual(last_rend, total, places=2)

    def test_total_frames_respects_clock_timeline(self):
        from monochord.core.clock import Clock
        backend = NativeSynthBackend()
        clock = Clock(bpm=120)
        backend.clock = clock
        backend.schedule_note(NoteEvent("sine", 440.0, 0.0, sustain=0.1, release=0.1))
        # Note ends at 0.2s, but clock advances to 8 beats = 4.0s
        clock.advance_beats(8)
        expected_frames = int(math.ceil(4.0 * SR)) + int(0.1 * SR)
        self.assertEqual(backend.total_frames, expected_frames)

    def test_run_track_trailing_sleep_renders_full_timeline(self):
        from monochord.dsl.threads import run_track
        from monochord.dsl.notes import play
        from monochord.dsl.time import sleep
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = os.path.join(tmp, "sleep.wav")
            with run_track(wav_path, play_after=False):
                play(60, release=0.2)
                sleep(4)  # 4 beats at 120 bpm = 2.0 s
            with wave.open(wav_path, "rb") as wf:
                dur = wf.getnframes() / wf.getframerate()
            # 2.0 s + 0.1 s tail = 2.1 s
            self.assertAlmostEqual(dur, 2.1, places=2)


if __name__ == "__main__":
    unittest.main()
