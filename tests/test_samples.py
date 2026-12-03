"""Unit tests for Monochord sample playback engine (Phase 3)."""

import os
import struct
import tempfile
import unittest
import wave

import numpy as np

from monochord.backend.base import NoteEvent, SampleEvent
from monochord.backend.native.engine import NativeSynthBackend, _SampleVoice
from monochord.core.clock import Clock
from monochord.core.samples import (
    MIN_VELOCITY_LAYER_SCALE,
    SampleBuffer,
    clear_sample_cache,
    event_duration,
    get_sample_instrument,
    load_sample,
    normalize_velocity_value,
    parse_sample_filename,
    resolve_slice,
    get_sample,
    resolve_sample_path,
    set_active_project_path,
    set_sample_dir,
    add_sample_dir,
    SAMPLE_ALIASES,
)
from monochord.dsl.api import (
    bus,
    chord,
    fx,
    get_session,
    load_sample,
    play,
    run_track,
    sample,
    sample_duration,
    sample_instrument,
    sleep,
    tempo_map,
    use_bpm,
    use_sample_dir,
)


class TestSampleBuffer(unittest.TestCase):

    def setUp(self):
        clear_sample_cache()

    def tearDown(self):
        clear_sample_cache()

    def test_load_bundled_sample(self):
        path = resolve_sample_path("kick")
        buf = get_sample(path)
        self.assertIsInstance(buf, SampleBuffer)
        self.assertEqual(buf.sample_rate, 44100)
        self.assertEqual(buf.channels, 2)
        self.assertGreater(buf.n_frames, 0)
        self.assertGreater(buf.duration, 0.0)
        self.assertEqual(len(buf.data_l), buf.n_frames)
        self.assertEqual(len(buf.data_r), buf.n_frames)

    def test_all_bundled_samples_exist_and_load(self):
        self.assertTrue(len(SAMPLE_ALIASES) > 0)
        for alias, filename in SAMPLE_ALIASES.items():
            with self.subTest(alias=alias, filename=filename):
                path = resolve_sample_path(alias)
                self.assertTrue(os.path.isfile(path), f"Sample file for alias {alias!r} missing: {path}")
                buf = get_sample(path)
                self.assertIsInstance(buf, SampleBuffer)
                self.assertGreater(buf.n_frames, 0)

    def test_cache_returns_same_instance(self):
        path = resolve_sample_path("snare")
        buf1 = get_sample(path)
        buf2 = get_sample(path)
        self.assertIs(buf1, buf2)

        clear_sample_cache()
        buf3 = get_sample(path)
        self.assertIsNot(buf1, buf3)
        self.assertEqual(buf1.n_frames, buf3.n_frames)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            get_sample("/path/to/nonexistent_file_xyz_12345.wav")

    def test_corrupt_file_raises(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(b"not a valid wav file header")
            temp_path = f.name
        try:
            with self.assertRaises(Exception):
                get_sample(temp_path)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_mono_wav_expands_to_stereo(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_path = f.name

        try:
            with wave.open(temp_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(44100)
                # 100 frames of a test pulse
                frames = struct.pack("<100h", *([16000] * 50 + [-16000] * 50))
                wf.writeframes(frames)

            buf = get_sample(temp_path)
            self.assertEqual(buf.channels, 1)
            self.assertEqual(buf.n_frames, 100)
            self.assertEqual(list(buf.data_l), list(buf.data_r))
            self.assertAlmostEqual(buf.data_l[0], 16000 / 32768.0, places=3)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_24bit_pcm_decoding(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_path = f.name

        try:
            with wave.open(temp_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(3)
                wf.setframerate(44100)
                # 24-bit PCM: 3 bytes per sample, little-endian signed
                # +4194304 (0x400000) -> 0x00, 0x00, 0x40
                # -4194304 (-0x400000) -> 0x00, 0x00, 0xc0
                raw = bytes([0x00, 0x00, 0x40, 0x00, 0x00, 0xc0])
                wf.writeframes(raw)

            buf = get_sample(temp_path)
            self.assertEqual(buf.n_frames, 2)
            self.assertAlmostEqual(buf.data_l[0], 0.5, places=2)
            self.assertAlmostEqual(buf.data_l[1], -0.5, places=2)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)


class TestSampleResolution(unittest.TestCase):

    def setUp(self):
        clear_sample_cache()

    def test_resolve_bare_names(self):
        expected = [
            "clap",
            "cowbell",
            "cymbal",
            "hat_closed",
            "hat_open",
            "kick",
            "loop_amen",
            "loop_breakbeat",
            "snare",
            "tom",
        ]
        for name in expected:
            path = resolve_sample_path(name)
            self.assertTrue(os.path.isfile(path), f"Failed to find {name} at {path}")
        self.assertEqual(resolve_sample_path("hat"), resolve_sample_path("hat_closed"))

    def test_resolve_supported_aliases_and_symbols(self):
        # Leading colon symbols work for canonical names and 'hat'
        self.assertEqual(resolve_sample_path(":kick"), resolve_sample_path("kick"))
        self.assertEqual(resolve_sample_path(":snare"), resolve_sample_path("snare"))
        self.assertEqual(resolve_sample_path(":loop_amen"), resolve_sample_path("loop_amen"))
        self.assertEqual(resolve_sample_path("hat"), resolve_sample_path("hat_closed"))
        self.assertEqual(resolve_sample_path(":hat"), resolve_sample_path("hat_closed"))
        self.assertEqual(
            set(SAMPLE_ALIASES.keys()),
            {
                "clap",
                "cowbell",
                "cymbal",
                "hat",
                "hat_closed",
                "hat_open",
                "kick",
                "loop_amen",
                "loop_breakbeat",
                "snare",
                "tom",
            },
        )

    def test_removed_misleading_sample_aliases_fail_with_valid_list(self):
        removed = [
            "bd_808",
            "bd_909",
            "bd_haus",
            ":bd_haus",
            "drum_bass_hard",
            "drum_bass_soft",
            "drum_heavy_kick",
            "elec_snare",
            "sn_dub",
            "sn_dolf",
            "drum_snare_hard",
            "drum_snare_soft",
            "closed_hat",
            "open_hat",
            "drum_cymbal_closed",
            "drum_cymbal_open",
            "drum_clap",
            "perc_snap",
            "crash",
            "drum_cymbal_soft",
            "drum_splash_soft",
            "tom_mid",
            "drum_tom_mid_hard",
            "drum_tom_mid_soft",
            "drum_cowbell",
            "amen",
            "amen_break",
            "breakbeat",
        ]
        for bad in removed:
            with self.subTest(alias=bad):
                with self.assertRaises(FileNotFoundError) as ctx:
                    resolve_sample_path(bad)
                msg = str(ctx.exception)
                self.assertIn("Bundled samples:", msg)
                self.assertIn("kick", msg)
                self.assertIn("hat_closed", msg)
                self.assertIn("loop_amen", msg)

        with self.assertRaises(FileNotFoundError) as ctx:
            with run_track(play_after=False):
                sample("bd_808")
        self.assertIn("Bundled samples:", str(ctx.exception))

    def test_case_and_whitespace_insensitivity(self):
        p1 = resolve_sample_path("  kick  ")
        p2 = resolve_sample_path(":KICK")
        self.assertEqual(p1, p2)

    def test_use_sample_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sample_file = os.path.join(tmpdir, "my_custom_drum.wav")
            with wave.open(sample_file, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(44100)
                wf.writeframes(b"\x00\x00" * 100)

            use_sample_dir(tmpdir)
            resolved = resolve_sample_path("my_custom_drum")
            self.assertEqual(resolved, os.path.abspath(sample_file))

    def test_missing_sample_raises_filenotfound(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            resolve_sample_path("definitely_nonexistent_drum_sound_99999")
        msg = str(ctx.exception)
        self.assertIn(
            "pass an absolute path, e.g. `os.path.join(os.path.dirname(__file__), 'samples')`, or call `use_sample_dir()` inside `run_track`",
            msg,
        )
        self.assertNotIn("add_sample_dir", msg)

    def test_missing_sample_deduplicates_candidates_includes_root_bundled_and_did_you_mean(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            set_active_project_path(tmpdir)
            try:
                with self.assertRaises(FileNotFoundError) as ctx_rim:
                    resolve_sample_path("rimshot")
                msg_rim = str(ctx_rim.exception)
                # Candidate list is deduplicated (not ['rimshot', 'rimshot.wav', 'rimshot', 'rimshot.wav'])
                self.assertIn("['rimshot', 'rimshot.wav']", msg_rim)
                self.assertNotIn("['rimshot', 'rimshot.wav', 'rimshot', 'rimshot.wav']", msg_rim)
                # Active project root is included in searched locations
                self.assertIn(os.path.abspath(tmpdir), msg_rim)
                # Bundled sample names are listed
                for bundled_name in ("kick", "snare", "clap", "tom", "hat_closed", "loop_amen"):
                    self.assertIn(bundled_name, msg_rim)
                # Recommends use_sample_dir(), never add_sample_dir()
                self.assertIn("use_sample_dir()", msg_rim)
                self.assertNotIn("add_sample_dir", msg_rim)

                # Close-match typo suggests 'Did you mean ...?'
                with self.assertRaises(FileNotFoundError) as ctx_kik:
                    sample("kik")
                msg_kik = str(ctx_kik.exception)
                self.assertIn("Did you mean 'kick'?", msg_kik)
            finally:
                set_active_project_path(None)


class TestSampleDSL(unittest.TestCase):

    def setUp(self):
        clear_sample_cache()
        get_session().reset()

    def test_sample_schedules_event(self):
        sample("kick")
        session = get_session()
        self.assertEqual(len(session.backend.sample_events), 1)
        evt = session.backend.sample_events[0]
        self.assertTrue(evt.sample_path.endswith("kick.wav"))
        self.assertEqual(evt.amp, 1.0)
        self.assertEqual(evt.pan, 0.0)
        self.assertEqual(evt.rate, 1.0)
        self.assertEqual(evt.start, 0.0)
        self.assertEqual(evt.finish, 1.0)

    def test_sample_multi_names(self):
        sample(["kick", "snare"])
        session = get_session()
        self.assertEqual(len(session.backend.sample_events), 2)
        self.assertTrue(session.backend.sample_events[0].sample_path.endswith("kick.wav"))
        self.assertTrue(session.backend.sample_events[1].sample_path.endswith("snare.wav"))

    def test_sample_pan_and_amp(self):
        sample("clap", amp=0.7, pan=-0.8)
        evt = get_session().backend.sample_events[0]
        self.assertAlmostEqual(evt.amp, 0.7)
        self.assertAlmostEqual(evt.pan, -0.8)

    def test_sample_pitch_transposition(self):
        sample("kick", pitch=12)  # +1 octave = rate * 2.0
        evt = get_session().backend.sample_events[0]
        self.assertAlmostEqual(evt.rate, 2.0)

        sample("kick", pitch=-12)  # -1 octave = rate * 0.5
        evt2 = get_session().backend.sample_events[1]
        self.assertAlmostEqual(evt2.rate, 0.5)

    def test_sample_negative_rate_reverse(self):
        sample("cymbal", rate=-1.5)
        evt = get_session().backend.sample_events[0]
        self.assertAlmostEqual(evt.rate, -1.5)

    def test_sample_beat_stretch(self):
        use_bpm(120)  # 1 beat = 0.5 sec; 4 beats = 2.0 sec
        buf = load_sample("loop_amen")
        expected_rate = buf.duration / 2.0

        sample("loop_amen", beat_stretch=4)
        evt = get_session().backend.sample_events[0]
        self.assertAlmostEqual(evt.rate, expected_rate, places=4)

    def test_drum_slicing(self):
        sample("loop_amen", num_slices=16, slice=4)
        evt = get_session().backend.sample_events[0]
        self.assertAlmostEqual(evt.start, 4 / 16.0)
        self.assertAlmostEqual(evt.finish, 5 / 16.0)

    def test_drum_slicing_validation(self):
        with self.assertRaises(ValueError):
            sample("loop_amen", slice=2)  # missing num_slices

        with self.assertRaises(ValueError):
            sample("loop_amen", num_slices=16, slice=16)  # out of range

        with self.assertRaises(ValueError):
            sample("loop_amen", num_slices=16, slice=-1)  # out of range

        with self.assertRaises(ValueError):
            sample("loop_amen", num_slices=0, slice=0)  # non-positive slices

    def test_sample_envelopes(self):
        use_bpm(60)  # 1 beat = 1.0 sec
        sample("kick", attack=0.1, decay=0.2, sustain=0.3, release=0.4, sustain_level=0.5, cutoff=80)
        evt = get_session().backend.sample_events[0]
        self.assertAlmostEqual(evt.attack, 0.1)
        self.assertAlmostEqual(evt.decay, 0.2)
        self.assertAlmostEqual(evt.sustain, 0.3)
        self.assertAlmostEqual(evt.release, 0.4)
        self.assertAlmostEqual(evt.sustain_level, 0.5)
        self.assertEqual(evt.cutoff, 80.0)
        # Envelope totals 1.0s but the kick is shorter, and playback ends with the sample.
        self.assertAlmostEqual(evt.duration, get_sample("kick").duration, places=3)

    def test_sample_duration_helper(self):
        use_bpm(120)
        # beat_stretch=4 means duration is exactly 4.0 beats regardless of BPM
        beats = sample_duration("loop_amen", beat_stretch=4)
        self.assertAlmostEqual(beats, 4.0, places=4)

        # Slice 0 of 16 slices with beat_stretch=4 is 4/16 = 0.25 beats
        slice_beats = sample_duration("loop_amen", beat_stretch=4, num_slices=16, slice=0)
        self.assertAlmostEqual(slice_beats, 0.25, places=4)

        # Double rate = half duration
        beats_half = sample_duration("loop_amen", beat_stretch=4, rate=2.0)
        self.assertAlmostEqual(beats_half, 2.0, places=4)

        # Negative rate (reverse) has same positive duration
        beats_rev = sample_duration("loop_amen", beat_stretch=4, rate=-1.0)
        self.assertAlmostEqual(beats_rev, 4.0, places=4)

    def test_sample_rate_validation(self):
        # Valid boundary and reverse rates succeed
        for valid_rate in (0.1, 10.0, -0.1, -1.0, -10.0):
            get_session().reset()
            sample("tom", rate=valid_rate)
            evt = get_session().backend.sample_events[-1]
            self.assertAlmostEqual(evt.rate, valid_rate)
            dur = sample_duration("tom", rate=valid_rate)
            self.assertGreater(dur, 0.0)

        get_session().reset()
        sample("tom", rate=lambda b: -1.0)
        self.assertAlmostEqual(get_session().backend.sample_events[-1].rate, -1.0)

        bad_scalars = [
            0,
            0.0,
            -0.0,
            0.05,
            -0.05,
            10.5,
            -20,
            20.0,
            float("nan"),
            float("inf"),
            float("-inf"),
            False,
            True,
        ]
        for bad in bad_scalars:
            with self.subTest(fn="sample", rate=bad):
                with self.assertRaises(ValueError) as ctx:
                    sample("tom", rate=bad)
                msg = str(ctx.exception)
                self.assertIn("rate", msg)
                self.assertIn("[-10.0, -0.1]", msg)
                self.assertIn("[0.1, 10.0]", msg)

            with self.subTest(fn="sample_duration", rate=bad):
                with self.assertRaises(ValueError) as ctx_dur:
                    sample_duration("tom", rate=bad)
                msg_dur = str(ctx_dur.exception)
                self.assertIn("rate", msg_dur)
                self.assertIn("[-10.0, -0.1]", msg_dur)
                self.assertIn("[0.1, 10.0]", msg_dur)

        # Callable bad rates also fail loudly
        for bad_fn in (lambda b: 0, lambda b: 0.05, lambda b: -20, lambda b: float("nan")):
            with self.assertRaises(ValueError) as ctx_fn:
                sample("tom", rate=bad_fn)
            self.assertIn("[-10.0, -0.1]", str(ctx_fn.exception))

        # Direct SampleEvent construction also rejects 0 or non-finite rate
        tom_path = resolve_sample_path("tom")
        for bad_ev_rate in (0, 0.0, float("nan"), float("inf"), float("-inf"), False):
            with self.assertRaises(ValueError):
                SampleEvent(tom_path, 0.0, rate=bad_ev_rate)

    def test_sample_pitch_validation(self):
        # Valid scalar and onset-callable pitch values succeed
        for valid_pitch in (0, 3, -2.5):
            get_session().reset()
            sample("kick", pitch=valid_pitch)
            evt = get_session().backend.sample_events[-1]
            self.assertAlmostEqual(evt.rate, 2.0 ** (valid_pitch / 12.0))
            dur = sample_duration("kick", pitch=valid_pitch)
            self.assertGreater(dur, 0.0)

        get_session().reset()
        sample("kick", pitch=lambda b: 2.0)
        self.assertAlmostEqual(
            get_session().backend.sample_events[-1].rate, 2.0 ** (2.0 / 12.0)
        )
        self.assertAlmostEqual(
            sample_duration("kick", pitch=lambda b: 2.0),
            sample_duration("kick", pitch=2.0),
        )

        # Breakpoint list raises informative ValueError (not opaque TypeError)
        curve = [(0, 0), (2, 3)]
        for label, fn in (
            ("sample", lambda: sample("kick", pitch=curve)),
            ("sample_duration", lambda: sample_duration("kick", pitch=curve)),
        ):
            with self.subTest(fn=label, pitch=curve):
                with self.assertRaises(ValueError) as ctx:
                    fn()
                msg = str(ctx.exception)
                self.assertIn("pitch", msg)
                self.assertIn(repr(curve), msg)
                self.assertIn("number", msg)
                self.assertIn("callable", msg)
                self.assertIn("sample_instrument", msg)

        # monochord check also surfaces the ValueError cleanly
        from monochord.check import check_script

        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = os.path.join(tmpdir, "bad_pitch.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(
                    "from monochord import *\n"
                    "with run_track():\n"
                    "    sample('kick', pitch=[(0, 0), (2, 3)])\n"
                )
            chk = check_script(script_path, analyze_audio=False)
            self.assertFalse(chk["ok"])
            self.assertEqual(chk["errors"][0]["type"], "ValueError", chk["errors"])
            err = chk["errors"][0]["message"]
            self.assertIn("pitch", err)
            self.assertIn("[(0, 0), (2, 3)]", err)
            self.assertIn("callable", err)
            self.assertIn("sample_instrument", err)

        # Non-list invalid values and bad callables raise clean ValueError
        bad_values = [
            "bad",
            "3",
            b"3",
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            False,
            {"a": 1},
        ]
        for bad in bad_values:
            with self.subTest(fn="sample", pitch=bad):
                with self.assertRaises(ValueError) as ctx:
                    sample("kick", pitch=bad)
                msg = str(ctx.exception)
                self.assertIn("pitch", msg)
                self.assertIn(repr(bad), msg)
                self.assertIn("sample_instrument", msg)

            with self.subTest(fn="sample_duration", pitch=bad):
                with self.assertRaises(ValueError) as ctx_dur:
                    sample_duration("kick", pitch=bad)
                msg_dur = str(ctx_dur.exception)
                self.assertIn("pitch", msg_dur)
                self.assertIn(repr(bad), msg_dur)

        for bad_fn in (
            lambda b: [(0, 0), (2, 3)],
            lambda b: "bad",
            lambda b: float("nan"),
            lambda b: True,
        ):
            with self.assertRaises(ValueError) as ctx_fn:
                sample("kick", pitch=bad_fn)
            self.assertIn("pitch", str(ctx_fn.exception))
            self.assertIn("sample_instrument", str(ctx_fn.exception))

    def test_sample_start_finish_validation(self):
        # Valid boundary and reverse-order [0.0, 1.0] bounds succeed
        kick_dur = sample_duration("kick")
        for valid_s, valid_f in ((0.0, 1.0), (0, 1), (0.25, 0.75), (0.8, 0.2), (0.5, 0.5)):
            get_session().reset()
            sample("kick", start=valid_s, finish=valid_f)
            evt = get_session().backend.sample_events[-1]
            self.assertAlmostEqual(evt.start, float(valid_s))
            self.assertAlmostEqual(evt.finish, float(valid_f))
            dur = sample_duration("kick", start=valid_s, finish=valid_f)
            self.assertAlmostEqual(dur, kick_dur * abs(float(valid_f) - float(valid_s)), places=5)

        # Callable valid bounds succeed
        get_session().reset()
        sample("kick", start=lambda b: 0.2, finish=lambda b: 0.7)
        evt_fn = get_session().backend.sample_events[-1]
        self.assertAlmostEqual(evt_fn.start, 0.2)
        self.assertAlmostEqual(evt_fn.finish, 0.7)

        # Repro from QUICKFIXES #2: sample("kick", start=2, finish=4) and sample_duration("kick", start=2, finish=4)
        with self.assertRaises(ValueError) as ctx_repro:
            sample("kick", start=2, finish=4)
        self.assertIn("start", str(ctx_repro.exception))
        self.assertIn("2", str(ctx_repro.exception))
        self.assertIn("[0.0, 1.0]", str(ctx_repro.exception))
        self.assertIn("fraction of the file", str(ctx_repro.exception))

        with self.assertRaises(ValueError) as ctx_dur_repro:
            sample_duration("kick", start=2, finish=4)
        self.assertIn("start", str(ctx_dur_repro.exception))
        self.assertIn("2", str(ctx_dur_repro.exception))
        self.assertIn("[0.0, 1.0]", str(ctx_dur_repro.exception))
        self.assertIn("fraction of the file", str(ctx_dur_repro.exception))

        bad_bounds = [
            -0.01,
            -1,
            -2.0,
            1.01,
            2,
            4.0,
            float("nan"),
            float("inf"),
            float("-inf"),
            False,
            True,
            "0.5",
        ]
        kick_path = resolve_sample_path("kick")
        for param_name in ("start", "finish"):
            for bad in bad_bounds:
                kw = {param_name: bad}
                with self.subTest(fn="sample", param=param_name, val=bad):
                    with self.assertRaises(ValueError) as ctx:
                        sample("kick", **kw)
                    msg = str(ctx.exception)
                    self.assertIn(param_name, msg)
                    self.assertIn(repr(bad), msg)
                    self.assertIn("[0.0, 1.0]", msg)
                    self.assertIn("fraction of the file", msg)

                with self.subTest(fn="sample_duration", param=param_name, val=bad):
                    with self.assertRaises(ValueError) as ctx_d:
                        sample_duration("kick", **kw)
                    msg_d = str(ctx_d.exception)
                    self.assertIn(param_name, msg_d)
                    self.assertIn(repr(bad), msg_d)
                    self.assertIn("[0.0, 1.0]", msg_d)
                    self.assertIn("fraction of the file", msg_d)

                with self.subTest(fn="resolve_slice", param=param_name, val=bad):
                    with self.assertRaises(ValueError) as ctx_rs:
                        resolve_slice(
                            None,
                            None,
                            bad if param_name == "start" else None,
                            bad if param_name == "finish" else None,
                        )
                    self.assertIn(param_name, str(ctx_rs.exception))
                    self.assertIn("[0.0, 1.0]", str(ctx_rs.exception))

                with self.subTest(fn="SampleEvent", param=param_name, val=bad):
                    with self.assertRaises(ValueError) as ctx_ev:
                        SampleEvent(kick_path, 0.0, **kw)
                    self.assertIn(param_name, str(ctx_ev.exception))
                    self.assertIn("[0.0, 1.0]", str(ctx_ev.exception))

                with self.subTest(fn="trigger_sample", param=param_name, val=bad):
                    with self.assertRaises(ValueError) as ctx_ts:
                        get_session().backend.trigger_sample("kick", 0.0, **kw)
                    self.assertIn(param_name, str(ctx_ts.exception))
                    self.assertIn("[0.0, 1.0]", str(ctx_ts.exception))

            # Callable bad bounds also fail loudly
            for bad_fn in (lambda b: -0.1, lambda b: 2.0, lambda b: float("nan"), lambda b: True):
                with self.assertRaises(ValueError) as ctx_fn:
                    sample("kick", **{param_name: bad_fn})
                self.assertIn(param_name, str(ctx_fn.exception))
                self.assertIn("[0.0, 1.0]", str(ctx_fn.exception))


class TestSampleAudioRendering(unittest.TestCase):

    def test_render_sample_to_wav(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_wav = f.name

        try:
            with run_track(temp_wav, play_after=False):
                use_bpm(120)
                sample("kick")
                sleep(0.5)
                sample("snare")
                sleep(0.5)

            self.assertTrue(os.path.isfile(temp_wav))
            with wave.open(temp_wav, "rb") as wf:
                self.assertEqual(wf.getnchannels(), 2)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), 44100)
                n_frames = wf.getnframes()
                self.assertGreater(n_frames, 44100 * 0.5)
                raw = wf.readframes(n_frames)
                samples = struct.unpack(f"<{n_frames * 2}h", raw)
                # Ensure non-silent audio was synthesized
                max_amp = max(abs(s) for s in samples)
                self.assertGreater(max_amp, 1000)
        finally:
            if os.path.exists(temp_wav):
                os.remove(temp_wav)

    def test_render_reverse_sample(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_wav = f.name

        try:
            with run_track(temp_wav, play_after=False):
                use_bpm(120)
                sample("cymbal", rate=-1.0)
                sleep(0.5)

            with wave.open(temp_wav, "rb") as wf:
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
                samples = struct.unpack(f"<{n_frames * 2}h", raw)
                self.assertGreater(max(abs(s) for s in samples), 500)
        finally:
            if os.path.exists(temp_wav):
                os.remove(temp_wav)

    def test_render_drum_slices(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_wav = f.name

        try:
            with run_track(temp_wav, play_after=False):
                use_bpm(140)
                for s in range(4):
                    sample("loop_amen", beat_stretch=4, num_slices=16, slice=s)
                    sleep(0.25)

            with wave.open(temp_wav, "rb") as wf:
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
                samples = struct.unpack(f"<{n_frames * 2}h", raw)
                self.assertGreater(max(abs(s) for s in samples), 1000)
        finally:
            if os.path.exists(temp_wav):
                os.remove(temp_wav)

    def test_render_filtered_sample(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_wav = f.name

        try:
            with run_track(temp_wav, play_after=False):
                use_bpm(120)
                sample("kick", cutoff=60)
                sleep(0.5)

            with wave.open(temp_wav, "rb") as wf:
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
                samples = struct.unpack(f"<{n_frames * 2}h", raw)
                self.assertGreater(max(abs(s) for s in samples), 1000)
        finally:
            if os.path.exists(temp_wav):
                os.remove(temp_wav)

    def test_mixed_notes_and_samples(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_wav = f.name

        try:
            with run_track(temp_wav, play_after=False):
                use_bpm(120)
                sample("kick")
                play("C2", release=0.5)
                sleep(0.5)
                sample("snare")
                play("G2", release=0.5)
                sleep(0.5)

            with wave.open(temp_wav, "rb") as wf:
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
                samples = struct.unpack(f"<{n_frames * 2}h", raw)
                self.assertGreater(max(abs(s) for s in samples), 2000)
        finally:
            if os.path.exists(temp_wav):
                os.remove(temp_wav)


def _write_wav(path, channels, width, frames):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(width)
        wf.setframerate(44100)
        wf.writeframes(frames)


class TestLoaderRobustness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _path(self, name):
        return os.path.join(self.tmp.name, name)

    def test_multichannel_uses_first_two_channels(self):
        p = self._path("q.wav")
        _write_wav(p, 4, 2, struct.pack("<4h", 16384, -16384, 8000, 8000) * 3)
        buf = load_sample(p)
        self.assertEqual(buf.n_frames, 3)
        self.assertEqual(list(buf.data_l), [0.5] * 3)
        self.assertEqual(list(buf.data_r), [-0.5] * 3)

    def test_multichannel_24bit(self):
        p = self._path("q24.wav")
        frame = bytes([0, 0, 0x40]) + bytes([0, 0, 0xC0]) + bytes([0, 0, 0x20])
        _write_wav(p, 3, 3, frame * 2)
        buf = load_sample(p)
        self.assertEqual(buf.n_frames, 2)
        self.assertAlmostEqual(buf.data_l[1], 0.5)
        self.assertAlmostEqual(buf.data_r[1], -0.5)

    def test_8bit_stereo(self):
        p = self._path("s8.wav")
        _write_wav(p, 2, 1, bytes([192, 64]) * 2)
        buf = load_sample(p)
        self.assertAlmostEqual(buf.data_l[0], 0.5)
        self.assertAlmostEqual(buf.data_r[0], -0.5)

    def test_unreadable_format_raises_value_error(self):
        p = self._path("bad.wav")
        with open(p, "wb") as f:
            f.write(b"not a wav file at all")
        with self.assertRaises(ValueError):
            load_sample(p)

    def test_cache_reloads_when_file_changes(self):
        p = self._path("c.wav")
        _write_wav(p, 1, 2, struct.pack("<2h", 1000, 1000))
        first = get_sample(p)
        self.assertIs(get_sample(p), first)
        _write_wav(p, 1, 2, struct.pack("<3h", 1, 2, 3))
        os.utime(p, ns=(1, 1))  # guarantee a distinct mtime
        self.assertEqual(get_sample(p).n_frames, 3)

    def test_bare_name_not_shadowed_by_cwd_file(self):
        old = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, old)
        with open("kick", "w") as f:
            f.write("decoy")
        self.assertTrue(resolve_sample_path("kick").endswith("kick.wav"))


class TestPlaybackHelpers(unittest.TestCase):
    def test_event_duration_capped_by_envelope_and_window(self):
        self.assertEqual(event_duration(1.0, 0, 0, None, None), 1.0)
        self.assertEqual(event_duration(1.0, 0.1, 0.1, 5.0, 0.0), 1.0)
        self.assertAlmostEqual(event_duration(1.0, 0.1, 0.1, 0.2, 0.1), 0.5)
        self.assertAlmostEqual(event_duration(1.0, 0.1, 0.1, None, 0.1), 1.0)
        self.assertAlmostEqual(event_duration(2.0, 0.1, 0.1, None, 0.1), 2.0)

    def test_resolve_slice(self):
        self.assertEqual(resolve_slice(None, None, None, None), (0.0, 1.0))
        self.assertEqual(resolve_slice(1, 4, None, None), (0.25, 0.5))
        self.assertEqual(resolve_slice(1, 4, 0.3, None), (0.3, 0.5))
        with self.assertRaises(ValueError):
            resolve_slice(4, 4, None, None)
        with self.assertRaises(ValueError):
            resolve_slice(None, 4, None, None)


class TestSampleEnvelopeCorrectness(unittest.TestCase):
    @staticmethod
    def _write_const_wav(path, n_frames, value=16000, sr=44100):
        pcm = np.full(n_frames, value, dtype="<i2")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

    def test_sample_release_without_sustain_fades_out(self):
        path = resolve_sample_path("kick")
        evt = SampleEvent(path, 0.0, release=0.05)
        voice = _SampleVoice(evt, 0, 44100)
        self.assertEqual(voice.env.total, voice.total_frames)
        self.assertLess(voice.env.note_off, voice.total_frames)
        last_val = voice.env.render(voice.total_frames - 1, 1)[0]
        self.assertLess(last_val, 0.01)

    def test_sample_default_envelope_anti_click_taper(self):
        path = resolve_sample_path("kick")
        evt = SampleEvent(path, 0.0)
        voice = _SampleVoice(evt, 0, 44100)
        self.assertEqual(voice.env.total, voice.total_frames)
        self.assertLess(voice.env.note_off, voice.total_frames)
        last_val = voice.env.render(voice.total_frames - 1, 1)[0]
        self.assertLess(last_val, 0.01)

    def test_sample_explicit_sustain_outlasts_buffer_anti_click_taper(self):
        sr = 44100
        n_frames = sr // 2  # 0.5 s = 22050 frames
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = os.path.join(tmp, "C4.wav")
            self._write_const_wav(wav_path, n_frames, value=16000, sr=sr)

            # 1. Direct _SampleVoice / render_array check
            evt = SampleEvent(wav_path, 0.0, amp=0.5, sustain=1.0, release=0.1, loop=False)
            voice = _SampleVoice(evt, 0, sr)
            self.assertEqual(voice.total_frames, n_frames)
            self.assertEqual(voice.env.total, n_frames)
            self.assertGreaterEqual(voice.env.rel, int(0.003 * sr))
            env_tail = voice.env.render_array(n_frames - 1, 1)
            self.assertLess(float(env_tail[0]), 0.01)

            bl = np.zeros(n_frames + 100, dtype=np.float64)
            br = np.zeros(n_frames + 100, dtype=np.float64)
            voice.mix_into(bl, br, 0)
            peak = float(np.max(np.abs(bl)))
            self.assertGreater(peak, 0.1)
            # No hard step at buffer exhaustion (frame 22050)
            max_tail_jump = float(np.max(np.abs(np.diff(bl[n_frames - 250 : n_frames + 50]))))
            self.assertLess(max_tail_jump, peak * 0.03)
            self.assertLess(abs(float(bl[n_frames - 1])), peak * 0.01)
            self.assertEqual(float(bl[n_frames]), 0.0)

            # 2. End-to-end repro via sample_instrument + render_pcm in 3 beat contexts:
            #    (a) piece start, (b) mid-piece tempo_map, (c) inside bus(fx=...)
            for ctx_name in ("start", "tempo_map", "bus"):
                with self.subTest(context=ctx_name):
                    session = get_session()
                    session.reset()
                    clear_sample_cache()
                    backend = NativeSynthBackend()
                    session.use_backend(backend)
                    use_bpm(60)
                    if ctx_name == "start":
                        sample_instrument(tmp, "C4", sustain=1.0, release=0.1, loop=False, amp=0.5)
                        onset_frame = 0
                    elif ctx_name == "tempo_map":
                        sleep(0.5)  # 0.5 s at 60 BPM
                        with tempo_map([(0, 40), (2, 40)]):  # 40 BPM: 1 beat = 1.5 s > 0.5 s buffer
                            sample_instrument(tmp, "C4", sustain=1.0, release=0.1, loop=False, amp=0.5)
                        onset_frame = int(round(0.5 * sr))
                    else:
                        with bus("inst_bus", fx=("lpf", {"cutoff": 18000})):
                            sample_instrument(tmp, "C4", sustain=1.0, release=0.1, loop=False, amp=0.5)
                        onset_frame = 0

                    raw = backend.render_pcm()
                    pcm = np.frombuffer(raw, dtype="<i2").reshape(-1, 2)
                    end_f = onset_frame + n_frames
                    mid_val = int(abs(pcm[onset_frame + n_frames // 2, 0]))
                    self.assertGreater(mid_val, 3000)
                    # Smooth taper at buffer end — no single-sample cliff like 5657 -> 0
                    window = pcm[end_f - 250 : min(len(pcm), end_f + 50), 0].astype(np.int32)
                    max_jump = int(np.max(np.abs(np.diff(window))))
                    self.assertLess(max_jump, mid_val * 0.04)
                    self.assertLess(abs(int(pcm[end_f - 1, 0])), mid_val * 0.03)
                    session.reset()

    def test_sample_explicit_sustain_outlasts_buffer_edge_cases(self):
        sr = 44100
        min_fade = max(1, int(0.003 * sr))

        def _render_voice(evt):
            sv = _SampleVoice(evt, 0, sr)
            bl = np.zeros(sv.total_frames + 128, dtype=np.float64)
            br = np.zeros(sv.total_frames + 128, dtype=np.float64)
            sv.mix_into(bl, br, 0)
            return sv, bl, br

        with tempfile.TemporaryDirectory() as tmp:
            wav_half = os.path.join(tmp, "half.wav")
            self._write_const_wav(wav_half, sr // 2, value=16000, sr=sr)

            # A. finish slice end (forward, sub-window, and reverse)
            for label, kw, expected_frames in (
                ("finish_half", dict(start=0.0, finish=0.5), sr // 4),
                ("mid_slice", dict(start=0.2, finish=0.6), int(round(0.4 * (sr // 2)))),
                ("reverse", dict(rate=-1.0), sr // 2),
            ):
                with self.subTest(case=label):
                    evt = SampleEvent(wav_half, 0.0, amp=0.5, sustain=1.0, release=0.1, loop=False, **kw)
                    sv, bl, _ = _render_voice(evt)
                    self.assertEqual(sv.total_frames, expected_frames)
                    self.assertEqual(sv.env.total, expected_frames)
                    peak = float(np.max(np.abs(bl)))
                    self.assertGreater(peak, 0.1)
                    lo = max(0, expected_frames - 250)
                    max_jump = float(np.max(np.abs(np.diff(bl[lo : expected_frames + 50]))))
                    self.assertLess(max_jump, peak * 0.03)
                    self.assertLess(abs(float(bl[expected_frames - 1])), peak * 0.01)

            # B. Very short sample buffers (< 3 ms, ultra-short 10 frames, and 1 frame)
            wav_2ms = os.path.join(tmp, "short2ms.wav")
            self._write_const_wav(wav_2ms, 88, value=16000, sr=sr)
            sv, bl, _ = _render_voice(SampleEvent(wav_2ms, 0.0, amp=0.5, sustain=1.0, release=0.1, loop=False))
            self.assertEqual(sv.total_frames, 88)
            self.assertEqual(sv.env.total, 88)
            peak = float(np.max(np.abs(bl)))
            self.assertGreater(peak, 0.1)
            self.assertLess(float(np.max(np.abs(np.diff(bl[:120])))), peak * 0.06)
            self.assertLess(abs(float(bl[87])), peak * 0.01)

            wav_10f = os.path.join(tmp, "short10f.wav")
            self._write_const_wav(wav_10f, 10, value=16000, sr=sr)
            sv, bl, _ = _render_voice(
                SampleEvent(wav_10f, 0.0, amp=0.5, attack=0.01, decay=0.01, sustain=0.5, release=0.1, loop=False)
            )
            self.assertEqual(sv.total_frames, 10)
            self.assertEqual(sv.env.total, 10)
            peak = float(np.max(np.abs(bl)))
            self.assertGreater(peak, 0.05)
            self.assertLess(abs(float(bl[9])), peak * 0.1)

            wav_1f = os.path.join(tmp, "short1f.wav")
            self._write_const_wav(wav_1f, 1, value=16000, sr=sr)
            sv, bl, _ = _render_voice(SampleEvent(wav_1f, 0.0, amp=0.5, sustain=1.0, release=0.1, loop=False))
            self.assertEqual(sv.total_frames, 1)
            self.assertFalse(np.any(np.isnan(bl)))

            # C. Upward constant rate and upward rate_env exhausting sample before sustain finishes
            sv, bl, _ = _render_voice(
                SampleEvent(wav_half, 0.0, amp=0.5, rate=2.0, sustain=0.5, release=0.1, loop=False)
            )
            self.assertEqual(sv.total_frames, sr // 4)
            self.assertEqual(sv.env.total, sr // 4)
            peak = float(np.max(np.abs(bl)))
            self.assertGreater(peak, 0.1)
            self.assertLess(float(np.max(np.abs(np.diff(bl[sv.total_frames - 250 : sv.total_frames + 50])))), peak * 0.03)
            self.assertLess(abs(float(bl[sv.total_frames - 1])), peak * 0.01)

            for label, kw in (
                ("rate_env_up", dict(rate_env=[(0.0, 1.0), (0.01, 2.0), (0.9, 2.0)])),
                ("rate_env_up_finish", dict(finish=0.6, rate_env=[(0.0, 1.0), (0.01, 2.0), (0.9, 2.0)])),
                ("rate_env_reverse", dict(rate=-1.0, rate_env=[(0.0, 1.0), (0.01, 2.0), (0.9, 2.0)])),
            ):
                with self.subTest(case=label):
                    evt = SampleEvent(wav_half, 0.0, amp=0.5, sustain=1.0, release=0.1, loop=False, **kw)
                    sv, bl, _ = _render_voice(evt)
                    self.assertEqual(sv.env.total, sv.total_frames)
                    self.assertLess(sv.total_frames, sr // 2)
                    peak = float(np.max(np.abs(bl)))
                    self.assertGreater(peak, 0.1)
                    # Check entire active region after attack + tail past total_frames has no hard cut
                    max_jump = float(np.max(np.abs(np.diff(bl[min_fade : sv.total_frames + 64]))))
                    self.assertLess(max_jump, peak * 0.03)
                    self.assertLess(abs(float(bl[sv.total_frames - 1])), peak * 0.01)

            # D. attack + decay exceeding sample_frames
            for label, kw in (
                ("att_plus_dec_overrun", dict(attack=0.4, decay=0.3, sustain=0.5, sustain_level=0.5, release=0.1)),
                ("att_only_overrun", dict(attack=0.8, decay=0.0, sustain=0.5, sustain_level=1.0, release=0.1)),
            ):
                with self.subTest(case=label):
                    evt = SampleEvent(wav_half, 0.0, amp=0.5, loop=False, **kw)
                    sv, bl, _ = _render_voice(evt)
                    self.assertEqual(sv.total_frames, sr // 2)
                    self.assertEqual(sv.env.total, sr // 2)
                    self.assertEqual(sv.env.rel, min_fade)
                    peak = float(np.max(np.abs(bl)))
                    self.assertGreater(peak, 0.1)
                    max_tail_jump = float(np.max(np.abs(np.diff(bl[sv.total_frames - 250 : sv.total_frames + 50]))))
                    self.assertLess(max_tail_jump, peak * 0.03)
                    self.assertLess(abs(float(bl[sv.total_frames - 1])), peak * 0.01)

            # E. release=0.0 vs release > 0 (release-only overrun and non-overrun)
            sv_r0, bl_r0, _ = _render_voice(
                SampleEvent(wav_half, 0.0, amp=0.5, sustain=1.0, release=0.0, loop=False)
            )
            self.assertEqual(sv_r0.total_frames, sr // 2)
            self.assertEqual(sv_r0.env.total, sr // 2)
            self.assertEqual(sv_r0.env.rel, min_fade)
            peak_r0 = float(np.max(np.abs(bl_r0)))
            self.assertLess(float(np.max(np.abs(np.diff(bl_r0[sv_r0.total_frames - 250 : sv_r0.total_frames + 50])))), peak_r0 * 0.03)

            # Release-only overrun: note_off at 0.453s fits inside 0.5s with ~47ms remaining
            sv_rel_only, bl_ro, _ = _render_voice(
                SampleEvent(wav_half, 0.0, amp=0.5, sustain=0.45, release=0.4, loop=False)
            )
            self.assertEqual(sv_rel_only.total_frames, sr // 2)
            self.assertEqual(sv_rel_only.env.total, sr // 2)
            self.assertEqual(sv_rel_only.env.sus, int(0.45 * sr))
            self.assertGreater(sv_rel_only.env.rel, min_fade)
            peak_ro = float(np.max(np.abs(bl_ro)))
            self.assertLess(float(np.max(np.abs(np.diff(bl_ro[sv_rel_only.total_frames - 250 : sv_rel_only.total_frames + 50])))), peak_ro * 0.02)

            # Fits completely: uncapped
            sv_fit, _, _ = _render_voice(
                SampleEvent(wav_half, 0.0, amp=0.5, sustain=0.3, release=0.05, loop=False)
            )
            self.assertLess(sv_fit.total_frames, sr // 2)
            self.assertEqual(sv_fit.env.total, sv_fit.total_frames)
            self.assertEqual(sv_fit.env.sus, int(0.3 * sr))
            self.assertEqual(sv_fit.env.rel, int(0.05 * sr))


class TestSampleInstrument(unittest.TestCase):
    """Tests for Priority 3.3 multi-sample instrument (sampler)."""

    def setUp(self):
        clear_sample_cache()
        self.tmp = tempfile.TemporaryDirectory()
        self.inst_dir = os.path.join(self.tmp.name, "piano")
        os.makedirs(self.inst_dir, exist_ok=True)
        # Create pitched WAVs at C3 (48), G3 (55), C4 (60) with pp/ff layers, and G4 (67)
        self._write_sine_wav(os.path.join(self.inst_dir, "C3.wav"), freq=130.81, duration=0.4)
        self._write_sine_wav(os.path.join(self.inst_dir, "G3.wav"), freq=196.00, duration=0.4)
        self._write_sine_wav(os.path.join(self.inst_dir, "piano_C4_pp.wav"), freq=261.63, duration=0.4, amp=0.3)
        self._write_sine_wav(os.path.join(self.inst_dir, "piano_C4_ff.wav"), freq=261.63, duration=0.4, amp=0.9)
        self._write_sine_wav(os.path.join(self.inst_dir, "G4.wav"), freq=392.00, duration=0.4)

    def tearDown(self):
        get_session().reset()
        clear_sample_cache()
        self.tmp.cleanup()

    @staticmethod
    def _write_sine_wav(path, freq=440.0, duration=0.3, amp=0.6, sr=44100):
        n_frames = int(sr * duration)
        t = np.arange(n_frames, dtype=np.float64)
        pcm = np.clip(
            (amp * 32767.0 * np.sin((2.0 * np.pi * freq / sr) * t)).astype(np.int32),
            -32767,
            32767,
        ).astype("<i2")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

    def test_parse_sample_filename_conventions(self):
        # Standard note names, sharps, flats, 's' for sharp, negative octave, MIDI numbers, velocity tags, subdir layers
        self.assertEqual(parse_sample_filename("C4.wav"), (60.0, 0.5, "default"))
        self.assertEqual(parse_sample_filename("piano_F#3_mf.wav"), (54.0, 0.62, "mf"))
        self.assertEqual(parse_sample_filename("violin_Bb4_ff.wav"), (70.0, 0.90, "ff"))
        self.assertEqual(parse_sample_filename("Cs4_v2.wav"), (61.0, 2.0, "v2"))
        self.assertEqual(parse_sample_filename("A0_vel100.wav"), (21.0, 100.0, "v100"))
        self.assertEqual(parse_sample_filename("C-1.wav"), (0.0, 0.5, "default"))
        self.assertEqual(parse_sample_filename("60.wav"), (60.0, 0.5, "default"))
        self.assertEqual(parse_sample_filename("060_C4_pp.wav"), (60.0, 0.22, "pp"))
        self.assertEqual(parse_sample_filename("/root/pp/C4.wav", root_dir="/root"), (60.0, 0.22, "pp"))
        self.assertIsNone(parse_sample_filename("readme.txt"))
        self.assertIsNone(parse_sample_filename("drum_loop.wav"))

    def test_nearest_pitch_and_tie_breaking_and_velocity_layers(self):
        inst = get_sample_instrument(self.inst_dir)
        self.assertEqual(inst.root_notes, (48, 55, 60, 67))

        # Exact match C3 (48) -> semitone shift 0.0
        reg_c3, semi_c3 = inst.select(48.0, velocity=0.5)
        self.assertEqual(reg_c3.root_midi, 48.0)
        self.assertAlmostEqual(semi_c3, 0.0, places=6)

        # D3 (50) is 2 semitones above C3 (48) and 5 below G3 (55) -> selects C3 (+2 semitones)
        reg_d3, semi_d3 = inst.select(50.0, velocity=0.5)
        self.assertEqual(reg_d3.root_midi, 48.0)
        self.assertAlmostEqual(semi_d3, 2.0, places=6)

        # Equidistant tie-break: between G3 (55) and C4 (60) is 57.5 -> ties break toward higher pitch (60, -2.5 semitones)
        reg_tie, semi_tie = inst.select(57.5, velocity=0.5)
        self.assertEqual(reg_tie.root_midi, 60.0)
        self.assertAlmostEqual(semi_tie, -2.5, places=6)

        # Velocity layers on C4 (60): pp vs ff via float, dynamic mark, and MIDI velocity
        reg_pp, _ = inst.select(60.0, velocity=0.2)
        self.assertTrue(reg_pp.path.endswith("piano_C4_pp.wav"))
        reg_ff, _ = inst.select(60.0, velocity=0.9)
        self.assertTrue(reg_ff.path.endswith("piano_C4_ff.wav"))
        reg_dyn_pp, _ = inst.select(60.0, velocity="pp")
        self.assertTrue(reg_dyn_pp.path.endswith("piano_C4_pp.wav"))
        reg_dyn_ff, _ = inst.select(60.0, velocity="ff")
        self.assertTrue(reg_dyn_ff.path.endswith("piano_C4_ff.wav"))
        reg_midi_ff, _ = inst.select(60.0, velocity=115)
        self.assertTrue(reg_midi_ff.path.endswith("piano_C4_ff.wav"))

    def test_numbered_velocity_layers_normalised(self):
        vdir = os.path.join(self.tmp.name, "numbered")
        self._write_sine_wav(os.path.join(vdir, "C4_v1.wav"))
        self._write_sine_wav(os.path.join(vdir, "C4_v2.wav"))
        self._write_sine_wav(os.path.join(vdir, "C4_v3.wav"))
        inst = get_sample_instrument(vdir)
        self.assertTrue(inst.select(60, 0.1)[0].path.endswith("C4_v1.wav"))
        self.assertTrue(inst.select(60, 0.5)[0].path.endswith("C4_v2.wav"))
        self.assertTrue(inst.select(60, 0.9)[0].path.endswith("C4_v3.wav"))

    def test_dsl_sample_instrument_notes_chords_and_rests(self):
        session = get_session()
        session.reset()
        use_bpm(120)

        # Rest returns None and schedules nothing
        self.assertIsNone(sample_instrument(self.inst_dir, None))
        self.assertIsNone(sample_instrument(self.inst_dir, "r"))
        self.assertEqual(len(session.backend.sample_events), 0)

        # Single note with detune_cents and pitch offset
        sample_instrument(self.inst_dir, "D4", velocity="ff", pitch=1.0, detune_cents=50.0, amp=0.5, pan=-0.2)
        self.assertEqual(len(session.backend.sample_events), 1)
        ev = session.backend.sample_events[0]
        self.assertIsInstance(ev, SampleEvent)
        # D4 is 62 + 1.0 pitch = 63; nearest between C4(60) and G4(67) is C4(60) (+3 semitones) + 0.5 detune = +3.5 semitones
        self.assertTrue(ev.sample_path.endswith("piano_C4_ff.wav"))
        self.assertAlmostEqual(ev.rate, 2.0 ** (3.5 / 12.0), places=5)
        self.assertAlmostEqual(ev.midi_pitch, 63.5, places=5)
        self.assertAlmostEqual(ev.amp, 0.5)
        self.assertAlmostEqual(ev.pan, -0.2)

        # Chord triggers one SampleEvent per chord note
        session.reset()
        sample_instrument(self.inst_dir, chord("C4", "major"), amp=0.25)
        self.assertEqual(len(session.backend.sample_events), 3)
        self.assertEqual([round(e.midi_pitch, 4) for e in session.backend.sample_events], [60.0, 64.0, 67.0])

    def test_sample_instrument_beat_durations_in_start_tempo_map_and_bus(self):
        """AGENTS.md requirement: anything measured in beats must be tested at start, in mid-piece tempo_map, and inside bus(fx=...)."""
        # 1. At piece start (120 BPM -> 1 beat = 0.5 s)
        session = get_session()
        session.reset()
        use_bpm(120)
        sample_instrument(self.inst_dir, "C4", attack=0.2, sustain=0.5, release=0.3)
        ev_start = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_start.attack, 0.1, places=4)
        self.assertAlmostEqual(ev_start.sustain, 0.25, places=4)
        self.assertAlmostEqual(ev_start.release, 0.15, places=4)

        # 2. Inside a tempo_map entered mid-piece (at beat 2, BPM is 60 -> 1 beat = 1.0 s)
        session.reset()
        use_bpm(120)
        sleep(2.0)
        with tempo_map([(0, 60), (4, 60)]):
            sample_instrument(self.inst_dir, "C4", attack=0.2, sustain=0.5, release=0.3)
        ev_map = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_map.start_time, 1.0, places=4)
        self.assertAlmostEqual(ev_map.attack, 0.2, places=4)
        self.assertAlmostEqual(ev_map.sustain, 0.5, places=4)
        self.assertAlmostEqual(ev_map.release, 0.3, places=4)

        # 3. Inside a bus(fx=...)
        session.reset()
        use_bpm(120)
        with bus("sampler_bus", fx=[fx("reverb", room=0.4, mix=0.2)]):
            sample_instrument(self.inst_dir, "C4", attack=0.2, sustain=0.4, release=0.2)
        ev_bus = session.backend.sample_events[-1]
        self.assertEqual(ev_bus.bus, "sampler_bus")
        self.assertAlmostEqual(ev_bus.attack, 0.1, places=4)
        self.assertAlmostEqual(ev_bus.sustain, 0.2, places=4)
        self.assertAlmostEqual(ev_bus.release, 0.1, places=4)

    def test_sample_instrument_loud_errors(self):
        session = get_session()
        session.reset()
        # Missing directory
        with self.assertRaises(FileNotFoundError) as ctx_dir:
            sample_instrument(os.path.join(self.tmp.name, "nonexistent_dir"), "C4")
        self.assertIn(
            "pass an absolute path, e.g. `os.path.join(os.path.dirname(__file__), 'samples')`, or call `use_sample_dir()` inside `run_track`",
            str(ctx_dir.exception),
        )
        self.assertNotIn("add_sample_dir", str(ctx_dir.exception))

        # Empty directory or directory without pitched WAVs
        empty_dir = os.path.join(self.tmp.name, "unpitched")
        os.makedirs(empty_dir, exist_ok=True)
        self._write_sine_wav(os.path.join(empty_dir, "unpitched_loop.wav"))
        with self.assertRaises(ValueError) as ctx:
            sample_instrument(empty_dir, "C4")
        self.assertIn("No pitched audio samples found", str(ctx.exception))

        # Note number > 127 (likely Hz passed by mistake)
        with self.assertRaises(ValueError) as ctx_hz:
            sample_instrument(self.inst_dir, 440.0)
        self.assertIn("out of range 0..127", str(ctx_hz.exception))

        # Invalid velocity string
        with self.assertRaises(ValueError) as ctx_vel:
            sample_instrument(self.inst_dir, "C4", velocity="super_loud")
        self.assertIn("Unknown velocity dynamic", str(ctx_vel.exception))

        # Unknown keyword parameter
        with self.assertRaises(TypeError) as ctx_param:
            sample_instrument(self.inst_dir, "C4", nonexistent_param=1.0)
        self.assertIn("nonexistent_param", str(ctx_param.exception))

        # Invalid rate values (0, out of range, non-finite, bool)
        for bad_rate in (0, 0.05, -20, float("nan"), float("inf"), False, lambda b: 0):
            with self.assertRaises(ValueError) as ctx_rate:
                sample_instrument(self.inst_dir, "C4", rate=bad_rate)
            self.assertIn("[-10.0, -0.1]", str(ctx_rate.exception))
            self.assertIn("[0.1, 10.0]", str(ctx_rate.exception))

        # Invalid start/finish bounds (< 0, > 1, non-finite, bool, callable)
        for bound_param in ("start", "finish"):
            for bad_bound in (-0.1, 2, 4.0, float("nan"), float("inf"), False, lambda b: 1.5):
                with self.assertRaises(ValueError) as ctx_bound:
                    sample_instrument(self.inst_dir, "C4", **{bound_param: bad_bound})
                self.assertIn(bound_param, str(ctx_bound.exception))
                self.assertIn("[0.0, 1.0]", str(ctx_bound.exception))
                self.assertIn("fraction of the file", str(ctx_bound.exception))

        # Palette import-time use_sample_dir() repro from QUICKFIXES #3:
        # check_script surfaces the fix hint when folder is not found, and succeeds when
        # using os.path.join(os.path.dirname(__file__), 'samples', ...) or use_sample_dir() inside run_track.
        from monochord.check import check_script

        suite_dir = os.path.join(self.tmp.name, "qf3_suite")
        mvt_dir = os.path.join(suite_dir, "mvt1")
        suite_samples = os.path.join(suite_dir, "samples", "piano")
        os.makedirs(mvt_dir, exist_ok=True)
        os.makedirs(suite_samples, exist_ok=True)
        self._write_sine_wav(os.path.join(suite_samples, "C4.wav"), freq=261.63, duration=0.3)

        bad_song = os.path.join(mvt_dir, "bad_song.py")
        with open(bad_song, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "with run_track(None, play_after=False):\n"
                "    sample_instrument('piano', 'C4')\n"
            )
        bad_rep = check_script(bad_song, analyze_audio=False)
        self.assertFalse(bad_rep["ok"])
        self.assertIn(
            "pass an absolute path, e.g. `os.path.join(os.path.dirname(__file__), 'samples')`, or call `use_sample_dir()` inside `run_track`",
            bad_rep["errors"][0]["message"],
        )
        self.assertNotIn("add_sample_dir", bad_rep["errors"][0]["message"])

        good_song = os.path.join(mvt_dir, "good_song.py")
        with open(os.path.join(suite_dir, "palette.py"), "w", encoding="utf-8") as pf:
            pf.write(
                "import os\n"
                "from monochord import *\n"
                "SAMPLES_DIR = os.path.join(os.path.dirname(__file__), 'samples')\n"
                "PIANO_DIR = os.path.join(SAMPLES_DIR, 'piano')\n"
            )
        with open(good_song, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "from palette import SAMPLES_DIR, PIANO_DIR\n"
                "with run_track(None, play_after=False):\n"
                "    use_sample_dir(SAMPLES_DIR)\n"
                "    sample_instrument('piano', 'C4')\n"
                "    sample_instrument(PIANO_DIR, 'C4')\n"
            )
        good_rep = check_script(good_song, analyze_audio=False)
        self.assertTrue(good_rep["ok"], good_rep["errors"])

    def test_sample_instrument_render_and_numpy_parity(self):
        from monochord.check import check_script
        from monochord.render import render_script

        script_path = os.path.join(self.tmp.name, "song.py")
        inst_repr = repr(self.inst_dir)
        with open(script_path, "w") as f:
            f.write(
                f"from monochord import *\n"
                f"with run_track():\n"
                f"    use_bpm(120)\n"
                f"    sample_instrument({inst_repr}, 'C4', velocity='pp', sustain=0.3, release=0.1, amp=0.5)\n"
                f"    sleep(0.5)\n"
                f"    sample_instrument({inst_repr}, 'E4', velocity='ff', sustain=0.3, release=0.1, amp=0.6)\n"
                f"    sleep(0.5)\n"
            )
        chk = check_script(script_path)
        self.assertTrue(chk["ok"], chk)

        out_wav = os.path.join(self.tmp.name, "out.wav")
        rep = render_script(script_path, out_wav)
        self.assertTrue(rep["ok"], rep)
        self.assertGreater(rep["tracks"][0]["peak"], 0.05)

    def test_sample_instrument_envelope_outlasts_sample_warning(self):
        from monochord.check import check_script

        one_sec_dir = os.path.join(self.tmp.name, "one_sec_piano")
        os.makedirs(one_sec_dir, exist_ok=True)
        self._write_sine_wav(os.path.join(one_sec_dir, "C4.wav"), freq=261.63, duration=1.0)
        dir_repr = repr(one_sec_dir)

        # 0. Default loop=True (loop=None) sustains past the sample end without warning!
        script_loop = os.path.join(self.tmp.name, "loop_song.py")
        with open(script_loop, "w") as f:
            f.write(
                f"from monochord import *\n"
                f"with run_track():\n"
                f"    use_bpm(60)\n"
                f"    sample_instrument({dir_repr}, 'C4', sustain=4, release=1)\n"
                f"    sleep(1)\n"
            )
        chk_loop = check_script(script_loop, analyze_audio=False)
        self.assertTrue(chk_loop["ok"], chk_loop)
        self.assertEqual([w for w in chk_loop["warnings"] if "C4.wav" in w], [])

        session = get_session()
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(one_sec_dir, "C4", sustain=4, release=1)
        self.assertEqual(session.warnings, [])
        ev_looped = session.backend.sample_events[-1]
        self.assertTrue(ev_looped.loop)
        self.assertAlmostEqual(ev_looped.duration, 5.0, places=4)

        # 1. With loop=False, envelope outlasting sample stops at 1.0s and emits warning:
        script_path = os.path.join(self.tmp.name, "warn_song.py")
        with open(script_path, "w") as f:
            f.write(
                f"from monochord import *\n"
                f"with run_track():\n"
                f"    use_bpm(60)\n"
                f"    sample_instrument({dir_repr}, 'C4', sustain=4, release=1, loop=False)\n"
                f"    sleep(1)\n"
            )
        chk = check_script(script_path, analyze_audio=False)
        self.assertTrue(chk["ok"], chk)
        env_warnings = [w for w in chk["warnings"] if "C4.wav" in w]
        self.assertEqual(len(env_warnings), 1, chk["warnings"])
        self.assertIn("C4", env_warnings[0])
        self.assertIn("C4.wav", env_warnings[0])
        self.assertIn("5.00s", env_warnings[0])
        self.assertIn("1.00s", env_warnings[0])

        # 2. Rate-shifted sample with loop=False: C5 from C4.wav plays at 2.0x rate -> 0.50s effective sample length
        #    (Also emits the >3.5 semitone pitch-shift warning for +12.0 semitones)
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(one_sec_dir, "C5", sustain=0.6, release=0.2, loop=False)
        outlast_warns = [w for w in session.warnings if "outlasts" in w]
        shift_warns = [w for w in session.warnings if "pitch shift" in w]
        self.assertEqual(len(outlast_warns), 1, session.warnings)
        self.assertEqual(len(shift_warns), 1, session.warnings)
        self.assertIn("C5", outlast_warns[0])
        self.assertIn("C4.wav", outlast_warns[0])
        self.assertIn("0.80s", outlast_warns[0])
        self.assertIn("0.50s", outlast_warns[0])
        self.assertIn("+12.0 semitones", shift_warns[0])
        self.assertIn("2.00x rate", shift_warns[0])

        # 3. Fits within sample (including exact match) -> no warning
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(one_sec_dir, "C4", sustain=0.7, release=0.3, loop=False)
        sample_instrument(one_sec_dir, "C4", loop=False)
        self.assertEqual(session.warnings, [])

        # 4. AGENTS.md three beat-duration contexts (with loop=False):
        # (a) At piece start (120 BPM: 2.4 beats = 1.20s > 1.0s -> warns)
        session.reset()
        session.warnings.clear()
        use_bpm(120)
        sample_instrument(one_sec_dir, "C4", attack=0.4, sustain=1.2, release=0.8, loop=False)
        self.assertEqual(len(session.warnings), 1, session.warnings)
        self.assertIn("1.20s", session.warnings[0])
        self.assertIn("1.00s", session.warnings[0])

        # (b) Inside a tempo_map entered mid-piece (at 120 BPM 1.5 beats = 0.75s fits, but inside 60 BPM tempo_map 1.5 beats = 1.50s > 1.00s warns)
        session.reset()
        session.warnings.clear()
        use_bpm(120)
        sleep(2.0)
        with tempo_map([(0, 60), (4, 60)]):
            sample_instrument(one_sec_dir, "C4", attack=0.2, sustain=0.8, release=0.5, loop=False)
        self.assertEqual(len(session.warnings), 1, session.warnings)
        self.assertIn("1.50s", session.warnings[0])
        self.assertIn("1.00s", session.warnings[0])

        # (c) Inside a bus(fx=...)
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        with bus("sampler_bus", fx=[fx("reverb", room=0.4, mix=0.2)]):
            sample_instrument(one_sec_dir, "C4", sustain=1.5, release=0.5, loop=False)
        self.assertEqual(len(session.warnings), 1, session.warnings)
        self.assertIn("2.00s", session.warnings[0])
        self.assertIn("1.00s", session.warnings[0])

        # 5. Decayed sample (last 50 ms <= -48 dB relative to peak) does NOT warn with loop=False,
        #    while a sample whose last 50 ms are above -48 dB relative to peak DOES warn.
        import numpy as np

        sr = 44100
        t = np.arange(int(1.5 * sr), dtype=np.float64) / sr
        carrier = np.sin(2.0 * np.pi * 261.63 * t)

        # (a) Decayed sine exp(-6 * t) (~ -75.6 dB at 1.45s, -78.2 dB at 1.50s) -> NO warning
        decayed_dir = os.path.join(self.tmp.name, "decayed_piano")
        os.makedirs(decayed_dir, exist_ok=True)
        decayed_pcm = np.round(0.8 * carrier * np.exp(-6.0 * t) * 32767.0).astype("<i2")
        with wave.open(os.path.join(decayed_dir, "C4_p.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(decayed_pcm.tobytes())

        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(decayed_dir, "C4", amp=0.2, loop=False, sustain=4, release=2)
        self.assertEqual([w for w in session.warnings if "outlasts" in w], [])

        # (b) Boundary: last 50 ms at -50 dB (< -48 dB) relative to peak -> NO warning;
        #     last 50 ms at -45 dB (> -48 dB) relative to peak -> WARNS.
        tail_frames = int(round(0.05 * sr))
        env_below = np.ones_like(t)
        env_below[-tail_frames:] = 10.0 ** (-50.0 / 20.0)
        below_dir = os.path.join(self.tmp.name, "below_48db")
        os.makedirs(below_dir, exist_ok=True)
        with wave.open(os.path.join(below_dir, "C4.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(np.round(0.8 * carrier * env_below * 32767.0).astype("<i2").tobytes())

        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(below_dir, "C4", loop=False, sustain=4, release=2)
        self.assertEqual([w for w in session.warnings if "outlasts" in w], [])

        env_above = np.ones_like(t)
        env_above[-tail_frames:] = 10.0 ** (-45.0 / 20.0)
        above_dir = os.path.join(self.tmp.name, "above_48db")
        os.makedirs(above_dir, exist_ok=True)
        with wave.open(os.path.join(above_dir, "C4.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(np.round(0.8 * carrier * env_above * 32767.0).astype("<i2").tobytes())

        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(above_dir, "C4", loop=False, sustain=4, release=2)
        above_warns = [w for w in session.warnings if "outlasts" in w]
        self.assertEqual(len(above_warns), 1, session.warnings)
        self.assertIn("6.00s", above_warns[0])
        self.assertIn("1.50s", above_warns[0])

    def test_sample_instrument_rate_env_window_duration_and_overrun_warning(self):
        """Pitch curves integrate rate_env for window_duration, event.duration, and overrun warnings across start, tempo_map, and bus(fx=...)."""
        from monochord.check import check_script
        from monochord.dsl.api import in_thread
        from monochord.render import render_script

        sr = 44100
        one_sec_dir = os.path.join(self.tmp.name, "rate_env_sustained")
        os.makedirs(one_sec_dir, exist_ok=True)
        self._write_sine_wav(os.path.join(one_sec_dir, "C4.wav"), freq=261.63, duration=1.0)

        # 1. Repro 1: upward pitch curve (60 -> 72 in 0.01s, held to 0.9s) on 1.0s sustained sine
        #    Playback runs at 2.0x and exhausts the 1.0s buffer at ~0.5028s (NOT 0.9s).
        session = get_session()
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(
            one_sec_dir,
            [(0.0, 60), (0.01, 72), (0.9, 72)],
            sustain=0.8,
            release=0.1,
            loop=False,
        )
        ev_up = session.backend.sample_events[-1]
        sv_up = _SampleVoice(ev_up, 0, sr)
        expected_up_sec = sv_up.total_frames / float(sr)
        self.assertAlmostEqual(ev_up.duration, expected_up_sec, delta=0.002)
        self.assertAlmostEqual(ev_up.duration, 0.5028, delta=0.005)
        outlast_up = [w for w in session.warnings if "outlasts" in w]
        self.assertEqual(len(outlast_up), 1, session.warnings)
        self.assertIn("0.90s", outlast_up[0])
        self.assertIn("0.50s", outlast_up[0])

        # Verify check and render agree on the exact overrun warning and output non-silent audio
        script_repro1 = os.path.join(self.tmp.name, "repro1_upward_curve.py")
        out_wav = os.path.join(self.tmp.name, "repro1_out.wav")
        with open(script_repro1, "w", encoding="utf-8") as f:
            f.write(
                f"from monochord import *\n"
                f"with run_track({out_wav!r}):\n"
                f"    use_bpm(60)\n"
                f"    sample_instrument({one_sec_dir!r}, [(0.0, 60), (0.01, 72), (0.9, 72)], sustain=0.8, release=0.1, loop=False)\n"
                f"    sleep(1.0)\n"
            )
        chk = check_script(script_repro1, analyze_audio=False)
        self.assertTrue(chk["ok"], chk)
        chk_outlast = [w for w in chk["warnings"] if "outlasts" in w]
        self.assertEqual(len(chk_outlast), 1, chk["warnings"])
        self.assertIn("0.90s", chk_outlast[0])
        self.assertIn("0.50s", chk_outlast[0])

        ren = render_script(script_repro1, output=out_wav)
        self.assertTrue(ren["ok"], ren)
        ren_outlast = [w for w in ren["tracks"][0]["warnings"] if "outlasts" in w]
        self.assertEqual(ren_outlast, chk_outlast)
        self.assertGreater(ren["tracks"][0]["peak"], 0.05)

        # 2. All three AGENTS.md beat contexts for upward pitch curve:
        # (a) Piece start at 120 BPM (sustain=1.6, release=0.2 -> 0.90s env > ~0.501s buffer)
        session.reset()
        session.warnings.clear()
        use_bpm(120)
        sample_instrument(
            one_sec_dir,
            [(0.0, 60), (0.02, 72), (1.8, 72)],
            sustain=1.6,
            release=0.2,
            loop=False,
        )
        ev_a = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_a.duration, _SampleVoice(ev_a, 0, sr).total_frames / float(sr), delta=0.002)
        self.assertEqual(len([w for w in session.warnings if "outlasts" in w]), 1, session.warnings)

        # (b) Inside a mid-piece tempo_map (direct call)
        session.reset()
        session.warnings.clear()
        use_bpm(120)
        sleep(2.0)
        with tempo_map([(0, 60), (4, 60)]):
            sample_instrument(
                one_sec_dir,
                [(0.0, 60), (0.01, 72), (0.9, 72)],
                sustain=0.8,
                release=0.1,
                loop=False,
            )
        ev_b = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_b.duration, _SampleVoice(ev_b, 0, sr).total_frames / float(sr), delta=0.002)
        outlast_b = [w for w in session.warnings if "outlasts" in w]
        self.assertEqual(len(outlast_b), 1, session.warnings)
        self.assertIn("0.90s", outlast_b[0])
        self.assertIn("0.50s", outlast_b[0])

        # (c) Inside a bus(fx=...)
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        with bus("curve_bus", fx=[fx("reverb", room=0.4, mix=0.2)]):
            sample_instrument(
                one_sec_dir,
                [(0.0, 60), (0.01, 72), (0.9, 72)],
                sustain=0.8,
                release=0.1,
                loop=False,
            )
        ev_c = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_c.duration, _SampleVoice(ev_c, 0, sr).total_frames / float(sr), delta=0.002)
        outlast_c = [w for w in session.warnings if "outlasts" in w]
        self.assertEqual(len(outlast_c), 1, session.warnings)
        self.assertIn("0.90s", outlast_c[0])
        self.assertIn("0.50s", outlast_c[0])

        # 3. Downward pitch curve: 0.5x rate stretches 1.0s buffer to ~1.99s
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(
            one_sec_dir,
            [(0.0, 60), (0.01, 48), (1.8, 48)],
            sustain=1.5,
            release=0.2,
            loop=False,
        )
        ev_down_fit = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_down_fit.duration, 1.70, places=3)
        self.assertEqual([w for w in session.warnings if "outlasts" in w], [])

        # Exceeding the ~1.996s stretched buffer warns with 2.00s (not 1.00s)
        sample_instrument(
            one_sec_dir,
            [(0.0, 60), (0.01, 48), (2.4, 48)],
            sustain=2.2,
            release=0.2,
            loop=False,
        )
        ev_down_over = session.backend.sample_events[-1]
        expected_down_sec = _SampleVoice(ev_down_over, 0, sr).total_frames / float(sr)
        self.assertAlmostEqual(ev_down_over.duration, expected_down_sec, delta=0.002)
        self.assertAlmostEqual(ev_down_over.duration, 1.9956, delta=0.005)
        outlast_down = [w for w in session.warnings if "outlasts" in w]
        self.assertEqual(len(outlast_down), 1, session.warnings)
        self.assertIn("2.40s", outlast_down[0])
        self.assertIn("2.00s", outlast_down[0])

        # 4. Multi-segment pitch curve, start/finish slice, and reverse playback match _SampleVoice exhaustion
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        for kw in (
            dict(note=[(0.0, 60), (0.2, 72), (0.5, 55), (1.0, 67)], loop=False),
            dict(note=[(0.0, 60), (0.01, 72), (0.9, 72)], start=0.2, finish=0.8, sustain=0.5, release=0.1, loop=False),
            dict(note=[(0.0, 60), (0.4, 72), (1.0, 72)], rate=-1.0, loop=False),
        ):
            sample_instrument(one_sec_dir, **kw)
            ev_case = session.backend.sample_events[-1]
            sv_case = _SampleVoice(ev_case, 0, sr)
            self.assertAlmostEqual(ev_case.duration, sv_case.total_frames / float(sr), delta=0.002, msg=str(kw))
        # The start=0.2..finish=0.8 slice (~0.303s) with 0.60s envelope must warn
        slice_warns = [w for w in session.warnings if "outlasts" in w and "0.60s" in w]
        self.assertEqual(len(slice_warns), 1, session.warnings)
        self.assertIn("0.30s", slice_warns[0])

        # 5. Naturally decaying one-shot with upward pitch curve: duration shrinks to ~0.50s, NO false warning
        decayed_dir = os.path.join(self.tmp.name, "rate_env_decayed")
        os.makedirs(decayed_dir, exist_ok=True)
        t_dec = np.arange(sr, dtype=np.float64) / sr
        dec_pcm = np.round(0.8 * np.sin(2.0 * np.pi * 261.63 * t_dec) * np.exp(-8.0 * t_dec) * 32767.0).astype("<i2")
        with wave.open(os.path.join(decayed_dir, "C4.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(dec_pcm.tobytes())

        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(
            decayed_dir,
            [(0.0, 60), (0.01, 72), (0.9, 72)],
            sustain=0.8,
            release=0.1,
            loop=False,
        )
        ev_dec = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_dec.duration, 0.5028, delta=0.005)
        self.assertEqual([w for w in session.warnings if "outlasts" in w], [])

        # 6. Repro 2: _retime_inst_sample updates overrun warnings across mid-piece tempo_map changes
        # (a) Slowdown pushes env_sec > window_duration -> emits overrun warning!
        session.reset()
        session.warnings.clear()
        use_bpm(120)

        @in_thread
        def _slow_part():
            sleep(1.0)
            sample_instrument(one_sec_dir, "C4", sustain=1.2, release=0.3, loop=False)

        sleep(1.0)
        with tempo_map([(0, 60), (4, 60)]):
            sleep(4.0)
        ev_slow = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_slow.duration, 1.0, places=4)
        outlast_slow = [w for w in session.warnings if "outlasts" in w]
        self.assertEqual(len(outlast_slow), 1, session.warnings)
        self.assertIn("1.50s", outlast_slow[0])
        self.assertIn("1.00s", outlast_slow[0])

        # (b) Speedup shortens env_sec <= window_duration -> clears stale overrun warning!
        session.reset()
        session.warnings.clear()
        use_bpm(60)

        @in_thread
        def _fast_part():
            sleep(1.0)
            sample_instrument(one_sec_dir, "C4", sustain=1.2, release=0.3, loop=False)

        sleep(1.0)
        with tempo_map([(0, 120), (4, 120)]):
            sleep(4.0)
        ev_fast = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_fast.duration, 0.75, places=4)
        self.assertEqual([w for w in session.warnings if "outlasts" in w], [], session.warnings)

        # (c) Speedup clears retimed event's warning while an unrelated event with identical message keeps its warning
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(one_sec_dir, "C4", sustain=1.2, release=0.3, loop=False)

        @in_thread
        def _fast_part_shared():
            sleep(2.0)
            sample_instrument(one_sec_dir, "C4", sustain=1.2, release=0.3, loop=False)

        sleep(2.0)
        with tempo_map([(0, 120), (4, 120)]):
            sleep(4.0)
        shared_warns = [w for w in session.warnings if "outlasts" in w]
        self.assertEqual(len(shared_warns), 1, session.warnings)
        self.assertIn("1.50s", shared_warns[0])

        # (d) Further slowdown updates overrun numbers in-place without leaving duplicate warnings
        session.reset()
        session.warnings.clear()
        use_bpm(60)

        @in_thread
        def _slower_part():
            sleep(1.0)
            sample_instrument(one_sec_dir, "C4", sustain=1.2, release=0.3, loop=False)

        sleep(1.0)
        with tempo_map([(0, 30), (4, 30)]):
            sleep(4.0)
        slower_warns = [w for w in session.warnings if "outlasts" in w]
        self.assertEqual(len(slower_warns), 1, session.warnings)
        self.assertIn("3.00s", slower_warns[0])
        self.assertNotIn("1.50s", slower_warns[0])

        # (e) Retiming a pitch curve recomputes window_duration from the retimed rate_env and emits overrun warning
        session.reset()
        session.warnings.clear()
        use_bpm(60)

        @in_thread
        def _curve_retime_part():
            sleep(1.0)
            with bus("retime_bus", fx=[fx("lpf", cutoff=8000)]):
                # At 60 BPM: rate_env=[(0,1),(1,2),(2,2)] -> w_dur=0.7596s >= env_sec=0.70s (fits)
                # Retimed to 30 BPM: rate_env=[(0,1),(2,2),(4,2)] -> w_dur=0.8588s < env_sec=1.40s (warns!)
                sample_instrument(
                    one_sec_dir,
                    [(0.0, 60), (1.0, 72), (2.0, 72)],
                    sustain=0.6,
                    release=0.1,
                    loop=False,
                )

        sleep(1.0)
        with tempo_map([(0, 30), (4, 30)]):
            sleep(4.0)
        ev_cr = session.backend.sample_events[-1]
        sv_cr = _SampleVoice(ev_cr, 0, sr)
        self.assertAlmostEqual(ev_cr.duration, sv_cr.total_frames / float(sr), delta=0.002)
        self.assertAlmostEqual(ev_cr.duration, 0.8588, delta=0.005)
        cr_warns = [w for w in session.warnings if "outlasts" in w]
        self.assertEqual(len(cr_warns), 1, session.warnings)
        self.assertIn("1.40s", cr_warns[0])
        self.assertIn("0.86s", cr_warns[0])

        # (f) Dual-layer velocity crossfade with upward pitch curve: window_duration uses max of both layers
        xfade_dir = os.path.join(self.tmp.name, "rate_env_xfade")
        os.makedirs(xfade_dir, exist_ok=True)
        self._write_sine_wav(os.path.join(xfade_dir, "C4_p.wav"), freq=261.63, duration=1.0)
        self._write_sine_wav(os.path.join(xfade_dir, "C4_f.wav"), freq=261.63, duration=1.6)
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(
            xfade_dir,
            [(0.0, 60), (0.01, 72), (1.2, 72)],
            velocity=0.5,
            sustain=1.0,
            release=0.2,
            loop=False,
        )
        ev_xf = session.backend.sample_events[-1]
        sv_xf = _SampleVoice(ev_xf, 0, sr)
        self.assertAlmostEqual(ev_xf.duration, sv_xf.total_frames / float(sr), delta=0.002)
        self.assertAlmostEqual(ev_xf.duration, 0.8028, delta=0.005)
        xf_warns = [w for w in session.warnings if "outlasts" in w]
        self.assertEqual(len(xf_warns), 1, session.warnings)
        self.assertIn("1.20s", xf_warns[0])
        self.assertIn("0.80s", xf_warns[0])

    @staticmethod
    def _write_wav_with_smpl(path, samples, loop_start, loop_end, sr=44100):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        n_frames = len(samples)
        pcm_bytes = struct.pack(f"<{n_frames}h", *[int(max(-32767, min(32767, round(s * 32767.0)))) for s in samples])
        fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, sr, sr * 2, 2, 16)
        data_chunk = struct.pack("<4sI", b"data", len(pcm_bytes)) + pcm_bytes
        # 36-byte smpl header + 24-byte loop record = 60 bytes
        smpl_payload = struct.pack(
            "<9I6I",
            0, 0, int(1e9 / sr), 60, 0, 0, 0, 1, 0,
            0, 0, int(loop_start), int(loop_end), 0, 0,
        )
        smpl_chunk = struct.pack("<4sI", b"smpl", len(smpl_payload)) + smpl_payload
        riff_body = b"WAVE" + fmt_chunk + data_chunk + smpl_chunk
        with open(path, "wb") as f:
            f.write(struct.pack("<4sI", b"RIFF", len(riff_body)) + riff_body)

    def test_wav_smpl_chunk_loop_sustain_and_natural_tail_release(self):
        import math
        sr = 44100
        # 1.0s sample: 0..0.7s steady 440 Hz tone (100 frames/period at 441 Hz), 0.7s..1.0s decaying tail
        freq = 441.0  # exact 100 samples per period at 44100 Hz
        n_frames = sr
        loop_start = 8820   # 0.20s (exact multiple of 100)
        loop_end = 30870    # 0.70s (exact multiple of 100)
        tail_frames = n_frames - loop_end  # 13230 frames = 0.30s
        samples_with_tail = []
        for i in range(n_frames):
            base = 0.6 * math.sin(2.0 * math.pi * freq * i / sr)
            if i < loop_end:
                samples_with_tail.append(base)
            else:
                decay = 1.0 - (i - loop_end) / float(tail_frames)
                samples_with_tail.append(base * decay)

        smpl_dir = os.path.join(self.tmp.name, "smpl_inst")
        wav_tail_path = os.path.join(smpl_dir, "A4.wav")
        self._write_wav_with_smpl(wav_tail_path, samples_with_tail, loop_start, loop_end, sr=sr)

        buf = get_sample(wav_tail_path)
        self.assertEqual(buf.smpl_loop, (loop_start, loop_end))
        info = buf.get_loop_info()
        self.assertIsNotNone(info)
        ls, le, xf, has_tail = info
        self.assertEqual((ls, le, has_tail), (loop_start, loop_end, True))
        self.assertGreater(xf, 0)

        # Render 1s WAV sustained for 4s + 1s release = 5s
        session = get_session()
        session.reset()
        use_bpm(60)
        sample_instrument(smpl_dir, "A4", sustain=4.0, release=1.0, amp=0.8)
        ev = session.backend.sample_events[-1]
        self.assertTrue(ev.loop)
        self.assertAlmostEqual(ev.duration, 5.0, places=4)

        voice = _SampleVoice(ev, 0, sr)
        self.assertTrue(voice.loop_enabled)
        self.assertTrue(voice.has_tail)
        self.assertEqual(voice.total_frames, voice.env.total)
        self.assertGreaterEqual(voice.total_frames, 5 * sr)
        buf_l = np.zeros(voice.total_frames, dtype=np.float64)
        buf_r = np.zeros(voice.total_frames, dtype=np.float64)
        voice.mix_into(buf_l, buf_r, 0)
        # Check sustained body at t=2.5s..3.5s (well past the 1.0s sample length!) is loud and steady
        mid_slice = buf_l[int(2.5 * sr) : int(3.5 * sr)]
        mid_rms = float(np.sqrt(np.mean(mid_slice * mid_slice)))
        self.assertGreater(mid_rms, 0.20)

        # Also test natural tail default release when sustain is given and release is None
        session.reset()
        use_bpm(60)
        sample_instrument(smpl_dir, "A4", sustain=2.0)
        ev_auto_rel = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_auto_rel.release, 0.30, places=3)
        self.assertAlmostEqual(ev_auto_rel.duration, 2.30, places=3)

        # WAV with smpl chunk reaching end of file (no tail -> has_tail=False)
        no_tail_dir = os.path.join(self.tmp.name, "smpl_notail")
        wav_notail_path = os.path.join(no_tail_dir, "A4.wav")
        self._write_wav_with_smpl(wav_notail_path, samples_with_tail[:loop_end], loop_start, loop_end, sr=sr)
        buf_nt = get_sample(wav_notail_path)
        info_nt = buf_nt.get_loop_info()
        self.assertIsNotNone(info_nt)
        self.assertEqual(info_nt[0], loop_start)
        self.assertEqual(info_nt[1], loop_end)
        self.assertFalse(info_nt[3])

    def test_wav_auto_loop_steady_and_tailed_sustain_and_release(self):
        import math
        sr = 44100
        # 1. Steady 1.0s sine wave without smpl chunk (261.63 Hz, non-integer period!)
        steady_dir = os.path.join(self.tmp.name, "auto_steady")
        os.makedirs(steady_dir, exist_ok=True)
        steady_path = os.path.join(steady_dir, "C4.wav")
        self._write_sine_wav(steady_path, freq=261.63, duration=1.0, amp=0.6, sr=sr)

        buf_steady = get_sample(steady_path)
        self.assertIsNone(buf_steady.smpl_loop)
        info_steady = buf_steady.get_loop_info()
        self.assertIsNotNone(info_steady)
        ls, le, xf, has_tail = info_steady
        self.assertFalse(has_tail)
        self.assertGreater(le - ls, sr // 3)
        # Verify rising zero-crossing at loop_start and loop_end
        self.assertLessEqual(buf_steady.data_l[ls - 1], 0.0)
        self.assertGreater(buf_steady.data_l[ls], 0.0)
        self.assertLessEqual(buf_steady.data_l[le - 1], 0.0)
        self.assertGreater(buf_steady.data_l[le], 0.0)

        # Render 5.0s note (sustain=4, release=1) from 1.0s WAV and check seamless sustain
        evt_steady = SampleEvent(steady_path, 0.0, amp=0.8, sustain=4.0, release=1.0, duration=5.0, loop=True)
        v_steady = _SampleVoice(evt_steady, 0, sr)
        n_total = 5 * sr
        out_l = np.zeros(n_total, dtype=np.float64)
        out_r = np.zeros(n_total, dtype=np.float64)
        v_steady.mix_into(out_l, out_r, 0)
        # Check every 0.5s window during sustain [0.5s .. 3.5s] has consistent RMS (no dropouts)
        rms_windows = []
        for w in range(1, 7):
            seg = out_l[int(w * 0.5 * sr) : int((w + 1) * 0.5 * sr)]
            rms_windows.append(float(np.sqrt(np.mean(seg * seg))))
        for r in rms_windows:
            self.assertAlmostEqual(r, rms_windows[0], delta=0.02)
        # Check no sample-to-sample click across the entire sustain region [0.1s .. 3.9s]
        max_step = float(np.max(np.abs(np.diff(out_l[int(0.1 * sr) : int(3.9 * sr)]))))
        # For a 261.63 Hz sine wave of peak ~0.34, max derivative per sample is 2*pi*261.63/44100 * 0.34 ≈ 0.013
        self.assertLess(max_step, 0.03)

        # 2. Synthetic note with attack (0..0.05s), steady sustain (0.05..0.60s), and decaying tail (0.60..1.0s)
        tailed_dir = os.path.join(self.tmp.name, "auto_tailed")
        os.makedirs(tailed_dir, exist_ok=True)
        tailed_path = os.path.join(tailed_dir, "C4.wav")
        tailed_frames = []
        for i in range(sr):
            t = i / float(sr)
            if t < 0.05:
                env_a = t / 0.05
            elif t < 0.60:
                env_a = 1.0
            else:
                env_a = max(0.0, ((1.0 - t) / 0.40) ** 2)
            val = 0.6 * env_a * math.sin(2.0 * math.pi * 261.63 * t)
            tailed_frames.append(int(max(-32767, min(32767, round(val * 32767.0)))))
        with wave.open(tailed_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack(f"<{sr}h", *tailed_frames))

        buf_tailed = get_sample(tailed_path)
        info_tailed = buf_tailed.get_loop_info()
        self.assertIsNotNone(info_tailed)
        ls_t, le_t, xf_t, has_tail_t = info_tailed
        self.assertTrue(has_tail_t)
        # Loop end must be placed before the tail decays away
        self.assertLess(le_t, int(0.68 * sr))
        self.assertGreater(ls_t, int(0.05 * sr))

        evt_tailed = SampleEvent(tailed_path, 0.0, amp=0.8, sustain=3.0, release=0.4, duration=3.4, loop=True)
        v_tailed = _SampleVoice(evt_tailed, 0, sr)
        n_t = int(3.4 * sr)
        tl = np.zeros(n_t, dtype=np.float64)
        tr = np.zeros(n_t, dtype=np.float64)
        v_tailed.mix_into(tl, tr, 0)
        # Sustain at t=2.0..2.8s should still be at full sustain RMS
        sus_seg = tl[int(2.0 * sr) : int(2.8 * sr)]
        sus_rms = float(np.sqrt(np.mean(sus_seg * sus_seg)))
        self.assertGreater(sus_rms, 0.20)
        # Release at t=3.0..3.4s fades smoothly to zero
        rel_end_seg = tl[int(3.35 * sr) : n_t]
        rel_end_rms = float(np.sqrt(np.mean(rel_end_seg * rel_end_seg)))
        self.assertLess(rel_end_rms, 0.02)

    def test_sample_loop_sustain_beat_durations_in_start_tempo_map_and_bus(self):
        """AGENTS.md requirement: looped sustain beat durations tested at start, in mid-piece tempo_map, and inside bus(fx=...)."""
        one_sec_dir = os.path.join(self.tmp.name, "loop_beats_piano")
        os.makedirs(one_sec_dir, exist_ok=True)
        self._write_sine_wav(os.path.join(one_sec_dir, "C4.wav"), freq=261.63, duration=1.0)

        # 1. At piece start (120 BPM: attack=0.5, sustain=4.0, release=1.5 beats -> 0.25 + 2.0 + 0.75 = 3.0s > 1.0s sample)
        session = get_session()
        session.reset()
        use_bpm(120)
        sample_instrument(one_sec_dir, "C4", attack=0.5, sustain=4.0, release=1.5)
        ev_start = session.backend.sample_events[-1]
        self.assertTrue(ev_start.loop)
        self.assertAlmostEqual(ev_start.attack, 0.25, places=4)
        self.assertAlmostEqual(ev_start.sustain, 2.0, places=4)
        self.assertAlmostEqual(ev_start.release, 0.75, places=4)
        self.assertAlmostEqual(ev_start.duration, 3.0, places=4)

        # 2. Inside a tempo_map entered mid-piece (120 BPM for 2 beats = 1.0s, then 60 BPM tempo_map where 3.0 beats = 3.0s)
        session.reset()
        use_bpm(120)
        sleep(2.0)
        with tempo_map([(0, 60), (8, 60)]):
            sample_instrument(one_sec_dir, "C4", attack=0.5, sustain=2.0, release=0.5)
        ev_tm = session.backend.sample_events[-1]
        self.assertTrue(ev_tm.loop)
        self.assertAlmostEqual(ev_tm.start_time, 1.0, places=4)
        self.assertAlmostEqual(ev_tm.attack, 0.5, places=4)
        self.assertAlmostEqual(ev_tm.sustain, 2.0, places=4)
        self.assertAlmostEqual(ev_tm.release, 0.5, places=4)
        self.assertAlmostEqual(ev_tm.duration, 3.0, places=4)

        # 3. Inside a bus(fx=...)
        session.reset()
        use_bpm(60)
        with bus("loop_sampler_bus", fx=[fx("reverb", room=0.3, mix=0.2)]):
            sample_instrument(one_sec_dir, "C4", attack=0.2, sustain=2.0, release=0.8)
        ev_bus = session.backend.sample_events[-1]
        self.assertTrue(ev_bus.loop)
        self.assertEqual(ev_bus.bus, "loop_sampler_bus")
        self.assertAlmostEqual(ev_bus.duration, 3.0, places=4)

    def test_sample_voice_loop_numpy_python_parity_and_block_continuity(self):
        import math
        sr = 44100
        freq = 441.0
        n_frames = int(0.4 * sr)  # 0.4s WAV
        loop_start = int(0.08 * sr)
        loop_end = int(0.28 * sr)
        tail_len = n_frames - loop_end
        samples = [
            0.5 * math.sin(2.0 * math.pi * freq * i / sr) * (1.0 if i < loop_end else (1.0 - (i - loop_end) / float(tail_len)))
            for i in range(n_frames)
        ]

        wav_tail = os.path.join(self.tmp.name, "parity_tail.wav")
        self._write_wav_with_smpl(wav_tail, samples, loop_start, loop_end, sr=sr)

        wav_notail = os.path.join(self.tmp.name, "parity_notail.wav")
        self._write_wav_with_smpl(wav_notail, samples[:loop_end], loop_start, loop_end, sr=sr)

        block_sizes = [1000, 777, 5000]
        for wav_path in (wav_tail, wav_notail):
            evt = SampleEvent(
                wav_path,
                start_time=0.0,
                amp=0.75,
                pan=-0.2,
                rate=1.12,
                attack=0.05,
                decay=0.05,
                sustain=0.8,
                release=0.25,
                sustain_level=0.8,
                cutoff=2500.0,
                duration=1.15,
                loop=True,
            )
            v_single_np = _SampleVoice(evt, 0, sr)
            total = v_single_np.total_frames
            self.assertEqual(total, v_single_np.env.total)
            self.assertAlmostEqual(total / sr, 1.15, places=3)

            np_l = np.zeros(total, dtype=np.float64)
            np_r = np.zeros(total, dtype=np.float64)
            v_single_np._mix_numpy(np_l, np_r, 0, total)

            # Block continuity in NumPy across [1000, 777, 5000, ...]
            v_chunk_np = _SampleVoice(evt, 0, sr)
            chk_np_l = np.zeros(total, dtype=np.float64)
            chk_np_r = np.zeros(total, dtype=np.float64)
            pos = 0
            bi = 0
            while pos < total:
                step_n = min(block_sizes[bi % len(block_sizes)], total - pos)
                v_chunk_np._mix_numpy(chk_np_l, chk_np_r, pos, step_n)
                pos += step_n
                bi += 1

            max_diff_np_blk = max(
                float(np.max(np.abs(np_l - chk_np_l))),
                float(np.max(np.abs(np_r - chk_np_r))),
            )
            self.assertLess(max_diff_np_blk, 1e-12)

    def test_sample_instrument_inspect_summary_and_pitch_shift_warning(self):
        from monochord.check import check_script

        inst = get_sample_instrument(self.inst_dir)
        summary = inst.inspect_summary(name="piano", rel_path="samples/piano")
        self.assertEqual(summary["name"], "piano")
        self.assertEqual(summary["rel_path"], "samples/piano")
        self.assertEqual(summary["sample_count"], 5)
        self.assertEqual(summary["pitch_count"], 4)
        self.assertEqual(summary["root_notes"], [48, 55, 60, 67])
        self.assertEqual(summary["note_range"], [48, 67])
        self.assertEqual(summary["note_range_names"], ["C3 (48)", "G4 (67)"])
        self.assertEqual(summary["max_gap_semitones"], 7)
        self.assertEqual(
            summary["gaps"],
            [
                {"from_midi": 48, "to_midi": 55, "from": "C3", "to": "G3", "semitones": 7},
                {"from_midi": 55, "to_midi": 60, "from": "G3", "to": "C4", "semitones": 5},
                {"from_midi": 60, "to_midi": 67, "from": "C4", "to": "G4", "semitones": 7},
            ],
        )
        self.assertEqual(summary["velocity_layers"], ["pp", "ff"])
        self.assertAlmostEqual(summary["shortest_sample_sec"], 0.4, places=2)
        self.assertAlmostEqual(summary["longest_sample_sec"], 0.4, places=2)

        # Within <= 3.5 semitones from nearest root in {C3(48), G3(55), C4(60), G4(67)}: no warning
        session = get_session()
        session.reset()
        session.warnings.clear()
        use_bpm(120)
        sample_instrument(self.inst_dir, "D#3")  # +3.0st from C3
        sample_instrument(self.inst_dir, "E3")   # -3.0st from G3
        sample_instrument(self.inst_dir, "D4", pitch=1.0, detune_cents=50.0)  # +3.5st from C4
        self.assertEqual(session.warnings, [])

        # > 3.5 semitones away (e.g. B4 = 71 -> +4.0st from G4(67), F2 = 41 -> -7.0st from C3(48)): warns and deduplicates
        sample_instrument(self.inst_dir, "B4")
        sample_instrument(self.inst_dir, "B4")  # duplicate should not append a second entry
        sample_instrument(self.inst_dir, "F2")
        self.assertEqual(len(session.warnings), 2, session.warnings)
        self.assertIn("sample_instrument('piano', 'B4')", session.warnings[0])
        self.assertIn("from nearest sample 'G4.wav' (root G4)", session.warnings[0])
        self.assertIn("+4.0 semitones", session.warnings[0])
        self.assertIn("1.26x rate", session.warnings[0])
        self.assertIn("sample_instrument('piano', 'F2')", session.warnings[1])
        self.assertIn("from nearest sample 'C3.wav' (root C3)", session.warnings[1])
        self.assertIn("-7.0 semitones", session.warnings[1])
        self.assertIn("0.67x rate", session.warnings[1])

        # Breakpoint pitch glide: locks onset sample at note start and says 'from onset sample' (not 'from nearest sample'),
        # even when the glide destination is an exact sample in the folder (Quickfix 14).
        glide_inst_dir = os.path.join(self.tmp.name, "inst")
        os.makedirs(glide_inst_dir, exist_ok=True)
        self._write_sine_wav(os.path.join(glide_inst_dir, "C2_mf.wav"), freq=65.41, duration=0.4)
        self._write_sine_wav(os.path.join(glide_inst_dir, "F#2_mf.wav"), freq=92.50, duration=0.4)

        session.reset()
        session.warnings.clear()
        use_bpm(120)
        sample_instrument(glide_inst_dir, [(0, "C2"), (4, "F#2")])
        sample_instrument(self.inst_dir, [(0, 48.0), (8, 60.0)])
        sample_instrument(self.inst_dir, [(0, "C3"), (4, "E3")])  # +4.0 semitones (3.5 < shift <= 5.0 branch)
        self.assertEqual(len(session.warnings), 3, session.warnings)
        self.assertIn(
            "sample_instrument('inst', 'F#2 (42)'): pitch shift +6.0 semitones from onset sample 'C2_mf.wav' (root C2)",
            session.warnings[0],
        )
        self.assertNotIn("from nearest sample", session.warnings[0])
        self.assertIn(
            "sample_instrument('piano', 'C4 (60)'): pitch shift +12.0 semitones from onset sample 'C3.wav' (root C3)",
            session.warnings[1],
        )
        self.assertNotIn("from nearest sample", session.warnings[1])
        self.assertIn(
            "sample_instrument('piano', 'E3 (52)'): pitch shift +4.0 semitones from onset sample 'C3.wav' (root C3)",
            session.warnings[2],
        )
        self.assertNotIn("from nearest sample", session.warnings[2])

        # Verify `monochord check` surfaces the pitch-shift warning in report["warnings"]
        script_path = os.path.join(self.tmp.name, "pitch_shift_warn.py")
        inst_repr = repr(self.inst_dir)
        with open(script_path, "w") as f:
            f.write(
                f"from monochord import *\n"
                f"with run_track():\n"
                f"    use_bpm(120)\n"
                f"    sample_instrument({inst_repr}, 'C5', release=0.3)\n"
                f"    sleep(0.5)\n"
            )
        chk = check_script(script_path, analyze_audio=False)
        self.assertTrue(chk["ok"], chk)
        shift_w = [w for w in chk["warnings"] if "pitch shift" in w]
        self.assertEqual(len(shift_w), 1, chk["warnings"])
        self.assertIn("+5.0 semitones", shift_w[0])
        self.assertIn("G4.wav", shift_w[0])

    def test_sample_instrument_in_thread_with_amp_env_tempo_map_bus_and_dynamics(self):
        from monochord.check import check_script
        from monochord.dsl.api import crescendo, dynamics, in_thread

        # Exact repro from QUICKFIXES.md: in_thread(lambda: sample_instrument("inst", "C4", sustain=2)) -> monochord check
        script_path = os.path.join(self.tmp.name, "repro_inst_thread.py")
        inst_repr = repr(self.inst_dir)
        with open(script_path, "w") as f:
            f.write(
                f"from monochord import *\n"
                f"with run_track():\n"
                f"    use_bpm(120)\n"
                f"    in_thread(lambda: sample_instrument({inst_repr}, 'C4', sustain=2))\n"
            )
        chk = check_script(script_path, analyze_audio=False)
        self.assertTrue(chk["ok"], chk)

        # 1. At piece start & inside a thread with amp, pan, cutoff, and note breakpoint lists
        session = get_session()
        session.reset()
        use_bpm(60)
        in_thread(
            lambda: sample_instrument(
                self.inst_dir,
                [(0, "C4"), (1, "G4")],
                amp=[(0, 0.25), (1, 0.75)],
                pan=[(0, -0.5), (1, 0.5)],
                cutoff=[(0, 800), (1, 2400)],
                sustain=1.0,
            )
        )
        ev_start = session.backend.sample_events[-1]
        self.assertEqual(ev_start.amp_env, ((0.0, 0.25), (1.0, 0.75)))
        self.assertEqual(ev_start.pan_env, ((0.0, -0.5), (1.0, 0.5)))
        self.assertEqual(ev_start.cutoff_env, ((0.0, 800.0), (1.0, 2400.0)))
        self.assertEqual(len(ev_start.rate_env), 2)
        self.assertAlmostEqual(ev_start.rate_env[0][0], 0.0, places=5)
        self.assertAlmostEqual(ev_start.rate_env[1][0], 1.0, places=5)

        # 2. Inside a tempo_map entered mid-piece (including conductor retiming of in_thread events
        # and dynamics / crescendo folding without missing or double-applying dynamics)
        session.reset()
        use_bpm(60)  # Initially 60 BPM (1 beat = 1.0s)

        def _worker():
            sleep(2)  # beat 2
            # Crescendo from 0.5 at beat 2 to 1.0 at beat 4
            with crescendo(0.5, 1.0, beats=2, curve="linear"):
                sample_instrument(
                    self.inst_dir,
                    [(0, "C4"), (2, "G4")],
                    amp=[(0, 0.8), (1, 0.8), (2, 0.8)],
                    pan=[(0, -0.4), (2, 0.4)],
                    cutoff=[(0, 1000), (2, 3000)],
                    sustain=2.0,
                )

        in_thread(_worker)
        # Conductor enters a mid-piece tempo_map at beat 2 jumping to 120 BPM (1 beat = 0.5s),
        # which triggers _retime_inst_sample on the thread's already-scheduled event!
        sleep(2)
        with tempo_map([(0, 120), (4, 120)]):
            sleep(2)

        ev_tm = session.backend.sample_events[-1]
        # Beat 0..2 at 60 BPM = 2.0s; from beat 2 onwards at 120 BPM, 1 beat = 0.5s, 2 beats = 1.0s
        self.assertAlmostEqual(ev_tm.start_time, 2.0, places=5)
        self.assertAlmostEqual(ev_tm.sustain, 1.0, places=5)
        # Check retimed timestamps AND that dynamics (0.5, 0.75, 1.0 * 0.8 = 0.4, 0.6, 0.8) were applied once
        self.assertEqual(len(ev_tm.amp_env), 3)
        self.assertAlmostEqual(ev_tm.amp_env[0][0], 0.0, places=5)
        self.assertAlmostEqual(ev_tm.amp_env[0][1], 0.8 * 0.5, places=5)
        self.assertAlmostEqual(ev_tm.amp_env[1][0], 0.5, places=5)
        self.assertAlmostEqual(ev_tm.amp_env[1][1], 0.8 * 0.75, places=5)
        self.assertAlmostEqual(ev_tm.amp_env[2][0], 1.0, places=5)
        self.assertAlmostEqual(ev_tm.amp_env[2][1], 0.8 * 1.0, places=5)
        # Pan, cutoff, and rate_env should also be retimed to 1.0s for the 2-beat offset
        self.assertAlmostEqual(ev_tm.pan_env[1][0], 1.0, places=5)
        self.assertAlmostEqual(ev_tm.pan_env[1][1], 0.4, places=5)
        self.assertAlmostEqual(ev_tm.cutoff_env[1][0], 1.0, places=5)
        self.assertAlmostEqual(ev_tm.cutoff_env[1][1], 3000.0, places=5)
        self.assertAlmostEqual(ev_tm.rate_env[1][0], 1.0, places=5)

        # 3. Inside a bus(fx=...)
        session.reset()
        use_bpm(120)  # 1 beat = 0.5s
        with bus("inst_thread_bus", fx=[fx("reverb", room=0.3, mix=0.2)], amp=0.5):
            in_thread(
                lambda: sample_instrument(
                    self.inst_dir,
                    "C4",
                    amp=[(0, 0.4), (2, 0.8)],
                    sustain=2.0,
                )
            )
        ev_bus = session.backend.sample_events[-1]
        self.assertEqual(ev_bus.bus, "inst_thread_bus")
        self.assertAlmostEqual(ev_bus.amp_env[0][0], 0.0, places=5)
        self.assertAlmostEqual(ev_bus.amp_env[0][1], 0.4 * 0.5, places=5)
        self.assertAlmostEqual(ev_bus.amp_env[1][0], 1.0, places=5)
        self.assertAlmostEqual(ev_bus.amp_env[1][1], 0.8 * 0.5, places=5)


class TestPriority1FastSampledInstruments(unittest.TestCase):
    """Tests for Priority 1: Fast sampled instruments (numpy decoding, cross-session LRU cache, lazy loop search, per-session folder scan)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        clear_sample_cache()
        get_session().reset()

    def tearDown(self):
        from monochord.core.samples import set_sample_cache_max_bytes
        set_sample_cache_max_bytes(512 * 1024 * 1024)
        clear_sample_cache()

    @staticmethod
    def _make_raw_wav(path: str, format_tag: int, channels: int, sr: int, bits: int, payload: bytes) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        byte_rate = sr * channels * (bits // 8)
        block_align = channels * (bits // 8)
        fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, format_tag, channels, sr, byte_rate, block_align, bits)
        data_chunk = struct.pack("<4sI", b"data", len(payload)) + payload
        riff_body = b"WAVE" + fmt_chunk + data_chunk
        with open(path, "wb") as f:
            f.write(struct.pack("<4sI", b"RIFF", len(riff_body)) + riff_body)

    def test_numpy_decode_all_formats_and_no_list_copies(self):
        sr = 44100
        # 1. 8-bit unsigned PCM (mono & stereo)
        p8_mono = os.path.join(self.tmp.name, "pcm8_mono.wav")
        self._make_raw_wav(p8_mono, 1, 1, sr, 8, bytes([128, 192, 64, 255]))
        b8m = load_sample(p8_mono)
        self.assertIsInstance(b8m.left, np.ndarray)
        self.assertIsInstance(b8m.right, np.ndarray)
        self.assertIsInstance(b8m.mono, np.ndarray)
        self.assertIs(b8m.left, b8m.right)
        self.assertIs(b8m.mono, b8m.left)
        self.assertIs(b8m.left_np, b8m.left)
        self.assertIs(b8m.right_np, b8m.right)
        self.assertIs(b8m.mono_np, b8m.mono)
        self.assertIs(b8m.data_l, b8m.left)
        self.assertIs(b8m.data_r, b8m.right)
        np.testing.assert_allclose(b8m.left[:3], [0.0, 0.5, -0.5], atol=1e-6)

        p8_st = os.path.join(self.tmp.name, "pcm8_st.wav")
        self._make_raw_wav(p8_st, 1, 2, sr, 8, bytes([192, 64, 128, 192]))
        b8s = load_sample(p8_st)
        self.assertIsInstance(b8s.left, np.ndarray)
        self.assertIsNot(b8s.left, b8s.right)
        np.testing.assert_allclose(b8s.left, [0.5, 0.0], atol=1e-6)
        np.testing.assert_allclose(b8s.right, [-0.5, 0.5], atol=1e-6)
        np.testing.assert_allclose(b8s.mono, [0.0, 0.25], atol=1e-6)

        # 2. 16-bit signed PCM (mono & stereo)
        p16_st = os.path.join(self.tmp.name, "pcm16_st.wav")
        self._make_raw_wav(p16_st, 1, 2, sr, 16, struct.pack("<4h", 16384, -16384, -8192, 8192))
        b16s = load_sample(p16_st)
        np.testing.assert_allclose(b16s.left, [0.5, -0.25], atol=1e-6)
        np.testing.assert_allclose(b16s.right, [-0.5, 0.25], atol=1e-6)

        # 3. 24-bit signed PCM (mono & stereo) via padded int32 view
        p24_mono = os.path.join(self.tmp.name, "pcm24_mono.wav")
        raw24_m = (
            (4194304).to_bytes(3, "little", signed=True)
            + (-4194304).to_bytes(3, "little", signed=True)
            + (8388607).to_bytes(3, "little", signed=True)
            + (-8388608).to_bytes(3, "little", signed=True)
        )
        self._make_raw_wav(p24_mono, 1, 1, sr, 24, raw24_m)
        b24m = load_sample(p24_mono)
        self.assertIs(b24m.left, b24m.right)
        np.testing.assert_allclose(b24m.left, [0.5, -0.5, 8388607 / 8388608.0, -1.0], atol=1e-7)

        p24_st = os.path.join(self.tmp.name, "pcm24_st.wav")
        raw24_s = (
            (4194304).to_bytes(3, "little", signed=True)
            + (-2097152).to_bytes(3, "little", signed=True)
            + (-4194304).to_bytes(3, "little", signed=True)
            + (2097152).to_bytes(3, "little", signed=True)
        )
        self._make_raw_wav(p24_st, 1, 2, sr, 24, raw24_s)
        b24s = load_sample(p24_st)
        np.testing.assert_allclose(b24s.left, [0.5, -0.5], atol=1e-7)
        np.testing.assert_allclose(b24s.right, [-0.25, 0.25], atol=1e-7)

        # 4. 32-bit signed PCM (mono & stereo)
        p32_st = os.path.join(self.tmp.name, "pcm32_st.wav")
        self._make_raw_wav(p32_st, 1, 2, sr, 32, struct.pack("<4i", 1073741824, -1073741824, -536870912, 536870912))
        b32s = load_sample(p32_st)
        np.testing.assert_allclose(b32s.left, [0.5, -0.25], atol=1e-7)
        np.testing.assert_allclose(b32s.right, [-0.5, 0.25], atol=1e-7)

        # 5. 32-bit IEEE float (mono & stereo, with clipping to [-1, 1])
        pf32_st = os.path.join(self.tmp.name, "f32_st.wav")
        self._make_raw_wav(pf32_st, 3, 2, sr, 32, struct.pack("<4f", 0.25, -0.75, 1.5, -1.5))
        bf32s = load_sample(pf32_st)
        np.testing.assert_allclose(bf32s.left, [0.25, 1.0], atol=1e-6)
        np.testing.assert_allclose(bf32s.right, [-0.75, -1.0], atol=1e-6)

        # 6. 64-bit IEEE float (mono & stereo)
        pf64_st = os.path.join(self.tmp.name, "f64_st.wav")
        self._make_raw_wav(pf64_st, 3, 2, sr, 64, struct.pack("<4d", 0.125, -0.375, -0.625, 0.875))
        bf64s = load_sample(pf64_st)
        np.testing.assert_allclose(bf64s.left, [0.125, -0.625], atol=1e-9)
        np.testing.assert_allclose(bf64s.right, [-0.375, 0.875], atol=1e-9)

        # Ensure no attribute on SampleBuffer is a Python list of floats
        for attr_val in bf64s.__dict__.values():
            self.assertNotIsInstance(attr_val, list)

    def test_process_wide_cache_across_sessions_invalidation_and_lru_eviction(self):
        from unittest.mock import patch
        import monochord.core.samples as samples_mod
        from monochord.check import check_script
        from monochord.core.samples import (
            get_sample_cache_bytes,
            get_sample_cache_max_bytes,
            set_sample_cache_max_bytes,
        )

        wav_a = os.path.join(self.tmp.name, "a.wav")
        self._make_raw_wav(wav_a, 1, 1, 44100, 16, struct.pack("<1000h", *([8192] * 1000)))

        with patch.object(samples_mod, "_decode_wav_data", wraps=samples_mod._decode_wav_data) as spy_decode:
            # Session 1
            s1 = get_session()
            s1.reset()
            s1.sample_cache.clear()
            buf1 = get_sample(wav_a)
            self.assertEqual(spy_decode.call_count, 1)

            # Session 2 (simulating consecutive check_script / new Session)
            s1.reset()
            s1.sample_cache.clear()
            buf2 = get_sample(wav_a)
            self.assertIs(buf1, buf2)
            self.assertEqual(spy_decode.call_count, 1)

            # Consecutive check_script runs sharing the WAV do not decode again
            script_path = os.path.join(self.tmp.name, "check_cached.py")
            with open(script_path, "w") as f:
                f.write(
                    f"from monochord import *\n"
                    f"with run_track():\n"
                    f"    sample({wav_a!r})\n"
                    f"    sleep(0.5)\n"
                )
            rep1 = check_script(script_path, analyze_audio=False)
            rep2 = check_script(script_path, analyze_audio=False)
            self.assertTrue(rep1["ok"])
            self.assertTrue(rep2["ok"])
            self.assertEqual(spy_decode.call_count, 1)

            # Overwriting file on disk (changing size and/or mtime_ns) invalidates cache
            self._make_raw_wav(wav_a, 1, 1, 44100, 16, struct.pack("<2000h", *([-8192] * 2000)))
            s1.sample_cache.clear()
            buf3 = get_sample(wav_a)
            self.assertIsNot(buf3, buf1)
            self.assertEqual(buf3.n_frames, 2000)
            self.assertAlmostEqual(float(buf3.left[0]), -0.25, places=4)
            self.assertEqual(spy_decode.call_count, 2)

        # LRU eviction bounded by total bytes
        clear_sample_cache()
        wav1 = os.path.join(self.tmp.name, "lru1.wav")
        wav2 = os.path.join(self.tmp.name, "lru2.wav")
        wav3 = os.path.join(self.tmp.name, "lru3.wav")
        payload = struct.pack("<2000h", *([4096] * 2000))  # 2000 frames -> mono float64 = 16,000 bytes
        for p in (wav1, wav2, wav3):
            self._make_raw_wav(p, 1, 1, 44100, 16, payload)

        # Cap cache at 32,000 bytes (fits 2 mono 2000-frame buffers of 16,000 bytes each, not 3)
        set_sample_cache_max_bytes(32000)
        self.assertEqual(get_sample_cache_max_bytes(), 32000)
        b_lru1 = load_sample(wav1)
        self.assertEqual(b_lru1.nbytes, 16000)
        b_lru2 = load_sample(wav2)
        self.assertEqual(get_sample_cache_bytes(), 32000)
        # Touch wav1 so wav2 becomes least-recently-used
        _ = load_sample(wav1)
        # Loading wav3 should evict wav2, keeping wav1 and wav3
        _ = load_sample(wav3)
        self.assertLessEqual(get_sample_cache_bytes(), 32000)
        cached_paths = [k[0] for k in samples_mod._PCM_CACHE.keys()]
        self.assertIn(os.path.abspath(wav1), cached_paths)
        self.assertIn(os.path.abspath(wav3), cached_paths)
        self.assertNotIn(os.path.abspath(wav2), cached_paths)

    def test_lazy_loop_computation_on_demand(self):
        from unittest.mock import patch
        import math

        sr = 44100
        inst_dir = os.path.join(self.tmp.name, "lazy_inst")
        os.makedirs(inst_dir, exist_ok=True)
        wav_path = os.path.join(inst_dir, "C4.wav")
        samples = [int(round(0.5 * math.sin(2.0 * math.pi * 261.63 * i / sr) * 32767)) for i in range(sr)]
        self._make_raw_wav(wav_path, 1, 1, sr, 16, struct.pack(f"<{sr}h", *samples))

        # 1. Loading WAV without smpl chunk does NOT compute loop info
        buf = get_sample(wav_path)
        self.assertFalse(buf.has_smpl_loop)
        self.assertFalse(buf._loop_computed)

        # 2. One-shot sample() and one-shot sample_instrument() do NOT compute loop info
        session = get_session()
        session.reset()
        use_bpm(120)
        sample(wav_path)
        sample_instrument(inst_dir, "C4")
        sample_instrument(inst_dir, "C4", release=0.2)  # 0.1s <= 1.0s sample window
        self.assertFalse(buf._loop_computed)

        # 3. Accessing loop_start / loop_end / loop_crossfade or scheduling a sustained note computes it once
        with patch.object(buf, "_compute_loop_info", wraps=buf._compute_loop_info) as spy_loop:
            ls = buf.loop_start
            le = buf.loop_end
            xf = buf.loop_crossfade
            self.assertTrue(buf._loop_computed)
            self.assertEqual(spy_loop.call_count, 1)
            self.assertGreater(le, ls)
            self.assertGreater(xf, 0)
            # Subsequent accesses use the cached result
            _ = buf.get_loop_info()
            self.assertEqual(spy_loop.call_count, 1)

    def test_one_folder_scan_per_session_in_get_sample_instrument(self):
        from unittest.mock import patch
        import math
        import monochord.core.samples as samples_mod

        sr = 44100
        inst_dir = os.path.join(self.tmp.name, "scan_once_inst")
        os.makedirs(inst_dir, exist_ok=True)
        for note_name, freq in (("C4", 261.63), ("G4", 392.00)):
            p = os.path.join(inst_dir, f"{note_name}.wav")
            s = [int(round(0.4 * math.sin(2.0 * math.pi * freq * i / sr) * 32767)) for i in range(sr // 5)]
            self._make_raw_wav(p, 1, 1, sr, 16, struct.pack(f"<{len(s)}h", *s))

        session = get_session()
        session.reset()
        use_bpm(120)

        with patch.object(
            samples_mod, "_instrument_dir_signature", wraps=samples_mod._instrument_dir_signature
        ) as spy_sig:
            for _ in range(20):
                sample_instrument(inst_dir, "C4")
                sample_instrument(inst_dir, "G4")
            # Folder signature walk happens only ONCE across all 40 notes in the session
            self.assertEqual(spy_sig.call_count, 1)

            # Resetting the session re-checks signature once on the first note of the new session
            session.reset()
            use_bpm(120)
            for _ in range(10):
                sample_instrument(inst_dir, "E4")
            self.assertEqual(spy_sig.call_count, 2)

    def test_sample_buffer_active_rms_and_caching(self):
        from unittest.mock import patch
        import math
        from monochord.core.samples import TARGET_SAMPLE_ACTIVE_RMS

        sr = 44100
        # 0.2s tone at peak 0.5 (RMS = 0.5 / sqrt(2) ≈ 0.35355) followed by 0.8s silence
        n_tone = int(0.2 * sr)
        n_silence = int(0.8 * sr)
        samples = [
            int(round(0.5 * math.sin(2.0 * math.pi * 440.0 * i / sr) * 32767))
            for i in range(n_tone)
        ] + [0] * n_silence
        wav_path = os.path.join(self.tmp.name, "active_rms_tail.wav")
        self._make_raw_wav(
            wav_path, 1, 1, sr, 16, struct.pack(f"<{len(samples)}h", *samples)
        )

        buf = get_sample(wav_path)
        self.assertIsNone(buf._active_rms)
        with patch.object(buf, "_compute_active_rms", wraps=buf._compute_active_rms) as spy_rms:
            rms = buf.active_rms
            self.assertAlmostEqual(rms, 0.5 / math.sqrt(2.0), delta=0.01)
            self.assertAlmostEqual(buf.active_rms_db, -9.0, delta=0.3)
            self.assertAlmostEqual(
                buf.normalization_gain(),
                TARGET_SAMPLE_ACTIVE_RMS / rms,
                places=4,
            )
            # Second access reads cached value without recomputing
            _ = buf.active_rms
            _ = buf.active_rms_db
            _ = buf.normalization_gain()
            self.assertEqual(spy_rms.call_count, 1)

        # Retrieving the same sample from _PCM_CACHE preserves cached _active_rms
        buf2 = get_sample(wav_path)
        self.assertIs(buf2, buf)
        self.assertIsNotNone(buf2._active_rms)

    def test_sample_instrument_normalize_equalizes_velocity_layers(self):
        import math
        from monochord import bus
        from monochord.dsl.time import tempo_map

        sr = 44100
        n_frames = int(0.35 * sr)
        inst_dir = os.path.join(self.tmp.name, "dyn_layers_inst")
        os.makedirs(inst_dir, exist_ok=True)

        # Create 'p' layer attenuated by ~30 dB (peak 0.0158 -> active RMS ~0.0112)
        # and 'f' layer at normal level (peak 0.5 -> active RMS ~0.3536), with distinct harmonic content
        p_samples = [
            int(round(0.0158 * math.sin(2.0 * math.pi * 261.63 * i / sr) * 32767))
            for i in range(n_frames)
        ]
        f_samples = [
            int(
                round(
                    0.5
                    * (
                        0.7 * math.sin(2.0 * math.pi * 261.63 * i / sr)
                        + 0.7 * math.sin(2.0 * math.pi * 523.26 * i / sr)
                    )
                    * 32767
                )
            )
            for i in range(n_frames)
        ]
        p_path = os.path.join(inst_dir, "C4_p.wav")
        f_path = os.path.join(inst_dir, "C4_f.wav")
        self._make_raw_wav(p_path, 1, 1, sr, 16, struct.pack(f"<{n_frames}h", *p_samples))
        self._make_raw_wav(f_path, 1, 1, sr, 16, struct.pack(f"<{n_frames}h", *f_samples))

        from monochord.backend.native.engine import _SampleVoice

        def _render_rms_db(vel, norm, amp_val=0.5):
            session = get_session()
            session.reset()
            use_bpm(120)
            sample_instrument(inst_dir, "C4", velocity=vel, amp=amp_val, normalize=norm, loop=False)
            ev = session.backend.sample_events[-1]
            voice = _SampleVoice(ev, 0, sr)
            buf_l = np.zeros(n_frames, dtype=np.float64)
            buf_r = np.zeros(n_frames, dtype=np.float64)
            voice.mix_into(buf_l, buf_r, 0)
            mono = 0.5 * (buf_l + buf_r)
            rms = float(np.sqrt(np.mean(mono ** 2)))
            return 20.0 * math.log10(max(rms, 1e-9)), ev.sample_path

        # 1. Without normalize=True: 'p' is ~30 dB quieter than 'f' at the same amp=0.5
        db_p_raw, path_p_raw = _render_rms_db("p", False)
        db_f_raw, path_f_raw = _render_rms_db("f", False)
        self.assertEqual(os.path.abspath(path_p_raw), os.path.abspath(p_path))
        self.assertEqual(os.path.abspath(path_f_raw), os.path.abspath(f_path))
        self.assertGreater(db_f_raw - db_p_raw, 28.0)

        # 2. With normalize=True: 'p' is boosted from -30 dB into a musical range (~5.19 dB below 'f'
        # via MIN_VELOCITY_LAYER_SCALE=0.55), preserving p < f ordering while selecting respective WAVs!
        db_p_norm, path_p_norm = _render_rms_db("p", True)
        db_f_norm, path_f_norm = _render_rms_db("f", True)
        self.assertEqual(os.path.abspath(path_p_norm), os.path.abspath(p_path))
        self.assertEqual(os.path.abspath(path_f_norm), os.path.abspath(f_path))
        expected_step_db = -20.0 * math.log10(MIN_VELOCITY_LAYER_SCALE)
        self.assertLess(db_p_norm, db_f_norm)
        self.assertAlmostEqual(db_f_norm - db_p_norm, expected_step_db, delta=0.5)

        # 3. With velocity=None (auto-selected from amp): amp=0.2 selects 'p' layer (not 'f')
        # and outputs at the expected normalized 'p' level for amp=0.2 instead of double-attenuating by another 30 dB
        db_auto_p, path_auto_p = _render_rms_db(None, True, amp_val=0.2)
        self.assertEqual(os.path.abspath(path_auto_p), os.path.abspath(p_path))
        self.assertAlmostEqual(db_auto_p, db_p_norm + 20.0 * math.log10(0.2 / 0.5), delta=0.5)

        # 4. Breakpoint amp envelope, mid-piece tempo_map, and bus(fx=...)
        session = get_session()
        session.reset()
        use_bpm(120)
        sleep(1.0)
        with tempo_map([(1.0, 120), (3.0, 60)]):
            with bus("strings", fx=fx("reverb", mix=0.1), amp=0.8):
                sample_instrument(
                    inst_dir,
                    "C4",
                    velocity="p",
                    amp=[(0.0, 0.2), (0.5, 0.5)],
                    normalize=True,
                    sustain=0.5,
                    release=0.1,
                )
        ev_env = session.backend.sample_events[-1]
        self.assertEqual(os.path.abspath(ev_env.sample_path), os.path.abspath(p_path))
        inst_map = get_sample_instrument(inst_dir)
        p_region, _ = inst_map.select(60, velocity="p")
        p_gain = inst_map.normalization_gain(p_region)
        self.assertAlmostEqual(p_gain, get_sample(p_path).normalization_gain() * MIN_VELOCITY_LAYER_SCALE, places=4)
        self.assertIsNotNone(ev_env.amp_env)
        self.assertAlmostEqual(ev_env.amp_env[0][1], 0.2 * 0.8 * p_gain, places=3)
        self.assertAlmostEqual(ev_env.amp_env[1][1], 0.5 * 0.8 * p_gain, places=3)

        # 5. Invalid normalize type raises TypeError
        with self.assertRaises(TypeError):
            sample_instrument(inst_dir, "C4", normalize="yes")  # type: ignore[arg-type]

    def test_sample_instrument_normalize_mixed_mono_stereo_velocity_layers_and_xfade(self):
        import math
        from monochord.backend.native.engine import _SampleVoice

        sr = 44100
        n_frames = int(0.30 * sr)
        t = np.arange(n_frames, dtype=np.float64) / sr

        def _write_tone(path: str, freq: float, channels: int, peak: float = 0.5, phase: float = 0.0) -> None:
            sig = np.clip(
                np.round(peak * np.sin(2.0 * np.pi * freq * t + phase) * 32767.0), -32768, 32767
            ).astype("<i2")
            if channels == 2:
                raw = np.repeat(sig, 2).tobytes()
            else:
                raw = sig.tobytes()
            self._make_raw_wav(path, 1, channels, sr, 16, raw)

        # Mixed mono/stereo instrument:
        # - C4 has mono 'p' and stereo 'f' (identical source RMS, uncorrelated phase for equal-power xfade)
        # - D4 is single-layer mono, E4 is single-layer stereo (identical source RMS)
        mixed_dir = os.path.join(self.tmp.name, "mixed_mono_stereo_inst")
        os.makedirs(mixed_dir, exist_ok=True)
        _write_tone(os.path.join(mixed_dir, "C4_p.wav"), 261.63, channels=1, peak=0.5, phase=0.0)
        _write_tone(os.path.join(mixed_dir, "C4_f.wav"), 261.63, channels=2, peak=0.5, phase=0.5 * np.pi)
        _write_tone(os.path.join(mixed_dir, "D4.wav"), 293.66, channels=1, peak=0.5)
        _write_tone(os.path.join(mixed_dir, "E4.wav"), 329.63, channels=2, peak=0.5)

        # All-mono and all-stereo control instruments
        mono_dir = os.path.join(self.tmp.name, "all_mono_inst")
        stereo_dir = os.path.join(self.tmp.name, "all_stereo_inst")
        os.makedirs(mono_dir, exist_ok=True)
        os.makedirs(stereo_dir, exist_ok=True)
        _write_tone(os.path.join(mono_dir, "C4_p.wav"), 261.63, channels=1, peak=0.5)
        _write_tone(os.path.join(mono_dir, "C4_f.wav"), 261.63, channels=1, peak=0.5)
        _write_tone(os.path.join(stereo_dir, "C4_p.wav"), 261.63, channels=2, peak=0.5)
        _write_tone(os.path.join(stereo_dir, "C4_f.wav"), 261.63, channels=2, peak=0.5)

        def _render_rms_db(folder, note, vel, norm, amp_val=0.5):
            session = get_session()
            session.reset()
            use_bpm(120)
            sample_instrument(
                folder, note, velocity=vel, amp=amp_val, pan=0.0, normalize=norm, loop=False
            )
            ev = session.backend.sample_events[-1]
            voice = _SampleVoice(ev, 0, sr)
            buf_l = np.zeros(n_frames, dtype=np.float64)
            buf_r = np.zeros(n_frames, dtype=np.float64)
            voice.mix_into(buf_l, buf_r, 0)
            rms = float(np.sqrt(0.5 * (np.mean(buf_l ** 2) + np.mean(buf_r ** 2))))
            return 20.0 * math.log10(max(rms, 1e-9))

        expected_step_db = -20.0 * math.log10(MIN_VELOCITY_LAYER_SCALE)  # ~5.19 dB

        # 1. Mixed mono/stereo with normalize=True: 'f' (stereo) - 'p' (mono) matches expected_step_db (~5.19 dB),
        # NOT ~8.20 dB (which had the uncompensated +3.01 dB stereo center-pan jump).
        db_p = _render_rms_db(mixed_dir, "C4", "p", norm=True)
        db_f = _render_rms_db(mixed_dir, "C4", "f", norm=True)
        self.assertAlmostEqual(db_f - db_p, expected_step_db, delta=0.3)

        # 2. Velocity sweep across mono -> xfade -> stereo with normalize=True is smooth & monotonic
        sweep_dbs = [
            _render_rms_db(mixed_dir, "C4", v, norm=True)
            for v in (0.15, 0.30, 0.45, 0.55, 0.70, 0.85)
        ]
        for lo_db, hi_db in zip(sweep_dbs, sweep_dbs[1:]):
            self.assertGreaterEqual(hi_db, lo_db - 0.15)
            self.assertLess(hi_db - lo_db, 2.5)
        self.assertAlmostEqual(sweep_dbs[-1] - sweep_dbs[0], expected_step_db, delta=0.35)

        # 3. Single-layer pitches (D4 mono vs E4 stereo) inside mixed instrument match at center pan
        db_d4 = _render_rms_db(mixed_dir, "D4", 0.8, norm=True)
        db_e4 = _render_rms_db(mixed_dir, "E4", 0.8, norm=True)
        self.assertAlmostEqual(db_e4 - db_d4, 0.0, delta=0.25)

        # 4. With normalize=False, raw pan-law behavior is unchanged (stereo is ~3.01 dB louder than mono)
        db_d4_raw = _render_rms_db(mixed_dir, "D4", 0.8, norm=False)
        db_e4_raw = _render_rms_db(mixed_dir, "E4", 0.8, norm=False)
        self.assertAlmostEqual(db_e4_raw - db_d4_raw, 3.01, delta=0.25)

        # 5. Control: all-mono and all-stereo instruments retain their exact existing behavior
        db_mono_f = _render_rms_db(mono_dir, "C4", "f", norm=True)
        db_stereo_f = _render_rms_db(stereo_dir, "C4", "f", norm=True)
        self.assertAlmostEqual(db_stereo_f - db_mono_f, 3.01, delta=0.25)
        self.assertAlmostEqual(db_f, db_mono_f, delta=0.25)

    def test_sample_instrument_normalize_lazy_channel_scan_does_not_decode_unplayed_regions(self):
        import struct
        from unittest.mock import patch
        import monochord.core.samples as samples_mod

        sr = 44100
        n_frames = int(0.05 * sr)
        t = np.arange(n_frames, dtype=np.float64) / sr

        def _write_tone(path: str, freq: float, channels: int, junk_prefix: bytes = b"") -> None:
            sig = np.clip(
                np.round(0.4 * np.sin(2.0 * np.pi * freq * t) * 32767.0), -32768, 32767
            ).astype("<i2")
            raw = np.repeat(sig, 2).tobytes() if channels == 2 else sig.tobytes()
            if not junk_prefix:
                self._make_raw_wav(path, 1, channels, sr, 16, raw)
                return
            # Build RIFF/WAVE with a leading odd-sized JUNK chunk before fmt
            junk_chunk = b"JUNK" + struct.pack("<I", len(junk_prefix)) + junk_prefix
            if len(junk_prefix) & 1:
                junk_chunk += b"\x00"
            fmt_body = struct.pack("<HHIIHH", 1, channels, sr, sr * channels * 2, channels * 2, 16)
            fmt_chunk = b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body
            data_chunk = b"data" + struct.pack("<I", len(raw)) + raw
            body = b"WAVE" + junk_chunk + fmt_chunk + data_chunk
            with open(path, "wb") as f:
                f.write(b"RIFF" + struct.pack("<I", len(body)) + body)

        for label, channels in (("all_mono_lazy", 1), ("all_stereo_lazy", 2)):
            inst_dir = os.path.join(self.tmp.name, label)
            os.makedirs(inst_dir, exist_ok=True)
            c4 = os.path.abspath(os.path.join(inst_dir, "C4.wav"))
            d4 = os.path.abspath(os.path.join(inst_dir, "D4.wav"))
            e4 = os.path.abspath(os.path.join(inst_dir, "E4.wav"))
            f4 = os.path.abspath(os.path.join(inst_dir, "F4.wav"))
            _write_tone(c4, 261.63, channels)
            _write_tone(d4, 293.66, channels, junk_prefix=b"abc")  # odd-sized JUNK before fmt
            _write_tone(e4, 329.63, channels)
            _write_tone(f4, 349.23, channels)

            clear_sample_cache()
            session = get_session()
            session.reset()
            use_bpm(120)
            sample_instrument(inst_dir, "C4", amp=0.5, normalize=True, loop=False)

            pcm_cached_paths = {k[0] for k in samples_mod._PCM_CACHE.keys()}
            active_cached_paths = set(samples_mod._get_active_cache().keys())

            self.assertIn(c4, pcm_cached_paths)
            self.assertIn(c4, active_cached_paths)
            for unplayed in (d4, e4, f4):
                self.assertNotIn(unplayed, pcm_cached_paths, f"{label}: unplayed {unplayed} was decoded into _PCM_CACHE")
                self.assertNotIn(unplayed, active_cached_paths, f"{label}: unplayed {unplayed} was decoded into active cache")

            # Already-cached sample returns channels with zero disk I/O
            with patch("builtins.open", side_effect=AssertionError("should not open cached sample")):
                self.assertEqual(samples_mod._read_wav_channels(c4), channels)
            # Uncached sample with odd-sized leading JUNK chunk parses header without caching
            self.assertEqual(samples_mod._read_wav_channels(d4), channels)
            self.assertNotIn(d4, {k[0] for k in samples_mod._PCM_CACHE.keys()})

    def test_sample_instrument_velocity_layer_relative_normalization_three_layers_and_sparse_tail(self):
        import math
        from monochord import bus
        from monochord.dsl.time import tempo_map

        sr = 44100
        n_frames = int(0.30 * sr)
        inst_dir = os.path.join(self.tmp.name, "three_layer_sparse_inst")
        os.makedirs(inst_dir, exist_ok=True)

        # Build a 3-layer C4 instrument where:
        # - C4_p.wav has a sharp attack transient (peak ~0.25) and a quieter tail (~0.055) that stays
        #   within the active-RMS window (-16.5 dB of peak window), giving a high crest factor (~4.3)
        #   so naive independent RMS normalization boosts C4_p to peak 0.95 (louder than C4_f's 0.55 peak!).
        # - C4_mf.wav has moderate crest factor and level.
        # - C4_f.wav has fuller body (active RMS ~0.35, peak ~0.55).
        t = np.arange(n_frames, dtype=np.float64) / sr
        carrier_c4 = np.sin(2.0 * math.pi * 261.63 * t)
        env_p = np.where(t < 0.025, 0.25, 0.06)
        sig_p = env_p * carrier_c4
        sig_mf = np.where(t < 0.05, 0.28, 0.16) * (
            0.8 * carrier_c4 + 0.4 * np.sin(2.0 * math.pi * 523.26 * t)
        )
        sig_f = 0.35 * (
            0.7 * carrier_c4 + 0.7 * np.sin(2.0 * math.pi * 523.26 * t)
        )

        # Also add G4 (3 layers where G4_f itself is high-crest / peak-capped) and E4 (single layer)
        carrier_g4 = np.sin(2.0 * math.pi * 392.00 * t)
        sig_g4_f = np.where(t < 0.025, 0.90, 0.20) * carrier_g4
        sig_g4_mf = 0.22 * carrier_g4
        sig_g4_p = 0.15 * carrier_g4
        sig_e4 = 0.08 * np.sin(2.0 * math.pi * 329.63 * t)

        def _write_sig(fname: str, arr: np.ndarray) -> str:
            path = os.path.join(inst_dir, fname)
            pcm = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
            self._make_raw_wav(path, 1, 1, sr, 16, pcm.tobytes())
            return path

        p_path = _write_sig("C4_p.wav", sig_p)
        mf_path = _write_sig("C4_mf.wav", sig_mf)
        f_path = _write_sig("C4_f.wav", sig_f)
        _write_sig("G4_p.wav", sig_g4_p)
        _write_sig("G4_mf.wav", sig_g4_mf)
        _write_sig("G4_f.wav", sig_g4_f)
        e4_path = _write_sig("E4.wav", sig_e4)

        # Verify the failure mode of naive per-file normalization: C4_p would peak higher than C4_f
        buf_p = get_sample(p_path)
        buf_f = get_sample(f_path)
        naive_peak_p = buf_p.peak * buf_p.normalization_gain()
        naive_peak_f = buf_f.peak * buf_f.normalization_gain()
        self.assertGreater(naive_peak_p, naive_peak_f)

        inst_map = get_sample_instrument(inst_dir)
        # Single-layer pitch region E4 uses standard SampleBuffer.normalization_gain()
        e4_reg, _ = inst_map.select(64, velocity="mf")
        self.assertAlmostEqual(
            inst_map.normalization_gain(e4_reg),
            get_sample(e4_path).normalization_gain(),
            places=6,
        )
        # Custom target_rms / max_peak bypasses default cache cleanly
        custom_gain = inst_map.normalization_gain(e4_reg, target_rms=0.20, max_peak=0.80)
        self.assertAlmostEqual(
            custom_gain,
            get_sample(e4_path).normalization_gain(target_rms=0.20, max_peak=0.80),
            places=6,
        )

        def _render_stats(note_str: str, vel: str, mode: str) -> tuple:
            session = get_session()
            session.reset()
            use_bpm(120)
            if mode == "start":
                sample_instrument(inst_dir, note_str, velocity=vel, amp=0.5, normalize=True, loop=False)
            elif mode == "tempo_map":
                sleep(1.0)
                with tempo_map([(1.0, 120), (2.0, 80)]):
                    sample_instrument(inst_dir, note_str, velocity=vel, amp=0.5, normalize=True, loop=False)
            elif mode == "bus":
                with bus("perc", fx=fx("reverb", mix=0.0), amp=0.9):
                    sample_instrument(inst_dir, note_str, velocity=vel, amp=0.5, normalize=True, loop=False)
            ev = session.backend.sample_events[-1]
            voice = _SampleVoice(ev, 0, sr)
            buf_l = np.zeros(n_frames, dtype=np.float64)
            buf_r = np.zeros(n_frames, dtype=np.float64)
            voice.mix_into(buf_l, buf_r, 0)
            mono = 0.5 * (buf_l + buf_r)
            rms = float(np.sqrt(np.mean(mono ** 2)))
            peak = float(np.max(np.abs(mono)))
            return rms, peak, ev.sample_path

        for mode in ("start", "tempo_map", "bus"):
            for note_str in ("C4", "G4"):
                rms_p, peak_p, path_p = _render_stats(note_str, "p", mode)
                rms_mf, peak_mf, path_mf = _render_stats(note_str, "mf", mode)
                rms_f, peak_f, path_f = _render_stats(note_str, "f", mode)
                self.assertTrue(path_p.endswith(f"{note_str}_p.wav"))
                self.assertTrue(path_mf.endswith(f"{note_str}_mf.wav"))
                self.assertTrue(path_f.endswith(f"{note_str}_f.wav"))
                self.assertLess(rms_p, rms_mf, msg=f"{note_str} ({mode}): rms_p < rms_mf failed")
                self.assertLess(rms_mf, rms_f, msg=f"{note_str} ({mode}): rms_mf < rms_f failed")
                self.assertLess(peak_p, peak_mf, msg=f"{note_str} ({mode}): peak_p < peak_mf failed")
                self.assertLess(peak_mf, peak_f, msg=f"{note_str} ({mode}): peak_mf < peak_f failed")

        # Verify dynamic marking selection and monotone normalization ordering across
        # 2-layer (p, f), 3-layer (p, mf, f), 4-layer (pp, p, mf, f) & (p, mp, mf, f), and 5-layer (pp, p, mf, f, ff)
        for idx_case, layer_names in enumerate(
            [
                ("p", "f"),
                ("p", "mf", "f"),
                ("pp", "p", "mf", "f"),
                ("p", "mp", "mf", "f"),
                ("pp", "p", "mf", "f", "ff"),
            ]
        ):
            case_dir = os.path.join(self.tmp.name, f"multi_layer_case_{idx_case}")
            os.makedirs(case_dir, exist_ok=True)
            for l_idx, dyn_name in enumerate(layer_names):
                # Give softer layers sparser tails / higher crest factor to stress-test ordering
                tail_lvl = 0.04 + 0.05 * l_idx
                head_lvl = 0.25 + 0.04 * l_idx
                arr = np.where(t < 0.025, head_lvl, tail_lvl) * carrier_c4
                pcm = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
                self._make_raw_wav(
                    os.path.join(case_dir, f"C4_{dyn_name}.wav"), 1, 1, sr, 16, pcm.tobytes()
                )
            case_map = get_sample_instrument(case_dir)
            prev_rms = 0.0
            prev_peak = 0.0
            for dyn_name in layer_names:
                reg, shift = case_map.select(60, velocity=dyn_name)
                self.assertEqual(shift, 0.0)
                self.assertEqual(reg.layer_label, dyn_name, msg=f"case {layer_names}: expected {dyn_name}, got {reg.layer_label}")
                gain = case_map.normalization_gain(reg)
                buf_layer = get_sample(reg.filepath)
                norm_rms = buf_layer.active_rms * gain
                norm_peak = buf_layer.peak * gain
                self.assertGreater(norm_rms, prev_rms, msg=f"case {layer_names} ({dyn_name}): norm_rms not strictly increasing")
                self.assertGreater(norm_peak, prev_peak, msg=f"case {layer_names} ({dyn_name}): norm_peak not strictly increasing")
                prev_rms = norm_rms
                prev_peak = norm_peak

    def test_sample_instrument_normalize_preserves_max_amp_arg(self):
        import math

        sr = 44100
        n_frames = int(0.25 * sr)
        inst_dir = os.path.join(self.tmp.name, "quiet_norm_inst")
        os.makedirs(inst_dir, exist_ok=True)

        # Quiet sample (~-29 dBFS peak -> normalization_gain > 14.0)
        quiet_samples = [
            int(round(0.035 * math.sin(2.0 * math.pi * 261.63 * i / sr) * 32767))
            for i in range(n_frames)
        ]
        c4_path = os.path.join(inst_dir, "C4.wav")
        self._make_raw_wav(c4_path, 1, 1, sr, 16, struct.pack(f"<{n_frames}h", *quiet_samples))

        norm_gain = get_sample(c4_path).normalization_gain()
        self.assertGreater(norm_gain, 5.0)

        # 1. Scalar amp=0.15 with normalize=True: thread_stats() reports max_amp_arg=0.15 (not 0.15 * norm_gain)
        session = get_session()
        session.reset()
        use_bpm(120)
        sample_instrument(inst_dir, "C4", amp=0.15, normalize=True, loop=False)
        t_stats = session.backend.thread_stats()
        self.assertEqual(len(t_stats), 1)
        self.assertAlmostEqual(t_stats[0]["max_amp_arg"], 0.15, places=4)
        ev = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev.raw_amp, 0.15, places=6)
        self.assertAlmostEqual(ev.amp, 0.15 * norm_gain, places=4)

        # 2. Breakpoint amp=[(0, 0.1), (1, 0.2)] with normalize=True: thread_stats() reports max_amp_arg=0.2
        session.reset()
        use_bpm(120)
        sample_instrument(inst_dir, "C4", amp=[(0, 0.1), (1, 0.2)], normalize=True, sustain=1.0, release=0.1)
        t_stats_env = session.backend.thread_stats()
        self.assertEqual(len(t_stats_env), 1)
        self.assertAlmostEqual(t_stats_env[0]["max_amp_arg"], 0.2, places=4)
        ev_env = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_env.raw_amp, 0.2, places=6)
        self.assertAlmostEqual(ev_env.amp, 0.2 * norm_gain, places=4)
        self.assertIsNotNone(ev_env.amp_env)
        self.assertAlmostEqual(ev_env.amp_env[0][1], 0.1 * norm_gain, places=4)
        self.assertAlmostEqual(ev_env.amp_env[1][1], 0.2 * norm_gain, places=4)

    def test_sample_normalize(self):
        import math
        from monochord.api_spec import build_api_spec
        from monochord.backend.native.engine import _SampleVoice
        from monochord.dsl.time import tempo_map
        from monochord import bus

        sr = 44100
        n_frames = int(0.25 * sr)
        quiet_samples = [
            int(round(0.02 * math.sin(2.0 * math.pi * 220.0 * i / sr) * 32767))
            for i in range(n_frames)
        ]
        loud_samples = [
            int(round(0.5 * math.sin(2.0 * math.pi * 440.0 * i / sr) * 32767))
            for i in range(n_frames)
        ]
        quiet_path = os.path.join(self.tmp.name, "quiet_hit.wav")
        loud_path = os.path.join(self.tmp.name, "loud_hit.wav")
        self._make_raw_wav(quiet_path, 1, 1, sr, 16, struct.pack(f"<{n_frames}h", *quiet_samples))
        self._make_raw_wav(loud_path, 1, 1, sr, 16, struct.pack(f"<{n_frames}h", *loud_samples))

        quiet_gain = get_sample(quiet_path).normalization_gain()
        loud_gain = get_sample(loud_path).normalization_gain()
        self.assertGreater(quiet_gain, 10.0)
        self.assertAlmostEqual(loud_gain, 1.0, delta=0.1)

        def _render_sample_rms_db(path, norm, amp_val=0.2):
            session = get_session()
            session.reset()
            use_bpm(120)
            sample(path, amp=amp_val, normalize=norm)
            ev = session.backend.sample_events[-1]
            voice = _SampleVoice(ev, 0, sr)
            buf_l = np.zeros(n_frames, dtype=np.float64)
            buf_r = np.zeros(n_frames, dtype=np.float64)
            voice.mix_into(buf_l, buf_r, 0)
            mono = 0.5 * (buf_l + buf_r)
            rms = float(np.sqrt(np.mean(mono ** 2)))
            return 20.0 * math.log10(max(rms, 1e-9)), ev

        # 1. Without normalize=True: quiet sample is >25 dB quieter than loud sample at amp=0.2
        db_q_raw, _ = _render_sample_rms_db(quiet_path, False, amp_val=0.2)
        db_l_raw, _ = _render_sample_rms_db(loud_path, False, amp_val=0.2)
        self.assertGreater(db_l_raw - db_q_raw, 25.0)

        # 2. With normalize=True: quiet sample is boosted by normalization_gain() and renders within 0.5 dB of loud sample,
        # while preserving SampleEvent.raw_amp and thread_stats()["max_amp_arg"] = 0.2
        db_q_norm, ev_q_norm = _render_sample_rms_db(quiet_path, True, amp_val=0.2)
        db_l_norm, _ = _render_sample_rms_db(loud_path, True, amp_val=0.2)
        self.assertLess(abs(db_l_norm - db_q_norm), 0.5)
        self.assertAlmostEqual(ev_q_norm.raw_amp, 0.2, places=6)
        self.assertAlmostEqual(ev_q_norm.amp, 0.2 * quiet_gain, places=4)
        t_stats = get_session().backend.thread_stats()
        self.assertEqual(len(t_stats), 1)
        self.assertAlmostEqual(t_stats[0]["max_amp_arg"], 0.2, places=4)

        # 3. Supports slice / num_slices and sequence of sample names
        session = get_session()
        session.reset()
        use_bpm(120)
        sample(quiet_path, num_slices=4, slice=1, amp=0.2, normalize=True)
        ev_slice = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_slice.start, 0.25, places=6)
        self.assertAlmostEqual(ev_slice.finish, 0.5, places=6)
        self.assertAlmostEqual(ev_slice.raw_amp, 0.2, places=6)
        self.assertAlmostEqual(ev_slice.amp, 0.2 * quiet_gain, places=4)

        session.reset()
        use_bpm(120)
        sample([quiet_path, loud_path], amp=0.2, normalize=True)
        self.assertEqual(len(session.backend.sample_events), 2)
        ev0, ev1 = session.backend.sample_events[0], session.backend.sample_events[1]
        self.assertAlmostEqual(ev0.raw_amp, 0.2, places=6)
        self.assertAlmostEqual(ev0.amp, 0.2 * quiet_gain, places=4)
        self.assertAlmostEqual(ev1.raw_amp, 0.2, places=6)
        self.assertAlmostEqual(ev1.amp, 0.2 * loud_gain, places=4)
        self.assertAlmostEqual(session.backend.thread_stats()[0]["max_amp_arg"], 0.2, places=4)

        # 4. Breakpoint amp=[(0, 0.1), (1, 0.2)] tested at start, inside mid-piece tempo_map, and inside bus(fx=...)
        session.reset()
        use_bpm(120)
        # (a) At the start
        sample(quiet_path, amp=[(0, 0.1), (1, 0.2)], normalize=True, sustain=1.0, release=0.1)
        ev_start = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_start.raw_amp, 0.2, places=6)
        self.assertAlmostEqual(ev_start.amp, 0.2 * quiet_gain, places=4)
        self.assertIsNotNone(ev_start.amp_env)
        self.assertAlmostEqual(ev_start.amp_env[0], (0.0, 0.1 * quiet_gain), places=4)
        self.assertAlmostEqual(ev_start.amp_env[1][0], 0.5, places=4)
        self.assertAlmostEqual(ev_start.amp_env[1][1], 0.2 * quiet_gain, places=4)

        # (b) Inside mid-piece tempo_map (60 BPM -> 1 beat = 1.0s)
        sleep(1.0)
        with tempo_map([(1.0, 60), (3.0, 60)]):
            sample(quiet_path, amp=[(0, 0.1), (1, 0.2)], normalize=True, sustain=1.0, release=0.1)
        ev_tm = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_tm.raw_amp, 0.2, places=6)
        self.assertIsNotNone(ev_tm.amp_env)
        self.assertAlmostEqual(ev_tm.amp_env[1][0], 1.0, places=4)
        self.assertAlmostEqual(ev_tm.amp_env[1][1], 0.2 * quiet_gain, places=4)

        # (c) Inside bus(fx=...)
        with bus("perc", fx=fx("reverb", mix=0.1), amp=0.5):
            sample(quiet_path, amp=[(0, 0.1), (1, 0.2)], normalize=True, sustain=1.0, release=0.1)
        ev_bus = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_bus.raw_amp, 0.2 * 0.5, places=6)
        self.assertIsNotNone(ev_bus.amp_env)
        self.assertAlmostEqual(ev_bus.amp_env[0][1], 0.1 * 0.5 * quiet_gain, places=4)
        self.assertAlmostEqual(ev_bus.amp_env[1][1], 0.2 * 0.5 * quiet_gain, places=4)
        self.assertAlmostEqual(session.backend.thread_stats()[0]["max_amp_arg"], 0.2, places=4)

        # 5. Non-bool normalize raises TypeError
        for bad_norm in ("yes", 1, 0, None):
            with self.assertRaises(TypeError):
                sample(quiet_path, normalize=bad_norm)  # type: ignore[arg-type]

        # 6. monochord api and docstring include normalize
        sample_spec = build_api_spec(name="sample")
        sample_params = {p["name"]: p for p in sample_spec["params"]}
        self.assertIn("normalize", sample_params)
        self.assertEqual(sample_params["normalize"]["default"], False)
        self.assertEqual(sample_params["normalize"]["unit"], "boolean")
        self.assertIn("normalize:", sample.__doc__ or "")

    def test_normalization_gain_peak_ceiling(self):
        from unittest.mock import patch
        import math
        from monochord.core.samples import (
            MAX_SAMPLE_NORMALIZED_PEAK,
            TARGET_SAMPLE_ACTIVE_RMS,
            SampleBuffer,
        )
        from monochord.backend.native.engine import _SampleVoice
        from monochord.dsl.time import tempo_map
        from monochord import bus

        sr = 44100
        win = int(0.025 * sr)  # 1102 frames
        n_wins = 8
        n_frames = win * n_wins
        inst_dir = os.path.join(self.tmp.name, "high_crest_inst")
        os.makedirs(inst_dir, exist_ok=True)

        # High-crest percussive/breathy sample: peak ≈ 0.6, active_rms ≈ 0.03
        # In each 25ms window: 2 transient samples at ±0.6, followed by a quiet breathy sine (~0.02215 peak)
        high_crest_samples = []
        peak_int = int(round(0.6 * 32768))
        for _ in range(n_wins):
            high_crest_samples.append(peak_int)
            high_crest_samples.append(-peak_int)
            for i in range(win - 2):
                high_crest_samples.append(
                    int(round(0.02215 * math.sin(2.0 * math.pi * 440.0 * i / sr) * 32767))
                )

        hc_path = os.path.join(inst_dir, "C4.wav")
        self._make_raw_wav(
            hc_path, 1, 1, sr, 16, struct.pack(f"<{n_frames}h", *high_crest_samples)
        )

        buf = get_sample(hc_path)
        self.assertIsNone(buf._peak)
        with patch.object(buf, "_compute_peak", wraps=buf._compute_peak) as spy_peak:
            pk = buf.peak
            self.assertAlmostEqual(pk, 0.6, delta=0.001)
            rms = buf.active_rms
            self.assertAlmostEqual(rms, 0.03, delta=0.002)

            # Uncapped RMS gain would be ~11.7x (pushing peak to ~7.0), but peak ceiling caps at 0.95 / peak ≈ 1.5833
            uncapped_gain = TARGET_SAMPLE_ACTIVE_RMS / rms
            self.assertGreater(uncapped_gain, 11.0)
            gain = buf.normalization_gain()
            self.assertAlmostEqual(gain, MAX_SAMPLE_NORMALIZED_PEAK / pk, places=5)
            self.assertAlmostEqual(gain * pk, MAX_SAMPLE_NORMALIZED_PEAK, places=5)

            # Second access uses cached _peak
            _ = buf.peak
            _ = buf.normalization_gain()
            self.assertEqual(spy_peak.call_count, 1)

        # Custom max_peak argument (and zero/negative max_peak disabling ceiling)
        gain_custom = buf.normalization_gain(target_rms=0.35, max_peak=0.48)
        self.assertAlmostEqual(gain_custom, 0.48 / buf.peak, places=5)
        self.assertAlmostEqual(
            buf.normalization_gain(target_rms=0.35, max_peak=0.0),
            min(0.35 / buf.active_rms, 1000.0),
            places=5,
        )
        self.assertAlmostEqual(
            buf.normalization_gain(target_rms=0.35, max_peak=-1.0),
            min(0.35 / buf.active_rms, 1000.0),
            places=5,
        )

        # Normal-crest tonal sample (crest factor sqrt(2): peak=0.2, rms≈0.1414 -> gain*peak ≈ 0.495 <= 0.95)
        tonal_samples = [
            int(round(0.2 * math.sin(2.0 * math.pi * 440.0 * i / sr) * 32767))
            for i in range(n_frames)
        ]
        tonal_path = os.path.join(self.tmp.name, "normal_crest.wav")
        self._make_raw_wav(
            tonal_path, 1, 1, sr, 16, struct.pack(f"<{n_frames}h", *tonal_samples)
        )
        tonal_buf = get_sample(tonal_path)
        self.assertAlmostEqual(
            tonal_buf.normalization_gain(),
            TARGET_SAMPLE_ACTIVE_RMS / tonal_buf.active_rms,
            places=5,
        )
        self.assertLessEqual(tonal_buf.normalization_gain() * tonal_buf.peak, MAX_SAMPLE_NORMALIZED_PEAK)

        # Stereo peak & edge cases (empty buffer, silent/low-RMS impulse above max_peak)
        stereo_buf = SampleBuffer(
            filepath="stereo_mem.wav",
            sample_rate=sr,
            channels=2,
            n_frames=4,
            data_l=np.array([0.1, -0.2, 0.05, 0.0], dtype=np.float64),
            data_r=np.array([0.0, 0.15, -0.85, 0.1], dtype=np.float64),
        )
        self.assertAlmostEqual(stereo_buf.peak, 0.85, places=6)

        empty_buf = SampleBuffer(
            filepath="empty_mem.wav",
            sample_rate=sr,
            channels=1,
            n_frames=0,
            data_l=np.zeros(0, dtype=np.float64),
            data_r=np.zeros(0, dtype=np.float64),
        )
        self.assertEqual(empty_buf.peak, 0.0)
        self.assertEqual(empty_buf.normalization_gain(), 1.0)

        silent_buf = SampleBuffer(
            filepath="silent_mem.wav",
            sample_rate=sr,
            channels=2,
            n_frames=128,
            data_l=np.zeros(128, dtype=np.float64),
            data_r=np.zeros(128, dtype=np.float64),
        )
        self.assertEqual(silent_buf.peak, 0.0)
        self.assertEqual(silent_buf.active_rms, 0.0)
        self.assertEqual(silent_buf.normalization_gain(), 1.0)

        low_rms_hot_peak = SampleBuffer(
            filepath="impulse_mem.wav",
            sample_rate=sr,
            channels=1,
            n_frames=100,
            data_l=np.array([0.99] + [0.0] * 99, dtype=np.float64),
            data_r=np.array([0.99] + [0.0] * 99, dtype=np.float64),
        )
        # Even if active_rms is forced below 1e-5, a peak > max_peak is still capped
        low_rms_hot_peak._active_rms = 0.0
        self.assertAlmostEqual(low_rms_hot_peak.normalization_gain(max_peak=0.95), 0.95 / 0.99, places=6)

        # Rendering via sample(..., amp=1.0, normalize=True) and sample_instrument(..., amp=1.0, normalize=True)
        # never clips above 0.95 (0 dBFS), even when hard-panned (pan=-1.0 -> gain_l = amp)
        for fn, expected_peak in (
            (lambda: sample(hc_path, amp=1.0, pan=0.0, normalize=True), MAX_SAMPLE_NORMALIZED_PEAK / math.sqrt(2.0)),
            (lambda: sample(hc_path, amp=1.0, pan=-1.0, normalize=True), MAX_SAMPLE_NORMALIZED_PEAK),
            (lambda: sample_instrument(inst_dir, "C4", amp=1.0, pan=0.0, normalize=True, loop=False), MAX_SAMPLE_NORMALIZED_PEAK / math.sqrt(2.0)),
            (lambda: sample_instrument(inst_dir, "C4", amp=1.0, pan=1.0, normalize=True, loop=False), MAX_SAMPLE_NORMALIZED_PEAK),
        ):
            session = get_session()
            session.reset()
            use_bpm(120)
            fn()
            ev = session.backend.sample_events[-1]
            voice = _SampleVoice(ev, 0, sr)
            buf_l = np.zeros(n_frames, dtype=np.float64)
            buf_r = np.zeros(n_frames, dtype=np.float64)
            voice.mix_into(buf_l, buf_r, 0)
            rendered_peak = float(max(np.max(np.abs(buf_l)), np.max(np.abs(buf_r))))
            self.assertAlmostEqual(rendered_peak, expected_peak, places=4)
            self.assertLessEqual(rendered_peak, MAX_SAMPLE_NORMALIZED_PEAK + 1e-6)

        # Test at the start, inside a mid-piece tempo_map, and inside a bus(fx=...)
        session = get_session()
        session.reset()
        use_bpm(120)
        # (a) At start
        sample(hc_path, amp=1.0, normalize=True)
        sleep(1.0)
        # (b) Inside mid-piece tempo_map
        with tempo_map([(1.0, 120), (2.0, 90)]):
            sample_instrument(inst_dir, "C4", amp=1.0, normalize=True, loop=False)
            sleep(1.0)
        # (c) Inside bus(fx=...)
        with bus("perc", fx=fx("lpf", cutoff=8000), amp=1.0):
            sample(hc_path, amp=1.0, normalize=True)

        self.assertEqual(len(session.backend.sample_events), 3)
        for ev in session.backend.sample_events:
            self.assertAlmostEqual(ev.amp * buf.peak, MAX_SAMPLE_NORMALIZED_PEAK, places=4)
        pcm_blocks = list(session.backend.render_blocks())
        self.assertGreater(len(pcm_blocks), 0)
        self.assertLessEqual(session.backend.pre_limiter_peak, MAX_SAMPLE_NORMALIZED_PEAK + 1e-4)

    def test_loop_region_stationary_subwindow_on_decaying_and_modulated_samples(self):
        import math
        from monochord.core.samples import MIN_STATIONARY_LOOP_SEC, SampleBuffer
        from monochord.backend.base import SampleEvent
        from monochord.backend.native.engine import _SampleVoice

        sr = 44100

        def _window_rms(arr: np.ndarray, idx: int, win_frames: int) -> float:
            i0 = max(0, min(len(arr) - win_frames, idx))
            seg = arr[i0 : i0 + win_frames]
            return float(np.sqrt(np.mean(seg * seg)))

        win_30ms = int(0.03 * sr)

        # 1. Sample with loud initial attack/decay settling into a stationary sustain plateau
        n1 = int(2.0 * sr)
        t1 = np.arange(n1, dtype=np.float64) / sr
        env1 = np.minimum(1.0, t1 / 0.02) * (0.32 + 0.68 * np.exp(-np.maximum(0.0, t1 - 0.02) / 0.30))
        carrier1 = 0.7 * np.sin(2.0 * math.pi * 220.0 * t1) + 0.3 * np.sin(2.0 * math.pi * 440.0 * t1)
        sig1 = env1 * carrier1
        buf1 = SampleBuffer("decay_plateau.wav", sr, 1, n1, sig1, sig1)

        region1 = buf1.loop_region()
        self.assertIsNotNone(region1)
        assert region1 is not None
        ls1, le1 = region1
        self.assertEqual((ls1, le1), (buf1.loop_start, buf1.loop_end))
        self.assertGreaterEqual(le1 - ls1, int(MIN_STATIONARY_LOOP_SEC * sr))
        # Snapped to rising zero-crossings
        self.assertLessEqual(buf1.data_l[ls1 - 1], 0.0)
        self.assertGreater(buf1.data_l[ls1], 0.0)
        self.assertLessEqual(buf1.data_l[le1 - 1], 0.0)
        self.assertGreater(buf1.data_l[le1], 0.0)

        naive_s1, naive_e1 = int(0.20 * n1), int(0.85 * n1)
        naive_drop_db1 = abs(
            20.0 * math.log10(_window_rms(sig1, naive_s1, win_30ms) / _window_rms(sig1, naive_e1 - win_30ms, win_30ms))
        )
        chosen_drop_db1 = abs(
            20.0 * math.log10(_window_rms(sig1, ls1, win_30ms) / _window_rms(sig1, le1 - win_30ms, win_30ms))
        )
        self.assertGreater(naive_drop_db1, 3.5)
        self.assertLess(chosen_drop_db1, 1.2)
        self.assertLess(chosen_drop_db1, naive_drop_db1 * 0.25)

        # 2. Pure exponential decay sample (no flat plateau) still minimizes RMS drop while keeping >= 0.4s
        sig2 = np.minimum(1.0, t1 / 0.02) * np.exp(-t1 / 1.5) * carrier1
        buf2 = SampleBuffer("exp_decay.wav", sr, 1, n1, sig2, sig2)
        region2 = buf2.loop_region()
        self.assertIsNotNone(region2)
        assert region2 is not None
        ls2, le2 = region2
        self.assertGreaterEqual(le2 - ls2, int(MIN_STATIONARY_LOOP_SEC * sr))
        self.assertLessEqual(buf2.data_l[ls2 - 1], 0.0)
        self.assertGreater(buf2.data_l[ls2], 0.0)
        self.assertLessEqual(buf2.data_l[le2 - 1], 0.0)
        self.assertGreater(buf2.data_l[le2], 0.0)
        naive_drop_db2 = abs(
            20.0 * math.log10(_window_rms(sig2, naive_s1, win_30ms) / _window_rms(sig2, naive_e1 - win_30ms, win_30ms))
        )
        chosen_drop_db2 = abs(
            20.0 * math.log10(_window_rms(sig2, ls2, win_30ms) / _window_rms(sig2, le2 - win_30ms, win_30ms))
        )
        self.assertLess(chosen_drop_db2, naive_drop_db2 * 0.5)

        # 3. Breath-modulated sample (loud swell in first half, stationary sustain in second half, then release tail)
        n3 = int(2.4 * sr)
        t3 = np.arange(n3, dtype=np.float64) / sr
        env3 = np.minimum(1.0, t3 / 0.04) * (
            0.45 + 0.50 * np.exp(-((t3 - 0.50) / 0.22) ** 2)
        )
        tail_idx0 = int(2.1 * sr)
        env3[tail_idx0:] *= np.linspace(1.0, 0.0, n3 - tail_idx0)
        carrier3 = 0.75 * np.sin(2.0 * math.pi * 293.66 * t3) + 0.25 * np.sin(2.0 * math.pi * 587.32 * t3)
        sig3 = env3 * carrier3
        wav_breath = os.path.join(self.tmp.name, "breath_modulated.wav")
        pcm3 = np.clip(np.round(sig3 * 32767.0), -32768, 32767).astype("<i2")
        self._make_raw_wav(wav_breath, 1, 1, sr, 16, pcm3.tobytes())

        buf3 = get_sample(wav_breath)
        region3 = buf3.loop_region()
        self.assertIsNotNone(region3)
        assert region3 is not None
        ls3, le3 = region3
        self.assertGreaterEqual(le3 - ls3, int(MIN_STATIONARY_LOOP_SEC * sr))
        # Must pick the stationary plateau after the 0.5s swell and before the 2.1s release tail
        self.assertGreater(ls3, int(0.80 * sr))
        self.assertLess(le3, tail_idx0)
        chosen_drop_db3 = abs(
            20.0 * math.log10(_window_rms(buf3.data_l, ls3, win_30ms) / _window_rms(buf3.data_l, le3 - win_30ms, win_30ms))
        )
        self.assertLess(chosen_drop_db3, 0.5)

        # Render 3.5s of looped sustain and verify absence of cyclic "wah-wah" modulation in the loop body
        ev3 = SampleEvent(
            sample_path=wav_breath,
            start_time=0.0,
            amp=1.0,
            pan=0.0,
            sustain=3.2,
            release=0.2,
            duration=3.4,
            loop=True,
        )
        voice3 = _SampleVoice(ev3, 0, sr)
        total3 = int(3.4 * sr)
        out_l = np.zeros(total3, dtype=np.float64)
        out_r = np.zeros(total3, dtype=np.float64)
        voice3.mix_into(out_l, out_r, 0)
        # Measure 50ms block RMS across the looped sustain region (after initial pass enters loop, before release)
        loop_body = out_l[int(1.2 * sr) : int(3.0 * sr)]
        blk = int(0.05 * sr)
        n_blks = len(loop_body) // blk
        blk_rms = np.sqrt(np.mean(loop_body[: n_blks * blk].reshape(n_blks, blk) ** 2, axis=1))
        loop_mod_db = 20.0 * math.log10(float(np.max(blk_rms)) / max(float(np.min(blk_rms)), 1e-9))
        self.assertLess(loop_mod_db, 1.0)

        # 4. Short sample fallback (< 0.4s total duration) still finds valid zero-crossing loop points
        n_short = int(0.22 * sr)
        t_short = np.arange(n_short, dtype=np.float64) / sr
        sig_short = 0.6 * np.sin(2.0 * math.pi * 440.0 * t_short)
        buf_short = SampleBuffer("short_tone.wav", sr, 1, n_short, sig_short, sig_short)
        reg_short = buf_short.loop_region()
        self.assertIsNotNone(reg_short)
        assert reg_short is not None
        self.assertGreater(reg_short[1] - reg_short[0], 32)
        self.assertLessEqual(buf_short.data_l[reg_short[0] - 1], 0.0)
        self.assertGreater(buf_short.data_l[reg_short[0]], 0.0)

        # 5. Loud attack swell settling into a quiet sustain plateau (0.22 * peak) then release tail,
        # plus stereo right-dominant buffer handling
        env_qp = np.minimum(1.0, t3 / 0.02) * (0.22 + 0.78 * np.exp(-((t3 - 0.25) / 0.12) ** 2))
        env_qp[tail_idx0:] *= np.linspace(1.0, 0.0, n3 - tail_idx0)
        sig_qp = env_qp * carrier3
        buf_stereo_r = SampleBuffer("stereo_right.wav", sr, 2, n3, np.zeros(n3, dtype=np.float64), sig_qp)
        reg_sr = buf_stereo_r.loop_region()
        self.assertIsNotNone(reg_sr)
        assert reg_sr is not None
        ls_sr, le_sr = reg_sr
        self.assertGreaterEqual(le_sr - ls_sr, int(MIN_STATIONARY_LOOP_SEC * sr))
        self.assertGreater(ls_sr, int(0.50 * sr))
        self.assertLess(le_sr, tail_idx0)
        self.assertLessEqual(buf_stereo_r.data_r[ls_sr - 1], 0.0)
        self.assertGreater(buf_stereo_r.data_r[ls_sr], 0.0)

    def test_sample_instrument_default_and_override_loop_crossfade(self):
        import math
        from monochord.core.samples import DEFAULT_LOOP_CROSSFADE_SEC, SampleBuffer
        from monochord.backend.base import SampleEvent
        from monochord.backend.native.engine import _SampleVoice
        from monochord import bus
        from monochord.dsl.time import tempo_map

        sr = 44100
        self.assertGreaterEqual(DEFAULT_LOOP_CROSSFADE_SEC, 0.05)
        self.assertLessEqual(DEFAULT_LOOP_CROSSFADE_SEC, 0.08)

        inst_dir = os.path.join(self.tmp.name, "xfade_inst")
        os.makedirs(inst_dir, exist_ok=True)
        n_frames = int(1.0 * sr)
        t = np.arange(n_frames, dtype=np.float64) / sr
        sig = 0.5 * np.sin(2.0 * math.pi * 261.63 * t)
        pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype("<i2")
        c4_path = os.path.join(inst_dir, "C4.wav")
        self._make_raw_wav(c4_path, 1, 1, sr, 16, pcm.tobytes())

        # 1. Default loop_crossfade on sample_instrument (both implicit loop=None with sustain>0 and explicit loop=True)
        session = get_session()
        session.reset()
        use_bpm(120)
        sample_instrument(inst_dir, "C4", sustain=3.0, release=0.5)
        ev_auto = session.backend.sample_events[-1]
        self.assertTrue(ev_auto.loop)
        self.assertAlmostEqual(ev_auto.loop_crossfade, DEFAULT_LOOP_CROSSFADE_SEC, places=6)
        voice_auto = _SampleVoice(ev_auto, 0, sr)
        self.assertTrue(voice_auto.loop_enabled)
        self.assertAlmostEqual(voice_auto.loop_xfade, round(DEFAULT_LOOP_CROSSFADE_SEC * sr), delta=2.0)

        sample_instrument(inst_dir, "C4", sustain=3.0, release=0.5, loop=True)
        ev_explicit_loop = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_explicit_loop.loop_crossfade, DEFAULT_LOOP_CROSSFADE_SEC, places=6)

        # 2. Explicit loop_crossfade override (float, zero, and callable)
        sample_instrument(inst_dir, "C4", sustain=3.0, release=0.5, loop=True, loop_crossfade=0.08)
        ev_override = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_override.loop_crossfade, 0.08, places=6)
        voice_override = _SampleVoice(ev_override, 0, sr)
        self.assertAlmostEqual(voice_override.loop_xfade, round(0.08 * sr), delta=2.0)

        sample_instrument(inst_dir, "C4", sustain=3.0, release=0.5, loop=True, loop_crossfade=0.0)
        ev_zero = session.backend.sample_events[-1]
        self.assertEqual(ev_zero.loop_crossfade, 0.0)
        voice_zero = _SampleVoice(ev_zero, 0, sr)
        self.assertEqual(voice_zero.loop_xfade, 0.0)

        sample(c4_path, sustain=3.0, release=0.5, loop=True, loop_crossfade=lambda b: 0.05)
        ev_callable = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_callable.loop_crossfade, 0.05, places=6)

        # Invalid loop_crossfade values raise ValueError
        for bad_xf in (-0.01, float("nan"), float("inf"), "50ms", True):
            with self.assertRaises(ValueError):
                sample_instrument(inst_dir, "C4", sustain=2.0, loop_crossfade=bad_xf)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                sample(c4_path, sustain=2.0, loop=True, loop_crossfade=bad_xf)  # type: ignore[arg-type]

        # 3. Equal-power crossfade maintains constant RMS across quadrature (uncorrelated) loop boundary
        # Signal is sin(w*t) around loop_start and cos(w*t) around loop_end.
        # Linear crossfade dips by -3.01 dB at midpoint; equal-power crossfade stays at 0.0 dB!
        ls_q = int(0.20 * sr)
        le_q = int(0.80 * sr)
        xf_sec = 0.065
        xf_frames = int(round(xf_sec * sr))
        freq_q = 400.0
        sig_q = np.zeros(n_frames, dtype=np.float64)
        # First half around ls_q is sin; second half around le_q is cos
        mid_q = (ls_q + le_q) // 2
        sig_q[:mid_q] = 0.8 * np.sin(2.0 * math.pi * freq_q * t[:mid_q])
        sig_q[mid_q:] = 0.8 * np.cos(2.0 * math.pi * freq_q * t[mid_q:])
        wav_q = os.path.join(self.tmp.name, "quad_loop.wav")
        TestSampleInstrument._write_wav_with_smpl(wav_q, sig_q.tolist(), ls_q, le_q, sr=sr)

        ev_q = SampleEvent(
            sample_path=wav_q,
            start_time=0.0,
            amp=1.0,
            pan=0.0,
            sustain=1.5,
            release=0.1,
            duration=1.6,
            loop=True,
            loop_crossfade=xf_sec,
        )
        voice_q = _SampleVoice(ev_q, 0, sr)
        # Pan=0.0 applies 1/sqrt(2) per channel; sum L+R * 1/sqrt(2) or check L channel directly
        buf_ql = np.zeros(int(1.2 * sr), dtype=np.float64)
        buf_qr = np.zeros(int(1.2 * sr), dtype=np.float64)
        voice_q.mix_into(buf_ql, buf_qr, 0)
        # Crossfade happens over frames [le_q - xf_frames, le_q)
        xf_mid_start = le_q - (xf_frames * 3) // 4
        xf_mid_end = le_q - xf_frames // 4
        steady_rms = float(np.sqrt(np.mean(buf_ql[ls_q : ls_q + xf_frames // 2] ** 2)))
        xf_mid_rms = float(np.sqrt(np.mean(buf_ql[xf_mid_start:xf_mid_end] ** 2)))
        diff_db = abs(20.0 * math.log10(xf_mid_rms / steady_rms))
        self.assertLess(diff_db, 0.25)

        # Block continuity: rendering 4096-frame chunks across loop crossfades matches single-call render
        voice_q_chunked = _SampleVoice(ev_q, 0, sr)
        n_q_total = len(buf_ql)
        chunk_ql = np.zeros(n_q_total, dtype=np.float64)
        chunk_qr = np.zeros(n_q_total, dtype=np.float64)
        for blk_start in range(0, n_q_total, 4096):
            blk_end = min(n_q_total, blk_start + 4096)
            sl = np.zeros(blk_end - blk_start, dtype=np.float64)
            sr_b = np.zeros(blk_end - blk_start, dtype=np.float64)
            voice_q_chunked.mix_into(sl, sr_b, blk_start)
            chunk_ql[blk_start:blk_end] = sl
            chunk_qr[blk_start:blk_end] = sr_b
        self.assertLess(float(np.max(np.abs(buf_ql - chunk_ql))), 1e-12)
        self.assertLess(float(np.max(np.abs(buf_qr - chunk_qr))), 1e-12)

        # 4. Test sample_instrument looping in 3 places: at start, inside mid-piece tempo_map, and inside bus(fx=...)
        session.reset()
        use_bpm(120)
        sample_instrument(inst_dir, "C4", sustain=2.5, release=0.25)
        sleep(1.0)
        with tempo_map([(1.0, 120), (3.0, 90)]):
            sample_instrument(inst_dir, "C4", sustain=2.5, release=0.25, loop_crossfade=0.07)
            sleep(1.0)
        with bus("lead", fx=fx("reverb", mix=0.15), amp=0.9):
            sample_instrument(inst_dir, "C4", sustain=2.5, release=0.25)

        self.assertEqual(len(session.backend.sample_events), 3)
        self.assertTrue(all(e.loop for e in session.backend.sample_events))
        self.assertAlmostEqual(session.backend.sample_events[0].loop_crossfade, DEFAULT_LOOP_CROSSFADE_SEC, places=6)
        self.assertAlmostEqual(session.backend.sample_events[1].loop_crossfade, 0.07, places=6)
        self.assertAlmostEqual(session.backend.sample_events[2].loop_crossfade, DEFAULT_LOOP_CROSSFADE_SEC, places=6)

    def test_check_extreme_pitch_shift_and_unsteady_or_short_loop_warnings(self):
        from monochord.check import check_script

        sr = 44100
        diag_dir = os.path.join(self.tmp.name, "diag_shakuhachi")
        os.makedirs(diag_dir, exist_ok=True)
        # Single root sample C4.wav (1.0s steady sine -> loop window ~0.65s >= 0.5s, 0 dB drop)
        n_steady = int(1.0 * sr)
        t_steady = np.arange(n_steady, dtype=np.float64) / sr
        sig_steady = 0.5 * np.sin(2.0 * np.pi * 261.63 * t_steady)
        pcm_steady = np.clip(np.round(sig_steady * 32767.0), -32768, 32767).astype("<i2")
        c4_steady = os.path.join(diag_dir, "C4.wav")
        self._make_raw_wav(c4_steady, 1, 1, sr, 16, pcm_steady.tobytes())

        # 1. Pitch shift <= 5 semitones vs > 5 semitones (formant warping > 30%)
        # <= 3.5 semitones (Eb4 = +3st): no pitch-shift warning at all
        # 5.0 semitones (F4 = +5st): moderate pitch-shift warning, no >30% formant-warp clause
        # > 5.0 semitones (F#4 = +6st, F3 = -7st, rate=1.5 on C4 = +7st, glide C4->G4 = +7st): formant-warp warning!
        script_le5 = os.path.join(self.tmp.name, "pitch_le5.py")
        with open(script_le5, "w", encoding="utf-8") as f:
            f.write(
                f"from monochord import *\n"
                f"with run_track():\n"
                f"    use_bpm(120)\n"
                f"    with groove(humanize_cents=20):\n"
                f"        sample_instrument({diag_dir!r}, 'Eb4', release=0.3)\n"
                f"        for _ in range(8):\n"
                f"            sample_instrument({diag_dir!r}, 'F4', release=0.3)\n"
            )
        chk_le5 = check_script(script_le5, analyze_audio=False)
        self.assertTrue(chk_le5["ok"], chk_le5)
        formant_w_le5 = [w for w in chk_le5["warnings"] if "warps acoustic formants" in w]
        self.assertEqual(formant_w_le5, [], chk_le5["warnings"])

        script_gt5 = os.path.join(self.tmp.name, "pitch_gt5.py")
        with open(script_gt5, "w", encoding="utf-8") as f:
            f.write(
                f"from monochord import *\n"
                f"with run_track():\n"
                f"    use_bpm(120)\n"
                f"    with groove(humanize_cents=20):\n"
                f"        for _ in range(10):\n"
                f"            sample_instrument({diag_dir!r}, 'F#4', release=0.2)\n"
                f"    sample_instrument({diag_dir!r}, 'C4', rate=1.5, release=0.2)\n"
                f"    sample_instrument({diag_dir!r}, [(0, 'C4'), (0.5, 'G4')], sustain=0.5, release=0.1)\n"
            )
        chk_gt5 = check_script(script_gt5, analyze_audio=False)
        self.assertTrue(chk_gt5["ok"], chk_gt5)
        formant_w_gt5 = [w for w in chk_gt5["warnings"] if "warps acoustic formants by >30%" in w]
        # Deduplicated: 10 repeated F#4 notes + 1 rate=1.5 C4 + 1 glide C4->G4 = 3 distinct warnings
        self.assertEqual(len(formant_w_gt5), 3, chk_gt5["warnings"])
        self.assertTrue(any("+6.0 semitones" in w and "'F#4'" in w for w in formant_w_gt5), formant_w_gt5)
        self.assertTrue(any("+7.0 semitones" in w and "1.50x rate" in w for w in formant_w_gt5), formant_w_gt5)
        self.assertTrue(any("+7.0 semitones" in w and "G4 (67)" in w for w in formant_w_gt5), formant_w_gt5)

        # 2. Short loop (< 0.5s loop span) and decaying loop (> 6 dB drop across loop window)
        short_dir = os.path.join(self.tmp.name, "short_loop_inst")
        os.makedirs(short_dir, exist_ok=True)
        # 0.35s sample with 0.25s smpl loop (loop_start=0.05s, loop_end=0.30s -> loop_duration_s = 0.25s < 0.5s)
        n_short = int(0.35 * sr)
        t_short = np.arange(n_short, dtype=np.float64) / sr
        sig_short = 0.5 * np.sin(2.0 * np.pi * 261.63 * t_short)
        c4_short = os.path.join(short_dir, "C4.wav")
        TestSampleInstrument._write_wav_with_smpl(
            c4_short, sig_short.tolist(), int(0.05 * sr), int(0.30 * sr), sr=sr
        )

        decay_dir = os.path.join(self.tmp.name, "decay_loop_inst")
        os.makedirs(decay_dir, exist_ok=True)
        # 0.80s sample with 0.60s smpl loop (0.10..0.70s) that drops by ~10 dB across the loop window
        n_dec = int(0.80 * sr)
        t_dec = np.arange(n_dec, dtype=np.float64) / sr
        env_dec = 0.8 * (10.0 ** (-10.0 * (t_dec / 0.60) / 20.0))
        sig_dec = env_dec * np.sin(2.0 * np.pi * 261.63 * t_dec)
        c4_decay = os.path.join(decay_dir, "C4.wav")
        TestSampleInstrument._write_wav_with_smpl(
            c4_decay, sig_dec.tolist(), int(0.10 * sr), int(0.70 * sr), sr=sr
        )

        # 2a. Looped <= 3 times after loop_end (short loop: 0.30s + 0.25s * 3 = 1.05s;
        # decaying loop: 0.70s + 0.60s * 3 = 2.50s) -> NO warning,
        # and steady >= 0.5s loop looped > 3 times (0.65s * 6 = 3.9s) -> NO warning!
        script_loop_ok = os.path.join(self.tmp.name, "loop_ok.py")
        with open(script_loop_ok, "w", encoding="utf-8") as f:
            f.write(
                f"from monochord import *\n"
                f"with run_track():\n"
                f"    use_bpm(60)\n"
                f"    sample_instrument({short_dir!r}, 'C4', sustain=1.00, release=0.1)\n"
                f"    sample({c4_short!r}, loop=True, sustain=1.05, release=0.1)\n"
                f"    sample_instrument({decay_dir!r}, 'C4', sustain=2.40, release=0.1)\n"
                f"    sample({c4_decay!r}, loop=True, sustain=2.50, release=0.1)\n"
                f"    sample_instrument({diag_dir!r}, 'C4', sustain=4.0, release=0.2)\n"
            )
        chk_loop_ok = check_script(script_loop_ok, analyze_audio=False)
        self.assertTrue(chk_loop_ok["ok"], chk_loop_ok)
        loop_w_ok = [w for w in chk_loop_ok["warnings"] if "loop=True repeats sample" in w]
        self.assertEqual(loop_w_ok, [], chk_loop_ok["warnings"])

        # 2b. Looped > 3 times on short (<0.5s) and decaying (>6 dB) samples:
        # Tested at start, inside a mid-piece tempo_map (including @in_thread retiming), and inside bus(fx=...),
        # plus deduplication when 15 notes repeat on the same sample!
        script_loop_warn = os.path.join(self.tmp.name, "loop_warn.py")
        with open(script_loop_warn, "w", encoding="utf-8") as f:
            f.write(
                f"from monochord import *\n"
                f"from monochord import bus\n"
                f"with run_track():\n"
                f"    use_bpm(120)\n"
                f"    # (a) At start (120 BPM: sustain=2.6 beats = 1.30s -> (1.30 - 0.30) / 0.25 = 4.0x loops on short_dir)\n"
                f"    for _ in range(15):\n"
                f"        sample_instrument({short_dir!r}, 'C4', sustain=2.6, release=0.1)\n"
                f"    sleep(1.0)\n"
                f"    # (b) Inside mid-piece tempo_map (slows to 60 BPM at beat 1 for 3 beats then 240 BPM: sustain=3.4 beats = 3.1s -> (3.1 - 0.7) / 0.6 = 4.0x loops on decay_dir,\n"
                f"    #     followed by a second note at beat 4 where tempo_map speeds up to 240 BPM so sustain=5.0 beats = 1.25s -> (1.25 - 0.7) / 0.6 = 0.92x <= 3x)\n"
                f"    @in_thread\n"
                f"    def _part():\n"
                f"        sample_instrument({decay_dir!r}, 'C4', sustain=3.4, release=0.1)\n"
                f"        sleep(3.0)\n"
                f"        sample_instrument({decay_dir!r}, 'C4', sustain=5.0, release=0.1)\n"
                f"    with tempo_map([(0, 60), (3, 60), (3.001, 240), (8.999, 240), (9, 60)]):\n"
                f"        sleep(9.0)\n"
                f"    # (c) Inside bus(fx=...) with direct sample(..., loop=True)\n"
                f"    with bus('loops', fx=fx('lpf', cutoff=6000)):\n"
                f"        sample({c4_short!r}, loop=True, sustain=2.8, release=0.1)\n"
            )
        chk_loop_warn = check_script(script_loop_warn, analyze_audio=False)
        self.assertTrue(chk_loop_warn["ok"], chk_loop_warn)
        loop_w = [w for w in chk_loop_warn["warnings"] if "loop=True repeats sample" in w]
        # Exactly 3 deduplicated warnings:
        # 1 for sample_instrument(short_dir), 1 for sample_instrument(decay_dir), 1 for sample(c4_short)
        self.assertEqual(len(loop_w), 3, chk_loop_warn["warnings"])
        self.assertTrue(
            any("short_loop_inst" in w and "4.0x (> 3x)" in w and "short loop span 0.25s (< 0.50s)" in w for w in loop_w),
            loop_w,
        )
        self.assertTrue(
            any("decay_loop_inst" in w and "4.0x (> 3x)" in w and "envelope drop across loop window (> 6.0 dB)" in w for w in loop_w),
            loop_w,
        )
        self.assertTrue(
            any("sample('C4.wav')" in w and "10.0x (> 3x)" in w and "short loop span 0.25s (< 0.50s)" in w for w in loop_w),
            loop_w,
        )

    def test_loop_warning_counts_repeats_from_loop_end(self):
        """Quickfix 1: loop warning counts repeats as max(0, hold_s - (loop_end_s - start_s) / rate) / span."""
        import math
        from monochord.dsl.api import in_thread

        sr = 44100
        tb_dir = os.path.join(self.tmp.name, "bass_trombone")
        os.makedirs(tb_dir, exist_ok=True)
        # 4.8s sample A#1_p.wav with loop window 2.29..2.72s (span 0.43s < 0.50s)
        n_tb = int(4.8 * sr)
        t_tb = np.arange(n_tb, dtype=np.float64) / sr
        sig_tb = 0.5 * np.sin(2.0 * math.pi * 58.27 * t_tb)
        as1_path = os.path.join(tb_dir, "A#1_p.wav")
        TestSampleInstrument._write_wav_with_smpl(
            as1_path, sig_tb.tolist(), int(round(2.29 * sr)), int(round(2.72 * sr)), sr=sr
        )

        # 1. Repro from QUICKFIXES.md: 1.8s note on A#1_p.wav (loop window 2.29..2.72s)
        # Playhead never reaches 2.29s (or 2.72s), so repeat count is 0.0x -> NO warning!
        session = get_session()
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(tb_dir, "A#1", velocity="p", sustain=1.8, release=0.1)
        sample(as1_path, loop=True, sustain=1.8, release=0.1)
        # Even when holding into the first pass of the loop (2.5s < 2.72s) or repeating <= 3x (4.0s -> (4.0 - 2.72)/0.43 = 2.98x):
        sample_instrument(tb_dir, "A#1", velocity="p", sustain=2.5, release=0.1)
        sample_instrument(tb_dir, "A#1", velocity="p", sustain=4.0, release=0.1)
        self.assertEqual([w for w in session.warnings if "repeats sample" in w], [])

        # 2. Holding past loop_end for > 3x repeats:
        # Tested at start, inside a mid-piece tempo_map (with pitch shift / rate), inside bus(fx=...), and with start > 0:
        # (a) At start (60 BPM: sustain=4.44s -> (4.44 - 2.72) / 0.43 = 4.0x)
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(tb_dir, "A#1", velocity="p", sustain=4.44, release=0.1)
        w_start = [w for w in session.warnings if "repeats sample" in w]
        self.assertEqual(len(w_start), 1, session.warnings)
        self.assertIn("4.0x (> 3x)", w_start[0])

        # (b) Inside mid-piece tempo_map with rate=2.0 (loop_end_s / rate = 1.36s, span = 0.215s):
        # At 120 BPM (1 beat = 0.5s), sustain=4.0 beats = 2.0s -> (2.0 - 1.36) / 0.215 = 2.98x <= 3x (no warning),
        # while sustain=4.44 beats = 2.22s -> (2.22 - 1.36) / 0.215 = 4.0x > 3x (warns 4.0x).
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sleep(1.0)
        with tempo_map([(0, 120), (8, 120)]):
            sample_instrument(tb_dir, "A#1", velocity="p", rate=2.0, sustain=4.0, release=0.1)
            self.assertEqual([w for w in session.warnings if "repeats sample" in w], [])
            sample_instrument(tb_dir, "A#1", velocity="p", rate=2.0, sustain=4.44, release=0.1)
            w_tm = [w for w in session.warnings if "repeats sample" in w]
            self.assertEqual(len(w_tm), 1, session.warnings)
            self.assertIn("4.0x (> 3x)", w_tm[0])

        # (c) Inside bus(fx=...) and with custom start > 0.0 (start=0.25 -> start_s=1.20s, first_pass_s=2.72-1.20=1.52s)
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        with bus("brass", fx=fx("reverb", mix=0.1)):
            sample(as1_path, loop=True, start=0.25, sustain=2.8, release=0.1)
            self.assertEqual([w for w in session.warnings if "repeats sample" in w], [])
            sample(as1_path, loop=True, start=0.25, sustain=3.24, release=0.1)
            w_bus = [w for w in session.warnings if "repeats sample" in w]
            self.assertEqual(len(w_bus), 1, session.warnings)
            self.assertIn("4.0x (> 3x)", w_bus[0])

    def test_stereo_sample_balance_pan_law(self):
        """Stereo samples use a balance law (unity at pan=0, opposite channel tapered on pan) while mono samples use constant-power."""
        import math
        from monochord.backend.native.engine import _SampleVoice
        from monochord.dsl.time import tempo_map
        from monochord import bus

        sr = 44100
        n_frames = 8192
        t = np.arange(n_frames, dtype=np.float64) / sr
        sig_l = 0.8 * np.sin(2.0 * math.pi * 220.0 * t)
        sig_r = 0.6 * np.sin(2.0 * math.pi * 330.0 * t)
        interleaved = np.empty(n_frames * 2, dtype=np.int16)
        interleaved[0::2] = np.round(sig_l * 32767.0).astype(np.int16)
        interleaved[1::2] = np.round(sig_r * 32767.0).astype(np.int16)
        stereo_path = os.path.join(self.tmp.name, "stereo_bal.wav")
        self._make_raw_wav(stereo_path, 1, 2, sr, 16, interleaved.tobytes())

        mono_pcm = np.round(sig_l * 32767.0).astype(np.int16)
        mono_path = os.path.join(self.tmp.name, "mono_cp.wav")
        self._make_raw_wav(mono_path, 1, 1, sr, 16, mono_pcm.tobytes())

        def render_voice_peaks(ev):
            v = _SampleVoice(ev, 0, sr)
            bl = np.zeros(n_frames, dtype=np.float64)
            br = np.zeros(n_frames, dtype=np.float64)
            v.mix_into(bl, br, 0)
            # Check inner steady window (skipping 2ms fade edges)
            return float(np.max(np.abs(bl[200:-200]))), float(np.max(np.abs(br[200:-200])))

        session = get_session()

        # 1. Static pan on stereo file: pan=0 -> unity (0.8, 0.6); pan=-1 -> (0.8, 0.0); pan=+1 -> (0.0, 0.6); pan=-0.5 -> (0.8, 0.3)
        for pan_val, exp_l, exp_r in (
            (0.0, 0.8, 0.6),
            (-1.0, 0.8, 0.0),
            (1.0, 0.0, 0.6),
            (-0.5, 0.8, 0.3),
            (0.5, 0.4, 0.6),
        ):
            session.reset()
            use_bpm(120)
            sample(stereo_path, amp=1.0, pan=pan_val)
            pl, pr = render_voice_peaks(session.backend.sample_events[-1])
            self.assertAlmostEqual(pl, exp_l, places=3)
            self.assertAlmostEqual(pr, exp_r, places=3)

        # Mono file still uses constant-power pan law: pan=0 -> 0.8 / sqrt(2) ≈ 0.5657 on both channels
        session.reset()
        use_bpm(120)
        sample(mono_path, amp=1.0, pan=0.0)
        mpl, mpr = render_voice_peaks(session.backend.sample_events[-1])
        self.assertAlmostEqual(mpl, 0.8 / math.sqrt(2.0), places=3)
        self.assertAlmostEqual(mpr, 0.8 / math.sqrt(2.0), places=3)

        # 2. Pan breakpoint envelope on stereo sample at start, inside mid-piece tempo_map, and inside bus(fx=...):
        session.reset()
        use_bpm(120)
        # (a) At start (120 BPM: beat 0.2 = 0.1s)
        sample(stereo_path, amp=1.0, pan=[(0.0, -1.0), (0.2, 0.0)])
        sleep(1.0)
        # (b) Inside mid-piece tempo_map (240 BPM: 0.4 beats = 0.1s)
        with tempo_map([(1.0, 240), (2.0, 240)]):
            sample(stereo_path, amp=1.0, pan=[(0.0, 0.0), (0.4, 1.0)])
            sleep(1.0)
        # (c) Inside bus(fx=...) (at 240 BPM: 0.4 beats = 0.1s)
        with bus("st_bus", fx=fx("level", amp=1.0)):
            sample(stereo_path, amp=1.0, pan=[(0.0, 0.0), (0.4, -1.0)])

        ev_a, ev_b, ev_c = session.backend.sample_events[-3:]
        self.assertAlmostEqual(ev_a.pan_env[-1][0], 0.1, places=5)
        self.assertAlmostEqual(ev_b.pan_env[-1][0], 0.1, places=5)
        self.assertAlmostEqual(ev_c.pan_env[-1][0], 0.1, places=5)

        # Block continuity for stereo sample with pan_env across 4096-frame boundary
        v_one = _SampleVoice(ev_a, 0, sr)
        bl_one = np.zeros(n_frames, dtype=np.float64)
        br_one = np.zeros(n_frames, dtype=np.float64)
        v_one.mix_into(bl_one, br_one, 0)

        v_blk = _SampleVoice(ev_a, 0, sr)
        bl_blk = np.zeros(n_frames, dtype=np.float64)
        br_blk = np.zeros(n_frames, dtype=np.float64)
        for b0 in range(0, n_frames, 4096):
            sub_l = np.zeros(4096, dtype=np.float64)
            sub_r = np.zeros(4096, dtype=np.float64)
            v_blk.mix_into(sub_l, sub_r, b0)
            bl_blk[b0 : b0 + 4096] = sub_l
            br_blk[b0 : b0 + 4096] = sub_r
        np.testing.assert_allclose(bl_blk, bl_one, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(br_blk, br_one, rtol=1e-12, atol=1e-12)

    def test_velocity_crossfade_equal_power_contexts_and_16_layer_pedalled_chord_budget(self):
        """Priority 2.1: Equal-power velocity crossfade for float velocities, nearest-layer for string labels, 1 SampleEvent per note, and fast 16-layer pedalled chord rendering."""
        import math
        import time
        from monochord.backend.native.engine import _SampleVoice
        from monochord.dsl.time import tempo_map
        from monochord import bus

        sr = 44100
        n_frames = 8192
        t = np.arange(n_frames, dtype=np.float64) / sr

        # 1. Named dynamic layers: pp (0.15), p (0.30), mf (0.62), f (0.76), ff (0.90)
        named_dir = os.path.join(self.tmp.name, "named_xfade_inst")
        os.makedirs(named_dir, exist_ok=True)
        layer_freqs = {"pp": 220.0, "p": 330.0, "mf": 440.0, "f": 550.0, "ff": 660.0}
        layer_amps = {"pp": 0.20, "p": 0.35, "mf": 0.55, "f": 0.75, "ff": 0.90}
        for dyn, freq in layer_freqs.items():
            sig = layer_amps[dyn] * np.sin(2.0 * math.pi * freq * t)
            pcm = np.round(sig * 32767.0).astype(np.int16)
            self._make_raw_wav(os.path.join(named_dir, f"C4_{dyn}.wav"), 1, 1, sr, 16, pcm.tobytes())

        inst_named = get_sample_instrument(named_dir)

        # Backward compatibility: select() still returns (SampleRegion, semitone_shift)
        reg_sel, shift_sel = inst_named.select(60, velocity=0.46)
        self.assertEqual(shift_sel, 0.0)
        self.assertTrue(reg_sel.filepath.endswith(("C4_p.wav", "C4_mf.wav")))

        # Midpoint between p (0.30) and mf (0.62) is vel = 0.46 -> equal-power weights cos(pi/4) = sin(pi/4) = sqrt(0.5)
        layers_mid, shift_mid = inst_named.select_xfade(60, velocity=0.46)
        self.assertEqual(shift_mid, 0.0)
        self.assertEqual(len(layers_mid), 2)
        (r_lo, w_lo), (r_hi, w_hi) = layers_mid
        self.assertTrue(r_lo.filepath.endswith("C4_p.wav"))
        self.assertTrue(r_hi.filepath.endswith("C4_mf.wav"))
        self.assertAlmostEqual(w_lo, math.sqrt(0.5), places=6)
        self.assertAlmostEqual(w_hi, math.sqrt(0.5), places=6)
        self.assertAlmostEqual(w_lo * w_lo + w_hi * w_hi, 1.0, places=9)

        # 25% of the way from p (0.30) to mf (0.62): vel = 0.38 -> t = 0.25
        layers_q, _ = inst_named.select_xfade(60, velocity=0.38)
        self.assertEqual(len(layers_q), 2)
        self.assertAlmostEqual(layers_q[0][1], math.cos(0.25 * math.pi * 0.5), places=6)
        self.assertAlmostEqual(layers_q[1][1], math.sin(0.25 * math.pi * 0.5), places=6)
        self.assertAlmostEqual(layers_q[0][1] ** 2 + layers_q[1][1] ** 2, 1.0, places=9)

        # At or below lowest layer centre (<= 0.15) or at or above highest layer centre (>= 0.90) -> single layer, weight 1.0
        for v_low in (0.0, 0.05, 0.15):
            l_low, _ = inst_named.select_xfade(60, velocity=v_low)
            self.assertEqual(len(l_low), 1)
            self.assertTrue(l_low[0][0].filepath.endswith("C4_pp.wav"))
            self.assertEqual(l_low[0][1], 1.0)
        for v_high in (0.90, 0.95, 1.0):
            l_high, _ = inst_named.select_xfade(60, velocity=v_high)
            self.assertEqual(len(l_high), 1)
            self.assertTrue(l_high[0][0].filepath.endswith("C4_ff.wav"))
            self.assertEqual(l_high[0][1], 1.0)
        # Exact layer centre (0.62 -> mf) -> single layer, weight 1.0
        l_exact, _ = inst_named.select_xfade(60, velocity=0.62)
        self.assertEqual(len(l_exact), 1)
        self.assertTrue(l_exact[0][0].filepath.endswith("C4_mf.wav"))
        self.assertEqual(l_exact[0][1], 1.0)

        # String velocity labels ("pp", "mp", "mf", "ff") keep nearest-layer selection (no crossfade!)
        for label, expected_suffix in (("pp", "C4_pp.wav"), ("mp", "C4_mf.wav"), ("mf", "C4_mf.wav"), ("ff", "C4_ff.wav")):
            l_str, _ = inst_named.select_xfade(60, velocity=label)
            self.assertEqual(len(l_str), 1, f"Expected single layer for string label {label!r}")
            self.assertTrue(l_str[0][0].filepath.endswith(expected_suffix))
            self.assertEqual(l_str[0][1], 1.0)

        # 2. Numbered velocity layers v1..v4: centres at [0.125, 0.375, 0.625, 0.875]
        num_dir = os.path.join(self.tmp.name, "num_xfade_inst")
        os.makedirs(num_dir, exist_ok=True)
        for idx in range(1, 5):
            sig = (0.2 * idx) * np.sin(2.0 * math.pi * (200.0 * idx) * t)
            pcm = np.round(sig * 32767.0).astype(np.int16)
            self._make_raw_wav(os.path.join(num_dir, f"C4_v{idx}.wav"), 1, 1, sr, 16, pcm.tobytes())
        inst_num = get_sample_instrument(num_dir)
        # Midpoint between v1 (0.125) and v2 (0.375) is 0.25
        l_num_mid, _ = inst_num.select_xfade(60, velocity=0.25)
        self.assertEqual(len(l_num_mid), 2)
        self.assertTrue(l_num_mid[0][0].filepath.endswith("C4_v1.wav"))
        self.assertTrue(l_num_mid[1][0].filepath.endswith("C4_v2.wav"))
        self.assertAlmostEqual(l_num_mid[0][1], math.sqrt(0.5), places=6)
        self.assertAlmostEqual(l_num_mid[1][1], math.sqrt(0.5), places=6)
        # MIDI integer velocity 64 -> 64 / 127 ≈ 0.503937, between v2 (0.375) and v3 (0.625)
        l_midi64, _ = inst_num.select_xfade(60, velocity=64)
        t_64 = (64.0 / 127.0 - 0.375) / 0.25
        self.assertEqual(len(l_midi64), 2)
        self.assertTrue(l_midi64[0][0].filepath.endswith("C4_v2.wav"))
        self.assertTrue(l_midi64[1][0].filepath.endswith("C4_v3.wav"))
        self.assertAlmostEqual(l_midi64[0][1], math.cos(t_64 * math.pi * 0.5), places=6)
        self.assertAlmostEqual(l_midi64[1][1], math.sin(t_64 * math.pi * 0.5), places=6)

        # 3. Verify waveform mixing, normalization, and 1 SampleEvent per note (and per chord note)
        session = get_session()
        session.reset()
        use_bpm(120)
        sample_instrument(named_dir, "C4", velocity=0.46, amp=0.8, normalize=False)
        self.assertEqual(len(session.backend.sample_events), 1)
        ev_xf = session.backend.sample_events[0]
        self.assertIsNotNone(ev_xf.xfade_sample_path)
        self.assertAlmostEqual(ev_xf.xfade_gain_primary, math.sqrt(0.5), places=6)
        self.assertAlmostEqual(ev_xf.xfade_gain_secondary, math.sqrt(0.5), places=6)

        # Render the crossfaded voice and compare against weighted sum of single-layer voices
        session.reset()
        use_bpm(120)
        sample_instrument(named_dir, "C4", velocity="p", amp=0.8, normalize=False, cutoff=3000)
        ev_p = session.backend.sample_events[-1]
        self.assertIsNone(ev_p.xfade_sample_path)
        sample_instrument(named_dir, "C4", velocity="mf", amp=0.8, normalize=False, cutoff=3000)
        ev_mf = session.backend.sample_events[-1]
        self.assertIsNone(ev_mf.xfade_sample_path)
        sample_instrument(named_dir, "C4", velocity=0.46, amp=0.8, normalize=False, cutoff=3000)
        ev_both = session.backend.sample_events[-1]
        self.assertIsNotNone(ev_both.xfade_sample_path)

        def _render_ev(ev):
            v = _SampleVoice(ev, 0, sr)
            bl = np.zeros(n_frames, dtype=np.float64)
            br = np.zeros(n_frames, dtype=np.float64)
            v.mix_into(bl, br, 0)
            return bl, br

        bl_p, br_p = _render_ev(ev_p)
        bl_mf, br_mf = _render_ev(ev_mf)
        bl_both, br_both = _render_ev(ev_both)
        expected_l = math.sqrt(0.5) * bl_p + math.sqrt(0.5) * bl_mf
        expected_r = math.sqrt(0.5) * br_p + math.sqrt(0.5) * br_mf
        np.testing.assert_allclose(bl_both, expected_l, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(br_both, expected_r, rtol=1e-12, atol=1e-12)

        # Block continuity across 4096-frame boundaries for crossfaded voice
        v_chunk = _SampleVoice(ev_both, 0, sr)
        chk_l = np.zeros(n_frames, dtype=np.float64)
        chk_r = np.zeros(n_frames, dtype=np.float64)
        for b0 in range(0, n_frames, 4096):
            sl = np.zeros(4096, dtype=np.float64)
            sr_b = np.zeros(4096, dtype=np.float64)
            v_chunk.mix_into(sl, sr_b, b0)
            chk_l[b0 : b0 + 4096] = sl
            chk_r[b0 : b0 + 4096] = sr_b
        np.testing.assert_allclose(chk_l, bl_both, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(chk_r, br_both, rtol=1e-12, atol=1e-12)

        # With normalize=True: each layer weight is scaled by its own inst_map.normalization_gain(reg)
        session.reset()
        use_bpm(120)
        sample_instrument(named_dir, "C4", velocity=0.46, amp=0.8, normalize=True)
        ev_norm = session.backend.sample_events[-1]
        reg_p = [r for r in inst_named.regions_by_midi[60] if r.filepath.endswith("C4_p.wav")][0]
        reg_mf = [r for r in inst_named.regions_by_midi[60] if r.filepath.endswith("C4_mf.wav")][0]
        gains_by_path = {
            ev_norm.sample_path: ev_norm.xfade_gain_primary,
            ev_norm.xfade_sample_path: ev_norm.xfade_gain_secondary,
        }
        self.assertAlmostEqual(
            gains_by_path[reg_p.filepath],
            math.sqrt(0.5) * inst_named.normalization_gain(reg_p),
            places=6,
        )
        self.assertAlmostEqual(
            gains_by_path[reg_mf.filepath],
            math.sqrt(0.5) * inst_named.normalization_gain(reg_mf),
            places=6,
        )

        # Unequal layer lengths + mono/stereo promotion: short mono p (4000 frames) + longer stereo f (8000 frames)
        mixed_dir = os.path.join(self.tmp.name, "mixed_len_stereo_inst")
        os.makedirs(mixed_dir, exist_ok=True)
        n_short_p = 4000
        n_long_f = 8000
        pcm_p_mono = np.round(0.4 * np.sin(2.0 * math.pi * 220.0 * t[:n_short_p]) * 32767.0).astype(np.int16)
        self._make_raw_wav(os.path.join(mixed_dir, "C4_p.wav"), 1, 1, sr, 16, pcm_p_mono.tobytes())
        inter_f = np.empty(n_long_f * 2, dtype=np.int16)
        inter_f[0::2] = np.round(0.7 * np.sin(2.0 * math.pi * 440.0 * t[:n_long_f]) * 32767.0).astype(np.int16)
        inter_f[1::2] = np.round(0.5 * np.cos(2.0 * math.pi * 440.0 * t[:n_long_f]) * 32767.0).astype(np.int16)
        self._make_raw_wav(os.path.join(mixed_dir, "C4_f.wav"), 1, 2, sr, 16, inter_f.tobytes())

        session.reset()
        use_bpm(120)
        sample_instrument(mixed_dir, "C4", velocity=0.53, normalize=False)
        ev_mixed = session.backend.sample_events[-1]
        v_mixed = _SampleVoice(ev_mixed, 0, sr)
        self.assertEqual(v_mixed.total_frames, n_long_f)
        out_ml = np.zeros(n_long_f, dtype=np.float64)
        out_mr = np.zeros(n_long_f, dtype=np.float64)
        for b0 in range(0, n_long_f, 4096):
            cnt = min(4096, n_long_f - b0)
            sl = np.zeros(cnt, dtype=np.float64)
            sr_b = np.zeros(cnt, dtype=np.float64)
            v_mixed.mix_into(sl, sr_b, b0)
            out_ml[b0 : b0 + cnt] = sl
            out_mr[b0 : b0 + cnt] = sr_b
        self.assertTrue(v_mixed.done)
        # Tail after frame 4000 still has audio from the longer stereo 'f' layer
        self.assertGreater(float(np.max(np.abs(out_ml[4500:7500]))), 0.1)
        self.assertGreater(float(np.max(np.abs(out_mr[4500:7500]))), 0.1)

        # 4. AGENTS.md 3 contexts: (a) at track start, (b) inside a mid-piece tempo_map, (c) inside a bus(fx=...)
        session.reset()
        use_bpm(120)
        # (a) At start (single note -> 1 SampleEvent)
        sample_instrument(named_dir, "C4", velocity=0.46, sustain=0.5, release=0.1)
        sleep(1.0)
        # (b) Inside mid-piece tempo_map (3-note chord -> 3 SampleEvents, each crossfaded)
        with tempo_map([(1.0, 120), (3.0, 90)]):
            sample_instrument(named_dir, ["C4", "E4", "G4"], velocity=0.69, sustain=0.5, release=0.1)
            sleep(1.0)
        # (c) Inside bus(fx=...) (with string velocity "mf" -> 1 SampleEvent, no crossfade, plus float velocity 0.225 -> crossfaded)
        with bus("piano_bus", fx=fx("reverb", mix=0.15), amp=0.85):
            sample_instrument(named_dir, "C4", velocity="mf", sustain=0.5, release=0.1)
            sample_instrument(named_dir, "C4", velocity=0.225, sustain=0.5, release=0.1)

        self.assertEqual(len(session.backend.sample_events), 6)
        self.assertIsNotNone(session.backend.sample_events[0].xfade_sample_path)
        for chord_ev in session.backend.sample_events[1:4]:
            self.assertIsNotNone(chord_ev.xfade_sample_path)
        self.assertIsNone(session.backend.sample_events[4].xfade_sample_path)
        self.assertIsNotNone(session.backend.sample_events[5].xfade_sample_path)
        self.assertEqual(session.backend.sample_events[5].bus, "piano_bus")

        # 5. Benchmark: 16 velocity layers x pedalled chords (32 chord notes with intermediate float velocities)
        inst16_dir = os.path.join(self.tmp.name, "piano_16layer")
        os.makedirs(inst16_dir, exist_ok=True)
        n_16 = int(0.8 * sr)
        t_16 = np.arange(n_16, dtype=np.float64) / sr
        for root_name, freq0 in (("C4", 261.63), ("G4", 392.00)):
            for layer_i in range(1, 17):
                sig16 = (0.15 + 0.05 * layer_i) * np.exp(-t_16 / 0.6) * np.sin(
                    2.0 * math.pi * freq0 * t_16 + 0.1 * layer_i
                )
                pcm16 = np.round(sig16 * 32767.0).astype(np.int16)
                self._make_raw_wav(
                    os.path.join(inst16_dir, f"{root_name}_v{layer_i}.wav"),
                    1,
                    1,
                    sr,
                    16,
                    pcm16.tobytes(),
                )

        # Warm up instrument scan and sample cache once, then time pedalled chord scheduling + full audio render
        _ = get_sample_instrument(inst16_dir)
        session.reset()
        use_bpm(120)
        t0_bench = time.perf_counter()
        # 8 four-note pedalled chords = 32 notes, each with an intermediate float velocity between layer centres
        chords = [
            ["C4", "E4", "G4", "B4"],
            ["D4", "F4", "A4", "C5"],
        ] * 4
        for idx, ch in enumerate(chords):
            vel_f = 0.08 + 0.11 * idx  # intermediate float velocities crossfading adjacent layers out of 16
            sample_instrument(
                inst16_dir,
                ch,
                velocity=vel_f,
                sustain=1.5,
                release=0.4,
                cutoff=4500,
                pan=-0.2 + 0.05 * idx,
            )
            sleep(0.25)
        self.assertEqual(len(session.backend.sample_events), 32)
        self.assertTrue(all(e.xfade_sample_path is not None for e in session.backend.sample_events))
        rendered_blocks = list(session.backend.render_blocks())
        elapsed_bench = time.perf_counter() - t0_bench
        self.assertGreater(len(rendered_blocks), 0)
        self.assertLess(
            elapsed_bench,
            0.50,
            f"16-layer pedalled chords render took {elapsed_bench:.3f}s (budget < 0.50s)",
        )

    def test_release_sample_parsing_and_map(self):
        """Tests parsing of rel<N> and <note>_rel filenames and separation in SampleInstrumentMap."""
        from monochord.core.samples import (
            is_pitched_sample_filename,
            is_release_sample_filename,
            parse_sample_filename,
        )

        # 1. Salamander 1..88 key index: rel1 = A0 (21), rel40 = C4 (60), rel88 = C8 (108)
        self.assertEqual(parse_sample_filename("rel1.flac"), (21.0, 0.5, "default"))
        self.assertEqual(parse_sample_filename("rel40.wav"), (60.0, 0.5, "default"))
        self.assertEqual(parse_sample_filename("rel88.flac"), (108.0, 0.5, "default"))
        self.assertEqual(parse_sample_filename("rel_40.wav"), (60.0, 0.5, "default"))
        self.assertEqual(parse_sample_filename("rel-40.wav"), (60.0, 0.5, "default"))
        self.assertTrue(is_release_sample_filename("rel1.flac"))
        self.assertTrue(is_release_sample_filename("rel40.wav"))
        self.assertTrue(is_pitched_sample_filename("rel40.wav"))

        # 2. <note>_rel / rel_<note> / <midi>_rel
        self.assertEqual(parse_sample_filename("C4_rel.wav"), (60.0, 0.5, "default"))
        self.assertEqual(parse_sample_filename("F#3-rel.wav"), (54.0, 0.5, "default"))
        self.assertEqual(parse_sample_filename("rel_Bb2.wav"), (46.0, 0.5, "default"))
        self.assertEqual(parse_sample_filename("C4_rel_v2.wav"), (60.0, 2.0, "v2"))
        self.assertEqual(parse_sample_filename("60_rel.wav"), (60.0, 0.5, "default"))
        self.assertTrue(is_release_sample_filename("C4_rel.wav"))
        self.assertTrue(is_release_sample_filename("60_rel.wav"))
        self.assertFalse(is_release_sample_filename("C4_v1.wav"))

        # 3. SampleInstrumentMap separates sustain vs release regions
        mixed_dir = os.path.join(self.tmp.name, "piano_with_rel")
        os.makedirs(mixed_dir, exist_ok=True)
        sr = 44100
        pcm = (np.ones(4410, dtype=np.float64) * 10000.0).astype(np.int16).tobytes()
        for fname in ("C4_v1.wav", "G4_v1.wav", "rel40.wav", "G4_rel.wav"):
            self._make_raw_wav(os.path.join(mixed_dir, fname), 1, 1, sr, 16, pcm)

        inst_map = get_sample_instrument(mixed_dir)
        self.assertEqual(len(inst_map.regions), 2)
        self.assertEqual(len(inst_map.release_regions), 2)
        self.assertEqual(inst_map.sorted_notes, [60.0, 67.0])
        self.assertEqual(inst_map.sorted_release_notes, [60.0, 67.0])

        # Sustain select() never picks a release sample
        reg_sus, shift_sus = inst_map.select(60.0)
        self.assertEqual(os.path.basename(reg_sus.filepath), "C4_v1.wav")
        self.assertFalse(reg_sus.is_release)
        self.assertAlmostEqual(shift_sus, 0.0)

        # Release select_release() picks the nearest release sample
        rel_res = inst_map.select_release(62.0)
        self.assertIsNotNone(rel_res)
        reg_rel, shift_rel = rel_res
        self.assertEqual(os.path.basename(reg_rel.filepath), "rel40.wav")
        self.assertTrue(reg_rel.is_release)
        self.assertAlmostEqual(shift_rel, 2.0)

        # 4. Dedicated release-only folder loads without raising ValueError
        rel_only_dir = os.path.join(self.tmp.name, "piano_rel_only")
        os.makedirs(rel_only_dir, exist_ok=True)
        self._make_raw_wav(os.path.join(rel_only_dir, "rel40.wav"), 1, 1, sr, 16, pcm)
        rel_only_map = get_sample_instrument(rel_only_dir)
        self.assertEqual(len(rel_only_map.regions), 0)
        self.assertEqual(len(rel_only_map.release_regions), 1)
        reg_fallback, shift_fb = rel_only_map.select(60.0)
        self.assertEqual(os.path.basename(reg_fallback.filepath), "rel40.wav")
        self.assertAlmostEqual(shift_fb, 0.0)

    def test_release_samples_note_off_trigger_and_scaling(self):
        """Tests note-off release sample triggering, pedal extension, measured level scaling, and 3 contexts."""
        session = get_session()
        sr = 44100
        inst_dir = os.path.join(self.tmp.name, "piano_rel_trig")
        os.makedirs(inst_dir, exist_ok=True)

        # Decaying one-shot sustain sample: 3.0s tone decaying at -6.0 dB/s (distinct from old -3.0 dB/s)
        n_sus = int(3.0 * sr)
        t_sus = np.arange(n_sus, dtype=np.float64) / sr
        decay_db_per_s = 6.0
        env_sus = 10.0 ** (-decay_db_per_s * t_sus / 20.0)
        sus_arr = 0.5 * env_sus * np.sin(2.0 * np.pi * 261.63 * t_sus)
        pcm_sus = np.round(sus_arr * 32767.0).astype(np.int16).tobytes()
        self._make_raw_wav(os.path.join(inst_dir, "C4.wav"), 1, 1, sr, 16, pcm_sus)

        # Release sample (`rel40.wav` = C4): constant 0.8 amplitude 880 Hz burst for 0.15s
        n_rel = int(0.15 * sr)
        t_rel = np.arange(n_rel, dtype=np.float64) / sr
        rel_arr = 0.8 * np.sin(2.0 * np.pi * 880.0 * t_rel)
        pcm_rel = np.round(rel_arr * 32767.0).astype(np.int16).tobytes()
        self._make_raw_wav(os.path.join(inst_dir, "rel40.wav"), 1, 1, sr, 16, pcm_rel)

        def _render_pcm(block_frames: int = 4096) -> np.ndarray:
            raw = b"".join(session.backend.render_blocks(block_frames=block_frames))
            return np.frombuffer(raw, dtype="<i2").astype(np.float64).reshape(-1, 2) / 32768.0

        # 1. Note with sustain=0.5s at 60 BPM (note-off at 0.5s): release sample is audible in [0.5s, 0.65s]
        session.reset()
        use_bpm(60)
        sample_instrument(inst_dir, "C4", amp=0.8, loop=False, sustain=0.5, release=0.05, release_amp=0.5)
        self.assertEqual(len(session.backend.sample_events), 1)
        ev = session.backend.sample_events[0]
        self.assertIsNotNone(ev.release_sample_path)
        self.assertTrue(ev.release_sample_path.endswith("rel40.wav"))
        pcm_short = _render_pcm()
        # After release fade completes (0.56s..0.63s), the 880 Hz release sample is clearly audible
        rel_rms_short = float(np.sqrt(np.mean(pcm_short[int(0.56 * sr) : int(0.63 * sr)] ** 2)))
        self.assertGreater(rel_rms_short, 0.05)

        # Block continuity check: rendering with block_frames=257 matches block_frames=4096
        pcm_257 = _render_pcm(block_frames=257)
        np.testing.assert_allclose(pcm_short, pcm_257, atol=1e-4)

        # 2. Measured one-shot decay (-6.0 dB/s): holding for 1.5s vs 0.5s decays release gain by -6.0 dB (0.5x)
        session.reset()
        use_bpm(60)
        sample_instrument(inst_dir, "C4", amp=0.8, loop=False, sustain=1.5, release=0.05, release_amp=0.5)
        ev_long = session.backend.sample_events[0]
        expected_ratio = 10.0 ** (-decay_db_per_s * (1.5 - 0.5) / 20.0)
        self.assertAlmostEqual(ev_long.release_sample_gain / ev.release_sample_gain, expected_ratio, delta=0.02)
        pcm_long = _render_pcm()
        rel_rms_long = float(np.sqrt(np.mean(pcm_long[int(1.56 * sr) : int(1.63 * sr)] ** 2)))
        self.assertAlmostEqual(rel_rms_long / rel_rms_short, expected_ratio, delta=0.04)

        # Default release_amp is 0.08 (-22 dB), scaling proportionally vs release_amp=0.5
        session.reset()
        use_bpm(60)
        sample_instrument(inst_dir, "C4", amp=0.8, loop=False, sustain=0.5, release=0.05)
        ev_def = session.backend.sample_events[0]
        self.assertAlmostEqual(ev_def.release_sample_gain, ev.release_sample_gain * (0.08 / 0.5), places=6)

        # 3. Level-at-release scaling: lower sustain_level scales release_sample_gain proportionally
        session.reset()
        use_bpm(60)
        sample_instrument(
            inst_dir, "C4", amp=0.8, loop=False, decay=0.1, sustain=0.4, sustain_level=0.25, release=0.05, release_amp=0.5
        )
        ev_quiet_sus = session.backend.sample_events[0]
        self.assertAlmostEqual(ev_quiet_sus.release_sample_gain, ev.release_sample_gain * 0.25, places=5)

        # 4. Pedal extension (`pedal=[(0, 1.5)]`): key-up at beat 0.5 is held until pedal-up at beat 1.5
        session.reset()
        use_bpm(60)
        sample_instrument(
            inst_dir, "C4", amp=0.8, loop=False, sustain=0.5, release=0.05, release_amp=0.5, pedal=[(0, 1.5)]
        )
        ev_ped = session.backend.sample_events[0]
        self.assertAlmostEqual(ev_ped.sustain, 1.5, places=5)
        self.assertAlmostEqual(ev_ped.release_sample_gain, ev_long.release_sample_gain, places=6)
        pcm_ped = _render_pcm()
        rms_at_pedal_up = float(np.sqrt(np.mean(pcm_ped[int(1.56 * sr) : int(1.63 * sr)] ** 2)))
        self.assertGreater(rms_at_pedal_up, 0.02)

        # 5. Separate `release_folder=` parameter (both `<note>_rel` and plain `<note>`) and `release_amp=0.0` disable
        sustain_only_dir = os.path.join(self.tmp.name, "piano_sus_only")
        sep_rel_dir = os.path.join(self.tmp.name, "piano_sep_rel")
        plain_rel_dir = os.path.join(self.tmp.name, "piano_plain_rel")
        os.makedirs(sustain_only_dir, exist_ok=True)
        os.makedirs(sep_rel_dir, exist_ok=True)
        os.makedirs(plain_rel_dir, exist_ok=True)
        self._make_raw_wav(os.path.join(sustain_only_dir, "C4.wav"), 1, 1, sr, 16, pcm_sus)
        self._make_raw_wav(os.path.join(sep_rel_dir, "C4_rel.wav"), 1, 1, sr, 16, pcm_rel)
        self._make_raw_wav(os.path.join(plain_rel_dir, "C4.wav"), 1, 1, sr, 16, pcm_rel)

        session.reset()
        use_bpm(60)
        sample_instrument(
            sustain_only_dir, "C4", sustain=0.5, release=0.05, release_folder=sep_rel_dir, release_amp=0.4
        )
        self.assertTrue(session.backend.sample_events[0].release_sample_path.endswith("C4_rel.wav"))

        session.reset()
        use_bpm(60)
        sample_instrument(
            sustain_only_dir, "C4", sustain=0.5, release=0.05, release_folder=plain_rel_dir, release_amp=0.4
        )
        self.assertTrue(session.backend.sample_events[0].release_sample_path.endswith(os.path.join("piano_plain_rel", "C4.wav")))

        session.reset()
        use_bpm(60)
        sample_instrument(inst_dir, "C4", sustain=0.5, release=0.05, release_amp=0.0)
        self.assertIsNone(session.backend.sample_events[0].release_sample_path)

        with self.assertRaises(TypeError) as ctx_typo:
            sample_instrument(inst_dir, "C4", sustain=0.5, release_amps=0.3)
        self.assertIn("did you mean 'release_amp'?", str(ctx_typo.exception))

        # 6. All 3 AGENTS.md contexts: (a) at start, (b) inside mid-piece tempo_map, (c) inside bus(fx=...)
        session.reset()
        use_bpm(120)
        # (a) At start (120 BPM -> sustain=1.0 beat is 0.5s)
        sample_instrument(inst_dir, "C4", amp=0.8, loop=False, sustain=1.0, release=0.1, release_amp=0.5)
        sleep(2.0)
        # (b) Inside mid-piece tempo_map at beat 2.0 (60 BPM -> sustain=1.0 beat is 1.0s, so 0.5s more decay = -3.0 dB)
        with tempo_map([(2.0, 60), (4.0, 60)]):
            sample_instrument(inst_dir, "C4", amp=0.8, loop=False, sustain=1.0, release=0.1, release_amp=0.5)
            sleep(2.0)
        # (c) Inside bus(fx=...) (back at 120 BPM -> sustain=1.0 beat is 0.5s, bus amp=0.9)
        use_bpm(120)
        with bus("rel_piano_bus", fx=fx("reverb", mix=0.15), amp=0.9):
            sample_instrument(inst_dir, "C4", amp=0.8, loop=False, sustain=1.0, release=0.1, release_amp=0.5)

        self.assertEqual(len(session.backend.sample_events), 3)
        ev_a, ev_b, ev_c = session.backend.sample_events
        self.assertAlmostEqual(ev_a.sustain, 0.5, places=4)
        self.assertAlmostEqual(ev_b.sustain, 1.0, places=4)
        self.assertAlmostEqual(
            ev_b.release_sample_gain / ev_a.release_sample_gain,
            10.0 ** (-decay_db_per_s * (1.0 - 0.5) / 20.0),
            delta=0.02,
        )
        self.assertEqual(ev_c.bus, "rel_piano_bus")
        self.assertAlmostEqual(ev_c.release_sample_gain, ev_a.release_sample_gain * 0.9, places=5)
        pcm_ctx = _render_pcm()
        self.assertGreater(float(np.max(np.abs(pcm_ctx))), 0.05)

    def test_release_samples_measured_level_and_edge_cases(self):
        """Tests looped sustain invariance (1s vs 7s), one-shot decay, rate/start/xfade/silent edge cases, and 3 contexts."""
        import math

        session = get_session()
        sr = 44100

        def _write_wav(path: str, arr: np.ndarray) -> None:
            pcm = np.round(np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            self._make_raw_wav(path, 1, 1, sr, 16, pcm)

        # Short release burst
        t_rel = np.arange(int(0.10 * sr), dtype=np.float64) / sr
        rel_arr = 0.6 * np.sin(2.0 * np.pi * 880.0 * t_rel)

        # 1. Looped sustain (choir/organ): 0.25s swell-in + 1.75s steady sustain
        choir_dir = os.path.join(self.tmp.name, "choir_rel")
        os.makedirs(choir_dir, exist_ok=True)
        t_choir = np.arange(int(2.0 * sr), dtype=np.float64) / sr
        swell = np.minimum(1.0, t_choir / 0.25)
        choir_arr = 0.5 * swell * np.sin(2.0 * np.pi * 261.63 * t_choir)
        _write_wav(os.path.join(choir_dir, "C4.wav"), choir_arr)
        _write_wav(os.path.join(choir_dir, "C4_rel.wav"), rel_arr)

        # 1a. Auto-detected loop: 1.0s vs 7.0s hold must be within +/-0.5 dB (independent of hold length)
        session.reset()
        use_bpm(60)
        sample_instrument(choir_dir, "C4", amp=0.6, loop=True, sustain=1.0, release=0.1, release_amp=0.5)
        sample_instrument(choir_dir, "C4", amp=0.6, loop=True, sustain=7.0, release=0.1, release_amp=0.5)
        ev_1s, ev_7s = session.backend.sample_events
        self.assertGreater(ev_1s.release_sample_gain, 0.25)
        diff_db = abs(20.0 * math.log10(ev_7s.release_sample_gain / ev_1s.release_sample_gain))
        self.assertLess(diff_db, 0.5)
        # Must not amplify above rel_amp * amp (even with soft onset swell)
        self.assertLessEqual(ev_7s.release_sample_gain, 0.5 * 0.6 + 1e-9)

        # 1b. Explicit loop_start/loop_end on a sample whose loop body is -6 dB quieter than onset
        choir_step_dir = os.path.join(self.tmp.name, "choir_step_rel")
        os.makedirs(choir_step_dir, exist_ok=True)
        step_env = np.where(t_choir < 0.4, 1.0, 0.5)  # onset = 1.0, body [0.4, 2.0] = 0.5 (-6 dB)
        _write_wav(os.path.join(choir_step_dir, "C4.wav"), 0.5 * step_env * np.sin(2.0 * np.pi * 261.63 * t_choir))
        _write_wav(os.path.join(choir_step_dir, "C4_rel.wav"), rel_arr)

        session.reset()
        use_bpm(60)
        sample_instrument(
            choir_step_dir, "C4", amp=0.8, loop=True, loop_start=0.5, loop_end=1.5,
            sustain=1.0, release=0.1, release_amp=0.5,
        )
        sample_instrument(
            choir_step_dir, "C4", amp=0.8, loop=True, loop_start=0.5, loop_end=1.5,
            sustain=7.0, release=0.1, release_amp=0.5,
        )
        ev_exp_1s, ev_exp_7s = session.backend.sample_events
        self.assertAlmostEqual(ev_exp_1s.release_sample_gain, ev_exp_7s.release_sample_gain, places=6)
        # Tracks the -6 dB (0.5x) loop body relative to onset
        self.assertAlmostEqual(ev_exp_1s.release_sample_gain, 0.5 * 0.8 * 0.5, delta=0.015)

        # 1c. Looped sustain across all 3 contexts: start, mid-piece tempo_map, bus(fx=...)
        session.reset()
        use_bpm(120)
        sample_instrument(choir_dir, "C4", amp=0.6, loop=True, sustain=2.0, release=0.1, release_amp=0.5)
        sleep(2.0)
        with tempo_map([(2.0, 40), (6.0, 40)]):
            sample_instrument(choir_dir, "C4", amp=0.6, loop=True, sustain=2.0, release=0.1, release_amp=0.5)
            sleep(2.0)
        with bus("choir_bus", fx=fx("reverb", mix=0.1), amp=0.8):
            sample_instrument(choir_dir, "C4", amp=0.6, loop=True, sustain=2.0, release=0.1, release_amp=0.5)
        ev_c1, ev_c2, ev_c3 = session.backend.sample_events
        self.assertAlmostEqual(ev_c1.sustain, 1.0, places=4)
        self.assertAlmostEqual(ev_c2.sustain, 3.0, places=4)
        self.assertLess(abs(20.0 * math.log10(ev_c2.release_sample_gain / ev_c1.release_sample_gain)), 0.5)
        self.assertAlmostEqual(ev_c3.release_sample_gain, ev_c1.release_sample_gain * 0.8, places=5)

        # 2. One-shot edge cases: very short hold, hold past sample end, rate != 1.0, start offset
        decay_dir = os.path.join(self.tmp.name, "decay_edge_rel")
        os.makedirs(decay_dir, exist_ok=True)
        t_dec = np.arange(int(2.0 * sr), dtype=np.float64) / sr
        dec_env = 10.0 ** (-6.0 * t_dec / 20.0)
        _write_wav(os.path.join(decay_dir, "C4.wav"), 0.5 * dec_env * np.sin(2.0 * np.pi * 261.63 * t_dec))
        _write_wav(os.path.join(decay_dir, "C4_rel.wav"), rel_arr)

        # 2a. Very short hold (sustain=0.0): ratio == 1.0
        session.reset()
        use_bpm(60)
        sample_instrument(decay_dir, "C4", amp=0.8, loop=False, sustain=0.0, release=0.1, release_amp=0.5)
        ev_zero = session.backend.sample_events[0]
        self.assertAlmostEqual(ev_zero.release_sample_gain, 0.5 * 0.8, places=5)

        # 2b. Hold past sample end (2.5s > 2.0s sample): release gain == 0.0
        session.reset()
        use_bpm(60)
        sample_instrument(decay_dir, "C4", amp=0.8, loop=False, sustain=2.5, release=0.1, release_amp=0.5)
        ev_past = session.backend.sample_events[0]
        self.assertAlmostEqual(ev_past.release_sample_gain, 0.0, places=6)

        # 2c. rate != 1.0 (playing C5 from C4 root -> rate=2.0): hold=0.5s reads 1.0s into source buffer (-6 dB vs -3 dB)
        session.reset()
        use_bpm(60)
        sample_instrument(decay_dir, "C4", amp=0.8, loop=False, sustain=0.5, release=0.1, release_amp=0.5)
        sample_instrument(decay_dir, "C5", amp=0.8, loop=False, sustain=0.5, release=0.1, release_amp=0.5)
        ev_r1, ev_r2 = session.backend.sample_events
        self.assertAlmostEqual(ev_r2.release_sample_gain / ev_r1.release_sample_gain, 10.0 ** (-3.0 / 20.0), delta=0.02)

        # 2d. start=0.5 offset (slice is [1.0s, 2.0s] of 2.0s file): onset is at 1.0s, hold=0.5s is at 1.5s (-3 dB from slice onset)
        session.reset()
        use_bpm(60)
        sample_instrument(decay_dir, "C4", amp=0.8, loop=False, start=0.5, sustain=0.5, release=0.1, release_amp=0.5)
        ev_start = session.backend.sample_events[0]
        self.assertAlmostEqual(ev_start.release_sample_gain, ev_r1.release_sample_gain, delta=0.015)

        # 3. Multi-region velocity crossfade: blend of fast-decaying pp layer (-12 dB/s) and steady ff layer (0 dB/s)
        xfade_dir = os.path.join(self.tmp.name, "xfade_rel")
        os.makedirs(xfade_dir, exist_ok=True)
        pp_env = 10.0 ** (-12.0 * t_dec / 20.0)
        _write_wav(os.path.join(xfade_dir, "C4_pp.wav"), 0.5 * pp_env * np.sin(2.0 * np.pi * 261.63 * t_dec))
        _write_wav(os.path.join(xfade_dir, "C4_ff.wav"), 0.5 * np.sin(2.0 * np.pi * 261.63 * t_dec))
        _write_wav(os.path.join(xfade_dir, "C4_rel.wav"), rel_arr)

        session.reset()
        use_bpm(60)
        sample_instrument(xfade_dir, "C4", velocity="pp", amp=0.8, loop=False, sustain=1.0, release=0.1, release_amp=0.5)
        sample_instrument(xfade_dir, "C4", velocity=0.5, amp=0.8, loop=False, sustain=1.0, release=0.1, release_amp=0.5)
        sample_instrument(xfade_dir, "C4", velocity="ff", amp=0.8, loop=False, sustain=1.0, release=0.1, release_amp=0.5)
        ev_pp, ev_mid, ev_ff = session.backend.sample_events
        self.assertLess(ev_pp.release_sample_gain, ev_mid.release_sample_gain)
        self.assertLess(ev_mid.release_sample_gain, ev_ff.release_sample_gain)

        # 4. Silent sample & silent-onset sample: no ZeroDivisionError, NaN, or Inf
        silent_dir = os.path.join(self.tmp.name, "silent_rel")
        os.makedirs(silent_dir, exist_ok=True)
        _write_wav(os.path.join(silent_dir, "C4.wav"), np.zeros(int(1.0 * sr), dtype=np.float64))
        _write_wav(os.path.join(silent_dir, "C4_rel.wav"), rel_arr)

        leadin_dir = os.path.join(self.tmp.name, "leadin_rel")
        os.makedirs(leadin_dir, exist_ok=True)
        leadin_arr = np.zeros(int(1.5 * sr), dtype=np.float64)
        t_tail = np.arange(int(1.0 * sr), dtype=np.float64) / sr
        leadin_arr[int(0.5 * sr) :] = 0.5 * np.sin(2.0 * np.pi * 261.63 * t_tail)
        _write_wav(os.path.join(leadin_dir, "C4.wav"), leadin_arr)
        _write_wav(os.path.join(leadin_dir, "C4_rel.wav"), rel_arr)

        session.reset()
        use_bpm(60)
        sample_instrument(silent_dir, "C4", amp=0.8, loop=False, sustain=0.5, release=0.1, release_amp=0.5)
        sample_instrument(leadin_dir, "C4", amp=0.8, loop=False, sustain=0.8, release=0.1, release_amp=0.5)
        ev_sil, ev_lead = session.backend.sample_events
        self.assertEqual(ev_sil.release_sample_gain, 0.0)
        self.assertTrue(math.isfinite(ev_lead.release_sample_gain))
        self.assertAlmostEqual(ev_lead.release_sample_gain, 0.5 * 0.8, delta=0.02)

    def test_release_samples_monochord_inspect(self):
        """Tests that `monochord inspect` lists release samples in JSON and Markdown output."""
        from monochord.project import Project

        proj_dir = os.path.join(self.tmp.name, "inspect_rel_proj")
        piano_dir = os.path.join(proj_dir, "samples", "grand_piano")
        os.makedirs(piano_dir, exist_ok=True)
        sr = 44100
        pcm = (np.sin(np.linspace(0, 50.0, 4410)) * 12000.0).astype(np.int16).tobytes()
        for fname in ("A0.wav", "C4.wav", "C8.wav", "rel1.wav", "rel40.wav", "rel88.wav"):
            self._make_raw_wav(os.path.join(piano_dir, fname), 1, 1, sr, 16, pcm)

        proj = Project(proj_dir)
        data = proj.inspect(analyze_audio=True)
        self.assertEqual(len(data["instruments"]), 1)
        self.assertEqual(len(data["audio"]), 0)  # release samples are grouped into the instrument, not loose audio
        inst = data["instruments"][0]
        self.assertEqual(inst["sample_count"], 3)
        self.assertEqual(inst["release_sample_count"], 3)
        self.assertEqual(inst["release_note_range"], [21, 108])
        self.assertEqual(inst["release_note_range_names"], ["A0 (21)", "C8 (108)"])
        self.assertEqual([r["file"] for r in inst["release_regions"]], ["rel1.wav", "rel40.wav", "rel88.wav"])

        md = proj.to_markdown(data)
        self.assertIn("release samples**: 3 (A0 (21) - C8 (108))", md)
        self.assertIn("`rel1.wav` (A0)", md)
        self.assertIn("`rel40.wav` (C4)", md)

    def test_sample_files_report_includes_active_xfade_and_release_samples(self):
        """Tests that `sample_files` includes active crossfade and release WAVs and omits inactive ones."""
        from monochord.check import check_script

        inst_dir = os.path.join(self.tmp.name, "piano_manifest")
        os.makedirs(inst_dir, exist_ok=True)
        sr = 44100
        pcm = (np.sin(np.linspace(0, 50.0, 4410)) * 10000.0).astype(np.int16).tobytes()
        for fname in ("C4_p.wav", "C4_mf.wav", "C4_rel.wav"):
            self._make_raw_wav(os.path.join(inst_dir, fname), 1, 1, sr, 16, pcm)

        script_path = os.path.join(self.tmp.name, "manifest_cases.py")
        out_a = os.path.join(self.tmp.name, "active.wav")
        out_b = os.path.join(self.tmp.name, "inactive_amp.wav")
        out_c = os.path.join(self.tmp.name, "inactive_oneshot.wav")
        with open(script_path, "w") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track({out_a!r}, play_after=False):\n"
                "    use_bpm(120)\n"
                f"    sample_instrument({inst_dir!r}, 'C4', velocity=0.46, loop=False, sustain=0.1, release=0.05, release_amp=0.2)\n"
                "    sleep(0.2)\n"
                f"with run_track({out_b!r}, play_after=False):\n"
                "    use_bpm(120)\n"
                f"    sample_instrument({inst_dir!r}, 'C4', velocity='mf', loop=False, sustain=0.1, release=0.05, release_amp=0.0)\n"
                "    sleep(0.2)\n"
                f"with run_track({out_c!r}, play_after=False):\n"
                "    use_bpm(120)\n"
                f"    sample_instrument({inst_dir!r}, 'C4', velocity='mf', loop=False, release_amp=0.2)\n"
                "    sleep(0.2)\n"
            )
        chk = check_script(script_path)
        self.assertTrue(chk["ok"], chk)
        self.assertEqual(chk["tracks"][0]["sample_files"], ["C4_mf.wav", "C4_p.wav", "C4_rel.wav"])
        self.assertEqual(chk["tracks"][1]["sample_files"], ["C4_mf.wav"])
        self.assertEqual(chk["tracks"][2]["sample_files"], ["C4_mf.wav"])

    def test_inspect_velocity_layers_rms_spread(self):
        """Quickfix 13: inspect gates wide_rms_spread on within-layer spread for multi-layer instruments."""
        from monochord.project import Project

        sr = 44100
        n_frames = int(0.25 * sr)
        t = np.arange(n_frames, dtype=np.float64) / sr

        def _write_tone(path: str, amp_peak: float, freq: float = 261.63) -> None:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            pcm = np.round(amp_peak * np.sin(2.0 * np.pi * freq * t) * 32767.0).astype("<i2")
            self._make_raw_wav(path, 1, 1, sr, 16, pcm.tobytes())

        # 1. 4-velocity-layer instrument (pp, p, mf, ff) with > 20 dB pooled spread across layers
        #    but <= 12 dB spread within each individual velocity layer -> NO wide_rms_spread warning
        multi_ok_dir = os.path.join(self.tmp.name, "piano_4layer_ok")
        layer_peaks = {
            "pp": (0.04, 0.05),   # ~-30.9 to -29.0 dB (1.9 dB spread)
            "p": (0.12, 0.14),    # ~-21.4 to -20.1 dB (1.3 dB spread)
            "mf": (0.28, 0.32),   # ~-14.0 to -12.9 dB (1.1 dB spread)
            "ff": (0.55, 0.65),   # ~-8.2 to -6.7 dB (1.5 dB spread)
        }
        for lbl, (pk_c4, pk_g4) in layer_peaks.items():
            _write_tone(os.path.join(multi_ok_dir, f"C4_{lbl}.wav"), pk_c4, 261.63)
            _write_tone(os.path.join(multi_ok_dir, f"G4_{lbl}.wav"), pk_g4, 392.00)

        sum_ok = get_sample_instrument(multi_ok_dir).inspect_summary()
        self.assertEqual(list(sum_ok["layer_rms_db"].keys()), ["pp", "p", "mf", "ff"])
        self.assertGreater(sum_ok["rms_spread_db"], 20.0)
        for lbl, st in sum_ok["layer_rms_db"].items():
            self.assertLessEqual(st["spread_db"], 12.0, f"layer {lbl} spread should be <= 12 dB")
        self.assertFalse(sum_ok["wide_rms_spread"])
        self.assertEqual(sum_ok["warnings"], [])
        md_ok = Project(multi_ok_dir).to_markdown()
        self.assertNotIn("normalize=True", md_ok)

        # 2. Multi-velocity-layer instrument where one specific layer ('mf') has within-layer spread > 12 dB
        multi_outlier_dir = os.path.join(self.tmp.name, "piano_layer_outlier")
        _write_tone(os.path.join(multi_outlier_dir, "C4_p.wav"), 0.10, 261.63)
        _write_tone(os.path.join(multi_outlier_dir, "G4_p.wav"), 0.12, 392.00)
        # 'mf' has a > 18 dB jump between C4_mf (0.04) and G4_mf (0.35)
        _write_tone(os.path.join(multi_outlier_dir, "C4_mf.wav"), 0.04, 261.63)
        _write_tone(os.path.join(multi_outlier_dir, "G4_mf.wav"), 0.35, 392.00)
        _write_tone(os.path.join(multi_outlier_dir, "C4_ff.wav"), 0.60, 261.63)
        _write_tone(os.path.join(multi_outlier_dir, "G4_ff.wav"), 0.65, 392.00)

        sum_outlier = get_sample_instrument(multi_outlier_dir).inspect_summary()
        self.assertTrue(sum_outlier["wide_rms_spread"])
        self.assertGreater(sum_outlier["layer_rms_db"]["mf"]["spread_db"], 12.0)
        self.assertEqual(len(sum_outlier["warnings"]), 1, sum_outlier["warnings"])
        self.assertIn("'mf'", sum_outlier["warnings"][0])
        self.assertIn("trim", sum_outlier["warnings"][0])
        self.assertNotIn("normalize=True", sum_outlier["warnings"][0])

        # 3. Multi-velocity-layer instrument with inverted velocity layers ('p' mean_db > 'ff' mean_db)
        multi_inv_dir = os.path.join(self.tmp.name, "piano_inverted_layers")
        _write_tone(os.path.join(multi_inv_dir, "C4_p.wav"), 0.60, 261.63)
        _write_tone(os.path.join(multi_inv_dir, "G4_p.wav"), 0.65, 392.00)
        _write_tone(os.path.join(multi_inv_dir, "C4_ff.wav"), 0.10, 261.63)
        _write_tone(os.path.join(multi_inv_dir, "G4_ff.wav"), 0.12, 392.00)

        sum_inv = get_sample_instrument(multi_inv_dir).inspect_summary()
        self.assertFalse(sum_inv["wide_rms_spread"])
        self.assertGreater(
            sum_inv["layer_rms_db"]["p"]["mean_db"],
            sum_inv["layer_rms_db"]["ff"]["mean_db"],
        )
        self.assertEqual(len(sum_inv["warnings"]), 1, sum_inv["warnings"])
        self.assertIn("inverted velocity layers", sum_inv["warnings"][0])
        self.assertIn("'p'", sum_inv["warnings"][0])
        self.assertIn("'ff'", sum_inv["warnings"][0])

        # 4. Single-layer instrument with > 12 dB spread across notes -> still warns with normalize=True
        single_wide_dir = os.path.join(self.tmp.name, "bells_single_wide")
        _write_tone(os.path.join(single_wide_dir, "C4.wav"), 0.04, 261.63)
        _write_tone(os.path.join(single_wide_dir, "G4.wav"), 0.60, 392.00)

        sum_single = get_sample_instrument(single_wide_dir).inspect_summary()
        self.assertEqual(len(sum_single["layer_rms_db"]), 1)
        self.assertGreater(sum_single["rms_spread_db"], 12.0)
        self.assertTrue(sum_single["wide_rms_spread"])
        self.assertEqual(len(sum_single["warnings"]), 1, sum_single["warnings"])
        self.assertIn("normalize=True", sum_single["warnings"][0])

    def test_sample_loop_custom_slice_sustains_across_full_gate(self):
        import wave
        from monochord.dsl.api import run_track, sample, sleep, use_bpm

        sr = 44100
        # 1.0s steady 220 Hz tone; slice [0.10, 0.45] is 0.35s, shorter than whole-file loop end (~0.85s)
        tone_wav = os.path.join(self.tmp.name, "steady_1s.wav")
        t_arr = np.arange(sr, dtype=np.float64) / float(sr)
        pcm = np.round(0.5 * np.sin(2.0 * np.pi * 220.0 * t_arr) * 32767.0).astype("<i2").tobytes()
        with wave.open(tone_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm)

        with run_track(output_wav=None, play_after=False) as sess:
            use_bpm(60)
            sample(tone_wav, start=0.10, finish=0.45, loop=True, attack=0.02, sustain=1.4, release=0.1, amp=0.5)
            sleep(1.6)

        arr = np.frombuffer(sess.backend.render_pcm(), dtype="<i2").reshape(-1, 2).astype(np.float64) / 32768.0
        # Tail window at 1.0s..1.35s (well past the 0.35s raw slice length) must still be actively looping
        tail_seg = arr[int(1.0 * sr) : int(1.35 * sr), 0]
        tail_rms = float(np.sqrt(np.mean(tail_seg * tail_seg)))
        self.assertGreater(tail_rms, 0.05)

    def test_long_and_medium_sustained_samples_pick_steady_multi_second_loops(self):
        import math
        from monochord.core.samples import SampleBuffer
        from monochord.backend.base import SampleEvent
        from monochord.backend.native.engine import _SampleVoice
        from monochord.dsl.time import tempo_map
        from monochord import bus

        sr = 44100

        def _make_modulated_sustain(dur_s, ri_s, ro_s, mod_hz, mod_depth, freq=220.0):
            n = int(round(dur_s * sr))
            t = np.arange(n, dtype=np.float64) / sr
            env = np.ones(n, dtype=np.float64)
            ri = int(round(ri_s * sr))
            ro = int(round(ro_s * sr))
            if ri > 0:
                env[:ri] = np.linspace(0.0, 1.0, ri)
            if mod_depth > 0.0 and mod_hz > 0.0:
                env[ri : n - ro] = 1.0 + mod_depth * np.sin(2.0 * math.pi * mod_hz * t[ri : n - ro])
            if ro > 0:
                env[n - ro :] = np.linspace(env[n - ro - 1], 0.0, ro)
            return 0.5 * env * np.sin(2.0 * math.pi * freq * t)

        # 1. Exact repro: 10s sample with 0.5s ramp-in, 8.0s breathing sustain (0.4Hz ±8%), 1.5s ramp-out
        sig_repro = _make_modulated_sustain(10.0, 0.5, 1.5, 0.4, 0.08, freq=220.0)
        buf_repro = SampleBuffer("long_sustain_10s.wav", sr, 1, len(sig_repro), sig_repro, sig_repro)
        m_repro = buf_repro.get_loop_metrics()
        self.assertTrue(m_repro["loop_steady"], m_repro)
        self.assertGreaterEqual(m_repro["loop_duration_s"], 1.0, m_repro)
        self.assertLessEqual(m_repro["loop_drop_db"], 6.0, m_repro)
        self.assertLessEqual(m_repro["loop_excursion_db"], 6.0, m_repro)

        # Determinism: fresh SampleBuffer produces identical loop info and metrics
        buf_repro_2 = SampleBuffer("long_sustain_10s.wav", sr, 1, len(sig_repro), sig_repro, sig_repro)
        self.assertEqual(buf_repro.get_loop_info(), buf_repro_2.get_loop_info())
        self.assertEqual(m_repro, buf_repro_2.get_loop_metrics())

        # Write WAV into a sample instrument dir and verify NO short-loop/pumping warning when looped
        # across (a) piece start, (b) mid-piece tempo_map, and (c) bus(fx=...)
        long_dir = os.path.join(self.tmp.name, "long_sustain_inst")
        os.makedirs(long_dir, exist_ok=True)
        c4_long_wav = os.path.join(long_dir, "C4.wav")
        pcm_repro = np.clip(np.round(sig_repro * 32767.0), -32768, 32767).astype("<i2")
        self._make_raw_wav(c4_long_wav, 1, 1, sr, 16, pcm_repro.tobytes())

        session = get_session()
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        # (a) Piece start: hold 14s (> 3x repeats if loop were <0.5s, and wraps past loop_end)
        sample_instrument(long_dir, "C4", sustain=14.0, release=0.5, loop=True)
        sleep(2.0)
        # (b) Mid-piece tempo_map (slower tempo stretches beat sustain into multi-second hold)
        with tempo_map([(0.0, 60), (4.0, 30)]):
            sample_instrument(long_dir, "C4", sustain=8.0, release=0.5, loop=True)
            sleep(4.0)
        # (c) Inside bus(fx=...)
        with bus("strings", fx=fx("lpf", cutoff=6000)):
            sample_instrument(long_dir, "C4", sustain=14.0, release=0.5, loop=True)
            sample(c4_long_wav, sustain=14.0, release=0.5, loop=True)

        loop_warnings = [w for w in session.warnings if "loop=True repeats sample" in w]
        self.assertEqual(loop_warnings, [], session.warnings)

        # 2. Multi-second sustained samples with gentle vibrato/tremolo/breathing (5-12s, 0.3-1.0 Hz)
        for label, args in (
            ("sust_5s_0.3hz", (5.0, 0.3, 0.7, 0.3, 0.10, 261.63)),
            ("sust_6s_0.6hz", (6.0, 0.4, 0.8, 0.6, 0.12, 293.66)),
            ("sust_12s_1.0hz", (12.0, 0.8, 2.0, 1.0, 0.09, 329.63)),
        ):
            sig = _make_modulated_sustain(*args)
            buf = SampleBuffer(f"{label}.wav", sr, 1, len(sig), sig, sig)
            m = buf.get_loop_metrics()
            self.assertTrue(m["loop_steady"], (label, m))
            self.assertGreaterEqual(m["loop_duration_s"], 1.0, (label, m))

        # 3. Medium sustained samples (~1.5-2.0s total with ~1.0s sustain) pick >= 0.50s steady loop
        for label, args in (
            ("med_1.5s_0.8hz", (1.5, 0.2, 0.3, 0.8, 0.06, 220.0)),
            ("med_2.0s_0.5hz", (2.0, 0.3, 0.5, 0.5, 0.08, 220.0)),
            ("med_2.0s_1.0hz", (2.0, 0.3, 0.5, 1.0, 0.08, 220.0)),
        ):
            sig = _make_modulated_sustain(*args)
            buf = SampleBuffer(f"{label}.wav", sr, 1, len(sig), sig, sig)
            m = buf.get_loop_metrics()
            self.assertTrue(m["loop_steady"], (label, m))
            self.assertGreaterEqual(m["loop_duration_s"], 0.50, (label, m))

        # 4. Short samples (0.6s) and decaying plucked one-shots (0.8s) preserve short/unsteady fallback & warn
        sig_short = _make_modulated_sustain(0.60, 0.02, 0.02, 0.0, 0.0, freq=440.0)
        buf_short = SampleBuffer("short_0.6s.wav", sr, 1, len(sig_short), sig_short, sig_short)
        m_short = buf_short.get_loop_metrics()
        self.assertIsNotNone(buf_short.get_loop_info())
        self.assertLess(m_short["loop_duration_s"], 0.50, m_short)
        self.assertFalse(m_short["loop_steady"], m_short)

        n_pluck = int(0.80 * sr)
        t_pluck = np.arange(n_pluck, dtype=np.float64) / sr
        sig_pluck = 0.8 * np.minimum(1.0, t_pluck / 0.005) * np.exp(-t_pluck / 0.18) * np.sin(2.0 * math.pi * 330.0 * t_pluck)
        buf_pluck = SampleBuffer("pluck_0.8s.wav", sr, 1, n_pluck, sig_pluck, sig_pluck)
        m_pluck = buf_pluck.get_loop_metrics()
        self.assertFalse(m_pluck["loop_steady"], m_pluck)
        self.assertGreater(m_pluck["loop_drop_db"], 6.0, m_pluck)

        pluck_dir = os.path.join(self.tmp.name, "pluck_inst")
        os.makedirs(pluck_dir, exist_ok=True)
        pcm_pluck = np.clip(np.round(sig_pluck * 32767.0), -32768, 32767).astype("<i2")
        self._make_raw_wav(os.path.join(pluck_dir, "C4.wav"), 1, 1, sr, 16, pcm_pluck.tobytes())
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(pluck_dir, "C4", sustain=4.0, release=0.1, loop=True)
        pluck_warnings = [w for w in session.warnings if "loop=True repeats sample" in w]
        self.assertEqual(len(pluck_warnings), 1, session.warnings)

        # 5. Audio smoothness & determinism across loop wrap on a multi-second modulated sample
        sig_smooth = _make_modulated_sustain(4.0, 0.3, 0.5, 0.5, 0.08, freq=220.0)
        wav_smooth = os.path.join(self.tmp.name, "smooth_4s.wav")
        pcm_smooth = np.clip(np.round(sig_smooth * 32767.0), -32768, 32767).astype("<i2")
        self._make_raw_wav(wav_smooth, 1, 1, sr, 16, pcm_smooth.tobytes())

        ev_smooth = SampleEvent(
            sample_path=wav_smooth,
            start_time=0.0,
            amp=0.8,
            pan=0.0,
            sustain=6.5,
            release=0.2,
            duration=6.7,
            loop=True,
        )
        total_frames = int(6.7 * sr)
        out_l1 = np.zeros(total_frames, dtype=np.float64)
        out_r1 = np.zeros(total_frames, dtype=np.float64)
        _SampleVoice(ev_smooth, 0, sr).mix_into(out_l1, out_r1, 0)

        # Determinism: second render is byte-identical
        out_l2 = np.zeros(total_frames, dtype=np.float64)
        out_r2 = np.zeros(total_frames, dtype=np.float64)
        _SampleVoice(ev_smooth, 0, sr).mix_into(out_l2, out_r2, 0)
        self.assertTrue(np.array_equal(out_l1, out_l2))

        # Check 50ms block RMS across the looped sustain body (after attack, covering loop wrap)
        loop_body = out_l1[int(0.8 * sr) : int(6.2 * sr)]
        blk = int(0.05 * sr)
        n_blks = len(loop_body) // blk
        blk_rms = np.sqrt(np.mean(loop_body[: n_blks * blk].reshape(n_blks, blk) ** 2, axis=1))
        self.assertGreater(float(np.min(blk_rms)), 0.05)
        mod_db = 20.0 * math.log10(float(np.max(blk_rms)) / max(float(np.min(blk_rms)), 1e-9))
        # Natural ±8% modulation is ~1.4 dB; no harsh pumping/drop at loop boundary (< 2.5 dB total)
        self.assertLess(mod_db, 2.5)
        # Adjacent 50ms blocks never jump abruptly at loop wrap (< 0.8 dB step)
        adj_db = np.abs(20.0 * np.log10(np.maximum(blk_rms[1:], 1e-9) / np.maximum(blk_rms[:-1], 1e-9)))
        self.assertLess(float(np.max(adj_db)), 0.8)

    def _write_sine_wav(self, path: str, freq: float = 440.0, duration: float = 1.0, sr: int = 44100) -> None:
        n = int(round(duration * sr))
        t = np.arange(n, dtype=np.float64) / float(sr)
        sig = 0.5 * np.sin(2.0 * np.pi * freq * t)
        pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype("<i2")
        self._make_raw_wav(path, 1, 1, sr, 16, pcm.tobytes())

    def test_explicit_loop_bounds_validation_check_and_render(self):
        from monochord.check import check_script
        from monochord.core.samples import validate_sample_loop_bounds

        sr = 44100
        wav_1s = os.path.join(self.tmp.name, "val_1s.wav")
        self._write_sine_wav(wav_1s, freq=220.0, duration=1.0, sr=sr)

        # Multi-layer instrument with different layer durations (C4_p = 0.8s, C4_f = 1.5s)
        ml_dir = os.path.join(self.tmp.name, "val_ml_inst")
        os.makedirs(ml_dir, exist_ok=True)
        self._write_sine_wav(os.path.join(ml_dir, "C4_p.wav"), freq=261.63, duration=0.8, sr=sr)
        self._write_sine_wav(os.path.join(ml_dir, "C4_f.wav"), freq=261.63, duration=1.5, sr=sr)

        session = get_session()
        session.reset()
        use_bpm(60)

        # 1. Invalid types / non-finite / negative values
        for bad in (True, False, "0.2", b"0.2", float("nan"), float("inf"), float("-inf"), -0.01):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    sample(wav_1s, loop=True, loop_start=bad, sustain=1.0)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    sample(wav_1s, loop=True, loop_end=bad, sustain=1.0)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    sample_instrument(ml_dir, "C4", loop_start=bad, sustain=1.0)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    sample_instrument(ml_dir, "C4", loop_end=bad, sustain=1.0)  # type: ignore[arg-type]

        # 2. loop=False conflict on sample() (default & explicit) and sample_instrument() (including rest)
        with self.assertRaises(ValueError):
            sample(wav_1s, loop_start=0.2, loop_end=0.8, sustain=1.5)
        with self.assertRaises(ValueError):
            sample(wav_1s, loop=False, loop_start=0.2, loop_end=0.8, sustain=1.5)
        with self.assertRaises(ValueError):
            sample_instrument(ml_dir, "C4", loop=False, loop_start=0.2, loop_end=0.6, sustain=1.5)
        with self.assertRaises(ValueError):
            sample_instrument(ml_dir, None, loop=False, loop_start=0.2)
        with self.assertRaises(ValueError):
            sample_instrument(ml_dir, None, loop_end=0.0)
        with self.assertRaises(ValueError):
            sample_instrument(ml_dir, "r", loop_end=0.0)
        with self.assertRaises(ValueError):
            SampleEvent(wav_1s, 0.0, loop=False, loop_start=0.2, loop_end=0.8)
        with self.assertRaises(ValueError):
            SampleEvent(wav_1s, 0.0, loop=True, loop_end=0.0)
        with self.assertRaises(ValueError):
            session.backend.trigger_sample(wav_1s, 0.0, loop=False, loop_start=0.2, loop_end=0.8)

        # 3. Inverted, equal, out-of-duration, single-bound at boundary, and sub-2-frame windows
        for kw in (
            {"loop_start": 0.6, "loop_end": 0.3},
            {"loop_start": 0.5, "loop_end": 0.5},
            {"loop_start": 1.2, "loop_end": 1.5},
            {"loop_start": 0.2, "loop_end": 1.05},
            {"loop_start": 1.0},
            {"loop_end": 0.0},
            {"loop_start": 0.5, "loop_end": 0.5 + 1.0 / sr},
        ):
            with self.subTest(kw=kw):
                with self.assertRaises(ValueError):
                    sample(wav_1s, loop=True, sustain=1.5, **kw)
                with self.assertRaises(ValueError):
                    session.backend.trigger_sample(wav_1s, 0.0, loop=True, sustain=1.5, **kw)

        # Minimum valid 2-frame window succeeds
        buf_1s = get_sample(wav_1s)
        ls_f, le_f = validate_sample_loop_bounds(buf_1s, 0.5, 0.5 + 2.0 / sr)
        self.assertEqual(le_f - ls_f, 2)

        # 4. Outside [start, finish] slice and [slice, num_slices] slice, and reverse playback
        for kw in (
            {"start": 0.2, "finish": 0.8, "loop_start": 0.1, "loop_end": 0.6},
            {"start": 0.2, "finish": 0.8, "loop_start": 0.3, "loop_end": 0.9},
            {"start": 0.2, "finish": 0.8, "loop_start": 0.8},
            {"start": 0.2, "finish": 0.8, "loop_end": 0.2},
            {"num_slices": 4, "slice": 1, "loop_start": 0.1, "loop_end": 0.4},
            {"num_slices": 4, "slice": 1, "loop_start": 0.3, "loop_end": 0.6},
            {"start": 0.8, "finish": 0.2, "loop_start": 0.3, "loop_end": 0.6},
            {"rate": -1.0, "loop_start": 0.2, "loop_end": 0.6},
        ):
            with self.subTest(slice_kw=kw):
                with self.assertRaises(ValueError):
                    sample(wav_1s, loop=True, sustain=1.5, **kw)

        # Valid inside slice & callable bounds succeed
        sample(wav_1s, loop=True, start=0.2, finish=0.8, loop_start=lambda b: 0.3, loop_end=lambda b: 0.7, sustain=1.5)
        ev_ok = session.backend.sample_events[-1]
        self.assertTrue(ev_ok.loop)
        self.assertAlmostEqual(ev_ok.loop_start, 0.3, places=6)
        self.assertAlmostEqual(ev_ok.loop_end, 0.7, places=6)

        # 5. Multi-layer velocity crossfade validates EVERY selected layer
        # velocity=0.5 blends C4_p (0.8s) and C4_f (1.5s): loop_end=1.2 exceeds C4_p!
        with self.assertRaises(ValueError) as ctx_ml:
            sample_instrument(ml_dir, "C4", velocity=0.5, loop_start=0.2, loop_end=1.2, sustain=2.0)
        self.assertIn("C4_p.wav", str(ctx_ml.exception))
        # loop_end=0.7 is valid for both layers
        sample_instrument(ml_dir, "C4", velocity=0.5, loop_start=0.2, loop_end=0.7, sustain=2.0)
        ev_ml = session.backend.sample_events[-1]
        self.assertTrue(ev_ml.loop)
        self.assertIsNotNone(ev_ml.xfade_sample_path)
        self.assertAlmostEqual(ev_ml.loop_start, 0.2, places=6)
        self.assertAlmostEqual(ev_ml.loop_end, 0.7, places=6)

        # 6. `monochord check` catches invalid bounds loudly and accepts valid bounds
        bad_script = os.path.join(self.tmp.name, "bad_loop_bounds.py")
        with open(bad_script, "w", encoding="utf-8") as fh:
            fh.write(
                "from monochord import *\n"
                "with run_track(output_wav=None, play_after=False):\n"
                "    use_bpm(60)\n"
                f"    sample({wav_1s!r}, loop=True, loop_start=0.8, loop_end=0.2, sustain=1.5)\n"
            )
        rep_bad = check_script(bad_script)
        self.assertFalse(rep_bad["ok"])
        self.assertEqual(rep_bad["errors"][0]["type"], "ValueError")
        self.assertIn("loop_start", rep_bad["errors"][0]["message"])

        good_script = os.path.join(self.tmp.name, "good_loop_bounds.py")
        with open(good_script, "w", encoding="utf-8") as fh:
            fh.write(
                "from monochord import *\n"
                "with run_track(output_wav=None, play_after=False):\n"
                "    use_bpm(60)\n"
                f"    sample({wav_1s!r}, loop=True, loop_start=0.2, loop_end=0.8, sustain=1.5, release=0.1)\n"
                "    sleep(1.6)\n"
            )
        rep_good = check_script(good_script)
        self.assertTrue(rep_good["ok"], rep_good)

    def test_explicit_loop_window_audio_overrides_auto_loop_and_slicing(self):
        sr = 44100
        n_total = sr  # 1.0s WAV: [0.0, 0.5s) = 220 Hz, [0.5s, 1.0s) = 440 Hz
        t = np.arange(n_total, dtype=np.float64) / float(sr)
        sig = np.where(t < 0.5, 0.5 * np.sin(2.0 * np.pi * 220.0 * t), 0.5 * np.sin(2.0 * np.pi * 440.0 * t))
        pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype("<i2")

        split_dir = os.path.join(self.tmp.name, "split_tone_inst")
        os.makedirs(split_dir, exist_ok=True)
        split_wav = os.path.join(split_dir, "A3.wav")
        self._make_raw_wav(split_wav, 1, 1, sr, 16, pcm.tobytes())

        def _dominant_freq_and_ratio(seg: np.ndarray, target_hz: float, other_hz: float):
            win = np.hanning(len(seg))
            spec = np.abs(np.fft.rfft(seg * win))
            freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
            dom_hz = float(freqs[int(np.argmax(spec))])
            t_band = float(np.max(spec[np.abs(freqs - target_hz) <= 15.0]))
            o_band = float(np.max(spec[np.abs(freqs - other_hz) <= 15.0]))
            return dom_hz, (t_band / max(o_band, 1e-12))

        def _render_single_event(ev: SampleEvent) -> np.ndarray:
            v = _SampleVoice(ev, 0, sr)
            out_l = np.zeros(v.total_frames, dtype=np.float64)
            out_r = np.zeros(v.total_frames, dtype=np.float64)
            v.mix_into(out_l, out_r, 0)
            return out_l

        session = get_session()

        # 1. sample(..., loop=True, loop_start=0.5, loop_end=0.9) produces pure 440 Hz sustain past 1.0s
        session.reset()
        use_bpm(60)
        sample(split_wav, loop=True, loop_start=0.5, loop_end=0.9, sustain=2.0, release=0.1, amp=0.8)
        ev_s = session.backend.sample_events[-1]
        audio_s1 = _render_single_event(ev_s)
        audio_s2 = _render_single_event(ev_s)
        self.assertTrue(np.array_equal(audio_s1, audio_s2))  # deterministic
        dom_hz, ratio = _dominant_freq_and_ratio(audio_s1[int(1.0 * sr) : int(1.9 * sr)], 440.0, 220.0)
        self.assertAlmostEqual(dom_hz, 440.0, delta=3.0)
        self.assertGreater(ratio, 50.0)  # > 34 dB rejection of 220 Hz (no pre-loop_start bleed!)

        # 2. sample_instrument(..., loop=None) and loop=True override auto-detection to pure 440 Hz
        for loop_arg in (None, True):
            with self.subTest(loop_arg=loop_arg):
                session.reset()
                use_bpm(60)
                sample_instrument(
                    split_dir, "A3", loop=loop_arg, loop_start=0.5, loop_end=0.9, sustain=2.0, release=0.1, amp=0.8
                )
                ev_i = session.backend.sample_events[-1]
                self.assertTrue(ev_i.loop)
                audio_i = _render_single_event(ev_i)
                dom_hz, ratio = _dominant_freq_and_ratio(audio_i[int(1.0 * sr) : int(1.9 * sr)], 440.0, 220.0)
                self.assertAlmostEqual(dom_hz, 440.0, delta=3.0)
                self.assertGreater(ratio, 50.0)

        # 3. With [start, finish] slicing: start=0.2, finish=0.95, loop_start=0.55, loop_end=0.85
        session.reset()
        use_bpm(60)
        sample(
            split_wav,
            start=0.2,
            finish=0.95,
            loop=True,
            loop_start=0.55,
            loop_end=0.85,
            sustain=1.6,
            release=0.1,
            amp=0.8,
        )
        audio_sl = _render_single_event(session.backend.sample_events[-1])
        dom_hz, ratio = _dominant_freq_and_ratio(audio_sl[int(0.8 * sr) : int(1.5 * sr)], 440.0, 220.0)
        self.assertAlmostEqual(dom_hz, 440.0, delta=3.0)
        self.assertGreater(ratio, 50.0)

        # 4. Single-bound usage: loop_start=0.55 only (to end) -> 440 Hz; loop_end=0.45 only (from start) -> 220 Hz
        session.reset()
        use_bpm(60)
        sample(split_wav, loop=True, loop_start=0.55, sustain=1.8, release=0.1, amp=0.8)
        audio_ls_only = _render_single_event(session.backend.sample_events[-1])
        dom_hz, ratio = _dominant_freq_and_ratio(audio_ls_only[int(1.0 * sr) : int(1.7 * sr)], 440.0, 220.0)
        self.assertAlmostEqual(dom_hz, 440.0, delta=3.0)
        self.assertGreater(ratio, 50.0)

        session.reset()
        use_bpm(60)
        sample(split_wav, loop=True, loop_end=0.45, sustain=1.6, release=0.1, amp=0.8)
        audio_le_only = _render_single_event(session.backend.sample_events[-1])
        dom_hz, ratio = _dominant_freq_and_ratio(audio_le_only[int(0.8 * sr) : int(1.5 * sr)], 220.0, 440.0)
        self.assertAlmostEqual(dom_hz, 220.0, delta=3.0)
        self.assertGreater(ratio, 50.0)

        # 5. Source-second bounds with rate=2.0 still loop the 440 Hz half (played at 880 Hz)
        session.reset()
        use_bpm(60)
        sample(split_wav, rate=2.0, loop=True, loop_start=0.5, loop_end=0.9, sustain=1.4, release=0.1, amp=0.8)
        audio_r2 = _render_single_event(session.backend.sample_events[-1])
        dom_hz, ratio = _dominant_freq_and_ratio(audio_r2[int(0.6 * sr) : int(1.3 * sr)], 880.0, 440.0)
        self.assertAlmostEqual(dom_hz, 880.0, delta=4.0)
        self.assertGreater(ratio, 50.0)

    def test_explicit_loop_crossfade_envelopes_block_continuity_and_tempo_map(self):
        from monochord.dsl.time import tempo_map
        from monochord import bus

        sr = 44100
        # 1. Equal-power crossfade prevents clicks at wrap boundary (including loop_start=0.0!)
        # 223.7 Hz has a large phase discontinuity across 0.25s / 0.35s windows
        n_cf = int(0.6 * sr)
        t_cf = np.arange(n_cf, dtype=np.float64) / float(sr)
        sig_cf = 0.6 * np.sin(2.0 * np.pi * 223.7 * t_cf)
        wav_cf = os.path.join(self.tmp.name, "xfade_disc.wav")
        self._make_raw_wav(
            wav_cf, 1, 1, sr, 16, np.clip(np.round(sig_cf * 32767.0), -32768, 32767).astype("<i2").tobytes()
        )
        max_natural_step = float(np.max(np.abs(np.diff(sig_cf)))) * 0.8

        for ls_s, le_s in ((0.1, 0.35), (0.0, 0.35)):
            with self.subTest(loop_start=ls_s, loop_end=le_s):
                ev_hard = SampleEvent(
                    wav_cf, 0.0, amp=0.8, sustain=1.1, release=0.05, duration=1.15,
                    loop=True, loop_start=ls_s, loop_end=le_s, loop_crossfade=0.0,
                )
                ev_smooth = SampleEvent(
                    wav_cf, 0.0, amp=0.8, sustain=1.1, release=0.05, duration=1.15,
                    loop=True, loop_start=ls_s, loop_end=le_s, loop_crossfade=0.05,
                )
                v_hard = _SampleVoice(ev_hard, 0, sr)
                hl = np.zeros(v_hard.total_frames, dtype=np.float64)
                hr = np.zeros(v_hard.total_frames, dtype=np.float64)
                v_hard.mix_into(hl, hr, 0)

                v_smooth = _SampleVoice(ev_smooth, 0, sr)
                sl = np.zeros(v_smooth.total_frames, dtype=np.float64)
                sr_arr = np.zeros(v_smooth.total_frames, dtype=np.float64)
                v_smooth.mix_into(sl, sr_arr, 0)

                # Inspect steady sustain body covering multiple wraps
                body_hard = hl[int(0.15 * sr) : int(1.05 * sr)]
                body_smooth = sl[int(0.15 * sr) : int(1.05 * sr)]
                jump_hard = float(np.max(np.abs(np.diff(body_hard))))
                jump_smooth = float(np.max(np.abs(np.diff(body_smooth))))
                self.assertGreater(jump_hard, max_natural_step * 5.0)
                self.assertLess(jump_smooth, max_natural_step * 1.5)

        # 2. Continuous rate_env (pitch glide) + amp breakpoint envelope across multiple loop wraps
        #    AND exact block continuity (4096-frame and uneven chunking == single-call render)
        glide_dir = os.path.join(self.tmp.name, "glide_loop_inst")
        os.makedirs(glide_dir, exist_ok=True)
        self._write_sine_wav(os.path.join(glide_dir, "A4.wav"), freq=440.0, duration=0.5, sr=sr)

        session = get_session()
        session.reset()
        use_bpm(60)
        sample_instrument(
            glide_dir,
            [(0.0, "A4"), (2.0, "A5")],
            amp=[(0.0, 0.2), (1.0, 0.8), (2.0, 0.3)],
            loop_start=0.1,
            loop_end=0.4,
            loop_crossfade=0.04,
            sustain=2.0,
            release=0.15,
        )
        ev_glide = session.backend.sample_events[-1]
        self.assertTrue(ev_glide.loop)
        self.assertIsNotNone(ev_glide.rate_env)
        self.assertIsNotNone(ev_glide.amp_env)

        v_one = _SampleVoice(ev_glide, 0, sr)
        total = v_one.total_frames
        one_l = np.zeros(total, dtype=np.float64)
        one_r = np.zeros(total, dtype=np.float64)
        v_one._mix_numpy(one_l, one_r, 0, total)

        # Block continuity: 4096-frame chunks and uneven chunks match single call to 1e-12
        for chunk_seq in ([4096], [777, 1000, 4096]):
            v_chk = _SampleVoice(ev_glide, 0, sr)
            chk_l = np.zeros(total, dtype=np.float64)
            chk_r = np.zeros(total, dtype=np.float64)
            pos = 0
            ci = 0
            while pos < total:
                step_n = min(chunk_seq[ci % len(chunk_seq)], total - pos)
                v_chk._mix_numpy(chk_l, chk_r, pos, step_n)
                pos += step_n
                ci += 1
            max_diff = max(float(np.max(np.abs(one_l - chk_l))), float(np.max(np.abs(one_r - chk_r))))
            self.assertLess(max_diff, 1e-10)

        # Frequency rises monotonically across loop wraps (A4=440 Hz -> A5=880 Hz)
        def _peak_hz(seg: np.ndarray) -> float:
            spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
            freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
            return float(freqs[int(np.argmax(spec))])

        f_early = _peak_hz(one_l[int(0.15 * sr) : int(0.35 * sr)])
        f_mid = _peak_hz(one_l[int(0.90 * sr) : int(1.10 * sr)])
        f_late = _peak_hz(one_l[int(1.70 * sr) : int(1.90 * sr)])
        self.assertGreater(f_mid, f_early + 100.0)
        self.assertGreater(f_late, f_mid + 150.0)
        self.assertAlmostEqual(f_mid, 622.25, delta=35.0)  # geometric midpoint ~D#5

        # Amp breakpoint envelope shape preserved across loop wraps (0.2 -> 0.8 -> 0.3)
        rms_early = float(np.sqrt(np.mean(one_l[int(0.05 * sr) : int(0.20 * sr)] ** 2)))
        rms_mid = float(np.sqrt(np.mean(one_l[int(0.90 * sr) : int(1.10 * sr)] ** 2)))
        rms_late = float(np.sqrt(np.mean(one_l[int(1.80 * sr) : int(1.95 * sr)] ** 2)))
        self.assertGreater(rms_mid, rms_early * 2.2)
        self.assertGreater(rms_mid, rms_late * 1.8)

        # 3. Beat durations with explicit loop_start/loop_end at piece start, mid-piece tempo_map, and bus(fx=...)
        #    (loop_start/loop_end stay in source seconds while beat sustain/release retime accurately)
        session.reset()
        use_bpm(120)
        sample_instrument(glide_dir, "A4", loop_start=0.1, loop_end=0.4, attack=0.5, sustain=4.0, release=1.5)
        ev_start = session.backend.sample_events[-1]
        self.assertTrue(ev_start.loop)
        self.assertAlmostEqual(ev_start.loop_start, 0.1, places=6)
        self.assertAlmostEqual(ev_start.loop_end, 0.4, places=6)
        self.assertAlmostEqual(ev_start.duration, 3.0, places=4)

        session.reset()
        use_bpm(120)
        sleep(2.0)
        with tempo_map([(0, 60), (8, 60)]):
            sample_instrument(glide_dir, "A4", loop_start=0.1, loop_end=0.4, attack=0.5, sustain=2.0, release=0.5)
        ev_tm = session.backend.sample_events[-1]
        self.assertTrue(ev_tm.loop)
        self.assertAlmostEqual(ev_tm.loop_start, 0.1, places=6)
        self.assertAlmostEqual(ev_tm.loop_end, 0.4, places=6)
        self.assertAlmostEqual(ev_tm.start_time, 1.0, places=4)
        self.assertAlmostEqual(ev_tm.duration, 3.0, places=4)

        session.reset()
        use_bpm(60)
        with bus("exp_loop_bus", fx=[fx("reverb", room=0.3, mix=0.2)]):
            sample_instrument(glide_dir, "A4", loop_start=0.1, loop_end=0.4, attack=0.2, sustain=2.0, release=0.8)
        ev_bus = session.backend.sample_events[-1]
        self.assertTrue(ev_bus.loop)
        self.assertEqual(ev_bus.bus, "exp_loop_bus")
        self.assertAlmostEqual(ev_bus.loop_start, 0.1, places=6)
        self.assertAlmostEqual(ev_bus.loop_end, 0.4, places=6)
        self.assertAlmostEqual(ev_bus.duration, 3.0, places=4)

    def test_explicit_loop_metrics_and_warnings(self):
        from monochord.check import check_script
        from monochord.core.samples import validate_sample_loop_bound
        from monochord.dsl.time import tempo_map
        from monochord import bus

        sr = 44100

        # 0. Upfront rejection of loop_end=0.0 in validator, SampleEvent, and rests
        with self.assertRaises(ValueError):
            validate_sample_loop_bound(0.0, "loop_end")

        # Build a 2.0s hybrid WAV:
        # - [0.0, 0.8s): steeply decaying region (~12 dB drop over 0.6s)
        # - [0.8, 2.0s): rock-steady 261.63 Hz sine
        # Embed a BAD short/decaying smpl loop (0.05..0.65s) in hybrid_bad_smpl.wav,
        # and a GOOD steady smpl loop (0.90..1.70s) in hybrid_good_smpl.wav.
        n_hyb = int(2.0 * sr)
        t_hyb = np.arange(n_hyb, dtype=np.float64) / float(sr)
        env_hyb = np.where(
            t_hyb < 0.8,
            0.8 * (10.0 ** (-12.0 * (t_hyb / 0.6) / 20.0)),
            0.5,
        )
        sig_hyb = env_hyb * np.sin(2.0 * np.pi * 261.63 * t_hyb)

        bad_smpl_dir = os.path.join(self.tmp.name, "exp_warn_bad_smpl")
        good_smpl_dir = os.path.join(self.tmp.name, "exp_warn_good_smpl")
        os.makedirs(bad_smpl_dir, exist_ok=True)
        os.makedirs(good_smpl_dir, exist_ok=True)
        wav_bad_smpl = os.path.join(bad_smpl_dir, "C4.wav")
        wav_good_smpl = os.path.join(good_smpl_dir, "C4.wav")
        TestSampleInstrument._write_wav_with_smpl(
            wav_bad_smpl, sig_hyb.tolist(), int(0.05 * sr), int(0.65 * sr), sr=sr
        )
        TestSampleInstrument._write_wav_with_smpl(
            wav_good_smpl, sig_hyb.tolist(), int(0.90 * sr), int(1.70 * sr), sr=sr
        )

        # Also build a 5.0s steady WAV (for testing loop_end << sample.duration)
        n_5s = int(5.0 * sr)
        t_5s = np.arange(n_5s, dtype=np.float64) / float(sr)
        sig_5s = 0.5 * np.sin(2.0 * np.pi * 261.63 * t_5s)
        dir_5s = os.path.join(self.tmp.name, "exp_warn_5s")
        os.makedirs(dir_5s, exist_ok=True)
        wav_5s = os.path.join(dir_5s, "C4.wav")
        pcm_5s = np.clip(np.round(sig_5s * 32767.0), -32768, 32767).astype("<i2")
        self._make_raw_wav(wav_5s, 1, 1, sr, 16, pcm_5s.tobytes())

        # 1. SampleBuffer.get_loop_metrics(...) directly on explicit windows vs default smpl/auto
        buf_bad = get_sample(wav_bad_smpl)
        buf_good = get_sample(wav_good_smpl)

        m_bad_default = buf_bad.get_loop_metrics()
        self.assertFalse(m_bad_default["loop_steady"], m_bad_default)
        self.assertGreater(m_bad_default["loop_drop_db"], 6.0, m_bad_default)

        m_bad_explicit_steady = buf_bad.get_loop_metrics(loop_start=0.90, loop_end=1.70)
        self.assertTrue(m_bad_explicit_steady["loop_steady"], m_bad_explicit_steady)
        self.assertAlmostEqual(m_bad_explicit_steady["loop_start_s"], 0.90, places=3)
        self.assertAlmostEqual(m_bad_explicit_steady["loop_end_s"], 1.70, places=3)
        self.assertAlmostEqual(m_bad_explicit_steady["loop_duration_s"], 0.80, places=3)
        self.assertLessEqual(m_bad_explicit_steady["loop_drop_db"], 1.0, m_bad_explicit_steady)

        m_good_default = buf_good.get_loop_metrics()
        self.assertTrue(m_good_default["loop_steady"], m_good_default)

        # Explicit decaying window overrides steady smpl loop!
        m_good_explicit_decay = buf_good.get_loop_metrics(loop_start=0.05, loop_end=0.65)
        self.assertFalse(m_good_explicit_decay["loop_steady"], m_good_explicit_decay)
        self.assertGreater(m_good_explicit_decay["loop_drop_db"], 6.0, m_good_explicit_decay)

        # Tiny 4-frame explicit window preserves non-zero duration_s so short-loop warning fires
        m_tiny = buf_good.get_loop_metrics(loop_start=1.0, loop_end=1.0 + 4.0 / sr)
        self.assertGreater(m_tiny["loop_duration_s"], 1e-6)
        self.assertFalse(m_tiny["loop_steady"])

        # Single-bound + slice metrics
        m_single_end = buf_good.get_loop_metrics(loop_end=1.25, start=0.5, finish=1.0)
        self.assertAlmostEqual(m_single_end["loop_start_s"], 1.0, places=3)
        self.assertAlmostEqual(m_single_end["loop_end_s"], 1.25, places=3)
        self.assertAlmostEqual(m_single_end["loop_duration_s"], 0.25, places=3)

        # 2. Piece start: steady explicit window suppresses bad smpl/auto warning;
        #    bad explicit window triggers warning even with steady smpl chunk!
        session = get_session()

        # 2a. Without explicit bounds, bad_smpl warns; with steady explicit bounds, ZERO warning
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample(wav_bad_smpl, loop=True, sustain=3.5, release=0.1)
        self.assertEqual(len([w for w in session.warnings if "loop=True repeats sample" in w]), 1, session.warnings)

        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample(wav_bad_smpl, loop=True, loop_start=0.90, loop_end=1.70, sustain=6.0, release=0.1)
        sample_instrument(bad_smpl_dir, "C4", loop_start=0.90, loop_end=1.70, sustain=6.0, release=0.1)
        self.assertEqual([w for w in session.warnings if "loop=True repeats sample" in w], [], session.warnings)

        # 2b. Decaying explicit window on steady-smpl sample DOES warn (both sample & sample_instrument)
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        # loop_end=0.65, span=0.60 -> sustain=3.05 => (3.05 - 0.65) / 0.60 = 4.0x (> 3x)
        sample(wav_good_smpl, loop=True, loop_start=0.05, loop_end=0.65, sustain=3.05, release=0.1)
        sample_instrument(good_smpl_dir, "C4", loop_start=0.05, loop_end=0.65, sustain=3.05, release=0.1)
        w_decay = [w for w in session.warnings if "loop=True repeats sample" in w]
        self.assertEqual(len(w_decay), 2, session.warnings)
        for w in w_decay:
            self.assertIn("4.0x (> 3x)", w)
            self.assertIn("envelope drop across loop window (> 6.0 dB)", w)
            self.assertIn("explicit loop window 0.05..0.65s", w)

        # 2c. Short explicit window on 5.0s sample: loop_end=0.5 (<< 5.0s duration!)
        #     - sustain=0.3 (never reaches loop_end) -> 0 warning
        #     - sustain=1.7 (exact 3.0x: (1.7 - 0.5) / 0.4 = 3.0) -> 0 warning
        #     - sustain=2.1 (still < 5.0s duration, yet 4.0x repeats!) -> emits warning!
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample(wav_5s, loop=True, loop_start=0.10, loop_end=0.50, sustain=0.30, release=0.1)
        sample(wav_5s, loop=True, loop_start=0.10, loop_end=0.50, sustain=1.70, release=0.1)
        sample_instrument(dir_5s, "C4", loop_start=0.10, loop_end=0.50, sustain=0.30, release=0.1)
        sample_instrument(dir_5s, "C4", loop_start=0.10, loop_end=0.50, sustain=1.70, release=0.1)
        self.assertEqual([w for w in session.warnings if "loop=True repeats sample" in w], [], session.warnings)

        sample(wav_5s, loop=True, loop_start=0.10, loop_end=0.50, sustain=2.10, release=0.1)
        sample_instrument(dir_5s, "C4", loop_start=0.10, loop_end=0.50, sustain=2.10, release=0.1)
        w_5s = [w for w in session.warnings if "loop=True repeats sample" in w]
        self.assertEqual(len(w_5s), 2, session.warnings)
        for w in w_5s:
            self.assertIn("4.0x (> 3x)", w)
            self.assertIn("short loop span 0.40s (< 0.50s)", w)
            self.assertIn("explicit loop window 0.10..0.50s", w)

        # 2d. Sliced sample with start > 0 + single-bound loop_end:
        #     start=0.05 on 5.0s -> start_s=0.25s; loop_end=0.65 -> span=0.40s, first_pass=0.40s.
        #     sustain=1.55s -> (1.55 - 0.40) / 0.40 = 2.88x (0 warnings);
        #     sustain=2.00s -> (2.00 - 0.40) / 0.40 = 4.0x (> 3x -> warns!).
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample(wav_5s, loop=True, start=0.05, finish=1.0, loop_end=0.65, sustain=1.55, release=0.1)
        self.assertEqual([w for w in session.warnings if "loop=True repeats sample" in w], [], session.warnings)
        sample(wav_5s, loop=True, start=0.05, finish=1.0, loop_end=0.65, sustain=2.00, release=0.1)
        w_slice = [w for w in session.warnings if "loop=True repeats sample" in w]
        self.assertEqual(len(w_slice), 1, session.warnings)
        self.assertIn("4.0x (> 3x)", w_slice[0])
        self.assertIn("explicit loop window 0.25..0.65s", w_slice[0])

        # 3. Mid-piece tempo_map (ritardando triggers warning, accelerando clears an initially-emitted warning,
        #    and steady explicit window stays zero-warning across retime) via check_script & render_script
        from monochord.render import render_script

        script_tm = os.path.join(self.tmp.name, "exp_loop_tm_and_bus.py")
        out_wav_tm = os.path.join(self.tmp.name, "exp_loop_tm_and_bus.wav")
        with open(script_tm, "w", encoding="utf-8") as fh:
            fh.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                f"with run_track(output_wav={out_wav_tm!r}, play_after=False):\n"
                "    use_bpm(120)\n"
                "    # Steady explicit window on bad_smpl stays warning-free at start, tempo_map, and bus\n"
                f"    sample_instrument({bad_smpl_dir!r}, 'C4', loop_start=0.90, loop_end=1.70, sustain=8.0, release=0.1)\n"
                "    sleep(2.0)\n"
                "    # Thread 1: ritardando (120 -> 60 BPM) stretches sustain=2.1 beats from 1.05s (1.38x) to 2.10s (4.0x!)\n"
                "    @in_thread\n"
                "    def _rit_part():\n"
                f"        sample({wav_5s!r}, loop=True, loop_start=0.10, loop_end=0.50, sustain=2.1, release=0.1)\n"
                f"        sample_instrument({bad_smpl_dir!r}, 'C4', loop_start=0.90, loop_end=1.70, sustain=6.0, release=0.1)\n"
                "    # Thread 2: accelerando (120 -> 240 BPM) shrinks sustain=6.2 beats from 3.10s (4.08x, initially warns!) to 1.55s (1.50x -> clears!)\n"
                "    @in_thread\n"
                "    def _accel_part():\n"
                "        sleep(3.0)\n"
                f"        sample_instrument({good_smpl_dir!r}, 'C4', loop_start=0.05, loop_end=0.65, sustain=6.2, release=0.1)\n"
                f"        sample({wav_good_smpl!r}, loop=True, loop_start=0.05, loop_end=0.65, sustain=6.2, release=0.1)\n"
                "    with tempo_map([(0, 60), (3, 60), (3.001, 240), (10.999, 240), (11, 120)]):\n"
                "        sleep(11.0)\n"
                "    # Insert bus(fx=...) and send bus(fx=..., send=0.3)\n"
                "    with bus('ins_loop', fx=fx('lpf', cutoff=6000)):\n"
                f"        sample_instrument({dir_5s!r}, 'C4', loop_start=0.10, loop_end=0.50, sustain=4.2, release=0.1)\n"
                "    with bus('snd_loop', fx=fx('reverb', room=0.4, mix=0.3), send=0.3):\n"
                f"        sample({wav_bad_smpl!r}, loop=True, loop_start=0.90, loop_end=1.70, sustain=8.0, release=0.1)\n"
            )
        rep_tm = check_script(script_tm, analyze_audio=False)
        self.assertTrue(rep_tm["ok"], rep_tm)
        tm_loop_w = [w for w in rep_tm["warnings"] if "loop=True repeats sample" in w]
        # Expect exactly 2 warnings:
        # 1) _rit_part sample(wav_5s) retimed to 60 BPM -> 4.0x (> 3x)
        # 2) ins_loop bus sample_instrument(dir_5s) at 120 BPM (sustain=4.2 beats = 2.1s -> 4.0x (> 3x))
        # Meanwhile: bad_smpl (steady explicit window) has 0 warnings, and _accel_part good_smpl cleared after retime!
        self.assertEqual(len(tm_loop_w), 2, rep_tm["warnings"])
        self.assertTrue(
            any("sample('C4.wav')" in w and "4.0x (> 3x)" in w and "explicit loop window 0.10..0.50s" in w for w in tm_loop_w),
            tm_loop_w,
        )
        self.assertTrue(
            any("exp_warn_5s" in w and "4.0x (> 3x)" in w and "explicit loop window 0.10..0.50s" in w for w in tm_loop_w),
            tm_loop_w,
        )
        self.assertFalse(any("exp_warn_bad_smpl" in w for w in tm_loop_w), tm_loop_w)
        self.assertFalse(any("exp_warn_good_smpl" in w for w in tm_loop_w), tm_loop_w)

        # check and render agree on loop warnings!
        ren_tm = render_script(script_tm, output=out_wav_tm, lufs=False, no_midi=True, no_backup=True)
        self.assertTrue(ren_tm["ok"], ren_tm)
        ren_loop_w = [w for w in ren_tm["tracks"][0]["warnings"] if "loop=True repeats sample" in w]
        self.assertEqual(ren_loop_w, tm_loop_w)

        # 3b. Direct send bus + mid-piece tempo_map ritardando triggers warning on decaying explicit window
        session.reset()
        session.warnings.clear()
        use_bpm(120)
        sleep(1.0)
        with bus("send_tm", fx=fx("reverb", room=0.3, mix=0.25), send=0.35):
            with tempo_map([(0, 60), (6, 60)]):
                sample_instrument(good_smpl_dir, "C4", loop_start=0.05, loop_end=0.65, sustain=3.05, release=0.1)
        w_send_tm = [w for w in session.warnings if "loop=True repeats sample" in w]
        self.assertEqual(len(w_send_tm), 1, session.warnings)
        self.assertIn("4.0x (> 3x)", w_send_tm[0])
        self.assertIn("explicit loop window 0.05..0.65s", w_send_tm[0])

        # 4. Multi-layer velocity crossfade (xfade_buf): secondary layer checked against explicit window
        #    and updated on tempo_map retime!
        xf_dir = os.path.join(self.tmp.name, "exp_warn_xfade")
        os.makedirs(xf_dir, exist_ok=True)
        # C4_p.wav: steady everywhere (2.0s)
        sig_p = 0.5 * np.sin(2.0 * np.pi * 261.63 * t_hyb)
        pcm_p = np.clip(np.round(sig_p * 32767.0), -32768, 32767).astype("<i2")
        self._make_raw_wav(os.path.join(xf_dir, "C4_p.wav"), 1, 1, sr, 16, pcm_p.tobytes())
        # C4_f.wav: decays in [0.0, 0.8s), steady in [0.8, 2.0s)
        pcm_f = np.clip(np.round(sig_hyb * 32767.0), -32768, 32767).astype("<i2")
        self._make_raw_wav(os.path.join(xf_dir, "C4_f.wav"), 1, 1, sr, 16, pcm_f.tobytes())

        # velocity=0.45 selects C4_p (primary) + C4_f (secondary xfade_buf):
        # On explicit window [0.05, 0.65], C4_p is steady but C4_f decays -> warns for C4_f.wav!
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(xf_dir, "C4", velocity=0.45, loop_start=0.05, loop_end=0.65, sustain=3.05, release=0.1)
        w_xf = [w for w in session.warnings if "loop=True repeats sample" in w]
        self.assertEqual(len(w_xf), 1, session.warnings)
        self.assertIn("C4_f.wav", w_xf[0])
        self.assertIn("4.0x (> 3x)", w_xf[0])
        self.assertIn("explicit loop window 0.05..0.65s", w_xf[0])

        # Moving explicit window to [0.90, 1.70] where BOTH layers are steady -> ZERO warning!
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(xf_dir, "C4", velocity=0.45, loop_start=0.90, loop_end=1.70, sustain=6.0, release=0.1)
        self.assertEqual([w for w in session.warnings if "loop=True repeats sample" in w], [], session.warnings)

        # Accelerando retimes xfade_buf warning away!
        script_xf_tm = os.path.join(self.tmp.name, "exp_loop_xf_tm.py")
        with open(script_xf_tm, "w", encoding="utf-8") as fh:
            fh.write(
                "from monochord import *\n"
                "with run_track(output_wav=None, play_after=False):\n"
                "    use_bpm(60)\n"
                "    @in_thread\n"
                "    def _xf_part():\n"
                f"        sample_instrument({xf_dir!r}, 'C4', velocity=0.45, loop_start=0.05, loop_end=0.65, sustain=3.2, release=0.1)\n"
                "    with tempo_map([(0, 240), (4, 240)]):\n"
                "        sleep(4.0)\n"
            )
        rep_xf_tm = check_script(script_xf_tm, analyze_audio=False)
        self.assertTrue(rep_xf_tm["ok"], rep_xf_tm)
        self.assertEqual(
            [w for w in rep_xf_tm["warnings"] if "loop=True repeats sample" in w],
            [],
            rep_xf_tm["warnings"],
        )

    def test_explicit_loop_wav_reproducibility_and_click_free_wraps(self):
        import math
        from monochord.render import render_script

        sr = 44100
        # Phase-mismatched 223.7 Hz steady sine (0.6s) so un-crossfaded wraps click loudly
        n_src = int(0.6 * sr)
        t_src = np.arange(n_src, dtype=np.float64) / float(sr)
        sig_src = 0.55 * np.sin(2.0 * np.pi * 223.7 * t_src)
        pcm_src = np.clip(np.round(sig_src * 32767.0), -32768, 32767).astype("<i2")

        wav_single = os.path.join(self.tmp.name, "repro_loop.wav")
        self._make_raw_wav(wav_single, 1, 1, sr, 16, pcm_src.tobytes())

        inst_dir = os.path.join(self.tmp.name, "repro_loop_inst")
        os.makedirs(inst_dir, exist_ok=True)
        self._make_raw_wav(os.path.join(inst_dir, "A3.wav"), 1, 1, sr, 16, pcm_src.tobytes())

        # 1. End-to-end render_script byte-identical WAV reproducibility (same script + seed)
        script_path = os.path.join(self.tmp.name, "repro_explicit_loop.py")
        out1 = os.path.join(self.tmp.name, "repro_out_1.wav")
        out2 = os.path.join(self.tmp.name, "repro_out_2.wav")
        with open(script_path, "w", encoding="utf-8") as fh:
            fh.write(
                "from monochord import *\n"
                f"with run_track({out1!r}, play_after=False):\n"
                "    use_bpm(60)\n"
                f"    sample({wav_single!r}, loop=True, loop_start=0.08, loop_end=0.38,\n"
                "           loop_crossfade=0.05, sustain=1.5, release=0.1, amp=0.35)\n"
                f"    sample_instrument({inst_dir!r}, [(0.0, 'A3'), (1.5, 'E4')],\n"
                "                      loop_start=0.10, loop_end=0.40, loop_crossfade=0.05,\n"
                "                      sustain=1.5, release=0.1, amp=[(0.0, 0.2), (0.75, 0.4), (1.5, 0.2)])\n"
                "    sleep(1.6)\n"
            )
        r1 = render_script(script_path, output=out1, seed=42, lufs=False, no_midi=True, no_backup=True)
        r2 = render_script(script_path, output=out2, seed=42, lufs=False, no_midi=True, no_backup=True)
        self.assertTrue(r1["ok"], r1)
        self.assertTrue(r2["ok"], r2)
        with open(out1, "rb") as f1, open(out2, "rb") as f2:
            raw1 = f1.read()
            raw2 = f2.read()
        self.assertEqual(raw1, raw2, "Explicit loop WAV renders must be byte-identical for the same seed")
        with wave.open(out1, "rb") as wf:
            self.assertEqual(wf.getframerate(), sr)
            self.assertGreaterEqual(wf.getnframes(), int(1.55 * sr))
            pcm_out = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
        self.assertGreater(float(np.max(np.abs(pcm_out))), 0.1)

        # 2. Click-free continuity across >= 5 wraps on both sample() and sample_instrument()
        #    (including loop_start=0.0 and interior loop_start=0.10)
        max_natural_step = float(np.max(np.abs(np.diff(sig_src)))) * 0.7
        session = get_session()
        for kind in ("sample", "sample_instrument"):
            for ls_s, le_s in ((0.10, 0.35), (0.0, 0.35)):
                with self.subTest(kind=kind, loop_start=ls_s, loop_end=le_s):
                    audios = {}
                    for label, xf in (("hard", 0.0), ("smooth", 0.05)):
                        session.reset()
                        use_bpm(60)
                        if kind == "sample":
                            sample(
                                wav_single,
                                loop=True,
                                loop_start=ls_s,
                                loop_end=le_s,
                                loop_crossfade=xf,
                                sustain=1.5,
                                release=0.05,
                                amp=0.7,
                            )
                        else:
                            sample_instrument(
                                inst_dir,
                                "A3",
                                loop_start=ls_s,
                                loop_end=le_s,
                                loop_crossfade=xf,
                                sustain=1.5,
                                release=0.05,
                                amp=0.7,
                            )
                        ev = session.backend.sample_events[-1]
                        v = _SampleVoice(ev, 0, sr)
                        bl = np.zeros(v.total_frames, dtype=np.float64)
                        br = np.zeros(v.total_frames, dtype=np.float64)
                        v.mix_into(bl, br, 0)
                        audios[label] = bl

                    # Steady body covering >= 5 loop wraps
                    body_hard = audios["hard"][int(0.15 * sr) : int(1.45 * sr)]
                    body_smooth = audios["smooth"][int(0.15 * sr) : int(1.45 * sr)]
                    self.assertGreater(float(np.max(np.abs(np.diff(body_hard)))), max_natural_step * 5.0)
                    self.assertLess(float(np.max(np.abs(np.diff(body_smooth)))), max_natural_step * 1.5)

                    # No rhythmic RMS dip across equal-power crossfaded wraps (< 1.5 dB spread)
                    blk = int(0.04 * sr)
                    n_blks = len(body_smooth) // blk
                    rms_blks = np.sqrt(np.mean(body_smooth[: n_blks * blk].reshape(n_blks, blk) ** 2, axis=1))
                    self.assertGreater(float(np.min(rms_blks)), 0.1)
                    rms_spread_db = 20.0 * math.log10(float(np.max(rms_blks)) / max(float(np.min(rms_blks)), 1e-9))
                    self.assertLess(rms_spread_db, 1.5)

    def test_explicit_loop_continuous_pitch_curve_across_wraps_and_warning(self):
        import math
        from monochord.check import check_script
        from monochord.dsl.time import tempo_map
        from monochord import bus

        sr = 44100
        # 1. Multi-segment pitch curve (A4 -> E5 -> C5) across ~10 loop wraps on a 0.6s sample
        short_dir = os.path.join(self.tmp.name, "pitch_curve_loop_short")
        os.makedirs(short_dir, exist_ok=True)
        self._write_sine_wav(os.path.join(short_dir, "A4.wav"), freq=440.0, duration=0.6, sr=sr)

        def _measure_hz_at(buf: np.ndarray, t_sec: float, win_sec: float = 0.06) -> float:
            half = int(round(0.5 * win_sec * sr))
            center = int(round(t_sec * sr))
            seg = buf[max(0, center - half) : min(len(buf), center + half)]
            n_fft = 16384
            spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=n_fft))
            freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
            idx = int(np.argmax(spec))
            # Parabolic peak interpolation for sub-bin accuracy
            if 0 < idx < len(spec) - 1:
                y0, y1, y2 = float(spec[idx - 1]), float(spec[idx]), float(spec[idx + 1])
                denom = y0 - 2.0 * y1 + y2
                delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
                return float((idx + delta) * (sr / float(n_fft)))
            return float(freqs[idx])

        def _expected_hz(t_sec: float) -> float:
            # rate_env interpolates logarithmically (linearly in semitones)
            if t_sec <= 1.5:
                semi = 7.0 * (t_sec / 1.5)
            else:
                semi = 7.0 - 4.0 * ((t_sec - 1.5) / 1.0)
            return 440.0 * (2.0 ** (semi / 12.0))

        session = get_session()
        session.reset()
        use_bpm(60)
        sample_instrument(
            short_dir,
            [(0.0, "A4"), (1.5, "E5"), (2.5, "C5")],
            loop_start=0.10,
            loop_end=0.40,
            loop_crossfade=0.04,
            sustain=2.5,
            release=0.15,
            amp=0.75,
        )
        ev = session.backend.sample_events[-1]
        v = _SampleVoice(ev, 0, sr)
        buf_l = np.zeros(v.total_frames, dtype=np.float64)
        buf_r = np.zeros(v.total_frames, dtype=np.float64)
        v.mix_into(buf_l, buf_r, 0)

        # Measure across 9 timestamps spanning early, mid, and late wraps
        probe_times = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25]
        measured = [_measure_hz_at(buf_l, ts) for ts in probe_times]
        for ts, f_meas in zip(probe_times, measured):
            f_exp = _expected_hz(ts)
            cents_err = 1200.0 * math.log2(max(f_meas, 1e-6) / f_exp)
            self.assertLess(
                abs(cents_err),
                35.0,
                f"At t={ts:.2f}s across loop wraps: measured {f_meas:.1f} Hz vs expected {f_exp:.1f} Hz ({cents_err:+.1f}c)",
            )
        # Strictly ascending from t=0.25s..1.50s (no reset at loop wraps!) and descending 1.50s..2.25s
        for i in range(5):
            self.assertGreater(measured[i + 1], measured[i] + 25.0)
        for i in range(5, len(measured) - 1):
            self.assertLess(measured[i + 1], measured[i] - 20.0)

        # 2. Continuous pitch curve across explicit loop wraps inside mid-piece tempo_map and bus(fx=...)
        session.reset()
        use_bpm(120)
        sleep(1.0)  # t = 0.5s
        with tempo_map([(0, 60), (4, 60)]):
            with bus("glide_bus", fx=fx("lpf", cutoff=8000)):
                sample_instrument(
                    short_dir,
                    [(0.0, "A4"), (2.0, "E5")],
                    loop_start=0.10,
                    loop_end=0.40,
                    loop_crossfade=0.04,
                    sustain=2.0,
                    release=0.1,
                    amp=0.75,
                )
        ev_tm = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_tm.start_time, 0.5, places=4)
        self.assertEqual(ev_tm.bus, "glide_bus")
        v_tm = _SampleVoice(ev_tm, 0, sr)
        tm_l = np.zeros(v_tm.total_frames, dtype=np.float64)
        tm_r = np.zeros(v_tm.total_frames, dtype=np.float64)
        v_tm.mix_into(tm_l, tm_r, 0)
        f_tm_early = _measure_hz_at(tm_l, 0.25)
        f_tm_mid = _measure_hz_at(tm_l, 1.00)
        f_tm_late = _measure_hz_at(tm_l, 1.75)
        self.assertGreater(f_tm_mid, f_tm_early + 60.0)
        self.assertGreater(f_tm_late, f_tm_mid + 60.0)

        # 3. _update_loop_warning accounts for rate_env with explicit (loop_start, loop_end)
        long_dir = os.path.join(self.tmp.name, "pitch_curve_loop_long")
        os.makedirs(long_dir, exist_ok=True)
        self._write_sine_wav(os.path.join(long_dir, "A4.wav"), freq=440.0, duration=2.0, sr=sr)

        # 3a. Explicit [0.20, 0.80] (raw 0.60s >= 0.50s): steady at rate=1.0 -> 0 warning;
        #     upward pitch curve A4->A5 (~1.93x avg rate) shrinks eff_loop_span to ~0.31s (< 0.50s) -> warns!
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(long_dir, "A4", loop_start=0.20, loop_end=0.80, sustain=3.0, release=0.1)
        self.assertEqual([w for w in session.warnings if "loop=True repeats sample" in w], [], session.warnings)

        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(
            long_dir,
            [(0.0, "A4"), (0.2, "A5"), (3.0, "A5")],
            loop_start=0.20,
            loop_end=0.80,
            sustain=3.0,
            release=0.1,
        )
        w_up = [w for w in session.warnings if "loop=True repeats sample" in w]
        self.assertEqual(len(w_up), 1, session.warnings)
        self.assertIn("short loop span", w_up[0])
        self.assertIn("explicit loop window 0.20..0.80s", w_up[0])

        # 3b. Explicit [0.10, 0.50] (raw 0.40s < 0.50s): rate=1.0 warns at sustain=2.1 (4.0x);
        #     downward pitch curve A4->A3 (~0.52x avg rate) stretches eff_loop_span > 0.50s & < 3x -> 0 warning!
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(long_dir, "A4", loop_start=0.10, loop_end=0.50, sustain=2.1, release=0.1)
        self.assertEqual(len([w for w in session.warnings if "loop=True repeats sample" in w]), 1, session.warnings)

        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(
            long_dir,
            [(0.0, "A4"), (0.1, "A3"), (2.1, "A3")],
            loop_start=0.10,
            loop_end=0.50,
            sustain=2.1,
            release=0.1,
        )
        self.assertEqual([w for w in session.warnings if "loop=True repeats sample" in w], [], session.warnings)

        # 3c. Mid-piece tempo_map accelerando clears an initially-triggered rate_env explicit-loop warning
        script_re = os.path.join(self.tmp.name, "rate_env_loop_retime.py")
        with open(script_re, "w", encoding="utf-8") as fh:
            fh.write(
                "from monochord import *\n"
                "with run_track(output_wav=None, play_after=False):\n"
                "    use_bpm(60)\n"
                "    @in_thread\n"
                "    def _part():\n"
                f"        sample_instrument({long_dir!r}, [(0.0, 'A4'), (0.2, 'A5'), (2.5, 'A5')],\n"
                "                          loop_start=0.20, loop_end=0.80, sustain=2.5, release=0.1)\n"
                "    with tempo_map([(0, 240), (4, 240)]):\n"
                "        sleep(4.0)\n"
            )
        rep_re = check_script(script_re, analyze_audio=False)
        self.assertTrue(rep_re["ok"], rep_re)
        self.assertEqual(
            [w for w in rep_re["warnings"] if "loop=True repeats sample" in w],
            [],
            rep_re["warnings"],
        )

    def test_explicit_loop_validation_check_and_render_parity(self):
        from monochord.check import check_script
        from monochord.render import render_script

        sr = 44100
        wav_path = os.path.join(self.tmp.name, "parity_val_05s.wav")
        self._write_sine_wav(wav_path, freq=261.63, duration=0.5, sr=sr)
        inst_dir = os.path.join(self.tmp.name, "parity_val_inst")
        os.makedirs(inst_dir, exist_ok=True)
        self._write_sine_wav(os.path.join(inst_dir, "C4.wav"), freq=261.63, duration=0.5, sr=sr)

        invalid_calls = [
            ("sample_single_start_oob", f"sample({wav_path!r}, loop=True, loop_start=0.7, sustain=1.0)"),
            ("sample_single_end_oob", f"sample({wav_path!r}, loop=True, loop_end=0.8, sustain=1.0)"),
            ("sample_single_start_at_end", f"sample({wav_path!r}, loop=True, loop_start=0.5, sustain=1.0)"),
            ("sample_inverted", f"sample({wav_path!r}, loop=True, loop_start=0.4, loop_end=0.1, sustain=1.0)"),
            ("sample_equal", f"sample({wav_path!r}, loop=True, loop_start=0.25, loop_end=0.25, sustain=1.0)"),
            ("sample_outside_slice_lo", f"sample({wav_path!r}, loop=True, start=0.2, finish=0.8, loop_start=0.05, loop_end=0.3, sustain=1.0)"),
            ("sample_outside_slice_hi", f"sample({wav_path!r}, loop=True, start=0.2, finish=0.8, loop_start=0.2, loop_end=0.45, sustain=1.0)"),
            ("sample_loop_false", f"sample({wav_path!r}, loop=False, loop_start=0.1, loop_end=0.4, sustain=1.0)"),
            ("sample_loop_end_zero", f"sample({wav_path!r}, loop=True, loop_end=0.0, sustain=1.0)"),
            ("sample_nan", f"sample({wav_path!r}, loop=True, loop_start=float('nan'), sustain=1.0)"),
            ("sample_inf", f"sample({wav_path!r}, loop=True, loop_end=float('inf'), sustain=1.0)"),
            ("sample_bool", f"sample({wav_path!r}, loop=True, loop_start=True, sustain=1.0)"),
            ("inst_loop_false", f"sample_instrument({inst_dir!r}, 'C4', loop=False, loop_start=0.1, loop_end=0.4, sustain=1.0)"),
            ("inst_loop_end_zero", f"sample_instrument({inst_dir!r}, 'C4', loop_end=0.0, sustain=1.0)"),
            ("inst_inverted", f"sample_instrument({inst_dir!r}, 'C4', loop_start=0.4, loop_end=0.1, sustain=1.0)"),
            ("inst_single_end_oob", f"sample_instrument({inst_dir!r}, 'C4', loop_end=0.9, sustain=1.0)"),
            ("inst_outside_slice", f"sample_instrument({inst_dir!r}, 'C4', start=0.2, finish=0.8, loop_start=0.05, loop_end=0.3, sustain=1.0)"),
            ("inst_nan", f"sample_instrument({inst_dir!r}, 'C4', loop_end=float('nan'), sustain=1.0)"),
            ("inst_inf", f"sample_instrument({inst_dir!r}, 'C4', loop_start=float('inf'), sustain=1.0)"),
            ("inst_bool", f"sample_instrument({inst_dir!r}, 'C4', loop_end=False, sustain=1.0)"),
        ]

        out_wav = os.path.join(self.tmp.name, "parity_val_out.wav")
        for label, call_expr in invalid_calls:
            with self.subTest(case=label):
                sp = os.path.join(self.tmp.name, f"val_{label}.py")
                with open(sp, "w", encoding="utf-8") as fh:
                    fh.write(
                        "from monochord import *\n"
                        f"with run_track({out_wav!r}, play_after=False):\n"
                        "    use_bpm(60)\n"
                        f"    {call_expr}\n"
                    )
                chk = check_script(sp, analyze_audio=False)
                ren = render_script(sp, output=out_wav, lufs=False, no_midi=True, no_backup=True)
                self.assertFalse(chk["ok"], f"{label}: check_script unexpectedly succeeded")
                self.assertFalse(ren["ok"], f"{label}: render_script unexpectedly succeeded")
                self.assertEqual(chk["errors"][0]["type"], "ValueError", chk["errors"])
                self.assertEqual(ren["errors"][0]["type"], "ValueError", ren["errors"])
                self.assertEqual(chk["errors"][0]["message"], ren["errors"][0]["message"])
                self.assertIn("loop_", chk["errors"][0]["message"])

    def test_duplicate_default_regions_no_crossfade_and_warning(self):
        """Three unlabelled files at C4 pick one deterministically without crossfade and emit one warning."""
        import io
        import json
        import sys
        from monochord.check import check_script
        from monochord.cli import main as cli_main
        from monochord.project import Project

        proj_dir = os.path.join(self.tmp.name, "rr_proj")
        rr_dir = os.path.join(proj_dir, "samples", "choir_rr")
        os.makedirs(rr_dir, exist_ok=True)
        for fname in ("C4_r1.wav", "C4_r2.wav", "C4_r3.wav"):
            self._write_sine_wav(os.path.join(rr_dir, fname), freq=261.63, duration=0.1)

        inst_map = get_sample_instrument(rr_dir)
        # select_xfade and select must pick a single deterministic region for any velocity (no crossfade)
        for vel in (0.0, 0.3, 0.5, 0.85, 1.0, "pp", "mf", "ff"):
            xf_layers, shift = inst_map.select_xfade(60, velocity=vel)
            self.assertEqual(len(xf_layers), 1, f"vel={vel!r}: expected single region, got {xf_layers}")
            self.assertAlmostEqual(xf_layers[0][1], 1.0)
            self.assertEqual(os.path.basename(xf_layers[0][0].filepath), "C4_r1.wav")
            self.assertAlmostEqual(shift, 0.0)
            sel_reg, sel_shift = inst_map.select(60, velocity=vel)
            self.assertEqual(os.path.basename(sel_reg.filepath), "C4_r1.wav")
            self.assertAlmostEqual(sel_shift, 0.0)

        # Calling sample_instrument 20 times in a script warns once per folder+issue (dry-run & --audio)
        sp = os.path.join(proj_dir, "song.py")
        with open(sp, "w", encoding="utf-8") as fh:
            fh.write(
                "from monochord import *\n"
                "with run_track('render/out.wav', play_after=False):\n"
                "    use_bpm(120)\n"
                "    for i in range(20):\n"
                f"        sample_instrument({rr_dir!r}, 'C4', velocity=0.3, loop=False, amp=0.3)\n"
                "        sleep(0.1)\n"
            )
        for analyze in (False, True):
            rep = check_script(sp, analyze_audio=analyze)
            self.assertTrue(rep["ok"], rep["errors"])
            map_warns = [w for w in rep["warnings"] if "unlabelled" in w]
            self.assertEqual(len(map_warns), 1, f"analyze={analyze}: {rep['warnings']}")
            w = map_warns[0]
            self.assertIn("choir_rr", w)
            self.assertIn("C4", w)
            self.assertIn("C4_r1.wav", w)
            self.assertIn("C4_r2.wav", w)
            self.assertIn("C4_r3.wav", w)
            self.assertIn("rename", w)

        # monochord inspect (JSON and Markdown text) emits the warning cleanly
        manifest = Project(proj_dir).inspect(analyze_audio=False)
        self.assertEqual(len(manifest["instruments"]), 1)
        inst_warns = manifest["instruments"][0]["warnings"]
        self.assertEqual(len(inst_warns), 1, inst_warns)
        self.assertIn("choir_rr", inst_warns[0])
        self.assertIn("C4", inst_warns[0])
        self.assertIn("C4_r1.wav", inst_warns[0])
        self.assertIn("C4_r2.wav", inst_warns[0])
        self.assertIn("C4_r3.wav", inst_warns[0])
        self.assertIn("rename", inst_warns[0])

        for cli_args, is_json in (
            (["inspect", proj_dir, "--json", "--no-audio-analysis"], True),
            (["inspect", proj_dir, "--no-audio-analysis"], False),
        ):
            buf = io.StringIO()
            old_stdout = sys.stdout
            try:
                sys.stdout = buf
                rc = cli_main(cli_args)
            finally:
                sys.stdout = old_stdout
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            if is_json:
                parsed = json.loads(out)
                self.assertEqual(len(parsed["instruments"][0]["warnings"]), 1)
            else:
                self.assertIn("Warning", out)
                self.assertIn("choir_rr", out)
                self.assertIn("C4_r1.wav", out)

    def test_duplicate_default_regions_lists_at_most_three_files(self):
        """More than 3 unlabelled files at one pitch lists at most 3 filenames in the warning."""
        many_dir = os.path.join(self.tmp.name, "many_rr")
        os.makedirs(many_dir, exist_ok=True)
        for i in range(1, 6):
            self._write_sine_wav(os.path.join(many_dir, f"C4_r{i}.wav"), freq=261.63, duration=0.1)

        inst_map = get_sample_instrument(many_dir)
        warns = inst_map.mapping_warnings()
        self.assertEqual(len(warns), 1, warns)
        w = warns[0]
        self.assertIn("many_rr", w)
        self.assertIn("C4", w)
        self.assertIn("C4_r1.wav", w)
        self.assertIn("C4_r2.wav", w)
        self.assertIn("C4_r3.wav", w)
        self.assertNotIn("C4_r4.wav", w)
        self.assertNotIn("C4_r5.wav", w)
        self.assertIn("+2 more", w)

    def test_parsed_root_below_midi_12_warns_in_check_and_inspect(self):
        """Index-numbered filenames with parsed root < MIDI 12 warn in both check and inspect."""
        import io
        import json
        import sys
        from monochord.check import check_script
        from monochord.cli import main as cli_main
        from monochord.project import Project

        proj_dir = os.path.join(self.tmp.name, "idx_proj")
        idx_dir = os.path.join(proj_dir, "samples", "choir_idx")
        os.makedirs(idx_dir, exist_ok=True)
        for fname in (
            "mc_att_ah_f_1_01_r1_a.wav",
            "mc_att_ah_f_1_02_r1_a.wav",
            "mc_att_ah_f_1_03_r1_a.wav",
            "mc_att_ah_f_1_04_r1_a.wav",
        ):
            self._write_sine_wav(os.path.join(idx_dir, fname), freq=261.63, duration=0.1)

        sp = os.path.join(proj_dir, "song.py")
        with open(sp, "w", encoding="utf-8") as fh:
            fh.write(
                "from monochord import *\n"
                "with run_track('render/out.wav', play_after=False):\n"
                "    use_bpm(120)\n"
                "    for _ in range(5):\n"
                f"        sample_instrument({idx_dir!r}, 'C4', loop=False, amp=0.3)\n"
                "        sleep(0.25)\n"
            )
        rep = check_script(sp, analyze_audio=False)
        self.assertTrue(rep["ok"], rep["errors"])
        low_warns = [w for w in rep["warnings"] if "below MIDI 12" in w]
        self.assertEqual(len(low_warns), 1, rep["warnings"])
        w = low_warns[0]
        self.assertIn("choir_idx", w)
        self.assertIn("MIDI 1", w)
        self.assertIn("mc_att_ah_f_1_01_r1_a.wav", w)
        self.assertIn("mc_att_ah_f_1_02_r1_a.wav", w)
        self.assertIn("mc_att_ah_f_1_03_r1_a.wav", w)
        self.assertNotIn("mc_att_ah_f_1_04_r1_a.wav", w)
        self.assertIn("rename", w)

        # Direct-folder inspect warns on index-numbered filenames (JSON and Markdown text)
        manifest = Project(idx_dir).inspect(analyze_audio=False)
        self.assertEqual(len(manifest["instruments"]), 1)
        i_warns = [m for m in manifest["instruments"][0]["warnings"] if "below MIDI 12" in m]
        self.assertEqual(len(i_warns), 1, manifest["instruments"][0]["warnings"])
        self.assertIn("choir_idx", i_warns[0])
        self.assertIn("MIDI 1", i_warns[0])
        self.assertIn("mc_att_ah_f_1_01_r1_a.wav", i_warns[0])
        self.assertNotIn("mc_att_ah_f_1_04_r1_a.wav", i_warns[0])
        self.assertIn("rename", i_warns[0])

        buf_json = io.StringIO()
        buf_md = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = buf_json
            self.assertEqual(cli_main(["inspect", idx_dir, "--json", "--no-audio-analysis"]), 0)
            sys.stdout = buf_md
            self.assertEqual(cli_main(["inspect", idx_dir, "--no-audio-analysis"]), 0)
        finally:
            sys.stdout = old_stdout
        parsed = json.loads(buf_json.getvalue())
        self.assertTrue(
            any("below MIDI 12" in m for m in parsed["instruments"][0]["warnings"])
        )
        md_out = buf_md.getvalue()
        self.assertIn("Warning", md_out)
        self.assertIn("below MIDI 12", md_out)

        # Project-level inspect also warns on pitched instrument folders with parsed root < MIDI 12 (e.g. 01_f.wav)
        low_proj_dir = os.path.join(self.tmp.name, "low_midi_proj")
        low_inst_dir = os.path.join(low_proj_dir, "samples", "low_organ")
        os.makedirs(low_inst_dir, exist_ok=True)
        self._write_sine_wav(os.path.join(low_inst_dir, "01_f.wav"), freq=261.63, duration=0.1)
        low_manifest = Project(low_proj_dir).inspect(analyze_audio=False)
        self.assertEqual(len(low_manifest["instruments"]), 1)
        low_i_warns = [m for m in low_manifest["instruments"][0]["warnings"] if "below MIDI 12" in m]
        self.assertEqual(len(low_i_warns), 1, low_manifest["instruments"][0]["warnings"])
        self.assertIn("low_organ", low_i_warns[0])
        self.assertIn("MIDI 1", low_i_warns[0])
        self.assertIn("01_f.wav", low_i_warns[0])

    def test_unpitched_drum_folder_not_misclassified_by_inspect(self):
        """Unpitched drum one-shot folders stay in audio assets with zero instrument warnings."""
        from monochord.project import Project

        proj_dir = os.path.join(self.tmp.name, "drum_proj")
        drums_dir = os.path.join(proj_dir, "samples", "drums")
        os.makedirs(drums_dir, exist_ok=True)
        drum_files = (
            "kick_01.wav",
            "snare_f_01.wav",
            "snare_soft_01.wav",
            "snare_hard_01.wav",
            "snare_v1_01.wav",
            "snare_v2_01.wav",
        )
        for fname in drum_files:
            self._write_sine_wav(os.path.join(drums_dir, fname), freq=120.0, duration=0.1)

        manifest = Project(proj_dir).inspect(analyze_audio=False)
        self.assertEqual(manifest["instruments"], [])
        audio_names = sorted(a["name"] for a in manifest["audio"])
        self.assertEqual(audio_names, sorted(drum_files))

    def test_duplicate_default_regions_sustain_and_release_same_pitch_counts_as_one_pitch(self):
        """Duplicate default regions in both sustain and release at the same pitch report 1 pitch, not 2."""
        both_dir = os.path.join(self.tmp.name, "both_dup")
        os.makedirs(both_dir, exist_ok=True)
        for fname in ("C4_r1.wav", "C4_r2.wav", "C4_rel_r1.wav", "C4_rel_r2.wav"):
            self._write_sine_wav(os.path.join(both_dir, fname), freq=261.63, duration=0.1)

        warns = get_sample_instrument(both_dir).mapping_warnings()
        self.assertEqual(len(warns), 1, warns)
        self.assertNotIn("2 pitches", warns[0])
        self.assertIn("pitch C4 (MIDI 60)", warns[0])

    def test_normal_multi_velocity_folder_no_mapping_warning_and_crossfades(self):
        """Normal multi-velocity folders (C4_p.wav, C4_f.wav) do not warn and crossfade normally."""
        from monochord.check import check_script
        from monochord.project import Project

        proj_dir = os.path.join(self.tmp.name, "normal_vel_proj")
        vel_dir = os.path.join(proj_dir, "samples", "piano_vel")
        os.makedirs(vel_dir, exist_ok=True)
        self._write_sine_wav(os.path.join(vel_dir, "C4_p.wav"), freq=261.63, duration=0.1)
        self._write_sine_wav(os.path.join(vel_dir, "C4_f.wav"), freq=261.63, duration=0.1)

        inst_map = get_sample_instrument(vel_dir)
        self.assertEqual(inst_map.mapping_warnings(), [])
        xf_layers, shift = inst_map.select_xfade(60, velocity=0.5)
        self.assertEqual(len(xf_layers), 2)
        self.assertAlmostEqual(shift, 0.0)
        self.assertAlmostEqual(xf_layers[0][1] ** 2 + xf_layers[1][1] ** 2, 1.0, places=6)

        sp = os.path.join(proj_dir, "song.py")
        with open(sp, "w", encoding="utf-8") as fh:
            fh.write(
                "from monochord import *\n"
                "with run_track('render/out.wav', play_after=False):\n"
                "    use_bpm(120)\n"
                f"    sample_instrument({vel_dir!r}, 'C4', velocity=0.5, loop=False, amp=0.3)\n"
                "    sleep(0.5)\n"
            )
        rep = check_script(sp, analyze_audio=False)
        self.assertTrue(rep["ok"], rep["errors"])
        self.assertEqual(rep["warnings"], [])

        manifest = Project(proj_dir).inspect(analyze_audio=False)
        self.assertEqual(len(manifest["instruments"]), 1)
        self.assertEqual(manifest["instruments"][0]["warnings"], [])


class TestSampleInstrumentRegionLists(unittest.TestCase):
    """Tests for Priority 2: region lists and .json manifests in sample_instrument() and inspect."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        clear_sample_cache()
        get_session().reset()

    def tearDown(self):
        clear_sample_cache()
        get_session().reset()
        self.tmp.cleanup()

    @staticmethod
    def _write_sine_wav(path: str, freq: float = 261.63, duration: float = 0.25, amp: float = 0.5, sr: int = 44100) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        n = int(round(duration * sr))
        t = np.arange(n, dtype=np.float64) / float(sr)
        sig = amp * np.sin(2.0 * np.pi * freq * t)
        pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype("<i2")
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

    def test_region_list_and_json_match_folder_byte_identical(self):
        import json

        inst_dir = os.path.join(self.tmp.name, "piano_folder")
        self._write_sine_wav(os.path.join(inst_dir, "C4_p.wav"), freq=261.63, duration=0.2, amp=0.25)
        self._write_sine_wav(os.path.join(inst_dir, "C4_f.wav"), freq=261.63, duration=0.2, amp=0.6)
        self._write_sine_wav(os.path.join(inst_dir, "G4_p.wav"), freq=392.00, duration=0.2, amp=0.25)
        self._write_sine_wav(os.path.join(inst_dir, "G4_f.wav"), freq=392.00, duration=0.2, amp=0.6)
        self._write_sine_wav(os.path.join(inst_dir, "C4_rel.wav"), freq=180.0, duration=0.1, amp=0.3)

        regions = [
            {"file": os.path.join(inst_dir, "C4_p.wav"), "root": 60, "velocity": "p"},
            {"file": os.path.join(inst_dir, "C4_f.wav"), "root": 60, "velocity": "f"},
            {"file": os.path.join(inst_dir, "G4_p.wav"), "root": 67, "velocity": "p"},
            {"file": os.path.join(inst_dir, "G4_f.wav"), "root": 67, "velocity": "f"},
            {"file": os.path.join(inst_dir, "C4_rel.wav"), "root": 60, "release": True},
        ]

        # Put .json in a sibling directory and use relative paths to verify resolution against JSON's parent dir
        json_dir = os.path.join(self.tmp.name, "manifests")
        os.makedirs(json_dir, exist_ok=True)
        json_path = os.path.join(json_dir, "piano.json")
        json_regions = [
            {"file": "../piano_folder/C4_p.wav", "root": 60, "velocity": "p"},
            {"file": "../piano_folder/C4_f.wav", "root": 60, "velocity": "f"},
            {"file": "../piano_folder/G4_p.wav", "root": 67, "velocity": "p"},
            {"file": "../piano_folder/G4_f.wav", "root": 67, "velocity": "f"},
            {"file": "../piano_folder/C4_rel.wav", "root": 60, "release": True},
        ]
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(json_regions, fh)

        def _render(source, out_name):
            from monochord import use_random_seed
            out_wav = os.path.join(self.tmp.name, out_name)
            with run_track(out_wav, play_after=False):
                use_random_seed(42)
                use_bpm(120)
                sample_instrument(source, "C4", velocity=0.5, loop=False, sustain=0.15, release=0.05, amp=0.4)
                sleep(0.25)
                sample_instrument(source, "E4", velocity="f", loop=False, sustain=0.15, release=0.05, amp=0.4)
                sleep(0.25)
            with open(out_wav, "rb") as fh:
                return fh.read()

        bytes_folder = _render(inst_dir, "out_folder.wav")
        bytes_list = _render(regions, "out_list.wav")
        bytes_json = _render(json_path, "out_json.wav")

        self.assertGreater(len(bytes_folder), 44)
        self.assertEqual(bytes_list, bytes_folder)
        self.assertEqual(bytes_json, bytes_folder)

    def test_fractional_root_rate_shift_and_warning_threshold(self):
        wav_path = os.path.join(self.tmp.name, "take_01.wav")
        self._write_sine_wav(wav_path, freq=261.63, duration=0.2)

        # Fractional root 59.85 playing C4 (60) -> rate = 2 ** (0.15 / 12)
        session = get_session()
        session.reset()
        session.warnings.clear()
        use_bpm(120)
        sample_instrument([{"file": wav_path, "root": 59.85}], "C4", loop=False, amp=0.3)
        ev = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev.rate, 2.0 ** (0.15 / 12.0), places=7)
        self.assertEqual(session.warnings, [])

        # root=59.85, target=63.4 -> shift = +3.55 > 3.5 -> warns
        session.reset()
        session.warnings.clear()
        use_bpm(120)
        sample_instrument([{"file": wav_path, "root": 59.85}], 63.4, loop=False, amp=0.3)
        self.assertEqual(len(session.warnings), 1, session.warnings)
        self.assertIn("pitch shift +3.5", session.warnings[0].replace("+3.6", "+3.5"))
        self.assertIn("59.85", session.warnings[0])

        # root=60.2, target=63.6 -> shift = +3.40 <= 3.5 -> no warning
        session.reset()
        session.warnings.clear()
        use_bpm(120)
        sample_instrument([{"file": wav_path, "root": 60.2}], 63.6, loop=False, amp=0.3)
        self.assertEqual(session.warnings, [])

    def test_per_region_loop_bounds_override_and_midi_velocity(self):
        wav_lo = os.path.join(self.tmp.name, "vel40.wav")
        wav_hi = os.path.join(self.tmp.name, "vel110.wav")
        self._write_sine_wav(wav_lo, freq=261.63, duration=0.3, amp=0.25)
        self._write_sine_wav(wav_hi, freq=261.63, duration=0.3, amp=0.65)

        regions_with_loop = [
            {"file": wav_lo, "root": 60, "velocity": 40, "loop_start": 0.05, "loop_end": 0.18},
            {"file": wav_hi, "root": 60, "velocity": 110, "loop_start": 0.06, "loop_end": 0.20},
        ]
        regions_no_loop = [
            {"file": wav_lo, "root": 60, "velocity": 40},
            {"file": wav_hi, "root": 60, "velocity": 110},
        ]

        # Per-region loop bounds match explicit caller loop_start/loop_end byte-for-byte
        from monochord import use_random_seed
        out_region = os.path.join(self.tmp.name, "loop_region.wav")
        out_explicit = os.path.join(self.tmp.name, "loop_explicit.wav")
        with run_track(out_region, play_after=False):
            use_random_seed(7)
            use_bpm(120)
            sample_instrument(regions_with_loop, "C4", velocity=40, sustain=0.8, release=0.05, amp=0.4)
            sleep(0.9)
        with run_track(out_explicit, play_after=False):
            use_random_seed(7)
            use_bpm(120)
            sample_instrument(
                regions_no_loop, "C4", velocity=40, loop_start=0.05, loop_end=0.18, sustain=0.8, release=0.05, amp=0.4
            )
            sleep(0.9)
        with open(out_region, "rb") as f1, open(out_explicit, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

        # Caller loop_start/loop_end overrides per-region bounds; loop=False disables looping cleanly
        session = get_session()
        session.reset()
        use_bpm(120)
        sample_instrument(regions_with_loop, "C4", velocity=40, loop_start=0.08, loop_end=0.22, sustain=0.5)
        ev_override = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_override.loop_start, 0.08, places=6)
        self.assertAlmostEqual(ev_override.loop_end, 0.22, places=6)

        sample_instrument(regions_with_loop, "C4", velocity=40, loop=False, release=0.1)
        ev_noloop = session.backend.sample_events[-1]
        self.assertFalse(ev_noloop.loop)
        self.assertIsNone(ev_noloop.loop_start)

        # Numeric MIDI velocity crossfade (75 is halfway between 40 and 110) with per-region loops on both layers
        sample_instrument(regions_with_loop, "C4", velocity=75, sustain=0.5)
        ev_xf = session.backend.sample_events[-1]
        self.assertIsNotNone(ev_xf.xfade_sample_path)
        self.assertAlmostEqual(ev_xf.xfade_gain_primary ** 2 + ev_xf.xfade_gain_secondary ** 2, 1.0, places=6)
        self.assertIsNotNone(ev_xf.loop_start)
        self.assertIsNotNone(ev_xf.xfade_loop_start)

    def test_region_list_validation_errors_name_entry_index(self):
        import json

        wav_ok = os.path.join(self.tmp.name, "ok.wav")
        self._write_sine_wav(wav_ok, freq=261.63, duration=0.2)

        # Unknown key
        with self.assertRaises(ValueError) as ctx:
            get_sample_instrument([{"file": wav_ok, "root": 60}, {"file": wav_ok, "root": 62, "bogus": 1}])
        self.assertIn("region[1]", str(ctx.exception))
        self.assertIn("bogus", str(ctx.exception))

        # Missing required keys
        with self.assertRaises(ValueError) as ctx:
            get_sample_instrument([{"root": 60}])
        self.assertIn("region[0]", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            get_sample_instrument([{"file": wav_ok}])
        self.assertIn("region[0]", str(ctx.exception))

        # Missing file
        with self.assertRaises(FileNotFoundError) as ctx:
            get_sample_instrument([{"file": wav_ok, "root": 60}, {"file": "does_not_exist.wav", "root": 62}])
        self.assertIn("region[1]", str(ctx.exception))

        # Duplicate (root, velocity) pairs
        for dup_list in (
            [{"file": wav_ok, "root": 60}, {"file": wav_ok, "root": 60}],
            [{"file": wav_ok, "root": 60, "velocity": "mf"}, {"file": wav_ok, "root": 60, "velocity": "mf"}],
            [{"file": wav_ok, "root": 60, "velocity": "pp"}, {"file": wav_ok, "root": 60, "velocity": "soft"}],
            [{"file": wav_ok, "root": 60, "velocity": 64}, {"file": wav_ok, "root": 60, "velocity": 64}],
            [{"file": wav_ok, "root": 60, "release": True}, {"file": wav_ok, "root": 60, "release": True}],
        ):
            with self.assertRaises(ValueError) as ctx:
                get_sample_instrument(dup_list)
            self.assertIn("region[1]", str(ctx.exception))
            self.assertIn("duplicate", str(ctx.exception).lower())

        # Same (root, velocity) with release=False vs release=True is valid
        inst_both = get_sample_instrument(
            [{"file": wav_ok, "root": 60, "release": False}, {"file": wav_ok, "root": 60, "release": True}]
        )
        self.assertEqual(len(inst_both.regions), 1)
        self.assertEqual(len(inst_both.release_regions), 1)

        # Bad root values
        for bad_root in (float("nan"), float("inf"), float("-inf"), True, False, "C4", -1, 128, None):
            with self.subTest(bad_root=bad_root):
                with self.assertRaises(ValueError) as ctx:
                    get_sample_instrument([{"file": wav_ok, "root": bad_root}])
                self.assertIn("region[0]", str(ctx.exception))

        # Bad velocity values
        for bad_vel in ("loudest", True, 0, -5, 128, float("nan"), []):
            with self.subTest(bad_vel=bad_vel):
                with self.assertRaises(ValueError) as ctx:
                    get_sample_instrument([{"file": wav_ok, "root": 60, "velocity": bad_vel}])
                self.assertIn("region[0]", str(ctx.exception))

        # Bad release values
        for bad_rel in (1, 0, "true", []):
            with self.subTest(bad_rel=bad_rel):
                with self.assertRaises(ValueError) as ctx:
                    get_sample_instrument([{"file": wav_ok, "root": 60, "release": bad_rel}])
                self.assertIn("region[0]", str(ctx.exception))

        # Bad loop_start / loop_end values
        for bad_loop in (
            {"loop_start": -0.1},
            {"loop_end": 0.0},
            {"loop_start": 0.1, "loop_end": 0.1},
            {"loop_start": 0.15, "loop_end": 0.05},
            {"loop_start": True},
            {"loop_end": "0.1"},
            {"loop_start": float("inf")},
        ):
            with self.subTest(bad_loop=bad_loop):
                with self.assertRaises(ValueError) as ctx:
                    get_sample_instrument([{"file": wav_ok, "root": 60, **bad_loop}])
                self.assertIn("region[0]", str(ctx.exception))

        # Empty list, non-dict entry, wrong top-level type
        with self.assertRaises(ValueError):
            get_sample_instrument([])
        with self.assertRaises(ValueError) as ctx:
            get_sample_instrument(["not_a_dict"])  # type: ignore[list-item]
        self.assertIn("region[0]", str(ctx.exception))
        with self.assertRaises(TypeError):
            get_sample_instrument(123)  # type: ignore[arg-type]

        # Malformed JSON & non-list JSON
        bad_json = os.path.join(self.tmp.name, "bad.json")
        with open(bad_json, "w", encoding="utf-8") as fh:
            fh.write("{not valid json")
        with self.assertRaises(ValueError):
            get_sample_instrument(bad_json)

        obj_json = os.path.join(self.tmp.name, "obj.json")
        with open(obj_json, "w", encoding="utf-8") as fh:
            json.dump({"file": wav_ok, "root": 60}, fh)
        with self.assertRaises(ValueError):
            get_sample_instrument(obj_json)

    def test_inspect_json_region_list_cli_and_project(self):
        import io
        import json
        from contextlib import redirect_stderr, redirect_stdout
        from monochord.cli import main as cli_main
        from monochord.project import Project

        proj_dir = os.path.join(self.tmp.name, "proj_json")
        raw_dir = os.path.join(proj_dir, "samples", "raw_takes")
        self._write_sine_wav(os.path.join(raw_dir, "take_01.wav"), freq=261.63, duration=0.25, amp=0.4)
        self._write_sine_wav(os.path.join(raw_dir, "take_02.wav"), freq=392.00, duration=0.25, amp=0.4)
        self._write_sine_wav(os.path.join(raw_dir, "take_rel.wav"), freq=200.00, duration=0.10, amp=0.2)

        inst_json = os.path.join(proj_dir, "samples", "choir.json")
        with open(inst_json, "w", encoding="utf-8") as fh:
            json.dump(
                [
                    {"file": "raw_takes/take_01.wav", "root": 59.85, "velocity": "mf", "loop_start": 0.05, "loop_end": 0.18},
                    {"file": "raw_takes/take_02.wav", "root": 67.0, "velocity": "mf"},
                    {"file": "raw_takes/take_rel.wav", "root": 60.0, "release": True},
                ],
                fh,
            )

        # Unrelated JSON files in the project must NOT be misclassified as region lists
        with open(os.path.join(proj_dir, "package.json"), "w", encoding="utf-8") as fh:
            json.dump({"name": "not-an-instrument", "version": "1.0.0"}, fh)
        with open(os.path.join(proj_dir, "list.json"), "w", encoding="utf-8") as fh:
            json.dump([1, 2, 3], fh)

        # 1. CLI: monochord inspect path/to/choir.json --json
        buf_out = io.StringIO()
        with redirect_stdout(buf_out):
            rc = cli_main(["inspect", inst_json, "--json"])
        self.assertEqual(rc, 0)
        cli_data = json.loads(buf_out.getvalue())
        self.assertEqual(cli_data["counts"]["instruments"], 1)
        inst_summary = cli_data["instruments"][0]
        self.assertEqual(inst_summary["name"], "choir")
        self.assertEqual(inst_summary["sample_count"], 2)
        self.assertEqual(inst_summary["release_sample_count"], 1)
        self.assertEqual(inst_summary["root_notes"], [59.85, 67])
        self.assertEqual(inst_summary["velocity_layers"], ["mf"])
        self.assertAlmostEqual(inst_summary["regions"][0]["loop_start_s"], 0.05, places=3)
        self.assertAlmostEqual(inst_summary["regions"][0]["loop_end_s"], 0.18, places=3)

        # 2. CLI: monochord inspect path/to/choir.json (Markdown)
        buf_md = io.StringIO()
        with redirect_stdout(buf_md):
            rc_md = cli_main(["inspect", inst_json])
        self.assertEqual(rc_md, 0)
        md_text = buf_md.getvalue()
        self.assertIn("## Sample Instruments", md_text)
        self.assertIn("choir", md_text)
        self.assertIn("release samples", md_text)

        # 3. CLI: invalid .json fails cleanly with exit code 2
        buf_err = io.StringIO()
        with redirect_stderr(buf_err):
            rc_bad = cli_main(["inspect", os.path.join(proj_dir, "package.json"), "--json"])
        self.assertEqual(rc_bad, 2)
        err_payload = json.loads(buf_err.getvalue())
        self.assertFalse(err_payload["ok"])

        # 4. Project.inspect() discovers choir.json and excludes unrelated JSON + already-grouped audio
        proj_data = Project(proj_dir).inspect(analyze_audio=False)
        self.assertEqual(len(proj_data["instruments"]), 1)
        self.assertEqual(proj_data["instruments"][0]["rel_path"], "samples/choir.json")
        self.assertEqual(proj_data["audio"], [])

    def test_region_list_check_and_render_agree(self):
        import json
        from monochord.check import check_script
        from monochord.render import render_script

        proj_dir = os.path.join(self.tmp.name, "proj_check_render")
        wav_a = os.path.join(proj_dir, "samples", "take_a.wav")
        wav_b = os.path.join(proj_dir, "samples", "take_b.wav")
        self._write_sine_wav(wav_a, freq=261.63, duration=0.25, amp=0.4)
        self._write_sine_wav(wav_b, freq=261.63, duration=0.25, amp=0.38)
        inst_json = os.path.join(proj_dir, "samples", "inst.json")
        with open(inst_json, "w", encoding="utf-8") as fh:
            json.dump([{"file": "take_a.wav", "root": 59.85, "velocity": "mf"}], fh)

        song_path = os.path.join(proj_dir, "song.py")
        with open(song_path, "w", encoding="utf-8") as fh:
            fh.write(
                "from monochord import *\n"
                "with run_track('render/out.wav', play_after=False):\n"
                "    use_bpm(120)\n"
                "    rr = ring([\n"
                "        [{'file': 'samples/take_a.wav', 'root': 59.85, 'velocity': 'mf'}],\n"
                "        [{'file': 'samples/take_b.wav', 'root': 60.0, 'velocity': 'mf'}],\n"
                "    ])\n"
                "    sample_instrument(rr.tick(), 'C4', velocity='mf', loop=False, release=0.15, amp=0.35)\n"
                "    sleep(0.25)\n"
                "    sample_instrument('samples/inst.json', 'D4', velocity='mf', loop=False, release=0.15, amp=0.35)\n"
                "    sleep(0.25)\n"
            )

        chk = check_script(song_path, analyze_audio=True)
        self.assertTrue(chk["ok"], chk.get("errors"))
        self.assertEqual(chk["warnings"], [])

        rnd = render_script(song_path)
        self.assertTrue(rnd["ok"], rnd.get("errors"))
        self.assertTrue(os.path.isfile(os.path.join(proj_dir, "render", "out.wav")))

    def test_crossfaded_layers_distinct_durations_and_per_region_loops(self):
        """Velocity crossfade between layers with different durations and per-region loop bounds works normally and inside a mid-piece tempo_map."""
        from monochord import use_tempo_map

        wav_long = os.path.join(self.tmp.name, "layer_long.wav")
        wav_short = os.path.join(self.tmp.name, "layer_short.wav")
        self._write_sine_wav(wav_long, freq=261.63, duration=2.0, amp=0.35)
        self._write_sine_wav(wav_short, freq=261.63, duration=0.5, amp=0.55)

        regions = [
            {"file": wav_long, "root": 60, "velocity": 40, "loop_start": 0.5, "loop_end": 1.8},
            {"file": wav_short, "root": 60, "velocity": 110, "loop_start": 0.1, "loop_end": 0.4},
        ]

        # 1. Normal playback at velocity=75 (crossfades both layers) over 4 beats at 120 BPM (2.0s)
        out_normal = os.path.join(self.tmp.name, "xfade_distinct_loops.wav")
        with run_track(out_normal, play_after=False):
            use_bpm(120)
            sample_instrument(regions, "C4", velocity=75, sustain=4.0, release=0.2, amp=0.4)
            sleep(4.2)
        self.assertTrue(os.path.isfile(out_normal))

        # 2. Inside a mid-piece tempo_map with @in_thread (exercises _retime_inst_sample + _update_loop_warning for xfade_buf)
        from monochord.check import check_script
        from monochord.render import render_script

        tm_dir = os.path.join(self.tmp.name, "xfade_tm_proj")
        os.makedirs(tm_dir, exist_ok=True)
        tm_script = os.path.join(tm_dir, "song.py")
        with open(tm_script, "w", encoding="utf-8") as fh:
            fh.write(
                "from monochord import *\n"
                f"REGIONS = {regions!r}\n"
                "with run_track('render/out.wav', play_after=False):\n"
                "    use_bpm(120)\n"
                "    @in_thread\n"
                "    def _part():\n"
                "        sleep(1.0)\n"
                "        sample_instrument(REGIONS, 'C4', velocity=75, sustain=4.0, release=0.2, amp=0.4)\n"
                "    sleep(1.0)\n"
                "    use_tempo_map([(1.0, 120), (5.0, 60)])\n"
                "    sleep(4.2)\n"
            )
        chk = check_script(tm_script, analyze_audio=False)
        self.assertTrue(chk["ok"], chk.get("errors"))
        self.assertTrue(
            any("layer_short.wav" in w and "0.10..0.40s" in w for w in chk["warnings"]),
            chk["warnings"],
        )
        self.assertFalse(any("layer_long.wav" in w for w in chk["warnings"]), chk["warnings"])
        rnd = render_script(tm_script)
        self.assertTrue(rnd["ok"], rnd.get("errors"))
        self.assertTrue(os.path.isfile(os.path.join(tm_dir, "render", "out.wav")))

    def test_folder_auto_detects_single_region_manifest_and_inspect_no_double_count(self):
        import io
        import json
        from contextlib import redirect_stdout
        from monochord import use_random_seed
        from monochord.cli import main as cli_main
        from monochord.project import Project

        proj_dir = os.path.join(self.tmp.name, "consort_proj")
        consort_dir = os.path.join(proj_dir, "samples", "reed_consort")
        self._write_sine_wav(os.path.join(consort_dir, "drone_d3.wav"), freq=146.83, duration=0.4, amp=0.4)
        self._write_sine_wav(os.path.join(consort_dir, "cantus_a3.wav"), freq=220.00, duration=0.4, amp=0.4)
        self._write_sine_wav(os.path.join(consort_dir, "altus_e4.wav"), freq=329.63, duration=0.4, amp=0.4)

        manifest_path = os.path.join(consort_dir, "regions.json")
        manifest_entries = [
            {"file": "drone_d3.wav", "root": 50.0, "velocity": "mp", "loop_start": 0.08, "loop_end": 0.30},
            {"file": "cantus_a3.wav", "root": 57.02, "velocity": "mf", "loop_start": 0.06, "loop_end": 0.28},
            {"file": "altus_e4.wav", "root": 64.0, "velocity": "f", "loop_start": 0.05, "loop_end": 0.26},
        ]
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest_entries, fh)

        # 1. get_sample_instrument(folder) loads regions.json with folder display_name
        inst_map = get_sample_instrument(consort_dir)
        self.assertEqual(inst_map.display_name, "reed_consort")
        self.assertEqual(inst_map.root_notes, (50, 57.02, 64))
        reg_a3, shift_a3 = inst_map.select(57, velocity="mf")
        self.assertAlmostEqual(reg_a3.midi_note, 57.02, places=6)
        self.assertAlmostEqual(shift_a3, -0.02, places=6)
        self.assertAlmostEqual(reg_a3.loop_start, 0.06, places=6)
        self.assertAlmostEqual(reg_a3.loop_end, 0.28, places=6)
        self.assertEqual(reg_a3.layer_label, "mf")

        # 2. sample_instrument(folder) matches explicit sample_instrument(folder/regions.json) byte-for-byte
        def _render(source, out_name):
            out_wav = os.path.join(self.tmp.name, out_name)
            with run_track(out_wav, play_after=False):
                use_random_seed(17)
                use_bpm(120)
                sample_instrument(source, "A3", velocity="mf", sustain=1.0, release=0.1, amp=0.4)
                sleep(1.1)
            with open(out_wav, "rb") as fh:
                return fh.read()

        bytes_dir = _render(consort_dir, "consort_dir.wav")
        bytes_json = _render(manifest_path, "consort_json.wav")
        self.assertGreater(len(bytes_dir), 44)
        self.assertEqual(bytes_dir, bytes_json)

        # Verify event fields when called via folder
        session = get_session()
        session.reset()
        use_bpm(120)
        sample_instrument(consort_dir, "A3", velocity="mf", sustain=1.0, release=0.1, amp=0.4)
        ev = session.backend.sample_events[-1]
        self.assertEqual(ev.instrument, "reed_consort")
        self.assertAlmostEqual(ev.rate, 2.0 ** (-0.02 / 12.0), places=7)
        self.assertAlmostEqual(ev.loop_start, 0.06, places=6)
        self.assertAlmostEqual(ev.loop_end, 0.28, places=6)

        # 3. Project.inspect() and CLI inspect --json emit ONE instrument named "reed_consort" (not "regions")
        buf_proj = io.StringIO()
        with redirect_stdout(buf_proj):
            rc = cli_main(["inspect", proj_dir, "--json"])
        self.assertEqual(rc, 0)
        proj_data = json.loads(buf_proj.getvalue())
        self.assertEqual(proj_data["counts"]["instruments"], 1)
        self.assertEqual(proj_data["audio"], [])
        inst = proj_data["instruments"][0]
        self.assertEqual(inst["name"], "reed_consort")
        self.assertEqual(inst["rel_path"], "samples/reed_consort")
        self.assertEqual(inst["root_notes"], [50, 57.02, 64])
        self.assertEqual(inst["velocity_layers"], ["mp", "mf", "f"])
        regs_by_file = {r["file"]: r for r in inst["regions"]}
        self.assertAlmostEqual(regs_by_file["cantus_a3.wav"]["midi"], 57.02, places=4)
        self.assertAlmostEqual(regs_by_file["cantus_a3.wav"]["loop_start_s"], 0.06, places=3)
        self.assertAlmostEqual(regs_by_file["cantus_a3.wav"]["loop_end_s"], 0.28, places=3)

        # 4. Direct inspection of samples/reed_consort also emits ONE instrument named "reed_consort"
        buf_dir = io.StringIO()
        with redirect_stdout(buf_dir):
            rc_dir = cli_main(["inspect", consort_dir, "--json"])
        self.assertEqual(rc_dir, 0)
        dir_data = json.loads(buf_dir.getvalue())
        self.assertEqual(dir_data["counts"]["instruments"], 1)
        self.assertEqual(dir_data["audio"], [])
        self.assertEqual(dir_data["instruments"][0]["name"], "reed_consort")
        self.assertEqual(dir_data["instruments"][0]["rel_path"], ".")
        self.assertEqual(dir_data["instruments"][0]["root_notes"], [50, 57.02, 64])

        # 5. check_script and render_script agree when song.py uses project-relative "samples/reed_consort"
        from monochord.check import check_script
        from monochord.render import render_script

        song_path = os.path.join(proj_dir, "song.py")
        with open(song_path, "w", encoding="utf-8") as fh:
            fh.write(
                "from monochord import *\n"
                "with run_track('render/out.wav', play_after=False):\n"
                "    use_bpm(120)\n"
                "    sample_instrument('samples/reed_consort', 'A3', velocity='mf', sustain=0.5, release=0.1, amp=0.4)\n"
                "    sleep(0.6)\n"
            )
        chk = check_script(song_path, analyze_audio=True)
        self.assertTrue(chk["ok"], chk.get("errors"))
        self.assertEqual(chk["warnings"], [])
        rnd = render_script(song_path)
        self.assertTrue(rnd["ok"], rnd.get("errors"))
        self.assertTrue(os.path.isfile(os.path.join(proj_dir, "render", "out.wav")))

    def test_folder_manifest_edge_cases_unpitched_unrelated_multi_and_standalone(self):
        import json
        from monochord.project import Project

        proj_dir = os.path.join(self.tmp.name, "edge_proj")

        # 1. Folder with unpitched WAVs + single non-'regions.json' manifest -> auto-detected under folder name
        custom_dir = os.path.join(proj_dir, "samples", "custom_choir")
        self._write_sine_wav(os.path.join(custom_dir, "take_01.wav"), freq=261.63, duration=0.2)
        self._write_sine_wav(os.path.join(custom_dir, "take_02.wav"), freq=392.00, duration=0.2)
        with open(os.path.join(custom_dir, "map.json"), "w", encoding="utf-8") as fh:
            json.dump(
                [
                    {"file": "take_01.wav", "root": 60.15, "velocity": "mf"},
                    {"file": "take_02.wav", "root": 67.0, "velocity": "mf"},
                ],
                fh,
            )
        # Unrelated metadata JSON alongside valid manifest must be ignored
        with open(os.path.join(custom_dir, "license.json"), "w", encoding="utf-8") as fh:
            json.dump({"license": "CC0", "author": "studio"}, fh)

        custom_map = get_sample_instrument(custom_dir)
        self.assertEqual(custom_map.display_name, "custom_choir")
        self.assertEqual(custom_map.root_notes, (60.15, 67))

        # 2. Folder with pitched WAVs + ONLY unrelated JSON files -> falls back to filename scanning cleanly
        plain_dir = os.path.join(proj_dir, "samples", "plain_bells")
        self._write_sine_wav(os.path.join(plain_dir, "C4.wav"), freq=261.63, duration=0.2)
        self._write_sine_wav(os.path.join(plain_dir, "G4.wav"), freq=392.00, duration=0.2)
        with open(os.path.join(plain_dir, "info.json"), "w", encoding="utf-8") as fh:
            json.dump({"instrument": "bells"}, fh)
        with open(os.path.join(plain_dir, "notes.json"), "w", encoding="utf-8") as fh:
            json.dump([60, 67], fh)
        with open(os.path.join(plain_dir, "broken.json"), "w", encoding="utf-8") as fh:
            fh.write("{not json")

        plain_map = get_sample_instrument(plain_dir)
        self.assertEqual(plain_map.display_name, "plain_bells")
        self.assertEqual(plain_map.root_notes, (60, 67))

        # 3. Folder with TWO region-list manifests -> get_sample_instrument(dir) raises ValueError naming both;
        #    explicit .json paths work; Project.inspect() emits both manifests without a broken folder entry
        multi_dir = os.path.join(proj_dir, "samples", "choir_multi")
        self._write_sine_wav(os.path.join(multi_dir, "C4.wav"), freq=261.63, duration=0.2)
        self._write_sine_wav(os.path.join(multi_dir, "G4.wav"), freq=392.00, duration=0.2)
        stacc_json = os.path.join(multi_dir, "staccato.json")
        sust_json = os.path.join(multi_dir, "sustain.json")
        with open(stacc_json, "w", encoding="utf-8") as fh:
            json.dump([{"file": "C4.wav", "root": 60.0}], fh)
        with open(sust_json, "w", encoding="utf-8") as fh:
            json.dump([{"file": "G4.wav", "root": 67.0, "loop_start": 0.04, "loop_end": 0.16}], fh)

        with self.assertRaises(ValueError) as ctx:
            get_sample_instrument(multi_dir)
        self.assertIn("staccato.json", str(ctx.exception))
        self.assertIn("sustain.json", str(ctx.exception))
        self.assertEqual(get_sample_instrument(stacc_json).root_notes, (60,))
        self.assertEqual(get_sample_instrument(sust_json).root_notes, (67,))

        # 4. Standalone .json in samples/ root & manifest-only subfolder (no WAVs inside manifests/)
        raw_dir = os.path.join(proj_dir, "samples", "raw_pool")
        self._write_sine_wav(os.path.join(raw_dir, "hit_a.wav"), freq=261.63, duration=0.2)
        self._write_sine_wav(os.path.join(raw_dir, "hit_b.wav"), freq=329.63, duration=0.2)
        with open(os.path.join(proj_dir, "samples", "standalone.json"), "w", encoding="utf-8") as fh:
            json.dump([{"file": "raw_pool/hit_a.wav", "root": 60.0}], fh)
        manifests_dir = os.path.join(proj_dir, "samples", "manifests")
        os.makedirs(manifests_dir, exist_ok=True)
        with open(os.path.join(manifests_dir, "solo_ref.json"), "w", encoding="utf-8") as fh:
            json.dump([{"file": "../raw_pool/hit_b.wav", "root": 64.0}], fh)

        proj_data = Project(proj_dir).inspect(analyze_audio=False)
        by_rel = {i["rel_path"]: i for i in proj_data["instruments"]}
        self.assertEqual(
            sorted(by_rel.keys()),
            [
                "samples/choir_multi/staccato.json",
                "samples/choir_multi/sustain.json",
                "samples/custom_choir",
                "samples/manifests/solo_ref.json",
                "samples/plain_bells",
                "samples/standalone.json",
            ],
        )
        self.assertEqual(by_rel["samples/custom_choir"]["name"], "custom_choir")
        self.assertEqual(by_rel["samples/plain_bells"]["name"], "plain_bells")
        self.assertEqual(by_rel["samples/choir_multi/staccato.json"]["name"], "staccato")
        self.assertEqual(by_rel["samples/choir_multi/sustain.json"]["name"], "sustain")
        self.assertEqual(by_rel["samples/standalone.json"]["name"], "standalone")
        self.assertEqual(by_rel["samples/manifests/solo_ref.json"]["name"], "solo_ref")
        self.assertEqual(proj_data["audio"], [])

        # Direct inspect on multi-manifest folder emits both manifests without duplicate folder entry
        multi_data = Project(multi_dir).inspect(analyze_audio=False)
        self.assertEqual(
            sorted(i["name"] for i in multi_data["instruments"]),
            ["staccato", "sustain"],
        )

        # Direct inspect on samples/ container does NOT misidentify samples/ as an instrument named "samples"
        samples_only_proj = os.path.join(self.tmp.name, "samples_container", "samples")
        self._write_sine_wav(os.path.join(samples_only_proj, "raw", "one.wav"), freq=261.63, duration=0.2)
        with open(os.path.join(samples_only_proj, "horn.json"), "w", encoding="utf-8") as fh:
            json.dump([{"file": "raw/one.wav", "root": 60.0}], fh)
        s_data = Project(samples_only_proj).inspect(analyze_audio=False)
        self.assertEqual(len(s_data["instruments"]), 1)
        self.assertEqual(s_data["instruments"][0]["name"], "horn")
        self.assertEqual(s_data["instruments"][0]["rel_path"], "horn.json")

    def test_folder_manifest_cache_invalidation_on_add_edit_delete(self):
        import json

        inst_dir = os.path.join(self.tmp.name, "cache_inst")
        self._write_sine_wav(os.path.join(inst_dir, "A3.wav"), freq=220.0, duration=0.3)

        # 1. Initially filename-scanned (root=57, no loop bounds)
        m1 = get_sample_instrument(inst_dir)
        self.assertEqual(m1.root_notes, (57,))
        self.assertIsNone(m1.regions[0].loop_start)

        # 2. Add regions.json -> cache invalidates (both in-session and process cache)
        manifest_path = os.path.join(inst_dir, "regions.json")
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump([{"file": "A3.wav", "root": 57.02, "loop_start": 0.05, "loop_end": 0.20}], fh)
        os.utime(inst_dir, ns=(10_000_000_000, 10_000_000_000))
        os.utime(manifest_path, ns=(10_000_000_000, 10_000_000_000))

        m2 = get_sample_instrument(inst_dir)
        self.assertEqual(m2.root_notes, (57.02,))
        self.assertAlmostEqual(m2.regions[0].loop_start, 0.05, places=6)

        # 3. Edit regions.json in place (same length, distinct mtime; dir mtime unchanged) -> reloads
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump([{"file": "A3.wav", "root": 57.35, "loop_start": 0.09, "loop_end": 0.24}], fh)
        os.utime(manifest_path, ns=(20_000_000_000, 20_000_000_000))
        os.utime(inst_dir, ns=(10_000_000_000, 10_000_000_000))

        m3 = get_sample_instrument(inst_dir)
        self.assertEqual(m3.root_notes, (57.35,))
        self.assertAlmostEqual(m3.regions[0].loop_start, 0.09, places=6)

        # Also verify fresh session picks up the updated manifest from process cache without stale data
        get_session().reset()
        m3b = get_sample_instrument(inst_dir)
        self.assertEqual(m3b.root_notes, (57.35,))

        # 4. Delete regions.json -> reloads via filename scanning (root=57, no loop bounds)
        os.remove(manifest_path)
        os.utime(inst_dir, ns=(30_000_000_000, 30_000_000_000))
        m4 = get_sample_instrument(inst_dir)
        self.assertEqual(m4.root_notes, (57,))
        self.assertIsNone(m4.regions[0].loop_start)

    def test_folder_manifest_subdirs_symlinks_and_sibling_instruments(self):
        import json
        from monochord.project import Project

        # 1. Velocity subdirs (p/C4.wav, f/C4.wav) with NO direct top-level WAVs + regions.json
        vel_proj = os.path.join(self.tmp.name, "vel_subdir_proj")
        vel_consort = os.path.join(vel_proj, "samples", "reed_consort")
        self._write_sine_wav(os.path.join(vel_consort, "p", "C4.wav"), freq=261.63, duration=0.2)
        self._write_sine_wav(os.path.join(vel_consort, "f", "C4.wav"), freq=261.63, duration=0.2)
        with open(os.path.join(vel_consort, "regions.json"), "w", encoding="utf-8") as fh:
            json.dump(
                [
                    {"file": "p/C4.wav", "root": 60.0, "velocity": "p"},
                    {"file": "f/C4.wav", "root": 60.0, "velocity": "f"},
                ],
                fh,
            )

        for target, expected_rel in ((vel_proj, "samples/reed_consort"), (vel_consort, ".")):
            data = Project(target).inspect(analyze_audio=False)
            self.assertEqual(data["counts"]["instruments"], 1, data["instruments"])
            self.assertEqual(data["audio"], [])
            inst = data["instruments"][0]
            self.assertEqual(inst["name"], "reed_consort")
            self.assertEqual(inst["rel_path"], expected_rel)
            self.assertEqual(inst["velocity_layers"], ["p", "f"])

        # 2. Non-velocity subdir (takes/C4.wav, takes/G4.wav) and nested velocity subdirs
        #    (close/p/C4.wav, close/f/C4.wav) with NO direct top-level WAVs + regions.json ->
        #    both project and direct inspect emit ONE instrument without double-counting
        takes_proj = os.path.join(self.tmp.name, "takes_subdir_proj")
        takes_consort = os.path.join(takes_proj, "samples", "reed_consort")
        self._write_sine_wav(os.path.join(takes_consort, "takes", "C4.wav"), freq=261.63, duration=0.2)
        self._write_sine_wav(os.path.join(takes_consort, "takes", "G4.wav"), freq=392.00, duration=0.2)
        with open(os.path.join(takes_consort, "regions.json"), "w", encoding="utf-8") as fh:
            json.dump(
                [
                    {"file": "takes/C4.wav", "root": 60.0},
                    {"file": "takes/G4.wav", "root": 67.0},
                ],
                fh,
            )

        for target, expected_rel in ((takes_proj, "samples/reed_consort"), (takes_consort, ".")):
            data = Project(target).inspect(analyze_audio=False)
            self.assertEqual(data["counts"]["instruments"], 1, data["instruments"])
            self.assertEqual(data["audio"], [])
            inst = data["instruments"][0]
            self.assertEqual(inst["name"], "reed_consort")
            self.assertEqual(inst["rel_path"], expected_rel)
            self.assertEqual(inst["root_notes"], [60, 67])

        nested_proj = os.path.join(self.tmp.name, "nested_vel_proj")
        nested_consort = os.path.join(nested_proj, "samples", "reed_consort")
        self._write_sine_wav(os.path.join(nested_consort, "close", "p", "C4.wav"), freq=261.63, duration=0.2)
        self._write_sine_wav(os.path.join(nested_consort, "close", "f", "C4.wav"), freq=261.63, duration=0.2)
        with open(os.path.join(nested_consort, "regions.json"), "w", encoding="utf-8") as fh:
            json.dump(
                [
                    {"file": "close/p/C4.wav", "root": 60.0, "velocity": "p"},
                    {"file": "close/f/C4.wav", "root": 60.0, "velocity": "f"},
                ],
                fh,
            )

        for target, expected_rel in ((nested_proj, "samples/reed_consort"), (nested_consort, ".")):
            data = Project(target).inspect(analyze_audio=False)
            self.assertEqual(data["counts"]["instruments"], 1, data["instruments"])
            self.assertEqual(data["audio"], [])
            inst = data["instruments"][0]
            self.assertEqual(inst["name"], "reed_consort")
            self.assertEqual(inst["rel_path"], expected_rel)
            self.assertEqual(inst["velocity_layers"], ["p", "f"])

        # 3. Symlinked subdirectory (p -> external_dir with C4.wav) + regions.json
        #    (both symlink-only and mixed with top-level WAV A3.wav)
        ext_dir = os.path.join(self.tmp.name, "external_p_samples")
        self._write_sine_wav(os.path.join(ext_dir, "C4.wav"), freq=261.63, duration=0.2)

        sym_proj = os.path.join(self.tmp.name, "sym_subdir_proj")
        sym_consort = os.path.join(sym_proj, "samples", "reed_consort")
        os.makedirs(sym_consort, exist_ok=True)
        os.symlink(ext_dir, os.path.join(sym_consort, "p"))
        with open(os.path.join(sym_consort, "regions.json"), "w", encoding="utf-8") as fh:
            json.dump([{"file": "p/C4.wav", "root": 60.0, "velocity": "p"}], fh)

        for target, expected_rel in ((sym_proj, "samples/reed_consort"), (sym_consort, ".")):
            data = Project(target).inspect(analyze_audio=False)
            self.assertEqual(data["counts"]["instruments"], 1, data["instruments"])
            self.assertEqual(data["audio"], [])
            inst = data["instruments"][0]
            self.assertEqual(inst["name"], "reed_consort")
            self.assertEqual(inst["rel_path"], expected_rel)
            self.assertEqual(inst["root_notes"], [60])

        self._write_sine_wav(os.path.join(sym_consort, "A3.wav"), freq=220.00, duration=0.2)
        with open(os.path.join(sym_consort, "regions.json"), "w", encoding="utf-8") as fh:
            json.dump(
                [
                    {"file": "A3.wav", "root": 57.0, "velocity": "mf"},
                    {"file": "p/C4.wav", "root": 60.0, "velocity": "p"},
                ],
                fh,
            )
        for target, expected_rel in ((sym_proj, "samples/reed_consort"), (sym_consort, ".")):
            data = Project(target).inspect(analyze_audio=False)
            self.assertEqual(data["counts"]["instruments"], 1, data["instruments"])
            self.assertEqual(data["audio"], [])
            inst = data["instruments"][0]
            self.assertEqual(inst["name"], "reed_consort")
            self.assertEqual(inst["rel_path"], expected_rel)
            self.assertEqual(inst["root_notes"], [57, 60])

        # 4. Shared subfolder with sibling instrument + standalone manifest:
        #    samples/winds/flute/C4.wav + samples/winds/solo.json referencing ../raw_pool/hit_a.wav
        #    emits both "flute" and "solo" without swallowing "flute"
        shared_proj = os.path.join(self.tmp.name, "shared_subfolder_proj")
        winds_dir = os.path.join(shared_proj, "samples", "winds")
        self._write_sine_wav(os.path.join(winds_dir, "flute", "C4.wav"), freq=261.63, duration=0.2)
        self._write_sine_wav(
            os.path.join(shared_proj, "samples", "raw_pool", "hit_a.wav"), freq=329.63, duration=0.2
        )
        with open(os.path.join(winds_dir, "solo.json"), "w", encoding="utf-8") as fh:
            json.dump([{"file": "../raw_pool/hit_a.wav", "root": 64.0}], fh)

        shared_data = Project(shared_proj).inspect(analyze_audio=False)
        by_rel = {i["rel_path"]: i for i in shared_data["instruments"]}
        self.assertEqual(sorted(by_rel.keys()), ["samples/winds/flute", "samples/winds/solo.json"])
        self.assertEqual(by_rel["samples/winds/flute"]["name"], "flute")
        self.assertEqual(by_rel["samples/winds/solo.json"]["name"], "solo")
        self.assertEqual(shared_data["audio"], [])

        winds_data = Project(winds_dir).inspect(analyze_audio=False)
        winds_by_rel = {i["rel_path"]: i for i in winds_data["instruments"]}
        self.assertEqual(sorted(winds_by_rel.keys()), ["flute", "solo.json"])
        self.assertEqual(winds_by_rel["flute"]["name"], "flute")
        self.assertEqual(winds_by_rel["solo.json"]["name"], "solo")
        self.assertEqual(winds_data["audio"], [])

        # Even if solo.json also references a local unpitched file inside samples/winds/extra/,
        # it must NOT swallow the sibling instrument samples/winds/flute/
        self._write_sine_wav(os.path.join(winds_dir, "extra", "take_01.wav"), freq=392.00, duration=0.2)
        with open(os.path.join(winds_dir, "solo.json"), "w", encoding="utf-8") as fh:
            json.dump(
                [
                    {"file": "../raw_pool/hit_a.wav", "root": 64.0},
                    {"file": "extra/take_01.wav", "root": 67.0},
                ],
                fh,
            )
        shared_data2 = Project(shared_proj).inspect(analyze_audio=False)
        by_rel2 = {i["rel_path"]: i for i in shared_data2["instruments"]}
        self.assertEqual(sorted(by_rel2.keys()), ["samples/winds/flute", "samples/winds/solo.json"])
        self.assertEqual(shared_data2["audio"], [])


class TestSampleSecondsBounds(unittest.TestCase):
    """Tests for seconds/ms unit strings on sample()/sample_instrument()/sample_duration() start & finish."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.sr = 44100
        # 2.0 s mono WAV with distinct frequency sweep so any frame shift produces different bytes
        cls.wav_2s = os.path.join(cls.tmp.name, "sweep_2s.wav")
        cls._write_chirp_wav(cls.wav_2s, n_frames=2 * cls.sr, sr=cls.sr, f0=220.0, f1=660.0)
        # Non-round duration (~2.7995 s, 123456 frames) to stress frame-exact start="1.711s", loop_start=1.711
        cls.wav_odd = os.path.join(cls.tmp.name, "odd_len.wav")
        cls._write_chirp_wav(cls.wav_odd, n_frames=123456, sr=cls.sr, f0=330.0, f1=330.0)
        # 1.0 s WAV for multi-duration velocity crossfade testing
        cls.wav_1s = os.path.join(cls.tmp.name, "tone_1s.wav")
        cls._write_chirp_wav(cls.wav_1s, n_frames=cls.sr, sr=cls.sr, f0=440.0, f1=440.0)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def _write_chirp_wav(path: str, n_frames: int, sr: int = 44100, f0: float = 220.0, f1: float = 660.0) -> None:
        t = np.arange(n_frames, dtype=np.float64) / float(sr)
        dur = max(1e-9, n_frames / float(sr))
        phase = 2.0 * np.pi * (f0 * t + 0.5 * (f1 - f0) * t * t / dur)
        samples = (0.4 * np.sin(phase) * 32767.0).astype("<i2")
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(samples.tobytes())

    def test_seconds_and_ms_match_fractions_byte_for_byte(self):
        from monochord import sample, sample_duration, sample_instrument, sleep, use_bpm, use_random_seed

        # 1. sample(): start="0.5s", finish="1.5s" == start=0.25, finish=0.75 byte-for-byte
        out_frac = os.path.join(self.tmp.name, "smp_frac.wav")
        out_sec = os.path.join(self.tmp.name, "smp_sec.wav")
        out_ms = os.path.join(self.tmp.name, "smp_ms.wav")
        out_cb = os.path.join(self.tmp.name, "smp_cb.wav")
        for out_p, s_arg, f_arg in (
            (out_frac, 0.25, 0.75),
            (out_sec, "0.5s", "1.5s"),
            (out_ms, " 500 MS ", "1500ms"),
            (out_cb, lambda _b: "0.5S", lambda _b: "1.5 s"),
        ):
            with run_track(out_p, play_after=False):
                use_random_seed(42)
                use_bpm(120)
                sample(self.wav_2s, start=s_arg, finish=f_arg, amp=0.5)
                sleep(2.5)
        with open(out_frac, "rb") as ff, open(out_sec, "rb") as fs, open(out_ms, "rb") as fm, open(out_cb, "rb") as fc:
            ref_bytes = ff.read()
            self.assertEqual(ref_bytes, fs.read())
            self.assertEqual(ref_bytes, fm.read())
            self.assertEqual(ref_bytes, fc.read())

        # 2. sample_duration(): matches fraction exactly
        session = get_session()
        session.reset()
        use_bpm(120)
        d_frac = sample_duration(self.wav_2s, start=0.25, finish=0.75)
        d_sec = sample_duration(self.wav_2s, start="0.5s", finish="1.5s")
        d_ms = sample_duration(self.wav_2s, start="500ms", finish="1500ms")
        self.assertAlmostEqual(d_frac, 2.0, places=6)
        self.assertEqual(d_sec, d_frac)
        self.assertEqual(d_ms, d_frac)

        # 3. sample_instrument(): matches fraction byte-for-byte
        regions = [{"file": self.wav_2s, "root": 60}]
        inst_frac = os.path.join(self.tmp.name, "inst_frac.wav")
        inst_sec = os.path.join(self.tmp.name, "inst_sec.wav")
        for out_p, s_arg, f_arg in ((inst_frac, 0.25, 0.75), (inst_sec, "0.5s", "1.5s")):
            with run_track(out_p, play_after=False):
                use_random_seed(42)
                use_bpm(120)
                sample_instrument(regions, "C4", start=s_arg, finish=f_arg, loop=False, amp=0.5)
                sleep(2.5)
        with open(inst_frac, "rb") as f1, open(inst_sec, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

        # 4. Reverse slice via start="1.5s", finish="0.5s" == start=0.75, finish=0.25 byte-for-byte
        rev_frac = os.path.join(self.tmp.name, "rev_frac.wav")
        rev_sec = os.path.join(self.tmp.name, "rev_sec.wav")
        for out_p, s_arg, f_arg in ((rev_frac, 0.75, 0.25), (rev_sec, "1.5s", "0.5s")):
            with run_track(out_p, play_after=False):
                use_random_seed(42)
                use_bpm(120)
                sample(self.wav_2s, start=s_arg, finish=f_arg, amp=0.5)
                sleep(2.5)
        with open(rev_frac, "rb") as f1, open(rev_sec, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

    def test_frame_exact_loop_boundary_with_seconds_start_and_finish(self):
        from monochord import sample, sample_instrument, sleep, use_bpm, use_random_seed
        from monochord.backend.native.engine import _SampleVoice
        from monochord.core.samples import validate_sample_loop_bounds

        buf = get_sample(self.wav_odd)
        # start="1.711s", loop_start=1.711 is legal (validated in frames, zero float-rounding mismatch)
        ls_f, le_f = validate_sample_loop_bounds(buf, loop_start=1.711, loop_end=2.5, start="1.711s")
        self.assertEqual(ls_f, int(round(1.711 * self.sr)))
        self.assertEqual(le_f, int(round(2.5 * self.sr)))

        # finish="1.711s", loop_end=1.711 is also legal
        ls_f2, le_f2 = validate_sample_loop_bounds(buf, loop_start=0.5, loop_end=1.711, finish="1.711s")
        self.assertEqual(ls_f2, int(round(0.5 * self.sr)))
        self.assertEqual(le_f2, int(round(1.711 * self.sr)))

        # loop_start strictly before start="1.711s" still fails
        with self.assertRaises(ValueError):
            validate_sample_loop_bounds(buf, loop_start=1.70, loop_end=2.5, start="1.711s")

        # Full render via sample() and sample_instrument() succeeds and produces non-silent audio
        for use_inst in (False, True):
            session = get_session()
            session.reset()
            use_bpm(120)
            use_random_seed(11)
            if use_inst:
                sample_instrument(
                    [{"file": self.wav_odd, "root": 60}],
                    "C4",
                    start="1.711s",
                    loop=True,
                    loop_start=1.711,
                    loop_end=2.4,
                    sustain=1.5,
                    release=0.2,
                    amp=0.5,
                )
            else:
                sample(
                    self.wav_odd,
                    start="1.711s",
                    loop=True,
                    loop_start=1.711,
                    loop_end=2.4,
                    sustain=1.5,
                    release=0.2,
                    amp=0.5,
                )
            ev = session.backend.sample_events[-1]
            voice = _SampleVoice(ev, 0, self.sr)
            self.assertTrue(voice.loop_enabled)
            out_l = np.zeros(self.sr // 4, dtype=np.float64)
            out_r = np.zeros(self.sr // 4, dtype=np.float64)
            voice.mix_into(out_l, out_r, 0)
            self.assertGreater(float(np.max(np.abs(out_l))), 0.05)

    def test_validation_errors_name_file_duration_and_reject_bad_strings(self):
        from monochord import sample, sample_duration, sample_instrument, use_bpm

        regions = [{"file": self.wav_2s, "root": 60}]
        session = get_session()
        session.reset()
        use_bpm(120)

        # Past-end seconds fail with ValueError naming the file duration (2.0000s)
        for bad_kw in ({"start": "2.5s"}, {"finish": "2.5s"}, {"start": "2500ms"}, {"finish": "2100ms"}):
            with self.subTest(caller="sample", kw=bad_kw):
                with self.assertRaises(ValueError) as ctx:
                    sample(self.wav_2s, **bad_kw)
                self.assertIn("2.0000s", str(ctx.exception))
            with self.subTest(caller="sample_instrument", kw=bad_kw):
                with self.assertRaises(ValueError) as ctx:
                    sample_instrument(regions, "C4", loop=False, **bad_kw)
                self.assertIn("2.0000s", str(ctx.exception))
            with self.subTest(caller="sample_duration", kw=bad_kw):
                with self.assertRaises(ValueError) as ctx:
                    sample_duration(self.wav_2s, **bad_kw)
                self.assertIn("2.0000s", str(ctx.exception))

        # Bad unit strings, bare numbers, negative times, non-finite, bool/bytes all raise ValueError
        for bad_val in (
            "-0.5s",
            "-10ms",
            "nans",
            "infs",
            "-infs",
            "nanms",
            "0.5",
            "1.711",
            "1.5x",
            "2m",
            "bad",
            "",
            "   ",
            "s",
            "ms",
            True,
            b"0.5s",
        ):
            with self.subTest(bad_val=bad_val):
                with self.assertRaises(ValueError):
                    sample(self.wav_2s, start=bad_val)
                with self.assertRaises(ValueError):
                    sample_instrument(regions, "C4", loop=False, finish=bad_val)
                with self.assertRaises(ValueError):
                    sample_duration(self.wav_2s, start=bad_val)

        # Reverse seconds slice with explicit loop fails
        with self.assertRaises(ValueError):
            sample(self.wav_2s, start="1.5s", finish="0.5s", loop=True, loop_start=0.6, loop_end=1.2)

    def test_velocity_crossfade_converts_seconds_per_layer_duration(self):
        from monochord import sample_instrument, use_bpm
        from monochord.backend.native.engine import _SampleVoice

        regions = [
            {"file": self.wav_1s, "root": 60, "velocity": 40},
            {"file": self.wav_2s, "root": 60, "velocity": 110},
        ]
        session = get_session()
        session.reset()
        use_bpm(120)
        # velocity=75 crossfades the 1.0 s and 2.0 s layers; start="0.5s", finish="0.9s" resolves per-layer
        sample_instrument(regions, "C4", velocity=75, start="0.5s", finish="0.9s", loop=False, amp=0.5)
        ev = session.backend.sample_events[-1]
        self.assertIsNotNone(ev.xfade_sample_path)
        self.assertIsNotNone(ev.xfade_start)
        self.assertIsNotNone(ev.xfade_finish)
        # Whichever layer is primary/secondary, the 1 s layer gets (0.5, 0.9) and the 2 s layer gets (0.25, 0.45)
        if os.path.abspath(ev.sample_path) == os.path.abspath(self.wav_1s):
            self.assertAlmostEqual(ev.start, 0.5, places=6)
            self.assertAlmostEqual(ev.finish, 0.9, places=6)
            self.assertAlmostEqual(ev.xfade_start, 0.25, places=6)
            self.assertAlmostEqual(ev.xfade_finish, 0.45, places=6)
        else:
            self.assertAlmostEqual(ev.start, 0.25, places=6)
            self.assertAlmostEqual(ev.finish, 0.45, places=6)
            self.assertAlmostEqual(ev.xfade_start, 0.5, places=6)
            self.assertAlmostEqual(ev.xfade_finish, 0.9, places=6)

        voice = _SampleVoice(ev, 0, self.sr)
        self.assertAlmostEqual(voice.start_idx, 0.5 * self.sr, delta=1.0)
        self.assertAlmostEqual(voice.xfade_start_idx, 0.5 * self.sr, delta=1.0)

        # Passing start="1.2s" exceeds the 1.0 s layer and names its duration
        with self.assertRaises(ValueError) as ctx:
            sample_instrument(regions, "C4", velocity=75, start="1.2s", loop=False)
        self.assertIn("1.0000s", str(ctx.exception))

    def test_seconds_bounds_with_beat_stretch_rate_tempo_map_and_bus_fx(self):
        from monochord.check import check_script
        from monochord.render import render_script

        proj_sec = os.path.join(self.tmp.name, "combo_sec")
        proj_frac = os.path.join(self.tmp.name, "combo_frac")
        os.makedirs(proj_sec, exist_ok=True)
        os.makedirs(proj_frac, exist_ok=True)

        def _write_combo(proj_dir: str, s_expr: str, f_expr: str) -> str:
            path = os.path.join(proj_dir, "song.py")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(
                    "from monochord import *\n"
                    "with run_track('render/out.wav', play_after=False):\n"
                    "    use_random_seed(99)\n"
                    "    use_bpm(120)\n"
                    "    with bus('fx_bus', fx=('lpf', {'cutoff': '4khz'})):\n"
                    f"        sample({self.wav_2s!r}, start={s_expr}, finish={f_expr}, beat_stretch=4, rate=1.25, amp=0.5)\n"
                    "        sleep(1.0)\n"
                    "        with tempo_map([(0, 120), (2, 80)]):\n"
                    f"            sample({self.wav_2s!r}, start={s_expr}, finish={f_expr}, beat_stretch=2, amp=0.5)\n"
                    f"            sample_instrument([{{'file': {self.wav_2s!r}, 'root': 60}}], 'D4', start={s_expr}, finish={f_expr}, rate=1.1, loop=False, amp=0.4)\n"
                    "            sleep(2.0)\n"
                )
            return path

        script_sec = _write_combo(proj_sec, "'0.5s'", "'1.5s'")
        script_frac = _write_combo(proj_frac, "0.25", "0.75")

        chk_sec = check_script(script_sec, analyze_audio=True)
        chk_frac = check_script(script_frac, analyze_audio=True)
        self.assertTrue(chk_sec["ok"], chk_sec.get("errors"))
        self.assertTrue(chk_frac["ok"], chk_frac.get("errors"))
        self.assertEqual(chk_sec["warnings"], chk_frac["warnings"])

        rnd_sec = render_script(script_sec)
        rnd_frac = render_script(script_frac)
        self.assertTrue(rnd_sec["ok"], rnd_sec.get("errors"))
        self.assertTrue(rnd_frac["ok"], rnd_frac.get("errors"))
        with open(os.path.join(proj_sec, "render", "out.wav"), "rb") as f1, open(
            os.path.join(proj_frac, "render", "out.wav"), "rb"
        ) as f2:
            self.assertEqual(f1.read(), f2.read())


class TestSampleInstrumentPedalAndDecayingOneShot(unittest.TestCase):
    """Tests sample_instrument(pedal=...) validation/contexts and decaying one-shot loop=False clamping/warnings."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.sr = 44100

    def tearDown(self):
        self.tmp.cleanup()

    def _write_mono_wav(self, path: str, samples: np.ndarray) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pcm = np.round(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sr)
            wf.writeframes(pcm.tobytes())

    def test_pedal_validation_and_three_contexts(self):
        session = get_session()
        inst_dir = os.path.join(self.tmp.name, "piano_pedal_ctx")
        t = np.arange(int(3.0 * self.sr), dtype=np.float64) / self.sr
        self._write_mono_wav(
            os.path.join(inst_dir, "C4.wav"),
            0.5 * np.sin(2.0 * np.pi * 261.63 * t),
        )

        # Invalid pedal values fail loudly naming [(down_beat, up_beat), ...]
        bad_cases = [
            (True, (TypeError, ValueError)),
            (False, (TypeError, ValueError)),
            ("on", (TypeError, ValueError)),
            (123, (TypeError, ValueError)),
            ([(2.0, 1.0)], (ValueError,)),
            ([(0.0,)], (ValueError,)),
            ([(0.0, 1.0, 2.0)], (ValueError,)),
            ([(True, 1.0)], (TypeError, ValueError)),
            ([(0.0, False)], (TypeError, ValueError)),
            ([(float("nan"), 1.0)], (ValueError,)),
            ([(0.0, float("inf"))], (ValueError,)),
            (["ab"], (TypeError, ValueError)),
        ]
        for bad_pedal, exc_types in bad_cases:
            with self.subTest(bad_pedal=bad_pedal):
                session.reset()
                use_bpm(60)
                with self.assertRaises(exc_types) as ctx:
                    sample_instrument(
                        inst_dir, "C4", sustain=0.5, release=0.1, loop=False, pedal=bad_pedal
                    )
                self.assertIn("[(down_beat, up_beat), ...]", str(ctx.exception))

        # Valid no-op pedal values: None, [], [(1.0, 1.0)]
        for noop_pedal in (None, [], [(1.0, 1.0)]):
            session.reset()
            use_bpm(60)
            sample_instrument(
                inst_dir, "C4", sustain=0.5, release=0.1, loop=False, pedal=noop_pedal
            )
            self.assertAlmostEqual(session.backend.sample_events[-1].sustain, 0.5, places=5)

        # 3 AGENTS.md contexts:
        # (a) At start (120 BPM: pedal (0.0, 2.0) holds 0.5-beat note to beat 2.0 -> 1.0s sustain)
        session.reset()
        use_bpm(120)
        sample_instrument(inst_dir, "C4", sustain=0.5, release=0.1, loop=False, pedal=[(0.0, 2.0)])
        ev_start = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_start.sustain, 1.0, places=5)

        # (b) Inside a tempo_map entered mid-piece (beat 2.0 at 60 BPM: pedal (2.0, 4.0) -> 2.0s sustain)
        session.reset()
        use_bpm(120)
        sleep(2.0)
        with tempo_map([(0, 60), (4, 60)]):
            sample_instrument(
                inst_dir, "C4", sustain=0.5, release=0.1, loop=False, pedal=[(2.0, 4.0)]
            )
        ev_tm = session.backend.sample_events[-1]
        self.assertAlmostEqual(ev_tm.start_time, 1.0, places=5)
        self.assertAlmostEqual(ev_tm.sustain, 2.0, places=5)

        # (c) Inside bus(fx=...)
        session.reset()
        use_bpm(60)
        with bus("piano_bus", fx=[fx("lpf", cutoff="4khz")]):
            sample_instrument(
                inst_dir, "C4", sustain=0.5, release=0.1, loop=False, pedal=[(0.0, 1.5)]
            )
        ev_bus = session.backend.sample_events[-1]
        self.assertEqual(ev_bus.bus, "piano_bus")
        self.assertAlmostEqual(ev_bus.sustain, 1.5, places=5)

    def test_decaying_oneshot_pedal_and_sustain_no_false_warning_and_clamped_last_seconds(self):
        import math
        from monochord.check import check_script
        from monochord.render import render_script

        # Naturally decaying one-shot piano sample: p/C3.wav (1.15s, peak -15 dBFS -> -57 dBFS tail)
        inst_dir = os.path.join(self.tmp.name, "piano_p")
        rel_dir = os.path.join(self.tmp.name, "piano_rel")
        t_p = np.arange(int(round(1.15 * self.sr)), dtype=np.float64) / self.sr
        peak_lin = 10.0 ** (-15.0 / 20.0)
        tail_lin = 10.0 ** (-57.0 / 20.0)
        decay_rate = -math.log(tail_lin / peak_lin) / 1.15
        piano_p = peak_lin * np.exp(-decay_rate * t_p) * np.sin(2.0 * np.pi * 130.81 * t_p)
        self._write_mono_wav(os.path.join(inst_dir, "p", "C3.wav"), piano_p)

        # Release sample (0.80s) in separate release_folder
        t_r = np.arange(int(round(0.80 * self.sr)), dtype=np.float64) / self.sr
        rel_sig = 0.4 * np.exp(-3.0 * t_r) * np.sin(2.0 * np.pi * 261.63 * t_r)
        self._write_mono_wav(os.path.join(rel_dir, "C3_rel.wav"), rel_sig)

        # 1. Pedal=[(0.0, 2.0)] + release=0.2 (env=2.20s > 1.15s) on decaying one-shot WITH release_folder:
        #    - No "outlasts" warning
        #    - threads[*].last_seconds clamped to ~1.15s across check, check --audio, and render
        proj_ped = os.path.join(self.tmp.name, "proj_ped")
        os.makedirs(proj_ped, exist_ok=True)
        script_ped = os.path.join(proj_ped, "song.py")
        with open(script_ped, "w", encoding="utf-8") as fh:
            fh.write(
                "from monochord import *\n"
                "with run_track('render/out.wav', play_after=False):\n"
                "    use_bpm(60)\n"
                f"    sample_instrument({inst_dir!r}, 'C3', sustain=0.5, release=0.2, loop=False, "
                f"pedal=[(0.0, 2.0)], release_folder={rel_dir!r}, release_amp=0.3)\n"
                "    sleep(1.0)\n"
            )
        chk_dry = check_script(script_ped, analyze_audio=False)
        chk_aud = check_script(script_ped, analyze_audio=True)
        rnd = render_script(script_ped)
        for label, rep in (("check", chk_dry), ("check --audio", chk_aud)):
            self.assertTrue(rep["ok"], (label, rep.get("errors")))
            self.assertEqual([w for w in rep["warnings"] if "outlasts" in w], [], (label, rep["warnings"]))
            self.assertAlmostEqual(
                rep["tracks"][0]["threads"][0]["last_seconds"], 1.15, delta=0.02, msg=label
            )
        self.assertTrue(rnd["ok"], rnd.get("errors"))
        tr = rnd["tracks"][0]
        self.assertEqual([w for w in tr["warnings"] if "outlasts" in w], [], tr["warnings"])
        self.assertAlmostEqual(tr["threads"][0]["last_seconds"], 1.15, delta=0.02)

        # 2. Long sustain=4.0, release=0.2 without pedal (and without release_folder) on decaying one-shot:
        #    - No "outlasts" warning, last_seconds clamped to ~1.15s
        session = get_session()
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(inst_dir, "C3", sustain=4.0, release=0.2, loop=False)
        self.assertEqual([w for w in session.warnings if "outlasts" in w], [], session.warnings)
        self.assertAlmostEqual(session.backend.thread_stats()[0]["last_seconds"], 1.15, delta=0.02)

        # 3. Non-decaying sustained flat sine (-6 dBFS) with loop=False + long sustain or pedal:
        #    - "outlasts" warning STILL fires!
        flat_dir = os.path.join(self.tmp.name, "flat_sine")
        self._write_mono_wav(
            os.path.join(flat_dir, "C3.wav"),
            0.5 * np.sin(2.0 * np.pi * 130.81 * t_p),
        )
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(flat_dir, "C3", sustain=0.5, release=0.2, loop=False, pedal=[(0.0, 2.0)])
        outlast_flat = [w for w in session.warnings if "outlasts" in w]
        self.assertEqual(len(outlast_flat), 1, session.warnings)

        # 4. Active release_folder sample triggered while note is still sounding (hold=0.5s < 1.15s,
        #    rel_dur=0.8s -> ends at 1.30s > 1.15s) is NOT cut short by clamping!
        session.reset()
        session.warnings.clear()
        use_bpm(60)
        sample_instrument(
            inst_dir,
            "C3",
            amp=0.8,
            sustain=0.5,
            release=0.1,
            loop=False,
            release_folder=rel_dir,
            release_amp=0.5,
        )
        ev_rel = session.backend.sample_events[-1]
        self.assertGreaterEqual(ev_rel.duration, 1.29)
        self.assertGreaterEqual(session.backend.thread_stats()[0]["last_seconds"], 1.29)
        raw = b"".join(session.backend.render_blocks(block_frames=4096))
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float64).reshape(-1, 2) / 32768.0
        post_sample_rms = float(np.sqrt(np.mean(pcm[int(1.16 * self.sr) : int(1.28 * self.sr)] ** 2)))
        self.assertGreater(post_sample_rms, 1e-3)


if __name__ == "__main__":
    unittest.main()

