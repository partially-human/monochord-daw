"""Tests for time architecture, Clock tempo history, and timeline conversions (Priority 3.2)."""

import os
import tempfile
import unittest

from monochord.core.clock import Clock
from monochord.core.tempo import TempoMap
from monochord.core.midi import read_midi
from monochord.dsl.api import (
    play,
    sleep,
    use_bpm,
    with_bpm,
    run_track,
    get_session,
    _export_midi,
)
from monochord.render import _Collector


class TestClockTempoHistory(unittest.TestCase):
    def test_clock_attribute_naming_unified(self):
        c = Clock(bpm=120.0)
        c.advance_beats(2.0)
        self.assertTrue(hasattr(c, "_logical_seconds"))
        self.assertAlmostEqual(c._logical_seconds, 1.0)
        self.assertAlmostEqual(c._accumulated_seconds, 1.0)

    def test_clock_beat_and_seconds_conversion_single_bpm(self):
        c = Clock(bpm=120.0)
        self.assertAlmostEqual(c.beat_to_seconds(0.0), 0.0)
        self.assertAlmostEqual(c.beat_to_seconds(4.0), 2.0)
        self.assertAlmostEqual(c.seconds_to_beat(2.0), 4.0)
        self.assertAlmostEqual(c.duration_to_seconds(2.0), 1.0)
        env = c.envelope_to_seconds(0.1, 0.2, 0.5, 0.2)
        expected = (0.05, 0.1, 0.25, 0.1)
        for actual, exp in zip(env, expected):
            self.assertAlmostEqual(actual, exp)

    def test_clock_tempo_changes_history(self):
        c = Clock(bpm=60.0)  # 1 beat = 1 second
        c.advance_beats(4.0)  # 4 beats, 4 seconds
        self.assertAlmostEqual(c.logical_seconds, 4.0)

        c.set_bpm(120.0)  # 1 beat = 0.5 seconds
        c.advance_beats(4.0)  # +4 beats = 8 beats total, 4 + 2 = 6 seconds
        self.assertAlmostEqual(c.logical_seconds, 6.0)
        self.assertAlmostEqual(c.logical_beats, 8.0)

        # Historical conversions should respect past segments
        self.assertAlmostEqual(c.beat_to_seconds(2.0), 2.0)  # in 60 bpm segment
        self.assertAlmostEqual(c.beat_to_seconds(4.0), 4.0)  # boundary
        self.assertAlmostEqual(c.beat_to_seconds(6.0), 5.0)  # in 120 bpm segment: 4s + 2*0.5s = 5s
        self.assertAlmostEqual(c.beat_to_seconds(8.0), 6.0)

        self.assertAlmostEqual(c.seconds_to_beat(2.0), 2.0)
        self.assertAlmostEqual(c.seconds_to_beat(4.0), 4.0)
        self.assertAlmostEqual(c.seconds_to_beat(5.0), 6.0)
        self.assertAlmostEqual(c.seconds_to_beat(6.0), 8.0)

    def test_mid_track_tempo_map_continuity(self):
        c = Clock(bpm=120.0)
        c.advance_beats(4.0)  # 4 beats @ 120 bpm = 2.0s
        self.assertAlmostEqual(c.logical_seconds, 2.0)

        # Install tempo map mid-track
        tm = TempoMap([(0.0, 60.0), (4.0, 120.0)])
        c.set_tempo_map(tm)
        # Accumulated seconds must not jump
        self.assertAlmostEqual(c.logical_seconds, 2.0)

        # Advance 2 beats under tempo map
        c.advance_beats(2.0)
        self.assertAlmostEqual(c.logical_beats, 6.0)
        self.assertGreater(c.logical_seconds, 2.0)

        # Test beat_to_seconds across boundary
        self.assertAlmostEqual(c.beat_to_seconds(4.0), 2.0)
        self.assertAlmostEqual(c.seconds_to_beat(2.0), 4.0)

    def test_with_bpm_inside_tempo_map(self):
        tm = TempoMap([(0.0, 60.0), (8.0, 60.0)])  # 1 beat = 1 second

        with run_track(None, play_after=False):
            session = get_session()
            session.clock.set_tempo_map(tm)
            sleep(2)  # 2 beats = 2 seconds
            t_before = session.clock.logical_seconds
            self.assertAlmostEqual(t_before, 2.0)

            with with_bpm(120):
                sleep(2)  # 2 beats @ 120 bpm = 1 second
                self.assertAlmostEqual(session.clock.logical_seconds, 3.0)

            # Map restored, time continuous
            self.assertAlmostEqual(session.clock.logical_seconds, 3.0)
            sleep(2)  # 2 beats @ 60 bpm = 2 seconds
            self.assertAlmostEqual(session.clock.logical_seconds, 5.0)


class TestRenderExcerptFromBeat(unittest.TestCase):
    def test_from_beat_with_bpm_changes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_wav = os.path.join(tmpdir, "test.wav")
            # 4 beats @ 60 bpm (0s - 4s), then use_bpm(120), 4 beats (4s - 6s)
            with run_track(out_wav, play_after=False) as session:
                use_bpm(60)
                play("C4", release=1.0)
                sleep(4)
                use_bpm(120)
                play("E4", release=1.0)
                sleep(4)

            # Check that clock.beat_to_seconds accurately calculates from_beat=4 as 4.0s
            collector = _Collector(output=out_wav, stems_dir=None, lufs=False, from_beat=4.0)
            sec = session.clock.beat_to_seconds(collector.from_beat)
            self.assertAlmostEqual(sec, 4.0)


class TestMidiExportTempoChanges(unittest.TestCase):
    def test_midi_export_with_tempo_changes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            midi_path = os.path.join(tmpdir, "out.mid")
            with run_track(None, play_after=False) as session:
                use_bpm(60)
                play("C4", release=1.0)
                sleep(2)
                use_bpm(120)
                play("G4", release=1.0)
                sleep(2)
                _export_midi(session, midi_path)

            mf = read_midi(midi_path)
            self.assertEqual(len(mf.notes), 2)
            # Note 1: at beat 0, note 60
            self.assertEqual(mf.notes[0].note, 60)
            self.assertAlmostEqual(mf.notes[0].start_beat, 0.0)
            # Note 2: at 2.0s, which is beat 2
            self.assertEqual(mf.notes[1].note, 67)
            self.assertAlmostEqual(mf.notes[1].start_beat, 2.0)
            # Check tempo map in MIDI
            self.assertGreaterEqual(len(mf.tempo_map), 2)
            self.assertAlmostEqual(mf.tempo_map[0][0], 0.0)
            self.assertAlmostEqual(mf.tempo_map[0][1], 60.0)
            self.assertAlmostEqual(mf.tempo_map[1][0], 2.0)
            self.assertAlmostEqual(mf.tempo_map[1][1], 120.0)


if __name__ == "__main__":
    unittest.main()
