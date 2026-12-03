"""Unit tests for MIDI parser, writer, and DSL integration."""

import os
import shutil
import struct
import tempfile
import unittest
from monochord.core.midi import (
    MidiNote,
    MidiTrack,
    MidiFile,
    read_midi,
    write_midi,
    _encode_vlq,
    _read_vlq,
    _encode_track_events,
)
from monochord.dsl.api import (
    play_midi,
    run_track,
    get_session,
    Session,
    set_session,
    use_bpm,
    play,
    sleep,
)
from monochord.project import Project
from monochord.core.samples import set_active_project_path


class TestMidiVLQ(unittest.TestCase):
    """Tests variable-length quantity encoding and decoding."""

    def test_vlq_roundtrip(self):
        values = [0, 1, 64, 127, 128, 255, 16383, 16384, 0x1FFFFF, 0x0FFFFFFF]
        for val in values:
            encoded = _encode_vlq(val)
            decoded, offset = _read_vlq(encoded, 0)
            self.assertEqual(val, decoded, f"Failed for val={val}")
            self.assertEqual(len(encoded), offset)

    def test_vlq_known_bytes(self):
        self.assertEqual(_encode_vlq(0x00), bytes([0x00]))
        self.assertEqual(_encode_vlq(0x7F), bytes([0x7F]))
        self.assertEqual(_encode_vlq(0x80), bytes([0x81, 0x00]))
        self.assertEqual(_encode_vlq(0x2000), bytes([0xC0, 0x00]))
        self.assertEqual(_encode_vlq(0x3FFF), bytes([0xFF, 0x7F]))


class TestMidiReadWrite(unittest.TestCase):
    """Tests SMF reading and writing."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_write_and_read_format_0(self):
        mid_path = os.path.join(self.temp_dir, "test0.mid")
        notes = [
            MidiNote(note=60, start_beat=0.0, duration_beats=1.0, start_time=0.0, duration=0.5, velocity=80),
            MidiNote(note=64, start_beat=1.0, duration_beats=0.5, start_time=0.5, duration=0.25, velocity=90),
            MidiNote(note=67, start_beat=1.5, duration_beats=1.5, start_time=0.75, duration=0.75, velocity=100),
        ]
        write_midi(notes, mid_path, bpm=140.0, division=480)
        self.assertTrue(os.path.isfile(mid_path))

        mf = read_midi(mid_path)
        self.assertEqual(mf.format, 0)
        self.assertEqual(mf.division, 480)
        self.assertAlmostEqual(mf.initial_bpm, 140.0, places=1)
        self.assertEqual(len(mf.notes), 3)

        n0 = mf.notes[0]
        self.assertEqual(n0.note, 60)
        self.assertAlmostEqual(n0.start_beat, 0.0)
        self.assertAlmostEqual(n0.duration_beats, 1.0)
        self.assertEqual(n0.velocity, 80)

        n1 = mf.notes[1]
        self.assertEqual(n1.note, 64)
        self.assertAlmostEqual(n1.start_beat, 1.0)
        self.assertAlmostEqual(n1.duration_beats, 0.5)
        self.assertEqual(n1.velocity, 90)

        n2 = mf.notes[2]
        self.assertEqual(n2.note, 67)
        self.assertAlmostEqual(n2.start_beat, 1.5)
        self.assertAlmostEqual(n2.duration_beats, 1.5)
        self.assertEqual(n2.velocity, 100)

        self.assertEqual(mf.note_range, (60, 67))
        self.assertAlmostEqual(mf.duration_beats, 3.0)

    def test_midifile_iterable_and_len(self):
        mid_path = os.path.join(self.temp_dir, "test_iter.mid")
        notes = [
            MidiNote(note=60, start_beat=0.0, duration_beats=1.0, velocity=80),
            MidiNote(note=64, start_beat=1.0, duration_beats=0.5, velocity=90),
        ]
        write_midi(notes, mid_path, bpm=120.0)
        mf = read_midi(mid_path)
        iter_notes = [n.note for n in mf]
        self.assertEqual(iter_notes, [60, 64])
        self.assertEqual(len(mf), 2)

    def test_tuple_and_dict_input(self):
        mid_path = os.path.join(self.temp_dir, "test_alt.mid")
        raw_notes = [
            (0.0, 1.0, 62, 70, 0),  # tuple
            {"start_beat": 1.0, "duration_beats": 1.0, "note": 65, "velocity": 85, "channel": 1},  # dict
        ]
        write_midi(raw_notes, mid_path, bpm=120.0)
        mf = read_midi(mid_path)
        self.assertEqual(len(mf.notes), 2)
        self.assertEqual(mf.notes[0].note, 62)
        self.assertEqual(mf.notes[0].velocity, 70)
        self.assertEqual(mf.notes[1].note, 65)
        self.assertEqual(mf.notes[1].channel, 1)

    def test_tracks_note_names_and_beat_only_notes(self):
        """write_midi writes MidiTrack as Format 1 preserving track name, parses note names, and MidiNote needs no seconds."""
        mid_path = os.path.join(self.temp_dir, "tracks.mid")
        track = MidiTrack(index=0, name="bass")
        track.notes.append(MidiNote(note=36, start_beat=0.0, duration_beats=1.0, velocity=100))
        write_midi([track, (1.0, 1.0, "Eb3", 90)], mid_path, bpm=120)
        mf = read_midi(mid_path)
        self.assertEqual(mf.format, 1)
        self.assertEqual([n.note for n in mf.notes], [36, 51])
        self.assertEqual([n.note for n in mf.get_track("bass").notes], [36])

    def test_unknown_item_raises(self):
        with self.assertRaises(TypeError) as cm:
            write_midi(["C4"], os.path.join(self.temp_dir, "bad.mid"))
        self.assertIn("MidiNote", str(cm.exception))

    def test_write_midi_time_signature_meta_event(self):
        mid_path = os.path.join(self.temp_dir, "time_sig_3_4.mid")
        notes = [MidiNote(note=60, start_beat=0.0, duration_beats=1.0, velocity=80)]
        write_midi(notes, mid_path, time_signature=(3, 4))
        with open(mid_path, "rb") as f:
            raw = f.read()
        self.assertIn(b"\xff\x58\x04\x03\x02\x18\x08", raw)
        mf = read_midi(mid_path)
        self.assertEqual(mf.time_signature, (3, 4))

        mid_path_12_8 = os.path.join(self.temp_dir, "time_sig_12_8.mid")
        write_midi(notes, mid_path_12_8, time_signature=(12, 8))
        with open(mid_path_12_8, "rb") as f:
            raw12 = f.read()
        self.assertIn(b"\xff\x58\x04\x0c\x03\x18\x08", raw12)
        mf12 = read_midi(mid_path_12_8)
        self.assertEqual(mf12.time_signature, (12, 8))

        # String format "6/8"
        mid_path_6_8 = os.path.join(self.temp_dir, "time_sig_6_8.mid")
        write_midi(notes, mid_path_6_8, time_signature="6/8")
        mf6 = read_midi(mid_path_6_8)
        self.assertEqual(mf6.time_signature, (6, 8))

        # Default time signature is 4/4
        mid_path_default = os.path.join(self.temp_dir, "time_sig_def.mid")
        write_midi(notes, mid_path_default)
        with open(mid_path_default, "rb") as f:
            raw_def = f.read()
        self.assertIn(b"\xff\x58\x04\x04\x02\x18\x08", raw_def)
        mf_def = read_midi(mid_path_default)
        self.assertEqual(mf_def.time_signature, (4, 4))

        # Invalid denominator (not power of 2)
        with self.assertRaises(ValueError):
            write_midi(notes, os.path.join(self.temp_dir, "bad_den.mid"), time_signature=(3, 5))

        # Invalid string
        with self.assertRaises(ValueError):
            write_midi(notes, os.path.join(self.temp_dir, "bad_str.mid"), time_signature="bad")

    def test_run_track_midi_export_time_signature(self):
        mid_path = os.path.join(self.temp_dir, "export_ts.mid")
        from monochord.dsl.time import use_time_signature
        with run_track(output_wav=None, midi=mid_path, play_after=False):
            use_time_signature(3)
            play(60)
        with open(mid_path, "rb") as f:
            raw = f.read()
        self.assertIn(b"\xff\x58\x04\x03\x02\x18\x08", raw)
        mf = read_midi(mid_path)
        self.assertEqual(mf.time_signature, (3, 4))

    def test_mid_song_time_signature_changes_midi_export(self):
        mid_path = os.path.join(self.temp_dir, "mid_song_ts.mid")
        from monochord.dsl.time import bars, section, sleep, use_time_signature
        from monochord.dsl.threads import in_thread

        parent_bpb_after_fork = []

        with run_track(output_wav=None, midi=mid_path, play_after=False):
            use_time_signature(4, 4)
            self.assertAlmostEqual(bars(1), 4.0)
            play(60, sustain=1.0)
            sleep(bars(1))  # 4 beats -> beat 4.0

            use_time_signature(3, 4)
            self.assertAlmostEqual(bars(1), 3.0)
            play(62, sustain=1.0)
            sleep(bars(1))  # 3 beats -> beat 7.0

            use_time_signature(7, 8)
            self.assertAlmostEqual(bars(1), 3.5)

            @in_thread
            def child_override():
                # Child inherits 7/8 (3.5 beats/bar) at fork, then overrides locally to 5/4
                self.assertAlmostEqual(bars(1), 3.5)
                sleep(bars(1))  # beat 10.5 in child
                use_time_signature(5, 4)
                self.assertAlmostEqual(bars(1), 5.0)

            # Parent clock is still in 7/8 (3.5 beats/bar) at beat 7.0
            parent_bpb_after_fork.append(bars(1))
            with section("outro", bars=1):
                play(64, sustain=1.0)

        self.assertEqual(parent_bpb_after_fork, [3.5])

        with open(mid_path, "rb") as f:
            raw = f.read()
        self.assertIn(b"\xff\x58\x04\x04\x02\x18\x08", raw)
        self.assertIn(b"\xff\x58\x04\x03\x02\x18\x08", raw)
        self.assertIn(b"\xff\x58\x04\x07\x03\x18\x08", raw)
        self.assertIn(b"\xff\x58\x04\x05\x02\x18\x08", raw)

        mf = read_midi(mid_path)
        self.assertEqual(mf.time_signature, (4, 4))
        self.assertEqual(
            mf.time_signature_map,
            [(0.0, (4, 4)), (4.0, (3, 4)), (7.0, (7, 8)), (10.5, (5, 4))],
        )

        # Verify exact tick offsets of the FF 58 04 meta events on the Conductor track
        ts_meta = [
            (ev["tick"], ev["data"])
            for ev in mf.tracks[0].events
            if ev.get("type") == "meta" and ev.get("meta_type") == 0x58
        ]
        self.assertEqual(
            ts_meta,
            [
                (0, b"\x04\x02\x18\x08"),
                (4 * 480, b"\x03\x02\x18\x08"),
                (7 * 480, b"\x07\x03\x18\x08"),
                (int(10.5 * 480), b"\x05\x02\x18\x08"),
            ],
        )

    def test_write_midi_time_signature_changes_format0_and_format1(self):
        notes = [
            MidiNote(note=60, start_beat=0.0, duration_beats=1.0),
            MidiNote(note=62, start_beat=4.0, duration_beats=1.0),
            MidiNote(note=64, start_beat=7.0, duration_beats=1.0),
        ]
        ts_changes = [(0.0, (4, 4)), (4.0, (3, 4)), (7.0, "7/8")]

        for fmt in (0, 1):
            mid_path = os.path.join(self.temp_dir, f"ts_changes_f{fmt}.mid")
            write_midi(
                notes,
                mid_path,
                division=480,
                time_signature_changes=ts_changes,
                format=fmt,
            )
            mf = read_midi(mid_path)
            self.assertEqual(mf.time_signature, (4, 4))
            self.assertEqual(
                mf.time_signature_map,
                [(0.0, (4, 4)), (4.0, (3, 4)), (7.0, (7, 8))],
            )
            ts_meta = [
                (ev["tick"], ev["data"])
                for ev in mf.tracks[0].events
                if ev.get("type") == "meta" and ev.get("meta_type") == 0x58
            ]
            self.assertEqual(
                ts_meta,
                [
                    (0, b"\x04\x02\x18\x08"),
                    (1920, b"\x03\x02\x18\x08"),
                    (3360, b"\x07\x03\x18\x08"),
                ],
            )

    def test_time_signature_in_tempo_map_and_bus_fx(self):
        mid_path = os.path.join(self.temp_dir, "ts_tempo_bus.mid")
        from monochord.dsl.time import bars, sleep, tempo_map, use_time_signature
        from monochord.dsl.fx import bus

        with run_track(output_wav=None, midi=mid_path, play_after=False) as sess:
            # 1) At the start: 4/4 (4 beats)
            use_time_signature(4, 4)
            play(60, sustain=bars(1))
            sleep(bars(1))  # beat 4.0

            # 2) Inside a tempo_map entered mid-piece: 3/4 (3 beats)
            with tempo_map([(0, 120), (3, 90)], curve="linear"):
                use_time_signature(3, 4)
                self.assertAlmostEqual(bars(1), 3.0)
                play(62, sustain=bars(1))
                sleep(bars(1))  # beat 7.0

            # 3) Inside a bus(fx=...): 7/8 (3.5 beats)
            with bus("lead_bus", fx=[("reverb", {"mix": 0.2})]):
                use_time_signature(7, 8)
                self.assertAlmostEqual(bars(1), 3.5)
                play(64, sustain=bars(1))
                sleep(bars(1))  # beat 10.5

        self.assertAlmostEqual(sess.clock.logical_beats, 10.5)
        mf = read_midi(mid_path)
        self.assertEqual(
            mf.time_signature_map,
            [(0.0, (4, 4)), (4.0, (3, 4)), (7.0, (7, 8))],
        )
        ts_meta = [
            (ev["tick"], ev["data"])
            for ev in mf.tracks[0].events
            if ev.get("type") == "meta" and ev.get("meta_type") == 0x58
        ]
        self.assertEqual(
            ts_meta,
            [
                (0, b"\x04\x02\x18\x08"),
                (4 * 480, b"\x03\x02\x18\x08"),
                (7 * 480, b"\x07\x03\x18\x08"),
            ],
        )

    def test_running_status_and_meta_events(self):
        # Construct synthetic MIDI bytes with running status, tempo, track name, and time signature
        division = 480
        # MThd: Format 1, 2 tracks, division 480
        header = b"MThd\x00\x00\x00\x06\x00\x01\x00\x02\x01\xe0"

        # Track 0: Tempo track (name "Conductor", time sig 4/4, tempo 120 bpm at tick 0, tempo 150 bpm at tick 480)
        t0 = bytearray()
        # delta 0, track name (0xFF 0x03)
        t0.extend(b"\x00\xff\x03\x09Conductor")
        # delta 0, time sig 4/4 (0xFF 0x58 0x04 0x04 0x02 0x18 0x08)
        t0.extend(b"\x00\xff\x58\x04\x04\x02\x18\x08")
        # delta 0, tempo 120 bpm (500000 us/beat -> 0x07A120)
        t0.extend(b"\x00\xff\x51\x03\x07\xa1\x20")
        # delta 480 (1 beat), tempo 150 bpm (400000 us/beat -> 0x061A80)
        t0.extend(_encode_vlq(480))
        t0.extend(b"\xff\x51\x03\x06\x1a\x80")
        # delta 0, end of track
        t0.extend(b"\x00\xff\x2f\x00")
        t0_chunk = b"MTrk" + len(t0).to_bytes(4, "big") + bytes(t0)

        # Track 1: Notes with running status
        # Note on 60, vel 64 -> Note on 64, vel 70 (running status)
        t1 = bytearray()
        t1.extend(b"\x00\xff\x03\x05Piano")
        # delta 0: Note On ch 0, note 60, vel 64
        t1.extend(b"\x00\x90\x3c\x40")
        # delta 0: Running status Note On note 64, vel 70
        t1.extend(b"\x00\x40\x46")
        # delta 480: Note Off note 60 (running status Note Off 0x80)
        t1.extend(_encode_vlq(480))
        t1.extend(b"\x80\x3c\x00")
        # delta 0: Running status Note Off note 64
        t1.extend(b"\x00\x40\x00")
        # delta 0: End of track
        t1.extend(b"\x00\xff\x2f\x00")
        t1_chunk = b"MTrk" + len(t1).to_bytes(4, "big") + bytes(t1)

        raw_smf = header + t0_chunk + t1_chunk
        mf = read_midi(raw_smf)

        self.assertEqual(mf.format, 1)
        self.assertEqual(len(mf.tracks), 2)
        self.assertEqual(mf.tracks[0].name, "Conductor")
        self.assertEqual(mf.tracks[1].name, "Piano")
        self.assertEqual(len(mf.notes), 2)
        self.assertEqual(mf.notes[0].note, 60)
        self.assertEqual(mf.notes[1].note, 64)
        self.assertAlmostEqual(mf.notes[0].start_beat, 0.0)
        self.assertAlmostEqual(mf.notes[0].duration_beats, 1.0)
        self.assertEqual(mf.time_signature, (4, 4))
        self.assertEqual(len(mf.tempo_map), 2)
        self.assertEqual(mf.tempo_map[0], (0.0, 120.0))
        self.assertEqual(mf.tempo_map[1], (1.0, 150.0))

        # Test get_track
        trk = mf.get_track("Piano")
        self.assertEqual(trk.name, "Piano")
        self.assertEqual(len(trk.notes), 2)

    def test_invalid_midi_file(self):
        with self.assertRaises(ValueError):
            read_midi(b"NOT_A_MIDI_FILE")
        with self.assertRaises(ValueError):
            read_midi(b"MThd\x00\x00\x00\x04\x00\x01\x00\x01")  # truncated header

    def test_overlapping_notes_same_pitch(self):
        mid_path = os.path.join(self.temp_dir, "overlap.mid")
        notes = [
            MidiNote(note=60, start_beat=0.0, duration_beats=2.0, start_time=0.0, duration=1.0, velocity=80),
            MidiNote(note=60, start_beat=1.0, duration_beats=2.0, start_time=0.5, duration=1.0, velocity=90),
        ]
        write_midi(notes, mid_path, bpm=120.0, division=480)
        mf = read_midi(mid_path)
        self.assertEqual(len(mf.notes), 2)
        n0, n1 = mf.notes[0], mf.notes[1]
        self.assertEqual(n0.note, 60)
        self.assertAlmostEqual(n0.start_beat, 0.0)
        self.assertAlmostEqual(n0.duration_beats, 2.0)
        self.assertEqual(n0.velocity, 80)
        self.assertEqual(n1.note, 60)
        self.assertAlmostEqual(n1.start_beat, 1.0)
        self.assertAlmostEqual(n1.duration_beats, 2.0)
        self.assertEqual(n1.velocity, 90)

    def test_smpte_division_raises(self):
        # MThd with division <= 0 (e.g. division = 0 or negative SMPTE division)
        # fmt=0, n_tracks=1, division=0
        raw_div0 = b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x00\x00"
        with self.assertRaises(ValueError):
            read_midi(raw_div0)

        # fmt=0, n_tracks=1, division=-24 frames (0xE800 as signed short = -6144)
        raw_smpte = struct.pack(">4sIHHh", b"MThd", 6, 0, 1, -24)
        with self.assertRaises(ValueError):
            read_midi(raw_smpte)

    def test_tempo_map_in_beats_and_roundtrip(self):
        from monochord.dsl.time import use_tempo_map, get_current_clock

        mid_path1 = os.path.join(self.temp_dir, "tempo1.mid")
        mid_path2 = os.path.join(self.temp_dir, "tempo2.mid")
        notes = [
            MidiNote(note=60, start_beat=0.0, duration_beats=2.0, velocity=80),
            MidiNote(note=64, start_beat=2.0, duration_beats=1.5, velocity=90),
            MidiNote(note=67, start_beat=3.5, duration_beats=1.0, velocity=100),
        ]
        tempo_changes = [(0.0, 120.0), (2.0, 60.0), (3.5, 90.0)]
        write_midi(notes, mid_path1, division=480, tempo_changes=tempo_changes)

        mf1 = read_midi(mid_path1)
        self.assertEqual(len(mf1.tempo_map), 3)
        for (got_beat, got_bpm), (exp_beat, exp_bpm) in zip(mf1.tempo_map, tempo_changes):
            self.assertAlmostEqual(got_beat, exp_beat, places=4)
            self.assertAlmostEqual(got_bpm, exp_bpm, places=2)

        # Verify note seconds: beat 0..2 at 120 BPM = 1.0s; beat 2..3.5 at 60 BPM = 1.5s; beat 3.5..4.5 at 90 BPM = 2/3s
        self.assertAlmostEqual(mf1.notes[0].start_time, 0.0, places=3)
        self.assertAlmostEqual(mf1.notes[0].duration, 1.0, places=3)
        self.assertAlmostEqual(mf1.notes[1].start_time, 1.0, places=3)
        self.assertAlmostEqual(mf1.notes[1].duration, 1.5, places=3)
        self.assertAlmostEqual(mf1.notes[2].start_time, 2.5, places=3)
        self.assertAlmostEqual(mf1.notes[2].duration, 60.0 / 90.0, places=3)

        # Round-trip through write_midi(..., tempo_changes=mf1.tempo_map)
        write_midi(mf1.notes, mid_path2, division=960, tempo_changes=mf1.tempo_map)
        mf2 = read_midi(mid_path2)
        self.assertEqual(len(mf2.tempo_map), 3)
        for (b1, bpm1), (b2, bpm2) in zip(mf1.tempo_map, mf2.tempo_map):
            self.assertAlmostEqual(b1, b2, places=4)
            self.assertAlmostEqual(bpm1, bpm2, places=2)
        for n1, n2 in zip(mf1.notes, mf2.notes):
            self.assertAlmostEqual(n1.start_beat, n2.start_beat, places=4)
            self.assertAlmostEqual(n1.duration_beats, n2.duration_beats, places=4)
            self.assertAlmostEqual(n1.start_time, n2.start_time, places=3)
            self.assertAlmostEqual(n1.duration, n2.duration, places=3)

        # Round-trip into use_tempo_map(mf1.tempo_map)
        with run_track(output_wav=None, play_after=False):
            tm = use_tempo_map(mf1.tempo_map, curve="step")
            self.assertAlmostEqual(tm.bpm_at(0.0), 120.0, places=2)
            self.assertAlmostEqual(tm.bpm_at(2.0), 60.0, places=2)
            self.assertAlmostEqual(tm.bpm_at(3.5), 90.0, places=2)
            clock = get_current_clock()
            sleep(2.0)
            self.assertAlmostEqual(clock.logical_seconds, 1.0, places=3)
            sleep(1.5)
            self.assertAlmostEqual(clock.logical_seconds, 2.5, places=3)

    def test_write_and_read_tempo_change_after_tick_zero(self):
        # Quickfix 2: write_midi with tempo_changes not starting at tick 0
        mid_path = os.path.join(self.temp_dir, "t_tempo_chg.mid")
        notes = [
            (0, 1, 60, 100, 0),
            (4, 1, 62, 100, 0),
            (8, 1, 64, 100, 0),
        ]
        write_midi(notes, mid_path, bpm=120, tempo_changes=[(4, 60.0)])
        mf = read_midi(mid_path)
        self.assertEqual(mf.tempo_map, [(0.0, 120.0), (4.0, 60.0)])
        self.assertAlmostEqual(mf.initial_bpm, 120.0)
        self.assertEqual(len(mf.notes), 3)
        self.assertAlmostEqual(mf.notes[0].start_time, 0.0, places=3)
        self.assertAlmostEqual(mf.notes[1].start_time, 2.0, places=3)
        self.assertAlmostEqual(mf.notes[2].start_time, 6.0, places=3)

    def test_write_and_read_tempo_change_non_120_initial_bpm(self):
        # Quickfix 2: write_midi with bpm=90 and tempo_changes=[(3, 180.0)]
        mid_path = os.path.join(self.temp_dir, "t_tempo_90.mid")
        notes = [
            (0, 1, 60, 100, 0),
            (3, 1, 64, 100, 0),
        ]
        write_midi(notes, mid_path, bpm=90, tempo_changes=[(3, 180.0)])
        mf = read_midi(mid_path)
        self.assertEqual(mf.tempo_map, [(0.0, 90.0), (3.0, 180.0)])
        self.assertAlmostEqual(mf.initial_bpm, 90.0)
        self.assertEqual(len(mf.notes), 2)
        self.assertAlmostEqual(mf.notes[0].start_time, 0.0, places=3)
        # 3 beats @ 90 BPM: 3 * (60.0 / 90.0) = 2.0s
        self.assertAlmostEqual(mf.notes[1].start_time, 2.0, places=3)

    def test_read_midi_hand_built_smf_without_tick_zero_tempo(self):
        # Hand-built SMF without Set Tempo at tick 0:
        # Per SMF spec, default tempo before the first Set Tempo is 120 BPM.
        division = 480
        # MThd: Format 0, 1 track, division 480
        header = b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x01\xe0"

        trk = bytearray()
        # delta 0: Note On ch 0, note 60, vel 100
        trk.extend(b"\x00\x90\x3c\x64")
        # delta 480: Note Off ch 0, note 60, vel 0
        trk.extend(_encode_vlq(480))
        trk.extend(b"\x80\x3c\x00")
        # delta 1440 (total tick 1920 = beat 4): Set Tempo 60 BPM (1,000,000 us/beat = 0x0F4240)
        trk.extend(_encode_vlq(1440))
        trk.extend(b"\xff\x51\x03\x0f\x42\x40")
        # delta 0: Note On ch 0, note 64, vel 100 at tick 1920
        trk.extend(b"\x00\x90\x40\x64")
        # delta 480: Note Off ch 0, note 64, vel 0 at tick 2400
        trk.extend(_encode_vlq(480))
        trk.extend(b"\x80\x40\x00")
        # delta 0: End of Track
        trk.extend(b"\x00\xff\x2f\x00")

        raw_smf = header + b"MTrk" + len(trk).to_bytes(4, "big") + bytes(trk)
        mf = read_midi(raw_smf)

        self.assertAlmostEqual(mf.initial_bpm, 120.0)
        self.assertEqual(mf.tempo_map, [(0.0, 120.0), (4.0, 60.0)])
        self.assertEqual(len(mf.notes), 2)
        self.assertAlmostEqual(mf.notes[0].start_time, 0.0, places=3)
        # Note at beat 4 should start at 2.0s (4 beats @ 120 BPM)
        self.assertAlmostEqual(mf.notes[1].start_time, 2.0, places=3)

    def test_read_midi_dedup_tempo_at_same_tick(self):
        # Two Set Tempo events at tick 0: 100 BPM followed by 140 BPM -> 140 BPM wins
        header = b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x01\xe0"
        trk = bytearray()
        # delta 0: Set Tempo 100 BPM (600,000 us = 0x0927C0)
        trk.extend(b"\x00\xff\x51\x03\x09\x27\xc0")
        # delta 0: Set Tempo 140 BPM (428,571 us = 0x068A1B)
        trk.extend(b"\x00\xff\x51\x03\x06\x8a\x1b")
        trk.extend(b"\x00\xff\x2f\x00")
        raw = header + b"MTrk" + len(trk).to_bytes(4, "big") + bytes(trk)
        mf = read_midi(raw)
        self.assertEqual(len(mf.tempo_map), 1)
        self.assertAlmostEqual(mf.initial_bpm, 140.0, delta=0.5)
        self.assertAlmostEqual(mf.tempo_map[0][1], 140.0, delta=0.5)

    def test_write_midi_format1_tempo_after_tick_zero_and_invalid_bpm(self):
        mid_path = os.path.join(self.temp_dir, "t_fmt1_tempo.mid")
        notes = [
            (0, 1, 60, 100, 0),
            (4, 1, 64, 100, 0),
            (0, 1, 36, 100, 1),
            (8, 1, 43, 100, 1),
        ]
        write_midi(notes, mid_path, bpm=120, format=1, tempo_changes=[(4, 60.0)])
        mf = read_midi(mid_path)
        self.assertEqual(mf.tempo_map, [(0.0, 120.0), (4.0, 60.0)])
        self.assertAlmostEqual(mf.initial_bpm, 120.0)
        by_beat = sorted(mf.notes, key=lambda n: (n.start_beat, n.note))
        self.assertAlmostEqual(by_beat[0].start_time, 0.0, places=3)
        self.assertAlmostEqual(by_beat[2].start_time, 2.0, places=3)
        self.assertAlmostEqual(by_beat[3].start_time, 6.0, places=3)

        for bad_bpm in (0, -120, 1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                write_midi([(0, 1, 60)], os.path.join(self.temp_dir, "bad.mid"), bpm=bad_bpm)
        with self.assertRaises(ValueError):
            write_midi([(0, 1, 60)], os.path.join(self.temp_dir, "bad2.mid"), bpm=120, tempo_changes=[(4, -60.0)])


class TestMidiDSL(unittest.TestCase):
    """Tests DSL integration: play_midi() and run_track(midi=...)."""

    def setUp(self):
        self.session = Session()
        self.prev = set_session(self.session)
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        set_session(self.prev)
        set_active_project_path(None)
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_sample_midi(self) -> str:
        path = os.path.join(self.temp_dir, "tune.mid")
        notes = [
            MidiNote(note=60, start_beat=0.0, duration_beats=1.0, start_time=0.0, duration=0.5, velocity=90, channel=0),
            MidiNote(note=64, start_beat=1.0, duration_beats=1.0, start_time=0.5, duration=0.5, velocity=100, channel=0),
            MidiNote(note=48, start_beat=0.0, duration_beats=2.0, start_time=0.0, duration=1.0, velocity=80, channel=1),
        ]
        write_midi(notes, path, bpm=120.0)
        return path

    def test_midi_function_filter(self):
        path = self._create_sample_midi()
        all_notes = play_midi(path, advance=False)
        self.assertEqual(len(all_notes), 3)

        ch0_notes = play_midi(path, channel=0, advance=False)
        self.assertEqual(len(ch0_notes), 2)
        self.assertTrue(all(n.channel == 0 for n in ch0_notes))

        ch1_notes = play_midi(path, channel=1, advance=False)
        self.assertEqual(len(ch1_notes), 1)
        self.assertEqual(ch1_notes[0].note, 48)

    def test_play_midi_scheduling_and_advance(self):
        path = self._create_sample_midi()
        clock = self.session.clock
        clock.reset()

        self.assertEqual(clock.logical_beats, 0.0)
        # Advance True should advance clock by sequence duration (2.0 beats)
        played = play_midi(path, advance=True)
        self.assertEqual(len(played), 3)
        self.assertEqual(len(self.session.backend.events), 3)
        self.assertAlmostEqual(clock.logical_beats, 2.0)

        # Advance False should not advance clock
        play_midi(path, advance=False)
        self.assertEqual(len(self.session.backend.events), 6)
        self.assertAlmostEqual(clock.logical_beats, 2.0)

    def test_play_midi_transposition_and_routing(self):
        path = self._create_sample_midi()
        self.session.backend.reset()

        # Play with transpose +12 (one octave up) and channel routing
        play_midi(
            path,
            transpose=12,
            channel_synths={0: "saw", 1: "beep"},
            advance=False,
        )

        events = self.session.backend.events
        self.assertEqual(len(events), 3)

        # events[0] is note 48 (channel 1 -> "beep" / "sine"), transposed to 60 (261.63 Hz)
        self.assertEqual(events[0].synth, "sine")
        self.assertAlmostEqual(events[0].freq, 261.63, delta=0.5)

        # events[1] is note 60 (channel 0 -> "saw"), transposed to 72 (523.25 Hz)
        self.assertEqual(events[1].synth, "saw")
        self.assertAlmostEqual(events[1].freq, 523.25, delta=0.5)

        # events[2] is note 64 (channel 0 -> "saw"), transposed to 76 (659.25 Hz)
        self.assertEqual(events[2].synth, "saw")
        self.assertAlmostEqual(events[2].freq, 659.25, delta=0.5)

    def test_play_midi_quantize(self):
        notes = [
            MidiNote(note=60, start_beat=0.12, duration_beats=0.91, start_time=0.0, duration=0.4),
        ]
        self.session.backend.reset()
        play_midi(notes, quantize=0.5, advance=False)
        self.assertEqual(len(self.session.backend.events), 1)
        evt = self.session.backend.events[0]
        # start_beat 0.12 quantized to 0.5 grid -> 0.0; duration 0.91 quantized -> 1.0
        self.assertAlmostEqual(evt.start_time, 0.0)

    def test_play_midi_unknown_synth_param(self):
        path = self._create_sample_midi()
        with self.assertRaises(TypeError) as ctx_unk:
            play_midi(path, synth="saw", unknown_nonexistent_arg=123)
        self.assertIn("play_midi() with synth 'saw'", str(ctx_unk.exception))
        self.assertIn("unknown_nonexistent_arg", str(ctx_unk.exception))

        # Close-match hint and valid parameters list
        with self.assertRaises(TypeError) as ctx_hint:
            play_midi(path, synth="pluck", dampp=0.5)
        self.assertIn("play_midi() with synth 'pluck'", str(ctx_hint.exception))
        self.assertIn("did you mean 'damp'?", str(ctx_hint.exception))
        self.assertIn("pluck_decay", str(ctx_hint.exception))

        # Cross-synth parameter hint
        with self.assertRaises(TypeError) as ctx_cross:
            play_midi(path, synth="saw", vowel="a")
        self.assertIn("play_midi() with synth 'saw'", str(ctx_cross.exception))
        self.assertIn("'vowel' is for synth 'formant'", str(ctx_cross.exception))
        self.assertNotIn("valid parameters are []", str(ctx_cross.exception))
        self.assertIn("'cutoff'", str(ctx_cross.exception))

        # Invalid parameter values raise ValueError
        with self.assertRaises(ValueError):
            play_midi(path, synth="pluck", noise=2.0)
        with self.assertRaises(ValueError):
            play_midi(path, synth="saw", body="nonexistent_body")
        with self.assertRaises(ValueError):
            play_midi(path, synth="saw", res=1.0)

    def test_play_midi_accepts_all_play_synth_params_in_check_and_render(self):
        from monochord.check import check_script
        from monochord.render import render_script
        from monochord.dsl.time import tempo_map
        from monochord.dsl.fx import bus, fx

        path = self._create_sample_midi()
        self.session.backend.reset()
        use_bpm(120)  # 1 beat = 0.5s

        # 1) At the start: pluck with vibrato_*, noise, noise_cutoff, body, damp, pluck_decay, detune_cents, slide
        play_midi(
            path,
            synth="pluck",
            vibrato_rate=5.0,
            vibrato_depth=0.25,
            vibrato_delay=0.5,
            vibrato_onset=0.5,
            noise=0.1,
            noise_cutoff=2800,
            body="guitar",
            damp=0.95,
            pluck_decay=0.8,
            detune_cents=50.0,
            cutoff=90,
            cutoff_peak=110,
            cutoff_decay=1.0,
            res=0.3,
            slide=2,
            slide_dur=0.5,
        )
        ev0 = self.session.backend.events[0]
        self.assertEqual(ev0.synth, "pluck")
        self.assertAlmostEqual(ev0.extra_params["vibrato_rate"], 5.0)
        self.assertAlmostEqual(ev0.extra_params["vibrato_depth"], 0.25)
        self.assertAlmostEqual(ev0.extra_params["vibrato_delay"], 0.25)
        self.assertAlmostEqual(ev0.extra_params["vibrato_onset"], 0.25)
        self.assertAlmostEqual(ev0.extra_params["noise"], 0.1)
        self.assertAlmostEqual(ev0.extra_params["noise_cutoff"], 2800.0)
        self.assertEqual(ev0.extra_params["body"], "guitar")
        self.assertAlmostEqual(ev0.extra_params["damp"], 0.95)
        self.assertAlmostEqual(ev0.extra_params["pluck_decay"], 0.8)
        self.assertAlmostEqual(ev0.cutoff, 90.0)
        self.assertAlmostEqual(ev0.cutoff_peak, 110.0)
        self.assertAlmostEqual(ev0.cutoff_decay, 0.5)
        self.assertAlmostEqual(ev0.res, 0.3)
        self.assertAlmostEqual(ev0.slide_dur, 0.25)

        # 2) Inside a tempo_map entered mid-piece (60 BPM -> 1 beat = 1.0s)
        with tempo_map([(0, 60), (4, 60)], curve="step"):
            play_midi(
                path,
                synth="pluck",
                vibrato_rate=5.0,
                vibrato_delay=0.5,
                vibrato_onset=0.5,
                cutoff_decay=1.0,
                slide=2,
                slide_dur=0.5,
                noise=0.1,
            )
        ev_tm = self.session.backend.events[3]
        self.assertAlmostEqual(ev_tm.extra_params["vibrato_delay"], 0.5)
        self.assertAlmostEqual(ev_tm.extra_params["vibrato_onset"], 0.5)
        self.assertAlmostEqual(ev_tm.cutoff_decay, 1.0)
        self.assertAlmostEqual(ev_tm.slide_dur, 0.5)

        # 3) Inside a bus(fx=...) at 120 BPM (1 beat = 0.5s)
        with bus("lute_bus", fx=[fx("reverb", mix=0.2)]):
            play_midi(
                path,
                synth="pluck",
                vibrato_rate=5.0,
                vibrato_delay=0.5,
                vibrato_onset=0.5,
                cutoff_decay=1.0,
                noise=0.1,
            )
        ev_bus = self.session.backend.events[6]
        self.assertEqual(ev_bus.bus, "lute_bus")
        self.assertAlmostEqual(ev_bus.extra_params["vibrato_delay"], 0.25)
        self.assertAlmostEqual(ev_bus.extra_params["vibrato_onset"], 0.25)
        self.assertAlmostEqual(ev_bus.cutoff_decay, 0.5)

        # 4) Verify check_script and render_script both accept play_midi(..., synth="pluck", vibrato_rate=5, noise=0.1)
        script_path = os.path.join(self.temp_dir, "pluck_midi.py")
        wav_path = os.path.join(self.temp_dir, "pluck_midi.wav")
        with open(script_path, "w") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track({wav_path!r}, play_after=False):\n"
                "    use_bpm(120)\n"
                f"    play_midi({path!r}, synth='pluck', vibrato_rate=5, vibrato_depth=0.2, noise=0.1, body='guitar')\n"
            )
        chk = check_script(script_path)
        self.assertTrue(chk["ok"], chk)
        self.assertEqual(chk["tracks"][0]["notes"], 3)

        rnd = render_script(script_path, output=wav_path, lufs=False)
        self.assertTrue(rnd["ok"], rnd)
        self.assertEqual(rnd["tracks"][0]["notes"], 3)
        self.assertTrue(os.path.isfile(wav_path))
        self.assertGreater(rnd["tracks"][0]["peak"], 0.01)

    def test_run_track_midi_export(self):
        wav_path = os.path.join(self.temp_dir, "out.wav")
        mid_path = os.path.join(self.temp_dir, "out.mid")

        with run_track(output_wav=wav_path, midi=mid_path, play_after=False):
            use_bpm(120)
            play("C4", release=1.0)
            sleep(1.0)
            play("G4", release=0.5)

        self.assertTrue(os.path.isfile(wav_path))
        self.assertTrue(os.path.isfile(mid_path))

        mf = read_midi(mid_path)
        self.assertEqual(len(mf.notes), 2)
        self.assertEqual(mf.notes[0].note, 60)
        self.assertAlmostEqual(mf.notes[0].start_beat, 0.0, places=2)
        self.assertEqual(mf.notes[1].note, 67)
        self.assertAlmostEqual(mf.notes[1].start_beat, 1.0, places=2)

    def test_run_track_midi_only(self):
        mid_path = os.path.join(self.temp_dir, "only.mid")
        with run_track(output_wav=None, midi=mid_path, play_after=False):
            use_bpm(100)
            play(72)

        self.assertTrue(os.path.isfile(mid_path))
        mf = read_midi(mid_path)
        self.assertEqual(len(mf.notes), 1)
        self.assertEqual(mf.notes[0].note, 72)

    def test_write_midi_format_1(self):
        mid_path = os.path.join(self.temp_dir, "multi.mid")
        t1 = MidiTrack(index=1, name="lead", notes=[MidiNote(note=60, start_beat=0.0, duration_beats=1.0, velocity=90, channel=0)])
        t2 = MidiTrack(index=2, name="bass", notes=[MidiNote(note=36, start_beat=1.0, duration_beats=2.0, velocity=80, channel=1)])
        write_midi(tracks=[t1, t2], output_path=mid_path, bpm=120, time_signature=(3, 4), format=1)

        mf = read_midi(mid_path)
        self.assertEqual(mf.format, 1)
        self.assertEqual(len(mf.tracks), 3)  # Conductor + lead + bass
        self.assertEqual(mf.tracks[0].name, "Conductor")
        self.assertEqual(mf.time_signature, (3, 4))
        self.assertEqual(mf.get_track("lead").notes[0].note, 60)
        self.assertEqual(mf.get_track("bass").notes[0].note, 36)
        self.assertEqual(mf.get_track("bass").notes[0].channel, 1)

    def test_write_midi_positional_miditracks_writes_format_1_and_preserves_names(self):
        from monochord.check import check_script

        t_a = MidiTrack(index=0, name="motif", notes=[MidiNote(note=62, start_beat=0.0, duration_beats=1.0, velocity=95, channel=0)])
        t_b = MidiTrack(index=1, name="answer", notes=[MidiNote(note=64, start_beat=2.0, duration_beats=1.0, velocity=85, channel=1)])

        pos_path = os.path.join(self.temp_dir, "pos_tracks.mid")
        kw_path = os.path.join(self.temp_dir, "kw_tracks.mid")
        single_path = os.path.join(self.temp_dir, "single_track.mid")

        write_midi([t_a, t_b], pos_path, bpm=64)
        write_midi(tracks=[t_a, t_b], output_path=kw_path, bpm=64)
        write_midi(t_a, single_path, bpm=64)

        with open(pos_path, "rb") as f1, open(kw_path, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

        mf = read_midi(pos_path)
        self.assertEqual(mf.format, 1)
        self.assertEqual([(t.index, t.name) for t in mf.tracks], [(0, "Conductor"), (1, "motif"), (2, "answer")])
        self.assertEqual([(n.note, n.channel, n.velocity) for n in mf.get_track("motif").notes], [(62, 0, 95)])
        self.assertEqual([(n.note, n.channel, n.velocity) for n in mf.get_track("answer").notes], [(64, 1, 85)])

        mf_single = read_midi(single_path)
        self.assertEqual(mf_single.format, 1)
        self.assertEqual([(t.index, t.name) for t in mf_single.tracks], [(0, "Conductor"), (1, "motif")])
        self.assertEqual([n.note for n in mf_single.get_track("motif").notes], [62])

        # Passing both positional/keyword notes and tracks raises ValueError
        with self.assertRaises(ValueError) as cm:
            write_midi([t_a], os.path.join(self.temp_dir, "conflict.mid"), tracks=[t_b])
        self.assertIn("tracks", str(cm.exception))

        # Verify dry-run (monochord check) preserves separate named tracks in memory
        script_path = os.path.join(self.temp_dir, "check_tracks.py")
        with open(script_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord.core.midi import MidiNote, MidiTrack, read_midi, write_midi\n"
                "a = MidiTrack(index=0, name='motif', notes=[MidiNote(note=62, start_beat=0.0, duration_beats=1.0)])\n"
                "b = MidiTrack(index=1, name='answer', notes=[MidiNote(note=64, start_beat=2.0, duration_beats=1.0, channel=1)])\n"
                "write_midi([a, b], 'render/chaconne.mid', bpm=64)\n"
                "mf = read_midi('render/chaconne.mid')\n"
                "assert mf.format == 1\n"
                "assert [t.name for t in mf.tracks] == ['Conductor', 'motif', 'answer']\n"
                "with run_track('render/song.wav', play_after=False):\n"
                "    use_bpm(64)\n"
                "    play_midi('render/chaconne.mid', track='motif')\n"
                "    play_midi('render/chaconne.mid', track='answer')\n"
            )
        cwd = os.getcwd()
        try:
            os.chdir(self.temp_dir)
            rep = check_script(script_path)
            self.assertTrue(rep["ok"], rep)
            self.assertFalse(os.path.exists(os.path.join(self.temp_dir, "render", "chaconne.mid")))
            self.assertEqual(rep["tracks"][0]["notes"], 2)
        finally:
            os.chdir(cwd)

    def test_run_track_type_1_smf_matching_stems(self):
        from monochord.dsl.api import in_thread, sample, use_synth
        mid_path = os.path.join(self.temp_dir, "stems.mid")

        sess_ref = None
        with run_track(output_wav=None, midi=mid_path, play_after=False) as session:
            sess_ref = session
            use_bpm(120)

            @in_thread(name="bass")
            def bass():
                # Note with sustain=1.0, release=2.0 -> gate duration should be 1.0 beat, NOT 3.0 beats
                play(36, sustain=1.0, release=2.0, amp=0.2)
                sleep(1.0)
                # Note with sustain=0.5, release=1.0, amp=0.8
                play(38, sustain=0.5, release=1.0, amp=0.8)

            @in_thread(name="drums")
            def drums():
                # Bundled kit GM mapping: kick 36, snare 38, hat_closed 42, cowbell 56
                sample("kick", amp=0.4)
                sleep(0.5)
                sample("snare", amp=0.9)
                sleep(0.5)
                sample("hat_closed", amp=0.6)
                sleep(0.5)
                sample("cowbell", amp=0.5)
                # Loop sample: expected skip -> info, not warning
                sample("loop_amen", amp=0.5)

            @in_thread(name="fx")
            def fx():
                # Unpitched synth: expected skip -> info, not warning
                play(60, synth="noise")

        self.assertTrue(os.path.isfile(mid_path))
        mf = read_midi(mid_path)
        self.assertEqual(mf.format, 1)

        # Conductor track exists
        self.assertEqual(mf.tracks[0].name, "Conductor")

        # Track "bass"
        bass_track = mf.get_track("bass")
        self.assertEqual(len(bass_track.notes), 2)
        # Gate duration test: note 36 has gate duration 1.0 (sustain 1.0), not 3.0 (sustain + release)
        self.assertEqual(bass_track.notes[0].note, 36)
        self.assertAlmostEqual(bass_track.notes[0].duration_beats, 1.0, places=2)
        # Note 38 has gate duration 0.5
        self.assertEqual(bass_track.notes[1].note, 38)
        self.assertAlmostEqual(bass_track.notes[1].duration_beats, 0.5, places=2)
        # Dynamic velocity test: min amp (0.2) maps to 40, max amp (0.8) maps to 115
        self.assertEqual(bass_track.notes[0].velocity, 40)
        self.assertEqual(bass_track.notes[1].velocity, 115)

        # Track "drums"
        drums_track = mf.get_track("drums")
        # kick, snare, hat_closed, cowbell mapped (loop_amen skipped)
        self.assertEqual(len(drums_track.notes), 4)
        self.assertEqual(drums_track.notes[0].note, 36)  # kick
        self.assertEqual(drums_track.notes[1].note, 38)  # snare
        self.assertEqual(drums_track.notes[2].note, 42)  # hat_closed
        self.assertEqual(drums_track.notes[3].note, 56)  # cowbell
        # All drum notes on Channel 10 (channel index 9)
        for n in drums_track.notes:
            self.assertEqual(n.channel, 9)
        # Dynamic velocity on drums: min amp (0.4) maps to 40, max amp (0.9) maps to 115
        self.assertEqual(drums_track.notes[0].velocity, 40)
        self.assertEqual(drums_track.notes[1].velocity, 115)

        # Expected skips (noise synths, loops) go to info, not warnings
        self.assertEqual(sess_ref.warnings, [])
        info_str = " ".join(sess_ref.info)
        self.assertIn("loop_amen", info_str)
        self.assertIn("noise", info_str)
        self.assertNotIn("cowbell", info_str)
        # Empty "fx" thread (noise only) must not produce a 0-note track
        self.assertEqual([t.name for t in mf.tracks], ["Conductor", "bass", "drums"])

    def test_midi_export_filters_bus_stems_and_empty_tracks(self):
        from monochord.dsl.api import bus, fx, in_thread, sample

        # 1) Song with send bus ("hall"), threads with melodic notes, drum notes,
        #    and unpitched-only events on "main" and an "air" thread.
        mid_bus = os.path.join(self.temp_dir, "bus_stems.mid")
        with run_track(output_wav=None, midi=mid_bus, play_after=False):
            use_bpm(120)
            # Unpitched event on "main" so "main" is in backend.stem_sources() but has 0 MidiNotes
            play(60, synth="noise", sustain=0.25, release=0.0)

            with bus("hall", fx=fx("reverb", room=0.8), send=0.3):
                @in_thread(name="air")
                def air():
                    play(60, synth="pink_noise", sustain=0.5, release=0.0)
                    sample("loop_amen", amp=0.3)

                @in_thread(name="bass")
                def bass():
                    play(36, sustain=0.5, release=0.0)

                @in_thread(name="drums")
                def drums():
                    sample("kick", amp=0.8)

                @in_thread(name="vibes")
                def vibes():
                    play(60, sustain=0.5, release=0.0)

        mf_bus = read_midi(mid_bus)
        self.assertEqual(
            [t.name for t in mf_bus.tracks],
            ["Conductor", "bass", "drums", "vibes"],
        )
        for trk in mf_bus.tracks[1:]:
            self.assertGreater(len(trk.notes), 0, f"Track {trk.name!r} should not be empty")
        self.assertEqual(mf_bus.get_track("bass").notes[0].channel, 0)
        self.assertEqual(mf_bus.get_track("drums").notes[0].channel, 9)
        self.assertEqual(mf_bus.get_track("vibes").notes[0].channel, 1)

        # 2) When "main" DOES have MIDI notes alongside @in_thread threads, "main" comes first
        mid_main = os.path.join(self.temp_dir, "with_main.mid")
        with run_track(output_wav=None, midi=mid_main, play_after=False):
            use_bpm(120)
            play(60, sustain=0.5, release=0.0)

            with bus("hall", fx=fx("reverb", room=0.6), send=0.25):
                @in_thread(name="arp")
                def arp():
                    play(64, sustain=0.5, release=0.0)

                @in_thread(name="bass")
                def bass2():
                    play(36, sustain=0.5, release=0.0)

        mf_main = read_midi(mid_main)
        self.assertEqual(
            [t.name for t in mf_main.tracks],
            ["Conductor", "main", "arp", "bass"],
        )
        self.assertEqual(mf_main.get_track("main").notes[0].channel, 0)
        self.assertEqual(mf_main.get_track("arp").notes[0].channel, 1)
        self.assertEqual(mf_main.get_track("bass").notes[0].channel, 2)

        # 3) When the entire session has zero MIDI notes, keep a single empty "main" track
        mid_empty = os.path.join(self.temp_dir, "empty_session.mid")
        with run_track(output_wav=None, midi=mid_empty, play_after=False):
            use_bpm(120)
            sleep(1.0)

        mf_empty = read_midi(mid_empty)
        self.assertEqual([t.name for t in mf_empty.tracks], ["Conductor", "main"])
        self.assertEqual(mf_empty.get_track("main").notes, [])

        mid_unpitched = os.path.join(self.temp_dir, "unpitched_only.mid")
        with run_track(output_wav=None, midi=mid_unpitched, play_after=False):
            use_bpm(120)
            with bus("hall", fx=fx("reverb", room=0.5), send=0.2):
                @in_thread(name="fx_noise")
                def fx_noise():
                    play(60, synth="noise", sustain=0.5, release=0.0)
                    sample("loop_amen", amp=0.4)

        mf_unpitched = read_midi(mid_unpitched)
        self.assertEqual([t.name for t in mf_unpitched.tracks], ["Conductor", "main"])
        self.assertEqual(mf_unpitched.get_track("main").notes, [])

    def test_whisper_quiet_thread_velocity_scaling(self):
        from monochord.dsl.api import in_thread

        mid_path = os.path.join(self.temp_dir, "whisper.mid")
        with run_track(output_wav=None, midi=mid_path, play_after=False):
            use_bpm(120)

            @in_thread(name="main_piano")
            def main_piano():
                # Normal thread (max_amp = 0.8 >= 0.1) preserves [40, 115]
                play(60, sustain=0.5, release=0.0, amp=0.2)
                sleep(0.5)
                play(64, sustain=0.5, release=0.0, amp=0.8)

            @in_thread(name="piano_pedal")
            def piano_pedal():
                # Whisper-quiet varying thread (max_amp = 0.0064 < 0.1, scale = 0.064)
                play(36, sustain=0.5, release=0.0, amp=0.002)
                sleep(0.5)
                play(43, sustain=0.5, release=0.0, amp=0.0064)

            @in_thread(name="soft_pad")
            def soft_pad():
                # Quiet varying thread (max_amp = 0.05 < 0.1, scale = 0.5 -> [20, 58])
                play(48, sustain=0.5, release=0.0, amp=0.01)
                sleep(0.5)
                play(55, sustain=0.5, release=0.0, amp=0.05)

            @in_thread(name="const_whisper")
            def const_whisper():
                # Constant whisper-quiet thread (amp = 0.02 < 0.1, scale = 0.2)
                play(72, sustain=0.5, release=0.0, amp=0.02)
                sleep(0.5)
                play(76, sustain=0.5, release=0.0, amp=0.02)

            @in_thread(name="sub_audible")
            def sub_audible():
                # Extremely quiet thread clamps to velocity >= 1
                play(84, sustain=0.5, release=0.0, amp=0.0001)
                sleep(0.5)
                play(88, sustain=0.5, release=0.0, amp=0.0002)

        mf = read_midi(mid_path)

        main_notes = mf.get_track("main_piano").notes
        self.assertEqual([n.velocity for n in main_notes], [40, 115])

        pedal_notes = mf.get_track("piano_pedal").notes
        # 40 * 0.064 = 2.56 -> 3; 115 * 0.064 = 7.36 -> 7
        self.assertEqual([n.velocity for n in pedal_notes], [3, 7])

        pad_notes = mf.get_track("soft_pad").notes
        # 40 * 0.5 = 20; 115 * 0.5 = 57.5 -> 58
        self.assertEqual([n.velocity for n in pad_notes], [20, 58])

        const_notes = mf.get_track("const_whisper").notes
        # (40 + 0.02 * 75) * 0.2 = 8.3 -> 8
        self.assertEqual([n.velocity for n in const_notes], [8, 8])

        sub_notes = mf.get_track("sub_audible").notes
        self.assertEqual([n.velocity for n in sub_notes], [1, 1])

    def test_check_and_render_agree_on_midi_export_info(self):
        from monochord.check import check_script, format_report
        from monochord.render import render_script, format_render_report

        mid_path = os.path.join(self.temp_dir, "song.mid")
        wav_path = os.path.join(self.temp_dir, "song.wav")
        script_path = os.path.join(self.temp_dir, "song.py")
        with open(script_path, "w") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track({wav_path!r}, play_after=False, midi={mid_path!r}):\n"
                "    play('C4', amp=0.1, release=0.5)\n"
                "    play(60, synth='noise', amp=0.1, release=0.5)\n"
                "    play(60, synth='pink_noise', amp=0.1, release=0.5)\n"
                "    sample('cowbell', amp=0.1)\n"
                "    sample('loop_amen', amp=0.1)\n"
                "    sample('loop_breakbeat', amp=0.1)\n"
                "    sleep(1)\n"
            )

        check_rep = check_script(script_path)
        self.assertTrue(check_rep["ok"], check_rep)
        # check must not write the MIDI file
        self.assertFalse(os.path.exists(mid_path))
        self.assertEqual([w for w in check_rep["warnings"] if "numpy not available" not in w], [])
        self.assertEqual(
            check_rep["info"],
            [
                "MIDI export: skipped 2 unpitched synth notes ('noise', 'pink_noise')",
                "MIDI export: skipped unmapped sample 'loop_amen'",
                "MIDI export: skipped unmapped sample 'loop_breakbeat'",
            ],
        )
        self.assertIn(
            "info: MIDI export: skipped 2 unpitched synth notes ('noise', 'pink_noise')",
            format_report(check_rep),
        )

        render_rep = render_script(script_path, output=wav_path, lufs=False)
        self.assertTrue(render_rep["ok"], render_rep)
        self.assertTrue(os.path.isfile(mid_path))
        self.assertEqual([w for w in render_rep["warnings"] if "numpy not available" not in w], [])
        self.assertEqual(render_rep["info"], check_rep["info"])
        self.assertIn(
            "info: MIDI export: skipped 2 unpitched synth notes ('noise', 'pink_noise')",
            format_render_report(render_rep),
        )

        mf = read_midi(mid_path)
        notes = [(n.note, n.channel) for n in mf.notes]
        self.assertIn((60, 0), notes)
        self.assertIn((56, 9), notes)

    def test_midi_export_aggregates_unpitched_synth_skips_with_count(self):
        from monochord.check import check_script
        from monochord.render import render_script

        mid_path = os.path.join(self.temp_dir, "shaker.mid")
        wav_path = os.path.join(self.temp_dir, "shaker.wav")
        script_path = os.path.join(self.temp_dir, "shaker.py")
        with open(script_path, "w") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track({wav_path!r}, play_after=False, midi={mid_path!r}):\n"
                "    play('C4', amp=0.1, release=0.25)\n"
                "    for _ in range(3):\n"
                "        play('C4', synth='noise', amp=0.05, release=0.25)\n"
                "        play(60, synth='pink_noise', amp=0.05, release=0.05)\n"
                "        sleep(0.25)\n"
            )

        check_rep = check_script(script_path)
        self.assertTrue(check_rep["ok"], check_rep)
        self.assertEqual(
            check_rep["info"],
            ["MIDI export: skipped 6 unpitched synth notes ('noise', 'pink_noise')"],
        )

        render_rep = render_script(script_path, output=wav_path, lufs=False)
        self.assertTrue(render_rep["ok"], render_rep)
        self.assertEqual(render_rep["info"], check_rep["info"])

        # Single unpitched event uses singular 'note'
        single_script = os.path.join(self.temp_dir, "single_breath.py")
        single_mid = os.path.join(self.temp_dir, "single_breath.mid")
        with open(single_script, "w") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track(None, play_after=False, midi={single_mid!r}):\n"
                "    play('C4', synth='noise', amp=0.05, release=0.25)\n"
                "    sleep(0.25)\n"
            )
        single_rep = check_script(single_script)
        self.assertTrue(single_rep["ok"], single_rep)
        self.assertEqual(
            single_rep["info"],
            ["MIDI export: skipped 1 unpitched synth note ('noise')"],
        )

    def test_midi_export_reports_microtone_rounding(self):
        from monochord.check import check_script
        from monochord.render import render_script
        from monochord.core.notes import hz_to_midi

        mid_path = os.path.join(self.temp_dir, "micro.mid")
        wav_path = os.path.join(self.temp_dir, "micro.wav")
        script_path = os.path.join(self.temp_dir, "micro.py")
        with open(script_path, "w") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track({wav_path!r}, play_after=False, midi={mid_path!r}):\n"
                "    play('C4', amp=0.1, release=0.25)\n"
                "    sleep(0.25)\n"
                "    play_hz(385, amp=0.1, release=0.25)\n"
                "    sleep(0.25)\n"
                "    play(60.4, amp=0.1, release=0.25)\n"
                "    sleep(0.25)\n"
            )

        check_rep = check_script(script_path)
        self.assertTrue(check_rep["ok"], check_rep)
        self.assertEqual(
            check_rep["info"],
            ["MIDI export: 2 microtonal notes exported with pitch bend (up to 40 cents)"],
        )

        render_rep = render_script(script_path, output=wav_path, lufs=False)
        self.assertTrue(render_rep["ok"], render_rep)
        self.assertEqual(render_rep["info"], check_rep["info"])

        mf = read_midi(mid_path)
        self.assertEqual([n.note for n in mf.notes], [60, 67, 60])
        self.assertAlmostEqual(mf.notes[0].pitch_bend_cents, 0.0, delta=0.05)
        self.assertAlmostEqual(mf.notes[1].pitch, hz_to_midi(385.0), delta=0.001)
        self.assertAlmostEqual(mf.notes[2].pitch_bend_cents, 40.0, delta=0.05)
        self.assertAlmostEqual(mf.notes[2].pitch, 60.4, delta=0.001)

        # Normal 12-TET integer notes must not trigger microtone pitch-bend info
        tet_script = os.path.join(self.temp_dir, "tet.py")
        tet_mid = os.path.join(self.temp_dir, "tet.mid")
        with open(tet_script, "w") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track(None, play_after=False, midi={tet_mid!r}):\n"
                "    for n in (36, 48, 60, 69, 72, 84, 96):\n"
                "        play(n, amp=0.1, release=0.1)\n"
                "        sleep(0.1)\n"
            )
        tet_rep = check_script(tet_script)
        self.assertTrue(tet_rep["ok"], tet_rep)
        self.assertEqual(tet_rep["info"], [])

    def test_midinote_fractional_pitch_and_write_read_roundtrip(self):
        n = MidiNote(note=60.4, start_beat=0.0, duration_beats=1.0)
        self.assertEqual(n.note, 60)
        self.assertAlmostEqual(n.pitch_bend_cents, 40.0, places=4)
        self.assertAlmostEqual(n.pitch, 60.4, places=4)

        mid_path = os.path.join(self.temp_dir, "frac_tuple.mid")
        write_midi(
            [
                (0.0, 1.0, 60.25),
                (1.0, 1.0, 67.5),
                MidiNote(note=64, start_beat=2.0, duration_beats=1.0, pitch_bend_cents=-33.3),
            ],
            mid_path,
        )
        mf = read_midi(mid_path)
        self.assertEqual(len(mf.notes), 3)
        self.assertEqual(mf.notes[0].note, 60)
        self.assertAlmostEqual(mf.notes[0].pitch_bend_cents, 25.0, delta=0.05)
        self.assertAlmostEqual(mf.notes[0].pitch, 60.25, delta=0.001)
        self.assertEqual(mf.notes[1].note, 68)
        self.assertAlmostEqual(mf.notes[1].pitch_bend_cents, -50.0, delta=0.05)
        self.assertAlmostEqual(mf.notes[1].pitch, 67.5, delta=0.001)
        self.assertEqual(mf.notes[2].note, 64)
        self.assertAlmostEqual(mf.notes[2].pitch_bend_cents, -33.3, delta=0.05)

    def test_microtonal_midi_mpe_channel_rotation(self):
        mid_path = os.path.join(self.temp_dir, "mpe.mid")
        # 1) Simultaneous microtonal chord + sustained pedal + 16 sequential microtonal notes
        notes = [
            # Simultaneous microtonal chord at beat 0 (duration 2 beats)
            MidiNote(note=60, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=15.0),
            MidiNote(note=64, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=-14.0),
            MidiNote(note=67, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=31.0),
            # Long sustained microtonal pedal from beat 0 to beat 6
            MidiNote(note=48, start_beat=0.0, duration_beats=6.0, pitch_bend_cents=-45.0),
        ]
        # Add 16 short microtonal notes while the pedal is held
        for i in range(16):
            notes.append(
                MidiNote(
                    note=72,
                    start_beat=2.0 + i * 0.25,
                    duration_beats=0.2,
                    pitch_bend_cents=(i - 8) * 5.0,
                )
            )
        write_midi(notes, mid_path, format=1)
        mf = read_midi(mid_path)
        self.assertEqual(len(mf.notes), 20)

        # None of the melodic notes may use channel 9 (GM percussion)
        for n in mf.notes:
            self.assertNotEqual(n.channel, 9)

        # Simultaneous chord notes at beat 0 must all get distinct channels
        chord_notes = [n for n in mf.notes if n.start_beat == 0.0]
        self.assertEqual(len(chord_notes), 4)
        self.assertEqual(len({n.channel for n in chord_notes}), 4)

        # The sustained pedal note (note 48, duration 6.0) must keep its channel undisturbed
        pedal = [n for n in mf.notes if n.note == 48][0]
        self.assertAlmostEqual(pedal.pitch_bend_cents, -45.0, delta=0.05)
        overlapping_short = [
            n for n in mf.notes if n.note == 72 and n.start_beat < 6.0
        ]
        for short_n in overlapping_short:
            self.assertNotEqual(short_n.channel, pedal.channel)

        # All 16 short notes recover their individual pitch bends accurately
        for i, short_n in enumerate(sorted(overlapping_short, key=lambda x: x.start_beat)):
            self.assertAlmostEqual(short_n.pitch_bend_cents, (i - 8) * 5.0, delta=0.05)

    def test_microtonal_detune_cents_and_slide_static_initial_pitch(self):
        mid_path = os.path.join(self.temp_dir, "detune_slide.mid")
        with run_track(output_wav=None, midi=mid_path, play_after=False) as session:
            use_bpm(120)
            # detune_cents=25 shifts initial frequency by +25 cents
            play("C4", detune_cents=25, sustain=0.5, release=0.0)
            sleep(1.0)
            # slide / target_note exports static initial pitch (C4 = 60, 0 cents), not a pitch-bend glide
            play("C4", target_note="G4", slide=1.0, sustain=1.0, release=0.0)
            sleep(1.0)

        mf = read_midi(mid_path)
        self.assertEqual(len(mf.notes), 2)
        self.assertEqual(mf.notes[0].note, 60)
        self.assertAlmostEqual(mf.notes[0].pitch_bend_cents, 25.0, delta=0.05)
        self.assertEqual(mf.notes[1].note, 60)
        self.assertAlmostEqual(mf.notes[1].pitch_bend_cents, 0.0, delta=0.05)
        # Only 1 microtonal note (the detuned one, not the slide)
        self.assertIn(
            "MIDI export: 1 microtonal note exported with pitch bend (up to 25 cents)",
            session.info,
        )

    def test_play_midi_microtonal_roundtrip(self):
        from monochord.core.notes import midi_to_hz
        from monochord.dsl.api import play_hz

        mid_path = os.path.join(self.temp_dir, "roundtrip_micro.mid")
        with run_track(output_wav=None, midi=mid_path, play_after=False):
            use_bpm(120)
            play_hz(385.0, sustain=0.5, release=0.0)
            sleep(0.5)
            play(60.5, sustain=0.5, release=0.0)
            sleep(0.5)

        self.session.backend.reset()
        play_midi(mid_path, advance=False)
        events = sorted(self.session.backend.events, key=lambda e: e.start_time)
        self.assertEqual(len(events), 2)
        self.assertAlmostEqual(events[0].freq, 385.0, delta=0.15)
        self.assertAlmostEqual(events[1].freq, midi_to_hz(60.5), delta=0.15)

    def test_run_track_continuous_tempo_map_sampled_in_midi(self):
        from monochord.core.tempo import TempoMap
        mid_path = os.path.join(self.temp_dir, "ramp.mid")

        with run_track(output_wav=None, midi=mid_path, play_after=False) as session:
            session.clock.set_bpm(100)
            tm = TempoMap([(0.0, 100.0), (4.0, 140.0)], curve="linear")
            session.clock.set_tempo_map(tm)
            play(60, sustain=4.0)

        mf = read_midi(mid_path)
        # Ramp over 4 beats should have sampled tempo changes every 0.25 beats (16+ steps)
        self.assertGreater(len(mf.tempo_map), 10)
        # Initial BPM near 100 at beat 0.0, final BPM near 140 at beat 4.0
        self.assertAlmostEqual(mf.tempo_map[0][0], 0.0, places=3)
        self.assertAlmostEqual(mf.tempo_map[0][1], 100.0, places=1)
        self.assertAlmostEqual(mf.tempo_map[-1][0], 4.0, places=3)
        self.assertAlmostEqual(mf.tempo_map[-1][1], 140.0, places=1)

    def test_write_midi_rejects_input_folders_and_dry_run_skips_write(self):
        from monochord.check import check_script

        notes = [MidiNote(note=60, start_beat=0.0, duration_beats=1.0)]
        for folder in ("midi", "samples", "audio"):
            with self.assertRaises(ValueError) as ctx:
                write_midi(notes, f"{folder}/generated.mid")
            self.assertIn(folder, str(ctx.exception))
            self.assertIn("render/", str(ctx.exception))

        with Project(self.temp_dir):
            with self.assertRaises(ValueError):
                write_midi(notes, os.path.join(self.temp_dir, "midi", "generated.mid"))

        # In check_script (dry_run), write_midi and run_track(midi=...) must not create render/ on disk
        script_ok = os.path.join(self.temp_dir, "check_no_write.py")
        with open(script_ok, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord.core.midi import write_midi\n"
                "write_midi([(0, 1, 60)], 'render/top.mid')\n"
                "with run_track(play_after=False, midi='bare.mid'):\n"
                "    play(60, release=0.1)\n"
                "    sleep(0.2)\n"
            )
        cwd = os.getcwd()
        try:
            os.chdir(self.temp_dir)
            rep_ok = check_script(script_ok)
            self.assertTrue(rep_ok["ok"], rep_ok)
            self.assertFalse(os.path.exists(os.path.join(self.temp_dir, "render")))
        finally:
            os.chdir(cwd)

        # In check_script, writing into midi/ fails check
        script_bad = os.path.join(self.temp_dir, "check_bad_midi.py")
        with open(script_bad, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord.core.midi import write_midi\n"
                "write_midi([(0, 1, 60)], 'midi/bad.mid')\n"
            )
        rep_bad = check_script(script_bad)
        self.assertFalse(rep_bad["ok"])
        self.assertEqual(rep_bad["errors"][0]["type"], "ValueError")
        self.assertIn("midi/", rep_bad["errors"][0]["message"])

    def test_format_1_multi_track_microtonal_global_channel_allocation(self):
        mid_path = os.path.join(self.temp_dir, "multi_micro.mid")
        t1 = MidiTrack(
            index=1,
            name="lead",
            notes=[
                MidiNote(note=60, start_beat=0.0, duration_beats=4.0, pitch_bend_cents=35.0, channel=0),
                MidiNote(note=64, start_beat=0.0, duration_beats=4.0, pitch_bend_cents=-25.0, channel=0),
            ],
        )
        t2 = MidiTrack(
            index=2,
            name="harmony",
            notes=[
                MidiNote(note=67, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=45.0, channel=1),
                MidiNote(note=71, start_beat=1.0, duration_beats=2.0, pitch_bend_cents=-40.0, channel=1),
            ],
        )
        t3 = MidiTrack(
            index=3,
            name="bass",
            notes=[
                # 0-cent 12-TET note in another track while microtonal tracks are active
                MidiNote(note=36, start_beat=0.5, duration_beats=3.0, pitch_bend_cents=0.0, channel=2),
            ],
        )
        write_midi(tracks=[t1, t2, t3], output_path=mid_path, format=1)
        mf = read_midi(mid_path)
        self.assertEqual(len(mf.notes), 5)

        # All 5 overlapping notes have distinct pitch bends, so they must get 5 distinct channels globally
        channels_used = [n.channel for n in mf.notes]
        self.assertEqual(len(set(channels_used)), 5, f"Expected 5 distinct channels across tracks, got {channels_used}")

        # Verify no channel has its pitch bend changed mid-note across all tracks combined
        bend_events_by_ch = {}
        for trk in mf.tracks:
            for ev in trk.events:
                if ev.get("type") == "pitch_bend":
                    bend_events_by_ch.setdefault(ev["channel"], []).append((ev["tick"], ev["value"]))

        for n in mf.notes:
            start_tick = int(round(n.start_beat * mf.division))
            end_tick = int(round((n.start_beat + n.duration_beats) * mf.division))
            ch_bends = sorted(bend_events_by_ch.get(n.channel, []), key=lambda x: x[0])
            active_bends_at_start = [val for tick, val in ch_bends if tick <= start_tick]
            if abs(n.pitch_bend_cents) > 0.05:
                self.assertTrue(active_bends_at_start)
            initial_bend = active_bends_at_start[-1] if active_bends_at_start else 8192
            mid_note_bends = [val for tick, val in ch_bends if start_tick < tick < end_tick and val != initial_bend]
            self.assertEqual(
                mid_note_bends,
                [],
                f"Note {n} on ch {n.channel} had its pitch bend clobbered mid-note: {ch_bends}",
            )
        self.assertEqual(mf.get_track("bass").notes[0].channel, 2)

    def test_microtonal_reuses_channel_when_bend_matches(self):
        mid_path = os.path.join(self.temp_dir, "reuse_bend.mid")
        notes = [
            # Six 0-cent 12-TET chord notes at beat 0
            MidiNote(note=48, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=0.0),
            MidiNote(note=55, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=0.0),
            MidiNote(note=60, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=0.0),
            MidiNote(note=64, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=0.0),
            MidiNote(note=67, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=0.0),
            MidiNote(note=72, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=0.0),
            # Four octave-equivalent microtonal partials (+25 cents) on different base_notes at beat 0
            MidiNote(note=38, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=25.0),
            MidiNote(note=50, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=25.0),
            MidiNote(note=62, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=25.0),
            MidiNote(note=74, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=25.0),
            # Overlapping note with the SAME base_note=62 and +25 cents at beat 0.5 (must NOT reuse ch of active 62)
            MidiNote(note=62, start_beat=0.5, duration_beats=1.0, pitch_bend_cents=25.0),
        ]
        write_midi(notes, mid_path, format=0)
        mf = read_midi(mid_path)
        self.assertEqual(len(mf.notes), 11)

        zero_cent_notes = [n for n in mf.notes if abs(n.pitch_bend_cents) < 0.05]
        self.assertEqual(len(zero_cent_notes), 6)
        self.assertEqual(len({n.channel for n in zero_cent_notes}), 1)

        beat0_25c_notes = [n for n in mf.notes if abs(n.pitch_bend_cents - 25.0) < 0.1 and n.start_beat == 0.0]
        self.assertEqual(len(beat0_25c_notes), 4)
        self.assertEqual(len({n.channel for n in beat0_25c_notes}), 1)
        ch_25c = beat0_25c_notes[0].channel
        self.assertNotEqual(ch_25c, zero_cent_notes[0].channel)

        # The overlapping note on base_note=62 at beat 0.5 must get a separate channel from the active base_note=62
        overlap_62 = [n for n in mf.notes if n.note == 62 and n.start_beat == 0.5][0]
        self.assertNotEqual(overlap_62.channel, ch_25c)
        self.assertAlmostEqual(overlap_62.pitch_bend_cents, 25.0, delta=0.05)

    def test_more_than_15_same_tick_microtonal_notes_never_clobber_same_tick_bend(self):
        mid_path = os.path.join(self.temp_dir, "same_tick_18.mid")
        # 18 simultaneous notes at beat 0 with 18 distinct non-zero pitch bends
        notes = [
            MidiNote(
                note=48 + i,
                start_beat=0.0,
                duration_beats=1.0,
                pitch_bend_cents=float((i + 1) * 5),
            )
            for i in range(18)
        ]
        write_midi(notes, mid_path, format=0)
        mf = read_midi(mid_path)
        self.assertEqual(len(mf.notes), 18)

        # At tick 0, no channel may have more than one pitch_bend event or have its bend overwritten
        bends_at_tick_0 = {}
        for trk in mf.tracks:
            for ev in trk.events:
                if ev.get("type") == "pitch_bend" and ev["tick"] == 0:
                    ch = ev["channel"]
                    if ch in bends_at_tick_0:
                        self.assertEqual(
                            bends_at_tick_0[ch],
                            ev["value"],
                            f"Channel {ch} had its pitch bend overwritten at tick 0",
                        )
                    bends_at_tick_0[ch] = ev["value"]
        self.assertEqual(len(bends_at_tick_0), 15)

        # The first 15 notes (notes 48..62) must preserve their exact distinct pitch bends
        by_note = {n.note: n for n in mf.notes}
        for i in range(15):
            expected_cents = float((i + 1) * 5)
            self.assertAlmostEqual(by_note[48 + i].pitch_bend_cents, expected_cents, delta=0.05)

        # Notes 15..17 (+80, +85, +90 cents) quantize to the closest available bend (+75 cents, max error 15.0 cents)
        for i in range(15, 18):
            self.assertAlmostEqual(by_note[48 + i].pitch_bend_cents, 75.0, delta=0.05)
        self.assertIn(
            "MIDI export: 3 simultaneous microtonal notes exceeded the 15 free MIDI channels "
            "and were quantized to nearest available channel bend (max pitch error 15.0 cents)",
            self.session.warnings,
        )

    @staticmethod
    def _parse_raw_track_channel_events(mid_path: str):
        """Returns per-track list of (tick, msg_type, channel, data_bytes) from raw SMF bytes."""
        with open(mid_path, "rb") as f:
            raw = f.read()
        header_len = struct.unpack(">I", raw[4:8])[0]
        _, n_tracks, _ = struct.unpack(">HHh", raw[8:14])
        offset = 8 + header_len
        tracks_out = []
        for _ in range(n_tracks):
            if offset + 8 > len(raw):
                break
            chunk_id = raw[offset : offset + 4]
            chunk_len = struct.unpack(">I", raw[offset + 4 : offset + 8])[0]
            track_data = raw[offset + 8 : offset + 8 + chunk_len]
            offset += 8 + chunk_len
            if chunk_id != b"MTrk":
                continue
            pos = 0
            curr_tick = 0
            last_status = None
            ev_list = []
            while pos < len(track_data):
                delta, pos = _read_vlq(track_data, pos)
                curr_tick += delta
                if pos >= len(track_data):
                    break
                b = track_data[pos]
                if b >= 0x80:
                    status = b
                    pos += 1
                    last_status = status if status < 0xF0 else None
                else:
                    status = last_status
                    if status is None:
                        break
                if status == 0xFF:
                    meta_type = track_data[pos]
                    pos += 1
                    meta_len, pos = _read_vlq(track_data, pos)
                    pos += meta_len
                    if meta_type == 0x2F:
                        break
                elif status in (0xF0, 0xF7):
                    sysex_len, pos = _read_vlq(track_data, pos)
                    pos += sysex_len
                else:
                    msg_type = status & 0xF0
                    ch = status & 0x0F
                    length = 1 if msg_type in (0xC0, 0xD0) else 2
                    data = bytes(track_data[pos : pos + length])
                    pos += length
                    ev_list.append((curr_tick, msg_type, ch, data))
            tracks_out.append(ev_list)
        return tracks_out

    def test_microtonal_midi_emits_rpn_pitch_bend_sensitivity(self):
        expected_rpn_ccs = [(101, 0), (100, 0), (6, 2), (38, 0), (101, 127), (100, 127)]

        # 1) Format 0 microtonal export with:
        #    - two simultaneous microtonal notes at beat 0 with distinct bends
        #    - a simultaneous note at beat 0 and a later note at beat 1.5 sharing the +35c bend (reusing channel)
        #    - a 0-cent melodic note at beat 0
        #    - a drum note on channel 9 at beat 0
        mid_f0 = os.path.join(self.temp_dir, "rpn_f0.mid")
        notes_f0 = [
            MidiNote(note=60, start_beat=0.0, duration_beats=1.0, pitch_bend_cents=35.0),
            MidiNote(note=72, start_beat=0.0, duration_beats=1.0, pitch_bend_cents=35.0),
            MidiNote(note=64, start_beat=0.0, duration_beats=1.0, pitch_bend_cents=-25.0),
            MidiNote(note=67, start_beat=1.5, duration_beats=1.0, pitch_bend_cents=35.0),
            MidiNote(note=48, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=0.0),
            MidiNote(note=36, start_beat=0.0, duration_beats=0.5, pitch_bend_cents=0.0, channel=9),
        ]
        write_midi(notes_f0, mid_f0, format=0)
        mf0 = read_midi(mid_f0)
        self.assertEqual(len(mf0.notes), 6)

        micro_chs_f0 = {n.channel for n in mf0.notes if abs(n.pitch_bend_cents) > 0.5}
        zero_chs_f0 = {n.channel for n in mf0.notes if abs(n.pitch_bend_cents) <= 0.5 and n.channel != 9} - micro_chs_f0
        self.assertEqual(len(micro_chs_f0), 2)
        self.assertEqual(len(zero_chs_f0), 1)

        raw_tracks_f0 = self._parse_raw_track_channel_events(mid_f0)
        self.assertEqual(len(raw_tracks_f0), 1)
        ev_f0 = raw_tracks_f0[0]

        # Every microtonal channel gets RPN 00 00 once at tick 0 in exact sequence
        for ch in micro_chs_f0:
            ch_ccs = [(tick, data[0], data[1]) for tick, mtype, c, data in ev_f0 if mtype == 0xB0 and c == ch]
            self.assertEqual(ch_ccs, [(0, cc, val) for cc, val in expected_rpn_ccs])

        # 0-cent melodic channel and drum channel 9 do not get RPN messages
        for ch in zero_chs_f0 | {9}:
            ch_ccs = [data for _, mtype, c, data in ev_f0 if mtype == 0xB0 and c == ch]
            self.assertEqual(ch_ccs, [])

        # At tick 0, all 0xB0 RPN messages appear before any 0xE0 Pitch Bend or 0x90 Note On
        tick0_types = [mtype for tick, mtype, _, _ in ev_f0 if tick == 0]
        last_cc_idx = max(i for i, mt in enumerate(tick0_types) if mt == 0xB0)
        first_bend_or_note_idx = min(i for i, mt in enumerate(tick0_types) if mt in (0xE0, 0x90))
        self.assertLess(last_cc_idx, first_bend_or_note_idx)

        # 2) Format 1 multi-track microtonal export
        mid_f1 = os.path.join(self.temp_dir, "rpn_f1.mid")
        t1 = MidiTrack(
            index=1,
            name="lead",
            notes=[
                MidiNote(note=60, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=30.0, channel=0),
                MidiNote(note=72, start_beat=0.5, duration_beats=1.0, pitch_bend_cents=30.0, channel=0),
                MidiNote(note=62, start_beat=2.5, duration_beats=1.0, pitch_bend_cents=-20.0, channel=0),
            ],
        )
        t2 = MidiTrack(
            index=2,
            name="harmony",
            notes=[
                MidiNote(note=48, start_beat=0.0, duration_beats=3.0, pitch_bend_cents=0.0, channel=1),
                MidiNote(note=67, start_beat=1.0, duration_beats=2.0, pitch_bend_cents=40.0, channel=1),
            ],
        )
        t3 = MidiTrack(
            index=3,
            name="drums",
            notes=[
                MidiNote(note=36, start_beat=0.0, duration_beats=0.5, pitch_bend_cents=0.0, channel=9),
            ],
        )
        write_midi(tracks=[t1, t2, t3], output_path=mid_f1, format=1)
        mf1 = read_midi(mid_f1)
        self.assertEqual(len(mf1.notes), 6)

        micro_chs_f1 = {n.channel for n in mf1.notes if abs(n.pitch_bend_cents) > 0.5}
        zero_chs_f1 = {n.channel for n in mf1.notes if abs(n.pitch_bend_cents) <= 0.5 and n.channel != 9} - micro_chs_f1
        self.assertEqual(len(micro_chs_f1), 3)
        self.assertEqual(len(zero_chs_f1), 1)

        raw_tracks_f1 = self._parse_raw_track_channel_events(mid_f1)
        all_ev_f1 = [ev for trk_evs in raw_tracks_f1 for ev in trk_evs]

        for ch in micro_chs_f1:
            ch_ccs = [(tick, data[0], data[1]) for tick, mtype, c, data in all_ev_f1 if mtype == 0xB0 and c == ch]
            self.assertEqual(ch_ccs, [(0, cc, val) for cc, val in expected_rpn_ccs])

        for ch in zero_chs_f1 | {9}:
            ch_ccs = [data for _, mtype, c, data in all_ev_f1 if mtype == 0xB0 and c == ch]
            self.assertEqual(ch_ccs, [])

        for trk_evs in raw_tracks_f1:
            t0_types = [mtype for tick, mtype, _, _ in trk_evs if tick == 0]
            if 0xB0 in t0_types and any(mt in (0xE0, 0x90) for mt in t0_types):
                last_cc = max(i for i, mt in enumerate(t0_types) if mt == 0xB0)
                first_other = min(i for i, mt in enumerate(t0_types) if mt in (0xE0, 0x90))
                self.assertLess(last_cc, first_other)

        # 3) Standard 12-TET export (no microtonal notes) must not emit any RPN / CC messages
        mid_12tet = os.path.join(self.temp_dir, "rpn_12tet.mid")
        write_midi(
            [
                MidiNote(note=60, start_beat=0.0, duration_beats=1.0, pitch_bend_cents=0.0),
                MidiNote(note=64, start_beat=1.0, duration_beats=1.0, pitch_bend_cents=0.0),
            ],
            mid_12tet,
            format=0,
        )
        raw_12tet = self._parse_raw_track_channel_events(mid_12tet)
        cc_12tet = [ev for trk in raw_12tet for ev in trk if ev[1] == 0xB0]
        self.assertEqual(cc_12tet, [])

    def test_sample_instrument_midi_export_pitched_notes_and_no_unmapped_warning(self):
        import math
        import wave
        from monochord.check import check_script

        inst_dir = os.path.join(self.temp_dir, "violin_samples")
        os.makedirs(inst_dir, exist_ok=True)

        def _make_wav(path: str, freq: float = 440.0, dur: float = 0.4) -> None:
            sr = 44100
            n_frames = int(sr * dur)
            samples = [int(16000 * math.sin(2.0 * math.pi * freq * i / sr)) for i in range(n_frames)]
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(struct.pack(f"<{n_frames}h", *samples))

        _make_wav(os.path.join(inst_dir, "c#5_f.wav"), freq=554.37)
        _make_wav(os.path.join(inst_dir, "C4_mf.wav"), freq=261.63)
        unmapped_hit = os.path.join(self.temp_dir, "custom_fx_hit.wav")
        _make_wav(unmapped_hit, freq=300.0, dur=0.2)

        mid_path = os.path.join(self.temp_dir, "sampler_export.mid")
        from monochord.dsl.api import in_thread, sample, sample_instrument

        with run_track(output_wav=None, midi=mid_path, play_after=False) as sess:
            use_bpm(120)

            @in_thread(name="violin")
            def violin():
                sample_instrument(inst_dir, "C#5", sustain=1.0, release=0.5, amp=0.6)
                sleep(1.0)
                sample_instrument(inst_dir, 60.4, sustain=0.5, release=0.2, amp=0.5)
                sleep(0.5)
                sample_instrument(inst_dir, "C4", detune_cents=-25.0, release=1.0, amp=0.4)
                sleep(1.0)

            @in_thread(name="drums")
            def drums():
                sample("kick", amp=0.8)
                sample(unmapped_hit, amp=0.5)
                sleep(1.0)

        # Unmapped one-shot sample() still warns, but sample_instrument() notes do NOT
        self.assertEqual(
            sess.warnings,
            ["MIDI export: skipped unmapped sample 'custom_fx_hit'"],
        )
        self.assertEqual(
            sess.info,
            ["MIDI export: 2 microtonal notes exported with pitch bend (up to 40 cents)"],
        )

        mf = read_midi(mid_path)
        self.assertEqual([t.name for t in mf.tracks], ["Conductor", "drums", "violin"])

        violin_track = mf.get_track("violin")
        self.assertEqual(len(violin_track.notes), 3)
        for n in violin_track.notes:
            self.assertNotEqual(n.channel, 9)

        # Note 0: C#5 (73), sustain=1.0, release=0.5 -> gate duration 1.0 beat
        self.assertEqual(violin_track.notes[0].note, 73)
        self.assertAlmostEqual(violin_track.notes[0].pitch_bend_cents, 0.0, delta=0.05)
        self.assertAlmostEqual(violin_track.notes[0].start_beat, 0.0, places=2)
        self.assertAlmostEqual(violin_track.notes[0].duration_beats, 1.0, places=2)

        # Note 1: fractional MIDI 60.4 (+40 cents), sustain=0.5 -> gate duration 0.5 beat
        self.assertEqual(violin_track.notes[1].note, 60)
        self.assertAlmostEqual(violin_track.notes[1].pitch_bend_cents, 40.0, delta=0.05)
        self.assertAlmostEqual(violin_track.notes[1].pitch, 60.4, delta=0.001)
        self.assertAlmostEqual(violin_track.notes[1].start_beat, 1.0, places=2)
        self.assertAlmostEqual(violin_track.notes[1].duration_beats, 0.5, places=2)

        # Note 2: C4 with detune_cents=-25.0 (59.75), release=1.0 (no sustain) -> duration 1.0 beat
        self.assertEqual(violin_track.notes[2].note, 60)
        self.assertAlmostEqual(violin_track.notes[2].pitch_bend_cents, -25.0, delta=0.05)
        self.assertAlmostEqual(violin_track.notes[2].pitch, 59.75, delta=0.001)
        self.assertAlmostEqual(violin_track.notes[2].start_beat, 1.5, places=2)
        self.assertAlmostEqual(violin_track.notes[2].duration_beats, 1.0, places=2)

        drums_track = mf.get_track("drums")
        self.assertEqual(len(drums_track.notes), 1)
        self.assertEqual(drums_track.notes[0].note, 36)
        self.assertEqual(drums_track.notes[0].channel, 9)

    def test_dry_run_write_midi_then_read_and_play_midi_in_check(self):
        from monochord.check import check_script
        from monochord.render import render_script

        script_path = os.path.join(self.temp_dir, "song.py")
        motif_path = os.path.join(self.temp_dir, "render", "motif.mid")
        wav_path = os.path.join(self.temp_dir, "render", "song.wav")

        with open(script_path, "w") as f:
            f.write(
                "import os\n"
                "from monochord import *\n"
                "from monochord.core.midi import read_midi, write_midi\n"
                "write_midi([(0.0, 0.5, 'C4', 90), (0.5, 0.5, 'E4', 100)], 'render/motif.mid', bpm=120)\n"
                "mf_rel = read_midi('render/motif.mid')\n"
                "mf_dot = read_midi('./render/motif.mid')\n"
                "mf_abs = read_midi(os.path.abspath('render/motif.mid'))\n"
                "assert [n.note for n in mf_rel.notes] == [60, 64]\n"
                "assert [n.note for n in mf_dot.notes] == [60, 64]\n"
                "assert [n.note for n in mf_abs.notes] == [60, 64]\n"
                "try:\n"
                "    read_midi('render/motif')\n"
                "    raise AssertionError('read_midi without .mid should raise FileNotFoundError')\n"
                "except FileNotFoundError:\n"
                "    pass\n"
                "with run_track('render/song.wav', play_after=False):\n"
                "    use_bpm(120)\n"
                "    use_synth('saw')\n"
                "    play_midi('render/motif.mid', amp=0.3)\n"
                "    play_midi('render/motif', amp=0.3)\n"
                "    write_midi([(0.0, 0.5, 'G4', 95)], './render/inner.mid', bpm=120)\n"
                "    play_midi('render/inner.mid', amp=0.3)\n"
                "    play_midi(os.path.abspath('render/inner.mid'), amp=0.3)\n"
            )

        self.assertFalse(os.path.exists(motif_path))
        check_rep = check_script(script_path)
        self.assertTrue(check_rep["ok"], check_rep)
        self.assertFalse(os.path.exists(motif_path))
        self.assertFalse(os.path.exists(os.path.join(self.temp_dir, "render")))
        self.assertEqual(check_rep["tracks"][0]["notes"], 6)

        # Verify no state leaks into a subsequent check_script session
        leak_script = os.path.join(self.temp_dir, "leak.py")
        with open(leak_script, "w") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('render/song.wav', play_after=False):\n"
                "    play_midi('render/motif.mid')\n"
            )
        leak_rep = check_script(leak_script)
        self.assertFalse(leak_rep["ok"])
        self.assertEqual(leak_rep["errors"][0]["type"], "FileNotFoundError")

        # Verify check and render agree
        render_rep = render_script(script_path, output=wav_path, lufs=False)
        self.assertTrue(render_rep["ok"], render_rep)
        self.assertTrue(os.path.isfile(motif_path))
        self.assertEqual(check_rep["tracks"][0]["notes"], render_rep["tracks"][0]["notes"])
        self.assertEqual(
            check_rep["tracks"][0]["timeline_seconds"],
            render_rep["tracks"][0]["timeline_seconds"],
        )


class TestMidiControlChange(unittest.TestCase):
    """Tests for MIDI Control Change (CC) preservation and reporting (Quickfix 1)."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.session = Session()
        self.prev = set_session(self.session)

    def tearDown(self):
        set_session(self.prev)
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_midi_with_cc(self, filename="pedal.mid"):
        filepath = os.path.join(self.temp_dir, filename)
        # 480 ticks/beat, 120 bpm = 0.5s per beat
        division = 480
        body_events = [
            (0, 0, bytes([0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20])),  # 120 bpm
            (0, 1, bytes([0x90, 60, 100])),                         # Note On C4
            (0, 1, bytes([0xB0, 64, 127])),                         # CC64 (sustain) on
            (240, 1, bytes([0xB0, 1, 64])),                         # CC1 (mod wheel)
            (480, 1, bytes([0xB0, 20, 10])),                        # CC20 (unnamed)
            (960, 1, bytes([0xB0, 64, 0])),                         # CC64 (sustain) off
            (960, 1, bytes([0x80, 60, 0])),                         # Note Off C4
        ]
        track_chunk = _encode_track_events(body_events)
        header = struct.pack(">4sIHHh", b"MThd", 6, 0, 1, division)
        with open(filepath, "wb") as f:
            f.write(header + track_chunk)
        return filepath

    def test_read_midi_preserves_cc_events(self):
        path = self._create_midi_with_cc()
        mf = read_midi(path)
        cc_events = [e for e in mf.tracks[0].events if e.get("type") == "cc"]
        self.assertEqual(len(cc_events), 4)

        # Verify fields of CC events
        self.assertEqual(
            cc_events[0],
            {"tick": 0, "seconds": 0.0, "type": "cc", "channel": 0, "controller": 64, "value": 127},
        )
        self.assertEqual(
            cc_events[1],
            {"tick": 240, "seconds": 0.25, "type": "cc", "channel": 0, "controller": 1, "value": 64},
        )
        self.assertEqual(
            cc_events[2],
            {"tick": 480, "seconds": 0.5, "type": "cc", "channel": 0, "controller": 20, "value": 10},
        )
        self.assertEqual(
            cc_events[3],
            {"tick": 960, "seconds": 1.0, "type": "cc", "channel": 0, "controller": 64, "value": 0},
        )

    def test_cc_summarize_and_format(self):
        from monochord.core.midi import summarize_midi_cc, format_cc_summary, CC_NAMES

        self.assertIn(64, CC_NAMES)
        self.assertEqual(CC_NAMES[64], "sustain")
        self.assertEqual(CC_NAMES[1], "modulation")

        path = self._create_midi_with_cc()
        mf = read_midi(path)
        summary = summarize_midi_cc(mf)

        # Sorted by controller: CC1 (mod), CC20 (unnamed), CC64 (sustain, applied by default)
        self.assertEqual(len(summary), 3)
        self.assertEqual(summary[0], {"controller": 1, "name": "modulation", "events": 1, "status": "ignored"})
        self.assertEqual(summary[1], {"controller": 20, "name": "CC20", "events": 1, "status": "ignored"})
        self.assertEqual(
            summary[2],
            {"controller": 64, "name": "sustain", "events": 2, "status": "applied", "notes_extended": 0},
        )

        text = format_cc_summary(summary)
        self.assertIn("CC64 sustain: 2 events applied, 0 notes extended", text)
        self.assertIn("CC1 modulation: 1 events, ignored", text)
        self.assertIn("CC20: 1 events, ignored", text)

        # With pedal=False, CC64 is reported as ignored
        mf_no_pedal = read_midi(path, pedal=False)
        summary_no_pedal = summarize_midi_cc(mf_no_pedal)
        self.assertEqual(
            summary_no_pedal[2],
            {"controller": 64, "name": "sustain", "events": 2, "status": "ignored"},
        )
        self.assertIn("CC64 sustain: 2 events, ignored", format_cc_summary(summary_no_pedal))

    def test_project_inspect_reports_cc(self):
        from monochord.project import Project

        proj_dir = os.path.join(self.temp_dir, "proj")
        os.makedirs(os.path.join(proj_dir, "midi"), exist_ok=True)
        self._create_midi_with_cc(os.path.join("proj", "midi", "pedal.mid"))

        proj = Project(proj_dir)
        manifest = proj.inspect(analyze_audio=False)

        self.assertEqual(len(manifest["midi"]), 1)
        midi_entry = manifest["midi"][0]
        self.assertIn("controllers", midi_entry)
        controllers = midi_entry["controllers"]
        self.assertEqual(len(controllers), 3)
        self.assertTrue(
            any(
                c["controller"] == 64
                and c["name"] == "sustain"
                and c["events"] == 2
                and c["status"] == "applied"
                and c["notes_extended"] == 0
                for c in controllers
            )
        )

        md = proj.to_markdown(manifest)
        self.assertIn("CC64 sustain: 2 events applied, 0 notes extended", md)
        self.assertIn("CC1 modulation: 1 events, ignored", md)

    def test_play_midi_reports_ignored_cc(self):
        path = self._create_midi_with_cc()
        self.session.backend.reset()
        self.session.info.clear()

        play_midi(path, synth="sine", advance=False)
        self.assertEqual(len(self.session.backend.events), 1)

        # Must report in session.info, NOT in session.warnings
        self.assertEqual(len(self.session.warnings), 0)
        self.assertTrue(any("CC64 sustain: 2 events applied, 0 notes extended" in msg for msg in self.session.info))
        self.assertTrue(any("CC1 modulation: 1 events, ignored" in msg for msg in self.session.info))

        # Deduplication: running play_midi again should not duplicate the info message
        info_count_before = len(self.session.info)
        play_midi(path, synth="sine", advance=False)
        self.assertEqual(len(self.session.info), info_count_before)

        # With pedal=False, CC64 is reported as ignored
        self.session.info.clear()
        play_midi(path, synth="sine", advance=False, pedal=False)
        self.assertTrue(any("CC64 sustain: 2 events, ignored" in msg for msg in self.session.info))

        # MidiFile and MidiTrack object inputs also report CCs
        mf = read_midi(path)
        self.session.info.clear()
        play_midi(mf, synth="sine", advance=False)
        self.assertTrue(any("CC64 sustain: 2 events applied, 0 notes extended" in msg for msg in self.session.info))

        self.session.info.clear()
        play_midi(mf.tracks[0], synth="sine", advance=False)
        self.assertTrue(any("CC64 sustain: 2 events applied, 0 notes extended" in msg for msg in self.session.info))

    def test_running_status_cc_and_mid_file_tempo(self):
        # Running status 0xB0 followed by omitted status bytes + mid-file tempo change at beat 2
        header = b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x01\xe0"
        trk = bytearray()
        # Tick 0: 120 BPM (0.5s/beat), CC64=127 with status 0xB0
        trk.extend(b"\x00\xff\x51\x03\x07\xa1\x20")
        trk.extend(b"\x00\xb0\x40\x7f")
        # Tick 480 (beat 1 -> 0.5s): running-status CC64=64 (no 0xB0 status byte!)
        trk.extend(_encode_vlq(480))
        trk.extend(b"\x40\x40")
        # Tick 960 (beat 2 -> 1.0s): Set Tempo 60 BPM (1.0s/beat; clears running status)
        trk.extend(_encode_vlq(480))
        trk.extend(b"\xff\x51\x03\x0f\x42\x40")
        # Tick 1440 (beat 3 -> 1.0s + 1.0s = 2.0s): CC64=0
        trk.extend(_encode_vlq(480))
        trk.extend(b"\xb0\x40\x00")
        trk.extend(b"\x00\xff\x2f\x00")
        mf = read_midi(header + b"MTrk" + len(trk).to_bytes(4, "big") + bytes(trk))
        ccs = [e for e in mf.tracks[0].events if e.get("type") == "cc"]
        self.assertEqual(len(ccs), 3)
        self.assertAlmostEqual(ccs[0]["seconds"], 0.0, places=4)
        self.assertAlmostEqual(ccs[1]["seconds"], 0.5, places=4)
        self.assertAlmostEqual(ccs[2]["seconds"], 2.0, places=4)

    def test_play_midi_channel_and_track_filtering(self):
        path = os.path.join(self.temp_dir, "multitrack_cc.mid")
        division = 480
        # Track 1: channel 0, CC64 (sustain)
        # Track 2: channel 1, CC1 (modulation)
        t1_events = [
            (0, 0, bytes([0xFF, 0x03, 0x05]) + b"Piano"),
            (0, 1, bytes([0x90, 60, 100])),
            (0, 1, bytes([0xB0, 64, 127])),
            (480, 1, bytes([0xB0, 64, 0])),
            (480, 1, bytes([0x80, 60, 0])),
        ]
        t2_events = [
            (0, 0, bytes([0xFF, 0x03, 0x04]) + b"Lead"),
            (0, 1, bytes([0x91, 72, 100])),
            (0, 1, bytes([0xB1, 1, 90])),
            (480, 1, bytes([0x81, 72, 0])),
        ]
        t1_chunk = _encode_track_events(t1_events)
        t2_chunk = _encode_track_events(t2_events)
        cond_chunk = _encode_track_events([(0, 0, bytes([0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20]))])
        header = struct.pack(">4sIHHh", b"MThd", 6, 1, 3, division)
        with open(path, "wb") as f:
            f.write(header + cond_chunk + t1_chunk + t2_chunk)

        # Play track="Piano" -> should only report CC64 sustain
        self.session.info.clear()
        play_midi(path, track="Piano", advance=False)
        self.assertTrue(any("CC64 sustain" in msg and "CC1 modulation" not in msg for msg in self.session.info))

        # Play channel=1 -> should only report CC1 modulation
        self.session.info.clear()
        play_midi(path, channel=1, advance=False)
        self.assertTrue(any("CC1 modulation" in msg and "CC64 sustain" not in msg for msg in self.session.info))

    def test_check_and_render_report_ignored_cc_without_warnings(self):
        from monochord.check import check_script
        from monochord.render import render_script

        mid_path = self._create_midi_with_cc("piece.mid")
        script_path = os.path.join(self.temp_dir, "song.py")
        wav_path = os.path.join(self.temp_dir, "render", "song.wav")
        with open(script_path, "w") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track('render/song.wav', play_after=False):\n"
                "    use_bpm(120)\n"
                f"    play_midi({mid_path!r}, synth='sine')\n"
            )

        cwd = os.getcwd()
        try:
            os.chdir(self.temp_dir)
            chk = check_script(script_path)
            self.assertTrue(chk["ok"], chk)
            chk_cc_warnings = [w for w in chk.get("warnings", []) if "CC" in w or "controller" in w or "sustain" in w]
            self.assertEqual(chk_cc_warnings, [])
            chk_info = chk.get("info", [])
            self.assertTrue(any("CC64 sustain: 2 events applied, 0 notes extended" in msg for msg in chk_info))
            self.assertTrue(any("CC1 modulation: 1 events, ignored" in msg for msg in chk_info))

            rnd = render_script(script_path, output=wav_path, lufs=False)
            self.assertTrue(rnd["ok"], rnd)
            rnd_cc_warnings = [w for w in rnd.get("warnings", []) if "CC" in w or "controller" in w or "sustain" in w]
            self.assertEqual(rnd_cc_warnings, [])
            rnd_info = rnd.get("info", [])
            self.assertTrue(any("CC64 sustain: 2 events applied, 0 notes extended" in msg for msg in rnd_info))
            self.assertTrue(any("CC1 modulation: 1 events, ignored" in msg for msg in rnd_info))
        finally:
            os.chdir(cwd)


class TestMidiSustainPedal(unittest.TestCase):
    """Tests for CC64 sustain pedal application in read_midi, play_midi, inspect, and check (Priority 1.1)."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.session = Session()
        self.prev = set_session(self.session)

    def tearDown(self):
        set_session(self.prev)
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _write_raw_f0(self, filename: str, events: list, division: int = 480) -> str:
        filepath = os.path.join(self.temp_dir, filename)
        track_chunk = _encode_track_events(events)
        header = struct.pack(">4sIHHh", b"MThd", 6, 0, 1, division)
        with open(filepath, "wb") as f:
            f.write(header + track_chunk)
        return filepath

    def test_notes_extended_to_pedal_up_default_and_pedal_false(self):
        # 120 BPM (0.5s/beat), 480 ticks/beat
        # C4: beat 0.0 -> key-up at beat 0.5 (240 ticks)
        # E4: beat 1.0 -> key-up at beat 1.5 (720 ticks)
        # G4: beat 2.0 -> key-up at beat 3.5 (1680 ticks, AFTER pedal-up at beat 3.0)
        # CC64=127 at beat 0.0 (0 ticks), CC64=80 at beat 1.25 (600 ticks, still >=64), CC64=0 at beat 3.0 (1440 ticks)
        events = [
            (0, 0, bytes([0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20])),  # 120 BPM
            (0, 1, bytes([0xB0, 64, 127])),                        # Pedal down at beat 0.0
            (0, 3, bytes([0x90, 60, 100])),                        # C4 On at beat 0.0
            (240, 1, bytes([0x80, 60, 0])),                        # C4 Off at beat 0.5
            (480, 3, bytes([0x90, 64, 95])),                       # E4 On at beat 1.0
            (600, 1, bytes([0xB0, 64, 80])),                       # Continuous pedal >= 64 at beat 1.25
            (720, 1, bytes([0x80, 64, 0])),                        # E4 Off at beat 1.5
            (960, 3, bytes([0x90, 67, 90])),                       # G4 On at beat 2.0
            (1440, 1, bytes([0xB0, 64, 0])),                       # Pedal up at beat 3.0
            (1680, 1, bytes([0x80, 67, 0])),                       # G4 Off at beat 3.5 (after pedal-up)
        ]
        path = self._write_raw_f0("arpeggio_pedal.mid", events)

        # Default pedal=True
        mf = read_midi(path)
        self.assertTrue(mf.pedal_applied)
        self.assertEqual(mf.cc64_events, 3)
        self.assertEqual(mf.pedal_extended_notes, 2)
        self.assertTrue(mf.tracks[0].pedal_applied)
        self.assertEqual(mf.tracks[0].cc64_events, 3)
        self.assertEqual(mf.tracks[0].pedal_extended_notes, 2)

        by_pitch = {n.note: n for n in mf.notes}
        # C4: start 0.0, extended from 0.5 to 3.0 beats (1.5s)
        self.assertAlmostEqual(by_pitch[60].start_beat, 0.0)
        self.assertAlmostEqual(by_pitch[60].duration_beats, 3.0)
        self.assertAlmostEqual(by_pitch[60].duration, 1.5)
        # E4: start 1.0, extended from 0.5 to 2.0 beats (end at beat 3.0 -> 1.0s duration)
        self.assertAlmostEqual(by_pitch[64].start_beat, 1.0)
        self.assertAlmostEqual(by_pitch[64].duration_beats, 2.0)
        self.assertAlmostEqual(by_pitch[64].duration, 1.0)
        # G4: key-up at 3.5 is after pedal-up at 3.0 -> unchanged (1.5 beats, 0.75s)
        self.assertAlmostEqual(by_pitch[67].start_beat, 2.0)
        self.assertAlmostEqual(by_pitch[67].duration_beats, 1.5)
        self.assertAlmostEqual(by_pitch[67].duration, 0.75)

        # pedal=False preserves raw key-up durations
        mf_raw = read_midi(path, pedal=False)
        self.assertFalse(mf_raw.pedal_applied)
        self.assertEqual(mf_raw.cc64_events, 3)
        self.assertEqual(mf_raw.pedal_extended_notes, 0)
        raw_by_pitch = {n.note: n for n in mf_raw.notes}
        self.assertAlmostEqual(raw_by_pitch[60].duration_beats, 0.5)
        self.assertAlmostEqual(raw_by_pitch[60].duration, 0.25)
        self.assertAlmostEqual(raw_by_pitch[64].duration_beats, 0.5)
        self.assertAlmostEqual(raw_by_pitch[64].duration, 0.25)
        self.assertAlmostEqual(raw_by_pitch[67].duration_beats, 1.5)
        self.assertAlmostEqual(raw_by_pitch[67].duration, 0.75)

    def test_overlapping_pedal_cycles_and_same_tick_repedal(self):
        # Cycle 1: beat 0.0..2.0 (ticks 0..960)
        #   - C4 On at 0, Off at 240 (0.5b) -> held to 960 (2.0b)
        #   - E4 On at 480 (1.0b), Off at 960 (2.0b) -> key-up coincides with pedal-up at 960, not bled into Cycle 2
        # At tick 960 (beat 2.0): same-tick re-pedal (CC64=0 then CC64=127)
        # Cycle 2: beat 2.0..4.0 (ticks 960..1920)
        #   - G4 On at 960 (2.0b), Off at 1200 (2.5b) -> held to 1920 (end beat 4.0 -> duration 2.0b)
        #   - B4 On at 1440 (3.0b), Off at 1680 (3.5b) -> held to 1920 (end beat 4.0 -> duration 1.0b)
        events = [
            (0, 0, bytes([0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20])),
            (0, 1, bytes([0xB0, 64, 127])),
            (0, 3, bytes([0x90, 60, 100])),
            (240, 1, bytes([0x80, 60, 0])),
            (480, 3, bytes([0x90, 64, 100])),
            (960, 1, bytes([0x80, 64, 0])),
            (960, 1, bytes([0xB0, 64, 0])),
            (960, 2, bytes([0xB0, 64, 127])),
            (960, 3, bytes([0x90, 67, 100])),
            (1200, 1, bytes([0x80, 67, 0])),
            (1440, 3, bytes([0x90, 71, 100])),
            (1680, 1, bytes([0x80, 71, 0])),
            (1920, 1, bytes([0xB0, 64, 0])),
        ]
        path = self._write_raw_f0("repedal.mid", events)
        mf = read_midi(path)

        self.assertEqual(mf.cc64_events, 4)
        self.assertEqual(mf.pedal_extended_notes, 3)  # C4, G4, B4 extended; E4 ended at pedal-up
        by_pitch = {n.note: n for n in mf.notes}
        self.assertAlmostEqual(by_pitch[60].duration_beats, 2.0)
        self.assertAlmostEqual(by_pitch[64].duration_beats, 1.0)
        self.assertAlmostEqual(by_pitch[67].duration_beats, 2.0)
        self.assertAlmostEqual(by_pitch[71].duration_beats, 1.0)

    def test_unpedalled_note_ending_at_pedal_down_tick_and_note_held_across_repedal(self):
        # 1) C4 (beat 0.0..1.0, ticks 0..480) is unpedalled; pedal goes down at tick 480 (beat 1.0)
        #    for E4 starting at tick 480. C4 must NOT bleed into the pedal cycle starting at tick 480.
        # 2) E4 (beat 1.0..1.5, ticks 480..720) is held by Cycle 1 until the re-pedal at tick 960 (beat 2.0).
        # 3) G4 (beat 1.5..2.5, ticks 720..1200) has its key held across the same-tick re-pedal
        #    (CC64=0 then CC64=127 at tick 960) and releases at tick 1200 while Cycle 2 is down,
        #    so G4 extends to Cycle 2's pedal-up at tick 1440 (beat 3.0).
        events = [
            (0, 0, bytes([0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20])),  # 120 BPM
            (0, 3, bytes([0x90, 60, 100])),                        # C4 On at beat 0.0 (unpedalled)
            (480, 1, bytes([0x80, 60, 0])),                        # C4 Off at beat 1.0
            (480, 2, bytes([0xB0, 64, 127])),                      # Cycle 1 pedal down at beat 1.0
            (480, 3, bytes([0x90, 64, 100])),                      # E4 On at beat 1.0
            (720, 1, bytes([0x80, 64, 0])),                        # E4 Off at beat 1.5 -> held to beat 2.0
            (720, 3, bytes([0x90, 67, 100])),                      # G4 On at beat 1.5 (held across beat 2.0)
            (960, 1, bytes([0xB0, 64, 0])),                        # Re-pedal up at beat 2.0
            (960, 2, bytes([0xB0, 64, 127])),                      # Re-pedal down at beat 2.0
            (1200, 1, bytes([0x80, 67, 0])),                       # G4 Off at beat 2.5 -> held to beat 3.0
            (1440, 1, bytes([0xB0, 64, 0])),                       # Cycle 2 pedal up at beat 3.0
        ]
        path = self._write_raw_f0("boundary_and_repedal.mid", events)
        mf = read_midi(path)

        self.assertEqual(mf.pedal_extended_notes, 2)  # Only E4 and G4 extended; C4 untouched
        by_pitch = {n.note: n for n in mf.notes}
        self.assertAlmostEqual(by_pitch[60].duration_beats, 1.0)
        self.assertAlmostEqual(by_pitch[60].duration, 0.5)
        self.assertAlmostEqual(by_pitch[64].duration_beats, 1.0)
        self.assertAlmostEqual(by_pitch[64].duration, 0.5)
        self.assertAlmostEqual(by_pitch[67].duration_beats, 1.5)
        self.assertAlmostEqual(by_pitch[67].duration, 0.75)

    def test_format1_multitrack_initial_cc64_zero_reset_fallback(self):
        # Type 1 piano MIDI: RH on Track 1 (ch 0) has CC64 pedal events, while LH on Track 2 (ch 0)
        # has an initial controller reset CC64=0 at tick 0 and no CC64>=64 events of its own.
        # Both hands must receive the channel 0 sustain pedal (including open pedal to global end tick).
        path = os.path.join(self.temp_dir, "piano_fmt1_reset.mid")
        division = 480
        cond_chunk = _encode_track_events([(0, 0, bytes([0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20]))])
        rh_events = [
            (0, 0, bytes([0xFF, 0x03, 0x02]) + b"RH"),
            (0, 1, bytes([0xB0, 64, 0])),     # Initial reset on RH
            (0, 2, bytes([0xB0, 64, 127])),   # Pedal down at beat 0.0
            (0, 3, bytes([0x90, 72, 100])),   # C5 On at beat 0.0
            (240, 1, bytes([0x80, 72, 0])),   # C5 Off at beat 0.5 -> extended to beat 2.0
            (960, 1, bytes([0xB0, 64, 0])),   # Pedal up at beat 2.0
            (960, 2, bytes([0xB0, 64, 127])), # Open pedal down at beat 2.0 through end of file (beat 4.0)
            (960, 3, bytes([0x90, 76, 100])), # E5 On at beat 2.0
            (1200, 1, bytes([0x80, 76, 0])),  # E5 Off at beat 2.5 -> extended to beat 4.0
            (1920, 1, bytes([0xB0, 64, 64])), # Keep RH track active until beat 4.0 (1920 ticks)
        ]
        lh_events = [
            (0, 0, bytes([0xFF, 0x03, 0x02]) + b"LH"),
            (0, 1, bytes([0xB0, 64, 0])),     # Initial controller reset CC64=0 at tick 0 on LH track
            (0, 3, bytes([0x90, 48, 100])),   # C3 On at beat 0.0
            (240, 1, bytes([0x80, 48, 0])),   # C3 Off at beat 0.5 -> extended to beat 2.0 via global fallback
            (960, 3, bytes([0x90, 43, 100])), # G2 On at beat 2.0
            (1200, 1, bytes([0x80, 43, 0])),  # G2 Off at beat 2.5 -> extended to beat 4.0 (global_end_tick)
        ]
        header = struct.pack(">4sIHHh", b"MThd", 6, 1, 3, division)
        with open(path, "wb") as f:
            f.write(header + cond_chunk + _encode_track_events(rh_events) + _encode_track_events(lh_events))

        mf = read_midi(path)
        self.assertEqual(mf.pedal_extended_notes, 4)
        self.assertEqual(mf.get_track("RH").pedal_extended_notes, 2)
        self.assertEqual(mf.get_track("LH").pedal_extended_notes, 2)

        by_pitch = {n.note: n for n in mf.notes}
        # Cycle 1 (0.0..2.0b): both C5 (RH) and C3 (LH) extended to 2.0 beats
        self.assertAlmostEqual(by_pitch[72].duration_beats, 2.0)
        self.assertAlmostEqual(by_pitch[48].duration_beats, 2.0)
        # Cycle 2 (2.0..4.0b open pedal): both E5 (RH) and G2 (LH) extended to end of file (2.0 beats duration)
        self.assertAlmostEqual(by_pitch[76].duration_beats, 2.0)
        self.assertAlmostEqual(by_pitch[43].duration_beats, 2.0)

    def test_pedal_still_down_at_end_of_track(self):
        # Pedal goes down at beat 0.0 and never comes up; track ends at beat 4.0 (1920 ticks)
        events = [
            (0, 0, bytes([0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20])),  # 120 BPM
            (0, 1, bytes([0xB0, 64, 127])),
            (0, 3, bytes([0x90, 48, 100])),                        # C3 On at beat 0.0
            (240, 1, bytes([0x80, 48, 0])),                        # C3 Off at beat 0.5 -> extended to 4.0
            (480, 3, bytes([0x90, 55, 95])),                       # G3 On at beat 1.0
            (720, 1, bytes([0x80, 55, 0])),                        # G3 Off at beat 1.5 -> extended to 4.0
            (960, 3, bytes([0x90, 60, 90])),                       # C4 On at beat 2.0
            (1920, 1, bytes([0x80, 60, 0])),                       # C4 Off at beat 4.0 (track end)
        ]
        path = self._write_raw_f0("pedal_eot.mid", events)
        mf = read_midi(path)

        self.assertEqual(mf.cc64_events, 1)
        self.assertEqual(mf.pedal_extended_notes, 2)  # C3 and G3 extended to beat 4.0
        by_pitch = {n.note: n for n in mf.notes}
        self.assertAlmostEqual(by_pitch[48].duration_beats, 4.0)
        self.assertAlmostEqual(by_pitch[48].duration, 2.0)
        self.assertAlmostEqual(by_pitch[55].duration_beats, 3.0)
        self.assertAlmostEqual(by_pitch[55].duration, 1.5)
        self.assertAlmostEqual(by_pitch[60].duration_beats, 2.0)
        self.assertAlmostEqual(by_pitch[60].duration, 1.0)
        self.assertAlmostEqual(mf.duration_beats, 4.0)
        self.assertAlmostEqual(mf.duration_seconds, 2.0)

    def test_multi_channel_independent_pedal_and_tempo_change(self):
        # Channel 0 has pedal down at beat 0..2; Channel 1 has NO pedal.
        # Tempo changes from 120 BPM (0.5s/beat) at beat 0 to 60 BPM (1.0s/beat) at beat 1 (tick 480).
        # Pedal up on Channel 0 at beat 2 (tick 960) -> elapsed time = 0.5s + 1.0s = 1.5s.
        events = [
            (0, 0, bytes([0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20])),    # 120 BPM at beat 0
            (0, 1, bytes([0xB0, 64, 127])),                          # Ch 0 pedal down
            (0, 3, bytes([0x90, 60, 100])),                          # Ch 0 C4 On at beat 0
            (0, 3, bytes([0x91, 72, 100])),                          # Ch 1 C5 On at beat 0
            (240, 1, bytes([0x80, 60, 0])),                          # Ch 0 C4 Off at beat 0.5 (0.25s)
            (240, 1, bytes([0x81, 72, 0])),                          # Ch 1 C5 Off at beat 0.5 (0.25s)
            (480, 0, bytes([0xFF, 0x51, 0x03, 0x0F, 0x42, 0x40])),  # 60 BPM at beat 1.0
            (960, 1, bytes([0xB0, 64, 0])),                          # Ch 0 pedal up at beat 2.0 (1.5s)
        ]
        path = self._write_raw_f0("multich_tempo_pedal.mid", events)
        mf = read_midi(path)

        by_ch = {n.channel: n for n in mf.notes}
        # Ch 0 note extended across tempo change to beat 2.0 (1.5s)
        self.assertAlmostEqual(by_ch[0].duration_beats, 2.0)
        self.assertAlmostEqual(by_ch[0].duration, 1.5)
        # Ch 1 note unaffected by Ch 0 pedal -> stays at beat 0.5 (0.25s)
        self.assertAlmostEqual(by_ch[1].duration_beats, 0.5)
        self.assertAlmostEqual(by_ch[1].duration, 0.25)

    def test_play_midi_and_midi_helper_pedal_true_and_false(self):
        events = [
            (0, 0, bytes([0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20])),
            (0, 1, bytes([0xB0, 64, 127])),
            (0, 3, bytes([0x90, 60, 100])),
            (240, 1, bytes([0x80, 60, 0])),
            (960, 1, bytes([0xB0, 64, 0])),
        ]
        path = self._write_raw_f0("play_pedal.mid", events)

        # read_midi() pedal option
        notes_ped = read_midi(path).notes
        self.assertAlmostEqual(notes_ped[0].duration_beats, 2.0)
        notes_unped = read_midi(path, pedal=False).notes
        self.assertAlmostEqual(notes_unped[0].duration_beats, 0.5)

        # play_midi() with default pedal=True
        self.session.backend.reset()
        self.session.info.clear()
        scheduled_ped = play_midi(path, synth="sine", advance=False)
        self.assertAlmostEqual(scheduled_ped[0].duration_beats, 2.0)
        ev_ped = self.session.backend.events[0]
        self.assertAlmostEqual(ev_ped.attack + ev_ped.decay + ev_ped.sustain + ev_ped.release, 1.0, places=3)
        self.assertTrue(any("CC64 sustain: 2 events applied, 1 notes extended" in msg for msg in self.session.info))

        # play_midi() with pedal=False
        self.session.backend.reset()
        self.session.info.clear()
        scheduled_unped = play_midi(path, synth="sine", advance=False, pedal=False)
        self.assertAlmostEqual(scheduled_unped[0].duration_beats, 0.5)
        ev_unped = self.session.backend.events[0]
        self.assertAlmostEqual(ev_unped.attack + ev_unped.decay + ev_unped.sustain + ev_unped.release, 0.25, places=3)
        self.assertTrue(any("CC64 sustain: 2 events, ignored" in msg for msg in self.session.info))

        # play_midi(mf, pedal=False) on already-read MidiFile
        mf = read_midi(path)
        self.session.backend.reset()
        self.session.info.clear()
        scheduled_mf_unped = play_midi(mf, synth="sine", advance=False, pedal=False)
        self.assertAlmostEqual(scheduled_mf_unped[0].duration_beats, 0.5)
        self.assertAlmostEqual(mf.notes[0].duration_beats, 2.0)  # original mf not mutated
        self.assertTrue(any("CC64 sustain: 2 events, ignored" in msg for msg in self.session.info))

        # Invalid pedal type raises TypeError
        with self.assertRaises(TypeError):
            read_midi(path, pedal="yes")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            play_midi(path, pedal="no")  # type: ignore[arg-type]

    def test_inspect_and_check_report_sustain_events_applied_and_notes_extended(self):
        from monochord.check import check_script, format_report
        from monochord.project import Project

        proj_dir = os.path.join(self.temp_dir, "hymn_proj")
        os.makedirs(os.path.join(proj_dir, "midi"), exist_ok=True)
        mid_path = os.path.join(proj_dir, "midi", "hymn.mid")

        # 3 CC64 events, 2 notes extended, plus 1 CC1 modulation event (ignored)
        events = [
            (0, 0, bytes([0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20])),
            (0, 1, bytes([0xB0, 64, 127])),
            (0, 1, bytes([0xB0, 1, 80])),
            (0, 3, bytes([0x90, 60, 100])),
            (240, 1, bytes([0x80, 60, 0])),
            (480, 1, bytes([0xB0, 64, 90])),
            (480, 3, bytes([0x90, 64, 100])),
            (720, 1, bytes([0x80, 64, 0])),
            (1440, 1, bytes([0xB0, 64, 0])),
        ]
        track_chunk = _encode_track_events(events)
        header = struct.pack(">4sIHHh", b"MThd", 6, 0, 1, 480)
        with open(mid_path, "wb") as f:
            f.write(header + track_chunk)

        # 1. Project.inspect() and Markdown output
        proj = Project(proj_dir)
        manifest = proj.inspect(analyze_audio=False)
        controllers = manifest["midi"][0]["controllers"]
        self.assertEqual(
            controllers,
            [
                {"controller": 1, "name": "modulation", "events": 1, "status": "ignored"},
                {"controller": 64, "name": "sustain", "events": 3, "status": "applied", "notes_extended": 2},
            ],
        )
        md = proj.to_markdown(manifest)
        self.assertIn("CC1 modulation: 1 events, ignored; CC64 sustain: 3 events applied, 2 notes extended", md)

        # 2. check_script with read_midi() loop
        script_read = os.path.join(proj_dir, "song_read.py")
        with open(script_read, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord.core.midi import read_midi\n"
                "with run_track('render/song.wav', play_after=False):\n"
                "    use_bpm(60)\n"
                "    m = read_midi('midi/hymn.mid')\n"
                "    t = 0.0\n"
                "    for n in m.notes:\n"
                "        sleep(n.start_time - t)\n"
                "        t = n.start_time\n"
                "        play(n.note, sustain=n.duration, release=0.1, amp=0.2)\n"
            )

        # 3. check_script with play_midi()
        script_play = os.path.join(proj_dir, "song_play.py")
        with open(script_play, "w") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('render/song.wav', play_after=False):\n"
                "    use_bpm(120)\n"
                "    play_midi('midi/hymn.mid', synth='sine', amp=0.2)\n"
            )

        cwd = os.getcwd()
        try:
            os.chdir(proj_dir)
            rep_read = check_script(script_read)
            self.assertTrue(rep_read["ok"], rep_read)
            self.assertTrue(
                any("CC64 sustain: 3 events applied, 2 notes extended" in msg for msg in rep_read["info"]),
                rep_read["info"],
            )
            self.assertIn("CC64 sustain: 3 events applied, 2 notes extended", format_report(rep_read))

            rep_play = check_script(script_play)
            self.assertTrue(rep_play["ok"], rep_play)
            self.assertTrue(
                any("CC64 sustain: 3 events applied, 2 notes extended" in msg for msg in rep_play["info"]),
                rep_play["info"],
            )
            self.assertTrue(
                any("CC1 modulation: 1 events, ignored" in msg for msg in rep_play["info"]),
                rep_play["info"],
            )
        finally:
            os.chdir(cwd)


class TestPlayMidiTiming(unittest.TestCase):
    """Tests for Priority 1.2: play_midi(timing='file'|'beats') and initial_bpm rounding."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.session = Session()
        self.prev = set_session(self.session)

    def tearDown(self):
        set_session(self.prev)
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_initial_bpm_and_tempo_map_rounding(self):
        # 168 BPM -> 357143 us/beat -> 60000000 / 357143 = 167.9999328 -> rounds to 168.0
        mid_168 = os.path.join(self.temp_dir, "kriti_168.mid")
        write_midi([(0.0, 1.0, 60, 100)], mid_168, bpm=168.0)
        mf_168 = read_midi(mid_168)
        self.assertEqual(mf_168.initial_bpm, 168.0)
        self.assertEqual(mf_168.tempo_map, [(0.0, 168.0)])

        # Multi-tempo including 290 BPM (206897 us -> 289.99937), 168 BPM, and deliberate fractional 120.5 BPM
        mid_multi = os.path.join(self.temp_dir, "multi_bpm.mid")
        write_midi(
            [(0.0, 1.0, 60, 100), (4.0, 1.0, 62, 100), (8.0, 1.0, 64, 100)],
            mid_multi,
            bpm=290.0,
            tempo_changes=[(0.0, 290.0), (4.0, 168.0), (8.0, 120.5)],
        )
        mf_multi = read_midi(mid_multi)
        self.assertEqual(mf_multi.initial_bpm, 290.0)
        self.assertEqual(mf_multi.tempo_map, [(0.0, 290.0), (4.0, 168.0), (8.0, 120.5)])

    def test_play_midi_timing_file_default_kriti_repro_and_beats_mode(self):
        from monochord.check import check_script
        from monochord.render import render_script

        # Kriti repro: 8 quarter notes at 168 BPM with 0.3-beat gate (last note ends at beat 7.3):
        # - At 120 BPM (old behavior / timing="beats"): 7.3 * 0.5s = 3.65s
        # - At 168 BPM (new default timing="file"): 7.3 * (60/168)s = 2.60714s
        mid_kriti = os.path.join(self.temp_dir, "kriti_8q.mid")
        notes_8q = [(float(i), 0.3, 60 + i, 100) for i in range(8)]
        write_midi(notes_8q, mid_kriti, bpm=168.0)

        # 1) Default timing="file" under default 120 BPM session
        self.session.backend.reset()
        self.session.clock.reset()
        use_bpm(120)
        play_midi(mid_kriti, synth="sine")
        evs_file = self.session.backend.events
        self.assertEqual(len(evs_file), 8)
        for i, ev in enumerate(evs_file):
            self.assertAlmostEqual(ev.start_time, i * (60.0 / 168.0), places=3)
            gate_dur = ev.attack + ev.decay + ev.sustain + ev.release
            self.assertAlmostEqual(gate_dur, 0.3 * (60.0 / 168.0), places=3)
        self.assertAlmostEqual(self.session.clock.logical_seconds, 7.3 * (60.0 / 168.0), places=3)
        # 2.607s at 120 BPM is 5.214 beats on the session clock
        self.assertAlmostEqual(self.session.clock.logical_beats, 7.3 * (120.0 / 168.0), places=3)

        # 2) timing="beats" (and ":beats") keeps re-timing by script's use_bpm(120) -> 3.65s
        for mode in ("beats", ":beats"):
            self.session.backend.reset()
            self.session.clock.reset()
            use_bpm(120)
            play_midi(mid_kriti, synth="sine", timing=mode)
            evs_beats = self.session.backend.events
            self.assertEqual(len(evs_beats), 8)
            for i, ev in enumerate(evs_beats):
                self.assertAlmostEqual(ev.start_time, i * 0.5, places=3)
                gate_dur = ev.attack + ev.decay + ev.sustain + ev.release
                self.assertAlmostEqual(gate_dur, 0.3 * 0.5, places=3)
            self.assertAlmostEqual(self.session.clock.logical_seconds, 3.65, places=3)
            self.assertAlmostEqual(self.session.clock.logical_beats, 7.3, places=3)

        # 3) Verify check_script and render_script agree on timing="file" default
        script_path = os.path.join(self.temp_dir, "kriti_check.py")
        wav_path = os.path.join(self.temp_dir, "kriti_check.wav")
        with open(script_path, "w") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track({wav_path!r}, play_after=False):\n"
                f"    play_midi({mid_kriti!r}, synth='sine', amp=0.2)\n"
            )
        chk = check_script(script_path)
        self.assertTrue(chk["ok"], chk)
        self.assertAlmostEqual(chk["tracks"][0]["timeline_seconds"], round(7.3 * 60.0 / 168.0, 3), places=3)
        rnd = render_script(script_path, output=wav_path, lufs=False)
        self.assertTrue(rnd["ok"], rnd)
        self.assertEqual(chk["tracks"][0]["timeline_seconds"], rnd["tracks"][0]["timeline_seconds"])
        self.assertEqual(chk["tracks"][0]["duration_seconds"], rnd["tracks"][0]["duration_seconds"])

    def test_play_midi_tempo_ramp_fermata_and_ritardando(self):
        # MIDI file with a tempo ramp:
        # Beat 0..2 at 120 BPM (1.0s), Beat 2..3 at 60 BPM (1.0s), Beat 3..4 at 40 BPM (1.5s fermata)
        # Total file duration = 3.5s over 4.0 beats
        mid_ramp = os.path.join(self.temp_dir, "ritardando.mid")
        notes = [
            (0.0, 2.0, 60, 90),
            (2.0, 1.0, 62, 90),
            (3.0, 1.0, 64, 90),
        ]
        tempo_changes = [(0.0, 120.0), (2.0, 60.0), (3.0, 40.0)]
        write_midi(notes, mid_ramp, division=480, tempo_changes=tempo_changes)

        # Play with timing="file" (and ":file") while script is at constant 120 BPM
        for mode in ("file", ":file"):
            self.session.backend.reset()
            self.session.clock.reset()
            use_bpm(120)
            play_midi(mid_ramp, synth="sine", timing=mode)
            evs = self.session.backend.events
            self.assertEqual(len(evs), 3)
            self.assertAlmostEqual(evs[0].start_time, 0.0, places=3)
            self.assertAlmostEqual(evs[0].attack + evs[0].decay + evs[0].sustain + evs[0].release, 1.0, places=3)
            self.assertAlmostEqual(evs[1].start_time, 1.0, places=3)
            self.assertAlmostEqual(evs[1].attack + evs[1].decay + evs[1].sustain + evs[1].release, 1.0, places=3)
            self.assertAlmostEqual(evs[2].start_time, 2.0, places=3)
            self.assertAlmostEqual(evs[2].attack + evs[2].decay + evs[2].sustain + evs[2].release, 1.5, places=3)
            self.assertAlmostEqual(self.session.clock.logical_seconds, 3.5, places=3)
            self.assertAlmostEqual(self.session.clock.logical_beats, 7.0, places=3)

        # Play with timing="beats" while script is at constant 120 BPM (0.5s/beat -> 2.0s total)
        self.session.backend.reset()
        self.session.clock.reset()
        use_bpm(120)
        play_midi(mid_ramp, synth="sine", timing="beats")
        evs_b = self.session.backend.events
        self.assertEqual(len(evs_b), 3)
        self.assertAlmostEqual(evs_b[0].start_time, 0.0, places=3)
        self.assertAlmostEqual(evs_b[0].attack + evs_b[0].decay + evs_b[0].sustain + evs_b[0].release, 1.0, places=3)
        self.assertAlmostEqual(evs_b[1].start_time, 1.0, places=3)
        self.assertAlmostEqual(evs_b[1].attack + evs_b[1].decay + evs_b[1].sustain + evs_b[1].release, 0.5, places=3)
        self.assertAlmostEqual(evs_b[2].start_time, 1.5, places=3)
        self.assertAlmostEqual(evs_b[2].attack + evs_b[2].decay + evs_b[2].sustain + evs_b[2].release, 0.5, places=3)
        self.assertAlmostEqual(self.session.clock.logical_seconds, 2.0, places=3)
        self.assertAlmostEqual(self.session.clock.logical_beats, 4.0, places=3)

    def test_play_midi_at_start_inside_mid_piece_tempo_map_and_inside_bus_fx(self):
        from monochord.dsl.time import tempo_map, use_tempo_map
        from monochord.dsl.fx import bus, fx
        from monochord.dsl.threads import in_thread

        # Clip with internal tempo change: beat 0..1 at 120 BPM (0.5s), beat 1..2 at 60 BPM (1.0s) -> total 1.5s
        mid_clip = os.path.join(self.temp_dir, "clip_ramp.mid")
        write_midi(
            [(0.0, 1.0, 60, 100), (1.0, 1.0, 64, 100)],
            mid_clip,
            division=480,
            tempo_changes=[(0.0, 120.0), (1.0, 60.0)],
        )

        # --- A. timing="file" in all 3 places ---
        self.session.backend.reset()
        self.session.clock.reset()
        use_bpm(120)  # 0.5s/beat

        # 1) At the start (t = 0.0s -> 1.5s, beat 0.0 -> 3.0)
        play_midi(mid_clip, synth="sine", timing="file")
        self.assertAlmostEqual(self.session.backend.events[0].start_time, 0.0, places=3)
        self.assertAlmostEqual(self.session.backend.events[1].start_time, 0.5, places=3)
        self.assertAlmostEqual(self.session.clock.logical_seconds, 1.5, places=3)
        self.assertAlmostEqual(self.session.clock.logical_beats, 3.0, places=3)

        # 2) Inside a tempo_map entered mid-piece at beat 3.0 (t = 1.5s):
        #    60 BPM -> 1.0s/beat, so 1.5s of file audio advances the clock by 1.5 beats (to beat 4.5, t = 3.0s)
        with tempo_map([(0, 60), (4, 60)], curve="step"):
            play_midi(mid_clip, synth="sine", timing="file")
        self.assertAlmostEqual(self.session.backend.events[2].start_time, 1.5, places=3)
        self.assertAlmostEqual(self.session.backend.events[3].start_time, 2.0, places=3)
        self.assertAlmostEqual(
            self.session.backend.events[3].attack
            + self.session.backend.events[3].decay
            + self.session.backend.events[3].sustain
            + self.session.backend.events[3].release,
            1.0,
            places=3,
        )
        self.assertAlmostEqual(self.session.clock.logical_seconds, 3.0, places=3)
        self.assertAlmostEqual(self.session.clock.logical_beats, 4.5, places=3)

        # 3) Inside bus(fx=...) after exiting tempo_map (restored to 120 BPM = 0.5s/beat at beat 4.5, t = 3.0s):
        #    1.5s of file audio advances clock by 3.0 beats (to beat 7.5, t = 4.5s)
        with bus("hymn_bus", fx=[fx("reverb", mix=0.2)]):
            play_midi(mid_clip, synth="sine", timing="file")
        self.assertEqual(self.session.backend.events[4].bus, "hymn_bus")
        self.assertAlmostEqual(self.session.backend.events[4].start_time, 3.0, places=3)
        self.assertAlmostEqual(self.session.backend.events[5].start_time, 3.5, places=3)
        self.assertAlmostEqual(self.session.clock.logical_seconds, 4.5, places=3)
        self.assertAlmostEqual(self.session.clock.logical_beats, 7.5, places=3)

        # --- B. timing="beats" in all 3 places ---
        self.session.backend.reset()
        self.session.clock.reset()
        use_bpm(120)  # 0.5s/beat

        # 1) At the start: 2 beats @ 120 BPM -> 1.0s
        play_midi(mid_clip, synth="sine", timing="beats")
        self.assertAlmostEqual(self.session.backend.events[0].start_time, 0.0, places=3)
        self.assertAlmostEqual(self.session.backend.events[1].start_time, 0.5, places=3)
        self.assertAlmostEqual(self.session.clock.logical_seconds, 1.0, places=3)
        self.assertAlmostEqual(self.session.clock.logical_beats, 2.0, places=3)

        # 2) Inside a tempo_map entered mid-piece at beat 2.0 (t = 1.0s):
        #    60 BPM -> 2 beats = 2.0s (to beat 4.0, t = 3.0s)
        with tempo_map([(0, 60), (4, 60)], curve="step"):
            play_midi(mid_clip, synth="sine", timing="beats")
        self.assertAlmostEqual(self.session.backend.events[2].start_time, 1.0, places=3)
        self.assertAlmostEqual(self.session.backend.events[3].start_time, 2.0, places=3)
        self.assertAlmostEqual(self.session.clock.logical_seconds, 3.0, places=3)
        self.assertAlmostEqual(self.session.clock.logical_beats, 4.0, places=3)

        # 3) Inside bus(fx=...) at 120 BPM (beat 4.0, t = 3.0s): 2 beats = 1.0s (to beat 6.0, t = 4.0s)
        with bus("hymn_bus", fx=[fx("reverb", mix=0.2)]):
            play_midi(mid_clip, synth="sine", timing="beats")
        self.assertEqual(self.session.backend.events[4].bus, "hymn_bus")
        self.assertAlmostEqual(self.session.backend.events[4].start_time, 3.0, places=3)
        self.assertAlmostEqual(self.session.backend.events[5].start_time, 3.5, places=3)
        self.assertAlmostEqual(self.session.clock.logical_seconds, 4.0, places=3)
        self.assertAlmostEqual(self.session.clock.logical_beats, 6.0, places=3)

        # --- C. @in_thread retiming when conductor tempo changes after thread definition ---
        with run_track(output_wav=None, play_after=False) as sess:
            @in_thread
            def part():
                sleep(2.0)  # beat 2.0
                play_midi(mid_clip, synth="sine", timing="file")  # 1.5s long -> ends at 3.5s (beat 3.5 at 60 BPM)
                sleep(1.0)  # beat 4.5 at 60 BPM -> 4.5s
                play("C5", sustain=0.5, release=0.5)

            # Conductor sets tempo to 60 BPM (1.0s/beat) AFTER @in_thread ran at 120 BPM
            use_tempo_map([(0, 60), (8, 60)], curve="step")

        evs_retimed = sess.backend.events
        self.assertEqual(len(evs_retimed), 3)
        # Beat 2.0 at 60 BPM is 2.0s; from 2.0s, mid_clip plays at its own file seconds (+0.0s, +0.5s, ending at +1.5s = 3.5s)
        self.assertAlmostEqual(evs_retimed[0].start_time, 2.0, places=3)
        self.assertAlmostEqual(evs_retimed[1].start_time, 2.5, places=3)
        # Subsequent sleep(1.0); play("C5") after play_midi lands at beat 4.5 (4.5s)
        self.assertAlmostEqual(evs_retimed[2].start_time, 4.5, places=3)
        self.assertAlmostEqual(evs_retimed[2]._onset_beat, 4.5, places=3)
        self.assertAlmostEqual(evs_retimed[2]._gate_end_beat, 5.0, places=3)
        self.assertAlmostEqual(sess.timeline_seconds, 4.5, places=3)
        self.assertEqual(len(sess.thread_runs), 1)
        self.assertAlmostEqual(sess.thread_runs[0]["end_beat"], 4.5, places=3)
        self.assertAlmostEqual(sess.thread_runs[0]["events"][2][0], 4.5, places=3)
        self.assertAlmostEqual(sess.thread_runs[0]["events"][2][1], 5.0, places=3)

    def test_play_midi_note_list_preserves_tempo_map_with_quantize_and_groove(self):
        from monochord.dsl.api import groove

        # Multi-tempo MIDI file: beat 0..2 at 120 BPM (1.0s), beat 2..4 at 60 BPM (2.0s)
        mid_ramp = os.path.join(self.temp_dir, "notes_list_ramp.mid")
        write_midi(
            [(0.02, 1.98, 60, 100), (2.02, 1.98, 64, 100)],
            mid_ramp,
            division=480,
            tempo_changes=[(0.0, 120.0), (2.0, 60.0)],
        )

        # Passing read_midi(...).notes (list of MidiNotes) with quantize=1.0 and timing="file"
        note_list = read_midi(mid_ramp).notes
        self.session.backend.reset()
        self.session.clock.reset()
        use_bpm(120)
        play_midi(note_list, synth="sine", quantize=1.0, timing="file")
        evs_q = self.session.backend.events
        self.assertEqual(len(evs_q), 2)
        # Quantized to beats (0.0, dur 2.0) -> 0.0s..1.0s and (2.0, dur 2.0) -> 1.0s..3.0s via _tempo_map on MidiNote
        self.assertAlmostEqual(evs_q[0].start_time, 0.0, places=3)
        self.assertAlmostEqual(evs_q[0].attack + evs_q[0].decay + evs_q[0].sustain + evs_q[0].release, 1.0, places=3)
        self.assertAlmostEqual(evs_q[1].start_time, 1.0, places=3)
        self.assertAlmostEqual(evs_q[1].attack + evs_q[1].decay + evs_q[1].sustain + evs_q[1].release, 2.0, places=3)
        self.assertAlmostEqual(self.session.clock.logical_seconds, 3.0, places=3)

        # Passing mf.notes with active groove and timing="file"
        mf = read_midi(mid_ramp)
        self.session.backend.reset()
        self.session.clock.reset()
        use_bpm(120)
        with groove("swing"):
            play_midi(mf.notes, synth="sine", quantize=1.0, timing="file")
        evs_g = self.session.backend.events
        self.assertEqual(len(evs_g), 2)
        self.assertAlmostEqual(evs_g[0].start_time, 0.0, places=3)
        self.assertAlmostEqual(evs_g[1].start_time, 1.0, places=3)
        self.assertAlmostEqual(evs_g[1].attack + evs_g[1].decay + evs_g[1].sustain + evs_g[1].release, 2.0, places=3)

    def test_play_midi_invalid_timing_raises_value_error(self):
        mid_path = os.path.join(self.temp_dir, "t.mid")
        write_midi([(0.0, 1.0, 60, 100)], mid_path, bpm=120.0)

        for bad in ("seconds", "clock", "", 123, None):
            with self.assertRaises(ValueError) as ctx:
                play_midi(mid_path, timing=bad)  # type: ignore[arg-type]
            self.assertIn("timing", str(ctx.exception))
            self.assertIn("'file'", str(ctx.exception))
            self.assertIn("'beats'", str(ctx.exception))


class TestPriority14RoundTrip(unittest.TestCase):
    """Priority 1.4: MIDI round-trip for pitch glides and trailing rest / piece length."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.session = get_session()
        self.session.reset()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_midi_glide_export_pitch_bend_ramp_and_roundtrip(self):
        from monochord.dsl.api import midi_to_hz, tempo_map
        from monochord import bus

        mid_path = os.path.join(self.temp_dir, "t5_glide.mid")
        C = 12.0 / 53.0
        with run_track(output_wav=None, midi=mid_path, play_after=False) as sess:
            use_bpm(60)
            # 1) Breakpoint list: hold 18 commas for 2 beats, glide down to 16 commas over beats 2..4
            play(
                [(0, 69 + 18 * C), (2, 69 + 18 * C), (4, 69 + 16 * C)],
                synth="saw",
                sustain=4.0,
                release=0.0,
            )
            sleep(5.0)
            # 2) target_note + slide_dur within ±2 semitones (A4 -> B4 = +200 cents)
            play("A4", target_note="B4", slide_dur=2.0, synth="saw", sustain=2.0, release=0.0)
            sleep(3.0)

        self.assertIn(
            "MIDI export: 1 microtonal note exported with pitch bend (up to 8 cents)",
            sess.info,
        )
        self.assertIn(
            "MIDI export: 2 pitch glides exported as pitch-bend ramps",
            sess.info,
        )

        mf = read_midi(mid_path)
        self.assertEqual(len(mf.notes), 2)
        # RPN 0,0 Pitch Bend Sensitivity CCs are preserved in raw track events
        # but must not be reported as ignored CCs by summarize_midi_cc / play_midi / inspect.
        from monochord.core.midi import summarize_midi_cc

        rpn_ccs = [ev for ev in mf.tracks[1].events if ev.get("type") == "cc"]
        self.assertGreaterEqual(len(rpn_ccs), 6)
        self.assertEqual(summarize_midi_cc(mf), [])
        # Track 1 has multiple pitch-bend ramp events
        pb_events = [ev for ev in mf.tracks[1].events if ev.get("type") == "pitch_bend"]
        self.assertGreater(len(pb_events), 16)

        n0, n1 = mf.notes[0], mf.notes[1]
        self.assertEqual(n0.note, 73)
        self.assertAlmostEqual(n0.pitch_bend_cents, 7.54, delta=0.1)
        self.assertGreaterEqual(len(n0.pitch_bend_env), 10)
        # Beat 0..2 holds +7.54 cents, beat 4 reaches -37.74 cents
        self.assertAlmostEqual(n0.pitch_bend_env[0][0], 0.0, places=3)
        self.assertAlmostEqual(n0.pitch_bend_env[0][1], 7.54, delta=0.15)
        hold_pt = next(c for b, c in n0.pitch_bend_env if abs(b - 2.0) < 1e-3)
        self.assertAlmostEqual(hold_pt, 7.54, delta=0.15)
        self.assertAlmostEqual(n0.pitch_bend_env[-1][0], 4.0, places=3)
        self.assertAlmostEqual(n0.pitch_bend_env[-1][1], -37.74, delta=0.15)

        self.assertEqual(n1.note, 69)
        self.assertAlmostEqual(n1.pitch_bend_cents, 0.0, places=2)
        self.assertGreaterEqual(len(n1.pitch_bend_env), 10)
        self.assertAlmostEqual(n1.pitch_bend_env[0][0], 0.0, places=3)
        self.assertAlmostEqual(n1.pitch_bend_env[0][1], 0.0, delta=0.1)
        self.assertAlmostEqual(n1.pitch_bend_env[-1][0], 2.0, places=3)
        self.assertAlmostEqual(n1.pitch_bend_env[-1][1], 200.0, delta=0.15)

        # Round-trip via play_midi in 3 places: start, mid-piece tempo_map, and bus(fx=...)
        with run_track(output_wav=None, play_after=False) as rt_sess:
            use_bpm(60)
            play_midi(mid_path, synth="sine")
            with tempo_map([(0, 120), (8, 120)]):
                with bus("lead_bus", fx=[("lpf", {"cutoff": 2000})]):
                    play_midi(mid_path, synth="sine", timing="beats")

        self.assertFalse(any("ignored" in m for m in rt_sess.info))
        evs = rt_sess.backend.events
        self.assertEqual(len(evs), 4)
        for idx in (0, 2):
            fe = evs[idx].freq_env
            self.assertIsNotNone(fe)
            self.assertAlmostEqual(fe[0][1], midi_to_hz(69 + 18 * C), delta=0.5)
            self.assertAlmostEqual(fe[-1][1], midi_to_hz(69 + 16 * C), delta=0.5)
        for idx in (1, 3):
            fe = evs[idx].freq_env
            self.assertIsNotNone(fe)
            self.assertAlmostEqual(fe[0][1], 440.0, delta=0.5)
            self.assertAlmostEqual(fe[-1][1], midi_to_hz(71), delta=0.5)
        # In the 120 BPM tempo_map block (timing="beats"), the 2-beat slide takes 1.0s
        self.assertAlmostEqual(evs[3].freq_env[-1][0], 1.0, places=3)

    def test_sample_instrument_glide_export_and_flattening(self):
        import math
        import wave
        from monochord.dsl.api import sample_instrument

        inst_dir = os.path.join(self.temp_dir, "flute_samples")
        os.makedirs(inst_dir, exist_ok=True)
        c4_wav = os.path.join(inst_dir, "C4.wav")
        sr = 44100
        n_frames = int(sr * 0.4)
        samples = [int(16000 * math.sin(2.0 * math.pi * 261.63 * i / sr)) for i in range(n_frames)]
        with wave.open(c4_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack(f"<{n_frames}h", *samples))

        mid_path = os.path.join(self.temp_dir, "sampler_glide.mid")
        with run_track(output_wav=None, midi=mid_path, play_after=False) as sess:
            use_bpm(60)
            # 1) Within ±2 semitones: C4 -> D4 (+200 cents) over 2 beats
            sample_instrument(
                inst_dir,
                note=[(0, "C4"), (2, "D4")],
                sustain=2.0,
                release=0.0,
            )
            sleep(3.0)
            # 2) Exceeds ±2 semitones: C4 -> G4 (+700 cents) -> flattened
            sample_instrument(
                inst_dir,
                note=[(0, "C4"), (2, "G4")],
                sustain=2.0,
                release=0.0,
            )
            sleep(3.0)

        self.assertIn(
            "MIDI export: 1 pitch glide exported as pitch-bend ramp",
            sess.info,
        )
        self.assertIn(
            "MIDI export: 1 pitch glide (exceeds ±2-semitone bend window, 4-semitone max span) flattened to initial pitch",
            sess.info,
        )
        mf = read_midi(mid_path)
        self.assertEqual(len(mf.notes), 2)
        self.assertEqual(mf.notes[0].note, 60)
        self.assertGreaterEqual(len(mf.notes[0].pitch_bend_env), 10)
        self.assertAlmostEqual(mf.notes[0].pitch_bend_env[0][1], 0.0, delta=0.1)
        self.assertAlmostEqual(mf.notes[0].pitch_bend_env[-1][0], 2.0, places=3)
        self.assertAlmostEqual(mf.notes[0].pitch_bend_env[-1][1], 200.0, delta=0.15)
        self.assertEqual(mf.notes[1].note, 60)
        self.assertEqual(mf.notes[1].pitch_bend_env, ())

    def test_midi_glide_over_two_semitones_flattened_info(self):
        mid_path = os.path.join(self.temp_dir, "wide_glide.mid")
        with run_track(output_wav=None, midi=mid_path, play_after=False) as sess:
            use_bpm(120)
            # Wide breakpoint glide (7 semitones > 2 semitones) -> flattened
            play([(0, "C4"), (1, "G4")], synth="sine", sustain=1.0, release=0.0)
            sleep(1.0)
            # Wide target_note glide (7 semitones > 2 semitones) -> flattened
            play("C4", target_note="G4", slide_dur=1.0, synth="sine", sustain=1.0, release=0.0)
            sleep(1.0)
            # Flat breakpoint list (0 cents change) -> not a glide
            play([(0, "E4"), (1, "E4")], synth="sine", sustain=1.0, release=0.0)
            sleep(1.0)

        self.assertIn(
            "MIDI export: 2 pitch glides (exceeds ±2-semitone bend window, 4-semitone max span) flattened to initial pitch",
            sess.info,
        )
        self.assertFalse(any("pitch-bend ramp" in m for m in sess.info))
        mf = read_midi(mid_path)
        self.assertEqual(len(mf.notes), 3)
        for n in mf.notes:
            self.assertEqual(n.pitch_bend_env, ())

    def test_trailing_rest_and_piece_length_end_of_track_roundtrip(self):
        from monochord.dsl.api import beat

        # 1) Trailing sleep after last note (kriti repro scenario: 1.0b note + sleep to 4.0b)
        t1_mid = os.path.join(self.temp_dir, "t1.mid")
        with run_track(output_wav=None, midi=t1_mid, play_after=False) as s1:
            use_bpm(120)
            play("C4", sustain=1.0, release=0.2)
            sleep(4.0)

        self.assertAlmostEqual(s1.timeline_seconds, 2.0, places=3)
        mf1 = read_midi(t1_mid)
        self.assertAlmostEqual(mf1.duration_beats, 4.0, places=3)
        self.assertAlmostEqual(mf1.duration_seconds, 2.0, places=3)
        self.assertAlmostEqual(mf1.tracks[1].duration_beats, 4.0, places=3)
        self.assertAlmostEqual(mf1.tracks[1].duration_seconds, 2.0, places=3)

        # Re-importing with play_midi(..., timing="file") and timing="beats" advances full 4.0 beats
        with run_track(output_wav=None, play_after=False) as s1_rt:
            use_bpm(120)
            play_midi(t1_mid, synth="sine")
            b_after_file = beat()
            play_midi(t1_mid, synth="sine", timing="beats")
            b_after_beats = beat()

        self.assertAlmostEqual(b_after_file, 4.0, places=3)
        self.assertAlmostEqual(b_after_beats, 8.0, places=3)
        self.assertAlmostEqual(s1_rt.timeline_seconds, 4.0, places=3)

        # 2) run_track(length=8) with a 1-beat note preserves 8-beat length in MIDI
        t2_mid = os.path.join(self.temp_dir, "t2.mid")
        with run_track(output_wav=None, midi=t2_mid, length=8, play_after=False) as s2:
            use_bpm(120)
            play("C4", sustain=1.0, release=0.2)
            sleep(1.0)

        self.assertAlmostEqual(s2.timeline_seconds, 4.0, places=3)
        mf2 = read_midi(t2_mid)
        self.assertAlmostEqual(mf2.duration_beats, 8.0, places=3)
        self.assertAlmostEqual(mf2.duration_seconds, 4.0, places=3)

        with run_track(output_wav=None, play_after=False) as s2_rt:
            use_bpm(120)
            play_midi(t2_mid, synth="sine")
            b2_after = beat()

        self.assertAlmostEqual(b2_after, 8.0, places=3)
        self.assertAlmostEqual(s2_rt.timeline_seconds, 4.0, places=3)

        # 3) Direct write_midi(..., duration_beats=...) validation
        for bad_dur in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                write_midi([(0.0, 1.0, 60, 100)], t1_mid, duration_beats=bad_dur)
        for bad_type in (True, "4.0"):
            with self.assertRaises(TypeError):
                write_midi([(0.0, 1.0, 60, 100)], t1_mid, duration_beats=bad_type)  # type: ignore[arg-type]


class TestPriority15EndToEnd(unittest.TestCase):
    """Priority 1.5: End-to-end MIDI tests for sustain pedal cycles, tempo ramps, and 3-place play_midi rendering."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.session = Session()
        self.prev = set_session(self.session)

    def tearDown(self):
        set_session(self.prev)
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @staticmethod
    def _pcm_to_mono_float(pcm_bytes: bytes) -> "Any":
        import numpy as np

        raw = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
        return raw.reshape(-1, 2).mean(axis=1)

    def test_pedalled_file_durations_and_rendered_audio_extensions(self):
        import numpy as np

        # 120 BPM (0.5s/beat), division = 480 ticks/beat.
        # Covers all 3 pedal scenarios in one SMF:
        # 1) Note extended to pedal-up:
        #    Cycle 1: CC64=127 at beat 0.0 (0 ticks) .. CC64=0 at beat 1.5 (720 ticks, 0.75s).
        #    C4 (60) On at beat 0.0 (0 ticks), Off at beat 0.2 (96 ticks, 0.10s) -> held to beat 1.5 (0.75s).
        # 2) Overlapping pedal cycles (note held across pedal-up into next pedal cycle + note inside Cycle 2):
        #    E4 (64) On at beat 1.2 (576 ticks, 0.60s), held across Cycle 1 pedal-up at beat 1.5 (720 ticks)
        #    and Cycle 2 pedal-down (CC64=127 at beat 1.6, 768 ticks, 0.80s), Off at beat 1.8 (864 ticks, 0.90s)
        #    while Cycle 2 is down -> extended to Cycle 2 pedal-up at beat 3.0 (1440 ticks, 1.50s).
        #    G4 (67) On at beat 1.6 (768 ticks, 0.80s), Off at beat 1.8 (864 ticks, 0.90s) -> held to beat 3.0 (1.50s).
        # 3) Pedal still down at end of track:
        #    Cycle 3: CC64=127 at beat 3.2 (1536 ticks, 1.60s), never released before track end at beat 4.8 (2304 ticks, 2.40s).
        #    C5 (72) On at beat 3.2 (1536 ticks, 1.60s), Off at beat 3.4 (1632 ticks, 1.70s) -> extended to beat 4.8 (2.40s).
        events = [
            (0, 0, bytes([0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20])),  # 120 BPM
            (0, 1, bytes([0xB0, 64, 127])),                        # Cycle 1 pedal down (beat 0.0)
            (0, 3, bytes([0x90, 60, 100])),                        # C4 On (beat 0.0)
            (96, 1, bytes([0x80, 60, 0])),                         # C4 Off (beat 0.2) -> extended to beat 1.5
            (576, 3, bytes([0x90, 64, 100])),                      # E4 On (beat 1.2)
            (720, 1, bytes([0xB0, 64, 0])),                        # Cycle 1 pedal up (beat 1.5)
            (768, 2, bytes([0xB0, 64, 127])),                      # Cycle 2 pedal down (beat 1.6)
            (768, 3, bytes([0x90, 67, 100])),                      # G4 On (beat 1.6)
            (864, 1, bytes([0x80, 64, 0])),                        # E4 Off (beat 1.8) -> extended to beat 3.0
            (864, 1, bytes([0x80, 67, 0])),                        # G4 Off (beat 1.8) -> extended to beat 3.0
            (1440, 1, bytes([0xB0, 64, 0])),                       # Cycle 2 pedal up (beat 3.0)
            (1536, 2, bytes([0xB0, 64, 127])),                     # Cycle 3 pedal down (beat 3.2, stays down)
            (1536, 3, bytes([0x90, 72, 100])),                     # C5 On (beat 3.2)
            (1632, 1, bytes([0x80, 72, 0])),                       # C5 Off (beat 3.4) -> extended to beat 4.8 (EOT)
            (2304, 1, bytes([0xB0, 64, 127])),                     # Keep track open to beat 4.8 with pedal still down
        ]
        mid_path = os.path.join(self.temp_dir, "pedalled_suite.mid")
        header = struct.pack(">4sIHHh", b"MThd", 6, 0, 1, 480)
        with open(mid_path, "wb") as f:
            f.write(header + _encode_track_events(events))

        mf_ped = read_midi(mid_path, pedal=True)
        self.assertTrue(mf_ped.pedal_applied)
        self.assertEqual(mf_ped.pedal_extended_notes, 4)
        by_pitch_ped = {n.note: n for n in mf_ped.notes}
        self.assertAlmostEqual(by_pitch_ped[60].duration_beats, 1.5, places=3)
        self.assertAlmostEqual(by_pitch_ped[60].duration, 0.75, places=3)
        self.assertAlmostEqual(by_pitch_ped[64].duration_beats, 1.8, places=3)
        self.assertAlmostEqual(by_pitch_ped[64].duration, 0.90, places=3)
        self.assertAlmostEqual(by_pitch_ped[67].duration_beats, 1.4, places=3)
        self.assertAlmostEqual(by_pitch_ped[67].duration, 0.70, places=3)
        self.assertAlmostEqual(by_pitch_ped[72].duration_beats, 1.6, places=3)
        self.assertAlmostEqual(by_pitch_ped[72].duration, 0.80, places=3)

        mf_unped = read_midi(mid_path, pedal=False)
        self.assertFalse(mf_unped.pedal_applied)
        self.assertEqual(mf_unped.pedal_extended_notes, 0)
        by_pitch_unped = {n.note: n for n in mf_unped.notes}
        self.assertAlmostEqual(by_pitch_unped[60].duration_beats, 0.2, places=3)
        self.assertAlmostEqual(by_pitch_unped[60].duration, 0.10, places=3)
        self.assertAlmostEqual(by_pitch_unped[64].duration_beats, 0.6, places=3)
        self.assertAlmostEqual(by_pitch_unped[64].duration, 0.30, places=3)
        self.assertAlmostEqual(by_pitch_unped[67].duration_beats, 0.2, places=3)
        self.assertAlmostEqual(by_pitch_unped[67].duration, 0.10, places=3)
        self.assertAlmostEqual(by_pitch_unped[72].duration_beats, 0.2, places=3)
        self.assertAlmostEqual(by_pitch_unped[72].duration, 0.10, places=3)

        # Render audio with pedal=True vs pedal=False and verify audio in the 3 extension windows
        sr = 44100
        self.session.backend.reset()
        self.session.clock.reset()
        play_midi(mid_path, synth="sine", amp=0.4, pedal=True)
        audio_ped = self._pcm_to_mono_float(self.session.backend.render_pcm(to_seconds=2.5))

        self.session.backend.reset()
        self.session.clock.reset()
        play_midi(mid_path, synth="sine", amp=0.4, pedal=False)
        audio_unped = self._pcm_to_mono_float(self.session.backend.render_pcm(to_seconds=2.5))

        # Window 1 (0.25s..0.55s): C4 key-up was at 0.10s, pedal holds C4 until 0.75s
        w1_ped = float(np.sqrt(np.mean(audio_ped[int(0.25 * sr) : int(0.55 * sr)] ** 2)))
        w1_unped = float(np.max(np.abs(audio_unped[int(0.25 * sr) : int(0.55 * sr)])))
        self.assertGreater(w1_ped, 0.05)
        self.assertLess(w1_unped, 1e-4)

        # Window 2 (1.05s..1.45s): E4 and G4 key-up was at 0.90s, Cycle 2 pedal holds both until 1.50s
        w2_ped = float(np.sqrt(np.mean(audio_ped[int(1.05 * sr) : int(1.45 * sr)] ** 2)))
        w2_unped = float(np.max(np.abs(audio_unped[int(1.05 * sr) : int(1.45 * sr)])))
        self.assertGreater(w2_ped, 0.05)
        self.assertLess(w2_unped, 1e-4)

        # Window 3 (1.85s..2.30s): C5 key-up was at 1.70s, open pedal at EOT holds C5 until 2.40s
        w3_ped = float(np.sqrt(np.mean(audio_ped[int(1.85 * sr) : int(2.30 * sr)] ** 2)))
        w3_unped = float(np.max(np.abs(audio_unped[int(1.85 * sr) : int(2.30 * sr)])))
        self.assertGreater(w3_ped, 0.05)
        self.assertLess(w3_unped, 1e-4)

    def test_tempo_ramp_file_both_timing_modes_and_deterministic_render(self):
        import wave
        import numpy as np
        from monochord.check import check_script
        from monochord.render import render_script

        # MIDI file with a 4-step tempo ramp (ritardando):
        # Beat 0..1 @ 160 BPM (0.375s), Beat 1..2 @ 120 BPM (0.500s),
        # Beat 2..3 @ 80 BPM (0.750s), Beat 3..4 @ 60 BPM (1.000s) -> total 2.625s over 4.0 beats
        mid_ramp = os.path.join(self.temp_dir, "ramp_ritard.mid")
        notes = [
            (0.0, 0.8, 60, 100),
            (1.0, 0.8, 64, 100),
            (2.0, 0.8, 67, 100),
            (3.0, 0.8, 72, 100),
        ]
        tempo_changes = [(0.0, 160.0), (1.0, 120.0), (2.0, 80.0), (3.0, 60.0)]
        write_midi(notes, mid_ramp, division=480, tempo_changes=tempo_changes, duration_beats=4.0)

        mf = read_midi(mid_ramp)
        self.assertEqual(mf.tempo_map, tempo_changes)
        self.assertAlmostEqual(mf.duration_beats, 4.0, places=3)
        self.assertAlmostEqual(mf.duration_seconds, 2.625, places=3)

        # Script 1: timing="file" (at script BPM 120, file timing preserves 2.625s ramp)
        script_file = os.path.join(self.temp_dir, "play_file.py")
        wav_file_1 = os.path.join(self.temp_dir, "play_file_1.wav")
        wav_file_2 = os.path.join(self.temp_dir, "play_file_2.wav")
        with open(script_file, "w") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track({wav_file_1!r}, play_after=False):\n"
                "    use_bpm(120)\n"
                f"    play_midi({mid_ramp!r}, synth='sine', amp=0.3, timing='file')\n"
            )

        # Script 2: timing="beats" (at script BPM 120 = 0.5s/beat, 4.0 beats takes 2.0s)
        script_beats = os.path.join(self.temp_dir, "play_beats.py")
        wav_beats = os.path.join(self.temp_dir, "play_beats.wav")
        with open(script_beats, "w") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track({wav_beats!r}, play_after=False):\n"
                "    use_bpm(120)\n"
                f"    play_midi({mid_ramp!r}, synth='sine', amp=0.3, timing='beats')\n"
            )

        chk_file = check_script(script_file, analyze_audio=True)
        self.assertTrue(chk_file["ok"], chk_file)
        self.assertAlmostEqual(chk_file["tracks"][0]["timeline_seconds"], 2.625, places=3)
        rnd_file_1 = render_script(script_file, output=wav_file_1, seed=77, lufs=False, no_backup=True)
        self.assertTrue(rnd_file_1["ok"], rnd_file_1)
        self.assertEqual(chk_file["tracks"][0]["timeline_seconds"], rnd_file_1["tracks"][0]["timeline_seconds"])

        # Deterministic byte-identical render for the same seed
        rnd_file_2 = render_script(script_file, output=wav_file_2, seed=77, lufs=False, no_backup=True)
        self.assertTrue(rnd_file_2["ok"], rnd_file_2)
        with open(wav_file_1, "rb") as f1, open(wav_file_2, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

        chk_beats = check_script(script_beats, analyze_audio=True)
        self.assertTrue(chk_beats["ok"], chk_beats)
        self.assertAlmostEqual(chk_beats["tracks"][0]["timeline_seconds"], 2.0, places=3)
        rnd_beats = render_script(script_beats, output=wav_beats, seed=77, lufs=False, no_backup=True)
        self.assertTrue(rnd_beats["ok"], rnd_beats)
        self.assertEqual(chk_beats["tracks"][0]["timeline_seconds"], rnd_beats["tracks"][0]["timeline_seconds"])

        # Compare rendered WAVs: in window 2.05s..2.35s, note 3 (1.625s..2.425s in file timing) is active
        # in wav_file_1, whereas wav_beats (note 3 at 1.50s..1.90s) has already finished.
        def _read_mono_float(p: str) -> np.ndarray:
            with wave.open(p, "rb") as wf:
                self.assertEqual(wf.getframerate(), 44100)
                raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
                return raw.reshape(-1, wf.getnchannels()).mean(axis=1)

        arr_file = _read_mono_float(wav_file_1)
        arr_beats = _read_mono_float(wav_beats)
        sr = 44100
        tail_rms_file = float(np.sqrt(np.mean(arr_file[int(2.05 * sr) : int(2.35 * sr)] ** 2)))
        tail_peak_beats = float(np.max(np.abs(arr_beats[int(2.05 * sr) : int(2.35 * sr)])))
        self.assertGreater(tail_rms_file, 0.03)
        self.assertLess(tail_peak_beats, 1e-4)

    def test_play_midi_start_mid_piece_tempo_map_and_bus_fx_rendered_audio(self):
        import numpy as np
        from monochord.check import check_script
        from monochord.render import render_script
        from monochord.dsl.time import tempo_map
        from monochord.dsl.fx import bus, fx

        # Pedalled + tempo-ramped motif:
        # Beat 0..1 @ 120 BPM (0.5s), Beat 1..2 @ 60 BPM (1.0s) -> total 1.5s (2.0 beats)
        # C4 On at 0.0, Off at 0.25 with CC64=127 held until beat 1.0 (0.5s); E4 On at 1.0, Off at 2.0 (1.5s)
        events = [
            (0, 0, bytes([0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20])),    # 120 BPM at beat 0
            (0, 1, bytes([0xB0, 64, 127])),                          # Pedal down at beat 0
            (0, 3, bytes([0x90, 60, 100])),                          # C4 On at beat 0
            (120, 1, bytes([0x80, 60, 0])),                          # C4 Off at beat 0.25 -> held to beat 1.0
            (480, 0, bytes([0xFF, 0x51, 0x03, 0x0F, 0x42, 0x40])),  # 60 BPM at beat 1.0
            (480, 1, bytes([0xB0, 64, 0])),                          # Pedal up at beat 1.0 (0.5s)
            (480, 3, bytes([0x90, 64, 100])),                        # E4 On at beat 1.0 (0.5s)
            (960, 1, bytes([0x80, 64, 0])),                          # E4 Off at beat 2.0 (1.5s)
        ]
        mid_path = os.path.join(self.temp_dir, "motif_pedal_ramp.mid")
        header = struct.pack(">4sIHHh", b"MThd", 6, 0, 1, 480)
        with open(mid_path, "wb") as f:
            f.write(header + _encode_track_events(events))

        sr = 44100
        for timing_mode in ("file", "beats"):
            # Render with LPF bus vs dry bus to prove bus(fx=...) processes play_midi audio
            audios = {}
            for label, bus_fx in (("lpf", [fx("lpf", cutoff=300)]), ("dry", [])):
                self.session.backend.reset()
                self.session.clock.reset()
                use_bpm(120)  # 0.5s/beat

                # 1) At the start
                play_midi(mid_path, synth="saw", amp=0.25, timing=timing_mode)
                t_after_start = self.session.clock.logical_seconds

                # 2) Mid-piece inside a continuous linear tempo_map (90 BPM -> 60 BPM over 2 beats)
                with tempo_map([(0, 90), (2, 60)], curve="linear"):
                    play_midi(mid_path, synth="saw", amp=0.25, timing=timing_mode)
                t_after_tm = self.session.clock.logical_seconds

                # 3) Inside bus(fx=...)
                with bus(f"bus_{label}", fx=bus_fx):
                    play_midi(mid_path, synth="saw", amp=0.25, timing=timing_mode)
                t_end = self.session.clock.logical_seconds

                arr = self._pcm_to_mono_float(self.session.backend.render_pcm(to_seconds=t_end + 0.1))
                audios[label] = (arr, t_after_start, t_after_tm, t_end)

            arr_lpf, t1, t2, t3 = audios["lpf"]
            arr_dry, _, _, _ = audios["dry"]

            # All 3 windows (start, mid-piece tempo_map, bus(fx=...)) must be non-silent
            rms_w1 = float(np.sqrt(np.mean(arr_lpf[int(0.05 * sr) : int((t1 - 0.05) * sr)] ** 2)))
            rms_w2 = float(np.sqrt(np.mean(arr_lpf[int((t1 + 0.05) * sr) : int((t2 - 0.05) * sr)] ** 2)))
            rms_w3 = float(np.sqrt(np.mean(arr_lpf[int((t2 + 0.05) * sr) : int((t3 - 0.05) * sr)] ** 2)))
            self.assertGreater(rms_w1, 0.02, f"Start window silent for timing={timing_mode}")
            self.assertGreater(rms_w2, 0.02, f"tempo_map window silent for timing={timing_mode}")
            self.assertGreater(rms_w3, 0.01, f"bus(fx=...) window silent for timing={timing_mode}")

            # Verify the 300 Hz LPF on bus(fx=...) significantly attenuates high-frequency energy vs dry
            w3_slice = slice(int((t2 + 0.05) * sr), int((t3 - 0.05) * sr))
            hf_lpf = float(np.sqrt(np.mean(np.diff(arr_lpf[w3_slice]) ** 2)))
            hf_dry = float(np.sqrt(np.mean(np.diff(arr_dry[w3_slice]) ** 2)))
            self.assertLess(hf_lpf, hf_dry * 0.35, f"LPF bus did not filter saw in timing={timing_mode}")

        # End-to-end script check + stem render with play_midi at start, inside tempo_map, and inside bus(fx=...)
        script_path = os.path.join(self.temp_dir, "three_places.py")
        wav_path = os.path.join(self.temp_dir, "three_places.wav")
        stems_dir = os.path.join(self.temp_dir, "stems")
        with open(script_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                f"with run_track({wav_path!r}, play_after=False):\n"
                "    use_bpm(120)\n"
                f"    play_midi({mid_path!r}, synth='sine', amp=0.25, timing='file')\n"
                "    with tempo_map([(0, 90), (2, 60)], curve='linear'):\n"
                f"        play_midi({mid_path!r}, synth='sine', amp=0.25, timing='beats')\n"
                "    with bus('choral', fx=[fx('reverb', room=0.6, mix=0.35)]):\n"
                f"        play_midi({mid_path!r}, synth='sine', amp=0.25, timing='file')\n"
            )
        chk = check_script(script_path)
        self.assertTrue(chk["ok"], chk)
        self.assertEqual(chk["tracks"][0]["notes"], 6)
        rnd = render_script(
            script_path,
            output=wav_path,
            stems_dir=stems_dir,
            bus_stems=True,
            lufs=False,
            no_backup=True,
        )
        self.assertTrue(rnd["ok"], rnd)
        self.assertEqual(chk["tracks"][0]["timeline_seconds"], rnd["tracks"][0]["timeline_seconds"])
        stem_choral = os.path.join(stems_dir, "stem_choral.wav")
        self.assertTrue(os.path.isfile(stem_choral))
        stems_by_src = {s["source"]: s for s in rnd["tracks"][0]["stems"]}
        self.assertIn("stem_choral", stems_by_src)
        self.assertGreater(stems_by_src["stem_choral"]["peak"], 0.02)

    def test_sample_instrument_pedal_and_tempo_ramp_loop_recipe(self):
        import math
        import wave
        import numpy as np
        from monochord.dsl.api import sample_instrument

        # Build a minimal 2-layer piano sample folder
        inst_dir = os.path.join(self.temp_dir, "mini_piano")
        os.makedirs(inst_dir, exist_ok=True)
        sr = 44100
        n_frames = int(sr * 2.5)
        for name, freq, amp_scale in (("C4_p.wav", 261.63, 0.35), ("C4_f.wav", 261.63, 0.85)):
            t_arr = np.arange(n_frames, dtype=np.float64) / sr
            samples = (amp_scale * 20000.0 * np.sin(2.0 * math.pi * freq * t_arr)).astype("<i2")
            with wave.open(os.path.join(inst_dir, name), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(samples.tobytes())

        # Pedalled + tempo-ramped MIDI file:
        # Beat 0..1 @ 120 BPM (0.5s), Beat 1..2 @ 60 BPM (1.0s) -> pedal up at beat 2.0 (1.5s)
        events = [
            (0, 0, bytes([0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20])),    # 120 BPM at beat 0
            (0, 1, bytes([0xB0, 64, 127])),                          # Pedal down at beat 0
            (0, 3, bytes([0x90, 60, 110])),                          # C4 On at beat 0.0 (0.0s)
            (120, 1, bytes([0x80, 60, 0])),                          # C4 Off at beat 0.25 (0.125s) -> held to beat 2.0 (1.5s)
            (480, 0, bytes([0xFF, 0x51, 0x03, 0x0F, 0x42, 0x40])),  # 60 BPM at beat 1.0 (0.5s)
            (960, 1, bytes([0xB0, 64, 0])),                          # Pedal up at beat 2.0 (1.5s)
        ]
        mid_path = os.path.join(self.temp_dir, "hymn_pedal_ramp.mid")
        header = struct.pack(">4sIHHh", b"MThd", 6, 0, 1, 480)
        with open(mid_path, "wb") as f:
            f.write(header + _encode_track_events(events))

        # Run the guide midi / palette.py:play_performance recipe with pedal=True vs pedal=False
        for pedal_flag in (True, False):
            self.session.backend.reset()
            self.session.clock.reset()
            use_bpm(60)
            m = read_midi(mid_path, pedal=pedal_flag)
            t = 0.0
            for n in sorted(m.notes, key=lambda n: (n.start_time, n.note)):
                sleep(n.start_time - t)
                t = n.start_time
                sample_instrument(
                    inst_dir,
                    n.note,
                    velocity=n.velocity,
                    amp=0.5 * n.velocity / 127.0,
                    sustain=n.duration,
                    release=0.1,
                    loop=False,
                )
            sleep(max(0.0, m.duration_seconds - t))
            arr = self._pcm_to_mono_float(self.session.backend.render_pcm(to_seconds=1.7))
            # Check window 0.6s..1.3s (during the 60 BPM second beat while pedal is held)
            ext_rms = float(np.sqrt(np.mean(arr[int(0.6 * sr) : int(1.3 * sr)] ** 2)))
            if pedal_flag:
                self.assertGreater(ext_rms, 0.03)
            else:
                self.assertLess(ext_rms, 1e-4)


class TestPriority31HumanizeCentsExport(unittest.TestCase):
    """Priority 3.1: Exclude groove(humanize_cents=...) drift from SMF pitch-bend export."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.session = Session()
        self.prev = set_session(self.session)

    def tearDown(self):
        set_session(self.prev)
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_12tet_stems_under_groove_humanize_cents_export_one_channel_per_stem_without_bends(self):
        import math
        import wave
        from monochord.dsl.api import (
            fx,
            groove,
            in_thread,
            sample,
            sample_instrument,
            tempo_map,
        )
        from monochord import bus

        inst_dir = os.path.join(self.temp_dir, "piano_samples")
        os.makedirs(inst_dir, exist_ok=True)
        c4_wav = os.path.join(inst_dir, "C4.wav")
        sr = 44100
        n_frames = int(sr * 0.3)
        samples = [int(16000 * math.sin(2.0 * math.pi * 261.63 * i / sr)) for i in range(n_frames)]
        with wave.open(c4_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack(f"<{n_frames}h", *samples))

        mid_path = os.path.join(self.temp_dir, "humanized_12tet.mid")
        with run_track(output_wav=None, midi=mid_path, play_after=False) as sess:
            use_bpm(120)

            @in_thread(name="bass")
            def bass():
                # 1) At piece start
                with groove(humanize_cents=4.0, humanize_amp=0.05, jitter=0.01):
                    for n in ("C2", "G2", "A2", "F2"):
                        play(n, synth="saw", sustain=0.5, release=0.1)
                        sleep(0.5)
                # 2) Inside a mid-piece tempo_map
                with tempo_map([(0, 120), (2, 90)], curve="linear"):
                    with groove(humanize_cents=4.0):
                        for n in ("C2", "E2", "G2", "C3"):
                            play(n, synth="saw", sustain=0.5, release=0.1)
                            sleep(0.5)
                # 3) Inside bus(fx=...)
                with bus("bass_bus", fx=[fx("lpf", cutoff=800)]):
                    with groove(humanize_cents=4.0):
                        for n in ("D2", "A2", "G2", "C2"):
                            play(n, synth="saw", sustain=0.5, release=0.1)
                            sleep(0.5)

            @in_thread(name="chords")
            def chords():
                with groove(humanize_cents=4.0):
                    play(["C4", "E4", "G4"], synth="sine", sustain=1.5, release=0.2)
                    sleep(2.0)
                with tempo_map([(0, 120), (2, 90)], curve="linear"):
                    with groove(humanize_cents=4.0):
                        play(["F4", "A4", "C5"], synth="sine", sustain=1.5, release=0.2)
                        sleep(2.0)
                with bus("chord_bus", fx=[fx("reverb", mix=0.2)]):
                    with groove(humanize_cents=4.0):
                        play(["G4", "B4", "D5"], synth="sine", sustain=1.5, release=0.2)
                        sleep(2.0)

            @in_thread(name="keys")
            def keys():
                with groove(humanize_cents=4.0):
                    for n in ("C4", "D4", "E4", "G4"):
                        sample_instrument(inst_dir, n, sustain=0.5, release=0.1, loop=False)
                        sleep(0.5)

            @in_thread(name="drums")
            def drums():
                with groove(humanize_cents=4.0):
                    for _ in range(4):
                        sample("kick")
                        sleep(0.5)
                        sample("snare")
                        sleep(0.5)

        # Verify audio events DO still have non-zero humanize_cents applied to e.freq
        self.assertTrue(any(abs(e.humanize_cents) > 0.0 for e in sess.backend.events))
        self.assertTrue(any(abs(e.freq - e.nominal_freq) > 1e-4 for e in sess.backend.events))

        # No microtonal info message should be emitted for pure 12-TET under groove(humanize_cents=...)
        self.assertFalse(
            any("microtonal" in msg for msg in sess.info),
            f"Unexpected microtonal info on 12-TET piece: {sess.info}",
        )

        mf = read_midi(mid_path)
        self.assertEqual([t.name for t in mf.tracks], ["Conductor", "bass", "chords", "drums", "keys"])

        # Zero pitch_bend events across the entire SMF
        pitch_bends = [
            ev
            for trk in mf.tracks
            for ev in trk.events
            if ev.get("type") == "pitch_bend"
        ]
        self.assertEqual(pitch_bends, [])

        # Every note has pitch_bend_cents == 0.0 and each melodic stem stays on a single channel
        bass_trk = mf.get_track("bass")
        chords_trk = mf.get_track("chords")
        keys_trk = mf.get_track("keys")
        drums_trk = mf.get_track("drums")

        self.assertEqual({n.channel for n in bass_trk.notes}, {0})
        self.assertEqual({n.channel for n in chords_trk.notes}, {1})
        self.assertEqual({n.channel for n in drums_trk.notes}, {9})
        self.assertEqual({n.channel for n in keys_trk.notes}, {2})
        for n in mf.notes:
            self.assertEqual(n.pitch_bend_cents, 0.0)

    def test_intentional_microtonal_pitches_preserved_under_groove_humanize_cents(self):
        import math
        import wave
        from monochord.core.notes import midi_to_hz, register_scale
        from monochord.dsl.api import (
            fx,
            groove,
            play_hz,
            sample_instrument,
            scale,
            tempo_map,
        )
        from monochord import bus

        register_scale("test_quarter_p31", [0, 1.5, 4, 7, 10.5])

        inst_dir = os.path.join(self.temp_dir, "oud_samples")
        os.makedirs(inst_dir, exist_ok=True)
        c4_wav = os.path.join(inst_dir, "C4.wav")
        sr = 44100
        n_frames = int(sr * 0.3)
        samples = [int(16000 * math.sin(2.0 * math.pi * 261.63 * i / sr)) for i in range(n_frames)]
        with wave.open(c4_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack(f"<{n_frames}h", *samples))

        mid_path = os.path.join(self.temp_dir, "intentional_micro.mid")
        hz_plus_50c = midi_to_hz(69.5)  # ~452.893 Hz (+50 cents above A4=69)

        with run_track(output_wav=None, midi=mid_path, play_after=False) as sess:
            use_bpm(120)
            # 1) At piece start: fractional MIDI play(60.5) and detune_cents=50
            with groove(humanize_cents=4.0):
                play(60.5, sustain=0.5, release=0.0)
                sleep(0.5)
                play("C4", detune_cents=50.0, sustain=0.5, release=0.0)
                sleep(0.5)

            # 2) Inside mid-piece tempo_map: play_hz(452.893) and built-in microtonal scale("C4", "rast")
            with tempo_map([(0, 120), (2, 90)], curve="linear"):
                with groove(humanize_cents=4.0):
                    play_hz(hz_plus_50c, sustain=0.5, release=0.0)
                    sleep(0.5)
                    rast_notes = scale("C4", "rast")  # index 2 is 63.5 (Eb4 - 50 cents)
                    play(rast_notes[2], sustain=0.5, release=0.0)
                    sleep(0.5)

            # 3) Inside bus(fx=...): custom register_scale() microtonal pitch, sample_instrument, and 2-semitone glide
            with bus("micro_bus", fx=[fx("reverb", mix=0.15)]):
                with groove(humanize_cents=10.0):
                    custom_sc = scale("C4", "test_quarter_p31")  # index 1 is 61.5 (+50c from C#4 / -50c from D4)
                    play(custom_sc[1], sustain=0.5, release=0.0)
                    sleep(0.5)
                    sample_instrument(inst_dir, "C4", detune_cents=50.0, sustain=0.5, release=0.0, loop=False)
                    sleep(0.5)
                    play("A4", target_note="B4", slide_dur=1.0, sustain=1.0, release=0.0)
                    sleep(1.0)
                    play([(0, "C4"), (1, "D4")], sustain=1.0, release=0.0)
                    sleep(1.0)
                    sample_instrument(inst_dir, [(0, "C4"), (1, "D4")], sustain=1.0, release=0.0, loop=False)
                    sleep(1.0)

        self.assertIn(
            "MIDI export: 6 microtonal notes exported with pitch bend (up to 50 cents)",
            sess.info,
        )
        self.assertIn(
            "MIDI export: 3 pitch glides exported as pitch-bend ramps",
            sess.info,
        )

        mf = read_midi(mid_path)
        self.assertEqual(len(mf.notes), 9)
        # First 6 notes all have exact intentional 50-cent magnitude pitch bends, uncorrupted by humanize_cents
        for idx in range(6):
            self.assertAlmostEqual(
                abs(mf.notes[idx].pitch_bend_cents),
                50.0,
                delta=0.05,
                msg=f"Note {idx} pitch_bend_cents={mf.notes[idx].pitch_bend_cents} was shifted by humanize_cents",
            )
        # Notes 6, 7, 8 are +200-cent glides (target_note, play breakpoint env, sample_instrument breakpoint env)
        expected_glide_roots = [69, 60, 60]
        for glide_idx, exp_root in zip((6, 7, 8), expected_glide_roots):
            glide_note = mf.notes[glide_idx]
            self.assertEqual(glide_note.note, exp_root)
            self.assertAlmostEqual(glide_note.pitch_bend_cents, 0.0, delta=0.05)
            self.assertGreaterEqual(len(glide_note.pitch_bend_env), 5)
            self.assertAlmostEqual(glide_note.pitch_bend_env[0][1], 0.0, delta=0.1)
            self.assertAlmostEqual(glide_note.pitch_bend_env[-1][1], 200.0, delta=0.15)


class TestPriority32MidiChannelPreservation(unittest.TestCase):
    """Priority 3.2: Preserve explicit channels on 12-TET tracks/notes in write_midi."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.session = Session()
        self.prev = set_session(self.session)

    def tearDown(self):
        set_session(self.prev)
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_mixed_multitrack_write_midi_preserves_explicit_12tet_and_drum_channels(self):
        mid_path = os.path.join(self.temp_dir, "mixed_channels.mid")

        # Track 0: microtonal notes (10 simultaneous microtonal voices at beat 0 + note at beat 1)
        # Without channel reservation, rotating 10 voices from channel 0 would overwrite channel 5.
        t0_notes = [
            MidiNote(
                note=48 + i,
                start_beat=0.0,
                duration_beats=2.0,
                velocity=95,
                channel=0,
                pitch_bend_cents=float(10 + i * 7),
            )
            for i in range(10)
        ]
        t0_notes.append(
            MidiNote(note=36.5, start_beat=1.0, duration_beats=1.0, velocity=100, channel=0)
        )
        t0 = MidiTrack(index=0, name="micro", notes=t0_notes)

        # Track 1: pure 12-TET track with explicit channel=5
        t1 = MidiTrack(
            index=1,
            name="keys_12tet",
            notes=[
                MidiNote(note=60, start_beat=0.0, duration_beats=1.0, velocity=100, channel=5),
                MidiNote(note=64, start_beat=1.0, duration_beats=1.0, velocity=100, channel=5),
                MidiNote(note=67, start_beat=2.0, duration_beats=1.0, velocity=100, channel=5),
            ],
        )

        # Track 2: drums on channel=9
        t2 = MidiTrack(
            index=2,
            name="drums",
            notes=[
                MidiNote(note=36, start_beat=0.0, duration_beats=0.5, velocity=110, channel=9),
                MidiNote(note=38, start_beat=1.0, duration_beats=0.5, velocity=110, channel=9),
            ],
        )

        write_midi([t0, t1, t2], mid_path, bpm=120)
        mf = read_midi(mid_path)

        micro_trk = mf.get_track("micro")
        keys_trk = mf.get_track("keys_12tet")
        drums_trk = mf.get_track("drums")

        # Track 1 stays on channel=5 with 0 pitch bend
        self.assertEqual([n.channel for n in keys_trk.notes], [5, 5, 5])
        for n in keys_trk.notes:
            self.assertAlmostEqual(n.pitch_bend_cents, 0.0, places=3)

        # Track 2 stays on channel=9
        self.assertEqual([n.channel for n in drums_trk.notes], [9, 9])

        # Track 0 microtonal notes rotate across free channels without ever using channel 5 or 9
        micro_channels = {n.channel for n in micro_trk.notes}
        self.assertNotIn(5, micro_channels)
        self.assertNotIn(9, micro_channels)
        self.assertEqual(len(micro_trk.notes), 11)
        by_note_b0 = {n.note: n for n in micro_trk.notes if n.start_beat == 0.0}
        for i in range(10):
            self.assertAlmostEqual(by_note_b0[48 + i].pitch_bend_cents, float(10 + i * 7), delta=0.05)
        b1_note = [n for n in micro_trk.notes if n.start_beat == 1.0][0]
        self.assertAlmostEqual(b1_note.pitch, 36.5, delta=0.001)

        # Zero pitch_bend events on channel 5 anywhere in the file
        ch5_bends = [
            ev
            for trk in mf.tracks
            for ev in trk.events
            if ev.get("type") == "pitch_bend" and ev.get("channel") == 5
        ]
        self.assertEqual(ch5_bends, [])

    def test_multithread_run_track_midi_preserves_pure_12tet_stem_channels(self):
        from monochord.dsl.api import fx, in_thread, sample, tempo_map
        from monochord import bus

        mid_path = os.path.join(self.temp_dir, "stems_micro_12tet.mid")
        with run_track(output_wav=None, midi=mid_path, play_after=False):
            use_bpm(120)

            @in_thread(name="arp_micro")
            def arp_micro():
                # 1) At piece start: microtonal dyads
                play([60.5, 64.25, 67.75], synth="sine", sustain=1.0, release=0.0)
                sleep(1.0)
                # 2) Inside mid-piece tempo_map
                with tempo_map([(0, 120), (2, 90)], curve="linear"):
                    play([62.5, 65.3, 69.7], synth="sine", sustain=1.0, release=0.0)
                    sleep(1.0)
                # 3) Inside bus(fx=...)
                with bus("micro_bus", fx=[fx("reverb", mix=0.15)]):
                    play([60.25, 63.75, 70.5], synth="sine", sustain=1.0, release=0.0)
                    sleep(1.0)

            @in_thread(name="bass")
            def bass():
                for n in ("C2", "G2", "F2"):
                    play(n, synth="saw", sustain=0.8, release=0.1)
                    sleep(1.0)

            @in_thread(name="chords")
            def chords():
                play(["C4", "E4", "G4"], synth="sine", sustain=2.5, release=0.2)
                sleep(3.0)

            @in_thread(name="drums")
            def drums():
                for _ in range(3):
                    sample("kick")
                    sleep(1.0)

        mf = read_midi(mid_path)
        micro_trk = mf.get_track("arp_micro")
        bass_trk = mf.get_track("bass")
        chords_trk = mf.get_track("chords")
        drums_trk = mf.get_track("drums")

        bass_chs = {n.channel for n in bass_trk.notes}
        chords_chs = {n.channel for n in chords_trk.notes}
        drums_chs = {n.channel for n in drums_trk.notes}
        micro_chs = {n.channel for n in micro_trk.notes}

        # Pure 12-TET stems each keep a single dedicated channel
        self.assertEqual(len(bass_chs), 1)
        self.assertEqual(len(chords_chs), 1)
        self.assertEqual(drums_chs, {9})
        self.assertTrue(bass_chs.isdisjoint(chords_chs))
        self.assertTrue(micro_chs.isdisjoint(bass_chs | chords_chs | drums_chs))

        for n in bass_trk.notes + chords_trk.notes:
            self.assertAlmostEqual(n.pitch_bend_cents, 0.0, places=3)

        # No pitch-bend events emitted on the pure 12-TET stem channels
        tet_stem_chs = bass_chs | chords_chs
        tet_bends = [
            ev
            for trk in mf.tracks
            for ev in trk.events
            if ev.get("type") == "pitch_bend" and ev.get("channel") in tet_stem_chs
        ]
        self.assertEqual(tet_bends, [])

    def test_explicit_channel_12tet_note_stays_on_channel_when_free(self):
        # 1) Format 0 single-track with microtonal notes on channel 0 and 12-TET notes on explicit channel=5
        mid_f0 = os.path.join(self.temp_dir, "single_track_ch5.mid")
        notes_f0 = [
            MidiNote(note=60, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=50.0, channel=0),
            MidiNote(note=63, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=-35.0, channel=0),
            MidiNote(note=48, start_beat=0.0, duration_beats=2.0, pitch_bend_cents=0.0, channel=5),
            MidiNote(note=55, start_beat=2.0, duration_beats=1.0, pitch_bend_cents=0.0, channel=5),
        ]
        write_midi(notes_f0, mid_f0, format=0)
        mf0 = read_midi(mid_f0)
        by_note0 = {n.note: n for n in mf0.notes}
        self.assertEqual(by_note0[48].channel, 5)
        self.assertEqual(by_note0[55].channel, 5)
        self.assertAlmostEqual(by_note0[48].pitch_bend_cents, 0.0, places=3)
        self.assertAlmostEqual(by_note0[55].pitch_bend_cents, 0.0, places=3)
        self.assertNotIn(5, {by_note0[60].channel, by_note0[63].channel})

        # 2) Same track where channel=5 has a microtonal note at beat 0..1, a concurrent 12-TET note at beat 0.25..0.75,
        #    and a 12-TET note at beat 1.5..2.5 when channel=5 is free again.
        mid_shared = os.path.join(self.temp_dir, "shared_ch5.mid")
        notes_shared = [
            MidiNote(note=60, start_beat=0.0, duration_beats=1.0, pitch_bend_cents=50.0, channel=5),
            MidiNote(note=64, start_beat=0.25, duration_beats=0.5, pitch_bend_cents=0.0, channel=5),
            MidiNote(note=67, start_beat=1.5, duration_beats=1.0, pitch_bend_cents=0.0, channel=5),
        ]
        write_midi(notes_shared, mid_shared, format=0)
        mf_shared = read_midi(mid_shared)
        by_note_sh = {n.note: n for n in mf_shared.notes}
        # Note 60 at beat 0..1 is on channel 5 with +50 cents
        self.assertEqual(by_note_sh[60].channel, 5)
        self.assertAlmostEqual(by_note_sh[60].pitch_bend_cents, 50.0, delta=0.05)
        # Concurrent 12-TET note 64 at beat 0.25 rotates to a free channel so it stays at 0 cents
        self.assertNotEqual(by_note_sh[64].channel, 5)
        self.assertAlmostEqual(by_note_sh[64].pitch_bend_cents, 0.0, delta=0.05)
        # Later 12-TET note 67 at beat 1.5 (when channel 5 is free) stays on channel 5 at 0 cents
        self.assertEqual(by_note_sh[67].channel, 5)
        self.assertAlmostEqual(by_note_sh[67].pitch_bend_cents, 0.0, delta=0.05)


class TestPriority33MicrotonalOverflowVisibility(unittest.TestCase):
    """Priority 3.3: Loud visibility and best-fit quantization when simultaneous microtonal bends exceed free MIDI channels."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.session = Session()
        self.prev = set_session(self.session)

    def tearDown(self):
        set_session(self.prev)
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_20_voice_microtonal_chord_overflow_quantizes_to_best_fit_and_warns(self):
        # 1) 20 simultaneous microtonal voices with 20 distinct bends (+4, +8, ..., +80 cents)
        mid_20 = os.path.join(self.temp_dir, "chord_20.mid")
        notes_20 = [
            MidiNote(
                note=36 + i * 2,
                start_beat=0.0,
                duration_beats=1.0,
                pitch_bend_cents=float((i + 1) * 4),
            )
            for i in range(20)
        ]
        self.session.warnings.clear()
        write_midi(notes_20, mid_20, format=0)

        expected_warn = (
            "MIDI export: 5 simultaneous microtonal notes exceeded the 15 free MIDI channels "
            "and were quantized to nearest available channel bend (max pitch error 20.0 cents)"
        )
        self.assertIn(expected_warn, self.session.warnings)

        mf_20 = read_midi(mid_20)
        self.assertEqual(len(mf_20.notes), 20)
        by_note = {n.note: n for n in mf_20.notes}

        # First 15 voices (i=0..14, +4..+60 cents) get exact bends on the 15 channels
        for i in range(15):
            n_num = 36 + i * 2
            self.assertAlmostEqual(by_note[n_num].pitch_bend_cents, float((i + 1) * 4), delta=0.05)

        # Remaining 5 voices (i=15..19, +64..+80 cents) use the best-fit channel (+60 cents)
        # instead of channel 0 (+4 cents), keeping error <= 20 cents
        for i in range(15, 20):
            n_num = 36 + i * 2
            target_pitch = n_num + ((i + 1) * 4) / 100.0
            actual_pitch = by_note[n_num].pitch
            self.assertAlmostEqual(by_note[n_num].pitch_bend_cents, 60.0, delta=0.05)
            self.assertLessEqual(abs(actual_pitch - target_pitch) * 100.0, 20.05)

        # 2) Semitone-shift best-fit quantization when opposite-sign bend is closer via note+1
        mid_shift = os.path.join(self.temp_dir, "chord_shift.mid")
        notes_shift = [
            MidiNote(
                note=36 + i,
                start_beat=0.0,
                duration_beats=1.0,
                pitch_bend_cents=float(-45 + i * 3),  # -45, -42, ..., -3 cents
            )
            for i in range(15)
        ]
        # 16th voice at 60 + 48 cents = 60.48:
        # On the -45 cent channel with base_note shifted to 61, pitch is 61 - 0.45 = 60.55 (7.0 cents error)
        notes_shift.append(
            MidiNote(note=60, start_beat=0.0, duration_beats=1.0, pitch_bend_cents=48.0)
        )
        self.session.warnings.clear()
        write_midi(notes_shift, mid_shift, format=0)

        self.assertIn(
            "MIDI export: 1 simultaneous microtonal note exceeded the 15 free MIDI channels "
            "and was quantized to nearest available channel bend (max pitch error 7.0 cents)",
            self.session.warnings,
        )
        mf_shift = read_midi(mid_shift)
        overflow_note = [n for n in mf_shift.notes if n.note >= 60][0]
        self.assertEqual(overflow_note.note, 61)
        self.assertAlmostEqual(overflow_note.pitch_bend_cents, -45.0, delta=0.05)
        self.assertAlmostEqual(overflow_note.pitch, 60.55, delta=0.001)

        # 3) Mixed multi-track export where Track 1 reserves channel=5 (12-TET) and Track 2 uses channel=9 (drums),
        #    leaving 14 free channels for Track 0's 16-voice microtonal chord
        mid_mixed = os.path.join(self.temp_dir, "mixed_overflow.mid")
        t0 = MidiTrack(
            index=0,
            name="micro_16",
            notes=[
                MidiNote(
                    note=36 + i * 2,
                    start_beat=0.0,
                    duration_beats=1.0,
                    pitch_bend_cents=float((i + 1) * 3),  # +3, +6, ..., +48 cents
                    channel=0,
                )
                for i in range(16)
            ],
        )
        t1 = MidiTrack(
            index=1,
            name="keys_ch5",
            notes=[MidiNote(note=60, start_beat=0.0, duration_beats=1.0, channel=5)],
        )
        t2 = MidiTrack(
            index=2,
            name="drums_ch9",
            notes=[MidiNote(note=36, start_beat=0.0, duration_beats=0.5, channel=9)],
        )
        self.session.warnings.clear()
        write_midi([t0, t1, t2], mid_mixed, bpm=120)

        self.assertIn(
            "MIDI export: 2 simultaneous microtonal notes exceeded the 14 free MIDI channels "
            "and were quantized to nearest available channel bend (max pitch error 6.0 cents)",
            self.session.warnings,
        )
        mf_mixed = read_midi(mid_mixed)
        self.assertEqual([n.channel for n in mf_mixed.get_track("keys_ch5").notes], [5])
        self.assertEqual([n.channel for n in mf_mixed.get_track("drums_ch9").notes], [9])
        micro_chs = {n.channel for n in mf_mixed.get_track("micro_16").notes}
        self.assertNotIn(5, micro_chs)
        self.assertNotIn(9, micro_chs)

    def test_20_voice_microtonal_chord_in_run_track_check_and_render(self):
        from monochord.check import check_script
        from monochord.render import render_script

        script_path = os.path.join(self.temp_dir, "overflow_song.py")
        wav_path = os.path.join(self.temp_dir, "render", "overflow_song.wav")
        mid_path = os.path.join(self.temp_dir, "render", "overflow_song.mid")

        # 20-voice microtonal chord tested at piece start, inside mid-piece tempo_map, and inside bus(fx=...)
        with open(script_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                f"with run_track({wav_path!r}, midi={mid_path!r}, play_after=False):\n"
                "    use_bpm(120)\n"
                "    chord_20 = [36 + i * 2 + ((i + 1) * 0.02) for i in range(20)]\n"
                "    # 1) At piece start (beat 0..1)\n"
                "    play(chord_20, synth='sine', sustain=0.8, release=0.0, amp=0.03)\n"
                "    sleep(1.0)\n"
                "    # 2) Inside mid-piece tempo_map (beat 1..2)\n"
                "    with tempo_map([(0, 120), (1, 90)], curve='linear'):\n"
                "        play(chord_20, synth='sine', sustain=0.8, release=0.0, amp=0.03)\n"
                "        sleep(1.0)\n"
                "    # 3) Inside bus(fx=...) (beat 2..3)\n"
                "    with bus('micro_bus', fx=[fx('lpf', cutoff=2000)]):\n"
                "        play(chord_20, synth='sine', sustain=0.8, release=0.0, amp=0.03)\n"
                "        sleep(1.0)\n"
            )

        expected_fragment = (
            "MIDI export: 15 simultaneous microtonal notes exceeded the 15 free MIDI channels "
            "and were quantized to nearest available channel bend (max pitch error 10.0 cents)"
        )

        chk = check_script(script_path)
        self.assertTrue(chk["ok"], chk)
        self.assertTrue(
            any(expected_fragment in w for w in chk["warnings"]),
            f"Expected overflow warning in check warnings: {chk['warnings']}",
        )
        self.assertFalse(os.path.exists(mid_path))
        self.assertFalse(os.path.exists(wav_path))

        rnd = render_script(script_path, output=wav_path, lufs=False, no_backup=True)
        self.assertTrue(rnd["ok"], rnd)
        self.assertTrue(
            any(expected_fragment in w for w in rnd["warnings"]),
            f"Expected overflow warning in render warnings: {rnd['warnings']}",
        )
        self.assertTrue(os.path.isfile(mid_path))

    def test_microtonal_sub_2_semitone_glide_reanchors_and_singular_messages(self):
        from monochord.check import check_script

        # 1. Single microtonal <2-semitone glide (61.26 -> 63.14 = 1.88 semitones) re-anchors to MIDI 62
        #    instead of flattening, and emits singular "1 microtonal note"
        glide_script = os.path.join(self.temp_dir, "glide_reanchor.py")
        glide_mid = os.path.join(self.temp_dir, "glide_reanchor.mid")
        with open(glide_script, "w") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track(None, midi={glide_mid!r}, play_after=False):\n"
                "    use_bpm(120)\n"
                "    play([(0, 61.26), (1.0, 63.14)], synth='sine', sustain=1.0, release=0.05, amp=0.3)\n"
                "    sleep(1.0)\n"
            )
        with run_track(output_wav=None, midi=glide_mid, play_after=False) as sess:
            use_bpm(120)
            play([(0, 61.26), (1.0, 63.14)], synth="sine", sustain=1.0, release=0.05, amp=0.3)
            sleep(1.0)
        self.assertIn(
            "MIDI export: 1 microtonal note exported with pitch bend (up to 26 cents)",
            sess.info,
        )
        self.assertTrue(
            any("1 pitch glide exported as pitch-bend ramp" in msg for msg in sess.info),
            sess.info,
        )
        self.assertFalse(any("flattened" in msg for msg in sess.info), sess.info)
        mf = read_midi(glide_mid)
        self.assertEqual(len(mf.notes), 1)
        self.assertEqual(mf.notes[0].note, 62)
        self.assertTrue(len(mf.notes[0].pitch_bend_env) >= 2)

        # 2. 16 simultaneous distinct microtonal bends -> 1 overflow note -> singular "1 simultaneous microtonal note ... was quantized"
        ovf1_script = os.path.join(self.temp_dir, "ovf1.py")
        ovf1_mid = os.path.join(self.temp_dir, "render", "ovf1.mid")
        with open(ovf1_script, "w") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track('render/ovf1.wav', midi={ovf1_mid!r}, play_after=False):\n"
                "    use_bpm(120)\n"
                "    play([40 + i * 2 + ((i + 1) * 0.03) for i in range(16)], synth='sine', sustain=0.5, release=0.0, amp=0.03)\n"
                "    sleep(0.5)\n"
            )
        chk1 = check_script(ovf1_script)
        self.assertTrue(
            any("1 simultaneous microtonal note exceeded the 15 free MIDI channels and was quantized" in w for w in chk1["warnings"]),
            chk1["warnings"],
        )

    def test_reanchored_12tet_glides_not_counted_as_microtonal_and_flattened_threshold(self):
        import math
        import wave
        from monochord.check import check_script
        from monochord.dsl.api import sample_instrument

        # 1. Pure 12-TET notes with 3- and 4-semitone glides re-anchor without incrementing microtonal_count
        mid_12tet = os.path.join(self.temp_dir, "reanchor_12tet.mid")
        with run_track(output_wav=None, midi=mid_12tet, play_after=False) as sess:
            use_bpm(120)
            play("D3", synth="sine", slide=-3, slide_dur=0.2, sustain=0.4, release=0.1, amp=0.3)
            sleep(0.6)
            play("D3", synth="sine", slide=4, slide_dur=0.2, sustain=0.4, release=0.1, amp=0.3)
            sleep(0.6)

        self.assertFalse(any("microtonal" in msg for msg in sess.info), sess.info)
        self.assertFalse(any("flattened" in msg for msg in sess.info), sess.info)
        self.assertIn(
            "MIDI export: 2 pitch glides exported as pitch-bend ramps",
            sess.info,
        )
        mf = read_midi(mid_12tet)
        self.assertEqual(len(mf.notes), 2)
        # D3 (50) -> B2 (47): midpoint 48.5 -> round to 48, bend +200 -> -100
        self.assertEqual(mf.notes[0].note, 48)
        self.assertAlmostEqual(mf.notes[0].pitch_bend_cents, 200.0, delta=0.2)
        self.assertAlmostEqual(mf.notes[0].pitch_bend_env[0][1], 200.0, delta=0.2)
        self.assertAlmostEqual(mf.notes[0].pitch_bend_env[-1][1], -100.0, delta=0.2)
        # D3 (50) -> F#3 (54): midpoint 52, bend -200 -> +200
        self.assertEqual(mf.notes[1].note, 52)
        self.assertAlmostEqual(mf.notes[1].pitch_bend_cents, -200.0, delta=0.2)
        self.assertAlmostEqual(mf.notes[1].pitch_bend_env[0][1], -200.0, delta=0.2)
        self.assertAlmostEqual(mf.notes[1].pitch_bend_env[-1][1], 200.0, delta=0.2)

        # Verify check_script parity on the exact repro (slide=-3 and slide=-5)
        os.makedirs(os.path.join(self.temp_dir, "render"), exist_ok=True)
        script_3 = os.path.join(self.temp_dir, "repro_3.py")
        with open(script_3, "w") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('render/t3.wav', play_after=False, midi='render/t3.mid'):\n"
                "    use_bpm(120)\n"
                "    play('D3', synth='sine', slide=-3, slide_dur=0.1, release=0.2, amp=0.3)\n"
                "    sleep(0.5)\n"
            )
        script_5 = os.path.join(self.temp_dir, "repro_5.py")
        with open(script_5, "w") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('render/t5.wav', play_after=False, midi='render/t5.mid'):\n"
                "    use_bpm(120)\n"
                "    play('D3', synth='sine', slide=-5, slide_dur=0.1, release=0.2, amp=0.3)\n"
                "    sleep(0.5)\n"
            )
        old_cwd = os.getcwd()
        os.chdir(self.temp_dir)
        try:
            chk3 = check_script(script_3)
            chk5 = check_script(script_5)
        finally:
            os.chdir(old_cwd)
        self.assertFalse(any("microtonal" in m for m in chk3["info"]), chk3["info"])
        self.assertIn("MIDI export: 1 pitch glide exported as pitch-bend ramp", chk3["info"])
        self.assertFalse(any("microtonal" in m for m in chk5["info"]), chk5["info"])
        self.assertIn(
            "MIDI export: 1 pitch glide (exceeds ±2-semitone bend window, 4-semitone max span) flattened to initial pitch",
            chk5["info"],
        )

        # 2. 12-TET samples with 3- and 4-semitone glides re-anchor without incrementing microtonal_count
        inst_dir = os.path.join(self.temp_dir, "reanchor_samples")
        os.makedirs(inst_dir, exist_ok=True)
        d3_wav = os.path.join(inst_dir, "D3.wav")
        sr = 44100
        n_frames = int(sr * 0.4)
        samples = [int(16000 * math.sin(2.0 * math.pi * 146.83 * i / sr)) for i in range(n_frames)]
        with wave.open(d3_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack(f"<{n_frames}h", *samples))

        mid_sample_12tet = os.path.join(self.temp_dir, "reanchor_sample_12tet.mid")
        with run_track(output_wav=None, midi=mid_sample_12tet, play_after=False) as sess_s:
            use_bpm(120)
            sample_instrument(inst_dir, note=[(0, "D3"), (1, "B2")], sustain=1.0, release=0.0)
            sleep(1.5)
            sample_instrument(inst_dir, note=[(0, "D3"), (1, "F#3")], sustain=1.0, release=0.0)
            sleep(1.5)

        self.assertFalse(any("microtonal" in msg for msg in sess_s.info), sess_s.info)
        self.assertFalse(any("flattened" in msg for msg in sess_s.info), sess_s.info)
        self.assertIn(
            "MIDI export: 2 pitch glides exported as pitch-bend ramps",
            sess_s.info,
        )
        mf_s = read_midi(mid_sample_12tet)
        self.assertEqual(len(mf_s.notes), 2)
        self.assertEqual(mf_s.notes[0].note, 48)
        self.assertAlmostEqual(mf_s.notes[0].pitch_bend_env[0][1], 200.0, delta=0.2)
        self.assertAlmostEqual(mf_s.notes[0].pitch_bend_env[-1][1], -100.0, delta=0.2)
        self.assertEqual(mf_s.notes[1].note, 52)
        self.assertAlmostEqual(mf_s.notes[1].pitch_bend_env[0][1], -200.0, delta=0.2)
        self.assertAlmostEqual(mf_s.notes[1].pitch_bend_env[-1][1], 200.0, delta=0.2)

        # 3. Genuinely microtonal notes and samples (static + 3-semitone re-anchored glides)
        #    report exact static microtonal count and true static max_bend_cents
        mid_micro = os.path.join(self.temp_dir, "reanchor_micro.mid")
        with run_track(output_wav=None, midi=mid_micro, play_after=False) as sess_m:
            use_bpm(120)
            # Static microtonal note (+25 cents)
            play(60.25, synth="sine", sustain=0.5, release=0.0, amp=0.3)
            sleep(0.6)
            # Microtonal note (+15 cents) with 3-semitone glide -> re-anchored to 62 (-185 -> +115 cents)
            play(60.15, target_note=63.15, slide_dur=0.5, synth="sine", sustain=0.5, release=0.0, amp=0.3)
            sleep(0.6)
            # Detuned note (+30 cents) with 3-semitone glide -> re-anchored to 62 (-170 -> +130 cents)
            play("C4", detune_cents=30, slide=3, slide_dur=0.5, synth="sine", sustain=0.5, release=0.0, amp=0.3)
            sleep(0.6)
            # 12-TET note with 4-semitone glide -> must NOT be counted as microtonal
            play("C4", slide=4, slide_dur=0.5, synth="sine", sustain=0.5, release=0.0, amp=0.3)
            sleep(0.6)
            # Microtonal sample (+20 cents) with 3-semitone glide -> re-anchored to 52 (-180 -> +120 cents)
            sample_instrument(inst_dir, note=[(0, 50.20), (0.5, 53.20)], sustain=0.5, release=0.0)
            sleep(0.6)

        self.assertIn(
            "MIDI export: 4 microtonal notes exported with pitch bend (up to 30 cents)",
            sess_m.info,
        )
        self.assertIn(
            "MIDI export: 4 pitch glides exported as pitch-bend ramps",
            sess_m.info,
        )
        mf_m = read_midi(mid_micro)
        self.assertEqual(len(mf_m.notes), 5)
        self.assertEqual(mf_m.notes[0].note, 60)
        self.assertAlmostEqual(mf_m.notes[0].pitch_bend_cents, 25.0, delta=0.2)
        self.assertEqual(mf_m.notes[1].note, 62)
        self.assertAlmostEqual(mf_m.notes[1].pitch_bend_cents, -185.0, delta=0.2)
        self.assertAlmostEqual(mf_m.notes[1].pitch_bend_env[-1][1], 115.0, delta=0.2)
        self.assertEqual(mf_m.notes[2].note, 62)
        self.assertAlmostEqual(mf_m.notes[2].pitch_bend_cents, -170.0, delta=0.2)
        self.assertAlmostEqual(mf_m.notes[2].pitch_bend_env[-1][1], 130.0, delta=0.2)
        self.assertEqual(mf_m.notes[3].note, 62)
        self.assertAlmostEqual(mf_m.notes[3].pitch_bend_cents, -200.0, delta=0.2)
        self.assertAlmostEqual(mf_m.notes[3].pitch_bend_env[-1][1], 200.0, delta=0.2)
        self.assertEqual(mf_m.notes[4].note, 52)
        self.assertAlmostEqual(mf_m.notes[4].pitch_bend_cents, -180.0, delta=0.2)
        self.assertAlmostEqual(mf_m.notes[4].pitch_bend_env[-1][1], 120.0, delta=0.2)

        # 4. Flattened >4-semitone glide retains initial pitch and emits accurate window message
        mid_flat = os.path.join(self.temp_dir, "flat_5.mid")
        with run_track(output_wav=None, midi=mid_flat, play_after=False) as sess_f:
            use_bpm(120)
            play("D3", synth="sine", slide=-5, slide_dur=0.2, sustain=0.5, release=0.0, amp=0.3)
            sleep(0.6)
        self.assertFalse(any("microtonal" in m for m in sess_f.info), sess_f.info)
        self.assertIn(
            "MIDI export: 1 pitch glide (exceeds ±2-semitone bend window, 4-semitone max span) flattened to initial pitch",
            sess_f.info,
        )
        mf_f = read_midi(mid_flat)
        self.assertEqual(len(mf_f.notes), 1)
        self.assertEqual(mf_f.notes[0].note, 50)
        self.assertEqual(mf_f.notes[0].pitch_bend_env, ())


class TestPlayMidiInMemoryReleaseAndReturn(unittest.TestCase):
    """Tests play_midi() in-memory active-clock timing, explicit post-gate release, and scheduled return list."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.session = Session()
        self.prev = set_session(self.session)

    def tearDown(self):
        set_session(self.prev)
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_in_memory_midinote_and_miditrack_follow_active_clock_in_three_places(self):
        from monochord.dsl.api import beat, tempo_map, use_tempo_map
        from monochord.dsl.fx import bus, fx
        from monochord.dsl.threads import in_thread

        # 1) At the start under use_bpm(90): 1 beat = 2/3 s.
        #    MidiNote(note="C4", start_beat=2.0, duration_beats=1.5) must end at beat 3.5 (not 2.625).
        self.session.backend.reset()
        self.session.clock.reset()
        use_bpm(90)
        n_mem = MidiNote(note="C4", start_beat=2.0, duration_beats=1.5)
        ret = play_midi(n_mem, synth="sine")
        self.assertAlmostEqual(beat(), 3.5, places=4)
        self.assertAlmostEqual(self.session.clock.logical_seconds, 3.5 * (60.0 / 90.0), places=4)
        ev0 = self.session.backend.events[0]
        self.assertAlmostEqual(ev0.start_time, 2.0 * (60.0 / 90.0), places=4)
        self.assertAlmostEqual(ev0.attack + ev0.decay + ev0.sustain + ev0.release, 1.5 * (60.0 / 90.0), places=4)
        self.assertEqual(len(ret), 1)
        self.assertAlmostEqual(ret[0].start_beat, 2.0, places=4)
        self.assertAlmostEqual(ret[0].duration_beats, 1.5, places=4)
        self.assertAlmostEqual(ret[0].start_time, 2.0 * (60.0 / 90.0), places=4)
        self.assertAlmostEqual(ret[0].duration, 1.5 * (60.0 / 90.0), places=4)

        # MidiTrack in-memory at beat 0 (start_beat=0.0, start_time=0.0, duration=0.0) under use_bpm(90)
        self.session.backend.reset()
        self.session.clock.reset()
        use_bpm(90)
        trk_mem = MidiTrack(
            name="melody",
            notes=[
                MidiNote(note="C4", start_beat=0.0, duration_beats=1.5),
                MidiNote(note="E4", start_beat=2.0, duration_beats=1.5),
            ],
        )
        play_midi(trk_mem, synth="sine")
        self.assertAlmostEqual(beat(), 3.5, places=4)
        self.assertAlmostEqual(self.session.backend.events[0].start_time, 0.0, places=4)
        self.assertAlmostEqual(self.session.backend.events[1].start_time, 2.0 * (60.0 / 90.0), places=4)
        ev_trk0 = self.session.backend.events[0]
        self.assertAlmostEqual(
            ev_trk0.attack + ev_trk0.decay + ev_trk0.sustain + ev_trk0.release,
            1.5 * (60.0 / 90.0),
            places=4,
        )

        # 2) Inside a tempo_map entered mid-piece:
        #    Beat 0..2 at 120 BPM (1.0s), then tempo_map([(0, 60), (4, 60)], curve="step") -> 1.0s/beat.
        self.session.backend.reset()
        self.session.clock.reset()
        use_bpm(120)
        sleep(2.0)  # beat 2.0, sec 1.0
        with tempo_map([(0, 60), (4, 60)], curve="step"):
            ret_tm = play_midi(
                MidiTrack(name="tm", notes=[MidiNote(note="G4", start_beat=1.0, duration_beats=1.5)]),
                synth="sine",
            )
            b_after_tm = beat()
            t_after_tm = self.session.clock.logical_seconds
        self.assertAlmostEqual(b_after_tm, 4.5, places=4)
        self.assertAlmostEqual(t_after_tm, 1.0 + 2.5, places=4)
        ev_tm = self.session.backend.events[0]
        self.assertAlmostEqual(ev_tm.start_time, 1.0 + 1.0, places=4)
        self.assertAlmostEqual(ev_tm.attack + ev_tm.decay + ev_tm.sustain + ev_tm.release, 1.5, places=4)
        self.assertAlmostEqual(ret_tm[0].start_beat, 3.0, places=4)
        self.assertAlmostEqual(ret_tm[0].duration_beats, 1.5, places=4)
        self.assertAlmostEqual(ret_tm[0].start_time, 2.0, places=4)
        self.assertAlmostEqual(ret_tm[0].duration, 1.5, places=4)

        # 3) Inside bus(fx=...) at 90 BPM:
        self.session.backend.reset()
        self.session.clock.reset()
        use_bpm(90)
        sleep(1.0)
        with bus("inmem_bus", fx=[fx("reverb", mix=0.2)]):
            ret_bus = play_midi(MidiNote(note="C4", start_beat=2.0, duration_beats=1.5), synth="sine")
        self.assertAlmostEqual(beat(), 4.5, places=4)
        ev_bus = self.session.backend.events[0]
        self.assertEqual(ev_bus.bus, "inmem_bus")
        self.assertAlmostEqual(ev_bus.start_time, 3.0 * (60.0 / 90.0), places=4)
        self.assertAlmostEqual(ret_bus[0].start_beat, 3.0, places=4)
        self.assertAlmostEqual(ret_bus[0].duration_beats, 1.5, places=4)

        # 4) Real MIDI file read with read_midi() (including note at beat 0, start_time=0.0, duration>0.0)
        #    MUST still honor timing="file" (file BPM 120, not session BPM 90).
        mid_real = os.path.join(self.temp_dir, "real_120.mid")
        write_midi([(0.0, 1.0, 60, 100), (2.0, 1.5, 64, 100)], mid_real, bpm=120.0)
        self.session.backend.reset()
        self.session.clock.reset()
        use_bpm(90)
        play_midi(mid_real, synth="sine")  # default timing="file": file ends at 3.5 * 0.5 = 1.75s -> 2.625 beats @ 90 BPM
        self.assertAlmostEqual(self.session.clock.logical_seconds, 1.75, places=3)
        self.assertAlmostEqual(beat(), 2.625, places=3)
        self.assertAlmostEqual(self.session.backend.events[0].start_time, 0.0, places=3)
        self.assertAlmostEqual(self.session.backend.events[1].start_time, 1.0, places=3)

        # 5) Empty in-memory MidiTrack with duration_beats=4.0 advances 4.0 beats at use_bpm(90)
        self.session.backend.reset()
        self.session.clock.reset()
        use_bpm(90)
        empty_ret = play_midi(MidiTrack(name="rest", notes=[], duration_beats=4.0), synth="sine")
        self.assertEqual(empty_ret, [])
        self.assertAlmostEqual(beat(), 4.0, places=4)
        self.assertAlmostEqual(self.session.clock.logical_seconds, 4.0 * (60.0 / 90.0), places=4)

        # 6) @in_thread retiming with in-memory MidiNote when conductor sets 90 BPM after thread body
        with run_track(output_wav=None, play_after=False) as sess_rt:
            @in_thread
            def part():
                play_midi(MidiNote(note="C4", start_beat=2.0, duration_beats=1.5), synth="sine")
            use_tempo_map([(0, 90), (8, 90)], curve="step")
        ev_rt = sess_rt.backend.events[0]
        self.assertAlmostEqual(ev_rt.start_time, 2.0 * (60.0 / 90.0), places=3)
        self.assertAlmostEqual(ev_rt.attack + ev_rt.decay + ev_rt.sustain + ev_rt.release, 1.5 * (60.0 / 90.0), places=3)

    def test_explicit_release_is_post_gate_and_preserves_cc64_midi_export(self):
        import numpy as np
        from monochord.dsl.api import tempo_map, use_tempo_map
        from monochord.dsl.fx import bus, fx
        from monochord.dsl.threads import in_thread

        # Build a CC64-pedalled MIDI file at 120 BPM (0.5s/beat, division=480):
        # C4 key-on at beat 0.0, key-off at beat 0.25, CC64=127 down at 0.0, CC64=0 up at beat 2.25 (1080 ticks).
        # CC64-extended gate duration = 2.25 beats (1.125s).
        events = [
            (0, 0, bytes([0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20])),  # 120 BPM
            (0, 1, bytes([0xB0, 64, 127])),                        # Pedal down at beat 0.0
            (0, 3, bytes([0x90, 60, 100])),                        # C4 On at beat 0.0
            (120, 1, bytes([0x80, 60, 0])),                        # C4 Off at beat 0.25 -> extended to 2.25
            (1080, 1, bytes([0xB0, 64, 0])),                       # Pedal up at beat 2.25
        ]
        in_mid = os.path.join(self.temp_dir, "cc64_225.mid")
        header = struct.pack(">4sIHHh", b"MThd", 6, 0, 1, 480)
        with open(in_mid, "wb") as f:
            f.write(header + _encode_track_events(events))

        self.assertAlmostEqual(read_midi(in_mid).notes[0].duration_beats, 2.25, places=3)

        # 1) At start: play_midi(..., release=2.2) inside run_track(midi=...) must NOT collapse 2.25b -> 0.05b!
        out_mid = os.path.join(self.temp_dir, "cc64_out.mid")
        with run_track(output_wav=None, midi=out_mid, play_after=False) as sess:
            use_bpm(120)
            play_midi(in_mid, synth="sine", amp=0.3, release=2.2)
            ev_start = sess.backend.events[0]
            # Gate (attack + decay + sustain) = 2.25 beats = 1.125s; post-gate release = 2.2 beats = 1.1s
            self.assertAlmostEqual(ev_start.attack + ev_start.decay + ev_start.sustain, 1.125, places=3)
            self.assertAlmostEqual(ev_start.release, 1.1, places=3)

            # 2) Inside a tempo_map entered mid-piece:
            #    Beat 2.25..4.50 at 120 BPM (note gate = 1.125s), then at beat 4.50 step to 60 BPM (1.0s/beat).
            #    Post-gate release=2.2 starts at gate end (60 BPM) -> 2.2s!
            with tempo_map([(0, 120), (2.25, 60)], curve="step"):
                play_midi(in_mid, synth="sine", amp=0.3, release=2.2, timing="beats")
            ev_tm = sess.backend.events[1]
            self.assertAlmostEqual(ev_tm.attack + ev_tm.decay + ev_tm.sustain, 1.125, places=3)
            self.assertAlmostEqual(ev_tm.release, 2.2, places=3)

            # 3) Inside bus(fx=...) at restored 120 BPM:
            with bus("pad_bus", fx=[fx("reverb", mix=0.2)]):
                play_midi(in_mid, synth="sine", amp=0.3, release=2.2)
            ev_bus = sess.backend.events[2]
            self.assertEqual(ev_bus.bus, "pad_bus")
            self.assertAlmostEqual(ev_bus.attack + ev_bus.decay + ev_bus.sustain, 1.125, places=3)
            self.assertAlmostEqual(ev_bus.release, 1.1, places=3)

            # Verify rendered audio is non-silent during sustain (0.8s..1.0s) AND during post-gate release (1.4s..1.8s)
            sr = 44100
            pcm = sess.backend.render_pcm(to_seconds=2.5)
            arr = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            mono = arr.reshape(-1, 2).mean(axis=1)
            rms_sus = float(np.sqrt(np.mean(mono[int(0.8 * sr) : int(1.0 * sr)] ** 2)))
            rms_rel = float(np.sqrt(np.mean(mono[int(1.4 * sr) : int(1.8 * sr)] ** 2)))
            self.assertGreater(rms_sus, 0.05)
            self.assertGreater(rms_rel, 0.01)

        # Verify MIDI export preserved the full 2.25-beat gate on all 3 notes (NOT collapsed to 0.05b)
        mf_out = read_midi(out_mid)
        self.assertEqual(len(mf_out.notes), 3)
        for n in mf_out.notes:
            self.assertAlmostEqual(n.duration_beats, 2.25, places=2)

        # 4) Verify @in_thread retiming preserves post-gate explicit release
        with run_track(output_wav=None, play_after=False) as sess_rt:
            @in_thread
            def part():
                play_midi(in_mid, synth="sine", release=2.2, timing="beats")
            use_tempo_map([(0, 60), (10, 60)], curve="step")
        ev_rt = sess_rt.backend.events[0]
        self.assertAlmostEqual(ev_rt.attack + ev_rt.decay + ev_rt.sustain, 2.25, places=3)
        self.assertAlmostEqual(ev_rt.release, 2.2, places=3)

    def test_play_midi_returns_scheduled_notes_and_widens_transpose_api(self):
        from monochord.api_spec import build_api_spec, format_api
        from monochord.dsl.api import tempo_map
        from monochord.dsl.fx import bus, fx

        # 1) Verify returned MidiNotes reflect base_beat, quantize, and int/float transpose without mutating input
        orig_notes = [
            MidiNote(note=60, start_beat=0.12, duration_beats=0.91, velocity=88, channel=2, track=1),
            MidiNote(
                note=64,
                start_beat=1.08,
                duration_beats=0.45,
                velocity=102,
                channel=2,
                track=1,
                pitch_bend_env=((0.0, 0.0), (0.45, 100.0)),
            ),
        ]
        self.session.backend.reset()
        self.session.clock.reset()
        use_bpm(120)  # 0.5s/beat
        sleep(4.0)    # base_beat = 4.0, base_start_time = 2.0s

        # Integer transpose (+12) + quantize (0.5) at base_beat = 4.0
        sched_int = play_midi(orig_notes, synth="sine", transpose=12, quantize=0.5, advance=False)
        self.assertEqual(len(sched_int), 2)
        self.assertIsNot(sched_int[0], orig_notes[0])
        self.assertEqual(sched_int[0].note, 72)
        self.assertEqual(sched_int[0].note_name, "C5")
        self.assertAlmostEqual(sched_int[0].pitch, 72.0, places=4)
        self.assertAlmostEqual(sched_int[0].start_beat, 4.0, places=4)
        self.assertAlmostEqual(sched_int[0].duration_beats, 1.0, places=4)
        self.assertAlmostEqual(sched_int[0].start_time, 2.0, places=4)
        self.assertAlmostEqual(sched_int[0].duration, 0.5, places=4)
        self.assertEqual(sched_int[0].velocity, 88)
        self.assertEqual(sched_int[0].channel, 2)
        self.assertEqual(sched_int[0].track, 1)

        self.assertEqual(sched_int[1].note, 76)
        self.assertEqual(sched_int[1].note_name, "E5")
        self.assertAlmostEqual(sched_int[1].start_beat, 5.0, places=4)
        self.assertAlmostEqual(sched_int[1].duration_beats, 0.5, places=4)
        self.assertAlmostEqual(sched_int[1].start_time, 2.5, places=4)
        self.assertAlmostEqual(sched_int[1].duration, 0.25, places=4)
        self.assertAlmostEqual(sched_int[1].pitch_bend_env[-1][0], 0.5, places=4)
        self.assertAlmostEqual(sched_int[1].pitch_bend_env[-1][1], 100.0, places=2)

        # Fractional float transpose (+0.5 semitone = +50 cents) inside mid-piece tempo_map
        with tempo_map([(0, 60), (4, 60)], curve="step"):  # 1.0s/beat from beat 4.0 (t=2.0s)
            sched_float = play_midi(orig_notes, synth="sine", transpose=0.5, quantize=0.5, advance=True)
        self.assertEqual(len(sched_float), 2)
        self.assertAlmostEqual(sched_float[0].pitch, 60.5, places=4)
        self.assertEqual(sched_float[0].note, 60)
        self.assertAlmostEqual(sched_float[0].pitch_bend_cents, 50.0, places=2)
        self.assertAlmostEqual(sched_float[0].start_beat, 4.0, places=4)
        self.assertAlmostEqual(sched_float[0].duration_beats, 1.0, places=4)
        self.assertAlmostEqual(sched_float[0].start_time, 2.0, places=4)
        self.assertAlmostEqual(sched_float[0].duration, 1.0, places=4)
        self.assertAlmostEqual(sched_float[1].pitch, 64.5, places=4)
        self.assertAlmostEqual(sched_float[1].pitch_bend_env[0][1], 50.0, places=2)
        self.assertAlmostEqual(sched_float[1].pitch_bend_env[-1][1], 150.0, places=2)

        # Inside bus(fx=...) after tempo_map (now at beat 5.5, restored 120 BPM = 0.5s/beat, t=3.5s)
        with bus("ret_bus", fx=[fx("reverb", mix=0.2)]):
            sched_bus = play_midi(orig_notes, synth="sine", transpose=-1.25, quantize=0.5, advance=False)
        self.assertAlmostEqual(sched_bus[0].pitch, 58.75, places=4)
        self.assertEqual(sched_bus[0].note, 59)
        self.assertAlmostEqual(sched_bus[0].pitch_bend_cents, -25.0, places=2)
        self.assertAlmostEqual(sched_bus[0].start_beat, 5.5, places=4)
        self.assertAlmostEqual(sched_bus[0].duration_beats, 1.0, places=4)
        self.assertAlmostEqual(sched_bus[0].start_time, 3.5, places=4)
        self.assertAlmostEqual(sched_bus[0].duration, 0.5, places=4)

        # Input MidiNotes MUST NOT have been mutated
        self.assertEqual(orig_notes[0].note, 60)
        self.assertAlmostEqual(orig_notes[0].start_beat, 0.12, places=4)
        self.assertAlmostEqual(orig_notes[0].duration_beats, 0.91, places=4)
        self.assertAlmostEqual(orig_notes[0].pitch_bend_cents, 0.0, places=4)
        self.assertEqual(orig_notes[1].note, 64)
        self.assertAlmostEqual(orig_notes[1].start_beat, 1.08, places=4)

        # 2) Invalid transpose raises loud TypeError / ValueError
        with self.assertRaises(TypeError):
            play_midi(orig_notes, transpose=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            play_midi(orig_notes, transpose="up")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            play_midi(orig_notes, transpose=float("nan"))

        # 3) monochord api --name play_midi reflects widened transpose: Union[int, float]
        spec = build_api_spec(name="play_midi")
        params_by_name = {p["name"]: p for p in spec["params"]}
        t_param = params_by_name["transpose"]
        self.assertIn("float", t_param["type"])
        self.assertIn("int", t_param["type"])
        self.assertEqual(t_param["unit"], "semitones")
        api_text = format_api(spec)
        t_line = next(line for line in api_text.splitlines() if line.strip().startswith("transpose ("))
        self.assertIn("float", t_line)
        self.assertIn("int", t_line)


class TestMidiBendRange(unittest.TestCase):
    """Tests for configurable MIDI pitch-bend sensitivity (`midi_bend_range=`, RPN 0,0)."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @staticmethod
    def _parse_raw_channel_events(midi_path: str):
        with open(midi_path, "rb") as f:
            raw = f.read()
        _, n_tracks, _ = struct.unpack(">HHh", raw[8:14])
        offset = 14
        tracks_out = []
        for _ in range(n_tracks):
            chunk_len = struct.unpack(">I", raw[offset + 4 : offset + 8])[0]
            tdata = raw[offset + 8 : offset + 8 + chunk_len]
            offset += 8 + chunk_len
            pos = 0
            tick = 0
            last_status = None
            ev_list = []
            while pos < len(tdata):
                delta = 0
                while pos < len(tdata):
                    b = tdata[pos]
                    pos += 1
                    delta = (delta << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                tick += delta
                if pos >= len(tdata):
                    break
                b = tdata[pos]
                if b >= 0x80:
                    status = b
                    pos += 1
                    last_status = status if status < 0xF0 else None
                else:
                    status = last_status
                if status == 0xFF:
                    pos += 1
                    mlen = 0
                    while pos < len(tdata):
                        mb = tdata[pos]
                        pos += 1
                        mlen = (mlen << 7) | (mb & 0x7F)
                        if not (mb & 0x80):
                            break
                    pos += mlen
                elif status in (0xF0, 0xF7):
                    slen = 0
                    while pos < len(tdata):
                        sb = tdata[pos]
                        pos += 1
                        slen = (slen << 7) | (sb & 0x7F)
                        if not (sb & 0x80):
                            break
                    pos += slen
                else:
                    mtype = status & 0xF0
                    ch = status & 0x0F
                    dlen = 1 if mtype in (0xC0, 0xD0) else 2
                    ev_list.append((tick, mtype, ch, tuple(tdata[pos : pos + dlen])))
                    pos += dlen
            tracks_out.append(ev_list)
        return tracks_out

    @staticmethod
    def _build_smf_format0(events, division=480):
        """Builds raw Format 0 SMF bytes from `(tick, bytes)` tuples."""
        body = bytearray()
        last_tick = 0
        for tick, msg in events:
            delta = max(0, int(tick) - last_tick)
            out = [delta & 0x7F]
            d = delta >> 7
            while d > 0:
                out.append((d & 0x7F) | 0x80)
                d >>= 7
            body.extend(reversed(out))
            body.extend(msg)
            last_tick = tick
        body.extend(b"\x00\xff\x2f\x00")
        header = struct.pack(">4sIHHh", b"MThd", 6, 0, 1, division)
        return header + struct.pack(">4sI", b"MTrk", len(body)) + bytes(body)

    def test_midi_bend_range_validation_and_api_spec(self):
        from monochord.api_spec import build_api_spec
        from monochord.check import check_script

        mid_path = os.path.join(self.temp_dir, "bad.mid")
        for bad_type in (True, False, 2.5, 2.0, "12", None):
            with self.assertRaises(TypeError, msg=f"write_midi accepted {bad_type!r}"):
                write_midi([(0.0, 1.0, 60, 80)], mid_path, midi_bend_range=bad_type)  # type: ignore[arg-type]
            with self.assertRaises(TypeError, msg=f"run_track accepted {bad_type!r}"):
                with run_track(None, midi=mid_path, play_after=False, midi_bend_range=bad_type):  # type: ignore[arg-type]
                    play("C4")

        for bad_val in (0, -1, -12, 97, 128):
            with self.assertRaises(ValueError, msg=f"write_midi accepted {bad_val!r}"):
                write_midi([(0.0, 1.0, 60, 80)], mid_path, midi_bend_range=bad_val)
            with self.assertRaises(ValueError, msg=f"run_track accepted {bad_val!r}"):
                with run_track(None, midi=mid_path, play_after=False, midi_bend_range=bad_val):
                    play("C4")

        # check_script dry-run also rejects invalid midi_bend_range loudly
        bad_script = os.path.join(self.temp_dir, "bad_bend.py")
        with open(bad_script, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "with run_track(None, midi='render/out.mid', play_after=False, midi_bend_range=0):\n"
                "    play('C4')\n"
            )
        chk = check_script(bad_script)
        self.assertFalse(chk["ok"])
        err_msg = chk["errors"][0]["message"]
        self.assertIn("midi_bend_range", err_msg)
        self.assertIn("1..96", err_msg)

        # monochord api --name run_track and write_midi expose midi_bend_range
        for fn_name in ("run_track", "write_midi"):
            spec = build_api_spec(name=fn_name)
            params = {p["name"]: p for p in spec["params"]}
            self.assertIn("midi_bend_range", params, msg=f"{fn_name} missing midi_bend_range in api_spec")
            p = params["midi_bend_range"]
            self.assertEqual(p["default"], 2)
            self.assertEqual(p["unit"], "semitones")
            self.assertEqual(p["range"], [1, 96])

    def test_wide_glide_export_rpn_and_roundtrip(self):
        from monochord.check import check_script

        mid_path = os.path.join(self.temp_dir, "wide_12.mid")
        with run_track(None, midi=mid_path, play_after=False, midi_bend_range=12) as sess:
            use_bpm(120)
            # 12-semitone octave glide: C4 (60) -> C5 (72)
            play("C4", target_note="C5", sustain=2.0, release=0.1)
            sleep(2.0)
            # 7-semitone fifth glide: C4 (60) -> G4 (67)
            play("C4", target_note="G4", sustain=2.0, release=0.1)
            sleep(2.0)
            # 24-semitone 2-octave glide: C3 (48) -> C5 (72) (re-anchored to C4=60, -1200 -> +1200 cents)
            play("C3", target_note="C5", sustain=2.0, release=0.1)
            sleep(2.0)

        self.assertIn("MIDI export: 3 pitch glides exported as pitch-bend ramps", sess.info)
        self.assertFalse(any("flattened" in m for m in sess.info), f"Unexpected flattening: {sess.info}")

        # Verify exact RPN 0,0 sequence with CC6=12 on every glide channel at tick 0 before bend/note-on
        raw_tracks = self._parse_raw_channel_events(mid_path)
        expected_rpn = [(0, 101, 0), (0, 100, 0), (0, 6, 12), (0, 38, 0), (0, 101, 127), (0, 100, 127)]
        mf = read_midi(mid_path)
        self.assertEqual(len(mf.notes), 3)
        glide_chs = {n.channel for n in mf.notes}
        all_evs = [ev for trk in raw_tracks for ev in trk]
        for ch in glide_chs:
            ch_ccs = [(tick, data[0], data[1]) for tick, mtype, c, data in all_evs if mtype == 0xB0 and c == ch]
            self.assertEqual(ch_ccs, expected_rpn)
        for trk in raw_tracks:
            t0_types = [mtype for tick, mtype, _, _ in trk if tick == 0]
            if 0xB0 in t0_types and any(mt in (0xE0, 0x90) for mt in t0_types):
                self.assertLess(
                    max(i for i, mt in enumerate(t0_types) if mt == 0xB0),
                    min(i for i, mt in enumerate(t0_types) if mt in (0xE0, 0x90)),
                )

        # Verify round-trip pitch accuracy
        n_oct, n_fifth, n_2oct = mf.notes
        # 1) C4 -> C5 (+1200 cents)
        self.assertEqual(n_oct.note, 60)
        self.assertAlmostEqual(n_oct.pitch_bend_cents, 0.0, delta=0.5)
        self.assertGreaterEqual(len(n_oct.pitch_bend_env), 2)
        self.assertAlmostEqual(n_oct.pitch_bend_env[0][1], 0.0, delta=0.5)
        self.assertAlmostEqual(n_oct.pitch_bend_env[-1][1], 1200.0, delta=0.5)
        # 2) C4 -> G4 (+700 cents)
        self.assertEqual(n_fifth.note, 60)
        self.assertAlmostEqual(n_fifth.pitch_bend_env[0][1], 0.0, delta=0.5)
        self.assertAlmostEqual(n_fifth.pitch_bend_env[-1][1], 700.0, delta=0.5)
        # 3) C3 -> C5 (re-anchored to 60: -1200 -> +1200 cents)
        self.assertEqual(n_2oct.note, 60)
        self.assertAlmostEqual(n_2oct.pitch_bend_cents, -1200.0, delta=0.5)
        self.assertAlmostEqual(n_2oct.pitch_bend_env[0][1], -1200.0, delta=0.5)
        self.assertAlmostEqual(n_2oct.pitch_bend_env[-1][1], 1200.0, delta=0.5)

        # 25-semitone glide exceeds ±12 (24-semitone max span) -> flattened with updated info message
        flat_mid = os.path.join(self.temp_dir, "flat_25.mid")
        script_path = os.path.join(self.temp_dir, "flat_25.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                f"with run_track(None, midi={flat_mid!r}, play_after=False, midi_bend_range=12):\n"
                "    use_bpm(120)\n"
                "    play('C3', target_note='C#5', sustain=2.0, release=0.1)\n"
                "    sleep(2.0)\n"
            )
        chk = check_script(script_path)
        self.assertTrue(chk["ok"], chk)
        self.assertIn(
            "MIDI export: 1 pitch glide (exceeds ±12-semitone bend window, 24-semitone max span) flattened to initial pitch",
            chk["info"],
        )

    def test_microtonal_notes_roundtrip_with_wide_bend_range(self):
        from monochord import in_thread

        # Format 0 via write_midi
        mid_f0 = os.path.join(self.temp_dir, "micro_12_f0.mid")
        notes = [
            MidiNote(note=60, start_beat=0.0, duration_beats=1.0, pitch_bend_cents=50.0),
            MidiNote(note=64, start_beat=0.0, duration_beats=1.0, pitch_bend_cents=-33.3),
            MidiNote(note=67, start_beat=1.0, duration_beats=1.0, pitch_bend_cents=50.0),
        ]
        write_midi(notes, mid_f0, format=0, midi_bend_range=12)
        mf0 = read_midi(mid_f0)
        self.assertEqual(len(mf0.notes), 3)
        self.assertAlmostEqual(mf0.notes[0].pitch_bend_cents, 50.0, delta=0.2)
        self.assertAlmostEqual(mf0.notes[1].pitch_bend_cents, -33.3, delta=0.2)
        self.assertAlmostEqual(mf0.notes[2].pitch_bend_cents, 50.0, delta=0.2)

        # Format 1 via run_track with simultaneous microtonal notes across threads
        mid_f1 = os.path.join(self.temp_dir, "micro_12_f1.mid")
        with run_track(None, midi=mid_f1, play_after=False, midi_bend_range=12):
            use_bpm(120)

            @in_thread(name="upper")
            def upper():
                play(60.5, sustain=1.0, release=0.1)  # +50 cents quarter-tone

            @in_thread(name="lower")
            def lower():
                sleep(2.0)  # reuses channel after upper finishes
                play(64.25, sustain=1.0, release=0.1)  # +25 cents

            sleep(3.5)

        mf1 = read_midi(mid_f1)
        self.assertEqual(len(mf1.notes), 2)
        self.assertAlmostEqual(mf1.notes[0].pitch_bend_cents, 50.0, delta=0.2)
        self.assertAlmostEqual(mf1.notes[1].pitch_bend_cents, 25.0, delta=0.2)

    def test_read_midi_rpn_edge_cases(self):
        # 1) RPN 0,0 with CC38 cents (2.5 semitones = 250 cents), then CC6=12 resetting cents to 0,
        #    then RPN null (127, 127) blocking a subsequent stray CC6=48,
        #    and NRPN (CC99/CC98) cancelling an active RPN 0,0 before CC6=36,
        #    plus independent bend ranges on ch 0 vs ch 1, plus CC64 sustain + CC7 volume preserved.
        div = 480
        full_up = bytes([0x7F, 0x7F])  # 16383 -> +bend_range
        events = [
            # Channel 0: RPN 0,0 -> 2 semitones + 50 cents = 250 cents
            (0, bytes([0xB0, 101, 0])),
            (0, bytes([0xB0, 100, 0])),
            (0, bytes([0xB0, 6, 2])),
            (0, bytes([0xB0, 38, 50])),
            # RPN null
            (0, bytes([0xB0, 101, 127])),
            (0, bytes([0xB0, 100, 127])),
            # Stray CC6=48 after RPN null must be IGNORED
            (0, bytes([0xB0, 6, 48])),
            # CC7 volume + CC64 sustain down on ch 0
            (0, bytes([0xB0, 7, 100])),
            (0, bytes([0xB0, 64, 127])),
            # Channel 1: RPN 0,0 -> 12 semitones, then NRPN (CC99/CC98) cancels RPN 0,0 before stray CC6=36
            (0, bytes([0xB1, 101, 0])),
            (0, bytes([0xB1, 100, 0])),
            (0, bytes([0xB1, 6, 12])),
            (0, bytes([0xB1, 99, 1])),
            (0, bytes([0xB1, 98, 2])),
            (0, bytes([0xB1, 6, 36])),
            (0, bytes([0xB1, 38, 50])),
            # Note 0 on ch 0 at beat 0 with full-up bend -> +250 cents; key-up at beat 0.5, pedal up at beat 1.0
            (0, bytes([0xE0]) + full_up),
            (0, bytes([0x90, 60, 90])),
            (div // 2, bytes([0x80, 60, 0])),
            (div, bytes([0xB0, 64, 0])),
            # Note 1 on ch 1 at beat 0 with full-up bend -> +1200 cents (NOT 3650!)
            (0, bytes([0xE1]) + full_up),
            (0, bytes([0x91, 64, 90])),
            (div, bytes([0x81, 64, 0])),
            # Mid-track change on ch 0 at beat 2: RPN 0,0 -> CC6=12 (MUST reset previous CC38=50 to 0!)
            (2 * div, bytes([0xB0, 101, 0])),
            (2 * div, bytes([0xB0, 100, 0])),
            (2 * div, bytes([0xB0, 6, 12])),
            (2 * div, bytes([0xB0, 101, 127])),
            (2 * div, bytes([0xB0, 100, 127])),
            # Note 2 on ch 0 at beat 2 with full-up bend -> +1200 cents (NOT 1250!)
            (2 * div, bytes([0xE0]) + full_up),
            (2 * div, bytes([0x90, 67, 90])),
            (3 * div, bytes([0x80, 67, 0])),
        ]
        events.sort(key=lambda x: x[0])
        raw = self._build_smf_format0(events, division=div)
        mf = read_midi(raw, pedal=True)

        self.assertEqual(len(mf.notes), 3)
        by_note = {n.note: n for n in mf.notes}
        # Note 60 (ch 0, beat 0): scaled by 250 cents (preserved despite mid-track change at beat 2!)
        self.assertAlmostEqual(by_note[60].pitch_bend_cents, 250.0, delta=0.2)
        # CC64 sustain extended Note 60 from 0.5 beats to 1.0 beat
        self.assertAlmostEqual(by_note[60].duration_beats, 1.0, delta=0.01)
        # Note 64 (ch 1, beat 0): scaled by 1200 cents (NRPN blocked CC6=36, CC38=50)
        self.assertAlmostEqual(by_note[64].pitch_bend_cents, 1200.0, delta=0.2)
        # Note 67 (ch 0, beat 2): scaled by 1200 cents (CC6=12 reset prior CC38=50 to 0)
        self.assertAlmostEqual(by_note[67].pitch_bend_cents, 1200.0, delta=0.2)
        # CC7 volume preserved in track events
        cc7 = [ev for ev in mf.tracks[0].events if ev.get("type") == "cc" and ev.get("controller") == 7]
        self.assertEqual(len(cc7), 1)
        self.assertEqual(cc7[0]["value"], 100)

    def test_wide_glide_beat_timing_start_tempomap_and_bus(self):
        from monochord import bus, fx, tempo_map

        mid_path = os.path.join(self.temp_dir, "glide_three_places.mid")
        with run_track(None, midi=mid_path, play_after=False, midi_bend_range=12) as sess:
            use_bpm(120)
            # 1) At start (beat 0..2): 12-semitone glide
            play("C4", target_note="C5", sustain=2.0, release=0.1)
            sleep(2.0)
            # 2) Inside a mid-piece tempo_map (beat 2..4, ramping 120 -> 60 BPM): 7-semitone glide
            with tempo_map([(0, 120), (2, 60)]):
                play("D4", target_note="A4", sustain=2.0, release=0.1)
                sleep(2.0)
            # 3) Inside a bus(fx=...) (beat 4..6): 12-semitone downward glide
            with bus("glide_fx", fx=[fx("reverb", mix=0.2)]):
                play("C5", target_note="C4", sustain=2.0, release=0.1)
                sleep(2.0)

        self.assertFalse(any("flattened" in m for m in sess.info), f"Unexpected flattening: {sess.info}")
        mf = read_midi(mid_path)
        self.assertEqual(len(mf.notes), 3)
        n0, n1, n2 = mf.notes

        self.assertAlmostEqual(n0.start_beat, 0.0, delta=0.01)
        self.assertAlmostEqual(n0.duration_beats, 2.0, delta=0.02)
        self.assertAlmostEqual(n0.pitch_bend_env[-1][1], 1200.0, delta=0.5)

        self.assertAlmostEqual(n1.start_beat, 2.0, delta=0.01)
        self.assertAlmostEqual(n1.duration_beats, 2.0, delta=0.02)
        self.assertAlmostEqual(n1.pitch_bend_env[-1][1], 700.0, delta=0.5)

        self.assertAlmostEqual(n2.start_beat, 4.0, delta=0.01)
        self.assertAlmostEqual(n2.duration_beats, 2.0, delta=0.02)
        self.assertAlmostEqual(n2.pitch_bend_env[-1][1], -1200.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()


