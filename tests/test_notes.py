"""Unit tests for note conversion, chords, and scales."""

import unittest
from monochord.core.notes import (
    SCALE_INTERVALS,
    note_to_midi,
    midi_to_hz,
    note_to_hz,
    midi_to_note,
    chord,
    scale,
    transpose,
    invert,
    retrograde,
    register_scale,
    degree_shift,
    scale_degree,
    ToneRow,
)


class TestNotes(unittest.TestCase):

    def test_note_to_midi_integers(self):
        self.assertEqual(note_to_midi(60), 60.0)
        self.assertEqual(note_to_midi(69), 69.0)

    def test_note_to_midi_fractional(self):
        self.assertEqual(note_to_midi(60.5), 60.5)
        self.assertAlmostEqual(midi_to_hz(69.5), 440.0 * (2.0 ** (0.5 / 12.0)), places=4)

    def test_note_to_midi_strings(self):
        # Standard notation
        self.assertEqual(note_to_midi("C4"), 60.0)
        self.assertEqual(note_to_midi("A4"), 69.0)
        self.assertEqual(note_to_midi("A0"), 21.0)
        self.assertEqual(note_to_midi("C-1"), 0.0)

        # Sonic Pi notation
        self.assertEqual(note_to_midi(":c4"), 60.0)
        self.assertEqual(note_to_midi(":a4"), 69.0)
        self.assertEqual(note_to_midi(":eb4"), 63.0)
        self.assertEqual(note_to_midi(":fs4"), 66.0)

        # Accidentals
        self.assertEqual(note_to_midi("C#4"), 61.0)
        self.assertEqual(note_to_midi("Db4"), 61.0)
        self.assertEqual(note_to_midi("F#3"), 54.0)

    def test_midi_to_hz(self):
        self.assertAlmostEqual(midi_to_hz(69), 440.0, places=3)
        self.assertAlmostEqual(midi_to_hz(69.0), 440.0, places=3)
        self.assertAlmostEqual(midi_to_hz(60.0), 261.626, places=2)
        self.assertAlmostEqual(midi_to_hz("A4"), 440.0, places=3)
        self.assertAlmostEqual(midi_to_hz("D1"), midi_to_hz(26), places=4)
        self.assertAlmostEqual(midi_to_hz(":c4"), midi_to_hz(60), places=4)
        self.assertAlmostEqual(midi_to_hz("Eb3"), midi_to_hz(51), places=4)
        self.assertAlmostEqual(midi_to_hz("F#5"), midi_to_hz(78), places=4)
        self.assertAlmostEqual(note_to_hz("A4"), 440.0, places=3)

        for bad in ("not_a_note", "", None, [60], True, float("nan"), float("inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as ctx:
                    midi_to_hz(bad)
                self.assertIn(repr(bad), str(ctx.exception))

    def test_midi_to_note(self):
        self.assertEqual(midi_to_note(60), "C4")
        self.assertEqual(midi_to_note(60.0), "C4")
        self.assertEqual(midi_to_note(69), "A4")
        self.assertEqual(midi_to_note(70, prefer="flat"), "Bb4")
        for frac in (63.5, 70.81, 70.5, 69 + 12 / 53):
            with self.subTest(frac=frac):
                with self.assertRaises(ValueError) as ctx:
                    midi_to_note(frac)
                self.assertIn("round(midi)", str(ctx.exception))
        for bad in (True, float("nan"), float("inf"), "C4", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    midi_to_note(bad)  # type: ignore[arg-type]

    def test_chord_generation(self):
        # C major: C4 (60), E4 (64), G4 (67)
        c_maj = chord("C4", "major")
        self.assertEqual(c_maj, [60.0, 64.0, 67.0])

        # A minor: A3 (57), C4 (60), E4 (64)
        a_min = chord("A3", "minor")
        self.assertEqual(a_min, [57.0, 60.0, 64.0])

    def test_major_minor_shorthand_and_case_sensitivity(self):
        # Uppercase 'M' major shorthand vs lowercase 'm' minor shorthand
        self.assertEqual(chord("C4", "M"), [60.0, 64.0, 67.0])
        self.assertEqual(chord("C4", ":M"), [60.0, 64.0, 67.0])
        self.assertEqual(chord("C4", "m"), [60.0, 63.0, 67.0])
        self.assertEqual(chord("C4", ":m"), [60.0, 63.0, 67.0])

        self.assertEqual(chord("C4", "M7"), [60.0, 64.0, 67.0, 71.0])
        self.assertEqual(chord("C4", ":M7"), [60.0, 64.0, 67.0, 71.0])
        self.assertEqual(chord("C4", "m7"), [60.0, 63.0, 67.0, 70.0])
        self.assertEqual(chord("C4", ":m7"), [60.0, 63.0, 67.0, 70.0])

        self.assertEqual(chord("C4", "M9"), [60.0, 64.0, 67.0, 71.0, 74.0])
        self.assertEqual(chord("C4", ":M9"), [60.0, 64.0, 67.0, 71.0, 74.0])
        self.assertEqual(chord("C4", "m9"), [60.0, 63.0, 67.0, 70.0, 74.0])
        self.assertEqual(chord("C4", ":m9"), [60.0, 63.0, 67.0, 70.0, 74.0])

        self.assertEqual(chord("C4", "M6"), [60.0, 64.0, 67.0, 69.0])
        self.assertEqual(chord("C4", ":M6"), [60.0, 64.0, 67.0, 69.0])
        self.assertEqual(chord("C4", "m6"), [60.0, 63.0, 67.0, 69.0])
        self.assertEqual(chord("C4", ":m6"), [60.0, 63.0, 67.0, 69.0])

        # Case-insensitive word chord names
        self.assertEqual(chord("C4", "Major"), [60.0, 64.0, 67.0])
        self.assertEqual(chord("C4", "MAJOR"), [60.0, 64.0, 67.0])
        self.assertEqual(chord("C4", "MAJOR7"), [60.0, 64.0, 67.0, 71.0])
        self.assertEqual(chord("C4", "Major7"), [60.0, 64.0, 67.0, 71.0])
        self.assertEqual(chord("C4", "MAJ7"), [60.0, 64.0, 67.0, 71.0])
        self.assertEqual(chord("C4", "Maj7"), [60.0, 64.0, 67.0, 71.0])
        self.assertEqual(chord("C4", "Minor"), [60.0, 63.0, 67.0])
        self.assertEqual(chord("C4", "MINOR"), [60.0, 63.0, 67.0])
        self.assertEqual(chord("C4", "MINOR7"), [60.0, 63.0, 67.0, 70.0])
        self.assertEqual(chord("C4", "Min7"), [60.0, 63.0, 67.0, 70.0])
        self.assertEqual(chord("C4", "MIN7"), [60.0, 63.0, 67.0, 70.0])
        self.assertEqual(chord("C4", "Mystic"), chord("C4", "mystic"))

        # Unregistered/ambiguous uppercase-M shorthands must raise ValueError,
        # never silently fold via .lower() into minor chords
        with self.assertRaises(ValueError):
            chord("C4", "M7b5")
        with self.assertRaises(ValueError):
            chord("C4", ":M7b5")
        with self.assertRaises(ValueError):
            chord("C4", "M11")
        with self.assertRaises(ValueError):
            chord("C4", "M13")

    def test_sonic_pi_extended_chords(self):
        expected = {
            "aug": [0, 4, 8],
            "+": [0, 4, 8],
            "6": [0, 4, 7, 9],
            "m6": [0, 3, 7, 9],
            "6*9": [0, 4, 7, 9, 14],
            "69": [0, 4, 7, 9, 14],
            "9": [0, 4, 7, 10, 14],
            "dom9": [0, 4, 7, 10, 14],
            "m9": [0, 3, 7, 10, 14],
            "min9": [0, 3, 7, 10, 14],
            "maj9": [0, 4, 7, 11, 14],
            "11": [0, 4, 7, 10, 14, 17],
            "m11": [0, 3, 7, 10, 14, 17],
            "min11": [0, 3, 7, 10, 14, 17],
            "13": [0, 4, 7, 10, 14, 17, 21],
            "m13": [0, 3, 7, 10, 14, 17, 21],
            "min13": [0, 3, 7, 10, 14, 17, 21],
            "7sus4": [0, 5, 7, 10],
            "m7b5": [0, 3, 6, 10],
            "m7-5": [0, 3, 6, 10],
            "halfdim": [0, 3, 6, 10],
            "7b9": [0, 4, 7, 10, 13],
            "7-9": [0, 4, 7, 10, 13],
            "7#9": [0, 4, 7, 10, 15],
            "7+9": [0, 4, 7, 10, 15],
        }
        for name, intervals in expected.items():
            with self.subTest(chord_name=name):
                self.assertEqual(chord("C4", name), [60.0 + iv for iv in intervals])

    def test_modernist_chords(self):
        # Mystic chord / Promethean chord: C4 (60), F#4 (66), Bb4 (70), E5 (76), A5 (81), D6 (86)
        c_mystic = chord("C4", "mystic")
        self.assertEqual(c_mystic, [60.0, 66.0, 70.0, 76.0, 81.0, 86.0])
        self.assertEqual(chord("C4", "promethean"), c_mystic)

        # Quartal chords
        q3 = chord("C4", "quartal_3")
        self.assertEqual(q3, [60.0, 65.0, 70.0])

        # Tristan chord: [0, 3, 6, 10]
        tristan = chord("F4", "tristan")
        self.assertEqual(tristan, [65.0, 68.0, 71.0, 75.0])

        # Petrushka chord: [0, 4, 7, 6, 10, 13]
        petrushka = chord("C4", "petrushka")
        self.assertEqual(petrushka, [60.0, 64.0, 67.0, 66.0, 70.0, 73.0])

    def test_scale_generation(self):
        c_pent = scale("C4", "minor_pentatonic")
        # C4, Eb4, F4, G4, Bb4, C5
        self.assertEqual(c_pent, [60.0, 63.0, 65.0, 67.0, 70.0, 72.0])

    def test_church_modes_and_world_scales(self):
        import monochord.theory

        # All 7 church modes
        self.assertEqual(scale("C4", "ionian"), [60.0, 62.0, 64.0, 65.0, 67.0, 69.0, 71.0, 72.0])
        self.assertEqual(scale("C4", "dorian"), [60.0, 62.0, 63.0, 65.0, 67.0, 69.0, 70.0, 72.0])
        self.assertEqual(scale("C4", "phrygian"), [60.0, 61.0, 63.0, 65.0, 67.0, 68.0, 70.0, 72.0])
        self.assertEqual(scale("C4", "lydian"), [60.0, 62.0, 64.0, 66.0, 67.0, 69.0, 71.0, 72.0])
        self.assertEqual(scale("C4", "mixolydian"), [60.0, 62.0, 64.0, 65.0, 67.0, 69.0, 70.0, 72.0])
        self.assertEqual(scale("C4", "aeolian"), [60.0, 62.0, 63.0, 65.0, 67.0, 68.0, 70.0, 72.0])
        self.assertEqual(scale("C4", "locrian"), [60.0, 61.0, 63.0, 65.0, 66.0, 68.0, 70.0, 72.0])

        # East Asian pentatonics
        self.assertEqual(scale("C4", "hirajoshi"), [60.0, 62.0, 63.0, 67.0, 68.0, 72.0])
        self.assertEqual(scale("C4", "in_sen"), [60.0, 61.0, 65.0, 67.0, 70.0, 72.0])
        self.assertEqual(scale("C4", "iwato"), [60.0, 61.0, 65.0, 66.0, 70.0, 72.0])
        self.assertEqual(scale("C4", "kumoi"), [60.0, 62.0, 63.0, 67.0, 69.0, 72.0])
        self.assertEqual(scale("C4", "yo"), [60.0, 62.0, 65.0, 67.0, 69.0, 72.0])

        # Quarter-tone maqamat (not 12-TET copies of major/phrygian)
        self.assertEqual(scale("C4", "rast"), [60.0, 62.0, 63.5, 65.0, 67.0, 69.0, 70.5, 72.0])
        self.assertEqual(scale("D4", "bayati"), [62.0, 63.5, 65.0, 67.0, 69.0, 70.0, 72.0, 74.0])
        self.assertEqual(scale("D4", "saba"), [62.0, 63.5, 65.0, 66.0, 69.0, 70.0, 72.0, 74.0])
        self.assertNotEqual(SCALE_INTERVALS["rast"], SCALE_INTERVALS["major"])
        self.assertNotEqual(SCALE_INTERVALS["bayati"], SCALE_INTERVALS["phrygian"])

        # scale_degree and degree_shift on church modes, East Asian scales, and quarter-tone maqamat
        self.assertEqual(scale_degree("phrygian", 2, root="E", octave=4), "F4")
        self.assertEqual(scale_degree("lydian", 4, root="C", octave=4), "F#4")
        self.assertEqual(scale_degree("hirajoshi", 3, root="C", octave=4), "D#4")
        self.assertAlmostEqual(scale_degree("rast", 3, root="C", octave=4), 63.5, places=6)
        self.assertAlmostEqual(scale_degree("bayati", 2, root="D", octave=4), 63.5, places=6)
        for bad_deg in (0, -1):
            with self.assertRaisesRegex(ValueError, "degree_shift"):
                scale_degree("major", bad_deg)
        self.assertAlmostEqual(degree_shift("C4", 2, scale_name="rast", root="C"), 63.5, places=6)
        self.assertEqual(degree_shift(63.5, 1, scale_name="rast", root="C"), 65.0)

        # World set is small and evenly spread (5 ragas, 5 maqamat); unused subset dicts removed from theory
        self.assertTrue({"bhairav", "marwa", "purvi", "todi", "yaman"}.issubset(SCALE_INTERVALS))
        self.assertTrue({"bayati", "hijaz", "nikriz", "rast", "saba"}.issubset(SCALE_INTERVALS))
        self.assertFalse(hasattr(monochord.theory, "RAGAS"))
        self.assertFalse(hasattr(monochord.theory, "MAQAMAT"))

    def test_modernist_scales(self):
        # Whole tone scale: 6 steps per octave + terminal octave note = 7 notes
        wt = scale("C4", "whole_tone", num_octaves=1)
        self.assertEqual(wt, [60.0, 62.0, 64.0, 66.0, 68.0, 70.0, 72.0])

        # Octatonic half-whole: [0, 1, 3, 4, 6, 7, 9, 10] + terminal 12
        oct_hw = scale("C4", "octatonic_half_whole", num_octaves=1)
        self.assertEqual(oct_hw, [60.0, 61.0, 63.0, 64.0, 66.0, 67.0, 69.0, 70.0, 72.0])

        # Messiaen mode 1 is whole tone
        m1 = scale("C4", "messiaen_mode_1", num_octaves=1)
        self.assertEqual(m1, wt)

        # Multi-octave symmetrical scale
        wt_2oct = scale("C4", "whole_tone", num_octaves=2)
        self.assertEqual(len(wt_2oct), 13)
        self.assertEqual(wt_2oct[-1], 84.0)

    def test_pitch_transformations(self):
        # Transpose
        melody = ["C4", "E4", "G4"]
        t_up = transpose(melody, 2)
        self.assertEqual(t_up, ["D4", "F#4", "A4"])
        t_down = transpose([60, 64, 67], -12)
        self.assertEqual(t_down, [48.0, 52.0, 55.0])

        # Transpose single notes (str, int, float)
        self.assertEqual(transpose("F1", 12), "F2")
        self.assertEqual(transpose("C4", -2), "A#3")
        self.assertEqual(transpose("A4", 2.0), "B4")
        self.assertEqual(transpose(60, 2), 62.0)
        self.assertEqual(transpose(60.5, 1), 61.5)
        self.assertEqual(transpose(60.5, 0.5), 61.0)
        self.assertIsInstance(transpose(60.5, 0.5), float)

        # Transpose note name by fractional interval returns fractional MIDI float
        self.assertAlmostEqual(transpose("A4", 12 / 53), 69.0 + 12 / 53, places=6)
        self.assertIsInstance(transpose("A4", 12 / 53), float)
        self.assertAlmostEqual(transpose("C4", 0.5), 60.5, places=6)
        self.assertEqual(transpose(["C4", "E4"], 0.5), [60.5, 64.5])

        # Retrograde
        rev = retrograde(["C4", "D4", "E4"])
        self.assertEqual(rev, ["E4", "D4", "C4"])
        self.assertEqual(retrograde("C4"), "C4")
        self.assertEqual(retrograde(60), 60)

        # Inversion
        # Axis C4 (60): C4 -> 60, D4 (62) -> 58 ("A#3"), E4 (64) -> 56 ("G#3")
        inv = invert(["C4", "D4", "E4"], axis="C4")
        self.assertEqual(inv, ["C4", "A#3", "G#3"])

        # Inversion with default axis C4
        inv_default = invert([60, 62, 64])
        self.assertEqual(inv_default, [60.0, 58.0, 56.0])

        # Inversion with single note
        self.assertEqual(invert("C4", axis="C4"), "C4")
        self.assertEqual(invert("D4", axis="C4"), "A#3")
        self.assertEqual(invert(62, axis=60), 58.0)
        self.assertAlmostEqual(invert("C4", axis=60.25), 60.5, places=6)
        self.assertIsInstance(invert("C4", axis=60.25), float)

    def test_fractional_scale_degrees_in_scale_degree_and_degree_shift(self):
        try:
            register_scale("x_micro", [0, 2, 3.38, 5, 7])
            register_scale("rast_q", [0, 2, 3.5, 5, 7, 9, 10.5])

            # scale() keeps fractional degrees
            sc = scale("C4", "x_micro")
            self.assertEqual(sc, [60.0, 62.0, 63.38, 65.0, 67.0, 72.0])

            # scale_degree() returns uniform float MIDI pitches on microtonal scales
            for d, expected in enumerate(sc, start=1):
                val = scale_degree("x_micro", d, root="C", octave=4)
                self.assertIsInstance(val, float)
                self.assertAlmostEqual(val, expected, places=6)
            deg8 = scale_degree("x_micro", 8, root="C", octave=4)
            self.assertIsInstance(deg8, float)
            self.assertAlmostEqual(deg8, 75.38, places=6)
            for bad_deg in (0, -1, -3, False, True, 1.5):
                with self.assertRaises(ValueError):
                    scale_degree("x_micro", bad_deg, root="C", octave=4)  # type: ignore[arg-type]

            # Numeric root in scale_degree() returns floats matching scale()
            self.assertEqual(
                [scale_degree("x_micro", d, root=60) for d in range(1, 7)],
                sc,
            )

            # degree_shift() with numeric and string notes across positive/negative shifts and octaves
            self.assertAlmostEqual(degree_shift(60, 2, scale_name="x_micro", root="C"), 63.38, places=6)
            self.assertEqual(degree_shift(60, 3, scale_name="x_micro", root="C"), 65.0)
            self.assertAlmostEqual(degree_shift(60, 7, scale_name="x_micro", root="C"), 75.38, places=6)
            self.assertAlmostEqual(degree_shift(60, -3, scale_name="x_micro", root="C"), 51.38, places=6)

            # Shifting from a fractional scale degree itself
            self.assertAlmostEqual(degree_shift(63.38, 0, scale_name="x_micro", root="C"), 63.38, places=6)
            self.assertEqual(degree_shift(63.38, 1, scale_name="x_micro", root="C"), 65.0)
            self.assertEqual(degree_shift(63.38, -1, scale_name="x_micro", root="C"), 62.0)
            self.assertAlmostEqual(degree_shift(63.38, 5, scale_name="x_micro", root="C"), 75.38, places=6)
            self.assertAlmostEqual(degree_shift(63.38, -5, scale_name="x_micro", root="C"), 51.38, places=6)

            # String inputs on a microtonal scale return uniform float MIDI pitches
            for step, expected in [(1, 62.0), (2, 63.38), (3, 65.0)]:
                shifted = degree_shift("C4", step, scale_name="x_micro", root="C")
                self.assertIsInstance(shifted, float)
                self.assertAlmostEqual(shifted, expected, places=6)
            shifted_seq = degree_shift(["C4", "D4", 63.38, "F4", "G4"], 1, scale_name="x_micro", root="C")
            self.assertEqual(shifted_seq, [62.0, 63.38, 65.0, 67.0, 72.0])
            self.assertTrue(all(isinstance(v, float) for v in shifted_seq))

            # Closest-note snapping in degree_shift (including .5 half-flats)
            self.assertAlmostEqual(degree_shift(63.0, 0, scale_name="x_micro", root="C"), 63.38, places=6)
            self.assertEqual(degree_shift(63.0, 1, scale_name="x_micro", root="C"), 65.0)
            self.assertEqual(degree_shift(63.0, -1, scale_name="x_micro", root="C"), 62.0)
            self.assertAlmostEqual(degree_shift(63.5, 0, scale_name="rast_q", root="C"), 63.5, places=6)
            self.assertEqual(degree_shift(63.5, 1, scale_name="rast_q", root="C"), 65.0)
            self.assertAlmostEqual(degree_shift(63.6, 0, scale_name="rast_q", root="C"), 63.5, places=6)
        finally:
            from monochord.dsl.threads import get_session
            get_session().custom_scales.pop("x_micro", None)
            get_session().custom_scales.pop("rast_q", None)

    def test_multi_octave_register_scale(self):
        try:
            register_scale("overtone_span", [0, 3.86, 7.02, 9.69, 12.0, 14.04])
            register_scale("two_oct_closed", [0, 7, 14, 24])

            # scale() with num_octaves=1 and num_octaves=2
            sc1 = scale("D3", "overtone_span", num_octaves=1)
            expected_sc1 = [50.0, 53.86, 57.02, 59.69, 62.0, 64.04, 74.0]
            self.assertEqual(sc1, expected_sc1)
            self.assertTrue(all(sc1[i] < sc1[i + 1] for i in range(len(sc1) - 1)))

            sc2 = scale("D3", "overtone_span", num_octaves=2)
            expected_sc2 = [
                50.0, 53.86, 57.02, 59.69, 62.0, 64.04,
                74.0, 77.86, 81.02, 83.69, 86.0, 88.04,
                98.0,
            ]
            self.assertEqual(sc2, expected_sc2)
            self.assertTrue(all(sc2[i] < sc2[i + 1] for i in range(len(sc2) - 1)))

            # scale() with explicit 24.0 endpoint deduplication
            self.assertEqual(scale("C3", "two_oct_closed", num_octaves=1), [48.0, 55.0, 62.0, 72.0])
            self.assertEqual(
                scale("C3", "two_oct_closed", num_octaves=2),
                [48.0, 55.0, 62.0, 72.0, 79.0, 86.0, 96.0],
            )

            # scale_degree() preserves 12.0 and 14.04 and wraps at period=24.0 (uniform float on microtonal scale)
            for d, expected in enumerate(expected_sc1, start=1):
                val = scale_degree("overtone_span", d, "D3")
                self.assertIsInstance(val, float)
                self.assertAlmostEqual(val, expected, places=6)
            self.assertEqual(scale_degree("overtone_span", 5, 50), 62.0)
            self.assertEqual(scale_degree("overtone_span", 7, 50), 74.0)
            deg8 = scale_degree("overtone_span", 8, "D3")
            self.assertIsInstance(deg8, float)
            self.assertAlmostEqual(deg8, 77.86, places=6)

            self.assertEqual(scale_degree("two_oct_closed", 1, "C3"), "C3")
            self.assertEqual(scale_degree("two_oct_closed", 2, "C3"), "G3")
            self.assertEqual(scale_degree("two_oct_closed", 3, "C3"), "D4")
            self.assertEqual(scale_degree("two_oct_closed", 4, "C3"), "C5")
            self.assertEqual(scale_degree("two_oct_closed", 5, "C3"), "G5")

            for bad_deg in (0, -1, -2):
                with self.assertRaises(ValueError):
                    scale_degree("overtone_span", bad_deg, "D3")

            # degree_shift() steps cleanly through all degrees including 12.0 and 14.04
            self.assertEqual(
                [degree_shift(50, step, scale_name="overtone_span", root="D3") for step in range(7)],
                expected_sc1,
            )
            self.assertEqual(degree_shift("D3", 4, scale_name="overtone_span", root="D3"), 62.0)
            self.assertIsInstance(degree_shift("D3", 4, scale_name="overtone_span", root="D3"), float)
            self.assertAlmostEqual(degree_shift("D3", 5, scale_name="overtone_span", root="D3"), 64.04, places=6)
            self.assertEqual(degree_shift("D3", 6, scale_name="overtone_span", root="D3"), 74.0)
            self.assertIsInstance(degree_shift("D3", 6, scale_name="overtone_span", root="D3"), float)
            self.assertAlmostEqual(degree_shift(62.0, 1, scale_name="overtone_span", root="D3"), 64.04, places=6)
            self.assertEqual(degree_shift(64.04, 1, scale_name="overtone_span", root="D3"), 74.0)
            self.assertEqual(degree_shift(64.04, -1, scale_name="overtone_span", root="D3"), 62.0)
            self.assertAlmostEqual(degree_shift("D3", -1, scale_name="overtone_span", root="D3"), 40.04, places=6)
            self.assertEqual(degree_shift("D3", -2, scale_name="overtone_span", root="D3"), 38.0)
            self.assertIsInstance(degree_shift("D3", -2, scale_name="overtone_span", root="D3"), float)

            self.assertEqual(
                [degree_shift("C3", step, scale_name="two_oct_closed", root="C3") for step in (-1, 0, 1, 2, 3, 4)],
                ["D2", "C3", "G3", "D4", "C5", "G5"],
            )
            # Pitch-class-only root (no octave digit, e.g. root="D" or default root="C")
            # anchors at the octave of the first note rather than defaulting to octave 4.
            self.assertEqual(degree_shift("D3", 4, scale_name="overtone_span", root="D"), 62.0)
            self.assertIsInstance(degree_shift("D3", 4, scale_name="overtone_span", root="D"), float)
            self.assertAlmostEqual(degree_shift("D3", 5, scale_name="overtone_span", root="D"), 64.04, places=6)
            self.assertEqual(degree_shift("C3", 1, scale_name="two_oct_closed"), "G3")
        finally:
            from monochord.dsl.threads import get_session
            get_session().custom_scales.pop("overtone_span", None)
            get_session().custom_scales.pop("two_oct_closed", None)

    def test_scale_degree_uniform_float_on_microtonal_scales(self):
        """Microtonal scales return uniform float MIDI pitches from scale_degree/degree_shift; 12-TET keeps str."""
        try:
            # 1. Custom registered JI scale (Quickfix 10 repro)
            register_scale("_test_ji", [0.0, 2.0391, 3.8631, 7.0196, 10.8827])
            expected_2oct = scale("D4", "_test_ji", num_octaves=2)
            for d, expected in enumerate(expected_2oct, start=1):
                for root_arg, oct_arg in [
                    ("D4", None),
                    ("D", None),
                    ("D", 4),
                    (62, None),
                    (62.0, None),
                ]:
                    val = scale_degree("_test_ji", d, root=root_arg, octave=oct_arg)
                    self.assertIsInstance(val, float)
                    self.assertAlmostEqual(val, expected, places=6)
                # Arithmetic works uniformly across all degrees (including tonic d=1 and octave d=6)
                self.assertAlmostEqual(
                    scale_degree("_test_ji", d, root="D4") + 12,
                    expected + 12.0,
                    places=6,
                )

            # Negative/zero degrees still raise ValueError pointing to degree_shift,
            # while degree_shift returns uniform float across negative, zero, and positive steps
            for bad_deg in (0, -1):
                with self.assertRaisesRegex(ValueError, "degree_shift"):
                    scale_degree("_test_ji", bad_deg, root="D4")
            for step, expected in [(-5, 50.0), (-1, 60.8827), (0, 62.0), (1, 64.0391), (5, 74.0)]:
                shifted = degree_shift("D4", step, scale_name="_test_ji", root="D4")
                self.assertIsInstance(shifted, float)
                self.assertAlmostEqual(shifted, expected, places=6)

            # 2. Built-in microtonal maqamat scales return uniform float matching scale()
            for maqam in ("rast", "bayati", "saba"):
                expected = scale("D4", maqam)
                degs = [scale_degree(maqam, d, root="D4") for d in range(1, len(expected) + 1)]
                self.assertTrue(all(isinstance(v, float) for v in degs), f"{maqam}: {degs!r}")
                self.assertEqual(degs, expected)
                for step in (-7, -1, 0, 1, 7):
                    self.assertIsInstance(
                        degree_shift("D4", step, scale_name=maqam, root="D4"),
                        float,
                    )

            # 3. Standard 12-TET built-in scales still return str note names for string roots
            for std_scale in ("major", "minor", "dorian", "hijaz", "nikriz"):
                for d in range(1, 9):
                    val = scale_degree(std_scale, d, root="D4")
                    self.assertIsInstance(val, str, f"{std_scale} deg {d}: {val!r}")
                self.assertIsInstance(degree_shift("D4", 2, scale_name=std_scale, root="D4"), str)
                # Numeric root on 12-TET still returns float
                self.assertIsInstance(scale_degree(std_scale, 1, root=62), float)

            # 4. Registered 12-TET custom scales (int or exact-integer float intervals) still return str
            register_scale("_test_pent_12tet", [0, 2, 4, 7, 9])
            register_scale("_test_pent_float_ints", [0.0, 2.0, 4.0, 7.0, 9.0])
            for custom_12tet in ("_test_pent_12tet", "_test_pent_float_ints"):
                for d in range(1, 7):
                    val = scale_degree(custom_12tet, d, root="C4")
                    self.assertIsInstance(val, str)
                self.assertEqual(
                    [scale_degree(custom_12tet, d, root="C4") for d in range(1, 7)],
                    ["C4", "D4", "E4", "G4", "A4", "C5"],
                )
                self.assertEqual(degree_shift("C4", 2, scale_name=custom_12tet, root="C4"), "E4")
        finally:
            from monochord.dsl.threads import get_session
            get_session().custom_scales.pop("_test_ji", None)
            get_session().custom_scales.pop("_test_pent_12tet", None)
            get_session().custom_scales.pop("_test_pent_float_ints", None)

    def test_register_scale_validation(self):
        # Built-in scale names cannot be overwritten
        for builtin_name in ("major", "MAJOR", "minor", "hirajoshi", "in-sen", "major pentatonic"):
            with self.subTest(builtin=builtin_name):
                with self.assertRaises(ValueError) as ctx:
                    register_scale(builtin_name, [0, 1, 2])
                self.assertIn("built-in", str(ctx.exception))
        self.assertEqual(SCALE_INTERVALS["major"], [0, 2, 4, 5, 7, 9, 11, 12])

        # Intervals must start at 0 and be strictly ascending finite numbers
        for bad_intervals, msg_part in [
            ([0, 2.5, 13, -1], "ascending"),
            ([0, 2, 2, 5], "ascending"),
            ([0, 4, 3, 7], "ascending"),
            ([2, 4, 7, 9], "start at 0"),
            ([-1, 0, 2, 4], "start at 0"),
            ([], "empty"),
            ([0], "at least 2"),
            ([0, True, 4], "finite numbers"),
            ([0, float("nan"), 4], "finite numbers"),
            ([0, float("inf"), 4], "finite numbers"),
        ]:
            with self.subTest(intervals=bad_intervals):
                with self.assertRaises(ValueError) as ctx:
                    register_scale("bad_custom_scale", bad_intervals)
                self.assertIn(msg_part, str(ctx.exception))
        self.assertNotIn("bad_custom_scale", SCALE_INTERVALS)

    def test_leading_colon_names(self):
        self.assertEqual(chord(":e3", ":minor"), chord("E3", "minor"))
        self.assertEqual(scale(":e3", ":phrygian"), scale("E3", "phrygian"))
        self.assertEqual(scale("E3", ":phrygian"), scale("E3", "phrygian"))
        self.assertEqual(scale_degree(":phrygian", 2, root=":e3"), "F3")
        self.assertEqual(scale_degree(":phrygian", 2, root=":e", octave=3), "F3")
        self.assertEqual(degree_shift(":e3", 1, ":phrygian", root=":e3"), "F3")
        self.assertEqual(midi_to_note(70, prefer=":flat"), "Bb4")
        try:
            register_scale(":my_scale", [0, 1, 4, 7])
            self.assertEqual(scale(":e3", "my_scale"), scale("E3", ":my_scale"))
            self.assertEqual(scale_degree("my_scale", 2, root=":e3"), "F3")
        finally:
            from monochord.dsl.threads import get_session
            get_session().custom_scales.pop("my_scale", None)
        with self.assertRaises(ValueError) as ctx:
            register_scale(":major", [0, 1, 2])
        self.assertIn("built-in", str(ctx.exception))
        with self.assertRaises(ValueError):
            register_scale(":", [0, 1, 2])

    def test_scale_degree_explicit_octave_override(self):
        self.assertEqual(scale_degree("major", 1, "D3"), "D3")
        self.assertEqual(scale_degree("major", 1, "D3", octave=4), "D4")
        self.assertEqual(scale_degree("major", 1, "D", octave=3), "D3")
        self.assertEqual(scale_degree("major", 1, "D"), "D4")
        self.assertAlmostEqual(scale_degree("major", 1, 50.04), 50.04, places=6)
        self.assertAlmostEqual(scale_degree("major", 1, 50.04, octave=4), 62.04, places=6)
        self.assertEqual(scale_degree("major", 5, "D3", octave=4), "A4")
        self.assertEqual(scale_degree("major", 1, 50, octave=4), 62.0)
        self.assertEqual(scale_degree("major", 1, "C-1", octave=4), "C4")
        self.assertEqual(scale_degree("major", 1, "C4", octave=-1), "C-1")
        self.assertEqual(scale_degree("major", 1, ":d3", octave=4), "D4")
        self.assertEqual(scale_degree("major", 1, "Eb3", octave=4, prefer="flat"), "Eb4")
        for bad_oct in (True, False, 4.5, "4"):
            with self.assertRaises(ValueError):
                scale_degree("major", 1, "D3", octave=bad_oct)  # type: ignore[arg-type]

    def test_play_rest_tokens_and_chord_with_rests(self):
        from monochord import fx, play, run_track, sleep, tempo_map, use_bpm
        from monochord import bus

        rest_tokens = (None, "r", ":r", "rest", ":rest", "_")
        with run_track(None, play_after=False) as s:
            use_bpm(120)
            for tok in rest_tokens:
                play(tok, release=1.0)
            self.assertEqual(len(s.backend.events), 0)
            self.assertEqual(s.clock.logical_beats, 0.0)

            sleep(2.0)
            with tempo_map([(0, 90), (4, 90)]):
                for tok in rest_tokens:
                    play(tok, release=0.5)
            self.assertEqual(len(s.backend.events), 0)

            with bus("rest_bus", fx=fx("reverb", room=0.4)):
                for tok in rest_tokens:
                    play(tok, release=0.5)
            self.assertEqual(len(s.backend.events), 0)

            # Chord containing rest tokens filters out rests and plays pitched notes
            play(["C4", ":r", "E4", None, "rest", "_"], release=0.5)
            self.assertEqual(len(s.backend.events), 2)
            self.assertAlmostEqual(s.backend.events[0].freq, note_to_hz("C4"), places=3)
            self.assertAlmostEqual(s.backend.events[1].freq, note_to_hz("E4"), places=3)

            # All-rest chord schedules no events
            play([None, ":r", "rest"], release=0.5)
            self.assertEqual(len(s.backend.events), 2)

            # Unknown extra params on a rest call still fail fast
            with self.assertRaises(TypeError):
                play(":r", bogus_param=1)



class TestToneRow(unittest.TestCase):
    def setUp(self):
        # Schoenberg's Suite for Piano, Op. 25 row
        self.row_notes = ["E4", "F4", "G4", "Db4", "Gb4", "Eb4", "Ab4", "D4", "B3", "C4", "A3", "Bb3"]
        self.row = ToneRow(self.row_notes)

    def test_validation(self):
        with self.assertRaises(ValueError):
            ToneRow([])
        short_row = ToneRow(["C4", "D4", "E4"])
        with self.assertRaises(ValueError):
            short_row.hexachord(1)
        with self.assertRaises(ValueError):
            self.row.hexachord(0)
        with self.assertRaises(ValueError):
            self.row.hexachord(3)
        with self.assertRaises(ValueError):
            self.row.hexachord(form="UNKNOWN")
        with self.assertRaises(ValueError):
            self.row.pitch_classes(form="INVALID")

    def test_prime_and_retrograde(self):
        self.assertEqual(self.row.P(0), self.row_notes)
        self.assertEqual(self.row.R(0), list(reversed(self.row_notes)))
        p2 = self.row.P(2)
        self.assertEqual(p2[0], "F#4")
        self.assertEqual(self.row.R(2), list(reversed(p2)))

    def test_inversion_and_retrograde_inversion(self):
        inv0 = self.row.I(0)
        self.assertEqual(inv0[0], "E4")
        # Inversion of E4->F4 (+1) is E4->Eb4 (-1)
        self.assertEqual(inv0[1], "D#4")
        ri0 = self.row.RI(0)
        self.assertEqual(ri0, list(reversed(inv0)))
        ri5 = self.row.RI(5)
        self.assertEqual(ri5, list(reversed(self.row.I(5))))

    def test_hexachords(self):
        h1 = self.row.hexachord(1)
        h2 = self.row.hexachord(2)
        self.assertEqual(len(h1), 6)
        self.assertEqual(len(h2), 6)
        self.assertEqual(h1 + h2, self.row_notes)
        with self.assertRaises(ValueError):
            self.row.hexachord(0)
        with self.assertRaises(ValueError):
            self.row.hexachord(3)

    def test_matrix_and_pitch_classes(self):
        pcs = self.row.pitch_classes()
        self.assertEqual(len(pcs), 12)
        self.assertEqual(pcs[0], 4)  # E is 4
        mat = self.row.matrix
        self.assertEqual(len(mat), 12)
        self.assertEqual(len(mat[0]), 12)
        self.assertEqual(mat[0], self.row_notes)
        mat_pcs = self.row.matrix_pitch_classes
        self.assertEqual(len(mat_pcs), 12)
        self.assertEqual(len(mat_pcs[0]), 12)
        self.assertEqual(mat_pcs[0], pcs)




class TestSessionScopedScalesAndIntervalLists(unittest.TestCase):
    """Priority 3.4: session-scoped register_scale() and direct interval lists."""

    def test_register_scale_is_session_scoped_and_does_not_mutate_global(self):
        from monochord.dsl.threads import Session, set_session

        builtin_keys_before = set(SCALE_INTERVALS.keys())
        sess_a = Session()
        sess_b = Session()
        prev = set_session(sess_a)
        try:
            register_scale("session_a_mode", [0, 1.5, 3.5, 7])
            self.assertNotIn("session_a_mode", SCALE_INTERVALS)
            self.assertEqual(set(SCALE_INTERVALS.keys()), builtin_keys_before)
            self.assertEqual(scale("C4", "session_a_mode"), [60.0, 61.5, 63.5, 67.0, 72.0])
            self.assertEqual(scale_degree("session_a_mode", 3, "C4"), 63.5)

            # Switching to Session B must not see Session A's custom scale
            set_session(sess_b)
            self.assertNotIn("session_a_mode", sess_b.custom_scales)
            with self.assertRaises(ValueError):
                scale("C4", "session_a_mode")
            with self.assertRaises(ValueError):
                scale_degree("session_a_mode", 1, "C4")
            with self.assertRaises(ValueError):
                degree_shift("C4", 1, scale_name="session_a_mode", root="C4")

            # Resetting Session A clears its custom scales
            set_session(sess_a)
            sess_a.reset()
            with self.assertRaises(ValueError):
                scale("C4", "session_a_mode")
        finally:
            set_session(prev)

    def test_register_scale_run_track_inheritance_and_isolation(self):
        from monochord import run_track
        from monochord.dsl.threads import Session, set_session

        outer = Session()
        prev = set_session(outer)
        try:
            # Top-level registration before run_track is inherited inside run_track
            register_scale("top_mode", [0, 1.5, 3.5, 7])

            with run_track(None, play_after=False):
                self.assertEqual(scale("C4", "top_mode"), [60.0, 61.5, 63.5, 67.0, 72.0])
                register_scale("inner_only", [0, 2, 6, 9])
                self.assertEqual(scale("C4", "inner_only"), [60.0, 62.0, 66.0, 69.0, 72.0])

            # inner_only must NOT leak back to outer or into a second run_track
            with self.assertRaises(ValueError):
                scale("C4", "inner_only")
            with run_track(None, play_after=False):
                self.assertEqual(scale("C4", "top_mode"), [60.0, 61.5, 63.5, 67.0, 72.0])
                with self.assertRaises(ValueError):
                    scale("C4", "inner_only")
        finally:
            set_session(prev)

    def test_register_scale_no_leak_across_check_script_runs(self):
        import os
        import tempfile
        from monochord.check import check_script

        with tempfile.TemporaryDirectory() as tmpdir:
            s1 = os.path.join(tmpdir, "song1.py")
            s2 = os.path.join(tmpdir, "song2.py")
            with open(s1, "w", encoding="utf-8") as f:
                f.write(
                    "from monochord import *\n"
                    "from monochord.theory import register_scale, scale_degree\n"
                    "register_scale('ephemeral_mode', [0, 1.5, 3.5, 7])\n"
                    "with run_track('render/s1.wav', play_after=False):\n"
                    "    notes = scale('C4', 'ephemeral_mode')\n"
                    "    play(scale_degree('ephemeral_mode', 2, 'C4'), release=0.5)\n"
                    "    sleep(0.5)\n"
                )
            with open(s2, "w", encoding="utf-8") as f:
                f.write(
                    "from monochord import *\n"
                    "with run_track('render/s2.wav', play_after=False):\n"
                    "    play(scale('C4', 'ephemeral_mode')[0], release=0.5)\n"
                    "    sleep(0.5)\n"
                )
            r1 = check_script(s1, analyze_audio=False)
            self.assertTrue(r1["ok"], r1.get("errors"))
            self.assertNotIn("ephemeral_mode", SCALE_INTERVALS)

            r2 = check_script(s2, analyze_audio=False)
            self.assertFalse(r2["ok"])
            self.assertTrue(
                any("Unknown scale type" in e.get("message", "") for e in r2["errors"]),
                r2["errors"],
            )

    def test_direct_interval_list_scale_and_scale_degree(self):
        from monochord.dsl.threads import Session, set_session

        intervals = [0, 1.5, 3.5, 7]
        self.assertEqual(scale("C4", intervals), [60.0, 61.5, 63.5, 67.0, 72.0])
        self.assertEqual(
            scale("C4", intervals, num_octaves=2),
            [60.0, 61.5, 63.5, 67.0, 72.0, 73.5, 75.5, 79.0, 84.0],
        )
        # Tuple intervals work identically
        self.assertEqual(scale("C4", tuple(intervals)), [60.0, 61.5, 63.5, 67.0, 72.0])

        # Multi-octave direct interval list
        multi = [0, 3.86, 7.02, 9.69, 12.0, 14.04]
        self.assertEqual(
            scale("D3", multi, num_octaves=1),
            [50.0, 53.86, 57.02, 59.69, 62.0, 64.04, 74.0],
        )

        # Compare direct interval list against registered scale in an isolated session
        sess = Session()
        prev = set_session(sess)
        try:
            register_scale("ref_micro", intervals)
            for d in range(1, 10):
                direct = scale_degree(intervals, d, root="C4")
                named = scale_degree("ref_micro", d, root="C4")
                self.assertIsInstance(direct, float)
                self.assertEqual(direct, named)
            for step in (-5, -2, -1, 0, 1, 2, 5):
                self.assertEqual(
                    degree_shift("C4", step, scale_name=intervals, root="C4"),
                    degree_shift("C4", step, scale_name="ref_micro", root="C4"),
                )
        finally:
            set_session(prev)

        # 12-TET direct interval list returns note strings on string root
        pent = [0, 2, 4, 7, 9]
        self.assertEqual(
            [scale_degree(pent, d, root="C4") for d in range(1, 7)],
            ["C4", "D4", "E4", "G4", "A4", "C5"],
        )
        self.assertEqual(degree_shift("C4", 2, scale_name=pent, root="C4"), "E4")
        with self.assertRaises(ValueError):
            scale_degree(intervals, 0, root="C4")
        with self.assertRaises(ValueError):
            scale_degree(intervals, -1, root="C4")

    def test_direct_interval_list_validation(self):
        bad_inputs = [
            [],
            ["a"],
            [0, "a"],
            [0, True, 4],
            [0, float("nan"), 4],
            [0, float("inf"), 4],
            [0],
            [1, 3, 5],
            [0, 4, 3, 7],
            [0, 2, 2, 5],
            b"major",
            None,
            42,
        ]
        for bad in bad_inputs:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    scale("C4", bad)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    scale_degree(bad, 1, root="C4")  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    degree_shift("C4", 1, scale_name=bad, root="C4")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
