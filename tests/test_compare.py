import contextlib
import io
import json
import math
import os
import re
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

from monochord import play, run_track, sleep, use_bpm, use_random_seed
from monochord.api_spec import build_api_spec
from monochord.check import check_script
from monochord.cli import main as cli_main
from monochord.compare import (
    SPECTRUM_BANDS,
    _MIX_SPECTRUM_SUGGESTION_HINTS,
    analyze_note_wav,
    compare_mix_wav,
    compare_wav,
    detect_fundamental_hz,
    fit_additive_wav,
    format_compare_report,
    format_mix_compare_report,
    parse_cli_param_tokens,
)


def _render_note_wav(path: str, note: str = "A4", synth: str = "sine", bpm: float = 120.0, **params) -> str:
    params.setdefault("amp", 0.5)
    params.setdefault("attack", 0.01)
    params.setdefault("sustain", 1.5)
    params.setdefault("release", 0.3)
    total_beats = float(params["attack"]) + float(params.get("decay", 0.0)) + float(params["sustain"]) + float(params["release"])
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        with run_track(path, play_after=False):
            use_random_seed(0)
            use_bpm(bpm)
            play(note, synth=synth, **params)
            sleep(total_beats)
    return path


class TestCompare(unittest.TestCase):
    def test_spectral_envelope_octave_bands(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref_path = _render_note_wav(
                os.path.join(tmp, "ref_saw.wav"),
                note="A3",
                synth="saw",
                sustain=1.2,
                release=0.2,
            )
            same_report = compare_wav(ref_path, synth="saw", note="A3")
            self.assertTrue(same_report["ok"])
            self.assertLess(same_report["diff"]["octave_band_mae_db"], 1.0)

            dark_report = compare_wav(ref_path, synth="saw", note="A3", params={"cutoff": 300.0})
            # High frequency octave bands (2 kHz, 4 kHz, 8 kHz) should be significantly quieter in dark synth
            self.assertLess(dark_report["diff"]["octave_bands_db"]["2000"], -10.0)
            self.assertLess(dark_report["diff"]["octave_bands_db"]["4000"], -15.0)
            self.assertLess(dark_report["diff"]["centroid_hz"], -200.0)

    def test_partials_amplitudes_and_time_slices(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref_path = _render_note_wav(
                os.path.join(tmp, "ref_add.wav"),
                note="C4",
                synth="additive",
                partials=(1.0, 0.5, 0.0, 0.25),
                partial_decay=0.0,
                inharmonicity=0.0,
                sustain=1.5,
                release=0.2,
            )
            stats = analyze_note_wav(ref_path)
            p = stats["partials"]
            self.assertAlmostEqual(p[0]["weight"], 1.0, delta=0.05)
            self.assertAlmostEqual(p[1]["weight"], 0.5, delta=0.06)
            self.assertAlmostEqual(p[2]["weight"], 0.0, delta=0.03)
            self.assertAlmostEqual(p[3]["weight"], 0.25, delta=0.05)
            self.assertEqual(len(p[0]["envelope"]), 4)
            self.assertGreater(p[0]["envelope"][0], 0.5)

    def test_partial_decay_and_inharmonicity(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref_path = _render_note_wav(
                os.path.join(tmp, "ref_bell.wav"),
                note="C4",
                synth="additive",
                partials=(1.0, 0.7, 0.5, 0.4, 0.3, 0.25),
                partial_decay=4.0,
                inharmonicity=0.002,
                sustain=1.6,
                release=0.2,
            )
            stats = analyze_note_wav(ref_path)
            self.assertAlmostEqual(stats["partial_decay"], 4.0, delta=0.8)
            self.assertAlmostEqual(stats["inharmonicity"], 0.002, delta=0.0006)
            # Higher partials must decay faster than the fundamental
            self.assertGreater(stats["partials"][4]["decay_rate"], stats["partials"][0]["decay_rate"] + 5.0)

    def test_attack_time_measurement(self):
        with tempfile.TemporaryDirectory() as tmp:
            fast_path = _render_note_wav(
                os.path.join(tmp, "fast.wav"),
                note="A4",
                synth="sine",
                attack=0.01,
                sustain=1.2,
                release=0.2,
            )
            # Compare fast reference (attack=0.01 beats = 5ms) against slow synth (attack=0.5 beats = 250ms at 120 BPM)
            report = compare_wav(
                fast_path,
                synth="sine",
                note="A4",
                params={"attack": 0.5, "sustain": 0.8, "release": 0.2},
                bpm=120.0,
            )
            self.assertLess(report["reference"]["attack_ms"], 20.0)
            self.assertGreater(report["rendered"]["attack_ms"], 150.0)
            self.assertGreater(report["diff"]["attack_ms"], 130.0)

    def test_nhr_measurement(self):
        with tempfile.TemporaryDirectory() as tmp:
            sine_path = _render_note_wav(
                os.path.join(tmp, "sine.wav"),
                note="A4",
                synth="sine",
                sustain=1.2,
                release=0.2,
            )
            report = compare_wav(sine_path, synth="noise", note="A4")
            self.assertLess(report["reference"]["nhr_db"], -20.0)
            self.assertGreater(report["rendered"]["nhr_db"], -6.0)
            self.assertGreater(report["diff"]["nhr_db"], 15.0)

    def test_vibrato_rate_and_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            vib_path = _render_note_wav(
                os.path.join(tmp, "vib.wav"),
                note="A4",
                synth="sine",
                vibrato_rate=5.5,
                vibrato_depth=0.3,
                vibrato_delay=0.1,
                sustain=2.2,
                release=0.2,
            )
            report = compare_wav(vib_path, synth="sine", note="A4")
            self.assertAlmostEqual(report["reference"]["vibrato_rate_hz"], 5.5, delta=0.6)
            self.assertAlmostEqual(report["reference"]["vibrato_depth_semitones"], 0.3, delta=0.08)
            self.assertLess(report["rendered"]["vibrato_depth_semitones"], 0.05)
            self.assertLess(report["diff"]["vibrato_depth_semitones"], -0.2)

    def test_fit_additive_and_pitch_autodetect(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref_path = _render_note_wav(
                os.path.join(tmp, "mystery_note.wav"),
                note="E4",
                synth="additive",
                partials=(1.0, 0.45, 0.15, 0.3),
                partial_decay=3.0,
                inharmonicity=0.0015,
                sustain=1.6,
                release=0.2,
            )
            out_wav = os.path.join(tmp, "fitted.wav")
            report = compare_wav(ref_path, fit="additive", output_file=out_wav)
            self.assertTrue(os.path.isfile(out_wav))
            self.assertEqual(report["note"], "E4")
            self.assertAlmostEqual(report["freq_hz"], 329.63, delta=2.0)
            self.assertEqual(report["synth"], "additive")
            self.assertEqual(report["fit_mode"], "additive")

            fit = report["fit"]
            self.assertGreaterEqual(len(fit["partials"]), 4)
            self.assertAlmostEqual(fit["partials"][0], 1.0, delta=0.05)
            self.assertAlmostEqual(fit["partials"][1], 0.45, delta=0.08)
            self.assertAlmostEqual(fit["partials"][2], 0.15, delta=0.08)
            self.assertAlmostEqual(fit["partials"][3], 0.30, delta=0.08)
            self.assertAlmostEqual(fit["partial_decay"], 3.0, delta=0.8)
            self.assertAlmostEqual(fit["inharmonicity"], 0.0015, delta=0.0006)
            self.assertIn('synth="additive"', fit["code"])

            # Rendered fitted synth should closely match reference partials
            self.assertLess(report["diff"]["partials_weight_mae"], 0.05)

            text = format_compare_report(report)
            self.assertIn("Fitted Additive Parameters (`--fit additive`)", text)
            self.assertIn("Target Synth:   additive", text)
            self.assertIn("partials", text)
            self.assertIn("partial_decay", text)
            self.assertIn("inharmonicity", text)

            # --fit modal must preserve 'modal' in report, header, section title, and snippet
            modal_report = compare_wav(ref_path, fit="modal")
            self.assertEqual(modal_report["synth"], "modal")
            self.assertEqual(modal_report["fit_mode"], "modal")
            self.assertEqual(modal_report["fit"]["synth"], "modal")
            self.assertIn('synth="modal"', modal_report["fit"]["code"])
            modal_text = format_compare_report(modal_report)
            self.assertIn("Target Synth:   modal", modal_text)
            self.assertIn("Fitted Modal Parameters (`--fit modal`)", modal_text)
            self.assertIn('synth="modal"', modal_text)
            self.assertNotIn("Tip: Run with `--fit additive`", modal_text)

            # Explicit --synth override with --fit modal keeps the explicit target synth
            override_report = compare_wav(ref_path, synth="saw", fit="modal")
            self.assertEqual(override_report["synth"], "saw")
            self.assertEqual(override_report["fit_mode"], "modal")
            self.assertEqual(override_report["fit"]["synth"], "modal")
            self.assertIn('synth="modal"', override_report["fit"]["code"])

    def test_fit_modal_non_integer_ratios_and_decay(self):
        c5_true_hz = 523.2511306011972
        target_ratios = [1.0, 2.756, 5.404, 8.933]
        target_partials = [1.0, 0.5, 0.25, 0.125]
        target_decay = [1.5, 4.0, 8.0, 14.0]
        with tempfile.TemporaryDirectory() as tmp:
            ref_path = _render_note_wav(
                os.path.join(tmp, "modal_bar_c5.wav"),
                note="C5",
                synth="modal",
                ratios=tuple(target_ratios),
                partials=tuple(target_partials),
                partial_decay=tuple(target_decay),
                attack=0.002,
                sustain=0.8,
                release=0.1,
            )

            # 1. Direct fit_additive_wav(..., mode="modal") WITHOUT note/f0_hint (autodetect f0 within ±5 cents)
            modal_fit = fit_additive_wav(ref_path, mode="modal")
            self.assertEqual(modal_fit["synth"], "modal")
            self.assertEqual(modal_fit["note"], "C5")
            cents_err = abs(1200.0 * math.log2(modal_fit["f0_hz"] / c5_true_hz))
            self.assertLessEqual(cents_err, 5.0, f"Expected f0 within ±5 cents of C5, got {modal_fit['f0_hz']} Hz ({cents_err:.2f}c)")
            self.assertEqual(len(modal_fit["ratios"]), len(target_ratios))
            for got_r, exp_r in zip(modal_fit["ratios"], target_ratios):
                self.assertAlmostEqual(got_r, exp_r, delta=0.01 * exp_r)

            self.assertEqual(len(modal_fit["partials"]), len(target_partials))
            self.assertAlmostEqual(max(modal_fit["partials"]), 1.0, places=3)
            for got_p, exp_p in zip(modal_fit["partials"], target_partials):
                self.assertAlmostEqual(got_p, exp_p, delta=0.08)

            self.assertIsInstance(modal_fit["partial_decay"], list)
            self.assertEqual(len(modal_fit["partial_decay"]), len(target_decay))
            for got_d, exp_d in zip(modal_fit["partial_decay"], target_decay):
                self.assertAlmostEqual(got_d, exp_d, delta=1.5)

            snippet = modal_fit["dsl_snippet"]
            self.assertEqual(snippet, modal_fit["code"])
            self.assertIn('"C5"', snippet)
            self.assertIn('synth="modal"', snippet)
            self.assertIn("ratios=[", snippet)
            self.assertIn("partials=[", snippet)
            self.assertIn("partial_decay=", snippet)

            # Snippet must pass monochord check with zero errors and be directly copy-pasteable
            snippet_py = os.path.join(tmp, "from_snippet.py")
            with open(snippet_py, "w", encoding="utf-8") as f:
                f.write(f"from monochord import *\n{snippet}\nsleep(0.5)\n")
            chk = check_script(snippet_py)
            self.assertTrue(chk["ok"], chk.get("errors"))
            self.assertEqual(chk["errors"], [])

            snippet_wav = os.path.join(tmp, "from_snippet.wav")
            out = io.StringIO()
            err = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                with run_track(snippet_wav, play_after=False):
                    use_random_seed(0)
                    use_bpm(120)
                    exec(snippet, {"play": play})
                    sleep(0.5)
            self.assertTrue(os.path.isfile(snippet_wav))

            # 2. compare_wav(..., fit="modal") vs compare_wav(..., fit="additive") with pitch autodetection
            add_report = compare_wav(ref_path, fit="additive")
            modal_report = compare_wav(ref_path, fit="modal")

            self.assertEqual(modal_report["note"], "C5")
            self.assertLessEqual(abs(1200.0 * math.log2(modal_report["freq_hz"] / c5_true_hz)), 5.0)
            self.assertEqual(modal_report["synth"], "modal")
            self.assertEqual(modal_report["fit_mode"], "modal")
            self.assertEqual(modal_report["fit"]["ratios"], modal_fit["ratios"])
            self.assertEqual(modal_report["fit"]["partials"], modal_fit["partials"])
            self.assertEqual(modal_report["fit"]["partial_decay"], modal_fit["partial_decay"])

            # Modal fit must lower spectrum_mae_db / octave_band_mae_db markedly compared to additive fit
            self.assertLess(modal_report["diff"]["spectrum_mae_db"], 1.0)
            self.assertGreater(add_report["diff"]["spectrum_mae_db"], 4.0)
            self.assertLess(
                modal_report["diff"]["spectrum_mae_db"],
                add_report["diff"]["spectrum_mae_db"] - 3.0,
            )

            modal_text = format_compare_report(modal_report)
            self.assertIn("Fitted Modal Parameters (`--fit modal`)", modal_text)
            self.assertIn("ratios         =", modal_text)
            self.assertIn("ratios=[", modal_text)

            # 3. End-to-end CLI `monochord compare <wav> --fit modal --json` (no --note flag)
            cli_out = io.StringIO()
            with contextlib.redirect_stdout(cli_out):
                rc = cli_main(["compare", ref_path, "--fit", "modal", "--json"])
            self.assertEqual(rc, 0)
            cli_payload = json.loads(cli_out.getvalue())
            self.assertEqual(cli_payload["note"], "C5")
            self.assertEqual(cli_payload["fit_mode"], "modal")
            self.assertEqual(cli_payload["fit"]["ratios"], modal_fit["ratios"])

            # 4. Pitch guard on 3-mode [1.0, 2.756, 5.404] C5 bar (previously mis-detected as B4)
            #    and 4-mode bar where mode 2 is louder than mode 1 (mode 1 still >= -25 dB of peak)
            for idx, (ratios_case, partials_case, decay_case) in enumerate(
                [
                    ([1.0, 2.756, 5.404], [1.0, 0.8, 0.6], [1.5, 4.0, 8.0]),
                    ([1.0, 2.756, 5.404, 8.933], [0.5, 1.0, 0.6, 0.3], [1.5, 4.0, 8.0, 14.0]),
                ]
            ):
                case_wav = _render_note_wav(
                    os.path.join(tmp, f"modal_guard_{idx}.wav"),
                    note="C5",
                    synth="modal",
                    ratios=tuple(ratios_case),
                    partials=tuple(partials_case),
                    partial_decay=tuple(decay_case),
                    attack=0.002,
                    sustain=1.6,
                    release=0.2,
                )
                rep_m = compare_wav(case_wav, fit="modal")
                rep_a = compare_wav(case_wav, fit="additive")
                self.assertEqual(rep_m["note"], "C5")
                self.assertLessEqual(
                    abs(1200.0 * math.log2(rep_m["freq_hz"] / c5_true_hz)),
                    5.0,
                )
                self.assertEqual(len(rep_m["fit"]["ratios"]), len(ratios_case))
                for got_r, exp_r in zip(rep_m["fit"]["ratios"], ratios_case):
                    self.assertAlmostEqual(got_r, exp_r, delta=0.01 * exp_r)
                self.assertLess(
                    rep_m["diff"]["spectrum_mae_db"],
                    rep_a["diff"]["spectrum_mae_db"] - 3.0,
                )

            # 5. Missing-fundamental harmonic tone with true consecutive integer harmonics (2..5)
            sr_mf = 44100
            t_mf = np.arange(int(sr_mf * 0.5), dtype=np.float64) / sr_mf
            sig_mf = (
                0.8 * np.sin(2.0 * math.pi * 440.0 * t_mf)
                + 0.6 * np.sin(2.0 * math.pi * 660.0 * t_mf)
                + 0.4 * np.sin(2.0 * math.pi * 880.0 * t_mf)
                + 0.2 * np.sin(2.0 * math.pi * 1100.0 * t_mf)
            ).tolist()
            f0_mf = detect_fundamental_hz(sig_mf, sr_mf)
            self.assertLessEqual(abs(1200.0 * math.log2(f0_mf / 220.0)), 5.0)

    def test_parse_cli_param_tokens_and_validation(self):
        parsed = parse_cli_param_tokens(
            ["brightness=0.7", "--partial-decay", "3.5", "--partials=1,0.5,0.25", "sub=2"]
        )
        self.assertEqual(
            parsed,
            {
                "brightness": 0.7,
                "partial_decay": 3.5,
                "partials": (1.0, 0.5, 0.25),
                "sub": 2,
            },
        )

        with tempfile.TemporaryDirectory() as tmp:
            ref_path = _render_note_wav(os.path.join(tmp, "ref.wav"), note="C4", synth="sine")
            # Unknown synth
            with self.assertRaises(ValueError) as ctx1:
                compare_wav(ref_path, synth="not_a_synth")
            self.assertIn("Unknown synth", str(ctx1.exception))

            # Unknown param for sine
            with self.assertRaises(TypeError) as ctx2:
                compare_wav(ref_path, synth="sine", params={"nonexistent_param": 1.0})
            self.assertIn("nonexistent_param", str(ctx2.exception))

            # Missing synth and fit
            with self.assertRaises(ValueError):
                compare_wav(ref_path)

            # Missing reference file
            with self.assertRaises(FileNotFoundError):
                compare_wav(os.path.join(tmp, "missing.wav"), synth="sine")

    def test_compare_mix_spectrum_dynamics_and_stereo_suggestions(self):
        sr = 44100
        dur = 5.0
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float64) / sr

        def write_stereo_wav(path: str, left: np.ndarray, right: np.ndarray) -> str:
            interleaved = np.empty(left.size * 2, dtype="<i2")
            interleaved[0::2] = np.clip(np.round(left * 32767.0), -32768, 32767).astype("<i2")
            interleaved[1::2] = np.clip(np.round(right * 32767.0), -32768, 32767).astype("<i2")
            with wave.open(path, "wb") as w:
                w.setnchannels(2)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(interleaved.tobytes())
            return path

        with tempfile.TemporaryDirectory() as tmp:
            # Reference mix: balanced 6-band content, dynamic swell across 5.0s, correlated low end, wide highs
            env_ref = np.where(t < 2.5, 0.25, 0.85)
            sub_sig = 0.12 * np.sin(2.0 * math.pi * 45.0 * t)
            bass_sig = 0.18 * np.sin(2.0 * math.pi * 120.0 * t)
            low_mid_sig = 0.12 * np.sin(2.0 * math.pi * 450.0 * t)
            pres_L = 0.16 * np.sin(2.0 * math.pi * 2000.0 * t)
            pres_R = 0.16 * np.cos(2.0 * math.pi * 2000.0 * t)  # 90-deg quadrature in mids/highs -> wide stereo
            bril_L = 0.18 * np.sin(2.0 * math.pi * 6000.0 * t)
            bril_R = 0.18 * np.cos(2.0 * math.pi * 6000.0 * t)
            air_sig = 0.08 * np.sin(2.0 * math.pi * 12500.0 * t)

            ref_L = env_ref * (sub_sig + bass_sig + low_mid_sig + pres_L + bril_L + air_sig)
            ref_R = env_ref * (sub_sig + bass_sig + low_mid_sig + pres_R + bril_R + air_sig)
            ref_wav = write_stereo_wav(os.path.join(tmp, "reference_mix.wav"), ref_L, ref_R)

            # Rendered mix:
            # - Flat envelope (smaller loudness_range_lu)
            # - Much hotter low_mid_250_800 (+6 dB+) and much quieter brilliance_4k_10k
            # - Out-of-phase bass (<200 Hz) and mono upper range (>=200 Hz)
            low_mid_hot = 0.48 * np.sin(2.0 * math.pi * 450.0 * t)
            bril_quiet = 0.03 * np.sin(2.0 * math.pi * 6000.0 * t)
            ren_L = 0.85 * (sub_sig + bass_sig + low_mid_hot + pres_L + bril_quiet + air_sig)
            ren_R = 0.85 * (-sub_sig - bass_sig + low_mid_hot + pres_L + bril_quiet + air_sig)
            ren_wav = write_stereo_wav(os.path.join(tmp, "rendered_mix.wav"), ren_L, ren_R)

            report = compare_mix_wav(ren_wav, ref_wav)
            self.assertTrue(report["ok"])
            self.assertEqual(report["mode"], "mix")
            self.assertEqual(
                report["note"],
                "A reference guides tonal balance; it is not a target. Don't add parts or flatten sections to match it.",
            )
            self.assertEqual(report["rendered_file"], os.path.abspath(ren_wav))
            self.assertEqual(report["reference_file"], os.path.abspath(ref_wav))

            diff = report["diff"]
            self.assertIsNotNone(diff["lufs"])
            self.assertIsNotNone(diff["max_short_term_lufs"])
            self.assertLess(diff["loudness_range_lu"], -4.0)
            self.assertNotIn("dynamic_range_db", diff)
            self.assertNotIn("dynamic_range_db", report["rendered"])
            self.assertNotIn("dynamic_range_db", report["reference"])
            self.assertLess(diff["climax_headroom_db"], -1.5)
            self.assertGreater(diff["spectrum_db"]["low_mid_250_800"], 5.0)
            self.assertLess(diff["spectrum_db"]["brilliance_4k_10k"], -8.0)
            self.assertLess(diff["stereo_correlation_low"], -1.0)
            self.assertGreater(diff["stereo_correlation_high"], 0.5)

            suggestions = report["suggestions"]
            self.assertTrue(
                any(
                    s.startswith("low_mid_250_800 is +") and "dB hotter than reference" in s
                    for s in suggestions
                ),
                f"Expected low_mid_250_800 hotter suggestion in {suggestions}",
            )
            self.assertTrue(
                any(
                    s.startswith("brilliance_4k_10k is -") and "dB quieter than reference" in s
                    for s in suggestions
                ),
                f"Expected brilliance_4k_10k quieter suggestion in {suggestions}",
            )
            self.assertTrue(
                any("loudness range (LRA)" in s for s in suggestions),
                f"Expected loudness range suggestion in {suggestions}",
            )
            self.assertTrue(
                any("low-end stereo correlation (<200 Hz)" in s for s in suggestions),
                f"Expected low-end stereo correlation suggestion in {suggestions}",
            )

            text = format_mix_compare_report(report)
            self.assertIn("Monochord Reference-Mix Comparison (`monochord compare --mix`)", text)
            self.assertIn(
                "A reference guides tonal balance; it is not a target. Don't add parts or flatten sections to match it.",
                text,
            )
            self.assertIn("Integrated LUFS", text)
            self.assertIn("Peak 3s LUFS (short-term)", text)
            self.assertIn("Loudness range (LRA)", text)
            self.assertIn("Climax headroom", text)
            self.assertIn("low_mid_250_800 is +", text)
            self.assertIn("dB hotter than reference", text)
            self.assertIn("Overall stereo correlation", text)
            self.assertIn("Low (<200 Hz) correlation", text)
            self.assertIn("High (>=200 Hz) correlation", text)
            self.assertNotIn(">2 kHz", text)

            # Identical self-comparison should produce zero diffs and no warnings/suggestions
            self_report = compare_mix_wav(ref_wav, ref_wav)
            self.assertEqual(self_report["diff"]["lufs"], 0.0)
            self.assertEqual(self_report["diff"]["max_short_term_lufs"], 0.0)
            self.assertEqual(self_report["diff"]["loudness_range_lu"], 0.0)
            self.assertEqual(self_report["diff"]["climax_headroom_db"], 0.0)
            self.assertNotIn("dynamic_range_db", self_report["diff"])
            self.assertEqual(self_report["diff"]["crest_db"], 0.0)
            self.assertEqual(self_report["diff"]["spectrum_mae_db"], 0.0)
            self.assertEqual(self_report["diff"]["stereo_correlation"], 0.0)
            self.assertEqual(self_report["suggestions"], [])
            self_text = format_mix_compare_report(self_report)
            self.assertIn("Mix closely matches reference", self_text)

    def test_compare_mix_cli_and_error_handling(self):
        sr = 44100
        t = np.arange(sr, dtype=np.float64) / sr
        sig = (0.3 * np.sin(2.0 * math.pi * 440.0 * t) * 32767.0).astype("<i2")
        stereo = np.empty(sig.size * 2, dtype="<i2")
        stereo[0::2] = sig
        stereo[1::2] = sig

        with tempfile.TemporaryDirectory() as tmp:
            ren_wav = os.path.join(tmp, "ren.wav")
            ref_wav = os.path.join(tmp, "ref.wav")
            for p in (ren_wav, ref_wav):
                with wave.open(p, "wb") as w:
                    w.setnchannels(2)
                    w.setsampwidth(2)
                    w.setframerate(sr)
                    w.writeframes(stereo.tobytes())

            # 1. Text CLI output with --mix after, before, and between WAV paths
            for argv in (
                ["compare", ren_wav, ref_wav, "--mix"],
                ["compare", "--mix", ren_wav, ref_wav],
                ["compare", ren_wav, "--mix", ref_wav],
            ):
                out = io.StringIO()
                err = io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    code = cli_main(argv)
                self.assertEqual(code, 0, msg=f"Failed for argv={argv}: {err.getvalue()}")
                self.assertIn("Monochord Reference-Mix Comparison", out.getvalue())

            # 2. JSON CLI output
            out = io.StringIO()
            err = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli_main(["compare", ren_wav, ref_wav, "--mix", "--json"])
            self.assertEqual(code, 0)
            payload = json.loads(out.getvalue())
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["mode"], "mix")
            self.assertIn("spectrum_db", payload["diff"])
            self.assertIn("suggestions", payload)

            # 3. Missing file -> exit code 2
            out = io.StringIO()
            err = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli_main(["compare", os.path.join(tmp, "missing.wav"), ref_wav, "--mix", "--json"])
            self.assertEqual(code, 2)
            err_payload = json.loads(err.getvalue())
            self.assertFalse(err_payload["ok"])

            # 4. Missing second WAV path with --mix -> exit code 1
            out = io.StringIO()
            err = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli_main(["compare", ren_wav, "--mix"])
            self.assertEqual(code, 1)
            self.assertIn("Usage: monochord compare <rendered.wav> <reference.wav> --mix", err.getvalue())

            # 5. Incompatible single-note flags (--synth / --fit) with --mix -> exit code 1
            for bad_argv in (
                ["compare", ren_wav, ref_wav, "--mix", "--synth", "saw"],
                ["compare", ren_wav, ref_wav, "--mix", "--fit", "additive"],
            ):
                out = io.StringIO()
                err = io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    code = cli_main(bad_argv)
                self.assertEqual(code, 1)
                self.assertIn("Cannot combine --mix", err.getvalue())

    def test_compare_mix_edge_cases_silent_short_mono_and_24bit(self):
        sr = 44100
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Short WAV (0.2s < 0.4s BS.1770 gate block, so lufs & max_short_term_lufs are None)
            n_short = int(sr * 0.2)
            t_short = np.arange(n_short, dtype=np.float64) / sr
            short_ren = (0.1 * np.sin(2.0 * math.pi * 440.0 * t_short) * 32767.0).astype("<i2")
            short_ref = (0.5 * np.sin(2.0 * math.pi * 440.0 * t_short) * 32767.0).astype("<i2")

            short_ren_wav = os.path.join(tmp, "short_ren.wav")
            short_ref_wav = os.path.join(tmp, "short_ref.wav")
            for p, arr in ((short_ren_wav, short_ren), (short_ref_wav, short_ref)):
                with wave.open(p, "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(sr)
                    w.writeframes(arr.tobytes())

            short_report = compare_mix_wav(short_ren_wav, short_ref_wav)
            self.assertIsNone(short_report["diff"]["lufs"])
            self.assertIsNone(short_report["diff"]["max_short_term_lufs"])
            self.assertLess(short_report["diff"]["rms_db"], -10.0)
            self.assertTrue(
                any("overall RMS level is" in s for s in short_report["suggestions"]),
                f"Expected RMS fallback suggestion for short WAV in {short_report['suggestions']}",
            )
            short_text = format_mix_compare_report(short_report)
            self.assertIn("n/a", short_text)

            # 2. Silent WAV vs non-silent WAV & silent vs silent
            silent_wav = os.path.join(tmp, "silent.wav")
            with wave.open(silent_wav, "wb") as w:
                w.setnchannels(2)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(np.zeros(n_short * 2, dtype="<i2").tobytes())

            silent_vs_ref = compare_mix_wav(silent_wav, short_ref_wav)
            self.assertEqual(len(silent_vs_ref["suggestions"]), 1)
            self.assertIn("rendered mix is silent", silent_vs_ref["suggestions"][0])

            silent_vs_silent = compare_mix_wav(silent_wav, silent_wav)
            self.assertEqual(len(silent_vs_silent["suggestions"]), 1)
            self.assertIn("both rendered and reference mixes are silent", silent_vs_silent["suggestions"][0])

            # 3. 24-bit PCM stereo WAV fallback in _analyze_mix_wav_with_meta
            pcm24_wav = os.path.join(tmp, "pcm24.wav")
            vals24 = np.clip(np.round(0.25 * np.sin(2.0 * math.pi * 440.0 * t_short) * 8388607.0), -8388608, 8388607).astype("<i4")
            raw_i4 = np.empty(n_short * 2, dtype="<i4")
            raw_i4[0::2] = vals24
            raw_i4[1::2] = vals24
            # Pack 24-bit little-endian (first 3 bytes of each 4-byte little-endian int32)
            bytes24 = raw_i4.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
            with wave.open(pcm24_wav, "wb") as w:
                w.setnchannels(2)
                w.setsampwidth(3)
                w.setframerate(sr)
                w.writeframes(bytes24)

            rep24 = compare_mix_wav(pcm24_wav, short_ref_wav)
            self.assertTrue(rep24["ok"])
            self.assertEqual(rep24["rendered"]["channels"], 2)
            self.assertEqual(rep24["reference"]["channels"], 1)

    def test_compare_mix_suggestions_only_name_api_params(self):
        from monochord.loudness import check_mix_health_advisories

        spec = build_api_spec(compact=False)
        valid_api_names = set()
        for item in list(spec["functions"]) + list(spec["synths"]) + list(spec["fx"]):
            valid_api_names.add(item["name"])
            valid_api_names.update(item.get("aliases", []))
            for p in item.get("params", []):
                valid_api_names.add(p["name"])

        def make_stats(
            *,
            lufs=-14.0,
            max_short_term_lufs=-11.0,
            loudness_range_lu=8.0,
            climax_headroom_db=5.0,
            crest_db=12.0,
            rms_db=-14.0,
            peak_db=-2.0,
            centroid_hz=1200.0,
            duration_seconds=8.0,
            band_db=-18.0,
            spectrum_overrides=None,
            stereo_correlation=0.7,
            stereo_correlation_low=0.85,
            stereo_correlation_high=0.55,
        ):
            spec_dict = {k: band_db for k, _, _ in SPECTRUM_BANDS}
            if spectrum_overrides:
                spec_dict.update(spectrum_overrides)
            return {
                "lufs": lufs,
                "max_short_term_lufs": max_short_term_lufs,
                "loudness_range_lu": loudness_range_lu,
                "climax_headroom_db": climax_headroom_db,
                "crest_db": crest_db,
                "rms_db": rms_db,
                "peak_db": peak_db,
                "centroid_hz": centroid_hz,
                "duration_seconds": duration_seconds,
                "spectrum_db": spec_dict,
                "stereo_correlation": stereo_correlation,
                "stereo_correlation_low": stereo_correlation_low,
                "stereo_correlation_high": stereo_correlation_high,
                "sample_rate": 44100,
                "channels": 2,
            }

        ref_stats = make_stats()
        scenarios = [
            # Scenario 1: all bands hot, LUFS hot, short-term LUFS extra hot, LRA narrower, crest lower,
            # low stereo corr < 0.5, negative stereo corr
            make_stats(
                lufs=-9.0,
                max_short_term_lufs=-3.0,
                loudness_range_lu=4.0,
                crest_db=8.0,
                rms_db=-9.0,
                band_db=-12.0,
                stereo_correlation=-0.2,
                stereo_correlation_low=0.2,
                stereo_correlation_high=-0.1,
            ),
            # Scenario 2: all bands cold, LUFS cold, short-term LUFS extra cold, LRA wider, crest higher,
            # low stereo corr diff >= 0.25 (while >= 0.5), narrower stereo image
            make_stats(
                lufs=-19.0,
                max_short_term_lufs=-19.0,
                loudness_range_lu=13.0,
                crest_db=17.0,
                rms_db=-19.0,
                band_db=-24.0,
                stereo_correlation=0.98,
                stereo_correlation_low=0.55,
                stereo_correlation_high=0.95,
            ),
            # Scenario 3: RMS fallback (lufs=None) hotter + wider stereo image
            make_stats(
                lufs=None,
                max_short_term_lufs=None,
                rms_db=-9.0,
                stereo_correlation=0.3,
                stereo_correlation_low=0.85,
                stereo_correlation_high=0.15,
            ),
            # Scenario 4: RMS fallback (lufs=None) quieter
            make_stats(
                lufs=None,
                max_short_term_lufs=None,
                rms_db=-19.0,
            ),
            # Scenario 5: silent rendered mix vs active reference
            make_stats(rms_db=-120.0),
        ]

        all_suggestions = []
        for hot_hint, cold_hint in _MIX_SPECTRUM_SUGGESTION_HINTS.values():
            all_suggestions.extend([hot_hint, cold_hint])

        with tempfile.TemporaryDirectory() as tmp:
            ren_wav = os.path.join(tmp, "ren.wav")
            ref_wav = os.path.join(tmp, "ref.wav")
            for p in (ren_wav, ref_wav):
                with open(p, "wb") as f:
                    f.write(b"\x00")

            for ren_stats in scenarios:
                with patch(
                    "monochord.compare._analyze_mix_wav_with_meta",
                    side_effect=[ren_stats, ref_stats],
                ):
                    report = compare_mix_wav(ren_wav, ref_wav)
                    all_suggestions.extend(report["suggestions"])

            # Scenario 6: band below -60 dB in rendered mix -> "absent by design?" instead of boost/lift
            absent_band_stats = make_stats(
                spectrum_overrides={"brilliance_4k_10k": -75.0, "air_10k_20k": -90.0}
            )
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[absent_band_stats, ref_stats],
            ):
                absent_report = compare_mix_wav(ren_wav, ref_wav)
            bril_sug = [s for s in absent_report["suggestions"] if "brilliance_4k_10k" in s]
            air_sug = [s for s in absent_report["suggestions"] if "air_10k_20k" in s]
            self.assertEqual(len(bril_sug), 1, absent_report["suggestions"])
            self.assertEqual(len(air_sug), 1, absent_report["suggestions"])
            self.assertIn("absent by design?", bril_sug[0])
            self.assertIn("absent by design?", air_sug[0])
            self.assertNotIn("lift", bril_sug[0].lower())
            self.assertNotIn("boost", bril_sug[0].lower())
            self.assertEqual(absent_report["diff"]["spectrum_mae_db"], 0.0)
            self.assertIn("2 bands", absent_report["note"])
            self.assertIn("excluded", absent_report["note"])

            # Scenario 7: duration mismatch > 2x (e.g. 60s reference vs 300s piece) -> skip LUFS, dynamics, crest
            long_ren_stats = make_stats(
                duration_seconds=300.0,
                lufs=-20.0,
                max_short_term_lufs=-18.0,
                loudness_range_lu=15.0,
                crest_db=18.0,
            )
            short_ref_stats = make_stats(duration_seconds=60.0)
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[long_ren_stats, short_ref_stats],
            ):
                dur_report = compare_mix_wav(ren_wav, ref_wav)
            dur_sugs = dur_report["suggestions"]
            self.assertTrue(
                any("not comparable across lengths" in s for s in dur_sugs),
                f"Expected duration mismatch explanation in {dur_sugs}",
            )
            for s in dur_sugs:
                self.assertNotIn("integrated loudness is", s)
                self.assertNotIn("peak 3s loudness is", s)
                self.assertNotIn("loudness range", s)
                self.assertNotIn("crest factor is", s)

        self.assertGreaterEqual(len(all_suggestions), 28)
        self.assertTrue(any(">=200 Hz" in s for s in all_suggestions), all_suggestions)
        self.assertFalse(any(">2 kHz" in s for s in all_suggestions), all_suggestions)

        # Also inspect all check_mix_health_advisories branches
        advisory_suggestions = check_mix_health_advisories(
            {
                "peak": 0.5,
                "rms_db": -14.0,
                "duration_seconds": 75.0,
                "climax_headroom_db": 1.8,
                "_loud_plateau_ratio": 0.55,
                "stereo_correlation": -0.35,
                "spectrum_db": {
                    "sub_20_60": -18.0,
                    "bass_60_250": -10.0,
                    "low_mid_250_800": -2.0,
                    "presence_800_4000": -16.0,
                    "brilliance_4k_10k": -50.0,
                    "air_10k_20k": -60.0,
                },
            },
            stems=[{"source": "stem_wide", "peak": 0.4, "rms_db": -16.0, "stereo_correlation": -0.4}],
        )
        self.assertEqual(len(advisory_suggestions), 3, advisory_suggestions)

        banned_terms = (
            "percussion",
            "cymbal",
            "hi-hat",
            "shaker",
            "breath",
            "partial",
            "layer",
            "arrangement",
            "stereo_width",
            "sub_level",
            "noise_level",
            "bus compression",
            "over-compression",
            "compression",
            "transient control",
        )
        for suggestion in all_suggestions + advisory_suggestions + absent_report["suggestions"] + dur_sugs:
            low = suggestion.lower()
            for banned in banned_terms:
                self.assertNotIn(
                    banned,
                    low,
                    msg=f"Forbidden or non-existent lever {banned!r} found in suggestion: {suggestion!r}",
                )
        for suggestion in all_suggestions:
            self.assertIsNone(
                re.search(r"`\(|'`.+?`'|`=", suggestion),
                msg=f"Mangled/fragmented backticks found in suggestion: {suggestion!r}",
            )
            backticked = re.findall(r"`([^`]+)`", suggestion)
            self.assertTrue(
                backticked,
                msg=f"Expected at least one backticked API param in suggestion: {suggestion!r}",
            )
            for span in backticked:
                tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", span)
                self.assertTrue(
                    tokens,
                    msg=f"Expected identifier inside backticked span {span!r} in suggestion: {suggestion!r}",
                )
                for token in tokens:
                    self.assertIn(
                        token,
                        valid_api_names,
                        msg=f"Backticked param {token!r} in suggestion {suggestion!r} does not exist in `monochord api`",
                    )

    def test_compare_mix_spectrum_mae_excludes_bands_at_or_below_minus_60db(self):
        def make_stats(spectrum_overrides=None, band_db=-18.0):
            spec_dict = {k: band_db for k, _, _ in SPECTRUM_BANDS}
            if spectrum_overrides:
                spec_dict.update(spectrum_overrides)
            return {
                "lufs": -14.0,
                "max_short_term_lufs": -11.0,
                "loudness_range_lu": 8.0,
                "climax_headroom_db": 5.0,
                "crest_db": 12.0,
                "rms_db": -14.0,
                "peak_db": -2.0,
                "centroid_hz": 1200.0,
                "duration_seconds": 8.0,
                "spectrum_db": spec_dict,
                "stereo_correlation": 0.7,
                "stereo_correlation_low": 0.85,
                "stereo_correlation_high": 0.55,
                "sample_rate": 44100,
                "channels": 2,
            }

        with tempfile.TemporaryDirectory() as tmp:
            ren_wav = os.path.join(tmp, "ren.wav")
            ref_wav = os.path.join(tmp, "ref.wav")
            for p in (ren_wav, ref_wav):
                with open(p, "wb") as f:
                    f.write(b"\x00")

            # 1. Two bands <= -60 dB in rendered (including exact -60.0 boundary), 4 active bands with known diffs
            ren_stats = make_stats(
                spectrum_overrides={
                    "sub_20_60": -16.0,         # +2.0 dB vs -18.0
                    "bass_60_250": -22.0,       # -4.0 dB vs -18.0
                    "low_mid_250_800": -17.0,   # +1.0 dB vs -18.0
                    "presence_800_4000": -19.0, # -1.0 dB vs -18.0
                    "brilliance_4k_10k": -60.0, # boundary <= -60 dB -> excluded
                    "air_10k_20k": -85.0,       # < -60 dB -> excluded
                }
            )
            ref_stats = make_stats()
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[ren_stats, ref_stats],
            ):
                rep = compare_mix_wav(ren_wav, ref_wav)

            # MAE over the 4 active bands: (2.0 + 4.0 + 1.0 + 1.0) / 4 = 2.0 dB
            self.assertEqual(rep["diff"]["spectrum_mae_db"], 2.0)
            self.assertIn("2 bands", rep["note"])
            self.assertIn("excluded", rep["note"])
            text = format_mix_compare_report(rep)
            self.assertIn(rep["note"], text)
            # Ensure no second MAE field was added
            mae_keys = [k for k in rep["diff"] if "mae" in k.lower()]
            self.assertEqual(mae_keys, ["spectrum_mae_db"])

            # 2. One band <= -60 dB in reference only -> excluded, singular "1 band" in note
            ref_missing_one = make_stats(spectrum_overrides={"sub_20_60": -65.0})
            ren_all_active = make_stats(spectrum_overrides={"bass_60_250": -13.0})  # +5.0 dB on 1 of 5 shared bands
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[ren_all_active, ref_missing_one],
            ):
                rep_one = compare_mix_wav(ren_wav, ref_wav)
            self.assertEqual(rep_one["diff"]["spectrum_mae_db"], 1.0)
            self.assertIn("1 band", rep_one["note"])
            self.assertNotIn("1 bands", rep_one["note"])
            self.assertIn("excluded", rep_one["note"])

            # 3. All 6 bands <= -60 dB -> spectrum_mae_db is 0.0 without ZeroDivisionError, 6 bands excluded
            all_quiet_ren = make_stats(band_db=-75.0)
            all_quiet_ref = make_stats(band_db=-80.0)
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[all_quiet_ren, all_quiet_ref],
            ):
                rep_none = compare_mix_wav(ren_wav, ref_wav)
            self.assertEqual(rep_none["diff"]["spectrum_mae_db"], 0.0)
            self.assertIn("6 bands", rep_none["note"])
            self.assertIn("excluded", rep_none["note"])

    def test_compare_mix_low_end_stereo_correlation_only_warns_when_below_ref_or_below_half(self):
        def make_stats(stereo_correlation_low=0.85):
            return {
                "lufs": -14.0,
                "max_short_term_lufs": -11.0,
                "loudness_range_lu": 8.0,
                "climax_headroom_db": 5.0,
                "crest_db": 12.0,
                "rms_db": -14.0,
                "peak_db": -2.0,
                "centroid_hz": 1200.0,
                "duration_seconds": 8.0,
                "spectrum_db": {k: -18.0 for k, _, _ in SPECTRUM_BANDS},
                "stereo_correlation": 0.7,
                "stereo_correlation_low": stereo_correlation_low,
                "stereo_correlation_high": 0.55,
                "sample_rate": 44100,
                "channels": 2,
            }

        with tempfile.TemporaryDirectory() as tmp:
            ren_wav = os.path.join(tmp, "ren.wav")
            ref_wav = os.path.join(tmp, "ref.wav")
            for p in (ren_wav, ref_wav):
                with open(p, "wb") as f:
                    f.write(b"\x00")

            # 1. Render is more mono (<200 Hz) than reference (0.997 vs 0.69) -> must NOT suggest adjusting bass pan/returns
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[make_stats(0.997), make_stats(0.69)],
            ):
                rep_more_mono = compare_mix_wav(ren_wav, ref_wav)
            low_corr_sugs = [
                s for s in rep_more_mono["suggestions"] if "low-end stereo correlation (<200 Hz)" in s
            ]
            self.assertEqual(low_corr_sugs, [])

            # 2. Render is >= 0.5 but significantly less correlated than reference (0.55 vs 0.85) -> MUST suggest
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[make_stats(0.55), make_stats(0.85)],
            ):
                rep_below_ref = compare_mix_wav(ren_wav, ref_wav)
            low_corr_sugs_below = [
                s for s in rep_below_ref["suggestions"] if "low-end stereo correlation (<200 Hz)" in s
            ]
            self.assertEqual(len(low_corr_sugs_below), 1)
            self.assertIn("differs by -0.30", low_corr_sugs_below[0])

            # 3. Render is < 0.5 even if above reference (0.45 vs 0.40) -> MUST suggest
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[make_stats(0.45), make_stats(0.40)],
            ):
                rep_below_half = compare_mix_wav(ren_wav, ref_wav)
            low_corr_sugs_half = [
                s for s in rep_below_half["suggestions"] if "low-end stereo correlation (<200 Hz)" in s
            ]
            self.assertEqual(len(low_corr_sugs_half), 1)
            self.assertIn("prevent mono bass cancellation", low_corr_sugs_half[0])

    def test_compare_mix_hotter_and_lower_crest_suggests_lowering_distortion_or_compressor_drive(self):
        def make_stats(lufs=-14.0, crest_db=15.0, rms_db=-14.0):
            return {
                "lufs": lufs,
                "max_short_term_lufs": lufs + 2.0,
                "loudness_range_lu": 8.0,
                "climax_headroom_db": 5.0,
                "crest_db": crest_db,
                "rms_db": rms_db,
                "peak_db": -1.0,
                "centroid_hz": 1200.0,
                "duration_seconds": 8.0,
                "spectrum_db": {k: -18.0 for k, _, _ in SPECTRUM_BANDS},
                "stereo_correlation": 0.7,
                "stereo_correlation_low": 0.85,
                "stereo_correlation_high": 0.55,
                "sample_rate": 44100,
                "channels": 2,
            }

        with tempfile.TemporaryDirectory() as tmp:
            ren_wav = os.path.join(tmp, "ren.wav")
            ref_wav = os.path.join(tmp, "ref.wav")
            for p in (ren_wav, ref_wav):
                with open(p, "wb") as f:
                    f.write(b"\x00")

            # Rendered is hotter (-9.8 vs -14.5 LUFS) AND lower-crest (10.6 vs 15.7 dB)
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[make_stats(lufs=-9.8, crest_db=10.6, rms_db=-10.0), make_stats(lufs=-14.5, crest_db=15.7, rms_db=-15.0)],
            ):
                rep_hot_flat = compare_mix_wav(ren_wav, ref_wav)
            sugs_text = "\n".join(rep_hot_flat["suggestions"])
            self.assertIn("`distortion`", sugs_text)
            self.assertIn("`compressor`", sugs_text)
            self.assertIn("`distort`", sugs_text)
            self.assertIn("`mix`", sugs_text)
            self.assertIn("`amp`", sugs_text)

            # Rendered is hotter (-9.8 vs -14.5 LUFS) but NOT lower-crest (15.7 vs 15.7 dB) -> only gain_db / bus(amp=)
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[make_stats(lufs=-9.8, crest_db=15.7, rms_db=-10.0), make_stats(lufs=-14.5, crest_db=15.7, rms_db=-15.0)],
            ):
                rep_hot_only = compare_mix_wav(ren_wav, ref_wav)
            sugs_hot_only = "\n".join(rep_hot_only["suggestions"])
            self.assertNotIn("`distortion`", sugs_hot_only)

    def test_compare_mix_mono_vs_stereo_stereo_vs_mono_and_mono_vs_mono(self):
        from monochord.loudness import MONO_LUFS_NOTE
        from monochord.render import render_script

        with tempfile.TemporaryDirectory() as tmp:
            sp = os.path.join(tmp, "mix_src.py")
            with open(sp, "w", encoding="utf-8") as f:
                f.write(
                    "from monochord import *\n"
                    "with run_track('ignored.wav', play_after=False, length=4, tail='cut'):\n"
                    "    use_bpm(60)\n"
                    "    play('A3', synth='saw', pan=0.0, amp=0.45, attack=0.02, sustain=3.8, release=0.1)\n"
                    "    sleep(4)\n"
                )
            mono_wav = os.path.join(tmp, "mix_1ch.wav")
            stereo_wav = os.path.join(tmp, "mix_2ch.wav")
            self.assertTrue(render_script(sp, output=mono_wav, mono=True)["ok"])
            self.assertTrue(render_script(sp, output=stereo_wav, mono=False)["ok"])

            # 1. Real WAVs: 1ch mono render vs amplitude-identical 2ch stereo reference
            rep_m_vs_s = compare_mix_wav(mono_wav, stereo_wav)
            ren_keys = list(rep_m_vs_s["rendered"].keys())
            self.assertEqual(rep_m_vs_s["rendered"]["channels"], 1)
            self.assertEqual(ren_keys[ren_keys.index("lufs") + 1], "lufs_note")
            self.assertEqual(rep_m_vs_s["rendered"]["lufs_note"], MONO_LUFS_NOTE)
            self.assertEqual(rep_m_vs_s["reference"]["channels"], 2)
            self.assertNotIn("lufs_note", rep_m_vs_s["reference"])
            self.assertAlmostEqual(rep_m_vs_s["diff"]["lufs"], -3.0, delta=0.15)
            self.assertAlmostEqual(rep_m_vs_s["diff"]["lufs_channel_adjusted"], 0.0, delta=0.15)
            # Must NOT suggest raising `gain_db` by +3 dB or widening `pan`
            self.assertEqual(rep_m_vs_s["suggestions"], [])
            txt_m_vs_s = format_mix_compare_report(rep_m_vs_s)
            self.assertIn("LUFS (channel-adjusted)", txt_m_vs_s)
            self.assertIn("3.01 LU", rep_m_vs_s["note"])

            # 2. Real WAVs: 2ch stereo render vs amplitude-identical 1ch mono reference
            rep_s_vs_m = compare_mix_wav(stereo_wav, mono_wav)
            ref_keys = list(rep_s_vs_m["reference"].keys())
            self.assertEqual(rep_s_vs_m["reference"]["channels"], 1)
            self.assertEqual(ref_keys[ref_keys.index("lufs") + 1], "lufs_note")
            self.assertNotIn("lufs_note", rep_s_vs_m["rendered"])
            self.assertAlmostEqual(rep_s_vs_m["diff"]["lufs"], 3.0, delta=0.15)
            self.assertAlmostEqual(rep_s_vs_m["diff"]["lufs_channel_adjusted"], 0.0, delta=0.15)
            self.assertEqual(rep_s_vs_m["suggestions"], [])

            # 3. Real WAVs: 1ch mono render vs 1ch mono reference
            rep_m_vs_m = compare_mix_wav(mono_wav, mono_wav)
            self.assertEqual(rep_m_vs_m["rendered"]["lufs_note"], MONO_LUFS_NOTE)
            self.assertEqual(rep_m_vs_m["reference"]["lufs_note"], MONO_LUFS_NOTE)
            self.assertNotIn("lufs_channel_adjusted", rep_m_vs_m["diff"])
            self.assertEqual(rep_m_vs_m["suggestions"], [])
            txt_m_vs_m = format_mix_compare_report(rep_m_vs_m)
            self.assertIn(MONO_LUFS_NOTE, txt_m_vs_m)

            # 4. Wide stereo reference vs 1ch mono render (and normal stereo render vs 1ch mono ref):
            #    cross-file stereo-width ("widen `pan`" / "tighten `pan`") suggestions stay suppressed,
            #    while genuine anti-phase (`< -0.2`) on a 2ch stereo render vs 1ch ref still warns!
            def make_ch_stats(channels, lufs, corr=1.0, corr_low=1.0, corr_high=1.0):
                return {
                    "lufs": lufs,
                    "max_short_term_lufs": lufs + 1.5,
                    "loudness_range_lu": 6.0,
                    "climax_headroom_db": 4.0,
                    "crest_db": 12.0,
                    "rms_db": -12.0,
                    "peak_db": -1.5,
                    "centroid_hz": 1200.0,
                    "duration_seconds": 6.0,
                    "spectrum_db": {k: -18.0 for k, _, _ in SPECTRUM_BANDS},
                    "stereo_correlation": corr,
                    "stereo_correlation_low": corr_low,
                    "stereo_correlation_high": corr_high,
                    "sample_rate": 44100,
                    "channels": channels,
                }

            # Mono render (1ch, corr=1.0) vs wide stereo ref (2ch, corr=0.25) and -6 LU quieter after +3.01 LU adjustment
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[
                    make_ch_stats(1, lufs=-23.0, corr=1.0, corr_low=1.0, corr_high=1.0),
                    make_ch_stats(2, lufs=-14.0, corr=0.25, corr_low=0.80, corr_high=0.20),
                ],
            ):
                rep_wide_ref = compare_mix_wav(mono_wav, stereo_wav)
            sugs_wr = "\n".join(rep_wide_ref["suggestions"])
            self.assertNotIn("widen `pan`", sugs_wr)
            self.assertNotIn("tighten `pan`", sugs_wr)
            self.assertIn("-6.0 LUFS quieter than reference after +3.01 LU", sugs_wr)

            # Normal wide stereo render (2ch, corr=0.55) vs 1ch mono ref (corr=1.0) -> no "tighten `pan`"
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[
                    make_ch_stats(2, lufs=-14.0, corr=0.55, corr_low=0.85, corr_high=0.50),
                    make_ch_stats(1, lufs=-17.0, corr=1.0, corr_low=1.0, corr_high=1.0),
                ],
            ):
                rep_norm_st = compare_mix_wav(stereo_wav, mono_wav)
            self.assertEqual(rep_norm_st["suggestions"], [])

            # Anti-phase stereo render (2ch, corr=-0.45 < -0.2) vs 1ch mono ref -> intrinsic anti-phase warns
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[
                    make_ch_stats(2, lufs=-14.0, corr=-0.45, corr_low=0.85, corr_high=-0.50),
                    make_ch_stats(1, lufs=-17.0, corr=1.0, corr_low=1.0, corr_high=1.0),
                ],
            ):
                rep_anti_st = compare_mix_wav(stereo_wav, mono_wav)
            self.assertEqual(len(rep_anti_st["suggestions"]), 1)
            self.assertIn("stereo correlation is negative", rep_anti_st["suggestions"][0])

    def test_compare_mix_clean_markdown_symmetric_unused_band_and_tail_suppression(self):
        # 1. Clean Markdown in _MIX_SPECTRUM_SUGGESTION_HINTS (no mangled/nested backticks)
        for band_key, (hot_hint, cold_hint) in _MIX_SPECTRUM_SUGGESTION_HINTS.items():
            for hint in (hot_hint, cold_hint):
                self.assertEqual(
                    hint.count("`") % 2,
                    0,
                    msg=f"Unbalanced backticks in {band_key}: {hint!r}",
                )
                self.assertIsNone(
                    re.search(r"`\(|'`.+?`'|`=|\(`[^`]+`=", hint),
                    msg=f"Mangled or nested backticks in {band_key}: {hint!r}",
                )

        def make_stats(rms_db=-18.5, spectrum_overrides=None, band_db=-22.0):
            spec_dict = {k: band_db for k, _, _ in SPECTRUM_BANDS}
            if spectrum_overrides:
                spec_dict.update(spectrum_overrides)
            return {
                "lufs": rms_db,
                "max_short_term_lufs": rms_db + 2.0,
                "loudness_range_lu": 6.0,
                "climax_headroom_db": 4.0,
                "crest_db": 12.0,
                "rms_db": rms_db,
                "peak_db": -2.0,
                "centroid_hz": 1000.0,
                "duration_seconds": 8.0,
                "spectrum_db": spec_dict,
                "stereo_correlation": 0.75,
                "stereo_correlation_low": 0.90,
                "stereo_correlation_high": 0.65,
                "sample_rate": 44100,
                "channels": 2,
            }

        with tempfile.TemporaryDirectory() as tmp:
            ren_wav = os.path.join(tmp, "ren.wav")
            ref_wav = os.path.join(tmp, "ref.wav")
            for p in (ren_wav, ref_wav):
                with open(p, "wb") as f:
                    f.write(b"\x00")

            # 2. Symmetric r_db <= -60.0 and s_db <= -60.0 handling:
            #    - sub_20_60 is active in rendered (-22.0 dB) and <= -60.0 in reference (-75.0 dB) ->
            #      must emit unused-band note, NOT "hotter than reference"
            #    - brilliance_4k_10k is <= -60.0 in rendered (-75.0 dB) and active in reference (-22.0 dB) ->
            #      must emit unused-band note, NOT "quieter than reference"
            #    - air_10k_20k is -58.0 dB in rendered and -75.0 dB in reference (both < -25 dB relative energy) ->
            #      must NOT report a spurious hotter delta
            ren_sym = make_stats(
                rms_db=-18.5,
                spectrum_overrides={
                    "sub_20_60": -22.0,
                    "brilliance_4k_10k": -75.0,
                    "air_10k_20k": -58.0,
                },
            )
            ref_sym = make_stats(
                rms_db=-18.5,
                spectrum_overrides={
                    "sub_20_60": -75.0,
                    "brilliance_4k_10k": -22.0,
                    "air_10k_20k": -75.0,
                },
            )
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[ren_sym, ref_sym],
            ):
                rep_sym = compare_mix_wav(ren_wav, ref_wav)

            sym_sugs = rep_sym["suggestions"]
            sub_sugs = [s for s in sym_sugs if "sub_20_60" in s]
            bril_sugs = [s for s in sym_sugs if "brilliance_4k_10k" in s]
            air_sugs = [s for s in sym_sugs if "air_10k_20k" in s]

            self.assertEqual(len(sub_sugs), 1, sym_sugs)
            self.assertIn("below -60 dB in reference mix", sub_sugs[0])
            self.assertIn("absent by design?", sub_sugs[0])
            self.assertNotIn("hotter than reference", sub_sugs[0])

            self.assertEqual(len(bril_sugs), 1, sym_sugs)
            self.assertIn("below -60 dB in rendered mix", bril_sugs[0])
            self.assertIn("absent by design?", bril_sugs[0])
            self.assertNotIn("quieter than reference", bril_sugs[0])

            self.assertEqual(air_sugs, [], f"Expected no spurious delta for -58 dB vs -75 dB tail: {air_sugs}")

            # 3. Skipping EQ suggestions when a band sits below the -25 dB relative floor in BOTH files:
            #    - Solo bell / piano mix at -18.5 dB RMS where sub_20_60 (-40.2 vs -45.3 dB) and
            #      air_10k_20k (-56.0 vs -48.0 dB) are both < -25.0 dB relative energy
            #    - Meanwhile low_mid_250_800 (-20.0 vs -25.0 dB) is active (>= -25.0 dB) and MUST still suggest EQ
            ren_tail = make_stats(
                rms_db=-18.5,
                spectrum_overrides={
                    "sub_20_60": -40.2,
                    "low_mid_250_800": -20.0,
                    "air_10k_20k": -56.0,
                },
            )
            ref_tail = make_stats(
                rms_db=-18.5,
                spectrum_overrides={
                    "sub_20_60": -45.3,
                    "low_mid_250_800": -25.0,
                    "air_10k_20k": -48.0,
                },
            )
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[ren_tail, ref_tail],
            ):
                rep_tail = compare_mix_wav(ren_wav, ref_wav)

            tail_sugs = rep_tail["suggestions"]
            self.assertEqual(
                [s for s in tail_sugs if "sub_20_60" in s or "air_10k_20k" in s],
                [],
                f"Expected no EQ suggestions on inactive (<-25 dB) bands, got: {tail_sugs}",
            )
            low_mid_sugs = [s for s in tail_sugs if "low_mid_250_800" in s]
            self.assertEqual(len(low_mid_sugs), 1, tail_sugs)
            self.assertIn("`fx('eq', mid_gain=...)`", low_mid_sugs[0])

    def test_compare_mix_low_band_hpf_advice_and_relative_noise_floor_gate(self):
        def make_stats(rms_db=-18.5, spectrum_overrides=None, band_db=-18.0):
            spec_dict = {k: band_db for k, _, _ in SPECTRUM_BANDS}
            if spectrum_overrides:
                spec_dict.update(spectrum_overrides)
            return {
                "lufs": rms_db,
                "max_short_term_lufs": rms_db + 2.0,
                "loudness_range_lu": 6.0,
                "climax_headroom_db": 4.0,
                "crest_db": 12.0,
                "rms_db": rms_db,
                "peak_db": -2.0,
                "centroid_hz": 1000.0,
                "duration_seconds": 8.0,
                "spectrum_db": spec_dict,
                "stereo_correlation": 0.75,
                "stereo_correlation_low": 0.90,
                "stereo_correlation_high": 0.65,
                "sample_rate": 44100,
                "channels": 2,
            }

        with tempfile.TemporaryDirectory() as tmp:
            ren_wav = os.path.join(tmp, "ren.wav")
            ref_wav = os.path.join(tmp, "ref.wav")
            for p in (ren_wav, ref_wav):
                with open(p, "wb") as f:
                    f.write(b"\x00")

            # 1. Both tracks have no sub-bass (both < -25 dB relative energy) differing by +6.9 dB
            #    in the noise floor (even at quiet rms_db=-18.5 / -28.0) -> must NOT emit sub_20_60 suggestion
            for rms_db in (-18.5, -28.0):
                with patch(
                    "monochord.compare._analyze_mix_wav_with_meta",
                    side_effect=[
                        make_stats(rms_db=rms_db, spectrum_overrides={"sub_20_60": -33.4}),
                        make_stats(rms_db=rms_db, spectrum_overrides={"sub_20_60": -40.3}),
                    ],
                ):
                    rep_noise = compare_mix_wav(ren_wav, ref_wav)
                sub_noise_sugs = [s for s in rep_noise["suggestions"] if "sub_20_60" in s]
                self.assertEqual(
                    sub_noise_sugs,
                    [],
                    f"Expected no sub_20_60 suggestion when both < -25 dB (rms={rms_db}), got: {sub_noise_sugs}",
                )

            # Just below the -25 dB boundary in both tracks -> still skipped
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[
                    make_stats(spectrum_overrides={"sub_20_60": -25.1}),
                    make_stats(spectrum_overrides={"sub_20_60": -35.0}),
                ],
            ):
                rep_below_floor = compare_mix_wav(ren_wav, ref_wav)
            self.assertEqual([s for s in rep_below_floor["suggestions"] if "sub_20_60" in s], [])

            # 2. Hot active sub_20_60 and bass_60_250 (>= -25 dB) recommend fx('hpf', cutoff=...)
            #    and never emit inverted "raise cutoff" advice
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[
                    make_stats(spectrum_overrides={"sub_20_60": -10.0, "bass_60_250": -9.0}),
                    make_stats(spectrum_overrides={"sub_20_60": -18.0, "bass_60_250": -17.0}),
                ],
            ):
                rep_hot_low = compare_mix_wav(ren_wav, ref_wav)
            sub_hot = [s for s in rep_hot_low["suggestions"] if s.startswith("sub_20_60 is +")]
            bass_hot = [s for s in rep_hot_low["suggestions"] if s.startswith("bass_60_250 is +")]
            self.assertEqual(len(sub_hot), 1, rep_hot_low["suggestions"])
            self.assertEqual(len(bass_hot), 1, rep_hot_low["suggestions"])
            for sug in (sub_hot[0], bass_hot[0]):
                self.assertIn("fx('hpf', cutoff=...)", sug)
                self.assertNotIn("raise cutoff", sug.replace("`", "").lower())

            # 3. Active-vs-inactive band: one track >= -25 dB (including exact -25.0 boundary)
            #    and the other < -25 dB MUST still emit a suggestion in both directions
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[
                    make_stats(spectrum_overrides={"sub_20_60": -25.0, "bass_60_250": -38.0}),
                    make_stats(spectrum_overrides={"sub_20_60": -38.0, "bass_60_250": -25.0}),
                ],
            ):
                rep_one_active = compare_mix_wav(ren_wav, ref_wav)
            sub_one = [s for s in rep_one_active["suggestions"] if s.startswith("sub_20_60 is +")]
            bass_one = [s for s in rep_one_active["suggestions"] if s.startswith("bass_60_250 is -")]
            self.assertEqual(len(sub_one), 1, rep_one_active["suggestions"])
            self.assertIn("fx('hpf', cutoff=...)", sub_one[0])
            self.assertEqual(len(bass_one), 1, rep_one_active["suggestions"])
            self.assertIn("dB quieter than reference", bass_one[0])

    def test_detect_fundamental_hz_sub_bass_and_damped_kick(self):
        from monochord.compare import detect_fundamental_hz
        from monochord.core.samples import load_sample, resolve_sample_path

        sr = 44100
        # 1. Pure C1 (32.7032 Hz) sine wave (below 35 Hz) must not snap to 2205 Hz (C#7)
        n_c1 = int(0.5 * sr)
        c1_mono = [0.8 * math.sin(2.0 * math.pi * 32.7032 * i / sr) for i in range(n_c1)]
        f_c1 = detect_fundamental_hz(c1_mono, sr)
        self.assertAlmostEqual(f_c1, 32.7032, delta=0.5)

        # 2. Bundled damped sub-bass kick must detect low-frequency fundamental (< 150 Hz), never 2205 Hz
        kick_buf = load_sample(resolve_sample_path("kick"))
        f_kick = detect_fundamental_hz(kick_buf.mono.tolist(), kick_buf.sample_rate)
        self.assertLess(f_kick, 150.0)
        self.assertGreaterEqual(f_kick, 27.5)

    def test_compare_mix_lr_balance_db_json_and_text(self):
        import copy
        import numpy as np

        sr = 44100
        n = sr // 2
        t = np.arange(n, dtype=np.float64) / sr
        sig = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)

        def write_wav(path, chs):
            n_ch = len(chs)
            inter = np.empty(n * n_ch, dtype=np.int16)
            for c, ch in enumerate(chs):
                inter[c::n_ch] = np.round(np.clip(ch, -1.0, 1.0) * 32767.0).astype(np.int16)
            with wave.open(path, "wb") as wf:
                wf.setnchannels(n_ch)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(inter.tobytes())

        with tempfile.TemporaryDirectory() as tmp:
            left_wav = os.path.join(tmp, "left.wav")
            right_wav = os.path.join(tmp, "right.wav")
            center_wav = os.path.join(tmp, "center.wav")
            mono_wav = os.path.join(tmp, "mono.wav")
            write_wav(left_wav, [sig, 0.5 * sig])
            write_wav(right_wav, [0.5 * sig, sig])
            write_wav(center_wav, [sig, sig])
            write_wav(mono_wav, [sig])

            rep = compare_mix_wav(left_wav, right_wav)
            self.assertEqual(rep["rendered"]["lr_balance_db"], -6.0)
            self.assertEqual(rep["reference"]["lr_balance_db"], 6.0)
            self.assertEqual(rep["diff"]["lr_balance_db"], -12.0)
            json.dumps(rep, allow_nan=False)

            text = format_mix_compare_report(rep)
            self.assertIn("L/R balance (R - L)", text)
            self.assertIn("-6.0 dB", text)
            self.assertIn("+6.0 dB", text)
            self.assertIn("-12.0 dB", text)

            self_rep = compare_mix_wav(left_wav, left_wav)
            self.assertEqual(self_rep["diff"]["lr_balance_db"], 0.0)
            self.assertEqual(math.copysign(1.0, self_rep["diff"]["lr_balance_db"]), 1.0)

            mono_rep = compare_mix_wav(mono_wav, center_wav)
            self.assertEqual(mono_rep["rendered"]["lr_balance_db"], 0.0)
            self.assertEqual(mono_rep["reference"]["lr_balance_db"], 0.0)
            self.assertEqual(mono_rep["diff"]["lr_balance_db"], 0.0)

            # Explicit lr_balance_db=None, -0.0, and missing keys must not crash compare_mix_wav or format_mix_compare_report
            rep_none = copy.deepcopy(rep)
            rep_none["rendered"]["lr_balance_db"] = None
            rep_none["reference"]["lr_balance_db"] = -0.0
            rep_none["diff"]["lr_balance_db"] = None
            txt_none = format_mix_compare_report(rep_none)
            self.assertIn("L/R balance (R - L)", txt_none)
            self.assertNotIn("-0.0 dB", txt_none)

            rep_missing = copy.deepcopy(rep)
            rep_missing["rendered"].pop("lr_balance_db", None)
            rep_missing["reference"].pop("lr_balance_db", None)
            rep_missing["diff"].pop("lr_balance_db", None)
            txt_missing = format_mix_compare_report(rep_missing)
            self.assertIn("L/R balance (R - L)", txt_missing)

            stats_none_ren = copy.deepcopy(rep["rendered"])
            stats_none_ref = copy.deepcopy(rep["reference"])
            stats_none_ren["lr_balance_db"] = None
            stats_none_ref["lr_balance_db"] = -0.0
            with patch(
                "monochord.compare._analyze_mix_wav_with_meta",
                side_effect=[stats_none_ren, stats_none_ref],
            ):
                rep_patched = compare_mix_wav(left_wav, right_wav)
            self.assertEqual(rep_patched["diff"]["lr_balance_db"], 0.0)
            self.assertEqual(math.copysign(1.0, rep_patched["diff"]["lr_balance_db"]), 1.0)

    def test_compare_mix_cli_json_lr_balance_db_pairs(self):
        """CLI `monochord compare <rendered.wav> <reference.wav> --mix --json` across centered, left, right, and mono WAV pairs."""
        sr = 44100
        n = sr // 2  # 0.5 s (fast)
        t = np.arange(n, dtype=np.float64) / sr
        sig = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)

        def write_wav(path, chs):
            n_ch = len(chs)
            inter = np.empty(n * n_ch, dtype=np.int16)
            for c, ch in enumerate(chs):
                inter[c::n_ch] = np.round(np.clip(ch, -1.0, 1.0) * 32767.0).astype(np.int16)
            with wave.open(path, "wb") as wf:
                wf.setnchannels(n_ch)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(inter.tobytes())

        def reject_nonfinite(tok: str):
            raise ValueError(f"Non-RFC8259 token in JSON: {tok}")

        with tempfile.TemporaryDirectory() as tmp:
            wavs = {
                "center": os.path.join(tmp, "center.wav"),
                "left": os.path.join(tmp, "left.wav"),
                "right": os.path.join(tmp, "right.wav"),
                "mono": os.path.join(tmp, "mono.wav"),
            }
            write_wav(wavs["center"], [sig, sig])
            write_wav(wavs["left"], [sig, 0.5 * sig])
            write_wav(wavs["right"], [0.5 * sig, sig])
            write_wav(wavs["mono"], [sig])

            pairs = [
                ("center", "center", 0.0, 0.0, 0.0),
                ("left", "center", -6.0, 0.0, -6.0),
                ("right", "center", 6.0, 0.0, 6.0),
                ("left", "right", -6.0, 6.0, -12.0),
                ("right", "left", 6.0, -6.0, 12.0),
                ("mono", "center", 0.0, 0.0, 0.0),
                ("mono", "left", 0.0, -6.0, 6.0),
                ("mono", "mono", 0.0, 0.0, 0.0),
            ]
            for ren_key, ref_key, exp_ren, exp_ref, exp_diff in pairs:
                with self.subTest(rendered=ren_key, reference=ref_key):
                    out_buf = io.StringIO()
                    err_buf = io.StringIO()
                    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                        rc = cli_main(["compare", wavs[ren_key], wavs[ref_key], "--mix", "--json"])
                    self.assertEqual(rc, 0, err_buf.getvalue())
                    self.assertEqual(err_buf.getvalue(), "")
                    raw = out_buf.getvalue()
                    data = json.loads(raw, parse_constant=reject_nonfinite)
                    self.assertTrue(data["ok"])
                    self.assertEqual(data["mode"], "mix")
                    self.assertEqual(data["rendered"]["lr_balance_db"], exp_ren)
                    self.assertEqual(data["reference"]["lr_balance_db"], exp_ref)
                    self.assertEqual(data["diff"]["lr_balance_db"], exp_diff)
                    for v, exp in (
                        (data["rendered"]["lr_balance_db"], exp_ren),
                        (data["reference"]["lr_balance_db"], exp_ref),
                        (data["diff"]["lr_balance_db"], exp_diff),
                    ):
                        if exp == 0.0:
                            self.assertEqual(math.copysign(1.0, v), 1.0)
                    # Re-serializes cleanly as strict RFC 8259 JSON
                    json.dumps(data, allow_nan=False)

            # Plain text CLI mode also includes L/R balance row
            txt_buf = io.StringIO()
            with contextlib.redirect_stdout(txt_buf):
                rc_txt = cli_main(["compare", wavs["left"], wavs["right"], "--mix"])
            self.assertEqual(rc_txt, 0)
            txt = txt_buf.getvalue()
            self.assertIn("L/R balance (R - L)", txt)
            self.assertIn("-6.0 dB", txt)
            self.assertIn("+6.0 dB", txt)
            self.assertIn("-12.0 dB", txt)

    def test_compare_missing_flag_and_modal_tip_messages(self):
        """Missing-flag error mentions additive|modal and --synth modal tip recommends --fit modal."""
        with tempfile.TemporaryDirectory() as tmp:
            ref_path = _render_note_wav(
                os.path.join(tmp, "ref_a4.wav"),
                note="A4",
                synth="sine",
                sustain=0.4,
                release=0.1,
            )

            # 1. Missing --synth / --fit error mentions additive|modal
            with self.assertRaises(ValueError) as ctx:
                compare_wav(ref_path)
            self.assertIn("additive|modal", str(ctx.exception))

            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc_no_flags = cli_main(["compare", ref_path])
            self.assertEqual(rc_no_flags, 1)
            self.assertIn("additive|modal", err_buf.getvalue())

            err_missing_ref = io.StringIO()
            with contextlib.redirect_stderr(err_missing_ref):
                rc_no_ref = cli_main(["compare"])
            self.assertEqual(rc_no_ref, 1)
            self.assertIn("additive|modal", err_missing_ref.getvalue())

            # 2. --synth modal tip prints --fit modal (not --fit additive)
            modal_cmp = compare_wav(ref_path, synth="modal", note="A4")
            modal_txt = format_compare_report(modal_cmp)
            self.assertIn("Tip: Run with `--fit modal` to extract", modal_txt)
            self.assertIn('synth="modal"', modal_txt)
            self.assertNotIn("Tip: Run with `--fit additive`", modal_txt)

            # 3. --synth additive and other synths still print --fit additive
            add_cmp = compare_wav(ref_path, synth="additive", note="A4")
            add_txt = format_compare_report(add_cmp)
            self.assertIn("Tip: Run with `--fit additive` to extract", add_txt)
            self.assertIn('synth="additive"', add_txt)

            saw_cmp = compare_wav(ref_path, synth="saw", note="A4")
            saw_txt = format_compare_report(saw_cmp)
            self.assertIn("Tip: Run with `--fit additive` to extract", saw_txt)


if __name__ == "__main__":
    unittest.main()
