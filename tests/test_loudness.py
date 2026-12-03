import json
import math
import os
import struct
import tempfile
import unittest
import wave

import numpy as np

from monochord.api_spec import build_api_spec
from monochord.loudness import (
    _AudioTelemetryAccumulator,
    analyze_audio,
    analyze_pcm,
    analyze_wav,
)


def _write_pcm16_wav(path: str, channels: list, fs: int = 44100) -> None:
    _write_wav(path, channels, fmt="pcm16", fs=fs)


def _write_wav(path: str, channels: list, fmt: str = "pcm16", fs: int = 44100) -> None:
    n_ch = len(channels)
    n = len(channels[0])
    if fmt == "pcm16":
        inter = np.empty(n * n_ch, dtype="<i2")
        for c, ch in enumerate(channels):
            inter[c::n_ch] = np.round(np.clip(ch, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(path, "wb") as wf:
            wf.setnchannels(n_ch)
            wf.setsampwidth(2)
            wf.setframerate(fs)
            wf.writeframes(inter.tobytes())
        return

    if fmt == "pcm24":
        inter = np.empty(n * n_ch, dtype="<i4")
        for c, ch in enumerate(channels):
            inter[c::n_ch] = np.round(np.clip(ch, -1.0, 1.0) * 8388607.0).astype("<i4")
        raw_u8 = inter.view(np.uint8).reshape(-1, 4)[:, :3]
        data_bytes = np.ascontiguousarray(raw_u8).tobytes()
        format_tag = 1
        bits_per_sample = 24
    elif fmt == "float32":
        inter = np.empty(n * n_ch, dtype="<f4")
        for c, ch in enumerate(channels):
            inter[c::n_ch] = np.asarray(ch, dtype="<f4")
        data_bytes = inter.tobytes()
        format_tag = 3
        bits_per_sample = 32
    else:
        raise ValueError(f"Unsupported test WAV format: {fmt!r}")

    bytes_per_sample = bits_per_sample // 8
    block_align = n_ch * bytes_per_sample
    byte_rate = fs * block_align
    fmt_body = struct.pack("<HHIIHH", format_tag, n_ch, fs, byte_rate, block_align, bits_per_sample)
    fmt_chunk = b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body
    pad = b"\x00" if (len(data_bytes) % 2 == 1) else b""
    data_chunk = b"data" + struct.pack("<I", len(data_bytes)) + data_bytes + pad
    riff = b"RIFF" + struct.pack("<I", 4 + len(fmt_chunk) + len(data_chunk)) + b"WAVE"
    with open(path, "wb") as f:
        f.write(riff + fmt_chunk + data_chunk)


class TestLRBalanceDb(unittest.TestCase):
    def test_centered_left_right_hard_pan_mono_silent_and_streaming_parity(self):
        fs = 44100
        n = fs // 2  # 0.5 s (fast)
        t = np.arange(n, dtype=np.float64) / fs
        sig = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
        zeros = np.zeros(n, dtype=np.float64)

        def stream_stereo(ch_l: np.ndarray, ch_r: np.ndarray, chunk: int = 137):
            acc = _AudioTelemetryAccumulator(fs, channels=2, lufs=False)
            for s in range(0, len(ch_l), chunk):
                acc.feed_stereo(ch_l[s : s + chunk], ch_r[s : s + chunk])
            return acc.finalize()

        def pcm_stereo(ch_l: np.ndarray, ch_r: np.ndarray):
            inter = np.empty(2 * len(ch_l), dtype=np.int16)
            inter[0::2] = np.round(np.clip(ch_l, -1.0, 1.0) * 32767.0).astype(np.int16)
            inter[1::2] = np.round(np.clip(ch_r, -1.0, 1.0) * 32767.0).astype(np.int16)
            return analyze_pcm(inter, channels=2, fs=fs, lufs=False)

        cases = [
            ("centered", sig, sig, 0.0),
            ("left_heavy_2_to_1", sig, 0.5 * sig, -6.0),
            ("right_heavy_1_to_2", 0.5 * sig, sig, 6.0),
            ("hard_left", sig, zeros, -60.0),
            ("hard_right", zeros, sig, 60.0),
            ("silent", zeros, zeros, 0.0),
            ("near_zero_neg_rounds_pos_zero", sig, 0.999 * sig, 0.0),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            for label, ch_l, ch_r, expected in cases:
                wav_path = os.path.join(tmp, f"{label}.wav")
                _write_pcm16_wav(wav_path, [ch_l, ch_r], fs=fs)
                for mode, stats in (
                    ("batch", analyze_audio([ch_l, ch_r], fs, lufs=False)),
                    ("stream", stream_stereo(ch_l, ch_r)),
                    ("pcm", pcm_stereo(ch_l, ch_r)),
                    ("wav", analyze_wav(wav_path, lufs=False)),
                ):
                    with self.subTest(case=label, mode=mode):
                        val = stats["lr_balance_db"]
                        self.assertEqual(val, expected)
                        self.assertTrue(math.isfinite(val))
                        if expected == 0.0:
                            # Never -0.0
                            self.assertEqual(math.copysign(1.0, val), 1.0)
                        json.dumps(stats, allow_nan=False)

            # Mono (1-channel) -> always 0.0
            mono_wav = os.path.join(tmp, "mono.wav")
            _write_pcm16_wav(mono_wav, [sig], fs=fs)
            for mode, stats in (
                ("batch_mono", analyze_audio([sig], fs, lufs=False)),
                ("wav_mono", analyze_wav(mono_wav, lufs=False)),
            ):
                with self.subTest(case="mono", mode=mode):
                    self.assertEqual(stats["lr_balance_db"], 0.0)
                    self.assertEqual(math.copysign(1.0, stats["lr_balance_db"]), 1.0)

    def test_clamping_empty_subfloor_and_nonfinite(self):
        fs = 44100
        n = 4096
        t = np.arange(n, dtype=np.float64) / fs
        sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)

        # Extreme ratio (> 60 dB) clamps cleanly to [-60.0, +60.0]
        st_l = analyze_audio([sig, 1e-5 * sig], fs, lufs=False)
        st_r = analyze_audio([1e-5 * sig, sig], fs, lufs=False)
        self.assertEqual(st_l["lr_balance_db"], -60.0)
        self.assertEqual(st_r["lr_balance_db"], 60.0)

        # Sub-floor signal (<= 1e-6 RMS) -> 0.0
        tiny = 5e-7 * np.sin(2.0 * np.pi * 440.0 * t)
        st_tiny = analyze_audio([tiny, np.zeros_like(tiny)], fs, lufs=False)
        self.assertEqual(st_tiny["lr_balance_db"], 0.0)

        # Empty (0 frames) -> 0.0
        st_empty = analyze_audio([np.zeros(0), np.zeros(0)], fs, lufs=False)
        self.assertEqual(st_empty["lr_balance_db"], 0.0)

        # Non-finite samples -> finite 0.0 (never NaN/Inf), invariant across chunk boundaries
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            # Single-chunk buffer
            bad = sig.copy()
            bad[10] = bad_val
            st_bad = analyze_audio([bad, 0.5 * sig], fs, lufs=False)
            self.assertEqual(st_bad["lr_balance_db"], 0.0)
            self.assertTrue(math.isfinite(st_bad["lr_balance_db"]))

            # Multi-chunk buffer (> 32768 frames) with non-finite value in a later chunk:
            # batch analyze_audio and streaming with various chunk sizes must all return 0.0
            n_long = 50000
            t_long = np.arange(n_long, dtype=np.float64) / fs
            long_l = 0.5 * np.sin(2.0 * np.pi * 440.0 * t_long)
            long_r = 0.25 * np.sin(2.0 * np.pi * 440.0 * t_long)
            long_l[45000] = bad_val
            st_long_batch = analyze_audio([long_l, long_r], fs, lufs=False)
            self.assertEqual(st_long_batch["lr_balance_db"], 0.0)
            for chunk_sz in (1024, 4096, 20000):
                acc_nf = _AudioTelemetryAccumulator(fs, channels=2, lufs=False)
                for s in range(0, n_long, chunk_sz):
                    acc_nf.feed_stereo(long_l[s : s + chunk_sz], long_r[s : s + chunk_sz])
                self.assertEqual(acc_nf.finalize()["lr_balance_db"], 0.0)

        # Streaming with interleaved feed_zeros matches batch
        pad = np.zeros(2000, dtype=np.float64)
        full_l = np.concatenate([pad, sig, pad])
        full_r = np.concatenate([pad, 0.5 * sig, pad])
        acc = _AudioTelemetryAccumulator(fs, channels=2, lufs=False)
        acc.feed_zeros(2000)
        acc.feed_stereo(sig[:1000], 0.5 * sig[:1000])
        acc.feed_stereo(sig[1000:], 0.5 * sig[1000:])
        acc.feed_zeros(2000)
        self.assertEqual(
            acc.finalize()["lr_balance_db"],
            analyze_audio([full_l, full_r], fs, lufs=False)["lr_balance_db"],
        )

    def test_wav_formats_pcm16_pcm24_float32_mono_and_intermediate_ratios(self):
        """Verify lr_balance_db across pcm16/pcm24/float32 stereo and mono WAVs, analyze_pcm, analyze_audio, and intermediate pan ratios."""
        fs = 44100
        n = 8192  # ~0.186 s, fast and exact
        t = np.arange(n, dtype=np.float64) / fs
        sig = 0.35 * np.sin(2.0 * np.pi * 440.0 * t)
        sqrt2 = math.sqrt(2.0)
        gain_1_5db = 10.0 ** (1.5 / 20.0)

        stereo_cases = [
            ("centered_1_1", sig, sig, 0.0),
            ("left_sqrt2_1", sqrt2 * sig, sig, -3.0),
            ("right_1_sqrt2", sig, sqrt2 * sig, 3.0),
            ("left_1_5db", gain_1_5db * sig, sig, -1.5),
            ("right_1_5db", sig, gain_1_5db * sig, 1.5),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            for label, ch_l, ch_r, expected in stereo_cases:
                st_audio = analyze_audio([ch_l, ch_r], fs, lufs=False)
                inter_16 = np.empty(2 * n, dtype=np.int16)
                inter_16[0::2] = np.round(np.clip(ch_l, -1.0, 1.0) * 32767.0).astype(np.int16)
                inter_16[1::2] = np.round(np.clip(ch_r, -1.0, 1.0) * 32767.0).astype(np.int16)
                st_pcm = analyze_pcm(inter_16, channels=2, fs=fs, lufs=False)

                checks = [("analyze_audio", st_audio), ("analyze_pcm", st_pcm)]
                for fmt in ("pcm16", "pcm24", "float32"):
                    wav_path = os.path.join(tmp, f"{label}_{fmt}.wav")
                    _write_wav(wav_path, [ch_l, ch_r], fmt=fmt, fs=fs)
                    checks.append((f"wav_{fmt}", analyze_wav(wav_path, lufs=False)))

                for mode, stats in checks:
                    with self.subTest(case=label, mode=mode):
                        val = stats["lr_balance_db"]
                        self.assertEqual(val, expected)
                        if expected == 0.0:
                            self.assertEqual(math.copysign(1.0, val), 1.0)
                        json.dumps(stats, allow_nan=False)

            # Unclipped > 0 dBFS float32 WAV (L=0.75, R=1.5 -> +6.0 dB)
            hot_l = 0.75 * np.sin(2.0 * np.pi * 440.0 * t)
            hot_r = 1.50 * np.sin(2.0 * np.pi * 440.0 * t)
            hot_wav = os.path.join(tmp, "hot_float32.wav")
            _write_wav(hot_wav, [hot_l, hot_r], fmt="float32", fs=fs)
            st_hot = analyze_wav(hot_wav, lufs=False)
            self.assertGreater(st_hot["peak"], 1.45)
            self.assertEqual(st_hot["lr_balance_db"], 6.0)
            json.dumps(st_hot, allow_nan=False)

            # Mono (1-channel) WAVs across pcm16, pcm24, float32, analyze_pcm, and analyze_audio -> +0.0
            mono_pcm16 = np.round(np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
            mono_checks = [
                ("analyze_audio_mono", analyze_audio([sig], fs, lufs=False)),
                ("analyze_pcm_mono", analyze_pcm(mono_pcm16, channels=1, fs=fs, lufs=False)),
            ]
            for fmt in ("pcm16", "pcm24", "float32"):
                m_wav = os.path.join(tmp, f"mono_{fmt}.wav")
                _write_wav(m_wav, [sig], fmt=fmt, fs=fs)
                mono_checks.append((f"wav_mono_{fmt}", analyze_wav(m_wav, lufs=False)))
            for mode, stats in mono_checks:
                with self.subTest(case="mono", mode=mode):
                    val = stats["lr_balance_db"]
                    self.assertEqual(val, 0.0)
                    self.assertEqual(math.copysign(1.0, val), 1.0)
                    json.dumps(stats, allow_nan=False)

    def test_inverted_polarity_and_quadrature_orthogonality(self):
        """L == -R has stereo_correlation == -1.0 yet lr_balance_db == 0.0 (balance and correlation are orthogonal)."""
        fs = 44100
        n = 16384  # ~0.37 s (multiple 4096-sample FFT frames for split-band correlation)
        t = np.arange(n, dtype=np.float64) / fs
        sig_mid = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
        sig_low = 0.4 * np.sin(2.0 * np.pi * 80.0 * t)
        sig_quad = 0.4 * np.cos(2.0 * np.pi * 440.0 * t)

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Equal-amplitude inverted polarity (L == -R): corr == -1.0, lr_balance_db == +0.0
            for label, s, check_low in (("mid_440hz", sig_mid, False), ("low_80hz", sig_low, True)):
                ch_l, ch_r = s, -s
                inter_16 = np.empty(2 * n, dtype=np.int16)
                inter_16[0::2] = np.round(np.clip(ch_l, -1.0, 1.0) * 32767.0).astype(np.int16)
                inter_16[1::2] = np.round(np.clip(ch_r, -1.0, 1.0) * 32767.0).astype(np.int16)

                acc = _AudioTelemetryAccumulator(fs, channels=2, lufs=False)
                for off in range(0, n, 1024):
                    acc.feed_stereo(ch_l[off : off + 1024], ch_r[off : off + 1024])

                results = [
                    ("analyze_audio", analyze_audio([ch_l, ch_r], fs, lufs=False)),
                    ("stream", acc.finalize()),
                    ("analyze_pcm", analyze_pcm(inter_16, channels=2, fs=fs, lufs=False)),
                ]
                for fmt in ("pcm16", "pcm24", "float32"):
                    wav_path = os.path.join(tmp, f"inv_{label}_{fmt}.wav")
                    _write_wav(wav_path, [ch_l, ch_r], fmt=fmt, fs=fs)
                    results.append((f"wav_{fmt}", analyze_wav(wav_path, lufs=False)))

                for mode, st in results:
                    with self.subTest(case=f"inv_{label}", mode=mode):
                        self.assertAlmostEqual(st["stereo_correlation"], -1.0, places=3)
                        if check_low:
                            self.assertLessEqual(st["stereo_correlation_low"], -0.99)
                        else:
                            self.assertEqual(st["stereo_correlation_low"], 1.0)
                            self.assertEqual(st["stereo_correlation_high"], -1.0)
                        self.assertEqual(st["lr_balance_db"], 0.0)
                        self.assertEqual(math.copysign(1.0, st["lr_balance_db"]), 1.0)

            # 2. Asymmetric inverted polarity (L = sig, R = -sqrt(2) * sig): corr == -1.0, lr_balance_db == +3.0
            st_asym = analyze_audio([sig_mid, -math.sqrt(2.0) * sig_mid], fs, lufs=False)
            self.assertAlmostEqual(st_asym["stereo_correlation"], -1.0, places=3)
            self.assertEqual(st_asym["lr_balance_db"], 3.0)

            # 3. Quadrature (90-degree phase shift, L = sin, R = cos): corr ~= 0.0, lr_balance_db == +0.0
            st_quad = analyze_audio([sig_mid, sig_quad], fs, lufs=False)
            self.assertAlmostEqual(st_quad["stereo_correlation"], 0.0, delta=0.02)
            self.assertEqual(st_quad["lr_balance_db"], 0.0)
            self.assertEqual(math.copysign(1.0, st_quad["lr_balance_db"]), 1.0)

    def test_api_spec_documents_lr_balance_db(self):
        spec = build_api_spec(compact=False)
        self.assertIn("lr_balance_db", spec["units"])
        self.assertIn("R - L", spec["units"]["lr_balance_db"])

    def test_midrange_200_to_2000hz_covered_by_stereo_correlation_high_and_no_bin_gap(self):
        """Quickfix 5: 200-2000 Hz midrange belongs to stereo_correlation_high (>= 200 Hz) with zero gap/overlap at 200 Hz."""
        from monochord.check import check_script
        from monochord.loudness import _StereoCorrelationAccumulator, _get_fft_plan
        from monochord.render import render_script

        # 1. Exact FFT bin partition check across sample rates (including fs=40960 where bin 20 is exact 200.0 Hz)
        for fs_check in (16000, 32000, 40960, 44100, 48000, 96000):
            plan = _get_fft_plan(fs_check, 4096)
            freqs = np.fft.rfftfreq(4096, 1.0 / fs_check)
            low_sl = plan["low_slice"]
            high_sl = plan["high_slice"]
            # Bin 0 (DC) is excluded; every AC bin 1..n_bins-1 is in strictly one of low_slice or high_slice
            self.assertEqual(low_sl.start, 1, fs_check)
            self.assertEqual(low_sl.stop, high_sl.start, fs_check)
            self.assertEqual(high_sl.stop, plan["n_bins"], fs_check)
            self.assertTrue(np.all(freqs[low_sl] < 200.0), fs_check)
            self.assertTrue(np.all(freqs[high_sl] >= 200.0), fs_check)

        # 2. Hard-panned midrange (E4 ~329.63 Hz L / A4 440.0 Hz R) and phase-inverted 440 Hz across all analyzers
        fs = 44100
        n = 16384
        t = np.arange(n, dtype=np.float64) / fs
        fade = np.ones(n, dtype=np.float64)
        ramp = 512
        fade[:ramp] = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp, dtype=np.float64) / ramp)
        fade[-ramp:] = fade[:ramp][::-1]

        e4_l = 0.4 * fade * np.sin(2.0 * np.pi * 329.627557 * t)
        a4_r = 0.4 * fade * np.sin(2.0 * np.pi * 440.0 * t)

        def collect_modes(tmp_dir: str, prefix: str, ch_l: np.ndarray, ch_r: np.ndarray):
            inter = np.empty(2 * len(ch_l), dtype=np.int16)
            inter[0::2] = np.round(np.clip(ch_l, -1.0, 1.0) * 32767.0).astype(np.int16)
            inter[1::2] = np.round(np.clip(ch_r, -1.0, 1.0) * 32767.0).astype(np.int16)

            tel_acc = _AudioTelemetryAccumulator(fs, channels=2, lufs=False)
            corr_acc = _StereoCorrelationAccumulator(fs)
            for off in range(0, len(ch_l), 1024):
                sl_l = ch_l[off : off + 1024]
                sl_r = ch_r[off : off + 1024]
                tel_acc.feed_stereo(sl_l, sl_r)
                corr_acc.feed_stereo(sl_l, sl_r)
            c_all, c_low, c_high = corr_acc.finalize()
            wav_path = os.path.join(tmp_dir, f"{prefix}.wav")
            _write_wav(wav_path, [ch_l, ch_r], fmt="pcm16", fs=fs)
            return [
                ("analyze_audio", analyze_audio([ch_l, ch_r], fs, lufs=False)),
                ("telemetry_acc", tel_acc.finalize()),
                (
                    "stereo_corr_acc",
                    {
                        "stereo_correlation": c_all,
                        "stereo_correlation_low": c_low,
                        "stereo_correlation_high": c_high,
                    },
                ),
                ("analyze_pcm", analyze_pcm(inter, channels=2, fs=fs, lufs=False)),
                ("analyze_wav", analyze_wav(wav_path, lufs=False)),
            ]

        with tempfile.TemporaryDirectory() as tmp:
            # 2a. Hard-panned E4 L / A4 R: low == 1.0 (no energy < 200 Hz), high ~ 0.0 (NOT 1.0), overall ~ 0.0
            for mode, st in collect_modes(tmp, "e4_a4", e4_l, a4_r):
                with self.subTest(case="hard_panned_e4_a4", mode=mode):
                    self.assertEqual(st["stereo_correlation_low"], 1.0)
                    self.assertAlmostEqual(st["stereo_correlation_high"], 0.0, delta=0.02)
                    self.assertAlmostEqual(st["stereo_correlation"], 0.0, delta=0.02)

            # 2b. Phase-inverted 440 Hz (R = -L): low == 1.0, high == -1.0 (NOT 1.0), overall == -1.0
            a4_inv_l = a4_r
            a4_inv_r = -a4_r
            for mode, st in collect_modes(tmp, "inv_440", a4_inv_l, a4_inv_r):
                with self.subTest(case="inverted_440", mode=mode):
                    self.assertEqual(st["stereo_correlation_low"], 1.0)
                    self.assertEqual(st["stereo_correlation_high"], -1.0)
                    self.assertEqual(st["stereo_correlation"], -1.0)

            # 3. End-to-end DSL agreement across `check --audio`, `render` (stereo), and `channels=1` (pre-folddown)
            for ch in (2, 1):
                script_path = os.path.join(tmp, f"e4_a4_ch{ch}.py")
                with open(script_path, "w", encoding="utf-8") as f:
                    f.write(
                        "from monochord import *\n"
                        f"with run_track('ignored.wav', play_after=False, channels={ch}):\n"
                        "    use_bpm(120)\n"
                        "    play('E4', synth='sine', attack=0.05, sustain=0.7, release=0.05, amp=0.4, pan=-1.0)\n"
                        "    play('A4', synth='sine', attack=0.05, sustain=0.7, release=0.05, amp=0.4, pan=1.0)\n"
                        "    sleep(0.8)\n"
                    )
                chk = check_script(script_path, analyze_audio=True)
                out_wav = os.path.join(tmp, f"e4_a4_ch{ch}.wav")
                ren = render_script(script_path, output=out_wav, no_backup=True, no_midi=True)
                self.assertTrue(chk["ok"], chk)
                self.assertTrue(ren["ok"], ren)
                for rep_name, rep in (("check", chk), ("render", ren)):
                    tr = rep["tracks"][0]
                    with self.subTest(channels=ch, report=rep_name):
                        self.assertEqual(tr["stereo_correlation_low"], 1.0)
                        self.assertAlmostEqual(tr["stereo_correlation_high"], 0.0, delta=0.02)
                        self.assertAlmostEqual(tr["stereo_correlation"], 0.0, delta=0.02)
                for k in ("stereo_correlation", "stereo_correlation_low", "stereo_correlation_high"):
                    self.assertEqual(chk["tracks"][0][k], ren["tracks"][0][k], f"ch={ch} {k}")


if __name__ == "__main__":
    unittest.main()
