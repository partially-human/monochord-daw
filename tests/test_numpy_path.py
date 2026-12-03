"""Tests for numpy synthesis primitives, dependencies, and full render benchmark."""

import math
import os
import unittest

import numpy as np

from monochord.backend.base import SampleEvent
from monochord.backend.native.engine import (
    _SampleVoice,
    _eval_exp_env_list,
    _eval_linear_env_list,
    _eval_voice_gains_list,
    _lowpass_np,
    _lowpass_stereo_np,
    _lowpass_time_varying_stereo_np,
)
from monochord.backend.native.oscillators import Oscillator
from monochord.core.samples import resolve_sample_path


def _ref_lowpass_scalar(x, alpha: float, state: float):
    r = 1.0 - alpha
    out = np.empty(len(x), dtype=np.float64)
    s = float(state)
    for i, val in enumerate(x):
        s = r * s + alpha * float(val)
        out[i] = s
    return out, s


def _ref_eval_linear_env(pts, f_start: int, n: int):
    num_pts = len(pts)
    if num_pts == 1:
        return np.full(n, float(pts[0][1]), dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    t_first, v_first = pts[0]
    t_last, v_last = pts[-1]
    seg = 0
    for i in range(n):
        f_idx = float(f_start + i)
        if f_idx <= t_first:
            while seg + 1 < num_pts and pts[seg + 1][0] <= f_idx:
                seg += 1
            out[i] = pts[seg][1] if seg > 0 else v_first
        elif f_idx >= t_last:
            out[i] = v_last
        else:
            while seg + 1 < num_pts and pts[seg + 1][0] <= f_idx:
                seg += 1
            t0, v0 = pts[seg]
            t1, v1 = pts[seg + 1]
            if t1 <= t0:
                out[i] = v1
            else:
                frac = (f_idx - t0) / (t1 - t0)
                out[i] = v0 + frac * (v1 - v0)
    return out


def _ref_eval_exp_env(pts, f_start: int, n: int):
    num_pts = len(pts)
    if num_pts == 1:
        return np.full(n, float(pts[0][1]), dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    t_first, v_first = pts[0]
    t_last, v_last = pts[-1]
    seg = 0
    for i in range(n):
        f_idx = float(f_start + i)
        if f_idx <= t_first:
            while seg + 1 < num_pts and pts[seg + 1][0] <= f_idx:
                seg += 1
            out[i] = pts[seg][1] if seg > 0 else v_first
        elif f_idx >= t_last:
            out[i] = v_last
        else:
            while seg + 1 < num_pts and pts[seg + 1][0] <= f_idx:
                seg += 1
            t0, v0 = pts[seg]
            t1, v1 = pts[seg + 1]
            if t1 <= t0 or abs(v1 - v0) <= 1e-12:
                out[i] = v1
            elif v0 > 0.0 and v1 > 0.0:
                frac = (f_idx - t0) / (t1 - t0)
                out[i] = v0 * ((v1 / v0) ** frac)
            else:
                frac = (f_idx - t0) / (t1 - t0)
                out[i] = v0 + frac * (v1 - v0)
    return out


class TestNumpyParity(unittest.TestCase):

    def test_noise_is_in_range(self):
        out = Oscillator("noise", 440, 44100).render_array(5000)
        self.assertEqual(len(out), 5000)
        self.assertTrue(-1.0 <= out.min() and out.max() < 1.0)

    def test_lowpass_np_matches_scalar_across_cutoffs_and_blocks(self):
        sr = 44100
        rng = np.random.default_rng(7)
        total_frames = 4096 * 3 + 317
        x_l = rng.uniform(-0.9, 0.9, total_frames)
        x_r = rng.uniform(-0.9, 0.9, total_frames)

        for fc in (50.0, 1500.0, 4500.0, 12000.0, 18000.0):
            alpha = 1.0 - math.exp(-2.0 * math.pi * fc / sr)
            ref_l, ref_state_l = _ref_lowpass_scalar(x_l, alpha, 0.15)
            ref_r, ref_state_r = _ref_lowpass_scalar(x_r, alpha, -0.25)

            # Single contiguous call
            got_l, got_state_l = _lowpass_np(x_l, alpha, 0.15)
            self.assertLess(float(np.max(np.abs(got_l - ref_l))), 1e-13, f"fc={fc}")
            self.assertAlmostEqual(got_state_l, ref_state_l, places=13)

            # Block-by-block across 4096-frame boundaries (mono & stereo)
            blk_l = np.empty(total_frames, dtype=np.float64)
            st_l = 0.15
            st_sl, st_sr = 0.15, -0.25
            blk_sl = np.empty(total_frames, dtype=np.float64)
            blk_sr = np.empty(total_frames, dtype=np.float64)
            for i in range(0, total_frames, 4096):
                seg_l = x_l[i:i + 4096]
                seg_r = x_r[i:i + 4096]
                yl, st_l = _lowpass_np(seg_l, alpha, st_l)
                blk_l[i:i + len(seg_l)] = yl
                ysl, ysr, st_sl, st_sr = _lowpass_stereo_np(seg_l, seg_r, alpha, st_sl, st_sr)
                blk_sl[i:i + len(seg_l)] = ysl
                blk_sr[i:i + len(seg_r)] = ysr

            self.assertLess(float(np.max(np.abs(blk_l - ref_l))), 1e-13, f"block mono fc={fc}")
            self.assertLess(float(np.max(np.abs(blk_sl - ref_l))), 1e-13, f"block stereo L fc={fc}")
            self.assertLess(float(np.max(np.abs(blk_sr - ref_r))), 1e-13, f"block stereo R fc={fc}")
            self.assertAlmostEqual(st_sl, ref_state_l, places=13)
            self.assertAlmostEqual(st_sr, ref_state_r, places=13)

        # Edge cases: empty, alpha <= 0, alpha >= 1
        empty_out, empty_st = _lowpass_np(np.empty(0, dtype=np.float64), 0.5, 0.42)
        self.assertEqual(len(empty_out), 0)
        self.assertEqual(empty_st, 0.42)
        zero_out, zero_st = _lowpass_np(x_l[:16], 0.0, 0.33)
        np.testing.assert_allclose(zero_out, 0.33, rtol=0, atol=1e-15)
        self.assertEqual(zero_st, 0.33)
        one_out, one_st = _lowpass_np(x_l[:16], 1.0, 0.33)
        np.testing.assert_allclose(one_out, x_l[:16], rtol=0, atol=1e-15)
        self.assertAlmostEqual(one_st, float(x_l[15]), places=15)

    def test_vectorized_envelopes_match_reference(self):
        cases = [
            [(100.0, 0.75)],
            [(0.0, 0.0), (50.0, 1.0), (150.0, 0.3), (300.0, 0.8)],
            # Duplicate breakpoint times at start, middle, and end (step changes)
            [(0.0, 0.1), (0.0, 0.9), (60.0, 0.9), (60.0, 0.2), (120.0, 0.5), (120.0, 0.0)],
            # Non-integer frame times and negative/zero values
            [(12.5, -0.4), (12.5, 0.6), (88.25, 0.0), (140.75, 0.85)],
            # All points at identical timestamp
            [(25.0, 0.2), (25.0, 0.7)],
        ]
        for pts in cases:
            for f_start, n in ((-20, 200), (0, 64), (50, 120), (250, 80), (0, 0)):
                got_lin = np.asarray(_eval_linear_env_list(pts, f_start, n), dtype=np.float64)
                ref_lin = _ref_eval_linear_env(pts, f_start, n)
                np.testing.assert_allclose(got_lin, ref_lin, rtol=0, atol=1e-13)

                got_exp = np.asarray(_eval_exp_env_list(pts, f_start, n), dtype=np.float64)
                ref_exp = _ref_eval_exp_env(pts, f_start, n)
                np.testing.assert_allclose(got_exp, ref_exp, rtol=0, atol=1e-12)

        # Positive exponential sweep (typical cutoff / step envelope)
        exp_pts = [(0.0, 80.0), (0.0, 200.0), (100.0, 6400.0), (100.0, 1200.0), (250.0, 1200.0), (400.0, 300.0)]
        for f_start in (-10, 0, 75, 100, 350):
            got = np.asarray(_eval_exp_env_list(exp_pts, f_start, 128), dtype=np.float64)
            ref = _ref_eval_exp_env(exp_pts, f_start, 128)
            np.testing.assert_allclose(got, ref, rtol=0, atol=1e-11)

    def test_eval_voice_gains_matches_constant_power_law(self):
        amp_pts = [(0.0, 0.2), (50.0, 0.9), (100.0, 0.4)]
        pan_pts = [(0.0, -1.5), (50.0, 0.0), (100.0, 1.5)]  # includes clamping outside [-1, 1]

        # Both amp_env and pan_env active
        gl, gr = _eval_voice_gains_list(amp_pts, pan_pts, 0.5, 0.0, -10, 130)
        amps_ref = _ref_eval_linear_env(amp_pts, -10, 130)
        pans_ref = np.clip(_ref_eval_linear_env(pan_pts, -10, 130), -1.0, 1.0)
        ang_ref = (pans_ref + 1.0) * (math.pi / 4.0)
        np.testing.assert_allclose(gl, np.cos(ang_ref) * amps_ref, rtol=0, atol=1e-13)
        np.testing.assert_allclose(gr, np.sin(ang_ref) * amps_ref, rtol=0, atol=1e-13)

        # Only amp_env active
        gl_a, gr_a = _eval_voice_gains_list(amp_pts, None, 0.5, -0.25, 0, 100)
        ang_static = (-0.25 + 1.0) * (math.pi / 4.0)
        amps_100 = _ref_eval_linear_env(amp_pts, 0, 100)
        np.testing.assert_allclose(gl_a, amps_100 * math.cos(ang_static), rtol=0, atol=1e-13)
        np.testing.assert_allclose(gr_a, amps_100 * math.sin(ang_static), rtol=0, atol=1e-13)

        # Only pan_env active
        gl_p, gr_p = _eval_voice_gains_list(None, pan_pts, 0.65, 0.0, 0, 100)
        pans_100 = np.clip(_ref_eval_linear_env(pan_pts, 0, 100), -1.0, 1.0)
        ang_100 = (pans_100 + 1.0) * (math.pi / 4.0)
        np.testing.assert_allclose(gl_p, 0.65 * np.cos(ang_100), rtol=0, atol=1e-13)
        np.testing.assert_allclose(gr_p, 0.65 * np.sin(ang_100), rtol=0, atol=1e-13)

    def test_sample_voice_cutoff_env_accuracy_and_block_continuity(self):
        sr = 44100
        rng = np.random.default_rng(99)
        n = 4096 * 2 + 500
        x_l = rng.uniform(-0.8, 0.8, n)
        x_r = rng.uniform(-0.8, 0.8, n)
        fcs = _eval_exp_env_list([(0.0, 120.0), (3000.0, 8500.0), (7000.0, 450.0)], 0, n)

        # Compare _lowpass_time_varying_stereo_np against exact sample-by-sample recurrence
        ref_l = np.empty(n, dtype=np.float64)
        ref_r = np.empty(n, dtype=np.float64)
        lp_l, lp_r = 0.1, -0.1
        two_pi_over_sr = -2.0 * math.pi / float(sr)
        for i in range(n):
            a_cur = 1.0 - math.exp(two_pi_over_sr * float(fcs[i]))
            lp_l += a_cur * (float(x_l[i]) - lp_l)
            lp_r += a_cur * (float(x_r[i]) - lp_r)
            ref_l[i] = lp_l
            ref_r[i] = lp_r

        got_l, got_r, st_l, st_r = _lowpass_time_varying_stereo_np(x_l, x_r, fcs, sr, 0.1, -0.1)
        self.assertLess(float(np.max(np.abs(got_l - ref_l))), 1e-13)
        self.assertLess(float(np.max(np.abs(got_r - ref_r))), 1e-13)
        self.assertAlmostEqual(st_l, lp_l, places=13)
        self.assertAlmostEqual(st_r, lp_r, places=13)

        # End-to-end _SampleVoice block continuity across 4096-frame boundaries with cutoff_env + amp_env + pan_env
        sp = resolve_sample_path("loop_amen")
        ev = SampleEvent(
            sample_path=sp,
            start_time=0.0,
            amp=0.7,
            pan=0.0,
            rate=1.0,
            loop=True,
            attack=0.01,
            decay=0.05,
            sustain=0.35,
            release=0.1,
            sustain_level=0.8,
            cutoff_env=[(0.0, 250.0), (0.15, 6000.0), (0.4, 700.0)],
            amp_env=[(0.0, 0.2), (0.2, 0.9), (0.45, 0.3)],
            pan_env=[(0.0, -0.7), (0.25, 0.7), (0.5, 0.0)],
        )
        sv_full = _SampleVoice(ev, 0, sr)
        total = sv_full.total_frames
        self.assertGreater(total, 4096 * 4)

        full_l = np.zeros(total, dtype=np.float64)
        full_r = np.zeros(total, dtype=np.float64)
        sv_full.mix_into(full_l, full_r, 0)

        sv_chunk = _SampleVoice(ev, 0, sr)
        chunk_l = np.zeros(total, dtype=np.float64)
        chunk_r = np.zeros(total, dtype=np.float64)
        for blk_start in range(0, total, 4096):
            blk_len = min(4096, total - blk_start)
            bl = np.zeros(blk_len, dtype=np.float64)
            br = np.zeros(blk_len, dtype=np.float64)
            sv_chunk.mix_into(bl, br, blk_start)
            chunk_l[blk_start:blk_start + blk_len] = bl
            chunk_r[blk_start:blk_start + blk_len] = br

        self.assertLess(float(np.max(np.abs(full_l - chunk_l))), 1e-13)
        self.assertLess(float(np.max(np.abs(full_r - chunk_r))), 1e-13)

        # Also verify rate_env block continuity across 4096-frame boundaries
        ev_rate = SampleEvent(
            sample_path=sp,
            start_time=0.0,
            amp=0.7,
            pan=0.0,
            rate=1.0,
            loop=True,
            attack=0.01,
            decay=0.05,
            sustain=0.35,
            release=0.1,
            sustain_level=0.8,
            cutoff_env=[(0.0, 250.0), (0.15, 6000.0), (0.4, 700.0)],
            rate_env=[(0.0, 0.9), (0.25, 1.15), (0.5, 1.0)],
        )
        svr_full = _SampleVoice(ev_rate, 0, sr)
        r_total = svr_full.total_frames
        r_full_l = np.zeros(r_total, dtype=np.float64)
        r_full_r = np.zeros(r_total, dtype=np.float64)
        svr_full.mix_into(r_full_l, r_full_r, 0)

        svr_chunk = _SampleVoice(ev_rate, 0, sr)
        r_chunk_l = np.zeros(r_total, dtype=np.float64)
        r_chunk_r = np.zeros(r_total, dtype=np.float64)
        for blk_start in range(0, r_total, 4096):
            blk_len = min(4096, r_total - blk_start)
            bl = np.zeros(blk_len, dtype=np.float64)
            br = np.zeros(blk_len, dtype=np.float64)
            svr_chunk.mix_into(bl, br, blk_start)
            r_chunk_l[blk_start:blk_start + blk_len] = bl
            r_chunk_r[blk_start:blk_start + blk_len] = br

        self.assertLess(float(np.max(np.abs(r_full_l - r_chunk_l))), 5e-12)
        self.assertLess(float(np.max(np.abs(r_full_r - r_chunk_r))), 5e-12)

    @unittest.skipUnless(
        os.environ.get("MONOCHORD_FULL_BENCHMARK"),
        "Full benchmark only runs when MONOCHORD_FULL_BENCHMARK is set",
    )
    def test_render_speed_target(self):
        import tempfile
        import time
        from monochord.render import render_script

        is_full = os.environ.get("MONOCHORD_FULL_BENCHMARK") == "1"
        notes_per_thread = 500 if is_full else 125
        beats = 480 if is_full else 60
        max_allowed_sec = 60.0 if is_full else 8.0

        script_code = f"""from monochord import *

with run_track('bench.wav'):
    use_bpm(120)

    @in_thread(name='lead')
    def t1():
        with fx('reverb', room=0.7, mix=0.3):
            for i in range({notes_per_thread}):
                play(60 + (i % 12), release=0.4, amp=0.2)
                sleep({beats} / {notes_per_thread})

    @in_thread(name='chords')
    def t2():
        with fx('reverb', room=0.8, mix=0.3):
            for i in range({notes_per_thread}):
                play(48 + (i % 7), release=0.5, amp=0.2)
                sleep({beats} / {notes_per_thread})

    @in_thread(name='arp')
    def t3():
        with fx('reverb', room=0.6, mix=0.25):
            for i in range({notes_per_thread}):
                play(72 + (i % 8), release=0.3, amp=0.2)
                sleep({beats} / {notes_per_thread})
"""
        with tempfile.TemporaryDirectory() as td:
            song_path = os.path.join(td, "song.py")
            with open(song_path, "w") as f:
                f.write(script_code)
            out_wav = os.path.join(td, "out.wav")
            stems_dir = os.path.join(td, "stems")

            t0 = time.time()
            rep = render_script(song_path, output=out_wav, stems_dir=stems_dir)
            elapsed = time.time() - t0

            self.assertTrue(rep["ok"], rep)
            track = rep["tracks"][0]
            self.assertEqual(track["notes"], notes_per_thread * 3)
            self.assertEqual(len(track["stems"]), 3)
            self.assertLess(elapsed, max_allowed_sec)

    def test_default_dependencies_include_numpy(self):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        pyproject = os.path.join(repo_root, "pyproject.toml")
        with open(pyproject, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("numpy>=1.20.0", content)
        # Verify it is in dependencies list
        self.assertRegex(content, r"dependencies\s*=\s*\[[^\]]*numpy>=1\.20\.0")

    def test_vectorized_fx_scalar_parity_and_block_continuity(self):
        from monochord.backend.native.fx import (
            BitcrusherFX,
            BodyFX,
            EQFX,
            FilterFX,
            FlangerFX,
            SlicerFX,
            VowelFX,
        )

        sr = 44100
        rng = np.random.default_rng(12345)
        total = 4096 * 3
        in_l = rng.uniform(-0.8, 0.8, size=total)
        in_r = rng.uniform(-0.8, 0.8, size=total)

        # 1. SlicerFX (square, sine, tri, saw) scalar parity + block continuity
        for wave in (0, 1, 2, 3):
            fx_vec = SlicerFX(sr, phase=0.17, pulse_width=0.35, wave=wave, mix=0.75, amp=0.9)
            out_l, out_r = fx_vec.process(in_l, in_r, total)

            inc = fx_vec.phase_inc
            pw = fx_vec.pulse_width
            mix = fx_vec.mix
            dry = 1.0 - mix
            amp = fx_vec.amp
            ref_l = np.empty(total, dtype=np.float64)
            ref_r = np.empty(total, dtype=np.float64)
            for i in range(total):
                frac = (i * inc) % 1.0
                if wave == 0:
                    mod = 1.0 if frac < pw else 0.0
                elif wave == 1:
                    mod = 0.5 + 0.5 * math.cos(2.0 * math.pi * frac)
                elif wave == 2:
                    mod = abs(2.0 * frac - 1.0)
                else:
                    mod = 1.0 - frac
                ref_l[i] = (dry * in_l[i] + mix * in_l[i] * mod) * amp
                ref_r[i] = (dry * in_r[i] + mix * in_r[i] * mod) * amp
            self.assertLess(float(np.max(np.abs(out_l - ref_l))), 1e-12)
            self.assertLess(float(np.max(np.abs(out_r - ref_r))), 1e-12)

            fx_blk = SlicerFX(sr, phase=0.17, pulse_width=0.35, wave=wave, mix=0.75, amp=0.9)
            blk_l = np.concatenate([fx_blk.process(in_l[i : i + 4096], in_r[i : i + 4096], 4096)[0] for i in range(0, total, 4096)])
            self.assertLess(float(np.max(np.abs(out_l - blk_l))), 1e-12)

        # 2. BitcrusherFX scalar parity + block continuity (both aligned and prime chunks)
        bc_vec = BitcrusherFX(sr, bits=6.0, sample_rate=6300.0, mix=0.8, amp=0.95)
        bc_l, bc_r = bc_vec.process(in_l, in_r, total)
        step = bc_vec.step
        q = bc_vec.levels
        inv_q = 1.0 / q
        mix = bc_vec.mix
        dry = 1.0 - mix
        amp = bc_vec.amp
        cnt = 0
        hl = hr = 0.0
        ref_l = np.empty(total, dtype=np.float64)
        ref_r = np.empty(total, dtype=np.float64)
        for i in range(total):
            if cnt % step == 0:
                hl = round(float(in_l[i]) * q) * inv_q
                hr = round(float(in_r[i]) * q) * inv_q
            cnt += 1
            ref_l[i] = (dry * in_l[i] + mix * hl) * amp
            ref_r[i] = (dry * in_r[i] + mix * hr) * amp
        self.assertLess(float(np.max(np.abs(bc_l - ref_l))), 1e-12)
        self.assertLess(float(np.max(np.abs(bc_r - ref_r))), 1e-12)

        bc_blk = BitcrusherFX(sr, bits=6.0, sample_rate=6300.0, mix=0.8, amp=0.95)
        chunks_l = []
        idx = 0
        while idx < total:
            c = min(1013, total - idx)
            cl, _ = bc_blk.process(in_l[idx : idx + c], in_r[idx : idx + c], c)
            chunks_l.append(cl)
            idx += c
        self.assertLess(float(np.max(np.abs(bc_l - np.concatenate(chunks_l)))), 1e-12)

        # 3. FlangerFX scalar parity + block continuity
        fl_vec = FlangerFX(sr, phase=0.8, depth=0.003, delay=0.002, decay=0.55, mix=0.6, amp=0.9)
        fl_l, fl_r = fl_vec.process(in_l, in_r, total)
        buf_len = fl_vec.buf_len
        buf_l = [0.0] * buf_len
        buf_r = [0.0] * buf_len
        w = 0
        lfo = 0.0
        lfo_inc = fl_vec.lfo_inc
        base_d = fl_vec.base_delay
        mod_d = fl_vec.mod_depth
        fb = fl_vec.decay
        mix = fl_vec.mix
        dry = 1.0 - mix
        amp = fl_vec.amp
        ref_l = np.empty(total, dtype=np.float64)
        ref_r = np.empty(total, dtype=np.float64)
        for i in range(total):
            lfo = i * lfo_inc
            d_l_s = base_d + mod_d * (0.5 + 0.5 * math.sin(lfo))
            d_r_s = base_d + mod_d * (0.5 + 0.5 * math.cos(lfo))
            idx_l = w - d_l_s
            i0_l = int(math.floor(idx_l))
            f_l = idx_l - i0_l
            dl = (1.0 - f_l) * buf_l[i0_l % buf_len] + f_l * buf_l[(i0_l + 1) % buf_len]
            idx_r = w - d_r_s
            i0_r = int(math.floor(idx_r))
            f_r = idx_r - i0_r
            dr = (1.0 - f_r) * buf_r[i0_r % buf_len] + f_r * buf_r[(i0_r + 1) % buf_len]
            xl = float(in_l[i])
            xr = float(in_r[i])
            buf_l[w] = xl + fb * dl
            buf_r[w] = xr + fb * dr
            ref_l[i] = (dry * xl + mix * dl) * amp
            ref_r[i] = (dry * xr + mix * dr) * amp
            w = (w + 1) % buf_len
        self.assertLess(float(np.max(np.abs(fl_l - ref_l))), 1e-12)
        self.assertLess(float(np.max(np.abs(fl_r - ref_r))), 1e-12)

        fl_blk = FlangerFX(sr, phase=0.8, depth=0.003, delay=0.002, decay=0.55, mix=0.6, amp=0.9)
        blk_l = np.concatenate([fl_blk.process(in_l[i : i + 4096], in_r[i : i + 4096], 4096)[0] for i in range(0, total, 4096)])
        self.assertLess(float(np.max(np.abs(fl_l - blk_l))), 1e-12)

        # 4. FilterFX (lpf, hpf, bpf, static and cutoff_end sweep) scalar parity + block continuity
        for mode in ("lpf", "hpf", "bpf"):
            for cutoff_end in (None, 4200.0):
                ff_vec = FilterFX(sr, mode=mode, cutoff=450.0, cutoff_end=cutoff_end, res=0.75, mix=0.85, amp=0.9)
                if cutoff_end is not None:
                    ff_vec.set_duration_frames(total)
                out_l, out_r = ff_vec.process(in_l, in_r, total)

                g, k, denom = ff_vec.g, ff_vec.k, ff_vec.denom
                mix = ff_vec.mix
                dry = 1.0 - mix
                amp = ff_vec.amp
                s1_l = s2_l = s1_r = s2_r = 0.0
                ref_l = np.empty(total, dtype=np.float64)
                ref_r = np.empty(total, dtype=np.float64)
                for i in range(total):
                    if cutoff_end is not None:
                        p = min(1.0, i / total)
                        fc = min(0.49 * sr, max(10.0, 450.0 + (cutoff_end - 450.0) * p))
                        g_cur = math.tan(math.pi * fc / sr)
                        denom_cur = 1.0 + g_cur * (g_cur + k)
                    else:
                        g_cur, denom_cur = g, denom
                    xl, xr = float(in_l[i]), float(in_r[i])
                    v1_l = (g_cur * (xl - s2_l) + s1_l) / denom_cur
                    v2_l = s2_l + g_cur * v1_l
                    v3_l = xl - k * v1_l - v2_l
                    s1_l = 2.0 * v1_l - s1_l
                    s2_l = 2.0 * v2_l - s2_l
                    v1_r = (g_cur * (xr - s2_r) + s1_r) / denom_cur
                    v2_r = s2_r + g_cur * v1_r
                    v3_r = xr - k * v1_r - v2_r
                    s1_r = 2.0 * v1_r - s1_r
                    s2_r = 2.0 * v2_r - s2_r
                    fl_v = v2_l if mode == "lpf" else (v3_l if mode == "hpf" else v1_l)
                    fr_v = v2_r if mode == "lpf" else (v3_r if mode == "hpf" else v1_r)
                    ref_l[i] = (dry * xl + mix * fl_v) * amp
                    ref_r[i] = (dry * xr + mix * fr_v) * amp
                self.assertLess(float(np.max(np.abs(out_l - ref_l))), 1e-12)
                self.assertLess(float(np.max(np.abs(out_r - ref_r))), 1e-12)

                ff_blk = FilterFX(sr, mode=mode, cutoff=450.0, cutoff_end=cutoff_end, res=0.75, mix=0.85, amp=0.9)
                if cutoff_end is not None:
                    ff_blk.set_duration_frames(total)
                blk_l = np.concatenate([ff_blk.process(in_l[i : i + 4096], in_r[i : i + 4096], 4096)[0] for i in range(0, total, 4096)])
                self.assertLess(float(np.max(np.abs(out_l - blk_l))), 1e-12)

        # 4b. FilterFX slope=24 (2-stage Butterworth SVF) scalar parity + exact 4096-frame block continuity
        k1_bw = 2.0 * math.sin(3.0 * math.pi / 8.0)
        k2_bw = 2.0 * math.sin(math.pi / 8.0)
        for mode in ("lpf", "hpf"):
            for cutoff_end in (None, 4200.0):
                ff24 = FilterFX(sr, mode=mode, cutoff=450.0, cutoff_end=cutoff_end, slope=24, mix=0.85, amp=0.9)
                if cutoff_end is not None:
                    ff24.set_duration_frames(total)
                out24_l, out24_r = ff24.process(in_l, in_r, total)

                g_s = ff24.g
                d1_s = 1.0 + g_s * (g_s + k1_bw)
                d2_s = 1.0 + g_s * (g_s + k2_bw)
                mix, dry, amp = ff24.mix, 1.0 - ff24.mix, ff24.amp
                s1_l = s2_l = s1_r = s2_r = 0.0
                s1b_l = s2b_l = s1b_r = s2b_r = 0.0
                ref24_l = np.empty(total, dtype=np.float64)
                ref24_r = np.empty(total, dtype=np.float64)
                for i in range(total):
                    if cutoff_end is not None:
                        p = min(1.0, i / total)
                        fc = min(0.49 * sr, max(10.0, 450.0 + (cutoff_end - 450.0) * p))
                        g_cur = math.tan(math.pi * fc / sr)
                        d1_cur = 1.0 + g_cur * (g_cur + k1_bw)
                        d2_cur = 1.0 + g_cur * (g_cur + k2_bw)
                    else:
                        g_cur, d1_cur, d2_cur = g_s, d1_s, d2_s
                    xl, xr = float(in_l[i]), float(in_r[i])
                    v1_l = (g_cur * (xl - s2_l) + s1_l) / d1_cur
                    v2_l = s2_l + g_cur * v1_l
                    u_l = v2_l if mode == "lpf" else (xl - k1_bw * v1_l - v2_l)
                    s1_l = 2.0 * v1_l - s1_l
                    s2_l = 2.0 * v2_l - s2_l
                    v1b_l = (g_cur * (u_l - s2b_l) + s1b_l) / d2_cur
                    v2b_l = s2b_l + g_cur * v1b_l
                    y_l = v2b_l if mode == "lpf" else (u_l - k2_bw * v1b_l - v2b_l)
                    s1b_l = 2.0 * v1b_l - s1b_l
                    s2b_l = 2.0 * v2b_l - s2b_l

                    v1_r = (g_cur * (xr - s2_r) + s1_r) / d1_cur
                    v2_r = s2_r + g_cur * v1_r
                    u_r = v2_r if mode == "lpf" else (xr - k1_bw * v1_r - v2_r)
                    s1_r = 2.0 * v1_r - s1_r
                    s2_r = 2.0 * v2_r - s2_r
                    v1b_r = (g_cur * (u_r - s2b_r) + s1b_r) / d2_cur
                    v2b_r = s2b_r + g_cur * v1b_r
                    y_r = v2b_r if mode == "lpf" else (u_r - k2_bw * v1b_r - v2b_r)
                    s1b_r = 2.0 * v1b_r - s1b_r
                    s2b_r = 2.0 * v2b_r - s2b_r

                    ref24_l[i] = (dry * xl + mix * y_l) * amp
                    ref24_r[i] = (dry * xr + mix * y_r) * amp
                self.assertLess(float(np.max(np.abs(out24_l - ref24_l))), 1e-12)
                self.assertLess(float(np.max(np.abs(out24_r - ref24_r))), 1e-12)

                ff24_blk = FilterFX(sr, mode=mode, cutoff=450.0, cutoff_end=cutoff_end, slope=24, mix=0.85, amp=0.9)
                if cutoff_end is not None:
                    ff24_blk.set_duration_frames(total)
                blk24_l = np.concatenate([ff24_blk.process(in_l[i : i + 4096], in_r[i : i + 4096], 4096)[0] for i in range(0, total, 4096)])
                self.assertLess(float(np.max(np.abs(out24_l - blk24_l))), 1e-12)

        # 5. EQFX scalar parity + block continuity (both complex-pole mid_q=0.7 and real-pole mid_q=0.1)
        for mq in (0.7, 0.1):
            eq_vec = EQFX(
                sr,
                low_shelf=4.5,
                mid_gain=-3.0,
                high_shelf=5.0,
                low_freq=220.0,
                mid_freq=400.0,
                high_freq=3800.0,
                mid_q=mq,
                mix=0.85,
                amp=0.9,
            )
            eq_l, eq_r = eq_vec.process(in_l, in_r, total)
            mix = eq_vec.mix
            dry = 1.0 - mix
            amp = eq_vec.amp
            cur_l = in_l.copy()
            cur_r = in_r.copy()
            for st in eq_vec.stages:
                if not st["active"]:
                    continue
                b0, b1, b2, a1, a2 = st["b0"], st["b1"], st["b2"], st["a1"], st["a2"]
                nxt_l = np.empty(total, dtype=np.float64)
                nxt_r = np.empty(total, dtype=np.float64)
                z1_l = z2_l = z1_r = z2_r = 0.0
                for i in range(total):
                    xl, xr = float(cur_l[i]), float(cur_r[i])
                    yl = b0 * xl + z1_l
                    z1_l = b1 * xl - a1 * yl + z2_l
                    z2_l = b2 * xl - a2 * yl
                    nxt_l[i] = yl
                    yr = b0 * xr + z1_r
                    z1_r = b1 * xr - a1 * yr + z2_r
                    z2_r = b2 * xr - a2 * yr
                    nxt_r[i] = yr
                cur_l, cur_r = nxt_l, nxt_r
            ref_l = (dry * in_l + mix * cur_l) * amp
            ref_r = (dry * in_r + mix * cur_r) * amp
            self.assertLess(float(np.max(np.abs(eq_l - ref_l))), 1e-12)
            self.assertLess(float(np.max(np.abs(eq_r - ref_r))), 1e-12)

            eq_blk = EQFX(
                sr,
                low_shelf=4.5,
                mid_gain=-3.0,
                high_shelf=5.0,
                low_freq=220.0,
                mid_freq=400.0,
                high_freq=3800.0,
                mid_q=mq,
                mix=0.85,
                amp=0.9,
            )
            blk_l = np.concatenate([eq_blk.process(in_l[i : i + 4096], in_r[i : i + 4096], 4096)[0] for i in range(0, total, 4096)])
            self.assertLess(float(np.max(np.abs(eq_l - blk_l))), 1e-12)

        # 6. VowelFX & BodyFX scalar parity + block continuity
        for cls, kw, wet_scale in (
            (VowelFX, {"vowel": "e", "mix": 0.85, "amp": 0.9}, 1.8),
            (BodyFX, {"profile": "cello", "mix": 0.7, "amp": 0.95}, 2.1),
        ):
            fx_ref_inst = cls(sr, **kw)
            flts_l = [dict(d) for d in fx_ref_inst.filters_l]
            flts_r = [dict(d) for d in fx_ref_inst.filters_r]
            out_l, out_r = fx_ref_inst.process(in_l, in_r, total)

            mix = fx_ref_inst.mix
            dry = 1.0 - mix
            amp = fx_ref_inst.amp
            f_out_l = np.zeros(total, dtype=np.float64)
            f_out_r = np.zeros(total, dtype=np.float64)
            for flt in flts_l:
                b0, b2, a1, a2 = flt["b0"], flt["b2"], flt["a1"], flt["a2"]
                x1 = x2 = y1 = y2 = 0.0
                for i in range(total):
                    xi = float(in_l[i])
                    yi = b0 * xi + b2 * x2 - a1 * y1 - a2 * y2
                    x2, x1, y2, y1 = x1, xi, y1, yi
                    f_out_l[i] += yi
            for flt in flts_r:
                b0, b2, a1, a2 = flt["b0"], flt["b2"], flt["a1"], flt["a2"]
                x1 = x2 = y1 = y2 = 0.0
                for i in range(total):
                    xi = float(in_r[i])
                    yi = b0 * xi + b2 * x2 - a1 * y1 - a2 * y2
                    x2, x1, y2, y1 = x1, xi, y1, yi
                    f_out_r[i] += yi
            ref_l = (dry * in_l + mix * f_out_l * wet_scale) * amp
            ref_r = (dry * in_r + mix * f_out_r * wet_scale) * amp
            self.assertLess(float(np.max(np.abs(out_l - ref_l))), 1e-12)
            self.assertLess(float(np.max(np.abs(out_r - ref_r))), 1e-12)

            fx_blk = cls(sr, **kw)
            blk_l = np.concatenate([fx_blk.process(in_l[i : i + 4096], in_r[i : i + 4096], 4096)[0] for i in range(0, total, 4096)])
            self.assertLess(float(np.max(np.abs(out_l - blk_l))), 1e-12)

        # 7. Silent-block fast path advances FilterFX.current_frame and outputs zeros
        zeros = np.zeros(4096, dtype=np.float64)
        ff_sweep = FilterFX(sr, mode="lpf", cutoff=200.0, cutoff_end=4000.0, res=0.5)
        ff_sweep.set_duration_frames(8192)
        zl, zr = ff_sweep.process(zeros, zeros, 4096)
        self.assertEqual(ff_sweep.current_frame, 4096)
        self.assertFalse(np.any(zl))
        self.assertFalse(np.any(zr))
        for fx_silent in (EQFX(sr), VowelFX(sr), BodyFX(sr)):
            sl, sr_out = fx_silent.process(zeros, zeros, 4096)
            self.assertFalse(np.any(sl))
            self.assertFalse(np.any(sr_out))

    def test_priority_1_3_shared_fx_and_vectorized_loudness(self):
        import tempfile
        from unittest.mock import patch
        from monochord import loudness
        from monochord.backend.native.engine import NativeSynthBackend
        from monochord.backend.native.fx import ReverbFX
        from monochord.check import check_script
        from monochord.render import render_script

        sr = 44100
        rng = np.random.default_rng(2026)
        x = rng.uniform(-0.7, 0.7, size=sr)

        # 1. Scalar reference vs vectorized _weighted_square and _KWeightedSteps.feed
        stages = loudness._k_weighting(sr)
        y_ref = x.copy()
        for b0, b1, b2, a1, a2 in stages:
            z1 = z2 = 0.0
            out = [0.0] * len(y_ref)
            for i, v in enumerate(y_ref.tolist()):
                o = b0 * v + z1
                z1 = b1 * v - a1 * o + z2
                z2 = b2 * v - a2 * o
                out[i] = o
            y_ref = np.asarray(out, dtype=np.float64)
        sq_ref = y_ref * y_ref
        sq_vec = loudness._weighted_square(x, sr)
        self.assertLess(float(np.max(np.abs(sq_vec - sq_ref))), 1e-12)

        step = sr // 10
        kws = loudness._KWeightedSteps(sr, step)
        steps_vec = []
        idx = 0
        for chunk_len in (1, 17, 997, 4096, 513, 8192, 2048):
            if idx >= len(x):
                break
            kws.feed(x[idx : idx + chunk_len], steps_vec)
            idx += chunk_len
        while idx < len(x):
            c = int(rng.integers(50, 3000))
            kws.feed(x[idx : idx + c], steps_vec)
            idx += c

        steps_ref = [
            float(np.sum(sq_ref[i : i + step]))
            for i in range(0, len(sq_ref) - step + 1, step)
        ]
        self.assertEqual(len(steps_vec), len(steps_ref))
        # Compare mean-square per step (energy / step) to < 1e-12
        diff_mean_sq = np.abs(np.asarray(steps_vec) - np.asarray(steps_ref)) / step
        self.assertLess(float(np.max(diff_mean_sq)), 1e-12)

        # 2. _update_thread_stats_zero in render_blocks matches full-array stats across silent blocks
        from monochord.backend.base import NoteEvent

        eng = NativeSynthBackend(sample_rate=sr)
        eng.schedule_note(
            NoteEvent(
                synth="sine",
                freq=261.63,
                start_time=0.0,
                amp=0.4,
                pan=0.2,
                attack=0.005,
                decay=0.01,
                sustain=0.02,
                release=0.015,
                sustain_level=0.8,
                source="short_thread",
            )
        )
        eng.schedule_note(
            NoteEvent(
                synth="sine",
                freq=392.00,
                start_time=0.0,
                amp=0.3,
                pan=-0.2,
                attack=0.01,
                decay=0.05,
                sustain=0.4,
                release=0.14,
                sustain_level=0.8,
                source="long_thread",
            )
        )
        # Render multiple 4096-frame blocks; short_thread is only active in block 0,
        # so blocks 1..N hit _update_thread_stats_zero("short_thread", out_frames).
        for _ in eng.render_blocks():
            pass
        st_short = eng._thread_audio_stats["short_thread"]
        st_long = eng._thread_audio_stats["long_thread"]
        self.assertEqual(st_short["count"], st_long["count"])
        self.assertGreater(st_short["count"], 4096 * 4)
        self.assertEqual(st_short["prev_l"], 0.0)
        self.assertEqual(st_short["prev_r"], 0.0)
        self.assertGreater(st_short["peak"], 0.1)
        self.assertGreater(st_short["diff_sq"], 0.0)

        # 3. Shared FX across multiple threads runs once per block when stems aren't exported
        script_code = """from monochord import *
from monochord import bus

with run_track('shared_fx.wav', length=1.0, tail='cut'):
    use_bpm(240)

    with fx('reverb', room=0.2, mix=0.25):
        with bus('drums', fx=fx('eq', low_shelf=2.0)):
            @in_thread(name='t1')
            def p1():
                play(60, sustain=0.5, release=0.2, amp=0.3)
                sleep(1.0)

            @in_thread(name='t2')
            def p2():
                play(64, sustain=0.5, release=0.2, amp=0.3)
                sleep(1.0)

        with bus('verb', fx=fx('reverb', room=0.2, mix=1.0), send=0.2):
            @in_thread(name='t3')
            def p3():
                with fx('lpf', cutoff=1200):
                    play(67, sustain=0.5, release=0.2, amp=0.3)
                    sleep(1.0)
"""
        with tempfile.TemporaryDirectory() as td:
            song_path = os.path.join(td, "song.py")
            with open(song_path, "w", encoding="utf-8") as f:
                f.write(script_code)

            orig_process = ReverbFX.process
            reverb_instances_no_stems = set()
            call_count_no_stems = 0

            def counting_process(self_fx, in_l, in_r, frames):
                nonlocal call_count_no_stems
                reverb_instances_no_stems.add(id(self_fx))
                call_count_no_stems += 1
                return orig_process(self_fx, in_l, in_r, frames)

            with patch.object(ReverbFX, "process", counting_process):
                chk = check_script(song_path, analyze_audio=True)
            self.assertTrue(chk["ok"], chk)
            # 6 ReverbFX processors run (1 master + 3 per-thread twins + 1 send-bus twin
            # stem_verb for the enclosing shared track reverb so check --audio matches render
            # and render --stems, plus 1 'verb' send-bus fx; insert bus 'drums' is metered at
            # its own output before enclosing FX).
            self.assertEqual(len(reverb_instances_no_stems), 6)
            self.assertLessEqual(call_count_no_stems, 210)

            wav_no_stems = os.path.join(td, "no_stems.wav")
            wav_with_stems = os.path.join(td, "with_stems.wav")
            stems_dir = os.path.join(td, "stems")

            rep_no_stems = render_script(song_path, output=wav_no_stems, lufs=True)
            rep_with_stems = render_script(
                song_path, output=wav_with_stems, stems_dir=stems_dir, lufs=True
            )
            self.assertTrue(rep_no_stems["ok"])
            self.assertTrue(rep_with_stems["ok"])

            tr_chk = chk["tracks"][0]
            tr_no = rep_no_stems["tracks"][0]
            tr_st = rep_with_stems["tracks"][0]
            self.assertEqual(tr_no["lufs"], tr_st["lufs"])
            self.assertAlmostEqual(tr_no["peak"], tr_st["peak"], places=2)
            threads_chk = {d["thread"]: d for d in tr_chk["threads"]}
            threads_no = {d["thread"]: d for d in tr_no["threads"]}
            threads_st = {d["thread"]: d for d in tr_st["threads"]}
            stems_st = {d["source"]: d for d in tr_st["stems"]}
            for tname in ("t1", "t2", "t3"):
                self.assertIn(tname, threads_no)
                self.assertIn(tname, threads_st)
                self.assertGreater(threads_no[tname]["peak_db"], -60.0)
                self.assertIn(tname, stems_st)
                self.assertEqual(threads_chk[tname]["peak_db"], threads_no[tname]["peak_db"])
                self.assertEqual(threads_no[tname]["peak_db"], threads_st[tname]["peak_db"])
                self.assertEqual(threads_st[tname]["peak_db"], stems_st[tname]["peak_db"])
                self.assertEqual(threads_chk[tname]["rms_db"], stems_st[tname]["rms_db"])

    def test_priority_5_idle_fx_skipping_formants_bus_cache_and_excitation_noise(self):
        from unittest.mock import patch
        from monochord.backend.base import FXNode, NoteEvent
        from monochord.backend.native.engine import NativeSynthBackend
        from monochord.backend.native.fx import DistortionFX, FlangerFX, SlicerFX, VowelFX
        from monochord.backend.native.oscillators import VOWEL_FORMANTS, Oscillator

        sr = 44100

        # --- Part 2: _filter_formants fixed and morphing vowel parity & block continuity ---
        osc_f = Oscillator("formant", 220.0, sr, vowel="e")
        x_in = osc_f._np_saw(4096).copy()

        # Scalar reference for fixed vowel
        osc_f_ref = Oscillator("formant", 220.0, sr, vowel="e")
        y_fixed_ref = np.zeros(len(x_in), dtype=np.float64)
        for idx, (f_hz, gain, q) in enumerate(VOWEL_FORMANTS["e"]):
            w0 = 2.0 * math.pi * min(f_hz, 0.45 * sr) / sr
            alpha = math.sin(w0) / (2.0 * q)
            a0 = 1.0 + alpha
            b0 = (alpha * gain) / a0
            b2 = (-alpha * gain) / a0
            a1 = (-2.0 * math.cos(w0)) / a0
            a2 = (1.0 - alpha) / a0
            st = osc_f_ref._formant_filters[idx]
            x1, x2, y1, y2 = st["x1"], st["x2"], st["y1"], st["y2"]
            for i in range(len(x_in)):
                xi = float(x_in[i])
                yi = b0 * xi + b2 * x2 - a1 * y1 - a2 * y2
                x2, x1, y2, y1 = x1, xi, y1, yi
                y_fixed_ref[i] += yi
        y_fixed_ref_scaled = y_fixed_ref * osc_f_ref._formant_gain
        a_ref = np.abs(y_fixed_ref_scaled)
        mask_ref = a_ref > 0.9375
        if np.any(mask_ref):
            y_fixed_ref_scaled[mask_ref] = np.copysign(
                0.9375 + 0.3125 * np.tanh((a_ref[mask_ref] - 0.9375) / 0.3125),
                y_fixed_ref_scaled[mask_ref],
            )
        y_fixed_vec = osc_f._filter_formants(x_in.copy())
        self.assertLess(float(np.max(np.abs(y_fixed_vec - y_fixed_ref_scaled))), 1e-12)

        # Morphing vowel parity and unaligned block continuity
        osc_m_single = Oscillator("formant", 220.0, sr, vowel="a", target_vowel="i", vowel_dur=0.05)
        osc_m_chunks = Oscillator("formant", 220.0, sr, vowel="a", target_vowel="i", vowel_dur=0.05)
        y_m_single = osc_m_single._filter_formants(x_in.copy())
        y_m_parts = []
        pos = 0
        for ch_len in (100, 333, 1024, 2639):
            y_m_parts.append(osc_m_chunks._filter_formants(x_in[pos : pos + ch_len].copy()))
            pos += ch_len
        y_m_chunks = np.concatenate(y_m_parts)
        self.assertLess(float(np.max(np.abs(y_m_single - y_m_chunks))), 1e-12)

        # --- Part 4: _apply_excitation_noise_np and _apply_body_filter_np parity ---
        osc_exc_np = Oscillator("saw", 220.0, sr, noise=0.3, body="violin", seed=99)
        osc_exc_ref = Oscillator("saw", 220.0, sr, noise=0.3, body="violin", seed=99)
        buf_np = osc_exc_np._apply_excitation_noise_np(x_in.copy(), len(x_in))

        # Scalar reference for excitation noise
        buf_ref = x_in.tolist()
        alpha = osc_exc_ref._exc_alpha
        om_a = 1.0 - alpha
        s_lp = osc_exc_ref._exc_lp
        pos_exc = osc_exc_ref._exc_pos
        att_f = osc_exc_ref._exc_att_frames
        inv_tau = 1.0 / float(osc_exc_ref._exc_tau_frames)
        dry_s = 1.0 - 0.35 * osc_exc_ref.noise
        wet_s = osc_exc_ref.noise * osc_exc_ref._exc_norm
        rng = osc_exc_ref._exc_rng
        for i in range(len(buf_ref)):
            raw = rng.random() * 2.0 - 1.0
            s_lp = alpha * raw + om_a * s_lp
            k = pos_exc + i
            env = 1.0 if k <= att_f else (0.25 + 0.75 * math.exp(-(k - att_f) * inv_tau))
            buf_ref[i] = dry_s * buf_ref[i] + (wet_s * env) * s_lp
        self.assertLess(float(np.max(np.abs(buf_np - np.asarray(buf_ref)))), 1e-12)
        self.assertAlmostEqual(osc_exc_np._exc_rng.random(), osc_exc_ref._exc_rng.random(), places=15)

        # Body filter vectorized vs scalar reference
        body_vec = osc_exc_np._apply_body_filter_np(x_in.copy(), len(x_in))
        body_ref = np.zeros(len(x_in), dtype=np.float64)
        for flt in osc_exc_ref._body_filters:
            b0, b2, a1, a2 = flt["b0"], flt["b2"], flt["a1"], flt["a2"]
            x1 = x2 = y1 = y2 = 0.0
            for i in range(len(x_in)):
                xi = float(x_in[i])
                yi = b0 * xi + b2 * x2 - a1 * y1 - a2 * y2
                x2, x1, y2, y1 = x1, xi, y1, yi
                body_ref[i] += yi
        body_ref = osc_exc_ref._body_dry_scale * x_in + osc_exc_ref._body_wet_scale * body_ref
        a_b = np.abs(body_ref)
        mask_b = a_b > 1.05
        if np.any(mask_b):
            body_ref[mask_b] = np.copysign(1.05 + 0.25 * np.tanh((a_b[mask_b] - 1.05) / 0.25), body_ref[mask_b])
        self.assertLess(float(np.max(np.abs(body_vec - body_ref))), 1e-12)

        # --- Part 3: _find_bus_entry_fx caching and invalidation ---
        backend = NativeSynthBackend(sample_rate=sr)
        backend.register_fx(FXNode(fx_id="rev_outer", name="reverb", params={"bus": "hall"}, bus="hall"))
        backend.register_fx(
            FXNode(fx_id="dist_inner", name="distortion", params={"bus": "hall"}, bus="hall", parent_id="rev_outer")
        )
        self.assertEqual(backend._find_bus_entry_fx("hall"), "dist_inner")
        self.assertIn("hall", backend._bus_entry_fx_cache)
        self.assertEqual(backend._find_bus_entry_fx("hall", {"rev_outer", "dist_inner"}), "dist_inner")
        self.assertEqual(backend._find_bus_entry_fx("hall", {"rev_outer"}), "rev_outer")
        self.assertIsNone(backend._find_bus_entry_fx("hall", set()))
        self.assertTrue(backend._fx_is_descendant_of("dist_inner", "rev_outer"))
        self.assertFalse(backend._fx_is_descendant_of("rev_outer", "dist_inner"))
        backend.reset()
        self.assertEqual(len(backend._bus_entry_fx_cache), 0)
        self.assertIsNone(backend._find_bus_entry_fx("hall"))

        # --- Part 1: Skipping idle / out-of-window FX nodes & phase continuity ---
        # Verify phase-stateful FX (SlicerFX, FlangerFX, VowelFX) produce identical output
        # when idle blocks are skipped via _last_frame + advance_frames vs processing zeros.
        zeros_blk = np.zeros(4096, dtype=np.float64)
        sig_blk = np.sin(np.linspace(0.0, 40.0 * math.pi, 4096, dtype=np.float64)) * 0.4
        for cls, kw in (
            (SlicerFX, {"phase": 0.17, "wave": 1, "mix": 1.0}),
            (FlangerFX, {"phase": 0.23, "depth": 3.0, "feedback": 0.0, "mix": 0.7}),
            (VowelFX, {"vowel": "a", "vowel_end": "u", "duration_seconds": 0.5, "mix": 1.0}),
        ):
            p_full = cls(sr, **kw)
            p_skip = cls(sr, **kw)
            # Block 0 & 1: silent
            p_full.process(zeros_blk, zeros_blk, 4096)
            p_full.process(zeros_blk, zeros_blk, 4096)
            # p_skip skips blocks 0 & 1 via advance_frames(8192)
            p_skip.advance_frames(8192)
            out_full_l, out_full_r = p_full.process(sig_blk, sig_blk, 4096)
            out_skip_l, out_skip_r = p_skip.process(sig_blk, sig_blk, 4096)
            self.assertLess(float(np.max(np.abs(out_full_l - out_skip_l))), 1e-12)
            self.assertLess(float(np.max(np.abs(out_full_r - out_skip_r))), 1e-12)

        # Verify that 100 per-note DistortionFX nodes across 4 seconds (multi-thread + bus)
        # only invoke DistortionFX.process during blocks where each note is active.
        eng_fx = NativeSynthBackend(sample_rate=sr)
        eng_fx.register_fx(FXNode(fx_id="bus_rev", name="reverb", params={"room": 0.5, "bus": "main_bus"}, bus="main_bus", start_time=0.0))
        eng_fx.end_fx("bus_rev", 4.0)
        for i in range(100):
            t0 = (i / 100.0) * 3.5
            fid = f"dist_{i}"
            # Even if start_time..end_time spans the whole 4s track, idle blocks must be skipped
            eng_fx.register_fx(FXNode(fx_id=fid, name="distortion", params={"drive": 0.4, "mix": 0.6}, start_time=0.0))
            eng_fx.end_fx(fid, 4.0)
            eng_fx.schedule_note(
                NoteEvent(
                    synth="sine",
                    freq=220.0 + (i % 12) * 15.0,
                    start_time=t0,
                    attack=0.005,
                    decay=0.01,
                    sustain=0.02,
                    release=0.01,
                    amp=0.1,
                    pan=0.0,
                    fx_id=fid,
                    source=f"th_{i % 2}",
                    bus="main_bus",
                )
            )

        dist_calls = 0
        orig_dist_process = DistortionFX.process

        def count_dist(self_d, in_l, in_r, frames):
            nonlocal dist_calls
            dist_calls += 1
            return orig_dist_process(self_d, in_l, in_r, frames)

        with patch.object(DistortionFX, "process", count_dist):
            pcm_chunks = list(eng_fx.render_blocks())
        self.assertTrue(len(pcm_chunks) > 0)
        # Without idle skipping, 100 nodes * ~55 blocks * 2 (master + stem twin) = ~11,000 calls.
        # With idle skipping, each short ~45ms note spans 1-2 blocks, so < 450 calls total.
        self.assertLess(dist_calls, 450)

    def test_priority_2_1_noise_generator_and_vectorized_pink_noise(self):
        sr = 44100
        # 1. Per-voice seeded numpy.random.Generator on Oscillator
        osc_n1 = Oscillator("noise", 440.0, sr, seed=42)
        osc_n2 = Oscillator("noise", 440.0, sr, seed=42)
        osc_n3 = Oscillator("noise", 440.0, sr, seed=43)
        self.assertIsInstance(getattr(osc_n1, "_noise_rng", None), np.random.Generator)

        # Deterministic per seed (byte-identical across instances with same seed, distinct across seeds)
        arr1 = osc_n1.render_array(4096)
        arr2 = osc_n2.render_array(4096)
        arr3 = osc_n3.render_array(4096)
        self.assertEqual(arr1.tobytes(), arr2.tobytes())
        self.assertNotEqual(arr1.tobytes(), arr3.tobytes())

        # Negative and non-int seeds are handled cleanly
        osc_neg = Oscillator("pink_noise", 440.0, sr, seed=-12345)
        self.assertEqual(len(osc_neg.render_array(256)), 256)

        # 2. Vectorized pink noise matches exact scalar Paul Kellet 7-state filter bank + soft knee
        total = 3 * 4096
        osc_w = Oscillator("noise", 440.0, sr, seed=77)
        white = osc_w.render_array(total)

        b0 = b1 = b2 = b3 = b4 = b5 = b6 = 0.0
        knee = 1.15
        room = 0.25
        ref = np.empty(total, dtype=np.float64)
        for i in range(total):
            w = float(white[i])
            b0 = 0.99886 * b0 + w * 0.0555179
            b1 = 0.99332 * b1 + w * 0.0750759
            b2 = 0.96900 * b2 + w * 0.1538520
            b3 = 0.86650 * b3 + w * 0.3104856
            b4 = 0.55000 * b4 + w * 0.5329522
            b5 = -0.7616 * b5 - w * 0.0168980
            pink = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362
            b6 = w * 0.115926
            val = pink * 0.40
            av = abs(val)
            if av > knee:
                val = (
                    (knee + room * math.tanh((av - knee) / room))
                    if val > 0.0
                    else -(knee + room * math.tanh((av - knee) / room))
                )
            ref[i] = val

        osc_p_single = Oscillator("pink_noise", 440.0, sr, seed=77)
        got_single = osc_p_single.render_array(total)
        self.assertLess(float(np.max(np.abs(got_single - ref))), 1e-13)
        for st_got, st_ref in zip(
            (osc_p_single._b0, osc_p_single._b1, osc_p_single._b2, osc_p_single._b3, osc_p_single._b4, osc_p_single._b5, osc_p_single._b6),
            (b0, b1, b2, b3, b4, b5, b6),
        ):
            self.assertAlmostEqual(st_got, st_ref, places=13)

        # 3. Block continuity across both aligned (4096) and unaligned chunk sizes
        osc_p_4096 = Oscillator("pink_noise", 440.0, sr, seed=77)
        got_4096 = np.concatenate([osc_p_4096.render_array(4096) for _ in range(3)])
        self.assertLess(float(np.max(np.abs(got_single - got_4096))), 1e-13)

        osc_p_unaligned = Oscillator("pink_noise", 440.0, sr, seed=77)
        chunks = [1, 17, 100, 333, 1024, 4096, total - (1 + 17 + 100 + 333 + 1024 + 4096)]
        got_unaligned = np.concatenate([osc_p_unaligned.render_array(c) for c in chunks])
        self.assertLess(float(np.max(np.abs(got_single - got_unaligned))), 1e-13)

    def test_priority_2_2_vectorized_svf_and_biquad(self):
        import tempfile
        from unittest.mock import patch
        from monochord.backend.base import NoteEvent
        from monochord.backend.native.engine import _Voice
        from monochord.backend.native.fx import EQFX, FlangerFX
        from monochord.check import check_script

        sr = 44100
        total = 3 * 4096 + 317
        rng = np.random.default_rng(20261104)
        wave_in = rng.uniform(-1.2, 1.2, size=total)

        def scalar_svf_ref(v_ref: _Voice, x_arr: np.ndarray) -> Tuple[np.ndarray, float, float]:
            n = len(x_arr)
            out = np.empty(n, dtype=np.float64)
            s1 = v_ref._svf_s1
            s2 = v_ref._svf_s2
            k = v_ref._svf_k
            pos = v_ref._filter_pos
            decay_f = v_ref._svf_decay_frames
            g_end = v_ref._svf_g_end
            denom_end = v_ref._svf_denom_end
            fc_peak = v_ref._svf_fc_peak
            fc_ratio = v_ref._svf_fc_ratio
            inv_decay = v_ref._svf_inv_decay
            pi_over_sr = v_ref._svf_pi_over_sr
            knee = 1.05
            room = 0.35
            fcs = _eval_exp_env_list(v_ref._cutoff_env_frames, pos, n) if v_ref._cutoff_env_frames is not None else None
            for i in range(n):
                if fcs is not None:
                    g_cur = math.tan(pi_over_sr * float(fcs[i]))
                    denom_cur = 1.0 + g_cur * (g_cur + k)
                elif decay_f > 0 and (pos + i) < decay_f:
                    fc = fc_peak * (fc_ratio ** ((pos + i) * inv_decay))
                    g_cur = math.tan(pi_over_sr * fc)
                    denom_cur = 1.0 + g_cur * (g_cur + k)
                else:
                    g_cur = g_end
                    denom_cur = denom_end
                x = float(x_arr[i])
                v1 = (g_cur * (x - s2) + s1) / denom_cur
                v2 = s2 + g_cur * v1
                s1 = 2.0 * v1 - s1
                s2 = 2.0 * v2 - s2
                a = abs(v2)
                if a > knee:
                    v2 = (
                        (knee + room * math.tanh((a - knee) / room))
                        if v2 > 0.0
                        else -(knee + room * math.tanh((a - knee) / room))
                    )
                out[i] = v2
            return out, s1, s2

        # 1. _apply_svf returns a numpy ndarray directly and matches scalar TPT SVF + soft knee across modes
        cases = [
            # cutoff_peak decay transitioning into static cutoff mid-buffer across resonances
            dict(cutoff=55, cutoff_peak=112, cutoff_decay=0.14, res=0.0),
            dict(cutoff=55, cutoff_peak=112, cutoff_decay=0.14, res=0.45),
            dict(cutoff=48, cutoff_peak=118, cutoff_decay=0.18, res=0.80),
            dict(cutoff=60, cutoff_peak=122, cutoff_decay=0.12, res=0.95),
            # static resonant cutoff (no envelope)
            dict(cutoff=78, cutoff_peak=None, cutoff_decay=0.0, res=0.85),
            # multi-segment breakpoint cutoff_env with high resonance
            dict(
                cutoff=None,
                cutoff_peak=None,
                cutoff_decay=0.0,
                res=0.75,
                cutoff_env=[(0.0, 120.0), (0.08, 7200.0), (0.18, 350.0), (0.24, 4800.0)],
            ),
        ]
        for kw in cases:
            ev = NoteEvent(
                synth="saw",
                freq=110.0,
                start_time=0.0,
                attack=0.01,
                decay=0.1,
                sustain=0.2,
                release=0.1,
                sustain_level=0.7,
                amp=0.35,
                pan=0.0,
                **kw,
            )
            v_ref = _Voice(ev, 0, sr, seed=11)
            ref_out, ref_s1, ref_s2 = scalar_svf_ref(v_ref, wave_in)

            v_vec = _Voice(ev, 0, sr, seed=11)
            got_out = v_vec._apply_svf(wave_in, total)
            self.assertIsInstance(got_out, np.ndarray, f"_apply_svf must return np.ndarray for {kw}")
            self.assertTrue(np.all(np.isfinite(got_out)))
            self.assertLessEqual(float(np.max(np.abs(got_out))), 1.40 + 1e-6)
            self.assertLess(float(np.max(np.abs(got_out - ref_out))), 1e-13, f"parity failed for {kw}")
            self.assertAlmostEqual(v_vec._svf_s1, ref_s1, places=13)
            self.assertAlmostEqual(v_vec._svf_s2, ref_s2, places=13)

            # Block continuity across 4096-frame blocks and unaligned prime chunks
            v_4096 = _Voice(ev, 0, sr, seed=11)
            out_4096 = np.concatenate(
                [v_4096._apply_svf(wave_in[i : i + 4096], min(4096, total - i)) for i in range(0, total, 4096)]
            )
            self.assertLess(float(np.max(np.abs(got_out - out_4096))), 1e-13)

            v_unaligned = _Voice(ev, 0, sr, seed=11)
            chunk_sizes = [1, 17, 100, 333, 1024, 4096, 2048, total - (1 + 17 + 100 + 333 + 1024 + 4096 + 2048)]
            pos_c = 0
            parts = []
            for c_len in chunk_sizes:
                parts.append(v_unaligned._apply_svf(wave_in[pos_c : pos_c + c_len], c_len))
                pos_c += c_len
            out_unaligned = np.concatenate(parts)
            self.assertLess(float(np.max(np.abs(got_out - out_unaligned))), 1e-13)

        # 2. Beat-timed cutoff_decay and cutoff breakpoint envelope in three places:
        #    at the start, inside a mid-piece tempo_map, and inside a bus(fx=...)
        script_three_places = """from monochord import *
from monochord import bus

with run_track('svf_three_places.wav', play_after=False):
    use_bpm(120)

    # (a) At start (120 BPM: 1 beat = 0.5s)
    play('C3', synth='saw', attack=0.01, sustain=0.4, release=0.1,
         cutoff=55, cutoff_peak=108, cutoff_decay=0.25, res=0.6, amp=0.3)
    sleep(0.5)

    # (b) Inside a mid-piece tempo_map (240 BPM: 1 beat = 0.25s)
    with tempo_map([(0, 240), (2, 240)]):
        play('E3', synth='saw', attack=0.01, sustain=0.4, release=0.1,
             cutoff=[(0.0, 200), (0.25, 5000), (0.5, 400)], res=0.65, amp=0.3)
        sleep(0.5)

    # (c) Inside a bus(fx=...) with a send bus enclosing thread-local fx
    with bus('verb', fx=fx('reverb', room=0.5, mix=1.0), send=0.2):
        with bus('synths', fx=fx('lpf', cutoff=110)):
            play('G3', synth='saw', attack=0.01, sustain=0.4, release=0.1,
                 cutoff=60, cutoff_peak=110, cutoff_decay=0.3, res=0.5, amp=0.3, send=0.2)
            sleep(0.5)
        @in_thread(name='ep_flange')
        def ep_part():
            with fx('flanger', phase=2.0, depth=0.002, delay=0.0025, mix=0.25):
                with fx('eq', low_shelf=-2.0, mid_gain=1.5, high_shelf=-1.5, high_freq=5500.0):
                    play('C4', synth='saw', attack=0.01, sustain=0.3, release=0.1,
                         cutoff=65, cutoff_peak=105, cutoff_decay=0.2, res=0.4, amp=0.25, send=0.2)
                    sleep(0.5)
"""
        with tempfile.TemporaryDirectory() as td:
            sp = os.path.join(td, "song.py")
            with open(sp, "w", encoding="utf-8") as f:
                f.write(script_three_places)
            flanger_ids = set()
            eq_ids = set()
            orig_fl = FlangerFX.process
            orig_eq = EQFX.process

            def count_fl(self_fl, in_l, in_r, frames):
                flanger_ids.add(id(self_fl))
                return orig_fl(self_fl, in_l, in_r, frames)

            def count_eq(self_eq, in_l, in_r, frames):
                eq_ids.add(id(self_eq))
                return orig_eq(self_eq, in_l, in_r, frames)

            with patch.object(FlangerFX, "process", count_fl), patch.object(EQFX, "process", count_eq):
                rep = check_script(sp, analyze_audio=True)
            self.assertTrue(rep["ok"], rep)
            self.assertGreater(rep["tracks"][0]["peak"], 0.05)
            # Thread-local flanger and eq under a send bus should not be duplicated into twin stem processors
            self.assertEqual(len(flanger_ids), 1)
            self.assertEqual(len(eq_ids), 1)

    @unittest.skipUnless(
        os.environ.get("MONOCHORD_FULL_BENCHMARK"),
        "Full benchmark only runs when MONOCHORD_FULL_BENCHMARK is set",
    )
    def test_priority_2_5_check_audio_benchmark(self):
        import tempfile
        import time
        from monochord.check import check_script

        script_code = """from monochord import *
from monochord import bus

with run_track('bench_60s.wav', play_after=False):
    use_bpm(120)

    with bus('reverb', fx=fx('reverb', room=0.75, damp=0.45, mix=1.0), send=0.25):
        @in_thread(name='hats')
        def hats():
            use_synth('pink_noise')
            for i in range(480):
                is_open = (i % 4 == 2)
                play(84, attack=0.002, decay=0.05, sustain=0.05 if is_open else 0.0,
                     release=0.22 if is_open else 0.08,
                     cutoff=78, cutoff_peak=112, cutoff_decay=0.12, res=0.35,
                     amp=0.16 if i % 2 == 0 else 0.10, send=0.10)
                sleep(0.25)

        @in_thread(name='saws')
        def saws():
            use_synth('saw')
            chords = [[36, 48], [38, 50], [41, 53], [43, 55]]
            for i in range(120):
                play(chords[i % 4], attack=0.01, decay=0.2, sustain=0.5, release=0.35,
                     cutoff=54, cutoff_peak=110, cutoff_decay=0.45, res=0.65,
                     amp=0.20, send=0.20)
                sleep(1.0)

        @in_thread(name='ep')
        def ep():
            use_synth('fm')
            chords = [[60, 64, 67, 71], [62, 65, 69, 72], [57, 60, 64, 67], [55, 59, 62, 65]]
            for i in range(60):
                play(chords[i % 4], attack=0.01, decay=0.4, sustain=0.9, release=0.7,
                     sustain_level=0.5, mod_ratio=2.0, mod_index=1.8,
                     mod_index_peak=3.5, mod_decay=0.5,
                     cutoff=68, cutoff_peak=104, cutoff_decay=0.5, res=0.3,
                     amp=0.14, send=0.30)
                sleep(2.0)
"""
        with tempfile.TemporaryDirectory() as td:
            song_path = os.path.join(td, "song.py")
            with open(song_path, "w", encoding="utf-8") as f:
                f.write(script_code)

            t0 = time.perf_counter()
            rep = check_script(song_path, analyze_audio=True)
            elapsed = time.perf_counter() - t0

            self.assertTrue(rep["ok"], rep)
            track = rep["tracks"][0]
            dur = float(track["duration_seconds"])
            est = float(track["estimated_render_seconds"])

            self.assertGreaterEqual(dur, 60.0)
            self.assertEqual(sorted(track["synths"]), ["fm", "pink_noise", "saw"])
            self.assertIn("reverb", track["buses"])
            self.assertGreater(track["buses"]["reverb"]["rms_db"], -60.0)

            # Target: check --audio at least 4x real time
            self.assertLessEqual(
                elapsed,
                dur / 4.0,
                f"check --audio took {elapsed:.2f}s for {dur:.2f}s audio ({dur / elapsed:.2f}x real time < 4x)",
            )
            # Target: estimated_render_seconds within +/-50% of actual elapsed
            rel_err = abs(est - elapsed) / max(0.05, elapsed)
            self.assertLessEqual(
                rel_err,
                0.50,
                f"estimated_render_seconds={est:.2f}s vs actual={elapsed:.2f}s (error={rel_err:.1%})",
            )


if __name__ == "__main__":
    unittest.main()


