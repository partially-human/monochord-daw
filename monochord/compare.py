#!/usr/bin/env python3
"""Reference audio comparison, reference-mix comparison, and additive modal fitting (`monochord compare`).

Compares a reference WAV recording against a Monochord synth rendered at the
reference's pitch and duration, reporting:
1. Spectral envelope per octave band (63 Hz .. 16 kHz)
2. Harmonic amplitudes for partials 1..16 over time (4 temporal quarters + initial weights)
3. Per-partial decay rates (1/s and dB/s), `partial_decay`, and `inharmonicity`
4. Attack time (10%–90% amplitude rise time in ms and seconds)
5. Noise-to-harmonic ratio (NHR in dB and linear ratio)
6. Vibrato rate (Hz) and depth (semitones)

Also provides:
- `--fit additive` / `--fit modal` to extract `partials`, `partial_decay`, and
  `inharmonicity` directly from a reference note WAV.
- `--mix` (`monochord compare <rendered.wav> <reference.wav> --mix`) to compare two
  full-track or stem WAVs across integrated LUFS, peak 3 s LUFS, EBU R128 loudness
  range (`loudness_range_lu`), climax headroom (`climax_headroom_db`), crest factor,
  6-band relative spectrum (`sub` through `air` deltas in dB), and stereo
  correlation (`overall`, `<200 Hz`, `>=200 Hz`), with concrete EQ/mix/stereo
  suggestions.
"""

import cmath
import contextlib
import io
import json
import math
import os
import re
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from monochord import play_hz, run_track, sleep, use_bpm, use_random_seed
import numpy as np
from monochord.backend.native.oscillators import (
    MAX_ADDITIVE_PARTIALS,
    SYNTH_PARAMS,
    canonical_synth,
)
from monochord.core.notes import _strip_colon, hz_to_midi, midi_to_hz, midi_to_note, note_to_midi
from monochord.core.samples import load_sample
from monochord.dsl.params import _COMMON_SYNTH_PARAMS, _format_unknown_params_error
from monochord.loudness import (
    MONO_LUFS_NOTE,
    SPECTRUM_BANDS,
    _db,
    _timbre_stats,
    analyze_audio,
    analyze_wav,
    read_wav_info,
)

OCTAVE_BAND_CENTERS: Tuple[int, ...] = (63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)
NUM_PARTIALS: int = MAX_ADDITIVE_PARTIALS  # 16
NUM_TIME_SLICES: int = 4
_SILENCE_DB: float = -120.0
_TWO_PI: float = 2.0 * math.pi
_DB_PER_NEPER: float = 20.0 / math.log(10.0)  # ~8.685889638


# ---------------------------------------------------------------------------
# FFT & Spectral Helpers
# ---------------------------------------------------------------------------

_HANN_CACHE: Dict[int, Tuple[float, ...]] = {}


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _hann_window(n: int) -> Tuple[float, ...]:
    cached = _HANN_CACHE.get(n)
    if cached is not None:
        return cached
    if n <= 1:
        win = (1.0,) * max(0, n)
    else:
        scale = _TWO_PI / n  # periodic Hann window (DFT-even)
        win = tuple(0.5 * (1.0 - math.cos(scale * i)) for i in range(n))
    _HANN_CACHE[n] = win
    return win


def _rfft_mag_sq(samples: Sequence[float], n_fft: int) -> List[float]:
    """Returns `|X[k]|^2` for `k = 0 .. n_fft // 2` of zero-padded `samples` (`n_fft` power of 2)."""
    arr = np.zeros(n_fft, dtype=np.float64)
    m = min(len(samples), n_fft)
    arr[:m] = samples[:m]
    spec = np.fft.rfft(arr)
    return (spec.real * spec.real + spec.imag * spec.imag).tolist()


def _autocorrelation_from_power(mag_sq: Sequence[float], n_fft: int) -> List[float]:
    """Computes real autocorrelation `R[lag]` from one-sided power spectrum `mag_sq` via IFFT."""
    p_arr = np.asarray(mag_sq, dtype=np.float64)
    acf = np.fft.irfft(p_arr, n=n_fft)
    return acf.tolist()


def _parabolic_peak(y_prev: float, y_mid: float, y_next: float) -> Tuple[float, float]:
    """Returns `(delta_bin, interpolated_value)` for a 3-point local maximum."""
    denom = y_prev - 2.0 * y_mid + y_next
    if abs(denom) <= 1e-12:
        return 0.0, y_mid
    delta = 0.5 * (y_prev - y_next) / denom
    delta = max(-0.5, min(0.5, delta))
    val = y_mid - 0.25 * (y_prev - y_next) * delta
    return delta, val


def _stabilize(val: float, digits: int = 4) -> float:
    """Rounds float deterministically, preventing 1e-15 ULP boundary flips between numpy and stdlib."""
    if not math.isfinite(val) or abs(val) < 1e-12:
        return 0.0
    sign = -1.0 if val < 0.0 else 1.0
    return sign * round(abs(val) + 1e-12, digits) + 0.0


# ---------------------------------------------------------------------------
# Pitch Detection & Note Parsing
# ---------------------------------------------------------------------------

def _resolve_note_or_freq(note_spec: Union[str, int, float]) -> Tuple[str, float, float]:
    """Resolves a note name ('C4'), MIDI number (60), or Hz ('440Hz') to `(note_name, midi, freq_hz)`."""
    if isinstance(note_spec, (int, float)) and not isinstance(note_spec, bool):
        val = float(note_spec)
        if 0.0 <= val <= 127.0:
            midi_val = val
            freq_hz = midi_to_hz(midi_val)
            return midi_to_note(round(midi_val)), midi_val, freq_hz
        if 20.0 <= val <= 20000.0:
            midi_val = hz_to_midi(val)
            return midi_to_note(round(midi_val)), midi_val, val
        raise ValueError(f"Numeric note must be MIDI (0..127) or Hz (20..20000), got {note_spec!r}")

    s = str(note_spec).strip()
    hz_match = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*hz$", s, re.IGNORECASE)
    if hz_match:
        freq_hz = float(hz_match.group(1))
        if not (20.0 <= freq_hz <= 20000.0):
            raise ValueError(f"Frequency must be between 20 and 20000 Hz, got {note_spec!r}")
        midi_val = hz_to_midi(freq_hz)
        return midi_to_note(round(midi_val)), midi_val, freq_hz

    try:
        midi_val = float(note_to_midi(s))
    except Exception as exc:
        raise ValueError(
            f"Invalid note specification {note_spec!r}: expected note name (e.g. 'C4', 'A3'), "
            f"MIDI number (0..127), or frequency (e.g. '440Hz')."
        ) from exc
    freq_hz = midi_to_hz(midi_val)
    note_name = midi_to_note(round(midi_val))
    return note_name, midi_val, freq_hz


def detect_fundamental_hz(samples: Sequence[float], sample_rate: int) -> float:
    """Estimates the fundamental frequency `f0` (Hz) of a monophonic note signal."""
    n = len(samples)
    if n < 64 or sample_rate <= 0:
        return 261.6256  # C4 fallback

    # Choose a window near the loudest region of the note
    hop = max(64, sample_rate // 50)
    best_start = 0
    best_energy = -1.0
    win_len = min(n, 4096 if sample_rate >= 32000 else 2048)
    for start in range(0, max(1, n - win_len + 1), hop):
        chunk = samples[start : start + win_len]
        arr = np.asarray(chunk, dtype=np.float64)
        e = float(np.dot(arr, arr))
        if e > best_energy:
            best_energy = e
            best_start = start

    if best_energy <= 1e-12:
        return 261.6256

    seg = samples[best_start : best_start + win_len]
    hann = _hann_window(len(seg))
    windowed = [seg[i] * hann[i] for i in range(len(seg))]
    n_fft = max(16384, _next_pow2(len(seg) * 4))
    mag_sq = _rfft_mag_sq(windowed, n_fft)
    acf = _autocorrelation_from_power(mag_sq, n_fft)

    if acf[0] <= 1e-12:
        return 261.6256

    min_lag = max(2, int(sample_rate / 2200.0))
    max_lag = min(len(seg) // 2, int(sample_rate / 24.0))
    if max_lag <= min_lag + 2:
        return 261.6256

    # Normalize autocorrelation by tapering overlap (McLeod NSDF style approximation)
    norm_acf: List[float] = [0.0] * (max_lag + 1)
    r0 = acf[0]
    for lag in range(min_lag, max_lag + 1):
        taper = max(0.25, 1.0 - lag / float(len(seg)))
        norm_acf[lag] = (acf[lag] / r0) / taper

    mag = [math.sqrt(v) for v in mag_sq]
    bin_hz = sample_rate / float(n_fft)
    min_spec_bin = max(2, int(math.ceil(24.0 / bin_hz)))
    max_spec_bin = min(len(mag) - 3, int(math.floor(min(0.45 * sample_rate, 16000.0) / bin_hz)))
    max_spec_mag = max(mag[min_spec_bin : max_spec_bin + 1], default=0.0)

    # Find local maxima strictly after the first zero crossing so monotonic low-frequency
    # rolloff near min_lag (e.g. C1 = 32.7 Hz or damped sub-bass kicks) never snaps to 2205 Hz.
    passed_zero = norm_acf[min_lag] <= 0.0
    peaks: List[Tuple[int, float]] = []
    for lag in range(min_lag + 1, max_lag):
        if norm_acf[lag] <= 0.0:
            passed_zero = True
            continue
        if passed_zero and norm_acf[lag] >= norm_acf[lag - 1] and norm_acf[lag] >= norm_acf[lag + 1]:
            peaks.append((lag, norm_acf[lag]))

    global_max = max((val for _, val in peaks), default=0.0)
    if peaks and global_max > 0.05:
        chosen_lag = max(peaks, key=lambda item: item[1])[0]
        threshold = 0.82 * global_max
        for lag, val in peaks:
            if val >= threshold:
                chosen_lag = lag
                break

        if min_lag < chosen_lag < max_lag:
            delta, _ = _parabolic_peak(
                norm_acf[chosen_lag - 1], norm_acf[chosen_lag], norm_acf[chosen_lag + 1]
            )
            refined_lag = chosen_lag + delta
        else:
            refined_lag = float(chosen_lag)

        f_acf = max(27.5, min(4186.0, sample_rate / refined_lag))
    elif max_spec_mag > 1e-9:
        best_b = max(range(min_spec_bin, max_spec_bin + 1), key=lambda b: mag[b])
        if 0 < best_b < len(mag) - 1:
            delta_b, _ = _parabolic_peak(mag[best_b - 1], mag[best_b], mag[best_b + 1])
            f_spec = (best_b + delta_b) * bin_hz
        else:
            f_spec = best_b * bin_hz
        return max(27.5, min(4186.0, f_spec))
    else:
        return 261.6256

    # Guard against subharmonic / inharmonic-mode candidates whose fundamental bin has
    # negligible energy (< -25 dB) relative to the lowest prominent spectral peak (>= -25 dB).
    prom_rel_linear = 10.0 ** (-25.0 / 20.0)  # -25 dB
    prom_thresh = max_spec_mag * prom_rel_linear

    cand_spec_peaks: List[Tuple[float, float]] = []
    if max_spec_mag > 1e-9:
        pad_factor = max(1, int(round(n_fft / float(max(1, len(seg))))))
        bg_hw = max(6, 3 * pad_factor)
        for b in range(min_spec_bin, max_spec_bin + 1):
            val = mag[b]
            if val < prom_thresh:
                continue
            if val >= mag[b - 1] and val >= mag[b + 1] and (val > mag[b - 1] or val > mag[b + 1]):
                bg_lo = max(1, b - bg_hw)
                bg_hi = min(len(mag) - 1, b + bg_hw)
                sub = sorted(mag[bg_lo : bg_hi + 1])
                bg = sub[len(sub) // 3]
                if val < 3.5 * bg:
                    continue
                d_bin, lpk = _parabolic_peak(
                    math.log(max(1e-12, mag[b - 1])),
                    math.log(max(1e-12, val)),
                    math.log(max(1e-12, mag[b + 1])),
                )
                cand_spec_peaks.append(((b + d_bin) * bin_hz, math.exp(lpk)))

    cand_spec_peaks.sort(key=lambda x: x[1], reverse=True)
    kept_spec_peaks: List[Tuple[float, float]] = []
    min_sep_hz = max(18.0, 3.0 * (sample_rate / 8192.0))
    for f_c, m_c in cand_spec_peaks:
        if any(
            abs(f_c - f_k) < min_sep_hz or abs(f_c - f_k) / max(f_c, f_k) < 0.04
            for f_k, _ in kept_spec_peaks
        ):
            continue
        kept_spec_peaks.append((f_c, m_c))
    kept_spec_peaks.sort(key=lambda x: x[0])

    pitch_peaks = [(f_p, m_p) for f_p, m_p in kept_spec_peaks if 27.5 <= f_p <= 4186.0]
    if pitch_peaks:
        f_lowest, lowest_mag = pitch_peaks[0]
        b_acf_lo = max(1, int(math.floor(0.98 * f_acf / bin_hz)))
        b_acf_hi = min(len(mag) - 2, int(math.ceil(1.02 * f_acf / bin_hz)))
        if f_acf < 0.975 * f_lowest:
            lobe_guard_bin = max(1, int(math.floor(0.96 * f_lowest / bin_hz))) - 1
            b_acf_hi = min(b_acf_hi, lobe_guard_bin)
        acf_fund_mag = max(mag[b_acf_lo : max(b_acf_lo, b_acf_hi) + 1], default=0.0)

        # Preserve missing-fundamental harmonic tones when true consecutive integer harmonics
        # of f_acf exist (e.g. 2*f0, 3*f0, 4*f0), while rejecting subharmonic candidates on
        # inharmonic bars/bells or non-consecutive harmonic subsets.
        acf_harmonics: List[int] = []
        all_peaks_harmonic_to_acf = len(kept_spec_peaks) >= 2
        for f_p, _ in kept_spec_peaks[:5]:
            ratio_acf = f_p / max(1e-6, f_acf)
            h_num = int(round(ratio_acf))
            if h_num < 1 or abs(ratio_acf - h_num) > 0.02 * h_num:
                all_peaks_harmonic_to_acf = False
                break
            acf_harmonics.append(h_num)
        has_consecutive_acf_harmonics = (
            all_peaks_harmonic_to_acf
            and any((h + 1) in acf_harmonics for h in acf_harmonics)
        )
        if has_consecutive_acf_harmonics and f_acf < 0.975 * f_lowest:
            f_harm_est = sum(
                f_p / h_num for (f_p, _), h_num in zip(kept_spec_peaks[:5], acf_harmonics)
            ) / len(acf_harmonics)
            return max(27.5, min(4186.0, f_harm_est))

        is_inharmonic = any(
            abs((f_p / f_lowest) - round(f_p / f_lowest)) > 0.02 * round(f_p / f_lowest)
            for f_p, _ in kept_spec_peaks[1:5]
            if f_p > 1.3 * f_lowest
        )
        if (
            acf_fund_mag < lowest_mag * prom_rel_linear
            or f_acf < 0.975 * f_lowest
            or f_acf > 1.025 * f_lowest
            or is_inharmonic
        ):
            return max(27.5, min(4186.0, f_lowest))

    return f_acf


# ---------------------------------------------------------------------------
# Core Signal Analysis (6 Comparison Metrics + Additive Fit)
# ---------------------------------------------------------------------------

def _compute_envelope_and_attack(
    samples: Sequence[float], sample_rate: int
) -> Tuple[float, int, int, int]:
    """Computes 10%-90% attack time (seconds) and `(onset_idx, peak_idx, end_idx)`."""
    n = len(samples)
    if n == 0 or sample_rate <= 0:
        return 0.0, 0, 0, 0

    hop = max(16, int(round(0.002 * sample_rate)))  # 2 ms hop
    win = max(32, int(round(0.005 * sample_rate)))  # 5 ms RMS window

    arr = np.asarray(samples, dtype=np.float64)
    sq = arr * arr
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(0, n, hop)
    ends = np.minimum(n, starts + win)
    counts = np.maximum(1, ends - starts)
    env = np.sqrt((csum[ends] - csum[starts]) / counts).tolist()

    if not env:
        return 0.0, 0, 0, n

    peak_val = max(env)
    if peak_val <= 1e-7:
        return 0.0, 0, 0, n

    # Find first peak that reaches >= 92% of global maximum (handles flat sustains cleanly)
    peak_frame = 0
    for idx, val in enumerate(env):
        if val >= 0.92 * peak_val:
            peak_frame = idx
            break
    # Walk forward while still rising to the immediate local maximum
    while peak_frame + 1 < len(env) and env[peak_frame + 1] >= env[peak_frame]:
        peak_frame += 1

    local_peak = env[peak_frame]
    thr_10 = 0.10 * local_peak
    thr_90 = 0.90 * local_peak

    # Scan backward from peak_frame to find last point <= 10%
    f_10 = 0.0
    for i in range(peak_frame, -1, -1):
        if env[i] <= thr_10:
            if i + 1 <= peak_frame and env[i + 1] > env[i]:
                frac = (thr_10 - env[i]) / (env[i + 1] - env[i])
                f_10 = i + max(0.0, min(1.0, frac))
            else:
                f_10 = float(i)
            break

    # Scan forward from int(f_10) to peak_frame to find first point >= 90%
    f_90 = float(peak_frame)
    for i in range(int(f_10), peak_frame + 1):
        if env[i] >= thr_90:
            if i > 0 and env[i] > env[i - 1]:
                frac = (thr_90 - env[i - 1]) / (env[i] - env[i - 1])
                f_90 = (i - 1) + max(0.0, min(1.0, frac))
            else:
                f_90 = float(i)
            break

    hop_sec = hop / float(sample_rate)
    attack_sec = max(0.0, (f_90 - f_10) * hop_sec)

    # Onset and end sample indices
    onset_frame = 0
    for i, val in enumerate(env):
        if val >= 0.05 * peak_val:
            onset_frame = i
            break
    end_frame = len(env) - 1
    for i in range(len(env) - 1, onset_frame, -1):
        if env[i] >= 0.02 * peak_val:
            end_frame = i
            break

    onset_idx = min(n - 1, onset_frame * hop)
    peak_idx = min(n - 1, peak_frame * hop)
    end_idx = min(n, max(onset_idx + 1, (end_frame + 1) * hop))
    return attack_sec, onset_idx, peak_idx, end_idx


def _measure_vibrato(
    samples: Sequence[float],
    sample_rate: int,
    f0_hz: float,
    onset_idx: int,
    end_idx: int,
) -> Tuple[float, float]:
    """Measures `(vibrato_rate_hz, vibrato_depth_semitones)` via short-time heterodyne phase tracking."""
    active_len = end_idx - onset_idx
    if active_len < int(0.18 * sample_rate) or f0_hz <= 20.0 or sample_rate <= 0:
        return 0.0, 0.0

    # Heterodyne window covering ~4 periods of f0, clamped between 6 ms and 22 ms
    win_len = max(int(round(0.006 * sample_rate)), min(int(round(0.022 * sample_rate)), int(round(4.0 * sample_rate / f0_hz))))
    hop = max(16, int(round(0.005 * sample_rate)))  # 5 ms hop (200 Hz frame rate)
    if active_len <= win_len + 8 * hop:
        return 0.0, 0.0

    hann = _hann_window(win_len)
    omega = _TWO_PI * f0_hz / sample_rate

    # Compute complex heterodyne projections z[m] across the active note
    starts = list(range(onset_idx, end_idx - win_len + 1, hop))
    if len(starts) < 12:
        return 0.0, 0.0

    phases: List[float] = []
    mags: List[float] = []

    arr = np.asarray(samples, dtype=np.float64)
    w_arr = np.asarray(hann, dtype=np.float64)
    idx_vec = np.arange(win_len, dtype=np.float64)
    cos_base = w_arr * np.cos(omega * idx_vec)
    sin_base = -w_arr * np.sin(omega * idx_vec)
    for s_idx in starts:
        seg = arr[s_idx : s_idx + win_len]
        re0 = float(np.dot(seg, cos_base))
        im0 = float(np.dot(seg, sin_base))
        # Rotate by carrier phase exp(-j * omega * s_idx)
        ang0 = omega * s_idx
        c0 = math.cos(ang0)
        s0 = -math.sin(ang0)
        re = re0 * c0 - im0 * s0
        im = re0 * s0 + im0 * c0
        mags.append(math.hypot(re, im))
        phases.append(math.atan2(im, re))

    max_mag = max(mags, default=0.0)
    if max_mag <= 1e-7:
        return 0.0, 0.0

    # Instantaneous frequency from unwrapped phase differences
    hop_sec = hop / float(sample_rate)
    inst_semitones: List[float] = []
    valid_times: List[float] = []
    for m in range(1, len(phases)):
        if mags[m] < 0.08 * max_mag or mags[m - 1] < 0.08 * max_mag:
            continue
        dphi = phases[m] - phases[m - 1]
        # Wrap to [-pi, pi]
        while dphi > math.pi:
            dphi -= _TWO_PI
        while dphi < -math.pi:
            dphi += _TWO_PI
        df = dphi / (_TWO_PI * hop_sec)
        f_inst = max(20.0, f0_hz + df)
        semi = 12.0 * math.log2(f_inst / f0_hz)
        inst_semitones.append(semi)
        valid_times.append(m * hop_sec)

    # Trim first 30 ms and last 20 ms to avoid attack/release phase transients
    if len(inst_semitones) > 16:
        trim_head = min(6, len(inst_semitones) // 6)
        trim_tail = min(4, len(inst_semitones) // 8)
        inst_semitones = inst_semitones[trim_head : len(inst_semitones) - trim_tail]
        valid_times = valid_times[trim_head : len(valid_times) - trim_tail]

    m_cnt = len(inst_semitones)
    if m_cnt < 12:
        return 0.0, 0.0

    # Detrend linear pitch drift/slide so only periodic modulation remains
    t_mean = sum(valid_times) / m_cnt
    s_mean = sum(inst_semitones) / m_cnt
    t_var = sum((t - t_mean) ** 2 for t in valid_times)
    if t_var > 1e-9:
        slope = sum((valid_times[i] - t_mean) * (inst_semitones[i] - s_mean) for i in range(m_cnt)) / t_var
    else:
        slope = 0.0
    detrended = [inst_semitones[i] - (s_mean + slope * (valid_times[i] - t_mean)) for i in range(m_cnt)]

    # Focus on the active vibrato region (handles delayed vibrato `vibrato_delay > 0`)
    abs_devs = [abs(v) for v in detrended]
    win_dev = max(3, min(15, m_cnt // 4))
    local_env = [
        sum(abs_devs[max(0, i - win_dev) : min(m_cnt, i + win_dev + 1)])
        / len(abs_devs[max(0, i - win_dev) : min(m_cnt, i + win_dev + 1)])
        for i in range(m_cnt)
    ]
    peak_local = max(local_env, default=0.0)
    if peak_local < 0.012:
        return 0.0, 0.0

    active_indices = [i for i, le in enumerate(local_env) if le >= 0.45 * peak_local]
    if len(active_indices) >= 10:
        sub_s = [detrended[i] for i in active_indices]
        sub_t = [valid_times[i] for i in active_indices]
    else:
        sub_s = detrended
        sub_t = valid_times

    sub_mean = sum(sub_s) / len(sub_s)
    sub_s = [v - sub_mean for v in sub_s]
    total_var = sum(v * v for v in sub_s) / len(sub_s)
    if total_var < 1e-5:
        return 0.0, 0.0

    # Sweep candidate vibrato rates in [2.0 Hz, 12.0 Hz] in 0.1 Hz steps, then refine by 0.02 Hz
    best_rate = 0.0
    best_amp_sq = -1.0
    n_sub = len(sub_s)
    for step_idx in range(20, 121):
        rate = step_idx * 0.1
        w = _TWO_PI * rate
        c_sum = sum(sub_s[i] * math.cos(w * sub_t[i]) for i in range(n_sub))
        s_sum = sum(sub_s[i] * math.sin(w * sub_t[i]) for i in range(n_sub))
        amp_sq = (2.0 / n_sub) ** 2 * (c_sum * c_sum + s_sum * s_sum)
        if amp_sq > best_amp_sq:
            best_amp_sq = amp_sq
            best_rate = rate

    # Fine search around best_rate
    r_lo = max(2.0, best_rate - 0.15)
    r_hi = min(12.0, best_rate + 0.15)
    fine_steps = 30
    for k in range(fine_steps + 1):
        rate = r_lo + (r_hi - r_lo) * (k / fine_steps)
        w = _TWO_PI * rate
        c_sum = sum(sub_s[i] * math.cos(w * sub_t[i]) for i in range(n_sub))
        s_sum = sum(sub_s[i] * math.sin(w * sub_t[i]) for i in range(n_sub))
        amp_sq = (2.0 / n_sub) ** 2 * (c_sum * c_sum + s_sum * s_sum)
        if amp_sq > best_amp_sq:
            best_amp_sq = amp_sq
            best_rate = rate

    # Verify periodic coherence (sinusoidal energy must explain >= 35% of pitch variance)
    coherence = (0.5 * best_amp_sq) / max(1e-9, total_var)
    # Robust peak depth estimate from RMS of active region (sqrt(2) * RMS for sine)
    depth_semi = math.sqrt(max(best_amp_sq, 1.8 * total_var * min(1.0, coherence)))
    if coherence < 0.35 or depth_semi < 0.02:
        return 0.0, 0.0

    return _stabilize(best_rate, 2), _stabilize(depth_semi, 3)


def analyze_note_audio(
    samples: Sequence[float],
    sample_rate: int,
    f0_hint: Optional[float] = None,
    mode: str = "additive",
    max_partials: int = NUM_PARTIALS,
    ratios_hint: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Analyzes a monophonic audio buffer and returns all 6 comparison metrics + additive/modal fit."""
    n = len(samples)
    if n == 0 or sample_rate <= 0:
        empty_bands = {str(fc): _SILENCE_DB for fc in OCTAVE_BAND_CENTERS}
        return {
            "duration_seconds": 0.0,
            "f0_hz": f0_hint or 261.63,
            "rms_db": _SILENCE_DB,
            "peak_db": _SILENCE_DB,
            "centroid_hz": 0.0,
            "crest_db": 0.0,
            "attack_seconds": 0.0,
            "attack_ms": 0.0,
            "nhr_db": 0.0,
            "nhr_ratio": 1.0,
            "vibrato_rate_hz": 0.0,
            "vibrato_depth_semitones": 0.0,
            "inharmonicity": 0.0,
            "partial_decay": 0.0,
            "octave_bands_db": empty_bands,
            "partials": [],
            "modal_ratios": [1.0],
            "modal_partials": [1.0],
            "modal_partial_decay": [0.0],
        }

    # 1. Global level & timbre stats
    arr = np.asarray(samples, dtype=np.float64)
    peak = float(np.max(np.abs(arr)))
    sum_sq = float(np.dot(arr, arr))
    diffs = np.diff(arr)
    diff_sq = float(arr[0] * arr[0] + np.dot(diffs, diffs))
    rms = math.sqrt(sum_sq / n)
    centroid_hz, crest_db = _timbre_stats(peak, rms, sum_sq, diff_sq, sample_rate)

    # 2. Attack time and active region [onset_idx, end_idx]
    attack_sec, onset_idx, peak_idx, end_idx = _compute_envelope_and_attack(samples, sample_rate)
    f0_hz = float(f0_hint) if f0_hint is not None and f0_hint > 0.0 else detect_fundamental_hz(samples, sample_rate)

    # 3. High-resolution spectrum near peak to measure exact partial frequencies & inharmonicity B
    spec_win_len = min(max(512, end_idx - onset_idx), 4096)
    spec_n_fft = max(8192, _next_pow2(spec_win_len * 2))
    hann_spec = _hann_window(spec_win_len)
    hann_spec_sum = sum(hann_spec) or 1.0

    # Average 3 overlapping windows across the early/mid body so all partials are captured
    avg_mag: List[float] = [0.0] * (spec_n_fft // 2 + 1)
    span = max(1, (end_idx - onset_idx) - spec_win_len)
    probe_offsets = (
        onset_idx,
        min(onset_idx + span // 4, max(onset_idx, peak_idx)),
        onset_idx + span // 2,
    )
    for p_start in probe_offsets:
        seg = samples[p_start : p_start + spec_win_len]
        if len(seg) < spec_win_len:
            seg = list(seg) + [0.0] * (spec_win_len - len(seg))
        w_seg = [seg[i] * hann_spec[i] for i in range(spec_win_len)]
        msq = _rfft_mag_sq(w_seg, spec_n_fft)
        for b_i, val in enumerate(msq):
            avg_mag[b_i] += math.sqrt(val) * (2.0 / hann_spec_sum) / len(probe_offsets)

    bin_hz = sample_rate / float(spec_n_fft)
    nyquist_limit = 0.45 * sample_rate

    # Refine fundamental f1 around f0_hz (if f0_hint is given, stay within ±3%)
    b1_nom = f0_hz / bin_hz
    b1_lo = max(1, int(math.floor(b1_nom * 0.96)))
    b1_hi = min(len(avg_mag) - 2, int(math.ceil(b1_nom * 1.04)))
    if b1_hi > b1_lo:
        b1_peak = max(range(b1_lo, b1_hi + 1), key=lambda b: avg_mag[b])
        if b1_lo < b1_peak < b1_hi and avg_mag[b1_peak] > 1e-6:
            d_bin, _ = _parabolic_peak(
                math.log(max(1e-12, avg_mag[b1_peak - 1])),
                math.log(max(1e-12, avg_mag[b1_peak])),
                math.log(max(1e-12, avg_mag[b1_peak + 1])),
            )
            f1_refined = (b1_peak + d_bin) * bin_hz
        else:
            f1_refined = f0_hz
    else:
        f1_refined = f0_hz

    base_f0 = f0_hz if f0_hint is not None else f1_refined

    # Search for partials 1..16 and estimate inharmonicity B
    measured_freqs: List[float] = []
    measured_mags: List[float] = []
    is_local_peak: List[bool] = []
    for k in range(1, NUM_PARTIALS + 1):
        f_nom = k * base_f0
        if f_nom >= nyquist_limit:
            measured_freqs.append(f_nom)
            measured_mags.append(0.0)
            is_local_peak.append(False)
            continue
        f_min = k * base_f0 * 0.985
        f_max = min(nyquist_limit, k * base_f0 * math.sqrt(1.0 + 0.02 * k * k) * 1.015)
        b_lo = max(1, int(math.floor(f_min / bin_hz)))
        b_hi = min(len(avg_mag) - 2, int(math.ceil(f_max / bin_hz)))
        if b_hi <= b_lo:
            measured_freqs.append(f_nom)
            measured_mags.append(0.0)
            is_local_peak.append(False)
            continue
        b_pk = max(range(b_lo, b_hi + 1), key=lambda b: avg_mag[b])
        pk_val = avg_mag[b_pk]
        # Check if b_pk is a genuine spectral peak above surrounding background
        bg_lo = max(1, b_lo - 3)
        bg_hi = min(len(avg_mag) - 1, b_hi + 3)
        bg_floor = min(avg_mag[bg_lo], avg_mag[bg_hi])
        local_max = (b_lo < b_pk < b_hi) and (pk_val > 2.5 * bg_floor) and (pk_val >= avg_mag[b_pk - 1]) and (pk_val >= avg_mag[b_pk + 1])
        if local_max and pk_val > 1e-6:
            d_bin, _ = _parabolic_peak(
                math.log(max(1e-12, avg_mag[b_pk - 1])),
                math.log(max(1e-12, avg_mag[b_pk])),
                math.log(max(1e-12, avg_mag[b_pk + 1])),
            )
            f_est = (b_pk + d_bin) * bin_hz
        else:
            f_est = f_nom
        measured_freqs.append(f_est)
        measured_mags.append(pk_val)
        is_local_peak.append(local_max)

    max_spec_mag = max(measured_mags, default=0.0)
    b_num = 0.0
    b_den = 0.0
    f1_ref = measured_freqs[0] if (is_local_peak[0] and measured_mags[0] > 0.1 * max_spec_mag) else base_f0
    for k in range(2, NUM_PARTIALS + 1):
        idx = k - 1
        if not is_local_peak[idx] or measured_mags[idx] < 0.04 * max_spec_mag:
            continue
        ratio = measured_freqs[idx] / (k * f1_ref)
        b_k = (ratio * ratio - 1.0) / (k * k - 1.0)
        if -0.0002 <= b_k <= 0.025:
            w_b = (measured_mags[idx] ** 2) * (k * k - 1.0)
            b_num += max(0.0, b_k) * w_b
            b_den += w_b

    inharmonicity = (b_num / b_den) if b_den > 0.0 else 0.0
    if inharmonicity < 5e-5:
        inharmonicity = 0.0
    else:
        inharmonicity = _stabilize(inharmonicity, 6)

    # Canonical partial frequencies with fitted inharmonicity
    partial_freqs: List[float] = [
        k * base_f0 * math.sqrt(1.0 + inharmonicity * k * k)
        for k in range(1, NUM_PARTIALS + 1)
    ]

    # Peak-pick prominent non-integer modal partials from the high-resolution FFT spectrum
    max_modal_count = max(1, min(NUM_PARTIALS, int(max_partials)))
    if ratios_hint is not None and len(ratios_hint) > 0:
        modal_ratios_raw: List[float] = [
            _stabilize(max(1e-4, float(r)), 4) for r in list(ratios_hint)[:max_modal_count]
        ]
        modal_freqs: List[float] = [r * base_f0 for r in modal_ratios_raw]
    else:
        b1_pk_modal = max(1, min(len(avg_mag) - 2, int(round(base_f0 / bin_hz))))
        if b1_hi > b1_lo:
            b1_pk_modal = max(range(b1_lo, b1_hi + 1), key=lambda b: avg_mag[b])
        f1_modal_mag = avg_mag[b1_pk_modal]
        max_bin_mag = max(avg_mag[1:], default=0.0)
        min_modal_bin = max(2, int(math.ceil(1.15 * base_f0 / bin_hz)))
        max_modal_bin = min(len(avg_mag) - 3, int(math.floor(nyquist_limit / bin_hz)))

        modal_candidates: List[Tuple[float, float]] = []
        if max_bin_mag > 1e-9:
            for b in range(min_modal_bin, max_modal_bin + 1):
                val = avg_mag[b]
                if val < 0.008 * max_bin_mag:
                    continue
                if (
                    val >= avg_mag[b - 1]
                    and val >= avg_mag[b + 1]
                    and (val > avg_mag[b - 1] or val > avg_mag[b + 1])
                ):
                    bg_lo_m = max(1, b - 6)
                    bg_hi_m = min(len(avg_mag) - 1, b + 6)
                    sub_m = sorted(avg_mag[bg_lo_m : bg_hi_m + 1])
                    bg_m = sub_m[len(sub_m) // 3]
                    prom_m = val / max(1e-12, bg_m)
                    if prom_m < 7.5:
                        continue
                    d_bin_m, _ = _parabolic_peak(
                        math.log(max(1e-12, avg_mag[b - 1])),
                        math.log(max(1e-12, val)),
                        math.log(max(1e-12, avg_mag[b + 1])),
                    )
                    f_est_m = (b + d_bin_m) * bin_hz
                    modal_candidates.append((val, f_est_m))

        modal_candidates.sort(key=lambda x: x[0], reverse=True)
        picked_modes: List[Tuple[float, float]] = [(f1_modal_mag, base_f0)]
        min_sep_hz = max(40.0, 7.0 * bin_hz, 0.18 * base_f0)
        skirt_sep_hz = max(80.0, 15.0 * bin_hz, 0.28 * base_f0)
        for val_c, f_cand in modal_candidates:
            if len(picked_modes) >= max_modal_count:
                break
            too_close = False
            for p_mag, p_freq in picked_modes:
                df = abs(f_cand - p_freq)
                if df < min_sep_hz or df / max(f_cand, p_freq) < 0.03:
                    too_close = True
                    break
                if df < skirt_sep_hz and val_c < 0.06 * p_mag:
                    too_close = True
                    break
            if not too_close:
                picked_modes.append((val_c, f_cand))

        picked_rest = sorted(picked_modes[1:], key=lambda x: x[1])
        modal_freqs = [base_f0] + [f for _, f in picked_rest]
        modal_ratios_raw = [1.0] + [
            _stabilize(f / max(1e-6, base_f0), 4) for f in modal_freqs[1:]
        ]

    num_modal = len(modal_freqs)

    # 4. Short-time frame analysis across the active note (up to 16 frames)
    active_span = max(1, end_idx - onset_idx)
    frame_win_len = 2048 if base_f0 >= 90.0 else 4096
    frame_win_len = min(frame_win_len, max(256, active_span))
    frame_n_fft = max(4096, _next_pow2(frame_win_len))
    hann_frame = _hann_window(frame_win_len)
    hann_frame_sum = sum(hann_frame) or 1.0
    inv_frame_norm = 2.0 / hann_frame_sum
    frame_bin_hz = sample_rate / float(frame_n_fft)

    num_frames = 16
    if active_span <= frame_win_len:
        frame_starts = [onset_idx]
    else:
        step_span = active_span - frame_win_len
        frame_starts = [
            onset_idx + int(round(step_span * (m / float(num_frames - 1))))
            for m in range(num_frames)
        ]

    frame_times: List[float] = [
        (s_idx + 0.5 * frame_win_len - onset_idx) / float(sample_rate)
        for s_idx in frame_starts
    ]

    # Accumulators for octave bands, NHR, and partial trajectories A_k(t_m)
    avg_power_bins: List[float] = [0.0] * (frame_n_fft // 2 + 1)
    partial_trajectories: List[List[float]] = [[] for _ in range(NUM_PARTIALS)]
    partial_clean_trajectories: List[List[float]] = [[] for _ in range(NUM_PARTIALS)]
    modal_trajectories: List[List[float]] = [[] for _ in range(num_modal)]
    modal_clean_trajectories: List[List[float]] = [[] for _ in range(num_modal)]
    total_harm_power = 0.0
    total_noise_power = 0.0

    # Half-width of Hann main lobe integration in bins
    bin_spacing = base_f0 / frame_bin_hz
    lobe_hw = max(1, min(2, int((bin_spacing - 1.0) // 2))) if bin_spacing >= 3.5 else 1
    hann_lobe_factor = 1.5 if lobe_hw >= 1 else 1.0

    max_harm_count = min(64, int(nyquist_limit / max(20.0, base_f0)))
    is_modal_mode = _strip_colon(mode or "additive").lower() == "modal"

    for s_idx in frame_starts:
        seg = samples[s_idx : s_idx + frame_win_len]
        if len(seg) < frame_win_len:
            seg = list(seg) + [0.0] * (frame_win_len - len(seg))
        w_seg = [seg[i] * hann_frame[i] for i in range(frame_win_len)]
        msq = _rfft_mag_sq(w_seg, frame_n_fft)
        scale_sq = inv_frame_norm * inv_frame_norm
        scaled_power = [v * scale_sq for v in msq]

        for b_i, pv in enumerate(scaled_power):
            avg_power_bins[b_i] += pv / len(frame_starts)

        # Measure partials 1..16 in this frame
        for k_idx in range(NUM_PARTIALS):
            fk = partial_freqs[k_idx]
            if fk >= nyquist_limit:
                partial_trajectories[k_idx].append(0.0)
                partial_clean_trajectories[k_idx].append(0.0)
                continue
            b_center = int(round(fk / frame_bin_hz))
            b_lo = max(1, b_center - lobe_hw)
            b_hi = min(len(scaled_power) - 1, b_center + lobe_hw)
            lobe_sum = sum(scaled_power[b_lo : b_hi + 1])

            # Estimate local inter-harmonic noise floor between partials
            inter_lo = max(1, int(round((fk - 0.45 * base_f0) / frame_bin_hz)))
            inter_hi = min(len(scaled_power) - 1, int(round((fk + 0.45 * base_f0) / frame_bin_hz)))
            noise_per_bin = min(scaled_power[inter_lo], scaled_power[inter_hi])
            n_bins = b_hi - b_lo + 1
            clean_sum = max(0.0, lobe_sum - n_bins * noise_per_bin * 1.5)

            amp_raw = math.sqrt(lobe_sum / hann_lobe_factor)
            amp_clean = math.sqrt(clean_sum / hann_lobe_factor)
            partial_trajectories[k_idx].append(amp_raw)
            partial_clean_trajectories[k_idx].append(amp_clean)

        # Measure modal partials in this frame
        for m_idx in range(num_modal):
            f_m = modal_freqs[m_idx]
            if f_m >= nyquist_limit:
                modal_trajectories[m_idx].append(0.0)
                modal_clean_trajectories[m_idx].append(0.0)
                continue
            b_center_m = int(round(f_m / frame_bin_hz))
            b_lo_m = max(1, b_center_m - lobe_hw)
            b_hi_m = min(len(scaled_power) - 1, b_center_m + lobe_hw)
            lobe_sum_m = sum(scaled_power[b_lo_m : b_hi_m + 1])

            inter_lo_m = max(1, int(round((f_m - 0.45 * base_f0) / frame_bin_hz)))
            inter_hi_m = min(len(scaled_power) - 1, int(round((f_m + 0.45 * base_f0) / frame_bin_hz)))
            noise_per_bin_m = min(scaled_power[inter_lo_m], scaled_power[inter_hi_m])
            n_bins_m = b_hi_m - b_lo_m + 1
            clean_sum_m = max(0.0, lobe_sum_m - n_bins_m * noise_per_bin_m * 1.5)

            modal_trajectories[m_idx].append(math.sqrt(lobe_sum_m / hann_lobe_factor))
            modal_clean_trajectories[m_idx].append(math.sqrt(clean_sum_m / hann_lobe_factor))

        # Compute Harmonic vs Noise power across the spectrum for NHR
        min_bin = max(1, int(math.ceil(20.0 / frame_bin_hz)))
        max_bin = min(len(scaled_power) - 1, int(math.floor(nyquist_limit / frame_bin_hz)))
        pad_ratio = max(1, int(round(frame_n_fft / float(max(1, frame_win_len)))))
        harm_hw = min(max(1, int((bin_spacing - 1.0) // 2)), max(3, 2 * pad_ratio + 1))
        harm_mask = [False] * (max_bin + 1)
        for hk in range(1, max_harm_count + 1):
            f_hk = hk * base_f0 * math.sqrt(1.0 + inharmonicity * hk * hk)
            if f_hk >= nyquist_limit:
                break
            b_c = int(round(f_hk / frame_bin_hz))
            for b_m in range(max(min_bin, b_c - harm_hw), min(max_bin, b_c + harm_hw) + 1):
                harm_mask[b_m] = True
        if is_modal_mode or ratios_hint is not None:
            for f_mk in modal_freqs:
                if f_mk >= nyquist_limit:
                    continue
                b_c = int(round(f_mk / frame_bin_hz))
                for b_m in range(max(min_bin, b_c - harm_hw), min(max_bin, b_c + harm_hw) + 1):
                    harm_mask[b_m] = True

        frame_h_pow = 0.0
        frame_n_pow = 0.0
        for b_i in range(min_bin, max_bin + 1):
            if harm_mask[b_i]:
                frame_h_pow += scaled_power[b_i]
            else:
                frame_n_pow += scaled_power[b_i]
        total_harm_power += frame_h_pow
        total_noise_power += frame_n_pow

    # 5. Noise-to-Harmonic Ratio (NHR)
    if total_harm_power <= 1e-15:
        nhr_ratio = 1.0
        nhr_db = 0.0
    else:
        nhr_ratio = max(1e-6, total_noise_power / total_harm_power)
        nhr_db = _stabilize(10.0 * math.log10(nhr_ratio), 1)
        nhr_ratio = _stabilize(nhr_ratio, 4)

    # 6. Octave-band spectral envelope (relative dB to total spectrum energy so timbre tilt is level-independent)
    total_spec_pow = sum(avg_power_bins[1:]) or 1e-18
    octave_bands_db: Dict[str, float] = {}
    sqrt2 = math.sqrt(2.0)
    for fc in OCTAVE_BAND_CENTERS:
        f_lo = fc / sqrt2
        f_hi = min(0.5 * sample_rate, fc * sqrt2)
        if f_lo >= 0.5 * sample_rate:
            octave_bands_db[str(fc)] = _SILENCE_DB
            continue
        b_lo = max(1, int(math.ceil(f_lo / frame_bin_hz)))
        b_hi = min(len(avg_power_bins) - 1, int(math.floor(f_hi / frame_bin_hz)))
        if b_hi < b_lo:
            b_lo = b_hi = max(1, min(len(avg_power_bins) - 1, int(round(fc / frame_bin_hz))))
        band_pow = sum(avg_power_bins[b_lo : b_hi + 1])
        rel_rms = math.sqrt(band_pow / total_spec_pow)
        octave_bands_db[str(fc)] = _stabilize(_db(rel_rms), 1)

    # 7. Per-partial decay rates, trajectories over 4 time quarters, and `--fit additive` parameters
    # Find reference partial (usually partial 1, or strongest partial)
    peak_clean_amps = [max(traj, default=0.0) for traj in partial_clean_trajectories]
    max_partial_amp = max(peak_clean_amps, default=0.0) or 1e-9

    # Individual per-partial decay rates alpha_k (1/s) over post-peak frames
    partial_decay_rates: List[float] = []
    for k_idx in range(NUM_PARTIALS):
        traj = partial_trajectories[k_idx]
        pk_val = max(traj, default=0.0)
        if pk_val < 0.02 * max_partial_amp or len(traj) < 3:
            partial_decay_rates.append(0.0)
            continue
        pk_m = traj.index(pk_val)
        # Fit log(A_k(t)) vs t from pk_m while above 6% of pk_val (stop before final release drop-off if possible)
        pts_t: List[float] = []
        pts_y: List[float] = []
        end_m = max(pk_m + 2, int(round(0.80 * len(traj))))
        for m in range(pk_m, min(len(traj), end_m + 1)):
            if traj[m] >= 0.06 * pk_val:
                pts_t.append(frame_times[m])
                pts_y.append(math.log(traj[m]))
            else:
                break
        if len(pts_t) >= 2:
            t_bar = sum(pts_t) / len(pts_t)
            y_bar = sum(pts_y) / len(pts_y)
            t_var = sum((t - t_bar) ** 2 for t in pts_t)
            if t_var > 1e-9:
                slope = sum((pts_t[i] - t_bar) * (pts_y[i] - y_bar) for i in range(len(pts_t))) / t_var
                alpha_k = max(0.0, -slope)
            else:
                alpha_k = 0.0
        else:
            alpha_k = 0.0
        partial_decay_rates.append(_stabilize(alpha_k, 2))

    # Fit scalar `partial_decay` (d) and initial partial weights using log-ratio regression:
    # ln(A_k(t_m) / A_ref(t_m)) = ln(w_k / w_ref) - d * (k - k_ref) * t_m
    # Notice the common ADSR envelope cancels out identically in A_k(t_m) / A_ref(t_m)!
    ref_idx = 0
    if peak_clean_amps[0] < 0.15 * max_partial_amp:
        ref_idx = peak_clean_amps.index(max_partial_amp)
    k_ref = ref_idx + 1

    d_num = 0.0
    d_den = 0.0
    raw_initial_weights: List[float] = [0.0] * NUM_PARTIALS
    raw_initial_weights[ref_idx] = 1.0

    # First pass: estimate partial_decay `d` from differential log-slopes against k_ref
    pair_intercepts: Dict[int, float] = {}
    pair_mean_t: Dict[int, float] = {}
    pair_mean_logr: Dict[int, float] = {}

    for k_idx in range(NUM_PARTIALS):
        if k_idx == ref_idx:
            continue
        if peak_clean_amps[k_idx] < 0.015 * max_partial_amp:
            continue
        k_num = k_idx + 1
        dk = k_num - k_ref
        pts_t = []
        pts_logr = []
        for m in range(len(frame_times)):
            a_k = partial_clean_trajectories[k_idx][m]
            a_r = partial_clean_trajectories[ref_idx][m]
            if a_k >= 0.04 * peak_clean_amps[k_idx] and a_r >= 0.08 * peak_clean_amps[ref_idx]:
                pts_t.append(frame_times[m])
                pts_logr.append(math.log(a_k / a_r))
        if not pts_t:
            continue
        t_bar = sum(pts_t) / len(pts_t)
        r_bar = sum(pts_logr) / len(pts_logr)
        pair_mean_t[k_idx] = t_bar
        pair_mean_logr[k_idx] = r_bar
        t_var = sum((t - t_bar) ** 2 for t in pts_t)
        if len(pts_t) >= 2 and t_var > 1e-6 and dk != 0:
            slope = sum((pts_t[i] - t_bar) * (pts_logr[i] - r_bar) for i in range(len(pts_t))) / t_var
            d_est = -slope / float(dk)
            if d_est > -0.5:
                weight_fit = (peak_clean_amps[k_idx] / max_partial_amp) * abs(dk) * math.sqrt(len(pts_t))
                d_num += max(0.0, d_est) * weight_fit
                d_den += weight_fit
                pair_intercepts[k_idx] = r_bar - slope * t_bar

    if d_den > 0.0:
        fitted_partial_decay = d_num / d_den
    else:
        # Single-partial signal: use partial 1 decay rate if exponential
        fitted_partial_decay = partial_decay_rates[ref_idx]

    if fitted_partial_decay < 0.08:
        fitted_partial_decay = 0.0
    else:
        fitted_partial_decay = _stabilize(fitted_partial_decay, 2)

    # Second pass: compute initial partial weights corrected by fitted_partial_decay to t = 0
    for k_idx in range(NUM_PARTIALS):
        if k_idx == ref_idx:
            raw_initial_weights[k_idx] = 1.0
            continue
        if k_idx not in pair_mean_logr:
            raw_initial_weights[k_idx] = 0.0
            continue
        k_num = k_idx + 1
        dk = k_num - k_ref
        t_bar = pair_mean_t[k_idx]
        r_bar = pair_mean_logr[k_idx]
        # Extrapolate log ratio back to t = 0 using fitted_partial_decay (clamped to avoid noise blow-up)
        corr = max(-2.5, min(2.5, fitted_partial_decay * dk * t_bar))
        log_w_ratio = r_bar + corr
        raw_initial_weights[k_idx] = math.exp(max(-8.0, min(4.0, log_w_ratio)))

    # Normalize initial weights so max weight is 1.0
    max_w = max(raw_initial_weights, default=1.0) or 1.0
    norm_weights: List[float] = []
    for w in raw_initial_weights:
        wn = w / max_w
        norm_weights.append(_stabilize(wn, 3) if wn >= 0.01 else 0.0)

    # Fit modal weights and per-mode decay rates across the active note frames
    modal_peak_clean = [max(tr, default=0.0) for tr in modal_clean_trajectories]
    max_modal_amp = max(modal_peak_clean, default=0.0) or 1e-9
    modal_decay_rates_raw: List[float] = []
    modal_init_weights_raw: List[float] = []
    for m_idx in range(num_modal):
        traj_m = modal_trajectories[m_idx]
        pk_val_m = max(traj_m, default=0.0)
        if pk_val_m < 0.015 * max_modal_amp or len(traj_m) < 2:
            modal_decay_rates_raw.append(0.0)
            modal_init_weights_raw.append(pk_val_m)
            continue
        pk_m_idx = traj_m.index(pk_val_m)
        pts_t_m: List[float] = []
        pts_y_m: List[float] = []
        end_m_idx = max(pk_m_idx + 2, int(round(0.75 * len(traj_m))))
        for m in range(pk_m_idx, min(len(traj_m), end_m_idx + 1)):
            if traj_m[m] >= 0.06 * pk_val_m:
                pts_t_m.append(frame_times[m])
                pts_y_m.append(math.log(traj_m[m]))
            else:
                break
        if len(pts_t_m) >= 2:
            t_bar_m = sum(pts_t_m) / len(pts_t_m)
            y_bar_m = sum(pts_y_m) / len(pts_y_m)
            t_var_m = sum((t - t_bar_m) ** 2 for t in pts_t_m)
            if t_var_m > 1e-9:
                slope_m = (
                    sum((pts_t_m[i] - t_bar_m) * (pts_y_m[i] - y_bar_m) for i in range(len(pts_t_m)))
                    / t_var_m
                )
                alpha_m = max(0.0, -slope_m)
            else:
                alpha_m = 0.0
            alpha_m = 0.0 if alpha_m < 0.08 else _stabilize(alpha_m, 2)
            corr_m = max(0.0, min(2.5, alpha_m * t_bar_m))
            w_init_m = math.exp(max(-12.0, min(8.0, y_bar_m + corr_m)))
        else:
            alpha_m = 0.0
            w_init_m = pk_val_m
        modal_decay_rates_raw.append(alpha_m)
        modal_init_weights_raw.append(w_init_m)

    max_modal_w = max(modal_init_weights_raw, default=1.0) or 1.0
    modal_ratios_out: List[float] = []
    modal_partials_out: List[float] = []
    modal_decay_out: List[float] = []
    modal_kept_indices: List[int] = []
    for m_idx in range(num_modal):
        wn_m = modal_init_weights_raw[m_idx] / max_modal_w
        w_round = _stabilize(wn_m, 3) if wn_m >= 0.01 else 0.0
        if m_idx == 0 or ratios_hint is not None or w_round >= 0.01:
            modal_ratios_out.append(modal_ratios_raw[m_idx])
            modal_partials_out.append(w_round if w_round > 0.0 else (1.0 if m_idx == 0 else 0.0))
            modal_decay_out.append(modal_decay_rates_raw[m_idx])
            modal_kept_indices.append(m_idx)

    max_kept_w = max(modal_partials_out, default=1.0) or 1.0
    if max_kept_w > 0.0 and abs(max_kept_w - 1.0) > 1e-6:
        modal_partials_out = [_stabilize(w / max_kept_w, 3) for w in modal_partials_out]

    # Build 4-slice temporal envelopes and per-partial summary records
    partials_report: List[Dict[str, Any]] = []
    n_f = len(frame_times)
    if is_modal_mode:
        for k_idx in range(NUM_PARTIALS):
            k_num = k_idx + 1
            if k_idx < len(modal_kept_indices):
                m_src = modal_kept_indices[k_idx]
                traj = modal_trajectories[m_src]
                slices_m: List[float] = []
                for s_i in range(NUM_TIME_SLICES):
                    i0 = int(round(s_i * n_f / float(NUM_TIME_SLICES)))
                    i1 = max(i0 + 1, int(round((s_i + 1) * n_f / float(NUM_TIME_SLICES))))
                    sub = traj[i0:i1]
                    mean_amp = (sum(sub) / len(sub)) if sub else 0.0
                    slices_m.append(_stabilize(mean_amp / max_modal_amp, 3))
                mean_amp_all = (sum(traj) / len(traj)) if traj else 0.0
                rel_db = _stabilize(_db(mean_amp_all / max_modal_amp), 1)
                alpha_k = modal_decay_out[k_idx]
                f_m_hz = modal_freqs[m_src]
                partials_report.append(
                    {
                        "partial": k_num,
                        "freq_hz": _stabilize(f_m_hz, 1),
                        "ratio": modal_ratios_out[k_idx],
                        "weight": modal_partials_out[k_idx],
                        "mean_db": rel_db,
                        "decay_rate": alpha_k,
                        "decay_db_per_s": _stabilize(alpha_k * _DB_PER_NEPER, 1),
                        "envelope": slices_m,
                    }
                )
            else:
                partials_report.append(
                    {
                        "partial": k_num,
                        "freq_hz": _stabilize(k_num * base_f0, 1),
                        "ratio": float(k_num),
                        "weight": 0.0,
                        "mean_db": _SILENCE_DB,
                        "decay_rate": 0.0,
                        "decay_db_per_s": 0.0,
                        "envelope": [0.0] * NUM_TIME_SLICES,
                    }
                )
    else:
        for k_idx in range(NUM_PARTIALS):
            k_num = k_idx + 1
            traj = partial_trajectories[k_idx]
            slices: List[float] = []
            for s_i in range(NUM_TIME_SLICES):
                i0 = int(round(s_i * n_f / float(NUM_TIME_SLICES)))
                i1 = max(i0 + 1, int(round((s_i + 1) * n_f / float(NUM_TIME_SLICES))))
                sub = traj[i0:i1]
                mean_amp = (sum(sub) / len(sub)) if sub else 0.0
                slices.append(_stabilize(mean_amp / max_partial_amp, 3))

            mean_amp_all = (sum(traj) / len(traj)) if traj else 0.0
            rel_db = _stabilize(_db(mean_amp_all / max_partial_amp), 1)
            alpha_k = partial_decay_rates[k_idx]
            partials_report.append(
                {
                    "partial": k_num,
                    "freq_hz": _stabilize(partial_freqs[k_idx], 1),
                    "ratio": _stabilize(partial_freqs[k_idx] / max(1e-6, base_f0), 4),
                    "weight": norm_weights[k_idx],
                    "mean_db": rel_db,
                    "decay_rate": alpha_k,
                    "decay_db_per_s": _stabilize(alpha_k * _DB_PER_NEPER, 1),
                    "envelope": slices,
                }
            )

    # 8. Vibrato rate & depth
    vib_rate, vib_depth = _measure_vibrato(samples, sample_rate, base_f0, onset_idx, end_idx)

    return {
        "duration_seconds": _stabilize(n / float(sample_rate), 3),
        "f0_hz": _stabilize(base_f0, 2),
        "rms_db": _stabilize(_db(rms), 1),
        "peak_db": _stabilize(_db(peak), 1),
        "centroid_hz": centroid_hz,
        "crest_db": crest_db,
        "attack_seconds": _stabilize(attack_sec, 4),
        "attack_ms": _stabilize(attack_sec * 1000.0, 1),
        "nhr_db": nhr_db,
        "nhr_ratio": nhr_ratio,
        "vibrato_rate_hz": vib_rate,
        "vibrato_depth_semitones": vib_depth,
        "inharmonicity": inharmonicity,
        "partial_decay": fitted_partial_decay,
        "octave_bands_db": octave_bands_db,
        "partials": partials_report,
        "modal_ratios": modal_ratios_out,
        "modal_partials": modal_partials_out,
        "modal_partial_decay": modal_decay_out,
    }


def analyze_note_wav(
    filepath: str,
    f0_hint: Optional[float] = None,
    mode: str = "additive",
    max_partials: int = NUM_PARTIALS,
) -> Dict[str, Any]:
    """Loads a WAV file, mixes to mono if stereo, and runs `analyze_note_audio`."""
    buf = load_sample(filepath)
    if buf.channels > 1:
        mono = [0.5 * (buf.data_l[i] + buf.data_r[i]) for i in range(buf.n_frames)]
    else:
        mono = list(buf.data_l)
    res = analyze_note_audio(
        mono,
        buf.sample_rate,
        f0_hint=f0_hint,
        mode=mode,
        max_partials=max_partials,
    )
    res["sample_rate"] = buf.sample_rate
    res["n_frames"] = buf.n_frames
    return res


def extract_additive_fit(
    ref_analysis: Dict[str, Any],
    note_name: str,
    synth_name: str = "additive",
    mode: Optional[str] = None,
    max_partials: int = NUM_PARTIALS,
) -> Dict[str, Any]:
    """Builds the `--fit additive` / `--fit modal` parameter dictionary and DSL snippet from a reference analysis."""
    eff_mode = _strip_colon(mode if mode is not None else synth_name).lower()
    attack_s = float(ref_analysis["attack_seconds"])
    f0_hz_val = _stabilize(float(ref_analysis.get("f0_hz", 261.63)), 2)

    if eff_mode == "modal":
        raw_ratios = list(
            ref_analysis.get("modal_ratios")
            or [p["ratio"] for p in ref_analysis.get("partials", []) if p.get("weight", 0.0) > 0.0]
            or [1.0]
        )[:max_partials]
        raw_partials = list(
            ref_analysis.get("modal_partials")
            or [p["weight"] for p in ref_analysis.get("partials", []) if p.get("weight", 0.0) > 0.0]
            or [1.0]
        )[: len(raw_ratios)]
        raw_decays = list(
            ref_analysis.get("modal_partial_decay")
            or [p["decay_rate"] for p in ref_analysis.get("partials", []) if p.get("weight", 0.0) > 0.0]
            or [0.0] * len(raw_ratios)
        )[: len(raw_ratios)]

        ratios_list = [float(r) for r in raw_ratios]
        partials_list = [float(w) for w in raw_partials]
        decay_list = [float(d) for d in raw_decays]

        code_parts = [
            f'"{note_name}"',
            f'synth="{synth_name}"',
            f"ratios={ratios_list!r}",
            f"partials={partials_list!r}",
            f"partial_decay={decay_list!r}",
        ]
        if attack_s >= 0.02:
            code_parts.append(f"attack={round(attack_s * 2.0, 2)!r}")
        code = f"play({', '.join(code_parts)})"

        return {
            "synth": synth_name,
            "mode": "modal",
            "note": note_name,
            "f0_hz": f0_hz_val,
            "ratios": ratios_list,
            "partials": partials_list,
            "partial_decay": decay_list,
            "inharmonicity": 0.0,
            "code": code,
            "dsl_snippet": code,
        }

    weights = [p["weight"] for p in ref_analysis["partials"][:max_partials]]
    # Trim trailing zeros while keeping at least 1 partial
    last_nonzero = 0
    for idx, w in enumerate(weights):
        if w >= 0.01:
            last_nonzero = idx
    trimmed_weights = tuple(weights[: last_nonzero + 1])
    if not any(w > 0.0 for w in trimmed_weights):
        trimmed_weights = (1.0,)

    p_decay = float(ref_analysis["partial_decay"])
    inharm = float(ref_analysis["inharmonicity"])

    code_parts = [
        f'"{note_name}"',
        f'synth="{synth_name}"',
        f"partials={trimmed_weights!r}",
        f"partial_decay={p_decay!r}",
        f"inharmonicity={inharm!r}",
    ]
    if attack_s >= 0.02:
        code_parts.append(f"attack={round(attack_s * 2.0, 2)!r}")
    code = f"play({', '.join(code_parts)})"

    return {
        "synth": synth_name,
        "mode": "additive",
        "note": note_name,
        "f0_hz": f0_hz_val,
        "ratios": [float(i + 1) for i in range(len(trimmed_weights))],
        "partials": list(trimmed_weights),
        "partial_decay": p_decay,
        "inharmonicity": inharm,
        "code": code,
        "dsl_snippet": code,
    }


def fit_additive_wav(
    reference_wav: str,
    max_partials: int = NUM_PARTIALS,
    mode: str = "additive",
    note: Optional[Union[str, int, float]] = None,
    f0_hint: Optional[float] = None,
) -> Dict[str, Any]:
    """Extracts `--fit additive` or `--fit modal` synthesis parameters from `reference_wav`."""
    if not os.path.isfile(reference_wav):
        raise FileNotFoundError(f"Reference WAV file not found: {reference_wav}")

    mode_norm = _strip_colon(mode or "additive").lower()
    if mode_norm not in ("additive", "modal"):
        raise ValueError(f"Unsupported --fit mode {mode!r}. Valid choices: additive, modal")

    buf = load_sample(reference_wav)
    if buf.channels > 1:
        mono = [0.5 * (buf.data_l[i] + buf.data_r[i]) for i in range(buf.n_frames)]
    else:
        mono = list(buf.data_l)

    if note is not None:
        note_name, midi_val, freq_hz = _resolve_note_or_freq(note)
    elif f0_hint is not None and f0_hint > 0.0:
        freq_hz = float(f0_hint)
        midi_val = hz_to_midi(freq_hz)
        note_name = midi_to_note(round(midi_val))
    else:
        freq_hz = detect_fundamental_hz(mono, buf.sample_rate)
        midi_val = hz_to_midi(freq_hz)
        note_name = midi_to_note(round(midi_val))

    ref_stats = analyze_note_audio(
        mono,
        buf.sample_rate,
        f0_hint=freq_hz,
        mode=mode_norm,
        max_partials=max_partials,
    )
    fit_info = extract_additive_fit(
        ref_stats,
        note_name,
        synth_name=mode_norm,
        mode=mode_norm,
        max_partials=max_partials,
    )
    fit_info["midi"] = _stabilize(midi_val, 2)
    fit_info["freq_hz"] = _stabilize(freq_hz, 2)
    return fit_info


# ---------------------------------------------------------------------------
# Synth Rendering & Comparison
# ---------------------------------------------------------------------------

def _validate_compare_synth_params(synth_name: str, params: Dict[str, Any]) -> str:
    """Validates `synth_name` and `params` strictly, raising `ValueError` or `TypeError` on unknown params."""
    canon = canonical_synth(synth_name)
    accepted = list(_COMMON_SYNTH_PARAMS)
    for sp in SYNTH_PARAMS.get(canon, ()):
        if sp not in accepted:
            accepted.append(sp)
    unknown = [k for k in params if k not in accepted]
    if unknown:
        msg = _format_unknown_params_error(
            f"compare(synth={canon!r})",
            unknown,
            accepted,
            kind="synth",
            param_desc=f"valid parameters for synth '{canon}'",
        )
        raise TypeError(msg)
    return canon


def _render_synth_for_compare(
    synth_name: str,
    freq_hz: float,
    duration_seconds: float,
    params: Dict[str, Any],
    bpm: float = 120.0,
    output_file: Optional[str] = None,
) -> Tuple[List[float], int, Dict[str, Any]]:
    """Renders `synth_name` at `freq_hz` and `duration_seconds` and returns `(mono_samples, sample_rate, effective_params)`."""
    canon = _validate_compare_synth_params(synth_name, params)
    beats_per_sec = bpm / 60.0
    target_beats = max(0.2, duration_seconds * beats_per_sec)

    effective_params = dict(params)
    effective_params.setdefault("amp", 0.5)

    # Set envelope durations to match reference length if not explicitly specified by user
    att = float(effective_params.get("attack", 0.01))
    dec = float(effective_params.get("decay", 0.0))
    has_sus = "sustain" in effective_params
    has_rel = "release" in effective_params

    if not has_sus and not has_rel:
        rem = max(0.1, target_beats - att - dec)
        effective_params["sustain"] = round(0.75 * rem, 4)
        effective_params["release"] = round(0.25 * rem, 4)
    elif not has_sus:
        rel = float(effective_params["release"])
        effective_params["sustain"] = round(max(0.0, target_beats - att - dec - rel), 4)
    elif not has_rel:
        sus = float(effective_params["sustain"])
        effective_params["release"] = round(max(0.05, target_beats - att - dec - sus), 4)

    cleanup_tmp = False
    if output_file:
        wav_path = os.path.abspath(output_file)
        os.makedirs(os.path.dirname(wav_path) or ".", exist_ok=True)
    else:
        fd, wav_path = tempfile.mkstemp(prefix="monochord_compare_", suffix=".wav")
        os.close(fd)
        cleanup_tmp = True

    try:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            with run_track(wav_path, play_after=False):
                use_random_seed(0)
                use_bpm(bpm)
                play_hz(freq_hz, synth=canon, **effective_params)
                sleep(round(target_beats, 4))

        buf = load_sample(wav_path)
        mono = [0.5 * (buf.data_l[i] + buf.data_r[i]) for i in range(buf.n_frames)]
        target_frames = max(1, int(round(duration_seconds * buf.sample_rate)))
        if len(mono) > target_frames:
            mono = mono[:target_frames]
        elif len(mono) < target_frames:
            mono.extend([0.0] * (target_frames - len(mono)))
        return mono, buf.sample_rate, effective_params
    finally:
        if cleanup_tmp and os.path.exists(wav_path):
            with contextlib.suppress(OSError):
                os.remove(wav_path)


def parse_cli_param_tokens(tokens: Sequence[str]) -> Dict[str, Any]:
    """Parses CLI parameter tokens (`key=value` or `--key value` or `--key=value`) into a dict."""
    params: Dict[str, Any] = {}
    i = 0
    while i < len(tokens):
        tok = tokens[i].strip()
        if not tok:
            i += 1
            continue
        if tok.startswith("--"):
            body = tok[2:]
            if "=" in body:
                raw_k, raw_v = body.split("=", 1)
                i += 1
            elif i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                raw_k = body
                raw_v = tokens[i + 1]
                i += 2
            else:
                raise ValueError(f"Missing value for parameter flag {tok!r}")
        elif "=" in tok:
            raw_k, raw_v = tok.split("=", 1)
            i += 1
        else:
            raise ValueError(
                f"Invalid parameter token {tok!r}: expected 'key=value' (e.g. brightness=0.7 or partials=1,0.5,0.25)"
            )

        key = raw_k.strip().replace("-", "_")
        params[key] = _parse_single_param_value(key, raw_v.strip())
    return params


def _parse_single_param_value(key: str, raw_v: str) -> Any:
    """Converts a string parameter value into its appropriate Python type (`int`, `float`, `tuple`, `str`)."""
    if (raw_v.startswith('"') and raw_v.endswith('"')) or (raw_v.startswith("'") and raw_v.endswith("'")):
        raw_v = raw_v[1:-1]

    if key in ("partials", "ratios", "partial_decay"):
        inner = raw_v.strip()
        is_seq = (inner.startswith("(") and inner.endswith(")")) or (inner.startswith("[") and inner.endswith("]"))
        if is_seq:
            inner = inner[1:-1].strip()
        if "," in inner or is_seq:
            parts = [p.strip() for p in inner.split(",") if p.strip()]
            try:
                return tuple(float(p) for p in parts)
            except ValueError as exc:
                raise ValueError(f"Invalid {key} value {raw_v!r}: expected comma-separated floats") from exc
        if key == "partials":
            try:
                if "." not in inner:
                    return int(inner)
                return (float(inner),)
            except ValueError as exc:
                raise ValueError(f"Invalid partials value {raw_v!r}: expected int or comma-separated floats") from exc
        if key == "ratios":
            try:
                return (float(inner),)
            except ValueError as exc:
                raise ValueError(f"Invalid ratios value {raw_v!r}: expected comma-separated floats") from exc

    try:
        if re.match(r"^[+-]?\d+$", raw_v):
            return int(raw_v)
        return float(raw_v)
    except ValueError:
        return raw_v


def compare_wav(
    ref_wav: str,
    synth: Optional[str] = None,
    note: Optional[Union[str, int, float]] = None,
    params: Optional[Dict[str, Any]] = None,
    fit: Optional[str] = None,
    bpm: float = 120.0,
    output_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Compares `ref_wav` against `synth` rendered at the reference's pitch and duration."""
    if not os.path.isfile(ref_wav):
        raise FileNotFoundError(f"Reference WAV file not found: {ref_wav}")

    if fit is not None:
        fit_norm = _strip_colon(fit).lower()
        if fit_norm not in ("additive", "modal"):
            raise ValueError(f"Unsupported --fit mode {fit!r}. Valid choices: additive, modal")
        fit_mode: Optional[str] = fit_norm
    else:
        fit_mode = None

    if synth is None and fit_mode is None:
        raise ValueError(
            "Either --synth X, --fit additive|modal, or --mix is required for `monochord compare`."
        )

    user_params = dict(params or {})

    # Load reference WAV
    ref_buf = load_sample(ref_wav)
    if ref_buf.channels > 1:
        ref_mono = [0.5 * (ref_buf.data_l[i] + ref_buf.data_r[i]) for i in range(ref_buf.n_frames)]
    else:
        ref_mono = list(ref_buf.data_l)

    duration_s = max(0.05, ref_buf.n_frames / float(ref_buf.sample_rate))

    # Resolve note and fundamental frequency f0
    if note is not None:
        note_name, midi_val, freq_hz = _resolve_note_or_freq(note)
    else:
        freq_hz = detect_fundamental_hz(ref_mono, ref_buf.sample_rate)
        midi_val = hz_to_midi(freq_hz)
        note_name = midi_to_note(round(midi_val))

    # Determine target synth and parameters
    target_synth_raw = synth if synth is not None else (fit_mode or "additive")
    canon_synth = canonical_synth(target_synth_raw)
    display_synth = "modal" if _strip_colon(target_synth_raw).lower() == "modal" else canon_synth

    analysis_mode = (
        "modal"
        if (fit_mode == "modal" or display_synth == "modal" or "ratios" in user_params)
        else "additive"
    )
    user_ratios_hint = user_params.get("ratios")
    if isinstance(user_ratios_hint, (int, float)):
        user_ratios_hint = (float(user_ratios_hint),)

    # Analyze reference audio
    ref_stats = analyze_note_audio(
        ref_mono,
        ref_buf.sample_rate,
        f0_hint=freq_hz,
        mode=analysis_mode,
        ratios_hint=user_ratios_hint,
    )
    fit_synth = fit_mode if fit_mode in ("additive", "modal") else ("modal" if display_synth == "modal" else "additive")
    fit_info = extract_additive_fit(ref_stats, note_name, synth_name=fit_synth, mode=fit_synth)

    render_params = dict(user_params)
    if fit_mode in ("additive", "modal") and canon_synth == "additive":
        if fit_mode == "modal":
            render_params.setdefault("ratios", tuple(fit_info["ratios"]))
            render_params.setdefault("partials", tuple(fit_info["partials"]))
            p_decay = fit_info["partial_decay"]
            render_params.setdefault(
                "partial_decay",
                tuple(p_decay) if isinstance(p_decay, (list, tuple)) else p_decay,
            )
            render_params.setdefault("inharmonicity", 0.0)
        else:
            render_params.setdefault("partials", tuple(fit_info["partials"]))
            render_params.setdefault("partial_decay", fit_info["partial_decay"])
            render_params.setdefault("inharmonicity", fit_info["inharmonicity"])
        if "attack" not in render_params and ref_stats["attack_seconds"] >= 0.02:
            render_params["attack"] = round(ref_stats["attack_seconds"] * (bpm / 60.0), 3)

    # Render synth at reference pitch and duration
    synth_mono, synth_sr, effective_params = _render_synth_for_compare(
        canon_synth,
        freq_hz=freq_hz,
        duration_seconds=duration_s,
        params=render_params,
        bpm=bpm,
        output_file=output_file,
    )
    rendered_ratios_hint = render_params.get("ratios") or (
        fit_info.get("ratios") if analysis_mode == "modal" else None
    )
    if isinstance(rendered_ratios_hint, (int, float)):
        rendered_ratios_hint = (float(rendered_ratios_hint),)
    rendered_stats = analyze_note_audio(
        synth_mono,
        synth_sr,
        f0_hint=freq_hz,
        mode=analysis_mode,
        ratios_hint=rendered_ratios_hint,
    )

    # Compute differences (rendered - reference)
    octave_diff: Dict[str, float] = {}
    band_abs_errs: List[float] = []
    for fc in OCTAVE_BAND_CENTERS:
        k = str(fc)
        r_db = ref_stats["octave_bands_db"][k]
        s_db = rendered_stats["octave_bands_db"][k]
        if r_db <= -100.0 and s_db <= -100.0:
            octave_diff[k] = 0.0
        else:
            r_clamp = max(-60.0, r_db)
            s_clamp = max(-60.0, s_db)
            d_val = _stabilize(s_clamp - r_clamp, 1)
            octave_diff[k] = d_val
            band_abs_errs.append(abs(d_val))

    octave_mae_db = _stabilize(sum(band_abs_errs) / len(band_abs_errs), 2) if band_abs_errs else 0.0

    partials_diff: List[Dict[str, Any]] = []
    weight_errs: List[float] = []
    n_compare_partials = min(len(ref_stats["partials"]), len(rendered_stats["partials"]))
    for k_idx in range(n_compare_partials):
        rp = ref_stats["partials"][k_idx]
        sp = rendered_stats["partials"][k_idx]
        w_diff = _stabilize(sp["weight"] - rp["weight"], 3)
        weight_errs.append(abs(w_diff))
        env_diff = [
            _stabilize(sp["envelope"][i] - rp["envelope"][i], 3)
            for i in range(NUM_TIME_SLICES)
        ]
        p_diff_entry: Dict[str, Any] = {
            "partial": k_idx + 1,
            "weight_diff": w_diff,
            "mean_db_diff": _stabilize(max(-60.0, sp["mean_db"]) - max(-60.0, rp["mean_db"]), 1),
            "decay_rate_diff": _stabilize(sp["decay_rate"] - rp["decay_rate"], 2),
            "decay_db_per_s_diff": _stabilize(sp["decay_db_per_s"] - rp["decay_db_per_s"], 1),
            "envelope_diff": env_diff,
        }
        if "ratio" in rp:
            p_diff_entry["ratio"] = rp["ratio"]
        partials_diff.append(p_diff_entry)

    partials_weight_mae = _stabilize(sum(weight_errs) / len(weight_errs), 4) if weight_errs else 0.0

    diff_summary = {
        "rms_db": _stabilize(rendered_stats["rms_db"] - ref_stats["rms_db"], 1),
        "peak_db": _stabilize(rendered_stats["peak_db"] - ref_stats["peak_db"], 1),
        "centroid_hz": _stabilize(rendered_stats["centroid_hz"] - ref_stats["centroid_hz"], 1),
        "crest_db": _stabilize(rendered_stats["crest_db"] - ref_stats["crest_db"], 1),
        "attack_ms": _stabilize(rendered_stats["attack_ms"] - ref_stats["attack_ms"], 1),
        "attack_seconds": _stabilize(rendered_stats["attack_seconds"] - ref_stats["attack_seconds"], 4),
        "nhr_db": _stabilize(rendered_stats["nhr_db"] - ref_stats["nhr_db"], 1),
        "nhr_ratio": _stabilize(rendered_stats["nhr_ratio"] - ref_stats["nhr_ratio"], 4),
        "vibrato_rate_hz": _stabilize(rendered_stats["vibrato_rate_hz"] - ref_stats["vibrato_rate_hz"], 2),
        "vibrato_depth_semitones": _stabilize(
            rendered_stats["vibrato_depth_semitones"] - ref_stats["vibrato_depth_semitones"], 3
        ),
        "inharmonicity": _stabilize(rendered_stats["inharmonicity"] - ref_stats["inharmonicity"], 6),
        "partial_decay": _stabilize(rendered_stats["partial_decay"] - ref_stats["partial_decay"], 2),
        "octave_bands_db": octave_diff,
        "octave_band_mae_db": octave_mae_db,
        "spectrum_mae_db": octave_mae_db,
        "partials_weight_mae": partials_weight_mae,
        "partials": partials_diff,
    }

    serializable_params = {
        k: (list(v) if isinstance(v, tuple) else v) for k, v in effective_params.items()
    }

    report: Dict[str, Any] = {
        "ok": True,
        "reference_file": os.path.abspath(ref_wav),
        "synth": display_synth,
        "note": note_name,
        "midi": _stabilize(midi_val, 2),
        "freq_hz": _stabilize(freq_hz, 2),
        "duration_seconds": _stabilize(duration_s, 3),
        "sample_rate": ref_buf.sample_rate,
        "params": serializable_params,
        "fit_mode": fit_mode,
        "fit": fit_info,
        "reference": ref_stats,
        "rendered": rendered_stats,
        "diff": diff_summary,
        "spectrum_mae_db": octave_mae_db,
    }
    if output_file:
        report["output_file"] = os.path.abspath(output_file)
    return report


# ---------------------------------------------------------------------------
# Text Report Formatting
# ---------------------------------------------------------------------------

def format_compare_report(report: Dict[str, Any]) -> str:
    """Formats a human- and LLM-readable text comparison report."""
    ref = report["reference"]
    ren = report["rendered"]
    diff = report["diff"]
    fit = report["fit"]
    params_str = ", ".join(
        f"{k}={tuple(v) if isinstance(v, list) else v!r}" for k, v in report["params"].items()
    )

    lines = [
        "==============================================================================",
        f"  Monochord Reference Comparison (`monochord compare`)",
        "==============================================================================",
        f"  Reference WAV:  {os.path.basename(report['reference_file'])} ({report['duration_seconds']:.2f}s @ {report['sample_rate']} Hz)",
        f"  Target Synth:   {report['synth']} | Note: {report['note']} ({report['freq_hz']:.2f} Hz, MIDI {report['midi']:.1f})",
        f"  Synth Params:   {params_str}",
        "",
    ]

    fit_mode = report.get("fit_mode")
    if fit_mode in ("additive", "modal"):
        partials_tup = tuple(fit["partials"])
        p_decay_val = fit["partial_decay"]
        p_decay_fmt = tuple(p_decay_val) if isinstance(p_decay_val, list) else p_decay_val
        fit_title = "Modal" if fit_mode == "modal" else "Additive"
        header_line = f"── Fitted {fit_title} Parameters (`--fit {fit_mode}`) "
        header_line += "─" * max(3, 78 - len(header_line))
        lines.append(header_line)
        if fit_mode == "modal" and "ratios" in fit:
            lines.append(f"  ratios         = {tuple(fit['ratios'])!r}")
        lines.extend(
            [
                f"  partials       = {partials_tup!r}",
                f"  partial_decay  = {p_decay_fmt!r}",
                f"  inharmonicity  = {fit['inharmonicity']!r}",
                f"  DSL snippet:     {fit['code']}",
                "",
            ]
        )

    lines.extend(
        [
            "── 1. Summary Metrics (Reference vs Synth) ───────────────────────────────────",
            f"  {'Metric':<28s}  {'Reference':>12s}  {'Synth':>12s}  {'Diff (Synth-Ref)':>16s}",
            f"  {'-' * 28}  {'-' * 12}  {'-' * 12}  {'-' * 16}",
            f"  {'Attack time (10-90%)':<28s}  {ref['attack_ms']:>9.1f} ms  {ren['attack_ms']:>9.1f} ms  {diff['attack_ms']:>+13.1f} ms",
            f"  {'Noise-to-Harmonic (NHR)':<28s}  {ref['nhr_db']:>9.1f} dB  {ren['nhr_db']:>9.1f} dB  {diff['nhr_db']:>+13.1f} dB",
            f"  {'Vibrato rate':<28s}  {ref['vibrato_rate_hz']:>9.2f} Hz  {ren['vibrato_rate_hz']:>9.2f} Hz  {diff['vibrato_rate_hz']:>+13.2f} Hz",
            f"  {'Vibrato depth':<28s}  {ref['vibrato_depth_semitones']:>7.3f} semi  {ren['vibrato_depth_semitones']:>7.3f} semi  {diff['vibrato_depth_semitones']:>+11.3f} semi",
            f"  {'Inharmonicity (B)':<28s}  {ref['inharmonicity']:>12.6f}  {ren['inharmonicity']:>12.6f}  {diff['inharmonicity']:>+16.6f}",
            f"  {'Partial decay slope':<28s}  {ref['partial_decay']:>9.2f} /s  {ren['partial_decay']:>9.2f} /s  {diff['partial_decay']:>+13.2f} /s",
            f"  {'Spectral centroid':<28s}  {ref['centroid_hz']:>9.1f} Hz  {ren['centroid_hz']:>9.1f} Hz  {diff['centroid_hz']:>+13.1f} Hz",
            f"  {'Crest factor':<28s}  {ref['crest_db']:>9.1f} dB  {ren['crest_db']:>9.1f} dB  {diff['crest_db']:>+13.1f} dB",
            f"  {'RMS level':<28s}  {ref['rms_db']:>9.1f} dB  {ren['rms_db']:>9.1f} dB  {diff['rms_db']:>+13.1f} dB",
            "",
            f"── 2. Spectral Envelope per Octave Band (MAE: {diff['octave_band_mae_db']:.2f} dB) ───────────────────",
            f"  {'Band':<10s}  {'Ref (rel dB)':>14s}  {'Synth (rel dB)':>14s}  {'Diff (dB)':>12s}",
            f"  {'-' * 10}  {'-' * 14}  {'-' * 14}  {'-' * 12}",
        ]
    )

    for fc in OCTAVE_BAND_CENTERS:
        k = str(fc)
        label = f"{fc} Hz" if fc < 1000 else f"{fc // 1000} kHz"
        r_str = f"{ref['octave_bands_db'][k]:6.1f} dB" if ref["octave_bands_db"][k] > -100.0 else "  silent"
        s_str = f"{ren['octave_bands_db'][k]:6.1f} dB" if ren["octave_bands_db"][k] > -100.0 else "  silent"
        d_str = f"{diff['octave_bands_db'][k]:+6.1f} dB"
        lines.append(f"  {label:<10s}  {r_str:>14s}  {s_str:>14s}  {d_str:>12s}")

    n_partials_rows = min(len(ref["partials"]), len(ren["partials"]), len(diff["partials"]))
    partials_label = (
        f"Modal Partials 1–{n_partials_rows}"
        if fit_mode == "modal" or report.get("synth") == "modal"
        else f"Harmonic Partials 1–{n_partials_rows}"
    )
    lines.extend(
        [
            "",
            f"── 3. {partials_label} Over Time & Decay Rates (Weight MAE: {diff['partials_weight_mae']:.3f}) ──",
            f"  {'#':>2s}  {'Freq Hz':>8s}  {'Weight (Ref/Syn/Diff)':>23s}  "
            f"{'Ref Env (Q1..Q4)':>21s}  {'Syn Env (Q1..Q4)':>21s}  {'Decay /s (Ref/Syn)':>18s}",
            f"  {'--':>2s}  {'--------':>8s}  {'-----------------------':>23s}  "
            f"{'---------------------':>21s}  {'---------------------':>21s}  {'------------------':>18s}",
        ]
    )

    for k_idx in range(n_partials_rows):
        rp = ref["partials"][k_idx]
        sp = ren["partials"][k_idx]
        dp = diff["partials"][k_idx]
        w_col = f"{rp['weight']:5.3f}/{sp['weight']:5.3f}/{dp['weight_diff']:+6.3f}"
        r_env = "/".join(f"{v:4.2f}" for v in rp["envelope"])
        s_env = "/".join(f"{v:4.2f}" for v in sp["envelope"])
        dec_col = f"{rp['decay_rate']:5.2f} / {sp['decay_rate']:5.2f}"
        lines.append(
            f"  {rp['partial']:2d}  {rp['freq_hz']:8.1f}  {w_col:>23s}  "
            f"{r_env:>21s}  {s_env:>21s}  {dec_col:>18s}"
        )

    if fit_mode not in ("additive", "modal"):
        tip_fit_mode = (
            "modal"
            if fit.get("synth") == "modal" or report.get("synth") == "modal"
            else "additive"
        )
        lines.extend(
            [
                "",
                f"Tip: Run with `--fit {tip_fit_mode}` to extract `{fit['code']}`",
            ]
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Reference-Mix Comparison (`monochord compare <rendered.wav> <reference.wav> --mix`)
# ---------------------------------------------------------------------------

MIX_COMPARE_NOTE = (
    "A reference guides tonal balance; it is not a target. "
    "Don't add parts or flatten sections to match it."
)

_MIX_SPECTRUM_ACTIVE_FLOOR_DB: float = -25.0

_MIX_SPECTRUM_SUGGESTION_HINTS: Dict[str, Tuple[str, str]] = {
    "sub_20_60": (
        "trim `fx('eq', low_shelf=...)`, lower `bus(amp=...)` on low instruments, or high-pass with `fx('hpf', cutoff=...)`",
        "lift `fx('eq', low_shelf=...)` or raise `bus(amp=...)` on low instruments",
    ),
    "bass_60_250": (
        "trim `fx('eq', low_shelf=..., low_freq=...)`, lower `bus(amp=...)`, or high-pass with `fx('hpf', cutoff=...)`",
        "lift `fx('eq', low_shelf=..., low_freq=...)` or raise `bus(amp=...)`",
    ),
    "low_mid_250_800": (
        "cut 250–800 Hz with `fx('eq', mid_gain=...)` or lower `bus(amp=...)`",
        "lift 250–800 Hz with `fx('eq', mid_gain=...)` or raise `bus(amp=...)`",
    ),
    "presence_800_4000": (
        "trim 800–4000 Hz with `fx('eq', mid_gain=...)` or lower filter `cutoff`",
        "lift 800–4000 Hz with `fx('eq', mid_gain=...)` or raise filter `cutoff`",
    ),
    "brilliance_4k_10k": (
        "trim 4–10 kHz with `fx('eq', high_shelf=..., high_freq=...)` or lower filter `cutoff`",
        "lift 4–10 kHz with `fx('eq', high_shelf=..., high_freq=...)` or raise filter `cutoff`",
    ),
    "air_10k_20k": (
        "trim 10–20 kHz with `fx('eq', high_shelf=...)` or lower filter `cutoff`",
        "lift 10–20 kHz with `fx('eq', high_shelf=...)` or raise filter `cutoff`",
    ),
}


def _with_mono_lufs_note(stats: Dict[str, Any]) -> Dict[str, Any]:
    """Inserts `lufs_note` right after `lufs` when `channels == 1`, leaving >=2ch stats untouched."""
    if int(stats.get("channels", 2) or 2) != 1:
        return stats
    out: Dict[str, Any] = {}
    inserted = False
    for k, v in stats.items():
        if k == "lufs_note":
            continue
        out[k] = v
        if k == "lufs":
            out["lufs_note"] = MONO_LUFS_NOTE
            inserted = True
    if not inserted:
        out["lufs_note"] = MONO_LUFS_NOTE
    return out


def _analyze_mix_wav_with_meta(filepath: str) -> Dict[str, Any]:
    """Analyzes a full-track or stem WAV via `analyze_wav(filepath, lufs=True)` plus `sample_rate` and `channels`."""
    try:
        info = read_wav_info(filepath)
        stats = dict(analyze_wav(filepath, lufs=True))
        stats["sample_rate"] = info["sample_rate"]
        stats["channels"] = info["channels"]
        return _with_mono_lufs_note(stats)
    except ValueError:
        # Fallback for 8-bit PCM or non-WAV formats supported by load_sample
        buf = load_sample(filepath)
        ch_list = [buf.data_l, buf.data_r] if buf.channels > 1 else [buf.data_l]
        stats = dict(analyze_audio(ch_list, buf.sample_rate, lufs=True))
        stats["sample_rate"] = buf.sample_rate
        stats["channels"] = buf.channels
        return _with_mono_lufs_note(stats)


def compare_mix_wav(rendered_wav: str, reference_wav: str) -> Dict[str, Any]:
    """Compares two full-track or stem WAVs (`rendered_wav` vs `reference_wav`) across LUFS, dynamics, 6-band spectrum, stereo correlation, and L/R balance."""
    if not rendered_wav or not os.path.isfile(rendered_wav):
        raise FileNotFoundError(f"Rendered WAV file not found: {rendered_wav}")
    if not reference_wav or not os.path.isfile(reference_wav):
        raise FileNotFoundError(f"Reference WAV file not found: {reference_wav}")

    rendered_stats = _with_mono_lufs_note(_analyze_mix_wav_with_meta(rendered_wav))
    ref_stats = _with_mono_lufs_note(_analyze_mix_wav_with_meta(reference_wav))
    ren_channels = int(rendered_stats.get("channels", 2) or 2)
    ref_channels = int(ref_stats.get("channels", 2) or 2)
    # BS.1770 counts a 1ch mono WAV once vs summing 2 equal dual-mono stereo channels (10*log10(2) = 3.0103 LU).
    if ren_channels == 1 and ref_channels >= 2:
        ch_lufs_offset = 10.0 * math.log10(2.0)
    elif ren_channels >= 2 and ref_channels == 1:
        ch_lufs_offset = -10.0 * math.log10(2.0)
    else:
        ch_lufs_offset = 0.0

    ren_lufs = rendered_stats.get("lufs")
    ref_lufs = ref_stats.get("lufs")
    lufs_diff: Optional[float] = (
        _stabilize(float(ren_lufs) - float(ref_lufs), 1)
        if (ren_lufs is not None and ref_lufs is not None)
        else None
    )
    eff_lufs_diff: Optional[float] = (
        _stabilize((float(ren_lufs) - float(ref_lufs)) + ch_lufs_offset, 1)
        if (ren_lufs is not None and ref_lufs is not None)
        else None
    )

    ren_st_lufs = rendered_stats.get("max_short_term_lufs")
    ref_st_lufs = ref_stats.get("max_short_term_lufs")
    st_lufs_diff: Optional[float] = (
        _stabilize(float(ren_st_lufs) - float(ref_st_lufs), 1)
        if (ren_st_lufs is not None and ref_st_lufs is not None)
        else None
    )
    eff_st_lufs_diff: Optional[float] = (
        _stabilize((float(ren_st_lufs) - float(ref_st_lufs)) + ch_lufs_offset, 1)
        if (ren_st_lufs is not None and ref_st_lufs is not None)
        else None
    )

    spectrum_diff: Dict[str, float] = {}
    band_abs_errs: List[float] = []
    excluded_bands = 0
    for band_key, _, _ in SPECTRUM_BANDS:
        s_db = float(rendered_stats["spectrum_db"].get(band_key, _SILENCE_DB))
        r_db = float(ref_stats["spectrum_db"].get(band_key, _SILENCE_DB))
        if s_db <= -100.0 and r_db <= -100.0:
            spectrum_diff[band_key] = 0.0
        else:
            s_clamp = max(-60.0, s_db)
            r_clamp = max(-60.0, r_db)
            d_val = _stabilize(s_clamp - r_clamp, 1)
            spectrum_diff[band_key] = d_val
        if s_db > -60.0 and r_db > -60.0:
            band_abs_errs.append(abs(spectrum_diff[band_key]))
        else:
            excluded_bands += 1

    spectrum_mae_db = (
        _stabilize(sum(band_abs_errs) / len(band_abs_errs), 2) if band_abs_errs else 0.0
    )

    ren_lra = float(rendered_stats.get("loudness_range_lu", 0.0))
    ref_lra = float(ref_stats.get("loudness_range_lu", 0.0))
    ren_hr = float(rendered_stats.get("climax_headroom_db", 0.0))
    ref_hr = float(ref_stats.get("climax_headroom_db", 0.0))
    lra_diff = _stabilize(ren_lra - ref_lra, 1)
    hr_diff = _stabilize(ren_hr - ref_hr, 1)

    diff_summary: Dict[str, Any] = {
        "lufs": lufs_diff,
        "max_short_term_lufs": st_lufs_diff,
    }
    if ch_lufs_offset != 0.0:
        diff_summary["lufs_channel_adjusted"] = eff_lufs_diff
    diff_summary.update({
        "loudness_range_lu": lra_diff,
        "climax_headroom_db": hr_diff,
        "crest_db": _stabilize(
            float(rendered_stats["crest_db"]) - float(ref_stats["crest_db"]), 1
        ),
        "rms_db": _stabilize(
            float(rendered_stats["rms_db"]) - float(ref_stats["rms_db"]), 1
        ),
        "peak_db": _stabilize(
            float(rendered_stats["peak_db"]) - float(ref_stats["peak_db"]), 1
        ),
        "centroid_hz": _stabilize(
            float(rendered_stats["centroid_hz"]) - float(ref_stats["centroid_hz"]), 1
        ),
        "duration_seconds": _stabilize(
            float(rendered_stats["duration_seconds"]) - float(ref_stats["duration_seconds"]), 3
        ),
        "spectrum_db": spectrum_diff,
        "spectrum_mae_db": spectrum_mae_db,
        "stereo_correlation": _stabilize(
            float(rendered_stats["stereo_correlation"]) - float(ref_stats["stereo_correlation"]), 3
        ),
        "stereo_correlation_low": _stabilize(
            float(rendered_stats["stereo_correlation_low"])
            - float(ref_stats["stereo_correlation_low"]),
            3,
        ),
        "stereo_correlation_high": _stabilize(
            float(rendered_stats["stereo_correlation_high"])
            - float(ref_stats["stereo_correlation_high"]),
            3,
        ),
        "lr_balance_db": _stabilize(
            float(rendered_stats.get("lr_balance_db") or 0.0)
            - float(ref_stats.get("lr_balance_db") or 0.0),
            1,
        ),
    })

    suggestions: List[str] = []
    ren_silent = float(rendered_stats["rms_db"]) <= -100.0
    ref_silent = float(ref_stats["rms_db"]) <= -100.0

    if ren_silent and not ref_silent:
        suggestions.append(
            f"rendered mix is silent ({rendered_stats['rms_db']:.1f} dB RMS vs reference "
            f"{ref_stats['rms_db']:.1f} dB) — check that notes/samples are scheduled and `amp` > 0"
        )
    elif ref_silent and not ren_silent:
        suggestions.append(
            f"reference mix is silent ({ref_stats['rms_db']:.1f} dB RMS vs rendered "
            f"{rendered_stats['rms_db']:.1f} dB)"
        )
    elif ren_silent and ref_silent:
        suggestions.append("both rendered and reference mixes are silent (-120.0 dB RMS)")
    elif not ren_silent and not ref_silent:
        # 1. 6-band relative spectrum suggestions
        # `spectrum_db` values are already relative to total broadband energy (0 dB = 100%),
        # so gate inactive noise-floor bands directly against `_MIX_SPECTRUM_ACTIVE_FLOOR_DB`.
        for band_key, _, _ in SPECTRUM_BANDS:
            s_db = float(rendered_stats["spectrum_db"].get(band_key, _SILENCE_DB))
            r_db = float(ref_stats["spectrum_db"].get(band_key, _SILENCE_DB))
            if s_db < _MIX_SPECTRUM_ACTIVE_FLOOR_DB and r_db < _MIX_SPECTRUM_ACTIVE_FLOOR_DB:
                continue
            delta = spectrum_diff[band_key]
            if abs(delta) >= 2.5:
                hot_hint, cold_hint = _MIX_SPECTRUM_SUGGESTION_HINTS.get(
                    band_key, ("attenuate this band (`amp`)", "adjust this band (`amp`)")
                )
                if s_db <= -60.0:
                    suggestions.append(
                        f"{band_key} is below -60 dB in rendered mix ({s_db:.1f} dB vs reference "
                        f"{r_db:.1f} dB) — absent by design? Do not add parts to fill an unused band"
                    )
                elif r_db <= -60.0:
                    suggestions.append(
                        f"{band_key} is below -60 dB in reference mix ({s_db:.1f} dB vs reference "
                        f"{r_db:.1f} dB) — absent by design? Do not cut parts to match an unused band"
                    )
                elif delta > 0.0:
                    suggestions.append(
                        f"{band_key} is {delta:+.1f} dB hotter than reference — {hot_hint}"
                    )
                else:
                    suggestions.append(
                        f"{band_key} is {delta:+.1f} dB quieter than reference — {cold_hint}"
                    )

        ren_dur = float(rendered_stats.get("duration_seconds", 0.0) or 0.0)
        ref_dur = float(ref_stats.get("duration_seconds", 0.0) or 0.0)
        min_dur = min(ren_dur, ref_dur)
        max_dur = max(ren_dur, ref_dur)
        if min_dur > 0.0 and (max_dur / min_dur) > 2.0:
            ratio = max_dur / min_dur
            suggestions.append(
                f"durations differ by {ratio:.1f}x ({ren_dur:.1f}s rendered vs {ref_dur:.1f}s reference, > 2x) — "
                "skipping LUFS, dynamics, and crest suggestions because they are not comparable across lengths"
            )
        else:
            # 2. Integrated LUFS / RMS & short-term peak LUFS suggestions
            crest_diff = diff_summary["crest_db"]
            hot_low_crest_hint = (
                "; if using a bus/mix `distortion` or `compressor`, also lower `distort`, `mix`, or upstream `amp` "
                "(or lower `compressor` `ratio`/`makeup_db` or raise `threshold_db`) rather than only `gain_db`"
                if crest_diff <= -1.5
                else ""
            )
            ch_adj_ctx = (
                f" after {ch_lufs_offset:+.2f} LU mono-vs-stereo BS.1770 channel-count adjustment "
                f"({ren_lufs:.1f} LUFS {ren_channels}ch vs {ref_lufs:.1f} LUFS {ref_channels}ch)"
                if (ch_lufs_offset != 0.0 and ren_lufs is not None and ref_lufs is not None)
                else (f" ({ren_lufs:.1f} vs {ref_lufs:.1f} LUFS)" if (ren_lufs is not None and ref_lufs is not None) else "")
            )
            if eff_lufs_diff is not None and abs(eff_lufs_diff) >= 1.5:
                if eff_lufs_diff > 0.0:
                    suggestions.append(
                        f"integrated loudness is {eff_lufs_diff:+.1f} LUFS hotter than reference"
                        f"{ch_adj_ctx} — lower `run_track(gain_db=...)` or `bus(amp=...)`{hot_low_crest_hint}"
                    )
                else:
                    suggestions.append(
                        f"integrated loudness is {eff_lufs_diff:+.1f} LUFS quieter than reference"
                        f"{ch_adj_ctx} — raise `run_track(gain_db=...)` or `bus(amp=...)`"
                    )
            elif eff_lufs_diff is None and abs(diff_summary["rms_db"]) >= 2.0:
                rms_d = diff_summary["rms_db"]
                if rms_d > 0.0:
                    suggestions.append(
                        f"overall RMS level is {rms_d:+.1f} dB hotter than reference "
                        f"({rendered_stats['rms_db']:.1f} vs {ref_stats['rms_db']:.1f} dB) — lower `run_track(gain_db=...)` or `bus(amp=...)`{hot_low_crest_hint}"
                    )
                else:
                    suggestions.append(
                        f"overall RMS level is {rms_d:+.1f} dB quieter than reference "
                        f"({rendered_stats['rms_db']:.1f} vs {ref_stats['rms_db']:.1f} dB) — raise `run_track(gain_db=...)` or `bus(amp=...)`"
                    )

            st_ch_adj_ctx = (
                f" after {ch_lufs_offset:+.2f} LU mono-vs-stereo BS.1770 channel-count adjustment "
                f"({ren_st_lufs:.1f} LUFS {ren_channels}ch vs {ref_st_lufs:.1f} LUFS {ref_channels}ch)"
                if (ch_lufs_offset != 0.0 and ren_st_lufs is not None and ref_st_lufs is not None)
                else (f" ({ren_st_lufs:.1f} vs {ref_st_lufs:.1f} LUFS)" if (ren_st_lufs is not None and ref_st_lufs is not None) else "")
            )
            if eff_st_lufs_diff is not None and abs(eff_st_lufs_diff) >= 2.0:
                if eff_lufs_diff is None or abs(eff_st_lufs_diff - eff_lufs_diff) >= 1.5:
                    if eff_st_lufs_diff > 0.0:
                        suggestions.append(
                            f"peak 3s loudness is {eff_st_lufs_diff:+.1f} LUFS hotter than reference"
                            f"{st_ch_adj_ctx} — lower climax `bus(amp=...)` or `run_track(gain_db=...)`"
                        )
                    else:
                        suggestions.append(
                            f"peak 3s loudness is {eff_st_lufs_diff:+.1f} LUFS quieter than reference"
                            f"{st_ch_adj_ctx} — raise climax `bus(amp=...)` or `run_track(gain_db=...)`"
                        )

            # 3. Loudness range (LRA) & crest factor suggestions
            dr_diff = diff_summary["loudness_range_lu"]
            if dr_diff <= -2.5:
                suggestions.append(
                    f"loudness range (LRA) is {dr_diff:+.1f} LU narrower than reference "
                    f"({ren_lra:.1f} vs {ref_lra:.1f} LU) — "
                    "lower non-climax `bus(amp=...)` if the mix feels flat"
                )
            elif dr_diff >= 2.5:
                suggestions.append(
                    f"loudness range (LRA) is {dr_diff:+.1f} LU wider than reference "
                    f"({ren_lra:.1f} vs {ref_lra:.1f} LU) — "
                    "adjust quiet `bus(amp=...)` only if quiet passages are inaudible (do not flatten the climax)"
                )

            if crest_diff <= -2.5:
                is_hotter = (eff_lufs_diff is not None and eff_lufs_diff >= 1.5) or diff_summary["rms_db"] >= 1.5
                crest_drive_hint = (
                    "; if a bus/mix `distortion` or `compressor` is active, lower `distort`, `mix`, upstream `amp`, `ratio`, or `makeup_db` (not only `gain_db`)"
                    if is_hotter
                    else ""
                )
                suggestions.append(
                    f"crest factor is {crest_diff:+.1f} dB lower than reference "
                    f"({rendered_stats['crest_db']:.1f} vs {ref_stats['crest_db']:.1f} dB) — "
                    f"mix is more sustained than reference; lower pad `bus(amp=...)` or reverb/echo `mix` and `send` if clarity is masked{crest_drive_hint}"
                )
            elif crest_diff >= 2.5:
                suggestions.append(
                    f"crest factor is {crest_diff:+.1f} dB higher than reference "
                    f"({rendered_stats['crest_db']:.1f} vs {ref_stats['crest_db']:.1f} dB) — "
                    "peaks stand out more than reference; tame peaks with `fx('compressor', threshold_db=...)` or soften `attack` / filter `cutoff` if peaks are harsh"
                )

        # 4. Stereo correlation suggestions (overall, <200 Hz, >=200 Hz)
        ren_corr = float(rendered_stats["stereo_correlation"])
        ref_corr = float(ref_stats["stereo_correlation"])
        ren_corr_low = float(rendered_stats["stereo_correlation_low"])
        ref_corr_low = float(ref_stats["stereo_correlation_low"])
        ren_corr_high = float(rendered_stats["stereo_correlation_high"])
        ref_corr_high = float(ref_stats["stereo_correlation_high"])
        corr_diff = diff_summary["stereo_correlation"]
        corr_low_diff = diff_summary["stereo_correlation_low"]
        corr_high_diff = diff_summary["stereo_correlation_high"]

        if ren_channels >= 2 and ref_channels >= 2:
            if ren_corr_low < 0.5:
                suggestions.append(
                    f"low-end stereo correlation (<200 Hz) is {ren_corr_low:+.2f} "
                    f"(reference {ref_corr_low:+.2f}, diff {corr_low_diff:+.2f}) — "
                    "center sub/bass (`pan=0.0`) and high-pass stereo returns with `fx('hpf', cutoff=...)` to prevent mono bass cancellation"
                )
            elif corr_low_diff <= -0.25:
                suggestions.append(
                    f"low-end stereo correlation (<200 Hz) differs by {corr_low_diff:+.2f} "
                    f"({ren_corr_low:+.2f} vs reference {ref_corr_low:+.2f}) — "
                    "adjust bass `pan` or high-pass stereo returns with `fx('hpf', cutoff=...)` below 200 Hz"
                )

            if ren_corr < 0.0 or ren_corr_high < 0.0:
                suggestions.append(
                    f"stereo correlation is negative (overall {ren_corr:+.2f} vs {ref_corr:+.2f}, "
                    f">=200 Hz {ren_corr_high:+.2f} vs {ref_corr_high:+.2f}) — "
                    "center `pan` or reduce reverb/echo `mix` and `send`"
                )
            elif corr_high_diff >= 0.25 or (corr_diff >= 0.25 and corr_high_diff >= -0.05):
                suggestions.append(
                    f"stereo image is narrower than reference (overall {ren_corr:+.2f} vs {ref_corr:+.2f}, "
                    f">=200 Hz {ren_corr_high:+.2f} vs {ref_corr_high:+.2f}) — "
                    "widen `pan` or raise reverb/echo `mix` and `send`"
                )
            elif corr_high_diff <= -0.25 or (corr_diff <= -0.25 and ren_corr_low >= 0.5):
                suggestions.append(
                    f"stereo image is wider/less correlated than reference (overall {ren_corr:+.2f} vs {ref_corr:+.2f}, "
                    f">=200 Hz {ren_corr_high:+.2f} vs {ref_corr_high:+.2f}) — "
                    "tighten `pan` or reduce reverb/echo `mix` and `send`"
                )
        elif ren_channels >= 2 and ref_channels < 2:
            # Reference is 1-channel mono (correlation trivially +1.0): never compare corr_diff against it;
            # only warn on intrinsic anti-phase / mono-cancellation problems in the stereo render itself.
            if ren_corr_low < 0.5:
                suggestions.append(
                    f"low-end stereo correlation (<200 Hz) is {ren_corr_low:+.2f} — "
                    "center sub/bass (`pan=0.0`) and high-pass stereo returns with `fx('hpf', cutoff=...)` to prevent mono bass cancellation"
                )
            if ren_corr < -0.2 or ren_corr_high < -0.2:
                suggestions.append(
                    f"stereo correlation is negative (overall {ren_corr:+.2f}, >=200 Hz {ren_corr_high:+.2f}) — "
                    "center `pan` or reduce reverb/echo `mix` and `send`"
                )

    band_word = "band" if excluded_bands == 1 else "bands"
    note_parts = [MIX_COMPARE_NOTE]
    if excluded_bands > 0:
        note_parts.append(f"({excluded_bands} {band_word} <= -60 dB excluded from spectrum_mae_db.)")
    if ch_lufs_offset != 0.0:
        note_parts.append(
            f"(Channel-count note: rendered is {ren_channels}ch and reference is {ref_channels}ch; "
            "BS.1770 counts 1 mono channel once so equal-amplitude centred mono reads 3.01 LU lower than dual-mono stereo, "
            "and loudness suggestions adjust for this 3.01 LU offset.)"
        )
    elif ren_channels == 1 and ref_channels == 1:
        note_parts.append(f"({MONO_LUFS_NOTE}.)")
    note = " ".join(note_parts)

    return {
        "ok": True,
        "mode": "mix",
        "note": note,
        "rendered_file": os.path.abspath(rendered_wav),
        "reference_file": os.path.abspath(reference_wav),
        "rendered": rendered_stats,
        "reference": ref_stats,
        "diff": diff_summary,
        "suggestions": suggestions,
    }


def _fmt_lufs_val(val: Optional[float], width: int = 9, signed: bool = False) -> str:
    if val is None:
        return f"{'n/a':>{width + 5}s}"
    fmt = f"{val:+{width}.1f} LUFS" if signed else f"{val:{width}.1f} LUFS"
    return fmt


def format_mix_compare_report(report: Dict[str, Any]) -> str:
    """Formats a human- and LLM-readable text report for `monochord compare <rendered.wav> <reference.wav> --mix`."""
    ren = report["rendered"]
    ref = report["reference"]
    diff = report["diff"]
    suggestions = report.get("suggestions", [])
    note = report.get("note", MIX_COMPARE_NOTE)
    ren_lra = ren.get("loudness_range_lu", 0.0)
    ref_lra = ref.get("loudness_range_lu", 0.0)
    diff_lra = diff.get("loudness_range_lu", 0.0)
    ren_hr = ren.get("climax_headroom_db", 0.0)
    ref_hr = ref.get("climax_headroom_db", 0.0)
    diff_hr = diff.get("climax_headroom_db", 0.0)

    ren_ch = int(ren.get("channels", 2) or 2)
    ref_ch = int(ref.get("channels", 2) or 2)
    lines = [
        "==============================================================================",
        "  Monochord Reference-Mix Comparison (`monochord compare --mix`)",
        "==============================================================================",
        f"  {note}",
        f"  Rendered WAV:   {os.path.basename(report['rendered_file'])} "
        f"({ren['duration_seconds']:.2f}s @ {ren.get('sample_rate', 44100)} Hz, {ren_ch} ch)",
        f"  Reference WAV:  {os.path.basename(report['reference_file'])} "
        f"({ref['duration_seconds']:.2f}s @ {ref.get('sample_rate', 44100)} Hz, {ref_ch} ch)",
        "",
        "── 1. Loudness & Macro-Dynamics (Rendered vs Reference) ──────────────────────",
        f"  {'Metric':<28s}  {'Rendered':>14s}  {'Reference':>14s}  {'Diff (Ren-Ref)':>16s}",
        f"  {'-' * 28}  {'-' * 14}  {'-' * 14}  {'-' * 16}",
        f"  {'Integrated LUFS':<28s}  {_fmt_lufs_val(ren.get('lufs')):>14s}  "
        f"{_fmt_lufs_val(ref.get('lufs')):>14s}  {_fmt_lufs_val(diff.get('lufs'), width=11, signed=True):>16s}",
    ]
    if ren_ch == 1 or ref_ch == 1:
        if "lufs_channel_adjusted" in diff and diff.get("lufs_channel_adjusted") is not None:
            lines.append(
                f"  {'LUFS (channel-adjusted)':<28s}  {'(mono BS.1770 = -3.0 LU vs dual-mono)':>30s}  "
                f"{_fmt_lufs_val(diff['lufs_channel_adjusted'], width=11, signed=True):>16s}"
            )
        else:
            lines.append(f"  Note: {MONO_LUFS_NOTE}")
    lines.extend([
        f"  {'Peak 3s LUFS (short-term)':<28s}  {_fmt_lufs_val(ren.get('max_short_term_lufs')):>14s}  "
        f"{_fmt_lufs_val(ref.get('max_short_term_lufs')):>14s}  "
        f"{_fmt_lufs_val(diff.get('max_short_term_lufs'), width=11, signed=True):>16s}",
        f"  {'Loudness range (LRA)':<28s}  {ren_lra:>11.1f} LU  "
        f"{ref_lra:>11.1f} LU  {diff_lra:>+13.1f} LU",
        f"  {'Climax headroom':<28s}  {ren_hr:>11.1f} dB  "
        f"{ref_hr:>11.1f} dB  {diff_hr:>+13.1f} dB",
        f"  {'Crest factor':<28s}  {ren['crest_db']:>11.1f} dB  "
        f"{ref['crest_db']:>11.1f} dB  {diff['crest_db']:>+13.1f} dB",
        f"  {'RMS level':<28s}  {ren['rms_db']:>11.1f} dB  "
        f"{ref['rms_db']:>11.1f} dB  {diff['rms_db']:>+13.1f} dB",
        f"  {'Peak level':<28s}  {ren['peak_db']:>11.1f} dB  "
        f"{ref['peak_db']:>11.1f} dB  {diff['peak_db']:>+13.1f} dB",
        f"  {'Spectral centroid':<28s}  {ren['centroid_hz']:>11.1f} Hz  "
        f"{ref['centroid_hz']:>11.1f} Hz  {diff['centroid_hz']:>+13.1f} Hz",
        "",
        f"── 2. 6-Band Relative Spectrum (MAE: {diff['spectrum_mae_db']:.2f} dB) ────────────────────────────",
        f"  {'Band':<22s}  {'Rendered (dB)':>14s}  {'Reference (dB)':>14s}  {'Diff (Ren-Ref)':>16s}",
        f"  {'-' * 22}  {'-' * 14}  {'-' * 14}  {'-' * 16}",
    ])

    for band_key, _, _ in SPECTRUM_BANDS:
        s_val = float(ren["spectrum_db"].get(band_key, _SILENCE_DB))
        r_val = float(ref["spectrum_db"].get(band_key, _SILENCE_DB))
        d_val = float(diff["spectrum_db"].get(band_key, 0.0))
        s_str = f"{s_val:8.1f} dB" if s_val > -100.0 else "     silent"
        r_str = f"{r_val:8.1f} dB" if r_val > -100.0 else "     silent"
        d_str = f"{d_val:+8.1f} dB"
        lines.append(f"  {band_key:<22s}  {s_str:>14s}  {r_str:>14s}  {d_str:>16s}")

    ren_lr = float(ren.get("lr_balance_db") or 0.0)
    ref_lr = float(ref.get("lr_balance_db") or 0.0)
    diff_lr = float(diff.get("lr_balance_db") or 0.0)
    lines.extend(
        [
            "",
            "── 3. Stereo Phase Correlation & L/R Balance ──────────────────────────────────",
            f"  {'Metric':<28s}  {'Rendered':>14s}  {'Reference':>14s}  {'Diff (Ren-Ref)':>16s}",
            f"  {'-' * 28}  {'-' * 14}  {'-' * 14}  {'-' * 16}",
            f"  {'Overall stereo correlation':<28s}  {ren['stereo_correlation']:>+14.3f}  "
            f"{ref['stereo_correlation']:>+14.3f}  {diff['stereo_correlation']:>+16.3f}",
            f"  {'Low (<200 Hz) correlation':<28s}  {ren['stereo_correlation_low']:>+14.3f}  "
            f"{ref['stereo_correlation_low']:>+14.3f}  {diff['stereo_correlation_low']:>+16.3f}",
            f"  {'High (>=200 Hz) correlation':<28s}  {ren['stereo_correlation_high']:>+14.3f}  "
            f"{ref['stereo_correlation_high']:>+14.3f}  {diff['stereo_correlation_high']:>+16.3f}",
            f"  {'L/R balance (R - L)':<28s}  {ren_lr:>+11.1f} dB  "
            f"{ref_lr:>+11.1f} dB  {diff_lr:>+13.1f} dB",
            "",
            "── 4. Concrete Mix & EQ Suggestions ───────────────────────────────────────────",
        ]
    )

    if suggestions:
        for item in suggestions:
            lines.append(f"  - {item}")
    else:
        lines.append("  - Mix closely matches reference across loudness, dynamics, spectrum, and stereo field.")

    return "\n".join(lines)


def main(
    ref_wav: str,
    synth: Optional[str] = None,
    note: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    fit: Optional[str] = None,
    bpm: float = 120.0,
    output_file: Optional[str] = None,
    as_json: bool = False,
    mix: bool = False,
    reference_wav: Optional[str] = None,
) -> Dict[str, Any]:
    """CLI entry point for `monochord compare`."""
    if mix:
        if not ref_wav or not reference_wav:
            raise ValueError(
                "Usage: monochord compare <rendered.wav> <reference.wav> --mix [--json]"
            )
        report = compare_mix_wav(rendered_wav=ref_wav, reference_wav=reference_wav)
        if as_json:
            from monochord.cli import _json_dumps

            print(_json_dumps(report, indent=2))
        else:
            print(format_mix_compare_report(report))
        return report

    report = compare_wav(
        ref_wav=ref_wav,
        synth=synth,
        note=note,
        params=params,
        fit=fit,
        bpm=bpm,
        output_file=output_file,
    )
    if as_json:
        from monochord.cli import _json_dumps

        print(_json_dumps(report, indent=2))
    else:
        print(format_compare_report(report))
    return report
