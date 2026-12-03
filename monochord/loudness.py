"""Loudness statistics for rendered audio: peak, 4x oversampled BS.1770-4 true peak, RMS and LUFS.

Uses numpy so `monochord render` reports levels as text without external audio libraries.
True peak uses the 48-tap 4-phase polyphase FIR filter from ITU-R BS.1770-4 Annex 2 Table 3.
The LUFS value follows BS.1770 (K-weighting, 400 ms blocks, absolute and relative gates);
coefficients are derived for the file's own sample rate, so treat it as accurate to
about 0.1 LU rather than certified.
"""

import math
import os
import struct
import sys
from array import array
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from monochord.core.notes import _strip_colon

try:
    from scipy.signal import lfilter
except ImportError:
    lfilter = None

_SILENCE_DB = -120.0
_LR_BALANCE_MAX_DB = 60.0
MONO_LUFS_NOTE = "mono BS.1770 (1 channel counted once; 3.0 LU lower than dual-mono stereo)"
MONO_LUFS_TEXT_SUFFIX = " (mono BS.1770, 3 LU below dual-mono stereo)"
_FFT_BLOCK = 4096
_FFT_CACHE: Dict[Tuple[int, int], Dict[str, Any]] = {}
_K_STAGE_CACHE: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}

SPECTRUM_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("sub_20_60", 20.0, 60.0),
    ("bass_60_250", 60.0, 250.0),
    ("low_mid_250_800", 250.0, 800.0),
    ("presence_800_4000", 800.0, 4000.0),
    ("brilliance_4k_10k", 4000.0, 10000.0),
    ("air_10k_20k", 10000.0, 20000.0),
)


def empty_spectrum_db() -> Dict[str, float]:
    """Returns a silent 6-band spectrum dict with all bands at -120.0 dB."""
    return {name: _SILENCE_DB for name, _, _ in SPECTRUM_BANDS}


def _get_fft_plan(fs: int, n_fft: int = _FFT_BLOCK) -> Dict[str, Any]:
    key = (int(fs), int(n_fft))
    plan = _FFT_CACHE.get(key)
    if plan is not None:
        return plan
    hann = (0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(n_fft, dtype=np.float64) / n_fft)) * math.sqrt(8.0 / 3.0)
    hann.flags.writeable = False
    n_bins = n_fft // 2 + 1
    weights = np.full(n_bins, 2.0 / n_fft, dtype=np.float64)
    weights[0] = 1.0 / n_fft
    if n_fft % 2 == 0:
        weights[-1] = 1.0 / n_fft
    weights.flags.writeable = False

    freqs = np.fft.rfftfreq(n_fft, 1.0 / fs) if fs > 0 else np.zeros(n_bins, dtype=np.float64)
    band_slices: List[Tuple[str, slice]] = []
    for i, (name, f_lo, f_hi) in enumerate(SPECTRUM_BANDS):
        if i == len(SPECTRUM_BANDS) - 1:
            idx = np.flatnonzero((freqs >= f_lo) & (freqs <= f_hi))
        else:
            idx = np.flatnonzero((freqs >= f_lo) & (freqs < f_hi))
        if len(idx) > 0:
            band_slices.append((name, slice(int(idx[0]), int(idx[-1]) + 1)))
        else:
            band_slices.append((name, slice(0, 0)))

    low_idx = np.flatnonzero((freqs > 0.0) & (freqs < 200.0))
    low_slice = slice(int(low_idx[0]), int(low_idx[-1]) + 1) if len(low_idx) > 0 else slice(0, 0)
    high_idx = np.flatnonzero(freqs >= 200.0)
    high_slice = slice(int(high_idx[0]), int(high_idx[-1]) + 1) if len(high_idx) > 0 else slice(0, 0)

    plan = {
        "n_fft": n_fft,
        "n_bins": n_bins,
        "hann": hann,
        "weights": weights,
        "band_slices": tuple(band_slices),
        "low_slice": low_slice,
        "high_slice": high_slice,
    }
    if len(_FFT_CACHE) >= 16:
        _FFT_CACHE.clear()
    _FFT_CACHE[key] = plan
    return plan


def _db(x: float) -> float:
    return (20.0 * math.log10(x) if x > 1e-6 else _SILENCE_DB) + 0.0


def _lr_balance_db(e_l: float, e_r: float, floor: float = 0.0) -> float:
    """Signed R - L RMS energy balance in dB, clamped to [-60.0, +60.0] (0.0 when silent/centered)."""
    if not (math.isfinite(e_l) and math.isfinite(e_r)):
        return 0.0
    if e_l <= floor and e_r <= floor:
        return 0.0
    if e_l <= 0.0:
        return _LR_BALANCE_MAX_DB
    if e_r <= 0.0:
        return -_LR_BALANCE_MAX_DB
    db = 10.0 * math.log10(e_r / e_l)
    clamped = max(-_LR_BALANCE_MAX_DB, min(_LR_BALANCE_MAX_DB, db))
    return round(clamped, 1) + 0.0


def _timbre_stats(peak: float, rms: float, sum_sq: float, diff_sq: float, fs: int) -> Tuple[float, float]:
    """Computes spectral centroid (Hz) via Parseval's difference identity and crest factor (dB)."""
    if (
        not (math.isfinite(peak) and math.isfinite(rms) and math.isfinite(sum_sq) and math.isfinite(diff_sq))
        or peak <= 1e-6
        or rms <= 1e-6
        or sum_sq <= 1e-12
        or fs <= 0
    ):
        return 0.0, 0.0
    ratio = min(2.0, math.sqrt(max(0.0, diff_sq / sum_sq)))
    centroid_hz = round((fs / math.pi) * math.asin(ratio / 2.0), 1) + 0.0
    crest_db = round(20.0 * math.log10(max(1.0, peak / rms)), 1) + 0.0
    return centroid_hz, crest_db


def _k_weighting(fs: int) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Biquad (b, a) pairs for the shelving and high-pass K-weighting stages, normalized by a0."""
    # Pre-filter shelf in the bilinear form that reproduces the BS.1770 coefficients at 48 kHz
    f0, gain, q = min(1681.974450955533, 0.45 * fs), 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / fs)
    vh = 10 ** (gain / 20)
    vb = vh ** 0.4996667741545416
    d = 1 + k / q + k * k
    shelf = (
        ((vh + vb * k / q + k * k) / d, 2 * (k * k - vh) / d, (vh - vb * k / q + k * k) / d),
        (d / d, 2 * (k * k - 1) / d, (1 - k / q + k * k) / d),
    )
    f0, q = min(38.13547087602444, 0.45 * fs), 0.5003270373238773
    w0 = 2 * math.pi * f0 / fs
    alpha = math.sin(w0) / (2 * q)
    cs = math.cos(w0)
    hp = (((1 + cs) / 2, -(1 + cs), (1 + cs) / 2), (1 + alpha, -2 * cs, 1 - alpha))
    out = []
    for b, a in (shelf, hp):
        out.append(tuple(v / a[0] for v in b) + tuple(v / a[0] for v in a[1:]))
    return out[0], out[1]


def _init_k_stage(b0: float, b1: float, b2: float, a1: float, a2: float) -> Dict[str, Any]:
    """Precomputes remainder-form 1-pole parameters for a K-weighting biquad stage."""
    disc = a1 * a1 - 4.0 * a2
    c1 = b1 - b0 * a1
    c2 = b2 - b0 * a2
    if disc < 0.0:
        alpha_p = -0.5 * a1
        beta = 0.5 * math.sqrt(-disc)
        lam = complex(alpha_p, beta)
        r_mag = math.hypot(alpha_p, beta)
        neg_log_r = -math.log(max(min(r_mag, 1.0 - 1e-12), 1e-30))
        chunk = min(1024, max(1, int(300.0 / max(neg_log_r, 1e-12))))
        p_full = lam ** np.arange(1, chunk + 1, dtype=np.float64)
        inv_p_full = 1.0 / p_full
        p_full.flags.writeable = False
        inv_p_full.flags.writeable = False
        return {
            "b0": b0,
            "b1": b1,
            "b2": b2,
            "a1": a1,
            "a2": a2,
            "c1": c1,
            "c2": c2,
            "complex": True,
            "lam": lam,
            "alpha_over_beta": alpha_p / beta,
            "chunk": chunk,
            "p_full": p_full,
            "inv_p_full": inv_p_full,
        }
    sd = math.sqrt(max(0.0, disc))
    lam1 = 0.5 * (-a1 + sd)
    lam2 = 0.5 * (-a1 - sd)
    r_min = min(
        abs(lam1) if abs(lam1) >= 1e-15 else 1.0,
        abs(lam2) if abs(lam2) >= 1e-15 else 1.0,
    )
    neg_log_r = -math.log(max(min(r_min, 1.0 - 1e-12), 1e-30))
    chunk = min(1024, max(1, int(300.0 / max(neg_log_r, 1e-12))))
    idx = np.arange(1, chunk + 1, dtype=np.float64)
    p1_full = (lam1 ** idx) if abs(lam1) >= 1e-15 else None
    inv_p1_full = (1.0 / p1_full) if p1_full is not None else None
    p2_full = (lam2 ** idx) if abs(lam2) >= 1e-15 else None
    inv_p2_full = (1.0 / p2_full) if p2_full is not None else None
    for arr in (p1_full, inv_p1_full, p2_full, inv_p2_full):
        if arr is not None:
            arr.flags.writeable = False
    return {
        "b0": b0,
        "b1": b1,
        "b2": b2,
        "a1": a1,
        "a2": a2,
        "c1": c1,
        "c2": c2,
        "complex": False,
        "lam1": lam1,
        "lam2": lam2,
        "chunk": chunk,
        "p1_full": p1_full,
        "inv_p1_full": inv_p1_full,
        "p2_full": p2_full,
        "inv_p2_full": inv_p2_full,
    }


def _get_k_stage_params(fs: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    key = int(fs)
    cached = _K_STAGE_CACHE.get(key)
    if cached is not None:
        return cached
    s0, s1 = _k_weighting(key)
    res = (_init_k_stage(*s0), _init_k_stage(*s1))
    if len(_K_STAGE_CACHE) >= 16:
        _K_STAGE_CACHE.clear()
    _K_STAGE_CACHE[key] = res
    return res


def _run_k_1pole_real(
    u: np.ndarray,
    chunk: int,
    p_full: Optional[np.ndarray],
    inv_p_full: Optional[np.ndarray],
) -> np.ndarray:
    """Vectorized 1-pole real recurrence w[n] = lam * w[n-1] + u[n] with w[-1] = 0."""
    n = len(u)
    if p_full is None or inv_p_full is None:
        return u.copy()
    if n <= chunk:
        return np.cumsum(u * inv_p_full[:n]) * p_full[:n]
    out = np.empty(n, dtype=np.float64)
    n_chunks = n // chunk
    w_prev = 0.0
    if n_chunks >= 2:
        n_full = n_chunks * chunk
        s_2d = np.cumsum(u[:n_full].reshape(n_chunks, chunk) * inv_p_full, axis=1)
        p_last = float(p_full[-1])
        w_prevs = np.empty(n_chunks, dtype=np.float64)
        s_last = s_2d[:, -1]
        for k in range(n_chunks):
            w_prevs[k] = w_prev
            w_prev = p_last * (w_prev + float(s_last[k]))
        out[:n_full] = (p_full * (w_prevs[:, None] + s_2d)).ravel()
        start_rem = n_full
    else:
        start_rem = 0
    for start in range(start_rem, n, chunk):
        end = min(start + chunk, n)
        m = end - start
        p = p_full if m == chunk else p_full[:m]
        inv_p = inv_p_full if m == chunk else inv_p_full[:m]
        w = p * (w_prev + np.cumsum(u[start:end] * inv_p))
        w_prev = float(w[-1])
        out[start:end] = w
    return out


def _run_k_stage(
    x_arr: np.ndarray, st: Dict[str, Any], z1: float = 0.0, z2: float = 0.0
) -> Tuple[np.ndarray, float, float]:
    """Filters a 1-D float64 array through one K-weighting biquad stage, returning (y, z1, z2)."""
    n = len(x_arr)
    if n == 0:
        return x_arr, z1, z2
    b0 = st["b0"]
    b1 = st["b1"]
    b2 = st["b2"]
    a1 = st["a1"]
    a2 = st["a2"]
    if n == 1:
        v = float(x_arr[0])
        o = b0 * v + z1
        z1 = b1 * v - a1 * o + z2
        z2 = b2 * v - a2 * o
        return np.array([o], dtype=np.float64), z1, z2

    c1 = st["c1"]
    c2 = st["c2"]
    u_r = np.empty(n, dtype=np.float64)
    u_r[0] = z1
    u_r[1] = c1 * float(x_arr[0]) + z2
    if n > 2:
        u_r[2:] = c1 * x_arr[1:-1] + c2 * x_arr[:-2]

    chunk = st["chunk"]
    if st["complex"]:
        aob = st["alpha_over_beta"]
        p_full = st["p_full"]
        inv_p_full = st["inv_p_full"]
        r = np.empty(n, dtype=np.float64)
        n_chunks = n // chunk
        w_prev = 0.0j
        if n_chunks >= 2:
            n_full = n_chunks * chunk
            s_2d = np.cumsum(u_r[:n_full].reshape(n_chunks, chunk) * inv_p_full, axis=1)
            p_last = complex(p_full[-1])
            w_prevs = np.empty(n_chunks, dtype=np.complex128)
            s_last = s_2d[:, -1]
            for k in range(n_chunks):
                w_prevs[k] = w_prev
                w_prev = p_last * (w_prev + complex(s_last[k]))
            w_2d = p_full * (w_prevs[:, None] + s_2d)
            r[:n_full] = (w_2d.real + aob * w_2d.imag).ravel()
            start_rem = n_full
        else:
            start_rem = 0
        for start in range(start_rem, n, chunk):
            end = min(start + chunk, n)
            m = end - start
            p = p_full if m == chunk else p_full[:m]
            inv_p = inv_p_full if m == chunk else inv_p_full[:m]
            s = np.cumsum(u_r[start:end] * inv_p)
            w = p * (w_prev + s)
            w_prev = w[-1]
            r[start:end] = w.real + aob * w.imag
    else:
        v = _run_k_1pole_real(u_r, chunk, st["p1_full"], st["inv_p1_full"])
        r = _run_k_1pole_real(v, chunk, st["p2_full"], st["inv_p2_full"])

    y = b0 * x_arr + r
    y_last = float(y[-1])
    y_prev = float(y[-2])
    x_last = float(x_arr[-1])
    x_prev = float(x_arr[-2])
    z2_prev = b2 * x_prev - a2 * y_prev
    z1_new = b1 * x_last - a1 * y_last + z2_prev
    z2_new = b2 * x_last - a2 * y_last
    return y, z1_new, z2_new


def _weighted_square(x: Any, fs: int) -> np.ndarray:
    """K-weights one channel and returns the squared samples."""
    x_arr = np.asarray(x, dtype=np.float64)
    if lfilter is not None:
        stages = _k_weighting(fs)
        for b0, b1, b2, a1, a2 in stages:
            x_arr = lfilter([b0, b1, b2], [1.0, a1, a2], x_arr)
        return x_arr * x_arr

    for st in _get_k_stage_params(fs):
        x_arr, _, _ = _run_k_stage(x_arr, st)
    return x_arr * x_arr


def integrated_lufs(channels: Any, fs: int) -> Optional[float]:
    """Gated integrated loudness in LUFS, or None if the audio is too short or too quiet."""
    block, step = int(0.4 * fs), int(0.1 * fs)
    n = len(channels[0])
    if n < block:
        return None
    squares = [_weighted_square(ch, fs) for ch in channels]
    # prefix sums make each overlapping block O(channels)
    prefix = [np.concatenate(([0.0], np.cumsum(sq))) for sq in squares]
    starts = np.arange(0, n - block + 1, step)
    powers_arr = np.zeros(len(starts), dtype=np.float64)
    for p in prefix:
        powers_arr += (p[starts + block] - p[starts]) / block
    powers = powers_arr.tolist()

    return _gated_lufs(powers)


def _gated_lufs(powers: List[float]) -> Optional[float]:
    """BS.1770 absolute (-70 LUFS) and relative (-10 LU) gating over 400 ms block powers."""
    p_arr = np.asarray(powers, dtype=np.float64)
    p_pos = p_arr[p_arr > 0.0]
    if p_pos.size == 0:
        return None
    l_pos = -0.691 + 10.0 * np.log10(p_pos)
    mask1 = l_pos > -70.0
    if not np.any(mask1):
        return None
    g1 = p_pos[mask1]
    l1 = l_pos[mask1]
    relative = (-0.691 + 10.0 * math.log10(float(np.mean(g1)))) - 10.0
    g2 = g1[l1 > relative]
    if g2.size == 0:
        return None
    return round(-0.691 + 10.0 * math.log10(float(np.mean(g2))), 1)


class _KWeightedSteps:
    """Streaming K-weighting for one channel: feeds samples, yields the energy of each 100 ms step."""

    def __init__(self, fs: int, step: int):
        self._stage_params = _get_k_stage_params(fs)
        self.state = [[0.0, 0.0], [0.0, 0.0]]
        self.step = step
        self.acc = 0.0
        self.count = 0

    def feed_zeros(self, n: int, out: List[float]) -> None:
        if n <= 0:
            return
        if all(abs(z1) < 1e-15 and abs(z2) < 1e-15 for z1, z2 in self.state):
            for st in self.state:
                st[0] = 0.0
                st[1] = 0.0
            total = self.count + n
            step = self.step
            if total < step:
                self.count = total
            else:
                out.append(self.acc)
                self.acc = 0.0
                rem = total - step
                n_zero = rem // step
                if n_zero > 0:
                    out.extend([0.0] * n_zero)
                self.count = rem % step
            return
        self.feed(np.zeros(n, dtype=np.float64), out)

    def feed(self, x: Any, out: List[float]) -> None:
        x_arr = np.asarray(x, dtype=np.float64)
        n = len(x_arr)
        if n == 0:
            return
        for si, st in enumerate(self._stage_params):
            z1, z2 = self.state[si]
            x_arr, z1, z2 = _run_k_stage(x_arr, st, z1, z2)
            self.state[si] = [z1, z2]
        sq = x_arr * x_arr
        acc, count, step = self.acc, self.count, self.step
        pos = 0
        if count > 0:
            need = step - count
            if n < need:
                self.acc = acc + float(np.sum(sq))
                self.count = count + n
                return
            out.append(acc + float(np.sum(sq[:need])))
            pos = need
            acc = 0.0
            count = 0
        rem = n - pos
        n_steps = rem // step
        if n_steps > 0:
            end_steps = pos + n_steps * step
            out.extend(sq[pos:end_steps].reshape(n_steps, step).sum(axis=1).tolist())
            pos = end_steps
        if pos < n:
            acc = float(np.sum(sq[pos:]))
            count = n - pos
        self.acc = acc
        self.count = count


# ITU-R BS.1770-4 Annex 2 Table 3: 48-tap 4-phase polyphase FIR true-peak filter (4 x 12 taps).
BS1770_TP_PHASES = np.array(
    [
        [
             0.0017089843750,  0.0109863281250, -0.0196533203125,  0.0332031250000,
            -0.0594482421875,  0.1373291015625,  0.9721679687500, -0.1022949218750,
             0.0476074218750, -0.0266113281250,  0.0148925781250, -0.0083007812500,
        ],
        [
            -0.0291748046875,  0.0292968750000, -0.0517578125000,  0.0891113281250,
            -0.1665039062500,  0.4650878906250,  0.7797851562500, -0.2003173828125,
             0.1015625000000, -0.0582275390625,  0.0330810546875, -0.0189208984375,
        ],
        [
            -0.0189208984375,  0.0330810546875, -0.0582275390625,  0.1015625000000,
            -0.2003173828125,  0.7797851562500,  0.4650878906250, -0.1665039062500,
             0.0891113281250, -0.0517578125000,  0.0292968750000, -0.0291748046875,
        ],
        [
            -0.0083007812500,  0.0148925781250, -0.0266113281250,  0.0476074218750,
            -0.1022949218750,  0.9721679687500,  0.1373291015625, -0.0594482421875,
             0.0332031250000, -0.0196533203125,  0.0109863281250,  0.0017089843750,
        ],
    ],
    dtype=np.float64,
)
BS1770_TP_PHASES.flags.writeable = False
_BS1770_TP_KERN_T = np.ascontiguousarray(BS1770_TP_PHASES[:, ::-1].T)
_BS1770_TP_KERN_T.flags.writeable = False
_TP_L1_BOUND = float(np.max(np.sum(np.abs(_BS1770_TP_KERN_T), axis=0))) * (1.0 + 1e-12)
_TP_TAPS_PER_PHASE = 12
_TP_HIST_LEN = _TP_TAPS_PER_PHASE - 1
_TP_SUBCHUNK = 4096
_TP_ZERO_FLUSH = np.zeros(_TP_HIST_LEN, dtype=np.float64)
_TP_ZERO_FLUSH.flags.writeable = False


def _tp_advance_hist(sig: np.ndarray, hist: np.ndarray) -> None:
    """Updates 11-sample FIR history `hist` in-place as if `sig` streamed through."""
    n = len(sig)
    if n >= _TP_HIST_LEN:
        hist[:] = sig[n - _TP_HIST_LEN :]
    elif n > 0:
        keep = _TP_HIST_LEN - n
        hist[:keep] = hist[n:]
        hist[keep:] = sig


def _tp_stream_channel(
    sig: np.ndarray,
    hist: np.ndarray,
    buf: np.ndarray,
    floor: float = 0.0,
    sig_max: Optional[float] = None,
) -> float:
    """Streams `sig` through the 4-phase BS.1770-4 FIR filter, updating `hist` (len 11) in-place."""
    n = len(sig)
    if n <= 0:
        return 0.0
    if floor > 0.0:
        sm = float(np.max(np.abs(sig))) if sig_max is None else sig_max
        hm = float(np.max(np.abs(hist)))
        mx = sm if sm >= hm else hm
        if _TP_L1_BOUND * mx <= floor:
            _tp_advance_hist(sig, hist)
            return 0.0
    max_tp = 0.0
    for s in range(0, n, _TP_SUBCHUNK):
        e = min(s + _TP_SUBCHUNK, n)
        m = e - s
        total = _TP_HIST_LEN + m
        b = buf[:total]
        b[:_TP_HIST_LEN] = hist
        b[_TP_HIST_LEN:total] = sig[s:e]
        hist[:] = b[m:total]
        win = sliding_window_view(b, _TP_TAPS_PER_PHASE, writeable=False)
        out4 = win @ _BS1770_TP_KERN_T
        tp = float(np.max(np.abs(out4)))
        if tp > max_tp:
            max_tp = tp
    return max_tp


def _tp_accumulate_channel_envelope(
    sig: np.ndarray, hist: np.ndarray, buf: np.ndarray, abs_max: np.ndarray
) -> None:
    """Updates `abs_max[i] = max(abs_max[i], max_p |y_p[i]|)` across the 4 BS.1770-4 phases."""
    n = len(sig)
    if n <= 0:
        return
    for s in range(0, n, _TP_SUBCHUNK):
        e = min(s + _TP_SUBCHUNK, n)
        m = e - s
        total = _TP_HIST_LEN + m
        b = buf[:total]
        b[:_TP_HIST_LEN] = hist
        b[_TP_HIST_LEN:total] = sig[s:e]
        hist[:] = b[m:total]
        win = sliding_window_view(b, _TP_TAPS_PER_PHASE)
        out4 = win @ _BS1770_TP_KERN_T
        np.maximum(abs_max[s:e], np.max(np.abs(out4), axis=1), out=abs_max[s:e])


class _TelemetryDict(dict):
    """Dict subclass carrying internal telemetry metadata without altering serialized JSON keys."""

    _loud_plateau_ratio: float = 0.0


class _AudioTelemetryAccumulator:
    """Single-pass streaming accumulator for loudness, 6-band spectrum, macro-dynamics, stereo correlation, and L/R balance."""

    def __init__(self, fs: int, channels: int = 2, lufs: bool = True, compute_diff: bool = True):
        self.fs = int(fs)
        self.channels = max(1, int(channels))
        self.lufs = bool(lufs)
        self.compute_diff = bool(compute_diff)
        self.n_frames = 0
        self.peak = 0.0
        self.true_peak = 0.0
        self._tp_hist = np.zeros((self.channels, _TP_HIST_LEN), dtype=np.float64)
        self._tp_hist_nonzero = False
        self._tp_mono_identical = True
        self._tp_buf = np.empty(_TP_SUBCHUNK + _TP_HIST_LEN, dtype=np.float64)
        self.sum_sq = 0.0
        self.diff_sq = 0.0
        self._prev = [0.0] * self.channels

        self.sum_l = 0.0
        self.sum_r = 0.0
        self.sum_l2 = 0.0
        self.sum_r2 = 0.0
        self.sum_lr = 0.0

        self._step = int(0.1 * self.fs) if self.fs > 0 else 0
        self._block = int(0.4 * self.fs) if self.fs > 0 else 0
        self._use_step_lufs = self.lufs and self._step > 0 and (self._block == 4 * self._step)
        self._k_filters = (
            [_KWeightedSteps(self.fs, self._step) for _ in range(self.channels)]
            if self._use_step_lufs
            else []
        )
        self._k_steps: List[List[float]] = [[] for _ in range(self.channels)] if self._use_step_lufs else []

        self._raw_steps: List[float] = []
        self._raw_step_acc = 0.0
        self._raw_step_count = 0

        self._plan = _get_fft_plan(self.fs, _FFT_BLOCK)
        n_bins = self._plan["n_bins"]
        self._pl_acc = np.zeros(n_bins, dtype=np.float64)
        self._pr_acc = np.zeros(n_bins, dtype=np.float64)
        self._plr_acc = np.zeros(n_bins, dtype=np.float64)
        self._extra_spec_acc: Optional[np.ndarray] = (
            np.zeros(n_bins, dtype=np.float64) if self.channels > 2 else None
        )
        self._fft_buf_l = np.zeros(_FFT_BLOCK, dtype=np.float64)
        self._fft_buf_r = np.zeros(_FFT_BLOCK, dtype=np.float64) if self.channels >= 2 else None
        self._fft_buf_len = 0

    def _feed_raw_steps(self, sq_sum: np.ndarray) -> None:
        step = self._step
        if step <= 0:
            return
        n = len(sq_sum)
        acc = self._raw_step_acc
        count = self._raw_step_count
        out = self._raw_steps
        pos = 0
        if count > 0:
            need = step - count
            if n < need:
                self._raw_step_acc = acc + float(np.sum(sq_sum))
                self._raw_step_count = count + n
                return
            out.append(acc + float(np.sum(sq_sum[:need])))
            pos = need
            acc = 0.0
            count = 0
        rem = n - pos
        n_steps = rem // step
        if n_steps > 0:
            end_steps = pos + n_steps * step
            out.extend(sq_sum[pos:end_steps].reshape(n_steps, step).sum(axis=1).tolist())
            pos = end_steps
        if pos < n:
            acc = float(np.sum(sq_sum[pos:]))
            count = n - pos
        self._raw_step_acc = acc
        self._raw_step_count = count

    def _process_fft_block(self, blk_l: np.ndarray, blk_r: Optional[np.ndarray]) -> None:
        hann = self._plan["hann"]
        win_l = blk_l * hann
        xl = np.fft.rfft(win_l)
        pl = xl.real * xl.real + xl.imag * xl.imag
        self._pl_acc += pl
        if blk_r is not None:
            if blk_r is blk_l or np.array_equal(blk_l, blk_r):
                self._pr_acc += pl
                self._plr_acc += pl
            else:
                win_r = blk_r * hann
                xr = np.fft.rfft(win_r)
                pr = xr.real * xr.real + xr.imag * xr.imag
                self._pr_acc += pr
                self._plr_acc += xl.real * xr.real + xl.imag * xr.imag

    def _process_fft_tail(self, tail_l: np.ndarray, tail_r: Optional[np.ndarray]) -> None:
        m = len(tail_l)
        if m == 0:
            return
        if not (np.any(tail_l) or (tail_r is not None and np.any(tail_r))):
            return
        n_fft = self._plan["n_fft"]
        if m >= 8:
            w = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(m, dtype=np.float64) / m)
            w_ms = float(np.mean(w * w))
            if w_ms > 1e-12:
                w = w * math.sqrt(1.0 / w_ms)
            win_l = tail_l * w
        else:
            w = None
            win_l = tail_l
        xl = np.fft.rfft(win_l, n=n_fft)
        pl = xl.real * xl.real + xl.imag * xl.imag
        self._pl_acc += pl
        if tail_r is not None:
            if tail_r is tail_l or np.array_equal(tail_l, tail_r):
                self._pr_acc += pl
                self._plr_acc += pl
            else:
                win_r = tail_r * w if w is not None else tail_r
                xr = np.fft.rfft(win_r, n=n_fft)
                pr = xr.real * xr.real + xr.imag * xr.imag
                self._pr_acc += pr
                self._plr_acc += xl.real * xr.real + xl.imag * xr.imag

    def _feed_fft(self, sub_l: np.ndarray, sub_r: Optional[np.ndarray], is_zero: bool = False) -> None:
        n = len(sub_l)
        if n == 0:
            return
        buf_len = self._fft_buf_len
        if buf_len == 0 and n == _FFT_BLOCK:
            if not is_zero:
                self._process_fft_block(sub_l, sub_r)
            return

        pos = 0
        if buf_len > 0:
            need = _FFT_BLOCK - buf_len
            if n < need:
                self._fft_buf_l[buf_len : buf_len + n] = sub_l
                if sub_r is not None and self._fft_buf_r is not None:
                    self._fft_buf_r[buf_len : buf_len + n] = sub_r
                self._fft_buf_len = buf_len + n
                return
            self._fft_buf_l[buf_len:_FFT_BLOCK] = sub_l[:need]
            if sub_r is not None and self._fft_buf_r is not None:
                self._fft_buf_r[buf_len:_FFT_BLOCK] = sub_r[:need]
            if np.any(self._fft_buf_l) or (self._fft_buf_r is not None and np.any(self._fft_buf_r)):
                self._process_fft_block(self._fft_buf_l, self._fft_buf_r)
            pos = need
            buf_len = 0

        rem = n - pos
        n_blocks = rem // _FFT_BLOCK
        if n_blocks > 0:
            if not is_zero:
                for b in range(n_blocks):
                    s = pos + b * _FFT_BLOCK
                    e = s + _FFT_BLOCK
                    bl = sub_l[s:e]
                    br = sub_r[s:e] if sub_r is not None else None
                    if np.any(bl) or (br is not None and np.any(br)):
                        self._process_fft_block(bl, br)
            pos += n_blocks * _FFT_BLOCK

        tail = n - pos
        if tail > 0:
            self._fft_buf_l[:tail] = sub_l[pos:]
            if sub_r is not None and self._fft_buf_r is not None:
                self._fft_buf_r[:tail] = sub_r[pos:]
            buf_len = tail
        self._fft_buf_len = buf_len

    def _feed_tp_zeros(self, n_frames: int) -> None:
        if not self._tp_hist_nonzero or n_frames <= 0:
            return
        flush_n = min(n_frames, _TP_HIST_LEN)
        zeros = _TP_ZERO_FLUSH[:flush_n]
        n_active_ch = 1 if (self.channels == 2 and self._tp_mono_identical) else self.channels
        tp_floor = self.true_peak if math.isfinite(self.true_peak) else 0.0
        for c in range(n_active_ch):
            tp = _tp_stream_channel(zeros, self._tp_hist[c], self._tp_buf, floor=tp_floor, sig_max=0.0)
            if math.isfinite(self.true_peak) and tp > self.true_peak:
                self.true_peak = tp
                tp_floor = tp
        if n_active_ch == 1 and self.channels == 2:
            if flush_n >= _TP_HIST_LEN:
                self._tp_hist[1, :] = 0.0
            else:
                self._tp_hist[1, :] = self._tp_hist[0, :]
        if n_frames >= _TP_HIST_LEN or not np.any(self._tp_hist):
            self._tp_hist.fill(0.0)
            self._tp_hist_nonzero = False

    def feed_zeros(self, n_frames: int) -> None:
        """Fast path for feeding `n_frames` of exact zeros across all channels."""
        if n_frames <= 0:
            return
        self._feed_tp_zeros(n_frames)
        if self.compute_diff:
            for c in range(self.channels):
                pv = self._prev[c]
                if pv != 0.0:
                    self.diff_sq += pv * pv
                    self._prev[c] = 0.0
        self.n_frames += n_frames

        if not self.lufs and self._step > 0:
            total_in_step = self._raw_step_count + n_frames
            if total_in_step < self._step:
                self._raw_step_count = total_in_step
            else:
                self._raw_steps.append(self._raw_step_acc)
                self._raw_step_acc = 0.0
                rem_after = total_in_step - self._step
                n_zero_steps = rem_after // self._step
                if n_zero_steps > 0:
                    self._raw_steps.extend([0.0] * n_zero_steps)
                self._raw_step_count = rem_after % self._step

        if self._use_step_lufs:
            for c in range(self.channels):
                self._k_filters[c].feed_zeros(n_frames, self._k_steps[c])

        buf_len = self._fft_buf_len
        if buf_len == 0:
            rem_fft = n_frames % _FFT_BLOCK
            if rem_fft > 0:
                self._fft_buf_l[:rem_fft] = 0.0
                if self._fft_buf_r is not None:
                    self._fft_buf_r[:rem_fft] = 0.0
                self._fft_buf_len = rem_fft
        else:
            need = _FFT_BLOCK - buf_len
            if n_frames < need:
                self._fft_buf_l[buf_len : buf_len + n_frames] = 0.0
                if self._fft_buf_r is not None:
                    self._fft_buf_r[buf_len : buf_len + n_frames] = 0.0
                self._fft_buf_len = buf_len + n_frames
            else:
                self._fft_buf_l[buf_len:_FFT_BLOCK] = 0.0
                if self._fft_buf_r is not None:
                    self._fft_buf_r[buf_len:_FFT_BLOCK] = 0.0
                if np.any(self._fft_buf_l) or (self._fft_buf_r is not None and np.any(self._fft_buf_r)):
                    self._process_fft_block(self._fft_buf_l, self._fft_buf_r)
                rem_fft = (n_frames - need) % _FFT_BLOCK
                if rem_fft > 0:
                    self._fft_buf_l[:rem_fft] = 0.0
                    if self._fft_buf_r is not None:
                        self._fft_buf_r[:rem_fft] = 0.0
                self._fft_buf_len = rem_fft

    def feed_stereo(self, sub_l: np.ndarray, sub_r: np.ndarray) -> None:
        """Fast path for 2-channel float64 slices in [-1.0, 1.0]."""
        n = len(sub_l)
        if n <= 0:
            return
        ml = float(np.max(np.abs(sub_l)))
        mr = float(np.max(np.abs(sub_r)))
        if not (math.isfinite(ml) and math.isfinite(mr)):
            bp = float("nan") if (math.isnan(ml) or math.isnan(mr) or math.isnan(self.peak)) else float("inf")
            self.peak = bp
            self.true_peak = bp
            self.diff_sq = float("nan")
            self.n_frames += n
            return

        bp = ml if ml >= mr else mr
        if bp == 0.0:
            self.feed_zeros(n)
            return

        mono_blk = (sub_l is sub_r) or (ml == mr and np.array_equal(sub_l, sub_r))
        if math.isfinite(self.peak):
            if bp > self.peak:
                self.peak = bp
            if bp > self.true_peak:
                self.true_peak = bp
            if mono_blk and self._tp_mono_identical:
                tp = _tp_stream_channel(
                    sub_l, self._tp_hist[0], self._tp_buf, floor=self.true_peak, sig_max=ml
                )
                self._tp_hist[1, :] = self._tp_hist[0, :]
                if tp > self.true_peak:
                    self.true_peak = tp
            else:
                tp_l = _tp_stream_channel(
                    sub_l, self._tp_hist[0], self._tp_buf, floor=self.true_peak, sig_max=ml
                )
                if tp_l > self.true_peak:
                    self.true_peak = tp_l
                tp_r = _tp_stream_channel(
                    sub_r, self._tp_hist[1], self._tp_buf, floor=self.true_peak, sig_max=mr
                )
                if tp_r > self.true_peak:
                    self.true_peak = tp_r
                self._tp_mono_identical = bool(mono_blk and n >= _TP_HIST_LEN)
            self._tp_hist_nonzero = bool(
                np.any(self._tp_hist[0]) or (not self._tp_mono_identical and np.any(self._tp_hist[1]))
            )

        sq_l = sub_l * sub_l
        l2 = float(np.sum(sq_l))
        if mono_blk:
            sq_r = sq_l
            r2 = l2
            lr = l2
            s_l = float(np.sum(sub_l))
            self.sum_l += s_l
            self.sum_r += s_l
        else:
            sq_r = sub_r * sub_r
            r2 = float(np.sum(sq_r))
            lr = float(np.dot(sub_l, sub_r))
            self.sum_l += float(np.sum(sub_l))
            self.sum_r += float(np.sum(sub_r))
        self.sum_sq += l2 + r2
        self.sum_l2 += l2
        self.sum_r2 += r2
        self.sum_lr += lr
        self.n_frames += n

        if self.compute_diff:
            d0_l = float(sub_l[0]) - self._prev[0]
            dl = np.diff(sub_l)
            dl_sq = float(np.dot(dl, dl))
            if mono_blk and self._prev[0] == self._prev[1]:
                self.diff_sq += 2.0 * (d0_l * d0_l + dl_sq)
                last_v = float(sub_l[-1])
                self._prev[0] = last_v
                self._prev[1] = last_v
            else:
                d0_r = float(sub_r[0]) - self._prev[1]
                dr = np.diff(sub_r)
                self.diff_sq += d0_l * d0_l + dl_sq + d0_r * d0_r + float(np.dot(dr, dr))
                self._prev[0] = float(sub_l[-1])
                self._prev[1] = float(sub_r[-1])

        if not self.lufs and self._step > 0:
            self._feed_raw_steps((2.0 * sq_l) if mono_blk else (sq_l + sq_r))

        if self._use_step_lufs:
            k0 = self._k_filters[0]
            k1 = self._k_filters[1]
            if mono_blk and k0.count == k1.count and k0.acc == k1.acc and k0.state == k1.state:
                s0 = self._k_steps[0]
                s1 = self._k_steps[1]
                prev_len = len(s0)
                k0.feed(sub_l, s0)
                if len(s0) > prev_len:
                    s1.extend(s0[prev_len:])
                k1.state[0][0] = k0.state[0][0]
                k1.state[0][1] = k0.state[0][1]
                k1.state[1][0] = k0.state[1][0]
                k1.state[1][1] = k0.state[1][1]
                k1.acc = k0.acc
                k1.count = k0.count
            else:
                k0.feed(sub_l, self._k_steps[0])
                k1.feed(sub_r, self._k_steps[1])

        self._feed_fft(sub_l, sub_l if mono_blk else sub_r, is_zero=False)

    def feed_mono(self, sub_m: np.ndarray) -> None:
        """Fast path for 1-channel float64 slices in [-1.0, 1.0]."""
        n = len(sub_m)
        if n <= 0:
            return
        bp = float(np.max(np.abs(sub_m)))
        if not math.isfinite(bp):
            bp = float("nan") if (math.isnan(bp) or math.isnan(self.peak)) else float("inf")
            self.peak = bp
            self.true_peak = bp
            self.diff_sq = float("nan")
            self.n_frames += n
            return

        if bp == 0.0:
            self.feed_zeros(n)
            return

        if math.isfinite(self.peak):
            if bp > self.peak:
                self.peak = bp
            if bp > self.true_peak:
                self.true_peak = bp
            tp = _tp_stream_channel(
                sub_m, self._tp_hist[0], self._tp_buf, floor=self.true_peak, sig_max=bp
            )
            if tp > self.true_peak:
                self.true_peak = tp
            self._tp_hist_nonzero = bool(np.any(self._tp_hist[0]))

        sq_m = sub_m * sub_m
        m2 = float(np.sum(sq_m))
        self.sum_sq += m2
        self.sum_l += float(np.sum(sub_m))
        self.sum_l2 += m2
        self.n_frames += n

        if self.compute_diff:
            d0 = float(sub_m[0]) - self._prev[0]
            dm = np.diff(sub_m)
            self.diff_sq += d0 * d0 + float(np.dot(dm, dm))
            self._prev[0] = float(sub_m[-1])

        if not self.lufs and self._step > 0:
            self._feed_raw_steps(sq_m)

        if self._use_step_lufs:
            self._k_filters[0].feed(sub_m, self._k_steps[0])

        self._feed_fft(sub_m, None, is_zero=False)

    def feed_channels(self, ch_list: List[np.ndarray]) -> None:
        """Feeds a list of 1-D channel arrays of equal length."""
        if not ch_list:
            return
        if len(ch_list) == 1 and self.channels == 1:
            self.feed_mono(ch_list[0])
            return
        if len(ch_list) == 2 and self.channels == 2:
            self.feed_stereo(ch_list[0], ch_list[1])
            return
        n = len(ch_list[0])
        if n <= 0:
            return
        has_nan = any(bool(np.isnan(ch).any()) for ch in ch_list)
        has_inf = any(bool(np.isinf(ch).any()) for ch in ch_list)
        if has_nan:
            bp = float("nan")
        elif has_inf:
            bp = float("inf")
        else:
            bp = float(max(np.max(np.abs(ch)) for ch in ch_list))

        if not math.isfinite(bp):
            if math.isnan(bp) or math.isnan(self.peak):
                bp = float("nan")
            self.peak = bp
            self.true_peak = bp
            self.diff_sq = float("nan")
            self.n_frames += n
            return

        if bp == 0.0 and not self._use_step_lufs:
            self.feed_zeros(n)
            return

        if bp == 0.0:
            self._feed_tp_zeros(n)
        elif math.isfinite(self.peak):
            if bp > self.peak:
                self.peak = bp
            if bp > self.true_peak:
                self.true_peak = bp
            self._tp_mono_identical = False
            for c, ch in enumerate(ch_list[: self.channels]):
                tp = _tp_stream_channel(ch, self._tp_hist[c], self._tp_buf)
                if tp > self.true_peak:
                    self.true_peak = tp
            self._tp_hist_nonzero = bool(np.any(self._tp_hist))

        sq_total = np.zeros(n, dtype=np.float64)
        for c, ch in enumerate(ch_list):
            sq = ch * ch
            sq_total += sq
            c_sq = float(np.sum(sq))
            self.sum_sq += c_sq
            if c == 0:
                self.sum_l += float(np.sum(ch))
                self.sum_l2 += c_sq
            elif c == 1:
                self.sum_r += float(np.sum(ch))
                self.sum_r2 += c_sq
                self.sum_lr += float(np.dot(ch_list[0], ch))
            if self.compute_diff:
                d0 = float(ch[0]) - self._prev[c]
                diffs = np.diff(ch)
                self.diff_sq += d0 * d0 + float(np.dot(diffs, diffs))
                self._prev[c] = float(ch[-1])
            if self._use_step_lufs and c < len(self._k_filters):
                self._k_filters[c].feed(ch, self._k_steps[c])

        self.n_frames += n
        if not self.lufs and self._step > 0:
            self._feed_raw_steps(sq_total)

        self._feed_fft(
            ch_list[0],
            ch_list[1] if len(ch_list) >= 2 else None,
            is_zero=(bp == 0.0),
        )
        if len(ch_list) > 2 and self._extra_spec_acc is not None and bp > 0.0:
            hann = self._plan["hann"]
            n_fft = self._plan["n_fft"]
            for ch in ch_list[2:]:
                for s in range(0, n - _FFT_BLOCK + 1, _FFT_BLOCK):
                    blk = ch[s : s + _FFT_BLOCK]
                    if np.any(blk):
                        x = np.fft.rfft(blk * hann, n=n_fft)
                        self._extra_spec_acc += x.real * x.real + x.imag * x.imag

    def finalize(self) -> Dict[str, Any]:
        if self._fft_buf_len > 0:
            m = self._fft_buf_len
            self._fft_buf_len = 0
            self._process_fft_tail(
                self._fft_buf_l[:m],
                self._fft_buf_r[:m] if self._fft_buf_r is not None else None,
            )

        n = self.n_frames
        if n == 0 or self.fs <= 0:
            res = _TelemetryDict({
                "duration_seconds": 0.0,
                "peak": 0.0,
                "peak_db": _SILENCE_DB,
                "true_peak_db": _SILENCE_DB,
                "rms_db": _SILENCE_DB,
                "centroid_hz": 0.0,
                "crest_db": 0.0,
                "lufs": None,
                "spectrum_db": empty_spectrum_db(),
                "loudness_range_lu": 0.0,
                "climax_headroom_db": 0.0,
                "max_short_term_lufs": None,
                "stereo_correlation": 1.0,
                "stereo_correlation_low": 1.0,
                "stereo_correlation_high": 1.0,
                "lr_balance_db": 0.0,
            })
            res._loud_plateau_ratio = 0.0
            return res

        peak = self.peak
        tp_peak = max(peak, self.true_peak) if (math.isfinite(peak) and math.isfinite(self.true_peak)) else peak
        if math.isfinite(tp_peak) and self._tp_hist_nonzero:
            n_active_ch = 1 if (self.channels == 2 and self._tp_mono_identical) else self.channels
            for c in range(n_active_ch):
                hc = self._tp_hist[c].copy()
                if np.any(hc):
                    tp_tail = _tp_stream_channel(_TP_ZERO_FLUSH, hc, self._tp_buf, floor=tp_peak, sig_max=0.0)
                    if tp_tail > tp_peak:
                        tp_peak = tp_tail
        rms = math.sqrt(self.sum_sq / (n * self.channels)) if math.isfinite(self.sum_sq) else float("nan")
        if not math.isfinite(peak):
            peak_out = peak
            peak_db = float("nan") if math.isnan(peak) else float("inf")
            true_peak_db = peak_db
        else:
            peak_out = round(peak, 4)
            peak_db = round(_db(peak), 1) + 0.0
            true_peak_db = max(peak_db, round(_db(tp_peak), 1) + 0.0)
        if not math.isfinite(rms):
            rms_db = float("nan") if math.isnan(rms) else float("inf")
        else:
            rms_db = round(_db(rms), 1)

        centroid_hz, crest_db = (
            _timbre_stats(peak, rms, self.sum_sq, self.diff_sq, self.fs)
            if self.compute_diff
            else (0.0, 0.0)
        )

        lufs_val: Optional[float] = None
        max_st_lufs: Optional[float] = None
        active_st_lufs: List[float] = []
        active_st_powers: List[float] = []
        if self._use_step_lufs and math.isfinite(peak) and peak > 0.0:
            n_steps = min(len(ch) for ch in self._k_steps) if self._k_steps else 0
            if n_steps > 0:
                per_step_arr = np.zeros(n_steps, dtype=np.float64)
                for ch in self._k_steps:
                    per_step_arr += np.asarray(ch[:n_steps], dtype=np.float64)
                cs = np.empty(n_steps + 1, dtype=np.float64)
                cs[0] = 0.0
                np.cumsum(per_step_arr, out=cs[1:])
                if n >= self._block and n_steps >= 4:
                    powers = ((cs[4:] - cs[:-4]) * (1.0 / self._block)).tolist()
                    lufs_val = _gated_lufs(powers)
                st_block = 30 * self._step
                if n >= st_block and n_steps >= 30:
                    st_powers_arr = (cs[30:] - cs[:-30]) * (1.0 / st_block)
                    pos_mask = st_powers_arr > 0.0
                    if np.any(pos_mask):
                        pos_p = st_powers_arr[pos_mask]
                        vals = -0.691 + 10.0 * np.log10(pos_p)
                        act_mask = vals >= -70.0
                        if np.any(act_mask):
                            active_st_lufs = vals[act_mask].tolist()
                            active_st_powers = pos_p[act_mask].tolist()
                            max_st_lufs = round(float(np.max(vals[act_mask])), 1) + 0.0

        loudness_range_lu = 0.0
        climax_headroom_db = 0.0
        loud_plateau_ratio = 0.0
        if math.isfinite(rms) and rms > 1e-6 and self._step > 0:
            win_db: List[float] = []
            win_powers: List[float] = []
            has_st_lufs = False
            if self.lufs:
                if self._use_step_lufs and len(active_st_lufs) >= 2:
                    win_db = active_st_lufs
                    win_powers = active_st_powers
                    has_st_lufs = True
            else:
                n_raw = len(self._raw_steps)
                win_steps = 30 if n_raw >= 31 else 10
                if n_raw >= win_steps:
                    denom_w = float(win_steps * self._step * self.channels)
                    for i in range(0, n_raw - win_steps + 1):
                        ms = sum(self._raw_steps[i : i + win_steps]) / denom_w
                        if ms > 1e-12:
                            db_val = 10.0 * math.log10(ms)
                            if db_val >= -70.0:
                                win_db.append(db_val)
                                win_powers.append(ms)
                if len(win_db) < 2 and win_steps == 30 and n_raw >= 10:
                    win_db.clear()
                    win_powers.clear()
                    denom_1s = float(10 * self._step * self.channels)
                    for i in range(0, n_raw - 9):
                        ms = sum(self._raw_steps[i : i + 10]) / denom_1s
                        if ms > 1e-12:
                            db_val = 10.0 * math.log10(ms)
                            if db_val >= -70.0:
                                win_db.append(db_val)
                                win_powers.append(ms)
            if len(win_db) >= 2 and win_powers:
                mean_pow = sum(win_powers) / len(win_powers)
                if mean_pow > 0.0:
                    offset = -0.691 if has_st_lufs else 0.0
                    rel_gate = offset + 10.0 * math.log10(mean_pow) - 20.0
                    gated_win = [v for v in win_db if v >= rel_gate]
                else:
                    gated_win = win_db
                if len(gated_win) >= 2:
                    p95 = float(np.percentile(gated_win, 95))
                    p10 = float(np.percentile(gated_win, 10))
                    loudness_range_lu = round(max(0.0, p95 - p10), 1) + 0.0
                    st_max = float(max(gated_win))
                    st_med = float(np.median(gated_win))
                    climax_headroom_db = round(max(0.0, st_max - st_med), 1) + 0.0
                    if n >= int(5.0 * self.fs):
                        near_max = sum(1 for v in gated_win if v >= st_max - 1.0)
                        loud_plateau_ratio = round(near_max / len(gated_win), 3)

        weights = self._plan["weights"]
        pl_w = self._pl_acc * weights
        pr_w = self._pr_acc * weights
        spec_w = pl_w + pr_w
        if self._extra_spec_acc is not None:
            spec_w = spec_w + self._extra_spec_acc * weights
        total_fft_energy = float(np.sum(spec_w))

        if not (math.isfinite(rms) and rms > 1e-6 and math.isfinite(total_fft_energy) and total_fft_energy > 1e-12):
            spectrum_db = empty_spectrum_db()
        else:
            spectrum_db = {}
            for name, sl in self._plan["band_slices"]:
                band_e = float(np.sum(spec_w[sl]))
                if band_e > 0.0:
                    rel_db = 10.0 * math.log10(band_e / total_fft_energy)
                    spectrum_db[name] = (round(max(_SILENCE_DB, rel_db), 1) + 0.0) if rel_db > _SILENCE_DB else _SILENCE_DB
                else:
                    spectrum_db[name] = _SILENCE_DB

        if self.channels < 2 or not (math.isfinite(rms) and rms > 1e-6):
            corr_overall = 1.0
            corr_low = 1.0
            corr_high = 1.0
            lr_balance_db = 0.0
        else:
            lr_balance_db = (
                _lr_balance_db(self.sum_l2, self.sum_r2, floor=1e-12 * n)
                if math.isfinite(peak)
                else 0.0
            )
            corr_overall, corr_low, corr_high = _compute_stereo_correlation(
                n,
                self.sum_l,
                self.sum_r,
                self.sum_l2,
                self.sum_r2,
                self.sum_lr,
                pl_w,
                pr_w,
                self._plr_acc * weights,
                self._plan,
                total_fft_energy,
            )

        res = _TelemetryDict({
            "duration_seconds": round(n / self.fs, 3),
            "peak": peak_out,
            "peak_db": peak_db,
            "true_peak_db": true_peak_db,
            "rms_db": rms_db,
            "centroid_hz": centroid_hz,
            "crest_db": crest_db,
            "lufs": lufs_val,
            "spectrum_db": spectrum_db,
            "loudness_range_lu": loudness_range_lu,
            "climax_headroom_db": climax_headroom_db,
            "max_short_term_lufs": max_st_lufs,
            "stereo_correlation": corr_overall,
            "stereo_correlation_low": corr_low,
            "stereo_correlation_high": corr_high,
            "lr_balance_db": lr_balance_db,
        })
        res._loud_plateau_ratio = loud_plateau_ratio
        return res


def _compute_stereo_correlation(
    n: int,
    sum_l: float,
    sum_r: float,
    sum_l2: float,
    sum_r2: float,
    sum_lr: float,
    pl_w: np.ndarray,
    pr_w: np.ndarray,
    plr_w: np.ndarray,
    plan: Dict[str, Any],
    total_fft_energy: float,
) -> Tuple[float, float, float]:
    """Computes `(stereo_correlation, stereo_correlation_low, stereo_correlation_high)` (`overall`, `<200 Hz`, `>=200 Hz`)."""
    var_l = max(0.0, sum_l2 - (sum_l * sum_l) / n)
    var_r = max(0.0, sum_r2 - (sum_r * sum_r) / n)
    cov_lr = sum_lr - (sum_l * sum_r) / n
    min_var = max(1e-12 * n, 1e-7 * (var_l + var_r))
    if var_l <= min_var and var_r <= min_var:
        corr_overall = 1.0
    elif var_l <= min_var or var_r <= min_var:
        corr_overall = 0.0
    else:
        c = cov_lr / math.sqrt(var_l * var_r)
        corr_overall = round(max(-1.0, min(1.0, c)), 3) + 0.0

    band_energy_floor = max(1e-12 * n, 1e-5 * total_fft_energy)

    low_sl = plan["low_slice"]
    l2_low = float(np.sum(pl_w[low_sl]))
    r2_low = float(np.sum(pr_w[low_sl]))
    tot_low = l2_low + r2_low
    if tot_low <= band_energy_floor:
        corr_low = 1.0
    elif l2_low <= 1e-7 * tot_low or r2_low <= 1e-7 * tot_low:
        corr_low = 0.0
    else:
        lr_low = float(np.sum(plr_w[low_sl]))
        c_low = lr_low / math.sqrt(l2_low * r2_low)
        corr_low = round(max(-1.0, min(1.0, c_low)), 3) + 0.0

    high_sl = plan["high_slice"]
    l2_high = float(np.sum(pl_w[high_sl]))
    r2_high = float(np.sum(pr_w[high_sl]))
    tot_high = l2_high + r2_high
    if tot_high <= band_energy_floor:
        corr_high = 1.0
    elif l2_high <= 1e-7 * tot_high or r2_high <= 1e-7 * tot_high:
        corr_high = 0.0
    else:
        lr_high = float(np.sum(plr_w[high_sl]))
        c_high = lr_high / math.sqrt(l2_high * r2_high)
        corr_high = round(max(-1.0, min(1.0, c_high)), 3) + 0.0

    return corr_overall, corr_low, corr_high


class _StereoCorrelationAccumulator:
    """Lightweight streaming accumulator for pre-downmix stereo correlation (overall, low, high)."""

    def __init__(self, fs: int):
        self.fs = int(fs)
        self.n_frames = 0
        self.peak = 0.0
        self.sum_l = 0.0
        self.sum_r = 0.0
        self.sum_l2 = 0.0
        self.sum_r2 = 0.0
        self.sum_lr = 0.0
        self._plan = _get_fft_plan(self.fs, _FFT_BLOCK)
        n_bins = self._plan["n_bins"]
        self._pl_acc = np.zeros(n_bins, dtype=np.float64)
        self._pr_acc = np.zeros(n_bins, dtype=np.float64)
        self._plr_acc = np.zeros(n_bins, dtype=np.float64)
        self._fft_buf_l = np.zeros(_FFT_BLOCK, dtype=np.float64)
        self._fft_buf_r = np.zeros(_FFT_BLOCK, dtype=np.float64)
        self._fft_buf_len = 0

    def _process_fft_block(self, blk_l: np.ndarray, blk_r: np.ndarray) -> None:
        hann = self._plan["hann"]
        xl = np.fft.rfft(blk_l * hann)
        pl = xl.real * xl.real + xl.imag * xl.imag
        self._pl_acc += pl
        if blk_r is blk_l or np.array_equal(blk_l, blk_r):
            self._pr_acc += pl
            self._plr_acc += pl
        else:
            xr = np.fft.rfft(blk_r * hann)
            pr = xr.real * xr.real + xr.imag * xr.imag
            self._pr_acc += pr
            self._plr_acc += xl.real * xr.real + xl.imag * xr.imag

    def _process_fft_tail(self, tail_l: np.ndarray, tail_r: np.ndarray) -> None:
        m = len(tail_l)
        if m == 0 or not (np.any(tail_l) or np.any(tail_r)):
            return
        n_fft = self._plan["n_fft"]
        if m >= 8:
            w = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(m, dtype=np.float64) / m)
            w_ms = float(np.mean(w * w))
            if w_ms > 1e-12:
                w = w * math.sqrt(1.0 / w_ms)
            win_l = tail_l * w
        else:
            w = None
            win_l = tail_l
        xl = np.fft.rfft(win_l, n=n_fft)
        pl = xl.real * xl.real + xl.imag * xl.imag
        self._pl_acc += pl
        if tail_r is tail_l or np.array_equal(tail_l, tail_r):
            self._pr_acc += pl
            self._plr_acc += pl
        else:
            win_r = tail_r * w if w is not None else tail_r
            xr = np.fft.rfft(win_r, n=n_fft)
            pr = xr.real * xr.real + xr.imag * xr.imag
            self._pr_acc += pr
            self._plr_acc += xl.real * xr.real + xl.imag * xr.imag

    def feed_zeros(self, n_frames: int) -> None:
        if n_frames <= 0:
            return
        self.n_frames += n_frames
        buf_len = self._fft_buf_len
        if buf_len == 0:
            rem_fft = n_frames % _FFT_BLOCK
            if rem_fft > 0:
                self._fft_buf_l[:rem_fft] = 0.0
                self._fft_buf_r[:rem_fft] = 0.0
                self._fft_buf_len = rem_fft
        else:
            need = _FFT_BLOCK - buf_len
            if n_frames < need:
                self._fft_buf_l[buf_len : buf_len + n_frames] = 0.0
                self._fft_buf_r[buf_len : buf_len + n_frames] = 0.0
                self._fft_buf_len = buf_len + n_frames
            else:
                self._fft_buf_l[buf_len:_FFT_BLOCK] = 0.0
                self._fft_buf_r[buf_len:_FFT_BLOCK] = 0.0
                if np.any(self._fft_buf_l) or np.any(self._fft_buf_r):
                    self._process_fft_block(self._fft_buf_l, self._fft_buf_r)
                rem_fft = (n_frames - need) % _FFT_BLOCK
                if rem_fft > 0:
                    self._fft_buf_l[:rem_fft] = 0.0
                    self._fft_buf_r[:rem_fft] = 0.0
                self._fft_buf_len = rem_fft

    def feed_stereo(self, sub_l: np.ndarray, sub_r: np.ndarray) -> None:
        n = len(sub_l)
        if n <= 0:
            return
        ml = float(np.max(np.abs(sub_l)))
        mr = float(np.max(np.abs(sub_r)))
        if not (math.isfinite(ml) and math.isfinite(mr)):
            bp = float("nan") if (math.isnan(ml) or math.isnan(mr) or math.isnan(self.peak)) else float("inf")
            self.peak = bp
            self.n_frames += n
            return
        bp = ml if ml >= mr else mr
        if bp == 0.0:
            self.feed_zeros(n)
            return
        if bp > 100.0:
            if math.isfinite(self.peak) and bp > self.peak:
                self.peak = bp
            self.n_frames += n
            return
        if math.isfinite(self.peak) and bp > self.peak:
            self.peak = bp
        mono_blk = (sub_l is sub_r) or (ml == mr and np.array_equal(sub_l, sub_r))
        l2 = float(np.dot(sub_l, sub_l))
        if mono_blk:
            r2 = l2
            lr = l2
            s_l = float(np.sum(sub_l))
            self.sum_l += s_l
            self.sum_r += s_l
        else:
            r2 = float(np.dot(sub_r, sub_r))
            lr = float(np.dot(sub_l, sub_r))
            self.sum_l += float(np.sum(sub_l))
            self.sum_r += float(np.sum(sub_r))
        self.sum_l2 += l2
        self.sum_r2 += r2
        self.sum_lr += lr
        self.n_frames += n

        eff_r = sub_l if mono_blk else sub_r
        buf_len = self._fft_buf_len
        if buf_len == 0 and n == _FFT_BLOCK:
            self._process_fft_block(sub_l, eff_r)
            return
        pos = 0
        if buf_len > 0:
            need = _FFT_BLOCK - buf_len
            if n < need:
                self._fft_buf_l[buf_len : buf_len + n] = sub_l
                self._fft_buf_r[buf_len : buf_len + n] = eff_r
                self._fft_buf_len = buf_len + n
                return
            self._fft_buf_l[buf_len:_FFT_BLOCK] = sub_l[:need]
            self._fft_buf_r[buf_len:_FFT_BLOCK] = eff_r[:need]
            if np.any(self._fft_buf_l) or np.any(self._fft_buf_r):
                self._process_fft_block(self._fft_buf_l, self._fft_buf_r)
            pos = need
            buf_len = 0
        rem = n - pos
        n_blocks = rem // _FFT_BLOCK
        if n_blocks > 0:
            for b in range(n_blocks):
                s = pos + b * _FFT_BLOCK
                e = s + _FFT_BLOCK
                bl = sub_l[s:e]
                br = eff_r[s:e]
                if np.any(bl) or np.any(br):
                    self._process_fft_block(bl, br)
            pos += n_blocks * _FFT_BLOCK
        tail = n - pos
        if tail > 0:
            self._fft_buf_l[:tail] = sub_l[pos:]
            self._fft_buf_r[:tail] = eff_r[pos:]
            buf_len = tail
        self._fft_buf_len = buf_len

    def finalize(self) -> Tuple[float, float, float]:
        if self._fft_buf_len > 0:
            m = self._fft_buf_len
            self._fft_buf_len = 0
            self._process_fft_tail(self._fft_buf_l[:m], self._fft_buf_r[:m])
        n = self.n_frames
        if n == 0 or self.fs <= 0 or not math.isfinite(self.peak) or self.peak > 100.0:
            return 1.0, 1.0, 1.0
        rms = math.sqrt((self.sum_l2 + self.sum_r2) / (2.0 * n))
        if not (math.isfinite(rms) and rms > 1e-6):
            return 1.0, 1.0, 1.0
        weights = self._plan["weights"]
        pl_w = self._pl_acc * weights
        pr_w = self._pr_acc * weights
        plr_w = self._plr_acc * weights
        total_fft_energy = float(np.sum(pl_w + pr_w))
        return _compute_stereo_correlation(
            n,
            self.sum_l,
            self.sum_r,
            self.sum_l2,
            self.sum_r2,
            self.sum_lr,
            pl_w,
            pr_w,
            plr_w,
            self._plan,
            total_fft_energy,
        )


def analyze_audio(channels: Any, fs: int, lufs: bool = True) -> Dict[str, Any]:
    """Statistics for float audio channels in [-1.0, 1.0]: levels, LUFS, 6-band spectrum, dynamics, correlation, and L/R balance."""
    if isinstance(channels, np.ndarray):
        if channels.ndim == 0 or channels.size == 0:
            ch_list: List[np.ndarray] = [np.zeros(0, dtype=np.float64)]
        elif channels.ndim == 1:
            ch_list = [np.asarray(channels, dtype=np.float64)]
        else:
            if channels.shape[0] <= 8 and (channels.shape[1] > 8 or channels.shape[0] <= channels.shape[1]):
                ch_list = [np.asarray(channels[c], dtype=np.float64) for c in range(channels.shape[0])]
            else:
                ch_list = [np.asarray(channels[:, c], dtype=np.float64) for c in range(channels.shape[1])]
    else:
        seq = list(channels) if channels is not None else []
        if not seq:
            ch_list = [np.zeros(0, dtype=np.float64)]
        elif isinstance(seq[0], (int, float, np.number)):
            ch_list = [np.asarray(seq, dtype=np.float64)]
        else:
            ch_list = [np.asarray(c, dtype=np.float64) for c in seq]

    n_ch = max(1, len(ch_list))
    n = min((len(c) for c in ch_list), default=0)
    acc = _AudioTelemetryAccumulator(fs, channels=n_ch, lufs=lufs, compute_diff=True)
    if n == 0:
        return acc.finalize()

    step = int(0.1 * fs) if fs > 0 else 0
    chunk = max(10 * step, 32768) if step > 0 else min(65536, n)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        acc.feed_channels([c[start:end] for c in ch_list])
    res = acc.finalize()
    if lufs and not acc._use_step_lufs and n > 0:
        res["lufs"] = integrated_lufs([c[:n] for c in ch_list], fs)
    return res


def analyze_pcm(pcm: Any, channels: int, fs: int, lufs: bool = True) -> Dict[str, Any]:
    """Statistics for interleaved int16 samples."""
    arr = np.asarray(pcm, dtype=np.int16)
    n_ch = max(1, int(channels))
    n = len(arr) // n_ch
    if n == 0:
        return _AudioTelemetryAccumulator(fs, channels=n_ch, lufs=lufs).finalize()
    arr_f = arr[: n * n_ch].astype(np.float64) * (1.0 / 32768.0)
    ch_list = [arr_f[c::n_ch] for c in range(n_ch)]
    return analyze_audio(ch_list, fs, lufs=lufs)


class WavStreamReader:
    """Bounded-memory RIFF/RIFX WAVE reader supporting `pcm16`, `pcm24`, `pcm32`, `float32`, `float64`.

    Also accepts `WAVE_FORMAT_EXTENSIBLE` (`0xFFFE`) with subformat tags `1` (PCM) and `3` (IEEE float),
    skipping metadata chunks (`fact`, `LIST`, `JUNK`, `bext`, `smpl`, etc.).
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self._fp = open(path, "rb")
        try:
            self._parse_header()
        except Exception:
            self._fp.close()
            raise

    def _parse_header(self) -> None:
        fp = self._fp
        fp.seek(0, os.SEEK_END)
        file_size = fp.tell()
        fp.seek(0, os.SEEK_SET)
        hdr = fp.read(12)
        if len(hdr) < 12 or hdr[:4] not in (b"RIFF", b"RIFX") or hdr[8:12] != b"WAVE":
            raise ValueError(f"{self.path}: not a valid RIFF/RIFX WAVE file")
        endian = "<" if hdr[:4] == b"RIFF" else ">"
        self.endian = endian

        fmt_raw: Optional[bytes] = None
        data_offset: Optional[int] = None
        data_bytes = 0
        fact_samples: Optional[int] = None

        while True:
            chdr = fp.read(8)
            if len(chdr) < 8:
                break
            cid = chdr[:4]
            csize = struct.unpack(f"{endian}I", chdr[4:8])[0]
            cpos = fp.tell()
            avail = max(0, file_size - cpos)
            if cid == b"fmt ":
                fmt_raw = fp.read(min(csize, avail))
            elif cid == b"fact" and csize >= 4 and avail >= 4:
                fact_samples = struct.unpack(f"{endian}I", fp.read(4))[0]
            elif cid == b"data":
                data_offset = cpos
                data_bytes = min(csize, avail)
            next_pos = cpos + csize + (csize & 1)
            if next_pos <= cpos or next_pos > file_size:
                break
            fp.seek(next_pos, os.SEEK_SET)

        if fmt_raw is None or len(fmt_raw) < 16:
            raise ValueError(f"{self.path}: missing or truncated WAVE fmt chunk")
        if data_offset is None:
            raise ValueError(f"{self.path}: missing WAVE data chunk")

        tag, channels, sample_rate, _byte_rate, _block_align, bits_per_sample = struct.unpack(
            f"{endian}HHIIHH", fmt_raw[:16]
        )
        if channels < 1:
            raise ValueError(f"{self.path}: invalid WAV channel count {channels}")
        if sample_rate < 1:
            raise ValueError(f"{self.path}: invalid WAV sample rate {sample_rate}")

        eff_tag = tag
        if tag == 0xFFFE:
            if len(fmt_raw) < 40:
                raise ValueError(f"{self.path}: truncated WAVE_FORMAT_EXTENSIBLE fmt chunk")
            eff_tag = struct.unpack(f"{endian}H", fmt_raw[24:26])[0]

        if eff_tag == 1:
            if bits_per_sample == 16:
                audio_format, bps = "pcm16", 2
            elif bits_per_sample == 24:
                audio_format, bps = "pcm24", 3
            elif bits_per_sample == 32:
                audio_format, bps = "pcm32", 4
            else:
                raise ValueError(
                    f"{self.path}: unsupported PCM bit depth {bits_per_sample}-bit "
                    "(expected 16, 24, or 32-bit PCM, or 32/64-bit IEEE float)"
                )
        elif eff_tag == 3:
            if bits_per_sample == 32:
                audio_format, bps = "float32", 4
            elif bits_per_sample == 64:
                audio_format, bps = "float64", 8
            else:
                raise ValueError(
                    f"{self.path}: unsupported IEEE float bit depth {bits_per_sample}-bit (expected 32 or 64)"
                )
        else:
            raise ValueError(f"{self.path}: unsupported WAV format tag 0x{tag:04x}")

        self.format_tag = int(tag)
        self.effective_tag = int(eff_tag)
        self.channels = int(channels)
        self.sample_rate = int(sample_rate)
        self.bits_per_sample = int(bits_per_sample)
        self.bytes_per_sample = int(bps)
        self.audio_format = audio_format
        self.fact_samples = fact_samples
        self._frame_bytes = bps * int(channels)
        self.n_frames = int(data_bytes // self._frame_bytes)
        self.data_offset = int(data_offset)
        self.data_bytes = int(self.n_frames * self._frame_bytes)
        self._frames_read = 0
        fp.seek(self.data_offset, os.SEEK_SET)

    def close(self) -> None:
        if getattr(self, "_fp", None) is not None and not self._fp.closed:
            self._fp.close()

    def __enter__(self) -> "WavStreamReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def read_float_chunk(
        self, max_frames: int, *, symmetric_pcm_scale: bool = False
    ) -> Optional[List[np.ndarray]]:
        """Reads up to `max_frames` frames and returns one float64 array per channel (or `None` at EOF)."""
        rem = self.n_frames - self._frames_read
        if rem <= 0:
            return None
        to_read = min(max(1, int(max_frames)), rem)
        raw = self._fp.read(to_read * self._frame_bytes)
        got_frames = len(raw) // self._frame_bytes
        if got_frames <= 0:
            self._frames_read = self.n_frames
            return None
        raw = raw[: got_frames * self._frame_bytes]
        self._frames_read += got_frames

        ch = self.channels
        n_samples = got_frames * ch
        fmt = self.audio_format
        endian = self.endian

        if fmt == "pcm16":
            scale = (1.0 / 32767.0) if symmetric_pcm_scale else (1.0 / 32768.0)
            arr_f = np.frombuffer(raw, dtype=f"{endian}i2").astype(np.float64) * scale
            if symmetric_pcm_scale:
                np.clip(arr_f, -1.0, 1.0, out=arr_f)
        elif fmt == "pcm24":
            scale = (1.0 / 8388607.0) if symmetric_pcm_scale else (1.0 / 8388608.0)
            u8 = np.frombuffer(raw, dtype=np.uint8).reshape(n_samples, 3)
            padded = np.zeros((n_samples, 4), dtype=np.uint8)
            if endian == "<":
                padded[:, 1:4] = u8
                i24 = padded.view("<i4").reshape(-1) >> np.int32(8)
            else:
                padded[:, 0:3] = u8
                i24 = padded.view(">i4").reshape(-1) >> np.int32(8)
            arr_f = i24.astype(np.float64) * scale
            if symmetric_pcm_scale:
                np.clip(arr_f, -1.0, 1.0, out=arr_f)
        elif fmt == "pcm32":
            scale = (1.0 / 2147483647.0) if symmetric_pcm_scale else (1.0 / 2147483648.0)
            arr_f = np.frombuffer(raw, dtype=f"{endian}i4").astype(np.float64) * scale
            if symmetric_pcm_scale:
                np.clip(arr_f, -1.0, 1.0, out=arr_f)
        elif fmt == "float32":
            arr_f = np.frombuffer(raw, dtype=f"{endian}f4").astype(np.float64)
            if not np.isfinite(arr_f).all():
                np.nan_to_num(arr_f, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        else:  # float64
            arr_f = np.frombuffer(raw, dtype=f"{endian}f8").astype(np.float64, copy=True)
            if not np.isfinite(arr_f).all():
                np.nan_to_num(arr_f, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        return [arr_f[c::ch] for c in range(ch)]

    def read_all_channels(self, *, symmetric_pcm_scale: bool = False) -> List[np.ndarray]:
        """Reads all remaining frames and returns one float64 array per channel."""
        rem = self.n_frames - self._frames_read
        if rem <= 0:
            return [np.zeros(0, dtype=np.float64) for _ in range(self.channels)]
        chunks: List[List[np.ndarray]] = []
        step = max(65536, int(self.sample_rate))
        while True:
            part = self.read_float_chunk(step, symmetric_pcm_scale=symmetric_pcm_scale)
            if part is None:
                break
            chunks.append(part)
        if not chunks:
            return [np.zeros(0, dtype=np.float64) for _ in range(self.channels)]
        if len(chunks) == 1:
            return chunks[0]
        return [np.concatenate([part[c] for part in chunks]) for c in range(self.channels)]


def read_wav_info(path: str) -> Dict[str, Any]:
    """Reads RIFF/WAVE header metadata without decoding audio samples."""
    with WavStreamReader(path) as reader:
        return {
            "format_tag": reader.format_tag,
            "effective_tag": reader.effective_tag,
            "audio_format": reader.audio_format,
            "channels": reader.channels,
            "sample_rate": reader.sample_rate,
            "bits_per_sample": reader.bits_per_sample,
            "bytes_per_sample": reader.bytes_per_sample,
            "n_frames": reader.n_frames,
            "duration": reader.n_frames / float(reader.sample_rate),
            "fact_samples": reader.fact_samples,
        }


def analyze_wav(path: str, lufs: bool = True) -> Dict[str, Any]:
    """Statistics for a PCM or IEEE-float WAV file (`pcm16`, `pcm24`, `pcm32`, `float32`, `float64`).

    Reads the file in multi-second chunks, so memory stays bounded.
    Float samples above 1.0 are not clipped, reporting truthful > 0 dBFS peaks.
    """
    with WavStreamReader(path) as reader:
        channels, fs = reader.channels, reader.sample_rate
        step, block = int(0.1 * fs), int(0.4 * fs)
        if block != 4 * step or step <= 0:  # odd sample rates: fall back to the whole-file path
            return analyze_audio(reader.read_all_channels(), fs, lufs=lufs)

        acc = _AudioTelemetryAccumulator(fs, channels=channels, lufs=lufs, compute_diff=True)
        chunk = max(10 * step, 32768)
        while True:
            ch_chunk = reader.read_float_chunk(chunk)
            if ch_chunk is None:
                break
            if len(ch_chunk[0]) > 0:
                acc.feed_channels(ch_chunk)

    return acc.finalize()


def extract_mix_health_context(
    notes: Sequence[Any],
    samples: Sequence[Any],
    fx_nodes: Any = None,
    clock: Optional[Any] = None,
) -> Dict[str, Any]:
    """Extracts voice polyphony and script lever flags (`has_eq`, `has_cutoff`) from scheduled events."""
    def _audible(e: Any) -> bool:
        if float(getattr(e, "amp", 1.0)) <= 0.0:
            return False
        amp_env = getattr(e, "amp_env", None)
        if amp_env is not None and not any(float(v) > 0.0 for _, v in amp_env):
            return False
        return True

    aud_notes = [e for e in (notes or ()) if _audible(e)]
    aud_samples = [e for e in (samples or ()) if _audible(e)]
    nodes_iter = list(fx_nodes.values()) if isinstance(fx_nodes, dict) else list(fx_nodes or ())
    fx_names = sorted({str(getattr(n, "name", "")) for n in nodes_iter if getattr(n, "name", None)})
    fx_raw = sorted(
        {
            _strip_colon(str(getattr(n, "raw_name", None) or getattr(n, "name", ""))).lower()
            for n in nodes_iter
            if getattr(n, "raw_name", None) or getattr(n, "name", None)
        }
    )

    has_eq = "eq" in fx_names
    has_cutoff = any(
        getattr(e, "cutoff", None) is not None
        or getattr(e, "cutoff_env", None) is not None
        or getattr(e, "cutoff_peak", None) is not None
        for e in aud_notes + aud_samples
    ) or any(
        getattr(n, "name", "") in ("lpf", "rlpf", "bpf")
        or (getattr(n, "params", None) or {}).get("cutoff") is not None
        for n in nodes_iter
    )
    has_pan = (
        "pan" in fx_names
        or any(
            abs(float(getattr(e, "pan", 0.0) or 0.0)) > 1e-6
            or getattr(e, "pan_env", None) is not None
            for e in aud_notes + aud_samples
        )
    )
    has_dsaw = any(
        _strip_colon(str(getattr(e, "synth", "") or "")).lower() == "dsaw"
        for e in aud_notes
    )
    send_buses = set()
    for e in list(notes or ()) + list(samples or ()):
        sb = getattr(e, "send_bus", None)
        if sb:
            send_buses.add(str(sb))
        elif (
            getattr(e, "insert_bus", None) is None
            and getattr(e, "bus", None)
            and getattr(e, "send", None) is not None
        ):
            send_buses.add(str(getattr(e, "bus")))
    for n in nodes_iter:
        n_bus = getattr(n, "bus", None) or (getattr(n, "params", None) or {}).get("bus")
        if not n_bus:
            continue
        if getattr(n, "is_send_bus", False):
            send_buses.add(str(n_bus))
            continue
        n_name = _strip_colon(str(getattr(n, "name", "") or "")).lower()
        n_mix = (getattr(n, "params", None) or {}).get("mix")
        if (
            n_name in ("reverb", "gverb", "convolve", "convolution", "ir")
            and isinstance(n_mix, (int, float))
            and float(n_mix) >= 0.99
        ):
            send_buses.add(str(n_bus))

    intervals: List[Tuple[float, int]] = []
    gate_intervals: List[Tuple[float, int]] = []
    for e in aud_notes + aud_samples:
        e_start = float(getattr(e, "start_time", 0.0) or 0.0)
        e_end = float(getattr(e, "end_time", e_start) or e_start)
        dur = e_end - e_start
        if dur > 1e-6:
            eps = min(1e-6, 0.25 * dur)
            intervals.append((e_start, 1))
            intervals.append((e_end - eps, -1))
        clk = getattr(e, "_clock", None) or clock
        ob = getattr(e, "_onset_beat", None)
        nom_start = (
            float(clk.beat_to_seconds(float(ob)))
            if (clk is not None and ob is not None and hasattr(clk, "beat_to_seconds"))
            else e_start
        )
        if hasattr(e, "sample_path"):
            if getattr(e, "release", None) is not None:
                rel_sec = max(0.0, float(e.release))
                if getattr(e, "sustain", None) is not None:
                    pre_rel = max(
                        0.0,
                        float(getattr(e, "attack", 0.0) or 0.0)
                        + float(getattr(e, "decay", 0.0) or 0.0)
                        + float(e.sustain),
                    )
                else:
                    pre_rel = max(0.0, dur - rel_sec)
            else:
                pre_rel = max(0.0, dur)
        else:
            pre_rel = max(
                0.0,
                float(getattr(e, "attack", 0.0) or 0.0)
                + float(getattr(e, "decay", 0.0) or 0.0)
                + float(getattr(e, "sustain", 0.0) or 0.0),
            )
        nom_end = nom_start + max(0.0, dur)
        e_gate_end = min(nom_end, nom_start + (pre_rel if pre_rel > 1e-6 else 1e-3))
        gdur = e_gate_end - nom_start
        if gdur > 1e-6:
            geps = min(1e-6, 0.25 * gdur)
            gate_intervals.append((nom_start, 1))
            gate_intervals.append((e_gate_end - geps, -1))

    max_poly = 0
    if intervals:
        intervals.sort(key=lambda item: (item[0], item[1]))
        cur = 0
        for _, delta in intervals:
            cur += delta
            if cur > max_poly:
                max_poly = cur

    max_gate_poly = 0
    if gate_intervals:
        gate_intervals.sort(key=lambda item: (item[0], item[1]))
        cur_gate = 0
        for _, delta in gate_intervals:
            cur_gate += delta
            if cur_gate > max_gate_poly:
                max_gate_poly = cur_gate

    return {
        "notes": len(aud_notes),
        "samples": len(aud_samples),
        "synths": sorted(
            {
                str(getattr(e, "requested_synth", None) or getattr(e, "synth", ""))
                for e in aud_notes
                if getattr(e, "requested_synth", None) or getattr(e, "synth", None)
            }
        ),
        "sample_files": sorted(
            {os.path.basename(str(getattr(e, "sample_path", ""))) for e in aud_samples if getattr(e, "sample_path", None)}
        ),
        "fx": fx_names,
        "fx_raw": fx_raw,
        "has_eq": has_eq,
        "has_cutoff": has_cutoff,
        "has_pan": has_pan,
        "has_dsaw": has_dsaw,
        "send_buses": sorted(send_buses),
        "max_polyphony": max_poly,
        "max_gate_polyphony": max_gate_poly,
    }


def _is_single_voice_track(track_stats: Dict[str, Any]) -> bool:
    """Returns True when `track_stats` represents a single-voice / monophonic track."""
    voices = track_stats.get("voices")
    if isinstance(voices, (int, float)) and int(voices) <= 1:
        return True
    if "notes" in track_stats or "samples" in track_stats:
        n_notes = int(track_stats.get("notes") or 0)
        n_samples = int(track_stats.get("samples") or 0)
        if n_notes + n_samples <= 1:
            return True
        if n_notes == 0:
            s_files = track_stats.get("sample_files")
            if isinstance(s_files, (list, tuple, set)) and len(s_files) <= 1:
                return True
    if "max_polyphony" in track_stats and int(track_stats.get("max_polyphony") or 0) <= 1:
        return True
    if "max_gate_polyphony" in track_stats and int(track_stats.get("max_gate_polyphony") or 0) <= 1:
        return True
    secs = track_stats.get("sections")
    if isinstance(secs, (list, tuple)) and secs:
        if all(isinstance(s, dict) and int(s.get("max_polyphony", 2) or 0) <= 1 for s in secs):
            return True
        if all(isinstance(s, dict) and int(s.get("max_gate_polyphony", 2) or 0) <= 1 for s in secs):
            return True
    return False


def check_mix_health_advisories(
    track_stats: Dict[str, Any],
    stems: Optional[List[Dict[str, Any]]] = None,
    context: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Returns mix-health warning messages for an analyzed track and its stems.

    Evaluates three mix-health conditions on non-silent audio:
    - Boxy / muffled mix profile: on a multi-voice track, `low_mid_250_800` (> -30 dB rel RMS)
      exceeds `presence_800_4000` by > 10 dB while `brilliance_4k_10k` is below -45 dB rel RMS.
    - Loud plateau: `climax_headroom_db < 3.0` on a piece with `timeline_seconds > 60.0`
      (or `duration_seconds > 60.0` when `timeline_seconds` is absent),
      or more than 40% of active short-term windows within 1.0 dB of `max_short_term_lufs`.
    - Phase cancellation risk: any non-silent stereo bus/stem (or master mix if no stem
      already triggered) has `stereo_correlation < -0.2`.
    """
    advisories: List[str] = []
    if not isinstance(track_stats, dict):
        return advisories

    pre = track_stats.get("pre_limiter_peak")
    if track_stats.get("overflow_info") is not None or (
        pre is not None and (not isinstance(pre, (int, float)) or not math.isfinite(pre) or float(pre) > 100.0)
    ):
        return advisories

    peak = track_stats.get("peak")
    peak_db = track_stats.get("peak_db")
    rms_db = track_stats.get("rms_db")
    spec = track_stats.get("spectrum_db")
    spec_has_signal = isinstance(spec, dict) and any(
        isinstance(v, (int, float)) and math.isfinite(v) and float(v) > -100.0 for v in spec.values()
    )
    if peak is not None and (not isinstance(peak, (int, float)) or not math.isfinite(peak) or float(peak) <= 1e-6):
        track_active = False
    elif peak_db is not None and (not isinstance(peak_db, (int, float)) or not math.isfinite(peak_db) or float(peak_db) <= -100.0):
        track_active = False
    elif rms_db is not None and (not isinstance(rms_db, (int, float)) or not math.isfinite(rms_db) or float(rms_db) <= -100.0):
        track_active = False
    else:
        dyn_check = track_stats.get("climax_headroom_db", track_stats.get("loudness_range_lu"))
        track_active = (
            peak is not None
            or peak_db is not None
            or rms_db is not None
            or spec_has_signal
            or (
                isinstance(dyn_check, (int, float))
                and math.isfinite(dyn_check)
                and (float(dyn_check) > 0.0 or not isinstance(spec, dict))
            )
            or (
                isinstance(track_stats.get("stereo_correlation"), (int, float))
                and math.isfinite(track_stats["stereo_correlation"])
                and (float(track_stats["stereo_correlation"]) < 1.0 or not isinstance(spec, dict))
            )
        )

    meta = {**track_stats, **context} if isinstance(context, dict) else track_stats

    if track_active:
        if isinstance(spec, dict) and not _is_single_voice_track(track_stats):
            low_mid = spec.get("low_mid_250_800")
            presence = spec.get("presence_800_4000")
            brilliance = spec.get("brilliance_4k_10k")
            if (
                isinstance(low_mid, (int, float))
                and isinstance(presence, (int, float))
                and isinstance(brilliance, (int, float))
                and math.isfinite(low_mid)
                and math.isfinite(presence)
                and math.isfinite(brilliance)
            ):
                low_mid_f = float(low_mid)
                presence_f = float(presence)
                brilliance_f = float(brilliance)
                if low_mid_f > -30.0 and (low_mid_f - presence_f) > 10.0 and brilliance_f < -45.0:
                    has_script_meta = any(
                        k in track_stats
                        for k in ("has_eq", "has_cutoff", "has_bus", "fx", "synths", "notes", "samples")
                    )
                    if has_script_meta:
                        fx_set = {_strip_colon(f).lower() for f in (track_stats.get("fx") or ()) if f}
                        has_eq = bool(track_stats["has_eq"]) if "has_eq" in track_stats else ("eq" in fx_set)
                        has_cutoff = (
                            bool(track_stats["has_cutoff"])
                            if "has_cutoff" in track_stats
                            else bool(fx_set & {"lpf", "rlpf", "bpf"})
                        )
                        has_bus = (
                            bool(track_stats["has_bus"])
                            if "has_bus" in track_stats
                            else (
                                bool(track_stats.get("buses"))
                                or any(
                                    isinstance(st, dict)
                                    and str(st.get("source") or "").startswith(("stem_", "bus_", "bus:"))
                                    for st in (stems or ())
                                )
                            )
                        )
                        synths_set = {
                            _strip_colon(s).lower()
                            for s in (track_stats.get("synths") or ())
                            if s
                        }
                        n_samples = int(track_stats.get("samples") or 0)
                        is_pure_sine_test = (
                            bool(synths_set)
                            and synths_set <= {"sine", "beep"}
                            and n_samples == 0
                            and not has_eq
                            and not has_cutoff
                        )
                    else:
                        has_eq = True
                        has_cutoff = True
                        has_bus = False
                        is_pure_sine_test = False

                    if not is_pure_sine_test:
                        if has_eq and has_cutoff:
                            lever_hint = "cut 250-800 Hz with fx('eq', mid_gain=...), raise cutoff, or lift high_shelf"
                        elif has_eq:
                            lever_hint = "cut 250-800 Hz with fx('eq', mid_gain=...) or lift high_shelf"
                        elif has_cutoff:
                            lever_hint = "raise cutoff"
                        elif has_bus:
                            lever_hint = "lower 250-800 Hz bus(amp=...) or amp"
                        else:
                            lever_hint = "lower 250-800 Hz amp"
                        advisories.append(
                            f"boxy / muffled mix profile: low_mid_250_800 ({low_mid_f:+.1f} dB) exceeds "
                            f"presence_800_4000 ({presence_f:+.1f} dB) by {low_mid_f - presence_f:.1f} dB "
                            f"while brilliance_4k_10k is {brilliance_f:+.1f} dB rel RMS; "
                            f"{lever_hint}"
                        )

        dur = track_stats.get("timeline_seconds")
        if dur is None:
            dur = track_stats.get("duration_seconds")
        headroom = track_stats.get("climax_headroom_db")
        if headroom is None:
            headroom = track_stats.get("loudness_range_lu")
        plateau_ratio = getattr(track_stats, "_loud_plateau_ratio", None)
        if plateau_ratio is None:
            plateau_ratio = track_stats.get("_loud_plateau_ratio", track_stats.get("loud_plateau_ratio"))
        is_long_piece = (
            not track_stats.get("_is_excerpt")
            and isinstance(dur, (int, float))
            and math.isfinite(dur)
            and float(dur) > 60.0
        )
        low_headroom = (
            is_long_piece
            and isinstance(headroom, (int, float))
            and math.isfinite(headroom)
            and float(headroom) < 3.0
        )
        high_plateau = (
            is_long_piece
            and isinstance(plateau_ratio, (int, float))
            and math.isfinite(plateau_ratio)
            and float(plateau_ratio) > 0.40
        )
        if low_headroom or high_plateau:
            hr_val = float(headroom) if isinstance(headroom, (int, float)) and math.isfinite(headroom) else 0.0
            dur_val = float(dur) if isinstance(dur, (int, float)) and math.isfinite(dur) else 0.0
            details: List[str] = []
            if low_headroom:
                details.append(
                    f"climax_headroom_db is {hr_val:.1f} dB over {dur_val:.1f}s (< 3.0 dB for a piece > 60s)"
                )
            elif isinstance(headroom, (int, float)) and math.isfinite(headroom):
                details.append(f"climax_headroom_db is {hr_val:.1f} dB over {dur_val:.1f}s")
            if high_plateau:
                details.append(
                    f"{float(plateau_ratio) * 100.0:.0f}% of active time sits within 1.0 dB of max_short_term_lufs (> 40%)"
                )
            detail_str = "; ".join(details)
            if "has_bus" in meta:
                has_bus = bool(meta["has_bus"])
            elif isinstance(meta.get("buses"), dict):
                has_bus = bool(meta["buses"])
            else:
                has_bus = bool(meta.get("buses")) or any(
                    isinstance(st, dict)
                    and str(st.get("source") or "").startswith(("stem_", "bus_", "bus:"))
                    for st in (stems or ())
                )
            gr_info = meta.get("gain_reduction_db")
            gr_max_val: Optional[float] = None
            if isinstance(gr_info, dict):
                raw_gr = gr_info.get("max")
                if isinstance(raw_gr, (int, float)) and not isinstance(raw_gr, bool) and math.isfinite(raw_gr):
                    gr_max_val = float(raw_gr)
            if gr_max_val is None and isinstance(meta.get("buses"), dict):
                bus_grs = [
                    float(b_gr["max"])
                    for b_info in meta["buses"].values()
                    if isinstance(b_info, dict)
                    for b_gr in (b_info.get("gain_reduction_db"),)
                    if isinstance(b_gr, dict)
                    and isinstance(b_gr.get("max"), (int, float))
                    and not isinstance(b_gr.get("max"), bool)
                    and math.isfinite(b_gr["max"])
                ]
                if bus_grs:
                    gr_max_val = max(bus_grs)
            heavy_compressor = gr_max_val is not None and gr_max_val >= 6.0
            if heavy_compressor and has_bus:
                lever_hint = (
                    f"ease fx('compressor') (raise threshold_db or lower ratio; max gain reduction "
                    f"{gr_max_val:.1f} dB), lower non-climax bus(amp=...), or shape the arc with "
                    f"dynamics()/crescendo()/decrescendo() so the climax has headroom"
                )
            elif heavy_compressor:
                lever_hint = (
                    f"ease fx('compressor') (raise threshold_db or lower ratio; max gain reduction "
                    f"{gr_max_val:.1f} dB) or shape the arc with "
                    f"dynamics()/crescendo()/decrescendo() so the climax has headroom"
                )
            elif has_bus:
                lever_hint = (
                    "lower non-climax bus(amp=...) or shape the arc with "
                    "dynamics()/crescendo()/decrescendo() so the climax has headroom"
                )
            else:
                lever_hint = (
                    "shape the arc with dynamics()/crescendo()/decrescendo() "
                    "so the climax has headroom"
                )
            advisories.append(f"loud plateau: {detail_str}; {lever_hint}")

    buses_dict = meta.get("buses") if isinstance(meta.get("buses"), dict) else {}
    send_buses_set = {str(b) for b in (meta.get("send_buses") or ()) if b}
    pre_corr = track_stats.get("_pre_downmix_stereo_correlation")
    t_corr = pre_corr if pre_corr is not None else (track_stats.get("stereo_correlation") if track_active else None)
    master_corr_non_negative = (
        t_corr is None
        or not isinstance(t_corr, (int, float))
        or not math.isfinite(t_corr)
        or float(t_corr) >= 0.0
    )

    def _build_phase_lever_hint() -> str:
        raw_fx_list = meta.get("fx_raw")
        fx_list = meta.get("fx")
        raw_tokens = {_strip_colon(str(f)).lower() for f in (raw_fx_list or ()) if f}
        canon_tokens = {_strip_colon(str(f)).lower() for f in (fx_list or ()) if f}
        fx_tokens = set(raw_tokens)
        for ct in canon_tokens:
            if ct == "flanger" and "chorus" in raw_tokens and "flanger" not in raw_tokens:
                continue
            fx_tokens.add(ct)
        synths_tokens = {_strip_colon(str(s)).lower() for s in (meta.get("synths") or ()) if s}
        params_tokens = {_strip_colon(str(p)).lower() for p in (meta.get("params") or ()) if p}

        has_pan = (
            bool(meta.get("has_pan"))
            or bool(meta.get("pan"))
            or ("pan" in fx_tokens)
            or ("panner" in fx_tokens)
            or ("pan" in params_tokens)
        )
        has_dsaw = (
            bool(meta.get("has_dsaw"))
            or ("dsaw" in synths_tokens)
            or ("detune" in params_tokens)
        )

        fx_levers: List[str] = []
        if "chorus" in fx_tokens:
            fx_levers.append("fx('chorus')")
        if "flanger" in fx_tokens or "flange" in fx_tokens:
            fx_levers.append("fx('flanger')")
        if "echo" in fx_tokens or "delay" in fx_tokens:
            fx_levers.append("fx('echo')")
        if "reverb" in fx_tokens or "gverb" in fx_tokens or "reverberation" in fx_tokens:
            fx_levers.append("fx('reverb')")
        if "convolve" in fx_tokens or "convolution" in fx_tokens or "ir" in fx_tokens:
            fx_levers.append("fx('convolve')")
        if "stereo_widener" in fx_tokens:
            fx_levers.append("fx('stereo_widener')")

        parts: List[str] = []
        if has_pan:
            parts.append("pan")
        if has_dsaw:
            parts.append("dsaw(detune=...)")
        if fx_levers:
            parts.append("/".join(fx_levers) + " mix")

        if not parts:
            return "check stereo width or L/R phase inversion"
        return "check " + " or ".join(parts)

    flagged_phase = False
    seen_sources = set()
    for st in stems or ():
        if not isinstance(st, dict):
            continue
        src = str(st.get("source") or "stem")
        if src in seen_sources:
            continue
        seen_sources.add(src)
        if st.get("silent", False):
            continue
        st_peak = st.get("peak")
        st_rms = st.get("rms_db")
        if st_peak is not None and (not isinstance(st_peak, (int, float)) or not math.isfinite(st_peak) or float(st_peak) <= 1e-6):
            continue
        if st_rms is not None and (not isinstance(st_rms, (int, float)) or not math.isfinite(st_rms) or float(st_rms) <= -100.0):
            continue
        corr = st.get("stereo_correlation")
        if isinstance(corr, (int, float)) and math.isfinite(corr) and float(corr) < -0.2:
            if src.startswith("stem_"):
                bus_name = src[5:]
                label = f"bus '{bus_name}' (stem '{src}')"
            elif src.startswith("bus_") or src.startswith("bus:"):
                bus_name = src[4:]
                label = f"bus '{bus_name}' (stem '{src}')"
            else:
                bus_name = src
                label = f"stem '{src}'"
            if master_corr_non_negative:
                b_info = buses_dict.get(bus_name) or buses_dict.get(src)
                is_send_stem = (
                    st.get("mode") == "send"
                    or st.get("bus_mode") == "send"
                    or bool(st.get("is_send_bus"))
                    or bool(st.get("send_bus"))
                    or st.get("send") is not None
                    or bus_name in send_buses_set
                    or src in send_buses_set
                    or (
                        isinstance(b_info, dict)
                        and (
                            b_info.get("mode") == "send"
                            or b_info.get("bus_mode") == "send"
                            or bool(b_info.get("is_send_bus"))
                            or b_info.get("send") is not None
                        )
                    )
                )
                is_quiet_stem = (
                    isinstance(st_rms, (int, float))
                    and isinstance(rms_db, (int, float))
                    and math.isfinite(st_rms)
                    and math.isfinite(rms_db)
                    and float(st_rms) < float(rms_db) - 12.0
                )
                if is_send_stem or is_quiet_stem:
                    continue
            flagged_phase = True
            advisories.append(
                f"{label} has stereo_correlation {float(corr):+.3f} (< -0.2): "
                f"phase cancellation risk in mono; {_build_phase_lever_hint()}"
            )

    if not flagged_phase:
        if isinstance(t_corr, (int, float)) and math.isfinite(t_corr) and float(t_corr) < -0.2:
            advisories.append(
                f"master mix has stereo_correlation {float(t_corr):+.3f} (< -0.2): "
                f"phase cancellation risk in mono; {_build_phase_lever_hint()}"
            )

    return advisories

