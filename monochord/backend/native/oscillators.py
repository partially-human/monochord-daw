"""Oscillators for the native software synthesizer.

Every oscillator is driven by a phase accumulator, so pitch is exact at any
frequency (no period rounding) and phase carries over between render blocks.
Saw and square waves use PolyBLEP to suppress aliasing.

- sine: Pure sinusoidal tone (like Sonic Pi's :beep)
- saw: Band-limited sawtooth (like Sonic Pi's :saw)
- square: Band-limited square/pulse (like Sonic Pi's :square)
- tri: Triangle wave (like Sonic Pi's :tri)
- noise: White noise generator
- dsaw: Detuned dual-sawtooth lead/pad (like Sonic Pi's :dsaw / :prophet)
- fm: Simple 2-operator frequency modulation synth (like Sonic Pi's :fm)
- additive: Additive / modal synth with partial weights, inharmonicity, and per-partial decay (alias :modal)
- piano: Modal acoustic piano with stiff-string inharmonicity, detuned unison strings, two-stage decay, and hammer transient
"""

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from monochord.core.notes import _strip_colon, midi_to_hz, note_to_midi

MAX_ADDITIVE_PARTIALS = 16

# Synth-specific keyword parameters accepted by `Oscillator` (and `play(**extra)`).
OSC_PARAMS = (
    "pulse_width", "detune", "mod_index", "mod_ratio",
    "mod_index_peak", "mod_decay",
    "damp", "pluck_decay", "vowel", "target_vowel", "vowel_dur",
    "partials", "ratios", "inharmonicity", "partial_decay",
    "brightness",
    "noise", "noise_cutoff", "body",
    "vibrato_rate", "vibrato_depth", "vibrato_delay", "vibrato_onset",
)

# Per-synth keyword parameters (resolved against canonical synth name).
SYNTH_PARAMS: Dict[str, Tuple[str, ...]] = {
    "sine": (),
    "saw": (),
    "square": ("pulse_width",),
    "tri": (),
    "dsaw": ("detune",),
    "fm": ("mod_index", "mod_ratio", "mod_index_peak", "mod_decay"),
    "noise": (),
    "pink_noise": (),
    "pluck": ("damp", "pluck_decay"),
    "formant": ("vowel", "target_vowel", "vowel_dur"),
    "additive": ("partials", "ratios", "inharmonicity", "partial_decay"),
    "piano": ("brightness",),
}

_SYNTH_ALIASES = {
    "sine": "sine",
    "beep": "sine",
    "saw": "saw",
    "sawtooth": "saw",
    "square": "square",
    "pulse": "square",
    "tri": "tri",
    "triangle": "tri",
    "dsaw": "dsaw",
    "prophet": "dsaw",
    "fm": "fm",
    "noise": "noise",
    "pink_noise": "pink_noise",
    "pink": "pink_noise",
    "pnoise": "pink_noise",
    "pluck": "pluck",
    "karplus": "pluck",
    "formant": "formant",
    "vocal": "formant",
    "voice": "formant",
    "additive": "additive",
    "modal": "additive",
    "piano": "piano",
}

SYNTH_ALIASES = _SYNTH_ALIASES

_TWO_PI = 2.0 * math.pi

# Formant vowel tables (F1, F2, F3 frequencies, relative gains, Q)
VOWEL_FORMANTS = {
    "a": [(800.0, 1.0, 8.0), (1200.0, 0.5, 9.0), (2800.0, 0.25, 12.0)],  # "ah"
    "e": [(500.0, 1.0, 8.0), (1800.0, 0.6, 10.0), (2500.0, 0.3, 12.0)],  # "eh"
    "i": [(300.0, 1.0, 7.0), (2300.0, 0.4, 12.0), (3000.0, 0.2, 14.0)],  # "ee"
    "o": [(500.0, 1.0, 8.0), (900.0, 0.6, 9.0), (2400.0, 0.25, 12.0)],   # "oh"
    "u": [(350.0, 1.0, 8.0), (750.0, 0.5, 9.0), (2400.0, 0.2, 12.0)],    # "oo"
}

_VOWEL_GAINS_C3 = {
    "a": 9.2,
    "e": 7.1,
    "i": 5.9,
    "o": 6.8,
    "u": 7.9,
}

_VOWEL_GAINS_C5 = {
    "a": 7.7,
    "e": 1.9,
    "i": 12.1,
    "o": 1.9,
    "u": 17.5,
}

_VOWEL_GAINS = _VOWEL_GAINS_C3


# Acoustic body-resonance profiles: list of (f_hz, gain, q) fixed-frequency resonators
BODY_PROFILES: Dict[str, List[Tuple[float, float, float]]] = {
    "violin": [
        (280.0, 0.90, 6.5),   # A0 air cavity mode
        (460.0, 1.00, 7.5),   # B1- main wood resonance
        (540.0, 0.95, 8.0),   # B1+ main wood resonance
        (2450.0, 0.65, 6.0),  # Bridge hill lower peak
        (3100.0, 0.50, 7.0),  # Bridge hill upper peak
    ],
    "viola": [
        (230.0, 0.90, 6.5),
        (380.0, 1.00, 7.5),
        (460.0, 0.90, 8.0),
        (1900.0, 0.60, 6.0),
        (2500.0, 0.45, 7.0),
    ],
    "cello": [
        (105.0, 0.95, 6.0),   # A0 air cavity
        (185.0, 1.00, 7.0),   # Main body mode
        (340.0, 0.80, 7.5),
        (1100.0, 0.55, 6.0),  # Bridge hill
        (1750.0, 0.40, 6.5),
    ],
    "guitar": [
        (98.0, 1.00, 6.5),    # Helmholtz air mode
        (195.0, 0.95, 7.0),   # Top plate fundamental
        (410.0, 0.75, 7.5),
        (1400.0, 0.50, 5.5),
        (2400.0, 0.35, 6.0),
    ],
    "oud": [
        (115.0, 1.00, 5.5),   # Deep bowl air resonance
        (245.0, 0.95, 6.5),   # Soundboard mode
        (520.0, 0.85, 7.0),   # Warm midrange wood peak
        (1250.0, 0.55, 6.0),
        (2200.0, 0.35, 6.5),
    ],
    "horn": [
        (340.0, 0.90, 5.0),
        (680.0, 1.00, 5.5),   # Warm brass bell formant
        (1150.0, 0.70, 6.0),
        (1850.0, 0.40, 6.5),
    ],
    "flute": [
        (480.0, 0.85, 4.5),
        (1050.0, 1.00, 5.5),  # Open-pipe tube resonance
        (2100.0, 0.55, 6.0),
        (3400.0, 0.35, 6.5),
    ],
    "voice": [
        (520.0, 1.00, 6.5),
        (1350.0, 0.70, 7.5),
        (2750.0, 0.55, 9.0),  # Singer's formant cluster
    ],
}


def _parse_osc_cutoff_hz(cutoff_val: Union[int, float, str]) -> float:
    """Converts a MIDI note (< 135), note name, or Hz (>= 135 or '<N>hz'/'<N>khz') to Hz."""
    if isinstance(cutoff_val, bool):
        raise ValueError(f"Invalid cutoff value: {cutoff_val!r}")
    if isinstance(cutoff_val, str):
        s = cutoff_val.strip()
        lower = s.lower()
        if lower.endswith("hz"):
            if lower.endswith("khz"):
                num_str = s[:-3].strip()
                scale = 1000.0
            else:
                num_str = s[:-2].strip()
                scale = 1.0
            try:
                hz = float(num_str) * scale
            except ValueError:
                raise ValueError(
                    f"Invalid frequency string: {cutoff_val!r} "
                    "(expected a positive number with 'hz' or 'khz' suffix)"
                ) from None
            if not math.isfinite(hz) or hz <= 0.0:
                raise ValueError(f"Cutoff frequency must be > 0 Hz, got {cutoff_val!r}")
            return hz
        return midi_to_hz(note_to_midi(cutoff_val))
    if not isinstance(cutoff_val, (int, float)):
        raise ValueError(f"Invalid cutoff value: {cutoff_val!r}")
    val = float(cutoff_val)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Cutoff must be a non-negative number, got {cutoff_val!r}")
    if val < 135.0:
        return midi_to_hz(val)
    return val


def _calc_body_gain(
    profile: str,
    freq: float,
    filters: Optional[Sequence[Dict[str, float]]] = None,
    sample_rate: int = 44100,
) -> float:
    """Computes wet resonator bank gain so a body-filtered sawtooth at `freq` stays balanced."""
    if filters is None:
        spec = BODY_PROFILES[profile]
        built = []
        for f_hz, gain, q in spec:
            w0 = 2.0 * math.pi * min(f_hz, 0.45 * sample_rate) / sample_rate
            alpha = math.sin(w0) / (2.0 * q)
            b0 = alpha * gain
            b2 = -alpha * gain
            a0 = 1.0 + alpha
            a1 = -2.0 * math.cos(w0)
            a2 = 1.0 - alpha
            built.append({"b0": b0 / a0, "b2": b2 / a0, "a1": a1 / a0, "a2": a2 / a0})
        filters = built

    max_k = min(64, int(0.45 * sample_rate / max(20.0, freq)))
    if max_k < 1:
        return 1.5
    energy = 0.0
    two_pi_f_sr = 2.0 * math.pi * freq / sample_rate
    for k in range(1, max_k + 1):
        w = k * two_pi_f_sr
        c1 = math.cos(w)
        s1 = -math.sin(w)
        c2 = math.cos(2.0 * w)
        s2 = -math.sin(2.0 * w)
        re_tot = 0.0
        im_tot = 0.0
        for flt in filters:
            b0 = flt["b0"]
            b2 = flt["b2"]
            a1 = flt["a1"]
            a2 = flt["a2"]
            nr = b0 + b2 * c2
            ni = b2 * s2
            dr = 1.0 + a1 * c1 + a2 * c2
            di = a1 * s1 + a2 * s2
            denom = dr * dr + di * di
            if denom > 1e-18:
                re_tot += (nr * dr + ni * di) / denom
                im_tot += (ni * dr - nr * di) / denom
        mag_sq = re_tot * re_tot + im_tot * im_tot
        ak = 1.05 * (2.0 / (math.pi * k))
        energy += (ak * ak) * mag_sq
    if energy <= 1e-12:
        return 1.8
    return max(0.8, min(6.0, 1.0 / math.sqrt(energy)))


def _calc_vowel_gain(
    vowel: str,
    freq: float,
    filters: Optional[Sequence[Dict[str, float]]] = None,
    sample_rate: int = 44100,
) -> float:
    """Computes formant gain so a filtered sawtooth at `freq` matches sine RMS energy."""
    if filters is None:
        formant_spec = VOWEL_FORMANTS.get(vowel, VOWEL_FORMANTS["a"])
        built = []
        for f_hz, gain, q in formant_spec:
            w0 = 2.0 * math.pi * min(f_hz, 0.45 * sample_rate) / sample_rate
            alpha = math.sin(w0) / (2.0 * q)
            b0 = alpha * gain
            b2 = -alpha * gain
            a0 = 1.0 + alpha
            a1 = -2.0 * math.cos(w0)
            a2 = 1.0 - alpha
            built.append({"b0": b0 / a0, "b2": b2 / a0, "a1": a1 / a0, "a2": a2 / a0})
        filters = built

    max_k = min(64, int(0.45 * sample_rate / max(20.0, freq)))
    if max_k < 1:
        return 1.0
    energy = 0.0
    two_pi_f_sr = 2.0 * math.pi * freq / sample_rate
    for k in range(1, max_k + 1):
        w = k * two_pi_f_sr
        c1 = math.cos(w)
        s1 = -math.sin(w)
        c2 = math.cos(2.0 * w)
        s2 = -math.sin(2.0 * w)
        re_tot = 0.0
        im_tot = 0.0
        for flt in filters:
            b0 = flt["b0"]
            b2 = flt["b2"]
            a1 = flt["a1"]
            a2 = flt["a2"]
            nr = b0 + b2 * c2
            ni = b2 * s2
            dr = 1.0 + a1 * c1 + a2 * c2
            di = a1 * s1 + a2 * s2
            denom = dr * dr + di * di
            if denom > 1e-18:
                re_tot += (nr * dr + ni * di) / denom
                im_tot += (ni * dr - nr * di) / denom
        mag_sq = re_tot * re_tot + im_tot * im_tot
        ak = 1.05 * (2.0 / (math.pi * k))
        energy += (ak * ak) * mag_sq
    if energy <= 1e-12:
        return 1.0
    return max(0.5, min(20.0, 1.05 / math.sqrt(energy)))


def _calc_formant_body_scales(
    body_filters: Sequence[Dict[str, float]],
    freq: float,
    vowel: str,
    formant_filters: Optional[Sequence[Dict[str, float]]] = None,
    formant_gain: Optional[float] = None,
    sample_rate: int = 44100,
) -> Tuple[float, float]:
    """Computes (dry_scale, wet_scale) when applying body resonance to a formant synth so stacking does not skew vowel loudness."""
    if formant_filters is None:
        formant_spec = VOWEL_FORMANTS.get(vowel, VOWEL_FORMANTS["a"])
        built = []
        for f_hz, gain, q in formant_spec:
            w0 = 2.0 * math.pi * min(f_hz, 0.45 * sample_rate) / sample_rate
            alpha = math.sin(w0) / (2.0 * q)
            b0 = alpha * gain
            b2 = -alpha * gain
            a0 = 1.0 + alpha
            a1 = -2.0 * math.cos(w0)
            a2 = 1.0 - alpha
            built.append({"b0": b0 / a0, "b2": b2 / a0, "a1": a1 / a0, "a2": a2 / a0})
        formant_filters = built
    if formant_gain is None:
        formant_gain = _calc_vowel_gain(vowel, freq, formant_filters, sample_rate)

    max_k = min(64, int(0.45 * sample_rate / max(20.0, freq)))
    if max_k < 1:
        return 1.0, 0.0
    two_pi_f_sr = 2.0 * math.pi * freq / sample_rate
    e_dry = 0.0
    e_cross = 0.0
    e_wet = 0.0
    for k in range(1, max_k + 1):
        w = k * two_pi_f_sr
        c1 = math.cos(w)
        s1 = -math.sin(w)
        c2 = math.cos(2.0 * w)
        s2 = -math.sin(2.0 * w)
        re_f = 0.0
        im_f = 0.0
        for flt in formant_filters:
            b0 = flt["b0"]
            b2 = flt["b2"]
            a1 = flt["a1"]
            a2 = flt["a2"]
            nr = b0 + b2 * c2
            ni = b2 * s2
            dr = 1.0 + a1 * c1 + a2 * c2
            di = a1 * s1 + a2 * s2
            denom = dr * dr + di * di
            if denom > 1e-18:
                re_f += (nr * dr + ni * di) / denom
                im_f += (ni * dr - nr * di) / denom
        ak = 1.05 * (2.0 / (math.pi * k)) * formant_gain
        in_sq = (ak * ak) * (re_f * re_f + im_f * im_f)

        re_b = 0.0
        im_b = 0.0
        for flt in body_filters:
            b0 = flt["b0"]
            b2 = flt["b2"]
            a1 = flt["a1"]
            a2 = flt["a2"]
            nr = b0 + b2 * c2
            ni = b2 * s2
            dr = 1.0 + a1 * c1 + a2 * c2
            di = a1 * s1 + a2 * s2
            denom = dr * dr + di * di
            if denom > 1e-18:
                re_b += (nr * dr + ni * di) / denom
                im_b += (ni * dr - nr * di) / denom

        e_dry += in_sq
        e_cross += in_sq * re_b
        e_wet += in_sq * (re_b * re_b + im_b * im_b)

    if e_dry <= 1e-12 or e_wet <= 1e-12:
        return 1.0, 0.0
    wet_rel = min(1.8, math.sqrt(e_dry / e_wet))
    e_tot = e_dry + 2.0 * wet_rel * e_cross + (wet_rel * wet_rel) * e_wet
    norm = math.sqrt(e_dry / max(1e-12, e_tot))
    return norm, norm * wet_rel


def canonical_synth(name: str) -> str:
    """Resolves a synth name or alias (':beep', 'Prophet', ':pluck', ':vocal') to its canonical kind."""
    key = _strip_colon(name).lower()
    if key not in _SYNTH_ALIASES:
        raise ValueError(f"Unknown synth: {name!r}. Available: {sorted(_SYNTH_ALIASES)}")
    return _SYNTH_ALIASES[key]


def _polyblep_np(t, dt):
    """Polynomial band-limited step residual for a discontinuity at phase 0."""
    out = np.zeros_like(t)
    dt_arr = dt if isinstance(dt, np.ndarray) else None
    lo = t < dt
    dt_lo = dt_arr[lo] if dt_arr is not None else dt
    x = t[lo] / dt_lo
    out[lo] = x + x - x * x - 1.0
    hi = t > 1.0 - dt
    dt_hi = dt_arr[hi] if dt_arr is not None else dt
    x = (t[hi] - 1.0) / dt_hi
    out[hi] = x * x + x + x + 1.0
    return out


def _parse_additive_partials(partials: Any) -> Tuple[float, ...]:
    """Validate and normalize `partials` parameter into a tuple of up to 16 non-negative floats."""
    if isinstance(partials, bool):
        raise ValueError(
            f"partials must be a positive integer or a sequence of non-negative weights, got {partials!r}"
        )
    if isinstance(partials, int):
        if partials < 1:
            raise ValueError(f"partials count must be >= 1, got {partials!r}")
        count = min(partials, MAX_ADDITIVE_PARTIALS)
        return tuple(1.0 / n for n in range(1, count + 1))
    if isinstance(partials, (str, bytes)):
        raise ValueError(
            f"partials must be a positive integer or a sequence of non-negative weights, got {partials!r}"
        )
    try:
        seq = list(partials)
    except TypeError:
        raise ValueError(
            f"partials must be a positive integer or a sequence of non-negative weights, got {partials!r}"
        ) from None
    if not seq:
        raise ValueError("partials cannot be empty")
    seq = seq[:MAX_ADDITIVE_PARTIALS]
    weights: List[float] = []
    for idx, val in enumerate(seq):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(
                f"partials[{idx}] must be a finite non-negative number, got {val!r}"
            )
        w = float(val)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(
                f"partials[{idx}] must be a finite non-negative number, got {val!r}"
            )
        weights.append(w)
    if sum(weights) <= 0.0:
        raise ValueError("partials must contain at least one positive weight (> 0)")
    return tuple(weights)


def _parse_additive_ratios(ratios: Any) -> Optional[Tuple[float, ...]]:
    """Validate and normalize `ratios` into a tuple of up to 16 positive floats.

    Note: `Oscillator` stretches each `ratios[k]` by `inharmonicity` ($B$) via
    `ratio = ratios[k] * sqrt(1 + B * ratios[k]^2)`, so passing already-stretched
    measured `ratios` together with `inharmonicity > 0` stretches them twice.
    """
    if ratios is None:
        return None
    if isinstance(ratios, (bool, int, float, str, bytes)):
        raise ValueError(
            f"ratios must be a sequence of positive frequency ratios (> 0), got {ratios!r}"
        )
    try:
        seq = list(ratios)
    except TypeError:
        raise ValueError(
            f"ratios must be a sequence of positive frequency ratios (> 0), got {ratios!r}"
        ) from None
    if not seq:
        raise ValueError("ratios cannot be empty")
    seq = seq[:MAX_ADDITIVE_PARTIALS]
    out: List[float] = []
    for idx, val in enumerate(seq):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(
                f"ratios[{idx}] must be a finite positive number (> 0), got {val!r}"
            )
        r = float(val)
        if not math.isfinite(r) or r <= 0.0:
            raise ValueError(
                f"ratios[{idx}] must be a finite positive number (> 0), got {val!r}"
            )
        out.append(r)
    return tuple(out)


def _parse_additive_partial_decay(partial_decay: Any) -> Union[float, Tuple[float, ...]]:
    """Validate `partial_decay` as either a non-negative float or a sequence of non-negative floats."""
    if isinstance(partial_decay, bool):
        raise ValueError(
            f"partial_decay must be a finite number >= 0.0 or a sequence of numbers >= 0.0, got {partial_decay!r}"
        )
    if isinstance(partial_decay, (int, float)):
        pdecay = float(partial_decay)
        if not math.isfinite(pdecay) or pdecay < 0.0:
            raise ValueError(f"partial_decay must be >= 0.0, got {partial_decay!r}")
        return pdecay
    if isinstance(partial_decay, (str, bytes)):
        raise ValueError(
            f"partial_decay must be a finite number >= 0.0 or a sequence of numbers >= 0.0, got {partial_decay!r}"
        )
    try:
        seq = list(partial_decay)
    except TypeError:
        raise ValueError(
            f"partial_decay must be a finite number >= 0.0 or a sequence of numbers >= 0.0, got {partial_decay!r}"
        ) from None
    if not seq:
        raise ValueError("partial_decay cannot be empty")
    seq = seq[:MAX_ADDITIVE_PARTIALS]
    out: List[float] = []
    for idx, val in enumerate(seq):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(
                f"partial_decay[{idx}] must be a finite non-negative number, got {val!r}"
            )
        d = float(val)
        if not math.isfinite(d) or d < 0.0:
            raise ValueError(
                f"partial_decay[{idx}] must be a finite non-negative number, got {val!r}"
            )
        out.append(d)
    return tuple(out)


_DEFAULT_PARTIALS = (1.0, 0.5, 0.25, 0.125)

# Immutable Paul Kellet pink-noise 6-pole + 1-zero filter bank tables for blockwise numpy evaluation.
_PINK_CHUNK = 128
_PINK_POLES = np.array([0.99886, 0.99332, 0.96900, 0.86650, 0.55000, -0.76160], dtype=np.float64)
_PINK_GAINS = np.array([0.0555179, 0.0750759, 0.1538520, 0.3104856, 0.5329522, -0.0168980], dtype=np.float64)
_PINK_EXPS = np.arange(1, _PINK_CHUNK + 1, dtype=np.float64)[None, :]
_PINK_P_POWS = _PINK_POLES[:, None] ** _PINK_EXPS
_PINK_P_POWS_OUT = 0.40 * _PINK_P_POWS
_PINK_M_IDX = np.arange(_PINK_CHUNK - 1, -1, -1, dtype=np.float64)[:, None]
_PINK_W_END = (_PINK_POLES[None, :] ** _PINK_M_IDX) * _PINK_GAINS[None, :]
_PINK_P_END_TUP: Tuple[float, ...] = tuple(float(x) for x in _PINK_P_POWS[:, -1])
_PINK_D_IDX = np.arange(_PINK_CHUNK, dtype=np.float64)[None, :]
_PINK_H_IMP = np.sum(_PINK_GAINS[:, None] * (_PINK_POLES[:, None] ** _PINK_D_IDX), axis=0)
_PINK_T_MAT_OUT = np.zeros((_PINK_CHUNK, _PINK_CHUNK), dtype=np.float64)
for _d in range(_PINK_CHUNK):
    _idx = np.arange(_PINK_CHUNK - _d)
    _PINK_T_MAT_OUT[_idx, _idx + _d] = 0.40 * (_PINK_H_IMP[_d] + (0.5362 if _d == 0 else 0.0))
for _tbl in (_PINK_POLES, _PINK_GAINS, _PINK_P_POWS, _PINK_P_POWS_OUT, _PINK_W_END, _PINK_T_MAT_OUT):
    _tbl.flags.writeable = False


class Oscillator:
    """Stateful oscillator producing consecutive blocks of samples in [-1.0, 1.0].

    For `synth='additive'`, partial `k` has frequency multiplier
    `ratio = ratios[k] * sqrt(1 + B * ratios[k]^2)` where `B = inharmonicity`
    (and `ratios` defaults to `1..N`). Passing already-stretched measured `ratios`
    together with `inharmonicity > 0` stretches them twice; use either `inharmonicity`
    with harmonic/un-stretched `ratios`, or measured `ratios` with `inharmonicity=0.0`.
    """

    def __init__(
        self,
        synth: str,
        freq: float,
        sample_rate: int = 44100,
        pulse_width: float = 0.5,
        detune: float = 12.0,
        mod_index: float = 2.0,
        mod_ratio: float = 2.0,
        mod_index_peak: Optional[float] = None,
        mod_decay: float = 0.5,
        seed: int = 0,
        target_freq: Optional[float] = None,
        slide_frames: int = 0,
        vibrato_rate: float = 0.0,
        vibrato_depth: float = 0.0,
        vibrato_delay: float = 0.0,
        vibrato_onset: float = 0.0,
        damp: float = 0.992,
        pluck_decay: Optional[float] = None,
        vowel: str = "a",
        target_vowel: Optional[str] = None,
        vowel_dur: Optional[float] = None,
        partials: Any = _DEFAULT_PARTIALS,
        ratios: Optional[Sequence[float]] = None,
        inharmonicity: float = 0.0,
        partial_decay: Any = 0.0,
        brightness: float = 0.5,
        noise: float = 0.0,
        noise_cutoff: Optional[Union[float, str]] = None,
        body: Optional[str] = None,
        attack_sec: float = 0.01,
        velocity: float = 0.5,
        freq_env: Optional[Sequence[Tuple[float, float]]] = None,
        vowel_env: Optional[Sequence[Tuple[float, str]]] = None,
        **extra_kwargs: Any,
    ):
        self.kind = canonical_synth(synth)
        self.sample_rate = sample_rate
        # Clamp to the audible range, staying clear of Nyquist
        self.freq = max(20.0, min(float(freq), 20000.0, 0.45 * sample_rate))
        self.dt = self.freq / sample_rate
        self.pulse_width = max(0.01, min(0.99, pulse_width))
        self.detune = float(detune)
        self.mod_index = float(mod_index)
        self.mod_ratio = float(mod_ratio)
        if mod_index_peak is not None:
            mip = float(mod_index_peak)
            if not math.isfinite(mip) or mip < 0.0:
                raise ValueError(f"mod_index_peak must be >= 0.0, got {mod_index_peak!r}")
            self.mod_index_peak: Optional[float] = mip
        else:
            self.mod_index_peak = None
        md = float(mod_decay)
        if not math.isfinite(md) or md < 0.0:
            raise ValueError(f"mod_decay must be >= 0.0, got {mod_decay!r}")
        self.mod_decay = md
        self.mod_decay_frames = int(round(self.mod_decay * sample_rate))
        self._mod_frame = 0
        self.phase = 0.0
        self._phase2 = 0.0
        self._rng = random.Random(seed)
        noise_seed = (
            int(seed) & 0xFFFFFFFFFFFFFFFF
            if isinstance(seed, int)
            else self._rng.getrandbits(64)
        )
        self._noise_rng = np.random.default_rng(noise_seed)
        self._seed = seed
        self._b0 = self._b1 = self._b2 = self._b3 = self._b4 = self._b5 = self._b6 = 0.0

        # Vibrato configuration
        self.vibrato_rate = max(0.0, float(vibrato_rate))
        raw_depth = float(vibrato_depth)
        self.vibrato_depth = max(0.0, raw_depth)
        self.vibrato_delay_frames = int(round(max(0.0, float(vibrato_delay)) * sample_rate))
        self.vibrato_onset_frames = int(round(max(0.0, float(vibrato_onset)) * sample_rate))
        self._vibrato_frame = 0
        self._vibrato_phase = 0.0
        self.has_vibrato = (self.vibrato_rate > 0.0 and self.vibrato_depth > 0.0)

        # Pitch slide / breakpoint frequency envelope configuration
        self.target_freq: Optional[float] = None
        self.slide_frames: int = int(max(0, slide_frames))
        self._has_slide: bool = False
        self._frame_index: int = 0
        self._freq_env_frames: Optional[List[Tuple[float, float]]] = None
        if freq_env is not None and len(freq_env) > 0:
            self._freq_env_frames = [
                (
                    max(0.0, float(t_sec) * sample_rate),
                    max(20.0, min(float(f_hz), 20000.0, 0.45 * sample_rate)),
                )
                for t_sec, f_hz in freq_env
            ]
            self.freq = self._freq_env_frames[0][1]
            self.dt = self.freq / sample_rate
            self.target_freq = self._freq_env_frames[-1][1]
            self._target_dt = self.target_freq / sample_rate
            self._has_slide = True
        elif target_freq is not None and self.slide_frames > 0:
            tf = max(20.0, min(float(target_freq), 20000.0, 0.45 * sample_rate))
            if abs(tf - self.freq) > 1e-4:
                self.target_freq = tf
                self._target_dt = tf / sample_rate
                self._has_slide = True

        # Pluck (Karplus-Strong) configuration
        # Normalize feedback per period so decay time in seconds is uniform across registers
        # (reference 220 Hz = A3), or compute directly from pluck_decay (RT60 in seconds).
        if pluck_decay is not None:
            t60 = float(pluck_decay)
            if not math.isfinite(t60) or t60 <= 0.0:
                raise ValueError(f"pluck_decay must be > 0.0 seconds, got {pluck_decay!r}")
            self.pluck_decay: Optional[float] = t60
            self._pluck_raw_damp: float = 0.0
            target_period_gain = 0.001 ** (1.0 / (t60 * self.freq))
        else:
            self.pluck_decay = None
            damp_val = float(damp)
            if not math.isfinite(damp_val):
                raise ValueError(f"damp must be finite, got {damp!r}")
            d = max(0.0, min(0.9999, damp_val))
            self._pluck_raw_damp = d
            target_period_gain = (d ** (220.0 / self.freq)) if d > 0.0 else 0.0
        target_period_gain = min(0.99999, target_period_gain)
        self.damp = target_period_gain

        w0_pluck = 2.0 * math.pi * self.freq / sample_rate
        one_minus_cos = max(1e-12, 1.0 - math.cos(w0_pluck))
        b_nom = min(0.5, 0.5 * ((220.0 / max(self.freq, 220.0)) ** 1.5))
        max_prod = 0.5 * (1.0 - target_period_gain * target_period_gain) / one_minus_cos
        if 2.0 * b_nom * (1.0 - b_nom) > max_prod:
            disc = max(0.0, 1.0 - 2.0 * max_prod)
            b_lp = 0.5 * (1.0 - math.sqrt(disc))
        else:
            b_lp = b_nom
        lp_gain = math.sqrt(max(1e-12, 1.0 - 2.0 * b_lp * (1.0 - b_lp) * one_minus_cos))
        self._pluck_g = min(0.99999, target_period_gain / lp_gain) if target_period_gain > 0.0 else 0.0
        self._pluck_b = b_lp

        # 1st-order Thiran allpass fractional delay with delta in [0.5, 1.5) for unit gain at all freqs
        delay_samples = max(1.5, (sample_rate / self.freq) - b_lp)
        self._pluck_len = max(1, int(math.floor(delay_samples - 0.5)))
        self._pluck_frac = delay_samples - self._pluck_len
        self._pluck_ap_c = (1.0 - self._pluck_frac) / (1.0 + self._pluck_frac)

        if self.kind == "pluck":
            raw_buf = [2.0 * self._rng.random() - 1.0 for _ in range(self._pluck_len)]
            if self._pluck_len > 1:
                c_init = 0.5 - b_lp
                noise_buf = [
                    (1.0 - c_init) * raw_buf[i] + c_init * raw_buf[i - 1]
                    for i in range(self._pluck_len)
                ]
                max_h = min(6, max(1, self._pluck_len // 2))
                two_pi_over_L = 2.0 * math.pi / self._pluck_len
                phases = [
                    2.0 * math.pi * (((h * (h + 1)) / (2.0 * max_h)) % 1.0)
                    for h in range(max_h)
                ]
                weights = [1.0 / ((h + 1) ** 1.15) for h in range(max_h)]
                buf = [
                    sum(
                        weights[h] * math.sin((h + 1) * two_pi_over_L * i + phases[h])
                        for h in range(max_h)
                    )
                    + 0.35 * noise_buf[i]
                    for i in range(self._pluck_len)
                ]
                mean_val = sum(buf) / self._pluck_len
                buf = [x - mean_val for x in buf]
                rms_buf = math.sqrt(sum(x * x for x in buf) / self._pluck_len)
                if rms_buf > 1e-9:
                    scale_rms = 1.05 / rms_buf
                    buf = [x * scale_rms for x in buf]
            else:
                buf = raw_buf
            self._pluck_buf = buf
            self._pluck_idx = 0
            last_init = buf[-1] if buf else 0.0
            self._pluck_last_out = last_init
            self._pluck_ap_x1 = last_init
            self._pluck_ap_y1 = last_init
            self._pluck_modulated = (self._has_slide or self.has_vibrato)
            if self._pluck_modulated:
                if self._freq_env_frames is not None:
                    min_base_f = min(f for _, f in self._freq_env_frames)
                elif self._has_slide and self.target_freq is not None:
                    min_base_f = min(self.freq, self.target_freq)
                else:
                    min_base_f = self.freq
                min_f = max(20.0, min_base_f * (2.0 ** (-self.vibrato_depth / 12.0)))
                max_delay = int(math.ceil(sample_rate / min_f)) + 8
                L0 = max(1, self._pluck_len)
                mult = max(2, int(math.ceil((max_delay + 8) / L0)))
                cbuf_len = L0 * mult
                self._pluck_cbuf = [buf[k % L0] for k in range(cbuf_len)]
                self._pluck_cbuf_len = cbuf_len
                self._pluck_w_idx = 0
            else:
                self._pluck_cbuf = []
                self._pluck_cbuf_len = 0
                self._pluck_w_idx = 0
        else:
            self._pluck_buf = []
            self._pluck_idx = 0
            self._pluck_last_out = 0.0
            self._pluck_ap_x1 = 0.0
            self._pluck_ap_y1 = 0.0
            self._pluck_modulated = False
            self._pluck_cbuf = []
            self._pluck_cbuf_len = 0
            self._pluck_w_idx = 0

        # Formant (vocal vowels) configuration
        if isinstance(vowel, (list, tuple)) and vowel_env is None:
            if len(vowel) == 0:
                raise ValueError("vowel breakpoint envelope must not be empty")
            vowel_env = vowel
            vowel = vowel[0][1]

        if vowel_env is not None and target_vowel is not None:
            raise ValueError(
                "vowel breakpoint envelope conflicts with target_vowel; specify either vowel=[(beat, vowel), ...] or a single vowel with target_vowel"
            )

        if not isinstance(vowel, str) or _strip_colon(vowel).lower() not in VOWEL_FORMANTS:
            raise ValueError(
                f"Unknown vowel {vowel!r}. Valid vowels: {sorted(VOWEL_FORMANTS)}"
            )
        self.vowel = _strip_colon(vowel).lower()
        if target_vowel is not None:
            if not isinstance(target_vowel, str) or _strip_colon(target_vowel).lower() not in VOWEL_FORMANTS:
                raise ValueError(
                    f"Unknown target_vowel {target_vowel!r}. Valid vowels: {sorted(VOWEL_FORMANTS)}"
                )
            self.target_vowel: Optional[str] = _strip_colon(target_vowel).lower()
        else:
            self.target_vowel = None

        if vowel_dur is not None:
            if isinstance(vowel_dur, bool) or not isinstance(vowel_dur, (int, float)):
                raise ValueError(f"vowel_dur must be > 0.0, got {vowel_dur!r}")
            vd = float(vowel_dur)
            if not math.isfinite(vd) or vd <= 0.0:
                raise ValueError(f"vowel_dur must be > 0.0, got {vowel_dur!r}")
            self.vowel_dur: Optional[float] = vd
            self._vowel_frames = max(1, int(round(vd * sample_rate)))
        elif self.target_vowel is not None:
            self.vowel_dur = None
            self._vowel_frames = max(1, int(round(0.5 * sample_rate)))
        else:
            self.vowel_dur = None
            self._vowel_frames = 0

        formant_spec = VOWEL_FORMANTS[self.vowel]
        self._formant_spec_start = formant_spec
        self._formant_spec_end = VOWEL_FORMANTS[self.target_vowel] if self.target_vowel is not None else None
        self._formant_filters = []
        for f_hz, gain, q in formant_spec:
            w0 = 2.0 * math.pi * min(f_hz, 0.45 * sample_rate) / sample_rate
            alpha = math.sin(w0) / (2.0 * q)
            b0 = alpha * gain
            b1 = 0.0
            b2 = -alpha * gain
            a0 = 1.0 + alpha
            a1 = -2.0 * math.cos(w0)
            a2 = 1.0 - alpha
            self._formant_filters.append({
                "b0": b0 / a0, "b1": b1 / a0, "b2": b2 / a0,
                "a1": a1 / a0, "a2": a2 / a0,
                "x1": 0.0, "x2": 0.0, "y1": 0.0, "y2": 0.0,
            })
        self._formant_gain = _calc_vowel_gain(
            self.vowel, self.freq, self._formant_filters, sample_rate
        )
        self._formant_gain_start = self._formant_gain
        self._vowel_env_pts: Optional[List[Tuple[float, List[Tuple[float, float, float]], float]]] = None
        if vowel_env is not None and len(vowel_env) > 0:
            v_pts: List[Tuple[float, List[Tuple[float, float, float]], float]] = []
            gain_cache: Dict[str, float] = {self.vowel: self._formant_gain}
            for t_sec, vw_raw in vowel_env:
                vw = _strip_colon(vw_raw).lower()
                if vw not in VOWEL_FORMANTS:
                    raise ValueError(
                        f"Unknown vowel {vw_raw!r}. Valid vowels: {sorted(VOWEL_FORMANTS)}"
                    )
                t_frame = max(0.0, float(t_sec) * sample_rate)
                spec_v = VOWEL_FORMANTS[vw]
                if vw not in gain_cache:
                    gain_cache[vw] = _calc_vowel_gain(vw, self.freq, None, sample_rate)
                v_pts.append((t_frame, spec_v, gain_cache[vw]))
            self._vowel_env_pts = v_pts
            self._formant_gain_end = v_pts[-1][2]
            self._has_vowel_morph = len(v_pts) > 1
        elif self.target_vowel is not None and self.target_vowel != self.vowel:
            self._formant_gain_end = _calc_vowel_gain(
                self.target_vowel, self.freq, None, sample_rate
            )
            self._has_vowel_morph = True
        else:
            self._formant_gain_end = self._formant_gain
            self._has_vowel_morph = False
        self._formant_pos = 0

        # Additive / modal synthesis configuration
        self.ratios: Optional[Tuple[float, ...]] = _parse_additive_ratios(ratios)
        self.partial_decay: Union[float, Tuple[float, ...]] = _parse_additive_partial_decay(partial_decay)
        if partials == _DEFAULT_PARTIALS and self.ratios is not None and len(self.ratios) != len(_DEFAULT_PARTIALS):
            self.partials: Tuple[float, ...] = tuple(1.0 / (i + 1) for i in range(len(self.ratios)))
        elif (
            partials == _DEFAULT_PARTIALS
            and self.ratios is None
            and isinstance(self.partial_decay, tuple)
            and len(self.partial_decay) != len(_DEFAULT_PARTIALS)
        ):
            self.partials = tuple(1.0 / (i + 1) for i in range(len(self.partial_decay)))
        else:
            self.partials = _parse_additive_partials(partials)

        if self.ratios is not None and len(self.ratios) != len(self.partials):
            raise ValueError(
                f"ratios length ({len(self.ratios)}) must match partials length ({len(self.partials)})"
            )
        if isinstance(self.partial_decay, tuple) and len(self.partial_decay) != len(self.partials):
            raise ValueError(
                f"partial_decay length ({len(self.partial_decay)}) must match partials length ({len(self.partials)})"
            )

        if isinstance(inharmonicity, bool) or not isinstance(inharmonicity, (int, float)):
            raise ValueError(f"inharmonicity must be a finite number >= 0.0, got {inharmonicity!r}")
        inharm = float(inharmonicity)
        if not math.isfinite(inharm) or inharm < 0.0:
            raise ValueError(f"inharmonicity must be >= 0.0, got {inharmonicity!r}")
        self.inharmonicity: float = inharm

        nyquist_limit = 0.45 * sample_rate
        active_partials: List[Tuple[int, float, float, float]] = []
        for idx_p, w in enumerate(self.partials):
            if w <= 0.0:
                continue
            p_num = idx_p + 1
            base_r = self.ratios[idx_p] if self.ratios is not None else float(p_num)
            ratio = base_r * math.sqrt(1.0 + self.inharmonicity * base_r * base_r)
            alpha_p = (
                self.partial_decay[idx_p]
                if isinstance(self.partial_decay, tuple)
                else (self.partial_decay * p_num)
            )
            if self.freq * ratio < nyquist_limit:
                active_partials.append((p_num, w, ratio, alpha_p))

        if not active_partials:
            # Fallback to fundamental if all requested partials exceed Nyquist
            fallback_alpha = (
                self.partial_decay[0]
                if isinstance(self.partial_decay, tuple)
                else float(self.partial_decay)
            )
            active_partials = [(1, 1.0, 1.0, fallback_alpha)]

        # Normalize weights by L2 norm (RMS) so any partial combination matches sine RMS energy
        energy = sum(w * w for _, w, _, _ in active_partials)
        inv_norm = (1.0 / math.sqrt(energy)) if energy > 0.0 else 1.0
        num_active = len(active_partials)
        self._add_pnums: Tuple[int, ...] = tuple(p_num for p_num, _, _, _ in active_partials)
        self._add_weights: Tuple[float, ...] = tuple(w * inv_norm for _, w, _, _ in active_partials)
        self._add_ratios: Tuple[float, ...] = tuple(ratio for _, _, ratio, _ in active_partials)
        self._add_alphas: Tuple[float, ...] = tuple(alpha_p for _, _, _, alpha_p in active_partials)
        self._has_add_decay: bool = any(a > 0.0 for a in self._add_alphas)
        # Deterministic Schroeder initial phases minimize crest factor without affecting spectrum
        self._add_phases: List[float] = [
            ((k * (k + 1)) / (2.0 * num_active)) % 1.0 if num_active > 1 else 0.0
            for k in range(num_active)
        ]
        self._add_frame: int = 0

        # Piano (stiff-string modal bank + unison strings + two-stage decay + hammer noise)
        if isinstance(brightness, bool) or not isinstance(brightness, (int, float)):
            raise ValueError(f"brightness must be a finite number in [0.0, 1.0], got {brightness!r}")
        bright_val = float(brightness)
        if not math.isfinite(bright_val) or bright_val < 0.0 or bright_val > 1.0:
            raise ValueError(f"brightness must be between 0.0 and 1.0, got {brightness!r}")
        self.brightness: float = bright_val

        if isinstance(velocity, bool) or not isinstance(velocity, (int, float)):
            raise ValueError(f"velocity must be a finite number >= 0.0, got {velocity!r}")
        vel_val = float(velocity)
        if not math.isfinite(vel_val) or vel_val < 0.0:
            raise ValueError(f"velocity must be >= 0.0, got {velocity!r}")
        self.velocity: float = vel_val

        if self.kind == "piano":
            vel_norm = max(0.0, min(1.0, self.velocity / 0.85))
            b_eff = max(0.05, min(1.0, 0.55 * self.brightness + 0.45 * vel_norm))
            self._piano_effective_brightness: float = b_eff

            # Stiff-string inharmonicity coefficient B(f0), higher in treble and low bass
            b_inharm = min(0.02, 0.00012 + 0.00045 * ((self.freq / 440.0) ** 1.6))
            self._piano_inharmonicity: float = b_inharm

            # Frequency-capped partial count (up to ~5 kHz or Nyquist, minimum 3 partials in high treble)
            cutoff_freq = min(nyquist_limit, max(5000.0, 3.5 * self.freq))
            max_h = max(1, min(192, int(cutoff_freq / (self.freq * math.sqrt(1.0 + 144.0 * b_inharm)))))
            self._piano_max_harmonics: int = max_h

            # Register decay scale: bass sustains longer, treble decays faster
            reg_scale = max(0.45, min(3.2, (self.freq / 261.6256) ** 0.50))
            tilt = 2.4 - 1.75 * b_eff
            f_hammer = (900.0 + 2600.0 * b_eff) * max(0.60, (self.freq / 130.8128) ** 0.40)

            # Detuned unison strings on n=1 (3 strings) and n=2 (2 strings)
            df1_hz = min(0.55, max(0.18, self.freq * ((2.0 ** (1.5 / 1200.0)) - 1.0)))
            df2_hz = min(0.75, max(0.25, self.freq * ((2.0 ** (1.2 / 1200.0)) - 1.0)))
            df1_ratio = df1_hz / self.freq
            df2_ratio = df2_hz / self.freq

            piano_modes: List[Tuple[int, float, float, float, float, float]] = []
            for h_num in range(1, max_h + 1):
                h_inh = min(h_num, 12)
                base_ratio = h_num * math.sqrt(1.0 + b_inharm * h_inh * h_inh)
                fh = self.freq * base_ratio
                if fh >= nyquist_limit and h_num > 1:
                    continue
                w_h = (h_num ** (-tilt)) / (1.0 + (fh / f_hammer) ** 2)
                if w_h < 0.002 and h_num < max_h:
                    continue
                r_fast = 7.5 * reg_scale * (1.0 + 0.35 * (h_num - 1))
                r_slow = 0.26 * (reg_scale ** 1.35) * (1.0 + 0.30 * (h_num - 1))
                base_phase = (((h_num * 2654435761) ^ (h_num * h_num * 2246822519)) & 0xFFFFFFFF) / 4294967296.0
                if h_num == 1:
                    # Quadrature side-string phases (+0.25, +0.75) bloom after onset without raising t=0 peak
                    unisons = (
                        (-df1_ratio, 0.25, (base_phase + 0.25) % 1.0),
                        (0.0, 0.92, base_phase),
                        (df1_ratio, 0.25, (base_phase + 0.75) % 1.0),
                    )
                elif h_num == 2:
                    unisons = (
                        (-df2_ratio, 0.88, base_phase),
                        (df2_ratio, 0.35, (base_phase + 0.25) % 1.0),
                    )
                else:
                    unisons = ((0.0, 1.0, base_phase),)
                for dr, sub_w, ph in unisons:
                    ratio = max(0.1, base_ratio + dr)
                    if self.freq * ratio < nyquist_limit or not piano_modes:
                        piano_modes.append((h_num, w_h * sub_w, ratio, r_fast, r_slow, ph))

            # Normalize by initial effective harmonic energy
            p_energy = sum(w * w for _, w, _, _, _, _ in piano_modes)
            inv_p_norm = (1.0 / math.sqrt(p_energy)) if p_energy > 0.0 else 1.0
            # Compensate for two-stage decay over note duration so C3 and C5 match sine RMS within ±1.5 dB
            piano_gain = 1.24 * (reg_scale ** 0.12)
            a_fast = 0.34
            a_slow = 0.66
            self._piano_hnums: Tuple[int, ...] = tuple(h for h, _, _, _, _, _ in piano_modes)
            self._piano_ratios: Tuple[float, ...] = tuple(r for _, _, r, _, _, _ in piano_modes)
            self._piano_w_fast: Tuple[float, ...] = tuple(
                w * inv_p_norm * piano_gain * a_fast for _, w, _, _, _, _ in piano_modes
            )
            self._piano_w_slow: Tuple[float, ...] = tuple(
                w * inv_p_norm * piano_gain * a_slow for _, w, _, _, _, _ in piano_modes
            )
            self._piano_r_fast: Tuple[float, ...] = tuple(rf for _, _, _, rf, _, _ in piano_modes)
            self._piano_r_slow: Tuple[float, ...] = tuple(rs for _, _, _, _, rs, _ in piano_modes)
            self._piano_phases: List[float] = [ph for _, _, _, _, _, ph in piano_modes]
            self._piano_ratios_arr = np.asarray(self._piano_ratios, dtype=np.float64)[:, None]
            self._piano_w_fast_arr = np.asarray(self._piano_w_fast, dtype=np.float64)[:, None]
            self._piano_w_slow_arr = np.asarray(self._piano_w_slow, dtype=np.float64)[:, None]
            self._piano_r_fast_arr = np.asarray(self._piano_r_fast, dtype=np.float64)[:, None]
            self._piano_r_slow_arr = np.asarray(self._piano_r_slow, dtype=np.float64)[:, None]

            # Hammer-noise transient (~14 ms filtered noise burst at onset)
            self._piano_rng = random.Random(seed ^ 0x5049414E)
            self._piano_hammer_frames: int = int(round(0.014 * sample_rate))
            hammer_cutoff = min(
                0.42 * sample_rate,
                (900.0 + 3800.0 * b_eff) * ((self.freq / 261.6256) ** 0.45),
            )
            self._piano_hammer_alpha: float = 1.0 - math.exp(-_TWO_PI * hammer_cutoff / sample_rate)
            self._piano_hammer_env: float = 0.14 * (0.45 + 0.55 * b_eff) * min(1.0, (self.freq / 261.6256) ** 0.50)
            self._piano_hammer_step: float = math.exp(-260.0 / sample_rate)
            self._piano_hammer_lp: float = 0.0
        else:
            self._piano_hnums = ()
            self._piano_ratios = ()
            self._piano_w_fast = ()
            self._piano_w_slow = ()
            self._piano_r_fast = ()
            self._piano_r_slow = ()
            self._piano_phases = []
        self._piano_frame: int = 0

        # Excitation noise configuration (breath / bow rosin / blat)
        if isinstance(noise, bool) or not isinstance(noise, (int, float)):
            raise ValueError(f"noise must be a finite number in [0.0, 1.0], got {noise!r}")
        noise_val = float(noise)
        if not math.isfinite(noise_val) or noise_val < 0.0 or noise_val > 1.0:
            raise ValueError(f"noise must be between 0.0 and 1.0, got {noise!r}")
        self.noise: float = noise_val

        if noise_cutoff is not None:
            nc_hz = _parse_osc_cutoff_hz(noise_cutoff)
            if not math.isfinite(nc_hz) or nc_hz <= 0.0:
                raise ValueError(f"noise_cutoff must be > 0.0 Hz, got {noise_cutoff!r}")
            self.noise_cutoff: Optional[float] = nc_hz
            exc_fc = max(20.0, min(0.45 * sample_rate, nc_hz))
        else:
            self.noise_cutoff = None
            exc_fc = max(800.0, min(0.45 * sample_rate, self.freq * 4.0))

        self._exc_rng = random.Random(seed ^ 0x5A17C3)
        self._exc_lp: float = 0.0
        self._exc_pos: int = 0
        self._exc_alpha: float = 1.0 - math.exp(-_TWO_PI * exc_fc / sample_rate)
        self._exc_norm: float = min(
            3.5,
            1.0 / math.sqrt(max(0.05, self._exc_alpha / max(1e-6, 2.0 - self._exc_alpha))),
        )
        att_s = max(0.0, float(attack_sec)) if math.isfinite(float(attack_sec)) else 0.01
        self._exc_att_frames: int = max(1, int(round(att_s * sample_rate)))
        self._exc_tau_frames: int = max(int(0.06 * sample_rate), self._exc_att_frames)

        # Fixed body-resonance filter configuration
        if body is not None:
            if not isinstance(body, str) or _strip_colon(body).lower() not in BODY_PROFILES:
                raise ValueError(
                    f"Unknown body profile {body!r}. Valid profiles: {sorted(BODY_PROFILES)}"
                )
            b_prof = _strip_colon(body).lower()
            self.body: Optional[str] = b_prof
            self._body_filters: List[Dict[str, float]] = []
            for f_hz, gain_b, q_b in BODY_PROFILES[b_prof]:
                w0_b = 2.0 * math.pi * min(f_hz, 0.45 * sample_rate) / sample_rate
                alpha_b = math.sin(w0_b) / (2.0 * q_b)
                b0_b = alpha_b * gain_b
                b2_b = -alpha_b * gain_b
                a0_b = 1.0 + alpha_b
                a1_b = -2.0 * math.cos(w0_b)
                a2_b = 1.0 - alpha_b
                self._body_filters.append({
                    "b0": b0_b / a0_b, "b1": 0.0, "b2": b2_b / a0_b,
                    "a1": a1_b / a0_b, "a2": a2_b / a0_b,
                    "x1": 0.0, "x2": 0.0, "y1": 0.0, "y2": 0.0,
                })
            self._body_gain: float = _calc_body_gain(
                b_prof, self.freq, self._body_filters, sample_rate
            )
            self._body_env_pts: Optional[List[Tuple[float, float, float]]] = None
            if self.kind == "formant":
                self._body_dry_scale, self._body_wet_scale = _calc_formant_body_scales(
                    self._body_filters,
                    self.freq,
                    self.vowel,
                    self._formant_filters,
                    self._formant_gain,
                    sample_rate,
                )
                self._body_dry_start = self._body_dry_scale
                self._body_wet_start = self._body_wet_scale
                if self._vowel_env_pts is not None and vowel_env is not None and len(vowel_env) > 1:
                    b_cache: Dict[str, Tuple[float, float]] = {
                        self.vowel: (self._body_dry_scale, self._body_wet_scale)
                    }
                    b_pts: List[Tuple[float, float, float]] = []
                    for (_, vw_raw), (t_frame, _, g_v) in zip(vowel_env, self._vowel_env_pts):
                        vw = _strip_colon(vw_raw).lower()
                        if vw not in b_cache:
                            b_cache[vw] = _calc_formant_body_scales(
                                self._body_filters,
                                self.freq,
                                vw,
                                None,
                                g_v,
                                sample_rate,
                            )
                        bd, bw = b_cache[vw]
                        b_pts.append((t_frame, bd, bw))
                    self._body_env_pts = b_pts
                    self._body_dry_end = b_pts[-1][1]
                    self._body_wet_end = b_pts[-1][2]
                elif self._has_vowel_morph and self.target_vowel is not None:
                    self._body_dry_end, self._body_wet_end = _calc_formant_body_scales(
                        self._body_filters,
                        self.freq,
                        self.target_vowel,
                        None,
                        self._formant_gain_end,
                        sample_rate,
                    )
                else:
                    self._body_dry_end = self._body_dry_scale
                    self._body_wet_end = self._body_wet_scale
            else:
                self._body_dry_scale = 0.35
                self._body_wet_scale = 0.65 * self._body_gain
                self._body_dry_start = self._body_dry_scale
                self._body_wet_start = self._body_wet_scale
                self._body_dry_end = self._body_dry_scale
                self._body_wet_end = self._body_wet_scale
        else:
            self.body = None
            self._body_filters = []
            self._body_gain = 1.0
            self._body_dry_scale = 0.35
            self._body_wet_scale = 0.65
            self._body_dry_start = 0.35
            self._body_wet_start = 0.65
            self._body_dry_end = 0.35
            self._body_wet_end = 0.65
            self._body_env_pts = None
        self._body_pos: int = 0

    def _ensure_exc_filter_tables(self) -> Tuple[Any, Any]:
        tables = getattr(self, "_exc_lp_tables", None)
        if tables is None:
            b = 1.0 - self._exc_alpha
            exps = np.arange(1, 257, dtype=np.float64)
            b_pows = b ** exps
            b_inv = 1.0 / b_pows
            tables = (b_pows, b_inv)
            self._exc_lp_tables = tables
        return tables

    def _apply_excitation_noise_np(self, samples: Any, n: int) -> Any:
        if n <= 0:
            return samples
        rnd = self._exc_rng.random
        raw = np.array([rnd() for _ in range(n)], dtype=np.float64)
        raw *= 2.0
        raw -= 1.0
        alpha = self._exc_alpha
        s = self._exc_lp
        if alpha >= 1.0:
            lp_arr = raw
            self._exc_lp = float(raw[-1])
        elif alpha <= 0.0:
            lp_arr = np.full(n, s, dtype=np.float64)
        else:
            b_pows, b_inv = self._ensure_exc_filter_tables()
            ax = alpha * raw
            chunk = 256
            if n >= chunk and (n % chunk) == 0:
                num_c = n // chunk
                ax_c = ax.reshape(num_c, chunk)
                F = np.cumsum(ax_c * b_inv[None, :], axis=1) * b_pows[None, :]
                b_end = float(b_pows[-1])
                f_ends = F[:, -1].tolist()
                s_inits = [0.0] * num_c
                for c in range(num_c):
                    s_inits[c] = s
                    s = s * b_end + f_ends[c]
                lp_arr = (np.asarray(s_inits, dtype=np.float64)[:, None] * b_pows[None, :] + F).reshape(n)
            else:
                lp_arr = np.empty(n, dtype=np.float64)
                idx = 0
                while idx < n:
                    m = min(chunk, n - idx)
                    bp = b_pows[:m]
                    bi = b_inv[:m]
                    y = (s + np.cumsum(ax[idx:idx + m] * bi)) * bp
                    s = float(y[-1])
                    lp_arr[idx:idx + m] = y
                    idx += m
            self._exc_lp = float(s)

        pos = self._exc_pos
        self._exc_pos = pos + n
        att_f = self._exc_att_frames
        tau_f = float(self._exc_tau_frames)
        inv_tau = 1.0 / tau_f
        n_mix = self.noise
        dry_scale = 1.0 - 0.35 * n_mix
        wet_scale = n_mix * self._exc_norm

        if pos > att_f:
            if (pos - att_f) >= 38.0 * tau_f:
                return dry_scale * samples + (wet_scale * 0.25) * lp_arr
            k_rel = np.arange(pos - att_f, pos + n - att_f, dtype=np.float64)
            env = 0.25 + 0.75 * np.exp(-k_rel * inv_tau)
            return dry_scale * samples + (wet_scale * env) * lp_arr
        elif pos + n - 1 <= att_f:
            return dry_scale * samples + wet_scale * lp_arr
        else:
            k = np.arange(pos, pos + n, dtype=np.float64)
            env = np.where(
                k <= att_f,
                1.0,
                0.25 + 0.75 * np.exp(-np.maximum(0.0, k - att_f) * inv_tau),
            )
            return dry_scale * samples + (wet_scale * env) * lp_arr

    def _apply_excitation_noise_list(self, samples: List[float], n: int) -> List[float]:
        if n <= 0:
            return samples
        arr = np.asarray(samples[:n], dtype=np.float64)
        res = self._apply_excitation_noise_np(arr, n).tolist()
        samples[:n] = res
        return samples

    def _apply_body_filter_np(self, x_arr: Any, n: int) -> Any:
        if n <= 0:
            return x_arr
        flts = self._body_filters
        if not flts:
            self._body_pos += n
            return x_arr

        x1 = flts[0]["x1"]
        x2 = flts[0]["x2"]
        if n == 1:
            u = np.array([x_arr[0] - x2], dtype=np.float64)
            new_x1, new_x2 = float(x_arr[0]), x1
        else:
            u = np.empty(n, dtype=np.float64)
            u[0] = x_arr[0] - x2
            u[1] = x_arr[1] - x1
            if n > 2:
                u[2:] = x_arr[2:] - x_arr[:-2]
            new_x1, new_x2 = float(x_arr[-1]), float(x_arr[-2])

        chunk = 512
        body_lam = getattr(self, "_body_lam", None)
        if body_lam is None:
            b0_arr = np.array([f["b0"] for f in flts], dtype=np.float64)
            a1_arr = np.array([f["a1"] for f in flts], dtype=np.float64)
            a2_arr = np.array([f["a2"] for f in flts], dtype=np.float64)
            disc = np.maximum(1e-30, 4.0 * a2_arr - a1_arr * a1_arr)
            lam = (-a1_arr + 1j * np.sqrt(disc)) * 0.5
            lam_conj = np.conj(lam)
            inv_imag = 1.0 / lam.imag
            c_mult = 1.0 - 1j * (lam.real * inv_imag)
            exps = np.arange(1, chunk + 1, dtype=np.float64)[None, :]
            w_pows = lam[:, None] ** exps
            w_inv = 1.0 / w_pows
            body_lam = (b0_arr, lam, lam_conj, inv_imag, c_mult, w_pows, w_inv)
            self._body_lam = body_lam
        else:
            b0_arr, lam, lam_conj, inv_imag, c_mult, w_pows, w_inv = body_lam

        num_f = len(flts)
        y1_arr = np.array([f["y1"] for f in flts], dtype=np.float64)
        y2_arr = np.array([f["y2"] for f in flts], dtype=np.float64)
        z_state = y1_arr - lam_conj * y2_arr

        u_scaled = b0_arr[:, None] * u[None, :]
        if n >= chunk and (n % chunk) == 0:
            num_c = n // chunk
            u_c = u_scaled.reshape(num_f, num_c, chunk)
            F = np.cumsum(u_c * w_inv[:, None, :], axis=2) * w_pows[:, None, :]
            w_end = w_pows[:, -1]
            F_end = F[:, :, -1]
            z_inits = np.empty((num_f, num_c), dtype=np.complex128)
            for c in range(num_c):
                z_inits[:, c] = z_state
                z_state = z_state * w_end + F_end[:, c]
            Z = z_inits[:, :, None] * w_pows[:, None, :] + F
            wet = (Z * c_mult[:, None, None]).real.sum(axis=0).reshape(n)
        else:
            wet = np.empty(n, dtype=np.float64)
            idx = 0
            while idx < n:
                m = min(chunk, n - idx)
                wp = w_pows[:, :m]
                wi = w_inv[:, :m]
                z = (z_state[:, None] + np.cumsum(u_scaled[:, idx:idx + m] * wi, axis=1)) * wp
                z_state = z[:, -1]
                wet[idx:idx + m] = (z * c_mult[:, None]).real.sum(axis=0)
                idx += m

        final_y2 = z_state.imag * inv_imag
        final_y1 = z_state.real + lam.real * final_y2
        for k, flt in enumerate(flts):
            flt["x1"], flt["x2"] = new_x1, new_x2
            flt["y1"], flt["y2"] = float(final_y1[k]), float(final_y2[k])

        knee = 1.05
        room = 0.25
        pos = self._body_pos
        self._body_pos = pos + n

        if not self._has_vowel_morph:
            out = self._body_dry_scale * x_arr + self._body_wet_scale * wet
        elif self._body_env_pts is not None:
            b_pts = self._body_env_pts
            f_idx = np.arange(pos, pos + n, dtype=np.float64)
            pt_t = np.array([p[0] for p in b_pts], dtype=np.float64)
            pt_d = np.array([p[1] for p in b_pts], dtype=np.float64)
            pt_w = np.array([p[2] for p in b_pts], dtype=np.float64)
            seg = np.clip(np.searchsorted(pt_t, f_idx, side="right") - 1, 0, len(b_pts) - 2)
            t0 = pt_t[seg]
            t1 = pt_t[seg + 1]
            dt = t1 - t0
            frac = np.where(dt <= 0.0, 1.0, (f_idx - t0) / np.where(dt <= 0.0, 1.0, dt))
            d_cur = pt_d[seg] + frac * (pt_d[seg + 1] - pt_d[seg])
            w_cur = pt_w[seg] + frac * (pt_w[seg + 1] - pt_w[seg])
            le_first = f_idx <= pt_t[0]
            ge_last = f_idx >= pt_t[-1]
            if np.any(le_first):
                seg_le = np.clip(np.searchsorted(pt_t, f_idx[le_first], side="right") - 1, 0, len(b_pts) - 1)
                d_cur[le_first] = pt_d[seg_le]
                w_cur[le_first] = pt_w[seg_le]
            if np.any(ge_last):
                d_cur[ge_last] = pt_d[-1]
                w_cur[ge_last] = pt_w[-1]
            out = d_cur * x_arr + w_cur * wet
        else:
            v_frames = float(max(1, self._vowel_frames))
            t = np.minimum(1.0, np.arange(pos, pos + n, dtype=np.float64) / v_frames)
            d_s = self._body_dry_start
            w_s = self._body_wet_start
            out = (d_s + t * (self._body_dry_end - d_s)) * x_arr + (w_s + t * (self._body_wet_end - w_s)) * wet

        a = np.abs(out)
        mask = a > knee
        if np.any(mask):
            out[mask] = np.copysign(knee + room * np.tanh((a[mask] - knee) / room), out[mask])
        return out

    def _apply_body_filter_list(self, samples: Sequence[float], n: int) -> List[float]:
        if n <= 0:
            return []
        arr = np.asarray(samples[:n], dtype=np.float64)
        return self._apply_body_filter_np(arr, n).tolist()

    def render(self, n: int) -> List[float]:
        """Returns the next n samples, continuing from the previous call."""
        if n <= 0:
            return []
        return self.render_array(n).tolist()

    def render_array(self, n: int):
        """Like `render`, but vectorized with numpy and returning an ndarray."""
        if n <= 0:
            return np.zeros(0)
        out = getattr(self, "_np_" + self.kind)(n)
        if self.noise > 0.0:
            out = self._apply_excitation_noise_np(out, n)
        if self.body is not None:
            out = self._apply_body_filter_np(out, n)
        return out

    def advance_frames(self, n: int) -> None:
        """Advances oscillator phase and frame counters by `n` frames without generating audio."""
        if n <= 0:
            return
        k = self.kind
        if k in ("sine", "saw", "square", "tri"):
            if not (self._has_slide or self.has_vibrato):
                self.phase = float((self.phase + self.dt * n) % 1.0)
            else:
                dts = self._get_dt_array(n)
                self.phase = float((self.phase + np.cumsum(dts)[-1]) % 1.0)
        elif k == "dsaw":
            r1 = 2.0 ** (-self.detune / 2400.0)
            r2 = 2.0 ** (self.detune / 2400.0)
            if not (self._has_slide or self.has_vibrato):
                dt1 = self.dt * r1
                dt2 = self.dt * r2
                self.phase = float((self.phase + dt1 * n) % 1.0)
                self._phase2 = float((self._phase2 + dt2 * n) % 1.0)
            else:
                dts = self._get_dt_array(n)
                self.phase = float((self.phase + np.cumsum(dts * r1)[-1]) % 1.0)
                self._phase2 = float((self._phase2 + np.cumsum(dts * r2)[-1]) % 1.0)
        elif k == "fm":
            if not (self._has_slide or self.has_vibrato):
                self.phase = float((self.phase + self.dt * n) % 1.0)
                self._phase2 = float((self._phase2 + (self.dt * self.mod_ratio) * n) % 1.0)
            else:
                dts = self._get_dt_array(n)
                self.phase = float((self.phase + np.cumsum(dts)[-1]) % 1.0)
                self._phase2 = float((self._phase2 + np.cumsum(dts * self.mod_ratio)[-1]) % 1.0)
            if self.mod_index_peak is not None:
                self._mod_frame += n
        elif k == "additive":
            if not (self._has_slide or self.has_vibrato):
                self._add_phases = [
                    float((ph + (self.dt * r) * n) % 1.0)
                    for ph, r in zip(self._add_phases, self._add_ratios)
                ]
                self.phase = float((self.phase + self.dt * n) % 1.0)
            else:
                dts = self._get_dt_array(n)
                s = float(np.cumsum(dts)[-1])
                self._add_phases = [
                    float((ph + r * s) % 1.0)
                    for ph, r in zip(self._add_phases, self._add_ratios)
                ]
                self.phase = float((self.phase + s) % 1.0)
                self.dt = float(dts[-1])
            self._add_frame += n
        elif k == "piano":
            if not (self._has_slide or self.has_vibrato):
                self._piano_phases = [
                    float((ph + (self.dt * r) * n) % 1.0)
                    for ph, r in zip(self._piano_phases, self._piano_ratios)
                ]
                self.phase = float((self.phase + self.dt * n) % 1.0)
            else:
                dts = self._get_dt_array(n)
                s = float(np.cumsum(dts)[-1])
                self._piano_phases = [
                    float((ph + r * s) % 1.0)
                    for ph, r in zip(self._piano_phases, self._piano_ratios)
                ]
                self.phase = float((self.phase + s) % 1.0)
                self.dt = float(dts[-1])
            if self._piano_frame < self._piano_hammer_frames:
                rem = min(n, self._piano_hammer_frames - self._piano_frame)
                self._add_piano_hammer([0.0] * rem, self._piano_frame, rem)
            self._piano_frame += n
        elif k == "formant":
            if not (self._has_slide or self.has_vibrato):
                self.phase = float((self.phase + self.dt * n) % 1.0)
            else:
                dts = self._get_dt_array(n)
                self.phase = float((self.phase + np.cumsum(dts)[-1]) % 1.0)
            self._formant_pos += n
        else:
            self.render_array(n)
            return
        if self.noise > 0.0:
            rnd = self._exc_rng.random
            lp = self._exc_lp
            alpha = self._exc_alpha
            for _ in range(n):
                lp += alpha * (2.0 * rnd() - 1.0 - lp)
            self._exc_lp = lp
            self._exc_pos += n
        if self.body is not None:
            self._body_pos += n

    def _ramp(self, start: float, step: float, n: int):
        """Phases of the next n samples wrapped to [0, 1), and the phase after them."""
        p = start + step * np.arange(n)
        return p % 1.0, (start + step * n) % 1.0

    def _ramp_dts(self, start: float, dts):
        """Phases of the next n samples with varying dts, wrapped to [0, 1), and next phase."""
        cum = np.cumsum(dts)
        p = np.empty_like(dts)
        p[0] = start % 1.0
        if len(dts) > 1:
            p[1:] = (start + cum[:-1]) % 1.0
        next_phase = (start + cum[-1]) % 1.0
        return p, next_phase

    def _eval_freq_env_list(self, f_start: int, n: int) -> List[float]:
        pts = self._freq_env_frames
        assert pts is not None
        num_pts = len(pts)
        if num_pts == 1:
            return [pts[0][1]] * n
        out = [0.0] * n
        seg = 0
        t_first = pts[0][0]
        t_last, f_last = pts[-1]
        for i in range(n):
            f_idx = float(f_start + i)
            if f_idx <= t_first:
                while seg + 1 < num_pts and pts[seg + 1][0] <= f_idx:
                    seg += 1
                out[i] = pts[seg][1]
            elif f_idx >= t_last:
                out[i] = f_last
            else:
                while seg + 1 < num_pts and pts[seg + 1][0] <= f_idx:
                    seg += 1
                t0, f0 = pts[seg]
                t1, f1 = pts[seg + 1]
                if t1 <= t0 or abs(f1 - f0) <= 1e-12:
                    out[i] = f1
                else:
                    frac = (f_idx - t0) / (t1 - t0)
                    out[i] = f0 * ((f1 / f0) ** frac)
        return out

    def _get_dt_array(self, n: int):
        idx = self._frame_index + np.arange(n)
        if self._freq_env_frames is not None:
            freqs = np.asarray(self._eval_freq_env_list(self._frame_index, n), dtype=np.float64)
        elif self._has_slide:
            r = self.target_freq / self.freq
            freqs = np.where(
                idx < self.slide_frames,
                self.freq * (r ** (idx / float(self.slide_frames))),
                self.target_freq,
            )
        else:
            freqs = np.full(n, self.freq, dtype=np.float64)

        if self.has_vibrato:
            v_idx = self._vibrato_frame + np.arange(n)
            v_phase = self._vibrato_phase + (self.vibrato_rate / self.sample_rate) * np.arange(n)
            del_f = self.vibrato_delay_frames
            ons_f = self.vibrato_onset_frames
            if ons_f > 0:
                env = np.clip((v_idx - del_f) / float(ons_f), 0.0, 1.0)
            else:
                env = np.where(v_idx >= del_f, 1.0, 0.0)
            mod_semi = env * self.vibrato_depth * np.sin(_TWO_PI * v_phase)
            freqs = freqs * (2.0 ** (mod_semi / 12.0))
            self._vibrato_frame += n
            self._vibrato_phase = (self._vibrato_phase + n * (self.vibrato_rate / self.sample_rate)) % 1.0

        dts = freqs / self.sample_rate
        self._frame_index += n
        if self._freq_env_frames is not None:
            if self._frame_index > self._freq_env_frames[-1][0]:
                self._has_slide = False
                self.freq = self.target_freq
                self.dt = self._target_dt
        elif self._has_slide and self._frame_index >= self.slide_frames:
            self._has_slide = False
            self.freq = self.target_freq
            self.dt = self._target_dt
        return dts

    def _np_sine(self, n: int):
        if not (self._has_slide or self.has_vibrato):
            p, self.phase = self._ramp(self.phase, self.dt, n)
            return np.sin(_TWO_PI * p)
        dts = self._get_dt_array(n)
        p, self.phase = self._ramp_dts(self.phase, dts)
        return np.sin(_TWO_PI * p)

    def _np_saw(self, n: int):
        if not (self._has_slide or self.has_vibrato):
            p, self.phase = self._ramp(self.phase, self.dt, n)
            return (2.0 * p - 1.0 - _polyblep_np(p, self.dt)) * 1.05
        dts = self._get_dt_array(n)
        p, self.phase = self._ramp_dts(self.phase, dts)
        return (2.0 * p - 1.0 - _polyblep_np(p, dts)) * 1.05

    def _np_square(self, n: int):
        if not (self._has_slide or self.has_vibrato):
            p, self.phase = self._ramp(self.phase, self.dt, n)
            pw, dt = self.pulse_width, self.dt
            fall = p - pw
            fall += fall < 0.0
            return (np.where(p < pw, 1.0, -1.0) + _polyblep_np(p, dt) - _polyblep_np(fall, dt)) * 0.71
        dts = self._get_dt_array(n)
        p, self.phase = self._ramp_dts(self.phase, dts)
        pw = self.pulse_width
        fall = p - pw
        fall += fall < 0.0
        return (np.where(p < pw, 1.0, -1.0) + _polyblep_np(p, dts) - _polyblep_np(fall, dts)) * 0.71

    def _np_tri(self, n: int):
        if not (self._has_slide or self.has_vibrato):
            p, self.phase = self._ramp(self.phase, self.dt, n)
            return (1.0 - 2.0 * np.abs(2.0 * p - 1.0)) * 1.05
        dts = self._get_dt_array(n)
        p, self.phase = self._ramp_dts(self.phase, dts)
        return (1.0 - 2.0 * np.abs(2.0 * p - 1.0)) * 1.05

    def _np_dsaw(self, n: int):
        r1 = 2.0 ** (-self.detune / 2400.0)
        r2 = 2.0 ** (self.detune / 2400.0)
        if not (self._has_slide or self.has_vibrato):
            dt1 = self.dt * r1
            dt2 = self.dt * r2
            p1, self.phase = self._ramp(self.phase, dt1, n)
            p2, self._phase2 = self._ramp(self._phase2, dt2, n)
            s1 = 2.0 * p1 - 1.0 - _polyblep_np(p1, dt1)
            s2 = 2.0 * p2 - 1.0 - _polyblep_np(p2, dt2)
            return 0.745 * (s1 + s2)
        dts = self._get_dt_array(n)
        dt1 = dts * r1
        dt2 = dts * r2
        p1, self.phase = self._ramp_dts(self.phase, dt1)
        p2, self._phase2 = self._ramp_dts(self._phase2, dt2)
        s1 = 2.0 * p1 - 1.0 - _polyblep_np(p1, dt1)
        s2 = 2.0 * p2 - 1.0 - _polyblep_np(p2, dt2)
        return 0.745 * (s1 + s2)

    def _np_fm(self, n: int):
        if not (self._has_slide or self.has_vibrato):
            pc, self.phase = self._ramp(self.phase, self.dt, n)
            pm, self._phase2 = self._ramp(self._phase2, self.dt * self.mod_ratio, n)
        else:
            dts = self._get_dt_array(n)
            pc, self.phase = self._ramp_dts(self.phase, dts)
            pm, self._phase2 = self._ramp_dts(self._phase2, dts * self.mod_ratio)
        if self.mod_index_peak is not None:
            if self.mod_decay_frames > 0 and self._mod_frame < self.mod_decay_frames:
                m_idx = self._mod_frame + np.arange(n)
                t = np.clip(m_idx / float(self.mod_decay_frames), 0.0, 1.0)
                index = self.mod_index_peak + (self.mod_index - self.mod_index_peak) * t
            else:
                index = self.mod_index
            self._mod_frame += n
        else:
            index = self.mod_index
        return np.sin(_TWO_PI * pc + index * np.sin(_TWO_PI * pm))

    def _np_noise(self, n: int):
        if n <= 0:
            return np.empty(0, dtype=np.float64)
        return self._noise_rng.uniform(-1.0, 1.0, n)

    def _np_pink_noise(self, n: int):
        if n <= 0:
            return np.empty(0, dtype=np.float64)
        white = self._np_noise(n)
        b0, b1, b2, b3, b4, b5, b6 = (
            self._b0, self._b1, self._b2, self._b3, self._b4, self._b5, self._b6
        )
        chunk = _PINK_CHUNK
        num_c = n // chunk
        rem = n - num_c * chunk
        if num_c > 0:
            n_full = num_c * chunk
            w_c = white[:n_full].reshape(num_c, chunk)
            F_end = w_c @ _PINK_W_END
            p0, p1, p2, p3, p4, p5 = _PINK_P_END_TUP
            f0, f1, f2, f3, f4, f5 = (F_end[:, k].tolist() for k in range(6))
            s0 = [0.0] * num_c
            s1 = [0.0] * num_c
            s2 = [0.0] * num_c
            s3 = [0.0] * num_c
            s4 = [0.0] * num_c
            s5 = [0.0] * num_c
            for c in range(num_c):
                s0[c] = b0; b0 = b0 * p0 + f0[c]
                s1[c] = b1; b1 = b1 * p1 + f1[c]
                s2[c] = b2; b2 = b2 * p2 + f2[c]
                s3[c] = b3; b3 = b3 * p3 + f3[c]
                s4[c] = b4; b4 = b4 * p4 + f4[c]
                s5[c] = b5; b5 = b5 * p5 + f5[c]
            s_inits = np.array([s0, s1, s2, s3, s4, s5], dtype=np.float64).T
            B_full = (s_inits @ _PINK_P_POWS_OUT + w_c @ _PINK_T_MAT_OUT).reshape(n_full)
            if rem == 0:
                out = B_full
            else:
                out = np.empty(n, dtype=np.float64)
                out[:n_full] = B_full
                w_rem = white[n_full:]
                b_arr = np.array([b0, b1, b2, b3, b4, b5], dtype=np.float64)
                out[n_full:] = b_arr @ _PINK_P_POWS_OUT[:, :rem] + w_rem @ _PINK_T_MAT_OUT[:rem, :rem]
                b_end = b_arr * _PINK_P_POWS[:, rem - 1] + w_rem @ _PINK_W_END[chunk - rem :, :]
                b0, b1, b2, b3, b4, b5 = (float(b_end[k]) for k in range(6))
        else:
            w_rem = white
            b_arr = np.array([b0, b1, b2, b3, b4, b5], dtype=np.float64)
            out = b_arr @ _PINK_P_POWS_OUT[:, :rem] + w_rem @ _PINK_T_MAT_OUT[:rem, :rem]
            b_end = b_arr * _PINK_P_POWS[:, rem - 1] + w_rem @ _PINK_W_END[chunk - rem :, :]
            b0, b1, b2, b3, b4, b5 = (float(b_end[k]) for k in range(6))

        out[0] += b6 * 0.40
        if n > 1:
            out[1:] += white[:-1] * (0.115926 * 0.40)
        b6 = float(white[-1]) * 0.115926
        self._b0, self._b1, self._b2, self._b3, self._b4, self._b5, self._b6 = (
            b0, b1, b2, b3, b4, b5, b6
        )

        knee = 1.15
        room = 0.25
        a = np.abs(out)
        mask = a > knee
        if np.any(mask):
            out[mask] = np.copysign(knee + room * np.tanh((a[mask] - knee) / room), out[mask])
        return out

    def _render_pluck(self, n: int) -> List[float]:
        g = self._pluck_g
        b = self._pluck_b
        a = 1.0 - b
        last_s = self._pluck_last_out
        out = [0.0] * n
        knee = 1.15
        room = 0.25
        tanh = math.tanh
        if not self._pluck_modulated:
            buf = self._pluck_buf
            L = self._pluck_len
            ap_c = self._pluck_ap_c
            ap_x1 = self._pluck_ap_x1
            ap_y1 = self._pluck_ap_y1
            idx = self._pluck_idx
            for i in range(n):
                x = buf[idx]
                s = ap_c * (x - ap_y1) + ap_x1
                ap_x1 = x
                ap_y1 = s
                val = g * (a * s + b * last_s)
                last_s = s
                buf[idx] = val
                av = abs(val)
                if av > knee:
                    out[i] = (
                        (knee + room * tanh((av - knee) / room))
                        if val > 0.0
                        else -(knee + room * tanh((av - knee) / room))
                    )
                else:
                    out[i] = val
                idx = idx + 1 if idx + 1 < L else 0
            self._pluck_idx = idx
            self._pluck_last_out = last_s
            self._pluck_ap_x1 = ap_x1
            self._pluck_ap_y1 = ap_y1
            return out

        cbuf = self._pluck_cbuf
        cbuf_len = self._pluck_cbuf_len
        w_idx = self._pluck_w_idx
        dts = self._get_dt_array(n).tolist()
        max_d = float(cbuf_len - 4)
        flr = math.floor
        cos = math.cos
        sqrt = math.sqrt
        sr_f = float(self.sample_rate)
        max_freq = min(20000.0, 0.45 * sr_f)
        two_pi = 2.0 * math.pi
        t60 = self.pluck_decay
        raw_damp = self._pluck_raw_damp
        prev_dt = -1.0
        d_tot = 2.5
        for i in range(n):
            dt_i = dts[i]
            if dt_i != prev_dt:
                prev_dt = dt_i
                freq_i = dt_i * sr_f
                if freq_i < 20.0:
                    freq_i = 20.0
                elif freq_i > max_freq:
                    freq_i = max_freq
                if t60 is not None:
                    tpg = 0.001 ** (1.0 / (t60 * freq_i))
                else:
                    tpg = (raw_damp ** (220.0 / freq_i)) if raw_damp > 0.0 else 0.0
                if tpg > 0.99999:
                    tpg = 0.99999
                omc = 1.0 - cos(two_pi * freq_i / sr_f)
                if omc < 1e-12:
                    omc = 1e-12
                b_nom = 0.5 * ((220.0 / freq_i) ** 1.5) if freq_i > 220.0 else 0.5
                max_prod = 0.5 * (1.0 - tpg * tpg) / omc
                if 2.0 * b_nom * (1.0 - b_nom) > max_prod:
                    disc = 1.0 - 2.0 * max_prod
                    b = 0.5 * (1.0 - sqrt(disc if disc > 0.0 else 0.0))
                else:
                    b = b_nom
                a = 1.0 - b
                lp_sq = 1.0 - 2.0 * b * a * omc
                lp_gain = sqrt(lp_sq if lp_sq > 1e-12 else 1e-12)
                if tpg > 0.0:
                    g = tpg / lp_gain
                    if g > 0.99999:
                        g = 0.99999
                else:
                    g = 0.0
                d_tot = (1.0 / dt_i) - b if dt_i > 1e-9 else max_d
                if d_tot < 2.5:
                    d_tot = 2.5
                elif d_tot > max_d:
                    d_tot = max_d
            r_pos = w_idx - d_tot
            r_flr = flr(r_pos)
            f = r_pos - r_flr
            fm1 = f - 1.0
            fm2 = f - 2.0
            fp1 = f + 1.0
            xm1 = cbuf[(r_flr - 1) % cbuf_len]
            x0 = cbuf[r_flr % cbuf_len]
            x1 = cbuf[(r_flr + 1) % cbuf_len]
            x2 = cbuf[(r_flr + 2) % cbuf_len]
            s = (
                (-0.16666666666666666 * f * fm1 * fm2) * xm1
                + (0.5 * fp1 * fm1 * fm2) * x0
                + (-0.5 * fp1 * f * fm2) * x1
                + (0.16666666666666666 * fp1 * f * fm1) * x2
            )
            val = g * (a * s + b * last_s)
            last_s = s
            cbuf[w_idx] = val
            av = abs(val)
            if av > knee:
                out[i] = (
                    (knee + room * tanh((av - knee) / room))
                    if val > 0.0
                    else -(knee + room * tanh((av - knee) / room))
                )
            else:
                out[i] = val
            w_idx = w_idx + 1 if w_idx + 1 < cbuf_len else 0
        self._pluck_w_idx = w_idx
        self._pluck_last_out = last_s
        if n > 0:
            self.dt = dts[-1]
        return out

    def _np_pluck(self, n: int):
        res = self._render_pluck(n)
        return np.asarray(res, dtype=np.float64)

    def _filter_formants(self, x: Sequence[float]) -> Any:
        x_arr = x if isinstance(x, np.ndarray) else np.asarray(x, dtype=np.float64)
        n = len(x_arr)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        knee = 0.9375
        room = 0.3125
        flts = self._formant_filters

        pos = self._formant_pos
        is_morphing = self._has_vowel_morph
        if is_morphing:
            if self._vowel_env_pts is not None:
                if (pos >> 4) * 16.0 >= self._vowel_env_pts[-1][0]:
                    is_morphing = False
            else:
                if (pos >> 4) * 16.0 >= float(max(1, self._vowel_frames)):
                    is_morphing = False

        if not is_morphing:
            if self._has_vowel_morph and not getattr(self, "_formant_end_latched", False):
                sr = float(self.sample_rate)
                max_f = 0.45 * sr
                two_pi_sr = 2.0 * math.pi / sr
                if self._vowel_env_pts is not None:
                    _, end_spec, end_gain = self._vowel_env_pts[-1]
                else:
                    end_spec = (
                        self._formant_spec_end
                        if self._formant_spec_end is not None
                        else self._formant_spec_start
                    )
                    end_gain = self._formant_gain_end
                for k, (fh, fg, fq) in enumerate(end_spec):
                    w0 = two_pi_sr * min(fh, max_f)
                    al = math.sin(w0) / (2.0 * fq)
                    a0_inv = 1.0 / (1.0 + al)
                    b0 = (al * fg) * a0_inv
                    flts[k]["b0"] = b0
                    flts[k]["b2"] = -b0
                    flts[k]["a1"] = (-2.0 * math.cos(w0)) * a0_inv
                    flts[k]["a2"] = (1.0 - al) * a0_inv
                self._formant_gain = end_gain
                self._formant_end_latched = True
                if hasattr(self, "_formant_lam"):
                    delattr(self, "_formant_lam")

            x1 = flts[0]["x1"]
            x2 = flts[0]["x2"]
            if n == 1:
                u = np.array([x_arr[0] - x2], dtype=np.float64)
                new_x1, new_x2 = float(x_arr[0]), x1
            else:
                u = np.empty(n, dtype=np.float64)
                u[0] = x_arr[0] - x2
                u[1] = x_arr[1] - x1
                if n > 2:
                    u[2:] = x_arr[2:] - x_arr[:-2]
                new_x1, new_x2 = float(x_arr[-1]), float(x_arr[-2])

            chunk = 512
            formant_lam = getattr(self, "_formant_lam", None)
            if formant_lam is None:
                b0_arr = np.array([f["b0"] for f in flts], dtype=np.float64)
                a1_arr = np.array([f["a1"] for f in flts], dtype=np.float64)
                a2_arr = np.array([f["a2"] for f in flts], dtype=np.float64)
                disc = np.maximum(1e-30, 4.0 * a2_arr - a1_arr * a1_arr)
                lam = (-a1_arr + 1j * np.sqrt(disc)) * 0.5
                lam_conj = np.conj(lam)
                inv_imag = 1.0 / lam.imag
                c_mult = 1.0 - 1j * (lam.real * inv_imag)
                exps = np.arange(1, chunk + 1, dtype=np.float64)[None, :]
                w_pows = lam[:, None] ** exps
                w_inv = 1.0 / w_pows
                formant_lam = (b0_arr, lam, lam_conj, inv_imag, c_mult, w_pows, w_inv)
                self._formant_lam = formant_lam
            else:
                b0_arr, lam, lam_conj, inv_imag, c_mult, w_pows, w_inv = formant_lam

            y1_arr = np.array([f["y1"] for f in flts], dtype=np.float64)
            y2_arr = np.array([f["y2"] for f in flts], dtype=np.float64)
            z_state = y1_arr - lam_conj * y2_arr

            u_scaled = b0_arr[:, None] * u[None, :]
            if n >= chunk and (n % chunk) == 0:
                num_c = n // chunk
                u_c = u_scaled.reshape(3, num_c, chunk)
                F = np.cumsum(u_c * w_inv[:, None, :], axis=2) * w_pows[:, None, :]
                w_end = w_pows[:, -1]
                F_end = F[:, :, -1]
                z_inits = np.empty((3, num_c), dtype=np.complex128)
                for c in range(num_c):
                    z_inits[:, c] = z_state
                    z_state = z_state * w_end + F_end[:, c]
                Z = z_inits[:, :, None] * w_pows[:, None, :] + F
                out = (Z * c_mult[:, None, None]).real.sum(axis=0).reshape(n)
            else:
                out = np.empty(n, dtype=np.float64)
                idx = 0
                while idx < n:
                    m = min(chunk, n - idx)
                    wp = w_pows[:, :m]
                    wi = w_inv[:, :m]
                    z = (z_state[:, None] + np.cumsum(u_scaled[:, idx:idx + m] * wi, axis=1)) * wp
                    z_state = z[:, -1]
                    out[idx:idx + m] = (z * c_mult[:, None]).real.sum(axis=0)
                    idx += m

            final_y2 = z_state.imag * inv_imag
            final_y1 = z_state.real + lam.real * final_y2
            for k, flt in enumerate(flts):
                flt["x1"], flt["x2"] = new_x1, new_x2
                flt["y1"], flt["y2"] = float(final_y1[k]), float(final_y2[k])

            out *= self._formant_gain
            a = np.abs(out)
            mask = a > knee
            if np.any(mask):
                out[mask] = np.copysign(knee + room * np.tanh((a[mask] - knee) / room), out[mask])
            self._formant_pos = pos + n
            return out

        # Morphing vowel path
        x1 = flts[0]["x1"]
        x2 = flts[0]["x2"]
        if n == 1:
            u = np.array([x_arr[0] - x2], dtype=np.float64)
            new_x1, new_x2 = float(x_arr[0]), x1
        else:
            u = np.empty(n, dtype=np.float64)
            u[0] = x_arr[0] - x2
            u[1] = x_arr[1] - x1
            if n > 2:
                u[2:] = x_arr[2:] - x_arr[:-2]
            new_x1, new_x2 = float(x_arr[-1]), float(x_arr[-2])

        first_q = pos >> 4
        last_q = (pos + n - 1) >> 4
        num_q = last_q - first_q + 1
        q_indices = np.arange(first_q, last_q + 1, dtype=np.float64)
        f_indices = q_indices * 16.0

        sr = float(self.sample_rate)
        max_f = 0.45 * sr
        two_pi_sr = 2.0 * math.pi / sr

        v_pts = self._vowel_env_pts
        if v_pts is not None:
            pt_t = np.array([p[0] for p in v_pts], dtype=np.float64)
            pt_sp = np.array([p[1] for p in v_pts], dtype=np.float64)
            pt_g = np.array([p[2] for p in v_pts], dtype=np.float64)
            seg = np.clip(np.searchsorted(pt_t, f_indices, side="right") - 1, 0, len(v_pts) - 2)
            t0 = pt_t[seg]
            t1 = pt_t[seg + 1]
            dt = t1 - t0
            t_val = np.where(dt <= 0.0, 1.0, (f_indices - t0) / np.where(dt <= 0.0, 1.0, dt))
            sp0 = pt_sp[seg]
            sp1 = pt_sp[seg + 1]
            g0 = pt_g[seg]
            g1 = pt_g[seg + 1]
            le_first = f_indices <= pt_t[0]
            ge_last = f_indices >= pt_t[-1]
            if np.any(le_first):
                seg_le = np.clip(
                    np.searchsorted(pt_t, f_indices[le_first], side="right") - 1,
                    0,
                    len(v_pts) - 1,
                )
                sp0[le_first] = pt_sp[seg_le]
                sp1[le_first] = pt_sp[seg_le]
                g0[le_first] = pt_g[seg_le]
                g1[le_first] = pt_g[seg_le]
                t_val[le_first] = 0.0
            if np.any(ge_last):
                sp0[ge_last] = pt_sp[-1]
                sp1[ge_last] = pt_sp[-1]
                g0[ge_last] = pt_g[-1]
                g1[ge_last] = pt_g[-1]
                t_val[ge_last] = 0.0
            sf, ef = sp0[:, :, 0], sp1[:, :, 0]
            sg, eg = sp0[:, :, 1], sp1[:, :, 1]
            sq, eq = sp0[:, :, 2], sp1[:, :, 2]
            q_gains = g0 + t_val * (g1 - g0)
            t_3 = t_val[:, None]
        else:
            v_frames = float(max(1, self._vowel_frames))
            t_val = np.minimum(1.0, f_indices / v_frames)
            t_3 = t_val[:, None]
            spec_s = np.asarray(self._formant_spec_start, dtype=np.float64)
            spec_e = np.asarray(
                self._formant_spec_end if self._formant_spec_end is not None else self._formant_spec_start,
                dtype=np.float64,
            )
            sf, ef = spec_s[None, :, 0], spec_e[None, :, 0]
            sg, eg = spec_s[None, :, 1], spec_e[None, :, 1]
            sq, eq = spec_s[None, :, 2], spec_e[None, :, 2]
            q_gains = self._formant_gain_start + t_val * (self._formant_gain_end - self._formant_gain_start)

        fh = sf + t_3 * (ef - sf)
        w0 = two_pi_sr * np.minimum(fh, max_f)
        al = np.sin(w0) / (2.0 * (sq + t_3 * (eq - sq)))
        a0_inv = 1.0 / (1.0 + al)
        b0_q = (al * (sg + t_3 * (eg - sg))) * a0_inv
        a1_q = (-2.0 * np.cos(w0)) * a0_inv
        a2_q = (1.0 - al) * a0_inv

        disc = np.maximum(1e-30, 4.0 * a2_q - a1_q * a1_q)
        lam_q = (-a1_q + 1j * np.sqrt(disc)) * 0.5
        lam_conj_q = np.conj(lam_q)
        inv_imag_q = 1.0 / lam_q.imag
        c_mult_q = 1.0 - 1j * (lam_q.real * inv_imag_q)

        if (pos & 15) == 0 and (n & 15) == 0:
            w_pows_all = np.empty((num_q, 3, 16), dtype=np.complex128)
            w_pows_all[:, :, 0] = lam_q
            for k in range(1, 16):
                w_pows_all[:, :, k] = w_pows_all[:, :, k - 1] * lam_q
            w_inv_all = 1.0 / w_pows_all
            u_q = u.reshape(num_q, 1, 16) * b0_q[:, :, None]
            F_all = np.cumsum(u_q * w_inv_all, axis=2) * w_pows_all
            w_end = w_pows_all[:, :, -1]
            F_end = F_all[:, :, -1]

            z_inits = np.empty((num_q, 3), dtype=np.complex128)
            for k in range(3):
                y1_k = flts[k]["y1"]
                y2_k = flts[k]["y2"]
                lc_list = lam_conj_q[:, k].tolist()
                lr_list = lam_q[:, k].real.tolist()
                ii_list = inv_imag_q[:, k].tolist()
                we_list = w_end[:, k].tolist()
                fe_list = F_end[:, k].tolist()
                zi_list = [0j] * num_q
                for q in range(num_q):
                    z0 = y1_k - lc_list[q] * y2_k
                    zi_list[q] = z0
                    z_last = z0 * we_list[q] + fe_list[q]
                    y2_k = z_last.imag * ii_list[q]
                    y1_k = z_last.real + lr_list[q] * y2_k
                z_inits[:, k] = zi_list
                flts[k]["y1"] = y1_k
                flts[k]["y2"] = y2_k

            Z_all = z_inits[:, :, None] * w_pows_all + F_all
            y_sum = (Z_all * c_mult_q[:, :, None]).real.sum(axis=1)
            out = (y_sum * q_gains[:, None]).reshape(n)
        else:
            y1 = np.array([f["y1"] for f in flts], dtype=np.float64)
            y2 = np.array([f["y2"] for f in flts], dtype=np.float64)
            out = np.empty(n, dtype=np.float64)
            idx = 0
            lam_real_q = lam_q.real
            for q in range(num_q):
                q_end_pos = ((first_q + q + 1) << 4) - pos
                m = min(n, q_end_pos) - idx
                exps = np.arange(1, m + 1, dtype=np.float64)[None, :]
                wp = lam_q[q, :, None] ** exps
                wi = 1.0 / wp
                z0 = y1 - lam_conj_q[q] * y2
                z = (z0[:, None] + np.cumsum((b0_q[q, :, None] * u[None, idx:idx + m]) * wi, axis=1)) * wp
                z_last = z[:, -1]
                y2 = z_last.imag * inv_imag_q[q]
                y1 = z_last.real + lam_real_q[q] * y2
                out[idx:idx + m] = (z * c_mult_q[q, :, None]).real.sum(axis=0) * q_gains[q]
                idx += m
            for k, flt in enumerate(flts):
                flt["y1"], flt["y2"] = float(y1[k]), float(y2[k])

        for k, flt in enumerate(flts):
            flt["b0"] = float(b0_q[-1, k])
            flt["b2"] = float(-b0_q[-1, k])
            flt["a1"] = float(a1_q[-1, k])
            flt["a2"] = float(a2_q[-1, k])
            flt["x1"], flt["x2"] = new_x1, new_x2
        self._formant_gain = float(q_gains[-1])
        self._formant_pos = pos + n
        if hasattr(self, "_formant_lam"):
            delattr(self, "_formant_lam")

        a = np.abs(out)
        mask = a > knee
        if np.any(mask):
            out[mask] = np.copysign(knee + room * np.tanh((a[mask] - knee) / room), out[mask])
        return out

    def _np_formant(self, n: int):
        saw = self._np_saw(n)
        return self._filter_formants(saw)

    def _np_additive(self, n: int):
        num_p = len(self._add_weights)
        if num_p == 0:
            return np.zeros(n, dtype=np.float64)

        ratios_arr = np.asarray(self._add_ratios, dtype=np.float64)[:, None]
        phases_arr = np.asarray(self._add_phases, dtype=np.float64)[:, None]
        weights_arr = np.asarray(self._add_weights, dtype=np.float64)[:, None]

        if not (self._has_slide or self.has_vibrato):
            idx = np.arange(n, dtype=np.float64)
            steps = self.dt * ratios_arr
            p = (phases_arr + steps * idx[None, :]) % 1.0
            next_phases = (phases_arr[:, 0] + steps[:, 0] * n) % 1.0
            self._add_phases = next_phases.tolist()
            self.phase = float((self.phase + self.dt * n) % 1.0)
        else:
            dts = self._get_dt_array(n)
            cum = np.cumsum(dts)
            p = np.empty((num_p, n), dtype=np.float64)
            p[:, 0] = phases_arr[:, 0] % 1.0
            if n > 1:
                p[:, 1:] = (phases_arr + ratios_arr * cum[None, :-1]) % 1.0
            next_phases = (phases_arr[:, 0] + ratios_arr[:, 0] * cum[-1]) % 1.0
            self._add_phases = next_phases.tolist()
            self.phase = float((self.phase + cum[-1]) % 1.0)
            self.dt = float(dts[-1])

        sines = np.sin(_TWO_PI * p)

        if self._has_add_decay:
            t = (self._add_frame + np.arange(n, dtype=np.float64)) / self.sample_rate
            alphas_arr = np.asarray(self._add_alphas, dtype=np.float64)[:, None]
            envs = weights_arr * np.exp(-alphas_arr * t[None, :])
            out = np.sum(sines * envs, axis=0)
            self._add_frame += n
        else:
            out = np.sum(sines * weights_arr, axis=0)
            self._add_frame += n

        knee = 1.25
        room = 0.20
        a = np.abs(out)
        over = a > knee
        if np.any(over):
            out = np.where(
                over,
                np.sign(out) * (knee + room * np.tanh((a - knee) / room)),
                out,
            )
        return out

    def _add_piano_hammer(self, out: Any, start_frame: int, n: int) -> None:
        if start_frame >= self._piano_hammer_frames:
            return
        h_len = min(n, self._piano_hammer_frames - start_frame)
        rng_rand = self._piano_rng.random
        lp = self._piano_hammer_lp
        alpha = self._piano_hammer_alpha
        env = self._piano_hammer_env
        step = self._piano_hammer_step
        for i in range(h_len):
            raw = 2.0 * rng_rand() - 1.0
            lp += alpha * (raw - lp)
            out[i] += env * lp
            env *= step
        self._piano_hammer_lp = lp
        self._piano_hammer_env = env

    def _np_piano(self, n: int):
        num_p = len(self._piano_ratios)
        if num_p == 0:
            return np.zeros(n, dtype=np.float64)

        ratios_arr = self._piano_ratios_arr
        phases_arr = np.asarray(self._piano_phases, dtype=np.float64)[:, None]

        if not (self._has_slide or self.has_vibrato):
            idx = np.arange(n, dtype=np.float64)
            steps = self.dt * ratios_arr
            p = phases_arr + steps * idx[None, :]
            next_phases = (phases_arr[:, 0] + steps[:, 0] * n) % 1.0
            self._piano_phases = next_phases.tolist()
            self.phase = float((self.phase + self.dt * n) % 1.0)
        else:
            dts = self._get_dt_array(n)
            cum = np.cumsum(dts)
            p = np.empty((num_p, n), dtype=np.float64)
            p[:, 0] = phases_arr[:, 0]
            if n > 1:
                p[:, 1:] = phases_arr + ratios_arr * cum[None, :-1]
            next_phases = (phases_arr[:, 0] + ratios_arr[:, 0] * cum[-1]) % 1.0
            self._piano_phases = next_phases.tolist()
            self.phase = float((self.phase + cum[-1]) % 1.0)
            self.dt = float(dts[-1])

        sines = np.sin(_TWO_PI * p)

        start_frame = self._piano_frame
        g0 = (start_frame // 64) * 64
        g1 = ((start_frame + n - 1) // 64 + 1) * 64
        grid_t = np.arange(g0, g1 + 1, 64, dtype=np.float64) / self.sample_rate
        w_fast_arr = self._piano_w_fast_arr
        w_slow_arr = self._piano_w_slow_arr
        r_fast_arr = self._piano_r_fast_arr
        r_slow_arr = self._piano_r_slow_arr
        envs_grid = w_fast_arr * np.exp(-r_fast_arr * grid_t[None, :]) + w_slow_arr * np.exp(
            -r_slow_arr * grid_t[None, :]
        )
        rel_frames = (start_frame - g0) + np.arange(n, dtype=np.int64)
        k_idx = rel_frames >> 6
        frac = (rel_frames & 63).astype(np.float64) * (1.0 / 64.0)
        envs = envs_grid[:, k_idx] + (envs_grid[:, k_idx + 1] - envs_grid[:, k_idx]) * frac[None, :]
        out = np.sum(sines * envs, axis=0)
        self._add_piano_hammer(out, start_frame, n)
        self._piano_frame = start_frame + n

        knee = 1.18
        room = 0.22
        a = np.abs(out)
        over = a > knee
        if np.any(over):
            out = np.where(
                over,
                np.sign(out) * (knee + room * np.tanh((a - knee) / room)),
                out,
            )
        return out


def generate_oscillator(
    synth_type: str,
    freq: float,
    num_samples: int,
    sample_rate: int = 44100,
    pulse_width: float = 0.5,
    detune: float = 12.0,
    mod_index: float = 2.0,
    mod_ratio: float = 2.0,
    target_freq: Optional[float] = None,
    slide_frames: int = 0,
    **kwargs: Any,
) -> List[float]:
    """Generates normalized audio samples (-1.0 to 1.0) for a given synth type and frequency."""
    osc = Oscillator(
        synth_type,
        freq,
        sample_rate,
        pulse_width=pulse_width,
        detune=detune,
        mod_index=mod_index,
        mod_ratio=mod_ratio,
        target_freq=target_freq,
        slide_frames=slide_frames,
        **kwargs,
    )
    return osc.render(num_samples)
