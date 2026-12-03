"""Synthesizes the starter kit of electronic drum samples and breakbeat loops.

Generates 16-bit 44.1kHz stereo PCM WAV files using pure Python and standard library.
Can be executed as a standalone script or imported to regenerate starter assets.
"""

import math
import os
import random
import sys
import wave
from array import array
from typing import List, Tuple

SAMPLE_RATE = 44100


def _soft_limit(x: float) -> float:
    a = abs(x)
    if a <= 0.8:
        return x
    room = 0.2
    limited = 0.8 + room * math.tanh((a - 0.8) / room)
    return limited if x > 0 else -limited


def _write_wav(filepath: str, left: List[float], right: List[float], sample_rate: int = SAMPLE_RATE) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    n = len(left)
    pcm = array("h", bytes(4 * n))
    for i in range(n):
        sl = int(round(_soft_limit(left[i]) * 32767.0))
        sr = int(round(_soft_limit(right[i]) * 32767.0))
        pcm[2 * i] = max(-32768, min(32767, sl))
        pcm[2 * i + 1] = max(-32768, min(32767, sr))
    if sys.byteorder == "big":
        pcm.byteswap()
    with wave.open(filepath, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def synth_kick(sr: int = SAMPLE_RATE) -> Tuple[List[float], List[float]]:
    """Punchy 808/909 bass drum with pitch drop and transient click."""
    duration = 0.35
    n = int(sr * duration)
    out = [0.0] * n
    phase = 0.0
    for i in range(n):
        t = i / sr
        freq = 46.0 + 120.0 * math.exp(-t * 26.0)
        phase += 2.0 * math.pi * freq / sr
        body = math.sin(phase)
        click = math.sin(2.0 * math.pi * 850.0 * t) * math.exp(-t * 320.0) if t < 0.015 else 0.0
        amp = math.exp(-t * 8.5)
        out[i] = _soft_limit((body * 0.92 + click * 0.45) * amp)
    return out, list(out)


def synth_snare(sr: int = SAMPLE_RATE, velocity: float = 1.0) -> Tuple[List[float], List[float]]:
    """Snappy snare drum combining dual tonal resonances and shaped noise."""
    duration = 0.25
    n = int(sr * duration)
    out_l = [0.0] * n
    out_r = [0.0] * n
    rng = random.Random(42)
    phase1 = 0.0
    phase2 = 0.0
    lp = 0.0
    hp_prev = 0.0
    for i in range(n):
        t = i / sr
        f1 = 185.0 * (1.0 + 0.4 * math.exp(-t * 45.0))
        f2 = 330.0 * (1.0 + 0.25 * math.exp(-t * 38.0))
        phase1 += 2.0 * math.pi * f1 / sr
        phase2 += 2.0 * math.pi * f2 / sr
        tone = (math.sin(phase1) + 0.6 * math.sin(phase2)) * math.exp(-t * 24.0)

        raw_noise = rng.uniform(-1.0, 1.0)
        lp += 0.45 * (raw_noise - lp)
        hp = lp - hp_prev
        hp_prev = lp
        noise = hp * math.exp(-t * 15.0)

        s = (tone * 0.45 + noise * 0.75) * velocity
        lim = _soft_limit(s * 1.3)
        out_l[i] = lim * 0.98
        out_r[i] = lim * 1.02
    return out_l, out_r


def synth_hat_closed(sr: int = SAMPLE_RATE) -> Tuple[List[float], List[float]]:
    """Tight metallic 808 closed hi-hat."""
    duration = 0.06
    n = int(sr * duration)
    out = [0.0] * n
    rng = random.Random(101)
    freqs = [205.3, 304.4, 369.6, 522.7, 540.0, 800.0]
    phases = [0.0] * 6
    hp = 0.0
    for i in range(n):
        t = i / sr
        metal = 0.0
        for j, f in enumerate(freqs):
            phases[j] += 2.0 * math.pi * f / sr
            metal += 1.0 if math.sin(phases[j]) > 0 else -1.0
        metal /= len(freqs)
        noise = rng.uniform(-1.0, 1.0)
        raw = metal * 0.6 + noise * 0.4
        hp = 0.85 * (hp + raw - (metal * 0.6 + noise * 0.4))
        raw_hp = raw - hp * 0.6
        amp = math.exp(-t * 68.0)
        out[i] = _soft_limit(raw_hp * amp * 1.8)
    return out, list(out)


def synth_hat_open(sr: int = SAMPLE_RATE) -> Tuple[List[float], List[float]]:
    """Sizzling 808 open hi-hat."""
    duration = 0.35
    n = int(sr * duration)
    out_l = [0.0] * n
    out_r = [0.0] * n
    rng = random.Random(202)
    freqs = [205.3, 304.4, 369.6, 522.7, 540.0, 800.0]
    phases = [0.0] * 6
    for i in range(n):
        t = i / sr
        metal = 0.0
        for j, f in enumerate(freqs):
            phases[j] += 2.0 * math.pi * f / sr
            metal += 1.0 if math.sin(phases[j]) > 0 else -1.0
        metal /= len(freqs)
        noise = rng.uniform(-1.0, 1.0)
        raw = metal * 0.45 + noise * 0.55
        amp = math.exp(-t * 11.5)
        s = _soft_limit(raw * amp * 1.4)
        out_l[i] = s * 0.95
        out_r[i] = s * 1.05
    return out_l, out_r


def synth_ride(sr: int = SAMPLE_RATE, velocity: float = 1.0) -> Tuple[List[float], List[float]]:
    """Clean metallic ride cymbal hit for breakbeats."""
    duration = 0.18
    n = int(sr * duration)
    out_l = [0.0] * n
    out_r = [0.0] * n
    rng = random.Random(250)
    freqs = [380.0, 520.0, 710.0, 940.0, 1280.0]
    phases = [0.0] * len(freqs)
    for i in range(n):
        t = i / sr
        metal = 0.0
        for j, f in enumerate(freqs):
            phases[j] += 2.0 * math.pi * f / sr
            metal += math.sin(phases[j])
        metal /= len(freqs)
        noise = rng.uniform(-1.0, 1.0)
        raw = metal * 0.5 + noise * 0.5
        amp = math.exp(-t * 22.0) * velocity
        s = _soft_limit(raw * amp * 1.1)
        out_l[i] = s * 1.05
        out_r[i] = s * 0.95
    return out_l, out_r


def synth_clap(sr: int = SAMPLE_RATE) -> Tuple[List[float], List[float]]:
    """Multi-burst handclap with resonant body."""
    duration = 0.25
    n = int(sr * duration)
    out_l = [0.0] * n
    out_r = [0.0] * n
    rng = random.Random(303)
    lp = 0.0
    for i in range(n):
        t = i / sr
        if 0.0 <= t < 0.010:
            env = math.exp(-t * 160.0) * 0.7
        elif 0.010 <= t < 0.021:
            env = math.exp(-(t - 0.010) * 160.0) * 0.8
        elif 0.021 <= t < 0.033:
            env = math.exp(-(t - 0.021) * 160.0) * 0.95
        else:
            env = math.exp(-(t - 0.033) * 22.0)
        noise = rng.uniform(-1.0, 1.0)
        lp += 0.32 * (noise - lp)
        s = _soft_limit(lp * env * 2.3)
        out_l[i] = s * 0.97
        out_r[i] = s * 1.03
    return out_l, out_r


def synth_cymbal(sr: int = SAMPLE_RATE) -> Tuple[List[float], List[float]]:
    """Shimmering crash cymbal with long decay."""
    duration = 1.2
    n = int(sr * duration)
    out_l = [0.0] * n
    out_r = [0.0] * n
    rng = random.Random(404)
    freqs = [345.0, 482.0, 615.0, 778.0, 932.0, 1150.0, 1370.0, 1620.0]
    phases = [0.0] * len(freqs)
    for i in range(n):
        t = i / sr
        metal = 0.0
        for j, f in enumerate(freqs):
            phases[j] += 2.0 * math.pi * f / sr
            metal += math.sin(phases[j])
        metal /= len(freqs)
        noise = rng.uniform(-1.0, 1.0)
        raw = metal * 0.35 + noise * 0.65
        amp = math.exp(-t * 3.6)
        s = _soft_limit(raw * amp * 1.3)
        out_l[i] = s * 1.05
        out_r[i] = s * 0.95
    return out_l, out_r


def synth_tom(sr: int = SAMPLE_RATE) -> Tuple[List[float], List[float]]:
    """Resonant 808 mid tom with exponential pitch glide."""
    duration = 0.25
    n = int(sr * duration)
    out = [0.0] * n
    phase = 0.0
    for i in range(n):
        t = i / sr
        freq = 110.0 + 85.0 * math.exp(-t * 24.0)
        phase += 2.0 * math.pi * freq / sr
        body = math.sin(phase) + 0.2 * math.sin(2.0 * phase)
        amp = math.exp(-t * 12.0)
        out[i] = _soft_limit(body * amp * 1.4)
    return out, list(out)


def synth_cowbell(sr: int = SAMPLE_RATE) -> Tuple[List[float], List[float]]:
    """Classic 808 dual square-wave cowbell."""
    duration = 0.20
    n = int(sr * duration)
    out = [0.0] * n
    p1 = 0.0
    p2 = 0.0
    for i in range(n):
        t = i / sr
        p1 += 2.0 * math.pi * 587.0 / sr
        p2 += 2.0 * math.pi * 845.0 / sr
        sq1 = 1.0 if math.sin(p1) > 0 else -1.0
        sq2 = 1.0 if math.sin(p2) > 0 else -1.0
        sound = (sq1 + sq2) * 0.5
        amp = math.exp(-t * 22.0)
        out[i] = _soft_limit(sound * amp * 1.2)
    return out, list(out)


def synth_amen_break(sr: int = SAMPLE_RATE) -> Tuple[List[float], List[float]]:
    """Synthesizes the iconic 4-beat Amen Break (16 slices calibrated for slicing).

    Exactly 77824 frames at 44100 Hz = 4864 frames per 16th slice (~136 BPM).
    """
    total_frames = 77824
    slice_frames = total_frames // 16
    buf_l = [0.0] * total_frames
    buf_r = [0.0] * total_frames

    # Base hit sounds
    k_l, k_r = synth_kick(sr)
    sn_l, sn_r = synth_snare(sr, velocity=1.0)
    sn_ghost_l, sn_ghost_r = synth_snare(sr, velocity=0.45)
    r_l, r_r = synth_ride(sr, velocity=0.55)
    cym_l, cym_r = synth_cymbal(sr)

    def overlay(dest_l, dest_r, src_l, src_r, start_f, gain=1.0):
        length = min(len(src_l), total_frames - start_f)
        for idx in range(length):
            dest_l[start_f + idx] += src_l[idx] * gain
            dest_r[start_f + idx] += src_r[idx] * gain

    # 16th-note Amen pattern:
    # 0: Kick + Crash + Ride
    # 1: Ride
    # 2: Ride
    # 3: Ghost Kick
    # 4: Heavy Snare + Ride
    # 5: Ride
    # 6: Ride
    # 7: Ghost Snare
    # 8: Ride
    # 9: Ghost Snare
    # 10: Kick + Ride
    # 11: Kick
    # 12: Heavy Snare + Ride
    # 13: Ride
    # 14: Ride
    # 15: Ghost Snare
    pattern = [
        (0, [(k_l, k_r, 1.0), (cym_l, cym_r, 0.45), (r_l, r_r, 0.5)]),
        (1, [(r_l, r_r, 0.42)]),
        (2, [(r_l, r_r, 0.5)]),
        (3, [(k_l, k_r, 0.65)]),
        (4, [(sn_l, sn_r, 1.0), (r_l, r_r, 0.45)]),
        (5, [(r_l, r_r, 0.38)]),
        (6, [(r_l, r_r, 0.48)]),
        (7, [(sn_ghost_l, sn_ghost_r, 0.45)]),
        (8, [(r_l, r_r, 0.42)]),
        (9, [(sn_ghost_l, sn_ghost_r, 0.48)]),
        (10, [(k_l, k_r, 0.95), (r_l, r_r, 0.48)]),
        (11, [(k_l, k_r, 0.72)]),
        (12, [(sn_l, sn_r, 1.0), (r_l, r_r, 0.45)]),
        (13, [(r_l, r_r, 0.38)]),
        (14, [(r_l, r_r, 0.48)]),
        (15, [(sn_ghost_l, sn_ghost_r, 0.42)]),
    ]

    for step, hits in pattern:
        start_f = step * slice_frames
        for sl, sr_hit, gain in hits:
            overlay(buf_l, buf_r, sl, sr_hit, start_f, gain)

    # Master soft limiting
    for i in range(total_frames):
        buf_l[i] = _soft_limit(buf_l[i] * 1.15)
        buf_r[i] = _soft_limit(buf_r[i] * 1.15)

    return buf_l, buf_r


def synth_breakbeat(sr: int = SAMPLE_RATE) -> Tuple[List[float], List[float]]:
    """Funky 4-beat electronic breakbeat loop at 120 BPM (2.0s)."""
    duration = 2.0
    total_frames = int(sr * duration)
    buf_l = [0.0] * total_frames
    buf_r = [0.0] * total_frames

    k_l, k_r = synth_kick(sr)
    sn_l, sn_r = synth_snare(sr, velocity=1.0)
    h_l, h_r = synth_hat_closed(sr)
    ho_l, ho_r = synth_hat_open(sr)

    def overlay(dest_l, dest_r, src_l, src_r, start_f, gain=1.0):
        length = min(len(src_l), total_frames - start_f)
        for idx in range(length):
            dest_l[start_f + idx] += src_l[idx] * gain
            dest_r[start_f + idx] += src_r[idx] * gain

    beat_f = total_frames // 4
    eighth_f = beat_f // 2
    sixteenth_f = eighth_f // 2

    # Hats on eighth notes
    for i in range(8):
        f = i * eighth_f
        if i == 7:
            overlay(buf_l, buf_r, ho_l, ho_r, f, 0.7)
        else:
            overlay(buf_l, buf_r, h_l, h_r, f, 0.6 if i % 2 == 1 else 0.8)

    # Kicks on 0, 2.75, 3.5 beats
    overlay(buf_l, buf_r, k_l, k_r, 0, 1.0)
    overlay(buf_l, buf_r, k_l, k_r, 2 * beat_f + 3 * sixteenth_f, 0.85)
    overlay(buf_l, buf_r, k_l, k_r, 3 * beat_f + eighth_f, 0.95)

    # Snares on beat 2 and 4
    overlay(buf_l, buf_r, sn_l, sn_r, 1 * beat_f, 1.0)
    overlay(buf_l, buf_r, sn_l, sn_r, 3 * beat_f, 1.0)

    for i in range(total_frames):
        buf_l[i] = _soft_limit(buf_l[i] * 1.1)
        buf_r[i] = _soft_limit(buf_r[i] * 1.1)

    return buf_l, buf_r


def generate_all_starter_samples(target_dirs: List[str]) -> None:
    """Generates all starter drum samples and writes them to the specified directories."""
    generators = {
        "kick.wav": synth_kick,
        "snare.wav": lambda: synth_snare(velocity=1.0),
        "hat_closed.wav": synth_hat_closed,
        "hat_open.wav": synth_hat_open,
        "clap.wav": synth_clap,
        "cymbal.wav": synth_cymbal,
        "tom.wav": synth_tom,
        "cowbell.wav": synth_cowbell,
        "loop_amen.wav": synth_amen_break,
        "loop_breakbeat.wav": synth_breakbeat,
    }

    for name, gen_fn in generators.items():
        left, right = gen_fn()
        for d in target_dirs:
            filepath = os.path.join(d, name)
            _write_wav(filepath, left, right)
            print(f"Generated: {filepath} ({len(left)} frames, {len(left)/SAMPLE_RATE:.3f}s)")


if __name__ == "__main__":
    pkg_samples = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples")
    repo_samples = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "samples")
    generate_all_starter_samples([pkg_samples, repo_samples])
