"""Stitch multiple movement WAV files into a continuous multi-movement suite or tracklist preview.

Aligns each movement's downbeat with the previous movement's musical `timeline_seconds`
end (falling back to decaying-tail detection for external WAVs without timeline metadata),
supports per-transition `--overlap` overrides and `--gap` silence intervals, soft-limits
the summed overlap region, and reports per-movement loudness (LUFS, RMS, peak, true peak)
plus the LUFS spread across movements.
"""

import json
import math
import os
import struct
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from monochord.backend.native.engine import (
    LIMITER_KNEE,
    MIN_FADE_SECONDS,
    _WavWriter,
    _append_wav_timeline_chunk,
)
import numpy as np
from monochord.loudness import (
    MONO_LUFS_NOTE,
    MONO_LUFS_TEXT_SUFFIX,
    WavStreamReader,
    _SILENCE_DB,
    _db,
    analyze_wav,
)


def _find_script_for_movement_wav(wav_path: str) -> Optional[str]:
    """Resolves the source `.py` script corresponding to a rendered movement WAV, if present."""
    abs_wav = os.path.abspath(wav_path)
    wav_dir = os.path.dirname(abs_wav)
    stem = os.path.splitext(os.path.basename(abs_wav))[0]
    excluded = {"palette.py", "setup.py", "master_spec.py", "conftest.py", "test_harness.py"}

    search_dir = os.path.dirname(wav_dir) if os.path.basename(wav_dir) == "render" else wav_dir
    exact_cand = os.path.join(search_dir, f"{stem}.py")
    if os.path.isfile(exact_cand) and os.path.basename(exact_cand) not in excluded:
        return exact_cand

    try:
        py_files = [
            f
            for f in sorted(os.listdir(search_dir))
            if f.endswith(".py")
            and not f.startswith("_")
            and f not in excluded
            and os.path.isfile(os.path.join(search_dir, f))
        ]
    except OSError:
        py_files = []

    if stem == "song" and "song.py" in py_files:
        return os.path.join(search_dir, "song.py")
    if len(py_files) == 1:
        return os.path.join(search_dir, py_files[0])
    return None


def _rel_or_abs_posix(target_path: str, base_dir: str) -> str:
    abs_t = os.path.abspath(target_path)
    try:
        rel = os.path.relpath(abs_t, base_dir)
    except ValueError:
        rel = abs_t
    return rel.replace("\\", "/")


def _append_wav_suite_manifest_chunk(
    path: str,
    movements: Sequence[Dict[str, Any]],
) -> None:
    """Appends a RIFF `mcpl` JSON chunk recording per-movement timing and source paths."""
    if not movements or not os.path.isfile(path) or os.path.getsize(path) < 44:
        return
    base_dir = os.path.dirname(os.path.abspath(path))
    entries: List[Dict[str, Any]] = []
    for m in movements:
        raw_wav = str(m.get("path", ""))
        item: Dict[str, Any] = {
            "index": int(m.get("index", len(entries) + 1)),
            "name": str(m.get("name", "")),
            "wav": _rel_or_abs_posix(raw_wav, base_dir) if raw_wav else "",
            "start_seconds": float(m.get("start_seconds", 0.0)),
            "timeline_seconds": float(m.get("timeline_seconds", 0.0)),
            "duration_seconds": float(m.get("duration_seconds", 0.0)),
            "overlap_seconds": float(m.get("overlap_seconds", 0.0)),
            "gap_seconds": float(m.get("gap_seconds", 0.0)),
        }
        if raw_wav:
            script_cand = _find_script_for_movement_wav(raw_wav)
            if script_cand is not None:
                item["script"] = _rel_or_abs_posix(script_cand, base_dir)
        entries.append(item)

    payload = json.dumps(
        {"version": 1, "movements": entries},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    pad = b"\x00" if (len(payload) % 2 == 1) else b""
    chunk = b"mcpl" + struct.pack("<I", len(payload)) + payload + pad
    with open(path, "r+b") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() % 2 == 1:
            f.write(b"\x00")
        f.write(chunk)
        total_size = f.tell()
        f.seek(4, os.SEEK_SET)
        f.write(struct.pack("<I", total_size - 8))


def read_wav_suite_manifest(path: str) -> Optional[List[Dict[str, Any]]]:
    """Reads per-movement suite metadata from a RIFF `mcpl` chunk or adjacent `<stem>.json` sidecar."""
    abs_wav = os.path.abspath(path)
    base_dir = os.path.dirname(abs_wav)

    def _normalize_entries(raw_mvts: Any) -> Optional[List[Dict[str, Any]]]:
        if not isinstance(raw_mvts, list) or not raw_mvts:
            return None
        out: List[Dict[str, Any]] = []
        for idx, m in enumerate(raw_mvts, start=1):
            if not isinstance(m, dict):
                continue
            raw_w = m.get("wav") or m.get("path") or ""
            w_abs = (
                os.path.abspath(os.path.join(base_dir, str(raw_w)))
                if raw_w and not os.path.isabs(str(raw_w))
                else (os.path.abspath(str(raw_w)) if raw_w else "")
            )
            raw_s = m.get("script")
            if isinstance(raw_s, str) and raw_s:
                s_abs: Optional[str] = (
                    os.path.abspath(os.path.join(base_dir, raw_s))
                    if not os.path.isabs(raw_s)
                    else os.path.abspath(raw_s)
                )
                if not os.path.isfile(s_abs):
                    s_abs = _find_script_for_movement_wav(w_abs) if w_abs else None
            else:
                s_abs = _find_script_for_movement_wav(w_abs) if w_abs else None

            dur = float(m.get("duration_seconds", 0.0) or 0.0)
            tl = float(m.get("timeline_seconds", dur) or dur)
            out.append({
                "index": int(m.get("index", idx)),
                "name": str(m.get("name") or (_movement_name(w_abs) if w_abs else f"Movement {idx}")),
                "wav_path": w_abs,
                "script_path": s_abs,
                "start_seconds": float(m.get("start_seconds", 0.0) or 0.0),
                "timeline_seconds": tl,
                "duration_seconds": dur,
                "overlap_seconds": float(m.get("overlap_seconds", 0.0) or 0.0),
                "gap_seconds": float(m.get("gap_seconds", 0.0) or 0.0),
            })
        return out if out else None

    try:
        with open(abs_wav, "rb") as f:
            hdr = f.read(12)
            if len(hdr) == 12:
                riff, _, wave_tag = struct.unpack("<4sI4s", hdr)
                if riff == b"RIFF" and wave_tag == b"WAVE":
                    while True:
                        chdr = f.read(8)
                        if len(chdr) < 8:
                            break
                        cid, csize = struct.unpack("<4sI", chdr)
                        if cid == b"mcpl" and 2 <= csize <= 4 * 1024 * 1024:
                            raw_bytes = f.read(csize)
                            if csize % 2 == 1:
                                f.seek(1, os.SEEK_CUR)
                            data = json.loads(raw_bytes.rstrip(b"\x00").decode("utf-8"))
                            if isinstance(data, dict):
                                parsed = _normalize_entries(data.get("movements"))
                                if parsed:
                                    return parsed
                        else:
                            f.seek(csize + (csize % 2), os.SEEK_CUR)
    except (OSError, ValueError, TypeError):
        pass

    for cand in (f"{os.path.splitext(abs_wav)[0]}.json", f"{abs_wav}.json"):
        if os.path.isfile(cand):
            try:
                with open(cand, "r", encoding="utf-8") as jf:
                    data = json.load(jf)
                if isinstance(data, dict):
                    parsed = _normalize_entries(data.get("movements"))
                    if parsed:
                        return parsed
            except (OSError, ValueError, TypeError):
                pass
    return None


def _read_wav_timeline_seconds(path: str) -> Optional[float]:
    """Reads `monochord:timeline_seconds` from a WAV RIFF LIST/INFO chunk or an adjacent JSON report."""
    try:
        with open(path, "rb") as f:
            hdr = f.read(12)
            if len(hdr) == 12:
                riff, _, wave_tag = struct.unpack("<4sI4s", hdr)
                if riff == b"RIFF" and wave_tag == b"WAVE":
                    while True:
                        chdr = f.read(8)
                        if len(chdr) < 8:
                            break
                        cid, csize = struct.unpack("<4sI", chdr)
                        if cid == b"LIST" and csize >= 4:
                            payload = f.read(csize)
                            if csize % 2 == 1:
                                f.seek(1, os.SEEK_CUR)
                            if payload[:4] == b"INFO":
                                pos = 4
                                while pos + 8 <= len(payload):
                                    _, sub_size = struct.unpack("<4sI", payload[pos : pos + 8])
                                    pos += 8
                                    sub_data = payload[pos : pos + sub_size]
                                    pos += sub_size + (sub_size % 2)
                                    text = sub_data.rstrip(b"\x00").decode("ascii", errors="ignore")
                                    marker = "monochord:timeline_seconds="
                                    if marker in text:
                                        raw_val = text.split(marker, 1)[1].split()[0].rstrip(";")
                                        try:
                                            val = float(raw_val)
                                            if math.isfinite(val) and val > 0.0:
                                                return val
                                        except ValueError:
                                            pass
                        else:
                            f.seek(csize + (csize % 2), os.SEEK_CUR)
    except OSError:
        pass

    # Fallback: check optional sidecar JSON (<stem>.json or <path>.json)
    abs_path = os.path.abspath(path)
    for cand in (f"{os.path.splitext(path)[0]}.json", f"{path}.json"):
        if os.path.isfile(cand):
            try:
                with open(cand, "r", encoding="utf-8") as jf:
                    data = json.load(jf)
                if isinstance(data, dict):
                    tl = data.get("timeline_seconds")
                    if isinstance(tl, (int, float)) and not isinstance(tl, bool) and math.isfinite(tl) and tl > 0.0:
                        return float(tl)
                    tracks = data.get("tracks")
                    if isinstance(tracks, list):
                        for t in tracks:
                            if isinstance(t, dict):
                                t_out = t.get("output")
                                if (isinstance(t_out, str) and os.path.abspath(t_out) == abs_path) or len(tracks) == 1:
                                    t_tl = t.get("timeline_seconds")
                                    if (
                                        isinstance(t_tl, (int, float))
                                        and not isinstance(t_tl, bool)
                                        and math.isfinite(t_tl)
                                        and t_tl > 0.0
                                    ):
                                        return float(t_tl)
            except (OSError, ValueError, TypeError):
                pass
    return None


def _parse_overlap_specs(
    overlap: Optional[Union[float, str, Sequence[Union[float, str, None]]]],
    n_transitions: int,
) -> List[Optional[float]]:
    """Parses `overlap` into a per-transition list of `Optional[float]` (`None` = auto)."""
    if overlap is None:
        return [None] * n_transitions
    if isinstance(overlap, bool):
        raise TypeError(
            f"overlap must be a non-negative number of seconds, 'auto', or a per-transition sequence, got bool: {overlap!r}"
        )
    if isinstance(overlap, (int, float)):
        if not math.isfinite(overlap) or overlap < 0.0:
            raise ValueError(f"overlap must be >= 0.0 seconds, got {overlap!r}")
        return [float(overlap)] * n_transitions
    if isinstance(overlap, str):
        s = overlap.strip()
        if not s:
            raise ValueError(
                f"overlap cannot be empty, got {overlap!r} (expected seconds >= 0.0, 'auto', or comma-separated list)"
            )
        if "," not in s:
            if s.lower() == "auto":
                return [None] * n_transitions
            try:
                val = float(s)
            except ValueError:
                raise ValueError(
                    f"invalid overlap {overlap!r}; expected non-negative seconds, 'auto', or comma-separated list (e.g. 'auto,auto,0,auto')"
                ) from None
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"overlap must be >= 0.0 seconds, got {overlap!r}")
            return [val] * n_transitions

        tokens = [t.strip() for t in s.split(",")]
        parsed: List[Optional[float]] = []
        for tok in tokens:
            if not tok:
                raise ValueError(
                    f"empty token in overlap {overlap!r}; expected 'auto' or seconds >= 0.0 for each transition"
                )
            if tok.lower() == "auto":
                parsed.append(None)
            else:
                try:
                    val = float(tok)
                except ValueError:
                    raise ValueError(
                        f"invalid overlap token {tok!r} in {overlap!r}; expected 'auto' or non-negative seconds"
                    ) from None
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(f"overlap must be >= 0.0 seconds, got {tok!r} in {overlap!r}")
                parsed.append(val)
        if len(parsed) != n_transitions:
            raise ValueError(
                f"overlap has {len(parsed)} values ({overlap!r}), expected {n_transitions} for {n_transitions + 1} movements (one per transition)"
            )
        return parsed

    if isinstance(overlap, (list, tuple)):
        parsed_seq: List[Optional[float]] = []
        for item in overlap:
            if item is None:
                parsed_seq.append(None)
            elif isinstance(item, bool):
                raise TypeError(
                    f"overlap item must be a non-negative number of seconds or 'auto', got bool: {item!r}"
                )
            elif isinstance(item, (int, float)):
                if not math.isfinite(item) or item < 0.0:
                    raise ValueError(f"overlap must be >= 0.0 seconds, got {item!r}")
                parsed_seq.append(float(item))
            elif isinstance(item, str):
                tok = item.strip()
                if not tok:
                    raise ValueError(f"empty overlap item {item!r}; expected 'auto' or seconds >= 0.0")
                if tok.lower() == "auto":
                    parsed_seq.append(None)
                else:
                    try:
                        val = float(tok)
                    except ValueError:
                        raise ValueError(
                            f"invalid overlap item {item!r}; expected 'auto' or non-negative seconds"
                        ) from None
                    if not math.isfinite(val) or val < 0.0:
                        raise ValueError(f"overlap must be >= 0.0 seconds, got {item!r}")
                    parsed_seq.append(val)
            else:
                raise TypeError(
                    f"overlap item must be a non-negative number of seconds or 'auto', got {type(item).__name__}: {item!r}"
                )
        if len(parsed_seq) != n_transitions:
            raise ValueError(
                f"overlap has {len(parsed_seq)} values ({overlap!r}), expected {n_transitions} for {n_transitions + 1} movements (one per transition)"
            )
        return parsed_seq

    raise TypeError(
        f"overlap must be a non-negative number of seconds, 'auto', or a per-transition sequence, got {type(overlap).__name__}: {overlap!r}"
    )


def _parse_gap_specs(
    gap: Optional[Union[float, str, Sequence[Union[float, str, None]]]],
    n_transitions: int,
) -> List[float]:
    """Parses `gap` into a per-transition list of non-negative seconds (`float`)."""
    if gap is None:
        return [0.0] * n_transitions
    if isinstance(gap, bool):
        raise TypeError(
            f"gap must be a non-negative number of seconds or a per-transition sequence, got bool: {gap!r}"
        )
    if isinstance(gap, (int, float)):
        if not math.isfinite(gap):
            raise ValueError(f"gap must be finite and >= 0.0 seconds, got {gap!r}")
        if gap < 0.0:
            raise ValueError(f"gap must be >= 0.0 seconds, got {gap!r}")
        return [0.0 if gap == 0.0 else float(gap)] * n_transitions
    if isinstance(gap, str):
        s = gap.strip()
        if not s:
            raise ValueError(
                f"gap cannot be empty, got {gap!r} (expected non-negative seconds >= 0.0 "
                f"or comma-separated per-transition list, e.g. '1.5' or '0,1.5,0')"
            )
        if "," not in s:
            if s.lower() == "auto":
                raise ValueError(
                    f"invalid gap {gap!r}; 'auto' is not valid for gap (expected non-negative seconds >= 0.0 "
                    f"or comma-separated per-transition list, e.g. '1.5' or '0,1.5,0')"
                )
            try:
                val = float(s)
            except ValueError:
                raise ValueError(
                    f"invalid gap {gap!r}; expected non-negative seconds >= 0.0 "
                    f"or comma-separated per-transition list (e.g. '1.5' or '0,1.5,0')"
                ) from None
            if not math.isfinite(val):
                raise ValueError(f"gap must be finite and >= 0.0 seconds, got {gap!r}")
            if val < 0.0:
                raise ValueError(f"gap must be >= 0.0 seconds, got {gap!r}")
            return [0.0 if val == 0.0 else val] * n_transitions

        tokens = [t.strip() for t in s.split(",")]
        parsed: List[float] = []
        for tok in tokens:
            if not tok:
                raise ValueError(
                    f"empty token in gap {gap!r}; expected non-negative seconds >= 0.0 "
                    f"for each transition (e.g. '0,1.5,0')"
                )
            if tok.lower() == "auto":
                raise ValueError(
                    f"invalid gap token {tok!r} in {gap!r}; 'auto' is not valid for gap "
                    f"(expected non-negative seconds >= 0.0, e.g. '0,1.5,0')"
                )
            try:
                val = float(tok)
            except ValueError:
                raise ValueError(
                    f"invalid gap token {tok!r} in {gap!r}; expected non-negative seconds >= 0.0 "
                    f"or comma-separated per-transition list (e.g. '1.5' or '0,1.5,0')"
                ) from None
            if not math.isfinite(val):
                raise ValueError(f"gap must be finite and >= 0.0 seconds, got {tok!r} in {gap!r}")
            if val < 0.0:
                raise ValueError(f"gap must be >= 0.0 seconds, got {tok!r} in {gap!r}")
            parsed.append(0.0 if val == 0.0 else val)
        if len(parsed) != n_transitions:
            raise ValueError(
                f"gap has {len(parsed)} values ({gap!r}), expected {n_transitions} for {n_transitions + 1} movements (one per transition)"
            )
        return parsed

    if isinstance(gap, (list, tuple)):
        parsed_seq: List[float] = []
        for item in gap:
            if item is None:
                parsed_seq.append(0.0)
            elif isinstance(item, bool):
                raise TypeError(
                    f"gap item must be a non-negative number of seconds, got bool: {item!r}"
                )
            elif isinstance(item, (int, float)):
                if not math.isfinite(item):
                    raise ValueError(f"gap must be finite and >= 0.0 seconds, got {item!r}")
                if item < 0.0:
                    raise ValueError(f"gap must be >= 0.0 seconds, got {item!r}")
                parsed_seq.append(0.0 if item == 0.0 else float(item))
            elif isinstance(item, str):
                tok = item.strip()
                if not tok:
                    raise ValueError(f"empty gap item {item!r}; expected non-negative seconds >= 0.0")
                if tok.lower() == "auto":
                    raise ValueError(
                        f"invalid gap item {item!r}; 'auto' is not valid for gap (expected non-negative seconds >= 0.0)"
                    )
                try:
                    val = float(tok)
                except ValueError:
                    raise ValueError(
                        f"invalid gap item {item!r}; expected non-negative seconds >= 0.0"
                    ) from None
                if not math.isfinite(val):
                    raise ValueError(f"gap must be finite and >= 0.0 seconds, got {item!r}")
                if val < 0.0:
                    raise ValueError(f"gap must be >= 0.0 seconds, got {item!r}")
                parsed_seq.append(0.0 if val == 0.0 else val)
            else:
                raise TypeError(
                    f"gap item must be a non-negative number of seconds, got {type(item).__name__}: {item!r}"
                )
        if len(parsed_seq) != n_transitions:
            raise ValueError(
                f"gap has {len(parsed_seq)} values ({gap!r}), expected {n_transitions} for {n_transitions + 1} movements (one per transition)"
            )
        return parsed_seq

    raise TypeError(
        f"gap must be a non-negative number of seconds or a per-transition sequence, got {type(gap).__name__}: {gap!r}"
    )


def _read_wav_channels_and_format(path: str) -> Tuple[Any, Any, int, int, Dict[str, Any], str]:
    """Reads a PCM or IEEE-float WAV file (`pcm16`, `pcm24`, `pcm32`, `float32`, `float64`) into stereo float64 channels."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"movement WAV file not found: {path!r}")
    if not os.path.isfile(path):
        raise ValueError(f"movement path is not a regular file: {path!r}")

    with WavStreamReader(path) as reader:
        channels = reader.channels
        if channels not in (1, 2):
            raise ValueError(
                f"{path}: expected mono (1) or stereo (2) WAV, got {channels} channels"
            )
        sr = reader.sample_rate
        audio_fmt = reader.audio_format
        ch_list = reader.read_all_channels(symmetric_pcm_scale=True)

    stats = analyze_wav(path, lufs=True)
    if channels == 1:
        ch_l = ch_list[0].copy()
        ch_r = ch_list[0].copy()
    else:
        ch_l = ch_list[0].copy()
        ch_r = ch_list[1].copy()
    return ch_l, ch_r, channels, sr, stats, audio_fmt


def _read_wav_channels_float(path: str) -> Tuple[Any, Any, int, int, Dict[str, Any]]:
    """Reads a WAV file into stereo float64 channels, input channel count, and loudness stats."""
    ch_l, ch_r, channels, sr, stats, _ = _read_wav_channels_and_format(path)
    return ch_l, ch_r, channels, sr, stats


def _read_wav_stereo_float(path: str) -> Tuple[Any, Any, int, Dict[str, Any]]:
    """Reads a 16-bit PCM WAV file into stereo float64 channels in [-1.0, 1.0] and its loudness stats."""
    ch_l, ch_r, _, sr, stats = _read_wav_channels_float(path)
    return ch_l, ch_r, sr, stats


def _detect_tail_frames(ch_l: Any, ch_r: Any, sr: int) -> int:
    """Detects the decaying reverb/release tail at the end of a movement in frames.

    Scans backwards in 50 ms windows from the end of the movement while window power
    remains at least 6 dB below the movement's active body power (capped to 45% of
    movement duration or 6.0 s).
    """
    n_frames = len(ch_l)
    win = max(1, int(round(0.05 * sr)))
    n_wins = n_frames // win
    if n_wins < 4:
        return 0

    l_v = np.asarray(ch_l[: n_wins * win], dtype=np.float64).reshape(n_wins, win)
    r_v = np.asarray(ch_r[: n_wins * win], dtype=np.float64).reshape(n_wins, win)
    powers = [
        round(float(x), 12)
        for x in ((np.sum(l_v * l_v, axis=1) + np.sum(r_v * r_v, axis=1)) / (2.0 * win)).tolist()
    ]

    active_powers = sorted(p for p in powers if p > 1e-8)
    if not active_powers:
        return 0

    # 75th percentile of active window powers represents the movement's body level
    body_idx = min(len(active_powers) - 1, int(0.75 * len(active_powers)))
    body_power = active_powers[body_idx]
    tail_threshold = body_power * 0.25  # -6 dB below body level

    max_tail_wins = min(int(round(6.0 / 0.05)), int(n_wins * 0.45))
    tail_wins = 0
    for w in range(n_wins - 1, -1, -1):
        if tail_wins >= max_tail_wins:
            break
        if powers[w] <= tail_threshold:
            tail_wins += 1
        else:
            break

    rem = n_frames - n_wins * win
    if tail_wins == 0:
        return 0
    return min(n_frames, tail_wins * win + rem)


def _apply_edge_ramp(ch_l: Any, ch_r: Any, sr: int, fade_in: bool, fade_out: bool) -> None:
    """Applies a short anti-click micro-ramp at the start and/or end of a buffer in place."""
    n = len(ch_l)
    ramp = min(max(1, int(MIN_FADE_SECONDS * sr)), n // 2)
    if ramp <= 0:
        return
    inv_ramp = 1.0 / float(ramp)
    if fade_in:
        w_in = np.arange(ramp, dtype=np.float64) * inv_ramp
        ch_l[:ramp] *= w_in
        ch_r[:ramp] *= w_in
    if fade_out:
        w_out = (float(ramp - 1) - np.arange(ramp, dtype=np.float64)) * inv_ramp
        ch_l[n - ramp :] *= w_out
        ch_r[n - ramp :] *= w_out


def _soft_limit_slice(buf: Any) -> None:
    """Applies the soft limiter in place to a 1D float buffer slice."""
    room = 1.0 - LIMITER_KNEE
    clean = np.nan_to_num(buf, nan=0.0, posinf=1.0, neginf=-1.0)
    a = np.abs(clean)
    limited = np.where(
        a <= LIMITER_KNEE,
        a,
        LIMITER_KNEE + room * np.tanh((a - LIMITER_KNEE) / room),
    )
    buf[:] = np.copysign(limited, clean)


def _quantize_pcm(buf_l: Any, buf_r: Any, frames: int) -> bytes:
    """Quantizes stereo float buffers in [-1.0, 1.0] to interleaved 16-bit PCM without re-limiting."""
    pcm = np.empty(2 * frames, dtype="<i2")
    for ch, buf in enumerate((buf_l, buf_r)):
        buf_clean = np.clip(np.nan_to_num(buf, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
        pcm[ch::2] = np.round(buf_clean * 32767.0)
    return pcm.tobytes()


def _quantize_pcm_mono(buf_m: Any, frames: int) -> bytes:
    """Quantizes a 1-channel mono float buffer in [-1.0, 1.0] to 16-bit PCM without re-limiting."""
    if frames <= 0:
        return b""
    buf_clean = np.clip(np.nan_to_num(buf_m[:frames], nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
    return np.round(buf_clean * 32767.0).astype("<i2").tobytes()


def _encode_stitched_stereo(buf_l: Any, buf_r: Any, frames: int, audio_format: str) -> bytes:
    """Encodes stitched stereo float buffers as `pcm16`, `pcm24`, or `float32`."""
    if frames <= 0:
        return b""
    if audio_format == "pcm16":
        return _quantize_pcm(buf_l, buf_r, frames)
    if audio_format == "pcm24":
        inter = np.empty(2 * frames, dtype=np.float64)
        inter[0::2] = np.clip(np.nan_to_num(buf_l[:frames], nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
        inter[1::2] = np.clip(np.nan_to_num(buf_r[:frames], nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
        i32 = np.clip(np.round(inter * 8388607.0), -8388607.0, 8388607.0).astype("<i4")
        return i32.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    inter_f = np.empty(2 * frames, dtype="<f4")
    inter_f[0::2] = np.nan_to_num(buf_l[:frames], nan=0.0, posinf=1.0, neginf=-1.0).astype("<f4") + np.float32(0.0)
    inter_f[1::2] = np.nan_to_num(buf_r[:frames], nan=0.0, posinf=1.0, neginf=-1.0).astype("<f4") + np.float32(0.0)
    return inter_f.tobytes()


def _encode_stitched_mono(buf_m: Any, frames: int, audio_format: str) -> bytes:
    """Encodes a stitched 1-channel mono float buffer as `pcm16`, `pcm24`, or `float32`."""
    if frames <= 0:
        return b""
    if audio_format == "pcm16":
        return _quantize_pcm_mono(buf_m, frames)
    if audio_format == "pcm24":
        buf_clean = np.clip(np.nan_to_num(buf_m[:frames], nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
        i32 = np.clip(np.round(buf_clean * 8388607.0), -8388607.0, 8388607.0).astype("<i4")
        return i32.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    buf_clean = np.nan_to_num(buf_m[:frames], nan=0.0, posinf=1.0, neginf=-1.0)
    return (buf_clean.astype("<f4") + np.float32(0.0)).tobytes()


def _movement_name(path: str) -> str:
    """Derives a movement display name from `path`, using `<mvt>` for `<mvt>/render/<file>`."""
    norm = os.path.normpath(path)
    parent = os.path.dirname(norm)
    if os.path.basename(parent) == "render":
        mvt_dir = os.path.basename(os.path.dirname(parent))
        if not mvt_dir or mvt_dir in (".", ".."):
            mvt_dir = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(path))))
        if mvt_dir:
            return mvt_dir
    return os.path.basename(norm)


def stitch_movements(
    input_paths: Sequence[str],
    output_path: str = "suite.wav",
    overlap: Optional[Union[float, str, Sequence[Union[float, str, None]]]] = None,
    gap: Optional[Union[float, str, Sequence[Union[float, str, None]]]] = None,
) -> Dict[str, Any]:
    """Stitches movement WAV files into `output_path`, with *attacca* tail overlaps or silence gaps.

    Args:
        input_paths: Sequence of input WAV file paths in movement order.
        output_path: Destination WAV file path for the stitched suite.
        overlap: Overlap specification across movement transitions, in seconds:
            - `None` or `"auto"`: places movement N+1's downbeat at movement N's
              `timeline_seconds` end (when present in the WAV or sidecar JSON),
              falling back to decaying-tail detection for external WAVs.
            - A single `float` or numeric string (e.g. `2.0`, `"0"`): fixed overlap
              duration in seconds (>= 0.0) on every transition.
            - A comma-separated string (e.g. `"auto,auto,0,auto"`) or sequence of
              `len(input_paths) - 1` items mixing `"auto"`/`None` and seconds.
        gap: Silence gap specification across movement transitions, in seconds:
            - `None` (default): `0.0` seconds (no gap; transitions follow `overlap`).
            - A single `float` or numeric string (e.g. `1.5`, `"2.0"`): digital silence
              duration in seconds (>= 0.0) inserted after every movement before the next
              movement starts (disables auto-overlap on transitions where `gap > 0`).
            - A comma-separated string (e.g. `"0,1.5,0"`) or sequence of
              `len(input_paths) - 1` items specifying non-negative seconds (`None` = `0.0`)
              on each transition. Cannot be combined with a positive `overlap` on the same transition.

    Returns:
        Dictionary report with suite loudness metrics (`peak`, `peak_db`, `true_peak_db`,
        `rms_db`, `lufs`, `loudness_range_lu`, `climax_headroom_db`), `timeline_seconds`,
        per-movement metrics and start/overlap/gap positions, `lufs_min`, `lufs_max`,
        and `lufs_spread_db`.
    """
    if not input_paths:
        raise ValueError("stitch requires at least one input WAV file")

    n_transitions = max(0, len(input_paths) - 1)
    overlap_specs = _parse_overlap_specs(overlap, n_transitions)
    gap_specs = _parse_gap_specs(gap, n_transitions)
    for i in range(n_transitions):
        if gap_specs[i] > 0.0 and overlap_specs[i] is not None and overlap_specs[i] > 0.0:
            raise ValueError(
                f"transition {i + 1} cannot combine positive overlap ({overlap_specs[i]}s) "
                f"and gap ({gap_specs[i]}s); use overlap=0 (or omit --overlap) on transitions with a gap"
            )

    loaded: List[Tuple[str, Any, Any, int, int, Dict[str, Any], Optional[float]]] = []
    in_formats: List[str] = []
    common_sr: Optional[int] = None
    for p in input_paths:
        ch_l, ch_r, in_ch, sr, stats, in_fmt = _read_wav_channels_and_format(p)
        if common_sr is None:
            common_sr = sr
        elif sr != common_sr:
            raise ValueError(
                f"sample rate mismatch: {input_paths[0]} is {common_sr} Hz, but {p} is {sr} Hz"
            )
        tl_sec = _read_wav_timeline_seconds(p)
        loaded.append((p, ch_l, ch_r, in_ch, sr, stats, tl_sec))
        in_formats.append(in_fmt)

    sr = common_sr or 44100
    n_mvts = len(loaded)
    out_channels = 1 if (loaded and all(item[3] == 1 for item in loaded)) else 2
    if in_formats and all(f == "pcm24" for f in in_formats):
        out_format = "pcm24"
    elif in_formats and all(f in ("float32", "float64") for f in in_formats):
        out_format = "float32"
    else:
        out_format = "pcm16"

    # Determine overlap and gap frames after each movement i (before movement i + 1)
    overlaps_frames: List[int] = []
    gaps_frames: List[int] = []
    for i in range(n_mvts):
        if i == n_mvts - 1:
            overlaps_frames.append(0)
            gaps_frames.append(0)
            continue
        if gap_specs[i] > 0.0:
            overlaps_frames.append(0)
            gaps_frames.append(max(0, int(round(gap_specs[i] * sr))))
            continue
        gaps_frames.append(0)
        cur_len = len(loaded[i][1])
        next_len = len(loaded[i + 1][1])
        spec_i = overlap_specs[i]
        tl_sec = loaded[i][6]
        if spec_i is not None:
            max_ov = max(0, min(cur_len, next_len) - 1) if min(cur_len, next_len) > 0 else 0
            ov = min(int(round(float(spec_i) * sr)), max_ov)
        elif tl_sec is not None and tl_sec > 0.0:
            tl_frames = min(cur_len, max(1 if cur_len > 0 else 0, int(round(tl_sec * sr))))
            ov = max(0, cur_len - tl_frames)
        else:
            max_ov = max(0, min(cur_len, next_len) - 1) if min(cur_len, next_len) > 0 else 0
            detected = _detect_tail_frames(loaded[i][1], loaded[i][2], sr)
            ov = min(detected, max_ov)
        overlaps_frames.append(max(0, ov))

    # Compute start frame of each movement and total frames of the suite
    start_frames: List[int] = []
    cur_start = 0
    for i, (_, ch_l, _, _, _, _, _) in enumerate(loaded):
        start_frames.append(cur_start)
        m_len = len(ch_l)
        cur_start += max(0, m_len - overlaps_frames[i]) + gaps_frames[i]
    total_frames = max(0, start_frames[-1] + len(loaded[-1][1])) if loaded else 0

    mix_l = np.zeros(total_frames, dtype=np.float64)
    mix_r = np.zeros(total_frames, dtype=np.float64)

    movements_report: List[Dict[str, Any]] = []
    for i, (path, ch_l, ch_r, in_ch, _, stats, tl_sec) in enumerate(loaded):
        m_len = len(ch_l)
        st_f = start_frames[i]
        if st_f + m_len > total_frames:
            m_len = max(0, total_frames - st_f)
            ch_l = ch_l[:m_len]
            ch_r = ch_r[:m_len]
        ov_prev = overlaps_frames[i - 1] if i > 0 else 0
        ov_next = overlaps_frames[i]
        gap_next = gaps_frames[i]
        _apply_edge_ramp(ch_l, ch_r, sr, fade_in=(ov_prev > 0), fade_out=(ov_next > 0))

        if m_len > 0:
            mix_l[st_f : st_f + m_len] += ch_l
            mix_r[st_f : st_f + m_len] += ch_r

        m_tl_sec = round(float(tl_sec), 3) if (tl_sec is not None and tl_sec > 0.0) else stats["duration_seconds"]
        m_entry: Dict[str, Any] = {
            "index": i + 1,
            "path": path,
            "name": _movement_name(path),
        }
        if in_ch == 1:
            m_entry["channels"] = 1
        m_entry.update({
            "start_seconds": round(st_f / sr, 3),
            "timeline_seconds": m_tl_sec,
            "duration_seconds": stats["duration_seconds"],
            "overlap_seconds": round(ov_next / sr, 3),
            "gap_seconds": round(gap_next / sr, 3),
            "peak": stats["peak"],
            "peak_db": stats["peak_db"],
            "true_peak_db": stats["true_peak_db"],
            "rms_db": stats["rms_db"],
            "lufs": stats["lufs"],
        })
        if in_ch == 1:
            m_entry["lufs_note"] = MONO_LUFS_NOTE
        m_entry["loudness_range_lu"] = stats["loudness_range_lu"]
        m_entry["climax_headroom_db"] = stats["climax_headroom_db"]
        movements_report.append(m_entry)

    if loaded:
        last_len = len(loaded[-1][1])
        last_tl = loaded[-1][6]
        if last_tl is not None and last_tl > 0.0:
            last_tl_frames = min(last_len, max(0, int(round(last_tl * sr))))
        else:
            last_tl_frames = last_len
        suite_tl_frames = start_frames[-1] + last_tl_frames
    else:
        suite_tl_frames = 0
    suite_timeline_seconds = round(suite_tl_frames / sr, 3)

    if total_frames > 0:
        pre_limiter_peak = float(max(np.max(np.abs(mix_l)), np.max(np.abs(mix_r))))
        limited_up_to = 0
        for i in range(n_mvts - 1):
            ov = overlaps_frames[i]
            if ov <= 0:
                continue
            ov_start = max(limited_up_to, start_frames[i + 1])
            ov_end = min(total_frames, start_frames[i + 1] + ov)
            if ov_end > ov_start:
                _soft_limit_slice(mix_l[ov_start:ov_end])
                _soft_limit_slice(mix_r[ov_start:ov_end])
                limited_up_to = ov_end
    else:
        pre_limiter_peak = 0.0

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if total_frames > 0:
        encoded_bytes = (
            _encode_stitched_mono(mix_l, total_frames, out_format)
            if out_channels == 1
            else _encode_stitched_stereo(mix_l, mix_r, total_frames, out_format)
        )
    else:
        encoded_bytes = b""
    with _WavWriter(output_path, out_channels, sr, out_format) as wf:
        wf.writeframes(encoded_bytes)
    if suite_tl_frames > 0:
        _append_wav_timeline_chunk(output_path, suite_tl_frames / sr)
    if movements_report:
        _append_wav_suite_manifest_chunk(output_path, movements_report)

    suite_stats = analyze_wav(output_path, lufs=True)
    dual_mono_offset_lu = 10.0 * math.log10(2.0)  # +3.0103 LU when 1ch mono is upmixed to 2ch stereo

    def _suite_equiv_lufs(m: Dict[str, Any]) -> float:
        val = float(m["lufs"])
        if out_channels == 2 and m.get("channels") == 1:
            return val + dual_mono_offset_lu
        return val

    def _fmt_mvt_warn_lufs(m: Dict[str, Any]) -> str:
        if out_channels == 2 and m.get("channels") == 1:
            eq = _suite_equiv_lufs(m)
            return f"{m['name']} at {eq:.1f} LUFS ({m['lufs']:.1f} LUFS mono upmixed to dual-mono)"
        return f"{m['name']} at {m['lufs']:.1f} LUFS"

    mvts_with_lufs = [m for m in movements_report if m["lufs"] is not None]
    lufs_vals = [_suite_equiv_lufs(m) for m in mvts_with_lufs]
    rms_vals = [m["rms_db"] for m in movements_report if m["rms_db"] is not None and m["rms_db"] > _SILENCE_DB]

    if lufs_vals:
        lufs_min = round(min(lufs_vals), 1) + 0.0
        lufs_max = round(max(lufs_vals), 1) + 0.0
        lufs_spread_db = round(lufs_max - lufs_min, 1) + 0.0
    else:
        lufs_min = None
        lufs_max = None
        lufs_spread_db = round(max(rms_vals) - min(rms_vals), 1) + 0.0 if len(rms_vals) >= 2 else 0.0

    warnings: List[str] = []
    if len(mvts_with_lufs) >= 2 and lufs_spread_db > 4.0:
        quietest = min(mvts_with_lufs, key=_suite_equiv_lufs)
        loudest = max(mvts_with_lufs, key=_suite_equiv_lufs)
        warnings.append(
            f"movement loudness spread is {lufs_spread_db:.1f} LU "
            f"({_fmt_mvt_warn_lufs(quietest)} vs {_fmt_mvt_warn_lufs(loudest)}); "
            f"adjust run_track(gain_db=...) to balance movements"
        )
    if pre_limiter_peak > 1.0:
        sugg = round(20.0 * math.log10(1.0 / pre_limiter_peak), 1)
        warnings.append(
            f"overlap sum peaked at {pre_limiter_peak:.2f} before soft-limiting "
            f"(suggested gain reduction: {sugg:+.1f} dB)"
        )

    res: Dict[str, Any] = {
        "ok": True,
        "output": output_path,
    }
    if out_channels == 1:
        res["channels"] = 1
    if out_format != "pcm16":
        res["format"] = out_format
    res.update({
        "timeline_seconds": suite_timeline_seconds,
        "duration_seconds": suite_stats["duration_seconds"],
        "peak": suite_stats["peak"],
        "peak_db": suite_stats["peak_db"],
        "true_peak_db": suite_stats["true_peak_db"],
        "rms_db": suite_stats["rms_db"],
        "lufs": suite_stats["lufs"],
    })
    if out_channels == 1:
        res["lufs_note"] = MONO_LUFS_NOTE
    res.update({
        "loudness_range_lu": suite_stats["loudness_range_lu"],
        "climax_headroom_db": suite_stats["climax_headroom_db"],
        "pre_limiter_peak": round(pre_limiter_peak, 4),
        "lufs_min": lufs_min,
        "lufs_max": lufs_max,
        "lufs_spread_db": lufs_spread_db,
        "movements": movements_report,
        "warnings": warnings,
    })
    return res


def format_stitch_report(report: Dict[str, Any]) -> str:
    """Formats the stitch report as human/agent-readable text."""
    if not report.get("ok", False):
        return f"ERROR: {report.get('error', 'stitch failed')}"

    mvts = report.get("movements", [])
    suite_mono = report.get("channels") == 1 or bool(report.get("lufs_note"))
    suite_mono_tag = MONO_LUFS_TEXT_SUFFIX if suite_mono else ""
    lufs_str = (
        f"{report['lufs']:.1f} LUFS{suite_mono_tag}"
        if report.get("lufs") is not None
        else f"rms={report.get('rms_db', _SILENCE_DB):.1f}dB"
    )
    spread = report.get("lufs_spread_db", 0.0)
    tp_suite = (
        f", true_peak={report['true_peak_db']:.1f}dBTP"
        if report.get("true_peak_db") is not None
        else ""
    )
    lra_suite = (
        f", LRA={report['loudness_range_lu']:.1f}LU"
        if report.get("loudness_range_lu") is not None
        else ""
    )
    climax_suite = (
        f", climax_headroom={report['climax_headroom_db']:.1f}dB"
        if report.get("climax_headroom_db") is not None
        else ""
    )
    lines = [
        f"OK: {report['output']} ({len(mvts)} movements, {report['duration_seconds']:.2f}s, "
        f"peak={report['peak_db']:.1f}dB{tp_suite}, {lufs_str}, spread={spread:.1f}LU{lra_suite}{climax_suite})"
    ]
    for m in mvts:
        m_mono = m.get("channels") == 1 or bool(m.get("lufs_note"))
        m_mono_tag = MONO_LUFS_TEXT_SUFFIX if m_mono else ""
        m_lufs = f"{m['lufs']:.1f} LUFS{m_mono_tag}" if m.get("lufs") is not None else "n/a"
        m_tp = (
            f" true_peak={m['true_peak_db']:.1f}dBTP"
            if m.get("true_peak_db") is not None
            else ""
        )
        m_gap = (
            f" gap={m['gap_seconds']:.2f}s"
            if m.get("gap_seconds", 0.0) > 0
            else ""
        )
        lines.append(
            f"  {m['index']}. {m['name']}: start={m['start_seconds']:.2f}s "
            f"dur={m['duration_seconds']:.2f}s overlap={m['overlap_seconds']:.2f}s{m_gap} "
            f"peak={m['peak_db']:.1f}dB{m_tp} rms={m['rms_db']:.1f}dB lufs={m_lufs}"
        )
    for w in report.get("warnings", []):
        lines.append(f"  warning: {w}")
    return "\n".join(lines)
