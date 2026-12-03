"""`monochord check`: dry-run a script and report problems and statistics, without side effects.

Nothing is written, played or left running: `run_track` blocks hand their finished
session to an observer instead of rendering to disk, and `sync` never blocks.
The report is a plain dict (see `check_script`) that serializes to JSON.

Python stops at the first exception, so a failing script reports that one error
(with its line number) plus whatever was scheduled before it.
"""

import ast
import contextlib
import ctypes
import io
import json
import math
import os
import sys
import threading
import traceback
from array import array
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from monochord.backend.native.engine import (
    NativeSynthBackend,
    _event_is_audible,
    check_section_onset_stacking,
    compute_section_event_stats,
    find_fx_trigger_times,
)
import numpy as np
from monochord.backend.native.oscillators import canonical_synth
from monochord.core.clock import Clock
from monochord.core.notes import _strip_colon
from monochord.loudness import (
    MONO_LUFS_NOTE,
    MONO_LUFS_TEXT_SUFFIX,
    analyze_pcm,
    check_mix_health_advisories,
    empty_spectrum_db,
    extract_mix_health_context,
)
from monochord.runner import (
    DEFAULT_TIMEOUT,
    _STDOUT_LIMIT,
    _Aborted,
    _abort_thread,
    _error_info,
    run_script_in_thread,
)


_SYNTH_RENDER_RATES: Dict[str, float] = {
    "sine": 0.0018,
    "beep": 0.0018,
    "saw": 0.0020,
    "sawtooth": 0.0020,
    "square": 0.0024,
    "pulse": 0.0024,
    "tri": 0.0019,
    "triangle": 0.0019,
    "dsaw": 0.0024,
    "prophet": 0.0024,
    "fm": 0.0040,
    "noise": 0.0015,
    "pink_noise": 0.0028,
    "pink": 0.0028,
    "pnoise": 0.0028,
    "additive": 0.0076,
    "modal": 0.0076,
    "pluck": 0.0120,
    "karplus": 0.0120,
    "piano": 0.0200,
    "formant": 0.0055,
    "vocal": 0.0055,
    "voice": 0.0055,
}


_TAIL_FX_NAMES = frozenset({"reverb", "gverb", "convolve", "convolution", "ir", "echo", "delay"})


def _fx_node_bus(node: Any) -> Optional[str]:
    if node is None:
        return None
    b = getattr(node, "bus", None)
    if b:
        return str(b)
    params = getattr(node, "params", None) or {}
    pb = params.get("bus")
    return str(pb) if pb else None


def estimate_render_time(
    notes: Sequence[Any],
    samples: Sequence[Any],
    fx_nodes: Sequence[Any],
    duration_seconds: float,
    *,
    bus_parent_bus: Optional[Mapping[str, Optional[str]]] = None,
    bus_send_levels: Optional[Mapping[str, float]] = None,
    bus_send_parent: Optional[Mapping[str, Optional[str]]] = None,
    bus_parents: Optional[Mapping[str, Optional[str]]] = None,
    sections: Optional[Sequence[Any]] = None,
    from_seconds: Optional[float] = None,
    to_seconds: Optional[float] = None,
) -> float:
    """Estimates the offline audio render time in seconds.

    Accounts for per-synth voice synthesis and modifiers, sample mixing,
    per-FX DSP and breakpoint-automation rates, per-stem twin FX processors
    for shared/nested insert FX, per-thread/per-bus/per-section telemetry,
    master bus processing, and optional excerpt windowing (`from_seconds`,
    `to_seconds`, including FX preroll when `from_seconds > 0`).
    """
    total_dur = max(0.0, float(duration_seconds))
    if not notes and not samples and not fx_nodes and total_dur <= 0.0:
        return 0.0

    has_window = (from_seconds is not None and float(from_seconds) > 0.0) or (to_seconds is not None)
    if has_window:
        win_start = max(0.0, float(from_seconds)) if from_seconds is not None else 0.0
        win_end = min(total_dur, float(to_seconds)) if to_seconds is not None else total_dur
        if win_end <= win_start:
            return 0.0
        if win_start > 0.0 and fx_nodes:
            has_tail_near = any(
                getattr(n, "name", "") in _TAIL_FX_NAMES
                and float(getattr(n, "start_time", 0.0) or 0.0) < win_start
                and float(getattr(n, "end_time", total_dur) or 0.0) > max(0.0, win_start - 4.0)
                for n in fx_nodes
            )
            preroll_sec = min(win_start, 3.0 if has_tail_near else 2.0)
        else:
            preroll_sec = 0.0
        compute_start = max(0.0, win_start - preroll_sec)
        compute_end = win_end
        compute_dur = max(0.0, compute_end - compute_start)
        win_ratio = (compute_dur / total_dur) if total_dur > 1e-9 else 1.0
    else:
        win_start = 0.0
        win_end = total_dur
        compute_start = 0.0
        compute_end = total_dur
        compute_dur = total_dur
        win_ratio = 1.0

    def _clip_event_dur(ev: Any, raw_dur: float) -> float:
        if not has_window:
            return raw_dur
        ev_start = getattr(ev, "start_time", None)
        if ev_start is None:
            return raw_dur * win_ratio
        s0 = float(ev_start)
        ev_end = getattr(ev, "end_time", None)
        s1 = float(ev_end) if ev_end is not None else (s0 + raw_dur)
        return max(0.0, min(s1, compute_end) - max(s0, compute_start))

    # Synthesis rates (seconds of compute per second of audio)
    t_voices = 0.0
    threads: Set[str] = set()
    buses: Set[str] = set()
    active_notes: List[Any] = []
    active_samples: List[Any] = []
    bus_parent_bus_map = bus_parent_bus or {}
    bus_send_levels_map = bus_send_levels or {}
    bus_send_parent_map = bus_send_parent or {}
    bus_parents_map = bus_parents or {}

    for e in notes:
        raw_dur = float(getattr(e, "duration", 0.0) or 0.0)
        if raw_dur <= 0.0:
            continue
        dur = _clip_event_dur(e, raw_dur)
        if dur <= 0.0:
            continue
        active_notes.append(e)
        src = getattr(e, "source", None)
        if src:
            threads.add(str(src))
        for b_attr in ("bus", "insert_bus", "send_bus"):
            b_val = getattr(e, b_attr, None)
            if b_val:
                buses.add(str(b_val))

        synth = getattr(e, "synth", None)
        s_name = _strip_colon(synth).lower() if isinstance(synth, str) else ""
        rate = _SYNTH_RENDER_RATES.get(s_name, 0.0060) if s_name else 0.0060
        ep = getattr(e, "extra_params", None) or {}

        has_vib = (
            float(ep.get("vibrato_rate", 0.0) or 0.0) > 0.0
            and float(ep.get("vibrato_depth", 0.0) or 0.0) > 0.0
        )
        f_env = getattr(e, "freq_env", None)
        has_f_env = (
            f_env is not None and isinstance(f_env, (list, tuple)) and len(f_env) > 1
        )
        has_slide = has_f_env or (
            getattr(e, "target_freq", None) is not None
            and float(getattr(e, "slide_dur", 0.0) or 0.0) > 0.0
        )

        if s_name in ("additive", "modal"):
            partials = ep.get("partials")
            ratios = ep.get("ratios")
            p_decay = ep.get("partial_decay")
            n_part = min(
                16,
                max(
                    len(partials) if isinstance(partials, (list, tuple)) else 0,
                    len(ratios) if isinstance(ratios, (list, tuple)) else 0,
                    len(p_decay) if isinstance(p_decay, (list, tuple)) else 0,
                    4,
                ),
            )
            has_decay = p_decay is not None and (
                (isinstance(p_decay, (int, float)) and float(p_decay) > 0.0)
                or (
                    isinstance(p_decay, (list, tuple))
                    and any(float(x) > 0.0 for x in p_decay)
                )
            )
            rate = 0.0018 + n_part * (0.00165 if has_decay else 0.00145)
        elif s_name in ("pluck", "karplus"):
            rate = 0.0300 if (has_vib or has_slide) else 0.0120
        elif s_name in ("formant", "vocal", "voice"):
            vowel = ep.get("vowel", "a")
            target_vowel = ep.get("target_vowel")
            vowel_env = ep.get("vowel_env")
            is_morph = (
                (isinstance(vowel_env, (list, tuple)) and len(vowel_env) > 1)
                or isinstance(vowel, (list, tuple))
                or (target_vowel is not None and target_vowel != vowel)
            )
            if is_morph:
                if isinstance(vowel_env, (list, tuple)) and len(vowel_env) > 1:
                    morph_dur = min(raw_dur, max(0.0, float(vowel_env[-1][0])))
                elif ep.get("vowel_dur") is not None:
                    morph_dur = min(raw_dur, max(0.0, float(ep.get("vowel_dur"))))
                else:
                    morph_dur = raw_dur
                start_t = getattr(e, "start_time", None)
                aligned = (
                    start_t is not None
                    and int(round(float(start_t) * 44100)) % 16 == 0
                )
                morph_rate = 0.0140 if aligned else 0.0450
                static_dur = max(0.0, raw_dur - morph_dur)
                rate = (morph_dur * morph_rate + static_dur * 0.0055) / raw_dur
            else:
                rate = 0.0055

        if has_vib and s_name not in ("pluck", "karplus"):
            rate += 0.0020

        if getattr(e, "body", None) is not None or ep.get("body") is not None:
            rate += 0.0060
        noise_val = getattr(e, "noise", None)
        if noise_val is None:
            noise_val = ep.get("noise", 0.0)
        if float(noise_val or 0.0) > 0.0:
            rate += 0.0055

        c_env = getattr(e, "cutoff_env", None)
        c_peak = getattr(e, "cutoff_peak", None)
        res_val = float(getattr(e, "res", 0.0) or 0.0)
        if c_env is not None and isinstance(c_env, (list, tuple)) and len(c_env) > 0:
            env_end = min(raw_dur, max(0.0, float(c_env[-1][0])))
            seg_cost = min(0.0090, len(c_env) * 0.000040)
            svf_rate = 0.0045 + seg_cost
            rate += (env_end * svf_rate + max(0.0, raw_dur - env_end) * 0.0010) / raw_dur
        elif c_peak is not None:
            c_dec = float(getattr(e, "cutoff_decay", 0.5) or 0.5)
            svf_dur = min(raw_dur, max(0.05, c_dec))
            rate += (svf_dur * 0.0045 + max(0.0, raw_dur - svf_dur) * 0.0010) / raw_dur
        elif res_val > 0.0:
            rate += 0.0038
        elif getattr(e, "cutoff", None) is not None:
            rate += 0.0010

        if has_f_env:
            rate += 0.0090 + min(0.0055, len(f_env) * 0.000030)
        for env_attr in ("amp_env", "pan_env"):
            env_list = getattr(e, env_attr, None)
            if (
                env_list is not None
                and isinstance(env_list, (list, tuple))
                and len(env_list) > 1
            ):
                rate += 0.0007 + min(0.0030, len(env_list) * 0.000012)

        t_voices += dur * rate + 0.00045

    for se in samples:
        raw_dur = float(getattr(se, "duration", None) or 1.0)
        dur = _clip_event_dur(se, raw_dur)
        if dur <= 0.0:
            continue
        active_samples.append(se)
        src = getattr(se, "source", None)
        if src:
            threads.add(str(src))
        for b_attr in ("bus", "insert_bus", "send_bus"):
            b_val = getattr(se, b_attr, None)
            if b_val:
                buses.add(str(b_val))
        s_rate = 0.0032
        if (
            getattr(se, "cutoff", None) is not None
            or getattr(se, "cutoff_env", None) is not None
        ):
            s_rate += 0.0015
        t_voices += dur * s_rate + 0.00018

    active_fx: List[Tuple[Any, float]] = []
    for node in fx_nodes:
        fx_s = float(getattr(node, "start_time", 0.0) or 0.0)
        fx_e = float(getattr(node, "end_time", 0.0) or 0.0)
        if has_window:
            fx_dur = max(0.0, min(fx_e, compute_end) - max(fx_s, compute_start))
            if fx_dur <= 0.0:
                continue
        else:
            fx_dur = max(0.0, fx_e - fx_s)
        active_fx.append((node, fx_dur))
        nb = _fx_node_bus(node)
        if nb:
            buses.add(nb)
    for b_map in (bus_parent_bus_map, bus_send_levels_map, bus_send_parent_map, bus_parents_map):
        for k in b_map:
            if k:
                buses.add(str(k))
    for v in bus_parent_bus_map.values():
        if v:
            buses.add(str(v))
    for v in bus_send_parent_map.values():
        if v:
            buses.add(str(v))

    all_events = active_notes + active_samples
    send_bus_names: Set[str] = (
        {str(b) for b in bus_send_levels_map if b}
        | {str(p) for p in bus_send_parent_map.values() if p}
        | {
            str(getattr(e, "send_bus", None) or getattr(e, "bus", None))
            for e in all_events
            if (
                getattr(e, "send_bus", None)
                or (getattr(e, "insert_bus", None) is None and getattr(e, "bus", None))
            )
            and getattr(e, "send", None) is not None
        }
    )

    n_threads = max(1, len(threads)) if (active_notes or active_samples) else len(threads)
    n_stems = max(1, n_threads + len(buses))
    stems_active = (len(threads) > 1) or (len(buses) > 0)

    # Count per-stem twin FX processors spawned by NativeSynthBackend for shared
    # or nested insert FX (send-bus FX run once on the summed send buffer).
    fx_by_id: Dict[str, Any] = {}
    bus_fx_map: Dict[str, List[str]] = {}
    for node, _ in active_fx:
        fid = getattr(node, "fx_id", None)
        if fid:
            fid_s = str(fid)
            fx_by_id[fid_s] = node
            nb = _fx_node_bus(node)
            if nb:
                bus_fx_map.setdefault(nb, []).append(fid_s)

    send_bus_fx_ids = {fid for fid, n in fx_by_id.items() if _fx_node_bus(n) in send_bus_names}
    insert_fx_ids = set(fx_by_id.keys()) - send_bus_fx_ids

    fx_twins: Dict[str, int] = {}
    if stems_active and insert_fx_ids:
        active_stems_for_fx: Dict[str, Set[str]] = {fid: set() for fid in insert_fx_ids}
        all_thread_names = set(threads) if threads else ({"main"} if all_events else set())
        all_send_stems = {f"stem_{b}" for b in buses if b in send_bus_names}

        for fid in insert_fx_ids:
            if fid.startswith("global_"):
                active_stems_for_fx[fid].update(all_thread_names)
                active_stems_for_fx[fid].update(all_send_stems)

        def _add_fx_chain(start_fid: str, stem_name: str) -> None:
            curr: Optional[str] = start_fid
            vis: Set[str] = set()
            while curr and curr in fx_by_id and curr not in vis:
                vis.add(curr)
                if curr in active_stems_for_fx:
                    active_stems_for_fx[curr].add(stem_name)
                curr = getattr(fx_by_id[curr], "parent_id", None)

        for b_name in buses:
            if b_name not in send_bus_names:
                continue
            b_stem = f"stem_{b_name}"
            curr_b: Optional[str] = b_name
            vis_b: Set[str] = set()
            while curr_b and curr_b not in vis_b:
                vis_b.add(curr_b)
                if curr_b != b_name and curr_b not in send_bus_names:
                    for b_fid in bus_fx_map.get(curr_b, ()):
                        if b_fid in active_stems_for_fx:
                            active_stems_for_fx[b_fid].add(b_stem)
                p_fid = bus_parents_map.get(curr_b)
                if p_fid:
                    _add_fx_chain(str(p_fid), b_stem)
                for b_fid in bus_fx_map.get(curr_b, ()):
                    pid = getattr(fx_by_id[b_fid], "parent_id", None)
                    if pid and _fx_node_bus(fx_by_id.get(pid)) != curr_b:
                        _add_fx_chain(pid, b_stem)
                nxt_b = bus_parent_bus_map.get(curr_b)
                curr_b = str(nxt_b) if nxt_b else None

        for e in all_events:
            amp_val = getattr(e, "amp", 1.0)
            if isinstance(amp_val, (int, float)) and amp_val <= 0.0:
                continue
            s_name_ev = str(getattr(e, "source", None) or "main")
            ev_fid = getattr(e, "fx_id", None)
            if ev_fid:
                _add_fx_chain(str(ev_fid), s_name_ev)
            ins_b = getattr(e, "insert_bus", None)
            if not ins_b:
                ev_b = getattr(e, "bus", None)
                if ev_b and str(ev_b) not in send_bus_names and getattr(e, "send", None) is None:
                    ins_b = ev_b
            curr_ib: Optional[str] = str(ins_b) if ins_b else None
            vis_ib: Set[str] = set()
            while curr_ib and curr_ib not in vis_ib:
                vis_ib.add(curr_ib)
                if curr_ib not in send_bus_names:
                    for b_fid in bus_fx_map.get(curr_ib, ()):
                        if b_fid in active_stems_for_fx:
                            active_stems_for_fx[b_fid].add(s_name_ev)
                    p_fid = bus_parents_map.get(curr_ib)
                    if p_fid:
                        _add_fx_chain(str(p_fid), s_name_ev)
                nxt_ib = bus_parent_bus_map.get(curr_ib)
                curr_ib = str(nxt_ib) if nxt_ib else None

        def _downstream(fid: str) -> List[str]:
            out: List[str] = []
            node = fx_by_id[fid]
            pid = getattr(node, "parent_id", None)
            if pid and pid in insert_fx_ids:
                out.append(pid)
            nb = _fx_node_bus(node)
            p_nb = _fx_node_bus(fx_by_id.get(pid)) if pid else None
            if nb and nb not in send_bus_names and p_nb != nb:
                curr_b_d: Optional[str] = nb
                vis_b_d: Set[str] = {curr_b_d}
                while curr_b_d:
                    p_bus = bus_parent_bus_map.get(curr_b_d)
                    if not p_bus or p_bus in vis_b_d:
                        break
                    vis_b_d.add(p_bus)
                    if p_bus in send_bus_names:
                        curr_b_d = p_bus
                        continue
                    for p_bfid in bus_fx_map.get(p_bus, ()):
                        if p_bfid in insert_fx_ids and p_bfid not in out:
                            out.append(p_bfid)
                    p_pid = bus_parents_map.get(p_bus)
                    if p_pid and str(p_pid) in insert_fx_ids and str(p_pid) not in out:
                        out.append(str(p_pid))
                    curr_b_d = p_bus
            return out

        changed = True
        while changed:
            changed = False
            for fid in insert_fx_ids:
                st = active_stems_for_fx[fid]
                if not st:
                    continue
                for dfid in _downstream(fid):
                    before = len(active_stems_for_fx[dfid])
                    active_stems_for_fx[dfid].update(st)
                    if len(active_stems_for_fx[dfid]) > before:
                        changed = True

        fx_has_send_return: Set[str] = set()
        if send_bus_names:
            stack = list(send_bus_fx_ids)
            for sb in send_bus_names:
                curr_sb: Optional[str] = sb
                vis_sb: Set[str] = set()
                while curr_sb and curr_sb not in vis_sb:
                    vis_sb.add(curr_sb)
                    for b_fid in bus_fx_map.get(curr_sb, ()):
                        stack.append(b_fid)
                    sb_pid = bus_parents_map.get(curr_sb)
                    if sb_pid and str(sb_pid) in fx_by_id:
                        stack.append(str(sb_pid))
                    nxt_sb = bus_parent_bus_map.get(curr_sb) or bus_send_parent_map.get(curr_sb)
                    curr_sb = str(nxt_sb) if nxt_sb else None
            vis_sr: Set[str] = set()
            while stack:
                curr_sr = stack.pop()
                if curr_sr in vis_sr or curr_sr not in fx_by_id:
                    continue
                vis_sr.add(curr_sr)
                if curr_sr in insert_fx_ids:
                    fx_has_send_return.add(curr_sr)
                pid = getattr(fx_by_id[curr_sr], "parent_id", None)
                if pid and pid in fx_by_id and pid not in vis_sr:
                    stack.append(pid)
                nb = _fx_node_bus(fx_by_id[curr_sr])
                if nb:
                    pb = bus_parent_bus_map.get(nb)
                    if pb:
                        for p_bfid in bus_fx_map.get(pb, ()):
                            if p_bfid not in vis_sr:
                                stack.append(p_bfid)

        for fid in insert_fx_ids:
            st = active_stems_for_fx[fid]
            if len(st) > 1 or (len(st) == 1 and fid in fx_has_send_return):
                fx_twins[fid] = len(st)
            else:
                fx_twins[fid] = 0

    # FX processing rates (calibrated to uncontended check --audio / render DSP + telemetry)
    t_fx = 0.0
    for node, dur in active_fx:
        name = getattr(node, "name", "")
        params = getattr(node, "params", None) or {}
        param_envs = params.get("_param_envs") or {}

        def _has_env(p_name: str) -> bool:
            return (p_name in param_envs) or isinstance(params.get(p_name), (list, tuple))

        if name in ("reverb", "gverb"):
            rate = 0.0360 if (_has_env("room") or _has_env("damp")) else 0.0280
        elif name in ("convolve", "convolution", "ir"):
            ir_sec = 1.0
            ir_arg = params.get("ir")
            if isinstance(ir_arg, str) and ir_arg.strip():
                try:
                    from .core.samples import get_sample, resolve_sample_path
                    buf = get_sample(resolve_sample_path(ir_arg.strip()))
                    if buf.sample_rate > 0:
                        ir_sec = max(0.01, buf.n_frames / float(buf.sample_rate))
                except Exception:
                    pass
            rate = 0.0090 + 0.0050 * ir_sec
        elif name in ("flanger", "chorus"):
            rate = 0.0100
        elif name == "body":
            rate = 0.0095
        elif name == "eq":
            n_auto = 0
            n_static = 0
            for bp in ("low_shelf", "mid_gain", "high_shelf"):
                if _has_env(bp):
                    n_auto += 1
                else:
                    val = params.get(bp, 0.0)
                    if isinstance(val, (int, float)) and abs(float(val)) > 1e-6:
                        n_static += 1
            if n_auto == 0 and n_static == 0:
                n_static = 1
            rate = 0.0010 + n_static * 0.0022 + n_auto * 0.0450
        elif name in ("lpf", "hpf", "bpf"):
            has_tv = _has_env("cutoff") or _has_env("res") or (params.get("cutoff_end") is not None)
            rate = 0.0100 if has_tv else 0.0030
        elif name in ("echo", "delay", "slicer", "vowel"):
            rate = 0.0055
        elif name == "compressor":
            rate = 0.0095 if params.get("true_peak") else 0.0038
        elif name == "distortion":
            rate = 0.0060 if _has_env("distort") else 0.0045
        elif name == "sidechain":
            rate = 0.0035
        else:
            rate = 0.0025
        fid = getattr(node, "fx_id", None)
        n_twins = fx_twins.get(str(fid), 0) if fid else 0
        # Twin stem FX skip master GR/distortion telemetry and settled silent blocks
        twin_weight = 0.90 if name in _TAIL_FX_NAMES else 0.72
        eff_instances = 1.0 + twin_weight * n_twins
        # Per-node buffer allocation and Python overhead
        node_overhead = 0.0015
        t_fx += eff_instances * (dur * rate + node_overhead)

    # Master track mixing, per-stem/per-section telemetry, soft limiter, and loudness analysis
    stem_rate = 0.0180 + (max(0, n_stems - 1) * 0.0110 if stems_active else 0.0)
    t_mix = compute_dur * stem_rate
    if sections:
        sec_dur = 0.0
        for sec in sections:
            if isinstance(sec, Mapping):
                st_s = float(sec.get("_start_seconds", sec.get("start_seconds", 0.0)) or 0.0)
                en_s = float(sec.get("_end_seconds", sec.get("end_seconds", 0.0)) or 0.0)
            else:
                st_s = float(getattr(sec, "_start_seconds", getattr(sec, "start_seconds", 0.0)) or 0.0)
                en_s = float(getattr(sec, "_end_seconds", getattr(sec, "end_seconds", 0.0)) or 0.0)
            if has_window:
                st_s = max(st_s, win_start)
                en_s = min(en_s, win_end)
            if en_s > st_s:
                sec_dur += en_s - st_s
        t_mix += min(sec_dur, compute_dur * 2.0) * 0.0045

    base = 0.02 if (active_notes or active_samples or active_fx) else 0.0
    return round(base + t_voices + t_fx + t_mix, 2)


def _check_fx_loop_warnings(
    fx_nodes: Dict[str, Any],
    notes: List[Any],
    samples: List[Any],
    estimated_render_seconds: Optional[float] = None,
) -> List[str]:
    """Detects when FX nodes are created per note inside loops and returns warnings."""
    if not fx_nodes:
        return []

    warnings: List[str] = []
    all_events = notes + samples

    # Count transitive events for each FX node
    event_counts: Dict[str, int] = {fid: 0 for fid in fx_nodes}
    for e in all_events:
        fid = getattr(e, "fx_id", None)
        curr = fid
        while curr and curr in fx_nodes:
            event_counts[curr] += 1
            curr = getattr(fx_nodes[curr], "parent_id", None)

    # Nodes opened inside library helpers (riser, noise sweeps) or on a bus are not the script's loops
    fx_nodes = {
        fid: n
        for fid, n in fx_nodes.items()
        if not getattr(n, "internal", False) and not getattr(n, "bus_fx", False)
    }

    # Group by (source_file, line, name)
    by_line: Dict[Tuple[Optional[str], Optional[int], str], List[Any]] = {}
    for node in fx_nodes.values():
        line = getattr(node, "line", None)
        source_file = getattr(node, "source_file", None)
        name = getattr(node, "name", "")
        if line is not None:
            key = (source_file, line, name)
            by_line.setdefault(key, []).append(node)

    warned_fids = set()

    for (src_file, line, name), nodes in by_line.items():
        if len(nodes) >= 2:
            counts = [event_counts.get(getattr(n, "fx_id", ""), 0) for n in nodes]
            is_per_note = (
                all(c <= 2 for c in counts)
                or (len(counts) >= 3 and all(c <= 3 for c in counts))
                or (len(counts) > 0 and (sum(counts) / len(counts)) <= 2.0)
            )
            if is_per_note:
                warned_fids.update(getattr(n, "fx_id", "") for n in nodes)
                est_info = (
                    f" (estimated render time: ~{estimated_render_seconds:.1f}s)"
                    if estimated_render_seconds is not None
                    else ""
                )
                warnings.append(
                    f"line {line}: fx('{name}') created per note inside a loop "
                    f"({len(nodes)} nodes created); wrap the loop in 'with fx(...):' "
                    f"instead to avoid slow renders{est_info}"
                )

    # Fallback: check for unrolled per-note FX across the entire track
    by_name: Dict[str, List[Any]] = {}
    for node in fx_nodes.values():
        fid = getattr(node, "fx_id", "")
        name = getattr(node, "name", "")
        if fid not in warned_fids:
            by_name.setdefault(name, []).append(node)

    for name, nodes in by_name.items():
        if len(nodes) >= 4:
            counts = [event_counts.get(getattr(n, "fx_id", ""), 0) for n in nodes]
            if all(c <= 1 for c in counts):
                est_info = (
                    f" (estimated render time: ~{estimated_render_seconds:.1f}s)"
                    if estimated_render_seconds is not None
                    else ""
                )
                warnings.append(
                    f"fx('{name}') created per note across {len(nodes)} separate blocks; "
                    f"wrap multiple notes in a single 'with fx(...):' instead to avoid slow renders{est_info}"
                )

    return warnings


def _check_sidechain_triggers(
    fx_nodes: Dict[str, Any],
    notes: Sequence[Any],
    samples: Sequence[Any],
) -> List[str]:
    """Warn when a sidechain(trigger=...) node matches zero scheduled note or sample events."""
    warnings: List[str] = []
    seen: set = set()
    for node in fx_nodes.values():
        if getattr(node, "name", "") != "sidechain":
            continue
        params = getattr(node, "params", None) or {}
        trigger = params.get("trigger")
        if trigger is None:
            trigger = params.get("sample")
        if trigger is None or getattr(trigger, "_implicit", False):
            continue
        if isinstance(trigger, str) and not trigger.strip():
            continue
        if not find_fx_trigger_times(trigger, notes, samples):
            line = getattr(node, "line", None)
            prefix = f"line {line}: " if line is not None else ""
            msg = f"{prefix}sidechain(trigger={trigger!r}) matched 0 note or sample events; no ducking was applied"
            if msg not in seen:
                seen.add(msg)
                warnings.append(msg)
    return warnings


def _check_fx_tempo_warnings(
    fx_nodes: Dict[str, Any],
    clock: Optional[Any] = None,
    backend: Optional[Any] = None,
) -> List[str]:
    """Warn if an FX cannot follow a tempo change across its active span."""
    if not fx_nodes:
        return []
    from monochord.backend.native.fx import FX_CLASSES, _resolve_active_clock

    warnings: List[str] = []
    seen: set = set()
    procs = getattr(backend, "_fx_processors", {}) if backend is not None else {}
    for fid, node in fx_nodes.items():
        name = getattr(node, "name", "")
        params = getattr(node, "params", None) or {}
        clk = _resolve_active_clock(params.get("_clock") or clock)
        if clk is None:
            continue
        sec_to_beat = (
            clk.resolve_seconds_to_beat
            if getattr(clk, "_is_conductor", False) and hasattr(clk, "resolve_seconds_to_beat")
            else getattr(clk, "seconds_to_beat", None)
        )
        t0 = float(getattr(node, "start_time", 0.0) or 0.0)
        t1 = float(getattr(node, "end_time", t0) or t0)
        if sec_to_beat is not None and hasattr(clk, "bpm_at_beat"):
            b0 = float(sec_to_beat(t0))
            b1 = max(b0, float(sec_to_beat(t1)))
            n_pts = max(2, min(64, int(math.ceil((b1 - b0) * 4.0)) + 1))
            if b1 > b0 + 1e-6:
                bpms = [
                    float(clk.bpm_at_beat(b0 + (b1 - b0) * (i / float(n_pts - 1))))
                    for i in range(n_pts)
                ]
                min_bpm, max_bpm = min(bpms), max(bpms)
            else:
                min_bpm, max_bpm = getattr(clk, "bpm_range", (120.0, 120.0))
        else:
            b0, b1 = 0.0, 0.0
            min_bpm, max_bpm = getattr(clk, "bpm_range", (120.0, 120.0))
        if max_bpm - min_bpm <= 1e-3:
            continue

        line = getattr(node, "line", None)
        prefix = f"line {line}: " if line is not None else ""
        proc = procs.get(fid)
        cls = FX_CLASSES.get(name)
        follows = getattr(proc, "follows_tempo", getattr(cls, "follows_tempo", True))
        if not follows:
            msg = (
                f"{prefix}fx('{name}') cannot follow tempo changes across "
                f"{min_bpm:g}-{max_bpm:g} BPM (beats {b0:g}-{b1:g})"
            )
            if msg not in seen:
                seen.add(msg)
                warnings.append(msg)
            continue

        if name == "echo" and "_explicit_max_phase" in params and "_phase_beats" in params:
            phase_beats = float(params["_phase_beats"])
            max_phase = float(params["_explicit_max_phase"])
            req_sec = phase_beats * (60.0 / max(1e-6, min_bpm))
            if req_sec > max_phase + 1e-6:
                msg = (
                    f"{prefix}fx('echo', phase={phase_beats:g}, max_phase={max_phase:g}) "
                    f"delay ({req_sec:.2f}s at {min_bpm:g} BPM) exceeds max_phase across "
                    f"tempo span {min_bpm:g}-{max_bpm:g} BPM (beats {b0:g}-{b1:g})"
                )
                if msg not in seen:
                    seen.add(msg)
                    warnings.append(msg)
    return warnings


def _check_pluck_damp(notes: List[Any], clock: Optional[Any] = None) -> List[str]:
    """`damp` on `pluck` is a feedback gain; small values kill the string in milliseconds."""
    low = []
    for e in notes:
        if canonical_synth(getattr(e, "synth", "")) != "pluck":
            continue
        params = getattr(e, "extra_params", None) or {}
        if params.get("pluck_decay") is not None:
            continue
        g = params.get("damp")
        if g is not None and float(g) < 0.9:
            sus_sec = float(getattr(e, "sustain", 0.0) or 0.0)
            rel_sec = float(getattr(e, "release", 0.0) or 0.0)
            ev_clk = getattr(e, "_clock", None) or clock
            if ev_clk is not None and hasattr(ev_clk, "seconds_to_beat"):
                t0 = (
                    float(getattr(e, "start_time", 0.0) or 0.0)
                    + float(getattr(e, "attack", 0.0) or 0.0)
                    + float(getattr(e, "decay", 0.0) or 0.0)
                )
                s2b = getattr(ev_clk, "resolve_seconds_to_beat", ev_clk.seconds_to_beat)
                ring_beats = s2b(t0 + sus_sec + rel_sec) - s2b(t0)
            else:
                ring_beats = (sus_sec + rel_sec) * 2.0
            if ring_beats > 0.25 + 1e-9:
                low.append(float(g))
    if not low:
        return []
    return [
        f"pluck damp={min(low):g} on {len(low)} notes: damp is the string feedback gain, not damping; "
        f"below 0.9 the note dies in ~20 ms and sounds like an unpitched click. "
        f"Use 0.985-0.995 for ringing strings, ~0.95 for staccato (or set pluck_decay in seconds)"
    ]


def _check_thread_section_crossings(session: Any) -> List[str]:
    """Warn when a thread's events cross a section boundary the thread started inside."""
    raw_sections = getattr(session, "sections", None)
    thread_runs = getattr(session, "thread_runs", None)
    if not raw_sections or not thread_runs:
        return []
    sections = sorted(raw_sections, key=lambda s: float(s.get("start_beat", 0.0)))
    cond_clock = getattr(session, "clock", None)

    def _run_beats(run: Dict[str, Any]) -> Tuple[float, float, List[Tuple[float, float]]]:
        evs = list(run.get("events") or [])
        clk = run.get("clock")
        has_custom_tempo = clk is not None and (
            not getattr(clk, "_follows_conductor", True)
            or any(getattr(s, "custom", False) for s in getattr(clk, "_tempo_history", []))
        )
        if has_custom_tempo and cond_clock is not None:
            cond_s2b = getattr(cond_clock, "resolve_seconds_to_beat", cond_clock.seconds_to_beat)
            evs = [
                (
                    float(cond_s2b(clk.beat_to_seconds(ob))),
                    float(cond_s2b(clk.beat_to_seconds(ge))),
                )
                for ob, ge in evs
            ]
            end_b = float(cond_s2b(clk.beat_to_seconds(float(run.get("end_beat", 0.0)))))
            start_b = float(cond_s2b(clk.beat_to_seconds(float(run.get("start_beat", 0.0)))))
        else:
            end_b = float(run.get("end_beat", 0.0))
            start_b = float(run.get("start_beat", 0.0))
        return start_b, end_b, evs

    warnings: List[str] = []
    for tr in thread_runs:
        if tr.get("before_sections"):
            continue
        start_b, end_b, events = _run_beats(tr)
        if not events:
            continue

        max_onset = max(float(ob) for ob, _ in events)
        max_gate = max(float(ge) for _, ge in events)
        max_beat = max(end_b, max_gate, max_onset)
        span_max_beat = max_beat
        origin_run = tr.get("origin_run")
        if origin_run is not None:
            _, orig_end_b, orig_events = _run_beats(origin_run)
            orig_max_b = orig_end_b
            if orig_events:
                orig_max_b = max(
                    orig_max_b,
                    max(float(ob) for ob, _ in orig_events),
                    max(float(ge) for _, ge in orig_events),
                )
            span_max_beat = max(span_max_beat, orig_max_b)

        enc = tr.get("enclosing_section")
        if enc is not None:
            sec = enc
        else:
            first_b = start_b if start_b > 1e-6 else min(float(ob) for ob, _ in events)
            sec = next(
                (
                    s
                    for s in sections
                    if float(s["start_beat"]) - 1e-6 <= first_b < float(s["end_beat"]) - 1e-6
                ),
                None,
            )
            if sec is None:
                continue
        sec_start = float(sec["start_beat"])
        sec_end = float(sec["end_beat"])
        if max_onset >= sec_end - 1e-6 or max_beat > sec_end + 1e-6:
            start_idx = next(
                (
                    i
                    for i, s in enumerate(sections)
                    if abs(float(s["start_beat"]) - sec_start) <= 1e-6
                    and abs(float(s["end_beat"]) - sec_end) <= 1e-6
                ),
                None,
            )
            later_sections = sections[start_idx + 1 :] if start_idx is not None else []
            lands_on_boundary = any(
                abs(span_max_beat - float(s["end_beat"])) <= 1e-4 for s in later_sections
            )
            spans_multi_section = (
                len(later_sections) >= 2
                and float(sections[-1]["start_beat"]) + 1e-6 < span_max_beat <= float(sections[-1]["end_beat"]) + 1e-6
            )
            if not (lands_on_boundary or spans_multi_section):
                warnings.append(
                    f"thread '{tr['name']}' started in section '{sec['name']}' "
                    f"(beats {sec_start:g}-{sec_end:g}) but schedules events up to "
                    f"beat {max_beat:g} across the section boundary"
                )
    return warnings


def _check_target_length(session: Any, notes: Sequence[Any]) -> List[str]:
    """Warn when any section or scheduled note ends after `run_track(length=...)`."""
    target_beats = getattr(session, "target_length_beats", None)
    target_sec = getattr(session, "target_length_seconds", None)
    if target_beats is None and target_sec is None:
        return []
    clock = getattr(session, "clock", None)
    if target_sec is None and target_beats is not None:
        if clock is not None and hasattr(clock, "resolve_beat_to_seconds"):
            target_sec = float(clock.resolve_beat_to_seconds(float(target_beats)))
        elif clock is not None and hasattr(clock, "beat_to_seconds"):
            target_sec = float(clock.beat_to_seconds(float(target_beats)))
        else:
            target_sec = float(target_beats) * 0.5
    if target_beats is None and target_sec is not None:
        if clock is not None and hasattr(clock, "resolve_seconds_to_beat"):
            target_beats = float(clock.resolve_seconds_to_beat(float(target_sec)))
        elif clock is not None and hasattr(clock, "seconds_to_beat"):
            target_beats = float(clock.seconds_to_beat(float(target_sec)))
        else:
            target_beats = float(target_sec) * 2.0
    t_beats = float(target_beats)
    t_sec = float(target_sec)

    warnings: List[str] = []
    raw_sections = list(getattr(session, "sections", None) or [])
    max_warned_sec = t_sec
    max_sec_end_sec = 0.0
    for sec in raw_sections:
        sec_name = sec.get("name", "section")
        sec_end_beat = float(sec.get("end_beat", 0.0) or 0.0)
        sec_end_sec = float(sec.get("_end_seconds", sec.get("end_seconds", 0.0)) or 0.0)
        if sec_end_sec >= max_sec_end_sec:
            max_sec_end_sec = sec_end_sec
        if sec_end_beat > t_beats + 1e-4 or sec_end_sec > t_sec + 1e-4:
            max_warned_sec = max(max_warned_sec, sec_end_sec)
            warnings.append(
                f"section '{sec_name}' ends at {round(sec_end_sec, 3):g}s (beat {round(sec_end_beat, 4):g}), "
                f"after run_track(length={round(t_beats, 4):g}) at {round(t_sec, 3):g}s (beat {round(t_beats, 4):g})"
            )

    cond_sec = float(getattr(clock, "logical_seconds", 0.0) or 0.0) if clock is not None else 0.0
    max_clock_sec = cond_sec
    for tr in getattr(session, "thread_runs", None) or []:
        tr_clk = tr.get("clock")
        tr_end_b = float(tr.get("end_beat", 0.0) or 0.0)
        if tr_clk is not None:
            if getattr(tr_clk, "_follows_conductor", True) and clock is not None and hasattr(clock, "resolve_beat_to_seconds"):
                max_clock_sec = max(max_clock_sec, float(clock.resolve_beat_to_seconds(tr_end_b)))
            elif hasattr(tr_clk, "beat_to_seconds"):
                max_clock_sec = max(max_clock_sec, float(tr_clk.beat_to_seconds(tr_end_b)))

    is_intentional_cut = (
        getattr(session, "tail_mode", "keep") == "cut"
        and max_sec_end_sec <= t_sec + 1e-4
        and max_clock_sec <= t_sec + 1e-4
    )

    max_note_end_sec = 0.0
    max_note_onset_sec = 0.0
    max_gate_end_sec = 0.0
    natural_duration = 0.0
    samples = list(getattr(getattr(session, "backend", None), "sample_events", None) or [])
    for se in samples:
        se_start = float(getattr(se, "start_time", 0.0) or 0.0)
        se_end = float(getattr(se, "end_time", se_start) or se_start)
        natural_duration = max(natural_duration, se_end)
    for e in notes:
        e_start = float(getattr(e, "start_time", 0.0) or 0.0)
        e_end = float(getattr(e, "end_time", e_start) or e_start)
        att = float(getattr(e, "attack", 0.0) or 0.0)
        dec = float(getattr(e, "decay", 0.0) or 0.0)
        sus = float(getattr(e, "sustain", 0.0) or 0.0)
        pre_rel = max(0.0, att + dec + sus)
        clk = getattr(e, "_clock", None)
        ob = getattr(e, "_onset_beat", None)
        if clk is not None and ob is not None:
            if getattr(clk, "_follows_conductor", True) and clock is not None and hasattr(clock, "resolve_beat_to_seconds"):
                nom_start = float(clock.resolve_beat_to_seconds(float(ob)))
            elif hasattr(clk, "beat_to_seconds"):
                nom_start = float(clk.beat_to_seconds(float(ob)))
            else:
                nom_start = e_start
        else:
            nom_start = e_start
        gate_end_sec = nom_start + pre_rel
        full_end_sec = nom_start + max(0.0, e_end - e_start)
        max_gate_end_sec = max(max_gate_end_sec, gate_end_sec)
        natural_duration = max(natural_duration, full_end_sec, e_end)

        note_over_sec = 0.0
        if is_intentional_cut:
            if nom_start >= t_sec - 1e-4 and full_end_sec > t_sec + 1e-4:
                note_over_sec = full_end_sec
        elif gate_end_sec > t_sec + 1e-4:
            if max_clock_sec >= gate_end_sec - 1e-4:
                note_over_sec = min(full_end_sec, max(gate_end_sec, max_clock_sec))
            else:
                note_over_sec = gate_end_sec
        elif nom_start >= t_sec - 1e-4 and full_end_sec > t_sec + 1e-4:
            note_over_sec = max(full_end_sec, max_clock_sec) if max_clock_sec >= nom_start else full_end_sec
        elif pre_rel <= 1e-9 and full_end_sec > t_sec + 1e-4 and (max_clock_sec <= 1e-4 or max_clock_sec > t_sec + 1e-4):
            note_over_sec = max(full_end_sec, max_clock_sec) if max_clock_sec > t_sec + 1e-4 else full_end_sec

        if note_over_sec > max_note_end_sec:
            max_note_end_sec = note_over_sec
            max_note_onset_sec = nom_start

    if max_note_end_sec <= t_sec + 1e-4 and notes and max_clock_sec > t_sec + 1e-4:
        max_note_end_sec = max_clock_sec

    if max_note_end_sec > max_warned_sec + 1e-4:
        if clock is not None and hasattr(clock, "resolve_seconds_to_beat"):
            max_note_beat = float(clock.resolve_seconds_to_beat(max_note_end_sec))
        elif clock is not None and hasattr(clock, "seconds_to_beat"):
            max_note_beat = float(clock.seconds_to_beat(max_note_end_sec))
        else:
            max_note_beat = max_note_end_sec * 2.0
        enclosing_sec_name: Optional[str] = None
        for sec in raw_sections:
            st_s = float(sec.get("_start_seconds", sec.get("start_seconds", 0.0)) or 0.0)
            en_s = float(sec.get("_end_seconds", sec.get("end_seconds", 0.0)) or 0.0)
            if st_s - 1e-4 <= max_note_onset_sec < en_s - 1e-4:
                enclosing_sec_name = sec.get("name", "section")
                break
        if enclosing_sec_name is None and raw_sections:
            enclosing_sec_name = raw_sections[-1].get("name", "section")
        if enclosing_sec_name is not None:
            warnings.append(
                f"note in section '{enclosing_sec_name}' ends at {round(max_note_end_sec, 3):g}s (beat {round(max_note_beat, 4):g}), "
                f"after run_track(length={round(t_beats, 4):g}) at {round(t_sec, 3):g}s (beat {round(t_beats, 4):g})"
            )
        else:
            warnings.append(
                f"note ends at {round(max_note_end_sec, 3):g}s (beat {round(max_note_beat, 4):g}), "
                f"after run_track(length={round(t_beats, 4):g}) at {round(t_sec, 3):g}s (beat {round(t_beats, 4):g})"
            )

    return warnings


def _collect_sample_files(samples: Sequence[Any]) -> List[str]:
    """Returns sorted unique sample basenames for `samples`, including active crossfade and release samples."""
    files = set()
    for e in samples:
        primary = getattr(e, "sample_path", None)
        if primary:
            files.add(os.path.basename(str(primary)))
        xfade_path = getattr(e, "xfade_sample_path", None)
        xfade_gain_b = float(getattr(e, "xfade_gain_secondary", 0.0) or 0.0)
        if xfade_path and abs(xfade_gain_b) > 1e-9:
            files.add(os.path.basename(str(xfade_path)))
        rel_path = getattr(e, "release_sample_path", None)
        rel_gain = float(getattr(e, "release_sample_gain", 0.0) or 0.0)
        has_finite_note_off = (
            getattr(e, "sustain", None) is not None
            or getattr(e, "release", None) is not None
        )
        if rel_path and rel_gain > 1e-9 and has_finite_note_off:
            files.add(os.path.basename(str(rel_path)))
    return sorted(files)


def _collect_track_manifest(
    notes: Sequence[Any],
    samples: Sequence[Any],
    fx_nodes: Any,
) -> Dict[str, List[str]]:
    """Returns sorted `synths`, `sample_files`, and `fx` lists for a track report."""
    nodes_iter = fx_nodes.values() if isinstance(fx_nodes, dict) else (fx_nodes or ())
    return {
        "synths": sorted({getattr(e, "requested_synth", None) or e.synth for e in notes}),
        "sample_files": _collect_sample_files(samples),
        "fx": sorted({n.name for n in nodes_iter}),
    }


def _validate_window_args(
    analyze_audio: bool,
    from_beat: Optional[float],
    to_beat: Optional[float],
    section: Optional[str],
) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    """Validate windowed audio-analysis arguments for `check_script`."""
    if not isinstance(analyze_audio, bool):
        raise TypeError(
            f"analyze_audio must be a bool, got {type(analyze_audio).__name__}: {analyze_audio!r}"
        )
    has_window = from_beat is not None or to_beat is not None or section is not None
    if not has_window:
        return None, None, None

    if not analyze_audio:
        used_flags: List[str] = []
        if from_beat is not None:
            used_flags.append("--from-beat")
        if to_beat is not None:
            used_flags.append("--to-beat")
        if section is not None:
            used_flags.append("--section")
        verb = "requires" if len(used_flags) == 1 else "require"
        raise ValueError(
            f"{', '.join(used_flags)} {verb} --audio (analyze_audio=True); "
            "pass --audio to measure audio over a window"
        )

    if section is not None and (from_beat is not None or to_beat is not None):
        raise ValueError(
            "cannot combine --section with --from-beat or --to-beat; "
            "pass either --section or --from-beat/--to-beat"
        )

    clean_section: Optional[str] = None
    if section is not None:
        if not isinstance(section, str):
            raise TypeError(f"section must be a str, got {type(section).__name__}: {section!r}")
        if not section.strip():
            raise ValueError("section must be a non-empty string")
        clean_section = section

    clean_from: Optional[float] = None
    if from_beat is not None:
        if isinstance(from_beat, bool) or not isinstance(from_beat, (int, float)):
            raise TypeError(
                f"from_beat must be a finite non-negative number, got {type(from_beat).__name__}: {from_beat!r}"
            )
        clean_from = float(from_beat)
        if not math.isfinite(clean_from):
            raise ValueError(f"from_beat must be finite, got {from_beat!r}")
        if clean_from < 0.0:
            raise ValueError(f"from_beat must be >= 0, got {from_beat!r}")

    clean_to: Optional[float] = None
    if to_beat is not None:
        if isinstance(to_beat, bool) or not isinstance(to_beat, (int, float)):
            raise TypeError(
                f"to_beat must be a finite non-negative number, got {type(to_beat).__name__}: {to_beat!r}"
            )
        clean_to = float(to_beat)
        if not math.isfinite(clean_to):
            raise ValueError(f"to_beat must be finite, got {to_beat!r}")
        if clean_to < 0.0:
            raise ValueError(f"to_beat must be >= 0, got {to_beat!r}")

    if clean_to is not None:
        eff_from = 0.0 if clean_from is None else clean_from
        if clean_to <= eff_from:
            if clean_from is None:
                raise ValueError(f"to_beat must be > 0, got {to_beat!r}")
            raise ValueError(
                f"to_beat ({clean_to:g}) must be greater than from_beat ({clean_from:g})"
            )

    return clean_from, clean_to, clean_section


def _resolve_section_match(
    sections: Sequence[Mapping[str, Any]],
    section_name: str,
) -> Mapping[str, Any]:
    """Resolve a unique `--section` match or raise a loud `ValueError` (`where='cli'`)."""
    matches = [s for s in sections if s.get("name") == section_name]
    if not matches:
        avail = [s.get("name") for s in sections]
        err = ValueError(f"unknown section {section_name!r}; valid sections: {avail}")
        err.where = "cli"
        raise err
    if len(matches) > 1:
        ranges: List[str] = []
        for s in matches:
            sb = s.get("start_beat")
            eb = s.get("end_beat")
            if sb is not None and eb is not None:
                ranges.append(f"beats {float(sb):g}-{float(eb):g}")
            else:
                ss = float(s.get("_start_seconds", s.get("start_seconds", 0.0)))
                es = float(s.get("_end_seconds", s.get("end_seconds", 0.0)))
                ranges.append(f"{ss:.3f}s-{es:.3f}s")
        err = ValueError(
            f"multiple sections named {section_name!r} found ({', '.join(ranges)}); "
            "use distinct section names or pass --from-beat/--to-beat"
        )
        err.where = "cli"
        raise err
    return matches[0]


def _track_report(
    session: Any,
    output: Optional[str],
    analyze_audio: bool,
    on_progress: Optional[Callable[[float, float, float], None]] = None,
    from_beat: Optional[float] = None,
    to_beat: Optional[float] = None,
    section: Optional[str] = None,
) -> Dict[str, Any]:
    """Statistics for one finished session (a `run_track` block)."""
    backend = session.backend
    if getattr(backend, "clock", None) is None and getattr(session, "clock", None) is not None:
        backend.clock = session.clock
    notes = list(getattr(backend, "events", []))
    samples = list(getattr(backend, "sample_events", []))
    fx_nodes = getattr(backend, "_fx_nodes", None) or getattr(backend, "fx_nodes", {})

    clock_end = getattr(session.clock, "logical_seconds", 0.0) if getattr(session, "clock", None) is not None else 0.0
    if callable(clock_end):
        clock_end = clock_end()
    timeline_end = getattr(session, "timeline_seconds", None)
    if timeline_end is None:
        sec_end = max(
            (float(s.get("_end_seconds", s.get("end_seconds", 0.0)) or 0.0) for s in getattr(session, "sections", [])),
            default=0.0,
        )
        timeline_end = max(float(clock_end), sec_end, 0.0)
    else:
        timeline_end = float(timeline_end)
    fx_ends = [float(getattr(n, "end_time", 0.0) or 0.0) for n in fx_nodes.values()]
    tail_mode = getattr(session, "tail_mode", "keep") or "keep"
    target_sec = getattr(session, "target_length_seconds", None)
    if hasattr(backend, "sections"):
        backend.sections = list(getattr(session, "sections", []))
    if hasattr(backend, "tail_mode"):
        backend.tail_mode = tail_mode
    if hasattr(backend, "target_length_seconds"):
        if target_sec is not None:
            backend.target_length_seconds = target_sec
        elif tail_mode in ("cut", "fade"):
            backend.target_length_seconds = timeline_end
        else:
            backend.target_length_seconds = None
    if hasattr(backend, "duration_seconds"):
        end = float(backend.duration_seconds)
    elif tail_mode in ("cut", "fade"):
        cut_sec = float(target_sec) if target_sec is not None else timeline_end
        if cut_sec <= 0.0:
            cut_sec = max((e.end_time for e in notes + samples), default=0.0)
        end = max(0.0, cut_sec)
    elif target_sec is not None:
        end = max([e.end_time for e in notes + samples] + fx_ends + [float(target_sec), 0.0])
    else:
        end = max([e.end_time for e in notes + samples] + fx_ends + [float(clock_end), timeline_end, 0.0])

    from monochord.dsl.time import _check_unentered_tempo_maps

    est_render_sec = estimate_render_time(
        notes,
        samples,
        list(fx_nodes.values()),
        end,
        bus_parent_bus=getattr(backend, "_bus_parent_bus", None),
        bus_send_levels=getattr(backend, "_bus_send_levels", None),
        bus_send_parent=getattr(backend, "_bus_send_parent", None),
        bus_parents=getattr(backend, "_bus_parents", None),
        sections=getattr(session, "sections", None),
    )
    fx_warnings = _check_fx_loop_warnings(fx_nodes, notes, samples, est_render_sec)
    fx_warnings.extend(_check_sidechain_triggers(fx_nodes, notes, samples))
    fx_warnings.extend(_check_fx_tempo_warnings(fx_nodes, session.clock, backend))
    fx_warnings.extend(_check_pluck_damp(notes, session.clock))
    fx_warnings.extend(_check_thread_section_crossings(session))
    fx_warnings.extend(_check_target_length(session, notes))
    from monochord.dsl.fx import _NOOP_EQ_WARNING, _has_nonzero_eq_gain

    for node in fx_nodes.values():
        if not getattr(node, "internal", False) and getattr(node, "name", "") == "eq":
            if not _has_nonzero_eq_gain(getattr(node, "params", None) or {}):
                if _NOOP_EQ_WARNING not in fx_warnings and (
                    not hasattr(session, "warnings") or _NOOP_EQ_WARNING not in session.warnings
                ):
                    fx_warnings.append(_NOOP_EQ_WARNING)
                break
    if hasattr(session, "warnings"):
        session.warnings.extend(fx_warnings)
    _check_unentered_tempo_maps(session)

    start_bpm = getattr(session.clock, "start_bpm", session.clock.bpm)
    bpm_range = list(getattr(session.clock, "bpm_range", (start_bpm, start_bpm)))
    eff_channels = int(getattr(session, "channels", getattr(backend, "channels", 2)) or 2)
    is_windowed = from_beat is not None or to_beat is not None or section is not None

    def _b2s(b: float) -> float:
        clk = getattr(session, "clock", None)
        if clk is None:
            return float(b) * 0.5
        if hasattr(clk, "resolve_beat_to_seconds"):
            return float(clk.resolve_beat_to_seconds(b))
        if hasattr(clk, "beat_to_seconds"):
            return float(clk.beat_to_seconds(b))
        tmap = getattr(clk, "tempo_map", None)
        if tmap is not None:
            return float(tmap.beat_to_seconds(b))
        return float(b) * (60.0 / float(clk.bpm))

    def _s2b(s: float) -> float:
        clk = getattr(session, "clock", None)
        if clk is None:
            return float(s) * 2.0
        if hasattr(clk, "resolve_seconds_to_beat"):
            return float(clk.resolve_seconds_to_beat(s))
        if hasattr(clk, "seconds_to_beat"):
            return float(clk.seconds_to_beat(s))
        tmap = getattr(clk, "tempo_map", None)
        if tmap is not None:
            return float(tmap.seconds_to_beat(s))
        return float(s) * (float(clk.bpm) / 60.0)

    from_sec = 0.0
    to_sec: Optional[float] = None
    resolved_from_beat: Optional[float] = None
    resolved_to_beat: Optional[float] = None
    excerpt_meta: Optional[Dict[str, Any]] = None

    if is_windowed:
        if section is not None:
            sec_match = _resolve_section_match(getattr(session, "sections", []), section)
            from_sec = float(sec_match.get("_start_seconds", sec_match["start_seconds"]))
            to_sec = float(sec_match.get("_end_seconds", sec_match["end_seconds"]))
            resolved_from_beat = float(sec_match.get("start_beat", _s2b(from_sec)))
            resolved_to_beat = float(sec_match.get("end_beat", _s2b(to_sec)))
            if to_sec <= from_sec:
                err = ValueError(
                    f"section {section!r} is empty (beats {resolved_from_beat:g}-{resolved_to_beat:g})"
                )
                err.where = "cli"
                raise err
        else:
            resolved_from_beat = 0.0 if from_beat is None else float(from_beat)
            from_sec = _b2s(resolved_from_beat) if from_beat is not None else 0.0
            if to_beat is not None:
                resolved_to_beat = float(to_beat)
                to_sec = _b2s(resolved_to_beat)
                if to_sec <= from_sec:
                    err = ValueError(
                        f"window beats {resolved_from_beat:g}-{resolved_to_beat:g} resolves to an empty range "
                        f"({from_sec:.3f}s..{to_sec:.3f}s)"
                    )
                    err.where = "cli"
                    raise err

        if isinstance(backend, NativeSynthBackend):
            sr = int(backend.sample_rate)
            total_frames = int(getattr(backend, "total_frames", 0))
            from_frame = max(0, int(round(from_sec * sr))) if from_sec > 0.0 else 0
            to_frame = min(total_frames, int(round(to_sec * sr))) if to_sec is not None else total_frames
            if to_frame <= from_frame:
                total_sec = total_frames / float(sr) if sr > 0 else 0.0
                total_beats = _s2b(total_sec) if total_sec > 0.0 else 0.0
                if section is not None:
                    win_desc = f"section {section!r} ({from_sec:.3f}s..{to_sec:.3f}s)"
                else:
                    to_b_str = f"{resolved_to_beat:g}" if resolved_to_beat is not None else "end"
                    to_s_str = f"{to_sec:.3f}s" if to_sec is not None else "end"
                    win_desc = f"beats {resolved_from_beat:g}-{to_b_str} ({from_sec:.3f}s..{to_s_str})"
                err = ValueError(
                    f"window {win_desc} is empty or past track end "
                    f"({total_sec:.3f}s / beat {round(total_beats, 4):g})"
                )
                err.where = "cli"
                raise err
            eff_from_sec = from_frame / float(sr)
            eff_to_sec = to_frame / float(sr)
            if resolved_to_beat is not None and to_sec is not None and eff_to_sec >= to_sec - (1.0 / sr):
                eff_to_beat = resolved_to_beat
            else:
                eff_to_beat = _s2b(eff_to_sec)
            excerpt_meta = {
                "from_beat": round(resolved_from_beat, 4),
                "to_beat": round(eff_to_beat, 4),
                "from_seconds": round(eff_from_sec, 4),
                "to_seconds": round(eff_to_sec, 4),
            }
            if section is not None:
                excerpt_meta["section"] = section

        if to_sec is not None:
            reported_timeline_end = max(0.0, float(to_sec) - float(from_sec))
        else:
            reported_timeline_end = max(0.0, timeline_end - float(from_sec))
        est_from = float(excerpt_meta["from_seconds"]) if excerpt_meta is not None else float(from_sec)
        est_to = float(excerpt_meta["to_seconds"]) if excerpt_meta is not None else to_sec
        est_render_sec = estimate_render_time(
            notes,
            samples,
            list(fx_nodes.values()),
            end,
            bus_parent_bus=getattr(backend, "_bus_parent_bus", None),
            bus_send_levels=getattr(backend, "_bus_send_levels", None),
            bus_send_parent=getattr(backend, "_bus_send_parent", None),
            bus_parents=getattr(backend, "_bus_parents", None),
            sections=getattr(session, "sections", None),
            from_seconds=est_from,
            to_seconds=est_to,
        )
    else:
        reported_timeline_end = timeline_end

    report: Dict[str, Any] = {
        "output": output,
        "channels": eff_channels,
        "format": getattr(backend, "audio_format", "pcm16"),
        "notes": len(notes),
        "samples": len(samples),
        "duration_seconds": round(end, 3),
        "timeline_seconds": round(reported_timeline_end, 3),
        "bpm": start_bpm,
        "bpm_range": bpm_range,
        **_collect_track_manifest(notes, samples, fx_nodes),
        "seed": getattr(session, "seed", 0),
        "estimated_render_seconds": est_render_sec,
        "sections": [],
        "peak": None,
    }
    if excerpt_meta is not None:
        report["excerpt"] = excerpt_meta
    if analyze_audio and isinstance(backend, NativeSynthBackend) and (notes or samples or is_windowed):
        backend.sections = list(getattr(session, "sections", []))
        backend.set_channels(eff_channels)
        backend.set_audio_format("pcm16")
        backend.set_seed(int(getattr(session, "seed", 0) or 0))
        backend.compute_lufs = True
        pcm = array("h")
        try:
            pcm.frombytes(
                backend.render_pcm(
                    on_progress=on_progress,
                    from_seconds=from_sec,
                    to_seconds=to_sec,
                )
            )
        except TypeError:
            if is_windowed:
                raise
            pcm.frombytes(backend.render_pcm())
        if sys.byteorder == "big":
            pcm.byteswap()
        pcm_stats = analyze_pcm(pcm, channels=eff_channels, fs=backend.sample_rate, lufs=True)
        for k in (
            "duration_seconds",
            "peak",
            "peak_db",
            "true_peak_db",
            "rms_db",
            "centroid_hz",
            "crest_db",
            "lufs",
            "spectrum_db",
            "loudness_range_lu",
            "climax_headroom_db",
            "max_short_term_lufs",
            "stereo_correlation",
            "stereo_correlation_low",
            "stereo_correlation_high",
            "lr_balance_db",
        ):
            report[k] = pcm_stats[k]
            if k == "lufs" and eff_channels == 1:
                report["lufs_note"] = MONO_LUFS_NOTE
        if eff_channels == 1:
            if hasattr(backend, "pre_downmix_stereo_correlation"):
                report["stereo_correlation"] = backend.pre_downmix_stereo_correlation
            if hasattr(backend, "pre_downmix_stereo_correlation_low"):
                report["stereo_correlation_low"] = backend.pre_downmix_stereo_correlation_low
            if hasattr(backend, "pre_downmix_stereo_correlation_high"):
                report["stereo_correlation_high"] = backend.pre_downmix_stereo_correlation_high

        raw_peak = getattr(backend, "pre_limiter_peak", 0.0)
        report["overflow_info"] = getattr(backend, "overflow_info", None)
        report["peak_seconds"] = getattr(backend, "peak_seconds", None)
        report["peak_beat"] = getattr(backend, "peak_beat", None)
        if not math.isfinite(raw_peak):
            report["pre_limiter_peak"] = raw_peak
            report["suggested_gain_reduction_db"] = 0.0
        elif raw_peak > 100.0:
            report["pre_limiter_peak"] = round(raw_peak, 4)
            report["suggested_gain_reduction_db"] = 0.0
        elif round(raw_peak, 4) > 1.0:
            report["pre_limiter_peak"] = round(raw_peak, 4)
            report["suggested_gain_reduction_db"] = math.floor(20.0 * math.log10(1.0 / raw_peak) * 10.0) / 10.0
        else:
            report["pre_limiter_peak"] = round(raw_peak, 4) if raw_peak > 0 else (report["peak"] if report["peak"] is not None else 0.0)
            report["suggested_gain_reduction_db"] = 0.0
        report["gain_reduction_db"] = (
            backend.gain_reduction_db
            if hasattr(backend, "gain_reduction_db")
            else {"max": 0.0, "mean": 0.0}
        )
        report["distortion_db"] = (
            backend.distortion_db
            if hasattr(backend, "distortion_db")
            else {"max": -120.0, "mean": -120.0}
        )
        report["buses"] = backend.bus_stats() if hasattr(backend, "bus_stats") else {}

        sec_stats = list(getattr(backend, "section_stats", []))
        if sec_stats:
            report["sections"] = sec_stats
        elif getattr(session, "sections", None):
            secs = []
            for s in session.sections:
                meta = {k: v for k, v in s.items() if not k.startswith("_")}
                st_sec = s.get("_start_seconds", s.get("start_seconds", 0.0))
                end_sec = s.get("_end_seconds", s.get("end_seconds", report["duration_seconds"]))
                overlaps_excerpt = (not is_windowed) or (
                    (end_sec > from_sec) and (to_sec is None or st_sec < to_sec)
                )
                if overlaps_excerpt:
                    meta["peak_db"] = -120.0
                    meta["true_peak_db"] = -120.0
                    meta["rms_db"] = -120.0
                    meta["lufs"] = None
                    if eff_channels == 1:
                        meta["lufs_note"] = MONO_LUFS_NOTE
                    meta["pre_limiter_peak"] = 0.0
                    meta["peak_seconds"] = None
                    meta["peak_beat"] = None
                    meta["spectrum_db"] = empty_spectrum_db()
                    meta["loudness_range_lu"] = 0.0
                    meta["climax_headroom_db"] = 0.0
                    meta["max_short_term_lufs"] = None
                    meta["stereo_correlation"] = 1.0
                    meta["stereo_correlation_low"] = 1.0
                    meta["stereo_correlation_high"] = 1.0
                    meta["lr_balance_db"] = 0.0
                    meta["gain_reduction_db"] = {"max": 0.0, "mean": 0.0}
                    meta["distortion_db"] = {"max": -120.0, "mean": -120.0}
                else:
                    meta["peak_db"] = None
                    meta["true_peak_db"] = None
                    meta["rms_db"] = None
                    meta["lufs"] = None
                    if eff_channels == 1:
                        meta["lufs_note"] = MONO_LUFS_NOTE
                    meta["pre_limiter_peak"] = None
                    meta["peak_seconds"] = None
                    meta["peak_beat"] = None
                    meta["spectrum_db"] = None
                    meta["loudness_range_lu"] = None
                    meta["climax_headroom_db"] = None
                    meta["max_short_term_lufs"] = None
                    meta["stereo_correlation"] = None
                    meta["stereo_correlation_low"] = None
                    meta["stereo_correlation_high"] = None
                    meta["lr_balance_db"] = None
                    meta["gain_reduction_db"] = None
                    meta["distortion_db"] = None
                meta.update(
                    compute_section_event_stats(
                        st_sec, end_sec, notes, samples, clock=getattr(session, "clock", None)
                    )
                )
                secs.append(meta)
            report["sections"] = secs
        if hasattr(backend, "stem_stats"):
            report["stems"] = backend.stem_stats(
                bus_stems=False,
                extra_sources=list(getattr(session, "thread_names", [])),
            )
            all_stems_for_health = backend.stem_stats(
                bus_stems=True,
                extra_sources=list(getattr(session, "thread_names", [])),
            )
        else:
            all_stems_for_health = report.get("stems", ())
        if hasattr(session, "warnings"):
            for msg in getattr(backend, "distortion_warnings", ()):
                if msg not in session.warnings:
                    session.warnings.append(msg)
        mix_ctx = extract_mix_health_context(
            notes, samples, fx_nodes, clock=getattr(session, "clock", None)
        )
        mix_warnings = check_mix_health_advisories(
            {
                **report,
                **mix_ctx,
                "_is_excerpt": is_windowed,
                "_loud_plateau_ratio": getattr(pcm_stats, "_loud_plateau_ratio", 0.0),
                "_pre_downmix_stereo_correlation": (
                    getattr(backend, "pre_downmix_stereo_correlation", None)
                    if eff_channels == 1
                    else None
                ),
            },
            all_stems_for_health,
        )
        if hasattr(session, "warnings"):
            for msg in mix_warnings:
                if msg not in session.warnings:
                    session.warnings.append(msg)
    else:
        report["peak"] = None
        report["peak_db"] = None
        report["true_peak_db"] = None
        report["rms_db"] = None
        report["lufs"] = None
        if eff_channels == 1:
            report["lufs_note"] = MONO_LUFS_NOTE
        report["spectrum_db"] = None
        report["loudness_range_lu"] = None
        report["climax_headroom_db"] = None
        report["max_short_term_lufs"] = None
        report["stereo_correlation"] = None
        report["stereo_correlation_low"] = None
        report["stereo_correlation_high"] = None
        report["lr_balance_db"] = None
        report["overflow_info"] = None
        report["pre_limiter_peak"] = None
        report["peak_seconds"] = None
        report["peak_beat"] = None
        report["suggested_gain_reduction_db"] = 0.0
        report["gain_reduction_db"] = None
        report["distortion_db"] = None
        report["buses"] = {}
        report["stems"] = []
        all_events = notes + samples
        if all_events and all(not _event_is_audible(e) for e in all_events):
            report["_all_amp_zero"] = True
        if getattr(session, "sections", None):
            secs = []
            for s in session.sections:
                meta = {k: v for k, v in s.items() if not k.startswith("_")}
                st_sec = s.get("_start_seconds", s.get("start_seconds", 0.0))
                end_sec = s.get("_end_seconds", s.get("end_seconds", end))
                meta.update(
                    compute_section_event_stats(
                        st_sec, end_sec, notes, samples, clock=getattr(session, "clock", None)
                    )
                )
                secs.append(meta)
            report["sections"] = secs
        if on_progress:
            on_progress(100.0, end, end)

    if hasattr(backend, "thread_stats"):
        report["threads"] = backend.thread_stats()
    stacking_info = check_section_onset_stacking(report.get("sections", ()))
    if hasattr(session, "info"):
        for msg in stacking_info:
            if msg not in session.info:
                session.info.append(msg)
    report["warnings"] = list(getattr(session, "warnings", []))
    report["info"] = list(getattr(session, "info", []))
    return report


_PRODUCTION_DEPRECATION_WARNING = (
    "monochord.production is deprecated: use 'from monochord import bus'"
)


def _script_imports_deprecated_production(script_path: str) -> bool:
    """Returns True if `script_path` (or a local helper module it imports) imports `monochord.production`."""
    script_dir = os.path.dirname(os.path.abspath(script_path))
    parent_dir = os.path.dirname(script_dir) if script_dir else ""
    search_dirs: List[str] = [script_dir] if script_dir else []
    if (
        parent_dir
        and parent_dir != script_dir
        and os.path.isfile(os.path.join(parent_dir, "palette.py"))
    ):
        search_dirs.append(parent_dir)

    visited: Set[str] = set()
    queue: List[str] = [os.path.abspath(script_path)]

    while queue:
        path = queue.pop()
        if path in visited or not os.path.isfile(path):
            continue
        visited.add(path)
        try:
            with open(path, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=path)
        except (OSError, UnicodeError, SyntaxError):
            continue

        cur_dir = os.path.dirname(path)
        local_modules: List[Tuple[str, Optional[str]]] = []

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "monochord.production" or alias.name.startswith("monochord.production."):
                        return True
                    if not alias.name.startswith("monochord.") and alias.name != "monochord":
                        local_modules.append((alias.name, None))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level == 0:
                    if mod == "monochord.production" or mod.startswith("monochord.production."):
                        return True
                    if mod == "monochord" and any(a.name == "production" for a in node.names):
                        return True
                    if mod and not mod.startswith("monochord.") and mod != "monochord":
                        local_modules.append((mod, None))
                else:
                    base = cur_dir
                    for _ in range(node.level - 1):
                        base = os.path.dirname(base)
                    if mod:
                        local_modules.append((mod, base))
                    else:
                        for alias in node.names:
                            if alias.name != "*":
                                local_modules.append((alias.name, base))

        for mod_name, rel_base in local_modules:
            parts = mod_name.split(".")
            bases = [rel_base] if rel_base is not None else search_dirs
            for base in bases:
                if not base:
                    continue
                if base == parent_dir and rel_base is None and parts[0] != "palette":
                    continue
                cand_py = os.path.join(base, *parts) + ".py"
                if os.path.isfile(cand_py):
                    queue.append(os.path.abspath(cand_py))
                    break
                cand_pkg = os.path.join(base, *parts, "__init__.py")
                if os.path.isfile(cand_pkg):
                    queue.append(os.path.abspath(cand_pkg))
                    break
    return False


def check_script(
    script_path: str,
    timeout: float = DEFAULT_TIMEOUT,
    audio_timeout: Optional[float] = None,
    analyze_audio: bool = False,
    progress: bool = False,
    from_beat: Optional[float] = None,
    to_beat: Optional[float] = None,
    section: Optional[str] = None,
) -> Dict[str, Any]:
    """Dry-runs `script_path` and returns a report dict.

    Keys: `script`, `ok`, `errors`, `warnings`, `info`, `stdout`, `tracks`.
    `ok` is False if the script raised, or timed out.
    When `analyze_audio=True`, optional `from_beat`, `to_beat` (in beats) or `section`
    restricts in-memory audio measurement to that excerpt window (mutually exclusive:
    `section` cannot be combined with `from_beat`/`to_beat`).
    """
    clean_from, clean_to, clean_section = _validate_window_args(
        analyze_audio, from_beat, to_beat, section
    )
    is_windowed = clean_from is not None or clean_to is not None or clean_section is not None

    script_path = os.path.abspath(script_path)
    report: Dict[str, Any] = {
        "script": script_path,
        "ok": True,
        "errors": [],
        "warnings": [],
        "info": [],
        "stdout": "",
        "tracks": [],
        "estimated_render_seconds": 0.0,
    }
    if not os.path.isfile(script_path):
        report["ok"] = False
        report["errors"].append(
            {"type": "FileNotFoundError", "message": f"no such file: {script_path}", "line": None, "where": "script"}
        )
        return report

    from monochord.dsl import api

    tracks: List[Dict[str, Any]] = []
    latest_prog = [None]

    def _progress_cb(pct: float, rendered_sec: float, total_sec: float) -> None:
        latest_prog[0] = pct
        if progress:
            ev = {
                "type": "progress",
                "percent": round(pct, 1),
                "rendered_seconds": round(rendered_sec, 2),
                "total_seconds": round(total_sec, 2),
            }
            sys.stderr.write(json.dumps(ev) + "\n")
            sys.stderr.flush()

    on_prog = _progress_cb

    current_phase = ["script"]

    def observe(session: Any, output: str) -> None:
        current_phase[0] = "audio analysis"
        try:
            tracks.append(
                _track_report(
                    session,
                    output,
                    analyze_audio,
                    on_progress=on_prog,
                    from_beat=clean_from,
                    to_beat=clean_to,
                    section=clean_section,
                )
            )
            report["warnings"].extend(session.warnings)
            report["info"].extend(getattr(session, "info", []))
        finally:
            current_phase[0] = "script"

    def setup_env():
        prev_session = api.set_session(api.Session())
        prev_dry = api.set_dry_run(True, observe)
        return prev_dry, prev_session

    def teardown_env(token):
        prev_dry, prev_session = token
        api.set_dry_run(*prev_dry)
        api.set_session(prev_session)

    def on_complete():
        from monochord.dsl.time import _check_unentered_tempo_maps

        top_level = api.get_session()
        if top_level.backend.events or getattr(top_level.backend, "sample_events", None):
            tracks.append(
                _track_report(
                    top_level,
                    None,
                    analyze_audio,
                    on_progress=on_prog,
                    from_beat=clean_from,
                    to_beat=clean_to,
                    section=clean_section,
                )
            )
            tracks[-1]["output"] = "<top-level, not inside run_track>"
            report["warnings"].extend(top_level.warnings)
            report["info"].extend(getattr(top_level, "info", []))
        else:
            report["warnings"].extend(_check_unentered_tempo_maps(top_level))

    ok, errors, out = run_script_in_thread(
        script_path=script_path,
        target_name="__monochord_check__",
        timeout=timeout,
        audio_timeout=audio_timeout,
        setup_fn=setup_env,
        teardown_fn=teardown_env,
        get_phase=lambda: current_phase[0],
        get_progress=lambda: latest_prog[0],
        on_complete=on_complete,
    )

    report["ok"] = ok
    report["errors"] = errors
    report["stdout"] = out
    report["tracks"] = tracks

    if script_path.endswith(".py") and _script_imports_deprecated_production(script_path):
        report["warnings"].append(_PRODUCTION_DEPRECATION_WARNING)

    if not report["errors"]:
        if not tracks:
            if is_windowed:
                if clean_section is not None:
                    msg = f"unknown section {clean_section!r}; valid sections: []"
                else:
                    msg = "window is empty: the script schedules no notes or samples"
                report["errors"].append({
                    "type": "ValueError",
                    "message": msg,
                    "line": None,
                    "where": "cli",
                })
            else:
                report["warnings"].append("the script schedules no notes or samples (no run_track block plays anything)")
        for t in tracks:
            pre = t.get("pre_limiter_peak")
            overflow_info = t.get("overflow_info")
            is_overflow = (pre is not None and (not math.isfinite(pre) or pre > 100.0)) or (overflow_info is not None)
            if is_overflow:
                th = overflow_info.get("thread", "main") if overflow_info else "main"
                sy = overflow_info.get("synth", "unknown") if overflow_info else "unknown"
                if sy == "unknown" and t.get("synths") and len(t["synths"]) == 1:
                    sy = t["synths"][0]
                peak_str = f"{pre:.2f}" if (pre is not None and math.isfinite(pre)) else str(pre)
                report["errors"].append({
                    "type": "AudioOverflowError",
                    "message": f"audio overflow (pre-limiter peak {peak_str}) in thread '{th}' using synth '{sy}'",
                    "line": None,
                    "where": "audio",
                })
            elif t["peak"] is not None:
                pre_lim_sat = (
                    pre is not None
                    and math.isfinite(pre)
                    and pre > 1.0
                )
                if t["peak"] == 0.0:
                    if "renders as silence" not in t["warnings"]:
                        t["warnings"].append("renders as silence")
                    report["warnings"].append(f"{t['output']}: renders as silence")
                elif t["peak"] >= 0.98 or pre_lim_sat:
                    sugg = t.get("suggested_gain_reduction_db", 0.0)
                    if pre is not None and pre > 1.0:
                        t_msg = (
                            f"peak {t['peak']:.2f} (pre-limiter {pre:.2f}, suggested gain reduction: {sugg:+.1f} dB): "
                            "the limiter is saturating; lower amp values"
                        )
                        if t_msg not in t["warnings"]:
                            t["warnings"].append(t_msg)
                        report["warnings"].append(
                            f"{t['output']}: peak {t['peak']:.2f} (pre-limiter {pre:.2f}, suggested gain reduction: {sugg:+.1f} dB), the limiter is saturating; lower amp values"
                        )
                    else:
                        t_msg = f"peak {t['peak']:.2f}: the limiter is saturating; lower amp values"
                        if t_msg not in t["warnings"]:
                            t["warnings"].append(t_msg)
                        report["warnings"].append(
                            f"{t['output']}: peak {t['peak']:.2f}, the limiter is saturating; lower amp values"
                        )
            elif t.pop("_all_amp_zero", False):
                if "renders as silence" not in t["warnings"]:
                    t["warnings"].append("renders as silence")
                report["warnings"].append(f"{t['output']}: renders as silence")
    report["ok"] = not report["errors"]
    report["estimated_render_seconds"] = round(
        sum(t.get("estimated_render_seconds", 0.0) for t in tracks), 2
    )
    report["warnings"] = list(dict.fromkeys(report["warnings"]))
    report["info"] = list(dict.fromkeys(report["info"]))
    return report


def format_report(report: Dict[str, Any]) -> str:
    """Human-readable form of a `check_script` report."""
    name = os.path.basename(report["script"])
    lines = [f"monochord check: {name}  {'OK' if report['ok'] else 'FAILED'}"]
    for err in report["errors"]:
        loc = f"line {err['line']}" if err["line"] else err["where"]
        where = "" if err["where"] == "script" or not err["line"] else f" in {err['where']}"
        lines.append(f"  error: {loc}{where}: {err['type']}: {err['message']}")
    for t in report["tracks"]:
        is_mono = t.get("channels") == 1 or bool(t.get("lufs_note"))
        peak = f", peak {t['peak']:.2f}" if t["peak"] is not None else ""
        pre = t.get("pre_limiter_peak")
        if pre is not None and (not math.isfinite(pre) or pre > 1.0):
            if not math.isfinite(pre) or pre > 100.0:
                peak_str = f"{pre:.2f}" if math.isfinite(pre) else str(pre)
                peak += f" (pre-limiter {peak_str}, overflow)"
            else:
                peak += f" (pre-limiter {pre:.2f}, gain reduction {t['suggested_gain_reduction_db']:+.1f} dB)"
        extras = []
        if t["synths"]:
            extras.append("synths " + ",".join(t["synths"]))
        if t["sample_files"]:
            extras.append("samples " + ",".join(t["sample_files"]))
        if t["fx"]:
            extras.append("fx " + ",".join(t["fx"]))
        est = t.get("estimated_render_seconds")
        est_str = f" (estimated render: ~{est:.1f}s)" if est is not None and est > 0 else ""
        bpm_range = t.get("bpm_range")
        if bpm_range and len(bpm_range) == 2 and bpm_range[0] != bpm_range[1]:
            bpm_str = f"{t['bpm']:g} bpm (range {bpm_range[0]:g}-{bpm_range[1]:g} bpm)"
        else:
            bpm_str = f"{t['bpm']:g} bpm"
        tl = t.get("timeline_seconds")
        tl_str = (
            f" (timeline {tl:.2f}s)"
            if tl is not None and abs(t["duration_seconds"] - tl) >= 0.005
            else ""
        )
        exc = t.get("excerpt")
        exc_str = ""
        if isinstance(exc, dict):
            sec_label = f"section '{exc['section']}', " if exc.get("section") else ""
            exc_str = (
                f" [excerpt: {sec_label}beats {exc['from_beat']:g}-{exc['to_beat']:g}, "
                f"{exc['from_seconds']:.2f}-{exc['to_seconds']:.2f}s]"
            )
        lines.append(
            f"  track {t['output']}{exc_str}: {t['notes']} notes, {t['samples']} samples, "
            f"{t['duration_seconds']:.2f}s{tl_str} at {bpm_str}{est_str}{peak}"
        )
        if t.get("peak_db") is not None and t.get("rms_db") is not None:
            mono_lufs_tag = MONO_LUFS_TEXT_SUFFIX if is_mono else ""
            lufs_str = f", {t['lufs']:g} LUFS{mono_lufs_tag}" if t.get("lufs") is not None else ""
            t_dist = t.get("distortion_db")
            t_dist_str = (
                f", distortion max {t_dist['max']:g} dB (mean {t_dist['mean']:g} dB)"
                if isinstance(t_dist, dict) and t_dist.get("max", -120.0) > -120.0
                else ""
            )
            tp_str = f", true peak {t['true_peak_db']:g} dBTP" if t.get("true_peak_db") is not None else ""
            lines.append(f"    peak {t['peak_db']:g} dBFS{tp_str}, rms {t['rms_db']:g} dB{lufs_str}{t_dist_str}")
        if extras:
            lines.append("    " + "; ".join(extras))
        thread_names = set()
        if t.get("threads"):
            for th in t["threads"]:
                th_name = th.get("thread", "thread")
                thread_names.add(th_name)
                if th.get("peak_db") is not None and th.get("rms_db") is not None:
                    pk_str = f", peak {th['peak_db']:g} dBFS, rms {th['rms_db']:g} dB"
                    if th.get("centroid_hz") is not None and th.get("crest_db") is not None:
                        pk_str += f", centroid {th['centroid_hz']:.0f} Hz, crest {th['crest_db']:.1f} dB"
                else:
                    pk = th.get("peak")
                    pk_str = f", peak {pk:.2f}" if pk is not None else ""
                lines.append(
                    f"    thread {th_name}: {th.get('notes', 0)} notes, {th.get('samples', 0)} samples, "
                    f"active {th.get('first_seconds', 0.0):.2f}s-{th.get('last_seconds', 0.0):.2f}s{pk_str}"
                )
        for st in t.get("stems") or []:
            if st.get("source") in thread_names and not st.get("note"):
                continue
            note_s = f" [{st['note']}]" if st.get("note") else ""
            if st.get("silent"):
                lines.append(f"    stem {st['source']}: (silent){note_s}")
            else:
                pk_str = f"peak {st['peak_db']:g} dBFS, rms {st['rms_db']:g} dB"
                if st.get("centroid_hz") is not None and st.get("crest_db") is not None:
                    pk_str += f", centroid {st['centroid_hz']:.0f} Hz, crest {st['crest_db']:.1f} dB"
                lines.append(f"    stem {st['source']}: {pk_str}{note_s}")
        for b_name, b_info in (t.get("buses") or {}).items():
            if isinstance(b_info, dict):
                b_gr = b_info.get("gain_reduction_db")
                b_dist = b_info.get("distortion_db")
                has_gr = isinstance(b_gr, dict) and b_gr.get("max", 0.0) > 0.0
                has_dist = isinstance(b_dist, dict) and b_dist.get("max", -120.0) > -120.0
                if has_gr or has_dist:
                    b_parts = [
                        f"peak {b_info.get('peak_db', -120.0):g} dBFS",
                        f"rms {b_info.get('rms_db', -120.0):g} dB",
                    ]
                    if has_gr:
                        b_parts.append(f"gain reduction max {b_gr['max']:g} dB (mean {b_gr['mean']:g} dB)")
                    if has_dist:
                        b_parts.append(f"distortion max {b_dist['max']:g} dB (mean {b_dist['mean']:g} dB)")
                    lines.append(f"    bus {b_name}: " + ", ".join(b_parts))
        if t.get("sections"):
            for sec in t["sections"]:
                s_name = sec.get("name", "section")
                s_peak = sec.get("peak_db")
                s_rms = sec.get("rms_db")
                s_lufs = sec.get("lufs")
                s_pre = sec.get("pre_limiter_peak")
                sec_peak = ""
                if s_peak is not None and s_rms is not None:
                    pre_s = ""
                    if s_pre is not None and (not math.isfinite(s_pre) or s_pre > 1.0):
                        p_str = f"{s_pre:.2f}" if math.isfinite(s_pre) else str(s_pre)
                        pre_s = f" (pre-limiter {p_str})"
                    s_tp = sec.get("true_peak_db")
                    tp_s = f", true peak {s_tp:g} dBTP" if s_tp is not None else ""
                    sec_mono_tag = MONO_LUFS_TEXT_SUFFIX if (is_mono or sec.get("lufs_note")) else ""
                    lufs_s = f", {s_lufs:g} LUFS{sec_mono_tag}" if s_lufs is not None else ""
                    sec_peak = f", peak {s_peak:+.1f} dBFS{pre_s}{tp_s}, rms {s_rms:+.1f} dB{lufs_s}"
                poly_s = ""
                if sec.get("max_polyphony") is not None and sec.get("mean_polyphony") is not None:
                    poly_s = f", polyphony max {sec['max_polyphony']} (mean {sec['mean_polyphony']:g})"
                    if sec.get("max_onsets_10ms") is not None:
                        poly_s += f", max 10ms onsets {sec['max_onsets_10ms']}"
                sec_gr = sec.get("gain_reduction_db")
                gr_s = (
                    f", gain reduction max {sec_gr['max']:g} dB (mean {sec_gr['mean']:g} dB)"
                    if isinstance(sec_gr, dict) and sec_gr.get("max", 0.0) > 0.0
                    else ""
                )
                sec_dist = sec.get("distortion_db")
                dist_s = (
                    f", distortion max {sec_dist['max']:g} dB (mean {sec_dist['mean']:g} dB)"
                    if isinstance(sec_dist, dict) and sec_dist.get("max", -120.0) > -120.0
                    else ""
                )
                st_b = sec.get("start_beat", 0)
                end_b = sec.get("end_beat", 0)
                st_s = sec.get("start_seconds")
                end_s = sec.get("end_seconds")
                time_str = f" ({st_s:.2f}-{end_s:.2f}s)" if (st_s is not None and end_s is not None) else ""
                lines.append(f"    section {s_name}: beats {st_b:g}-{end_b:g}{time_str}{sec_peak}{poly_s}{gr_s}{dist_s}")
                if sec.get("threads"):
                    if isinstance(sec["threads"], dict):
                        for th_name, val in sec["threads"].items():
                            if isinstance(val, dict):
                                p = f", peak {val['peak_db']:+.1f} dBFS" if "peak_db" in val else ""
                                r = f", rms {val['rms_db']:+.1f} dB" if "rms_db" in val else ""
                                lines.append(f"      thread {th_name}: {val.get('events', '')} events{p}{r}")
                            else:
                                lines.append(f"      thread {th_name}: {val} events")
                    elif isinstance(sec["threads"], list):
                        for th in sec["threads"]:
                            if isinstance(th, dict):
                                lines.append(f"      thread {th.get('thread', 'unknown')}: peak {th.get('peak_db', 0.0):+.1f} dBFS, rms {th.get('rms_db', 0.0):+.1f} dB")
                            else:
                                lines.append(f"      thread {th}")
                else:
                    lines.append("      (no events)")
    for w in report["warnings"]:
        lines.append(f"  warning: {w}")
    for i in report.get("info", []):
        lines.append(f"  info: {i}")
    if report["stdout"].strip():
        lines.append("  script output:")
        lines.extend("    " + l for l in report["stdout"].rstrip().splitlines())
    return "\n".join(lines)
