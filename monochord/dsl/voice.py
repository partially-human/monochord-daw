"""Voice class for contrapuntal voice management, articulation, and phrasing."""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from monochord.core.dynamics import DynamicEnvelope, _warn_if_past
from monochord.core.notes import _strip_colon
from monochord.dsl.notes import _is_pitch_sequence, get_current_dynamics, play
from monochord.dsl.rings import Ring
from monochord.dsl.threads import get_session
from monochord.dsl.time import (
    _straight_step_delta,
    get_current_clock,
    get_current_groove,
    sleep,
)


def _play_breath(
    beats: float = 0.25,
    amp: float = 0.08,
    bus: Optional[str] = None,
) -> None:
    total = float(beats)
    play(
        "C4",
        synth="noise",
        amp=amp,
        attack=total * 0.4,
        decay=0.0,
        sustain=total * 0.2,
        release=total * 0.4,
        cutoff=3200,
        bus=bus,
    )
    sleep(total)


ARTICULATION_MAP: Dict[str, Tuple[float, float]] = {
    "staccato": (0.5, 1.0),
    "staccatissimo": (0.3, 1.0),
    "martellato": (0.4, 1.25),
    "marcato": (0.7, 1.2),
    "accent": (0.9, 1.25),
    "tenuto": (1.0, 1.0),
    "legato": (0.95, 1.0),
    "portato": (0.75, 1.0),
    "normal": (0.9, 1.0),
    "portamento": (0.95, 1.0),
    "glide": (0.95, 1.0),
}


def _parse_articulation(
    val: Union[str, float, int, None], default_legato: float = 0.9
) -> Tuple[float, float]:
    """Parses an articulation or legato value into (legato_fraction, amp_weight).

    Args:
        val: Articulation name ('staccato', 'accent', 'tenuto', etc.) or numeric legato fraction in (0.0, 1.0].
        default_legato: Default legato fraction if val is None.

    Returns:
        Tuple of (legato_fraction, amp_weight).
    """
    if val is None:
        return (default_legato, 1.0)
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        raise ValueError(
            f"Invalid legato {val!r}; expected a number in (0.0, 1.0] or one of {sorted(ARTICULATION_MAP)}"
        )
    if isinstance(val, (int, float)):
        num = float(val)
        if not math.isfinite(num) or num <= 0.0 or num > 1.0:
            raise ValueError(
                f"Invalid legato {val!r}; expected a number in (0.0, 1.0] or one of {sorted(ARTICULATION_MAP)}"
            )
        return (num, 1.0)
    name = _strip_colon(val).lower()
    if name in ARTICULATION_MAP:
        return ARTICULATION_MAP[name]
    raise ValueError(
        f"Invalid legato {val!r}; expected a number in (0.0, 1.0] or one of {sorted(ARTICULATION_MAP)}"
    )


class Voice:
    """Manages an independent melodic/contrapuntal voice with automatic legato envelope shaping,
    attack shaping, and dynamic envelopes.

    Eliminates repetitive manual loops, duration calculations, and per-note envelope
    tinkering when writing polyphonic counterpoint.
    Note: `Voice("lead")` does not set the stem—wrap it in `@in_thread(name="lead")`
    (or pass `bus="lead"`).

    Args:
        name: Name of the voice/part (e.g. 'bass', 'soprano'); descriptive label only (wrap in `@in_thread(name=...)` to set the stem).
        synth: Synth to use for this voice (default 'beep').
        amp: Base amplitude for notes played by this voice (default 0.5).
        pan: Stereo pan position for this voice (-1.0 to 1.0, default 0.0).
        attack: Default attack time in beats for notes played by this voice (default 0.0).
        gain: Master gain multiplier applied to all notes of this voice (default 1.0).
        dynamics: Optional DynamicEnvelope or sequence of (beat, amp) points for this voice.

    Examples:
        >>> v = Voice("vox1", synth="saw", amp=0.4, pan=-0.3, attack=0.01)
        >>> v.play_line([("C4", 1), ("D4", 1), ("E4", 2)], legato=0.85)
        >>> v.play_line([("C5", 1.0, "accent", 1.1), ("B4", 0.5, "staccato", 0.9)])
    """

    def __init__(
        self,
        name: str = "voice",
        synth: str = "beep",
        amp: float = 0.5,
        pan: float = 0.0,
        attack: float = 0.0,
        gain: float = 1.0,
        dynamics: Optional[
            Union[DynamicEnvelope, Sequence[Tuple[float, float]]]
        ] = None,
        bus: Optional[str] = None,
        send: Optional[float] = None,
        **kwargs: Any,
    ):
        self.name = name
        self.synth = synth
        self.amp = float(amp)
        self.pan = float(pan)
        self.attack = float(attack)
        self.gain = float(gain)
        self.dynamics: Optional[DynamicEnvelope] = None
        self.bus = bus
        self.send = send
        self.extra_params = dict(kwargs)
        self._last_note: Optional[Union[int, float, str]] = None
        if dynamics is not None:
            clock = get_current_clock()
            cur_beat = clock.logical_beats if clock is not None else 0.0
            if isinstance(dynamics, DynamicEnvelope):
                self.dynamics = dynamics
            elif hasattr(dynamics, "to_envelope"):
                self.dynamics = dynamics.to_envelope(cur_beat)
            else:
                self.dynamics = DynamicEnvelope(dynamics)
            if (
                self.dynamics is not None
                and getattr(self.dynamics, "_first_eval_beat", None) is None
            ):
                _warn_if_past(self.dynamics, cur_beat, get_session())

    def play(
        self,
        note: Union[int, float, str, List[Union[int, float, str]], None],
        dur: float = 1.0,
        legato: Union[float, str] = 0.9,
        attack: Optional[float] = None,
        amp: Optional[float] = None,
        amp_weight: float = 1.0,
        from_note: Optional[Union[int, float, str]] = None,
        glide: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        """Plays a single note, chord, or rest with automatic legato shaping and advances the clock by `dur` beats.

        Args:
            note: Pitch name, MIDI number, breakpoint envelope `[(beat, pitch), ...]`, list of pitches (chord), or None/'r'/':rest'.
            dur: Total duration of the step in beats (default 1.0).
            legato: Fraction of step sounding or named articulation (e.g. 'staccato', 'accent', 'tenuto', 'portamento').
            attack: Attack time in beats (overrides voice default attack).
            amp: Absolute amplitude override, breakpoint envelope `[(beat, amp), ...]` that moves during the note, or callable sampled once at note onset. If None, queries dynamic envelope or voice amp.
            amp_weight: Relative volume scaling factor (e.g. 1.2 for accent).
            from_note: Starting pitch for a slide/portamento into `note` (e.g. "D#4" sliding into "E4").
            glide: Glide/slide duration in beats (default min(0.25, dur * 0.5) when gliding).
            **kwargs: Extra parameters passed to `play()` (e.g. synth, pan, cutoff, vowel; `pan`, `cutoff`, `vowel` also accept `[(beat, value), ...]`).

        Examples:
            >>> v = Voice("lead", synth="saw", amp=0.4)
            >>> v.play("C4", dur=1.0, legato="accent")
            >>> v.play("E4", dur=2.0, from_note="D#4", glide=0.25)
        """
        if dur <= 0:
            raise ValueError(f"dur must be positive, got {dur}")
        legato_frac, artic_weight = _parse_articulation(
            legato, default_legato=0.9
        )
        actual_weight = float(amp_weight) * artic_weight
        if note is None or (
            isinstance(note, str)
            and _strip_colon(note).lower() in ("rest", "r", "_")
        ):
            self._last_note = None
            sleep(dur)
            return

        clock = get_current_clock()
        cur_beat = clock.logical_beats

        play_opts = dict(self.extra_params)
        play_opts.update(kwargs)

        dyn_override = play_opts.pop("dynamics", None)
        if dyn_override is False:
            dyn = None
        elif dyn_override is not None:
            dyn = dyn_override
        else:
            dyn = self.dynamics if self.dynamics is not None else get_current_dynamics()

        raw_amp = amp if amp is not None else play_opts.pop("amp", self.amp)
        if isinstance(raw_amp, (list, tuple)) or callable(raw_amp):
            resolved_amp: Any = raw_amp
        else:
            resolved_amp = float(raw_amp)
        voice_amp_scale = self.gain * actual_weight * play_opts.pop("amp_scale", 1.0)
        pass_dyn: Any = dyn if dyn is not None else False

        groove = get_current_groove()
        cur_nom = getattr(clock, "_nominal_beats", cur_beat)
        c1_prev = getattr(clock, "_cycle_end_beat", 0.0)
        if groove is not None and groove.is_active:
            step_dur = groove.step_duration(
                cur_beat,
                dur,
                nominal_beat=cur_nom,
                cycle_end_beat=c1_prev if c1_prev > cur_nom + 1e-9 else None,
            )
        else:
            step_dur = _straight_step_delta(clock, dur)

        act_attack = self.attack if attack is None else float(attack)
        total_sounding = step_dur * legato_frac
        sus = max(0.0, total_sounding - act_attack)
        rel = max(0.0, step_dur - (act_attack + sus))

        note_is_env = isinstance(note, (list, tuple)) and not _is_pitch_sequence(note)
        is_portamento = (
            isinstance(legato, str)
            and _strip_colon(legato).strip().lower() in ("portamento", "glide")
        ) or (glide is not None and self._last_note is not None)
        if note_is_env:
            actual_from = None
        elif from_note is not None:
            actual_from = from_note
        elif is_portamento and self._last_note is not None:
            if _is_pitch_sequence(note):
                actual_from = (
                    self._last_note
                    if _is_pitch_sequence(self._last_note)
                    and len(self._last_note) == len(note)
                    else None
                )
            else:
                actual_from = (
                    self._last_note
                    if not _is_pitch_sequence(self._last_note)
                    else None
                )
        else:
            actual_from = None

        if actual_from is not None and actual_from != note:
            glide_dur = (
                float(glide)
                if glide is not None
                else float(play_opts.pop("slide_dur", min(0.25, dur * 0.5)))
            )
            start_note = actual_from
            play_opts["target_note"] = note
            play_opts["slide_dur"] = glide_dur
        else:
            start_note = note
            if glide is not None:
                play_opts["slide_dur"] = float(glide)

        if note_is_env and len(note) > 0 and isinstance(note[-1], (list, tuple)) and len(note[-1]) == 2:
            self._last_note = note[-1][1]
        else:
            self._last_note = note

        play(
            start_note,
            synth=play_opts.pop("synth", self.synth),
            amp=resolved_amp,
            amp_scale=voice_amp_scale,
            pan=play_opts.pop("pan", self.pan),
            attack=play_opts.pop("attack", act_attack),
            sustain=play_opts.pop("sustain", sus),
            release=play_opts.pop("release", rel),
            bus=play_opts.pop("bus", self.bus),
            send=play_opts.pop("send", self.send),
            dynamics=pass_dyn,
            **play_opts,
        )
        sleep(dur)

    def play_line(
        self,
        line: Sequence[Any],
        legato: Union[float, str] = 0.9,
        **kwargs: Any,
    ) -> None:
        """Plays a sequence of note items with automatic articulation and dynamic shaping.

        Supports flexible note tuple formats:
        - `pitch` -> 1 beat, default legato
        - `(pitch, dur)` -> dur beats, default legato
        - `(pitch, dur, legato_or_articulation)` -> dur beats, specified articulation/legato
        - `(pitch, dur, legato_or_articulation, amp_weight)` -> specified articulation and amplitude weighting
        - `(pitch, dur, legato_or_articulation, amp_weight, glide_or_from_dict)` -> with portamento / meend glide
        - `dict`: `{"note": "E4", "dur": 2, "articulation": "legato", "amp": 1.0, "from": "D#4", "glide": 0.25}` (`"amp"` / `"amp_weight"` / `"weight"` is a relative weight scaling `voice.amp`, same as the 4-tuple's 4th element)

        Args:
            line: Sequence of note definitions or tuples.
            legato: Default legato or articulation if not specified in the tuple.
            **kwargs: Extra parameters passed to `play()`.

        Examples:
            >>> v = Voice("lead", synth="saw", amp=0.4)
            >>> v.play_line([("C4", 1.0), ("D4", 0.5, "staccato"), ("E4", 1.5)], legato=0.85)
        """
        for item in line:
            if isinstance(item, dict):
                note = item.get("note", item.get("pitch"))
                dur = item.get("dur", item.get("duration", 1.0))
                item_legato = item.get(
                    "legato",
                    item.get("articulation", item.get("art", legato)),
                )
                w_amp = item.get("amp")
                w_amp_weight = item.get("amp_weight")
                w_weight = item.get("weight")
                weight = (
                    (float(w_amp) if w_amp is not None else 1.0)
                    * (float(w_amp_weight) if w_amp_weight is not None else 1.0)
                    * (float(w_weight) if w_weight is not None else 1.0)
                )
                from_n = item.get("from", item.get("from_note"))
                glide_val = item.get("glide", item.get("glide_dur"))
                extra = {
                    k: v
                    for k, v in item.items()
                    if k
                    not in (
                        "note",
                        "pitch",
                        "dur",
                        "duration",
                        "legato",
                        "articulation",
                        "art",
                        "amp_weight",
                        "weight",
                        "amp",
                        "from",
                        "from_note",
                        "glide",
                        "glide_dur",
                    )
                }
                play_kwargs = {**kwargs, **extra}
                self.play(
                    note,
                    dur=float(dur),
                    legato=item_legato,
                    amp_weight=float(weight),
                    from_note=from_n,
                    glide=glide_val,
                    **play_kwargs,
                )
            elif isinstance(item, (tuple, list)):
                n_items = len(item)
                from_n, glide_val = None, None
                if n_items == 1:
                    note, dur, item_legato, weight = item[0], 1.0, legato, 1.0
                elif n_items == 2:
                    note, dur = item
                    item_legato, weight = legato, 1.0
                elif n_items == 3:
                    note, dur, item_legato = item
                    weight = 1.0
                elif n_items == 4:
                    note, dur, item_legato, weight = item
                else:
                    note, dur, item_legato, weight, opt5 = (
                        item[0],
                        item[1],
                        item[2],
                        item[3],
                        item[4],
                    )
                    if isinstance(opt5, dict):
                        from_n = opt5.get("from", opt5.get("from_note"))
                        glide_val = opt5.get("glide", opt5.get("glide_dur"))
                    elif isinstance(opt5, (int, float)):
                        glide_val = float(opt5)
                    else:
                        from_n = opt5

                self.play(
                    note,
                    dur=float(dur),
                    legato=item_legato,
                    amp_weight=float(weight),
                    from_note=from_n,
                    glide=glide_val,
                    **kwargs,
                )
            else:
                self.play(item, dur=1.0, legato=legato, amp_weight=1.0, **kwargs)

    def phrase(
        self,
        notes: Sequence[Any],
        dur: Union[float, Sequence[float]] = 1.0,
        arc: Optional[
            Union[
                float,
                Tuple[float, float],
                Tuple[float, float, float],
                bool,
                str,
            ]
        ] = None,
        rest: float = 0.0,
        breath: bool = False,
        breath_dur: float = 0.25,
        breath_amp: float = 0.08,
        legato: Union[float, str] = 0.9,
        amp: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        """Plays a melodic phrase with natural musical shaping, optional dynamic arch, breath, and trailing rest.

        Args:
            notes: Sequence of notes or tuples/dicts.
            dur: Duration in beats per note, or sequence of durations (list, tuple, or Ring; cycles if shorter than `notes`).
            arc: Dynamic arch shape:
                - "arch" / True: default arch swelling to 1.3x voice amp at apex
                - "crescendo": dynamic ramp from 0.6x to 1.3x
                - "decrescendo" / "diminuendo": dynamic ramp from 1.3x to 0.6x
                - "flat": constant amplitude
                - float (e.g. 0.8): peak amplitude at apex
                - (start, peak): symmetric arch from start to peak and back to start
                - (start, peak, end): asymmetric arch from start to peak to end
            rest: Trailing rest duration in beats after the phrase.
            breath: If True, plays a vocal breath intake after the phrase.
            breath_dur: Breath duration in beats (default 0.25).
            breath_amp: Breath amplitude (default 0.08).
            legato: Default legato fraction or articulation.
            amp: Base amplitude override for the phrase (default None, uses voice amp; `arc` scales around it).
            **kwargs: Extra parameters passed to `play()`.

        Examples:
            >>> v = Voice("lead", synth="saw", amp=0.4)
            >>> v.phrase(["C4", "D4", "E4", "G4"], dur=1.0, arc="arch", breath=True)
        """
        n_notes = len(notes)
        if n_notes == 0:
            if breath:
                _play_breath(
                    beats=breath_dur,
                    amp=breath_amp,
                    bus=self.bus,
                )
            if rest > 0:
                sleep(rest)
            return

        use_arc = arc is not None and arc is not False
        base_amp = (float(amp) if amp is not None else self.amp) * self.gain

        if use_arc:
            if arc is True or arc == "arch":
                start_a, peak_a, end_a = (
                    base_amp * 0.7,
                    base_amp * 1.3,
                    base_amp * 0.7,
                )
            elif arc == "crescendo":
                start_a, peak_a, end_a = (
                    base_amp * 0.6,
                    base_amp * 1.3,
                    base_amp * 1.3,
                )
            elif arc in ("decrescendo", "diminuendo"):
                start_a, peak_a, end_a = (
                    base_amp * 1.3,
                    base_amp * 0.6,
                    base_amp * 0.6,
                )
            elif arc == "flat":
                start_a, peak_a, end_a = base_amp, base_amp, base_amp
            elif isinstance(arc, str):
                raise ValueError(
                    f"Unknown phrase arc '{arc}'. Valid choices: 'arch', 'crescendo', 'decrescendo', 'diminuendo', 'flat', True, a peak float, or a (start, peak[, end]) tuple."
                )
            elif isinstance(arc, (int, float)):
                start_a, peak_a, end_a = (
                    base_amp * 0.7,
                    float(arc) * self.gain,
                    base_amp * 0.7,
                )
            elif isinstance(arc, (tuple, list, Ring)):
                if len(arc) == 2:
                    start_a, peak_a, end_a = (
                        float(arc[0]) * self.gain,
                        float(arc[1]) * self.gain,
                        float(arc[0]) * self.gain,
                    )
                elif len(arc) >= 3:
                    start_a, peak_a, end_a = (
                        float(arc[0]) * self.gain,
                        float(arc[1]) * self.gain,
                        float(arc[2]) * self.gain,
                    )
                else:
                    start_a, peak_a, end_a = base_amp, base_amp, base_amp
            else:
                raise ValueError(
                    f"Unknown phrase arc '{arc}'. Valid choices: 'arch', 'crescendo', 'decrescendo', 'diminuendo', 'flat', True, a peak float, or a (start, peak[, end]) tuple."
                )

            weights = [base_amp] * n_notes
            for i in range(n_notes):
                t = (i / (n_notes - 1)) if n_notes > 1 else 0.5
                if t <= 0.5:
                    w = start_a + (peak_a - start_a) * (t / 0.5)
                else:
                    w = peak_a + (end_a - peak_a) * ((t - 0.5) / 0.5)
                weights[i] = w
        else:
            weights = [base_amp] * n_notes

        if isinstance(dur, (list, tuple, Ring)):
            if len(dur) == 0:
                raise ValueError("dur sequence must not be empty")
            dur_list: Sequence[Any] = dur
        else:
            dur_list = [dur] * n_notes
        line_kwargs = {**kwargs, "amp": amp} if amp is not None else kwargs

        for i, item in enumerate(notes):
            d = dur_list[i % len(dur_list)]
            w = weights[i]
            if isinstance(item, dict):
                it_copy = dict(item)
                if use_arc:
                    scale_factor = w / base_amp if base_amp > 0 else 1.0
                    cur_aw = it_copy.get("amp_weight")
                    it_copy["amp_weight"] = (
                        (float(cur_aw) if cur_aw is not None else 1.0)
                        * scale_factor
                    )
                self.play_line([it_copy], legato=legato, **line_kwargs)
            elif isinstance(item, (tuple, list)):
                if use_arc:
                    scale_factor = w / base_amp if base_amp > 0 else 1.0
                    n_tup = len(item)
                    if n_tup == 1:
                        new_item = (item[0], 1.0, legato, scale_factor)
                    elif n_tup == 2:
                        new_item = (item[0], item[1], legato, scale_factor)
                    elif n_tup == 3:
                        new_item = (item[0], item[1], item[2], scale_factor)
                    elif n_tup == 4:
                        new_item = (
                            item[0],
                            item[1],
                            item[2],
                            float(item[3]) * scale_factor,
                        )
                    else:
                        new_item = (
                            item[0],
                            item[1],
                            item[2],
                            float(item[3]) * scale_factor,
                        ) + tuple(item[4:])
                    self.play_line([new_item], legato=legato, **line_kwargs)
                else:
                    self.play_line([item], legato=legato, **line_kwargs)
            else:
                if use_arc:
                    self.play(item, dur=float(d), legato=legato, amp=w, **kwargs)
                else:
                    self.play(item, dur=float(d), legato=legato, amp=amp, **kwargs)

        if breath:
            _play_breath(
                beats=breath_dur,
                amp=breath_amp,
                bus=self.bus,
            )
        if rest > 0:
            sleep(rest)
