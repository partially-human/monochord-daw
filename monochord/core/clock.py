import math
import threading
from typing import Optional, Any, List, Tuple


class _TempoSegment:
    """A segment of the timeline governed by a constant BPM or a dynamic TempoMap."""

    def __init__(
        self,
        start_beat: float,
        start_seconds: float,
        bpm: Optional[float] = None,
        tempo_map: Optional[Any] = None,
        map_start_beat: float = 0.0,
        end_beat: Optional[float] = None,
        end_seconds: Optional[float] = None,
        restored: bool = False,
        custom: bool = False,
    ):
        self.start_beat = float(start_beat)
        self.start_seconds = float(start_seconds)
        self.bpm = float(bpm) if bpm is not None else None
        self.tempo_map = tempo_map
        self.map_start_beat = float(map_start_beat)
        self.end_beat = float(end_beat) if end_beat is not None else None
        self.end_seconds = float(end_seconds) if end_seconds is not None else None
        self.restored = bool(restored)
        self.custom = bool(custom)
        self._unadvanced_active_seg: Optional["_TempoSegment"] = None

    def copy(self) -> "_TempoSegment":
        seg = _TempoSegment(
            start_beat=self.start_beat,
            start_seconds=self.start_seconds,
            bpm=self.bpm,
            tempo_map=self.tempo_map,
            map_start_beat=self.map_start_beat,
            end_beat=self.end_beat,
            end_seconds=self.end_seconds,
            restored=self.restored,
            custom=self.custom,
        )
        if self._unadvanced_active_seg is not None:
            seg._unadvanced_active_seg = self._unadvanced_active_seg.copy()
        return seg

    def slice_beats(
        self,
        b0: float,
        b1: Optional[float],
        start_seconds: float,
    ) -> "_TempoSegment":
        map_offset = max(0.0, float(b0) - self.start_beat)
        seg = _TempoSegment(
            start_beat=float(b0),
            start_seconds=float(start_seconds),
            bpm=self.bpm,
            tempo_map=self.tempo_map,
            map_start_beat=self.map_start_beat + map_offset,
            end_beat=float(b1) if b1 is not None else None,
            end_seconds=None,
            restored=self.restored if float(b0) == self.start_beat else False,
            custom=self.custom,
        )
        if b1 is not None:
            seg.end_seconds = seg.beat_to_seconds(float(b1))
        return seg

    def beat_to_seconds(self, b: float) -> float:
        if self.tempo_map is not None:
            map_b = (b - self.start_beat) + self.map_start_beat
            dt = self.tempo_map.beat_to_seconds(map_b) - self.tempo_map.beat_to_seconds(self.map_start_beat)
            return self.start_seconds + dt
        else:
            bpm = self.bpm if self.bpm is not None else 120.0
            return self.start_seconds + (b - self.start_beat) * (60.0 / bpm)

    def seconds_to_beat(self, s: float) -> float:
        if self.tempo_map is not None:
            elapsed = s - self.start_seconds
            target_tm_sec = self.tempo_map.beat_to_seconds(self.map_start_beat) + elapsed
            target_map_b = self.tempo_map.seconds_to_beat(target_tm_sec)
            return self.start_beat + (target_map_b - self.map_start_beat)
        else:
            bpm = self.bpm if self.bpm is not None else 120.0
            return self.start_beat + (s - self.start_seconds) * (bpm / 60.0)

    def bpm_at_beat(self, b: float) -> float:
        if self.tempo_map is not None:
            map_b = (b - self.start_beat) + self.map_start_beat
            return self.tempo_map.bpm_at(map_b)
        else:
            return self.bpm if self.bpm is not None else 120.0


class Clock:
    """Tracks logical time in beats and seconds based on a metronome BPM or dynamic tempo map."""

    def __init__(self, bpm: float = 120.0, tempo_map: Optional[Any] = None):
        self._lock = threading.RLock()
        self._bpm = float(bpm)
        self._tempo_map = tempo_map
        # Logical time measured in beats from start
        self._logical_beats = 0.0
        # Unwarped (nominal) beat position for groove/straight transitions
        self._nominal_beats = 0.0
        self._cycle_end_beat = 0.0
        # Logical time measured in seconds from start. Tracked separately from beats so that tempo changes
        # only affect time that has yet to elapse.
        self._logical_seconds = 0.0
        self._shared_max_seconds: List[float] = [0.0]
        self._shared_clocks: List["Clock"] = [self]
        self._is_conductor: bool = True
        self._follows_conductor: bool = True
        self._conductor_clock: "Clock" = self
        self._on_conductor_tempo_change: List[Any] = []
        self._tempo_version: int = 0

        initial_map_start = 0.0
        if tempo_map is not None:
            self._bpm = tempo_map.bpm_at(0.0)
            initial_map_start = getattr(tempo_map, "initial_beat", 0.0)

        self._tempo_history: List[_TempoSegment] = [
            _TempoSegment(
                start_beat=0.0,
                start_seconds=0.0,
                bpm=self._bpm if tempo_map is None else None,
                tempo_map=tempo_map,
                map_start_beat=initial_map_start,
            )
        ]
        self._time_signature: Tuple[int, int] = (4, 4)
        self._beats_per_bar: float = 4.0
        self._bar_origin: float = 0.0
        self._time_signature_history: List[Tuple[float, Tuple[int, int], float]] = [
            (0.0, (4, 4), 4.0)
        ]

    def _record_segment(
        self,
        bpm: Optional[float] = None,
        tempo_map: Optional[Any] = None,
        map_start_beat: float = 0.0,
        restored: bool = False,
        custom: bool = False,
    ) -> None:
        cur_b = self._logical_beats
        cur_s = self._logical_seconds
        last = self._tempo_history[-1]

        if cur_b <= last.start_beat:
            prev_active = (
                last.copy()
                if (restored and not last.restored and last.tempo_map is not None)
                else None
            )
            last.bpm = bpm
            last.tempo_map = tempo_map
            last.map_start_beat = map_start_beat
            last.end_beat = None
            last.end_seconds = None
            last.restored = restored
            last.custom = custom
            last._unadvanced_active_seg = prev_active
        else:
            last.end_beat = cur_b
            last.end_seconds = cur_s
            self._tempo_history.append(
                _TempoSegment(
                    start_beat=cur_b,
                    start_seconds=cur_s,
                    bpm=bpm,
                    tempo_map=tempo_map,
                    map_start_beat=map_start_beat,
                    restored=restored,
                    custom=custom,
                )
            )
        self._tempo_version += 1

    def _active_conductor_segments_unlocked(self) -> List[_TempoSegment]:
        n = len(self._tempo_history)
        if n > 1:
            last = self._tempo_history[-1]
            if last.restored and last.end_beat is None and last.start_beat >= self._logical_beats:
                segs = [s.copy() for s in self._tempo_history[:-1]]
                segs[-1].end_beat = None
                segs[-1].end_seconds = None
                return segs
        elif n == 1:
            last = self._tempo_history[0]
            if (
                last.restored
                and last._unadvanced_active_seg is not None
                and self._logical_beats <= last.start_beat
            ):
                seg = last._unadvanced_active_seg.copy()
                seg.end_beat = None
                seg.end_seconds = None
                return [seg]
        return [s.copy() for s in self._tempo_history]

    def _authoritative_clock_unlocked(self) -> "Clock":
        if not self._follows_conductor:
            return self
        candidates = [
            c
            for c in self._shared_clocks
            if getattr(c, "_follows_conductor", True)
            and not any(getattr(s, "custom", False) for s in getattr(c, "_tempo_history", ()))
        ]
        if not candidates:
            return self._conductor_clock if self._conductor_clock is not None else self

        def _clock_rank(c: "Clock") -> Tuple[int, float, int]:
            last = c._tempo_history[-1] if c._tempo_history else None
            has_tm = (
                1
                if (
                    last is not None
                    and (last.tempo_map is not None or last._unadvanced_active_seg is not None)
                )
                else 0
            )
            return (len(c._tempo_history), c._logical_beats, has_tm)

        return max(candidates, key=_clock_rank, default=self)

    @staticmethod
    def _merge_segments_unlocked(
        cond_segs: List[_TempoSegment],
        custom_segs: List[_TempoSegment],
    ) -> List[_TempoSegment]:
        intervals: List[Tuple[float, float, _TempoSegment]] = []
        for seg in cond_segs:
            b0 = seg.start_beat
            b1 = seg.end_beat if seg.end_beat is not None else math.inf
            if b1 > b0 + 1e-9:
                intervals.append((b0, b1, seg))

        for cseg in custom_segs:
            cb0 = cseg.start_beat
            cb1 = cseg.end_beat if cseg.end_beat is not None else math.inf
            if cb1 <= cb0 + 1e-9:
                continue
            next_intervals: List[Tuple[float, float, _TempoSegment]] = []
            for b0, b1, seg in intervals:
                if b1 <= cb0 + 1e-9 or b0 >= cb1 - 1e-9:
                    next_intervals.append((b0, b1, seg))
                else:
                    if b0 < cb0 - 1e-9:
                        next_intervals.append((b0, cb0, seg))
                    if b1 > cb1 + 1e-9:
                        next_intervals.append((cb1, b1, seg))
            next_intervals.append((cb0, cb1, cseg))
            next_intervals.sort(key=lambda x: x[0])
            intervals = next_intervals

        merged: List[_TempoSegment] = []
        cur_sec = 0.0
        for b0, b1, src_seg in intervals:
            end_b = None if math.isinf(b1) else b1
            sliced = src_seg.slice_beats(b0, end_b, cur_sec)
            merged.append(sliced)
            if sliced.end_seconds is not None:
                cur_sec = sliced.end_seconds
        return merged

    def _segment_at_beat_unlocked(self, beat: float) -> _TempoSegment:
        b = float(beat)
        for seg in self._tempo_history:
            if seg.end_beat is not None and b >= seg.end_beat:
                continue
            return seg
        return self._tempo_history[-1]

    def _propagate_conductor_tempo_unlocked(self) -> None:
        if not self._is_conductor:
            return
        cond_segs = self._active_conductor_segments_unlocked()
        for c in self._shared_clocks:
            if c is self:
                continue
            custom_segs = [
                s
                for s in c._tempo_history
                if s.custom and (s.end_beat is None or s.end_beat > s.start_beat + 1e-9)
            ]
            if not custom_segs:
                c._tempo_history = [s.copy() for s in cond_segs]
            else:
                c._tempo_history = self._merge_segments_unlocked(cond_segs, custom_segs)
            c._tempo_version += 1
            c._logical_seconds = c._beat_to_seconds_unlocked(c._logical_beats)
            active_seg = c._segment_at_beat_unlocked(c._logical_beats)
            c._tempo_map = active_seg.tempo_map
            c._bpm = active_seg.bpm_at_beat(c._logical_beats)
        self._shared_max_seconds[0] = max(
            (clk._logical_seconds for clk in self._shared_clocks),
            default=self._logical_seconds,
        )
        for cb in list(self._on_conductor_tempo_change):
            cb()

    def _activate_restored_unlocked(self) -> None:
        last = self._tempo_history[-1]
        if last.restored:
            last.restored = False
            last._unadvanced_active_seg = None
            self._tempo_version += 1
            if self._is_conductor:
                self._propagate_conductor_tempo_unlocked()

    @property
    def tempo_map(self) -> Optional[Any]:
        with self._lock:
            return self._tempo_map

    def set_tempo_map(
        self,
        tempo_map: Optional[Any],
        map_start_beat: Optional[float] = None,
        *,
        _restored: bool = False,
        _custom: Optional[bool] = None,
    ) -> None:
        """Installs or removes a declarative TempoMap for continuous rubato."""
        with self._lock:
            is_custom = (not self._is_conductor) if _custom is None else bool(_custom)
            if not self._is_conductor and is_custom:
                self._follows_conductor = False
            self._tempo_map = tempo_map
            if tempo_map is None:
                self._record_segment(
                    bpm=self._bpm,
                    tempo_map=None,
                    restored=_restored,
                    custom=is_custom,
                )
            else:
                initial_b = getattr(tempo_map, "initial_beat", 0.0)
                if map_start_beat is None:
                    if initial_b > 0.0:
                        map_start_beat = self._logical_beats
                    else:
                        map_start_beat = 0.0
                self._bpm = tempo_map.bpm_at(map_start_beat)
                self._record_segment(
                    bpm=None,
                    tempo_map=tempo_map,
                    map_start_beat=map_start_beat,
                    restored=_restored,
                    custom=is_custom,
                )
            if self._is_conductor and not _restored:
                self._propagate_conductor_tempo_unlocked()

    @property
    def bpm(self) -> float:
        with self._lock:
            if self._tempo_map is not None:
                last_seg = self._tempo_history[-1]
                map_b = (self._logical_beats - last_seg.start_beat) + last_seg.map_start_beat
                return self._tempo_map.bpm_at(map_b)
            return self._bpm

    @property
    def start_bpm(self) -> float:
        """Returns the tempo (BPM) at beat 0 of the timeline."""
        with self._lock:
            if self._tempo_history:
                return float(self._tempo_history[0].bpm_at_beat(0.0))
            return float(self._bpm)

    def bpm_at_beat(self, beat: float) -> float:
        """Returns the tempo (BPM) at the given beat position."""
        with self._lock:
            best = self._authoritative_clock_unlocked()
            hist = (
                best._active_conductor_segments_unlocked()
                if hasattr(best, "_active_conductor_segments_unlocked")
                else best._tempo_history
            )
            if not hist:
                return float(best._bpm)
            b = float(beat)
            for seg in hist:
                if seg.end_beat is not None and b >= seg.end_beat:
                    continue
                return float(seg.bpm_at_beat(b))
            return float(hist[-1].bpm_at_beat(b))

    @property
    def bpm_range(self) -> Tuple[float, float]:
        """Returns the (min_bpm, max_bpm) span across the timeline's tempo history."""
        with self._lock:
            bpms: List[float] = []
            n_segs = len(self._tempo_history)
            for i, seg in enumerate(self._tempo_history):
                if seg.tempo_map is None:
                    if (
                        n_segs > 1
                        and i == n_segs - 1
                        and seg.restored
                        and seg.end_beat is None
                        and seg.start_beat >= self._logical_beats
                    ):
                        continue
                    bpm = seg.bpm if seg.bpm is not None else 120.0
                    bpms.append(float(bpm))
                else:
                    tm = seg.tempo_map
                    map_start = seg.map_start_beat
                    bpms.append(float(tm.bpm_at(map_start)))
                    if seg.end_beat is not None:
                        map_end = seg.map_start_beat + max(0.0, seg.end_beat - seg.start_beat)
                        if getattr(tm, "curve", "step") == "step":
                            for pt_b, pt_bpm in tm.points:
                                if map_start <= pt_b < map_end:
                                    bpms.append(float(pt_bpm))
                        else:
                            bpms.append(float(tm.bpm_at(map_end)))
                            for pt_b, pt_bpm in tm.points:
                                if map_start <= pt_b <= map_end:
                                    bpms.append(float(pt_bpm))
                    else:
                        for pt_b, pt_bpm in tm.points:
                            if pt_b >= map_start:
                                bpms.append(float(pt_bpm))
            if not bpms:
                val = self.start_bpm
                return (val, val)
            return (min(bpms), max(bpms))

    def set_bpm(
        self,
        bpm: float,
        *,
        _restored: bool = False,
        _custom: Optional[bool] = None,
    ) -> None:
        """Sets the BPM for all time that follows; the position already reached is unchanged."""
        if bpm <= 0:
            raise ValueError(f"BPM must be positive, got {bpm}")
        with self._lock:
            is_custom = (not self._is_conductor) if _custom is None else bool(_custom)
            if not self._is_conductor and is_custom:
                self._follows_conductor = False
            self._bpm = float(bpm)
            self._tempo_map = None
            self._record_segment(
                bpm=float(bpm),
                tempo_map=None,
                restored=_restored,
                custom=is_custom,
            )
            if self._is_conductor and not _restored:
                self._propagate_conductor_tempo_unlocked()

    @property
    def time_signature(self) -> Tuple[int, int]:
        """Returns the current (numerator, denominator) time signature."""
        with self._lock:
            return self._time_signature

    @property
    def start_time_signature(self) -> Tuple[int, int]:
        """Returns the time signature (numerator, denominator) at beat 0 of the timeline."""
        with self._lock:
            if self._time_signature_history:
                return self._time_signature_history[0][1]
            return self._time_signature

    @property
    def beats_per_bar(self) -> float:
        """Returns the number of quarter-note beats per bar for the current time signature."""
        with self._lock:
            return self._beats_per_bar

    @property
    def bar_origin(self) -> float:
        """Returns the beat position where the current time signature began."""
        with self._lock:
            return self._bar_origin

    def set_time_signature(
        self,
        numerator: int,
        denominator: int = 4,
        beats_per_bar: Optional[float] = None,
    ) -> None:
        """Sets the time signature from the current beat position onward."""
        num = int(numerator)
        den = int(denominator)
        if num <= 0 or den <= 0:
            raise ValueError(
                f"Time signature numerator and denominator must be positive, got ({num}, {den})"
            )
        bpb = float(beats_per_bar) if beats_per_bar is not None else float(num) * (4.0 / float(den))
        if bpb <= 0:
            raise ValueError(f"beats_per_bar must be positive, got {bpb}")
        with self._lock:
            self._time_signature = (num, den)
            self._beats_per_bar = bpb
            cur_b = self._logical_beats
            self._bar_origin = cur_b
            replaced = False
            for idx, (b, _, _) in enumerate(self._time_signature_history):
                if abs(b - cur_b) < 1e-6:
                    self._time_signature_history[idx] = (cur_b, (num, den), bpb)
                    replaced = True
                    break
            if not replaced:
                self._time_signature_history.append((cur_b, (num, den), bpb))
                self._time_signature_history.sort(key=lambda x: x[0])

    def _lookup_time_signature_unlocked(self, beat: float) -> Tuple[Tuple[int, int], float]:
        b = float(beat)
        cur_ts = (4, 4)
        cur_bpb = 4.0
        for seg_b, ts, bpb in self._time_signature_history:
            if seg_b <= b + 1e-6:
                cur_ts = ts
                cur_bpb = bpb
            else:
                break
        return cur_ts, cur_bpb

    def _lookup_bar_origin_unlocked(self, beat: float) -> float:
        b = float(beat)
        cur_origin = 0.0
        for seg_b, _, _ in self._time_signature_history:
            if seg_b <= b + 1e-6:
                cur_origin = float(seg_b)
            else:
                break
        return cur_origin

    def time_signature_at_beat(self, beat: float) -> Tuple[int, int]:
        """Returns the (numerator, denominator) time signature active at `beat`."""
        with self._lock:
            return self._lookup_time_signature_unlocked(beat)[0]

    def bars_to_beats(self, n_bars: float) -> float:
        """Converts a bar count from beat 0 into beats across the clock's time signature history."""
        remaining = float(n_bars)
        if remaining <= 0.0:
            return 0.0
        with self._lock:
            hist = list(self._time_signature_history)
            if not hist:
                return remaining * self._beats_per_bar
            cur_beat = 0.0
            for idx, (seg_start, _, bpb) in enumerate(hist):
                bpb_f = float(bpb)
                if idx + 1 < len(hist):
                    next_start = float(hist[idx + 1][0])
                    seg_beats = max(0.0, next_start - max(cur_beat, float(seg_start)))
                    seg_bars = seg_beats / bpb_f if bpb_f > 0.0 else 0.0
                    if remaining <= seg_bars + 1e-9:
                        return cur_beat + remaining * bpb_f
                    remaining -= seg_bars
                    cur_beat = next_start
                else:
                    return cur_beat + remaining * bpb_f
            return cur_beat

    def get_time_signature_changes(self) -> List[Tuple[float, Tuple[int, int]]]:
        """Returns a list of (beat, (numerator, denominator)) events across the timeline."""
        with self._lock:
            changes = sorted(
                [(b, ts) for b, ts, _ in self._time_signature_history],
                key=lambda x: x[0],
            )
            deduped: List[Tuple[float, Tuple[int, int]]] = []
            for b, ts in changes:
                if deduped and abs(deduped[-1][0] - b) < 1e-6:
                    deduped[-1] = (b, ts)
                elif deduped and deduped[-1][1] == ts:
                    continue
                else:
                    deduped.append((b, ts))
            if not deduped or deduped[0][0] > 1e-6:
                first_ts = deduped[0][1] if deduped else (4, 4)
                deduped.insert(0, (0.0, first_ts))
            return deduped

    def _beat_to_seconds_unlocked(self, beat: float) -> float:
        b = float(beat)
        if b <= 0.0:
            return 0.0
        n_segs = len(self._tempo_history)
        for i, seg in enumerate(self._tempo_history):
            if seg.end_beat is not None and b >= seg.end_beat:
                continue
            if (
                n_segs > 1
                and i == n_segs - 1
                and seg.restored
                and seg.end_beat is None
                and seg.start_beat >= self._logical_beats
            ):
                return self._tempo_history[-2].beat_to_seconds(b)
            if seg.restored and seg._unadvanced_active_seg is not None and b > seg.start_beat:
                return seg._unadvanced_active_seg.beat_to_seconds(b)
            return seg.beat_to_seconds(b)
        last_seg = self._tempo_history[-1]
        if (
            n_segs > 1
            and last_seg.restored
            and last_seg.end_beat is None
            and last_seg.start_beat >= self._logical_beats
        ):
            return self._tempo_history[-2].beat_to_seconds(b)
        if last_seg.restored and last_seg._unadvanced_active_seg is not None and b > last_seg.start_beat:
            return last_seg._unadvanced_active_seg.beat_to_seconds(b)
        return last_seg.beat_to_seconds(b)

    def resolve_beat_to_seconds(self, beat: float) -> float:
        """Converts an absolute beat position into seconds across this clock and any forked threads."""
        b = float(beat)
        if b <= 0.0:
            return 0.0
        with self._lock:
            best = self._authoritative_clock_unlocked()
            return best._beat_to_seconds_unlocked(b)

    def _seconds_to_beat_unlocked(self, seconds: float) -> float:
        s = float(seconds)
        if s <= 0.0:
            return 0.0
        n_segs = len(self._tempo_history)
        for i, seg in enumerate(self._tempo_history):
            if seg.end_seconds is not None and s >= seg.end_seconds:
                continue
            if (
                n_segs > 1
                and i == n_segs - 1
                and seg.restored
                and seg.end_beat is None
                and seg.start_beat >= self._logical_beats
            ):
                return self._tempo_history[-2].seconds_to_beat(s)
            if seg.restored and seg._unadvanced_active_seg is not None and s > seg.start_seconds:
                return seg._unadvanced_active_seg.seconds_to_beat(s)
            return seg.seconds_to_beat(s)
        last_seg = self._tempo_history[-1]
        if (
            n_segs > 1
            and last_seg.restored
            and last_seg.end_beat is None
            and last_seg.start_beat >= self._logical_beats
        ):
            return self._tempo_history[-2].seconds_to_beat(s)
        if last_seg.restored and last_seg._unadvanced_active_seg is not None and s > last_seg.start_seconds:
            return last_seg._unadvanced_active_seg.seconds_to_beat(s)
        return last_seg.seconds_to_beat(s)

    def resolve_seconds_to_beat(self, seconds: float) -> float:
        """Converts an absolute timestamp in physical seconds into an absolute beat across this clock and any forked threads."""
        s = float(seconds)
        if s <= 0.0:
            return 0.0
        with self._lock:
            best = self._authoritative_clock_unlocked()
            return best._seconds_to_beat_unlocked(s)

    def beat_to_seconds(self, beat: float) -> float:
        """Converts an absolute beat position on the track timeline into absolute physical seconds."""
        with self._lock:
            return self._beat_to_seconds_unlocked(beat)

    def seconds_to_beat(self, seconds: float) -> float:
        """Converts an absolute timestamp in physical seconds into an absolute musical beat."""
        with self._lock:
            return self._seconds_to_beat_unlocked(seconds)

    def duration_to_seconds(self, beats: float, from_beat: Optional[float] = None) -> float:
        """Computes the exact duration in seconds for a span of beats."""
        with self._lock:
            if from_beat is None and beats > 0:
                self._activate_restored_unlocked()
            start_b = self._logical_beats if from_beat is None else float(from_beat)
            end_b = start_b + float(beats)
            return self._beat_to_seconds_unlocked(end_b) - self._beat_to_seconds_unlocked(start_b)

    def beats_to_seconds(self, beats: float) -> float:
        """Converts beat count to seconds starting at the current logical position."""
        return self.duration_to_seconds(beats)

    def seconds_to_beats(self, seconds: float) -> float:
        """Converts seconds duration to beat count from the current logical position."""
        with self._lock:
            if seconds > 0:
                self._activate_restored_unlocked()
            start_sec = self._logical_seconds
            end_sec = start_sec + float(seconds)
            return self._seconds_to_beat_unlocked(end_sec) - self._logical_beats

    def envelope_to_seconds(
        self,
        attack: float,
        decay: float,
        sustain: float,
        release: float,
        from_beat: Optional[float] = None,
    ) -> Tuple[float, float, float, float]:
        """Computes physical seconds for ADSR envelope stages chained across the timeline."""
        with self._lock:
            if from_beat is None:
                self._activate_restored_unlocked()
            b0 = self._logical_beats if from_beat is None else float(from_beat)
            b_att = b0 + max(0.0, float(attack))
            b_dec = b_att + max(0.0, float(decay))
            b_sus = b_dec + max(0.0, float(sustain))
            b_rel = b_sus + max(0.0, float(release))

            t0 = self._beat_to_seconds_unlocked(b0)
            t_att = self._beat_to_seconds_unlocked(b_att)
            t_dec = self._beat_to_seconds_unlocked(b_dec)
            t_sus = self._beat_to_seconds_unlocked(b_sus)
            t_rel = self._beat_to_seconds_unlocked(b_rel)

            return (
                max(0.0, t_att - t0),
                max(0.0, t_dec - t_att),
                max(0.0, t_sus - t_dec),
                max(0.0, t_rel - t_sus),
            )

    def get_tempo_changes(self) -> List[Tuple[float, float]]:
        """Returns a list of (beat, bpm) events across the full tempo history."""
        with self._lock:
            changes: List[Tuple[float, float]] = []
            for seg in self._tempo_history:
                if seg.tempo_map is None:
                    bpm = seg.bpm if seg.bpm is not None else 120.0
                    changes.append((seg.start_beat, bpm))
                else:
                    tm = seg.tempo_map
                    if getattr(tm, "curve", "step") == "step":
                        for pt_b, pt_bpm in tm.points:
                            track_b = seg.start_beat + (pt_b - seg.map_start_beat)
                            if track_b >= seg.start_beat:
                                if seg.end_beat is None or track_b < seg.end_beat:
                                    changes.append((track_b, pt_bpm))
                    else:
                        seg_end = seg.end_beat if seg.end_beat is not None else self._logical_beats
                        if seg_end <= seg.start_beat and tm.points:
                            max_pt = max(p[0] for p in tm.points)
                            seg_end = seg.start_beat + max_pt
                        curr_b = seg.start_beat
                        while curr_b <= seg_end + 1e-6:
                            map_b = seg.map_start_beat + (curr_b - seg.start_beat)
                            changes.append((curr_b, tm.bpm_at(map_b)))
                            curr_b += 0.25
            changes.sort(key=lambda x: x[0])
            deduped: List[Tuple[float, float]] = []
            for pt in changes:
                if deduped and abs(deduped[-1][0] - pt[0]) < 1e-6:
                    deduped[-1] = pt
                elif deduped and abs(deduped[-1][1] - pt[1]) < 1e-3:
                    continue
                else:
                    deduped.append(pt)
            if not deduped or deduped[0][0] > 1e-6:
                first_bpm = deduped[0][1] if deduped else 120.0
                deduped.insert(0, (0.0, first_bpm))
            return deduped

    @property
    def logical_beats(self) -> float:
        """Returns the current logical position in beats."""
        with self._lock:
            return self._logical_beats

    @property
    def logical_seconds(self) -> float:
        """Returns the current logical position in seconds."""
        with self._lock:
            return self._logical_seconds

    @property
    def timeline_seconds(self) -> float:
        """Returns the furthest logical position in seconds reached by this clock or any of its forks."""
        with self._lock:
            return max(self._logical_seconds, self._shared_max_seconds[0])

    @property
    def _accumulated_seconds(self) -> float:
        """Compatibility alias for _logical_seconds."""
        with self._lock:
            return self._logical_seconds

    @_accumulated_seconds.setter
    def _accumulated_seconds(self, value: float) -> None:
        with self._lock:
            self._logical_seconds = float(value)
            if self._logical_seconds > self._shared_max_seconds[0]:
                self._shared_max_seconds[0] = self._logical_seconds

    def advance_beats(
        self, beats: float, *, nominal_beats: Optional[float] = None
    ) -> float:
        """Advances the logical clock by a given number of beats.

        Returns the number of seconds advanced.
        """
        if beats < 0:
            raise ValueError(f"Cannot sleep a negative number of beats ({beats})")
        with self._lock:
            if beats > 0:
                self._activate_restored_unlocked()
            start_b = self._logical_beats
            end_b = start_b + float(beats)
            start_sec = self._logical_seconds
            end_sec = self._beat_to_seconds_unlocked(end_b)
            secs = end_sec - start_sec
            self._logical_beats = end_b
            self._logical_seconds = end_sec
            if nominal_beats is not None:
                self._nominal_beats += float(nominal_beats)
            else:
                self._nominal_beats = end_b
                self._cycle_end_beat = 0.0
            if end_sec > self._shared_max_seconds[0]:
                self._shared_max_seconds[0] = end_sec
            if self._tempo_map is not None:
                last_seg = self._tempo_history[-1]
                map_b = (end_b - last_seg.start_beat) + last_seg.map_start_beat
                self._bpm = self._tempo_map.bpm_at(map_b)
            return secs

    def sync_to(self, target_seconds: float, bpm: Optional[float] = None) -> None:
        """Sets the logical clock position to a specific timestamp in seconds.

        An optional `bpm` (e.g. from a cue event) is adopted first, so it applies to the
        beat position computed here.
        """
        with self._lock:
            self._activate_restored_unlocked()
            if bpm is not None and bpm > 0:
                if not self._is_conductor:
                    self._follows_conductor = False
                self._bpm = float(bpm)
                if self._logical_seconds == 0.0 and len(self._tempo_history) == 1:
                    self._tempo_history[0].bpm = self._bpm
                    self._tempo_version += 1
                else:
                    self._record_segment(bpm=self._bpm, custom=(not self._is_conductor))
            self._logical_seconds = float(target_seconds)
            if self._logical_seconds > self._shared_max_seconds[0]:
                self._shared_max_seconds[0] = self._logical_seconds
            self._logical_beats = self._seconds_to_beat_unlocked(self._logical_seconds)
            self._nominal_beats = self._logical_beats
            self._cycle_end_beat = 0.0
            if self._tempo_map is not None:
                last_seg = self._tempo_history[-1]
                map_b = (self._logical_beats - last_seg.start_beat) + last_seg.map_start_beat
                self._bpm = self._tempo_map.bpm_at(map_b)
            self._time_signature, self._beats_per_bar = self._lookup_time_signature_unlocked(
                self._logical_beats
            )
            self._bar_origin = self._lookup_bar_origin_unlocked(self._logical_beats)

    def sync_to_beats(self, target_beats: float) -> None:
        """Sets the logical clock position to a specific beat count."""
        with self._lock:
            self._activate_restored_unlocked()
            self._logical_beats = float(target_beats)
            self._nominal_beats = self._logical_beats
            self._cycle_end_beat = 0.0
            self._logical_seconds = self._beat_to_seconds_unlocked(self._logical_beats)
            if self._logical_seconds > self._shared_max_seconds[0]:
                self._shared_max_seconds[0] = self._logical_seconds
            if self._tempo_map is not None:
                last_seg = self._tempo_history[-1]
                map_b = (self._logical_beats - last_seg.start_beat) + last_seg.map_start_beat
                self._bpm = self._tempo_map.bpm_at(map_b)
            self._time_signature, self._beats_per_bar = self._lookup_time_signature_unlocked(
                self._logical_beats
            )
            self._bar_origin = self._lookup_bar_origin_unlocked(self._logical_beats)

    def fork(self) -> "Clock":
        """Independent copy at the same position and tempo (for `in_thread`)."""
        with self._lock:
            twin = Clock(self._bpm, tempo_map=self._tempo_map)
            twin._lock = self._lock
            twin._is_conductor = False
            twin._follows_conductor = self._follows_conductor
            twin._conductor_clock = self._conductor_clock
            twin._on_conductor_tempo_change = self._on_conductor_tempo_change
            twin._logical_beats = self._logical_beats
            twin._nominal_beats = self._nominal_beats
            twin._cycle_end_beat = self._cycle_end_beat
            twin._logical_seconds = self._logical_seconds
            twin._shared_max_seconds = self._shared_max_seconds
            twin._shared_clocks = self._shared_clocks
            self._shared_clocks.append(twin)
            twin._tempo_history = [s.copy() for s in self._tempo_history]
            twin._tempo_version = self._tempo_version
            twin._time_signature = self._time_signature
            twin._beats_per_bar = self._beats_per_bar
            twin._bar_origin = self._bar_origin
            twin._time_signature_history = self._time_signature_history
            return twin

    def reset(self) -> None:
        """Resets the clock back to beat 0."""
        with self._lock:
            self._logical_beats = 0.0
            self._nominal_beats = 0.0
            self._cycle_end_beat = 0.0
            self._logical_seconds = 0.0
            self._shared_max_seconds[0] = 0.0
            self._shared_clocks.clear()
            self._shared_clocks.append(self)
            self._is_conductor = True
            self._follows_conductor = True
            self._conductor_clock = self
            self._tempo_map = None
            self._tempo_history = [_TempoSegment(0.0, 0.0, bpm=self._bpm)]
            self._tempo_version = 0
            self._time_signature = (4, 4)
            self._beats_per_bar = 4.0
            self._bar_origin = 0.0
            self._time_signature_history.clear()
            self._time_signature_history.append((0.0, (4, 4), 4.0))

