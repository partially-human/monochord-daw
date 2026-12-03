"""ADSR (Attack, Decay, Sustain, Release) envelope generation.

Follows Sonic Pi's stage model: the note ramps up over `attack`, falls to
`sustain_level` over `decay`, holds for `sustain` seconds, then releases to
silence over `release`. The release always starts from the sustain level, so
the envelope is continuous at every stage boundary.
"""

from typing import List, Optional

import numpy as np

# Shortest attack/release micro-taper, to avoid clicks from instantaneous level changes.
MIN_TAPER_SECONDS = 0.003  # 3 ms anti-click taper
MIN_FADE_SECONDS = MIN_TAPER_SECONDS


class Envelope:
    """ADSR envelope that can be rendered in arbitrary sequential or random-access blocks."""

    def __init__(
        self,
        sample_rate: int = 44100,
        attack: float = 0.0,
        decay: float = 0.0,
        sustain: float = 0.0,
        release: float = 1.0,
        sustain_level: float = 1.0,
        *,
        attack_frames: Optional[int] = None,
        decay_frames: Optional[int] = None,
        sustain_frames: Optional[int] = None,
        release_frames: Optional[int] = None,
    ):
        min_fade = max(1, int(MIN_FADE_SECONDS * sample_rate))
        self.att = max(1, attack_frames) if attack_frames is not None else max(min_fade, int(attack * sample_rate))
        self.dec = max(0, decay_frames) if decay_frames is not None else max(0, int(decay * sample_rate))
        self.sus = max(0, sustain_frames) if sustain_frames is not None else max(0, int(sustain * sample_rate))
        self.rel = max(1, release_frames) if release_frames is not None else max(min_fade, int(release * sample_rate))
        self.level = max(0.0, min(1.0, float(sustain_level)))
        self.note_off = self.att + self.dec + self.sus
        self.total = self.note_off + self.rel

    def render(self, start: int, count: int) -> List[float]:
        """Returns envelope values for samples [start, start + count)."""
        return self.render_array(start, count).tolist()

    def render_array(self, start: int, count: int):
        """Like `render`, but vectorized with numpy and returning an ndarray."""
        stop = start + count
        out = np.zeros(max(0, count))

        def span(lo: int, hi: int):
            lo, hi = max(lo, start), min(hi, stop)
            return (lo, hi, np.arange(lo, hi)) if lo < hi else None

        seg = span(0, self.att)
        if seg:
            out[seg[0] - start:seg[1] - start] = seg[2] * (1.0 / self.att)
        seg = span(self.att, self.att + self.dec)
        if seg:
            ramp = (seg[2] - self.att) * (1.0 / self.dec)
            out[seg[0] - start:seg[1] - start] = 1.0 - (1.0 - self.level) * ramp
        seg = span(self.att + self.dec, self.note_off)
        if seg:
            out[seg[0] - start:seg[1] - start] = self.level
        seg = span(self.note_off, self.total)
        if seg:
            fade = 1.0 - (seg[2] - self.note_off) * (1.0 / self.rel)
            out[seg[0] - start:seg[1] - start] = self.level * fade ** 2
        return out


def generate_adsr(
    total_samples: int,
    sample_rate: int = 44100,
    attack: float = 0.01,
    decay: float = 0.05,
    sustain_level: float = 0.7,
    release: float = 0.2,
) -> List[float]:
    """Generates an ADSR envelope of exactly total_samples values from 0.0 to 1.0.

    The sustain stage fills whatever time is left after attack, decay and release.
    If those three do not fit, they are scaled down proportionally.
    """
    if total_samples <= 0:
        return []

    total_secs = total_samples / float(sample_rate)
    fixed = attack + decay + release
    if fixed > total_secs:
        scale = total_secs / fixed
        attack, decay, release = attack * scale, decay * scale, release * scale
        sustain = 0.0
    else:
        sustain = total_secs - fixed

    env = Envelope(sample_rate, attack, decay, sustain, release, sustain_level)
    return env.render(0, total_samples)
