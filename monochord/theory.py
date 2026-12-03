"""Monochord music theory, serialism, and scale transformation helpers.

Provides dodecaphonic 12-tone serial matrices, Indian ragas, Arabic maqamat,
microtonal scale registration, and tuplet utilities.
"""

from monochord.core.notes import (
    ToneRow,
    degree_shift,
    scale_degree,
    register_scale,
)
from monochord.dsl.api import (
    tuplet,
    play_tuplet,
)

__all__ = [
    "ToneRow",
    "scale_degree",
    "degree_shift",
    "register_scale",
    "tuplet",
    "play_tuplet",
]

