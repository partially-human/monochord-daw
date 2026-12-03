"""Monochord production compatibility module (deprecated).

`bus` is exported directly by `monochord` (`from monochord import *` or
`from monochord import bus`). `monochord.production` is kept for backwards
compatibility and will be removed in a future release.
"""

from monochord.dsl.api import bus

__all__ = [
    "bus",
]

