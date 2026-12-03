"""Rings and rhythm helpers, mirroring Sonic Pi's `ring` and `spread`."""

from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Union

from monochord.dsl.context import get_timeline_context


class _RingToken:
    """Identity-hashed, weakref-able token giving each Ring instance its own tick counters."""

    __slots__ = ("__weakref__",)


class Ring(Sequence):
    """Immutable sequence whose integer indexes wrap around, so indexing never overflows.

    Example:
        >>> notes = ring("C4", "E4", "G4")
        >>> notes[4]  # wraps to index 1
        'E4'
    """

    def __init__(self, items: Iterable[Any] = ()):
        self._items = tuple(items)
        self._token = _RingToken()

    def __getitem__(self, index: Union[int, slice]):
        if isinstance(index, slice):
            return Ring(self._items[index])
        if not self._items:
            raise IndexError("index into an empty ring")
        return self._items[index % len(self._items)]

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._items)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Ring):
            return self._items == other._items
        if isinstance(other, (list, tuple)):
            return self._items == tuple(other)
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self._items)

    def __repr__(self) -> str:
        return f"ring({', '.join(map(repr, self._items))})"

    def reverse(self) -> "Ring":
        """The ring in reverse order."""
        return Ring(reversed(self._items))

    def take(self, n: int) -> "Ring":
        """The first n items."""
        return Ring(self._items[:n])

    def drop(self, n: int) -> "Ring":
        """Everything after the first n items."""
        return Ring(self._items[n:])

    def rotate(self, n: int = 1) -> "Ring":
        """Moves the start n places to the right (negative n for left)."""
        if not self._items:
            return self
        n %= len(self._items)
        return Ring(self._items[-n:] + self._items[:-n])

    def reflect(self) -> "Ring":
        """The ring followed by itself reversed without duplicating the turnaround element."""
        if len(self._items) <= 1:
            return self
        return Ring(self._items + self._items[-2::-1])

    def mirror(self) -> "Ring":
        """The ring followed by itself reversed."""
        return Ring(self._items + self._items[::-1])

    def stretch(self, n: int) -> "Ring":
        """Repeats each item n times in place."""
        return Ring(x for x in self._items for _ in range(n))

    def repeat(self, n: int) -> "Ring":
        """Repeats the whole ring n times."""
        return Ring(self._items * n)

    def _tick_map(self, create: bool = False) -> Optional[Dict[str, int]]:
        ring_ticks = get_timeline_context().ring_ticks
        ticks = ring_ticks.get(self._token)
        if ticks is None and create:
            ticks = {}
            ring_ticks[self._token] = ticks
        return ticks

    def tick(self, key: str = "default", step: int = 1) -> Any:
        """Advances the thread-local ring counter for `key` by `step` (starting at 0) and returns the current item."""
        ticks = self._tick_map(create=True)
        assert ticks is not None
        if key not in ticks:
            idx = 0
        else:
            idx = ticks[key] + int(step)
        ticks[key] = idx
        return self[idx]

    def look(self, key: str = "default") -> Any:
        """Returns the current item for `key` without advancing the thread-local ring counter."""
        ticks = self._tick_map(create=False)
        idx = ticks.get(key, 0) if ticks is not None else 0
        return self[idx]


def ring(*items: Any) -> Ring:
    """Builds a wrapping `Ring`; a single list or tuple argument is unpacked."""
    if len(items) == 1 and isinstance(items[0], (list, tuple, Ring)):
        items = tuple(items[0])
    return Ring(items)


def spread(hits: int, steps: int) -> Ring:
    """Euclidean rhythm: `hits` booleans spread as evenly as possible over `steps`.

    Example:
        >>> spread(3, 8)
        ring(True, False, False, True, False, False, True, False)
    """
    if steps < 0 or not 0 <= hits <= steps:
        raise ValueError(f"spread needs 0 <= hits <= steps, got hits={hits}, steps={steps}")
    # Bjorklund's algorithm: repeatedly pair up the larger group with the smaller
    head: List[List[bool]] = [[True]] * hits
    tail: List[List[bool]] = [[False]] * (steps - hits)
    while head and len(tail) > 1:
        m = min(len(head), len(tail))
        head, tail = ([head[i] + tail[i] for i in range(m)],
                      head[m:] if len(head) > m else tail[m:])
    return Ring(x for group in head + tail for x in group)
