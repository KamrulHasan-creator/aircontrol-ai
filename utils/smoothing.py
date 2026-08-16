"""
utils/smoothing.py
===================
Lightweight smoothing primitives. No numpy required for the 1D/2D case,
keeping the hot path (called every frame) cheap.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional, Tuple


class ExponentialSmoother2D:
    """
    Exponential moving average for a 2D point (e.g. cursor position).

    smooth = previous * alpha + current * (1 - alpha)

    A higher `alpha` means more smoothing (slower, steadier) and more lag.
    A lower `alpha` means less smoothing (snappier) but more jitter.
    """

    def __init__(self, alpha: float = 0.35):
        self.alpha = alpha
        self._value: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self._value = None

    def update(self, x: float, y: float) -> Tuple[float, float]:
        if self._value is None:
            self._value = (x, y)
            return self._value
        prev_x, prev_y = self._value
        new_x = prev_x * self.alpha + x * (1 - self.alpha)
        new_y = prev_y * self.alpha + y * (1 - self.alpha)
        self._value = (new_x, new_y)
        return self._value

    @property
    def value(self) -> Optional[Tuple[float, float]]:
        return self._value


class RollingHistory:
    """Fixed-length history buffer, used for temporal gesture stabilization
    and short-term movement-direction analysis."""

    def __init__(self, maxlen: int = 10):
        self._buf: Deque = deque(maxlen=maxlen)

    def push(self, item) -> None:
        self._buf.append(item)

    def clear(self) -> None:
        self._buf.clear()

    def is_full(self) -> bool:
        return len(self._buf) == self._buf.maxlen

    def all_equal(self) -> bool:
        """True if the buffer is full and every item is identical."""
        if not self._buf:
            return False
        first = self._buf[0]
        return all(item == first for item in self._buf)

    def majority(self):
        """Return the most common item in the buffer, or None if empty."""
        if not self._buf:
            return None
        counts = {}
        for item in self._buf:
            counts[item] = counts.get(item, 0) + 1
        return max(counts.items(), key=lambda kv: kv[1])[0]

    def __len__(self) -> int:
        return len(self._buf)

    def __iter__(self):
        return iter(self._buf)
