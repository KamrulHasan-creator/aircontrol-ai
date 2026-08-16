"""
utils/geometry.py
==================
Small, dependency-free geometry helpers used throughout gesture detection
and mouse mapping. All landmark points are expected as (x, y, z) tuples
in MediaPipe's normalized [0, 1] image coordinate space.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

Point = Tuple[float, float, float]


def calculate_distance(a: Point, b: Point, use_z: bool = False) -> float:
    """Euclidean distance between two normalized landmark points."""
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    if use_z:
        dz = a[2] - b[2]
        return math.sqrt(dx * dx + dy * dy + dz * dz)
    return math.sqrt(dx * dx + dy * dy)


def calculate_angle(a: Point, b: Point, c: Point) -> float:
    """
    Angle (in degrees) at vertex `b` formed by points a-b-c.
    Useful for finger-bend analysis (e.g. PIP joint angle).
    """
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    mag1 = math.hypot(*v1)
    mag2 = math.hypot(*v2)
    if mag1 * mag2 == 0:
        return 0.0
    cos_angle = max(-1.0, min(1.0, dot / (mag1 * mag2)))
    return math.degrees(math.acos(cos_angle))


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def map_range(value: float, in_min: float, in_max: float, out_min: float, out_max: float) -> float:
    """Linearly map `value` from [in_min, in_max] to [out_min, out_max], clamped."""
    if in_max - in_min == 0:
        return out_min
    ratio = (value - in_min) / (in_max - in_min)
    ratio = clamp(ratio, 0.0, 1.0)
    return out_min + ratio * (out_max - out_min)


def centroid(points: Sequence[Point]) -> Point:
    """Average position of a set of landmark points."""
    n = len(points)
    if n == 0:
        return (0.0, 0.0, 0.0)
    sx = sum(p[0] for p in points) / n
    sy = sum(p[1] for p in points) / n
    sz = sum(p[2] for p in points) / n
    return (sx, sy, sz)


def bounding_box_area(points: Sequence[Point]) -> float:
    """Normalized bounding-box area of a set of points (used to pick the
    largest/closest hand when multiple hands are detected)."""
    if not points:
        return 0.0
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))
