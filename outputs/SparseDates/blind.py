"""Sealed three-dimensional point oracle. Sampler inputs are b, L and H."""

import math
from typing import Callable, NamedTuple

import numpy as np


class _Case(NamedTuple):
    name: str
    b: Callable[[np.ndarray], np.ndarray]
    L: float
    H: float


def _field(x):
    a, b, c = float(x[0]), float(x[1]), float(x[2])
    s = max(abs(a), abs(b), abs(c))
    if s == 0.0:
        return np.zeros(3)
    # Normalize before computing the radius to avoid overflow.
    a, b, c = a/s, b/s, c/s
    q = math.sqrt(a*a + b*b + c*c)
    u, v, w = a/q, b/q, c/q
    if s < 0.25:
        h = 4.0 * s * q
        speed = math.sqrt(h / math.hypot(1.0, h))
    else:
        speed = 1.0 / math.sqrt(math.hypot(1.0, 0.25 / s / q))
    return np.array((
        speed * (0.75*u*v - 0.875*w*w),
        speed * (-v*w - 0.75*u*u),
        speed * (0.875*u*w + v*v),
    ))


def cases():
    return (_Case("heldout_3d", _field, 1.0, 4.0),)
