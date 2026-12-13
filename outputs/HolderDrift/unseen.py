"""Two fixed shear oracles. Only b, L, H are sampler inputs."""

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np


@dataclass(frozen=True, eq=False)
class _Case:
    name: str
    L: float
    H: float
    drivers: np.ndarray
    axis: np.ndarray
    _speed: Callable[[float, float], float]

    def b(self, x):
        u, v = self.drivers @ x
        return self.axis * self._speed(float(u), float(v))


def _cusp(t):
    return math.copysign(math.sqrt(min(abs(t), 1.0)), t)


def _first(u, v):
    a = math.hypot(u - 0.48, v + 0.25)
    b = math.hypot(u + 0.68, v - 0.42)
    return 0.40 + 0.92 * _cusp((a - 0.75) / 0.34) - 0.61 * _cusp((b - 0.68) / 0.42)


_WAVES = tuple(
    (2.0 ** -j, 1.5 * 4**j * math.cos(theta), 1.5 * 4**j * math.sin(theta), phase)
    for j, (theta, phase) in enumerate((
        (0.38, 0.58), (2.14, -1.27), (1.11, 2.35),
        (2.73, 0.17), (1.63, -0.82), (0.12, 1.61),
        (2.92, -1.38), (0.85, -2.63), (1.86, 2.04),
    ))
)


def _second(u, v):
    radius = math.hypot(u - 0.20, v + 0.35)
    envelope = math.exp(-radius * radius / 12.5)
    if envelope == 0:
        return 0.46
    total = 0.0
    for amp, p, q, phase in _WAVES:
        total += amp * math.sin(p*u + q*v + phase)
    return 0.46 + 0.56 * envelope * total


def _case(name, L, H, rows, scale, speed):
    frame = np.array(rows, dtype=float) / scale
    frame.setflags(write=False)
    return _Case(name, L, H, frame[:2], frame[2], speed)


def cases():
    return [
        _case("heldout_1", 1.931, 3.57,
              ((6, -12, 44), (28, 36, 6), (-36, 26, 12)), 46, _first),
        _case("heldout_2", 1.58, 3.47,
              ((28, -68, 26), (44, 38, 52), (-58, -4, 52)), 78, _second),
    ]
