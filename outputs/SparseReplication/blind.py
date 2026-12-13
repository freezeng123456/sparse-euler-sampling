"""Precommitted blind replication fields. Dates are integer ticks of size 1/2048."""

from math import copysign, cos, hypot, sin, sqrt


schedules = [
    (43, 197, 504, 541, 1062, 1587, 2048),
    (1, 2, 5, 6, 10, 17, 29, 42, 69, 116, 971, 2048),
    tuple(8*j + ((73*j % 251) % 7) - 3 for j in range(1, 256)) + (2048,),
]


class Model:
    def __init__(self, name, L, H, dates, b):
        self.name = name
        self.L = L
        self.H = H
        self.dates = dates
        self.b = b


_root3 = sqrt(3.0)


def _revolve(x):
    a, b, c = map(float, x)
    v = 1.125 / _root3
    w = 3.25 / 3.0
    return (
        v * sin(w*(a + 2*b + 2*c) + 0.375),
        v * sin(w*(2*a + b - 2*c) - 1.125),
        v * sin(w*(-2*a + 2*b - c) + 0.625),
    )


def _cusp(t):
    z = sin(t)
    return copysign(sqrt(abs(z)), z)


def _creases(x):
    a, b, c = map(float, x)
    v = 1.375 / _root3
    w = 2.5 / 7.0
    return (
        v * _cusp(w*(-6*a + 2*b - 3*c)),
        v * _cusp(w*(-3*a - 6*b + 2*c) + 0.25),
        v * _cusp(w*(2*a - 3*b - 6*c) - 0.875),
    )


def _orbit(x):
    a, b, c = map(float, x)
    r = hypot(0.5625, a, b, c)
    a, b, c = a/r, b/r, c/r
    return (1.5*b*c, -3*a*c, 1.5*a*b)


def _shear(x):
    return (0.0, 0.0, 1.75 * cos(6.0*float(x[0])) * sin(6.0*float(x[1])))


models = [
    Model("revolve", 1.125, 1.89, schedules[0], _revolve),
    Model("creases", 1.375, 2.34, schedules[1], _creases),
    Model("orbit", 1.5, 2.0, schedules[0], _orbit),
    Model("shear", 1.75, 5.25, schedules[2], _shear),
]
