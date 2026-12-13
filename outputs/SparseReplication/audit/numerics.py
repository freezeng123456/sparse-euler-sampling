"""Adversarial fixtures for the replication. No parameter fitting or timed runs.

Run from workspace root with work/venv/bin/python work/replication/review/numerics.py.
Tests compare frozen inputs against the original formula and current implementation.
These are injected values, not seed frequencies. No long tail walk is simulated.
"""
from decimal import Decimal as D, localcontext
from fractions import Fraction
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clean"))
import rebuilt as code

DEN = 1 << 53
TOP = (DEN - 1) / DEN
ZERO = (0., 0., 0.)
UNIT = (1., 0., 0.)


def sample(k, b=lambda x: UNIT, M=2.):
    obj = code.setup(b, M, 0., k * 2048 if k else None, [2048])
    obj._start(42)
    return obj


class Tape:
    def __init__(self, u=TOP):
        self.u = u

    def uniform(self):
        return self.u

    def normal(self, n):
        if n == 4:
            return np.array([math.nextafter(1., 0.), 0., 1., 1.])
        return np.ones(n)


def gaps():
    # Last cell. An erroneous one-step shift changes a deterministic query at x
    # to a random interior one.
    u = 141854522913006 / DEN
    j = math.ceil(32 * (1 - Fraction(u))**2)
    jf = math.ceil(32 * (1. - u)**2)
    assert (j, jf) == (32, 31)
    points = []
    s = sample(32, lambda x: points.append(tuple(x)) or UNIT)
    s._rng = Tape(u)
    s._signed(UNIT, ZERO, 1, 5., None)
    print("Euler k=32 exact j, original j, current query at origin:", j, jf,
          points == [ZERO])

    # A sum of exact squared binary64 normals just below 3 rounds up to 3.
    # Both ceils err in the same direction, turning an invalid cell into a valid one.
    normals = Tape().normal(4)
    exact = [Fraction(float(y))**2 for y in normals]
    js = [math.ceil(3 * x / sum(exact)) for x in exact[2:]]
    jf = np.ceil(3 * (normals[2:]**2 / np.sum(normals**2))).astype(int).tolist()
    assert js == [2, 2] and jf == [1, 1]
    s = sample(3)
    s._rng = Tape()
    s._signed(UNIT, ZERO, 2, 5., None)
    print("Euler k=3 exact gaps, original gaps, current rejected illegal cell:",
          js, jf, s.last['illegal'] == 1 and s.last['calls'] == 0)

    for k in (1 << 53, 1 << 64, 10**155):
        try:
            s = sample(k)
            print("large k", k.bit_length(), "bits", s.residual(42, UNIT, 2))
        except (ArithmeticError, TypeError, ValueError) as exc:
            print("large k", k.bit_length(), "bits", type(exc).__name__, str(exc))


def first_order(q, v, u):
    # High precision inversion using the supplied binary64 q,v exactly.
    with localcontext() as ctx:
        ctx.prec = 100
        q, v, u = D(q), D(v), D(u)
        target = u * ((1 + v) * q.exp() - 1)
        coeff = D(1)
        for l in range(512):
            target -= v * coeff
            if target < 0:
                return 2*l+1
            coeff *= q / (l+1)
            target -= coeff
            if target < 0:
                return 2*l+2
    raise ArithmeticError("test range insufficient")


def old_order(q, v, u):
    target = u * (v + (1+v)*math.expm1(q))
    coeff = 1.
    for l in range(512):
        target -= v * coeff
        if target < 0:
            return 2*l+1
        coeff *= q / (l+1)
        if not coeff:
            return "exhausted"
        target -= coeff
        if target < 0:
            return 2*l+2
    raise ArithmeticError("test range insufficient")


def order_probes():
    for k, r in [(32, 5.11), (None, 5.69), (32, 7.69), (None, 7.04),
                 (32, .4), (None, 1.3), (32, 1.), (None, 1.), (32, 0.), (None, 0.)]:
        s = sample(k)
        s._rng = Tape()
        tau = 4. + r*r
        q, v = s.alpha * tau, 2 * s.u * math.sqrt(tau)
        try:
            got = s._order(tau)
        except ArithmeticError as exc:
            got = str(exc)
        print("order k, r, reference, original, current:", k, r,
              first_order(q, v, TOP), old_order(q, v, TOP), got)


def boundary():
    # Bracket the implemented B=1 switch by adjacent binary64 radii.
    # Compare to a fresh evaluation of the mathematical envelope.
    for k in (32, None):
        s = sample(k)
        def mass(r):
            return float(s._screen(np.array([[r, 0., 0.]]), stage=2)[2][0])
        lo, hi = 0., 10.
        while math.nextafter(lo, hi) < hi:
            mid = (lo+hi)/2
            if mass(mid) > 1:
                hi = mid
            else:
                lo = mid
        with localcontext() as ctx:
            ctx.prec = 60
            pi = D("3.14159265358979323846264338327950288419716939937510582097494")
            m = 2 / D(2048).sqrt()
            c, beta, u = D(0), D(0), m
            if k:
                c, beta = D(1)/16, 4*m*m
                u *= (D(8)/7).sqrt() + ((D(4)/3)**3).sqrt()*m/2
            for r in (lo, hi):
                tau = 4 + D(r)**2
                B = (c+beta*tau).exp()*((1+2*u*tau.sqrt())*(pi*u*u*tau).exp()-1)
                print("switch k, r, float B-1, reference B-1:", k, r,
                      mass(r)-1, float(B-1))


def tails():
    for k, r in [(32, 50.), (None, 80.)]:
        s = sample(k, lambda x: ZERO)
        z = (r, 0., 0.)
        _, _, BB, tt = s._screen(np.array([z]), stage=2)
        B, t = float(BB[0]), float(tt[0])
        assert (1+B)/B == 1.0
        old_eps = math.exp(-s.m*(r+math.pi*math.sqrt(3)/2) -
                           .5*s.m*s.m - math.log1p(B) - 1.e-12)
        # In the original flip the threshold is 2U - 1, W=0 for this drift.
        # Exact counting gives p=(2**52+1)/2**53, hence 2p>1.
        print("tail k, r, B, original epsilon, original 2p-1:", k, r, B,
              old_eps, 2/DEN)

        # Probe only the guard. Never let these inputs launch a real walk.
        def stop(flip, eps, rng):
            raise RuntimeError("walk reached, check actual p-coin arithmetic")
        with patch.object(code, "double_coin", stop):
            try:
                s._decide(z, ZERO, B, t)
                print("current tail: different mechanism")
            except (RuntimeError, ValueError, ArithmeticError) as exc:
                print("current tail:", type(exc).__name__, str(exc))

    s = sample(None, M=1.e-18)
    _, _, BB, _ = s._screen(np.array([UNIT]), stage=2)
    B = float(BB[0])
    print("tiny M: B, original left and right cut equal:", B, 1-B == 1+B)


def aliased_drift():
    def dyadic(x):
        # The restriction of 1_{x_1 dyadic} to binary64 inputs.
        d = float(x[0]).as_integer_ratio()[1]
        return UNIT if d & (d-1) == 0 else ZERO
    for k in (32, None):
        a = sample(k, dyadic, M=1.)
        b = sample(k, M=1.)
        assert np.array_equal(a.draw(12), b.draw(12))
        print("dyadic equals constant pathwise at k, seed, calls:", k, 12,
              a.last["calls"])


if __name__ == "__main__":
    gaps()
    order_probes()
    boundary()
    tails()
    aliased_drift()
