"""Regression evidence for floating-point findings before the freeze."""
from fractions import Fraction
from math import ceil
import numpy as np
from rebuilt import setup, _gaps
from test_rebuilt import direct_replay, matched_decisions, drift, DATES

class Edge:
    def __init__(self, u):
        self.u = u

    def uniform(self):
        return self.u

    def normal(self, n):
        return np.arange(n, dtype=float)

for N, r in ((2048,5.11),(None,5.69),(2**52,5.11)):
    s = setup(drift,2,None,N,DATES)
    s._rng = Edge(1.-2.**-53)
    value = s._order(4+r*r)
    print("exhausted binary64 CDF", N, r, "corrected order", value,flush=True)
    assert value==23

U = 141854522913006/2**53
V = 1-U
assert ceil(32*V*V)==31 and ceil(32*Fraction(V)**2)==32
locations = []
def trace(x):
    locations.append(tuple(x))
    return drift(x)
s = setup(trace,2,None,32*2048,DATES)
s._start(5)
s._rng = Edge(U)
s._one((1.,-1.,.5), (0.,0.,0.), 6.25, None)
assert locations == [(0.,0.,0.)]
print("k=32 rounded-order-one gap 31, corrected gap 32, oracle at",locations[0],flush=True)

x = np.array([1., 2**-28, np.nextafter(1.,2.), 2**-26])
for k in (1,2,3,32,2**41):
    weights = [Fraction(i)**2 for i in x]
    target = [ceil(k*i/sum(weights)) for i in weights[2:]]
    assert list(_gaps(k,x))==target
    print("higher order dyadic gaps",k,target,flush=True)
for N in (2**53,2**64):
    try:
        setup(drift,2,None,N,DATES)
    except ValueError:
        continue
    raise AssertionError("large step count not rejected")
print("out-of-scope N rejected",flush=True)
for N in (None, 2048, 2**36, 2**52):
    p = setup(drift,2,None,N,DATES).draw(184)
    q = setup(drift,2,None,N,(512,2048)).draw(184)
    np.testing.assert_array_equal(p[[1,3]],q)
    print("common-date identity",N,flush=True)
direct_replay()
matched_decisions()
