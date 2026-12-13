"""Exact sparse shear Euler comparator with a supplied orthogonal frame.

The shear certificate, unlike the frame's shape, cannot be checked by queries.
See structured.md for the sampling identity and cost convention.
"""
from bisect import bisect_left
import math
import time
import numpy as np


class _Sampler:
    def __init__(self, b, L, H, N, drivers, axis):
        if not (math.isfinite(L) and math.isfinite(H) and L >= 0 and H >= 0):
            raise ValueError("require finite nonnegative bounds")
        if not (16 <= N <= 2**52 and int(N) == N and N % 16 == 0):
            raise ValueError("require N divisible by 16 in [16, 2**52]")
        D = np.array(drivers, dtype=float, copy=True)
        a = np.array(axis, dtype=float, copy=True)
        if D.shape != (2, 3) or a.shape != (3,):
            raise ValueError("require two driver rows and one axis")
        Q = np.vstack((D, a))
        if not np.allclose(Q @ Q.T, np.eye(3), rtol=0, atol=1e-12):
            raise ValueError("require orthonormal rows")
        self.Q, self.D, self.a = Q, D, a
        self.N, self.L, self.H, self.b = int(N), float(L), float(H), b
        self.setup_calls = 0
        self.last = None
        self.k = int(N)//16
        # At most unit standardized shift in each block. When this is
        # impossible, every Euler step already has a known starting driver.
        self.block = (self.k if L <= 4 else
                      max(1, int((self.N/self.L)/self.L)))
        self.parts = divmod(self.k, self.block)
        self.constants = {}
        for k in {self.block, self.parts[1]}:
            if k > 1 and L > 0:
                r = math.sqrt(k/self.N)
                m = self.L*r
                core = math.exp(0.5*m*m)*math.erf(m/math.sqrt(2))
                # Exact discrete indices from 53 random bits, including
                # non-dyadic k (reject the incomplete upper group).
                limit = 2**53 - 2**53 % k
                self.constants[k] = r, m, core/(1+core), limit

    def draw(self, seed):
        g = np.random.default_rng(seed)
        normal, uniform = g.standard_normal, g.random
        L, b, a, D, N = self.L, self.b, self.a, self.D, self.N
        normals = uniforms = calls = events = trials = 0

        def value(y):
            nonlocal calls
            v = np.asarray(b(y @ D), dtype=float)
            calls += 1
            if v.shape != (3,):
                raise ValueError("require b(x) of shape (3,)")
            f = float(a @ v)
            if not abs(f) <= L*(1+1e-12):
                raise ValueError("shear outside certified bounds")
            return f

        def away():
            # Conditional on the complete bridge, this independent coin
            # has mean (1 - sign * mu/m)/2. Reuse repeated driver indices.
            nonlocal uniforms, normals
            while True:
                u = int(uniform()*2**53)
                uniforms += 1
                if u < limit:
                    i = u % k
                    break
            j = bisect_left(indices, i)
            if indices[j] != i:
                lo, hi = indices[j-1], indices[j]
                t = (i-lo)/(hi-lo)
                sigma = math.sqrt(t*(hi-i)/N)
                y = ys[j-1] + t*(ys[j]-ys[j-1]) + sigma*normal(2)
                normals += 2
                indices.insert(j, i)
                ys.insert(j, y)
                fs.insert(j, None)
            if fs[j] is None:
                fs[j] = value(ys[j])
            uniforms += 1
            return uniform() < 0.5*(1-sign*fs[j]/L)

        if not L or not self.H:
            f = value(np.zeros(2)) if L else 0.
            normals = 48
            result = normal((16, 3))*0.25
            result[:, 2] += f/16
            result = result.cumsum(axis=0) @ self.Q
        else:
            result = np.empty((16, 3))
            start, height = np.zeros(2), 0.
            full, rem = self.parts
            for obs in range(16):
                for part in range(full+int(bool(rem))):
                    k = self.block if part < full else rem
                    if k == 1:
                        step = normal(3)/math.sqrt(N)
                        normals += 3
                        height += step[2] + value(start)/N
                        start = start + step[:2]
                        continue
                    r, m, p_core, limit = self.constants[k]
                    end = start + r*normal(2)
                    normals += 2
                    while True:
                        trials += 1
                        uniforms += 1
                        if uniform() < p_core:
                            # Standard normal truncated to [-m,m].
                            while True:
                                z = m*(2*uniform()-1)
                                uniforms += 2
                                if uniform() < math.exp(-0.5*z*z):
                                    break
                        else:
                            w = normal()
                            normals += 1
                            z = w + math.copysign(m, w)
                        sign = math.copysign(1., z)
                        t = abs(z)
                        rate = m*(max(m,t)+t)
                        indices, ys, fs = [0, k], [start, end], [None, None]
                        while True:
                            rate += math.log1p(-uniform())
                            uniforms += 1
                            if rate <= 0:
                                break
                            events += 1
                            first = away()
                            if t >= m:
                                if first:
                                    uniforms += 1
                                    if uniform() >= m/t or away():
                                        break
                            elif first:
                                if away():
                                    break
                            else:
                                uniforms += 1
                                if uniform() < (m-t)/(m+t) and not away():
                                    break
                        if rate <= 0:
                            height += r*z
                            break
                    start = end
                result[obs, :2] = start
                result[obs, 2] = height
            result = result @ self.Q
        self.last = dict(calls=calls, normals=normals, uniforms=uniforms,
                         trials=trials, events=events)
        return result


def setup(b, L, H, N, drivers, axis):
    start = time.perf_counter()
    sampler = _Sampler(b, L, H, N, drivers, axis)
    sampler.setup_seconds = time.perf_counter()-start
    return sampler
