"""Dyadic Hölder tree for a 3D Euler chain, sampled at ticks in 1..2048."""
import ctypes as c
from functools import lru_cache
import math
from operator import index
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

Field = c.CFUNCTYPE(c.c_int, c.c_double, c.c_double, c.c_double, c.POINTER(c.c_double))
_COUNTS = ('attempts', 'active', 'normals', 'uniforms', 'calls', 'blocks',
           'internal_tests', 'leaf_tests', 'radial_proposals', 'radial_rejections',
           'empty_roots', 'internal_rejections', 'leaf_rejections',
           'filled_midpoints', 'max_attempts', 'native_bytes')


@lru_cache(maxsize=1)
def _native():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, 'tree.so')
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O3', '-fPIC',
                        '-shared', str(Path(__file__).with_name('tree.cpp')),
                        '-o', out], check=True)
        f = c.CDLL(out).sample_tree
    f.argtypes = [Field, c.c_double, c.c_double, c.c_double, c.c_int64, c.c_uint64,
                  c.c_void_p, c.c_void_p, c.c_int, c.c_void_p]
    f.restype = c.c_int
    return f


class Sampler:
    def __init__(self, b, L, H, N, dates, alpha=.5):
        self.N = index(N)
        if not 2048 <= self.N <= 2**36 or self.N & (self.N - 1):
            raise ValueError('N must be a power of two from 2048 to 2**36')
        self.L, self.H, self.alpha = map(float, (L, H, alpha))
        if not all(0 < x < math.inf for x in (self.L, self.H)) or not 0 < self.alpha <= 1:
            raise ValueError('L and H must be positive finite and 0 < alpha <= 1')
        ticks = tuple(map(index, dates))
        if (not ticks or ticks[-1] != 2048
                or any(lo >= hi for lo, hi in zip((0,) + ticks, ticks))):
            raise ValueError('dates must be strictly increasing from 1..2048 ending at 2048')
        self._steps = np.asarray(ticks, dtype=np.int64) * (self.N // 2048)
        self._steps.flags.writeable = False
        self.native = _native()
        self.setup_calls = 0
        self.last = {}
        # Avoid a sampler/callback cycle in repeated setup measurements.
        self._failure = failure = []

        @Field
        def read(x, y, z, out):
            try:
                out[0], out[1], out[2] = b(np.array([x, y, z]))
                return 0
            except BaseException as error:
                failure.append(error)
                return 1
        self.read = read

    def draw(self, seed):
        # As in the original interface, the native generator takes a uint64.
        seed = index(seed)
        if not 0 <= seed < 2**64:
            raise ValueError('expected an unsigned 64-bit seed')
        states = np.empty((len(self._steps), 3), dtype=np.float64)
        counts = np.zeros(len(_COUNTS), dtype=np.int64)
        status = self.native(self.read, self.L, self.H, self.alpha, self.N, seed,
                             states.ctypes.data, self._steps.ctypes.data,
                             len(self._steps), counts.ctypes.data)
        last = self.last = dict(zip(_COUNTS, map(int, counts)))
        last['rejections'] = last['internal_rejections'] + last['leaf_rejections']
        last['retries'] = last['rejections']
        if status == 1:
            raise self._failure.pop()
        if status:
            raise ArithmeticError('tree error', status)
        return states


def setup(b, L, H, N, dates, alpha=.5):
    return Sampler(b, L, H, N, dates, alpha)
