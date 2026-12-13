"""All N dates of the exact Euler reference. The companion reference.py is required."""
import ctypes as ct
from functools import lru_cache
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

_spec = importlib.util.spec_from_file_location("_sparse_reference",
                                             Path(__file__).with_name("reference.py"))
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

_BRIDGES = r"""
/* The last increment of each run is constrained, so we only need the first
   m-1 values. Two short passes over a run keep it in cache. */
int expand(long long n, double *path, long long count, const double *endpoints,
           double sigma) {
    double x[3]={0,0,0};
    long long t=0;
    for (long long j=0;j<count;j++) {
        const double *v=endpoints+4*j;
        const long long u=(long long)v[0];
        if (u<=t || u>n) return -1;
        if (u>t+1) {
            double sum[3]={0,0,0}, shift[3];
            for (long long i=t;i<u;i++) {
                for (int k=0;k<3;k++) sum[k]+=path[3*i+k];
            }
            for (int k=0;k<3;k++) shift[k]=(v[k+1]-x[k]-sigma*sum[k])/(u-t);
            for (long long i=t;i<u-1;i++) {
                for (int k=0;k<3;k++) {
                    x[k]+=shift[k]+sigma*path[3*i+k];
                    path[3*i+k]=x[k];
                }
            }
        }
        for (int k=0;k<3;k++) path[3*(u-1)+k]=x[k]=v[k+1];
        t=u;
    }
    return t==n ? 0 : -2;
}
"""


@lru_cache(maxsize=1)
def _kernel():
    with tempfile.TemporaryDirectory() as tmp:
        dst = os.path.join(tmp, "expand.so")
        subprocess.run([os.environ.get("CC","cc"), "-std=c99", "-O3", "-fPIC",
                        "-shared", "-x", "c", "-", "-o", dst],
                       input=_BRIDGES.encode(), check=True)
        f = ct.CDLL(dst).expand
    f.argtypes = [ct.c_longlong, ct.c_void_p, ct.c_longlong, ct.c_void_p, ct.c_double]
    f.restype = ct.c_int
    return f


class _Full(_base._Sampler):
    def draw(self, seed):
        g = np.random.default_rng(seed)
        pieces = []
        self._skeleton(g, pieces)
        endpoints = np.concatenate(pieces)
        path = g.standard_normal((self.N, 3))
        code = self.expand(self.N, path.ctypes.data, len(endpoints),
                           endpoints.ctypes.data, self.sigma)
        if code:
            raise RuntimeError("Invalid run endpoints",code)
        self.last["normals"] += 3*self.N
        return path


def setup(b, L, H, N):
    start = time.perf_counter()
    s = _Full(b, L, H, N)
    s.sigma = 1/math.sqrt(N) if s.constant else float(s.c[7])
    s.expand = _kernel()
    s.setup_seconds = time.perf_counter()-start
    return s
