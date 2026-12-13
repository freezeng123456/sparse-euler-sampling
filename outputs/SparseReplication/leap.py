"""Exact sparse Euler reference: common Gaussian subdensity plus reflection.

Only drift access is b(x) -> 3-vector. NumPy generates every random number.
The scalar adaptive loop is compiled once on first nontrivial setup.
"""
import ctypes as ct
from functools import lru_cache
import math
import os
import subprocess
import tempfile
import time

import numpy as np


_SOURCE = r"""
#include <math.h>

/* c: constants. s: current x, anchor, drift there, fresh drift, pending
   standard Gaussian z, pending threshold, clock, buffer cursors, counts. */
enum {X=0, Y=3, B=6, NEW=9, Z=12, W=15, STEP=16, I=17, J=18, PENDING=19,
      NCAND=20, NTRY=21, NREF=22, SAVED=23};
enum {BLOCK=0, R=1, RH=2, CAP=3, E=4, D=5, RATE=6, S=7, MIX=8,
      ENV0=9, ENV2=10};
static inline double sq(double a) { return a*a; }
static inline double norm2(const double *a) {
    return sq(a[0])+sq(a[1])+sq(a[2]);
}
/* Optional capture of the endpoints of every nonempty run or single event. */
static inline void save(double *events, double *s) {
    double *dest=events+4*(long long)s[SAVED]++;
    dest[0]=s[STEP];
    for (int k=0;k<3;k++) dest[k+1]=s[X+k];
}
/* Return 1 for a drift query, 2 or 3 for fresh random inputs, 0 at end. */
int advance(const double *c, double *s, double *out,
            long long ng, const double *gu, const double *gn,
            long long nt, const double *tu, const double *tn, double *events) {
    const long long block=(long long)c[BLOCK];
    const double r=c[R], e=c[E];
    double *x=s+X, *y=s+Y, *b=s+B, *a=s+NEW, *z=s+Z;
    while (s[24] < c[11]) {
        const long long stop=(long long)c[12+(long long)s[24]];
        if (!s[PENDING]) {
            if (s[I] >= ng) return 2;
            const long long i=(long long)s[I]++;
            const long long left=stop-(long long)s[STEP];
            const double f=-log1p(-gu[i])/c[RATE];
            const long long gap=f>=left ? left : (long long)f;
            double sigma=c[S]*sqrt((double)gap);
            for (int k=0;k<3;k++) x[k]+=sigma*gn[3*i+k];
            s[STEP]+=gap;
            if (events && gap) save(events,s);
            if (gap==left) {
                for (int k=0;k<3;k++) out[3*(long long)s[24]+k]=x[k];
                s[24]++;
                continue;
            }
            s[NCAND]++;
            s[PENDING]=1;
        }
        if (s[PENDING]==1) {
            /* Tilt by A+B|z|^2, i.e. a mixture of chi_3 and chi_5 radii. */
            while (1) {
                if (s[J]>=nt) return 3;
                const long long j=(long long)s[J]++;
                s[NTRY]++;
                const double *v=tn+5*j;
                double q=norm2(v), scale=1;
                if (tu[2*j]<c[MIX]) {
                    if (!q) continue;
                    scale=sqrt(1+(sq(v[3])+sq(v[4]))/q);
                }
                for (int k=0;k<3;k++) z[k]=v[k]*scale;
                const double z2=norm2(z);
                const double w=tu[2*j+1]*(c[ENV0]+c[ENV2]*z2);
                if (w>=1) continue;
                double t=c[D]+0.5*e*z2;
                for (int k=0;k<3;k++) t+=(1+e)*r*b[k]*(z[k]+0.5*r*b[k]);
                if (w>=-expm1(-t)) continue;
                s[W]=w;
                break;
            }
            /* Lipschitz in the snowflake metric, with an independent cap. */
            double dist2=sq(x[0]-y[0])+sq(x[1]-y[1])+sq(x[2]-y[2]);
            double d=fmin(c[CAP],c[RH]*sqrt(sqrt(dist2)));
            if (s[W] < d*(sqrt(norm2(z))+0.5*d)) {
                s[PENDING]=2;
                return 1;
            }
        }
        if (s[PENDING]==2) {
            double delta[3], dot=0;
            for (int k=0;k<3;k++) {
                delta[k]=r*(a[k]-b[k]);
                dot+=z[k]*delta[k];
            }
            double n2=norm2(delta), loss=0.5*n2-dot;
            if (loss>0 && n2>0 && s[W]<-expm1(-loss)) {
                double scale=1-2*dot/n2;
                for (int k=0;k<3;k++) z[k]+=scale*delta[k];
                s[NREF]++;
            }
        }
        for (int k=0;k<3;k++) {
            if (s[PENDING]==2) y[k]=x[k];
            x[k]+=r*(z[k]+r*b[k]);
            if (s[PENDING]==2) b[k]=a[k];
        }
        s[PENDING]=0;
        s[STEP]++;
        if (events) save(events,s);
        if (s[STEP]==stop) {
            for (int k=0;k<3;k++) out[3*(long long)s[24]+k]=x[k];
                s[24]++;
        }
    }
    return 0;
}
"""


@lru_cache(maxsize=1)
def _kernel():
    with tempfile.TemporaryDirectory() as tmp:
        dst = os.path.join(tmp, "leap.so")
        subprocess.run([os.environ.get("CC", "cc"), "-std=c99", "-O3",
                        "-fPIC", "-shared", "-x", "c", "-", "-o", dst, "-lm"],
                       input=_SOURCE.encode(), check=True)
        f = ct.CDLL(dst).advance
    ptr = ct.c_void_p
    f.argtypes = [ptr, ptr, ptr, ct.c_longlong, ptr, ptr, ct.c_longlong, ptr, ptr, ptr]
    f.restype = ct.c_int
    return f


def _call(b, x, L):
    v = np.asarray(b(x.copy()), dtype=float)
    if v.shape != (3,) or not (v @ v <= L*L*(1+1e-12)):
        raise ValueError("expected b(x) shape (3,) and norm <= L")
    return v


class _Sampler:
    def __init__(self, b, L, H, N):
        if not (math.isfinite(L) and math.isfinite(H) and L >= 0 and H >= 0):
            raise ValueError("finite, nonnegative L and H required")
        if not (16 <= N <= 2**52 and int(N) == N and N % 16 == 0):
            raise ValueError("N must be a multiple of 16")
        self.b, self.L, self.N = b, float(L), int(N)
        self.b0 = _call(b, np.zeros(3), L).copy() if L else np.zeros(3)
        self.setup_calls = int(L > 0)
        self.last = None
        self.constant = L == 0 or H == 0
        if self.constant:
            return
        r = 1/math.sqrt(N)
        m = L*r
        e = m/math.sqrt(3)
        d = (1+e)*m*m/(2*e)
        rate = d + 1.5*math.log1p(e)
        p = -math.expm1(-rate)
        A = d + (1+e)*m*(m+math.sqrt(3))/2
        B = e/2 + (1+e)*m/(2*math.sqrt(3))
        self.c = np.array([N//16, r, H*r, 2*m, e, d, rate, r/math.sqrt(1+e),
                           3*B/(A+3*B), A, B], dtype=np.float64)
        # Allocations affect speed only. Remainder draws refill each buffer.
        self.ng = min(65536, int(N*p + 5*math.sqrt(N*p) + 32))
        expected_trials = N*(A+3*B)
        self.nt = min(131072, int(expected_trials + 8*math.sqrt(expected_trials)+32))
        self.f = _kernel()

    def draw(self, seed):
        g = np.random.default_rng(seed)
        return self._skeleton(g)

    def _skeleton(self, g, captured=None):
        if self.constant:
            self.last = dict(calls=0, candidates=0, trials=0, reflections=0,
                             normals=3*len(self.dates), uniforms=0)
            dt = np.diff([0]+list(self.dates))[:,None]/2048
            out = np.cumsum(self.b0*dt + g.standard_normal((len(self.dates), 3))*np.sqrt(dt), axis=0)
            if captured is not None:
                captured.append(np.column_stack([np.asarray(self.dates)*(self.N//2048), out]))
            return out
        s = np.zeros(25)
        s[6:9] = self.b0
        out = np.empty((len(self.dates), 3))
        ng, nt = self.ng, self.nt
        gu, gn = g.random(ng), g.standard_normal((ng, 3))
        tu, tn = g.random((nt, 2)), g.standard_normal((nt, 5))
        gaps, trials, calls = ng, nt, 0
        events = np.empty((2*ng,4)) if captured is not None else None
        args = [self.c.ctypes.data, s.ctypes.data, out.ctypes.data,
                ng, gu.ctypes.data, gn.ctypes.data, nt, tu.ctypes.data, tn.ctypes.data,
                events.ctypes.data if events is not None else None]
        while True:
            flag = self.f(*args)
            if flag == 1:
                s[9:12] = _call(self.b, s[:3], self.L)
                calls += 1
            elif flag == 2:
                if events is not None:
                    captured.append(events[:int(s[23])].copy())
                    s[23] = 0
                gu, gn = g.random(ng), g.standard_normal((ng, 3))
                args[4:6] = gu.ctypes.data, gn.ctypes.data
                s[17] = 0
                gaps += ng
            elif flag == 3:
                tu, tn = g.random((nt, 2)), g.standard_normal((nt, 5))
                args[7:9] = tu.ctypes.data, tn.ctypes.data
                s[18] = 0
                trials += nt
            elif flag == 0:
                if events is not None:
                    captured.append(events[:int(s[23])].copy())
                self.last = dict(calls=calls, candidates=int(s[20]), trials=int(s[21]),
                                 reflections=int(s[22]), normals=3*gaps+5*trials,
                                 uniforms=gaps+2*trials)
                return out
            else:
                raise RuntimeError(flag)


def setup(b, L, H, N, dates):
    start = time.perf_counter()
    sampler = _Sampler(b, L, H, N)
    sampler.dates = dates
    assert N%2048==0 and dates[-1]==2048 and min(np.diff([0]+list(dates)))>0
    if not sampler.constant:
        sampler.c=np.r_[sampler.c, len(dates), np.asarray(dates)*(N//2048)]
        sampler.ng += max(0,len(dates)-16)
    sampler.setup_seconds = time.perf_counter()-start
    return sampler
