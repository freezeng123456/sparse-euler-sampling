"""Sample all states of the 1D chain. The proof uses exact reals, this demo uses doubles."""
from bisect import bisect_right
from math import ceil, exp, expm1, fsum, log1p, sqrt, tau
import numpy as np

P = 1/3


class Transition:
    def __init__(self, psi, n, x0):
        self.psi = psi
        self.calls = 0
        self.r = sqrt(3/n)
        self.x0 = x0

    def value(self, x):
        self.calls += 1
        return self.psi(x % tau)

    @staticmethod
    def average(l, x, y, z):
        ratio = y/x
        cap = min(1., ratio*ratio)
        def acc(a, b, c):
            return max(0., min(cap, P*ratio*(1-P*((a+c)/(2*b)-1))))
        return (acc(l, x, y)+acc(x, y, z))/2

    def prob(self, x, u):
        v = self.value
        d = self.r*u
        return self.average(v(x-d), v(x), v(x+d), v(x+2*d))


class Grid:
    def __init__(self, n, H, scale=1.0):
        if H < 1 or n < 128*H or scale <= 0:
            raise ValueError("cell sampler requires H >= 1, n >= 128 H, positive scale")
        self.n = n
        rho = sqrt(3*H/n)
        d = P*expm1(rho)**2/(2*exp(rho))
        base = P*(expm1(rho)+d*exp(rho))
        lip = 2*P*H*sqrt(3/n)*exp(rho)*(1+d+P*exp(rho))
        self.M = ceil(max(scale*H**(2/3), 10*tau*lip))
        w = lip*tau/self.M
        K = 1
        while w/2**(K+1) > 1/(6*n):
            K += 1
        self.K = K
        g = 2**(-1/3)
        a = [.5]+[(.5-1/n)*(1-g)*g**k/(1-g**K) for k in range(K)]
        self.cdf = [fsum(a[:k+1]) for k in range(K)]+[1-1/n]
        self.alpha = a+[1/n]
        self.eps = [2*base]+[w/(2**(k+1)*a[k]) for k in range(1,K+1)]+[1/6]
        assert max(self.eps) < .25

    def cell(self, x, k):
        m = self.M << k
        return min(m-1, int((x % tau)/tau*m))

    def center(self, j, k):
        return tau*((j+.5)/(self.M << k))

    def mean(self, t, x, u, k, j):
        if k == self.K+1:
            h = t.prob(x, u)
        else:
            h = t.prob(self.center(j, k), u)
            j //= 2
        l = t.prob(self.center(j, k-1), u) if k else P
        q = P+(h-l)/self.alpha[k]
        # Tolerance is only for an assertion. No clipping of the correction.
        assert abs(q-P) <= self.eps[k]+2e-9 and 0 < q < 1
        return q


def miss(b, m, e, q):
    """Rejection probability relative to q for a word with m ones."""
    def ratio(v):
        return m*log1p((v-q)/q)+(b-m)*log1p((q-v)/(1-q))
    return -expm1(min(0., ratio(P-e), ratio(P+e)))


class Stream:
    __slots__ = ('q','b','remaining','ones')
    def __init__(self):
        self.q = None
        self.b = self.remaining = self.ones = 0

    def draw(self, rng, e, resolve, batch, stats):
        if self.remaining == 0:
            if self.q is not None:
                return rng.random() < self.q
            self.b = b = 2*self.b if self.b and batch else 1
            m = rng.binomial(b, P)
            stats['blocks'] += 1
            if rng.random() < miss(b, m, e, P):
                self.q = q = resolve()
                stats['revealed'] += 1
                while True:
                    m = rng.binomial(b, q)
                    stats['trials'] += 1
                    if rng.random() < miss(b, m, e, q):
                        break
            self.ones = m
            self.remaining = b
        # A known q cannot override an unfinished residual block.
        out = rng.random()*self.remaining < self.ones
        self.ones -= out
        self.remaining -= 1
        return out


def sample(psi, n, H, seed, x0=.25, method="auto", scale=1.):
    """Return lifted lattice indices i (position x0+i*sqrt(3/n) modulo 2π) and cost."""
    if n < 1 or H < 1:
        raise ValueError
    if method == "auto":
        method = "direct" if n < 128*H or H**(2/3) >= sqrt(n) else "batch"
    rng = np.random.default_rng(seed)
    t = Transition(psi,n,x0)
    stats = dict(method=method, trials=0, blocks=0, revealed=0, exact=0)
    path = [0]
    i = 0
    cache = {}
    if method == "direct":
        def get(j):
            if j not in cache:
                cache[j] = t.value(x0+j*t.r)
            return cache[j]
        for _ in range(n):
            u = 1 if rng.random()<.5 else -1
            a = t.average(get(i-u), get(i), get(i+u), get(i+2*u))
            if rng.random()<a:
                i += u
            path.append(i)
    elif method in ("batch","scalar"):
        g = Grid(n, H, scale)
        stats.update(M=g.M, K=g.K)
        for _ in range(n):
            u = 1 if rng.random()<.5 else -1
            k = bisect_right(g.cdf, rng.random())
            x = x0+i*t.r
            if k>g.K:
                stats['exact'] += 1
                ok = rng.random() < g.mean(t,x,u,k,g.cell(x,g.K))
            else:
                j = g.cell(x,k)
                key = (k,j,u)
                stream = cache.get(key)
                if stream is None:
                    stream = cache[key] = Stream()
                ok = stream.draw(rng,g.eps[k],lambda: g.mean(t,x,u,k,j),
                                 method=="batch",stats)
            if ok:
                i += u
            path.append(i)
    else:
        raise ValueError(method)
    stats.update(calls=t.calls, cache=len(cache))
    return np.asarray(path), stats
