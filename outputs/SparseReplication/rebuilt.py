"""Independent 3-D transition sampler. See rebuilt.md for usage and limits."""
import math
import operator
import numpy as np

if __package__:
    from .doubling import double_coin
else:
    from doubling import double_coin


_TICKS = 2048
_DT = 1.0 / _TICKS
_ROOT = math.sqrt(_DT)
_LIMIT = 1.0 + 1.e-12


def _point(x):
    x = np.asarray(x, dtype=float)
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError("expected a finite three-vector")
    return tuple(float(v) for v in x)


def _unit(value):
    if not abs(value) <= _LIMIT:
        raise FloatingPointError("invalid normalized signed term")
    return value


def _order_precise(u, q, v):
    # Last-ulp CDF exhaustion. Reuse the same random variate.
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec = 80
        q, v, u = Decimal(q), Decimal(v), Decimal(u)
        target = u * (v + (1+v)*(q.exp()-1))
        mass, l = Decimal(1), 0
        while True:
            target -= v*mass
            if target < 0:
                return 2*l+1
            l += 1
            mass *= q/l
            if not mass or (l > q and target > (1+v)*mass/(1-q/(l+1))):
                raise FloatingPointError("unresolved high precision order")
            target -= mass
            if target < 0:
                return 2*l


def _gaps(k, draws):
    # Treat each generated binary64 as an exact dyadic rational. Put the
    # squared coordinates over a shared (power-of-two) denominator.
    ratios = [v.as_integer_ratio() for v in draws.tolist()]
    d = max(b for _, b in ratios)
    squares = [(a*(d//b))**2 for a,b in ratios]
    total = sum(squares)
    return np.array([(k*w+total-1)//total for w in squares[2:]], dtype=float)


class _Stream:
    def __init__(self, seed, record):
        self.gen = np.random.default_rng(seed)
        self.stats = record

    def bytes(self, n):
        self.stats['bytes_count'] += n
        return self.gen.bytes(n)

    def uniform(self):
        self.stats['uniforms'] += 1
        return self.gen.random()

    def uniforms(self, n):
        self.stats['uniforms'] += n
        return self.gen.random(n)

    def normal(self, n):
        self.stats['normals'] += n
        return self.gen.standard_normal(n)


class _Sampler:
    def __init__(self, b, L, H, N, dates):
        self.b = b
        self.M = M = float(L)
        if not (0 <= M <= 2):
            raise ValueError("norm bound must be between zero and two")
        self.dates = tuple(operator.index(j) for j in dates)
        if (not self.dates or self.dates[-1] != _TICKS or self.dates[0] < 1
                or any(i >= j for i, j in zip(self.dates, self.dates[1:]))):
            raise ValueError("require increasing dates in 1..2048 ending at 2048")
        self.m = m = _ROOT * M
        if N is None:
            self.k = None
            self.lam, self.c, self.beta = 1.0, 0., 0.
        else:
            N = operator.index(N)
            if N <= 0 or N > 2**52 or N % _TICKS:
                raise ValueError("Euler step count must be a positive multiple of 2048 at most 2**52")
            self.k = N // _TICKS
            self.lam = math.sqrt(8/7) + (4/3)**1.5 * m/2
            self.c, self.beta = 1/16, 4*m*m
        self.u = u = m*self.lam
        self.alpha = math.pi*u*u
        if M and self.alpha == 0:
            raise FloatingPointError("underflow in squared envelope coefficient")
        a = math.sqrt(7.)
        g = self.alpha + self.beta
        self.slope = g + u/(a*(1+2*u*a))
        self.intercept = self.c + 7*g + math.log1p(2*u*a) - 3*self.slope + 2.e-14
        self.width = 1/math.sqrt(1-2*self.slope)
        self.last = {}

    def _start(self, seed):
        self.last = dict(calls=0, attempts=0, factories=0, max_order=0, normals=0,
                         uniforms=0, bytes_count=0, rejections=0, first_reject=0,
                         direct=0, orders=0, order_sum=0, illegal=0, early=0,
                         factory_inputs=0, factory_skips=0, factory_accepts=0,
                         order_hist={})
        self._rng = _Stream(seed, self.last)

    def _query(self, x):
        self.last['calls'] += 1
        b0, b1, b2 = self.b(x)
        b0, b1, b2 = float(b0), float(b1), float(b2)
        norm = math.hypot(b0, b1, b2)
        if not norm <= self.M * _LIMIT:
            raise ValueError("invalid drift or exceeded supplied norm bound")
        return b0, b1, b2, norm

    def _screen(self, z, stage=1):
        """Use one uniform for first rejection and the direct-pass subinterval."""
        n = len(z)
        self.last['attempts'] += n
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            r2 = np.einsum('ij,ij->i', z, z)
            tau = 4 + r2
            v = 2*self.u*np.sqrt(tau)
            B = np.exp(self.c + self.beta*tau)*(v + (1+v)*np.expm1(self.alpha*tau))
            if stage == 1:
                envelope = np.exp(self.intercept+self.slope*r2)
                if (1+B > envelope).any():
                    raise FloatingPointError("envelope below H")
            else:
                envelope = 1+B
            if not np.isfinite(envelope).all():
                raise FloatingPointError("nonfinite proposal envelope")
            a = self._rng.uniforms(n)*envelope
            survive = a < 1+B
            direct = a < 1-B
        self.last['direct'] += int(direct.sum())
        first = n - int(survive.sum())
        self.last['first_reject'] += first
        self.last['rejections'] += first
        return survive, direct, B, tau

    def _order(self, tau):
        # Invert masses after cancelling C. Pair l=0,1,... odd n=2l+1
        # with even n=2l+2, updating q^l/l! once per pair.
        q = self.alpha*tau
        v = 2*self.u*math.sqrt(tau)
        u = self._rng.uniform()
        target = u * (v + (1+v)*math.expm1(q))
        mass, l = 1., 0
        while True:
            target -= v*mass
            if target < 0:
                return 2*l+1
            l += 1
            mass *= q/l
            if not (0 < mass < math.inf):
                return _order_precise(u, q, v)
            target -= mass
            if target < 0:
                return 2*l

    def _signed(self, z, x, n, tau, cutoff):
        stats = self.last
        stats['orders'] += 1
        stats['order_sum'] += n
        stats['max_order'] = max(stats['max_order'], n)
        hist = stats['order_hist']
        hist[n] = hist.get(n, 0)+1
        if self.k is not None and n > self.k:
            stats['illegal'] += 1
            return 0.
        if n == 1:
            return self._one(z, x, tau, cutoff)
        return self._multi(z, x, n, tau, cutoff)

    def _one(self, z, x, tau, cutoff):
        # a1 has CDF sqrt(a1). An orthonormal bridge coordinate suffices.
        k, M = self.k, self.M
        V = 1.-self._rng.uniform()
        a = V*V
        D, rho = 1., 0.
        if k is not None:
            p, q = V.as_integer_ratio()
            j = (k*p*p+q*q-1)//(q*q)
            a = j/k
            D = .5*(1+math.sqrt(1-1/j))
            rho = _ROOT/math.sqrt(k*j)
        s, d = math.sqrt(a), math.sqrt(1-a)
        sigma = math.sqrt(tau/(tau-1.))
        G0, G1, G2 = self._rng.normal(3).tolist()
        z0, z1, z2 = z
        t0, t1, t2 = G0*sigma, G1*sigma, G2*sigma
        v0, v1, v2 = s*z0-d*t0, s*z1-d*t1, s*z2-d*t2
        R2 = t0*t0+t1*t1+t2*t2
        amp = D*sigma**3/(self.lam*math.sqrt(tau))*math.exp(
            -R2/(2*tau)-self.c-self.beta*tau)
        if not amp > 0:
            raise FloatingPointError("underflow in order-one amplitude")
        if cutoff is not None:
            vmax = math.hypot(v0, v1, v2)
            if k is not None:
                xi = M*rho
                vmax = (vmax+.5*xi)*math.exp(xi*vmax)
            if amp*vmax < cutoff:
                self.last['early'] += 1
                return 0.
        X = np.array([x[0]+_ROOT*d*(s*t0+d*z0), x[1]+_ROOT*d*(s*t1+d*z1),
                      x[2]+_ROOT*d*(s*t2+d*z2)])
        b0, b1, b2, norm = self._query(X)
        f = b0*v0+b1*v1+b2*v2
        if k is not None:
            f = math.expm1(rho*(f-.5*rho*norm*norm))/rho
        return _unit(amp*(f/M))

    def _multi(self, z, x, n, tau, cutoff):
        k, M = self.k, self.M
        # Sample the same Dirichlet law by squaring normals.
        draws = self._rng.normal(n+2)
        chi = draws**2
        if not (chi[2:] > 0).all() or chi[0]+chi[1] == 0:
            raise FloatingPointError("zero Dirichlet component")
        chi[1] += chi[0]
        s = chi[1:]/chi[1:].sum()
        logD = 0.
        if k is not None:
            ka = k*s[1:]
            gaps = _gaps(k, draws)
            remainder = k - int(gaps.sum())
            if remainder < 0:
                self.last['illegal'] += 1
                return 0.
            logD = .5*float(np.log(ka/gaps).sum())
            s[0], s[1:] = remainder/k, gaps/k
            rho = _ROOT/np.sqrt(k*gaps)
        sq = np.sqrt(s)
        sigma = math.sqrt(tau/(tau-1.))
        G = self._rng.normal(3*(n+1)).reshape(n+1, 3)
        eta = sigma*(G-sq[:, None]*(sq@G))
        R2 = float(np.einsum('ij,ij', eta, eta))
        v = eta + sq[:, None]*z
        # After division by B_n the gamma ratio is 1 for even orders.
        # For odd orders n=2l+1 its recurrence multiplies by l/(l+1/2).
        logA = (logD - R2/(2*tau) - self.c - self.beta*tau
                + n*math.log(sigma**3/(self.lam*math.sqrt(tau))))
        if n % 2:
            logA -= sum(math.log1p(.5/i) for i in range(1, n//2+1))
        if cutoff is not None and cutoff > 0.:
            limit = math.log(cutoff)
            norms = np.sqrt(np.einsum('ij,ij->i', v[1:], v[1:]))
            if k is not None:
                xi = M*rho
                bounds = np.log(norms+.5*xi)+xi*norms
            else:
                if (norms == 0).any():
                    self.last['early'] += 1
                    return 0.
                bounds = np.log(norms)
            remaining = float(bounds.sum())
            if logA+remaining < limit:
                self.last['early'] += 1
                return 0.
        else:
            limit = None
        pos = x + np.cumsum((_ROOT*sq[:-1,None])*v[:-1], axis=0)
        sign = 1.
        for i in range(n):
            b0, b1, b2, norm = self._query(pos[i])
            v0, v1, v2 = v[i+1].tolist()
            f = b0*v0+b1*v1+b2*v2
            if k is not None:
                r = float(rho[i])
                f = math.expm1(r*(f-.5*r*norm*norm))/r
            if f == 0.:
                if cutoff is not None:
                    self.last['early'] += int(i+1 < n)
                    return 0.
                sign = 0.
            else:
                if f < 0:
                    sign = -sign
                logA += math.log(abs(f)/M)
            if limit is not None and i+1 < n:
                remaining -= float(bounds[i])
                if logA+remaining < limit:
                    self.last['early'] += 1
                    return 0.
        if sign == 0:
            return 0.
        ans = sign*math.exp(logA)
        if ans == 0:
            raise FloatingPointError("underflow in signed term")
        return _unit(ans)

    def _decide(self, z, x, B, tau):
        if B <= 1:
            target = 2*self._rng.uniform()-1
            return target <= self._signed(z, x, self._order(tau), tau, abs(target))

        def flip():
            self.last['factory_inputs'] += 1
            # Algebraically equivalent to U <= B(1-W)/(2H).
            target = 2*((1+B)/B)*self._rng.uniform()-1
            if target > 1:
                self.last['factory_skips'] += 1
                return False
            return target <= -self._signed(z, x, self._order(tau), tau, abs(target))

        self.last['factories'] += 1
        m = self.m
        loggap = -m*(math.sqrt(tau-4)+math.pi*math.sqrt(3)/2) - .5*m*m - math.log1p(B)
        # Keep a slight safety margin when representing the gap in binary64.
        eps = math.exp(loggap-1.e-12)
        if 1+B == B or not 2.**-52 < eps < 1:
            raise FloatingPointError("insufficient binary64 precision for factory input or gap")
        ok = not double_coin(flip, eps, self._rng)
        self.last['factory_accepts'] += int(ok)
        return ok

    def draw(self, seed):
        self._start(seed)
        results = []
        tick, x = 0, (0., 0., 0.)
        while tick < _TICKS:
            # At most one transition can be accepted per proposal. Thus every
            # proposal in this block is consumed, even when there are retries.
            z = self.width*self._rng.normal(3*(_TICKS-tick)).reshape(-1, 3)
            if self.M == 0:
                self.last['attempts'] = self.last['direct'] = _TICKS
                return np.cumsum(z*_ROOT, axis=0)[np.array(self.dates)-1]
            passed, direct, B, tau = self._screen(z)
            for zi, skip, mass, t in zip(z[passed].tolist(), direct[passed].tolist(),
                                         B[passed].tolist(), tau[passed].tolist()):
                if not skip and not self._decide(zi, x, mass, t):
                    self.last['rejections'] += 1
                    continue
                x = (x[0]+_ROOT*zi[0], x[1]+_ROOT*zi[1], x[2]+_ROOT*zi[2])
                tick += 1
                if self.dates[len(results)] == tick:
                    results.append(x)
        return np.asarray(results)

    def accept(self, seed, z, x=(0., 0., 0.), *, stage=1):
        """One proposal at fixed standardized z. stage=2 omits the first test."""
        self._start(seed)
        z, x = _point(z), _point(x)
        if stage not in (1, 2):
            raise ValueError("stage must be 1 or 2")
        if self.M == 0:
            self.last['attempts'] = self.last['direct'] = 1
            return True
        passed, direct, B, tau = self._screen(np.asarray([z]), stage)
        if not passed[0]:
            return False
        ok = bool(direct[0]) or self._decide(z, x, float(B[0]), float(tau[0]))
        self.last['rejections'] += int(not ok)
        return bool(ok)

    def residual(self, seed, z, n, x=(0., 0., 0.)):
        """Draw W_n for fixed n and z with no early comparison."""
        self._start(seed)
        z, x, n = _point(z), _point(x), operator.index(n)
        tau = 4+sum(v*v for v in z)
        if n < 1 or self.M == 0 or not math.isfinite(tau):
            raise ValueError("need positive order and bound, finite squared radius")
        return self._signed(z, x, n, tau, None)


def setup(b, L, H, N, dates):
    """L bounds ||b||, H is unused, N=None selects the diffusion."""
    return _Sampler(b, L, H, N, dates)
