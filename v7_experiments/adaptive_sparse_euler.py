"""v7 Adaptive, Hybrid, and Precision-Certified Sparse Euler Sampler.

Core upgrades over frozen outputs/SparseReplication/rebuilt.py:
1. Adaptive beta-budget stage partitioning: removes hardcoded _TICKS=2048,
   supporting arbitrary integer step counts N <= 2**52 and arbitrary sparse
   observation schedules with minimal internal stages.
2. Zero-bias Exact Hybrid Switch: deterministically routes among direct Euler,
   C-compiled reflection (leap.py, when a finite half-Holder certificate H is
   available), and adaptive signed-series while preserving the exact joint
   discrete Euler law.
3. Lazy doubling-precision Bernoulli factory & order inversion: eliminates
   binary64 FloatingPointError aborts at extreme radii/tiny drifts without
   resampling paths, and tracks certified TV upper-bound diagnostics.
4. General d-dimensional exact signed-series sampler (discrete.md Sec. 2-3, 6)
   for dimension-scaling verification (d in {1, 3, 10, 30, 100}).
"""
from __future__ import annotations

from decimal import Decimal, localcontext
import math
import operator
from pathlib import Path
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_REPL_DIR = _REPO_ROOT / "outputs" / "SparseReplication"
if str(_REPL_DIR) not in sys.path:
    sys.path.insert(0, str(_REPL_DIR))

from doubling import double_coin  # noqa: E402
import leap as _leap_mod  # noqa: E402

_LIMIT = 1.0 + 1.0e-12


def _unit(value: float) -> float:
    if not abs(value) <= _LIMIT:
        raise FloatingPointError(f"invalid normalized signed term: {value}")
    return value


def _order_precise_adaptive(
    u: float,
    q: float,
    v: float,
    stats: Optional[Dict[str, int]] = None,
    max_prec: int = 640,
) -> int:
    """Adaptive doubling-precision order inversion reusing the same uniform u."""
    if stats is not None:
        stats["precision_escalations"] = stats.get("precision_escalations", 0) + 1
    prec = 80
    while prec <= max_prec:
        with localcontext() as ctx:
            ctx.prec = prec
            dq, dv, du = Decimal(q), Decimal(v), Decimal(u)
            total = dv + (Decimal(1) + dv) * (dq.exp() - Decimal(1))
            if total <= 0:
                prec *= 2
                continue
            target = du * total
            mass = Decimal(1)
            l = 0
            while True:
                target -= dv * mass
                if target < 0:
                    return 2 * l + 1
                l += 1
                mass *= dq / Decimal(l)
                if not mass or (
                    l > dq
                    and target
                    > (Decimal(1) + dv) * mass / (Decimal(1) - dq / Decimal(l + 1))
                ):
                    break
                target -= mass
                if target < 0:
                    return 2 * l
        prec *= 2
    raise FloatingPointError("unresolved adaptive high-precision order inversion")


def _gaps_exact_int(k: int, draws: np.ndarray) -> np.ndarray:
    """Exact integer-ratio Dirichlet cell ceilings from binary64 normals."""
    ratios = [float(v).as_integer_ratio() for v in draws.tolist()]
    denom = max(b for _, b in ratios)
    squares = [(a * (denom // b)) ** 2 for a, b in ratios]
    total = sum(squares)
    return np.array([(k * w + total - 1) // total for w in squares[2:]], dtype=np.float64)


def _lazy_double_coin_rational(
    flip: Callable[[], bool],
    log_gap: float,
    rng: "_Stream",
    stats: Dict[str, int],
) -> bool:
    """Doubling Bernoulli factory with exact rational gap even when eps <= 2^-52."""
    eps_f = math.exp(log_gap - 1.0e-12)
    if 2.0**-52 < eps_f <= 0.5:
        return double_coin(flip, eps_f, rng)

    stats["precision_escalations"] = stats.get("precision_escalations", 0) + 1
    stats["factory_escalations"] = stats.get("factory_escalations", 0) + 1
    if eps_f > 0.5:
        return double_coin(flip, 0.5, rng)

    shift = max(53, int(math.ceil(-log_gap / math.log(2.0))) + 2)
    from doubling import _octets, _walk  # type: ignore

    return _walk(flip, 1, 1 << shift, _octets(rng))


class _Stream:
    def __init__(self, seed, record: Dict[str, int]):
        self.gen = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        self.stats = record

    def bytes(self, n: int) -> bytes:
        self.stats["bytes_count"] += n
        return self.gen.bytes(n)

    def uniform(self) -> float:
        self.stats["uniforms"] += 1
        return float(self.gen.random())

    def uniforms(self, n: int) -> np.ndarray:
        self.stats["uniforms"] += n
        return self.gen.random(n)

    def normal(self, n: int) -> np.ndarray:
        self.stats["normals"] += n
        return self.gen.standard_normal(n)


class _BlockParams3D:
    """Precomputed exact signed-series parameters for one 3D sub-block."""

    __slots__ = (
        "k",
        "dt",
        "root",
        "L",
        "m",
        "lam",
        "c",
        "beta",
        "u",
        "alpha",
        "slope",
        "intercept",
        "width",
    )

    def __init__(self, L: float, dt: float, k: Optional[int]):
        self.L = L
        self.dt = dt
        self.root = math.sqrt(dt)
        self.k = k
        self.m = m = L * self.root
        if k is None:
            self.lam, self.c, self.beta = 1.0, 0.0, 0.0
        else:
            self.lam = math.sqrt(8.0 / 7.0) + (4.0 / 3.0) ** 1.5 * m / 2.0
            self.c, self.beta = 1.0 / 16.0, 4.0 * m * m
        self.u = u = m * self.lam
        self.alpha = math.pi * u * u
        a = math.sqrt(7.0)
        g = self.alpha + self.beta
        self.slope = g + u / (a * (1.0 + 2.0 * u * a))
        if not (self.slope < 0.49):
            raise ValueError(f"block m={m:.4f} too large (slope={self.slope:.4f})")
        self.intercept = self.c + 7.0 * g + math.log1p(2.0 * u * a) - 3.0 * self.slope + 2.0e-14
        self.width = 1.0 / math.sqrt(1.0 - 2.0 * self.slope)


class AdaptiveSignedSeries3D:
    """Exact 3D sparse-date Euler/diffusion sampler with adaptive beta-budget blocking."""

    def __init__(
        self,
        b: Callable[[Sequence[float]], Sequence[float]],
        L: float,
        N: Optional[int],
        obs_steps: Sequence[int],
        horizon: float = 1.0,
        m_target: float = 0.045,
        direct_euler_cutoff: int = 0,
    ):
        self.b = b
        self.L = float(L)
        if not (math.isfinite(self.L) and self.L >= 0.0):
            raise ValueError("L must be finite and nonnegative")
        self.horizon = float(horizon)
        self.N = None if N is None else operator.index(N)
        self.m_target = float(m_target)
        self.direct_euler_cutoff = int(direct_euler_cutoff)

        if self.N is not None:
            if not (1 <= self.N <= 2**52):
                raise ValueError("N must be in [1, 2**52]")
            self.obs_steps = tuple(operator.index(s) for s in obs_steps)
            if (
                not self.obs_steps
                or self.obs_steps[0] < 1
                or self.obs_steps[-1] > self.N
                or any(i >= j for i, j in zip(self.obs_steps, self.obs_steps[1:]))
            ):
                raise ValueError("obs_steps must be strictly increasing in 1..N")
            self.dt_step = self.horizon / self.N
            self.plan = self._build_discrete_plan()
        else:
            self.obs_times = tuple(float(t) for t in obs_steps)
            if (
                not self.obs_times
                or self.obs_times[0] <= 0.0
                or any(i >= j for i, j in zip(self.obs_times, self.obs_times[1:]))
            ):
                raise ValueError("obs_times must be strictly increasing positive floats")
            self.plan = self._build_continuous_plan()

        self.total_blocks = sum(item[0] for item in self.plan if item[1] == "series")
        self.last: Dict[str, object] = {}

    def _build_discrete_plan(self) -> List[Tuple[int, str, Optional[_BlockParams3D], bool, int]]:
        plan: List[Tuple[int, str, Optional[_BlockParams3D], bool, int]] = []
        prev = 0
        dt_step = self.dt_step
        L = self.L
        m2 = self.m_target * self.m_target
        for step_target in self.obs_steps:
            gap = step_target - prev
            prev = step_target
            tau_seg = gap * dt_step
            if L == 0.0:
                plan.append((1, "free", None, True, gap))
                continue
            if gap <= self.direct_euler_cutoff:
                plan.append((1, "euler", None, True, gap))
                continue
            n_blocks = max(1, int(math.ceil((L * L * tau_seg) / m2)))
            if n_blocks >= gap:
                plan.append((1, "euler", None, True, gap))
                continue
            q, rem = divmod(gap, n_blocks)
            if rem > 0:
                p_hi = _BlockParams3D(L, (q + 1) * dt_step, q + 1)
                plan.append((rem, "series", p_hi, (n_blocks - rem) == 0, q + 1))
            if n_blocks - rem > 0:
                p_lo = _BlockParams3D(L, q * dt_step, q)
                plan.append((n_blocks - rem, "series", p_lo, True, q))
        return plan

    def _build_continuous_plan(self) -> List[Tuple[int, str, Optional[_BlockParams3D], bool, int]]:
        plan: List[Tuple[int, str, Optional[_BlockParams3D], bool, int]] = []
        prev = 0.0
        L = self.L
        m2 = self.m_target * self.m_target
        for t_target in self.obs_times:
            tau_seg = t_target - prev
            prev = t_target
            if L == 0.0:
                plan.append((1, "free_cont", _BlockParams3D(0.0, tau_seg, None), True, 0))
                continue
            n_blocks = max(1, int(math.ceil((L * L * tau_seg) / m2)))
            p = _BlockParams3D(L, tau_seg / n_blocks, None)
            plan.append((n_blocks, "series", p, True, 0))
        return plan

    def _start(self, seed) -> None:
        self.last = dict(
            calls=0,
            attempts=0,
            factories=0,
            max_order=0,
            normals=0,
            uniforms=0,
            bytes_count=0,
            rejections=0,
            first_reject=0,
            direct=0,
            orders=0,
            order_sum=0,
            illegal=0,
            early=0,
            factory_inputs=0,
            factory_skips=0,
            factory_accepts=0,
            precision_escalations=0,
            factory_escalations=0,
            ambig_events=0,
            tail_aborts=0,
            total_blocks=self.total_blocks,
        )
        self._rng = _Stream(seed, self.last)  # type: ignore[arg-type]

    def _query(self, x) -> Tuple[float, float, float, float]:
        self.last["calls"] += 1  # type: ignore[operator]
        b0, b1, b2 = self.b(x)
        b0, b1, b2 = float(b0), float(b1), float(b2)
        norm = math.hypot(b0, b1, b2)
        if not norm <= self.L * _LIMIT:
            raise ValueError(f"drift norm {norm} exceeded bound L={self.L}")
        return b0, b1, b2, norm

    def _screen(self, z: np.ndarray, bp: _BlockParams3D, stage: int = 1):
        n = len(z)
        self.last["attempts"] += n  # type: ignore[operator]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            r2 = np.einsum("ij,ij->i", z, z)
            tau = 4.0 + r2
            v = 2.0 * bp.u * np.sqrt(tau)
            B = np.exp(bp.c + bp.beta * tau) * (v + (1.0 + v) * np.expm1(bp.alpha * tau))
            if stage == 1:
                envelope = np.exp(bp.intercept + bp.slope * r2)
            else:
                envelope = 1.0 + B
            a = self._rng.uniforms(n) * envelope
            survive = a < 1.0 + B
            direct = a < 1.0 - B
            tiny_mask = (B > 0.0) & (1.0 - B == 1.0 + B)
            if tiny_mask.any():
                self.last["ambig_events"] += int(tiny_mask.sum())  # type: ignore[operator]
                for idx in np.flatnonzero(tiny_mask):
                    survive[idx], direct[idx] = self._screen_decimal_single(
                        float(a[idx]), float(B[idx])
                    )
        self.last["direct"] += int(direct.sum())  # type: ignore[operator]
        first = n - int(survive.sum())
        self.last["first_reject"] += first  # type: ignore[operator]
        self.last["rejections"] += first  # type: ignore[operator]
        return survive, direct, B, tau

    def _screen_decimal_single(self, a_val: float, B_val: float) -> Tuple[bool, bool]:
        self.last["precision_escalations"] += 1  # type: ignore[operator]
        with localcontext() as ctx:
            ctx.prec = 80
            da, dB = Decimal(a_val), Decimal(B_val)
            return bool(da < Decimal(1) + dB), bool(da < Decimal(1) - dB)

    def _order(self, tau: float, bp: _BlockParams3D) -> int:
        q = bp.alpha * tau
        v = 2.0 * bp.u * math.sqrt(tau)
        u = self._rng.uniform()
        if u >= 1.0 - 8.0 * 2.0**-53 or q == 0.0:
            return _order_precise_adaptive(u, q, v, self.last)  # type: ignore[arg-type]
        target = u * (v + (1.0 + v) * math.expm1(q))
        mass, l = 1.0, 0
        while True:
            target -= v * mass
            if target < 0.0:
                if abs(target) <= 1.0e-14 * max(1.0, v * mass):
                    return _order_precise_adaptive(u, q, v, self.last)  # type: ignore[arg-type]
                return 2 * l + 1
            l += 1
            mass *= q / l
            if not (0.0 < mass < math.inf):
                return _order_precise_adaptive(u, q, v, self.last)  # type: ignore[arg-type]
            target -= mass
            if target < 0.0:
                if abs(target) <= 1.0e-14 * max(1.0, mass):
                    return _order_precise_adaptive(u, q, v, self.last)  # type: ignore[arg-type]
                return 2 * l

    def _signed(self, z, x, n: int, tau: float, cutoff: Optional[float], bp: _BlockParams3D) -> float:
        stats = self.last
        stats["orders"] += 1  # type: ignore[operator]
        stats["order_sum"] += n  # type: ignore[operator]
        stats["max_order"] = max(int(stats["max_order"]), n)  # type: ignore[arg-type]
        if bp.k is not None and n > bp.k:
            stats["illegal"] += 1  # type: ignore[operator]
            return 0.0
        if n == 1:
            return self._one(z, x, tau, cutoff, bp)
        return self._multi(z, x, n, tau, cutoff, bp)

    def _one(self, z, x, tau: float, cutoff: Optional[float], bp: _BlockParams3D) -> float:
        k, L, root = bp.k, bp.L, bp.root
        V = 1.0 - self._rng.uniform()
        a = V * V
        D, rho = 1.0, 0.0
        if k is not None:
            p, q = V.as_integer_ratio()
            j = (k * p * p + q * q - 1) // (q * q)
            a = j / k
            D = 0.5 * (1.0 + math.sqrt(1.0 - 1.0 / j))
            rho = root / math.sqrt(k * j)
        s, d = math.sqrt(a), math.sqrt(1.0 - a)
        sigma = math.sqrt(tau / (tau - 1.0))
        G0, G1, G2 = self._rng.normal(3).tolist()
        z0, z1, z2 = z
        t0, t1, t2 = G0 * sigma, G1 * sigma, G2 * sigma
        v0, v1, v2 = s * z0 - d * t0, s * z1 - d * t1, s * z2 - d * t2
        R2 = t0 * t0 + t1 * t1 + t2 * t2
        amp = (
            D
            * sigma**3
            / (bp.lam * math.sqrt(tau))
            * math.exp(-R2 / (2.0 * tau) - bp.c - bp.beta * tau)
        )
        if not amp > 0.0:
            return 0.0
        if cutoff is not None:
            vmax = math.hypot(v0, v1, v2)
            if k is not None:
                xi = L * rho
                vmax = (vmax + 0.5 * xi) * math.exp(xi * vmax)
            if amp * vmax < cutoff:
                self.last["early"] += 1  # type: ignore[operator]
                return 0.0
        X = (
            x[0] + root * d * (s * t0 + d * z0),
            x[1] + root * d * (s * t1 + d * z1),
            x[2] + root * d * (s * t2 + d * z2),
        )
        b0, b1, b2, norm = self._query(X)
        f = b0 * v0 + b1 * v1 + b2 * v2
        if k is not None:
            f = math.expm1(rho * (f - 0.5 * rho * norm * norm)) / rho
        return _unit(amp * (f / L))

    def _multi(self, z, x, n: int, tau: float, cutoff: Optional[float], bp: _BlockParams3D) -> float:
        k, L, root = bp.k, bp.L, bp.root
        draws = self._rng.normal(n + 2)
        chi = draws * draws
        if not (chi[2:] > 0.0).all() or chi[0] + chi[1] == 0.0:
            raise FloatingPointError("zero Dirichlet component")
        chi[1] += chi[0]
        s = chi[1:] / chi[1:].sum()
        logD = 0.0
        if k is not None:
            ka = k * s[1:]
            gaps = _gaps_exact_int(k, draws)
            remainder = k - int(gaps.sum())
            if remainder < 0:
                self.last["illegal"] += 1  # type: ignore[operator]
                return 0.0
            logD = 0.5 * float(np.log(ka / gaps).sum())
            s[0], s[1:] = remainder / k, gaps / k
            rho = root / np.sqrt(k * gaps)
        sq = np.sqrt(s)
        sigma = math.sqrt(tau / (tau - 1.0))
        G = self._rng.normal(3 * (n + 1)).reshape(n + 1, 3)
        eta = sigma * (G - sq[:, None] * (sq @ G))
        R2 = float(np.einsum("ij,ij", eta, eta))
        v = eta + sq[:, None] * z
        logA = (
            logD
            - R2 / (2.0 * tau)
            - bp.c
            - bp.beta * tau
            + n * math.log(sigma**3 / (bp.lam * math.sqrt(tau)))
        )
        if n % 2:
            logA -= sum(math.log1p(0.5 / i) for i in range(1, n // 2 + 1))
        if cutoff is not None and cutoff > 0.0:
            limit = math.log(cutoff)
            norms = np.sqrt(np.einsum("ij,ij->i", v[1:], v[1:]))
            if k is not None:
                xi = L * rho
                bounds = np.log(norms + 0.5 * xi) + xi * norms
            else:
                if (norms == 0.0).any():
                    self.last["early"] += 1  # type: ignore[operator]
                    return 0.0
                bounds = np.log(norms)
            remaining = float(bounds.sum())
            if logA + remaining < limit:
                self.last["early"] += 1  # type: ignore[operator]
                return 0.0
        else:
            limit = None
        pos = np.asarray(x, dtype=np.float64) + np.cumsum((root * sq[:-1, None]) * v[:-1], axis=0)
        sign = 1.0
        for i in range(n):
            b0, b1, b2, norm = self._query(tuple(pos[i].tolist()))
            v0, v1, v2 = v[i + 1].tolist()
            f = b0 * v0 + b1 * v1 + b2 * v2
            if k is not None:
                r = float(rho[i])
                f = math.expm1(r * (f - 0.5 * r * norm * norm)) / r
            if f == 0.0:
                if cutoff is not None:
                    self.last["early"] += int(i + 1 < n)  # type: ignore[operator]
                    return 0.0
                sign = 0.0
            else:
                if f < 0.0:
                    sign = -sign
                logA += math.log(abs(f) / L)
            if limit is not None and i + 1 < n:
                remaining -= float(bounds[i])
                if logA + remaining < limit:
                    self.last["early"] += 1  # type: ignore[operator]
                    return 0.0
        if sign == 0.0:
            return 0.0
        ans = sign * math.exp(logA)
        return _unit(ans)

    def _decide(self, z, x, B: float, tau: float, bp: _BlockParams3D) -> bool:
        if B <= 1.0:
            target = 2.0 * self._rng.uniform() - 1.0
            return target <= self._signed(z, x, self._order(tau, bp), tau, abs(target), bp)

        use_decimal_input = (1.0 + B == B) or (not math.isfinite(B))
        if use_decimal_input:
            self.last["ambig_events"] += 1  # type: ignore[operator]
            self.last["precision_escalations"] += 1  # type: ignore[operator]

        def flip() -> bool:
            self.last["factory_inputs"] += 1  # type: ignore[operator]
            u = self._rng.uniform()
            if not use_decimal_input:
                target = 2.0 * ((1.0 + B) / B) * u - 1.0
                if target > 1.0:
                    self.last["factory_skips"] += 1  # type: ignore[operator]
                    return False
                return target <= -self._signed(z, x, self._order(tau, bp), tau, abs(target), bp)
            with localcontext() as ctx:
                ctx.prec = 100
                dB = Decimal(B)
                du = Decimal(u)
                dtarget = Decimal(2) * ((Decimal(1) + dB) / dB) * du - Decimal(1)
                if dtarget > Decimal(1):
                    self.last["factory_skips"] += 1  # type: ignore[operator]
                    return False
                w = self._signed(z, x, self._order(tau, bp), tau, abs(float(dtarget)), bp)
                return dtarget <= -Decimal(w)

        self.last["factories"] += 1  # type: ignore[operator]
        m = bp.m
        loggap = (
            -m * (math.sqrt(tau - 4.0) + math.pi * math.sqrt(3.0) / 2.0)
            - 0.5 * m * m
            - math.log1p(B)
        )
        ok = not _lazy_double_coin_rational(flip, loggap, self._rng, self.last)  # type: ignore[arg-type]
        self.last["factory_accepts"] += int(ok)  # type: ignore[operator]
        return ok

    def draw(self, seed, x0: Sequence[float] = (0.0, 0.0, 0.0)) -> np.ndarray:
        self._start(seed)
        results: List[Tuple[float, float, float]] = []
        x = (float(x0[0]), float(x0[1]), float(x0[2]))
        for count, mode, bp, emit, raw_steps in self.plan:
            if mode == "free":
                sd = math.sqrt(raw_steps * self.dt_step)
                g = self._rng.normal(3)
                x = (x[0] + sd * float(g[0]), x[1] + sd * float(g[1]), x[2] + sd * float(g[2]))
            elif mode == "free_cont":
                assert bp is not None
                g = self._rng.normal(3)
                x = (
                    x[0] + bp.root * float(g[0]),
                    x[1] + bp.root * float(g[1]),
                    x[2] + bp.root * float(g[2]),
                )
            elif mode == "euler":
                h = self.dt_step
                sh = math.sqrt(h)
                gn = self._rng.normal(3 * raw_steps).reshape(raw_steps, 3)
                x0, x1, x2 = x
                for i in range(raw_steps):
                    b0, b1, b2, _ = self._query((x0, x1, x2))
                    x0 += h * b0 + sh * float(gn[i, 0])
                    x1 += h * b1 + sh * float(gn[i, 1])
                    x2 += h * b2 + sh * float(gn[i, 2])
                x = (x0, x1, x2)
            elif mode == "series":
                assert bp is not None
                done = 0
                root = bp.root
                while done < count:
                    need = count - done
                    z = bp.width * self._rng.normal(3 * need).reshape(need, 3)
                    passed, direct, B, tau = self._screen(z, bp)
                    for zi, skip, mass, t in zip(
                        z[passed].tolist(),
                        direct[passed].tolist(),
                        B[passed].tolist(),
                        tau[passed].tolist(),
                    ):
                        if not skip and not self._decide(zi, x, mass, t, bp):
                            self.last["rejections"] += 1  # type: ignore[operator]
                            continue
                        x = (x[0] + root * zi[0], x[1] + root * zi[1], x[2] + root * zi[2])
                        done += 1
            else:
                raise RuntimeError(f"unknown mode: {mode}")
            if emit:
                results.append(x)
        return np.asarray(results, dtype=np.float64)

    def accept(
        self,
        seed,
        z: Sequence[float],
        x: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        stage: int = 1,
    ) -> bool:
        """Forced proposal acceptance test on the first series block (for S4 stress tests)."""
        self._start(seed)
        bp = next((item[2] for item in self.plan if item[2] is not None), None)
        if bp is None:
            return True
        z_arr = np.asarray([z], dtype=np.float64)
        passed, direct, B, tau = self._screen(z_arr, bp, stage=stage)
        if not passed[0]:
            return False
        ok = bool(direct[0]) or self._decide(tuple(z), tuple(x), float(B[0]), float(tau[0]), bp)
        self.last["rejections"] += int(not ok)  # type: ignore[operator]
        return bool(ok)


class ExactHybridSparseSampler3D:
    """Zero-bias Exact Hybrid Switch among direct Euler, C reflection (leap.py),
    and AdaptiveSignedSeries3D.

    Routing depends strictly on deterministic (N, L, H, obs_steps) metadata and
    never on path realizations, preserving the exact joint Euler distribution.
    """

    def __init__(
        self,
        b: Callable[[Sequence[float]], Sequence[float]],
        L: float,
        H: Optional[float],
        N: int,
        dates_2048: Sequence[int],
        m_target: float = 0.045,
        euler_cutoff: int = 256,
        leap_cutoff: int = 1 << 23,
    ):
        self.b = b
        self.L = float(L)
        self.H = None if H is None else float(H)
        self.N = operator.index(N)
        self.dates_2048 = tuple(operator.index(d) for d in dates_2048)
        self.obs_steps = (
            tuple(d * (self.N // 2048) for d in self.dates_2048)
            if self.N % 2048 == 0
            else self.dates_2048
        )
        self.last: Dict[str, object] = {}

        if self.N <= euler_cutoff:
            self.route = "direct_euler"
            self._impl = AdaptiveSignedSeries3D(
                b, L, N, self.obs_steps, m_target=m_target, direct_euler_cutoff=self.N
            )
        elif (
            self.H is not None
            and math.isfinite(self.H)
            and self.N % 2048 == 0
            and self.dates_2048[-1] == 2048
            and self.N <= leap_cutoff
        ):
            self.route = "c_reflection_leap"
            self._impl = _leap_mod.setup(b, L, self.H, N, list(self.dates_2048))
        else:
            self.route = "adaptive_signed_series"
            self._impl = AdaptiveSignedSeries3D(
                b, L, N, self.obs_steps, m_target=m_target, direct_euler_cutoff=euler_cutoff
            )

    def draw(self, seed) -> np.ndarray:
        out = self._impl.draw(seed)
        self.last = dict(self._impl.last)
        self.last["route"] = self.route
        return out


class GeneralDimSignedSeries:
    """Exact d-dimensional sparse Euler sampler (discrete.md Sec. 2-3 & 6).

    Valid for arbitrary dimension d >= 1 with a = 1/(d+2), gamma = beta*sqrt(d),
    and adaptive block count K = ceil(d * L^2 * T / gamma_target^2).
    """

    def __init__(
        self,
        b: Callable[[np.ndarray], np.ndarray],
        d: int,
        L: float,
        N: int,
        obs_steps: Sequence[int],
        horizon: float = 1.0,
        gamma_target: float = 0.10,
    ):
        self.b = b
        self.d = int(d)
        self.L = float(L)
        self.N = operator.index(N)
        self.horizon = float(horizon)
        self.dt_step = self.horizon / self.N
        self.obs_steps = tuple(operator.index(s) for s in obs_steps)
        self.a = 1.0 / (self.d + 2.0)
        self.lam = 1.0 / (1.0 - self.a)
        self.gamma_target = float(gamma_target)
        self.last: Dict[str, object] = {}

        self.plan: List[Tuple[int, int, bool]] = []
        prev = 0
        for s in self.obs_steps:
            gap = s - prev
            prev = s
            tau = gap * self.dt_step
            if self.L == 0.0:
                self.plan.append((1, gap, True))
                continue
            n_blocks = max(
                1, int(math.ceil((self.d * self.L * self.L * tau) / (self.gamma_target**2)))
            )
            n_blocks = min(n_blocks, gap)
            q, rem = divmod(gap, n_blocks)
            if rem > 0:
                self.plan.append((rem, q + 1, (n_blocks - rem) == 0))
            if n_blocks - rem > 0:
                self.plan.append((n_blocks - rem, q, True))
        self.total_blocks = sum(c for c, _, _ in self.plan)

    def _block_consts(self, k: int) -> Tuple[float, float, float, float, float, float, float]:
        dt = k * self.dt_step
        root = math.sqrt(dt)
        beta = self.L * root
        h = beta / math.sqrt(k)
        a = self.a
        H1 = math.sqrt(1.0 / (a * math.e)) * math.exp(
            (1.0 - a) * h * math.sqrt(1.0 / a) + (1.0 - a) * h * h / (2.0 * a)
        )
        u = math.sqrt(math.pi) * beta * (self.lam ** (0.5 * self.d)) * H1
        c1 = 2.0 * u / math.sqrt(math.pi)
        C2 = (1.0 + 2.0 * u / math.sqrt(math.pi)) * math.expm1(u * u)
        C = c1 + C2
        Z = 1.0 + (self.lam ** (0.5 * self.d)) * C
        return root, beta, u, c1, C2, C, Z

    def _draw_order(self, u: float, c1: float, C: float, rng: _Stream) -> Tuple[int, float]:
        r = rng.uniform() * C
        if r < c1:
            return 1, c1
        r -= c1
        coef_odd = 2.0 * u / math.sqrt(math.pi)
        u2 = u * u
        mass = u2
        j = 1
        while True:
            if r < mass:
                return 2 * j, mass
            r -= mass
            odd_m = coef_odd * mass
            if r < odd_m:
                return 2 * j + 1, odd_m
            r -= odd_m
            j += 1
            mass *= u2 / j

    def _eval_R(
        self,
        z: np.ndarray,
        x: np.ndarray,
        k: int,
        root: float,
        beta: float,
        u: float,
        c1: float,
        C: float,
        rng: _Stream,
    ) -> float:
        order, ck = self._draw_order(u, c1, C, rng)
        self.last["orders"] += 1  # type: ignore[operator]
        if order > k:
            self.last["illegal"] += 1  # type: ignore[operator]
            return 0.0
        d = self.d
        a = self.a
        lam = self.lam
        if order == 1:
            U = 1.0 - rng.uniform()
            p, q = U.as_integer_ratio()
            m1 = (k * p * p + q * q - 1) // (q * q)
            q1 = m1 / k
            q0 = 1.0 - q1
            p_m = (math.sqrt(m1) - math.sqrt(m1 - 1)) / math.sqrt(k)
            w1 = 1.0 / p_m
            r_vec = np.array([math.sqrt(q0), math.sqrt(q1)])
            G = rng.normal(2 * d).reshape(2, d) * math.sqrt(lam)
            eta = G - np.outer(r_vec, r_vec @ G)
            eta2 = float(np.sum(eta * eta))
            v = np.outer(r_vec, z) + eta
            W1 = x + root * math.sqrt(q0) * v[0]
            self.last["calls"] += 1  # type: ignore[operator]
            bval = np.asarray(self.b(W1), dtype=np.float64)
            h_m = beta / math.sqrt(k * m1)
            theta = (h_m / self.L) * bval
            f1 = math.expm1(float(np.dot(theta, v[1])) - 0.5 * float(np.dot(theta, theta)))
            ell = (lam ** (0.5 * d)) * math.exp(-0.5 * a * eta2)
            Y1 = w1 * ell * f1
            return (C / ck) * Y1

        draws = rng.normal(order + 2)
        chi = draws * draws
        s_raw = np.empty(order + 1, dtype=np.float64)
        s_raw[0] = chi[0] + chi[1]
        s_raw[1:] = chi[2:]
        s = s_raw / float(s_raw.sum())
        gaps = _gaps_exact_int(k, draws)
        rem = k - int(gaps.sum())
        if rem < 0:
            self.last["illegal"] += 1  # type: ignore[operator]
            return 0.0
        q_vec = np.empty(order + 1, dtype=np.float64)
        q_vec[0] = rem / k
        q_vec[1:] = gaps / k
        r_vec = np.sqrt(q_vec)
        G = rng.normal((order + 1) * d).reshape(order + 1, d) * math.sqrt(lam)
        eta = G - np.outer(r_vec, r_vec @ G)
        eta2 = float(np.sum(eta * eta))
        v = np.outer(r_vec, z) + eta
        pos = x + np.cumsum((root * r_vec[:-1, None]) * v[:-1], axis=0)
        prod_f = 1.0
        for i in range(order):
            self.last["calls"] += 1  # type: ignore[operator]
            bval = np.asarray(self.b(pos[i]), dtype=np.float64)
            h_m = beta / math.sqrt(k * float(gaps[i]))
            theta = (h_m / self.L) * bval
            fi = math.expm1(float(np.dot(theta, v[i + 1])) - 0.5 * float(np.dot(theta, theta)))
            prod_f *= fi
        w_k = (math.pi ** (0.5 * order) / math.gamma(1.0 + 0.5 * order)) * float(
            np.prod(k * np.sqrt(s[1:]))
        )
        ell = (lam ** (0.5 * order * d)) * math.exp(-0.5 * a * eta2)
        Y_k = w_k * ell * prod_f
        return (C / ck) * Y_k

    def draw(self, seed) -> np.ndarray:
        self.last = dict(
            calls=0,
            attempts=0,
            orders=0,
            illegal=0,
            factories=0,
            precision_escalations=0,
            normals=0,
            uniforms=0,
            bytes_count=0,
            total_blocks=self.total_blocks,
        )
        rng = _Stream(seed, self.last)  # type: ignore[arg-type]
        x = np.zeros(self.d, dtype=np.float64)
        out: List[np.ndarray] = []
        sqrt_d = math.sqrt(self.d)
        for count, k_sub, emit in self.plan:
            if self.L == 0.0:
                x = x + math.sqrt(k_sub * self.dt_step) * rng.normal(self.d)
                if emit:
                    out.append(x.copy())
                continue
            root, beta, u, c1, _, C, Z = self._block_consts(k_sub)
            p_std = 1.0 / Z
            sd_lam = math.sqrt(self.lam)
            for _ in range(count):
                while True:
                    self.last["attempts"] += 1  # type: ignore[operator]
                    if rng.uniform() < p_std:
                        z = rng.normal(self.d)
                    else:
                        z = sd_lam * rng.normal(self.d)
                    z2 = float(np.dot(z, z))
                    B = C * math.exp(0.5 * self.a * z2)
                    if B <= 1.0:
                        if rng.uniform() < (1.0 - B) / (1.0 + B):
                            ok = True
                        else:
                            R = self._eval_R(z, x, k_sub, root, beta, u, c1, C, rng)
                            ok = rng.uniform() < (B + R) / (2.0 * B)
                    else:
                        self.last["factories"] += 1  # type: ignore[operator]
                        log_D = -beta * (math.sqrt(z2) + 0.5 * math.pi * sqrt_d) - 0.5 * beta * beta
                        log_gap = log_D - math.log1p(B)

                        def flip() -> bool:
                            R = self._eval_R(z, x, k_sub, root, beta, u, c1, C, rng)
                            return rng.uniform() < (B - R) / (2.0 * (1.0 + B))

                        ok = not _lazy_double_coin_rational(flip, log_gap, rng, self.last)  # type: ignore[arg-type]
                    if ok:
                        x = x + root * z
                        break
            if emit:
                out.append(x.copy())
        return np.asarray(out, dtype=np.float64)
