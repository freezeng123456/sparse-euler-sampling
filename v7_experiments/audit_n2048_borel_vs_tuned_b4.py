"""Audit Round 25: N=2048 BorelSwitch (H=inf) — v7_stripped vs Tuned B4_rebuilt.

Tests whether v7_stripped's sole remaining N=2048 wall-clock win (1.06x over default B4_rebuilt
at 50 us/call on BorelSwitch) survives when B4_rebuilt's hardcoded _TICKS=2048 is tuned to
coarser exact block counts T in {2048, 1024, 512, 256, 128} (still 100% exact for N=2048,
k = 2048 // T steps/block, dates aligned at {T/4, T/2, 3T/4, T}), and also compares against
m_target-tuned v7_stripped across 0 us, 50 us, and 200 us/call.

Single-thread pinned (OMP/OPENBLAS/VECLIB/MKL/NUMEXPR=1), R=5 randomized interleaved rounds,
_PoisonLeap enforced (assert poison_leap_calls == 0), plus exactness verification against
direct exact B1_euler (n=256 paths, Energy Distance permutation test).
"""
from __future__ import annotations

import os

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_k] = "1"

import json
import math
import operator
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPL = ROOT / "outputs" / "SparseReplication"
V7_DIR = ROOT / "v7_experiments"

for _p in (str(V7_DIR), str(REPL)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import leap as _leap  # noqa: E402
import rebuilt as _rebuilt  # noqa: E402
from adaptive_sparse_euler import AdaptiveSignedSeries3D  # noqa: E402

N_STEPS = 2048
L_BOREL = 1.2
OBS_DATES = (512, 1024, 1536, 2048)
BASE_SEED = 2026121625


def _borel_switch(x: Sequence[float]) -> Tuple[float, float, float]:
    s3 = L_BOREL / math.sqrt(3.0)
    b0 = s3 if float(x[1]) >= 0.0 else -s3
    b1 = -s3 if float(x[0]) >= 0.0 else s3
    b2 = s3 if math.sin(3.0 * float(x[2])) >= 0.0 else -s3
    return (b0, b1, b2)


def _wrap_busy_wait(b: Callable, us_per_call: float) -> Callable:
    delay_s = us_per_call * 1e-6

    def wrapped(x):
        t0 = time.perf_counter()
        res = b(x)
        target = t0 + delay_s
        while time.perf_counter() < target:
            pass
        return res

    return wrapped


class TunedB4Sampler(_rebuilt._Sampler):
    """Exact same B4_rebuilt algorithm with parameterized block count T (divisor of N=2048)."""

    def __init__(self, b: Callable, L: float, N: int, obs_steps: Sequence[int], ticks: int):
        assert N % ticks == 0, f"N={N} must be divisible by ticks={ticks}"
        k = N // ticks
        assert all(s % k == 0 for s in obs_steps), f"obs_steps={obs_steps} not aligned to k={k}"
        self._ticks = int(ticks)
        self._dt = 1.0 / self._ticks
        self._root = math.sqrt(self._dt)
        self.b = b
        self.M = M = float(L)
        self.dates = tuple(int(s // k) for s in obs_steps)
        self.m = m = self._root * M
        self.k = int(k)
        self.lam = math.sqrt(8.0 / 7.0) + (4.0 / 3.0) ** 1.5 * m / 2.0
        self.c, self.beta = 1.0 / 16.0, 4.0 * m * m
        self.u = u = m * self.lam
        self.alpha = math.pi * u * u
        a = math.sqrt(7.0)
        g = self.alpha + self.beta
        self.slope = g + u / (a * (1.0 + 2.0 * u * a))
        if 1.0 - 2.0 * self.slope <= 0.0:
            raise ValueError(f"Envelope invalid for ticks={ticks}, m={m:.4f}, slope={self.slope:.4f}")
        self.intercept = self.c + 7.0 * g + math.log1p(2.0 * u * a) - 3.0 * self.slope + 2.0e-14
        self.width = 1.0 / math.sqrt(1.0 - 2.0 * self.slope)
        self.last = {}

    def _one(self, z, x, tau, cutoff):
        k, M, root = self.k, self.M, self._root
        V = 1.0 - self._rng.uniform()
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
        amp = D * sigma**3 / (self.lam * math.sqrt(tau)) * math.exp(
            -R2 / (2.0 * tau) - self.c - self.beta * tau
        )
        if cutoff is not None:
            vmax = math.hypot(v0, v1, v2)
            xi = M * rho
            vmax = (vmax + 0.5 * xi) * math.exp(xi * vmax)
            if amp * vmax < cutoff:
                self.last["early"] += 1
                return 0.0
        X = np.array([
            x[0] + root * d * (s * t0 + d * z0),
            x[1] + root * d * (s * t1 + d * z1),
            x[2] + root * d * (s * t2 + d * z2),
        ])
        b0, b1, b2, norm = self._query(X)
        f = b0 * v0 + b1 * v1 + b2 * v2
        f = math.expm1(rho * (f - 0.5 * rho * norm * norm)) / rho
        return _rebuilt._unit(amp * (f / M))

    def _multi(self, z, x, n, tau, cutoff):
        k, M, root = self.k, self.M, self._root
        draws = self._rng.normal(n + 2)
        chi = draws**2
        if not (chi[2:] > 0).all() or chi[0] + chi[1] == 0:
            raise FloatingPointError("zero Dirichlet component")
        chi[1] += chi[0]
        s = chi[1:] / chi[1:].sum()
        ka = k * s[1:]
        gaps = _rebuilt._gaps(k, draws)
        remainder = k - int(gaps.sum())
        if remainder < 0:
            self.last["illegal"] += 1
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
            logD - R2 / (2.0 * tau) - self.c - self.beta * tau
            + n * math.log(sigma**3 / (self.lam * math.sqrt(tau)))
        )
        if n % 2:
            logA -= sum(math.log1p(0.5 / i) for i in range(1, n // 2 + 1))
        if cutoff is not None and cutoff > 0.0:
            limit = math.log(cutoff)
            norms = np.sqrt(np.einsum("ij,ij->i", v[1:], v[1:]))
            xi = M * rho
            bounds = np.log(norms + 0.5 * xi) + xi * norms
            remaining = float(bounds.sum())
            if logA + remaining < limit:
                self.last["early"] += 1
                return 0.0
        else:
            limit = None
        pos = x + np.cumsum((root * sq[:-1, None]) * v[:-1], axis=0)
        sign = 1.0
        for i in range(n):
            b0, b1, b2, norm = self._query(pos[i])
            v0, v1, v2 = v[i + 1].tolist()
            f = b0 * v0 + b1 * v1 + b2 * v2
            r = float(rho[i])
            f = math.expm1(r * (f - 0.5 * r * norm * norm)) / r
            if f == 0.0:
                if cutoff is not None:
                    self.last["early"] += int(i + 1 < n)
                    return 0.0
                sign = 0.0
            else:
                if f < 0:
                    sign = -sign
                logA += math.log(abs(f) / M)
            if limit is not None and i + 1 < n:
                remaining -= float(bounds[i])
                if logA + remaining < limit:
                    self.last["early"] += 1
                    return 0.0
        if sign == 0:
            return 0.0
        ans = sign * math.exp(logA)
        if ans == 0:
            raise FloatingPointError("underflow in signed term")
        return _rebuilt._unit(ans)

    def draw(self, seed):
        self._start(seed)
        results = []
        tick, x = 0, (0.0, 0.0, 0.0)
        ticks, root = self._ticks, self._root
        while tick < ticks:
            z = self.width * self._rng.normal(3 * (ticks - tick)).reshape(-1, 3)
            passed, direct, B, tau = self._screen(z)
            for zi, skip, mass, t in zip(
                z[passed].tolist(),
                direct[passed].tolist(),
                B[passed].tolist(),
                tau[passed].tolist(),
            ):
                if not skip and not self._decide(zi, x, mass, t):
                    self.last["rejections"] += 1
                    continue
                x = (x[0] + root * zi[0], x[1] + root * zi[1], x[2] + root * zi[2])
                tick += 1
                if self.dates[len(results)] == tick:
                    results.append(x)
        return np.asarray(results)


def _euler_borel_batch(n_paths: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dt = 1.0 / N_STEPS
    sdt = math.sqrt(dt)
    s3 = L_BOREL / math.sqrt(3.0)
    X = np.zeros((n_paths, 3), dtype=np.float64)
    out = np.empty((n_paths, len(OBS_DATES), 3), dtype=np.float64)
    obs_set = {s: i for i, s in enumerate(OBS_DATES)}
    for step in range(1, N_STEPS + 1):
        b0 = np.where(X[:, 1] >= 0.0, s3, -s3)
        b1 = np.where(X[:, 0] >= 0.0, -s3, s3)
        b2 = np.where(np.sin(3.0 * X[:, 2]) >= 0.0, s3, -s3)
        dW = rng.standard_normal((n_paths, 3)) * sdt
        X[:, 0] += b0 * dt + dW[:, 0]
        X[:, 1] += b1 * dt + dW[:, 1]
        X[:, 2] += b2 * dt + dW[:, 2]
        if step in obs_set:
            out[:, obs_set[step], :] = X
    return out


def _energy_perm_p(X: np.ndarray, Y: np.ndarray, n_perm: int = 300, seed: int = 999) -> Tuple[float, float]:
    n, m = X.shape[0], Y.shape[0]
    Z = np.vstack([X.reshape(n, -1), Y.reshape(m, -1)])
    sq = np.sum(Z * Z, axis=1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T), 0.0))

    def _stat(ix, iy):
        return float(max(
            0.0,
            2.0 * D[np.ix_(ix, iy)].mean()
            - D[np.ix_(ix, ix)].sum() / max(n * (n - 1), 1)
            - D[np.ix_(iy, iy)].sum() / max(m * (m - 1), 1),
        ))

    obs = _stat(np.arange(n), np.arange(n, n + m))
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(n + m)
        if _stat(perm[:n], perm[n:]) >= obs - 1e-15:
            ge += 1
    return obs, float((ge + 1) / (n_perm + 1))


def _summarize(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    p10, q25, med, q75, p90 = np.percentile(arr, [10, 25, 50, 75, 90])
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {
        "n": int(arr.size),
        "median": float(med),
        "mean": mean,
        "std": std,
        "cv_pct": float(100.0 * std / mean) if mean > 0 else 0.0,
        "p10": float(p10),
        "p90": float(p90),
    }


def build_configs() -> List[Tuple[str, Callable[[Callable], Any], Dict[str, Any]]]:
    cfgs = []
    # B4_rebuilt exact sweep over divisors of 2048
    for T in (2048, 1024, 512, 256, 128):
        m_val = L_BOREL / math.sqrt(T)
        if T == 2048:
            cfgs.append((
                "B4_default_T2048",
                lambda bf: _rebuilt.setup(bf, L_BOREL, None, N_STEPS, list(OBS_DATES)),
                {"family": "B4", "T": T, "k": N_STEPS // T, "m": round(m_val, 5)},
            ))
        else:
            # Verify envelope validity first
            try:
                _ = TunedB4Sampler(_borel_switch, L_BOREL, N_STEPS, OBS_DATES, ticks=T)
            except ValueError:
                continue
            cfgs.append((
                f"B4_tuned_T{T}",
                (lambda ticks: (lambda bf: TunedB4Sampler(bf, L_BOREL, N_STEPS, OBS_DATES, ticks=ticks)))(T),
                {"family": "B4", "T": T, "k": N_STEPS // T, "m": round(m_val, 5)},
            ))
    # v7_stripped default & tuned m_target sweep
    for mt in (0.030, 0.045, 0.060, 0.080):
        name = "v7_default_m045" if abs(mt - 0.045) < 1e-9 else f"v7_tuned_m{int(round(mt*1000)):03d}"
        cfgs.append((
            name,
            (lambda m_t: (lambda bf: AdaptiveSignedSeries3D(bf, L_BOREL, N_STEPS, list(OBS_DATES), m_target=m_t, direct_euler_cutoff=0)))(mt),
            {"family": "v7", "m_target": mt},
        ))
    return cfgs


def run_regime(us_per_call: float, n_rounds: int, n_paths_per_round: int) -> Dict[str, Any]:
    b_fn = _borel_switch if us_per_call == 0.0 else _wrap_busy_wait(_borel_switch, us_per_call)
    cfgs = build_configs()
    rng = random.Random(BASE_SEED + int(us_per_call * 100))

    poison_leap_calls = 0
    orig_leap_setup = _leap.setup

    def _poison_leap(*args, **kwargs):
        nonlocal poison_leap_calls
        poison_leap_calls += 1
        raise RuntimeError("POISON_LEAP_CALLED")

    samplers: Dict[str, Any] = {}
    meta: Dict[str, Dict[str, Any]] = {}
    for name, ctor, info in cfgs:
        if info["family"] == "v7":
            _leap.setup = _poison_leap
        try:
            sm = ctor(b_fn)
            w = np.asarray(sm.draw(BASE_SEED + 777), dtype=np.float64)
            assert w.shape == (4, 3) and np.isfinite(w).all()
            samplers[name] = sm
            info_copy = dict(info)
            if info["family"] == "v7":
                info_copy["n_blocks"] = int(len(sm.block_steps)) if hasattr(sm, "block_steps") else None
            meta[name] = info_copy
        finally:
            _leap.setup = orig_leap_setup

    walls: Dict[str, List[float]] = {name: [] for name, _, _ in cfgs}
    cpus: Dict[str, List[float]] = {name: [] for name, _, _ in cfgs}
    calls: Dict[str, List[float]] = {name: [] for name, _, _ in cfgs}
    attempts: Dict[str, List[float]] = {name: [] for name, _, _ in cfgs}
    factories: Dict[str, List[float]] = {name: [] for name, _, _ in cfgs}
    round_meds: Dict[str, List[float]] = {name: [] for name, _, _ in cfgs}

    for r in range(n_rounds):
        order = [name for name, _, _ in cfgs]
        rng.shuffle(order)
        for name in order:
            if meta[name]["family"] == "v7":
                _leap.setup = _poison_leap
            rw = []
            try:
                for p in range(n_paths_per_round):
                    seed = BASE_SEED + 100000 + r * 1000 + p
                    t0 = time.perf_counter()
                    c0 = time.process_time()
                    x = np.asarray(samplers[name].draw(seed), dtype=np.float64)
                    dw = (time.perf_counter() - t0) * 1e3
                    dc = (time.process_time() - c0) * 1e3
                    assert x.shape == (4, 3) and np.isfinite(x).all()
                    rw.append(dw)
                    walls[name].append(dw)
                    cpus[name].append(dc)
                    calls[name].append(float(samplers[name].last.get("calls", -1)))
                    attempts[name].append(float(samplers[name].last.get("attempts", -1)))
                    factories[name].append(float(samplers[name].last.get("factories", 0)))
            finally:
                _leap.setup = orig_leap_setup
            round_meds[name].append(float(np.median(rw)))

    assert poison_leap_calls == 0
    methods_out: Dict[str, Any] = {}
    for name, _, _ in cfgs:
        methods_out[name] = {
            "meta": meta[name],
            "wall_ms": _summarize(walls[name]),
            "cpu_ms": _summarize(cpus[name]),
            "cpu_over_wall": float(sum(cpus[name]) / sum(walls[name])),
            "calls": _summarize(calls[name]),
            "attempts_mean": float(np.mean(attempts[name])),
            "factories_mean": float(np.mean(factories[name])),
            "round_medians_ms": round_meds[name],
        }
        w = methods_out[name]["wall_ms"]
        cl = methods_out[name]["calls"]
        print(
            f"[{us_per_call:3.0f}us] {name:17s} | med={w['median']:7.3f}ms mean={w['mean']:7.3f}ms "
            f"CV={w['cv_pct']:4.1f}% | calls={cl['mean']:5.1f} att={methods_out[name]['attempts_mean']:6.1f} "
            f"fac={methods_out[name]['factories_mean']:4.2f}",
            flush=True,
        )

    best_b4 = min(
        (n for n in methods_out if meta[n]["family"] == "B4"),
        key=lambda n: methods_out[n]["wall_ms"]["median"],
    )
    best_v7 = min(
        (n for n in methods_out if meta[n]["family"] == "v7"),
        key=lambda n: methods_out[n]["wall_ms"]["median"],
    )
    b4_med = methods_out[best_b4]["wall_ms"]["median"]
    v7_def_med = methods_out["v7_default_m045"]["wall_ms"]["median"]
    v7_best_med = methods_out[best_v7]["wall_ms"]["median"]
    wins_def_vs_best_b4 = sum(
        1 for a, b in zip(round_meds["v7_default_m045"], round_meds[best_b4]) if a < b
    )
    wins_best_v7_vs_best_b4 = sum(
        1 for a, b in zip(round_meds[best_v7], round_meds[best_b4]) if a < b
    )

    return {
        "us_per_call": us_per_call,
        "n_rounds": n_rounds,
        "n_paths_per_round": n_paths_per_round,
        "poison_leap_calls": poison_leap_calls,
        "methods": methods_out,
        "summary": {
            "best_B4": best_b4,
            "best_B4_med_ms": b4_med,
            "v7_default_med_ms": v7_def_med,
            "v7_default_vs_best_B4_speedup": float(b4_med / v7_def_med),
            "v7_default_wins_vs_best_B4": int(wins_def_vs_best_b4),
            "best_v7": best_v7,
            "best_v7_med_ms": v7_best_med,
            "best_v7_vs_best_B4_speedup": float(b4_med / v7_best_med),
            "best_v7_wins_vs_best_B4": int(wins_best_v7_vs_best_b4),
        },
    }


def run_exactness_check(n_paths: int = 256) -> Dict[str, Any]:
    ref = _euler_borel_batch(n_paths, BASE_SEED + 900000)
    out = {}
    for label, sm in (
        ("B4_tuned_T512", TunedB4Sampler(_borel_switch, L_BOREL, N_STEPS, OBS_DATES, ticks=512)),
        ("B4_tuned_T256", TunedB4Sampler(_borel_switch, L_BOREL, N_STEPS, OBS_DATES, ticks=256)),
        ("v7_default_m045", AdaptiveSignedSeries3D(_borel_switch, L_BOREL, N_STEPS, list(OBS_DATES), m_target=0.045, direct_euler_cutoff=0)),
    ):
        X = np.stack([np.asarray(sm.draw(BASE_SEED + 910000 + i), dtype=np.float64) for i in range(n_paths)], axis=0)
        ed, pval = _energy_perm_p(X, ref, n_perm=300, seed=BASE_SEED + 920000)
        out[label] = {"n_paths": n_paths, "energy_dist_vs_B1_euler": ed, "perm_p": pval}
        print(f"[EXACTNESS vs B1_euler n={n_paths}] {label:16s}: E={ed:.5f}, perm_p={pval:.4f}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    reg_0 = run_regime(0.0, n_rounds=5, n_paths_per_round=20)
    reg_50 = run_regime(50.0, n_rounds=5, n_paths_per_round=6)
    reg_200 = run_regime(200.0, n_rounds=5, n_paths_per_round=4)
    exact = run_exactness_check(n_paths=256)

    report = {
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "thread_pinning": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        },
        "field": {"name": "borel_switch", "N": N_STEPS, "L": L_BOREL, "H": "inf", "dates": list(OBS_DATES)},
        "warm_0us": reg_0,
        "warm_50us": reg_50,
        "warm_200us": reg_200,
        "exactness_vs_B1_euler": exact,
        "total_elapsed_s": time.perf_counter() - t0,
    }
    out_path = V7_DIR / "audit_n2048_borel_vs_tuned_b4_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"DONE in {report['total_elapsed_s']:.2f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
