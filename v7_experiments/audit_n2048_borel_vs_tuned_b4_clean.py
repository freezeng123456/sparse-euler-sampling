"""Audit Round 25 (Clean Thermally-Pinned Head-to-Head): N=2048 BorelSwitch (H=inf) —
v7_stripped vs Tuned B4_rebuilt (both uniform-divisor T in {2048,1024,512} AND 2-tier T=712).

Single-thread pinned (OMP/OPENBLAS/VECLIB/MKL/NUMEXPR=1), fast (~15s) to preserve cpu/wall ~ 1.00,
R=5 randomized interleaved rounds across 0 us, 50 us, and 200 us/call, _PoisonLeap enforced,
plus exactness verification of B4_tuned_2tier_T712 vs exact B1_euler (n=256).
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
from audit_n2048_borel_vs_tuned_b4 import (  # noqa: E402
    L_BOREL,
    N_STEPS,
    OBS_DATES,
    TunedB4Sampler,
    _borel_switch,
    _energy_perm_p,
    _euler_borel_batch,
    _summarize,
    _wrap_busy_wait,
)

BASE_SEED = 2026121626


class TunedB4TwoTierSampler:
    """B4_rebuilt with 2-tier vectorized block sizes (156*(k=3) + 22*(k=2) = 512 steps/quarter).
    Total blocks = 4 * 178 = 712 (matching v7's m_target=0.045 block budget),
    using B4_rebuilt's exact vectorized _screen & _decide per tier."""

    def __init__(self, b: Callable, L: float, N: int = 2048):
        assert N == 2048
        self.b = b
        self.M = float(L)
        # Pre-instantiate two lightweight B4 parameter blocks: k=3 (dt=3/2048) and k=2 (dt=2/2048)
        self.s3 = self._make_tier(k=3)
        self.s2 = self._make_tier(k=2)
        self.last: Dict[str, Any] = {}

    def _make_tier(self, k: int) -> TunedB4Sampler:
        # Use TunedB4Sampler mechanics with exact dt = k / 2048
        sm = object.__new__(TunedB4Sampler)
        sm._ticks = 0
        sm._dt = k / float(N_STEPS)
        sm._root = math.sqrt(sm._dt)
        sm.b = self.b
        sm.M = M = self.M
        sm.dates = ()
        sm.m = m = sm._root * M
        sm.k = k
        sm.lam = math.sqrt(8.0 / 7.0) + (4.0 / 3.0) ** 1.5 * m / 2.0
        sm.c, sm.beta = 1.0 / 16.0, 4.0 * m * m
        sm.u = u = m * sm.lam
        sm.alpha = math.pi * u * u
        a = math.sqrt(7.0)
        g = sm.alpha + sm.beta
        sm.slope = g + u / (a * (1.0 + 2.0 * u * a))
        sm.intercept = sm.c + 7.0 * g + math.log1p(2.0 * u * a) - 3.0 * sm.slope + 2.0e-14
        sm.width = 1.0 / math.sqrt(1.0 - 2.0 * sm.slope)
        sm.last = {}
        return sm

    def _run_batch(self, tier: TunedB4Sampler, n_blocks: int, x: Tuple[float, float, float]) -> Tuple[float, float, float]:
        done = 0
        root = tier._root
        while done < n_blocks:
            z = tier.width * tier._rng.normal(3 * (n_blocks - done)).reshape(-1, 3)
            passed, direct, B, tau = tier._screen(z)
            for zi, skip, mass, t in zip(
                z[passed].tolist(),
                direct[passed].tolist(),
                B[passed].tolist(),
                tau[passed].tolist(),
            ):
                if not skip and not tier._decide(zi, x, mass, t):
                    tier.last["rejections"] += 1
                    continue
                x = (x[0] + root * zi[0], x[1] + root * zi[1], x[2] + root * zi[2])
                done += 1
                if done == n_blocks:
                    break
        return x

    def draw(self, seed: int) -> np.ndarray:
        self.s3._start(seed)
        # Share the exact same _rng and stats dict between s3 and s2
        self.s2._rng = self.s3._rng
        self.s2.last = self.s3.last
        self.last = self.s3.last
        x = (0.0, 0.0, 0.0)
        results = []
        # 4 quarters of 512 steps each: 156 * 3 + 22 * 2 = 468 + 44 = 512
        for _ in range(4):
            x = self._run_batch(self.s3, 156, x)
            x = self._run_batch(self.s2, 22, x)
            results.append(x)
        return np.asarray(results)


def run_regime(us_per_call: float, n_rounds: int, n_paths_per_round: int) -> Dict[str, Any]:
    b_fn = _borel_switch if us_per_call == 0.0 else _wrap_busy_wait(_borel_switch, us_per_call)
    cfgs = [
        ("B4_default_T2048", lambda bf: _rebuilt.setup(bf, L_BOREL, None, N_STEPS, list(OBS_DATES)), "B4"),
        ("B4_tuned_T1024", lambda bf: TunedB4Sampler(bf, L_BOREL, N_STEPS, OBS_DATES, ticks=1024), "B4"),
        ("B4_tuned_T512", lambda bf: TunedB4Sampler(bf, L_BOREL, N_STEPS, OBS_DATES, ticks=512), "B4"),
        ("B4_tuned_2tier_T712", lambda bf: TunedB4TwoTierSampler(bf, L_BOREL, N_STEPS), "B4_2tier"),
        ("v7_default_m045", lambda bf: AdaptiveSignedSeries3D(bf, L_BOREL, N_STEPS, list(OBS_DATES), m_target=0.045, direct_euler_cutoff=0), "v7"),
        ("v7_tuned_m040", lambda bf: AdaptiveSignedSeries3D(bf, L_BOREL, N_STEPS, list(OBS_DATES), m_target=0.040, direct_euler_cutoff=0), "v7"),
    ]
    rng = random.Random(BASE_SEED + int(us_per_call * 100))

    poison_leap_calls = 0
    orig_leap_setup = _leap.setup

    def _poison_leap(*args, **kwargs):
        nonlocal poison_leap_calls
        poison_leap_calls += 1
        raise RuntimeError("POISON_LEAP_CALLED")

    samplers: Dict[str, Any] = {}
    fam: Dict[str, str] = {}
    for name, ctor, f in cfgs:
        if f == "v7":
            _leap.setup = _poison_leap
        try:
            sm = ctor(b_fn)
            w = np.asarray(sm.draw(BASE_SEED + 777), dtype=np.float64)
            assert w.shape == (4, 3) and np.isfinite(w).all()
            samplers[name] = sm
            fam[name] = f
        finally:
            _leap.setup = orig_leap_setup

    walls = {name: [] for name, _, _ in cfgs}
    cpus = {name: [] for name, _, _ in cfgs}
    calls = {name: [] for name, _, _ in cfgs}
    facs = {name: [] for name, _, _ in cfgs}
    rmeds = {name: [] for name, _, _ in cfgs}

    for r in range(n_rounds):
        order = [name for name, _, _ in cfgs]
        rng.shuffle(order)
        for name in order:
            if fam[name] == "v7":
                _leap.setup = _poison_leap
            rw = []
            try:
                for p in range(n_paths_per_round):
                    seed = BASE_SEED + 200000 + r * 1000 + p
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
                    facs[name].append(float(samplers[name].last.get("factories", 0)))
            finally:
                _leap.setup = orig_leap_setup
            rmeds[name].append(float(np.median(rw)))

    assert poison_leap_calls == 0
    methods_out: Dict[str, Any] = {}
    for name, _, _ in cfgs:
        methods_out[name] = {
            "family": fam[name],
            "wall_ms": _summarize(walls[name]),
            "cpu_ms": _summarize(cpus[name]),
            "cpu_over_wall": float(sum(cpus[name]) / sum(walls[name])),
            "calls": _summarize(calls[name]),
            "factories_mean": float(np.mean(facs[name])),
            "round_medians_ms": rmeds[name],
        }
        w = methods_out[name]["wall_ms"]
        cl = methods_out[name]["calls"]
        print(
            f"[{us_per_call:3.0f}us] {name:19s} | med={w['median']:6.3f}ms mean={w['mean']:6.3f}ms "
            f"CV={w['cv_pct']:4.1f}% cpu/w={methods_out[name]['cpu_over_wall']:.4f} | "
            f"calls={cl['mean']:5.1f} fac={methods_out[name]['factories_mean']:4.2f}",
            flush=True,
        )

    def _cmp(v7_name: str, b4_name: str) -> Dict[str, Any]:
        vm = methods_out[v7_name]["wall_ms"]["median"]
        bm = methods_out[b4_name]["wall_ms"]["median"]
        vmn = methods_out[v7_name]["wall_ms"]["mean"]
        bmn = methods_out[b4_name]["wall_ms"]["mean"]
        wins = sum(1 for a, b in zip(rmeds[v7_name], rmeds[b4_name]) if a < b)
        return {
            "speedup_med": float(bm / vm),
            "speedup_mean": float(bmn / vmn),
            "round_wins": int(wins),
        }

    return {
        "us_per_call": us_per_call,
        "n_rounds": n_rounds,
        "n_paths_per_round": n_paths_per_round,
        "poison_leap_calls": poison_leap_calls,
        "methods": methods_out,
        "comparisons": {
            "v7_def_vs_B4_def_T2048": _cmp("v7_default_m045", "B4_default_T2048"),
            "v7_def_vs_B4_tuned_T1024": _cmp("v7_default_m045", "B4_tuned_T1024"),
            "v7_def_vs_B4_tuned_2tier_T712": _cmp("v7_default_m045", "B4_tuned_2tier_T712"),
            "v7_m040_vs_B4_tuned_2tier_T712": _cmp("v7_tuned_m040", "B4_tuned_2tier_T712"),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    reg_0 = run_regime(0.0, n_rounds=5, n_paths_per_round=20)
    reg_50 = run_regime(50.0, n_rounds=5, n_paths_per_round=8)
    reg_200 = run_regime(200.0, n_rounds=5, n_paths_per_round=5)

    # Exactness check for B4_tuned_2tier_T712 vs exact B1_euler
    n_ex = 256
    ref = _euler_borel_batch(n_ex, BASE_SEED + 900000)
    sm = TunedB4TwoTierSampler(_borel_switch, L_BOREL, N_STEPS)
    X = np.stack([sm.draw(BASE_SEED + 910000 + i) for i in range(n_ex)], axis=0)
    ed, pval = _energy_perm_p(X, ref, n_perm=300, seed=BASE_SEED + 920000)
    print(f"[EXACTNESS vs B1_euler n={n_ex}] B4_tuned_2tier_T712: E={ed:.5f}, perm_p={pval:.4f}", flush=True)

    report = {
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "thread_pinning": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        },
        "warm_0us": reg_0,
        "warm_50us": reg_50,
        "warm_200us": reg_200,
        "exactness_B4_2tier_T712_vs_B1_euler": {"n_paths": n_ex, "energy_dist": ed, "perm_p": pval},
        "total_elapsed_s": time.perf_counter() - t0,
    }
    out_path = V7_DIR / "audit_n2048_borel_vs_tuned_b4_clean_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"DONE in {report['total_elapsed_s']:.2f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
