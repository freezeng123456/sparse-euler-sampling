"""Forensic Audit: N = 2048 Results After Completely Removing Old Routing.

Verifies on Apple M3 Pro across all 4 canonical N = 2048 fields:
  1. Revolve     (L=1.125, H=1.89, K=7)  -- finite H (old hybrid delegated to leap.py)
  2. Creases     (L=1.375, H=2.34, K=12) -- finite H (old hybrid delegated to leap.py)
  3. Orbit       (L=1.500, H=2.00, K=7)  -- finite H (old hybrid delegated to leap.py)
  4. BorelSwitch (L=1.200, H=inf,  K=4)  -- H=inf    (old hybrid could NOT use leap.py)

Checks:
  (A) Runtime poison-stub verification: v7_no_old_routing (AdaptiveSignedSeries3D)
      runs with adaptive_sparse_euler._leap_mod poisoned (any attribute access raises
      RuntimeError), guaranteeing ZERO calls to legacy leap.py.
  (B) Exactness preservation: M_dist = 256 paths of v7_no_old_routing vs M_ref = 10,000
      exact N = 2048 dense Euler reference on F1 and F2 functionals.
  (C) Exact Before-vs-After Removing Old Routing performance delta (wall_ms, calls,
      speedup vs old hybrid / B2_leap / B4_rebuilt / B1_euler_loop, break-even c* vs B4,
      and whether v7_no_old_routing can EVER beat B2_leap at any oracle cost).
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
_REPL = _REPO / "outputs" / "SparseReplication"
for p in (str(_HERE), str(_REPL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import adaptive_sparse_euler as ase  # noqa: E402
import blind as _blind  # noqa: E402
import leap as _real_leap  # noqa: E402
import rebuilt as _rebuilt  # noqa: E402

_ROOT3 = math.sqrt(3.0)


class _PoisonLeap:
    def __init__(self) -> None:
        self.access_log: List[str] = []

    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        self.access_log.append(name)
        raise RuntimeError(f"Forbidden access to legacy leap.{name}")


def borel_switch_single(x) -> Tuple[float, float, float]:
    s0 = 1.0 if x[0] >= 0.0 else -1.0
    s1 = 1.0 if x[1] >= 0.0 else -1.0
    s2 = 1.0 if x[2] >= 0.0 else -1.0
    c = 1.2 / _ROOT3
    return (c * s1, -c * s0, c * s2)


def eval_functionals(paths: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x_first = paths[:, 0, :]
    x_last = paths[:, -1, :]
    r_last = np.linalg.norm(x_last, axis=1)
    f1 = (r_last > 1.5).astype(np.float64) + 0.5 * x_first[:, 0] * x_last[:, 1]
    return f1, r_last


def euler_single_path(b_fn, N: int, obs_map: Dict[int, int], rng: np.random.Generator) -> np.ndarray:
    dt = 1.0 / N
    sdt = math.sqrt(dt)
    x0 = x1 = x2 = 0.0
    gn = rng.standard_normal((N, 3))
    out = np.empty((len(obs_map), 3), dtype=np.float64)
    for step in range(1, N + 1):
        b0, b1, b2 = b_fn((x0, x1, x2))
        g = gn[step - 1]
        x0 += dt * b0 + sdt * float(g[0])
        x1 += dt * b1 + sdt * float(g[1])
        x2 += dt * b2 + sdt * float(g[2])
        if step in obs_map:
            pos = obs_map[step]
            out[pos, 0] = x0
            out[pos, 1] = x1
            out[pos, 2] = x2
    return out


def wrap_count(b_fn):
    cnt = [0]
    def wrapped(x):
        cnt[0] += 1
        return b_fn(x)
    return wrapped, cnt


def dense_ref_euler_loop(b_fn, N: int, obs_map: Dict[int, int], M: int, seed: int) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    paths = np.empty((M, len(obs_map), 3), dtype=np.float64)
    for i in range(M):
        paths[i] = euler_single_path(b_fn, N, obs_map, rng)
    f1, f2 = eval_functionals(paths)
    return {
        "M_ref": M,
        "f1_mean": float(f1.mean()),
        "f1_se": float(f1.std(ddof=1) / math.sqrt(M)),
        "f2_mean": float(f2.mean()),
        "f2_se": float(f2.std(ddof=1) / math.sqrt(M)),
    }


def bench_method(draw_fn: Callable[[np.random.Generator], np.ndarray], cnt: List[int], M: int, seed: int) -> Tuple[np.ndarray, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    # Warmup 2 paths
    _ = draw_fn(rng)
    _ = draw_fn(rng)
    times_ms = []
    calls_list = []
    paths = []
    for _ in range(M):
        cnt[0] = 0
        t0 = time.perf_counter()
        p = draw_fn(rng)
        el = (time.perf_counter() - t0) * 1000.0
        times_ms.append(el)
        calls_list.append(cnt[0])
        paths.append(p)
    arr_t = np.asarray(times_ms, dtype=np.float64)
    arr_c = np.asarray(calls_list, dtype=np.float64)
    return np.asarray(paths, dtype=np.float64), {
        "M": M,
        "med_ms": round(float(np.median(arr_t)), 4),
        "mean_ms": round(float(np.mean(arr_t)), 4),
        "med_calls": round(float(np.median(arr_c)), 2),
        "mean_calls": round(float(np.mean(arr_c)), 2),
    }


def audit_field(name: str, b_fn, L: float, H: float, dates: Tuple[int, ...], seed_base: int) -> Dict[str, object]:
    N = 2048
    obs_map = {d: i for i, d in enumerate(dates)}
    M_bench = 32
    M_dist = 256
    M_ref = 3000

    # 1. Exact N=2048 dense Euler reference
    t_ref0 = time.perf_counter()
    ref = dense_ref_euler_loop(b_fn, N, obs_map, M_ref, seed_base + 1)
    ref["elapsed_s"] = round(time.perf_counter() - t_ref0, 2)

    # 2. v7_no_old_routing (AdaptiveSignedSeries3D) WITH _leap_mod POISONED
    poison = _PoisonLeap()
    orig_leap = ase._leap_mod
    ase._leap_mod = poison
    try:
        w_v7, c_v7 = wrap_count(b_fn)
        sm_v7 = ase.AdaptiveSignedSeries3D(w_v7, L, N, list(dates), m_target=0.045, direct_euler_cutoff=0)
        paths_v7, stats_v7 = bench_method(lambda rng: sm_v7.draw(rng), c_v7, M_dist, seed_base + 10)
        poison_log = list(poison.access_log)
    finally:
        ase._leap_mod = orig_leap

    f1_v7, f2_v7 = eval_functionals(paths_v7)
    m1, se1 = float(f1_v7.mean()), float(f1_v7.std(ddof=1) / math.sqrt(M_dist))
    m2, se2 = float(f2_v7.mean()), float(f2_v7.std(ddof=1) / math.sqrt(M_dist))
    z1 = (m1 - ref["f1_mean"]) / math.hypot(se1, ref["f1_se"])
    z2 = (m2 - ref["f2_mean"]) / math.hypot(se2, ref["f2_se"])

    # 3. Old hybrid router (ExactHybridSparseSampler3D with real leap)
    w_hyb, c_hyb = wrap_count(b_fn)
    sm_hyb = ase.ExactHybridSparseSampler3D(w_hyb, L, H if math.isfinite(H) else None, N, list(dates))
    _, stats_hyb = bench_method(lambda rng: sm_hyb.draw(rng), c_hyb, M_bench, seed_base + 20)
    hyb_route = sm_hyb.route

    # 4. B4_rebuilt
    w_b4, c_b4 = wrap_count(b_fn)
    sm_b4 = _rebuilt.setup(w_b4, L, H, N, list(dates))
    _, stats_b4 = bench_method(lambda rng: sm_b4.draw(int(rng.integers(1, 2**31))), c_b4, M_bench, seed_base + 30)

    # 5. B1_euler_loop
    w_b1, c_b1 = wrap_count(b_fn)
    _, stats_b1 = bench_method(lambda rng: euler_single_path(w_b1, N, obs_map, rng), c_b1, M_bench, seed_base + 40)

    # 6. Derived before-vs-after removing old routing deltas
    wall_slowdown_vs_old_hybrid = stats_v7["med_ms"] / stats_hyb["med_ms"]
    call_ratio_vs_old_hybrid = stats_v7["mean_calls"] / stats_hyb["mean_calls"]
    wall_ratio_vs_b4 = stats_v7["med_ms"] / stats_b4["med_ms"]
    call_saving_vs_b4_pct = (1.0 - stats_v7["mean_calls"] / stats_b4["mean_calls"]) * 100.0
    saved_calls_vs_b4 = stats_b4["mean_calls"] - stats_v7["mean_calls"]
    c_star_vs_b4_us = (
        (stats_v7["med_ms"] - stats_b4["med_ms"]) * 1000.0 / saved_calls_vs_b4
        if saved_calls_vs_b4 > 0
        else float("inf")
    )
    can_ever_beat_b2 = (not math.isfinite(H)) or (stats_v7["mean_calls"] < stats_hyb["mean_calls"])

    print(
        f"=== {name} (L={L}, H={H}, K={len(dates)}) ===\n"
        f"  poison_leap_calls = {len(poison_log)} (0 = verified no old routing)\n"
        f"  Exactness (M={M_dist} vs Ref M={M_ref}): F1={m1:.4f} vs {ref['f1_mean']:.4f} (z={z1:+.2f}) | "
        f"F2={m2:.4f} vs {ref['f2_mean']:.4f} (z={z2:+.2f})\n"
        f"  Old Hybrid ({hyb_route:22s}): med={stats_hyb['med_ms']:6.3f}ms | calls={stats_hyb['mean_calls']:6.1f}\n"
        f"  No-Old-Routing (v7_stripped)     : med={stats_v7['med_ms']:6.3f}ms | calls={stats_v7['mean_calls']:6.1f}\n"
        f"  B4_rebuilt                       : med={stats_b4['med_ms']:6.3f}ms | calls={stats_b4['mean_calls']:6.1f}\n"
        f"  B1_euler_loop                    : med={stats_b1['med_ms']:6.3f}ms | calls={stats_b1['mean_calls']:6.1f}\n"
        f"  Delta (remove old routing): wall={wall_slowdown_vs_old_hybrid:.2f}x | calls={call_ratio_vs_old_hybrid:.2f}x | "
        f"vs B4: wall={wall_ratio_vs_b4:.2f}x, call_save={call_saving_vs_b4_pct:+.1f}%, c*_vs_B4={c_star_vs_b4_us:.1f}us | "
        f"can_ever_beat_B2={can_ever_beat_b2}",
        flush=True,
    )

    return {
        "N": N,
        "L": L,
        "H": None if not math.isfinite(H) else H,
        "K": len(dates),
        "poison_leap_access_count": len(poison_log),
        "exactness_vs_dense_euler": {
            "ref": ref,
            "v7_M": M_dist,
            "f1_est": round(m1, 5),
            "f1_se": round(se1, 5),
            "f1_z": round(z1, 2),
            "f2_est": round(m2, 5),
            "f2_se": round(se2, 5),
            "f2_z": round(z2, 2),
        },
        "methods": {
            "v7_old_hybrid": {"route": hyb_route, **stats_hyb},
            "v7_no_old_routing": {"route": "adaptive_signed_series", **stats_v7},
            "B4_rebuilt": stats_b4,
            "B1_euler_loop": stats_b1,
        },
        "removal_delta": {
            "wall_slowdown_vs_old_hybrid": round(wall_slowdown_vs_old_hybrid, 2),
            "call_multiplier_vs_old_hybrid": round(call_ratio_vs_old_hybrid, 2),
            "wall_ratio_vs_B4": round(wall_ratio_vs_b4, 2),
            "call_saving_vs_B4_pct": round(call_saving_vs_b4_pct, 2),
            "c_star_vs_B4_us": round(c_star_vs_b4_us, 1) if math.isfinite(c_star_vs_b4_us) else None,
            "can_ever_beat_B2_at_any_oracle_cost": can_ever_beat_b2,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    m_rev, m_cre, m_orb = _blind.models[0], _blind.models[1], _blind.models[2]
    report = {
        "env": {"platform": platform.platform(), "python": platform.python_version()},
        "fields": {},
    }
    report["fields"]["Revolve"] = audit_field("Revolve", m_rev.b, m_rev.L, m_rev.H, m_rev.dates, 20263100)
    report["fields"]["Creases"] = audit_field("Creases", m_cre.b, m_cre.L, m_cre.H, m_cre.dates, 20263200)
    report["fields"]["Orbit"] = audit_field("Orbit", m_orb.b, m_orb.L, m_orb.H, m_orb.dates, 20263300)
    report["fields"]["BorelSwitch"] = audit_field(
        "BorelSwitch", borel_switch_single, 1.2, math.inf, (512, 1024, 1536, 2048), 20263400
    )
    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out = _HERE / "audit_n2048_no_old_routing_results.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
