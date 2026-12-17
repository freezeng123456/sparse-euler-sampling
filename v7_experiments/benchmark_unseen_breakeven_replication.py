"""Out-of-distribution (unseen scenarios) replication of drift-cost break-even inflection points.

Tests whether the empirical break-even law observed on the 4 original repo fields
(low c* <= 13 us for sparse K=4..7; high c* ~ 230-270 us for dense K=256)
reproduces on 3 BRAND-NEW unseen 3D drift fields & observation calendars at N = 2^36:

  U1: unseen_lorenz_sat       (K=8,   L=1.4, smooth non-gradient saturating Lorenz swirl)
  U2: unseen_piecewise_vortex (K=16,  L=1.6, discontinuous H=inf concentric-shell sign switch)
  U3: unseen_dense_curl       (K=128, L=1.3, smooth non-shear 3D helical curl, dense dates)

Uses the exact same zero-cache-pollution register-only scalar math workload (math.sin/cos),
alternating order per replicate, exact output shape assertion (K, 3), and 2000x bootstrap 95% CI.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPL = ROOT / "outputs" / "SparseReplication"
V7_DIR = ROOT / "v7_experiments"
for p in (str(V7_DIR), str(REPL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import rebuilt as _rebuilt  # noqa: E402
from adaptive_sparse_euler import AdaptiveSignedSeries3D  # noqa: E402

SEED = 2026121688


def _u1_lorenz_sat(x: Sequence[float]) -> Tuple[float, float, float]:
    a, b, c = float(x[0]), float(x[1]), float(x[2])
    s = 1.4 / math.sqrt(3.0)
    return (
        s * math.tanh(b - a),
        s * math.tanh(a * (1.5 - c) - b),
        s * math.tanh(a * b - 0.8 * c),
    )


def _u2_piecewise_vortex(x: Sequence[float]) -> Tuple[float, float, float]:
    a, b, c = float(x[0]), float(x[1]), float(x[2])
    r = math.sqrt(a * a + b * b + c * c)
    shell = 1.0 if (int(math.floor(2.0 * r)) % 2 == 0) else -1.0
    s = 1.6 / math.sqrt(3.0)
    return (
        s * shell * (1.0 if (b - c) >= 0.0 else -1.0),
        -s * shell * (1.0 if (a + c) >= 0.0 else -1.0),
        s * (1.0 if math.cos(2.0 * a) >= 0.0 else -1.0),
    )


def _u3_dense_curl(x: Sequence[float]) -> Tuple[float, float, float]:
    a, b, c = float(x[0]), float(x[1]), float(x[2])
    s = 1.3 / math.sqrt(3.0)
    return (
        s * math.cos(1.7 * b - 0.9 * c),
        s * math.sin(1.3 * c + 1.1 * a),
        s * math.cos(1.5 * a - 1.2 * b),
    )


def _calibrate_scalar_work(target_us: float) -> Tuple[Callable[[float], float], float, int]:
    if target_us <= 0.0:
        return (lambda z: z), 0.0, 0
    _sin = math.sin
    _cos = math.cos
    # Warm up CPU frequency before probing
    z = 0.123456
    for _ in range(50000):
        z = _sin(z) + _cos(z)
    probe_reps = 200
    t0 = time.perf_counter()
    for _ in range(600):
        for _ in range(probe_reps):
            z = _sin(z) + _cos(z)
    dt_us_per_iter = (time.perf_counter() - t0) * 1e6 / (600 * probe_reps)
    reps = max(1, int(round(target_us / max(dt_us_per_iter, 1e-9))))

    def _work(val: float, _r: int = reps, _s=_sin, _c=_cos) -> float:
        u = val
        for _ in range(_r):
            u = _s(u) + _c(u)
        return u

    n_cal = max(50, int(12000 // max(target_us, 1.0)))
    t0 = time.perf_counter()
    acc = 0.0
    for i in range(n_cal):
        acc += _work(0.1 + 1e-4 * i)
    actual_us = (time.perf_counter() - t0) * 1e6 / n_cal
    if acc == 1e300:
        print(acc)
    return _work, actual_us, reps


def _bootstrap_ratio_ci(
    b4_vals: List[float], v7_vals: List[float], n_boot: int = 2000, seed: int = 42
) -> Tuple[float, float]:
    a = np.asarray(b4_vals, dtype=np.float64)
    b = np.asarray(v7_vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = a.size
    idx = rng.integers(0, n, size=(n_boot, n))
    ratios = np.median(a[idx], axis=1) / np.maximum(np.median(b[idx], axis=1), 1e-12)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return float(lo), float(hi)


def _summarize(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {"n": int(arr.size), "median": float(med), "iqr": float(q75 - q25), "mean": float(arr.mean())}


def main() -> None:
    t_start = time.perf_counter()
    N = 1 << 36
    dates_u1 = (97, 241, 519, 883, 1217, 1543, 1811, 2048)  # K=8
    dates_u2 = (31, 89, 173, 281, 409, 557, 701, 859, 1021, 1187, 1361, 1523, 1699, 1847, 1973, 2048)  # K=16
    dates_u3 = tuple(16 * j for j in range(1, 129))  # K=128

    plan = [
        ("U1_lorenz_sat", _u1_lorenz_sat, 1.4, False, dates_u1, [0, 5, 15, 40], 14),
        ("U2_piecewise_vortex", _u2_piecewise_vortex, 1.6, True, dates_u2, [0, 5, 15, 40, 100], 14),
        ("U3_dense_curl", _u3_dense_curl, 1.3, False, dates_u3, [0, 40, 100, 200, 400], 10),
    ]

    all_targets = sorted(set(t for row in plan for t in row[5]))
    workloads = {}
    for tgt in all_targets:
        fn, actual_us, reps = _calibrate_scalar_work(float(tgt))
        workloads[tgt] = (fn, actual_us, reps)
        print(f"[CAL] target={tgt:5.1f} us -> actual={actual_us:6.2f} us/call (reps={reps})", flush=True)

    results: Dict[str, Any] = {
        "N": N,
        "workload_type": "register_only_scalar_sin_cos_zero_alloc",
        "scenarios": {},
    }

    for fname, base_b, L, is_disc, dates, targets, n_reps in plan:
        K = len(dates)
        obs_steps = [d * (N // 2048) for d in dates]
        tiers_out: List[Dict[str, Any]] = []

        for tgt in targets:
            work_fn, actual_us, _ = workloads[tgt]
            ora_acc = [0.0]

            if tgt == 0:
                def wrapped_b(x: Sequence[float], _b=base_b, _oa=ora_acc) -> Tuple[float, float, float]:
                    t0 = time.perf_counter()
                    out = _b(x)
                    _oa[0] += (time.perf_counter() - t0) * 1e3
                    return out
            else:
                def wrapped_b(x: Sequence[float], _b=base_b, _w=work_fn, _oa=ora_acc) -> Tuple[float, float, float]:
                    t0 = time.perf_counter()
                    out = _b(x)
                    _ = _w(out[0])
                    _oa[0] += (time.perf_counter() - t0) * 1e3
                    return out

            s_b4 = _rebuilt.setup(wrapped_b, L, None, N, list(dates))
            s_v7 = AdaptiveSignedSeries3D(wrapped_b, L, N, obs_steps, m_target=0.045)
            _ = s_b4.draw(SEED + 1)
            _ = s_v7.draw(SEED + 2)

            recs = {
                "B4_rebuilt": {"wall_ms": [], "oracle_ms": [], "ov_ms": [], "calls": []},
                "v7_adaptive_series": {"wall_ms": [], "oracle_ms": [], "ov_ms": [], "calls": []},
            }
            methods = ["B4_rebuilt", "v7_adaptive_series"]
            samplers = {"B4_rebuilt": s_b4, "v7_adaptive_series": s_v7}

            for rep in range(n_reps):
                order = methods if (rep % 2 == 0) else list(reversed(methods))
                for m in order:
                    seed = SEED + 80000 + rep * 23 + (0 if m == "B4_rebuilt" else 1)
                    ora_acc[0] = 0.0
                    t0 = time.perf_counter()
                    p = np.asarray(samplers[m].draw(seed), dtype=np.float64)
                    w_ms = (time.perf_counter() - t0) * 1e3
                    o_ms = ora_acc[0]
                    assert p.shape == (K, 3) and np.isfinite(p).all()
                    recs[m]["wall_ms"].append(w_ms)
                    recs[m]["oracle_ms"].append(o_ms)
                    recs[m]["ov_ms"].append(w_ms - o_ms)
                    recs[m]["calls"].append(float(samplers[m].last["calls"]))

            b4_w = _summarize(recs["B4_rebuilt"]["wall_ms"])
            v7_w = _summarize(recs["v7_adaptive_series"]["wall_ms"])
            b4_o = _summarize(recs["B4_rebuilt"]["oracle_ms"])
            v7_o = _summarize(recs["v7_adaptive_series"]["oracle_ms"])
            b4_ov = _summarize(recs["B4_rebuilt"]["ov_ms"])
            v7_ov = _summarize(recs["v7_adaptive_series"]["ov_ms"])
            b4_c = _summarize(recs["B4_rebuilt"]["calls"])
            v7_c = _summarize(recs["v7_adaptive_series"]["calls"])
            sp_med = b4_w["median"] / max(v7_w["median"], 1e-12)
            ci_lo, ci_hi = _bootstrap_ratio_ci(recs["B4_rebuilt"]["wall_ms"], recs["v7_adaptive_series"]["wall_ms"])
            eff_us = (b4_o["median"] * 1000.0) / max(b4_c["median"], 1.0)
            delta_ov = v7_ov["median"] - b4_ov["median"]
            saved_c = b4_c["median"] - v7_c["median"]
            c_star = (delta_ov * 1000.0 / saved_c) if saved_c > 0 else math.inf

            row = {
                "target_us": tgt,
                "eff_oracle_us_per_call": eff_us,
                "n_reps": n_reps,
                "B4_rebuilt": {"wall_ms": b4_w, "ov_ms": b4_ov, "calls": b4_c},
                "v7_adaptive_series": {"wall_ms": v7_w, "ov_ms": v7_ov, "calls": v7_c},
                "speedup_med": sp_med,
                "speedup_95ci": [ci_lo, ci_hi],
                "delta_ov_ms": delta_ov,
                "saved_calls_med": saved_c,
                "implied_c_star_us": c_star,
                "cap_speedup": b4_c["median"] / max(v7_c["median"], 1e-12),
            }
            tiers_out.append(row)
            print(
                f"[{fname:20s} {tgt:3d}us (eff={eff_us:5.1f}us)] "
                f"B4={b4_w['median']:6.2f}ms (ov={b4_ov['median']:5.2f}, c={b4_c['median']:5.1f}) | "
                f"v7={v7_w['median']:6.2f}ms (ov={v7_ov['median']:5.2f}, c={v7_c['median']:5.1f}) | "
                f"sp={sp_med:.3f}x [{ci_lo:.3f}, {ci_hi:.3f}] | c*={c_star:6.1f}us",
                flush=True,
            )

        results["scenarios"][fname] = {
            "K": K,
            "L": L,
            "discontinuous_H_inf": is_disc,
            "tiers": tiers_out,
        }

    results["total_elapsed_s"] = time.perf_counter() - t_start
    out_path = V7_DIR / "unseen_breakeven_replication_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"DONE: saved {out_path} in {results['total_elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
