"""Direct empirical break-even point verification when drift evaluation becomes expensive.

Fixes the cache-pollution confound from the previous NumPy matmul sweep by using a
register-only scalar math workload (zero memory allocation, zero BLAS, zero L1/L2 cache flush),
and directly brackets + crosses speedup = 1.00x empirically (no extrapolation!) on:
  - orbit (K=7, N=2^36):       targets [0, 3, 6, 12, 25] us/call
  - shear (K=256, N=2^36):     targets [0, 100, 250, 400, 600, 1000] us/call
  - revolve (K=7, N=2^36):     targets [0, 5, 15, 50] us/call
  - borel_switch (K=4, N=2^36):targets [0, 5, 15, 50] us/call

Compares pure v7_adaptive_series vs frozen B4_rebuilt in alternating order,
recording wall_ms, pure oracle_ms, sampler overhead ov = wall_ms - oracle_ms,
per-replicate speedup distribution (median, IQR, 95% bootstrap CI), and direct crossing interval.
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

import blind as _blind  # noqa: E402
import rebuilt as _rebuilt  # noqa: E402
from adaptive_sparse_euler import AdaptiveSignedSeries3D  # noqa: E402

SEED = 2026121677


def _borel_switch(x: Sequence[float]) -> Tuple[float, float, float]:
    s3 = 1.2 / math.sqrt(3.0)
    b0 = s3 if float(x[1]) >= 0.0 else -s3
    b1 = -s3 if float(x[0]) >= 0.0 else s3
    b2 = s3 if math.sin(3.0 * float(x[2])) >= 0.0 else -s3
    return (b0, b1, b2)


def _calibrate_scalar_work(target_us: float) -> Tuple[Callable[[float], float], float, int]:
    """Register-only scalar math loop calibrated to target_us (zero cache pollution)."""
    if target_us <= 0.0:
        return (lambda z: z), 0.0, 0
    _sin = math.sin
    _cos = math.cos
    probe_reps = 200
    t0 = time.perf_counter()
    z = 0.123456
    for _ in range(500):
        for _ in range(probe_reps):
            z = _sin(z) + _cos(z)
    dt_us_per_iter = (time.perf_counter() - t0) * 1e6 / (500 * probe_reps)
    reps = max(1, int(round(target_us / max(dt_us_per_iter, 1e-9))))

    def _work(val: float, _r: int = reps, _s=_sin, _c=_cos) -> float:
        u = val
        for _ in range(_r):
            u = _s(u) + _c(u)
        return u

    n_cal = max(40, int(12000 // max(target_us, 1.0)))
    t0 = time.perf_counter()
    acc = 0.0
    for i in range(n_cal):
        acc += _work(0.1 + 1e-4 * i)
    actual_us = (time.perf_counter() - t0) * 1e6 / n_cal
    if acc == 1e300:  # prevent dead-code elimination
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
    return {
        "n": int(arr.size),
        "median": float(med),
        "iqr": float(q75 - q25),
        "mean": float(arr.mean()),
    }


def main() -> None:
    t_start = time.perf_counter()
    N = 1 << 36
    plan = [
        ("orbit", _blind.models[2].b, _blind.models[2].L, _blind.models[2].H, tuple(_blind.models[2].dates), [0, 3, 6, 12, 25], 16),
        ("revolve", _blind.models[0].b, _blind.models[0].L, _blind.models[0].H, tuple(_blind.models[0].dates), [0, 5, 15, 50], 12),
        ("borel_switch", _borel_switch, 1.2, math.inf, (512, 1024, 1536, 2048), [0, 5, 15, 50], 12),
        ("shear", _blind.models[3].b, _blind.models[3].L, _blind.models[3].H, tuple(_blind.models[3].dates), [0, 100, 250, 400, 600, 1000], 8),
    ]

    all_targets = sorted(set(t for row in plan for t in row[5]))
    workloads = {}
    for tgt in all_targets:
        fn, actual_us, reps = _calibrate_scalar_work(float(tgt))
        workloads[tgt] = (fn, actual_us, reps)
        print(f"[CAL] target={tgt:6.1f} us -> actual={actual_us:7.2f} us/call (reps={reps})", flush=True)

    results: Dict[str, Any] = {
        "N": N,
        "workload_type": "register_only_scalar_sin_cos_zero_alloc",
        "calibrated_us": {str(k): v[1] for k, v in workloads.items()},
        "fields": {},
    }

    for fname, base_b, L, H, dates, targets, n_reps in plan:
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

            s_b4 = _rebuilt.setup(wrapped_b, L, None if math.isinf(H) else H, N, list(dates))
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
                    seed = SEED + 50000 + rep * 19 + (0 if m == "B4_rebuilt" else 1)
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
            eff_us_b4 = (b4_o["median"] * 1000.0) / max(b4_c["median"], 1.0)
            eff_us_v7 = (v7_o["median"] * 1000.0) / max(v7_c["median"], 1.0)
            delta_ov = v7_ov["median"] - b4_ov["median"]
            saved_c = b4_c["median"] - v7_c["median"]
            c_star = (delta_ov * 1000.0 / saved_c) if saved_c > 0 else math.inf

            row = {
                "target_us": tgt,
                "actual_extra_us": actual_us,
                "eff_oracle_us_per_call_b4": eff_us_b4,
                "eff_oracle_us_per_call_v7": eff_us_v7,
                "n_reps": n_reps,
                "B4_rebuilt": {"wall_ms": b4_w, "oracle_ms": b4_o, "ov_ms": b4_ov, "calls": b4_c},
                "v7_adaptive_series": {"wall_ms": v7_w, "oracle_ms": v7_o, "ov_ms": v7_ov, "calls": v7_c},
                "speedup_med": sp_med,
                "speedup_95ci": [ci_lo, ci_hi],
                "delta_ov_ms": delta_ov,
                "saved_calls_med": saved_c,
                "implied_c_star_us": c_star,
                "cap_speedup": b4_c["median"] / max(v7_c["median"], 1e-12),
            }
            tiers_out.append(row)
            print(
                f"[{fname:12s} {tgt:4d}us (eff={eff_us_b4:6.1f}us)] "
                f"B4={b4_w['median']:7.2f}ms (ov={b4_ov['median']:5.2f}, c={b4_c['median']:5.1f}) | "
                f"v7={v7_w['median']:7.2f}ms (ov={v7_ov['median']:5.2f}, c={v7_c['median']:5.1f}) | "
                f"sp={sp_med:.3f}x [{ci_lo:.3f}, {ci_hi:.3f}] | c*={c_star:6.1f}us",
                flush=True,
            )

        # Find direct empirical crossing interval where speedup crosses 1.0
        crossing = None
        for i in range(len(tiers_out) - 1):
            a, b = tiers_out[i], tiers_out[i + 1]
            if a["speedup_med"] < 1.0 <= b["speedup_med"]:
                # linear interp in effective us/call
                xa, xb = a["eff_oracle_us_per_call_b4"], b["eff_oracle_us_per_call_b4"]
                ya, yb = a["speedup_med"], b["speedup_med"]
                x_cross = xa + (1.0 - ya) * (xb - xa) / max(yb - ya, 1e-12)
                crossing = {
                    "bracket_eff_us": [xa, xb],
                    "bracket_speedup": [ya, yb],
                    "interp_cross_eff_us": x_cross,
                }
                break
        if crossing is None and tiers_out[0]["speedup_med"] >= 1.0:
            crossing = {"already_ge_1_at_0us": True, "eff_us_at_0": tiers_out[0]["eff_oracle_us_per_call_b4"], "speedup_at_0": tiers_out[0]["speedup_med"]}

        results["fields"][fname] = {"K": K, "L": L, "H": "inf" if math.isinf(H) else H, "crossing": crossing, "tiers": tiers_out}

    results["total_elapsed_s"] = time.perf_counter() - t_start
    out_path = V7_DIR / "breakeven_verification_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"DONE: saved {out_path} in {results['total_elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
