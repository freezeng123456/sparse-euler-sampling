"""Same-machine, same-accuracy empirical test:
Does v7_adaptive_series's 10%-42% drift-call reduction convert into real wall-clock speedup
over frozen B4_rebuilt across real drift oracle costs (cheap analytic -> heavy neural/surrogate)?

Strictly measures:
  - Total wall_ms, pure oracle_ms (timed inside the drift wrapper), sampler_overhead_ms = wall_ms - oracle_ms
  - Exact same output shape (n_reps, K, 3), exact same drift function (identical law, zero bias),
    alternating execution order per replicate.
  - Real compute oracle (calibrated NumPy tanh MLP layers, no sleep) at ~0, ~10, ~50, ~200 us/call.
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

SEED = 2026121699


def _borel_switch(x: Sequence[float]) -> Tuple[float, float, float]:
    s3 = 1.2 / math.sqrt(3.0)
    b0 = s3 if float(x[1]) >= 0.0 else -s3
    b1 = -s3 if float(x[0]) >= 0.0 else s3
    b2 = s3 if math.sin(3.0 * float(x[2])) >= 0.0 else -s3
    return (b0, b1, b2)


def _calibrate_mlp_work(target_us: float) -> Tuple[Callable[[], None], float]:
    """Build a real NumPy compute workload calibrated to ~target_us per call (no sleep)."""
    if target_us <= 0.0:
        return (lambda: None), 0.0
    rng = np.random.default_rng(42)
    # Use a 64x64 matvec/tanh loop calibrated to hit target_us
    dim = 64 if target_us < 100 else 128
    W = rng.standard_normal((dim, dim))
    v = rng.standard_normal(dim)
    # Measure 1 iteration
    for _ in range(50):
        _ = np.tanh(W @ v)
    t0 = time.perf_counter()
    iters_probe = 500
    for _ in range(iters_probe):
        _ = np.tanh(W @ v)
    us_per_iter = (time.perf_counter() - t0) * 1e6 / iters_probe
    reps = max(1, int(round(target_us / max(us_per_iter, 1e-6))))

    def _work() -> None:
        u = v
        for _ in range(reps):
            u = np.tanh(W @ u)

    # Measure actual calibrated cost
    t0 = time.perf_counter()
    n_cal = max(50, int(10000 // max(target_us, 1.0)))
    for _ in range(n_cal):
        _work()
    actual_us = (time.perf_counter() - t0) * 1e6 / n_cal
    return _work, actual_us


def _summarize(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "median": float(med),
        "iqr": float(q75 - q25),
        "mean": float(arr.mean()),
        "max": float(arr.max()),
    }


def main() -> None:
    t_all = time.perf_counter()
    N = 1 << 36
    fields = [
        ("revolve", _blind.models[0].b, _blind.models[0].L, _blind.models[0].H, tuple(_blind.models[0].dates)),
        ("orbit", _blind.models[2].b, _blind.models[2].L, _blind.models[2].H, tuple(_blind.models[2].dates)),
        ("shear", _blind.models[3].b, _blind.models[3].L, _blind.models[3].H, tuple(_blind.models[3].dates)),
        ("borel_switch", _borel_switch, 1.2, math.inf, (512, 1024, 1536, 2048)),
    ]
    oracle_targets_us = [0.0, 10.0, 50.0, 200.0]
    workloads = {}
    for tgt in oracle_targets_us:
        fn, actual_us = _calibrate_mlp_work(tgt)
        workloads[tgt] = (fn, actual_us)
        print(f"[CAL] target={tgt:5.1f} us -> actual={actual_us:6.2f} us/call", flush=True)

    results: Dict[str, Any] = {
        "N": N,
        "calibrated_oracles_us": {str(int(k)): v[1] for k, v in workloads.items()},
        "cells": {},
    }

    for fname, base_b, L, H, dates in fields:
        K = len(dates)
        obs_steps = [d * (N // 2048) for d in dates]
        results["cells"][fname] = {"K": K, "L": L, "H": "inf" if math.isinf(H) else H, "tiers": {}}

        for tgt_us in oracle_targets_us:
            work_fn, actual_us = workloads[tgt_us]
            n_reps = 12 if tgt_us <= 50.0 else 8
            oracle_timer = [0.0]

            def wrapped_b(x: Sequence[float], _b=base_b, _w=work_fn, _ot=oracle_timer) -> Tuple[float, float, float]:
                t0 = time.perf_counter()
                out = _b(x)
                _w()
                _ot[0] += (time.perf_counter() - t0) * 1e3
                return out

            s_b4 = _rebuilt.setup(wrapped_b, L, None if math.isinf(H) else H, N, list(dates))
            s_v7 = AdaptiveSignedSeries3D(wrapped_b, L, N, obs_steps, m_target=0.045)

            # Warmup 1 draw each
            _ = s_b4.draw(SEED + 1)
            _ = s_v7.draw(SEED + 2)

            recs = {
                "B4_rebuilt": {"wall_ms": [], "oracle_ms": [], "overhead_ms": [], "calls": []},
                "v7_adaptive_series": {"wall_ms": [], "oracle_ms": [], "overhead_ms": [], "calls": []},
            }
            methods = ["B4_rebuilt", "v7_adaptive_series"]
            samplers = {"B4_rebuilt": s_b4, "v7_adaptive_series": s_v7}

            for rep in range(n_reps):
                order = methods if (rep % 2 == 0) else list(reversed(methods))
                for m in order:
                    seed = SEED + 10000 + rep * 13 + (0 if m == "B4_rebuilt" else 1)
                    oracle_timer[0] = 0.0
                    t0 = time.perf_counter()
                    path = np.asarray(samplers[m].draw(seed), dtype=np.float64)
                    wall_ms = (time.perf_counter() - t0) * 1e3
                    ora_ms = oracle_timer[0]
                    assert path.shape == (K, 3) and np.isfinite(path).all()
                    recs[m]["wall_ms"].append(wall_ms)
                    recs[m]["oracle_ms"].append(ora_ms)
                    recs[m]["overhead_ms"].append(wall_ms - ora_ms)
                    recs[m]["calls"].append(float(samplers[m].last["calls"]))

            b4_w = _summarize(recs["B4_rebuilt"]["wall_ms"])
            v7_w = _summarize(recs["v7_adaptive_series"]["wall_ms"])
            b4_o = _summarize(recs["B4_rebuilt"]["oracle_ms"])
            v7_o = _summarize(recs["v7_adaptive_series"]["oracle_ms"])
            b4_ov = _summarize(recs["B4_rebuilt"]["overhead_ms"])
            v7_ov = _summarize(recs["v7_adaptive_series"]["overhead_ms"])
            b4_c = _summarize(recs["B4_rebuilt"]["calls"])
            v7_c = _summarize(recs["v7_adaptive_series"]["calls"])

            speedup_med = b4_w["median"] / max(v7_w["median"], 1e-12)
            call_red_pct = (1.0 - v7_c["median"] / max(b4_c["median"], 1e-12)) * 100.0
            asymp_max_speedup = b4_c["median"] / max(v7_c["median"], 1e-12)
            delta_ov_ms = v7_ov["median"] - b4_ov["median"]
            saved_calls = b4_c["median"] - v7_c["median"]
            breakeven_us = (delta_ov_ms * 1000.0 / saved_calls) if saved_calls > 0 else math.inf

            tier_key = f"{int(tgt_us)}us"
            results["cells"][fname]["tiers"][tier_key] = {
                "target_us": tgt_us,
                "actual_extra_us": actual_us,
                "n_reps": n_reps,
                "B4_rebuilt": {"wall_ms": b4_w, "oracle_ms": b4_o, "overhead_ms": b4_ov, "calls": b4_c},
                "v7_adaptive_series": {"wall_ms": v7_w, "oracle_ms": v7_o, "overhead_ms": v7_ov, "calls": v7_c},
                "wall_speedup_v7_over_B4_med": speedup_med,
                "call_reduction_pct": call_red_pct,
                "asymptotic_ceiling_speedup": asymp_max_speedup,
                "extra_overhead_v7_minus_B4_ms": delta_ov_ms,
                "implied_breakeven_oracle_us_per_call": breakeven_us,
            }
            print(
                f"[{fname:12s} {tier_key:5s}] B4={b4_w['median']:6.2f}ms (ov={b4_ov['median']:5.2f}, c={b4_c['median']:5.1f}) | "
                f"v7={v7_w['median']:6.2f}ms (ov={v7_ov['median']:5.2f}, c={v7_c['median']:5.1f}) | "
                f"speedup={speedup_med:.3f}x (cap={asymp_max_speedup:.2f}x, c*={breakeven_us:5.1f}us)",
                flush=True,
            )

    results["total_elapsed_s"] = time.perf_counter() - t_all
    out_path = V7_DIR / "oracle_cost_conversion_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"DONE: saved {out_path} in {results['total_elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
