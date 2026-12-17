"""Audit Round 24: Direct N=2048 Timing Cross-Check — Adaptive Method vs Legacy Dyadic Gaussian Tree.

Single-thread pinned (OMP/OPENBLAS/VECLIB/MKL/NUMEXPR=1), strictly interleaved across R=5
randomized rounds on Apple M3 Pro:
  - Regime A: Warm steady-state at 0 us/call (ZERO wrapper around b)
  - Regime B: Warm steady-state at 50 us/call (busy-wait 50 us per drift call)
  - Regime C: Cold start at N=2048 (Revolve, 3 isolated subprocesses per method)
  - Discontinuous check: BorelSwitch (H=inf) verifying tree raises ValueError while v7_stripped runs
  - Guardrail: _PoisonLeap installed during v7_stripped runs (assert poison_leap_calls == 0)
  - Cross-check against same_host_tree_vs_v7_results.json, outputs/SparseReplication/tree/table.csv,
    and audit_n2048_raw_wallclock_results.json.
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

import csv
import json
import math
import platform
import random
import subprocess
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

import blind as _blind  # noqa: E402
import leap as _leap  # noqa: E402
import rebuilt as _rebuilt  # noqa: E402
from tree import tree as _tree  # noqa: E402
import adaptive_sparse_euler as _ase  # noqa: E402
from adaptive_sparse_euler import (  # noqa: E402
    AdaptiveSignedSeries3D,
    ExactHybridSparseSampler3D,
)

N_STEPS = 2048
BASE_SEED = 2026121624


def _borel_switch(x: Sequence[float]) -> Tuple[float, float, float]:
    s3 = 1.2 / math.sqrt(3.0)
    b0 = s3 if float(x[1]) >= 0.0 else -s3
    b1 = -s3 if float(x[0]) >= 0.0 else s3
    b2 = s3 if math.sin(3.0 * float(x[2])) >= 0.0 else -s3
    return (b0, b1, b2)


def _get_fields() -> List[Dict[str, Any]]:
    out = []
    for name in ("revolve", "creases", "orbit"):
        m = next(x for x in _blind.models if x.name == name)
        out.append({"name": name, "L": float(m.L), "H": float(m.H), "dates": tuple(m.dates), "b": m.b})
    out.append({
        "name": "borel_switch",
        "L": 1.2,
        "H": math.inf,
        "dates": (512, 1024, 1536, 2048),
        "b": _borel_switch,
    })
    return out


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


def _summarize(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    p10, q25, med, q75, p90 = np.percentile(arr, [10, 25, 50, 75, 90])
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    cv = float(100.0 * std / mean) if mean > 0 else 0.0
    return {
        "n": int(arr.size),
        "median": float(med),
        "mean": mean,
        "std": std,
        "cv_pct": cv,
        "p10": float(p10),
        "iqr": float(q75 - q25),
        "p90": float(p90),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _make_sampler(method: str, spec: Dict[str, Any], b_fn: Callable) -> Any:
    L, H, dates = spec["L"], spec["H"], spec["dates"]
    obs_steps = list(dates)
    if method == "tree_legacy":
        return _tree.setup(b_fn, L, H, N_STEPS, list(dates))
    if method == "v7_stripped":
        return AdaptiveSignedSeries3D(b_fn, L, N_STEPS, obs_steps, m_target=0.045, direct_euler_cutoff=0)
    if method == "v7_old_hybrid":
        return ExactHybridSparseSampler3D(b_fn, L, H, N_STEPS, list(dates))
    if method == "B4_rebuilt":
        return _rebuilt.setup(b_fn, L, None if math.isinf(H) else H, N_STEPS, list(dates))
    if method == "B2_leap_c99":
        return _leap.setup(b_fn, L, H, N_STEPS, list(dates))
    raise ValueError(method)


def _cold_worker(method: str, field_name: str, seed: int) -> None:
    t_start = time.perf_counter()
    spec = next(f for f in _get_fields() if f["name"] == field_name)
    compile_ms = 0.0
    t_c0 = time.perf_counter()
    if method == "tree_legacy":
        _tree._native()
        compile_ms = (time.perf_counter() - t_c0) * 1e3
    elif method == "B2_leap_c99":
        _leap._kernel()
        compile_ms = (time.perf_counter() - t_c0) * 1e3

    t_s0 = time.perf_counter()
    sampler = _make_sampler(method, spec, spec["b"])
    setup_ms = (time.perf_counter() - t_s0) * 1e3

    t_d0 = time.perf_counter()
    c_d0 = time.process_time()
    out = np.asarray(sampler.draw(seed), dtype=np.float64)
    first_draw_ms = (time.perf_counter() - t_d0) * 1e3
    first_draw_cpu_ms = (time.process_time() - c_d0) * 1e3
    assert out.shape == (len(spec["dates"]), 3) and np.isfinite(out).all()
    total_in_proc_ms = (time.perf_counter() - t_start) * 1e3
    res = {
        "method": method,
        "field": field_name,
        "N": N_STEPS,
        "route": getattr(sampler, "route", method),
        "compile_ms": compile_ms,
        "setup_ms": setup_ms,
        "first_draw_ms": first_draw_ms,
        "first_draw_cpu_ms": first_draw_cpu_ms,
        "cold_compile_setup_draw1_ms": compile_ms + setup_ms + first_draw_ms,
        "total_in_proc_ms": total_in_proc_ms,
        "calls": int(sampler.last.get("calls", -1)),
    }
    print("COLD_JSON:" + json.dumps(res))


def run_cold_n2048() -> Dict[str, Any]:
    methods = ["tree_legacy", "v7_stripped", "v7_old_hybrid", "B4_rebuilt", "B2_leap_c99"]
    n_trials = 3
    out: Dict[str, Any] = {"field": "revolve", "N": N_STEPS, "n_trials": n_trials, "methods": {}}
    env = dict(os.environ)
    for m in methods:
        trials = []
        for r in range(n_trials):
            seed = BASE_SEED + 1000 + r * 37
            t0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, "-B", __file__, "--cold-worker", m, "revolve", str(seed)],
                capture_output=True,
                text=True,
                check=True,
                env=env,
            )
            sub_wall_ms = (time.perf_counter() - t0) * 1e3
            parsed = None
            for line in proc.stdout.splitlines():
                if line.startswith("COLD_JSON:"):
                    parsed = json.loads(line[len("COLD_JSON:"):])
                    break
            assert parsed is not None, f"Missing COLD_JSON: {proc.stdout} {proc.stderr}"
            parsed["subprocess_wall_ms"] = sub_wall_ms
            trials.append(parsed)
        out["methods"][m] = {
            "route": trials[0]["route"],
            "compile_ms": _summarize([t["compile_ms"] for t in trials]),
            "setup_ms": _summarize([t["setup_ms"] for t in trials]),
            "first_draw_ms": _summarize([t["first_draw_ms"] for t in trials]),
            "cold_compile_setup_draw1_ms": _summarize([t["cold_compile_setup_draw1_ms"] for t in trials]),
            "subprocess_wall_ms": _summarize([t["subprocess_wall_ms"] for t in trials]),
            "trials": trials,
        }
        print(
            f"[COLD N=2048] {m:14s}: compile={out['methods'][m]['compile_ms']['median']:6.1f}ms "
            f"setup={out['methods'][m]['setup_ms']['median']:6.2f}ms "
            f"draw1={out['methods'][m]['first_draw_ms']['median']:6.2f}ms "
            f"total1={out['methods'][m]['cold_compile_setup_draw1_ms']['median']:7.2f}ms",
            flush=True,
        )
    return out


def run_warm_regime(us_per_call: float, n_rounds: int, n_paths_per_round: int) -> Dict[str, Any]:
    # Precompile native kernels
    _tree._native()
    _leap._kernel()

    fields = _get_fields()
    all_methods = ["tree_legacy", "v7_stripped", "v7_old_hybrid", "B4_rebuilt", "B2_leap_c99"]
    rng = random.Random(BASE_SEED + int(us_per_call * 100))

    poison_leap_calls = 0
    orig_leap_setup = _leap.setup

    def _poison_leap_setup(*args, **kwargs):
        nonlocal poison_leap_calls
        poison_leap_calls += 1
        raise RuntimeError("POISON_LEAP_CALLED_DURING_V7_STRIPPED")

    out: Dict[str, Any] = {
        "us_per_call": us_per_call,
        "n_rounds": n_rounds,
        "n_paths_per_round": n_paths_per_round,
        "poison_leap_calls": 0,
        "fields": {},
    }

    for f_idx, spec in enumerate(fields):
        fname = spec["name"]
        is_disc = math.isinf(spec["H"])
        b_fn = spec["b"] if us_per_call == 0.0 else _wrap_busy_wait(spec["b"], us_per_call)

        tree_error = None
        if is_disc:
            try:
                _tree.setup(b_fn, spec["L"], spec["H"], N_STEPS, list(spec["dates"]))
            except Exception as e:
                tree_error = f"{type(e).__name__}: {e}"

        active = [m for m in all_methods if not (is_disc and m in ("tree_legacy", "B2_leap_c99"))]
        samplers: Dict[str, Any] = {}
        setup_ms: Dict[str, float] = {}

        for m in active:
            if m == "v7_stripped":
                _leap.setup = _poison_leap_setup
            try:
                t0 = time.perf_counter()
                samplers[m] = _make_sampler(m, spec, b_fn)
                setup_ms[m] = (time.perf_counter() - t0) * 1e3
                w = np.asarray(samplers[m].draw(BASE_SEED + 777 + f_idx), dtype=np.float64)
                assert w.shape == (len(spec["dates"]), 3) and np.isfinite(w).all()
            finally:
                _leap.setup = orig_leap_setup

        per_path_wall: Dict[str, List[float]] = {m: [] for m in active}
        per_path_cpu: Dict[str, List[float]] = {m: [] for m in active}
        per_path_calls: Dict[str, List[float]] = {m: [] for m in active}
        round_medians: Dict[str, List[float]] = {m: [] for m in active}

        for r in range(n_rounds):
            order = list(active)
            rng.shuffle(order)
            for m in order:
                if m == "v7_stripped":
                    _leap.setup = _poison_leap_setup
                r_walls = []
                try:
                    for p in range(n_paths_per_round):
                        seed = BASE_SEED + 500000 + f_idx * 10000 + r * 100 + p
                        t0 = time.perf_counter()
                        c0 = time.process_time()
                        x = np.asarray(samplers[m].draw(seed), dtype=np.float64)
                        dw = (time.perf_counter() - t0) * 1e3
                        dc = (time.process_time() - c0) * 1e3
                        assert x.shape == (len(spec["dates"]), 3) and np.isfinite(x).all()
                        r_walls.append(dw)
                        per_path_wall[m].append(dw)
                        per_path_cpu[m].append(dc)
                        per_path_calls[m].append(float(samplers[m].last.get("calls", -1)))
                finally:
                    _leap.setup = orig_leap_setup
                round_medians[m].append(float(np.median(r_walls)))

        f_entry: Dict[str, Any] = {
            "field": fname,
            "L": spec["L"],
            "H": "inf" if is_disc else spec["H"],
            "K": len(spec["dates"]),
            "N": N_STEPS,
            "tree_inapplicable_error": tree_error,
            "methods": {},
        }
        for m in active:
            w_sum = _summarize(per_path_wall[m])
            c_sum = _summarize(per_path_cpu[m])
            cl_sum = _summarize(per_path_calls[m])
            cpu_over_wall = float(sum(per_path_cpu[m]) / sum(per_path_wall[m])) if sum(per_path_wall[m]) > 0 else 0.0
            f_entry["methods"][m] = {
                "route": getattr(samplers[m], "route", m),
                "setup_warm_ms": setup_ms[m],
                "wall_ms": w_sum,
                "cpu_ms": c_sum,
                "cpu_over_wall": cpu_over_wall,
                "calls": cl_sum,
                "round_medians_ms": round_medians[m],
            }

        if not is_disc:
            t_med = f_entry["methods"]["tree_legacy"]["wall_ms"]["median"]
            v_med = f_entry["methods"]["v7_stripped"]["wall_ms"]["median"]
            t_calls = f_entry["methods"]["tree_legacy"]["calls"]["mean"]
            v_calls = f_entry["methods"]["v7_stripped"]["calls"]["mean"]
            f_entry["v7_stripped_vs_tree_speedup"] = float(t_med / v_med)
            f_entry["v7_stripped_round_wins_vs_tree"] = int(
                sum(1 for vr, tr in zip(round_medians["v7_stripped"], round_medians["tree_legacy"]) if vr < tr)
            )
            f_entry["tree_over_v7_call_ratio"] = float(t_calls / v_calls)
            if us_per_call == 0.0 and t_calls > v_calls:
                # Solve v_wall0 + v_calls * c = t_wall0 + t_calls * c => c = (v_wall0 - t_wall0) / (t_calls - v_calls)
                c_break_ms = (v_med - t_med) / (t_calls - v_calls)
                f_entry["oracle_breakeven_us_per_call"] = float(c_break_ms * 1e3)

        out["fields"][fname] = f_entry
        parts = [f"{m}={f_entry['methods'][m]['wall_ms']['median']:.3f}ms({f_entry['methods'][m]['calls']['mean']:.0f}c)" for m in active]
        print(f"[WARM {us_per_call:2.0f}us] {fname:13s}: " + " | ".join(parts), flush=True)

    out["poison_leap_calls"] = poison_leap_calls
    assert poison_leap_calls == 0, f"Poison leap triggered {poison_leap_calls} times!"
    return out


def load_historical_cross_check() -> Dict[str, Any]:
    hist: Dict[str, Any] = {}
    p1 = V7_DIR / "same_host_tree_vs_v7_results.json"
    if p1.exists():
        d = json.loads(p1.read_text())
        hist["same_host_tree_vs_v7_N2048"] = {
            k: {
                m: {
                    "route": mv["route"],
                    "wall_med": mv["wall_ms"]["median"],
                    "wall_mean": mv["wall_ms"]["mean"],
                    "calls_mean": mv["calls"]["mean"],
                }
                for m, mv in v["methods"].items()
            }
            for k, v in d.get("warm_run", {}).items()
            if "2048" in k
        }
    p2 = REPL / "tree" / "table.csv"
    if p2.exists():
        rows = []
        with p2.open() as f:
            for r in csv.DictReader(f):
                if r.get("N") == "2048":
                    rows.append({
                        "field": r["field"],
                        "arm": r["arm"],
                        "reps": int(r["reps"]),
                        "calls_mean": float(r["calls"]),
                        "wall_ms_mean": float(r["wall_ms"]),
                        "wall_ms_med": float(r["wall_ms_med"]),
                    })
        hist["legacy_tree_table_csv_N2048"] = rows
    p3 = V7_DIR / "audit_n2048_raw_wallclock_results.json"
    if p3.exists():
        d = json.loads(p3.read_text())
        hist["round23_raw_wallclock_N2048"] = {
            fname: {
                m: (
                    mv["wall_ms"]["median"]
                    if isinstance(mv.get("wall_ms"), dict)
                    else mv.get("median_ms_per_path", mv.get("median_ms"))
                )
                for m, mv in fv.get("methods", {}).items()
                if m in ("v7_stripped", "v7_old_hybrid", "B4_rebuilt", "B2_leap_c99")
            }
            for fname, fv in d.get("fields", {}).items()
        }
    return hist


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--cold-worker":
        _cold_worker(sys.argv[2], sys.argv[3], int(sys.argv[4]))
        return

    t0 = time.perf_counter()
    cold = run_cold_n2048()
    warm_0 = run_warm_regime(0.0, n_rounds=5, n_paths_per_round=20)
    warm_50 = run_warm_regime(50.0, n_rounds=5, n_paths_per_round=6)
    hist = load_historical_cross_check()

    # Cold-start break-even path count M_break on Revolve at 0us:
    # M * v7_warm + v7_cold_setup = M * tree_warm + tree_cold_compile_setup
    tree_compile = cold["methods"]["tree_legacy"]["compile_ms"]["median"] + cold["methods"]["tree_legacy"]["setup_ms"]["median"]
    v7_setup = cold["methods"]["v7_stripped"]["setup_ms"]["median"]
    tree_warm_0 = warm_0["fields"]["revolve"]["methods"]["tree_legacy"]["wall_ms"]["median"]
    v7_warm_0 = warm_0["fields"]["revolve"]["methods"]["v7_stripped"]["wall_ms"]["median"]
    m_break_revolve_0us = (tree_compile - v7_setup) / max(v7_warm_0 - tree_warm_0, 1e-9)

    report = {
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "thread_pinning": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        },
        "cold_start_N2048_revolve": cold,
        "warm_0us_N2048": warm_0,
        "warm_50us_N2048": warm_50,
        "breakeven_summary": {
            "revolve_0us_cold_compile_amortization_paths_M": float(m_break_revolve_0us),
            "oracle_breakeven_us_per_call": {
                fname: warm_0["fields"][fname].get("oracle_breakeven_us_per_call")
                for fname in ("revolve", "creases", "orbit")
            },
        },
        "historical_cross_check": hist,
        "total_elapsed_s": time.perf_counter() - t0,
    }
    out_path = V7_DIR / "audit_n2048_adaptive_vs_tree_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"DONE in {report['total_elapsed_s']:.2f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
