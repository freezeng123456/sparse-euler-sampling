"""Same-machine, same-session, same-output empirical benchmark:
Dyadic Gaussian Tree (tree) vs B2 (leap) vs B4 (rebuilt) vs v7_adaptive_series vs v7_hybrid.

Strictly separates:
  1. Cold start (fresh Python subprocess per method: compile + setup + first draw,
     plus full subprocess wall time).
  2. Warm run (pre-compiled, pre-setup, 1 warmup draw, then alternating order per replicate
     recording per-path wall_ms, cpu_ms, calls, median, IQR, mean, max, and exact output shapes).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPL = ROOT / "outputs" / "SparseReplication"
V7_DIR = ROOT / "v7_experiments"
OUT_DIR = V7_DIR / "same_host_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(V7_DIR), str(REPL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import blind as _blind  # noqa: E402
import leap as _leap  # noqa: E402
import rebuilt as _rebuilt  # noqa: E402
from tree import tree as _tree  # noqa: E402
from adaptive_sparse_euler import (  # noqa: E402
    AdaptiveSignedSeries3D,
    ExactHybridSparseSampler3D,
)

BASE_SEED = 2026121601


def _borel_switch(x: Sequence[float]) -> Tuple[float, float, float]:
    s3 = 1.2 / math.sqrt(3.0)
    b0 = s3 if float(x[1]) >= 0.0 else -s3
    b1 = -s3 if float(x[0]) >= 0.0 else s3
    b2 = s3 if math.sin(3.0 * float(x[2])) >= 0.0 else -s3
    return (b0, b1, b2)


def _get_field_spec(field_name: str) -> Dict[str, Any]:
    for m in _blind.models:
        if m.name == field_name:
            return {"name": m.name, "L": m.L, "H": m.H, "dates": tuple(m.dates), "b": m.b}
    if field_name == "borel_switch":
        return {
            "name": "borel_switch",
            "L": 1.2,
            "H": math.inf,
            "dates": (512, 1024, 1536, 2048),
            "b": _borel_switch,
        }
    raise ValueError(f"Unknown field: {field_name}")


def _make_sampler(method: str, spec: Dict[str, Any], N: int) -> Any:
    b, L, H, dates = spec["b"], spec["L"], spec["H"], spec["dates"]
    obs_steps = [d * (N // 2048) for d in dates]
    if method == "tree":
        return _tree.setup(b, L, H, N, list(dates))
    if method == "B2_c_leap":
        return _leap.setup(b, L, H, N, list(dates))
    if method == "B4_rebuilt":
        return _rebuilt.setup(b, L, None if math.isinf(H) else H, N, list(dates))
    if method == "v7_adaptive_series":
        return AdaptiveSignedSeries3D(b, L, N, obs_steps, m_target=0.045)
    if method == "v7_hybrid":
        return ExactHybridSparseSampler3D(b, L, H, N, list(dates))
    raise ValueError(f"Unknown method: {method}")


def _energy_perm_p(X: np.ndarray, Y: np.ndarray, n_perm: int = 200, seed: int = 12345) -> Tuple[float, float]:
    n, m = X.shape[0], Y.shape[0]
    Xf = X.reshape(n, -1)
    Yf = Y.reshape(m, -1)
    Z = np.vstack([Xf, Yf])
    sq = np.sum(Z * Z, axis=1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T), 0.0))

    def _stat(ix: np.ndarray, iy: np.ndarray) -> float:
        d_xy = D[np.ix_(ix, iy)].mean()
        d_xx = D[np.ix_(ix, ix)].sum() / max(n * (n - 1), 1)
        d_yy = D[np.ix_(iy, iy)].sum() / max(m * (m - 1), 1)
        return float(max(0.0, 2.0 * d_xy - d_xx - d_yy))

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
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "median": float(med),
        "iqr": float(q75 - q25),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _cold_worker(method: str, field_name: str, N: int, seed: int) -> None:
    """Runs inside a fresh isolated subprocess (`python3 -B`) to measure true cold start."""
    t_start = time.perf_counter()
    spec = _get_field_spec(field_name)
    b, L, H, dates = spec["b"], spec["L"], spec["H"], spec["dates"]
    obs_steps = [d * (N // 2048) for d in dates]

    # Measure native compile separately where applicable
    compile_ms = 0.0
    t_c0 = time.perf_counter()
    if method == "tree":
        _tree._native()
        compile_ms = (time.perf_counter() - t_c0) * 1e3
    elif method == "B2_c_leap":
        _leap._kernel()
        compile_ms = (time.perf_counter() - t_c0) * 1e3
    elif method == "v7_hybrid":
        # v7_hybrid only compiles leap kernel if it routes to c_reflection_leap (N <= 2^23 and H finite)
        pass

    t_s0 = time.perf_counter()
    sampler = _make_sampler(method, spec, N)
    setup_ms = (time.perf_counter() - t_s0) * 1e3
    if method == "v7_hybrid" and getattr(sampler, "route", "") == "c_reflection_leap":
        # Setup included _leap._kernel() compile; record both combined and note it
        pass

    t_d0 = time.perf_counter()
    c_d0 = time.process_time()
    path = np.asarray(sampler.draw(seed), dtype=np.float64)
    first_draw_ms = (time.perf_counter() - t_d0) * 1e3
    first_draw_cpu_ms = (time.process_time() - c_d0) * 1e3

    assert path.shape == (len(dates), 3) and np.isfinite(path).all(), f"Bad shape {path.shape}"
    total_in_proc_ms = (time.perf_counter() - t_start) * 1e3
    res = {
        "method": method,
        "field": field_name,
        "N": N,
        "route": getattr(sampler, "route", method),
        "compile_ms": compile_ms,
        "setup_ms": setup_ms,
        "first_draw_ms": first_draw_ms,
        "first_draw_cpu_ms": first_draw_cpu_ms,
        "cold_compile_setup_draw1_ms": compile_ms + setup_ms + first_draw_ms,
        "total_in_proc_ms": total_in_proc_ms,
        "calls": int(sampler.last.get("calls", -1)),
        "shape": list(path.shape),
    }
    print("COLD_JSON:" + json.dumps(res))


def run_cold_start_suite() -> Dict[str, Any]:
    methods = ["tree", "B2_c_leap", "B4_rebuilt", "v7_adaptive_series", "v7_hybrid"]
    cases = [("revolve", 1 << 22), ("revolve", 1 << 36)]
    n_cold_trials = 3
    out: Dict[str, Any] = {"n_trials_per_cell": n_cold_trials, "cases": {}}
    for field_name, N in cases:
        key = f"{field_name}_N{N}"
        out["cases"][key] = {}
        for m in methods:
            trials = []
            for r in range(n_cold_trials):
                seed = BASE_SEED + 10000 + r * 31
                t0 = time.perf_counter()
                proc = subprocess.run(
                    [sys.executable, "-B", __file__, "--cold-worker", m, field_name, str(N), str(seed)],
                    capture_output=True,
                    text=True,
                    check=True,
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
            out["cases"][key][m] = {
                "compile_ms_med": _summarize([t["compile_ms"] for t in trials])["median"],
                "setup_ms_med": _summarize([t["setup_ms"] for t in trials])["median"],
                "first_draw_ms_med": _summarize([t["first_draw_ms"] for t in trials])["median"],
                "cold_compile_setup_draw1_ms": _summarize([t["cold_compile_setup_draw1_ms"] for t in trials]),
                "subprocess_wall_ms": _summarize([t["subprocess_wall_ms"] for t in trials]),
                "route": trials[0]["route"],
                "trials": trials,
            }
            print(
                f"[COLD] {key} {m:18s}: compile={out['cases'][key][m]['compile_ms_med']:7.1f}ms "
                f"setup={out['cases'][key][m]['setup_ms_med']:7.1f}ms "
                f"draw1={out['cases'][key][m]['first_draw_ms_med']:7.2f}ms "
                f"total1={out['cases'][key][m]['cold_compile_setup_draw1_ms']['median']:8.2f}ms "
                f"subproc={out['cases'][key][m]['subprocess_wall_ms']['median']:8.1f}ms",
                flush=True,
            )
    return out


def run_warm_suite() -> Dict[str, Any]:
    # Pre-compile native kernels once before warm suite
    _tree._native()
    _leap._kernel()

    plan = [
        ("revolve", [2048, 1 << 22, 1 << 28, 1 << 36]),
        ("creases", [2048, 1 << 22, 1 << 28, 1 << 36]),
        ("orbit", [2048, 1 << 22, 1 << 28, 1 << 36]),
        ("shear", [1 << 22, 1 << 36]),
        ("borel_switch", [1 << 22, 1 << 36]),
    ]
    all_methods = ["tree", "B2_c_leap", "B4_rebuilt", "v7_adaptive_series", "v7_hybrid"]
    results: Dict[str, Any] = {}

    for field_name, N_list in plan:
        spec = _get_field_spec(field_name)
        K = len(spec["dates"])
        is_disc = math.isinf(spec["H"])
        active_methods = [m for m in all_methods if not (is_disc and m in ("tree", "B2_c_leap"))]
        skipped_methods = [m for m in all_methods if m not in active_methods]

        for N in N_list:
            n_reps = 12 if N == (1 << 36) else 16
            cell_key = f"{field_name}_N{N}"
            samplers: Dict[str, Any] = {}
            setup_warm_ms: Dict[str, float] = {}
            for m in active_methods:
                t0 = time.perf_counter()
                samplers[m] = _make_sampler(m, spec, N)
                setup_warm_ms[m] = (time.perf_counter() - t0) * 1e3
                # 1 warmup draw (not timed)
                w = np.asarray(samplers[m].draw(BASE_SEED + 777), dtype=np.float64)
                assert w.shape == (K, 3) and np.isfinite(w).all()

            records: Dict[str, Dict[str, List[float]]] = {
                m: {"wall_ms": [], "cpu_ms": [], "calls": []} for m in active_methods
            }
            paths: Dict[str, List[np.ndarray]] = {m: [] for m in active_methods}

            # Strictly alternating order per replicate
            for rep in range(n_reps):
                rot = rep % len(active_methods)
                order = active_methods[rot:] + active_methods[:rot]
                for m_idx, m in enumerate(order):
                    seed = BASE_SEED + 500000 + hash((field_name, N)) % 100000 + rep * 17 + all_methods.index(m)
                    t0 = time.perf_counter()
                    c0 = time.process_time()
                    x = np.asarray(samplers[m].draw(seed), dtype=np.float64)
                    dt_wall = (time.perf_counter() - t0) * 1e3
                    dt_cpu = (time.process_time() - c0) * 1e3
                    assert x.shape == (K, 3) and x.dtype == np.float64 and np.isfinite(x).all()
                    records[m]["wall_ms"].append(dt_wall)
                    records[m]["cpu_ms"].append(dt_cpu)
                    records[m]["calls"].append(float(samplers[m].last.get("calls", -1)))
                    paths[m].append(x)

            # Save paths .npz for forensic verification
            npz_dict = {m: np.stack(paths[m], axis=0) for m in active_methods}
            npz_path = OUT_DIR / f"paths_{field_name}_{N}.npz"
            np.savez(npz_path, **npz_dict)

            # Pairwise Energy-distance consistency check vs B4_rebuilt (and tree if active)
            dist_checks: Dict[str, Any] = {}
            ref_m = "B4_rebuilt"
            for m in active_methods:
                if m == ref_m:
                    continue
                ed, ep = _energy_perm_p(npz_dict[m], npz_dict[ref_m], n_perm=200, seed=BASE_SEED + N % 997)
                dist_checks[f"{m}_vs_{ref_m}"] = {"energy_dist": ed, "perm_p": ep}

            cell_summary: Dict[str, Any] = {
                "field": field_name,
                "L": spec["L"],
                "H": "inf" if is_disc else spec["H"],
                "K": K,
                "N": N,
                "n_reps": n_reps,
                "output_shape": [n_reps, K, 3],
                "skipped_inapplicable": {m: "H=inf (discontinuous drift)" for m in skipped_methods},
                "npz_file": str(npz_path.relative_to(ROOT)),
                "methods": {},
                "dist_checks_vs_B4": dist_checks,
            }
            for m in active_methods:
                cell_summary["methods"][m] = {
                    "route": getattr(samplers[m], "route", m),
                    "setup_warm_ms": setup_warm_ms[m],
                    "wall_ms": _summarize(records[m]["wall_ms"]),
                    "cpu_ms": _summarize(records[m]["cpu_ms"]),
                    "calls": _summarize(records[m]["calls"]),
                }
            results[cell_key] = cell_summary
            summary_str = " | ".join(
                f"{m}={cell_summary['methods'][m]['wall_ms']['median']:.2f}ms"
                for m in active_methods
            )
            print(f"[WARM] {cell_key:24s} (K={K:3d}, n={n_reps:2d}): {summary_str}", flush=True)

    return results


def _host_info() -> Dict[str, Any]:
    def _cmd(args: List[str]) -> str:
        try:
            return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip().splitlines()[0]
        except Exception as e:
            return f"err:{e}"

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_brand": _cmd(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "cc": _cmd([os.environ.get("CC", "cc"), "--version"]),
        "cxx": _cmd([os.environ.get("CXX", "c++"), "--version"]),
    }


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--cold-worker":
        _cold_worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
        return

    t0 = time.perf_counter()
    host = _host_info()
    print("=== Host Info ===", json.dumps(host, ensure_ascii=False), flush=True)
    cold = run_cold_start_suite()
    warm = run_warm_suite()
    total_s = time.perf_counter() - t0
    report = {
        "host": host,
        "cold_start": cold,
        "warm_run": warm,
        "total_elapsed_s": total_s,
    }
    out_json = V7_DIR / "same_host_tree_vs_v7_results.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"DONE: saved {out_json} in {total_s:.2f}s", flush=True)


if __name__ == "__main__":
    main()
