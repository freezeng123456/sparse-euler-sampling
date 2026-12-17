"""Strict Equal-Resource Error & Runtime Reproducibility Audit.

Verifies whether BOTH error (mean, SE, RMSE vs ground truth) and wall-clock runtime
reproduce under strictly equal hardware/software resources:
  1. Single-thread pinned environment (OMP/OPENBLAS/VECLIB/MKL/NUMEXPR=1) verified
     by measuring both wall-clock (perf_counter) and CPU time (process_time) per slot.
  2. Interleaved randomized-order multi-round design (R = 5 rounds per regime) with
     gc.collect() before every slot to eliminate sequential thermal/cache bias.
  3. Exact wall-clock budget (T_budget = 0.35s per slot; B1_euler_vec uses small
     chunks of 64 paths to prevent budget overshoot).
  4. _PoisonLeap enforced on all v7_stripped runs (poison_leap_calls == 0).
  5. Direct replication delta check against prior audit_iso_error_wallclock_results.json.
"""
from __future__ import annotations

import gc
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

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
THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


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


def revolve_vec(X: np.ndarray) -> np.ndarray:
    a, b, c = X[:, 0], X[:, 1], X[:, 2]
    v = 1.125 / _ROOT3
    w = 3.25 / 3.0
    return np.column_stack(
        [
            v * np.sin(w * (a + 2.0 * b + 2.0 * c) + 0.375),
            v * np.sin(w * (2.0 * a + b - 2.0 * c) - 1.125),
            v * np.sin(w * (-2.0 * a + 2.0 * b - c) + 0.625),
        ]
    )


def borel_switch_vec(X: np.ndarray) -> np.ndarray:
    s0 = np.where(X[:, 0] >= 0.0, 1.0, -1.0)
    s1 = np.where(X[:, 1] >= 0.0, 1.0, -1.0)
    s2 = np.where(X[:, 2] >= 0.0, 1.0, -1.0)
    c = 1.2 / _ROOT3
    return np.column_stack([c * s1, -c * s0, c * s2])


def eval_f1(path: np.ndarray) -> float:
    r_last = math.sqrt(float(np.dot(path[-1], path[-1])))
    return (1.0 if r_last > 1.5 else 0.0) + 0.5 * float(path[0, 0] * path[-1, 1])


def eval_f1_batch(paths: np.ndarray) -> np.ndarray:
    r_last = np.linalg.norm(paths[:, -1, :], axis=1)
    return (r_last > 1.5).astype(np.float64) + 0.5 * paths[:, 0, 0] * paths[:, -1, 1]


def _calibrate_scalar_iters(target_us: float) -> Tuple[int, float]:
    if target_us <= 0.0:
        return 0, 0.0

    def spin(iters: int) -> float:
        a, b, c = 0.31, -0.47, 0.89
        for _ in range(iters):
            a = math.sin(a + 0.13) + math.cos(b - 0.17)
            b = math.sin(b + 0.19) - math.cos(c + 0.23)
            c = math.cos(c - 0.29) + math.sin(a + 0.31)
        return a + b + c

    spin(200)
    t0 = time.perf_counter()
    for _ in range(400):
        spin(100)
    dt_ns = (time.perf_counter() - t0) * 1e9 / (400 * 100)
    iters = max(1, int(round((target_us * 1000.0) / max(dt_ns, 1.0))))
    t1 = time.perf_counter()
    for _ in range(400):
        spin(iters)
    eff_us = (time.perf_counter() - t1) * 1e6 / 400.0
    return iters, round(eff_us, 2)


def _wrap_single(b_fn, spin_iters: int):
    cnt = [0]

    def wrapped(x):
        cnt[0] += 1
        out = b_fn(x)
        if spin_iters > 0:
            a, b, c = float(x[0]), float(x[1]), float(x[2])
            for _ in range(spin_iters):
                a = math.sin(a + 0.13) + math.cos(b - 0.17)
                b = math.sin(b + 0.19) - math.cos(c + 0.23)
                c = math.cos(c - 0.29) + math.sin(a + 0.31)
            if a == 1e300:
                return (0.0, 0.0, 0.0)
        return out

    return wrapped, cnt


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


def coarse_single_path(b_fn, N_coarse: int, obs_times: Sequence[float], rng: np.random.Generator) -> np.ndarray:
    x0 = x1 = x2 = 0.0
    out = np.empty((len(obs_times), 3), dtype=np.float64)
    prev = 0.0
    for idx, t_target in enumerate(obs_times):
        seg = t_target - prev
        prev = t_target
        n_sub = max(1, int(round(seg * N_coarse)))
        dt = seg / n_sub
        sdt = math.sqrt(dt)
        gn = rng.standard_normal((n_sub, 3))
        for j in range(n_sub):
            b0, b1, b2 = b_fn((x0, x1, x2))
            g = gn[j]
            x0 += dt * b0 + sdt * float(g[0])
            x1 += dt * b1 + sdt * float(g[1])
            x2 += dt * b2 + sdt * float(g[2])
        out[idx, 0] = x0
        out[idx, 1] = x1
        out[idx, 2] = x2
    return out


def euler_vec_chunk(b_vec, N: int, obs_steps: Sequence[int], M: int, rng: np.random.Generator) -> np.ndarray:
    dt = 1.0 / N
    sdt = math.sqrt(dt)
    x = np.zeros((M, 3), dtype=np.float64)
    out = np.empty((M, len(obs_steps), 3), dtype=np.float64)
    obs_map = {s: i for i, s in enumerate(obs_steps)}
    for step in range(1, N + 1):
        x = x + dt * b_vec(x) + sdt * rng.standard_normal((M, 3))
        if step in obs_map:
            out[:, obs_map[step], :] = x
    return out


def run_timed_slot_single(
    draw_fn: Callable[[np.random.Generator], np.ndarray],
    cnt: List[int],
    budget_s: float,
    seed: int,
    poison_leap: bool = False,
) -> Dict[str, object]:
    gc.collect()
    rng = np.random.default_rng(seed)
    poison = _PoisonLeap()
    orig_leap = ase._leap_mod
    if poison_leap:
        ase._leap_mod = poison
    try:
        _ = draw_fn(rng)
        cnt[0] = 0
        vals: List[float] = []
        w0 = time.perf_counter()
        c0 = time.process_time()
        while True:
            p = draw_fn(rng)
            vals.append(eval_f1(p))
            el = time.perf_counter() - w0
            if el >= budget_s:
                break
        cpu_s = time.process_time() - c0
        arr = np.asarray(vals, dtype=np.float64)
        n = len(arr)
        return {
            "M": n,
            "wall_s": el,
            "cpu_s": cpu_s,
            "cpu_wall_ratio": cpu_s / max(el, 1e-12),
            "ms_per_path": el * 1000.0 / n,
            "calls_per_path": cnt[0] / n,
            "vals": arr,
            "poison_leap_calls": len(poison.access_log) if poison_leap else 0,
        }
    finally:
        if poison_leap:
            ase._leap_mod = orig_leap


def run_timed_slot_vec(
    b_vec,
    N: int,
    dates: Sequence[int],
    budget_s: float,
    seed: int,
    chunk_M: int = 64,
) -> Dict[str, object]:
    gc.collect()
    rng = np.random.default_rng(seed)
    _ = euler_vec_chunk(b_vec, N, dates, chunk_M, rng)
    chunks: List[np.ndarray] = []
    w0 = time.perf_counter()
    c0 = time.process_time()
    while True:
        p = euler_vec_chunk(b_vec, N, dates, chunk_M, rng)
        chunks.append(eval_f1_batch(p))
        el = time.perf_counter() - w0
        if el >= budget_s:
            break
    cpu_s = time.process_time() - c0
    arr = np.concatenate(chunks)
    n = len(arr)
    return {
        "M": n,
        "wall_s": el,
        "cpu_s": cpu_s,
        "cpu_wall_ratio": cpu_s / max(el, 1e-12),
        "ms_per_path": el * 1000.0 / n,
        "calls_per_path": float(N),
        "vals": arr,
        "poison_leap_calls": 0,
    }


def summarize_rounds(
    per_round: List[Dict[str, object]],
    ref_mean: float | None = None,
    ref_se: float = 0.0,
) -> Dict[str, object]:
    ms = np.array([r["ms_per_path"] for r in per_round], dtype=np.float64)
    walls = np.array([r["wall_s"] for r in per_round], dtype=np.float64)
    cpus = np.array([r["cpu_s"] for r in per_round], dtype=np.float64)
    ratios = np.array([r["cpu_wall_ratio"] for r in per_round], dtype=np.float64)
    Ms = np.array([r["M"] for r in per_round], dtype=np.float64)
    calls = np.array([r["calls_per_path"] for r in per_round], dtype=np.float64)
    all_vals = np.concatenate([r["vals"] for r in per_round])
    pooled_M = int(len(all_vals))
    pooled_mean = float(all_vals.mean())
    pooled_sd = float(all_vals.std(ddof=1))
    pooled_se = pooled_sd / math.sqrt(pooled_M)

    out: Dict[str, object] = {
        "R_rounds": len(per_round),
        "M_per_round": [int(x) for x in Ms],
        "M_total": pooled_M,
        "wall_s_mean": round(float(walls.mean()), 4),
        "wall_s_max": round(float(walls.max()), 4),
        "cpu_wall_ratio_mean": round(float(ratios.mean()), 4),
        "cpu_wall_ratio_max": round(float(ratios.max()), 4),
        "ms_per_path_mean": round(float(ms.mean()), 4),
        "ms_per_path_sd": round(float(ms.std(ddof=1)), 4),
        "ms_per_path_cv_pct": round(float(ms.std(ddof=1) / ms.mean() * 100.0), 2),
        "ms_per_path_min": round(float(ms.min()), 4),
        "ms_per_path_max": round(float(ms.max()), 4),
        "calls_per_path_mean": round(float(calls.mean()), 2),
        "f1_pooled_mean": round(pooled_mean, 5),
        "f1_pooled_sd": round(pooled_sd, 4),
        "f1_pooled_se": round(pooled_se, 5),
        "poison_leap_calls": int(sum(r["poison_leap_calls"] for r in per_round)),
    }
    if ref_mean is not None:
        err = pooled_mean - ref_mean
        comb_se = math.hypot(pooled_se, ref_se)
        out["f1_abs_err_vs_ref"] = round(abs(err), 5)
        out["f1_z_vs_ref"] = round(err / comb_se, 2) if comb_se > 0 else 0.0
    return out


def main() -> None:
    t0 = time.perf_counter()
    env_threads = {k: os.environ.get(k, "<unset>") for k in THREAD_ENV_KEYS}
    spin_50, eff_50 = _calibrate_scalar_iters(50.0)
    print(f"Thread env: {env_threads}", flush=True)
    print(f"Calibrated 50us scalar work: iters={spin_50}, eff={eff_50} us/call", flush=True)

    # Load prior results for direct replication delta check
    prior_iso_path = _HERE / "audit_iso_error_wallclock_results.json"
    prior_eq_path = _HERE / "audit_n2048_equal_resource_results.json"
    prior_iso = json.loads(prior_iso_path.read_text(encoding="utf-8")) if prior_iso_path.exists() else {}
    prior_eq = json.loads(prior_eq_path.read_text(encoding="utf-8")) if prior_eq_path.exists() else {}

    m_rev = _blind.models[0]
    m_shr = _blind.models[3]
    R_ROUNDS = 5
    BUDGET_S = 0.35

    report: Dict[str, object] = {
        "env": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "thread_env": env_threads,
        },
        "protocol": {
            "R_rounds": R_ROUNDS,
            "budget_s_per_slot": BUDGET_S,
            "interleaved_randomized_order": True,
            "gc_collect_before_slot": True,
            "poison_leap_for_v7": True,
        },
        "spin_50_iters": spin_50,
        "eff_50_us": eff_50,
        "tracks": {},
    }

    # --- TRACK 1: N = 2048 Equal-Resource Interleaved (Revolve & BorelSwitch, 0us & 50us) ---
    t1_out: Dict[str, object] = {}
    for fname, b_s, b_v, L, H, dates, sbase in [
        ("Revolve_H_finite", m_rev.b, revolve_vec, m_rev.L, m_rev.H, m_rev.dates, 20266100),
        ("BorelSwitch_H_inf", borel_switch_single, borel_switch_vec, 1.2, math.inf, (512, 1024, 1536, 2048), 20266200),
    ]:
        N = 2048
        obs_map = {d: i for i, d in enumerate(dates)}
        obs_times = tuple(d / N for d in dates)
        gt = prior_eq.get("fields", {}).get(fname, {}).get("ground_truth", {})
        ref_mean = gt.get("f1_mean")
        ref_se = gt.get("f1_se", 0.0)

        for tier_label, sp_it, eff_u in [("0us", 0, 0.0), ("50us", spin_50, eff_50)]:
            key = f"{fname}_{tier_label}"
            methods: Dict[str, Callable[[int], Dict[str, object]]] = {}

            w_v7, c_v7 = _wrap_single(b_s, sp_it)
            sm_v7 = ase.AdaptiveSignedSeries3D(w_v7, L, N, list(dates), m_target=0.045, direct_euler_cutoff=0)
            methods["v7_stripped"] = lambda sd, s=sm_v7, c=c_v7: run_timed_slot_single(
                lambda rng: s.draw(rng), c, BUDGET_S, sd, poison_leap=True
            )

            w_b4, c_b4 = _wrap_single(b_s, sp_it)
            sm_b4 = _rebuilt.setup(w_b4, L, H, N, list(dates))
            methods["B4_rebuilt"] = lambda sd, s=sm_b4, c=c_b4: run_timed_slot_single(
                lambda rng: s.draw(int(rng.integers(1, 2**31))), c, BUDGET_S, sd
            )

            if math.isfinite(H):
                w_b2, c_b2 = _wrap_single(b_s, sp_it)
                sm_b2 = _real_leap.setup(w_b2, L, H, N, list(dates))
                methods["B2_leap_c99"] = lambda sd, s=sm_b2, c=c_b2: run_timed_slot_single(
                    lambda rng: s.draw(int(rng.integers(1, 2**31))), c, BUDGET_S, sd
                )

            w_b1, c_b1 = _wrap_single(b_s, sp_it)
            methods["B1_euler_loop"] = lambda sd, w=w_b1, c=c_b1: run_timed_slot_single(
                lambda rng: euler_single_path(w, N, obs_map, rng), c, BUDGET_S, sd
            )

            if sp_it == 0:
                methods["B1_euler_vec"] = lambda sd: run_timed_slot_vec(b_v, N, dates, BUDGET_S, sd, chunk_M=64)
                w_c16, c_c16 = _wrap_single(b_s, 0)
                methods["Coarse_N16"] = lambda sd, w=w_c16, c=c_c16: run_timed_slot_single(
                    lambda rng: coarse_single_path(w, 16, obs_times, rng), c, BUDGET_S, sd
                )

            order_rng = np.random.default_rng(sbase + sp_it)
            m_names = list(methods.keys())
            rounds_by_m: Dict[str, List[Dict[str, object]]] = {m: [] for m in m_names}
            round_orders: List[List[str]] = []

            for r in range(R_ROUNDS):
                perm = list(order_rng.permutation(m_names))
                round_orders.append(perm)
                for m_idx, m in enumerate(perm):
                    res = methods[m](sbase + sp_it * 10 + r * 100 + m_idx)
                    rounds_by_m[m].append(res)

            summary_m = {m: summarize_rounds(rounds_by_m[m], ref_mean, ref_se) for m in m_names}
            # Paired per-round speedup: B4 / v7
            paired_b4_over_v7 = [
                round(rounds_by_m["B4_rebuilt"][r]["ms_per_path"] / rounds_by_m["v7_stripped"][r]["ms_per_path"], 4)
                for r in range(R_ROUNDS)
            ]
            # Replication delta vs prior iso-error benchmark
            prior_reg = "R1_N2048_0us_SE0p03" if sp_it == 0 else "R2_N2048_50us_SE0p08"
            prior_f = prior_iso.get("regimes", {}).get(prior_reg, {}).get(fname, {})
            repl_delta = {}
            for m in m_names:
                if m in prior_f and isinstance(prior_f[m], dict) and "ms_per_path" in prior_f[m]:
                    p_ms = prior_f[m]["ms_per_path"]
                    n_ms = summary_m[m]["ms_per_path_mean"]
                    repl_delta[m] = round((n_ms - p_ms) / p_ms * 100.0, 2)

            t1_out[key] = {
                "N": N,
                "oracle_us": eff_u,
                "ref_f1_mean": ref_mean,
                "round_orders": round_orders,
                "methods": summary_m,
                "paired_speedup_v7_vs_B4_per_round": paired_b4_over_v7,
                "paired_speedup_v7_vs_B4_median": round(float(np.median(paired_b4_over_v7)), 4),
                "v7_beats_B4_rounds": f"{sum(x > 1.0 for x in paired_b4_over_v7)}/{R_ROUNDS}",
                "ms_delta_vs_prior_iso_pct": repl_delta,
            }
            print(f"\n=== Track 1: N=2048 {key} (R={R_ROUNDS} interleaved, {BUDGET_S}s/slot) ===", flush=True)
            for m, sv in summary_m.items():
                z_str = f"z={sv['f1_z_vs_ref']:+.2f}" if "f1_z_vs_ref" in sv else ""
                print(
                    f"  {m:15s}: M_tot={sv['M_total']:5d} | ms/p={sv['ms_per_path_mean']:7.3f} (CV={sv['ms_per_path_cv_pct']:4.1f}%) | "
                    f"cpu/wall={sv['cpu_wall_ratio_mean']:.3f} | F1={sv['f1_pooled_mean']:.4f}±{sv['f1_pooled_se']:.4f} {z_str}",
                    flush=True,
                )
            print(f"  >>> Paired v7 vs B4: {paired_b4_over_v7} (median {t1_out[key]['paired_speedup_v7_vs_B4_median']:.3f}x, delta_vs_prior={repl_delta})", flush=True)

    report["tracks"]["T1_N2048_interleaved"] = t1_out

    # --- TRACK 2: N = 2^36 Equal-Resource Interleaved (v7_stripped vs B4_rebuilt) ---
    t2_out: Dict[str, object] = {}
    N36 = 1 << 36
    scale36 = N36 // 2048
    for fname, b_s, L, H, dates2048, sbase in [
        ("Revolve_K7_H_fin", m_rev.b, m_rev.L, m_rev.H, m_rev.dates, 20266500),
        ("BorelSwitch_K4_H_inf", borel_switch_single, 1.2, math.inf, (512, 1024, 1536, 2048), 20266600),
        ("Shear_K256_H_fin", m_shr.b, m_shr.L, m_shr.H, m_shr.dates, 20266700),
    ]:
        obs36 = [d * scale36 for d in dates2048]
        for tier_label, sp_it, eff_u in [("0us", 0, 0.0), ("50us", spin_50, eff_50)]:
            key = f"{fname}_{tier_label}"
            methods = {}

            w_v7, c_v7 = _wrap_single(b_s, sp_it)
            sm_v7 = ase.AdaptiveSignedSeries3D(w_v7, L, N36, obs36, m_target=0.045, direct_euler_cutoff=0)
            methods["v7_stripped"] = lambda sd, s=sm_v7, c=c_v7: run_timed_slot_single(
                lambda rng: s.draw(rng), c, BUDGET_S, sd, poison_leap=True
            )

            w_b4, c_b4 = _wrap_single(b_s, sp_it)
            sm_b4 = _rebuilt.setup(w_b4, L, H, N36, list(dates2048))
            methods["B4_rebuilt"] = lambda sd, s=sm_b4, c=c_b4: run_timed_slot_single(
                lambda rng: s.draw(int(rng.integers(1, 2**31))), c, BUDGET_S, sd
            )

            order_rng = np.random.default_rng(sbase + sp_it)
            m_names = ["v7_stripped", "B4_rebuilt"]
            rounds_by_m = {m: [] for m in m_names}
            round_orders = []
            for r in range(R_ROUNDS):
                perm = list(order_rng.permutation(m_names))
                round_orders.append(perm)
                for m_idx, m in enumerate(perm):
                    rounds_by_m[m].append(methods[m](sbase + sp_it * 10 + r * 100 + m_idx))

            summary_m = {m: summarize_rounds(rounds_by_m[m]) for m in m_names}
            # Cross-method mean consistency check (Welch z between v7_stripped and B4_rebuilt)
            m_v7 = summary_m["v7_stripped"]["f1_pooled_mean"]
            m_b4 = summary_m["B4_rebuilt"]["f1_pooled_mean"]
            se_diff = math.hypot(summary_m["v7_stripped"]["f1_pooled_se"], summary_m["B4_rebuilt"]["f1_pooled_se"])
            z_v7_vs_b4 = round((m_v7 - m_b4) / se_diff, 2) if se_diff > 0 else 0.0

            paired_b4_over_v7 = [
                round(rounds_by_m["B4_rebuilt"][r]["ms_per_path"] / rounds_by_m["v7_stripped"][r]["ms_per_path"], 4)
                for r in range(R_ROUNDS)
            ]
            prior_f = prior_iso.get("regimes", {}).get("R3_N2e36_SE0p08", {}).get(key, {})
            repl_delta = {}
            for m in m_names:
                if m in prior_f and isinstance(prior_f[m], dict) and "ms_per_path" in prior_f[m]:
                    p_ms = prior_f[m]["ms_per_path"]
                    n_ms = summary_m[m]["ms_per_path_mean"]
                    repl_delta[m] = round((n_ms - p_ms) / p_ms * 100.0, 2)

            t2_out[key] = {
                "N": N36,
                "K": len(dates2048),
                "oracle_us": eff_u,
                "round_orders": round_orders,
                "methods": summary_m,
                "f1_welch_z_v7_vs_B4": z_v7_vs_b4,
                "paired_speedup_v7_vs_B4_per_round": paired_b4_over_v7,
                "paired_speedup_v7_vs_B4_median": round(float(np.median(paired_b4_over_v7)), 4),
                "v7_beats_B4_rounds": f"{sum(x > 1.0 for x in paired_b4_over_v7)}/{R_ROUNDS}",
                "ms_delta_vs_prior_iso_pct": repl_delta,
            }
            print(f"\n=== Track 2: N=2^36 {key} (R={R_ROUNDS} interleaved, {BUDGET_S}s/slot) ===", flush=True)
            for m, sv in summary_m.items():
                print(
                    f"  {m:15s}: M_tot={sv['M_total']:5d} | ms/p={sv['ms_per_path_mean']:7.3f} (CV={sv['ms_per_path_cv_pct']:4.1f}%) | "
                    f"cpu/wall={sv['cpu_wall_ratio_mean']:.3f} | F1={sv['f1_pooled_mean']:.4f}±{sv['f1_pooled_se']:.4f}",
                    flush=True,
                )
            print(
                f"  >>> Paired v7 vs B4: {paired_b4_over_v7} (median {t2_out[key]['paired_speedup_v7_vs_B4_median']:.3f}x, "
                f"wins={t2_out[key]['v7_beats_B4_rounds']}, F1_z={z_v7_vs_b4:+.2f}, delta_vs_prior={repl_delta})",
                flush=True,
            )

    report["tracks"]["T2_N2e36_interleaved"] = t2_out
    report["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    out = _HERE / "audit_equal_resource_reproducibility_results.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out} ({report['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
