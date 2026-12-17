"""Equal-Resource Error & Wall-Clock Audit at N = 2048.

Compares all exact and approximate methods at N = 2048 on Apple M3 Pro under
three orthogonal equal-resource protocols:
  A. Equal Wall-Clock Budget (T_budget = 1.50 s, cheap 0 us drift)
  B. Equal Drift-Call Budget (C_budget = 100,000 calls)
  C. Equal Wall-Clock Budget (T_budget = 2.00 s, expensive 50 us scalar drift)

Fields (both N = 2048, T = 1.0, d = 3):
  1. Revolve (L=1.125, H=1.89, K=7) -- smooth/Holder; B2_leap_c99 IS eligible.
  2. BorelSwitch (L=1.2, H=inf, K=4) -- discontinuous; B2_leap_c99 INELIGIBLE.

Methods:
  - B1_euler_loop   : Exact 2048-step Euler (single-path Python loop, apples-to-apples)
  - B1_euler_vec    : Exact 2048-step Euler (vectorized NumPy batch)
  - B2_leap_c99     : C99 reflection-coupled exact sparse Euler (H < inf only)
  - B4_rebuilt      : Frozen 3D signed-series baseline
  - v7_stripped     : Pure AdaptiveSignedSeries3D (direct_euler_cutoff=0, no B2)
  - GeneralDim3     : GeneralDimSignedSeries(d=3)
  - Coarse_N16      : Biased 16-step coarse Euler (N_coarse=16; for K=7, snapped/24 steps)
  - Coarse_N64      : Biased 64-step coarse Euler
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

import blind as _blind  # noqa: E402
import leap as _leap  # noqa: E402
import rebuilt as _rebuilt  # noqa: E402
from adaptive_sparse_euler import (  # noqa: E402
    AdaptiveSignedSeries3D,
    GeneralDimSignedSeries,
)

_ROOT3 = math.sqrt(3.0)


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


def borel_switch_single(x) -> Tuple[float, float, float]:
    s0 = 1.0 if x[0] >= 0.0 else -1.0
    s1 = 1.0 if x[1] >= 0.0 else -1.0
    s2 = 1.0 if x[2] >= 0.0 else -1.0
    c = 1.2 / _ROOT3
    return (c * s1, -c * s0, c * s2)


def borel_switch_vec(X: np.ndarray) -> np.ndarray:
    s0 = np.where(X[:, 0] >= 0.0, 1.0, -1.0)
    s1 = np.where(X[:, 1] >= 0.0, 1.0, -1.0)
    s2 = np.where(X[:, 2] >= 0.0, 1.0, -1.0)
    c = 1.2 / _ROOT3
    return np.column_stack([c * s1, -c * s0, c * s2])


def eval_functionals(paths: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Two target functionals on paths shape (M, K, 3):
    F1: 1{||X_T|| > 1.5} + 0.5 * X_{t1, 0} * X_{T, 1}
    F2: ||X_T||_2
    """
    x_first = paths[:, 0, :]
    x_last = paths[:, -1, :]
    r_last = np.linalg.norm(x_last, axis=1)
    f1 = (r_last > 1.5).astype(np.float64) + 0.5 * x_first[:, 0] * x_last[:, 1]
    return f1, r_last


def _calibrate_scalar_iters(target_us: float) -> int:
    if target_us <= 0.0:
        return 0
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
    return max(1, int(round((target_us * 1000.0) / max(dt_ns, 1.0))))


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


def dense_euler_vec_batch(
    b_vec: Callable[[np.ndarray], np.ndarray],
    N: int,
    obs_steps: Sequence[int],
    M: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dt = 1.0 / N
    sdt = math.sqrt(dt)
    x = np.zeros((M, 3), dtype=np.float64)
    out = np.empty((M, len(obs_steps), 3), dtype=np.float64)
    obs_map = {s: idx for idx, s in enumerate(obs_steps)}
    for step in range(1, N + 1):
        x = x + dt * b_vec(x) + sdt * rng.standard_normal((M, 3))
        if step in obs_map:
            out[:, obs_map[step], :] = x
    return out


def coarse_euler_vec_batch(
    b_vec: Callable[[np.ndarray], np.ndarray],
    N_coarse: int,
    obs_times: Sequence[float],
    M: int,
    seed: int,
) -> np.ndarray:
    """Coarse Euler marching on exact observation times subdivided to ~N_coarse steps."""
    rng = np.random.default_rng(seed)
    # Build grid that hits every obs_time exactly while using roughly N_coarse total steps
    x = np.zeros((M, 3), dtype=np.float64)
    out = np.empty((M, len(obs_times), 3), dtype=np.float64)
    prev = 0.0
    total_calls = 0
    for idx, t_target in enumerate(obs_times):
        seg = t_target - prev
        prev = t_target
        n_sub = max(1, int(round(seg * N_coarse)))
        dt = seg / n_sub
        sdt = math.sqrt(dt)
        for _ in range(n_sub):
            x = x + dt * b_vec(x) + sdt * rng.standard_normal((M, 3))
            total_calls += 1
        out[:, idx, :] = x
    return out, total_calls


def euler_single_path(b_fn, N: int, obs_set: Dict[int, int], rng: np.random.Generator) -> np.ndarray:
    dt = 1.0 / N
    sdt = math.sqrt(dt)
    x0 = x1 = x2 = 0.0
    gn = rng.standard_normal((N, 3))
    out = np.empty((len(obs_set), 3), dtype=np.float64)
    for step in range(1, N + 1):
        b0, b1, b2 = b_fn((x0, x1, x2))
        g = gn[step - 1]
        x0 += dt * b0 + sdt * float(g[0])
        x1 += dt * b1 + sdt * float(g[1])
        x2 += dt * b2 + sdt * float(g[2])
        if step in obs_set:
            pos = obs_set[step]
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


def summarize_paths(
    paths: np.ndarray,
    elapsed_s: float,
    total_calls: int,
    ref: Dict[str, float],
) -> Dict[str, object]:
    M = len(paths)
    f1, f2 = eval_functionals(paths)
    m1, sd1 = float(f1.mean()), float(f1.std(ddof=1)) if M > 1 else 0.0
    m2, sd2 = float(f2.mean()), float(f2.std(ddof=1)) if M > 1 else 0.0
    se1 = sd1 / math.sqrt(M) if M > 0 else float("nan")
    se2 = sd2 / math.sqrt(M) if M > 0 else float("nan")
    err1 = m1 - ref["f1_mean"]
    err2 = m2 - ref["f2_mean"]
    se1_comb = math.hypot(se1, ref["f1_se"])
    se2_comb = math.hypot(se2, ref["f2_se"])
    # Expected RMSE for unbiased estimator is SE; for biased estimator is sqrt(bias^2 + SE^2).
    # We report both realized |err| and theoretical MC SE (and bias_z vs ref).
    return {
        "M_paths": M,
        "elapsed_s": round(elapsed_s, 4),
        "ms_per_path": round(elapsed_s * 1000.0 / max(M, 1), 4),
        "total_calls": int(total_calls),
        "calls_per_path": round(total_calls / max(M, 1), 2),
        "f1_est": round(m1, 5),
        "f1_abs_err": round(abs(err1), 5),
        "f1_mc_se": round(se1, 5),
        "f1_z_vs_ref": round(err1 / se1_comb, 2) if se1_comb > 0 else 0.0,
        "f2_est": round(m2, 5),
        "f2_abs_err": round(abs(err2), 5),
        "f2_mc_se": round(se2, 5),
        "f2_z_vs_ref": round(err2 / se2_comb, 2) if se2_comb > 0 else 0.0,
    }


def run_field_audit(
    field_name: str,
    b_single,
    b_vec,
    L: float,
    H: float,
    dates: Tuple[int, ...],
    spin_50: int,
    seed_base: int,
) -> Dict[str, object]:
    N = 2048
    obs_times = tuple(d / N for d in dates)
    obs_map = {d: i for i, d in enumerate(dates)}

    # 0. Verify b_single == b_vec
    rng_chk = np.random.default_rng(123)
    Xc = rng_chk.standard_normal((200, 3))
    diff_bv = float(np.max(np.abs(b_vec(Xc) - np.array([b_single(x) for x in Xc]))))
    assert diff_bv < 1e-14, f"b_single vs b_vec mismatch: {diff_bv}"

    # 1. High-precision M_ref = 200,000 exact N=2048 Euler ground truth (in 4 chunks of 50k)
    t_ref = time.perf_counter()
    f1_chunks, f2_chunks = [], []
    M_ref = 200_000
    chunk = 50_000
    for c_idx in range(M_ref // chunk):
        p_ref = dense_euler_vec_batch(b_vec, N, dates, chunk, seed_base + 9000 + c_idx)
        c_f1, c_f2 = eval_functionals(p_ref)
        f1_chunks.append(c_f1)
        f2_chunks.append(c_f2)
    f1_all = np.concatenate(f1_chunks)
    f2_all = np.concatenate(f2_chunks)
    ref = {
        "M_ref": M_ref,
        "elapsed_s": round(time.perf_counter() - t_ref, 2),
        "f1_mean": float(f1_all.mean()),
        "f1_se": float(f1_all.std(ddof=1) / math.sqrt(M_ref)),
        "f2_mean": float(f2_all.mean()),
        "f2_se": float(f2_all.std(ddof=1) / math.sqrt(M_ref)),
    }
    print(
        f"\n=== FIELD: {field_name} (N=2048, L={L}, H={H}, K={len(dates)}) | "
        f"GroundTruth M={M_ref} ({ref['elapsed_s']}s): F1={ref['f1_mean']:.5f}±{ref['f1_se']:.5f}, "
        f"F2={ref['f2_mean']:.5f}±{ref['f2_se']:.5f} ===",
        flush=True,
    )

    # Also measure exact asymptotic bias of Coarse_N16 & Coarse_N64 on M=50,000
    coarse_bias = {}
    for nc in (16, 64):
        pc, c_steps = coarse_euler_vec_batch(b_vec, nc, obs_times, 50_000, seed_base + 8000 + nc)
        cf1, cf2 = eval_functionals(pc)
        b1 = float(cf1.mean() - ref["f1_mean"])
        b2 = float(cf2.mean() - ref["f2_mean"])
        se1 = math.hypot(float(cf1.std(ddof=1) / math.sqrt(50_000)), ref["f1_se"])
        se2 = math.hypot(float(cf2.std(ddof=1) / math.sqrt(50_000)), ref["f2_se"])
        coarse_bias[f"Coarse_N{nc}"] = {
            "actual_steps": c_steps,
            "f1_bias": round(b1, 5),
            "f1_bias_z": round(b1 / se1, 2),
            "f2_bias": round(b2, 5),
            "f2_bias_z": round(b2 / se2, 2),
        }
        print(f"  [Discretization Bias Check] Coarse_N{nc} (steps={c_steps}): F1_bias={b1:+.5f} (z={b1/se1:+.1f}), F2_bias={b2:+.5f} (z={b2/se2:+.1f})", flush=True)

    def make_samplers(spin_iters: int):
        samplers = {}
        # B1 single-path loop
        w_b1, c_b1 = _wrap_single(b_single, spin_iters)
        samplers["B1_euler_loop"] = (
            lambda rng, w=w_b1: euler_single_path(w, N, obs_map, rng),
            c_b1,
        )
        # B2 leap C99 (if H finite)
        if math.isfinite(H):
            w_b2, c_b2 = _wrap_single(b_single, spin_iters)
            sm_b2 = _leap.setup(w_b2, L, H, N, list(dates))
            samplers["B2_leap_c99"] = (lambda rng, s=sm_b2: s.draw(int(rng.integers(1, 2**31))), c_b2)
        # B4 rebuilt
        w_b4, c_b4 = _wrap_single(b_single, spin_iters)
        sm_b4 = _rebuilt.setup(w_b4, L, H, N, list(dates))
        samplers["B4_rebuilt"] = (lambda rng, s=sm_b4: s.draw(int(rng.integers(1, 2**31))), c_b4)
        # v7 stripped (no B2, no direct Euler)
        w_v7, c_v7 = _wrap_single(b_single, spin_iters)
        sm_v7 = AdaptiveSignedSeries3D(w_v7, L, N, list(dates), m_target=0.045, direct_euler_cutoff=0)
        samplers["v7_stripped"] = (lambda rng, s=sm_v7: s.draw(rng), c_v7)
        # GeneralDim3
        w_gd, c_gd = _wrap_single(b_single, spin_iters)
        sm_gd = GeneralDimSignedSeries(w_gd, d=3, L=L, N=N, obs_steps=list(dates), horizon=1.0, gamma_target=0.10)
        samplers["GeneralDim3"] = (lambda rng, s=sm_gd: s.draw(rng), c_gd)
        # Coarse_N16 & Coarse_N64 single-path
        w_c16, c_c16 = _wrap_single(b_single, spin_iters)
        samplers["Coarse_N16"] = (lambda rng, w=w_c16: coarse_single_path(w, 16, obs_times, rng), c_c16)
        w_c64, c_c64 = _wrap_single(b_single, spin_iters)
        samplers["Coarse_N64"] = (lambda rng, w=w_c64: coarse_single_path(w, 64, obs_times, rng), c_c64)
        return samplers

    # --- Protocol A: Equal Wall-Clock Budget (T_budget = 1.50 s, 0 us cheap drift) ---
    T_budget_A = 1.50
    proto_A = {}
    print(f"  --- Protocol A: Equal Wall-Clock ({T_budget_A:.2f}s, cheap 0us drift) ---", flush=True)
    samplers_0 = make_samplers(0)
    for idx, (name, (fn, cnt)) in enumerate(samplers_0.items()):
        rng = np.random.default_rng(seed_base + 100 + idx)
        # Warmup 1 path
        _ = fn(rng)
        cnt[0] = 0
        paths_list = []
        t0 = time.perf_counter()
        while True:
            paths_list.append(fn(rng))
            el = time.perf_counter() - t0
            if el >= T_budget_A:
                break
        res = summarize_paths(np.asarray(paths_list), el, cnt[0], ref)
        proto_A[name] = res
        print(
            f"    {name:15s}: M={res['M_paths']:5d} ({res['ms_per_path']:6.3f}ms/p, {res['calls_per_path']:6.1f}c/p) | "
            f"F1 err={res['f1_abs_err']:.5f} se={res['f1_mc_se']:.5f} (z={res['f1_z_vs_ref']:+.2f}) | "
            f"F2 err={res['f2_abs_err']:.5f} se={res['f2_mc_se']:.5f} (z={res['f2_z_vs_ref']:+.2f})",
            flush=True,
        )
    # Also B1_euler_vec under T_budget_A (vectorized chunks of 4096)
    t0 = time.perf_counter()
    vec_chunks = []
    vec_calls = 0
    c_i = 0
    while True:
        p = dense_euler_vec_batch(b_vec, N, dates, 4096, seed_base + 190 + c_i)
        vec_chunks.append(p)
        vec_calls += 4096 * N
        c_i += 1
        el = time.perf_counter() - t0
        if el >= T_budget_A:
            break
    res_vec = summarize_paths(np.concatenate(vec_chunks, axis=0), el, vec_calls, ref)
    proto_A["B1_euler_vec"] = res_vec
    print(
        f"    {'B1_euler_vec':15s}: M={res_vec['M_paths']:5d} ({res_vec['ms_per_path']:6.3f}ms/p, {res_vec['calls_per_path']:6.1f}c/p) | "
        f"F1 err={res_vec['f1_abs_err']:.5f} se={res_vec['f1_mc_se']:.5f} (z={res_vec['f1_z_vs_ref']:+.2f}) | "
        f"F2 err={res_vec['f2_abs_err']:.5f} se={res_vec['f2_mc_se']:.5f} (z={res_vec['f2_z_vs_ref']:+.2f})",
        flush=True,
    )

    # --- Protocol B: Equal Drift-Call Budget (C_budget = 100,000 calls, 0 us drift) ---
    C_budget_B = 100_000
    proto_B = {}
    print(f"  --- Protocol B: Equal Drift-Call Budget ({C_budget_B:,} calls) ---", flush=True)
    samplers_B = make_samplers(0)
    for idx, (name, (fn, cnt)) in enumerate(samplers_B.items()):
        rng = np.random.default_rng(seed_base + 300 + idx)
        _ = fn(rng)
        cnt[0] = 0
        paths_list = []
        t0 = time.perf_counter()
        while cnt[0] < C_budget_B:
            paths_list.append(fn(rng))
        el = time.perf_counter() - t0
        res = summarize_paths(np.asarray(paths_list), el, cnt[0], ref)
        proto_B[name] = res
        print(
            f"    {name:15s}: M={res['M_paths']:5d} (calls={res['total_calls']:7d}, wall={res['elapsed_s']:.3f}s) | "
            f"F1 err={res['f1_abs_err']:.5f} se={res['f1_mc_se']:.5f} (z={res['f1_z_vs_ref']:+.2f}) | "
            f"F2 err={res['f2_abs_err']:.5f} se={res['f2_mc_se']:.5f} (z={res['f2_z_vs_ref']:+.2f})",
            flush=True,
        )

    # --- Protocol C: Equal Wall-Clock Budget (T_budget = 2.00 s, expensive 50 us/call scalar drift) ---
    T_budget_C = 2.00
    proto_C = {}
    print(f"  --- Protocol C: Equal Wall-Clock ({T_budget_C:.2f}s, expensive ~50us/call drift) ---", flush=True)
    samplers_50 = make_samplers(spin_50)
    for idx, (name, (fn, cnt)) in enumerate(samplers_50.items()):
        rng = np.random.default_rng(seed_base + 500 + idx)
        _ = fn(rng)
        cnt[0] = 0
        paths_list = []
        t0 = time.perf_counter()
        while True:
            paths_list.append(fn(rng))
            el = time.perf_counter() - t0
            if el >= T_budget_C:
                break
        res = summarize_paths(np.asarray(paths_list), el, cnt[0], ref)
        proto_C[name] = res
        print(
            f"    {name:15s}: M={res['M_paths']:5d} ({res['ms_per_path']:6.2f}ms/p, {res['calls_per_path']:6.1f}c/p) | "
            f"F1 err={res['f1_abs_err']:.5f} se={res['f1_mc_se']:.5f} (z={res['f1_z_vs_ref']:+.2f}) | "
            f"F2 err={res['f2_abs_err']:.5f} se={res['f2_mc_se']:.5f} (z={res['f2_z_vs_ref']:+.2f})",
            flush=True,
        )

    return {
        "N": N,
        "L": L,
        "H": None if not math.isfinite(H) else H,
        "K": len(dates),
        "ground_truth": ref,
        "coarse_asymptotic_bias_50k": coarse_bias,
        "protocol_A_wall_1p5s_0us": proto_A,
        "protocol_B_calls_100k": proto_B,
        "protocol_C_wall_2p0s_50us": proto_C,
    }


def main() -> None:
    t0 = time.perf_counter()
    spin_50 = _calibrate_scalar_iters(50.0)
    print(f"Calibrated ~50us scalar drift spin_iters = {spin_50}", flush=True)
    m_rev = _blind.models[0]

    report = {
        "env": {"platform": platform.platform(), "python": platform.python_version()},
        "spin_iters_50us": spin_50,
        "fields": {},
    }
    report["fields"]["Revolve_H_finite"] = run_field_audit(
        "Revolve_H_finite", m_rev.b, revolve_vec, m_rev.L, m_rev.H, m_rev.dates, spin_50, 20261000
    )
    report["fields"]["BorelSwitch_H_inf"] = run_field_audit(
        "BorelSwitch_H_inf",
        borel_switch_single,
        borel_switch_vec,
        1.2,
        math.inf,
        (512, 1024, 1536, 2048),
        spin_50,
        20262000,
    )
    report["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path = _HERE / "audit_n2048_equal_resource_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path} ({report['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
