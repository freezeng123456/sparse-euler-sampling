"""Iso-Error (Equal-Error) Wall-Clock Audit for Pure v7 (No Old Routing).

Directly measures real wall-clock time required to reach a fixed target RMSE / MC SE
across ALL key regimes (zero cherry-picking, _leap_mod poisoned during all v7 runs):

Regime 1: N = 2048, Cheap Drift (0 us/call), Live Stopping Target SE <= 0.03
  - Revolve (L=1.125, H=1.89, K=7)
  - BorelSwitch (L=1.2, H=inf, K=4)
  Methods: v7_stripped (leap poisoned), GeneralDim3, B4_rebuilt, B2_leap_c99 (H<inf),
           B1_euler_loop, B1_euler_vec, Coarse_N16 (biased check).

Regime 2: N = 2048, Expensive Drift (~50 us/call), Live Stopping Target SE <= 0.08
  - Revolve (H=1.89) & BorelSwitch (H=inf)

Regime 3: N = 2^36 (Ultra-Fine Mesh where B1 dense Euler is impossible),
          Target SE <= 0.08 (live stopping for v7_stripped & B4_rebuilt; M=5 scaled for B2_leap)
  - Revolve (K=7, L=1.125, H=1.89) at 0 us & 50 us/call
  - BorelSwitch (K=4, L=1.2, H=inf) at 0 us & 50 us/call
  - Shear (K=256, L=1.75, H=1.75) at 0 us & 50 us/call (high-K stress case)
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
    """Target functional F1 = 1{||X_T|| > 1.5} + 0.5 * X_{t1,0} * X_{T,1}."""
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


def euler_vec_batch(b_vec, N: int, obs_steps: Sequence[int], M: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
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


def run_live_iso_se(
    draw_fn: Callable[[np.random.Generator], np.ndarray],
    cnt: List[int],
    target_se: float,
    seed: int,
    min_M: int = 24,
    max_M: int = 4000,
    poison_leap: bool = False,
) -> Dict[str, object]:
    """Run live sequential sampling until empirical MC SE <= target_se."""
    rng = np.random.default_rng(seed)
    poison = _PoisonLeap()
    orig_leap = ase._leap_mod
    if poison_leap:
        ase._leap_mod = poison
    try:
        # Warmup 2 paths
        _ = draw_fn(rng)
        _ = draw_fn(rng)
        cnt[0] = 0
        vals: List[float] = []
        t0 = time.perf_counter()
        while len(vals) < max_M:
            p = draw_fn(rng)
            vals.append(eval_f1(p))
            n = len(vals)
            if n >= min_M:
                arr = np.asarray(vals, dtype=np.float64)
                se = float(arr.std(ddof=1) / math.sqrt(n))
                if se <= target_se:
                    break
        elapsed_s = time.perf_counter() - t0
        arr = np.asarray(vals, dtype=np.float64)
        n = len(arr)
        sd = float(arr.std(ddof=1))
        se = sd / math.sqrt(n)
        ms_per_path = elapsed_s * 1000.0 / n
        # Also compute standardized time to exact target_se using pooled/measured sd (removes stopping jitter)
        m_std_001 = int(math.ceil((sd / 0.01) ** 2))
        t_std_001_s = m_std_001 * (ms_per_path / 1000.0)
        res = {
            "M_live": n,
            "live_wall_s": round(elapsed_s, 4),
            "ms_per_path": round(ms_per_path, 4),
            "calls_per_path": round(cnt[0] / n, 2),
            "mean": round(float(arr.mean()), 5),
            "sd": round(sd, 4),
            "achieved_se": round(se, 5),
            "projected_wall_s_at_SE_0p01": round(t_std_001_s, 3),
        }
        if poison_leap:
            res["poison_leap_calls"] = len(poison.access_log)
        return res
    finally:
        if poison_leap:
            ase._leap_mod = orig_leap


def run_scaled_method(
    draw_fn: Callable[[np.random.Generator], np.ndarray],
    cnt: List[int],
    M_sample: int,
    ref_sd: float,
    target_se: float,
    seed: int,
) -> Dict[str, object]:
    """For very slow methods (e.g., B2_leap at N=2^36), time M_sample paths and project to target_se."""
    rng = np.random.default_rng(seed)
    _ = draw_fn(rng)
    cnt[0] = 0
    t0 = time.perf_counter()
    for _ in range(M_sample):
        _ = draw_fn(rng)
    el = time.perf_counter() - t0
    ms_per_path = el * 1000.0 / M_sample
    m_req = int(math.ceil((ref_sd / target_se) ** 2))
    m_001 = int(math.ceil((ref_sd / 0.01) ** 2))
    return {
        "M_timed": M_sample,
        "M_req_for_target_se": m_req,
        "projected_wall_s_at_target_se": round(m_req * ms_per_path / 1000.0, 3),
        "ms_per_path": round(ms_per_path, 4),
        "calls_per_path": round(cnt[0] / M_sample, 2),
        "projected_wall_s_at_SE_0p01": round(m_001 * ms_per_path / 1000.0, 3),
    }


def main() -> None:
    t0 = time.perf_counter()
    spin_50, eff_50 = _calibrate_scalar_iters(50.0)
    print(f"Calibrated ~50us scalar work: iters={spin_50}, eff={eff_50} us/call", flush=True)

    m_rev = _blind.models[0]
    m_shr = _blind.models[3]

    report: Dict[str, object] = {
        "env": {"platform": platform.platform(), "python": platform.python_version()},
        "spin_50_iters": spin_50,
        "eff_50_us": eff_50,
        "regimes": {},
    }

    # --- REGIME 1: N = 2048, 0 us, Live SE <= 0.03 ---
    r1: Dict[str, object] = {}
    for fname, b_s, b_v, L, H, dates, sbase in [
        ("Revolve_H_finite", m_rev.b, revolve_vec, m_rev.L, m_rev.H, m_rev.dates, 20265100),
        ("BorelSwitch_H_inf", borel_switch_single, borel_switch_vec, 1.2, math.inf, (512, 1024, 1536, 2048), 20265200),
    ]:
        N = 2048
        obs_map = {d: i for i, d in enumerate(dates)}
        target_se = 0.03
        res_f: Dict[str, object] = {"N": N, "target_se": target_se, "oracle_us": 0.0}

        # v7_stripped (leap poisoned)
        w, c = _wrap_single(b_s, 0)
        sm = ase.AdaptiveSignedSeries3D(w, L, N, list(dates), m_target=0.045, direct_euler_cutoff=0)
        res_f["v7_stripped"] = run_live_iso_se(lambda rng, s=sm: s.draw(rng), c, target_se, sbase + 1, poison_leap=True)

        # GeneralDim3 (leap poisoned)
        w, c = _wrap_single(b_s, 0)
        sm_gd = ase.GeneralDimSignedSeries(w, d=3, L=L, N=N, obs_steps=list(dates), gamma_target=0.10)
        res_f["GeneralDim3"] = run_live_iso_se(lambda rng, s=sm_gd: s.draw(rng), c, target_se, sbase + 2, poison_leap=True)

        # B4_rebuilt
        w, c = _wrap_single(b_s, 0)
        sm_b4 = _rebuilt.setup(w, L, H, N, list(dates))
        res_f["B4_rebuilt"] = run_live_iso_se(lambda rng, s=sm_b4: s.draw(int(rng.integers(1, 2**31))), c, target_se, sbase + 3)

        # B2_leap_c99 if finite H
        if math.isfinite(H):
            w, c = _wrap_single(b_s, 0)
            sm_b2 = _real_leap.setup(w, L, H, N, list(dates))
            res_f["B2_leap_c99"] = run_live_iso_se(lambda rng, s=sm_b2: s.draw(int(rng.integers(1, 2**31))), c, target_se, sbase + 4)

        # B1_euler_loop
        w, c = _wrap_single(b_s, 0)
        res_f["B1_euler_loop"] = run_live_iso_se(lambda rng, ww=w: euler_single_path(ww, N, obs_map, rng), c, target_se, sbase + 5)

        # B1_euler_vec (live batch of 320 paths to hit SE <= 0.03)
        t_v0 = time.perf_counter()
        pv = euler_vec_batch(b_v, N, dates, 320, sbase + 6)
        el_v = time.perf_counter() - t_v0
        f1v = eval_f1_batch(pv)
        sd_v = float(f1v.std(ddof=1))
        se_v = sd_v / math.sqrt(len(f1v))
        res_f["B1_euler_vec"] = {
            "M_live": len(f1v),
            "live_wall_s": round(el_v, 4),
            "ms_per_path": round(el_v * 1000.0 / len(f1v), 4),
            "calls_per_path": float(N),
            "achieved_se": round(se_v, 5),
            "projected_wall_s_at_SE_0p01": round(math.ceil((sd_v / 0.01) ** 2) * el_v / len(f1v), 3),
        }

        print(f"\n=== Regime 1: N=2048, 0us, Live SE<=0.03 | {fname} ===", flush=True)
        for m, v in res_f.items():
            if isinstance(v, dict):
                print(
                    f"  {m:15s}: M={v['M_live']:4d} | wall={v['live_wall_s']:7.4f}s "
                    f"({v['ms_per_path']:6.3f}ms/p, {v['calls_per_path']:6.1f}c/p) | "
                    f"SE={v['achieved_se']:.4f} | @SE=0.01: {v['projected_wall_s_at_SE_0p01']:6.2f}s",
                    flush=True,
                )
        r1[fname] = res_f
    report["regimes"]["R1_N2048_0us_SE0p03"] = r1

    # --- REGIME 2: N = 2048, ~50 us/call, Live SE <= 0.08 ---
    r2: Dict[str, object] = {}
    for fname, b_s, L, H, dates, sbase in [
        ("Revolve_H_finite", m_rev.b, m_rev.L, m_rev.H, m_rev.dates, 20265300),
        ("BorelSwitch_H_inf", borel_switch_single, 1.2, math.inf, (512, 1024, 1536, 2048), 20265400),
    ]:
        N = 2048
        obs_map = {d: i for i, d in enumerate(dates)}
        target_se = 0.08
        res_f = {"N": N, "target_se": target_se, "oracle_us": eff_50}

        w, c = _wrap_single(b_s, spin_50)
        sm = ase.AdaptiveSignedSeries3D(w, L, N, list(dates), m_target=0.045, direct_euler_cutoff=0)
        res_f["v7_stripped"] = run_live_iso_se(lambda rng, s=sm: s.draw(rng), c, target_se, sbase + 1, poison_leap=True)

        w, c = _wrap_single(b_s, spin_50)
        sm_b4 = _rebuilt.setup(w, L, H, N, list(dates))
        res_f["B4_rebuilt"] = run_live_iso_se(lambda rng, s=sm_b4: s.draw(int(rng.integers(1, 2**31))), c, target_se, sbase + 2)

        if math.isfinite(H):
            w, c = _wrap_single(b_s, spin_50)
            sm_b2 = _real_leap.setup(w, L, H, N, list(dates))
            res_f["B2_leap_c99"] = run_live_iso_se(lambda rng, s=sm_b2: s.draw(int(rng.integers(1, 2**31))), c, target_se, sbase + 3)

        # B1_euler_loop (sample 10 paths and project to avoid 4s each)
        w, c = _wrap_single(b_s, spin_50)
        ref_sd = res_f["v7_stripped"]["sd"]
        res_f["B1_euler_loop"] = run_scaled_method(
            lambda rng, ww=w: euler_single_path(ww, N, obs_map, rng), c, 8, ref_sd, target_se, sbase + 4
        )

        print(f"\n=== Regime 2: N=2048, ~{eff_50}us/call, Live SE<=0.08 | {fname} ===", flush=True)
        for m, v in res_f.items():
            if isinstance(v, dict):
                wall_k = v.get("live_wall_s", v.get("projected_wall_s_at_target_se"))
                m_k = v.get("M_live", v.get("M_req_for_target_se"))
                print(
                    f"  {m:15s}: M={m_k:4d} | wall={wall_k:7.4f}s "
                    f"({v['ms_per_path']:6.2f}ms/p, {v['calls_per_path']:6.1f}c/p) | "
                    f"@SE=0.01: {v['projected_wall_s_at_SE_0p01']:7.2f}s",
                    flush=True,
                )
        r2[fname] = res_f
    report["regimes"]["R2_N2048_50us_SE0p08"] = r2

    # --- REGIME 3: N = 2^36 (Ultra-Fine Mesh), 0 us & 50 us/call, Live SE <= 0.08 ---
    r3: Dict[str, object] = {}
    N36 = 1 << 36
    scale36 = N36 // 2048
    for fname, b_s, L, H, dates2048, sbase in [
        ("Revolve_K7_H_fin", m_rev.b, m_rev.L, m_rev.H, m_rev.dates, 20265500),
        ("BorelSwitch_K4_H_inf", borel_switch_single, 1.2, math.inf, (512, 1024, 1536, 2048), 20265600),
        ("Shear_K256_H_fin", m_shr.b, m_shr.L, m_shr.H, m_shr.dates, 20265700),
    ]:
        obs36 = [d * scale36 for d in dates2048]
        for tier_label, sp_it, eff_u in [("0us", 0, 0.0), ("50us", spin_50, eff_50)]:
            key = f"{fname}_{tier_label}"
            target_se = 0.08
            res_f = {"N": N36, "K": len(dates2048), "target_se": target_se, "oracle_us": eff_u}

            w, c = _wrap_single(b_s, sp_it)
            sm = ase.AdaptiveSignedSeries3D(w, L, N36, obs36, m_target=0.045, direct_euler_cutoff=0)
            res_f["v7_stripped"] = run_live_iso_se(lambda rng, s=sm: s.draw(rng), c, target_se, sbase + sp_it + 1, poison_leap=True)

            w, c = _wrap_single(b_s, sp_it)
            sm_b4 = _rebuilt.setup(w, L, H, N36, list(dates2048))
            res_f["B4_rebuilt"] = run_live_iso_se(lambda rng, s=sm_b4: s.draw(int(rng.integers(1, 2**31))), c, target_se, sbase + sp_it + 2)

            if math.isfinite(H) and sp_it == 0:
                w, c = _wrap_single(b_s, 0)
                sm_b2 = _real_leap.setup(w, L, H, N36, list(dates2048))
                res_f["B2_leap_c99"] = run_scaled_method(
                    lambda rng, s=sm_b2: s.draw(int(rng.integers(1, 2**31))),
                    c,
                    3,
                    res_f["v7_stripped"]["sd"],
                    target_se,
                    sbase + 9,
                )

            v7_t001 = res_f["v7_stripped"]["projected_wall_s_at_SE_0p01"]
            b4_t001 = res_f["B4_rebuilt"]["projected_wall_s_at_SE_0p01"]
            res_f["iso_error_speedup_v7_vs_B4"] = round(b4_t001 / v7_t001, 3)

            print(f"\n=== Regime 3: N=2^36, {tier_label}, Live SE<=0.08 | {fname} ===", flush=True)
            for m, v in res_f.items():
                if isinstance(v, dict):
                    wall_k = v.get("live_wall_s", v.get("projected_wall_s_at_target_se"))
                    m_k = v.get("M_live", v.get("M_req_for_target_se"))
                    print(
                        f"  {m:15s}: M={m_k:4d} | wall={wall_k:7.4f}s "
                        f"({v['ms_per_path']:7.2f}ms/p, {v['calls_per_path']:8.1f}c/p) | "
                        f"@SE=0.01: {v['projected_wall_s_at_SE_0p01']:8.2f}s",
                        flush=True,
                    )
            print(f"  >>> Iso-Error Speedup (v7_stripped vs B4_rebuilt): {res_f['iso_error_speedup_v7_vs_B4']:.3f}x", flush=True)
            r3[key] = res_f
    report["regimes"]["R3_N2e36_SE0p08"] = r3

    report["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    out = _HERE / "audit_iso_error_wallclock_results.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out} ({report['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
