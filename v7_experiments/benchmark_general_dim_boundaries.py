"""Same-machine empirical audit of GeneralDimSignedSeries:
advantages and failure boundaries across dimension d, step count N, drift L.

Tests:
  Axis A: Crossover ladder vs B1_dense_euler across d in {1, 3, 10, 30, 100}
          and N in {64, 1024, 65536, 2^20, 2^36} at L=0.5, K=3.
          Also compares d=3 GeneralDim vs AdaptiveSignedSeries3D vs B4_rebuilt.
  Axis B: Small-N high-d catastrophic blowup anatomy (why d=30, N=64 explodes
          to ~25k calls: k_sub=1, illegal orders, attempts, factories).
  Axis C: Drift norm L scaling at d=10, N=2^20 for L in {0.5, 1.0, 2.0}.
  Axis D: Exactness verification (unbiasedness vs B1_dense_euler at d=10, N=256).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
_REPL = _REPO / "outputs" / "SparseReplication"
for p in (str(_HERE), str(_REPL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import rebuilt as _rebuilt  # noqa: E402
from adaptive_sparse_euler import (  # noqa: E402
    AdaptiveSignedSeries3D,
    GeneralDimSignedSeries,
)


def _make_drift(d: int, L: float):
    def b_vec(x):
        arr = np.asarray(x, dtype=np.float64)
        nrm = float(np.linalg.norm(arr)) + 1.0
        return (L / nrm) * np.sin(np.roll(arr, 1))

    return b_vec


def _b1_dense_euler(b_vec, d: int, N: int, obs_steps, seed: int, horizon: float = 1.0):
    rng = np.random.default_rng(seed)
    h = horizon / N
    sh = math.sqrt(h)
    x = np.zeros(d, dtype=np.float64)
    obs_set = set(obs_steps)
    out = []
    calls = 0
    for step in range(1, N + 1):
        bval = b_vec(x)
        calls += 1
        x = x + h * bval + sh * rng.standard_normal(d)
        if step in obs_set:
            out.append(x.copy())
    return np.asarray(out, dtype=np.float64), calls


def _bench_gd(d: int, L: float, N: int, n_reps: int, gamma_target: float = 0.10):
    b_vec = _make_drift(d, L)
    obs_steps = [N // 4, N // 2, N]
    gd = GeneralDimSignedSeries(b_vec, d=d, L=L, N=N, obs_steps=obs_steps, gamma_target=gamma_target)
    _ = gd.draw(2026123000 + d)
    walls, calls, attempts, illegals, factories, prec_escs = [], [], [], [], [], []
    for i in range(n_reps):
        t0 = time.perf_counter()
        p = gd.draw(2026123100 + 100 * d + i)
        dt = (time.perf_counter() - t0) * 1000.0
        assert p.shape == (3, d) and np.isfinite(p).all()
        walls.append(dt)
        calls.append(gd.last["calls"])
        attempts.append(gd.last["attempts"])
        illegals.append(gd.last["illegal"])
        factories.append(gd.last["factories"])
        prec_escs.append(gd.last["precision_escalations"])
    return {
        "d": d,
        "L": L,
        "N": N,
        "blocks": gd.total_blocks,
        "wall_ms": statistics.median(walls),
        "calls": statistics.median(calls),
        "attempts": statistics.median(attempts),
        "illegal": statistics.median(illegals),
        "factories": statistics.median(factories),
        "prec_escs": statistics.median(prec_escs),
    }


def _bench_b1(d: int, L: float, N: int, n_reps: int):
    b_vec = _make_drift(d, L)
    obs_steps = [N // 4, N // 2, N]
    _ = _b1_dense_euler(b_vec, d, N, obs_steps, 2026124000 + d)
    walls, calls = [], []
    for i in range(n_reps):
        t0 = time.perf_counter()
        p, c = _b1_dense_euler(b_vec, d, N, obs_steps, 2026124100 + 100 * d + i)
        dt = (time.perf_counter() - t0) * 1000.0
        assert p.shape == (3, d)
        walls.append(dt)
        calls.append(c)
    return {
        "wall_ms": statistics.median(walls),
        "calls": statistics.median(calls),
    }


def main():
    t_start = time.perf_counter()
    results = {
        "env": {"platform": platform.platform(), "python": platform.python_version()},
        "axisA_dim_N_ladder": [],
        "axisA_d3_comparison": {},
        "axisB_small_N_blowup_d30": [],
        "axisC_L_scaling_d10": [],
        "axisD_exactness_d10": {},
    }

    print("=== AXIS A: GeneralDimSignedSeries vs B1_dense_euler (L=0.5, K=3) ===")
    dims = [1, 3, 10, 30, 100]
    Ns = [64, 1024, 65536, 1 << 20, 1 << 36]
    for d in dims:
        for N in Ns:
            if d == 100 and N == 64:
                gd_diag = GeneralDimSignedSeries(_make_drift(d, 0.5), d=d, L=0.5, N=N, obs_steps=[N // 4, N // 2, N])
                _, beta_d, u_d, _, _, C_d, Z_d = gd_diag._block_consts(1)
                row = {
                    "d": d, "L": 0.5, "N": N, "blocks": gd_diag.total_blocks,
                    "status": "HANG_TIMEOUT_GT_90S",
                    "diag_beta": beta_d, "diag_u": u_d, "diag_C": C_d, "diag_Z": Z_d,
                }
                results["axisA_dim_N_ladder"].append(row)
                print(
                    f"  d={d:3d} N=2^{int(round(math.log2(N))):2d} | blks={gd_diag.total_blocks:4d} | "
                    f"GD: HANG (>90s) | diag C={C_d:.2f}, u={u_d:.3f}, Z={Z_d:.2f}",
                    flush=True,
                )
                continue
            reps = 5 if (d >= 30 and N >= 64) else 7
            gd_res = _bench_gd(d, 0.5, N, reps)
            row = dict(gd_res)
            if N <= 65536:
                b1_res = _bench_b1(d, 0.5, N, 5 if N <= 1024 else 3)
                row["b1_wall_ms"] = b1_res["wall_ms"]
                row["b1_calls"] = b1_res["calls"]
                row["speedup_vs_b1"] = b1_res["wall_ms"] / gd_res["wall_ms"]
                row["call_ratio_gd_over_b1"] = gd_res["calls"] / b1_res["calls"]
            else:
                b1_ref = next(
                    r for r in results["axisA_dim_N_ladder"] if r["d"] == d and r["N"] == 65536
                )
                est_b1_ms = b1_ref["b1_wall_ms"] * (N / 65536.0)
                row["b1_wall_ms_est"] = est_b1_ms
                row["b1_calls"] = float(N)
                row["speedup_vs_b1_est"] = est_b1_ms / gd_res["wall_ms"]
                row["call_ratio_gd_over_b1"] = gd_res["calls"] / float(N)
            results["axisA_dim_N_ladder"].append(row)
            b1_w = row.get("b1_wall_ms", row.get("b1_wall_ms_est"))
            sp = row.get("speedup_vs_b1", row.get("speedup_vs_b1_est"))
            tag = "" if "b1_wall_ms" in row else "(est)"
            print(
                f"  d={d:3d} N=2^{int(round(math.log2(N))):2d} | blks={gd_res['blocks']:4d} | "
                f"GD: {gd_res['calls']:7.1f}c {gd_res['wall_ms']:7.2f}ms (ill={gd_res['illegal']:.0f}, fact={gd_res['factories']:.0f}) | "
                f"B1{tag}: {b1_w:10.2f}ms | sp={sp:.3f}x",
                flush=True,
            )

    print("\n=== AXIS A2: d=3 Specialized 3D vs GeneralDim (L=0.5, N=2^20, K=3) ===")
    N20 = 1 << 20
    dates_2048 = [512, 1024, 2048]
    obs_20 = [N20 // 4, N20 // 2, N20]
    b_vec3 = _make_drift(3, 0.5)
    b_tup3 = lambda x: tuple(b_vec3(x).tolist())
    s_b4 = _rebuilt.setup(b_tup3, 0.5, math.inf, N20, dates_2048)
    s_v7_3d = AdaptiveSignedSeries3D(b_tup3, 0.5, N20, obs_20, direct_euler_cutoff=0)
    s_gd3 = GeneralDimSignedSeries(b_vec3, d=3, L=0.5, N=N20, obs_steps=obs_20)
    _ = s_b4.draw(1)
    _ = s_v7_3d.draw(1)
    _ = s_gd3.draw(1)
    d3_cmp = {}
    for name, sampler in [("B4_rebuilt", s_b4), ("v7_Adaptive3D", s_v7_3d), ("v7_GeneralDim3", s_gd3)]:
        ws, cs = [], []
        for i in range(11):
            t0 = time.perf_counter()
            p = sampler.draw(500 + i)
            ws.append((time.perf_counter() - t0) * 1000.0)
            cs.append(sampler.last["calls"])
        d3_cmp[name] = {
            "wall_ms": statistics.median(ws),
            "calls": statistics.median(cs),
        }
    results["axisA_d3_comparison"] = d3_cmp
    print(f"  d=3 @ N=2^20, L=0.5: {d3_cmp}", flush=True)

    print("\n=== AXIS B: Small-N High-d Blowup Anatomy (d=30, L=0.5) ===")
    for N in [64, 128, 256, 512, 1024, 4096]:
        gd_r = _bench_gd(30, 0.5, N, 3)
        b1_r = _bench_b1(30, 0.5, N, 5)
        entry = {
            "N": N,
            "blocks": gd_r["blocks"],
            "k_sub_approx": N / max(gd_r["blocks"], 1),
            "gd_calls": gd_r["calls"],
            "gd_attempts": gd_r["attempts"],
            "gd_illegal": gd_r["illegal"],
            "gd_wall_ms": gd_r["wall_ms"],
            "b1_calls": b1_r["calls"],
            "b1_wall_ms": b1_r["wall_ms"],
            "speedup_vs_b1": b1_r["wall_ms"] / gd_r["wall_ms"],
        }
        results["axisB_small_N_blowup_d30"].append(entry)
        print(
            f"  d=30 N={N:4d} | blks={entry['blocks']:3d} k_sub~{entry['k_sub_approx']:5.2f} | "
            f"GD={entry['gd_calls']:7.1f}c (ill={entry['gd_illegal']:6.0f}) {entry['gd_wall_ms']:7.2f}ms | "
            f"B1={entry['b1_calls']:6.0f}c {entry['b1_wall_ms']:6.2f}ms | sp={entry['speedup_vs_b1']:.4f}x",
            flush=True,
        )

    print("\n=== AXIS C: Drift Norm L Scaling @ d=10, N=2^20 ===")
    for L in [0.5, 1.0, 2.0]:
        gd_r = _bench_gd(10, L, 1 << 20, 5)
        results["axisC_L_scaling_d10"].append(gd_r)
        print(
            f"  d=10 L={L:.1f} N=2^20 | blks={gd_r['blocks']:5d} | calls={gd_r['calls']:7.1f} | "
            f"wall={gd_r['wall_ms']:7.2f}ms | fact={gd_r['factories']:.0f}",
            flush=True,
        )

    print("\n=== AXIS D: Exactness Verification @ d=10, L=0.5, N=256 (M=256 paths) ===")
    d_ex, N_ex, M_ex = 10, 256, 256
    b_ex = _make_drift(d_ex, 0.5)
    obs_ex = [N_ex // 4, N_ex // 2, N_ex]
    gd_ex = GeneralDimSignedSeries(b_ex, d=d_ex, L=0.5, N=N_ex, obs_steps=obs_ex)
    gd_paths = np.stack([gd_ex.draw(80000 + i) for i in range(M_ex)], axis=0)
    b1_paths = np.stack([_b1_dense_euler(b_ex, d_ex, N_ex, obs_ex, 90000 + i)[0] for i in range(M_ex)], axis=0)
    gd_r2 = np.sum(gd_paths[:, -1, :] ** 2, axis=1)
    b1_r2 = np.sum(b1_paths[:, -1, :] ** 2, axis=1)
    se_diff = math.sqrt(np.var(gd_r2, ddof=1) / M_ex + np.var(b1_r2, ddof=1) / M_ex)
    z_r2 = (float(np.mean(gd_r2)) - float(np.mean(b1_r2))) / se_diff
    mean_diff_l2 = float(np.linalg.norm(np.mean(gd_paths[:, -1, :], axis=0) - np.mean(b1_paths[:, -1, :], axis=0)))
    results["axisD_exactness_d10"] = {
        "d": d_ex,
        "N": N_ex,
        "M": M_ex,
        "gd_mean_r2": float(np.mean(gd_r2)),
        "b1_mean_r2": float(np.mean(b1_r2)),
        "z_r2": z_r2,
        "final_mean_l2_diff": mean_diff_l2,
    }
    print(f"  d=10 N=256 M=256: GD E[|X_T|^2]={np.mean(gd_r2):.4f} vs B1={np.mean(b1_r2):.4f} (z={z_r2:.3f})", flush=True)

    results["elapsed_s"] = time.perf_counter() - t_start
    out_path = _HERE / "general_dim_boundaries_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path} ({results['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
