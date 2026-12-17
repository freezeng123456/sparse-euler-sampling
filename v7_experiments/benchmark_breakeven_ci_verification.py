"""Direct empirical confidence-interval verification for cost-advantage break-even points.

Saves full per-replicate paired measurements (wall_ms, oracle_ms, ov_ms, calls) on 4 non-trivial
crossing scenarios at N = 2^36 using the zero-cache-pollution register-only math.sin/cos workload:
  - orbit               (K=7,   L=1.5, original repo reference)
  - U1_lorenz_sat       (K=8,   L=1.4, unseen smooth)
  - U2_piecewise_vortex (K=16,  L=1.6, unseen H=inf discontinuous)
  - U3_dense_curl       (K=128, L=1.3, unseen dense non-shear)

Computes:
  1. Per-tier paired & unpaired 5000x bootstrap 95% CIs for speedup(c) = B4_wall / v7_wall,
     plus exact one-sided sign/Wilcoxon test p-values with Holm-Bonferroni adjustment.
  2. Stratified 5000x replicate-level bootstrap 95% CIs directly for the break-even point c*
     under 4 estimators: physical-slope c*_phys, WLS_iqr, OLS, and piecewise-linear speedup=1.00x.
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
from benchmark_unseen_breakeven_replication import (  # noqa: E402
    _calibrate_scalar_work,
    _u1_lorenz_sat,
    _u2_piecewise_vortex,
    _u3_dense_curl,
)

SEED = 2026121699


def _wilcoxon_one_sided_gt0(diffs: np.ndarray) -> float:
    """Exact (or normal-approx for n>20) one-sided Wilcoxon signed-rank p-value for H1: median(diffs) > 0."""
    d = np.asarray(diffs, dtype=np.float64)
    d = d[d != 0.0]
    n = d.size
    if n == 0:
        return 1.0
    abs_d = np.abs(d)
    order = np.argsort(abs_d)
    ranks = np.empty(n, dtype=np.float64)
    # handle ties with average rank
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs_d[order[j + 1]] == abs_d[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    w_plus = float(ranks[d > 0].sum())
    # Exact DP for integer/half-integer ranks when n <= 20
    if n <= 20 and np.all(ranks == np.round(ranks)):
        r_int = ranks.astype(int)
        max_s = int(r_int.sum())
        dp = np.zeros(max_s + 1, dtype=np.int64)
        dp[0] = 1
        for r in r_int:
            dp[r:] += dp[:-r]
        tail = int(dp[int(round(w_plus)) :].sum())
        return float(tail / (1 << n))
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    z = (w_plus - mean_w - 0.5) / math.sqrt(max(var_w, 1e-12))
    return float(0.5 * math.erfc(z / math.sqrt(2.0)))


def _holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    idx = sorted(range(m), key=lambda k: pvals[k])
    adj = [0.0] * m
    running_max = 0.0
    for rank, k in enumerate(idx):
        val = min(1.0, (m - rank) * pvals[k])
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def _paired_unpaired_speedup_ci(
    b4: np.ndarray, v7: np.ndarray, n_boot: int = 5000, seed: int = 123
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = b4.size
    # Paired: same replicate index for B4 and v7 (accounts for alternating-pair temporal drift)
    idx_p = rng.integers(0, n, size=(n_boot, n))
    med_ratio_p = np.median(b4[idx_p], axis=1) / np.maximum(np.median(v7[idx_p], axis=1), 1e-12)
    pair_ratio_med = np.median(b4[idx_p] / np.maximum(v7[idx_p], 1e-12), axis=1)
    # Unpaired: independent resampling
    idx_a = rng.integers(0, n, size=(n_boot, n))
    idx_b = rng.integers(0, n, size=(n_boot, n))
    med_ratio_u = np.median(b4[idx_a], axis=1) / np.maximum(np.median(v7[idx_b], axis=1), 1e-12)

    p_lo, p_hi = np.percentile(med_ratio_p, [2.5, 97.5])
    pr_lo, pr_hi = np.percentile(pair_ratio_med, [2.5, 97.5])
    u_lo, u_hi = np.percentile(med_ratio_u, [2.5, 97.5])
    # One-sided Wilcoxon test on paired time savings (b4 - v7 > 0 means v7 is faster)
    pval = _wilcoxon_one_sided_gt0(b4 - v7)
    return {
        "speedup_med_ratio": float(np.median(b4) / max(np.median(v7), 1e-12)),
        "speedup_pair_med": float(np.median(b4 / np.maximum(v7, 1e-12))),
        "paired_med_ratio_95ci": [float(p_lo), float(p_hi)],
        "paired_ratio_med_95ci": [float(pr_lo), float(pr_hi)],
        "unpaired_med_ratio_95ci": [float(u_lo), float(u_hi)],
        "wilcoxon_p_onesided": pval,
    }


def _bootstrap_breakeven_cis(tiers: List[Dict[str, Any]], n_boot: int = 5000, seed: int = 777) -> Dict[str, Any]:
    """Stratified paired-replicate bootstrap across all tiers to get direct 95% CIs of c*."""
    rng = np.random.default_rng(seed)
    m = len(tiers)
    b4_w = [np.asarray(t["raw"]["B4_wall_ms"], dtype=np.float64) for t in tiers]
    v7_w = [np.asarray(t["raw"]["v7_wall_ms"], dtype=np.float64) for t in tiers]
    b4_o = [np.asarray(t["raw"]["B4_oracle_ms"], dtype=np.float64) for t in tiers]
    v7_o = [np.asarray(t["raw"]["v7_oracle_ms"], dtype=np.float64) for t in tiers]
    b4_c = [np.asarray(t["raw"]["B4_calls"], dtype=np.float64) for t in tiers]
    v7_c = [np.asarray(t["raw"]["v7_calls"], dtype=np.float64) for t in tiers]

    c_phys_samples = []
    c_wls_samples = []
    c_ols_samples = []
    c_interp_samples = []

    for _ in range(n_boot):
        xs = np.empty(m, dtype=np.float64)
        dws = np.empty(m, dtype=np.float64)
        sps = np.empty(m, dtype=np.float64)
        ws = np.empty(m, dtype=np.float64)
        c_stars = np.empty(m, dtype=np.float64)
        for k in range(m):
            n = b4_w[k].size
            idx = rng.integers(0, n, size=n)
            bw = b4_w[k][idx]
            vw = v7_w[k][idx]
            bo = b4_o[k][idx]
            vo = v7_o[k][idx]
            bc = b4_c[k][idx]
            vc = v7_c[k][idx]
            med_bw = float(np.median(bw))
            med_vw = float(np.median(vw))
            med_bo = float(np.median(bo))
            med_bc = float(np.median(bc))
            med_vc = float(np.median(vc))
            med_bov = float(np.median(bw - bo))
            med_vov = float(np.median(vw - vo))
            xs[k] = (med_bo * 1000.0) / max(med_bc, 1.0)
            dws[k] = med_vw - med_bw
            sps[k] = med_bw / max(med_vw, 1e-12)
            iqr_b = float(np.subtract(*np.percentile(bw, [75, 25])))
            iqr_v = float(np.subtract(*np.percentile(vw, [75, 25])))
            ws[k] = 1.0 / max(iqr_b + iqr_v, 0.1)
            sc = med_bc - med_vc
            c_stars[k] = (med_vov - med_bov) * 1000.0 / sc if sc > 0 else np.nan

        # 1) Physical-slope median c* across tiers
        if np.all(np.isfinite(c_stars)):
            c_phys_samples.append(float(np.median(c_stars)))

        # 2) OLS crossing
        b_ols, a_ols = np.polyfit(xs, dws, 1)
        if b_ols < -1e-6:
            c_ols_samples.append(float(-a_ols / b_ols))

        # 3) WLS_iqr crossing
        b_wls, a_wls = np.polyfit(xs, dws, 1, w=ws)
        if b_wls < -1e-6:
            c_wls_samples.append(float(-a_wls / b_wls))

        # 4) Piecewise-linear direct speedup=1.00x crossing (first crossing from <1 to >=1)
        cross = None
        for k in range(m - 1):
            if sps[k] < 1.0 <= sps[k + 1] and sps[k + 1] > sps[k]:
                t = (1.0 - sps[k]) / (sps[k + 1] - sps[k])
                cross = xs[k] + t * (xs[k + 1] - xs[k])
                break
        if cross is not None:
            c_interp_samples.append(float(cross))

    def _ci_summary(arr_list: List[float]) -> Dict[str, Any]:
        if not arr_list:
            return {"valid_frac": 0.0}
        a = np.asarray(arr_list, dtype=np.float64)
        lo, med, hi = np.percentile(a, [2.5, 50.0, 97.5])
        return {
            "valid_frac": float(a.size / n_boot),
            "median_us": float(med),
            "ci95_us": [float(lo), float(hi)],
            "width_us": float(hi - lo),
        }

    return {
        "n_boot": n_boot,
        "c_phys_median": _ci_summary(c_phys_samples),
        "c_wls_iqr": _ci_summary(c_wls_samples),
        "c_ols": _ci_summary(c_ols_samples),
        "c_piecewise_interp": _ci_summary(c_interp_samples),
    }


def main() -> None:
    t_start = time.perf_counter()
    N = 1 << 36
    orbit_model = _blind.models[2]
    dates_u1 = (97, 241, 519, 883, 1217, 1543, 1811, 2048)
    dates_u2 = (31, 89, 173, 281, 409, 557, 701, 859, 1021, 1187, 1361, 1523, 1699, 1847, 1973, 2048)
    dates_u3 = tuple(16 * j for j in range(1, 129))

    plan = [
        ("orbit_ref", orbit_model.b, orbit_model.L, tuple(orbit_model.dates), [0, 5, 10, 15, 25], 20),
        ("U1_lorenz_sat", _u1_lorenz_sat, 1.4, dates_u1, [0, 5, 10, 15, 25, 40], 20),
        ("U2_piecewise_vortex", _u2_piecewise_vortex, 1.6, dates_u2, [0, 15, 30, 50, 75, 100], 20),
        ("U3_dense_curl", _u3_dense_curl, 1.3, dates_u3, [0, 40, 80, 120, 180, 250], 14),
    ]

    all_targets = sorted(set(t for row in plan for t in row[4]))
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

    for fname, base_b, L, dates, targets, n_reps in plan:
        K = len(dates)
        obs_steps = [d * (N // 2048) for d in dates]
        tiers_out: List[Dict[str, Any]] = []

        for tgt in targets:
            work_fn, _, _ = workloads[tgt]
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

            raw = {
                "B4_wall_ms": [],
                "B4_oracle_ms": [],
                "B4_calls": [],
                "v7_wall_ms": [],
                "v7_oracle_ms": [],
                "v7_calls": [],
            }
            methods = ["B4", "v7"]
            samplers = {"B4": s_b4, "v7": s_v7}

            for rep in range(n_reps):
                order = methods if (rep % 2 == 0) else list(reversed(methods))
                for m in order:
                    seed = SEED + 90000 + rep * 29 + (0 if m == "B4" else 1)
                    ora_acc[0] = 0.0
                    t0 = time.perf_counter()
                    p = np.asarray(samplers[m].draw(seed), dtype=np.float64)
                    w_ms = (time.perf_counter() - t0) * 1e3
                    o_ms = ora_acc[0]
                    assert p.shape == (K, 3) and np.isfinite(p).all()
                    raw[f"{m}_wall_ms"].append(w_ms)
                    raw[f"{m}_oracle_ms"].append(o_ms)
                    raw[f"{m}_calls"].append(float(samplers[m].last["calls"]))

            b4_w = np.asarray(raw["B4_wall_ms"], dtype=np.float64)
            v7_w = np.asarray(raw["v7_wall_ms"], dtype=np.float64)
            b4_o = np.asarray(raw["B4_oracle_ms"], dtype=np.float64)
            v7_o = np.asarray(raw["v7_oracle_ms"], dtype=np.float64)
            b4_c = np.asarray(raw["B4_calls"], dtype=np.float64)
            v7_c = np.asarray(raw["v7_calls"], dtype=np.float64)

            ci_stats = _paired_unpaired_speedup_ci(b4_w, v7_w, n_boot=5000, seed=100 + tgt)
            eff_us = float(np.median(b4_o) * 1000.0 / max(np.median(b4_c), 1.0))
            b4_ov = float(np.median(b4_w - b4_o))
            v7_ov = float(np.median(v7_w - v7_o))
            saved_c = float(np.median(b4_c) - np.median(v7_c))
            c_star = (v7_ov - b4_ov) * 1000.0 / saved_c if saved_c > 0 else math.inf

            tiers_out.append({
                "target_us": tgt,
                "eff_oracle_us_per_call": eff_us,
                "n_reps": n_reps,
                "b4_wall_med_ms": float(np.median(b4_w)),
                "v7_wall_med_ms": float(np.median(v7_w)),
                "b4_ov_med_ms": b4_ov,
                "v7_ov_med_ms": v7_ov,
                "b4_calls_med": float(np.median(b4_c)),
                "v7_calls_med": float(np.median(v7_c)),
                "saved_calls_med": saved_c,
                "cap_speedup": float(np.median(b4_c) / max(np.median(v7_c), 1e-12)),
                "implied_c_star_us": c_star,
                "ci": ci_stats,
                "raw": raw,
            })

        # Holm-Bonferroni across tiers within scenario
        pvals = [t["ci"]["wilcoxon_p_onesided"] for t in tiers_out]
        padjs = _holm_adjust(pvals)
        for t, pa in zip(tiers_out, padjs):
            t["ci"]["wilcoxon_p_holm"] = pa

        be_cis = _bootstrap_breakeven_cis(tiers_out, n_boot=5000, seed=777 + K)
        results["scenarios"][fname] = {
            "K": K,
            "L": L,
            "tiers": tiers_out,
            "breakeven_95ci": be_cis,
        }

        print(f"\n=== {fname} (K={K}, L={L}, cap={tiers_out[0]['cap_speedup']:.3f}x, saved={tiers_out[0]['saved_calls_med']:.1f}) ===", flush=True)
        for t in tiers_out:
            c = t["ci"]
            print(
                f"  tgt={t['target_us']:3d}us (eff={t['eff_oracle_us_per_call']:5.1f}us) | "
                f"sp={c['speedup_med_ratio']:.3f}x | "
                f"pairedCI=[{c['paired_med_ratio_95ci'][0]:.3f},{c['paired_med_ratio_95ci'][1]:.3f}] | "
                f"unpairedCI=[{c['unpaired_med_ratio_95ci'][0]:.3f},{c['unpaired_med_ratio_95ci'][1]:.3f}] | "
                f"p_holm={c['wilcoxon_p_holm']:.4f} | c*={t['implied_c_star_us']:5.1f}us",
                flush=True,
            )
        print(
            f"  [Direct Break-Even 95% CI (5000x stratified paired bootstrap)]\n"
            f"    c*_phys  : {be_cis['c_phys_median']['median_us']:5.1f} us  95% CI [{be_cis['c_phys_median']['ci95_us'][0]:5.1f}, {be_cis['c_phys_median']['ci95_us'][1]:5.1f}] us\n"
            f"    c*_wls   : {be_cis['c_wls_iqr']['median_us']:5.1f} us  95% CI [{be_cis['c_wls_iqr']['ci95_us'][0]:5.1f}, {be_cis['c_wls_iqr']['ci95_us'][1]:5.1f}] us\n"
            f"    c*_ols   : {be_cis['c_ols']['median_us']:5.1f} us  95% CI [{be_cis['c_ols']['ci95_us'][0]:5.1f}, {be_cis['c_ols']['ci95_us'][1]:5.1f}] us\n"
            f"    c*_interp: {be_cis['c_piecewise_interp'].get('median_us', float('nan')):5.1f} us  95% CI {be_cis['c_piecewise_interp'].get('ci95_us')} (valid={be_cis['c_piecewise_interp'].get('valid_frac', 0):.3f})",
            flush=True,
        )

    results["total_elapsed_s"] = time.perf_counter() - t_start
    out_path = V7_DIR / "breakeven_ci_verification_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nDONE: saved {out_path} in {results['total_elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
