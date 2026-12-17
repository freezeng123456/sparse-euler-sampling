"""Audit Round 28: Permutation-Resolution-Fixed Paired Joint Test Power Audit
(n_perm in {99, 499, 1999} on nested identical permutation prefixes, R=50 trials, 95% Wilson CIs).

Directly resolves the Round 27 Red-Team finding:
  - At n_perm=99, K/(B+1) = 4/100 (U1) or 5/100 (U2) > alpha/3 = 0.0167, mathematically
    disabling PairSeg_*_bonf inside Comb3.
  - At n_perm=1999, K/(B+1) = 5/2000 = 0.0025 <= 0.0167, unlocking 6 full discrete ranks
    inside Comb3 (and 20 ranks standalone at alpha=0.05).
  - Evaluates B in {99, 499, 1999} on the EXACT SAME R=50 datasets & nested permutation streams
    for zero-noise causal attribution of the resolution fix, comparing:
      * Raw_E, Raw_MMD
      * WInc_E, WInc_MMD
      * PairSeg_E_bonf, PairSeg_MMD_bonf
      * Func_BH
      * Comb3_PairE = min(WInc_E, PairSeg_E_bonf, Func_BH) <= alpha/3
      * Comb3_PairM = min(WInc_MMD, PairSeg_MMD_bonf, Func_BH) <= alpha/3
  - Also runs H0_B4_2tier_vs_B1 (R=30, _PoisonLeap enforced, n_perm=1999) on U2_multiscale_5pt
    to certify null Type-I calibration of the exact 2-tier sampler under the fixed resolution.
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

import json
import math
import platform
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

import leap as _leap  # noqa: E402
from audit_n2048_borel_vs_tuned_b4 import L_BOREL, N_STEPS, _borel_switch  # noqa: E402
from audit_unseen_dates_paired_joint_power import (  # noqa: E402
    UNSEEN_SCHEDULES,
    TunedB4TwoTierGeneral,
    _euler_borel_dates_batch,
    _euler_coarse_dates_batch,
    _targeted_functionals_bh,
    _to_whitened_increments,
)

BASE_SEED = 20261216280
PERM_LEVELS = (99, 499, 1999)
ALPHA = 0.05
N_POWER = 350


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 3), round(min(1.0, center + half), 3)


def _unclamped_energy_and_mmd_multires(
    X: np.ndarray, Y: np.ndarray, perm_levels: Sequence[int], seed: int
) -> Dict[int, Tuple[float, float]]:
    """Compute unclamped Energy & multi-scale RBF MMD permutation p-values at nested B levels."""
    n, m = X.shape[0], Y.shape[0]
    ntot = n + m
    Z = np.vstack([X, Y])
    sq = np.sum(Z * Z, axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T), 0.0)
    D = np.sqrt(D2)

    iu = np.triu_indices(ntot, k=1)
    med_d2 = float(np.median(D2[iu]))
    if med_d2 <= 0.0:
        med_d2 = 1.0
    K = (
        np.exp(-D2 / (2.0 * 0.25 * med_d2))
        + np.exp(-D2 / (2.0 * 1.0 * med_d2))
        + np.exp(-D2 / (2.0 * 4.0 * med_d2))
    ) / 3.0
    np.fill_diagonal(D, 0.0)
    np.fill_diagonal(K, 0.0)

    row_D = D.sum(axis=1)
    tot_D = float(row_D.sum())
    row_K = K.sum(axis=1)
    tot_K = float(row_K.sum())

    u0 = np.zeros(ntot, dtype=np.float64)
    u0[:n] = 1.0
    s_xx_d = float(u0 @ (D @ u0))
    s_x1_d = float(u0 @ row_D)
    obs_e = (
        2.0 * ((s_x1_d - s_xx_d) / (n * m))
        - (s_xx_d / (n * (n - 1)))
        - ((tot_D - 2.0 * s_x1_d + s_xx_d) / (m * (m - 1)))
    )
    s_xx_k = float(u0 @ (K @ u0))
    s_x1_k = float(u0 @ row_K)
    obs_m = (
        (s_xx_k / (n * (n - 1)))
        + ((tot_K - 2.0 * s_x1_k + s_xx_k) / (m * (m - 1)))
        - 2.0 * ((s_x1_k - s_xx_k) / (n * m))
    )

    max_b = max(perm_levels)
    rng = np.random.default_rng(seed)
    e_all = np.empty(max_b, dtype=np.float64)
    m_all = np.empty(max_b, dtype=np.float64)

    batch = 200
    for start in range(0, max_b, batch):
        b = min(batch, max_b - start)
        keys = rng.random((ntot, b))
        idx = np.argpartition(keys, n, axis=0)[:n, :]
        U = np.zeros((ntot, b), dtype=np.float64)
        U[idx, np.arange(b)[None, :]] = 1.0

        DU = D @ U
        s_xx_d = np.einsum("ij,ij->j", U, DU)
        s_x1_d = row_D @ U
        e_all[start : start + b] = (
            2.0 * ((s_x1_d - s_xx_d) / (n * m))
            - (s_xx_d / (n * (n - 1)))
            - ((tot_D - 2.0 * s_x1_d + s_xx_d) / (m * (m - 1)))
        )

        KU = K @ U
        s_xx_k = np.einsum("ij,ij->j", U, KU)
        s_x1_k = row_K @ U
        m_all[start : start + b] = (
            (s_xx_k / (n * (n - 1)))
            + ((tot_K - 2.0 * s_x1_k + s_xx_k) / (m * (m - 1)))
            - 2.0 * ((s_x1_k - s_xx_k) / (n * m))
        )

    out: Dict[int, Tuple[float, float]] = {}
    for B in perm_levels:
        pe = float((int(np.sum(e_all[:B] >= obs_e - 1e-15)) + 1) / (B + 1))
        pm = float((int(np.sum(m_all[:B] >= obs_m - 1e-15)) + 1) / (B + 1))
        out[B] = (pe, pm)
    return out


def eval_battery_multires(
    P_arm: np.ndarray, P_ref: np.ndarray, dates: Sequence[int], seed: int
) -> Dict[int, Dict[str, float]]:
    n = P_arm.shape[0]
    K = len(dates)
    D = 3 * K
    raw_res = _unclamped_energy_and_mmd_multires(
        P_arm.reshape(n, D), P_ref.reshape(n, D), PERM_LEVELS, seed + 1
    )
    W_a = _to_whitened_increments(P_arm, dates)
    W_r = _to_whitened_increments(P_ref, dates)
    winc_res = _unclamped_energy_and_mmd_multires(
        W_a.reshape(n, D), W_r.reshape(n, D), PERM_LEVELS, seed + 2
    )

    seg_e: Dict[int, List[float]] = {B: [] for B in PERM_LEVELS}
    seg_m: Dict[int, List[float]] = {B: [] for B in PERM_LEVELS}
    for j in range(K):
        if j == 0:
            S_a, S_r = W_a[:, 0, :], W_r[:, 0, :]
        else:
            sc = math.sqrt(dates[j - 1] / float(N_STEPS))
            S_a = np.hstack([P_arm[:, j - 1, :] / sc, W_a[:, j, :]])
            S_r = np.hstack([P_ref[:, j - 1, :] / sc, W_r[:, j, :]])
        res_j = _unclamped_energy_and_mmd_multires(S_a, S_r, PERM_LEVELS, seed + 10 + j)
        for B in PERM_LEVELS:
            seg_e[B].append(res_j[B][0])
            seg_m[B].append(res_j[B][1])

    _, func_bh_q = _targeted_functionals_bh(P_arm, P_ref, dates)

    out: Dict[int, Dict[str, float]] = {}
    for B in PERM_LEVELS:
        pe_bonf = min(1.0, K * min(seg_e[B]))
        pm_bonf = min(1.0, K * min(seg_m[B]))
        out[B] = {
            "Raw_E": raw_res[B][0],
            "Raw_MMD": raw_res[B][1],
            "WInc_E": winc_res[B][0],
            "WInc_MMD": winc_res[B][1],
            "PairSeg_E_bonf": pe_bonf,
            "PairSeg_MMD_bonf": pm_bonf,
            "Func_BH": func_bh_q,
        }
    return out


def run_scenario(
    sched_name: str,
    dates: Tuple[int, ...],
    sc_name: str,
    R: int,
    gen_pair: Callable[[int], Tuple[np.ndarray, np.ndarray]],
    seed_offset: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    records: Dict[int, Dict[str, List[float]]] = {B: {} for B in PERM_LEVELS}
    for r in range(R):
        Pa, Pr = gen_pair(r)
        pv_by_B = eval_battery_multires(Pa, Pr, dates, seed=BASE_SEED + seed_offset + r * 31)
        for B, pv in pv_by_B.items():
            for k, v in pv.items():
                records[B].setdefault(k, []).append(v)

    by_B: Dict[str, Any] = {}
    for B in PERM_LEVELS:
        rec = records[B]
        stats_B: Dict[str, Any] = {}
        for k, vals in rec.items():
            arr = np.asarray(vals)
            cnt = int(np.sum(arr <= ALPHA))
            lo, hi = _wilson_ci(cnt, R)
            stats_B[k] = {"k": cnt, "R": R, "rate": round(cnt / R, 3), "wilson95": [lo, hi]}

        for cname, keys in (
            ("Comb3_PairE", ("WInc_E", "PairSeg_E_bonf", "Func_BH")),
            ("Comb3_PairM", ("WInc_MMD", "PairSeg_MMD_bonf", "Func_BH")),
        ):
            min_p = np.minimum.reduce([np.asarray(rec[k]) for k in keys])
            cnt = int(np.sum(min_p <= ALPHA / 3.0))
            lo, hi = _wilson_ci(cnt, R)
            ps_key = keys[1]
            ps_cnt = int(np.sum(np.asarray(rec[ps_key]) <= ALPHA / 3.0))
            stats_B[cname] = {
                "k": cnt,
                "R": R,
                "rate": round(cnt / R, 3),
                "wilson95": [lo, hi],
                "pairseg_branch_hits": ps_cnt,
            }
        by_B[str(B)] = stats_B

    elapsed = round(time.perf_counter() - t0, 2)
    b99 = by_B["99"]
    b499 = by_B["499"]
    b1999 = by_B["1999"]
    print(
        f"[{sched_name}:{sc_name:24s}] R={R:2d} ({elapsed:5.1f}s) | "
        f"PairE(99/499/1999)={b99['PairSeg_E_bonf']['rate']:.2f}/{b499['PairSeg_E_bonf']['rate']:.2f}/{b1999['PairSeg_E_bonf']['rate']:.2f} | "
        f"PairM={b99['PairSeg_MMD_bonf']['rate']:.2f}/{b499['PairSeg_MMD_bonf']['rate']:.2f}/{b1999['PairSeg_MMD_bonf']['rate']:.2f} | "
        f"Comb3M={b99['Comb3_PairM']['rate']:.2f}/{b499['Comb3_PairM']['rate']:.2f}/{b1999['Comb3_PairM']['rate']:.2f} "
        f"(PS_hits={b99['Comb3_PairM']['pairseg_branch_hits']}/{b499['Comb3_PairM']['pairseg_branch_hits']}/{b1999['Comb3_PairM']['pairseg_branch_hits']}) | "
        f"FuncBH={b1999['Func_BH']['rate']:.2f} RawE={b1999['Raw_E']['rate']:.2f}",
        flush=True,
    )
    return {"R": R, "n_paths": N_POWER, "elapsed_s": elapsed, "by_n_perm": by_B}


def main() -> None:
    t0 = time.perf_counter()
    poison_leap_calls = 0
    orig_leap_setup = _leap.setup

    def _poison_leap(*args, **kwargs):
        nonlocal poison_leap_calls
        poison_leap_calls += 1
        raise RuntimeError("POISON_LEAP_CALLED")

    results: Dict[str, Any] = {}

    u2_dates = UNSEEN_SCHEDULES["U2_multiscale_5pt"]
    u2_off4 = (max(1, u2_dates[0] - 4),) + u2_dates[1:]
    b4_u2 = TunedB4TwoTierGeneral(_borel_switch, L_BOREL, N_STEPS, u2_dates, m_target=0.045)

    print(f"=== U2_multiscale_5pt: dates={u2_dates} ===", flush=True)
    u2_out: Dict[str, Any] = {}
    u2_specs = [
        ("H0_B1_vs_B1", 50, lambda r: (_euler_borel_dates_batch(N_POWER, u2_dates, BASE_SEED + 10000 + r * 2), _euler_borel_dates_batch(N_POWER, u2_dates, BASE_SEED + 10000 + r * 2 + 1))),
        ("H1_short_gap_scale_10pct", 50, lambda r: (_euler_borel_dates_batch(N_POWER, u2_dates, BASE_SEED + 20000 + r * 2, short_gap_scale=1.10), _euler_borel_dates_batch(N_POWER, u2_dates, BASE_SEED + 20000 + r * 2 + 1))),
        ("H1_short_gap_scale_15pct", 50, lambda r: (_euler_borel_dates_batch(N_POWER, u2_dates, BASE_SEED + 30000 + r * 2, short_gap_scale=1.15), _euler_borel_dates_batch(N_POWER, u2_dates, BASE_SEED + 30000 + r * 2 + 1))),
        ("H1_off_by_4_short_date", 50, lambda r: (_euler_borel_dates_batch(N_POWER, u2_off4, BASE_SEED + 40000 + r * 2), _euler_borel_dates_batch(N_POWER, u2_dates, BASE_SEED + 40000 + r * 2 + 1))),
        ("H1_coarse_N64", 50, lambda r: (_euler_coarse_dates_batch(N_POWER, u2_dates, 64, BASE_SEED + 50000 + r * 2), _euler_borel_dates_batch(N_POWER, u2_dates, BASE_SEED + 50000 + r * 2 + 1))),
        ("H1_cross_time_shuffle", 50, lambda r: (
            (lambda P, rg: np.stack([P[rg.permutation(len(P)), j, :] for j in range(len(u2_dates))], axis=1))(
                _euler_borel_dates_batch(N_POWER, u2_dates, BASE_SEED + 60000 + r * 2),
                np.random.default_rng(BASE_SEED + 65000 + r),
            ),
            _euler_borel_dates_batch(N_POWER, u2_dates, BASE_SEED + 60000 + r * 2 + 1),
        )),
    ]
    for idx, (sc_name, R, fn) in enumerate(u2_specs):
        u2_out[sc_name] = run_scenario("U2", u2_dates, sc_name, R, fn, seed_offset=1000000 + idx * 10000)

    _leap.setup = _poison_leap
    try:
        u2_out["H0_B4_2tier_vs_B1"] = run_scenario(
            "U2",
            u2_dates,
            "H0_B4_2tier_vs_B1",
            30,
            lambda r: (
                np.stack([b4_u2.draw(BASE_SEED + 70000 + r * 1000 + i) for i in range(N_POWER)], axis=0),
                _euler_borel_dates_batch(N_POWER, u2_dates, BASE_SEED + 75000 + r),
            ),
            seed_offset=1900000,
        )
    finally:
        _leap.setup = orig_leap_setup
    results["U2_multiscale_5pt"] = u2_out

    u1_dates = UNSEEN_SCHEDULES["U1_prime_asym"]
    print(f"\n=== U1_prime_asym: dates={u1_dates} ===", flush=True)
    u1_out: Dict[str, Any] = {}
    u1_specs = [
        ("H0_B1_vs_B1", 50, lambda r: (_euler_borel_dates_batch(N_POWER, u1_dates, BASE_SEED + 110000 + r * 2), _euler_borel_dates_batch(N_POWER, u1_dates, BASE_SEED + 110000 + r * 2 + 1))),
        ("H1_short_gap_scale_10pct", 50, lambda r: (_euler_borel_dates_batch(N_POWER, u1_dates, BASE_SEED + 120000 + r * 2, short_gap_scale=1.10), _euler_borel_dates_batch(N_POWER, u1_dates, BASE_SEED + 120000 + r * 2 + 1))),
        ("H1_short_gap_scale_15pct", 50, lambda r: (_euler_borel_dates_batch(N_POWER, u1_dates, BASE_SEED + 130000 + r * 2, short_gap_scale=1.15), _euler_borel_dates_batch(N_POWER, u1_dates, BASE_SEED + 130000 + r * 2 + 1))),
        ("H1_coarse_N64", 50, lambda r: (_euler_coarse_dates_batch(N_POWER, u1_dates, 64, BASE_SEED + 140000 + r * 2), _euler_borel_dates_batch(N_POWER, u1_dates, BASE_SEED + 140000 + r * 2 + 1))),
    ]
    for idx, (sc_name, R, fn) in enumerate(u1_specs):
        u1_out[sc_name] = run_scenario("U1", u1_dates, sc_name, R, fn, seed_offset=2000000 + idx * 10000)
    results["U1_prime_asym"] = u1_out

    assert poison_leap_calls == 0
    report = {
        "host": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
        "config": {
            "field": "borel_switch",
            "N": N_STEPS,
            "L": L_BOREL,
            "H": "inf",
            "alpha": ALPHA,
            "n_power_per_arm": N_POWER,
            "perm_levels": list(PERM_LEVELS),
            "poison_leap_calls": poison_leap_calls,
        },
        "results": results,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = V7_DIR / "audit_perm_resolution_power_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nDONE in {report['total_elapsed_s']:.2f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
