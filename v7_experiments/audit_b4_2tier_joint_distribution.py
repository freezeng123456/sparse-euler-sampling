"""Audit Round 26: High-Power Joint Distribution Verification of B4_tuned_2tier_T712
on N=2048 BorelSwitch (H=inf).

Fixes the Round 25 max(0.0, ...) U-statistic clamp bug and runs a comprehensive joint-law
battery (n=1500 paths/arm) against exact ground-truth B1_euler (N=2048):
  - Arms: B1_euler_ref (ground truth), B1_euler_null2 (null control), B4_default_T2048,
    B4_tuned_2tier_T712, v7_default_m045 (_PoisonLeap enforced), plus 3 positive controls:
      PC1_coarse_N64 (discretization bias),
      PC2_buggy_s2_root_3pct (subtle +3% scale bug ONLY on the 22 minor k=2 blocks/quarter),
      PC3_shuffled_times (exact marginals preserved, cross-time joint dependence destroyed).
  - Tests:
      1. Unclamped U-statistic Energy Distance on 12D joint states & 12D standardized increments (500 perms)
      2. Multi-scale RBF MMD^2 (0.5x, 1x, 2x median heuristic, unclamped U-stat, 500 perms)
      3. 12x12 Joint Covariance Frobenius distance & cross-time lag-correlation max-abs diff (500 perms)
      4. 18 Joint/Nonlinear/Switch-Sensitive Path Functionals (Welch z-scores + BH-FDR)
      5. Direct structural inspection of v7_default_m045 block schedule vs B4_tuned_2tier_T712.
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
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPL = ROOT / "outputs" / "SparseReplication"
V7_DIR = ROOT / "v7_experiments"

for _p in (str(V7_DIR), str(REPL)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import leap as _leap  # noqa: E402
import rebuilt as _rebuilt  # noqa: E402
from adaptive_sparse_euler import AdaptiveSignedSeries3D  # noqa: E402
from audit_n2048_borel_vs_tuned_b4 import (  # noqa: E402
    L_BOREL,
    N_STEPS,
    OBS_DATES,
    _borel_switch,
    _euler_borel_batch,
)
from audit_n2048_borel_vs_tuned_b4_clean import TunedB4TwoTierSampler  # noqa: E402

BASE_SEED = 20261216260
N_PATHS = 1500
N_PERM = 500


def _euler_coarse_batch(n_paths: int, n_steps: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dt = 1.0 / n_steps
    sdt = math.sqrt(dt)
    s3 = L_BOREL / math.sqrt(3.0)
    obs = (n_steps // 4, n_steps // 2, 3 * n_steps // 4, n_steps)
    obs_set = {s: i for i, s in enumerate(obs)}
    X = np.zeros((n_paths, 3), dtype=np.float64)
    out = np.empty((n_paths, 4, 3), dtype=np.float64)
    for step in range(1, n_steps + 1):
        b0 = np.where(X[:, 1] >= 0.0, s3, -s3)
        b1 = np.where(X[:, 0] >= 0.0, -s3, s3)
        b2 = np.where(np.sin(3.0 * X[:, 2]) >= 0.0, s3, -s3)
        dW = rng.standard_normal((n_paths, 3)) * sdt
        X[:, 0] += b0 * dt + dW[:, 0]
        X[:, 1] += b1 * dt + dW[:, 1]
        X[:, 2] += b2 * dt + dW[:, 2]
        if step in obs_set:
            out[:, obs_set[step], :] = X
    return out


def _unclamped_energy_and_mmd(
    X: np.ndarray, Y: np.ndarray, n_perm: int, seed: int
) -> Dict[str, Any]:
    """Unclamped U-statistic Energy Distance & multi-bandwidth RBF MMD^2."""
    n, m = X.shape[0], Y.shape[0]
    Z = np.vstack([X, Y])
    sq = np.sum(Z * Z, axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T), 0.0)
    D = np.sqrt(D2)

    # Median heuristic bandwidth on nonzero upper triangle
    iu = np.triu_indices(n + m, k=1)
    med_d2 = float(np.median(D2[iu]))
    if med_d2 <= 0.0:
        med_d2 = 1.0
    # Multi-scale RBF kernel sum (0.5x, 1.0x, 2.0x median bandwidth)
    K = (
        np.exp(-D2 / (2.0 * 0.25 * med_d2))
        + np.exp(-D2 / (2.0 * 1.0 * med_d2))
        + np.exp(-D2 / (2.0 * 4.0 * med_d2))
    ) / 3.0
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(D, 0.0)

    # Exact U-statistic via O(N^2) matrix-vector product (diag(D)=diag(K)=0):
    # u in {0,1}^{n+m} with sum(u)=n, v = 1 - u with sum(v)=m.
    # For symmetric M with zero diagonal:
    #   sum_{i,j in X} M_ij = u^T M u, sum_{i,j in Y} M_ij = v^T M v, sum_{i in X, j in Y} M_ij = u^T M v.
    # Notice v^T M v = tot - 2 * u^T M 1 + u^T M u, and u^T M v = u^T M 1 - u^T M u.
    row_D = D.sum(axis=1)
    tot_D = float(row_D.sum())
    row_K = K.sum(axis=1)
    tot_K = float(row_K.sum())

    def _u_stats_from_mask(u: np.ndarray) -> Tuple[float, float]:
        # Energy U-stat = 2*d_xy - d_xx - d_yy
        # MMD^2  U-stat = k_xx + k_yy - 2*k_xy
        Du = D @ u
        s_xx_d = float(u @ Du)
        s_x1_d = float(u @ row_D)
        s_xy_d = s_x1_d - s_xx_d
        s_yy_d = tot_D - 2.0 * s_x1_d + s_xx_d
        e_u = 2.0 * (s_xy_d / (n * m)) - (s_xx_d / (n * (n - 1))) - (s_yy_d / (m * (m - 1)))

        Ku = K @ u
        s_xx_k = float(u @ Ku)
        s_x1_k = float(u @ row_K)
        s_xy_k = s_x1_k - s_xx_k
        s_yy_k = tot_K - 2.0 * s_x1_k + s_xx_k
        m_u = (s_xx_k / (n * (n - 1))) + (s_yy_k / (m * (m - 1))) - 2.0 * (s_xy_k / (n * m))
        return float(e_u), float(m_u)

    u0 = np.zeros(n + m, dtype=np.float64)
    u0[:n] = 1.0
    obs_e, obs_m = _u_stats_from_mask(u0)

    rng = np.random.default_rng(seed)
    ge_e = 0
    ge_m = 0
    # Batch 50 permutations at a time for BLAS gemm speed
    batch = 50
    for start in range(0, n_perm, batch):
        b = min(batch, n_perm - start)
        U = np.zeros((n + m, b), dtype=np.float64)
        for j in range(b):
            U[rng.choice(n + m, size=n, replace=False), j] = 1.0
        DU = D @ U
        s_xx_d = np.einsum("ij,ij->j", U, DU)
        s_x1_d = row_D @ U
        s_xy_d = s_x1_d - s_xx_d
        s_yy_d = tot_D - 2.0 * s_x1_d + s_xx_d
        e_vals = 2.0 * (s_xy_d / (n * m)) - (s_xx_d / (n * (n - 1))) - (s_yy_d / (m * (m - 1)))
        ge_e += int(np.sum(e_vals >= obs_e - 1e-15))

        KU = K @ U
        s_xx_k = np.einsum("ij,ij->j", U, KU)
        s_x1_k = row_K @ U
        s_xy_k = s_x1_k - s_xx_k
        s_yy_k = tot_K - 2.0 * s_x1_k + s_xx_k
        m_vals = (s_xx_k / (n * (n - 1))) + (s_yy_k / (m * (m - 1))) - 2.0 * (s_xy_k / (n * m))
        ge_m += int(np.sum(m_vals >= obs_m - 1e-15))

    return {
        "energy_u": obs_e,
        "energy_p": float((ge_e + 1) / (n_perm + 1)),
        "mmd2_u": obs_m,
        "mmd2_p": float((ge_m + 1) / (n_perm + 1)),
    }


def _cov_and_lag_test(
    X: np.ndarray, Y: np.ndarray, n_perm: int, seed: int
) -> Dict[str, Any]:
    """Tests 12x12 joint covariance matrix Frobenius distance & cross-time off-diagonal block diff."""
    n, m = X.shape[0], Y.shape[0]
    Z = np.vstack([X, Y])

    # Mask for cross-time blocks (3x3 diagonal blocks excluded)
    cross_mask = np.ones((12, 12), dtype=bool)
    for q in range(4):
        cross_mask[3 * q : 3 * (q + 1), 3 * q : 3 * (q + 1)] = False

    def _stats(ix: np.ndarray, iy: np.ndarray) -> Tuple[float, float]:
        cx = np.cov(Z[ix], rowvar=False)
        cy = np.cov(Z[iy], rowvar=False)
        diff = cx - cy
        frob = float(np.linalg.norm(diff, ord="fro"))
        cross_max = float(np.max(np.abs(diff[cross_mask])))
        return frob, cross_max

    obs_frob, obs_cross = _stats(np.arange(n), np.arange(n, n + m))
    rng = np.random.default_rng(seed)
    ge_f, ge_c = 0, 0
    for _ in range(n_perm):
        perm = rng.permutation(n + m)
        f, c = _stats(perm[:n], perm[n:])
        if f >= obs_frob - 1e-15:
            ge_f += 1
        if c >= obs_cross - 1e-15:
            ge_c += 1
    return {
        "cov_frob": obs_frob,
        "cov_frob_p": float((ge_f + 1) / (n_perm + 1)),
        "cross_time_cov_max_abs": obs_cross,
        "cross_time_cov_p": float((ge_c + 1) / (n_perm + 1)),
    }


def _compute_functionals(P: np.ndarray) -> Dict[str, np.ndarray]:
    """18 targeted joint, cross-time, nonlinear, and Borel-switch-sensitive functionals.
    P shape: (n, 4, 3) corresponding to ticks (512, 1024, 1536, 2048)."""
    x1, x2, x3, x4 = P[:, 0, :], P[:, 1, :], P[:, 2, :], P[:, 3, :]
    d1 = x1
    d2 = x2 - x1
    d3 = x3 - x2
    d4 = x4 - x3
    w = np.array([0.7, -0.5, 0.9, -0.4, 0.8, -0.6, 0.5, 0.3, -0.7, 0.6, -0.8, 0.4])
    flat = P.reshape(P.shape[0], 12)
    return {
        "x4_0": x4[:, 0],
        "x4_1": x4[:, 1],
        "x4_2": x4[:, 2],
        "rad2_x4": np.sum(x4 * x4, axis=1),
        "x1_0": x1[:, 0],
        "x2_1": x2[:, 1],
        "x3_2": x3[:, 2],
        "dot_x1_x4": np.sum(x1 * x4, axis=1),
        "dot_x2_x4": np.sum(x2 * x4, axis=1),
        "lag_d1_d2": np.sum(d1 * d2, axis=1),
        "lag_d2_d3": np.sum(d2 * d3, axis=1),
        "lag_d3_d4": np.sum(d3 * d4, axis=1),
        "swirl_1_4": x1[:, 0] * x4[:, 1] - x1[:, 1] * x4[:, 0],
        "bridge_x2_halfx4": np.sum((x2 - 0.5 * x4) ** 2, axis=1),
        "max_norm": np.max(np.linalg.norm(P, axis=2), axis=1),
        "ind_switch_joint1": ((x1[:, 1] >= 0.0) & (x4[:, 0] >= 0.0)).astype(np.float64),
        "ind_switch_joint2": ((np.sin(3.0 * x2[:, 2]) >= 0.0) & (x4[:, 2] > x2[:, 2])).astype(np.float64),
        "joint_cf_cos": np.cos(flat @ w),
    }


def _functional_z_battery(P_arm: np.ndarray, P_ref: np.ndarray) -> Dict[str, Any]:
    fa = _compute_functionals(P_arm)
    fr = _compute_functionals(P_ref)
    z_map = {}
    p_vals = []
    names = list(fa.keys())
    for k in names:
        a, r = fa[k], fr[k]
        se = math.sqrt(float(np.var(a, ddof=1)) / len(a) + float(np.var(r, ddof=1)) / len(r))
        z = float((np.mean(a) - np.mean(r)) / se) if se > 0 else 0.0
        p = float(math.erfc(abs(z) / math.sqrt(2.0)))
        z_map[k] = round(z, 3)
        p_vals.append(p)

    # Benjamini-Hochberg FDR
    order = np.argsort(p_vals)
    m = len(p_vals)
    bh_min_q = 1.0
    for rank, idx in enumerate(order, start=1):
        q = min(1.0, p_vals[idx] * m / rank)
        bh_min_q = min(bh_min_q, q)

    abs_z = [abs(v) for v in z_map.values()]
    max_name = names[int(np.argmax(abs_z))]
    return {
        "n_functionals": m,
        "max_abs_z": float(max(abs_z)),
        "max_abs_z_name": max_name,
        "count_abs_z_gt_2": int(sum(1 for v in abs_z if v > 2.0)),
        "count_abs_z_gt_3": int(sum(1 for v in abs_z if v > 3.0)),
        "bh_min_q": float(bh_min_q),
        "z_scores": z_map,
    }


def _to_std_increments(P: np.ndarray) -> np.ndarray:
    """Convert (n, 4, 3) paths to (n, 12) standardized increments (each dt=1/4 -> scale by 2)."""
    inc = np.empty_like(P)
    inc[:, 0, :] = P[:, 0, :]
    inc[:, 1:, :] = P[:, 1:, :] - P[:, :-1, :]
    return (inc * 2.0).reshape(P.shape[0], 12)


def main() -> None:
    t0 = time.perf_counter()

    # Structural check of v7_default_m045 block schedule
    poison_leap_calls = 0
    orig_leap_setup = _leap.setup

    def _poison_leap(*args, **kwargs):
        nonlocal poison_leap_calls
        poison_leap_calls += 1
        raise RuntimeError("POISON_LEAP_CALLED")

    _leap.setup = _poison_leap
    try:
        v7_sm = AdaptiveSignedSeries3D(
            _borel_switch, L_BOREL, N_STEPS, list(OBS_DATES), m_target=0.045, direct_euler_cutoff=0
        )
        # Inspect internal schedule if exposed
        v7_sched_info = {
            k: (len(v) if isinstance(v, (list, tuple)) else v)
            for k, v in v7_sm.__dict__.items()
            if any(tok in k.lower() for tok in ("block", "step", "plan", "seg", "tick", "sched", "m_"))
        }
        # Draw v7 paths
        P_v7 = np.stack(
            [np.asarray(v7_sm.draw(BASE_SEED + 300000 + i), dtype=np.float64) for i in range(N_PATHS)],
            axis=0,
        )
    finally:
        _leap.setup = orig_leap_setup
    assert poison_leap_calls == 0

    # Ground truth & null control
    P_ref = _euler_borel_batch(N_PATHS, BASE_SEED + 10000)
    P_null2 = _euler_borel_batch(N_PATHS, BASE_SEED + 20000)

    # B4 default & B4 2-tier T712
    b4_def = _rebuilt.setup(_borel_switch, L_BOREL, None, N_STEPS, list(OBS_DATES))
    P_b4_def = np.stack(
        [np.asarray(b4_def.draw(BASE_SEED + 100000 + i), dtype=np.float64) for i in range(N_PATHS)],
        axis=0,
    )

    b4_2tier = TunedB4TwoTierSampler(_borel_switch, L_BOREL, N_STEPS)
    P_b4_2tier = np.stack(
        [np.asarray(b4_2tier.draw(BASE_SEED + 200000 + i), dtype=np.float64) for i in range(N_PATHS)],
        axis=0,
    )

    # Positive Control 1: Coarse N=64 Euler (discretization bias)
    P_pc1 = _euler_coarse_batch(N_PATHS, 64, BASE_SEED + 400000)

    # Positive Control 2: Subtle +3% bug ONLY on s2._root (only affects the 22 minor k=2 blocks/quarter)
    b4_buggy = TunedB4TwoTierSampler(_borel_switch, L_BOREL, N_STEPS)
    b4_buggy.s2._root *= 1.03
    P_pc2 = np.stack(
        [np.asarray(b4_buggy.draw(BASE_SEED + 500000 + i), dtype=np.float64) for i in range(N_PATHS)],
        axis=0,
    )

    # Positive Control 3: Marginal-preserving cross-time permutation (exact marginals, broken joint law)
    rng_shuf = np.random.default_rng(BASE_SEED + 600000)
    P_pc3 = P_null2.copy()
    for q in range(4):
        P_pc3[:, q, :] = P_pc3[rng_shuf.permutation(N_PATHS), q, :]

    arms = [
        ("B1_euler_null2", P_null2),
        ("B4_default_T2048", P_b4_def),
        ("B4_tuned_2tier_T712", P_b4_2tier),
        ("v7_default_m045", P_v7),
        ("PC1_coarse_N64", P_pc1),
        ("PC2_buggy_s2_root_3pct", P_pc2),
        ("PC3_shuffled_times", P_pc3),
    ]

    ref_flat = P_ref.reshape(N_PATHS, 12)
    ref_inc = _to_std_increments(P_ref)

    results: Dict[str, Any] = {}
    for idx, (name, P_arm) in enumerate(arms):
        arm_flat = P_arm.reshape(N_PATHS, 12)
        arm_inc = _to_std_increments(P_arm)
        em_state = _unclamped_energy_and_mmd(arm_flat, ref_flat, N_PERM, BASE_SEED + 700000 + idx)
        em_inc = _unclamped_energy_and_mmd(arm_inc, ref_inc, N_PERM, BASE_SEED + 800000 + idx)
        cov_res = _cov_and_lag_test(arm_flat, ref_flat, N_PERM, BASE_SEED + 900000 + idx)
        func_res = _functional_z_battery(P_arm, P_ref)
        results[name] = {
            "state_12d": em_state,
            "increments_12d": em_inc,
            "cov_12x12": cov_res,
            "functionals_18": func_res,
        }
        print(
            f"{name:22s} | E_st={em_state['energy_u']:+.5f}(p={em_state['energy_p']:.3f}) "
            f"MMD_st={em_state['mmd2_u']:+.5f}(p={em_state['mmd2_p']:.3f}) "
            f"E_inc={em_inc['energy_u']:+.5f}(p={em_inc['energy_p']:.3f}) "
            f"CovF={cov_res['cov_frob']:.4f}(p={cov_res['cov_frob_p']:.3f}) "
            f"CrossMax={cov_res['cross_time_cov_max_abs']:.4f}(p={cov_res['cross_time_cov_p']:.3f}) "
            f"max|z|={func_res['max_abs_z']:.2f}({func_res['max_abs_z_name']}) BH_q={func_res['bh_min_q']:.3f}",
            flush=True,
        )

    # Also direct pairwise comparison: B4_tuned_2tier_T712 vs B4_default_T2048 & vs v7_default_m045
    pairwise = {}
    for label, P_a, P_b in (
        ("B4_2tier_vs_B4_default", P_b4_2tier, P_b4_def),
        ("B4_2tier_vs_v7_default", P_b4_2tier, P_v7),
    ):
        em_st = _unclamped_energy_and_mmd(P_a.reshape(N_PATHS, 12), P_b.reshape(N_PATHS, 12), N_PERM, BASE_SEED + 950000)
        cov_p = _cov_and_lag_test(P_a.reshape(N_PATHS, 12), P_b.reshape(N_PATHS, 12), N_PERM, BASE_SEED + 960000)
        fz = _functional_z_battery(P_a, P_b)
        pairwise[label] = {"state_12d": em_st, "cov_12x12": cov_p, "functionals_18": fz}
        print(
            f"[PAIR] {label:24s} | E_st={em_st['energy_u']:+.5f}(p={em_st['energy_p']:.3f}) "
            f"MMD_st={em_st['mmd2_u']:+.5f}(p={em_st['mmd2_p']:.3f}) "
            f"CovF={cov_p['cov_frob']:.4f}(p={cov_p['cov_frob_p']:.3f}) "
            f"max|z|={fz['max_abs_z']:.2f} BH_q={fz['bh_min_q']:.3f}",
            flush=True,
        )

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
            "dates": list(OBS_DATES),
            "n_paths_per_arm": N_PATHS,
            "n_perm": N_PERM,
            "poison_leap_calls": poison_leap_calls,
            "v7_sched_info": v7_sched_info,
        },
        "arms_vs_B1_euler_ref": results,
        "pairwise_checks": pairwise,
        "total_elapsed_s": time.perf_counter() - t0,
    }
    out_path = V7_DIR / "audit_b4_2tier_joint_distribution_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"DONE in {report['total_elapsed_s']:.2f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
