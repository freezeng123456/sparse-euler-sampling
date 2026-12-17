"""High-Dimensional Joint Distribution Audit for GeneralDimSignedSeries.

Distribution-free multivariate joint-law tests across d in {10, 20, 30, 50}
(joint vector dimensions D in {30, 50, 60}):
  1. Multivariate Energy Distance (ED) permutation test (n_perm=499)
  2. Multi-scale Gaussian RBF MMD permutation test (n_perm=499)
  3. Cramér-Wold Sliced Random-Projection (P=200) Max-KS & Max-W1 permutation test
  4. Mardia Multivariate Skewness & Kurtosis (for analytic Gaussian configs)
  5. Distribution-free Max-Pair Correlation FWER & Strong-Block Directional
     permutation tests (replacing misspecified Gaussian Fisher-z on non-smooth SDEs)
  6. Positive Controls (PC1 localized 4D correlation attenuation in 60D; PC2
     real GeneralDimSignedSeries L-violation at d=30) to certify test power.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from audit_general_dim_distribution import (  # noqa: E402
    InstrumentedGeneralDim,
    chi2_sf_approx,
    dense_euler_batch,
)
from audit_highdim_moments_corr import (  # noqa: E402
    make_strongly_coupled_nonsmooth_drift,
)


def _pairwise_sq_dists(Z: np.ndarray) -> np.ndarray:
    sq = np.sum(Z * Z, axis=1)
    return np.maximum(0.0, sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T))


def ed_and_mmd_perm_tests(
    X: np.ndarray,
    Y: np.ndarray,
    n_perm: int = 499,
    seed: int = 10101,
) -> Dict[str, float]:
    """Exact permutation tests for Energy Distance and Multi-Scale RBF MMD."""
    rng = np.random.default_rng(seed)
    n, m = len(X), len(Y)
    total = n + m
    Z = np.vstack([X, Y])
    D2 = _pairwise_sq_dists(Z)
    D = np.sqrt(D2)

    # Multi-scale RBF kernel matrix using median heuristic on upper triangle
    iu = np.triu_indices(total, k=1)
    med_d2 = float(np.median(D2[iu]))
    if med_d2 <= 0.0:
        med_d2 = 1.0
    K_mat = np.zeros_like(D2)
    for scale in (0.5, 1.0, 2.0):
        K_mat += np.exp(-D2 / (2.0 * (scale * scale) * med_d2))
    K_mat /= 3.0
    np.fill_diagonal(K_mat, 0.0)
    np.fill_diagonal(D, 0.0)

    def _u_stat(M_mat: np.ndarray, mask_x: np.ndarray) -> float:
        # Vectorized U-statistic using indicator vectors w in {+1/n, -1/m}
        # For ED: 2*E[d(X,Y)] - E[d(X,X')] - E[d(Y,Y')] = -w^T D w  (up to diag=0)
        # For MMD^2: E[k(X,X')] + E[k(Y,Y')] - 2*E[k(X,Y)] = w^T K w
        idx_x = mask_x
        idx_y = ~mask_x
        s_xx = float(M_mat[np.ix_(idx_x, idx_x)].sum()) / (n * (n - 1))
        s_yy = float(M_mat[np.ix_(idx_y, idx_y)].sum()) / (m * (m - 1))
        s_xy = float(M_mat[np.ix_(idx_x, idx_y)].sum()) / (n * m)
        return s_xx + s_yy - 2.0 * s_xy

    # Fast matrix-vector formulation for permutations:
    # Let u_x = 1_X, u_y = 1_Y. Since diag(M)=0:
    # s_xx = (u_x^T M u_x) / (n*(n-1)), s_yy = (u_y^T M u_y) / (m*(m-1)), s_xy = (u_x^T M u_y) / (n*m)
    def _batch_u_stats(M_mat: np.ndarray, U_x: np.ndarray) -> np.ndarray:
        # U_x: shape (total, B) binary {0,1}
        U_y = 1.0 - U_x
        MU_x = M_mat @ U_x
        MU_y = M_mat @ U_y
        s_xx = np.sum(U_x * MU_x, axis=0) / (n * (n - 1))
        s_yy = np.sum(U_y * MU_y, axis=0) / (m * (m - 1))
        s_xy = np.sum(U_x * MU_y, axis=0) / (n * m)
        return s_xx + s_yy - 2.0 * s_xy

    U_all = np.zeros((total, n_perm + 1), dtype=np.float64)
    U_all[:n, 0] = 1.0
    for b in range(1, n_perm + 1):
        perm = rng.permutation(total)
        U_all[perm[:n], b] = 1.0

    # ED = -(s_xx + s_yy - 2*s_xy) = 2*s_xy - s_xx - s_yy
    ed_vals = -_batch_u_stats(D, U_all)
    mmd_vals = _batch_u_stats(K_mat, U_all)

    ed_obs = float(ed_vals[0])
    ed_p = float((np.sum(ed_vals[1:] >= ed_obs) + 1.0) / (n_perm + 1.0))
    mmd_obs = float(mmd_vals[0])
    mmd_p = float((np.sum(mmd_vals[1:] >= mmd_obs) + 1.0) / (n_perm + 1.0))

    return {
        "ed_stat": round(ed_obs, 6),
        "ed_perm_p": round(ed_p, 4),
        "mmd2_stat": round(mmd_obs, 6),
        "mmd2_perm_p": round(mmd_p, 4),
    }


def sliced_cramer_wold_perm_test(
    X: np.ndarray,
    Y: np.ndarray,
    n_proj: int = 200,
    n_perm: int = 499,
    seed: int = 20202,
) -> Dict[str, float]:
    """Cramér-Wold random-projection Max-KS and Max-W1 permutation test (FWER-controlled)."""
    rng = np.random.default_rng(seed)
    n, D_dim = X.shape
    m = len(Y)
    total = n + m
    Z = np.vstack([X, Y])
    # Draw P unit-sphere random projections
    U = rng.standard_normal((D_dim, n_proj))
    U /= np.linalg.norm(U, axis=0, keepdims=True)
    # Projected data: shape (total, n_proj)
    P = Z @ U

    # Pre-sort each projection once to compute exact KS & W1 fast via rank indicators
    order = np.argsort(P, axis=0)  # (total, n_proj)
    P_sorted = np.take_along_axis(P, order, axis=0)
    diffs = np.diff(P_sorted, axis=0)  # (total-1, n_proj)

    def _stats_for_labels(is_x: np.ndarray) -> Tuple[float, float]:
        # is_x: bool array (total,)
        lx = is_x[order]  # (total, n_proj)
        cdf_x = np.cumsum(lx, axis=0, dtype=np.float64) / n
        cdf_y = np.cumsum(~lx, axis=0, dtype=np.float64) / m
        diff_cdf = np.abs(cdf_x - cdf_y)
        max_ks = float(np.max(diff_cdf))
        w1_per_proj = np.sum(diff_cdf[:-1, :] * diffs, axis=0)
        max_w1 = float(np.max(w1_per_proj))
        return max_ks, max_w1

    is_x_obs = np.zeros(total, dtype=bool)
    is_x_obs[:n] = True
    obs_ks, obs_w1 = _stats_for_labels(is_x_obs)

    ks_ge = 0
    w1_ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(total)
        mask = np.zeros(total, dtype=bool)
        mask[perm[:n]] = True
        ks_b, w1_b = _stats_for_labels(mask)
        if ks_b >= obs_ks:
            ks_ge += 1
        if w1_b >= obs_w1:
            w1_ge += 1

    return {
        "n_proj": n_proj,
        "sliced_max_ks": round(obs_ks, 4),
        "sliced_max_ks_perm_p": round((ks_ge + 1.0) / (n_perm + 1.0), 4),
        "sliced_max_w1": round(obs_w1, 4),
        "sliced_max_w1_perm_p": round((w1_ge + 1.0) / (n_perm + 1.0), 4),
    }


def mardia_multivariate_normality(X: np.ndarray) -> Dict[str, float]:
    """Mardia's multivariate skewness (b1,p) and kurtosis (b2,p) tests."""
    n, p = X.shape
    Xc = X - X.mean(axis=0, keepdims=True)
    S = (Xc.T @ Xc) / n  # MLE covariance per Mardia (1970)
    S_inv = np.linalg.inv(S)
    # Gram matrix G_ij = (x_i - mu)^T S^{-1} (x_j - mu)
    W = Xc @ S_inv
    G = W @ Xc.T
    b1p = float(np.mean(G ** 3))
    b2p = float(np.mean(np.diag(G) ** 2))

    # Small-sample corrected chi2 for skewness
    c_corr = (p + 1.0) * (n + 1.0) * (n + 3.0) / (n * ((n + 1.0) * (p + 1.0) - 6.0))
    skew_stat = (n * b1p * c_corr) / 6.0
    df_skew = p * (p + 1) * (p + 2) // 6
    skew_p = chi2_sf_approx(skew_stat, df_skew)

    # Normal approx for kurtosis
    mean_b2p = p * (p + 2.0) * (n - 1.0) / (n + 1.0)
    var_b2p = 8.0 * p * (p + 2.0) / n
    kurt_z = (b2p - mean_b2p) / math.sqrt(var_b2p)
    kurt_p = math.erfc(abs(kurt_z) / math.sqrt(2.0))

    return {
        "mardia_b1p": round(b1p, 4),
        "mardia_skew_df": df_skew,
        "mardia_skew_p": round(skew_p, 4),
        "mardia_b2p": round(b2p, 4),
        "mardia_kurt_z": round(kurt_z, 3),
        "mardia_kurt_p": round(kurt_p, 4),
    }


def corr_matrix_perm_audit(
    X: np.ndarray,
    Y: np.ndarray,
    strong_k: int = 4,
    n_perm: int = 499,
    seed: int = 30303,
) -> Dict[str, object]:
    """Distribution-free permutation test for max|r_X - r_Y|, Frobenius diff, and 4x4 strong block mean diff."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    m = len(Y)
    total = n + m
    Z = np.vstack([X, Y])
    iu = np.triu_indices(d, k=1)
    iu_strong = np.triu_indices(strong_k, k=1)

    def _stats(A: np.ndarray, B: np.ndarray) -> Tuple[float, float, float, np.ndarray]:
        rA = np.corrcoef(A, rowvar=False)
        rB = np.corrcoef(B, rowvar=False)
        diff = rA - rB
        off_diff = diff[iu]
        max_abs = float(np.max(np.abs(off_diff)))
        frob = float(np.linalg.norm(diff, ord="fro"))
        strong_mean_diff = float(np.mean(diff[:strong_k, :strong_k][iu_strong]))
        return max_abs, frob, strong_mean_diff, off_diff

    obs_max, obs_frob, obs_smean, obs_off = _stats(X, Y)
    worst_idx = int(np.argmax(np.abs(obs_off)))
    wi, wj = int(iu[0][worst_idx]), int(iu[1][worst_idx])

    max_ge = 0
    frob_ge = 0
    smean_le = 0
    smean_abs_ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(total)
        mx, fr, sm_d, _ = _stats(Z[perm[:n]], Z[perm[n:]])
        if mx >= obs_max:
            max_ge += 1
        if fr >= obs_frob:
            frob_ge += 1
        if sm_d <= obs_smean:
            smean_le += 1
        if abs(sm_d) >= abs(obs_smean):
            smean_abs_ge += 1

    return {
        "max_abs_corr_diff": round(obs_max, 4),
        "worst_pair": [wi, wj],
        "max_abs_corr_perm_p": round((max_ge + 1.0) / (n_perm + 1.0), 4),
        "corr_frob_diff": round(obs_frob, 4),
        "corr_frob_perm_p": round((frob_ge + 1.0) / (n_perm + 1.0), 4),
        "strong_4x4_mean_r_diff": round(obs_smean, 4),
        "strong_4x4_1sided_neg_perm_p": round((smean_le + 1.0) / (n_perm + 1.0), 4),
        "strong_4x4_2sided_perm_p": round((smean_abs_ge + 1.0) / (n_perm + 1.0), 4),
    }


def spawn_seeds(master_seed: int, M: int):
    ss = np.random.SeedSequence(master_seed)
    return [np.random.default_rng(child) for child in ss.spawn(M)]


def main() -> None:
    t_start = time.perf_counter()
    report: Dict[str, object] = {"joint_tests": [], "positive_controls": []}

    # --- J1 & J2: High-Dim Strongly Coupled Non-Smooth Multi-Date (K=3) vs B1 ---
    coupled_configs = [
        ("J1_d10_K3_coupled", 10, 0.8, 1024, 1200, 0.14, 202601),
        ("J2_d20_K3_coupled", 20, 0.8, 2048, 1000, 0.14, 202602),
    ]
    j2_b1_cache = None
    for tag, d, L, N, M, gamma_t, mseed in coupled_configs:
        obs_steps = (N // 4, N // 2, N)
        b_single, b_batch = make_strongly_coupled_nonsmooth_drift(d, L)
        t0 = time.perf_counter()
        sm = InstrumentedGeneralDim(
            b_single, d=d, L=L, N=N, obs_steps=obs_steps, horizon=1.0, gamma_target=gamma_t
        )
        gens = spawn_seeds(mseed, M)
        gd = np.empty((M, 3, d), dtype=np.float64)
        tot_fact = 0
        for i, g in enumerate(gens):
            gd[i] = sm.draw(g)
            tot_fact += int(sm.last["factories"])
        t_gd = time.perf_counter() - t0

        b1 = dense_euler_batch(b_batch, d=d, N=N, obs_steps=obs_steps, M=M, seed=mseed + 50000)
        if tag == "J2_d20_K3_coupled":
            j2_b1_cache = b1.copy()

        X_flat = gd.reshape(M, -1)
        Y_flat = b1.reshape(M, -1)
        ed_mmd = ed_and_mmd_perm_tests(X_flat, Y_flat, n_perm=499, seed=mseed + 100)
        sliced = sliced_cramer_wold_perm_test(X_flat, Y_flat, n_proj=200, n_perm=499, seed=mseed + 200)
        corr_perm = corr_matrix_perm_audit(gd[:, 2, :], b1[:, 2, :], strong_k=4, n_perm=499, seed=mseed + 300)

        entry = {
            "tag": tag,
            "kind": "coupled_nonsmooth_K3_vs_B1",
            "d": d,
            "K": 3,
            "joint_dim_D": 3 * d,
            "L": L,
            "N": N,
            "M": M,
            "gamma_target": gamma_t,
            "elapsed_gd_s": round(t_gd, 2),
            "total_factories": tot_fact,
            "max_ratio_all": round(float(sm.inv_stats["max_ratio_all"]), 5),
            "violations_gt_B_tol": int(sm.inv_stats["violations_gt_B_tol"]),
            **ed_mmd,
            **sliced,
            **corr_perm,
        }
        report["joint_tests"].append(entry)
        print(
            f"[{tag}] D={3*d:2d} M={M} fact={tot_fact:5d} ({t_gd:.1f}s) | "
            f"ED_p={entry['ed_perm_p']:.4f} MMD_p={entry['mmd2_perm_p']:.4f} "
            f"SlKS_p={entry['sliced_max_ks_perm_p']:.4f} SlW1_p={entry['sliced_max_w1_perm_p']:.4f} | "
            f"MaxCorrPerm_p={entry['max_abs_corr_perm_p']:.4f} Strong4x4_2s_p={entry['strong_4x4_2sided_perm_p']:.4f} "
            f"(diff={entry['strong_4x4_mean_r_diff']:+.4f}) viol={entry['violations_gt_B_tol']}",
            flush=True,
        )

    # --- J3, J4, J5: High-Dim Analytic Gaussian (d=30 default, d=30 factory, d=50 default) ---
    gauss_configs = [
        ("J3_d30_default", 30, 0.5, 4096, 1500, 0.10, 202603),
        ("J4_d30_factory", 30, 1.0, 8192, 1200, 0.14, 202604),
        ("J5_d50_default", 50, 0.5, 8192, 1200, 0.10, 202605),
    ]
    for tag, d, L, N, M, gamma_t, mseed in gauss_configs:
        c_vec = np.zeros(d, dtype=np.float64)
        c_vec[0] = L

        def b_const(_x, cv=c_vec):
            return cv

        t0 = time.perf_counter()
        sm = InstrumentedGeneralDim(
            b_const, d=d, L=L, N=N, obs_steps=[N], horizon=1.0, gamma_target=gamma_t
        )
        gens = spawn_seeds(mseed, M)
        X = np.empty((M, d), dtype=np.float64)
        tot_fact = 0
        for i, g in enumerate(gens):
            X[i] = sm.draw(g)[0]
            tot_fact += int(sm.last["factories"])
        t_gd = time.perf_counter() - t0

        rng_ref = np.random.default_rng(mseed + 90000)
        Y = rng_ref.standard_normal((M, d))
        Y[:, 0] += L

        ed_mmd = ed_and_mmd_perm_tests(X, Y, n_perm=499, seed=mseed + 100)
        sliced = sliced_cramer_wold_perm_test(X, Y, n_proj=200, n_perm=499, seed=mseed + 200)
        mardia = mardia_multivariate_normality(X)

        # Also record exact per-coord max mean z to check J3 vs prior P1_d30 z=4.036
        true_m = np.zeros(d)
        true_m[0] = L
        mz = (X.mean(axis=0) - true_m) * math.sqrt(M)
        max_mz = float(np.max(np.abs(mz)))
        max_mz_idx = int(np.argmax(np.abs(mz)))
        bonf_mz_p = min(1.0, d * math.erfc(max_mz / math.sqrt(2.0)))

        entry = {
            "tag": tag,
            "kind": "analytic_gaussian_vs_exact_iid",
            "d": d,
            "K": 1,
            "joint_dim_D": d,
            "L": L,
            "N": N,
            "M": M,
            "gamma_target": gamma_t,
            "elapsed_gd_s": round(t_gd, 2),
            "total_factories": tot_fact,
            "max_ratio_all": round(float(sm.inv_stats["max_ratio_all"]), 5),
            "violations_gt_B_tol": int(sm.inv_stats["violations_gt_B_tol"]),
            "max_abs_coord_mean_z": round(max_mz, 3),
            "max_mean_z_coord": max_mz_idx,
            "bonf_mean_p": round(bonf_mz_p, 4),
            **ed_mmd,
            **sliced,
            **mardia,
        }
        report["joint_tests"].append(entry)
        print(
            f"[{tag}] D={d:2d} M={M} fact={tot_fact:5d} ({t_gd:.1f}s) | "
            f"ED_p={entry['ed_perm_p']:.4f} MMD_p={entry['mmd2_perm_p']:.4f} "
            f"SlKS_p={entry['sliced_max_ks_perm_p']:.4f} SlW1_p={entry['sliced_max_w1_perm_p']:.4f} | "
            f"Mardia(skew_p={entry['mardia_skew_p']:.4f}, kurt_p={entry['mardia_kurt_p']:.4f}) "
            f"max|mz|={max_mz:.2f}(c{max_mz_idx},bonf={bonf_mz_p:.3f}) viol={entry['violations_gt_B_tol']}",
            flush=True,
        )

    # --- Positive Control 1: Localized 4D correlation destruction in 60D (J2 B1 vs shuffled 4D block) ---
    assert j2_b1_cache is not None
    rng_pc1 = np.random.default_rng(2026991)
    M_pc1 = len(j2_b1_cache)
    b1_ref2 = dense_euler_batch(
        make_strongly_coupled_nonsmooth_drift(20, 0.8)[1],
        d=20, N=2048, obs_steps=(512, 1024, 2048), M=M_pc1, seed=2026992
    )
    # Corrupt ONLY coords 0..3 independently by permuting rows of coords 1,2,3 (preserves ALL 1D marginals!)
    b1_corrupt = b1_ref2.copy()
    for c_idx in (1, 2, 3):
        b1_corrupt[:, :, c_idx] = b1_corrupt[rng_pc1.permutation(M_pc1), :, c_idx]
    pc1_ed_mmd = ed_and_mmd_perm_tests(
        b1_corrupt.reshape(M_pc1, -1), j2_b1_cache.reshape(M_pc1, -1), n_perm=499, seed=2026993
    )
    pc1_sliced = sliced_cramer_wold_perm_test(
        b1_corrupt.reshape(M_pc1, -1), j2_b1_cache.reshape(M_pc1, -1), n_proj=200, n_perm=499, seed=2026994
    )
    pc1_corr = corr_matrix_perm_audit(
        b1_corrupt[:, 2, :], j2_b1_cache[:, 2, :], strong_k=4, n_perm=499, seed=2026995
    )
    pc1_entry = {
        "tag": "PC1_60D_marginals_intact_4D_corr_broken",
        "joint_dim_D": 60,
        "M": M_pc1,
        **pc1_ed_mmd,
        **pc1_sliced,
        **pc1_corr,
    }
    report["positive_controls"].append(pc1_entry)
    print(
        f"[PC1 60D corr-broken] ED_p={pc1_entry['ed_perm_p']:.4f} MMD_p={pc1_entry['mmd2_perm_p']:.4f} "
        f"SlKS_p={pc1_entry['sliced_max_ks_perm_p']:.4f} SlW1_p={pc1_entry['sliced_max_w1_perm_p']:.4f} "
        f"MaxCorrPerm_p={pc1_entry['max_abs_corr_perm_p']:.4f}",
        flush=True,
    )

    # --- Positive Control 2: Real GeneralDimSignedSeries L-violation at d=30 ---
    d_pc2, L_claim, L_true, M_pc2 = 30, 0.5, 1.5, 400
    c_viol = np.zeros(d_pc2)
    c_viol[0] = L_true
    sm_viol = InstrumentedGeneralDim(
        lambda _x, cv=c_viol: cv, d=d_pc2, L=L_claim, N=4096, obs_steps=[4096], horizon=1.0, gamma_target=0.10
    )
    X_viol = np.empty((M_pc2, d_pc2))
    for i, g in enumerate(spawn_seeds(2026996, M_pc2)):
        X_viol[i] = sm_viol.draw(g)[0]
    Y_true = np.random.default_rng(2026997).standard_normal((M_pc2, d_pc2))
    Y_true[:, 0] += L_true
    pc2_ed_mmd = ed_and_mmd_perm_tests(X_viol, Y_true, n_perm=499, seed=2026998)
    pc2_sliced = sliced_cramer_wold_perm_test(X_viol, Y_true, n_proj=200, n_perm=499, seed=2026999)
    pc2_entry = {
        "tag": "PC2_d30_real_L_violation",
        "joint_dim_D": d_pc2,
        "M": M_pc2,
        "L_claimed": L_claim,
        "L_actual": L_true,
        "violations_gt_B_tol": int(sm_viol.inv_stats["violations_gt_B_tol"]),
        **pc2_ed_mmd,
        **pc2_sliced,
    }
    report["positive_controls"].append(pc2_entry)
    print(
        f"[PC2 d=30 L-viol] viol={pc2_entry['violations_gt_B_tol']} "
        f"ED_p={pc2_entry['ed_perm_p']:.4f} MMD_p={pc2_entry['mmd2_perm_p']:.4f} "
        f"SlKS_p={pc2_entry['sliced_max_ks_perm_p']:.4f} SlW1_p={pc2_entry['sliced_max_w1_perm_p']:.4f}",
        flush=True,
    )

    report["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    out_path = _THIS_DIR / "audit_highdim_joint_dist_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_path} in {report['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
