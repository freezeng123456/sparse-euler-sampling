"""High-Dimensional Moments & Correlations Audit for GeneralDimSignedSeries.

Pillar 1: Analytic high-dim Gaussian N(L*T*e_1, T*I_d) at d in {10, 30, 50}
          with M up to 4000, checking 1st/2nd/3rd/4th moments, all d(d-1)/2
          off-diagonal correlations (Fisher-z chi2 + Bonferroni max), and
          exact finite-sample Wishart covariance spectrum calibration.
Pillar 2: High-dim factory-active regime (d in {20, 30}, L=1.0, gamma=0.14)
          forcing tens of thousands of B > 1 Bernoulli factories while checking
          the full moment and correlation battery.
Pillar 3: High-dim strongly coupled non-smooth multi-date (K=3) drift at
          d in {10, 20} vs exact dense Euler-Maruyama (B1), testing strong
          non-zero cross-coordinate correlations, full d x d covariance matrix
          Frobenius permutation test, and cross-time correlations.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from audit_general_dim_distribution import (  # noqa: E402
    InstrumentedGeneralDim,
    chi2_sf_approx,
    dense_euler_batch,
    ks_1sample_normal,
)


def norm_sf_2sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def wishart_mc_calibration(
    d: int,
    M: int,
    T: float,
    obs_frob: float,
    obs_eig_max: float,
    obs_eig_min: float,
    n_mc: int = 400,
    seed: int = 99991,
) -> Dict[str, float]:
    """Exact finite-sample Wishart MC p-values for covariance Frobenius error & extreme eigenvalues."""
    rng = np.random.default_rng(seed)
    n_dof = M - 1
    eye = T * np.eye(d, dtype=np.float64)
    frob_ge = 0
    emax_ge = 0
    emin_le = 0
    frob_vals = np.empty(n_mc, dtype=np.float64)
    for k in range(n_mc):
        Z = rng.standard_normal((n_dof, d)) * math.sqrt(T)
        S = (Z.T @ Z) / n_dof
        f_err = float(np.linalg.norm(S - eye, ord="fro"))
        frob_vals[k] = f_err
        if f_err >= obs_frob:
            frob_ge += 1
        evals = np.linalg.eigvalsh(S)
        if float(evals[-1]) >= obs_eig_max:
            emax_ge += 1
        if float(evals[0]) <= obs_eig_min:
            emin_le += 1
    return {
        "wishart_frob_median": round(float(np.median(frob_vals)), 4),
        "wishart_frob_mc_p": round((frob_ge + 1.0) / (n_mc + 1.0), 4),
        "wishart_eigmax_mc_p": round((emax_ge + 1.0) / (n_mc + 1.0), 4),
        "wishart_eigmin_mc_p": round((emin_le + 1.0) / (n_mc + 1.0), 4),
    }


def analyze_analytic_gaussian_samples(
    samples: np.ndarray,
    L: float,
    T: float,
    seed_mc: int,
) -> Dict[str, object]:
    """Full 1st/2nd/3rd/4th moment, off-diagonal correlation, and covariance spectral audit."""
    M, d = samples.shape
    true_mean = np.zeros(d, dtype=np.float64)
    true_mean[0] = L * T

    # 1st moments
    s_mean = samples.mean(axis=0)
    mean_err = s_mean - true_mean
    coord_mean_z = mean_err / math.sqrt(T / M)
    chi2_mean = float(M * np.sum(mean_err * mean_err) / T)
    p_chi2_mean = chi2_sf_approx(chi2_mean, d)
    max_abs_mean_z = float(np.max(np.abs(coord_mean_z)))
    bonf_mean_p = min(1.0, d * norm_sf_2sided(max_abs_mean_z))

    # 2nd moments (diagonal variances)
    s_vars = samples.var(axis=0, ddof=1)
    se_var = math.sqrt(2.0 * T * T / (M - 1))
    var_z = (s_vars - T) / se_var
    mean_diag_var = float(s_vars.mean())
    var_z_all = float((mean_diag_var - T) / math.sqrt(2.0 * T * T / (d * (M - 1))))
    # Sum of (M-1)*s_i^2 / T ~ chi2(d*(M-1)); exact normal approx for huge df
    chi2_var_sum = float((M - 1) * np.sum(s_vars) / T)
    df_var = d * (M - 1)
    z_chi2_var_wh = (
        ((chi2_var_sum / df_var) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df_var)))
        / math.sqrt(2.0 / (9.0 * df_var))
    )
    p_chi2_var_sum = norm_sf_2sided(z_chi2_var_wh)

    # 3rd & 4th moments (skewness & excess kurtosis)
    centered = samples - s_mean[None, :]
    s_std = np.sqrt(np.mean(centered * centered, axis=0))
    z_norm = centered / np.maximum(s_std[None, :], 1e-12)
    skews = np.mean(z_norm ** 3, axis=0)
    exkurts = np.mean(z_norm ** 4, axis=0) - 3.0
    se_skew = math.sqrt(6.0 / M)
    se_kurt = math.sqrt(24.0 / M)
    mean_skew = float(skews.mean())
    skew_z_all = mean_skew / (se_skew / math.sqrt(d))
    mean_exkurt = float(exkurts.mean())
    exkurt_z_all = mean_exkurt / (se_kurt / math.sqrt(d))

    # Cross-coordinate correlations (all d(d-1)/2 pairs)
    cov_mat = np.cov(samples, rowvar=False, ddof=1)
    corr_mat = np.corrcoef(samples, rowvar=False)
    iu = np.triu_indices(d, k=1)
    off_r = corr_mat[iu]
    n_pairs = len(off_r)
    fisher_z = np.arctanh(np.clip(off_r, -0.999999, 0.999999))
    fisher_chi2_stat = float((M - 3) * np.sum(fisher_z * fisher_z))
    fisher_chi2_p = chi2_sf_approx(fisher_chi2_stat, n_pairs)
    pair_z = fisher_z * math.sqrt(M - 3)
    max_abs_pair_z = float(np.max(np.abs(pair_z)))
    bonf_corr_p = min(1.0, n_pairs * norm_sf_2sided(max_abs_pair_z))

    # Covariance spectral audit vs Wishart & Marchenko-Pastur
    frob_err = float(np.linalg.norm(cov_mat - T * np.eye(d), ord="fro"))
    evals = np.linalg.eigvalsh(cov_mat)
    eig_min, eig_max = float(evals[0]), float(evals[-1])
    mp_min = ((1.0 - math.sqrt(d / M)) ** 2) * T
    mp_max = ((1.0 + math.sqrt(d / M)) ** 2) * T
    wishart_cal = wishart_mc_calibration(
        d, M, T, frob_err, eig_max, eig_min, n_mc=400, seed=seed_mc
    )

    _, ks0_p = ks_1sample_normal(samples[:, 0], L * T, math.sqrt(T))

    return {
        "coord0_mean": round(float(s_mean[0]), 4),
        "coord0_true": L * T,
        "coord0_z": round(float(coord_mean_z[0]), 3),
        "chi2_mean_stat": round(chi2_mean, 3),
        "chi2_mean_p": round(p_chi2_mean, 4),
        "max_abs_coord_mean_z": round(max_abs_mean_z, 3),
        "bonf_mean_p": round(bonf_mean_p, 4),
        "mean_diag_var": round(mean_diag_var, 4),
        "var_z_all": round(var_z_all, 3),
        "min_var": round(float(s_vars.min()), 4),
        "max_var": round(float(s_vars.max()), 4),
        "max_abs_var_z": round(float(np.max(np.abs(var_z))), 3),
        "chi2_var_sum_p": round(p_chi2_var_sum, 4),
        "mean_skew": round(mean_skew, 4),
        "skew_z_all": round(skew_z_all, 3),
        "max_abs_skew": round(float(np.max(np.abs(skews))), 4),
        "mean_exkurt": round(mean_exkurt, 4),
        "exkurt_z_all": round(exkurt_z_all, 3),
        "max_abs_exkurt": round(float(np.max(np.abs(exkurts))), 4),
        "n_corr_pairs": n_pairs,
        "mean_offdiag_corr": round(float(off_r.mean()), 5),
        "std_offdiag_corr": round(float(off_r.std(ddof=1)), 5),
        "expected_std_corr": round(1.0 / math.sqrt(M - 1), 5),
        "max_abs_offdiag_corr": round(float(np.max(np.abs(off_r))), 4),
        "max_abs_pair_z": round(max_abs_pair_z, 3),
        "bonf_corr_p": round(bonf_corr_p, 4),
        "fisher_chi2_stat": round(fisher_chi2_stat, 2),
        "fisher_chi2_p": round(fisher_chi2_p, 4),
        "cov_frob_err": round(frob_err, 4),
        "eig_min": round(eig_min, 4),
        "eig_max": round(eig_max, 4),
        "mp_min": round(mp_min, 4),
        "mp_max": round(mp_max, 4),
        "ks_coord0_p": round(ks0_p, 4),
        **wishart_cal,
    }


def make_strongly_coupled_nonsmooth_drift(d: int, L: float):
    """Block-concentrated (0..3) + ring-coupled (4..d-1) non-smooth drift with ||b(x)|| == L."""
    L_blk = 0.85 * L
    L_rem = math.sqrt(max(0.0, L * L - L_blk * L_blk))

    def b_single(x: np.ndarray) -> np.ndarray:
        out = np.zeros(d, dtype=np.float64)
        u = np.array(
            [
                (1.0 if (x[1] + 0.5 * x[2]) >= 0.0 else -1.0) + 0.6 * math.tanh(x[3]),
                (1.0 if (x[0] + 0.5 * x[3]) >= 0.0 else -1.0) + 0.6 * math.tanh(x[2]),
                (1.0 if (x[0] + x[1]) >= 0.0 else -1.0) - 0.5 * (1.0 if x[3] >= 0.2 else -1.0),
                (1.0 if x[1] >= 0.3 else -1.0) + 0.6 * math.tanh(x[0] + x[2]),
            ],
            dtype=np.float64,
        )
        nu = float(np.linalg.norm(u))
        if nu > 0.0:
            out[:4] = (L_blk / nu) * u
        if d > 4:
            xr = x[4:]
            nxt = np.roll(xr, -1)
            prv = np.roll(xr, 1)
            v = np.where(nxt >= 0.1, 1.0, -1.0) + 0.5 * np.tanh(prv)
            nv = float(np.linalg.norm(v))
            if nv > 0.0:
                out[4:] = (L_rem / nv) * v
        return out

    def b_batch(X: np.ndarray) -> np.ndarray:
        M_b = X.shape[0]
        out = np.zeros((M_b, d), dtype=np.float64)
        u0 = np.where((X[:, 1] + 0.5 * X[:, 2]) >= 0.0, 1.0, -1.0) + 0.6 * np.tanh(X[:, 3])
        u1 = np.where((X[:, 0] + 0.5 * X[:, 3]) >= 0.0, 1.0, -1.0) + 0.6 * np.tanh(X[:, 2])
        u2 = np.where((X[:, 0] + X[:, 1]) >= 0.0, 1.0, -1.0) - 0.5 * np.where(
            X[:, 3] >= 0.2, 1.0, -1.0
        )
        u3 = np.where(X[:, 1] >= 0.3, 1.0, -1.0) + 0.6 * np.tanh(X[:, 0] + X[:, 2])
        U = np.column_stack([u0, u1, u2, u3])
        nu = np.linalg.norm(U, axis=1, keepdims=True)
        out[:, :4] = np.where(nu > 0.0, (L_blk / np.maximum(nu, 1e-30)) * U, 0.0)
        if d > 4:
            Xr = X[:, 4:]
            nxt = np.roll(Xr, -1, axis=1)
            prv = np.roll(Xr, 1, axis=1)
            V = np.where(nxt >= 0.1, 1.0, -1.0) + 0.5 * np.tanh(prv)
            nv = np.linalg.norm(V, axis=1, keepdims=True)
            out[:, 4:] = np.where(nv > 0.0, (L_rem / np.maximum(nv, 1e-30)) * V, 0.0)
        return out

    return b_single, b_batch


def cov_frob_perm_test(
    X: np.ndarray, Y: np.ndarray, n_perm: int = 299, seed: int = 77777
) -> Tuple[float, float]:
    """Two-sample permutation test on ||Cov(X) - Cov(Y)||_F."""
    rng = np.random.default_rng(seed)
    n, m = len(X), len(Y)
    obs = float(np.linalg.norm(np.cov(X, rowvar=False) - np.cov(Y, rowvar=False), ord="fro"))
    Z = np.vstack([X, Y])
    total = n + m
    ge = 0
    for _ in range(n_perm):
        p = rng.permutation(total)
        stat = float(
            np.linalg.norm(
                np.cov(Z[p[:n]], rowvar=False) - np.cov(Z[p[n:]], rowvar=False), ord="fro"
            )
        )
        if stat >= obs:
            ge += 1
    return obs, (ge + 1.0) / (n_perm + 1.0)


def run_pillar1_and_2() -> Dict[str, object]:
    """Pillar 1 (default gamma, d=10/30/50) & Pillar 2 (factory-active, d=20/30)."""
    configs = [
        # (tag, d, L, N, M, gamma_target)
        ("P1_d10_default", 10, 0.5, 1024, 4000, 0.10),
        ("P1_d30_default", 30, 0.5, 4096, 4000, 0.10),
        ("P1_d50_default", 50, 0.5, 8192, 2000, 0.10),
        ("P2_d20_factory", 20, 1.0, 8192, 1500, 0.14),
        ("P2_d30_factory", 30, 1.0, 8192, 1500, 0.14),
    ]
    T = 1.0
    out = []
    for idx, (tag, d, L, N, M, gamma_t) in enumerate(configs):
        c_vec = np.zeros(d, dtype=np.float64)
        c_vec[0] = L

        def b_const(_x, cv=c_vec):
            return cv

        t0 = time.perf_counter()
        sm = InstrumentedGeneralDim(
            b_const, d=d, L=L, N=N, obs_steps=[N], horizon=T, gamma_target=gamma_t
        )
        samples = np.empty((M, d), dtype=np.float64)
        tot_fact = 0
        tot_calls = 0
        for i in range(M):
            samples[i] = sm.draw(2026800000 + idx * 100000 + i)[0]
            tot_fact += int(sm.last["factories"])
            tot_calls += int(sm.last["calls"])
        elapsed = time.perf_counter() - t0

        metrics = analyze_analytic_gaussian_samples(
            samples, L=L, T=T, seed_mc=2026890000 + idx
        )
        row = {
            "tag": tag,
            "d": d,
            "L": L,
            "N": N,
            "M": M,
            "gamma_target": gamma_t,
            "total_blocks": sm.total_blocks,
            "elapsed_s": round(elapsed, 2),
            "mean_calls_per_path": round(tot_calls / M, 2),
            "total_factories": tot_fact,
            "max_ratio_all": round(float(sm.inv_stats["max_ratio_all"]), 5),
            "violations_gt_B_tol": int(sm.inv_stats["violations_gt_B_tol"]),
            "order_counts": dict(sm.inv_stats["count_by_order"]),
            **metrics,
        }
        out.append(row)
        print(
            f"[{tag}] d={d:2d} M={M:4d} fact={tot_fact:6d} ({elapsed:.1f}s) | "
            f"chi2_mean_p={row['chi2_mean_p']:.4f} var_z_all={row['var_z_all']:+.2f} "
            f"skew_z={row['skew_z_all']:+.2f} kurt_z={row['exkurt_z_all']:+.2f} | "
            f"fisher_p={row['fisher_chi2_p']:.4f} max_r={row['max_abs_offdiag_corr']:.4f} "
            f"bonf_r_p={row['bonf_corr_p']:.4f} | frob_p={row['wishart_frob_mc_p']:.4f} "
            f"eig=[{row['eig_min']:.3f},{row['eig_max']:.3f}] MP=[{row['mp_min']:.3f},{row['mp_max']:.3f}] "
            f"viol={row['violations_gt_B_tol']}",
            flush=True,
        )
    return {"analytic_highdim_moments_corr": out}


def run_pillar3_coupled_multidate() -> Dict[str, object]:
    """Pillar 3: Strongly coupled non-smooth multi-date (K=3) vs B1_dense_euler."""
    configs = [
        ("P3_d10_coupled", 10, 0.8, 1024, 2500, 0.14),
        ("P3_d20_coupled", 20, 0.8, 2048, 1500, 0.14),
    ]
    out = []
    for idx, (tag, d, L, N, M, gamma_t) in enumerate(configs):
        obs_steps = (N // 4, N // 2, N)
        b_single, b_batch = make_strongly_coupled_nonsmooth_drift(d, L)

        t0 = time.perf_counter()
        sm = InstrumentedGeneralDim(
            b_single, d=d, L=L, N=N, obs_steps=obs_steps, horizon=1.0, gamma_target=gamma_t
        )
        gd = np.empty((M, 3, d), dtype=np.float64)
        tot_fact = 0
        for i in range(M):
            gd[i] = sm.draw(2026910000 + idx * 100000 + i)
            tot_fact += int(sm.last["factories"])
        t_gd = time.perf_counter() - t0

        t1 = time.perf_counter()
        b1 = dense_euler_batch(
            b_batch, d=d, N=N, obs_steps=obs_steps, M=M, seed=2026950000 + idx * 100000
        )
        t_b1 = time.perf_counter() - t1

        # Terminal (t3 = T) comparisons
        X, Y = gd[:, 2, :], b1[:, 2, :]
        mx, my = X.mean(axis=0), Y.mean(axis=0)
        vx, vy = X.var(axis=0, ddof=1), Y.var(axis=0, ddof=1)
        mean_z = (mx - my) / np.sqrt((vx + vy) / M)
        # Pooled covariance Hotelling-type chi2
        S_pool = 0.5 * (np.cov(X, rowvar=False) + np.cov(Y, rowvar=False))
        diff = mx - my
        t2_stat = float(0.5 * M * (diff @ np.linalg.solve(S_pool, diff)))
        t2_p = chi2_sf_approx(t2_stat, d)

        # Diagonal variance comparison
        se_v = np.sqrt(2.0 * (vx * vx + vy * vy) / (M - 1))
        var_z = (vx - vy) / se_v
        pooled_var_diff_z = float(
            (vx.mean() - vy.mean()) / math.sqrt(float(np.sum(se_v * se_v)) / (d * d))
        )

        # Skewness & excess kurtosis comparison (terminal)
        zx = (X - mx) / np.sqrt(vx)
        zy = (Y - my) / np.sqrt(vy)
        skew_diff_z = (np.mean(zx ** 3, axis=0) - np.mean(zy ** 3, axis=0)) / math.sqrt(12.0 / M)
        kurt_diff_z = (np.mean(zx ** 4, axis=0) - np.mean(zy ** 4, axis=0)) / math.sqrt(48.0 / M)

        # Full d x d off-diagonal correlation matrix comparison via two-sample Fisher-z
        rx = np.corrcoef(X, rowvar=False)
        ry = np.corrcoef(Y, rowvar=False)
        iu = np.triu_indices(d, k=1)
        fx = np.arctanh(np.clip(rx[iu], -0.999999, 0.999999))
        fy = np.arctanh(np.clip(ry[iu], -0.999999, 0.999999))
        pair_diff_z = (fx - fy) / math.sqrt(2.0 / (M - 3))
        n_pairs = len(pair_diff_z)
        fisher_2s_chi2 = float(np.sum(pair_diff_z * pair_diff_z))
        fisher_2s_p = chi2_sf_approx(fisher_2s_chi2, n_pairs)
        max_abs_pair_z = float(np.max(np.abs(pair_diff_z)))
        bonf_pair_p = min(1.0, n_pairs * norm_sf_2sided(max_abs_pair_z))

        # Strongly coupled 4x4 block pairs (0..3)
        strong_pairs = {}
        max_strong_z = 0.0
        for a in range(4):
            for b in range(a + 1, 4):
                r_gd = float(rx[a, b])
                r_b1 = float(ry[a, b])
                z_ab = (math.atanh(r_gd) - math.atanh(r_b1)) / math.sqrt(2.0 / (M - 3))
                max_strong_z = max(max_strong_z, abs(z_ab))
                strong_pairs[f"r_{a}{b}"] = {
                    "gd": round(r_gd, 4),
                    "b1": round(r_b1, 4),
                    "z": round(z_ab, 3),
                }

        # Covariance Frobenius permutation test
        frob_obs, frob_perm_p = cov_frob_perm_test(
            X, Y, n_perm=299, seed=2026980000 + idx
        )

        # Cross-time correlations: Corr(X_{t1,i}, X_{t3,i}) for all d coords
        lag_z_list = []
        lag_gd_list = []
        lag_b1_list = []
        for c in range(d):
            rc_gd = float(np.corrcoef(gd[:, 0, c], gd[:, 2, c])[0, 1])
            rc_b1 = float(np.corrcoef(b1[:, 0, c], b1[:, 2, c])[0, 1])
            zc = (math.atanh(rc_gd) - math.atanh(rc_b1)) / math.sqrt(2.0 / (M - 3))
            lag_gd_list.append(rc_gd)
            lag_b1_list.append(rc_b1)
            lag_z_list.append(zc)
        # Cross-time cross-coord (t1,0) vs (t3,1) and (t1,1) vs (t3,0)
        ct01_gd = float(np.corrcoef(gd[:, 0, 0], gd[:, 2, 1])[0, 1])
        ct01_b1 = float(np.corrcoef(b1[:, 0, 0], b1[:, 2, 1])[0, 1])
        ct01_z = (math.atanh(ct01_gd) - math.atanh(ct01_b1)) / math.sqrt(2.0 / (M - 3))
        ct10_gd = float(np.corrcoef(gd[:, 0, 1], gd[:, 2, 0])[0, 1])
        ct10_b1 = float(np.corrcoef(b1[:, 0, 1], b1[:, 2, 0])[0, 1])
        ct10_z = (math.atanh(ct10_gd) - math.atanh(ct10_b1)) / math.sqrt(2.0 / (M - 3))

        row = {
            "tag": tag,
            "d": d,
            "L": L,
            "N": N,
            "M": M,
            "gamma_target": gamma_t,
            "elapsed_gd_s": round(t_gd, 2),
            "elapsed_b1_s": round(t_b1, 2),
            "total_factories": tot_fact,
            "max_ratio_all": round(float(sm.inv_stats["max_ratio_all"]), 5),
            "violations_gt_B_tol": int(sm.inv_stats["violations_gt_B_tol"]),
            "max_abs_mean_z": round(float(np.max(np.abs(mean_z))), 3),
            "hotelling_t2_p": round(t2_p, 4),
            "max_abs_var_z": round(float(np.max(np.abs(var_z))), 3),
            "pooled_var_diff_z": round(pooled_var_diff_z, 3),
            "max_abs_skew_diff_z": round(float(np.max(np.abs(skew_diff_z))), 3),
            "max_abs_kurt_diff_z": round(float(np.max(np.abs(kurt_diff_z))), 3),
            "n_corr_pairs": n_pairs,
            "fisher_2samp_chi2_p": round(fisher_2s_p, 4),
            "max_abs_pair_z": round(max_abs_pair_z, 3),
            "bonf_pair_p": round(bonf_pair_p, 4),
            "max_strong_block_z": round(max_strong_z, 3),
            "strong_block_pairs": strong_pairs,
            "cov_frob_diff": round(frob_obs, 4),
            "cov_frob_perm_p": round(frob_perm_p, 4),
            "mean_lag_t1t3_corr_gd": round(float(np.mean(lag_gd_list)), 4),
            "mean_lag_t1t3_corr_b1": round(float(np.mean(lag_b1_list)), 4),
            "max_abs_lag_t1t3_z": round(float(np.max(np.abs(lag_z_list))), 3),
            "cross_time_01": {"gd": round(ct01_gd, 4), "b1": round(ct01_b1, 4), "z": round(ct01_z, 3)},
            "cross_time_10": {"gd": round(ct10_gd, 4), "b1": round(ct10_b1, 4), "z": round(ct10_z, 3)},
        }
        out.append(row)
        print(
            f"[{tag}] d={d:2d} M={M:4d} fact={tot_fact:6d} (GD {t_gd:.1f}s / B1 {t_b1:.1f}s) | "
            f"T2_p={row['hotelling_t2_p']:.4f} var_z={row['pooled_var_diff_z']:+.2f} | "
            f"fisher2s_p={row['fisher_2samp_chi2_p']:.4f} bonf_r_p={row['bonf_pair_p']:.4f} "
            f"frob_perm_p={row['cov_frob_perm_p']:.4f} | max_strong_z={row['max_strong_block_z']:.2f} "
            f"max_lag_z={row['max_abs_lag_t1t3_z']:.2f} viol={row['violations_gt_B_tol']}",
            flush=True,
        )
    return {"coupled_highdim_multidate_vs_B1": out}


def main() -> None:
    t0 = time.perf_counter()
    report: Dict[str, object] = {}
    print("=== PILLAR 1 & 2: High-Dim Analytic Gaussian Moments, Correlations & Wishart Spectrum ===", flush=True)
    report.update(run_pillar1_and_2())
    print("\n=== PILLAR 3: High-Dim Strongly Coupled Non-Smooth Multi-Date vs B1 ===", flush=True)
    report.update(run_pillar3_coupled_multidate())
    report["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path = _THIS_DIR / "audit_highdim_moments_corr_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_path} in {report['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
