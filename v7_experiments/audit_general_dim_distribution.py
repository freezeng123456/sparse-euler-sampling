"""Rigorous Distribution Fidelity & Invariant Audit for GeneralDimSignedSeries.

Tests whether GeneralDimSignedSeries (adaptive_sparse_euler.py lines 678-884)
strictly preserves the exact discrete Euler-Maruyama target distribution across
dimensions d in {1, 2, 3, 5, 10, 30}, smooth/non-smooth/asymmetric drifts,
multi-date joint laws, and stressed B > 1 / high-order regimes.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
import sys
from typing import Callable, Dict, List, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from adaptive_sparse_euler import GeneralDimSignedSeries, _Stream  # noqa: E402


def dense_euler_batch(
    b_vec: Callable[[np.ndarray], np.ndarray],
    d: int,
    N: int,
    obs_steps: Tuple[int, ...],
    M: int,
    seed: int,
    horizon: float = 1.0,
) -> np.ndarray:
    """Vectorized exact discrete Euler-Maruyama reference (B1)."""
    rng = np.random.default_rng(seed)
    dt = horizon / N
    sdt = math.sqrt(dt)
    x = np.zeros((M, d), dtype=np.float64)
    out = np.empty((M, len(obs_steps), d), dtype=np.float64)
    obs_map = {s: idx for idx, s in enumerate(obs_steps)}
    for step in range(1, N + 1):
        bval = b_vec(x)
        x = x + dt * bval + sdt * rng.standard_normal((M, d))
        if step in obs_map:
            out[:, obs_map[step], :] = x
    return out


class InstrumentedGeneralDim(GeneralDimSignedSeries):
    """Subclass that records |R|/B ratios and violations without altering behavior."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.inv_stats: Dict[str, object] = {
            "total_eval_R": 0,
            "violations_gt_B": 0,
            "violations_gt_B_tol": 0,
            "max_ratio_all": 0.0,
            "max_ratio_by_order": {"1": 0.0, "2": 0.0, "3+": 0.0},
            "count_by_order": {"1": 0, "2": 0, "3+": 0},
            "max_B_seen": 0.0,
            "b_gt_1_count": 0,
            "b_le_1_count": 0,
        }
        self._cur_B = 1.0

    def _eval_R(self, z, x, k, root, beta, u, c1, C, rng) -> float:
        order, ck = self._draw_order(u, c1, C, rng)
        self.last["orders"] += 1
        bucket = "1" if order == 1 else ("2" if order == 2 else "3+")
        self.inv_stats["count_by_order"][bucket] += 1
        self.inv_stats["total_eval_R"] += 1
        if order > k:
            self.last["illegal"] += 1
            return 0.0
        d = self.d
        a = self.a
        lam = self.lam
        if order == 1:
            U = 1.0 - rng.uniform()
            p, q = U.as_integer_ratio()
            m1 = (k * p * p + q * q - 1) // (q * q)
            q1 = m1 / k
            q0 = 1.0 - q1
            p_m = (math.sqrt(m1) - math.sqrt(m1 - 1)) / math.sqrt(k)
            w1 = 1.0 / p_m
            r_vec = np.array([math.sqrt(q0), math.sqrt(q1)])
            G = rng.normal(2 * d).reshape(2, d) * math.sqrt(lam)
            eta = G - np.outer(r_vec, r_vec @ G)
            eta2 = float(np.sum(eta * eta))
            v = np.outer(r_vec, z) + eta
            W1 = x + root * math.sqrt(q0) * v[0]
            self.last["calls"] += 1
            bval = np.asarray(self.b(W1), dtype=np.float64)
            h_m = beta / math.sqrt(k * m1)
            theta = (h_m / self.L) * bval
            f1 = math.expm1(float(np.dot(theta, v[1])) - 0.5 * float(np.dot(theta, theta)))
            ell = (lam ** (0.5 * d)) * math.exp(-0.5 * a * eta2)
            R = (C / ck) * (w1 * ell * f1)
        else:
            draws = rng.normal(order + 2)
            chi = draws * draws
            s_raw = np.empty(order + 1, dtype=np.float64)
            s_raw[0] = chi[0] + chi[1]
            s_raw[1:] = chi[2:]
            s = s_raw / float(s_raw.sum())
            from adaptive_sparse_euler import _gaps_exact_int

            gaps = _gaps_exact_int(k, draws)
            rem = k - int(gaps.sum())
            if rem < 0:
                self.last["illegal"] += 1
                return 0.0
            q_vec = np.empty(order + 1, dtype=np.float64)
            q_vec[0] = rem / k
            q_vec[1:] = gaps / k
            r_vec = np.sqrt(q_vec)
            G = rng.normal((order + 1) * d).reshape(order + 1, d) * math.sqrt(lam)
            eta = G - np.outer(r_vec, r_vec @ G)
            eta2 = float(np.sum(eta * eta))
            v = np.outer(r_vec, z) + eta
            pos = x + np.cumsum((root * r_vec[:-1, None]) * v[:-1], axis=0)
            prod_f = 1.0
            for i in range(order):
                self.last["calls"] += 1
                bval = np.asarray(self.b(pos[i]), dtype=np.float64)
                h_m = beta / math.sqrt(k * float(gaps[i]))
                theta = (h_m / self.L) * bval
                fi = math.expm1(
                    float(np.dot(theta, v[i + 1])) - 0.5 * float(np.dot(theta, theta))
                )
                prod_f *= fi
            w_k = (math.pi ** (0.5 * order) / math.gamma(1.0 + 0.5 * order)) * float(
                np.prod(k * np.sqrt(s[1:]))
            )
            ell = (lam ** (0.5 * order * d)) * math.exp(-0.5 * a * eta2)
            R = (C / ck) * (w_k * ell * prod_f)

        B = C * math.exp(0.5 * self.a * float(np.dot(z, z)))
        ratio = abs(R) / B if B > 0 else 0.0
        if ratio > self.inv_stats["max_ratio_all"]:
            self.inv_stats["max_ratio_all"] = ratio
        if ratio > self.inv_stats["max_ratio_by_order"][bucket]:
            self.inv_stats["max_ratio_by_order"][bucket] = ratio
        if ratio > 1.0:
            self.inv_stats["violations_gt_B"] += 1
        if ratio > 1.0 + 1e-12:
            self.inv_stats["violations_gt_B_tol"] += 1
        if B > self.inv_stats["max_B_seen"]:
            self.inv_stats["max_B_seen"] = B
        if B > 1.0:
            self.inv_stats["b_gt_1_count"] += 1
        else:
            self.inv_stats["b_le_1_count"] += 1
        return R


def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def ks_1sample_normal(samples: np.ndarray, mu: float, sigma: float) -> Tuple[float, float]:
    """One-sample KS statistic and asymptotic Kolmogorov p-value."""
    n = len(samples)
    xs = np.sort(samples)
    cdf_vals = np.array([norm_cdf((float(v) - mu) / sigma) for v in xs])
    i = np.arange(1, n + 1, dtype=np.float64)
    d_plus = float(np.max(i / n - cdf_vals))
    d_minus = float(np.max(cdf_vals - (i - 1.0) / n))
    D = max(d_plus, d_minus)
    en = math.sqrt(n)
    lam = (en + 0.12 + 0.11 / en) * D
    # Asymptotic Kolmogorov survival function
    s = 0.0
    for k in range(1, 100):
        term = 2.0 * ((-1.0) ** (k - 1)) * math.exp(-2.0 * k * k * lam * lam)
        s += term
        if abs(term) < 1e-12:
            break
    p = max(0.0, min(1.0, s))
    return D, p


def ks_2sample(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Two-sample KS statistic and asymptotic p-value."""
    nx, ny = len(x), len(y)
    xs = np.sort(x)
    ys = np.sort(y)
    all_v = np.concatenate([xs, ys])
    cdf_x = np.searchsorted(xs, all_v, side="right") / nx
    cdf_y = np.searchsorted(ys, all_v, side="right") / ny
    D = float(np.max(np.abs(cdf_x - cdf_y)))
    en = math.sqrt(nx * ny / (nx + ny))
    lam = (en + 0.12 + 0.11 / en) * D
    s = 0.0
    for k in range(1, 100):
        term = 2.0 * ((-1.0) ** (k - 1)) * math.exp(-2.0 * k * k * lam * lam)
        s += term
        if abs(term) < 1e-12:
            break
    return D, max(0.0, min(1.0, s))


def chi2_sf_approx(stat: float, df: int) -> float:
    """Exact regularized upper incomplete gamma Q(df/2, stat/2) via series/CF or Wilson-Hilferty."""
    # Exact for integer df using simple recurrence on chi2 survival
    if stat <= 0.0:
        return 1.0
    a = 0.5 * df
    x = 0.5 * stat
    if x < a + 1.0:
        # Series for P(a, x)
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(500):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        p_lower = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p_lower))
    # Lentz continued fraction for Q(a, x)
    b = x + 1.0 - a
    c = 1.0 / 1e-30
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    q_upper = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    return max(0.0, min(1.0, q_upper))


def energy_distance_perm_test(
    X: np.ndarray, Y: np.ndarray, n_perm: int = 399, seed: int = 12345
) -> Tuple[float, float]:
    """Two-sample Energy Distance permutation test on flattened vectors (subsample if huge)."""
    rng = np.random.default_rng(seed)
    n, m = len(X), len(Y)
    Z = np.vstack([X, Y])
    # Pairwise Euclidean distance matrix
    sq = np.sum(Z * Z, axis=1)
    D2 = np.maximum(0.0, sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T))
    D = np.sqrt(D2)

    def _stat(idx_x: np.ndarray, idx_y: np.ndarray) -> float:
        dxy = D[np.ix_(idx_x, idx_y)].mean()
        dxx = D[np.ix_(idx_x, idx_x)].sum() / (len(idx_x) * (len(idx_x) - 1))
        dyy = D[np.ix_(idx_y, idx_y)].sum() / (len(idx_y) * (len(idx_y) - 1))
        return float(2.0 * dxy - dxx - dyy)

    obs = _stat(np.arange(n), np.arange(n, n + m))
    ge = 0
    total = n + m
    for _ in range(n_perm):
        perm = rng.permutation(total)
        if _stat(perm[:n], perm[n:]) >= obs:
            ge += 1
    p = (ge + 1.0) / (n_perm + 1.0)
    return obs, p


def run_axis1_fixed_z_unbiasedness() -> Dict[str, object]:
    """Axis 1: Direct E[R|z] vs exact closed-form r_true(z) & |R|/B bound check."""
    results = []
    configs = [
        # (d, k_sub, L, z_scale, n_draws)
        (1, 8, 0.5, 0.0, 30000),
        (1, 8, 0.5, 1.5, 30000),
        (1, 8, 0.5, 4.0, 30000),
        (3, 8, 0.5, 0.0, 30000),
        (3, 8, 0.5, 1.5, 30000),
        (3, 8, 0.5, 4.0, 30000),
        (3, 4, 1.0, 2.0, 30000),
        (10, 16, 0.5, 0.0, 20000),
        (10, 16, 0.5, 2.0, 20000),
        (10, 16, 0.5, 5.0, 20000),
    ]
    for idx, (d, k_sub, L, z_scale, n_draws) in enumerate(configs):
        c_vec = np.zeros(d, dtype=np.float64)
        c_vec[0] = L

        def b_const(_x, cv=c_vec):
            return cv

        # Build 1-block sampler with dt = horizon = 0.04 so beta = L * 0.2
        horizon = 0.04
        sm = InstrumentedGeneralDim(
            b_const, d=d, L=L, N=k_sub, obs_steps=[k_sub], horizon=horizon, gamma_target=10.0
        )
        root, beta, u, c1, C2, C, Z = sm._block_consts(k_sub)
        z = np.zeros(d, dtype=np.float64)
        z[0] = z_scale
        x0 = np.zeros(d, dtype=np.float64)
        z2 = float(np.dot(z, z))
        B = C * math.exp(0.5 * sm.a * z2)
        r_true = math.expm1(beta * z[0] - 0.5 * beta * beta)
        log_D = -beta * (math.sqrt(z2) + 0.5 * math.pi * math.sqrt(d)) - 0.5 * beta * beta
        D_lower = math.exp(log_D)
        F_true = 1.0 + r_true

        sm.last = {
            "calls": 0,
            "orders": 0,
            "illegal": 0,
            "normals": 0,
            "uniforms": 0,
            "bytes_count": 0,
        }
        rng = _Stream(2026121600 + idx * 1000, sm.last)
        vals = np.empty(n_draws, dtype=np.float64)
        for i in range(n_draws):
            vals[i] = sm._eval_R(z, x0, k_sub, root, beta, u, c1, C, rng)

        mean_R = float(vals.mean())
        se_R = float(vals.std(ddof=1) / math.sqrt(n_draws))
        z_score = (mean_R - r_true) / se_R if se_R > 0 else 0.0
        results.append(
            {
                "d": d,
                "k_sub": k_sub,
                "L": L,
                "z0": z_scale,
                "beta": beta,
                "B": B,
                "r_true": r_true,
                "mean_R": mean_R,
                "se_R": se_R,
                "z_score": z_score,
                "F_true": F_true,
                "D_lower": D_lower,
                "D_valid_lower_bound": bool(D_lower <= F_true),
                "max_abs_R_over_B": float(np.max(np.abs(vals)) / B),
                "violations_gt_B": int(np.sum(np.abs(vals) > B)),
                "violations_gt_B_tol": int(np.sum(np.abs(vals) > B * (1.0 + 1e-12))),
                "order_counts": dict(sm.inv_stats["count_by_order"]),
                "max_ratio_by_order": dict(sm.inv_stats["max_ratio_by_order"]),
            }
        )
    return {"fixed_z_tests": results}


def run_axis2_analytic_const_drift() -> Dict[str, object]:
    """Axis 2: High-power exactness vs analytic Gaussian N(L*T*e_1, T*I_d)."""
    results = []
    # (d, L, N, M, gamma_target)
    configs = [
        (1, 0.5, 256, 4000, 0.10),
        (2, 0.5, 256, 4000, 0.10),
        (3, 0.5, 256, 4000, 0.10),
        (3, 1.5, 1024, 3000, 0.10),
        (10, 0.5, 1024, 2000, 0.10),
        (30, 0.5, 4096, 800, 0.10),
    ]
    T = 1.0
    for idx, (d, L, N, M, gamma_t) in enumerate(configs):
        c_vec = np.zeros(d, dtype=np.float64)
        c_vec[0] = L

        def b_const(_x, cv=c_vec):
            return cv

        t0 = time.perf_counter()
        sm = InstrumentedGeneralDim(
            b_const, d=d, L=L, N=N, obs_steps=[N], horizon=T, gamma_target=gamma_t
        )
        samples = np.empty((M, d), dtype=np.float64)
        tot_factories = 0
        tot_calls = 0
        for i in range(M):
            samples[i] = sm.draw(2026200000 + idx * 100000 + i)[0]
            tot_factories += int(sm.last["factories"])
            tot_calls += int(sm.last["calls"])
        elapsed = time.perf_counter() - t0

        true_mean = np.zeros(d, dtype=np.float64)
        true_mean[0] = L * T
        sample_mean = samples.mean(axis=0)
        mean_err = sample_mean - true_mean
        z_coord0 = float(mean_err[0] / math.sqrt(T / M))
        chi2_mean = float(M * np.sum(mean_err * mean_err) / T)
        p_chi2_mean = chi2_sf_approx(chi2_mean, d)

        sample_vars = samples.var(axis=0, ddof=1)
        var_z_coord0 = float((sample_vars[0] - T) / math.sqrt(2.0 * T * T / (M - 1)))
        mean_diag_var = float(sample_vars.mean())
        # Standard error of average of d independent sample variances
        var_z_all = float((mean_diag_var - T) / math.sqrt(2.0 * T * T / (d * (M - 1))))

        ks_D, ks_p = ks_1sample_normal(samples[:, 0], L * T, math.sqrt(T))
        norm2 = np.sum((samples - true_mean[None, :]) ** 2, axis=1)
        # E[||X - mu||^2] = d*T, Var = 2*d*T^2
        z_norm2 = float((norm2.mean() - d * T) / math.sqrt(2.0 * d * T * T / M))

        results.append(
            {
                "d": d,
                "L": L,
                "N": N,
                "M": M,
                "total_blocks": sm.total_blocks,
                "elapsed_s": round(elapsed, 3),
                "mean_calls_per_path": round(tot_calls / M, 2),
                "total_factories": tot_factories,
                "coord0_mean": float(sample_mean[0]),
                "coord0_true": L * T,
                "coord0_z": round(z_coord0, 3),
                "chi2_mean_stat": round(chi2_mean, 3),
                "chi2_mean_p": round(p_chi2_mean, 4),
                "var_coord0": round(float(sample_vars[0]), 4),
                "var_z_coord0": round(var_z_coord0, 3),
                "mean_diag_var": round(mean_diag_var, 4),
                "var_z_all": round(var_z_all, 3),
                "z_centered_norm2": round(z_norm2, 3),
                "ks_coord0_D": round(ks_D, 4),
                "ks_coord0_p": round(ks_p, 4),
                "max_ratio_all": sm.inv_stats["max_ratio_all"],
                "violations_gt_B_tol": sm.inv_stats["violations_gt_B_tol"],
                "order_counts": dict(sm.inv_stats["count_by_order"]),
            }
        )
    return {"analytic_const_drift": results}


def make_nonsmooth_asymmetric_drift(d: int, L: float):
    """Non-smooth, non-gradient, asymmetric b in L^infty with ||b(x)|| <= L."""
    # Single-point version for GeneralDimSignedSeries
    def b_single(x: np.ndarray) -> np.ndarray:
        shifted = np.roll(x, -1)
        raw = np.where(shifted >= 0.3, 1.0, -0.6) + 0.5 * np.tanh(x + 0.25)
        norm = float(np.linalg.norm(raw))
        if norm > 1e-12:
            return (L / max(norm, L)) * raw * (L / norm if norm > L else 1.0)
        return np.zeros(d, dtype=np.float64)

    # Clean exact normalized version
    def b_single_clean(x: np.ndarray) -> np.ndarray:
        shifted = np.roll(x, -1)
        raw = np.where(shifted >= 0.3, 1.0, -0.6) + 0.5 * np.tanh(x + 0.25)
        nrm = float(np.linalg.norm(raw))
        return (L * raw / nrm) if nrm > 0.0 else np.zeros(d, dtype=np.float64)

    def b_batch_clean(X: np.ndarray) -> np.ndarray:
        shifted = np.roll(X, -1, axis=1)
        raw = np.where(shifted >= 0.3, 1.0, -0.6) + 0.5 * np.tanh(X + 0.25)
        nrm = np.linalg.norm(raw, axis=1, keepdims=True)
        return np.where(nrm > 0.0, L * raw / np.maximum(nrm, 1e-30), 0.0)

    return b_single_clean, b_batch_clean


def run_axis3_nonsmooth_multidate() -> Dict[str, object]:
    """Axis 3: Non-smooth asymmetric multi-date (K=3) joint law vs B1_dense_euler."""
    results = []
    # (d, L, N, M, gamma_target)
    configs = [
        (1, 0.8, 256, 3000, 0.15),
        (3, 0.8, 256, 3000, 0.15),
        (10, 0.6, 1024, 1200, 0.15),
    ]
    for idx, (d, L, N, M, gamma_t) in enumerate(configs):
        obs_steps = (N // 4, N // 2, N)
        b_single, b_batch = make_nonsmooth_asymmetric_drift(d, L)

        t0 = time.perf_counter()
        sm = InstrumentedGeneralDim(
            b_single, d=d, L=L, N=N, obs_steps=obs_steps, horizon=1.0, gamma_target=gamma_t
        )
        gd_paths = np.empty((M, len(obs_steps), d), dtype=np.float64)
        tot_factories = 0
        for i in range(M):
            gd_paths[i] = sm.draw(2026300000 + idx * 100000 + i)
            tot_factories += int(sm.last["factories"])
        t_gd = time.perf_counter() - t0

        t1 = time.perf_counter()
        b1_paths = dense_euler_batch(
            b_batch, d=d, N=N, obs_steps=obs_steps, M=M, seed=2026400000 + idx * 100000
        )
        t_b1 = time.perf_counter() - t1

        # Compare means & variances across all (K, d)
        gd_flat = gd_paths.reshape(M, -1)
        b1_flat = b1_paths.reshape(M, -1)
        m_gd = gd_flat.mean(axis=0)
        m_b1 = b1_flat.mean(axis=0)
        v_gd = gd_flat.var(axis=0, ddof=1)
        v_b1 = b1_flat.var(axis=0, ddof=1)
        se_diff = np.sqrt((v_gd + v_b1) / M)
        mean_z = (m_gd - m_b1) / np.maximum(se_diff, 1e-12)
        max_abs_mean_z = float(np.max(np.abs(mean_z)))

        # Cross-time covariance Cov(X_{t1,0}, X_{t3,0})
        x1_gd, x3_gd = gd_paths[:, 0, 0], gd_paths[:, 2, 0]
        x1_b1, x3_b1 = b1_paths[:, 0, 0], b1_paths[:, 2, 0]
        p_gd = (x1_gd - x1_gd.mean()) * (x3_gd - x3_gd.mean())
        p_b1 = (x1_b1 - x1_b1.mean()) * (x3_b1 - x3_b1.mean())
        cov_t1t3_gd = float(p_gd.mean())
        cov_t1t3_b1 = float(p_b1.mean())
        se_cov = math.sqrt((float(p_gd.var(ddof=1)) + float(p_b1.var(ddof=1))) / M)
        z_cov_t1t3 = (cov_t1t3_gd - cov_t1t3_b1) / se_cov if se_cov > 0 else 0.0

        # Cross-coordinate covariance Cov(X_{t3,0}, X_{t3,1}) when d >= 2
        if d >= 2:
            c0_gd, c1_gd = gd_paths[:, 2, 0], gd_paths[:, 2, 1]
            c0_b1, c1_b1 = b1_paths[:, 2, 0], b1_paths[:, 2, 1]
            q_gd = (c0_gd - c0_gd.mean()) * (c1_gd - c1_gd.mean())
            q_b1 = (c0_b1 - c0_b1.mean()) * (c1_b1 - c1_b1.mean())
            cov_c0c1_gd = float(q_gd.mean())
            cov_c0c1_b1 = float(q_b1.mean())
            se_cc = math.sqrt((float(q_gd.var(ddof=1)) + float(q_b1.var(ddof=1))) / M)
            z_cov_c0c1 = (cov_c0c1_gd - cov_c0c1_b1) / se_cc if se_cc > 0 else 0.0
        else:
            cov_c0c1_gd = cov_c0c1_b1 = z_cov_c0c1 = None

        # 2-sample KS on terminal coord 0 and terminal norm^2
        ks0_D, ks0_p = ks_2sample(gd_paths[:, 2, 0], b1_paths[:, 2, 0])
        n2_gd = np.sum(gd_paths[:, 2, :] ** 2, axis=1)
        n2_b1 = np.sum(b1_paths[:, 2, :] ** 2, axis=1)
        ksn_D, ksn_p = ks_2sample(n2_gd, n2_b1)

        # Energy distance permutation test on full flattened joint vector (subsample 800/arm for O(n^2) speed)
        n_ed = min(M, 800)
        ed_stat, ed_p = energy_distance_perm_test(
            gd_flat[:n_ed], b1_flat[:n_ed], n_perm=399, seed=2026500000 + idx
        )

        results.append(
            {
                "d": d,
                "L": L,
                "N": N,
                "K": len(obs_steps),
                "M": M,
                "elapsed_gd_s": round(t_gd, 3),
                "elapsed_b1_s": round(t_b1, 3),
                "total_factories": tot_factories,
                "max_abs_mean_z_across_Kd": round(max_abs_mean_z, 3),
                "terminal_coord0_mean_gd": round(float(gd_paths[:, 2, 0].mean()), 4),
                "terminal_coord0_mean_b1": round(float(b1_paths[:, 2, 0].mean()), 4),
                "cov_t1_t3_coord0_gd": round(cov_t1t3_gd, 4),
                "cov_t1_t3_coord0_b1": round(cov_t1t3_b1, 4),
                "z_cov_t1_t3": round(z_cov_t1t3, 3),
                "cov_c0_c1_gd": None if cov_c0c1_gd is None else round(cov_c0c1_gd, 4),
                "cov_c0_c1_b1": None if cov_c0c1_b1 is None else round(cov_c0c1_b1, 4),
                "z_cov_c0_c1": None if z_cov_c0c1 is None else round(z_cov_c0c1, 3),
                "ks_term_coord0_p": round(ks0_p, 4),
                "ks_term_norm2_p": round(ksn_p, 4),
                "energy_dist_n_per_arm": n_ed,
                "energy_dist_stat": round(ed_stat, 6),
                "energy_dist_perm_p": round(ed_p, 4),
                "max_ratio_all": sm.inv_stats["max_ratio_all"],
                "violations_gt_B_tol": sm.inv_stats["violations_gt_B_tol"],
                "order_counts": dict(sm.inv_stats["count_by_order"]),
            }
        )
    return {"nonsmooth_multidate_vs_B1": results}


def run_axis4_factory_highorder_stress() -> Dict[str, object]:
    """Axis 4: High-order (order >= 2) & B > 1 Bernoulli factory stress test."""
    results = []
    # gamma_target = 0.16 forces heavy B > 1 factories and order >= 2 draws while finishing fast
    configs = [
        (3, 1.0, 2048, 1200, 0.16, "const"),
        (5, 1.0, 2048, 800, 0.16, "const"),
        (3, 1.0, 2048, 1200, 0.16, "nonsmooth"),
    ]
    for idx, (d, L, N, M, gamma_t, kind) in enumerate(configs):
        if kind == "const":
            c_vec = np.zeros(d, dtype=np.float64)
            c_vec[0] = L

            def b_fn(_x, cv=c_vec):
                return cv

            b_batch = None
        else:
            b_fn, b_batch = make_nonsmooth_asymmetric_drift(d, L)

        t0 = time.perf_counter()
        sm = InstrumentedGeneralDim(
            b_fn, d=d, L=L, N=N, obs_steps=[N], horizon=1.0, gamma_target=gamma_t
        )
        samples = np.empty((M, d), dtype=np.float64)
        tot_factories = 0
        tot_orders = 0
        for i in range(M):
            samples[i] = sm.draw(2026600000 + idx * 100000 + i)[0]
            tot_factories += int(sm.last["factories"])
            tot_orders += int(sm.last["orders"])
        elapsed = time.perf_counter() - t0

        entry: Dict[str, object] = {
            "d": d,
            "L": L,
            "N": N,
            "M": M,
            "gamma_target": gamma_t,
            "kind": kind,
            "total_blocks": sm.total_blocks,
            "elapsed_s": round(elapsed, 3),
            "total_factories": tot_factories,
            "total_orders": tot_orders,
            "order_counts": dict(sm.inv_stats["count_by_order"]),
            "max_ratio_all": sm.inv_stats["max_ratio_all"],
            "max_ratio_by_order": dict(sm.inv_stats["max_ratio_by_order"]),
            "violations_gt_B_tol": sm.inv_stats["violations_gt_B_tol"],
            "b_gt_1_count": sm.inv_stats["b_gt_1_count"],
            "b_le_1_count": sm.inv_stats["b_le_1_count"],
        }

        if kind == "const":
            true_mean = np.zeros(d, dtype=np.float64)
            true_mean[0] = L
            err = samples.mean(axis=0) - true_mean
            chi2_stat = float(M * np.sum(err * err))
            ks_D, ks_p = ks_1sample_normal(samples[:, 0], L, 1.0)
            entry["coord0_mean"] = round(float(samples[:, 0].mean()), 4)
            entry["coord0_true"] = L
            entry["coord0_z"] = round(float(err[0] * math.sqrt(M)), 3)
            entry["chi2_mean_p"] = round(chi2_sf_approx(chi2_stat, d), 4)
            entry["ks_coord0_p"] = round(ks_p, 4)
        else:
            b1 = dense_euler_batch(
                b_batch, d=d, N=N, obs_steps=(N,), M=M, seed=2026700000 + idx * 100000
            )[:, 0, :]
            m_gd, m_b1 = samples.mean(axis=0), b1.mean(axis=0)
            v_gd, v_b1 = samples.var(axis=0, ddof=1), b1.var(axis=0, ddof=1)
            mz = (m_gd - m_b1) / np.sqrt((v_gd + v_b1) / M)
            ks_D, ks_p = ks_2sample(samples[:, 0], b1[:, 0])
            ed_stat, ed_p = energy_distance_perm_test(
                samples[:800], b1[:800], n_perm=399, seed=2026800000 + idx
            )
            entry["max_abs_mean_z"] = round(float(np.max(np.abs(mz))), 3)
            entry["ks_coord0_p"] = round(ks_p, 4)
            entry["energy_dist_perm_p"] = round(ed_p, 4)
        results.append(entry)
    return {"factory_highorder_stress": results}


def run_axis5_missing_L_guard_probe() -> Dict[str, object]:
    """Axis 5: Verify missing ||b(x)|| <= L check causes silent bias / |R|>B clipping."""
    d = 3
    L_claimed = 0.5
    L_actual = 2.0  # 4x violation of claimed L
    c_vec = np.array([L_actual, 0.0, 0.0], dtype=np.float64)

    def b_viol(_x):
        return c_vec

    sm = InstrumentedGeneralDim(
        b_viol, d=d, L=L_claimed, N=2048, obs_steps=[2048], horizon=1.0, gamma_target=0.10
    )
    raised = False
    M = 400
    samples = np.empty((M, d), dtype=np.float64)
    try:
        for i in range(M):
            samples[i] = sm.draw(2026900000 + i)[0]
    except Exception as exc:
        raised = True
        err_msg = repr(exc)
    else:
        err_msg = None

    return {
        "missing_L_guard_probe": {
            "d": d,
            "L_claimed": L_claimed,
            "L_actual": L_actual,
            "raised_exception": raised,
            "error_msg": err_msg,
            "M": M,
            "coord0_mean_sampled": None if raised else round(float(samples[:, 0].mean()), 4),
            "coord0_true_euler": L_actual,
            "max_ratio_all": sm.inv_stats["max_ratio_all"],
            "violations_gt_B_tol": sm.inv_stats["violations_gt_B_tol"],
        }
    }


def main() -> None:
    t_start = time.perf_counter()
    report: Dict[str, object] = {}

    print("=== AXIS 1: Fixed-z E[R|z] vs exact r_true(z) & |R|/B bound ===")
    a1 = run_axis1_fixed_z_unbiasedness()
    report.update(a1)
    for row in a1["fixed_z_tests"]:
        print(
            f"  d={row['d']:2d} k={row['k_sub']:2d} L={row['L']:.1f} z0={row['z0']:.1f} | "
            f"r_true={row['r_true']:+.5f} mean_R={row['mean_R']:+.5f} (z={row['z_score']:+.2f}) | "
            f"max|R|/B={row['max_abs_R_over_B']:.4f} viol={row['violations_gt_B_tol']} | "
            f"D<=F:{row['D_valid_lower_bound']} orders={row['order_counts']}"
        )

    print("\n=== AXIS 2: Analytic Constant Drift N(L*T*e1, T*I_d) ===")
    a2 = run_axis2_analytic_const_drift()
    report.update(a2)
    for row in a2["analytic_const_drift"]:
        print(
            f"  d={row['d']:2d} L={row['L']:.1f} N={row['N']:4d} M={row['M']:4d} | "
            f"m0={row['coord0_mean']:.4f} (true={row['coord0_true']:.1f}, z={row['coord0_z']:+.2f}) | "
            f"chi2_p={row['chi2_mean_p']:.4f} var_z_all={row['var_z_all']:+.2f} "
            f"ks_p={row['ks_coord0_p']:.4f} | max|R|/B={row['max_ratio_all']:.4f} "
            f"viol={row['violations_gt_B_tol']} fact={row['total_factories']}"
        )

    print("\n=== AXIS 3: Non-smooth Asymmetric Multi-Date (K=3) vs B1 Dense Euler ===")
    a3 = run_axis3_nonsmooth_multidate()
    report.update(a3)
    for row in a3["nonsmooth_multidate_vs_B1"]:
        print(
            f"  d={row['d']:2d} L={row['L']:.1f} N={row['N']:4d} M={row['M']:4d} | "
            f"max|mean_z|={row['max_abs_mean_z_across_Kd']:.2f} "
            f"z_cov_t1t3={row['z_cov_t1_t3']:+.2f} z_cov_c0c1={row['z_cov_c0_c1']} | "
            f"ks0_p={row['ks_term_coord0_p']:.4f} ksn_p={row['ks_term_norm2_p']:.4f} "
            f"ED_p={row['energy_dist_perm_p']:.4f} | max|R|/B={row['max_ratio_all']:.4f} "
            f"viol={row['violations_gt_B_tol']}"
        )

    print("\n=== AXIS 4: High-Order (order>=2) & B>1 Bernoulli Factory Stress ===")
    a4 = run_axis4_factory_highorder_stress()
    report.update(a4)
    for row in a4["factory_highorder_stress"]:
        print(
            f"  d={row['d']} {row['kind']:9s} gamma={row['gamma_target']} M={row['M']} | "
            f"fact={row['total_factories']} orders={row['order_counts']} | "
            f"max|R|/B={row['max_ratio_all']:.4f} viol={row['violations_gt_B_tol']} | "
            f"metrics={ {k: v for k, v in row.items() if k in ('coord0_z','chi2_mean_p','ks_coord0_p','max_abs_mean_z','energy_dist_perm_p')} }"
        )

    print("\n=== AXIS 5: Missing ||b(x)|| <= L Guard Probe ===")
    a5 = run_axis5_missing_L_guard_probe()
    report.update(a5)
    print(f"  {a5['missing_L_guard_probe']}")

    report["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    out_path = _THIS_DIR / "audit_general_dim_distribution_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_path} in {report['total_elapsed_s']}s")


if __name__ == "__main__":
    main()
