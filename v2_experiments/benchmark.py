"""Comprehensive Benchmark & Adversarial Regression Suite (v2) for 01_sparse-euler-sampling.

Compares:
  (a) Vectorized fine-step Euler-Maruyama (N = 2048)
  (b) Equal-budget / equal-time vectorized coarse-step Euler-Maruyama (M in {16, 32, 64, 128})
  (c) Exact Beskos-Roberts EA1 / EA3 (v2, zero-fallback)
  (d) Rhee-Glynn (2015) Unbiased MLMC (v2, works on general non-gradient drifts)

Covers:
  1. 1D Linear OU (b(x) = -2x, x0 = 2, T = 1), vs exact analytical & N = 2^36 Euler law
  2. 1D Strong Nonlinear Asymmetric Potential (b(x) = -3*tanh(x-1) + 2, x0 = 0, T = 1),
     vs exact 1D Fokker-Planck PDE reference
  3. High-dimensional Linear OU (d in {3, 10, 20}, b(x) = -2x, x0 = 2*1_d, T = 1)
  4. Non-gradient 2D Rotational OU (curl != 0): verifies EA1/EA3 strictly reject it and
     routes to Rhee-Glynn Unbiased MLMC

Enforces single-threaded BLAS/OpenMP execution and hard adversarial regression assertions.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import time
from typing import Any, Dict, List, Tuple
import numpy as np
from scipy import linalg, stats

from improved_algo import (
    ExactGradientDiffusionSampler,
    GradientSDE,
    NonGradientDriftError,
    RheeGlynnMLMCSampler,
    make_nonlinear_asymmetric_1d,
    make_ou_sde,
    vectorized_euler_maruyama,
)


# ---------------------------------------------------------------------------
# Analytical & High-Precision PDE References
# ---------------------------------------------------------------------------

def analytical_ou(x0: np.ndarray, theta: float, T: float) -> Tuple[np.ndarray, float, float]:
    """Exact continuous-time mean, per-coord variance, and E[||X_T||^2] for OU."""
    x0_arr = np.asarray(x0, dtype=np.float64)
    mu = x0_arr * np.exp(-theta * T)
    var = (1.0 - np.exp(-2.0 * theta * T)) / (2.0 * theta)
    e_sq = float(np.sum(mu * mu) + x0_arr.size * var)
    return mu, float(var), e_sq


def analytical_discrete_euler_ou(
    x0: float, theta: float, T: float, N: int
) -> Tuple[float, float]:
    """Exact discrete-time Euler-Maruyama mean and variance for 1D OU with N steps.

    Uses log1p / expm1 for full double precision even at N = 2^36.
    """
    h = T / N
    a = 1.0 - theta * h
    # a^N = exp(N * log1p(-theta * h))
    a_N = np.exp(N * np.log1p(-theta * h))
    a_2N = np.exp(2.0 * N * np.log1p(-theta * h))
    mu_N = x0 * a_N
    # Sum_{k=0}^{N-1} a^{2k} * h = h * (1 - a^{2N}) / (1 - a^2)
    denom = 2.0 * theta * h - (theta * h) ** 2
    var_N = h * (1.0 - a_2N) / denom
    return float(mu_N), float(var_N)


def solve_fokker_planck_1d_nonlinear(
    x0: float = 0.0,
    T: float = 1.0,
    x_min: float = -6.0,
    x_max: float = 10.0,
    dx: float = 0.01,
    dt: float = 0.001,
) -> Dict[str, Any]:
    """High-precision Crank-Nicolson Fokker-Planck PDE reference for b(x) = -3 tanh(x-1) + 2.

    Solves d_t p = -d_x(b(x) p) + 0.5 d_{xx} p starting from a narrow Gaussian
    (sigma_0 = 2*dx, variance 4e-4 << 0.25) smoothed Dirac delta at x0.
    Actually initializes at t0 = 0.002 using exact short-time Gaussian approximation
    or delta on grid: grid-point delta with Crank-Nicolson (Rannacher startup: 4
    backward-Euler half-steps to damp high-frequency delta oscillations, then CN).
    """
    x = np.arange(x_min, x_max + 0.5 * dx, dx)
    n = len(x)
    b = -3.0 * np.tanh(x - 1.0) + 2.0

    # Conservative finite-volume discretization of L p = -d_x(b p) + 0.5 d_{xx} p
    # Flux at i+1/2: F_{i+1/2} = b_{i+1/2} * 0.5*(p_i + p_{i+1}) - 0.5*(p_{i+1} - p_i)/dx
    b_half = -3.0 * np.tanh(0.5 * (x[:-1] + x[1:]) - 1.0) + 2.0
    D = 0.5 / (dx * dx)

    # Tridiagonal matrix L: (L p)_i = low_i p_{i-1} + diag_i p_i + up_i p_{i+1}
    low = np.zeros(n)
    diag = np.zeros(n)
    up = np.zeros(n)

    # Interior i = 1..n-2: -(F_{i+1/2} - F_{i-1/2}) / dx
    # F_{i+1/2}/dx = (b_{i+1/2}/(2 dx) + D) p_i + (b_{i+1/2}/(2 dx) - D) p_{i+1}
    # -F_{i+1/2}/dx + F_{i-1/2}/dx:
    # coeff of p_{i-1}: b_{i-1/2}/(2 dx) + D
    # coeff of p_{i+1}: -b_{i+1/2}/(2 dx) + D
    # coeff of p_i:     (b_{i-1/2} - b_{i+1/2})/(2 dx) - 2 D
    low[1:-1] = b_half[:-1] / (2.0 * dx) + D
    up[1:-1] = -b_half[1:] / (2.0 * dx) + D
    diag[1:-1] = (b_half[:-1] - b_half[1:]) / (2.0 * dx) - 2.0 * D

    # Zero-flux boundary conditions at i=0 and i=n-1
    up[0] = -b_half[0] / (2.0 * dx) + D
    diag[0] = -b_half[0] / (2.0 * dx) - D
    low[-1] = b_half[-1] / (2.0 * dx) + D
    diag[-1] = b_half[-1] / (2.0 * dx) - D

    # Initial condition: delta at x0
    p = np.zeros(n)
    i0 = int(round((x0 - x_min) / dx))
    p[i0] = 1.0 / dx

    def make_banded(alpha: float) -> np.ndarray:
        """Build banded matrix (I - alpha * L) for scipy.linalg.solve_banded((1, 1), ...)."""
        ab = np.zeros((3, n))
        ab[0, 1:] = -alpha * up[:-1]
        ab[1, :] = 1.0 - alpha * diag
        ab[2, :-1] = -alpha * low[1:]
        return ab

    def apply_L(v: np.ndarray) -> np.ndarray:
        out = diag * v
        out[1:] += low[1:] * v[:-1]
        out[:-1] += up[:-1] * v[1:]
        return out

    # Rannacher startup: 4 backward-Euler steps of dt/2 to smoothly resolve delta
    n_be = 4
    dt_be = 0.5 * dt
    ab_be = make_banded(dt_be)
    for _ in range(n_be):
        p = linalg.solve_banded((1, 1), ab_be, p)

    # Crank-Nicolson for remaining T - n_be*dt_be
    rem_steps = int(round((T - n_be * dt_be) / dt))
    ab_cn = make_banded(0.5 * dt)
    for _ in range(rem_steps):
        rhs = p + 0.5 * dt * apply_L(p)
        p = linalg.solve_banded((1, 1), ab_cn, rhs)

    p = np.maximum(p, 0.0)
    mass = float(np.trapezoid(p, x))
    p /= mass
    mean = float(np.trapezoid(x * p, x))
    e_sq = float(np.trapezoid((x * x) * p, x))
    var = e_sq - mean * mean
    cdf = np.zeros(n)
    cdf[1:] = np.cumsum(0.5 * (p[:-1] + p[1:]) * dx)
    cdf = np.clip(cdf / cdf[-1], 0.0, 1.0)
    return {
        "x_grid": x,
        "cdf_grid": cdf,
        "mean": mean,
        "var": var,
        "e_sq": e_sq,
    }


# ---------------------------------------------------------------------------
# Metric Computation Helpers
# ---------------------------------------------------------------------------

def evaluate_ou_samples(
    samples: np.ndarray,
    mu_exact: np.ndarray,
    var_exact: float,
    e_sq_exact: float,
) -> Dict[str, float]:
    """Compute rigorous statistical diagnostics for d-dimensional OU samples."""
    n, d = samples.shape
    sample_mean = np.mean(samples, axis=0)
    sample_vars = np.var(samples, axis=0, ddof=1)

    # Pooled z-score across all d independent coordinates (N(0, 1) under H0)
    z_coords = (sample_mean - mu_exact) / np.sqrt(var_exact / n)
    z_pooled = float(np.sum(z_coords) / np.sqrt(d))
    z_max_abs = float(np.max(np.abs(z_coords)))
    p_z = float(2.0 * stats.norm.sf(abs(z_pooled)))

    var_ratio = float(np.mean(sample_vars) / var_exact)
    e_sq_hat = float(np.mean(np.sum(samples * samples, axis=1)))
    e_sq_rel_err = float(abs(e_sq_hat - e_sq_exact) / e_sq_exact)

    # 1D KS test on coordinate 0; for d > 1 also chi^2_d KS test on ||X - mu||^2 / var
    ks_c0 = stats.kstest(samples[:, 0], "norm", args=(float(mu_exact[0]), np.sqrt(var_exact)))
    if d == 1:
        ks_p = float(ks_c0.pvalue)
        ks_chi2_p = ks_p
    else:
        chi2_stat = np.sum((samples - mu_exact[None, :]) ** 2, axis=1) / var_exact
        ks_chi2 = stats.kstest(chi2_stat, "chi2", args=(d,))
        ks_p = float(ks_chi2.pvalue)
        ks_chi2_p = float(ks_chi2.pvalue)

    return {
        "mean_z": z_pooled,
        "mean_z_p": p_z,
        "max_coord_abs_z": z_max_abs,
        "var_ratio": var_ratio,
        "e_sq_hat": e_sq_hat,
        "e_sq_rel_err": e_sq_rel_err,
        "ks_p": ks_p,
        "ks_coord0_p": float(ks_c0.pvalue),
        "ks_chi2_p": ks_chi2_p,
    }


def evaluate_1d_pde_samples(
    samples: np.ndarray,
    ref: Dict[str, Any],
) -> Dict[str, float]:
    """Evaluate 1D samples against Fokker-Planck PDE reference."""
    x = samples[:, 0]
    n = len(x)
    mu_ref = ref["mean"]
    var_ref = ref["var"]
    e_sq_ref = ref["e_sq"]

    mean_z = float((np.mean(x) - mu_ref) / np.sqrt(var_ref / n))
    p_z = float(2.0 * stats.norm.sf(abs(mean_z)))
    var_ratio = float(np.var(x, ddof=1) / var_ref)
    e_sq_hat = float(np.mean(x * x))
    e_sq_rel_err = float(abs(e_sq_hat - e_sq_ref) / e_sq_ref)

    def cdf_fn(vals: np.ndarray) -> np.ndarray:
        return np.interp(vals, ref["x_grid"], ref["cdf_grid"], left=0.0, right=1.0)

    ks = stats.kstest(x, cdf_fn)
    return {
        "mean_hat": float(np.mean(x)),
        "mean_z": mean_z,
        "mean_z_p": p_z,
        "var_ratio": var_ratio,
        "e_sq_hat": e_sq_hat,
        "e_sq_rel_err": e_sq_rel_err,
        "ks_p": float(ks.pvalue),
    }


# ---------------------------------------------------------------------------
# Benchmark Runners
# ---------------------------------------------------------------------------

def run_ou_benchmark(
    dim: int,
    n_paths: int = 5000,
    theta: float = 2.0,
    T: float = 1.0,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Run full Pareto comparison for d-dimensional linear OU."""
    sde = make_ou_sde(dim, theta=theta)
    x0 = np.full(dim, 2.0, dtype=np.float64)
    mu_ex, var_ex, e_sq_ex = analytical_ou(x0, theta, T)

    case_out: Dict[str, Any] = {
        "problem": f"OU_{dim}D",
        "dim": dim,
        "n_paths": n_paths,
        "T": T,
        "theta": theta,
        "x0_scalar": 2.0,
        "exact_mean_coord": float(mu_ex[0]),
        "exact_var_coord": var_ex,
        "exact_e_sq": e_sq_ex,
        "methods": {},
    }

    if dim == 1:
        mu_2_36, var_2_36 = analytical_discrete_euler_ou(2.0, theta, T, 1 << 36)
        case_out["discrete_euler_2pow36"] = {
            "N": 1 << 36,
            "mean": mu_2_36,
            "var": var_2_36,
            "abs_diff_mean_vs_continuous": abs(mu_2_36 - float(mu_ex[0])),
            "abs_diff_var_vs_continuous": abs(var_2_36 - var_ex),
        }

    # (a) & (b) Vectorized Euler baselines: M in {16, 32, 64, 128, 2048}
    for M in [16, 32, 64, 128, 2048]:
        t0 = time.perf_counter()
        X_em, evals = vectorized_euler_maruyama(sde.drift, x0, T, M, n_paths, seed=seed + M)
        elapsed = time.perf_counter() - t0
        metrics = evaluate_ou_samples(X_em, mu_ex, var_ex, e_sq_ex)
        metrics.update({
            "acceptance_rate": 1.0,
            "fallback_rate": 0.0,
            "mean_drift_evals": evals,
            "wall_time_s": round(elapsed, 4),
        })
        case_out["methods"][f"Euler_M{M}"] = metrics

    # (c) Exact Beskos-Roberts EA3 (v2)
    sampler = ExactGradientDiffusionSampler(sde, max_attempts=32, target_intensity=0.9)
    t0 = time.perf_counter()
    X_ea, st = sampler.sample(x0, T, n_paths, seed=seed)
    elapsed = time.perf_counter() - t0
    metrics_ea = evaluate_ou_samples(X_ea, mu_ex, var_ex, e_sq_ex)
    metrics_ea.update({
        "mode": sampler.mode,
        "acceptance_rate": st.acceptance_rate,
        "mean_attempts_per_block": st.mean_attempts_per_block,
        "n_blocks_initial": st.n_blocks_initial,
        "n_block_splits": st.n_block_splits,
        "fallback_rate": st.fallback_rate,
        "mean_drift_evals": st.mean_drift_evals_per_path,
        "wall_time_s": round(elapsed, 4),
    })
    if dim == 1:
        # Also record z-score directly against N = 2^36 discrete Euler law
        mu_36 = case_out["discrete_euler_2pow36"]["mean"]
        var_36 = case_out["discrete_euler_2pow36"]["var"]
        metrics_ea["mean_z_vs_N2pow36"] = float(
            (np.mean(X_ea[:, 0]) - mu_36) / np.sqrt(var_36 / n_paths)
        )
    case_out["methods"]["Exact_EA3_v2"] = metrics_ea

    # (d) Rhee-Glynn Unbiased MLMC (v2)
    mlmc = RheeGlynnMLMCSampler(sde.drift, dim=dim, base_steps=8, geom_r=0.35)
    t0 = time.perf_counter()
    res_rg = mlmc.estimate_moments(x0, T, n_samples=n_paths, seed=seed + 999)
    elapsed = time.perf_counter() - t0
    z_coords_rg = (res_rg["mean"] - mu_ex) / np.maximum(res_rg["mean_se"], 1e-12)
    z_pooled_rg = float(np.sum(z_coords_rg) / np.sqrt(dim))
    sq_rel_rg = float(abs(res_rg["second_moment"] - e_sq_ex) / e_sq_ex)
    sq_z_rg = float((res_rg["second_moment"] - e_sq_ex) / max(res_rg["second_moment_se"], 1e-12))
    case_out["methods"]["RheeGlynn_MLMC_v2"] = {
        "mean_z": z_pooled_rg,
        "mean_z_p": float(2.0 * stats.norm.sf(abs(z_pooled_rg))),
        "e_sq_hat": res_rg["second_moment"],
        "e_sq_rel_err": sq_rel_rg,
        "e_sq_z": sq_z_rg,
        "var_ratio": None,  # Signed multilevel estimator (expectations only, not marginal sample)
        "ks_p": None,
        "acceptance_rate": 1.0,
        "fallback_rate": res_rg["fallback_rate"],
        "max_level_reached": res_rg["max_level_reached"],
        "mean_drift_evals": res_rg["mean_drift_evals_per_path"],
        "wall_time_s": round(elapsed, 4),
    }

    return case_out


def run_nonlinear_1d_benchmark(
    n_paths: int = 5000,
    T: float = 1.0,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Run Pareto comparison for 1D strong nonlinear asymmetric drift b(x) = -3 tanh(x-1) + 2."""
    sde = make_nonlinear_asymmetric_1d()
    x0 = np.array([0.0], dtype=np.float64)
    ref = solve_fokker_planck_1d_nonlinear(x0=0.0, T=T)

    case_out: Dict[str, Any] = {
        "problem": "NonlinearAsym1D_tanh",
        "dim": 1,
        "n_paths": n_paths,
        "T": T,
        "x0_scalar": 0.0,
        "reference_type": "Fokker-Planck Crank-Nicolson (dx=0.01, dt=0.001)",
        "ref_mean": ref["mean"],
        "ref_var": ref["var"],
        "ref_e_sq": ref["e_sq"],
        "methods": {},
    }

    for M in [16, 32, 64, 128, 2048]:
        t0 = time.perf_counter()
        X_em, evals = vectorized_euler_maruyama(sde.drift, x0, T, M, n_paths, seed=seed + M)
        elapsed = time.perf_counter() - t0
        metrics = evaluate_1d_pde_samples(X_em, ref)
        metrics.update({
            "acceptance_rate": 1.0,
            "fallback_rate": 0.0,
            "mean_drift_evals": evals,
            "wall_time_s": round(elapsed, 4),
        })
        case_out["methods"][f"Euler_M{M}"] = metrics

    sampler = ExactGradientDiffusionSampler(sde, max_attempts=32, target_intensity=0.9)
    t0 = time.perf_counter()
    X_ea, st = sampler.sample(x0, T, n_paths, seed=seed)
    elapsed = time.perf_counter() - t0
    metrics_ea = evaluate_1d_pde_samples(X_ea, ref)
    metrics_ea.update({
        "mode": sampler.mode,
        "acceptance_rate": st.acceptance_rate,
        "mean_attempts_per_block": st.mean_attempts_per_block,
        "n_blocks_initial": st.n_blocks_initial,
        "n_block_splits": st.n_block_splits,
        "fallback_rate": st.fallback_rate,
        "mean_drift_evals": st.mean_drift_evals_per_path,
        "wall_time_s": round(elapsed, 4),
    })
    case_out["methods"]["Exact_EA1_v2"] = metrics_ea

    mlmc = RheeGlynnMLMCSampler(sde.drift, dim=1, base_steps=8, geom_r=0.35)
    t0 = time.perf_counter()
    res_rg = mlmc.estimate_moments(x0, T, n_samples=n_paths, seed=seed + 999)
    elapsed = time.perf_counter() - t0
    mean_z_rg = float((res_rg["mean"][0] - ref["mean"]) / max(res_rg["mean_se"][0], 1e-12))
    sq_rel_rg = float(abs(res_rg["second_moment"] - ref["e_sq"]) / ref["e_sq"])
    case_out["methods"]["RheeGlynn_MLMC_v2"] = {
        "mean_hat": float(res_rg["mean"][0]),
        "mean_z": mean_z_rg,
        "mean_z_p": float(2.0 * stats.norm.sf(abs(mean_z_rg))),
        "var_ratio": None,
        "e_sq_hat": res_rg["second_moment"],
        "e_sq_rel_err": sq_rel_rg,
        "ks_p": None,
        "acceptance_rate": 1.0,
        "fallback_rate": res_rg["fallback_rate"],
        "max_level_reached": res_rg["max_level_reached"],
        "mean_drift_evals": res_rg["mean_drift_evals_per_path"],
        "wall_time_s": round(elapsed, 4),
    }

    return case_out


def run_nongradient_rotational_2d_benchmark(
    n_paths: int = 5000,
    T: float = 1.0,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Test mathematical honesty on non-gradient 2D rotational OU: A = [[-2, -3], [3, -2]]."""
    A = np.array([[-2.0, -3.0], [3.0, -2.0]], dtype=np.float64)
    x0 = np.array([2.0, 0.0], dtype=np.float64)

    def drift_rot(x: np.ndarray) -> np.ndarray:
        return x @ A.T

    # 1. Verify ExactGradientDiffusionSampler strictly rejects non-gradient drift
    rejected = False
    reject_msg = ""
    fake_sde = GradientSDE(
        name="RotationalOU_2D",
        dim=2,
        potential=lambda x: -np.sum(x * x, axis=-1),
        drift=drift_rot,
        laplacian=lambda x: np.full(x.shape[0], -4.0),
        phi_lower=-2.0,
        phi_upper=None,
        phi_box_upper=lambda lo, hi: np.full(lo.shape[0], 100.0),
    )
    try:
        ExactGradientDiffusionSampler(fake_sde, verify_gradient=True)
    except NonGradientDriftError as exc:
        rejected = True
        reject_msg = str(exc)

    # Exact analytical solution: e^{AT} = e^{-2T} R(3T), Sigma(T) = (1 - e^{-4T})/4 * I_2
    c, s = np.cos(3.0 * T), np.sin(3.0 * T)
    eAT = np.exp(-2.0 * T) * np.array([[c, -s], [s, c]])
    mu_ex = eAT @ x0
    var_ex = float((1.0 - np.exp(-4.0 * T)) / 4.0)
    e_sq_ex = float(np.sum(mu_ex * mu_ex) + 2.0 * var_ex)

    case_out: Dict[str, Any] = {
        "problem": "NonGradient_RotationalOU_2D",
        "dim": 2,
        "n_paths": n_paths,
        "T": T,
        "gradient_check_rejected": rejected,
        "gradient_check_message": reject_msg,
        "exact_mean": mu_ex.tolist(),
        "exact_var_coord": var_ex,
        "exact_e_sq": e_sq_ex,
        "methods": {},
    }

    for M in [16, 32, 64, 128, 2048]:
        t0 = time.perf_counter()
        X_em, evals = vectorized_euler_maruyama(drift_rot, x0, T, M, n_paths, seed=seed + M)
        elapsed = time.perf_counter() - t0
        metrics = evaluate_ou_samples(X_em, mu_ex, var_ex, e_sq_ex)
        metrics.update({
            "acceptance_rate": 1.0,
            "fallback_rate": 0.0,
            "mean_drift_evals": evals,
            "wall_time_s": round(elapsed, 4),
        })
        case_out["methods"][f"Euler_M{M}"] = metrics

    mlmc = RheeGlynnMLMCSampler(drift_rot, dim=2, base_steps=16, geom_r=0.35)
    t0 = time.perf_counter()
    res_rg = mlmc.estimate_moments(x0, T, n_samples=n_paths, seed=seed + 999)
    elapsed = time.perf_counter() - t0
    z_coords_rg = (res_rg["mean"] - mu_ex) / np.maximum(res_rg["mean_se"], 1e-12)
    z_pooled_rg = float(np.sum(z_coords_rg) / np.sqrt(2.0))
    sq_rel_rg = float(abs(res_rg["second_moment"] - e_sq_ex) / e_sq_ex)
    sq_z_rg = float((res_rg["second_moment"] - e_sq_ex) / max(res_rg["second_moment_se"], 1e-12))
    case_out["methods"]["RheeGlynn_MLMC_v2"] = {
        "mean_z": z_pooled_rg,
        "mean_z_p": float(2.0 * stats.norm.sf(abs(z_pooled_rg))),
        "max_coord_abs_z": float(np.max(np.abs(z_coords_rg))),
        "e_sq_hat": res_rg["second_moment"],
        "e_sq_rel_err": sq_rel_rg,
        "e_sq_z": sq_z_rg,
        "var_ratio": None,
        "ks_p": None,
        "acceptance_rate": 1.0,
        "fallback_rate": res_rg["fallback_rate"],
        "max_level_reached": res_rg["max_level_reached"],
        "mean_drift_evals": res_rg["mean_drift_evals_per_path"],
        "wall_time_s": round(elapsed, 4),
    }

    return case_out


def run_adversarial_assertions(results: Dict[str, Any]) -> None:
    """Hard regression assertions required by v2 specification."""
    for key in ["OU_1D", "OU_3D", "OU_10D", "OU_20D"]:
        ea = results[key]["methods"]["Exact_EA3_v2"]
        assert abs(ea["mean_z"]) < 3.0, f"{key} Exact_EA3_v2 failed |z|<3: z={ea['mean_z']}"
        assert ea["ks_p"] > 0.01, f"{key} Exact_EA3_v2 failed KS p>0.01: p={ea['ks_p']}"
        assert ea["fallback_rate"] == 0.0, f"{key} Exact_EA3_v2 nonzero fallback!"
        if key == "OU_1D":
            assert abs(ea["mean_z_vs_N2pow36"]) < 3.0, (
                f"OU_1D Exact_EA3_v2 failed |z|<3 vs N=2^36: z={ea['mean_z_vs_N2pow36']}"
            )

    nl_ea = results["NonlinearAsym1D_tanh"]["methods"]["Exact_EA1_v2"]
    assert abs(nl_ea["mean_z"]) < 3.0, f"Nonlinear1D Exact_EA1_v2 failed |z|<3: z={nl_ea['mean_z']}"
    assert nl_ea["ks_p"] > 0.01, f"Nonlinear1D Exact_EA1_v2 failed KS p>0.01: p={nl_ea['ks_p']}"
    assert nl_ea["fallback_rate"] == 0.0, "Nonlinear1D Exact_EA1_v2 nonzero fallback!"

    rot = results["NonGradient_RotationalOU_2D"]
    assert rot["gradient_check_rejected"] is True, "Failed to reject non-gradient drift!"
    rg = rot["methods"]["RheeGlynn_MLMC_v2"]
    assert abs(rg["mean_z"]) < 3.0, f"Rotational2D Rhee-Glynn failed |z|<3: z={rg['mean_z']}"
    assert rg["fallback_rate"] == 0.0, "Rotational2D Rhee-Glynn nonzero fallback!"


def main() -> None:
    n_paths = 5000
    all_results: Dict[str, Any] = {}

    print("=== Running 1D Linear OU (n=5000) ===")
    all_results["OU_1D"] = run_ou_benchmark(dim=1, n_paths=n_paths)

    print("=== Running 1D Strong Nonlinear Asymmetric Potential (n=5000) ===")
    all_results["NonlinearAsym1D_tanh"] = run_nonlinear_1d_benchmark(n_paths=n_paths)

    for dim in [3, 10, 20]:
        print(f"=== Running {dim}D Linear OU (n=5000) ===")
        all_results[f"OU_{dim}D"] = run_ou_benchmark(dim=dim, n_paths=n_paths)

    print("=== Running 2D Non-Gradient Rotational OU (n=5000) ===")
    all_results["NonGradient_RotationalOU_2D"] = run_nongradient_rotational_2d_benchmark(
        n_paths=n_paths
    )

    print("=== Running Adversarial Hard Assertions ===")
    run_adversarial_assertions(all_results)
    print("ALL ADVERSARIAL ASSERTIONS PASSED!")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"Saved results to {out_path}")

    # Compact console summary
    for prob, data in all_results.items():
        print(f"\n--- {prob} ---")
        for mname, m in data["methods"].items():
            vr = f"{m['var_ratio']:.4f}" if m.get("var_ratio") is not None else "N/A"
            ksp = f"{m['ks_p']:.4f}" if m.get("ks_p") is not None else "N/A"
            print(
                f"  {mname:18s} | z={m['mean_z']:+6.2f} | var_r={vr:6s} | "
                f"E||X||2_err={m['e_sq_rel_err']:.4f} | KS_p={ksp:6s} | "
                f"acc={m['acceptance_rate']:.3f} | fb={m['fallback_rate']:.1f} | "
                f"evals={m['mean_drift_evals']:7.2f} | t={m['wall_time_s']:6.3f}s"
            )


if __name__ == "__main__":
    main()
