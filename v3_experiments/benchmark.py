"""Comprehensive Benchmark & Adversarial Regression Suite (v3) for 01_sparse-euler-sampling.

Compares across single-threaded NumPy (OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1), n >= 5000:
  (a) Vectorized Euler-Maruyama baselines: M in {16, 128, 2048}
  (b) v2 Exact Beskos-Roberts EA1 / EA3 (ExactGradientDiffusionSampler)
  (c) v3 Block/Coordinate-Split Exact EA1 / EA3 (BlockSplitExactDiffusionSampler)
  (d) v2 Rhee-Glynn Unbiased MLMC (RheeGlynnMLMCSampler)
  (e) v3 Antithetic Swapped-Heun Adaptive Rhee-Glynn MLMC (AntitheticRheeGlynnMLMCSampler)

Benchmarks:
  1. 1D Linear OU (b(x) = -2x, x0 = 2, T = 1) vs analytical & N = 2^36 discrete Euler law
  2. 1D Strong Nonlinear Asymmetric Potential (b(x) = -3 tanh(x-1) + 2, x0 = 0, T = 1)
     vs Fokker-Planck Crank-Nicolson PDE reference
  3. 2D Non-Gradient Rotational OU (A = [[-2, -3], [3, -2]]): verifies gradient guard
     (v2 & v3) and block-separability guard, compares MLMC v2 vs v3 vs Euler
  4. High-Dimensional Linear OU (d in {10, 20, 50}, b(x) = -2x, x0 = 2*1_d, T = 1)
  5. 20D Block-Coupled Nonlinear tanh Potential (10 coupled 2D blocks, d = 20):
     demonstrates O(d) BlockSplit Exact EA1 + Antithetic MLMC v3
  6. 20D Chain-Coupled Non-Separable Nonlinear tanh Potential (1 global block, d = 20):
     honestly characterizes the dense/non-separable exact-sampling boundary vs MLMC v3
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import linalg, stats

from improved_algo import (
    AntitheticRheeGlynnMLMCSampler,
    BlockSeparabilityError,
    BlockSplitExactDiffusionSampler,
    ExactGradientDiffusionSampler,
    GradientSDE,
    NonGradientDriftError,
    RheeGlynnMLMCSampler,
    make_block_coupled_tanh_sde,
    make_chain_coupled_tanh_sde,
    make_nonlinear_asymmetric_1d,
    make_ou_sde,
    vectorized_euler_maruyama,
    vectorized_heun_reference,
)


# ---------------------------------------------------------------------------
# Analytical & High-Precision PDE / Heun References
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
    """Exact discrete-time Euler-Maruyama mean and variance for 1D OU with N steps."""
    h = T / N
    a_N = np.exp(N * np.log1p(-theta * h))
    a_2N = np.exp(2.0 * N * np.log1p(-theta * h))
    mu_N = x0 * a_N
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
    """High-precision Rannacher Crank-Nicolson Fokker-Planck PDE reference."""
    x = np.arange(x_min, x_max + 0.5 * dx, dx)
    n = len(x)
    b_half = -3.0 * np.tanh(0.5 * (x[:-1] + x[1:]) - 1.0) + 2.0
    D = 0.5 / (dx * dx)

    low = np.zeros(n)
    diag = np.zeros(n)
    up = np.zeros(n)
    low[1:-1] = b_half[:-1] / (2.0 * dx) + D
    up[1:-1] = -b_half[1:] / (2.0 * dx) + D
    diag[1:-1] = (b_half[:-1] - b_half[1:]) / (2.0 * dx) - 2.0 * D
    up[0] = -b_half[0] / (2.0 * dx) + D
    diag[0] = -b_half[0] / (2.0 * dx) - D
    low[-1] = b_half[-1] / (2.0 * dx) + D
    diag[-1] = b_half[-1] / (2.0 * dx) - D

    p = np.zeros(n)
    p[int(round((x0 - x_min) / dx))] = 1.0 / dx

    def make_banded(alpha: float) -> np.ndarray:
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

    n_be = 4
    dt_be = 0.5 * dt
    ab_be = make_banded(dt_be)
    for _ in range(n_be):
        p = linalg.solve_banded((1, 1), ab_be, p)

    rem_steps = int(round((T - n_be * dt_be) / dt))
    ab_cn = make_banded(0.5 * dt)
    for _ in range(rem_steps):
        p = linalg.solve_banded((1, 1), ab_cn, p + 0.5 * dt * apply_L(p))

    p = np.maximum(p, 0.0)
    p /= float(np.trapezoid(p, x))
    mean = float(np.trapezoid(x * p, x))
    e_sq = float(np.trapezoid((x * x) * p, x))
    var = e_sq - mean * mean
    cdf = np.zeros(n)
    cdf[1:] = np.cumsum(0.5 * (p[:-1] + p[1:]) * dx)
    cdf = np.clip(cdf / cdf[-1], 0.0, 1.0)
    return {"x_grid": x, "cdf_grid": cdf, "mean": mean, "var": var, "e_sq": e_sq}


# ---------------------------------------------------------------------------
# Metric Evaluation Helpers
# ---------------------------------------------------------------------------

def evaluate_ou_samples(
    samples: np.ndarray,
    mu_exact: np.ndarray,
    var_exact: float,
    e_sq_exact: float,
) -> Dict[str, float]:
    """Rigorous statistical diagnostics for d-dimensional OU samples."""
    n, d = samples.shape
    sample_mean = np.mean(samples, axis=0)
    sample_vars = np.var(samples, axis=0, ddof=1)

    z_coords = (sample_mean - mu_exact) / np.sqrt(var_exact / n)
    z_pooled = float(np.sum(z_coords) / np.sqrt(d))
    z_max_abs = float(np.max(np.abs(z_coords)))
    p_z = float(2.0 * stats.norm.sf(abs(z_pooled)))

    var_ratio = float(np.mean(sample_vars) / var_exact)
    e_sq_hat = float(np.mean(np.sum(samples * samples, axis=1)))
    e_sq_rel_err = float(abs(e_sq_hat - e_sq_exact) / e_sq_exact)

    ks_c0 = stats.kstest(samples[:, 0], "norm", args=(float(mu_exact[0]), np.sqrt(var_exact)))
    if d == 1:
        ks_p = float(ks_c0.pvalue)
    else:
        chi2_stat = np.sum((samples - mu_exact[None, :]) ** 2, axis=1) / var_exact
        ks_p = float(stats.kstest(chi2_stat, "chi2", args=(d,)).pvalue)

    return {
        "mean_z": z_pooled,
        "mean_z_p": p_z,
        "max_coord_abs_z": z_max_abs,
        "var_ratio": var_ratio,
        "e_sq_hat": e_sq_hat,
        "e_sq_rel_err": e_sq_rel_err,
        "ks_p": ks_p,
        "ks_coord0_p": float(ks_c0.pvalue),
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
    var_ratio = float(np.var(x, ddof=1) / var_ref)
    e_sq_hat = float(np.mean(x * x))
    e_sq_rel_err = float(abs(e_sq_hat - e_sq_ref) / e_sq_ref)

    def cdf_fn(vals: np.ndarray) -> np.ndarray:
        return np.interp(vals, ref["x_grid"], ref["cdf_grid"], left=0.0, right=1.0)

    ks = stats.kstest(x, cdf_fn)
    return {
        "mean_hat": float(np.mean(x)),
        "mean_z": mean_z,
        "mean_z_p": float(2.0 * stats.norm.sf(abs(mean_z))),
        "var_ratio": var_ratio,
        "e_sq_hat": e_sq_hat,
        "e_sq_rel_err": e_sq_rel_err,
        "ks_p": float(ks.pvalue),
    }


def evaluate_highdim_ref_samples(
    samples: np.ndarray,
    ref_samples: np.ndarray,
) -> Dict[str, float]:
    """Evaluate d-dimensional nonlinear samples against high-precision Heun reference."""
    n, d = samples.shape
    n_ref = ref_samples.shape[0]
    ref_mean = np.mean(ref_samples, axis=0)
    ref_vars = np.var(ref_samples, axis=0, ddof=1)
    ref_sq = np.sum(ref_samples * ref_samples, axis=1)
    ref_e_sq = float(np.mean(ref_sq))

    # Account for both sample and finite-reference variance in pooled z-score
    s_mean = np.mean(samples, axis=0)
    s_vars = np.var(samples, axis=0, ddof=1)
    se_diff = np.sqrt(s_vars / n + ref_vars / n_ref)
    # Use pooled scalar summary S = sum_i X_i / sqrt(d) to handle inter-coord covariance accurately
    sum_s = np.sum(samples, axis=1)
    sum_r = np.sum(ref_samples, axis=1)
    z_pooled = float(
        (np.mean(sum_s) - np.mean(sum_r))
        / np.sqrt(np.var(sum_s, ddof=1) / n + np.var(sum_r, ddof=1) / n_ref)
    )
    z_coords = (s_mean - ref_mean) / np.maximum(se_diff, 1e-12)

    var_ratio = float(np.mean(s_vars) / np.mean(ref_vars))
    s_sq = np.sum(samples * samples, axis=1)
    e_sq_hat = float(np.mean(s_sq))
    e_sq_rel_err = float(abs(e_sq_hat - ref_e_sq) / ref_e_sq)

    # Two-sample KS test on ||X||^2 (captures full d-dimensional radial law) and coord 0
    ks_rad = stats.ks_2samp(s_sq, ref_sq)
    ks_c0 = stats.ks_2samp(samples[:, 0], ref_samples[:, 0])
    return {
        "mean_z": z_pooled,
        "mean_z_p": float(2.0 * stats.norm.sf(abs(z_pooled))),
        "max_coord_abs_z": float(np.max(np.abs(z_coords))),
        "var_ratio": var_ratio,
        "e_sq_hat": e_sq_hat,
        "e_sq_rel_err": e_sq_rel_err,
        "ks_p": float(ks_rad.pvalue),
        "ks_coord0_p": float(ks_c0.pvalue),
    }


def _pack_mlmc_metrics(
    res: Dict[str, Any],
    mu_ref: np.ndarray,
    e_sq_ref: float,
    elapsed: float,
    ref_mean_se: Optional[np.ndarray] = None,
    ref_sum_se: float = 0.0,
    ref_sq_se: float = 0.0,
) -> Dict[str, Any]:
    """Standardize MLMC metrics for JSON output (correlation-aware pooled z-score)."""
    m_se = np.asarray(res["mean_se"], dtype=np.float64)
    if ref_mean_se is not None:
        comb_se = np.sqrt(m_se * m_se + ref_mean_se * ref_mean_se)
    else:
        comb_se = m_se
    z_coords = (res["mean"] - mu_ref) / np.maximum(comb_se, 1e-12)
    # Exact pooled z-score using sample SE of sum_j Y_j (accounts for shared-level correlation)
    sum_se = float(np.hypot(res["mean_sum_se"], ref_sum_se))
    z_pooled = float((res["mean_sum"] - float(np.sum(mu_ref))) / max(sum_se, 1e-12))
    sq_se = float(res["second_moment_se"])
    sq_z = float((res["second_moment"] - e_sq_ref) / max(np.hypot(sq_se, ref_sq_se), 1e-12))

    out: Dict[str, Any] = {
        "mean_z": z_pooled,
        "mean_z_p": float(2.0 * stats.norm.sf(abs(z_pooled))),
        "max_coord_abs_z": float(np.max(np.abs(z_coords))),
        "mean_se_avg": float(np.mean(m_se)),
        "e_sq_hat": float(res["second_moment"]),
        "e_sq_se": sq_se,
        "e_sq_rel_err": float(abs(res["second_moment"] - e_sq_ref) / e_sq_ref),
        "e_sq_z": sq_z,
        "var_ratio": None,
        "ks_p": None,
        "acceptance_rate": 1.0,
        "fallback_rate": float(res["fallback_rate"]),
        "max_level_reached": int(res["max_level_reached"]),
        "mean_drift_evals": float(res["mean_drift_evals_per_path"]),
        "wall_time_s": round(elapsed, 4),
    }
    if "calibrated_q" in res:
        out["calibrated_q"] = round(float(res["calibrated_q"]), 4)
        out["calibrated_r"] = round(float(res["calibrated_r"]), 4)
    return out


def _annotate_speedups_and_vr(methods: Dict[str, Dict[str, Any]]) -> None:
    """Attach speedup_vs_euler2048, speedup_vs_v2, and MLMC variance reduction ratios."""
    t_e2048 = methods.get("Euler_M2048", {}).get("wall_time_s", None)
    for mname, m in methods.items():
        if t_e2048 and m.get("wall_time_s", 0) > 0:
            m["speedup_vs_euler2048"] = round(t_e2048 / m["wall_time_s"], 2)

    # Exact v3 vs Exact v2
    v2_ea_key = "Exact_EA3_v2" if "Exact_EA3_v2" in methods else (
        "Exact_EA1_v2" if "Exact_EA1_v2" in methods else None
    )
    v3_ea_key = "BlockSplit_EA3_v3" if "BlockSplit_EA3_v3" in methods else (
        "BlockSplit_EA1_v3" if "BlockSplit_EA1_v3" in methods else None
    )
    if v2_ea_key and v3_ea_key:
        t2 = methods[v2_ea_key]["wall_time_s"]
        t3 = methods[v3_ea_key]["wall_time_s"]
        if t3 > 0:
            methods[v3_ea_key]["speedup_vs_v2"] = round(t2 / t3, 2)

    # MLMC v3 vs MLMC v2
    if "RheeGlynn_MLMC_v2" in methods and "Antithetic_RG_MLMC_v3" in methods:
        r2 = methods["RheeGlynn_MLMC_v2"]
        r3 = methods["Antithetic_RG_MLMC_v3"]
        if r3["wall_time_s"] > 0:
            r3["speedup_vs_v2"] = round(r2["wall_time_s"] / r3["wall_time_s"], 2)
        if r3["mean_se_avg"] > 0:
            r3["var_reduction_mean_vs_v2"] = round((r2["mean_se_avg"] / r3["mean_se_avg"]) ** 2, 2)
        if r3["e_sq_se"] > 0:
            vr_sq = (r2["e_sq_se"] / r3["e_sq_se"]) ** 2
            r3["var_reduction_sq_vs_v2"] = round(vr_sq, 2)
            if r3["wall_time_s"] > 0:
                r3["eff_gain_sq_vs_v2"] = round(vr_sq * (r2["wall_time_s"] / r3["wall_time_s"]), 2)


# ---------------------------------------------------------------------------
# Benchmark Runners
# ---------------------------------------------------------------------------

def run_ou_benchmark(
    dim: int,
    n_paths: int = 5000,
    theta: float = 2.0,
    T: float = 1.0,
    seed: int = 2026,
    run_v2_ea: bool = True,
) -> Dict[str, Any]:
    """Run full comparison for d-dimensional linear OU."""
    sde = make_ou_sde(dim, theta=theta)
    x0 = np.full(dim, 2.0, dtype=np.float64)
    mu_ex, var_ex, e_sq_ex = analytical_ou(x0, theta, T)

    case_out: Dict[str, Any] = {
        "problem": f"OU_{dim}D",
        "dim": dim,
        "n_paths": n_paths,
        "T": T,
        "theta": theta,
        "exact_mean_coord": float(mu_ex[0]),
        "exact_var_coord": var_ex,
        "exact_e_sq": e_sq_ex,
        "methods": {},
    }

    if dim == 1:
        mu_36, var_36 = analytical_discrete_euler_ou(2.0, theta, T, 1 << 36)
        case_out["discrete_euler_2pow36"] = {
            "N": 1 << 36,
            "mean": mu_36,
            "var": var_36,
            "abs_diff_mean_vs_continuous": abs(mu_36 - float(mu_ex[0])),
        }

    # Vectorized Euler baselines: M in {16, 128, 2048}
    for M in [16, 128, 2048]:
        t0 = time.perf_counter()
        X_em, evals = vectorized_euler_maruyama(sde.drift, x0, T, M, n_paths, seed=seed + M)
        elapsed = time.perf_counter() - t0
        m = evaluate_ou_samples(X_em, mu_ex, var_ex, e_sq_ex)
        m.update({
            "acceptance_rate": 1.0,
            "fallback_rate": 0.0,
            "mean_drift_evals": evals,
            "wall_time_s": round(elapsed, 4),
        })
        case_out["methods"][f"Euler_M{M}"] = m

    # v2 Exact EA3 (unsplit, scalar layer>=2)
    if run_v2_ea:
        sp_v2 = ExactGradientDiffusionSampler(
            sde, max_attempts=32, target_intensity=0.9, vectorize_layer_ge2=False
        )
        t0 = time.perf_counter()
        X_v2, st_v2 = sp_v2.sample(x0, T, n_paths, seed=seed)
        elapsed = time.perf_counter() - t0
        m_v2 = evaluate_ou_samples(X_v2, mu_ex, var_ex, e_sq_ex)
        m_v2.update({
            "mode": sp_v2.mode,
            "n_spatial_blocks": 1,
            "acceptance_rate": st_v2.acceptance_rate,
            "n_blocks_initial": st_v2.n_blocks_initial,
            "n_block_splits": st_v2.n_block_splits,
            "fallback_rate": st_v2.fallback_rate,
            "mean_drift_evals": st_v2.mean_drift_evals_per_path,
            "wall_time_s": round(elapsed, 4),
        })
        if dim == 1:
            mu_36 = case_out["discrete_euler_2pow36"]["mean"]
            var_36 = case_out["discrete_euler_2pow36"]["var"]
            m_v2["mean_z_vs_N2pow36"] = float((np.mean(X_v2[:, 0]) - mu_36) / np.sqrt(var_36 / n_paths))
        case_out["methods"]["Exact_EA3_v2"] = m_v2

    # v3 Block/Coordinate-Split Exact EA3
    sp_v3 = BlockSplitExactDiffusionSampler(sde, max_attempts=32, target_intensity=0.9)
    t0 = time.perf_counter()
    X_v3, st_v3 = sp_v3.sample(x0, T, n_paths, seed=seed + 17)
    elapsed = time.perf_counter() - t0
    m_v3 = evaluate_ou_samples(X_v3, mu_ex, var_ex, e_sq_ex)
    m_v3.update({
        "mode": sp_v3.mode,
        "n_spatial_blocks": st_v3.n_spatial_blocks,
        "max_spatial_block_dim": st_v3.max_spatial_block_dim,
        "acceptance_rate": st_v3.acceptance_rate,
        "n_blocks_initial": st_v3.n_blocks_initial,
        "n_block_splits": st_v3.n_block_splits,
        "fallback_rate": st_v3.fallback_rate,
        "mean_drift_evals": st_v3.mean_drift_evals_per_path,
        "wall_time_s": round(elapsed, 4),
    })
    if dim == 1:
        mu_36 = case_out["discrete_euler_2pow36"]["mean"]
        var_36 = case_out["discrete_euler_2pow36"]["var"]
        m_v3["mean_z_vs_N2pow36"] = float((np.mean(X_v3[:, 0]) - mu_36) / np.sqrt(var_36 / n_paths))
    case_out["methods"]["BlockSplit_EA3_v3"] = m_v3

    # v2 Rhee-Glynn MLMC
    mlmc_v2 = RheeGlynnMLMCSampler(sde.drift, dim=dim, base_steps=8, geom_r=0.35)
    t0 = time.perf_counter()
    res_rg2 = mlmc_v2.estimate_moments(x0, T, n_samples=n_paths, seed=seed + 999)
    elapsed = time.perf_counter() - t0
    case_out["methods"]["RheeGlynn_MLMC_v2"] = _pack_mlmc_metrics(res_rg2, mu_ex, e_sq_ex, elapsed)

    # v3 Antithetic Swapped-Heun Adaptive Rhee-Glynn MLMC
    mlmc_v3 = AntitheticRheeGlynnMLMCSampler(sde.drift, dim=dim, base_steps=4)
    t0 = time.perf_counter()
    res_rg3 = mlmc_v3.estimate_moments(x0, T, n_samples=n_paths, seed=seed + 1999)
    elapsed = time.perf_counter() - t0
    case_out["methods"]["Antithetic_RG_MLMC_v3"] = _pack_mlmc_metrics(res_rg3, mu_ex, e_sq_ex, elapsed)

    _annotate_speedups_and_vr(case_out["methods"])
    return case_out


def run_nonlinear_1d_benchmark(
    n_paths: int = 5000,
    T: float = 1.0,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Run comparison for 1D strong nonlinear asymmetric drift b(x) = -3 tanh(x-1) + 2."""
    sde = make_nonlinear_asymmetric_1d()
    x0 = np.array([0.0], dtype=np.float64)
    ref = solve_fokker_planck_1d_nonlinear(x0=0.0, T=T)
    mu_ref = np.array([ref["mean"]], dtype=np.float64)

    case_out: Dict[str, Any] = {
        "problem": "NonlinearAsym1D_tanh",
        "dim": 1,
        "n_paths": n_paths,
        "T": T,
        "reference_type": "Fokker-Planck Crank-Nicolson (dx=0.01, dt=0.001)",
        "ref_mean": ref["mean"],
        "ref_var": ref["var"],
        "ref_e_sq": ref["e_sq"],
        "methods": {},
    }

    for M in [16, 128, 2048]:
        t0 = time.perf_counter()
        X_em, evals = vectorized_euler_maruyama(sde.drift, x0, T, M, n_paths, seed=seed + M)
        elapsed = time.perf_counter() - t0
        m = evaluate_1d_pde_samples(X_em, ref)
        m.update({
            "acceptance_rate": 1.0,
            "fallback_rate": 0.0,
            "mean_drift_evals": evals,
            "wall_time_s": round(elapsed, 4),
        })
        case_out["methods"][f"Euler_M{M}"] = m

    sp_v2 = ExactGradientDiffusionSampler(sde, max_attempts=32, target_intensity=0.9)
    t0 = time.perf_counter()
    X_ea, st = sp_v2.sample(x0, T, n_paths, seed=seed)
    elapsed = time.perf_counter() - t0
    m_ea = evaluate_1d_pde_samples(X_ea, ref)
    m_ea.update({
        "mode": sp_v2.mode,
        "acceptance_rate": st.acceptance_rate,
        "n_blocks_initial": st.n_blocks_initial,
        "n_block_splits": st.n_block_splits,
        "fallback_rate": st.fallback_rate,
        "mean_drift_evals": st.mean_drift_evals_per_path,
        "wall_time_s": round(elapsed, 4),
    })
    case_out["methods"]["Exact_EA1_v2"] = m_ea

    mlmc_v2 = RheeGlynnMLMCSampler(sde.drift, dim=1, base_steps=8, geom_r=0.35)
    t0 = time.perf_counter()
    res_rg2 = mlmc_v2.estimate_moments(x0, T, n_samples=n_paths, seed=seed + 999)
    elapsed = time.perf_counter() - t0
    case_out["methods"]["RheeGlynn_MLMC_v2"] = _pack_mlmc_metrics(res_rg2, mu_ref, ref["e_sq"], elapsed)

    mlmc_v3 = AntitheticRheeGlynnMLMCSampler(sde.drift, dim=1, base_steps=4)
    t0 = time.perf_counter()
    res_rg3 = mlmc_v3.estimate_moments(x0, T, n_samples=n_paths, seed=seed + 1999)
    elapsed = time.perf_counter() - t0
    case_out["methods"]["Antithetic_RG_MLMC_v3"] = _pack_mlmc_metrics(res_rg3, mu_ref, ref["e_sq"], elapsed)

    _annotate_speedups_and_vr(case_out["methods"])
    return case_out


def run_nongradient_rotational_2d_benchmark(
    n_paths: int = 5000,
    T: float = 1.0,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Verify gradient guard (v2 & v3) + block-separability guard, benchmark MLMC v3."""
    A = np.array([[-2.0, -3.0], [3.0, -2.0]], dtype=np.float64)
    x0 = np.array([2.0, 0.0], dtype=np.float64)

    def drift_rot(x: np.ndarray) -> np.ndarray:
        return x @ A.T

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

    rejected_v2, rejected_v3 = False, False
    reject_msg = ""
    try:
        ExactGradientDiffusionSampler(fake_sde, verify_gradient=True)
    except NonGradientDriftError as exc:
        rejected_v2 = True
        reject_msg = str(exc)

    try:
        BlockSplitExactDiffusionSampler(fake_sde, verify_gradient=True)
    except NonGradientDriftError:
        rejected_v3 = True

    # Also test that fake diagonal blocks on a coupled gradient SDE raise BlockSeparabilityError
    fake_block_rejected = False
    coupled_sde = make_chain_coupled_tanh_sde(dim=4)
    coupled_sde.spatial_blocks = [[0], [1], [2], [3]]  # false claim!
    try:
        BlockSplitExactDiffusionSampler(coupled_sde, verify_gradient=True)
    except BlockSeparabilityError:
        fake_block_rejected = True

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
        "gradient_check_rejected_v2": rejected_v2,
        "gradient_check_rejected_v3": rejected_v3,
        "fake_block_check_rejected_v3": fake_block_rejected,
        "gradient_check_message": reject_msg,
        "exact_mean": mu_ex.tolist(),
        "exact_var_coord": var_ex,
        "exact_e_sq": e_sq_ex,
        "methods": {},
    }

    for M in [16, 128, 2048]:
        t0 = time.perf_counter()
        X_em, evals = vectorized_euler_maruyama(drift_rot, x0, T, M, n_paths, seed=seed + M)
        elapsed = time.perf_counter() - t0
        m = evaluate_ou_samples(X_em, mu_ex, var_ex, e_sq_ex)
        m.update({
            "acceptance_rate": 1.0,
            "fallback_rate": 0.0,
            "mean_drift_evals": evals,
            "wall_time_s": round(elapsed, 4),
        })
        case_out["methods"][f"Euler_M{M}"] = m

    mlmc_v2 = RheeGlynnMLMCSampler(drift_rot, dim=2, base_steps=16, geom_r=0.35)
    t0 = time.perf_counter()
    res_rg2 = mlmc_v2.estimate_moments(x0, T, n_samples=n_paths, seed=seed + 999)
    elapsed = time.perf_counter() - t0
    case_out["methods"]["RheeGlynn_MLMC_v2"] = _pack_mlmc_metrics(res_rg2, mu_ex, e_sq_ex, elapsed)

    mlmc_v3 = AntitheticRheeGlynnMLMCSampler(drift_rot, dim=2, base_steps=6)
    t0 = time.perf_counter()
    res_rg3 = mlmc_v3.estimate_moments(x0, T, n_samples=n_paths, seed=seed + 1999)
    elapsed = time.perf_counter() - t0
    case_out["methods"]["Antithetic_RG_MLMC_v3"] = _pack_mlmc_metrics(res_rg3, mu_ex, e_sq_ex, elapsed)

    _annotate_speedups_and_vr(case_out["methods"])
    return case_out


def run_highdim_nonlinear_benchmark(
    sde: GradientSDE,
    problem_name: str,
    n_paths: int = 5000,
    T: float = 1.0,
    seed: int = 2026,
    run_v2_ea: bool = True,
    ref_paths: int = 40000,
    ref_steps: int = 256,
) -> Dict[str, Any]:
    """Run comparison on a 20D nonlinear coupled tanh potential."""
    dim = sde.dim
    x0 = np.zeros(dim, dtype=np.float64)

    # High-precision weak-order-2 Heun reference (weak error O(ref_steps^-2) ~ 1.5e-5)
    ref_samples = vectorized_heun_reference(sde.drift, x0, T, ref_steps, ref_paths, seed=77777)
    ref_mean = np.mean(ref_samples, axis=0)
    ref_mean_se = np.std(ref_samples, axis=0, ddof=1) / np.sqrt(ref_paths)
    ref_sum_vals = np.sum(ref_samples, axis=1)
    ref_sum_se = float(np.std(ref_sum_vals, ddof=1) / np.sqrt(ref_paths))
    ref_sq_vals = np.sum(ref_samples * ref_samples, axis=1)
    ref_e_sq = float(np.mean(ref_sq_vals))
    ref_sq_se = float(np.std(ref_sq_vals, ddof=1) / np.sqrt(ref_paths))

    case_out: Dict[str, Any] = {
        "problem": problem_name,
        "dim": dim,
        "n_paths": n_paths,
        "T": T,
        "reference_type": f"Stochastic Heun RK2 (M={ref_steps}, n={ref_paths})",
        "ref_e_sq": ref_e_sq,
        "ref_sq_se": ref_sq_se,
        "methods": {},
    }

    for M in [16, 128, 2048]:
        t0 = time.perf_counter()
        X_em, evals = vectorized_euler_maruyama(sde.drift, x0, T, M, n_paths, seed=seed + M)
        elapsed = time.perf_counter() - t0
        m = evaluate_highdim_ref_samples(X_em, ref_samples)
        m.update({
            "acceptance_rate": 1.0,
            "fallback_rate": 0.0,
            "mean_drift_evals": evals,
            "wall_time_s": round(elapsed, 4),
        })
        case_out["methods"][f"Euler_M{M}"] = m

    if run_v2_ea:
        sp_v2 = ExactGradientDiffusionSampler(sde, max_attempts=32, target_intensity=0.9)
        t0 = time.perf_counter()
        X_v2, st_v2 = sp_v2.sample(x0, T, n_paths, seed=seed)
        elapsed = time.perf_counter() - t0
        m_v2 = evaluate_highdim_ref_samples(X_v2, ref_samples)
        m_v2.update({
            "mode": sp_v2.mode,
            "n_spatial_blocks": 1,
            "acceptance_rate": st_v2.acceptance_rate,
            "n_blocks_initial": st_v2.n_blocks_initial,
            "n_block_splits": st_v2.n_block_splits,
            "fallback_rate": st_v2.fallback_rate,
            "mean_drift_evals": st_v2.mean_drift_evals_per_path,
            "wall_time_s": round(elapsed, 4),
        })
        case_out["methods"]["Exact_EA1_v2"] = m_v2

    sp_v3 = BlockSplitExactDiffusionSampler(sde, max_attempts=32, target_intensity=0.9)
    t0 = time.perf_counter()
    X_v3, st_v3 = sp_v3.sample(x0, T, n_paths, seed=seed + 17)
    elapsed = time.perf_counter() - t0
    m_v3 = evaluate_highdim_ref_samples(X_v3, ref_samples)
    m_v3.update({
        "mode": sp_v3.mode,
        "n_spatial_blocks": st_v3.n_spatial_blocks,
        "max_spatial_block_dim": st_v3.max_spatial_block_dim,
        "acceptance_rate": st_v3.acceptance_rate,
        "n_blocks_initial": st_v3.n_blocks_initial,
        "n_block_splits": st_v3.n_block_splits,
        "fallback_rate": st_v3.fallback_rate,
        "mean_drift_evals": st_v3.mean_drift_evals_per_path,
        "wall_time_s": round(elapsed, 4),
    })
    case_out["methods"]["BlockSplit_EA1_v3"] = m_v3

    mlmc_v2 = RheeGlynnMLMCSampler(sde.drift, dim=dim, base_steps=8, geom_r=0.35)
    t0 = time.perf_counter()
    res_rg2 = mlmc_v2.estimate_moments(x0, T, n_samples=n_paths, seed=seed + 999)
    elapsed = time.perf_counter() - t0
    case_out["methods"]["RheeGlynn_MLMC_v2"] = _pack_mlmc_metrics(
        res_rg2, ref_mean, ref_e_sq, elapsed, ref_mean_se=ref_mean_se, ref_sum_se=ref_sum_se, ref_sq_se=ref_sq_se
    )

    mlmc_v3 = AntitheticRheeGlynnMLMCSampler(sde.drift, dim=dim, base_steps=4)
    t0 = time.perf_counter()
    res_rg3 = mlmc_v3.estimate_moments(x0, T, n_samples=n_paths, seed=seed + 1999)
    elapsed = time.perf_counter() - t0
    case_out["methods"]["Antithetic_RG_MLMC_v3"] = _pack_mlmc_metrics(
        res_rg3, ref_mean, ref_e_sq, elapsed, ref_mean_se=ref_mean_se, ref_sum_se=ref_sum_se, ref_sq_se=ref_sq_se
    )

    _annotate_speedups_and_vr(case_out["methods"])
    return case_out


# ---------------------------------------------------------------------------
# Hard Adversarial Regression Assertions (v3)
# ---------------------------------------------------------------------------

def run_adversarial_assertions(results: Dict[str, Any]) -> None:
    """Enforce strict statistical, structural, and performance regression assertions."""
    # 1. All OU benchmarks: BlockSplit_EA3_v3 and MLMC v3
    for key in ["OU_1D", "OU_10D", "OU_20D", "OU_50D"]:
        methods = results[key]["methods"]
        ea3 = methods["BlockSplit_EA3_v3"]
        assert abs(ea3["mean_z"]) < 3.0, f"{key} BlockSplit_EA3_v3 |z|>=3: {ea3['mean_z']}"
        assert ea3["ks_p"] > 0.01, f"{key} BlockSplit_EA3_v3 KS p<=0.01: {ea3['ks_p']}"
        assert ea3["fallback_rate"] == 0.0, f"{key} BlockSplit_EA3_v3 nonzero fallback!"
        if key == "OU_1D":
            assert abs(ea3["mean_z_vs_N2pow36"]) < 3.0, "OU_1D v3 failed vs N=2^36"

        if "Exact_EA3_v2" in methods:
            ea2 = methods["Exact_EA3_v2"]
            assert abs(ea2["mean_z"]) < 3.0, f"{key} Exact_EA3_v2 |z|>=3"
            assert ea2["ks_p"] > 0.01, f"{key} Exact_EA3_v2 KS p<=0.01"
            assert ea2["fallback_rate"] == 0.0, f"{key} Exact_EA3_v2 nonzero fallback!"

        rg3 = methods["Antithetic_RG_MLMC_v3"]
        assert abs(rg3["mean_z"]) < 3.0, f"{key} Antithetic_RG_MLMC_v3 |z|>=3: {rg3['mean_z']}"
        assert rg3["fallback_rate"] == 0.0, f"{key} Antithetic_RG_MLMC_v3 nonzero fallback!"
        assert rg3["var_reduction_sq_vs_v2"] > 2.0, (
            f"{key} Antithetic_RG_MLMC_v3 failed variance reduction > 2x: {rg3['var_reduction_sq_vs_v2']}"
        )

    # 2. High-dim OU speedup assertions
    ou20 = results["OU_20D"]["methods"]
    assert ou20["BlockSplit_EA3_v3"]["speedup_vs_v2"] > 5.0, (
        f"OU_20D BlockSplit_EA3_v3 speedup vs v2 too low: {ou20['BlockSplit_EA3_v3']['speedup_vs_v2']}"
    )
    assert ou20["BlockSplit_EA3_v3"]["wall_time_s"] < ou20["Euler_M2048"]["wall_time_s"], (
        "OU_20D BlockSplit_EA3_v3 must beat Euler_M2048 wall time!"
    )

    # 3. 1D Nonlinear asymmetric potential
    nl = results["NonlinearAsym1D_tanh"]["methods"]
    assert abs(nl["Exact_EA1_v2"]["mean_z"]) < 3.0
    assert nl["Exact_EA1_v2"]["ks_p"] > 0.01
    assert nl["Exact_EA1_v2"]["fallback_rate"] == 0.0
    assert abs(nl["Antithetic_RG_MLMC_v3"]["mean_z"]) < 3.0
    assert nl["Antithetic_RG_MLMC_v3"]["fallback_rate"] == 0.0
    assert nl["Antithetic_RG_MLMC_v3"]["var_reduction_sq_vs_v2"] > 1.5

    # 4. 2D Non-gradient rotational OU + guards
    rot = results["NonGradient_RotationalOU_2D"]
    assert rot["gradient_check_rejected_v2"] is True, "v2 failed to reject non-gradient drift!"
    assert rot["gradient_check_rejected_v3"] is True, "v3 failed to reject non-gradient drift!"
    assert rot["fake_block_check_rejected_v3"] is True, "v3 failed to reject fake spatial blocks!"
    rg3_rot = rot["methods"]["Antithetic_RG_MLMC_v3"]
    assert abs(rg3_rot["mean_z"]) < 3.0
    assert rg3_rot["fallback_rate"] == 0.0
    assert rg3_rot["var_reduction_sq_vs_v2"] > 2.0

    # 5. 20D Nonlinear Coupled Potentials (Block-coupled & Non-separable Chain-coupled)
    for key, exp_blocks in [("BlockCoupled20D_tanh", 10), ("ChainCoupled20D_tanh", 1)]:
        methods = results[key]["methods"]
        ea3 = methods["BlockSplit_EA1_v3"]
        assert ea3["n_spatial_blocks"] == exp_blocks, (
            f"{key} expected {exp_blocks} spatial blocks, got {ea3['n_spatial_blocks']}"
        )
        assert abs(ea3["mean_z"]) < 3.0, f"{key} BlockSplit_EA1_v3 |z|>=3: {ea3['mean_z']}"
        assert ea3["ks_p"] > 0.01, f"{key} BlockSplit_EA1_v3 KS p<=0.01: {ea3['ks_p']}"
        assert ea3["fallback_rate"] == 0.0
        rg3 = methods["Antithetic_RG_MLMC_v3"]
        assert abs(rg3["mean_z"]) < 3.0, f"{key} Antithetic_RG_MLMC_v3 |z|>=3: {rg3['mean_z']}"
        assert rg3["fallback_rate"] == 0.0
        assert rg3["var_reduction_sq_vs_v2"] > 2.0


def main() -> None:
    n_paths = 5000
    all_results: Dict[str, Any] = {}

    print("=== [1/8] 1D Linear OU (n=5000) ===")
    all_results["OU_1D"] = run_ou_benchmark(dim=1, n_paths=n_paths, run_v2_ea=True)

    print("=== [2/8] 1D Strong Nonlinear Asymmetric Potential (n=5000) ===")
    all_results["NonlinearAsym1D_tanh"] = run_nonlinear_1d_benchmark(n_paths=n_paths)

    print("=== [3/8] 2D Non-Gradient Rotational OU + Guards (n=5000) ===")
    all_results["NonGradient_RotationalOU_2D"] = run_nongradient_rotational_2d_benchmark(
        n_paths=n_paths
    )

    print("=== [4/8] 10D Linear OU (n=5000) ===")
    all_results["OU_10D"] = run_ou_benchmark(dim=10, n_paths=n_paths, run_v2_ea=True)

    print("=== [5/8] 20D Linear OU (n=5000) ===")
    all_results["OU_20D"] = run_ou_benchmark(dim=20, n_paths=n_paths, run_v2_ea=True)

    print("=== [6/8] 50D Linear OU (n=5000, skipping O(d^2) v2 EA3) ===")
    all_results["OU_50D"] = run_ou_benchmark(dim=50, n_paths=n_paths, run_v2_ea=False)

    print("=== [7/8] 20D Block-Coupled Nonlinear tanh Potential (10x2D blocks, n=5000) ===")
    all_results["BlockCoupled20D_tanh"] = run_highdim_nonlinear_benchmark(
        make_block_coupled_tanh_sde(10),
        problem_name="BlockCoupled20D_tanh",
        n_paths=n_paths,
        run_v2_ea=True,
    )

    print("=== [8/8] 20D Chain-Coupled Non-Separable Nonlinear tanh Potential (n=5000) ===")
    all_results["ChainCoupled20D_tanh"] = run_highdim_nonlinear_benchmark(
        make_chain_coupled_tanh_sde(20),
        problem_name="ChainCoupled20D_tanh",
        n_paths=n_paths,
        run_v2_ea=False,  # identical to Full_EA1 since non-separable (1 block)
    )

    print("=== Running v3 Adversarial Hard Assertions ===")
    run_adversarial_assertions(all_results)
    print("ALL v3 ADVERSARIAL ASSERTIONS PASSED!")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"Saved results to {out_path}")

    for prob, data in all_results.items():
        print(f"\n--- {prob} ---")
        for mname, m in data["methods"].items():
            vr = f"{m['var_ratio']:.4f}" if m.get("var_ratio") is not None else "N/A"
            ksp = f"{m['ks_p']:.4f}" if m.get("ks_p") is not None else "N/A"
            sp2 = f"{m['speedup_vs_v2']:.2f}x" if "speedup_vs_v2" in m else "-"
            spe = f"{m['speedup_vs_euler2048']:.2f}x" if "speedup_vs_euler2048" in m else "-"
            vred = f"VR_sq={m['var_reduction_sq_vs_v2']:.1f}x" if "var_reduction_sq_vs_v2" in m else ""
            print(
                f"  {mname:22s} | z={m['mean_z']:+6.2f} | var_r={vr:6s} | "
                f"KS_p={ksp:6s} | fb={m['fallback_rate']:.1f} | "
                f"evals={m['mean_drift_evals']:7.2f} | t={m['wall_time_s']:6.3f}s | "
                f"vs_v2={sp2:6s} | vs_E2048={spe:7s} {vred}"
            )


if __name__ == "__main__":
    main()
