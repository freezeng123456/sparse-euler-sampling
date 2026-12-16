"""
v4.1 Red-Team Counterexample Tests & Head-to-Head Benchmark vs. v3.

Run with single-thread BLAS:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python3 benchmark.py
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, Tuple

import numpy as np
from scipy.linalg import expm
from scipy.special import ndtr
from scipy.stats import kstest, norm

from improved_algo import (
    AntitheticMilsteinRG,
    ExactLinearGaussianSampler,
    KernelSmoothedPAVASampler,
    SDEProblem,
    VectorizedStratifiedEA1_ChainTanh,
    VectorizedStratifiedEA3_OU,
    route_sde_strategy,
)


# =============================================================================
# Problem Constructors & Exact Reference Oracles
# =============================================================================

def make_tridiag_ou_matrix(d: int, diag: float = 2.0, off: float = -0.5) -> np.ndarray:
    A = np.diag(np.full(d, diag, dtype=np.float64))
    if d > 1:
        A += np.diag(np.full(d - 1, off, dtype=np.float64), k=1)
        A += np.diag(np.full(d - 1, off, dtype=np.float64), k=-1)
    return A


def make_clark_cameron_sde(T: float = 1.0) -> SDEProblem:
    """2D Clark-Cameron SDE: dX_1 = dW_1, dX_2 = X_1 dW_2, X_0 = (0, 0)."""

    def drift(x: np.ndarray) -> np.ndarray:
        return np.zeros_like(x)

    def diffusion(x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        sig = np.zeros((n, 2, 2), dtype=np.float64)
        sig[:, 0, 0] = 1.0
        sig[:, 1, 1] = x[:, 0]
        return sig

    return SDEProblem(
        name="ClarkCameron_2D",
        dim=2,
        noise_dim=2,
        x0=np.zeros(2, dtype=np.float64),
        T=T,
        drift=drift,
        diffusion=diffusion,
        is_additive=False,
        is_linear_gaussian=False,
        is_gradient=False,
    )


def clark_cameron_exact_reference(
    grid: np.ndarray,
    h_smooth: float = 0.10,
    n_kl_samples: int = 120000,
    n_modes: int = 120,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    High-precision reference for 2D Clark-Cameron X_{2,1} | W_1 ~ N(0, V),
    where V = int_0^1 W_{1,s}^2 ds = sum_{k=1}^infty Z_k^2 / ((k - 0.5)*pi)^2.
    """
    rng = np.random.default_rng(seed)
    k = np.arange(1, n_modes + 1, dtype=np.float64)
    lam = 1.0 / (((k - 0.5) * math.pi) ** 2)
    tail_mean = 0.5 - float(np.sum(lam))
    z = rng.standard_normal((n_kl_samples, n_modes))
    V = (z * z) @ lam + tail_mean
    std_v = np.sqrt(V)

    call_k0 = float(np.mean(std_v / math.sqrt(2.0 * math.pi)))
    k05 = 0.5
    d05 = k05 / std_v
    call_k05 = float(np.mean(std_v * norm.pdf(d05) - k05 * (1.0 - ndtr(d05))))

    cdf_x05 = float(np.mean(ndtr(0.5 / std_v)))
    raw_cdf_grid = np.array([float(np.mean(ndtr(x / std_v))) for x in grid])

    std_vh = np.sqrt(V + h_smooth * h_smooth)
    smooth_cdf_grid = np.array([float(np.mean(ndtr(x / std_vh))) for x in grid])

    return {
        "call_K0": call_k0,
        "call_K05": call_k05,
        "cdf_at_05": cdf_x05,
        "raw_cdf_grid": raw_cdf_grid,
        "smooth_cdf_grid": smooth_cdf_grid,
        "exact_var_X2": 0.5,
    }


def make_chain_tanh_sde(d: int = 20, lam: float = 0.5, T: float = 1.0) -> Tuple[SDEProblem, VectorizedStratifiedEA1_ChainTanh]:
    ea1 = VectorizedStratifiedEA1_ChainTanh(d=d, lam=lam)
    adj = make_tridiag_ou_matrix(d, diag=1.0, off=1.0)

    def diffusion(x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        return np.broadcast_to(np.eye(d, dtype=np.float64)[None, :, :], (n, d, d)).copy()

    sde = SDEProblem(
        name="ChainCoupled20D_tanh",
        dim=d,
        noise_dim=d,
        x0=np.zeros(d, dtype=np.float64),
        T=T,
        drift=ea1.drift,
        diffusion=diffusion,
        is_additive=True,
        is_linear_gaussian=False,
        coupling_matrix=adj,
        is_gradient=True,
    )
    return sde, ea1


def make_rotational_ou_2d(T: float = 1.0) -> SDEProblem:
    A = np.array([[1.0, -2.0], [2.0, 1.0]], dtype=np.float64)

    def drift(x: np.ndarray) -> np.ndarray:
        return -(x @ A.T)

    def diffusion(x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        return np.broadcast_to(np.eye(2, dtype=np.float64)[None, :, :], (n, 2, 2)).copy()

    return SDEProblem(
        name="NonGradient_RotationalOU_2D",
        dim=2,
        noise_dim=2,
        x0=np.array([1.0, 0.0], dtype=np.float64),
        T=T,
        drift=drift,
        diffusion=diffusion,
        is_additive=True,
        is_linear_gaussian=True,
        linear_A=A,
        linear_Sigma=np.eye(2, dtype=np.float64),
        coupling_matrix=A,
        is_gradient=False,
    )


# =============================================================================
# Red-Team & Benchmark Runners
# =============================================================================

def run_redteam_1_tridiag_ou(n_samples: int = 5000, T: float = 1.0) -> Dict[str, Any]:
    print("=== Red-Team 1: Tridiagonal Coupled Gaussian OU (d=10, 20) ===")
    out: Dict[str, Any] = {}
    for d in (10, 20):
        rng = np.random.default_rng(1000 + d)
        A = make_tridiag_ou_matrix(d, diag=2.0, off=-0.5)
        x0 = np.zeros(d, dtype=np.float64)

        exact_cov_analytic = 0.5 * np.linalg.solve(A, np.eye(d) - expm(-2.0 * A * T))
        exact_cov_analytic = 0.5 * (exact_cov_analytic + exact_cov_analytic.T)

        lin_sampler = ExactLinearGaussianSampler(A=A)
        mean_vl, cov_vl = lin_sampler.exact_moments(x0, T)
        assert np.allclose(cov_vl, exact_cov_analytic, atol=1e-12), "Van Loan mismatch!"

        samples_lin, stats_lin = lin_sampler.sample(x0, T, n_samples, rng)
        assert np.all(np.isfinite(samples_lin)), "NaN/Inf in linear Gaussian samples"
        emp_mean_lin = np.mean(samples_lin, axis=0)
        emp_cov_lin = np.cov(samples_lin, rowvar=False)
        ks_lin = kstest(samples_lin[:, 0], "norm", args=(0.0, math.sqrt(exact_cov_analytic[0, 0])))

        ea3 = VectorizedStratifiedEA3_OU(A=A)
        samples_ea3, stats_ea3 = ea3.sample(x0, T, n_samples, rng)
        assert np.all(np.isfinite(samples_ea3)), "NaN/Inf in EA3 samples"
        emp_mean_ea3 = np.mean(samples_ea3, axis=0)
        emp_cov_ea3 = np.cov(samples_ea3, rowvar=False)
        ks_ea3 = kstest(samples_ea3[:, 0], "norm", args=(0.0, math.sqrt(exact_cov_analytic[0, 0])))

        mean_err_lin = float(np.max(np.abs(emp_mean_lin - mean_vl)))
        var_err_lin = float(np.max(np.abs(np.diag(emp_cov_lin) - np.diag(exact_cov_analytic))))
        cov_frob_lin = float(np.linalg.norm(emp_cov_lin - exact_cov_analytic, ord="fro") / d)

        mean_err_ea3 = float(np.max(np.abs(emp_mean_ea3 - mean_vl)))
        var_err_ea3 = float(np.max(np.abs(np.diag(emp_cov_ea3) - np.diag(exact_cov_analytic))))
        cov_frob_ea3 = float(np.linalg.norm(emp_cov_ea3 - exact_cov_analytic, ord="fro") / d)

        assert mean_err_lin < 0.04, f"Linear OU d={d} mean err too high: {mean_err_lin}"
        assert var_err_lin < 0.04, f"Linear OU d={d} var err too high: {var_err_lin}"
        assert ks_lin.pvalue > 0.01, f"Linear OU d={d} KS failed: p={ks_lin.pvalue}"

        assert mean_err_ea3 < 0.04, f"EA3 OU d={d} mean err too high: {mean_err_ea3}"
        assert var_err_ea3 < 0.04, f"EA3 OU d={d} var err too high: {var_err_ea3}"
        assert ks_ea3.pvalue > 0.01, f"EA3 OU d={d} KS failed: p={ks_ea3.pvalue}"

        out[f"d{d}"] = {
            "dim": d,
            "exact_router": {
                "wall_time_s": round(stats_lin["wall_time_s"], 5),
                "acceptance_rate": 1.0,
                "max_mean_err": round(mean_err_lin, 5),
                "max_var_err": round(var_err_lin, 5),
                "cov_frob_per_d": round(cov_frob_lin, 5),
                "ks_stat_x0": round(float(ks_lin.statistic), 5),
                "ks_pvalue_x0": round(float(ks_lin.pvalue), 5),
            },
            "forced_stratified_ea3": {
                "wall_time_s": round(stats_ea3["wall_time_s"], 5),
                "num_blocks": int(stats_ea3["num_blocks"]),
                "max_block_dim": int(stats_ea3["max_block_dim"]),
                "n_steps": int(stats_ea3["n_steps"]),
                "mean_step_acceptance_rate": round(stats_ea3["mean_step_acceptance_rate"], 5),
                "phi_evals_per_sample": round(stats_ea3["phi_evals_per_sample"], 2),
                "max_mean_err": round(mean_err_ea3, 5),
                "max_var_err": round(var_err_ea3, 5),
                "cov_frob_per_d": round(cov_frob_ea3, 5),
                "ks_stat_x0": round(float(ks_ea3.statistic), 5),
                "ks_pvalue_x0": round(float(ks_ea3.pvalue), 5),
            },
            "passed": True,
        }
        print(
            f"  d={d}: ExactRouter {stats_lin['wall_time_s']:.4f}s (KS p={ks_lin.pvalue:.3f}) | "
            f"ForcedEA3 {stats_ea3['wall_time_s']:.4f}s, steps={int(stats_ea3['n_steps'])}, "
            f"step_acc={stats_ea3['mean_step_acceptance_rate']:.3f}, KS p={ks_ea3.pvalue:.3f}"
        )
    return out


def run_redteam_2_clark_cameron(n_samples: int = 5000, T: float = 1.0) -> Dict[str, Any]:
    print("=== Red-Team 2: 2D Clark-Cameron SDE (Call, Discontinuous Indicator, Smoothed PAVA) ===")
    sde = make_clark_cameron_sde(T=T)
    grid = np.linspace(-4.0, 4.0, 81)
    h_smooth = 0.15
    ref = clark_cameron_exact_reference(grid, h_smooth=h_smooth)
    rg = AntitheticMilsteinRG(base_steps=4, fd_delta=1e-4, gamma=1.0, min_beta_margin=0.25)

    rng_c0 = np.random.default_rng(2001)
    est_c0, se_c0, diag_c0 = rg.estimate(
        sde, lambda x: np.maximum(x[:, 1], 0.0), n_samples=n_samples, rng=rng_c0, n_pilot=800
    )
    assert np.isfinite(est_c0) and np.isfinite(se_c0)
    assert diag_c0.guard_passed, f"Call K=0 guard unexpectedly failed: beta={diag_c0.beta_hat}"
    assert diag_c0.beta_hat > diag_c0.gamma + 0.25
    assert math.isclose(diag_c0.alpha, 0.5 * (diag_c0.gamma + diag_c0.beta_hat), rel_tol=1e-12)
    z_c0 = abs(float(est_c0) - ref["call_K0"]) / float(se_c0)
    assert z_c0 < 3.5, f"Call K=0 biased: est={est_c0}, ref={ref['call_K0']}, z={z_c0}"

    rng_c05 = np.random.default_rng(2002)
    est_c05, se_c05, diag_c05 = rg.estimate(
        sde, lambda x: np.maximum(x[:, 1] - 0.5, 0.0), n_samples=n_samples, rng=rng_c05, n_pilot=800
    )
    assert np.isfinite(est_c05) and np.isfinite(se_c05)
    assert diag_c05.guard_passed, f"Call K=0.5 guard unexpectedly failed: beta={diag_c05.beta_hat}"
    assert diag_c05.beta_hat > diag_c05.gamma + 0.25
    assert math.isclose(diag_c05.alpha, 0.5 * (diag_c05.gamma + diag_c05.beta_hat), rel_tol=1e-12)
    z_c05 = abs(float(est_c05) - ref["call_K05"]) / float(se_c05)
    assert z_c05 < 3.5, f"Call K=0.5 biased: est={est_c05}, ref={ref['call_K05']}, z={z_c05}"

    rng_ind = np.random.default_rng(2003)
    est_ind, se_ind, diag_ind = rg.estimate(
        sde, lambda x: (x[:, 1] <= 0.5).astype(np.float64), n_samples=n_samples, rng=rng_ind, n_pilot=1000
    )
    assert np.isfinite(est_ind) and np.isfinite(se_ind)
    assert not diag_ind.guard_passed, (
        f"Discontinuous indicator MUST trigger RG guard! Got beta_hat={diag_ind.beta_hat}"
    )
    assert diag_ind.method_used == "Truncated_MLMC_Fallback"
    assert abs(float(est_ind) - ref["cdf_at_05"]) < 0.04, (
        f"Fallback indicator estimate inaccurate: {est_ind} vs {ref['cdf_at_05']}"
    )

    rng_pava = np.random.default_rng(2004)
    pava_sampler = KernelSmoothedPAVASampler(bandwidth=h_smooth, rg_estimator=rg)
    iso_cdf, cdf_se, samples_x2, diag_pava = pava_sampler.estimate_cdf_and_sample(
        sde, coord_idx=1, grid=grid, n_rg_samples=n_samples, n_out_samples=n_samples,
        rng=rng_pava, n_pilot=800,
    )
    assert np.all(np.isfinite(iso_cdf)) and np.all(np.isfinite(samples_x2))
    assert diag_pava.guard_passed, f"Smoothed CDF guard failed: beta_hat={diag_pava.beta_hat}"
    assert diag_pava.beta_hat > diag_pava.gamma + 0.25
    assert math.isclose(diag_pava.alpha, 0.5 * (diag_pava.gamma + diag_pava.beta_hat), rel_tol=1e-12)
    assert np.all(np.diff(iso_cdf) >= -1e-12), "PAVA CDF is not monotone non-decreasing!"

    max_err_vs_smooth = float(np.max(np.abs(iso_cdf - ref["smooth_cdf_grid"])))
    max_err_vs_raw = float(np.max(np.abs(iso_cdf - ref["raw_cdf_grid"])))
    assert max_err_vs_smooth < 0.035, f"PAVA CDF vs exact smoothed CDF error too large: {max_err_vs_smooth}"
    emp_var_pava = float(np.var(samples_x2, ddof=1))
    emp_mean_pava = float(np.mean(samples_x2))
    assert abs(emp_mean_pava) < 0.06, f"PAVA sample mean biased: {emp_mean_pava}"

    print(
        f"  Call K=0.0: est={float(est_c0):.5f} +/- {float(se_c0):.5f} (ref={ref['call_K0']:.5f}, z={z_c0:.2f}), "
        f"beta={diag_c0.beta_hat:.2f}, alpha={diag_c0.alpha:.2f}, t={diag_c0.wall_time_s:.3f}s"
    )
    print(
        f"  Call K=0.5: est={float(est_c05):.5f} +/- {float(se_c05):.5f} (ref={ref['call_K05']:.5f}, z={z_c05:.2f}), "
        f"beta={diag_c05.beta_hat:.2f}, alpha={diag_c05.alpha:.2f}, t={diag_c05.wall_time_s:.3f}s"
    )
    print(
        f"  Raw Indicator (1_{{X2<=0.5}}): guard_passed={diag_ind.guard_passed} "
        f"(beta={diag_ind.beta_hat:.2f} <= 1.25 -> {diag_ind.method_used}), "
        f"est={float(est_ind):.5f} +/- {float(se_ind):.5f} (ref={ref['cdf_at_05']:.5f}), t={diag_ind.wall_time_s:.3f}s"
    )
    print(
        f"  Module C Kernel-PAVA (h={h_smooth}): guard_passed={diag_pava.guard_passed} "
        f"(beta={diag_pava.beta_hat:.2f}, alpha={diag_pava.alpha:.2f}), "
        f"max_err_smooth={max_err_vs_smooth:.4f}, max_err_raw={max_err_vs_raw:.4f}, "
        f"sample_var={emp_var_pava:.4f} (exact+h^2={0.5 + h_smooth*h_smooth:.4f}), t={diag_pava.wall_time_s:.3f}s"
    )

    return {
        "call_K0": {
            "estimate": round(float(est_c0), 6),
            "std_error": round(float(se_c0), 6),
            "reference": round(ref["call_K0"], 6),
            "z_score": round(z_c0, 3),
            "beta_hat": round(diag_c0.beta_hat, 4),
            "gamma": diag_c0.gamma,
            "alpha": round(diag_c0.alpha, 4),
            "guard_passed": diag_c0.guard_passed,
            "method_used": diag_c0.method_used,
            "wall_time_s": round(diag_c0.wall_time_s, 4),
        },
        "call_K05": {
            "estimate": round(float(est_c05), 6),
            "std_error": round(float(se_c05), 6),
            "reference": round(ref["call_K05"], 6),
            "z_score": round(z_c05, 3),
            "beta_hat": round(diag_c05.beta_hat, 4),
            "gamma": diag_c05.gamma,
            "alpha": round(diag_c05.alpha, 4),
            "guard_passed": diag_c05.guard_passed,
            "method_used": diag_c05.method_used,
            "wall_time_s": round(diag_c05.wall_time_s, 4),
        },
        "raw_indicator_guard_test": {
            "estimate": round(float(est_ind), 6),
            "std_error": round(float(se_ind), 6),
            "reference": round(ref["cdf_at_05"], 6),
            "beta_hat": round(diag_ind.beta_hat, 4),
            "gamma": diag_ind.gamma,
            "alpha_if_unbounded": round(diag_ind.alpha, 4),
            "guard_passed": diag_ind.guard_passed,
            "method_used": diag_ind.method_used,
            "wall_time_s": round(diag_ind.wall_time_s, 4),
        },
        "module_c_kernel_pava": {
            "bandwidth": h_smooth,
            "beta_hat": round(diag_pava.beta_hat, 4),
            "gamma": diag_pava.gamma,
            "alpha": round(diag_pava.alpha, 4),
            "guard_passed": diag_pava.guard_passed,
            "method_used": diag_pava.method_used,
            "monotone_verified": True,
            "max_cdf_err_vs_exact_smooth": round(max_err_vs_smooth, 5),
            "max_cdf_err_vs_exact_raw": round(max_err_vs_raw, 5),
            "sample_mean": round(emp_mean_pava, 5),
            "sample_var": round(emp_var_pava, 5),
            "target_smooth_var": round(0.5 + h_smooth * h_smooth, 5),
            "wall_time_s": round(diag_pava.wall_time_s, 4),
        },
        "passed": True,
    }


def run_v3_head_to_head_benchmarks(n_samples: int = 5000, T: float = 1.0) -> Dict[str, Any]:
    print("=== Head-to-Head Benchmarks vs. v3 (n=5000, T=1.0) ===")
    results: Dict[str, Any] = {}

    rng = np.random.default_rng(3001)
    A_ou20 = np.eye(20, dtype=np.float64)
    x0_20 = np.zeros(20, dtype=np.float64)
    exact_var_ou = 0.5 * (1.0 - math.exp(-2.0 * T))

    ea3_ou20 = VectorizedStratifiedEA3_OU(A=A_ou20)
    samp_ea3, st_ea3 = ea3_ou20.sample(x0_20, T, n_samples, rng)
    assert np.all(np.isfinite(samp_ea3))
    ks_ou20_ea3 = kstest(samp_ea3[:, 0], "norm", args=(0.0, math.sqrt(exact_var_ou)))
    assert ks_ou20_ea3.pvalue > 0.01

    lin_ou20 = ExactLinearGaussianSampler(A=A_ou20)
    samp_lin, st_lin = lin_ou20.sample(x0_20, T, n_samples, rng)
    ks_ou20_lin = kstest(samp_lin[:, 0], "norm", args=(0.0, math.sqrt(exact_var_ou)))
    assert ks_ou20_lin.pvalue > 0.01

    results["OU_20D"] = {
        "v3_BlockSplit_EA3_wall_s": 1.921,
        "v3_drift_calls_per_sample": 13.4,
        "v4_VectorizedBlockSplit_EA3": {
            "wall_time_s": round(st_ea3["wall_time_s"], 5),
            "speedup_vs_v3": round(1.921 / max(st_ea3["wall_time_s"], 1e-6), 2),
            "num_blocks": int(st_ea3["num_blocks"]),
            "phi_evals_per_sample": round(st_ea3["phi_evals_per_sample"], 2),
            "max_var_err": round(float(np.max(np.abs(np.var(samp_ea3, axis=0, ddof=1) - exact_var_ou))), 5),
            "ks_pvalue_x0": round(float(ks_ou20_ea3.pvalue), 5),
        },
        "v4_ExactLinearRouter": {
            "wall_time_s": round(st_lin["wall_time_s"], 5),
            "speedup_vs_v3": round(1.921 / max(st_lin["wall_time_s"], 1e-6), 1),
            "max_var_err": round(float(np.max(np.abs(np.var(samp_lin, axis=0, ddof=1) - exact_var_ou))), 5),
            "ks_pvalue_x0": round(float(ks_ou20_lin.pvalue), 5),
        },
    }
    print(
        f"  OU_20D: v3=1.921s | v4 BlockSplitEA3={st_ea3['wall_time_s']:.4f}s "
        f"({results['OU_20D']['v4_VectorizedBlockSplit_EA3']['speedup_vs_v3']}x) | "
        f"v4 ExactLinearRouter={st_lin['wall_time_s']:.4f}s"
    )

    rng = np.random.default_rng(3002)
    sde_chain, ea1_chain = make_chain_tanh_sde(d=20, lam=0.5, T=T)
    routed_chain = route_sde_strategy(sde_chain, max_ea_block_dim=4)
    assert routed_chain == "AntitheticMilsteinRG", f"Expected auto-route to RG, got {routed_chain}"

    samp_chain, st_chain_ea1 = ea1_chain.sample(sde_chain.x0, T, n_samples, rng)
    assert np.all(np.isfinite(samp_chain))
    ea1_norm2_mean = float(np.mean(np.mean(samp_chain * samp_chain, axis=1)))
    ea1_norm2_se = float(np.std(np.mean(samp_chain * samp_chain, axis=1), ddof=1) / math.sqrt(n_samples))

    rg = AntitheticMilsteinRG(base_steps=4, fd_delta=1e-4, gamma=1.0, min_beta_margin=0.25)
    est_chain_rg, se_chain_rg, diag_chain_rg = rg.estimate(
        sde_chain, lambda x: np.mean(x * x, axis=1), n_samples=n_samples, rng=rng, n_pilot=500
    )
    assert diag_chain_rg.guard_passed
    z_chain = abs(float(est_chain_rg) - ea1_norm2_mean) / math.hypot(float(se_chain_rg), ea1_norm2_se)
    assert z_chain < 3.5, f"ChainCoupled20D EA1 vs RG mismatch: {ea1_norm2_mean} vs {est_chain_rg} (z={z_chain})"

    results["ChainCoupled20D_tanh"] = {
        "v3_BlockSplit_EA3_wall_s": 2.723,
        "v3_drift_calls_per_sample": 413.03,
        "v4_auto_routed_strategy": routed_chain,
        "v4_Forced_VectorizedEA1": {
            "wall_time_s": round(st_chain_ea1["wall_time_s"], 5),
            "speedup_vs_v3": round(2.723 / max(st_chain_ea1["wall_time_s"], 1e-6), 2),
            "n_steps": int(st_chain_ea1["n_steps"]),
            "mean_step_acceptance_rate": round(st_chain_ea1["mean_step_acceptance_rate"], 5),
            "drift_evals_per_sample": round(st_chain_ea1["drift_evals_per_sample"], 2),
            "E_mean_sq_norm": round(ea1_norm2_mean, 5),
            "E_mean_sq_norm_se": round(ea1_norm2_se, 5),
        },
        "v4_AutoRouted_AntitheticRG": {
            "wall_time_s": round(diag_chain_rg.wall_time_s, 5),
            "speedup_vs_v3": round(2.723 / max(diag_chain_rg.wall_time_s, 1e-6), 2),
            "beta_hat": round(diag_chain_rg.beta_hat, 4),
            "alpha": round(diag_chain_rg.alpha, 4),
            "guard_passed": diag_chain_rg.guard_passed,
            "E_mean_sq_norm": round(float(est_chain_rg), 5),
            "E_mean_sq_norm_se": round(float(se_chain_rg), 5),
            "z_diff_vs_exact_ea1": round(z_chain, 3),
        },
    }
    print(
        f"  ChainCoupled20D_tanh: v3=2.723s (413.0 calls) | "
        f"v4 ForcedEA1={st_chain_ea1['wall_time_s']:.4f}s ({st_chain_ea1['drift_evals_per_sample']:.1f} calls) | "
        f"v4 AutoRoute-RG={diag_chain_rg.wall_time_s:.4f}s (z_vs_EA1={z_chain:.2f})"
    )

    rng = np.random.default_rng(3003)
    sde_rot = make_rotational_ou_2d(T=T)
    routed_rot = route_sde_strategy(sde_rot)
    assert routed_rot == "ExactLinearGaussianRouter"

    lin_rot = ExactLinearGaussianSampler(A=sde_rot.linear_A)
    mean_rot, cov_rot = lin_rot.exact_moments(sde_rot.x0, T)
    exact_e_norm2 = float(np.sum(mean_rot ** 2) + np.trace(cov_rot))

    samp_rot, st_rot_lin = lin_rot.sample(sde_rot.x0, T, n_samples, rng)
    emp_e_norm2_lin = float(np.mean(np.sum(samp_rot ** 2, axis=1)))

    est_rot_rg, se_rot_rg, diag_rot_rg = rg.estimate(
        sde_rot, lambda x: np.sum(x * x, axis=1), n_samples=n_samples, rng=rng, n_pilot=600
    )
    assert diag_rot_rg.guard_passed
    z_rot = abs(float(est_rot_rg) - exact_e_norm2) / float(se_rot_rg)
    assert z_rot < 3.5, f"RotationalOU RG mismatch: {est_rot_rg} vs {exact_e_norm2}"

    results["NonGradient_RotationalOU_2D"] = {
        "v3_Antithetic_RG_MLMC_wall_range_s": [0.004, 0.070],
        "v4_auto_routed_strategy": routed_rot,
        "exact_E_norm2": round(exact_e_norm2, 6),
        "v4_ExactLinearRouter": {
            "wall_time_s": round(st_rot_lin["wall_time_s"], 5),
            "emp_E_norm2": round(emp_e_norm2_lin, 6),
            "equal_weight_samples": True,
        },
        "v4_AntitheticRG": {
            "wall_time_s": round(diag_rot_rg.wall_time_s, 5),
            "est_E_norm2": round(float(est_rot_rg), 6),
            "std_error": round(float(se_rot_rg), 6),
            "z_score": round(z_rot, 3),
            "beta_hat": round(diag_rot_rg.beta_hat, 4),
            "alpha": round(diag_rot_rg.alpha, 4),
            "guard_passed": diag_rot_rg.guard_passed,
        },
    }
    print(
        f"  NonGradient_RotationalOU_2D: ExactRouter={st_rot_lin['wall_time_s']:.4f}s | "
        f"AntitheticRG={diag_rot_rg.wall_time_s:.4f}s (est={float(est_rot_rg):.4f}, "
        f"ref={exact_e_norm2:.4f}, z={z_rot:.2f})"
    )

    return results


def main() -> None:
    t_start = time.perf_counter()
    env_threads = {
        k: os.environ.get(k, "UNSET")
        for k in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    }

    rt1 = run_redteam_1_tridiag_ou(n_samples=5000, T=1.0)
    rt2 = run_redteam_2_clark_cameron(n_samples=5000, T=1.0)
    h2h = run_v3_head_to_head_benchmarks(n_samples=5000, T=1.0)

    total_time = time.perf_counter() - t_start
    payload = {
        "version": "v4.1",
        "blas_env": env_threads,
        "n_samples": 5000,
        "T": 1.0,
        "total_wall_time_s": round(total_time, 4),
        "all_assertions_passed": True,
        "redteam_1_tridiag_ou": rt1,
        "redteam_2_clark_cameron": rt2,
        "v3_head_to_head": h2h,
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\nALL RED-TEAM & BENCHMARK ASSERTIONS PASSED! Total wall time: {total_time:.2f}s")
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
