"""
01_sparse-euler-sampling (v5.1) reproducible benchmark & red-team suite.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np

from improved_algo import (
    CoupledQuantilePAVASamplerV51,
    ExactLinearGaussianSampler,
    SDEProblem,
    TailGuardedAntitheticRGV51,
    estimate_pot_pwm_tail_index,
)


def make_clark_cameron_sde() -> SDEProblem:
    def drift(x: np.ndarray) -> np.ndarray:
        return np.zeros_like(x)

    def diffusion(x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        sig = np.zeros((n, 2, 2), dtype=np.float64)
        sig[:, 0, 0] = 1.0
        sig[:, 1, 1] = x[:, 0]
        return sig

    return SDEProblem(
        name="ClarkCameron2D",
        dim=2,
        noise_dim=2,
        x0=np.array([0.0, 0.0]),
        T=1.0,
        drift=drift,
        diffusion=diffusion,
        is_additive=False,
    )


def make_chain_tanh_sde(d: int = 20, lam: float = 0.5) -> SDEProblem:
    def drift(x: np.ndarray) -> np.ndarray:
        g = np.tanh(x)
        t_diff = lam * np.tanh(x[:, 1:] - x[:, :-1])
        g[:, 1:] += t_diff
        g[:, :-1] -= t_diff
        return -g

    def diffusion(x: np.ndarray) -> np.ndarray:
        return np.broadcast_to(np.eye(d)[None, :, :], (x.shape[0], d, d)).copy()

    return SDEProblem(
        name="ChainCoupled20D_tanh",
        dim=d,
        noise_dim=d,
        x0=np.zeros(d),
        T=0.5,
        drift=drift,
        diffusion=diffusion,
        is_additive=True,
    )


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(202605)
    results = {"red_team_v5": {}, "benchmarks": {}}

    # Red-Team 1: POT/PWM tail index detector on heavy-tailed Pareto vs Gaussian
    pareto_heavy = rng.pareto(1.6, size=4000)  # true xi = 1 / 1.6 = 0.625 > 0.5
    gauss_light = rng.standard_normal(4000)
    pot_heavy = estimate_pot_pwm_tail_index(pareto_heavy)
    pot_light = estimate_pot_pwm_tail_index(gauss_light)
    assert pot_heavy["finite_var_safe"] == 0.0, f"Failed to flag heavy tail: {pot_heavy}"
    assert pot_light["finite_var_safe"] == 1.0, f"False alarm on Gaussian: {pot_light}"
    results["red_team_v5"]["pot_pwm_heavy"] = pot_heavy
    results["red_team_v5"]["pot_pwm_light"] = pot_light

    # Red-Team 2: Discontinuous indicator guard triggers Truncated MLMC fallback
    cc = make_clark_cameron_sde()
    rg = TailGuardedAntitheticRGV51(base_steps=4)
    est_ind, se_ind, diag_ind = rg.estimate(
        cc, lambda X: (X[:, 1] > 0.0).astype(np.float64), n_samples=1500, rng=rng, n_pilot=400
    )
    results["red_team_v5"]["discontinuous_indicator"] = {
        "est": float(est_ind),
        "se": float(se_ind),
        "beta_hat": diag_ind.beta_hat,
        "guard_passed": diag_ind.guard_passed,
        "method_used": diag_ind.method_used,
    }

    # Benchmark 1: Clark-Cameron call option E[max(X_2(1), 0)]
    est_cc, se_cc, diag_cc = rg.estimate(
        cc, lambda X: np.maximum(X[:, 1], 0.0), n_samples=3000, rng=rng, n_pilot=500
    )
    results["benchmarks"]["clark_cameron_call"] = {
        "est": float(est_cc),
        "se": float(se_cc),
        "beta_hat": diag_cc.beta_hat,
        "xi_pot_pwm": diag_cc.xi_pot_pwm,
        "richardson_admitted": diag_cc.richardson_admitted,
        "method_used": diag_cc.method_used,
        "wall_time_s": diag_cc.wall_time_s,
    }

    # Benchmark 2: 20D Chain-Coupled Tanh RG
    sde20 = make_chain_tanh_sde(d=20)
    est_20, se_20, diag_20 = rg.estimate(
        sde20, lambda X: np.mean(X ** 2, axis=1), n_samples=2000, rng=rng, n_pilot=400
    )
    results["benchmarks"]["chain_tanh_20d"] = {
        "est": float(est_20),
        "se": float(se_20),
        "beta_hat": diag_20.beta_hat,
        "xi_pot_pwm": diag_20.xi_pot_pwm,
        "wall_time_s": diag_20.wall_time_s,
    }

    # Benchmark 3: Module C Step-Bandwidth Coupled Quantile-Domain PAVA
    sampler_c = CoupledQuantilePAVASamplerV51(bandwidth=0.15, kappa_coupling=1.0, q_eps=1e-3)
    grid, iso_cdf, cdf_se, samples, diag_c = sampler_c.sample_marginal(
        cc, coord_idx=1, n_rg_samples=2500, n_out_samples=4000, rng=rng, n_pilot=500
    )
    assert np.all(np.diff(iso_cdf) >= -1e-12), "PAVA CDF non-monotone!"
    assert diag_c.extra["sqrt_dt0_over_h"] <= 1.0 + 1e-12, "Step-bandwidth coupling violated!"
    results["benchmarks"]["module_c_coupled_pava"] = {
        "beta_hat": diag_c.beta_hat,
        "xi_pot_pwm": diag_c.xi_pot_pwm,
        "base_steps_coupled": diag_c.extra["base_steps_coupled"],
        "sqrt_dt0_over_h": diag_c.extra["sqrt_dt0_over_h"],
        "sample_mean": float(np.mean(samples)),
        "sample_std": float(np.std(samples)),
        "wall_time_s": diag_c.wall_time_s,
    }

    # Benchmark 4: 20D Linear OU Van Loan exact sampler
    d = 20
    A_ou = np.diag(np.full(d, 2.0)) - 0.5 * (np.diag(np.ones(d - 1), 1) + np.diag(np.ones(d - 1), -1))
    t_ou = time.perf_counter()
    X_ou = ExactLinearGaussianSampler(A_ou).sample(np.zeros(d), 0.5, 4000, rng)
    results["benchmarks"]["ou_20d_exact"] = {
        "wall_time_s": time.perf_counter() - t_ou,
        "mean_norm_sq": float(np.mean(np.sum(X_ou ** 2, axis=1))),
    }

    results["elapsed_s"] = round(time.perf_counter() - t0, 3)
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
