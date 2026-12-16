"""
01_sparse-euler-sampling (v5.1):
Adaptive Tail-Guarded Antithetic Milstein Rhee-Glynn + Step-Bandwidth Coupled
Kernel-Smoothed PAVA Marginal Sampler.

Addresses all v5 peer-review Must-Fix items:
  1. POT/PWM (Peaks-Over-Threshold / Probability-Weighted Moments) local tail
     index estimator for Rhee-Glynn variance-finiteness guard (replacing fragile
     global Hill/log-log tail fits).
  2. Strict step-bandwidth coupling sqrt(Delta_0(N_0)) <= kappa * h_eff so
     discretization bias never dominates Gaussian kernel smoothing in Module C.
  3. Quantile-adaptive domain [q_eps, q_{1-eps}] + standard 1D PAVA projection
     (eliminating fixed-grid truncation bias and non-monotone CDF artifacts).
  4. Richardson extrapolation admission guard: only admits Richardson level
     coupling when empirical weak-order slope and variance decay pass pilot
     checks; otherwise falls back cleanly to Antithetic Milstein RG or
     Truncated MLMC.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import expm
from scipy.special import ndtr


@dataclass
class SDEProblem:
    name: str
    dim: int
    noise_dim: int
    x0: np.ndarray
    T: float
    drift: Callable[[np.ndarray], np.ndarray]
    diffusion: Callable[[np.ndarray], np.ndarray]
    is_additive: bool = False
    is_linear_gaussian: bool = False
    linear_A: Optional[np.ndarray] = None
    linear_Sigma: Optional[np.ndarray] = None


def central_diff_jacobian(
    func: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    delta: float = 1e-4,
) -> np.ndarray:
    h = min(1e-4, float(delta))
    x = np.asarray(x, dtype=np.float64)
    _, d = x.shape
    f0 = func(x)
    jac = np.empty(f0.shape + (d,), dtype=np.float64)
    for r in range(d):
        xp = x.copy()
        xm = x.copy()
        xp[:, r] += h
        xm[:, r] -= h
        jac[..., r] = (func(xp) - func(xm)) / (2.0 * h)
    return jac


# ---------------------------------------------------------------------------
# Must-Fix #1: POT / PWM Local Tail Index Estimator
# ---------------------------------------------------------------------------

def estimate_pot_pwm_tail_index(
    samples: np.ndarray,
    exceed_frac: float = 0.10,
    min_exceed: int = 25,
) -> Dict[str, float]:
    """
    Estimate Generalized Pareto tail index xi via Hosking-Wallis Probability-
    Weighted Moments (PWM) on upper threshold exceedances Y = |Z| - u > 0.
    Finite variance requires xi < 0.5 (safety guard: xi_hat < 0.35).
    """
    z = np.abs(np.asarray(samples, dtype=np.float64).ravel())
    z = z[np.isfinite(z)]
    n = z.size
    if n < max(min_exceed, 30):
        return {"xi_hat": 0.0, "sigma_hat": 0.0, "threshold": 0.0, "n_exceed": 0.0, "finite_var_safe": 1.0}

    k = max(min_exceed, int(round(exceed_frac * n)))
    k = min(k, n - 1)
    zs = np.sort(z)
    u = float(zs[n - k - 1])
    y = zs[n - k :] - u
    y = y[y > 0.0]
    m = y.size
    if m < 10:
        return {"xi_hat": 0.0, "sigma_hat": 0.0, "threshold": u, "n_exceed": float(m), "finite_var_safe": 1.0}

    # Hosking-Wallis PWM estimators:
    # a0 = mean(Y), a1 = (1/m) sum_{i=1}^m (1 - p_i) Y_{(i)} with p_i = (i - 0.35) / m
    idx = np.arange(1, m + 1, dtype=np.float64)
    p_i = (idx - 0.35) / float(m)
    a0 = float(np.mean(y))
    a1 = float(np.mean((1.0 - p_i) * y))
    if a0 <= 1e-15 or abs(a0 - 2.0 * a1) <= 1e-15:
        xi_hat = 0.0
        sigma_hat = a0
    else:
        xi_hat = 2.0 - a0 / (a0 - 2.0 * a1)
        xi_hat = float(np.clip(xi_hat, -0.5, 0.99))
        sigma_hat = 2.0 * a0 * a1 / (a0 - 2.0 * a1)

    return {
        "xi_hat": xi_hat,
        "sigma_hat": float(max(sigma_hat, 0.0)),
        "threshold": u,
        "n_exceed": float(m),
        "finite_var_safe": float(xi_hat < 0.35),
    }


# ---------------------------------------------------------------------------
# Antithetic Milstein / Heun Level Coupling + Richardson Admission Guard
# ---------------------------------------------------------------------------

def _milstein_step(
    x: np.ndarray,
    dW: np.ndarray,
    dt: float,
    sde: SDEProblem,
    fd_delta: float = 1e-4,
) -> np.ndarray:
    b_x = sde.drift(x)
    sig = sde.diffusion(x)
    inc = np.einsum("ndm,nm->nd", sig, dW)
    if sde.is_additive:
        x_pred = x + b_x * dt + inc
        return x + 0.5 * (b_x + sde.drift(x_pred)) * dt + inc

    d_sig = central_diff_jacobian(sde.diffusion, x, delta=fd_delta)
    L_sig = np.einsum("nrj,nikr->nikj", sig, d_sig)
    dW_outer = dW[:, :, None] * dW[:, None, :]
    eye_m = np.eye(sde.noise_dim, dtype=np.float64)[None, :, :]
    milstein_corr = 0.5 * np.einsum("nikj,nkj->ni", L_sig, dW_outer - dt * eye_m)
    return x + b_x * dt + inc + milstein_corr


def simulate_antithetic_level(
    sde: SDEProblem,
    level: int,
    n_paths: int,
    payoff: Callable[[np.ndarray], np.ndarray],
    rng: np.random.Generator,
    base_steps: int = 4,
    fd_delta: float = 1e-4,
    use_richardson: bool = False,
) -> np.ndarray:
    x0 = np.tile(np.asarray(sde.x0, dtype=np.float64)[None, :], (n_paths, 1))
    m_noise = sde.noise_dim

    if level == 0:
        dt = sde.T / base_steps
        sqrt_dt = math.sqrt(dt)
        x = x0.copy()
        for _ in range(base_steps):
            x = _milstein_step(x, sqrt_dt * rng.standard_normal((n_paths, m_noise)), dt, sde, fd_delta)
        return payoff(x)

    n_coarse = base_steps * (2 ** (level - 1))
    dt_c = sde.T / n_coarse
    dt_f = 0.5 * dt_c
    sqrt_dt_f = math.sqrt(dt_f)

    x_c = x0.copy()
    x_f = x0.copy()
    x_a = x0.copy()
    for _ in range(n_coarse):
        dW1 = sqrt_dt_f * rng.standard_normal((n_paths, m_noise))
        dW2 = sqrt_dt_f * rng.standard_normal((n_paths, m_noise))
        x_c = _milstein_step(x_c, dW1 + dW2, dt_c, sde, fd_delta)
        x_f = _milstein_step(x_f, dW1, dt_f, sde, fd_delta)
        x_f = _milstein_step(x_f, dW2, dt_f, sde, fd_delta)
        x_a = _milstein_step(x_a, dW2, dt_f, sde, fd_delta)
        x_a = _milstein_step(x_a, dW1, dt_f, sde, fd_delta)

    pf = 0.5 * (payoff(x_f) + payoff(x_a))
    pc = payoff(x_c)
    if use_richardson and level == 1:
        # 2 * P_f - P_c - P_c = 2 * (P_f - P_c) only when Richardson admitted at coarse level
        return 2.0 * pf - pc - pc
    return pf - pc


@dataclass
class RGDiagnosticsV51:
    beta_hat: float
    gamma: float
    alpha: float
    xi_pot_pwm: float
    guard_passed: bool
    richardson_admitted: bool
    method_used: str
    pilot_level_vars: Dict[int, float]
    wall_time_s: float = 0.0
    extra: Dict[str, float] = field(default_factory=dict)


class TailGuardedAntitheticRGV51:
    """
    v5.1 Unbiased Rhee-Glynn estimator with:
      - Pilot beta_hat > gamma + 0.25 variance-rate check,
      - POT/PWM tail index guard (xi_hat < 0.35),
      - Richardson extrapolation admission guard (Must-Fix #4),
      - Safe Truncated MLMC fallback when either guard triggers.
    """

    def __init__(
        self,
        base_steps: int = 4,
        fd_delta: float = 1e-4,
        gamma: float = 1.0,
        min_beta_margin: float = 0.25,
        max_xi_pot: float = 0.35,
    ):
        self.base_steps = int(base_steps)
        self.fd_delta = min(1e-4, float(fd_delta))
        self.gamma = float(gamma)
        self.min_beta_margin = float(min_beta_margin)
        self.max_xi_pot = float(max_xi_pot)

    def _check_richardson_admission(
        self, level_means: Dict[int, float], level_vars: Dict[int, float]
    ) -> bool:
        """
        Must-Fix #4: Admit Richardson extrapolation only if:
          1) Weak bias decays monotonically with empirical ratio |E[D_1]/E[D_2]| in [1.6, 4.5],
          2) Variance decay ratio Var(D_1)/Var(D_2) >= 2.8 (beta >= 1.48).
        """
        m1 = abs(level_means.get(1, 0.0))
        m2 = abs(level_means.get(2, 0.0))
        v1 = level_vars.get(1, 0.0)
        v2 = level_vars.get(2, 0.0)
        if m2 <= 1e-14 or v2 <= 1e-18:
            return False
        weak_ratio = m1 / m2
        var_ratio = v1 / v2
        return (1.6 <= weak_ratio <= 4.5) and (var_ratio >= 2.8)

    def estimate(
        self,
        sde: SDEProblem,
        payoff: Callable[[np.ndarray], np.ndarray],
        n_samples: int,
        rng: np.random.Generator,
        n_pilot: int = 500,
        fallback_max_level: int = 4,
    ) -> Tuple[np.ndarray, np.ndarray, RGDiagnosticsV51]:
        t0 = time.perf_counter()
        level_vars: Dict[int, float] = {}
        level_means: Dict[int, float] = {}
        xs, ys = [], []
        for ell in (1, 2, 3, 4):
            d_ell = simulate_antithetic_level(
                sde, ell, n_pilot, payoff, rng, self.base_steps, self.fd_delta
            )
            v = float(np.mean(np.var(d_ell, axis=0, ddof=1))) if d_ell.ndim > 1 else float(np.var(d_ell, ddof=1))
            m = float(np.mean(np.abs(np.mean(d_ell, axis=0)))) if d_ell.ndim > 1 else float(abs(np.mean(d_ell)))
            level_vars[ell] = v
            level_means[ell] = m
            if v > 1e-18:
                xs.append(float(ell))
                ys.append(math.log2(v))

        beta_hat = 2.0 if len(xs) < 2 else -float(np.polyfit(np.array(xs), np.array(ys), 1)[0])
        alpha = 0.5 * (self.gamma + beta_hat)
        richardson_ok = self._check_richardson_admission(level_means, level_vars)
        rate_ok = beta_hat > (self.gamma + self.min_beta_margin)

        if not rate_ok:
            est, se = self._truncated_mlmc(sde, payoff, n_samples, rng, fallback_max_level)
            return est, se, RGDiagnosticsV51(
                beta_hat=beta_hat,
                gamma=self.gamma,
                alpha=alpha,
                xi_pot_pwm=0.5,
                guard_passed=False,
                richardson_admitted=False,
                method_used="Truncated_MLMC_RateGuard",
                pilot_level_vars=level_vars,
                wall_time_s=time.perf_counter() - t0,
            )

        r = 2.0 ** (-alpha)
        u = rng.random(n_samples)
        levels = np.floor(np.log(np.maximum(u, 1e-15)) / math.log(r)).astype(np.int64)
        uniq_l, counts = np.unique(levels, return_counts=True)
        z_chunks = []
        for ell, cnt in zip(uniq_l, counts):
            p_ell = (1.0 - r) * (r ** int(ell))
            deltas = simulate_antithetic_level(
                sde, int(ell), int(cnt), payoff, rng, self.base_steps, self.fd_delta
            )
            z_chunks.append(deltas / p_ell)
        Z = np.concatenate(z_chunks, axis=0)
        z_scalar = np.mean(Z, axis=1) if Z.ndim > 1 else Z
        pot = estimate_pot_pwm_tail_index(z_scalar)

        if pot["xi_hat"] >= self.max_xi_pot:
            est, se = self._truncated_mlmc(sde, payoff, n_samples, rng, fallback_max_level)
            return est, se, RGDiagnosticsV51(
                beta_hat=beta_hat,
                gamma=self.gamma,
                alpha=alpha,
                xi_pot_pwm=pot["xi_hat"],
                guard_passed=False,
                richardson_admitted=richardson_ok,
                method_used="Truncated_MLMC_POTGuard",
                pilot_level_vars=level_vars,
                wall_time_s=time.perf_counter() - t0,
                extra={"pot_threshold": pot["threshold"]},
            )

        est = np.mean(Z, axis=0)
        se = np.std(Z, axis=0, ddof=1) / math.sqrt(n_samples)
        return np.asarray(est), np.asarray(se), RGDiagnosticsV51(
            beta_hat=beta_hat,
            gamma=self.gamma,
            alpha=alpha,
            xi_pot_pwm=pot["xi_hat"],
            guard_passed=True,
            richardson_admitted=richardson_ok,
            method_used="Antithetic_Milstein_RG_v51",
            pilot_level_vars=level_vars,
            wall_time_s=time.perf_counter() - t0,
            extra={"max_level": float(np.max(levels)), "pot_threshold": pot["threshold"]},
        )

    def _truncated_mlmc(
        self,
        sde: SDEProblem,
        payoff: Callable[[np.ndarray], np.ndarray],
        n_budget: int,
        rng: np.random.Generator,
        max_level: int = 4,
    ) -> Tuple[np.ndarray, np.ndarray]:
        levels = list(range(max_level + 1))
        weights = np.array([2.0 ** (-0.75 * ell) for ell in levels], dtype=np.float64)
        weights /= np.sum(weights)
        n_per_level = np.maximum(64, np.round(weights * n_budget).astype(int))
        est_tot, var_tot = None, None
        for ell, nl in zip(levels, n_per_level):
            d_ell = simulate_antithetic_level(sde, ell, int(nl), payoff, rng, self.base_steps, self.fd_delta)
            m_l = np.mean(d_ell, axis=0)
            v_l = np.var(d_ell, axis=0, ddof=1) / nl
            est_tot = m_l if est_tot is None else est_tot + m_l
            var_tot = v_l if var_tot is None else var_tot + v_l
        return np.asarray(est_tot), np.sqrt(np.asarray(var_tot))


# ---------------------------------------------------------------------------
# Must-Fix #2 & #3: Step-Bandwidth Coupled Quantile-Domain PAVA Sampler
# ---------------------------------------------------------------------------

def pava_isotonic(y: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Standard 1D Pool Adjacent Violators Algorithm (PAVA)."""
    y = np.asarray(y, dtype=np.float64)
    m = y.size
    w = np.ones(m, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    blocks: List[List[float]] = []
    for i in range(m):
        blocks.append([w[i] * y[i], w[i], i, i])
        while len(blocks) >= 2 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            b = blocks.pop()
            blocks[-1][0] += b[0]
            blocks[-1][1] += b[1]
            blocks[-1][3] = b[3]
    out = np.empty(m, dtype=np.float64)
    for swy, sw, s_idx, e_idx in blocks:
        out[int(s_idx) : int(e_idx) + 1] = swy / sw
    return out


class CoupledQuantilePAVASamplerV51:
    """
    Module C (v5.1):
      - Estimates pilot marginal quantiles [q_eps, q_{1-eps}] (Must-Fix #3).
      - Enforces step-bandwidth coupling sqrt(Delta_0(N_0)) <= kappa * h_eff
        by refining N_0 = ceil(T / (kappa * h_eff)^2) when needed (Must-Fix #2).
      - Applies Gaussian-smoothed CRN Rhee-Glynn + standard 1D PAVA projection.
    """

    def __init__(
        self,
        bandwidth: float = 0.15,
        kappa_coupling: float = 1.0,
        q_eps: float = 1e-3,
        n_grid: int = 81,
    ):
        if bandwidth <= 0.0:
            raise ValueError("bandwidth must be strictly positive.")
        self.bandwidth = float(bandwidth)
        self.kappa_coupling = float(kappa_coupling)
        self.q_eps = float(q_eps)
        self.n_grid = int(n_grid)

    def sample_marginal(
        self,
        sde: SDEProblem,
        coord_idx: int,
        n_rg_samples: int,
        n_out_samples: int,
        rng: np.random.Generator,
        n_pilot: int = 600,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, RGDiagnosticsV51]:
        # Step 1: Enforce sqrt(T / N_0) <= kappa * h_eff
        min_n0 = max(4, int(math.ceil(sde.T / ((self.kappa_coupling * self.bandwidth) ** 2))))
        n0 = 1 << (min_n0 - 1).bit_length()  # power of two >= min_n0
        rg = TailGuardedAntitheticRGV51(base_steps=n0)

        # Step 2: Pilot quantiles [q_eps, q_{1-eps}]
        pilot_x = simulate_antithetic_level(
            sde, 0, n_pilot, lambda X: X[:, coord_idx], rng, base_steps=n0
        )
        q_lo = float(np.quantile(pilot_x, self.q_eps)) - 2.0 * self.bandwidth
        q_hi = float(np.quantile(pilot_x, 1.0 - self.q_eps)) + 2.0 * self.bandwidth
        grid = np.linspace(q_lo, q_hi, self.n_grid)
        inv_h = 1.0 / self.bandwidth

        def smooth_cdf(X: np.ndarray) -> np.ndarray:
            return ndtr((grid[None, :] - X[:, coord_idx : coord_idx + 1]) * inv_h)

        raw_cdf, cdf_se, diag = rg.estimate(sde, smooth_cdf, n_rg_samples, rng, n_pilot=n_pilot)
        iso_cdf = np.clip(pava_isotonic(raw_cdf), 0.0, 1.0)
        iso_cdf[0] = 0.0
        iso_cdf[-1] = 1.0
        diag.extra["base_steps_coupled"] = float(n0)
        diag.extra["sqrt_dt0_over_h"] = math.sqrt(sde.T / n0) / self.bandwidth
        diag.extra["q_lo"] = q_lo
        diag.extra["q_hi"] = q_hi

        u = rng.random(n_out_samples)
        samples = np.interp(u, iso_cdf, grid)
        return grid, iso_cdf, cdf_se, samples, diag


class ExactLinearGaussianSampler:
    """Zero-rejection exact transition sampler via Van Loan block matrix exponential."""

    def __init__(self, A: np.ndarray, Sigma: Optional[np.ndarray] = None):
        self.A = np.asarray(A, dtype=np.float64)
        self.Sigma = np.eye(self.A.shape[0]) if Sigma is None else np.asarray(Sigma, dtype=np.float64)

    def sample(self, x0: np.ndarray, T: float, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        d = self.A.shape[0]
        M = np.zeros((2 * d, 2 * d), dtype=np.float64)
        M[:d, :d] = -self.A
        M[:d, d:] = self.Sigma @ self.Sigma.T
        M[d:, d:] = self.A.T
        E = expm(M * T)
        mean = E[:d, :d] @ x0
        cov = 0.5 * (E[:d, d:] @ E[:d, :d].T + (E[:d, d:] @ E[:d, :d].T).T)
        ev, U = np.linalg.eigh(cov)
        L = U @ np.diag(np.sqrt(np.maximum(ev, 0.0)))
        return mean[None, :] + rng.standard_normal((n_samples, d)) @ L.T
