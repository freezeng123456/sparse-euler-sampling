"""Core v6.1 algorithms for project 01 (sparse-euler-sampling).

Implements three hardened components:
1. Boundary-safe last-step Rao-Blackwell conditional expectation smoothing
   (exact analytical limits for degenerate sigma -> 0, synchronized coarse/fine
   conditioning at T - h_f, Bachelier closed-form call, analytical digital call,
   and 16-32 point stratified-antithetic splitting for black-box payoffs).
2. Antithetic increment-swapping MLMC for Clark-Cameron (eliminating Levy area
   error) + 50/50 sample-split shrinkage Richardson extrapolation with explicit
   Cov(P_L, mu_L) SE correction + RateGuard v2 heavy-tail gating (DEH moment
   tail-index estimator with 95% UCB; no biased MoM added to telescoping sum).
3. Exact O(N) weighted Pool Adjacent Violators Algorithm (PAVA) backed by
   scipy.optimize.isotonic_regression (with an exact O(N) stack fallback if
   running on an older SciPy release), eliminating lossy pre-binning.

Dependencies: Python 3.9+, NumPy, SciPy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import ndtr, ndtri

try:
    from scipy.optimize import isotonic_regression as _scipy_isotonic_regression
except ImportError:  # pragma: no cover
    _scipy_isotonic_regression = None

INV_SQRT_2PI: float = 1.0 / float(np.sqrt(2.0 * np.pi))
DEGENERATE_SIGMA_REL_TOL: float = 1e-12
Z_95_ONE_SIDED: float = 1.6448536269514722


# =============================================================================
# 1. Boundary-Safe Last-Step Rao-Blackwell Conditional Smoothing
# =============================================================================


def _degenerate_mask(
    mu: np.ndarray,
    sigma: np.ndarray,
    strike: float = 0.0,
    rel_tol: float = DEGENERATE_SIGMA_REL_TOL,
) -> np.ndarray:
    """Return boolean mask where sigma <= rel_tol * max(1, |mu|, |strike|)."""
    scale = np.maximum(1.0, np.maximum(np.abs(mu), abs(float(strike))))
    return sigma <= (rel_tol * scale)


def smooth_digital_call(
    mu: np.ndarray,
    sigma: np.ndarray,
    strike: float,
    rel_tol: float = DEGENERATE_SIGMA_REL_TOL,
) -> np.ndarray:
    """Exact conditional expectation E[1_{X > K} | X ~ N(mu, sigma^2)].

    Eliminates artificial sigma_safe clamping: when sigma <= 1e-12 * max(1, |mu|, |K|),
    returns the exact analytical limit 1_{mu > K} with zero NaN/Inf and zero
    truncation bias.
    """
    mu_arr = np.asarray(mu, dtype=np.float64)
    sig_arr = np.asarray(sigma, dtype=np.float64)
    is_deg = _degenerate_mask(mu_arr, sig_arr, strike=strike, rel_tol=rel_tol)
    safe_sig = np.where(is_deg, 1.0, sig_arr)
    exact_limit = np.where(mu_arr > strike, 1.0, 0.0)
    smooth_val = ndtr((mu_arr - strike) / safe_sig)
    return np.where(is_deg, exact_limit, smooth_val)


def smooth_bachelier_call(
    mu: np.ndarray,
    sigma: np.ndarray,
    strike: float,
    rel_tol: float = DEGENERATE_SIGMA_REL_TOL,
) -> np.ndarray:
    """Exact Bachelier closed-form E[(X - K)^+ | X ~ N(mu, sigma^2)].

    When sigma <= 1e-12 * max(1, |mu|, |K|), returns the exact analytical limit
    max(mu - K, 0) with zero NaN/Inf and zero truncation bias.
    """
    mu_arr = np.asarray(mu, dtype=np.float64)
    sig_arr = np.asarray(sigma, dtype=np.float64)
    is_deg = _degenerate_mask(mu_arr, sig_arr, strike=strike, rel_tol=rel_tol)
    safe_sig = np.where(is_deg, 1.0, sig_arr)
    exact_limit = np.maximum(mu_arr - strike, 0.0)
    diff = mu_arr - strike
    d = diff / safe_sig
    phi_d = np.exp(-0.5 * np.minimum(d * d, 700.0)) * INV_SQRT_2PI
    smooth_val = diff * ndtr(d) + safe_sig * phi_d
    return np.where(is_deg, exact_limit, smooth_val)


def sample_stratified_antithetic_normals(
    rng: np.random.Generator,
    n_paths: int,
    n_strata: int = 16,
) -> np.ndarray:
    """Draw unbiased stratified + antithetic standard normals of shape (n_paths, n_strata).

    Each stratum j in {0, ..., M/2 - 1} samples p_j ~ Unif(j/M, (j+1)/M) and pairs
    z_j = Phi^{-1}(p_j) with its antithetic mirror -z_j = Phi^{-1}(1 - p_j) in
    stratum M - 1 - j. Marginal distribution of the average over M points is
    exact for any measurable payoff g.
    """
    if n_strata < 16 or (n_strata % 2) != 0:
        raise ValueError(f"n_strata must be an even integer >= 16, got {n_strata}")
    half = n_strata // 2
    u = rng.uniform(0.0, 1.0, size=(n_paths, half))
    strata_idx = np.arange(half, dtype=np.float64)[None, :]
    p = np.clip((strata_idx + u) / float(n_strata), 1e-15, 1.0 - 1e-15)
    z_neg = ndtri(p)
    return np.concatenate([z_neg, -z_neg], axis=1)


def smooth_blackbox_payoff(
    mu: np.ndarray,
    sigma: np.ndarray,
    payoff_fn: Callable[[np.ndarray], np.ndarray],
    z_strata: np.ndarray,
    strike_scale: float = 0.0,
    rel_tol: float = DEGENERATE_SIGMA_REL_TOL,
) -> np.ndarray:
    """Unbiased 16-32 point stratified-antithetic conditional expectation for black-box g(X).

    Parameters
    ----------
    mu, sigma : ndarray of shape (n_paths,)
        Conditional mean and standard deviation of X_T.
    payoff_fn : callable
        Vectorized black-box payoff g(x).
    z_strata : ndarray of shape (n_paths, M)
        Stratified-antithetic standard normals (shared via CRN between coarse & fine).
    strike_scale : float
        Reference scale |K| for the degenerate sigma threshold.
    """
    mu_arr = np.asarray(mu, dtype=np.float64)
    sig_arr = np.asarray(sigma, dtype=np.float64)
    is_deg = _degenerate_mask(mu_arr, sig_arr, strike=strike_scale, rel_tol=rel_tol)
    exact_limit = np.asarray(payoff_fn(mu_arr), dtype=np.float64)
    x_samples = mu_arr[:, None] + sig_arr[:, None] * z_strata
    vals = np.asarray(payoff_fn(x_samples), dtype=np.float64)
    smooth_val = np.mean(vals, axis=1)
    return np.where(is_deg, exact_limit, smooth_val)


# =============================================================================
# 2. Synchronized CEV / Square-Root Diffusion MLMC Sampler
# =============================================================================


@dataclass(frozen=True)
class CEVParams:
    """Parameters for 1D CEV / square-root diffusion dX = r*X^+ dt + sigma0*(X^+)^gamma dW."""

    x0: float = 1.0
    r: float = 0.05
    sigma0: float = 0.4
    gamma: float = 0.5
    strike: float = 1.0
    T: float = 1.0
    n0: int = 4


def _cev_drift(x: np.ndarray, params: CEVParams) -> np.ndarray:
    return params.r * np.maximum(x, 0.0)


def _cev_diff(x: np.ndarray, params: CEVParams) -> np.ndarray:
    xp = np.maximum(x, 0.0)
    if params.gamma == 0.5:
        return params.sigma0 * np.sqrt(xp)
    return params.sigma0 * np.power(xp, params.gamma)


def _cev_milstein_coeff(x: np.ndarray, params: CEVParams) -> np.ndarray:
    """0.5 * a(x) * a'(x) = 0.5 * gamma * sigma0^2 * x^(2*gamma - 1) for x > 0."""
    xp = np.maximum(x, 0.0)
    if params.gamma == 0.5:
        return np.where(xp > 0.0, 0.25 * params.sigma0 * params.sigma0, 0.0)
    return np.where(
        xp > 0.0,
        0.5 * params.gamma * params.sigma0 * params.sigma0 * np.power(xp, 2.0 * params.gamma - 1.0),
        0.0,
    )


def simulate_cev_level(
    level: int,
    n_paths: int,
    rng: np.random.Generator,
    params: CEVParams = CEVParams(),
    payoff_mode: str = "digital",
    blackbox_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    n_strata: int = 16,
    use_smoothing: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate one MLMC level for 1D CEV/square-root diffusion with synchronized RB smoothing.

    Telescoping unbiasedness guarantee:
    - Level l discretization consists of (N_l - 1) Milstein steps of size h_l
      followed by 1 terminal Euler step of size h_l.
    - For l >= 1, both coarse (h_c = 2 h_f) and fine (h_f) paths are synchronized
      at T - h_c, then conditioned on the SAME penultimate increment dW_1 ~ N(0, h_f).
      Given (F_{T-h_c}, dW_1), both coarse X^c_T and fine X^f_T are conditionally
      Gaussian with matching O(sqrt(h_f)) volatility scale, eliminating penultimate
      step variance while keeping E[Y^c] = E[g(X^{l-1}_T)] and E[Y^f] = E[g(X^l_T)]
      identically unbiased.

    Returns
    -------
    diff : ndarray of shape (n_paths,)
        Y_f - Y_c (or Y_0 when level == 0).
    y_fine : ndarray of shape (n_paths,)
        Fine-level payoff estimator Y_f.
    """
    n_f = params.n0 * (2 ** level)
    h_f = params.T / float(n_f)
    sqrt_hf = float(np.sqrt(h_f))

    if payoff_mode == "blackbox" and blackbox_fn is None:
        blackbox_fn = lambda x: (x > params.strike).astype(np.float64)

    def _eval_hard(x_T: np.ndarray) -> np.ndarray:
        if payoff_mode == "digital":
            return np.where(x_T > params.strike, 1.0, 0.0)
        if payoff_mode == "call":
            return np.maximum(x_T - params.strike, 0.0)
        if payoff_mode == "blackbox":
            assert blackbox_fn is not None
            return np.asarray(blackbox_fn(x_T), dtype=np.float64)
        raise ValueError(f"Unknown payoff_mode: {payoff_mode}")

    def _eval_smooth(
        mu: np.ndarray,
        sigma: np.ndarray,
        z_strata: Optional[np.ndarray],
    ) -> np.ndarray:
        if payoff_mode == "digital":
            return smooth_digital_call(mu, sigma, params.strike)
        if payoff_mode == "call":
            return smooth_bachelier_call(mu, sigma, params.strike)
        if payoff_mode == "blackbox":
            assert blackbox_fn is not None and z_strata is not None
            return smooth_blackbox_payoff(mu, sigma, blackbox_fn, z_strata, strike_scale=params.strike)
        raise ValueError(f"Unknown payoff_mode: {payoff_mode}")

    if level == 0:
        x = np.full(n_paths, params.x0, dtype=np.float64)
        for _ in range(n_f - 1):
            dw = rng.normal(0.0, sqrt_hf, size=n_paths)
            x = x + _cev_drift(x, params) * h_f + _cev_diff(x, params) * dw + _cev_milstein_coeff(x, params) * (dw * dw - h_f)
        mu = x + _cev_drift(x, params) * h_f
        sig = np.abs(_cev_diff(x, params)) * sqrt_hf
        if not use_smoothing:
            dw_last = rng.normal(0.0, sqrt_hf, size=n_paths)
            y = _eval_hard(mu + _cev_diff(x, params) * dw_last)
        else:
            z_fin = sample_stratified_antithetic_normals(rng, n_paths, n_strata) if payoff_mode == "blackbox" else None
            y = _eval_smooth(mu, sig, z_fin)
        return y, y

    n_c = n_f // 2
    h_c = 2.0 * h_f
    xc = np.full(n_paths, params.x0, dtype=np.float64)
    xf = np.full(n_paths, params.x0, dtype=np.float64)

    for _ in range(n_c - 1):
        dw1 = rng.normal(0.0, sqrt_hf, size=n_paths)
        dw2 = rng.normal(0.0, sqrt_hf, size=n_paths)
        dwc = dw1 + dw2
        xc = xc + _cev_drift(xc, params) * h_c + _cev_diff(xc, params) * dwc + _cev_milstein_coeff(xc, params) * (dwc * dwc - h_c)
        xf = xf + _cev_drift(xf, params) * h_f + _cev_diff(xf, params) * dw1 + _cev_milstein_coeff(xf, params) * (dw1 * dw1 - h_f)
        xf = xf + _cev_drift(xf, params) * h_f + _cev_diff(xf, params) * dw2 + _cev_milstein_coeff(xf, params) * (dw2 * dw2 - h_f)

    # Final coarse interval [T - h_c, T]: condition both coarse and fine on dw1
    dw1 = rng.normal(0.0, sqrt_hf, size=n_paths)
    diff_c = _cev_diff(xc, params)
    mu_c = xc + _cev_drift(xc, params) * h_c + diff_c * dw1
    sig_c = np.abs(diff_c) * sqrt_hf

    xf_pen = xf + _cev_drift(xf, params) * h_f + _cev_diff(xf, params) * dw1 + _cev_milstein_coeff(xf, params) * (dw1 * dw1 - h_f)
    diff_f = _cev_diff(xf_pen, params)
    mu_f = xf_pen + _cev_drift(xf_pen, params) * h_f
    sig_f = np.abs(diff_f) * sqrt_hf

    if not use_smoothing:
        dw2 = rng.normal(0.0, sqrt_hf, size=n_paths)
        yc = _eval_hard(mu_c + diff_c * dw2)
        yf = _eval_hard(mu_f + diff_f * dw2)
    else:
        z_fin = sample_stratified_antithetic_normals(rng, n_paths, n_strata) if payoff_mode == "blackbox" else None
        yc = _eval_smooth(mu_c, sig_c, z_fin)
        yf = _eval_smooth(mu_f, sig_f, z_fin)

    return yf - yc, yf


# =============================================================================
# 3. Clark-Cameron Call: Antithetic Increment Swapping + Rao-Blackwell
# =============================================================================


@dataclass(frozen=True)
class ClarkCameronParams:
    """Parameters for 2D Clark-Cameron SDE: dX1 = dW1, dX2 = X1 dW2, payoff (X2(T) - K)^+."""

    strike: float = 0.0
    T: float = 1.0
    n0: int = 2


def simulate_clark_cameron_call_level(
    level: int,
    n_paths: int,
    rng: np.random.Generator,
    params: ClarkCameronParams = ClarkCameronParams(),
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate one MLMC level for Clark-Cameron call using antithetic increment swapping.

    Uses the triangular independence of W1 and W2 in dX1 = dW1, dX2 = X1 dW2:
    conditioned on the discrete Euler path of W1, X2^h(T) ~ N(0, V_h) with
    V_h = sum_{k=0}^{N-1} X1(t_k)^2 * h. Combining exact Bachelier conditional
    expectation with antithetic increment swapping (dW1^(1), dW1^(2)) <-> (dW1^(2), dW1^(1))
    cancels the leading Levy-area / cross-term discretization error, achieving
    beta >= 2.0 while preserving exact Euler-Maruyama O(h) weak bias (alpha = 1.0)
    and exact telescoping unbiasedness.
    """
    n_f = params.n0 * (2 ** level)
    h_f = params.T / float(n_f)
    sqrt_hf = float(np.sqrt(h_f))
    zeros = np.zeros(n_paths, dtype=np.float64)

    if level == 0:
        x1 = np.zeros(n_paths, dtype=np.float64)
        var_acc = np.zeros(n_paths, dtype=np.float64)
        for _ in range(n_f):
            var_acc = var_acc + (x1 * x1) * h_f
            x1 = x1 + rng.normal(0.0, sqrt_hf, size=n_paths)
        y = smooth_bachelier_call(zeros, np.sqrt(var_acc), params.strike)
        return y, y

    n_c = n_f // 2
    h_c = 2.0 * h_f
    x1c = np.zeros(n_paths, dtype=np.float64)
    vc = np.zeros(n_paths, dtype=np.float64)
    x1f = np.zeros(n_paths, dtype=np.float64)
    vf = np.zeros(n_paths, dtype=np.float64)
    x1a = np.zeros(n_paths, dtype=np.float64)
    va = np.zeros(n_paths, dtype=np.float64)

    for _ in range(n_c):
        dw1 = rng.normal(0.0, sqrt_hf, size=n_paths)
        dw2 = rng.normal(0.0, sqrt_hf, size=n_paths)
        # Coarse path
        vc = vc + (x1c * x1c) * h_c
        x1c = x1c + (dw1 + dw2)
        # Fine path: (dw1, dw2)
        vf = vf + (x1f * x1f) * h_f
        x1f = x1f + dw1
        vf = vf + (x1f * x1f) * h_f
        x1f = x1f + dw2
        # Antithetic fine path: swapped (dw2, dw1)
        va = va + (x1a * x1a) * h_f
        x1a = x1a + dw2
        va = va + (x1a * x1a) * h_f
        x1a = x1a + dw1

    yc = smooth_bachelier_call(zeros, np.sqrt(vc), params.strike)
    yf = smooth_bachelier_call(zeros, np.sqrt(vf), params.strike)
    ya = smooth_bachelier_call(zeros, np.sqrt(va), params.strike)
    y_fine = 0.5 * (yf + ya)
    return y_fine - yc, y_fine


# =============================================================================
# 4. RateGuard v2 & 50/50 Sample-Split Shrinkage Richardson Extrapolation
# =============================================================================


@dataclass(frozen=True)
class RateGuardResult:
    """Heavy-tail diagnostic and gating result from RateGuard v2."""

    xi_hat: float
    xi_se: float
    xi_ucb95: float
    heavy_tail_freeze: bool
    k_order_stats: int
    mom_diagnostic_mean: float


def median_of_means_diagnostic(samples: np.ndarray, n_blocks: int = 15) -> float:
    """Compute Median-of-Means (MoM) strictly as a heavy-tail diagnostic (never summed)."""
    x = np.asarray(samples, dtype=np.float64)
    n = x.size
    if n == 0:
        return float("nan")
    blocks = max(1, min(n_blocks, n))
    usable = (n // blocks) * blocks
    if usable == 0:
        return float(np.median(x))
    block_means = x[:usable].reshape(blocks, -1).mean(axis=1)
    return float(np.median(block_means))


def rate_guard_v2(
    samples: np.ndarray,
    xi_threshold: float = 0.45,
    ucb_threshold: float = 0.50,
) -> RateGuardResult:
    """RateGuard v2 heavy-tail gate using Dekkers-Einmahl-de Haan (DEH) moment estimator.

    Freezes Richardson extrapolation (lambda = 0) whenever:
      xi_hat >= 0.45  OR  95% one-sided UCB >= 0.50  (or non-finite / tiny sample).

    Unlike the classic Hill estimator, the DEH moment estimator is consistent for
    all xi in R (including xi = 0 for Gaussian tails), keeping false-positive freeze
    rates near 0% on light-tailed distributions while reliably catching Pareto(nu=1.5)
    (true xi = 2/3 >= 0.50).
    """
    x = np.asarray(samples, dtype=np.float64)
    n = x.size
    mom_diag = median_of_means_diagnostic(x)
    if n < 40 or not np.all(np.isfinite(x)):
        return RateGuardResult(
            xi_hat=float("nan"),
            xi_se=float("nan"),
            xi_ucb95=float("nan"),
            heavy_tail_freeze=True,
            k_order_stats=0,
            mom_diagnostic_mean=mom_diag,
        )

    med = float(np.median(x))
    z = np.abs(x - med)
    z_sorted = np.sort(z)

    k = max(30, min(n // 8, int(1.8 * (n ** 0.65))))
    if k >= n - 1:
        k = max(10, n // 4)

    u = float(z_sorted[n - k - 1])
    if u <= 0.0:
        pos = z_sorted[z_sorted > 0.0]
        if pos.size < 40:
            return RateGuardResult(
                xi_hat=0.0,
                xi_se=0.0,
                xi_ucb95=0.0,
                heavy_tail_freeze=False,
                k_order_stats=0,
                mom_diagnostic_mean=mom_diag,
            )
        z_sorted = pos
        n_eff = pos.size
        k = max(30, min(n_eff // 8, int(1.8 * (n_eff ** 0.65))))
        u = float(z_sorted[n_eff - k - 1])
        top = z_sorted[n_eff - k :]
    else:
        top = z_sorted[n - k :]

    logs = np.log(top / u)
    m1 = float(np.mean(logs))
    m2 = float(np.mean(logs * logs))
    if m2 <= 1e-30:
        xi_hat = 0.0
    else:
        denom = 1.0 - (m1 * m1) / m2
        if denom <= 1e-12:
            xi_hat = m1
        else:
            xi_hat = m1 + 1.0 - 0.5 / denom

    xi_se = float(np.sqrt((1.0 + max(0.0, xi_hat) ** 2) / float(k)))
    xi_ucb95 = float(xi_hat + Z_95_ONE_SIDED * xi_se)
    freeze = bool((not np.isfinite(xi_hat)) or (xi_hat >= xi_threshold) or (xi_ucb95 >= ucb_threshold))

    return RateGuardResult(
        xi_hat=float(xi_hat),
        xi_se=xi_se,
        xi_ucb95=xi_ucb95,
        heavy_tail_freeze=freeze,
        k_order_stats=int(k),
        mom_diagnostic_mean=mom_diag,
    )


@dataclass(frozen=True)
class ShrinkageRichardsonResult:
    """Output of 50/50 sample-split shrinkage Richardson extrapolation."""

    mlmc_estimate: float
    mlmc_se: float
    rich_estimate: float
    rich_se: float
    richardson_correction: float
    cov_P_L_mu_L_B: float
    lambda_weight: float
    alpha_hat: float
    sign_consistent: bool
    alpha_in_range: bool
    rate_guard: RateGuardResult
    level_means: List[float]
    level_vars: List[float]


def sample_split_shrinkage_richardson(
    level_diffs: Sequence[np.ndarray],
    kappa: float = 2.0,
    alpha_bounds: Tuple[float, float] = (0.5, 2.5),
) -> ShrinkageRichardsonResult:
    """50/50 sample-split shrinkage Richardson extrapolation with exact Cov(P_L, mu_L) SE.

    - level_diffs = [Y_0, D_1, ..., D_L] where Y_0 is the base level and D_l = Y_l - Y_{l-1}
      for l >= 1. Requires L >= 3 (at least 4 entries) so the last 3 difference levels
      (D_{L-2}, D_{L-1}, D_L) are all true telescoping differences.
    - Unbiased base MLMC estimator: P_L = mean(Y_0) + sum_{l=1}^L mean(D_l)
      (never injects biased MoM into the telescoping sum).
    - Finest level D_L is split 50/50 into disjoint halves A and B:
      * Half A estimates mu_{L,A}, v_{L,A}, alpha_hat (from D_{L-2}, D_{L-1}, D_{L,A}),
        sign consistency across the last 3 difference levels, RateGuard v2 heavy-tail
        gate, and shrinkage weight:
          lambda = max(0, mu_{L,A}^2 - kappa * v_{L,A}) / (mu_{L,A}^2 + v_{L,A}).
      * Half B supplies mu_{L,B} for the extrapolation correction
        Delta_Rich = lambda * c(alpha_hat) * mu_{L,B}, c(alpha) = 1 / (2^alpha - 1).
    - Total variance explicitly includes Cov(P_L, mu_{L,B}) = V_{L,B} / N_L:
        Var(P_Rich) = sum_{l=0}^{L-1} V_l / N_l
                      + (n_A / N_L^2) * V_{L,A}
                      + (n_B / N_L + lambda * c)^2 * (V_{L,B} / n_B).
    """
    n_levels = len(level_diffs)
    if n_levels < 1:
        raise ValueError("level_diffs must contain at least one level array")

    arrays = [np.asarray(d, dtype=np.float64) for d in level_diffs]
    level_means = [float(np.mean(a)) for a in arrays]
    level_vars = [float(np.var(a, ddof=1)) if a.size > 1 else 0.0 for a in arrays]
    level_ns = [int(a.size) for a in arrays]

    mlmc_est = float(sum(level_means))
    mlmc_var = float(sum(v / n for v, n in zip(level_vars, level_ns)))
    mlmc_se = float(np.sqrt(max(0.0, mlmc_var)))

    # 50/50 sample split on finest level L
    d_L = arrays[-1]
    n_L = d_L.size
    n_A = n_L // 2
    n_B = n_L - n_A
    if n_A < 2 or n_B < 2:
        rg = rate_guard_v2(d_L)
        return ShrinkageRichardsonResult(
            mlmc_estimate=mlmc_est,
            mlmc_se=mlmc_se,
            rich_estimate=mlmc_est,
            rich_se=mlmc_se,
            richardson_correction=0.0,
            cov_P_L_mu_L_B=0.0,
            lambda_weight=0.0,
            alpha_hat=float("nan"),
            sign_consistent=False,
            alpha_in_range=False,
            rate_guard=rg,
            level_means=level_means,
            level_vars=level_vars,
        )

    d_A = d_L[:n_A]
    d_B = d_L[n_A:]

    mu_A = float(np.mean(d_A))
    var_A = float(np.var(d_A, ddof=1))
    v_A = var_A / float(n_A)

    mu_B = float(np.mean(d_B))
    var_B = float(np.var(d_B, ddof=1))
    v_B = var_B / float(n_B)

    # RateGuard v2 on Split A (independent of Split B)
    rg = rate_guard_v2(d_A)

    # Check last 3 difference levels (L-2, L-1, L with L >= 3 -> n_levels >= 4)
    sign_consistent = False
    alpha_hat = float("nan")
    alpha_in_range = False
    if n_levels >= 4:
        m_prev2 = level_means[-3]
        m_prev1 = level_means[-2]
        m_curr_A = mu_A
        if (m_prev2 != 0.0) and (m_prev1 != 0.0) and (m_curr_A != 0.0):
            s2 = np.sign(m_prev2)
            s1 = np.sign(m_prev1)
            s0 = np.sign(m_curr_A)
            sign_consistent = bool((s2 == s1) and (s1 == s0))
            if sign_consistent:
                # OLS slope of -log2(|mu_l|) over l in {L-2, L-1, L}
                alpha_hat = 0.5 * float(np.log2(abs(m_prev2) / abs(m_curr_A)))
                alpha_in_range = bool(alpha_bounds[0] <= alpha_hat <= alpha_bounds[1])

    # Shrinkage weight lambda from Split A
    if (not rg.heavy_tail_freeze) and sign_consistent and alpha_in_range:
        denom = mu_A * mu_A + v_A
        if denom > 0.0:
            lam = max(0.0, mu_A * mu_A - kappa * v_A) / denom
        else:
            lam = 0.0
    else:
        lam = 0.0

    c_rich = (1.0 / (2.0 ** alpha_hat - 1.0)) if (lam > 0.0 and np.isfinite(alpha_hat)) else 0.0
    correction = float(lam * c_rich * mu_B)
    rich_est = float(mlmc_est + correction)

    # Exact variance accounting for Cov(P_L, mu_{L,B}) = (n_B / N_L) * (var_B / n_B) = var_B / N_L
    cov_P_L_mu_L_B = float(var_B / float(n_L))
    var_prev = float(sum(v / n for v, n in zip(level_vars[:-1], level_ns[:-1])))
    var_part_A = (float(n_A) / float(n_L * n_L)) * var_A
    coeff_B = (float(n_B) / float(n_L)) + (lam * c_rich)
    var_part_B = (coeff_B * coeff_B) * v_B
    rich_var = max(0.0, var_prev + var_part_A + var_part_B)
    rich_se = float(np.sqrt(rich_var))

    return ShrinkageRichardsonResult(
        mlmc_estimate=mlmc_est,
        mlmc_se=mlmc_se,
        rich_estimate=rich_est,
        rich_se=rich_se,
        richardson_correction=correction,
        cov_P_L_mu_L_B=cov_P_L_mu_L_B,
        lambda_weight=float(lam),
        alpha_hat=float(alpha_hat),
        sign_consistent=sign_consistent,
        alpha_in_range=alpha_in_range,
        rate_guard=rg,
        level_means=level_means,
        level_vars=level_vars,
    )


def estimate_mlmc_rates(
    level_diffs: Sequence[np.ndarray],
    start_level: int = 1,
) -> Dict[str, float]:
    """Estimate MLMC weak rate alpha and variance decay rate beta via log2 OLS."""
    ls = np.arange(start_level, len(level_diffs), dtype=np.float64)
    means = np.array([abs(float(np.mean(level_diffs[int(l)]))) for l in ls], dtype=np.float64)
    variances = np.array([float(np.var(level_diffs[int(l)], ddof=1)) for l in ls], dtype=np.float64)
    beta = float(-np.polyfit(ls, np.log2(np.maximum(variances, 1e-300)), 1)[0])
    alpha = float(-np.polyfit(ls, np.log2(np.maximum(means, 1e-300)), 1)[0])
    return {"alpha_hat": alpha, "beta_hat": beta}


# =============================================================================
# 5. Exact O(N) Weighted PAVA (Eliminating Lossy Pre-Binning)
# =============================================================================


def _exact_pava_stack_fallback(
    y: np.ndarray,
    weights: np.ndarray,
    increasing: bool = True,
) -> np.ndarray:
    """Exact O(N) stack-based Pool Adjacent Violators Algorithm fallback."""
    n = y.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    vals = y if increasing else -y

    sum_w_y: List[float] = []
    sum_w: List[float] = []
    counts: List[int] = []

    for i in range(n):
        wi = float(weights[i])
        wyi = wi * float(vals[i])
        ci = 1
        while sum_w and (sum_w_y[-1] * wi > wyi * sum_w[-1]):
            wyi += sum_w_y.pop()
            wi += sum_w.pop()
            ci += counts.pop()
        sum_w_y.append(wyi)
        sum_w.append(wi)
        counts.append(ci)

    out = np.empty(n, dtype=np.float64)
    pos = 0
    for wy, w, c in zip(sum_w_y, sum_w, counts):
        out[pos : pos + c] = wy / w
        pos += c
    return out if increasing else -out


def exact_pava(
    y: np.ndarray,
    weights: Optional[np.ndarray] = None,
    x: Optional[np.ndarray] = None,
    increasing: bool = True,
) -> np.ndarray:
    """Exact O(N) weighted Pool Adjacent Violators Algorithm (zero pre-binning).

    Uses scipy.optimize.isotonic_regression (C/Cython exact O(N) PAVA) when
    available, falling back to an exact O(N) monotone stack implementation.
    If x is provided, sorts by x, aggregates exact weighted ties, solves PAVA,
    and maps the exact solution back to the input ordering.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    n = y_arr.size
    if n == 0:
        return np.empty(0, dtype=np.float64)

    if weights is None:
        w_arr = np.ones(n, dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.shape != y_arr.shape:
            raise ValueError("weights must have the same shape as y")
        if np.any(w_arr <= 0.0) or not np.all(np.isfinite(w_arr)):
            raise ValueError("weights must be finite and strictly positive")

    if x is not None:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.shape != y_arr.shape:
            raise ValueError("x must have the same shape as y")
        order = np.argsort(x_arr, kind="mergesort")
        x_sorted = x_arr[order]
        y_sorted = y_arr[order]
        w_sorted = w_arr[order]

        uniq_x, inv_idx = np.unique(x_sorted, return_inverse=True)
        if uniq_x.size < n:
            w_agg = np.bincount(inv_idx, weights=w_sorted)
            wy_agg = np.bincount(inv_idx, weights=w_sorted * y_sorted)
            y_agg = wy_agg / w_agg
            if _scipy_isotonic_regression is not None:
                sol_agg = _scipy_isotonic_regression(y_agg, weights=w_agg, increasing=increasing).x
            else:
                sol_agg = _exact_pava_stack_fallback(y_agg, w_agg, increasing=increasing)
            sol_sorted = sol_agg[inv_idx]
        else:
            if _scipy_isotonic_regression is not None:
                sol_sorted = _scipy_isotonic_regression(y_sorted, weights=w_sorted, increasing=increasing).x
            else:
                sol_sorted = _exact_pava_stack_fallback(y_sorted, w_sorted, increasing=increasing)

        out = np.empty(n, dtype=np.float64)
        out[order] = sol_sorted
        return out

    if _scipy_isotonic_regression is not None:
        return np.asarray(
            _scipy_isotonic_regression(y_arr, weights=w_arr, increasing=increasing).x,
            dtype=np.float64,
        )
    return _exact_pava_stack_fallback(y_arr, w_arr, increasing=increasing)
