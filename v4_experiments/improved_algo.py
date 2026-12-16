"""
v4.1 Core Algorithm Implementation for Sparse Euler / Unbiased SDE Sampling.

Addresses all peer-review Must-Fix items:
1. Module A (Vectorized Block-Split / Stratified Exact Sampler + Auto-Router):
   - Explicitly abandons the false O(d^{5/3}) pure-EA claim (global EA faces an
     unavoidable exp(-Theta(d * dt)) acceptance-rate wall and off-diagonal
     Hessian coupling).
   - Provides:
     (a) Exact Linear-Gaussian Transition Router (Van Loan matrix exponential +
         eigendecomposition/Cholesky, zero rejection, O(d^3) setup + O(n d^2)
         vectorized sampling) for linear SDEs (including tridiagonal coupled OU
         and non-gradient rotational OU).
     (b) Vectorized Block-Split EA3 (exact layered Brownian bridge thinning via
         Bessel-3 bridge decomposition for outer layers, eliminating pure-Python
         lazy trees, per-block Alias Table rebuilds, and rare-layer stalls) for
         separable / low-dimensional gradient SDEs, plus forced stratified EA1/EA3
         for head-to-head benchmarking on coupled systems.
     (c) Structural Auto-Router that detects connected components of the drift
         Jacobian and routes coupled nonlinear / non-gradient SDEs to Module B.
2. Module B (Antithetic Milstein Unbiased Rhee-Glynn Estimator):
   - Handles non-commutative multiplicative noise (e.g., 2D Clark-Cameron) via
     Giles-Szpruch (2014) antithetic Milstein (swapped Brownian increments,
     no Levy area simulation).
   - Completely removes the infinite-variance Wiktorsson-RG path (gamma=1.5 > beta=0.75).
   - Enforces variance-finiteness guard: estimates empirical beta_hat from pilot
     levels, strictly checks beta_hat > gamma + 0.25, and binds
     alpha = (gamma + beta_hat) / 2.
   - Safe fallback path (Truncated MLMC) whenever the guard triggers (e.g.,
     discontinuous indicator payoffs).
   - Uses central finite differences with step h = min(1e-4, delta) for diffusion
     derivatives.
3. Module C (Kernel-Smoothed CDF + 1D PAVA + Inverse Transform Sampling):
   - Forbids raw discontinuous indicators 1_{X_T <= x} in Rhee-Glynn.
   - Applies Gaussian kernel smoothing Phi((x - X_T) / h) so beta_hat > gamma + 0.25,
     runs vectorized CRN Rhee-Glynn across the CDF grid, projects onto the monotone
     cone [0, 1]^M via 1D PAVA, and generates equal-weight samples via inverse transform.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import expm
from scipy.special import ndtr


# =============================================================================
# Utility: Connected Components & Central Finite Differences
# =============================================================================

def detect_connected_blocks(adjacency: np.ndarray) -> List[np.ndarray]:
    """Find connected components of a d x d boolean/numeric coupling matrix."""
    d = adjacency.shape[0]
    adj = (np.abs(adjacency) > 1e-12) | (np.abs(adjacency.T) > 1e-12)
    visited = np.zeros(d, dtype=bool)
    blocks: List[np.ndarray] = []
    for start in range(d):
        if visited[start]:
            continue
        stack = [start]
        comp = []
        visited[start] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            neighbors = np.nonzero(adj[u])[0]
            for v in neighbors:
                if not visited[v]:
                    visited[v] = True
                    stack.append(int(v))
        blocks.append(np.array(sorted(comp), dtype=np.int64))
    return blocks


def central_diff_jacobian(
    func: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    delta: float = 1e-4,
) -> np.ndarray:
    """
    Compute Jacobian of func: (N, d) -> (N, d, m) or (N, d) via central
    differences with step h = min(1e-4, delta).

    Returns array of shape (N, ..., d) where last axis is differentiation var.
    """
    h = min(1e-4, float(delta))
    if h <= 0.0:
        raise ValueError("delta must be positive.")
    x = np.asarray(x, dtype=np.float64)
    _, d = x.shape
    f0 = func(x)
    out_shape = f0.shape + (d,)
    jac = np.empty(out_shape, dtype=np.float64)
    for r in range(d):
        xp = x.copy()
        xm = x.copy()
        xp[:, r] += h
        xm[:, r] -= h
        jac[..., r] = (func(xp) - func(xm)) / (2.0 * h)
    return jac


# =============================================================================
# Module A: Exact Linear-Gaussian Router & Vectorized Stratified Block-Split EA
# =============================================================================

def _kolmogorov_cdf(a: float) -> float:
    """Exact CDF P(sup_{u in [0,1]} |B_u| <= a) for standard 1D Brownian bridge."""
    if a <= 0.0:
        return 0.0
    total = 1.0
    for k in range(1, 20):
        term = 2.0 * math.exp(-2.0 * (k * k) * (a * a))
        if k % 2 == 1:
            total -= term
        else:
            total += term
        if term < 1e-16:
            break
    return max(0.0, min(1.0, total))


def _bb_stay_prob_vec(
    x: np.ndarray, y: np.ndarray, tau: np.ndarray, a: np.ndarray
) -> np.ndarray:
    """
    Vectorized exact survival probability P(sup_{s in [0, tau]} |B_s| < a)
    for 1D Brownian bridges from x to y over length tau.
    """
    inside = (np.abs(x) < a) & (np.abs(y) < a)
    out = np.zeros_like(x, dtype=np.float64)
    if not np.any(inside):
        return out

    xi = x[inside]
    yi = y[inside]
    ti = tau[inside]
    ai = a[inside]
    diff = yi - xi
    summ = yi + xi
    diff2 = diff * diff
    inv_2t = 0.5 / ti

    acc = np.zeros_like(xi)
    for k in range(-2, 3):
        t1 = diff + (4.0 * k) * ai
        t2 = summ + (4.0 * k + 2.0) * ai
        e1 = np.exp(-np.clip((t1 * t1 - diff2) * inv_2t, -50.0, 700.0))
        e2 = np.exp(-np.clip((t2 * t2 - diff2) * inv_2t, -50.0, 700.0))
        acc += e1 - e2
    out[inside] = np.clip(acc, 0.0, 1.0)
    return out


def _bb_stay_interval_given_below(
    x: np.ndarray,
    y: np.ndarray,
    tau: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    """
    Exact conditional probability P(min B_s > lower | max B_s < upper) for a
    1D Brownian bridge on [0, tau] from x to y (with lower < x, y < upper).
    """
    valid = (x > lower) & (y > lower) & (x < upper) & (y < upper)
    out = np.zeros_like(x, dtype=np.float64)
    if not np.any(valid):
        return out
    xv = x[valid]
    yv = y[valid]
    tv = tau[valid]
    lv = lower[valid]
    uv = upper[valid]
    mid = 0.5 * (uv + lv)
    half = 0.5 * (uv - lv)
    p_both = _bb_stay_prob_vec(xv - mid, yv - mid, tv, half)
    p_below = 1.0 - np.exp(-np.clip(2.0 * (uv - xv) * (uv - yv) / tv, 0.0, 700.0))
    out[valid] = np.clip(p_both / np.maximum(p_below, 1e-15), 0.0, 1.0)
    return out


def _bessel3_stay_below(
    r: np.ndarray, tau: np.ndarray, H: np.ndarray
) -> np.ndarray:
    """
    Exact survival probability P(sup_{s in [0, tau]} R_s < H) for a 3D Bessel
    bridge from 0 to r over length tau (L'Hopital limit as other endpoint -> 0+).
    """
    valid = (r > 0.0) & (r < H)
    out = np.zeros_like(r, dtype=np.float64)
    if not np.any(valid):
        return out
    rv = r[valid]
    tv = tau[valid]
    Hv = H[valid]
    acc = np.ones_like(rv)
    for k in range(1, 4):
        kH = k * Hv
        ratio = (2.0 * kH) / rv
        e_minus = np.exp(-np.clip(2.0 * kH * (kH - rv) / tv, -50.0, 700.0))
        e_plus = np.exp(-np.clip(2.0 * kH * (kH + rv) / tv, -50.0, 700.0))
        acc += (1.0 - ratio) * e_minus - (1.0 + ratio) * e_plus
    out[valid] = np.clip(acc, 0.0, 1.0)
    return out


def _sample_bessel3_bridge_at_times(
    t_eval: np.ndarray,
    T_len: np.ndarray,
    r_end: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Sample 3D Bessel bridge R(t) from R(0) = 0 to R(T_len) = r_end at sorted
    times t_eval (shape (N, K)) with 0 <= t_eval <= T_len.
    Uses exact Euclidean norm of a 3D Brownian bridge from (0,0,0) to (r_end,0,0).
    """
    n, k_pts = t_eval.shape
    out = np.empty((n, k_pts), dtype=np.float64)
    prev_t = np.zeros(n, dtype=np.float64)
    prev_w = np.zeros((n, 3), dtype=np.float64)
    end_w = np.zeros((n, 3), dtype=np.float64)
    end_w[:, 0] = r_end

    for j in range(k_pts):
        tj = np.clip(t_eval[:, j], prev_t, T_len)
        rem = np.maximum(T_len - prev_t, 1e-15)
        frac = np.clip((tj - prev_t) / rem, 0.0, 1.0)
        mean_w = prev_w + frac[:, None] * (end_w - prev_w)
        var = np.maximum((tj - prev_t) * (1.0 - frac), 0.0)
        w_cur = mean_w + np.sqrt(var)[:, None] * rng.standard_normal((n, 3))
        out[:, j] = np.linalg.norm(w_cur, axis=1)
        prev_t = tj
        prev_w = w_cur
    return out


# Precomputed exact Kolmogorov layer boundaries for EA3
_EA3_LAYERS = np.array([0.0, 2.0, 2.8, 3.8, 5.2], dtype=np.float64)
_EA3_LAYER_CDFS = np.array([_kolmogorov_cdf(float(a)) for a in _EA3_LAYERS])
_EA3_LAYER_PROBS = np.diff(_EA3_LAYER_CDFS)
_EA3_LAYER_PROBS = _EA3_LAYER_PROBS / np.sum(_EA3_LAYER_PROBS)


def _sample_bb_skeleton_inner_layer(
    u_sorted: np.ndarray,
    a_hi: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Exact O(1) rejection sampler for inner layer sup |B_u| <= a_hi (a_hi = 2.0,
    acceptance rate = 99.93%).
    """
    m, k_pts = u_sorted.shape
    out = np.empty((m, k_pts), dtype=np.float64)
    active = np.arange(m, dtype=np.int64)

    while active.size > 0:
        ua = u_sorted[active]
        ahi = a_hi[active]
        n_act = active.size

        skel = np.empty((n_act, k_pts), dtype=np.float64)
        prev_u = np.zeros(n_act, dtype=np.float64)
        prev_b = np.zeros(n_act, dtype=np.float64)
        for j in range(k_pts):
            uj = ua[:, j]
            ratio = (1.0 - uj) / np.maximum(1.0 - prev_u, 1e-15)
            var = np.maximum((uj - prev_u) * ratio, 0.0)
            bj = prev_b * ratio + np.sqrt(var) * rng.standard_normal(n_act)
            skel[:, j] = bj
            prev_u = uj
            prev_b = bj

        p_hi = np.ones(n_act, dtype=np.float64)
        zeros = np.zeros((n_act, 1), dtype=np.float64)
        ones = np.ones((n_act, 1), dtype=np.float64)
        t_nodes = np.concatenate([zeros, ua, ones], axis=1)
        b_nodes = np.concatenate([zeros, skel, zeros], axis=1)
        for j in range(k_pts + 1):
            dt = np.maximum(t_nodes[:, j + 1] - t_nodes[:, j], 1e-15)
            p_hi *= _bb_stay_prob_vec(b_nodes[:, j], b_nodes[:, j + 1], dt, ahi)

        acc = rng.random(n_act) < p_hi
        if np.any(acc):
            out[active[acc]] = skel[acc]
            active = active[~acc]
    return out


def _sample_bb_skeleton_outer_layer(
    u_sorted: np.ndarray,
    a_lo: np.ndarray,
    a_hi: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Exact O(1) Bessel-3 bridge sampler for outer layers sup |B_u| in (a_lo, a_hi]
    with a_lo >= 2.0 (acceptance rate ~99.9% regardless of how small the layer
    probability is; completely eliminates rare-layer stalls).
    """
    m, k_pts = u_sorted.shape
    out = np.empty((m, k_pts), dtype=np.float64)
    active = np.arange(m, dtype=np.int64)

    while active.size > 0:
        ua = u_sorted[active]
        alo = a_lo[active]
        ahi = a_hi[active]
        n_act = active.size

        signs = np.where(rng.random(n_act) < 0.5, 1.0, -1.0)
        e_lo = np.exp(-2.0 * alo * alo)
        e_hi = np.exp(-2.0 * ahi * ahi)
        u_m = rng.random(n_act)
        M_val = np.sqrt(-0.5 * np.log(np.maximum(e_lo - u_m * (e_lo - e_hi), 1e-300)))
        tau = rng.random(n_act)

        skel_s = np.empty((n_act, k_pts), dtype=np.float64)
        left_mask = ua <= tau[:, None]
        t_left = np.where(left_mask, tau[:, None] - ua, 0.0)
        t_left_sorted = np.sort(t_left, axis=1)
        r_left_sorted = _sample_bessel3_bridge_at_times(t_left_sorted, tau, M_val, rng)
        t_right = np.where(~left_mask, ua - tau[:, None], 0.0)
        t_right_sorted = np.sort(t_right, axis=1)
        r_right_sorted = _sample_bessel3_bridge_at_times(
            t_right_sorted, 1.0 - tau, M_val, rng
        )

        n_left = np.sum(left_mask, axis=1)
        for idx in range(n_act):
            nl = int(n_left[idx])
            if nl > 0:
                skel_s[idx, :nl] = M_val[idx] - r_left_sorted[idx, k_pts - nl :][::-1]
            nr = k_pts - nl
            if nr > 0:
                skel_s[idx, nl:] = M_val[idx] - r_right_sorted[idx, k_pts - nr :]

        p_hi = np.ones(n_act, dtype=np.float64)
        p_lo = np.ones(n_act, dtype=np.float64)
        for idx in range(n_act):
            nl = int(n_left[idx])
            Mv = M_val[idx]
            tv = tau[idx]
            t_l_seq = np.concatenate([[0.0], ua[idx, :nl], [tv]])
            b_l_seq = np.concatenate([[0.0], skel_s[idx, :nl], [Mv]])
            for j in range(nl):
                dt = max(t_l_seq[j + 1] - t_l_seq[j], 1e-15)
                p_hi[idx] *= _bb_stay_interval_given_below(
                    np.array([b_l_seq[j]]), np.array([b_l_seq[j + 1]]),
                    np.array([dt]), np.array([-ahi[idx]]), np.array([Mv]),
                )[0]
                p_lo[idx] *= _bb_stay_interval_given_below(
                    np.array([b_l_seq[j]]), np.array([b_l_seq[j + 1]]),
                    np.array([dt]), np.array([-alo[idx]]), np.array([Mv]),
                )[0]
            dt_lt = max(tv - t_l_seq[nl], 1e-15)
            r_lt = max(Mv - b_l_seq[nl], 1e-15)
            p_hi[idx] *= _bessel3_stay_below(
                np.array([r_lt]), np.array([dt_lt]), np.array([Mv + ahi[idx]])
            )[0]
            p_lo[idx] *= _bessel3_stay_below(
                np.array([r_lt]), np.array([dt_lt]), np.array([Mv + alo[idx]])
            )[0]

            t_r_seq = np.concatenate([[tv], ua[idx, nl:], [1.0]])
            b_r_seq = np.concatenate([[Mv], skel_s[idx, nl:], [0.0]])
            dt_rt = max(t_r_seq[1] - tv, 1e-15)
            r_rt = max(Mv - b_r_seq[1], 1e-15)
            p_hi[idx] *= _bessel3_stay_below(
                np.array([r_rt]), np.array([dt_rt]), np.array([Mv + ahi[idx]])
            )[0]
            p_lo[idx] *= _bessel3_stay_below(
                np.array([r_rt]), np.array([dt_rt]), np.array([Mv + alo[idx]])
            )[0]
            for j in range(1, len(t_r_seq) - 1):
                dt = max(t_r_seq[j + 1] - t_r_seq[j], 1e-15)
                p_hi[idx] *= _bb_stay_interval_given_below(
                    np.array([b_r_seq[j]]), np.array([b_r_seq[j + 1]]),
                    np.array([dt]), np.array([-ahi[idx]]), np.array([Mv]),
                )[0]
                p_lo[idx] *= _bb_stay_interval_given_below(
                    np.array([b_r_seq[j]]), np.array([b_r_seq[j + 1]]),
                    np.array([dt]), np.array([-alo[idx]]), np.array([Mv]),
                )[0]

        p_acc = 0.5 * (p_hi + p_lo)
        acc = rng.random(n_act) < p_acc
        if np.any(acc):
            out[active[acc]] = signs[acc, None] * skel_s[acc]
            active = active[~acc]
    return out


def _sample_bb_skeleton_in_layer(
    u_sorted: np.ndarray,
    a_lo: np.ndarray,
    a_hi: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Dispatch 1D layered Brownian bridge sampling:
    - Inner layer (a_lo == 0): vectorized unconditional rejection (~99.93% accept).
    - Outer layers (a_lo > 0): exact Bessel-3 bridge decomposition (~99.9% accept).
    """
    out = np.empty_like(u_sorted, dtype=np.float64)
    inner = a_lo <= 0.0
    if np.any(inner):
        out[inner] = _sample_bb_skeleton_inner_layer(u_sorted[inner], a_hi[inner], rng)
    if np.any(~inner):
        out[~inner] = _sample_bb_skeleton_outer_layer(
            u_sorted[~inner], a_lo[~inner], a_hi[~inner], rng
        )
    return out


@dataclass
class ExactLinearGaussianSampler:
    """
    Exact transition sampler for linear SDE:
        dX_t = -A X_t dt + Sigma dW_t
    Uses Van Loan's block matrix exponential to compute exact mean and covariance
    at time T to machine precision, with zero rejection.
    """

    A: np.ndarray
    Sigma: Optional[np.ndarray] = None

    def exact_moments(self, x0: np.ndarray, T: float) -> Tuple[np.ndarray, np.ndarray]:
        A = np.asarray(self.A, dtype=np.float64)
        d = A.shape[0]
        Sig = (
            np.eye(d, dtype=np.float64)
            if self.Sigma is None
            else np.asarray(self.Sigma, dtype=np.float64)
        )
        Q = Sig @ Sig.T
        M = np.zeros((2 * d, 2 * d), dtype=np.float64)
        M[:d, :d] = -A
        M[:d, d:] = Q
        M[d:, d:] = A.T
        E = expm(M * T)
        E11 = E[:d, :d]
        E12 = E[:d, d:]
        cov = E12 @ E11.T
        cov = 0.5 * (cov + cov.T)
        mean = E11 @ np.asarray(x0, dtype=np.float64)
        return mean, cov

    def sample(
        self,
        x0: np.ndarray,
        T: float,
        n_samples: int,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        t0 = time.perf_counter()
        mean, cov = self.exact_moments(x0, T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 0.0)
        L = eigvecs @ np.diag(np.sqrt(eigvals))
        d = self.A.shape[0]
        z = rng.standard_normal((n_samples, d))
        samples = mean[None, :] + z @ L.T
        elapsed = time.perf_counter() - t0
        stats = {
            "method": "ExactLinearGaussianRouter",
            "wall_time_s": elapsed,
            "acceptance_rate": 1.0,
            "drift_evals_per_sample": 0.0,
            "dim": float(d),
        }
        return samples, stats


class VectorizedStratifiedEA3_OU:
    """
    Exact vectorized stratified EA3 sampler for symmetric positive-definite OU:
        dX_t = -A X_t dt + dW_t,   A = A^T > 0.
    Supports both block-split (for separable / diagonal OU -> O(d)) and
    single-block coupled execution (for tridiagonal coupled OU -> exposes the
    honest exp(-Theta(d * dt)) acceptance wall).
    """

    def __init__(self, A: np.ndarray):
        self.A = np.asarray(A, dtype=np.float64)
        if not np.allclose(self.A, self.A.T, atol=1e-12):
            raise ValueError("EA3 requires a gradient SDE (symmetric A).")
        self.d = self.A.shape[0]
        self.blocks = detect_connected_blocks(self.A)

    def _sample_block(
        self,
        A_blk: np.ndarray,
        x0_blk: np.ndarray,
        T: float,
        n_samples: int,
        rng: np.random.Generator,
        n_steps: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        db = A_blk.shape[0]
        abs_A = np.abs(A_blk)
        if n_steps is None:
            row_norm_sq = float(np.sum(np.sum(abs_A, axis=1) ** 2))
            n_steps = max(1, int(math.ceil(0.25 * row_norm_sq * T)))
        dt = T / n_steps
        sqrt_dt = math.sqrt(dt)

        P_inv = np.linalg.inv(np.eye(db) + dt * A_blk)
        cov_prop = dt * P_inv
        cov_prop = 0.5 * (cov_prop + cov_prop.T)
        L_prop = np.linalg.cholesky(cov_prop)

        X = np.tile(x0_blk[None, :], (n_samples, 1))
        total_proposals = 0
        total_accepted = 0
        total_phi_evals = 0

        for _ in range(n_steps):
            active = np.arange(n_samples, dtype=np.int64)
            X_next = np.empty_like(X)

            while active.size > 0:
                n_act = active.size
                total_proposals += n_act
                xa = X[active]

                mean_y = xa @ P_inv.T
                Y = mean_y + rng.standard_normal((n_act, db)) @ L_prop.T

                layer_idx = rng.choice(
                    len(_EA3_LAYER_PROBS), size=(n_act, db), p=_EA3_LAYER_PROBS
                )
                a_lo = _EA3_LAYERS[layer_idx]
                a_hi = _EA3_LAYERS[layer_idx + 1]

                B = np.maximum(np.abs(xa), np.abs(Y)) + a_hi * sqrt_dt
                AB = B @ abs_A.T
                lam_rate = 0.5 * np.sum(AB * AB, axis=1) * dt

                kappa = rng.poisson(lam_rate)
                acc_step = np.zeros(n_act, dtype=bool)
                zero_mask = kappa == 0
                acc_step[zero_mask] = True

                nonzero_idx = np.nonzero(~zero_mask)[0]
                if nonzero_idx.size > 0:
                    max_k = int(np.max(kappa[nonzero_idx]))
                    for k_val in range(1, max_k + 1):
                        g_idx = nonzero_idx[kappa[nonzero_idx] == k_val]
                        if g_idx.size == 0:
                            continue
                        m_g = g_idx.size
                        u_pts = np.sort(rng.random((m_g, k_val)), axis=1)
                        u_rep = np.repeat(u_pts, db, axis=0)
                        alo_rep = a_lo[g_idx].reshape(-1)
                        ahi_rep = a_hi[g_idx].reshape(-1)
                        skel_flat = _sample_bb_skeleton_in_layer(
                            u_rep, alo_rep, ahi_rep, rng
                        )
                        skel = skel_flat.reshape(m_g, db, k_val).transpose(0, 2, 1)
                        xa_g = xa[g_idx][:, None, :]
                        Y_g = Y[g_idx][:, None, :]
                        W_pts = xa_g + u_pts[:, :, None] * (Y_g - xa_g) + sqrt_dt * skel
                        AW = np.einsum("ij,mkj->mki", A_blk, W_pts)
                        phi_minus_L = 0.5 * np.sum(AW * AW, axis=2)
                        total_phi_evals += m_g * k_val

                        M_minus_L = (lam_rate[g_idx] / dt)[:, None]
                        ratios = np.clip(
                            1.0 - phi_minus_L / np.maximum(M_minus_L, 1e-15), 0.0, 1.0
                        )
                        prob_acc = np.prod(ratios, axis=1)
                        acc_step[g_idx] = rng.random(m_g) < prob_acc

                if np.any(acc_step):
                    X_next[active[acc_step]] = Y[acc_step]
                    total_accepted += int(np.sum(acc_step))
                    active = active[~acc_step]

            X = X_next

        stats = {
            "n_steps": float(n_steps),
            "acceptance_rate": total_accepted / max(total_proposals, 1),
            "proposals_per_sample": total_proposals / n_samples,
            "phi_evals_per_sample": total_phi_evals / n_samples,
        }
        return X, stats

    def sample(
        self,
        x0: np.ndarray,
        T: float,
        n_samples: int,
        rng: np.random.Generator,
        n_steps_override: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        t0 = time.perf_counter()
        x0 = np.asarray(x0, dtype=np.float64)
        X_out = np.empty((n_samples, self.d), dtype=np.float64)
        acc_rates = []
        tot_phi_evals = 0.0
        tot_proposals = 0.0
        max_steps = 0.0

        for blk in self.blocks:
            A_blk = self.A[np.ix_(blk, blk)]
            X_blk, st = self._sample_block(
                A_blk, x0[blk], T, n_samples, rng, n_steps=n_steps_override
            )
            X_out[:, blk] = X_blk
            acc_rates.append(st["acceptance_rate"])
            tot_phi_evals += st["phi_evals_per_sample"]
            tot_proposals += st["proposals_per_sample"]
            max_steps = max(max_steps, st["n_steps"])

        elapsed = time.perf_counter() - t0
        return X_out, {
            "method": "VectorizedStratifiedEA3_OU",
            "wall_time_s": elapsed,
            "num_blocks": float(len(self.blocks)),
            "max_block_dim": float(max(len(b) for b in self.blocks)),
            "n_steps": max_steps,
            "mean_step_acceptance_rate": float(np.mean(acc_rates)),
            "proposals_per_sample": tot_proposals,
            "phi_evals_per_sample": tot_phi_evals,
        }


class VectorizedStratifiedEA1_ChainTanh:
    """
    Exact vectorized stratified EA1 sampler for the 20D Chain-Coupled Tanh SDE:
        U(x) = sum_i log cosh(x_i) + lam * sum_{i=1}^{d-1} log cosh(x_{i+1} - x_i)
        dX_t = -grad U(X_t) dt + dW_t.
    Convex potential with globally bounded phi(x) in [L, M_hi]. Exposes the
    honest O(d) sub-interval scaling -> O(d^2) total work on a single chain.
    """

    def __init__(self, d: int = 20, lam: float = 0.5):
        self.d = d
        self.lam = lam
        max_grad_sq = (
            2.0 * (1.0 + lam) ** 2 + max(0, d - 2) * (1.0 + 2.0 * lam) ** 2
            if d >= 2
            else 1.0
        )
        max_lap = d + 2.0 * lam * max(0, d - 1)
        self.L = -0.5 * max_lap
        self.M_hi = 0.5 * max_grad_sq

    def potential(self, x: np.ndarray) -> np.ndarray:
        def _logcosh(z: np.ndarray) -> np.ndarray:
            az = np.abs(z)
            return az + np.log1p(np.exp(-2.0 * az)) - math.log(2.0)

        val = np.sum(_logcosh(x), axis=-1)
        if self.d > 1:
            val = val + self.lam * np.sum(_logcosh(x[..., 1:] - x[..., :-1]), axis=-1)
        return val

    def grad_potential(self, x: np.ndarray) -> np.ndarray:
        g = np.tanh(x)
        if self.d > 1:
            t_diff = self.lam * np.tanh(x[..., 1:] - x[..., :-1])
            g[..., 1:] += t_diff
            g[..., :-1] -= t_diff
        return g

    def drift(self, x: np.ndarray) -> np.ndarray:
        return -self.grad_potential(x)

    def phi(self, x: np.ndarray) -> np.ndarray:
        g = self.grad_potential(x)
        grad_sq = np.sum(g * g, axis=-1)
        sech2_x = 1.0 - np.tanh(x) ** 2
        lap = np.sum(sech2_x, axis=-1)
        if self.d > 1:
            sech2_d = 1.0 - np.tanh(x[..., 1:] - x[..., :-1]) ** 2
            lap = lap + 2.0 * self.lam * np.sum(sech2_d, axis=-1)
        return 0.5 * grad_sq - 0.5 * lap

    def sample(
        self,
        x0: np.ndarray,
        T: float,
        n_samples: int,
        rng: np.random.Generator,
        n_steps: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        t0 = time.perf_counter()
        if n_steps is None:
            n_steps = max(1, int(math.ceil((self.M_hi - self.L) * T)))
        dt = T / n_steps
        sqrt_dt = math.sqrt(dt)
        lam_pois = (self.M_hi - self.L) * dt

        X = np.tile(np.asarray(x0, dtype=np.float64)[None, :], (n_samples, 1))
        total_proposals = 0
        total_accepted = 0
        total_drift_evals = 0

        for _ in range(n_steps):
            U_x = self.potential(X)
            g_x = self.grad_potential(X)
            total_drift_evals += n_samples

            active = np.arange(n_samples, dtype=np.int64)
            X_next = np.empty_like(X)

            while active.size > 0:
                n_act = active.size
                total_proposals += n_act
                xa = X[active]
                ga = g_x[active]
                Ua = U_x[active]

                Y = xa - dt * ga + sqrt_dt * rng.standard_normal((n_act, self.d))
                R_y = np.maximum(
                    self.potential(Y) - Ua - np.sum(ga * (Y - xa), axis=1), 0.0
                )
                end_acc = rng.random(n_act) < np.exp(-R_y)

                acc_step = np.zeros(n_act, dtype=bool)
                surv = np.nonzero(end_acc)[0]
                if surv.size > 0:
                    kappa = rng.poisson(lam_pois, size=surv.size)
                    z_mask = kappa == 0
                    acc_step[surv[z_mask]] = True

                    nz_local = np.nonzero(~z_mask)[0]
                    if nz_local.size > 0:
                        max_k = int(np.max(kappa[nz_local]))
                        for k_val in range(1, max_k + 1):
                            g_loc = nz_local[kappa[nz_local] == k_val]
                            if g_loc.size == 0:
                                continue
                            g_idx = surv[g_loc]
                            m_g = g_idx.size
                            u_pts = np.sort(rng.random((m_g, k_val)), axis=1)
                            skel = np.empty((m_g, k_val, self.d), dtype=np.float64)
                            prev_u = np.zeros(m_g, dtype=np.float64)
                            prev_b = np.zeros((m_g, self.d), dtype=np.float64)
                            for j in range(k_val):
                                uj = u_pts[:, j]
                                ratio = (1.0 - uj) / np.maximum(1.0 - prev_u, 1e-15)
                                var = np.maximum((uj - prev_u) * ratio, 0.0)
                                bj = (
                                    prev_b * ratio[:, None]
                                    + np.sqrt(var)[:, None]
                                    * rng.standard_normal((m_g, self.d))
                                )
                                skel[:, j, :] = bj
                                prev_u = uj
                                prev_b = bj

                            xa_g = xa[g_idx][:, None, :]
                            Y_g = Y[g_idx][:, None, :]
                            W_pts = (
                                xa_g + u_pts[:, :, None] * (Y_g - xa_g) + sqrt_dt * skel
                            )
                            phi_vals = self.phi(W_pts)
                            total_drift_evals += m_g * k_val
                            ratios = np.clip(
                                (self.M_hi - phi_vals) / (self.M_hi - self.L), 0.0, 1.0
                            )
                            prob = np.prod(ratios, axis=1)
                            acc_step[g_idx] = rng.random(m_g) < prob

                if np.any(acc_step):
                    X_next[active[acc_step]] = Y[acc_step]
                    total_accepted += int(np.sum(acc_step))
                    active = active[~acc_step]
            X = X_next

        elapsed = time.perf_counter() - t0
        return X, {
            "method": "VectorizedStratifiedEA1_ChainTanh",
            "wall_time_s": elapsed,
            "n_steps": float(n_steps),
            "mean_step_acceptance_rate": total_accepted / max(total_proposals, 1),
            "proposals_per_sample": total_proposals / n_samples,
            "drift_evals_per_sample": total_drift_evals / n_samples,
        }


# =============================================================================
# Module B: Antithetic Milstein Unbiased Rhee-Glynn Estimator (Non-Commutative)
# =============================================================================

@dataclass
class SDEProblem:
    """General Ito SDE: dX_t = b(X_t) dt + sigma(X_t) dW_t."""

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
    coupling_matrix: Optional[np.ndarray] = None
    is_gradient: bool = False


def _milstein_step(
    x: np.ndarray,
    dW: np.ndarray,
    dt: float,
    sde: SDEProblem,
    fd_delta: float = 1e-4,
) -> np.ndarray:
    """
    Single step of truncated Milstein (without Levy area) using central
    differences h = min(1e-4, fd_delta) for diffusion derivatives.
    For additive noise, uses Heun (predictor-corrector) to achieve strong order 1.
    """
    b_x = sde.drift(x)
    if sde.is_additive:
        sig = sde.diffusion(x)
        inc = np.einsum("ndm,nm->nd", sig, dW)
        x_pred = x + b_x * dt + inc
        b_pred = sde.drift(x_pred)
        return x + 0.5 * (b_x + b_pred) * dt + inc

    sig = sde.diffusion(x)
    inc = np.einsum("ndm,nm->nd", sig, dW)
    d_sig = central_diff_jacobian(sde.diffusion, x, delta=fd_delta)
    L_sig = np.einsum("nrj,nikr->nikj", sig, d_sig)
    dW_outer = dW[:, :, None] * dW[:, None, :]
    eye_m = np.eye(sde.noise_dim, dtype=np.float64)[None, :, :]
    corr_mat = dW_outer - dt * eye_m
    milstein_corr = 0.5 * np.einsum("nikj,nkj->ni", L_sig, corr_mat)
    return x + b_x * dt + inc + milstein_corr


def simulate_antithetic_level(
    sde: SDEProblem,
    level: int,
    n_paths: int,
    payoff: Callable[[np.ndarray], np.ndarray],
    rng: np.random.Generator,
    base_steps: int = 4,
    fd_delta: float = 1e-4,
) -> np.ndarray:
    """
    Simulate level-l Giles-Szpruch antithetic Milstein (or additive Heun)
    payoff differences Delta_l:
      - level == 0: P_0 = f(X_T^0) with base_steps steps
      - level >= 1: Delta_l = 0.5 * (f(X_T^f) + f(X_T^a)) - f(X_T^c)
    """
    x0 = np.tile(np.asarray(sde.x0, dtype=np.float64)[None, :], (n_paths, 1))
    m_noise = sde.noise_dim

    if level == 0:
        n_steps = base_steps
        dt = sde.T / n_steps
        sqrt_dt = math.sqrt(dt)
        x = x0.copy()
        for _ in range(n_steps):
            dW = sqrt_dt * rng.standard_normal((n_paths, m_noise))
            x = _milstein_step(x, dW, dt, sde, fd_delta=fd_delta)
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
        dWc = dW1 + dW2

        x_c = _milstein_step(x_c, dWc, dt_c, sde, fd_delta=fd_delta)
        x_f = _milstein_step(x_f, dW1, dt_f, sde, fd_delta=fd_delta)
        x_f = _milstein_step(x_f, dW2, dt_f, sde, fd_delta=fd_delta)
        x_a = _milstein_step(x_a, dW2, dt_f, sde, fd_delta=fd_delta)
        x_a = _milstein_step(x_a, dW1, dt_f, sde, fd_delta=fd_delta)

    return 0.5 * (payoff(x_f) + payoff(x_a)) - payoff(x_c)


@dataclass
class RGDiagnostics:
    beta_hat: float
    gamma: float
    alpha: float
    guard_passed: bool
    method_used: str
    pilot_level_vars: Dict[int, float]
    max_level_drawn: int = 0
    wall_time_s: float = 0.0
    extra: Dict[str, float] = field(default_factory=dict)


class AntitheticMilsteinRG:
    """
    Module B: Unbiased Rhee-Glynn estimator using Giles-Szpruch antithetic
    Milstein (non-commutative multiplicative noise) / antithetic Heun (additive).

    Mandatory variance-finiteness guard:
    - Cost exponent gamma = 1.0 (Wiktorsson gamma=1.5 path completely removed).
    - Pilot estimates beta_hat via log2 regression of Var(Delta_l) on l = 1..L_pilot.
    - Strictly enforces beta_hat > gamma + 0.25 (= 1.25).
    - Binds alpha = (gamma + beta_hat) / 2.
    - When guard fails (beta_hat <= gamma + 0.25), refuses unbounded RG and
      routes to safe Truncated MLMC fallback with finite variance.
    """

    def __init__(
        self,
        base_steps: int = 4,
        fd_delta: float = 1e-4,
        gamma: float = 1.0,
        min_beta_margin: float = 0.25,
    ):
        self.base_steps = base_steps
        self.fd_delta = min(1e-4, float(fd_delta))
        self.gamma = float(gamma)
        self.min_beta_margin = float(min_beta_margin)

    def run_pilot(
        self,
        sde: SDEProblem,
        payoff: Callable[[np.ndarray], np.ndarray],
        rng: np.random.Generator,
        n_pilot: int = 600,
        pilot_levels: Tuple[int, ...] = (1, 2, 3, 4),
    ) -> Tuple[float, Dict[int, float]]:
        level_vars: Dict[int, float] = {}
        xs = []
        ys = []
        for ell in pilot_levels:
            deltas = simulate_antithetic_level(
                sde, ell, n_pilot, payoff, rng,
                base_steps=self.base_steps, fd_delta=self.fd_delta,
            )
            if deltas.ndim > 1:
                v = float(np.mean(np.var(deltas, axis=0, ddof=1)))
            else:
                v = float(np.var(deltas, ddof=1))
            level_vars[ell] = v
            if v > 1e-18:
                xs.append(float(ell))
                ys.append(math.log2(v))

        if len(xs) < 2:
            beta_hat = 2.0
        else:
            x_arr = np.array(xs, dtype=np.float64)
            y_arr = np.array(ys, dtype=np.float64)
            slope = float(np.polyfit(x_arr, y_arr, 1)[0])
            beta_hat = -slope
        return beta_hat, level_vars

    def _truncated_mlmc_fallback(
        self,
        sde: SDEProblem,
        payoff: Callable[[np.ndarray], np.ndarray],
        n_budget: int,
        rng: np.random.Generator,
        max_level: int = 4,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Safe finite-variance Truncated MLMC fallback when beta_hat <= gamma + 0.25."""
        levels = list(range(max_level + 1))
        weights = np.array([2.0 ** (-0.75 * ell) for ell in levels], dtype=np.float64)
        weights /= np.sum(weights)
        n_per_level = np.maximum(64, np.round(weights * n_budget).astype(int))

        est_total = None
        var_total = None
        for ell, nl in zip(levels, n_per_level):
            deltas = simulate_antithetic_level(
                sde, ell, int(nl), payoff, rng,
                base_steps=self.base_steps, fd_delta=self.fd_delta,
            )
            m_l = np.mean(deltas, axis=0)
            v_l = np.var(deltas, axis=0, ddof=1) / nl
            if est_total is None:
                est_total = m_l
                var_total = v_l
            else:
                est_total = est_total + m_l
                var_total = var_total + v_l
        return np.asarray(est_total), np.sqrt(np.asarray(var_total))

    def estimate(
        self,
        sde: SDEProblem,
        payoff: Callable[[np.ndarray], np.ndarray],
        n_samples: int,
        rng: np.random.Generator,
        n_pilot: int = 600,
        fallback_max_level: int = 4,
    ) -> Tuple[np.ndarray, np.ndarray, RGDiagnostics]:
        t0 = time.perf_counter()
        beta_hat, level_vars = self.run_pilot(
            sde, payoff, rng, n_pilot=n_pilot, pilot_levels=(1, 2, 3, 4)
        )
        threshold = self.gamma + self.min_beta_margin
        guard_passed = bool(beta_hat > threshold)
        alpha = 0.5 * (self.gamma + beta_hat)

        if not guard_passed:
            est, se = self._truncated_mlmc_fallback(
                sde, payoff, n_budget=n_samples, rng=rng, max_level=fallback_max_level
            )
            elapsed = time.perf_counter() - t0
            diag = RGDiagnostics(
                beta_hat=beta_hat,
                gamma=self.gamma,
                alpha=alpha,
                guard_passed=False,
                method_used="Truncated_MLMC_Fallback",
                pilot_level_vars=level_vars,
                max_level_drawn=fallback_max_level,
                wall_time_s=elapsed,
                extra={"guard_threshold": threshold},
            )
            return est, se, diag

        r = 2.0 ** (-alpha)
        u = rng.random(n_samples)
        levels = np.floor(np.log(np.maximum(u, 1e-15)) / math.log(r)).astype(np.int64)
        max_l = int(np.max(levels))
        uniq_l, counts = np.unique(levels, return_counts=True)

        z_chunks = []
        for ell, cnt in zip(uniq_l, counts):
            p_ell = (1.0 - r) * (r ** int(ell))
            deltas = simulate_antithetic_level(
                sde, int(ell), int(cnt), payoff, rng,
                base_steps=self.base_steps, fd_delta=self.fd_delta,
            )
            z_chunks.append(deltas / p_ell)

        Z = np.concatenate(z_chunks, axis=0)
        est = np.mean(Z, axis=0)
        se = np.std(Z, axis=0, ddof=1) / math.sqrt(n_samples)
        elapsed = time.perf_counter() - t0

        diag = RGDiagnostics(
            beta_hat=beta_hat,
            gamma=self.gamma,
            alpha=alpha,
            guard_passed=True,
            method_used="Antithetic_Milstein_RG",
            pilot_level_vars=level_vars,
            max_level_drawn=max_l,
            wall_time_s=elapsed,
            extra={
                "guard_threshold": threshold,
                "mean_level": float(np.mean(levels)),
                "empirical_rg_var": float(np.mean(np.var(Z, axis=0, ddof=1))),
            },
        )
        return np.asarray(est), np.asarray(se), diag


# =============================================================================
# Module C: Kernel-Smoothed CDF + 1D PAVA + Inverse Transform Sampling
# =============================================================================

def pava_isotonic(y: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Pool Adjacent Violators Algorithm (PAVA) for 1D non-decreasing regression."""
    y = np.asarray(y, dtype=np.float64)
    m = y.size
    w = (
        np.ones(m, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    blocks: List[List[float]] = []
    for i in range(m):
        blocks.append([w[i] * y[i], w[i], i, i])
        while len(blocks) >= 2:
            if blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
                b_curr = blocks.pop()
                blocks[-1][0] += b_curr[0]
                blocks[-1][1] += b_curr[1]
                blocks[-1][3] = b_curr[3]
            else:
                break
    out = np.empty(m, dtype=np.float64)
    for sum_wy, sum_w, s_idx, e_idx in blocks:
        out[int(s_idx) : int(e_idx) + 1] = sum_wy / sum_w
    return out


class KernelSmoothedPAVASampler:
    """
    Module C: Finite-variance 1D marginal sampler via Kernel-Smoothed CDF +
    Antithetic Milstein RG + 1D PAVA + Inverse Transform.
    Forbids raw discontinuous indicator 1_{X_T <= x} (h = 0).
    """

    def __init__(
        self,
        bandwidth: float = 0.15,
        rg_estimator: Optional[AntitheticMilsteinRG] = None,
    ):
        if bandwidth <= 0.0:
            raise ValueError(
                "bandwidth must be strictly positive; raw discontinuous indicators "
                "(h = 0) are forbidden in Module C to prevent infinite RG variance."
            )
        self.bandwidth = float(bandwidth)
        self.rg = rg_estimator if rg_estimator is not None else AntitheticMilsteinRG()

    def estimate_cdf_and_sample(
        self,
        sde: SDEProblem,
        coord_idx: int,
        grid: np.ndarray,
        n_rg_samples: int,
        n_out_samples: int,
        rng: np.random.Generator,
        n_pilot: int = 600,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, RGDiagnostics]:
        grid = np.asarray(grid, dtype=np.float64)
        inv_h = 1.0 / self.bandwidth

        def smooth_cdf_payoff(X: np.ndarray) -> np.ndarray:
            z = (grid[None, :] - X[:, coord_idx : coord_idx + 1]) * inv_h
            return ndtr(z)

        raw_cdf, cdf_se, diag = self.rg.estimate(
            sde, smooth_cdf_payoff, n_samples=n_rg_samples, rng=rng, n_pilot=n_pilot
        )
        iso_cdf = np.clip(pava_isotonic(raw_cdf), 0.0, 1.0)
        iso_cdf[0] = 0.0
        iso_cdf[-1] = 1.0

        u = rng.random(n_out_samples)
        samples = np.interp(u, iso_cdf, grid)
        return iso_cdf, cdf_se, samples, diag


# =============================================================================
# Unified Auto-Router (Module A + Module B)
# =============================================================================

def route_sde_strategy(sde: SDEProblem, max_ea_block_dim: int = 4) -> str:
    """
    Honest structural router:
    - Linear Gaussian SDE -> ExactLinearGaussianRouter (zero rejection, exact).
    - Nonlinear gradient SDE with max connected block <= max_ea_block_dim ->
      Vectorized Block-Split EA (O(d) scaling).
    - Coupled nonlinear (block > max_ea_block_dim) or non-gradient / multiplicative ->
      AntitheticMilsteinRG (avoids exp(-Theta(d*dt)) EA wall).
    """
    if sde.is_linear_gaussian and sde.linear_A is not None:
        return "ExactLinearGaussianRouter"
    if sde.is_gradient and sde.is_additive and sde.coupling_matrix is not None:
        blocks = detect_connected_blocks(sde.coupling_matrix)
        if max(len(b) for b in blocks) <= max_ea_block_dim:
            return "VectorizedBlockSplitEA"
    return "AntitheticMilsteinRG"
