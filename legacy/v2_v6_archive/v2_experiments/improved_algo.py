"""Exact & Unbiased SDE Samplers (v2) for 01_sparse-euler-sampling.

Fixes all P0 defects from v1:
1. Replaces the biased Poisson-probe / local-Girsanov heuristic with mathematically
   exact Beskos-Roberts Exact Algorithms (EA1 for globally bounded phi, EA3 with
   exact layered Brownian bridge + 3D Bessel bridge for unbounded phi) strictly
   for gradient drifts b(x) = grad A(x) with unit diffusion dX_t = b(X_t) dt + dW_t.
2. Enforces gradient-drift verification (Jacobian symmetry & potential consistency)
   before running EA1/EA3; raises NonGradientDriftError on non-gradient drifts.
3. Eliminates the n_probes == 0 envelope-bypass bug and max_attempts silent fallback:
   - Endpoint Y is always drawn from the exact biased density h(y) proportional to
     exp(A(y) - ||y - x||^2 / (2 dt)), so n_probes == 0 is exact under Poisson thinning.
   - Reaching max_attempts never returns a rejected/unaccepted proposal; instead, it
     recursively bisects the block [t, t + dt] into [t, t + dt/2] and [t + dt/2, t + dt],
     preserving exactness via Chapman-Kolmogorov with fallback_rate == 0.0 strictly.
4. Provides Rhee-Glynn (2015) Unbiased Multilevel Monte Carlo (MLMC) for general
   (including non-gradient) SDEs to obtain strictly unbiased expectations E[f(X_T)].
5. Provides solid vectorized Euler-Maruyama baselines (fine N=2048 and coarse
   M in {16, 32, 64, 128}) for fair Pareto-frontier comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np


class NonGradientDriftError(ValueError):
    """Raised when an exact gradient-drift sampler receives a non-gradient drift."""


@dataclass
class SamplerStats:
    """Instrumentation statistics returned alongside sampled trajectories."""
    n_paths: int
    n_blocks_initial: int
    n_block_splits: int
    total_attempts: int
    accepted_blocks: int
    acceptance_rate: float
    mean_attempts_per_block: float
    fallback_count: int
    fallback_rate: float
    total_drift_evals: int
    mean_drift_evals_per_path: float


@dataclass
class GradientSDE:
    """Gradient-drift SDE: dX_t = grad A(X_t) dt + dW_t in R^d."""
    name: str
    dim: int
    potential: Callable[[np.ndarray], np.ndarray]        # (n, d) -> (n,)
    drift: Callable[[np.ndarray], np.ndarray]            # (n, d) -> (n, d)
    laplacian: Callable[[np.ndarray], np.ndarray]        # (n, d) -> (n,)
    phi_lower: float
    phi_upper: Optional[float] = None                    # finite => EA1, None => EA3
    phi_box_upper: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None
    smoothness_M: float = 0.0                            # upper bound on lambda_max(Hess A)
    exact_endpoint_sampler: Optional[
        Callable[[np.ndarray, float, np.random.Generator], Tuple[np.ndarray, int]]
    ] = None

    def phi(self, x: np.ndarray) -> np.ndarray:
        """Compute effective Poisson thinning potential phi(x) = 0.5*(||grad A||^2 + Delta A)."""
        b = self.drift(x)
        lap = self.laplacian(x)
        return 0.5 * (np.sum(b * b, axis=-1) + lap)


def verify_gradient_drift(
    drift_fn: Callable[[np.ndarray], np.ndarray],
    dim: int,
    potential_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    laplacian_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    n_test: int = 5,
    eps: float = 1e-6,
    tol: float = 1e-4,
    seed: int = 0,
) -> None:
    """Numerically verify curl(b) == 0 and (if provided) b == grad A, lap == Delta A.

    Raises NonGradientDriftError if the drift is not a gradient field.
    """
    rng = np.random.default_rng(seed)
    pts = rng.normal(0.0, 1.5, size=(n_test, dim))

    if dim >= 2:
        for p in pts:
            J = np.empty((dim, dim), dtype=np.float64)
            for j in range(dim):
                e = np.zeros(dim, dtype=np.float64)
                e[j] = eps
                bp = drift_fn((p + e)[None, :])[0]
                bm = drift_fn((p - e)[None, :])[0]
                J[:, j] = (bp - bm) / (2.0 * eps)
            asym = float(np.max(np.abs(J - J.T)))
            if asym > tol:
                raise NonGradientDriftError(
                    f"Drift Jacobian is asymmetric (max |J - J^T| = {asym:.3e} > {tol}); "
                    "EA1/EA3 require a gradient drift b(x) = grad A(x). "
                    "Use RheeGlynnMLMCSampler for general non-gradient drifts."
                )

    if potential_fn is not None:
        for p in pts:
            b_val = drift_fn(p[None, :])[0]
            grad_fd = np.empty(dim, dtype=np.float64)
            for j in range(dim):
                e = np.zeros(dim, dtype=np.float64)
                e[j] = eps
                ap = potential_fn((p + e)[None, :])[0]
                am = potential_fn((p - e)[None, :])[0]
                grad_fd[j] = (ap - am) / (2.0 * eps)
            err = float(np.max(np.abs(grad_fd - b_val)))
            if err > tol:
                raise NonGradientDriftError(
                    f"grad A(x) disagrees with drift b(x) (max error = {err:.3e} > {tol})."
                )

    if laplacian_fn is not None:
        for p in pts:
            lap_val = float(laplacian_fn(p[None, :])[0])
            div_fd = 0.0
            for j in range(dim):
                e = np.zeros(dim, dtype=np.float64)
                e[j] = eps
                bp = drift_fn((p + e)[None, :])[0, j]
                bm = drift_fn((p - e)[None, :])[0, j]
                div_fd += (bp - bm) / (2.0 * eps)
            err = abs(div_fd - lap_val)
            if err > tol * max(1.0, dim):
                raise NonGradientDriftError(
                    f"Laplacian Delta A(x) disagrees with div b(x) (error = {err:.3e})."
                )


# ---------------------------------------------------------------------------
# Exact Brownian Bridge & 3D Bessel Bridge Primitives (for EA3)
# ---------------------------------------------------------------------------

def bb_stay_prob_vec(
    L: np.ndarray,
    U: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    dt: np.ndarray | float,
    n_terms: int = 6,
) -> np.ndarray:
    """Vectorized exact P(L < B_s < U for all s in [0, dt] | B_0=x, B_dt=y)."""
    inside = (x > L) & (x < U) & (y > L) & (y < U)
    delta = U - L
    res = np.ones_like(x, dtype=np.float64)
    inv_dt = 2.0 / dt
    for k in range(1, n_terms + 1):
        km1_d = (k - 1) * delta
        k_d = k * delta
        n1 = -inv_dt * (km1_d + (x - L)) * (km1_d + (y - L))
        n2 = -inv_dt * (km1_d + (U - x)) * (km1_d + (U - y))
        res -= np.exp(np.maximum(n1, -700.0)) + np.exp(np.maximum(n2, -700.0))
        p1 = -inv_dt * k_d * (k_d + (y - x))
        p2 = -inv_dt * k_d * (k_d - (y - x))
        res += np.exp(np.maximum(p1, -700.0)) + np.exp(np.maximum(p2, -700.0))
    return np.where(inside, np.clip(res, 0.0, 1.0), 0.0)


def bessel3_stay_prob_scalar(
    u: float, v: float, theta: float, dt: float, n_terms: int = 8
) -> float:
    """Exact P(sup R_s < theta on [0, dt] | R_0=u, R_dt=v) for 3D Bessel bridge."""
    if u >= theta or v >= theta:
        return 0.0
    if u <= 0.0 and v <= 0.0:
        return 0.0
    if u <= 1e-14 or v <= 1e-14:
        c = max(u, v)
        res = 1.0
        for n in range(1, n_terms + 1):
            a = 2.0 * n * theta
            e1 = -a * (a - 2.0 * c) / (2.0 * dt)
            e2 = -a * (a + 2.0 * c) / (2.0 * dt)
            t1 = ((a - c) / c) * np.exp(e1) if e1 > -700.0 else 0.0
            t2 = ((a + c) / c) * np.exp(e2) if e2 > -700.0 else 0.0
            res -= t1 - t2
            if t1 < 1e-16 and t2 < 1e-16:
                break
        return float(min(max(res, 0.0), 1.0))
    denom = -np.expm1(-2.0 * u * v / dt)
    num = denom
    inv_dt = 2.0 / dt
    for n in range(1, n_terms + 1):
        nt = n * theta
        e1 = -inv_dt * nt * (nt + v - u)
        e2 = -inv_dt * nt * (nt - v + u)
        e3 = -inv_dt * (nt - u) * (nt - v)
        e4 = -inv_dt * (nt + u) * (nt + v)
        tp = (np.exp(e1) if e1 > -700.0 else 0.0) + (np.exp(e2) if e2 > -700.0 else 0.0)
        tn = (np.exp(e3) if e3 > -700.0 else 0.0) + (np.exp(e4) if e4 > -700.0 else 0.0)
        num += tp - tn
        if tp < 1e-16 and tn < 1e-16:
            break
    return float(min(max(num / denom, 0.0), 1.0))


def _sample_tau_given_min(a: float, b: float, dt: float, rng: np.random.Generator) -> float:
    """Exact time tau in (0, dt) where Brownian bridge attains minimum m (a=x-m, b=y-m)."""
    if rng.random() < b / (a + b):
        u = rng.wald(a / b, a * a / dt)
        return dt * u / (1.0 + u)
    v = rng.wald(b / a, b * b / dt)
    return dt / (1.0 + v)


def _sample_bb_1d_scalar(
    x: float, y: float, dt: float, times: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Sample 1D Brownian bridge from x to y on [0, dt] at sorted times in (0, dt)."""
    m = len(times)
    out = np.empty(m, dtype=np.float64)
    t_prev = 0.0
    b_prev = x
    for i in range(m):
        t = float(times[i])
        rem = dt - t_prev
        h = t - t_prev
        mean = b_prev + (h / rem) * (y - b_prev)
        sd = np.sqrt(h * (dt - t) / rem)
        b_prev = mean + sd * rng.standard_normal()
        out[i] = b_prev
        t_prev = t
    return out


def _sample_bessel3_from_zero(
    c: float, T: float, times: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Exact 3D Bessel bridge from 0 to c on [0, T] at sorted times in (0, T)."""
    if len(times) == 0:
        return np.empty(0, dtype=np.float64)
    z1 = _sample_bb_1d_scalar(0.0, c, T, times, rng)
    z2 = _sample_bb_1d_scalar(0.0, 0.0, T, times, rng)
    z3 = _sample_bb_1d_scalar(0.0, 0.0, T, times, rng)
    return np.sqrt(z1 * z1 + z2 * z2 + z3 * z3)


def _sample_bb_layer1_batch(
    x: np.ndarray,
    y: np.ndarray,
    L1: np.ndarray,
    U1: np.ndarray,
    times: np.ndarray,
    counts: np.ndarray,
    dt: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized exact sampling of (B_{t_1}, ..., B_{t_k}) | {layer == 1}.

    Args:
        x, y, L1, U1: shape (M,)
        times: shape (M, k_max), sorted probe times in (0, dt), padded with dt
        counts: shape (M,), number of probes in [1, k_max]
    Returns:
        pts: shape (M, k_max)
    """
    M, k_max = times.shape
    out = np.empty((M, k_max), dtype=np.float64)
    active = np.arange(M)

    while len(active) > 0:
        xa = x[active]
        ya = y[active]
        La = L1[active]
        Ua = U1[active]
        ta = times[active]
        ca = counts[active]
        na = len(active)

        pts = np.empty((na, k_max), dtype=np.float64)
        t_prev = np.zeros(na, dtype=np.float64)
        b_prev = xa.copy()
        p_acc = np.ones(na, dtype=np.float64)

        for i in range(k_max):
            valid = i < ca
            if not np.any(valid):
                break
            t_cur = ta[valid, i]
            rem = dt - t_prev[valid]
            h = t_cur - t_prev[valid]
            mean = b_prev[valid] + (h / rem) * (ya[valid] - b_prev[valid])
            sd = np.sqrt(h * (dt - t_cur) / rem)
            b_cur = mean + sd * rng.standard_normal(np.sum(valid))
            pts[valid, i] = b_cur
            p_acc[valid] *= bb_stay_prob_vec(
                La[valid], Ua[valid], b_prev[valid], b_cur, h
            )
            b_prev[valid] = b_cur
            t_prev[valid] = t_cur

        # Final segment from last probe to dt
        p_acc *= bb_stay_prob_vec(La, Ua, b_prev, ya, dt - t_prev)
        acc = rng.random(na) <= p_acc
        if np.any(acc):
            out[active[acc]] = pts[acc]
        active = active[~acc]
    return out


def _sample_bb_cond_layer_ge2_scalar(
    x: float,
    y: float,
    dt: float,
    times: np.ndarray,
    k: int,
    gamma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact sampling of (B_{t_1}, ..., B_{t_N}) | {layer == k} for k >= 2 via 3D Bessel bridge."""
    m0 = min(x, y)
    M0 = max(x, y)
    sqrt_dt = np.sqrt(dt)
    ak = k * gamma * sqrt_dt
    Lk, Uk = m0 - ak, M0 + ak
    a_prev = (k - 1) * gamma * sqrt_dt
    L_prev, U_prev = m0 - a_prev, M0 + a_prev

    e_min_hi = -2.0 * (x - L_prev) * (y - L_prev) / dt
    e_min_lo = -2.0 * (x - Lk) * (y - Lk) / dt
    p_min_hi = np.exp(e_min_hi) if e_min_hi > -700.0 else 0.0
    p_min_lo = np.exp(e_min_lo) if e_min_lo > -700.0 else 0.0
    p_min = max(p_min_hi - p_min_lo, 0.0)

    e_max_hi = -2.0 * (U_prev - x) * (U_prev - y) / dt
    e_max_lo = -2.0 * (Uk - x) * (Uk - y) / dt
    p_max_hi = np.exp(e_max_hi) if e_max_hi > -700.0 else 0.0
    p_max_lo = np.exp(e_max_lo) if e_max_lo > -700.0 else 0.0
    p_max = max(p_max_hi - p_max_lo, 0.0)

    p_choose_min = p_min / (p_min + p_max) if (p_min + p_max) > 0.0 else 0.5
    while True:
        if rng.random() < p_choose_min:
            v = max(p_min_lo + rng.random() * (p_min_hi - p_min_lo), 1e-300)
            E = -0.5 * dt * np.log(v)
            m_val = 0.5 * (x + y - np.sqrt((x - y) ** 2 + 4.0 * E))
            a, b = x - m_val, y - m_val
            if a <= 0.0 or b <= 0.0:
                continue
            tau = _sample_tau_given_min(a, b, dt, rng)
            theta = Uk - m_val
            idx_left = times < tau
            t_left_rev = (tau - times[idx_left])[::-1]
            t_right = times[~idx_left] - tau
            r_left_rev = _sample_bessel3_from_zero(a, tau, t_left_rev, rng)
            r_right = _sample_bessel3_from_zero(b, dt - tau, t_right, rng)
            pts = np.empty(len(times), dtype=np.float64)
            pts[idx_left] = m_val + r_left_rev[::-1]
            pts[~idx_left] = m_val + r_right
            if np.any(pts >= Uk):
                continue
            p_acc = 1.0
            t_prev, r_prev = 0.0, 0.0
            for i in range(len(t_left_rev)):
                tc, rc = float(t_left_rev[i]), float(r_left_rev[i])
                p_acc *= bessel3_stay_prob_scalar(r_prev, rc, theta, tc - t_prev)
                t_prev, r_prev = tc, rc
            p_acc *= bessel3_stay_prob_scalar(r_prev, a, theta, tau - t_prev)

            t_prev, r_prev = 0.0, 0.0
            for i in range(len(t_right)):
                tc, rc = float(t_right[i]), float(r_right[i])
                p_acc *= bessel3_stay_prob_scalar(r_prev, rc, theta, tc - t_prev)
                t_prev, r_prev = tc, rc
            p_acc *= bessel3_stay_prob_scalar(r_prev, b, theta, (dt - tau) - t_prev)
            if rng.random() <= p_acc:
                return pts
        else:
            v = max(p_max_lo + rng.random() * (p_max_hi - p_max_lo), 1e-300)
            E = -0.5 * dt * np.log(v)
            M_val = 0.5 * (x + y + np.sqrt((x - y) ** 2 + 4.0 * E))
            a, b = M_val - x, M_val - y
            if a <= 0.0 or b <= 0.0:
                continue
            tau = _sample_tau_given_min(a, b, dt, rng)
            theta = M_val - L_prev
            idx_left = times < tau
            t_left_rev = (tau - times[idx_left])[::-1]
            t_right = times[~idx_left] - tau
            r_left_rev = _sample_bessel3_from_zero(a, tau, t_left_rev, rng)
            r_right = _sample_bessel3_from_zero(b, dt - tau, t_right, rng)
            pts = np.empty(len(times), dtype=np.float64)
            pts[idx_left] = M_val - r_left_rev[::-1]
            pts[~idx_left] = M_val - r_right
            if np.any(pts <= L_prev):
                continue
            p_acc = 1.0
            t_prev, r_prev = 0.0, 0.0
            for i in range(len(t_left_rev)):
                tc, rc = float(t_left_rev[i]), float(r_left_rev[i])
                p_acc *= bessel3_stay_prob_scalar(r_prev, rc, theta, tc - t_prev)
                t_prev, r_prev = tc, rc
            p_acc *= bessel3_stay_prob_scalar(r_prev, a, theta, tau - t_prev)

            t_prev, r_prev = 0.0, 0.0
            for i in range(len(t_right)):
                tc, rc = float(t_right[i]), float(r_right[i])
                p_acc *= bessel3_stay_prob_scalar(r_prev, rc, theta, tc - t_prev)
                t_prev, r_prev = tc, rc
            p_acc *= bessel3_stay_prob_scalar(r_prev, b, theta, (dt - tau) - t_prev)
            if rng.random() <= p_acc:
                return pts


# ---------------------------------------------------------------------------
# Exact Endpoint Proposal h(y) proportional to exp(A(y) - ||y - x||^2 / (2 dt))
# ---------------------------------------------------------------------------

def sample_biased_endpoint_exact(
    sde: GradientSDE,
    x: np.ndarray,
    dt: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, int]:
    """Sample Y ~ h(y) proportional to exp(A(y) - ||y - x||^2 / (2 dt)) exactly."""
    if sde.exact_endpoint_sampler is not None:
        return sde.exact_endpoint_sampler(x, dt, rng)

    M = sde.smoothness_M
    if M * dt >= 1.0:
        raise ValueError(f"Block size dt={dt} violates smoothness condition M*dt < 1 (M={M}).")

    n, d = x.shape
    scale = dt / (1.0 - M * dt)
    ax = sde.potential(x)
    gx = sde.drift(x)
    evals = n

    mean = x + scale * gx
    sd = np.sqrt(scale)

    y_out = np.empty_like(x)
    active = np.arange(n)
    while len(active) > 0:
        z = rng.standard_normal(size=(len(active), d))
        y_prop = mean[active] + sd * z
        dy = y_prop - x[active]
        ay = sde.potential(y_prop)
        lin_quad = ax[active] + np.sum(gx[active] * dy, axis=1) + 0.5 * M * np.sum(dy * dy, axis=1)
        log_acc = ay - lin_quad
        if np.any(log_acc > 1e-9):
            raise RuntimeError(
                f"Smoothness envelope violated: max log_acc = {float(np.max(log_acc)):.3e}"
            )
        acc = np.log(rng.random(len(active))) <= log_acc
        y_out[active[acc]] = y_prop[acc]
        active = active[~acc]
    return y_out, evals


# ---------------------------------------------------------------------------
# Exact Beskos-Roberts Samplers (EA1 & EA3) with Zero-Fallback Block Splitting
# ---------------------------------------------------------------------------

class ExactGradientDiffusionSampler:
    """Mathematically exact sampler for dX_t = grad A(X_t) dt + dW_t.

    Automatically selects:
      - EA1 when sde.phi_upper is finite (globally bounded phi),
      - EA3 (Layered Brownian Bridge + 3D Bessel bridge) when sde.phi_upper is None.

    Zero-fallback guarantee: if a path fails to accept within max_attempts on a block
    of length dt, the block is recursively bisected into two sub-blocks of length dt/2.
    """

    def __init__(
        self,
        sde: GradientSDE,
        max_attempts: int = 32,
        target_intensity: float = 0.9,
        layer_gamma: float = 1.3,
        verify_gradient: bool = True,
    ) -> None:
        if verify_gradient:
            verify_gradient_drift(
                sde.drift, sde.dim, sde.potential, sde.laplacian
            )
        self.sde = sde
        self.max_attempts = max_attempts
        self.target_intensity = target_intensity
        self.layer_gamma = layer_gamma
        self.mode = "EA1" if sde.phi_upper is not None else "EA3"
        if self.mode == "EA3" and sde.phi_box_upper is None:
            raise ValueError("EA3 mode requires sde.phi_box_upper(low, high).")

    def _build_deterministic_schedule(self, x0: np.ndarray, T: float) -> List[float]:
        """Build a deterministic time-step schedule depending ONLY on (x0, sde, T)."""
        if self.mode == "EA1":
            r = max(self.sde.phi_upper - self.sde.phi_lower, 1e-6)
            dt_max = self.target_intensity / r
            if self.sde.smoothness_M > 0.0:
                dt_max = min(dt_max, 0.5 / self.sde.smoothness_M)
            n_blocks = max(1, int(np.ceil(T / dt_max)))
            return [T / n_blocks] * n_blocks

        dts: List[float] = []
        t_cur = 0.0
        x_cur = np.asarray(x0, dtype=np.float64).reshape(1, self.sde.dim).copy()
        while t_cur < T - 1e-12:
            phi_cur = float(self.sde.phi(x_cur)[0])
            eff_rate = max(phi_cur - self.sde.phi_lower, 0.5) + 1.5 * self.sde.dim
            dt = min(T - t_cur, self.target_intensity / eff_rate)
            if self.sde.smoothness_M > 0.0:
                dt = min(dt, 0.5 / self.sde.smoothness_M)
            dt = max(dt, min(T - t_cur, 1e-4))
            dts.append(dt)
            b_cur = self.sde.drift(x_cur)
            x_cur = x_cur + dt * b_cur
            t_cur += dt
        return dts

    def _step_block_ea1(
        self,
        x: np.ndarray,
        dt: float,
        rng: np.random.Generator,
        counters: Dict[str, int],
    ) -> np.ndarray:
        """Exact EA1 transition over block dt for a batch of paths x (n, d)."""
        n, d = x.shape
        U = float(self.sde.phi_upper)
        l = float(self.sde.phi_lower)
        r = U - l
        out = np.empty_like(x)
        active = np.arange(n)

        for _attempt in range(self.max_attempts):
            m = len(active)
            if m == 0:
                break
            counters["total_attempts"] += m
            x_act = x[active]
            y_prop, end_evals = sample_biased_endpoint_exact(self.sde, x_act, dt, rng)
            counters["total_drift_evals"] += end_evals

            n_probes = rng.poisson(r * dt, size=m)
            acc = n_probes == 0
            need = np.where(~acc)[0]
            if len(need) > 0:
                n_need = n_probes[need]
                k_max = int(np.max(n_need))
                times_mat = rng.random((len(need), k_max)) * dt
                # Mask padded slots to dt before sorting so valid times come first
                mask_pad = np.arange(k_max)[None, :] >= n_need[:, None]
                times_mat[mask_pad] = dt
                times_mat.sort(axis=1)

                t_prev = np.zeros(len(need), dtype=np.float64)
                b_prev = x_act[need].copy()
                y_need = y_prop[need]
                still_alive = np.ones(len(need), dtype=bool)

                for step_i in range(k_max):
                    idx_step = np.where(still_alive & (step_i < n_need))[0]
                    if len(idx_step) == 0:
                        break
                    t_cur = times_mat[idx_step, step_i]
                    rem = dt - t_prev[idx_step]
                    h = t_cur - t_prev[idx_step]
                    mean = b_prev[idx_step] + (h / rem)[:, None] * (
                        y_need[idx_step] - b_prev[idx_step]
                    )
                    sd = np.sqrt(h * (dt - t_cur) / rem)
                    b_cur = mean + sd[:, None] * rng.standard_normal(size=(len(idx_step), d))

                    phi_vals = self.sde.phi(b_cur)
                    counters["total_drift_evals"] += len(idx_step)
                    if np.any(phi_vals < l - 1e-9) or np.any(phi_vals > U + 1e-9):
                        raise RuntimeError(
                            f"EA1 bound violated: phi in [{phi_vals.min():.4f}, {phi_vals.max():.4f}]"
                        )
                    keep = rng.random(len(idx_step)) <= (U - phi_vals) / r
                    b_prev[idx_step] = b_cur
                    t_prev[idx_step] = t_cur
                    still_alive[idx_step[~keep]] = False

                acc[need] = still_alive

            if np.any(acc):
                out[active[acc]] = y_prop[acc]
                counters["accepted_blocks"] += int(np.sum(acc))
            active = active[~acc]

        if len(active) > 0:
            counters["n_block_splits"] += len(active)
            x_mid = self._step_block_ea1(x[active], 0.5 * dt, rng, counters)
            out[active] = self._step_block_ea1(x_mid, 0.5 * dt, rng, counters)
        return out

    def _step_block_ea3(
        self,
        x: np.ndarray,
        dt: float,
        rng: np.random.Generator,
        counters: Dict[str, int],
    ) -> np.ndarray:
        """Vectorized Exact EA3 (Layered Brownian Bridge) transition over block dt."""
        n, d = x.shape
        l = float(self.sde.phi_lower)
        sqrt_dt = np.sqrt(dt)
        gamma = self.layer_gamma
        out = np.empty_like(x)
        active = np.arange(n)

        for _attempt in range(self.max_attempts):
            m = len(active)
            if m == 0:
                break
            counters["total_attempts"] += m
            x_act = x[active]
            y_prop, end_evals = sample_biased_endpoint_exact(self.sde, x_act, dt, rng)
            counters["total_drift_evals"] += end_evals

            # 1. Sample exact layer k_{i, j} >= 1 for each path and coordinate
            m0 = np.minimum(x_act, y_prop)
            M0 = np.maximum(x_act, y_prop)
            u_layer = rng.random(size=(m, d))
            layers = np.ones((m, d), dtype=np.int32)
            unresolved = np.ones((m, d), dtype=bool)
            k_cur = 1
            while np.any(unresolved):
                ak = k_cur * gamma * sqrt_dt
                idx_u = np.where(unresolved)
                Lk = m0[idx_u] - ak
                Uk = M0[idx_u] + ak
                probs = bb_stay_prob_vec(Lk, Uk, x_act[idx_u], y_prop[idx_u], dt)
                done = u_layer[idx_u] <= probs
                layers[idx_u[0][done], idx_u[1][done]] = k_cur
                unresolved[idx_u[0][done], idx_u[1][done]] = False
                k_cur += 1

            # 2. Exact box upper bound U_L
            a_layers = layers * (gamma * sqrt_dt)
            U_L = self.sde.phi_box_upper(m0 - a_layers, M0 + a_layers)
            r_L = np.maximum(U_L - l, 0.0)

            # 3. Sample Poisson probe counts
            n_probes = rng.poisson(r_L * dt)
            acc = n_probes == 0
            need = np.where(~acc)[0]

            # 4. Vectorized layered Brownian bridge sampling for paths with n_probes > 0
            if len(need) > 0:
                m_need = len(need)
                n_need = n_probes[need]
                k_max = int(np.max(n_need))
                times_mat = rng.random((m_need, k_max)) * dt
                mask_pad = np.arange(k_max)[None, :] >= n_need[:, None]
                times_mat[mask_pad] = dt
                times_mat.sort(axis=1)

                x_need = x_act[need]
                y_need = y_prop[need]
                m0_need = m0[need]
                M0_need = M0[need]
                L_need = layers[need]

                # B_all shape: (m_need, k_max, d)
                B_all = np.empty((m_need, k_max, d), dtype=np.float64)

                # Vectorized path for all (path, coord) with layer == 1 (~94%)
                is_l1 = L_need == 1
                if np.any(is_l1):
                    p_idx, c_idx = np.where(is_l1)
                    a1 = gamma * sqrt_dt
                    pts_l1 = _sample_bb_layer1_batch(
                        x_need[p_idx, c_idx],
                        y_need[p_idx, c_idx],
                        m0_need[p_idx, c_idx] - a1,
                        M0_need[p_idx, c_idx] + a1,
                        times_mat[p_idx],
                        n_need[p_idx],
                        dt,
                        rng,
                    )
                    B_all[p_idx, :, c_idx] = pts_l1

                # Scalar 3-part Bessel bridge for rare (path, coord) with layer >= 2 (~6%)
                is_ge2 = ~is_l1
                if np.any(is_ge2):
                    p_idx2, c_idx2 = np.where(is_ge2)
                    for pi, ci in zip(p_idx2, c_idx2):
                        kj = int(n_need[pi])
                        B_all[pi, :kj, ci] = _sample_bb_cond_layer_ge2_scalar(
                            float(x_need[pi, ci]),
                            float(y_need[pi, ci]),
                            dt,
                            times_mat[pi, :kj],
                            int(L_need[pi, ci]),
                            gamma,
                            rng,
                        )

                # Batch-evaluate phi(B) for all valid probe points
                valid_mask = ~mask_pad
                vp_idx, vk_idx = np.where(valid_mask)
                B_flat = B_all[vp_idx, vk_idx, :]  # (total_probes, d)
                phi_flat = self.sde.phi(B_flat)
                counters["total_drift_evals"] += len(phi_flat)

                U_flat = U_L[need[vp_idx]]
                r_flat = r_L[need[vp_idx]]
                if np.any(phi_flat < l - 1e-9) or np.any(phi_flat > U_flat + 1e-9):
                    raise RuntimeError("EA3 box bound violated.")

                keep_flat = rng.random(len(phi_flat)) <= (U_flat - phi_flat) / r_flat
                path_ok = np.ones(m_need, dtype=bool)
                np.logical_and.at(path_ok, vp_idx, keep_flat)
                acc[need] = path_ok

            if np.any(acc):
                out[active[acc]] = y_prop[acc]
                counters["accepted_blocks"] += int(np.sum(acc))
            active = active[~acc]

        if len(active) > 0:
            counters["n_block_splits"] += len(active)
            x_mid = self._step_block_ea3(x[active], 0.5 * dt, rng, counters)
            out[active] = self._step_block_ea3(x_mid, 0.5 * dt, rng, counters)
        return out

    def sample(
        self,
        x0: np.ndarray,
        T: float,
        n_paths: int,
        seed: int = 42,
    ) -> Tuple[np.ndarray, SamplerStats]:
        """Generate n_paths exact i.i.d. draws of X_T from the continuous-time SDE."""
        rng = np.random.default_rng(seed)
        x0_arr = np.asarray(x0, dtype=np.float64).reshape(self.sde.dim)
        x = np.broadcast_to(x0_arr, (n_paths, self.sde.dim)).copy()
        dts = self._build_deterministic_schedule(x0_arr, T)

        counters = {
            "total_attempts": 0,
            "accepted_blocks": 0,
            "n_block_splits": 0,
            "total_drift_evals": 0,
        }
        step_fn = self._step_block_ea1 if self.mode == "EA1" else self._step_block_ea3
        for dt in dts:
            x = step_fn(x, dt, rng, counters)

        acc_rate = counters["accepted_blocks"] / max(counters["total_attempts"], 1)
        mean_att = counters["total_attempts"] / max(counters["accepted_blocks"], 1)
        stats = SamplerStats(
            n_paths=n_paths,
            n_blocks_initial=len(dts),
            n_block_splits=counters["n_block_splits"],
            total_attempts=counters["total_attempts"],
            accepted_blocks=counters["accepted_blocks"],
            acceptance_rate=float(acc_rate),
            mean_attempts_per_block=float(mean_att),
            fallback_count=0,
            fallback_rate=0.0,
            total_drift_evals=counters["total_drift_evals"],
            mean_drift_evals_per_path=counters["total_drift_evals"] / n_paths,
        )
        return x, stats


# ---------------------------------------------------------------------------
# Rhee-Glynn (2015) Unbiased MLMC for General (Non-Gradient) SDEs
# ---------------------------------------------------------------------------

class RheeGlynnMLMCSampler:
    """Unbiased Multilevel Monte Carlo (Rhee & Glynn, 2015) for general SDEs."""

    def __init__(
        self,
        drift_fn: Callable[[np.ndarray], np.ndarray],
        dim: int,
        base_steps: int = 8,
        geom_r: float = 0.35,
    ) -> None:
        if not (0.25 < geom_r < 0.5):
            raise ValueError("For strong order 1 (additive noise), require 0.25 < geom_r < 0.5.")
        self.drift_fn = drift_fn
        self.dim = dim
        self.base_steps = base_steps
        self.geom_r = geom_r

    def estimate_moments(
        self,
        x0: np.ndarray,
        T: float,
        n_samples: int,
        seed: int = 42,
    ) -> Dict[str, object]:
        """Compute unbiased estimates of E[X_T] and E[||X_T||^2] via single-term Rhee-Glynn."""
        rng = np.random.default_rng(seed)
        x0_arr = np.asarray(x0, dtype=np.float64).reshape(self.dim)
        levels = rng.geometric(1.0 - self.geom_r, size=n_samples) - 1
        max_level = int(np.max(levels))

        y_mean = np.empty((n_samples, self.dim), dtype=np.float64)
        y_sq = np.empty(n_samples, dtype=np.float64)
        total_drift_evals = 0

        for lv in range(max_level + 1):
            idx = np.where(levels == lv)[0]
            m = len(idx)
            if m == 0:
                continue
            p_lv = (1.0 - self.geom_r) * (self.geom_r ** lv)
            n_fine = self.base_steps * (1 << lv)
            dt_fine = T / n_fine
            sqrt_dt = np.sqrt(dt_fine)

            xf = np.broadcast_to(x0_arr, (m, self.dim)).copy()
            if lv == 0:
                for _ in range(n_fine):
                    dW = rng.standard_normal((m, self.dim)) * sqrt_dt
                    xf = xf + dt_fine * self.drift_fn(xf) + dW
                    total_drift_evals += m
                y_mean[idx] = xf / p_lv
                y_sq[idx] = np.sum(xf * xf, axis=1) / p_lv
            else:
                xc = np.broadcast_to(x0_arr, (m, self.dim)).copy()
                dt_coarse = 2.0 * dt_fine
                n_coarse = n_fine // 2
                for _ in range(n_coarse):
                    dW1 = rng.standard_normal((m, self.dim)) * sqrt_dt
                    dW2 = rng.standard_normal((m, self.dim)) * sqrt_dt
                    xf = xf + dt_fine * self.drift_fn(xf) + dW1
                    xf = xf + dt_fine * self.drift_fn(xf) + dW2
                    xc = xc + dt_coarse * self.drift_fn(xc) + (dW1 + dW2)
                    total_drift_evals += 3 * m
                y_mean[idx] = (xf - xc) / p_lv
                y_sq[idx] = (np.sum(xf * xf, axis=1) - np.sum(xc * xc, axis=1)) / p_lv

        mean_est = np.mean(y_mean, axis=0)
        mean_se = np.std(y_mean, axis=0, ddof=1) / np.sqrt(n_samples)
        sq_est = float(np.mean(y_sq))
        sq_se = float(np.std(y_sq, ddof=1) / np.sqrt(n_samples))
        return {
            "mean": mean_est,
            "mean_se": mean_se,
            "second_moment": sq_est,
            "second_moment_se": sq_se,
            "max_level_reached": max_level,
            "mean_drift_evals_per_path": total_drift_evals / n_samples,
            "fallback_rate": 0.0,
        }


# ---------------------------------------------------------------------------
# Solid Vectorized Euler-Maruyama Baseline
# ---------------------------------------------------------------------------

def vectorized_euler_maruyama(
    drift_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """Vectorized NumPy Euler-Maruyama baseline for dX_t = b(X_t) dt + dW_t."""
    rng = np.random.default_rng(seed)
    x0_arr = np.asarray(x0, dtype=np.float64)
    d = x0_arr.size
    x = np.broadcast_to(x0_arr.reshape(1, d), (n_paths, d)).copy()
    dt = T / n_steps
    sqrt_dt = np.sqrt(dt)
    for _ in range(n_steps):
        x += dt * drift_fn(x) + sqrt_dt * rng.standard_normal((n_paths, d))
    return x, float(n_steps)


# ---------------------------------------------------------------------------
# Predefined Benchmark SDE Problems
# ---------------------------------------------------------------------------

def make_ou_sde(dim: int, theta: float = 2.0) -> GradientSDE:
    """d-dimensional isotropic OU: dX_t = -theta * X_t dt + dW_t."""
    def potential(x: np.ndarray) -> np.ndarray:
        return -0.5 * theta * np.sum(x * x, axis=-1)

    def drift(x: np.ndarray) -> np.ndarray:
        return -theta * x

    def laplacian(x: np.ndarray) -> np.ndarray:
        return np.full(x.shape[0], -theta * dim, dtype=np.float64)

    def phi_box_upper(low: np.ndarray, high: np.ndarray) -> np.ndarray:
        max_sq = np.maximum(low * low, high * high)
        return 0.5 * (theta * theta * np.sum(max_sq, axis=-1) - theta * dim)

    def exact_ou_endpoint(
        x: np.ndarray, dt: float, rng: np.random.Generator
    ) -> Tuple[np.ndarray, int]:
        denom = 1.0 + theta * dt
        mean = x / denom
        sd = np.sqrt(dt / denom)
        return mean + sd * rng.standard_normal(x.shape), 0

    return GradientSDE(
        name=f"OU_{dim}D_theta{theta}",
        dim=dim,
        potential=potential,
        drift=drift,
        laplacian=laplacian,
        phi_lower=-0.5 * theta * dim,
        phi_upper=None,
        phi_box_upper=phi_box_upper,
        smoothness_M=0.0,
        exact_endpoint_sampler=exact_ou_endpoint,
    )


def make_nonlinear_asymmetric_1d() -> GradientSDE:
    """1D strong nonlinear asymmetric drift: b(x) = -3 * tanh(x - 1) + 2."""
    def potential(x: np.ndarray) -> np.ndarray:
        u = x[:, 0] - 1.0
        au = np.abs(u)
        log_cosh = au + np.log1p(np.exp(-2.0 * au)) - np.log(2.0)
        return -3.0 * log_cosh + 2.0 * x[:, 0]

    def drift(x: np.ndarray) -> np.ndarray:
        return -3.0 * np.tanh(x - 1.0) + 2.0

    def laplacian(x: np.ndarray) -> np.ndarray:
        th = np.tanh(x[:, 0] - 1.0)
        return -3.0 * (1.0 - th * th)

    return GradientSDE(
        name="NonlinearAsym1D_tanh",
        dim=1,
        potential=potential,
        drift=drift,
        laplacian=laplacian,
        phi_lower=-1.0,
        phi_upper=12.5,
        smoothness_M=0.0,
    )
