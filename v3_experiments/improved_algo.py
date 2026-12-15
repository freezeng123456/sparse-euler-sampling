"""Exact & Unbiased SDE Samplers (v3) for 01_sparse-euler-sampling.

Upgrades v2 with two major algorithmic & numerical breakthroughs while preserving
100% of v2 baselines for apples-to-apples regression comparison:

1. Block/Coordinate-Split Exact Diffusion Sampler (BlockSplitExactDiffusionSampler):
   - Exploits separable / block-diagonal / locally coupled gradient potential structure
     A(x) = sum_{b=1}^B A_b(x_{I_b}) so the transition density factorizes across
     independent coordinate blocks under unit isotropic diffusion dW_t.
   - Reduces high-dimensional Exact EA3 complexity from O(d^2) to O(d): each block
     uses O(1) time-blocks instead of O(d), and homogeneous blocks are batched across
     (n_paths * B, d_b) in a single vectorized NumPy pass.
   - Replaces the scalar Python layer >= 2 3D Bessel bridge loop with a fully
     vectorized exact 3D Bessel bridge sampler (_sample_bb_cond_layer_ge2_batch).
   - Strictly enforces verify_gradient_drift AND detect_and_verify_blocks (Jacobian
     symmetry + off-block zero verification); never silently falls back
     (fallback_rate == 0.0). On dense/non-separable drifts, automatically detects a
     single block (n_blocks_spatial == 1) and runs exact full-dimensional EA1/EA3.

2. Antithetic Rhee-Glynn Unbiased MLMC (AntitheticRheeGlynnMLMCSampler, v3):
   - Combines global antithetic Brownian paths (+W, -W) with Giles-Szpruch
     swapped-increment antithetic Heun (RK2) coupling:
       fine+ uses (dW1, dW2), fine- uses (dW2, dW1), coarse uses dW1 + dW2.
     Swapping cancels the leading O(h^{3/2}) cross term 0.5*h*b'(dW1 - dW2)
     identically, boosting multilevel variance decay from O(4^{-l}) to O(8^{-l})
     (and O(16^{-l}) on linear drifts) while maintaining strict zero bias.
   - Uses a baseline-separated estimator Z = f_0_anti + 1_{L>=1} * Delta_L / p_L
     with pilot-calibrated adaptive truncation parameters (q, r) on an independent
     discarded pilot batch, eliminating 1/p_0 variance inflation on the level-0 term.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np


class NonGradientDriftError(ValueError):
    """Raised when an exact gradient-drift sampler receives a non-gradient drift."""


class BlockSeparabilityError(ValueError):
    """Raised when declared block-separable structure disagrees with the Jacobian."""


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
    n_spatial_blocks: int = 1
    max_spatial_block_dim: int = 1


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
    # Optional block-separable metadata for v3 Block/Coordinate-Split Exact Sampler
    spatial_blocks: Optional[List[List[int]]] = None
    block_sdes: Optional[List["GradientSDE"]] = None
    homogeneous_blocks: bool = False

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
) -> np.ndarray:
    """Numerically verify curl(b) == 0 and (if provided) b == grad A, lap == Delta A.

    Uses batched finite differences for O(1) Python overhead even in high dimensions.
    Returns max_abs_J of shape (dim, dim) across test points for block detection.
    Raises NonGradientDriftError if the drift is not a gradient field.
    """
    rng = np.random.default_rng(seed)
    pts = rng.normal(0.0, 1.5, size=(n_test, dim))
    eye_eps = np.eye(dim, dtype=np.float64) * eps

    # Build batched perturbed points: (n_test, dim, dim) for +eps and -eps
    pts_plus = (pts[:, None, :] + eye_eps[None, :, :]).reshape(n_test * dim, dim)
    pts_minus = (pts[:, None, :] - eye_eps[None, :, :]).reshape(n_test * dim, dim)

    bp = drift_fn(pts_plus).reshape(n_test, dim, dim)   # (n_test, j_perturb, i_comp)
    bm = drift_fn(pts_minus).reshape(n_test, dim, dim)
    # J[t, i, j] = d b_i / d x_j
    J_all = np.swapaxes((bp - bm) / (2.0 * eps), 1, 2)

    if dim >= 2:
        asym = float(np.max(np.abs(J_all - np.swapaxes(J_all, 1, 2))))
        if asym > tol:
            raise NonGradientDriftError(
                f"Drift Jacobian is asymmetric (max |J - J^T| = {asym:.3e} > {tol}); "
                "EA1/EA3 require a gradient drift b(x) = grad A(x). "
                "Use RheeGlynnMLMCSampler / AntitheticRheeGlynnMLMCSampler for "
                "general non-gradient drifts."
            )

    if potential_fn is not None:
        b_vals = drift_fn(pts)
        ap = potential_fn(pts_plus).reshape(n_test, dim)
        am = potential_fn(pts_minus).reshape(n_test, dim)
        grad_fd = (ap - am) / (2.0 * eps)
        err = float(np.max(np.abs(grad_fd - b_vals)))
        if err > tol:
            raise NonGradientDriftError(
                f"grad A(x) disagrees with drift b(x) (max error = {err:.3e} > {tol})."
            )

    if laplacian_fn is not None:
        lap_vals = laplacian_fn(pts)
        div_fd = np.trace(J_all, axis1=1, axis2=2)
        err = float(np.max(np.abs(div_fd - lap_vals)))
        if err > tol * max(1.0, dim):
            raise NonGradientDriftError(
                f"Laplacian Delta A(x) disagrees with div b(x) (error = {err:.3e})."
            )

    return np.max(np.abs(J_all), axis=0)


def detect_and_verify_blocks(
    max_abs_J: np.ndarray,
    expected_blocks: Optional[List[List[int]]] = None,
    zero_tol: float = 1e-8,
) -> List[List[int]]:
    """Detect connected coordinate blocks from max_abs_J and verify expected_blocks."""
    dim = max_abs_J.shape[0]
    adj = (max_abs_J > zero_tol) | (max_abs_J.T > zero_tol)
    visited = np.zeros(dim, dtype=bool)
    detected: List[List[int]] = []

    for start in range(dim):
        if visited[start]:
            continue
        comp: List[int] = []
        stack = [start]
        visited[start] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.where(adj[u])[0]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(int(v))
        comp.sort()
        detected.append(comp)

    if expected_blocks is not None:
        flat = [idx for blk in expected_blocks for idx in blk]
        if sorted(flat) != list(range(dim)):
            raise BlockSeparabilityError(
                "Declared spatial_blocks do not form a valid partition of 0..dim-1."
            )
        block_of = np.empty(dim, dtype=np.int32)
        for bi, blk in enumerate(expected_blocks):
            for idx in blk:
                block_of[idx] = bi
        # Verify zero coupling across distinct declared blocks
        mask_off = block_of[:, None] != block_of[None, :]
        if np.any(mask_off):
            max_off = float(np.max(max_abs_J[mask_off]))
            if max_off > zero_tol:
                raise BlockSeparabilityError(
                    f"Declared spatial_blocks violated: max off-block |J_ij| = "
                    f"{max_off:.3e} > {zero_tol}."
                )
        return [list(blk) for blk in expected_blocks]

    return detected


def verify_block_sdes(
    sde: GradientSDE,
    blocks: List[List[int]],
    n_test: int = 5,
    tol: float = 1e-4,
    seed: int = 1,
) -> None:
    """Verify sde.block_sdes and homogeneous_blocks against the full-dim SDE.

    On random test points, explicitly verifies:
      1. If sde.block_sdes is provided:
         - len(sde.block_sdes) == len(blocks) and bsde.dim == len(blk) for each block;
         - Each unique block SDE satisfies gradient consistency (curl=0, b=grad A,
           lap=div b);
         - bsde.drift(pts[:, blk]) matches sde.drift(pts)[:, blk];
         - bsde.potential increments match full sde.potential increments when only
           coordinates in blk vary;
         - sum_b bsde.laplacian(pts[:, blk]) matches sde.laplacian(pts).
      2. If sde.homogeneous_blocks is True (and len(blocks) > 1):
         - All blocks have identical dimension d_b;
         - Under identical local inputs, every block's full-SDE drift and potential
           dynamics (and every block_sdes[b] if provided) are strictly homogeneous.

    Raises BlockSeparabilityError (subclass of ValueError) on any mismatch.
    """
    n_blocks = len(blocks)
    if sde.block_sdes is None and not (sde.homogeneous_blocks and n_blocks > 1):
        return

    rng = np.random.default_rng(seed)

    if sde.block_sdes is not None:
        if len(sde.block_sdes) != n_blocks:
            raise BlockSeparabilityError(
                f"len(sde.block_sdes)={len(sde.block_sdes)} does not match "
                f"n_spatial_blocks={n_blocks}."
            )

        pts = rng.normal(0.0, 1.5, size=(n_test, sde.dim))
        pts2 = rng.normal(0.0, 1.5, size=(n_test, sde.dim))
        full_drift = np.asarray(sde.drift(pts), dtype=np.float64)
        full_pot = np.asarray(sde.potential(pts), dtype=np.float64)
        full_lap = np.asarray(sde.laplacian(pts), dtype=np.float64)

        verified_ids: set[int] = set()
        lap_sum = np.zeros(n_test, dtype=np.float64)

        for bi, (blk, bsde) in enumerate(zip(blocks, sde.block_sdes)):
            db = len(blk)
            if bsde.dim != db:
                raise BlockSeparabilityError(
                    f"block_sdes[{bi}].dim={bsde.dim} does not match "
                    f"len(blocks[{bi}])={db}."
                )

            if id(bsde) not in verified_ids:
                try:
                    verify_gradient_drift(
                        bsde.drift,
                        bsde.dim,
                        bsde.potential,
                        bsde.laplacian,
                        n_test=n_test,
                        tol=tol,
                        seed=seed + 37 + bi,
                    )
                except NonGradientDriftError as exc:
                    raise BlockSeparabilityError(
                        f"block_sdes[{bi}] failed gradient/potential/laplacian "
                        f"consistency check: {exc}"
                    ) from exc
                verified_ids.add(id(bsde))

            x_blk = pts[:, blk]
            x_blk2 = pts2[:, blk]

            b_blk = np.asarray(bsde.drift(x_blk), dtype=np.float64)
            if b_blk.shape != (n_test, db):
                raise BlockSeparabilityError(
                    f"block_sdes[{bi}].drift returned shape {b_blk.shape}, "
                    f"expected {(n_test, db)}."
                )
            drift_err = float(np.max(np.abs(b_blk - full_drift[:, blk])))
            if drift_err > tol:
                raise BlockSeparabilityError(
                    f"block_sdes[{bi}].drift disagrees with full sde.drift on "
                    f"block {blk} (max error = {drift_err:.3e} > {tol})."
                )

            pts_swapped = pts.copy()
            pts_swapped[:, blk] = x_blk2
            full_pot_diff = np.asarray(sde.potential(pts_swapped), dtype=np.float64) - full_pot
            blk_pot_diff = (
                np.asarray(bsde.potential(x_blk2), dtype=np.float64)
                - np.asarray(bsde.potential(x_blk), dtype=np.float64)
            )
            pot_err = float(np.max(np.abs(blk_pot_diff - full_pot_diff)))
            if pot_err > tol * max(1.0, db):
                raise BlockSeparabilityError(
                    f"block_sdes[{bi}].potential disagrees with full sde.potential "
                    f"on block {blk} (max increment error = {pot_err:.3e} > "
                    f"{tol * max(1.0, db):.3e})."
                )

            lap_blk = np.asarray(bsde.laplacian(x_blk), dtype=np.float64)
            lap_sum += lap_blk

        lap_err = float(np.max(np.abs(lap_sum - full_lap)))
        if lap_err > tol * max(1.0, sde.dim):
            raise BlockSeparabilityError(
                f"Sum of block_sdes laplacians disagrees with full sde.laplacian "
                f"(max error = {lap_err:.3e} > {tol * max(1.0, sde.dim):.3e})."
            )

    if sde.homogeneous_blocks and n_blocks > 1:
        db0 = len(blocks[0])
        for bi, blk in enumerate(blocks[1:], start=1):
            if len(blk) != db0:
                raise BlockSeparabilityError(
                    f"homogeneous_blocks=True violated: block 0 has dim {db0} "
                    f"but block {bi} has dim {len(blk)}."
                )

        u1 = rng.normal(0.0, 1.5, size=(n_test, db0))
        u2 = rng.normal(0.0, 1.5, size=(n_test, db0))
        x_rep = np.empty((n_test, sde.dim), dtype=np.float64)
        for blk in blocks:
            x_rep[:, blk] = u1

        full_drift_rep = np.asarray(sde.drift(x_rep), dtype=np.float64)
        full_pot_rep = np.asarray(sde.potential(x_rep), dtype=np.float64)

        if sde.block_sdes is not None:
            ref_bsde = sde.block_sdes[0]
            ref_drift = np.asarray(ref_bsde.drift(u1), dtype=np.float64)
            ref_pot_diff = (
                np.asarray(ref_bsde.potential(u2), dtype=np.float64)
                - np.asarray(ref_bsde.potential(u1), dtype=np.float64)
            )
            ref_lap = np.asarray(ref_bsde.laplacian(u1), dtype=np.float64)
        else:
            ref_drift = full_drift_rep[:, blocks[0]]
            x_swap0 = x_rep.copy()
            x_swap0[:, blocks[0]] = u2
            ref_pot_diff = np.asarray(sde.potential(x_swap0), dtype=np.float64) - full_pot_rep
            ref_lap = None

        for bi, blk in enumerate(blocks):
            d_err = float(np.max(np.abs(full_drift_rep[:, blk] - ref_drift)))
            if d_err > tol:
                raise BlockSeparabilityError(
                    f"homogeneous_blocks=True violated: block {bi} drift differs "
                    f"from reference block under identical local input "
                    f"(max error = {d_err:.3e} > {tol})."
                )

            x_swap = x_rep.copy()
            x_swap[:, blk] = u2
            p_diff = np.asarray(sde.potential(x_swap), dtype=np.float64) - full_pot_rep
            p_err = float(np.max(np.abs(p_diff - ref_pot_diff)))
            if p_err > tol * max(1.0, db0):
                raise BlockSeparabilityError(
                    f"homogeneous_blocks=True violated: block {bi} potential "
                    f"differs from reference block under identical local input "
                    f"(max increment error = {p_err:.3e} > {tol * max(1.0, db0):.3e})."
                )

            if sde.block_sdes is not None:
                bsde = sde.block_sdes[bi]
                bd_err = float(np.max(np.abs(np.asarray(bsde.drift(u1), dtype=np.float64) - ref_drift)))
                if bd_err > tol:
                    raise BlockSeparabilityError(
                        f"homogeneous_blocks=True violated: block_sdes[{bi}].drift "
                        f"differs from block_sdes[0].drift (max error = {bd_err:.3e})."
                    )
                bp_diff = (
                    np.asarray(bsde.potential(u2), dtype=np.float64)
                    - np.asarray(bsde.potential(u1), dtype=np.float64)
                )
                bp_err = float(np.max(np.abs(bp_diff - ref_pot_diff)))
                if bp_err > tol * max(1.0, db0):
                    raise BlockSeparabilityError(
                        f"homogeneous_blocks=True violated: block_sdes[{bi}].potential "
                        f"differs from block_sdes[0].potential (max error = {bp_err:.3e})."
                    )
                bl_err = float(np.max(np.abs(np.asarray(bsde.laplacian(u1), dtype=np.float64) - ref_lap)))
                if bl_err > tol * max(1.0, db0):
                    raise BlockSeparabilityError(
                        f"homogeneous_blocks=True violated: block_sdes[{bi}].laplacian "
                        f"differs from block_sdes[0].laplacian (max error = {bl_err:.3e})."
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
    if not np.any(inside):
        return np.zeros_like(x, dtype=np.float64)
    if np.all(inside):
        xi, yi, Li, Ui = x, y, L, U
        dti = dt
    else:
        xi, yi, Li, Ui = x[inside], y[inside], L[inside], U[inside]
        dti = dt[inside] if isinstance(dt, np.ndarray) else dt

    delta = Ui - Li
    xL = xi - Li
    yL = yi - Li
    Ux = Ui - xi
    Uy = Ui - yi
    yx = yi - xi
    inv_dt = 2.0 / dti
    res = np.ones_like(xi, dtype=np.float64)

    for k in range(1, n_terms + 1):
        km1_d = (k - 1) * delta
        k_d = k * delta
        n1 = -inv_dt * (km1_d + xL) * (km1_d + yL)
        n2 = -inv_dt * (km1_d + Ux) * (km1_d + Uy)
        p1 = -inv_dt * k_d * (k_d + yx)
        p2 = -inv_dt * k_d * (k_d - yx)
        # Early exit when all remaining alternating series terms are below float64 epsilon
        if (
            float(np.max(n1)) < -40.0
            and float(np.max(n2)) < -40.0
            and float(np.max(p1)) < -40.0
            and float(np.max(p2)) < -40.0
        ):
            break
        res -= np.exp(np.maximum(n1, -700.0)) + np.exp(np.maximum(n2, -700.0))
        res += np.exp(np.maximum(p1, -700.0)) + np.exp(np.maximum(p2, -700.0))

    res = np.clip(res, 0.0, 1.0)
    if np.all(inside):
        return res
    out = np.zeros_like(x, dtype=np.float64)
    out[inside] = res
    return out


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


def bessel3_stay_prob_vec(
    u: np.ndarray,
    v: np.ndarray,
    theta: np.ndarray,
    dt: np.ndarray,
    n_terms: int = 8,
) -> np.ndarray:
    """Vectorized exact P(sup R_s < theta on [0, dt] | R_0=u, R_dt=v) for 3D Bessel bridge."""
    out = np.zeros_like(u, dtype=np.float64)
    valid = (u < theta) & (v < theta) & ((u > 0.0) | (v > 0.0)) & (dt > 0.0)
    if not np.any(valid):
        return out

    is_zero = valid & ((u <= 1e-14) | (v <= 1e-14))
    is_pos = valid & ~is_zero

    if np.any(is_zero):
        c = np.maximum(u[is_zero], v[is_zero])
        th = theta[is_zero]
        dt_z = dt[is_zero]
        res = np.ones_like(c)
        inv_2dt = 0.5 / dt_z
        for n in range(1, n_terms + 1):
            a = 2.0 * n * th
            e1 = -a * (a - 2.0 * c) * inv_2dt
            e2 = -a * (a + 2.0 * c) * inv_2dt
            if float(np.max(e1)) < -42.0 and float(np.max(e2)) < -42.0:
                break
            t1 = ((a - c) / c) * np.where(e1 > -700.0, np.exp(np.maximum(e1, -700.0)), 0.0)
            t2 = ((a + c) / c) * np.where(e2 > -700.0, np.exp(np.maximum(e2, -700.0)), 0.0)
            res -= t1 - t2
        out[is_zero] = np.clip(res, 0.0, 1.0)

    if np.any(is_pos):
        up = u[is_pos]
        vp = v[is_pos]
        th = theta[is_pos]
        dt_p = dt[is_pos]
        inv_dt = 2.0 / dt_p
        denom = -np.expm1(-inv_dt * up * vp)
        num = denom.copy()
        for n in range(1, n_terms + 1):
            nt = n * th
            e1 = -inv_dt * nt * (nt + vp - up)
            e2 = -inv_dt * nt * (nt - vp + up)
            e3 = -inv_dt * (nt - up) * (nt - vp)
            e4 = -inv_dt * (nt + up) * (nt + vp)
            if (
                float(np.max(e1)) < -42.0
                and float(np.max(e2)) < -42.0
                and float(np.max(e3)) < -42.0
                and float(np.max(e4)) < -42.0
            ):
                break
            tp = (
                np.where(e1 > -700.0, np.exp(np.maximum(e1, -700.0)), 0.0)
                + np.where(e2 > -700.0, np.exp(np.maximum(e2, -700.0)), 0.0)
            )
            tn = (
                np.where(e3 > -700.0, np.exp(np.maximum(e3, -700.0)), 0.0)
                + np.where(e4 > -700.0, np.exp(np.maximum(e4, -700.0)), 0.0)
            )
            num += tp - tn
        out[is_pos] = np.clip(num / np.maximum(denom, 1e-300), 0.0, 1.0)

    return out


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
    """Vectorized exact sampling of (B_{t_1}, ..., B_{t_k}) | {layer == 1}."""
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
        alive = np.ones(na, dtype=bool)
        p_acc = np.ones(na, dtype=np.float64)

        for i in range(k_max):
            valid = alive & (i < ca)
            if not np.any(valid):
                break
            t_cur = ta[valid, i]
            rem = dt - t_prev[valid]
            h = t_cur - t_prev[valid]
            mean = b_prev[valid] + (h / rem) * (ya[valid] - b_prev[valid])
            sd = np.sqrt(h * (dt - t_cur) / rem)
            b_cur = mean + sd * rng.standard_normal(int(np.sum(valid)))
            pts[valid, i] = b_cur
            in_cur = (b_cur > La[valid]) & (b_cur < Ua[valid])
            p_step = np.zeros_like(b_cur)
            if np.any(in_cur):
                p_step[in_cur] = bb_stay_prob_vec(
                    La[valid][in_cur],
                    Ua[valid][in_cur],
                    b_prev[valid][in_cur],
                    b_cur[in_cur],
                    h[in_cur],
                )
            p_acc[valid] *= p_step
            alive[valid] &= in_cur
            b_prev[valid] = b_cur
            t_prev[valid] = t_cur

        if np.any(alive):
            p_acc[alive] *= bb_stay_prob_vec(
                La[alive], Ua[alive], b_prev[alive], ya[alive], dt - t_prev[alive]
            )
        acc = alive & (rng.random(na) <= p_acc)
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
    """Exact sampling of (B_{t_1}, ..., B_{t_N}) | {layer == k} for k >= 2 (v2 scalar)."""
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


def _sample_bb_cond_layer_ge2_batch(
    x: np.ndarray,
    y: np.ndarray,
    dt: float,
    times: np.ndarray,
    counts: np.ndarray,
    layers: np.ndarray,
    gamma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized exact sampling of (B_{t_1}, ..., B_{t_k}) | {layer == L >= 2} (v3).

    Eliminates the Python per-element loop of v2 while remaining mathematically
    identical to the exact 3D Bessel bridge decomposition.
    """
    M, k_max = times.shape
    out = np.empty((M, k_max), dtype=np.float64)

    m0 = np.minimum(x, y)
    M0 = np.maximum(x, y)
    sqrt_dt = np.sqrt(dt)
    ak = layers * (gamma * sqrt_dt)
    Lk = m0 - ak
    Uk = M0 + ak
    a_prev = (layers - 1) * (gamma * sqrt_dt)
    L_prev = m0 - a_prev
    U_prev = M0 + a_prev

    e_min_hi = -2.0 * (x - L_prev) * (y - L_prev) / dt
    e_min_lo = -2.0 * (x - Lk) * (y - Lk) / dt
    p_min_hi = np.where(e_min_hi > -700.0, np.exp(np.maximum(e_min_hi, -700.0)), 0.0)
    p_min_lo = np.where(e_min_lo > -700.0, np.exp(np.maximum(e_min_lo, -700.0)), 0.0)
    p_min = np.maximum(p_min_hi - p_min_lo, 0.0)

    e_max_hi = -2.0 * (U_prev - x) * (U_prev - y) / dt
    e_max_lo = -2.0 * (Uk - x) * (Uk - y) / dt
    p_max_hi = np.where(e_max_hi > -700.0, np.exp(np.maximum(e_max_hi, -700.0)), 0.0)
    p_max_lo = np.where(e_max_lo > -700.0, np.exp(np.maximum(e_max_lo, -700.0)), 0.0)
    p_max = np.maximum(p_max_hi - p_max_lo, 0.0)

    p_sum = p_min + p_max
    p_choose_min = np.where(p_sum > 0.0, p_min / np.maximum(p_sum, 1e-300), 0.5)

    active = np.arange(M)
    while len(active) > 0:
        xa = x[active]
        ya = y[active]
        ta = times[active]
        ca = counts[active]
        Uka = Uk[active]
        Lpa = L_prev[active]
        na = len(active)

        choose_min = rng.random(na) < p_choose_min[active]
        p_lo = np.where(choose_min, p_min_lo[active], p_max_lo[active])
        p_hi = np.where(choose_min, p_min_hi[active], p_max_hi[active])
        v = np.maximum(p_lo + rng.random(na) * (p_hi - p_lo), 1e-300)
        E = -0.5 * dt * np.log(v)
        disc = np.sqrt((xa - ya) ** 2 + 4.0 * E)
        ext_val = np.where(choose_min, 0.5 * (xa + ya - disc), 0.5 * (xa + ya + disc))
        a = np.where(choose_min, xa - ext_val, ext_val - xa)
        b = np.where(choose_min, ya - ext_val, ext_val - ya)

        valid_ab = (a > 0.0) & (b > 0.0)
        a_safe = np.maximum(a, 1e-12)
        b_safe = np.maximum(b, 1e-12)

        branch = rng.random(na) < b_safe / (a_safe + b_safe)
        u_w = rng.wald(a_safe / b_safe, (a_safe * a_safe) / dt)
        v_w = rng.wald(b_safe / a_safe, (b_safe * b_safe) / dt)
        tau = np.where(branch, dt * u_w / (1.0 + u_w), dt / (1.0 + v_w))
        theta = np.where(choose_min, Uka - ext_val, ext_val - Lpa)

        # Count left probes per row (since ta is sorted ascending and padded with dt >= tau)
        col_idx = np.arange(k_max)[None, :]
        valid_probe = col_idx < ca[:, None]
        is_left = valid_probe & (ta < tau[:, None])
        n_left = np.sum(is_left, axis=1)
        n_right = ca - n_left
        max_left = int(np.max(n_left)) if na > 0 else 0
        max_right = int(np.max(n_right)) if na > 0 else 0

        pts = np.empty((na, k_max), dtype=np.float64)
        p_acc = np.where(valid_ab, 1.0, 0.0)
        in_bounds = valid_ab.copy()

        # Left 3D Bessel bridge: from 0 to a_safe on [0, tau], traversing tau - t ascending
        t_prev = np.zeros(na, dtype=np.float64)
        z1_prev = np.zeros(na, dtype=np.float64)
        z2_prev = np.zeros(na, dtype=np.float64)
        z3_prev = np.zeros(na, dtype=np.float64)
        r_prev = np.zeros(na, dtype=np.float64)

        for step in range(max_left):
            mask = step < n_left
            if not np.any(mask):
                break
            rows = np.where(mask)[0]
            cols = n_left[rows] - 1 - step
            t_cur = tau[rows] - ta[rows, cols]
            T_loc = tau[rows]
            rem = T_loc - t_prev[rows]
            h = t_cur - t_prev[rows]
            sd = np.sqrt(np.maximum(h * (T_loc - t_cur) / rem, 0.0))
            frac = h / rem

            m1 = z1_prev[rows] + frac * (a_safe[rows] - z1_prev[rows])
            m2 = z2_prev[rows] * (1.0 - frac)
            m3 = z3_prev[rows] * (1.0 - frac)
            z1_c = m1 + sd * rng.standard_normal(len(rows))
            z2_c = m2 + sd * rng.standard_normal(len(rows))
            z3_c = m3 + sd * rng.standard_normal(len(rows))
            r_c = np.sqrt(z1_c * z1_c + z2_c * z2_c + z3_c * z3_c)

            val_c = np.where(choose_min[rows], ext_val[rows] + r_c, ext_val[rows] - r_c)
            pts[rows, cols] = val_c
            ok_c = np.where(choose_min[rows], val_c < Uka[rows], val_c > Lpa[rows])
            in_bounds[rows] &= ok_c

            p_acc[rows] *= bessel3_stay_prob_vec(r_prev[rows], r_c, theta[rows], h)
            t_prev[rows] = t_cur
            z1_prev[rows] = z1_c
            z2_prev[rows] = z2_c
            z3_prev[rows] = z3_c
            r_prev[rows] = r_c

        p_acc *= bessel3_stay_prob_vec(r_prev, a_safe, theta, tau - t_prev)

        # Right 3D Bessel bridge: from 0 to b_safe on [0, dt - tau], traversing t - tau ascending
        T_right = dt - tau
        t_prev = np.zeros(na, dtype=np.float64)
        z1_prev = np.zeros(na, dtype=np.float64)
        z2_prev = np.zeros(na, dtype=np.float64)
        z3_prev = np.zeros(na, dtype=np.float64)
        r_prev = np.zeros(na, dtype=np.float64)

        for step in range(max_right):
            mask = step < n_right
            if not np.any(mask):
                break
            rows = np.where(mask)[0]
            cols = n_left[rows] + step
            t_cur = ta[rows, cols] - tau[rows]
            T_loc = T_right[rows]
            rem = T_loc - t_prev[rows]
            h = t_cur - t_prev[rows]
            sd = np.sqrt(np.maximum(h * (T_loc - t_cur) / rem, 0.0))
            frac = h / rem

            m1 = z1_prev[rows] + frac * (b_safe[rows] - z1_prev[rows])
            m2 = z2_prev[rows] * (1.0 - frac)
            m3 = z3_prev[rows] * (1.0 - frac)
            z1_c = m1 + sd * rng.standard_normal(len(rows))
            z2_c = m2 + sd * rng.standard_normal(len(rows))
            z3_c = m3 + sd * rng.standard_normal(len(rows))
            r_c = np.sqrt(z1_c * z1_c + z2_c * z2_c + z3_c * z3_c)

            val_c = np.where(choose_min[rows], ext_val[rows] + r_c, ext_val[rows] - r_c)
            pts[rows, cols] = val_c
            ok_c = np.where(choose_min[rows], val_c < Uka[rows], val_c > Lpa[rows])
            in_bounds[rows] &= ok_c

            p_acc[rows] *= bessel3_stay_prob_vec(r_prev[rows], r_c, theta[rows], h)
            t_prev[rows] = t_cur
            z1_prev[rows] = z1_c
            z2_prev[rows] = z2_c
            z3_prev[rows] = z3_c
            r_prev[rows] = r_c

        p_acc *= bessel3_stay_prob_vec(r_prev, b_safe, theta, T_right - t_prev)
        acc = in_bounds & (rng.random(na) <= p_acc)
        if np.any(acc):
            out[active[acc]] = pts[acc]
        active = active[~acc]

    return out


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
# Exact Beskos-Roberts Samplers (v2 baseline & v3 vectorized core)
# ---------------------------------------------------------------------------

class ExactGradientDiffusionSampler:
    """Mathematically exact sampler for dX_t = grad A(X_t) dt + dW_t.

    When vectorize_layer_ge2=False (default), reproduces v2 Exact_EA3_v2 / EA1_v2
    for apples-to-apples baseline benchmarking.
    When vectorize_layer_ge2=True, uses the v3 vectorized 3D Bessel bridge kernel.
    """

    def __init__(
        self,
        sde: GradientSDE,
        max_attempts: int = 32,
        target_intensity: float = 0.9,
        layer_gamma: float = 1.3,
        verify_gradient: bool = True,
        vectorize_layer_ge2: bool = False,
    ) -> None:
        if verify_gradient:
            verify_gradient_drift(
                sde.drift, sde.dim, sde.potential, sde.laplacian
            )
        self.sde = sde
        self.max_attempts = max_attempts
        self.target_intensity = target_intensity
        self.layer_gamma = layer_gamma
        self.vectorize_layer_ge2 = vectorize_layer_ge2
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

            a_layers = layers * (gamma * sqrt_dt)
            U_L = self.sde.phi_box_upper(m0 - a_layers, M0 + a_layers)
            r_L = np.maximum(U_L - l, 0.0)

            n_probes = rng.poisson(r_L * dt)
            acc = n_probes == 0
            need = np.where(~acc)[0]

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

                B_all = np.empty((m_need, k_max, d), dtype=np.float64)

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

                is_ge2 = ~is_l1
                if np.any(is_ge2):
                    p_idx2, c_idx2 = np.where(is_ge2)
                    if self.vectorize_layer_ge2:
                        pts_ge2 = _sample_bb_cond_layer_ge2_batch(
                            x_need[p_idx2, c_idx2],
                            y_need[p_idx2, c_idx2],
                            dt,
                            times_mat[p_idx2],
                            n_need[p_idx2],
                            L_need[p_idx2, c_idx2],
                            gamma,
                            rng,
                        )
                        B_all[p_idx2, :, c_idx2] = pts_ge2
                    else:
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

                valid_mask = ~mask_pad
                vp_idx, vk_idx = np.where(valid_mask)
                B_flat = B_all[vp_idx, vk_idx, :]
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
        x0_arr = np.asarray(x0, dtype=np.float64)
        if x0_arr.ndim == 1:
            x0_arr = x0_arr.reshape(1, self.sde.dim)
            x = np.broadcast_to(x0_arr, (n_paths, self.sde.dim)).copy()
            x0_sched = x0_arr[0]
        else:
            x = x0_arr.copy()
            x0_sched = np.mean(x0_arr, axis=0)
        dts = self._build_deterministic_schedule(x0_sched, T)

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
            n_spatial_blocks=1,
            max_spatial_block_dim=self.sde.dim,
        )
        return x, stats


# ---------------------------------------------------------------------------
# v3: Block/Coordinate-Split Exact Diffusion Sampler (O(d) on structured SDEs)
# ---------------------------------------------------------------------------

class BlockSplitExactDiffusionSampler:
    """High-dimensional structured Exact EA1/EA3 sampler (v3).

    1. Strictly runs verify_gradient_drift on the full d-dimensional SDE.
    2. Detects and verifies connected coordinate blocks from the numerical Jacobian.
    3. When the potential factorizes as A(x) = sum_b A_b(x_{I_b}), runs exact
       EA1/EA3 independently per block (batched across n_paths * B for homogeneous
       blocks) with vectorized layer >= 2 3D Bessel bridges, reducing complexity
       from O(d^2) to O(d) with fallback_rate == 0.0.
    4. When the drift is dense/non-separable (single connected component of size d),
       honestly executes full-dimensional exact EA1/EA3 without any approximation.
    """

    def __init__(
        self,
        sde: GradientSDE,
        max_attempts: int = 32,
        target_intensity: float = 0.9,
        layer_gamma: float = 1.3,
        verify_gradient: bool = True,
    ) -> None:
        self.sde = sde
        self.max_attempts = max_attempts
        self.target_intensity = target_intensity
        self.layer_gamma = layer_gamma

        if verify_gradient:
            max_abs_J = verify_gradient_drift(
                sde.drift, sde.dim, sde.potential, sde.laplacian
            )
            self.blocks = detect_and_verify_blocks(
                max_abs_J, expected_blocks=sde.spatial_blocks
            )
            verify_block_sdes(sde, self.blocks)
        else:
            self.blocks = (
                [list(b) for b in sde.spatial_blocks]
                if sde.spatial_blocks is not None
                else [list(range(sde.dim))]
            )

        self.n_spatial_blocks = len(self.blocks)
        self.max_block_dim = max(len(b) for b in self.blocks)
        self.can_split = (
            self.n_spatial_blocks > 1
            and sde.block_sdes is not None
            and len(sde.block_sdes) == self.n_spatial_blocks
        )

        if self.can_split:
            self.mode = "BlockSplit_" + (
                "EA1" if sde.block_sdes[0].phi_upper is not None else "EA3"
            )
            if sde.homogeneous_blocks:
                self._homo_sampler = ExactGradientDiffusionSampler(
                    sde.block_sdes[0],
                    max_attempts=max_attempts,
                    target_intensity=target_intensity,
                    layer_gamma=layer_gamma,
                    verify_gradient=False,  # full SDE already verified
                    vectorize_layer_ge2=True,
                )
            else:
                self._block_samplers = [
                    ExactGradientDiffusionSampler(
                        bsde,
                        max_attempts=max_attempts,
                        target_intensity=target_intensity,
                        layer_gamma=layer_gamma,
                        verify_gradient=False,
                        vectorize_layer_ge2=True,
                    )
                    for bsde in sde.block_sdes
                ]
        else:
            self.mode = "Full_" + ("EA1" if sde.phi_upper is not None else "EA3")
            self._full_sampler = ExactGradientDiffusionSampler(
                sde,
                max_attempts=max_attempts,
                target_intensity=target_intensity,
                layer_gamma=layer_gamma,
                verify_gradient=False,  # already verified above
                vectorize_layer_ge2=True,
            )

    def sample(
        self,
        x0: np.ndarray,
        T: float,
        n_paths: int,
        seed: int = 42,
    ) -> Tuple[np.ndarray, SamplerStats]:
        """Generate n_paths exact i.i.d. draws of X_T."""
        x0_arr = np.asarray(x0, dtype=np.float64).reshape(self.sde.dim)
        if not self.can_split:
            X, st = self._full_sampler.sample(x0_arr, T, n_paths, seed=seed)
            st.n_spatial_blocks = self.n_spatial_blocks
            st.max_spatial_block_dim = self.max_block_dim
            return X, st

        if self.sde.homogeneous_blocks:
            B = self.n_spatial_blocks
            db = len(self.blocks[0])
            # Gather initial conditions per block: shape (B, db) -> tile to (n_paths * B, db)
            idx_mat = np.array(self.blocks, dtype=np.int64)  # (B, db)
            x0_blocks = x0_arr[idx_mat]  # (B, db)
            x0_batched = np.tile(x0_blocks, (n_paths, 1))  # (n_paths * B, db)
            X_batched, st_b = self._homo_sampler.sample(
                x0_batched, T, n_paths * B, seed=seed
            )
            X_out = np.empty((n_paths, self.sde.dim), dtype=np.float64)
            X_reshaped = X_batched.reshape(n_paths, B, db)
            for bi, blk in enumerate(self.blocks):
                X_out[:, blk] = X_reshaped[:, bi, :]

            # Equivalent full d-D drift evals per path:
            # Each block eval evaluates db coordinates out of d, so B block evals == 1 full eval.
            equiv_evals_per_path = st_b.total_drift_evals * (db / self.sde.dim) / n_paths
            stats = SamplerStats(
                n_paths=n_paths,
                n_blocks_initial=st_b.n_blocks_initial,
                n_block_splits=st_b.n_block_splits,
                total_attempts=st_b.total_attempts,
                accepted_blocks=st_b.accepted_blocks,
                acceptance_rate=st_b.acceptance_rate,
                mean_attempts_per_block=st_b.mean_attempts_per_block,
                fallback_count=0,
                fallback_rate=0.0,
                total_drift_evals=int(round(st_b.total_drift_evals * db / self.sde.dim)),
                mean_drift_evals_per_path=float(equiv_evals_per_path),
                n_spatial_blocks=B,
                max_spatial_block_dim=db,
            )
            return X_out, stats

        # Heterogeneous block-separable SDE
        X_out = np.empty((n_paths, self.sde.dim), dtype=np.float64)
        tot_att = 0
        tot_acc = 0
        tot_splits = 0
        tot_init_blocks = 0
        equiv_evals_total = 0.0
        for bi, (blk, bsampler) in enumerate(zip(self.blocks, self._block_samplers)):
            Xb, stb = bsampler.sample(x0_arr[blk], T, n_paths, seed=seed + 1009 * bi)
            X_out[:, blk] = Xb
            tot_att += stb.total_attempts
            tot_acc += stb.accepted_blocks
            tot_splits += stb.n_block_splits
            tot_init_blocks = max(tot_init_blocks, stb.n_blocks_initial)
            equiv_evals_total += stb.total_drift_evals * (len(blk) / self.sde.dim)

        stats = SamplerStats(
            n_paths=n_paths,
            n_blocks_initial=tot_init_blocks,
            n_block_splits=tot_splits,
            total_attempts=tot_att,
            accepted_blocks=tot_acc,
            acceptance_rate=tot_acc / max(tot_att, 1),
            mean_attempts_per_block=tot_att / max(tot_acc, 1),
            fallback_count=0,
            fallback_rate=0.0,
            total_drift_evals=int(round(equiv_evals_total)),
            mean_drift_evals_per_path=float(equiv_evals_total / n_paths),
            n_spatial_blocks=self.n_spatial_blocks,
            max_spatial_block_dim=self.max_block_dim,
        )
        return X_out, stats


# ---------------------------------------------------------------------------
# v2 Baseline: Rhee-Glynn (2015) Unbiased MLMC for General (Non-Gradient) SDEs
# ---------------------------------------------------------------------------

class RheeGlynnMLMCSampler:
    """Unbiased Multilevel Monte Carlo (Rhee & Glynn, 2015) — v2 baseline."""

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
        y_sum = np.sum(y_mean, axis=1)
        mean_sum_est = float(np.mean(y_sum))
        mean_sum_se = float(np.std(y_sum, ddof=1) / np.sqrt(n_samples))
        sq_est = float(np.mean(y_sq))
        sq_se = float(np.std(y_sq, ddof=1) / np.sqrt(n_samples))
        return {
            "mean": mean_est,
            "mean_se": mean_se,
            "mean_sum": mean_sum_est,
            "mean_sum_se": mean_sum_se,
            "second_moment": sq_est,
            "second_moment_se": sq_se,
            "max_level_reached": max_level,
            "mean_drift_evals_per_path": total_drift_evals / n_samples,
            "fallback_rate": 0.0,
        }


# ---------------------------------------------------------------------------
# v3: Antithetic Heun + Adaptive Truncation Rhee-Glynn Unbiased MLMC
# ---------------------------------------------------------------------------

class AntitheticRheeGlynnMLMCSampler:
    """Antithetic Swapped-Increment Heun Rhee-Glynn Unbiased MLMC (v3).

    For additive-noise SDEs dX_t = b(X_t) dt + dW_t (gradient OR non-gradient):
    1. Level 0 uses global antithetic (+W, -W) stochastic Heun (RK2) paths with
       weight 1 (baseline-separated estimator, eliminating 1/p_0 variance inflation).
    2. Levels l >= 1 are sampled with probability q * (1 - r) * r^{l - 1} using
       Giles-Szpruch swapped-increment antithetic Heun coupling:
         fine+ uses (dW1, dW2), fine- uses (dW2, dW1), coarse uses dW1 + dW2.
       Swapping cancels the leading O(h^{3/2}) strong error term identically,
       giving Var(Delta_l) = O(8^{-l}) (and O(16^{-l}) on linear drifts).
    3. Adaptive truncation parameters (q, r) are calibrated on a small independent
       pilot batch (discarded before main estimation => strictly zero bias).
    """

    def __init__(
        self,
        drift_fn: Callable[[np.ndarray], np.ndarray],
        dim: int,
        base_steps: int = 4,
        pilot_samples: int = 128,
        q_bounds: Tuple[float, float] = (0.10, 0.45),
        r_bounds: Tuple[float, float] = (0.20, 0.35),
    ) -> None:
        self.drift_fn = drift_fn
        self.dim = dim
        self.base_steps = base_steps
        self.pilot_samples = pilot_samples
        self.q_bounds = q_bounds
        self.r_bounds = r_bounds

    def _heun_antithetic_level0(
        self,
        x0_arr: np.ndarray,
        T: float,
        m: int,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """Run (+W, -W) antithetic stochastic Heun at level 0."""
        n_steps = self.base_steps
        dt = T / n_steps
        half_dt = 0.5 * dt
        sqrt_dt = np.sqrt(dt)

        xp = np.broadcast_to(x0_arr, (m, self.dim)).copy()
        xm = np.broadcast_to(x0_arr, (m, self.dim)).copy()
        evals = 0
        for _ in range(n_steps):
            dW = rng.standard_normal((m, self.dim)) * sqrt_dt
            bp1 = self.drift_fn(xp)
            xp_pred = xp + dt * bp1 + dW
            bp2 = self.drift_fn(xp_pred)
            xp = xp + half_dt * (bp1 + bp2) + dW

            bm1 = self.drift_fn(xm)
            xm_pred = xm + dt * bm1 - dW
            bm2 = self.drift_fn(xm_pred)
            xm = xm + half_dt * (bm1 + bm2) - dW
            evals += 4 * m

        mean_0 = 0.5 * (xp + xm)
        sq_0 = 0.5 * (np.sum(xp * xp, axis=1) + np.sum(xm * xm, axis=1))
        return mean_0, sq_0, evals

    def _heun_swapped_coupled_level(
        self,
        x0_arr: np.ndarray,
        T: float,
        lv: int,
        m: int,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """Run Giles-Szpruch swapped-increment antithetic Heun coupling at level lv >= 1."""
        n_fine = self.base_steps * (1 << lv)
        n_coarse = n_fine // 2
        dt_f = T / n_fine
        half_dt_f = 0.5 * dt_f
        dt_c = 2.0 * dt_f
        half_dt_c = 0.5 * dt_c
        sqrt_dt_f = np.sqrt(dt_f)

        xf1 = np.broadcast_to(x0_arr, (m, self.dim)).copy()
        xf2 = np.broadcast_to(x0_arr, (m, self.dim)).copy()
        xc = np.broadcast_to(x0_arr, (m, self.dim)).copy()
        evals = 0

        for _ in range(n_coarse):
            dW1 = rng.standard_normal((m, self.dim)) * sqrt_dt_f
            dW2 = rng.standard_normal((m, self.dim)) * sqrt_dt_f

            # Fine path 1: (dW1, dW2)
            b1 = self.drift_fn(xf1)
            b2 = self.drift_fn(xf1 + dt_f * b1 + dW1)
            xf1 = xf1 + half_dt_f * (b1 + b2) + dW1
            b1 = self.drift_fn(xf1)
            b2 = self.drift_fn(xf1 + dt_f * b1 + dW2)
            xf1 = xf1 + half_dt_f * (b1 + b2) + dW2

            # Fine path 2 (swapped increments): (dW2, dW1)
            b1 = self.drift_fn(xf2)
            b2 = self.drift_fn(xf2 + dt_f * b1 + dW2)
            xf2 = xf2 + half_dt_f * (b1 + b2) + dW2
            b1 = self.drift_fn(xf2)
            b2 = self.drift_fn(xf2 + dt_f * b1 + dW1)
            xf2 = xf2 + half_dt_f * (b1 + b2) + dW1

            # Coarse path: dW1 + dW2
            dWc = dW1 + dW2
            bc1 = self.drift_fn(xc)
            bc2 = self.drift_fn(xc + dt_c * bc1 + dWc)
            xc = xc + half_dt_c * (bc1 + bc2) + dWc

            evals += 10 * m

        d_mean = 0.5 * (xf1 + xf2) - xc
        d_sq = 0.5 * (np.sum(xf1 * xf1, axis=1) + np.sum(xf2 * xf2, axis=1)) - np.sum(
            xc * xc, axis=1
        )
        return d_mean, d_sq, evals

    def _calibrate_truncation(
        self,
        x0_arr: np.ndarray,
        T: float,
        pilot_seed: int,
    ) -> Tuple[float, float, int]:
        """Calibrate (q, r) on an independent discarded pilot batch (zero bias)."""
        rng_p = np.random.default_rng(pilot_seed)
        npilot = self.pilot_samples
        m0, sq0, e0 = self._heun_antithetic_level0(x0_arr, T, npilot, rng_p)
        dm1, dsq1, e1 = self._heun_swapped_coupled_level(x0_arr, T, 1, npilot, rng_p)
        dm2, dsq2, e2 = self._heun_swapped_coupled_level(x0_arr, T, 2, max(32, npilot // 2), rng_p)

        # Normalize variance across mean and second-moment functionals
        v0_m = float(np.mean(np.var(m0, axis=0, ddof=1)))
        v0_sq = float(np.var(sq0, ddof=1)) / max(self.dim, 1)
        v0 = max(v0_m + v0_sq, 1e-12)

        v1_m = float(np.mean(np.mean(dm1 * dm1, axis=0)))
        v1_sq = float(np.mean(dsq1 * dsq1)) / max(self.dim, 1)
        v1 = max(v1_m + v1_sq, 1e-16)

        v2_m = float(np.mean(np.mean(dm2 * dm2, axis=0)))
        v2_sq = float(np.mean(dsq2 * dsq2)) / max(self.dim, 1)
        v2 = max(v2_m + v2_sq, 1e-18)

        beta = float(np.clip(np.log2(v1 / v2), 2.0, 3.5))
        # Optimal geometric decay r* = 2^{-(beta + 1)/2} for cost C_l ~ 2^l
        r_opt = float(np.clip(2.0 ** (-0.5 * (beta + 1.0)), self.r_bounds[0], self.r_bounds[1]))

        # Optimal activation probability q* minimizing Var(Z) * E[Cost]
        c0 = 4.0 * self.base_steps
        c_corr = 10.0 * self.base_steps * (1.0 - r_opt) / max(1.0 - 2.0 * r_opt, 1e-6)
        v_corr_unit = v1 / max(1.0 - r_opt, 1e-6)
        q_opt = float(np.sqrt((v_corr_unit * c0) / max(v0 * c_corr, 1e-16)))
        q_opt = float(np.clip(q_opt, self.q_bounds[0], self.q_bounds[1]))
        return q_opt, r_opt, e0 + e1 + e2

    def estimate_moments(
        self,
        x0: np.ndarray,
        T: float,
        n_samples: int,
        seed: int = 42,
    ) -> Dict[str, object]:
        """Compute strictly unbiased estimates of E[X_T] and E[||X_T||^2]."""
        x0_arr = np.asarray(x0, dtype=np.float64).reshape(self.dim)

        # Independent pilot calibration (discarded; its evals are still counted honestly)
        q, r, pilot_evals = self._calibrate_truncation(x0_arr, T, pilot_seed=seed + 7919)

        rng = np.random.default_rng(seed)
        # Level 0: (+W, -W) antithetic Heun on all n_samples with weight 1
        y_mean, y_sq, evals_0 = self._heun_antithetic_level0(x0_arr, T, n_samples, rng)
        total_drift_evals = pilot_evals + evals_0

        # Independent multilevel correction: active with probability q, L >= 1 ~ Geom(1 - r)
        do_corr = rng.random(n_samples) < q
        n_corr = int(np.sum(do_corr))
        max_level = 0
        if n_corr > 0:
            corr_indices = np.where(do_corr)[0]
            levels = rng.geometric(1.0 - r, size=n_corr)  # 1, 2, 3, ...
            max_level = int(np.max(levels))
            for lv in range(1, max_level + 1):
                sub = np.where(levels == lv)[0]
                m = len(sub)
                if m == 0:
                    continue
                p_lv = q * (1.0 - r) * (r ** (lv - 1))
                d_mean, d_sq, ev = self._heun_swapped_coupled_level(x0_arr, T, lv, m, rng)
                total_drift_evals += ev
                global_idx = corr_indices[sub]
                y_mean[global_idx] += d_mean / p_lv
                y_sq[global_idx] += d_sq / p_lv

        mean_est = np.mean(y_mean, axis=0)
        mean_se = np.std(y_mean, axis=0, ddof=1) / np.sqrt(n_samples)
        y_sum = np.sum(y_mean, axis=1)
        mean_sum_est = float(np.mean(y_sum))
        mean_sum_se = float(np.std(y_sum, ddof=1) / np.sqrt(n_samples))
        sq_est = float(np.mean(y_sq))
        sq_se = float(np.std(y_sq, ddof=1) / np.sqrt(n_samples))
        return {
            "mean": mean_est,
            "mean_se": mean_se,
            "mean_sum": mean_sum_est,
            "mean_sum_se": mean_sum_se,
            "second_moment": sq_est,
            "second_moment_se": sq_se,
            "max_level_reached": max_level,
            "calibrated_q": q,
            "calibrated_r": r,
            "mean_drift_evals_per_path": total_drift_evals / n_samples,
            "fallback_rate": 0.0,
        }


# ---------------------------------------------------------------------------
# Solid Vectorized Euler-Maruyama & Heun Baselines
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


def vectorized_heun_reference(
    drift_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int = 12345,
) -> np.ndarray:
    """High-precision weak-order-2 stochastic Heun reference for high-dim nonlinear SDEs."""
    rng = np.random.default_rng(seed)
    x0_arr = np.asarray(x0, dtype=np.float64)
    d = x0_arr.size
    x = np.broadcast_to(x0_arr.reshape(1, d), (n_paths, d)).copy()
    dt = T / n_steps
    half_dt = 0.5 * dt
    sqrt_dt = np.sqrt(dt)
    for _ in range(n_steps):
        dW = sqrt_dt * rng.standard_normal((n_paths, d))
        b1 = drift_fn(x)
        b2 = drift_fn(x + dt * b1 + dW)
        x += half_dt * (b1 + b2) + dW
    return x


# ---------------------------------------------------------------------------
# Predefined Benchmark SDE Problems
# ---------------------------------------------------------------------------

def make_ou_sde(dim: int, theta: float = 2.0) -> GradientSDE:
    """d-dimensional isotropic OU: dX_t = -theta * X_t dt + dW_t (coordinate-separable)."""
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

    if dim > 1:
        block_1d = make_ou_sde(1, theta=theta)
        spatial_blocks = [[i] for i in range(dim)]
        block_sdes = [block_1d] * dim
        homo = True
    else:
        spatial_blocks = [[0]]
        block_sdes = None
        homo = False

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
        spatial_blocks=spatial_blocks,
        block_sdes=block_sdes,
        homogeneous_blocks=homo,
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
        spatial_blocks=[[0]],
    )


def _log_cosh(u: np.ndarray) -> np.ndarray:
    au = np.abs(u)
    return au + np.log1p(np.exp(-2.0 * au)) - np.log(2.0)


def make_block_coupled_tanh_sde(n_blocks: int = 10) -> GradientSDE:
    """2*n_blocks-D block-coupled nonlinear tanh potential (n_blocks coupled 2D blocks).

    For each 2D block (u, v) = (x_{2k}, x_{2k+1}):
      A_k(u, v) = -2 log cosh(u - 1) - 2 log cosh(v - 1) - 0.8 log cosh(u - v) + u + 0.5 v
    Concave (M = 0) with globally bounded phi_k in [-2.8, 12.665].
    """
    dim = 2 * n_blocks

    def _block_2d_sde() -> GradientSDE:
        def pot2(x: np.ndarray) -> np.ndarray:
            u, v = x[:, 0], x[:, 1]
            return -2.0 * _log_cosh(u - 1.0) - 2.0 * _log_cosh(v - 1.0) - 0.8 * _log_cosh(
                u - v
            ) + u + 0.5 * v

        def drift2(x: np.ndarray) -> np.ndarray:
            u, v = x[:, 0], x[:, 1]
            tc = 0.8 * np.tanh(u - v)
            du = -2.0 * np.tanh(u - 1.0) - tc + 1.0
            dv = -2.0 * np.tanh(v - 1.0) + tc + 0.5
            return np.stack([du, dv], axis=1)

        def lap2(x: np.ndarray) -> np.ndarray:
            u, v = x[:, 0], x[:, 1]
            t1 = np.tanh(u - 1.0)
            t2 = np.tanh(v - 1.0)
            tc = np.tanh(u - v)
            return -2.0 * (1.0 - t1 * t1) - 2.0 * (1.0 - t2 * t2) - 1.6 * (1.0 - tc * tc)

        return GradientSDE(
            name="BlockCoupled2D_tanh_unit",
            dim=2,
            potential=pot2,
            drift=drift2,
            laplacian=lap2,
            phi_lower=-2.8,
            phi_upper=12.665,
            smoothness_M=0.0,
            spatial_blocks=[[0, 1]],
        )

    def potential(x: np.ndarray) -> np.ndarray:
        u = x[:, 0::2]
        v = x[:, 1::2]
        return np.sum(
            -2.0 * _log_cosh(u - 1.0) - 2.0 * _log_cosh(v - 1.0) - 0.8 * _log_cosh(u - v)
            + u + 0.5 * v,
            axis=1,
        )

    def drift(x: np.ndarray) -> np.ndarray:
        u = x[:, 0::2]
        v = x[:, 1::2]
        tc = 0.8 * np.tanh(u - v)
        out = np.empty_like(x)
        out[:, 0::2] = -2.0 * np.tanh(u - 1.0) - tc + 1.0
        out[:, 1::2] = -2.0 * np.tanh(v - 1.0) + tc + 0.5
        return out

    def laplacian(x: np.ndarray) -> np.ndarray:
        u = x[:, 0::2]
        v = x[:, 1::2]
        t1 = np.tanh(u - 1.0)
        t2 = np.tanh(v - 1.0)
        tc = np.tanh(u - v)
        return np.sum(
            -2.0 * (1.0 - t1 * t1) - 2.0 * (1.0 - t2 * t2) - 1.6 * (1.0 - tc * tc),
            axis=1,
        )

    b2 = _block_2d_sde()
    return GradientSDE(
        name=f"BlockCoupled{dim}D_tanh",
        dim=dim,
        potential=potential,
        drift=drift,
        laplacian=laplacian,
        phi_lower=-2.8 * n_blocks,
        phi_upper=12.665 * n_blocks,
        smoothness_M=0.0,
        spatial_blocks=[[2 * k, 2 * k + 1] for k in range(n_blocks)],
        block_sdes=[b2] * n_blocks,
        homogeneous_blocks=True,
    )


def make_chain_coupled_tanh_sde(dim: int = 20) -> GradientSDE:
    """Non-separable globally coupled d-D tanh chain potential (single connected component).

    A(x) = sum_{i=0}^{d-1} [-2 log cosh(x_i - 1) + 0.8 x_i]
           - 0.5 sum_{i=0}^{d-2} log cosh(x_i - x_{i+1}).
    Concave (M = 0) with globally bounded phi(x), but strictly non-separable.
    """
    def potential(x: np.ndarray) -> np.ndarray:
        diag_term = np.sum(-2.0 * _log_cosh(x - 1.0) + 0.8 * x, axis=1)
        pair_term = -0.5 * np.sum(_log_cosh(x[:, :-1] - x[:, 1:]), axis=1)
        return diag_term + pair_term

    def drift(x: np.ndarray) -> np.ndarray:
        out = -2.0 * np.tanh(x - 1.0) + 0.8
        tc = 0.5 * np.tanh(x[:, :-1] - x[:, 1:])
        out[:, :-1] -= tc
        out[:, 1:] += tc
        return out

    def laplacian(x: np.ndarray) -> np.ndarray:
        t1 = np.tanh(x - 1.0)
        tc = np.tanh(x[:, :-1] - x[:, 1:])
        return -2.0 * np.sum(1.0 - t1 * t1, axis=1) - 1.0 * np.sum(1.0 - tc * tc, axis=1)

    # Exact global bounds:
    # |b_i| <= 2.0 + 0.8 + 1.0 = 3.8 (interior), 3.3 (endpoints)
    # Delta A >= -2*d - (d - 1) = -(3d - 1)
    phi_lo = -0.5 * (3 * dim - 1)
    max_b_sq = 2 * (3.3 ** 2) + max(dim - 2, 0) * (3.8 ** 2)
    phi_hi = 0.5 * max_b_sq

    return GradientSDE(
        name=f"ChainCoupled{dim}D_tanh",
        dim=dim,
        potential=potential,
        drift=drift,
        laplacian=laplacian,
        phi_lower=phi_lo,
        phi_upper=phi_hi,
        smoothness_M=0.0,
        spatial_blocks=None,  # Auto-detect will find 1 connected component of size dim
    )
