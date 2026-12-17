"""Audit Round 27: Paired Joint-Distribution Test Power & Exactness on Unseen Observation Dates.

Evaluates B4_2tier_gen (generalized 2-tier B4_rebuilt) and v7_default_m045 (_PoisonLeap enforced)
against exact ground-truth B1_euler (N=2048, BorelSwitch L=1.2, H=inf) on TWO unseen,
non-uniform, prime/multi-scale observation date schedules:
  - U1_prime_asym:     (137, 389, 1009, 2048)       [4 dates, 12D; gaps 137, 252, 620, 1039]
  - U2_multiscale_5pt: (19, 83, 419, 1451, 2048)    [5 dates, 15D; gaps 19, 64, 336, 1032, 597]

Audits:
  1. Bit-for-bit same-seed identity: B4_2tier_gen vs v7_default_m045 on both unseen schedules.
  2. High-sample (n=1200/arm, 300 unclamped perms) exactness check of B4_2tier_gen & v7_default_m045
     vs B1_euler on both unseen schedules.
  3. Monte Carlo Empirical Type-I Error (H0) and Statistical Power (H1) across R=20 independent
     trials (alpha=0.05, n=400/arm, 99 unclamped perms) comparing:
       - Raw global state joint tests: Raw_E, Raw_MMD, Raw_CovF
       - Gap-standardized (whitened) increment joint tests: WInc_E, WInc_MMD
       - Paired-segment 6D transition joint tests on (X_{t_{j-1}}, dX_j / sqrt(dt_j)):
         PairSeg_E_bonf, PairSeg_MMD_bonf, PairSeg_CovF_bonf
       - Targeted cross-time/switch/bridge functionals with BH-FDR: Func_BH
     Across H0 (B1_vs_B1, B4_2tier_vs_B1) and H1 positive controls:
       - H1_short_gap_scale_10pct (+10% scale bug ONLY on shortest unseen gap)
       - H1_off_by_1_short_date   (off-by-1 tick boundary bug on shortest unseen gap)
       - H1_off_by_4_short_date   (off-by-4 tick boundary bug on shortest unseen gap)
       - H1_s2_minor_tier_5pct    (+5% scale bug ONLY on minor k_lo tier across all segments)
       - H1_coarse_N64            (coarse discretization bias mapped to unseen dates)
       - H1_cross_time_shuffle    (exact marginals preserved, cross-time joint coupling destroyed)
"""
from __future__ import annotations

import os

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_k] = "1"

import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPL = ROOT / "outputs" / "SparseReplication"
V7_DIR = ROOT / "v7_experiments"

for _p in (str(V7_DIR), str(REPL)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import leap as _leap  # noqa: E402
from adaptive_sparse_euler import AdaptiveSignedSeries3D  # noqa: E402
from audit_n2048_borel_vs_tuned_b4 import (  # noqa: E402
    L_BOREL,
    N_STEPS,
    TunedB4Sampler,
    _borel_switch,
)

BASE_SEED = 20261216270

UNSEEN_SCHEDULES: Dict[str, Tuple[int, ...]] = {
    "U1_prime_asym": (137, 389, 1009, 2048),
    "U2_multiscale_5pt": (19, 83, 419, 1451, 2048),
}


def _euler_borel_dates_batch(
    n_paths: int,
    dates: Sequence[int],
    seed: int,
    n_steps: int = N_STEPS,
    short_gap_scale: float = 1.0,
) -> np.ndarray:
    """Exact vectorized BorelSwitch Euler chain at arbitrary observation dates.
    If short_gap_scale != 1.0, injects a scale perturbation ONLY on the first (shortest) gap [0, dates[0]]."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / float(n_steps)
    sdt = math.sqrt(dt)
    s3 = L_BOREL / math.sqrt(3.0)
    obs_map = {int(d): i for i, d in enumerate(dates)}
    max_d = max(obs_map.keys())
    first_d = int(dates[0])
    X = np.zeros((n_paths, 3), dtype=np.float64)
    out = np.empty((n_paths, len(dates), 3), dtype=np.float64)
    for step in range(1, max_d + 1):
        b0 = np.where(X[:, 1] >= 0.0, s3, -s3)
        b1 = np.where(X[:, 0] >= 0.0, -s3, s3)
        b2 = np.where(np.sin(3.0 * X[:, 2]) >= 0.0, s3, -s3)
        dW = rng.standard_normal((n_paths, 3)) * sdt
        if short_gap_scale != 1.0 and step <= first_d:
            dW *= short_gap_scale
        X[:, 0] += b0 * dt + dW[:, 0]
        X[:, 1] += b1 * dt + dW[:, 1]
        X[:, 2] += b2 * dt + dW[:, 2]
        if step in obs_map:
            out[:, obs_map[step], :] = X
    return out


def _euler_coarse_dates_batch(
    n_paths: int, dates: Sequence[int], n_coarse: int, seed: int
) -> np.ndarray:
    """Coarse N=n_coarse Euler mapped to nearest ticks for unseen dates."""
    ratio = N_STEPS / float(n_coarse)
    coarse_dates = [max(1, min(n_coarse, int(round(d / ratio)))) for d in dates]
    # Ensure strictly increasing if two collapse
    for i in range(1, len(coarse_dates)):
        if coarse_dates[i] <= coarse_dates[i - 1]:
            coarse_dates[i] = min(n_coarse, coarse_dates[i - 1] + 1)
    return _euler_borel_dates_batch(n_paths, coarse_dates, seed, n_steps=n_coarse)


class TunedB4TwoTierGeneral:
    """Generalized 2-tier B4_rebuilt sampler for arbitrary unseen observation dates.
    Decomposes each observation gap using the exact m_target beta-budget (q+1, q) 2-tier rule,
    using B4_rebuilt's exact vectorized _screen & _decide mechanics per tier."""

    def __init__(
        self,
        b: Callable,
        L: float,
        N: int,
        obs_dates: Sequence[int],
        m_target: float = 0.045,
        minor_tier_root_mult: float = 1.0,
    ):
        self.b = b
        self.M = float(L)
        self.N = int(N)
        self.obs_dates = tuple(int(d) for d in obs_dates)
        self.m_target = float(m_target)
        self.dt_step = 1.0 / float(self.N)
        self.tiers: Dict[int, TunedB4Sampler] = {}
        self.plan: List[Tuple[int, int, bool]] = []  # (count, k_sub, emit)

        prev = 0
        m2 = self.m_target * self.m_target
        for d in self.obs_dates:
            gap = d - prev
            prev = d
            tau_seg = gap * self.dt_step
            n_blocks = max(1, int(math.ceil((self.M * self.M * tau_seg) / m2)))
            n_blocks = min(n_blocks, gap)
            q, rem = divmod(gap, n_blocks)
            if rem > 0:
                self._ensure_tier(q + 1, 1.0)
                self.plan.append((rem, q + 1, (n_blocks - rem) == 0))
            if n_blocks - rem > 0:
                mult = minor_tier_root_mult if rem > 0 else 1.0
                self._ensure_tier(q, mult)
                self.plan.append((n_blocks - rem, q, True))
        self.first_tier = next(iter(self.tiers.values()))
        self.last: Dict[str, Any] = {}

    def _ensure_tier(self, k: int, root_mult: float) -> None:
        if k in self.tiers:
            return
        sm = object.__new__(TunedB4Sampler)
        sm._ticks = 0
        sm._dt = k * self.dt_step
        sm._root = math.sqrt(sm._dt) * root_mult
        sm.b = self.b
        sm.M = M = self.M
        sm.dates = ()
        sm.m = m = math.sqrt(sm._dt) * M
        sm.k = k
        sm.lam = math.sqrt(8.0 / 7.0) + (4.0 / 3.0) ** 1.5 * m / 2.0
        sm.c, sm.beta = 1.0 / 16.0, 4.0 * m * m
        sm.u = u = m * sm.lam
        sm.alpha = math.pi * u * u
        a = math.sqrt(7.0)
        g = sm.alpha + sm.beta
        sm.slope = g + u / (a * (1.0 + 2.0 * u * a))
        sm.intercept = sm.c + 7.0 * g + math.log1p(2.0 * u * a) - 3.0 * sm.slope + 2.0e-14
        sm.width = 1.0 / math.sqrt(1.0 - 2.0 * sm.slope)
        sm.last = {}
        self.tiers[k] = sm

    def _run_batch(
        self, tier: TunedB4Sampler, n_blocks: int, x: Tuple[float, float, float]
    ) -> Tuple[float, float, float]:
        done = 0
        root = tier._root
        while done < n_blocks:
            z = tier.width * tier._rng.normal(3 * (n_blocks - done)).reshape(-1, 3)
            passed, direct, B, tau = tier._screen(z)
            for zi, skip, mass, t in zip(
                z[passed].tolist(),
                direct[passed].tolist(),
                B[passed].tolist(),
                tau[passed].tolist(),
            ):
                if not skip and not tier._decide(zi, x, mass, t):
                    tier.last["rejections"] += 1
                    continue
                x = (x[0] + root * zi[0], x[1] + root * zi[1], x[2] + root * zi[2])
                done += 1
                if done == n_blocks:
                    break
        return x

    def draw(self, seed: int) -> np.ndarray:
        self.first_tier._start(seed)
        shared_rng = self.first_tier._rng
        shared_last = self.first_tier.last
        for tier in self.tiers.values():
            tier._rng = shared_rng
            tier.last = shared_last
        self.last = shared_last
        x = (0.0, 0.0, 0.0)
        results = []
        for count, k_sub, emit in self.plan:
            x = self._run_batch(self.tiers[k_sub], count, x)
            if emit:
                results.append(x)
        return np.asarray(results, dtype=np.float64)


def _unclamped_energy_and_mmd(
    X: np.ndarray, Y: np.ndarray, n_perm: int, seed: int
) -> Tuple[float, float, float, float]:
    """Fast vectorized unclamped U-statistic Energy Distance & multi-scale RBF MMD^2.
    Returns (energy_u, energy_p, mmd2_u, mmd2_p)."""
    n, m = X.shape[0], Y.shape[0]
    Z = np.vstack([X, Y])
    sq = np.sum(Z * Z, axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T), 0.0)
    D = np.sqrt(D2)

    iu = np.triu_indices(n + m, k=1)
    med_d2 = float(np.median(D2[iu]))
    if med_d2 <= 0.0:
        med_d2 = 1.0
    K = (
        np.exp(-D2 / (2.0 * 0.25 * med_d2))
        + np.exp(-D2 / (2.0 * 1.0 * med_d2))
        + np.exp(-D2 / (2.0 * 4.0 * med_d2))
    ) / 3.0
    np.fill_diagonal(D, 0.0)
    np.fill_diagonal(K, 0.0)

    row_D = D.sum(axis=1)
    tot_D = float(row_D.sum())
    row_K = K.sum(axis=1)
    tot_K = float(row_K.sum())

    u0 = np.zeros(n + m, dtype=np.float64)
    u0[:n] = 1.0
    s_xx_d = float(u0 @ (D @ u0))
    s_x1_d = float(u0 @ row_D)
    obs_e = (
        2.0 * ((s_x1_d - s_xx_d) / (n * m))
        - (s_xx_d / (n * (n - 1)))
        - ((tot_D - 2.0 * s_x1_d + s_xx_d) / (m * (m - 1)))
    )
    s_xx_k = float(u0 @ (K @ u0))
    s_x1_k = float(u0 @ row_K)
    obs_m = (
        (s_xx_k / (n * (n - 1)))
        + ((tot_K - 2.0 * s_x1_k + s_xx_k) / (m * (m - 1)))
        - 2.0 * ((s_x1_k - s_xx_k) / (n * m))
    )

    rng = np.random.default_rng(seed)
    ge_e = 0
    ge_m = 0
    batch = min(50, n_perm)
    for start in range(0, n_perm, batch):
        b = min(batch, n_perm - start)
        U = np.zeros((n + m, b), dtype=np.float64)
        for j in range(b):
            U[rng.choice(n + m, size=n, replace=False), j] = 1.0
        DU = D @ U
        s_xx_d = np.einsum("ij,ij->j", U, DU)
        s_x1_d = row_D @ U
        e_vals = (
            2.0 * ((s_x1_d - s_xx_d) / (n * m))
            - (s_xx_d / (n * (n - 1)))
            - ((tot_D - 2.0 * s_x1_d + s_xx_d) / (m * (m - 1)))
        )
        ge_e += int(np.sum(e_vals >= obs_e - 1e-15))

        KU = K @ U
        s_xx_k = np.einsum("ij,ij->j", U, KU)
        s_x1_k = row_K @ U
        m_vals = (
            (s_xx_k / (n * (n - 1)))
            + ((tot_K - 2.0 * s_x1_k + s_xx_k) / (m * (m - 1)))
            - 2.0 * ((s_x1_k - s_xx_k) / (n * m))
        )
        ge_m += int(np.sum(m_vals >= obs_m - 1e-15))

    return float(obs_e), float((ge_e + 1) / (n_perm + 1)), float(obs_m), float((ge_m + 1) / (n_perm + 1))


def _cov_frob_perm_p(X: np.ndarray, Y: np.ndarray, n_perm: int, seed: int) -> Tuple[float, float]:
    n, m = X.shape[0], Y.shape[0]
    Z = np.vstack([X, Y])
    obs = float(np.linalg.norm(np.cov(X, rowvar=False) - np.cov(Y, rowvar=False), ord="fro"))
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(n + m)
        f = float(np.linalg.norm(np.cov(Z[perm[:n]], rowvar=False) - np.cov(Z[perm[n:]], rowvar=False), ord="fro"))
        if f >= obs - 1e-15:
            ge += 1
    return obs, float((ge + 1) / (n_perm + 1))


def _to_whitened_increments(P: np.ndarray, dates: Sequence[int]) -> np.ndarray:
    """Convert (n, K, 3) paths on arbitrary dates to (n, K, 3) gap-standardized increments dX_j / sqrt(dt_j)."""
    K = len(dates)
    prev = 0
    inc = np.empty_like(P)
    for j, d in enumerate(dates):
        dt_j = (d - prev) / float(N_STEPS)
        prev = d
        diff = P[:, j, :] if j == 0 else (P[:, j, :] - P[:, j - 1, :])
        inc[:, j, :] = diff / math.sqrt(dt_j)
    return inc


def _targeted_functionals_bh(P_arm: np.ndarray, P_ref: np.ndarray, dates: Sequence[int]) -> Tuple[float, float]:
    """Segment-localized & cross-time nonlinear/switch functionals with BH-FDR min q-value."""
    W_a = _to_whitened_increments(P_arm, dates)
    W_r = _to_whitened_increments(P_ref, dates)
    K = len(dates)

    def _feats(P: np.ndarray, W: np.ndarray) -> List[np.ndarray]:
        fs: List[np.ndarray] = []
        # Per-segment whitened increment energy & 3 coordinate means
        for j in range(K):
            fs.append(np.sum(W[:, j, :] ** 2, axis=1))
            fs.append(W[:, j, 0])
            fs.append(W[:, j, 1])
            fs.append(W[:, j, 2])
        # Adjacent lag dot products (cross-time joint dependence)
        for j in range(K - 1):
            fs.append(np.sum(W[:, j, :] * W[:, j + 1, :], axis=1))
        # First-to-last dot & swirl & Borel switch joint indicator
        x_first, x_last = P[:, 0, :], P[:, -1, :]
        fs.append(np.sum(x_first * x_last, axis=1))
        fs.append(x_first[:, 0] * x_last[:, 1] - x_first[:, 1] * x_last[:, 0])
        fs.append(((x_first[:, 1] >= 0.0) & (x_last[:, 0] >= 0.0)).astype(np.float64))
        fs.append(((np.sin(3.0 * P[:, K // 2, 2]) >= 0.0) & (x_last[:, 2] > P[:, K // 2, 2])).astype(np.float64))
        return fs

    fa = _feats(P_arm, W_a)
    fr = _feats(P_ref, W_r)
    pvals = []
    max_z = 0.0
    for a, r in zip(fa, fr):
        se = math.sqrt(float(np.var(a, ddof=1)) / len(a) + float(np.var(r, ddof=1)) / len(r))
        z = float((np.mean(a) - np.mean(r)) / se) if se > 0 else 0.0
        max_z = max(max_z, abs(z))
        pvals.append(float(math.erfc(abs(z) / math.sqrt(2.0))))
    order = np.argsort(pvals)
    m = len(pvals)
    bh_min_q = 1.0
    for rank, idx in enumerate(order, start=1):
        bh_min_q = min(bh_min_q, min(1.0, pvals[idx] * m / rank))
    return max_z, float(bh_min_q)


def eval_paired_joint_battery(
    P_arm: np.ndarray,
    P_ref: np.ndarray,
    dates: Sequence[int],
    n_perm: int,
    seed: int,
) -> Dict[str, float]:
    """Evaluate Raw Global, Gap-Whitened Increment, Paired-Segment 6D Transition, and BH-Functional tests."""
    n = P_arm.shape[0]
    K = len(dates)
    D = 3 * K
    raw_a = P_arm.reshape(n, D)
    raw_r = P_ref.reshape(n, D)
    _, raw_e_p, _, raw_m_p = _unclamped_energy_and_mmd(raw_a, raw_r, n_perm, seed + 1)
    _, raw_cov_p = _cov_frob_perm_p(raw_a, raw_r, n_perm, seed + 2)

    W_a = _to_whitened_increments(P_arm, dates)
    W_r = _to_whitened_increments(P_ref, dates)
    _, winc_e_p, _, winc_m_p = _unclamped_energy_and_mmd(
        W_a.reshape(n, D), W_r.reshape(n, D), n_perm, seed + 3
    )

    # Paired-segment 6D transition joint tests: for each unseen interval j,
    # test the joint law of (X_{t_{j-1}} / sqrt(t_{j-1}), dX_j / sqrt(dt_j))
    # (for j=0, X_0=0 so test the 3D whitened first increment dX_0 / sqrt(dt_0)).
    seg_e_ps = []
    seg_m_ps = []
    for j in range(K):
        if j == 0:
            S_a = W_a[:, 0, :]
            S_r = W_r[:, 0, :]
        else:
            scale_prev = math.sqrt(dates[j - 1] / float(N_STEPS))
            S_a = np.hstack([P_arm[:, j - 1, :] / scale_prev, W_a[:, j, :]])
            S_r = np.hstack([P_ref[:, j - 1, :] / scale_prev, W_r[:, j, :]])
        _, pe, _, pm = _unclamped_energy_and_mmd(S_a, S_r, n_perm, seed + 10 + j)
        seg_e_ps.append(pe)
        seg_m_ps.append(pm)

    pair_seg_e_bonf = min(1.0, K * min(seg_e_ps))
    pair_seg_m_bonf = min(1.0, K * min(seg_m_ps))
    _, func_bh_q = _targeted_functionals_bh(P_arm, P_ref, dates)

    return {
        "Raw_E": raw_e_p,
        "Raw_MMD": raw_m_p,
        "Raw_CovF": raw_cov_p,
        "WInc_E": winc_e_p,
        "WInc_MMD": winc_m_p,
        "PairSeg_E_bonf": pair_seg_e_bonf,
        "PairSeg_MMD_bonf": pair_seg_m_bonf,
        "Func_BH": func_bh_q,
    }


def main() -> None:
    t0 = time.perf_counter()

    # Enforce _PoisonLeap globally for v7
    poison_leap_calls = 0
    orig_leap_setup = _leap.setup

    def _poison_leap(*args, **kwargs):
        nonlocal poison_leap_calls
        poison_leap_calls += 1
        raise RuntimeError("POISON_LEAP_CALLED")

    same_seed_checks: Dict[str, Any] = {}
    high_sample_exactness: Dict[str, Any] = {}
    power_audit: Dict[str, Any] = {}

    N_EXACT = 1200
    N_PERM_EXACT = 300
    R_TRIALS = 20
    N_POWER = 350
    N_PERM_POWER = 99
    ALPHA = 0.05

    for sched_idx, (sched_name, dates) in enumerate(UNSEEN_SCHEDULES.items()):
        print(f"\n==================== {sched_name}: dates={dates} ====================", flush=True)
        b4_gen = TunedB4TwoTierGeneral(_borel_switch, L_BOREL, N_STEPS, dates, m_target=0.045)
        _leap.setup = _poison_leap
        try:
            v7_sm = AdaptiveSignedSeries3D(
                _borel_switch, L_BOREL, N_STEPS, list(dates), m_target=0.045, direct_euler_cutoff=0
            )
            # 1. Bit-for-bit same-seed identity check on 50 seeds
            max_diff = 0.0
            for i in range(50):
                sd = BASE_SEED + sched_idx * 100000 + i
                xa = b4_gen.draw(sd)
                xb = v7_sm.draw(sd)
                max_diff = max(max_diff, float(np.max(np.abs(xa - xb))))
        finally:
            _leap.setup = orig_leap_setup

        same_seed_checks[sched_name] = {
            "dates": list(dates),
            "gaps": [dates[0]] + [dates[i] - dates[i - 1] for i in range(1, len(dates))],
            "b4_2tier_plan": [(c, k, em) for c, k, em in b4_gen.plan],
            "v7_plan": [(c, m, k, em) for c, m, _, em, k in v7_sm.plan],
            "n_seeds_checked": 50,
            "same_seed_max_abs_diff": max_diff,
        }
        print(
            f"[SAME-SEED] {sched_name} | gaps={same_seed_checks[sched_name]['gaps']} | "
            f"total_blocks={v7_sm.total_blocks} | max|B4_2tier_gen - v7| = {max_diff:.1e}",
            flush=True,
        )

        # 2. High-sample exactness check (n=1200/arm, 300 unclamped perms)
        P_ref_hi = _euler_borel_dates_batch(N_EXACT, dates, BASE_SEED + sched_idx * 1000000 + 1000)
        P_b4_hi = np.stack(
            [b4_gen.draw(BASE_SEED + sched_idx * 1000000 + 20000 + i) for i in range(N_EXACT)],
            axis=0,
        )
        ex_p = eval_paired_joint_battery(
            P_b4_hi, P_ref_hi, dates, n_perm=N_PERM_EXACT, seed=BASE_SEED + sched_idx * 1000000 + 50000
        )
        high_sample_exactness[sched_name] = {
            "n_paths": N_EXACT,
            "n_perm": N_PERM_EXACT,
            "p_values": ex_p,
        }
        print(
            f"[EXACT n={N_EXACT}] {sched_name} | "
            + " ".join(f"{k}={v:.3f}" for k, v in ex_p.items()),
            flush=True,
        )

        # 3. Monte Carlo Power & Type-I Calibration Sweep (R=20, n=350/arm, 99 perms)
        b4_buggy_s2 = TunedB4TwoTierGeneral(
            _borel_switch, L_BOREL, N_STEPS, dates, m_target=0.045, minor_tier_root_mult=1.05
        )
        dates_off1 = (max(1, dates[0] - 1),) + dates[1:]
        dates_off4 = (max(1, dates[0] - 4),) + dates[1:]

        scenarios: List[Tuple[str, Callable[[int], Tuple[np.ndarray, np.ndarray]]]] = [
            (
                "H0_B1_vs_B1",
                lambda r, d=dates: (
                    _euler_borel_dates_batch(N_POWER, d, BASE_SEED + sched_idx * 10**7 + 100000 + r * 2),
                    _euler_borel_dates_batch(N_POWER, d, BASE_SEED + sched_idx * 10**7 + 100000 + r * 2 + 1),
                ),
            ),
            (
                "H0_B4_2tier_vs_B1",
                lambda r, d=dates, sm=b4_gen: (
                    np.stack([sm.draw(BASE_SEED + sched_idx * 10**7 + 200000 + r * 1000 + i) for i in range(N_POWER)], axis=0),
                    _euler_borel_dates_batch(N_POWER, d, BASE_SEED + sched_idx * 10**7 + 250000 + r),
                ),
            ),
            (
                "H1_short_gap_scale_10pct",
                lambda r, d=dates: (
                    _euler_borel_dates_batch(N_POWER, d, BASE_SEED + sched_idx * 10**7 + 300000 + r * 2, short_gap_scale=1.10),
                    _euler_borel_dates_batch(N_POWER, d, BASE_SEED + sched_idx * 10**7 + 300000 + r * 2 + 1),
                ),
            ),
            (
                "H1_off_by_1_short_date",
                lambda r, d=dates, do1=dates_off1: (
                    _euler_borel_dates_batch(N_POWER, do1, BASE_SEED + sched_idx * 10**7 + 400000 + r * 2),
                    _euler_borel_dates_batch(N_POWER, d, BASE_SEED + sched_idx * 10**7 + 400000 + r * 2 + 1),
                ),
            ),
            (
                "H1_off_by_4_short_date",
                lambda r, d=dates, do4=dates_off4: (
                    _euler_borel_dates_batch(N_POWER, do4, BASE_SEED + sched_idx * 10**7 + 500000 + r * 2),
                    _euler_borel_dates_batch(N_POWER, d, BASE_SEED + sched_idx * 10**7 + 500000 + r * 2 + 1),
                ),
            ),
            (
                "H1_s2_minor_tier_5pct",
                lambda r, d=dates, sm=b4_buggy_s2: (
                    np.stack([sm.draw(BASE_SEED + sched_idx * 10**7 + 600000 + r * 1000 + i) for i in range(N_POWER)], axis=0),
                    _euler_borel_dates_batch(N_POWER, d, BASE_SEED + sched_idx * 10**7 + 650000 + r),
                ),
            ),
            (
                "H1_coarse_N64",
                lambda r, d=dates: (
                    _euler_coarse_dates_batch(N_POWER, d, 64, BASE_SEED + sched_idx * 10**7 + 700000 + r * 2),
                    _euler_borel_dates_batch(N_POWER, d, BASE_SEED + sched_idx * 10**7 + 700000 + r * 2 + 1),
                ),
            ),
            (
                "H1_cross_time_shuffle",
                lambda r, d=dates: (
                    (lambda P, rg: np.stack([P[rg.permutation(len(P)), j, :] for j in range(len(d))], axis=1))(
                        _euler_borel_dates_batch(N_POWER, d, BASE_SEED + sched_idx * 10**7 + 800000 + r * 2),
                        np.random.default_rng(BASE_SEED + sched_idx * 10**7 + 850000 + r),
                    ),
                    _euler_borel_dates_batch(N_POWER, d, BASE_SEED + sched_idx * 10**7 + 800000 + r * 2 + 1),
                ),
            ),
        ]

        sched_power: Dict[str, Any] = {}
        for sc_idx, (sc_name, gen_pair) in enumerate(scenarios):
            ts = time.perf_counter()
            all_p: Dict[str, List[float]] = {}
            for r in range(R_TRIALS):
                P_a, P_r = gen_pair(r)
                pv = eval_paired_joint_battery(
                    P_a, P_r, dates, n_perm=N_PERM_POWER, seed=BASE_SEED + sched_idx * 10**7 + 9000000 + sc_idx * 1000 + r
                )
                for k, v in pv.items():
                    all_p.setdefault(k, []).append(v)

            pow_map = {k: round(float(np.mean(np.asarray(vs) <= ALPHA)), 3) for k, vs in all_p.items()}
            med_map = {k: round(float(np.median(vs)), 4) for k, vs in all_p.items()}
            # Combined paired-segment + whitened + functional union (Bonferroni across 3 families)
            fam_p = np.minimum.reduce([
                np.asarray(all_p["WInc_E"]),
                np.asarray(all_p["PairSeg_E_bonf"]),
                np.asarray(all_p["Func_BH"]),
            ])
            pow_map["Combined_3fam_bonf"] = round(float(np.mean(fam_p <= ALPHA / 3.0)), 3)
            elapsed_sc = round(time.perf_counter() - ts, 2)
            sched_power[sc_name] = {
                "R": R_TRIALS,
                "n_paths": N_POWER,
                "elapsed_s": elapsed_sc,
                "power": pow_map,
                "median_p": med_map,
            }
            print(
                f"  [{sc_name:24s}] ({elapsed_sc:5.1f}s) | "
                f"RawE={pow_map['Raw_E']:.2f} RawM={pow_map['Raw_MMD']:.2f} RawCov={pow_map['Raw_CovF']:.2f} | "
                f"WIncE={pow_map['WInc_E']:.2f} WIncM={pow_map['WInc_MMD']:.2f} | "
                f"PairE={pow_map['PairSeg_E_bonf']:.2f} PairM={pow_map['PairSeg_MMD_bonf']:.2f} | "
                f"FuncBH={pow_map['Func_BH']:.2f} Comb3={pow_map['Combined_3fam_bonf']:.2f}",
                flush=True,
            )
        power_audit[sched_name] = sched_power

    assert poison_leap_calls == 0
    report = {
        "host": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
        "config": {
            "field": "borel_switch",
            "N": N_STEPS,
            "L": L_BOREL,
            "H": "inf",
            "unseen_schedules": {k: list(v) for k, v in UNSEEN_SCHEDULES.items()},
            "alpha": ALPHA,
            "R_trials": R_TRIALS,
            "n_power_per_arm": N_POWER,
            "n_perm_power": N_PERM_POWER,
            "n_exact_per_arm": N_EXACT,
            "n_perm_exact": N_PERM_EXACT,
            "poison_leap_calls": poison_leap_calls,
        },
        "same_seed_checks": same_seed_checks,
        "high_sample_exactness": high_sample_exactness,
        "power_audit": power_audit,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = V7_DIR / "audit_unseen_dates_paired_joint_power_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nDONE in {report['total_elapsed_s']:.2f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
