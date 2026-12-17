"""Week-1 Solid Baseline Audit (Loop Iteration 1 — Remediated) for sparse-euler-sampling v7.

Remediation over initial Week-1 run:
- S1: Removed post-hoc leap_cutoff=2^22 override (uses class default 2^23); n_paths=32.
- Joint-Law 12D Audit: Full n_ref=1024 (no [:512] truncation), n_cand=512, n_perm=500,
  reports Sidak-corrected FWER KS p-value.
- S2 (BorelSwitch): Adds B4 frozen rebuilt.py comparison at N=2^36 alongside v7-Adaptive.
- S3 (GeneralDimSignedSeries): Adds full distributional validation against Dense Euler
  at d in {1, 3, 10} (N=1024, M_ref=4096, M_cand=1024/512) + |R|<=B zero-violation check,
  and higher-sample N=2^20 scaling (n_p=32 for d<=10, n_p=16 for d=30).
- S4 (Precision Stress): Adds quantitative Monte Carlo acceptance-probability checks
  against exact theoretical 1/(1+B) on zero-drift factory & tiny-drift probes.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_REPL = _ROOT / "outputs" / "SparseReplication"
for p in (str(_HERE), str(_REPL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import blind as _blind  # noqa: E402
import leap as _leap  # noqa: E402
import rebuilt as _rebuilt  # noqa: E402
from adaptive_sparse_euler import (  # noqa: E402
    AdaptiveSignedSeries3D,
    ExactHybridSparseSampler3D,
    GeneralDimSignedSeries,
    _order_precise_adaptive,
)

SEED = 20261216


def _ks_2samp_p(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Two-sample KS statistic and asymptotic Kolmogorov survival p-value (no SciPy)."""
    x = np.sort(np.asarray(x, dtype=np.float64).ravel())
    y = np.sort(np.asarray(y, dtype=np.float64).ravel())
    n, m = x.size, y.size
    data_all = np.concatenate([x, y])
    cdf_x = np.searchsorted(x, data_all, side="right") / n
    cdf_y = np.searchsorted(y, data_all, side="right") / m
    d_stat = float(np.max(np.abs(cdf_x - cdf_y)))
    en = math.sqrt(n * m / (n + m))
    lam = (en + 0.12 + 0.11 / en) * d_stat
    if lam <= 0.0:
        return d_stat, 1.0
    s = 0.0
    for k in range(1, 200):
        term = math.exp(-2.0 * (k * k) * (lam * lam))
        s += term if (k % 2 == 1) else -term
        if term < 1.0e-15:
            break
    pval = min(1.0, max(0.0, 2.0 * s))
    return d_stat, pval


def _energy_dist_and_perm_p(
    X: np.ndarray, Y: np.ndarray, n_perm: int = 500, seed: int = SEED
) -> Tuple[float, float]:
    n, m = X.shape[0], Y.shape[0]
    Z = np.vstack([X, Y])
    sq = np.sum(Z * Z, axis=1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T), 0.0))

    def _stat(ix: np.ndarray, iy: np.ndarray) -> float:
        d_xy = D[np.ix_(ix, iy)].mean()
        d_xx = D[np.ix_(ix, ix)].sum() / max(n * (n - 1), 1)
        d_yy = D[np.ix_(iy, iy)].sum() / max(m * (m - 1), 1)
        return float(max(0.0, 2.0 * d_xy - d_xx - d_yy))

    obs = _stat(np.arange(n), np.arange(n, n + m))
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(n + m)
        if _stat(perm[:n], perm[n:]) >= obs - 1.0e-15:
            ge += 1
    return obs, float((ge + 1) / (n_perm + 1))


def _joint_law_metrics(
    cand: np.ndarray, ref: np.ndarray, seed: int, n_perm: int = 500
) -> Dict[str, Any]:
    M, K, D = cand.shape
    M_ref = ref.shape[0]
    dim_total = K * D
    Yc = cand.reshape(M, dim_total)
    Yr = ref.reshape(M_ref, dim_total)
    mu_diff = float(np.linalg.norm(Yc.mean(axis=0) - Yr.mean(axis=0)))
    cov_diff = np.cov(Yc, rowvar=False) - np.cov(Yr, rowvar=False)
    cross_sq = 0.0
    for i in range(K):
        for j in range(K):
            if i != j:
                blk = cov_diff[i * D : (i + 1) * D, j * D : (j + 1) * D]
                cross_sq += float(np.sum(blk * blk))
    ks_vals, ks_ps = zip(*(_ks_2samp_p(Yc[:, c], Yr[:, c]) for c in range(dim_total)))
    min_ks_p = float(min(ks_ps))
    fwer_ks_p = float(1.0 - (1.0 - min_ks_p) ** dim_total)
    inc_c = np.diff(np.concatenate([np.zeros((M, 1, D)), cand], axis=1), axis=1).reshape(
        M, dim_total
    )
    inc_r = np.diff(np.concatenate([np.zeros((M_ref, 1, D)), ref], axis=1), axis=1).reshape(
        M_ref, dim_total
    )
    iks_vals, iks_ps = zip(*(_ks_2samp_p(inc_c[:, c], inc_r[:, c]) for c in range(dim_total)))
    min_iks_p = float(min(iks_ps))
    e_dist, e_p = _energy_dist_and_perm_p(Yc, Yr, n_perm=n_perm, seed=seed)
    return {
        "joint_mean_l2_err": mu_diff,
        "joint_cov_fro_err": float(np.linalg.norm(cov_diff, ord="fro")),
        "cross_time_cov_fro_err": math.sqrt(cross_sq),
        "max_marginal_ks": float(max(ks_vals)),
        "min_marginal_ks_p": min_ks_p,
        "sidak_fwer_marginal_ks_p": fwer_ks_p,
        "max_increment_ks": float(max(iks_vals)),
        "min_increment_ks_p": min_iks_p,
        "energy_dist": e_dist,
        "energy_perm_p": e_p,
    }


def _dense_euler_revolve_vec(
    N: int, obs_steps: Sequence[int], n_paths: int, seed: int
) -> Tuple[np.ndarray, float]:
    Q = np.array([[1.0, 2.0, 2.0], [2.0, 1.0, -2.0], [-2.0, 2.0, -1.0]]) / 3.0
    theta = np.array([3.0, -9.0, 5.0]) / 8.0
    omega = 13.0 / 4.0
    scale = 1.125 / math.sqrt(3.0)
    h = 1.0 / N
    sh = math.sqrt(h)
    obs_map = {int(s): idx for idx, s in enumerate(obs_steps)}
    rng = np.random.default_rng(seed)
    X = np.zeros((n_paths, 3), dtype=np.float64)
    out = np.empty((n_paths, len(obs_steps), 3), dtype=np.float64)
    t0 = time.perf_counter()
    for step in range(1, N + 1):
        b_vec = scale * np.sin(omega * (X @ Q.T) + theta)
        X = X + h * b_vec + sh * rng.standard_normal((n_paths, 3))
        if step in obs_map:
            out[:, obs_map[step], :] = X
    return out, time.perf_counter() - t0


def run_s1_crossover() -> Dict[str, Any]:
    """S1: Full crossover ladder on official Revolve (7 sparse dates), default leap_cutoff."""
    m_rev = _blind.models[0]
    revolve_fn, L, H, dates = m_rev.b, m_rev.L, m_rev.H, m_rev.dates
    ladder = [1 << 11, 1 << 14, 1 << 16, 1 << 18, 1 << 22, 1 << 28, 1 << 36]
    n_paths = 32
    rows: List[Dict[str, Any]] = []

    t_comp0 = time.perf_counter()
    _ = _leap.setup(revolve_fn, L, H, 2048, list(dates))
    leap_compile_ms = (time.perf_counter() - t_comp0) * 1e3

    for N in ladder:
        obs_steps = [d * (N // 2048) for d in dates]
        row: Dict[str, Any] = {"N": N, "methods": {}}

        if N <= (1 << 16):
            _, dt_v = _dense_euler_revolve_vec(N, obs_steps, n_paths, SEED + N % 997)
            row["methods"]["B1_vec_euler"] = {
                "per_path_ms": dt_v / n_paths * 1e3,
                "avg_calls": float(N),
            }

        s_leap = _leap.setup(revolve_fn, L, H, N, list(dates))
        _ = s_leap.draw(SEED + 1)
        t0 = time.perf_counter()
        calls = 0
        for i in range(n_paths):
            _ = s_leap.draw(SEED + 100 + i)
            calls += int(s_leap.last["calls"])
        dt_l = time.perf_counter() - t0
        row["methods"]["B2_c_leap"] = {
            "per_path_ms": dt_l / n_paths * 1e3,
            "avg_calls": calls / n_paths,
        }

        s_reb = _rebuilt.setup(revolve_fn, L, H, N, list(dates))
        _ = s_reb.draw(SEED + 1)
        t0 = time.perf_counter()
        calls = 0
        for i in range(n_paths):
            _ = s_reb.draw(SEED + 100 + i)
            calls += int(s_reb.last["calls"])
        dt_r = time.perf_counter() - t0
        row["methods"]["B4_frozen_rebuilt"] = {
            "per_path_ms": dt_r / n_paths * 1e3,
            "avg_calls": calls / n_paths,
            "blocks": 2048,
        }

        s_v7a = AdaptiveSignedSeries3D(revolve_fn, L, N, obs_steps, m_target=0.045)
        _ = s_v7a.draw(SEED + 1)
        t0 = time.perf_counter()
        calls = 0
        for i in range(n_paths):
            _ = s_v7a.draw(SEED + 100 + i)
            calls += int(s_v7a.last["calls"])
        dt_a = time.perf_counter() - t0
        row["methods"]["v7_adaptive_series"] = {
            "per_path_ms": dt_a / n_paths * 1e3,
            "avg_calls": calls / n_paths,
            "blocks": s_v7a.total_blocks,
            "speedup_vs_B4": dt_r / max(dt_a, 1e-12),
            "speedup_vs_B2": dt_l / max(dt_a, 1e-12),
        }

        # Use class default leap_cutoff (no post-hoc override)
        s_v7h = ExactHybridSparseSampler3D(revolve_fn, L, H, N, list(dates))
        _ = s_v7h.draw(SEED + 1)
        t0 = time.perf_counter()
        calls = 0
        for i in range(n_paths):
            _ = s_v7h.draw(SEED + 100 + i)
            calls += int(s_v7h.last["calls"])
        dt_h = time.perf_counter() - t0
        row["methods"]["v7_hybrid"] = {
            "per_path_ms": dt_h / n_paths * 1e3,
            "avg_calls": calls / n_paths,
            "route": s_v7h.route,
            "speedup_vs_B4": dt_r / max(dt_h, 1e-12),
            "speedup_vs_B2": dt_l / max(dt_h, 1e-12),
        }
        rows.append(row)

    return {
        "field": "Revolve",
        "L": L,
        "H": H,
        "n_dates": len(dates),
        "n_paths": n_paths,
        "leap_compile_ms": leap_compile_ms,
        "ladder": rows,
    }


def run_joint_law_audit() -> Dict[str, Any]:
    """12D joint-law verification at N=16384, 4 dates against full M_ref=1024 Dense Euler."""
    m_rev = _blind.models[0]
    revolve_fn, L, H = m_rev.b, m_rev.L, m_rev.H
    N = 1 << 14
    dates_2048 = [512, 1024, 1536, 2048]
    obs_steps = [d * (N // 2048) for d in dates_2048]
    ref, _ = _dense_euler_revolve_vec(N, obs_steps, 1024, SEED)

    n_cand = 512
    out: Dict[str, Any] = {"N": N, "obs_steps": obs_steps, "n_ref": 1024, "n_cand": n_cand}
    for name, sampler in (
        ("v7_adaptive_series", AdaptiveSignedSeries3D(revolve_fn, L, N, obs_steps, m_target=0.045)),
        ("v7_hybrid", ExactHybridSparseSampler3D(revolve_fn, L, H, N, dates_2048)),
    ):
        arr = np.empty((n_cand, 4, 3), dtype=np.float64)
        calls = 0
        for i in range(n_cand):
            arr[i] = sampler.draw(SEED + 5000 + i)
            calls += int(sampler.last["calls"])
        m = _joint_law_metrics(arr, ref, SEED + 77, n_perm=500)
        m["avg_calls"] = calls / float(n_cand)
        m["passed"] = bool(m["energy_perm_p"] >= 0.01 and m["sidak_fwer_marginal_ks_p"] >= 0.01)
        out[name] = m
    return out


def run_s2_discontinuous_borel() -> Dict[str, Any]:
    """S2: Discontinuous non-gradient Borel drift (H=inf, non-C^1) with B4 comparison."""
    L = 1.2
    s3 = L / math.sqrt(3.0)

    def borel_switch(x: Sequence[float]) -> Tuple[float, float, float]:
        b0 = s3 if x[1] >= 0.0 else -s3
        b1 = -s3 if x[0] >= 0.0 else s3
        b2 = s3 if math.sin(3.0 * x[2]) >= 0.0 else -s3
        return (b0, b1, b2)

    N = 1 << 13
    obs_steps = [2048, 4096, 6144, 8192]
    h = 1.0 / N
    sh = math.sqrt(h)
    rng = np.random.default_rng(SEED + 303)
    X = np.zeros((1024, 3), dtype=np.float64)
    ref = np.empty((1024, 4, 3), dtype=np.float64)
    obs_map = {s: idx for idx, s in enumerate(obs_steps)}
    for step in range(1, N + 1):
        b0 = np.where(X[:, 1] >= 0.0, s3, -s3)
        b1 = np.where(X[:, 0] >= 0.0, -s3, s3)
        b2 = np.where(np.sin(3.0 * X[:, 2]) >= 0.0, s3, -s3)
        X = X + h * np.column_stack((b0, b1, b2)) + sh * rng.standard_normal((1024, 3))
        if step in obs_map:
            ref[:, obs_map[step], :] = X

    n_cand = 512
    s_8k = AdaptiveSignedSeries3D(borel_switch, L, N, obs_steps, m_target=0.045)
    cand = np.empty((n_cand, 4, 3), dtype=np.float64)
    calls_8k = 0
    for i in range(n_cand):
        cand[i] = s_8k.draw(SEED + 8000 + i)
        calls_8k += int(s_8k.last["calls"])
    jm = _joint_law_metrics(cand, ref, SEED + 88, n_perm=500)
    jm["avg_calls"] = calls_8k / float(n_cand)
    jm["passed"] = bool(jm["energy_perm_p"] >= 0.01 and jm["sidak_fwer_marginal_ks_p"] >= 0.01)

    # N = 2^36 head-to-head: v7-Adaptive vs B4 frozen rebuilt.py
    N_big = 1 << 36
    obs_big = [N_big // 4, N_big // 2, 3 * (N_big // 4), N_big]
    n_p = 32
    s_big = AdaptiveSignedSeries3D(borel_switch, L, N_big, obs_big, m_target=0.045)
    t0 = time.perf_counter()
    calls_big = 0
    for i in range(n_p):
        _ = s_big.draw(SEED + 9000 + i)
        calls_big += int(s_big.last["calls"])
    dt_big = (time.perf_counter() - t0) / n_p * 1e3

    s_b4 = _rebuilt.setup(borel_switch, L, None, N_big, [512, 1024, 1536, 2048])
    t0 = time.perf_counter()
    calls_b4 = 0
    for i in range(n_p):
        _ = s_b4.draw(SEED + 9000 + i)
        calls_b4 += int(s_b4.last["calls"])
    dt_b4 = (time.perf_counter() - t0) / n_p * 1e3

    return {
        "field": "BorelSwitch (discontinuous, non-gradient, H=inf)",
        "joint_law_N8192": jm,
        "N_2p36_v7_adaptive": {
            "avg_calls": calls_big / n_p,
            "per_path_ms": dt_big,
            "blocks": s_big.total_blocks,
        },
        "N_2p36_B4_rebuilt": {
            "avg_calls": calls_b4 / n_p,
            "per_path_ms": dt_b4,
            "blocks": 2048,
        },
    }


def run_s3_dim_scaling_and_validation() -> Dict[str, Any]:
    """S3: Distributional validation (d=1,3,10) + N=2^20 scaling (d=1,3,10,30)."""
    L = 0.5
    val_rows: List[Dict[str, Any]] = []
    N_val = 1024
    h = 1.0 / N_val
    sh = math.sqrt(h)

    for d in (1, 3, 10, 30):
        scale = L / math.sqrt(d)
        n_step_d = N_val if d <= 10 else 64
        h_d = 1.0 / n_step_d
        sh_d = math.sqrt(h_d)

        def drift_d(x: np.ndarray, sc: float = scale) -> np.ndarray:
            return sc * np.sin(np.roll(x, 1) + 0.5 * x)

        # Dense Euler reference
        rng = np.random.default_rng(SEED + 15000 + d)
        M_ref = 4096 if d <= 10 else 2048
        X = np.zeros((M_ref, d), dtype=np.float64)
        for _ in range(n_step_d):
            b_vec = scale * np.sin(np.roll(X, 1, axis=1) + 0.5 * X)
            X = X + h_d * b_vec + sh_d * rng.standard_normal((M_ref, d))

        sampler = GeneralDimSignedSeries(drift_d, d=d, L=L, N=n_step_d, obs_steps=[n_step_d])
        orig_eval = sampler._eval_R
        env_stats = [0, 0, 0.0]

        def checked_eval(z, x, k, root, beta, u, c1, C, rng_s, _orig=orig_eval, _st=env_stats, _s=sampler):
            R = _orig(z, x, k, root, beta, u, c1, C, rng_s)
            B = C * math.exp(0.5 * _s.a * float(np.dot(z, z)))
            _st[1] += 1
            ratio = abs(R) / B if B > 0.0 else 0.0
            if ratio > _st[2]:
                _st[2] = ratio
            if abs(R) > B:
                _st[0] += 1
            return R

        sampler._eval_R = checked_eval  # type: ignore[method-assign]
        M_cand = 1024 if d <= 3 else (512 if d == 10 else 256)
        Y = np.empty((M_cand, d), dtype=np.float64)
        calls = 0
        for i in range(M_cand):
            Y[i] = sampler.draw(SEED + 16000 + 1000 * d + i)[0]
            calls += int(sampler.last["calls"])

        ref_r2 = np.sum(X * X, axis=1)
        cand_r2 = np.sum(Y * Y, axis=1)
        z_r2 = float(
            (cand_r2.mean() - ref_r2.mean())
            / math.hypot(cand_r2.std(ddof=1) / math.sqrt(M_cand), ref_r2.std(ddof=1) / math.sqrt(M_ref))
        )
        ks_ps = [_ks_2samp_p(Y[:, c], X[:, c])[1] for c in range(d)]
        min_ks_p = float(min(ks_ps))
        fwer_ks_p = float(1.0 - (1.0 - min_ks_p) ** d)
        e_dist, e_p = _energy_dist_and_perm_p(Y, X[:1024], n_perm=400, seed=SEED + 17000 + d)
        val_rows.append(
            {
                "d": d,
                "N": n_step_d,
                "M_cand": M_cand,
                "M_ref": M_ref,
                "avg_calls": calls / M_cand,
                "envelope_violations": env_stats[0],
                "envelope_checks": env_stats[1],
                "max_abs_R_over_B": env_stats[2],
                "z_norm_sq": z_r2,
                "min_marginal_ks_p": min_ks_p,
                "sidak_fwer_ks_p": fwer_ks_p,
                "energy_dist": e_dist,
                "energy_perm_p": e_p,
                "passed": bool(env_stats[0] == 0 and e_p >= 0.01 and fwer_ks_p >= 0.01),
            }
        )

    # N = 2^20 scaling
    N_big = 1 << 20
    scale_rows = []
    for d in (1, 3, 10, 30):
        scale = L / math.sqrt(d)

        def drift_d(x: np.ndarray, sc: float = scale) -> np.ndarray:
            return sc * np.sin(np.roll(x, 1) + 0.5 * x)

        sampler = GeneralDimSignedSeries(drift_d, d=d, L=L, N=N_big, obs_steps=[N_big])
        n_p = 32 if d <= 10 else 16
        t0 = time.perf_counter()
        calls = 0
        for i in range(n_p):
            _ = sampler.draw(SEED + 12000 + 100 * d + i)
            calls += int(sampler.last["calls"])
        dt_ms = (time.perf_counter() - t0) / n_p * 1e3
        scale_rows.append(
            {
                "d": d,
                "n_paths": n_p,
                "blocks": sampler.total_blocks,
                "avg_calls": calls / n_p,
                "calls_per_d": (calls / n_p) / d,
                "per_path_ms": dt_ms,
            }
        )
    return {"L": L, "gamma_target": 0.10, "validation_N1024": val_rows, "scaling_N2p20": scale_rows}


def run_s4_precision_stress() -> Dict[str, Any]:
    """S4: Adversarial binary64 stress + quantitative exactness checks against 1/(1+B)."""
    zero_drift = lambda x: (0.0, 0.0, 0.0)
    results: Dict[str, Any] = {}

    # Probe 1a: Extreme radius z=(50,0,0) -> rebuilt crashes, v7 resolves cleanly
    reb = _rebuilt.setup(zero_drift, 2.0, None, 32 * 2048, [2048])
    try:
        _ = reb.accept(7, (50.0, 0.0, 0.0), stage=2)
        reb_p1 = "no_error"
    except FloatingPointError as exc:
        reb_p1 = f"FloatingPointError: {exc}"

    v7 = AdaptiveSignedSeries3D(
        zero_drift, 2.0, 32 * 2048, [32 * 2048], m_target=2.0 / math.sqrt(2048)
    )
    ok_p1 = v7.accept(7, (50.0, 0.0, 0.0), stage=2)
    results["probe1_extreme_radius_50_no_crash"] = {
        "frozen_rebuilt": reb_p1,
        "v7_ok": ok_p1,
        "v7_precision_escalations": int(v7.last["precision_escalations"]),
        "v7_factory_escalations": int(v7.last["factory_escalations"]),
    }

    # Probe 1b: Quantitative B > 1 Bernoulli factory acceptance rate check at z=(6,0,0), zero drift
    bp = v7.plan[0][2]
    assert bp is not None
    z_test = (6.0, 0.0, 0.0)
    tau = 4.0 + 36.0
    v_val = 2.0 * bp.u * math.sqrt(tau)
    B_exact = math.exp(bp.c + bp.beta * tau) * (v_val + (1.0 + v_val) * math.expm1(bp.alpha * tau))
    p_exact = 1.0 / (1.0 + B_exact)
    M_mc = 4000
    acc = 0
    fac_hits = 0
    for i in range(M_mc):
        acc += int(v7.accept(SEED + 40000 + i, z_test, stage=2))
        fac_hits += int(v7.last["factories"])
    p_hat = acc / M_mc
    se = math.sqrt(p_exact * (1.0 - p_exact) / M_mc)
    z_stat = abs(p_hat - p_exact) / max(se, 1e-12)
    results["probe1b_factory_exact_rate"] = {
        "z_radius": 6.0,
        "B": B_exact,
        "factories_triggered": fac_hits,
        "exact_accept_prob": p_exact,
        "empirical_accept_prob": p_hat,
        "abs_z": z_stat,
        "M": M_mc,
        "passed": bool(B_exact > 1.0 and fac_hits == M_mc and z_stat < 3.0),
    }

    # Probe 2: Last-ulp order inversion
    u_edge = 1.0 - 2.0**-53
    ord_val = _order_precise_adaptive(u_edge, q=1.5, v=0.4)
    results["probe2_last_ulp_order_inversion"] = {
        "u": u_edge,
        "resolved_order": ord_val,
        "passed": isinstance(ord_val, int) and ord_val >= 1,
    }

    # Probe 3: Tiny drift L = 1e-18 quantitative acceptance rate (stage=2, exact p = 1/(1+B) ~ 1)
    v7_tiny = AdaptiveSignedSeries3D(zero_drift, 1.0e-18, 2048, [2048], m_target=0.05)
    M_tiny = 1000
    acc_t = 0
    ambig_t = 0
    for i in range(M_tiny):
        acc_t += int(v7_tiny.accept(SEED + 50000 + i, (1.0, 0.0, 0.0), stage=2))
        ambig_t += int(v7_tiny.last["ambig_events"])
    results["probe3_tiny_drift_1e_18_exact_rate"] = {
        "M": M_tiny,
        "empirical_accept_prob": acc_t / M_tiny,
        "expected_prob": 1.0,
        "total_ambig_events": ambig_t,
        "passed": bool(acc_t == M_tiny and ambig_t == M_tiny),
    }
    return results


def main() -> None:
    t0 = time.perf_counter()
    report = {
        "S1_crossover_ladder": run_s1_crossover(),
        "JointLaw_12D_audit": run_joint_law_audit(),
        "S2_discontinuous_borel": run_s2_discontinuous_borel(),
        "S3_dimension_validation_and_scaling": run_s3_dim_scaling_and_validation(),
        "S4_precision_stress": run_s4_precision_stress(),
        "total_elapsed_s": time.perf_counter() - t0,
    }
    out_path = _HERE / "week1_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved {out_path} in {report['total_elapsed_s']:.2f}s")

    print("\n=== S3 GeneralDimSignedSeries Distributional Validation (N=1024) ===")
    for r in report["S3_dimension_validation_and_scaling"]["validation_N1024"]:
        print(
            f"  d={r['d']:>2d}: |R|>B={r['envelope_violations']}/{r['envelope_checks']} "
            f"(max={r['max_abs_R_over_B']:.3f}), z_r2={r['z_norm_sq']:+.2f}, "
            f"fwer_ks_p={r['sidak_fwer_ks_p']:.3f}, E_p={r['energy_perm_p']:.3f}, passed={r['passed']}"
        )

    print("\n=== S4 Quantitative Precision Checks ===")
    for k, v in report["S4_precision_stress"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
