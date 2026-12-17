"""Week-1/2 Solid Baseline Extensions (Loop Iteration 1 — Remediated):
- S5a: High-power 3D Non-Gradient Oscillator Bootstrap SMC (N=16384, P=128, R=24)
       so B6 coarse SMC is cleanly rejected (|z| > 3.5).
- S5b: Ultra-Fine SMC (N=2^20=1,048,576, P=32) where Dense Euler B1 becomes infeasible.
- S6: High-power Ultra-Fine Non-Reversible ULA Bias Audit (M=2048, N in {4, 16, 64, 1024, 65536, 2^36, inf})
      settling the continuous_limit check and resolving the O(1/N) bias curve.
- B7: Uncapped Antithetic RG-MLMC vs v7-Adaptive on BOTH smooth Revolve AND discontinuous
      BorelSwitch, reporting language-independent call-normalized variance (avg_calls * SE^2).
- S7: L-scaling stress test (L in {1.0, 2.5, 5.0}, T=1.0) characterizing the O(L^2 T) frontier.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_REPL = _ROOT / "outputs" / "SparseReplication"
for p in (str(_HERE), str(_REPL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import blind as _blind  # noqa: E402
from adaptive_sparse_euler import AdaptiveSignedSeries3D  # noqa: E402

SEED = 20261217


def _logsumexp(a: np.ndarray) -> float:
    m = float(np.max(a))
    return m + math.log(float(np.sum(np.exp(a - m))))


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = weights.size
    positions = (rng.random() + np.arange(n)) / n
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)


# ---------------------------------------------------------------------------
# S5: 3D Non-Gradient Bounded Oscillator Sparse-Date Bootstrap SMC
# ---------------------------------------------------------------------------
def _osc_drift_scalar(x: Sequence[float]) -> Tuple[float, float, float]:
    L = 1.2
    s = L / math.sqrt(3.0)
    x0, x1, x2 = float(x[0]), float(x[1]), float(x[2])
    return (
        s * math.tanh(1.5 * x1 - 0.5 * x0),
        s * math.tanh(-1.5 * x0 - 0.5 * x1 + 0.4 * x2),
        s * math.tanh(0.8 * x0 * x1 - 0.6 * x2),
    )


def _osc_drift_vec(X: np.ndarray) -> np.ndarray:
    L = 1.2
    s = L / math.sqrt(3.0)
    return s * np.column_stack(
        (
            np.tanh(1.5 * X[:, 1] - 0.5 * X[:, 0]),
            np.tanh(-1.5 * X[:, 0] - 0.5 * X[:, 1] + 0.4 * X[:, 2]),
            np.tanh(0.8 * X[:, 0] * X[:, 1] - 0.6 * X[:, 2]),
        )
    )


def _step_osc_dense(
    X: np.ndarray, n_steps: int, dt_seg: float, rng: np.random.Generator
) -> np.ndarray:
    h = dt_seg / n_steps
    sh = math.sqrt(h)
    cur = X.copy()
    for _ in range(n_steps):
        cur = cur + h * _osc_drift_vec(cur) + sh * rng.standard_normal(cur.shape)
    return cur


def _run_smc(
    obs: np.ndarray,
    sigma_obs: float,
    n_particles: int,
    propagator: Callable[[np.ndarray, int, np.random.Generator], Tuple[np.ndarray, int]],
    seed: int,
) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    X = np.zeros((n_particles, 3), dtype=np.float64)
    log_lik = 0.0
    total_calls = 0
    inv_2var = 0.5 / (sigma_obs * sigma_obs)
    log_norm_c = -1.5 * math.log(2.0 * math.pi * sigma_obs * sigma_obs)
    t0 = time.perf_counter()
    for k in range(obs.shape[0]):
        X, calls_k = propagator(X, k, rng)
        total_calls += calls_k
        diff = X - obs[k][None, :]
        log_w = log_norm_c - inv_2var * np.sum(diff * diff, axis=1)
        log_lik += _logsumexp(log_w) - math.log(n_particles)
        w = np.exp(log_w - float(np.max(log_w)))
        w /= float(np.sum(w))
        idx = _systematic_resample(w, rng)
        X = X[idx]
    return log_lik, time.perf_counter() - t0, total_calls / n_particles


def run_s5_smc() -> Dict[str, Any]:
    """S5a (high-power N=16384) + S5b (ultra-fine N=2^20 where B1 is infeasible)."""
    L = 1.2
    N = 1 << 14
    K = 4
    seg_steps = N // K
    dt_seg = 1.0 / K
    sigma_obs = 0.35

    rng_gt = np.random.default_rng(SEED)
    x_true = np.zeros((1, 3), dtype=np.float64)
    obs = np.empty((K, 3), dtype=np.float64)
    for k in range(K):
        x_true = _step_osc_dense(x_true, seg_steps, dt_seg, rng_gt)
        obs[k] = x_true[0] + sigma_obs * rng_gt.standard_normal(3)

    def prop_dense(X: np.ndarray, _k: int, rng: np.random.Generator) -> Tuple[np.ndarray, int]:
        return _step_osc_dense(X, seg_steps, dt_seg, rng), X.shape[0] * seg_steps

    # High-precision reference: P=4096, R=4
    ref_lls = [_run_smc(obs, sigma_obs, 4096, prop_dense, SEED + 10 + r)[0] for r in range(4)]
    ref_ll = float(np.mean(ref_lls))
    ref_se = float(np.std(ref_lls, ddof=1) / math.sqrt(len(ref_lls)))

    # High-power comparison: P=128, R=24
    P, R = 128, 24

    def prop_coarse(X: np.ndarray, _k: int, rng: np.random.Generator) -> Tuple[np.ndarray, int]:
        return _step_osc_dense(X, 1, dt_seg, rng), X.shape[0]

    seg_sampler = AdaptiveSignedSeries3D(
        _osc_drift_scalar, L=L, N=seg_steps, obs_steps=[seg_steps], horizon=dt_seg, m_target=0.045
    )

    def prop_v7(X: np.ndarray, _k: int, rng: np.random.Generator) -> Tuple[np.ndarray, int]:
        out = np.empty_like(X)
        calls = 0
        for i in range(X.shape[0]):
            out[i] = seg_sampler.draw(rng, x0=X[i])[0]
            calls += int(seg_sampler.last["calls"])
        return out, calls

    s5a: Dict[str, Any] = {
        "model": "3D non-gradient bounded saturating oscillator (L=1.2, N=16384, K=4)",
        "reference_log_lik": ref_ll,
        "reference_se": ref_se,
        "n_particles": P,
        "n_replicates": R,
        "methods": {},
    }
    for name, prop in (
        ("B1_dense_euler_smc", prop_dense),
        ("B6_coarse_knot_smc", prop_coarse),
        ("v7_adaptive_exact_smc", prop_v7),
    ):
        lls, ts, cs = [], [], []
        for r in range(R):
            ll, dt_s, avg_c = _run_smc(obs, sigma_obs, P, prop, SEED + 100 + r)
            lls.append(ll)
            ts.append(dt_s)
            cs.append(avg_c)
        mean_ll = float(np.mean(lls))
        se_ll = float(np.std(lls, ddof=1) / math.sqrt(R))
        log_mean_z = _logsumexp(np.asarray(lls, dtype=np.float64)) - math.log(R)
        bias = mean_ll - ref_ll
        z = abs(bias) / max(math.hypot(se_ll, ref_se), 1e-12)
        s5a["methods"][name] = {
            "mean_log_lik": mean_ll,
            "se_log_lik": se_ll,
            "log_mean_Z_unbiased": log_mean_z,
            "bias_vs_ref": bias,
            "abs_z_vs_ref": z,
            "rmse_vs_ref": math.hypot(bias, se_ll),
            "avg_wall_ms": float(np.mean(ts) * 1e3),
            "avg_calls_per_particle": float(np.mean(cs)),
        }

    # S5b: Ultra-fine SMC (N = 2^20 = 1,048,576, K=4, P=32) — wall-clock & call crossover
    N_uf = 1 << 20
    seg_uf = N_uf // K
    P_uf = 32
    seg_uf_sampler = AdaptiveSignedSeries3D(
        _osc_drift_scalar, L=L, N=seg_uf, obs_steps=[seg_uf], horizon=dt_seg, m_target=0.045
    )

    def prop_v7_uf(X: np.ndarray, _k: int, rng: np.random.Generator) -> Tuple[np.ndarray, int]:
        out = np.empty_like(X)
        calls = 0
        for i in range(X.shape[0]):
            out[i] = seg_uf_sampler.draw(rng, x0=X[i])[0]
            calls += int(seg_uf_sampler.last["calls"])
        return out, calls

    def prop_b1_uf(X: np.ndarray, _k: int, rng: np.random.Generator) -> Tuple[np.ndarray, int]:
        return _step_osc_dense(X, seg_uf, dt_seg, rng), X.shape[0] * seg_uf

    ll_v7_uf, t_v7_uf, c_v7_uf = _run_smc(obs, sigma_obs, P_uf, prop_v7_uf, SEED + 901)
    ll_b1_uf, t_b1_uf, c_b1_uf = _run_smc(obs, sigma_obs, P_uf, prop_b1_uf, SEED + 902)
    s5b = {
        "N": N_uf,
        "K": K,
        "P": P_uf,
        "v7_adaptive_exact_smc": {
            "log_lik": ll_v7_uf,
            "wall_ms": t_v7_uf * 1e3,
            "calls_per_particle": c_v7_uf,
        },
        "B1_dense_euler_smc": {
            "log_lik": ll_b1_uf,
            "wall_ms": t_b1_uf * 1e3,
            "calls_per_particle": c_b1_uf,
        },
        "wall_speedup_v7_over_B1": t_b1_uf / max(t_v7_uf, 1e-12),
        "call_reduction_v7_over_B1": c_b1_uf / max(c_v7_uf, 1e-12),
    }
    return {"S5a_high_power_N16384": s5a, "S5b_ultrafine_N2p20": s5b}


# ---------------------------------------------------------------------------
# S6: High-Power Ultra-Fine Non-Reversible ULA Discretization Bias Audit
# ---------------------------------------------------------------------------
def _ula_drift_scalar(x: Sequence[float]) -> Tuple[float, float, float]:
    alpha, gamma = 0.8, 1.0
    x0, x1, x2 = float(x[0]), float(x[1]), float(x[2])
    inv = alpha / math.sqrt(1.0 + x0 * x0 + x1 * x1 + x2 * x2)
    g0, g1, g2 = inv * x0, inv * x1, inv * x2
    return (-g0 - gamma * g1, -g1 + gamma * g0, -g2)


def run_s6_ula_audit() -> Dict[str, Any]:
    """S6: High-power (M=4096) ULA bias ladder from N=4 up to N=2^36 & continuous limit."""
    L = 0.8 * math.sqrt(2.0)
    n_paths = 4096
    ladder = [4, 16, 64, 1024, 65536, 1 << 36]
    rows: List[Dict[str, Any]] = []

    for N in ladder:
        obs_steps = [N // 2, N]
        sampler = AdaptiveSignedSeries3D(
            _ula_drift_scalar, L=L, N=N, obs_steps=obs_steps, horizon=1.0, m_target=0.045
        )
        t0 = time.perf_counter()
        r2_vals = np.empty(n_paths, dtype=np.float64)
        lap_vals = np.empty(n_paths, dtype=np.float64)
        calls = 0
        for i in range(n_paths):
            pts = sampler.draw(SEED + 2000 + i)
            x1 = pts[-1]
            r2 = float(np.dot(x1, x1))
            r2_vals[i] = r2
            lap_vals[i] = math.exp(-0.5 * r2)
            calls += int(sampler.last["calls"])
        dt_ms = (time.perf_counter() - t0) / n_paths * 1e3
        rows.append(
            {
                "N": N,
                "step_size_h": 1.0 / N,
                "mean_norm_sq": float(np.mean(r2_vals)),
                "se_norm_sq": float(np.std(r2_vals, ddof=1) / math.sqrt(n_paths)),
                "mean_exp_neg_half_r2": float(np.mean(lap_vals)),
                "se_exp": float(np.std(lap_vals, ddof=1) / math.sqrt(n_paths)),
                "avg_calls": calls / n_paths,
                "per_path_ms": dt_ms,
                "blocks": sampler.total_blocks,
            }
        )

    s_cont = AdaptiveSignedSeries3D(
        _ula_drift_scalar, L=L, N=None, obs_steps=[0.5, 1.0], horizon=1.0, m_target=0.045
    )
    t0 = time.perf_counter()
    r2_c = np.empty(n_paths, dtype=np.float64)
    lap_c = np.empty(n_paths, dtype=np.float64)
    c_calls = 0
    for i in range(n_paths):
        pts = s_cont.draw(SEED + 5000 + i)
        r2 = float(np.dot(pts[-1], pts[-1]))
        r2_c[i] = r2
        lap_c[i] = math.exp(-0.5 * r2)
        c_calls += int(s_cont.last["calls"])
    cont_row = {
        "N": "continuous_limit",
        "step_size_h": 0.0,
        "mean_norm_sq": float(np.mean(r2_c)),
        "se_norm_sq": float(np.std(r2_c, ddof=1) / math.sqrt(n_paths)),
        "mean_exp_neg_half_r2": float(np.mean(lap_c)),
        "se_exp": float(np.std(lap_c, ddof=1) / math.sqrt(n_paths)),
        "avg_calls": c_calls / n_paths,
        "per_path_ms": (time.perf_counter() - t0) / n_paths * 1e3,
        "blocks": s_cont.total_blocks,
    }
    r_big = rows[-1]
    z_cont_vs_2p36 = abs(cont_row["mean_norm_sq"] - r_big["mean_norm_sq"]) / math.hypot(
        cont_row["se_norm_sq"], r_big["se_norm_sq"]
    )
    return {
        "model": "3D non-reversible pseudo-Huber ULA (alpha=0.8, gamma=1.0, L=1.1314)",
        "n_paths": n_paths,
        "ladder": rows,
        "continuous_ref": cont_row,
        "z_cont_vs_2p36_norm_sq": z_cont_vs_2p36,
    }


# ---------------------------------------------------------------------------
# B7: Uncapped Antithetic RG-MLMC vs v7-Adaptive on Smooth AND Discontinuous Drifts
# ---------------------------------------------------------------------------
def _revolve_vec(X: np.ndarray) -> np.ndarray:
    Q = np.array([[1.0, 2.0, 2.0], [2.0, 1.0, -2.0], [-2.0, 2.0, -1.0]]) / 3.0
    theta = np.array([3.0, -9.0, 5.0]) / 8.0
    omega = 13.0 / 4.0
    scale = 1.125 / math.sqrt(3.0)
    return scale * np.sin(omega * (X @ Q.T) + theta)


def _borel_switch_vec(X: np.ndarray) -> np.ndarray:
    s3 = 1.2 / math.sqrt(3.0)
    b0 = np.where(X[:, 1] >= 0.0, s3, -s3)
    b1 = np.where(X[:, 0] >= 0.0, -s3, s3)
    b2 = np.where(np.sin(3.0 * X[:, 2]) >= 0.0, s3, -s3)
    return np.column_stack((b0, b1, b2))


def _borel_switch_scalar(x: Sequence[float]) -> Tuple[float, float, float]:
    s3 = 1.2 / math.sqrt(3.0)
    b0 = s3 if x[1] >= 0.0 else -s3
    b1 = -s3 if x[0] >= 0.0 else s3
    b2 = s3 if math.sin(3.0 * x[2]) >= 0.0 else -s3
    return (b0, b1, b2)


def _eval_observables(paths: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    f_smooth = np.mean(np.sum(paths * paths, axis=2), axis=1)
    f_disc = (
        (paths[:, 0, 0] > 0.0)
        & (paths[:, 1, 1] > 0.0)
        & (paths[:, 2, 2] > 0.0)
        & (np.sum(paths[:, 3, :] ** 2, axis=1) > 1.0)
    ).astype(np.float64)
    return f_smooth, f_disc


def _antithetic_rg_mlmc(
    drift_vec: Callable[[np.ndarray], np.ndarray],
    n_samples: int,
    seed: int,
    base_steps: int = 8,
    r_geom: float = 0.40,
) -> Dict[str, Any]:
    """Uncapped Antithetic Rhee-Glynn MLMC (Giles-Szpruch swapped increments)."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    q_corr = 0.40
    levels = np.zeros(n_samples, dtype=np.int64)
    active = rng.random(n_samples) < q_corr
    n_act = int(active.sum())
    if n_act > 0:
        u = rng.random(n_act)
        lv = 1 + np.floor(np.log(1.0 - u) / math.log(r_geom)).astype(np.int64)
        levels[active] = lv

    def _sim_euler_dates(dW: np.ndarray, n_steps: int) -> np.ndarray:
        M = dW.shape[0]
        h = 1.0 / n_steps
        q_step = n_steps // 4
        X = np.zeros((M, 3), dtype=np.float64)
        out = np.empty((M, 4, 3), dtype=np.float64)
        for s in range(1, n_steps + 1):
            X = X + h * drift_vec(X) + dW[:, s - 1, :]
            if s % q_step == 0:
                out[:, (s // q_step) - 1, :] = X
        return out

    dW0 = rng.standard_normal((n_samples, base_steps, 3)) * math.sqrt(1.0 / base_steps)
    sm0_p, di0_p = _eval_observables(_sim_euler_dates(dW0, base_steps))
    sm0_n, di0_n = _eval_observables(_sim_euler_dates(-dW0, base_steps))
    est_sm = 0.5 * (sm0_p + sm0_n)
    est_di = 0.5 * (di0_p + di0_n)
    total_calls = 2 * n_samples * base_steps

    max_l = int(levels.max())
    for l in range(1, max_l + 1):
        idx = np.flatnonzero(levels == l)
        if idx.size == 0:
            continue
        m_l = idx.size
        nf = base_steps * (1 << l)
        nc = nf // 2
        p_l = q_corr * (1.0 - r_geom) * (r_geom ** (l - 1))
        dWf = rng.standard_normal((m_l, nf, 3)) * math.sqrt(1.0 / nf)
        dWa = dWf.reshape(m_l, nc, 2, 3)[:, :, ::-1, :].reshape(m_l, nf, 3)
        dWc = dWf.reshape(m_l, nc, 2, 3).sum(axis=2)

        sm_f, di_f = _eval_observables(_sim_euler_dates(dWf, nf))
        sm_a, di_a = _eval_observables(_sim_euler_dates(dWa, nf))
        sm_c, di_c = _eval_observables(_sim_euler_dates(dWc, nc))

        est_sm[idx] += (0.5 * (sm_f + sm_a) - sm_c) / p_l
        est_di[idx] += (0.5 * (di_f + di_a) - di_c) / p_l
        total_calls += m_l * (2 * nf + nc)

    dt_s = time.perf_counter() - t0
    avg_calls = total_calls / n_samples
    sm_var = float(np.var(est_sm, ddof=1))
    di_var = float(np.var(est_di, ddof=1))
    return {
        "n_samples": n_samples,
        "elapsed_s": dt_s,
        "avg_calls_per_sample": avg_calls,
        "max_level_hit": max_l,
        "smooth_mean": float(np.mean(est_sm)),
        "smooth_se": math.sqrt(sm_var / n_samples),
        "smooth_call_var": avg_calls * sm_var,
        "smooth_wall_var": dt_s * sm_var / n_samples,
        "disc_mean": float(np.mean(est_di)),
        "disc_se": math.sqrt(di_var / n_samples),
        "disc_call_var": avg_calls * di_var,
        "disc_wall_var": dt_s * di_var / n_samples,
        "disc_max_abs_sample": float(np.max(np.abs(est_di))),
        "produces_unweighted_joint_samples": False,
    }


def _run_b7_pair(
    name: str,
    drift_scalar: Callable[[Sequence[float]], Tuple[float, float, float]],
    drift_vec: Callable[[np.ndarray], np.ndarray],
    L: float,
    seed_offset: int,
) -> Dict[str, Any]:
    b7 = _antithetic_rg_mlmc(drift_vec, n_samples=4000, seed=SEED + seed_offset)

    n_v7 = 512
    s_v7 = AdaptiveSignedSeries3D(
        drift_scalar, L=L, N=None, obs_steps=[0.25, 0.50, 0.75, 1.00], horizon=1.0, m_target=0.045
    )
    t0 = time.perf_counter()
    paths = np.empty((n_v7, 4, 3), dtype=np.float64)
    calls = 0
    for i in range(n_v7):
        paths[i] = s_v7.draw(SEED + seed_offset + 10000 + i)
        calls += int(s_v7.last["calls"])
    dt_v7 = time.perf_counter() - t0
    sm_v7, di_v7 = _eval_observables(paths)
    avg_c = calls / n_v7
    sm_var = float(np.var(sm_v7, ddof=1))
    di_var = float(np.var(di_v7, ddof=1))
    v7_res = {
        "n_samples": n_v7,
        "elapsed_s": dt_v7,
        "avg_calls_per_sample": avg_c,
        "smooth_mean": float(np.mean(sm_v7)),
        "smooth_se": math.sqrt(sm_var / n_v7),
        "smooth_call_var": avg_c * sm_var,
        "smooth_wall_var": dt_v7 * sm_var / n_v7,
        "disc_mean": float(np.mean(di_v7)),
        "disc_se": math.sqrt(di_var / n_v7),
        "disc_call_var": avg_c * di_var,
        "disc_wall_var": dt_v7 * di_var / n_v7,
        "disc_max_abs_sample": float(np.max(np.abs(di_v7))),
        "produces_unweighted_joint_samples": True,
    }
    return {
        "field": name,
        "B7_antithetic_rg_mlmc": b7,
        "v7_adaptive_exact_continuous": v7_res,
        "call_var_ratio_B7_over_v7_smooth": b7["smooth_call_var"] / max(v7_res["smooth_call_var"], 1e-12),
        "call_var_ratio_B7_over_v7_disc": b7["disc_call_var"] / max(v7_res["disc_call_var"], 1e-12),
        "smooth_z_consistency": abs(b7["smooth_mean"] - v7_res["smooth_mean"])
        / math.hypot(b7["smooth_se"], v7_res["smooth_se"]),
        "disc_z_consistency": abs(b7["disc_mean"] - v7_res["disc_mean"])
        / math.hypot(b7["disc_se"], v7_res["disc_se"]),
    }


def run_s7_L_scaling() -> Dict[str, Any]:
    """S7: Stress-test L in {1.0, 2.5, 5.0} at T=1.0, N=2^28 to expose Theta(L^2 T) frontier."""
    m_rev = _blind.models[0]
    base_b, base_L = m_rev.b, m_rev.L
    N = 1 << 28
    rows = []
    for L_val in (1.0, 2.5, 5.0):
        fac = L_val / base_L

        def scaled_b(x: Sequence[float], f: float = fac) -> Tuple[float, float, float]:
            b0, b1, b2 = base_b(x)
            return (f * b0, f * b1, f * b2)

        s = AdaptiveSignedSeries3D(scaled_b, L=L_val, N=N, obs_steps=[N], horizon=1.0, m_target=0.045)
        n_p = 16 if L_val <= 2.5 else 4
        t0 = time.perf_counter()
        calls = 0
        for i in range(n_p):
            _ = s.draw(SEED + 30000 + int(L_val * 100) + i)
            calls += int(s.last["calls"])
        dt_ms = (time.perf_counter() - t0) / n_p * 1e3
        rows.append(
            {
                "L": L_val,
                "blocks": s.total_blocks,
                "avg_calls": calls / n_p,
                "calls_per_L2": (calls / n_p) / (L_val * L_val),
                "per_path_ms": dt_ms,
            }
        )
    return {"N": N, "T": 1.0, "scaling": rows}


def main() -> None:
    t0 = time.perf_counter()
    m_rev = _blind.models[0]
    report = {
        "S5_smc_non_gradient_oscillator": run_s5_smc(),
        "S6_ultra_fine_ula_audit": run_s6_ula_audit(),
        "B7_smooth_Revolve": _run_b7_pair("Revolve (smooth C^inf)", m_rev.b, _revolve_vec, m_rev.L, 500),
        "B7_discontinuous_BorelSwitch": _run_b7_pair(
            "BorelSwitch (discontinuous H=inf)", _borel_switch_scalar, _borel_switch_vec, 1.2, 600
        ),
        "S7_L_scaling_frontier": run_s7_L_scaling(),
        "total_elapsed_s": time.perf_counter() - t0,
    }
    out_path = _HERE / "s5_s6_b7_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved {out_path} in {report['total_elapsed_s']:.2f}s")

    s5a = report["S5_smc_non_gradient_oscillator"]["S5a_high_power_N16384"]
    print(f"\n=== S5a High-Power SMC (N=16384, P={s5a['n_particles']}, R={s5a['n_replicates']}) ===")
    print(f"  Ref log-lik (P=4096): {s5a['reference_log_lik']:.4f} +/- {s5a['reference_se']:.4f}")
    for name, d in s5a["methods"].items():
        print(
            f"  {name:>22}: ll={d['mean_log_lik']:.4f} +/- {d['se_log_lik']:.4f} "
            f"(|z|={d['abs_z_vs_ref']:.2f}, RMSE={d['rmse_vs_ref']:.4f}), "
            f"calls/p={d['avg_calls_per_particle']:.1f}, wall={d['avg_wall_ms']:.1f}ms"
        )
    s5b = report["S5_smc_non_gradient_oscillator"]["S5b_ultrafine_N2p20"]
    print(
        f"=== S5b Ultra-Fine SMC (N=2^20, P={s5b['P']}) ===\n"
        f"  v7: wall={s5b['v7_adaptive_exact_smc']['wall_ms']:.1f}ms, calls/p={s5b['v7_adaptive_exact_smc']['calls_per_particle']:.1f} | "
        f"B1: wall={s5b['B1_dense_euler_smc']['wall_ms']:.1f}ms, calls/p={s5b['B1_dense_euler_smc']['calls_per_particle']:.1f} | "
        f"speedup={s5b['wall_speedup_v7_over_B1']:.2f}x, call_red={s5b['call_reduction_v7_over_B1']:.0f}x"
    )

    s6 = report["S6_ultra_fine_ula_audit"]
    print(f"\n=== S6 High-Power ULA Audit (M={s6['n_paths']}, z_cont_vs_2p36={s6['z_cont_vs_2p36_norm_sq']:.2f}) ===")
    for r in s6["ladder"] + [s6["continuous_ref"]]:
        print(
            f"  N={str(r['N']):>16}: E[|X1|^2]={r['mean_norm_sq']:.4f}+/-{r['se_norm_sq']:.4f}, "
            f"E[exp(-|X1|^2/2)]={r['mean_exp_neg_half_r2']:.4f}+/-{r['se_exp']:.4f}, "
            f"calls={r['avg_calls']:.1f}, wall={r['per_path_ms']:.2f}ms"
        )

    for key in ("B7_smooth_Revolve", "B7_discontinuous_BorelSwitch"):
        b = report[key]
        print(f"\n=== {key} ===")
        for m in ("B7_antithetic_rg_mlmc", "v7_adaptive_exact_continuous"):
            d = b[m]
            print(
                f"  {m:>28}: smooth={d['smooth_mean']:.4f}+/-{d['smooth_se']:.4f} (call*var={d['smooth_call_var']:.1f}), "
                f"disc={d['disc_mean']:.4f}+/-{d['disc_se']:.4f} (call*var={d['disc_call_var']:.2f}, max|Y|={d['disc_max_abs_sample']:.1f}), "
                f"calls={d['avg_calls_per_sample']:.1f}"
            )
        print(
            f"  B7/v7 call*var ratio: smooth={b['call_var_ratio_B7_over_v7_smooth']:.2f}x, "
            f"disc={b['call_var_ratio_B7_over_v7_disc']:.2f}x | "
            f"consistency |z|: smooth={b['smooth_z_consistency']:.2f}, disc={b['disc_z_consistency']:.2f}"
        )

    print("\n=== S7 L-Scaling Frontier (N=2^28, T=1.0) ===")
    for r in report["S7_L_scaling_frontier"]["scaling"]:
        print(
            f"  L={r['L']:.1f}: blocks={r['blocks']:5d}, calls={r['avg_calls']:7.1f} "
            f"(calls/L^2={r['calls_per_L2']:.1f}), wall={r['per_path_ms']:.2f}ms"
        )


if __name__ == "__main__":
    main()
