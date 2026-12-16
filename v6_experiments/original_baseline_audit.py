"""Original-problem & baseline head-to-head audit for sparse-euler-sampling."""
from __future__ import annotations
import sys

import importlib.util
import inspect
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize, stats

SEED = 20260401


def _safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe(v) for v in obj]
    return repr(obj)


def _load(name: str, path: Path) -> Tuple[Optional[Any], Optional[str]]:
    if not path.exists():
        return None, f"missing: {path}"
    try:
        spec = importlib.util.spec_from_file_location(name, str(path))
        if spec is None or spec.loader is None:
            return None, f"invalid spec: {path}"
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _call_kw(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    params = inspect.signature(fn).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    return fn(*args, **{k: v for k, v in kwargs.items() if k in params})


def _as_1d(obj: Any) -> np.ndarray:
    if isinstance(obj, np.ndarray):
        return np.asarray(obj, dtype=float).ravel()
    if isinstance(obj, dict):
        for k in ("diffs", "diff", "delta", "Y", "y", "y_hat", "fitted", "x", "values"):
            if k in obj and obj[k] is not None:
                return np.asarray(obj[k], dtype=float).ravel()
        if "fine" in obj and "coarse" in obj:
            return np.asarray(obj["fine"], dtype=float).ravel() - np.asarray(obj["coarse"], dtype=float).ravel()
    if hasattr(obj, "x") and isinstance(getattr(obj, "x"), np.ndarray):
        return np.asarray(getattr(obj, "x"), dtype=float).ravel()
    if isinstance(obj, (tuple, list)) and obj:
        a0 = np.asarray(obj[0], dtype=float).ravel()
        if len(obj) >= 2 and isinstance(obj[1], (np.ndarray, list)):
            a1 = np.asarray(obj[1], dtype=float).ravel()
            if a0.size == a1.size > 1:
                m0, m1 = abs(float(np.mean(a0))), abs(float(np.mean(a1)))
                if m0 > 1e-3 and m1 > 1e-3 and 0.5 <= m0 / m1 <= 2.0 and np.std(a0) > 1e-12 and np.std(a1) > 1e-12:
                    if float(np.corrcoef(a0, a1)[0, 1]) > 0.7:
                        return a0 - a1
        return a0
    raise ValueError(f"cannot extract 1d array from {type(obj).__name__}")


def _est_se(obj: Any) -> Tuple[float, Optional[float]]:
    if isinstance(obj, (int, float, np.integer, np.floating)):
        return float(obj), None
    if isinstance(obj, dict):
        est = next((float(obj[k]) for k in ("estimate", "extrapolated_estimate", "value", "mean", "est", "price") if k in obj and obj[k] is not None), None)
        se = next((float(obj[k]) for k in ("se", "std_err", "stderr", "std") if k in obj and obj[k] is not None), None)
        if se is None and obj.get("var") is not None:
            se = math.sqrt(max(float(obj["var"]), 0.0))
        if est is not None:
            return est, se
    for a in ("rich_estimate", "mlmc_estimate", "estimate", "extrapolated_estimate", "value", "mean", "est"):
        if hasattr(obj, a) and getattr(obj, a) is not None:
            se = next((float(getattr(obj, s)) for s in ("rich_se", "mlmc_se", "se", "std_err", "stderr", "std") if getattr(obj, s, None) is not None), None)
            return float(getattr(obj, a)), se
    if isinstance(obj, (tuple, list)) and obj:
        se = float(obj[1]) if len(obj) > 1 and isinstance(obj[1], (int, float, np.number)) else None
        return float(obj[0]), se
    raise ValueError(f"cannot extract estimate from {type(obj).__name__}")


def _attr(obj: Any, names: Sequence[str], default: Any) -> Any:
    return next((getattr(obj, n) for n in names if hasattr(obj, n) and getattr(obj, n) is not None), default)


def _energy_dist_and_perm_p(X: np.ndarray, Y: np.ndarray, n_perm: int = 200, seed: int = SEED) -> Tuple[float, float]:
    """Two-sample Székely-Rizzo Energy Distance in R^d and permutation p-value."""
    n, m = X.shape[0], Y.shape[0]
    Z = np.vstack([X, Y])
    # Pairwise Euclidean distance matrix
    sq = np.sum(Z * Z, axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T), 0.0)
    D = np.sqrt(D2)

    def _stat(idx_x: np.ndarray, idx_y: np.ndarray) -> float:
        d_xy = D[np.ix_(idx_x, idx_y)].mean()
        d_xx = D[np.ix_(idx_x, idx_x)].sum() / max(n * (n - 1), 1)
        d_yy = D[np.ix_(idx_y, idx_y)].sum() / max(m * (m - 1), 1)
        return float(max(0.0, 2.0 * d_xy - d_xx - d_yy))

    ix0, iy0 = np.arange(n), np.arange(n, n + m)
    obs = _stat(ix0, iy0)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(n + m)
        if _stat(perm[:n], perm[n:]) >= obs - 1e-15:
            ge += 1
    p_val = float((ge + 1) / (n_perm + 1))
    return obs, p_val


def _joint_law_metrics(
    cand: np.ndarray,
    ref: np.ndarray,
    obs_fracs: Sequence[float],
    perm_seed: int,
) -> Dict[str, Any]:
    """Compare multi-time joint distribution of cand (M, K, 3) vs ref (M_ref, K, 3)."""
    M, K, D = cand.shape
    M_ref = ref.shape[0]
    Yc = cand.reshape(M, K * D)
    Yr = ref.reshape(M_ref, K * D)

    mu_c, mu_r = Yc.mean(axis=0), Yr.mean(axis=0)
    cov_c, cov_r = np.cov(Yc, rowvar=False), np.cov(Yr, rowvar=False)
    cov_diff = cov_c - cov_r

    # Cross-time off-diagonal block Frobenius error Cov(X_{t_i}, X_{t_j}), i != j
    cross_sq = 0.0
    for i in range(K):
        for j in range(K):
            if i != j:
                blk = cov_diff[i * D:(i + 1) * D, j * D:(j + 1) * D]
                cross_sq += float(np.sum(blk * blk))
    cross_cov_fro = math.sqrt(cross_sq)

    per_time: Dict[str, Dict[str, float]] = {}
    for k, tf in enumerate(obs_fracs):
        mc, mr = cand[:, k, :].mean(axis=0), ref[:, k, :].mean(axis=0)
        cc, cr = np.cov(cand[:, k, :], rowvar=False), np.cov(ref[:, k, :], rowvar=False)
        per_time[f"t={tf:.2f}"] = {
            "mean_l2_err": float(np.linalg.norm(mc - mr)),
            "cov_fro_err": float(np.linalg.norm(cc - cr, ord="fro")),
        }

    # Marginal KS across all K*D joint coordinates
    ks_vals, ks_ps = [], []
    for col in range(K * D):
        res = stats.ks_2samp(Yc[:, col], Yr[:, col])
        ks_vals.append(float(res.statistic))
        ks_ps.append(float(res.pvalue))

    # Increment KS across all K*D increment coordinates: X_{t_k} - X_{t_{k-1}}
    inc_c = np.diff(np.concatenate([np.zeros((M, 1, D)), cand], axis=1), axis=1).reshape(M, K * D)
    inc_r = np.diff(np.concatenate([np.zeros((M_ref, 1, D)), ref], axis=1), axis=1).reshape(M_ref, K * D)
    iks_vals, iks_ps = [], []
    for col in range(K * D):
        res = stats.ks_2samp(inc_c[:, col], inc_r[:, col])
        iks_vals.append(float(res.statistic))
        iks_ps.append(float(res.pvalue))

    # Full 12D two-sample Energy Distance (subsample ref to 512 for speed)
    e_dist, e_pval = _energy_dist_and_perm_p(Yc, Yr[:min(512, M_ref)], n_perm=200, seed=perm_seed)

    return {
        "joint_dim": K * D,
        "joint_mean_l2_err": float(np.linalg.norm(mu_c - mu_r)),
        "joint_cov_fro_err": float(np.linalg.norm(cov_diff, ord="fro")),
        "cross_time_cov_fro_err": cross_cov_fro,
        "per_time_marginals": per_time,
        "max_marginal_ks_12d": float(max(ks_vals)),
        "min_marginal_ks_p": float(min(ks_ps)),
        "max_increment_ks_12d": float(max(iks_vals)),
        "min_increment_ks_p": float(min(iks_ps)),
        "joint_energy_distance": e_dist,
        "energy_perm_p_value": e_pval,
    }


def _check_original_problem(repo_root: Path, v6: Any, v5: Any) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    v6_pub = sorted(n for n in dir(v6) if not n.startswith("_")) if v6 else []
    v5_pub = sorted(n for n in dir(v5) if not n.startswith("_")) if v5 else []
    tokens = ("sparse", "leap", "rebuilt", "euler_chain", "obs_time", "revolve", "creases", "orbit", "bounded_drift")
    matched_v6 = [n for n in v6_pub if any(t in n.lower() for t in tokens)]
    aligned = len(matched_v6) > 0

    # Unit-horizon N=16384 Euler chain observed at 4 sparse times: t in {0.25, 0.50, 0.75, 1.00}
    n_steps = 1 << 14  # 16384 = 2048 * 8
    h = 1.0 / n_steps
    sqrt_h = math.sqrt(h)
    dates_2048 = [512, 1024, 1536, 2048]
    obs_steps = [d * (n_steps // 2048) for d in dates_2048]  # [4096, 8192, 12288, 16384]
    obs_fracs = [s / n_steps for s in obs_steps]
    n_ref, n_cand = 1024, 256

    def revolve_scalar(x: Sequence[float]) -> Tuple[float, float, float]:
        r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2]
        inv = 1.0 / (1.0 + r2)
        return (-x[1] * inv, x[0] * inv, math.sin(x[2]) * inv)

    # 1) Dense Euler reference ensemble (M_ref=1024 paths, 16384 steps/path)
    t0 = time.perf_counter()
    rng_d = np.random.default_rng(SEED)
    X_d = np.zeros((n_ref, 3))
    dense_samples = np.empty((n_ref, len(obs_steps), 3))
    obs_map = {step: idx for idx, step in enumerate(obs_steps)}
    for k in range(1, n_steps + 1):
        r2 = np.sum(X_d * X_d, axis=1, keepdims=True)
        b_vec = np.column_stack((-X_d[:, 1], X_d[:, 0], np.sin(X_d[:, 2]))) / (1.0 + r2)
        X_d = X_d + h * b_vec + sqrt_h * rng_d.standard_normal((n_ref, 3))
        if k in obs_map:
            dense_samples[:, obs_map[k], :] = X_d
    t_dense = time.perf_counter() - t0

    # 2) Coarse 4-step sparse-knot baseline ensemble (M=256 paths, 4 drift calls/path)
    t1 = time.perf_counter()
    rng_s = np.random.default_rng(SEED + 1)
    X_s = np.zeros((n_cand, 3))
    sparse_samples = np.empty((n_cand, len(obs_steps), 3))
    prev_t = 0
    for idx, t_obs in enumerate(obs_steps):
        dt_seg = (t_obs - prev_t) * h
        r2 = np.sum(X_s * X_s, axis=1, keepdims=True)
        b_vec = np.column_stack((-X_s[:, 1], X_s[:, 0], np.sin(X_s[:, 2]))) / (1.0 + r2)
        X_s = X_s + dt_seg * b_vec + math.sqrt(dt_seg) * rng_s.standard_normal((n_cand, 3))
        sparse_samples[:, idx, :] = X_s
        prev_t = t_obs
    t_sparse = time.perf_counter() - t1
    sparse_metrics = _joint_law_metrics(sparse_samples, dense_samples, obs_fracs, perm_seed=SEED + 11)

    # 3) Repo's original exact sparse sampler (outputs/SparseReplication/rebuilt.py)
    rebuilt_dir = repo_root / "outputs" / "SparseReplication"
    rebuilt_res: Dict[str, Any] = {"available": False}
    if (rebuilt_dir / "rebuilt.py").is_file():
        try:
            if str(rebuilt_dir) not in sys.path:
                sys.path.insert(0, str(rebuilt_dir))
            rebuilt_mod, r_err = _load("orig_sparse_rebuilt", rebuilt_dir / "rebuilt.py")
            if rebuilt_mod is None:
                raise RuntimeError(r_err or "load failed")
            t2 = time.perf_counter()
            sampler = rebuilt_mod.setup(revolve_scalar, 1.0, None, n_steps, dates_2048)
            rebuilt_samples = np.empty((n_cand, len(obs_steps), 3))
            total_calls = 0
            for i in range(n_cand):
                rebuilt_samples[i] = sampler.draw(SEED + 1000 + i)
                total_calls += int(sampler.last.get("calls", 0))
            t_rebuilt = time.perf_counter() - t2
            rm = _joint_law_metrics(rebuilt_samples, dense_samples, obs_fracs, perm_seed=SEED + 22)
            rebuilt_res = {
                "available": True,
                "n_paths": n_cand,
                "avg_drift_calls_per_path": float(total_calls / n_cand),
                "drift_call_reduction_vs_dense": float(n_steps / max(total_calls / n_cand, 1.0)),
                "elapsed_s": t_rebuilt,
                "joint_distribution_vs_dense": rm,
            }
        except Exception as exc:
            rebuilt_res = {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    micro = {
        "n_steps": n_steps,
        "horizon": 1.0,
        "obs_steps": obs_steps,
        "obs_times": obs_fracs,
        "joint_dim": len(obs_steps) * 3,
        "drift_field": "Revolve (3D bounded, ||b|| <= 1)",
        "naive_dense_euler": {
            "n_paths": n_ref,
            "drift_calls_per_path": n_steps,
            "elapsed_s": t_dense,
        },
        "original_rebuilt_exact": rebuilt_res,
        "sparse_knot_baseline": {
            "n_paths": n_cand,
            "drift_calls_per_path": len(obs_steps),
            "elapsed_s": t_sparse,
            "joint_distribution_vs_dense": sparse_metrics,
        },
        "v6_1_status": "not_implemented_due_to_problem_drift",
    }
    align = {
        "title": "Sampling an Euler chain at sparse observation times",
        "repo_files": {
            "README.md": (repo_root / "README.md").exists(),
            "outputs/SparseReplication/rebuilt.py": (rebuilt_dir / "rebuilt.py").exists(),
            "outputs/SparseReplication/leap.py": (rebuilt_dir / "leap.py").exists(),
        },
        "v6_exports": v6_pub, "v5_exports": v5_pub, "matched_v6": matched_v6, "aligned": aligned,
        "diagnosis": "v5.1 与冻结 v6.1 均已漂移至 CEV/Clark-Cameron MLMC + Richardson + PAVA，未实现 3D 多观测时刻联合分布精确 Euler 链抽样器。",
    }
    chks: List[Dict[str, Any]] = [
        {
            "name": "original_problem_alignment", "category": "original_problem",
            "threshold": "冻结 v6.1 须直接支持原问题（3D 稀疏观测时刻精确 Euler 链抽样）",
            "actual": {"aligned": aligned, "matched_v6": matched_v6, "v6_export_count": len(v6_pub)},
            "passed": aligned, "detail": align["diagnosis"],
        },
        {
            "name": "v6_original_joint_law_coverage", "category": "original_problem_joint_law",
            "threshold": "冻结 v6.1 可对 4 个稀疏观测时刻 (12D) 联合分布抽样并通过双样本检验",
            "actual": "not_implemented",
            "passed": False,
            "detail": "冻结 v6.1 未实现多观测时刻联合分布抽样接口，无法参与 12D 联合分布检验。",
        },
    ]
    if rebuilt_res.get("available"):
        rm = rebuilt_res["joint_distribution_vs_dense"]
        p_e = rm["energy_perm_p_value"]
        p_ks = rm["min_marginal_ks_p"]
        avg_c = rebuilt_res["avg_drift_calls_per_path"]
        ok_reb = bool(p_e >= 0.01 and p_ks >= 0.001 and avg_c < 1000.0)
        chks.append({
            "name": "original_rebuilt_joint_law_match", "category": "original_problem_joint_law",
            "threshold": "原仓 rebuilt 12D 联合分布能量距离 p>=0.01 且 12 维边际最小 KS p>=0.001 且均值漂移调用<1000",
            "actual": {
                "energy_dist": rm["joint_energy_distance"],
                "energy_p": p_e,
                "max_ks_12d": rm["max_marginal_ks_12d"],
                "min_ks_p": p_ks,
                "cross_time_cov_fro": rm["cross_time_cov_fro_err"],
                "avg_calls": avg_c,
            },
            "passed": ok_reb,
            "detail": f"rebuilt 12D E={rm['joint_energy_distance']:.4f}(p={p_e:.3f}), cross_cov={rm['cross_time_cov_fro_err']:.3f}, calls={avg_c:.1f}/16384 vs sparse_knot E={sparse_metrics['joint_energy_distance']:.4f}(p={sparse_metrics['energy_perm_p_value']:.3f})",
        })
    return align, micro, chks


def _run_clark_cameron(v6: Any, v5: Any) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    checks: List[Dict[str, Any]] = []
    levels, n_paths = [0, 1, 2, 3, 4], [6000, 3000, 1500, 800, 400]
    p6 = v6.ClarkCameronParams() if (v6 and hasattr(v6, "ClarkCameronParams")) else None
    T = float(_attr(p6, ("T", "maturity"), 1.0)) if p6 else 1.0
    K = float(_attr(p6, ("strike", "K"), 0.0)) if p6 else 0.0
    x1_0 = float(_attr(p6, ("x1_0", "x0_1"), 0.0)) if p6 else 0.0
    x2_0 = float(_attr(p6, ("x2_0", "x0_2"), 0.0)) if p6 else 0.0
    base = int(_attr(p6, ("base_steps", "n0"), 4)) if p6 else 4

    rng_ref = np.random.default_rng(999999)
    k_idx = np.arange(1, 129, dtype=float)
    lam = 1.0 / ((math.pi * (k_idx - 0.5)) ** 2)
    z = rng_ref.standard_normal((50000, 128))
    v_kl = (T ** 2) * ((z ** 2) @ lam + (0.5 - float(np.sum(lam))))
    sig = np.sqrt(np.maximum(v_kl, 1e-18))
    pay_ref = sig / math.sqrt(2.0 * math.pi) if abs(x2_0 - K) < 1e-12 else (x2_0 - K) * stats.norm.cdf((x2_0 - K) / sig) + sig * stats.norm.pdf((x2_0 - K) / sig)
    ref_val, ref_se = float(np.mean(pay_ref)), float(np.std(pay_ref, ddof=1) / math.sqrt(pay_ref.size))

    t0, rng_a = time.perf_counter(), np.random.default_rng(SEED)
    a_means, a_vars, steps_total = [], [], 0
    for lvl, n in zip(levels, n_paths):
        nf = base * (2 ** lvl)
        sdt = math.sqrt(T / nf)
        dw1, dw2 = rng_a.standard_normal((n, nf)) * sdt, rng_a.standard_normal((n, nf)) * sdt
        x1, x2 = np.full(n, x1_0), np.full(n, x2_0)
        for j in range(nf):
            x2 += x1 * dw2[:, j]; x1 += dw1[:, j]
        pf = np.maximum(x2 - K, 0.0)
        if lvl == 0:
            diffs = pf; steps_total += n * nf
        else:
            dw1a = dw1.reshape(n, nf // 2, 2)[:, :, ::-1].reshape(n, nf)
            dw2a = dw2.reshape(n, nf // 2, 2)[:, :, ::-1].reshape(n, nf)
            x1a, x2a = np.full(n, x1_0), np.full(n, x2_0)
            for j in range(nf):
                x2a += x1a * dw2a[:, j]; x1a += dw1a[:, j]
            nc = nf // 2
            dw1c, dw2c = dw1.reshape(n, nc, 2).sum(2), dw2.reshape(n, nc, 2).sum(2)
            x1c, x2c = np.full(n, x1_0), np.full(n, x2_0)
            for j in range(nc):
                x2c += x1c * dw2c[:, j]; x1c += dw1c[:, j]
            diffs = 0.5 * (pf + np.maximum(x2a - K, 0.0)) - np.maximum(x2c - K, 0.0)
            steps_total += n * (2 * nf + nc)
        a_means.append(float(np.mean(diffs))); a_vars.append(float(np.var(diffs, ddof=1)))
    anti_est = float(sum(a_means))
    anti_se = math.sqrt(sum(v / n for v, n in zip(a_vars, n_paths)))
    anti_res = {"estimate": anti_est, "se": anti_se, "abs_error": abs(anti_est - ref_val), "rmse": math.hypot(anti_est - ref_val, anti_se), "elapsed_s": time.perf_counter() - t0}

    nf_max = base * (2 ** levels[-1])
    n_mc = max(500, steps_total // nf_max)
    t0, rng_m = time.perf_counter(), np.random.default_rng(SEED)
    sdt = math.sqrt(T / nf_max)
    dw1, dw2 = rng_m.standard_normal((n_mc, nf_max)) * sdt, rng_m.standard_normal((n_mc, nf_max)) * sdt
    x1, x2 = np.full(n_mc, x1_0), np.full(n_mc, x2_0)
    for j in range(nf_max):
        x2 += x1 * dw2[:, j]; x1 += dw1[:, j]
    pm = np.maximum(x2 - K, 0.0)
    mc_est, mc_se = float(np.mean(pm)), float(np.std(pm, ddof=1) / math.sqrt(n_mc))
    mc_res = {"estimate": mc_est, "se": mc_se, "abs_error": abs(mc_est - ref_val), "rmse": math.hypot(mc_est - ref_val, mc_se), "elapsed_s": time.perf_counter() - t0}

    v6_res: Dict[str, Any] = {"available": False}
    if v6 and hasattr(v6, "simulate_clark_cameron_call_level"):
        try:
            t0, rng6 = time.perf_counter(), np.random.default_rng(SEED)
            diffs6 = [_as_1d(_call_kw(v6.simulate_clark_cameron_call_level, level=l, n_paths=n, rng=rng6, params=p6)) for l, n in zip(levels, n_paths)]
            est6 = float(sum(np.mean(d) for d in diffs6))
            se6 = math.sqrt(sum(float(np.var(d, ddof=1)) / d.size for d in diffs6))
            if hasattr(v6, "sample_split_shrinkage_richardson"):
                raw_r = v6.sample_split_shrinkage_richardson(diffs6)
                r_est, r_se = _est_se(raw_r)
                est6, se6 = r_est, (r_se if (r_se and r_se > 0) else se6)
            v6_res = {"available": True, "estimate": est6, "se": se6, "abs_error": abs(est6 - ref_val), "rmse": math.hypot(est6 - ref_val, se6), "elapsed_s": time.perf_counter() - t0}
        except Exception as exc:
            v6_res = {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    v5_res: Dict[str, Any] = {"available": False}
    if v5 and hasattr(v5, "SDEProblem") and hasattr(v5, "TailGuardedAntitheticRGV51"):
        try:
            t0, rng5 = time.perf_counter(), np.random.default_rng(SEED)
            def _x(a: Any, b: Any = None) -> np.ndarray:
                return np.asarray(b if (b is not None and np.isscalar(a)) else a, dtype=float)
            def drift(*a: Any) -> np.ndarray: return np.zeros_like(_x(*a[:2]))
            def diff(*a: Any) -> np.ndarray:
                x = _x(*a[:2])
                out = np.zeros(x.shape[:-1] + (2, 2))
                out[..., 0, 0] = 1.0; out[..., 1, 1] = x[..., 0]
                return out
            cmap = {"name": "cc", "dim": 2, "d": 2, "drift": drift, "mu": drift, "diffusion": diff, "sigma": diff, "x0": np.array([x1_0, x2_0]), "T": T}
            sde = v5.SDEProblem(**{k: cmap[k] for k in inspect.signature(v5.SDEProblem).parameters if k in cmap})
            out5 = _call_kw(_call_kw(v5.TailGuardedAntitheticRGV51, base_steps=base).estimate, sde=sde, payoff=lambda x: np.maximum(np.asarray(x)[..., 1] - K, 0.0), n_samples=4000, rng=rng5, n_pilot=400)
            e5, s5 = _est_se(out5)
            v5_res = {"available": True, "estimate": e5, "se": s5, "abs_error": abs(e5 - ref_val), "rmse": math.hypot(e5 - ref_val, s5 or 0.0), "elapsed_s": time.perf_counter() - t0}
        except Exception as exc:
            v5_res = {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    if v6_res.get("available"):
        checks.append({"name": "cc_v6_vs_antithetic_mlmc", "category": "clark_cameron", "threshold": "v6.1 RMSE <= 标准未外推 Antithetic MLMC", "actual": {"v6": v6_res["rmse"], "mlmc": anti_res["rmse"]}, "passed": v6_res["rmse"] <= anti_res["rmse"], "detail": f"v6={v6_res['rmse']:.5f} vs MLMC={anti_res['rmse']:.5f}"})
        checks.append({"name": "cc_v6_vs_fine_mc", "category": "clark_cameron", "threshold": "v6.1 RMSE < 等预算细网格 Euler MC", "actual": {"v6": v6_res["rmse"], "mc": mc_res["rmse"]}, "passed": v6_res["rmse"] < mc_res["rmse"], "detail": f"v6={v6_res['rmse']:.5f} vs MC={mc_res['rmse']:.5f}"})
        p_v5 = bool(v5_res.get("available") and v6_res["rmse"] <= v5_res["rmse"])
        checks.append({"name": "cc_v6_vs_v5", "category": "clark_cameron", "threshold": "v6.1 RMSE <= 旧版 v5.1", "actual": {"v6": v6_res["rmse"], "v5": v5_res.get("rmse"), "v5_err": v5_res.get("error")}, "passed": p_v5, "detail": f"v6={v6_res['rmse']:.5f} vs v5={v5_res.get('rmse')}"})
    else:
        checks.append({"name": "cc_v6_run", "category": "clark_cameron", "threshold": "v6.1 成功运行", "actual": v6_res, "passed": False, "detail": str(v6_res.get("error"))})

    return {"reference": {"value": ref_val, "se": ref_se}, "v6_1": v6_res, "v5_1": v5_res, "antithetic_mlmc": anti_res, "fine_euler_mc": mc_res}, checks


def _run_cev_digital(v6: Any) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    checks: List[Dict[str, Any]] = []
    levels, n_paths = [0, 1, 2, 3, 4], [6000, 3000, 1500, 800, 400]
    p = v6.CEVParams() if (v6 and hasattr(v6, "CEVParams")) else None
    S0, K = float(_attr(p, ("S0", "s0"), 100.0)), float(_attr(p, ("K", "strike"), 100.0))
    r, sig = float(_attr(p, ("r", "rate"), 0.05)), float(_attr(p, ("sigma", "vol"), 0.25))
    beta, T = float(_attr(p, ("beta", "gamma"), 0.75)), float(_attr(p, ("T", "maturity"), 1.0))
    base = int(_attr(p, ("base_steps", "n0"), 4))
    work = sum(n * (base * (2 ** l) if l == 0 else int(1.5 * base * (2 ** l))) for l, n in zip(levels, n_paths))

    def _run_mode(smooth: bool) -> Dict[str, Any]:
        if not (v6 and hasattr(v6, "simulate_cev_level")):
            return {"available": False, "error": "missing simulate_cev_level"}
        try:
            t0, rng = time.perf_counter(), np.random.default_rng(SEED)
            ds = [_as_1d(_call_kw(v6.simulate_cev_level, level=l, n_paths=n, rng=rng, params=p, payoff_mode="digital", use_smoothing=smooth)) for l, n in zip(levels, n_paths)]
            return {"available": True, "estimate": float(sum(np.mean(d) for d in ds)), "se": math.sqrt(sum(float(np.var(d, ddof=1)) / d.size for d in ds)), "elapsed_s": time.perf_counter() - t0}
        except Exception as exc:
            return {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    sm, un = _run_mode(True), _run_mode(False)
    nf = base * (2 ** levels[-1])
    nmc = max(500, work // nf)
    t0, rng_m = time.perf_counter(), np.random.default_rng(SEED)
    s, dt, sdt = np.full(nmc, S0), T / nf, math.sqrt(T / nf)
    for _ in range(nf):
        sp = np.maximum(s, 0.0)
        s = s + r * sp * dt + sig * np.power(sp, beta) * rng_m.standard_normal(nmc) * sdt
    pay = math.exp(-r * T) * (s > K).astype(float)
    mc = {"estimate": float(np.mean(pay)), "se": float(np.std(pay, ddof=1) / math.sqrt(nmc)), "elapsed_s": time.perf_counter() - t0}

    if sm.get("available") and un.get("available"):
        checks.append({"name": "cev_v6_smooth_vs_unsmoothed", "category": "cev_digital", "threshold": "条件平滑 SE < 未平滑消融 SE", "actual": {"smooth_se": sm["se"], "unsmoothed_se": un["se"]}, "passed": sm["se"] < un["se"], "detail": f"smooth={sm['se']:.5f} vs unsmoothed={un['se']:.5f}"})
    if sm.get("available"):
        checks.append({"name": "cev_v6_vs_fine_mc_se", "category": "cev_digital", "threshold": "v6.1 平滑 MLMC SE < 等预算细网格 MC SE", "actual": {"v6_se": sm["se"], "mc_se": mc["se"]}, "passed": sm["se"] < mc["se"], "detail": f"v6={sm['se']:.5f} vs MC={mc['se']:.5f}"})
        z = abs(sm["estimate"] - mc["estimate"]) / max(math.hypot(sm["se"], mc["se"]), 1e-12)
        checks.append({"name": "cev_v6_unbiased_vs_mc", "category": "cev_digital", "threshold": "与细网格 MC 一致性 |z| <= 3.0", "actual": {"z": z, "v6": sm["estimate"], "mc": mc["estimate"]}, "passed": z <= 3.0, "detail": f"|z|={z:.3f}"})
    else:
        checks.append({"name": "cev_v6_run", "category": "cev_digital", "threshold": "v6.1 CEV 运行成功", "actual": sm, "passed": False, "detail": str(sm.get("error"))})
    return {"v6_1_smoothed": sm, "v6_1_unsmoothed": un, "fine_euler_mc": mc}, checks


def _run_pava(v6: Any, v5: Any, n: int = 20000) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    checks: List[Dict[str, Any]] = []
    rng = np.random.default_rng(SEED)
    x = np.linspace(0.0, 1.0, n)
    y = np.sin(0.5 * math.pi * x) + 0.3 * x * x + 0.5 * (x > 0.6) + rng.normal(0.0, 0.5, n)
    w = rng.uniform(0.5, 2.0, n)

    def _bench(fn: Callable[[], Any]) -> Dict[str, Any]:
        try:
            ts, arr = [], None
            for _ in range(3):
                t0 = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t0); arr = _as_1d(out)
            assert arr is not None
            return {"available": True, "elapsed_s": float(np.median(ts)), "mono_viol": float(max(0.0, float(np.max(arr[:-1] - arr[1:])))), "_arr": arr}
        except Exception as exc:
            return {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    sp = _bench(lambda: optimize.isotonic_regression(y, weights=w, increasing=True))
    r6 = _bench(lambda: _call_kw(v6.exact_pava, y=y.copy(), weights=w.copy(), x=x.copy(), increasing=True)) if (v6 and hasattr(v6, "exact_pava")) else {"available": False, "error": "missing exact_pava"}
    r5 = _bench(lambda: _call_kw(v5.pava_isotonic, y=y.copy(), weights=w.copy())) if (v5 and hasattr(v5, "pava_isotonic")) else {"available": False, "error": "missing pava_isotonic"}

    if sp.get("available") and r6.get("available"):
        l2 = math.sqrt(float(np.sum(w * (r6["_arr"] - sp["_arr"]) ** 2) / np.sum(w)))
        r6["l2_diff_vs_scipy"] = l2
        checks.append({"name": "pava_v6_accuracy_vs_scipy", "category": "pava_20k", "threshold": "加权 L2 误差 <= 1e-10 且单调性违背 <= 1e-12", "actual": {"l2": l2, "mono_viol": r6["mono_viol"]}, "passed": l2 <= 1e-10 and r6["mono_viol"] <= 1e-12, "detail": f"L2={l2:.2e}"})
        checks.append({"name": "pava_v6_speed_vs_scipy", "category": "pava_20k", "threshold": "v6.1 耗时 <= scipy.optimize.isotonic_regression", "actual": {"v6_s": r6["elapsed_s"], "scipy_s": sp["elapsed_s"]}, "passed": r6["elapsed_s"] <= sp["elapsed_s"], "detail": f"v6={r6['elapsed_s']*1e3:.2f}ms vs scipy={sp['elapsed_s']*1e3:.2f}ms"})
    if r6.get("available") and r5.get("available"):
        checks.append({"name": "pava_v6_speed_vs_v5", "category": "pava_20k", "threshold": "v6.1 耗时 <= 旧版 v5.1", "actual": {"v6_s": r6["elapsed_s"], "v5_s": r5["elapsed_s"]}, "passed": r6["elapsed_s"] <= r5["elapsed_s"], "detail": f"v6={r6['elapsed_s']*1e3:.2f}ms vs v5={r5['elapsed_s']*1e3:.2f}ms"})
    for d in (sp, r6, r5):
        d.pop("_arr", None)
    return {"n_points": n, "v6_1": r6, "v5_1": r5, "scipy_isotonic": sp}, checks



def _bench_2048_walltime(repo_root: Path, n_paths: int = 64) -> Dict[str, Any]:
    """Wall-clock timing comparison at N=2048, dates=[512,1024,1536,2048] (Revolve)."""
    N, L, H = 2048, 1.0, 2.0
    dates = [512, 1024, 1536, 2048]
    obs_fracs = [d / N for d in dates]
    rebuilt_dir = repo_root / "outputs" / "SparseReplication"
    if str(rebuilt_dir) not in sys.path:
        sys.path.insert(0, str(rebuilt_dir))

    def revolve(x: Sequence[float]) -> Tuple[float, float, float]:
        r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2]
        inv = 1.0 / (1.0 + r2)
        return (-x[1] * inv, x[0] * inv, math.sin(x[2]) * inv)

    methods: Dict[str, Any] = {}

    def _run_repo_sampler(key: str, mod_name: str, fname: str) -> None:
        p = rebuilt_dir / fname
        if not p.is_file():
            methods[key] = {"available": False, "error": f"missing {fname}"}
            return
        try:
            mod, err = _load(mod_name, p)
            if mod is None:
                raise RuntimeError(err or "load failed")
            ts0 = time.perf_counter()
            s = mod.setup(revolve, L, H, N, dates)
            setup_s = time.perf_counter() - ts0
            _ = s.draw(SEED + 9999)  # warmup
            t0 = time.perf_counter()
            calls = 0
            for i in range(n_paths):
                _ = s.draw(SEED + 2000 + i)
                calls += int(s.last.get("calls", 0))
            dt = time.perf_counter() - t0
            methods[key] = {
                "available": True,
                "setup_s": setup_s,
                "total_s": dt,
                "per_path_ms": dt / n_paths * 1e3,
                "avg_drift_calls_per_path": float(calls / n_paths),
            }
        except Exception as exc:
            methods[key] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    _run_repo_sampler("original_sampler", "orig_sparse_original", "original.py")
    _run_repo_sampler("rebuilt_sampler", "orig_sparse_rebuilt_2048", "rebuilt.py")
    _run_repo_sampler("c_reflection_leap", "orig_sparse_leap", "leap.py")

    # Step-by-step Euler (scalar per-path calling same revolve)
    h, sh = 1.0 / N, math.sqrt(1.0 / N)
    obs_map = {d: idx for idx, d in enumerate(dates)}
    t0 = time.perf_counter()
    out_sc = np.empty((n_paths, len(dates), 3))
    for i in range(n_paths):
        rng = np.random.default_rng(SEED + 2000 + i)
        z = rng.standard_normal((N, 3))
        x0 = x1 = x2 = 0.0
        for step in range(1, N + 1):
            b0, b1, b2 = revolve((x0, x1, x2))
            x0 += h * b0 + sh * z[step - 1, 0]
            x1 += h * b1 + sh * z[step - 1, 1]
            x2 += h * b2 + sh * z[step - 1, 2]
            if step in obs_map:
                idx = obs_map[step]
                out_sc[i, idx, 0], out_sc[i, idx, 1], out_sc[i, idx, 2] = x0, x1, x2
    dt_sc = time.perf_counter() - t0
    methods["step_euler_scalar"] = {
        "available": True,
        "setup_s": 0.0,
        "total_s": dt_sc,
        "per_path_ms": dt_sc / n_paths * 1e3,
        "avg_drift_calls_per_path": float(N),
    }

    # Step-by-step Euler (vectorized batch across n_paths)
    t1 = time.perf_counter()
    rng_v = np.random.default_rng(SEED + 2000)
    X = np.zeros((n_paths, 3))
    out_v = np.empty((n_paths, len(dates), 3))
    for step in range(1, N + 1):
        r2 = np.sum(X * X, axis=1, keepdims=True)
        b_vec = np.column_stack((-X[:, 1], X[:, 0], np.sin(X[:, 2]))) / (1.0 + r2)
        X = X + h * b_vec + sh * rng_v.standard_normal((n_paths, 3))
        if step in obs_map:
            out_v[:, obs_map[step], :] = X
    dt_v = time.perf_counter() - t1
    methods["step_euler_vectorized"] = {
        "available": True,
        "setup_s": 0.0,
        "total_s": dt_v,
        "per_path_ms": dt_v / n_paths * 1e3,
        "avg_drift_calls_per_path": float(N),
    }

    return {
        "n_steps": N,
        "dates": dates,
        "obs_times": obs_fracs,
        "n_paths": n_paths,
        "drift_field": "Revolve (L=1.0, H=2.0)",
        "methods": methods,
    }


def run_audit() -> Dict[str, Any]:
    t0 = time.perf_counter()
    here = Path(__file__).resolve().parent
    root = here.parent
    v6, v6_err = _load("sparse_euler_v6", here / "improved_algo.py")
    v5, v5_err = _load("sparse_euler_v5", root / "v5_experiments" / "improved_algo.py")
    checks: List[Dict[str, Any]] = []
    comparisons: Dict[str, Any] = {}

    align, orig_micro, chks_align = _check_original_problem(root, v6, v5)
    if v6_err: align["v6_load_error"] = v6_err
    if v5_err: align["v5_load_error"] = v5_err
    checks.extend(chks_align)
    comparisons["original_3d_sparse_euler_micro"] = orig_micro
    comparisons["original_2048_walltime_comparison"] = _bench_2048_walltime(root, n_paths=64)

    for key, fn in (("clark_cameron_call", lambda: _run_clark_cameron(v6, v5)), ("cev_digital", lambda: _run_cev_digital(v6)), ("pava_isotonic_20k", lambda: _run_pava(v6, v5))):
        try:
            res, chks = fn()
            comparisons[key] = res
            checks.extend(chks)
        except Exception as exc:
            comparisons[key] = {"error": f"{type(exc).__name__}: {exc}"}
            checks.append({"name": f"{key}_exception", "category": key, "threshold": "无异常完成", "actual": str(exc), "passed": False, "detail": str(exc)})

    failures = [c["name"] for c in checks if not c["passed"]]
    return _safe({
        "repo": "sparse-euler-sampling",
        "original_problem_alignment": align,
        "comparisons": comparisons,
        "checks": checks,
        "summary": {"passed_count": len(checks) - len(failures), "total_count": len(checks), "failures": failures},
        "elapsed_s": time.perf_counter() - t0,
    })


if __name__ == "__main__":
    print(json.dumps(run_audit(), ensure_ascii=False, indent=2))
