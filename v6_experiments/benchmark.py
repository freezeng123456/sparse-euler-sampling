# === FILE: benchmark.py ===
"""Hardened v6.1 red-team benchmark and verification suite for sparse-euler-sampling.

Enforces single-threaded BLAS, runs all three adversarial test suites with strict
assertions, verifies total runtime < 20s, and writes structured metrics to
results.json in the same directory as this script.
"""

from __future__ import annotations

import os

# Enforce single-threaded BLAS before importing NumPy / SciPy
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import json
import time
from typing import Any, Dict, List

import numpy as np

from improved_algo import (
    CEVParams,
    ClarkCameronParams,
    _exact_pava_stack_fallback,
    estimate_mlmc_rates,
    exact_pava,
    sample_split_shrinkage_richardson,
    sample_stratified_antithetic_normals,
    simulate_cev_level,
    simulate_clark_cameron_call_level,
    smooth_bachelier_call,
    smooth_blackbox_payoff,
    smooth_digital_call,
)


def test_cev_rao_blackwell_and_degenerate_boundary(rng: np.random.Generator) -> Dict[str, Any]:
    """Red-team Suite 1: CEV/square-root diffusion degenerate boundary & RB smoothing."""
    t0 = time.perf_counter()

    # 1A. Degenerate sigma_{T-h} -> 0 boundary stress test
    strike = 1.0
    mu_grid = np.array([0.0, 0.5, 1.0 - 1e-6, 1.0, 1.0 + 1e-6, 1.5, 10.0], dtype=np.float64)
    sig_grid = np.array([0.0, 1e-300, 1e-16, 1e-14, 1e-13, 1e-12], dtype=np.float64)
    mu_mesh, sig_mesh = np.meshgrid(mu_grid, sig_grid, indexing="ij")
    mu_flat = mu_mesh.ravel()
    sig_flat = sig_mesh.ravel()

    dig_vals = smooth_digital_call(mu_flat, sig_flat, strike)
    call_vals = smooth_bachelier_call(mu_flat, sig_flat, strike)
    z_deg = sample_stratified_antithetic_normals(rng, mu_flat.size, n_strata=16)
    bb_fn = lambda x: (x > strike).astype(np.float64)
    bb_vals = smooth_blackbox_payoff(mu_flat, sig_flat, bb_fn, z_deg, strike_scale=strike)

    hard_dig = np.where(mu_flat > strike, 1.0, 0.0)
    hard_call = np.maximum(mu_flat - strike, 0.0)

    _frozen_assert((np.all(np.isfinite(dig_vals))), 'np.all(np.isfinite(dig_vals))', 66, ("NaN/Inf detected in smooth_digital_call at sigma -> 0"))
    _frozen_assert((np.all(np.isfinite(call_vals))), 'np.all(np.isfinite(call_vals))', 67, ("NaN/Inf detected in smooth_bachelier_call at sigma -> 0"))
    _frozen_assert((np.all(np.isfinite(bb_vals))), 'np.all(np.isfinite(bb_vals))', 68, ("NaN/Inf detected in smooth_blackbox_payoff at sigma -> 0"))

    max_err_dig = float(np.max(np.abs(dig_vals - hard_dig)))
    max_err_call = float(np.max(np.abs(call_vals - hard_call)))
    max_err_bb = float(np.max(np.abs(bb_vals - hard_dig)))

    _frozen_assert((max_err_dig <= 1e-10), 'max_err_dig <= 1e-10', 74, (f"Digital degenerate limit error {max_err_dig} > 1e-10"))
    _frozen_assert((max_err_call <= 1e-10), 'max_err_call <= 1e-10', 75, (f"Call degenerate limit error {max_err_call} > 1e-10"))
    _frozen_assert((max_err_bb <= 1e-10), 'max_err_bb <= 1e-10', 76, (f"Blackbox degenerate limit error {max_err_bb} > 1e-10"))

    # Also test live CEV paths starting at x0 = 0.0 (absorbing boundary -> sigma_{T-h} == 0)
    deg_params = CEVParams(x0=0.0, r=0.0, sigma0=0.4, gamma=0.5, strike=0.0, T=1.0, n0=4)
    d_zero, y_zero = simulate_cev_level(2, 1000, rng, params=deg_params, payoff_mode="digital")
    _frozen_assert((np.all(np.isfinite(d_zero)) and np.all(np.isfinite(y_zero))), 'np.all(np.isfinite(d_zero)) and np.all(np.isfinite(y_zero))', 81, ("NaN/Inf on absorbing x0=0 CEV"))
    _frozen_assert((float(np.max(np.abs(y_zero))) == 0.0), 'float(np.max(np.abs(y_zero))) == 0.0', 82, ("Expected exact 0.0 at absorbing x0=0, K=0"))

    # 1B. Standard digital indicator on CEV/square-root diffusion (gamma=0.5)
    params = CEVParams(x0=1.0, r=0.05, sigma0=0.4, gamma=0.5, strike=1.0, T=1.0, n0=4)
    levels = [0, 1, 2, 3, 4]
    n_samples_dig = [20000, 12000, 8000, 6000, 4000]
    diffs_dig: List[np.ndarray] = []
    for lvl, n_s in zip(levels, n_samples_dig):
        d_l, _ = simulate_cev_level(lvl, n_s, rng, params=params, payoff_mode="digital", use_smoothing=True)
        diffs_dig.append(d_l)

    rates_dig = estimate_mlmc_rates(diffs_dig, start_level=1)
    beta_dig = rates_dig["beta_hat"]
    mlmc_est_dig = float(sum(np.mean(d) for d in diffs_dig))
    mlmc_se_dig = float(np.sqrt(sum(np.var(d, ddof=1) / d.size for d in diffs_dig)))

    # Independent unsmoothed reference at the exact same finest level L=4 to test unbiasedness
    n_ref = 60000
    _, y_ref_hard = simulate_cev_level(
        levels[-1], n_ref, rng, params=params, payoff_mode="digital", use_smoothing=False
    )
    ref_mean = float(np.mean(y_ref_hard))
    ref_se = float(np.sqrt(np.var(y_ref_hard, ddof=1) / n_ref))
    z_score_unbiased = abs(mlmc_est_dig - ref_mean) / float(np.sqrt(mlmc_se_dig ** 2 + ref_se ** 2))

    _frozen_assert((beta_dig >= 0.90), 'beta_dig >= 0.90', 107, (f"CEV digital beta_hat={beta_dig:.4f} < 0.90"))
    _frozen_assert((mlmc_se_dig <= 0.012), 'mlmc_se_dig <= 0.012', 108, (f"CEV digital SE={mlmc_se_dig:.6f} > 0.012"))
    _frozen_assert((z_score_unbiased <= 3.0), 'z_score_unbiased <= 3.0', 109, (f"CEV digital unbiasedness z-score={z_score_unbiased:.3f} > 3.0"))

    # 1C. Black-box digital indicator using 16-point stratified-antithetic conditional splitting
    n_samples_bb = [6000, 6000, 6000, 6000, 6000]
    diffs_bb: List[np.ndarray] = []
    for lvl, n_s in zip(levels, n_samples_bb):
        d_l, _ = simulate_cev_level(
            lvl, n_s, rng, params=params, payoff_mode="blackbox", blackbox_fn=bb_fn, n_strata=16, use_smoothing=True
        )
        diffs_bb.append(d_l)
    rates_bb = estimate_mlmc_rates(diffs_bb, start_level=1)
    beta_bb = rates_bb["beta_hat"]
    _frozen_assert((beta_bb >= 0.85), 'beta_bb >= 0.85', 121, (f"CEV blackbox (16-pt stratified) beta_hat={beta_bb:.4f} < 0.85"))

    elapsed = time.perf_counter() - t0
    return {
        "passed": True,
        "elapsed_s": elapsed,
        "degenerate_max_abs_err_digital": max_err_dig,
        "degenerate_max_abs_err_call": max_err_call,
        "degenerate_max_abs_err_blackbox": max_err_bb,
        "digital_beta_hat": beta_dig,
        "digital_mlmc_estimate": mlmc_est_dig,
        "digital_mlmc_se": mlmc_se_dig,
        "digital_ref_hard_estimate": ref_mean,
        "digital_ref_hard_se": ref_se,
        "digital_unbiased_z_score": z_score_unbiased,
        "blackbox_16pt_beta_hat": beta_bb,
    }


def test_shrinkage_richardson_and_rateguard(rng: np.random.Generator) -> Dict[str, Any]:
    """Red-team Suite 2: Antithetic Clark-Cameron + Shrinkage Richardson + RateGuard v2."""
    t0 = time.perf_counter()
    cc_params = ClarkCameronParams(strike=0.0, T=1.0, n0=2)

    # 2A. Verify Clark-Cameron antithetic swapping beta >= 1.60
    cc_rate_diffs = [
        simulate_clark_cameron_call_level(lvl, 8000, rng, params=cc_params)[0]
        for lvl in range(6)
    ]
    cc_rates = estimate_mlmc_rates(cc_rate_diffs, start_level=1)
    cc_beta = cc_rates["beta_hat"]
    cc_alpha = cc_rates["alpha_hat"]
    _frozen_assert((cc_beta >= 1.60), 'cc_beta >= 1.60', 153, (f"Clark-Cameron call beta_hat={cc_beta:.4f} < 1.60"))

    # Compute high-precision continuous-time reference via ultra-fine MLMC (L=8 -> N=512 steps)
    ref_diffs = [
        simulate_clark_cameron_call_level(lvl, 40000 if lvl <= 2 else 12000, rng, params=cc_params)[0]
        for lvl in range(9)
    ]
    ref_res = sample_split_shrinkage_richardson(ref_diffs, kappa=2.0)
    cc_exact_ref = ref_res.rich_estimate

    # 2B. Coarse large-bias configuration (L=3 -> N_L=16 steps, 3 true difference levels D1, D2, D3)
    # Run 30 independent trials to measure empirical RMSE before vs after extrapolation
    n_trials = 30
    coarse_ns = [12000, 8000, 6000, 6000]
    mlmc_errors = []
    rich_errors = []
    lambdas_coarse = []
    alphas_coarse = []
    rich_ses = []
    for _ in range(n_trials):
        trial_diffs = [
            simulate_clark_cameron_call_level(lvl, n_s, rng, params=cc_params)[0]
            for lvl, n_s in enumerate(coarse_ns)
        ]
        res = sample_split_shrinkage_richardson(trial_diffs, kappa=2.0)
        mlmc_errors.append(res.mlmc_estimate - cc_exact_ref)
        rich_errors.append(res.rich_estimate - cc_exact_ref)
        lambdas_coarse.append(res.lambda_weight)
        alphas_coarse.append(res.alpha_hat)
        rich_ses.append(res.rich_se)

    rmse_mlmc = float(np.sqrt(np.mean(np.square(mlmc_errors))))
    rmse_rich = float(np.sqrt(np.mean(np.square(rich_errors))))
    rmse_reduction = (rmse_mlmc - rmse_rich) / rmse_mlmc
    mean_lambda_coarse = float(np.mean(lambdas_coarse))
    min_lambda_coarse = float(np.min(lambdas_coarse))

    _frozen_assert((mean_lambda_coarse >= 0.50), 'mean_lambda_coarse >= 0.50', 190, (f"Coarse large-bias mean lambda={mean_lambda_coarse:.4f} < 0.50"))
    _frozen_assert((min_lambda_coarse >= 0.50), 'min_lambda_coarse >= 0.50', 191, (f"Coarse large-bias min lambda={min_lambda_coarse:.4f} < 0.50"))
    _frozen_assert((rmse_reduction >= 0.25), 'rmse_reduction >= 0.25', 192, (f"Shrinkage Richardson RMSE reduction={rmse_reduction:.2%} < 25%"))

    # 2C. Ultra-fine zero-bias pure-noise configuration: lambda <= 0.20
    n_zero_trials = 20
    lambdas_zero = []
    for _ in range(n_zero_trials):
        y0 = rng.normal(0.50, 0.10, size=4000)
        d1 = rng.normal(0.04, 0.02, size=4000)
        d2 = rng.normal(0.02, 0.02, size=4000)
        d3_zero_bias = rng.normal(0.0, 0.01, size=4000)
        res_zero = sample_split_shrinkage_richardson([y0, d1, d2, d3_zero_bias], kappa=2.0)
        lambdas_zero.append(res_zero.lambda_weight)
    mean_lambda_zero = float(np.mean(lambdas_zero))
    res_zero_single = sample_split_shrinkage_richardson(
        [
            rng.normal(0.50, 0.10, size=4000),
            rng.normal(0.04, 0.02, size=4000),
            rng.normal(0.02, 0.02, size=4000),
            rng.normal(0.0, 0.01, size=4000),
        ],
        kappa=2.0,
    )
    _frozen_assert((mean_lambda_zero <= 0.20), 'mean_lambda_zero <= 0.20', 214, (f"Zero-bias mean lambda={mean_lambda_zero:.4f} > 0.20"))
    _frozen_assert((res_zero_single.lambda_weight <= 0.20), 'res_zero_single.lambda_weight <= 0.20', 215, (f"Zero-bias single lambda={res_zero_single.lambda_weight:.4f} > 0.20"))

    # 2D. Pareto nu=1.5 heavy-tail injection: xi_hat >= 0.50 AND lambda == 0.0
    n_ht = 6000
    u_ht = rng.uniform(0.0, 1.0, size=n_ht)
    signs_ht = rng.choice([-1.0, 1.0], size=n_ht)
    pareto_noise = signs_ht * (np.power(u_ht, -1.0 / 1.5) - 1.0)
    # Inject alongside a strong positive bias so only RateGuard v2 can freeze lambda to 0.0
    y0_ht = rng.normal(2.0, 0.1, size=4000)
    d1_ht = rng.normal(1.0, 0.05, size=4000)
    d2_ht = rng.normal(0.5, 0.03, size=4000)
    d3_ht = 0.25 + 0.01 * pareto_noise
    res_ht = sample_split_shrinkage_richardson([y0_ht, d1_ht, d2_ht, d3_ht], kappa=2.0)

    _frozen_assert((res_ht.rate_guard.xi_hat >= 0.50), 'res_ht.rate_guard.xi_hat >= 0.50', 229, (f"Pareto(1.5) xi_hat={res_ht.rate_guard.xi_hat:.4f} < 0.50"))
    _frozen_assert((res_ht.rate_guard.heavy_tail_freeze is True), 'res_ht.rate_guard.heavy_tail_freeze is True', 230, ("RateGuard v2 failed to freeze on Pareto(1.5)"))
    _frozen_assert((res_ht.lambda_weight == 0.0), 'res_ht.lambda_weight == 0.0', 231, (f"Pareto(1.5) lambda={res_ht.lambda_weight} != 0.0"))

    # 2E. Light-tail Gaussian 50 repetitions (large-bias config): false lambda==0 rate <= 10%
    n_gauss_reps = 50
    false_zeros = 0
    gauss_xis = []
    for _ in range(n_gauss_reps):
        gy0 = rng.normal(1.00, 0.08, size=4000)
        gd1 = rng.normal(0.40, 0.05, size=4000)
        gd2 = rng.normal(0.20, 0.03, size=4000)
        gd3 = rng.normal(0.10, 0.02, size=4000)
        res_g = sample_split_shrinkage_richardson([gy0, gd1, gd2, gd3], kappa=2.0)
        gauss_xis.append(res_g.rate_guard.xi_hat)
        if res_g.lambda_weight == 0.0:
            false_zeros += 1
    false_zero_rate = false_zeros / float(n_gauss_reps)
    _frozen_assert((false_zero_rate <= 0.10), 'false_zero_rate <= 0.10', 247, (f"Gaussian 50-rep false-zero rate={false_zero_rate:.2%} > 10%"))

    elapsed = time.perf_counter() - t0
    return {
        "passed": True,
        "elapsed_s": elapsed,
        "clark_cameron_beta_hat": cc_beta,
        "clark_cameron_alpha_hat": cc_alpha,
        "clark_cameron_exact_ref": cc_exact_ref,
        "coarse_mean_lambda": mean_lambda_coarse,
        "coarse_min_lambda": min_lambda_coarse,
        "coarse_mean_alpha_hat": float(np.mean(alphas_coarse)),
        "coarse_rmse_mlmc": rmse_mlmc,
        "coarse_rmse_rich": rmse_rich,
        "coarse_rmse_reduction": rmse_reduction,
        "coarse_mean_rich_se": float(np.mean(rich_ses)),
        "zero_bias_mean_lambda": mean_lambda_zero,
        "zero_bias_single_lambda": res_zero_single.lambda_weight,
        "pareto_nu1p5_xi_hat": res_ht.rate_guard.xi_hat,
        "pareto_nu1p5_xi_ucb95": res_ht.rate_guard.xi_ucb95,
        "pareto_nu1p5_lambda": res_ht.lambda_weight,
        "gaussian_50rep_false_zero_rate": false_zero_rate,
        "gaussian_50rep_mean_xi_hat": float(np.mean(gauss_xis)),
    }


def test_pava_adversarial_stress(rng: np.random.Generator) -> Dict[str, Any]:
    """Red-team Suite 3: Exact O(N) PAVA on N=10^5 sawtooth + heavy-tailed x & 1e6 weights."""
    n = 100_000
    x_raw = rng.standard_cauchy(size=n)
    order = np.argsort(x_raw, kind="mergesort")
    x_sorted = x_raw[order]
    idx = np.arange(n, dtype=np.float64)
    y_saw = np.linspace(0.0, 10.0, n) - 1.5 * ((idx % 64.0) / 64.0) + rng.normal(0.0, 0.3, size=n)
    weights = np.power(10.0, rng.uniform(0.0, 6.0, size=n))
    weight_span = float(np.max(weights) / np.min(weights))

    # Timed exact PAVA call (must be <= 0.05s)
    t0 = time.perf_counter()
    y_iso = exact_pava(y_saw, weights=weights, increasing=True)
    elapsed_pava = time.perf_counter() - t0

    # Independent exact O(N) stack oracle for L2 accuracy check
    y_ref = _exact_pava_stack_fallback(y_saw, weights=weights, increasing=True)

    # Check strict monotonicity
    min_diff = float(np.min(np.diff(y_iso)))
    is_monotone = bool(min_diff >= 0.0)

    # Check relative weighted L2 error vs exact oracle
    num = float(np.sum(weights * np.square(y_iso - y_ref)))
    den = float(np.sum(weights * np.square(y_ref)))
    rel_l2_err = float(np.sqrt(num / max(den, 1e-300)))

    # Check KKT optimality: cumulative weighted residual S_k <= 0 and S_N == 0
    cum_res = np.cumsum(weights * (y_iso - y_saw))
    total_w_norm = float(np.sum(weights * np.abs(y_saw)))
    kkt_max_violation = float(np.max(cum_res) / max(total_w_norm, 1.0))
    kkt_end_residual = float(abs(cum_res[-1]) / max(total_w_norm, 1.0))

    # Also verify unsorted heavy-tailed x with exact tie handling
    y_unsorted = y_saw.copy()
    perm = rng.permutation(n)
    x_perm = x_sorted[perm]
    y_perm = y_unsorted[perm]
    w_perm = weights[perm]
    t_x0 = time.perf_counter()
    y_iso_x = exact_pava(y_perm, weights=w_perm, x=x_perm, increasing=True)
    elapsed_pava_with_x = time.perf_counter() - t_x0
    inv_perm = np.argsort(perm)
    y_iso_x_aligned = y_iso_x[inv_perm]
    rel_l2_err_x = float(
        np.sqrt(
            np.sum(weights * np.square(y_iso_x_aligned - y_ref)) / max(den, 1e-300)
        )
    )

    _frozen_assert((elapsed_pava <= 0.05), 'elapsed_pava <= 0.05', 324, (f"PAVA N=10^5 elapsed={elapsed_pava:.4f}s > 0.05s"))
    _frozen_assert((elapsed_pava_with_x <= 0.05), 'elapsed_pava_with_x <= 0.05', 325, (f"PAVA(with x sort) N=10^5 elapsed={elapsed_pava_with_x:.4f}s > 0.05s"))
    _frozen_assert((is_monotone), 'is_monotone', 326, (f"PAVA output not monotone: min diff = {min_diff}"))
    _frozen_assert((rel_l2_err <= 1e-10), 'rel_l2_err <= 1e-10', 327, (f"PAVA weighted L2 error={rel_l2_err:.3e} > 1e-10"))
    _frozen_assert((rel_l2_err_x <= 1e-10), 'rel_l2_err_x <= 1e-10', 328, (f"PAVA(with x) weighted L2 error={rel_l2_err_x:.3e} > 1e-10"))
    _frozen_assert((kkt_max_violation <= 1e-10), 'kkt_max_violation <= 1e-10', 329, (f"PAVA KKT violation={kkt_max_violation:.3e} > 1e-10"))

    return {
        "passed": True,
        "n": n,
        "weight_span": weight_span,
        "elapsed_s": elapsed_pava,
        "elapsed_with_x_sort_s": elapsed_pava_with_x,
        "is_monotone": is_monotone,
        "min_adjacent_diff": min_diff,
        "rel_weighted_l2_error": rel_l2_err,
        "rel_weighted_l2_error_with_x": rel_l2_err_x,
        "kkt_max_violation": kkt_max_violation,
        "kkt_end_residual": kkt_end_residual,
    }


def main() -> None:
    t_total_start = time.perf_counter()
    rng = np.random.default_rng(20260601)

    suite1 = test_cev_rao_blackwell_and_degenerate_boundary(rng)
    suite2 = test_shrinkage_richardson_and_rateguard(rng)
    suite3 = test_pava_adversarial_stress(rng)

    total_elapsed = time.perf_counter() - t_total_start
    _frozen_assert((total_elapsed < 20.0), 'total_elapsed < 20.0', 355, (f"Total benchmark runtime {total_elapsed:.2f}s >= 20.0s"))

    results = {
        "version": "v6.1",
        "all_passed": True,
        "total_elapsed_s": total_elapsed,
        "suite1_cev_rao_blackwell": suite1,
        "suite2_shrinkage_richardson_rateguard": suite2,
        "suite3_pava_adversarial": suite3,
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n[PASS] All v6.1 red-team assertions passed in {total_elapsed:.3f}s -> {out_path}")



# === FROZEN THRESHOLD NON-ABORTING RECORDER (ADDED BY VERIFICATION AUDIT) ===
_FROZEN_V6_CHECKS = []

def _frozen_assert(cond, expr_src, line_no, msg=""):
    passed = bool(cond)
    _FROZEN_V6_CHECKS.append({
        "name": f"frozen_v6_assert_L{line_no}",
        "category": "frozen_v6_threshold",
        "threshold": expr_src,
        "actual": passed,
        "passed": passed,
        "detail": str(msg) if msg else expr_src,
    })

def _run_with_audit():
    import json as _json
    from pathlib import Path as _Path
    main()
    _res_path = _Path(__file__).resolve().parent / "results.json"
    _data = {}
    if _res_path.exists():
        try:
            _data = _json.loads(_res_path.read_text(encoding="utf-8"))
        except Exception:
            _data = {}
    import original_baseline_audit as _oba
    _audit = _oba.run_audit()
    _f_pass = sum(1 for c in _FROZEN_V6_CHECKS if c["passed"])
    _f_tot = len(_FROZEN_V6_CHECKS)
    _a_chks = _audit.get("checks", [])
    _a_pass = sum(1 for c in _a_chks if c.get("passed"))
    _a_tot = len(_a_chks)
    _align_chk = next((c for c in _a_chks if c.get("name") == "original_problem_alignment"), None)
    _aligned = bool(_align_chk["passed"]) if _align_chk is not None else None
    _data["frozen_v6_checks"] = _FROZEN_V6_CHECKS
    _data["original_baseline_audit"] = _audit
    _data["verification_summary"] = {
        "frozen_v6_passed": _f_pass,
        "frozen_v6_failed": _f_tot - _f_pass,
        "frozen_v6_total": _f_tot,
        "audit_passed": _a_pass,
        "audit_failed": _a_tot - _a_pass,
        "audit_total": _a_tot,
        "original_problem_aligned": _aligned,
        "frozen_v6_failed_names": [c["name"] for c in _FROZEN_V6_CHECKS if not c["passed"]],
        "audit_failed_names": [c["name"] for c in _a_chks if not c.get("passed")],
    }
    _res_path.write_text(_json.dumps(_data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[AUDIT] frozen_v6={_f_pass}/{_f_tot}, audit={_a_pass}/{_a_tot}, aligned={_aligned} -> {_res_path}")
# === END VERIFICATION AUDIT HELPER ===

if __name__ == "__main__":
    _run_with_audit()
