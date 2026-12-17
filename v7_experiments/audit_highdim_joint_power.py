"""Statistical Power & Minimum Detectable Effect (MDE) Audit
for High-Dimensional Joint Distribution Tests (Round 15 Battery).

Measures empirical Type-I error (H0) and statistical power (H1) at alpha=0.05
across R independent Monte Carlo trials using the exact Round 15 test battery:
  - Global isotropic tests: ED, Multi-scale RBF MMD, Sliced Max-KS (P=200), Sliced Max-W1 (P=200)
  - Structured/marginal tests: BonfMeanZ, BonfVarZ, MaxCorrPerm, CorrFrob, Strong4x4
  - Subspace oracle (diagnostic): Sub4D_ED, Sub4D_MMD (restricted to the 4D active block)

Blocks:
  0. Null Calibration (H0): D=30 (M=1200), D=60 (M=1000)
  1. Sparse 1D Mean Shift: delta in {0.10, 0.20, 0.35, 0.50} sigma (D=30) & {0.15, 0.30, 0.50} (D=60)
  2. Sparse Variance Inflation: 1 coord (+15%, +25%) & 4 coords (+15%) at D=30
  3. Sparse 4D Correlation Leak: rho_0=0.40 -> rho_0 - d_rho (d_rho in {0.10, 0.20, 0.40})
     at D=60 (M=1000), plus exact Round-15 PC1 (real J2 B1_euler 60D with shuffled 4D block)
  4. Real GeneralDimSignedSeries L-Violation (PC2): d=30, L_claimed=0.5 vs L_true in {0.8, 1.2, 1.5}
     at M=400 (exact PC2 sample size) and L_true=1.2 at M=1200 (exact J4 sample size)
  5. Pure Nonlinear 4D Parity-Copula (EXACT N(0,1) marginals, EXACT I_D covariance):
     tests whether isotropic ED/MMD/Sliced catch non-Gaussian joint failures in D=30 & D=60
     where ALL moment/correlation tests are theoretically blind.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from audit_general_dim_distribution import (  # noqa: E402
    InstrumentedGeneralDim,
    dense_euler_batch,
)
from audit_highdim_moments_corr import (  # noqa: E402
    make_strongly_coupled_nonsmooth_drift,
)
from audit_highdim_joint_dist import (  # noqa: E402
    corr_matrix_perm_audit,
    ed_and_mmd_perm_tests,
    mardia_multivariate_normality,
    sliced_cramer_wold_perm_test,
    spawn_seeds,
)


def bonf_mean_var_p(X: np.ndarray, Y: np.ndarray) -> Dict[str, float]:
    """Two-sample Bonferroni-corrected max mean-z and max variance-z p-values."""
    n, d = X.shape
    m = len(Y)
    mx, my = X.mean(axis=0), Y.mean(axis=0)
    vx, vy = X.var(axis=0, ddof=1), Y.var(axis=0, ddof=1)
    se_m = np.sqrt(vx / n + vy / m)
    mz = np.max(np.abs(mx - my) / np.maximum(se_m, 1e-12))
    p_mean = min(1.0, d * math.erfc(float(mz) / math.sqrt(2.0)))

    xc = X - mx
    yc = Y - my
    s2_x = np.var(xc * xc, axis=0, ddof=1)
    s2_y = np.var(yc * yc, axis=0, ddof=1)
    se_v = np.sqrt(s2_x / n + s2_y / m)
    vz = np.max(np.abs(vx - vy) / np.maximum(se_v, 1e-12))
    p_var = min(1.0, d * math.erfc(float(vz) / math.sqrt(2.0)))
    return {"bonf_mean_p": p_mean, "bonf_var_p": p_var}


def eval_battery_once(
    X: np.ndarray,
    Y: np.ndarray,
    seed: int,
    n_perm: int = 99,
    n_proj: int = 200,
    run_corr: bool = True,
    run_sub4: bool = False,
    run_mardia: bool = False,
    corr_slice: slice | None = None,
) -> Dict[str, float]:
    """Run the exact Round 15 test battery on one (X, Y) pair and return p-values."""
    pvals: Dict[str, float] = {}
    ed_mmd = ed_and_mmd_perm_tests(X, Y, n_perm=n_perm, seed=seed + 1)
    pvals["ED"] = ed_mmd["ed_perm_p"]
    pvals["MMD"] = ed_mmd["mmd2_perm_p"]

    sl = sliced_cramer_wold_perm_test(X, Y, n_proj=n_proj, n_perm=n_perm, seed=seed + 2)
    pvals["SlKS"] = sl["sliced_max_ks_perm_p"]
    pvals["SlW1"] = sl["sliced_max_w1_perm_p"]

    mv = bonf_mean_var_p(X, Y)
    pvals["BonfMeanZ"] = mv["bonf_mean_p"]
    pvals["BonfVarZ"] = mv["bonf_var_p"]

    if run_corr:
        Xc = X[:, corr_slice] if corr_slice is not None else X
        Yc = Y[:, corr_slice] if corr_slice is not None else Y
        cp = corr_matrix_perm_audit(Xc, Yc, strong_k=4, n_perm=n_perm, seed=seed + 3)
        pvals["MaxCorrPerm"] = float(cp["max_abs_corr_perm_p"])
        pvals["CorrFrob"] = float(cp["corr_frob_perm_p"])
        pvals["Strong4x4"] = float(cp["strong_4x4_2sided_perm_p"])

    if run_sub4:
        sub = ed_and_mmd_perm_tests(X[:, :4], Y[:, :4], n_perm=n_perm, seed=seed + 4)
        pvals["Sub4D_ED"] = sub["ed_perm_p"]
        pvals["Sub4D_MMD"] = sub["mmd2_perm_p"]

    if run_mardia:
        md = mardia_multivariate_normality(X)
        pvals["MardiaSkew"] = float(md["mardia_skew_p"])
        pvals["MardiaKurt"] = float(md["mardia_kurt_p"])

    return pvals


def run_power_cell(
    tag: str,
    sampler: Callable[[np.random.Generator], Tuple[np.ndarray, np.ndarray]],
    R: int,
    master_seed: int,
    alpha: float = 0.05,
    n_perm: int = 99,
    n_proj: int = 200,
    run_corr: bool = True,
    run_sub4: bool = False,
    run_mardia: bool = False,
    corr_slice: slice | None = None,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    rng_master = np.random.default_rng(master_seed)
    all_p: Dict[str, List[float]] = {}
    for _ in range(R):
        trial_seed = int(rng_master.integers(1, 2**31 - 1))
        rng_data = np.random.default_rng(trial_seed)
        X, Y = sampler(rng_data)
        pv = eval_battery_once(
            X, Y,
            seed=trial_seed + 777,
            n_perm=n_perm,
            n_proj=n_proj,
            run_corr=run_corr,
            run_sub4=run_sub4,
            run_mardia=run_mardia,
            corr_slice=corr_slice,
        )
        for k, v in pv.items():
            all_p.setdefault(k, []).append(v)

    power: Dict[str, float] = {}
    median_p: Dict[str, float] = {}
    for k, vals in all_p.items():
        arr = np.asarray(vals, dtype=np.float64)
        power[k] = round(float(np.mean(arr <= alpha)), 3)
        median_p[k] = round(float(np.median(arr)), 4)

    iso_keys = [k for k in ("ED", "MMD", "SlKS", "SlW1") if k in all_p]
    iso_any_raw = np.zeros(R, dtype=bool)
    iso_any_bonf = np.zeros(R, dtype=bool)
    for k in iso_keys:
        arr = np.asarray(all_p[k])
        iso_any_raw |= (arr <= alpha)
        iso_any_bonf |= (arr <= alpha / len(iso_keys))
    power["AnyIso_raw"] = round(float(np.mean(iso_any_raw)), 3)
    power["AnyIso_bonf"] = round(float(np.mean(iso_any_bonf)), 3)

    elapsed = round(time.perf_counter() - t0, 2)
    summary_str = " ".join(f"{k}={v:.2f}" for k, v in power.items() if not k.startswith("Any"))
    print(f"[{tag}] R={R} ({elapsed:.1f}s) | {summary_str} | AnyIso(bonf)={power['AnyIso_bonf']:.2f}", flush=True)
    return {
        "tag": tag,
        "R": R,
        "alpha": alpha,
        "n_perm": n_perm,
        "elapsed_s": elapsed,
        "power": power,
        "median_p": median_p,
    }


def make_block_corr_chol(D: int, rho: float, block_k: int = 4) -> np.ndarray:
    cov = np.eye(D, dtype=np.float64)
    for i in range(block_k):
        for j in range(block_k):
            if i != j:
                cov[i, j] = rho
    return np.linalg.cholesky(cov)


def main() -> None:
    t_start = time.perf_counter()
    R_param = 30
    R_sde = 20
    n_perm_fast = 99
    results: Dict[str, object] = {
        "config": {
            "alpha": 0.05,
            "n_perm": n_perm_fast,
            "n_proj": 200,
            "R_parametric": R_param,
            "R_real_sde": R_sde,
        },
        "blocks": {},
    }

    # --- Block 0: Null Calibration (Type-I Error) ---
    print("=== Block 0: Null Calibration (Type-I Error at alpha=0.05) ===", flush=True)
    b0 = []
    for tag, D, M, mseed in [
        ("Null_D30_M1200", 30, 1200, 1001),
        ("Null_D60_M1000", 60, 1000, 1002),
    ]:
        b0.append(
            run_power_cell(
                tag,
                lambda rng, D=D, M=M: (rng.standard_normal((M, D)), rng.standard_normal((M, D))),
                R=R_param,
                master_seed=mseed,
                n_perm=n_perm_fast,
                run_corr=True,
                run_sub4=False,
                run_mardia=(D == 30),
            )
        )
    results["blocks"]["block0_null"] = b0

    # --- Block 1: Sparse 1D Mean Shift ---
    print("\n=== Block 1: Sparse 1D Mean Shift (1 coord shifted by delta*sigma) ===", flush=True)
    b1 = []
    for D, M, deltas, base_seed in [
        (30, 1200, (0.10, 0.20, 0.35, 0.50), 2000),
        (60, 1000, (0.15, 0.30, 0.50), 2100),
    ]:
        for idx, delta in enumerate(deltas):
            def _samp_mean(rng, D=D, M=M, delta=delta):
                X = rng.standard_normal((M, D))
                Y = rng.standard_normal((M, D))
                X[:, 0] += delta
                return X, Y

            b1.append(
                run_power_cell(
                    f"Mean1D_D{D}_M{M}_d{delta:.2f}",
                    _samp_mean,
                    R=R_param,
                    master_seed=base_seed + idx,
                    n_perm=n_perm_fast,
                    run_corr=False,
                    run_sub4=False,
                )
            )
    results["blocks"]["block1_sparse_mean"] = b1

    # --- Block 2: Sparse Variance Inflation ---
    print("\n=== Block 2: Sparse Variance Inflation (D=30, M=1200) ===", flush=True)
    b2 = []
    for idx, (k_inf, scale) in enumerate([(1, 1.15), (1, 1.25), (4, 1.15)]):
        def _samp_var(rng, k_inf=k_inf, scale=scale):
            X = rng.standard_normal((1200, 30))
            Y = rng.standard_normal((1200, 30))
            X[:, :k_inf] *= scale
            return X, Y

        b2.append(
            run_power_cell(
                f"VarInf_D30_M1200_{k_inf}c_x{scale:.2f}",
                _samp_var,
                R=R_param,
                master_seed=3000 + idx,
                n_perm=n_perm_fast,
                run_corr=False,
                run_sub4=False,
            )
        )
    results["blocks"]["block2_sparse_var"] = b2

    # --- Block 3: Sparse 4D Correlation Attenuation in D=60 (Parametric + Real PC1) ---
    print("\n=== Block 3: Sparse 4D Correlation Leak in D=60 (M=1000) ===", flush=True)
    b3 = []
    chol_base = make_block_corr_chol(60, 0.40, block_k=4)
    for idx, drho in enumerate((0.10, 0.20, 0.40)):
        chol_alt = make_block_corr_chol(60, 0.40 - drho, block_k=4)

        def _samp_corr(rng, c0=chol_base, c1=chol_alt):
            X = rng.standard_normal((1000, 60)) @ c1.T
            Y = rng.standard_normal((1000, 60)) @ c0.T
            return X, Y

        b3.append(
            run_power_cell(
                f"Corr4D_D60_M1000_drho{drho:.2f}",
                _samp_corr,
                R=R_param,
                master_seed=4000 + idx,
                n_perm=n_perm_fast,
                run_corr=True,
                run_sub4=True,
                corr_slice=slice(0, 20),
            )
        )

    _, b_batch_j2 = make_strongly_coupled_nonsmooth_drift(20, 0.8)

    def _samp_real_pc1(rng):
        s1 = int(rng.integers(1, 2**31 - 1))
        s2 = int(rng.integers(1, 2**31 - 1))
        ref = dense_euler_batch(b_batch_j2, d=20, N=2048, obs_steps=(512, 1024, 2048), M=1000, seed=s1)
        cor = dense_euler_batch(b_batch_j2, d=20, N=2048, obs_steps=(512, 1024, 2048), M=1000, seed=s2)
        for c_idx in (1, 2, 3):
            cor[:, :, c_idx] = cor[rng.permutation(1000), :, c_idx]
        return cor.reshape(1000, 60), ref.reshape(1000, 60)

    b3.append(
        run_power_cell(
            "RealPC1_J2_D60_M1000_4D_shuffled",
            _samp_real_pc1,
            R=R_sde,
            master_seed=4500,
            n_perm=n_perm_fast,
            run_corr=True,
            run_sub4=False,
            corr_slice=slice(40, 60),
        )
    )
    results["blocks"]["block3_sparse_corr"] = b3

    # --- Block 4: Real GeneralDimSignedSeries L-Violation (PC2) ---
    print("\n=== Block 4: Real GeneralDimSignedSeries L-Violation (d=30, L_claimed=0.5) ===", flush=True)
    b4 = []
    for idx, (L_true, M_pc2) in enumerate([(0.8, 400), (1.2, 400), (1.5, 400), (1.2, 1200)]):
        c_viol = np.zeros(30, dtype=np.float64)
        c_viol[0] = L_true
        viol_counts: List[int] = []
        mean_biases: List[float] = []

        def _samp_pc2(rng, cv=c_viol, L_t=L_true, M_cur=M_pc2, vc=viol_counts, mb=mean_biases):
            sm = InstrumentedGeneralDim(
                lambda _x, v=cv: v, d=30, L=0.5, N=4096, obs_steps=[4096], horizon=1.0, gamma_target=0.10
            )
            seed_base = int(rng.integers(1, 2**30))
            gens = spawn_seeds(seed_base, M_cur)
            X = np.empty((M_cur, 30), dtype=np.float64)
            for i, g in enumerate(gens):
                X[i] = sm.draw(g)[0]
            vc.append(int(sm.inv_stats["violations_gt_B_tol"]))
            mb.append(float(X[:, 0].mean() - L_t))
            Y = rng.standard_normal((M_cur, 30))
            Y[:, 0] += L_t
            return X, Y

        cell = run_power_cell(
            f"RealPC2_d30_Ltrue{L_true:.1f}_M{M_pc2}",
            _samp_pc2,
            R=R_sde,
            master_seed=5000 + idx,
            n_perm=n_perm_fast,
            run_corr=False,
            run_sub4=True,
        )
        cell["mean_violations_per_trial"] = round(float(np.mean(viol_counts)), 1)
        cell["mean_coord0_bias"] = round(float(np.mean(mean_biases)), 4)
        print(
            f"   -> avg |R|>B violations/trial={cell['mean_violations_per_trial']}, "
            f"avg coord0 bias={cell['mean_coord0_bias']:+.4f}",
            flush=True,
        )
        b4.append(cell)
    results["blocks"]["block4_real_L_violation"] = b4

    # --- Block 5: Pure Nonlinear 4D Parity-Copula (Zero Mean Diff, Zero Cov Diff) ---
    print("\n=== Block 5: Pure Nonlinear 4D Parity-Copula (Exact N(0,1) Marginals & I_D Cov) ===", flush=True)
    b5 = []
    for idx, (D, M) in enumerate([(30, 1200), (60, 1000)]):
        def _samp_parity(rng, D=D, M=M):
            X = rng.standard_normal((M, D))
            X[:, 3] = np.sign(X[:, 0] * X[:, 1] * X[:, 2]) * np.abs(X[:, 3])
            Y = rng.standard_normal((M, D))
            return X, Y

        b5.append(
            run_power_cell(
                f"ParityCopula4D_D{D}_M{M}",
                _samp_parity,
                R=R_param,
                master_seed=6000 + idx,
                n_perm=n_perm_fast,
                run_corr=True,
                run_sub4=True,
                run_mardia=(D == 30),
            )
        )
    results["blocks"]["block5_nonlinear_copula"] = b5

    results["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    out_path = _THIS_DIR / "audit_highdim_joint_power_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved power audit to {out_path} in {results['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
