"""Multi-session fresh-subprocess benchmark to verify cross-session CI coverage of true c*.

Launches S = 8 completely independent fresh `python3 -B` worker subprocesses (distinct OS PID,
fresh memory/cache layout, distinct random seed block) on U1, U2, U3 at N = 2^36 using the
zero-cache-pollution register-only math.sin/cos workload.

Evaluates:
  1. Per-session c*_phys, c*_wls, and within-session 2000x stratified paired bootstrap 95% CI.
  2. Variance decomposition: within-session SD vs between-session SD & ICC.
  3. Direct empirical coverage audit against the grand 8-session pooled reference mu_hat:
     - Single-session 95% CI coverage (8 sessions)
     - 2-session min-max envelope coverage (all C(8,2)=28 pairs)
     - 4-session t-CI for population mean mu_hat (all C(8,4)=70 splits)
     - 4-session 95% prediction interval (PI) coverage of held-out sessions (70 x 4 = 280 checks)
     - Leave-One-Session-Out (LOSO) 7-session t-CI and 95% PI coverage
     - Full 8-session cross-session 95% t-CI for true mean c* and 95% PI for a new session.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPL = ROOT / "outputs" / "SparseReplication"
V7_DIR = ROOT / "v7_experiments"
for p in (str(V7_DIR), str(REPL)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Exact two-sided t_{0.975, df} critical values for df = 1..15
T_CRIT_975 = {
    1: 12.7062047364,
    2: 4.3026527299,
    3: 3.1824463053,
    4: 2.7764451052,
    5: 2.5705818366,
    6: 2.4469118488,
    7: 2.3646242510,
    8: 2.3060041350,
    9: 2.2621571627,
    10: 2.2281388520,
}


def _run_worker(session_id: int) -> Dict[str, Any]:
    import rebuilt as _rebuilt
    from adaptive_sparse_euler import AdaptiveSignedSeries3D
    from benchmark_unseen_breakeven_replication import (
        _calibrate_scalar_work,
        _u1_lorenz_sat,
        _u2_piecewise_vortex,
        _u3_dense_curl,
    )

    N = 1 << 36
    dates_u1 = (97, 241, 519, 883, 1217, 1543, 1811, 2048)
    dates_u2 = (31, 89, 173, 281, 409, 557, 701, 859, 1021, 1187, 1361, 1523, 1699, 1847, 1973, 2048)
    dates_u3 = tuple(16 * j for j in range(1, 129))

    plan = [
        ("U1_lorenz_sat", _u1_lorenz_sat, 1.4, dates_u1, [0, 5, 15], 12),
        ("U2_piecewise_vortex", _u2_piecewise_vortex, 1.6, dates_u2, [0, 15, 35, 60], 12),
        ("U3_dense_curl", _u3_dense_curl, 1.3, dates_u3, [0, 60, 120, 180], 10),
    ]

    all_targets = sorted(set(t for row in plan for t in row[4]))
    workloads = {tgt: _calibrate_scalar_work(float(tgt)) for tgt in all_targets}

    base_seed = 2026121700 + session_id * 100000
    out_sc: Dict[str, Any] = {}

    for fname, base_b, L, dates, targets, n_reps in plan:
        K = len(dates)
        obs_steps = [d * (N // 2048) for d in dates]
        tiers_raw = []

        for tgt in targets:
            work_fn, _, _ = workloads[tgt]
            ora_acc = [0.0]

            if tgt == 0:
                def wrapped_b(x: Sequence[float], _b=base_b, _oa=ora_acc) -> Tuple[float, float, float]:
                    t0 = time.perf_counter()
                    out = _b(x)
                    _oa[0] += (time.perf_counter() - t0) * 1e3
                    return out
            else:
                def wrapped_b(x: Sequence[float], _b=base_b, _w=work_fn, _oa=ora_acc) -> Tuple[float, float, float]:
                    t0 = time.perf_counter()
                    out = _b(x)
                    _ = _w(out[0])
                    _oa[0] += (time.perf_counter() - t0) * 1e3
                    return out

            s_b4 = _rebuilt.setup(wrapped_b, L, None, N, list(dates))
            s_v7 = AdaptiveSignedSeries3D(wrapped_b, L, N, obs_steps, m_target=0.045)
            _ = s_b4.draw(base_seed + 1)
            _ = s_v7.draw(base_seed + 2)

            b4_w, b4_o, b4_c = [], [], []
            v7_w, v7_o, v7_c = [], [], []
            methods = ["B4", "v7"]
            samplers = {"B4": s_b4, "v7": s_v7}

            for rep in range(n_reps):
                order = methods if (rep % 2 == 0) else list(reversed(methods))
                for m in order:
                    seed = base_seed + 5000 + rep * 37 + (0 if m == "B4" else 1)
                    ora_acc[0] = 0.0
                    t0 = time.perf_counter()
                    p = np.asarray(samplers[m].draw(seed), dtype=np.float64)
                    w_ms = (time.perf_counter() - t0) * 1e3
                    o_ms = ora_acc[0]
                    assert p.shape == (K, 3) and np.isfinite(p).all()
                    if m == "B4":
                        b4_w.append(w_ms)
                        b4_o.append(o_ms)
                        b4_c.append(float(samplers[m].last["calls"]))
                    else:
                        v7_w.append(w_ms)
                        v7_o.append(o_ms)
                        v7_c.append(float(samplers[m].last["calls"]))

            tiers_raw.append({
                "target_us": tgt,
                "b4_w": b4_w,
                "b4_o": b4_o,
                "b4_c": b4_c,
                "v7_w": v7_w,
                "v7_o": v7_o,
                "v7_c": v7_c,
            })

        # Compute point estimates + 2000x within-session stratified paired bootstrap 95% CI
        rng = np.random.default_rng(1000 + session_id * 17 + K)
        m_t = len(tiers_raw)
        bw_arr = [np.asarray(t["b4_w"], dtype=np.float64) for t in tiers_raw]
        bo_arr = [np.asarray(t["b4_o"], dtype=np.float64) for t in tiers_raw]
        bc_arr = [np.asarray(t["b4_c"], dtype=np.float64) for t in tiers_raw]
        vw_arr = [np.asarray(t["v7_w"], dtype=np.float64) for t in tiers_raw]
        vo_arr = [np.asarray(t["v7_o"], dtype=np.float64) for t in tiers_raw]
        vc_arr = [np.asarray(t["v7_c"], dtype=np.float64) for t in tiers_raw]

        def _est(idxs_list: List[np.ndarray]) -> Tuple[float, float, float, float]:
            xs = np.empty(m_t)
            dws = np.empty(m_t)
            ws = np.empty(m_t)
            cstars = np.empty(m_t)
            dovs = np.empty(m_t)
            scs = np.empty(m_t)
            for k in range(m_t):
                ix = idxs_list[k]
                bw, bo, bc = bw_arr[k][ix], bo_arr[k][ix], bc_arr[k][ix]
                vw, vo, vc = vw_arr[k][ix], vo_arr[k][ix], vc_arr[k][ix]
                mbw, mvw = float(np.median(bw)), float(np.median(vw))
                mbo, mbc, mvc = float(np.median(bo)), float(np.median(bc)), float(np.median(vc))
                mbov, mvov = float(np.median(bw - bo)), float(np.median(vw - vo))
                xs[k] = mbo * 1000.0 / max(mbc, 1.0)
                dws[k] = mvw - mbw
                iqr_b = float(np.subtract(*np.percentile(bw, [75, 25])))
                iqr_v = float(np.subtract(*np.percentile(vw, [75, 25])))
                ws[k] = 1.0 / max(iqr_b + iqr_v, 0.1)
                sc = mbc - mvc
                scs[k] = sc
                dovs[k] = mvov - mbov
                cstars[k] = dovs[k] * 1000.0 / sc if sc > 0 else np.nan
            c_phys = float(np.median(cstars))
            b_wls, a_wls = np.polyfit(xs, dws, 1, w=ws)
            c_wls = float(-a_wls / b_wls) if b_wls < -1e-6 else float("nan")
            return c_phys, c_wls, float(np.median(dovs)), float(np.median(scs))

        full_idxs = [np.arange(bw_arr[k].size) for k in range(m_t)]
        c_phys_pt, c_wls_pt, dov_med, sc_med = _est(full_idxs)

        n_boot = 2000
        bp_phys, bp_wls = [], []
        for _ in range(n_boot):
            ixs = [rng.integers(0, bw_arr[k].size, size=bw_arr[k].size) for k in range(m_t)]
            cp, cw, _, _ = _est(ixs)
            if math.isfinite(cp):
                bp_phys.append(cp)
            if math.isfinite(cw):
                bp_wls.append(cw)

        p_lo, p_hi = np.percentile(bp_phys, [2.5, 97.5])
        w_lo, w_hi = np.percentile(bp_wls, [2.5, 97.5])
        out_sc[fname] = {
            "c_phys": c_phys_pt,
            "c_phys_ci95": [float(p_lo), float(p_hi)],
            "c_phys_within_sd": float(np.std(bp_phys, ddof=1)),
            "c_wls": c_wls_pt,
            "c_wls_ci95": [float(w_lo), float(w_hi)],
            "c_wls_within_sd": float(np.std(bp_wls, ddof=1)),
            "delta_ov_med_ms": dov_med,
            "saved_calls_med": sc_med,
            "tiers_raw": tiers_raw,
        }

    return {"session_id": session_id, "scenarios": out_sc}


def _analyze_all(sessions: List[Dict[str, Any]]) -> Dict[str, Any]:
    S = len(sessions)
    sc_names = list(sessions[0]["scenarios"].keys())
    summary: Dict[str, Any] = {"n_sessions": S, "scenarios": {}}

    for fname in sc_names:
        c_phys_vals = np.array([s["scenarios"][fname]["c_phys"] for s in sessions], dtype=np.float64)
        c_wls_vals = np.array([s["scenarios"][fname]["c_wls"] for s in sessions], dtype=np.float64)
        within_sds_phys = np.array([s["scenarios"][fname]["c_phys_within_sd"] for s in sessions], dtype=np.float64)
        within_sds_wls = np.array([s["scenarios"][fname]["c_wls_within_sd"] for s in sessions], dtype=np.float64)
        dovs = np.array([s["scenarios"][fname]["delta_ov_med_ms"] for s in sessions], dtype=np.float64)
        scs = np.array([s["scenarios"][fname]["saved_calls_med"] for s in sessions], dtype=np.float64)

        # Grand pooled reference (mean across all S=8 independent sessions)
        mu_phys = float(np.mean(c_phys_vals))
        sd_between_phys = float(np.std(c_phys_vals, ddof=1))
        se_phys = sd_between_phys / math.sqrt(S)
        t_crit = T_CRIT_975[S - 1]
        mean_ci_phys = [mu_phys - t_crit * se_phys, mu_phys + t_crit * se_phys]
        pred_pi_phys = [
            mu_phys - t_crit * sd_between_phys * math.sqrt(1.0 + 1.0 / S),
            mu_phys + t_crit * sd_between_phys * math.sqrt(1.0 + 1.0 / S),
        ]

        mu_wls = float(np.mean(c_wls_vals))
        sd_between_wls = float(np.std(c_wls_vals, ddof=1))
        se_wls = sd_between_wls / math.sqrt(S)
        mean_ci_wls = [mu_wls - t_crit * se_wls, mu_wls + t_crit * se_wls]
        pred_pi_wls = [
            mu_wls - t_crit * sd_between_wls * math.sqrt(1.0 + 1.0 / S),
            mu_wls + t_crit * sd_between_wls * math.sqrt(1.0 + 1.0 / S),
        ]

        # 1) Single-session 95% CI coverage of mu_hat
        ss_cov_phys = sum(
            1 for s in sessions
            if s["scenarios"][fname]["c_phys_ci95"][0] <= mu_phys <= s["scenarios"][fname]["c_phys_ci95"][1]
        )
        ss_cov_wls = sum(
            1 for s in sessions
            if s["scenarios"][fname]["c_wls_ci95"][0] <= mu_wls <= s["scenarios"][fname]["c_wls_ci95"][1]
        )

        # 2) All C(8,2)=28 pairs: 2-session min-max envelope coverage of mu_hat and held-out sessions
        pairs = list(itertools.combinations(range(S), 2))
        env2_mu_cov_phys = 0
        env2_ho_cov_phys = 0
        env2_ho_tot = 0
        for i, j in pairs:
            lo = min(c_phys_vals[i], c_phys_vals[j])
            hi = max(c_phys_vals[i], c_phys_vals[j])
            if lo <= mu_phys <= hi:
                env2_mu_cov_phys += 1
            for k in range(S):
                if k not in (i, j):
                    env2_ho_tot += 1
                    if lo <= c_phys_vals[k] <= hi:
                        env2_ho_cov_phys += 1

        # 3) All C(8,4)=70 splits: 4-session t-CI for mu_hat and 95% PI for held-out sessions
        quads = list(itertools.combinations(range(S), 4))
        t4 = T_CRIT_975[3]
        tci4_mu_cov_phys = 0
        pi4_ho_cov_phys = 0
        tci4_ho_cov_phys = 0
        ho4_tot = 0
        for comb in quads:
            sub = c_phys_vals[list(comb)]
            m_sub = float(np.mean(sub))
            sd_sub = float(np.std(sub, ddof=1))
            ci_lo, ci_hi = m_sub - t4 * sd_sub / 2.0, m_sub + t4 * sd_sub / 2.0
            pi_lo = m_sub - t4 * sd_sub * math.sqrt(1.25)
            pi_hi = m_sub + t4 * sd_sub * math.sqrt(1.25)
            if ci_lo <= mu_phys <= ci_hi:
                tci4_mu_cov_phys += 1
            for k in range(S):
                if k not in comb:
                    ho4_tot += 1
                    if ci_lo <= c_phys_vals[k] <= ci_hi:
                        tci4_ho_cov_phys += 1
                    if pi_lo <= c_phys_vals[k] <= pi_hi:
                        pi4_ho_cov_phys += 1

        # 4) Leave-One-Session-Out (7-session) PI coverage of held-out session
        t7 = T_CRIT_975[6]
        loso_pi_cov_phys = 0
        loso_pi_cov_wls = 0
        for k in range(S):
            sub_p = np.delete(c_phys_vals, k)
            mp, sdp = float(np.mean(sub_p)), float(np.std(sub_p, ddof=1))
            if mp - t7 * sdp * math.sqrt(1 + 1 / 7) <= c_phys_vals[k] <= mp + t7 * sdp * math.sqrt(1 + 1 / 7):
                loso_pi_cov_phys += 1
            sub_w = np.delete(c_wls_vals, k)
            mw, sdw = float(np.mean(sub_w)), float(np.std(sub_w, ddof=1))
            if mw - t7 * sdw * math.sqrt(1 + 1 / 7) <= c_wls_vals[k] <= mw + t7 * sdw * math.sqrt(1 + 1 / 7):
                loso_pi_cov_wls += 1

        # Variance decomposition (ICC proxy: var_between / (var_between + mean(var_within)))
        mean_w_var_phys = float(np.mean(within_sds_phys ** 2))
        icc_phys = (sd_between_phys ** 2) / max(sd_between_phys ** 2 + mean_w_var_phys, 1e-12)

        summary["scenarios"][fname] = {
            "per_session_c_phys": [float(x) for x in c_phys_vals],
            "per_session_c_wls": [float(x) for x in c_wls_vals],
            "per_session_delta_ov_ms": [float(x) for x in dovs],
            "per_session_saved_calls": [float(x) for x in scs],
            "grand_mean_c_phys_us": mu_phys,
            "between_sd_c_phys_us": sd_between_phys,
            "mean_within_sd_c_phys_us": float(np.mean(within_sds_phys)),
            "icc_between_var_share": icc_phys,
            "full_8sess_mean_95ci_phys_us": mean_ci_phys,
            "full_8sess_pred_95pi_phys_us": pred_pi_phys,
            "grand_mean_c_wls_us": mu_wls,
            "between_sd_c_wls_us": sd_between_wls,
            "full_8sess_mean_95ci_wls_us": mean_ci_wls,
            "full_8sess_pred_95pi_wls_us": pred_pi_wls,
            "coverage": {
                "single_session_95ci_of_grand_mean_phys": f"{ss_cov_phys}/{S} ({100*ss_cov_phys/S:.1f}%)",
                "single_session_95ci_of_grand_mean_wls": f"{ss_cov_wls}/{S} ({100*ss_cov_wls/S:.1f}%)",
                "env2_minmax_of_grand_mean_phys": f"{env2_mu_cov_phys}/{len(pairs)} ({100*env2_mu_cov_phys/len(pairs):.1f}%)",
                "env2_minmax_of_heldout_session_phys": f"{env2_ho_cov_phys}/{env2_ho_tot} ({100*env2_ho_cov_phys/env2_ho_tot:.1f}%)",
                "tci4_of_grand_mean_phys": f"{tci4_mu_cov_phys}/{len(quads)} ({100*tci4_mu_cov_phys/len(quads):.1f}%)",
                "tci4_of_heldout_session_phys": f"{tci4_ho_cov_phys}/{ho4_tot} ({100*tci4_ho_cov_phys/ho4_tot:.1f}%)",
                "pi4_of_heldout_session_phys": f"{pi4_ho_cov_phys}/{ho4_tot} ({100*pi4_ho_cov_phys/ho4_tot:.1f}%)",
                "loso7_pi_of_heldout_session_phys": f"{loso_pi_cov_phys}/{S} ({100*loso_pi_cov_phys/S:.1f}%)",
                "loso7_pi_of_heldout_session_wls": f"{loso_pi_cov_wls}/{S} ({100*loso_pi_cov_wls/S:.1f}%)",
            },
        }

        print(f"\n=== {fname} (S={S} independent fresh subprocesses) ===", flush=True)
        for s in sessions:
            r = s["scenarios"][fname]
            print(
                f"  S{s['session_id']}: c*_phys={r['c_phys']:5.1f} [{r['c_phys_ci95'][0]:5.1f},{r['c_phys_ci95'][1]:5.1f}] | "
                f"c*_wls={r['c_wls']:5.1f} [{r['c_wls_ci95'][0]:5.1f},{r['c_wls_ci95'][1]:5.1f}] | "
                f"dOV={r['delta_ov_med_ms']:5.2f}ms | saved={r['saved_calls_med']:5.1f}",
                flush=True,
            )
        print(
            f"  [Grand S={S}] c*_phys mean={mu_phys:5.1f}us (sd_between={sd_between_phys:4.2f}us, mean_sd_within={np.mean(within_sds_phys):4.2f}us, ICC={icc_phys:.2f})\n"
            f"    8-sess 95% t-CI (true mean) : [{mean_ci_phys[0]:5.1f}, {mean_ci_phys[1]:5.1f}] us (WLS: [{mean_ci_wls[0]:5.1f}, {mean_ci_wls[1]:5.1f}] us)\n"
            f"    8-sess 95% PI (new session) : [{pred_pi_phys[0]:5.1f}, {pred_pi_phys[1]:5.1f}] us (WLS: [{pred_pi_wls[0]:5.1f}, {pred_pi_wls[1]:5.1f}] us)\n"
            f"  [Empirical Coverage Audit (phys)]\n"
            f"    Single-session 95% CI -> grand mean   : {summary['scenarios'][fname]['coverage']['single_session_95ci_of_grand_mean_phys']} (WLS: {summary['scenarios'][fname]['coverage']['single_session_95ci_of_grand_mean_wls']})\n"
            f"    2-sess min-max env    -> grand mean   : {summary['scenarios'][fname]['coverage']['env2_minmax_of_grand_mean_phys']} | held-out sess: {summary['scenarios'][fname]['coverage']['env2_minmax_of_heldout_session_phys']}\n"
            f"    4-sess 95% t-CI       -> grand mean   : {summary['scenarios'][fname]['coverage']['tci4_of_grand_mean_phys']} | held-out sess: {summary['scenarios'][fname]['coverage']['tci4_of_heldout_session_phys']}\n"
            f"    4-sess 95% PI         -> held-out sess: {summary['scenarios'][fname]['coverage']['pi4_of_heldout_session_phys']}\n"
            f"    LOSO 7-sess 95% PI    -> held-out sess: {summary['scenarios'][fname]['coverage']['loso7_pi_of_heldout_session_phys']} (WLS: {summary['scenarios'][fname]['coverage']['loso7_pi_of_heldout_session_wls']})",
            flush=True,
        )

    return summary


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        sid = int(sys.argv[2])
        res = _run_worker(sid)
        print("JSON_BEGIN")
        print(json.dumps(res))
        return

    t0 = time.perf_counter()
    n_sessions = 8
    sessions = []
    for sid in range(n_sessions):
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(sid)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        marker = "JSON_BEGIN\n"
        idx = proc.stdout.index(marker)
        payload = json.loads(proc.stdout[idx + len(marker) :])
        sessions.append(payload)
        print(f"[HOST] completed fresh subprocess session S{sid} ({time.perf_counter()-t0:.1f}s elapsed)", flush=True)
        if sid + 1 < n_sessions:
            time.sleep(0.5)

    summary = _analyze_all(sessions)
    summary["total_elapsed_s"] = time.perf_counter() - t0
    out_path = V7_DIR / "cross_session_coverage_results.json"
    out_path.write_text(json.dumps({"summary": summary, "sessions": sessions}, indent=2, ensure_ascii=False))
    print(f"\nDONE: saved {out_path} in {summary['total_elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
