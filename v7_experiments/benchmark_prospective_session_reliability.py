"""Prospective out-of-sample reliability test of frozen 8-session break-even predictions.

Loads the FROZEN 8-session 95% t-CI and 95% PI from `cross_session_coverage_results.json`
(zero refitting) and evaluates S_new = 6 brand-new independent fresh `python3 -B` OS
subprocesses (N0..N5, fresh PID, fresh memory/cache layout, brand-new seed blocks) on U1, U2, U3.

Tests two prospective reliability dimensions in every unseen session:
  1. Numerical coverage: does realized c*_phys and c*_wls fall inside the frozen 95% PI?
  2. Decision/routing reliability at frozen decision points:
     - Below/at L_PI (predict B4 wins, sp < 1.00x)
     - At predicted mean mu_hat (expect ~50/50 coin flip around 1.00x)
     - At U_PI (predict v7 >= B4, sp >= 1.00x)
     - At ~1.5x U_PI (safety-margin deployment point, predict strict v7 win)
"""
from __future__ import annotations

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


def _run_worker(new_sid: int) -> Dict[str, Any]:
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

    # Tiers specifically anchored to frozen S0..S7 [L_PI, mu_hat, U_PI, ~1.5*U_PI]
    plan = [
        ("U1_lorenz_sat", _u1_lorenz_sat, 1.4, dates_u1, [0, 6, 12, 20], 10),
        ("U2_piecewise_vortex", _u2_piecewise_vortex, 1.6, dates_u2, [0, 10, 23, 36, 55], 10),
        ("U3_dense_curl", _u3_dense_curl, 1.3, dates_u3, [0, 50, 72, 95, 145], 10),
    ]

    all_targets = sorted(set(t for row in plan for t in row[4]))
    workloads = {tgt: _calibrate_scalar_work(float(tgt)) for tgt in all_targets}

    base_seed = 2026121900 + new_sid * 100000
    out_sc: Dict[str, Any] = {}

    for fname, base_b, L, dates, targets, n_reps in plan:
        K = len(dates)
        obs_steps = [d * (N // 2048) for d in dates]
        tiers_out = []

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
                    seed = base_seed + 7000 + rep * 41 + (0 if m == "B4" else 1)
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

            bw = np.asarray(b4_w, dtype=np.float64)
            bo = np.asarray(b4_o, dtype=np.float64)
            bc = np.asarray(b4_c, dtype=np.float64)
            vw = np.asarray(v7_w, dtype=np.float64)
            vo = np.asarray(v7_o, dtype=np.float64)
            vc = np.asarray(v7_c, dtype=np.float64)

            mbw, mvw = float(np.median(bw)), float(np.median(vw))
            mbo, mbc, mvc = float(np.median(bo)), float(np.median(bc)), float(np.median(vc))
            mbov, mvov = float(np.median(bw - bo)), float(np.median(vw - vo))
            eff_us = mbo * 1000.0 / max(mbc, 1.0)
            sc = mbc - mvc
            dov = mvov - mbov
            c_star = dov * 1000.0 / sc if sc > 0 else float("nan")
            sp = mbw / max(mvw, 1e-12)
            iqr_b = float(np.subtract(*np.percentile(bw, [75, 25])))
            iqr_v = float(np.subtract(*np.percentile(vw, [75, 25])))

            tiers_out.append({
                "target_us": tgt,
                "eff_us": eff_us,
                "b4_wall_ms": mbw,
                "v7_wall_ms": mvw,
                "speedup": sp,
                "delta_ov_ms": dov,
                "saved_calls": sc,
                "c_star_us": c_star,
                "w_iqr": 1.0 / max(iqr_b + iqr_v, 0.1),
            })

        xs = np.array([t["eff_us"] for t in tiers_out])
        dws = np.array([t["v7_wall_ms"] - t["b4_wall_ms"] for t in tiers_out])
        ws = np.array([t["w_iqr"] for t in tiers_out])
        c_phys = float(np.median([t["c_star_us"] for t in tiers_out]))
        b_wls, a_wls = np.polyfit(xs, dws, 1, w=ws)
        c_wls = float(-a_wls / b_wls) if b_wls < -1e-6 else float("nan")
        out_sc[fname] = {
            "c_phys": c_phys,
            "c_wls": c_wls,
            "delta_ov_med_ms": float(np.median([t["delta_ov_ms"] for t in tiers_out])),
            "saved_calls_med": float(np.median([t["saved_calls"] for t in tiers_out])),
            "tiers": tiers_out,
        }

    return {"new_session_id": new_sid, "scenarios": out_sc}


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        sid = int(sys.argv[2])
        res = _run_worker(sid)
        print("JSON_BEGIN")
        print(json.dumps(res))
        return

    t0 = time.perf_counter()
    frozen_path = V7_DIR / "cross_session_coverage_results.json"
    frozen = json.loads(frozen_path.read_text())["summary"]["scenarios"]

    n_new = 6
    new_sessions = []
    for sid in range(n_new):
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(sid)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        marker = "JSON_BEGIN\n"
        idx = proc.stdout.index(marker)
        payload = json.loads(proc.stdout[idx + len(marker) :])
        new_sessions.append(payload)
        print(f"[HOST] completed prospective unseen session N{sid} ({time.perf_counter()-t0:.1f}s elapsed)", flush=True)
        if sid + 1 < n_new:
            time.sleep(0.5)

    # Evaluate frozen predictions prospectively (zero refitting)
    audit: Dict[str, Any] = {"n_prospective_sessions": n_new, "scenarios": {}}
    tot_pi_phys = tot_pi_wls = tot_ci_phys = tot_checks = 0
    tot_u_win = tot_safe_win = tot_l_b4win = 0

    for fname in ("U1_lorenz_sat", "U2_piecewise_vortex", "U3_dense_curl"):
        fr = frozen[fname]
        ci_p = fr["full_8sess_mean_95ci_phys_us"]
        pi_p = fr["full_8sess_pred_95pi_phys_us"]
        pi_w = fr["full_8sess_pred_95pi_wls_us"]
        mu_p = fr["grand_mean_c_phys_us"]

        in_pi_phys = 0
        in_pi_wls = 0
        in_ci_phys = 0
        c_phys_list = []
        c_wls_list = []
        tier_sps: Dict[int, List[float]] = {}
        tier_effs: Dict[int, List[float]] = {}

        print(f"\n=== {fname} | FROZEN S0..S7: mu={mu_p:.1f}us, t-CI=[{ci_p[0]:.1f},{ci_p[1]:.1f}], PI_phys=[{pi_p[0]:.1f},{pi_p[1]:.1f}], PI_wls=[{pi_w[0]:.1f},{pi_w[1]:.1f}] ===", flush=True)
        for ns in new_sessions:
            r = ns["scenarios"][fname]
            cp, cw = r["c_phys"], r["c_wls"]
            c_phys_list.append(cp)
            c_wls_list.append(cw)
            hit_p = pi_p[0] <= cp <= pi_p[1]
            hit_w = pi_w[0] <= cw <= pi_w[1]
            hit_c = ci_p[0] <= cp <= ci_p[1]
            in_pi_phys += int(hit_p)
            in_pi_wls += int(hit_w)
            in_ci_phys += int(hit_c)
            sp_str = " | ".join(f"{t['target_us']}us({t['eff_us']:.0f}):{t['speedup']:.3f}x" for t in r["tiers"])
            print(
                f"  N{ns['new_session_id']}: c*_phys={cp:5.1f} (PI:{'HIT' if hit_p else 'MISS'}) | "
                f"c*_wls={cw:5.1f} (PI:{'HIT' if hit_w else 'MISS'}) | {sp_str}",
                flush=True,
            )
            for t in r["tiers"]:
                tier_sps.setdefault(t["target_us"], []).append(t["speedup"])
                tier_effs.setdefault(t["target_us"], []).append(t["eff_us"])

        tot_pi_phys += in_pi_phys
        tot_pi_wls += in_pi_wls
        tot_ci_phys += in_ci_phys
        tot_checks += n_new

        # Decision reliability at key frozen target points
        targets_sorted = sorted(tier_sps.keys())
        # L_PI tier: index 0 for U1 (0us), index 1 for U2 (10us) & U3 (50us)
        l_tgt = targets_sorted[0] if fname == "U1_lorenz_sat" else targets_sorted[1]
        u_tgt = targets_sorted[-2]   # U_PI: 12 / 36 / 95 us
        safe_tgt = targets_sorted[-1]  # ~1.5x U_PI: 20 / 55 / 145 us

        l_b4_wins = sum(1 for x in tier_sps[l_tgt] if x < 1.0)
        u_v7_wins = sum(1 for x in tier_sps[u_tgt] if x >= 1.0)
        safe_v7_wins = sum(1 for x in tier_sps[safe_tgt] if x >= 1.0)
        tot_l_b4win += l_b4_wins
        tot_u_win += u_v7_wins
        tot_safe_win += safe_v7_wins

        print(
            f"  [Prospective Summary ({n_new} unseen sessions)]\n"
            f"    Realized c*_phys mean={np.mean(c_phys_list):.1f}us (range [{min(c_phys_list):.1f}, {max(c_phys_list):.1f}] us)\n"
            f"    PI_phys hit: {in_pi_phys}/{n_new} | PI_wls hit: {in_pi_wls}/{n_new} | t-CI hit: {in_ci_phys}/{n_new}\n"
            f"    Decision @ L_PI ({l_tgt}us, predict B4 wins): {l_b4_wins}/{n_new} B4 wins (sp range [{min(tier_sps[l_tgt]):.3f}, {max(tier_sps[l_tgt]):.3f}])\n"
            f"    Decision @ U_PI ({u_tgt}us, predict v7>=B4) : {u_v7_wins}/{n_new} v7 wins (sp range [{min(tier_sps[u_tgt]):.3f}, {max(tier_sps[u_tgt]):.3f}])\n"
            f"    Decision @ 1.5xU_PI ({safe_tgt}us, safe)    : {safe_v7_wins}/{n_new} v7 wins (sp range [{min(tier_sps[safe_tgt]):.3f}, {max(tier_sps[safe_tgt]):.3f}])",
            flush=True,
        )

        audit["scenarios"][fname] = {
            "frozen_mu_phys": mu_p,
            "frozen_tci_phys": ci_p,
            "frozen_pi_phys": pi_p,
            "frozen_pi_wls": pi_w,
            "prospective_c_phys": c_phys_list,
            "prospective_c_wls": c_wls_list,
            "pi_phys_hits": in_pi_phys,
            "pi_wls_hits": in_pi_wls,
            "tci_phys_hits": in_ci_phys,
            "decision": {
                "L_PI_tgt": l_tgt,
                "L_PI_b4_wins": l_b4_wins,
                "L_PI_sps": tier_sps[l_tgt],
                "U_PI_tgt": u_tgt,
                "U_PI_v7_wins": u_v7_wins,
                "U_PI_sps": tier_sps[u_tgt],
                "safe_tgt": safe_tgt,
                "safe_v7_wins": safe_v7_wins,
                "safe_sps": tier_sps[safe_tgt],
            },
        }

    print(
        f"\n=== OVERALL PROSPECTIVE RELIABILITY ({tot_checks} unseen session-scenario pairs) ===\n"
        f"  Frozen 95% PI (phys) hit rate : {tot_pi_phys}/{tot_checks} ({100*tot_pi_phys/tot_checks:.1f}%)\n"
        f"  Frozen 95% PI (wls)  hit rate : {tot_pi_wls}/{tot_checks} ({100*tot_pi_wls/tot_checks:.1f}%)\n"
        f"  Frozen 95% t-CI      hit rate : {tot_ci_phys}/{tot_checks} ({100*tot_ci_phys/tot_checks:.1f}%)\n"
        f"  Routing @ L_PI (B4 wins)      : {tot_l_b4win}/{tot_checks} ({100*tot_l_b4win/tot_checks:.1f}%)\n"
        f"  Routing @ U_PI (v7 >= B4)     : {tot_u_win}/{tot_checks} ({100*tot_u_win/tot_checks:.1f}%)\n"
        f"  Routing @ 1.5x U_PI (v7 >= B4): {tot_safe_win}/{tot_checks} ({100*tot_safe_win/tot_checks:.1f}%)",
        flush=True,
    )

    audit["overall"] = {
        "total_checks": tot_checks,
        "pi_phys_hits": tot_pi_phys,
        "pi_wls_hits": tot_pi_wls,
        "tci_phys_hits": tot_ci_phys,
        "routing_l_pi_b4_wins": tot_l_b4win,
        "routing_u_pi_v7_wins": tot_u_win,
        "routing_safe_v7_wins": tot_safe_win,
        "total_elapsed_s": time.perf_counter() - t0,
    }
    out_path = V7_DIR / "prospective_session_reliability_results.json"
    out_path.write_text(json.dumps({"audit": audit, "new_sessions": new_sessions}, indent=2, ensure_ascii=False))
    print(f"DONE: saved {out_path} in {audit['overall']['total_elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
