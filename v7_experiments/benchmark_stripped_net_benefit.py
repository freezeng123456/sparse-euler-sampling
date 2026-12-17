"""Direct same-machine audit of the net benefit of pure v7 AFTER stripping out
all legacy algorithms (no leap.py / B2 routing, no direct_euler / B1 routing).

Measures three orthogonal axes on the same Apple M3 Pro host:
  1. Overlap domain (cheap 0us drift): pure AdaptiveSignedSeries3D vs frozen B4_rebuilt & B2_leap
     across N in {2^11, 2^22, 2^36}, L in {1.125, 1.5, 1.95}, K in {7, 256}.
  2. Overlap domain (expensive 50us register-only scalar drift): pure v7 vs B4_rebuilt
     as L rises from 1.125 -> 1.50 -> 1.95 (testing whether call-reduction vanishes near L=2).
  3. Hard domain-unlock matrix (5 cases where frozen B4_rebuilt and/or B2_leap crash/cannot run):
     (a) L=3.0 (>2), (b) N=10^9 (not multiple of 2048), (c) H=inf discontinuous,
     (d) d=10 high-dim, (e) extreme radius r=50 binary64 underflow.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
_REPL = _REPO / "outputs" / "SparseReplication"
for p in (str(_HERE), str(_REPL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import blind as _blind  # noqa: E402
import leap as _leap  # noqa: E402
import rebuilt as _rebuilt  # noqa: E402
from adaptive_sparse_euler import (  # noqa: E402
    AdaptiveSignedSeries3D,
    GeneralDimSignedSeries,
)


def _calibrate_scalar_iters(target_us: float) -> int:
    if target_us <= 0.0:
        return 0
    x, y, z = 0.31, -0.47, 0.89

    def spin(iters: int) -> float:
        a, b, c = x, y, z
        for _ in range(iters):
            a = math.sin(a + 0.13) + math.cos(b - 0.17)
            b = math.sin(b + 0.19) - math.cos(c + 0.23)
            c = math.cos(c - 0.29) + math.sin(a + 0.31)
        return a + b + c

    # Warmup and measure per-iteration ns
    spin(200)
    t0 = time.perf_counter()
    for _ in range(400):
        spin(100)
    dt_ns = (time.perf_counter() - t0) * 1e9 / (400 * 100)
    return max(1, int(round((target_us * 1000.0) / max(dt_ns, 1.0))))


def _wrap_drift(b_fn, spin_iters: int):
    state = {"oracle_s": 0.0, "calls": 0}

    def wrapped(x):
        t0 = time.perf_counter()
        out = b_fn(x)
        if spin_iters > 0:
            a, b, c = float(x[0]), float(x[1]), float(x[2])
            for _ in range(spin_iters):
                a = math.sin(a + 0.13) + math.cos(b - 0.17)
                b = math.sin(b + 0.19) - math.cos(c + 0.23)
                c = math.cos(c - 0.29) + math.sin(a + 0.31)
            # Zero-value data dependency so Python cannot elide loop
            if a == 1e300:
                return (0.0, 0.0, 0.0)
        state["oracle_s"] += time.perf_counter() - t0
        state["calls"] += 1
        return out

    return wrapped, state


def _bench_pair(b_fn, L: float, H, N: int, dates_2048, n_reps: int, spin_iters: int, include_b2: bool = False):
    obs_steps = [d * (N // 2048) for d in dates_2048]
    w_b4, st_b4 = _wrap_drift(b_fn, spin_iters)
    w_v7, st_v7 = _wrap_drift(b_fn, spin_iters)
    b4 = _rebuilt.setup(w_b4, L, H, N, list(dates_2048))
    # STRICTLY STRIPPED: direct_euler_cutoff=0, NO leap.py fallback
    v7 = AdaptiveSignedSeries3D(w_v7, L, N, obs_steps, m_target=0.045, direct_euler_cutoff=0)

    b2 = None
    if include_b2:
        w_b2, st_b2 = _wrap_drift(b_fn, spin_iters)
        b2 = _leap.setup(w_b2, L, H, N, list(dates_2048))

    # Warmup
    _ = b4.draw(990001)
    _ = v7.draw(990002)
    if b2 is not None:
        _ = b2.draw(990003)

    b4_wall, b4_ov, b4_calls = [], [], []
    v7_wall, v7_ov, v7_calls = [], [], []
    b2_wall, b2_calls = [], []

    for i in range(n_reps):
        order = ("b4", "v7") if i % 2 == 0 else ("v7", "b4")
        for tag in order:
            if tag == "b4":
                st_b4["oracle_s"] = 0.0
                st_b4["calls"] = 0
                t0 = time.perf_counter()
                p = b4.draw(2026122000 + 10 * i + 1)
                dt = (time.perf_counter() - t0) * 1000.0
                assert p.shape == (len(dates_2048), 3)
                b4_wall.append(dt)
                b4_ov.append(dt - st_b4["oracle_s"] * 1000.0)
                b4_calls.append(st_b4["calls"])
            else:
                st_v7["oracle_s"] = 0.0
                st_v7["calls"] = 0
                t0 = time.perf_counter()
                p = v7.draw(2026122000 + 10 * i + 2)
                dt = (time.perf_counter() - t0) * 1000.0
                assert p.shape == (len(dates_2048), 3)
                v7_wall.append(dt)
                v7_ov.append(dt - st_v7["oracle_s"] * 1000.0)
                v7_calls.append(st_v7["calls"])
        if b2 is not None:
            st_b2["oracle_s"] = 0.0
            st_b2["calls"] = 0
            t0 = time.perf_counter()
            p = b2.draw(2026122000 + 10 * i + 3)
            dt = (time.perf_counter() - t0) * 1000.0
            assert p.shape == (len(dates_2048), 3)
            b2_wall.append(dt)
            b2_calls.append(st_b2["calls"])

    b4_w = statistics.median(b4_wall)
    v7_w = statistics.median(v7_wall)
    b4_c = statistics.median(b4_calls)
    v7_c = statistics.median(v7_calls)
    res = {
        "N": N,
        "L": L,
        "K": len(dates_2048),
        "v7_blocks": v7.total_blocks,
        "b4_blocks": 2048,
        "b4_wall_ms": b4_w,
        "b4_ov_ms": statistics.median(b4_ov),
        "b4_calls": b4_c,
        "v7_wall_ms": v7_w,
        "v7_ov_ms": statistics.median(v7_ov),
        "v7_calls": v7_c,
        "call_reduction_pct": (1.0 - v7_c / b4_c) * 100.0,
        "asymptotic_cap": b4_c / v7_c,
        "wall_speedup_vs_b4": b4_w / v7_w,
    }
    if b2 is not None:
        b2_w = statistics.median(b2_wall)
        b2_c = statistics.median(b2_calls)
        res["b2_wall_ms"] = b2_w
        res["b2_calls"] = b2_c
        res["wall_speedup_vs_b2"] = b2_w / v7_w
    return res


def main():
    t_start = time.perf_counter()
    # Fields from blind.py: 0=Revolve (L=1.125, H=1.89, K=7), 2=Orbit (L=1.5, H=1.58, K=7), 3=Shear (L=1.75, K=256)
    m_rev = _blind.models[0]
    m_orb = _blind.models[2]
    m_shr = _blind.models[3]

    # High-L near-boundary synthetic field (L=1.95, K=7)
    def high_L_field(x):
        r = math.hypot(x[0], x[1], x[2]) + 1.0
        s = 1.95 / r
        return (s * math.sin(x[1]), s * math.cos(x[2]), s * math.sin(x[0]))

    # Discontinuous BorelSwitch field (L=1.2, H=inf, K=4)
    def borel_switch(x):
        s0 = 1.0 if x[0] >= 0.0 else -1.0
        s1 = 1.0 if x[1] >= 0.0 else -1.0
        s2 = 1.0 if x[2] >= 0.0 else -1.0
        c = 1.2 / math.sqrt(3.0)
        return (c * s1, -c * s0, c * s2)

    results = {
        "env": {
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "axis1_overlap_cheap_0us": {},
        "axis2_overlap_expensive_50us": {},
        "axis3_hard_domain_unlocks": {},
    }

    print("=== AXIS 1: STRIPPED v7 (NO B2/B1) vs B4_rebuilt & B2_leap @ 0us cheap drift ===")
    axis1_specs = [
        ("Revolve_N2p11", m_rev.b, m_rev.L, m_rev.H, 2**11, m_rev.dates, 15, True),
        ("Revolve_N2p22", m_rev.b, m_rev.L, m_rev.H, 2**22, m_rev.dates, 15, True),
        ("Revolve_N2p36", m_rev.b, m_rev.L, m_rev.H, 2**36, m_rev.dates, 15, False),
        ("Orbit_L1.5_N2p36", m_orb.b, m_orb.L, m_orb.H, 2**36, m_orb.dates, 15, False),
        ("HighL_1.95_N2p36", high_L_field, 1.95, 2.0, 2**36, m_rev.dates, 15, False),
        ("Shear_K256_N2p36", m_shr.b, m_shr.L, m_shr.H, 2**36, m_shr.dates, 11, False),
    ]
    for name, bfn, L, H, N, dates, reps, inc_b2 in axis1_specs:
        r = _bench_pair(bfn, L, H, N, dates, reps, 0, include_b2=inc_b2)
        results["axis1_overlap_cheap_0us"][name] = r
        b2_str = (
            f" | B2={r['b2_wall_ms']:.2f}ms ({r['b2_calls']:.0f}c) vsB2={r['wall_speedup_vs_b2']:.3f}x"
            if inc_b2
            else ""
        )
        print(
            f"  {name:18s} | blks {r['v7_blocks']:4d}/{r['b4_blocks']} | "
            f"calls {r['v7_calls']:5.1f}/{r['b4_calls']:5.1f} ({r['call_reduction_pct']:+5.1f}%, cap={r['asymptotic_cap']:.2f}x) | "
            f"wall {r['v7_wall_ms']:5.2f}/{r['b4_wall_ms']:5.2f}ms (vsB4={r['wall_speedup_vs_b4']:.3f}x){b2_str}"
        )

    spin_50 = _calibrate_scalar_iters(50.0)
    print(f"\n=== AXIS 2: STRIPPED v7 vs B4_rebuilt @ ~50us scalar drift (spin_iters={spin_50}) ===")
    axis2_specs = [
        ("Revolve_L1.125_50us", m_rev.b, m_rev.L, m_rev.H, 2**36, m_rev.dates, 13),
        ("Orbit_L1.50_50us", m_orb.b, m_orb.L, m_orb.H, 2**36, m_orb.dates, 13),
        ("HighL_1.95_50us", high_L_field, 1.95, 2.0, 2**36, m_rev.dates, 13),
    ]
    for name, bfn, L, H, N, dates, reps in axis2_specs:
        r = _bench_pair(bfn, L, H, N, dates, reps, spin_50, include_b2=False)
        results["axis2_overlap_expensive_50us"][name] = r
        print(
            f"  {name:20s} | blks {r['v7_blocks']:4d}/{r['b4_blocks']} | "
            f"calls {r['v7_calls']:5.1f}/{r['b4_calls']:5.1f} ({r['call_reduction_pct']:+5.1f}%, cap={r['asymptotic_cap']:.2f}x) | "
            f"wall {r['v7_wall_ms']:6.2f}/{r['b4_wall_ms']:6.2f}ms (vsB4={r['wall_speedup_vs_b4']:.3f}x)"
        )

    print("\n=== AXIS 3: HARD DOMAIN-UNLOCK MATRIX (where legacy B4_rebuilt and/or B2_leap FAIL) ===")
    unlocks = {}

    # 3a. L = 3.0 > 2.0
    def drift_L3(x):
        r = math.hypot(x[0], x[1], x[2]) + 1.0
        s = 3.0 / r
        return (s * math.sin(x[1]), s * math.cos(x[2]), s * math.sin(x[0]))

    try:
        _rebuilt.setup(drift_L3, 3.0, math.inf, 2**36, list(m_rev.dates))
        b4_L3 = "OK"
    except Exception as e:
        b4_L3 = f"{type(e).__name__}: {e}"
    v7_L3 = AdaptiveSignedSeries3D(drift_L3, 3.0, 2**36, [d * (2**36 // 2048) for d in m_rev.dates], direct_euler_cutoff=0)
    t0 = time.perf_counter()
    p_L3 = v7_L3.draw(2026122101)
    dt_L3 = (time.perf_counter() - t0) * 1000.0
    unlocks["L_gt_2_L3.0"] = {
        "B4_rebuilt": b4_L3,
        "B2_leap": "UNAVAILABLE_IF_H_INF (or O(N^1/2) blowup at N=2^36)",
        "v7_status": "OK",
        "v7_blocks": v7_L3.total_blocks,
        "v7_calls": v7_L3.last["calls"],
        "v7_ms": dt_L3,
        "shape": list(p_L3.shape),
    }

    # 3b. Non-2048 grid N = 10^9
    N_non = 10**9
    try:
        _rebuilt.setup(m_rev.b, m_rev.L, m_rev.H, N_non, [256, 512, 1024, 2048])
        b4_non = "OK"
    except Exception as e:
        b4_non = f"{type(e).__name__}: {e}"
    try:
        _leap.setup(m_rev.b, m_rev.L, m_rev.H, N_non, [256, 512, 1024, 2048])
        b2_non = "OK"
    except Exception as e:
        b2_non = f"{type(e).__name__}: {e}"
    v7_non = AdaptiveSignedSeries3D(m_rev.b, m_rev.L, N_non, [10**8, 3 * 10**8, 7 * 10**8, 10**9], direct_euler_cutoff=0)
    t0 = time.perf_counter()
    p_non = v7_non.draw(2026122102)
    dt_non = (time.perf_counter() - t0) * 1000.0
    unlocks["non_2048_grid_N1e9"] = {
        "B4_rebuilt": b4_non,
        "B2_leap": b2_non,
        "v7_status": "OK",
        "v7_blocks": v7_non.total_blocks,
        "v7_calls": v7_non.last["calls"],
        "v7_ms": dt_non,
        "shape": list(p_non.shape),
    }

    # 3c. Discontinuous H=inf
    try:
        _leap.setup(borel_switch, 1.2, math.inf, 2**36, [512, 1024, 1536, 2048])
        b2_disc = "OK"
    except Exception as e:
        b2_disc = f"{type(e).__name__}: {e}"
    b4_disc_s = _rebuilt.setup(borel_switch, 1.2, math.inf, 2**36, [512, 1024, 1536, 2048])
    p_b4d = b4_disc_s.draw(2026122103)
    v7_disc_s = AdaptiveSignedSeries3D(borel_switch, 1.2, 2**36, [d * (2**36 // 2048) for d in [512, 1024, 1536, 2048]], direct_euler_cutoff=0)
    p_v7d = v7_disc_s.draw(2026122104)
    unlocks["discontinuous_H_inf"] = {
        "B4_rebuilt": f"OK (calls={b4_disc_s.last['calls']}, blocks=2048)",
        "B2_leap": b2_disc,
        "v7_status": f"OK (calls={v7_disc_s.last['calls']}, blocks={v7_disc_s.total_blocks})",
        "note": "B4_rebuilt ALREADY handles H=inf when L<=2 and N%2048==0",
    }

    # 3d. High dimension d = 10
    def drift_d10(x):
        arr = np.asarray(x, dtype=np.float64)
        nrm = float(np.linalg.norm(arr)) + 1.0
        return (0.5 / nrm) * np.sin(np.roll(arr, 1))

    gd = GeneralDimSignedSeries(drift_d10, d=10, L=0.5, N=2**20, obs_steps=[2**18, 2**19, 2**20])
    t0 = time.perf_counter()
    p_d10 = gd.draw(2026122105)
    dt_d10 = (time.perf_counter() - t0) * 1000.0
    unlocks["high_dim_d10"] = {
        "B4_rebuilt": "UNSUPPORTED (hardcoded d=3)",
        "B2_leap": "UNSUPPORTED (hardcoded d=3)",
        "v7_GeneralDim": "OK",
        "v7_blocks": gd.total_blocks,
        "v7_calls": gd.last["calls"],
        "v7_ms": dt_d10,
        "shape": list(p_d10.shape),
    }

    # 3e. Extreme radius r = 50 numerical safety
    b4_r = _rebuilt.setup(m_rev.b, m_rev.L, m_rev.H, 2**36, list(m_rev.dates))
    try:
        b4_r.accept(2026122106, (50.0, 0.0, 0.0), stage=2)
        b4_r50 = "OK"
    except Exception as e:
        b4_r50 = f"{type(e).__name__}: {e}"
    v7_r = AdaptiveSignedSeries3D(m_rev.b, m_rev.L, 2**36, [d * (2**36 // 2048) for d in m_rev.dates], direct_euler_cutoff=0)
    ok_r50 = v7_r.accept(2026122106, (50.0, 0.0, 0.0), stage=2)
    unlocks["extreme_radius_r50"] = {
        "B4_rebuilt": b4_r50,
        "v7_status": f"OK (ok={ok_r50}, prec_esc={v7_r.last['precision_escalations']}, fact_esc={v7_r.last['factory_escalations']})",
    }

    results["axis3_hard_domain_unlocks"] = unlocks
    for k, v in unlocks.items():
        print(f"  {k:22s}: {v}")

    results["elapsed_s"] = time.perf_counter() - t_start
    out_path = _HERE / "stripped_net_benefit_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path} ({results['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
