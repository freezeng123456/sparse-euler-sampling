"""Forensic Attribution Audit: Where Do All Claimed N = 2048 Advantages Come From?

Decomposes every observed advantage at N = 2048 into:
  1. Legacy B2 (leap.py C99 reflection coupling) -- finite H only
  2. Legacy B4 (rebuilt.py + doubling.py signed-series kernel, _TICKS=2048)
  3. 1-constant retune of legacy rebuilt.py (_TICKS=512 or 1024, zero new algorithm)
  4. Pure v7 AdaptiveSignedSeries3D (m_target=0.045, same 3D signed-series kernel + adaptive blocks)

Tests all 4 canonical N = 2048 fields: Revolve, Creases, Orbit, BorelSwitch (H=inf).
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
_REPL = _REPO / "outputs" / "SparseReplication"
for p in (str(_HERE), str(_REPL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import adaptive_sparse_euler as ase  # noqa: E402
import blind as _blind  # noqa: E402
import leap as _leap  # noqa: E402
import rebuilt as _rebuilt  # noqa: E402

_ROOT3 = math.sqrt(3.0)


def borel_switch_single(x) -> Tuple[float, float, float]:
    s0 = 1.0 if x[0] >= 0.0 else -1.0
    s1 = 1.0 if x[1] >= 0.0 else -1.0
    s2 = 1.0 if x[2] >= 0.0 else -1.0
    c = 1.2 / _ROOT3
    return (c * s1, -c * s0, c * s2)


def make_retuned_rebuilt_module(ticks: int):
    """Load an in-memory copy of legacy rebuilt.py with ONLY _TICKS changed."""
    src = (_REPL / "rebuilt.py").read_text(encoding="utf-8")
    src_mod = src.replace("_TICKS = 2048", f"_TICKS = {ticks}", 1)
    assert f"_TICKS = {ticks}" in src_mod
    mod = types.ModuleType(f"rebuilt_ticks_{ticks}")
    mod.__file__ = str(_REPL / "rebuilt.py")
    exec(compile(src_mod, mod.__file__, "exec"), mod.__dict__)
    return mod


def wrap_count(b_fn):
    cnt = [0]
    def wrapped(x):
        cnt[0] += 1
        return b_fn(x)
    return wrapped, cnt


def bench(draw_fn, cnt: List[int], M: int, seed: int) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    _ = draw_fn(rng)
    _ = draw_fn(rng)
    ts, cs = [], []
    for _ in range(M):
        cnt[0] = 0
        t0 = time.perf_counter()
        _ = draw_fn(rng)
        ts.append((time.perf_counter() - t0) * 1000.0)
        cs.append(cnt[0])
    return {
        "M": M,
        "med_ms": round(float(np.median(ts)), 4),
        "mean_ms": round(float(np.mean(ts)), 4),
        "med_calls": round(float(np.median(cs)), 2),
        "mean_calls": round(float(np.mean(cs)), 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    rebuilt_512 = make_retuned_rebuilt_module(512)
    rebuilt_1024 = make_retuned_rebuilt_module(1024)

    m_rev, m_cre, m_orb = _blind.models[0], _blind.models[1], _blind.models[2]
    # Note: for retuned rebuilt with _TICKS=512 (step=4), dates must be multiples of 4;
    # for _TICKS=1024 (step=2), dates must be multiples of 2.
    fields = [
        ("Revolve", m_rev.b, m_rev.L, m_rev.H, m_rev.dates),
        ("Creases", m_cre.b, m_cre.L, m_cre.H, m_cre.dates),
        ("Orbit", m_orb.b, m_orb.L, m_orb.H, m_orb.dates),
        ("BorelSwitch", borel_switch_single, 1.2, math.inf, (512, 1024, 1536, 2048)),
    ]

    N = 2048
    M = 48
    report: Dict[str, object] = {
        "env": {"platform": platform.platform(), "python": platform.python_version()},
        "N": N,
        "M_per_method": M,
        "fields": {},
    }

    for idx, (name, b_fn, L, H, dates) in enumerate(fields):
        seed_base = 20264000 + idx * 100
        entry: Dict[str, object] = {
            "L": L,
            "H": None if not math.isfinite(H) else H,
            "K": len(dates),
            "dates": list(dates),
            "methods": {},
        }

        # 1. Legacy B2_leap (if H finite)
        if math.isfinite(H):
            w, c = wrap_count(b_fn)
            sm = _leap.setup(w, L, H, N, list(dates))
            entry["methods"]["B2_legacy_leap"] = bench(
                lambda rng, s=sm: s.draw(int(rng.integers(1, 2**31))), c, M, seed_base + 1
            )

        # 2. Legacy B4_rebuilt (_TICKS=2048)
        w, c = wrap_count(b_fn)
        sm_b4 = _rebuilt.setup(w, L, H, N, list(dates))
        entry["methods"]["B4_legacy_rebuilt_2048"] = bench(
            lambda rng, s=sm_b4: s.draw(int(rng.integers(1, 2**31))), c, M, seed_base + 2
        )

        # 3. 1-constant retune of legacy rebuilt (_TICKS=1024, _TICKS=512) if dates align
        for ticks, mod in ((1024, rebuilt_1024), (512, rebuilt_512)):
            stride = 2048 // ticks
            if all(d % stride == 0 for d in dates):
                scaled_dates = [d // stride for d in dates]
                w, c = wrap_count(b_fn)
                sm_r = mod.setup(w, L, H, N, scaled_dates)
                entry["methods"][f"legacy_rebuilt_retuned_{ticks}"] = bench(
                    lambda rng, s=sm_r: s.draw(int(rng.integers(1, 2**31))), c, M, seed_base + ticks
                )
            else:
                entry["methods"][f"legacy_rebuilt_retuned_{ticks}"] = {
                    "applicable": False,
                    "reason": f"dates not all divisible by {stride}",
                }

        # 4. Pure v7 AdaptiveSignedSeries3D (m_target=0.045)
        w, c = wrap_count(b_fn)
        sm_v7 = ase.AdaptiveSignedSeries3D(w, L, N, list(dates), m_target=0.045, direct_euler_cutoff=0)
        v7_res = bench(lambda rng, s=sm_v7: s.draw(rng), c, M, seed_base + 4)
        v7_res["total_blocks"] = sm_v7.total_blocks
        entry["methods"]["v7_adaptive_series"] = v7_res

        # Attribution breakdown vs B1=2048 calls
        b4_c = entry["methods"]["B4_legacy_rebuilt_2048"]["mean_calls"]
        v7_c = v7_res["mean_calls"]
        total_saved_vs_b1 = 2048.0 - v7_c
        saved_by_legacy_b4 = 2048.0 - b4_c
        saved_by_v7_over_b4 = b4_c - v7_c
        entry["call_attribution_vs_B1_2048"] = {
            "total_calls_saved_vs_2048": round(total_saved_vs_b1, 2),
            "legacy_B4_share_pct": round(100.0 * saved_by_legacy_b4 / total_saved_vs_b1, 2),
            "v7_adaptive_block_share_pct": round(100.0 * saved_by_v7_over_b4 / total_saved_vs_b1, 2),
            "v7_relative_saving_vs_B4_pct": round(100.0 * saved_by_v7_over_b4 / b4_c, 2),
        }

        print(f"=== {name} (L={L}, H={H}, K={len(dates)}, v7_blocks={sm_v7.total_blocks}) ===", flush=True)
        for mname, mval in entry["methods"].items():
            if "med_ms" in mval:
                print(
                    f"  {mname:28s}: med={mval['med_ms']:6.3f}ms | calls={mval['mean_calls']:6.1f}",
                    flush=True,
                )
            else:
                print(f"  {mname:28s}: N/A ({mval['reason']})", flush=True)
        attr = entry["call_attribution_vs_B1_2048"]
        print(
            f"  [Call Attribution vs 2048]: legacy_B4={attr['legacy_B4_share_pct']:.2f}% | "
            f"v7_block_tuning={attr['v7_adaptive_block_share_pct']:.2f}% "
            f"(vs B4: {attr['v7_relative_saving_vs_B4_pct']:+.1f}%)",
            flush=True,
        )
        report["fields"][name] = entry

    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out = _HERE / "audit_n2048_advantage_attribution_results.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
