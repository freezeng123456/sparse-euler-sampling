"""Pure Same-Machine Raw Wall-Clock Audit at N = 2048 (Zero Wrapper / Zero Eval Overhead).

Measures pure single-path draw() latency (and setup_ms) on Apple M3 Pro under strict
single-thread pinning (OMP/OPENBLAS/VECLIB/MKL/NUMEXPR=1), R=5 randomized interleaved
rounds, gc.collect() per slot, ZERO drift-wrapper / ZERO payoff-eval overhead inside
timed loops, and _PoisonLeap active for v7_stripped & GeneralDim3.

Fields (all N = 2048, T = 1.0, d = 3):
  - Revolve     (L=1.125, H=1.89, K=7)
  - Creases     (L=1.500, H=2.20, K=12)
  - Orbit       (L=1.500, H=2.60, K=7)
  - BorelSwitch (L=1.200, H=inf,  K=4)

Methods:
  - v7_stripped      (AdaptiveSignedSeries3D, direct_euler_cutoff=0, _leap_mod poisoned)
  - v7_old_hybrid    (ExactHybridSparseSampler3D, legacy routing to B2_leap for H<inf)
  - GeneralDim3      (GeneralDimSignedSeries d=3, _leap_mod poisoned)
  - B4_rebuilt       (outputs/SparseReplication/rebuilt.py)
  - original_legacy  (outputs/SparseReplication/original.py)
  - B2_leap_c99      (outputs/SparseReplication/leap.py, H<inf only)
  - B1_euler_loop    (pure Python 2048-step Euler single path)
  - B1_euler_vec_64  (NumPy vectorized 2048-step Euler, batch=64, single-thread)
  - B1_euler_vec_512 (NumPy vectorized 2048-step Euler, batch=512, single-thread)
  - Coarse_N16       (biased 16-step single-path Euler)
"""
from __future__ import annotations

import gc
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
_REPL = _REPO / "outputs" / "SparseReplication"
for p in (str(_HERE), str(_REPL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import adaptive_sparse_euler as ase  # noqa: E402
import blind as _blind  # noqa: E402
import leap as _real_leap  # noqa: E402
import original as _original  # noqa: E402
import rebuilt as _rebuilt  # noqa: E402

_ROOT3 = math.sqrt(3.0)
THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


class _PoisonLeap:
    def __init__(self) -> None:
        self.access_log: List[str] = []

    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        self.access_log.append(name)
        raise RuntimeError(f"Forbidden access to legacy leap.{name}")


def borel_switch_single(x) -> Tuple[float, float, float]:
    s0 = 1.0 if x[0] >= 0.0 else -1.0
    s1 = 1.0 if x[1] >= 0.0 else -1.0
    s2 = 1.0 if x[2] >= 0.0 else -1.0
    c = 1.2 / _ROOT3
    return (c * s1, -c * s0, c * s2)


def revolve_vec(X: np.ndarray) -> np.ndarray:
    a, b, c = X[:, 0], X[:, 1], X[:, 2]
    v = 1.125 / _ROOT3
    w = 3.25 / 3.0
    return np.column_stack(
        [
            v * np.sin(w * (a + 2.0 * b + 2.0 * c) + 0.375),
            v * np.sin(w * (2.0 * a + b - 2.0 * c) - 1.125),
            v * np.sin(w * (-2.0 * a + 2.0 * b - c) + 0.625),
        ]
    )


def borel_switch_vec(X: np.ndarray) -> np.ndarray:
    s0 = np.where(X[:, 0] >= 0.0, 1.0, -1.0)
    s1 = np.where(X[:, 1] >= 0.0, 1.0, -1.0)
    s2 = np.where(X[:, 2] >= 0.0, 1.0, -1.0)
    c = 1.2 / _ROOT3
    return np.column_stack([c * s1, -c * s0, c * s2])


def euler_single_path(b_fn, N: int, obs_map: Dict[int, int], rng: np.random.Generator) -> np.ndarray:
    dt = 1.0 / N
    sdt = math.sqrt(dt)
    x0 = x1 = x2 = 0.0
    gn = rng.standard_normal((N, 3))
    out = np.empty((len(obs_map), 3), dtype=np.float64)
    for step in range(1, N + 1):
        b0, b1, b2 = b_fn((x0, x1, x2))
        g = gn[step - 1]
        x0 += dt * b0 + sdt * float(g[0])
        x1 += dt * b1 + sdt * float(g[1])
        x2 += dt * b2 + sdt * float(g[2])
        if step in obs_map:
            pos = obs_map[step]
            out[pos, 0] = x0
            out[pos, 1] = x1
            out[pos, 2] = x2
    return out


def coarse_single_path(b_fn, N_coarse: int, obs_times: Sequence[float], rng: np.random.Generator) -> np.ndarray:
    x0 = x1 = x2 = 0.0
    out = np.empty((len(obs_times), 3), dtype=np.float64)
    prev = 0.0
    for idx, t_target in enumerate(obs_times):
        seg = t_target - prev
        prev = t_target
        n_sub = max(1, int(round(seg * N_coarse)))
        dt = seg / n_sub
        sdt = math.sqrt(dt)
        gn = rng.standard_normal((n_sub, 3))
        for j in range(n_sub):
            b0, b1, b2 = b_fn((x0, x1, x2))
            g = gn[j]
            x0 += dt * b0 + sdt * float(g[0])
            x1 += dt * b1 + sdt * float(g[1])
            x2 += dt * b2 + sdt * float(g[2])
        out[idx, 0] = x0
        out[idx, 1] = x1
        out[idx, 2] = x2
    return out


def euler_vec_batch(b_vec, N: int, obs_steps: Sequence[int], M: int, rng: np.random.Generator) -> np.ndarray:
    dt = 1.0 / N
    sdt = math.sqrt(dt)
    x = np.zeros((M, 3), dtype=np.float64)
    out = np.empty((M, len(obs_steps), 3), dtype=np.float64)
    obs_map = {s: i for i, s in enumerate(obs_steps)}
    for step in range(1, N + 1):
        x = x + dt * b_vec(x) + sdt * rng.standard_normal((M, 3))
        if step in obs_map:
            out[:, obs_map[step], :] = x
    return out


def time_single_slot(
    draw_fn: Callable[[np.random.Generator], np.ndarray],
    M_paths: int,
    seed: int,
    poison_leap: bool = False,
) -> Dict[str, object]:
    gc.collect()
    rng = np.random.default_rng(seed)
    poison = _PoisonLeap()
    orig_leap = ase._leap_mod
    if poison_leap:
        ase._leap_mod = poison
    try:
        _ = draw_fn(rng)  # 1-path warmup
        per_ms: List[float] = []
        w0 = time.perf_counter()
        c0 = time.process_time()
        for _ in range(M_paths):
            t0 = time.perf_counter()
            _ = draw_fn(rng)
            per_ms.append((time.perf_counter() - t0) * 1000.0)
        wall_s = time.perf_counter() - w0
        cpu_s = time.process_time() - c0
        return {
            "per_ms": per_ms,
            "wall_s": wall_s,
            "cpu_s": cpu_s,
            "cpu_wall": cpu_s / max(wall_s, 1e-12),
            "mean_ms": wall_s * 1000.0 / M_paths,
            "poison_leap_calls": len(poison.access_log) if poison_leap else 0,
        }
    finally:
        if poison_leap:
            ase._leap_mod = orig_leap


def time_vec_slot(b_vec, N: int, dates: Sequence[int], M_batch: int, seed: int) -> Dict[str, object]:
    gc.collect()
    rng = np.random.default_rng(seed)
    _ = euler_vec_batch(b_vec, N, dates, M_batch, rng)  # warmup
    w0 = time.perf_counter()
    c0 = time.process_time()
    _ = euler_vec_batch(b_vec, N, dates, M_batch, rng)
    wall_s = time.perf_counter() - w0
    cpu_s = time.process_time() - c0
    ms_p = wall_s * 1000.0 / M_batch
    return {
        "per_ms": [ms_p],
        "wall_s": wall_s,
        "cpu_s": cpu_s,
        "cpu_wall": cpu_s / max(wall_s, 1e-12),
        "mean_ms": ms_p,
        "poison_leap_calls": 0,
    }


def summarize_raw(rounds: List[Dict[str, object]], setup_ms: float) -> Dict[str, object]:
    all_ms = np.array([x for r in rounds for x in r["per_ms"]], dtype=np.float64)
    round_means = np.array([r["mean_ms"] for r in rounds], dtype=np.float64)
    cw = np.array([r["cpu_wall"] for r in rounds], dtype=np.float64)
    return {
        "setup_ms": round(setup_ms, 4),
        "n_samples": int(len(all_ms)),
        "mean_ms": round(float(round_means.mean()), 4),
        "round_cv_pct": round(float(round_means.std(ddof=1) / round_means.mean() * 100.0), 2),
        "median_ms": round(float(np.median(all_ms)), 4),
        "p10_ms": round(float(np.percentile(all_ms, 10)), 4),
        "p90_ms": round(float(np.percentile(all_ms, 90)), 4),
        "min_ms": round(float(all_ms.min()), 4),
        "max_ms": round(float(all_ms.max()), 4),
        "cpu_wall_mean": round(float(cw.mean()), 4),
        "poison_leap_calls": int(sum(r["poison_leap_calls"] for r in rounds)),
    }


def main() -> None:
    t_all = time.perf_counter()
    env_threads = {k: os.environ.get(k, "<unset>") for k in THREAD_ENV_KEYS}
    N = 2048
    R_ROUNDS = 5
    M_PER_ROUND = 16  # 80 paths total per single-path method

    m_rev, m_cre, m_orb = _blind.models[0], _blind.models[1], _blind.models[2]
    fields = [
        ("Revolve", m_rev.b, revolve_vec, m_rev.L, m_rev.H, m_rev.dates, 20267100),
        ("Creases", m_cre.b, None, m_cre.L, m_cre.H, m_cre.dates, 20267200),
        ("Orbit", m_orb.b, None, m_orb.L, m_orb.H, m_orb.dates, 20267300),
        ("BorelSwitch", borel_switch_single, borel_switch_vec, 1.2, math.inf, (512, 1024, 1536, 2048), 20267400),
    ]

    report: Dict[str, object] = {
        "env": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "thread_env": env_threads,
        },
        "protocol": {
            "N": N,
            "oracle_us": 0.0,
            "zero_wrapper_overhead": True,
            "zero_payoff_eval_overhead": True,
            "R_rounds": R_ROUNDS,
            "M_per_round": M_PER_ROUND,
        },
        "fields": {},
    }

    for fname, b_s, b_v, L, H, dates, sbase in fields:
        obs_map = {d: i for i, d in enumerate(dates)}
        obs_times = tuple(d / N for d in dates)
        methods: Dict[str, Tuple[Callable[[int], Dict[str, object]], float]] = {}

        # v7_stripped (leap poisoned)
        ts = time.perf_counter()
        sm_v7 = ase.AdaptiveSignedSeries3D(b_s, L, N, list(dates), m_target=0.045, direct_euler_cutoff=0)
        methods["v7_stripped"] = (
            lambda sd, s=sm_v7: time_single_slot(lambda rng: s.draw(rng), M_PER_ROUND, sd, poison_leap=True),
            (time.perf_counter() - ts) * 1000.0,
        )

        # v7_old_hybrid (ExactHybridSparseSampler3D)
        ts = time.perf_counter()
        sm_hyb = ase.ExactHybridSparseSampler3D(b_s, L, H, N, list(dates))
        methods["v7_old_hybrid"] = (
            lambda sd, s=sm_hyb: time_single_slot(lambda rng: s.draw(rng), M_PER_ROUND, sd, poison_leap=False),
            (time.perf_counter() - ts) * 1000.0,
        )

        # GeneralDim3 (leap poisoned)
        ts = time.perf_counter()
        sm_gd = ase.GeneralDimSignedSeries(b_s, d=3, L=L, N=N, obs_steps=list(dates), gamma_target=0.10)
        methods["GeneralDim3"] = (
            lambda sd, s=sm_gd: time_single_slot(lambda rng: s.draw(rng), M_PER_ROUND, sd, poison_leap=True),
            (time.perf_counter() - ts) * 1000.0,
        )

        # B4_rebuilt
        ts = time.perf_counter()
        sm_b4 = _rebuilt.setup(b_s, L, H, N, list(dates))
        methods["B4_rebuilt"] = (
            lambda sd, s=sm_b4: time_single_slot(lambda rng: s.draw(int(rng.integers(1, 2**31))), M_PER_ROUND, sd),
            (time.perf_counter() - ts) * 1000.0,
        )

        # original_legacy (guard strict float b@b > 1 boundary in original.py)
        ts = time.perf_counter()
        sm_orig = _original.setup(b_s, L * (1.0 + 1e-12), H, N, list(dates))
        methods["original_legacy"] = (
            lambda sd, s=sm_orig: time_single_slot(lambda rng: s.draw(int(rng.integers(1, 2**31))), max(8, M_PER_ROUND // 2), sd),
            (time.perf_counter() - ts) * 1000.0,
        )

        # B2_leap_c99 (H < inf only)
        if math.isfinite(H):
            ts = time.perf_counter()
            sm_b2 = _real_leap.setup(b_s, L, H, N, list(dates))
            methods["B2_leap_c99"] = (
                lambda sd, s=sm_b2: time_single_slot(lambda rng: s.draw(int(rng.integers(1, 2**31))), M_PER_ROUND * 4, sd),
                (time.perf_counter() - ts) * 1000.0,
            )

        # B1_euler_loop
        methods["B1_euler_loop"] = (
            lambda sd, b=b_s: time_single_slot(lambda rng: euler_single_path(b, N, obs_map, rng), M_PER_ROUND, sd),
            0.0,
        )

        # B1_euler_vec (where vectorized b_v defined)
        if b_v is not None:
            methods["B1_euler_vec_64"] = (
                lambda sd, bv=b_v: time_vec_slot(bv, N, dates, 64, sd),
                0.0,
            )
            methods["B1_euler_vec_512"] = (
                lambda sd, bv=b_v: time_vec_slot(bv, N, dates, 512, sd),
                0.0,
            )

        # Coarse_N16
        methods["Coarse_N16"] = (
            lambda sd, b=b_s: time_single_slot(lambda rng: coarse_single_path(b, 16, obs_times, rng), M_PER_ROUND * 8, sd),
            0.0,
        )

        order_rng = np.random.default_rng(sbase)
        m_names = list(methods.keys())
        rounds_by_m: Dict[str, List[Dict[str, object]]] = {m: [] for m in m_names}
        for r in range(R_ROUNDS):
            perm = list(order_rng.permutation(m_names))
            for idx, m in enumerate(perm):
                fn, _ = methods[m]
                rounds_by_m[m].append(fn(sbase + r * 100 + idx))

        summary = {m: summarize_raw(rounds_by_m[m], methods[m][1]) for m in m_names}
        report["fields"][fname] = {"L": L, "H": None if not math.isfinite(H) else H, "K": len(dates), "methods": summary}

        print(f"\n=== PURE RAW N=2048 (0us, zero-wrapper) | {fname} (L={L}, H={H}, K={len(dates)}) ===", flush=True)
        for m, sv in summary.items():
            print(
                f"  {m:16s}: mean={sv['mean_ms']:7.4f}ms med={sv['median_ms']:7.4f}ms "
                f"[p10={sv['p10_ms']:6.3f}, p90={sv['p90_ms']:6.3f}] CV={sv['round_cv_pct']:4.1f}% "
                f"setup={sv['setup_ms']:6.2f}ms cpu/wall={sv['cpu_wall_mean']:.3f} poison={sv['poison_leap_calls']}",
                flush=True,
            )

    report["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    out = _HERE / "audit_n2048_raw_wallclock_results.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out} ({report['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
