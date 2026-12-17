"""Static & Dynamic Forensic Audit: Does the new algorithm depend on old routing or old modules?

Checks:
1. Static AST import & symbol-usage scan across `v7_experiments/adaptive_sparse_euler.py`
   and all benchmark/audit scripts in `v7_experiments/*.py`.
2. Scan of `outputs/` and `legacy/` for any pre-existing routing/dispatch logic.
3. Dynamic import-blocking & runtime call-graph verification:
   - Blocking `leap`: does `import adaptive_sparse_euler` fail at import time?
   - Blocking `doubling`: does `import adaptive_sparse_euler` fail at import time?
   - Stubbing `leap` with a sentinel raising RuntimeError on any attribute access:
     do `AdaptiveSignedSeries3D` and `GeneralDimSignedSeries` execute cleanly across
     N in {2048, 2^22, 2^36} and continuous SDE (N=None) with ZERO calls to `leap` or `rebuilt`?
   - Tracing `ExactHybridSparseSampler3D.route` across the full (N, H, dates) grid to
     quantify exact fraction of regimes delegated to old `leap.py` vs new `AdaptiveSignedSeries3D`.
4. Quantitative summary of where `ExactHybridSparseSampler3D` (hybrid router) vs
   standalone `AdaptiveSignedSeries3D` / `GeneralDimSignedSeries` are used across v7 benchmarks.
"""
from __future__ import annotations

import ast
import importlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
_REPL_DIR = _REPO_ROOT / "outputs" / "SparseReplication"


def scan_ast_file(path: Path) -> Dict[str, Any]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    imports: List[str] = []
    class_defs: List[str] = []
    symbol_refs: Dict[str, int] = {
        "ExactHybridSparseSampler3D": 0,
        "AdaptiveSignedSeries3D": 0,
        "GeneralDimSignedSeries": 0,
        "_leap_mod": 0,
        "leap": 0,
        "rebuilt": 0,
        "doubling": 0,
        "double_coin": 0,
        "shear": 0,
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                imports.append(f"{mod}.{alias.name}")
        elif isinstance(node, ast.ClassDef):
            class_defs.append(node.name)
        elif isinstance(node, ast.Name):
            if node.id in symbol_refs:
                symbol_refs[node.id] += 1
        elif isinstance(node, ast.Attribute):
            if node.attr in symbol_refs:
                symbol_refs[node.attr] += 1
    return {
        "file": path.name,
        "imports": sorted(set(imports)),
        "class_defs": class_defs,
        "symbol_refs": {k: v for k, v in symbol_refs.items() if v > 0},
    }


def scan_class_dependencies(path: Path) -> Dict[str, List[str]]:
    """For each class in adaptive_sparse_euler.py, list referenced external/old symbols."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    watch = {"_leap_mod", "leap", "double_coin", "_octets", "_walk", "rebuilt", "shear", "AdaptiveSignedSeries3D"}
    out: Dict[str, List[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            found = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id in watch:
                    found.add(sub.id)
                elif isinstance(sub, ast.Attribute) and sub.attr in watch:
                    found.add(sub.attr)
                elif isinstance(sub, ast.ImportFrom) and sub.module:
                    found.add(f"import_from:{sub.module}")
            out[node.name] = sorted(found)
    return out


def scan_old_routers() -> List[Dict[str, Any]]:
    """Search outputs/ and legacy/ for any router/dispatch/hybrid logic."""
    keywords = ("route", "router", "hybrid", "dispatch", "switch", "cutoff")
    hits: List[Dict[str, Any]] = []
    for sub in ("outputs", "legacy"):
        base = _REPO_ROOT / sub
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.py")):
            text = p.read_text(encoding="utf-8", errors="ignore")
            matched = []
            for lineno, line in enumerate(text.splitlines(), 1):
                low = line.lower()
                if any(k in low for k in keywords) and not line.strip().startswith("#"):
                    matched.append(f"L{lineno}: {line.strip()[:100]}")
            if matched:
                hits.append({
                    "path": str(p.relative_to(_REPO_ROOT)),
                    "match_count": len(matched),
                    "samples": matched[:5],
                })
    return hits


class _ModuleBlocker:
    def __init__(self, blocked: set[str]):
        self.blocked = blocked

    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in self.blocked:
            raise ImportError(f"Audit-blocked module: {fullname}")
        return None


class _PoisonModule:
    def __init__(self, name: str):
        self._name = name
        self.__name__ = name
        self.__spec__ = None
        self.access_log: List[str] = []

    def __getattr__(self, item: str):
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        self.access_log.append(item)
        raise RuntimeError(f"Forbidden access to legacy module `{self._name}.{item}`")


def test_import_isolation(block_mod: str) -> Dict[str, Any]:
    """Try importing adaptive_sparse_euler with `block_mod` completely blocked."""
    saved_mods = {k: sys.modules.pop(k) for k in list(sys.modules) if k in ("adaptive_sparse_euler", block_mod)}
    blocker = _ModuleBlocker({block_mod})
    sys.meta_path.insert(0, blocker)
    try:
        if str(_THIS_DIR) not in sys.path:
            sys.path.insert(0, str(_THIS_DIR))
        importlib.import_module("adaptive_sparse_euler")
        return {"blocked_module": block_mod, "import_succeeded": True, "error": None}
    except Exception as e:
        return {"blocked_module": block_mod, "import_succeeded": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        sys.meta_path.remove(blocker)
        sys.modules.pop("adaptive_sparse_euler", None)
        sys.modules.update(saved_mods)


def test_runtime_without_leap() -> Dict[str, Any]:
    """Run AdaptiveSignedSeries3D and GeneralDimSignedSeries with `leap` poisoned."""
    poison = _PoisonModule("leap")
    saved_leap = sys.modules.get("leap")
    saved_ase = sys.modules.pop("adaptive_sparse_euler", None)
    sys.modules["leap"] = poison  # type: ignore[assignment]
    try:
        if str(_THIS_DIR) not in sys.path:
            sys.path.insert(0, str(_THIS_DIR))
        ase = importlib.import_module("adaptive_sparse_euler")

        # 1. AdaptiveSignedSeries3D discrete N=2048, N=2^36, and continuous N=None
        def b3(x):
            return (0.5 * math.sin(x[1]), -0.4 * math.cos(x[2]), 0.3 * math.tanh(x[0]))

        s_2048 = ase.AdaptiveSignedSeries3D(b3, L=1.0, N=2048, obs_steps=[512, 1024, 2048])
        p_2048 = s_2048.draw(101)
        s_2e36 = ase.AdaptiveSignedSeries3D(b3, L=1.0, N=2**36, obs_steps=[2**34, 2**35, 2**36])
        p_2e36 = s_2e36.draw(102)
        s_cont = ase.AdaptiveSignedSeries3D(b3, L=1.0, N=None, obs_steps=[0.25, 0.5, 1.0])
        p_cont = s_cont.draw(103)

        # 2. GeneralDimSignedSeries d=10, N=2^20
        def b10(x):
            v = np.zeros_like(x)
            v[0] = 0.5 * math.tanh(float(x[1]))
            return v

        s_gd = ase.GeneralDimSignedSeries(b10, d=10, L=0.6, N=2**20, obs_steps=[2**19, 2**20])
        p_gd = s_gd.draw(104)

        # 3. ExactHybridSparseSampler3D with H=inf (should NOT touch leap)
        s_hyb_hinf = ase.ExactHybridSparseSampler3D(b3, L=1.0, H=None, N=2048, dates_2048=[512, 1024, 2048])
        p_hyb_hinf = s_hyb_hinf.draw(105)

        # 4. ExactHybridSparseSampler3D with H=1.5, N=2048 (SHOULD crash on poisoned leap!)
        hyb_hfin_error = None
        try:
            ase.ExactHybridSparseSampler3D(b3, L=1.0, H=1.5, N=2048, dates_2048=[512, 1024, 2048])
        except Exception as e:
            hyb_hfin_error = f"{type(e).__name__}: {e}"

        return {
            "AdaptiveSignedSeries3D_N2048_ok": p_2048.shape == (3, 3) and bool(np.isfinite(p_2048).all()),
            "AdaptiveSignedSeries3D_N2e36_ok": p_2e36.shape == (3, 3) and bool(np.isfinite(p_2e36).all()),
            "AdaptiveSignedSeries3D_cont_ok": p_cont.shape == (3, 3) and bool(np.isfinite(p_cont).all()),
            "GeneralDimSignedSeries_d10_ok": p_gd.shape == (2, 10) and bool(np.isfinite(p_gd).all()),
            "ExactHybrid_H_inf_N2048_route": s_hyb_hinf.route,
            "ExactHybrid_H_inf_N2048_ok": p_hyb_hinf.shape == (3, 3),
            "ExactHybrid_H_fin_N2048_error_when_leap_removed": hyb_hfin_error,
            "leap_access_log": poison.access_log,
        }
    finally:
        sys.modules.pop("adaptive_sparse_euler", None)
        if saved_leap is not None:
            sys.modules["leap"] = saved_leap
        else:
            sys.modules.pop("leap", None)
        if saved_ase is not None:
            sys.modules["adaptive_sparse_euler"] = saved_ase


def trace_hybrid_routing_matrix() -> List[Dict[str, Any]]:
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    if str(_REPL_DIR) not in sys.path:
        sys.path.insert(0, str(_REPL_DIR))
    import adaptive_sparse_euler as ase

    def b3(x):
        return (0.3 * math.sin(x[0]), 0.3 * math.cos(x[1]), 0.3 * math.tanh(x[2]))

    grid = [
        ("N=128, H=1.5, std_dates", 128, 1.5, [64, 128]),
        ("N=2048, H=1.5, std_dates", 2048, 1.5, [512, 1024, 2048]),
        ("N=2^22, H=1.5, std_dates", 2**22, 1.5, [512, 1024, 2048]),
        ("N=2^23, H=1.5, std_dates", 2**23, 1.5, [512, 1024, 2048]),
        ("N=2^24, H=1.5, std_dates", 2**24, 1.5, [512, 1024, 2048]),
        ("N=2^28, H=1.5, std_dates", 2**28, 1.5, [512, 1024, 2048]),
        ("N=2^36, H=1.5, std_dates", 2**36, 1.5, [512, 1024, 2048]),
        ("N=2048, H=inf, std_dates", 2048, float("inf"), [512, 1024, 2048]),
        ("N=2^22, H=None, std_dates", 2**22, None, [512, 1024, 2048]),
        ("N=3000 (non-2048x), H=1.5", 3000, 1.5, [1000, 2000, 3000]),
        ("N=2048, H=1.5, early_end", 2048, 1.5, [512, 1024]),
    ]
    rows = []
    for label, N, H, dates in grid:
        sm = ase.ExactHybridSparseSampler3D(b3, L=1.0, H=H, N=N, dates_2048=dates)
        rows.append({
            "case": label,
            "N": N,
            "H": None if H is None else ("inf" if math.isinf(H) else H),
            "route": sm.route,
            "delegates_to_legacy_leap": sm.route == "c_reflection_leap",
            "impl_class": type(sm._impl).__name__,
        })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    ase_path = _THIS_DIR / "adaptive_sparse_euler.py"

    all_v7_ast = [scan_ast_file(p) for p in sorted(_THIS_DIR.glob("*.py")) if p.name != Path(__file__).name]
    class_deps = scan_class_dependencies(ase_path)
    old_routers = scan_old_routers()

    iso_leap = test_import_isolation("leap")
    iso_doubling = test_import_isolation("doubling")
    runtime_no_leap = test_runtime_without_leap()
    routing_matrix = trace_hybrid_routing_matrix()

    # Summarize which v7 benchmark scripts actually invoke ExactHybridSparseSampler3D
    scripts_using_hybrid = [
        x["file"] for x in all_v7_ast
        if x["symbol_refs"].get("ExactHybridSparseSampler3D", 0) > 0 and x["file"] != "adaptive_sparse_euler.py"
    ]
    scripts_using_pure_3d = [
        x["file"] for x in all_v7_ast
        if x["symbol_refs"].get("AdaptiveSignedSeries3D", 0) > 0 and x["file"] != "adaptive_sparse_euler.py"
    ]
    scripts_using_general_dim = [
        x["file"] for x in all_v7_ast
        if x["symbol_refs"].get("GeneralDimSignedSeries", 0) > 0 and x["file"] != "adaptive_sparse_euler.py"
    ]

    report = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "adaptive_sparse_euler_class_deps": class_deps,
        "import_isolation_tests": {
            "block_leap": iso_leap,
            "block_doubling": iso_doubling,
        },
        "runtime_without_leap": runtime_no_leap,
        "exact_hybrid_routing_matrix": routing_matrix,
        "v7_script_usage_summary": {
            "scripts_using_ExactHybridSparseSampler3D": scripts_using_hybrid,
            "scripts_using_AdaptiveSignedSeries3D": scripts_using_pure_3d,
            "scripts_using_GeneralDimSignedSeries": scripts_using_general_dim,
        },
        "old_repo_router_scan": old_routers,
        "all_v7_ast": all_v7_ast,
    }

    out_path = _THIS_DIR / "audit_routing_dependency_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== CLASS DEPENDENCIES in adaptive_sparse_euler.py ===")
    for cls, deps in class_deps.items():
        print(f"  {cls}: {deps}")
    print("\n=== IMPORT ISOLATION TESTS ===")
    print(f"  Block `leap`    : ok={iso_leap['import_succeeded']} | err={iso_leap['error']}")
    print(f"  Block `doubling`: ok={iso_doubling['import_succeeded']} | err={iso_doubling['error']}")
    print("\n=== RUNTIME WITHOUT `leap` (Poisoned Stub) ===")
    for k, v in runtime_no_leap.items():
        print(f"  {k}: {v}")
    print("\n=== ExactHybridSparseSampler3D ROUTING MATRIX ===")
    for r in routing_matrix:
        print(f"  {r['case']:28s} -> route={r['route']:22s} legacy_leap={r['delegates_to_legacy_leap']} ({r['impl_class']})")
    print("\n=== V7 SCRIPTS USING HYBRID ROUTER vs PURE ENGINES ===")
    print(f"  ExactHybridSparseSampler3D ({len(scripts_using_hybrid)}): {scripts_using_hybrid}")
    print(f"  AdaptiveSignedSeries3D     ({len(scripts_using_pure_3d)}): {scripts_using_pure_3d}")
    print(f"  GeneralDimSignedSeries     ({len(scripts_using_general_dim)}): {scripts_using_general_dim}")
    print(f"\n=== OLD REPO ROUTER SCAN ({len(old_routers)} files with keyword hits) ===")
    for h in old_routers:
        print(f"  {h['path']} ({h['match_count']} hits): {h['samples'][:2]}")
    print(f"\nSaved to {out_path} in {report['elapsed_s']}s")


if __name__ == "__main__":
    main()
