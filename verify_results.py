"""Recompute the primary sparse-date comparisons from the frozen measurements."""
from pathlib import Path
import csv, hashlib, math, statistics

base = Path(__file__).resolve().parent / "outputs/SparseReplication"
for manifest in ("FREEZE.sha256", "seal.sha256"):
    for line in (base / manifest).read_text().splitlines():
        sha, path = line.split(maxsplit=1)
        assert hashlib.sha256((base / path).read_bytes()).hexdigest() == sha, path
with (base / "runs.csv").open() as fh:
    data = list(csv.DictReader(fh))
with (base / "ratios.csv").open() as fh:
    ratios = list(csv.DictReader(fh))
assert len(data) == 4192
for field, name in enumerate(("Revolve", "Creases", "Orbit"), 1):
    for n in (2**11, 2**22, 2**28, 2**36):
        def match(r):
            return int(r["N"]) == n and int(r["field"]) == field
        reference, = [r for r in ratios if match(r) and r["other"] == "leap"]
        def mean(arm, key):
            a = [float(r[key]) for r in data if match(r) and r["name"] == arm]
            assert len(a) == (24 if n == 2**36 else 16)
            return statistics.fmean(a)
        results = []
        for key in ("calls", "wall_ms"):
            ratio = mean("leap", key) / mean("rebuilt", key)
            assert math.isclose(ratio, float(reference[key + "_ratio"]), rel_tol=1e-10)
            results.append(f"{key}: {ratio:.4g}x")
        print(name, n, *results)
