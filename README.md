# Sampling an Euler chain at sparse observation times

Given a bounded drift and a list of dates, can we sample just the requested states without evaluating the drift at every step? This research prototype combines Gaussian transitions between randomly selected drift evaluations. The [discrete argument](outputs/SparseDates/discrete.md) concerns the joint Euler law under ideal arithmetic. The expected work bound keeps dimension, drift bound, horizon and observation schedule fixed while refining the Euler mesh.

## Results on three unseen drifts

Each method drew 24 paths per field on a three-dimensional unit-horizon chain of 2³⁶ steps. Each call returns a whole drift vector. Ratios divide the reflection sampler mean by the rebuilt sampler mean.

| Field | Requested dates | Rebuilt calls | Reflection calls | Wall-time ratio |
|---|---:|---:|---:|---:|
| Revolve | 7 | 350 | 54,427 | 27.4× |
| Creases | 12 | 447 | 64,693 | 24.8× |
| Orbit | 7 | 486 | 57,023 | 19.9× |

The simpler control won on all three fields at 2,048 steps. A specialized control also won on a shear with known structure. The results depend on the machine and law being sampled. Measurements for the continuous diffusion are separate. Statistical checks cannot establish exactness.

[Replication and caveats](outputs/SparseReplication/README.md) · [Protocol](outputs/SparseReplication/LOCK.md) · [Implementation](outputs/SparseReplication/rebuilt.py) · [Reflection control](outputs/SparseReplication/leap.py) · [Raw runs](outputs/SparseReplication/runs.csv) · [Finite precision](outputs/SparseReplication/audit/numerics.md)

## Verify the reported comparisons

Run this read-only check from the repository root with Python 3.9 or later. It checks the protocol hashes and recomputes the main ratios from the saved paths’ timing records.

```sh
python3 verify_results.py
```

For full numerical runs, use a separate copy with NumPy and a C/C++ compiler. Follow the reproduction section in the [replication notes](outputs/SparseReplication/README.md). Keep the adjacent supporting directories. The harness writes new files and expects its run destinations to be empty. The historical controls and early drafts remain available so that changes in implementation are visible.

AI-assisted research draft, 13 December 2026. The proofs and computational claims have undergone internal checks. External peer review and publication priority remain open.
