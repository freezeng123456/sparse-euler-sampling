# Sampling a diffusion from its drift

For unit noise in dimension at least three, let the bounded vector drift have common Hölder exponent \(0<\alpha<1\). At N equally spaced dates on the unit horizon, our [query-complexity derivation](THEOREM.md) gives matching worst-case expected costs
\[
 \Theta\!\left(\min\{N^{(1-\alpha)/2},\ \varepsilon^{-(1-\alpha)/\alpha}\}\right)
\]
for joint total variation error \(\varepsilon\) sufficiently small, with the first term alone for exact observations. It covers general vector point queries, and separately a scalar value oracle for the potential of a gradient drift. At a Lipschitz drift, exact general vector access costs logarithmically many queries. A supplied scalar potential brings this to constant order. There are separate provisional [lower](critical-plane.md) and [upper](critical-plane-upper.md) arguments in the plane with a gap. These are analytical results under ideal arithmetic. No publication priority is claimed.

**Benchmark scope.** We implemented the [Gaussian tree](TREE.md) for the Euler branch. The [analytical exact step](leaf.md) for the original SDE has much larger constants. Both implementations in this experiment sample the same Euler law in ideal arithmetic. The continuous SDE and the Euler output have different laws. The [subsequent experiment](../SparseDates/README.md) implements a different exact transition for widely separated dates.

## Matched results

The inputs are two [rotated shear fields](unseen.md) with half-Hölder certificates. The first has intersecting square-root cusps. The second is a smooth localized frequency mixture. Only the [structured comparator](structured.md) received the rotation and the promise of shear dependence. All other arms received only b, L and H. All methods use fresh paths. Reported timing means in milliseconds include setup. Each row gives total scalar normal and uniform draws including discarded batches. Each drift call returns the full three-vector. The independent reference makes one such call in setup. Other methods make none in setup.

| Job | Field | Method | Drift calls | Normals | Uniforms | Setup wall | Total wall | Total CPU |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Full | Cusps | Tree | 7,128 | 12,653,973 | 84,303 | 0.101 | 116.42 | 116.32 |
| Full | Cusps | Reference | 1,864 | 12,678,157 | 36,640 | 0.070 | 82.88 | 82.86 |
| Full | Mixture | Tree | 6,995 | 12,652,250 | 82,105 | 0.065 | 135.26 | 131.75 |
| Full | Mixture | Reference | 1,820 | 12,661,398 | 30,193 | 0.092 | 87.46 | 87.44 |
| Sparse | Cusps | Tree | 98,443 | 2,220,298 | 2,840,058 | 0.027 | 483.09 | 482.77 |
| Sparse | Cusps | Reference | 90,673 | 11,927,552 | 4,587,520 | 0.044 | 605.68 | 605.43 |
| Sparse | Cusps | Structured | 20.2 | 87.8 | 117.2 | 0.155 | 0.456 | 0.456 |
| Sparse | Mixture | Tree | 95,081 | 2,133,457 | 2,727,117 | 0.030 | 572.44 | 567.31 |
| Sparse | Mixture | Reference | 88,598 | 9,371,648 | 3,604,480 | 0.045 | 657.74 | 651.14 |
| Sparse | Mixture | Structured | 18.4 | 86.1 | 108.7 | 0.105 | 0.419 | 0.419 |

Full returns all \(2^{22}\) dates, 24 paths per field and method. Sparse returns 16 snapshots from \(2^{36}\) steps, 16 paths per field and method. These are distinct output tasks. The [independent reference](reference.md) wins the call comparison in both. It also has lower elapsed time for full output. The tree saves 13–20% on sparse elapsed time while using more drift calls. With the extra structural promise, the direct sampler is decisively cheaper. The one-time build costs excluded above were 2.128 s for the tree, 0.386 s for the sparse reference, and 0.746 s for both components of the full reference.

The path TV bounds against the SDE are 0.05187 and 0.04794 for full and 0.00459 and 0.00424 for sparse, rounded upward. They cover ideal Euler discretization. No corresponding TV guarantee applies to binary64 outputs. Diagnostic drift calls were 1,040 per full path and 16 per sparse path, charged separately. All 68 standardized means were within 2.85 null standard errors using the conservative bounds in the [protocol](LOCK.md). The diagnostics have limited power.

[Question](BRIEF.md) · [Code](sparse.cpp) · [Python entry](sparse.py) · [Benchmark](benchmark.py) · [Per-path records](runs.csv) · [Means and standard errors](results.log) · [Method hashes](FREEZE.sha256) · [Evaluation hashes](EVALUATION.sha256). Reproduction requires NumPy and C/C++ compilers, and a clean copy without runs.csv.
