# Sparse observations of the existing dyadic tree

## Claim and access

The sampler returns the joint law of \((X_{Nt_i/2048})_i\) for strictly increasing integer ticks in \([1,2048]\) ending at 2048. Here \(2048\le N\le 2^{36}\) is dyadic and
\[
 X_0=0,\qquad X_{j+1}=X_j+b(X_j)/N+Z_j/\sqrt N,
 \qquad Z_j\stackrel{\text{iid}}{\sim}\mathcal N(0,I_3).
\]
The only drift access is a pointwise vector call. Positive finite bounds \(L,H\) certify \(\|b(x)\|\le L\) and \(\|b(x)-b(y)\|\le H\|x-y\|^\alpha\), with \(\alpha=1/2\) by default. The claim uses ideal independent draws and real arithmetic. It addresses the finite Euler chain. No continuous-time accuracy claim follows from the test.

## Conditioning proof

All pre-acceptance operations agree with the [existing tree derivation](../../../outputs/HolderDrift/TREE.md). In particular the prior rule starts with 16 blocks and doubles until its tilt bound passes. Observation dates do not influence this choice. Write \(q_j\) for half a level-j node's duration. A standard-normal contrast \(G\) under the constant-drift reference would give midpoint
\[
 M=(X_{\rm left}+X_{\rm right})/2+\sqrt{q_j/2}\,G.
\]
The root increment and internal contrasts are independent under that reference. In a subtree with fixed root increment, the proposal multiplies its density by the exponential of the sum of its internal quadratic majorants \(D\). Conditional on the full coordinates, emptiness multiplies it again by \(\exp(-2\sum D)\) times a constant from the leaf triggers. For children with normalized increments \((P\pm G)/\sqrt2\), the sum of squared child norms is \(\|P\|^2+\|G\|^2\). Induction over levels therefore diagonalizes \(\sum D\), giving coefficient \(B_j/2\) on every level-j contrast's squared norm as in the existing tree. Thus, conditional on emptiness, all these contrasts are independent with laws
\[
 G_j\sim\mathcal N\bigl(0,I_3/(1+B_j)\bigr).
\]
A missing midpoint belongs to a maximal empty subtree. All its ancestors outside that subtree have already revealed their contrasts. Ancestor tests, sibling tests and later blocks can inspect the subtree's fixed endpoints, but have no dependence on its unrevealed contrasts given those endpoints and emptiness. Accepted proposals consequently retain this conditional distribution. The drift cancels from each midpoint formula.

For each block containing requested interior ticks, retain both endpoints and all accepted revealed midpoints on the tick lattice. The width of such a block is a power of two in ticks. Any split finer than one tick cannot be an ancestor required for a tick, and is discarded after its acceptance work. Descend from these retained endpoints to a requested tick, sampling a midpoint with the displayed variance only if absent, caching it for all later dates. This exactly projects a full conditional completion because each needed contrast is drawn once, and all others integrate to one. Blocks at or finer than one tick and schedules consisting solely of block ends need no completion. The proposal RNG runs to completion before any extra normal draws, so a fixed seed preserves all previous block endpoints and proposal work. Changing the schedule need not preserve the same seed's interior coordinates.

## Accounting and checks

Compile separately with `tree._native()`. Python setup checks the dates and creates the callback without drift queries. Per-draw native preparation, block retries, radial retries and all final fills are charged to the draw. Each filled midpoint adds exactly three scalar normals and zero drift calls. The maximum depth of completion is seven. For \(k<2048\) blocks and \(m\) observations, there are at most \(\min(2048-k,m\log_2(2048/k))\) newly drawn contrasts. The code lazily allocates a 2049-entry tick cache when a block first needs interior dates. No array scales with the full step count. The `native_bytes` counter covers the engine and final vector capacities, excluding stack frames, Python, array buffers, allocator overhead and temporary reallocations. `attempts` counts all block proposals. `rejections` and `retries` both equal attempts minus blocks on successful draws. Radial retries are separately recorded. Normals and uniforms count scalar variates, excluding random words internal to the normal generator.

[Validation](validation.log) includes legacy seeded projections, full-tree replay and an analytic constant-drift increment check. The replay uses the unchanged dense sampler's actual retained knots, conditional scales and subsequent normal stream. A separate low-bit parent recursion reconstructs expected date values. The constant-drift check uses 8,192 independent seeds and 15 uneven dates. These tests check implementation consistency and moments. They do not bound total variation for floating-point draws. The code uses binary64, a pseudorandom stream and the original bound checks. In particular an underestimated Hölder bound is not reliably detectable, extreme parameter scales may underflow, and nearly equal score and cap can cause a numerical exception. The tests do not claim coverage of every exceptional branch.

Run locally from this directory with

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 ../../venv/bin/python validate.py
shasum -a 256 -c FREEZE.sha256
```

A separate [leaf rejection diagnostic](rare_leaf.py) checks a branch that has zero rejection probability for a constant drift. Its single analytic test field is \(b(x)=2(\sin 8x_2,\sin 8x_3,\sin 8x_1)\). The [log](rare_leaf.log) records 113 leaf rejections on 93 of 256 seeds. For every seed with such a rejection, the legacy endpoints and counters matched exactly. This supplementary check leaves the frozen sampler and main validation unchanged.
