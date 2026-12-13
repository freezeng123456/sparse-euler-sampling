# How much does a sparse diffusion observation cost?

**Question**  Can a sampler skip a long Euler chain between observation dates for an arbitrary bounded, possibly nonconservative drift? Can it also reach the true diffusion?

**Assumptions**  Query only b(x) with a supplied norm bound. The number of grid steps is known. Use real arithmetic, independent draws and constant-time operations on indices. No drift derivatives, regularity constant or shear frame are required.

**Evidence**  Finite products of transition differences give an exact mesh-independent algorithm. Rounding random gaps upward bounds every term. A continuous-time expansion uses the same bridge and a different score. The analytic pilot checks the first three terms and the rare Bernoulli factory against constant-drift formulas.

**Obstacle**  A signed series needs a genuine nonnegative acceptance probability on long jumps. Sharing randomness between factors or ignoring negative weights can bias the law. Theoretical work counts omit bit precision.

**Test**  Freeze the endpoint code before unsealing a coupled three-dimensional field with no supplied projection. Compare 16 dates of a 2³⁶-step chain to independent Gaussian minorization and the dyadic tree. Separately run the continuous sampler. Verify radial moments, drift-sensitive statistics and all query and timing costs. Reuse prior baselines on two known shear fields for transfer checks only.
