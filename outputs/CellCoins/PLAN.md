# Can a sampler reuse an unknown transition probability?

## Target fixed before the main experiments

Take the one-dimensional torus of length 2π. The input is an integer N, a known bound H ≥ 1 on |ψ″|/ψ, and a start. The horizon is one. The output is the full discrete trajectory of the clipped reversible step, including holds. Randomness is free to change. Count every point evaluation of ψ, including those before step one.

Two bounds leave a gap. For sufficiently fine steps, disjoint changes force order H^(2/3) expected calls on the constant target. A whole-path rejection method costs order H. Test a spatial multilevel sampler aimed at closing the gap, including when N is arbitrarily large relative to H.

## Proposed resolution

1. Average out the auxiliary endpoint in a fixed direction. For N ≥ 128H the resulting probability has a known spatial Lipschitz bound of order H/√N.
2. Represent this probability as a mixture of a coarse Bernoulli mean, corrections at successive cell widths and an infrequent final exact correction. Each cell and direction has its own repeated mean.
3. Generate bits for a repeated mean in independent batches of doubling size. The lower envelope over the admissible interval is shared across all means. Query only on its complement. For batch size b and interval radius e the chance of a query is at most a constant times √b e. Keep the remainder of each opened batch.
4. Sum over adaptively visited cells using the number of visits and the number of possible keys. Balance the coarse grid cost M with H/√M.
5. Separately analyze direct caching on the lifted lattice for shorter discretizations. Establish where the existing lower bound matches, and try to break any extension to coarse steps.

## Failure checks

* Enumerate small ordered binary strings, including the first split with adaptive re-entry. A correct one-bit marginal is insufficient.
* Check transition envelopes and mixture identities independently of path sampling. Compare path summaries with a finite-state recursion for a nonconstant target.
* Charge the exact correction, discovery of both cell probabilities and the direct baseline. Record behavior on flat and varying targets. Compare with independent scalar thinning. Check sensitivity to a loose H and to the coarse grid size.
* Report measured work separately from the oracle theorem. Small exponents can hide large constants.
