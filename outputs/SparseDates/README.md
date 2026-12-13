# Sampling across billions of unobserved steps

**On a previously unseen coupled drift, the endpoint sampler needed about 315 vector evaluations for 16 observations of a \(2^{36}\)-step Euler chain.** The strongest measured general comparator by calls needed 98,942. Both sample the same discrete joint law with ideal arithmetic. Mean elapsed time fell from 1.78 s to 92 ms. This is one held-out field, and timing on the shared host varied substantially.

## Why the gap length disappears

Suppose \(dX=dW+b(X)\,dt\) and a known bound \(|b|\le L\) is available. A query returns the vector at one chosen point. Replace each Euler kernel by the sum of a Gaussian and its drift-induced change. Between successive changes, all intervening Gaussian transitions compose into a single Gaussian. Random gaps determine which drift values to query. Rounding upward bounds the weights even when the gap contains just one step. A positive acceptance procedure turns the resulting signed series into a probability law.

The [endpoint proof](discrete.md) gives expected query and elementary-operation bounds independent of how many Euler steps separate requested dates, at fixed dimension, drift bound and time. It also gives the sharp first-order minimax cost for one short interval with m steps and \(\beta=L\sqrt t\) tending to zero,
\[
 E|G|\,\beta m^{-1/2}\sum_{j=1}^m j^{-1/2}+O_d(\beta^2),
 \qquad G\sim N(0,I_d).
\]
The [independent proof](review.md) bounds the probability of needing a query from below at every \(\beta\). The short-time sign correction in the theoretical construction is separate from the implemented sampler. The result concerns sampling a new law. It does not recover a particular realization of the omitted noise.

The [practical derivation](practical.md) covers both the continuous SDE and the exact Euler endpoint. In dimension three with \(L\le2\) it bounds expected calls by 686 for the diffusion and 984 for the chain, over all 16 outputs. The Euler step count must be a multiple of 2,048 in this implementation. No Hölder certificate, potential, Jacobian, gradient structure or special decomposition is used. In [endpoint.py](endpoint.py) call setup(b, L, H, N).draw(seed), with H unused and N equal to None for the continuous law. Each draw starts at zero and returns a 16 by 3 array excluding time zero.

## Matched comparison

The [sealed three-dimensional field](blind.md) is tangent to spheres and has a square-root singularity in its regularity at the origin. It couples all coordinates. The two older algorithms also received its half-Hölder bound. The independent comparator uses [a common Gaussian component and lazy reflection](../HolderDrift/reference.md). The second uses [Gaussian contrasts on a dyadic tree](../HolderDrift/TREE.md). Time is in milliseconds per path including setup and rejected attempts. Each arm used 32 fresh paths. Setup includes one drift call for the independent method and zero for the others. These are the only coefficient queries.

| Target and sampler | Mean drift calls ± SE | Scalar normals | Uniforms | Setup wall | Mean wall ± SE | Mean CPU |
|---|---:|---:|---:|---:|---:|---:|
| Euler, endpoint | 314.9 ± 3.6 | 9,902 | 4,324 | 0.064 | 91.7 ± 14.7 | 74.1 |
| Euler, independent | 98,942 ± 69 | 5,963,776 | 2,293,760 | 0.071 | 1,784 ± 257 | 1,116.4 |
| Euler, tree | 113,462 ± 113 | 2,608,303 | 3,344,505 | 0.174 | 1,816 ± 324 | 1,023.4 |
| Continuous, endpoint | 315.5 ± 3.0 | 8,893 | 3,839 | 0.031 | 124.6 ± 37.8 | 77.2 |

For matched Euler laws the independent sampler used 314 times the calls. Ratios of mean CPU times were 15.1 and 13.8. Median elapsed times were 65.6, 1,144 and 1,066 ms for the three Euler methods in table order. Separate one-time native compilation took 1.326 s for the independent sampler and 3.149 s for the tree. The endpoint code required no compilation step.

**The continuous row has a different target.** There was no independent exact continuous sampler in this test. A [field-specific argument after unsealing](comparison-review.md) bounds the two ideal joint laws' TV difference by 0.00001320, even before projection to the 16 dates. That calculation does not account for finite-precision errors. Across eight statistics per comparison, the largest difference from the Euler endpoint arm was 1.46 estimated standard errors. The diagnostic drift scores in the endpoint and independent Euler arms averaged 0.449 and 0.254, with standard errors 0.134 and 0.110. Numerical agreement cannot prove exactness. The protocol charges 16 extra drift calls for diagnostics outside the timings.

Two previously visible shear inputs were used for transfer only. In 16 paths apiece, the Euler endpoint sampler averaged 644 and 505 calls. The continuous sampler averaged 645 and 513. The [earlier methods with a certified shear frame](../HolderDrift/README.md) averaged just 20 and 18 calls. Their extra promise matters. Directly exploiting it is preferable when available.

## Checks and limitations

The analytic pilot tests orders one through three and a rare long displacement in each model. It exercises the untruncated Bernoulli factory even though the held-out field never triggered that branch. On the first transfer input it consumed 48 extra random bytes per Euler trajectory on average. The code uses a projected-normal isometry, integrates the single-insertion rounding weight, takes a tangent at squared radius three, and uses the sharper Jensen margin in [the discrete proof](discrete.md). A reviewer found an ulp-sized tangent violation before locking. The log majorant was raised by \(10^{-13}\). Strict support checks can still fail at finite precision. Arbitrarily large random orders and counters are unit-cost in the ideal analysis.

[Brief](BRIEF.md) · [Locked protocol](LOCK.md) · [Pilot](pilot.log) · [Harness](benchmark.py) · [Detailed results](runs.csv) · [Standard errors](results.log) · [Pretest hashes](FREEZE.sha256) · [Evaluation hashes](EVALUATION.sha256). Run in a fresh copy without runs.csv, preserving the sibling HolderDrift directory for the comparators.

This work uses established ideas from [probabilistic parametrix methods](https://arxiv.org/abs/1510.06909), [diffusions and Markov chains](https://www.numdam.org/articles/10.1051/ps/2016028/) and [recent exact multivariate simulation](https://arxiv.org/abs/2610.11330). The bounds and implementation above are research results from this project. Priority remains unestablished.
