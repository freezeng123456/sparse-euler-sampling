# Independent transition implementation

This implementation uses only the supplied signed-bridge and doubling-walk mathematics. No earlier sampler, candidate fields, timing results or comparison data informed the implementation. Requires Python and NumPy, plus the separately authored `doubling.py` next to `rebuilt.py`.

```python
import rebuilt
s = rebuilt.setup(lambda x: (0., 0., 1.), 1., None, None, (384, 1536, 2048))
path = s.draw(42)
cost = s.last
both = s.accept(3, (1., 0., 0.))
second = s.accept(4, (1., 0., 0.), stage=2)
w = s.residual(5, (1., 0., 0.), 7)
```

The oracle receives a length-three array at each point and returns three finite drift coordinates. Supply its Euclidean norm upper bound as the second argument in [0,2]. A zero bound means the zero drift, sampled as Brownian motion with no queries. The third argument is unused. `N=None` selects unit-covariance diffusion and `N=k*2048` selects the finite Euler chain with a supported maximum of N = 2^52 to bound grid-index arithmetic. Dates are strictly increasing integer ticks ending at 2048. The output has shape (number of dates, 3). The state starts at zero, advances by each accepted tick, and appears in the requested rows only. In particular, changing the dates with a fixed integer seed leaves common observations unchanged.

`accept(seed,z,x=(0.,0.,0.),*,stage=1)` tests one specified standardized increment with no retries. Its ideal probability is F divided by the Gaussian proposal envelope, or F/H for stage 2. `residual(seed,z,n,x=(0.,0.,0.))` returns Y_n/B_n for a forced positive order using all legal oracle factors. A zero bound has no residual law. Each draw or forced test replaces `last` and uses NumPy's default_rng with the supplied seed. A NumPy Generator may also be supplied to continue one stream. Use separate sampler instances for concurrent tasks.

## Implementation decisions

At every tick m is the supplied norm bound times sqrt(1/2048). The tangent at squared radius three has a 2e-14 increment to its log intercept. Proposals are prepared in blocks exactly as large as the remaining number of ticks. Every candidate in each block is consumed. Since time and state do not affect the envelope, proposals are independent even when the drift couples coordinates. A single uniform scaled to the envelope is partitioned into first rejection, direct acceptance (interval length 2−H when positive), and the remaining test. The latter test uses fresh randomness.

The residual order inverts successive masses after removing C. At order one, the final Dirichlet fraction has CDF sqrt(a), and the projected normal uses the unit vector (sqrt(s₁), −sqrt(s₀)). In Euler, the order-one weight D uses its conditional mean given the rounded gap. Higher orders use the stated chi-square construction and full normal projection including the first gap, also when that gap is zero. Euler differences use expm1. Illegal tuples give zero. After dividing each factor by the norm bound, the remaining coefficient is

```
D exp(−R²/(2τ)−c−βτ) [σ³/(λ sqrt(τ))]^n A(n)
A(2l) = 1
A(2l+1) = product_{j=1}^l [ j/(j+1/2) ]
```

Orders above one accumulate logarithms and a separate sign. Before each query the known absolute bounds on unresolved factors certify a comparison if the absolute threshold is larger than the remaining possible magnitude. A zero substitute in that event gives the same decision in ideal arithmetic. In the factory, an input success is equivalent to 2HU/B−1 ≤ −W. A threshold above one gives immediate failure. Otherwise the same early bound applies. The factory gap uses the refined π sqrt(3)/2 lower bound, with 1e-12 subtracted in log space as a rounding precaution.

## Accounting

* `attempts` includes retries. `rejections` includes `first_reject`. A completed draw has attempts minus rejections equal to 2048. `direct` counts direct passes.
* `calls` counts vector drift evaluations. `orders`, `order_sum`, `max_order` and `order_hist` include selected illegal and early-return orders. `illegal` counts incompatible Euler orders or tuples. `early` records query-saving shortcuts on legal orders.
* `factories` counts invocations, `factory_accepts` counts transitions that pass after complementing the factory output, and `factory_inputs` counts input-coin requests including `factory_skips` that fail without selecting an order.
* `normals` and `uniforms` count requested scalar variates, including proposal blocks and bridge construction. `bytes_count` separately counts all random bytes requested by the doubling module, including unused portions. These are API-level charges, excluding hidden draws inside the random generator.
* Only the current block, requested observations, order histogram, active bridge and current factory state are retained. No grid sized by N is allocated. Time, interpreter allocation, peak memory, oracle setup and external costs should be measured by the caller.

## Scope and tests

The mathematical exactness statement assumes exact arithmetic and independent continuous variates. This executable uses binary64 and a pseudorandom generator. It provides no interval enclosure, total variation error certificate, or guarantee for drift discontinuities sensitive to rounding. The order CDF tail, floating-point comparisons, and underflow in very small factors are sensitive cases. Gross violations of the norm or signed envelope beyond a relative 1e-12 tolerance, nonfinite queried drift, invalid proposal envelopes, exhausted order mass and certain underflows raise errors. Extreme forced endpoints may be unrepresentable or cause a very long walk. Guards abort the draw when precision is insufficient. They never silently reject, resample or cap the walk. Thus the binary64 executable is a partial implementation on the full mathematical support.

The initial implementation was checked using `test_rebuilt.py`. Raw pre-fix results in `test_rebuilt.log` record absolute standardized discrepancies of at most 1.86 across 12 order tests and 1.10 across nine acceptance tests. Across three joint-law checks with 256 paths each, the largest discrepancy was 3.47 standard errors, obtained by taking the maximum over all increment pairs. Constant drift b gives F = exp(e−d/2) with e = sqrt(t) z·b and d = t |b|². Diffusion order n is the nth power-series coefficient of exp(ue−u²d/2). For Euler the coefficient equals binomial(k,n) times the nth forward difference of exp(je/k−j²d/(2k²)) at j=0, computed in decimal arithmetic. These formulas supply independent targets for forced signed orders. The tests also compare a literal matrix projection and gamma-function implementation with the recurrence, replay signed comparisons with and without early returns, force the factory branch, and check the means and covariance of standardized independent Gaussian increments. Numeric rows in the log end with observed value, target, standard error and standardized discrepancy. The six-standard-error guard is only a smoke test.

## Precision review before exposure to new fields

Version 1, preserved as `rebuilt_v1.py`, fixed two deterministic failures. Its raw replay and regression checks are in `test_precision.log` from `test_precision.py`.

* At M = 2 and order-selection uniform 1−2⁻⁵³, subtracting binary64 masses exhausted the recurrence at Euler radius 5.11 and diffusion radius 5.69. On exhaustion only, the fallback repeats the inversion with 80-digit Decimal arithmetic using the same sampled uniform and binary64 q and v. Both examples return order 23. Ordinary near-boundary decisions still use binary64 and the fallback is not an exact real-arithmetic certificate.
* At k = 32 and U = 141854522913006/2⁵³ the rounded square of 1−U led to gap 31, although its exact dyadic square gives gap 32. This changes whether the oracle is evaluated at the initial state. Order one now uses integer numerator and denominator arithmetic for the ceiling. Higher orders compute all ceilings from exact integer squares of the dyadics returned by the normal generator. This selects the correct cells for those generated variates. Subsequent weights and positions still use binary64.

Version 2, `rebuilt.py`, changes only the walk input guard. With b = 0 and supplied M = 2, extreme forced proposals such as diffusion radius 80 or Euler k = 32 radius 50 cause binary64 rounding to erase the unit offset in 1+B. Before entering the walk, 1+B equal to B or a gap at most 2⁻⁵² now raises FloatingPointError. These tests omit the first screen to reach the affected branch. See `test_guard.py` and `test_guard.log`. A failure is explicit and prevents a law claim at those radii. Retrying externally after such an error would condition on success and requires a separate bias analysis.

The version 1 SHA-256 digest is `bae1c9d48de0fe6048b0af9237ca89e19a25f0c0dd55592a2dece504991c6cb7`. The version 2 digest is `b1c7d42a6914a066111d90a0d9e05e0dd220c99cf04df852e913789b6513ff8c`.
