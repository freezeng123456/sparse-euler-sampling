# How many values buy an entire one-dimensional path?

With a known relative curvature bound H and N ≥ H ≥ 1, the worst-case expected number of function values has sharp order **min{H^(2/3), √N}**. This holds for the distribution of all positions in the clipped discrete walk on a circle at unit time. The sampler can generate its own randomness. Producing a specific simulation from a given random tape would change the problem.

[Derivation and algorithm](THEORY.md) · [Independent proof and counterexample](REVIEW.md) · [Plan](PLAN.md) · [Implementation](coins.py) · [Individual runs](results/runs.csv)

## The useful trick

A point within a small interval has almost the same move probability as the center. Express that probability as a random choice among a coarse value, several center-to-center corrections and a final exact correction. Each cell and direction now requires repeated tosses of the same unknown coin.

Generate those tosses in batches of doubling length. Every plausible coin assigns some common mass to each possible binary word. Draw from that common part without ever learning the parameter. On the exceptional branch, evaluate the parameter and select a word from the residual distribution. **Keep all unused bits of that word.** Revealing the coin and immediately drawing ordinary fresh bits would give the wrong conditional law.

A batch of length b typically needs to resolve a parameter with probability bounded by a constant times the interval radius times √b. Summing that cost across spatial scales leads to the exponent 2/3. On shorter grids the algorithm instead caches the values at all visited lattice sites. A discounted hitting-time argument bounds the expected number of such sites even though the step length need not divide the circumference.

## What the numerical results show

All entries count point evaluations, including the exact correction. The target was ψ(x)=exp(0.6 sin x), the start was 0.25 and H=1. Scalar uses the same mixture with batches of length one. The grid scale multiplies H^(2/3) before imposing the minimum cell count needed by the envelope. Each row averages 12 seeds except the last, which uses four. A dash means that setting was omitted.

| Steps | Direct cache | Scalar | Batches, scale 1 | Batches, scale 32 |
|---:|---:|---:|---:|---:|
| 256 | 18.08 | 158.00 | 158.33 | — |
| 1,024 | 39.50 | 207.67 | 213.33 | — |
| 4,096 | 71.83 | 374.00 | 342.00 | — |
| 16,384 | 122.00 | 550.67 | 406.67 | 155.67 |
| 65,536 | 247.42 | 733.33 | 474.00 | 206.00 |
| 262,144 | 444.25 | 1,026.00 | 507.00 | — |

The basic sampler lost to direct caching throughout this sweep. With a larger grid scale it won one measured comparison at 65,536 steps. This is a small sensitivity study, with no claim of an optimal tuning or speedup. At 16,384 steps, providing H=16 for the same target raised the scale-one batch average to 1,669.67. Even the constant target under H=16 used 1,639.67 calls. A sampler that must cover the full class cannot assume a constant target from the outset.

The [full run log](results/experiment.log) lists N, H, sine amplitude, method, scale, replicates and mean calls, cache entries, unrevealed batch starts and residual proposals. A rare residual can require many retries. The number of cache entries and the elapsed computation can be large even when the number of value calls is small.

## Reproduction

Use Python 3.9 or later and NumPy. The recorded runs used NumPy 1.26.4. Run from this directory with assertions enabled.

~~~sh
python3 -B checks.py
python3 -B audit.py
~~~

[checks.py](checks.py) checks the algebra and repeats selected cost trials. It also compares 1,024 simulated paths with an independent recursion for the joint endpoint and move count at 128 steps. The largest of four absolute standardized differences was 3.19 or less. This finite comparison is a diagnostic. The [rational audit](audit.py) independently verifies all 64 adaptive six-step schedules in a two-key example, three finite discounted walks and four high-curvature examples. See [implementation checks](results/checks.log) and [audit results](results/audit.log). Run [experiment.py](experiment.py) in a scratch copy to regenerate the individual trials.

~~~python
from math import exp, sin, sqrt, tau
from coins import sample
index, stats = sample(lambda x: exp(.6*sin(x)), 65536, 1, 9080,
                      method="batch", scale=32)
position = (.25 + sqrt(3/65536)*index) % tau
print(stats["calls"], position[-1])
~~~

Choose method "direct", "scalar", "batch" or "auto". Auto selects by the proved orders and validity range. It ignores finite-size constants. The proof uses real arithmetic. Floating-point evaluations, especially differences divided by very small mixture weights, are not certified. The result concerns the specified discrete law. For H larger than N the assumptions of the sharp theorem fail, and a sufficiently large finite H can require order N queries.
