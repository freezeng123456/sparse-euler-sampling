# Independent audit of SparseReplication

I inspected the existing source, manifests, records and paths. I generated no new sampler outcomes. The evidence supports a large reduction against the reflection sampler on these long Euler chains. The earlier 314× call ratio does not transfer to the three new coupled fields. The size of the wall-time advantage depends on the implementation. A certified shear, a constant drift and short chains all favor older controls.

## Integrity and target

Both manifests in `outputs/SparseReplication` verify. The digest of `seal.sha256` equals the field commitment in `LOCK.md`. The previous comparator source files verify against their own manifests. The sole source change from rebuilt v1 is the factory resolution check. The commitments cover the harness and broad tests. The detailed analysis code in `assess.py` is outside the freeze. File digests alone cannot establish chronology or implementation independence.

I reconciled all 4,192 measured records against the planned order, distinct seeds, law, dates, L and H, including every stored shape, finite path, coordinate, quadratic variation and lagged-product group mean. All scheduled draws are present and the failure log is empty. Each of 40 fresh-process memory records has the expected seed, arm and payload. The supplied bounds and the assignment of dates agree with the field formulas. The independent field description used a 2,048-tick clock. The experiment interprets the dates as fractions of a unit interval and uses N/2,048 Euler steps per tick. Thus only the N=2,048 test observes consecutive Euler steps at the first two early dates.

The general arms receive the same deterministic three-vector oracle, L, H and date list. The two endpoint codes ignore H. For N>0 the target is the discrete joint law from zero at exactly those dates. N=0 selects the continuous law with unit additive noise. I found no comparison mixing the two. Reflection is the independent Euler control. The other endpoint code shares the mathematics and cannot independently establish the continuous target. The old dyadic tree with 16 equal outputs was previously competitive on CPU and was absent here. The comparison supports a claim against the measured controls, with no ranking over all samplers.

* `original.py` differs from the old endpoint code only in emitting requested ticks. Its factory and the earlier test field are byte-identical to the archived versions.
* `leap.py` replaces the regular boundary by the next requested stop. It writes at both an exhausted common run and an event landing on the boundary. A pending event survives buffer refills. The geometric waiting law is memoryless, and both the anchor and drift persist across dates. The extra buffer allocation for long calendars is charged. The H=0 branch uses the single setup query and the actual interval lengths.
* `shear.py` uses the extra promise that the first two coordinates are free drivers. It splits observation intervals into blocks, with integer left-grid indices for Euler and continuous uniforms for the SDE. Conditional on a full driver bridge, either type of uniform query integrates the corresponding drift average. The old acceptance probability averaged over proposals is independent of that bridge, so refreshing bridges between trials is valid. The dummy value 2,048 for continuous time only scales lengths and interpolation variances. The control still pays full vector queries. Its result is specific to this supplied structure.
* The preflight log shows exact agreement of the regular adapters with their sources at two lengths and two seeds. Its irregular checks establish shape and finiteness only. The analysis above checks the additional law changes.
* For the nonconstant continuous reference, one random sign per path gives Brownian motion with drift ±a. The posterior mean of the sign given the past through t is tanh(a·X_t), since the two likelihoods are proportional to exp(±a·X_t). This gives the claimed drift and the joint law by the innovations representation and Lipschitz uniqueness. A fresh sign per observation would be wrong. The constant reference applies to both targets. These formula-aware controls receive the velocity explicitly and their zero queries are specific to this access.

## Cost and reporting corrections

The timing boundaries include case selection, setup, draw, retries and output array construction. Per-record setup plus draw equals total CPU and wall times up to decimal rounding. Leap setup makes one query and other measured arms make zero. Total measured vector calls are 10,850,193. Excluded validation costs are 121,232 queries for the scores and 34 for the extra innovation checks. The separate memory draws used 416,758 more calls. Leap compilation and loading took 135.34 ms wall and 151.54 ms child CPU. Imports, compilation, persistence, validation and memory tracing are outside repeated timings. The crossover is for a compiled, reusable control. Cold single-use comparisons would differ.

**Shear retries are mislabeled.** The default zero in `experiment.py` lines 65–73 is a placeholder for missing counters. Every measured shear gap fits a single block. Each path therefore has 256 accepted outer proposals, so retries equal trials minus 256. Euler had 548 retries over 24 paths (22.833 per path). Continuous time had 1,407 over 64 (21.984 per path). Costs already include them. Inner truncated-normal and discrete-index retries lack separate counters. Endpoint retries count proposals beyond 2,048. Leap retries count rejected event proposals, excluding unused allocations that are nevertheless charged in generated scalar variates. Unsupported factory telemetry likewise should be read as unavailable. In the main run only one rebuilt proposal reached the factory, in job 4, repetition 3, with 95 inputs, 160 bytes and one acceptance. The archived original never entered it. These paths provide little evidence for the rare branch.

For the three new general fields at 2^36 steps, traced peaks were 0.522–0.525 MiB for rebuilt, about 0.099 MiB for original and 16.01 MiB for leap. Absolute high-water RSS was approximately 34.2, 33.1 and 53.7 MiB respectively. Tracing and the preexisting interpreter affect RSS. A zero increment over the previous high-water mark cannot establish zero allocation. Each measurement uses one different random path per arm, so these numbers are examples with no tail guarantee. The old endpoint used less traced memory than rebuilt.

## Sensitivity to implementation

These supplementary ratios use the same records. `assess.py` uses paired-by-repetition percentile bootstrap intervals for ratios of means with distinct simulator seeds. Applying its same 4,000 index draws to **leap divided by original** gives the following same-session measurements. Intervals are pointwise and conditional on this host's timing behavior.

| Field | Mean call ratio | Mean wall ratio, 95% interval | Mean CPU ratio |
|---|---:|---:|---:|
| Earlier | 329.55 | 15.24 [14.06, 16.37] | 15.12 |
| Revolve | 155.56 | 9.02 [8.16, 10.10] | 8.79 |
| Creases | 146.39 | 9.99 [9.61, 10.39] | 9.95 |
| Orbit | 117.98 | 7.90 [7.56, 8.22] | 7.89 |

Thus on the earlier field, the old code's CPU advantage closely reproduces the historical 15.1×. Its wall advantage was 15.24× here versus about 19× historically. Uncertainty in the historical experiment prevents declaring a statistically significant change from that point estimate. The much larger rebuilt wall ratio of 48.10× on this field also reflects faster implementation of the same method.

## Median sensitivity

The main analysis records median point estimates. I supplemented them from the same rows with conservative pointwise intervals for ratios of population medians. Within each arm of n draws take the largest k with P[Bin(n, 1/2) < k] ≤ 0.0125 and retain sorted ranks k through n+1−k. Dividing the low and high endpoints crosswise gives at least 95% coverage by a union bound under independent, identically distributed draws within each arm. Timings may have host correlations, so treat their intervals as descriptive. Each row divides the control median by the rebuilt median. Values above one favor rebuilt.

| Job and control | Calls | Wall | CPU |
|---|---:|---:|---:|
| 0 original | 0.965 [0.882, 1.047] | 3.07 [2.34, 3.98] | 3.07 [2.34, 3.93] |
| 0 leap | 319 [299, 334] | 46.7 [38.1, 62.0] | 46.0 [38.1, 61.9] |
| 1 leap | 155 [151, 161] | 27.8 [22.2, 33.7] | 27.3 [22.1, 33.2] |
| 2 leap | 146 [140, 149] | 27.1 [21.2, 32.4] | 27.1 [21.2, 32.4] |
| 3 leap | 117 [114, 121] | 21.4 [18.9, 23.2] | 21.4 [18.9, 23.2] |
| 4 leap | 216 [213, 220] | 25.9 [23.4, 31.5] | 25.9 [23.4, 31.5] |
| 4 shear | 0.086 [0.074, 0.107] | 0.088 [0.059, 0.122] | 0.088 [0.059, 0.121] |
| 5 leap | 0.304 [0.262, 0.323] | 0.054 [0.033, 0.095] | 0.054 [0.034, 0.095] |
| 6 leap | 0.294 [0.261, 0.356] | 0.052 [0.041, 0.072] | 0.052 [0.041, 0.072] |
| 7 leap | 0.240 [0.210, 0.273] | 0.039 [0.028, 0.048] | 0.039 [0.028, 0.048] |
| 8 leap | 3.09 [2.90, 3.34] | 0.618 [0.451, 0.780] | 0.618 [0.446, 0.779] |
| 9 leap | 3.04 [2.90, 3.25] | 0.484 [0.385, 0.655] | 0.484 [0.385, 0.656] |
| 10 leap | 2.53 [2.36, 2.62] | 0.323 [0.272, 0.390] | 0.322 [0.272, 0.390] |
| 11 leap | 17.1 [16.2, 17.8] | 2.90 [2.46, 3.30] | 2.90 [2.46, 3.30] |
| 12 leap | 15.9 [15.1, 16.9] | 2.85 [2.28, 3.28] | 2.85 [2.28, 3.28] |
| 13 leap | 13.0 [12.4, 13.6] | 1.85 [1.72, 2.27] | 1.85 [1.72, 2.27] |
| 18 shear, SDE | 0.086 [0.078, 0.094] | 0.116 [0.091, 0.165] | 0.115 [0.091, 0.165] |

The measured call ordering flips between 2^11 and 2^22 steps. The time ordering flips between 2^22 and 2^28. These are observed brackets. Neither monotonicity nor a unique crossover follows. Dense output and shear structure are confounded across assignments, though the shear and general arms within job 4 share the same dates.

## Joint diagnostics

The permutation test uses all standardized increments, an invertible transformation of each whole path with the start fixed. Equal sample sizes, balanced label permutations and inclusion of the observed labeling are correct here. I reproduced job 8's energy 0.2733478611 and p=0.002 by direct pairwise differences using the existing 999 permutations. This merits disclosure, with only 16 paths per arm and 30 energy tests. A Bonferroni adjustment within that family gives 0.060. The earliest increment on this job also yielded the largest absolute two-sample studentized difference, 3.04. Job 7's weighted Laplace diagnostic was −3.60 standard errors from its nearest allowed boundary. No check crossed the declared thresholds. Small-sample studentized scores need not have normal tails. The tests neither bound total variation nor establish equivalence.

The temporal integral statistic is a right-endpoint quadrature of observed positions. It does not measure the intervening path. The score uses left endpoints. Analytic moment checks use the discrete formulas for Euler and the integral identities for the diffusion. In particular, the shear response uses the exact geometric sum over left endpoints. The calibrated mixture gives a genuinely independent nonconstant continuous joint law. There is no analogous analytic reference for the full coupled Euler law at 2^36 steps. Exactness at ideal arithmetic and robustness of rare branches require separate arguments.
