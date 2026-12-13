# Independent reconstruction of the sparse transition sampler

**The call saving replicated. Its size depends on the field.** With the same 68,719,476,736-step Euler target, the clean reconstruction needed 312 calls on average on the earlier field, against 98,864 for the independent reflection sampler. The ratio was 317, near the [earlier 314](../SparseDates/README.md). Three previously unseen coupled drifts gave ratios of **117 to 155**. The earlier 19-fold wall-time figure did not reproduce as a stable constant. Re-running the earlier implementation on the earlier field gave 15.2-fold. The clean code gave 48.1-fold, partly because it batches rejection tests and has a specialized one-insertion calculation.

A fresh team received only the [transition mathematics](math/transition.md), [probability walk](math/walk.md) and interface. They did not receive the original code, benchmark results or test inputs. Another reviewer committed the [fields and dates](blind.md) separately. The old protocol is unchanged. The [new protocol](LOCK.md) and [method hashes](FREEZE.sha256) preceded input disclosure. The formulas for the detailed diagnostics were implemented after the run began. The [independent audit](audit/access.md) reconciles all 4,192 timed paths and 40 additional memory measurements.

## Matched Euler laws

All general methods received the same vector oracle, magnitude bound, half-Hölder certificate and calendar. The two endpoint methods ignore the regularity certificate. The independent reference [leap.py](leap.py) samples common Gaussian runs and uses a [reflection at exceptional increments](../HolderDrift/reference.md). The target is the **joint Euler law at all requested dates** in ideal arithmetic. Every date is an integer multiple of 1/2,048. Each method drew 24 paths per row at the long horizon. Calls include setup. Wall and CPU times are per path in milliseconds.

| Field | Dates | Clean calls ± SE | Reflection calls | Clean wall / CPU | Reflection wall / CPU | Wall ratio, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Earlier field | 16 | 312.3 ± 3.8 | 98,864 | 12.77 / 12.70 | 614.24 / 606.94 | 48.1 [43.5, 52.7] |
| Revolve | 7 | 350.1 ± 3.9 | 54,427 | 14.75 / 14.74 | 404.82 / 393.43 | 27.4 [25.0, 30.3] |
| Creases | 12 | 447.4 ± 4.0 | 64,693 | 19.48 / 19.42 | 483.32 / 480.87 | 24.8 [22.2, 27.7] |
| Orbit | 7 | 486.5 ± 4.7 | 57,023 | 18.92 / 18.85 | 375.69 / 375.19 | 19.9 [17.7, 22.0] |
| Shear, general methods | 256 | 570.5 ± 3.3 | 123,381 | 24.16 / 24.14 | 627.65 / 627.00 | 26.0 [23.9, 28.1] |

Ratios divide reference means by clean means. Intervals resample repetition indices 4,000 times and are conditional on this host. The same-session reflection-to-original elapsed ratios on the three new coupled fields were 9.02, 9.99 and 7.90. The change in implementation matters. Both codes perform 2,048 internal stages regardless of which dates are retained. Across all four new fields and both laws, same-seed selection of each calendar agreed exactly with taking subsets of the full 2,048 ticks. This controls the date-selection logic. It gives no measured speed claim beyond the tested dates.

### A second independent control

The first audit identified the earlier [dyadic tree sampler](../HolderDrift/TREE.md) as an important missing comparison. An independent team [adapted its output calendar](tree/PROOF.md) and verified 90 seeded examples against its earlier version. This was a [supplementary comparison](tree/LOCK.md) after the primary results were known. The tree and reconstruction used the same oracles. Each drew 16 new long-chain paths per field in rotating order.

| Field | Tree / rebuilt calls | Tree / rebuilt CPU | Tree / rebuilt wall |
|---|---:|---:|---:|
| Earlier | 360.7 | 43.1 | 43.2 |
| Revolve | 156.8 | 10.9 | 7.4 |
| Creases | 137.8 | 11.2 | 11.3 |
| Orbit | 118.0 | 8.5 | 8.6 |
| Shear with general access | 239.9 | 13.7 | 13.7 |

On Revolve, mean rebuilt wall time was 35.26 ms with SE 15.62 and median 16.04. CPU and medians help interpret this noisy ratio. The separate tree compilation used 3.88 seconds wall and 0.89 seconds child CPU. Whole-process RSS peaked near 33.5 MiB. Python traces exclude the tree's native heap. The smallest of the 14 additional path-test p-values was .048. The [table](tree/table.csv) includes secondary lengths with eight paths per arm. At 2²² steps the tree wall ratios were 1.03, .84 and .55, adding evidence that the timing advantage depends on the problem.

### Where the advantage disappears

On the three new coupled fields, 16 draws per arm at each secondary length gave the following ranges.

| Euler steps | Reflection / clean calls | Reflection / clean wall | Outcome |
|---:|---:|---:|---|
| 2,048 | 0.24–0.30 | 0.040–0.063 | Reflection wins both |
| 4,194,304 | 2.51–3.11 | 0.32–0.62 | Clean saves calls, reflection finishes sooner |
| 268,435,456 | 12.89–16.95 | 1.85–2.89 | Clean wins both |
| 68,719,476,736 | 117.22–155.47 | 19.85–27.44 | Long gaps favor the clean method |

These are observed brackets, with no uniqueness assertion for a crossover. Each endpoint stage samples a signed series over the omitted Gaussian steps. The fixed stage count imposes overhead even at short chain lengths. Reflection instead spends effort on exceptional increments whose number grows with the chain length.

When the shear frame is supplied, the [older specialized algorithm](shear.py) wins on that same 256-date Euler law with 50.7 vector calls and 2.17 ms wall. Given a known constant drift certificate, reflection needs one setup query and 0.11 ms wall. These shortcuts require specific information.

### Work, memory and retries

The general setup on the three new coupled fields took 0.027–0.042 ms for the clean sampler and 0.079–0.108 ms for reflection. Reflection took one setup query and the clean method took zero. Native compilation and loading for reflection cost another 135.34 ms elapsed and 151.54 ms child CPU once. Imports, serialization and diagnostics are excluded. The measurement used a single numerical thread and rotating run order.

In separate fresh interpreters, traced peaks on these three cases were 0.522–0.525 MiB for the reconstruction, 0.099 MiB for the original and 16.01 MiB for reflection. Corresponding whole-process RSS peaks were about 34, 33 and 54 MiB. These are individual observations, not memory bounds. The main trials used 10,850,193 drift calls. Validation used 121,232 more for scores and 34 for innovations. Memory checks used 416,758. The [group table](means.csv) records setup and draw time, normals, uniforms, probability-factory bytes, orders and calls.

**Logging correction.** The locked harness put a default zero in the shear retry field. The recorded trial counts recover 548 rejected outer proposals in Euler and 1,407 in continuous time. Timings, calls and generated variates already include retries. Use [corrected retry counts](retry-audit.csv) for that column. Inner shear retries were not separately instrumented. See the [audit](audit/access.md) for definitions.

## Continuous diffusion, measured separately

For each of Revolve, Creases and Orbit, 64 clean paths averaged 354, 439 and 480 vector calls, with 8.29, 10.67 and 11.94 ms wall respectively. Comparisons on these fields used two implementations of the same mathematical expansion. No independent general continuous-time sampler was measured. On the shear, the separate exact control used 49.1 calls and 2.75 ms, versus 569.1 and 20.77 ms for the reconstruction.

An independent **nonconstant analytic law** uses \(a=(.4,-.8,.8)\) and \(b(x)=a\tanh(a^\top x)\). Draw one fair sign S for the whole path. Then \(X_t=W_t+Sta\) has the required joint law. The two Brownian likelihoods give posterior sign mean \(\tanh(a^\top X_t)\) conditional on the observed prefix. Subtracting the resulting drift gives a continuous martingale with identity bracket, hence Brownian noise. The globally Lipschitz equation has unique law. The corresponding Euler chain does not have this sign-mixture identity. We compared 768 paths per arm to this law over 13 dates. The whole-path permutation p-value was 0.546. A constant-drift Gaussian control applied separately to each target. The [analytic controls](controls.py) know the velocity directly.

## Law checks and failures

The [assessment](assess.py) compared 14 quantities per matched pair, including temporal contrasts and increment dependence. An energy-distance permutation test used the full vector of standardized increments with 999 permutations. Under independent equal-size samples it tests the entire joint law. The analytic checks include radial Laplace transforms, conditional moments, shear cross-moments and Gaussian bridges.

No primary flag threshold was crossed. Two results deserved further scrutiny. The minimum of 30 permutation p-values was .002 for Revolve at 2²² steps with 16 paths per arm. The largest of 126 analytic discrepancies was 3.60 standard errors for a weighted radial transform on Orbit at 2,048 steps. The [post hoc checks](challenge.md) used new seeds without pooling. On 512 paths per arm the first p-value was .288. On 1,024 Orbit paths the transform was 0.29 standard errors from its predicted range. A direct step-by-step Euler sample was 0.27 standard errors away and the whole-path comparison gave p=.643. These checks have limited power and do not bound total variation.

Only one main clean draw entered the rare doubling branch, making 95 input flips. Independent [forced-order and tail checks](v2-forced.log) exercise both targets including proposals at seven Gaussian standard deviations. The [numerical audit](audit/numerics.md) found two incorrect gap decisions before the lock, repaired by integer arithmetic, and an order inversion failure addressed by high-precision fallback on exhaustion. The final build explicitly raises on unresolved extreme factory gaps. No main draw failed. Two injected uniforms at the uppermost binary64 grid point still change the selected order by one without exhausting the inversion. Tiny drifts can vanish in a rounded acceptance interval. Borel drift values at representable inputs can even disagree systematically with the ideal law. **No binary64 exactness or quantitative TV certificate is claimed.**

## What changes with unknown covariance?

Uniform ellipticity and smoothness of each input by themselves are insufficient. A [two-dimensional counterexample](audit/covariance.md) hides the direction of oscillating covariance layers. Their orientation changes the effective endpoint variance. At a fixed 0.03 total variation tolerance, the worst-case Euler query count grows at least as \(\log\log N\), even with all derivatives at each point. For the diffusion the supremum over these fields is infinite. The [skeptical review](audit/covariance-check.md) checks the separation and adaptive information argument.

A **shared quantitative spatial modulus** is one sufficient remedy. The [discrete proof](audit/covariance-positive.md) covers Hölder covariance and a computable Dini class with bounded drift. Freezing the covariance at the destination introduces an error proportional to its spatial variation divided by elapsed time. The modulus makes this singularity summable. An [independent audit](audit/positive-audit.md) found that this proof's sufficient time cutoff is at most \(384^{-12}\). It would run direct Euler on every grid tested here. This establishes an asymptotic guarantee only. The counterexample does not establish necessity of a particular Hölder exponent or of Dini continuity. The [continuous proof](../VariableCovariance/MATRIX.md) has separate assumptions.

## Reproducibility

[Original proof](../SparseDates/practical.md) · [Reconstruction](rebuilt.py) · [Clean implementation notes](rebuilt.md) · [Earlier code adapted to calendars](original.py) · [Run harness](experiment.py) · [Raw records](runs.csv) · [Intervals](ratios.csv) · [Memory](memory.csv) · [Joint tests](energy.csv) · [Analytic tests](truth.csv) · [Follow-up log](challenge.log).

Use a fresh directory copy preserving the adjacent HolderDrift and SparseDates files for preflight. Check FREEZE.sha256 and seal.sha256, move generated run files out of the copy, then run experiment.py, experiment.py memory, assess.py, corrections.py and challenge.py under Python 3.9 with NumPy and a C compiler. The main experiment opens raw records exclusively. Run the numerical reproducer with PYTHONPATH=. python -B audit/numerics.py. Paths are stored by job number in NumPy archive format readable with numpy.load.
