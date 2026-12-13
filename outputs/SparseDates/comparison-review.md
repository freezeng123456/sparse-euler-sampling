# Independent audit of the sparse-date comparison

The strongest supported practical result concerns **one held-out coupled vector field and the same 16-date Euler law**. The competitive references use more information, since each gets the global half-Hölder certificate. Neither exploits a hidden shear. The endpoint sampler and its continuous variant use the drift and its norm bound alone. I verified all 12 entries of `FREEZE.sha256` and the oracle hash from `benchmark.py`. I read the recorded data and did not re-run the benchmark.

## A sharper bound on the SDE comparison

The continuous sampler and the two independent references have distinct ideal targets. On this particular field the difference is at most **0.00001320 in joint total variation**. The following post-unsealing bound uses the field formula only for analysis.

Set \(\Delta=2^{-36}\). Write \(Y\) for the continuous Euler interpolation with frozen drift and Brownian increments, \(V_j=Y_{j\Delta}\) for the grid values, and \(X\) for the true diffusion. Let \(\nu=\sqrt{2/\pi}\) and \(\mu_3=2\nu\). With \(r=|x|>0, s=|y|,u=x/r,v=y/s\), choose any unit \(v\) when \(s=0\). The radial factor in `blind.md` is \(2\sqrt r(1+16r^2)^{-1/4}\). As a function of \(q=\sqrt r\), its derivative is \(2(1+16q^4)^{-5/4}\). The angular factor has norm at most one and Lipschitz constant two. Hence
\[
 |b(x)-b(y)|\le 2|\sqrt r-\sqrt s|+4\sqrt s |u-v|
 \le \sqrt{20/r}\,|x-y|,
\]
by Cauchy–Schwarz and \(|x-y|^2=(r-s)^2+rs|u-v|^2\).

Tangency implies \(|x+\Delta b(x)|\ge |x|\). The radius of an isotropic Gaussian with a given covariance increases stochastically with the norm of its mean. Indeed rotate the mean onto one axis and condition on the perpendicular coordinates. Each ball then corresponds to a symmetric interval, whose Gaussian probability decreases with the absolute shift. Conditional on the preceding grid value and then by induction, the Euler radius stochastically dominates the free Brownian radius at every step. In particular \(\mathbb E|V_j|^{-1}\le\nu/\sqrt{j\Delta}\) for \(j\ge1\).

For elapsed time \(a\in[0,\Delta]\) in a single step, the conditional second moment of displacement is at most \(3a+a^2\). In the first step \(b(0)=0\) and \(|b(W_a)|^2\le4|W_a|\). Bounded drift allows Girsanov on the path space, with entropy from the interpolation to the diffusion equal to one half the expected integrated squared drift discrepancy under the interpolation. Integrating and using \(\sum_{j=1}^{1/\Delta-1}(j\Delta)^{-1/2}\le2/\Delta\), Pinsker gives
\[
 \operatorname{TV}(\mathcal L(Y),\mathcal L(X))
 \le \tfrac12\sqrt{\tfrac83\mu_3\Delta^{3/2}
       +40\nu(3\Delta/2+\Delta^2/3)}
 <1.320\times10^{-5}.
\]
Projection to the dates cannot increase TV. With only the supplied class bounds one instead gets \(\frac H2\sqrt{\frac23\mu_3\sqrt\Delta+L\Delta/2}\), or 0.004030 rounded up. Neither estimate controls floating point or a pseudorandom generator. The SDE method has an exact ideal target. The experiment lacks an independent exact SDE implementation for this coupled case.

## Cost and implementation checks

* The earlier Gaussian minorization sampler integrates all runs of no common-component failure, reflects the residual Gaussian density using the current drift only as needed, and restarts the event clock at each date. The dyadic sampler uses the extra Hölder certificate in a correlated Gaussian rejection tree. Each has the same starting state and prescribed discrete output. A certified shear sampler would require an additional structural promise. No nonzero direction is a translation invariance of this drift, as shown by limits on rays in `blind.md`. Finite spot checks cannot certify a shear on the full Borel or Hölder class.
* The per-path wrapper checks observed vector calls against the sampler, including restart costs and the single anchor query in the Gaussian method. The separate 16 calls used in validation do not contribute to generation. Scalar normals and uniforms count requested variates, including unused reference buffers. The factory's independent random bytes are separate. These are not counts of underlying PRNG words. Reading an entire field vector counts as one query.
* All four methods had 32 paths in the blind run. Relative to the endpoint sampler, ratios of mean query counts were 314.20 for Gaussian minorization and 360.30 for the dyadic method. Mean wall ratios were 19.45 and 19.79, and mean CPU ratios were 15.06 and 13.81. Median inclusive wall times in milliseconds were 65.64, 1143.97 and 1066.24 for endpoint, Gaussian and tree respectively. Wall times have large outliers. Native compilation is timed separately, while imports and interpreter startup are outside the per-path timers. The measured ratios describe these implementations. The experiment establishes no optimality claim or comparison against every exact sampler.
* The largest absolute between-method difference in the logged independent standard-error units is 1.453. Small samples and moment checks cannot validate an exact joint law or detect discrepancies of the size bounded above. No blind trial used the rare doubling branch. The separate forced high-radius pilot exercises that branch.
* The two previous shear cases use historical timings with different load. Given a shear promise, the specialized method used 20.19 and 18.44 vector calls, versus 643.69 and 505.06 for the general endpoint sampler. The promise matters even if the direction can be inferred from one nonzero value.

## Cross-check against the practical proof

The implementation uses the tangent at squared radius three instead of zero. Concavity gives the same majorant argument. At the maximum magnitude bound two, the expected proposal factors for that tangent are 1.28955 and 1.49442 rounded up, each below the respective stated limit. The acceptance region \(H\) is unchanged, so expected drift expenditure per accepted stage is invariant to this dominating proposal. The bridge code uses an isometry from \(3n\) coordinates into the subspace orthogonal to the square-root gaps. For gap vector \((a,v)\) with \(a^2+|v|^2=1\), its matrix has rows \(-v^T\) and \(I-vv^T/(1+a)\). Its columns are orthonormal and orthogonal to the gap vector, including \(a=0\). For one insertion the exact cell mean of the rounding correction under \(s=U^2\) is \((1+\sqrt{1-1/j})/2\). It remains bounded by one. The sharper coefficient \(\pi\sqrt3/2\) in the Jensen margin is justified by the exact bridge fluctuation integral \(\int_0^1\sqrt{u/(1-u)}\,du=\pi/2\) or its left grid sum.

I independently evaluated the formulas in `practical.md`. Before early comparisons, direct-branch bounds are 1509.440 and 1977.917 rounded up for continuous and discrete paths. With them, 685.278 and 789.819 suffice. The factory bounds using the original tangent are 0.119 and 193.055 rounded up. These confirm the stated totals. The benchmark runs the practical direct comparison algorithm. The sharper sign choice of `discrete.md` remains theoretical. It does not demonstrate the asymptotically optimal leading constant.
