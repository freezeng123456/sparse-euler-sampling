# Independent law and numerical audit

Only the two mathematical notes and the independent transition and doubling implementations were inspected. Reproduce the adversarial inputs from the workspace root with `work/venv/bin/python work/replication/review/numerics.py`. These are deterministic probes, including forced uniforms and normals. They give counterexamples and regression checks, not measured frequencies. No timing or held-out fields entered the review.

The inspected post-repair SHA-256 prefixes were `b1c7d42a6914` for `rebuilt.py` and `ad5ba2c10c5e` for `doubling.py`.

## Probability law in ideal arithmetic

I found no defect in the transition identity or its composition over dates. I use \(m=M\sqrt t\) throughout. The result requires a bounded Borel drift, known uniform norm bound, exact real-valued queries, fresh independent ideal randomness and exact arithmetic.

* For Euler, integrating the Dirichlet density against \(D\) on a legal rectangular cell gives \(\prod_i\sqrt{h/j_i}\) after multiplication by the time and gamma factors. The first gap is allowed to vanish. At order one, \(V=\sqrt a\) is uniform and the conditional average of \(V\sqrt{k/j}\) on the rounded interval is \((1+\sqrt{1-1/j})/2\). When \(j=k\), the first query must be exactly at the initial point.
* For both targets, the one-order isometry has residual vectors \((\sqrt{s_1}T,-\sqrt{s_0}T)\), \(T=\sigma G\). Their squared norm is \(|T|^2\), including when \(s_0=0\). For higher orders, even a zero-length first increment retains an independent auxiliary Gaussian in the projected norm. The odd-order normalization ratio after cancelling the envelope equals \(\prod_{i=1}^{(n-1)/2}i/(i+1/2)\). The early test can use zero in place of a signed term whose magnitude is less than the absolute comparison threshold. Its sign can no longer change that decision.
* At fixed proposal let \(A\) denote the tangent envelope, \(B=H-1\). When \(B\le1\), the first uniform assigns interval lengths \(1-B\) and \(2B\) to direct acceptance and signed comparison, divided by \(A\). Their combined acceptance is \((1+B\,\mathbb E W)/A=F/A\). When \(B>1\), the rescaled uniform generates \(p=B(1-\mathbb E W)/(2H)\), so complementing the walk gives \(F/H\). The walk uses exact integer ratios for its known choices conditional on the supplied binary gap and ideal uniform bytes. Its interior harmonic function is \((C_jp)^i\), and its survival factor at a stage change preserves that value. The argument needs a lower bound on the gap of the actual input coin.
* The lower bound comes from Jensen applied to the drift likelihood conditioned on the Brownian endpoint. At elapsed fraction \(s\), the mean endpoint pull in standardized units is bounded by \(r+\sqrt{3s/(1-s)}\). Its integral is \(r+\pi\sqrt3/2\). Euler uses a left sum of an increasing integrand. Both pay the additional \(m^2/2\) in the exponent. This justifies the ideal doubling margin.
* Batched proposals have a state-independent first screen. A block contains at most as many proposals as remaining ticks, so it consumes every draw. Later signed comparisons use the most recent accepted state. Thus thinning the output dates preserves the joint finite-dimensional law for each target separately.

## Reproducible failures and repairs

| Forced input | Original behavior | Observed after repairs |
|---|---|---|
| Euler \(k=32\), order 1, \(U=141854522913006/2^{53}\) | Rounded cell 31 instead of 32 | First query at the initial point |
| Euler \(k=3\), order 2, normals \((1-2^{-53},0,1,1)\) | Float sum gave legal gaps (1,1) instead of illegal (2,2) | Illegal term, zero calls |
| \(k=2^{64}\) or \(10^{155}\) | Object-array errors or conversion overflow | Explicit input bound \(N\le2^{52}\) on total Euler steps |
| \(U=1-2^{-53}, M=2\), Euler radii 5.11, 7.69 and diffusion radii 5.69, 7.04 | Cumulative order inversion exhausted its tail | Orders 23, 29 and 23, 25 agree with 100-digit inversion |
| Zero drift with loose \(M=2\), Euler radius 50 and diffusion radius 80 | \(1+B=B\), so \(W=0\) gave \(p=\Pr(U\le1/2)=1/2+2^{-53}\) on the 53-bit grid | Explicit precision failure before starting the invalid walk |

The integer Euler repairs are exact for the generated binary64 variates. They do not convert those draws into continuous random variables. The tail guard detects the exhibited failures. A rejected numerical input should be recorded as a failure. Retrying it as an ordinary rejection changes the law.

At \(M=2\), adjacent floats straddling the implemented switch have radii near 4.512078686576299 for Euler and 6.028650483499852 for diffusion. The direct and walk sides agree with a 60-digit evaluation of the branch inequality at those adjacent floats. The original and high-precision order inversions can also disagree without exhaustion. At the largest possible uniform and \(M=2\), Euler radius 0.4 gives order 16 vs 15 and diffusion radius 1.3 gives 15 vs 16. The inspected exhaustion fallback alone does not catch these. With \(M=10^{-18}\) and diffusion radius one, \(B\approx9.88\times10^{-20}\) so both direct and survival cutoffs round to one. The signed branch disappears there.

## What finite precision can establish

A uniform weak-law guarantee over all bounded Borel fields is impossible from binary64 point queries. Let \(b(x)=e_1\mathbf1_{\{x_1\;\mathrm{dyadic}\}}\). Every finite binary64 query returns \(e_1\), exactly as for constant drift. In the real diffusion, equivalence to Brownian law and Fubini give zero occupation time on this field's support. The mean first coordinate at time one is zero. In the real Euler chain it is \(1/N\), since only the initial point contributes. For constant drift it is one in both cases. Under a shared seed the script verifies identical numerical output for the two oracle restrictions. This problem also affects direct schemes that access only those points.

A useful separate bound concerns **oracle error alone**. Keep all other operations exact. Let the implemented bounded drift be \(\tilde b\). In the direction from \(b\) to \(\tilde b\), relative entropy of the diffusion paths is \(\frac12\int_0^1\mathbb E_b\|b(X_s)-\tilde b(X_s)\|^2\,ds\) by Girsanov. For Euler the same formula holds with the left Riemann sum by conditional Gaussian relative entropy. Therefore a uniform error \(\delta\) implies joint total variation at any retained dates at most \(\delta/2\) by Pinsker and data processing.

For Lipschitz constant \(L\), input error at most \(u\|x\|+a\), and absolute output error at most \(d\), use
\[
 \delta = L\left[u\sqrt{3/2+4\sqrt3 M/5+M^2/3}+a\right]+d.
\]
Indeed \(\|X_s\|_{L^2}\le\sqrt{3s}+Ms\) starting from zero. Integrating the square of the right side gives the displayed radicand and dominates either target's time average. The perturbed oracle must be deterministic and the envelope must bound it. This estimate excludes bridge arithmetic, order selection, walk decisions, pseudorandomness and rounding the returned positions. Full-precision output laws with continuous densities and finite grids are mutually singular in total variation. Empirical path tests should target specified observables.
