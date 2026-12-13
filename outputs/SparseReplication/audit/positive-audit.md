# Independent audit of the discrete covariance result

Reviewed [covariance-positive.md](covariance-positive.md), SHA-256
`d442e3fc5f124e02bc62a8935ac30684774cf12d58312e870f9ebb89ca74e227`.

**Verdict.** The exact joint Euler law and mesh-uniform expected coefficient calls hold in the stated ideal model. I found no error in the constants, including the uneven-grid split. The cutoff precludes a practical speed claim from this proof. Nothing here establishes a continuous-SDE law or numerical stability.

## Practical obstruction

Even for the most favorable Hölder class, the construction prescribes
\[
\begin{aligned}
A_0^2 &\ge 12\kappa\log(24 B^2D),\\
\ell/G &=(m/M)^{d/2}
\exp[-(1/m-1/\kappa)A_0^2/2]
\le (24 B^2D)^{-6}\le (192\sqrt 2)^{-6},\\
\tau &\le (\ell/(8G))^2\le 384^{-12}
\approx 9.73\times 10^{-32}.
\end{aligned}
\]
These use \(\kappa/m\ge2\), \(B^2\ge8\), \(D\ge\sqrt2\), \(C\ge1\), and \(\beta\le1/2\). Equality is possible with \(d=m=M=\gamma=C=1\) and zero drift and covariance variation. The same upper bound holds with \(C'\ge1\) in the Dini construction since \(W(t)\ge2\sqrt t\). In the time units of the theorem, if every step exceeds this cutoff then the prescribed algorithm takes every original step directly. This quantifies the limitation of these sufficient constants only.

## Proof checks

* **Kernel and signed terms.** The terminal freeze need not integrate to one in the endpoint. Multiplication on the left convolves at a fixed endpoint, which is sufficient for the telescoping identity. An ordered sequence of defects has a unique sequence of backward draws. A full gap on the last draw leaves the identity and contributes without another Gaussian factor. Exhaustion earlier contributes zero. On a single short step the near estimator thus has mean \(F/g+(K-F)/g\), including the zero terms for \(J>1\).
* **Normalization.** The log derivative bound uses the rank-one quadratic form and the trace term bounded by \(d\|\Delta A\|_{\rm op}/m\). The shift inequality follows from \(|z-a|^2-3|z|^2/4+3|a|^2=|z/2-2a|^2\). Concavity of \(v^\beta\) gives the stated lower gap mass, including at \(v=h_i\). Bridge cancellation then bounds the random correction by \(G(2b(t))^J\le 2Gb(t)\). Positivity of the mean everywhere follows independently from the chain. Pathwise positivity is used only in the near region.
* **Far recursion.** Rounding the midpoint to the crossing step leaves each flank of duration at most half, even when the crossing step is arbitrarily short or long. Expansion of the tilted bridge has \(1, p, \binom p2\) terms selecting zero, one and two flanks. Dividing by \(k e^{\eta |w|^2}\), their respective totals are bounded by \(1/12,1/12,1/12\) beyond the stated threshold. The two-flank bound uses \(BkD^2=1/12\) even when their combined duration approaches the entire interval. Gate times tilt equals \(B\prod_f C_*(w_f)/C_*(w)\) relative to the ordinary bridge. The direct middle coin consumes precisely the extra \(B\). Conditional independence and composition give the desired success density after proposal weighting.
* **Work.** Conditional on reaching a node, its expected number of children is at most \(1/2\), so the expected node count is at most two. Counting the base freeze, optional residual freeze and both matrices per defect gives at most \(2+2J\) matrix calls and \(J\) drift calls locally. Each split or direct leaf uses at most one of each for itself. Summing the trial costs weighted by the probability of reaching the trial gives the claimed \(12K,4K\) bounds. Independence of success and cost within a trial is unnecessary. Pair consecutive blocks **within each observation interval** to obtain \(q+2T/\tau\). The adjacency assertion need not hold across observation boundaries.
* **Access and grid.** Uniform operation counts require unit-cost indexing, rounding and exact arithmetic, fixed dimension and sorted observation indices. On a random-access irregular grid the search overhead can grow logarithmically per lookup, plus input costs. For Dini covariance, segment subdivision gives the bound for every \(s\in(0,v]\). Integrating over the step cancels its length and yields the stated \(W\)-increment. Given exact \(W\), halving the cutoff until both inequalities hold terminates as \(W(0+)=0\). Searching the discrete cumulative masses uses exact \(W\) values, including \(W(0)=0\). An abstract Dini promise alone supplies neither those values nor a bounded-cost inverse draw. The jump example obstructs the absolute gap bound even with positive endpoint displacements tending to zero. It does not prove a universal lower bound.
