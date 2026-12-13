# Sampling a shear driven by a Brownian range

Let \(Y\) be standard Brownian motion in \(\mathbb R^d,\ d\ge2\), independent of scalar standard Brownian motion \(B\). Sample all \(N\) pairs \(Y_i, X_i=B_{i/N}-F(Y_i)\) at dates \(i/N\), with \(F(0)=0\). The only oracle returns \(F(y)\). Count all calls, including setup, maximizing expected cost over a fixed positive-radius ball of globally bounded \(C^{1+s}\) functions. Use bounded derivatives through integer orders, with the usual Hölder convention between orders. Lipschitz suffices at \(s=0\), Lipschitz gradient at \(s=1\). Computation and independent randomness are free. Constants may depend on the ball, \(s,d\), and the allowed joint TV error.

Put \(\ell=\log N,\ L=\log\ell\) for large \(N\). The following are minimax orders. All upper bounds are exact. Lower bounds hold for any fixed TV tolerance below one, except the three starred entries which are for exact sampling.

| Smoothness | \(d=2\) | \(d\ge3\) |
|---|---:|---:|
| \(s=0\) | \(N\sqrt{L/\ell}\) * | \(N\) |
| \(0<s<1\) | \(N^{1-s/2}/\sqrt\ell\) | \(N^{1-s/2}\) |
| \(s=1\) | \(\sqrt N\) * | \(\sqrt N\ell\) * |
| \(s>1\) | \(N^{1/(1+s)}\ell^{-s/(1+s)}\) | \(N^{1/(1+s)}\) |

For the single-scale argument at the two starred planar entries the fixed-TV lower bounds are \(N/\sqrt\ell\) and \(\sqrt{N/\ell}\), respectively. At \(s=1,d\ge3\) the fixed-TV lower bound is \(\sqrt N\), and the [cut-time argument](cut-times.md) gives the exact lower bound. All three improvements use a common-submeasure argument. The [multiscale prior](approx.md) and its [planar extension](approx-planar.md) strengthen all three fixed-error lower bounds without closing the gaps. No time improvement is claimed.

## Cell counts

Write \(\delta=N^{-1/2}\), \(D=\ell\) in the plane and \(D=1\) otherwise. For a grid of cubes of side \(r\) with \(\log(1/r)\asymp\ell\), let \(M(r)=\min(N,1/(Dr^2))\). For endpoint occupancies \(n_Q\), including the start if desired,
\[
 E\#\{Q:n_Q>0\}\lesssim M(r),\qquad E\sum_Q n_Q^2\lesssim N^2/M(r).
\]
For the second estimate sum \(C\min(1,(Nr^2/j)^{d/2})\) over lags \(1\le j\le N\) and starting dates. For the first, continue the walk to date \(2N\). After first visiting a cube by \(N\), the conditional expected subsequent visits to it through \(2N\), including that hit, are at least \(1+c\sum_{j=1}^N\min(1,(Nr^2/j)^{d/2})\gtrsim N/M(r)\) by the Gaussian kernel, uniformly up to a corner. Sum over cubes. Thus whenever \(cN\) transitions can be labeled by their start or end cube, at least \(c_\eta M(r)\) labels have \(n_Q\ge c_\eta N/M(r)\) outside an event of probability \(\eta\). Apply Markov to both bounds and use Cauchy–Schwarz after discarding small counts.

## A single scale gives all unstarred lower bounds

Given \(Y\), the \(Z_i=-\sqrt N\,\Delta X_i\) are independent unit normals shifted by \(\sqrt N\,\Delta F_i\). Put independent fair signs on copies of a fixed interior bump scaled to \(a r^{1+s}\) in each cube, with small constant \(a>0\). The origin is a grid vertex. The scaled functions lie in the ball by derivative scaling. Use the following transitions.

* For \(s<1\), take \(r=\delta\), except for planar \(s=0\) where \(r=\delta\ell^{-1/4}\). Use a bump with a constant positive plateau and an open zero region. Select even dates whose start is in the zero region modulo the grid and whose end is on the plateau. The two successive wrapped Gaussian steps each have density bounded below in unit-cell coordinates. The conditional probability given the path two dates earlier is thus uniformly positive, so bounded martingale differences give \(cN\) selections with probability tending to one.
* For \(s\ge1\), take \(r=(ND)^{-1/(2+2s)}\gg\delta\). Use a bump affine with slope \(e_1\) on an interior box. Select starts in a smaller box and increments \(v_i=\sqrt N\,\Delta Y_i\) with \(1\le v_{i1}\le2,\ |v_i|\le3\). The fraction of starts there converges in probability to its volume fraction. Indeed, the Gaussian modulo a unit cube at lag \(j\), in cell units, differs from uniform by \(O(\exp(-cj/(Nr^2)))\) in TV by its Fourier series for \(j\ge Nr^2\), and trivially by one earlier. The centered empirical average has second moment \(O(N^{-1}+r^2)\). The independent increment condition costs only a constant fraction by martingale differences.

Retain at most \(C M(r)\) qualifying labels, making this cap deterministic even for an inaccurate sampler. Given \(Y\), the sign of the sum of selected \(Z_i\) in each retained cube has correlation with its input sign at least \(c\lambda\), where
\[
 \lambda=\min\big(1,\sqrt{N/M(r)}\,r^s\min(1,r/\delta)\big).
\]
The sum \(T\) of these sign products exceeds \(c_\eta M(r)\lambda\) with probability at least \(1-\eta-o(1)\), by conditional independence and \(M(r)\lambda^2\to\infty\). For a sampler, disclose one sign per queried cube. Given its tape and transcript, unseen signs remain fair, hence \(E|T|\le E[\#\mathrm{calls}]+C\sqrt{M(r)}\). Averaging TV over signs and choosing \(\eta<1-\varepsilon\) forces cost \(\gtrsim M(r)\lambda\), as claimed.

## Upper bounds away from the planar endpoints

A bounded unbiased estimator in \([-A,A]\) for a scalar shift gives an exact unit normal with that shift at \(O(A+A^2)\) expected estimator calls by the [Gaussian column lemma](../Shear/lower.md). For a deterministic unknown scalar multiplying a known vector use its bound times the vector norm as \(A\), rotating white noise onto the vector. All constructions below are conditional on \(Y\).

For \(0<s<1\) or \(s>1\), start at mesh \(h\asymp(ND)^{-1/(2+2s)}\). Evaluate the continuous tensor-product interpolant of degree \(\lceil s\rceil\) per coordinate on occupied cells at \(O(M(h))\) expected calls. Telescope by halving the mesh down to \(N^{-2}\) or smaller. Each refinement from \(r\) to \(r/2\) is the sum of fine-grid nodal basis functions times their nodal discrepancies from the coarser interpolant. The discrepancies are bounded by \(C r^{1+s}\) by polynomial reproduction and Taylor's theorem and each costs \(O(1)\) calls when needed. Every basis is bounded and \(O(1/r)\)-Lipschitz, and only a constant number affect a row of consecutive differences. Assign independent Gaussian variance \(\alpha_r/C\) per active basis per row, with \(\sum_r\alpha_r\le1/2\). Whiten on each support and use the column lemma. The expected sum of squared shift bounds at this level is at most
\[
 B_r=C\alpha_r^{-1}N r^{2s}\min(1,Nr^2),
\]
using \(E|\Delta Y_i|^2=d/N\). Expected calls are \(O(B_r+\sqrt{M(r)B_r})\) by Cauchy–Schwarz. For \(s>1\) choose \(\alpha_r\propto(r/h)^{s-1}\). The series is geometric from \(h\) using \(M(r)\le 1/(Dr^2)\). For \(0<s<1\) choose \(\alpha_r\propto\min(r/\delta,\delta/r)^\gamma\) for \(0<\gamma<\min(2s,1-s)\). The linear term sums geometrically from \(\delta\), giving \(O(N^{1-s/2}/\sqrt D)\). Above \(\delta\) the quadratic term sums to \(O(M(h)(h/\delta)^\gamma)\), bounded by the same order since \(M(h)(h/\delta)^{1-s}=N^{1-s/2}/\sqrt D\). Below \(\delta\) it sums to \(O(N^{1-s})\). Use the remaining variance for the terminal interpolation error rowwise, at \(O(1)\) total expected calls, and fill unused variance independently. Direct evaluation covers \(s=0,d\ge3\).

For \(s=1\) write
\[
 \sqrt N\Delta F_i=\sum_{k=1}^d v_{ik}g_k(Y_{i-1})+R_i,\qquad
 g_k(y)=[F(y+\delta e_k)-F(y)]/\delta .
\]
The \(g_k\) are uniformly Lipschitz and \(|R_i|\le C\delta(|v_i|+|v_i|^2)\). Simulate the remainder rowwise at expected cost \(O(\sqrt N)\). Split variance in constant shares between terms, absorbing fixed factors by rescaling. For each component write \(w_i=v_{ik}\). On starts in each occupied cube of side \(h=N^{-1/4}\), use the orthogonal decomposition by dyadic refinement of the vectors \(w_i\) times cellwise constants, down to mesh \(\le N^{-2}\), then singletons. Each unit contrast \(u\) on a parent cube of side \(r\) has shift \(\sum_i u_i w_i(g_k(Y_{i-1})-g_k(c))\) with \(c\) the center, by orthogonality. Sampling a term proportional to \(|u_iw_i|\) gives an unbiased estimator bounded by \(Cr(\sum_{i\in Q}w_i^2)^{1/2}\). There are \(O_d(1)\) contrasts per parent except at the final singleton step. At the root evaluate the center explicitly and apply the same estimator to the remaining root projection. Each level costs \(O(Nr^2+\sqrt{M(r)Nr^2})\) by the column lemma and Cauchy–Schwarz. At the singleton step the crude bound \(O(N^{-2} N\sqrt{\sum_i w_i^2})\) suffices for the linear cost, with squared bounds also negligible. This gives \(O(\sqrt N\ell)\) for \(d\ge3\).

## Planar endpoints, upper bound by a grid flow

For \(s=0,1\) respectively let \(T=L,\ell\) and set
\[
 h^2=N^{-1+s/2}/\sqrt{\ell T},\qquad M=M(h)=N^{1-s/2}\sqrt{T/\ell},\qquad m=\lceil N/M\rceil.
\]
In the Lipschitz case first sample independent unit normals with shifts \(2\sqrt N F(Y_i)\). Apply half the first-difference matrix (initial value zero), a contraction, then add independent Gaussian noise with covariance completing the identity. For \(s=1\) use the finite differences and remainder above. In both cases it suffices to sample independent normals shifted by \(w_i g(y_i)\) for a uniformly Lipschitz \(g\) evaluated at constant query cost, with \(E\sum_i w_i^2\lesssim N^{2-s}\).

Group by \(h\)-square and into batches of at most \(m\) rows with \(\sum w_i^2=W\le C N^{1-s}m\). Rows above this weight budget are evaluated directly. Greedy packing gives \(O(M)\) expected batches and direct evaluations by the occupancy and weight estimates (consecutive batches together exceed a cap). Subtract \(w_i g(c)\) explicitly at a corner \(c\). For one batch let \(\mu_i=w_i(g(y_i)-g(c))\). We show that its Gaussian shift costs \(O(1)\) expected calls.

For \(z\) standard normal, represent \(z\cdot\mu\) by differences of \(g\) on pairs of points times known linear forms of \(z\). Normalize each difference by its Lipschitz bound, writing \(z\cdot\mu=\sum_e(a_e\cdot z)\beta_e,\ |\beta_e|\le1\), with
\[
 K=\sum_e\|a_e\|\lesssim h\sqrt{W\log(2m)}\lesssim1.
\]
Here \(h^2W\lesssim h^2N^{1-s}m\asymp1/T\), while \(\log(2m)\asymp T\) in both cases. Indeed, snap the points to a square lattice of \(p\times p\) vertices including the corners, \(p=1+\lceil\sqrt m\rceil\). The snap differences contribute \(O(h\sqrt{mW}/p)\). Route each snapped point to \(c\) using the minimum squared-norm unit flow along grid edges. Its squared norm is \(O(\log(2p))\) uniformly. To see this, the path-graph Laplacian has orthonormal modes proportional to \(\cos(\pi k(j+1/2)/p)\) for \(j,k=0,\ldots,p-1\), eigenvalues \(4\sin^2(\pi k/(2p))\). Product modes have sup norm \(\le2/p\). Expanding the source minus sink and applying the inverse Laplacian off constants gives energy at most \(C\sum_{0\le a,b<p,\ a+b>0}(a^2+b^2)^{-1}\). The gradient of this potential realizes the flow. Combine the flows with coefficients \(z_iw_i\), and apply Cauchy–Schwarz across \(O(p^2)\) edges of length \(O(h/p)\) to obtain the displayed bound.

Put \(A(z)=\sum_e|a_e\cdot z|\). Propose from the Gaussian tilted by
\[
 H(z)=\sum_e(\|a_e\|/K)\exp(K|a_e\cdot z|/\|a_e\|)\ \ge e^{A(z)}.
\]
Omit zero forms and treat \(K=0\) directly. The mixture uses one absolute-normal tilt in a known direction, with common normalizer \(2e^{K^2/2}\Phi(K)=O(1)\). Pass first with probability \(e^{A}/H\). Next use a Poisson test of rate \(2A\), marking edge \(e\) proportional to \(|a_e\cdot z|\) and rejecting per mark with probability \((1-\operatorname{sgn}(a_e\cdot z)\beta_e)/2\). This contributes \(e^{z\cdot\mu-A}\). A second test contributes \(e^{-\|\mu\|^2/2}\) by using per-row rates \(Ch^2w_i^2\) bounding \(\mu_i^2/2\) and evaluating the row only on a mark. Thus success probability is the reciprocal normalizer. Expected marks are bounded since \(h^2W=O(1)\) and \(E[H A]=O(1)\) by Cauchy–Schwarz and the Gaussian exponential moments. Restart after rejection. This proves the exact upper bound.

## Planar endpoints, exact lower bound

For each root \(h\)-square \(Q\), consider any finite family of admissible perturbations supported inside it, including zero. Under input zero, the subprobability of outputs generated without querying inside \(Q\) is identical for every such input, by coupling random tapes. Its density is bounded by the pointwise minimum of their densities. With \(a(F)_i=\sqrt N\Delta F_i\) and \(W_Q=\max_F -Z\cdot a(F)\) over the family, this gives
\[
 E_0[\#\mathrm{calls}]\ \ge\ \sum_Q E_0[1-e^{-W_Q}],
\]
since likelihood ratios are \(e^{Z\cdot a(F)-\|a(F)\|^2/2}\). This is the step requiring exactness.

Use dyadic squares of sides \(r=h b^{-j}\) with a fixed sufficiently large power of two \(b\), \(j=1,\dots,J\). Stop at the last \(r\ge\delta\ell^{-3/8}\) for \(s=0\), or \(r\ge N^{-3/8}\) for \(s=1\). Thus \(J\asymp T,\ M(r)=1/(\ell r^2)\) for all these scales. For each square \(P\) take an interior bump \(f_P=r^{1+s}\psi((y-y_P)/r)\), with \(y_P\) its lower corner. Use a fixed compactly supported \(C^3\) bump, flat and nonzero on an interior box for \(s=0\), affine there with unit first slope for \(s=1\). For \(s=0\) use only roots in even first-coordinate grid strips. For \(s=1\) use all roots.

Restrict row scores to a common set of dates for all levels. For \(s=0\) take even dates starting in odd root strips and ending in even strips. For \(s=1\) take dates with both points in the same smallest grid cube. At every level at least \(cN\) selected rows have an endpoint on the plateau for \(s=0\), or both on the affine patch with \(1\le v_{i1}\le2,\ |v_i|\le3\) for \(s=1\), with probability tending to one uniformly in the level. In the first case use wrapped steps modulo \(2h\) as before. In the second use the smaller affine box and the previous mixing estimate. The expected fraction of excluded smallest-grid crossings is \(o(1)\) since the boundary layer of width \(3\delta\) has vanishing volume fraction and the same mixing estimate applies. These counting constants are independent of \(b\) for large \(N\).

Let \(a_P\) be the restricted column of \(f_P\). At each level columns are disjointly supported. By the cell estimates, with probability at least \(0.9\) there are at least \(c M(r)\) columns with
\[
 \|a_P\|\ge c N^{(1-s)/2} r\sqrt{N/M(r)}.
\]
Project each column off the span of all earlier restricted columns to obtain \(q_P\). Expected earlier rank is at most \(C\sum_{k\ge1} b^{-2k} M(r)\) by occupied-cell counts. The sum of squared projections onto that span of normalized nonzero columns at this level is at most its rank, by orthonormality. Choosing \(b\) large enough leaves at least \(c' M(r)\) columns in expectation with the displayed norm bound and \(\|q_P\|\ge\|a_P\|/2\).

Assign signs \(\sigma_P=-\operatorname{sgn}(Z\cdot q_P)\), or zero for zero residuals. Given \(Y\), these signs have mean zero conditional on all earlier full restricted scores, since the residuals are orthogonal to all earlier columns. To form a perturbation within each root, sum \(\sigma_P f_P\) over its descendants, stopping a branch before the first addition where any order \(1+s\) derivative of the preceding partial sum at the current square center exceeds \(K_0\sqrt J\) in absolute value. This test uses only earlier scores. Across a current square the variation of each such derivative of all ancestor terms is bounded by \(C\sum_{k\ge1}b^{-k}\) by scaling. Therefore the stopped sum has all these derivatives bounded by \(K_0\sqrt J+C\) everywhere, and lower derivatives are bounded geometrically. Multiply by a fixed small constant times \(1/\sqrt J\). The finite family of all feasible stopped sums, including zero, is fixed independently of the observations.

For each particular node, conditional on \(Y\), the chance of stopping before its addition is at most \(C/K_0^2\). Indeed evaluate the unstopped ancestor partial derivatives at its center. These are martingales in the levels with bounded differences, so apply the maximal second-moment inequality and the same bounded spatial variation to compare to ancestor centers. Take \(K_0\) large. Given earlier scores, the expected contribution of a surviving sign to the negative score before normalization is \(\sqrt{2/\pi}\|q_P\|\), since its projected-away part is already known. Unselected rows contribute zero in expectation. Consequently
\[
 \sum_Q E W_Q \gtrsim J^{-1/2}\sum_r M(r)N^{(1-s)/2}r\sqrt{N/M(r)}
 \asymp N^{1-s/2}\sqrt{T/\ell}=M .
\]
For the second moment use all rows. By Cauchy–Schwarz over levels and at most \((h/r)^2\) descendants per root at level \(r\),
\[
 \sum_Q E W_Q^2
 \lesssim\sum_r (h/r)^2\sum_P E\|a(f_P)\|^2
 \lesssim J h^2 N^{2-s}\lesssim M.
\]
Here bounded heights give the estimate for \(s=0\), and \(O(r)\) Lipschitz constants give it for \(s=1\), with only two active columns per row. Truncating \(W_Q\) at a sufficiently large fixed constant loses at most half of the first moment by the second estimate. The common-submeasure inequality now yields \(\Omega(M)\).
