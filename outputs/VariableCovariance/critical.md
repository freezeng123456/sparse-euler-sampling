# Exact sampling at Lipschitz regularity costs at least √N log N

Let \(d\ge3\), \(X_0=0\), and \(dX_t=\sigma(X_t)\,dB_t\) in the Itô sense for a scalar volatility and a standard \(d\)-dimensional Brownian motion. Require the exact joint law of \((X_{i/N})_{i=1}^N\). Allow arbitrary independent randomness, free computation and adaptive point queries returning even the entire jet of \(\sigma\). Count preprocessing. Already on input \(\sigma\equiv1\), every algorithm exact for all smooth inputs with
\[
 \sigma(0)=1,\qquad 3/4\le\sigma\le5/4,\qquad
 \|\sigma-1\|_\infty+\operatorname{Lip}(\sigma)\le L
\]
has expected cost \(\Omega_{d,L}(\sqrt N\log N)\) for any fixed \(L>0\). Smooth compactly supported perturbations with \(\sigma\le1\) suffice. This improves the [fixed-TV lower bound](lower.md) at regularity one when **exactness** is required. The independent-driver sampler in [upper.md](upper.md) concerns a different SDE.

The proof uses two facts. Freezing the true transition density at the *arrival* position produces a localized error whose summed price is only \(O(\sqrt N)\). On each of logarithmically many scales, Brownian cut times allow a spatially flat change of volatility along some time blocks. A joint invariance principle gives enough such blocks with large quadratic-variation scores even though the scores and the spatial trace come from the same increments.

## A local likelihood inequality for the true diffusion

Put \(t=1/N\), \(h^2=(\sqrt N\log N)^{-1}\), and tile space by half-open cubes \(Q\) of side \(h\) with the origin a vertex. Consider \(\sigma=1+f\) as above with \(f\) compactly supported in the interior of one \(Q\). In particular \(|f|\le C h\). Write \(G_b(t,u)\) for the density of \(N(0,btI_d)\) and \(a=\sigma^2\). The exact transition density satisfies
\[
 |p_f(t,x,y)-G_{a(y)}(t,y-x)|
 \le C\sqrt t\,e^{-\operatorname{dist}(y,Q)^2/(8t)}G_4(t,y-x).
 \tag{1}
\]
All constants are independent of higher derivatives.

To see this, let \(P_t\) be the true transition operator and define kernels
\[
 S_t(x,y)=G_{a(y)}(t,y-x),\qquad
 D_t(x,y)=\tfrac12(a(x)-a(y))\Delta_x S_t(x,y).
\]
Then \(P_t=S_t+\int_0^t P_{t-u}D_u\,du\). Indeed apply Itô's formula to \(S_{t-v}\varphi(X_v)\) through \(t-\varepsilon\) for a smooth compactly supported test function. The frozen-time derivative is \(a(y)\Delta_x S/2\) inside the integral. As \(\varepsilon\downarrow0\), \(S_\varepsilon\varphi\to\varphi\) uniformly by scaling, the Lipschitz bound on \(a\) and Gaussian domination. Uniformly for \(0<u\le1\),
\[
 |S_u(x,y)|\le C G_2(u,y-x),\qquad
 |D_u(x,y)|\le Cu^{-1/2}G_2(u,y-x).
\]
These follow by absorbing polynomial factors in the Gaussian since \(a\le25/16<2\). The latter bound gives integrability. Both sides of the operator identity are finite signed kernels agreeing on smooth compactly supported tests, so the identity extends to bounded Borel tests and can be iterated. After \(k\) defects the unexpanded remainder has sup operator norm at most \(C^k\Gamma(1/2)^k t^{k/2}/\Gamma(1+k/2)\), using the Dirichlet integral and the contraction of \(P\).

Every nonzero kernel product of one \(S\) and \(k\ge1\) defects visits \(Q\), since a defect must have at least one endpoint there. For successive displacements \(v_j\) with durations \(u_j\) totaling \(t\), Cauchy–Schwarz on the part from that visit to \(y\) gives
\(\sum_j |v_j|^2/u_j\ge\operatorname{dist}(y,Q)^2/t\).
Replace all \(G_2\) by \(G_4\), extracting the exponential in (1) at a cost \(2^{d(k+1)/2}\). Spatial convolution leaves one \(G_4\), and the same time integral as above bounds each term up to \(C^{k+1}\) factors. Summing over \(k\ge1\) proves (1) and constructs a density version.

Under the unit input write \(Y_i=B_{i/N}\), \(Z_i=\sqrt N(Y_i-Y_{i-1})\) and \(\xi_i=|Z_i|^2-d\). Set \(H(z)=G_4(1,z)/G_1(1,z)\), so \(E H(Z_i)=1\). The derivative of \(G_{(1+v)^2}(t,u)\) at \(v=0\) is \((|u|^2/t-d)G_1(t,u)\), and its second derivative for \(|v|\le1/4\) is bounded in absolute value by \(C G_4(t,u)\). Using (1), Taylor's theorem and \(\log b\le b-1\) gives a simultaneous upper bound on the log likelihood ratio of the true skeleton against the unit input,
\[
 \log \Lambda_f(Y)\le\sum_{i=1}^N \xi_i f(Y_i)+E_Q(Y),\qquad
 E_Q(Y)=C\sum_{i=1}^N H(Z_i)
 \left[h^2\mathbf1_{Y_i\in Q}+\sqrt t\,e^{-\operatorname{dist}(Y_i,Q)^2/(8t)}\right].
 \tag{2}
\]
The uniformity will only be used over a countable family. Since \(h\ge\sqrt t\) for large \(N\), the sum over cubes of the exponential is uniformly bounded at every point, by summing Gaussian tails over lattice shells. Thus
\[
 \sum_Q E_0 E_Q(Y)\lesssim N(h^2+\sqrt t)=O(\sqrt N).
 \tag{3}
\]
No independence between \(Y_i\) and \(Z_i\) enters this estimate.

## A passage with a large right-endpoint score

Let \(U\) be a standard \(d\)-dimensional Brownian motion on \([0,1]\), with independent Brownian increments extended backwards and forwards indefinitely. There are fixed \(A<\infty\), \(\alpha>0\), and a fixed open interval \(J_0\Subset(0,1)\) such that on an event \(\mathcal A\) of positive probability,
\(\sup_{[0,1]}|U|\le A\) and there exists a continuous \(g\), zero outside \((0,1)\), with
\[
 0\le g\le1,\qquad g|_{J_0}=1,\qquad
 \operatorname{Var}_{\mathbb R}(g)\le2,\qquad
 |g(v)-g(w)|\le A|U_v-U_w|^{1+\alpha}\quad(v,w\in\mathbb R).
 \tag{4}
\]
Here \(\operatorname{Var}\) is total variation.

We use the [quantitative cut-time lemma and localized mass construction](../BrownianRange/cut-times.md#quantitative-cut-times-on-a-unit-passage), with the [open cover and finite-horizon details](../BrownianRange/cut-review.md#exceptional-times). The underlying dimension and nonintersection estimates are [Lawler, 1996, Theorem 1.1 and (2)–(3)](https://projecteuclid.org/journals/electronic-journal-of-probability/volume-1/issue-none/Hausdorff-Dimension-of-Cut-Points-for-Brownian-Motion/10.1214/EJP.v1-2.pdf). Apply the lemma to the first three coordinates. In the lemma's notation, take \(1/2+\eta<p<1-\zeta_3\) and two separated ordered subintervals of \(I\) of positive mass. Let \(\tau\) be the first normalized restriction of the measure minus the second, and set \(g(v)=\tau(({-}\infty,v])\). It equals 1 on a fixed gap and has variation at most 2. The mass bound gives \(|g(v)-g(w)|\le C|v-w|^p\) inside the passage. If the difference is nonzero there is an intervening quantitative cut time, so \(|U_v-U_w|\ge c|v-w|^{1/2+\eta}\) there. This gives (4) with \(1+\alpha=p/(1/2+\eta)\). The two outside branches avoid the doubled localization ball with positive conditional probability, so nonzero values stay a fixed positive spatial distance from those branches. The extra coordinates only increase distances and can be bounded on the unit passage with positive probability. All constants and the gap can be fixed by countability. One may take \(\mathcal A\) to require existence in (4) with the additional fixed time Hölder bound on \([0,1]\). The candidate functions then form a compact class and the inequalities are closed under local uniform convergence of paths, giving measurability.

Define \(V_i=\sqrt n(U_{i/n}-U_{(i-1)/n})\), and interpolate linearly the partial sums
\[
 T_n(j/n)=n^{-1/2}\sum_{i=1}^j (|V_i|^2-d).
\]
Jointly \((U,T_n)\Rightarrow(U,\sqrt{2d}\,W)\) with \(W\) an independent scalar Brownian motion. Indeed the vectors \((V_i,|V_i|^2-d)\) are iid with zero means, vanishing cross covariance by symmetry, and last variance \(2d\). Apply the multivariate functional central limit theorem, replacing the interpolated first coordinates by \(U\) using its almost sure uniform continuity. The independent outside increments may be appended in the topology of local uniform convergence. In particular, for any bounded continuous \(F\),
\[
 E[\mathbf1_{\mathcal A}F(T_n)]\longrightarrow
 P(\mathcal A) E F(\sqrt{2d}\,W).
\]
Approximate the indicator in \(L^1\) of the fixed law of \(U\) by bounded continuous functions. This step permits an arbitrary fixed measurable passage event even if its boundary has positive mass.

Let \(b\) be a continuous piecewise linear ramp increasing from 0 to 1 on a closed subinterval of \(J_0\), constant before and after. The limiting Brownian law gives positive probability to \(\|T-b\|_\infty<1/8\), by positive Gaussian densities at the breakpoints and positive small-ball probabilities for the intervening independent bridges. Testing with a continuous nonnegative function supported in this tube shows that for all sufficiently large \(n\), \(\mathcal A\) and the tube event for \(T_n\) occur together with probability bounded below. On their intersection **every** admissible \(g\) satisfies
\[
 n^{-1/2}\sum_{i=1}^n (|V_i|^2-d)g(i/n)
 =\sum_{i=1}^n g(i/n)\Delta T_{n,i}\ge 1-2/8.
 \tag{5}
\]
All nonzero ramp increments have right endpoint in the plateau for large \(n\). Discrete summation by parts bounds the remaining error by the variation times the tube radius, since \(g(1)=0\) and both processes start at zero. This avoids conditioning scores on a trace that already determines them.

## Simultaneous perturbations on many spatial scales

For dyadic \(N^{-3/8}\le r\le N^{-5/16}\), take consecutive disjoint blocks of \(n=\lfloor Nr^2\rfloor\) steps in the middle half of the observation dates, dropping any incomplete block. Write \(R=\sqrt{n/N}\asymp r\). There are \(\asymp r^{-2}\) blocks and \(J\asymp\log N\) levels. Call a block starting at index \(k\) successful when both conditions hold.

* Its start lies at least \(2\epsilon h\) away from the faces of its cube \(Q\), and the observed block stays within distance \(AR\) of that start.
* There are numbers \(g_i\in[0,1]\) zero outside \(k<i<k+n\), satisfying
\[
 |g_i-g_j|\le A(|Y_i-Y_j|/R)^{1+\alpha}\quad(0\le i,j\le N),
 \qquad \sum_{i=k+1}^{k+n}\xi_i g_i\ge\tfrac12\sqrt n .
\]

These are measurable finite feasibility tests by compactness. Each block has success probability bounded below uniformly for large \(N\). Indeed centering, scaling space by \(1/R\) and time by \(1/R^2\) identifies it and its two outside pieces with a restriction of the preceding extended Brownian motion. Apply (4)–(5). The face test loses at most \(C_d\epsilon\) unconditionally by the uniformly bounded wrapped Gaussian density in cell units at a middle-half date. Choose \(\epsilon\) small after fixing the passage probability. No independence among block tests is needed.

For each cube separately sum the values \(-R g_i\) over its successful blocks at every scale. At each scale at most one nonzero term affects any given date. All nonzero data lie at least \(\epsilon h\) inside their assigned cube because \(r/h\to0\) uniformly. Also prescribe zero on the entire exterior of the cube inset by \(\epsilon h/2\). For points separated by \(z\), at most two terms affect their difference per level. At levels with \(r\ge z\) that difference is bounded by \(C z(z/r)^\alpha\) using the all-pairs inequalities. A nonzero datum paired with the prescribed exterior has \(z\ge\epsilon h/2\) and cannot occur at these levels. At finer levels \(r<z\) the bound is \(Cr\). Both series sum to \(O(z)\), giving a Lipschitz bound uniform in the number of levels.

Extend by the infimum of cones of this common Lipschitz slope based at the prescribed data, then take the minimum with zero. The extension matches the nonpositive data, vanishes on the prescribed exterior and has sup norm \(O(h)\). Scale by a fixed small positive constant depending only on the ball and the construction, then convolve with nonnegative smooth mollifiers at arbitrarily small radii below \(\epsilon h/4\). This gives admissible smooth nonpositive perturbations inside \(Q\) approximating the scaled data uniformly.

## Common mass and expected calls

For each \(Q\) fix a countable sup-norm dense family of its admissible smooth nonpositive perturbations supported compactly in its interior, including zero. Such a family exists by separability on the closed cube. Couple the sampler on all these inputs by a common tape. The submeasure of outputs generated without querying in \(Q\) is identical for all inputs of the family, since all jets agree elsewhere. By exactness its density relative to the unit law is at most \(\inf_f\Lambda_f\) almost everywhere, simultaneously by countability. Consequently
\[
 E_0[\#\mathrm{calls}]\ge \sum_Q E_0[1-\inf_f\Lambda_f(Y)].
 \tag{6}
\]
Let \(k_Q(r)\) count successful blocks assigned to \(Q\) and \(S_Q=\sqrt N\sum_r r^2 k_Q(r)\). Each successful block contributes at least \(R\sqrt n/2\gtrsim\sqrt N r^2\) to the negative linear score before the fixed scaling. The preceding approximations and continuity of this finite linear score imply by (2)
\[
 \inf_f\Lambda_f(Y)\le \min\{1,\exp(-cS_Q+E_Q(Y))\}.
\]
Only the linear score needs approximation, since the remainder is uniform. No measurable choice of an extremal input is required. The function \(u\mapsto 1-e^{-\max(u,0)}\) is 1-Lipschitz. By (3) and (6),
\[
 E_0[\#\mathrm{calls}]\ge c'\sum_Q E_0\min(1,S_Q)-O(\sqrt N).
\]

Finally \(\sum_Q E_0 S_Q\gtrsim\sqrt N J\) by the positive success probability. Ignoring success restrictions, two starts \(j\) blocks apart can occupy the same cube only if their Gaussian displacement is \(O_d(h)\). Thus
\[
 E_0\sum_Q k_Q(r)^2
 \lesssim r^{-2}\left(1+\sum_{j\ge1}\min\{1,(h^2/(jr^2))^{d/2}\}\right)
 \lesssim h^2 r^{-4}
\]
since \(d>2\). Cauchy–Schwarz over levels gives
\(\sum_Q E_0 S_Q^2\lesssim NJ^2h^2\lesssim\sqrt N J\).
Truncation at a sufficiently large fixed constant therefore keeps a fixed fraction of the first moment and \(\sum_Q E_0\min(1,S_Q)\gtrsim\sqrt N J\). This proves the claimed lower bound.
