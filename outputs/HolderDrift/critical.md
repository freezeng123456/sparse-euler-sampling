# Exact grid sampling needs logarithmically many drift queries

Fix \(d\ge3\), \(M,H>0\). Consider
\[
 dX_t=dB_t+b(X_t)\,dt,\qquad X_0=0,\qquad
 |b|\le M,\qquad \operatorname{Lip}(b)\le H.
\]
An algorithm must sample the exact joint law of \(X_{i/N}\), \(i=1,\ldots,N\), for every admissible input. Its only input-dependent information comes from adaptive point queries to the vector field. Count all queries, including setup and rejected trials. Computation and independent randomness are free.

**Theorem.** Every such almost surely terminating algorithm uses \(\Omega(\log N)\) expected queries **on the zero field**. The proof allows the oracle to return all local derivatives of smooth inputs. In dimension three it suffices to require exactness on \(b=f e_1\), \(f\in C^\infty_c(\mathbb R^3)\), \(f(0)=0\), in the indicated ball. In higher dimensions simply let \(f\) depend on the first three coordinates and project the output onto those coordinates.

The proof uses sums of left endpoint scores on the observed Brownian grid. A local likelihood estimate shows that the unobserved bridges cost only \(O(1)\) in aggregate. The score is large because a drift can change across sufficiently many cut times of the same path that drives it. This last point removes the need for a separate independent Brownian response coordinate.

## Common output law on missed regions

Work in dimension three. Put \(\delta=1/N\), \(Y_i=B_{i\delta}\), and write \(\Delta Y_i=Y_i-Y_{i-1}\). Use the open root cubes \(Q=h(k+(0,1)^3)\), \(k\in\mathbb Z^3\), ignoring their faces. We choose \(h\) below with \(\sqrt\delta\le h\le1\). For each \(Q\) fix a countable sup-norm dense subset \(\mathcal F_Q\) of admissible smooth scalar functions compactly supported in \(Q\), including zero. Such a subset exists by separability of continuous functions on the closed cube. Define
\[
 W_Q(Y)=\sup_{f\in\mathcal F_Q}
     -\sum_{i=1}^N f(Y_{i-1})\Delta Y_{i,1}.
\]
Let \(L_f\) be the grid likelihood ratio for \(f e_1\) relative to zero.

Couple runs using the same random tape. The subprobability law of outputs produced without a query in \(Q\) is identical under all these inputs. Its density relative to the zero-input grid law is therefore bounded by \(\inf_{f\in\mathcal F_Q} L_f\) almost surely, using countability. Since a query can visit at most one open cube, the expected call count obeys
\[
 E_0[\#\text{calls}]\ge
 \sum_Q E_0\left[1-\inf_{f\in\mathcal F_Q} L_f\right].
 \tag{1}
\]
The use of exactness is essential here.

## The bridge error is summable across cubes

We show there are nonnegative grid functions \(D_Q\) such that, almost surely and simultaneously for the above countable families,
\[
 \log L_f\le\sum_{i=1}^N f(Y_{i-1})\Delta Y_{i,1}+D_Q,\qquad
 \sum_Q E_0 D_Q=O(1).
 \tag{2}
\]
It suffices to work at large \(N\). On one step with endpoints \(x,y\), write \(V_s\), \(0\le s\le\delta\), for the conditional Brownian bridge. Set
\[
 R=\sup_{s\le\delta}|V_s-x|,\qquad
 A=\int_0^\delta\frac{|y-V_s|}{\delta-s}\,ds,\qquad
 I_Q=\mathbf1_{\{V[0,\delta]\cap Q\ne\varnothing\}} .
\]
In the bridge filtration \(dV_s=dU_s+(y-V_s)(\delta-s)^{-1}ds\) for a Brownian motion \(U\). Indeed the solution for \(s<\delta\) has centered part \((\delta-s)\int_0^s(\delta-u)^{-1}dU_u\) with the bridge covariance, and the linear conditional mean. The drift has integrable total variation since \(E_{x,y} A\le |y-x|+2\sqrt{3\delta}\).

By bounded-drift Girsanov and conditioning, the step likelihood equals
\[
 E_{x,y}\exp\left\{\int_0^\delta f(V_s)\,dV_{s,1}
                 -\tfrac12\int_0^\delta f(V_s)^2\,ds\right\}
\]
for almost every endpoint pair under the reference law. To identify the integral under conditioning, take dyadic left Riemann sums with mesh \(\ell=\delta 2^{-m}\). Their mean-square error is at most \(3H^2\delta\ell/2\) by the Itô isometry. This is summable over \(m\), giving almost sure convergence under Brownian motion. Disintegrating gives the same almost sure convergence for almost all endpoints. Under each bridge the sums converge in probability to the bridge semimartingale integral by boundedness, continuity and the finite variation bound. Hence the two versions agree. The full likelihood is the product of the step likelihoods by conditional independence of the bridges.

Drop the negative quadratic. Subtract the frozen integral \(f(x)(y_1-x_1)\) from the stochastic integral. The remainder is \(T+F\), where \(T=\int_0^\delta(f(V_s)-f(x))\,dU_{s,1}\) and \(F\) is the finite variation part. Their bounds are
\[
 \langle T\rangle_\delta\le H^2\delta R^2 I_Q,\qquad |F|\le HRA I_Q .
\]
Cauchy–Schwarz, with the exponential martingale \(\exp(2T-2\langle T\rangle_\delta)\) of expectation one, gives
\[
 \log E_{x,y}e^{T+F}
 \le \tfrac12\log E_{x,y}\exp(2\langle T\rangle_\delta+2F)
 \le \tfrac12 E_{x,y}\big[I_Q(e^{2H^2\delta R^2+2HRA}-1)\big].
\]
Define \(D_Q\) by summing the rightmost bound over steps. This estimate is uniform over all \(f\) in the family.

A step hits at most \(C(1+R/h)^3\) cubes. After averaging over the reference endpoints, \(R/\sqrt\delta\) and \(A/\sqrt\delta\) have a joint law independent of \(\delta\). The sum of their squares has a finite exponential moment for a small positive coefficient. For \(R\) use Gaussian maximal tails. For \(A\), time reversal and scaling give the law of \(\int_0^1 |B_s|s^{-1}ds\) after normalization. Apply Jensen to the convex function \(u\mapsto e^{a u^2}\) using the probability measure \(ds/(2\sqrt s)\) and the variables \(2|B_s|/\sqrt s\). Cauchy–Schwarz combines the two estimates without independence. Thus \(e^u-1\le u e^u\) and \(h\ge\sqrt\delta\) bound the expected sum of errors per step by \(C_H\delta\) for small \(\delta\). This proves (2).

Since zero belongs to each family, (1) and (2) imply
\[
 E_0[\#\text{calls}]\ \ge\ \sum_Q E_0[1-e^{-W_Q}]-O(1).
 \tag{3}
\]
Indeed \(1-e^{-(W_Q-D_Q)_+}\ge1-e^{-W_Q}-D_Q\).

## One passage with a signed score

We use the [quantitative cut-time lemma and its localization](../BrownianRange/cut-times.md#quantitative-cut-times-on-a-unit-passage). Its external inputs are [Lawler (1996), Theorem 1.1, bounds on p. 2 and equations (2) and (3)](https://projecteuclid.org/journals/electronic-journal-of-probability/volume-1/issue-none/Hausdorff-Dimension-of-Cut-Points-for-Brownian-Motion/10.1214/EJP.v1-2.pdf). In particular the three-dimensional intersection exponent in the time convention satisfies \(\zeta<1/2\). The quantitative separation used below is proved in the linked lemma.

Let \(U\) now denote three-dimensional Brownian motion on a unit passage, continued independently backward and forward from its endpoints. For constants \(\gamma,c_0,p_0>0\), \(C_0,n_0<\infty\), on any \(n\)-step equispaced grid with \(n\ge n_0\) the following occurs with probability at least \(p_0\). There are scalar values \(g_j\) at the grid points \(U_{j/n}\), zero for \(j\le0\) and \(j\ge n\), satisfying
\[
 \begin{split}
 &\max_{0\le j\le n}|U_{j/n}|\le C_0,\quad |g_j|\le1,\qquad
 |g_i-g_j|\le C_0 |U_{i/n}-U_{j/n}|^{1+\gamma},\\
 &-\sum_{j=1}^n g_{j-1}(U_{j/n,1}-U_{(j-1)/n,1})\ge c_0 .
 \end{split}                                                     \tag{4}
\]
Any finite number of additional grid points on either extension may be included in the pair inequalities, with the same constants.

To prove this choose \(1/2+\eta<p<1-\zeta\). The lemma supplies a nonatomic probability measure \(\mu\) with \(\mu([s,t])\le C|t-s|^p\), supported on a compact set in an interior interval \(I\) such that
\[
 |U_t-U_s|\ge c|t-s|^{1/2+\eta}
 \quad\text{if } [s,t]\subset[0,1]\text{ meets the support}.
\]
The trace on \(I\) lies in a ball whose double is avoided by both extensions, on an event of positive probability. This localization uses transience in dimension three. Any two distinct support times have different positions, so there are two closed subintervals of \(I\) of positive mass with separated images in some coordinate. Label this coordinate one temporarily. Let \(\tau\) be the difference of the two normalized restrictions of \(\mu\), taking the larger first-coordinate values with positive sign. Then \(\int U_{s,1}\,d\tau(s)>0\).

Set \(g(t)=\tau([0,t])\) on the passage, zero elsewhere. It has magnitude at most one. The mass and separation bounds give
\[
 |g(t)-g(s)|\le C' |U_t-U_s|^{p/(1/2+\eta)}
\]
on the passage. The bound extends to external times with a larger constant by avoidance of the doubled ball. Put \(\gamma=p/(1/2+\eta)-1>0\). With \(g_j=g(j/n)\), summing by parts gives
\[
 -\sum_{j=1}^n g_{j-1}(U_{j/n,1}-U_{(j-1)/n,1})
 =\int U_{\lceil ns\rceil/n,1}\,d\tau(s)
 \ \longrightarrow\ \int U_{s,1}\,d\tau(s)>0.
\]
This proves (4) with uniform constants on a positive probability event. Formally the event that (4) is feasible for every \(n\ge n_0\) and every finite extension length in grid steps is a countable intersection of measurable events, since the unknown grid values range over a compact box and the constraints are closed. Taking a countable union over \(C_0,n_0,1/c_0\) positive integers gives a measurable event for each of the three choices of coordinate. The union of these three events covers the positive probability construction. By permutation symmetry the event using coordinate one has positive probability.

## Summing all spatial scales with one Lipschitz bound

Use all dyadic \(r\) between \(N^{-3/8}\) and \(N^{-1/8}\). Write \(J\asymp\log N\) for their number and take \(h=J^{-1/2}\). At scale \(r\), form disjoint consecutive blocks of \(n=\lfloor Nr^2\rfloor\) steps in the middle half of the grid, dropping an incomplete block. There are \(\asymp r^{-2}\) blocks. Put \(R_r=\sqrt{n/N}\asymp r\). For each block translate by its starting point and rescale space by \(1/R_r\), using the rest of the observed grid as the two extensions in (4). Each deterministic block has the required distribution by independent increments.

Call a block successful if (4) is feasible and its starting point is at least \(2a h\) from the faces of its root cube \(Q\). For fixed small \(a>0\), the latter condition fails with probability \(O(a)\), since the density of the starting Gaussian reduced modulo \(h\) in units of \(h\) is uniformly bounded at middle-half dates. This follows by summing the Gaussian density on the lattice. Thus every block succeeds with probability bounded below, without any independence between the conditions. For large \(N\), \(C_0 R_r\le ah\), so every observed point of the successful block stays in \(Q\) at distance at least \(ah\) from its faces.

For each root \(Q\), superpose on the observed grid the scalar values \(R_r g_j\) from all successful blocks assigned to it. Give value zero also to every point outside the cube inset by \(ah/2\). At each level at most one block contributes at each time. For a pair of observed points at distance \(z\), at most two blocks at that level contribute to the difference, bounded by
\[
 C\min\{r,\,z^{1+\gamma}r^{-\gamma}\}.
\]
For a pair involving a prescribed exterior point with a nonzero difference, \(z\ge ah/2\gg r\), so the same estimate holds by boundedness. Summing over \(r<z\) and \(r\ge z\) separately proves a common Lipschitz bound independent of \(J\). In particular repeated positions have consistent values.

For data \(v\) on this prescribed set \(E\) with Lipschitz constant \(K\), the function \(\inf_{u\in E}(v(u)+K|x-u|)\) extends the data with the same bound. It vanishes on the prescribed exterior, hence has norm \(O(Kh)\). Mollifying at arbitrarily small radius keeps the support compactly inside \(Q\) and preserves the bounds. A fixed common positive scaling puts all approximants in the specified \(M,H\) ball. Sup-norm density and (4) now give the pointwise estimate
\[
 W_Q\ge c S_Q,\qquad S_Q=\sum_r r^2 k_Q(r),
 \tag{5}
\]
where \(k_Q(r)\) counts successes assigned to \(Q\) at scale \(r\). Each contribution to the negative left sum is at least \(c_0 R_r^2\) before the common scaling. Only the counts need to be measurable. The supremum is over a fixed countable input family even though the witnesses for (5) can depend on the grid.

## Truncation and conclusion

Uniform positive success probability implies \(\sum_Q E_0 S_Q\gtrsim J\). Ignoring success conditions, starts \(j\) blocks apart at the same level can share a cube only if their Gaussian difference has length at most \(\sqrt3 h\). Therefore
\[
 \sum_Q E_0 k_Q(r)^2
 \lesssim r^{-2}\left(1+\sum_{j\ge1}
        \min\{1,(h^2/(jr^2))^{3/2}\}\right)
 \lesssim h^2 r^{-4}.
\]
Cauchy–Schwarz over the \(J\) levels yields
\(\sum_Q E_0 S_Q^2\lesssim J^2h^2=J\).
Discarding \(S_Q>K_1\) for a sufficiently large fixed \(K_1\) loses at most half the first moment, by \(S_Q\mathbf1_{S_Q>K_1}\le S_Q^2/K_1\). On the retained range \(1-e^{-c S_Q}\gtrsim S_Q\). Equations (3) and (5) prove the theorem.

The argument gives a lower bound for exact joint sampling. It has no uniform positive-TV-error conclusion. The three-dimensional construction uses both the strict inequality \(\zeta<1/2\) and transience. The [planar argument](critical-plane.md) proves a smaller diverging lower bound and leaves the sharp planar rate open.
