# Exact sampling of stochastic volatility along an observed driver

Let \(Y\) be standard Brownian motion in \(\mathbb R^d\), \(B\) an independent scalar Brownian motion and \(X_t=\int_0^t\sigma(Y_u)\,dB_u\). Sample the joint skeleton of \(Y,X\) at \(i/N,\ 1\le i\le N\). The oracle gives exact point values of \(\sigma\) anywhere. Assume known \(0<m\le\sigma\le M\) and a known global \(C^s\) bound, using Hölder regularity between integer orders and allowing \(C^{k-1,1}\) at \(s=k\). No periodicity is needed. With free computation and independent randomness, including Gaussian draws, the following are uniform **upper bounds** on expected calls including setup, with \(\ell=\log(2N)\).

| | \(d\ge3\) | \(d=2\) |
|---|---:|---:|
| \(0<s<1\) | \(N^{1-s/2}\) | \(N^{1-s/2}/\sqrt\ell\) |
| \(s=1\) | \(\sqrt N\,\ell\) | \(\sqrt N\) |
| \(s>1\) | \(N^{1/(1+s)}\) | \(N^{1/(1+s)}\ell^{-s/(1+s)}\) |

The conditional Gaussian representation below uses independence of the integrator. It does not apply directly to \(dX=\sigma(X)dB\).

## From variances to a batch of coins

First sample the Brownian grid. Conditional on continuous \(Y\), the standardized increments \(\sqrt N\,\Delta X_i\) are independent centered normals of variances \(V=N\int_{(i-1)/N}^{i/N}\sigma^2(Y_u)\,du\). Fix \(0<a<m^2\le M^2<b\), put \(c=1-a/b\), and use coins
\[
 p(y)=(b-\sigma^2(y))/(b-a)\in[\eta,1-\eta]
\]
for fixed \(\eta>0\). A coin at an independent uniform time in the interval has conditional mean \(w=(1-V/b)/c\).

Propose \(z\sim N(0,b)\). Require all successes in a word whose negative binomial length \(K_0\) satisfies \(E[t^{K_0}]=\sqrt{(1-c)/(1-ct)}\). Independently draw \(\operatorname{Pois}(z^2 c/[2b(1-c)])\) marks. Each mark rejects on **all** successes in a fresh word of length \(j\ge1\) with law \((1-c)c^{j-1}\). The two tests jointly pass with probability
\[
 \sqrt{a/V}\exp[-z^2(1/V-1/b)/2],
\]
by substituting \(w\) into the generating functions. The successful density is \(\sqrt{a/b}\) times the target density. Thus a fresh conditional Brownian bridge may be drawn on every retry, since the success probability is independent of the bridge. Only finitely many time evaluations of this bridge are needed.

In round \(j\ge0\) generate all word lengths and times before any bits, one trial for each unfinished date. The expected number of bits is \(O(n)\) with \(n=N(1-\sqrt{a/b})^j\). The number per active date has moments of every order, independently of its endpoints. Given the grid, activity at each date has probability \(n/N\). A round's bridges can be extended over unused dates to a path with unconditional Brownian law. Stop batching at \(n<N^\xi\) and use direct calls thereafter, costing \(O(N^\xi)\) in total, for any fixed \(0<\xi<\min(1/2,1/(1+s))\). All bounds below sum over the other rounds by geometric decay.

Write \(D=\ell\) in the plane and \(D=1\) otherwise. At cube size \(r\le N^{-\alpha}\) for any fixed \(\alpha>0\), the expected number of cubes touched by a Brownian path by time 1 is \(O(1/(D r^2))\). After a first hit the expected time in the triple cube over the next unit interval is at least \(c_d\int_0^1\min(1,r^d t^{-d/2})dt\gtrsim Dr^2\) by the strong Markov property. Sum using bounded overlap through time 2.

## Point coins

Here is the interpolation estimate from [SmoothSpeed](../SmoothSpeed/upper.md) in batch form. For expected batch size \(T\), let \(L_r\) bound the expected number of occupied cubes at scale \(r\). On cubes of side \(H\) evaluate tensor interpolation of degree \(\lceil s\rceil-1\) per coordinate, at cost \(O(L_H)\). Telescope through successive halvings. Each detail from \(2r\) to \(r\) is a sum of a bounded number of bounded child Lagrange basis functions times coefficients bounded by \(C r^s\), by Taylor approximation. Each coefficient costs \(O(1)\) calls. For \(s<1\) take lower corners as nodes so one can stop once all locations are grid points.

Assign masses \(q_r\ge C_*r^s\) totaling \(R\le\eta\), taking \(H\) small. With remaining mass use the coarse probability minus \(R/2\), divided by \(1-R\), valid by uniform approximation. On selecting a detail choose one basis by absolute weight divided by a fixed bound on their sum, using a fair bit for unused weight. Return a sign with mean twice the selected coefficient times this fixed bound divided by \(q_r\), reversing it for negative basis values. Probability of a positive sign gives the desired telescoping correction. Take \(C_*\) large enough for absolute sign means \(\le1/2\). Group requests by level, cube and basis index before generating signs. For \(k\) signs with unknown mean in \([-\beta,\beta]\) the two endpoint product laws have common mass at least \(1-C\beta\sqrt{k}\) by Pinsker. Their pointwise minimum is dominated by all intermediate laws by log concavity. Draw from this common part without calls, otherwise evaluate the coefficient and draw from the residual. Thus the expected cost at the detail is
\[
 O\left(r^s\min\{T,\sqrt{L_r T/q_r}\}\right)
 \tag{1}
\]
by Cauchy–Schwarz and the mean \(Tq_r\) level requests. All choices precede the signs.

For \(s>1\) take \(H\asymp(nD)^{-1/(2+2s)}\). Add a small fixed multiple of \((r/H)^{s-1}\) to the minimum masses. With \(T=O(n)\) and \(L_r=O(1/(Dr^2))\), (1) sums to \(O(\sqrt{n/D}\,H^{s-1})=O(1/(DH^2))\). For \(0<s<1,\ d\ge3\), take \(H\asymp n^{-1/4}\) and add a small multiple of \((n^{-1/2}/r)^{1-s}\) for \(r\ge n^{-1/2}\). Use the second bound there and the first below, giving \(O(n^{1-s/2})\).

At \(s=1\), threshold independent unit-variance normals of means \(g(y)=\Phi^{-1}(p(y))\) at zero. This \(g\) is uniformly Lipschitz. For \(d\ge3\) use half the variance for means \(\tilde g_i=g(c_i)\) with \(c_i\) the lower corner of the finest cell containing \(y_i\), from \(H=n^{-1/4}\) halved down to mesh \(\le n^{-2}\). Use the other half for means \(g(y_i)-\tilde g_i\) rowwise. The [Gaussian shift lemma](../Shear/lower.md) simulates a normal of constant positive variance given an unbiased mean estimator bounded by \(A\), costing \(O(A+A^2)\) expected estimator draws. Thus the second part costs \(O(n\,n^{-2})\).

For the first part decompose the batch index space into root constants and successive orthonormal dyadic contrasts, completing by directions with zero mean shift inside finest cells. For each unit contrast \(u\) on a parent of size \(r\) with \(k\) points, estimate \(\sum u_i(\tilde g_i-g(y_0))\) by drawing proportional to \(|u_i|\), where \(y_0\) is its corner. The estimator is bounded by \(C r\sqrt k\). At roots use the same estimate after evaluating the corner term. With \(O_d(1)\) contrasts per parent each level costs \(O(\sqrt{L_r n}\,r+n r^2)\) by the shift lemma. Apply the inverse orthogonal transform. Total cost is \(O(\sqrt n\,\ell)\).

For \(d=2\) use the [planar grid-flow lemma](../BrownianRange/proof.md#planar-endpoints-upper-bound-by-a-grid-flow) with all weights one. It samples these independent normals on any \(k\) points of an \(H\)-square at \(O(1)\) expected calls when \(H^2 k\log(2k)=O(1)\), by representing the log likelihood's linear term by square-grid flows and testing it with Poisson marks. Take \(H^2=n^{-1/2}/\ell\), splitting occupied squares into groups of at most \(\lceil\sqrt n\rceil\) points. There are \(O(\sqrt n)\) expected groups.

## Rough planar inputs require averaging over probe locations

For \(d=2,\ 0<s<1\), the direct use of (1) below \(N^{-1/2}\) loses part of the logarithmic gain. Here we integrate out the locations before generating the bits. Put \(\delta=N^{-1/2}\). On each active date sort **all** its trial times and sample bridge values halfway between consecutive times. Conditional on these separators and the endpoints, probe locations are independent Gaussians of densities \(f=N(\mu,\tau^2 I_2)\), with different parameters per probe. For a probe between separators at time distances \(u,v\) (using endpoints at the extremes), \(\tau^2=uv/(u+v)\). Thus \(\tau\le\delta\), and \(\tau^2/\delta^2\) is at least one quarter of the smaller neighboring gap in unit-interval coordinates.

**Reduction to shared tent averages.** Let \(\psi(x)=\prod_{j=1}^2(1-|x_j|)_+\), and for \(z\in h\mathbb Z^2\) put \(\psi_{h,z}=h^{-2}\psi((\cdot-z)/h)\). Write \(F_h(z)\) for the average of \(f\) on the centered \(h\)-square and let \(I_hF_h\) be its bilinear interpolant. This density is a mixture of \(\psi_{h,z}\) with masses \(h^2 F_h(z)\), corresponding to rounding \(N(\mu,\tau^2 I_2)\) to the nearest node. Take \(h_0\) the largest \(\delta 2^{-l}\) at most \(\epsilon\tau\), with a small fixed \(\epsilon>0\). Telescope from \(I_{h_0}F_{h_0}\) to \(f\). By bilinear reproduction, a finer level \(h=h_0 2^{-l},\,l\ge1\), has signed masses
\[
 d_{h,z}=h^2[F_h(z)-I_{2h}F_{2h}(z)],\qquad
 |d_{h,z}|\le C (h/\tau)^2 P_h(z)
\]
where \(P_h\) is the rounded \(N(\mu,16\tau^2 I_2)\) law. Indeed both operations reproduce affine functions, and the Hessian within \(4h\) of \(z\) is bounded by \(C\tau^{-4}\exp(-|z-\mu|^2/(4\tau^2))\). The rounded wider law dominates a constant times \((h/\tau)^2\) times this exponential. This also proves absolute summability and the telescoping limit in \(L^1\), since the interpolants converge pointwise.

Fix \(0<\kappa<\eta\), set \(p_*(y)=1/2+(p(y)-1/2)/(1-\kappa)\), and let \(b_{h,z}=\int p_*\psi_{h,z}\). With probability \(1-\kappa\) use a base rounded node at \(h_0\) and its \(b\)-coin. Otherwise select \(l\ge1\) with probabilities \(a_l=3\cdot4^{-l}\), draw \(z\) from \(P_h\) and use probability
\[
 \tfrac12+\frac{(1-\kappa)d_{h,z}}{\kappa a_l P_h(z)}(b_{h,z}-\tfrac12).
\]
The multiplier has modulus at most one by choosing \(\epsilon\) small, so use a fair coin or the \(b\)-coin, possibly reversed. The total mean is \(\int p f\), since each signed detail has zero mass. All weights are known Gaussian rectangle probabilities and arithmetic. This leaves only shared tent coins to generate, with independent node choices per probe.

**Counts and costs.** Group requested coins by \(h\) and \(k=1+\lfloor |z-y|/\delta\rfloor\) where \(y\) is the date's starting point. Write \(T_{h,k}\) for the expected count. For every \(0<a'<2\) and \(A>0\),
\[
 \sum_{h,k}T_{h,k}(\delta/h)^{a'} k^A\lesssim n. \tag{2}
\]
Indeed the level tail is \(4^{-l}\). Given the time configuration, averaged over endpoints and separators, \(\mu-y\) is centered Gaussian with coordinate variance at most \(\delta^2\) by conditional expectation. Rounding either Gaussian gives uniformly bounded moments of \(k\). The remaining factor \((\delta/\tau)^{a'}\) is integrable because given a total of \(K\ge1\) probes per trial each unit gap has density \(K(1-x)^{K-1}\) and \(a'/2<1\). The resulting polynomial in \(K\) has finite expectation. Activity has constant conditional probability given the grid, so endpoint averaging is valid.

For a group with \(T=T_{h,k}\), use the mixture
\[
 b_{h,z}=(1-\lambda)\frac{p_*(z)-\lambda/2}{1-\lambda}
 +\lambda\left(\tfrac12+\frac{b_{h,z}-p_*(z)}{\lambda}\right)
\]
with fixed \(\lambda>0\) smaller than the slack of \(p_*\). For the first term apply (1) on the grid of nodes, from \(H\asymp\delta^{1-s}\) (a dyadic multiple of \(\delta\)) down to \(h\). For \(h\le r\le H\),
\[
 L_r\lesssim k^2/(\ell r^2).
\]
For \(r\ge\delta\), enlarge the occupied \(r\)-squares of the path by \(O(k)\) grid units. For \(r<\delta\) cover the enlarged occupied \(\delta\)-squares by \(r\)-squares. Add a small multiple of \((h/r)^{1-s}\) to the minimum level masses. The root costs at most \(C\min(T,L_H)\le C\sqrt{TL_H}\), hence by (1) the first term costs \(O(k h^{s-1}\sqrt{T/\ell})\).

For the second term the unknown perturbation from \(1/2\) has an unbiased sample bounded by \(C h^s\), using a single tent point and the node. At one node \(m'\) such bits cost \(O(h^s\sqrt{m'}+h^{2s}m')\) expected calls by the [binomial count lemma](../SmoothSpeed/geometry.md#binomial-counts-from-an-unknown-small-perturbation), followed by a uniform shuffle. Split into blocks of size at most \(c h^{-2s}\) to satisfy the lemma's smallness condition. Bounded \(N\) can always use direct simulation. Summing by Cauchy–Schwarz with \(L_h\) gives the same cost as for the first term plus \(O(h^{2s}T)\).

Finally take \(2(1-s)<a'<2,\ A>3\) in (2). Cauchy–Schwarz and summability of \(\sum_{h,k}(h/\delta)^{a'-2(1-s)} k^{2-A}\) give total round cost
\[
 O\big(\sqrt{n/\ell}\,\delta^{s-1}+n\delta^{2s}\big).
\]
Summing the rounds gives the claimed planar bound. Integrating the independent conditional probes separately preserves the full trial word law. No independence of unsplit bridge positions was assumed.
