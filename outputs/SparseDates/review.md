# Independent audit of the Euler endpoint result

I found no failure of the leading constant, the sign correction, or the uniform workload claims in [discrete.md](discrete.md) under its exact real arithmetic and full-vector oracle model. Here is a stronger, nonasymptotic lower bound. It also verifies the leading constant independently of the signed series.

## A common mass bound valid at all times

Let \(A_M(\beta)\) be the largest mass of a single measure dominated by all allowed endpoint laws. For every \(M,d\ge1\) and \(\beta\ge0\),
\[
 e^{-\mu_d S_M\beta-\beta^2/2}
 \ \le\ A_M(\beta)\ \le\ e^{-\mu_d S_M\beta}.
\]
Consequently every algorithm exact for every drift has, on **each** input,
\[
 \mathbb E N\ \ge\ \Pr(N\ge1)\ \ge\
 1-e^{-\mu_d S_M\beta}\ \ge\
 \mu_d S_M\beta-\tfrac12(\mu_d S_M\beta)^2 .
\]
Indeed its output measure on the event of no query is independent of the drift and is dominated by every endpoint law. The common mass is a property of the laws. Attaining it algorithmically as a no-query probability would require a separate argument.

### Pointwise minimum

Fix a target \(y\), measure displacement from \(y\) in units of \(\sqrt\Delta\), and let \(\rho=L\sqrt\Delta=\beta/\sqrt M\). Put \(e=(1,0,\ldots,0)\), let \(\phi\) be the standard Gaussian density, and set
\[
 f_1(u,\rho)=\phi((|u|+\rho)e),\qquad
 H_n(w,\rho)=\int\phi(v-w) f_n(v,\rho)\,dv,\qquad
 f_{n+1}(u,\rho)=H_n((|u|+\rho)e,\rho).
\]
For each \(\rho\ge0\) these functions are radial nonincreasing in space. Moreover they are jointly log-concave in space and \(\rho\). For \(f_1\) this follows from convexity of \((|u|+\rho)^2\). The integrand defining \(H_n\) is jointly log-concave, so its marginal is log-concave by the argument below. Rotational invariance and log-concavity give radial monotonicity. For \(f_{n+1}\), the triangle inequality bounds the radius at a convex combination by the convex combination of the radii. Apply radial monotonicity first, then log-concavity on the ray through \(e\). All marginals are finite since \(f_n\) is bounded above by the free \(n\)-step Gaussian, by induction.

From a point with scaled displacement \(u\), the next mean displacement has norm at most \(|u|+\rho\). Induction on the number \(n\) of remaining steps therefore bounds the target density below by \(\Delta^{-d/2} f_n(u,\rho)\). Equality holds for the drift of length \(L\) directed away from \(y\) at each state, with any length-\(L\) direction at \(y\). To apply this pointwise argument to a common measure, use just the countable family of drifts directed away from rational centers \(q\) with value zero at \(q\). On one common full-measure set, its density is bounded by every member's endpoint density. For \(y\ne x\), pass to rational \(q\to y\) in the finite free-bridge likelihood. All intermediate positions avoid \(y\) almost surely. A dominating integrable variable is the exponential of \(\rho\) times the sum of the norms of the scaled free-bridge increments. This gives the same lower envelope almost everywhere. Hence
\[
 A_M(\beta)=\int_{\mathbb R^d} f_M(u,\beta/\sqrt M)\,du .
\]
In particular \(A_M\) is log-concave in \(\beta\) by marginalization.

For completeness, integration preserves log-concavity here by a one-coordinate argument. Fix two values of all retained variables and their convex combination with weight \(s\in(0,1)\). Write \(f,g,h\) for the three positive continuous integrable slices in the variable being integrated, and \(F,G\) for the first two integrals. Let \(T\) match the cumulative probabilities of \(f/F\) and \(g/G\). Then \(T'=fG/(F g(T))\). The change of variables \(v=(1-s)u+sT(u)\), joint log-concavity, and the arithmetic-geometric mean inequality give
\[
 \int h(v)\,dv
 \ \ge\ \int f(u)^{1-s}g(T(u))^s (T'(u))^s\,du
 \ =\ F^{1-s}G^s .
\]
Iterate over coordinates. The Gaussian bounds above ensure finite, continuous slices at every step.

### Slope at zero

Integrating the free-bridge likelihood of the minimizing drift against the free endpoint law restores the unconditioned Gaussian increments. Index those increments in reverse order as \(g_1,\ldots,g_M\), and let \(R_m=\sum_{j=1}^m g_j\). At the step with \(m\) increments remaining the target lies \(\sqrt\Delta R_m\) ahead. The outward drift therefore gives
\[
 A_M(\beta)=\mathbb E e^{-\beta T-\beta^2/2},
 \qquad
 T=M^{-1/2}\sum_{m=1}^M \frac{R_m}{|R_m|}\cdot g_m .
\]
The null events \(R_m=0\) may be ignored. By exchangeability, \(\mathbb E[g_m\mid R_m]=R_m/m\), so \(\mathbb ET=\mu_d S_M\). The bound \(|T|\le M^{-1/2}\sum_m|g_m|\) justifies differentiation at zero for each finite \(M\). Thus \(\log A_M(0)=0\) and its right derivative at zero is \(-\mu_d S_M\). Concavity gives the claimed upper bound for \(A_M\), and Jensen gives the lower bound. There is no exchange of a mesh limit with differentiation.

## Checks on the constructive proof

* **Rounding and empty prefixes.** On a valid rounded cell every continuous gap is at most its rounded gap, so the entire cell lies in the simplex. The weights cancel the proposal density and cell volume. With \(m_0=0\), an independent dummy prefix vector gives the stated rank \(kd\) after projection. It moves no position. Use the same convention in the linear correction and the sign branch, including \(M=m=1\).
* **Sign correction.** The central branch cancels the proposal factor \(1+B\) before changing signs. The central ball alone need not be invariant under a sign change. On \(A\), Cauchy-Schwarz keeps both endpoints in the ball, the queried prefix is fixed and \(h_m|v|/(\alpha p_m)\le1\). Both signs thus have equal reference mass. Their redistribution produces exactly the asserted multiplier, with query probability zero for \(v=0\). The omitted linear term is controlled by damping both vectors, including the dummy when present.
* **Costs.** At \(B>1\) the factory gap \(D/(1+B)\) lies in \((0,1/2)\). Its expected call bound from [the doubling factory](../HiddenMap/FACTORY.md) applies conditional on the proposed endpoint. Each reached draw uses fresh randomness. Even though its cost can be correlated with its own success, the event that the draw is reached is independent of that fresh draw conditional on the endpoint. This justifies multiplying the expected draw count by the mean per-draw work. Likewise division by per-round success \(1/Z\) accounts for restarts without requiring within-round independence. Exact unit-cost arithmetic must cover the factory's unbounded counters and random orders as well as mesh indices.
* **Uniformity.** The \(k=1\) Taylor error uses \(h_m\le\beta/\sqrt M\le\beta\), and every higher order uses \(M\sqrt{s_i}h_{m_i}\le\beta\). For \(a=1/(d+2)\), \((1-2a)^{-d/2}\le e\) and \(\lambda^{d/2}\le\sqrt e\), so the integrated factory bound has an absolute constant for \(\gamma=\beta\sqrt d\le1\). The proposed dimension-dependent radius yields \(C'=O(\gamma^2)\) and \(C'e^{aR_0^2/2}=O(\sqrt\gamma)\). The lower bound above loses at most \(2\gamma^2\). For long horizons with \(\delta=dL^2\Delta\in(0,1]\), \(\lfloor1/\delta\rfloor\ge1/(2\delta)\) gives at most \(1+2\gamma^2\) blocks. If \(\delta>1\), direct stepping uses \(M<\gamma^2\) calls.
