# The cost of an unknown Lamperti map

Consider the Itô equation
\[
 dX_t=\sigma(X_t)\,dB_t+\tfrac12\sigma(X_t)\sigma'(X_t)\,dt,\qquad X_0=0 .
\]
Let \(f=1/\sigma\) be smooth with known \(0<m<1<M\) and \(m\le f\le M\). The only coefficient access is adaptive point evaluation of \(\sigma\), including preprocessing. Computation, exact real arithmetic and independent randomness are free. The map \(L(x)=\int_0^x f\) satisfies \(L(X_t)=B_t\) by Itô's formula. No values of \(L\) or its inverse are supplied.

**Theorem.** For any fixed \(0\le\varepsilon<1\), the worst-case expected number of coefficient queries to return the joint law of \((X_{i/N})_{i=1}^N\) within total variation \(\varepsilon\) is \(\Theta(N)\). The lower bound holds even if \(f\) is 1-periodic with known mean 1, and each query returns its entire local jet. The upper bound is exact and needs neither periodicity nor equal spacing.

**Common smoothness bound.** For any fixed finite \(s>0\), the proof gives \(\Omega(N^{1/(2s+1)})\) even in a fixed \(C^s\) ball around 1 of any positive radius, imposed on \(f\) or \(\sigma\). Use Hölder regularity at noninteger orders and bounded derivatives at integer orders. This excludes constant cost without claiming the optimal exponent for \(s>0\).

## Exact transition with point evaluations

From \(x\) over duration \(t>0\), propose \(z=x+\sqrt t\,Z/m\), \(Z\sim N(0,1)\). Write \(d=z-x\) and let \(\bar f\) denote the interval average between the two endpoints. The transformed Gaussian transition density divided by the proposal density and by \(M/m\) is
\[
 \frac{f(z)}M\exp\!\left[-\frac{d^2}{2t}(\bar f^2-m^2)\right].
\]
Pass the first test with probability \(f(z)/M\). For the second factor draw \(K\sim\mathrm{Pois}(d^2(M^2-m^2)/(2t))\). At each mark draw independent uniform points \(U,V\) on the segment and reject with probability \((f(U)f(V)-m^2)/(M^2-m^2)\). All marks use fresh randomness. The Poisson generating function gives the required exponential since \(\mathbb E[f(U)f(V)]=\bar f^2\). Restart from \(x\) on any rejection. Success has probability \(m/M\), and even evaluating all marks costs \(1+2\mathbb E K=(M/m)^2\) queries per attempt on average. Renewal gives at most \((M/m)^3\) expected calls per transition. No setup is needed.

## Lower bound by a statistic of the returned path

Use \(s=0\) for the unrestricted theorem. Put \(k=\lfloor N^{1/(2s+1)}\rfloor\), \(\delta=a k^{-s}\) for a small fixed \(a>0\). Thus \(\delta^2 N\asymp k\). Choose a nonzero smooth bump \(h\) compactly supported in \((0,1)\). In cell \(j=0,\ldots,k-1\) modulo 1 put
\[
 H_j(x)=k^{-1}h(k\{x\}-j),\qquad g_j=H_j',\quad
 H=\sum_j b_j H_j,\quad G=H',\quad L(x)=x+\delta H(x),
\]
using independent fair signs \(b_j\). Here \(\{x\}\) is fractional part. Derivative order \(r\) of \(G\) is bounded by \(C_r k^r\), with the same scaling at fractional orders by interpolation. Hence \(f=1+\delta G\) and its reciprocal satisfy the stated bounds for small enough \(a\). The map fixes every cell endpoint, so \(X_i=X_{i/N}\) and \(Y_i=B_{i/N}\) have exactly the same cell index \(C_i\) modulo 1. One query touches at most one sign. This remains true for point calls to \(L\) or \(L^{-1}\), so the lower bound even allows these extra oracles if their calls count toward the same total.

For any proposed path define the observable vector \(W\) using differences between consecutive observations, where \(\Delta H_j(X_i)=H_j(X_i)-H_j(X_{i-1})\) and \(X_0=0\),
\[
 W_j=\sum_{i=1}^N\left[g_j(X_i)-N\Delta X_i\,\Delta H_j(X_i)\right].
\]
Under the true joint law of signs and path we claim, for some \(c>0\),
\[
 \Pr(b\cdot W\ge c\delta N)\longrightarrow1,\qquad
 \mathbb E\|W\|_2^2=O(N).
\]

Indeed, substituting \(\Delta X_i=\Delta Y_i-\delta\Delta H(X_i)\) gives \(W=\sum_i(D_i+\delta R_i)\), where
\[
 D_{ij}=\frac{g_j(X_i)}{f(X_i)}-N\Delta Y_i\,\Delta H_j(X_i),\qquad
 R_{ij}=\frac{g_j(X_i)G(X_i)}{f(X_i)}+N\Delta H(X_i)\,\Delta H_j(X_i).
\]
Given signs and past, Gaussian integration by parts applied to \(H_j\circ L^{-1}\) makes \(D_i\) a martingale difference. Both vectors are supported on \(\{C_{i-1},C_i\}\) and bounded in norm by \(C(1+Z_i^2)\), \(Z_i=\sqrt N\Delta Y_i\), by uniform Lipschitz bounds on \(H,H_j,L^{-1}\). Thus \(\sum_i D_i\) and its signed sum each have second moment \(O(N)\).

Moreover \(b\cdot R_i\ge G(X_i)^2/M\). There is a fixed subinterval \(I\subset(0,1)\) on which \(\{kY_i\}\in I\) implies \(|G(X_i)|\ge c_0>0\), since \(k|X_i-Y_i|\le a\|h\|_\infty\). Its empirical frequency tends to \(|I|\) in mean square. Indeed the centered periodic indicator has a bounded primitive, so convolution at scale \(k\) with a variance-\(t\) Gaussian is bounded by \(C/(k\sqrt t)\) by integration by parts. Conditioning on the earlier point and summing over pairs gives mean square error \(O(N^{-1}+k^{-1})\). This proves the first claim since \(\delta^2N\to\infty\).

For the second, \(\mathbb E\|\sum_i R_i\|_2^2=O(N+N^2/k)\). Diagonal and adjacent pairs contribute \(O(N)\). For \(l\ge i+2\), condition on the Brownian past through \(i\) and on \(Z_l\). Each of \(Y_{l-1},Y_l\) has wrapped Gaussian density bounded by \(C\sqrt{N/(l-i-1)}\) by summing Gaussian translates. Its probability of matching either earlier cell is at most this bound times \(2/k\). Multiplying by \(C(1+Z_i^2)(1+Z_l^2)\), averaging and summing gives the estimate. Since \(\delta^2N\asymp k\), the second claim follows.

Finally choose fixed \(A\) large enough that the two events \(b\cdot W\ge c\delta N\) and \(\|W\|_2^2\le AN\) hold together with probability at least \(1-(1-\varepsilon)/2\) for all large \(N\). Any sampler with error at most \(\varepsilon\) on each input gives this joint event probability at least \((1-\varepsilon)/2\), by averaging conditional TV over signs. Condition on its random tape and transcript, granting it each touched sign. Untouched signs are still independent and fair, and its output is fixed. With at most \(q=c^2\delta^2N/(4A)\) queries the touched contribution is at most \(\sqrt{qAN}=c\delta N/2\) on the norm event. The remaining signed sum has conditional variance at most \(AN\), hence chance \(O(1/(\delta^2N))=o(1)\) to cover the gap. Therefore a constant probability of exceeding \(q\) queries is necessary. The prior average, and hence the worst-case expectation, is \(\Omega(k)\).
