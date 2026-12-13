# Adversarial review of the matrix upper bound

I found no counterexample to the three query rates or to joint exactness under the stated ideal arithmetic and private coin model. The most delicate step is the uniform error in the random density correction. A jump in the covariance approximation across a cell face would invalidate this step. The proposed continuous interpolation avoids that obstruction. This review assumes the scalar online coin and broad Gaussian recursion lemmas and checks their use in [MATRIX.md](MATRIX.md).

## Arbitrarily small bridge gaps

Write \(a=h_*\), \(E=A_*-A\). On each cell the derivative of the interpolation error is \(O(a^{s-1})\) by Taylor subtraction and rescaling the fixed polynomial operator. Since adjacent face polynomials agree, a line segment can be split at faces to give the same global Lipschitz bound, taking limits for segments lying in a face. Thus for an edge with duration \(v\) and displacement \(\sqrt v\, w\),
\[
 \frac{\|E(q+\sqrt v\,w)-E(q)\|}{\sqrt v}
 \le C a^{s-1}|w|.
\]
An error bound on values alone would leave \(a^s/\sqrt v\), unbounded as \(v\downarrow0\).

Interpolate along \(A_\theta=A+\theta E\) and \(b_\theta=b+\theta(b_*-b)\). For a fixed bridge covariance rate \(Q\), let \(\Phi=F_v/g_{Qv}\), \(\Psi=\sqrt v\,D_v/g_{Qv}\) use these coefficients. On the local indicator with \(Q=\lambda P\), and globally with \(Q=\kappa'I\), there is strict Gaussian slack for all \(\theta\) when \(a\) is sufficiently small. Differentiating the inverse and log determinant costs \(O(a^s)\). Differentiating the quadratic exponent costs \(O(a^s|w|^2)\). The drift error is \(O(a^{s-1})\) and the covariance increment satisfies the displayed inequality. Absorbing the resulting polynomials yields
\[
 |\Phi|+|\Psi|+a^{1-s}(|\partial_\theta\Phi|+|\partial_\theta\Psi|)
 \le C e^{-\delta |w|^2}
\]
for a common \(\delta>0\). The proposal, times, indicators and chart stay fixed. Each backward gap contributes at most \(2\sqrt t\) in addition to \(\Psi\). Including the order weight \(2^j\), the product difference is bounded by
\[
 C(j+1)a^{s-1}(4C\sqrt t)^j
 \exp\!\left(-\delta\sum_i |w_i|^2\right).
\]
On the broad bridge multiply this by at most \(C t^{-A_0^2/(2\lambda m)}\). Exit implies \(\sum_i |w_i|^2\ge R^2/t\), absorbing that power of \(t\). For \(4C\sqrt t\le1/2\) the resulting bound is \(O(a^{s-1}\sqrt t)\) uniformly for \(j\ge1\). The fresh uniform comparison therefore needs true vertex values with conditional probability \(O(a^{s-1})\) even after conditioning on the order and vertices. The interpolation cost plus direct comparisons is \(O(a^{-2}+\sqrt N a^{s-1})\).

## Local chart and acceptance

Independent matrices have expected product \(B^j\) in the specified order. Their norm bound controls the scalar mark even when a realization is nonsymmetric. The Poisson success probability including the fair bit is \(\exp(\ell-S)/2\). The ratio of the required passing reserve to available zero-mark mass is \(C_0t^\beta e^S=O(t^{3\beta/4})\). Reassigning the two equal reserves changes the conditional mean by \(E[Y]/(2e^S)\). The outer gate cancels the full chart denominator, yielding the same joint acceptance density \(p_t(x,y)/K_*\) in both regions.

One implementation clarification matters. The bit client asks only for in-chart values, but the online service can evaluate auxiliary nodes outside that chart. A global elementary extension avoids any need to integrate a smooth cutoff numerically. For \(r=|B_{ij}|/e\), use \(f(r)=r\) through 3 and \(f(r)=4\) from 4 onward. Between them take
\[
 f(r)=r+(4-r)\frac{(r-3)^k}{(r-3)^k+(4-r)^k},
 \qquad k>\lceil s\rceil+1
\]
with integer \(k\). Replace the entry by \(e\,\operatorname{sgn}(B_{ij})f(r)\). This has the requisite smoothness, agrees on the chart and keeps probabilities in \([1/4,3/4]\).

## Borel drift and adaptive calls

The Girsanov integrand is bounded. To avoid choosing conditional versions simultaneously over times, fix deterministic time \(u\) and any bounded past variable \(H\). Set \(\mu_v(D)=E[H\,1_{\{X_{u+v}\in D\}}]\). Itô's formula gives the signed measure identity \(\mu_v=\mu_0 F_v+(\mu*D)_v\) for each \(v\), initially on smooth tests. The integrated defect bound extends it to measures. Iteration leaves TV error at most \(\|H\|_\infty(Cv^\beta/\beta)^{j+1}\), so \(\mu_v=\mu_0p_v\) for short times. This proves the conditional transition result without any continuity of the drift. The final vertex uses only \(A\), allowing pointwise composition by continuity there.

The Gaussian weights in the range argument apply to client locations and bridge vertices. Auxiliary interpolation nodes can be much farther away and are charged per occupied cell instead. Fixed inputs and private caches allow replacement of the coin services by independent tapes when computing the law of these requests. Rejected proposals reuse the same start. The bounded mean proposal count and the Gaussian moments therefore control all requests, with no independence assumption on the eventual set of occupied cells.
