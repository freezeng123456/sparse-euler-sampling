# Exact sampling with an unknown diffusion matrix

## Claim and access model

On \(\mathbb R^d\) observe \(X_{i/N}\), \(1\le i\le N\), starting at zero, for the Itô equation
\[
 dX=b(X)\,dt+A(X)^{1/2}\,dW .
\]
A point call returns one vector b or one symmetric covariance matrix A. A supplied factor can be multiplied by its transpose. Known constants satisfy \(0<mI\preceq A\preceq MI\), \(m<1<M\), \(\|b\|_\infty\le L\). Assume fixed positive-radius global \(C^s\) bounds on \(A-I\), \(s>0\). For \(s>1\) assume a common \(C^{s-1}\) bound on b. For \(s\le1\) bounded Borel b suffices. At integer regularity k one can use \(k-1\) bounded derivatives with Lipschitz last derivative. Dimension and class constants are fixed. Count all oracle calls, including cache construction. Operations, comparisons, elementary functions, matrix algebra and independent randomness are ideal.

For \(d\ge3\) the minimax worst-case expected number of queries for the **exact joint law** has orders
\[
 \begin{cases}
 N^{1-s/2},&0<s<1,\\
 \sqrt N\log(2N),&s=1,\\
 N^{1/(1+s)},&s>1 .
 \end{cases}
\]
For \(s\ne1\) the same orders hold at every fixed joint TV error below one. At \(s=1\) our positive-error lower bound is \(\sqrt N\). The lower proofs use [isotropic coefficients](lower.md) and [cut times at criticality](critical.md). Take \(A=\sigma^2 I\) and b zero. Products preserve the required smoothness by the product rule, after reducing the scalar ball radius. One scalar answer suffices for a matrix reply. The rest of this note proves the upper bounds. It is an oracle result, without a practical timing claim.

## 1. The local density representation

Write \(\omega=\min(s,1)\), \(\beta=\omega/2\). Let \(g_{P h}(w)\) be the Gaussian density of covariance \(hP\). A scalar subscript uses the identity. For \(z=(v-u)/\sqrt h\), put \(R=A(v)^{-1}\) and
\[
 F_h(u,v)=g_{A(v)h}(v-u),\qquad
 D_h=F_h\left[\frac{b(u)^\top Rz}{\sqrt h}
 +\frac{(A(u)-A(v)):(Rzz^\top R-R)}{2h}\right].
\]
The colon is the Frobenius inner product. This terminal freezing is the parametrix used by [Blanchet, Jin and Liu](https://arxiv.org/abs/2610.11330). We need a Hölder extension and a separate way to pay for its coefficient queries.

For every \(\kappa>M\) and \(h\le1\), \(F_h\le Gg_{\kappa h}\) and \(|D_h|\le C h^{\beta-1}g_{\kappa h}\). Indeed the Gaussian ratio is bounded by \((\kappa/m)^{d/2}\exp[-(1/M-1/\kappa)|z|^2/2]\). After scaling by \(h^{1-\beta}\) the bracket grows at most as a constant times \(|z|+|z|^\omega(1+|z|^2)\). All constants can use the separate maxima of monomials times Gaussian densities.

For clarity, existence for the driftless equation follows by continuous Euler approximation. The uniform fourth-moment increment bound \(C|t-u|^2\) gives tightness. For compactly supported smooth test functions the integrated generator error using the last mesh position in A tends to zero in mean by its Hölder bound and the second moment increment estimate. Passing the martingale identities against bounded continuous functions of finitely many past positions to a weak limit gives the martingale problem. Localization to coordinate and quadratic functions identifies the bracket, and multiplying its martingale part by \(A^{-1/2}\) gives Brownian motion. A bounded Girsanov change by \(A^{-1/2}b\) adds the drift.

For any such weak solution apply Itô to \(F_{t-r}f(X_r)\) up to \(t-\epsilon\), testing first against compactly supported smooth f. The frozen kernel tends to the identity uniformly on these tests by Gaussian domination and the uniform modulus of A. The integrable defect bound therefore gives the measure identity \(P=F+P*D\) with time-space convolution. This also holds for conditional expectations given any past with a fixed starting state, by the same martingale argument. Equality of measures extends it to bounded measurable tests, so no continuity of b was used. Iterating for \(C t^\beta/\beta<1\) leaves a remainder bounded in TV norm by \((Ct^\beta/\beta)^{j+1}\) after j defects. The resulting series \(p=\sum_{j\ge0}F*D^{*j}\) determines every conditional transition. It gives uniqueness in law and the Markov property. The endpoint density version is continuous in the final position. For fixed positive gaps integrate first against the spatial variables using Gaussian domination on compact endpoint sets. Dependence on the final position uses only A there. The time-simplex bound then permits dominated convergence. The composition identity thus holds pointwise in the final position.

The [broad Gaussian coin](far.md#spatial-recursion) now applies with these bounds. In its local estimate replace the scalar defect by D, using determinant lower bound \((\kappa/M)^{d/2}\exp[-|z|^2(1/m-1/\kappa)/2]\) for \(F/g_{\kappa h}\). No later recursion uses the scalar structure. For any \(\Lambda>M\) this gives a coin for \(p_t/(K g_{\Lambda t})\) with bounded expected work at every displacement for short t. It will be used directly on unusually long proposals.

## 2. Local covariance and the frozen term

Set \(t=1/N\), \(\Lambda=4M\). Propose \(y=x+\sqrt t z\), \(z\sim N(0,\Lambda I)\). Choose a fixed \(A_0\) with \(A_0^2/(4\Lambda)>2\). The far event \(|z|>A_0\sqrt{\log(1/t)}\) has probability \(O(t^2)\) by a Gaussian exponential moment. On this event use the broad coin directly. In all cases the common acceptance denominator will be \(K_*g_{\Lambda t}\), increasing K by independent thinning if needed.

On the complementary event, choose a positive definite chart center P in a fixed finite net of \([mI,MI]\), by a cached matrix evaluation at the corner of a small fixed starting cube. Write \(U=P^{-1/2}\) and \(\tilde A=UAU^\top\). For any prescribed small \(e>0\) the net, cube size and a fixed radius R can be chosen so \(\|\tilde A-I\|_{op}\le e\) on the entire ball \(B(x,R)\), by the modulus bound. Choose t small enough that y belongs to that ball. Put \(\lambda=1+2e\) and \(B=I-\tilde A/\lambda\). Its entries have magnitude at most \(3e\) there. Write \(u=Uz\), and \(g_{\rm loc}=g_{\lambda Pt}(y-x)\).

To sample the frozen-density factor, simulate independent matrices with entries \(\pm 8e\), each of mean the corresponding entry of B at y. For each entry the required probability is \(1/2+B_{ij}/(16e)\). Outside the valid range, smoothly extend the identity on \([-3e,3e]\) into \([-4e,4e]\) before this affine rescaling. Use the elementary piecewise rational extension in the [matrix audit](matrix-review.md#local-chart-and-acceptance). The client asks only for in-chart values. The service can query auxiliary nodes anywhere. Thus each scalar function is globally \(C^s\) with uniform interior margin, from a fixed finite family. All requested probabilities can be evaluated with one matrix query. Use a private [online coin service](coins.md) for each. Every sampled matrix has operator norm at most \(r=8de\), chosen below 1/4. Products use **fresh independent matrices**. Symmetry of individual realizations is unnecessary.

The identity
\[
 \ell=\log(F_t/g_{\rm loc})=
 \sum_{j\ge1}\left[\frac{\operatorname{tr}(B^j)}{2j}
          -\frac{u^\top B^j u}{2\lambda}\right]
\]
follows from the log determinant and inverse series. Replace powers by products to get unbiased summands. The j-th is bounded by \(s_j=r^j[d/(2j)+|u|^2/(2\lambda)]\). Let \(S=\sum s_j\). Draw a Poisson count of mean \(2S\). At each mark draw j proportional to \(s_j\) and accept with probability one half plus the estimated summand divided by \(2s_j\). The series for S is elementary. The indices are a mixture of geometric and log-series laws, the latter sampled by rejecting geometric draws with probability \(1-1/j\). All marks pass with probability \(e^{\ell-S}\). Add a fair initial gate for a factor one half. This gives a coin for \(F_t/(2e^Sg_{\rm loc})\), with a known passing subevent of mass \(e^{-2S}/2\) and a failing subevent of mass \(1/2\). The number of elementary bits costs \(O(1+|z|^2)\) in conditional expectation.

Here \(2S=-d\log(1-r)+|u|^2 r/(\lambda(1-r))\). Choose e sufficiently small that \(A_0^2r/(m\lambda(1-r))<\beta/2\). Then \(e^{-2S}\gtrsim t^{\beta/2}\) throughout the near region. Also \(2e^S g_{\rm loc}\le K_*g_{\Lambda t}\) for a fixed constant. Indeed the net exponent in \(|u|^2\) after including S is \(-(1-2r)/(2\lambda(1-r))\), and \(|u|^2\ge |z|^2/M\). Use this ratio as the first gate of the near procedure.

## 3. The signed correction and its cost

There is a bounded signed estimate Y of \((p_t-F_t)/g_{\rm loc}\), with \(|Y|\le C_0 t^\beta\). Use [backward gaps and two Gaussian bridges](far.md#application-to-short-transitions-with-a-cached-local-bound) with the following details. Pick order \(j\ge1\) with mass \(2^{-j}\). Generate backward gaps independently at each remaining duration l by taking \(h=lV^{1/\beta}\) for a fresh uniform V. On paths whose vertices all lie in \(B(x,R)\) use bridge covariance rate \(\lambda P\). On these paths the whitened matrices have eigenvalues in \([1-e,1+e]\), giving fixed Gaussian slack against \(\lambda I\). In ratios of F and D to that bridge's Gaussian factors the Jacobians cancel. For the complementary paths use a second bridge with scalar rate \(\kappa'>\kappa>M\) larger than all local rates. Multiply by the endpoint ratio \(g_{\kappa't}/g_{\rm loc}\). Along a path leaving the ball, \(\sum|\Delta x_i|^2/h_i\ge R^2/t\). The slack between \(\kappa\) and \(\kappa'\) absorbs the endpoint ratio, whose logarithm is at most a constant plus \(O(\log(1/t))\) on near proposals. Each branch thus has a product bound \(G(Ct^\beta)^j\) including gap-density corrections. Add both with their respective indicators and multiply by \(2^j\). Decrease the fixed time cutoff so that the geometric bound gives the required \(C_0t^\beta\).

Put \(c=C_0t^\beta/(2 e^S)\). For sufficiently small t it fits inside both reserved subevents. Independently thin each subevent to mass c. On their union replace the old result by a comparison with \(1/2+Y/(2 C_0t^\beta)\). This increases the mean by precisely \((p_t-F_t)/(2 e^S g_{\rm loc})\). The two proposal regions consequently return the desired transition with probability \(1/K_*\). At \(s\le1\) evaluating the correction directly costs \(O(t^\beta)\) calls per proposal in expectation.

## 4. Saving calls for smoother coefficients

At \(s>1\), evaluating every selected correction directly would still cost order \(\sqrt N\). Instead take a dyadic mesh \(h_*\asymp N^{-1/(2+2s)}\). Cache continuous tensor interpolation of A on reached cells, degree \(\lceil s\rceil-1\) per coordinate at equally spaced nodes including endpoints. Use common face values. Interpolate b separately at degree \(\lceil s-1\rceil-1\), using a midpoint at degree zero. Only sup error matters for b. Taylor approximation on each cell and the fixed interpolation norm, with derivative scaling by \(1/h_*\), give
\[
 \|A-A_*\|_\infty=O(h_*^s),\quad
 \operatorname{Lip}(A-A_*)+\|b-b_*\|_\infty=O(h_*^{s-1}).
\]
For the Lipschitz estimate subtract the Taylor polynomial before differentiating the interpolation error. Sum along line segments across the finitely many intersected cell interiors and extend by continuity to faces. The estimates hold for the conceptual full grid. Only cells containing a requested vertex are evaluated. A discontinuous approximation of A could fail here at an arbitrarily short crossing.

Use the same times, bridge vertices and indicators to compute \(Y_*\) replacing A and b by their interpolants **only in the integrands**. For sufficiently fine mesh ellipticity and the Gaussian slack on each part persist, after reserving half of the strict slack above. Uniformly in the random order and all vertices,
\[
 |Y-Y_*|\le C_2 t^{1/2} h_*^{s-1}.
\]
Indeed in the normalized defect \(h^{1/2}D_h\) the increment error of A is divided by \(\sqrt h\) and is bounded by \(C h_*^{s-1}|z|\). The inverse, determinant and Gaussian factor differ by at most \(C h_*^s\) times a polynomial in \(|z|\) against the larger Gaussian. This follows by differentiating along the line between the two positive matrices. All polynomial factors are absorbed in the reserved slack. Thus each normalized factor error is \(O(h_*^{s-1})\) in the same bounds. Telescope the product. Its extra factor \(j+1\) is absorbed by reducing the cutoff in \(G(2C\sqrt t)^j\). For the complementary bridge keep a fixed part of the remaining slack for the exit penalty. This proves the estimate with constants obtained by maximizing the finitely many Gaussian monomials.

Compare a fresh uniform with \(1/2+Y_* /(2C_0\sqrt t)\). Outside an interval of radius \(C_2 h_*^{s-1}/(2C_0)\) about this threshold the exact decision is determined. Inside, evaluate the true coefficients at the vertices and use Y. Each selected correction therefore needs \(O(h_*^{s-1})\) additional direct evaluations on average, since the order has bounded mean. The unconditional total of these calls is \(O(\sqrt N h_*^{s-1})=O(N^{1/(1+s)})\).

## 5. Counting cells under adaptive requests

For any dyadic width \(h\in[\sqrt t,1]\), starting points fit in \(O(h^{-2})\) cells in expectation. Group the true path into time intervals of length at most \(h^2\). In each, the supremum displacement divided by h has bounded d-th moment uniformly, by bounded drift and the martingale maximal moment inequality with bounded bracket. A ball of that random radius spans at most a constant times one plus its normalized radius to the d-th power in cell count. This argument concerns the accepted path only.

At every reached proposal the expected count of requested bits and correction vertices with weights \(\exp(c'|q-x|^2/t)\) is bounded for sufficiently small \(c'>0\), even charging both correction bridges. Gaussian proposals, the geometric order and the Gaussian marginal variances of bridge points prove this after conditioning on the past. The local cache and independent direct calls never inspect hidden bit-service states. Thus the ideal fresh-bit argument gives bounded mean proposals per step and a total of \(O(N)\) expected requests. Requests within h of a start use only its neighboring cells. The others contribute at most \(CN e^{-c'h^2/t}=O(h^{-2})\) further cells. Consequently the [coin lemma](coins.md) applies. Its query bound can also be obtained at criticality with the simpler [one-edge implementation](../SmoothSpeed/general-coins.md), replacing the deterministic cube count in Cauchy–Schwarz by the expected number activated through (1) of coins.md and the stopped variant below.

For this simpler implementation, use root width \(H_0\asymp N^{-1/4}\), terminal width \(N^{-1/2}\) and center probabilities at corners. For an edge of width h let D be uses, U its consumed parent count and E the event of at least one use. Stop the centered parent martingale on its last consumed bit. Its terminal second moment is at most \(EU/4\) and its maximum is zero outside E. Cauchy–Schwarz and the stopped maximal inequality bound the expected maximum by \(\sqrt{\Pr(E)EU}\). Adding the deterministic bias drift gives revelation probability \(O(h(\sqrt{\Pr(E)ED}+H_0 ED))\). Sum using \(\sum\Pr(E)\lesssim h^{-2}\) and \(\sum ED=O(N)\) to get \(O(\sqrt N)\) per level and a summed bias term \(O(NH_0^2)\). Replacing each ancestor by its ideal iid service for this pricing argument is legitimate because the request client only sees consumed bits.

The correction interpolation table costs \(O(h_*^{-2})\) queries by the same cell estimate, counting a bounded number of nodes per cell. The fixed starting cache costs \(O(1)\). Direct tail costs are \(O(Nt^2)\). Summing all charges proves the theorem. For the finite initial set of N below any fixed cutoff use the broad coin alone. Constants may grow rapidly with dimension, ellipticity ratio and regularity data. The argument offers no claim of an efficient floating-point implementation.

The [separate review of the two scalar lemmas](upper-review.md) covers the online probability queries and the large-displacement transition.
