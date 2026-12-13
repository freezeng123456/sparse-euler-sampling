# A shear separates point access from primitive access

Let \(Y_i=B^2_{i/N}\), \(X_i=B^1_{i/N}-F(Y_i)\), where the two Brownian motions are independent, \(F(0)=0\), and \(F'=f\). Fix a positive-radius ball about zero in bounded \(s\)-Hölder functions on the line, \(0<s\le1\). The conclusions hold also with periodicity and zero period mean imposed, and the lower bounds use smooth periodic inputs. At \(s=0\) read the bound as a uniform bound alone on smooth inputs.

Count all point queries including preprocessing, with unrestricted computation and independent randomization. For every fixed joint total variation tolerance \(0\le\varepsilon<1\), the minimax worst-case expected cost of returning all \(N\) pairs is

| Oracles available | \(0\le s<1/2\) | \(1/2\le s\le1\) |
|---|---|---|
| \(f\) | \(\Theta(N^{1/(1+2s)})\) | \(\Theta(N^{1/(1+2s)})\) |
| \(F\), with or without \(f\) | \(\Theta(N^{2/(3+2s)})\) | \(\Theta(N^{1/(1+2s)})\) |

The upper bounds are exact. The lower bounds allow each available point query to return the full local jet. At \(s=1/2\) both costs are \(\Theta(\sqrt N)\). The shear has unit Jacobian. Its likelihood depends on the unknown map only through
\[
 Z_i=-\sqrt N\,\Delta X_i\mid Y
 \ \sim\ \mathcal N(\sqrt N\,\Delta F(Y_i),1)
\]
independently over dates. Here \(X_0=Y_0=0\) and \(\Delta F(Y_i)=F(Y_i)-F(Y_{i-1})\). In particular fine oscillations of \(f\) can cancel before they perturb the likelihood.

## Lower bounds

### Extracting many independent measurements

Partition the circle into \(L\) blocks and select transitions using only \(Y\). Let \(n_j\) count selections labeled by block \(j\). In the designs below each selected transition has its terminal point in that block modulo 1. Consequently
\[
 \mathbb E\sum_j n_j^2\le C(N+N^2/L).
\]
Indeed the conditional wrapped Gaussian density at lag \(r\) is bounded by \(C\sqrt{N/r}\) for \(1\le r\le N\), by summing translates. Sum the resulting coincidence bound over all pairs of dates. In each design \(L\le C N\) and \(\sum_j n_j\ge cN\) with probability tending to one. Thus for any fixed \(\eta>0\), with probability at least \(1-\eta\) at least \(c_\eta L\) blocks have \(n_j\ge cN/(2L)\). Use Markov on the second moment sum and Cauchy–Schwarz on those blocks.

Each block carries \(m\) independent fair signs \(b_{jq}\), independent across blocks. Write \(S_j=\sum_{q=1}^m b_{jq}\). In each retained block \(n_j\ge cN/(2L)\) we construct a statistic \(W_j\) of the path with conditional law given \(Y,b\)
\[
 W_j\sim\mathcal N(\lambda_j S_j/\sqrt m,1),\qquad
 \lambda_j=\lambda_j(Y)\ge c_*>0,
\]
independent across retained blocks. Set \(a_j=\operatorname{sgn}W_j\) there and zero elsewhere. The joint statistic \(T=\sum_j a_j S_j\) exceeds \(c'_\eta L\sqrt m\) with probability at least \(1-\eta-o(1)\). Given \(Y\), each retained summand has second moment \(m\) and mean at least \(c'\sqrt m\), since \(\Pr(|S_j|\ge\sqrt{m/2})\ge1/12\) by the fourth moment bound \(3m^2\) and the normal sign has mean \(2\Phi(\lambda_j S_j/\sqrt m)-1\). Use independence and \(L\to\infty\).

In every design a query can be answered by revealing at most one sign. Conditional on a sampler's tape and augmented transcript, untouched signs retain their independent priors and the output fixes all \(a_j\). If \(P_j\) denotes the sum of the distinct revealed signs in block \(j\), then
\[
 \mathbb E\sum_j P_j^2\le\mathbb E Q,\qquad
 \mathbb E_{\rm sampler}|T|
 \le\sqrt{L\,\mathbb E Q}+\sqrt{Lm}.
\]
The first inequality follows by adding a conditionally fair sign at each fresh query, stopping at a deterministic cap and using Fatou. For the second apply Cauchy–Schwarz to the revealed contribution and use conditional variance for the remainder. The joint TV distance of signs and output is at most \(\varepsilon\) by averaging. Choosing \(\eta<(1-\varepsilon)/2\) forces \(\mathbb E Q=\Omega(Lm)\), hence this bound in the worst case.

### Rough coefficients with \(f\) access only

Take \(L=\lceil\sqrt N\rceil\), \(m=\lceil N^{1/(1+2s)}/L\rceil\) and \(K=Lm\). In the second quarter of each block place \(m\) equal subintervals, each with one copy of a fixed positive-integral smooth compactly supported bump in local unit coordinates, of amplitude \(aK^{-s} b_{jq}\). In the fourth quarter repeat with negated amplitudes. The resulting \(f\) is zero elsewhere. Its primitive is zero in the first quarter and equals \(c_0 K^{-1-s} S_j\) in the third, with \(c_0>0\) fixed. The derivative and sup bounds \(CaK^{1-s}\) and \(CaK^{-s}\) give the asserted regularity for small \(a>0\), uniformly in all signs. Every \(f\) jet sees at most one sign.

Select even dates starting in the first quarter and ending in the third quarter of the same block. Conditional on the path through date \(i-2\), the first condition has probability bounded below uniformly, since the wrapped increment in units of blocks has standard deviation \(L/\sqrt N\asymp1\). Given such a start the second condition also has uniformly positive probability. Bounded martingale differences give the selection count. Use \(W_j=\sum_{i\ {\rm selected\ in}\ j}Z_i/\sqrt{n_j}\). Then
\[
 \lambda_j=c_0\sqrt{N n_jm}\,K^{-1-s}
 \ \gtrsim\ N L^{-1} K^{-1/2-s}\asymp1.
\]
This proves the \(f\)-only bound through \(s=1/2\). Primitive access would reveal the whole signed sum at one point.

### Rough coefficients with primitive access

Take \(m=1\), \(L=\lceil N^{2/(3+2s)}\rceil\), and use the same bump construction. Even a primitive jet now depends on at most one sign. Select even transitions starting in the first quarter of **any** block and ending in the third quarter of the labeled block. Both conditions have uniformly positive conditional probability when labels are pooled, since the wrapped Gaussian with standard deviation \(L/\sqrt N\ge1\) has a density bounded below uniformly. The preceding \(W_j\) gives \(\lambda_j\gtrsim N L^{-3/2-s}\asymp1\). In particular there is no requirement that a transition stays inside one narrow block.

### Smoother coefficients with either oracle

For \(1/2<s\le1\) take \(m=1\), \(L=\lceil N^{1/(1+2s)}\rceil\) and \(f=a L^{-s} b_{j1}g(u)\) in block \(j\) with local coordinate \(u\). Here \(g\) is smooth, compactly supported in \((0,1)\), of integral zero, and identically one on \([1/4,3/4]\). Select transitions starting at \(u\in[1/3,1/2]\) with \(1\le\sqrt N\,\Delta Y_i\le2\). For large \(N\), \(L/\sqrt N\to0\) ensures both points lie on the plateau. The fraction of eligible starts converges in mean square to \(1/6\). The centered periodic indicator at frequency \(L\) has a primitive bounded by \(C/L\), so its Gaussian convolution at lag \(r/N\) is bounded by \(C\sqrt{N/r}/L\) by integration by parts. Summing over pairs gives mean square error \(O(1/N+1/L)\). The increment condition retains a positive fraction by the martingale difference bound. The same normalized sum gives \(\lambda_j\gtrsim L^{-s}\sqrt{N/L}\asymp1\).

## Exact upper bounds

### Simulating one column

Suppose an independent bounded sample \(U\in[-1,1]\) with mean \(\beta\) costs \(O(1)\) queries. A draw from \(\mathcal N(\theta\beta,1)\), \(\theta\ge0\), costs \(O(\theta+\theta^2)\) in expectation. For \(0<\theta\le1\) propose \(z\) with density proportional to \(\phi(z)e^{\theta|z|}\), obtained by giving a positive-truncated \(\mathcal N(\theta,1)\) draw a fair sign. Draw Poisson marks with mean \(R=2\theta |z|+\theta^2\). At each mark reject with probability
\[
 [\theta |z|-\theta zU+\theta^2(1+UV)/2]/R
\]
using fresh independent copies \(U,V\). The pass probability is \(\exp[-\theta |z|+\theta z\beta-\theta^2(1+\beta^2)/2]\). Thus the accepted law is correct, success probability is at least \(1/(2e)\), and the expected number of marks per trial is \(O(\theta)\). For \(\theta>1\), sum \(\lceil\theta^2\rceil\) independent draws at shift parameter \(\theta/\sqrt{\lceil\theta^2\rceil}\) and divide by that same square root. Zero shifts cost nothing.

For a vector contribution \(c\beta\) with diagonal noise covariance \(D\) positive on its support, use \(\theta=\|D^{-1/2}c\|_2\). Whiten on the support, simulate that one direction as above, add standard independent Gaussian noise on its orthogonal complement, then undo whitening. Independent columns can be added if their assigned noise variances sum rowwise to at most one, filling any remainder by independent noise.

### Finite decomposition

First draw \(Y\) exactly. Work on whole unit intervals covering its range and zero, whose expected total length is bounded by the Brownian maximal inequality. For grid spacing \(1/K\) let \(I_K F\) be linear interpolation. Use
\[
 F=I_L F+\sum_{K=L,2L,\ldots,H/2}(I_{2K}F-I_K F)+(F-I_H F),
\]
where \(H\) is the first doubling of \(L\) at least \(N^2\), allowing \(H=L\). Reserve a quarter of each row's variance for the first term, a quarter for the last, and shares \(\alpha_\ell=c\,2^{-\ell/2}\) totaling at most one half for \(K=L2^\ell\). In all terms the mean to simulate is \(\sqrt N\) times the difference between consecutive endpoint values.

Put \(k=\lceil N^{1/(1+2s)}\rceil\). For \(s<1/2\) take \(L=\lceil\sqrt N\rceil\) with only \(f\), and \(L=\lceil N^{2/(3+2s)}\rceil\) with \(F\) available. For \(s\ge1/2\), take \(L=k\).

**Coarse interpolation.** With \(F\) available evaluate its grid values at expected cost \(O(L)\). Otherwise precompute the left grid approximation \(p\) of \(f\) at spacing \(1/k\), with \(O(k)\) expected calls. The primitive of \(p\) is known and \(|f-p|\le R_0=Ck^{-s}\). The unknown increment of the coarse interpolant on row \(i\) is a sum of terms \(c_{ij}\beta_j\), with
\[
 c_{ij}=\sqrt N R_0 d_{ij},\qquad
 \beta_j=\operatorname{avg}_{\rm cell\ j}(f-p)/R_0 ,
\]
where \(d_{ij}\) is the signed segment length in cell \(j\). A uniform point in the cell supplies the bounded sample. Give each nonzero term variance \(|d_{ij}|/(4|\Delta Y_i|)\). Then
\[
 \mathbb E\sum_j\theta_j^2
 =4N R_0^2\,\mathbb E\sum_i|\Delta Y_i|^2=O(k).
\]
The expected number of columns is \(O(L)\) with \(L\le k\), so Cauchy–Schwarz controls their linear cost too.

**Midpoint corrections.** Each cell contributes a triangular hat of height one times the midpoint discrepancy. This discrepancy has an unbiased sample bounded by \(A_K=C K^{-1-s}\), since it is \(1/(4K)\) times the difference of averages of \(f\) on the two halves. With \(F\) use the discrepancy itself. **For \(f\)-only access and \(s<1/2\)** instead subtract the known discrepancy of the primitive of \(p\), include it in the deterministic mean, and sample the remaining discrepancy by the same formula with \(f-p\). This gives \(A_K=C k^{-s}/K\), an important improvement near \(K=L\).

Divide the sample by \(A_K\) for the column construction. With \(h_j\) the unit hat, \(c_{ij}=\sqrt N A_K\Delta h_j(Y_i)\). At most two hats affect any row, so give each nonzero term variance \(\alpha_\ell/2\). Since the hats are bounded and \(2K\)-Lipschitz,
\[
 B_K:=\mathbb E\sum_j\theta_j^2
 \ \le\ C\alpha_\ell^{-1}
 A_K^2\min\{N^2,\,N K^2\},\qquad
 \mathbb E\sum_j\theta_j\le C\sqrt{K B_K}.
\]
For \(s\le1/2\) use the first estimate. At \(K=L\), \(N^2 A_L^2\lesssim N^2L^{-2-2s}\lesssim L\) for the primitive oracle, and \(N^2 A_L^2\lesssim N^2 k^{-2s}/L^2\lesssim k\) for the coefficient oracle. In both cases the quadratic and linear costs decay geometrically with \(\ell\), since \(A_K\le A_L 2^{-\ell}\) and \(K=L2^\ell\).

For \(s>1/2\) use the second estimate and choose instead \(\alpha_\ell=c_s 2^{-(s-1/2)\ell}\) with sum at most one half. Since \(NL^{-2s}\lesssim L\), both the quadratic and the linear costs decay geometrically.

**Terminal remainder.** In an \(H\)-cell containing \(y\) with local coordinate \(u\), \(F(y)-I_H F(y)\) equals \(u(1-u)/H\) times the difference of averages of \(f\) to the left and right of \(y\) inside that cell. It vanishes at endpoints. Thus its bounded unbiased sample costs at most two calls, or three direct primitive calls. Simulate the residual on each row separately with \(\theta\le C\sqrt N H^{-1-s}\), for total expected cost \(O(1)\). This finite remainder avoids any requirement to draw or combine infinitely many Gaussian variables.

All independent draws are taken conditional on \(Y\) and the fixed input function. Summing the simulated columns and known contributions, filling the unused variance, and cumulatively summing \(-Z_i/\sqrt N\) gives the exact output. These are oracle counts only. Producing the output itself takes at least linear work.

### Higher smoothness

The same smooth-regime rate extends to each fixed \(s>1\) interpreted in the conventional \(C^s\) sense, with bounded derivatives through order \(s\) at integer orders. The lower bound above uses smooth bumps scaled by \(L^{-s}\) and applies unchanged by derivative scaling. For the upper bound put \(d=\lceil s\rceil\). On each mesh cell use interpolation \(J_K F\) of degree \(d\) at the \(d+1\) equally spaced nodes including both endpoints. Use degree \(d-1\) interpolation for the approximation \(p\) of \(f\), at \(d\) equally spaced nodes in each \(1/k\)-cell. Its uniform error is \(O_s(k^{-s})\) by Taylor approximation and the bounded norm of fixed-degree interpolation on the unit interval. The coarse term \(I_L F\) still uses the linear scheme.

Insert \(J_L F-I_L F\) as one additional level with a fixed positive variance share, reducing the other shares by a fixed factor. On each cell this difference is a sum of the \(d-1\) interior Lagrange basis functions times the discrepancies at those nodes. For coefficient access the formula for the terminal remainder above applied at each node with \(H=L\), after subtracting the known primitive of \(p\), gives samples bounded by \(C_s L^{-1-s}\) for the unknown parts. With primitive access this whole upgrade can be evaluated directly in \(O_s(L)\) queries.

Now telescope using \(J_{2K}F-J_K F\) and terminate with \(F-J_H F\). On each parent cell the coarse nodes are a subset of the child nodes. The correction is the sum over the \(d\) new nodes of their child interpolation basis functions times \(F(y)-J_K F(y)\) at those nodes, joining the two pieces of the midpoint basis if needed. Each basis vanishes at the parent boundaries, has sup norm \(O_s(1)\) and is \(O_s(K)\)-Lipschitz. Only \(O_s(1)\) columns touch a row at any level.

At any point \(y\) of a cell, \(F(y)-J_K F(y)\) annihilates all polynomials of degree at most \(d\). Subtract the primitive of the local degree \(d-1\) interpolant \(p_K\) of \(f\) on the cell. The discrepancy is unchanged, and the resulting function has derivative bounded by \(C_s K^{-s}\). Relative to the left endpoint, each needed value is an integral of \(f-p_K\), estimated by the segment length times a single uniform sample. The bounded interpolation weights give a sample of the discrepancy bounded by \(C_s K^{-1-s}\), using \(O_s(1)\) calls including construction of \(p_K\) only when requested. Direct primitive access gives the discrepancy exactly with the same bound. Thus all column estimates and the finite remainder argument apply with constants depending on \(s\).

### Arithmetic overhead

In an ideal model with unit-cost real arithmetic, floor, elementary functions, uniform and Gaussian draws, the construction has an implementation with \(O_s(N\log(2N))\) expected operations and \(O_s(N)\) expected storage. This is an operation count, without a claim about elapsed time. Poisson marks can be generated as arrivals using unit exponential draws, or half the sum of squares of two independent standard normals per arrival.

Sort endpoints once by position. At each correction level scan this list, processing only cells containing endpoints, since other columns are identically zero on the observed increments. Each endpoint contributes to at most two rows and each cell has a bounded number of basis functions. Combine entries from two endpoints in the same row before forming norms. A whitened column needs linear work in its support plus the scalar simulation, by orthogonally projecting a standard normal vector off its unit direction and adding the simulated scalar times that direction. The known primitive of \(p\) can be evaluated in constant time using prefix integrals. The only coarse columns crossing intervening cells arise with \(f\)-only access and \(L\lesssim\sqrt N\), so the expected number of incidences is \(O(N+L\mathbb E\sum_i|\Delta Y_i|)=O(N)\). Free each level after accumulating its row values.
