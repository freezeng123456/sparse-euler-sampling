# Exact planar upper bound with grouped spatial refinements

For \(d=2\), \(\|b\|_\infty\le M\), \(\operatorname{Lip}(b)\le H\), the joint grid at \(i/N\) has an exact sampler using
\[
 O_{M,H}\big(1+\log(1+\log N)\big)
\]
expected point evaluations of \(b\), including all rejected trials. The [lower bound](critical-plane.md) is \(\Omega(\sqrt{\log\log N})\). With ideal real arithmetic and the randomness model of the [single-step construction](leaf.md), expected work is \(N^{1+o(1)}\).

The idea is to telescope a spatial interpolation from mesh \(r\) directly to mesh \(r^2\). In the plane the number of occupied coarse squares is reduced by a factor of order \(\log(1/r)\) because of repeated visits. This compensates for the energy cost of routing fine locations to a coarse corner.

## Blocks and reference motion

Write \(\delta=1/N\), and consider a block of \(m\) steps of total duration \(a=m\delta\) from a fixed point \(x\). Under the Brownian reference, the grid positions are \(X_i=x+\sqrt a\,Y_i\), where \(Y_0=0\) and \(G_i=\sqrt m(Y_{i+1}-Y_i)\) are independent standard planar normals for \(0\le i<m\). Put \(\Delta Y_i=G_i/\sqrt m\) and \(b_x(u)=b(x+\sqrt a\,u)\). The part of the log likelihood we first represent is
\[
 S=\sqrt a\sum_{i=0}^{m-1} b_x(Y_i)\cdot\Delta Y_i .
\]

Let \(k=1,2,4,8,\ldots\) run up to the first \(k_*\) with \(r_{k_*}=2^{-k_*}\le m^{-1/2}\). Use half-open aligned squares of side \(r_k=2^{-k}\), writing \(p_k(u)\) for the lower corner of the square containing \(u\). Start with values at \(p_1\), telescope consecutive differences \(b_x(p_{2k})-b_x(p_k)\) for \(k<k_*\), and end with differences \(b_x(Y_i)-b_x(p_{k_*}(Y_i))\).

We decompose \(S\) into scalar terms \(S_j\) with drift-independent majorants \(D_j\ge |S_j|\). Every term costs at most two drift calls. Write \(D=\sum_j D_j\).

* For the initial mesh group rows with the same corner \(p\). The term is \(\sqrt a\, b_x(p)\cdot Z_p\), \(Z_p=\sum_{i:p_1(Y_i)=p}\Delta Y_i\), with majorant \(M\sqrt a\,|Z_p|\).
* At a grouped refinement \(k\to2k\), put \(r=r_k\), \(\ell=r^2\). In each parent \(P\) use the \(p\times p\) lattice of fine lower corners of spacing \(\ell\), \(p=1/r\), with edges oriented right and up. For every fine corner \(u\) choose a unit flow \(\theta(u)\) from the parent lower corner to \(u\) with \(\sum_e\theta_e(u)^2\le Ck\). Use zero for identical corners. Then the difference of the two corner values equals the sum of \(\theta_e(u)\) times the oriented edge differences. For an edge from \(s_e\) to \(t_e\), the term and bound are
\[
 \sqrt a\,(b_x(t_e)-b_x(s_e))\cdot Z_{P,e},
 \qquad H a\ell |Z_{P,e}|,\qquad
 Z_{P,e}=\sum_{i:Y_i\in P}\theta_e(p_{2k}(Y_i))\,\Delta Y_i .
\]
* For the last mesh retain the individual row terms with bounds \(H a\sqrt2\, r_{k_*}|\Delta Y_i|\).

## A sparse implementation of the flows

Here are explicit flows whose edge sums admit an efficient representation. First route unit mass from a lattice vertex \(u\) to the uniform distribution on all \(p^2\) vertices. For successive \(n=2,4,\ldots,p\), in the dyadic \(n\times n\) square containing \(u\), route from the uniform distribution \(\mu\) on its child containing \(u\) to the uniform distribution \(\nu\) on the square. Insert the intermediate distribution \(\sigma\) obtained by spreading each row of \(\mu\) uniformly over that row of the square. In local integer coordinates \(0\le i,j<n\), the horizontal and vertical outgoing flows at \((i,j)\) are
\[
 \sum_{l=0}^i(\mu(l,j)-\sigma(l,j)),\qquad
 \sum_{l=0}^j(\sigma(i,l)-\nu(i,l)).
\]
They vanish on the outgoing boundary. Divergence is \(\mu-\nu\). Each magnitude is at most \(4/n\), and within each child the flows are affine in their respective coordinate and constant in the other. The absolute inner product of levels with sides \(n\le n'\) is at most \(32n/n'\) by support size and these bounds. Summing geometrically gives squared norm at most \(96k\). Subtract the route from \(u\) from the route from the parent corner, yielding \(\theta(u)\) of squared norm at most \(384k\).

For the aggregated vectors in a parent, place source weights \(-\Delta Y_i\) at the corresponding fine corners and their opposite total at the parent corner. The weights sum to zero, so the uniform sinks cancel. Build the dyadic tree only down to source vertices, storing also empty siblings. In each node sum the four child weights and apply the displayed formula by linearity to the four child-uniform masses, whose total weights are those child weights. This adds a pair of affine vector functions on each child. Propagate the ancestor affine functions down the tree, translating coordinates as needed. A terminal tile is either an empty child or a singleton. On each such tile all horizontal outgoing vectors \(Z_{P,e}\) form an affine function of the horizontal coordinate alone, and likewise for vertical vectors. Missing boundary edges can be included with vector zero.

For each tile and orientation replace the edge majorant magnitudes \(|Z_{P,e}|\) by their maximum on the tile, computable at the two endpoints of the coordinate interval. Include this replacement in \(D\) from here on. The maximum squared of an affine vector on a uniform grid is at most four times its mean square. Indeed the mean square is the squared midpoint value plus the squared slope times the coordinate variance, which is at least a third of the squared half-range of the coordinate. Apply Cauchy–Schwarz to an endpoint value. Singletons are immediate. The resulting bound for the total at a level is therefore at most twice the Cauchy–Schwarz estimate with the true edge vectors. To test all edges of a tile and orientation together, use a Poisson count with rate equal to the sum of the equal edge rates and choose a uniform vertex of the tile per mark.

At a refinement the tree has \(O(mk)\) nodes, since at most \(2m\) source vertices occur across all parents. Grouping parents by sorting and inserting vertices by their successive quadrant choices costs \(O(m(\log(2m)+k))\) operations. The affine updates cost constant work per node. Across refinements this costs \(O(m\log^2(2m))\), as does sorting and grouping the initial mesh. Floor operations for Gaussian coordinates may alternatively be implemented by exponential search and bisection, with the expected cost discussed below.

## Occupancy and aggregated edge scores

For a grouped refinement let \(B_k\) count parent squares hit by the starting dates \(Y_0,\ldots,Y_{m-1}\). Then
\[
 E\exp(c k r_k^2 B_k)\le C .
 \tag{1}
\]
Indeed \(m r_k^2>1\). Starting anywhere in a square, the expected number of visits over the next \(m\) steps is at least \(c m r_k^2 k\), by summing \(c m r_k^2/j\) from lag \(\lceil m r_k^2\rceil\) to \(m\) using the Gaussian density. Extend the walk to \(2m\). At first hit of any square by time \(m-1\) use this lower bound and sum over squares. This gives \(E B_k\le C/(k r_k^2)\) uniformly in the initial position. Each time a further \(\lceil 2C/(k r_k^2)\rceil\) distinct new squares have been visited, the strong Markov property and the uniform mean bound make the probability of another such group at most \(1/2\). This geometric tail proves (1). For the initial mesh use the same argument if \(m>4\), or \(B_1\le4\) otherwise.

At a grouped refinement write \(Z_k=(Z_{P,e})_{P,e}\) as one Euclidean vector, using a distinct index per parent even for shared edges. Its squared norm is the sum of squared component norms. Then
\[
 E\exp(c\|Z_k\|^2/k)\le C .
 \tag{2}
\]
Each successive row adds a conditionally centered Gaussian with covariance of trace at most \(v=C_0 k/m\) by the flow energy bound. For any current vector \(z\) and this next increment \(U\),
\[
 E[\exp(\lambda\|z+U\|^2)\mid\mathrm{past}]
 \le (1-2\lambda v)^{-1/2}
        \exp\left(\frac{\lambda\|z\|^2}{1-2\lambda v}\right)
 \qquad (2\lambda v<1).
\]
Diagonalize the covariance and use \(\prod_l(1-2\lambda v_l)\ge1-2\lambda\sum_l v_l\) for its nonnegative eigenvalues. Only finitely many coordinates occur at each step. Iterating from the last row gives the bound \((1-2m\lambda v)^{-1/2}\) when \(2m\lambda v<1\), proving (2). The same argument applies to the initial vector \((Z_p)_p\) with \(k=1\) because a row has just one active corner.

Each occupied parent has \(O(r^{-2})\) edges. Thus the majorants at this refinement sum to at most
\[
 C H a\,r\sqrt{B_k}\|Z_k\|
 \le C' H a\big(k r^2 B_k+\|Z_k\|^2/k\big).
 \tag{3}
\]
Here one can take \(C=2\sqrt2\) and \(C'=2\), including the tile maxima. The right side divided by \(a\) has a uniformly bounded exponential moment at a fixed positive coefficient, by (1), (2) and Cauchy–Schwarz. The initial mesh costs at most \(M\sqrt a\sqrt{B_1}\|(Z_p)_p\|\) in majorants, with the same conclusion after division by \(\sqrt a\). The terminal sum of bounds is at most \(C H a\,m^{-1}\sum_i |G_i|\).

## Exact proposal and acceptance

Use the [single-step exact coin](leaf.md) with \(\alpha=1\), \(t_0=1\), and \(q_i=C_{\rm leaf}\delta(1+|G_i|^2)\). Its expected query bound conditional on the endpoints is \(O(\delta(1+|G_i|^2))\). Define \(F=D+\sum_i q_i\). The quadratic penalty divided by \(a\) has a bounded exponential moment for a small positive coefficient, by Jensen for the empirical mean.

There are \(J=O(1+\log(1+\log N))\) grouped refinements. The preceding bounds and convexity of the exponential give \(E e^{2F}\le C\) whenever
\[
 \sqrt a+(J+2)a\le c_{M,H}.
\]
Indeed use weights proportional to \(\sqrt a\) for the initial mesh and \(a\) for each other component, applying Jensen to their weighted average. No independence between components is needed.

Here are conservative explicit constants. The Gaussian density gives at least \(e^{-1} m r_k^2 k\log(2)/(2\pi)\) expected visits from inside a parent over the next \(m\) dates by the lag sum above. Thus one may use \(C=100\) for the mean count, and \(c=2^{-14}\) in (1). The covariance trace in (2) is bounded by \(768 k/m\), so \(c=2^{-14}\) works there too. The initial mesh satisfies the same bounds at \(k=1\). Combining the two variables by Cauchy–Schwarz and using (3) or the initial bound gives the sufficient choice
\(c_{M,H}=2^{-20}/(1+M+H+C_{\rm leaf})\).

Set \(J_N=2+\lceil\log_2(1+\log_2 N)\rceil\). Choose the largest power of two \(m\le N c_{M,H}^2/(J_N+2)\). Then \(J\le J_N\) and the smallness condition holds. Use consecutive equal blocks, simulating past the end and discarding surplus positions if needed. For bounded smaller \(N\) where the choice is unavailable, or the covariance bound below is not yet satisfied, double \(N\) until it is and keep the original dates. The number of blocks is \(O_{M,H}(1+\log(1+\log N))\).

### A Gaussian proposal with a preliminary drift-free test

A second decomposition of \(S\) makes the proposal inexpensive. Use the [time tree](vector.md#telescoping-euler-likelihood) with Lipschitz exponent one. For a dyadic interval \(v\) write \(G_v\) for its physical Brownian increment divided by the square root of its duration, \(v_0,v_1\) for its children, \(q_v=|v|/2\) for their duration, and \(X_{\ell_v},X_{\mathrm{mid}(v)}\) for the observed left and middle positions. The root term \(\sqrt a\, b(x)\cdot G_{\rm root}\) and the internal terms
\[
 \sqrt{q_v}\,[b(X_{\mathrm{mid}(v)})-b(X_{\ell_v})]\cdot G_{v_1}
\]
sum to \(S\) by successive bisection. Bound these by the respective terms of
\[
 D_t=\tfrac12 M\sqrt a(1+|G_{\rm root}|^2)
       +\tfrac12\sum_v H q_v(1+|G_{v_0}|^2+|G_{v_1}|^2).
\]
Use the cheaper decomposition at each realized path, setting \(D_*=\min(D,D_t)\) and \(F_*=D_*+\sum_i q_i\).

First draw a Gaussian path tilted by \(F_t=D_t+\sum_i q_i\), i.e. from \(e^{F_t}\) times the Brownian reference divided by \(Z_t=E e^{F_t}\). This tilt is explicit. In the orthogonal basis consisting of the root increment and \((G_{v_0}-G_{v_1})/\sqrt2\) at each internal node, each layer's sum of squared increments is the sum of the squared root and all squared contrasts above or producing that layer. Thus \(F_t\) is constant plus a diagonal quadratic with coefficients \(c_j/2\). These are obtained by summing the contributing weights by depth, including \(2 C_{\rm leaf}\delta\) at every coordinate from the step penalties. In particular
\[
 0\le c_j\le M\sqrt a+H a+2 C_{\rm leaf}\delta\le1/2,
 \qquad
 \sum_j c_j=M\sqrt a+Ha\log_2 m+2 C_{\rm leaf}a.
\]
Draw independent centered planar normals of covariance \((1-c_j)^{-1}I\) and invert the tree. The constant part is at most \(\sum_j c_j\), so
\(Z_t\le\exp(C_{M,H}(1+a\log(2m)))=N^{o(1)}\).

Pass a preliminary test with probability \(e^{D_*-D_t}\), restarting the Gaussian proposal on failure without drift queries. The surviving law is \(e^{F_*}\) times the Brownian reference divided by \(Z_*=E e^{F_*}\le E e^F=O(1)\). Use whichever decomposition attained the minimum, writing its terms and bounds as \(S_j,D_j\).

For each term \(S_j\) independently draw a Poisson count of mean \(2D_j\), skipping zero rates. Pass each mark with probability \((1+S_j/D_j)/2\). The joint factor is \(e^{S-D_*}\). For every grid step independently require the exact coin of mean
\[
 \frac{p_\delta(X_i,X_{i+1})}{g_\delta(X_{i+1}-X_i)}
 \exp\{-b(X_i)\cdot(X_{i+1}-X_i)-q_i\}.
\]
The joint accepted sublaw is the exact grid law on the block divided by \(Z_*\), since the frozen terms cancel and the penalties remove the tilt. Restart only this block on failure. Per trial starting after the preliminary test, expected queries are bounded by a constant times \(E[e^F F]/Z_*=O(1)\), using \(F_*\le F\), the Poisson means and the conditional cost of the step coins. The success probability is \(1/Z_*\). Concatenating accepted blocks gives the claimed query count.

Starting before the preliminary test, each full attempt succeeds with probability \(1/Z_t\). Its expected work is \(O(m\log^2(2m))\). The Gaussian transform and preliminary test have the stated cost by the tree sizes. Each normalized \(Y_i\) has bounded coordinate variances under the Gaussian tilt since the covariance operator norm of the increments \(G\) is at most two. Locating mesh indices by exponential search and bisection therefore costs \(O(\log(2m))\) in expectation per position per refinement. Poisson tests can use exponential arrivals, with work linear in tile count plus realized marks. A uniform vertex can be chosen by at most \(O(\log(2m))\) fair bits. Conditional on reaching this phase the expected mark count is bounded, and the step tests have \(O(m)\) expected work by the single-step bound. Multiplying by \(Z_t\) and summing over blocks gives \(N^{1+o(1)}\) expected arithmetic work. This asymptotic estimate carries no practical constant or finite-precision guarantee.
