# A diverging query lower bound in the plane

In the [exact sampling model](critical.md) with \(d=2\), every algorithm requires
\(\Omega(\sqrt{\log\log N})\) expected queries at zero. This applies even if exactness is required only on smooth compactly supported divergence-free vector fields with the prescribed uniform and Lipschitz bounds. It leaves a gap to the logarithmic upper bound.

We use the [common-submeasure and bridge estimates](critical.md#the-bridge-error-is-summable-across-cubes), equations (1)–(3). In dimension two for vector fields replace \(f(V_s)dV_{s,1}\) by \(b(V_s)\cdot dV_s\), absolute values by Euclidean norms, and the cube hit bound by \(C(1+R/h)^2\). The proof is unchanged. For a fixed lattice of side \(h\ge\sqrt\delta\), \(\delta=1/N\), it gives
\[
 E_0[\#\mathrm{calls}]\ge \sum_Q E_0[1-e^{-W_Q}]-O(1),
 \qquad W_Q=\sup_b -\sum_{i=0}^{N-1} b(Y_i)\cdot(Y_{i+1}-Y_i),
 \tag{1}
\]
where \(Y_i=B_{i\delta}\) and the supremum is over the indicated fields supported compactly inside the open root square \(Q\). A countable dense family gives the same supremum of these scores. The bound holds uniformly over lattice translations.

## Dyadic vortex fields

Set \(K=\lfloor(\log_2 N)/10\rfloor,\ k_0=\lceil\log_2 K\rceil,\ h=2^{-k_0}\) and
\(L=\sum_{k=k_0}^K 1/k\asymp\log\log N\). Take a random translation of the root lattice uniform in \([0,h)^2\) independent of \(Y\). Subdivide dyadically into squares \(P\) of sides \(r_k=2^{-k}\), \(k_0\le k\le K\). Expectations below include the translation. All score bounds in (1) may be averaged over it, since (1) holds for each translation. Measurability also follows by translating a fixed countable dense family on one root.

Fix a nonzero smooth vector field \(\psi\) compactly supported in \((0,1)^2\) with zero divergence, obtained by rotating the gradient of a scalar bump by a right angle. For \(P\) with lower corner \(a_P\), write \(r=r_k\) and set
\[
 f_P(x)=r\psi((x-a_P)/r),\qquad
 S_P=\sum_{i=0}^{N-1} f_P(Y_i)\cdot(Y_{i+1}-Y_i),\qquad
 v_P=-\frac{S_P}{r^2 k},\qquad
 V_P=\delta\sum_{i=0}^{N-1}\mathbf1_{\{Y_i\in P\}} .
\]
Derivatives of \(f_P\) of order \(j=0,1,2\) are bounded by \(C r^{1-j}\). Grid points lie off all faces almost surely. Each fixed level satisfies
\[
 \sum_P E S_P^2=c_\psi r^2,\qquad
 \sum_P E S_P^4\le C r^6 k,\qquad
 \sum_P \Pr(V_P>0)\le C/(r^2k),\qquad
 c_\psi=\int|\psi|^2>0 .
 \tag{2}
\]
For the first, use martingale isometry at fixed translation, then average the uniform phase modulo \(r\). For any starting position \(x\),
\[
 \sup_x E_x V_P\le \delta\sum_{j=0}^{N-1}
       \min\{1,C r^2/(j\delta)\}\le C r^2 k,
 \tag{3}
\]
interpreting the term at zero as one. This uses the planar Gaussian density. Starting anywhere inside \(P\), the corresponding lower bound \(c r^2 k\) follows by summing over \(r^2\le j\delta\le 1/2\). Continue the grid to \(2N\) and apply this lower bound at first hit to obtain the final bound of (2). Ordering the two visit times in \(V_P^2\) and using (3) gives \(E V_P^2\le C r^2 k E V_P\).

For a scalar Gaussian martingale transform \(T_j=\sum_{i<j} g(Y_i)\cdot (Y_{i+1}-Y_i)\) and \(D=\delta\sum_{i<N}|g(Y_i)|^2\), we use \(E T_N^4\le C E D^2\). Indeed expanding fourth powers conditionally gives \(E T_N^4\le6 E[\max_{j\le N}|T_j|^2D]+3 E D^2\), so Cauchy–Schwarz and Doob's fourth moment inequality suffice. For \(S_P\) use \(D\le Cr^2 V_P\) and \(\sum_P E V_P=1\). This proves the remaining estimate in (2).

## A typical observed position has controlled ancestor derivatives

Fix any \(i\in\{0,\ldots,N-1\}\). Let \(P_k\) be the square of level \(k\) containing \(Y_i\). For any scalar weights \(|\beta_k|\le C\) determined by the lattice relative to \(Y_i\), we claim
\[
 \left\|\max_{k_0\le m\le K}\left|
          \sum_{k=k_0}^{m}\beta_k v_{P_k}
        \right|\right\|_{L^2}\le C'\sqrt L .
 \tag{4}
\]
Here the relative lattice means just its phase modulo \(h\) after translating \(Y_i\) to the origin. This phase is uniform and independent of the entire walk by the independent shift. Conditional on it, all the relative squares and weights are fixed. The walk before \(i\), run backward relative to \(Y_i\), and the walk after \(i\) are independent Gaussian walks starting at zero.

In the forward part the score is a left sum on this walk. In the reversed part it is minus a right sum. Replacing each reversed right sum by a left sum costs at most \(C\sqrt\delta(1+r^{-1})\) in \(L^2\) per unnormalized score. Indeed for each reversed increment \(u\) from \(x\), the difference of summands is
\[
 u^\top D f_P(x)u+O(|u|^3/r).
\]
The first term is conditionally centered because \(\operatorname{div} f_P=0\), with conditional second moment \(O(\delta^2)\). The remainder sums to \(O(\sqrt\delta/r)\) in \(L^2\) by the triangle inequality. After normalization the accumulated maximal error is \(O(\sqrt\delta\sum_k r_k^{-3}/k)=o(1)\) by our choice of \(K\). All fields here are translated to the relative coordinates.

For either walk a contiguous sum over levels \(l,\ldots,m\) of the resulting left sums is a Gaussian martingale transform with
\[
 g=\sum_{k=l}^m \frac{\beta_k f_{P_k}}{r_k^2 k}
\]
up to sign. By (3), using the smaller square for each cross term,
\[
 \sup_x E_x D
 \le C\sum_{l\le k\le j\le m}
      \frac{r_j^2 j}{r_k k\,r_j j}
 \le C'\sum_{k=l}^m \frac1k .
\]
The bound holds for every walk length up to \(N\). Ordering the two times in \(D^2\) and applying the Markov property gives \(E D^2\le 2(\sup_x E_x D)^2\) with the supremum for length \(N\). Thus the \(L^4\) norm of this contiguous sum is bounded by \(C(\sum_{k=l}^m 1/k)^{1/2}\).

Interpolate the partial sums linearly on the time axis with one interval of length \(1/k\) per level, starting at zero. The \(L^4\) increment bound is \(C|t-s|^{1/2}\) also for interpolated times by splitting off the at most two endpoint intervals. At mesh \(L2^{-j}\) the maximum absolute adjacent increment has \(L^4\) norm at most \(C\sqrt L\,2^{-j/4}\) by summing fourth moments. Summing these bounds over \(j\ge0\) controls the supremum by dyadic approximation. Combining the two walks and the reversal error proves (4).

## Enforcing a global Lipschitz bound

For each root process squares from coarse to fine. Skip a square and its entire subtree if \(|v_P|>A\sqrt L\) or if the norm of the derivative of the retained ancestor sum \(\sum_{P'\supsetneq P} v_{P'} f_{P'}\) at the center of \(P\) exceeds \(A\sqrt L\). Otherwise retain \(v_P f_P\). Here \(A\) is a sufficiently large fixed constant. The resulting sum within one root has derivative norm bounded everywhere by \(C A\sqrt L\). Indeed consider the deepest retained square at a point. The variation of the ancestor derivative from its center to the point is bounded by
\[
 C A\sqrt L\sum_{l<k} r_k/r_l\le C A\sqrt L
\]
using the second derivative bounds. The last addition contributes at most \(C A\sqrt L\). Faces follow by continuity. The sum has compact support inside the root and sup norm at most \(C h A\sqrt L\). Multiplication by \(c/(A\sqrt L)\) with fixed small \(c>0\) gives an admissible field.

For every \(Y_i\) the probability of ever skipping its branch is at most \(C/A^2\). Indeed (4) applied to each entry of \(D f_{P_k}(Y_i)\) bounds the maximum derivative of the unrestricted ancestor sums there. Taking \(\beta_k=1\) also bounds the largest individual \(|v_{P_k}|\), by differences of consecutive partial sums. Except on a set of probability \(C/A^2\), these two maxima are at most \(A\sqrt L/2\) and \(a A\sqrt L\), respectively, for sufficiently small fixed \(a>0\). The same derivative variation estimate from \(Y_i\) to each center then costs at most \(A\sqrt L/2\). No stopping occurs. Thus, with \(\mathcal B\) the skipped squares at any fixed level,
\[
 E\sum_{P\in\mathcal B} V_P\le C/A^2.
 \tag{5}
\]

To translate (5) into a score estimate, first consider squares with \(V_P\le b r^2 k\), for a small fixed \(b>0\). Cap each score at its first \(\lfloor b r^2 k/\delta\rfloor\) visits, keeping all summands through that many visits. The capped score agrees on the indicated event. Its second moment is at most \(C b r^4 k\,\Pr(V_P>0)\) by the predictable cap and isometry. Summing by (2) bounds the lost second moment by \(C b r^2\). Among the skipped squares with larger occupancy the expected count is at most \(C/(A^2 b r^2 k)\) by (5). Cauchy–Schwarz with the fourth moments in (2) bounds their lost second moment by \(C r^2/(A\sqrt b)\). Choose \(b\) small and then \(A\) large. The retained squares therefore contribute at least \(c' r^2\) in expected sum of squares at every level.

## Final truncation

The allowed field constructed in a root gives the pointwise lower bound
\[
 W_Q\ge Z_Q:=\frac{c}{A\sqrt L}\sum_{k=k_0}^K
     \sum_{\substack{P\subseteq Q\\P\ \mathrm{retained\ at\ level}\ k}}
       \frac{S_P^2}{r_k^2 k}.
\]
Consequently \(\sum_Q E Z_Q\gtrsim\sqrt L\). By Cauchy–Schwarz over the levels, then over the \((h/r_k)^2\) squares per root at a level, (2) gives
\[
 \sum_Q E Z_Q^2
 \le \frac{C K}{L}\sum_{k=k_0}^K
    (h/r_k)^2\frac{r_k^6 k}{r_k^4 k^2}
 \le C K h^2=o(1).
\]
Using \(1-e^{-z}\ge z-z^2/2\) for \(z\ge0\) in (1) proves the claimed lower bound. The full argument uses the exact joint law, including its common subprobabilities on missed regions.
