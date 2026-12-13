# Sparse observations of an Euler chain with state-dependent covariance

**Result.** Fix dimension \(d\), horizon \(T<\infty\), and deterministic times \(0=t_0<\cdots<t_n\le T\). Put \(h_i=t_i-t_{i-1}\). The target is exactly the chain
\[
 X_i=X_{i-1}+h_i b_i(X_{i-1})+\sqrt{h_i}\,A(X_{i-1})^{1/2}Z_i,
 \qquad Z_i\stackrel{\rm iid}{\sim}N(0,I_d).
\]
The initial point is given. Each point call returns either \(b_i(x)\) or the full symmetric \(A(x)\). The supplied bounds are
\[
 |b_i(x)|\le L,\qquad 0<mI\preceq A(x)\preceq MI,\qquad
 \|A(x)-A(y)\|_{\rm op}\le H|x-y|^\gamma,\qquad 0<\gamma\le1 .
\]
Drifts may be Borel. Covariance is time homogeneous. With ideal real arithmetic, elementary functions, comparisons, uniform and Gaussian randomness, the endpoint costs **bounded expected calls of each type, uniformly in the step count, mesh and start**. At \(q\) prescribed positive grid dates the joint law costs \(O(q+T/\tau)\) expected calls for an explicit class constant \(\tau>0\) below. All proposals, retries and setup are included. There is no weak approximation argument or continuous-SDE conclusion.

This uses the terminal freeze in [MATRIX.md](../../../outputs/VariableCovariance/MATRIX.md) and the idea of a tilted bridge from [far.md](../../../outputs/VariableCovariance/far.md). The discrete defect, terminal atom and splitting rule below are specific to this chain. In particular the proposed recursion evaluates the single step crossing the time midpoint directly. It works even if that step occupies almost the entire interval.

## 1. Exact finite expansion

Let \(g_V\) denote the centered Gaussian density of covariance \(V\), with a scalar denoting a multiple of the identity. Write \(K_i\) for step \(i\), \(P_{l,r}=K_{l+1}\cdots K_r\) for kernel composition and \(P_{l,l}=F_{l,l}=I\) for the identity kernel. For \(t=t_r-t_l>0\), set \(F_{l,r}(x,y)=g_{t A(y)}(y-x)\). For \(l<i\le r\), put \(v=t_r-t_{i-1}\) and define
\[
 D_{i,r}(x,y)=(K_iF_{i,r}-F_{i-1,r})(x,y)
 =g_{(v-h_i)A(y)+h_i A(x)}(y-x-h_i b_i(x))-g_{v A(y)}(y-x).
\]
Gaussian convolution with the matrix fixed at \(y\) gives this formula, including \(i=r\) where \(K_r I=K_r\). Telescoping gives
\[
 P_{l,r}=F_{l,r}+\sum_{i=l+1}^r P_{l,i-1}D_{i,r}.
 \tag{1}
\]
Iteration ends after at most \(r-l\) defects. When a defect consumes all remaining time, the initial factor is an identity, with no Gaussian density to evaluate. All identities hold pointwise at positive duration using the finite product of step densities as the density version. The bounds below justify absolute integration of each signed term.

### A summable defect

Use \(\kappa=2M\), \(G=(\kappa/m)^{d/2}\), \(\beta=\gamma/2\). At \(v\le1\),
\[
 F_{i-1,r}\le Gg_{\kappa v}(y-x),\qquad
 |D_{i,r}|\le C h_i v^{\beta-1}g_{\kappa v}(y-x).
 \tag{2}
\]
To see this, put \(z=(y-x)/\sqrt v\), \(u=|z|\), \(Q_\theta=A(y)+\theta(h_i/v)(A(x)-A(y))\), \(z_\theta=z-\theta h_i b_i(x)/\sqrt v\), \(0\le\theta\le1\). Differentiate the scaled Gaussian along this segment. The derivative of its log is
\[
 \frac{h_i}{\sqrt v}b_i(x)^\top Q_\theta^{-1}z_\theta+
 \frac{h_i}{2v}(A(x)-A(y)):
   (Q_\theta^{-1}z_\theta z_\theta^\top Q_\theta^{-1}-Q_\theta^{-1}).
\]
Here the colon denotes the Frobenius product. Eigenvalues stay in \([m,M]\), \(|z_\theta|\le u+L\) and \(|z_\theta|^2\ge 3u^2/4-3L^2\). Thus \(g_{Q_\theta}(z_\theta)/g_\kappa(z)\le G\exp(3L^2/(2M)-u^2/(8M))\). Since \(v^{1/2}\le v^\beta\), one may take \(C\ge1\) bounding
\[
 G e^{3L^2/(2M)-u^2/(8M)}
 \left[\frac{L(u+L)}m+\frac{Hu^\gamma}{2}
          \left(\frac{(u+L)^2}{m^2}+\frac d m\right)\right]
 \quad(u\ge0).
\]
After expansion each \(u^a e^{-u^2/(8M)}\) is bounded by \((4Ma/e)^{a/2}\) for \(a>0\), or 1 for \(a=0\). This gives a finite setup using only class constants.

## 2. A local positive coin, including the last gap

Write \(w=(y-x)/\sqrt t\) and \(R=P_{l,r}(x,y)/g_{\kappa t}(y-x)\). To estimate the order-\(j\) part of (1) divided by the same Gaussian, start at right index \(r\), with the left index \(l\) fixed. At each of the \(j\) draws let \(a\) be the current right index and \(s=t_a-t_l>0\). Draw \(s U^{1/\beta}\), with fresh \(U\) uniform on \((0,1)\), and round **up** to the nearest allowed backward gap \(v=t_a-t_{i-1}\). Its exact probability is
\[
 q_i=\frac{v^\beta-(v-h_i)^\beta}{s^\beta}
       \ \ge\ \frac{\beta h_i v^{\beta-1}}{s^\beta}.
\]
Record the factor \(D_{i,a}\), then replace \(a\) by \(i-1\). If time is exhausted before draw \(j\), return zero. If it is exhausted **on** draw \(j\), retain the term with no initial edge. In particular the full-gap mass is \(1-((s-h_{l+1})/s)^\beta\). On a uniform mesh of \(k\) remaining steps the gap length in steps is \(\lceil k U^{1/\beta}\rceil\).

Place the vertices in chronological order on a Gaussian bridge from \(x\) to \(y\) with rate \(\kappa\). Use only the positive gaps, including the initial residual if present. Multiply \(D_{i,a}/(q_i g_{\kappa v})\) over defects and the ratio \(F_{l,a}/g_{\kappa(t_a-t_l)}\) on the residual if present. Each Gaussian uses its own edge displacement. Call the product \(Y_j\). The bridge density is the product of the edge Gaussians divided by \(g_{\kappa t}(y-x)\). Cancelling that density and the gap probabilities proves the required unbiasedness, including a single full-gap defect with no random vertex. By (2),
\[
 |Y_j|\le G\,b(t)^j,\qquad b(t)=Ct^\beta/\beta.
\]
The missing initial factor contributes 1, bounded by \(G\). For independent \(\Pr(J=j)=2^{-j}\), \(j\ge1\), use
\[
 \widehat R=F_{l,r}(x,y)/g_{\kappa t}(y-x)+2^JY_J.
\]
Then \(E\widehat R=R\). If \(b(t)\le1/4\), the absolute correction is at most \(2G b(t)\), hence \(0\le R\le B=2G\) at **every** displacement. Nonnegativity of the mean follows from the chain density. The random estimate can have either sign at large displacements.

For \(|w|\le A_0\), \(F_{l,r}/g_{\kappa t}\ge \ell=(\kappa/M)^{d/2}\exp[-(1/m-1/\kappa)A_0^2/2]\). After choosing \(A_0\) below set
\[
 \tau=\min\left\{1,\left(\frac{\beta}{C}\min\{1/4,\ell/(4G)\}\right)^{1/\beta}\right\}.
 \tag{3}
\]
For \(t\le\tau\) and \(|w|\le A_0\), every realization of \(\widehat R\) lies in \([\ell/2,B]\). This is the only region where the signed estimator is compared to a uniform variate.

## 3. A positive coin for all displacements

For a short interval \(t\le\tau\), the desired coin has mean \(R/C_*(w)\). Define
\[
 \eta=1/(4\kappa),\quad D=2^{d/2},\quad
 k=1/(12 B D^2),\qquad C_*(w)=B+k e^{\eta |w|^2}.
\]
For \(|w|\le A_0\), return a comparison with \(\widehat R/C_*(w)\). For a single step at larger displacement use the explicit Gaussian \(K_r\) for \(P_{l,r}\), so the comparison uses \(R/C_*(w)\) exactly.

For every other large displacement choose the first \(i\) with \(t_i\ge(t_l+t_r)/2\). Split off the **single step** \(i\), leaving \(p\in\{1,2\}\) nonempty flanks of durations at most \(t/2\) each. Under the ordinary rate-\(\kappa\) bridge on these pieces, let \(w_f\) denote each flank's displacement divided by the square root of its duration. Set
\[
 S=E_{\rm bridge}\left[B\prod_f C_*(w_f)\right].
\]
For a subset \(J'\) of the flanks let \(a=|J'|\) and \(s\) be their total duration divided by \(t\). In the expansion of \(S\) this subset contributes
\[
 W_{J'}=B^{1+p-a}(kD)^a(1+s)^{-d/2}
             \exp\left(\frac{|w|^2s}{2\kappa(1+s)}\right).
 \tag{4}
\]
Indeed \(g_{\kappa v}(\Delta)e^{\eta|\Delta|^2/v}=Dg_{2\kappa v}(\Delta)\). Thus the selected flanks have twice their original variance, and convolution yields the endpoint Gaussian of variance \(\kappa t(1+s)\). The middle step always retains its original bridge variance.

Dividing (4) by \(k e^{\eta|w|^2}\) gives exponential factor \(\exp[-\eta |w|^2(1-s)/(1+s)]\). For one selected flank \(s\le1/2\). For two, the prefactor is at most \(BkD^2=1/12\). Consequently
\[
 \frac{S}{C_*(w)}
 \le \frac{B^3}{k}e^{-\eta|w|^2}
      +2B^2D e^{-\eta|w|^2/3}+\frac1{12}.
\]
Choose \(A_0^2=\max\{1,\log(12B^3/k)/\eta,3\log(24 B^2D)/\eta\}\). This choice is independent of \(\tau\). At \(|w|>A_0\) the displayed bound is at most \(1/4\).

* Pass a gate of probability \(S/C_*(w)\), returning failure otherwise.
* On passing, choose \(J'\) with probability \(W_{J'}/S\), then draw the bridge with the variance changes just described. Equivalently this bridge mixture tilts the ordinary bridge by \(B\prod_f C_*(w_f)/S\). For a piece of scalar variance \(v'\) with total remaining variance \(V\), its next point, given current point \(u\), has mean \(u+(v'/V)(y-u)\) and covariance \(v'(1-v'/V)I\). The last point is fixed.
* Return the product of a direct middle-step coin \(K_i/(B g_{\kappa h_i})\) at its actual endpoints and the recursive flank coins. Use independent randomness conditional on these endpoints. The middle probability is valid by the all-displacement bound \(R\le B\) in §2.

Each child contains fewer steps. By finite induction the gate, tilt and denominators cancel, leaving the ordinary bridge expectation of the product of all piecewise \(P/g\) ratios divided by \(C_*(w)\). The kernel composition identity makes this \(R/C_*(w)\). This also explains why keeping the one-step density in the middle matters. In a highly uneven split a single recursive piece occupying almost all of the time would lose the uniform exponential decrease used above.

## 4. Output law and full cost

For each short block propose \(y-x\) from the mixture of \(g_{\kappa t}\) and \(g_{2\kappa t}\) with weights \(B/K\) and \(kD/K\), where \(K=B+kD\). Its density is \(g_{\kappa t}C_*(w)/K\). Apply the preceding coin and restart independently on failure. Every proposal has success density \(P_{l,r}(x,y)/K\), so the accepted law is exact and the mean number of trials is \(K\).

Each visited node has conditional expected child count at most \(2/4\). Thus a trial visits at most 2 nodes in expectation even if both children always run after a passed gate. The local procedure uses at most \(2+2J\) calls to \(A\) and \(J\) calls to \(b\), counting repeated calls without a cache. Since \(EJ=2\), the respective conditional means are at most 6 and 2. A split node or a direct leaf needs at most one of each for its own work. A trial therefore costs at most 12 matrix calls and 4 drift calls in expectation. Summing over the geometric restart tail costs at most **\(12K\) matrix calls and \(4K\) drift calls per short block**. Each reached trial uses fresh randomness, so this calculation does not require cost to be independent of success.

The number of probes per block even has a uniform exponential tail. Preassign independent gate uniforms and orders \(J\) to binary tree addresses. A dominating tree gives each node two children whenever its gate uniform is at most \(1/4\), charging \(2+3J\) probes per node. Its truncated exponential moments are bounded by iteration from 1 of \(u\mapsto E[e^{\theta(2+3J)}](3+u^2)/4\). At \(\theta=0\) this map sends every \(1<u<3\) strictly below itself. Fix \(1<u<1+1/K\) and then take \(\theta>0\) sufficiently small to retain this property. The moment of one trial's cost is at most \(u\), and its contribution on failure is at most \(u-1/K<1\). Summation over independent retries gives a finite uniform exponential moment for total cost.

Within each requested interval take maximal consecutive blocks of duration at most \(\tau\), evaluating steps longer than \(\tau\) individually by the original update. Every adjacent pair of blocks spans more than \(\tau\). Pairing consecutive blocks bounds the total count by \(q+2T/\tau\). Long single steps cost one call of each type. All block transitions hold conditional on any realized start, which gives the exact joint law on the dates in their original order.

Setup needs no coefficient probes or stored grid of field values. For a uniform step and constant-cost integer rounding and indexing, each expected node cost is bounded in ideal arithmetic, including gap draws and bridge sampling. The expected stack and temporary vertex storage per trial are bounded by its expected total work. On an irregular, indexed input grid, binary searches for gaps, blocks and the midpoint step use \(O(\log(2+n))\) operations each and no coefficient calls. The input grid itself may take \(O(n)\) space or time to read. The estimates account separately for output storage of \(q\) states. The constants in (3) can be extremely poor. This theorem gives neither a useful floating-point cutoff nor evidence of a timing gain.

In finite precision, subtracting nearly equal powers in \(q_i\) or nearly equal Gaussians in \(D_{i,a}\) may erase small contributions. For \(h_i<v\) the exact gap mass can be written as \((v/s)^\beta[-\operatorname{expm1}(\beta\operatorname{log1p}(-h_i/v))]\). At \(h_i=v\) use \((v/s)^\beta\) directly. The analogous defect expression uses the second Gaussian times \(\operatorname{expm1}\) of the log density ratio. These identities alone do not certify floating-point decisions, especially for a Borel drift at a rounded bridge vertex.

## 5. What regularity is doing

The sufficient ingredient is a **known, summable envelope for the normalized defect with sampleable gap masses**. Hölder control supplies it, without derivatives of either coefficient. There is a weaker explicit version. Suppose a known nondecreasing modulus \(\omega\) bounds covariance changes over distances at most 1 and
\[
 W(t)=\int_0^t \left(s^{-1/2}+\omega(\sqrt s)/s\right)ds<\infty,\qquad 0<t\le1.
\]
For \(0<s\le v\), subdividing the segment from \(x\) to \(y\) into lengths at most \(\sqrt s\) yields
\[
 \frac{\|A(x)-A(y)\|_{\rm op}}v
 \le \frac{(1+u\sqrt{v/s})\omega(\sqrt s)}v
 \le (1+u)\frac{\omega(\sqrt s)}s .
\]
In the derivative estimate also \(1/\sqrt v\le1/\sqrt s\). Bound the remaining Gaussian polynomials as in §1 and integrate this bound over \(v-h_i<s<v\). The normalized defect is bounded by \(C'[W(v)-W(v-h_i)]\), where one can use the §1 polynomial with \(Hu^\gamma\) replaced by \(1+u\). Use gap probabilities \([W(v)-W(v-h_i)]/W(t_{\rm remaining})\), and replace \(b(t)\) by \(C'W(t)\) throughout. Choose \(\tau\) to meet the two inequalities in (3). The proof goes through if \(W\) and the required gap draw are available exactly at bounded cost from the supplied modulus. Binary search by cumulative mass also suffices if counting only field queries.

For example \(\omega(r)=H(1+\log(1/r))^{-p}\) for \(0<r\le1,\ p>1\) gives
\[
 W(t)=2\sqrt t+\frac{2H}{p-1}(1-\tfrac12\log t)^{1-p}.
\]
One selects a summand in proportion to its value at the remaining duration and inverts that summand's normalized cumulative function with a uniform. This uses elementary operations and no extra field oracle.

Uniform ellipticity alone gives no such bound for this construction. In one dimension take \(b=0\), \(A(x)=2\) for \(x<0\) and \(A(x)=1\) otherwise. At \(y=0\) and \(x\uparrow0\) from the left the defect divided by \(g_{\kappa v}(y-x)\) tends to \(\sqrt\kappa[(1+h_i/v)^{-1/2}-1]\). Its absolute value is bounded below by a positive constant times \(h_i/v\). On a uniform grid these suprema have a harmonic sum. This rules out the uniform small-time estimate by these absolute gap bounds. It does not establish necessity of Dini continuity for every possible sampler.
