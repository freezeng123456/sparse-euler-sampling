# Exact endpoint sampling for a long Euler chain

Observe only the last state of
\[
 X_0=x,\qquad X_{i+1}=X_i+\Delta b(X_i)+\sqrt{\Delta}\,G_i,
 \qquad \Delta=t/M,\quad i=0,\ldots,M-1,
\]
where the \(G_i\) are independent standard Gaussian \(d\)-vectors. The
integer \(M\ge1\), \(t>0\), \(x\in\mathbb R^d\),
and a bound \(L\) are given. The only input depending on the Borel
function \(b\) is a point oracle returning the entire vector, with
\(|b|\le L\). Allow ideal independent Gaussian and uniform randomness
and unit-cost exact arithmetic, elementary functions, rounding and
comparisons, including arithmetic with indices up to \(M\). No drift or
mesh preprocessing is needed. Put
\[
 \beta=L\sqrt t,\qquad \mu_d=\mathbb E|G_0|,\qquad
 S_M=M^{-1/2}\sum_{m=1}^M m^{-1/2}\in[1,2).
\]

**Result.** The exact endpoint can be sampled with expected arithmetic
and oracle cost bounded independently of \(M\) for fixed \(d,\beta\).
As \(\beta\downarrow0\) the optimal worst-case expected query count is
\[
                 \mu_d S_M\beta+O_d(\beta^2),
\]
uniformly over \(M\), with expected arithmetic \(O_d(1)\). In fact the
lower bound holds for the probability of making even one query, for
every drift. The first construction proves the mesh-independent result.
A single sign choice gives the sharp leading constant. If \(\beta=0\),
just sample the Gaussian. Take \(\beta>0\) below.

This is exact for the **specified discrete law**. No coupling to the
input Gaussian increments, intermediate path or continuous SDE is claimed.
For large \(\beta\), the chain may be split into short observation blocks.
The bounds here are arithmetic estimates, with no assertion about bit
cost or wall time.

## 1. Finite expansion without an array of times

Write \(g_t\) for the centered density with covariance \(tI\),
\(z=(y-x)/\sqrt t\) and \(F(z)=p_M(x,y)/g_t(y-x)\), where \(p_M\) is
the Euler endpoint density. In the product of \(M\) one-step kernels
write each kernel as the free kernel plus its difference from the free
kernel. A term of order \(k\ge1\) is indexed by positive integers
\(m_1,\ldots,m_k\) with sum at most \(M\). The prefix has
\(m_0=M-\sum_{i=1}^k m_i\) free steps. Each subsequent gap of \(m_i\)
steps begins with a difference kernel followed by \(m_i-1\) free
steps. Put \(q_i=m_i/M\). In the free bridge, let \(W_i\) be the point
at the start of gap \(i\), and \(v_i\) the displacement in that gap
divided by \(\sqrt{tq_i}\). The normalized contribution of an insertion is
\[
 f_i=\exp(\theta_i\cdot v_i-|\theta_i|^2/2)-1,\qquad
 \theta_i=h_{m_i} b(W_i)/L,\quad h_m=\beta/\sqrt{Mm}.
\]
Indeed convolution shifts the Gaussian density of that gap just by
\(\Delta b(W_i)\). Thus \(F-1\) is the sum, over orders and admissible
gaps, of the conditional free-bridge expectations of \(\prod_i f_i\).

Here is an unbiased random term at any order without summing the gaps.
For \(k\ge2\), draw
\((s_0,\ldots,s_k)\sim\mathrm{Dirichlet}(1,1/2,\ldots,1/2)\),
set \(m_i=\lceil Ms_i\rceil\) for \(i\ge1\), and return zero if
\(\sum_{i\ge1}m_i>M\). In particular one can immediately return zero
when \(k>M\). The weight multiplying \(\prod_i f_i\) is
\[
 w_k=\frac{\pi^{k/2}}{\Gamma(1+k/2)}
                \prod_{i=1}^k M\sqrt{s_i}.
\]
This cancels the Dirichlet density up to \(M^k\). Every admissible cell
has volume \(M^{-k}\) and lies entirely in the simplex. All incomplete
cells contribute zero. In particular
\(M\sqrt{s_i}h_{m_i}=\beta\sqrt{Ms_i/m_i}\le\beta\).
Rounding down would lose this bound. For \(k=1\) integrate the cell
exactly by taking \(m=\lceil M U^2\rceil\) for a uniform \(U\), and
\[
 p_m=(\sqrt m-\sqrt{m-1})/\sqrt M,\qquad
 w_1=1/p_m,\quad h_m/p_m=\beta(1+\sqrt{1-1/m})\le2\beta .
\]

## 2. A moderate envelope

Choose \(0<a<1/2\), for example \(a=1/(d+2)\), and put
\(\lambda=(1-a)^{-1}\), \(r=(\sqrt{q_i})_{i=0}^k\). The free bridge is
\(v_i=r_i z+\eta_i\), where \(\eta\) is standard Gaussian on the
\(kd\)-dimensional subspace orthogonal to \(r\) in the gap coordinate.
Simulate it instead by projecting \(k+1\) independent
\(N(0,\lambda I_d)\) vectors off \(r\). Use the likelihood ratio
\[
 \ell=\lambda^{kd/2}\exp(-a\|\eta\|^2/2),\qquad
 \sum_{i=0}^k|v_i|^2=|z|^2+\|\eta\|^2 .
\]
An empty prefix uses a dummy independent vector and zero displacement.
The actual term is \(Y_k=w_k\ell\prod_i f_i\) on valid cells.
All positions use the rounded \(q_i\), not the original simplex draw.

For \(h=\beta/\sqrt M\), let
\[
 H_j=\left(\frac{j}{ae}\right)^{j/2}
   \exp\left((1-a)h\sqrt{j/a}+\frac{(1-a)h^2}{2a}\right),\quad j=1,2,
 \qquad H_0=\exp((1-a)h^2/(2a)).
\]
For any \(|s|\le h\),
\[
 |v-s|^j e^{-a|v|^2/2+s\cdot v-|s|^2/2}\le H_j .
\]
To see this, write \(w=|v-s|\). The logarithm is bounded by
\(j\log w-aw^2/2+(1-a)hw+(1-a)h^2/2\).
The first two terms are bounded by their maximum at \(\sqrt{j/a}\)
minus \(a(w-\sqrt{j/a})^2/2\), with the natural convention for \(j=0\).
Maximize the remaining quadratic. Integrating the derivative along the
segment from zero to \(\theta_i\) now gives
\(e^{-a|v_i|^2/2}|f_i|\le h_{m_i}H_1\).

Define
\[
 E(z)=e^{a|z|^2/2},\qquad u=\sqrt\pi\,\beta\lambda^{d/2}H_1,\qquad
 c_{2j}=u^{2j}/j!\ (j\ge1),\qquad
 c_{2j+1}=\frac{2u}{\sqrt\pi}\frac{u^{2j}}{j!}\ (j\ge0).
\]
Then \(|Y_k|\le E(z)u^k/\Gamma(1+k/2)\le E(z)c_k\), since
\(\Gamma(j+3/2)\ge\Gamma(3/2)j!\). Write
\[
 C_2=\sum_{k\ge2}c_k=(1+2u/\sqrt\pi)(e^{u^2}-1),\qquad
 C=c_1+C_2,\quad B(z)=CE(z).
\]
At fixed \(z\), draw \(k\) with probabilities \(c_k/C\) and set
\(R=C Y_k/c_k\). This yields \(|R|\le B\) and \(\mathbb ER=F-1\).
The orders are even or odd Poisson transforms. For the sum over
\(k\ge2\), draw \(J\) Poisson with parameter \(u^2\) conditioned to
be positive, then choose \(2J\) or \(2J+1\) in ratio
\(1:2u/\sqrt\pi\). Invert cumulative probabilities starting at one,
using the mass recurrence. This avoids a rejection loop at small
\(u\). The mean order is \(O(1+u^2)\). Dirichlet gaps need one
exponential and \(k\) squared standard normals divided by two, all
normalized. Half-integer gamma values use recurrence. One draw takes
\(O_d(1+k)\) arithmetic and at most \(k\) drift calls.

## 3. Positive margin and rejection

The one-step likelihood ratios on a full free bridge give, by Jensen,
\[
 F(z)\ge D(z):=
 \exp\{-\beta(|z|+\pi\mu_d/2)-\beta^2/2\}.
\]
In fact, given the current position \(V\) with \(m\) steps left, the
next free increment has conditional mean \((y-V)/m\). Given the
endpoint, \(y-V\) has mean \((m/M)\sqrt t\,z\) and covariance
\(t(m/M)(1-m/M)I\). Summing the drift products contributes in absolute
mean at most \(\beta|z|+\beta\mu_d M^{-1}\sum_{m=1}^M
\sqrt{(1-m/M)/(m/M)}\). The decreasing integrand has integral
\(\pi/2\). The quadratic term costs at most \(\beta^2/2\).
One can use \(\sqrt d\) in place of \(\mu_d\).

Propose \(z\) from the standard density \(\phi\) multiplied by
\(1+B(z)\), normalized by \(Z=1+\lambda^{d/2}C\). Draw a standard
or covariance-\(\lambda I\) Gaussian in ratio \(1:\lambda^{d/2}C\).
Accept with probability \(F/(1+B)\) as follows.

* For \(0<B\le1\), accept immediately with probability
  \((1-B)/(1+B)\). Otherwise draw \(R\) and accept with probability
  \((B+R)/(2B)\). At \(B=0\) accept.
* For \(B>1\), fresh independent draws of \(R\) supply coins with mean
  \(p=\mathbb E[(B-R)/(2(1+B))]\). Use the complement of the
  [doubling factory](../HiddenMap/FACTORY.md) with
  margin \(D/(1+B)\). Indeed \(2p=1-F/(1+B)\le1-D/(1+B)\).

Restart on rejection, returning \(x+\sqrt t\,z\) on acceptance. The
success probability per round is \(1/Z\). The expected number of
residual draws per output is bounded by
\[
 2\int_{B\le1}\phi B\,dz+
 17\int_{B>1}\phi(1+B)^2/D\,dz .
\]
The second term is at most \(68C^2\int\phi E^2/D\,dz\), finite uniformly
in \(M\) since \(a<1/2\). Factory overhead has the same order. These
bounds times \(O_d(1+u^2)\), plus the proposal work \(O_d(Z)\), prove
the first assertion. In particular \(C=O_d(\beta)\) at short times.
The cost of the factory region is \(O_d(\beta^2)\).

This uses the same signed-coin principle as the
[continuous bridge construction](../HolderDrift/leaf.md).
The discrete shift, rounded gaps, and projected likelihood are what
remove the dependence on the number of Euler steps.

## 4. A sign choice attains the sharp short-time cost

For \(k=1\) write \((v_0,v_1)=(v_0,v)\) and
\(A=\{|v_0|^2+|v|^2\le R_0^2\}\). This event implies
\(|z|\le R_0\), and is invariant under reversing \(v\).
Write \(H_A(z)\) for the order-one sum with \(f_1\) replaced by
\(\boldsymbol 1_A\theta_1\cdot v\). The residual
\(F-1-H_A\) has precisely the previous estimator with the order-one
factor changed to \(f_1-\boldsymbol 1_A\theta_1\cdot v\).

For that estimator replace \(c_1\) and \(C\) by
\[
 c_1'=2\beta\lambda^{d/2}
 \left(\tfrac12 h\max(H_0,H_2)+r_* e^{-ar_*^2/2}\right),\qquad
 r_*=\max(R_0,1/\sqrt a),\qquad C'=c_1'+C_2 .
\]
Indeed, for a unit direction \(e\) the second derivative of the shifted
Gaussian ratio along \(s=ue\) is
\(((e\cdot(v-s))^2-1)\exp(s\cdot v-|s|^2/2)\).
The damped absolute Taylor remainder is bounded by
\(h_m^2\max(H_0,H_2)/2\). The omitted linear part, damped using both
vectors, is bounded by \(h_m\sup_{r>R_0}r e^{-ar^2/2}\).
Consequently the new signed draw \(R'\) is bounded by \(B'=C'E(z)\)
and has mean \(F-1-H_A\).

Take any radius satisfying
\[
 \alpha=2\beta R_0,\qquad C'\le C,\qquad
                 \alpha+C'e^{aR_0^2/2}\le1.
\]
For instance, for \(0<\beta<1\) try
\(R_0^2=(3/a)\log(1/\beta)\), reverting to the basic sampler if
either check fails. At fixed \(d\) this works for all sufficiently small
\(\beta\), uniformly in \(M\), because \(C'=O_d(\beta^2)\),
\(C\asymp_d\beta\) and \(C'e^{aR_0^2/2}=O_d(\sqrt\beta)\).

Keep the **same proposal** \(\phi(1+B)/Z\). Outside \(|z|\le R_0\)
use the basic test. Inside this ball divide the mass \(1+B\) as follows.

1. With probability \(\alpha/(1+B)\), draw \(m\) with probabilities
   \(p_m\) and the ordinary free two-gap bridge at \(z\) (no variance
   inflation). On \(A\), with probability \(h_m|v|/(\alpha p_m)\)
   query \(b(W_1)\). This probability is at most one. If queried,
   replace \(v\) by \(v\) or \(-v\) with respective probabilities
   \[
      \frac12\left(1+\frac{b(W_1)\cdot v}{L|v|}\right),\qquad
      \frac12\left(1-\frac{b(W_1)\cdot v}{L|v|}\right).
   \]
   If no query occurs keep \(v\). Accept the resulting endpoint
   \(W_1+\sqrt{tm/M}\,v\).
2. With probability \((1-\alpha+B')/(1+B)\), use the signed test with
   baseline \(1-\alpha\). Conditional on this branch, accept immediately
   with probability \((1-\alpha-B')/(1-\alpha+B')\), otherwise draw
   \(R'\) and accept with probability \((B'+R')/(2B')\). Return the
   original endpoint on acceptance.
3. Reject with the remaining probability \((B-B')/(1+B)\).

On the first branch the joint reference measure before modifying \(v\)
is \(\alpha p_m/Z\) times two independent standard normals restricted
to the central endpoint ball. This follows by first drawing the free
endpoint and then its bridge. On \(A\) both signs are inside the ball,
the prefix and its drift are unchanged, and the signs are equiprobable
under the reference measure. Thus the conditional change in density
is the multiplier
\(1+\boldsymbol 1_A h_m b(W_1)\cdot v/(\alpha p_m L)\).
Off \(A\) there is no change. This branch contributes
\(\phi(\alpha+H_A)/Z\) inside the ball. The second contributes
\(\phi(1-\alpha+F-1-H_A)/Z\) there. Since no transformed point leaves
the ball, the total output density per round is \(\phi F/Z\) everywhere.

The first branch costs exactly
\[
     \sum_{m=1}^M h_m\,\mathbb E[|v|\boldsymbol 1_A]
                  \le\mu_d S_M\beta
\]
queries per accepted output under independent standard normals.
The second costs \(O_d(\beta^2)\), since its residual count is at most
\(2\int \phi B'\) and the mean order remains bounded. Outside the
ball, the \(B>1\) factory already costs \(O_d(\beta^2)\). For the
other outside points use
\(\boldsymbol 1_{|z|>R_0}E(z)\le e^{-aR_0^2/2}E(z)^2\) in the first
integral of Section 3. This costs \(O_d(\beta^{5/2})\).
All bounds include restarts. In particular there is no need to
compute the sum defining \(S_M\).

## 5. Why fewer calls cannot change the leading term

Any algorithm exact for every allowed drift has the same subprobability
measure \(\nu\) of returning a point without a single query, independently
of \(b\). In normalized endpoint coordinates it is dominated by every
\(\phi F_b\,dz\). Consider only the **countable** family of outward
drifts
\[
 b_q(w)=L\frac{w-q}{|w-q|},\quad b_q(q)=0,\qquad q\in\mathbb Q^d .
\]
The density of \(\nu\) then obeys all of these inequalities on one common
full-measure set. For any such \(z\) with \(y=x+\sqrt t\,z\ne x\),
take rational \(q\to y\). With the unmodified free bridge, the
untruncated linear term converges to
\(-\sum_m h_m\mathbb E[|v|\mid z,m]\). Indeed
\(v=(y-W_1)/\sqrt{tm/M}\), and the prefix endpoint has no atom at
\(y\), including the zero-length prefix since \(y\ne x\). Dominated
convergence applies. The Taylor estimate of Section 4 with
\(R_0=\infty\) gives a uniform absolute bound
\[
  \left(C_2+\beta\lambda^{d/2}h\max(H_0,H_2)\right) E(z)
\]
on everything after the linear term, including for the varying drifts
\(b_q\). Integrating and using the ordinary unconditioned Gaussian
increments proves
\[
 \mathbb P(\text{any query})=1-\nu(\mathbb R^d)
 \ge \mu_d S_M\beta-
 \lambda^{d/2}\left(C_2+\beta\lambda^{d/2}h\max(H_0,H_2)\right).
\]
This lower bound uses a black-box drift with no advice about its
values. A fixed known parametric family or precomputed drift information
would change the access model.

For multiple requested dates, apply the transition successively with
the relevant number of steps. For an explicit long-time bound, when
\(\Delta L^2\) is small, group steps into blocks of up to
\(\lfloor c_d/(\Delta L^2)\rfloor\) for a fixed positive \(c_d\).
Otherwise use the direct Euler transition per step. This gives
\(O_d(1+\beta^2)\) expected work for one observed endpoint and preserves
the short-time conclusion by taking a single block when \(\beta^2\le c_d\).

## 6. Dependence on dimension

Set \(a=1/(d+2)\) and \(\gamma=\beta\sqrt d\). The short-time
error in both bounds can be made \(O(\gamma^2)\) with an absolute
constant. Use \(R_0^2=(3/a)\log(1/\gamma)\) when \(0<\gamma<1\)
and retain the two radius checks. In fact \(1/a\le3d\),
\(\lambda^{d/2}\le\sqrt e\), and
\(H_j=O(d^{j/2})\) for \(\gamma\le1\), \(j=0,1,2\).
Consequently \(u=O(\gamma)\), \(C\asymp\gamma\),
\(C_2=O(\gamma^2)\), and \(C'=O(\gamma^2)\) for small \(\gamma\).
Here \(\beta R_0 e^{-a R_0^2/2}=O(\gamma^{5/2}\sqrt{\log(1/\gamma)})\).
The radius checks therefore hold below an absolute positive threshold.
To control the outside factory write \(c=1-2a\), so \(c\ge1/3\),
\(c^{-d/2}\le e\), and
\[
 \int\phi E^2/D=
 c^{-d/2}e^{\pi\beta\mu_d/2+\beta^2/2}
 \mathbb E e^{\beta|G_0|/\sqrt c}=O(1).
\]
Indeed \(\beta|G_0|/\sqrt c\le|G_0|^2/(4d)+\gamma^2/c\) and
\((1-1/(2d))^{-d/2}\le\sqrt 2\).
The proof now applies uniformly in dimension with \(O(d)\) expected
arithmetic. In particular the leading term scales as \(\gamma\),
since \(\sqrt{2d/\pi}\le\mu_d\le\sqrt d\) by comparison with the
one-norm and by Jensen. Blocking at \(dL^2\) times block duration at
most one (or stepping directly for coarser meshes) gives
\(O(1+\gamma^2)\) calls and \(O(d(1+\gamma^2))\) arithmetic.
