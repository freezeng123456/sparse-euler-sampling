# Independent audit of the one-step coin

I find the [vector-oracle leaf](leaf.md) valid in its exact-real model, including the stated uniform expected cost. A scalar-potential version also works. Its natural exponent subtracts the potential increment. The endpoint term then telescopes across a grid. The following checks and construction concern a single step only.

## Checks on the vector proof

* The Duhamel iteration fixes \(c=b(x)\) even at intermediate starting points. Every derivative acts on the next constant-drift kernel. Differentiation in the starting coordinate gives the positive increment sign in the score. Integrating the absolute score costs at most \(\sqrt{d/s}\) at gap \(s\), giving the stated summable simplex bound both for the remainder and for absolute kernels. The bridge for fixed drift has the same law as the driftless bridge. It can be drawn before any query.
* The likelihood ratio widens the independent Gaussian inputs before projection. Its determinant includes all \(n+1\) inputs. For \(n\ge1\), \((1+1/d)^{d(n+1)/2}\le e^n\) and \(1/[2(d+1)]\ge1/(4d)\). Splitting this damping between the first difference and the product of scores gives the stated majorant. The ratio \(n!/\Gamma(1+n/2)\) indeed advances by \(2(n-1)\) over two indices. Consequently \(B_n\) bounds the absolute widened term and is summable locally uniformly in the endpoint. This supplies the continuous version needed to replace almost-everywhere identities by pointwise ones.
* The conditional Itô expectation in the lower bound follows by testing against a terminal smooth function and using Itô isometry. The singularity is integrable before and after conditioning, with conditional bound \(M|D|+2M\sqrt{dt}\). Jensen then gives the claimed strictly positive margin. No oracle evaluation of \(F\), \(g_t^c\), or the conditional expectation enters a test.
* For \(0<B\le1\), averaging the two branches gives \([1-B+B+\mathbb E R]/(1+B)=F/(1+B)\). For \(B>1\), the [doubling factory](../HiddenMap/FACTORY.md) uses a valid gap \(L/(1+B)<1/2\). Its walk has harmonic function \((C_jp)^i\), preserved by the boundary rescaling, and continuation probability at most \(e^{-3}\) per boundary. The geometric work bound there has coefficient \(13/[(1-e^{-6})(1-4e^{-3})]<17\). Fresh inputs are essential. Multiplication by the expected cost per draw is valid by conditioning on whether that draw is reached.
* All mixture weights and the first gate use only supplied bounds, endpoints, time and a known penalty. The estimate \(B\le \mathrm{const}\,\rho e^{4KM|D|}\), the lower margin and the factor \(1+A^2+P\) give at most \(\mathrm{const}\,\rho e^{(4K+3)M|D|}\) conditional work in queries. Including the first gate gives an additional factor bounded by \(\mathrm{const}\,e^{-C\rho+4KM|D|}\). Since \(|D|\le t_0^{(1-\delta)/2}\sqrt\rho\), this proves the uniform rate. At \(M=0\) the separate deterministic-law case is necessary.

## Potential values alone

Assume \(b=\nabla\phi\), \(\phi\in C^1(\mathbb R^d)\), with the same promises \(M,H,\alpha\) as in the leaf. Only exact point values of \(\phi\) are available. Put \(D=y-x\), \(\Delta\phi=\phi(y)-\phi(x)\). The desired coin has probability
\[
 \frac{p_t(x,y)}{g_t(D)}\exp(-\Delta\phi-q).
\]
Take \(M>0\). If \(M=0\) use the known probability \(e^{-q}\). The choices below use no input-dependent preprocessing.

### A three-query scalar correction

For base point \(v\), displacement \(w\) and \(r=2^{-1/\alpha}\), put
\[
 A_j=r^{-j}[\phi(v+r^jw)-\phi(v)],\qquad j\ge0.
\]
Sample \(J\ge1\) with \(\Pr(J=j)=2^{-j}\), and set \(S(v,w)=2^J(A_J-A_{J-1})\). Integrating the gradient along each segment gives
\[
 |A_j-A_{j-1}|
 \le H|w|^{1+\alpha}(1-r)^\alpha 2^{1-j}/(1+\alpha).
\]
Indeed the corresponding points at relative time \(u\) are separated by \(u(1-r)r^{j-1}|w|\). Thus the differences are absolutely summable and
\[
 \mathbb E S(v,w)=b(v)\cdot w-[\phi(v+w)-\phi(v)],\quad
 |S(v,w)|\le K_\alpha H|w|^{1+\alpha},\qquad
 K_\alpha=\frac{2(1-r)^\alpha}{1+\alpha}.
\]
Only \(\phi(v),\phi(v+r^Jw),\phi(v+r^{J-1}w)\) are needed. The expected number of fair bits for \(J\) is two. For zero displacement return zero without querying.

### Bounded gradient estimates inside the signed series

At step length \(h>0\), estimate coordinate \(k\) of \(b(v)\) by
\[
 \widehat b_h(v)_k=
 \frac{\phi(v+he_k)-\phi(v)+S(v,he_k)}{h}.
\]
Its expectation is correct. Taylor's integral remainder and the preceding bound imply
\[
 |\widehat b_h(v)-b(v)|\le E h^\alpha,\qquad
 E=\sqrt d H\left(\frac1{1+\alpha}+K_\alpha\right).
\]
The cost per vector is at most \(1+3d\) potential queries. If \(H>0\), take
\[
 \eta=\min\left\{1,\left(\frac{\min(M,H/2)}{E}\right)^{1/\alpha}\right\}.
\]
For \(H=0\) take \(\eta=1\). For each insertion use \(h_i=\eta\min(1,|X_i-x|)\) on both sides of its difference and step length \(\eta\) for its score. At \(X_i=x\) the product is zero. For \(0<h\le\eta\) the estimates satisfy
\[
 |\widehat b_h(v)|\le M'=2M,\qquad
 |\widehat b_{h_i}(X_i)-\widehat b_{h_i}(x)|\le H'|X_i-x|^\alpha,
 \quad H'=2H .
\]
Conditionally on all bridge data use fresh random levels for each vector occurrence, including the score copy of \(b(x)\) and every occurrence in a different insertion. The expectation of the product is then the original product. All majorants remain valid with \(M',H'\), since even for distinct score copies \(\widehat c_i\),
\[
 \sum_{i=1}^n a_i|z-\sqrt t\widehat c_i|^2
 \le (|z|+\sqrt t M')^2.
\]
Use the primed constants in \(A,P,J,B_n,B,L,C\) of the leaf, where the leaf's \(J\) denotes its deterministic first-difference bound. At most \(3n(1+3d)\) scalar calls are used by a residual draw. This gives the same coin for \(F/(1+B)\), where the identity defining \(F\) still uses the true \(c=b(x)\).

### Independent exponential tests and accounting

Put
\[
 a=K_\alpha H |D|^{1+\alpha},\qquad k=t(M')^2/2,\qquad q_0=q-a-k.
\]
Choose \(q_0\ge\log(1+B)\). First test the known gate \(e^{-q_0}(1+B)\). On success use the following independent tests, stopping on failure.

1. Draw a Poisson count of mean \(2a\). At each mark draw fresh \(S(x,D)\) and pass with probability \((1+S(x,D)/a)/2\). Skip when \(a=0\). The combined probability is \(e^{c\cdot D-\Delta\phi-a}\).
2. Draw a Poisson count of mean \(2k\). At each mark independently estimate \(c\) twice with step length \(\eta\), obtaining \(U,V\). Pass with probability \((1-U\cdot V/(M')^2)/2\). The combined probability is \(e^{-t|c|^2/2-k}\).
3. Test \(F/(1+B)\) by the signed series procedure above.

The two Poisson identities follow from \(\mathbb E s^N=e^{\lambda(s-1)}\) for \(N\sim\operatorname{Pois}(\lambda)\). Multiplying all factors gives exactly the desired scalar coin. No direct call to either endpoint is needed before a random mark or residual draw. Charging all marks costs at most \(6a+4k(1+3d)\) expected scalar queries in addition to the series. For the uniform bound it suffices to take
\[
 q\ge\left[C(M',H')+K_\alpha H+\tfrac12(M')^2 t_0^{1-\delta}\right]\rho .
\]
Indeed \(|D|^{1+\alpha}\le\rho\) and \(t\le t_0^{1-\delta}\rho\). This ensures \(q_0\ge C(M',H')\rho\). The expected scalar query cost is \(O(\rho)\) and the expected elementary work is \(O(1+\rho)\) with fixed class parameters and dimension, including zero-count tests. The smaller pointwise choice \(q=a+k+\log(1+B)\) retains the leaf's exponential-in-\(|D|\) bound with \(M'\).

## An explicit failure of reuse

At \(d=1\), \(\phi(u)=\sin u\), \(x=0\), \(M=H=\alpha=1\), the scalar gradient estimate above has positive variance for every \(0<h\le1\). At level one the correction is positive, whereas \(2^j(A_j-A_{j-1})\to0\) as \(j\to\infty\) by the sine expansion. Using \(U=V\) in the norm test adds \(\operatorname{Var}(U)\) to the intended mean of the square. Similarly, sharing a noisy estimate of \(b(x)\) between a difference and its score adds \(\sqrt{ta_i}\,\operatorname{tr}\operatorname{Cov}(\widehat c)\) to that conditional mean if the other operand is independent. Reusing deterministic function values is harmless. Reusing random levels this way biases the method.

The construction uses arbitrarily small displacements and cancellation of exact potential values. It gives no floating-point accuracy or elapsed-time guarantee.
