# Exact lazy acceptance at a single diffusion step

Let \(dX=dW+b(X)\,dt\) on \(\mathbb R^d\), with \(|b|\le M\) and
\(|b(v)-b(w)|\le H|v-w|^\alpha,\ 0<\alpha\le1\). All norms are Euclidean.
The only input depending on the drift is a point oracle returning the whole
vector \(b(v)\). Bounds \(M,H,\alpha\) are supplied. Use ideal independent
randomness and exact real arithmetic, including elementary functions and
comparisons. There is no drift-dependent preprocessing. Neither a potential
nor a derivative oracle is needed.

Fix **any** finite \(t_0>0\). Write \(g_t\) for the centered Gaussian density
of covariance \(tI\) and \(p_t\) for the continuous transition density. Set
\[
 D=y-x,\quad z=D/\sqrt t,\quad \delta=(1+\alpha)/2,\qquad
 \rho=t^\delta(1+|z|^2).
\]
For \(0<t\le t_0\) there is a coin of mean
\[
 \frac{p_t(x,y)}{g_t(D)}\exp\{-b(x)\cdot D-q\},\qquad q=C\rho .
\]
A sufficient choice is
\[
 K=8e\sqrt\pi,\qquad
 C=2(\sqrt d+M\sqrt{t_0})^2
 \max\{10KH,21K^2M^2 t_0^{1-\delta}\}.
\]
For this \(q\) or any larger one the expected number of drift calls is
**\(O(\rho)\) uniformly in both endpoints**. The construction also gives a
smaller pointwise sufficient penalty below. With that penalty the expected
number of drift calls is bounded by
\[
 C_1\rho\,e^{(4K+3)M\sqrt t\,|z|}.
\]
The constants depend only on \(M,H,\alpha,d,t_0\). For bounded
\(\sqrt t\,|z|\) the latter bound is \(O(\rho)\), including all \(\rho\le1\).
The probability of querying even \(b(x)\) satisfies the same bounds.
Expected elementary work is \(O_d(1)\) plus the corresponding query bound,
in a unit-cost model. If \(M=0\), use a known coin
of probability \(e^{-q}\) and make no calls. Below take \(M>0\).

## A bridge expansion with a frozen drift

In the proof write \(c=b(x)\) and \(m=t|c|^2/2\). Hold \(c\) fixed throughout
the expansion, even at intermediate starting points. Let \(G_s^c\) be the
Gaussian semigroup with constant drift \(c\), with density
\(g_s^c(u)=g_s(u-sc)\), and \(P_s\) the true semigroup. Define
\(\mathcal B f=(b-c)\cdot\nabla f\). Itô's formula for \(G_{t-s}^c f(X_s)\)
gives
\[
 P_t f=G_t^c f+\int_0^t P_s\mathcal B G_{t-s}^c f\,ds
\]
for bounded continuous \(f\), by first stopping short of the terminal time.
Indeed \(\|\mathcal B G_u^c\|_{\infty\to\infty}\le 2M\sqrt{d/u}\) by
differentiating the Gaussian. Iterating on the leftmost \(P_s\) leaves a
remainder after \(n\) insertions bounded by
\(\|f\|_\infty(2M\sqrt{\pi dt})^n/\Gamma(1+n/2)\), by the simplex integral.
This tends to zero. The integrated absolute kernels obey the same summable
bound. The bounded drift also guarantees the underlying weak law by
Girsanov and its reverse.

At order \(n\ge1\), take the \(n+1\) fractional time gaps
\(a=(a_0,\ldots,a_n)\sim\operatorname{Dirichlet}(1,1/2,\ldots,1/2)\).
For the moment take independent standard Gaussian \(d\)-vectors
\(G_0,\ldots,G_n\), independent of \(a\). Write
\[
 \eta_i=G_i-\sqrt{a_i}\sum_{j=0}^n\sqrt{a_j}G_j,\quad
 X_0=x,\qquad X_{i+1}=X_i+\sqrt t(a_i z+\sqrt{a_i}\eta_i).
\]
The Gaussian covariance is the projection off \((\sqrt{a_i})_i\).
Consequently these positions have the ordinary conditional bridge law
from \(x\) to \(y\), also the bridge law with constant drift \(c\).
The derivative on the kernel following insertion \(i\) contributes the
score \((\eta_i+\sqrt{a_i}(z-\sqrt t c))/\sqrt{t a_i}\).
The gap Jacobian is \(t^n\), and the integral of
\(\prod_{i=1}^n a_i^{-1/2}\) over the unit simplex is
\(\pi^{n/2}/\Gamma(1+n/2)\). Dividing the density expansion by \(g_t^c(D)\)
therefore gives
\[
 F:=\frac{p_t(x,y)}{g_t^c(D)}
 =1+\sum_{n\ge1}\mathbb E T_n,\qquad
 T_n=\frac{(\pi t)^{n/2}}{\Gamma(1+n/2)}
 \prod_{i=1}^n
   (b(X_i)-c)\cdot\big(\eta_i+\sqrt{a_i}(z-\sqrt t c)\big).
\]
Here and below the product is of scalar dot products. All endpoint formulas
hold for every \(y\) by the local uniform convergence shown next.

## Bounding and sampling the signed terms

In the actual sampler, widen each Gaussian \(G_i\) to covariance
\((1+1/d)I\). Keep the displayed position formula and use \(Y_n=L_n T_n\),
where, writing \(r^2=\sum_i|G_i|^2\),
\[
 L_n=(1+1/d)^{d(n+1)/2}e^{-r^2/(2(d+1))}
     \le e^n e^{-r^2/(4d)} .
\]
This is the likelihood ratio of the original Gaussian vectors to the widened
ones. The projection need not be inverted. Introduce the known quantities
\[
 X=\sqrt d+|z|+M\sqrt t,\quad W=X/\sqrt d,\qquad
 A=KM\sqrt{dt},\quad P=AW=KM\sqrt t\,X,\qquad
 J=\min\{2M,2H t^{\alpha/2}X\}.
\]
Half of the Gaussian damping absorbs the first drift difference. Indeed
\(|X_1-x|\le\sqrt t(|z|+r)\), and
\[
 e^{-r^2/(8d)}(|z|+r)^\alpha
 \le (|z|+2\sqrt d)^\alpha\le 2X .
\]
This uses \(\sup_{r\ge0}r e^{-r^2/(8d\alpha)}\le2\sqrt d\). Thus the
first damped difference is bounded by \(J\), and all remaining differences
by \(2M\). For the product of score numerators, the arithmetic-geometric
mean inequality on squared norms and contractivity of the projection give
\[
 \begin{aligned}
 &e^{-r^2/(8d)}
 \prod_{i=1}^n |\eta_i+\sqrt{a_i}(z-\sqrt t c)|\\
 &\quad\le e^{-r^2/(8d)}
 \left(\frac{r+|z|+M\sqrt t}{\sqrt n}\right)^n
 \le (4\sqrt d)^n\big[1+(W/\sqrt n)^n\big].
 \end{aligned}
\]
For the last step put the \(n\)-th root of the damping inside the power,
use \(\sup_{r\ge0}r e^{-r^2/(8dn)}\le2\sqrt{dn}\), and bound the power
of a sum by \(2^n\) times the sum of powers.

Combining the bounds gives
\[
 |Y_n|\le\frac J{2M}\frac{A^n}{\Gamma(1+n/2)}
          [1+(W/\sqrt n)^n]\le B_n ,
 \qquad B_n=\frac J{2M}\left[u_n+\frac{(2P)^n}{n!}\right],
\]
where \(u_{2k}=A^{2k}/k!\) for \(k\ge1\) and
\(u_{2k+1}=2A^{2k+1}/k!\) for \(k\ge0\). Indeed
\(\Gamma(k+3/2)\ge k!/2\), and
\(n!/\Gamma(1+n/2)\le(2\sqrt n)^n\). For the latter, the ratio
\(n!/\Gamma(1+n/2)\) increases by the factor \(2(n-1)\) from index \(n-2\)
to \(n\), with initial values \(1,2/\sqrt\pi\).

The known total size is
\[
 B:=\sum_{n\ge1}B_n
  =\frac J{2M}\left[e^{A^2}-1+2Ae^{A^2}+e^{2P}-1\right]
  \le\frac J{2M}(e^S-1),\qquad S=A^2+4P .
\]
The inequality uses \(A\le P\) and \((1+2A)e^{A^2}\le e^{A^2+2A}\).
The majorants are summable uniformly on compact endpoint sets. For each
order the widened integrand is continuous in the endpoint and bounded
there by the same majorant. This gives the claimed continuous density
version and justifies the pointwise expansion.

For \(B>0\), sample \(n\) with probabilities \(B_n/B\), then the gaps
and widened Gaussian vectors as above. Return the real random variable
\[
 R=B\,Y_n/B_n,\qquad |R|\le B,\qquad \mathbb E R=F-1 .
\]
The three mixture weights before normalization are \(e^{A^2}-1\),
\(2A e^{A^2}\) and \(e^{2P}-1\). Their orders are respectively twice a
positive-conditioned Poisson of mean parameter \(A^2\), twice an ordinary
Poisson of mean \(A^2\) plus one, and a positive-conditioned Poisson of
mean parameter \(2P\). A draw costs at most \(n+1\) point evaluations,
including \(c\). The mean order is \(O(1+A^2+P)\), since
\(\lambda/(1-e^{-\lambda})\le1+\lambda\). Both Poisson laws can be
sampled by cumulative probabilities using the recurrence for successive
masses, starting at one for the conditioned law. This avoids paying
\(1/\lambda\) at small means. The Dirichlet law follows by normalizing
one independent chi-square of two degrees of freedom and \(n\) of one.
The half-integer gamma factors are computed by recurrence. Work is
\(O_d(1+n)\) conditionally on \(n\). When \(B=0\), \(F=1\) and no
residual is needed.

## A deterministic upper penalty and a positive lower margin

One may take **any** known \(q\ge\log(1+B)\). To verify the stated choice,
if \(S\le1\) then \(S\le5P\) and
\[
 \log(1+B)\le B\le JS/M\le10KH t^\delta X^2.
\]
If \(S>1\) then \(P>1/5\), since \(S\le P^2+4P\). Thus
\[
 \log(1+B)\le S\le21P^2=21K^2 M^2 t X^2 .
\]
Now \(X^2\le2(\sqrt d+M\sqrt{t_0})^2(1+|z|^2)\) and
\(t\le t^\delta t_0^{1-\delta}\). In addition, with \(A_0=KM\sqrt{dt_0}\),
\[
 B\le \frac{J}{2M}S e^S
 \le KH(A_0+4)t^\delta X^2 e^S,\qquad
 S\le A_0^2+4KM\sqrt{t_0}(\sqrt d+M\sqrt{t_0})+4KM\sqrt t\,|z|.
\]

For the rare case \(B>1\) we also need a **lower** bound on \(F\).
For ordinary Brownian motion \(V\) started at \(x\), conditional Jensen
applied to the Girsanov exponential gives
\[
 \frac{p_t(x,y)}{g_t(D)}
 \ge \exp\{-M|D|-2M\sqrt{dt}-M^2t/2\}.
\]
Here is a justification that does not require pathwise integration on an
endpoint-conditioned null event. The conditional mean of the Itô integral
\(\int_0^t b(V_s)\cdot dV_s\) given \(V_t=y\) equals almost everywhere
\[
 \int_0^t \mathbb E\left[
   b(V_s)\cdot\frac{y-V_s}{t-s}\,\middle|\,V_t=y
 \right]ds.
\]
Test this formula against any smooth compactly supported function of
\(V_t\). Itô isometry with the Brownian heat semigroup representation
of that function gives the gradient of the remaining heat kernel,
which yields exactly the displayed integral. Fubini holds by the
integrable unconditional bound \(M\sqrt{d/(t-s)}\). Under the conditional
bridge, \(y-V_s\) has mean \((1-s/t)D\) and covariance \(s(t-s)I/t\).
The absolute conditional integral is at most
\(M|D|+2M\sqrt{dt}\). The quadratic term in the exponential is bounded
by \(M^2t/2\), proving the inequality almost everywhere, hence everywhere
by continuity. Since \(g_t^c(D)/g_t(D)=e^{c\cdot D-m}\), we obtain
\[
 F\ge L:=\exp\{-2M|D|-2M\sqrt{dt}-M^2t/2\}>0.
\]

## The lazy coin and its cost

The target factors as
\[
 e^{-q}(1+B)\ \cdot\ e^{-m}\ \cdot\ \frac{F}{1+B}.
\]
Test the factors independently given \(x,y,t,b\), stopping at the first
failure. Reuse the deterministic oracle reply \(c\) if already obtained.

1. The first factor is known and at most one. Its test never queries the drift.
2. Draw \(U\) uniform. Pass without a query if \(U\le e^{-M^2t/2}\).
   Otherwise query \(c\) and pass just when \(U\le e^{-m}\).
3. If \(B=0\), pass. For \(0<B\le1\), pass without a query with probability
   \((1-B)/(1+B)\). On the remaining branch draw \(R\) and pass with
   probability \((R+B)/(2B)\). Averaging gives \(F/(1+B)\).
4. For \(B>1\), use fresh \(R\)'s to generate independent input coins with
   conditional probability \((B-R)/(2(1+B))\). Their common unconditional
   mean \(p\) satisfies \(2p=1-F/(1+B)\le1-L/(1+B)\). Apply the
   [doubling factory](../HiddenMap/FACTORY.md) with gap
   \(L/(1+B)\in(0,1/2)\) and **complement** its answer. This yields the
   third factor, with fewer than \(17(1+B)/L\) expected input coins.

In particular the second test costs at most \(M^2t/2\) expected queries.
The expected number of residual draws in the last test is at most \(2B\)
if \(B\le1\) and at most \(34B/L\) otherwise. The mean work per draw
can be multiplied by these bounds because reaching each new draw depends
only on the past. The factory's other work for \(B>1\) is also \(O(B/L)\).
Conditional on passing the first test, the query bound is
\[
 O\!\left(M^2t+B(1+A^2+P)/L\right).
\]
The earlier bound on \(B\), the formula for \(L\), and
\(1+A^2+P=O(1+M\sqrt t\,|z|)\) imply the stated exponential estimate.
For \(q\ge C\rho\) the first test has probability at most
\(\exp(-C\rho+S)\). Multiplying by it bounds the unconditional cost by
\[
 O\left(\rho\exp\left[-C\rho+
 (8K+3)M t_0^{(1-\delta)/2}\sqrt\rho\right]\right)=O(\rho)
\]
because \(\sqrt t\,|z|\le t_0^{(1-\delta)/2}\sqrt\rho\) and \(C>0\).
All series and factory stages run without truncation. The work guarantee concerns ideal
arithmetic and oracle complexity. It gives no finite-precision or elapsed
time guarantee.
