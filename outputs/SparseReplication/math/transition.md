# Signed transition design

A drift call in dimension three returns the vector b at a requested point, with supplied norm bound M between zero and two. Use t=1/2048. At each requested tick return the current state. Start at the origin. For a discrete target k is the number of Euler steps per tick, with h=t/k. For the continuous target use the diffusion formula. All probability arguments refer to ideal arithmetic.

## Common signed bridge

Write \(z=(y-x)/\sqrt t,\ r=|z|,\ \tau=4+r^2,\ \sigma^2=\tau/(\tau-1)\). Let \(F\) be the target transition density divided by \(g_t(y-x)\), the centered heat kernel. We use
\[
 F=1+\sum_{n\ge1}\mathbb E Y_n.
\]
For order \(n\) sample \(a\sim\operatorname{Dirichlet}(1,1/2,\ldots,1/2)\) on \(n+1\) coordinates, using independent chi-squares of dimensions 2 and then 1. For the diffusion use \(s=a,\ D=1\). For Euler set
\[
 j_i=\lceil k a_i\rceil\quad(1\le i\le n),\quad
 j_0=k-\sum_{i=1}^n j_i,\qquad
 s_i=j_i/k,\qquad D=\prod_{i=1}^n\sqrt{k a_i/j_i}.
\]
If \(n>k\) or \(j_0<0\), return zero for this term. Null events \(a_i=0\) can be ignored. Generate independent standard normal 3-vectors \(G_i\), indices \(0\) through \(n\), and form
\[
 \eta_i=\sigma\left(G_i-\sqrt{s_i}\sum_{j=0}^n\sqrt{s_j}G_j\right),\quad
 R^2=\sum_{i=0}^n |\eta_i|^2,\quad v_i=\eta_i+\sqrt{s_i}z,\quad
 X_i=x+\sqrt t\sum_{j<i}\sqrt{s_j}v_j .
\]
The projection has rank \(3n\), also when \(j_0=0\). Thus the likelihood ratio for the standard bridge relative to this widened bridge is \(\sigma^{3n}e^{-R^2/(2\tau)}\). It uses **only the projected norm**. Define
\[
 f_i=
 \begin{cases}
 b(X_i)\cdot v_i &\text{diffusion},\\[2pt]
 \operatorname{expm1}(\rho_i b(X_i)\cdot v_i-\rho_i^2|b(X_i)|^2/2)/\rho_i
   &\text{Euler},\qquad \rho_i=\sqrt{h/j_i}.
 \end{cases}
\]
Then
\[
 Y_n=D\,\frac{(\pi t)^{n/2}}{\Gamma(1+n/2)}
 \sigma^{3n}e^{-R^2/(2\tau)}\prod_{i=1}^n f_i.
\]

For the diffusion, iterate the heat semigroup identity
\(P_t=G_t+\int_0^t P_s(b\cdot\nabla)G_{t-s}\,ds\).
Indeed Itô's formula for heat-smoothed continuous bounded tests gives the identity. Bounded Borel tests follow by bounded convergence and a monotone class argument. The operator norm of \((b\cdot\nabla)G_s\) on bounded functions is at most \(M\sqrt{2/(\pi s)}\), so the remainder after \(n\) insertions is bounded by \((M\sqrt{2t})^n/\Gamma(1+n/2)\) times the test norm. Gaussian conditioning on the terminal point gives the above bridge, and the gradient on each following heat kernel contributes \(f_i/\sqrt{t a_i}\). Integrating the singular factors gives the Dirichlet law. The bounded drift weak law follows by Girsanov and its reverse. Almost-everywhere density identities at each starting point suffice since proposed endpoints are absolutely continuous.

For Euler write \(Q_h=G_h+(Q_h-G_h)\) and expand the ordered product of \(k\) factors. Each chosen difference followed by \(j_i-1\) heat steps has kernel
\[
 g_{j_i h}(w-h b(X_i))-g_{j_i h}(w)
 =g_{j_i h}(w)\rho_i f_i,\qquad v_i=w/\sqrt{j_i h}.
\]
This expression integrates the derivative over shifts from zero to \(h b(X_i)\) exactly. Each legal tuple of positive \(j_i\)'s with sum at most \(k\) corresponds to a complete rectangular cell of volume \(k^{-n}\) inside the simplex for \((a_1,\ldots,a_n)\). Multiplying its Dirichlet density by \(D\) cancels every \(a_i^{-1/2}\), so upon integration the remaining coefficients are precisely \(\prod_i\rho_i\). The first gap may be zero. No loop of length \(k\) is required.

## Explicit envelope

Use the following parameters.
 
| Target | \(\lambda\) | \(c\) | \(\beta\) |
|---|---:|---:|---:|
| Diffusion | \(1\) | \(0\) | \(0\) |
| Euler | \(\sqrt{8/7}+(4/3)^{3/2}m/2\) | \(1/16\) | \(4m^2\) |

Put \(u=m\lambda,\ \alpha=\pi u^2,\ C=e^{c+\beta\tau},\ q=\alpha\tau,\ v=2u\sqrt\tau\). Then \(|Y_n|\le B_n\), using
\[
 B_{2l}=C q^l/l!\quad(l\ge1),\qquad
 B_{2l+1}=C v q^l/l!\quad(l\ge0).
\]
The sum and first moment are
\[
 H=1+\sum B_n=1+C[(1+v)e^q-1],\qquad
 J=\sum n B_n=C e^q[v+2q(1+v)].
\]

To verify, let \(w=\sqrt{(R^2+r^2)/n}\). Orthogonality gives \(\sum_{i=1}^n |v_i|^2\le R^2+r^2\). In the diffusion case the product of absolute factors is at most \(M^n w^n\). For \(0<b_*\le1\), maximizing over \(R^2\ge0\) gives
\[
 \sigma^3 w e^{-b_* R^2/(2n\tau)}
 \le \sigma^3\sqrt{\tau/b_*}\exp[-1/2+b_* r^2/(2n\tau)]
 \le \sqrt{\tau/b_*}.
\]
The last inequality uses \(3\log(\tau/(\tau-1))\le 3/(\tau-1)\le 4/\tau\). Take \(b_*=1\) for the diffusion.

For Euler let \(\xi_i=M\rho_i\), so \(\sum\xi_i^2\le m^2\) on every legal tuple. The inequality \(|e^a-1|\le |a|e^{\max(a,0)}\) yields the computable pre-query bound
\[
 |f_i|\le M (|v_i|+\xi_i/2)e^{\xi_i|v_i|}.
\]
By quadratic mean, the triangle inequality and Young's inequality, the product of the bounds is at most
\[
 M^n(w+m)^n
 \exp\{\theta(R^2+r^2)/(2\tau)+m^2\tau/(2\theta)\},\qquad\theta=1/8 .
\]
Use the preceding maximum with \(b_*=1-\theta\) and \(\sigma^3m\le (4/3)^{3/2}m\sqrt\tau/2\). Since \(D\le1\), this proves in both cases
\[
 |Y_n|\le C\frac{(\sqrt\pi u\sqrt\tau)^n}{\Gamma(1+n/2)}\le B_n,
\]
where \(\Gamma(l+3/2)\ge l!\sqrt\pi/2\). These bounds hold also for the products of pre-query absolute bounds. The envelope is integrable against the standard Gaussian by the proposal below.

## Sampling and cost

Set \(g=\alpha+\beta,\ \gamma=g+u/[2(1+4u)],\ K_0=e^{c+4g}(1+4u)\). Since \(C\ge1\), concavity of \(\log(1+2u\sqrt{4+s})\) in \(s\) gives
\(H\le K_0e^{\gamma r^2}\). Propose \(z\sim N(0,(1-2\gamma)^{-1}I_3)\) and pass a first test with probability \(H/(K_0e^{\gamma r^2})\), using no oracle calls. The second test has probability \(F/H\). Restart on either failure. The accepted density is the desired one since the standard normal average of \(F\) is one. 


For the second test put \(B=H-1\). A residual draw selects \(n\ge1\) with probabilities \(B_n/B\), then computes \(W=Y_n/B_n\) with \(|W|\le1\). The order law is a mixture with masses proportional to \(e^q-1\) and \(ve^q\) of twice a positive-conditioned Poisson of parameter \(q\) and twice an ordinary Poisson of parameter \(q\) plus one. Equivalently invert the displayed masses by recurrence. Gamma factors follow by recurrence as well.

* For \(H\le2\), pass directly with probability \((2-H)/H\). Otherwise draw one residual and pass if a fresh uniform \(U\) on \([-1,1]\) satisfies \(U\le W\). Its overall probability is \([1+B\mathbb EW]/H=F/H\).
* For \(H>2\) use the doubling factory in walk.md with input probability \(p=\mathbb E[B(1-W)/(2H)]\), generated by fresh independent residuals, and complement the result. Use the gap \(L/H\) with
\[
 L=\exp[-m(r+2\sqrt3)-m^2/2]\le F .
\]
## Optional early comparisons

On \(H\le2\), prior to the first query form an absolute bound for \(W\) using \(M|v_i|\) in the diffusion case or the displayed Euler pre-query bound. If \(|U|\) exceeds this bound, return the sign test \(U<0\). Otherwise query \(b(X_1),b(X_2),\ldots\) in order, replacing each absolute bound by the actual absolute factor and repeating this early test. If all queries were taken, do the exact signed comparison. This procedure never changes the decision.


## Mathematical refinements for this test

* Replace the proposal tangent at \(s=0\) by the tangent at \(s=3\) to \(c+(\alpha+\beta)(4+s)+\log(1+2u\sqrt{4+s})\). This is a log-envelope, so exponentiate after taking the tangent. A tiny positive additive constant in its intercept is allowed to protect the inequality. The tangent slope determines the inflated Gaussian proposal variance.
* Use \(m(r+\pi\sqrt3/2)\) in place of \(m(r+2\sqrt3)\) in the lower margin, from averaging the bridge fluctuation over time. For Euler the resulting sum is a left sum.
* At Euler order one replace the factor \(D\) by its conditional expectation given the rounded gap j, namely \((1+\sqrt{1-1/j})/2\). For larger orders keep the indicated product. The projection of the Gaussian increments can be generated by any isometry onto the rank-3n bridge space. Use the projected squared norm.
* Count all proposals, orders, oracle calls, and random variates, including those used for restarts. Keep the doubling branch for arbitrarily distant proposals. A finite numerical implementation must report invalid values and document what is not certified.
