# Sparse dates with a bounded vector drift

For \(dX=dW+b(X)dt\) on \(\mathbb R^3\), suppose the only drift information is a whole-vector point oracle and \(|b|\le M=2\). A bounded Borel drift suffices. The following sampler targets the joint law at \(1/16,\ldots,1\) with **fewer than 686 expected oracle calls**. Its discrete version targets the corresponding exact Euler-chain law with **fewer than 984 expected oracle calls**, regardless of the number of Euler steps per stage. Without the optional early comparisons the respective bounds are 1510 and 2172. These are ideal arithmetic guarantees, with fresh independent ideal variates, elementary functions and comparisons. There is no drift-dependent preprocessing, path discretization for the continuous law, or truncation of the Bernoulli factory.

Use \(N=2048\) stages of duration \(t=1/N\), retain every 128th endpoint and set \(m=M\sqrt t=1/\sqrt{512}\). The discrete target uses any positive integer \(k\) Euler steps per stage of size \(h=t/k\). A shorter stage with the same bounds works for a final incomplete block of grid steps, with the cost counted per stage.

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
\(H\le K_0e^{\gamma r^2}\). Propose \(z\sim N(0,(1-2\gamma)^{-1}I_3)\) and pass a first test with probability \(H/(K_0e^{\gamma r^2})\), using no oracle calls. The second test has probability \(F/H\). Restart on either failure. The accepted density is the desired one since the standard normal average of \(F\) is one. The mean number of proposed endpoints per stage is \(K_0(1-2\gamma)^{-3/2}\), less than 1.303 for diffusion and 1.512 for Euler.

For the second test put \(B=H-1\). A residual draw selects \(n\ge1\) with probabilities \(B_n/B\), then computes \(W=Y_n/B_n\) with \(|W|\le1\). The order law is a mixture with masses proportional to \(e^q-1\) and \(ve^q\) of twice a positive-conditioned Poisson of parameter \(q\) and twice an ordinary Poisson of parameter \(q\) plus one. Equivalently invert the displayed masses by recurrence. Gamma factors follow by recurrence as well.

* For \(H\le2\), pass directly with probability \((2-H)/H\). Otherwise draw one residual and pass if a fresh uniform \(U\) on \([-1,1]\) satisfies \(U\le W\). Its overall probability is \([1+B\mathbb EW]/H=F/H\).
* For \(H>2\) use the [doubling factory](../HiddenMap/FACTORY.md) with input probability \(p=\mathbb E[B(1-W)/(2H)]\), generated by fresh independent residuals, and complement the result. Use the gap \(L/H\) with
\[
 L=\exp[-m(r+2\sqrt3)-m^2/2]\le F .
\]
Indeed conditional Jensen on the Brownian likelihood gives this lower bound. In continuous time the conditional mean of the stochastic integral is the time integral of the conditional means of \(b(V_s)\cdot(y-V_s)/(t-s)\) under a Brownian bridge \(V\), as follows by testing against smooth endpoint functions and applying Itô isometry. Its absolute value is at most \(m(r+\int_0^1\sqrt{3/(1-s)}\,ds)\). In the Euler case the discrete likelihood uses the left endpoint on each grid interval. Conditional Gaussian increments yield the same bound using the left Riemann sum of the increasing integrand. In both cases the quadratic cost is at most \(m^2/2\). Hence \(2p=1-F/H\le1-L/H\), and the factory needs fewer than \(17H/L\) expected input flips. This branch cannot be dropped even at tiny probability.

All cost integrals below use \(z\sim N(0,I_3)\). The mean number of times the second test is reached in a measurable region per accepted stage is the integral of \(H\) on that region. This follows by summing independent attempts until success. The two branches cost at most
\[
 2N\mathbb E J,\qquad
 17N\mathbb E[\mathbf1_{H>2}H^2J/((H-1)L)]
 \le34N\mathbb E[\mathbf1_{H>2}HJ/L]
\]
respectively over all dates. For the first, let \(T=(1-2g)^{-1}\) and use \(v\le4u+u r^2/2\). Gaussian moments give the bound
\[
 2Ne^{c+4g}T^{3/2}
 \left[4u+3uT/2+2\alpha\left((1+4u)(4+3T)+u(12T+15T^2)/2\right)\right].
\]
For the second take \(R_*=6\) for the diffusion or \(4.5\) for Euler, where \(H(R_*)<1.993\) or \(<1.996\) respectively. Monotonicity gives \(r>R_*\) in this branch. Bound \(J\le K_0 e^{\gamma r^2}(1+2\alpha\tau)\), and use \(mr\le mR_*/2+mr^2/(2R_*)\). With \(a_*=1/2-2\gamma-m/(2R_*)>0\), set
\[
 I_0=\frac{e^{-a_*R_*^2}}{2a_*R_*},\qquad
 I_j=\frac{R_*^{j-1}e^{-a_*R_*^2}+(j-1)I_{j-2}}{2a_*}\quad(j=2,4).
\]
By integration by parts these bound the Gaussian tail moments. The factory contribution is at most
\[
 34N\sqrt{2/\pi}K_0^2 e^{mR_*/2+2m\sqrt3+m^2/2}[(1+8\alpha) I_2+2\alpha I_4] .
\]
These two expressions give at most 1509.45 and 0.12 calls for diffusion, or 1977.93 and 193.06 for Euler.

## Optional early comparisons

On \(H\le2\), prior to the first query form an absolute bound for \(W\) using \(M|v_i|\) in the diffusion case or the displayed Euler pre-query bound. If \(|U|\) exceeds this bound, return the sign test \(U<0\). Otherwise query \(b(X_1),b(X_2),\ldots\) in order, replacing each absolute bound by the actual absolute factor and repeating this early test. If all queries were taken, do the exact signed comparison. This procedure never changes the decision.

For an upper bound on calls enlarge the direct-branch domain to all endpoints after writing the query probabilities as nonnegative absolute products. The factor \(B_n\) in the order probability cancels the divisor of \(W\), and the likelihood ratio restores the ordinary bridge law. Integrating over the standard Gaussian endpoint makes the \(v_i\) independent standard normal vectors conditional on the gaps, including when \(s_0=0\). Each \(X_i\) depends only on prior increments, so expectations of products are bounded by integrating from last to first. For factors already queried, the expected absolute factor divided by \(M\) is at most \(\nu=\sqrt{2/\pi}\). For Euler this uses
\[
 \mathbb E |e^{aZ-a^2/2}-1|=4\Phi(a/2)-2\le a\nu,\quad Z\sim N(0,1),\ a\ge0 ,
\]
obtained by splitting at \(Z=a/2\). For unevaluated factors the corresponding bounds are \(\mu=2\nu\) in the diffusion case and
\[
 \mu=e^{m/2}\left[2\nu(1-m)^{-2}+(m/2)(1-m)^{-3/2}\right]
\]
for Euler, by \(m|v_i|\le m(1+|v_i|^2)/2\) and Gaussian integration. With \(D\le1\), the total direct-branch calls are at most
\[
 2N\sum_{n\ge1} d_n\frac{1-(\nu/\mu)^n}{1-\nu/\mu},
 \qquad d_n=\frac{(\sqrt\pi m\mu)^n}{\Gamma(1+n/2)}.
\]
This is below 685.28 and 789.82 respectively. For reproducible upper bounds sum terms one through eight, then use \((d_9+d_{10})/[(1-\pi m^2\mu^2/5)(1-\nu/\mu)]\) for the remaining sum inside the factor \(2N\), by the two-index recurrence. Adding the previous factory bound proves the advertised totals.

The extra cost per sampled order is linear in \(n+1\) in the ideal model. The bounds control expected oracle calls, not floating-point exactness or measured wall time. Euler exactness concerns that grid's transition law. No claim about its bias relative to the continuous law is needed to use the continuous construction.
