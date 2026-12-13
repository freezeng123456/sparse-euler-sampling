# Grid-query lower bound at zero drift

Let \(d\ge 3\), \(0<\alpha<1\) and \(M,H>0\) be fixed. Consider
\[
 dX_t=dB_t+\nabla\phi(X_t)\,dt,\qquad X_0=0,
 \qquad \|\nabla\phi\|_\infty\le M,\quad
 [\nabla\phi]_{C^\alpha}\le H .
\]
Here \(B\) is standard \(d\)-dimensional Brownian motion and \(\phi\) may be restricted to smooth compactly supported functions with \(\phi(0)=0\). The bounds are common promises. The algorithm has private randomness, can adaptively ask for \(\phi(x)\) at any point, and gets no other input depending on \(\phi\). Count all queries, including preprocessing, for one draw of the entire joint grid \((X_{j/N})_{j=1}^N\).

**Theorem.** Every almost surely terminating algorithm exact for all these inputs makes, on the single input \(\phi=0\), at least
\[
 \mathbb E_0 Q_N\ \ge\ c(d,\alpha,M,H) N^{(1-\alpha)/2}
\]
queries for all sufficiently large \(N\). This holds even if a point query also returns any local derivatives. No bound on the cost of arithmetic or of generating randomness is needed.

## A one-step signal with a fixed sign

Set \(r=N^{-1/2}\) and \(\delta=\kappa r^{1+\alpha}\). Choose
\[
 g(z)=
 \begin{cases}
 \exp[-1/(1-|z|^2)] & |z|<1,\\
 0 & |z|\ge 1.
 \end{cases}
\]
For centers \(a\in 3r\mathbb Z^d\cap[1,2]^d\), let \(D_a=B(a,r)\) and \(\phi_a(x)=\delta g((x-a)/r)\). The balls are disjoint. Taking a fixed \(0<\kappa\le 1\) with \(\kappa\|\nabla g\|_\infty\le M\) and \(\kappa[\nabla g]_{C^\alpha}\le H\) suffices since the gradient and its seminorm scale by \(\kappa r^\alpha\) and \(\kappa\), respectively.

Over one grid interval under \(\phi_a\), scaling space relative to \(a\) by \(1/r\) and time by \(1/r^2\) gives
\[
 dY_s=dW_s+\delta\nabla g(Y_s)\,ds,\qquad 0\le s\le 1.
\]
Let \(K_\delta f(y)=\mathbb E_y f(Y_1)\), and write \(P_t\) for the Brownian heat semigroup. For \(f(z)=e^{-|z|^2/2}\),
\[
 P_t f(z)=(1+t)^{-d/2}\exp[-|z|^2/(2(1+t))].
\]
Itô's formula for \(P_{1-s}f(Y_s)\) gives the exact identity
\[
 K_\delta f(y)-P_1 f(y)
 =\delta\int_0^1\mathbb E_y
 \big[\nabla g(Y_s)\cdot\nabla P_{1-s}f(Y_s)\big]\,ds .
\]
Both gradients point radially inward wherever nonzero. Their dot product is nonnegative everywhere and has a positive minimum \(m\) on \(1/8\le |z|\le 5/8,\ 0\le s\le 1\). Let \(A=\{1/4\le |y|\le 1/2\}\). Choose \(0<s_*\le 1\) small enough that \(s_*\|\nabla g\|_\infty\le1/16\) and \(\Pr(\sup_{s\le s_*}|W_s|\le1/16)\ge1/2\), which is possible by continuity. On this event, for every starting point in \(A\), \(Y_s\) stays in the larger annulus until \(s_*\). Thus, uniformly in \(N\),
\[
 K_\delta f(y)-P_1 f(y)\ge c_1\delta\qquad (y\in A),\quad c_1=ms_*/2 .
\]

## A test using only observed positions

Write \(Z_j=X_{j/N}\) and let \(\tau_a\) be the first \(j\in\{0,\ldots,N-1\}\) with \(Z_j\in A_a=a+rA\), or \(\infty\) if there is none. Define the following grid statistic on a hit and set it to zero otherwise.
\[
 F_a=K_\delta f\big((Z_{\tau_a}-a)/r\big)-
 f\big((Z_{\tau_a+1}-a)/r\big).
\]
It takes values in \([-1,1]\). Its centering term is used only in the proof. By the Markov property at the first grid hit,
\[
 \mathbb E_{\phi_a}F_a=0,\qquad
 \mathbb E_0 F_a\ge c_1\delta\,\Pr_0(\tau_a<\infty).
\]
Centering under the perturbed kernel leaves only the Brownian hitting probability to estimate. The argument integrates over every unobserved segment, including those before the hit.

Couple the two algorithm runs by the same random tape. Until the first query in \(D_a\), all replies agree. On the event that the zero-input run makes no such query, the two outputs agree. Exactness and the bound on \(F_a\) imply
\[
 2\Pr_0(\text{some query in }D_a)\ge
 c_1\delta\,\Pr_0(\tau_a<\infty).
\]
Each query belongs to at most one ball, so these inequalities can be added.

## Brownian visits to distinct annuli

Let \(V_a=\sum_{j=0}^{N-1}\mathbf 1_{\{Z_j\in A_a\}}\). Given the first Brownian grid hit, the conditional probability of another visit \(k\ge1\) steps later is at most
\[
 |A|r^d(2\pi k/N)^{-d/2}=|A|(2\pi k)^{-d/2},
\]
by the maximum Gaussian density, where \(|A|\) denotes volume. Therefore
\[
 \mathbb E_0 V_a\le C_d\Pr_0(\tau_a<\infty),\qquad
 C_d=1+|A|\sum_{k\ge1}(2\pi k)^{-d/2}<\infty.
\]
There are at least \((6r)^{-d}\) centers for \(r\le1/6\). Their disjoint annuli occupy volume at least \(6^{-d}|A|\) in \([0,3]^d\). The Brownian density is uniformly positive there for \(1/2\le t\le1\). Summing visits over the last half of the grid gives \(\sum_a\mathbb E_0 V_a\ge c_2N\). Consequently
\[
 \mathbb E_0 Q_N\ge\frac{c_1\delta}{2}\sum_a\Pr_0(\tau_a<\infty)
 \ge \frac{c_1 c_2\kappa}{2C_d} N^{(1-\alpha)/2}.
\]

The dimension restriction enters only through the return sum. Truncating it at \(N\) gives a lower bound of order \(N^{(1-\alpha)/2}/\log(2N)\) in dimension two.

**Accuracy caveat.** With uniform total variation error \(\varepsilon\) on the joint grid, each expectation of \(F_a\) can shift by at most \(2\varepsilon\). The query lower bound for \(d\ge3\) then becomes
\[
 \mathbb E_0 Q_N\ge cN^{(1-\alpha)/2}-C\varepsilon N^{d/2},
\]
since there are \(O(N^{d/2})\) centers. This argument gives no growing lower bound at fixed positive tolerance. The coupling also requires local point access, since global information about the input can distinguish the alternatives before any query.
