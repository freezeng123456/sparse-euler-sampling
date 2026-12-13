# Reducing hidden-map transitions to uniform marked points

Let \(0<a<m\le f\le M<b\), with \(f\) periodic of period one, and set \(p=(f-a)/(b-a)\). At mesh \(1/N\) choose \(J=\lceil(\log_2N)/2\rceil\) and \(h=2^{-J}\), so \(1/2<h\sqrt N\le1\). The reduction needs the following service. Given a cell \([rh,(r+1)h)\) on the line, return a uniform point \(w\) there, marked by \(T\in\{a,b\}\) with \(\Pr(T=b\mid w)=p(w)\). Each pair is fresh conditional on the external past. Only \(2^J\) service keys are needed, indexed by \(r\bmod 2^J\), translating the returned point by an integer. Cell and point selection may use consumed pairs, never unread data or private sampler flags.

For the transition in [OBSTRUCTION](../HiddenMap/OBSTRUCTION.md), one attempt at current \(x\) uses a proposed endpoint of density \(g_x(z)=a\sqrt N\,\phi(a\sqrt N(z-x))\), with \(\phi\) the standard Gaussian density. Draw the endpoint and its mark jointly as follows.

1. Put \(r_0=\lfloor x/h\rfloor\), draw \(l\in\mathbb Z\) with probabilities \(q_l=2^{-|l|}/3\), and request a pair \((z,T)\) in cell \(r_0+l\).
2. Keep the pair with probability \(h g_x(z)/(A q_l)\), otherwise repeat step 1 with independent draws. One valid constant is
\[
 A=\max\left(1,\frac{6a}{\sqrt{2\pi}}\exp\left[2(\log2)^2/a^2\right]\right).
\]
Indeed \(|z-x|\ge h(|l|-1)_+\), so \(hg_x(z)/q_l\le (3a/\sqrt{2\pi})2^{|l|}\exp[-a^2(|l|-1)_+^2/8]\le A\). The accepted endpoint has density \(g_x\) with the specified mark law. This costs \(A\) pairs on average. The geometric offset is sampled in constant expected work.

Given \(z\), put \(d=|z-x|\). Pass the Jacobian test with probability \(T/b\). For each of \(K\sim\mathrm{Pois}((b^2-a^2)Nd^2/2)\) independent marks use two independent uniform marked points on the segment from \(x\) to \(z\), rejecting with probability \((T_1T_2-a^2)/(b^2-a^2)\). To obtain **each point separately**, select uniformly one of the cells meeting the segment in positive length, request its pair and repeat until the point belongs to the segment. The cells are consecutive and their union has length at most \(d+2h\). This gives the correct uniform law and costs at most \(1+2h/d\) pairs in expectation. For \(d=0\) there are no marks. The apparent singularity is harmless since the Poisson rate vanishes quadratically at zero.

Taking conditional means, the probability of passing all tests given \(z\) is
\[
 \frac{f(z)}b\exp\left[-\frac{Nd^2}2(\bar f^2-a^2)\right],
\]
where \(\bar f\) is the segment average. Multiplying by \(g_x\) gives \(a/b\) times the desired transition density \(\sqrt N f(z)\phi(\sqrt N(L(z)-L(x)))\). Restart the attempt from the same \(x\) on rejection. Even charging all marks on every attempt, the expected pair count per accepted transition is at most
\[
 \frac ba\left[A+(b^2-a^2)\left(a^{-2}+2a^{-1}\sqrt{2/\pi}\right)\right].
\]
This follows from \(E[d^2]=1/(Na^2)\) and \(E[d]=\sqrt{2/\pi}/(a\sqrt N)\), with renewal at every attempted endpoint. Thus the adaptive outer path algorithm needs only \(O(N)\) expected pair requests and \(O(N)\) expected additional unit-cost operations. There is no auxiliary-time simulation.

## Binomial counts from an unknown small perturbation

Let \(a\in[\eta,1-\eta]\) be known, with \(0<\eta\le1/2\). In this section \(a\) denotes a binomial center, independently of the diffusion bounds. Independent calls return \(Y\in[-1,1]\) of unknown mean \(\mu\), at bounded expected unit cost. For \(k\ge1\), \(0\le\delta\sqrt k\le\eta/2\), the algorithm below samples \(\operatorname{Bin}(k,a+\delta\mu)\) exactly with \(O_\eta(\delta\sqrt k)\) expected calls and \(O_\eta(\sqrt k)\) expected real-arithmetic work.

Denote the ordinary binomial masses by \(P_a(t)\). Expand the log likelihood
\[
 F(t)=\log\frac{P_{a+\delta\mu}(t)}{P_a(t)}
 =\sum_{r\ge1}c_r(t)\mu^r,\qquad
 c_r=\frac{\delta^r}r\left[(-1)^{r+1}\frac{t}{a^r}-\frac{k-t}{(1-a)^r}\right].
\]
Write \(u=\delta/\eta\), \(\lambda=\delta/[a(1-a)]\), \(B_1=\lambda|t-ka|=|c_1|\), \(b_r=ku^r\) for \(r\ge2\), and \(B_2=ku^2/(1-u)\). Then \(|c_r|\le b_r\) for \(r\ge2\), so \(B=B_1+B_2\) dominates the absolute series.

**Count(k, a, δ, drawY)**

1. If \(k=0\) return zero. If \(\delta=0\) use an ordinary binomial. Otherwise for each \(s\in\{-1,1\}\) compute
\[
 z_s=1-a+a e^{s\lambda},\quad
 w_s=e^{-s\lambda ka}z_s^k,\quad
 q_s=a e^{s\lambda}/z_s .
\]
2. Select \(s\) with weights \(w_s\), then propose \(t\sim\operatorname{Bin}(k,q_s)\). Keep with probability \(1/(1+e^{-2B_1})\), otherwise restart at step 2.
3. Draw \(K_1\sim\mathrm{Pois}(2B_1)\), \(K_2\sim\mathrm{Pois}(2B_2)\) independently. At each of the first \(K_1\) marks take \(r=1\), \(v=\operatorname{sgn}(t-ka)\). At each of the other \(K_2\) marks choose \(r\ge2\) with probability \((1-u)u^{r-2}\) and put
\[
 v=\frac{c_r}{b_r}
   =\frac{(-1)^{r+1}t(\eta/a)^r-(k-t)(\eta/(1-a))^r}{kr}.
\]
Pass each mark with probability \((1+v\prod_{i=1}^r Y_i)/2\) using fresh calls. Restart at step 2 on any failure. Return \(t\) when all marks pass.

The tilted proposals contribute \(P_a(t)(e^{B_1}+e^{-B_1})/(w_++w_-)\), reduced by the first test to \(P_a(t)e^{B_1}/(w_++w_-)\). The Poisson tests pass with probability \(e^{F-B}\). Each successful trial therefore contributes
\[
 \frac{P_{a+\delta\mu}(t)}{e^{B_2}(w_++w_-)}.
\]
By Hoeffding's lemma \(w_s\le e^{k\lambda^2/8}\), and \(k\lambda^2\le1\), \(B_2\le1/2\). The expected trials are at most \(2e^{5/8}<4\). The tilted probabilities satisfy \(|q_s-a|\le\lambda/4\) by the derivative of the logistic function. Thus \(E|t-ka|\le\sqrt k/2+k\lambda/4=O(\sqrt k)\). Even charging every proposed count all marks, expected calls per trial are at most
\[
 2E B_1+2\sum_{r\ge2}r b_r=O_\eta(\delta\sqrt k+k\delta^2)=O_\eta(\delta\sqrt k).
\]
The same order holds by renewal through success.

**Ordinary binomial implementation.** For any known \(q\) bounded away from zero and one, take mode \(m=\lfloor(k+1)q\rfloor\). Propose \(d\) of mass proportional to \(e^{-|d|/\sqrt k}\) by a difference of independent geometric variables. Reject if \(t=m+d\notin[0,k]\). Otherwise, with \(h=|d|\), retain with probability
\[
 \frac{P_q(t)}{P_q(m)}\exp(h/\sqrt k-9/8).
\]
Successive ratios away from the mode are at most \(e^{-i/k}\) for a move from distance \(i\) to \(i+1\). On the right divide the ratio by that at the mode and use \((k-m-i)/(k-m)\le e^{-i/k}\), on the left use \((m-i)/m\le e^{-i/k}\), considering feasible moves only. The mass ratio is at most \(e^{-h(h-1)/(2k)}\), validating the envelope by completing the square. Compute the ratio by \(h\) successive factors. The per-trial success probability is \(e^{-9/8}/(P_q(m)\sum_{d\in\mathbb Z}e^{-|d|/\sqrt k})\), bounded below by Stirling's estimate \(P_q(m)=O(k^{-1/2})\). Since \(E|d|=O(\sqrt k)\), this costs \(O(\sqrt k)\) expected operations. The tilted \(q_s\) are uniformly interior because \(|\lambda|\le1\).

## Critical Hölder cell service

Assume \(|p(x)-p(y)|\le H\sqrt{|x-y|}\) with known \(H>0\) and \(p\in[\eta,1-\eta]\). Let \(B_0=2^J\asymp\sqrt N\) as in the geometry reduction. Put \(H_*=\max(H,H/(4\eta))\), and let \(K\) be the largest power of two at most
\[
 B_0\min(1,\eta^2/(4H_*^2)).
\]
If this upper limit is below one, use the direct pointwise transition instead. This concerns only bounded \(N\) at fixed class constants. Otherwise \(K\asymp B_0\). This choice ensures all perturbations obey the count lemma and terminal bounds below. A constant input with \(H=0\) needs one evaluation only.

**NextPair(root)**

* Each root cell has a private point buffer and next size initially one. Cache \(p\) at each root midpoint.
* If the buffer is empty, call **Batch** on that root with its next size \(k\), replace its buffer by the result and change next size to \(\min(2k,K)\).
* Pop one marked point, translating by the desired integer. Retain all unused points across every outer rejection. Only consumed pairs and fresh external randomness may determine later requests.

**Batch(I, k)**

1. Set \(a_0=p(\operatorname{mid}(I))\), \(\delta_0=H\sqrt{|I|}\). Draw \(n\) by **Count** with \((k,a_0,\delta_0)\) and fresh values \((p(U)-a_0)/\delta_0\), with \(U\) uniform in \(I\).
2. Put \(l=\log_2 k\). Call **Place** on \((I,n,p,l)\) and \((I,k-n,1-p,l)\), marking their results respectively by the upper and lower diffusion bounds. Concatenate and uniformly shuffle all \(k\) pairs.

**Reciprocal(I, g)** draws \(D\) with \(\Pr(D=d)=\eta(1-\eta)^d\), then returns
\[
 Z=\eta^{-1}\prod_{i=1}^D\frac{1-g(U_i)}{1-\eta},
\]
using independent uniforms in \(I\). Here \(g=p\) or \(1-p\). The geometric series gives \(EZ=1/\bar g_I\), \(0\le Z\le1/\eta\).

**Place(I, n, g, l)**

* Return immediately for \(n=0\). If \(l>0\), split \(I\) into halves \(L,R\), set \(\delta=H\sqrt{|I|}/(4\eta)\), and call **Count** with \((n,1/2,\delta)\). Each draw uses independent \(U_L,U_R\) uniform in the respective halves and a fresh **Reciprocal(I,g)**, returning \((g(U_L)-g(U_R))Z/(4\delta)\). For the resulting count \(t\) call **Place** on \((L,t,g,l-1)\) and \((R,n-t,g,l-1)\). The split probability is exactly
\[
 \tfrac12+\frac{\bar g_L-\bar g_R}{4\bar g_I}=\frac{\bar g_L}{2\bar g_I}.
\]
* At \(l=0\), independently generate \(n\) points. Propose uniform \(x\) on \(I\). With \(D_*=H\sqrt{|I|}/\eta\le1\), accept immediately with probability \((1-D_*)/(1+D_*)\). Otherwise draw independent uniform \(U\) on \(I\) and fresh **Reciprocal(I,g)**, put \(R=(g(x)-g(U))Z\), then accept with probability \((D_*+R)/(2D_*)\). Repeat on failure. Since \(|R|\le D_*\) and \(1+E[R\mid x]=g(x)/\bar g_I\), accepted points have density proportional to \(g\) and expected query cost \(O(\sqrt{|I|})\) each.

The successive binomial counts give the multinomial cell and label counts of iid pairs. The conditional locations and shuffle restore the iid ordered law. For linear work use a single preallocated array and assign disjoint index ranges recursively, shuffling once.

At relative depth \(l\), the counts sum to \(k\) in at most \(2^{l+1}\) nonempty nodes. Their square roots sum to at most \(\sqrt{2^{l+1}k}\). The expected arithmetic work over all levels is \(O(k)\) by geometric summation. Each level costs \(O(\sqrt{k/B_0})\) expected calls, as do the initial label split and terminal points together. For \(D_r\) requests in root \(r\), the total started lengths are at most \(2D_r\), and the sum of their square roots is at most \(C(\sqrt{D_r}+D_r/\sqrt K)\). Charging conditional costs at starts, summing over \(B_0\) roots and using \(\sum_r ED_r=O(N)\) gives \(O(\sqrt N\log(2N))\) expected point evaluations including the coarse cache and \(O(N)\) expected work. Work counts ideal arithmetic, elementary functions, floor, indexed storage and random draws. The analysis gives no finite-precision guarantee.
