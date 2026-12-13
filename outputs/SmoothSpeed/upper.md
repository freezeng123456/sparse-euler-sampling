# Exact simulation by sharing noisy coefficient observations

Let \(f\) be 1-periodic, \(0<m\le f\le M\), with a known common \(C^s\) bound, \(s>0\), using Hölder bounds at noninteger orders and bounded derivatives at integer orders. Count all point queries to \(f\), including preprocessing. Arithmetic and independent randomness are free. The exact expected call bounds below apply to any adaptive algorithm using only fresh Bernoulli draws at requested \(x\) with
\[
 p(x)=(f(x)-a)/(b-a)\in[\eta,1-\eta],\qquad 0<a<m<M<b,
\]
and an expected number of requests at most \(C N\). The implementation's private state is hidden from this algorithm.

For the driftless path in [OBSTRUCTION](../HiddenMap/OBSTRUCTION.md), use that transition proposal with bounds \(a,b\). Form \(T=a+(b-a)\operatorname{Bern}(p(x))\). Pass the Jacobian test with probability \(T/b\). At each Poisson mark reject with probability \((T(U)T(V)-a^2)/(b^2-a^2)\) using independent draws. Taking conditional means gives the exact old probabilities, hence at most \((b/a)^3N\) expected draws for any time grid. Neither the known mean nor an integral oracle is needed.

## Simulating a reusable stream

This step uses the existing [DirectLine common-mass sampler](../DirectLine/THEORY.md) and [CellCoins](../CellCoins/README.md). The new application below combines the hidden-map transition with polynomial details and a smoothness-dependent choice of scale probabilities.

For a fixed unknown \(\theta\in[-1,1]\), simulate iid signs of mean \(\beta\theta\), \(0\le\beta\le1/2\). Revelation of \(\theta\) costs one query. Before revelation, start independent blocks of lengths \(1,2,4,\dots\) as needed. For a word of length \(k\) let \(P_t\) be its iid mass at mean \(t\) and put \(Q=\min(P_{-\beta},P_{\beta})\) pointwise. Log-concavity gives \(P_{\beta\theta}\ge Q\). With probability \(\sum Q\), sample from the normalized common part. Otherwise reveal \(\theta\) and sample the normalized residual. Subsequently use the known mean. The common and residual laws reduce to binomial counts and a uniform permutation. The revelation probability on a fresh block satisfies
\[
 1-\sum Q=\mathrm{TV}(P_{-\beta},P_{\beta})\le C\beta\sqrt{k},
\]
by Pinsker and \(k\beta\log((1+\beta)/(1-\beta))\le C k\beta^2\). Empty branches are skipped.

Viewed from outside, each block is iid and independent of past data for fixed input. Equivalently, privately prepare independent whole streams and expose only their requested prefixes. This distinction matters since conditional on a private common-part flag the signs need not be independent. If \(D\) is the adaptive request count for this stream, the event of starting the block of length \(k=2^d\) requires \(D\ge k\) and is decided before that block. Summing fresh-block probabilities gives expected revelations at most
\[
 C\beta\sum_{d\ge0}2^{d/2}\Pr(D\ge 2^d)\le C'\beta\mathbb E\sqrt D\le C'\beta\sqrt{\mathbb E D}.
\]
For sparse use, taking blocks of length one gives the alternative bound \(C\beta\mathbb E D\). No independence of stopping times and observed signs is assumed.

## Randomizing a smooth coin

On every dyadic cell at level \(j\), interpolate \(p\) at \(d+1\) fixed rescaled distinct interior nodes by a polynomial of degree \(d=\lceil s\rceil-1\), obtaining \(A_j\). Taylor approximation and bounded interpolation norm give \(\|p-A_j\|_\infty\le C2^{-js}\). Use half-open cells on the circle. On a level-\(j+1\) cell the detail \(A_{j+1}-A_j\) interpolates its values \(c_l\) at the child nodes, where \(|c_l|\le C2^{-js}\), each computable in \(O_s(1)\) calls. Write
\[
 A_{j+1}(x)-A_j(x)=D_j\sum_{l=0}^d w_l(x)\theta_l,\qquad
 D_j=C_*2^{-js},\quad |\theta_l|\le1,\quad \sum_l |w_l(x)|\le1.
\]
Here \(w_l\) are Lagrange polynomials divided by a common Lebesgue bound, absorbed into \(D_j\), and \(\theta_l\) index separate streams by level, cell and node.

Precompute \(A_J\). Choose \(r_j\ge4D_j\), \(j\ge J\), with \(R=\sum r_j\le\eta\) and \(\|A_J-p\|_\infty\le\eta/2\). With probability \(1-R\) use a coin of mean \((A_J(x)-R/2)/(1-R)\). With probability \(r_j\) choose level \(j\), select \(l\) with probability \(|w_l(x)|\), take a sign of mean \(\beta_j\theta_l\), \(\beta_j=2D_j/r_j\), and flip its sign when the weight is negative. For leftover weight use a fair sign. Return one for a positive sign. The mean telescopes to \(p(x)\), also conditional on every external history.

There are \(O_s(2^j)\) streams per level with total expected requests at most \(CNr_j\), by fresh independent level selection on each reached request. Cauchy–Schwarz and the stream bounds give total expected cost
\[
 O\!\left(2^J+\sum_{j\ge J}\min\left\{N2^{-js},\ \sqrt N\,2^{j(1/2-s)}r_j^{-1/2}\right\}\right).
\]
Choose block mode per level in advance. The following allocations use \(4D_j\) plus the specified extra mass. Take \(J\) at least a fixed sufficiently large constant to meet the two slack requirements, and make the extra mass small by a fixed prefactor.

* For \(s>1/2\), set \(J=\lceil(\log_2 N)/(2s+1)\rceil\) up to that lower cutoff. Add \(c2^{-\alpha(j-J)}\) with \(0<\alpha<2s-1\). The second bound sums geometrically to \(O(\sqrt N 2^{-J(s-1/2)})\). The total is \(O(N^{1/(2s+1)})\), matching the fixed-TV lower bound of OBSTRUCTION.
* For \(0<s<1/2\), take fixed \(J\) and \(K=\max(J,\lceil\log_2 N\rceil)\). Add \(c2^{-\alpha(K-j)}\) for \(J\le j\le K\), \(0<\alpha<1-2s\). Sum the second bound through \(K\) and the first thereafter for \(O(N^{1-s})\).
* At \(s=1/2\), use the same \(J,K\) and add \(c/(K-J+1)\) through \(K\). This yields \(O(\sqrt N(1+\log N)^{3/2})\).

For the diffusion grid, the [uniform marked-point reduction](geometry.md) improves the critical bound to \(O(\sqrt N\log(2N))\) expected queries with linear expected work. It exploits the distribution of requested positions.

## Arithmetic cost

The expected incremental work of the coin implementation is \(O(N)\) on a real RAM with unit-cost arithmetic, elementary functions, floor, indexed memory and random draws. The complete driftless sampler also has \(O(N)\) expected work, including generating Poisson marks (even by exponential waiting times). This does not bound bit complexity.

Use DirectLine's count implementation. Propose a fair word and accept it with probability \(Q/P_0\le1\), by geometric averaging of the endpoint masses. Otherwise reveal the coefficient, then repeatedly propose from \(P=P_{\beta\theta}\) and retain with probability \(1-Q/P\). This branch has probability \(1-\sum Q\) and the same success probability on each trial, so the expected number of word proposals per fresh block is at most two. Each test uses just the positive count, sampled even by \(k\) individual draws. Store the accepted count and remaining length, and consume by sampling without replacement. Preserve unread signs through every rejection and revelation. Ordinary known-mean draws can replace only future unopened blocks. Each started block costs \(O(k)\) in conditional expectation before generation, with total lengths at most twice the number of stream requests pathwise.

The level distribution is a mixture of uniform, geometric or truncated geometric laws with explicit inverse CDFs. For \(s>1/2\) index base cells directly and use a binary trie for descendants. The unconditional extra traversal per request is bounded by \(C\sum_j r_j(1+j-J)=O(1)\). For \(s\le1/2\), allocate empty slots through level \(K+1\) for \(O(N)\) work and space and use tries only beyond that level, where \(\sum_{j>K}r_j(1+j-K)=O(1)\). Empty slots contain no oracle data. This gives expected storage \(O(N)\) or less.
