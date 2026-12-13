# Exact online coins on a sparse spatial range

Fix \(d\ge3\), \(N\ge1\) and a point oracle for \(p:\mathbb R^d\to[\eta,1-\eta]\), with \(0<\eta<1/2\) and a known global \(C^s\) bound. At integer \(s\), bounded Lipschitz derivatives of order \(s-1\) suffice. The client chooses locations and stopping from its own randomness and preceding answers. It sees only the returned bits. Let \(T\) be its number of requests and \(V_h\) the number of distinct half-open dyadic cubes of side \(h\) containing a request. Assume under the ideal fresh-coin law that
\[
 E T\le CN,\qquad E V_h\le C h^{-2}\quad(N^{-1/2}\le h\le1).
\]
At smaller scales \(V_h\le T\) suffices. Uniformly over such clients there is an online implementation giving exactly the fresh-coin law with expected point queries, including setup, bounded by
\[
 \begin{cases}
 O(N^{1-s/2})&0<s<1,\\
 O(\sqrt N\log(2N))&s=1,\\
 O(N^{1/(1+s)})&s>1.
 \end{cases}
\]
It uses \(O(N)\) expected additional work and storage in the real-RAM model specified below. The proof uses the range exponent two, independently of ambient dimension. Constants can depend on the fixed regularity data, \(d\) and \(C\).

## Independent coefficient streams for \(s\ne1\)

Use the [common-mass construction](../SmoothSpeed/upper.md). A stream supplies signs of mean \(\beta\theta\), \(0\le\beta\le1/2\), with \(\theta\in[-1,1]\) revealed by a constant number of point queries. Open blocks of lengths \(1,2,4,\ldots\) on demand. For a block of length \(k\), write \(P_t\) for the iid word mass at mean \(t\) and \(Q=\min(P_{-\beta},P_\beta)\) pointwise. Log concavity gives \(Q\le P_{\beta\theta}\). Draw the common submass \(Q\) without queries, revealing on the complementary branch and drawing its normalized residual \(P_{\beta\theta}-Q\). After revelation, ordinary iid draws suffice for future unopened blocks. The fresh-block revelation probability is at most \(C\beta\sqrt{k}\) by Pinsker, since the endpoint KL divergence is \(k\beta\log((1+\beta)/(1-\beta))\).

For fixed input all streams can equivalently be prepared independently in advance, with only requested prefixes exposed. A block of length \(k\) starts on use number \(k\), decided before that block's draws. If \(D\) counts uses, summing the fresh-block bounds gives
\[
 \Pr(\text{reveal})\le C\beta E\sqrt D
 \le C\beta\min\{E D,\sqrt{\Pr(D>0)\,E D}\}.
 \tag{1}
\]
Indeed the dyadic sum of \(\sqrt k\) for \(k\le D\) is \(O(\sqrt D)\). This argument never conditions on the eventual locations.

On each cube of side \(h\) use tensor interpolation \(A_h\) at fixed rescaled interior nodes, degree \(\lceil s\rceil-1\) per coordinate. Taylor approximation and bounded interpolation norm give uniform error \(O(h^s)\). The restriction of the parent polynomial belongs to the child space, so on the child
\[
 A_h-A_{2h}=D_h\sum_l w_l\theta_l,
 \qquad D_h=C_* h^s,\quad \sum_l|w_l|\le1,\quad |\theta_l|\le1.
\]
Use the child Lagrange basis divided by its Lebesgue bound and absorb that factor into \(D_h\). The node differences are \(p(z_l)-A_{2h}(z_l)\), each costing \(O(1)\) to reveal. Label a separate stream by child width, child address and node.

Start at dyadic width \(H\), evaluating its polynomial lazily on first use per cube. Choose masses \(q_h\ge4D_h\) for \(h=H/2,H/4,\ldots\), with \(R=\sum q_h\le\eta\) and coarse error at most \(\eta/2\). With probability \(1-R\) use the coin of probability \((A_H(x)-R/2)/(1-R)\). On branch \(h\) select node \(l\) with probability \(|w_l(x)|\), using a fair sign for unused mass. Use its stream at \(\beta_h=2D_h/q_h\), reverse the emitted sign if \(w_l(x)<0\), and return one for a positive sign. The branch contributes \(q_h/2+A_h(x)-A_{2h}(x)\) to the success probability. The sum telescopes to \(p(x)\) conditional on the external past, by independent hidden streams and fresh branch choices.

At this width, \(\sum_l E D_l\le CNq_h\) over all streams including cube addresses. Also \(\sum_l\Pr(D_l>0)\lesssim E V_h\) by counting activated streams on each realized path. Cauchy–Schwarz in (1) gives expected cost
\[
 O\left(E V_H+\sum_{h<H} h^s\min\{N,\sqrt{N E V_h/q_h}\}\right).
 \tag{2}
\]
Infinite sets of possible addresses cause no change by monotone convergence.

* For \(s>1\), take \(H\asymp N^{-1/(2+2s)}\) and add \(c(h/H)^{s-1}\) to the minimum masses. As \(E V_h\lesssim h^{-2}\) even below \(N^{-1/2}\), the second bound sums to \(O(\sqrt N H^{s-1})=O(H^{-2})\).
* For \(0<s<1\), use a sufficiently small fixed \(H\), let \(F\asymp N^{-1/2}\) be dyadic, and add \(c(F/h)^{1-s}\) for \(F\le h<H\). Sum the second bound to \(F\), obtaining \(O(\sqrt N F^{s-1})\), and the first below \(F\), obtaining \(O(N F^s)\).

In both cases take \(H\) and \(c\) small enough for the two slack conditions. Throughout, bounded \(N\) may be served directly.

## A stopped edge at critical smoothness

Here \(s=1\). We use the [online edge](../SmoothSpeed/general-coins.md) with [periodic refresh](../SmoothSpeed/general-coins-linear.md). Grouping depths into bands below allows the refresh cost to stay linear even when few cubes in a large ambient grid are visited.

Suppose a parent supplies fresh bits of mean \(u\), the edge must emit bits of mean \(v\), both probabilities lie in \([1/4,3/4]\), and known bounds are
\[
 |v-u|\le\delta,\qquad |u-1/2|,|v-1/2|\le e.
\]
The parameters can be revealed together for \(O(1)\) queries. Write \(P,Q\) for their respective iid word masses. For a word \(y\) of length \(n\) with \(t\) ones let \(A(y)=|t-n/2|+ne\). The derivative in the Bernoulli parameter \(w\) of log word mass is \((t-nw)/(w(1-w))\), so \(P(y)\exp(-8\delta A(y))\le Q(y)\).

Start live with \(M=0\). Refresh before first use and before each interval of at most \(K\) possible calls, on a clock common to the band subtree. On **every** edge, live or revealed, update
\[
 M' =\max\{M,A(y)+K(1+e)\},\qquad h'=\exp(-8\delta M').
\]
A live edge stays live with probability \(\exp[-8\delta(M'-M)]\), otherwise revealing permanently. During the interval hold this \(h'\) fixed. Live edges pass one parent bit through. Revealed edges emit \(a\in\{0,1\}\) with weights \(Q(ya)-h'P(ya)\) without consulting the parent. Record the actual output. These weights are nonnegative because \(A\) grows by at most \(1+e\) per bit.

Given consumed outputs and refresh commands, the live probability after a refresh is \(h'P(y)/Q(y)\). Indeed refresh multiplies the preceding live probability by the stated survival factor. A call then contributes live extension masses \(h'P(ya)/Q(y)\), and the residual weights sum to \(Q(y)-h'P(y)\). The combined law is \(Q(ya)/Q(y)\) and the same live-probability invariant persists. A zero residual denominator is unreachable on that branch. This proves the invariant from the empty word, for any commands chosen without reading private state.

For composition, replace servers by ideal tapes one depth at a time starting at the top. With a shared ideal parent, independent iid tapes for its outgoing edges give the same law because the next recipient is chosen before the next parent draw. Each edge then has independent driving randomness, and its client, including deeper filters, observes only emitted bits and controls refresh commands. The invariant applies under this interleaving. For estimating an edge's actual costs, replace only the servers strictly above it. This preserves its calls and hidden-state law. Clocks are driven by requests to the subtree, never by inspecting the state of an edge being idealized.

Let \(U\) be the event the entire band tree containing this edge starts, \(D\) the calls to this edge and \(S\le D\) its live parent draws. While live, the emitted prefix agrees with the input tape \(Y_i\). Sum refresh failure hazards, each at most \(8\delta(M'-M)\), until revelation or stopping. Pathwise the last such maximum is bounded on \(U\) by
\[
 \max_{j\le S}\left|\sum_{i\le j}(Y_i-u)\right|+2e S+K(1+e).
\]
The event \(S\ge i\) is decided before the \(i\)-th tape bit. The stopped centered sums have terminal second moment at most \(E S/4\), first truncating deterministically and then passing to the limit. Their maximum vanishes for \(D=0\), so Doob's inequality and Cauchy–Schwarz give
\[
 \Pr(\text{reveal})\lesssim\delta\left(
 \sqrt{\Pr(D>0)E D}+ e E D + K(1+e)\Pr(U)\right).
 \tag{3}
\]
The last term pays even for refreshing an unused edge. The first term charges only edges actually called. Neither argument assumes that the eventual occupied cubes are independent of past bits.

## Allocating the bands at critical smoothness

Let \(p_h(x)\) denote \(p\) at the center of the side-\(h\) cube of \(x\). Take dyadic \(H_0\asymp N^{-1/4}\), \(F\asymp N^{-1/2}\), with \(m=\log_2(H_0/F)\) positive. If \(j\) halvings remain, start a band at \(H=2^j F\) and set
\[
 L=\max(1,\lfloor j/(2d)\rfloor),\qquad B=H2^{-L},
 \qquad K=2^{dL},\qquad q=cL/m.
\]
Continue at \(B\) until reaching \(F\). Here \(K\) is the number of leaves in one complete band tree. We have
\[
 K^2\lesssim 2^j\asymp\sqrt N H,\qquad
 \sum_{\rm bands}\sqrt L=O_d(\sqrt m),\qquad
 \sum_{\rm bands}1/L=O_d(1).
 \tag{4}
\]
Indeed \(L\ge j/(4d)\), so \(j\) decreases geometrically and the reciprocal sum is bounded by summing backwards from the final band.

Choose a fresh branch at each request.

* With mass \(q\) for this band, return a bit with mean \(1/2+(p_B(x)-p_H(x))/q\). On first selection of the top cube start a complete tree there. Its top supplies fair bits. Each descendant at width \(r\) represents mean \(1/2+(p_r(x)-p_H(x))/q\), translating its parent by the preceding edge. Use \(\delta_r=C_*r/q\), \(e=C_* H/q\) by Lipschitz continuity. All means lie in \([1/4,3/4]\) for sufficiently large \(N\) since \(H_0 m\to0\). Revealing an edge uses at most three point values. A tick is a selected request to this tree. Refresh all its edges at initialization and after each \(K\) ticks before further use.
* With mass \(\gamma=C_* F\) use \(1/2+(p(x)-p_F(x))/\gamma\) by two direct queries, taking the constant large enough.
* With remaining mass \(1-R\), \(R=c+\gamma\), use \((p_{H_0}(x)-R/2)/(1-R)\), caching the center on demand. Take \(c<\eta/2\) and \(N\) sufficiently large that \(R\le\eta\).

The band means telescope with the last two branches to \(p(x)\), and the edge invariant gives exactness for any adaptive external client. The last two branches together cost \(O(NF+H_0^{-2})=O(\sqrt N)\).

At any fixed band depth of width \(r\), the sums of \(E D\) and \(\Pr(D>0)\) over edges are bounded by \(CNq\) and \(E V_r\lesssim r^{-2}\), respectively. Each tick uses at most one edge at that depth, in the requested cube. The first term of (3) therefore costs \(O(\sqrt{N/q})\) per depth. The second sums over the band to \(O(N H^2/q)\). For the third, only \(O(H^{-2})\) top cubes start in expectation, each with \(O_d(K)\) edges of \(\delta_r\lesssim H/q\). Their full refresh penalty is \(O(K^2/(Hq))\), including unused edges. Thus by (4) the band's expected cost is
\[
 O\left(L\sqrt{N/q}+NH^2/q+K^2/(Hq)\right)
 \ \lesssim\ \sqrt N\left(\sqrt{mL}+m/L\right).
\]
Summing (4) gives \(O(\sqrt N\,m)\). The grouping allows clocks to operate on complete local trees without ever building a global finest grid.

## Work and storage

Assume exact unit-cost real arithmetic, floor, logarithm, exponential, indexed memory and independent uniforms. Count the service's own work. No bound on bit complexity is claimed.

For \(s\ne1\) level selection uses a mixture of geometric and truncated geometric laws sampled by inversion. On opening a block propose a fair word and accept with probability \(Q/P_0\) at the proposed word, valid by geometric averaging of the endpoint masses. On failure reveal and propose repeatedly from \(P=P_{\beta\theta}\), accepting with probability \(1-Q/P\). This branch is entered with probability \(1-\sum Q\), also its success probability per trial. The expected total proposal count is at most two per opened block, conditionally before opening. Word masses use only the positive count. Generate a count in \(O(k)\) work and consume the accepted count by sampling without replacement, retaining the unused portion. Started block lengths sum pathwise to at most twice the uses. Hence expected work is \(O(N)\).

For \(s=1\), pretabulate the band of each of the \(m\) depths and choose a uniform depth on the branch of mass \(c\). The band at that depth has precisely the required probability. Each started tree uses \(O(K)\) space and initialization work, with total expectation
\[
 O\left(\sum_{\rm bands} H^{-2}K\right)
 \lesssim N\sum_{\rm bands}2^{-3j/2}=O(N).
\]
At refresh compute each leaf's deepest revealed ancestor, defaulting to the fair top. Freeze the pointers until the next refresh. On each tick use the pointer to generate one bit, updating its source counts immediately if revealed. Every live edge strictly below this source on the route passes through that same bit. To record these emissions add \((1,a)\) at the selected leaf and subtract it at the source in a difference array for output bit \(a\). A bottom-up subtree sum at the next refresh gives exactly the pending count increments at the intervening live edges, including the leaf if live. Clear the array. This costs constant work per tick plus \(O(K)\) per refresh after \(K\) ticks. The maintained counts suffice because the likelihood ratios depend only on counts and the envelope stays fixed until refresh.

All caches can use a constant expected amortized cost per operation even for unbounded locations. A fixed-length integer key records widths by integer exponents and cube addresses by coordinate floors. Hash \(z\) to \(\lfloor b\{\alpha\cdot z\}\rfloor\) in a table with \(b\) buckets, where braces denote fractional part and \(\alpha\) has independent uniform coordinates. For distinct integer keys the fractional difference is uniform modulo one, so collision probability is at most \(2/b\). Use chaining, doubling at load one and rehashing with fresh randomness. The key sequence is independent of this separate hash randomness because iteration order and timing never enter the algorithm or its client. Conditioning on the sequence gives linear expected total dictionary work and linear storage in the number of keys inserted.
