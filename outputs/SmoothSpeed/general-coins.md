# Online exact coins at the critical exponent

Assume the access model of [upper.md](upper.md) with \(s=1/2\). Write \(H\) for a known Hölder constant of \(p\) and let \(T\) be the number of requests, with \(ET\le C_0N\), \(N\ge1\). The client may choose each point on the circle and decide whether to stop using earlier answers and independent randomness. It cannot read private sampler state, query counts or timing. There is an exact service using
\[
 O_{H,\eta,C_0}(\sqrt N\log(2N))
\]
expected point evaluations, including setup. No distributional assumption on the locations or time mesh is needed. The simple implementation here takes \(O(N\log(2N))\) expected real-RAM work. A [separate implementation](general-coins-linear.md) addresses its arithmetic overhead.

## One edge

Let the parent and child have unknown probabilities \(u,v\in[\eta,1-\eta]\), with known \(|u-v|\le\delta\) and \(\max(|u-r|,|v-r|)\le e\) for a known center \(r\in[0,1]\). The parent supplies fresh Bernoulli draws. Revealing \(u,v\) costs at most two evaluations. Write \(P,Q\) for the respective iid word masses. For a word \(y\) of length \(n\) with \(t\) ones, set
\[
 A(y)=|t-nr|+ne,\quad M(y)=\max_{z\text{ prefix of }y}A(z),\quad
 h(y)=\exp[-c\delta M(y)],\qquad c=[\eta(1-\eta)]^{-1}.
\]
The derivative of the log word mass at \(w\) is \((t-nw)/[w(1-w)]\). Integration from \(u\) to \(v\) gives \(P(y)h(y)\le Q(y)\). The factor \(h\) starts at one and never increases.

Start live. On a request after emitting \(y\), do the following.

1. If live, get a fresh parent bit \(b\). Remain live and output \(b\) with probability \(h(yb)/h(y)\). On failure discard \(b\), reveal \(u,v\) and switch permanently to the revealed state.
2. Every revealed edge, including one just switched, returns a bit \(a\) with weights
\[
 W_a=Q(ya)-P(ya)h(ya),\qquad a\in\{0,1\}.
\]
Use the actual output bit to update \(n,t,M\) in either case. The discarded bit is absent from these statistics.

For deterministic invocation counts, induction gives total mass \(Q(y)\) and live mass \(P(y)h(y)\) on prefix \(y\). The live extensions have masses \(P(ya)h(ya)\). All old and new revealed paths together have available mass \(Q(y)-\sum_a P(ya)h(ya)=\sum_a W_a\). Thus the weights are nonnegative, a zero denominator is unreachable, and the induction holds. Only constant-size statistics are needed.

For adaptive composition, idealize the parent servers one depth at a time. For fixed input, fresh parent draws can equivalently be supplied by an independent iid tape for each outgoing edge, since each choice of edge precedes its next draw. Each edge, driven by its own tape and independent uniforms, produces a private iid output stream by the induction. Interleaving these streams based on consumed outputs and independent client randomness preserves their fresh conditional laws. This proves the replacement at the next depth, including for clients comprising other edge filters. For cost analysis at a given depth, make the replacements only above that depth. The call schedule can depend on all past parent bits used there, but it cannot inspect unused bits.

## Cost without blocks

Let \(D\) count calls to one edge, and \(S\le D\) its number of parent draws including the possible failed draw. For the parent input tape write \(Y_{1:i}\) for the first \(i\) bits. While live the preceding input and output prefixes agree. At each drawn bit, the conditional probability of switching after seeing that bit is at most
\[
 c\delta\big[M(Y_{1:i})-M(Y_{1:i-1})\big].
\]
Summing these hazards until the last draw bounds the probability of ever revealing by \(c\delta E M(Y_{1:S})\). The event \(S\ge i\) is decided before the next independent parent bit. Hence the stopped centered sums of \(Y_i-u\) are martingales with terminal second moment at most \(ES/4\). Apply Doob's \(L^2\) inequality first with deterministic truncation and pass to the limit. Since \(|u-r|\le e\),
\[
 \Pr(\text{reveal})\le c\delta\big(\sqrt{ED}+2e\,ED\big).
\]
This bound allows a client to concentrate subsequent requests where earlier outputs were extreme.

## Hierarchy

Let \(L=2^{\lceil(\log_2N)/6\rceil}\), \(R=L^3\), \(F=L^6\). Precompute \(p\) at all \(R\asymp\sqrt N\) root midpoints. Within each root use its midpoint value as \(r\) and \(e=H/\sqrt R\). For each successive dyadic resolution \(B=2R,4R,\ldots,F\), a child edge translates its parent's midpoint coin to its own with \(\delta_B=H\sqrt{2/B}\). A request follows the nested half-open cells of its location.

At the finest cell with midpoint probability \(v\), set \(\gamma=H/(\eta\sqrt F)\). For \(0<\gamma<1\) use its coin with probability \(1-\gamma\). On the branch of probability \(\gamma\), evaluate \(v,p(x)\) and draw with probability \(v+(p(x)-v)/\gamma\), which lies in \([0,1]\). This mixture gives \(p(x)\). For \(\gamma=0\) just use the midpoint coin, and for \(\gamma\ge1\) evaluate \(p(x)\) directly.

At resolution \(B\), \(\sum ED\le ET\). Cauchy–Schwarz bounds expected revelations there by
\[
 C\delta_B\left(\sqrt{B N}+eN\right).
\]
The first term costs \(O(\sqrt N)\) per resolution. The second sums geometrically to \(O(N/R)\). The root cache and terminal correction together cost \(O(R+N/\sqrt F)\). This proves the query claim with \(O(F)\) storage. Combined with [upper.md](upper.md), the hidden-map transition now inherits the critical rate on arbitrary grids. The earlier extra square root of a logarithm came from selecting a single correction level at each toss. The online filter uses the same bit through every live edge.
