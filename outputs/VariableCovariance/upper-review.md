# Independent audit of the volatility upper bounds

I found no counterexample to the ideal-law or query bounds in [coins.md](coins.md) and [far.md](far.md) under their fixed-input, private-state assumptions. The combined result covers scalar isotropic volatility with \(0<s\le1\), known global bounds, fixed \(d\ge3\) and unit horizon. The \(s>1\) rate in the coin lemma alone does not establish a diffusion rate in that regime.

## Adaptive calls

The two potential pitfalls are conditioning on the final request set and conditioning on internal revelation events. Neither conditioning is necessary.

* For the common-mass streams, a fresh length-\(k\) block is opened only at use \(k\), before its own randomness. The reveal bound follows by summing \(C\beta\sqrt k\,\Pr(D\ge k)\) over dyadic \(k\). The mixture recovers the entire iid block law, including a partially consumed block's suffix. The suffix need only be fresh given the externally exposed history. Cauchy–Schwarz over active streams gives (2). Substitution of the stated masses yields \(\sqrt N H^{s-1}\) for \(s>1\), and \(\sqrt N F^{s-1}+NF^s\) for \(s<1\), in addition to coarse queries.
* In the critical tree, the live and revealed extension masses given the exposed word sum to \(Q(ya)/Q(y)\). Updating the envelope even after revelation is essential to this identity. Replace parents from the top down. A shared ideal parent can be split into private tapes because routing precedes the draw. To price a particular edge, keep that edge and its descendants real and replace only ancestors. The client of the edge can use descendant randomness, emitted bits and tree ticks. It cannot inspect the edge's private flags. This preserves the joint law of the edge's calls and revelations.
* With the private input tape, \(\{S\ge i\}\) is predictable after adjoining independent randomness. Doob's inequality bounds the expected squared maximum of the centered sums by \(E S\), and the maximum vanishes on \(D=0\). The hazard sum thus gives (3), including the initialization charge for unused edges. Summing over depths gives \(O(L\sqrt{N/q}+NH^2/q+K^2/(Hq))\) per band. Since \(K^2\lesssim\sqrt N H\), \(H\lesssim N^{-1/4}\) and \(q=cL/m\), (4) gives \(O(\sqrt N\,m)\).

## Transition and composition

The terminal freeze has the correct defect sign, and the backward gaps cancel the singularity using each pre-draw remaining duration. On short edges the geometric correction is bounded by \(2G b(h)\). The midpoint tilt cancels the gate and both child denominators. At depth \(j\), the necessary ancestor-uniform event has probability \(4^{-j}\) independently of the Gaussian innovations. Using this larger event avoids assuming that reaching an address is independent of its location. The final gate must precede all point queries to recover (1).

For the local reduction, on the exterior-vertex event the factor \(\exp(-cR^2/t)\) absorbs the endpoint ratio, at most polynomial in \(1/t\) on the indicated region. Inside, the strict variance margin supplies the Gaussian slack. Writing \(u=p_i(y)\), the frozen test has success probability
\[
\tfrac12\left(\frac{1-c_i}{1-c_i u}\right)^{d/2}
\exp\!\left(-\frac{|z|^2 c_i u}{2b_+(1-c_i u)}\right).
\]
This equals the required ratio since \(a(y)=b_+(1-c_i u)\). Using fresh correction randomness on the two reserved branches changes the mean by \(E D_t/B_i\). Each attempt has success density \(p_t/K'\). Summing conditional costs over reached attempts multiplies the uniform per-attempt bounds by \(K'\), even if cost and success are correlated.

Use one private online engine per variance interval \(i\). For fixed \(\sigma\), separate corner and direct evaluations can be folded into client logic. The full exposed transcript therefore agrees with the ideal one, including rejected proposals and adaptive stopping. In that law the far ordinary requests contribute \(O(Ne^{-cNh^2})=O(h^{-2})\) occupied cubes and the near ones satisfy the Brownian range bound. The direct budget is \(O(N^{1-s/2})\) plus \(O(1)\) expected corner queries. Adding the finite family of engines gives \(O(N^{1-s/2})\) for \(s<1\) and \(O(\sqrt N\log(2N))\) for \(s=1\).

## Work model

The separate linear expected work and storage bounds are consistent with the stated exact-real primitives, including floor and indexed memory for the combined implementation. The residual rejection loop costs at most one extra proposal in unconditional expectation per fresh block. For the tree pointers, use the deepest revealed edge on the path **including the leaf itself**. If it is the leaf, the pending increment and subtraction cancel and only the direct source update remains. Keep hash randomness private and independent of routing. These checks establish neither bit complexity nor a practical speedup. The small-time threshold and rejection constants can be extreme.
