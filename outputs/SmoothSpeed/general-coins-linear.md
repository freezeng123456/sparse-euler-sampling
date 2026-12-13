# Linear expected work for the online critical coin service

Use the notation and real-RAM assumptions of [general-coins.md](general-coins.md) and [upper.md](upper.md). The implementation below retains the \(O(\sqrt N\log(2N))\) expected query bound with \(O(N)\) expected work and \(O(N)\) storage. It separates the dyadic levels at resolution \(B_*=L^4\), where \(L\asymp N^{1/6}\). Take \(L\ge2\), or use a direct query for bounded \(N\).

## Coarse levels, \(R<B\le B_*\)

Each of the \(R=L^3\) roots has a separate clock. A tick is a request to this coarse service for a coin in any of its \(B_*\)-cells. At initialization and after every \(L\) ticks, refresh every edge of the root's coarse tree. For a coarse edge with output word \(y\), keep \(M_*\) initially zero. At refresh set
\[
 M_*' = \max\{M_*, A(y)+L(1+e)\},\qquad
 h'=\exp(-c\delta_B M_*').
\]
A live edge remains live with probability \(h'/h\), revealing its two parameters on failure. Store the new \(M_*',h'\) on **all** edges, including previously revealed ones. Between refreshes keep \(h\) fixed. A live edge passes the parent bit through unchanged. A revealed edge emits a bit \(a\) with weights \(Q(ya)-hP(ya)\), without calling its parent.

For up to \(L\) additional bits the new bound covers every continuation, since \(A\) grows by at most \(1+e\) per bit. Given the public history of an edge's outputs and refresh commands, its live probability is \(hP(y)/Q(y)\). A refresh multiplies this by \(h'/h\). On a call, the fixed-\(h\) residual weights sum to \(Q(y)-hP(y)\), giving exactly the same induction as in the original edge proof. The clock can be controlled by an adaptive client, provided it cannot read the edge's private state and there are at most \(L\) calls per interval. Replacing parent servers by fresh tapes one depth at a time remains valid. Equivalently the refresh command is a client operation with no observable answer. Lower edges and their clocks belong to the client when idealizing an upper depth. Parent calls depend only on lower states, external randomness and previously returned parent bits.

The sum of refresh hazards until revelation is bounded as in the stopped-input proof, with the maximum increased by at most \(L(1+e)\). Across all coarse levels the extra expected query cost is
\[
 O\left(L(1+e)\sum_{B\le B_*}B\delta_B\right)=O(L\sqrt{B_*})=O(\sqrt N).
\]

At each refresh compute for every coarse leaf its deepest revealed ancestor, including itself, or use the known root if there is none. This is a top-down pass on \(O(L)\) nodes. Each tick draws just one bit at that indicated source, using its current counts if revealed. Every edge from the source down to the requested leaf emits that same bit. Maintain the source's revealed counts immediately. For live counts, add the pair \((1,a)\) at the leaf and subtract it at the source. Bottom-up subtree sums at the next refresh give exactly the increments on live edges strictly below the source. Reset the difference array. Each tick therefore needs constant work outside refreshes. The total refresh work is \(O(RL+T)\).

## Fine levels, \(B_*<B\le F\)

Each \(B_*\)-cell starts a fresh fine tree every \(W=L^2\) requests to that cell, beginning with its first. The tree has \(W\) finest leaves and fewer than \(2W\) edges. It uses the original running maximum and per-bit rule. A new tree discards all previous fine states in this cell and uses the same coarse service. Conditional on the observable past this is a new client of a fresh-coin service.

At a fixed fine level index possible edges by cell, window number and address. For edge \(i\) let \(E_i\) denote that its window starts and \(D_i\) its calls, zero otherwise. The stopped-input proof conditional on starting the window gives
\[
 \Pr(\text{reveal }i)\le c\delta_B
 \left(\sqrt{\Pr(E_i)\,E D_i}+2e\,E D_i\right).
\]
The expected number of windows is at most \(B_*+ET/W=O(B_*)\). Thus \(\sum_i\Pr(E_i)=O(B)\), and \(\sum_i ED_i\le ET\). Cauchy–Schwarz gives the original per-level query bound, even for an unbounded stopping time.

### Sparse checks

At each request independently generate a Poisson count of mean
\[
 \Lambda=\sum_{B>B_*} a_B,\qquad
 a_B=c\delta_B(1+e),\qquad \Lambda=O(1/W).
\]
For each event select a depth with weights \(a_B\). This uses a truncated geometric law or a precomputed table. Mark the depths hit at least once. The indicators are independent and have probabilities \(1-e^{-a_B}\) by Poisson splitting. For a live edge, the switch probability after seeing the incoming bit \(b\) is \(1-h(yb)/h(y)\le 1-e^{-a_B}\). Only at a marked depth test for a switch, dividing this probability by \(1-e^{-a_B}\). For zero rates skip the test. This recovers exactly the original joint transition because the path and its previously revealed starting edge are fixed before generating marks, and each shallower decision uses independent marks.

### Direct access and replay

Maintain for every fine leaf a pointer to its deepest revealed fine ancestor, defaulting to the coarse service. On a request, start there. A previously revealed source always uses the original residual formula with both candidate continuation maxima, updating its own statistics immediately. Process marked live edges below the source in increasing depth, passing the current bit through unmarked edges. Each new switch emits a residual bit, records that output, and initializes the revealed edge's statistics including the new bit. An already revealed edge is called exactly when it is the starting source. On any request with a mark the entire pointer table may be rebuilt after processing.

Record each request's leaf, starting source and initial emitted bit. Append each new switch on its route and the replacement bit, even when unchanged. A window needs at most \(W\) request records and fewer than \(2W\) switches because each edge switches at most once. On a marked live edge reconstruct its complete earlier output word by scanning these records in order. It was called precisely on paths from the recorded source to the recorded leaf containing that edge. For such a path use the last replacement bit at or above the edge, or the initial bit if there was none. Dyadic address containment is a constant-time floor and index check. Compute \(n,t,M\) during this scan. The incomplete current record is excluded. Only the bit currently arriving from shallower decisions is needed for the trial. This reconstruction uses \(O(W)\) operations per event.

Thus new windows use \(O(WB_*+ET)=O(N)\) expected setup work. Conditional on reaching any request, Poisson generation, sorting by a depth scan when nonempty, pointer rebuilding and all replays together use \(O(1+W\Lambda)=O(1)\) expected work. Marked depths can be stored in a fixed Boolean array with duplicates coalesced as events are generated. Reuse each cell's storage at a reset. Total storage is \(O(B_*W)=O(N)\). All statements use ideal real arithmetic, with no finite-precision claim.
