# General Hölder drift from point values of the vector field

Consider \(dX_t=dW_t+b(X_t)\,dt\) from zero to time one, with \(\|b\|_\infty\le L\), \([b]_\alpha\le H\), \(0<\alpha<1\). One query returns the entire vector \(b(x)\), with no other input-dependent information. At arbitrary ordered observation times the following sampler has joint TV error at most \(\varepsilon\), worst-case expected calls \(O(1+\varepsilon^{-(1-\alpha)/\alpha})\) and expected arithmetic work \(O(N+1+\varepsilon^{-2/\alpha})\) in fixed dimension. The work bound uses unit-cost real arithmetic, elementary functions and standard Gaussian, uniform and Poisson draws of bounded expected total count per trial. All setup and failed proposals are included. This uses a different oracle from scalar potential values.

For \(d\ge3\) the [signed-cell lower bound](tv.md) applies verbatim to the subclass of gradients, since one vector reply still reveals at most one sign. Thus the query rate is sharp in the supremum over grids and already sharp for \(N\gtrsim\varepsilon^{-2/\alpha}\). This argument does not give an exact finite-grid sampler for the original SDE.

## Approximation and blocking

Use continuous Euler with dyadic mesh \(\delta=1/M\), freezing \(b\) at the left end of each step. Its path law \(P_E\) satisfies
\[
 D(P_E\Vert P_b)=\tfrac12 E_E\int_0^1
 |b(X_{\lfloor Mt\rfloor/M})-b(X_t)|^2\,dt
 \le \tfrac12 H^2 (d+L^2)^\alpha M^{-\alpha}.
\]
Indeed the Euler increment over \(s\le\delta\) has second moment at most \(ds+L^2s^2\). The identity follows by Girsanov with bounded adapted drifts. Pinsker gives the desired joint TV by taking the smallest dyadic \(M\ge \max(1,(H(d+L^2)^{\alpha/2}/(2\varepsilon))^{2/\alpha})\), increasing it to a fixed minimum if needed below.

Put \(\beta=(1-\alpha)/2\). Choose the least dyadic \(k\ge C M^\beta\), for a sufficiently large fixed \(C\). For sufficiently large \(M\), \(k\le M\). Use \(k\) blocks of duration \(h=1/k\), each with \(m=M/k=2^J\) steps. Given a starting point \(x\), let \(W\) denote ordinary Brownian motion from \(x\) on this block. For an interval \(v\) in its dyadic tree let \(G_v\) be its increment divided by the square root of its length. Write \(v_0,v_1\) for the two children and \(q_v=|v|/2\).

## Telescoping Euler likelihood

Relative to this Brownian reference, the Euler likelihood is
\[
 \exp\left(\sum_{i} S_i-\frac{\delta}{2}\sum_{a\ \mathrm{leaf}} |b(W_{\ell_a})|^2\right),
\]
where \(\ell_a\) is the left endpoint and \(i\) ranges over a special root term and all internal nodes. The terms are
\[
 S_*=\sqrt h\, b(x)\cdot G_{\rm root},\qquad
 S_v=\sqrt{q_v}\,[b(W_{\mathrm{mid}(v)})-b(W_{\ell_v})]\cdot G_{v_1}.
\]
Splitting a frozen left-point sum on a node into two frozen child sums adds exactly \(S_v\). Iteration proves the identity for every realized path. It requires no potential, derivative, or symmetry.

Use weights \(w_*=L\sqrt h\), \(w_v=Hq_v^{(1+\alpha)/2}\), and put
\[
 D_*=\tfrac12 w_*(1+|G_{\rm root}|^2),\qquad
 D_v=\tfrac12 w_v(1+|G_{v_0}|^2+|G_{v_1}|^2),\qquad D=\sum_i D_i.
\]
Then \(|S_i|\le D_i\) by \(2u^\alpha v\le1+u^2+v^2\) for \(u,v\ge0\). The weight sum is
\[
 A=w_*+\sum_{j=0}^{J-1}2^j H(h2^{-j-1})^{1-\beta}
 \le L\sqrt h+C_\alpha H h M^\beta\le1/4
\]
by the choice of \(C\).

## Gaussian proposal with linear work

Use \(P^*(dW)=e^D P_W(dW)/Z\) on the Euler grid. Its independent coordinates are explicit. For each internal node set \(U_v=(G_{v_0}-G_{v_1})/\sqrt2\); the root increment and all \(U_v\) are independent standard normals under the reference by orthogonality. At each depth \(j\),
\[
 \sum_{\mathrm{depth}(v)=j}(|G_{v_0}|^2+|G_{v_1}|^2)
 = |G_{\rm root}|^2+\sum_{\mathrm{depth}(v)\le j}|U_v|^2.
\]
Consequently \(D=A/2+\frac12\sum_a c_a|U_a|^2\) where the root coordinate \(U_*=G_{\rm root}\) has coefficient \(w_*+\sum_j w_j\) and each contrast at depth \(l\) has coefficient \(\sum_{j\ge l}w_j\). Here \(w_j\) denotes the common weight **per node** at depth \(j\). Each \(0\le c_a\le A\), and \(\sum_a c_a=w_*+2\sum_v w_v\le2A\). Thus
\[
 Z=e^{A/2}\prod_a(1-c_a)^{-d/2}\le\exp(A/2+dA/(1-A)).
\]
Draw independent \(N(0,(1-c_a)^{-1}I_d)\) vectors and invert the tree transform. Both the transform and the cumulative sum of leaf increments cost \(O_d(m)\). Computing the coefficients uses suffix sums by level. No oracle is involved.

## Rejection test

For each \(i\), independently draw a Poisson count of mean \(2D_i\). For every mark pass with probability \((1+S_i/D_i)/2\), requiring at most two vector calls. Skip zero rates. Separately draw a count of mean \(h L^2/2\), take independent uniform leaves for its marks, and pass each with probability \(1-|b(W_{\ell_a})|^2/L^2\). Restart only the current block on any failure. Conditional on the path the combined pass probability is exactly
\[
 \exp\left(\sum_i S_i-D-\tfrac\delta2\sum_{a\ \mathrm{leaf}}|b(W_{\ell_a})|^2\right).
\]
The accepted sublaw is the Euler law divided by \(Z\), since the Euler density integrates to one by successive Gaussian shifts. Thus the pass probability \(1/Z\) is bounded below uniformly. Also \(E_*D=A/2+(d/2)\sum_a c_a/(1-c_a)=O_d(1)\). Even charging every mark gives at most \(4E_*D+hL^2/2=O_d(1)\) expected queries per trial. The independent retrials have \(O_d(1)\) expected cost in queries and \(O_d(m)\) in arithmetic per block. Poisson counts can alternatively be generated by exponential arrivals at cost proportional to one plus the realized count per node.

Concatenate accepted blocks and sample off-mesh dates by independent conditional Brownian bridges within each leaf, retaining correlations between dates in the same leaf. A constant drift cancels on conditioning on the two endpoints, so this is exactly continuous Euler. Total work is \(O_d(M+N)\) and expected queries \(O_d(k)\), with constants also depending on the fixed class bounds and \(\alpha\).
