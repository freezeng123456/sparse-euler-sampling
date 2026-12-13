# Sampling the Euler likelihood without traversing the grid

This is the version implemented by [sparse.cpp](sparse.cpp) and [sparse.py](sparse.py). It samples the discrete Euler law exactly with ideal draws and exact arithmetic. Take unit noise, drift magnitude bound L and Hölder bound H of order \(0<\alpha\le1\) in three dimensions. N is a dyadic step count. Set \(\Delta=1/N\). No shear frame is used. A general dimensional implementation replaces 3 by d and 5 by d+2 in the radial draws.

## Independent Gaussian coordinates

Divide the grid into k dyadic blocks of duration \(1/k\), starting at 16 blocks. At the beginning x of each block query \(c=b(x)\) once. Under the reference law take Brownian motion with constant drift c. For a node of duration \(2q\), let P denote the standardized noise increment. Conditionally on it, the two children's standardized increments are \(U=(P+G)/\sqrt2\), \(W=(P-G)/\sqrt2\) for a fresh independent standard normal G. Thus the block root and all these contrasts are independent under the reference.

Relative to it, expand the Euler log likelihood by splitting the left-frozen drift sum as in [the exact-grid proof](THEOREM.md). The root term vanishes. Every internal node contributes
\[
 S=\sqrt q\,[b(X_{\rm mid})-b(X_{\rm left})]\cdot W,
\]
and each leaf contributes \(-\Delta|b(X_{\rm left})-c|^2/2\). At depth j a node satisfies \(|S|\le D=a_j+v_j(|P|^2+|G|^2)\). Indeed a majorant as a function of \(s=|P|^2+|G|^2\) is
\[
 f_j(s)=H q^{(1+\alpha)/2}\alpha^{\alpha/2}
 \left(\frac{\sqrt s+L\sqrt q}{\sqrt{1+\alpha}}\right)^{1+\alpha}.
\]
Maximize \(x^\alpha y\) on \(x^2+y^2\le(\sqrt s+L\sqrt q)^2\), using \(x=|U|+L\sqrt q,y=|W|\). This function of s is concave by differentiation. Take the tangent at 6, giving \(v_j=f_j'(6)\), \(a_j=f_j(6)-6v_j\ge0\).

Tilt the reference by \(\exp(\sum D)/Z\) over internal nodes. At the leaf depth J set \(B_J=0\). Set \(B_j=2v_j+B_{j+1}\). Conservation \(|U|^2+|W|^2=|P|^2+|G|^2\) makes the contrasts independent with scalar variance \(s_j^2=1/(1-B_j)\), and the root has variance \(s_0^2\). The log normalizer is
\[
 -\tfrac32\log(1-B_0)+
 \sum_{j<J}2^j(a_j-\tfrac32\log(1-B_j)).
\]
Double the block count until \(B_0<0.9\) and \(\log Z\le1\). With no internal nodes Z is one.

## Revealing a random subtree

Given all Gaussian coordinates, label every node independently. At internal nodes set \(t=2D\), \(g=D-S\). At leaves set \(t=2L^2\Delta\), \(g=\Delta|b(X_{\rm left})-c|^2/2\). In either case \(0\le g\le t\). Trigger a local test with probability \(1-e^{-t}\). Without a trigger accept the node. On a trigger evaluate its drift values and pass with probability
\[
 \frac{e^{-g}-e^{-t}}{1-e^{-t}} .
\]
Thus the conditional probability of passing the node is \(e^{-g}\). The product removes the tilt and restores the likelihood. The full block succeeds with probability \(1/Z\), and attempts restart at x after a failure. Labels involve only Gaussian coordinates and known bounds.

Conditionally on P, the probability of **no trigger anywhere in this subtree** is \(e^{-A_j-B_j|P|^2}\), where \(A_J=2L^2\Delta\) and
\[
 A_j=2a_j+2A_{j+1}+\tfrac32\log(1+2B_js_j^2).
\]
Indeed, given P and G all three empty events multiply to \(e^{-c_0-B_j|G|^2}\), with \(c_0=2a_j+2A_{j+1}+B_j|P|^2\). Integrate the tilted Gaussian G. This proves the recurrence and gives the following sampler.

1. Draw the tilted block increment. Decide if its subtree is empty with the displayed probability.
2. In a nonempty subtree draw G from its tilted normal reweighted by \(1-e^{-c_0-B_j|G|^2}\). Split this factor into \(1-e^{-c_0}\) and \(e^{-c_0}(1-e^{-B_j|G|^2})\), with integrated weights from the same recurrence. The first part uses an ordinary tilted Gaussian. The second uses an independent uniform direction and radius \(s_j\chi_5\), accepting the squared-radius-biased proposal with probability \((1-e^{-u})/u\) at \(u=B_j|G|^2\). The direction of the first three standard normals of the five is independent of the full radius.
3. Draw the three flags for the local trigger and nonempty child subtrees using their independent probabilities given P and G, conditioned on at least one true. Until the first true flag, divide each probability by the chance of any true among the remaining flags. Then use ordinary independent probabilities. Recurse only into nonempty children. At a nonempty leaf its one flag is certain.
4. For 16 requested dates, block endpoints suffice. If all dates are required, fill every unrevealed contrast after block acceptance. Conditional on an empty subtree these contrasts are centered, mutually independent and have variances \(1/(1+B_j)\), by multiplying the Gaussian density by the empty probability before integration. Tests in other branches and at ancestors cannot inspect these contrasts.

## Expected cost

Write \(W=\sum_{j<J}2^j f_j(6)\). Then \(B_0+\sum_{j<J}2^jB_j=4\sum_{j<J}2^j v_j\), giving \(B_0\le W/3\) and \(W\le\log Z\le W/(1-B_0)\) when the tilt exists. Hence \(W\le3/4\) suffices. Over the unit time horizon the sum of these weights, including all potential internal levels, is \(O(N^{(1-\alpha)/2})\) for \(\alpha<1\) and \(O(\log(2N))\) for \(\alpha=1\). This bounds k by dyadic doubling up to fixed factors.

For \(J>0\) the root and first contrast both contribute the largest variance, so \(s_0^2\le e^{1/3}\). The expected sum of internal D terms under the tilt is bounded by \(e^{1/3}\log Z\). The expected local trigger count is therefore at most \(2e^{1/3}+2L^2/k\) per attempt. Each actual trigger costs at most two vector evaluations. Ancestors traversed only to reach a trigger cost no additional calls. Thus total expected vector calls are \(O(k+1)\) up to class-dependent constants. Each trigger has at most \(1+J\) ancestors including itself, and radial rejection has bounded expected work since \(B_js_j^2\) stays bounded. Including threshold preparation the sparse sampler uses \(O((k+1)\log(2N))\) expected elementary work. Filling the entire path incurs another \(O(N)\).

These are upper bounds for implementing a particular Euler scheme. Sparse-output minimax lower bounds do not follow from the full-grid lower proof. The code's floating-point operations and pseudorandom draws do not establish a total-variation guarantee against an exact continuous density.
