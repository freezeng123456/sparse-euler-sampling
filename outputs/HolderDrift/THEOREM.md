# Exact and tolerance-dependent complexity of a drift oracle

Consider \(dX=dW+b(X)\,dt\) on \(\mathbb R^d\), with \(X_0=0\) and unit time horizon. The data are fixed bounds \(M,H>0\), \(0<\alpha\le1\) with
\[
 |b|\le M,\qquad |b(x)-b(y)|\le H|x-y|^\alpha.
\]
The vector model gives adaptive access to one entire vector \(b(x)\) per query. The scalar model restricts \(b=\nabla\phi\) and gives only \(\phi(x)\). No derivative, potential in the vector model, or coordinate transformation is supplied. Count all calls including initialization and retries. Computation and ideal independent randomness are free. The target is the **joint law** of \(X_{i/N}\), \(1\le i\le N\). The infimum is over samplers with uniform total variation error at most \(\varepsilon\). Their cost is worst-case expected calls.

## Main result

In fixed dimension \(d\ge3\), for \(0<\alpha<1\), both oracle models have cost
\[
 \boxed{\quad \Theta\!\left(\min\{N^{(1-\alpha)/2},\ \varepsilon^{-(1-\alpha)/\alpha}\}\right) .\quad}
\]
This holds uniformly in N and sufficiently small \(\varepsilon\ge0\), interpreting the second argument as infinity for exact sampling. Constants depend on dimension and the class bounds. The upper bounds also work in dimensions one and two. In the Lipschitz case \(\alpha=1\), the **exact** query count is \(\Theta(1)\) for scalar potentials, but \(\Theta(\log(2N))\) for general vector fields in dimensions at least three. The scalar constant bound carries over to a certified gradient if the potential itself is supplied. These results make no wall-time or bit-complexity claim.

The two-parameter lower bound for \(\alpha<1\) is the [weak signed perturbation test](tv.md#lower-bound-by-weak-signed-perturbations), independently [audited](tv-review.md). In that construction a vector reply still reads at most one hidden coefficient. The test is bounded and loses only twice the allowed joint TV error. The [annulus argument](lower.md) separately proves the exact case at the zero field. For Lipschitz vector fields the [localized likelihood argument](critical.md) and [audit](critical-review.md) use [three-dimensional Brownian cut times](../BrownianRange/cut-times.md). It allows local derivatives of the drift, and concerns exactness. Two constant drifts with distinct endpoint laws give the constant lower bound for the gradient class.

## Exact step with a small probability of any query

Put \(\delta=(1+\alpha)/2\), \(t=1/N\), \(z=(y-x)/\sqrt t\), \(\rho=t^\delta(1+|z|^2)\). For sufficiently large known \(C\), the [one-step construction](leaf.md) produces an independent acceptance bit with probability
\[
 \frac{p_t(x,y)}{g_t(y-x)}
 \exp\{-b(x)\cdot(y-x)-C\rho\},
\]
at expected cost \(O(\rho)\) for **every** x and y. Here \(p_t\) denotes the diffusion transition density and \(g_t\) the centered Brownian density. The starting vector need only be queried on a rare branch. The formula comes from freezing the drift and retaining one Hölder difference in every nonconstant term of the Duhamel expansion. The far tail uses a positive margin and an untruncated Bernoulli factory.

For scalar input, the [independent derivation](leaf-review.md) replaces \(b(x)\cdot(y-x)\) in this formula by \(\phi(y)-\phi(x)\) at the same order of cost. It uses bounded unbiased random differences with independent copies for every multiplication. Reusing one noisy estimate in its own square would add its variance. The scalar construction assumes arbitrarily close point evaluations on exact reals.

## Putting the steps together

Let a block contain m consecutive fine steps, initially with m a power of two. Under a Brownian proposal write \(G_v\) for the increment on a dyadic time interval v divided by the square root of its duration. Let \(\ell_v\) denote its left time, \(v_0,v_1\) its children and \(q_v\) half its duration. Regard the path locations \(W\) as absolute positions from the given starting point. The leading vector score has an exact telescoping sum
\[
 \sum_{\text{leaves }u} b(W_{\ell_u})\cdot\Delta W_u
 = S_*+\sum_{v\text{ internal}} S_v,\quad
 S_* = \sqrt{mt}\,b(W_{\rm start})\cdot G_{\rm root},
\]
\[
 S_v=\sqrt{q_v}\,[b(W_{\rm mid(v)})-b(W_{\ell_v})]\cdot G_{v_1}.
\]
Indeed each split replaces one left-frozen sum by two. With \(w_*=M\sqrt{mt}\), \(w_v=H q_v^\delta\), take respective absolute envelopes
\[
 D_* = w_*(1+|G_{\rm root}|^2)/2,\quad
 D_v = w_v(1+|G_{v_0}|^2+|G_{v_1}|^2)/2 .
\]
The second uses \(a^{2\alpha}\le1+a^2\). For the scalar model all internal terms disappear. Use \(S_*=\phi(W_{\rm end})-\phi(W_{\rm start})\) with the same envelope. Let
\[
 D=\sum D_i + C t^\delta\sum_{\text{leaves }u}(1+|G_u|^2),
\]
where i runs over the retained root and internal scores. The reference law is Brownian tilted by \(e^D/Z\), with \(Z=E e^D\).

For explicit sampling define
\[
 B=w_*+\sum_v w_v+Cmt^\delta .
\]
For the scalar model omit the sum. In independent standard Gaussian coordinates formed from all fine increments, D has a constant at most B and a nonnegative quadratic form whose trace is at most \(dB\). Its operator norm is at most B, since standardized increments on each partition are orthogonal projections. Equivalently diagonalize by the root increment and the successive normalized differences of child increments. Each level energy is the sum of squared root and earlier contrast coordinates. If \(B\le1/8\), the tilted law is a centered Gaussian whose independent diagonal coordinates have variances \((1-2\lambda)^{-1}\le4/3\) at eigenvalue \(\lambda\). Also \(\log Z\le B+4dB/3\). This follows by the Gaussian integral and \(-\log(1-2\lambda)\le 8\lambda/3\).

For each retained score i test \(e^{S_i-D_i}\). Skip its oracle calls with probability \(e^{-2D_i}\), accepting on that branch. Otherwise accept with probability
\[
 \frac{e^{S_i-D_i}-e^{-2D_i}}{1-e^{-2D_i}}.
\]
A zero envelope always passes. At each leaf independently pass the lazy step bit described above. The product on the tilted path cancels D and the leading score, leaving exactly \(Z^{-1}\prod p_t\) as the accepted density. Hence acceptance is \(1/Z\), uniformly in the initial state. Even charging every reached test as if there were no early stopping, expected calls per attempt are \(O_d(B)\) with class-dependent constants, since the tilted second moments are uniformly bounded. Block renewal preserves that bound.

For \(\delta<1\) the internal weight is at most \(C_\delta H m t^\delta\), by summing a geometric sequence from the leaves. For \(\delta=1\) it is \(O(Hmt\log(2m))\). Take blocks of the largest dyadic size satisfying the sufficient smallness bound, and decompose the shorter final remainder by its binary expansion. More explicitly, sizes up to \(cN^\delta\) work when \(\delta<1\), as do sizes up to \(cN/\log(2N)\) for a general Lipschitz drift and \(cN\) for a gradient with potential. Here c is sufficiently small and fixed. Remainders require no extra logarithmic factor because the sum of square roots of their lengths is bounded by a constant times the square root of the largest block length. Sum the B bounds to obtain the claimed exact costs. For finitely many smaller N, split each step by a fixed sufficiently large integer and discard the auxiliary observations. This also shows exact simulation uses linear expected real-arithmetic work if all dates are output, since Gaussian contrasts are generated on a binary tree, and the order and factory work is included in the one-step analysis.

## Accuracy-dependent branch

For a scalar potential, use the [exactly sampled mollification](tv.md) with spatial width proportional to \(\varepsilon^{1/\alpha}\). The likelihood calculation controls the entire continuous path in TV. For a general vector field use [continuous Euler with a tilted Gaussian tree](vector.md) at M dyadic time steps. With L the drift bound, so that M here denotes the mesh count, the Euler path law is within
\[
 \frac{H(d+L^2)^{\alpha/2}}{2\sqrt{1+\alpha}}M^{-\alpha/2}
\]
in TV of the SDE path law. Integrate the sharper increment moment bound \(E|X_{i/M+s}-X_{i/M}|^{2\alpha}\le(d+L^2)^\alpha s^\alpha\) in the relative entropy calculation to obtain the factor \(1/\sqrt{1+\alpha}\). Thus the calls are \(O(\varepsilon^{-(1-\alpha)/\alpha})\). Choose the cheaper branch by N and tolerance. [TREE.md](TREE.md) gives the implementation that can skip empty Gaussian subtrees. No exact continuous-time leaf factory is used in those benchmarks.

## Scope and prior work

The problem concerns the number of point evaluations needed to sample an entire observed path. It is related to derivative avoidance in [Cai, Fang and Zhou's parabolic PDE work](https://arxiv.org/abs/2506.20308). Relevant exact simulation approaches include [Beskos and Roberts](https://doi.org/10.1214/105051605000000485), [Blanchet, Jin and Liu](https://arxiv.org/abs/2610.11330) on multivariate diffusions and bridges, and [Chen, Chewi, Rakhlin and Zhang](https://arxiv.org/abs/2608.05022) on path-space rejection and log-concave sampling. These references motivate the comparison. They do not certify the rates derived here or their novelty. This is a research draft with independent internal checks.
