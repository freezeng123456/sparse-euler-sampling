# Sharp cost of a joint TV tolerance

Fix \(0<\alpha<1\), \(L,H>0\). Start at zero and observe \(dX=dB+\nabla\phi(X)\,dt\) at the \(N\) dates \(j/N\) to time one. Take smooth potentials with \(\|\nabla\phi\|_\infty\le L,\ [\nabla\phi]_\alpha\le H\) in Euclidean norms. Each call returns one exact value of \(\phi\) at an arbitrary point. Count every call, including setup and rejected proposals, in worst-case expectation. Independent randomness and computation are free. Let \(Q(N,\varepsilon)\) be the infimum cost with joint TV error at most \(\varepsilon\) on every input, with TV measured as the supremum over events.

For \(d\ge3\) and sufficiently small \(\varepsilon>0\),
\[
 c\min\{N^{(1-\alpha)/2},\varepsilon^{-(1-\alpha)/\alpha}\}
 \le Q(N,\varepsilon)\le C\varepsilon^{-(1-\alpha)/\alpha}.
\]
The lower bound includes exact sampling at \(\varepsilon=0\) by taking the first term. Thus \(\sup_N Q(N,\varepsilon)\asymp \varepsilon^{-(1-\alpha)/\alpha}\), already attained in order once \(N\gtrsim\varepsilon^{-2/\alpha}\). Any separate exact upper bound of order \(N^{(1-\alpha)/2}\) gives the matching minimum for all \(N\). Constants may depend on \(d,L,H,\alpha\). The upper bound works in every fixed dimension, even with irregular output times. The lower bound for large \(N\) uses smooth compactly supported potentials.

## Upper bound by an exactly sampled mollification

Let \(K\) be a nonnegative even probability density, twice continuously differentiable and supported on the unit ball, for instance the normalization of \((1-|z|^2)_+^3\). Put \(\phi_r(x)=\int K(z)\phi(x+rz)\,dz\). The two drifts differ uniformly by at most \(Hr^\alpha\). Girsanov gives path relative entropy at most \(H^2r^{2\alpha}/2\), hence TV at most \(Hr^\alpha/2\) by Pinsker, also for all observations together. Take \(r=\min\{1,(2\varepsilon/H)^{1/\alpha}\}\).

Write \(v\) for unit ball volume and take \(Z\) uniform in the ball. Integration by parts gives unbiased gradient and Laplacian estimators
\[
 G(x)=-v\nabla K(Z)\frac{\phi(x+rZ)-\phi(x)}r,\qquad
 D(x)=v\Delta K(Z)\frac{\phi(x+rZ)+\phi(x-rZ)-2\phi(x)}{2r^2}.
\]
They satisfy \(|G|\le C_1L,\ |D|\le C_2Hr^{\alpha-1}\), with \(C_1=v\|\nabla K\|_\infty,\ C_2=v\|\Delta K\|_\infty/(1+\alpha)\), by first-order Taylor remainder. Thus
\[
 \widehat U=(D+G_1\cdot G_2)/2,\quad
 U=(\Delta\phi_r+|\nabla\phi_r|^2)/2,\quad
 |\widehat U|\le A=(C_2Hr^{\alpha-1}+C_1^2L^2)/2
\]
gives a bounded unbiased estimate using at most seven values, with independent gradient estimates.

Divide time into \(k=\lceil1+L^2+A\rceil\) equal intervals of length \(h=1/k\). Starting at \(x\), propose increment \(u\sim N(0,2hI)\) and a standard Brownian bridge from \(x\) to \(y=x+u\). Use the following independent tests conditional on the proposal, generating bridge values lazily.

1. Pass with probability \(\exp(L|u|-|u|^2/(4h)-hL^2)\le1\).
2. Generate a Poisson count of mean \(2L|u|\). At each mark draw a fresh \(Z'\) **from \(K\)** and pass with probability \((1+[\phi(y+rZ')-\phi(x+rZ')]/(L|u|))/2\). Require every mark to pass. Zero rate requires no test.
3. Generate independent Poisson points of rate \(2A\) on this interval. At each point evaluate the bridge and pass with probability \((1-\widehat U/A)/2\) using fresh estimators at that position. Require every mark to pass.

After failure restart only this interval. Conditional on the bridge the last two pass probabilities are \(\exp(\phi_r(y)-\phi_r(x)-L|u|)\) and \(\exp(-Ah-\int U)\). Since the ordinary Brownian endpoint density divided by the proposal density is \(2^{d/2}\exp(-|u|^2/(4h))\), the accepted sublaw is
\[
  2^{-d/2}e^{-(L^2+A)h}\exp\{\phi_r(y)-\phi_r(x)-\textstyle\int U\}
\]
times ordinary Wiener measure from \(x\). Itô and Girsanov identify the exponential as the normalized likelihood of the mollified diffusion. Acceptance is therefore at least \(2^{-d/2}e^{-1}\). Fill observation times after acceptance by standard conditional bridges between generated points. The tests have expected call count at most \(4L E|u|+14Ah=O_d(1)\) per attempt, so total expected calls are \(O(k)=O(1+\varepsilon^{-(1-\alpha)/\alpha})\). No gradient query, Hessian bound, or preprocessing table is needed. Writing \(N\) observations still costs at least linear time.

## Lower bound by weak signed perturbations

Fix \(0<r\le1/2\). Use the disjoint half-open cubes \(Q\) of side \(r\) with lower corners \(x_Q\in r\mathbb Z^d\) contained in \([0,1]^d\). Let \(\psi\in C_c^\infty((0,1)^d)\) be nonconstant, set
\[
 f_Q(x)=a r^{1+\alpha}\psi((x-x_Q)/r),\quad b_Q=\nabla f_Q,\quad
 \phi_s=\sum_Q s_Q f_Q
\]
with independent fair signs \(s_Q\). A fixed small \(a>0\) suffices by scaling and disjoint supports, using the individual Hölder bounds for both terms when two points belong to different cubes. Even revealing a full sign at each query can reveal at most one previously unseen sign.

Under a reference Brownian motion \(W\), independent of the signs, write
\[
 A_Q=\int_0^1 b_Q(W_t)\cdot dW_t,\qquad M_s=\sum_Q s_Q A_Q.
\]
The conditional path likelihood satisfies
\[
 \mathcal L_s=1+M_s+R_s,\qquad \sup_s E_W|R_s|\le C r^{2\alpha}.
\]
Indeed \(\mathcal L_{s,t}\) is the stochastic exponential for \(b_s=\sum s_Q b_Q\) with \(\|b_s\|_\infty\le C r^\alpha\). Its second moment is at most \(\exp(Cr^{2\alpha}t)\). Apply Itô isometry to \(R_s=\int_0^1(\mathcal L_{s,t}-1)b_s(W_t)\cdot dW_t\).

### Scores visible on finitely many dates

Itô isometry, the lower bound on the Gaussian density on \([0,1]^d\) at \(t\in[1/2,1]\), and the number of cubes yield
\[
 \sum_Q E A_Q^2\ge c r^{2\alpha}.
\]
The fourth-moment martingale inequality gives
\[
 \sum_Q E A_Q^4
 \le C r^{4\alpha}\int_0^1\int_0^1
     \Pr\{W_t,W_v\text{ in the same listed cube}\}\,dt\,dv
 \le C r^{4\alpha+2}.
\]
Here the integrand is bounded by \(\min(1,C r^d|t-v|^{-d/2})\) by independent increments. This last integration is the only use of \(d>2\).

Take \(m=\lceil K_0/r^2\rceil\le N\), with \(K_0\) a sufficiently large fixed constant. Use dates \(t_i=\lfloor iN/m\rfloor/N\) for \(0\le i\le m\), of mesh at most \(2/m\). Write \(\mathcal G\) for their observations, \(V\) for the listed cells containing their left endpoints, and
\[
 B_Q=1_{\{Q\in V\}} E[A_Q\mid\mathcal G].
\]
These are measurable functions of the output under the reference model. They have support on at most \(m\) labels. The discrete stochastic integrals \(T_Q=\sum_{i<m} b_Q(W_{t_i})\cdot(W_{t_{i+1}}-W_{t_i})\) have the same support restriction. Orthogonal projection, isometry and the global Lipschitz bound \(C r^{\alpha-1}\) for each \(b_Q\) give
\[
 \sum_Q E(A_Q-B_Q)^2\le\sum_Q E(A_Q-T_Q)^2
 \le C r^{2\alpha-2}/m\le C r^{2\alpha}/K_0.
\]
At any pair of positions at most two differences of the \(b_Q\)'s are nonzero. Therefore \(\sum E B_Q^2\ge c' r^{2\alpha}\), while conditional Jensen gives \(\sum E B_Q^4\le C r^{4\alpha+2}\). Interpolation on the product of Wiener probability and counting measure yields
\[
 \sum_Q E|B_Q|\ \ge\
 \frac{(\sum_Q E B_Q^2)^{3/2}}{(\sum_Q E B_Q^4)^{1/2}}
 \ \ge\ c'' r^{\alpha-1}.
\]
Choose measurable versions and set scores to zero at any undefined outputs. The test never has to be computed by the sampler.

### A bounded test with small per-query sensitivity

Let \(\lambda=1/(4\sqrt m)\), \(g(z)=\max(-1,\min(1,z))\) and
\[
 F(s,\text{output})=g\Big(\lambda\sum_Q s_Q\,\operatorname{sgn}(B_Q)\Big),
 \qquad \operatorname{sgn}(0)=0.
\]
The reference mean is zero by symmetry. For a nonzero \(B_Q\), average first over \(s_Q\). Multiplying by \(s_Q\operatorname{sgn}(B_Q)\) produces the conditional mean \([g(z+\lambda)-g(z-\lambda)]/2\), where \(z\) contains the other signs. It is nonnegative and equals \(\lambda\) on \(|z|\le1-\lambda\). Conditional on the dates' positions, \(E_s z^2\le1/16\), so this event has probability at least \(8/9\). For \(Q\notin V\), the test is independent of its sign under the reference. Consequently under the true joint experiment,
\[
 E_{\rm true} F\ge (8/9)\lambda\sum_Q E|B_Q|-C r^{2\alpha}
 \ge c_0 r^\alpha
\]
for sufficiently small \(r\). This uses \(E[F M_s]=E[F\sum_Q s_Q B_Q]\) under the reference, by conditioning on the observations and signs and then dropping terms with \(Q\notin V\) by symmetry.

For any algorithm, condition on its random tape and the transcript augmented with every touched sign. Its output is then fixed and untouched signs are independent fair coins. Removing all touched terms makes the conditional mean zero and changes the test by at most \(\lambda\) per touched sign. Hence \(E_{\rm alg}F\le\lambda E_{\rm alg}[\#\mathrm{calls}]\) under the prior. Joint TV for signs and output is at most \(\varepsilon\) by averaging the assumed guarantees, so
\[
 \lambda E_{\rm alg}[\#\mathrm{calls}]\ge c_0 r^\alpha-2\varepsilon.
\]
Choose \(r=\max\{\sqrt{2K_0/N},(4\varepsilon/c_0)^{1/\alpha}\}\). For large \(N\) and small \(\varepsilon\) this satisfies all restrictions and proves the claimed lower bound. For bounded remaining \(N\), the two linear potentials with gradients \(\pm L e_1\) have terminal laws at fixed positive TV distance. Coupling the same random tape forces a query with probability bounded below for sufficiently small tolerance, completing the bound after adjusting constants.
