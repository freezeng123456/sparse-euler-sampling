# Independent check of the logarithmic query lower bound

**Verdict.** Taking the quantitative three-dimensional cut-time and localization lemma in [cut-times.md](../BrownianRange/cut-times.md) as given, I find the proof in [critical.md](critical.md) valid. It proves \(\mathbb E_0 C_N\ge c\log N-C\) for exact joint sampling in the stated point-oracle model. I checked the following potential failure points.

## Conditioning and localization of the likelihood

The Brownian integral on a step can be realized as a measurable functional of that step's path. In fact all dyadic left sums on the step suffice. With mesh \(\ell=\delta 2^{-m}\), the Itô isometry bounds their mean-square error by \(3H^2\delta\ell/2\). This is summable in \(m\), hence almost sure convergence holds simultaneously over the countable test family and the finitely many steps. Disintegrate with respect to the actual grid law, including its fixed initial point. This identifies a pathwise limit under almost every conditional bridge law. The bridge Brownian part has the same limit in probability as its own Itô sums by bounded convergence and the isometry. The finite variation error is at most the modulus of continuity of \(f(V)\) at mesh \(\ell\) times \(A\), almost surely tending to zero. Thus the conditioned integral is the bridge semimartingale integral. Conditional independence factors the path likelihood. No stochastic integral with a grid-selected integrand is used.

The hit flag \(I_Q\) can depend on the future. Only the bracket and the absolute finite variation remainder are bounded using it. The martingale integrand is \(f(V_s)-f(x)\), predictable and bounded by \(2M\). Consequently \(\mathbb E_{x,y}e^{2T-2\langle T\rangle}=1\). Splitting \(e^{T+F}=e^{T-\langle T\rangle}e^{F+\langle T\rangle}\) gives exactly the stated Cauchy–Schwarz estimate, including the factor of two. On a miss both bounds vanish, including the frozen term because \(V_0=x\). The hit count includes any cubes entered between grid dates.

For a direct integrability check, write \(R'=R/\sqrt\delta,\ A'=A/\sqrt\delta\) and \(Z=(R')^2+(A')^2\). After averaging over endpoints, Jensen gives \(\mathbb E e^{a (A')^2}\le(1-8a)^{-3/2}\) for \(0<a<1/8\). Gaussian maximal tails for \(R'\) and Cauchy–Schwarz yield \(\mathbb E e^{bZ}<\infty\) for some \(b>0\). The exponent in the error is at most \((2H^2+H)\delta Z\) for \(\delta\le1\). The sum over cubes per step is therefore bounded in expectation by a constant times
\[
 \delta\,\mathbb E[(1+\sqrt Z)^3 Z e^{bZ/2}]
\]
for sufficiently small \(\delta\). This is \(O(\delta)\) uniformly for \(h\ge\sqrt\delta\). In particular the total error is bounded independently of the number of scales.

## Countable likelihoods and adaptive witnesses

For each fixed cube the transcript on a miss agrees for every test input, including all local derivatives since each support is compact inside the open cube. The common output submeasure is dominated by every test law, giving simultaneous density domination on one full grid-measure set by countability over cubes and tests. The resulting bound uses \(\inf_f L_f\le\min(1,e^{D_Q-W_Q})\). There is no continuity assumption on likelihoods in the sup norm.

For each observed grid the negative left score *is* continuous in sup norm, with Lipschitz constant \(\sum_i|\Delta Y_{i,1}|<\infty\). The extension, mollification and dense-family approximation apply only to this score, after simultaneous likelihood domination. The test functions witnessing the supremum need no measurable selection. The event of finite-grid feasibility has a closed graph and compact witness box, so the success counts are measurable.

## Signed passage, spatial support and truncation

The sign in summation by parts is correct since \(g_0=g_n=0\). The plateau of \(g\) between the two restricted intervals causes no localization problem. Every nonzero value occurs in the common interval \(I\), whose entire trace is separated from the exterior extensions. For a fully explicit symmetry argument, define \(A_k\) by taking the countable union of the discrete feasibility events in the last paragraph of the passage proof, with coordinate \(k\) replacing coordinate one. The localized construction lies in \(\bigcup_{k=1}^3 A_k\). These measurable events have equal probability by coordinate permutation, so \(P(A_1)>0\). This avoids any requirement that a selected Frostman measure transform equivariantly.

The past increments reversed from a deterministic block start have the requisite unconditional Brownian law. The start location can depend on them. The union bound with the wrapped-density face test handles this dependence. The confinement conclusion for a successful block concerns its observed grid points only, which suffices. For clarity one could specify \(Q=h(k+(0,1)^3)\) and say “all observed points of the successful block” in the confinement sentence. Then zero lies on cube faces and remains outside every mollified support.

For a pair of grid points at separation \(z\), each single-scale block uses both extensions when needed. At most two blocks contribute and the dyadic sums of \(r\) below \(z\) and \(z^{1+\gamma}r^{-\gamma}\) above \(z\) are both \(O(z)\). Support in the inset cube gives the same bound against the prescribed exterior. This supplies one scaling constant for all cubes and levels. A block contributes \(R_r^2\) times the normalized score, because its endpoint values vanish. Overlaps across levels add by linearity.

Finally, a same-level start difference \(j\) blocks apart has covariance \(jR_r^2 I_3\). Splitting the pair sum at \(j=h^2/r^2\) gives \(O(h^2 r^{-4})\) per level for the summed count second moment. Cauchy–Schwarz over levels and \(h^2=1/J\) yield \(O(J)\) for the summed second moment of \(S_Q\), so fixed truncation retains order \(J\). In higher dimensions each query projects to one three-dimensional point and the test supports become cylinders, which the original bounded Lipschitz class permits. The conclusion concerns exact sampling only.
