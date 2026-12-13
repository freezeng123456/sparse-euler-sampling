# Critical lower bound at fixed joint TV error

For the [shear problem](proof.md) at \(s=1,d\ge3\), every fixed joint TV tolerance \(0\le\varepsilon<1\) requires worst-case expected query count
\[
           \boxed{\displaystyle
            \Omega_\varepsilon\!\left(
              \frac{\sqrt{N\log N}}{(\log\log N)^2}
                                    \right).}
\]
The exact rate is \(\Theta(\sqrt N\log N)\) by the [cut-time proof](cut-times.md). The argument here does not use cut times. It allows exact real replies and even all derivatives of the input at each queried point. It suffices to work with three driver coordinates, since extra coordinates can be discarded.

The obstruction to using independent signs directly is that a single exact real value may encode an entire chain of signs. We use Gaussian coefficients with a stopping rule. On a chain of nested cells a query only needs a bounded-dimensional polynomial projection of the coefficients. We check projections at dyadic intervals of levels, with thresholds increasing toward short intervals. Once an interval projection passes its own test, all hidden tests inside it are highly likely to pass, uniformly in the value revealed. This permits adaptive splitting of previously queried chains.

## A prior with bounded Hessian

Use roots of side \(h=N^{-2/5}\) on a cubical grid through zero. Fix a large integer \(b\) and \(0<\kappa<1/30\). Subdivide each cube into \(b^3\) children. Use \(J\) levels, the largest power of two such that \(b^J\le N^\kappa\). Thus \(J\asymp\log N\). Level \(l=0,\ldots,J-1\) consists of cells \(P\) with side \(r=h b^{-l}\). Each root contains at most \(m=C N^{3\kappa}\) nodes. Set \(L=\log(2J)\).

Take a fixed \(C^2\) bump \(\psi\) supported strictly inside the unit cube, affine with gradient \(e_1\) on a fixed interior box and polynomial of bounded degree on every child. For instance multiply the first coordinate by a product of univariate cutoffs equal to one on \([3/8,5/8]\), zero outside \([1/4,3/4]\), using polynomial transitions with first and second derivatives vanishing at both ends. Take \(b\) a sufficiently large multiple of eight. Write
\[
               f_P(y)=r^2\psi((y-y_P)/r),
\]
where \(y_P\) is the lower corner. Give every node an independent standard normal \(\theta_P\).

A chain specifies nodes on a descending path and one outgoing child at each node, including the last. For any contiguous segment \(C\), define \(\Pi_C\) as the orthogonal projection in its coefficient space onto the row space of the map
\[
             (x_P)_{P\in C}\longmapsto
             \sum_{P\in C} x_P f_P
                \quad\text{as a polynomial on the last specified child}.
\]
Its rank is bounded by an absolute constant \(D\). A subsegment's polynomial determines its contribution to the whole segment's polynomial by restriction. In particular every vector in the row space for a segment restricts to a vector in the row space for each subsegment. This avoids any conditioning assumption on polynomial coordinates.

Use aligned dyadic intervals of levels in \([0,J)\). For an interval of length \(n\) on a given path require
\[
           \|\Pi_C\theta_C\|\le
           H(n)=K\sqrt L(1+\log_2(J/n)).
\]
At length one additionally require \(|\theta_P|\le H(1)\) even if the projection vanishes. Equivalently replace every singleton projection by the identity, which preserves the restriction property. The constant \(K\) is sufficiently large. Activate the term of a node if every aligned test ending strictly before that node along its ancestry passed, and its own singleton test passes. Any failed test ending at a node suppresses all its descendants on that outgoing branch. Denote activation by \(d_P\in\{0,1\}\). Set
\[
              F_0=A\sum_P d_P\theta_P f_P,
              \qquad A=a/\sqrt{J L}
\]
for a sufficiently small fixed \(a>0\).

This gives deterministic uniform Hessian bounds. At any point active terms form a prefix, all of whose aligned subinterval tests have passed except possibly tests ending at its last node. Hold out the last node, bounded by \(H(1)\). Decompose the preceding prefix into aligned dyadic intervals, at most one per length. For any Hessian entry its weights on an interval lie in the row space and have norm at most \(C\sqrt n\), by evaluating that polynomial derivative. Consequently the unscaled Hessian is bounded by
\[
     C H(1)+ C\sum_{n=1,2,4,\ldots,J}\sqrt n H(n)
                    \lesssim \sqrt{J L}.
\]
Cell boundaries follow by continuity. Support inside each root gives gradient \(O(h)\), value \(O(h^2)\), and vanishing at zero. These estimates place every realization in the prescribed ball. The activation probability loss is at most \(J^{-20}\) for each fixed node by Gaussian tails and a union bound over the \(<2J\) aligned intervals along a fixed path, taking \(K\) large.

For smooth inputs convolve \(F_0\) with a fixed smooth probability kernel of radius \(N^{-10}\). Each bump vanishes on a neighborhood of its cell faces of width at least a fixed fraction of the finest mesh whenever the bump belongs to that cell. In particular root margins persist and the smooth inputs vanish at zero. The sup difference of inputs is \(O(N^{-10})\), so the norms of the conditional Gaussian shift differences are \(O(N^{-9})\) uniformly. Thus the joint TV change is \(o(1)\), by the Gaussian likelihood or Pinsker. A query to this smooth input and all derivatives is answered by knowing the unsmoothed polynomial on each terminal child meeting the kernel support, at most eight paths. The proof below analyzes the unsmoothed target with this stronger path oracle. Boundary choices for the piecewise polynomials can use fixed half-open cells.

## A score with limited projections

For an output let \(Z_i=-\sqrt N\Delta X_i\), \(v_i=\sqrt N\Delta Y_i\). Use only rows with both endpoints in the same terminal child of side \(h b^{-J}\). Write \(a_P\) for the vector of \(\sqrt N\Delta f_P(Y_i)\) on these rows, with zeros elsewhere. Conditional on the true driver and coefficients the restricted observations are independent unit normals with shifts \(A\sum d_P\theta_P a_P\).

On the finitely many occupied roots, orthogonalize the columns \(a_P\) against the full preceding span in increasing level order, using the greedy order within levels specified below. This order depends only on the driver. All unoccupied columns have zero residual. Write \(q_P\) for the residual and \(u_P=q_P/\|q_P\|\) when nonzero. The nonzero \(u_P\) are orthonormal across all roots by row disjointness. The raw test weights are \(s_P=\operatorname{sgn}(u_P\cdot Z)\), zero for zero residual. Under zero shift and given the driver these are independent fair signs on nonzero residuals.

Stop the test separately on each branch. Set \(w_P=s_P\) unless a preceding contiguous interval on its path has \(\|\Pi_C s_C\|>B=K'\sqrt L\), in which case set \(w_P=0\). Under zero shift each fixed node survives with probability at least \(1-J^{-20}\) given the driver, since each unit linear combination of independent fair signs and zeros has subgaussian tails and each projection has rank at most \(D\). Use a large fixed \(K'\).

We need the deterministic bound
\[
                    \|\Pi_C w_C\|\le B+1                   \tag{1}
\]
on every aligned interval and path for every output. The test uses all contiguous intervals, at most \(J^2\) per path in the preceding probability estimate. The input uses only aligned intervals. In a given interval discard its zeroed suffix. The prefix before its last surviving node has projection norm at most \(B\) there, since its test passed. Any unit vector in the whole interval row space restricts on this prefix to a vector of norm at most one in the prefix row space. The last surviving coordinate adds at most one. This proves (1).

Our statistic on the joint experiment of Gaussian coefficients and output is
\[
                            T=\sum_P\theta_P w_P.
\]
Only occupied roots can contribute. For any fixed small \(\eta>0\) we will prove
\[
                \Pr_{\rm true}\{T\ge c_\eta A\sqrt N J\}
                                      \ge1-\eta-o(1).        \tag{2}
\]

## Signal under the target

With probability at least \(1-\eta/2\) over the driver,
\[
                      \sum_P\|q_P\|\ge c_\eta\sqrt N J.       \tag{3}
\]
For clarity here are the occupancy and rank details. At each level use starts in a smaller fixed affine patch and \(1\le v_{i1}\le2,\ |v_i|\le3\). Since \(\sqrt N h b^{-J}\to\infty\), the exclusion of terminal cell crossings costs a vanishing fraction in probability, uniformly over levels. Indeed starts in the \(3/\sqrt N\) terminal boundary layer have vanishing expected fraction by wrapped Gaussian mixing. The same mixing bound on level cells and the independent increment condition give a fixed positive fraction of qualifying rows with probability tending to one, uniformly in the level, as in the [single-scale proof](proof.md). Each contributes at least \(r^2\) to the squared norm of its column.

The [cell counts](proof.md) show that except with any prescribed small probability at least \(c_\eta r^{-2}\) columns have norm at least \(c_\eta\sqrt N r^2\). Use this latter threshold to define the large columns. They have disjoint row supports within a level, hence their normalized versions form an orthonormal set. The earlier-level span has expected rank \(O(r^{-2}/(b^2-1))\) by the same occupancy bound. Taking \(b\) large depending on \(\eta\), Markov makes this rank at most a quarter of the number of large columns except with a small prescribed probability.

At each level order the large columns first by greedy pivoting, choosing the largest remaining normalized residual at each step and breaking ties deterministically. Complete the level with the remaining columns in any fixed order. At step \(j\) the sum of squared projection norms over the original orthonormal set is at most the earlier rank plus \(j-1\). On the preceding high-probability event, the first quarter of pivots therefore have normalized residual at least \(1/\sqrt 2\). This gives \(c'_\eta\sqrt N\) total residual norm at this level. Take the per-level failure probability below \(\eta/4\), then apply Markov to the fraction of failed levels, proving (3).

Fix the driver. Under the true prior, different roots' statistics are independent by row restriction. Let \(G\) denote zero-shift Gaussian noise. In one root write \(T_Q=\sum_{P\subset Q}\theta_P w_P\), \(\mu_Q=A\sum_{P\subset Q}d_P\theta_P a_P\), and \(V_Q=\sum |v_i|^2\) over the retained rows there. Then \(\|\mu_Q\|^2\lesssim h^2 V_Q\) for every realization. In the expectation of \(T_Q\) expand the translated Gaussian density through first order. Its integrated absolute remainder is \(O(\|\mu_Q\|^2)\) by integrating the second directional derivative, whose \(L^1\) norm along a unit vector is \(E|G_1^2-1|\). Since \(|T_Q|\le\sum_{P\subset Q}|\theta_P|\), the expected remainder is at most \(C m h^2 V_Q\). The constant term vanishes. For the linear term observe
\[
 E_\theta[\theta_P d_R\theta_R]=0\ (P\ne R),
 \qquad E_\theta[d_P\theta_P^2]\ge1-o(1).
\]
Indeed the earlier of two different nodes does not depend on the later coefficient, and the later activation depends on its own coefficient only through the symmetric singleton cutoff. The diagonal estimate follows by Cauchy–Schwarz and the prior survival probability. Also
\[
 E_G[w_P(G)\,G\cdot a_P]
  =\sqrt{2/\pi}\,\|q_P\|\,\Pr_G(P\text{ survives}).
\]
The survival event uses only earlier innovations. The part of the column in the earlier span has zero contribution by centering of the current independent sign. Thus the conditional mean of \(T\) is at least \(c A\sum_P\|q_P\|-Cm h^2\sum_i|v_i|^2\). The error has expectation \(O(mNh^2)=o(\sqrt N)\). The expected conditional variance is \(O(m^2 h^{-2})=o(N)\) using root independence, \(E(\sum_{P\subset Q}|\theta_P|)^2\le m^2\), and the expected occupied-root count. This proves (2) by (3), Markov and Chebyshev.

## Adaptive path oracle

Give a query the entire terminal polynomial of its path. We describe stronger disclosures that suffice to compute it. Keep the tree of queried paths in each root. Expose coefficients at branching nodes. Partition every maximal unbranched chain into maximal aligned dyadic intervals, using \(O(L)\) intervals per chain. For each such interval reveal its projection and whether all aligned tests contained in it passed. If any failed, expose every coefficient of the interval. If all passed call it good. For a singleton the projection itself already gives the coefficient.

These disclosures determine all input stops. By dyadic nesting an aligned interval not contained in one part is a union of complete parts and exposed branching nodes. Its polynomial projection is determined by polynomial addition and restriction, since the projection is the unique minimum norm solution for that polynomial. If it is contained in one part the checks there are either certified or directly computable. For an active prefix ending inside a failed part the coefficients there are explicit. If a failure occurs on a crossing interval its end is a part boundary. Thus the active polynomial is known.

A new path can split at most one old unbranched chain, expose the branching coefficient, and then create at most one fresh chain, including when starting a new root. A split refines the old maximal dyadic partition, since the one new branch point subdivides the old level range. Old projections follow from new ones. A previously fully exposed failed part is retained as raw coefficients under all later splits. For a split good part, reveal only the refined summaries, since every smaller part is already certified. All conditioning on crossing tests is redundant given these summaries. Consequently, conditional on the tape and disclosures, untouched variables still have their original independent laws, and distinct hidden good parts are independent with their original Gaussian law conditioned on just their projection and their internal passes. This follows by induction over refinements, since the choices of paths are functions of existing information. For fixed \(N\) the path choices are countable even when the actual query point varies continuously.

The following uniform conditional estimate controls a good part \(C\) of length \(n\). Given its projection \(y=\Pi_C\theta_C\), with \(\|y\|\le H(n)\), the unconditioned residual is Gaussian of covariance \(I-\Pi_C\). In every strict aligned subinterval the projected mean has norm at most \(H(n)\), and the covariance has operator norm at most one. Its threshold is larger by at least \(K\sqrt L\). A Gaussian tail and union bound over fewer than \(2J\) tests give failure probability at most \(J^{-20}\), uniformly in \(y\). Conditioning this residual on all internal passes changes the expectation of any fixed linear form of the residual of weight norm \(s\) by at most \(2s J^{-10}\), by Cauchy–Schwarz and centering. The second moment remains at most \(2s^2\).

For completeness, let \(Q_*\) be the number of path queries, and keep the sum \(E_*\) of squared norms of good projections and squares of exposed raw coefficients, each counted once. Then
\[
                         E E_*\lesssim L E Q_* .              \tag{4}
\]
For a fresh dyadic part the unconditioned expected projection energy is at most \(D\) (increase \(D\) to include singletons). The chance of any failed internal test is at most \(J^{-20}\) by the same Gaussian union bound. The additional expected exposed energy is \(O(nJ^{-10})\) by Cauchy–Schwarz and the fourth moment of the Gaussian norm. A split of a good part replaces the old projection by a block-diagonal projection onto refined parts and branching coordinates. Its row space contains the old one by restriction. The increase is the squared norm of the projection onto the orthogonal difference of these spaces. Given the old projection and certification, its expected value is at most twice the added rank by the preceding conditional second moment bound. Previously raw parts cost no increase. The number of new pieces per query is \(O(L)\), so conditional expected increases are \(O(L)\), uniformly even for an adaptive split. Stop first at a deterministic query cap and use monotonicity to get (4).

The expected number of raw coefficients apart from branching nodes is at most \(C L E Q_*\) as well, since newly failed fresh parts contribute at most \(nJ^{-20}\) in expectation per part and good parts never fail upon splitting. Count singletons as good projections when appropriate. The total number of good parts and branching nodes is \(O(LQ_*)\).

## Cost of the test under any sampler

Given the tape and disclosures the output and test weights are fixed. Each good projection contributes at most \((B+1)\|y\|\) to the absolute conditional mean of \(T\) by (1), with residual error at most \(2\sqrt J J^{-10}\). Raw contributions are bounded by the absolute corresponding coefficients. Untouched coefficients have mean zero. Cauchy–Schwarz, the count bounds, and (4) yield
\[
                    E|E(T\mid\text{disclosures, tape})|
                         \lesssim L^{3/2} E Q_* .
\]
For a uniform conditional variance bound include the observable cap of \(C_\eta h^{-2}\) occupied roots as part of the target event in (2). It fails with probability at most \(\eta\) for large enough \(C_\eta\). On this cap the conditional variance of \(T\) for the sampler is at most \(2C_\eta m h^{-2}=o(N)\) by conditional independence and the residual second moment bound.

Average the TV guarantee over the prior, keeping the Gaussian coefficients in both joint experiments. This costs at most \(\varepsilon+o(1)\), including the smoothing error. Choose \(2\eta<1-\varepsilon\). The sampler must attain the capped event of (2) with probability bounded below. The conditional variance bound and Chebyshev force its conditional mean to exceed half that threshold with positive probability. Therefore
\[
         E Q_*\gtrsim A\sqrt N J/L^{3/2}
                        \asymp\sqrt{N\log N}/(\log\log N)^2 .
\]
Each smooth point query used at most eight path queries, and worst-case expected cost dominates the prior average. This proves the claimed bound.

## Transfer to the two planar endpoints

The [planar transfer](approx-planar.md) gives fixed-error lower bounds within iterated logarithmic factors of the exact rates at both planar endpoints.
