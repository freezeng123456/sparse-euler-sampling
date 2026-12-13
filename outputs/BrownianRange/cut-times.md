# Exact critical rate in three and higher dimensions

In the [shear problem](proof.md) at \(s=1\), the exact minimax expected query count for every \(d\ge3\) is
\[
                    \Theta(\sqrt N\log N).
\]
Only the lower bound needs proof. Restrict \(F\) to depend on the first three coordinates. The extra driver coordinates can be ignored after sampling, so a lower bound for \(d=3\) suffices. We use smooth test inputs in a fixed bounded \(C^2\) ball. This proof requires exactness.

The idea is to assign a value and gradient along the three-dimensional trace that change across a cut time, meaning a time when the preceding and following traces are disjoint. We need many such times with a quantitative separation property. This lets us sum contributions from \(\asymp\log N\) spatial scales while keeping second derivatives bounded.

## Quantitative cut times on a unit passage

Write \(U\) for standard three-dimensional Brownian motion on \([0,1]\). We use [Lawler, *Hausdorff Dimension of Cut Points for Brownian Motion* (1996), Theorem 1.1, equations (2) and (3), and the three-dimensional bound on p. 2](https://www.maths.tcd.ie/EMIS/journals/EJP-ECP/article/download/2/3.pdf). For an exponent \(0<\zeta<1/2\), the cut times have dimension \(1-\zeta\) almost surely. Two independent Brownian motions started at zero have disjoint traces on \([0,t]\) and \([q,t]\), respectively, with probability at most \(C(q/t)^\zeta\) for \(q<t\). Started on the unit sphere, the probability of disjoint traces until both respective exits from the ball of radius \(R\ge2\) is at most \(C R^{-2\zeta}\).

**Claim.** For each sufficiently small \(\eta>0\), almost surely the union over positive \(c\) of the sets
\[
 E_c=\{t\in(0,1): |U_v-U_w|\ge c(v-w)^{1/2+\eta}
             \text{ whenever } 0\le w\le t\le v\le1\}
\]
has Hausdorff dimension \(1-\zeta\).

We first establish a near-contact bound. Uniformly in the starting points of two independent three-dimensional Brownian motions, the probability that their traces up to time 2 are disjoint but come within \(\rho\) of one another by time 1 is \(O(\rho^\nu)\) for some \(\nu>0\).

Here are details to justify the uniformity. Denote the first path on this longer interval by \(U\). With probability \(1-O(\rho)\), the first path has the following property at every grid time \(t\in[0,1]\) of mesh \(\le\rho^3\) (use \(\lceil\rho^{-3}\rceil\) equal intervals). For at least half the dyadic radii \(r\in[\rho^{3/4},\rho^{1/4}]\), its segment at times \(t+[r^2,2r^2]\) is in \(B(U_t,Ar)\) and its normalized time measure has Newtonian energy at most \(A/r\), with a fixed large \(A\). In fact, the rescaled increments on these intervals are independent. The sup displacement from their individual starts and the rescaled energy \(\iint |x-y|^{-1}d\mu(x)d\mu(y)\) are finite almost surely, the latter by integration of \(C|t-s|^{-1/2}\). By increasing \(A\) the probability of more than a quarter of these intervals failing either test can be made \(\le e^{-K n}\) for arbitrarily large fixed \(K\), with \(n\asymp\log(1/\rho)\) radii, by the binomial bound. The normalized initial displacements \((U_{t+r^2}-U_t)/r\) have coordinate covariance \(2^{-|j-k|}\) in dyadic indices, of operator norm at most 3. A Gaussian squared-norm exponential moment therefore gives the same conclusion for a quarter exceeding \(A/2\) in norm. Use \(A/2\) for the increment displacement test as well. Union over grid times. Except with superpolynomially small probability, each point through time 1 is within \(\rho\) of its preceding grid point by Gaussian maximal tails.

At a good radius a Brownian motion from anywhere within \(r\) of \(U_t\) hits that compact segment before exiting \(B(U_t,Cr)\) with probability \(\ge c_A>0\), for \(C\) sufficiently large depending on \(A\). To see this, scale to \(r=1,U_t=0\). The segment measure has a subset of mass at least half where its potential \(\int|x-y|^{-1}d\mu(y)\le2A\). Restrict to this compact sublevel subset. Its potential is bounded by \(4A\) everywhere by comparison to a nearest point of its support, and is at least \(1/(2(A+1))\) on the unit ball. It is harmonic off the support and at most \(1/(C-A)\) on the outer sphere. Stop on a shrinking neighborhood of the support or the outer sphere, then use continuity of paths. This proves the assertion.

At the second path's first entry by time 1 to within \(\rho\) of the first path up to time 1, choose a grid point within \(2\rho\). Conditional on the first path, apply the strong Markov property successively at good radii spaced by factors exceeding \(2C\). There are \(\gtrsim\log(1/\rho)\) such trials. Failure to exit the largest ball within one time unit has superpolynomially small probability by iterating Gaussian exit bounds on intervals of length proportional to its squared radius. This proves the near-contact bound.

Now fix an interior time window \([a,1-a]\), \(a>0\). For dyadic \(u\downarrow0\) cover it by open intervals \((t,t+q)\) with left endpoints on a grid of spacing \(q/2\), \(q=u^3\). Call one bad if it contains a cut time \(t_0\) with a pair \(w\le t_0\le v\), \(u/2\le v-w\le u\), satisfying \(|U_v-U_w|\le u^{1/2+\eta}\). We show
\[
                        P(\mathrm{bad})\le C_a q^\zeta u^\kappa
                        \qquad (\kappa>0).
\]
View the independent past and future from \(t\) as two Brownian motions from zero. Badness requires disjointness of the past on \([0,a/2]\) and future on \([q,a/2]\). First require disjointness through time \(b=u^{1+\gamma}\), costing \(O((q/b)^\zeta)\) by Lawler. Choose \(0<\gamma<1\) so small that \(\gamma\zeta<\eta\min(\nu,1)\) and choose \(\lambda\) with \(\gamma\zeta<\lambda<\min(\gamma/2,\eta)\).

* If both lags from \(t\) exceed \(2b\) in absolute value, they lie on opposite branches. Given both paths through \(b\), the near-contact bound applied to their continuations through \(5u\) costs \(O(u^{\eta\nu})\) by scaling.
* Otherwise the shorter lag has displacement at most \(u^{1/2+\lambda}\) except for a superpolynomially unlikely event by the Gaussian maximum through \(2b\). The longer lag is at least \(u/3\). Conditional on the paths through \(b\), the chance of a return on either branch at a lag in \([u/3,5u]\) to the ball of radius \(2u^{1/2+\lambda}\) is \(O(u^\lambda)\) uniformly. Indeed the probability to hit a radius-\(r\) ball from distance \(x\) in three dimensions is \(\min(1,r/x)\) by the harmonic function \(1/x\), and the Gaussian transition to \(u/3\) gives \(E[1/x]\lesssim u^{-1/2}\).

Finally, at lag \(5u\) the two positions have norm at most \(u^{1/2-\theta}\) except with superpolynomially small probability. Conditional on these histories we still need disjoint continuations to \(a/2\). Center at their midpoint and require disjointness up to their exits from radius \(u^\theta\), both occurring by \(a/2\) except for a superpolynomial tail. Lawler's exit bound costs \(O(u^{(1-4\theta)\zeta})\). Taking \(\theta>0\) with \(4\theta\zeta<\min(\eta\nu,\lambda)-\gamma\zeta\) proves the claimed estimate.

Summing the expected Hausdorff cover costs over dyadic \(u\) shows the infinitely often bad set has dimension at most \(1-\zeta-\kappa/3\) (reduce \(\kappa\) as needed). Times whose position repeats at another time have dimension at most \(1/2\). Indeed, for a fixed positive time gap subdivide into intervals of length \(q\). Except for a superpolynomial tail the image of one lies in a ball of radius \(q^{1/2-\theta}\) at its initial point. A return after the gap has probability \(O(q^{1/2-\theta})\) by the same hitting bound, and time reversal covers earlier repeats. Sum the cover costs then let \(\theta\downarrow0\) and take countably many gaps. For any remaining cut time the small-lag inequalities hold and compactness handles larger lags. Let \(a\downarrow0\) through a sequence. This proves the claim.

## A passage where the value and gradient vary

Choose \(\eta>0\), \(p<1-\zeta\) and \(\beta<1/2\) with \(p>1/2+\eta\) and \(p+\beta>1+2\eta\). Almost surely there is a compact subset of some \(E_c\) of dimension \(>p\). Indeed the defining inequalities are closed on any interior time window by continuity, so use a countable union over windows and \(c\). Brownian paths are \(\beta\)-Hölder almost surely by Gaussian tails on dyadic increments.

We can localize this compact set to a closed time interval \(I\subset(0,1)\) whose trace lies inside a ball \(D\) of radius \(a_0\), with \(U_0,U_1\) both outside the concentric ball of radius \(4a_0\). Every eligible time has position distinct from both endpoints, so a countable cover by such choices contains one retaining dimension \(>p\). There is a probability measure \(\mu\) on \(I\cap E_c\) with \(\mu([x,y])\le C|y-x|^p\). For completeness, give each dyadic time interval meeting this compact set capacity \(|I'|^p\), the others zero. Minimal finite tree cut capacity stays bounded below, since otherwise the resulting covers have costs and maximal diameters tending to zero. Propagate the maximal feasible mass up each finite tree by taking the minimum of a node's capacity and the sum of its children's feasible masses. Send this mass down and take a weak subsequential limit supported on the compact set. Covering an interval by a bounded number of comparable dyadic intervals gives the claim after normalization.

Choose three disjoint closed subintervals of \(I\) of positive \(\mu\)-mass separated by open gaps. Take a signed measure \(\tau\) which is a linear combination of the three normalized restrictions with coefficient vector of Euclidean norm 1 such that
\[
                \int d\tau=\int U_{t,1}\,d\tau(t)=0.
\]
Two homogeneous constraints suffice. Along the passage set
\[
  g(t)=e_1\int_{[0,t]}d\tau,\qquad
  f(t)=\int_{[0,t]} (U_{t,1}-U_{v,1})\,d\tau(v).
\]
Both vanish outside \(I\). On at least one gap \(g\) has magnitude bounded below by a numerical constant and \(f(t)\) is affine in \(U_{t,1}\) with that slope. There are constants \(A<\infty\) and \(\alpha>0\) such that, for \(z=|U_t-U_w|\),
\[
 \begin{split}
 |g(t)-g(w)|&\le A z^{1+\alpha},\\
 |f(t)-f(w)-g(w)\cdot(U_t-U_w)|&\le A z^{2+\alpha}.
 \end{split}                                                     \tag{1}
\]
Indeed the two differences are bounded by constants times \(|t-w|^p\) and \(|t-w|^{p+\beta}\) respectively, by integrating over the intervening times. If there is any mass between them then \(z\ge c|t-w|^{1/2+\eta}\), giving both estimates by our choice of exponents. The same argument works for either time order.

Extend the Brownian increments independently before 0 and after 1. With positive conditional probability both extensions avoid the ball of radius \(2a_0\) concentric with \(D\) forever, by the three-dimensional hitting formula. Put zero values and gradients there. Then (1) still holds with a finite enlarged constant, since any nonzero jet is at least \(a_0\) from either extension and the jets are bounded. By taking countably many choices we can fix \(D,I\), the three intervals, bounds on the Hölder constant and the measure constants, lower bounds on the three masses, and bounds on \(\|f\|_\infty,\|g\|_\infty,A,\sup_{[0,1]}|U|\), all on an event of positive probability. Existence of such a measure under fixed weak inequalities is measurable by compactness of the probability measures on the interval (use open intervals for upper mass bounds). Shrink open conditions by rational margins if needed.

On the equispaced \(n\)-step grid of this passage, for all large \(n\) with probability bounded below by a positive constant we therefore have jets satisfying (1), zero off the block and at its two ends, and
\[
                 c_1\le\sum_{i=1}^n |\Delta f_i|^2\le C_1.        \tag{2}
\]
Indeed the sums of squared first-coordinate increments in each of the two fixed gaps converge in probability to the respective lengths, giving the lower bound for either possible gap. The upper bound follows from (1), bounded jets and bounded passage diameter, since the sum of squared vector increments converges in probability to 3. These convergence statements follow by independent Gaussian increments and apply without conditioning, so intersecting the positive-probability event costs \(o(1)\) probability.

## Summing the scales on the observed grid

Set \(h^2=1/(\sqrt N\log N)\). Take root cubes of side \(h\) on the grid through zero. For each dyadic \(r\) between \(N^{-3/8}\) and \(N^{-5/16}\), use consecutive disjoint blocks of \(n=\lfloor Nr^2\rfloor\) grid steps in the middle half of the time horizon. There are \(\asymp r^{-2}\) blocks and \(J\asymp\log N\) levels. Write \(R=\sqrt{n/N}\asymp r\). By scaling and translation the previous construction applies to each block, including the rest of the path as parts of the two extensions. For a deterministic block, its past increments in reverse, inside increments, and future increments are independent.

A block is successful if it admits the jets above on the finite grid, in rescaled coordinates, with its trace within the fixed diameter bound and its initial position at distance at least \(2\epsilon h\) from the faces of its root cube \(Q\). Here \(\epsilon>0\) is a small fixed constant. The probability of failing this last test is \(O(\epsilon)\) by the bounded wrapped Gaussian density at a middle-half date in grid units. Thus each block succeeds with probability bounded below, without any independence assumption between tests. A nonzero jet then lies at distance at least \(\epsilon h\) from the faces since \(r/h\to0\). Success is a finite system of continuous inequalities on bounded jets, so is measurable. In original coordinates use values \(R^2 f\), gradients \(R g\); by (2) the norm of the vector \(a=\sqrt N\,\Delta(R^2 f)\) lies between \(c\sqrt N r^2\) and \(C\sqrt N r^2\).

For a given root cube, sum the successful jets assigned to it over all levels, with arbitrary signs. Also prescribe zero jets everywhere outside the cube inset by \(\epsilon h/2\). At each level, each observed point sees at most one nonzero jet, since the time blocks are disjoint. For a pair of points distance \(z\) apart, the gradient difference and value Taylor remainder at one level are bounded, respectively, by
\[
 \begin{cases}
   C z (z/r)^\alpha,\ C z^2(z/r)^\alpha,&r\ge z,\\
   C r,\ C rz,&r<z.
 \end{cases}
\]
The first line follows from (1) for the at most two contributing blocks. If one point is in the prescribed exterior and another carries nonzero data then \(z\ge\epsilon h/2\gg r\), so only the second line is required. The second line uses only bounded scaled values and gradients. Geometric summation gives the usual \(C^{1,1}\) compatibility bounds \(Cz,Cz^2\) with no dependence on the number of levels.

Here are extension details, using the convex-envelope idea of [Azagra, Le Gruyer and Mudarra](https://arxiv.org/abs/1706.02235). If \(l_x\) is the affine jet at \(x\), put
\[
 L(y)=\sup_x(l_x(y)-K|y-x|^2),\qquad H(y)=\inf_x(l_x(y)+K|y-x|^2).
\]
For fixed sufficiently large \(K\), \(L\le H\) by compatibility, expanding \(l_x-l_{x'}\) at \(x'\) and bounding the linear error by \(C|x-x'||y-x'|\). The convex envelope of \(H(y)+K|y|^2\) lies above the convex function \(L(y)+K|y|^2\). Its centered second differences at displacement \(v\) lie in \([0,4K|v|^2]\), since the upper bound holds for the infimum of these quadratics and passes to the envelope by translating any approximating convex combination by \(\pm v\). Subtract \(K|y|^2\) to match all values and vanish on the prescribed exterior. Mollify at arbitrarily small radius to approximate the data by smooth functions supported strictly inside the root with uniformly bounded Hessian by the second differences. Values and gradients are also uniformly bounded by the support diameter. A fixed common rescaling therefore puts all approximants in the specified ball, still vanishing at zero.

## Gaussian width and query count

Use the common-submeasure inequality from [the planar proof](proof.md). For each root take a countable sup-norm dense subset of the admissible smooth functions supported inside it, including zero. Such a subset exists by separability of continuous functions on a compact cube. The inequality holds simultaneously for this countable family. Hence the supremum negative score \(W_Q\) dominates, up to a fixed factor, the sum over all assigned successful blocks of \(|Z\cdot a|\). Indeed choose the signs separately and approximate the signed sum of jet values by the smooth functions above, then by the dense subset. This is pointwise domination at each observed path, with no input chosen by the sampler.

Conditional on \(Y\), fix any feasible jets. Put \(k_Q(r)\) equal to the number of successes assigned at that level and \(S_Q=\sqrt N\sum_r r^2 k_Q(r)\). Under zero input \(Z\) is standard normal independent of \(Y\). The sum of absolute scores has mean at least \(c S_Q\) and second moment at most \(C S_Q^2\) by Cauchy–Schwarz, regardless of dependence. Thus \(E[1-\exp(-W_Q)\mid Y]\gtrsim\min(1,S_Q)\) by the second moment inequality. Only the measurable counts are needed for this conclusion.

By the uniform positive probability, \(\sum_Q E S_Q\gtrsim\sqrt N J\). For a fixed level,
\[
 E\sum_Q k_Q(r)^2
 \lesssim r^{-2}\Big(1+\sum_{j\ge1}\min(1,(h^2/(jr^2))^{3/2})\Big)
 \lesssim h^2 r^{-4}.
\]
This follows from the Gaussian separation of block starts \(j\) blocks apart, ignoring all success restrictions. Hence \(\sum_Q E S_Q^2\lesssim NJ^2 h^2\asymp\sqrt N\log N\). Truncating the first moment at a sufficiently large fixed constant retains a fixed fraction. The common-submeasure inequality forces \(\Omega(\sqrt N\log N)\) expected calls already at input zero. The upper bound in [the main proof](proof.md) matches it.
