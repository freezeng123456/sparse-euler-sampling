# Independent audit of the critical rate in dimensions at least three

I found no obstruction to the \(\Theta(\sqrt N\log N)\) **exact** value-query bound in [the cut-time argument](cut-times.md). The two technical clarifications below ensure that every probability in the exceptional-set argument can be taken over an explicit measurable event. The lower bound at fixed positive TV error remains a separate question.

## Exceptional times

[Lawler, 1996, Theorem 1.1 and equations (2)–(3)](https://www.maths.tcd.ie/EMIS/journals/EJP-ECP/article/download/2/3.pdf) gives the time dimension \(1-\zeta\), where \(1/4\le\zeta<1/2\) in three dimensions. Its \(a_n\) takes a supremum over starts on the unit sphere, and \(b_n\) starts both motions at the origin with one branch omitted through time 1. Scaling and rounding down the outer radius or time gives both upper estimates used here. The quantitative separation property needs the additional proof in the manuscript.

1. Lawler excludes the cut point from both branches in the definition. Cover the interior window by **open** intervals \((t,t+q)\) with left endpoints on a mesh \(q/2\). Then the two closed traces used for disjointness always lie strictly on opposite sides of the candidate cut. This costs a constant factor in the cover.
2. In the short-lag case require a return in \([u/3,5u]\). Every witness has longer lag at most \(u+q\). Bound this finite-time event by the infinite-horizon hitting probability, keeping the finite event when conditioning on the paths through \(5u\).

One can now count a Borel superset of bad intervals without projecting over cut times. Require disjointness on the inner and outer pieces, and in the middle require either disjoint continuations from \(b\) through \(5u\) with a near-contact by \(b+2u\), or the finite return above. Include the exceptional large-displacement events separately. All comparisons involve extrema on compact time sets. The three conditional probabilities multiply to at most
\[
 C_a(q/b)^\zeta u^m u^{(1-4\theta)\zeta}
 = C_a q^\zeta u^{m-(\gamma+4\theta)\zeta},
 \qquad m=\min(\eta\nu,\lambda).
\]
Here the middle estimate compares horizons \(2u,4u\) starting at \(b\). The outer estimate uses radius ratio at least \(u^{-1/2+2\theta}\). The exponent gain \(\kappa=m-(\gamma+4\theta)\zeta\) can be positive because \(\zeta<1/2\). Expected cover costs at dimension \(s\) sum geometrically for \(3(s+\zeta-1)+\kappa>0\). The separate repeat-time estimate removes a set of dimension at most \(1/2<1-\zeta\).

## Near-contact test

The selected spatial center may depend on the first path and the location of the second at first entry. Conditioning on the first full path makes this entry a stopping time for the second. The uniform grid event is therefore essential. Disjoint increment intervals give independent energy and relative-displacement tests across radii. Initial offsets are correlated, but their normalized coordinate covariance has row sums at most 3. The Gaussian exponential bound and the binomial bound can each beat the \(\rho^{-3}\) grid cost by increasing the fixed threshold.

For the restricted measure, if \(z\) is a nearest support point to \(x\), then \(|z-y|\le 2|x-y|\) on the support. This gives the claimed global potential bound. After each exit the next selected radius contains the exit point in its inner ball, so each successive trial has the same conditional lower bound. The largest outer radius is \(O(\rho^{1/4})\), giving an exponentially small probability of needing the spare unit of time. This argument needs no independence among trials.

## Extension and order of quantifiers

The two canceled moments give zero jets after the last restriction. For normalized coefficients \(a,b,c\) with \(a+b+c=0\), \(\max(|a|,|c|)\ge1/\sqrt6\). Hence one fixed gap contributes a positive lower bound on the sum of squared increments once both gap variations are controlled. Intersecting the positive-probability passage event with those two high-probability variation events is valid without conditioning. Feasibility on the observed grid is a compact projection in bounded jet variables.

At a given scale only the blocks carrying data at the two test points can contribute. The fine-scale Taylor error is \(O(r^2+rz)=O(rz)\) for \(r<z\). The coarse-scale error is \(O(z^2(z/r)^\alpha)\). Both series sum uniformly in the signs. In the [Azagra–Le Gruyer–Mudarra construction, Theorem 3.4](https://arxiv.org/pdf/1706.02235), the manuscript uses the quadratic coefficient \(K=M/2\). Subtracting \(K|y|^2\) leaves centered second differences bounded in absolute value by \(2K|v|^2\). Convolution at radius less than \(\epsilon h/4\) preserves this bound and the margin inside the cube. Uniform value approximation suffices since the score at fixed \(Y,Z,N\) is a continuous linear combination of finitely many function values.

For each root, first fix its countable dense family. Under input zero the no-query submeasure is dominated simultaneously by all corresponding laws. Only then take the pointwise supremum. For each fixed \(Y\) the feasible jets can be held fixed as \(Z\) varies, with signs optimized inside that supremum. The resulting lower bound on the conditional integral involves only measurable success counts. No measurable selector of maximizing functions or jets is needed. The second-moment estimate \(NJ^2h^2=O(\sqrt N\log N)\) ensures that truncation preserves the claimed order.
