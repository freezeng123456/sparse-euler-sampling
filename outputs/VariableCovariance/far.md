# A transition coin with spatially localized queries

Fix a finite horizon \(T>0\), scalar \(0<m\le\sigma\le M\) with known global \(s\)-Hölder constant \(L\), \(0<s\le 1\), and the Itô equation \(dX=\sigma(X)dB\) in \(\mathbb R^d\). Let \(g_v\) denote the centered Gaussian density with covariance \(v I_d\). Access consists of exact point values of \(\sigma\), uniform and Gaussian randomness, comparisons and real arithmetic including exp, log and square root. All class constants below are computable from the stated bounds. No transition density values or derivatives are given.

**Lemma.** For any \(\lambda>M^2\) there are constants \(K,C,c>0\) such that, for all \(x,y\) and \(0<t\le T\), a coin of mean
\[
 \frac{p_t(x,y)}{K g_{\lambda t}(y-x)}
\]
has uniformly bounded expected work, including setup. Its multiset \(Q\) of query locations obeys
\[
 E\sum_{q\in Q} \exp(c|q-x|^2/t)\ \le\ C\exp(-c|y-x|^2/t). \tag{1}
\]
The same bounds hold given any past that fixes the inputs, with fresh randomness. In particular, the expected number of queries beyond distance \(r\) from \(x\) is at most \(C\exp[-c(r^2+|y-x|^2)/t]\). They can include direct calls at either endpoint. This auxiliary algorithm by itself costs order one per date for an ordinary transition draw, with possibly large constants.

The tilted midpoint construction comes from [Blanchet, Jin and Liu, §3 and Appendix B](https://arxiv.org/pdf/2610.11330). We give details to justify the Hölder version with backward random gaps, arbitrary slack in the Gaussian variance, and (1). The cited paper treats bounded continuously differentiable coefficients in a more general diffusion setting.

## Frozen kernel and the local coin

Write \(a=\sigma^2,\ \beta=s/2\). For \(M^2<\kappa<\lambda\), freeze at the terminal point,
\[
 F_h(u,v)=g_{a(v)h}(v-u),\quad
 H_h(u,v)=\tfrac12(a(u)-a(v))\Delta_u F_h(u,v).
\]
With \(w=(v-u)/\sqrt h\), the Laplacian factor divided by \(F_h\) is \(h^{-1}(|w|^2/a(v)^2-d/a(v))\). Thus
\[
 F_h\le G g_{\kappa h},\qquad |H_h|\le D h^{\beta-1}g_{\kappa h},
\]
where Gaussian arguments are \(v-u\), \(G=(\kappa/m^2)^{d/2}\), and \(D\) may be any positive bound on
\[
 M L G r^s(r^2/m^4+d/m^2)\exp[-r^2(1/M^2-1/\kappa)/2],\quad r\ge0 .
\]
Maximize the two monomials times the exponential separately.

For completeness the diffusion exists by time changing Brownian motion started at \(u\) by the inverse of \(b\mapsto\int_0^b a(B_r)^{-1}dr\). Its bracket is \(\int_0^t a(X_r)dr\) times the identity, so normalization gives a Brownian driver. The reverse time change recovers Brownian motion from any solution and gives uniqueness in law. The Markov property follows by the Brownian strong Markov property at the inverse clock. Write \(P\) for the transition law. Itô's formula applied to \((F_{h-r}f)(X_r)\) up to \(h-\epsilon\) yields
\[
 P=F+P*H,\qquad (A*H)_h=\int_0^h A_{h-v}H_v\,dv
\]
with spatial kernel composition. Indeed \(F_\epsilon f\to f\) uniformly for bounded uniformly continuous \(f\), by setting \(v=u+\sqrt\epsilon z\) in the spatial integral and using uniform Hölder continuity and Gaussian domination. The integrable \(D v^{\beta-1}\) bound permits the terminal limit. The identity extends to measures by testing on compactly supported smooth functions. If \(b(h)=D h^\beta/\beta<1\), iteration leaves a remainder with total variation norm at most \(b(h)^{j+1}\) after \(j\) defects. By Gaussian composition each density term \(F*H^{*j}\) is bounded in modulus by \(G b(h)^j g_{\kappa h}\). The sum gives a continuous density in the endpoints for fixed such \(h\), since each term admits the dominated bridge representation below. Spatial composition then holds pointwise by continuity.

To estimate the term with \(j\ge1\) defects, start with remaining time \(r=h\). Draw the last gap \(v=r U^{1/\beta}\), replace \(r\) by \(r-v\) and repeat backwards \(j\) times. The gap density on \((0,r)\) before replacement is \(\beta v^{\beta-1}/r^\beta\). Place intermediate states on the Gaussian bridge with variance rate \(\kappa\) between the endpoints, sampled sequentially in linear work. Use the ratio \(F/g_{\kappa r}\) on the initial leftover interval and multiply by
\[
 \frac{H_v}{g_{\kappa v}}\frac{r^\beta v^{1-\beta}}{\beta}
\]
on each defect, using its **pre-replacement** \(r\) and its actual spatial endpoints. The resulting \(Y_j\) estimates \((F*H^{*j})_h/g_{\kappa h}\) without bias by the Gaussian bridge density, and \(|Y_j|\le G b(h)^j\). For \(P(J=j)=2^{-j}\), \(j\ge1\), put
\[
 R_h=p_h/g_{\kappa h},\qquad \widehat R_h=F_h/g_{\kappa h}+2^J Y_J.
\]
For \(b(h)\le 1/4\), \(R_h\le 2G\), and the absolute random correction is at most \(2G b(h)\). For each fixed \(A\), on \(|w|\le A\) the leading term is at least
\(l_A=(\kappa/M^2)^{d/2}\exp[-A^2(1/m^2-1/\kappa)/2]\).
Choose \(h_*\le1\) so \(b(h_*)\le\min(1/4,l_A/(4G))\) after setting \(A\) below. Then \(0\le\widehat R_h\le2G\) there, for \(h\le h_*\). This establishes the local coin after division by any known upper bound at least \(2G\). A signed estimator alone cannot justify a probability for unbounded \(w\), since the deterministic lower bound tends to zero.

## Spatial recursion

Choose \(0<\alpha<(1/\kappa-1/\lambda)/2\), set \(\rho=\alpha\kappa<1/2\), \(B=2G\) and \(C(w)=B+k\exp(\alpha|w|^2)\). For a standard Gaussian \(\xi\), the Gaussian bridge midpoint is \(Z=(u+v)/2+\sqrt{\kappa h}\,\xi/2\) and the two normalized displacements are \(w_\pm=(w\pm\sqrt\kappa\xi)/\sqrt2\). Completing squares gives
\[
 S(w)=E[C(w_+)C(w_-)]= B^2+
 2Bk(1-\rho)^{-d/2}e^{\alpha|w|^2/[2(1-\rho)]}
 +k^2(1-2\rho)^{-d/2}e^{\alpha|w|^2}.
\]
Take \(k=(1-2\rho)^{d/2}/12\). Divide by \(k e^{\alpha|w|^2}\). The first two ratios decrease to zero. Choose \(A\ge1\) so each is at most \(1/12\) for \(|w|>A\). Thus \(S/C\le1/4\) there. Fix \(h_*\) as above.

On a short edge \(h\le h_*\) implement a coin of mean \(R_h/C(w)\) as follows.

* For \(|w|\le A\) compare a uniform to \(\widehat R_h/C(w)\).
* Otherwise return zero unless a gate of probability \(S(w)/C(w)\) opens. On opening, use the midpoint tilted from the original Gaussian by \(C(w_+)C(w_-)/S(w)\). Run two conditionally independent child coins of half duration at this split and output their product.

The tilt is the mixture with weights given by the three summands of \(S\), normalized, splitting the middle one equally. The laws for \(\xi\) in order are standard normal,
\(N(\pm\alpha\sqrt\kappa w/(1-\rho),I_d/(1-\rho))\), and \(N(0,I_d/(1-2\rho))\). In particular every conditional midpoint mean lies on the segment \([u,v]\), and each coordinate variance is bounded by \(\kappa h/[4(1-2\rho)]\).

The expected population at depth \(j\) is at most \(2^{-j}\), so the tree is finite almost surely and the mean work is bounded. Dividing Gaussian Chapman–Kolmogorov into the transition density composition gives \(R_h=E[R_{h/2}(u,Z)R_{h/2}(Z,v)]\) under the original midpoint law. The gate and tilt cancel both child denominators. This proves the desired mean by first replacing unresolved nodes at depth \(j\) by ideal independent coins of the intended means, then letting \(j\to\infty\), since the replacement event has probability at most \(2^{-j}\).

## Query locations and the final thinning

For a short root edge, let \(E_0=[u,v]\). At depth \(j\), for any fixed binary address, couple the gate uniforms and Gaussian innovations in advance. Reaching it implies all \(j\) ancestor gate uniforms are at most \(1/4\). This necessary event is independent of the Gaussian innovations. The distance from \(E_0\) of either endpoint at the address is bounded on reaching it by
\[
 D_0\sqrt h\sum_{i=0}^{j-1}2^{-i/2}|Z_i|,\qquad
 D_0=\sqrt{\kappa/[4(1-2\rho)]},
\]
with \(Z_i\) independent standard Gaussian vectors. This follows by convexity of distance to a segment and the midpoint formulas. A local leaf uses at most \(J+2\) distinct locations, with repeats removable. Given its times, each bridge point adds at most \(D_0\sqrt h\,2^{-j/2}|Z_j|\) in marginal distribution. For weights \(a_i=2^{-i/2}\), \(W=\sum_{i\ge0}a_i\), Jensen gives
\[
 E\exp\{c_0 D_0^2(\sum_{i=0}^j a_i|Z_i|)^2\}
 \le E\exp(c_0D_0^2 W^2|Z_0|^2)<\infty
\]
for sufficiently small \(c_0>0\). The local \(J\) and times can be sampled independently of the ancestors. Summing the resulting bound over \(2^j\) addresses, with the factor \(4^{-j}\) for the gates, proves
\[
 E\sum_{q\in Q}\exp(c_0\operatorname{dist}(q,E_0)^2/h)\le C_0 .
\]
This estimate counts all queries without conditioning on a successful output.

Put \(\nu=(1/\kappa-2\alpha)^{-1}<\lambda\), \(K_0=(B+k)(\nu/\kappa)^{d/2}\). Multiplying the coin by an independent test of probability \(C(w)/[(B+k)e^{\alpha|w|^2}]\) gives mean \(p_h/(K_0g_{\nu h})\). For a fixed \(n=\max(1,\lceil T/h_*\rceil)\), take a rate-\(\nu\) Gaussian bridge between \(x,y\) on \(n\) equal pieces. The product of the short coins has mean \(p_t/(K_0^n g_{\nu t})\) by composition. Relative to the full segment \([x,y]\), each subsegment lies within the larger of its two endpoint deviations, each with coordinate variance at most \(\nu t/4\) about a point of the full segment. By \((a+b)^2\le2a^2+2b^2\) and the preceding conditional estimate, the product still satisfies the segment bound at scale \(t\), decreasing \(c_0\) and increasing \(C_0\) if needed.

Finally, **before this entire procedure** gate with probability \(\exp[-\delta |y-x|^2/t]\), \(\delta=(1/\nu-1/\lambda)/2>0\). This gives \(K=K_0^n(\lambda/\nu)^{d/2}\). Since \(|q-x|\le |y-x|+\operatorname{dist}(q,[x,y])\), choosing \(2c\le c_0\) and \(3c\le\delta\) proves (1). On the short-time range alone use \(n=1\). Conditional on the gate opening, the remaining work has bounded mean. The extra Gaussian slack is what allows a bound around \(x\) uniform even in the other endpoint.

## Application to short transitions with a cached local bound

The following reduction explains the role of the auxiliary coin. In this paragraph ordinary bits are fresh coins of probability \(p_i(q)\) for a fixed finite family of globally \(s\)-Hölder functions of \(\sigma(q)\), uniformly separated from zero and one. Their point oracles cost one evaluation each. An online implementation may save queries across bits. Count ordinary bits separately from direct evaluations here.

**Reduction.** Given one value at the corner of each visited cube of a sufficiently small fixed grid of starting points, an exact transition from \(x\) of duration \(t\le t_0\) costs \(O(1)\) ordinary bits, \(O(t^\beta)\) additional direct evaluations and \(O(1)\) remaining work in expectation. For sufficiently small \(c>0\), these expected counts still hold weighting each bit or additional evaluation at \(q\) by \(\exp(c|q-x|^2/t)\). The cache is charged separately. Over a unit interval its expected cost is bounded, since the path is a Brownian motion run for at most \(M^2\) and its maximum has moments of every order.

**Calibration.** Fix \(\lambda>M^2\) and \(A_1^2>4\lambda\beta\). Use a finite family of variance intervals \([a_i,b_i]\subset(0,\lambda)\) with inner middle halves covering \([m^2,M^2]\), so narrow that
\[
 A_1^2(1/a_i-1/b_i)/2<\beta/2.
\]
Select an interval by the corner's squared value. By Hölder continuity and a sufficiently small fixed grid size and radius \(R>0\), throughout \(B(x,R)\) the variance lies at least \((b_i-a_i)/8\) inside the interval. Write \(a_-=a_i,\ b_+=b_i\), and define
\[
 p_i(q)=\operatorname{clip}_{[1/8,7/8]}\frac{b_+-a(q)}{b_+-a_-}.
\]
For \(z=(y-x)/\sqrt t\) with \(|z|\le A_1\sqrt{\log(1/t)}\) we have \(y\in B(x,R)\) when \(t_0\) is small enough.

**A random additive correction.** In this region there is a signed unbiased estimator \(D_t\) of \((p_t-F_t)/g_{b_+ t}\) satisfying \(|D_t|\le C_1 t^\beta\), with bounded expected direct work. To see this, split every defect integral by whether all vertices (endpoints included) are in \(B(x,R)\). For the inside part use exactly the backward gap estimator above with bridge rate \(b_+\), multiplying by the indicator. Its bounds hold uniformly on the indicated event because \(a(q)\le b_+-(b_+-a_-)/8\). The complement uses a bridge of rate \(\kappa'>\kappa>M^2\) with \(\kappa'>\max_i b_i\), keeping the complementary indicator and multiplying the result by \(g_{\kappa't}/g_{b_+t}\). For gaps \(h_l\) and displacements \(w_l\) in this integral,
\[
 \prod_{l=0}^j \frac{g_{\kappa h_l}(w_l)}{g_{\kappa' h_l}(w_l)}
 \le (\kappa'/\kappa)^{(j+1)d/2}
 \exp[-(1/\kappa-1/\kappa')R^2/(2t)]
\]
since \(\sum_l|w_l|^2/h_l\ge(\sum_l |w_l|)^2/t\ge R^2/t\). The exponential absorbs the Gaussian endpoint ratio uniformly in this region, bounded by \(C\exp(|z|^2/(2a_-))\). Absorb the geometric factor in the defect bound \(G b(t)^j\) and decrease \(t_0\) so the enlarged \(b(t)\le1/4\). Sum the two indicated estimates with the same geometric \(J\) and multiplier \(2^J\). This gives the stated bound with computable \(C_1\), including over paths that leave the ball. Both bridges have query locations with bounded exponential square moments about the segment as above.

**A positive test.** Set \(B_i=2(b_+/a_-)^{d/2}\) and \(c_i=1-a_-/b_+\). The frozen probability \(F_t/(B_i g_{b_+t})\) has the following sampler. First require a fair bit to pass. Then require all successes in a word of \(p_i(y)\)-bits of length with generating function \(((1-c_i)/(1-c_i u))^{d/2}\) at argument \(u\). Also draw a Poisson count of mean \(|z|^2 c_i/[2b_+(1-c_i)]\). Each mark rejects when an independently generated word of length \(j\ge1\) with probabilities \((1-c_i)c_i^{j-1}\) has all successes. Substitution of \(p_i(y)\) in the generating functions gives exactly the frozen probability. For the first length one can mix a Poisson count by a gamma of shape \(d/2\) and scale \(c_i/(1-c_i)\), using a scaled sum of squared normals. Poisson counts via exponential waiting times suffice. Expected work and bits given \(z\) are \(O(1+|z|^2)\).

There is a deterministic success branch of probability
\[
 L_i(z)=\tfrac12(a_-/b_+)^{d/2}\exp[-|z|^2(1/a_--1/b_+)/2]
\]
from passing the fair bit with both counts zero. The first fair bit also reserves failure mass \(1/2\). Let \(b_0=C_1t^\beta/B_i\). By calibration \(b_0\le\min(L_i(z),1/2)\) on the indicated region for sufficiently small \(t_0\). Select a subevent of mass \(b_0\) inside each of these two branches by independent thinning. On their union replace the result by a uniform comparison with
\[
 \tfrac12+\frac{D_t}{2B_i b_0}.
\]
This makes the success probability exactly \(p_t/(B_i g_{b_+t})\). Only this replacement requires direct queries.

**Rejection.** Propose \(y\sim g_{\lambda t}(\cdot-x)\), using a common constant \(K'\ge\max(K,\max_i B_i(\lambda/b_i)^{d/2})\). In the indicated region first pass a gate of probability \(B_i g_{b_+t}/(K'g_{\lambda t})\), then use the positive test. Elsewhere use the auxiliary coin above thinned by \(K/K'\). Both give success density \(p_t/K'\), hence exact independent restarts with bounded mean count. The Gaussian probability of the complementary region is \(O(t^\beta)\) by the exponential moment of \(|z|^2/(4\lambda)\). Bound (1) controls its direct queries. For the indicated region the correction is called with probability at most \(2b_0\), and the segment moment bound times \(\exp(2c|z|^2)\) is integrable uniformly over the Gaussian proposal for small \(c\). The same integration handles ordinary bits at \(y\), proving the stated estimates.

For \(N\) equal steps with \(t=1/N\) this reduction meets the [online coin hypotheses](coins.md). For \(h\ge\sqrt t\), ordinary bit locations within distance \(h\) of their starting points occupy at most a constant times the number of \(h\)-cubes visited by the path. That count has mean \(O(h^{-2})\), by covering the time-changed Brownian path up to time \(M^2\) in intervals of length \(h^2\) and using Brownian scaling of the maximum on each. Farther locations have expected count at most \(CN e^{-c h^2/t}=O(h^{-2})\). Use an independent online engine per band. The cache and direct calls use their own evaluations without inspecting the hidden states of these engines. Thus including the direct calls the resulting orders are \(O(N^{1-s/2})\) for \(0<s<1\) and \(O(\sqrt N\log(2N))\) for \(s=1\), conditional on the online lemma. Finitely many smaller \(N\) use the auxiliary sampler alone.
