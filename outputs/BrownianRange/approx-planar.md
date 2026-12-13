# Transfer to the two planar endpoints

We use the [Gaussian prior, test and adaptive disclosures](approx.md) with two-dimensional roots. The notation below follows that proof, in particular \(J\) is the number of levels, \(L=\log(2J)\) and \(A=a/\sqrt{J L}\).

Writing \(\ell=\log N\), the same method gives, at any fixed TV tolerance below one,
\[
 \begin{array}{c|c}
 (d,s)&\text{worst-case expected calls, lower bound}\\ \hline
 (2,1)&\displaystyle\Omega_\varepsilon\!\left(
                     \frac{\sqrt N}{(\log\ell)^2}\right)\\[6pt]
 (2,0)&\displaystyle\Omega_\varepsilon\!\left(
            \frac{N\sqrt{(\log\ell)/\ell}}{(\log\log\ell)^2}
                                                 \right).
 \end{array}
\]
In both cases the [planar cell counts](proof.md) give \(M(r)=1/(\ell r^2)\) at each chosen level. Once a fixed fraction of rows qualifies, at least \(c_\eta M(r)\) columns have at least \(c_\eta N/M(r)\) qualifying rows each, except with a prescribed small probability. The earlier-level expected rank is \(O(M(r)/(b^2-1))\), so the greedy argument applies verbatim.

For \(s=1\) use the original scales and two-dimensional bumps. Each large column has norm \(\gtrsim r\sqrt{N/M(r)}\), giving total residual norm \(\gtrsim\sqrt{N/\ell}\) per successful level. In the mean and variance estimates use \(m=O(N^{2\kappa})\), and cap occupied roots at \(C_\eta M(h)\). The mean error \(O(mNh^2)\) is \(o(\sqrt{N/\ell})\), and both variance bounds are \(O(m^2 M(h))=o(N/\ell)\). Thus the threshold in (2) becomes \(c_\eta A J\sqrt{N/\ell}\), proving the first bound by the same disclosure estimate.

For \(s=0\) take \(h=N^{-1/2}\ell^{-2/5}\) and \(J\) the largest power of two with \(b^J\le\ell^\kappa\), so \(J\asymp\log\ell\) and \(m=O(\ell^{2\kappa})\). Indeed \(N\ell r^2\ge\ell^{1/5-2\kappa}\to\infty\) even at the terminal mesh. Use only roots in even first-coordinate grid strips. Take \(f_P=r\psi((y-y_P)/r)\) where the piecewise polynomial bump is one on a fixed interior box, for instance the product of cutoffs above. The same projection checks now bound the gradient since each first derivative has weights of norm \(O(\sqrt n)\) on a chain interval. Thus the input is uniformly Lipschitz and bounded in magnitude by \(Ch\). The smooth approximation works unchanged.

Retain even dates starting in odd root strips and ending in even strips. At each level a fixed fraction of all dates satisfy this condition and land in a plateau, with probability tending to one uniformly in the level. Indeed the successive wrapped steps modulo \(2h\) in both coordinates have densities bounded below relative to uniform, and both required sets have fixed positive volume fraction there. Apply bounded martingale differences over pairs of steps. Each retained row depends only on its end root, since all inputs vanish in odd strips. Hence root independence and the disjointness of columns at each level hold as before. The norm per large column is at least \(c_\eta\sqrt N r\sqrt{N/M(r)}\), giving total residual norm \(\gtrsim N/\sqrt\ell\) on each successful level.

The squared root shift is now at most \(C N h^2\) times the number of retained rows ending in that root. Thus the expected mean error is \(O(mN^2 h^2)=o(N/\sqrt\ell)\), and both variance bounds with the occupied-root cap are \(O(m^2 M(h))=o(N^2/\ell)\). Replace the threshold in (2) by \(c_\eta A J N/\sqrt\ell\). The path disclosure estimate is unchanged with \(L=\log(2J)\), giving the stated second bound.

## Remaining gaps

The [exact upper bounds](proof.md) also apply at positive error. They exceed the lower bounds proved here by factors of order \((\log\log N)^2\) for \(s=1\) and \((\log\log\log N)^2\) for \(s=0\). These comparisons leave the positive-error minimax orders unresolved.
