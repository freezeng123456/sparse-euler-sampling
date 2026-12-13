# Two held-out shear fields

Only `b(x)`, `L` and `H` are for the sampler. The rows \((D,a^T)\) given by `drivers` and `axis` form an orthogonal matrix in each case. The integer rows in the code have pairwise inner products zero and squared lengths \(46^2\) or \(78^2\), respectively. Hence \(b(x)=a f(Dx)\) inherits the Euclidean bounds of the scalar speed. Neither speed is constant, as one sees by comparing the origin and infinity. Each tends to a constant at infinity, which rules out any nonzero period in the driver plane. Both fields are invariant along the output axis, as any such shear must be. A rectangle with opposite axial edges at two different speeds has nonzero circulation, ruling out a gradient representation.

## Bounds

1. The first speed combines two signed clipped square roots of distances from circles. The map \(C(u)=\operatorname{sgn}(u)\min(1,\sqrt{|u|})\) satisfies \(|C(u)-C(v)|\le\sqrt{2|u-v|}\) by the square-root inequality on each half-line, Cauchy–Schwarz across zero and nonexpansive clipping. Each distance to a center is 1-Lipschitz. This gives
   \[
   |f|\le .40+.92+.61=1.93<1.931,\qquad
   [f]_{1/2}\le .92\sqrt{2/.34}+.61\sqrt{2/.42}<3.57.
   \]
   The two zero-level circles intersect. At any ordinary point on the first circle away from the second cusp and its clipping boundaries, a displacement along the first normal gives a square-root change plus \(O(|h|)\). No higher Hölder exponent works globally.

2. The second speed is \(.46+.56 E S\), with \(E(y)=\exp(-|y-c|^2/(2s^2))\), \(c=(.20,-.35)\), \(s=2.5\). The sum \(S\) has nine sine terms of amplitudes \(2^{-j}\), wavevector norms \(1.5\,4^j\) and distinct directions as recorded in the code. Thus \(|S|\le 2-2^{-8}\) and \(|f|\le 1.5778125<1.58\). For \(t=1.5|y-y'|>0\), choose the integer \(n\) with \(4^n t\le2<4^{n+1}t\). Extending nonnegative bounds to all integer scales gives
   \[
   |\Delta S|\le\sum_{j\in\mathbb Z}2^{-j}\min(2,4^jt)
   =2^{n+1}t+2^{1-n}\le3\sqrt{2t}.
   \]
   The last bound maximizes \(2(w+1/w)\) on \(1/\sqrt2\le w=2^n\sqrt t\le\sqrt2\). Since \(|\Delta E|\le\min(1,e^{-1/2}|y-y'|/s)\), the product satisfies \([f]_{1/2}\le.56(3\sqrt3+2\sqrt{e^{-1/2}/s})<3.47\). This finite sum is smooth, with a factor of 65,536 between extreme frequencies.

## Independent checks for unit diffusion

For each observed interval of length \(h\) with \(m\) Euler steps, write \(Y=DX\) and \(Z=a^TX\). Then \(Y\) is planar Brownian motion. Given the full driver path,
\[
\Delta Z=\sqrt h\,G+h\overline f,\qquad
\overline f=m^{-1}\sum_{i=0}^{m-1} f(Y_{ih/m}),
\]
where time is measured locally and \(G\) is a fresh independent standard normal. Different intervals are conditionally independent. For the continuous SDE replace the average by its time integral divided by \(h\).

Given only the interval endpoints \(u,v\) of the driver, sample \(r\) uniformly from \(0,1/m,\ldots,(m-1)/m\) or from \([0,1]\) for the continuous target. Sample
\(B=(1-r)u+rv+\sqrt{hr(1-r)}\,G_2\), with fresh planar standard normal \(G_2\). Then \(\Delta Z-hf(B)\) has zero conditional mean. Multiply by any bounded function of the observed driver skeleton to test dependence. Average several independent such controls to reduce noise. Tests using multiple dates should compute standard errors across independent paths.

For a conditional characteristic function at frequency \(q\), use \(K\sim\mathrm{Pois}(\lambda)\), \(\lambda>0\), and \(K\) independent uniform time indices **on one shared driver bridge**, preserving duplicates. Sorted bridge times can be sampled successively by the same interpolation formula with updated left endpoint. An unbiased reference is
\[
 e^{-q^2 h/2}\prod_{j=1}^K (1+\mathrm i qh f(B_j)/\lambda).
\]
Indeed, conditional on the whole bridge, averaging over indices and the Poisson count produces \(e^{-q^2 h/2+\mathrm i qh\overline f}\). Its second moment in modulus is bounded by \(e^{-q^2h+(qhL)^2/\lambda}\). Products over independent interval bridges give joint tests. The diagnostics exploit the disclosed shear structure and should be charged separately from black-box simulation.
