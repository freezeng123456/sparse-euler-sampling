# A point-query obstruction for state-dependent covariance

## Result and scope

Let the initial state be zero, the horizon be one and the drift be zero. Even in dimension two with smooth covariance
\(A(x)=\operatorname{diag}(a(x),1)\), \(1\le a\le4\), no algorithm with only point access can sample one endpoint to worst-case total variation error 0.03 in uniformly bounded expected queries. For the \(N\)-step Euler chain the worst-case expected cost is \(\Omega(\log\log N)\). For the continuous SDE the supremum over fields is infinite. These are separate target laws. Either lower bound applies to a sampler for several dates by marginalization.

At each query the algorithm chooses any real point adaptively and gets the exact covariance, its principal square root and, if desired, all local derivatives. Computation, random numbers and knowledge of the distribution used below are free. The field is fixed throughout the run. There is no field description, orientation, scale, integral, neighborhood or other nonlocal oracle. The continuous claim concerns uniform cost, leaving open algorithms with finite but field-dependent cost. The Euler claim is asymptotic and does not preclude sublinear savings.

## Two families of hard inputs

Use a size parameter \(M\) tending to infinity. For Euler take \(M\le N\), in particular \(M=N\). For the SDE it just indexes inputs. Independently draw

* \(W=2^{-j}\) uniformly over exponents \(\lceil(\log_2 M)/8\rceil\le j\le\lfloor(\log_2 M)/4\rfloor\), with \(K\asymp\log M\) choices,
* a unit vector \(\theta\) with angle uniform on the arc of radius 0.1 radians about \(e_1\) for family 1 or about \(e_2\) for family 2,
* a shift \(U\) uniform on \([0,W)\) given \(W\), and independent fair slab labels \(B_k\in\{1,4\}\) for \(k\in\mathbb Z\).

Let \(b_0(y)=B_k\) on \([U+kW,U+(k+1)W)\). Convolve with a fixed nonnegative smooth unit-mass mollifier supported on \([-\tau W,\tau W]\) after rescaling, \(\tau=M^{-1}\), to get \(b\). Set \(a(x)=b(\theta\cdot x)\). Each field is smooth with bounded derivatives of every order, and the square root is globally Lipschitz for each field. The Lipschitz constants need not be uniform.

## Why the endpoint laws separate

Write \(Y_t=\theta\cdot X_t\). Use Brownian interpolation of Euler with \(s(t)=\lfloor Nt\rfloor/N\), or \(s(t)=t\) for the continuous law. In both cases
\[
 dX_t=\operatorname{diag}(\sqrt{b(Y_{s(t)})},1)\,dB_t^{\rm Br},
 \qquad d\langle Y\rangle_t=v(Y_{s(t)})\,dt,
 \quad v(y)=1+u(b(y)-1),\quad u=\theta_1^2 .
\]
Here \(B^{\rm Br}\) is independent standard two-dimensional Brownian motion. Define
\[
 c=c(u)=\frac{\mathbb E[B_k/(1+u(B_k-1))]}{\mathbb E[1/(1+u(B_k-1))]}
 =1+\frac{3}{2+3u},
 \qquad V=\langle X^1\rangle_1=\int_0^1 b(Y_{s(t)})\,dt .
\]
We prove \(\mathbb E|V-c|=O(M^{-1/32})\) over fields and paths, uniformly in angle and width. This suffices for a lower bound on mixtures. No uniform homogenization claim for individual fields is needed.

Define \(g(0)=g'(0)=0\) and \(g''=2(b-c)/v\). With \(R\ge1\), the primitive obeys
\[
 D^2:=\mathbb E\sup_{|y|\le R}|g'(y)|^2
 \le C\{RW+W^2+(R+W)^2\tau^2\}.
\]
Indeed, with \(b_0\) replacing \(b\) in both numerator and denominator, each full slab contributes an independent centered bounded increment of size at most \(CW\). Apply the \(L^2\) martingale maximal inequality separately on each side of zero, allowing two partial slabs. Smoothing changes a bounded integrand on a set of length at most \(C(R+W)\tau\).

Stop at \(H=1\wedge\inf\{t:|Y_t|\ge R\}\). Itô's formula and the isometry give
\[
 \mathbb E\left|\int_0^H v(Y_{s(t)})\frac{b(Y_t)-c}{v(Y_t)}\,dt\right|
 \le (R+2)D .
\]
The integrand equals \(b(Y_{s(t)})-c\) for the SDE. For Euler it also agrees whenever \(|Y_t-Y_{s(t)}|\le\delta\) and \(Y_t\) is farther than \(\delta+\tau W\) from every slab boundary. The expected measure of the first failure event is at most \(4/(N\delta^2)\) by the isometry. For the second, condition on the field. Tanaka's formula gives \(\mathbb E L_H^z=\mathbb E|Y_H-z|-|z|\le 2\). By the occupation formula and \(d\langle Y\rangle_t\ge dt\), expected time in the boundary strips before stopping is at most \(C(R/W+1)(\delta+\tau W)\) when \(\delta\le W\). No density bound at a grid point is used. Both integrands are bounded, and \(\Pr(H<1)\le4/R^2\). Thus
\[
 \mathbb E|V-c|\le C\left((R+2)D+R^{-2}+(N\delta^2)^{-1}+(R/W+1)(\delta+\tau W)\right),
\]
with the last two terms omitted for the SDE. Taking \(R=M^{1/64}\) and \(\delta=M^{-3/8}\) proves the claimed rate.

Conditional on the field, \(\mathbb E\exp(iX^1_1+V/2)=1\) by the exponential martingale identity, with modulus at most \(e^2\). Consequently
\[
 \left|\mathbb E\cos X^1_1-\mathbb E e^{-c/2}\right|
 \le \tfrac12 e^{3/2}\mathbb E|V-c|.
\]
No conditional Gaussian assumption given \(V\) is involved. In family 1, \(u\ge0.99\), while in family 2, \(u\le0.01\). For the test \(F(x)=(1+\cos x_1)/2\) in \([0,1]\), family 1 exceeds family 2 in expectation by at least
\[
 \tfrac12\left(e^{-(1+3/4.97)/2}-e^{-(1+3/2.03)/2}\right)-o(1)
 >0.079-o(1).
\]

## Why adaptive queries cannot tell the families apart

Fix the algorithm's random tape and cap its queries at \(q\). On replies from flat slabs it has a binary tree, even with derivatives. The tree has at most \(q2^q\) ancestor–descendant pairs of query points. For \(L=K\), discard widths for which any nonzero pair distance \(d\) lies in \([W/L,LW]\). This costs probability at most
\[
 q2^q (2\log_2 L+2)/K .
\]
Using all branches here is essential because earlier replies can reveal scale.

For a remaining width, simulate a common ideal transcript, assigning the same fair bit to points at distance \(<W/L\) and independent bits to different groups. Along any realized path this is an equivalence relation by the triangle inequality and exclusion of intermediate distances. The ideal path depends on the width, tape and ideal bits but is independent of angle and shift.

Conditional on this path and width, any close pair falls on opposite sides of a slab boundary with probability at most \(1/L\) by the uniform shift. For a far pair with displacement \(z\), sharing a slab requires \(|\theta\cdot z|<W\), of probability at most \(C/L\) by the bounded angular density on either arc. Each query hits a smoothing strip with probability at most \(2\tau\). Thus with failure probability at most \(Cq^2/L+2q\tau\), the true slab partition on the ideal path agrees with its groups and all responses are flat. To realize the coupling, on first visiting a real slab assign its label lazily using the corresponding fresh ideal bit while the partitions agree. If a mismatch happens, continue the real oracle with its stored labels and independent fresh bits as needed. Up to that failure the coupled paths coincide. This preserves the real field law even for adaptive queries.

The two capped output laws therefore differ in total variation by at most
\[
 C\left[q2^q(1+\log L)/K+q^2/L+q\tau\right]=o(1)
\]
for \(q=\lfloor\tfrac12\log_2 K\rfloor\). This holds after averaging over the random tape.

If the untruncated algorithm has worst-case expected cost \(m\), replacing its output by zero when it exceeds the cap changes each mixture by at most \(m/q\) in total variation. Worst-case output error \(\eta\) transfers to the mixtures. The bounded test now requires
\[
 0.079-o(1)\le 2\eta+2m/q+o(1).
\]
For \(\eta\le0.03\) this proves the result. A failure flag can be included in the output space and counted in the error.

## Implication for extensions

The obstruction is spatial scale and anisotropy hidden from point queries. Allowing arbitrary local derivatives does not resolve it. Even a common announced Lipschitz bound \(\Lambda\) tending to infinity can be accommodated by taking \(M\le\min\{N,(\Lambda/C)^{4/5}\}\), since the construction has gradient at most \(CM^{5/4}\). The same substitution works without the Euler constraint for the SDE. This leaves open uniform costs for a fixed quantitative regularity class or an appropriate structural or nonlocal oracle. It does not establish which such assumption is sufficient. In particular it gives no lower bound for a fixed known field, for scalar isotropic covariance, or for a solver supplied the layered direction and scale.
