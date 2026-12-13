# Held-out Euler drift in dimension three

Use only point evaluations and the bounds \(L=1,\ H=4\) in sampling.
All norms are Euclidean. For \(r=|x|>0,\ u=x/r\), define
\[
 A(u_1,u_2,u_3)=(-u_2,7u_3/8,3u_1/4),\quad F(u)=u\times Au,
 \qquad b(x)=\sqrt{\frac{4r}{\sqrt{1+16r^2}}}\,F(u).
\]
Set \(b(0)=0\). The oracle evaluates the same expression with rescaled
coordinates. Since \(\|A\|=1\), \(|F|\le1\) on the sphere. The radial
factor increases to one and \(F(e_2)=e_3\), so \(L=1\) is sharp. Along
this ray the speed is asymptotic to \(2\sqrt r\) at zero, excluding every
Hölder exponent greater than \(1/2\).

## Global Hölder bound

The map \(P(x)=x/\sqrt{1+16|x|^2}\) is nonexpansive. Its derivative
has tangential eigenvalues \((1+16r^2)^{-1/2}\) and radial eigenvalue
\((1+16r^2)^{-3/2}\). Write \(b=2B\circ P\) with
\(B(ru)=\sqrt r F(u)\). For unit \(u,v\), bilinearity gives
\(|F(u)-F(v)|\le 2\min(1,d)\), \(d=|u-v|\).
For \(r\ge s\ge0,\ r>0\), put \(p=\sqrt{s/r}\) and
\(D=|u-p^2v|=\sqrt{(1-p^2)^2+p^2d^2}\). Then
\[
 \frac{|B(ru)-B(sv)|^2}{r}
 \le (1-p+2p\min(1,d))^2
 \le (1-p)^2+4pd \le 4D.
\]
The middle bound uses \(\min(1,d)^2\le\min(1,d)\).
For the last bound use
\((D-pd)(D+pd)=(1-p^2)^2\) and \(D+pd\le(1+p)^2\).
The case \(D=0\) is immediate. Thus \([B]_{1/2}\le2\) and
\([b]_{1/2}\le4\).

## Coupling and checks

Tangency gives \(x\cdot b(x)=0\). If \(b\) were a gradient its potential
would be constant on every ray and therefore constant by continuity at
the origin. No nonzero scalar projection of \(b\) is invariant along any
nonzero direction \(w\). Indeed, invariance would make it equal everywhere
to its limit along \(x+tw\) as \(t\to+\infty\), independent of \(x\).
At zero it vanishes, whereas the values on the three coordinate axes
span all of \(\mathbb R^3\). This rules out any proper autonomous linear
projection of the dynamics. There is no axial rotation symmetry either.
Such a symmetry must preserve the unique real eigenline of \(A\) (the
nonzero zeros of \(b\)) and fix the spherical mean of \(F\),
\((-7/8,-3/4,1)/3\), which does not lie on that line.

For isotropic unit diffusion, \(X_0=0,\ t=M\Delta\), conditioning one
Euler increment at a time gives
\[
 \mathbb E|X_M|^2=3t+\Delta^2\sum_{i=0}^{M-1}\mathbb E|b(X_i)|^2
 \in [3t,3t+(M-1)\Delta^2].
\]
There is also a directional test. Put \(k=(21/32)^{1/3}\) and
\(a=(-1,-k,8k^2/7)\). Then \(Aa=-ka\), and the other two eigenvalues
are nonreal since the characteristic polynomial is \(z^3+21/32\).
If \(u\) is off this line, \(a\cdot F(u)\ne0\). Otherwise \(Au\)
would lie in \(\mathrm{span}(a,u)\), giving a real invariant plane
containing the eigenline and hence a second real eigenvalue counted
with multiplicity. The punctured sphere is connected and the sign at
\(e_1\) is positive. Thus \(\mathbb E[a\cdot X_M]>0\) whenever \(M\ge2\)
since each positive-time iterate has a density. A centered Gaussian
would miss this signal. These checks concern the mathematical law and
do not certify a finite sample on their own.
