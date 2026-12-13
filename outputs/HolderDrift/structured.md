# Exact sparse Euler sampling with a certified shear frame

The frozen implementation is `structured.py`, SHA-256
`63be71eaf3e1b7df9fa9b337c63d42e91c239df2c69366127f2e1398b1983d35`.
No held-out problem files were read during construction or testing.

## Access and scope

The target is the joint law at steps $jN/16$, $j=1,\ldots,16$, of
$X_{i+1}=X_i+b(X_i)/N+Z_i/\sqrt N$, starting at zero with independent
standard normal triples. In addition to point access to $b$, a norm bound $L$
and Hölder bound $H$, the sampler receives two orthonormal rows $D$ and a
unit vector $a$ perpendicular to both, with the promise
$b(x)=a f(Dx)$. The frame and promise are extra information. Finite spot
checks cannot certify the promise. The sampler queries $f(y)=a^T b(D^T y)$.
Only the shortcut for $H=0$ uses regularity. The main method works for any
bounded measurable shear. Exactness refers to the Euler law in ideal
arithmetic with exact random draws. Floating point and pseudorandomness are
implementation approximations. There is no claim about Euler bias for an SDE.

## Conditional law and proposal

Over a block of $k$ steps let $r=\sqrt{k/N}$ and $m=rL$. The two drivers
$Y=DX$ are autonomous Brownian coordinates. Generate their end value by
adding $r$ times a standard normal pair. Given the full driver path, the
standardized increment $z$ of $a^T X$ is normal with variance 1 and mean
$\mu=r k^{-1}\sum_{i=0}^{k-1}f(Y_i)$, using block-local indices.
Only the endpoints of $Y$ are fixed during rejection.

With $\phi$ the standard normal density, propose from $g/C$ where
$$g(z)=\phi(z)\exp\{m^2/2+m(|z|-m)_+\},\qquad
 C=1+e^{m^2/2}\operatorname{erf}(m/\sqrt2).$$
Outside the central interval the density $g$ is a normal shifted outward
by $m$ on each half-line, with total mass 1. Generate this part by adding
$m\,\operatorname{sign}(W)$ to a standard normal $W$. The central mass
$C-1$ has the truncated standard normal law, drawn by uniform rejection.

Write $t=|z|$, $s=\operatorname{sign}(z)$ (take $s=1$ at zero). The penalty
for acceptance is
$$R=\log\frac{g(z)}{\phi(z-\mu)}
=(t-m)_+(m-s\mu)+\frac{m^2-2\min(m,t)s\mu+\mu^2}{2}.$$
A coin $A$ has probability $p=(1-s\mu/m)/2$ conditional on the path.
Draw it by choosing a uniform left grid index $i$ and returning true with
probability $(1-s f(Y_i)/L)/2$. For each event of a Poisson process of
rate $\lambda=m(\max(m,t)+t)$ over a unit interval, use fresh coins.

* If $t\ge m$, reject on a true first coin and either an independent
  success of probability $1-m/t$ or a true second coin. The probability
  is $p(1-m/t+(m/t)p)=R/\lambda$.
* If $t<m$, reject on two true coins, or on two false coins with
  independent probability $(m-t)/(m+t)$. This gives
  $p^2+(1-p)^2(m-t)/(m+t)=R/\lambda$.

Short-circuit these tests. The probability of no rejection is $e^{-R}$.
Each trial therefore has accepted density $\phi(z-\mu)/C$ for every fixed
bridge. Its mass $1/C$ is independent of that bridge. Averaging over fresh
bridges at each attempt gives the required conditional mixture. A bridge
is generated only at queried indices. Given adjacent revealed values at
$u<i<v$, interpolate at fraction $q=(i-u)/(v-u)$ and add a normal pair
with component variance $q(v-i)/N$. Repeated indices reuse the same drift
value with fresh coin randomness. Disjoint block bridges and axial noise
are independent given the driver endpoints, so summing increments and
rotating back gives the joint output law.

The same argument also gives a direct sparse SDE sampler for a certified
shear. On a block of length $h$, set $r=\sqrt h$, replace the left-grid
average by $h^{-1}\int_0^h f(Y_u)\,du$, and query independent continuous
uniform times using Brownian bridges in physical time. Conditional on the
driver, the axial equation is simply the time integral plus independent
Brownian noise. A continuous-time uniform coin has exactly the required
conditional mean, even for bounded measurable $f$. The frozen code and
pilot target the discrete Euler law only.

## Cost

A block normally spans one observation interval. If $L>4$, split at
$\max(1,\lfloor N/L^2\rfloor)$ steps and keep any final remainder. A
one-step block is direct Euler. Other blocks have $m\le1$. The expected
number of proposals is $C$. With at most two drift calls per event and
early rejection, expected calls per block are bounded by
$2\int g(z)\lambda(z)\,dz=O(m)$ for $0<m\le1$. Hence for fixed $L$ the
expected cost stays bounded as $N$ grows. At $L=0$ use Brownian motion,
and at $H=0<L$ query once per draw for the constant drift.

`setup(b,L,H,N,drivers,axis)` records elapsed setup seconds and zero drift
calls. `draw(seed)` returns a $(16,3)$ NumPy array. `last` counts scalar
normal and uniform variates requested from NumPy, drift calls, proposals
and Poisson events. Arrival spacings use inverse exponentials. A 53-bit
uniform integer is reduced modulo $k$ after rejecting an incomplete group.
Every rejected draw and every terminal spacing is counted. The counts
refer to requested variates, excluding internal random bits used by NumPy.

## Development pilot

Take the three rows of the frame to be $(2,2,-1)/3$, $(-1,2,2)/3$,
$(2,-1,2)/3$ in order. Write $d=(0.6,-0.8)D$,
$b(x)=1.7 a\sin(0.7+2dx)$, $L=1.7$, $H=3.4$, $N=2^{36}$.
For $U=dX_t$, $V=a^T X_t$ at each observation time, the four exact
means for $U,U^2,V,UV$ are
$$0,\qquad t,\qquad 1.7\sin(0.7)A,\qquad 3.4\cos(0.7)B,$$
where $A=N^{-1}\sum_{i<Nt}e^{-2i/N}$ and
$B=N^{-1}\sum_{i<Nt}(i/N)e^{-2i/N}$. These follow by differentiating
the Gaussian characteristic function. For reproduction, use
$A=(1-e^{-2t})/[N(1-e^{-2/N})]$ and
$B=A[1/(N\operatorname{expm1}(2/N))-t/\operatorname{expm1}(2t)]$.

With `work/env.sh` sourced, seeds 100000 through 116383 inclusive gave
maximum absolute studentized error 2.6695 across 64 marginal checks.
Mean trials were 21.7360 against $16C=21.7644$. Mean events, drift calls,
normals and uniforms were 14.3812, 17.4475, 82.8604 and 105.2823.
Setup took 81.5 microseconds. The Python loop including storing paths
and counts averaged 228.8 microseconds per draw on the development host.
These are smoke checks. They do not establish an unrestricted-oracle
comparison or replace the proof.
