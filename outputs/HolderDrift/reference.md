# Exact reference for additive-noise Euler chains

Take $h=1/N$, $r=\sqrt h$ and $X_{i+1}=X_i+h b(X_i)+r Z_i$ in three dimensions from zero. Only point evaluations of deterministic $b$ and bounds $|b|\le L$, $|b(x)-b(y)|\le H\sqrt{|x-y|}$ are used. Exactness is for ideal random draws and arithmetic. There is no correction for time discretization relative to an SDE.

## A common Gaussian component

In coordinates $w=(X_{i+1}-X_i)/r$, write $q_a(w)=\phi(w-ra)$ for standard Gaussian density $\phi$. A positive common multiple of $\phi$ fails because the shifted density ratio tends to zero in the adverse tail. Shrink its covariance. For $m=rL>0$, $e=m/\sqrt3$, $d=(1+e)m^2/(2e)$, use

$$C(w)=\phi(w)\exp(-d-e|w|^2/2),\qquad p=1-\exp(-d)(1+e)^{-3/2}.$$

Completing the square gives $\log(q_a/C)\ge d-(1+e)r^2|a|^2/(2e)\ge0$. Draw independent Bernoulli events of probability $p$ via geometric gaps. Each gap of $k$ common increments sums to $N(0,khI/(1+e))$. Split gaps at observation times by memorylessness.

## Sampling an event

Set $a=b(y)$ at the last queried point, initially zero's drift. Draw $(z,u)$ with density $\phi(z)/p$ on $0<u<1-C(w)/q_a(w)$, $w=z+ra$. For rejection, the upper endpoint is bounded by

$$\log(q_a/C)=d+e|z|^2/2+(1+e)ra\cdot(z+ra/2)
\le A+B|z|^2,$$

where $A=d+(1+e)m(m+\sqrt3)/2$, $B=e/2+(1+e)m/(2\sqrt3)$. Tilt $\phi$ by this envelope via a uniform direction and $\chi_3,\chi_5$ radii with weights $A,3B$. Draw $u$ uniformly under the envelope and reject above the endpoint.

For $v=b(x)$, $\delta=r(v-a)$, reflect $w$ to $w+(1-2z\cdot\delta/|\delta|^2)\delta$ only when $u<1-q_v(w)/q_a(w)$. This involutive isometry swaps $q_a,q_v$. It transfers precisely $(q_a-q_v)_+/p$ to $(q_v-q_a)_+/p$, giving $(q_v-C)/p$. The common component need not be reflection invariant. With $D=r\min(2L,H\sqrt{|x-y|})$, the threshold is at most $D|z|+D^2/2$. Query and refresh the anchor only below that bound. Thus every conditional transition is correct.

## Cost and reconstruction

Expected event trials total $N(A+3B)=O(\sqrt N)$ for fixed $L,H$. At most $N/k$ queries have anchor age at least $k$. At shorter ages the unconditional query probability per step is bounded by $rH\,E|Z|\sqrt M+hH^2M/2$, where $M=Lkh+\sqrt{12kh}$ bounds the expected maximum backward displacement over $k$ steps by Doob's inequality for reversed independent Gaussian innovations. Taking $k=\lceil N^{3/5}\rceil$ yields $O(N^{2/5})$ expected queries.

Full output fills each common run, given displacement $s$, by increments $s/k+r(Z_i-\bar Z)/\sqrt{1+e}$. This is the conditional Gaussian law since no event decision depends on the run interior. Full output uses $3N$ extra normals. For $L=0$ or $H=0$ use the known constant drift and ordinary Gaussian bridges.

Setup calls $b(0)$ once unless $L=0$. First setup includes local C compilation. The sampler's `last` counts online drift calls, events, trials, reflections and all generated normals and uniforms including unused batches. Run `reference_pilot.py` and `reference_full_pilot.py` after sourcing `work/env.sh` from the project root. The pilots check recovered innovations and analytic shear moments. In the shear case $X^1_t=.8t+W_t$, so the two other coordinates have complex expected drift $1.6\exp((.8i-1/2)t)$ and its mixed moment with $W_T$ for $T\ge t$ is $it$ times that expression.
