# Doubling an unknown probability

[factory.py](factory.py) implements a linear Bernoulli factory using a bounded-interval random walk and the staged change of multiplier in [Huber's linear-factory approach](https://arxiv.org/abs/1308.1562). See also [Huber's subsequent work on small means](https://arxiv.org/abs/1507.00843). The linear order and the idea of changing the multiplier are established. The specific thresholds, implementation and estimates used here are given below so that calls from the diffusion sampler can be checked independently.

## Interface and guarantee

```python
from factory import double_coin

result = double_coin(flip, eps, rng)
```

The zero-argument callable `flip` supplies fresh independent Bernoulli$(p)$ outcomes, with unknown $p$ satisfying $2p\le1-\epsilon$. The known number `eps` is in $(0,1/2]$ and `rng` is a NumPy random generator. The output is a Python boolean with success probability exactly $2p$ in the independent-randomness model. Both $p=0$ and $2p=1-\epsilon$ are included. For the number $F$ of input flips,
$$
 \mathbb E F < 17/\epsilon.
$$
Expected arithmetic work and expected random-byte consumption are $O(1/\epsilon)$ in the unit-cost model. The procedure imposes no maximum number of trials. A deterministic truncation would generally change the law.

The guarantee holds conditionally on a previously sampled environment if the gap is then valid and the future inputs are independent Bernoulli draws of the same conditional mean. A random gap therefore costs at most $17\,\mathbb E[1/\epsilon]$ input flips on average. Input randomness must be fresh even after a failed test. Using disjoint draws from the same ideal random source is sufficient.

## 1. Walk and change of scale

At stage $j\ge0$ define
$$
 \delta_j=2^{-j}\epsilon,\qquad
 C_j=2\frac{1-\delta_j}{1-\epsilon},\qquad
 r_j=C_jp\le1-\delta_j,\qquad
 k_j=2^j\lceil 6/\epsilon\rceil .
$$
Start at stage zero and counter $i=1$. At fixed stage write $C,r,k$ for its parameters. While $0<i<k$, draw a known coin of probability $C/(1+C)$.

* If that coin fails, increase $i$ by one.
* If it succeeds, call `flip()`. Decrease $i$ by one on success. On failure leave $i$ unchanged.

Reaching zero returns true. At $i=k$ draw up to $k$ independent known coins of probability
$$
 b_j=C_j/C_{j+1}=\frac{1-\delta_j}{1-\delta_j/2}.
$$
The first failure returns false. If all succeed, advance one stage with $i$ unchanged. Thus every stage after the first starts at half its upper boundary.

The conditional probabilities of a down, up or unchanged counter in the interior are $r/(1+C)$, $1/(1+C)$ and $(C-r)/(1+C)$, respectively. Hence $r^i$ has unchanged conditional mean, interpreting $0^0=1$ at success. The same is true at the upper boundary since $b_j^k r_{j+1}^k=r_j^k$. At fixed stage the walk exits almost surely and has finite mean duration, for example by a uniform positive chance of $k$ successive up choices. Furthermore
$$
 b_j^{k_j}\le \exp(-k_j\delta_j/2)\le e^{-3}
$$
by integrating $1/(1-x)$ from $\delta_j/2$ to $\delta_j$. Thus the probability of reaching infinitely many stages is zero. The bounded martingale, continued as the final answer after termination, has limiting expectation $r_0^1=2p$. This proves exactness.

## 2. Work bound

At a fixed stage entered at $i$, the probability of exiting at $k$ follows from the same martingale stopped on the boundary,
$$
 u=\frac{1-r^i}{1-r^k}.
$$
The mean counter displacement per interior iteration is $(1-r)/(1+C)$. Thus the expected numbers of iterations and input calls during this stage are respectively
$$
 \frac{1+C}{1-r}(ku-i),\qquad \frac{C}{1-r}(ku-i).
$$
The second identity uses the known-coin probability at each iteration conditional on reaching it. No independence between the number of iterations and the actual flips is assumed.

Let $D=1-r_0\ge\epsilon$. At the first stage $u_0=D/(1-r_0^{k_0})\le D/(1-e^{-6})$, so its expected input count is at most $2k_0/(1-e^{-6})$. Stage $j\ge1$ is reached with probability at most $u_0 e^{-3j}$. On entry $ku-i\le k_j/2$, $C_j\le4$, and
$$
 1-r_j=\delta_j+(D-\epsilon)\frac{1-\delta_j}{1-\epsilon}
 \ge 2^{-j} D .
$$
Consequently
$$
 \mathbb E F\le
 \frac{2k_0}{1-e^{-6}}\sum_{j\ge0}(4e^{-3})^j
 < \frac{17}{\epsilon},
$$
using $k_0\le6.5/\epsilon$. The expected number of interior iterations is at most $1.5\,\mathbb E F$, since $C_j\ge2$. The expected number of extra known-coin tests at the boundaries is at most $k_0/(1-2e^{-3})$. This proves the claimed work order.

For comparison, any exact doubling factory with finite expected calls over the promised interval has expected count at least $(1+\epsilon)/\epsilon$ at $p=(1-\epsilon)/2$. Indeed, for any $0<q<p$ the relative entropy of the output laws is at most that of the transcript. With $\operatorname{kl}$ the Bernoulli relative entropy, this gives
$$
 \operatorname{kl}(2p,2q)\le\mathbb E_p F\,\operatorname{kl}(p,q).
$$
One may condition on all auxiliary randomness, whose distribution is unchanged, and sum log likelihood ratios only at calls actually reached. Each such ratio has conditional mean $\operatorname{kl}(p,q)$, and the fixed two possible log ratios are bounded. Applying data processing to the output and letting $q$ increase to $p$ gives $2(1-p)/(1-2p)=(1+\epsilon)/\epsilon$. The inverse-margin order is therefore necessary at the upper endpoint.

## 3. Exact comparisons and checks

For $\epsilon=a/b$ the implementation tracks $d=2^j b$ and $v=2^j(b-a)$. Put $u=2(d-a)$. The two known coins have exact probabilities $u/(u+v)$ and $u/(2d-a)$. A rational threshold is compared digit by digit to a uniform variate in base 256. The next threshold digit and remainder are obtained by integer division after multiplying the current numerator by 256. A tie with nonzero remainder advances to the next digit. A terminating tie fails because the sampled number is at least the threshold. Under independent uniform bytes the expected digit count is at most $256/255$ per comparison. The implementation buffers 64 bytes at a time, discarding at most 63 unused bytes on return. It forms no large powers of probabilities in the sampler.

This exactness statement assumes ideal independent random bytes and exact input coins. A seeded NumPy generator supplies pseudorandom bytes for reproducible tests. Integer operations use arbitrary precision. The stated arithmetic count treats each such operation as one. Bit lengths grow with the representation of the supplied gap and with the stage. A floating-point `eps` is interpreted as the represented binary rational, so round a computed lower margin conservatively. An invalid promise on the unknown $p$ cannot be detected from a finite sample.

Run `python3 -B factory.py` to reproduce [factory.log](results/factory.log). Four levels of exact stage accounting for each of 12 inputs verify partial success mass plus the residual success mass, survival estimates and work bounds. Tests also exercise long ties and invalid gap inputs. Seeded runs include zero probabilities, the tight upper endpoint, and gaps as small as $1/2048$. With a very small gap a short run may see no rare failures, and observed work can be far below its mean. The proof supplies the guarantee.
