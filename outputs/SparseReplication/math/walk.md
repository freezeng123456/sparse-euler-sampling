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

