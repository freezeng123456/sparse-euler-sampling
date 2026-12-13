# Exact sampling of a clipped walk on the circle

## Claim and unit of work

Let N ≥ H ≥ 1 with N integral. Supply a fixed start on the circle of length 2π, the number H and an oracle for values of a smooth positive ψ with |ψ″| ≤ Hψ. There is no free information specific to the target. All evaluations count. Real arithmetic and independent random draws are available. We consider the full state trajectory through time one. Write

    p = 1/3,    r = √(3/N),    y = x+u r,    u uniform on {−1,+1},
    R = ψ(y)/ψ(x),     S(z) = [ψ(z+r)+ψ(z−r)]/[2ψ(z)],
    A(R,S) = min{1,R²,max{0,pR[1−p(S−1)]}},
    a(x,u) = [A(R,S(x))+A(R,S(y))]/2.

Move to y with conditional probability a and otherwise stay at x. The average exactly integrates out a random choice of endpoint. Evaluating a uses four function values. The clipping and the endpoint average preserve balance at density proportional to ψ² since A(R,S)=R²A(1/R,S). We only need the distribution of the states. The move uniforms and directions of a separate simulation need not be reproduced.

**Theorem.** The smallest worst-case expected number of value calls is of order

    min{H^(2/3), √N}.

The lower bound applies already on ψ=1 to any sampler valid on the class. The [independent analysis](REVIEW.md) proves this lower bound, including small N, and the direct-cache upper bound. Here we give the finite hierarchy and constants used in the code. This is an information bound. Writing down N positions requires at least N elementary operations.

## 1. Bounds without derivative access

Use the direct cache if N < 128 H. Otherwise ρ=r√H ≤ √(3/128). For φ=log ψ, comparison on the real lift with the same-data solution of f″=Hf gives |φ′|≤√H. Indeed the comparison solution dominates ψ on either half-line by the positive hyperbolic sine kernel for the forcing Hψ−ψ″. Its positivity forces the two initial slope bounds. Differentiating gives |φ″|≤2H.

Each ratio over distance r lies in [exp(−ρ),exp(ρ)] and has derivative bounded by 2Hr exp(ρ). Adding the two comparison inequalities bounds S by cosh ρ. Taylor's integral remainder, using |ψ″|≤Hψ and the paired comparison at every smaller radius, gives |S−1|≤cosh ρ−1. Define

    d = p(cosh ρ−1),        e = p[exp(ρ)(1+d)−1],
    L = 2pHr exp(ρ)[1+d+p exp(ρ)].

Since d<1 and p exp(ρ)(1+d)<1, the proposal is positive and below both caps. Each endpoint obeys |A−p|≤e and |∂ₓA|≤L. The same bounds hold on averaging. Here e<0.06. Neither the derivative bounds nor L require pointwise derivative queries.

## 2. A finite mixture

Choose any fixed positive scale c and set M=ceil(max{c H^(2/3),20πL}). Partition the period into M equal half-open intervals, and bisect repeatedly. At level k there are M·2^k cells of width wₖ=2π/(M·2^k). Let aₖ denote a at the center of the current cell, with the current sign. Set a₋₁=p. Choose the smallest K≥1 such that Lw_K/2≤1/(6N).

Take γ=2^(−1/3). Independently on each step draw a fresh sign and a fresh index with weights

    α₀ = 1/2,
    αₖ = (1/2−1/N)(1−γ)γ^(k−1)/(1−γ^K),      1≤k≤K,
    α* = 1/N.

Use a coin with mean q and radius ε around p as follows.

| Index | q | ε |
|---|---|---|
| 0 | p+(a₀−p)/α₀ | 2e |
| 1 to K | p+(aₖ−aₖ₋₁)/αₖ | Lwₖ₋₁/(4αₖ) |
| * | p+N(a−a_K) | 1/6 |

A child center is one quarter of its parent width from the parent center. Since Lw₀≤1/10 and α₁>0.10, the positive-level radii are below 1/4 and decrease geometrically with ratio 2^(−2/3). Every interval is contained in [1/12,7/12]. The weighted mean telescopes exactly to a. For * evaluate both transitions directly at a cost of at most eight calls. This happens once in expectation over the entire trajectory.

Every other mean depends only on a key comprising the level, cell and sign. Once resolved, store the mean. An unrevealed key can supply many independent bits before its value needs to be known.

## 3. Batches of repeated coins

For one such key prepare independent batches of sizes 1,2,4,… as needed. For a word w of length b with m successes write P_v(w)=v^m(1−v)^(b−m) and

    l(w) = min{P_(p−ε)(w), P_(p+ε)(w)}.

Concavity of log P_v implies that every admissible P_q dominates l. While a parameter is unknown, propose a word from P_p. Keep it with probability l/P_p. On failure, resolve q and repeat proposals from P_q until a word passes the test with probability 1−l/P_q. The common branch contributes exactly l. The other contributes P_q−l, since its probability is τ=1−Σl and this is also the success probability of each residual attempt. If τ=0 there is no residual branch. The expected number of proposals per opened batch is at most two, although a rare failure can be costly.

Only the number of successes has to be sampled, as each test is constant given the count. Then consume a uniformly permuted binary word one bit at a time by sampling without replacement. **Finish the opened word even after revealing its parameter.** Subsequent fresh bits of a known key can be drawn directly.

For fixed ψ imagine the entire stream of product words at every key, each with independent seeds. The next physical key uses only consumed bits and new independent sign and index draws. Every selected bit therefore has the desired conditional law given that history. The implementation never uses a hidden rejection flag or an unread count to schedule a physical visit. Treating the residual branch itself as an ordinary Bernoulli(q) draw would introduce bias. [The independent audit](results/audit.log) checks this distinction.

## 4. Total cost

The failure probability τ is the total variation distance between the endpoint product laws. For probabilities in the interval above the single-bit Hellinger affinity loss is at most Cε² by the bounded derivatives of the square roots. Product affinity is its b-th power, and Cauchy–Schwarz bounds total variation by the square root of twice the affinity loss. Hence τ≤C√b ε. This bound applies just before opening a fresh word, even on an adaptive schedule.

A key visited V times opens batches only at visits b=1,2,4,…≤V. Thus Σ√b≤√V/(1−1/√2). Sum the expected charges at the opening events, which are determined before the new seeds are used. Then apply this deterministic bound. This avoids conditioning the distribution of a word on the final number of visits.

At the base level use the stronger cap of one resolution per key, for at most 2M keys. For k≥1 let Tₖ count the visits at that level. Cauchy–Schwarz over keys and Jensen over randomness give the following expected number of resolutions at level k.

    C εₖ E Σ_keys √V ≤ C εₖ √(2M·2^k E Tₖ)
                      = C εₖ √(2M·2^k N αₖ)
                      ≤ C H M^(−1/2) 2^(−k/3).

The last inequality uses L≤CH/√N and the stated geometric weights. Resolving one mean costs at most eight calls. Summing over levels gives O(1+M+H/√M)=O(H^(2/3)), since N≥128H. Constants depend on the chosen fixed c.

Direct caching on lifted integer sites has expected cost O(√N) for N≥H by the [discounted crossing argument](REVIEW.md#2-direct-caching-in-the-moderate-step-regime). Choose it if √N≤H^(2/3) or N<128H. In the latter case √N≤√128 H^(2/3). Together with the [lower proof](REVIEW.md#3-a-standalone-lower-proof-for-sampling-in-law), this proves the theorem.

## 5. Context and scope

The motivating questions come from [He, Hui, Sheng, Su and Zhou on parabolic equations](https://arxiv.org/abs/2610.23341) and [Fang, Wang, Zeng and Zhou on sampling from values](https://arxiv.org/abs/2611.19909). The common-mass test is closely related to [maximal coupling by rejection](https://arxiv.org/abs/1708.03625) and [couplings of Metropolis–Hastings updates](https://proceedings.mlr.press/v130/wang21d.html). The level choice, reuse on adaptively visited cells and query analysis concern this particular state-law problem. We make no priority claim.

The theorem concerns exact arithmetic for a discrete process. The limiting diffusion, a prescribed stream of input uniforms and an oracle that mandates an endpoint evaluation at every visit are separate targets. For H much larger than N the smoothness bound can allow linear query cost, as shown in the [extreme example](REVIEW.md#4-why-arbitrary-curvature-changes-the-answer).
