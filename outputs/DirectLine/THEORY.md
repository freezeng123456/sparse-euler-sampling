# A value-only diffusion sampler with linear expected work

## 1. Statement

On the circle of circumference 2π consider dX=dB+φ′(X) dt with φ=log ψ and a fixed start. The function ψ is smooth and positive. Give the algorithm a bound H≥1 with |ψ″|≤Hψ, an integer N≥1, and an oracle returning exact point values of ψ. There is no target-dependent advice. The desired output is the joint sample at times i/N, i=1,…,N, with all internal randomization at the sampler's discretion.

**Theorem.** The algorithm below is exact in real arithmetic. It uses O(H^(2/3)) expected point evaluations including initialization, and O(N+H) expected work. Work counts exact elementary arithmetic, elementary functions, random draws and indexed memory access. The proof does not bound bit complexity.

The method samples an endpoint from a heat kernel series and repeats. A biased single-bit test would bias all subsequent observations. We first construct an unbiased **signed** estimate of the desired density ratio, then use an exact linear Bernoulli factory to obtain a valid acceptance probability. Repeated drift queries use some common random bits from the same spatial cell, with the correct independence in the observable history. The trajectory contains no time discretization error.

## 2. Short intervals and an acceptance margin

Use S=N ceil(64H/N) equal blocks and retain every S/N-th endpoint. Put q=H/S≤1/64. During a block started at x, lift to the line and rescale space by √S and time by S. Write

    Φ(y)=φ(x+y/√S),    β(y)=Φ′(y),    V=(Φ″+β²)/2.

Then |β|≤1/8, |Φ″|≤2q and |V|≤q/2. For the first bound restrict ψ to the lift. The solution of f″=Hf with matching value and slope dominates ψ on both half-lines by the positive hyperbolic sine kernel for Hψ−ψ″. Its positivity forces |ψ′|≤√H ψ. Differentiation gives the other bounds.

Write g_s for the ordinary normal density with mean 0 and variance s. Let P(z) be the unit-time density of the lifted scaled diffusion starting at 0. A proposal is Z of density g_λ with λ=3/2. The bounded-drift change of measure and Itô's formula give

    P(z) = g₁(z) exp(Φ(z)−Φ(0)) E_bridge exp(−∫₀¹ V(W_s) ds),

where W is a unit Brownian bridge from 0 to z. This equation is used only for a lower bound. In particular

    P(z)/g_λ(z) ≥ L(z) = √λ exp(−z²/6−|z|/8−1/128).              (1)

The direction of this inequality matters. It keeps the doubled input probability below one even at large displacements.

## 3. One signed density estimate

Suppose first that a subroutine gives independent signs σ with conditional mean β(y)/ρ at requested points y, with ρ=1/4. Section 5 constructs the subroutine. The following steps generate Y for a fixed z.

1. Draw k≥0 with probability 2^(−k−1). Draw k+1 time gaps Δ₀,…,Δₖ of total 1 by a Dirichlet law with parameters 1,1/2,…,1/2. For k=0 the only gap is one.
2. At the resulting insertion times draw a variance-rate λ Gaussian bridge from 0 to z. Let wᵢ be its increments, vᵢ=wᵢ/√Δᵢ and yᵢ the position at the start of edge i.
3. Draw signs at y₁,…,yₖ. Return

    Y = 2√λ (2ρ√(πλ))^k / Γ(1+k/2)
        · exp(−Σᵢ vᵢ²/6) ∏_{i=1}^k (vᵢ σᵢ).                     (2)

For a direct bridge draw let rᵢ=√Δᵢ and draw a vector U of k+1 independent standard normals. Take v=r z+√λ (U−r⟨r,U⟩). This gives the stated conditional Gaussian and fixes the total displacement exactly. Generate r by normalizing a vector with first entry √(2E), E mean-one exponential, and remaining entries absolute standard normals.

**Mean.** If G_s denotes heat evolution and P_s drifted evolution, Itô's formula applied to a backward heat solution gives P_t=G_t+∫₀ᵗ P_s β∂G_(t−s) ds. Iterating yields the ordered-time density term

    g_Δ₀(w₀) ∏_{i=1}^k [β(yᵢ) (wᵢ/Δᵢ) g_Δᵢ(wᵢ)].

The positive displacement factor comes from differentiation in the starting point. The remainder on bounded smooth tests tends to zero by the L¹ derivative bound C/√s and the simplex integral π^(k/2)/Γ(1+k/2). The density expansion converges absolutely by the envelope below. The bridge position density is ∏g_(λΔᵢ)(wᵢ)/g_λ(z). The Dirichlet time density is Γ(1+k/2) π^(−k/2) ∏_{i≥1} Δᵢ^(−1/2). Divide the ordered term by both densities, its order probability and g_λ(z). Replacing each drift by ρσ gives (2). Thus E Y=P(z)/g_λ(z).

**Uniform bound.** Since max |v| exp(−v²/6)=√(3/e),

    |Y| ≤ Bₖ = 2√λ a^k / Γ(1+k/2),      a=2ρ√(3πλ/e).

The quotient Bₖ₊₂/Bₖ is a²/(1+k/2). Checking k=0,1,2,3 and then decreasing on each parity gives |Y|≤B=13/4. This estimate is deterministic. It also shows absolute convergence by restoring the order probabilities.

## 4. From a signed ratio to an actual sample

For this z a fresh uniform on [−B,B] falling below −Y is a bit with probability

    p = (1−P(z)/(B g_λ(z)))/2.

Equation (1) implies 2p≤1−ε(z), ε=L/B in (0,1/2). Generate a coin of probability 2p by the [linear factory](FACTORY.md) using independent input bits, conditionally on this proposed z. **Accept on a zero.** Each proposal then contributes density P/B. Make fresh proposals until acceptance. The expected number of proposals per block is B, and the accepted endpoint has density P. Transform back to original coordinates and wrap only after acceptance.

The input test can often skip the signs altogether. Given k, gaps and bridge, the magnitude of Y is already known. If the absolute uniform exceeds it, the test is decided by the sign of the uniform. This does not use hidden stream information.

The factory has expected work and expected number of input bits bounded by a constant times 1/ε at each proposal. The expectation under g_λ is finite since

    g_λ(z)/ε(z) = constant · exp(−z²/6+|z|/8).

Each reached bit uses fresh order and bridge draws. Its expected number of insertions is one before any screening. Summing at starts of trials gives O(1) expected work and sign requests per block before accounting for the spatial streams. A rare tail displacement may have much higher conditional work. No deterministic limit on retries is imposed.

## 5. Spatial signs from point values

Use a single hierarchy in physical coordinates across all blocks. At x+y/√S, reduced modulo 2π, write b=φ′. The scaled drift is b/√S. Set M=ceil(8πH^(2/3)), l₀=2π/M. Precompute φ on the M periodic vertices. Use half-open cells and dyadic bisections of widths l_j=l₀·2^(−j) through K=ceil(log₂√S). Any fixed nonnegative number of extra levels and any fixed multiplier ≥1 on the base count can also be used. Let b_j be the corresponding linear interpolant slope. At a child with j≥1,

    |b_j−b_(j−1)| ≤ H l_j.

Indeed the two sibling averages of b differ by at most 2H l_j by translation. Each differs from the parent average by half that amount. Evaluating this coefficient uses the parent endpoints and midpoint.

Choose an index independently on each insertion. With γ=1/√2 let

    α₀=1/2,    α_j=(1−γ)γ^(j−1)/2 for j=1,…,K,    α*=γ^K/2.

For that index use a sign with positive probability 1/2+d/(2ρ√S α), taking d=b₀ for index 0, d=b_j−b_(j−1) at level j, and d=b−b_K at *. The mean sign is b/(ρ√S) by telescoping. The base is valid by |b₀|≤√H and S≥64H. The positive-level radius about 1/2 is

    e_j = H l_j/(2ρ√S α_j) ≤ [32 α₁]^(−1) 2^(-(j−1)/2) < 0.214.

**Final index.** At a physical position a let D(t)=[φ(a+t)−φ(a−t)]/(2t), t₀=l_K/2. For I≥1 of probability 2^(−I), use

    b̂ = D(t₀)+2^I [D(2^(−I)t₀)−D(2^(1−I)t₀)].

The bounds |D(t)−b|≤Ht and |D(t)−D(2t)|≤Ht follow by averaging b at corresponding offsets. Thus E b̂=b and |b̂−b|≤H l_K. Also |b−b_K|≤H l_K by integrating the distance from a to a uniform cell point. Replace d by b̂−b_K at *. Its radius e*=2H l_K/(2ρ√S α*) is at most γ^K/4. A centered uniform outside [−e*,e*] decides this sign at zero cost. Inside, obtain the six central-difference and two grid values if needed. No clipping of the estimator is required.

## 6. Repeated requests and adaptivity

Each positive level and cell has a deterministic, initially unknown positive probability p′ in [1/2−e,1/2+e]. Use a stream of independent product words of lengths 1,2,4,…, opening a word only on demand. For a word with m positive signs among n write

    P_v = v^m (1−v)^(n−m),      l = min(P_(1/2−e),P_(1/2+e)).

The probability of every word dominates l for every admissible parameter, by log concavity. Propose from P_(1/2), keep with probability l/P_(1/2). On failure evaluate p′ once and propose from P_p′ until accepted with probability 1−l/P_p′. The two branches contribute l and P_p′−l. Only a binomial count is needed for either test. A uniform permutation conditional on this count can be read one bit at a time by sampling without replacement. Preserve the entire word, even when the parameter becomes known or a proposed endpoint is rejected. Only unopened words of a known stream may be replaced by ordinary fresh bits.

For fixed ψ imagine these streams pregenerated independently for all keys. All choices of a physical key use only prior consumed entries, the public data and independent fresh randomness. In particular the algorithm never uses a hidden query flag or unread count to select a visit, a new order or a factory branch. Every requested sign has the required law conditional on the observable history, even if the factory keeps asking for more input bits. This is independence in the simulation's physical history. Conditioning on the internal common-mass branch would not justify it.

On opening a word, failure mass is exactly the total variation between the two extreme product laws, bounded by C e√n. Indeed one-bit Hellinger affinity is √(1−4e²), product affinity its n-th power, and Cauchy–Schwarz bounds total variation by the square root of twice the affinity loss. The expected number of word proposals is at most two since the residual success probability equals the probability of entering that branch.

## 7. Summing work and queries

At a key visited V times, the opened powers of two satisfy Σ√n≤√V/(1−1/√2) and Σn≤2V. Sum conditional costs just before each opening, then apply these pathwise inequalities. Conditioning on the final visit count at the outset would be invalid.

Let T_j be the total visits at level j. A fresh level draw is independent of the decision to request a sign, so E T_j≤C S α_j. Cauchy–Schwarz over 2π/l_j cells and Jensen over the total give expected value cost at level j bounded by

    C e_j √(S α_j/l_j) ≤ C H √(l_j/α_j)
                         ≤ C H^(2/3) 2^(−j/4).

These bounds sum geometrically. The expected cost of * is at most C S α* e*≤C H l_K √S≤C H^(1/3). Base queries cost M. The sum proves the point-value assertion.

Generating all word proposals, even by generating every individual bit, costs O(S) expected work by Σn≤2V. Selecting a level by a geometric draw, locating the cell and accessing it take constant expected work. Avoid allocating all M·2^K keys. Use a dynamic dictionary with expected constant-time operations or a binary trie per base cell, with traversal cost O(1+j) per sign. The level choice has bounded mean, giving linear expected work even with the trie. Memory need only store keys visited, probabilities already found, and counts in active words. The proof counts ideal operations. Finite precision can affect close comparisons, tiny gaps and log differences.

## 8. Prior work

The heat evolution expansion belongs to the [probabilistic parametrix literature](https://arxiv.org/abs/1510.06909). Compare [Henry-Labordère, Tan and Touzi](https://arxiv.org/abs/1504.06107) on unbiased simulation and [Beskos and Roberts](https://arxiv.org/abs/math/0602523) on exact diffusion methods. The linear factory uses [Huber's approach](https://arxiv.org/abs/1308.1562). The common-mass test is related to [maximal couplings by rejection](https://arxiv.org/abs/1708.03625). [He, Hui, Sheng, Su and Zhou](https://arxiv.org/abs/2610.23341) and [Fang, Wang, Zeng and Zhou](https://arxiv.org/abs/2611.19909) motivate the path and derivative-access questions. The present construction concerns the joint observation law and its oracle cost. No priority claim is made.
