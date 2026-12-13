# Independent review, sharp lower bound and a high-curvature boundary

The level-and-batch construction works for sampling the **law of the whole trajectory**. The two details that matter most are how the level-zero cost is counted and what the algorithm can condition on when using an unfinished batch. I obtain the following orders in the exact value-oracle model. These are bounds on numbers of calls. Exact real arithmetic and random generation are uncharged.

* With T=1, H≥1 and integer N≥H, the minimax expected cost is **Θ(min{H^(2/3),√N})**. The lower bound already holds at the constant target for a sampler correct throughout the class.
* For any N there is a finite threshold H_N for which the minimax expected cost is **Θ(N)** whenever H≥H_N. This example uses a nonconstant baseline. It leaves a gap in the intermediary parameter regime.

The first result combines a direct review of the level construction, a separate discounted crossing argument and a self-contained one-dimensional specialization of the path-information lower bound. No other study is needed to replay the arguments below.

## 1. Model and the level construction

On the circle of period 2π, take r=√(3/N), p=1/3, and a positive smooth ψ with |ψ″|≤Hψ. From x propose y=x+sr for a fair sign s. Write

    R=ψ(y)/ψ(x),      S(z)=[ψ(z+r)+ψ(z−r)]/[2ψ(z)],
    C(R,S)=min(1,R²,max(0,pR[1−p(S−1)])),
    a(x,s)=[C(R,S(x))+C(R,S(y))]/2.

The auxiliary sign in the symmetric difference has no effect in one dimension. Conditional on s the exact state law uses a Bernoulli coin of parameter a(x,s), moving on success and holding otherwise. A sampler may choose its own randomness. It must work for every admissible target, with no target-dependent advice, derivatives or initial values. Initialization calls count.

For φ=log ψ one has |φ′|≤√H and |φ″|≤2H. Indeed on the lift, comparison with the solution of f″=H f of matching initial data bounds ψ(t) from above for t≥0. The difference is an integral against a nonnegative hyperbolic sine kernel. The comparison solution must stay positive in either orientation of the line, forcing the derivative bound. The second follows by differentiation. For r√H≤1, both R and S are in [exp(−1),exp(1)] and differ from one by O(r√H). Differentiating each ratio of values at points distance r apart gives derivative bounded by 2 exp(1) H r. The minimum and maximum in C preserve Lipschitz bounds on this compact box. Consequently

    |a(x,s)−p| ≤ C₁ r√H,         Lip_x a(·,s) ≤ C₂ H r.

Partition into M₀≈H^(2/3) equal periodic cells at level zero and bisect repeatedly. Let Mₖ=2^k M₀, Lₖ=2π/Mₖ and aₖ be the value of a at a fixed representative of the level-k cell of x, for the proposed sign. Use half-open cells and take a₋₁=p. A child has a unique parent, so the two representatives used in aₖ−aₖ₋₁ depend only on the child key (k,cell,s). With γ=2^(−1/3) and αₖ=(1−γ)γ^k, draw an independent level each step and use

    q = p+(aₖ−aₖ₋₁)/αₖ.

Uniform radii around p may be taken as ε₀=C₁ r√H/α₀ and εₖ=C₂ H r Lₖ₋₁/αₖ for k≥1. Each is at most p/2 once N≥C₃H for a sufficiently large absolute constant, since H≥1 and the positive-level bound decays as 2^(−2k/3). The weighted mean is a(x,s) by absolute convergence and telescoping. This recovers exactly the required hold probability after averaging the current sign and level.

### What can be exposed during a batch?

For a fixed key and fixed target, q is deterministic. On a batch of size b, let P_q(w) be its iid word probability. The common part

    m(w)=min{P_{p−ε}(w),P_{p+ε}(w)}

is dominated by every P_q in the interval by concavity of log P_q(w). Its missing mass τ is the total variation between the two extreme product laws. A common word is drawn with probability 1−τ from the normalized common part. Otherwise resolve q by querying its required values when necessary, then draw the word from (P_q−m)/τ. A zero-mass branch is skipped. This generates P_q exactly. In particular it includes the iid law of every prefix of a batch that is abandoned partway through. For τ one has

    τ ≤ C min(1,√b ε).

For example, the single-coin affinity loss is O(ε²) by the bounded square-root derivatives on [p/2,3p/2]. Product affinity raises the single-coin affinity to power b, and Cauchy–Schwarz bounds TV by the square root of twice the affinity loss.

For the independence argument, imagine independent seeds for all keys and batch numbers and construct their words under the fixed target. The resulting array of coins has the required product law. An adaptive visit schedule may read the next coin of a key whenever its choice is determined by **previously consumed coins**, deterministic inputs and fresh proposal randomness. Its next unread coin then has the correct law conditional on that observable history. Triggering a query or caching a deterministic parameter does not need to enter the future physical scheduling rule. Equivalently, defer each independent batch seed until its first visit. A cached key may draw a fresh independent product batch directly. Previously started words must be honored, or correctly resampled conditionally.

Conditioning on the internal query branch alone would be invalid. For example a length-one batch with p=1/3, ε=1/12 and q=2/5 has success probability 9/10 conditional on the exceptional branch. Its unconditional probability is 2/5. Decisions about future visits must not use unconsumed bits or such latent branch information. This is a condition on the proof and implementation, not a requirement to reproduce an external tape.

### Cost and the first level

Use batches of sizes 1,2,4,…. A batch of size b starts exactly on visit b if it is reached. Each such start is determined before its independent seed. Its conditional expected new parameter cost is bounded by C√b ε, including when another cache already makes that cost zero. For V visits to a key,

    Σ_{b a power of two, b≤V} √b ≤ √V/(1−1/√2).

One may sum the expectations of start indicators times the conditional bound. This does not condition on the final visit count when generating a batch. A resolution uses at most two four-value stencils.

At level zero, charge at most one parameter resolution per key, giving O(M₀). The square-root batch estimate alone would give O(H^(5/6)) there. For k≥1 let Tₖ be its total visits. Pathwise Cauchy–Schwarz over its 2Mₖ keys, Jensen and E Tₖ=Nαₖ give expected cost at most

    C εₖ √(Nαₖ Mₖ)
       ≤ C′ H √(Lₖ/αₖ)
       ≤ C″ H^(2/3) 2^(−k/3).

All constants are absolute for the fixed grid convention. The sum converges. For the second bound below, direct state simulation and caching can be used instead of level sampling.

## 2. Direct caching in the moderate-step regime

Even with clipping, C(R,S)=R² C(1/R,S). The endpoint average is the same on reversing an edge. On the lifted integer lattice put x_i=x₀+ir modulo 2π, π_i=ψ(x_i)² and let qᵢ⁺,qᵢ⁻ be right and left transition probabilities including the fair direction. Then

    c_i=π_i qᵢ⁺=π_{i+1} qᵢ₊₁⁻,          c_i≤π_i/2.

The holding probability fills the remaining mass. For the integer m nearest to 2π/r, one has 3√N≤m≤5√N. If N≥H then

    π_{i+m}/π_i ≤ exp(2√H |mr−2π|) ≤ exp(√3)=κ.

The same bound applies on reversing orientation. The ratio estimate compares translated points. It does not require that the step divide the period.

Start a block at integer a, let b=a+2m and let τ_b be the time to first reach b. Define z=N/(N+1) and F_i=E_i z^{τ_b}, assigning zero to an infinite time. For i≤b this sequence is nondecreasing, since reaching b from the left requires first crossing every intervening site. If any c_i from a through b−1 vanishes, F_a=0. Otherwise first-step conditioning gives

    c_i(F_{i+1}−F_i) − c_{i−1}(F_i−F_{i−1}) = π_i F_i/N.

Sum from a to i and discard the nonnegative left boundary term on rearranging. For i from a+m to b−1 the right side includes at least F_a times the total weight of the first m sites divided by N. Thus

    1−F_a ≥ F_a/N · (Σ_{j=a}^{a+m−1} π_j)(Σ_{i=a+m}^{b−1} 1/c_i)
          ≥ F_a · 2m²/(κN).

The last step uses the translation estimate and Cauchy–Schwarz. Consequently F_a≤δ=1/(1+18/κ)<1 uniformly. No reflected boundary is needed for this bound on the infinite lift.

Successive blocks multiply this discounted bound by the strong Markov property. Starting at zero, the probability of reaching 2mk by step N is at most z^(−N)δ^k≤exp(1)δ^k. Apply the reversed argument to negative sites. Summing the two geometric tails, the expected integer range is O(√N). Each step needs ψ only at lattice sites within two of the current integer. Caching all required values therefore costs at most the integer range plus five, even if the algorithm does not merge coincident locations on the circle.

This proves an O(√N) upper bound uniformly over N≥H. If H≤N<C₃H then √N≤√C₃ H^(2/3), so direct caching covers the range in which the level coin bounds might be invalid. For N≥C₃H choose the smaller-order method by the known parameters. This proves the upper bound stated at the beginning.

## 3. A standalone lower proof for sampling in law

Let P be the path law under ψ=1. For an alternative ψⱼ let Qⱼ be its state path law. For any disjoint collection of change sets {ψⱼ≠1},

    E₀[number of calls] ≥ Σⱼ TV(P,Qⱼ).                               (1)

Couple two executions of the algorithm by taking identical random choices while their oracle transcripts agree. They cannot return different outputs unless the baseline run queries the change set. Any coupling's probability of different outputs is at least TV, with TV equal to half the L¹ distance. Sum these inequalities using disjointness. The algorithm is free to generate a path from scratch. It is not obliged to use shared instructions with the target chains.

Assume first N≥3072. Choose a tileable side L by rounding up

    a=max(H^(−2/3)/2,16r),       L=2π/⌊2π/a⌋.

Then a≤1/2, a≤L≤2a≤1 and 16r≤L. Choose a smooth real bump g supported in (−1/2,1/2) that equals its argument on [−1/4,1/4]. Center an alternative in each translated grid interval,

    ψⱼ(x)=1+εβ g((x−cⱼ)/L),          β=min(1,H L²).

Here ε>0 is a sufficiently small absolute constant for this fixed g. The targets lie between 1/2 and 3/2 and satisfy the Hessian bound. Let Iⱼ be the central subinterval of length L/4.

**Baseline occupation.** The expected pre-step occupation time of an interval of length L is at most C L uniformly from any start. To verify this put m=⌊1/L⌋ and majorize the interval indicator by a fixed multiple of the translated kernel |Σ_{k=0}^{m−1} exp(ikx)/m|². The sine ratio formula gives a positive lower bound on |x|≤L. Its Fourier coefficients are nonnegative, at most 1/m, and vanish at |k|≥m. On the retained frequencies the baseline multiplier 2/3+cos(kr)/3 lies between zero and exp(−k²/(4N)) by r≤L/16. Summing the Gaussian bound gives probability ≤C L(1+√(N/l)) at step l≥1. Summing up to N and dividing by N, including the initial state, proves the claim. The same bound holds for any remaining horizon after a stopping time.

**Observable affinity.** If x∈Iⱼ every stencil lies in the affine patch. Then S=1 and R=1+s ε β r/(L ψⱼ(x)) with sign s. Clipping is inactive there for small ε. The two move probabilities are pR/2 and the total hold probability is 1−p. The outcomes x,x+r,x−r are distinct. Thus the one-step loss of Hellinger affinity between the observed next-state laws is at least c β²/(N L²). Indeed each signed move contributes its squared difference of square-root probabilities divided by two, and |√(1+t)−1|≥c|t| for |t|≤1/2.

Let Λ_k be the prefix likelihood ratio of Qⱼ relative to P at step k, with Λ₀=1. All possible alternative transitions are dominated by the baseline ones. If D(x) is the one-step affinity loss then

    TV(P,Qⱼ) ≥ 1−E_P √Λ_N
              = Σ_{k=0}^{N−1} E_P [√Λ_k D(X_k)].

The identity follows by conditional expectation. Stop at the first k≤N with Λ_k<1/4. Under Qⱼ this stopping event has at most one quarter its P probability, by the prefix likelihood identity at the stopping time. Hence P(stop)≤4 TV(P,Qⱼ)/3. Prior to stopping the weight in the sum is at least 1/2. At and after stopping the conditional expected remaining baseline occupation of Iⱼ is at most C L by the preceding estimate. Write Oⱼ=N⁻¹ Σ_{k<N} P(X_k∈Iⱼ). The two estimates imply

    TV(P,Qⱼ) ≥ c β²/L² · [Oⱼ−C L TV(P,Qⱼ)]
              ≥ 0  whenever the bracket is nonnegative.

Rearranging the first inequality, without requiring that bracket to be positive, gives

    TV(P,Qⱼ) ≥ c′ Oⱼ min(β²/L²,1/L)
              = c′ Oⱼ min(H²L²,1/L).

The last equality uses L≤1. Average the grid translation over one interval. Then Σ Oⱼ averages to 1/4, so some fixed translation attains at least 1/4. Since H²L²≥H^(2/3)/4 and L≤max(H^(−2/3),32r), (1) gives the claimed lower order min(H^(2/3),√N). The argument remains valid for H>N.

For 1≤N<3072 one can choose a smooth nonnegative bump supported near x₂, equal to ε_N at x₂ and zero at the other distinct stencil sites x_{−2},…,x₁. Add it to one, choosing 0<ε_N≤1 sufficiently small that |ψ″|≤1. The right-move probability at the initial state drops by ε_N/72. Indeed only the S at the proposed right endpoint changes, by ε_N/2. The finite minimum of these positive lower bounds divided by √N is positive. Translation of the bump handles every starting point. The distinctness used here is proved next.

## 4. Why arbitrary curvature changes the answer

For each fixed N the lifted sites x_k are all distinct on the circle. Equality between two different sites would imply π² rational since r²=3/N. One short proof of irrationality is as follows. If π²=A/B for positive integers, set f_l(x)=x^l(π−x)^l/l!. All even derivatives of B^l f_l at 0 and π are integers. At 0 this follows by expanding the polynomial, since the power of π in an even derivative is even, and at π use reflection. Integrating B^l f_l(x) sin x from zero to π and integrating by parts in pairs gives an integer. The integral is positive and at most π(A/4)^l/l!, which tends to zero. This is impossible. The fact also follows from [the classical transcendence of π](https://mathshistory.st-andrews.ac.uk/Biographies/Lindemann/).

Take disjoint small arcs about all sites with |k|≤N+2. On them use translated, rescaled copies χ_k of one smooth bump supported on (−1,1), with χ_k(x_k)=1 and values between zero and one. Let λ=3/2 and set

    log ψ_* = Σ_{|k|≤N+2} k log(λ) χ_k,
    log ψⱼ = log ψ_* + log(2) χⱼ,          j=2,…,N+1.

All targets meet the budget for some finite H_N. For example choose a common arc radius Δ less than one third of the smallest separation of these finitely many sites. If D₁,D₂ bound the derivatives of the reference bump and A=(N+2)log λ+log 2, then H_N=(A D₂ + A²D₁²)/Δ² suffices by the derivative formula for the exponential. No polynomial dependence on N is asserted.

The baseline now has values λ^k throughout the reachable stencil. At each step S=13/12 on both endpoints. The right and left probabilities, including the direction choice, are 35/144 and 35/324. The lifted walk therefore has positive mean increment 175/1296. Alternative j doubles a single value. Before first reaching site j−2 the stencil cannot see site j. At j−2 only the right-move probability changes. The symmetric ratio at the proposed right endpoint increases by λ/2=3/4, with clipping inactive in this calculation. The decrease in the observed right-move probability is exactly 1/32.

Write τ_i for the first visit of lifted site i and Z_k for the lifted integer position. The event of reaching i=j−2 by step N−1 and moving right immediately afterwards is a measurable event of the output states. Its probabilities differ by P_*(τ_i≤N−1)/32 because the prefix laws agree until then. Applying (1) with baseline ψ_* gives

    E_*[calls] ≥ (1/32) Σ_{i=0}^{N−1} P_*(τ_i≤N−1)
                = (1+E_* max_{0≤k<N} Z_k)/32
                ≥ [1+(N−1)175/1296]/32.

This proves the linear lower bound. Evaluating the four required values at every step gives the linear upper bound. The construction exploits the finite set of distinct lattice sites at extreme curvature. It does not affect the fixed-H, large-N result.

## 5. Independent checks

Run `python audit.py` with assertions enabled. The script uses the Python standard library and rational arithmetic, without importing the sampler. It verifies overlap masses for six batch sizes and prefix probabilities under all 64 six-step binary histories of an adaptive two-key schedule. It exhibits the bias conditional on the hidden branch. It also checks detailed balance and the discounted crossing recursion against finite reflected-chain propagation, and verifies the high-curvature constants and first-hit sums for four horizons. See [the recorded checks](results/audit.log). These finite tests support the derivations and do not replace their uniform bounds.
