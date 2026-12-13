# Independent field and schedule commitment

The cases and assignments are fixed without inspecting the sampler, prior fields or results. No performance experiments informed the choices. For data access, expose a field's vector-valued point evaluation, Euclidean norm bound L, Euclidean half-Hölder bound H, and dates. Reveal any structural shortcut to all competitors in a separately identified comparison. Count a full vector call once, and count specialized scalar calls separately.

## Assignments

The clock runs from 0 to 1 in 2,048 equal steps. The ordered schedules in `blind.py` are sparse irregular (7 observations), early cluster (12), and dense irregular (256). The first two are explicit. For the dense schedule use tick 8j + ((73j mod 251) mod 7) − 3 for j from 1 through 255, then 2048. Every interior gap is at least 2.

| Field | L | H | Primary |
|---|---:|---:|---|
| revolve | 1.125 | 1.89 | sparse |
| creases | 1.375 | 2.34 | early cluster |
| orbit | 1.5 | 2 | sparse |
| shear | 1.75 | 5.25 | dense |

If separating structural effects from date density becomes necessary, cross revolve onto dense and shear onto sparse. The dense shear is the intentional challenge for sparse-date methods. A direct implementation can draw the first two Gaussian coordinate paths at all grid times and integrate the third conditionally, with no drift feedback, vectorizable scalar evaluations, and no rejection. Disclose whether that structure was used.

## Fields and certificates

All claims concern the exact real formulas. Each L is the supremum. H bounds the supremum of |b(x)−b(y)| / √|x−y|, where |·| denotes Euclidean length.

For **revolve** and **creases** use

    b_i(x) = (L/√3) g(ω (Qx)_i + θ_i).

For revolve, g is sine, ω = 13/4, θ = (3,−9,5)/8 and Q has rows (1,2,2), (2,1,−2), (−2,2,−1) divided by 3. The Jacobian is asymmetric at zero since its 12 and 21 entries have different cosine factors. For creases, g(t) = sign(sin t) √|sin t|, ω = 5/2, θ = (0,2,−7)/8 and Q has rows (−6,2,−3), (−3,−6,2), (2,−3,−6) divided by 7. The first component has a cusp through the initial point zero. Both Q matrices have orthonormal rows with all entries nonzero. All three coordinates enter each drift component. All three phases can simultaneously equal π/2, proving sharpness of L.

If |g(u)−g(v)|² ≤ C|u−v|, summing the three squared differences and using |Qz|₁ ≤ √3 |z| gives H² ≤ L² Cω/√3. For signed square root, the same-sign squared difference is at most the original absolute difference. With opposite signs use (√p + √q)² ≤ 2(p+q) for p,q ≥ 0. Since sine is 1-Lipschitz this gives C = 2 for creases. Opposite phase vectors ±ε(1,1,1) about zero attain the limit as ε decreases to zero, so the exponent cannot be increased. The optimal H is about 2.33619.

For sine or cosine use C = 3/2. Indeed, with z = |u−v|/2 we need 4 sin² z ≤ 3z. On [0,π/4], convexity of sin² gives the secant bound 2z/π. On [π/4,4/3], concavity gives the tangent bound 3/4 + (√3/2)(z−π/3). This lies below 3z/4 even at 4/3, where their difference is largest in the direction of the tangent minus the line, since √3(4−π) < 3/2. For z ≥ 4/3 use sin² z ≤ 1. Thus H ≤ 1.88739 for revolve. Choosing phases ±π/3 in all three components shows the certified bound before rounding is within a factor √(π/3) of optimal.

For **orbit**, let A = diag(−1,0,1), q(x) = x × Ax = (x₂x₃, −2x₁x₃, x₁x₂), c = 9/16 and b(x) = L q(x)/(c² + |x|²). The drift is tangent to spheres and divergence free. The inequality |q(x)| ≤ |x|² follows from |Ax| ≤ |x|, with equality on rays (r,0,±r). Taking r to infinity proves the L claim.

The symmetric bilinear polarization B of q satisfies |B(v,w)| ≤ |v| |w| by the two cross products. Put a = √(c²+|x|²), d = √(c²+|y|²), v = x/a, w = y/d, δ = |x−y| > 0 and z = |v−w|². The squared distance between the unit vectors (x,c)/a and (y,c)/d is (δ²−(a−d)²)/(ad), so z ≤ δ²/(ad). Also

    |v+w|² = 4 − 2c²(a⁻²+d⁻²) − z ≤ 4 − 4c²/(ad) − z.
    |q(v)−q(w)|² ≤ z |v+w|² ≤ z(4 − (1+4c²/δ²)z)
                 ≤ 4δ²/(δ²+4c²) ≤ δ/c.

Thus H = L/√c = 2. Equality holds at x = (c,0,√2 c), y = (−c,0,√2 c).

For **shear**, b = (0,0,L cos(6x₁) sin(6x₂)). The scalar factor reaches 1 at (0,π/12). It is the average of sin(6(x₂+x₁)) and sin(6(x₂−x₁)). The squared difference of the average is at most the average of the squared differences. Apply C = 3/2 and (|u+v|+|u−v|)/2 = max(|u|,|v|) to obtain H² ≤ 9L². The pair (0,±π/18,0) gives the same √(π/3) tightness factor.

## Independent path checks

These diagnostics assume start zero with isotropic diffusion σ dW, σ > 0. Set h = 1/2048. Preserve the distinction between grid-chain and continuous targets.

**Orbit.** Write R_t = |X_t|². For the continuous diffusion Itô's formula gives drift 3σ² and quadratic variation rate 4σ² R_t. For any λ ≥ 0,

    E[exp(−λ R_t) | F_s] = D⁻³ᐟ² exp(−λ R_s/D),    D = 1 + 2σ²λ(t−s).

This follows directly by applying Itô's formula to the bounded backward solution on the right. Test the residual multiplied by exp(−η R_s), with η ≥ 0. In addition, every fixed-time vector has centered Gaussian law with covariance σ²t I because the radial heat density solves the forward equation by tangency and zero divergence, with uniqueness for this smooth Lipschitz drift. This does not imply independent vector increments.

For Euler, the next squared radius divided by σ²h has a noncentral chi-square law with three degrees of freedom and noncentrality (R_k + h²|b(X_k)|²)/(σ²h). Tangency removes the cross term. Hence for any bounded nonnegative earlier path statistic G observable at tick i,

    0 ≤ E[G (R_j−R_i−3σ²h(j−i))] ≤ (j−i) h² L² E[G].

For a sharper distribution check the conditional Laplace formula above overestimates its Euler counterpart by between zero and (j−i) λh² L². To see this, apply each one-step Euler kernel to the remaining heat-kernel transform with exponent at most λ. Relative to one heat step the extra exponential factor lies between exp(−λh²L²) and 1. Telescope using the supremum contraction of Markov kernels. Use both the mean and weighted Laplace tests across prespecified date pairs.

**Shear.** Draw two independent σ-scaled Brownian paths U,V on the grid. For every output interval [i,j] in tick units the third-coordinate increment is conditionally independent Gaussian with variance σ²h(j−i) and mean h times the sum of f(U_k,V_k) over k = i,…,j−1, where f(u,v) = L cos(6u) sin(6v). This gives a direct joint reference using independent Gaussian draws per output interval. Use pre-increment values at all steps.

For an analytic check define a = 6 and κ = a²σ². For s ≤ t,

    K(s,t) = E[f(U_s,V_s) f(U_t,V_t)]
           = (L²/4) exp(−κ(t−s)) (1 − exp(−4κs)).

Extend K by symmetry. Gaussian characteristic functions also give E[V_r f(U_s,V_s)] = L a σ² min(r,s) exp(−κs). For grid dates r,t, the joint moments are

    E[V_r X₃(t)] = h Σ_{kh<t} L a σ² min(r,kh) exp(−κkh),
    E[X₃(r) X₃(t)] = σ² min(r,t) + h² Σ_{kh<r, mh<t} K(kh,mh).

Use nonnegative integer indices. For the continuous SDE replace the left sums by integrals. In particular the same finite sums cannot certify a continuous algorithm.

**All fields.** For the two initial consecutive early ticks, check the exact Euler innovations (X_{k+1}−X_k−h b(X_k))/(σ√h) jointly with the earlier state, including cross-products and tail probabilities. On separated dates compare independent full Euler paths using lagged signed products, coordinate-wise increments, squared radii, and characteristic functions of joint projections. Use uncertainty intervals that account for simultaneous tests. Keep proposal and retry diagnostics separate from output-law tests. Conditioning accepted samples on an internal branch generally changes their law.
