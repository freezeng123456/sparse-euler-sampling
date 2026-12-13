# Rough drift, sparse observations

**Question**  For dX = dW + b(X) dt, can a joint path sampler skip drift evaluations without a derivative, potential or coordinate transform?

**Assumptions**  The vector field has known global magnitude and Hölder bounds. Alternatively, for gradient drift only the scalar potential can be read. Count all preprocessing and rejected draws. Distinguish the diffusion, the time-discretized Euler chain and the binary64 output.

**Evidence**  A frozen-drift expansion and a dyadic decomposition give matching expected query orders for exact observations and joint total variation tolerance when 0 < α < 1 and dimension is at least three. A second algorithm samples the continuous Euler approximation using only selected Gaussian contrasts. An independent audit checked the conditional distribution of unrevealed contrasts.

**Obstacle**  A strong competing sampler can skip consecutive steps through a common Gaussian component. Sparse terminal laws may admit a much cheaper algorithm with additional information.

**Test**  Compare both general samplers on two unseen rotated shear fields for complete 4,194,304-step paths and 16 observations of a 68,719,476,736-step chain. Include an independent sparse comparison granted the hidden rotation and shear property. Record all calls, compilation, setup, wall time, CPU and conditional residual checks. Both general methods receive only vector values and the same regularity certificates.
