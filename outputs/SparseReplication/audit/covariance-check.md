# Independent check of the covariance obstruction

**Verdict.** The point-query lower bounds hold as stated. I checked the proof without benchmark data.

**Adaptive access.** A scale search can exploit past replies. Excluding intermediate distances on the entire binary tree handles this, at cost \(O(q2^q\log K/K)\). On a retained width, two successive close displacements total less than \(2W/K<KW\), so their sum must be close. Only condition on the ideal path for the geometric union bound. At the first geometric mismatch or strip hit, stop sharing bits *before* answering that query. Sample all unseen labels needed for the real response independently. This preserves the real marginal, including derivative replies. Smooth compactly supported convolution gives flat jets outside the strips and gradient \(O(M/W)\le O(M^{5/4})\).

**Moments.** The ratio \(c=(5+3u)/(2+3u)\) centers the full-slab increments. Stopped isometry gives the \(2D\) contribution. Tanaka and \(d\langle Y\rangle\ge dt\) bound occupation by twice strip length even for Brownian-interpolated Euler. The four errors have exponents \(-5/128,-1/32,-1/4,-7/64\) or better. The SDE omits the final two. Conditioning on all field parameters validates the complex exponential identity.

**Separation.** The bounded-test gap is \(0.07940900995-o(1)\) or larger. At error \(0.03\), this forces \(m/q\ge0.0097045-o(1)\). The result excludes uniform constant cost with unrestricted smoothness. It leaves sublinear Euler algorithms and fixed regularity classes open.
