# Independent replication of sparse observations

**Question**  Does the sparse transition sampler transfer to new fields and observation calendars?

**Assumptions**  Vector drift calls with given magnitude and half-Hölder bounds. Unit additive noise in three dimensions. Compare the same joint law within each arm. Time on this host includes all retries, with cold compilation reported separately.

**Evidence**  The clean implementation reproduced the original large-chain call advantage on the earlier field. Three new coupled fields gave 117–155 times fewer calls and 20–27 times lower elapsed time against the reflection sampler. The old implementation itself was 8–10 times faster on those fields. At four million steps the new code still saved calls but ran slower. Structure-aware shear sampling won decisively. Two initially unusual law statistics did not recur in larger independent tests.

**Obstacle**  These ratios depend on the competitor and implementation. Ellipticity and individual smoothness alone cannot give a mesh-independent covariance result. A common Hölder bound suffices in principle, with unusably pessimistic constants in the first proof.

**Next test**  Add the older tree method to the comparison, then challenge the covariance transfer on two-way spatial dependence with a practical probability bound and matched independent Euler comparator.
