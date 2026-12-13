"""Exercise the leaf rejection branch on a single bounded public test field."""
import numpy as np
from validate import tree, legacy, check_counts, original_ticks


def b(x):
    # Norm <= 2 sqrt(3), Lipschitz <= 16,
    # half-Holder constant <= sqrt(4 sqrt(3) * 16) < 11.
    return 2 * np.sin(8 * x[[1, 2, 0]])


sm = tree.setup(b,3.5,11.,2048,original_ticks)
baseline = legacy.setup(b,3.5,11.,2048,full=False)
seeds = range(40000,40256)
leaf_hits = leaf_total = leaf_rejected = 0
for seed in seeds:
    y = sm.draw(seed)
    check_counts(sm.last)
    leaf_total += sm.last['leaf_tests']
    if sm.last['leaf_rejections']:
        leaf_hits += 1
        leaf_rejected += sm.last['leaf_rejections']
        assert np.array_equal(y,baseline.draw(seed))
        assert all(sm.last[k]==v for k,v in baseline.last.items())
print('seeds',len(seeds),'blocks',sm.last['blocks'],'leaf tests',leaf_total,
      'leaf rejections',leaf_rejected,'seeds with leaf rejection',leaf_hits)
assert leaf_hits>0
