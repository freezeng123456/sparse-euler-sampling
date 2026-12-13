"""Development checks, intentionally independent of held-out inputs."""
import math
import time
import numpy as np
from reference import setup


def rough(x):
    return np.sign(x)*np.minimum(1., np.sqrt(np.abs(x)))


def shear(x):
    return np.array([0.8, 1.6*math.cos(x[0]), 1.6*math.sin(x[0])])


def check(label, features):
    # Each column is a path-level centered feature (paths are independent).
    stat = features.mean(axis=0)*math.sqrt(len(features))/features.std(axis=0,ddof=1)
    print(label, "paths", len(features), "features", len(stat),
          "max abs z", round(float(np.max(np.abs(stat))),3))
    assert np.max(np.abs(stat)) < 5


def run():
    s = setup(rough, math.sqrt(3), math.sqrt(2)*3**.25, 16)
    print("first setup s", round(s.setup_seconds,6), "b calls", s.setup_calls)
    s.ng, s.nt = 3, 5  # exercise both random buffer refills
    xs = np.array([s.draw(i) for i in range(8192)])
    xp = np.zeros_like(xs)
    xp[:,1:] = xs[:,:-1]
    w = 4*(xs-xp-rough(xp)/16)
    check("recovered Gaussian innovations, N=16", np.column_stack([
        w.mean(axis=1), (w*w-1).mean(axis=1), (w**4-3).mean(axis=1),
        (w[:,1:]*w[:,:-1]).mean(axis=1), (w*np.roll(w,1,axis=2)).mean(axis=1),
        (w*rough(xp)).mean(axis=1)]))
    n=512
    s = setup(shear, math.hypot(.8,1.6), 1.6*math.sqrt(2), n)
    xs = np.array([s.draw(10000+i) for i in range(16384)])
    t = np.arange(n)/n
    phase = 1.6*np.exp((-0.5+0.8j)*t)/n
    obs = np.arange(1,17)*n//16-1
    w = xs[:,:,0]-.8*np.arange(1,17)/16
    y = xs[:,:,1]+1j*xs[:,:,2]
    m = y-phase.cumsum()[obs]
    q = w*y-(1j*t*phase).cumsum()[obs]
    check("coupled shear moments, N=512", np.column_stack([w,m.real,m.imag,q.real,q.imag]))
    s = setup(rough, math.sqrt(3), math.sqrt(2)*3**.25, 2**22)
    t = time.perf_counter()
    paths = []
    metrics=[]
    for i in range(16):
        paths.append(s.draw(50000+i))
        metrics.append(s.last.copy())
    elapsed = time.perf_counter()-t
    assert np.isfinite(paths).all()
    print("rough N=2^22", "16 draws, s per draw", round(elapsed/16,6),
          {k:np.mean([m[k] for m in metrics]) for k in metrics[0]})

if __name__ == "__main__":
    run()
