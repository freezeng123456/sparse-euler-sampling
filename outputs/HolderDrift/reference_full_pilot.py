import math
import time
import numpy as np
import reference
import reference_full
from reference_pilot import check, rough


def run():
    L,H=math.sqrt(3), math.sqrt(2)*3**.25
    n=256
    s=reference_full.setup(rough,L,H,n)
    print("first full setup s",round(s.setup_seconds,6),"b calls",s.setup_calls)
    s.ng,s.nt=5,7
    xs=np.array([s.draw(i) for i in range(4096)])
    xp=np.zeros_like(xs)
    xp[:,1:]=xs[:,:-1]
    w=math.sqrt(n)*(xs-xp-rough(xp)/n)
    check("full recovered innovations", np.column_stack([
        w.mean(axis=1), (w*w-1).mean(axis=1), (w**4-3).mean(axis=1),
        (w[:,1:]*w[:,:-1]).mean(axis=1), (w*np.roll(w,1,axis=2)).mean(axis=1),
        (w*rough(xp)).mean(axis=1)]))
    del xs,xp,w
    for args in [(rough,L,H,2**22),(lambda x: np.array([.5,0.,0.]),.5,0,1024),
                 (lambda x: np.zeros(3),0,1,256)]:
        n=args[3]
        s=reference_full.setup(*args)
        a=reference.setup(*args)
        t=time.perf_counter()
        y=s.draw(850)
        elapsed=time.perf_counter()-t
        assert y.shape==(n,3) and np.isfinite(y).all()
        z=a.draw(850)
        np.testing.assert_array_equal(y[n//16-1::n//16],z)
        assert s.last['calls']==a.last['calls']
        print("identical sparse output and calls, N",n,"s",round(elapsed,6),s.last)
        del y


if __name__ == "__main__":
    run()
