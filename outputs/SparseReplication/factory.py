"""Linear Bernoulli factory. See FACTORY.md for proof and attribution."""

def _digits(rng):
    # np.random.Generator.bytes supplies uniform bytes. Refill in small batches.
    while True:
        yield from rng.bytes(64)

def _threshold(a,b):
    digit,rest=divmod(a*256,b)
    return digit,rest,b

def _trial(digits,threshold):
    # Compare the base-256 digits of a uniform number with the exact fraction.
    k,r,b=threshold
    while True:
        u=next(digits)
        if u!=k or not r:
            return u<k
        k,r=divmod(256*r,b)

def double_coin(flip,eps,rng):
    """Draw Bernoulli(2p) from fresh iid Bernoulli(p) calls to flip().

    Requires 0 < eps <= 1/2 and 2p <= 1-eps.  Use a numpy.random.Generator.
    The probability promise is on the supplied number, including float rounding.
    """
    if not (0<eps<=0.5):
        raise ValueError('eps must lie in (0, 1/2]')
    a,b=map(int,eps.as_integer_ratio())
    d=b
    v=b-a
    k=(6*b+a-1)//a
    i=1
    digits=_digits(rng)
    while True:
        # d=2**j b, v=2**j (b-a). The current multiplier is 2(d-a)/v.
        u=2*(d-a)
        choose_input=_threshold(u,u+v)
        while i<k:
            if not _trial(digits,choose_input):
                i+=1
            elif flip():
                i-=1
                if i==0:
                    return True
            # An input failure leaves i unchanged.
        # A product of k independent exact coins avoids exponentiation.
        keep=_threshold(u,2*d-a)
        for _ in range(k):
            if not _trial(digits,keep):
                return False
        k*=2
        d*=2
        v*=2

def _checks():
    from fractions import Fraction as F
    import numpy as np

    if not __debug__:
        raise RuntimeError("Run diagnostics with assertions enabled.")
    # An arbitrary number of identical leading digits is possible.
    for last in (84,86):
        assert _trial(iter([85]*300+[last]),_threshold(1,3)) == (last==84)
    assert not _trial(iter([128]),_threshold(1,2))
    print("Base-256 comparisons passed, including 300-digit ties.")

    # Deterministic independent accounting for four stages. The residual
    # success probability is known exactly at the new starting state.
    for eps in (F(1,2),F(1,4),F(1,8),F(1,16)):
        for p in (F(0),(1-eps)/4,(1-eps)/2):
            reach=F(1)
            success=F(0)
            work=F(0)
            k=int(6/eps)
            i=1
            for j in range(4):
                gap=eps/(2**j)
                c=2*(1-gap)/(1-eps)
                r=c*p
                exit_high=(1-r**i)/(1-r**k)
                success+=reach*(1-exit_high)
                work+=reach*c*(k*exit_high-i)/(1-r)
                keep=(1-gap)/(1-gap/2)
                reach*=exit_high*keep**k
                i,k=k,2*k
                assert success+reach*(r/keep)**i==2*p
                assert reach<=F(1,20)**(j+1)
                assert work<17/eps
    print("Exact stage checks passed for 12 inputs and 4 truncation levels.")

    rng=np.random.default_rng(702613)
    try:
        for gap in [0.,-.125,.50001,float('nan')]:
            try:
                double_coin(lambda:False,gap,rng)
            except ValueError:
                continue
            raise AssertionError('Invalid gap accepted')
        print('Invalid gaps rejected.')
    except TypeError as exc:
        raise AssertionError('Unexpected type restriction') from exc
    print('epsilon   target   repetitions   empirical   mean_inputs   eps*mean_inputs')
    for eps,p,m in [
        (0.5,0.,64),(0.5,0.25,2048),(0.125,0.125,1024),(0.125,0.4375,1024),
        (1/64,63/128,256),(1/1024,0.,2),(1/2048,2047/4096,32)
    ]:
        calls=0
        def flip():
            nonlocal calls
            calls+=1
            return rng.random()<p
        heads=sum(double_coin(flip,eps,rng) for _ in range(m))
        if p==0:
            assert heads==0
        print('%.8g   %.8g   %d   %.8g   %.8g   %.8g'%
              (eps,2*p,m,heads/m,calls/m,eps*calls/m))

if __name__=='__main__':
    _checks()
