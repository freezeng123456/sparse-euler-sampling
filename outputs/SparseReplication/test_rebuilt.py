"""Independent law and algebra checks only. Run as script from any directory."""
from decimal import Decimal, localcontext
from math import sqrt, exp, log, gamma, pi, comb, factorial
import json
import numpy as np
from rebuilt import setup

T = 1/2048
B = np.array((1.2, -1.6, 0.))
DATES = (1, 512, 1536, 2048)
X = (1., -.2, .3)
def drift(x):
    return tuple(B)
def curved(x):
    return (np.sin(x[1] - x[2]), np.cos(x[0]+x[2]), np.sin(x[1]*x[0]))


def law(N,z):
    m = 2*sqrt(T)
    tau = 4 + z@z
    if N is None:
        lam, beta, c = 1., 0., 0.
    else:
        lam, beta, c = sqrt(8/7)+(4/3)**1.5*m/2, 4*m*m, 1/16
    u = m*lam
    alpha = pi*u*u
    C = exp(c+beta*tau)
    q, v = alpha*tau, 2*u*sqrt(tau)
    H = 1+C*((1+v)*exp(q)-1)
    tangent = (c+7*(alpha+beta)+log(1+2*u*sqrt(7))
               +(tau-7)*(alpha+beta+u/(sqrt(7)+14*u))+2.e-14)
    e, d = sqrt(T)*(z@B), T*(B@B)
    F = exp(e-d/2)
    def mass(n):
        return C*q**(n//2)/factorial(n//2)*(v if n%2 else 1.)
    def coeff(n):
        if N is None:
            a, b = 1., e
            for l in range(2, n+1):
                a, b = b, (e*b-d*a)/l
            return b
        k = N//2048
        with localcontext() as ctx:
            ctx.prec = 100
            def transition(i):
                frac = Decimal(i)/k
                return (frac*Decimal(e)-frac**2*Decimal(d)/2).exp()
            return float(comb(k, n)*sum(comb(n,i)*(-1)**(n-i)*transition(i)
                                        for i in range(n+1)))
    return F,H,exp(tangent),mass,coeff


def report(*labels, actual, expected, se):
    zval = float((actual-expected)/se) if se else float(abs(actual-expected))
    print(json.dumps([*labels,float(actual),float(expected),float(se),zval]),flush=True)
    assert abs(zval) < 6.


def coefficients():
    z = -3.25*B/2
    for index, (N, orders) in enumerate([(None,[1,2,3,6]),(2048,[1,2]),
                                     (3*2048,[1,2,3]),(2**36,[1,2,5])]):
        obj = setup(drift, 2, None, N, DATES)
        rng = np.random.default_rng(200+index)
        F,H,_,mass,coeff = law(N,z)
        for n in orders:
            vals = np.array([obj.residual(rng,z,n,X) for _ in range(6000)])
            assert abs(vals).max()<=1
            report("order",N,n,actual=vals.mean(),expected=coeff(n)/mass(n),
                   se=vals.std(ddof=1)/sqrt(len(vals)))


def tests():
    for index, N in enumerate((None,2048,2**36)):
        obj = setup(drift, 2, None, N, DATES)
        rng = np.random.default_rng(800+index)
        for s, stage, howmany in [(-.75,1,4000), (7.,1,3000), (-7.,2,3000)]:
            z = s*B/2
            F,H,env,_,_ = law(N,z)
            p = F/(H if stage==2 else env)
            yes = factories = 0
            for i in range(howmany):
                ok = obj.accept(rng,z,X,stage=stage)
                c = obj.last
                yes += ok
                factories += c['factories']
                assert c['attempts']==1 and c['rejections']==1-ok
                assert c['factory_inputs']>=c['factory_skips']
                assert c['factory_accepts']<=int(ok)
                assert c['factories']==int(H>2 and not c['first_reject'])
                assert c['orders']==sum(c['order_hist'].values())
                assert c['calls']<=c['order_sum']
            report("accept",N,s,stage,factories,
                   actual=yes/howmany,expected=p,se=sqrt(p*(1-p)/howmany))


def matched_decisions():
    for N in (None, 3*2048, 2**36):
        obj = setup(curved,2,None,N,DATES)
        rng = np.random.default_rng(89253)
        for n in (1,2,3,7,22,35):
            for i in range(80):
                z, seed = rng.standard_normal(3), int(rng.integers(2**60))
                v = obj.residual(seed,z,n,X)
                for threshold in (rng.uniform(-1,1),.95*v,1.05*v):
                    obj._start(seed)
                    result = obj._signed(tuple(z),X,n,4+sum(a*a for a in z),abs(threshold))
                    assert (result>=threshold)==(v>=threshold)
                    assert (-result>=threshold)==(-v>=threshold)
        print(json.dumps(["early comparisons",N,"ok"]),flush=True)


def direct_replay():
    # Replay the Gaussian and Dirichlet random draws, using the literal
    # unnormalized formula, matrix projection and direct gamma factors.
    for N in (None, 7*2048, 2**36):
        obj = setup(curved, 2, None, N, DATES)
        z = np.array([.5,-1.3,.2])
        tau = 4+z@z
        sigma = sqrt(tau/(tau-1))
        _,_,_,mass,_ = law(N,z)
        for n in (1,2,3,6,11,18,35):
            for seed in range(20):
                w = obj.residual(seed,z,n,X)
                if N and n>N//2048:
                    assert w==0
                    continue
                rng = np.random.default_rng(seed)
                if n==1:
                    a = np.array([(1-rng.random())**2])
                else:
                    chi = rng.standard_normal(n+2)**2
                    a = chi[2:]/sum(chi)
                D = 1.
                if N:
                    k = N//2048
                    gaps = [int(np.ceil(k*i)) for i in a]
                    if sum(gaps)>k:
                        assert w==0
                        continue
                    D = np.sqrt(k*a/gaps).prod() if n>1 else (1+sqrt(1-1/gaps[0]))/2
                    a = np.array(gaps)/k
                s = np.r_[1-sum(a),a]
                if N:
                    s[0] = (k-sum(gaps))/k
                r = np.sqrt(s)
                if n==1:
                    eta = sigma*np.outer([r[1],-r[0]],rng.standard_normal(3))
                else:
                    eta = sigma*(np.eye(n+1)-np.outer(r,r))@rng.standard_normal((n+1,3))
                v = eta + np.outer(r,z)
                y = D*(pi*T)**(n/2)/gamma(1+n/2)*sigma**(3*n)*exp(-np.sum(eta**2)/(2*tau))
                for i in range(1,n+1):
                    pos = X + sqrt(T)*(r[:i]@v[:i])
                    b = np.array(curved(pos))
                    f = b@v[i]
                    if N:
                        rho = sqrt(1/N/gaps[i-1])
                        f = np.expm1(rho*f-rho*rho*(b@b)/2)/rho
                    y *= f
                np.testing.assert_allclose(w,y/mass(n),rtol=5e-10,atol=1e-100)
        print(json.dumps(["direct replay",N,"ok"]),flush=True)


def joint():
    dt = np.diff((0,)+DATES)[:,None]/2048.
    for index,N in enumerate((None,2048,2**36)):
        obj = setup(drift,2,None,N,DATES)
        rng = np.random.default_rng(49999+index)
        vals = []
        for j in range(256):
            x = obj.draw(rng)
            c = obj.last
            assert x.shape==(4,3) and c["attempts"]-c["rejections"]==2048
            assert c["attempts"]-c["first_reject"]==(
                c["direct"]+c["orders"]+c["factories"]-c["factory_inputs"]+c["factory_skips"])
            inc = np.diff(np.vstack(([0,0,0],x)),axis=0)
            vals.append(((inc-dt*B)/np.sqrt(dt)).ravel())
        vals = np.array(vals)
        # Independent centered increments should have zero means and unit covariance.
        cov = np.cov(vals.T)
        report("joint max mean error",N,actual=abs(vals.mean(axis=0)).max(),
               expected=0.,se=1/sqrt(len(vals)))
        report("joint max variance error",N,actual=abs(np.diag(cov)-1).max(),
               expected=0.,se=sqrt(2/(len(vals)-1)))
        report("joint max off-diagonal",N,actual=abs(cov-np.diag(np.diag(cov))).max(),
               expected=0.,se=1/sqrt(len(vals)-1))


def faults():
    obj = setup(drift,2,None,2048,DATES)
    for z in ((np.inf,1,1),(1e250,0,0),(1e5,0,0)):
        try:
            obj.accept(223,z)
        except (ValueError,FloatingPointError,OverflowError):
            continue
        raise AssertionError("accepted nonrepresentable test")
    broken = setup(lambda x:(0.,0.,np.nan),2,None,None,DATES)
    try:
        broken.residual(1,(1.,0.,0.),1)
    except ValueError:
        pass
    else:
        raise AssertionError("nonfinite oracle")
    print(json.dumps(["invalid inputs","ok"]),flush=True)


if __name__=="__main__":
    faults()
    direct_replay()
    matched_decisions()
    coefficients()
    tests()
    joint()
