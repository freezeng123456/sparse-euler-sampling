"""Point-only sampling in dimension 3. M=None gives a continuous SDE."""
from math import sqrt, exp, expm1, pi, lgamma, log, log1p, floor
import numpy as np
import factory


class Random:
    def __init__(self,seed):
        self.rng=np.random.default_rng(seed)
        self.normals=self.uniforms=self.bytes_count=0

    def rand(self):
        self.uniforms+=1
        return self.rng.random()

    def bytes(self,n):
        self.bytes_count+=n
        return self.rng.bytes(n)

    def chis(self,k):
        self.normals+=k
        x=self.rng.standard_normal(k)
        return x*x

    def gaussian(self,k):
        self.normals+=3*k
        return self.rng.standard_normal((k,3))

    def poisson(self,mean,positive):
        # Conditional Poisson when positive=True. Sequential CDF inversion.
        if mean<=0: raise ArithmeticError('Poisson scale')
        u=self.rand()
        i=int(positive)
        prob=mean/expm1(mean) if positive else exp(-mean)
        while u>=prob:
            if prob==0: raise ArithmeticError('Poisson underflow')
            u-=prob
            i+=1
            prob*=mean/i
        return i


class Sampler:
    def __init__(self,b,L,N,stages=2048):
        assert 0<L<=2 and stages>=2048 and stages%16==0
        assert N is None or N%stages==0 and stages<=N<=2**52
        self.b,self.L,self.stages=b,L,stages
        self.M=None if N is None else N//stages
        self.root_time=1/sqrt(stages)
        self.m=L*self.root_time
        # exp(c + eta*tau) bounds the extra exponential on discrete gaps.
        self.c,self.eta,self.lam=(0.,0.,1.) if N is None else (
            1/16,4*self.m**2,sqrt(8/7)+(4/3)**1.5*self.m/2)
        self.u=self.lam*self.m
        self.a=pi*self.u*self.u
        # Tangent to log[(1+2u sqrt(tau))*exp(c+(eta+a)*tau)] at |z|²=3.
        self.gamma=self.eta+self.a+self.u/(sqrt(7.)*(1+2*self.u*sqrt(7.)))
        # A positive slack keeps the tangent comparison away from roundoff.
        self.log0=1e-13+self.c+(self.eta+self.a)*7+log1p(2*self.u*sqrt(7.))-3*self.gamma
        self.sd=1/sqrt(1-2*self.gamma)
        self.Z=exp(self.log0)*self.sd**3
        self.setup_calls=0

    def term(self,x,z,tau,n,threshold):
        # Compare independent signed nth term / positive majorant with threshold.
        # With threshold=None return its numerical value instead.
        M,rng=self.M,self.rng
        if M and n>M:
            return 0. if threshold is None else threshold<0
        if n==1:
            s=np.array([rng.rand()**2])
        else:
            a=rng.chis(n)
            s=a/(a.sum()+rng.chis(2).sum())
        if M:
            # floor+1 is upward rounding off a null set.
            gaps=[floor(v*M)+1 for v in s]
            remaining=M-sum(gaps)
            if remaining<0:
                return 0. if threshold is None else threshold<0
            q=np.array([remaining]+gaps,dtype=float)/M
            h=self.m/np.sqrt(M*np.asarray(gaps,dtype=float))
            corr=np.sqrt(s/q[1:])
            if n==1: corr[0]=.5*(1+sqrt(1-1/gaps[0]))
        else:
            q=np.r_[1-s.sum(),s]
            h=np.zeros(n)
            corr=np.ones(n)
        roots=np.sqrt(q)
        raw=rng.gaussian(n)*sqrt(tau/(tau-1))
        # Orthogonal reflection gives an isometry onto the bridge subspace.
        proj=roots[1:]@raw
        v=np.empty((n+1,3))
        v[0]=roots[0]*z-proj
        v[1:]=raw+roots[1:,None]*(z-proj/(1+roots[0]))
        norms=np.sqrt(np.sum(v[1:]**2,axis=1))
        k=n//2
        logscale=(n*(1.5*log(tau/(tau-1))-log(self.lam*sqrt(tau)))+
                  lgamma(k+1)+(n%2)*log(sqrt(pi)/2)-lgamma(1+n/2)-
                  (raw*raw).sum()/(2*tau)-self.c-self.eta*tau)
        part=exp(logscale)*float(corr.prod())
        cap=(norms+0.5*h)*np.exp(h*norms)
        # Once the decision is forced, no further coefficient is needed.
        tail=np.cumprod(cap[::-1])[::-1]
        w=x
        for i in range(n):
            if threshold is not None and abs(threshold)>abs(part)*tail[i]:
                return threshold<0
            w=w+self.root_time*roots[i]*v[i]
            b=np.asarray(self.b(w))/self.L
            self.calls+=1
            if b@b>1: raise ArithmeticError('invalid magnitude bound')
            dot=b@v[i+1]
            part*=expm1(h[i]*(dot-.5*h[i]*(b@b)))/h[i] if M else dot
        if not -1<=part<=1: raise ArithmeticError('signed envelope')
        return part if threshold is None else threshold<part

    def vote(self,x,z,tau,threshold):
        # Normalized order masses u^(2k) pi^k tau^k/k!, times
        # 2 u sqrt(tau) for odd orders. Exclude order zero.
        mean=self.a*tau
        odd=2*self.u*sqrt(tau)
        pick_odd=self.rng.rand()*(odd-expm1(-mean))<odd
        n=2*self.rng.poisson(mean,not pick_odd)+int(pick_odd)
        self.max_order=max(self.max_order,n)
        return self.term(x,z,tau,n,threshold)

    def accept(self,x,z):
        r2=z@z
        tau=4+r2
        B=exp(self.c+self.eta*tau)*expm1(self.a*tau+log1p(2*self.u*sqrt(tau)))
        scale=exp(self.log0+self.gamma*r2)
        if not scale>=1+B: raise ArithmeticError('proposal envelope')
        u=self.rng.rand()*scale
        if u>=1+B: return False
        if B<=1:
            if u<=1-B: return True
            return self.vote(x,z,tau,(u-1)/B)
        self.factories+=1
        gap=exp(-self.m*(sqrt(r2)+pi*sqrt(3)/2)-self.m**2/2)/(1+B)
        def flip():
            # p=(B-E R)/(2(1+B)). Skip the signed vote when possible.
            if self.rng.rand()*(1+B)>=B: return False
            return not self.vote(x,z,tau,2*self.rng.rand()-1)
        return not factory.double_coin(flip,gap,self.rng)

    def draw(self,seed):
        self.calls=self.factories=self.max_order=0
        self.rng=Random(seed)
        x=np.zeros(3)
        out=[]
        step=attempts=0
        while step<self.stages:
            proposals=self.rng.gaussian(self.stages-step)*self.sd
            for z in proposals:
                attempts+=1
                if self.accept(x,z):
                    x=x+self.root_time*z
                    step+=1
                    if step==self.dates[len(out)]: out.append(x)
        self.last=dict(calls=self.calls,attempts=attempts,factories=self.factories,max_order=self.max_order,
                       normals=self.rng.normals,uniforms=self.rng.uniforms,bytes_count=self.rng.bytes_count)
        return np.array(out)


def setup(b,L,H,N,dates):
    # H is unused. This interface matches the independent Euler sampler.
    s=Sampler(b,L,N)
    s.dates=dates
    return s
