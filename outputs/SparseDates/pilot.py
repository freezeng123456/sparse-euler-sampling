"""Pre-lock analytic diagnostics on constant fields only."""
from math import sqrt,pi,exp,factorial,comb
import numpy as np
import endpoint, time

b=np.array([1.95,0.,0.])
def run():
    for N in [None, 9*2048]:
        sm=endpoint.setup(lambda w:b,2,0,N)
        sm.rng=endpoint.Random(897)
        sm.calls=sm.factories=sm.max_order=0
        m=sm.m*1.95/2
        z=np.array([2.8,0.,0.])
        tau=4+z@z
        for n in (1,2,3):
            k=n//2
            Bn=exp(sm.c+sm.eta*tau)*(sm.a*tau)**k/factorial(k)*(2*sm.u*sqrt(tau) if n%2 else 1.)
            if N is None:
                true=m**n/factorial(n)*[1,z[0],z[0]**2-1,z[0]**3-3*z[0]][n]
            else:
                M=sm.M
                true=comb(M,n)*sum((-1)**(n-j)*comb(n,j)*exp(j*m*z[0]/M-.5*(j*m/M)**2) for j in range(n+1))
            draws=np.array([sm.term(np.zeros(3),z,tau,n,None)*Bn for _ in range(8192)])
            se=draws.std(ddof=1)/sqrt(len(draws))
            print('N n exact estimate SE nullZ',N,n,true,draws.mean(),se,(draws.mean()-true)/se)
        r=5.2 if N else 6.6
        z=np.array([r,0.,0.])
        p=exp(m*r-.5*m*m-sm.log0-sm.gamma*r*r)
        B=2048
        mean=sum(sm.accept(np.zeros(3),z) for _ in range(B))/B
        print('rare endpoint',N,'factories',sm.factories,'analytic',p,'actual',mean,'Z',(mean-p)*sqrt(B/(p*(1-p))))
        t=time.perf_counter()
        y=sm.draw(94821)
        print('whole path',N,sm.last,'seconds',time.perf_counter()-t,'residual endpoint',y[-1]-b)
if __name__=='__main__': run()
