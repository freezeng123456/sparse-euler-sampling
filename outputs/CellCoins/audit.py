"""Independent exact-rational audit of overlap coins and one-dimensional range arguments."""
from fractions import Fraction as F
from itertools import product
from math import comb,prod

p=F(1,3)


def word(q,w):
    j=sum(w)
    return q**j*(1-q)**(len(w)-j)


def overlap():
    eps=F(1,12)
    l,h=p-eps,p+eps
    miss={}
    prefix={}
    q=(F(3,10),F(2,5))
    for b in (1,2,4,8,16,32):
        lo=[l**j*(1-l)**(b-j) for j in range(b+1)]
        hi=[h**j*(1-h)**(b-j) for j in range(b+1)]
        common=[min(s,t) for s,t in zip(lo,hi)]
        miss[b]=1-sum(comb(b,j)*z for j,z in enumerate(common))
        assert miss[b]==sum(comb(b,j)*abs(lo[j]-hi[j]) for j in range(b+1))/2
        assert miss[b]**2<=8*b*eps**2
        for key,u in enumerate(q):
            residual=[u**j*(1-u)**(b-j)-common[j] for j in range(b+1)]
            assert min(residual)>=0 and sum(comb(b,j)*a for j,a in enumerate(residual))==miss[b]
            if b<=4:
                for k in range(1,b+1):
                    for pre in product((0,1),repeat=k):
                        prob=F(0)
                        for rest in product((0,1),repeat=b-k):
                            j=sum(pre+rest)
                            # Sum both latent branches, including their selection probabilities.
                            prob+=(1-miss[b])*(common[j]/(1-miss[b]))
                            prob+=miss[b]*(residual[j]/miss[b])
                        prefix[key,b,pre]=prob
                        assert prob==word(u,pre)
    aggregate=F(0)
    visits=[F(0),F(0)]
    for path in product((0,1),repeat=6):
        consumed=[[],[]]
        target=F(1)
        for z in path:
            j=(len(consumed[0])+sum(consumed[1]))%2
            consumed[j].append(z)
            target*=q[j] if z else 1-q[j]
        got=F(1)
        for j in (0,1):
            visits[j]+=target*len(consumed[j])
            for b in (1,2,4):
                if len(consumed[j])>=b:
                    got*=prefix[j,b,tuple(consumed[j][b-1:2*b-1])]
        assert got==target
        aggregate+=got
    assert aggregate==1 and sum(visits)==6
    assert q[0] not in (F(0),F(1)) and q[0]-l==F(1,20)
    # A length-one residual coin has probability (q-l)/(h-l). To show
    # conditioning on the query flag is unsafe, use the second key.
    assert (q[1]-l)/(h-l)!=q[1]
    print('PASS exact overlap at six batch sizes and all 64 adaptive interleavings')
    print('query-branch success versus unconditional at q=2/5:',(q[1]-l)/(h-l),q[1])


def move(f,i,s):
    """Conditional on having drawn direction s. Auxiliary endpoint averaged."""
    R=f(i+s)/f(i)
    def coin(z):
        S=(f(z+1)+f(z-1))/(2*f(z))
        return min(F(1),R*R,max(F(0),p*R*(1-p*(S-1))))
    return (coin(i)+coin(i+s))/2


def crossing():
    # Independent of torus arithmetic. Compare the resolvent recursion with
    # an exact reflected-chain forward calculation on periodic ladders.
    for base,scale in [((1,2,1,3),F(1)),((2,3,2,4),F(11,10)),((1,1,1,1),F(1))]:
        m=len(base)
        b=2*m
        N=32
        def f(i):
            return F(base[i%m])*scale**i
        weights=[f(i)**2 for i in range(b+1)]
        conductance=[weights[i]*move(f,i,1)/2 for i in range(b)]
        for i in range(b):
            assert conductance[i]==weights[i+1]*move(f,i+1,-1)/2>0
        z=F(N,N+1)
        U=[F(1)]
        for i in range(b):
            U.append(U[-1]+sum(weights[k]*U[k] for k in range(i+1))/(N*conductance[i]))
        discount=1/U[-1]
        kappa=scale**(2*m)
        assert discount<=1/(1+F(2*m*m,N)/kappa)
        distribution=[F(1)]+[F(0)]*b
        partial=F(0)
        for t in range(1,N+1):
            nxt=[F(0)]*(b+1)
            for i,a in enumerate(distribution[:b]):
                left=move(f,i,-1)/2 if i else F(0)
                right=move(f,i,1)/2
                if i:
                    nxt[i-1]+=a*left
                nxt[i+1]+=a*right
                nxt[i]+=a*(1-left-right)
            partial+=nxt[-1]*z**t
            nxt[-1]+=distribution[-1]
            distribution=nxt
        assert sum(distribution)==1
        assert distribution[-1]*z**N<=partial<=discount
        assert partial+z**N*sum(a*u/U[-1] for a,u in zip(distribution[:b],U))==discount
    print('PASS detailed balance, exact discounted recurrence and first-hit distributions')


def large_budget():
    lam=F(3,2)
    def f(i):
        return lam**i
    right,left=move(f,0,1)/2,move(f,0,-1)/2
    drift=right-left
    assert drift==F(175,1296)
    assert right-move(lambda i:f(i)*(2 if i==2 else 1),0,1)/2==F(1,32)
    for N in (1,4,12,32):
        mass={(0,0):F(1)}
        for _ in range(N-1):
            nxt={}
            for (x,peak),v in mass.items():
                for s,q in ((1,right),(-1,left),(0,1-right-left)):
                    key=x+s,max(peak,x+s)
                    nxt[key]=nxt.get(key,F(0))+v*q
            mass=nxt
        hits=sum(v*(peak+1) for (x,peak),v in mass.items())
        assert sum(mass.values())==1
        assert sum(v*x for (x,peak),v in mass.items())==(N-1)*drift
        assert hits>=1+(N-1)*drift
        print('PASS N',N,'sum of first-hit TV charges',round(float(hits/32),8))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    overlap()
    crossing()
    large_budget()
