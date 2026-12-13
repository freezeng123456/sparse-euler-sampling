"""Numerical regression tests for the implementation, independent of audit.py."""
from math import comb, exp, sin, sqrt, tau, fsum, cos
from coins import Transition, Grid, miss, sample, P
import csv
import numpy as np


def test_intervals():
    nchecked = 0
    err = 0
    for H in (1,4,16,256):
        for n in (128*H, 1024*H, 65536*H):
            g = Grid(n,H)
            c = (sqrt(1+4*H)-1)/2
            for f in (lambda x:exp(c*sin(x)),lambda x:1+.25*cos(int(sqrt(H))*x)):
                t = Transition(f,n,.25)
                for u in (1,-1):
                    for j in range(33):
                        x = tau*(j+0.41)/33-tau/2
                        i = g.cell(x,g.K)
                        terms = []
                        for k,a in enumerate(g.alpha):
                            cell = g.cell(x,min(k,g.K))
                            assert cell == (i >> max(0,g.K-k))
                            q = g.mean(t,x,u,k,cell)
                            assert abs(q-P) < g.eps[k]+1.e-10
                            terms.append(a*q)
                        err = max(err,abs(fsum(terms)-t.prob(x,u)))
                        nchecked += 1
    print('mixture comparisons',nchecked,'largest error',err)
    assert err<2e-14


def test_miss():
    for e in (.02,.21):
        for q in (P-e,P+.3*e,P+e):
            for b in (1,2,4,8,16,64):
                diff = 0
                for m in range(b+1):
                    def mass(a):
                        return comb(b,m)*a**m*(1-a)**(b-m)
                    c = min(mass(P-e),mass(P+e))
                    assert abs(c-mass(P)*(1-miss(b,m,e,P)))<5e-15
                    diff += abs(mass(q)-c-mass(q)*miss(b,m,e,q))
                assert diff<4.e-14
    print('product masses PASS')


def distribution(n):
    # Independent propagation of (index, number of moves) under the clipped rule.
    r = sqrt(3/n)
    v = np.exp(.6*np.sin(.25 + r*np.arange(-n-2,n+3)))
    S = (v[2:]+v[:-2])/(2*v[1:-1])
    probs = []
    for u in (-1,1):
        R = np.roll(v,-u)[2:-2]/v[2:-2]
        probs.append(sum(np.clip(P*R*(1-P*(g-1)),0,np.minimum(1,R**2))
                         for g in (S[1:-1],np.roll(S,-u)[1:-1]))/4)
    l,rgt = [a[:,None] for a in probs]
    p = np.zeros((2*n+1,n+1))
    p[n,0]=1
    for _ in range(n):
        p = p*(1-l-rgt)+np.roll(p*l,(-1,1),axis=(0,1))+np.roll(p*rgt,(1,1),axis=(0,1))
    assert abs(p.sum()-1)<1e-13
    return p


def test_path():
    n = 128
    p = distribution(n)
    i,m = np.indices(p.shape)
    features = [i-n, m, (i-n)**2, (i>=n)&(m<=42)]
    mu = np.array([np.sum(p*f) for f in features])
    sd = np.sqrt([np.sum(p*(f-a)**2) for f,a in zip(features,mu)])
    obs = []
    for seed in range(901,901+1024):
        path, s = sample(lambda x:exp(.6*sin(x)),n,1,seed,method="batch")
        assert np.abs(np.diff(path)).max()<=1
        a,b = path[-1], np.count_nonzero(np.diff(path))
        obs.append([a,b,a*a,a>=0 and b<=42])
        assert 4*s['revealed']+8*s['exact']<=s['calls']<=8*(s['revealed']+s['exact'])
    z = (np.mean(obs,axis=0)-mu)*sqrt(len(obs))/sd
    print('exact-grid moments',mu,'observed',np.mean(obs,axis=0),'standardized differences',z)
    assert np.max(abs(z))<5.5


def recorded():
    with open('results/runs.csv') as f:
        runs = list(csv.DictReader(f))
    assert len(runs)==(8*12+4)*3+4*12
    for line in runs:
        n = int(line['n'])
        calls = int(line['calls'])
        if line['method']=='direct':
            assert calls==int(line['cache'])<=n+4
        else:
            count = int(line['revealed'])
            assert 4*count<=calls-8*int(line['exact'])<=8*count
    for line in runs[::59]:
        c = float(line['amp'])
        _,s = sample(lambda x:exp(c*sin(x)), int(line['n']),int(line['H']),int(line['seed']),
                     method=line['method'],scale=float(line['scale']))
        assert all(str(v)==line[k] for k,v in s.items())
    print('cost identities',len(runs),'replicated rows',len(runs[::59]))

if __name__=='__main__':
    test_miss()
    test_intervals()
    test_path()
    recorded()
