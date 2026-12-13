"""Public tests only. Run with PYTHONDONTWRITEBYTECODE=1 and one BLAS thread."""
import ctypes as c
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

import tree


here = Path(__file__).resolve().parent
old = here.parents[2] / 'outputs' / 'HolderDrift'
spec = importlib.util.spec_from_file_location('legacy', old / 'sparse.py')
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)
original_ticks = tuple(range(128, 2049, 128))
near = (1, 2, 3, 7, 63, 64, 65, 127, 128, 129, 999, 1555, 2046, 2047, 2048)
mixed = sorted(set(near) | set(original_ticks))
single_late = (2047, 2048)
schedules = [(2048,), original_ticks, single_late, mixed, list(range(1, 2049))]


def field(x):
    # Sup norm <= .07 sqrt(3), Euclidean Lipschitz constant <= .07.
    return .07 * np.sin(x[[1, 2, 0]])


def check_counts(d):
    assert d['blocks'] + d['rejections'] == d['attempts']
    assert d['blocks'] + d['leaf_tests'] + d['internal_tests'] <= d['calls']
    assert d['calls'] <= d['blocks'] + d['leaf_tests'] + 2*d['internal_tests']
    proposals = d['attempts'] + d['active'] - d['leaf_tests']
    extra = 2*d['radial_proposals'] + 3*d['radial_rejections']
    assert 3*(proposals + d['filled_midpoints']) + extra == d['normals']
    assert d['uniforms'] == (d['attempts'] + d['radial_proposals']
                             + 4*(d['active'] - d['leaf_tests'])
                             + d['internal_tests'] + d['leaf_tests'])


def compare_seeded():
    # Capacity-selected block counts below, at and above 2048.
    cases = [(2048, .15, .14), (4096, .5, .5), (4096, .5, 256.),
             (2**18, .5, .5), (2**36, .5, .5), (2**36, .5, 1.)]
    for n,L,H in cases:
        original = legacy.setup(field,L,H,n,full=False)
        baseline = [original.draw(seed) for seed in (0, 159, 2**64-1)]
        traces = []
        for i,seed in enumerate((0, 159, 2**64-1)):
            original.draw(seed)
            out = []
            for ticks in schedules:
                sm = tree.setup(field,L,H,n,ticks)
                x = sm.draw(seed)
                assert np.isfinite(x).all()
                check_counts(sm.last)
                for key, value in original.last.items():
                    extra = 3*sm.last['filled_midpoints'] if key=='normals' else 0
                    assert value + extra == sm.last[key], (key,n,H,seed,value,sm.last[key])
                idx = [j for j,t in enumerate(ticks) if t % 128 == 0]
                assert np.array_equal(x[idx], baseline[i][[ticks[j]//128-1 for j in idx]])
                out.append(sm.last['filled_midpoints'])
            traces.append(out)
        print('seeded pass N', n, 'H', H, 'blocks', original.last['blocks'], 'fills', traces)


def dense_replay():
    # An adapter around the OLD full sampler reveals its accepted active knots,
    # the fresh normal stream, and the legacy conditional midpoint scales.
    source = r'''
#include "sparse.cpp"
extern "C" void replay(Field b,int64_t n,uint64_t seed,V* path,unsigned char* known,
                       V* fresh,double* scales,int64_t* blocks){
    long long count[6]={};
    Engine s;
    s.rng.seed(seed);
    s.n=n;s.L=.3;s.H=.15;s.alpha=.5;s.field=b;s.count=count;
    s.run(path,known);
    *blocks=s.blocks;
    for(int j=0;j<s.D;j++) scales[j]=sqrt(.5*s.layer[j].q)*s.layer[j].empty_sd;
    for(int i=0;i<2048;i++) fresh[i]=s.normal3();
}'''
    with tempfile.TemporaryDirectory(dir=here) as d:
        lib = os.path.join(d,'replay.so')
        subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-fPIC','-shared','-O3',
                        '-I',str(old),'-xc++','-','-o',lib], input=source, text=True, check=True)
        replay = c.CDLL(lib).replay
    replay.argtypes = [tree.Field,c.c_int64,c.c_uint64] + [c.c_void_p]*5
    replay.restype = None
    number = filled = 0
    maxerr = 0
    for n in (2048, 8192, 65536):
        for seed in range(8):
            sm = tree.setup(field,.3,.15,n,near)
            full = np.zeros((n,3))
            seen = np.zeros(n,dtype=np.uint8)
            fresh = np.empty((2048,3))
            scales = np.zeros(40)
            blocks = np.zeros(1,dtype=np.int64)
            replay(sm.read,n,seed,*(a.ctypes.data for a in (full,seen,fresh,scales,blocks)))
            span = n//blocks[0]
            # Parent of a non-boundary step t is the interval t +/- lowbit(t).
            # Solve recursively from that midpoint up, independent of C++ descent.
            for ticks in [single_late, near, mixed, range(1,2049)]:
                sm = tree.setup(field,.3,.15,n,ticks)
                y = sm.draw(seed)
                z = {}
                def value(t):
                    if t==0:
                        return np.zeros(3)
                    if t%span==0 or seen[t-1]:
                        return full[t-1]
                    if t not in z:
                        half = t & -t
                        j = int(span//(2*half)).bit_length()-1
                        mean = (value(t-half)+value(t+half))*.5
                        z[t] = mean + fresh[len(z)]*scales[j]
                    return z[t]
                check = np.array([value(t*(n//2048)) for t in ticks])
                error = abs(check-y).max()
                assert error <= 1e-14, (n,seed,error)
                assert len(z) == sm.last['filled_midpoints']
                maxerr = max(maxerr,error)
                number += len(ticks)
                filled += len(z)
    print('dense replay pass, vectors',number,'conditional draws',filled,'max error',maxerr)


def white_noise():
    mu = np.array([.125,-.125,.0625])
    sm = tree.setup(lambda x:mu,.25,.1,2048,near)
    n = 8192
    x = np.empty((n,len(near),3))
    totals = {}
    for seed in range(n):
        x[seed] = sm.draw(seed+20000)
        check_counts(sm.last)
        for key,v in sm.last.items():
            totals[key] = totals.get(key,0)+v
    dt = np.diff([0]+list(near))[:,None]/2048.
    y = ((np.diff(x,axis=1,prepend=np.zeros((n,1,3)))-dt*mu)/np.sqrt(dt)).reshape(n,-1)
    means = abs(y.mean(axis=0)).max()*np.sqrt(n)
    cov = np.cov(y.T)
    moments = abs(cov-np.eye(y.shape[1]))*np.sqrt(n-1)
    var = np.diag(moments).max()/np.sqrt(2)
    np.fill_diagonal(moments,0)
    cor = moments.max()
    print('Gaussian joint check n',n,'max z by mean, variance, cross moment',means,var,cor)
    print('branch hits', {k:totals[k] for k in ('leaf_tests','internal_rejections',
                                                'radial_rejections','empty_roots')})
    assert max(means,var,cor) < 6.2


def errors():
    for bad in ((),(1,1,2048),(0,2048),(9,2,2048),(2047,),(2049,2048),(1.,2048)):
        try:
            tree.setup(field,.3,.15,2048,bad)
        except (TypeError,ValueError):
            continue
        raise AssertionError(bad)
    for b,exc in ((lambda x: (np.nan,0.,0.), ArithmeticError),
                  (lambda x: (1.,0.,0.), ArithmeticError),
                  (lambda x: 1/0, ZeroDivisionError)):
        try:
            tree.setup(b,.3,.15,2048,near).draw(123)
        except exc:
            continue
        raise AssertionError('field not rejected')
    print('bad schedules and bad oracle handling pass')


if __name__=='__main__':
    errors()
    compare_seeded()
    dense_replay()
    white_noise()
