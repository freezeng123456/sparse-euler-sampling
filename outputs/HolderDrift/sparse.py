"""One dyadic Euler tree in dimension three. No structure required of b."""
import os, subprocess, tempfile
import ctypes as c
from pathlib import Path
from functools import lru_cache
import numpy as np

Field=c.CFUNCTYPE(c.c_int,c.c_double,c.c_double,c.c_double,c.POINTER(c.c_double))

@lru_cache(maxsize=1)
def _native():
    with tempfile.TemporaryDirectory() as tmp:
        out=os.path.join(tmp,'sparse.so')
        subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-O3','-fPIC','-shared',
                        str(Path(__file__).with_name('sparse.cpp')),'-o',out],check=True)
        f=c.CDLL(out).sample_tree
    f.argtypes=[Field,c.c_double,c.c_double,c.c_double,c.c_int64,c.c_uint64,c.c_void_p,c.c_void_p,c.c_void_p]
    f.restype=c.c_int
    return f


class Sampler:
    def __init__(self,b,L,H,N,alpha=.5,full=True):
        assert L>0 and H>0 and 0<alpha<=1 and 16<=N<=2**48 and not N&(N-1)
        self.N,self.L,self.H,self.alpha,self.full=N,L,H,alpha,full
        self.native=_native()
        self.setup_calls=0
        @Field
        def read(x,y,z,out):
            try:
                v=b(np.array([x,y,z]))
                out[0],out[1],out[2]=v
                return 0
            except BaseException as error:
                self.error=error
                return 1
        self.read=read

    def draw(self,seed):
        n=self.N
        if self.full:
            g=np.random.default_rng(np.random.SeedSequence([seed,193501]))
            states=g.standard_normal((n,3))
            flags=np.zeros(n,dtype=np.uint8)
        else:
            states=np.empty((16,3))
            flags=None
        counts=np.zeros(6,dtype=np.int64)
        status=self.native(self.read,self.L,self.H,self.alpha,n,seed,states.ctypes.data,
                            flags.ctypes.data if self.full else None,counts.ctypes.data)
        if status==1:
            raise self.error
        if status:
            raise ArithmeticError('tree error',status)
        self.last=dict(zip(('attempts','active','normals','uniforms','calls','blocks'),map(int,counts)))
        if self.full:
            self.last['normals']+=3*n
        return states


def setup(b,L,H,N,alpha=.5,full=True):
    return Sampler(b,L,H,N,alpha,full)
