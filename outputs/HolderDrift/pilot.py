import numpy as np
from time import perf_counter
import sparse
def b(x):
    return np.sin(np.roll(x,1))*0.5
def run():
    N=256
    s=sparse.setup(b,1,1.5,N)
    approx=sparse.setup(b,1,1.5,N,full=False)
    data=[]
    for i in range(1024):
        y=s.draw(8100+i)
        if i<12: assert np.array_equal(y[15::16],approx.draw(8100+i))
        allx=np.vstack((np.zeros(3),y))
        z=np.diff(allx,axis=0)*16-np.sin(np.roll(allx[:-1],1,axis=1))/32
        data.append(np.r_[z.sum(axis=0)/16,
                          ((z*z).sum(axis=0)-N)/np.sqrt(2*N),
                          (z[1:]*z[:-1]).sum(axis=0)/np.sqrt(N-1),
                          (z*np.roll(z,1,axis=1)).sum(axis=0)/16])
    print('12/12 sparse and full exact agreement')
    print('1024 full paths of 256 steps, recovered innovation null Z',np.mean(data,axis=0)*32)
    for n,full in [(2**22,True),(2**36,False)]:
        t=perf_counter()
        s=sparse.setup(b,1,1.5,n,full=full)
        x=s.draw(532)
        print(n,s.last,'seconds=',perf_counter()-t,x[-1])
if __name__=='__main__': run()
