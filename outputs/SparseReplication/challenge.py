import csv, json
import numpy as np
from experiment import measure,inputs,MAXN
from assess import metrics,energy
import rebuilt,blind

def raw_euler(field,dates,seed):
    rng=np.random.default_rng(seed)
    Z=rng.standard_normal((2048,3))*np.sqrt(1/2048)
    x=np.zeros(3)
    path=[]
    for i,z in enumerate(Z,1):
        x+=np.asarray(field.b(x))/2048+z
        if i==dates[len(path)]: path.append(x.copy())
    return np.array(path)

def test(job,j,N,count,arms):
    field,dates=inputs(j)
    t=np.array(dates)/2048
    obs={}
    stats=[]
    for arm_id,arm in enumerate(arms):
        paths=[]
        calls=0
        scores=[]
        for i in range(count):
            seed=380290017+job*100000+2*i+arm_id
            if arm=='raw':
                x=raw_euler(field,dates,seed)
                calls+=2048
            else:
                row,x=measure(j,N,arm,seed)
                calls+=row['calls']
            paths.append(x)
        x=np.asarray(paths)
        obs[arm]=x
        print(job,arm,'paths',count,'simulation calls',calls,'extra validation calls',0 if arm=='raw' else len(t)*count)
        stats.append(metrics(x,t,np.zeros(count))[1])
        if j==3:
            R=(x*x).sum(axis=2)
            k=np.argmin(abs(t[:-1]-.5)); s=t[k]
            scale=1+2*(1-s)
            v=(np.exp(-R[:,-1])-scale**(-1.5)*np.exp(-R[:,k]/scale))*np.exp(-R[:,k]*.5)
            for name,vec,lo,hi in [('laplace',v,-(1-s)*field.L**2/N,0),('radius',R[:,-1],3.,3.+field.L**2/N)]:
                m,se=vec.mean(),vec.std(ddof=1)/np.sqrt(count)
                print(name,'mean se lo hi z',m,se,lo,hi,(m-np.clip(m,lo,hi))/se)
    print(job,'energy, permutation p',energy(*stats,np.random.default_rng(982751+job)),flush=True)
    np.savez('challenge_%d.npz'%job,**obs)

test(8,1,2**22,512,['rebuilt','leap'])
test(7,3,2048,1024,['rebuilt','raw'])
for N in [MAXN,None]:
    for j in [1,2,3,4]:
        m,dates=inputs(j)
        seed=2593989+j+100*int(N is None)
        sm=rebuilt.setup(m.b,m.L,m.H,N,tuple(range(1,2049)))
        full=sm.draw(seed)
        for d in blind.schedules:
            other=rebuilt.setup(m.b,m.L,m.H,N,d)
            assert np.array_equal(full[np.asarray(d)-1],other.draw(seed))
            assert sm.last==other.last
        print('identical path selections and all counters',N,j,sm.last['calls'])
