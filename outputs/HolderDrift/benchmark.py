import csv, math, hashlib, sys
from pathlib import Path
from time import perf_counter_ns as wall,process_time_ns as cpu
import numpy as np
import reference,reference_full,sparse,structured

TASKS=[('full',2**22,24),('sparse',2**36,16)]

def run_check(x,target,N,seed):
    full=len(x)==N
    g=np.random.default_rng([35650421,seed])
    z=x[N//16-1::N//16] if full else x
    path=np.vstack((np.zeros(3),z))
    y=path@target.drivers.T
    axis=target.axis
    velocity=4*np.diff(y,axis=0)
    assert np.max(abs(target.drivers@axis))<1e-12
    s=g.integers(0,N//16,16)/(N//16)
    ymid=y[:-1]+s[:,None]*np.diff(y,axis=0)+np.sqrt(s*(1-s))[:,None]*g.standard_normal((16,2))/4
    b=np.array([target.b(y0@target.drivers)@axis for y0 in ymid])
    r=4*np.diff(path@axis)-b/4
    scale=math.sqrt(1+target.L**2/8)
    test={'axis':r.sum()/(4*scale),'mixed':r@velocity[:,0]/(4*scale),
          'driver1':y[-1,0],'driver2':y[-1,1],
          'variation':(np.sum(velocity**2)-32)/8,
          'lag':np.sum(velocity[:-1]*velocity[1:])/math.sqrt(30)}
    if full:
        ix=g.choice(N-1,1024,replace=False)
        v=(x[ix+1]-x[ix])*math.sqrt(N)-np.array([target.b(a) for a in x[ix]])/math.sqrt(N)
        test.update(local=(np.sum(v*v)-3072)/math.sqrt(6144),skew=np.sum(v[:,0]**3-3*v[:,0])/math.sqrt(6144))
    else:
        test.update(local='',skew='')
    assert all(np.isfinite(v) for v in test.values() if v!='')
    test['check_calls']=16+1024*int(full)
    return test

def run(kind,mod,N,i,j):
    name=mod.__name__
    seed=992430+i*10+j*5000+int(kind=='sparse')*20000+{'sparse':1,'reference_full':2,'reference':2,'structured':3}[name]
    n=0
    def field(x):
        nonlocal n
        n+=1
        return target.b(x)
    t0,c0=wall(),cpu()
    target=list(unseen.cases())[j]
    L,H=target.L,target.H
    t1,c1=wall(),cpu()
    if name=='structured':
        sampler=mod.setup(field,L,H,N,target.drivers,target.axis)
    elif name=='sparse':
        sampler=mod.setup(field,L,H,N,full=kind=='full')
    else:
        sampler=mod.setup(field,L,H,N)
    setup=n
    t2,c2=wall(),cpu()
    x=sampler.draw(seed)
    t3,c3=wall(),cpu()
    assert x.shape==((N if kind=='full' else 16),3)
    assert n-setup==sampler.last['calls']
    tv=H*(3+L**2)**0.25/(2*math.sqrt(1.5)*N**0.25)
    row=dict(name=target.name,method=name,kind=kind,N=N,trial=i,seed=seed,L=L,H=H,tv=tv,
        setup_calls=setup,draw_calls=n-setup,calls=n,normals=sampler.last['normals'],uniforms=sampler.last['uniforms'],
        cases_ms=(t1-t0)/1e6,setup_ms=(t2-t0)/1e6,draw_ms=(t3-t2)/1e6,total_ms=(t3-t0)/1e6,
        setup_cpu_ms=(c2-c0)/1e6,draw_cpu_ms=(c3-c2)/1e6,cpu_ms=(c3-c0)/1e6)
    t4=wall()
    row.update(run_check(x,target,N,seed))
    row['check_ms']=(wall()-t4)/1e6
    return row

def report(rows):
    print(rows[0]['kind'],rows[0]['name'],rows[0]['method'],'joint TV bound',rows[0]['tv'],'mean SEM')
    for key in ['setup_calls','draw_calls','calls','normals','uniforms','cases_ms','setup_ms','draw_ms','total_ms','setup_cpu_ms','cpu_ms','check_ms']:
        a=np.array([x[key] for x in rows])
        print(key,round(a.mean(),5),round(a.std(ddof=1)/math.sqrt(len(a)),5))
    print('null Z or conservative',[(key,round(sum(x[key] for x in rows)/math.sqrt(len(rows)),4)) for key in
        ('axis','mixed','driver1','driver2','variation','lag','local','skew') if rows[0][key]!=''])

if __name__=='__main__':
    assert hashlib.sha256(Path('unseen.py').read_bytes()).hexdigest()=='ae64935707d7e2cf74359a32437b6200fcc598b4cf3849c04271b0eb71e024c1'
    import unseen
    # Compile each independent kernel once before timed calls.
    for name,loader in [('sparse',sparse._native),('reference',reference._kernel),
                        ('reference_full_extra',reference_full._kernel),
                        ('reference_full_base',reference_full._base._kernel)]:
        t,c=wall(),cpu()
        loader()
        print('compile',name,(wall()-t)/1e6,(cpu()-c)/1e6)
    with open('runs.csv','x') as file:
        writer=None
        for kind,N,count in TASKS:
            methods=[sparse,reference_full] if kind=='full' else [sparse,reference,structured]
            for j in range(2):
                rows={mod:[] for mod in methods}
                for i in range(count):
                    for a in range(len(methods)):
                        mod=methods[(a+i+j)%len(methods)]
                        item=run(kind,mod,N,i,j)
                        if writer is None:
                            writer=csv.DictWriter(file,fieldnames=list(item))
                            writer.writeheader()
                        writer.writerow(item)
                        file.flush()
                        rows[mod].append(item)
                for block in rows.values():
                    report(block)
