"""Frozen sparse transfer. Uses the earlier two general-purpose comparators."""
import csv, hashlib, math, sys
from pathlib import Path
from time import perf_counter_ns as wall,process_time_ns as cpu
import numpy as np
import endpoint

sys.path.append(str(Path(__file__).resolve().parents[1]/'HolderDrift'))
import sparse, reference, unseen
N=2**36
MODES=['endpoint','continuous','tree','reference']
def measure(mode,i,target):
    blind_test=target==2
    seed=3602581+100000*target+10*i+MODES.index(mode)
    count=0
    def oracle(x):
        nonlocal count
        count+=1
        return case.b(x)
    t0,c0=wall(),cpu()
    case=list(blind.cases())[0] if blind_test else list(unseen.cases())[target]
    inputs=oracle,case.L,case.H
    if mode=='tree': sm=sparse.setup(*inputs,N,full=False)
    elif mode=='reference': sm=reference.setup(*inputs,N)
    else: sm=endpoint.setup(*inputs,None if mode=='continuous' else N)
    setup=count
    t1,c1=wall(),cpu()
    y=sm.draw(seed)
    t2,c2=wall(),cpu()
    a=sm.last
    assert a['calls']+setup==count and y.shape==(16,3) and np.all(np.isfinite(y))
    row=dict(target=case.name,L=case.L,H=case.H,mode=mode,steps=N if mode!='continuous' else 'SDE',
             trial=i,seed=seed,setup_calls=setup,draw_calls=count-setup,calls=count,attempts=a.get('attempts',''),
             max_order=a.get('max_order',''),factories=a.get('factories',''),bytes_count=a.get('bytes_count',0),
             normals=a['normals'],uniforms=a['uniforms'],setup_ms=(t1-t0)/1e6,draw_ms=(t2-t1)/1e6,total_ms=(t2-t0)/1e6,
             setup_cpu_ms=(c1-c0)/1e6,draw_cpu_ms=(c2-c1)/1e6,cpu_ms=(c2-c0)/1e6)
    pos=np.vstack((np.zeros(3),y))
    delta=np.diff(pos,axis=0)
    b=np.asarray([case.b(x) for x in pos[:-1]])
    if blind_test:
        assert np.max(abs(np.sum(pos[:-1]*b,axis=1)))<1.e-10
    # Mean zero under Brownian noise without drift. General comparisons
    # use independent studentization, not a prespecified target moment.
    row.update(check_calls=16,score=np.sum(b*delta),qv=np.sum(delta*delta),x=y[-1,0],y=y[-1,1],z=y[-1,2],
               norm_half=(2*(y[7]@y[7])-3)/np.sqrt(6),
               norm_end=(y[-1]@y[-1]-3)/np.sqrt(6),lag=np.sum(delta[1:]*delta[:-1]),
               check_ms=(wall()-t2)/1e6)
    return row
def report(rows):
    for key in ('setup_calls','draw_calls','calls','normals','uniforms','bytes_count','factories',
                'setup_ms','draw_ms','total_ms','setup_cpu_ms','cpu_ms','score','qv','lag','norm_half','norm_end'):
        if rows[0][key]=='':
            continue
        a=np.asarray([r[key] for r in rows])
        print(key,round(a.mean(),6),round(a.std(ddof=1)/math.sqrt(len(a)),6))

if __name__=='__main__':
    assert hashlib.sha256(Path('blind.py').read_bytes()).hexdigest()=='fd7c561937110173a8fdf4f58f80e07c1bdbc48178b551963c5a7329111823e8'
    import blind
    for mod,f in [(sparse,sparse._native),(reference,reference._kernel)]:
        t=wall()
        f()
        print('compile',mod.__name__,(wall()-t)/1e6)
    with open('runs.csv','x') as o:
        writer=None
        for j in (2,0,1):
            sizes=[32,32,32,32] if j==2 else [16,16,0,0]
            rows={k:[] for k in MODES}
            for i in range(max(sizes)):
                for s in range(len(MODES)):
                    k=(s+i+j)%len(MODES)
                    if i>=sizes[k]: continue
                    row=measure(MODES[k],i,j)
                    if writer is None:
                        writer=csv.DictWriter(o,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    o.flush()
                    rows[MODES[k]].append(row)
            for mod,a in rows.items():
                if not a: continue
                print(a[0]['target'],mod,'mean SE')
                report(a)
            if j==2:
                for mod in MODES[1:]:
                    vals={}
                    for key in ('x','y','z','score','qv','lag','norm_half','norm_end'):
                        a,b=[np.array([r[key] for r in rows[m]]) for m in ['endpoint',mod]]
                        vals[key]=(a.mean()-b.mean())/math.sqrt((a.var(ddof=1)+b.var(ddof=1))/len(a))
                    print(mod,'independent differences in SE',vals)
