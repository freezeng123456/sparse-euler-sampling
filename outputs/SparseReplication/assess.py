"""Comparison on matched laws only. Full results go to CSV."""
import csv
from pathlib import Path
import numpy as np
from experiment import inputs,plan
from controls import Mix

def save(name,data):
    with open(name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader(); w.writerows(data)

def summaries(rows):
    table=[]
    for job,(field,N,count,names) in enumerate(plan()):
        for arm in names:
            group=[r for r in rows if int(r['job'])==job and r['name']==arm]
            assert len(group)==count
            rec=dict(job=job,field=field,N=N,arm=arm,n=count)
            for k in ('setup_calls draw_calls calls setup_wall_ms setup_cpu_ms draw_wall_ms draw_cpu_ms wall_ms cpu_ms normals uniforms bytes_count attempts rejections factories factory_inputs factory_accepts early illegal orders candidates reflections trials events diagnostic_calls diag_ms').split():
                v=np.asarray([float(r[k]) for r in group])
                rec[k]=v.mean()
                if k in ('calls','wall_ms','cpu_ms'):
                    rec[k+'_se']=v.std(ddof=1)/np.sqrt(count)
                    rec[k+'_median']=np.median(v)
            rec['highest']=max(int(r['max_order']) for r in group)
            table.append(rec)
    save('means.csv',table)
    rng=np.random.default_rng(6521329)
    comparisons=[]
    for job in range(len(list(plan()))):
        a,*bs=[r for r in table if r['job']==job]
        def group(name,k):
            return np.array([float(r[k]) for r in rows if int(r['job'])==job and r['name']==name])
        ind=rng.integers(a['n'],size=(4000,a['n']))
        for b in bs:
            z=dict(job=job,field=a['field'],N=a['N'],other=b['arm'])
            for k in ('calls','wall_ms','cpu_ms'):
                other=group(b['arm'],k)
                own=group('rebuilt',k)
                z[k+'_ratio']=other.mean()/own.mean()
                z[k+'_lo'],z[k+'_hi']=np.quantile(other[ind].mean(axis=1)/own[ind].mean(axis=1),[.025,.975])
                z[k+'_wins']=int((own<other).sum())
            comparisons.append(z)
    save('ratios.csv',comparisons)

def metrics(x,t,score):
    dt=np.diff(np.r_[0.,t])
    d=np.diff(x,axis=1,prepend=np.zeros((len(x),1,3)))
    z=d/np.sqrt(dt)[None,:,None]
    e=x[:,-1]
    j=np.argmin(np.abs(t[:-1]-.5))
    bridge=(x[:,j]-t[j]*e)/np.sqrt(t[j]*(1-t[j]))
    vals=dict(x=e[:,0],y=e[:,1],z=e[:,2],rad=(e*e).sum(axis=1),score=score,
              int_y=x[:,:,1]@dt,early=z[:,0,0],lag=(d[:,1:]*d[:,:-1]).sum(axis=(1,2)),
              qv=(d*d).sum(axis=(1,2)),cross=(z[:,1:,2]*z[:,:-1,0]).mean(axis=1),
              bridge_x=bridge[:,0],bridge_xy=bridge[:,1]*e[:,0],
              characteristic=np.sin(e[:,0]+x[:,j,1]-bridge[:,2]),tail=(np.sqrt(vals0(e))>2).astype(float))
    return vals,z.reshape(len(x),-1)

def vals0(e):
    return (e*e).sum(axis=1)

def energy(x,y,rng):
    # Biased energy distance, randomization valid under exchangeability.
    x=np.vstack([x,y])
    n=len(x)//2
    h=(x*x).sum(axis=1)
    matrix=np.sqrt(np.maximum(0,h[:,None]+h[None,:]-2*(x@x.T)))/np.sqrt(x.shape[1])
    np.fill_diagonal(matrix,0.)
    tags=np.ones((1000,2*n))
    tags[:,:n]=-1.
    for row in tags[1:]:
        rng.shuffle(row)
    v=-np.einsum('ij,ij->i',tags@matrix,tags)/(n*n)
    return v[0],(1+sum(v[1:]>=v[0]))/1000

def zstat(x,y):
    d=np.mean(x)-np.mean(y)
    se=np.sqrt(x.var(ddof=1)/len(x)+y.var(ddof=1)/len(y))
    return d/se if se else (0 if d==0 else np.inf)

def check(rows):
    stats,tests,truth=[],[],[]
    added=0
    for job,(j,N,n,names) in enumerate(plan()):
        field,dates=inputs(j)
        t=np.array(dates)/2048
        paths=np.load('paths_%02d.npz'%job)
        vals={}
        for name in names:
            x=paths[name]
            assert x.shape==(n,len(t),3)
            scores=np.array([float(r['score']) for r in rows if int(r['job'])==job and r['name']==name])
            vals[name]=metrics(x,t,scores)
            def known(key,y,lo=0.,hi=None):
                v=np.mean(y)
                se=np.std(y,ddof=1)/np.sqrt(n)
                gap=v-np.clip(v,lo,lo if hi is None else hi)
                truth.append(dict(job=job,arm=name,test=key,mean=v,se=se,lo=lo,hi=lo if hi is None else hi,
                                  z=gap/se if se else 0. if not gap else np.inf))
            if j in (0,3):
                R=(x*x).sum(axis=2)
                known('radius',R[:,-1],3.,3.+(field.L**2/N if N else 0.))
                k=np.argmin(abs(t[:-1]-.5)); s=t[k]
                scale=1+2*(1-s)
                resid=(np.exp(-R[:,-1])-scale**(-1.5)*np.exp(-R[:,k]/scale))*np.exp(-.5*R[:,k])
                known('weighted_laplace',resid,-(field.L**2*(1-s)/N if N else 0.),0.)
                known('growth',(R[:,-1]-R[:,k]-3*(1-s))*np.exp(-R[:,k]),0.,field.L**2*(1-s)/N if N else 0.)
                if j==3 and not N:
                    known('orbit_gaussian',np.cos(x[:,-1,0]+x[:,-1,2]),np.exp(-1.))
            if j in (5,6):
                a=Mix.a
                y=x if j==5 else x-t[None,:,None]*a
                u=y@(a/np.linalg.norm(a))
                q=np.linalg.norm(a) if j==5 else 0.
                known('projection',u[:,-1])
                known('variance',(u[:,-1])**2,1+q*q)
                known('characteristic',np.cos(u[:,-1]),np.exp(-.5)*np.cos(q))
                k=np.argmin(abs(t-.5)); s=t[k]
                known('joint',u[:,k]*u[:,-1],s*(1+q*q))
                br=(u[:,k]-s*u[:,-1])/np.sqrt(s*(1-s))
                known('bridge_square',br**2,1.)
                known('bridge_endpoint',br*u[:,-1])
                known('bridge_joint_cf',np.cos(br+u[:,-1]),np.exp(-1)*np.cos(q))
                drift=q*np.tanh(q*u[:,k])
                known('conditional',(u[:,-1]-u[:,k]-drift*(1-s))*np.tanh(u[:,k]))
            if j==4:
                # Shear, t=1, use stable geometric sums and continuous integrals.
                a=6.; r=a*a
                if N:
                    den=-np.expm1(-r/N)
                    integ=(1-den-np.exp(-r)*(1+(N-1)*den))/(N*N*den**2)
                else: integ=(1-(1+r)*np.exp(-r))/r**2
                known('driver_response',x[:,-1,1]*x[:,-1,2],field.L*a*integ)
                known('free_drivers',(x[:,-1,:2]**2).sum(axis=1),2.)
            if j==2 and N==2048:
                assert list(dates[:2])==[1,2]
                b0=np.asarray(field.b(np.zeros(3)))
                b1=np.array([field.b(xi[0]) for xi in x])
                added+=n+1
                e0=(x[:,0]-b0/N)*np.sqrt(N)
                e1=(x[:,1]-x[:,0]-b1/N)*np.sqrt(N)
                known('innov_lag',(e0*e1).sum(axis=1))
                known('innov_norm',(e1**2).sum(axis=1),3.)
                known('innov_joint_cf',np.cos(e0[:,1]+e1[:,2]),np.exp(-1))
        for k,name in enumerate(names[1:],1):
            v,x=vals['rebuilt']
            w,y=vals[name]
            for key in v:
                stats.append(dict(job=job,other=name,test=key,rebuilt=np.mean(v[key]),other_mean=np.mean(w[key]),z=zstat(v[key],w[key])))
            e,p=energy(x,y,np.random.default_rng(914077+job*100+k))
            tests.append(dict(job=job,other=name,energy=e,p=p))
    for fn,data,key in [('checks',stats,'z'),('truth',truth,'z'),('energy',tests,'p')]:
        save(fn+'.csv',data)
        print(fn,len(data),max(data,key=lambda r:abs(r[key])) if key=='z' else min(data,key=lambda r:r[key]))
        for r in data:
            if abs(r[key])>4 or key=='p' and r[key]<=.001: print('FLAG',r)
    print('extra validation drift calls',added)

if __name__=='__main__':
    with open('runs.csv') as f:
        rows=list(csv.DictReader(f))
    assert not Path('failures.jsonl').read_text()
    summaries(rows)
    check(rows)
