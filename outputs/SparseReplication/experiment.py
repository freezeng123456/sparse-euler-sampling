"""Predeclared experiment on independent fresh paths. Run with one BLAS thread."""
import csv,math,json,sys,os,resource,tracemalloc,subprocess
from pathlib import Path
from time import perf_counter_ns as wall,process_time_ns as cpu
import numpy as np
import original,leap,rebuilt,shear,controls,historical

MAXN=2**36
BASE=['rebuilt','original','leap']
SHORT=['rebuilt','leap']
METHODS=['rebuilt','original','leap','shear','analytic']
def plan():
    # Field 0 = earlier case. 1,2,3 general and 4 shear are held out.
    # Positive chain lengths are Euler. Zero denotes continuous time.
    for field in [0,1,2,3,4]:
        yield field,MAXN,24,BASE+(['shear'] if field==4 else [])
    for N in [2**11,2**22,2**28]:
        for field in [1,2,3]:
            yield field,N,16,SHORT
    for field in [0,1,2,3,4]:
        yield field,0,64,['rebuilt','original']+(['shear'] if field==4 else [])
    yield 5,0,768,['rebuilt','analytic']
    yield 6,MAXN,256,['rebuilt','leap','analytic']
    yield 6,0,256,['rebuilt','analytic']

def inputs(j):
    if j==0:
        return historical.cases()[0],controls.REGULAR
    if j>4:
        model=[controls.Mix,controls.Constant][j-5]
    else:
        import blind
        model=blind.models[j-1]
    return model,model.dates

def measure(j,N,name,seed,mem=False):
    hits=0
    def query(x):
        nonlocal hits
        hits+=1
        return m.b(x)
    if mem:
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        tracemalloc.start()
    w0,c0=wall(),cpu()
    m,dates=inputs(j)
    sm=controls.Direct(m) if name=='analytic' else globals()[name].setup(query,m.L,m.H,N or None,dates)
    prep=hits
    w1,c1=wall(),cpu()
    path=sm.draw(seed)
    c2,w2=cpu(),wall()
    if mem:
        cur,peak=tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rmax=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return dict(rss0=rss,peak_rss=rmax,traced_peak=peak,payload=path.nbytes,calls=hits)
    t=sm.last
    assert hits==prep+t['calls']
    assert path.shape==(len(dates),3) and np.isfinite(path).all()
    data=dict(field=j,N=N,law='Euler' if N else 'SDE',name=name,seed=seed,dates=len(dates),
        L=m.L,H=m.H,setup_calls=prep,draw_calls=hits-prep,calls=hits,
        setup_wall_ms=(w1-w0)/1e6,setup_cpu_ms=(c1-c0)/1e6,
        wall_ms=(w2-w0)/1e6,cpu_ms=(c2-c0)/1e6,
        draw_wall_ms=(w2-w1)/1e6,draw_cpu_ms=(c2-c1)/1e6)
    for k in ['normals','uniforms','bytes_count','attempts','rejections','factories','factory_inputs','factory_accepts',
              'max_order','early','illegal','orders','order_sum','first_reject','candidates','reflections','trials','events']:
        data[k]=t.get(k,0)
    if name in ('original','rebuilt'):
        data['rejections']=t['attempts']-2048
        assert data['rejections']==t.get('rejections',data['rejections'])
    if name=='leap':
        data['rejections']=data['trials']-data['candidates']
    data['diagnostic_calls']=len(dates)
    pos=np.vstack((np.zeros(3),path))
    b=np.asarray([m.b(x) for x in pos[:-1]])
    data['score']=float(np.sum(np.diff(pos,axis=0)*b))
    data['diag_ms']=(wall()-w2)/1e6
    return data,path

def run():
    import blind
    w,c=wall(),resource.getrusage(resource.RUSAGE_CHILDREN)
    leap._kernel()
    c1=resource.getrusage(resource.RUSAGE_CHILDREN)
    print('compile wall_ms children_cpu_ms',(wall()-w)/1e6,1000*((c1.ru_utime+c1.ru_stime)-(c.ru_utime+c.ru_stime)),flush=True)
    with open('runs.csv','x',newline='') as f,open('failures.jsonl','x') as errors:
        writer=None
        for job,(j,N,count,names) in enumerate(plan()):
            paths={name:[] for name in names}
            for i in range(count):
                for q in range(len(names)):
                    name=names[(q+i+job)%len(names)]
                    seed=71293800+job*100000+10*i+METHODS.index(name)
                    try:
                        data,path=measure(j,N,name,seed)
                    except Exception as e:
                        print(json.dumps([job,j,N,i,name,seed,repr(e)]),file=errors,flush=True)
                        continue
                    data.update(job=job,rep=i)
                    paths[name].append(path)
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=list(data))
                        writer.writeheader()
                    writer.writerow(data)
                    f.flush()
            np.savez('paths_%02d.npz'%job,**paths)
            print('finished',job,j,N,{k:len(v) for k,v in paths.items()},flush=True)

def memory():
    # Fresh processes so one sampler's peak cannot contaminate another.
    with open('memory.csv','x',newline='') as f:
        writer=None
        for job,(j,N,count,names) in enumerate(plan()):
            if N not in [MAXN,0] and j!=1: continue
            for name in names:
                seed=8198028+100*job+METHODS.index(name)
                out=subprocess.check_output([sys.executable,'-B',__file__,'one',str(j),str(N),name,str(seed)],text=True)
                d=dict(job=job,field=j,N=N,name=name,seed=seed,**json.loads(out))
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(d))
                    writer.writeheader()
                writer.writerow(d)
                f.flush()
            print('memory',job,flush=True)

if __name__=='__main__':
    if len(sys.argv)==1: run()
    elif sys.argv[1]=='memory': memory()
    else:
        import blind
        j,N,name,seed=sys.argv[2:]
        if name=='leap': leap._kernel()
        print(json.dumps(measure(int(j),int(N),name,int(seed),True)))
