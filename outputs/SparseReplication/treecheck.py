"""Secondary controls added after primary results. Both endpoints use the same inputs."""
import csv,sys,subprocess,time,resource,json
import blind,experiment
from tree import tree
import numpy as np
from assess import metrics,energy,zstat
experiment.tree=tree
def run():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    t=time.perf_counter()
    tree._native()
    s=resource.getrusage(resource.RUSAGE_CHILDREN)
    print('compile ms',1000*(time.perf_counter()-t),1000*(s.ru_utime+s.ru_stime-r.ru_utime-r.ru_stime))
    with open('tree/runs.csv','x',newline='') as out:
        writer=None
        for j,N,count,names in experiment.plan():
            if N==0 or j>4:continue
            reps=16 if N==experiment.MAXN else 8
            samples={n:[] for n in ['tree','rebuilt']}
            for i in range(reps):
                for k in [(j+i)%2,1-(j+i)%2]:
                    name=['tree','rebuilt'][k]
                    seed=56182012+1000*(j*40+N.bit_length())+i*2+k
                    row,x=experiment.measure(j,N,name,seed)
                    row['rep']=i
                    samples[name].append(x)
                    if writer is None:
                        writer=csv.DictWriter(out,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    out.flush()
            np.savez('tree/paths_%d_%d.npz'%(j,N),**samples)
            print(j,N,'finished',flush=True)
    with open('tree/memory.jsonl','x') as f:
        for j in range(5):
            print(subprocess.check_output([sys.executable,'-B',__file__,'mem',str(j)],text=True).strip(),file=f,flush=True)
def summarize():
    with open('tree/runs.csv') as f:
        rows=list(csv.DictReader(f))
    with open('tree/table.csv','x',newline='') as f:
        writer=None
        for j,N,count,names in experiment.plan():
            if N==0 or j>4:continue
            data=np.load('tree/paths_%d_%d.npz'%(j,N))
            t=np.array(experiment.inputs(j)[1])/2048
            table={}
            tests=[]
            for n in ['tree','rebuilt']:
                group=[r for r in rows if (int(r['field']),int(r['N']),r['name'])==(j,N,n)]
                d=dict(field=j,N=N,arm=n,reps=len(group))
                for key in ['calls','wall_ms','cpu_ms','setup_wall_ms','attempts','rejections','normals','uniforms','score']:
                    vals=np.array([float(r[key]) for r in group])
                    d[key]=vals.mean()
                    if key in ('calls','wall_ms','cpu_ms'):
                        d[key+'_se']=vals.std(ddof=1)/np.sqrt(len(vals))
                        d[key+'_med']=np.median(vals)
                table[n]=d
                tests.append(metrics(data[n],t,vals))
            q,p=energy(tests[0][1],tests[1][1],np.random.default_rng(270123+11*j+N.bit_length()))
            a=max(abs(zstat(tests[0][0][k],tests[1][0][k])) for k in tests[0][0])
            for d in table.values():
                d.update(energy=q,p=p,max_z=a)
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(d))
                    writer.writeheader()
                writer.writerow(d)
            print('ratio',j,N,*[round(table['tree'][v]/table['rebuilt'][v],3) for v in ('calls','wall_ms','cpu_ms')],p,round(a,2))
if __name__=='__main__':
    if len(sys.argv)>1:
        j=int(sys.argv[-1])
        tree._native()
        print(json.dumps([j,experiment.measure(j,experiment.MAXN,'tree',6907800+j,True)]))
    else:
        run()
        summarize()
