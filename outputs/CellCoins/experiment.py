from coins import sample
from math import exp, sin, sqrt
import csv
from statistics import mean
from pathlib import Path

def run():
    fields = ('n','H','amp','method','scale','seed','calls','revealed','exact','cache','blocks','trials','M','K')
    path = Path('results')
    path.mkdir(exist_ok=True)
    with (path/'runs.csv').open('w') as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for H,c,n in [(1,.6,j) for j in (256,1024,4096,16384,65536)]+[(16,3.5,16384),(16,0.,16384),(16,.6,16384),(1,.6,262144)]:
            for method,scale in [('direct',1),('scalar',1),('batch',1)]+([('batch',8),('batch',32)] if H==1 and n in (16384,65536) else []):
                samples = []
                for seed in range(9080,9080+(4 if n>65536 else 12)):
                    _,s = sample(lambda x:exp(c*sin(x)), n,H,seed,method=method,scale=scale)
                    w.writerow(dict(n=n,H=H,amp=c,seed=seed,scale=scale,**s))
                    samples.append(s)
                print(n,H,c,method,scale,len(samples),*(round(mean(s[k] for s in samples),2) for k in ('calls','cache','blocks','trials')),flush=True)
                f.flush()

if __name__=='__main__':
    run()
