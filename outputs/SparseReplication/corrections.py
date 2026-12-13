"""Counter reconciliation without changing primary records."""
import csv
with open('runs.csv') as f:
    raw=list(csv.DictReader(f))
with open('retry-audit.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['job','rep','seed','name','rejected','unit'])
    for r in raw:
        name=r['name']
        if name=='shear':
            assert int(r['dates'])==256 and int(r['trials'])>=256
            rejected=int(r['trials'])-256
            unit='outer shear proposal'
        elif name in ('rebuilt','original'):
            rejected=int(r['attempts'])-2048
            unit='transition proposal'
        elif name=='leap':
            rejected=int(r['trials'])-int(r['candidates'])
            unit='event proposal'
        else:
            rejected=0
            unit='direct'
        if name!='shear':
            assert rejected==int(r['rejections'])
        w.writerow([r['job'],r['rep'],r['seed'],name,rejected,unit])
