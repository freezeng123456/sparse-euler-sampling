import numpy as np
import importlib.util as u
import controls, original, historical, leap, shear
from pathlib import Path

def load(fn):
    sp=u.spec_from_file_location('frozen',fn)
    mod=u.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod
def f(x): return [0.,0.,np.sin(x[0]+x[1])]
r=load('../HolderDrift/reference.py')
s=load('../HolderDrift/structured.py')
e=load('../SparseDates/endpoint.py')
field=historical.cases()[0]
for N in [2048,2**20]:
    for a,b in [(r.setup(field.b,1,4,N),leap.setup(field.b,1,4,N,controls.REGULAR)),
                (s.setup(f,1,2,N,[[1,0,0],[0,1,0]],[0,0,1]),shear.setup(f,1,2,N,controls.REGULAR)),
                (e.setup(f,1,2,N),original.setup(f,1,2,N,controls.REGULAR))]:
        for seed in [203,97]:
            assert np.array_equal(a.draw(seed),b.draw(seed))
            assert a.last==b.last
print('16-date adapters exactly match frozen arrays and counters at two chain lengths and two seeds')
for N in [2048,2**18,None]:
    for mod in ([leap] if N else [])+[original,shear]:
        sm=mod.setup(f,1,2,N,controls.CALENDAR)
        g=sm.draw(835)
        assert g.shape==(len(controls.CALENDAR),3) and np.isfinite(g).all()
        print(mod.__name__,N,g[-1])
