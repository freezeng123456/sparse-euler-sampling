"""Analytic calibration inputs. The formula-aware controls have extra information."""
import math
import numpy as np

REGULAR=tuple(range(128,2049,128))
CALENDAR=(1,3,19,63,128,330,512,997,1024,1301,1664,2019,2048)

class Mix:
    name='two_velocities'
    dates=CALENDAR
    a=np.array([.4,-.8,.8])
    L=1.201
    H=math.sqrt(2*L**3)
    @staticmethod
    def b(x):
        return Mix.a*math.tanh(float(x@Mix.a))

class Constant:
    name='fixed_velocity'
    dates=CALENDAR
    a=Mix.a
    L=1.201
    H=0.
    @staticmethod
    def b(x):
        return Constant.a

class Direct:
    def __init__(self,model):
        self.mix=model is Mix
        self.a=model.a
        self.dt=np.diff((0,)+model.dates)[:,None]/2048
    def draw(self,seed):
        rng=np.random.default_rng(seed)
        m=len(self.dt)
        sign=-1. if self.mix and rng.random()<.5 else 1.
        self.last={'calls':0,'uniforms':int(self.mix),'normals':3*m}
        return (rng.standard_normal((m,3))*np.sqrt(self.dt)+sign*self.dt*self.a).cumsum(axis=0)
