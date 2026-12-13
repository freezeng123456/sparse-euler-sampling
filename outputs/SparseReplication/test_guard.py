"""V2 guard-only regression on the two adversarial tail proposals."""
import rebuilt
for N,r in ((None,80),(32*2048,50)):
    s=rebuilt.setup(lambda x:(0.,0.,0.),2,None,N,(2048,))
    try:
        s.accept(14,(r,0.,0.),stage=2)
    except FloatingPointError as exc:
        print("stage 2",N,r,repr(exc),s.last['factory_inputs'])
        assert s.last['factory_inputs']==0
    else:
        raise AssertionError("did not trap extreme factory input")
