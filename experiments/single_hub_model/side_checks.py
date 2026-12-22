"""Side calculations quoted in Section 4: value of a probed unit, expected cost of one probe, waits of the current-period rule and of the optimal policy without probes."""
import numpy as np, math
from model_versions import solve, pair
from probe_dp import loss_pmf
from concurrent.futures import ProcessPoolExecutor
def rel(kw): A=solve(probe=True,**kw); B=solve(probe=False,**kw); return kw, round(A['V']-B['V'],2), round(100*(A['V']-B['V'])/B['V'],2), A['region'], A['wait_before_probe']
J=[dict(version='none',f=None,w=w,n=n,r=r,c=c) for w in (9.0,52.0) for n,r,c in ((5,.1,10),(1,.1,10),(2,.1,10),(10,.1,10),(5,.15,10),(5,.05,10),(5,.1,5),(5,.1,20))]
J+=[dict(version=v,f=f,h=h) for v in ('same','ahead') for f in (4.0,12.0) for h in (.03,.0332)]
J+=[dict(version=v,f=4.0,n=n) for v in ('same','ahead') for n in (1,2,5,10)]
if __name__=='__main__':
    with ProcessPoolExecutor(12) as ex:
        for x in ex.map(rel,J): print(x)
    pmf=loss_pmf(); k=np.arange(len(pmf)); q=13; e=(np.maximum(q-k,0)*pmf).sum(); aq=9*e-10*q; print('mean loss',(k*pmf).sum(),'E(13-L)+',e,'a_q',aq,'net cost of a probe at p=.9',.9*130-.1*aq)
    pi=.03/.13
    for f in (1,2,3,4,6,8,12,12.5,16,24,42):
        for nm,t in (('same',f/(f+10)),('ahead',f/52)):
            n=0 if t>=.9 else (math.ceil(math.log((.9-pi)/(t-pi))/-math.log(.87)-1e-9) if t>pi else None); print(f,nm,round(t,3),n,end=' | ')
        print()
