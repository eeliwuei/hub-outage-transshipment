"""Probability that an open hub delivers nothing when the test quantity goes to the rule's store, to a random store, or is divided (Section 7.1)."""
import sys,json,os,numpy as np
H=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'); os.chdir(H); sys.path.insert(0,'policy3'); sys.argv=['x']
from planner3 import Kit,C
def lr(t,w): x=t*w/w.sum();k=np.floor(x+1e-9);r=int(round(t-k.sum()));k[np.argsort(-(x-k),kind='stable')[:r]]+=1;return k
for N,f in((10,'experiments/environments/base/cma_N10_hidden_c.npz'),(20,'experiments/topologies/b20/cma_N20_hidden_c.npz')):
    z=np.load(f); rho=json.loads(str(z['probe']))['rho']; k=Kit(N,bool(z['lump'])); mu=np.asarray(k.nt.mu)
    no=lambda i,q: float(k.pL[i][np.arange(len(k.pL[i]))>=q].sum())
    for g in range(k.G):
        m=np.nonzero(k.nt.hub_of==g)[0]; j=m[np.argmin(k.LS[m])]; q=np.ceil(rho*k.LS[j]); a=lr(q,mu[m])
        print(N,'hub',g,'q',q,'single %.3f'%no(j,q),'random avg %.3f'%np.mean([no(i,q) for i in m]),'divided %.3f'%np.prod([no(i,x) for i,x in zip(m,a)]),a.tolist())
