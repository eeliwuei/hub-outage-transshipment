import numpy as np,os
D=os.path.expanduser('~/scv_route_a/arrays_env/')
g=lambda e:(lambda z:z['probe|reward']-z['noprobe_refit|reward'])(np.load(D+e+'.npz'))
b=g('base'); r=np.random.default_rng(5)
for a,c in (('loss2','base'),('loss4','base'),('loss4','loss2'),('hub10','base'),('fr4','base'),('fr05','base'),('hub2','base')):
    d=g(a)-g(c); print(a,'-',c,round(d.mean(),1),np.percentile([d[r.integers(0,len(d),len(d))].mean() for _ in range(5000)],[2.5,97.5]).round(1))
