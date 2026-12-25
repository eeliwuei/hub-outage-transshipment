"""Effect on out_versions.json of valuing a delivered unit at the order cost less 1 instead of 9. Run from experiments/."""
import sys,json,numpy as np; sys.path.insert(0,'single_hub_model')
from model_versions import pair,rank; from lateral_cases import CASES
from concurrent.futures import ProcessPoolExecutor
D=json.load(open('single_hub_model/out_versions.json')); names=[c[0] for c in CASES]
if __name__=='__main__':
    J=[(v,n,dict([x for x in D['rows'] if x['kind']=='env' and x['version']==v and x['case']==n][0]['kw'],w={'cost5':4.,'cost20':19.}[n])) for v in('none','same','ahead') for n in('cost5','cost20')]
    with ProcessPoolExecutor(6) as e: R=list(e.map(pair,[j[2] for j in J]))
    obs=np.array([json.load(open(f'environments/{n}/exp1.json'))['gain_vs_noprobe_refit']['mean'] for n in names])
    for v in('none','same','ahead'):
        g=np.array([[x for x in D['rows'] if x['kind']=='env' and x['version']==v and x['case']==n][0] for n in names]); g=np.array([x['gain']*x['hubs'] for x in g]); g2=g.copy()
        for (vv,n,k),r in zip(J,R):
            if vv==v: g2[names.index(n)]=r['gain']*2
        for t,h in(('w=9',g),('w=c-1',g2)): print(v,t,'cost5 %.0f cost20 %.0f'%tuple(100*h[names.index(n)]/h[0] for n in('cost5','cost20')),'rank %.2f lin %.2f'%(np.corrcoef(rank(h),rank(obs))[0,1],np.corrcoef(h,obs)[0,1]))
