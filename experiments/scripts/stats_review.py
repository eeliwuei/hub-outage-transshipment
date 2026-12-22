"""Paired contrasts for the experiments added after review: hybrid, size x stores, wrong filter, refits without shipments, rollout."""
import numpy as np, json, os, glob
R=os.path.expanduser('~/scv_route_a/'); T=R+'work/main/route_a/out/test4/'
L=lambda t: np.load(T+'arr/'+t+'.npz')
rw=lambda t: L(t)['reward'].astype(float)
def ci(d,reps=10000,seed=20261224):
    n=len(d); rng=np.random.default_rng(seed); m=np.empty(reps)
    for i in range(0,reps,40):
        b=min(40,reps-i); m[i:i+b]=d[rng.integers(0,n,size=(b,n))].mean(1)
    return np.percentile(m,[2.5,97.5]).round(1).tolist()
out={}
def con(g,name,x,y):
    d=x-y; r=dict(x=round(x.mean(),1),y=round(y.mean(),1),diff=round(d.mean(),1),ci=ci(d),pct=round(100*d.mean()/y.mean(),2)); out.setdefault(g,{})[name]=r; print(g,'|',name,r,flush=True)
BP={10:'neutral_Vp1',20:'neutral_Rp0'}; BN={10:'P3_refit_no_probe',20:'neutral_Rn0'}
for n in (10,20):
    h=f'N{n}_hidden_'; g=f'N{n}'
    rule=rw(h+'P3_refit'); best=rw(h+BP[n]); nop=rw(h+BN[n]); b6=rw(h+'B6-belief'); hy=rw(h+'hybrid'); p1=rw(h+'priced_P1')
    lp=np.mean([rw(h+f'shdpo2_probe_s{s}') for s in range(5)],0)
    con(g,'hybrid - best no-probe',hy,nop); con(g,'best rule - hybrid',best,hy); con(g,'first rule - hybrid',rule,hy); con(g,'hybrid - B6-belief',hy,b6); con(g,'hybrid - learned+probe',hy,lp)
    con(g,'P1 - hybrid',p1,hy); con(g,'best rule - B6-belief',best,b6); con(g,'best rule - learned+probe',best,lp)
    con(g,'best rule - best without separate probe step',best,np.maximum.reduce([hy]) )
    for a in ('one_mu','one_full','all_small','all_mu','all_full','dpsim'):
        x=rw(h+'ext_'+a); con(g,a+' - best no-probe',x,nop); con(g,'rule - '+a,rule,x)
    con(g,'dpsim - P1',rw(h+'ext_dpsim'),p1)
    for m in ('rec0.05','rec0.20','haz2','haz0.5'):
        con(g,'wrong filter '+m,rw(h+f'ext_mis{m}p'),rw(h+f'ext_mis{m}n'))
    for s in '01':
        S=R+f'envs/nosh{n}/work/main/route_a/out/nosh/N{n}_R'; xp=np.load(S+f'p{s}.npz')['reward'].astype(float); xn=np.load(S+f'n{s}.npz')['reward'].astype(float)
        con(g,f'no shipments gain seed {s}',xp,xn); con(g,f'with minus without shipments seed {s}',rw(h+f'neutral_Rp{s}')-rw(h+f'neutral_Rn{s}'),xp-xn)
# rollout, first 400 episodes
h='N10_hidden_'; M={}
for b in ('noprobe','rule'):
    f=glob.glob(T+f'arr/rollout_N10_{b}_test4_M100_H25.npz')
    if f: M[b]=np.load(f[0])['reward'].astype(float)
n0=400
for b,x in M.items():
    for t in ('P3_refit','P3_refit_no_probe','priced_P1','hybrid'): con('rollout',f'{b} base - {t}',x[:n0],rw(h+t)[:n0])
json.dump(out,open(T+'stats_review.json','w'),indent=1)
