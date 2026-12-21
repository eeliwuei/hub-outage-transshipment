import numpy as np, json, os
T=os.path.expanduser('~/scv_route_a/work/main/route_a/out/test4/')
N=20000
def Z(t): return np.load(T+'arr/'+t+'.npz')
def J(t): return json.load(open(T+'json/'+t+'.json'))['test3']
def cvar(w,mu):
    k=w.size//20; return np.partition(w.ravel(),-k)[-k:].mean()/mu
def boot(d,seed,reps=10000):
    rng=np.random.default_rng(seed); m=np.empty(reps)
    for i in range(0,reps,40):
        b=min(40,reps-i); m[i:i+b]=d[rng.integers(0,N,size=(b,N))].mean(1)
    return np.percentile(m,[2.5,97.5])
def cvboot(wa,wbs,mu,seed,reps=2000):
    rng=np.random.default_rng(seed); out=np.empty(reps)
    for i in range(reps):
        ix=rng.integers(0,N,N); out[i]=cvar(wa[ix],mu)-np.mean([cvar(w[ix],mu) for w in wbs])
    return np.percentile(out,[2.5,97.5])
out={}
fam={'original':{('10','full'):'B5',('10','hidden'):'B4-belief',('20','full'):'B5',('20','hidden'):'B5-belief',('50','full'):'B5',('50','hidden'):'B5-belief'},
     'tuned':{(n,o):('B6' if o=='full' else 'B6-belief') for n in ('10','20','50') for o in ('full','hidden')},
     'learned':{(n,o):('shdpo2' if o=='full' else 'shdpo2_probe') for n in ('10','20','50') for o in ('full','hidden')}}
si=0
for f,m in fam.items():
    for k,(key,ref) in enumerate(m.items()):
        n,o=key; cell=f'N{n}_{o}'; a=Z(cell+'_policy3'); mu=J(cell+'_policy3')['mu_net']
        if f=='learned':
            bs=[Z(f'{cell}_{ref}_s{s}') for s in range(5)]; rb=np.mean([b['reward'] for b in bs],0); wbs=[b['windows'] for b in bs]
        else:
            b=Z(f'{cell}_{ref}'); rb=b['reward'].astype(float); wbs=[b['windows']]
        d=a['reward']-rb; ci=boot(d,20261221+k); dc=cvar(a['windows'],mu)-np.mean([cvar(w,mu) for w in wbs]); cci=cvboot(a['windows'],wbs,mu,20261221+100+k)
        row=dict(planner=a['reward'].mean(),ref=ref,refmean=rb.mean(),diff=d.mean(),se=d.std(ddof=1)/np.sqrt(N),gain=100*d.mean()/rb.mean(),ci=ci.tolist(),dcvar=dc,cvci=cci.tolist())
        if f=='tuned':
            comp={c:float(a[c].mean()-b[c].mean()) for c in ('rev','order','hold','pen','trans')}
            margin=lambda z:(z['rev']-z['order']-z['hold']-z['trans'])
            ma=margin(a); mb=margin(b); row.update(comp=comp,margin_diff=float((ma-mb).mean()),margin_gain=float(100*(ma-mb).mean()/mb.mean()),pen_share=float(100*(-comp['pen'])/d.mean()),
              check=float((a['rev']-a['order']-a['hold']-a['trans']-a['pen']).mean()-a['reward'].mean()))
        out[f'{f}|{cell}']=row
        print(f, cell, ref, '%.1f %.1f diff %.1f (%.2f) gain %.2f%% CI [%.1f, %.1f] dCVaR %.3f [%.3f, %.3f]'%(row['planner'],row['refmean'],row['diff'],row['se'],row['gain'],ci[0],ci[1],dc,cci[0],cci[1]), {k:round(v,1) for k,v in row.get('comp',{}).items()}, 'margin %.1f %.2f%% penshare %.1f chk %.2f'%(row.get('margin_diff',0),row.get('margin_gain',0),row.get('pen_share',0),row.get('check',0)) if f=='tuned' else '')
# cvar absolute levels
for n in (10,20,50):
    for o,ks in (('full',['policy3','B6']),('hidden',['policy3','B6-belief'])):
        print('cvar', n,o,[round(J(f'N{n}_{o}_{k}')['cvar95_unmet20_over_mu'],3) for k in ks],[round(J(f'N{n}_{o}_{k}')['fill_rate'],4) for k in ks])
json.dump(out,open(T+'ms_stats.json','w'),indent=1)
