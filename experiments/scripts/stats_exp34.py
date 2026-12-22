"""Statistics for the repeated refits (neutral starts) and the policies that price information. Prints and stores every contrast."""
import numpy as np, json, os
R=os.path.expanduser('~/scv_route_a/'); T=R+'work/main/route_a/out/test4/'; N=20000
def rw(t): return np.load(T+'arr/'+t+'.npz')['reward'].astype(float)
def tr(f):
    d=json.load(open(f)); r=d['rec'][d['selected']]; return r['train_eval']
def boot(d,seed,reps=10000):
    rng=np.random.default_rng(seed); m=np.empty(reps)
    for i in range(0,reps,40):
        b=min(40,reps-i); m[i:i+b]=d[rng.integers(0,N,size=(b,N))].mean(1)
    return np.percentile(m,[2.5,97.5]).round(1).tolist()
out={}
for n,env in ((10,'base'),(20,'b20')):
    P=R+f'envs/{env}/work/main/policy3/out/cma_N{n}_hidden_'; Q=R+f'envs/neutral{n}/work/main/policy3/out/cma_N{n}_hidden_'; S=R+f'envs/priced{n}/work/main/policy3/out/cma_N{n}_hidden_'
    h=f'N{n}_hidden_'
    fit={'p':{'orig':(tr(P+'c.json'),h+'P3_refit')},'n':{'orig':(tr(P+'n.json'),h+'P3_refit_no_probe')}}
    for a in 'pn':
        for s in 'RV':
            for k in '01': fit[a][s+k]=(tr(Q+s+a+k+'.json'),h+f'neutral_{s}{a}{k}')
    o=dict(fits={a:{k:dict(train=round(v[0],1),test4=round(rw(v[1]).mean(),1)) for k,v in fit[a].items()} for a in 'pn'},paired={}); sd=20261223
    def con(name,x,y,store):
        global sd2
        d=x-y; store[name]=dict(diff=round(d.mean(),1),se=round(d.std(ddof=1)/N**.5,2),ci=boot(d,sd),base=round(y.mean(),1),pct=round(100*d.mean()/y.mean(),2)); print(n,name,store[name],flush=True)
    for k in ('orig','R0','R1','V0','V1'): con('gain '+k,rw(fit['p'][k][1]),rw(fit['n'][k][1]),o['paired'])
    bp=max(fit['p'],key=lambda k:fit['p'][k][0]); bn=max(fit['n'],key=lambda k:fit['n'][k][0]); o['best_train']=dict(p=bp,n=bn); print('best train',bp,bn)
    c={}; xp=rw(fit['p'][bp][1]); xn=rw(fit['n'][bn][1]); b6=rw(h+'B6-belief'); ln=np.mean([rw(h+f'shdpo2_s{s}') for s in range(5)],0); lp=np.mean([rw(h+f'shdpo2_probe_s{s}') for s in range(5)],0)
    con('conservative gain',xp,xn,c); con('best no-probe minus B6-belief',xn,b6,c); con('learned no-probe minus best no-probe',ln,xn,c); con('best probe minus archived',xp,rw(h+'policy3'),c)
    try:
        ts={t:tr(S+t+'.json') for t in ('A8','A5')}; a=max(ts,key=ts.get); o['P2']=dict(train={k:round(v,1) for k,v in ts.items()},chosen=a,probe=json.load(open(S+a+'.json'))['rec'][json.load(open(S+a+'.json'))['selected']]['probe']); print(o['P2'])
        p1=rw(h+'priced_P1'); p2=rw(h+'priced_'+a); r=rw(h+'P3_refit')
        con('P1 minus rule (same tables)',p1,r,c); con('rule minus P2',r,p2,c); con('best rule minus P2',xp,p2,c); con('P2 minus no-probe refit',p2,rw(h+'P3_refit_no_probe'),c); con('P2 minus best no-probe',p2,xn,c); con('P1 minus best no-probe',p1,xn,c)
    except FileNotFoundError as e: print('missing',e)
    o['contrasts']=c; out[n]=o
    for a in 'pn': print(n,a,o['fits'][a])
json.dump(out,open(T+'stats_exp34.json','w'),indent=1)
