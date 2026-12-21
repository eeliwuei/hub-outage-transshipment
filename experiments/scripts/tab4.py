import numpy as np, glob, os, json
A='arr/'
def L(t):
    z=np.load(A+t+'.npz'); k=[x for x in z.files if z[x].ndim==1 and len(z[x])==20000]
    key='reward' if 'reward' in z.files else ('R' if 'R' in z.files else k[0])
    return z[key].astype(float)
z=np.load(A+'N10_full_B5.npz'); print('keys',z.files,[z[k].shape for k in z.files])
def ms(x): return x.mean(), x.std(ddof=1)/np.sqrt(len(x))
def sh(N,obs,suf=''):
    return np.mean([L(f'N{N}_{obs}_shdpo2{suf}_s{s}') for s in range(5)],axis=0), [L(f'N{N}_{obs}_shdpo2{suf}_s{s}').mean() for s in range(5)]
def diff(a,b,name):
    d=a-b; m,s=ms(d); print(f'   {name:42s} {m:9.2f} [{m-1.96*s:8.2f},{m+1.96*s:8.2f}]')
for N in (10,20,50):
    print('=== N',N)
    R={}
    for k in ['policy3','B5','B6']:
        R['full_'+k]=L(f'N{N}_full_{k}')
    R['full_sh'],fs=sh(N,'full')
    kinds=['policy3','P3_no_probe','B6-belief','B5-belief','B5-belief-r1','B4-belief']+(['P3_refit','P3_refit_no_probe'] if N<50 else [])
    for k in kinds: R['hid_'+k]=L(f'N{N}_hidden_{k}')
    R['hid_sh'],hs=sh(N,'hidden'); R['hid_shp'],hp=sh(N,'hidden','_probe')
    for k,v in R.items():
        m,s=ms(v); print(f' {k:24s} {m:9.2f} (SE {s:5.2f})')
    print('  seeds full',np.round(fs,1),'hid',np.round(hs,1),'hid+probe',np.round(hp,1))
    diff(R['full_policy3'],R['full_sh'],'full: planner - learned')
    diff(R['hid_policy3'],R['hid_shp'],'hid: planner - learned+probe')
    diff(R['hid_policy3'],R['hid_B6-belief'],'hid: planner - B6bel')
    diff(R['hid_shp'],R['hid_sh'],'learned probe gain')
    diff(R['hid_policy3'],R['hid_P3_no_probe'],'planner probe gain (unrefit)')
    diff(R['hid_sh'],R['hid_P3_no_probe'],'learned - planner noprobe (unrefit)')
    diff(R['hid_sh'],R['hid_B6-belief'],'learned - B6bel')
    diff(R['hid_shp'],R['hid_B6-belief'],'learned+probe - B6bel')
    diff(R['hid_P3_no_probe'],R['hid_B6-belief'],'planner noprobe(unrefit) - B6bel')
    if N<50:
        diff(R['hid_P3_refit'],R['hid_P3_refit_no_probe'],'planner probe gain (refit both)')
        diff(R['hid_sh'],R['hid_P3_refit_no_probe'],'learned - planner noprobe refit')
        diff(R['hid_P3_refit_no_probe'],R['hid_B6-belief'],'planner noprobe refit - B6bel')
        diff(R['hid_P3_refit'],R['hid_policy3'],'refit planner - archived planner')
    for s in range(5):
        diff(L(f'N{N}_hidden_shdpo2_s{s}'),R['hid_P3_refit_no_probe'] if N<50 else R['hid_P3_no_probe'],f'  seed{s} learned - planner noprobe')
