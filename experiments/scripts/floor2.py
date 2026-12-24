import os,re
T=os.path.expanduser('~/scv_route_a/envs/'); src=open(T+'hy_base/work/main/policy3/planner3.py').read()
for t in ('hybrid10','hybrid20'):
    p=T+t+'/work/main/policy3/planner3.py'; s=open(p).read()
    if "'floor'" not in s: open(p,'w').write(src)
for t in ('hy_hub1','hy_hub2','hy_base','hy_hub10'):
    p=T+t+'/work/main/policy3/cma3.py'; s=open(p).read(); print(t,[l for l in s.split('\n') if 'CTM0' in l][0][:120])
s=open(T+'hybrid10/work/main/route_a/sel_orig.py').read()
i=s.index('H = {t:'); j=s.index('\n',i); s=s[:i]+'H = {}'+s[j:]
s=s.replace("t = f'G{a}{c}'","t = f'F{a}{c}'").replace("form='scaled'","form='floor'").replace('sel_orig_{N}.json','sel_floor_{N}.json')
for t in ('hybrid10','hybrid20'): open(T+t+'/work/main/route_a/sel_floor_orig.py','w').write(s)
r=os.path.expanduser('~/scv_route_a/work/main/route_a/'); s=open(r+'eval_hybrid_fits.py').read()
open(r+'eval_floor_fits.py','w').write(s.replace("== 'scaled'","== 'floor'").replace("_hidden_hybrid_{TAG}","_hidden_floor_{TAG}"))
