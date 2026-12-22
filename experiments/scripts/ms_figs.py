import json, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
E=os.path.expanduser('~/scv_route_a/envs/'); O=os.path.expanduser('~/scv_route_a/figs/'); os.makedirs(O,exist_ok=True)
envs=[('base','Base'),('rec005','Recovery 0.05'),('rec020','Recovery 0.20'),('rec030','Recovery 0.30'),('hub1','1 store per hub'),('hub2','2 stores per hub'),('hub10','10 stores per hub'),('cost5','Order cost 5'),('cost20','Order cost 20'),('loss2','Loss s.d. x2'),('loss4','Loss s.d. x4'),('fr05','Freight x0.5'),('fr2','Freight x2'),('fr4','Freight x4')]
rows=[]
for e,l in envs:
    d=json.load(open(E+e+'/work/main/route_a/out/exp1.json')); b=d['gain_vs_noprobe_refit']; c=d['cells']
    rows.append((l,b['mean'],b['ci95'][0],b['ci95'][1],c['noprobe_refit']['resume_delay_mean'],c['noprobe_refit']['reward'],c['probe']['reward'],c['probe']['order_down'],c['noprobe_refit']['order_down'],c['probe']['trans'],c['noprobe_refit']['trans']))
    print('%-18s gain %.1f [%.1f, %.1f] wait %.2f np %.1f p %.1f pct %.2f od %.1f/%.1f trans %.1f/%.1f'%rows[-1][:7]+(100*b['mean']/abs(c['noprobe_refit']['reward']),)+rows[-1][7:] if False else (l,round(b['mean'],1),[round(x,1) for x in b['ci95']],round(c['noprobe_refit']['resume_delay_mean'],2),round(c['noprobe_refit']['reward'],1),round(c['probe']['reward'],1),round(c['probe']['resume_delay_mean'],2),'od',round(c['probe']['order_down'],1),round(c['noprobe_refit']['order_down'],1),'tr',round(c['probe']['trans'],1),round(c['noprobe_refit']['trans'],1)))
fig,ax=plt.subplots(1,2,figsize=(6.85,3.5),gridspec_kw={'width_ratios':[1.15,1]})
y=np.arange(len(rows))[::-1]; g=np.array([r[1] for r in rows]); lo=np.array([r[2] for r in rows]); hi=np.array([r[3] for r in rows])
ax[0].barh(y,g,xerr=[g-lo,hi-g],color='0.6',edgecolor='k',linewidth=0.5,error_kw=dict(lw=0.8,capsize=2))
ax[0].set_yticks(y); ax[0].set_yticklabels(['%s  (%d)'%(r[0],i+1) for i,r in enumerate(rows)],fontsize=8); ax[0].set_xlabel('Probe gain per period'); ax[0].set_title('a',loc='left',fontweight='bold')
w=np.array([r[4] for r in rows]); ax[1].scatter(w,g,s=18,color='k')
# points carry the numbers shown next to the labels of panel a; offsets keep neighbouring numbers apart
OFF={3:(-10,3),1:(-4,5),2:(5,-9),9:(-13,2),10:(-13,-2),11:(5,-8),12:(6,-2),6:(5,2)}
for i,r in enumerate(rows):
    ax[1].annotate(str(i+1),(r[4],r[1]),fontsize=7,xytext=OFF.get(i+1,(4,3)),textcoords='offset points')
ax[1].set_xlabel('Wait after recovery\nwithout probes (periods)'); ax[1].set_ylabel('Probe gain per period'); ax[1].set_title('b',loc='left',fontweight='bold'); ax[1].set_xlim(0,8.6)
print('corr gain vs wait', np.corrcoef(w,g)[0,1], 'spearman', np.corrcoef(np.argsort(np.argsort(w)),np.argsort(np.argsort(g)))[0,1])
fig.tight_layout(); fig.savefig(O+'Fig1.pdf'); fig.savefig(O+'Fig1.png',dpi=200)
fig,ax=plt.subplots(1,2,figsize=(6.85,3.0))
for k,N in enumerate((10,20)):
    G=[];H=[]
    for t in range(1,11):
        d=json.load(open(E+'t%d_%02d/work/main/route_a/out/exp_test4.json'%(N,t))); b=d['gain_vs_noprobe_refit']; h=d['noprobe_refit_minus_b6']
        G.append((b['mean'],b['ci95'][0],b['ci95'][1])); H.append((h['mean'],h['ci95'][0],h['ci95'][1]))
    G=np.array(G);H=np.array(H);x=np.arange(1,11)
    ax[k].errorbar(x-0.12,G[:,0],yerr=[G[:,0]-G[:,1],G[:,2]-G[:,0]],fmt='o',ms=4,color='k',capsize=2,lw=0.8,label='Probe gain (planner)')
    ax[k].errorbar(x+0.12,H[:,0],yerr=[H[:,0]-H[:,1],H[:,2]-H[:,0]],fmt='s',ms=4,mfc='w',color='k',capsize=2,lw=0.8,label='No-probe planner minus B6-belief')
    ax[k].axhline(0,color='0.5',lw=0.6,ls='--'); ax[k].set_xticks(x); ax[k].set_xlabel('Topology'); ax[k].set_title('ab'[k],loc='left',fontweight='bold'); ax[k].set_ylabel('Reward difference per period')
    ax[k].text(0.98,0.5,'%d stores'%N,transform=ax[k].transAxes,ha='right',fontsize=8)
ax[0].legend(fontsize=7,loc='center left',frameon=False)
fig.tight_layout(); fig.savefig(O+'Fig2.pdf'); fig.savefig(O+'Fig2.png',dpi=200)
