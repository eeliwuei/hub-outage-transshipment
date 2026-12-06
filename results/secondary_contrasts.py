"""Descriptive archival reanalysis of fixed policies and references on the held-out test3 rows."""
import argparse, json
from pathlib import Path
from statistics import NormalDist
import numpy as np
folder = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('root', nargs='?', type=Path, help='Optional full project archive root')
a = p.parse_args()
d = a.root / 'work/main/verdict/out/test3_arrays' if a.root else folder / 'test3_arrays'
report = json.loads((folder / 'verdict3.json').read_text())
selection = {r['cell']: r['ref'] for r in report['families']['strict_2E']['rows']}
npaths = 20_000
out={'scope':'Retrospective use of the archived 20,000 paired episodes per cell. Intervals condition on fitted policies; no new paths or policy selection.','panel':[],'hidden_minus_full':[]}
for n in (10,20,50):
    ds=None; perc={};infl={}
    for obs in ('full','hidden'):
        cell=f'N{n}_{obs}';ref=selection[cell];data=[]
        for tag in ('policy3',ref):
            with np.load(d/f'{cell}_{tag}.npz',allow_pickle=False) as f: z={key:f[key].astype(float) for key in ('reward','rev','order','hold','pen','trans')}
            assert all(x.shape==(npaths,) for x in z.values());np.testing.assert_allclose(z['reward'],z['rev']-z['order']-z['hold']-z['pen']-z['trans'],rtol=1e-11,atol=2e-10)
            # PRICE == PEN == 26, sold + unmet == demand. Recover integer total demand over 260 scored weeks.
            exact=(z['rev']+z['pen'])*(260/26);np.testing.assert_allclose(exact,np.rint(exact),atol=1e-6,rtol=0);counts=np.rint(exact).astype(np.int64)
            if ds is None:ds=counts
            else:np.testing.assert_array_equal(ds,counts)
            data.append(z)
        c,b=data;mc=c['reward'].mean();mb=b['reward'].mean();perc[obs]=100*(mc/mb-1);infl[obs]=100*(c['reward']-(mc/mb)*b['reward'])/mb
        components={k:float((c[k]-b[k]).mean())*s for k,s in zip(('rev','order','hold','pen','trans'),(1,-1,-1,-1,-1))};np.testing.assert_allclose(sum(components.values()),mc-mb,rtol=1e-10)
        h=c['reward']-1.05*b['reward'];se=h.std(ddof=1)/np.sqrt(npaths);out['panel'].append(dict(cell=cell,strict=ref,profit_components=components,mean_excess_over_5pct=float(h.mean()),conditional_ci95=(h.mean()+np.array([-1,1])*NormalDist().inv_cdf(.975)*se).tolist()))
    g=perc['hidden']-perc['full'];se=(infl['hidden']-infl['full']).std(ddof=1)/np.sqrt(npaths);q=NormalDist().inv_cdf(1-.05/(2*3));out['hidden_minus_full'].append({'size':n,'gain_difference_pp':float(g),'paired_delta_method_se':float(se),'three_comparison_bonferroni_95':(g+np.array([-1,1])*q*se).tolist(),'demand_total_agreement_across_four_arrays':len(ds)})
print(json.dumps(out,indent=2,allow_nan=False))
