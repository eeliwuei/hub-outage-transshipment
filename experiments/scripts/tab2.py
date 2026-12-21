import json,glob,os,numpy as np
for N in (10,20):
    rows=[]
    for e in sorted(glob.glob(f"t{N}_*"))+(["b20"] if N==20 else []):
        p=f"{e}/work/main/route_a/out/exp_test4.json"
        if not os.path.exists(p): print(e,"MISSING"); continue
        d=json.load(open(p)); c=d["cells"]; a=d["gain_vs_probe_off"]; b=d["gain_vs_noprobe_refit"]; g=d.get("probe_minus_b6"); h=d.get("noprobe_refit_minus_b6")
        t=json.load(open(f"{e}/work/main/route_a/out/b6_tune.json"))
        print("%-7s P=%8.1f refitNP=%8.1f B6=%8.1f | gainA=%6.1f gainB=%6.1f [%.0f,%.0f] | P-B6=%6.1f NP-B6=%6.1f [%.0f,%.0f] | delay P/off/refit/b6 %.2f/%.2f/%.2f/%.2f | od P/refit/b6 %.0f/%.0f/%.0f | b6 pr=%.3f dnw=%.3f unchanged=%s"%(e,c["probe"]["reward"],c["noprobe_refit"]["reward"],c["b6"]["reward"],a["mean"],b["mean"],b["ci95"][0],b["ci95"][1],g["mean"],h["mean"],h["ci95"][0],h["ci95"][1],c["probe"]["resume_delay_mean"],c["probe_off"]["resume_delay_mean"],c["noprobe_refit"]["resume_delay_mean"],c["b6"]["resume_delay_mean"],c["probe"]["order_down"],c["noprobe_refit"]["order_down"],c["b6"]["order_down"],t["params"][7],t["params"][8],t["unchanged"]))
        if e!="b20": rows.append((b["mean"],g["mean"],h["mean"],a["mean"],c["noprobe_refit"]["resume_delay_mean"],b["mean"]/c["noprobe_refit"]["reward"]*100))
    r=np.array(rows); print("N",N,"n",len(r),"gainB mean %.1f sd %.1f min %.1f max %.1f | P-B6 mean %.1f min %.1f | NP-B6 mean %.1f, #pos %d | gainA mean %.1f | delay mean %.2f | gain%% mean %.2f"%(r[:,0].mean(),r[:,0].std(ddof=1),r[:,0].min(),r[:,0].max(),r[:,1].mean(),r[:,1].min(),r[:,2].mean(),(r[:,2]>0).sum(),r[:,3].mean(),r[:,4].mean(),r[:,5].mean()))
