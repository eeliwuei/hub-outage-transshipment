import json
for e in ["base","rec005","rec020","rec030","hub2","hub10","cost5","cost20","loss2","loss4","fr05","fr2","fr4"]:
    d=json.load(open(f"{e}/work/main/route_a/out/exp1.json"))
    a=d["gain_vs_probe_off"];b=d["gain_vs_noprobe_refit"];c=d["cells"]
    P,O,R=c["probe"],c["probe_off"],c["noprobe_refit"]
    print("%-7s P=%8.1f off=%7.1f [%.0f,%.0f] refit=%7.1f [%.0f,%.0f] delay %.2f/%.2f/%.2f trans %.0f/%.0f od %.0f/%.0f" % (e,P["reward"],a["mean"],a["ci95"][0],a["ci95"][1],b["mean"],b["ci95"][0],b["ci95"][1],P["resume_delay_mean"],O["resume_delay_mean"],R["resume_delay_mean"],P["trans"],R["trans"],P["order_down"],R["order_down"]))
