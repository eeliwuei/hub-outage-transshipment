#!/bin/bash
# scaled ordering refitted in every environment and topology, and four more fits in each original network
cd ~/scv_route_a; T=~/scv_route_a/envs; H=$T/hybrid10/work/main; : > hy_all.log; : > hy_jobs.txt
mk() { # tree source -> hy_<name>: the tree's own variant and planner library, the planner code of the scaled-ordering tree
  D=$T/hy_$1; rm -rf $D; cp -r $T/$1 $D; cp $H/policy3/planner3.py $H/policy3/cma3.py $D/work/main/policy3/; cp eval_hy.py $D/work/main/route_a/eval_hy.py; cmp $D/variant.json $T/$1/variant.json || exit 1; }
for e in rec005 rec020 cost5 cost20 hub1 hub10 fr05 fr4 t10_01 t10_02 t10_03 t10_04 t10_05 t10_06 t10_07 t10_08 t10_09 t10_10 base rec030 hub2 loss2 loss4 fr2; do mk $e; echo "10 hy_$e out/cma_N10_hidden_n.npz H" >> hy_n10.tmp; done
for e in t20_01 t20_02 t20_03 t20_04 t20_05 t20_06 t20_07 t20_08 t20_09 t20_10; do mk $e; echo "20 hy_$e out/cma_N20_hidden_n.npz H" >> hy_n20.tmp; done
for s in Rn1 Vn1 Vn0; do echo "20 hybrid20 $T/neutral20/work/main/policy3/out/cma_N20_hidden_$s.npz H$s" >> hy_jobs.txt; done
for s in Rn0 Rn1 Vn0 Vn1; do echo "10 hybrid10 $T/neutral10/work/main/policy3/out/cma_N10_hidden_$s.npz H$s" >> hy_jobs.txt; done
echo "20 hybrid20 $T/b20/work/main/policy3/out/cma_N20_hidden_n.npz Hn" >> hy_jobs.txt
cat hy_n20.tmp hy_n10.tmp >> hy_jobs.txt; rm hy_n10.tmp hy_n20.tmp
xargs -a hy_jobs.txt -P 7 -L 1 bash ~/scv_route_a/hy_one.sh
echo ALLDONE >> hy_all.log
