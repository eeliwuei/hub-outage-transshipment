#!/bin/bash
cd ~/scv_route_a; export PYTHONPATH=$HOME/scv_route_a/pylib OMP_NUM_THREADS=1
for N in 10 20; do (cd envs/hybrid$N/work/main/route_a; NPROC=60 nice -n 5 python3 sel_orig.py $N 2000 val); done
until grep -q AFTERDONE sel_hy.log; do sleep 20; done
cd work/main/route_a
for N in 10 20; do t=$(python3 -c "import json;print(json.load(open(\"$HOME/scv_route_a/envs/hybrid$N/work/main/route_a/out/sel_orig_$N.json\"))[\"selected\"])"); python3 eval_hybrid_fits.py $N $t --nw 100; done
echo ORIGDONE
