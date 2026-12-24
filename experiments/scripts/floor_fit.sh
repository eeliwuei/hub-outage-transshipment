#!/bin/bash
export PYTHONPATH=$HOME/scv_route_a/pylib OMP_NUM_THREADS=1; T=~/scv_route_a/envs
fit() { cd $T/hy_$1/work/main/policy3 && NPROC=$2 nice -n 5 python3 cma3.py 10 hidden --init out/cma_N10_hidden_c.npz --tag FL --seed 0 --probe "{\"rho\":0.2,\"kappa\":1.0,\"tau\":0.1,\"form\":\"floor\"}" > logs/cma_FL.out 2>&1 && echo "FIT $1 ok" || echo "FIT $1 FAIL"; }
fit hub2 16 & fit base 16 & fit hub10 16 & fit hub1 40 &
( until grep -q FLOORDONE ~/scv_route_a/floor_all.log; do sleep 10; done
for N in 10 20; do (cd $T/hybrid$N/work/main/route_a; NPROC=40 python3 sel_floor_orig.py $N 2000 val; t=$(python3 -c "import json;print(json.load(open(\"out/sel_floor_$N.json\"))[\"selected\"])"); cd ~/scv_route_a/work/main/route_a; python3 eval_floor_fits.py $N $t --nw 40); done; echo ORIGFLOORDONE ) &
wait; echo ALLFLOORFITS
