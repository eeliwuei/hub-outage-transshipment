#!/bin/bash
export PYTHONPATH=$HOME/scv_route_a/pylib OMP_NUM_THREADS=1
for n in hub10 base hub2 hub1; do until grep -q "FIT $n" ~/scv_route_a/floor_fit.log; do sleep 10; done; (cd ~/scv_route_a/envs/hy_$n/work/main/route_a; NPROC=60 python3 sel_floorfit.py 10 2000 val 2>&1 | tail -1); done; echo FFDONE
