#!/bin/bash
# Experiment 4, policy P2. usage: run_priced.sh N THRESHOLD0 TAG INIT_TABLE
cd ~/scv_route_a/envs/priced$1/work/main/policy3 || exit 1
export PYTHONPATH=$HOME/scv_route_a/pylib OMP_NUM_THREADS=1 NPROC=${NPROC:-18}
S=$(date +%s)
python3 cma3.py $1 hidden --init $4 --tag $3 --seed 0 --probe "{\"rho\":$2,\"kappa\":1.0,\"tau\":0.1,\"form\":\"all\"}" > logs/cma_$3.out 2>&1 && echo "DONE $1 $3 $(( $(date +%s)-S ))s" >> ~/scv_route_a/priced.log || echo "FAIL $1 $3" >> ~/scv_route_a/priced.log
