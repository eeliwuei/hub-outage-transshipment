#!/bin/bash
printf "%s\n" "10 0.1 H ~/scv_route_a/envs/base/work/main/policy3/out/cma_N10_hidden_n.npz" "20 0.1 H ~/scv_route_a/envs/neutral20/work/main/policy3/out/cma_N20_hidden_Rn0.npz" | NPROC=20 xargs -P 2 -L 1 bash ~/scv_route_a/run_hybrid.sh
echo ALLDONE >> ~/scv_route_a/hybrid.log
