#!/bin/bash
E=~/scv_route_a/envs
printf '%s\n' "10 0.8 A8 $E/base/work/main/policy3/out/cma_N10_hidden_n.npz" "10 0.5 A5 $E/base/work/main/policy3/out/cma_N10_hidden_n.npz" "20 0.8 A8 $E/neutral20/work/main/policy3/out/cma_N20_hidden_Rn0.npz" "20 0.5 A5 $E/neutral20/work/main/policy3/out/cma_N20_hidden_Rn0.npz" | NPROC=18 xargs -P 2 -L 1 bash ~/scv_route_a/run_priced.sh
echo ALLDONE >> ~/scv_route_a/priced.log
