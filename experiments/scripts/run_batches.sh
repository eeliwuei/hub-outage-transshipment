#!/bin/bash
# runs remaining Exp-1 environments in two batches
E=$HOME/scv_route_a/envs
runb() { np=$1; shift; for n in "$@"; do ( NPROC=$np bash $E/$n/work/main/route_a/run_env.sh $n 10 > $E/$n/run_all.log 2>&1; echo EXIT=$? >> $E/$n/work/main/policy3/logs/run.exit ) & done; wait; }
runb 24 rec005 rec030 hub2 hub10
runb 20 cost5 loss2 loss4 fr05 fr2 fr4
echo ALLDONE > $HOME/scv_route_a/batches.done
