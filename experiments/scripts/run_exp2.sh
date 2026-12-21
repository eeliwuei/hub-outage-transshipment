#!/bin/bash
# Experiment 2 queues. Q1: N=10 topologies, 2 at a time. Q2: N=20 topologies, 3 at a time, after the three pilots finish.
E=$HOME/scv_route_a/envs
one() { n=$1; N=$2; NPROC=$3 bash $E/$n/work/main/route_a/run_env2.sh $n $N > $E/$n/run_all.log 2>&1; echo EXIT=$? >> $E/$n/work/main/policy3/logs/run.exit; }
export -f one; export E
( printf "t10_%s\n" 02 03 04 05 06 07 08 09 10 | xargs -P 2 -I{} bash -c "one {} 10 22" ) &
( until [ -f $E/t10_01/work/main/policy3/logs/run.exit ] && [ -f $E/t20_01/work/main/policy3/logs/run.exit ] && [ -f $E/b20/work/main/policy3/logs/run.exit ]; do sleep 60; done
  printf "t20_%s\n" 02 03 04 05 06 07 08 09 10 | xargs -P 3 -I{} bash -c "one {} 20 28" ) &
wait; echo ALLDONE > $HOME/scv_route_a/exp2.done
