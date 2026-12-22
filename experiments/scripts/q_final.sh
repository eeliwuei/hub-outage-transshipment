#!/bin/bash
# waits for the running queues, then: nosh evaluation, 20-store mechanism cells, rollout benchmark
cd ~/scv_route_a; export PYTHONPATH=$HOME/scv_route_a/pylib OMP_NUM_THREADS=1
until grep -q ALLDONE ext2.log && grep -q ALLDONE ext3.log; do sleep 10; done
( cd work/main/route_a; NPROC=20 python3 exp3c_policies.py 20 1000 val > out/exp3c_20.txt 2>&1; echo mech20 $?; for b in noprobe rule; do python3 rollout_bench.py $b 400 100 25 40 test4 2>&1 | tail -3; done )
until grep -q ALLDONE nosh.log; do sleep 10; done
for N in 10 20; do cp eval_nosh.py envs/nosh$N/work/main/route_a/; for t in Rn0 Rp0 Rn1 Rp1; do ( cd envs/nosh$N/work/main/route_a; python3 eval_nosh.py $N $t 20 2>&1 | tail -1 ); done; done
echo ALLDONE
