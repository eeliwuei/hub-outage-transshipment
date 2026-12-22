#!/bin/bash
# hybrid evaluation, waits with censoring, per-episode arrays of the environments and topologies
cd ~/scv_route_a; export PYTHONPATH=$HOME/scv_route_a/pylib OMP_NUM_THREADS=1
until grep -q ALLDONE final.log && grep -q ALLDONE hybrid.log; do sleep 10; done
( cd work/main/route_a; for N in 10 20; do python3 eval_hybrid.py $N --nw 45 2>&1 | tail -1; done; python3 wait_exp34.py 10 2000 A8 V1 orig 2>&1 | tail -9; python3 wait_exp34.py 20 1000 A5 R0 R0 2>&1 | tail -9 )
arr() { python3 mk_arrays.py envs/$1/work/main/route_a/exp1_eval.py envs/$1/work/main/route_a/exp1_arrays.py; ( cd envs/$1/work/main/route_a; NPROC=45 python3 exp1_arrays.py $2 2000 $3 2>&1 | tail -1 ); }
for e in base rec005 rec020 rec030 hub1 hub2 hub10 cost5 cost20 loss2 loss4 fr05 fr2 fr4; do arr $e 10 val; done
for k in 01 02 03 04 05 06 07 08 09 10; do arr t10_$k 10 test4; done
for k in 01 02 03 04 05 06 07 08 09 10; do arr t20_$k 20 test4; done
echo ALLDONE
