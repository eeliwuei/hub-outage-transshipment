#!/bin/bash
export PYTHONPATH=$HOME/scv_route_a/pylib OMP_NUM_THREADS=1; T=~/scv_route_a/envs
for n in hub2 hub1 base hub10 cost20 cost5 fr05 fr2 fr4 loss2 loss4 rec005 rec020 rec030; do (cd $T/hy_$n/work/main/route_a; NPROC=90 nice -n 5 python3 sel_floor.py 10 2000 val 2>&1 | tail -1); done
for i in 01 02 03 04 05 06 07 08 09 10; do (cd $T/hy_t10_$i/work/main/route_a; NPROC=90 nice -n 5 python3 sel_floor.py 10 2000 test4 2>&1 | tail -1); done
for i in 01 02 03 04 05 06 07 08 09 10; do (cd $T/hy_t20_$i/work/main/route_a; NPROC=90 nice -n 5 python3 sel_floor.py 20 2000 test4 2>&1 | tail -1); done
echo FLOORDONE
