#!/bin/bash
cd ~/scv_route_a/work/main/route_a; export PYTHONPATH=$HOME/scv_route_a/pylib OMP_NUM_THREADS=1
while pgrep -f "eval_[h]ybrid.py 20" >/dev/null; do sleep 5; done
for t in 0.10 0.15 0.20 0.25 0.30 0.40 0.50 0.60 0.80 1.00; do python3 eval_ext.py 20 resume:$t --split train --n 2000 --nw 30; done
echo ALLDONE
