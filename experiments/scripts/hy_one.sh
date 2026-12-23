#!/bin/bash
# usage: hy_one.sh N TREE INIT TAG
cd ~/scv_route_a/envs/$2/work/main/policy3 || exit 1; export PYTHONPATH=$HOME/scv_route_a/pylib OMP_NUM_THREADS=1 NPROC=16; S=$(date +%s)
nice -n 5 python3 cma3.py $1 hidden --init $3 --tag $4 --seed 0 --probe '{"rho":0.1,"kappa":1.0,"tau":0.1,"form":"scaled"}' > logs/cma_$4.out 2>&1 || { echo "FAIL fit $1 $2 $4" >> ~/scv_route_a/hy_all.log; exit 0; }
case $2 in hy_t*) SP=test4;; *) SP=val;; esac
case $2 in hy_*) cd ../route_a && nice -n 5 python3 eval_hy.py $1 2000 $SP > ../policy3/logs/eval_hy.out 2>&1 || { echo "FAIL eval $2" >> ~/scv_route_a/hy_all.log; exit 0; };; esac
echo "DONE $1 $2 $4 $(( $(date +%s) - S ))s $(tail -1 ~/scv_route_a/envs/$2/work/main/policy3/logs/eval_hy.out 2>/dev/null)" >> ~/scv_route_a/hy_all.log
