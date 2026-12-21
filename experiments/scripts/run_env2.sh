#!/bin/bash
# usage: run_env2.sh NAME N [SPLIT] [NE]  Experiment 2: planner with and without the probe (both refitted), B6-belief retuned, evaluation on a fresh split.
NAME=$1; N=$2; SPLIT=${3:-test4}; NE=${4:-2000}; T=~/scv_route_a/envs/$NAME/work/main; cd $T/policy3 || exit 1
export PYTHONPATH=$HOME/scv_route_a/pylib OMP_NUM_THREADS=1 NPROC=${NPROC:-28}
P='{"rho":0.5,"kappa":1000000.0,"tau":0.1}'; B=$([ "$N" = 10 ] && echo 240 || echo 160)
S=$(date +%s)
python3 fit3.py $N hidden --it 24 --ev 6 --B $B --hw 0.2 --w0 0.002 --init out/init.npz --tag h --probe "$P" > logs/fit_h.out 2>&1 || exit 2
python3 cma3.py $N hidden --init out/fit_N${N}_hidden_h.npz --tag c --probe "$P" > logs/cma_c.out 2>&1 || exit 3
python3 fit3.py $N hidden --it 24 --ev 6 --B $B --hw 0.2 --w0 0.002 --init out/init.npz --tag hn > logs/fit_hn.out 2>&1 || exit 4
python3 cma3.py $N hidden --init out/fit_N${N}_hidden_hn.npz --tag n > logs/cma_n.out 2>&1 || exit 5
cd ../route_a && python3 b6_tune.py $N $NPROC > ../policy3/logs/b6_tune.out 2>&1 || exit 7
NPROC=$NPROC python3 exp1_eval.py $N $NE $SPLIT > ../policy3/logs/eval.out 2>&1 || exit 6
echo "DONE $NAME $(( $(date +%s) - S ))s" > ../policy3/logs/DONE
