#!/bin/bash
# Experiment 3: refits from starts that never used the probe rule. usage: run_neutral.sh N START(R|V) ARM(p|n) SEED
N=$1; ST=$2; ARM=$3; SD=$4; T=~/scv_route_a/envs/neutral$N/work/main/policy3; cd $T || exit 1
export PYTHONPATH=$HOME/scv_route_a/pylib OMP_NUM_THREADS=1 NPROC=${NPROC:-24}
TAG=${ST}${ARM}${SD}; I=$([ $ST = R ] && echo ir2 || echo out/fit_N${N}_full_sep2.npz); B=$([ $N = 10 ] && echo 240 || echo 160)
P=(); [ $ARM = p ] && P=(--probe '{"rho":0.5,"kappa":1000000.0,"tau":0.1}')
S=$(date +%s)
python3 fit3.py $N hidden --it 24 --ev 6 --B $B --hw 0.2 --w0 0.002 --init $I --seed $SD --tag f$TAG "${P[@]}" > logs/fit_$TAG.out 2>&1 || { echo "FAIL fit $N $TAG" >> ~/scv_route_a/neutral.log; exit 2; }
python3 cma3.py $N hidden --init out/fit_N${N}_hidden_f$TAG.npz --seed $SD --tag $TAG "${P[@]}" > logs/cma_$TAG.out 2>&1 || { echo "FAIL cma $N $TAG" >> ~/scv_route_a/neutral.log; exit 3; }
echo "DONE $N $TAG $(( $(date +%s) - S ))s" >> ~/scv_route_a/neutral.log
