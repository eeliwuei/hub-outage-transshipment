#!/bin/bash
# usage: new_chain.sh NAME c|n   fits for one new environment. c: probe rule. n: no tests, then share of order from its result
cd ~/scv_route_a/envs/$1/work/main/policy3 || exit 1; export PYTHONPATH=$HOME/scv_route_a/pylib OMP_NUM_THREADS=1 NPROC=16; S=$(date +%s); P="{\"rho\":0.5,\"kappa\":1000000.0,\"tau\":0.1}"; W="--it 24 --ev 6 --B 240 --hw 0.2 --w0 0.002 --init out/init.npz"
if [ $2 = c ]; then nice -n 5 python3 fit3.py 10 hidden $W --tag h --probe "$P" > logs/fit_h.out 2>&1 && nice -n 5 python3 cma3.py 10 hidden --init out/fit_N10_hidden_h.npz --tag c --probe "$P" > logs/cma_c.out 2>&1; R=$?
else nice -n 5 python3 fit3.py 10 hidden $W --tag hn > logs/fit_hn.out 2>&1 && nice -n 5 python3 cma3.py 10 hidden --init out/fit_N10_hidden_hn.npz --tag n > logs/cma_n.out 2>&1 && nice -n 5 python3 cma3.py 10 hidden --init out/cma_N10_hidden_n.npz --tag H --probe "{\"rho\":0.1,\"kappa\":1.0,\"tau\":0.1,\"form\":\"scaled\"}" > logs/cma_H.out 2>&1; R=$?; fi
echo "CHAIN $1 $2 rc=$R $(( $(date +%s) - S ))s" >> ~/scv_route_a/new_all.log
