#!/bin/bash
cd ~/scv_route_a; until grep -q ALLDONE hy_all.log; do sleep 30; done; export PYTHONPATH=$HOME/scv_route_a/pylib OMP_NUM_THREADS=1; T=~/scv_route_a/envs
bash hy_one.sh 10 hybrid10 $T/neutral10/work/main/policy3/out/cma_N10_hidden_Vp1.npz HVp1 & bash hy_one.sh 20 hybrid20 $T/neutral20/work/main/policy3/out/cma_N20_hidden_Rp0.npz HRp0 &
sel() { cp sel_hy.py $T/$1/work/main/route_a/; (cd $T/$1/work/main/route_a; NPROC=90 nice -n 5 python3 sel_hy.py $2 2000 $3 2>&1 | tail -1) >> ~/scv_route_a/sel_hy.log; }
for d in $T/hy_*; do n=$(basename $d); case $n in hy_t20*) sel $n 20 test4;; hy_t10*) sel $n 10 test4;; *) sel $n 10 val;; esac; done
wait; cd work/main/route_a
for t in HRn0 HRn1 HVn0 HVn1 HVp1; do python3 eval_hybrid_fits.py 10 $t --nw 100 >> ~/scv_route_a/hyfits.log 2>&1; done
for t in Hn HRn1 HVn0 HVn1 HRp0; do python3 eval_hybrid_fits.py 20 $t --nw 100 >> ~/scv_route_a/hyfits.log 2>&1; done
echo AFTERDONE >> ~/scv_route_a/sel_hy.log
