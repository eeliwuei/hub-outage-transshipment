#!/bin/bash
cd ~/scv_route_a; export PYTHONPATH=$HOME/scv_route_a/pylib OMP_NUM_THREADS=1; : > new_all.log; : > new_jobs.txt
mk() { python3 make_env2.py "$1" "$2" 2>&1 | tail -1 >> new_all.log; cp sel_new.py envs/$1/work/main/route_a/; echo "$1 n" >> new_jobs.txt; echo "$1 c" >> new_jobs.txt; }
mk nw_pod "{\"pod\":1}"; mk nw_pen0 "{\"pen\":0}"; for k in 21 22 23 24 25; do mk nw_h2_$k "{\"hubsize\":2,\"topo\":$k}"; done; for k in 21 22 23; do mk nw_h1_$k "{\"hubsize\":1,\"topo\":$k}"; done
xargs -P 7 -L 1 bash new_chain.sh < new_jobs.txt
for e in nw_pod nw_pen0 nw_h2_21 nw_h2_22 nw_h2_23 nw_h2_24 nw_h2_25 nw_h1_21 nw_h1_22 nw_h1_23; do case $e in nw_h*) s=test4;; *) s=val;; esac; (cd envs/$e/work/main/route_a; NPROC=110 python3 sel_new.py 10 2000 $s 2>&1 | tail -1 >> ~/scv_route_a/new_all.log); done; echo NEWDONE >> new_all.log
