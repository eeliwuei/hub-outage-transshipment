cd ~/scv_route_a; export PYTHONPATH=$HOME/scv_route_a/pylib OMP_NUM_THREADS=1
for N in 10 20; do cp eval_nosh.py envs/nosh$N/work/main/route_a/; for t in Rn0 Rp0 Rn1 Rp1; do ( cd envs/nosh$N/work/main/route_a; python3 eval_nosh.py $N $t 42 2>&1 | tail -1 ); done; done
echo ALLDONE
