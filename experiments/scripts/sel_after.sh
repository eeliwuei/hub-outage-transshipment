#!/bin/bash
cd ~/scv_route_a; until grep -q ORIGDONE sel_orig.log; do sleep 5; done
export PYTHONPATH=$HOME/scv_route_a/pylib OMP_NUM_THREADS=1
python3 stats_scaled.py 20 & python3 added_units_sel.py 20 & (cd work/main/route_a; python3 wait_scaled.py 20 1000 A5 R0 R0) & wait; echo SELAFTERDONE
