#!/bin/bash
cd ~/scv_route_a
for n in 1 2; do for f in none 2 4 8; do for r in prepaid delivery; do python3 small_exact.py $n $f $r 101 2>&1 | tail -1; done; done; done
python3 small_exact.py 1 4 prepaid 201 2>&1 | tail -1
echo SMALLDONE
