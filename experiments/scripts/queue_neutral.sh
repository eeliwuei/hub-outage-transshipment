#!/bin/bash
# order: seed 0 first, both sizes and both arms side by side
cd ~/scv_route_a
( for sd in 0 1; do for st in R V; do for arm in n p; do for n in 20 10; do echo "$n $st $arm $sd"; done; done; done; done ) | NPROC=22 xargs -P 4 -L 1 bash run_neutral.sh
echo ALLDONE >> neutral.log
