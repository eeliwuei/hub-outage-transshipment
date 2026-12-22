#!/bin/bash
cd ~/scv_route_a
( for sd in 0 1; do for n in 20 10; do for arm in n p; do echo "$n R $arm $sd"; done; done; done ) | NPROC=22 xargs -P 4 -L 1 bash run_nosh.sh
echo ALLDONE >> nosh.log
