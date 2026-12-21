cd ~/scv_route_a/work/main/route_a; export PYTHONPATH=$HOME/scv_route_a/pylib OMP_NUM_THREADS=1
python3 eval_test4.py N10_hidden_policy3 10 hidden policy3 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_hidden_P3_no_probe 10 hidden P3_no_probe --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_hidden_B6-belief 10 hidden B6-belief --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_hidden_B5-belief-r1 10 hidden B5-belief-r1 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_hidden_B4-belief 10 hidden B4-belief --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_hidden_P3_refit 10 hidden P3_refit --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_hidden_P3_refit_no_probe 10 hidden P3_refit_no_probe --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_full_policy3 10 full policy3 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_full_B5 10 full B5 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_full_B6 10 full B6 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_hidden_shdpo2_s0 10 hidden shdpo2 --seed 0 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_hidden_shdpo2_probe_s0 10 hidden shdpo2_probe --seed 0 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_full_shdpo2_s0 10 full shdpo2 --seed 0 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_hidden_shdpo2_s1 10 hidden shdpo2 --seed 1 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_hidden_shdpo2_probe_s1 10 hidden shdpo2_probe --seed 1 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_full_shdpo2_s1 10 full shdpo2 --seed 1 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_hidden_shdpo2_s2 10 hidden shdpo2 --seed 2 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_hidden_shdpo2_probe_s2 10 hidden shdpo2_probe --seed 2 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_full_shdpo2_s2 10 full shdpo2 --seed 2 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_hidden_shdpo2_s3 10 hidden shdpo2 --seed 3 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_hidden_shdpo2_probe_s3 10 hidden shdpo2_probe --seed 3 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_full_shdpo2_s3 10 full shdpo2 --seed 3 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_hidden_shdpo2_s4 10 hidden shdpo2 --seed 4 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_hidden_shdpo2_probe_s4 10 hidden shdpo2_probe --seed 4 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_full_shdpo2_s4 10 full shdpo2 --seed 4 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_hidden_policy3 20 hidden policy3 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_hidden_P3_no_probe 20 hidden P3_no_probe --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_hidden_B6-belief 20 hidden B6-belief --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_hidden_B5-belief-r1 20 hidden B5-belief-r1 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_hidden_B4-belief 20 hidden B4-belief --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_full_policy3 20 full policy3 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_full_B5 20 full B5 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_full_B6 20 full B6 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_hidden_shdpo2_s0 20 hidden shdpo2 --seed 0 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_hidden_shdpo2_probe_s0 20 hidden shdpo2_probe --seed 0 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_full_shdpo2_s0 20 full shdpo2 --seed 0 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_hidden_shdpo2_s1 20 hidden shdpo2 --seed 1 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_hidden_shdpo2_probe_s1 20 hidden shdpo2_probe --seed 1 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_full_shdpo2_s1 20 full shdpo2 --seed 1 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_hidden_shdpo2_s2 20 hidden shdpo2 --seed 2 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_hidden_shdpo2_probe_s2 20 hidden shdpo2_probe --seed 2 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_full_shdpo2_s2 20 full shdpo2 --seed 2 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_hidden_shdpo2_s3 20 hidden shdpo2 --seed 3 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_hidden_shdpo2_probe_s3 20 hidden shdpo2_probe --seed 3 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_full_shdpo2_s3 20 full shdpo2 --seed 3 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_hidden_shdpo2_s4 20 hidden shdpo2 --seed 4 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_hidden_shdpo2_probe_s4 20 hidden shdpo2_probe --seed 4 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_full_shdpo2_s4 20 full shdpo2 --seed 4 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_hidden_policy3 50 hidden policy3 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_hidden_P3_no_probe 50 hidden P3_no_probe --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_hidden_B6-belief 50 hidden B6-belief --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_hidden_B5-belief-r1 50 hidden B5-belief-r1 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_hidden_B4-belief 50 hidden B4-belief --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_full_policy3 50 full policy3 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_full_B5 50 full B5 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_full_B6 50 full B6 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_hidden_shdpo2_s0 50 hidden shdpo2 --seed 0 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_hidden_shdpo2_probe_s0 50 hidden shdpo2_probe --seed 0 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_full_shdpo2_s0 50 full shdpo2 --seed 0 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_hidden_shdpo2_s1 50 hidden shdpo2 --seed 1 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_hidden_shdpo2_probe_s1 50 hidden shdpo2_probe --seed 1 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_full_shdpo2_s1 50 full shdpo2 --seed 1 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_hidden_shdpo2_s2 50 hidden shdpo2 --seed 2 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_hidden_shdpo2_probe_s2 50 hidden shdpo2_probe --seed 2 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_full_shdpo2_s2 50 full shdpo2 --seed 2 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_hidden_shdpo2_s3 50 hidden shdpo2 --seed 3 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_hidden_shdpo2_probe_s3 50 hidden shdpo2_probe --seed 3 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_full_shdpo2_s3 50 full shdpo2 --seed 3 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_hidden_shdpo2_s4 50 hidden shdpo2 --seed 4 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_hidden_shdpo2_probe_s4 50 hidden shdpo2_probe --seed 4 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_full_shdpo2_s4 50 full shdpo2 --seed 4 --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N10_hidden_B5-belief 10 hidden B5-belief --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_hidden_B5-belief 20 hidden B5-belief --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N50_hidden_B5-belief 50 hidden B5-belief --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_hidden_P3_refit 20 hidden P3_refit --nw 40 >> out/test4/log.txt 2>&1
python3 eval_test4.py N20_hidden_P3_refit_no_probe 20 hidden P3_refit_no_probe --nw 40 >> out/test4/log.txt 2>&1
echo QDONE >> out/test4/log.txt
