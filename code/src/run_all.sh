#!/bin/bash
# All simulated experiments in independent parts.  Finished blocks are skipped, so a stopped run can be started again.
export OPENBLAS_NUM_THREADS=1; L=${RES_DIR:-../results}; mkdir -p "$L"
for q in set1 set2 set2_low; do CPU=4 NUMBA_NUM_THREADS=4 python exp_sets.py $q > "$L"/log_sets_$q.txt 2>&1 & done
for q in set2 daily; do CPU=4 NUMBA_NUM_THREADS=4 python exp_orders.py $q > "$L"/log_orders_$q.txt 2>&1 & done
for i in 0 1 2; do CPU=3 python exp_parts.py $i/3 > "$L"/log_dep$i.txt 2>&1 & done
CPU=2 python exp_parts.py ablation > "$L"/log_ablation.txt 2>&1 &
wait
CPU=26 NUMBA_NUM_THREADS=26 python exp_daily.py > "$L"/log_daily.txt 2>&1
CPU=4 python exp_real.py italy > "$L"/log_italy.txt 2>&1 & CPU=20 python exp_checks.py > "$L"/log_checks.txt 2>&1; wait
CPU=26 python exp_real.py six > "$L"/log_six.txt 2>&1; python exp_real.py bars > "$L"/log_bars.txt 2>&1; CPU=26 python exp_six.py > "$L"/log_six_checks.txt 2>&1
CPU=26 python exp_other.py development > "$L"/log_other1.txt 2>&1; CPU=26 python exp_other.py test > "$L"/log_other2.txt 2>&1
for k in summary damped_reference weekly first_stage; do CPU=26 python exp_other.py $k; done > "$L"/log_other3.txt 2>&1
CPU=26 python exp_search.py > "$L"/log_search.txt 2>&1; python exp_search.py table >> "$L"/log_search.txt 2>&1
CPU=26 python exp_exact.py > "$L"/log_exact.txt 2>&1
tail -n 3 "$L"/log_*.txt
