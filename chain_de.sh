#!/bin/bash
cd /home/claude/paperA
export REGION=de
while pgrep -f "python3 train_forecaster.py" >/dev/null; do sleep 30; done
python3 run_reserve_grid.py 1 6 3 0.3 0.4 0.5 0.6 0.7 > grid_de.log 2>&1
read R1 R3 < <(python3 calibrate.py results_reserve_m01-06_de.csv 2> calib_de.txt)
echo "R1=$R1 R3=$R3" >> calib_de.txt
R1=$R1 R3=$R3 python3 run_test.py 7 12 3 > test_de.log 2>&1
echo FINISHED >> test_de.log
