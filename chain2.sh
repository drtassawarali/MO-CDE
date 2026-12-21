#!/bin/sh
while ps -eo args | grep -q "^python3 run_reserve_grid.py"; do sleep 30; done
python3 run_sensitivity.py idle > sens_idle.log 2>&1
