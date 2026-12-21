#!/bin/sh
# wait for the sensitivity python process (matched on the python binary line only)
while ps -eo args | grep -q "^python3 run_sensitivity.py"; do sleep 20; done
python3 run_cluster_ablation.py > cluster_ablation.log 2>&1
