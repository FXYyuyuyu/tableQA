#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e232_verified_follow_x
PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $E/dev_R1.yaml > $E/run_dev_R1.log 2>&1
echo "完成 dev_R1 $(date +%H:%M)"
