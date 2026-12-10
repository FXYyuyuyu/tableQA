#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e178_followup_checks
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
PYTHONPATH=src:. $PY -m mtsql --config $D/e178_$1.yaml 2>&1 | grep -aE "Error|Traceback" | head -2
case $1 in dev_*) echo "=== $(date +%H:%M:%S) 通道评测"; R=$(grep "^run_name" $D/e178_$1.yaml | awk '{print $2}');
  PYTHONPATH=src:. $PY src/experiments/reserve_pool/chan_eval.py src/runs/$R 2>&1 | grep -v Warning | grep "全量\|首轮 \|追问轮";; esac
echo "=== 全部完成 $(date +%H:%M:%S)"
