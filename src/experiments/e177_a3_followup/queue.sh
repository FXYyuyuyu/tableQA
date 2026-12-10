#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e177_a3_followup
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
PYTHONPATH=src:. $PY -m mtsql --config $D/e177_$1_A4.yaml 2>&1 | grep -aE "Error|Traceback" | head -2
if [ "$1" = dev ]; then
  echo "=== $(date +%H:%M:%S) 通道评测"
  PYTHONPATH=src:. $PY src/experiments/reserve_pool/chan_eval.py src/runs/e177d_opfirst_a4 2>&1 | grep -v Warning | grep "全量\|首轮 \|追问轮"
fi
echo "=== 全部完成 $(date +%H:%M:%S)"
