#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e284_oracle_hard; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
until tail -1 src/experiments/e256_scale/run_q17b.log | grep -q "全部完成"; do sleep 60; done
grep -q "8B 引擎一致" src/experiments/e256_scale/run_q17b.log || { echo "8B 引擎未通过核对,停止" > $E/run.log; exit 1; }
r() { $PY -m mtsql --config $E/$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)" >> $E/run.log; }
(r e284_base; r e284_B) & (r e284_A) & wait
$PY $E/evaluate.py 2>&1 | grep -v -i warn > $E/result.log
echo "=== 全部完成 $(date +%H:%M)" >> $E/run.log
