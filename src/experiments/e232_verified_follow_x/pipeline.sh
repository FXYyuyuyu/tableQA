#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e232_verified_follow_x
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:.
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致,停止"; exit 1; }
for m in rules selftest transfer finalize; do echo "=== $m $(date +%H:%M)"; $PY $E/validate2.py $m 2>&1 | grep -v Warning | grep -v "^  [0-9]"; done
r() { $PY -m mtsql --config $E/$1.yaml >> $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
(r dev_X) & (r train_X) & wait
echo "=== 全部完成 $(date +%H:%M)"
