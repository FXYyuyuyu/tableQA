#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e230_verified_follow
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:.
for m in selftest revise transfer; do echo "=== $m $(date +%H:%M)"; $PY $E/validate.py $m 2>&1 | grep -v Warning; done
python3 $E/finalize.py
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致,停止"; exit 1; }
r() { $PY -m mtsql --config $E/$1.yaml >> $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
(r dev_V1) & (r dev_V0) & (r train_V1) & wait
echo "=== 全部完成 $(date +%H:%M)"
