#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e229_first_reflect
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
until grep -q "^完成" $E/build.log; do sleep 30; done
python3 $E/finalize.py
PYTHONPATH=src:. $PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致,停止"; exit 1; }
r() { PYTHONPATH=src:. $PY -m mtsql --config $E/$1.yaml >> $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
for x in train_A train_B train_C dev_A dev_B dev_C; do r $x & done; wait
echo "=== 全部完成 $(date +%H:%M)"
$E/eval.sh > $E/eval.log 2>&1
echo "=== 评估完成 $(date +%H:%M)"
