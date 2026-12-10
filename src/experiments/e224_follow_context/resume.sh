#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e224_follow_context
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
until curl -s --noproxy '*' -m 3 localhost:8017/v1/models >/dev/null && curl -s --noproxy '*' -m 3 localhost:8018/v1/models >/dev/null; do sleep 10; done
r() { PYTHONPATH=src:. $PY -m mtsql --config $E/$1.yaml >> $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
for x in train_P train_B1 train_H dev_e170fix dev_B1 dev_P dev_H dev_compeditfix; do r $x & done; wait
echo "=== 全部完成 $(date +%H:%M)"
$E/eval.sh > $E/eval.log 2>&1
echo "=== 评估完成 $(date +%H:%M)"
