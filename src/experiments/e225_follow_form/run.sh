#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e225_follow_form
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
until curl -s --noproxy '*' -m 3 localhost:8017/v1/models >/dev/null && curl -s --noproxy '*' -m 3 localhost:8018/v1/models >/dev/null; do sleep 10; done
PYTHONPATH=src:. $PY $E/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致,停止"; exit 1; }
r() { PYTHONPATH=src:. $PY -m mtsql --config $E/$1.yaml >> $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
(r train_P) & (r train_F3) & (r dev_F3) & (r dev_fixed) & wait
echo "=== 全部完成 $(date +%H:%M)"
