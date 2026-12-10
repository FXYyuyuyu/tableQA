#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e262_first_dev; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致"; exit 1; }
r() { $PY -m mtsql --config $E/$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
(for n in e262_none_e170 e262_own_e170 e262_shared_e005 e262_none_compedit e262_own_compedit e262_prog_e055fp; do r $n; done) &
(for n in e262_shared_e170 e262_none_e005 e262_own_e005 e262_shared_compedit e262_base_e055fp e262_prog_e170; do r $n; done) & wait
echo "=== 全部完成 $(date +%H:%M)"
