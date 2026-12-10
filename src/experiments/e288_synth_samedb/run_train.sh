#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e288_synth_samedb; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
until grep -q "全部完成" $E/gen_train.log 2>/dev/null; do sleep 60; done
$PY -m mtsql --config $E/e288_synth.yaml > $E/run_e288_synth.log 2>&1
$PY $E/evaluate.py 2>&1 | grep -v -i warn > $E/result_train.log
echo "=== 全部完成 $(date +%H:%M)" >> $E/run.log
