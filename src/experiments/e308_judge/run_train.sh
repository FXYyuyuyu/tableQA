#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e308_judge; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致" > $E/run.log; exit 1; }
echo "开始 $(date +%H:%M)" > $E/run.log
$PY $E/judge.py train run 2>&1 | grep -v -i "warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^===\|^$" >> $E/run.log
$PY $E/judge.py train eval 2>&1 | grep -v -i "warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^===\|^$" > $E/result_train.log
echo "=== train 完成 $(date +%H:%M)" >> $E/run.log
