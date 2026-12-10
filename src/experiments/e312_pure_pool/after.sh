#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT; E=src/experiments/e312_pure_pool
until grep -q "同步完成\|引擎不一致" $E/run.log; do sleep 60; done
grep -q "引擎不一致" $E/run.log && exit 1
/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python $E/evaluate.py 2>&1 | grep -v -i "warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^===\|^$" > $E/result_pool.log
echo "=== 复刻栈评估完成 $(date +%H:%M)" >> $E/run.log
$E/run_dev_eval.sh
