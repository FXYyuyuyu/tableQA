#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT; E=src/experiments/e294_sync4
until grep -q "同步完成\|引擎不一致" $E/run.log; do sleep 30; done
/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python src/experiments/e289_new_chains/eval_sync.py e289s,e289s7,e294a,e294b 2>&1 | grep -v -i "warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^===\|^$" > $E/result_train.log
echo "=== 评估完成 $(date +%H:%M)" >> $E/run.log
