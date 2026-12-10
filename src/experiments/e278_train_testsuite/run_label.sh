#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e278_train_testsuite
echo "开始 $(date +%H:%M)" > $E/label_train.log
/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -u $E/label.py 2>&1 | grep --line-buffered -v -i "warn\|AST v\|QM-TS  70\|内聚度\|关系  \|执行签名  \|端到端" >> $E/label_train.log
echo "=== 全部完成 $(date +%H:%M)" >> $E/label_train.log
