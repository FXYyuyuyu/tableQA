#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e289_new_chains; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
until grep -q "全部完成\|引擎不一致" $E/run.log 2>/dev/null; do sleep 60; done
grep -q "引擎不一致" $E/run.log && exit 1
$PY $E/compare_single.py 2>&1 | grep -v -i warn > $E/result_single.log
$PY $E/eval_slot.py 7 e147_compedit,e289_compedit_check,e289_e055fp_check 2>&1 | grep -v -i "warn\|AST v\|QM-TS  70\|内聚度\|关系  \|执行签名  \|端到端" > $E/result_slot.log
echo "=== 评估完成 $(date +%H:%M)" >> $E/run.log
