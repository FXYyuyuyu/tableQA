#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. NP=8
E=src/experiments/e335_flow_paradigms; F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'
for a in "sparc dev" "sparc train" "cosql train" "cosql dev"; do $PY $E/retr_eval.py $a 2>&1 | grep -v -i "$F" >> $E/retr_eval.log; done
for a in "sparc train" "cosql train" "sparc dev" "cosql dev"; do $PY $E/cond_dm.py $a 2>&1 | grep -v -i "$F" >> $E/cond_dm.log; done
echo "完成 $(date +%m-%d_%H:%M)" >> $E/cond_dm.log
