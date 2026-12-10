#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. NP=8
E=src/experiments/e335_flow_paradigms; F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'
for a in "sparc dev" "cosql dev"; do $PY $E/recall_mon.py $a 2>&1 | grep -v -i "$F" >> $E/recall_mon.log; done
echo "完成 $(date +%m-%d_%H:%M)" >> $E/recall_mon.log
