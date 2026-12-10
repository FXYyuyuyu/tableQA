#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. NP=8
E=src/experiments/e335_flow_paradigms; F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'
for a in "cosql dev" "sparc dev" "cosql train" "sparc train"; do $PY $E/cosql_abl.py $a 2>&1 | grep -v -i "$F" >> $E/cosql_abl.log; done
echo "完成 $(date +%m-%d_%H:%M)" >> $E/cosql_abl.log
