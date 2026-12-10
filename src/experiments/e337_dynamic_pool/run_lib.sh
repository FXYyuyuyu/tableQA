#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=12
for a in sparc:dev cosql:dev cosql:train sparc:train; do
  $PY -u src/experiments/e337_dynamic_pool/load_lib.py ${a%%:*} ${a##*:} 2>&1 | grep --line-buffered -v "AST v\|^\s*$\|端到端\|^  单独\|^  执行签名\|^  票数\|正确簇内聚\|^  关系"
done
echo LIBDONE
