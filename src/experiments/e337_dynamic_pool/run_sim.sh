#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8
for ds in sparc cosql; do
  $PY src/experiments/e337_dynamic_pool/sim.py $ds all 2>&1 | grep -v "AST v\|^\s*$\|端到端\|^  单独\|^  执行签名\|^  票数" > src/experiments/e337_dynamic_pool/sim_$ds.log
done
echo DONE >> src/experiments/e337_dynamic_pool/sim_cosql.log
