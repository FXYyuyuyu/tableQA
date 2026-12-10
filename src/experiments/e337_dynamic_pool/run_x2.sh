#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
for a in cosql sparc; do NRAND=600 $PY -u src/experiments/e337_dynamic_pool/xsplit2.py $a > src/experiments/e337_dynamic_pool/xsplit2_$a.log 2>&1; done
echo X2DONE >> src/experiments/e337_dynamic_pool/xsplit2_sparc.log
