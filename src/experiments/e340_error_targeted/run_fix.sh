#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
export PYTHONPATH=src:. R2_PREC=1 NP=8 NO_PROXY=localhost,127.0.0.1
for ds in sparc cosql; do /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python src/experiments/e340_error_targeted/fix_eval.py $ds $1 A,L,B,C,AB,ABC 2>&1 | grep '####\|变体\|Error\|Traceback'; done > src/experiments/e340_error_targeted/fix_$1.log 2>&1
echo 结束 >> src/experiments/e340_error_targeted/fix_$1.log
