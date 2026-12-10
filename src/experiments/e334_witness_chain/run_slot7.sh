#!/bin/bash
# e334 步骤 13:槽 7 替换候选静态筛选(train 镜像，零 GPU);CoSQL train 已出(slot7_cosql_train.log)
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1
D=src/experiments/e334_witness_chain; F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'
$PY $D/slot7.py sparc $(cat $D/cands_sparc_train.txt) 2>&1 | grep --line-buffered -v -i "$F" > $D/slot7_sparc_train.log
echo DONE >> $D/slot7_sparc_train.log
