#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e286_em_select; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
$PY $E/deploy.py 2>&1 | grep -v -i "warn\|AST v\|QM-TS  70\|内聚度\|关系  \|执行签名  \|端到端" > $E/deploy.log
INPRED=$E/pred_e286_X.sql W4=1 W5=1 W5B=1 W6=1 $PY src/experiments/e242_first_em/em_rewrite.py dev $E/pred_e286_em6.sql > /dev/null 2>&1
B=src/experiments/e268_value_audit/pred_e268_em6.sql
{ $PY src/experiments/e160_shape_values/compare_h1.py $B $E/pred_e286_em6.sql e286 2>&1 | grep -v "Warning\|it/s" | head -8; $PY src/experiments/e182_e170_a7/im_boot.py $B $E/pred_e286_em6.sql "e286 vs e268" 2>&1 | grep -v -i warn; } > $E/result.log
echo "=== 全部完成 $(date +%H:%M)" >> $E/deploy.log
