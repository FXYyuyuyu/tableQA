#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e267_first_decouple; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
X="0=e241_e215d_e055fp_lessonfirst,1=e241_e139_plan2,2=e241_e139_edit,3=e267h_e224d_e170_fix,4=e267h_e139_e005,5=e241_e179d_opfirst_a7,6=e241_e142_chainrw_bankv2,7=e267h_e224d_compedit_fix"
src/experiments/e236_pool_prev_hint/stack.sh e267 "$X" > $E/stack.out 2>&1
INPRED=src/experiments/e236_pool_prev_hint/out/pred_e267_X.sql W4=1 W5=1 W5B=1 W6=1 $PY src/experiments/e242_first_em/em_rewrite.py dev $E/pred_e267_em6.sql > /dev/null 2>&1
B=src/experiments/e242_first_em/pred_e241_em6.sql
{ $PY src/experiments/e160_shape_values/compare_h1.py $B $E/pred_e267_em6.sql e267 2>&1 | grep -v "Warning\|it/s" | head -8; $PY src/experiments/e182_e170_a7/im_boot.py $B $E/pred_e267_em6.sql "e267 vs e241" 2>&1 | grep -v -i warn; } > $E/result.log
echo "=== 全部完成 $(date +%H:%M)"
