#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e247_consensus_core
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:.
X=""; i=0; for r in e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 e224d_compedit_fix; do X="$X$([ $i -gt 0 ] && echo ,)$i=e241_$r"; i=$((i+1)); done
SIG_ALIGN=1 src/experiments/e236_pool_prev_hint/stack.sh e247align "$X"
INPRED=src/experiments/e236_pool_prev_hint/out/pred_e247align_X.sql W4=1 W5=1 $PY src/experiments/e242_first_em/em_rewrite.py dev $E/pred_e247align_em.sql > /dev/null 2>&1
echo "=== 对齐签名(+EM 改写)对 e241(+EM 改写)"
$PY src/experiments/e160_shape_values/compare_h1.py src/experiments/e242_first_em/pred_e241_em45.sql $E/pred_e247align_em.sql e247align 2>&1 | grep -v "Warning\|it/s" | head -8
$PY src/experiments/e182_e170_a7/im_boot.py src/experiments/e242_first_em/pred_e241_em45.sql $E/pred_e247align_em.sql "e247align vs e241" 2>&1 | grep -v -i warn
