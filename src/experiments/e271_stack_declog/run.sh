#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e271_stack_declog; export DECLOG=$E/declog_dev.json
X="0=e241_e215d_e055fp_lessonfirst,1=e241_e139_plan2,2=e241_e139_edit,3=e241_e224d_e170_fix,4=e241_e139_e005,5=e241_e179d_opfirst_a7,6=e241_e142_chainrw_bankv2,7=e241_e224d_compedit_fix"
src/experiments/e268_value_audit/stack_r2p.sh e271 "$X" > $E/stack.out 2>&1
cmp src/experiments/e236_pool_prev_hint/out/pred_e271_X.sql src/experiments/e236_pool_prev_hint/out/pred_e268_X.sql && echo "提交与 e268 逐字一致" || echo "提交与 e268 不同!"
echo "=== 全部完成 $(date +%H:%M)"
