#!/bin/bash
# e312 dev 完整部署(不剪枝):现役池与纯范式池各走 部署栈(NO_PRUNE)→ e286 代表 → 写法改写链 W4–W15 + H1b → 官方六指标
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e312_pure_pool; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. NO_PRUNE=1
W="W4=1 W5=1 W5B=1 W6=1 W7=1 W9=1 W11=1 W12=1 W13=1 W15=1"
CUR=e241_e215d_e055fp_lessonfirst,e241_e139_plan2,e241_e139_edit,e241_e224d_e170_fix,e241_e139_e005,e241_e179d_opfirst_a7,e241_e142_chainrw_bankv2,e241_e224d_compedit_fix
PURE=e312s_e312d_p0,e312s_e139_plan2,e312s_e139_edit,e312s_e312d_p3,e312s_e139_e005,e312s_e312d_p5,e312s_e142_chainrw_bankv2,e312s_e312d_p7
for spec in "cur:$CUR:" "pure:$PURE:e312_pure"; do T=${spec%%:*}; rest=${spec#*:}; R=${rest%%:*}; CT=${rest#*:}
  X=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}')
  src/experiments/e268_value_audit/stack_r2p.sh e312$T "$X" > $E/stack_$T.log 2>&1
  RUNS=$R CACHE_TAG=$CT XPRED=src/experiments/e236_pool_prev_hint/out/pred_e312${T}_X.sql OUTPRED=$E/pred_${T}_X.sql $PY src/experiments/e286_em_select/deploy.py 2>&1 | grep -v -i "warn\|AST v" > $E/deploy_$T.log
  env INPRED=$E/pred_${T}_X.sql $W $PY src/experiments/e242_first_em/em_rewrite.py dev $E/pred_${T}_em.sql > /dev/null 2>&1
done
B=src/experiments/e309_prune_tables/pred_noprune_em.sql
{ for T in cur pure; do echo "=== $T(A = e307b 去剪枝,复刻替换版)"; $PY src/experiments/e160_shape_values/compare_h1.py $B $E/pred_${T}_em.sql $T 2>&1 | grep -v "Warning\|it/s" | head -8; done
  echo "=== 纯范式池 对 现役池(两者都是正式不剪枝部署)"; $PY src/experiments/e160_shape_values/compare_h1.py $E/pred_cur_em.sql $E/pred_pure_em.sql pure_vs_cur 2>&1 | grep -v "Warning\|it/s" | head -8
  $PY src/experiments/e182_e170_a7/im_boot.py $E/pred_cur_em.sql $E/pred_pure_em.sql "pure vs cur" 2>&1 | grep -v -i warn; } > $E/result_dev.log
echo "=== dev 评估完成 $(date +%H:%M)" >> $E/run.log
