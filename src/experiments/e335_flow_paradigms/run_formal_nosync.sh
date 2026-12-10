#!/bin/bash
# e335(用户 11-03):不同步候选池正式栈静态六指标。底池 = 独立运行(e316r_ / e316c_),槽 1 = plan1(一次调用);槽 7 ∈ {空, linkfirst, subgoal, delta}(开 think)。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8
D=src/experiments/e334_witness_chain; E=src/experiments/e335_flow_paradigms; L=$E/run_formal_nosync.log
RS=e316r_e215d_e055fp_lessonfirst,e318d_plan1,e316r_e139_edit,e316r_e224d_e170_fix,e316r_e139_e005,e316r_e179d_opfirst_a7,e316r_e142_chainrw_bankv2
CG=e316c_e055fp_lesson,e318c_plan1,e316c_edit,e316c_e170fix,e316c_e005,e316c_a7,e316c_chainrw
echo "开始 $(date +%m-%d_%H:%M)" >> $L
for ds in sparc cosql; do
  [ $ds = sparc ] && { B=$RS; p=e335sd; t=s; } || { B=$CG; p=e335cd; t=c; }
  bash $D/formal.sh e335f${t}_none $ds $B,${p}_delta_th none 7
  for m in linkfirst subgoal delta; do bash $D/formal.sh e335f${t}_$m $ds $B,${p}_${m}_th none "" $D/pred_e335f${t}_none_em.sql; done
  echo "$ds 完成 $(date +%m-%d_%H:%M)" >> $L
done
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
