#!/bin/bash
# e335 dev(用户 11-03 第 4 点):带示例版 subgoal_dm / linkfirst_dm(flow_demos 4,开 think)SParC dev(两半)+ CoSQL dev。
# 入池方式在 train 上预登记(multi_dm.log):主 = sg8(补空槽 7),替换主 = sg→P6;其余单项与组合照清单报告。
# 生成后:静态 multi_dm.py dev(12 项)+ 正式栈六指标(6 个单项，对不同步 7 链 e335ng)。不跑同步。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8 NO_PROXY=localhost,127.0.0.1
E=src/experiments/e335_flow_paradigms; D=src/experiments/e334_witness_chain; L=$E/run_dm_dev.log; F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'
echo "开始 $(date +%m-%d_%H:%M)" >> $L
for m in subgoal linkfirst; do
  ( $PY -m mtsql --config $E/cfg/sd_${m}_dm_a.yaml > $E/gen_sd_${m}_dm_a.log 2>&1 ) &
  ( $PY -m mtsql --config $E/cfg/sd_${m}_dm_b.yaml > $E/gen_sd_${m}_dm_b.log 2>&1 ) &
  ( $PY -m mtsql --config $E/cfg/cd_${m}_dm.yaml > $E/gen_cd_${m}_dm.log 2>&1 ) &
  wait
  $PY $D/merge.py e313b_e139_plan2 e335sd_${m}_dm e335sd_${m}_dm_a e335sd_${m}_dm_b >> $L 2>&1
  echo "生成完成 ${m}_dm $(date +%m-%d_%H:%M)" >> $L
done
for d in sparc cosql; do $PY $E/multi_dm.py $d dev 2>&1 | grep -v -i "$F" >> $E/multi_dm_dev.log; done
echo "静态完成 $(date +%m-%d_%H:%M)" >> $L
S7=(e316r_e215d_e055fp_lessonfirst e318d_plan1 e316r_e139_edit e316r_e224d_e170_fix e316r_e139_e005 e313d_p5 e316r_e142_chainrw_bankv2)
C7=(e316c_e055fp_lesson e318c_plan1 e316c_edit e316c_e170fix e316c_e005 e318c_a7ng e316c_chainrw)
# 方式:<标签后缀> <新链范式> <替换槽|8>
for o in "sg8 subgoal 8" "sgP6 subgoal 6" "sgP4 subgoal 4" "sgP3 subgoal 3" "lf8 linkfirst 8" "lfP3 linkfirst 3"; do
  set -- $o
  for ds in s c; do
    if [ $ds = s ]; then B=("${S7[@]}"); N=e335sd_$2_dm; DS=sparc; else B=("${C7[@]}"); N=e335cd_$2_dm; DS=cosql; fi
    if [ $3 = 8 ]; then R=$(IFS=,; echo "${B[*]},$N"); DR=''
    else B[$3]=$N; R=$(IFS=,; echo "${B[*]},$N"); DR=7; fi
    bash $D/formal.sh e335dm_${1}_$ds $DS $R none "$DR" $D/pred_e335ng_${ds}_em.sql
  done
done
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
