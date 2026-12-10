#!/bin/bash
# e335 用户 11-04 晚第 1 点：覆盖式动作示例(cv)与 覆盖式 + 动作标注 + "只参考动作一致示例"指令(cva);subgoal、首轮无示例，train 镜像，只用 8018(GPU0 掉卡)。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8 NO_PROXY=localhost,127.0.0.1
E=src/experiments/e335_flow_paradigms; L=$E/run_cv.log
echo "开始 $(date +%m-%d_%H:%M)" >> $L
for v in cv cva; do
  ( $PY -m mtsql --config $E/cfg/s_subgoal_${v}_a.yaml > $E/gen_s_subgoal_${v}_a.log 2>&1 ) &
  ( $PY -m mtsql --config $E/cfg/s_subgoal_${v}_b.yaml > $E/gen_s_subgoal_${v}_b.log 2>&1 ) &
  ( $PY -m mtsql --config $E/cfg/c_subgoal_${v}.yaml > $E/gen_c_subgoal_${v}.log 2>&1 ) &
  wait
  $PY src/experiments/e334_witness_chain/merge.py e247t5_e147_plan2 e335s_subgoal_${v} e335s_subgoal_${v}_a e335s_subgoal_${v}_b >> $L 2>&1
  echo "生成完成 subgoal_${v} $(date +%m-%d_%H:%M)" >> $L
done
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
