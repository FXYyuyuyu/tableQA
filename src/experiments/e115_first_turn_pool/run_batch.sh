#!/bin/bash
# e115 四槽实验的 6 次生成:先 3 个首轮池版(机制项 X),再 3 个本地原版(环境项 Y)
cd /data/fxy/workspace/text2sql-multiturn-GPT
S=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e115
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:.
for spec in "e115d_e054_fp:" "e115e_e056_fp:" "e115f_e057_fp:" \
            "e054_retrieval:e115g_e054_local" "e056_retr_k8:e115h_e056_local" "e057_retr_embed:e115i_e057_local"; do
  cfg=${spec%%:*}; rn=${spec##*:}
  echo "=== $(date +%H:%M:%S) 开始 $cfg ${rn:+(run_name=$rn)}"
  if [ -n "$rn" ]; then
    $PY -u -m mtsql --config src/configs/$cfg.yaml --run_name "$rn" > $S/batch_$cfg.log 2>&1
  else
    $PY -u -m mtsql --config src/configs/$cfg.yaml > $S/batch_$cfg.log 2>&1
  fi
  echo "=== $(date +%H:%M:%S) 完成 $cfg  $(tail -1 $S/batch_$cfg.log | cut -c1-120)"
done
echo "=== 全部完成 $(date +%H:%M:%S)"
