#!/bin/bash
# e335(用户 11-03 第 4 点):linkfirst / subgoal 加示例(flow_demos=4,字段由 gold SQL 反推)开 think,train 镜像生成 → 7 链池(A7 无门控)加为第 8 / 换各槽静态。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8 NO_PROXY=localhost,127.0.0.1
E=src/experiments/e335_flow_paradigms; L=$E/run_dm.log; F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'
echo "开始 $(date +%m-%d_%H:%M)" >> $L
for m in linkfirst subgoal; do
  ( $PY -m mtsql --config $E/cfg/s_${m}_dm_a.yaml > $E/gen_s_${m}_dm_a.log 2>&1 ) &
  ( $PY -m mtsql --config $E/cfg/s_${m}_dm_b.yaml > $E/gen_s_${m}_dm_b.log 2>&1 ) &
  ( $PY -m mtsql --config $E/cfg/c_${m}_dm.yaml > $E/gen_c_${m}_dm.log 2>&1 ) &
  wait
  $PY src/experiments/e334_witness_chain/merge.py e247t5_e147_plan2 e335s_${m}_dm e335s_${m}_dm_a e335s_${m}_dm_b >> $L 2>&1
  echo "生成完成 ${m}_dm $(date +%m-%d_%H:%M)" >> $L
done
for s in sparc cosql; do SUF=_dm $PY $E/pool7.py $s train 2>&1 | grep -v -i "$F" | sed -n '/########/,/C. 首错轮/p' >> $E/pool7_dm.log; done
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
