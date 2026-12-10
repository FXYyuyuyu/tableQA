#!/bin/bash
# e335:三种一次调用新范式(linkfirst / subgoal / delta)× think 关/开,SParC train 镜像(两半)+ CoSQL train 镜像;生成后槽 7 静态换槽(对空槽 = 7 链)。
# 先跑不开 think(快),再跑开 think。服务 8017/8018 已于 11-02 20:28 通过 check_engine。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8 NO_PROXY=localhost,127.0.0.1
E=src/experiments/e335_flow_paradigms; L=$E/run_gen.log; F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'
echo "开始 $(date +%m-%d_%H:%M)" >> $L
for th in nt th; do for m in linkfirst subgoal delta; do
  ( $PY -m mtsql --config $E/cfg/s_${m}_${th}_a.yaml > $E/gen_s_${m}_${th}_a.log 2>&1 ) &
  ( $PY -m mtsql --config $E/cfg/s_${m}_${th}_b.yaml > $E/gen_s_${m}_${th}_b.log 2>&1 ) &
  ( $PY -m mtsql --config $E/cfg/c_${m}_${th}.yaml > $E/gen_c_${m}_${th}.log 2>&1 ) &
  wait
  $PY src/experiments/e334_witness_chain/merge.py e247t5_e147_plan2 e335s_${m}_${th} e335s_${m}_${th}_a e335s_${m}_${th}_b >> $L 2>&1
  echo "生成完成 ${m}_${th} $(date +%m-%d_%H:%M)" >> $L
  ( TMO=1500 $PY src/experiments/e334_witness_chain/slot7.py sparc e335s_${m}_${th} 2>&1 | grep -v -i "$F" | tail -1 >> $E/slot7_train.log
    TMO=1500 $PY src/experiments/e334_witness_chain/slot7.py cosql e335t_${m}_${th} 2>&1 | grep -v -i "$F" | tail -1 >> $E/slot7_train.log ) &   # 筛选与下一批生成并行
done; done
wait
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
