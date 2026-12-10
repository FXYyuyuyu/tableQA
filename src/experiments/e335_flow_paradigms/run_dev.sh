#!/bin/bash
# e335 dev(用户 11-03):linkfirst / subgoal / delta 开 think,SParC dev(两半)+ CoSQL dev;生成后槽 7 静态换槽(对空槽 = 7 链,门控池、当前代码、无路由)。不跑同步。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8 NO_PROXY=localhost,127.0.0.1
E=src/experiments/e335_flow_paradigms; D=src/experiments/e334_witness_chain; L=$E/run_dev.log; F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'
RS=$(echo e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 | tr ' ' '\n' | sed 's/^/e316rs_e316r_/' | paste -sd,),e316rs_e312d_p7
CG=$(echo e055fp_lesson plan2 edit e170fix e005 a7 chainrw compedit | tr ' ' '\n' | sed 's/^/e316cs_e316c_/' | paste -sd,)
echo "开始 $(date +%m-%d_%H:%M)" >> $L
for m in linkfirst subgoal delta; do
  ( $PY -m mtsql --config $E/cfg/sd_${m}_th_a.yaml > $E/gen_sd_${m}_a.log 2>&1 ) &
  ( $PY -m mtsql --config $E/cfg/sd_${m}_th_b.yaml > $E/gen_sd_${m}_b.log 2>&1 ) &
  ( $PY -m mtsql --config $E/cfg/cd_${m}_th.yaml > $E/gen_cd_${m}.log 2>&1 ) &
  wait
  $PY $D/merge.py e313b_e139_plan2 e335sd_${m}_th e335sd_${m}_th_a e335sd_${m}_th_b >> $L 2>&1
  echo "生成完成 ${m}_th $(date +%m-%d_%H:%M)" >> $L
  ( DSN=SParC RUNS=$RS $PY $D/slot7dev.py e335sd_${m}_th 2>&1 | grep -v -i "$F" | tail -1 >> $E/slot7_dev.log
    DSN=CoSQL RUNS=$CG $PY $D/slot7dev.py e335cd_${m}_th 2>&1 | grep -v -i "$F" | tail -1 >> $E/slot7_dev.log ) &
done
wait
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
