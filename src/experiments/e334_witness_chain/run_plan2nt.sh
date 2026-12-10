#!/bin/bash
# e334 步骤 15:plan2 无 think 链(e302 配置)CoSQL train / dev 独立运行 → 槽 7 静态换槽(SParC train/dev 已同号为正)。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8
D=src/experiments/e334_witness_chain; L=$D/run_plan2nt.log; F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'
echo "开始 $(date +%m-%d_%H:%M)" >> $L
( $PY -m mtsql --config $D/cfg/plan2nt_cdev.yaml > $D/gen_plan2nt_cdev.log 2>&1; echo "生成完成 dev $(date +%m-%d_%H:%M)" >> $L ) &
( $PY -m mtsql --config $D/cfg/plan2nt_ctr.yaml > $D/gen_plan2nt_ctr.log 2>&1; echo "生成完成 train $(date +%m-%d_%H:%M)" >> $L ) &
wait
$PY $D/slot7.py cosql e334t_plan2nt 2>&1 | grep -v -i "$F" > $D/slot7_plan2nt_ctr.log
CG=$(echo e055fp_lesson plan2 edit e170fix e005 a7 chainrw compedit | tr ' ' '\n' | sed 's/^/e316cs_e316c_/' | paste -sd,)
DSN=CoSQL RUNS=$CG $PY $D/slot7dev.py e334c_plan2nt 2>&1 | grep -v -i "$F" > $D/slot7_plan2nt_cdev.log
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
