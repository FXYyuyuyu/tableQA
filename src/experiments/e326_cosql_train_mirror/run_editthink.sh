#!/bin/bash
# e326 步骤 21:编辑式 + think(e122 SParC dev 单链 +11)在 CoSQL train 镜像(8017)与 SParC train 镜像(8018)上独立运行,完成后各自换槽筛选(槽 2 edit ← editthink)。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1
D=src/experiments/e326_cosql_train_mirror; L=$D/run_editthink.log
echo "开始 $(date +%m-%d_%H:%M)" >> $L
( $PY -m mtsql --config $D/cfg/editthink.yaml > $D/gen_editthink.log 2>&1; echo "CoSQL 生成完成 $(wc -l < src/runs/e326t_editthink/traces.jsonl) $(date +%m-%d_%H:%M)" >> $L ) &
( $PY -m mtsql --config $D/cfg/sp_editthink.yaml > $D/gen_sp_editthink.log 2>&1; echo "SParC 生成完成 $(wc -l < src/runs/e326sp_editthink/traces.jsonl) $(date +%m-%d_%H:%M)" >> $L ) &
wait
F="grep --line-buffered -v -i warn\|AST\ v\|内聚度\|关系\ \ \|执行签名\ \ \|端到端\|^$"
UGROUND=1 NOJ2=1 IXPREF=1 $PY $D/slot_swap.py cosql 2 e326t_editthink 2>&1 | grep -v -i "warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$" | tee -a $D/slot_swap.log >> $L
UGROUND=1 NOJ2=1 IXPREF=1 $PY $D/slot_swap.py sparc 2 e326sp_editthink 2>&1 | grep -v -i "warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$" | tee -a $D/slot_swap.log >> $L
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
