#!/bin/bash
# e326 步骤 17b:CoSQL train 镜像跑 plan1(一次调用规划)单链，独立运行;完成后换槽筛选(槽 2 edit ← plan1)。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1
D=src/experiments/e326_cosql_train_mirror; L=$D/run_plan1.log
echo "开始 $(date +%m-%d_%H:%M)" >> $L
$PY -m mtsql --config $D/cfg/plan1.yaml > $D/gen_plan1.log 2>&1
echo "生成完成 $(wc -l < src/runs/e326t_plan1/traces.jsonl) 轮 $(date +%m-%d_%H:%M)" >> $L
[ "$(wc -l < src/runs/e326t_plan1/traces.jsonl)" -ge 2058 ] || { echo "轨迹不完整" >> $L; exit 1; }
UGROUND=1 NOJ2=1 IXPREF=1 $PY $D/slot_swap.py cosql 2 e326t_plan1 2>&1 | grep --line-buffered -v -i "warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$" | tee -a $D/slot_swap.log >> $L
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
