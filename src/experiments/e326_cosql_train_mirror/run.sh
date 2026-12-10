#!/bin/bash
# e326 CoSQL train 镜像(随机 600 段 / 2058 轮 / 135 库,种子 0;同库检索排除):现役 CoSQL 池 8 链独立运行 → e320 统一共识同步(sql 版,与 CoSQL 正式最优同配置)。
# 用途：在 CoSQL 上设计新机制的独立设计集(dev 只做一次确认)。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1
D=src/experiments/e326_cosql_train_mirror; L=$D/run.log; N=2058
K="e055fp_lesson plan2 edit e170fix e005 a7ng chainrw compedit"
echo "e326 开始 $(date +%m-%d_%H:%M)" >> $L
for k in $K; do
  ( n=$(wc -l < src/runs/e326t_$k/traces.jsonl 2>/dev/null || echo 0)
    [ "$n" -ge $N ] || $PY -m mtsql --config $D/cfg/$k.yaml > $D/gen_$k.log 2>&1
    echo "完成 $k $(wc -l < src/runs/e326t_$k/traces.jsonl) 轮 $(date +%m-%d_%H:%M)" >> $L ) &
done
wait
for k in $K; do n=$(wc -l < src/runs/e326t_$k/traces.jsonl 2>/dev/null || echo 0); [ "$n" -ge $N ] || { echo "轨迹不完整 $k $n/$N,停止" >> $L; exit 1; }; done
POOL="0=e326t_e055fp_lesson,1=e326t_plan2,2=e326t_edit,3=e326t_e170fix,4=e326t_e005,5=e326t_a7ng,6=e326t_chainrw,7=e326t_compedit"
$PY src/experiments/e237_sync_consensus/sync_consensus.py train --mode replace --min_votes 5 --withhold_theta 2 --withhold_mode sql --tag e326ts --pool_replace "$POOL" > $D/sync.log 2>&1
for k in $K; do n=$(wc -l < src/runs/e326ts_e326t_$k/traces.jsonl 2>/dev/null || echo 0); echo "同步 $k $n/$N" >> $L; done
echo "e326 完成 $(date +%m-%d_%H:%M)" >> $L
