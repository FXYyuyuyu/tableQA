#!/bin/bash
# e327:CoSQL train 镜像上三条候选链独立运行(anchor / plain → 8017,reldrv → 8018),完成后 cand_eval 评估。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1
D=src/experiments/e327_cosql_followup_gen; L=$D/run.log
echo "开始 $(date +%m-%d_%H:%M)" >> $L
for v in anchor reldrv plain; do
  ( $PY -m mtsql --config $D/cfg/$v.yaml > $D/gen_$v.log 2>&1; echo "生成完成 $v $(wc -l < src/runs/e327t_$v/traces.jsonl) $(date +%m-%d_%H:%M)" >> $L ) &
done
wait
$PY $D/cand_eval.py e327t_anchor e327t_reldrv e327t_plain 2>&1 | grep -v -i "warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$" > $D/cand_eval.log
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
