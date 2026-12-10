#!/bin/bash
# e334:CoSQL train 镜像(600 段)见证优先链 witness 独立运行(两半分到 8017 / 8018),合并为 e334t_witness 后 cand_eval 评估(同 e327)。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1
D=src/experiments/e334_witness_chain; L=$D/run.log
echo "开始 $(date +%m-%d_%H:%M)" >> $L
for h in a b; do
  ( $PY -m mtsql --config $D/cfg/witness_$h.yaml > $D/gen_$h.log 2>&1; echo "生成完成 $h $(wc -l < src/runs/e334t_witness_$h/traces.jsonl) $(date +%m-%d_%H:%M)" >> $L ) &
done
wait
mkdir -p src/runs/e334t_witness && cat src/runs/e334t_witness_a/traces.jsonl src/runs/e334t_witness_b/traces.jsonl > src/runs/e334t_witness/traces.jsonl
$PY src/experiments/e327_cosql_followup_gen/cand_eval.py e334t_witness e327t_plain 2>&1 | grep -v -i "warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$" > $D/cand_eval.log
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
