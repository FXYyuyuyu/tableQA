#!/bin/bash
# e330:CoSQL 首轮三个变体挪到空闲的 8018 续跑(runner 断点续跑，已完成对话不重跑)
cd /data/fxy/workspace/text2sql-multiturn-GPT; export PYTHONPATH=src:. R2_PREC=1
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; D=src/experiments/e330_clean_resources; L=$D/run_move.log
echo "开始 $(date +%m-%d_%H:%M)" >> $L
for v in sem none_sv full_sv; do
  ( $PY -m mtsql --config $D/cfg/cosql_$v.yaml >> $D/gen_cosql_$v.log 2>&1; echo "完成 cosql_$v $(wc -l < src/runs/e330c_$v/traces.jsonl) $(date +%m-%d_%H:%M)" >> $L ) &
done
wait
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
