#!/bin/bash
# e340:一条 GPU 通道顺序跑候选(train:SParC 两半 + CoSQL 同时跑,跑完合并)。用法:run_lane.sh <端口> <候选...>
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8 NO_PROXY=localhost,127.0.0.1
D=src/experiments/e340_error_targeted; P=$1; shift; L=$D/run_lane_$P.log
for c in "$@"; do
  echo "开始 $c $(date +%m-%d_%H:%M)" >> $L
  pids=()
  for t in s_a s_b c; do
    sed "s#localhost:PORT#localhost:$P#" $D/cfg/${t}_$c.yaml > $D/cfg/_run_${t}_$c.yaml
    ( $PY -m mtsql --config $D/cfg/_run_${t}_$c.yaml > $D/gen_${t}_$c.log 2>&1 ) &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  if ((failed)); then echo "中止 $c:至少一个生成进程失败" >> $L; exit 1; fi
  $PY src/experiments/e334_witness_chain/merge.py e247t5_e147_plan2 e340s_$c e340s_${c}_a e340s_${c}_b >> $L 2>&1
  echo "完成 $c $(date +%m-%d_%H:%M) 空输出 s_a=$(grep -c 'pred_sql\": \"\"' src/runs/e340s_${c}_a/traces.jsonl) c=$(grep -c 'pred_sql\": \"\"' src/runs/e340t_$c/traces.jsonl)" >> $L
done
echo "通道 $P 结束 $(date +%m-%d_%H:%M)" >> $L
