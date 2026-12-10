#!/bin/bash
# e339:候选 dev 生成。用法:run_dev.sh <端口> <候选...>
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8 NO_PROXY=localhost,127.0.0.1
D=src/experiments/e339_diverse_prompts; P=$1; shift; L=$D/run_dev.log
for c in "$@"; do
  echo "开始 dev $c $(date +%m-%d_%H:%M)" >> $L
  for t in sd_a sd_b cd; do
    sed "s#localhost:PORT#localhost:$P#" $D/cfg/${t}_$c.yaml > $D/cfg/_run_${t}_$c.yaml
    ( $PY -m mtsql --config $D/cfg/_run_${t}_$c.yaml > $D/gen_${t}_$c.log 2>&1 ) &
  done
  wait
  $PY src/experiments/e334_witness_chain/merge.py e313b_e139_plan2 e339sd_$c e339sd_${c}_a e339sd_${c}_b >> $L 2>&1
  echo "完成 dev $c $(date +%m-%d_%H:%M)" >> $L
done
