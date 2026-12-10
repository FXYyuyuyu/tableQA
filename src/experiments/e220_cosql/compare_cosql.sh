#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e220_cosql; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export DS=cosql CACHE=$E/cache_cosql.jsonl PYTHONPATH=src:.
for p in "e170 T1" "T1 e215" "e170 e215"; do
  set -- $p; echo "=== $1 → $2"
  $PY src/experiments/e160_shape_values/compare_h1.py $E/out/pred_cosql_$1.sql $E/out/pred_cosql_$2.sql c$1v$2 2>&1 | grep -v "Warning\|it/s\]" | sed -n 1,7p
  $PY src/experiments/e182_e170_a7/im_boot.py $E/out/pred_cosql_$1.sql $E/out/pred_cosql_$2.sql c$1v$2 2>&1 | tail -1
done
