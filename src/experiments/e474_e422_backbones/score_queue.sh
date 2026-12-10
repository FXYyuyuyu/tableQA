#!/bin/sh
set -eu
cd /data/fxy/workspace/text2sql-multiturn-GPT
p=src/experiments/e474_e422_backbones
py=/data/fxy/envs/CoE-SQL/bin/python
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
while :; do
  remaining=0
  for name in deepseek7 deepseek llama; do
    if test -f "$p/report_$name.json" || test -f "$p/score_failed_$name"; then continue; fi
    stage=$(cat "$p/status_$name.txt" 2>/dev/null || true)
    if test "$stage" = failed; then continue; fi
    if test "$stage" != complete; then
      remaining=1
      continue
    fi
    if "$py" -u "$p/evaluate_backbone.py" "$name" > "$p/eval_$name.log" 2>&1 &&
       "$py" -u "$p/verify_backbone.py" "$name" > "$p/verify_$name.log" 2>&1; then
      "$py" "$p/publish.py"
    else
      touch "$p/score_failed_$name"
    fi
  done
  test "$remaining" -ne 0 || exit 0
  sleep 20
done
