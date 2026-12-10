#!/bin/sh
set -eu
cd /data/fxy/workspace/text2sql-multiturn-GPT
d=src/experiments/e474_e422_backbones
py=/data/fxy/envs/CoE-SQL/bin/python
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
"$py" -u "$d/evaluate_backbone.py" "$1" > "$d/eval_$1.log" 2>&1
"$py" -u "$d/verify_backbone.py" "$1" > "$d/verify_$1.log" 2>&1
flock "$d/publish.lock" "$py" "$d/publish.py"
flock "$d/publish.lock" python3 "$d/turn_analysis.py"
if [ "$1" = llama_sc7 ]; then "$py" "$d/compare_sc7.py"; fi
