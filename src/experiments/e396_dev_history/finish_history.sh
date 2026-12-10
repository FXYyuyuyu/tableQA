#!/bin/sh
set -eu
cd "$(dirname "$0")/../../.."
exp=src/experiments/e396_dev_history
py=/data/fxy/envs/CoE-SQL/bin/python
export PYTHONPATH=src:.
export PYTHONHASHSEED=0
for ds in sparc cosql; do
    while tmux has-session -t "=e396_$ds" 2>/dev/null; do sleep 60; done
    case "$ds" in sparc) expected=422;; cosql) expected=293;; esac
    count=$(find "$exp/$ds" -maxdepth 1 -name '*.json' | wc -l)
    if [ "$count" -ne "$expected" ]; then
        DIALOG_WORKERS=4 "$py" -u "$exp/generate.py" "$ds" >> "$exp/generate_$ds.log" 2>&1
    fi
done
"$py" -u "$exp/evaluate.py" history
"$py" "$exp/summarize.py" history
