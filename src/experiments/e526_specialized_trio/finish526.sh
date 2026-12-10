#!/bin/sh
set -eu
cd "$(dirname "$0")/../../.."
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
p=src/experiments/e526_specialized_trio
py=/data/fxy/envs/CoE-SQL/bin/python
count() {
    find "$p/rollouts/$1" -maxdepth 1 -name '*.json' | wc -l
}
run_dataset() {
    ds=$1
    target=$2
    attempts=0
    while [ "$(count "$ds")" -lt "$target" ]; do
        if ! tmux has-session -t "=e526_$ds" 2>/dev/null; then
            if [ "$(count "$ds")" -ge "$target" ]; then
                break
            fi
            attempts=$((attempts+1))
            if [ "$attempts" -gt 2 ]; then
                echo "$ds shard recovery exhausted"
                return 1
            fi
            if ! WORKERS=24 "$py" -u "$p/generate526.py" "$ds" >>"$p/generation_$ds.log" 2>&1; then
                sleep 10
            fi
        else
            sleep 25
        fi
    done
    "$py" -u "$p/score526.py" "$ds" >>"$p/scoring_$ds.log" 2>&1
}
failed=0
run_dataset sparc 420 || failed=1
run_dataset cosql 600 || failed=1
if [ "$failed" -eq 0 ]; then
    "$py" "$p/status526.py" --render
fi
exit "$failed"
