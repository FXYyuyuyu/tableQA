#!/bin/sh
set -eu
cd "$(dirname "$0")/../../.."
run=src/experiments/e517_native_four
py=/data/fxy/envs/CoE-SQL/bin/python
export PYTHONPATH=src:. PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1
for ds in sparc cosql; do
    case "$ds" in sparc) total=422;; cosql) total=293;; esac
    while tmux has-session -t "=e517$ds" 2>/dev/null; do sleep 30; done
    attempts=0
    while [ "$(find "$run/$ds" -name '*.json' | wc -l)" -lt "$total" ]; do
        attempts=$((attempts+1))
        [ "$attempts" -le 3 ] || exit 1
        DIALOG_WORKERS=6 "$py" -u "$run/generate.py" "$ds" >>"$run/$ds.log" 2>&1 || true
    done
done
"$py" -u "$run/score.py"
