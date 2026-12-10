#!/bin/sh
set -eu
cd "$(dirname "$0")/../../.."
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
p=src/experiments/e520_fixed_receiver
py=/data/fxy/envs/CoE-SQL/bin/python
ready() {
    "$py" -c 'from pathlib import Path; import json,sys; p=Path(sys.argv[1]); s,d=sys.argv[2:]; f=p/f"plan_{s}_{d}.json"; sys.exit(not f.exists() or len(list((p/s/d).glob("*.json")))!=len(json.loads(f.read_text())))' "$p" "$1" "$2"
}
for s in dev train; do
    for d in sparc cosql; do
        while tmux has-session -t "=e520_$d" 2>/dev/null && ! ready "$s" "$d"; do sleep 20; done
        if ! ready "$s" "$d"; then
            WORKERS=8 "$py" -u "$p/generate520.py" "$d" "$s" >> "$p/$d.log" 2>&1
        fi
    done
    if [ "$s" = dev ]; then
        "$py" -u "$p/score_dev520.py" >> "$p/score_dev.log" 2>&1
    else
        for d in sparc cosql; do
            "$py" -u "$p/score_train520.py" "$d" >> "$p/score_train_$d.log" 2>&1
        done
    fi
done
