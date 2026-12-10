#!/bin/sh
set -eu
cd "$(dirname "$0")/../../.."
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
p=src/experiments/e521_official_receiver
py=/data/fxy/envs/CoE-SQL/bin/python
for k in 7 6 5; do
    for ds in sparc cosql; do
        while ! "$py" -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); ds=sys.argv[2]; f=p/f"plan_dev_{ds}.json"; sys.exit(not f.exists() or set(json.loads(f.read_text()))!={q.stem for q in (p/"dev"/ds).glob("*.json")})' "$p/k$k" "$ds"; do
            tmux has-session -t "=e521_$ds" || exit 1
            sleep 15
        done
    done
    "$py" -u "$p/score521.py" "$k" > "$p/score$k.log" 2>&1
done
