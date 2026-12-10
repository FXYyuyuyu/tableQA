#!/bin/sh
cd /data/fxy/workspace/text2sql-multiturn-GPT || exit 1
export PYTHONPATH=src:. NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while :; do
 if /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -c 'import json,sys;from pathlib import Path;p=Path("src/experiments/e355_typed_reference/pipeline_status.json");sys.exit(not p.exists() or json.loads(p.read_text()).get("state") not in ["complete","failed"])'; then break; fi
 sleep 15
done
exec /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -u src/experiments/e350_normalized_history/evaluate.py --stream
