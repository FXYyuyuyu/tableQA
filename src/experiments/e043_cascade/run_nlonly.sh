#!/bin/bash
# NL-only full dev eval: 2 shards on 2 GPUs (bf16, bypasses RAM-blocked vllm), then score TS.
cd /data/fxy/workspace/text2sql-multiturn-GPT
LOG=log_e043_nlonly.txt; echo "=== NL-only eval start $(date) ===" > $LOG
GEN=/home/fxy/software/miniconda3/envs/qwen_tune/bin/python
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src:. TOKENIZERS_PARALLELISM=false $GEN \
  src/experiments/e043_cascade/nl_only_eval.py --shard 0 --nshards 2 \
  --out src/runs/_nlonly_0.jsonl --batch 6 --max_new 3000 >> $LOG 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:. TOKENIZERS_PARALLELISM=false $GEN \
  src/experiments/e043_cascade/nl_only_eval.py --shard 1 --nshards 2 \
  --out src/runs/_nlonly_1.jsonl --batch 6 --max_new 3000 >> $LOG 2>&1 &
P1=$!
wait $P0; wait $P1
echo "=== both shards done, scoring $(date) ===" >> $LOG
PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python - >> $LOG 2>&1 <<'PY'
import json
from t2sql.genutil import ex_correct
rows=[]
for s in (0,1):
    rows += [json.loads(l) for l in open(f'src/runs/_nlonly_{s}.jsonl')]
n=len(rows); ts=sum(bool(ex_correct(r['pred_sql'],r['gold'],r['db'])) for r in rows)
print(f'NL-only: {n} turns | QM-TS = {100*ts/n:.2f}')
print(f'compare: pred-H 65.09 | gold-H 72.32')
PY
echo "E043 NLONLY DONE $(date)" >> $LOG
