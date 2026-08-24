#!/bin/bash
# Decontextualization test: single-turn SQL from INTENT, for pred-context AND gold-context INTENTs,
# on 2 GPUs. Then score TS + the INTENT-single-turn cascade tax vs full 7.23.
cd /data/fxy/workspace/text2sql-multiturn-GPT
LOG=log_e043_intent.txt; echo "=== intent-singleturn start $(date) ===" > $LOG
GEN=/home/fxy/software/miniconda3/envs/qwen_tune/bin/python
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src:. TOKENIZERS_PARALLELISM=false $GEN \
  src/experiments/e043_cascade/intent_singleturn_eval.py --src_run e017_think_qwen \
  --out src/runs/_intent_pred.jsonl --batch 6 --max_new 3000 >> $LOG 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:. TOKENIZERS_PARALLELISM=false $GEN \
  src/experiments/e043_cascade/intent_singleturn_eval.py --src_run e017_goldH_eval \
  --out src/runs/_intent_gold.jsonl --batch 6 --max_new 3000 >> $LOG 2>&1 &
P1=$!
wait $P0; wait $P1
echo "=== scoring $(date) ===" >> $LOG
PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python - >> $LOG 2>&1 <<'PY'
import json
from t2sql.genutil import ex_correct
def ts(f):
    r=[json.loads(l) for l in open(f)]
    return 100*sum(bool(ex_correct(x['pred_sql'],x['gold'],x['db'])) for x in r)/len(r), len(r)
tp,np=ts('src/runs/_intent_pred.jsonl'); tg,ng=ts('src/runs/_intent_gold.jsonl')
print(f'single-turn from PRED-context INTENT: QM-TS {tp:.2f} (n={np})')
print(f'single-turn from GOLD-context INTENT: QM-TS {tg:.2f} (n={ng})')
print(f'INTENT-single-turn cascade tax = {tg-tp:.2f}  (vs full history cascade tax 7.23)')
print(f'baselines: pred-H 65.09 | gold-H 72.32 | NL-only 63.01')
print(f'VERDICT: pred-INTENT-singleturn vs pred-H 65.09 = {tp-65.09:+.2f}')
PY
echo "E043 INTENT DONE $(date)" >> $LOG
