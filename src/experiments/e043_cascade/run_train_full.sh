#!/bin/bash
# e043 FULL cascade-recovery training (9025-turn rollouts): assemble (recovery x3) -> 4-bit QLoRA SFT
# (RAM freed, max_seq 4096 no loss) -> merge -> serve 8019 -> gold+pred eval -> gate. Uses GPU0.
cd /data/fxy/workspace/text2sql-multiturn-GPT
LOG=log_e043_roll_full.txt   # append training log here for continuity
echo "=== e043 FULL train start $(date) ===" >> $LOG

python3 - <<'PY'
import json, random
from collections import Counter, defaultdict
random.seed(42)
E=defaultdict(list)
for l in open('src/experiments/e043_cascade/corpus.jsonl'):
    e=json.loads(l); E[e['kind']].append(e)
# recovery x3 (the cascade signal, high weight) + clean_anchor (anti-collapse) + invariance (light reg)
out = E['recovery']*3 + random.sample(E['clean_anchor'], min(2500,len(E['clean_anchor']))) \
      + random.sample(E['invariance'], min(1000,len(E['invariance'])))
random.shuffle(out)
open('src/experiments/e043_cascade/train_full.jsonl','w').write('\n'.join(json.dumps(x,ensure_ascii=False) for x in out)+'\n')
print('train_full:',len(out),dict(Counter(e['kind'] for e in out)))
PY

CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/fxy/software/miniconda3/envs/qwen_tune/bin/python \
  src/experiments/e041_think_star/train_star.py \
  --data src/experiments/e043_cascade/train_full.jsonl --out src/runs/e043_full \
  --epochs 2 --max_seq 4096 --accum 32 >> $LOG 2>&1
[ -f src/runs/e043_full/adapter_model.safetensors ] || { echo "NO ADAPTER" >> $LOG; exit 1; }
M=/data/fxy/models/e043_full_merged
CUDA_VISIBLE_DEVICES=0 /home/fxy/software/miniconda3/envs/qwen_tune/bin/python \
  src/experiments/e034_sft/merge_lora.py --adapter src/runs/e043_full --out $M --gpu >> $LOG 2>&1
CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_HOME=/usr/local/cuda-12.2 \
  /home/fxy/software/miniconda3/envs/vllm/bin/vllm serve $M --served-model-name Qwen3-8B-star \
  --port 8019 --gpu-memory-utilization 0.9 --max-model-len 12000 > log_serve_e043full.txt 2>&1 &
SV=$!
until curl -s -m3 http://localhost:8019/v1/models -x "" 2>/dev/null | grep -q Qwen3-8B-star; do
  kill -0 $SV 2>/dev/null || { echo "SERVER DIED" >> $LOG; exit 1; }; sleep 10; done
for hs in gold predicted; do
  rm -rf src/runs/e043_full_${hs}
  PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql \
    --config src/configs/e041_star_eval.yaml --run_name e043_full_${hs} --history_source $hs >> $LOG 2>&1
done
kill $SV 2>/dev/null
echo "E043 FULL TRAIN DONE $(date)" >> $LOG
