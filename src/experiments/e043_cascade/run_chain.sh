#!/bin/bash
# e043 cascade-recovery SFT (bf16 load to dodge RAM OOM) -> merge(gpu) -> serve 8019 -> gold+pred eval.
cd /data/fxy/workspace/text2sql-multiturn-GPT
LOG=log_e043_cascade.txt
echo "=== e043 SFT(bf16) start $(date) ===" > $LOG
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/fxy/software/miniconda3/envs/qwen_tune/bin/python \
  src/experiments/e041_think_star/train_star.py \
  --data src/experiments/e043_cascade/train.jsonl --out src/runs/e043_cascade \
  --epochs 2 --max_seq 3072 --accum 32 --load_bf16 >> $LOG 2>&1
[ -f src/runs/e043_cascade/adapter_model.safetensors ] || { echo "NO ADAPTER" >> $LOG; exit 1; }
M=/data/fxy/models/e043_cascade_merged
CUDA_VISIBLE_DEVICES=1 /home/fxy/software/miniconda3/envs/qwen_tune/bin/python \
  src/experiments/e034_sft/merge_lora.py --adapter src/runs/e043_cascade --out $M --gpu >> $LOG 2>&1
[ -f $M/model.safetensors.index.json ] || [ -f $M/model.safetensors ] || { echo "MERGE FAILED" >> $LOG; exit 1; }
CUDA_VISIBLE_DEVICES=1 VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_HOME=/usr/local/cuda-12.2 \
  /home/fxy/software/miniconda3/envs/vllm/bin/vllm serve $M --served-model-name Qwen3-8B-star \
  --port 8019 --gpu-memory-utilization 0.9 --max-model-len 12000 > log_serve_e043.txt 2>&1 &
SV=$!
until curl -s -m3 http://localhost:8019/v1/models -x "" 2>/dev/null | grep -q Qwen3-8B-star; do
  kill -0 $SV 2>/dev/null || { echo "SERVER DIED" >> $LOG; exit 1; }; sleep 10; done
echo "=== server up $(date) ===" >> $LOG
for hs in gold predicted; do
  rm -rf src/runs/e043_eval_${hs}
  PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql \
    --config src/configs/e041_star_eval.yaml --run_name e043_eval_${hs} --history_source $hs >> $LOG 2>&1
done
kill $SV 2>/dev/null
echo "E043 DONE $(date)" >> $LOG
