#!/bin/bash
# e034 eval: merge adapter -> serve on GPU1 -> inference (predicted history, no-think) -> EX+TS.
# Usage: bash src/experiments/e034_sft/run_eval.sh <adapter_dir> <tag>
#   e.g. bash .../run_eval.sh src/runs/sft_b0/checkpoint-283 b0_e1
set -e
cd /data/fxy/workspace/text2sql-multiturn-GPT
ADAPTER="$1"; TAG="$2"
MERGED="/data/fxy/models/${TAG}_merged"
PORT=8019

echo "[$TAG] merge $ADAPTER -> $MERGED"
[ -f "$MERGED/config.json" ] || CUDA_VISIBLE_DEVICES=1 \
  /home/fxy/software/miniconda3/envs/qwen_tune/bin/python \
  src/experiments/e034_sft/merge_lora.py --adapter "$ADAPTER" --out "$MERGED"

echo "[$TAG] serve on $PORT"
CUDA_VISIBLE_DEVICES=1 VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_HOME=/usr/local/cuda-12.2 \
  /home/fxy/software/miniconda3/envs/vllm/bin/vllm serve "$MERGED" \
  --served-model-name Qwen3-8B-sft --port $PORT \
  --gpu-memory-utilization 0.9 --max-model-len 12000 > log_serve_${TAG}.txt 2>&1 &
SVPID=$!
until curl -s -m 3 http://localhost:$PORT/v1/models -x "" 2>/dev/null | grep -q Qwen3-8B-sft; do
  if ! kill -0 $SVPID 2>/dev/null; then echo "[$TAG] SERVER DIED"; tail -8 log_serve_${TAG}.txt; exit 1; fi
  sleep 10
done

echo "[$TAG] inference (predicted history, no-think)"
rm -rf src/runs/${TAG}_eval
PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql \
  --config src/configs/e034_sft_eval.yaml --run_name ${TAG}_eval > log_${TAG}_eval.txt 2>&1 || true

echo "[$TAG] metrics:"; grep -o "metrics: .*" log_${TAG}_eval.txt | tail -1 | head -c 300
kill $SVPID 2>/dev/null || true
sleep 5
echo; echo "[$TAG] done -> src/runs/${TAG}_eval"
