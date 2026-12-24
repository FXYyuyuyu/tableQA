#!/bin/sh
export VLLM_BATCH_INVARIANT=1 FLASHINFER_DISABLE_VERSION_CHECK=1 CUDA_HOME=/data/vllm/venv/lib/python3.12/site-packages/nvidia/cu13
export CUDA_VISIBLE_DEVICES=$1
exec /data/vllm/venv/bin/vllm serve /data/fxy/models/qwen3-4b --served-model-name Qwen3-4B --host 127.0.0.1 --port "$((8027+$1))" --gpu-memory-utilization 0.72 --max-model-len 16384 --enable-prefix-caching
