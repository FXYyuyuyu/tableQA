#!/bin/bash
# GPU0:8017 ← $1($2),GPU1:8018 ← $3($4)
for p in $(pgrep -f "vllm serve"); do kill $p; done; sleep 15; for p in $(pgrep -f "vllm serve"); do kill -9 $p; done; sleep 5
export VLLM_BATCH_INVARIANT=1 FLASHINFER_DISABLE_VERSION_CHECK=1 CUDA_HOME=/data/vllm/venv/lib/python3.12/site-packages/nvidia/cu13
CUDA_VISIBLE_DEVICES=0 setsid nohup /data/vllm/venv/bin/vllm serve $1 --served-model-name $2 --host 127.0.0.1 --port 8017 --gpu-memory-utilization 0.90 --max-model-len 16384 --enable-prefix-caching > /data/fxy/vllm_8017.log 2>&1 < /dev/null &
CUDA_VISIBLE_DEVICES=1 setsid nohup /data/vllm/venv/bin/vllm serve $3 --served-model-name $4 --host 127.0.0.1 --port 8018 --gpu-memory-utilization 0.90 --max-model-len 16384 --enable-prefix-caching > /data/fxy/vllm_8018.log 2>&1 < /dev/null &
for pn in "8017 $2" "8018 $4"; do set -- $pn
  for i in $(seq 1 120); do curl -s --noproxy '*' http://127.0.0.1:$1/v1/models | grep -q "$2" && break; sleep 10; done
  curl -s --noproxy '*' http://127.0.0.1:$1/v1/models | grep -q "$2" && echo "就绪 $1 $2" || echo "失败 $1 $2"; done
