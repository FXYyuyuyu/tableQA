#!/bin/bash
# 用法:serve_tp2.sh <模型目录> <服务名> —— 两卡张量并行一个实例,端口 8017
for p in $(pgrep -f "vllm serve"); do kill $p; done; sleep 15; for p in $(pgrep -f "vllm serve"); do kill -9 $p; done; sleep 5
export FLASHINFER_DISABLE_VERSION_CHECK=1 CUDA_HOME=/data/vllm/venv/lib/python3.12/site-packages/nvidia/cu13
CUDA_VISIBLE_DEVICES=0,1 setsid nohup /data/vllm/venv/bin/vllm serve $1 --served-model-name $2 --host 127.0.0.1 --port 8017 \
  --tensor-parallel-size 2 --gpu-memory-utilization 0.92 --max-model-len 16384 --enable-prefix-caching > /data/fxy/vllm_8017.log 2>&1 < /dev/null &
for i in $(seq 1 180); do curl -s --noproxy '*' http://127.0.0.1:8017/v1/models | grep -q "$2" && break; sleep 10; done
curl -s --noproxy '*' http://127.0.0.1:8017/v1/models | grep -q "$2" && echo "就绪 8017 $2" || { echo "失败"; tail -30 /data/fxy/vllm_8017.log; }
