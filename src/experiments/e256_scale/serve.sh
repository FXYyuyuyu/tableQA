#!/bin/bash
# 用法:serve.sh <模型目录> <服务名> [额外参数...] —— 停掉 8017/8018 上的 vLLM,在两张卡上各起一个实例;等待就绪
M=$1; N=$2; shift 2
for p in $(pgrep -f "vllm serve"); do kill $p; done
sleep 15
for p in $(pgrep -f "vllm serve"); do kill -9 $p; done; sleep 5
export VLLM_BATCH_INVARIANT=${VLLM_BATCH_INVARIANT:-1} FLASHINFER_DISABLE_VERSION_CHECK=1 CUDA_HOME=/data/vllm/venv/lib/python3.12/site-packages/nvidia/cu13
for g in 0 1; do
  port=$((8017 + g))
  CUDA_VISIBLE_DEVICES=$g setsid nohup /data/vllm/venv/bin/vllm serve $M --served-model-name $N --host 127.0.0.1 --port $port \
    --gpu-memory-utilization 0.90 --max-model-len 16384 --enable-prefix-caching "$@" > /data/fxy/vllm_$port.log 2>&1 < /dev/null &
done
for port in 8017 8018; do
  for i in $(seq 1 240); do curl -s --noproxy '*' http://127.0.0.1:$port/v1/models | grep -q "$N" && break; sleep 10; done
  curl -s --noproxy '*' http://127.0.0.1:$port/v1/models | grep -q "$N" && echo "就绪 $port $N" || { echo "失败 $port"; tail -20 /data/fxy/vllm_$port.log; }
done
