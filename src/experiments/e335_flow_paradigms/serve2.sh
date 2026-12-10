#!/bin/bash
# 起 8017(GPU0)+ 8018(GPU1),check_engine 不一致则重启对应端口(最多 4 次)
cd /data/fxy/workspace/text2sql-multiturn-GPT; E=src/experiments/e335_flow_paradigms; L=$E/serve2.log
export VLLM_BATCH_INVARIANT=1 FLASHINFER_DISABLE_VERSION_CHECK=1 CUDA_HOME=/data/vllm/venv/lib/python3.12/site-packages/nvidia/cu13
start() {  # $1 port $2 gpu
  for p in $(ps -eo pid,cmd | awk "/vllm serve/ && /--port $1/ && !/awk/ {print \$1}"); do kill $p; done; sleep 20
  for p in $(ps -eo pid,cmd | awk "/vllm serve/ && /--port $1/ && !/awk/ {print \$1}"); do kill -9 $p; done; sleep 5
  CUDA_VISIBLE_DEVICES=$2 setsid nohup /data/vllm/venv/bin/vllm serve /data/fxy/models/qwen3-8b --served-model-name Qwen3-8B --host 127.0.0.1 --port $1 \
    --gpu-memory-utilization 0.90 --max-model-len 16384 --enable-prefix-caching > /data/fxy/vllm_$1.log 2>&1 < /dev/null &
}
wait_up() { for i in $(seq 1 240); do curl -s --noproxy '*' http://127.0.0.1:$1/v1/models | grep -q Qwen3-8B && return 0; sleep 10; done; return 1; }
start 8017 0; start 8018 1; wait_up 8017; wait_up 8018
for k in 1 2 3 4; do
  /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python src/experiments/e225_follow_form/check_engine.py > $E/check_engine_$k.log 2>&1
  if tail -1 $E/check_engine_$k.log | grep -q "引擎一致"; then echo "第 $k 次检查引擎一致 $(date +%m-%d_%H:%M)" >> $L; exit 0; fi
  echo "第 $k 次不一致:$(tail -3 $E/check_engine_$k.log | tr '\n' ' ')" >> $L
  awk '$2=="8017" && $3=="False"{f=1} END{exit !f}' $E/check_engine_$k.log && { start 8017 0; wait_up 8017; }
  awk '$4=="8018" && $5=="False"{f=1} END{exit !f}' $E/check_engine_$k.log && { start 8018 1; wait_up 8018; }
done
echo "四次均不一致" >> $L
