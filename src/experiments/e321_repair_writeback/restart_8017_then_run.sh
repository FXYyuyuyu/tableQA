#!/bin/bash
# 只重启 8017 直到 check_engine 通过(最多 4 次),通过后启动 e321 run.sh
cd /data/fxy/workspace/text2sql-multiturn-GPT; W=src/experiments/e321_repair_writeback; L=$W/run.log
export VLLM_BATCH_INVARIANT=1 FLASHINFER_DISABLE_VERSION_CHECK=1 CUDA_HOME=/data/vllm/venv/lib/python3.12/site-packages/nvidia/cu13
for k in 1 2 3 4; do
  for p in $(ps -eo pid,cmd | awk '/vllm serve/ && /--port 8017/ && !/awk/ {print $1}'); do kill $p; done; sleep 20
  for p in $(ps -eo pid,cmd | awk '/vllm serve/ && /--port 8017/ && !/awk/ {print $1}'); do kill -9 $p; done; sleep 5
  CUDA_VISIBLE_DEVICES=0 setsid nohup /data/vllm/venv/bin/vllm serve /data/fxy/models/qwen3-8b --served-model-name Qwen3-8B --host 127.0.0.1 --port 8017 \
    --gpu-memory-utilization 0.90 --max-model-len 16384 --enable-prefix-caching > /data/fxy/vllm_8017.log 2>&1 < /dev/null &
  for i in $(seq 1 240); do curl -s --noproxy '*' http://127.0.0.1:8017/v1/models | grep -q Qwen3-8B && break; sleep 10; done
  /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python src/experiments/e225_follow_form/check_engine.py > $W/check_engine_$k.log 2>&1
  if tail -1 $W/check_engine_$k.log | grep -q "引擎一致"; then echo "8017 第 $k 次重启后引擎一致 $(date +%m-%d_%H:%M)" >> $L; bash $W/run.sh; exit 0; fi
  echo "8017 第 $k 次重启仍不一致 $(date +%m-%d_%H:%M)" >> $L
done
echo "8017 四次重启均不一致，未启动 e321" >> $L
