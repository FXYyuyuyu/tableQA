#!/bin/bash
# e279:下载完成后在 Qwen3-1.7B 上部署现役最优(e268 配置),完成后切回 8B 并核对引擎一致
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e256_scale; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; L=$E/run_q17b.log
until grep -q "全部完成 Qwen/Qwen3-1.7B" /data/fxy/models/qwen3-1.7b.download.log 2>/dev/null; do sleep 60; done
echo "下载完成 $(date +%m-%d_%H:%M)" >> $L; ls -la /data/fxy/models/qwen3-1.7b >> $L
$E/serve.sh /data/fxy/models/qwen3-1.7b Qwen3-1.7B > $E/serve_q17b.log 2>&1; cat $E/serve_q17b.log >> $L
grep -q "就绪 8017" $E/serve_q17b.log && grep -q "就绪 8018" $E/serve_q17b.log || { echo "1.7B 服务启动失败" >> $L; exit 1; }
$E/deploy_r2p.sh q17b Qwen3-1.7B > $E/deploy_q17b.log 2>&1; echo "部署结束 $(date +%m-%d_%H:%M)" >> $L
# 切回 8B
$E/serve.sh /data/fxy/models/qwen3-8b Qwen3-8B > $E/serve_8b_back.log 2>&1; cat $E/serve_8b_back.log >> $L
for t in 1 2 3; do
  if $PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine_back.log 2>&1; then echo "8B 引擎一致(第 $t 次)" >> $L; break; fi
  echo "8B 引擎不一致(第 $t 次),只重启 8017" >> $L
  for p in $(pgrep -f "vllm serve.*--port 8017"); do kill $p; done; sleep 15; for p in $(pgrep -f "vllm serve.*--port 8017"); do kill -9 $p; done; sleep 5
  export VLLM_BATCH_INVARIANT=1 FLASHINFER_DISABLE_VERSION_CHECK=1 CUDA_HOME=/data/vllm/venv/lib/python3.12/site-packages/nvidia/cu13
  CUDA_VISIBLE_DEVICES=0 setsid nohup /data/vllm/venv/bin/vllm serve /data/fxy/models/qwen3-8b --served-model-name Qwen3-8B --host 127.0.0.1 --port 8017 \
    --gpu-memory-utilization 0.90 --max-model-len 16384 --enable-prefix-caching > /data/fxy/vllm_8017.log 2>&1 < /dev/null &
  for i in $(seq 1 120); do curl -s --noproxy '*' http://127.0.0.1:8017/v1/models | grep -q Qwen3-8B && break; sleep 10; done
done
echo "=== 全部完成 $(date +%m-%d_%H:%M)" >> $L
