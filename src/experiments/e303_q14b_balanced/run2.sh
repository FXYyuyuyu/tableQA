#!/bin/bash
# e303 重试:等显存释放后起 14B(TP2),日志单独保存;生成 3 条不展开链 → 切回 8B + 引擎检查 → 诊断
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e303_q14b_balanced; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
echo "重试3开始 $(date +%H:%M)" >> $E/run.log
for p in $(pgrep -f "vllm serve"); do kill $p; done; sleep 20; for p in $(pgrep -f "vllm serve"); do kill -9 $p; done
for i in $(seq 1 60); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); [ "$u" -lt 1000 ] && break; sleep 5; done
echo "显存已释放(最大占用 ${u}MiB)$(date +%H:%M)" >> $E/run.log
export FLASHINFER_DISABLE_VERSION_CHECK=1 CUDA_HOME=/data/vllm/venv/lib/python3.12/site-packages/nvidia/cu13
CUDA_VISIBLE_DEVICES=0,1 setsid nohup /data/vllm/venv/bin/vllm serve /data/fxy/models/qwen3-14b --served-model-name Qwen3-14B --host 127.0.0.1 --port 8017 \
  --tensor-parallel-size 2 --gpu-memory-utilization 0.87 --max-model-len 16384 --enable-prefix-caching > $E/vllm14.log 2>&1 < /dev/null &
for i in $(seq 1 240); do curl -s --noproxy '*' http://127.0.0.1:8017/v1/models | grep -q Qwen3-14B && break; sleep 10; done
if curl -s --noproxy '*' http://127.0.0.1:8017/v1/models | grep -q Qwen3-14B; then
  echo "14B 就绪 $(date +%H:%M)" >> $E/run.log
  r() { $PY -m mtsql --config $E/q14b_e303_$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)" >> $E/run.log; }
  (r plan2_nt) & (r chainrw_nt) & (r a7_nt) & wait
else echo "14B 再次失败,见 vllm14.log" >> $E/run.log; fi
echo "=== 生成完成3 $(date +%H:%M)" >> $E/run.log
src/experiments/e256_scale/serve.sh /data/fxy/models/qwen3-8b Qwen3-8B >> $E/run.log 2>&1
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1; tail -1 $E/check_engine.log >> $E/run.log
if grep -q "完成 a7_nt" $E/run.log; then
  export R2_PREC=1; exec 9>/data/fxy/.chan_eval.lock; flock 9
  for r in plan2_nt chainrw_nt a7_nt; do CHAN_OUT=src/experiments/e268_value_audit/chan_eval_r2p.json $PY src/experiments/reserve_pool/chan_eval.py src/runs/q14b_e303_$r > $E/chan_$r.log 2>&1; done
  flock -u 9
  $PY $E/diag.py 2>&1 | grep -v -i "warn\|AST v\|it/s\|内聚度\|关系  \|执行签名  \|端到端\|^===\|^$" > $E/diag.log
fi
echo "=== 全部完成3 $(date +%H:%M)" >> $E/run.log
