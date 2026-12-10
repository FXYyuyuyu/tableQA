#!/bin/bash
# e334 步骤 19:状态编译链(e201 stcomp,开 think,JSON 状态 + 确定性编译)CoSQL train / dev 当前代码独立运行 → 槽 7 静态换槽。
# SParC 已有 e201b(train)/e201d(dev)对空槽 +0.41/+0.71、+0.50/+0.47。机器 11-02 13:16 重启，先起服务 + check_engine。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8 NO_PROXY=localhost,127.0.0.1
D=src/experiments/e334_witness_chain; L=$D/run_stcomp.log; F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'
echo "开始 $(date +%m-%d_%H:%M)" >> $L
bash src/experiments/e256_scale/serve.sh /data/fxy/models/qwen3-8b Qwen3-8B >> $L 2>&1
VENV=/data/vllm/venv; CU=$VENV/lib/python3.12/site-packages/nvidia/cu13; ok=0
for k in 1 2 3 4; do
  $PY src/experiments/e225_follow_form/check_engine.py > $D/check_engine_$k.log 2>&1
  tail -1 $D/check_engine_$k.log | grep -q "引擎一致" && { ok=1; echo "第 $k 次检查引擎一致 $(date +%m-%d_%H:%M)" >> $L; break; }
  echo "第 $k 次引擎不一致，重启 8017" >> $L
  for p in $(ps -eo pid,cmd | awk '/vllm serve/ && /--port 8017/ && !/awk/ {print $1}'); do kill $p; done; sleep 20
  for p in $(ps -eo pid,cmd | awk '/vllm serve/ && /--port 8017/ && !/awk/ {print $1}'); do kill -9 $p; done; sleep 5
  VLLM_BATCH_INVARIANT=1 FLASHINFER_DISABLE_VERSION_CHECK=1 CUDA_HOME=$CU CUDA_VISIBLE_DEVICES=0 setsid nohup $VENV/bin/vllm serve /data/fxy/models/qwen3-8b --served-model-name Qwen3-8B \
    --host 127.0.0.1 --port 8017 --gpu-memory-utilization 0.90 --max-model-len 16384 --enable-prefix-caching > /data/fxy/vllm_8017.log 2>&1 < /dev/null &
  for i in $(seq 1 240); do curl -s --noproxy '*' http://127.0.0.1:8017/v1/models | grep -q Qwen3-8B && break; sleep 10; done
done
[ $ok = 1 ] || { echo "引擎四次均不一致，停止" >> $L; exit 1; }
( $PY -m mtsql --config $D/cfg/stcomp_cdev.yaml > $D/gen_stcomp_cdev.log 2>&1; echo "生成完成 dev $(date +%m-%d_%H:%M)" >> $L ) &
( $PY -m mtsql --config $D/cfg/stcomp_ctr.yaml > $D/gen_stcomp_ctr.log 2>&1; echo "生成完成 train $(date +%m-%d_%H:%M)" >> $L ) &
wait
$PY $D/slot7.py cosql e334t_stcomp 2>&1 | grep -v -i "$F" > $D/slot7_stcomp_ctr.log
CG=$(echo e055fp_lesson plan2 edit e170fix e005 a7 chainrw compedit | tr ' ' '\n' | sed 's/^/e316cs_e316c_/' | paste -sd,)
DSN=CoSQL RUNS=$CG $PY $D/slot7dev.py e334c_stcomp 2>&1 | grep -v -i "$F" > $D/slot7_stcomp_cdev.log
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
