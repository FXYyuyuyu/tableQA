#!/bin/bash
# e316 P4 驱动(setsid nohup;等 P3 完成后开跑):跨基座、冻结配置原样 —— Qwen3-4B / 14B(TP2,显存 0.87)/ 1.7B。
# 每基座:7 链独立 → A7 门控池映射(同基座,不混模型)→ A7 独立 → 同步 τ=5(以独立为原始)→ 部署栈(无路由)不同步 / 同步 → 六指标 + 多样性;
# 最后恢复 8B 服务并核对引擎(不一致时只重启 8017,最多 5 次)。安全:有非 e316 的生成任务在用 vLLM 时不换模型(记日志后退出)。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
until grep -q "P2d 完成" $E/run.log; do sleep 300; done   # 10-25 调整:CoSQL 纯范式池与 SC@8(P2c/P2d)之后、P3 之前
busy=$(pgrep -af python | grep -E "mtsql|sync_consensus|sync_run|sc_run" | grep -v e316 | grep -v grep)
[ -z "$busy" ] || { echo "P4 跳过:有其它生成任务在用 vLLM $(date +%m-%d_%H:%M)" >> $E/run.log; echo "$busy" >> $E/p4_busy.log; exit 0; }
echo "P4 开始 $(date +%m-%d_%H:%M)" >> $E/run.log
CH=(e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 e312d_p7)
VENV=/data/vllm/venv; CU=$VENV/lib/python3.12/site-packages/nvidia/cu13

stopall() {
  for p in $(pgrep -f "vllm serve"); do kill $p; done; sleep 15
  for p in $(pgrep -f "vllm serve"); do kill -9 $p; done
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do [ "$(ps -o user= -p $p 2>/dev/null | tr -d ' ')" = fxy ] && kill -9 $p; done
  for i in $(seq 1 60); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s}'); [ "$u" -lt 2000 ] && break; sleep 5; done
}
serve2() { bash src/experiments/e256_scale/serve.sh $1 $2 > $E/p4_serve.log 2>&1; grep -q "就绪 8017" $E/p4_serve.log && grep -q "就绪 8018" $E/p4_serve.log; }
servetp() {
  FLASHINFER_DISABLE_VERSION_CHECK=1 CUDA_HOME=$CU CUDA_VISIBLE_DEVICES=0,1 setsid nohup $VENV/bin/vllm serve $1 --served-model-name $2 --host 127.0.0.1 --port 8017 \
    --tensor-parallel-size 2 --gpu-memory-utilization 0.87 --max-model-len 16384 --enable-prefix-caching > /data/fxy/vllm_8017.log 2>&1 < /dev/null &
  for i in $(seq 1 240); do curl -s --noproxy '*' http://127.0.0.1:8017/v1/models | grep -q "$2" && return 0; sleep 10; done; return 1
}
runbase() {   # <M> <模型目录> <服务名> <TP2 0|1>
  M=$1; DIR=$2; NAME=$3; TP=$4
  grep -q "完成 P4 $M " $E/run.log && return 0   # 续跑:已完成的基座跳过
  echo "P4 $M 开始 $(date +%m-%d_%H:%M)" >> $E/run.log
  stopall
  if [ "$TP" = 1 ]; then servetp $DIR $NAME; else serve2 $DIR $NAME; fi || { echo "P4 $M 服务失败,跳过 $(date +%m-%d_%H:%M)" >> $E/run.log; return 1; }
  $PY $E/p4_prep.py cfgs $M $NAME $TP >> $E/p4_$M.log 2>&1
  r() { [ "$(wc -l < src/runs/${M}f_$1/traces.jsonl 2>/dev/null || echo 0)" -ge 1203 ] || $PY -m mtsql --config $E/cfg/p4/${M}_$1.yaml > $E/p4_${M}_$1.log 2>&1; }
  (r e215d_e055fp_lessonfirst; r e139_edit; r e139_e005; r e142_chainrw_bankv2) & g1=$!
  (r e139_plan2; r e224d_e170_fix; r e312d_p7) & g2=$!
  wait $g1 $g2          # 只等两组链(TP2 时 vLLM 是本脚本的后台子进程,裸 wait 会永远等它)
  $PY $E/p4_prep.py poolmap $M >> $E/p4_$M.log 2>&1
  r e179d_opfirst_a7
  for c in ${CH[@]}; do [ "$(wc -l < src/runs/${M}f_$c/traces.jsonl 2>/dev/null || echo 0)" -ge 1203 ] || { echo "P4 $M $c 不完整,跳过该基座 $(date +%m-%d_%H:%M)" >> $E/run.log; return 1; }; done
  POOL=""; i=0; for c in ${CH[@]}; do POOL="$POOL,$i=${M}f_$c"; i=$((i+1)); done
  $PY src/experiments/e237_sync_consensus/sync_consensus.py dev --mode replace --tag ${M}fs --min_votes 5 --pool_replace "${POOL#,}" > $E/p4_${M}_sync.log 2>&1
  RNm=""; RSm=""; for c in ${CH[@]}; do RNm="$RNm,${M}f_$c"; RSm="$RSm,${M}fs_${M}f_$c"; done
  deploy e316${M}ns "${RNm#,}" none; deploy e316${M}sy "${RSm#,}" none
  { echo "=== $M 同步 对 不同步(无路由;A = 不同步)"; cmp6 $E/pred_e316${M}ns_em.sql $E/pred_e316${M}sy_em.sql ${M}_sync; imb $E/pred_e316${M}ns_em.sql $E/pred_e316${M}sy_em.sql "$M 同步 vs 不同步"
    echo "=== $M 多样性(不同步池)"; $PY $E/p4_diversity.py "q8b=,$M=${M}f_" 2>&1 | grep -v -i warn; } > $E/result_p4_$M.log 2>&1
  echo "完成 P4 $M $(date +%m-%d_%H:%M)" >> $E/run.log
}
restore8b() {
  stopall
  bash src/experiments/e256_scale/serve.sh /data/fxy/models/qwen3-8b Qwen3-8B > $E/p4_restore.log 2>&1
  for a in 1 2 3 4 5; do
    NO_PROXY=localhost,127.0.0.1 $PY src/experiments/e225_follow_form/check_engine.py >> $E/p4_restore.log 2>&1 && { echo "8B 已恢复,引擎一致 $(date +%m-%d_%H:%M)" >> $E/run.log; return 0; }
    for p in $(pgrep -f "vllm serve.*--port 8017"); do kill $p; done; sleep 20
    for p in $(pgrep -f "vllm serve.*--port 8017"); do kill -9 $p; done
    for p in $(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader); do [ "$(ps -o user= -p $p 2>/dev/null | tr -d ' ')" = fxy ] && kill -9 $p; done; sleep 15
    VLLM_BATCH_INVARIANT=1 FLASHINFER_DISABLE_VERSION_CHECK=1 CUDA_HOME=$CU CUDA_VISIBLE_DEVICES=0 setsid nohup $VENV/bin/vllm serve /data/fxy/models/qwen3-8b --served-model-name Qwen3-8B \
      --host 127.0.0.1 --port 8017 --gpu-memory-utilization 0.90 --max-model-len 16384 --enable-prefix-caching > /data/fxy/vllm_8017.log 2>&1 < /dev/null &
    for i in $(seq 1 240); do curl -s --noproxy '*' http://127.0.0.1:8017/v1/models | grep -q Qwen3-8B && break; sleep 10; done
  done
  echo "8B 恢复后引擎仍不一致(5 次),待人工处理 $(date +%m-%d_%H:%M)" >> $E/run.log
}
runbase q4b /data/fxy/models/qwen3-4b Qwen3-4B 0
runbase q14b /data/fxy/models/qwen3-14b Qwen3-14B 1
runbase q17b /data/fxy/models/qwen3-1.7b Qwen3-1.7B 0
restore8b
echo "P4 完成 $(date +%m-%d_%H:%M)" >> $E/run.log
