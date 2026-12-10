#!/bin/bash
# e334:plain(e327 配置)SParC dev / train 镜像独立运行(两半)→ 合并 e334sdev_plain / e334str_plain(查 plain 换槽 3/7 在 SParC 是否同号)。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1
D=src/experiments/e334_witness_chain; L=$D/run_plain_sp.log
echo "开始 $(date +%m-%d_%H:%M)" >> $L
for s in dev tr; do
  for h in a b; do ( $PY -m mtsql --config $D/cfg/plain_sp${s}_$h.yaml > $D/gen_plain_sp${s}_$h.log 2>&1; echo "生成完成 $s $h $(date +%m-%d_%H:%M)" >> $L ) & done; wait
  ref=$([ $s = tr ] && echo e247t5_e147_plan2 || echo e313b_e139_plan2)
  $PY $D/merge.py $ref e334s${s}_plain e334s${s}_plain_a e334s${s}_plain_b >> $L 2>&1
done
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
