#!/bin/bash
# e334:plain(e327 配置)CoSQL dev 独立运行两半 → 合并 e334c_plain(供"见证链 + plain 双槽入池")。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1
D=src/experiments/e334_witness_chain; L=$D/run_plain_dev.log
echo "开始 $(date +%m-%d_%H:%M)" >> $L
for h in a b; do ( $PY -m mtsql --config $D/cfg/plain_dev_$h.yaml > $D/gen_plain_dev_$h.log 2>&1; echo "生成完成 $h $(date +%m-%d_%H:%M)" >> $L ) & done; wait
$PY $D/merge.py e316c_compedit e334c_plain e334c_plain_a e334c_plain_b >> $L 2>&1
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
