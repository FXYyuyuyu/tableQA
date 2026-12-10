#!/bin/bash
# e334:当前代码(历史 SQL 无行末分号)重跑 plan2 于 SParC train 镜像 → e334str_plan2cur;与 e147_plan2(旧代码，历史带分号)在同一 train 池静态换槽 1 对比，
# 判别 SParC dev 重建 −1.20(只换 plan2)是历史格式效应还是分叉波动。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1
D=src/experiments/e334_witness_chain; L=$D/run_plan2cur.log
echo "开始 $(date +%m-%d_%H:%M)" >> $L
for h in a b; do ( $PY -m mtsql --config $D/cfg/plan2cur_sptr_$h.yaml > $D/gen_plan2cur_$h.log 2>&1; echo "生成完成 $h $(date +%m-%d_%H:%M)" >> $L ) & done; wait
$PY $D/merge.py e247t5_e147_plan2 e334str_plan2cur e334str_plan2cur_a e334str_plan2cur_b >> $L 2>&1
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
