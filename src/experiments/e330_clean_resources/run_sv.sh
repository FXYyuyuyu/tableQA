#!/bin/bash
# e330:自验证示例池(剔除 train 单链答案与 gold 不一致 + gold 不可执行)。首轮 e055fp(无经验 / 全库经验)+ plan2 全量(追问示例)。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1
D=src/experiments/e330_clean_resources; L=$D/run_sv.log
echo "开始 $(date +%m-%d_%H:%M)" >> $L
for c in sparc_none_sv sparc_full_sv cosql_none_sv cosql_full_sv sparc_plan2_sv cosql_plan2_sv; do
  ( $PY -m mtsql --config $D/cfg/$c.yaml > $D/gen_$c.log 2>&1; echo "完成 $c $(date +%m-%d_%H:%M)" >> $L ) &
done
wait
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
