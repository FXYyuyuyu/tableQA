#!/bin/bash
# e330:经验库按错型拆分(无 / 全库 / 只习惯类 / 只语义类),两 train 镜像只跑首轮(SParC → 8018,CoSQL → 8017)。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1
D=src/experiments/e330_clean_resources; L=$D/run_bank.log
echo "开始 $(date +%m-%d_%H:%M)" >> $L
for ds in sparc cosql; do for v in none full conv sem; do
  ( $PY -m mtsql --config $D/cfg/${ds}_$v.yaml > $D/gen_${ds}_$v.log 2>&1; echo "完成 ${ds}_$v $(wc -l < src/runs/e330${ds:0:1}_$v/traces.jsonl) $(date +%m-%d_%H:%M)" >> $L ) &
done; done
wait
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
