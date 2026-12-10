#!/bin/bash
# e330:槽 0(e055fp_lesson,检索转移示例 + 首轮池 + 经验)全量，示例池剔除自验证不一致条目;参照 = e216_e055fp_firstA / e326t_e055fp_lesson(确定性，首轮 0 差异)。SParC → 8018,CoSQL → 8017
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1
D=src/experiments/e330_clean_resources; L=$D/run_lesson_sv.log
echo "开始 $(date +%m-%d_%H:%M)" >> $L
for ds in sparc cosql; do
  ( $PY -m mtsql --config $D/cfg/${ds}_lesson_sv.yaml > $D/gen_${ds}_lesson_sv.log 2>&1; echo "完成 ${ds}_lesson_sv $(wc -l < src/runs/e330${ds:0:1}_lesson_sv/traces.jsonl) $(date +%m-%d_%H:%M)" >> $L ) &
done
wait
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
