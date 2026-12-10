#!/bin/bash
# e340 第 2 点:互证 → 判定 → 清洗 → 对比库 v2 → 首轮筛选(8018)
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e340_error_targeted; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:. NO_PROXY=localhost,127.0.0.1 R2_PREC=1 NP=8 PORT=8018
until grep -q 互证生成结束 $E/corrob_gen.log 2>/dev/null; do sleep 30; done
for ds in sparc cosql; do $PY $E/corrob_judge.py $ds 2>&1 | grep -v Warning; done > $E/corrob_judge.log 2>&1
$PY $E/build_clean.py > $E/build_clean.log 2>&1
$PY $E/build_contrast2.py > $E/build_contrast2.log 2>&1
$PY $E/gen_cfg2.py >> $E/build_contrast2.log 2>&1
for v in ft_lesson ft_demo ft_con2; do
  for t in s t; do
    sed "s#localhost:PORT#localhost:8018#" $E/cfg/${t}_$v.yaml > $E/cfg/_run_${t}_$v.yaml
    ( $PY -m mtsql --config $E/cfg/_run_${t}_$v.yaml > $E/gen_${t}_$v.log 2>&1 ) &
  done
  wait
done
$PY $E/eval_ft.py ft_lesson ft_demo ft_con2 2>&1 | grep '####\|^  ft\|Error\|Traceback' > $E/eval_ft.log
echo 首轮筛选结束 >> $E/eval_ft.log
