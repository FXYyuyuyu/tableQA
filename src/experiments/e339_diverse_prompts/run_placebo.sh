#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
export PYTHONPATH=src:. R2_PREC=1 NP=8 NO_PROXY=localhost,127.0.0.1
until grep -q 评估结束 src/experiments/e339_diverse_prompts/eval_combo.log 2>/dev/null; do sleep 10; done
for ds in sparc cosql; do /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python src/experiments/e339_diverse_prompts/dup_placebo.py $ds train 2>&1 | grep '####\|复制\|Error'; done > src/experiments/e339_diverse_prompts/placebo_train.log
echo 对照结束 >> src/experiments/e339_diverse_prompts/placebo_train.log
