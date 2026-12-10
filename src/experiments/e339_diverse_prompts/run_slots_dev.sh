#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
export PYTHONPATH=src:. R2_PREC=1 NP=8 NO_PROXY=localhost,127.0.0.1
until grep -q 结束 src/experiments/e340_error_targeted/anatomy_train.log 2>/dev/null; do sleep 15; done
for ds in sparc cosql; do /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python src/experiments/e339_diverse_prompts/rep_placebo.py $ds train 2>&1 | grep '####\|换 P\|Error'; done > src/experiments/e339_diverse_prompts/rep_placebo_train.log
echo 结束 >> src/experiments/e339_diverse_prompts/rep_placebo_train.log
until grep -q "完成 dev decomp_th" src/experiments/e339_diverse_prompts/run_dev.log && grep -q "完成 dev schemag_th" src/experiments/e339_diverse_prompts/run_dev.log; do sleep 30; done
for ds in sparc cosql; do
  /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python src/experiments/e339_diverse_prompts/div_eval.py $ds dev decomp_th schemag_th 2>&1 | grep '####\|^  \|Error' | grep -v '关系\|执行签名\|内聚\|AST v\|票数='
  /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python src/experiments/e339_diverse_prompts/rep_placebo.py $ds dev 2>&1 | grep '换 P\|Error'
done > src/experiments/e339_diverse_prompts/eval_dev_slots.log
echo 评估结束 >> src/experiments/e339_diverse_prompts/eval_dev_slots.log
