#!/bin/bash
# e339:等 dev 生成完,评估过门候选与复制对照(串行,限内存)
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8 NO_PROXY=localhost,127.0.0.1
D=src/experiments/e339_diverse_prompts
until grep -q "完成 dev plan1mv" $D/run_dev.log && grep -q "完成 dev zh_th" $D/run_dev.log; do sleep 30; done
for ds in sparc cosql; do
  COMBOS='plan1mv,zh_th' $PY $D/div_eval.py $ds dev plan1mv zh_th 2>&1 | grep '####\|^  \|Error' | grep -v '关系\|执行签名\|内聚\|AST v\|票数='
  $PY $D/dup_placebo.py $ds dev 2>&1 | grep '复制\|Error'
done > $D/eval_dev_th.log
echo 评估结束 >> $D/eval_dev_th.log
