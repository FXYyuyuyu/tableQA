#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e227_shapefix_all
until grep -q "全部完成" $E/run.log; do sleep 60; done
until ! pgrep -f "e226_follow_reflect/eval.sh" > /dev/null; do sleep 60; done
$E/eval.sh > $E/eval.log 2>&1
