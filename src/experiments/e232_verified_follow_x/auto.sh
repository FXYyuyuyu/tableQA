#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e232_verified_follow_x
until grep -q "全部完成" $E/pipeline.log && grep -q "完成 dev_R1" $E/run_r1.out; do sleep 60; done
$E/eval.sh > $E/eval.log 2>&1
