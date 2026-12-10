#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e237_sync_consensus
until grep -q "^完成" $E/run.log; do sleep 60; done
$E/eval.sh > $E/eval.log 2>&1
