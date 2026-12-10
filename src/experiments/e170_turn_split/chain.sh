#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e170_turn_split
until grep -q "全部完成" $D/queue.log; do sleep 30; done
$D/queue_b.sh > $D/queue_b.log 2>&1
