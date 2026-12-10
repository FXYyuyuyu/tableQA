#!/bin/bash
# dev_A5 的通道评测写 chan_eval.json;等它结束再跑 dev_A5i,避免两个进程同时改写 chan_eval.json
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e178_followup_checks
PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $D/e178_dev_A5i.yaml 2>&1 | grep -aE "Error|Traceback" | head -2
until grep -q "全部完成" $D/queue_dev_A5.log; do sleep 30; done
$D/queue.sh dev_A5i
