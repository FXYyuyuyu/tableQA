#!/bin/bash
# e316 P4 补跑 1.7B(10-26 21:30 那次因 paradigms.py 语法错误,用到 paradigms 的链全部失败而跳过):等 e318 完成后再跑 p4_run.sh(已完成的 4B / 14B 自动跳过,结束时恢复 8B 并核对引擎)
cd /data/fxy/workspace/text2sql-multiturn-GPT
until grep -qE "e318 完成|停止" src/experiments/e318_plan1_nogate/run.log && ! pgrep -f "e318_plan1_nogate/run.sh" > /dev/null; do sleep 300; done
bash src/experiments/e316_paper_runs/p4_run.sh
