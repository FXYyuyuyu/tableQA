#!/bin/bash
# e316 P3(setsid nohup 启动):共享设计空间(冻结配置)—— 何时共享(τ 曲线)× 共享什么(只换 SQL 行 / 整块回复 / 只留 SQL)。
# 等 P1(SC@8)与 P2(CoSQL)的 GPU 段结束后开跑;train 的 τ = 0/4/5/6/7/8 已有(e247t*,池即冻结 train 池),只补 τ=3 与两种共享内容。
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e316_paper_runs; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
until grep -q "P4 完成" $E/run.log; do sleep 300; done   # 10-25 调整:排在 P4(跨基座,含恢复 8B)之后
echo "P3 开始 $(date +%m-%d_%H:%M)" >> $E/run.log
S=src/experiments/e237_sync_consensus/sync_consensus.py
d() { $PY $S dev --mode replace --pool_replace 7=e312d_p7 --tag $1 "${@:2}" > $E/p3_$1.log 2>&1; echo "完成 P3 $1 $(date +%m-%d_%H:%M)" >> $E/run.log; }
t() { $PY $S train --mode replace --tag $1 "${@:2}" > $E/p3_$1.log 2>&1; echo "完成 P3 $1 $(date +%m-%d_%H:%M)" >> $E/run.log; }
( d e316d0 --min_votes 0; d e316d4 --min_votes 4; d e316d7 --min_votes 7; d e316db --min_votes 5 --style block; t e316t3 --min_votes 3 ) &
( d e316d3 --min_votes 3; d e316d6 --min_votes 6; d e316ds --min_votes 5 --style sqlonly; t e316tb --min_votes 5 --style block; t e316ts --min_votes 5 --style sqlonly ) &
wait
$PY $E/p3_eval.py > $E/p3_eval.log 2>&1
bash $E/p3_dev_deploy.sh > $E/p3_dev_deploy.log 2>&1
echo "P3 完成 $(date +%m-%d_%H:%M)" >> $E/run.log
