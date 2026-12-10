#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -u src/experiments/e274_headroom/headroom.py 2>&1 | grep --line-buffered -v -i warn > src/experiments/e274_headroom/headroom.log
echo "=== 全部完成 $(date +%H:%M)" >> src/experiments/e274_headroom/headroom.log
