#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e141_rewrite_demos
echo "=== $(date +%H:%M:%S) 构建改写示例库(train 全量,已修正执行调用)"
NO_PROXY=127.0.0.1 PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -u $D/build_bank.py 2>&1 | tail -2
echo "=== $(date +%H:%M:%S) dev 生成(链式 B + 改写示例,k=4)"
PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $D/e141_chainrw_rwdemos.yaml 2>&1 | grep metrics | head -1
echo "=== 全部完成 $(date +%H:%M:%S)"
