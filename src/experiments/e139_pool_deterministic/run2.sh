#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e139_pool_deterministic
until grep -q "全部完成" $D/batch.log 2>/dev/null; do sleep 60; done
echo "=== $(date +%H:%M:%S) 开始 e139_e055fp(槽0)"
PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $D/e139_e055fp.yaml 2>&1 | grep "metrics" | head -1
echo "=== $(date +%H:%M:%S) 完成 e139_e055fp"
echo "=== 池已齐 $(date +%H:%M:%S)"
