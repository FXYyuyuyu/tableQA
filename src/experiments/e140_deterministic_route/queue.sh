#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e140_deterministic_route
S=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad
echo "=== $(date +%H:%M:%S) [1/4] 否定路由通道(用新池提交历史 + 确定性引擎)"
NO_PROXY=127.0.0.1 PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python $D/gen_routed_det.py \
  --out src/runs/e140_route_det --commit $S/e112/pred_e139p1_Y.sql 2>&1 | tail -3
echo "=== $(date +%H:%M:%S) [2/4] 裸基线(仅 Qwen3-8B,think)"
PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $D/e140_bare.yaml 2>&1 | grep metrics | head -1
echo "=== $(date +%H:%M:%S) [3/4] e055 原版(不加首轮池)"
PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $D/e140_e055_plain.yaml 2>&1 | grep metrics | head -1
echo "=== $(date +%H:%M:%S) [4/4] e057 原版(不加首轮池)"
PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $D/e140_e057_plain.yaml 2>&1 | grep metrics | head -1
echo "=== 全部完成 $(date +%H:%M:%S)"
