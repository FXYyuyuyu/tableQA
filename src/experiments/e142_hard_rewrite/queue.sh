#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e142_hard_rewrite
echo "=== $(date +%H:%M:%S) [1/3] NL 仅问句候选(确定性)"
PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $D/e142_nl_det.yaml 2>&1 | grep metrics | head -1
echo "=== $(date +%H:%M:%S) [2/3] 难例反推改写库"
NO_PROXY=127.0.0.1 PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -u $D/build_bank_v2.py 2>&1 | tail -3
echo "=== $(date +%H:%M:%S) [3/3] 链式改写 + v2 库(含难例)"
PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $D/e142_chainrw_bankv2.yaml 2>&1 | grep metrics | head -1
echo "=== 全部完成 $(date +%H:%M:%S)"
