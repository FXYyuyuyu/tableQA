#!/bin/bash
# e160-B:把答案形状加到另外 4 条结构化链上(train 镜像)
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e160_shape_values
for c in e055fp e007 e005 compedit; do
  echo "=== $(date +%H:%M:%S) 开始 e160_shape_${c}"
  PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $D/e160_shape_${c}.yaml 2>&1 | grep -E "Error|Traceback" | head -3
  echo "=== $(date +%H:%M:%S) 结束 e160_shape_${c}($(wc -l < src/runs/e160_shape_${c}/traces.jsonl 2>/dev/null) 行)"
done
echo "=== 全部完成 $(date +%H:%M:%S)"
