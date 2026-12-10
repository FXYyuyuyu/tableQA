#!/bin/bash
# e160:train 镜像集上依次跑三个变体(答案形状 / 问句取值 / 两者),确定性 8B 服务 8017
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e160_shape_values
for v in shape vh both; do
  echo "=== $(date +%H:%M:%S) 开始 e160_${v}"
  PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $D/e160_${v}.yaml 2>&1 | grep -E "metrics|Error|Traceback" | head -3
  echo "=== $(date +%H:%M:%S) 结束 e160_${v}($(wc -l < src/runs/e160_${v}/traces.jsonl 2>/dev/null) 行)"
done
echo "=== 全部完成 $(date +%H:%M:%S)"
