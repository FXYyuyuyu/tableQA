#!/bin/bash
# e167:答案形状接到 plan2 / edit / chainrw 三条非结构化路线(train 镜像)
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e167_band_anatomy
for c in edit plan2 chainrw; do
  echo "=== $(date +%H:%M:%S) 开始 e167_shape_${c}"
  PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $D/e167_shape_${c}.yaml 2>&1 | grep -E "metrics|Error|Traceback" | head -3
  echo "=== $(date +%H:%M:%S) 结束 e167_shape_${c}($(wc -l < src/runs/e167_shape_${c}/traces.jsonl 2>/dev/null) 行)"
done
echo "=== 全部完成 $(date +%H:%M:%S)"
