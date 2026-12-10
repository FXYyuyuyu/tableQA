#!/bin/bash
# e170:e057 槽"首轮加形状 + 追问加取值"(用户方案 1),train 镜像 + dev;dev 通道评测后在完整栈替换槽 3,叠加 H1b 比较
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e170_turn_split
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
for c in train dev; do
  echo "=== $(date +%H:%M:%S) 生成 $c"
  PYTHONPATH=src:. $PY -m mtsql --config $D/e170_$c.yaml 2>&1 | grep -E "metrics|Error|Traceback" | head -2
done
echo "=== $(date +%H:%M:%S) 通道评测 e170d"
PYTHONPATH=src:. $PY src/experiments/reserve_pool/chan_eval.py src/runs/e170d_shapefirst_vhfollow 2>&1 | grep -v Warning | tail -6
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e138a_full_hist,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
X="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
echo "=== $(date +%H:%M:%S) 完整部署栈"
ROUTE_SRC=det TAG=e170 PYTHONPATH=src:. $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$X" --y "$Y" 2>&1 | grep -v "Warning\|it/s\]" | sed -n '/=== 官方六指标/,/=== 首轮/p'
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $OUT/pred_e170_Y.sql $OUT/pred_e170_X.sql e170 2>&1 | grep -v "Warning\|it/s\]"
echo "=== 全部完成 $(date +%H:%M:%S)"
