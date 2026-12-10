#!/bin/bash
# e160-D dev 一次性检验:槽 0(e055)/ 槽 3(e057)/ 槽 4(e005)换成形状版(train 上预选的组合)
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e160_shape_values
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
for c in e005 e055fp; do
  echo "=== $(date +%H:%M:%S) 生成 e160d_shape_${c}"
  PYTHONPATH=src:. $PY -m mtsql --config $D/e160d_shape_${c}.yaml 2>&1 | grep -E "metrics|Error|Traceback" | head -2
  echo "=== $(date +%H:%M:%S) 通道评测 e160d_shape_${c}"
  PYTHONPATH=src:. $PY src/experiments/reserve_pool/chan_eval.py src/runs/e160d_shape_${c} 2>&1 | grep -v Warning | grep "全量\|首轮 \|追问轮"
done
echo "=== $(date +%H:%M:%S) 完整部署栈:X=槽0/3/4 形状版,Y=现役"
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e138a_full_hist,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
X="0=e160d_shape_e055fp,1=e139_plan2,2=e139_edit,3=e160d_shape,4=e160d_shape_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
ROUTE_SRC=det TAG=e160b PYTHONPATH=src:. $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$X" --y "$Y" 2>&1 | grep -v "Warning\|it/s\]" | sed -n '/池 X/p;/=== 官方六指标/,/=== 首轮/p'
echo "=== $(date +%H:%M:%S) 两边叠加 H1b 后比较"
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
PYTHONPATH=src:. $PY $D/compare_h1.py $OUT/pred_e160b_Y.sql $OUT/pred_e160b_X.sql e160b 2>&1 | grep -v "Warning\|it/s\]"
echo "=== 全部完成 $(date +%H:%M:%S)"
