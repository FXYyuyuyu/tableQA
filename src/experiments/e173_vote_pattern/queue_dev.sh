#!/bin/bash
# e173 dev 一次性检验(预注册 PREREG.md):补 4 个变体通道 → 通道评测 → 完整栈 6 槽替换 → 叠加 H1b 比较
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e173_vote_pattern
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
for c in e173d_edit_shape e173d_e007_shape e173d_plan2_shape e173d_e057_vh; do
  echo "=== $(date +%H:%M:%S) 生成 $c"
  PYTHONPATH=src:. $PY -m mtsql --config $D/$c.yaml 2>&1 | grep -E "Error|Traceback" | head -2
  echo "=== $(date +%H:%M:%S) 通道评测 $c"
  PYTHONPATH=src:. $PY src/experiments/reserve_pool/chan_eval.py src/runs/$c 2>&1 | grep -v Warning | grep "全量\|首轮 \|追问轮"
done
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e138a_full_hist,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
X="0=e160d_shape_e055fp,1=e173d_plan2_shape,2=e173d_edit_shape,3=e173d_e057_vh,4=e160d_shape_e005,5=e173d_e007_shape,6=e142_chainrw_bankv2,7=e137_bi_compedit"
echo "=== $(date +%H:%M:%S) 完整部署栈"
ROUTE_SRC=det TAG=e173 PYTHONPATH=src:. $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$X" --y "$Y" 2>&1 | grep -v "Warning\|it/s\]" | sed -n '/=== 官方六指标/,/=== 首轮/p'
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
mkdir -p $D/out; cp $OUT/pred_e173_X.sql $OUT/pred_e173_Y.sql $D/out/ 2>/dev/null
PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $OUT/pred_e173_Y.sql $OUT/pred_e173_X.sql e173 2>&1 | grep -v "Warning\|it/s\]"
echo "=== 全部完成 $(date +%H:%M:%S)"
