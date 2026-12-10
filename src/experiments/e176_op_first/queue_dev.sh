#!/bin/bash
# e176 dev:A(e176d_opfirst)/ B(e175d_opsfirst)生成 → 通道评测 → 完整栈按规则替换 → 叠加 H1b 比较
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e176_op_first
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
for c in A B; do
  echo "=== $(date +%H:%M:%S) 生成 dev $c"
  PYTHONPATH=src:. $PY -m mtsql --config $D/e176_dev_$c.yaml 2>&1 | grep -aE "Error|Traceback" | head -2
done
for r in e176d_opfirst e175d_opsfirst; do
  echo "=== $(date +%H:%M:%S) 通道评测 $r"
  PYTHONPATH=src:. $PY src/experiments/reserve_pool/chan_eval.py src/runs/$r 2>&1 | grep -v Warning | grep "全量\|首轮 \|追问轮"
done
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e138a_full_hist,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
XA="0=e176d_opfirst,1=e139_plan2,2=e139_edit,3=e138a_full_hist,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
XB="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e138a_full_hist,4=e139_e005,5=e139_e007,6=e175d_opsfirst,7=e137_bi_compedit"
mkdir -p $D/out
for t in A B; do
  X=XA; [ $t = B ] && X=XB
  echo "=== $(date +%H:%M:%S) 完整部署栈 $t"
  ROUTE_SRC=det TAG=e176$t PYTHONPATH=src:. $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "${!X}" --y "$Y" 2>&1 | grep -v "Warning\|it/s\]" | sed -n '/=== 官方六指标/,/=== 首轮/p' | grep -v "F′\|环境项\|总效应\|五个检索"
  cp $OUT/pred_e176${t}_X.sql $OUT/pred_e176${t}_Y.sql $D/out/ 2>/dev/null
  PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $OUT/pred_e176${t}_Y.sql $OUT/pred_e176${t}_X.sql e176$t 2>&1 | grep -v "Warning\|it/s\]"
done
echo "=== 全部完成 $(date +%H:%M:%S)"
