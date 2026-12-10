#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e184_sync_gate
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
mkdir -p $OUT $D/out
until grep -q "全部完成" $D/run_self_dev.log; do sleep 30; done
cp src/experiments/reserve_pool/chan_eval.json src/experiments/reserve_pool/chan_eval.json.bak_e186
P=(e139_e055fp e139_plan2 e139_edit e170d_shapefirst_vhfollow e139_e005 e139_e007 e142_chainrw_bankv2 e137_bi_compedit)
for r in "${P[@]}"; do
  echo "=== 通道评测 e184d_self_$r"
  PYTHONPATH=src:. $PY src/experiments/reserve_pool/chan_eval.py src/runs/e184d_self_$r 2>&1 | grep -v Warning | grep "全量\|首轮 \|追问轮"
done
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
X="0=e184d_self_e139_e055fp,1=e184d_self_e139_plan2,2=e184d_self_e139_edit,3=e184d_self_e170d_shapefirst_vhfollow,4=e184d_self_e139_e005,5=e184d_self_e139_e007,6=e184d_self_e142_chainrw_bankv2,7=e184d_self_e137_bi_compedit"
echo "=== $(date +%H:%M:%S) 完整部署栈:去耦合门控池 vs e170"
ROUTE_SRC=det TAG=e186self PYTHONPATH=src:. $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$X" --y "$Y" 2>&1 | grep "池 X" | head -1
cp $OUT/pred_e186self_X.sql $OUT/pred_e186self_Y.sql $D/out/
PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $OUT/pred_e186self_Y.sql $OUT/pred_e186self_X.sql e186self 2>&1 | grep -v "Warning\|it/s\]"
$PY src/experiments/e182_e170_a7/im_boot.py $OUT/pred_e186self_Y.sql $OUT/pred_e186self_X.sql "去耦合门控池 vs e170" 2>&1 | grep -v -i warn
echo "=== 全部完成 $(date +%H:%M:%S)"
