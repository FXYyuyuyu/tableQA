#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e218_follow_bank
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
mkdir -p $OUT $D/out
r() { PYTHONPATH=src:. $PY -m mtsql --config $D/$1.yaml > $D/run_$1.log 2>&1; }
(r dev_e055fp) & (r dev_e170; r dev_compedit) & wait
cp src/experiments/reserve_pool/chan_eval.json src/experiments/reserve_pool/chan_eval.json.bak_e218
for x in e218d_e055fp_followbank e218d_e170_first e218d_compedit_first; do echo "=== 通道 $x"; PYTHONPATH=src:. $PY src/experiments/reserve_pool/chan_eval.py src/runs/$x 2>&1 | grep -v Warning | grep "全量\|首轮 \|追问轮"; done
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
B=src/experiments/e215_lesson_first/out/pred_e215_X.sql
run() {
  echo "=== $(date +%H:%M:%S) $1"
  ROUTE_SRC=det TAG=$1 PYTHONPATH=src:. $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$2" --y "$Y" 2>&1 | grep "池 X" | head -1
  cp $OUT/pred_$1_X.sql $D/out/
  echo "--- 对 e215"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $B $D/out/pred_$1_X.sql $1a 2>&1 | grep -v "Warning\|it/s\]"
  $PY src/experiments/e182_e170_a7/im_boot.py $B $D/out/pred_$1_X.sql "$1 vs e215" 2>&1 | grep -v -i warn
}
S0=e215d_e055fp_lessonfirst; S3=e170d_shapefirst_vhfollow; S7=e137_bi_compedit
mk() { echo "0=$1,1=e139_plan2,2=e139_edit,3=$2,4=e139_e005,5=e179d_opfirst_a7,6=e142_chainrw_bankv2,7=$3"; }
run e218a "$(mk e218d_e055fp_followbank $S3 $S7)"
run e218b "$(mk $S0 e218d_e170_first $S7)"
run e218c "$(mk $S0 $S3 e218d_compedit_first)"
run e218d "$(mk $S0 e218d_e170_first e218d_compedit_first)"
run e218e "$(mk e218d_e055fp_followbank e218d_e170_first e218d_compedit_first)"
echo "=== 全部完成"
