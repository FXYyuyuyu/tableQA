#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e212_full_bank
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
mkdir -p $OUT $D/out
until curl -s -m 3 localhost:8018/v1/models | grep -q Qwen3; do sleep 15; done
echo "=== $(date +%H:%M:%S) 两服务就绪,跑全 train e055fp"
for p in a b; do (PYTHONPATH=src:. $PY -m mtsql --config $D/e055fp_$p.yaml > $D/run_$p.log 2>&1) & done; wait
echo "=== $(date +%H:%M:%S) 反思"
PYTHONPATH=src:. $PY $D/build_bank_full.py > $D/build_bank_full.log 2>&1
grep -v -i "warn\|unsupported" $D/build_bank_full.log | head -2; wc -l $D/bank_full.jsonl
echo "=== $(date +%H:%M:%S) dev 经验链"
PYTHONPATH=src:. $PY -m mtsql --config $D/e212d_e055fp_lesson.yaml > $D/run_dev.log 2>&1
cp src/experiments/reserve_pool/chan_eval.json src/experiments/reserve_pool/chan_eval.json.bak_e212
PYTHONPATH=src:. $PY src/experiments/reserve_pool/chan_eval.py src/runs/e212d_e055fp_lesson 2>&1 | grep -v Warning | grep "全量\|首轮 \|追问轮"
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
X="0=e212d_e055fp_lesson,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e179d_opfirst_a7,6=e142_chainrw_bankv2,7=e137_bi_compedit"
BT1=src/experiments/e197_style_chains/out/pred_e197t1_X.sql; B170=src/experiments/e197_style_chains/out/pred_e197t1_Y.sql
echo "=== $(date +%H:%M:%S) 完整栈:T1 槽 0 = e055fp + 完整经验库"
ROUTE_SRC=det TAG=e212 PYTHONPATH=src:. $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$X" --y "$Y" 2>&1 | grep "池 X" | head -1
cp $OUT/pred_e212_X.sql $D/out/
echo "--- 对 T1"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $BT1 $D/out/pred_e212_X.sql e212a 2>&1 | grep -v "Warning\|it/s\]"
$PY src/experiments/e182_e170_a7/im_boot.py $BT1 $D/out/pred_e212_X.sql "e212 vs T1" 2>&1 | grep -v -i warn
echo "--- 对 e170"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $B170 $D/out/pred_e212_X.sql e212b 2>&1 | grep -v "Warning\|it/s\]" | tail -4
echo "=== 全部完成 $(date +%H:%M:%S)"
