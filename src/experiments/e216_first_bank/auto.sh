#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e216_first_bank
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
mkdir -p $OUT $D/out
until grep -q "全部完成" $D/run_train_A.log && grep -q "全部完成" $D/run_train_B.log; do sleep 60; done
PYTHONPATH=src:. $PY src/experiments/e193_baserate/labels.py train e216_e055fp_firstA,e216_e055fp_firstB > /dev/null 2>&1
PYTHONPATH=src:. $PY - <<'PYEOF' | tee $D/train_compare.log
import json, numpy as np
ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json'))
ks = sorted({tuple(k.split('|')[1:]) for k in ND if k.startswith('e216_e055fp_firstA|')})
for r, nm in (('e055首轮池', '原 e055fp'), ('e209_e055fp_lesson', '全轮注入 v1 镜像库'), ('e216_e055fp_firstA', 'A 混合库只首轮'), ('e216_e055fp_firstB', 'B 首轮专用库')):
    f = [ND[f'{r}|{a}|{b}'] for a, b in ks if b == '0']; u = [ND[f'{r}|{a}|{b}'] for a, b in ks if b != '0']
    print(f'{nm:<20} 首轮 {100*np.mean(f):.2f}  追问 {100*np.mean(u):.2f}  全量 {100*np.mean(f + u):.2f}')
fa = np.mean([ND[f'e216_e055fp_firstA|{a}|{b}'] for a, b in ks if b == '0']); fb = np.mean([ND[f'e216_e055fp_firstB|{a}|{b}'] for a, b in ks if b == '0'])
aa = np.mean([ND[f'e216_e055fp_firstA|{a}|{b}'] for a, b in ks]); ab = np.mean([ND[f'e216_e055fp_firstB|{a}|{b}'] for a, b in ks])
print('DECISION', 'B' if (fb >= fa and ab >= aa) else 'A')
PYEOF
if grep -q "DECISION B" $D/train_compare.log; then
  PYTHONPATH=src:. $PY -m mtsql --config $D/dev_B.yaml > $D/run_dev_B.log 2>&1
  cp src/experiments/reserve_pool/chan_eval.json src/experiments/reserve_pool/chan_eval.json.bak_e216
  PYTHONPATH=src:. $PY src/experiments/reserve_pool/chan_eval.py src/runs/e216d_e055fp_firstbank 2>&1 | grep -v Warning | grep "全量\|首轮 \|追问轮"
  Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
  X="0=e216d_e055fp_firstbank,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e179d_opfirst_a7,6=e142_chainrw_bankv2,7=e137_bi_compedit"
  ROUTE_SRC=det TAG=e216 PYTHONPATH=src:. $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$X" --y "$Y" 2>&1 | grep "池 X" | head -1
  cp $OUT/pred_e216_X.sql $D/out/
  echo "--- 对 e215"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py src/experiments/e215_lesson_first/out/pred_e215_X.sql $D/out/pred_e216_X.sql e216a 2>&1 | grep -v "Warning\|it/s\]"
  $PY src/experiments/e182_e170_a7/im_boot.py src/experiments/e215_lesson_first/out/pred_e215_X.sql $D/out/pred_e216_X.sql "e216 vs e215" 2>&1 | grep -v -i warn
else
  echo "train 上 B 不优于 A,不跑 dev"
fi
echo "=== 全部完成"
