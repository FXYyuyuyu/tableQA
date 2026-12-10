#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e219_own_retr_stack
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
mkdir -p $OUT $D/out
(PYTHONPATH=src:. $PY -m mtsql --config $D/dev_e170bge.yaml > $D/run_e170bge.log 2>&1) &
(PYTHONPATH=src:. $PY -m mtsql --config $D/dev_e055fix.yaml > $D/run_e055fix.log 2>&1) &
wait
cp src/experiments/reserve_pool/chan_eval.json src/experiments/reserve_pool/chan_eval.json.bak_e219
for x in e219d_e170_firstbge e219d_e055fp_lessonfix; do PYTHONPATH=src:. $PY src/experiments/reserve_pool/chan_eval.py src/runs/$x > /dev/null 2>&1; done
PYTHONPATH=src:. $PY - <<'PYEOF'
import json
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
first = [t for t, r in enumerate(R) if r['turn_id'] == 0]; follow = [t for t, r in enumerate(R) if r['turn_id'] > 0]
ok = lambda c, t: bool(CH[c]['ts'].get(str(t), False)); acc = lambda c, ts: 100 * sum(ok(c, t) for t in ts) / len(ts)
for a, b, nm in (('e170d_shapefirst_vhfollow', 'e218d_e170_first', 'e170 首轮经验(词面)'), ('e170d_shapefirst_vhfollow', 'e219d_e170_firstbge', 'e170 首轮经验(bge)'),
                 ('e139_e055fp', 'e215d_e055fp_lessonfirst', 'e055fp 首轮经验(e215)'), ('e139_e055fp', 'e219d_e055fp_lessonfix', 'e055fp 首轮经验 + 形状修正')):
    w = sum(ok(b, t) and not ok(a, t) for t in range(len(R))); l = sum(ok(a, t) and not ok(b, t) for t in range(len(R)))
    print(f'{nm:<24} 首轮 {acc(a,first):.2f}→{acc(b,first):.2f}  追问 {acc(a,follow):.2f}→{acc(b,follow):.2f}  全量 {acc(a,range(len(R))):.2f}→{acc(b,range(len(R))):.2f}  {w}/{l}')
PYEOF
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
B=src/experiments/e215_lesson_first/out/pred_e215_X.sql
run() {
  echo "=== $(date +%H:%M:%S) $1"
  ROUTE_SRC=det TAG=$1 PYTHONPATH=src:. $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$2" --y "$Y" 2>&1 | grep "池 X" | head -1
  cp $OUT/pred_$1_X.sql $D/out/
  echo "--- 对 e215"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $B $D/out/pred_$1_X.sql $1a 2>&1 | grep -v "Warning\|it/s\]"
  $PY src/experiments/e182_e170_a7/im_boot.py $B $D/out/pred_$1_X.sql "$1 vs e215" 2>&1 | grep -v -i warn
}
mk() { echo "0=$1,1=e139_plan2,2=e139_edit,3=$2,4=e139_e005,5=e179d_opfirst_a7,6=e142_chainrw_bankv2,7=e137_bi_compedit"; }
run e219a "$(mk e215d_e055fp_lessonfirst e219d_e170_firstbge)"
run e219b "$(mk e219d_e055fp_lessonfix e170d_shapefirst_vhfollow)"
run e219c "$(mk e219d_e055fp_lessonfix e219d_e170_firstbge)"
echo "=== 全部完成"
