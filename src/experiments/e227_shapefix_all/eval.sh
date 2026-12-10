#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
exec 9>/data/fxy/.chan_eval.lock; flock 9
E=src/experiments/e227_shapefix_all
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112; mkdir -p $OUT $E/out
export PYTHONPATH=src:.
cp src/experiments/reserve_pool/chan_eval.json src/experiments/reserve_pool/chan_eval.json.bak_e227
for x in e227d_plan2_fix e227d_e005_fix e227d_chainrw_bankv2_fix e227d_edit_fix; do $PY src/experiments/reserve_pool/chan_eval.py src/runs/$x > /dev/null 2>&1; done
$PY - <<'PYEOF' | tee $E/single.log
import json
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
fi = [t for t, r in enumerate(R) if r['turn_id'] == 0]; fo = [t for t, r in enumerate(R) if r['turn_id'] > 0]
ok = lambda c, t: bool(CH[c]['ts'].get(str(t), False)); acc = lambda c, ts: 100 * sum(ok(c, t) for t in ts) / len(ts)
for a, b in (('e139_plan2', 'e227d_plan2_fix'), ('e139_e005', 'e227d_e005_fix'), ('e142_chainrw_bankv2', 'e227d_chainrw_bankv2_fix'), ('e139_edit', 'e227d_edit_fix')):
    w = lambda ts: sum(ok(b, t) and not ok(a, t) for t in ts); l = lambda ts: sum(ok(a, t) and not ok(b, t) for t in ts)
    print(f'{a:<22} 首轮 {acc(a,fi):.2f}→{acc(b,fi):.2f}({w(fi)}/{l(fi)})  追问 {acc(a,fo):.2f}→{acc(b,fo):.2f}({w(fo)}/{l(fo)})  全量 {acc(a,range(len(R))):.2f}→{acc(b,range(len(R))):.2f}')
PYEOF
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
B=src/experiments/e224_follow_context/out/pred_e224sboth_X.sql
P() { echo "0=e215d_e055fp_lessonfirst,1=$1,2=$2,3=e224d_e170_fix,4=$3,5=e179d_opfirst_a7,6=$4,7=e224d_compedit_fix"; }
run() {
  echo "=== $(date +%H:%M:%S) $1"
  ROUTE_SRC=det TAG=$1 $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$2" --y "$Y" > $E/stack_$1.log 2>&1
  cp $OUT/pred_$1_X.sql $E/out/
  $PY src/experiments/e160_shape_values/compare_h1.py $B $E/out/pred_$1_X.sql $1 2>&1 | grep -v "Warning\|it/s\]"
  $PY src/experiments/e182_e170_a7/im_boot.py $B $E/out/pred_$1_X.sql "$1 vs e224sboth" 2>&1 | grep -v -i warn
}
p0=e139_plan2; d0=e139_edit; f0=e139_e005; c0=e142_chainrw_bankv2
p1=e227d_plan2_fix; d1=e227d_edit_fix; f1=e227d_e005_fix; c1=e227d_chainrw_bankv2_fix
run e227plan2 "$(P $p1 $d0 $f0 $c0)"
run e227edit "$(P $p0 $d1 $f0 $c0)"
run e227e005 "$(P $p0 $d0 $f1 $c0)"
run e227chainrw "$(P $p0 $d0 $f0 $c1)"
run e227all "$(P $p1 $d1 $f1 $c1)"
echo "=== 完成"
