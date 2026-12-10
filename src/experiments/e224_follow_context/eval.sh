#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e224_follow_context
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112; mkdir -p $OUT $E/out
export PYTHONPATH=src:.
$PY src/experiments/e193_baserate/labels.py train e224_P,e224_B1,e224_H 2>&1 | tail -1
cp src/experiments/reserve_pool/chan_eval.json src/experiments/reserve_pool/chan_eval.json.bak_e224
for x in e224d_P e224d_B1 e224d_H e224d_e170_fix e224d_compedit_fix; do $PY src/experiments/reserve_pool/chan_eval.py src/runs/$x > /dev/null 2>&1; done
$PY - <<'PYEOF' | tee $E/single.log
import json
ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json'))
K = sorted({tuple(k.split('|')[1:]) for k in ND if k.startswith('e216_e055fp_firstA|')})
def rep(name, ok, keys, a, b):
    fi = [k for k in keys if int(k[1]) == 0]; fo = [k for k in keys if int(k[1]) > 0]
    acc = lambda r, ks: 100 * sum(ok(r, k) for k in ks) / len(ks)
    w = lambda ks: sum(ok(b, k) and not ok(a, k) for k in ks); l = lambda ks: sum(ok(a, k) and not ok(b, k) for k in ks)
    print(f'{name:<26} 首轮 {acc(a,fi):.2f}→{acc(b,fi):.2f}({w(fi)}/{l(fi)})  追问 {acc(a,fo):.2f}→{acc(b,fo):.2f}({w(fo)}/{l(fo)})  全量 {acc(a,keys):.2f}→{acc(b,keys):.2f}')
okt = lambda r, k: ND.get(f'{r}|{k[0]}|{k[1]}', False)
print('## train(对首轮-only e216A)')
for v in ('P', 'B1', 'H'): rep(f'e055fp {v}', okt, K, 'e216_e055fp_firstA', f'e224_{v}')
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
keys = [(str(t), str(r['turn_id'])) for t, r in enumerate(R)]
okd = lambda r, k: bool(CH[r]['ts'].get(k[0], False))
print('## dev')
for v in ('P', 'B1', 'H'): rep(f'e055fp {v}(对 e215d)', okd, keys, 'e215d_e055fp_lessonfirst', f'e224d_{v}')
rep('e170 + 形状修正', okd, keys, 'e170d_shapefirst_vhfollow', 'e224d_e170_fix')
rep('编辑词表 + 形状修正', okd, keys, 'e137_bi_compedit', 'e224d_compedit_fix')
PYEOF
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
B=src/experiments/e215_lesson_first/out/pred_e215_X.sql
run() {
  echo "=== $(date +%H:%M:%S) $1"
  ROUTE_SRC=det TAG=$1 $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$2" --y "$Y" > $E/stack_$1.log 2>&1
  cp $OUT/pred_$1_X.sql $E/out/
  $PY src/experiments/e160_shape_values/compare_h1.py $B $E/out/pred_$1_X.sql $1 2>&1 | grep -v "Warning\|it/s\]"
  $PY src/experiments/e182_e170_a7/im_boot.py $B $E/out/pred_$1_X.sql "$1 vs e215" 2>&1 | grep -v -i warn
}
S0=e215d_e055fp_lessonfirst; S3=e170d_shapefirst_vhfollow; S7=e137_bi_compedit
P() { echo "0=$1,1=e139_plan2,2=e139_edit,3=$2,4=e139_e005,5=e179d_opfirst_a7,6=e142_chainrw_bankv2,7=$3"; }
run e224s170 "$(P $S0 e224d_e170_fix $S7)"
run e224scomp "$(P $S0 $S3 e224d_compedit_fix)"
run e224sboth "$(P $S0 e224d_e170_fix e224d_compedit_fix)"
run e224sall "$(P e219d_e055fp_lessonfix e224d_e170_fix e224d_compedit_fix)"
for v in P B1 H; do run e224$v "$(P e224d_$v $S3 $S7)"; done
echo "=== 完成"
