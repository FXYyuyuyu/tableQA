#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
exec 9>/data/fxy/.chan_eval.lock; flock 9
E=src/experiments/e226_follow_reflect
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112; mkdir -p $OUT $E/out
export PYTHONPATH=src:.
$PY src/experiments/e193_baserate/labels.py train e226_C 2>&1 | tail -1
cp src/experiments/reserve_pool/chan_eval.json src/experiments/reserve_pool/chan_eval.json.bak_e226
$PY src/experiments/reserve_pool/chan_eval.py src/runs/e226d_C > /dev/null 2>&1
$PY - <<'PYEOF' | tee $E/single.log
import json
ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json'))
K = sorted({tuple(k.split('|')[1:]) for k in ND if k.startswith('e216_e055fp_firstA|')})
def rep(name, ok, keys, a, b):
    fi = [k for k in keys if int(k[1]) == 0]; fo = [k for k in keys if int(k[1]) > 0]
    acc = lambda r, ks: 100 * sum(ok(r, k) for k in ks) / len(ks)
    w = lambda ks: sum(ok(b, k) and not ok(a, k) for k in ks); l = lambda ks: sum(ok(a, k) and not ok(b, k) for k in ks)
    print(f'{name:<20} 首轮 {acc(a,fi):.2f}→{acc(b,fi):.2f}({w(fi)}/{l(fi)})  追问 {acc(a,fo):.2f}→{acc(b,fo):.2f}({w(fo)}/{l(fo)})  全量 {acc(a,keys):.2f}→{acc(b,keys):.2f}')
okt = lambda r, k: ND.get(f'{r}|{k[0]}|{k[1]}', False)
rep('train e055fp C', okt, K, 'e216_e055fp_firstA', 'e226_C')
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
keys = [(str(t), str(r['turn_id'])) for t, r in enumerate(R)]
okd = lambda r, k: bool(CH[r]['ts'].get(k[0], False))
rep('dev e055fp C', okd, keys, 'e215d_e055fp_lessonfirst', 'e226d_C')
PYEOF
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
X="0=e226d_C,1=e139_plan2,2=e139_edit,3=e224d_e170_fix,4=e139_e005,5=e179d_opfirst_a7,6=e142_chainrw_bankv2,7=e224d_compedit_fix"
B=src/experiments/e224_follow_context/out/pred_e224sboth_X.sql
ROUTE_SRC=det TAG=e226 $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$X" --y "$Y" > $E/stack.log 2>&1
cp $OUT/pred_e226_X.sql $E/out/
echo "--- 对 e224sboth"
$PY src/experiments/e160_shape_values/compare_h1.py $B $E/out/pred_e226_X.sql e226 2>&1 | grep -v "Warning\|it/s\]"
$PY src/experiments/e182_e170_a7/im_boot.py $B $E/out/pred_e226_X.sql "e226 vs e224sboth" 2>&1 | grep -v -i warn
echo "=== 完成"
