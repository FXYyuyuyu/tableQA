#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
exec 9>/data/fxy/.chan_eval.lock; flock 9
E=src/experiments/e229_first_reflect
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112; mkdir -p $OUT $E/out
export PYTHONPATH=src:.
$PY src/experiments/e193_baserate/labels.py train e229_A,e229_B,e229_C 2>&1 | tail -1
cp src/experiments/reserve_pool/chan_eval.json src/experiments/reserve_pool/chan_eval.json.bak_e229
for x in e229d_A e229d_B e229d_C; do $PY src/experiments/reserve_pool/chan_eval.py src/runs/$x > /dev/null 2>&1; done
$PY - <<'PYEOF' | tee $E/single.log
import json
from collections import defaultdict
ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json'))
K = sorted({tuple(k.split('|')[1:]) for k in ND if k.startswith('e216_e055fp_firstA|')})
def rep(name, ok, keys, a, b):
    fi = [k for k in keys if int(k[1]) == 0]; fo = [k for k in keys if int(k[1]) > 0]
    acc = lambda r, ks: 100 * sum(ok(r, k) for k in ks) / len(ks)
    w = lambda ks: sum(ok(b, k) and not ok(a, k) for k in ks); l = lambda ks: sum(ok(a, k) and not ok(b, k) for k in ks)
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    im = lambda r: 100 * sum(all(ok(r, k) for k in ks) for ks in D.values()) / len(D)
    print(f'{name:<22} 首轮 {acc(a,fi):.2f}→{acc(b,fi):.2f}({w(fi)}/{l(fi)})  追问 {acc(a,fo):.2f}→{acc(b,fo):.2f}({w(fo)}/{l(fo)})  全量 {acc(a,keys):.2f}→{acc(b,keys):.2f}  单链IM {im(a):.2f}→{im(b):.2f}')
okt = lambda r, k: ND.get(f'{r}|{k[0]}|{k[1]}', False)
print('## train(对 e216A = 原混合库首轮经验)')
for v in 'ABC': rep(f'e055fp {v}', okt, K, 'e216_e055fp_firstA', f'e229_{v}')
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
keys = [(str(r['dialog_id']), str(r['turn_id']), str(t)) for t, r in enumerate(R)]
okd = lambda r, k: bool(CH[r]['ts'].get(k[2], False))
keys2 = [(k[0], k[1], k[2]) for k in keys]
def rep2(name, a, b):
    fi = [k for k in keys2 if k[1] == '0']; fo = [k for k in keys2 if k[1] != '0']
    acc = lambda r, ks: 100 * sum(okd(r, k) for k in ks) / len(ks)
    w = lambda ks: sum(okd(b, k) and not okd(a, k) for k in ks); l = lambda ks: sum(okd(a, k) and not okd(b, k) for k in ks)
    D = defaultdict(list)
    for k in keys2: D[k[0]].append(k)
    im = lambda r: 100 * sum(all(okd(r, k) for k in ks) for ks in D.values()) / len(D)
    print(f'{name:<22} 首轮 {acc(a,fi):.2f}→{acc(b,fi):.2f}({w(fi)}/{l(fi)})  追问 {acc(a,fo):.2f}→{acc(b,fo):.2f}({w(fo)}/{l(fo)})  全量 {acc(a,keys2):.2f}→{acc(b,keys2):.2f}  单链IM {im(a):.2f}→{im(b):.2f}')
print('## dev(对 e215d = 原混合库首轮经验;另列对无经验 e139_e055fp)')
for v in 'ABC': rep2(f'e055fp {v}', 'e215d_e055fp_lessonfirst', f'e229d_{v}')
rep2('参照 e215d 对无经验', 'e139_e055fp', 'e215d_e055fp_lessonfirst')
PYEOF
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
B=src/experiments/e224_follow_context/out/pred_e224sboth_X.sql
for v in A B C; do
  echo "=== $(date +%H:%M:%S) e229$v(换 e224sboth 的 e055 槽)"
  X="0=e229d_$v,1=e139_plan2,2=e139_edit,3=e224d_e170_fix,4=e139_e005,5=e179d_opfirst_a7,6=e142_chainrw_bankv2,7=e224d_compedit_fix"
  ROUTE_SRC=det TAG=e229$v $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$X" --y "$Y" > $E/stack_$v.log 2>&1
  cp $OUT/pred_e229${v}_X.sql $E/out/
  $PY src/experiments/e160_shape_values/compare_h1.py $B $E/out/pred_e229${v}_X.sql e229$v 2>&1 | grep -v "Warning\|it/s\]"
  $PY src/experiments/e182_e170_a7/im_boot.py $B $E/out/pred_e229${v}_X.sql "e229$v vs e224sboth" 2>&1 | grep -v -i warn
done
echo "=== 完成"
